"""冻结 token 上的样本条件 cross-attention 读出探针（C205）。

只训练外部读出与线性教师回归头；encoder、教师和 checkpoint 均不更新。
三种读出共享 LayerNorm、训练预算、目标标准化和评测协议：

``mean``
    有效 token 的 masked mean + 无 bias 线性头。
``static``
    可学习 latent query 的多头 cross-attention；不看样本均值。
``conditional``
    在 static 基础上，由样本 masked mean 经低秩分支生成 query 偏置；
    分支最后一层零初始化，因此初始时与同权重 static 完全一致。

这里的 query 只来自**源模态自身**，可用于独立样本的 pooled 替代。它不是
“用干净目标模态 token 作 query”的 target-query reader；后者会把答案泄漏到
教师预测中，不能用缓存的干净目标 token 做此实验。

用法（rows 由 dev/probe_token_information.py 导出）：
  python dev/probe_crossattn_readout.py \
    --rows c66=/path/c66_tokens.npz control=/path/control_tokens.npz \
    --output-dir /tmp/c205 --splits 123,456 --directions cross \
    --kinds mean,static,conditional --null-seeds 2
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.common.information_probe import (
    evaluate_predictions,
    standardize_apply,
    standardize_fit,
)
from dev.common.retrieval_geometry import deterministic_split
from dev.probe_token_information import load_archive


def _masked_mean(h, valid):
    w = valid.unsqueeze(-1).to(h.dtype)
    return (h * w).sum(1) / w.sum(1).clamp_min(1.0)


class LatentCrossAttentionReadout(nn.Module):
    """K 个 latent query 对源 token 做多头 cross-attention。"""

    def __init__(self, dim, out_dim, *, num_queries=4, heads=4,
                 condition=True, rank=32, init_std=0.02):
        super().__init__()
        if dim % heads:
            raise ValueError("dim 必须能被 heads 整除")
        self.dim = int(dim)
        self.heads = int(heads)
        self.head_dim = self.dim // self.heads
        self.num_queries = int(num_queries)
        self.condition = bool(condition)
        self.norm = nn.LayerNorm(self.dim)
        self.latent_query = nn.Parameter(torch.empty(self.num_queries, self.dim))
        nn.init.normal_(self.latent_query, std=float(init_std))
        self.q_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.k_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.v_proj = nn.Linear(self.dim, self.dim, bias=False)
        # 多 query 上下文先平均，再使用与 mean 读出相同的 d->out 教师头，
        # 避免把输出头容量差异误判为 query 条件化收益。
        self.out_proj = nn.Linear(self.dim, out_dim, bias=False)
        if self.condition:
            # 放在共享参数之后创建，使同 seed 的 static/conditional 共享层
            # 初始化顺序一致；零初始化保证 conditional 起步等价于 static。
            self.q_down = nn.Linear(self.dim, int(rank))
            self.q_up = nn.Linear(int(rank), self.num_queries * self.dim)
            nn.init.zeros_(self.q_up.weight)
            nn.init.zeros_(self.q_up.bias)

    def forward(self, tokens, valid):
        valid = valid.to(device=tokens.device, dtype=torch.bool)
        has = valid.any(dim=1, keepdim=True)
        h = self.norm(tokens.float())
        b, n, d = h.shape
        mean = _masked_mean(h, valid)
        q0 = self.latent_query.unsqueeze(0).expand(b, -1, -1)
        if self.condition:
            bias = self.q_up(F.gelu(self.q_down(mean)))
            q0 = q0 + bias.view(b, self.num_queries, d)
        q = self.q_proj(q0)
        k = self.k_proj(h)
        v = self.v_proj(h)
        q = q.view(b, self.num_queries, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, n, self.heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(b, n, self.heads, self.head_dim).permute(0, 2, 1, 3)
        scores = torch.einsum("bhkd,bhnd->bhkn", q, k) / (self.head_dim ** 0.5)
        safe_valid = torch.where(has, valid, torch.ones_like(valid))
        scores = scores.masked_fill(~safe_valid[:, None, None, :], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        context = torch.einsum("bhkn,bhnd->bhkd", weights, v)
        # [B,H,K,Dh] -> [B,K,H,Dh] -> 拼接 head，再平均 latent query。
        pooled = context.permute(0, 2, 1, 3).reshape(b, self.num_queries, d).mean(1)
        out = self.out_proj(pooled)
        out = torch.where(has, out, torch.zeros_like(out))
        weights = torch.where(valid[:, None, None, :], weights, torch.zeros_like(weights))
        return out, weights

    def diagnostics(self, weights, valid):
        valid = valid.to(weights.device)
        count = valid.sum(1).clamp_min(1).double()
        w = weights.double()
        entropy = -(w * w.clamp_min(1e-12).log()).sum(-1)
        entropy = entropy / count.log().clamp_min(1.0)[:, None, None]
        max_weight = w.masked_fill(~valid[:, None, None, :], 0).amax(-1)
        has = valid.any(1)
        return {
            "attention_entropy_mean": float(entropy[has].mean()) if bool(has.any()) else None,
            "attention_max_weight_mean": float(max_weight[has].mean()) if bool(has.any()) else None,
            "attention_entropy_mean_nonempty": float(entropy[has].mean()) if bool(has.any()) else None,
        }


class MeanReadout(nn.Module):
    def __init__(self, dim, out_dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.out_proj = nn.Linear(dim, out_dim, bias=False)

    def forward(self, tokens, valid):
        valid = valid.to(device=tokens.device, dtype=torch.bool)
        has = valid.any(1, keepdim=True)
        pooled = _masked_mean(self.norm(tokens.float()), valid)
        out = self.out_proj(pooled)
        return torch.where(has, out, torch.zeros_like(out)), None


def build_readout(kind, dim, out_dim, args):
    if kind == "mean":
        return MeanReadout(dim, out_dim)
    return LatentCrossAttentionReadout(
        dim, out_dim, num_queries=args.num_queries, heads=args.heads,
        condition=(kind == "conditional"), rank=args.cond_rank)


def _predict(model, tokens, valid, indices, batch_size, device):
    preds = []
    weights = []
    for start in range(0, len(indices), batch_size):
        idx = indices[start:start + batch_size]
        out, w = model(tokens[idx].to(device), valid[idx].to(device))
        preds.append(out.detach().cpu())
        if w is not None:
            weights.append(w.detach().cpu())
    return torch.cat(preds), (torch.cat(weights) if weights else None)


def train_readout(kind, tokens, valid, train, val, y_train, y_val, args, seed, device):
    """只拟合读出参数；best step 由 val 标准化 MSE 选择。"""
    torch.manual_seed(seed)
    stats = standardize_fit(y_train)
    ytr = standardize_apply(y_train, stats).float()
    yva = standardize_apply(y_val, stats).float()
    model = build_readout(kind, int(tokens.size(-1)), int(y_train.size(1)), args).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed + 7919)
    n_train = int(y_train.size(0))
    best = None
    for step in range(1, args.steps + 1):
        model.train()
        perm = torch.randperm(n_train, generator=gen)
        for start in range(0, n_train, args.batch_size):
            # perm 是 train 数组内的位置，必须映射回原始数据集索引；
            # 不能直接用 perm 索引 tokens，否则会训练到 val/test 行。
            local = perm[start:start + args.batch_size]
            idx = train[local]
            pred, _ = model(tokens[idx].to(device), valid[idx].to(device))
            target = ytr[local].to(device)
            loss = (pred - target).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                pred_val, _ = _predict(
                    model, tokens, valid, val, args.batch_size, device)
                val_loss = float((pred_val - yva).square().mean())
            if best is None or val_loss < best["val_loss"]:
                best = {
                    "val_loss": val_loss,
                    "step": step,
                    "state": copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}),
                }
    if best is None:
        raise RuntimeError("训练没有产生验证 checkpoint")
    model.load_state_dict(best["state"])
    model.eval()
    return model, stats, best


def evaluate_model(model, stats, tokens, valid, target, indices, *, center,
                   batch_size, device, include_records=False):
    pred_std, weights = _predict(model, tokens, valid, indices, batch_size, device)
    pred_raw = pred_std.double() * stats["std"] + stats["mean"]
    metrics = evaluate_predictions(
        pred_raw, target[indices], center=center, include_records=include_records)
    diag = {}
    if weights is not None and hasattr(model, "diagnostics"):
        diag = model.diagnostics(weights, valid[indices])
    return metrics, diag, pred_raw


def run_one(archive, source, direction, kind, split_seed, model_seed,
            args, device, *, null_perm=None):
    arrays = archive["arrays"]
    tokens = arrays[f"{source}_tokens"]
    valid = arrays[f"{source}_valid"].bool()
    teacher_self = arrays["teacher_image" if source == "image" else "teacher_text"]
    teacher_other = arrays["teacher_text" if source == "image" else "teacher_image"]
    target = teacher_self if direction == "self" else teacher_other
    n = int(target.size(0))
    train, val, test = deterministic_split(n, seed=split_seed)
    original_stats = standardize_fit(target[train])
    original_center = original_stats["mean"]

    if null_perm is not None:
        # 只置换 train+val 的目标；holdout 仍使用真实配对。
        fit_target = torch.cat([target[train], target[val]], 0)[null_perm]
        y_train = fit_target[:len(train)]
        y_val = fit_target[len(train):]
    else:
        y_train, y_val = target[train], target[val]

    model, stats, best = train_readout(
        kind, tokens, valid, train, val, y_train, y_val, args, model_seed, device)
    if null_perm is None:
        train_metrics, train_diag, _ = evaluate_model(
            model, stats, tokens, valid, target, train, center=original_center,
            batch_size=args.batch_size, device=device)
    else:
        train_metrics, train_diag = None, {}
    holdout_metrics, test_diag, _ = evaluate_model(
        model, stats, tokens, valid, target, test, center=original_center,
        batch_size=args.batch_size, device=device, include_records=True)
    return {
        "kind": kind,
        "source": source,
        "direction": direction,
        "split_seed": int(split_seed),
        "model_seed": int(model_seed),
        "null": null_perm is not None,
        "selected_step": int(best["step"]),
        "best_val_loss_standardized": float(best["val_loss"]),
        "train": train_metrics,
        "holdout": holdout_metrics,
        "attention": {**train_diag, **test_diag},
        "protocol": {
            "n_train": len(train), "n_val": len(val), "n_holdout": len(test),
            "steps": args.steps, "lr": args.lr, "batch_size": args.batch_size,
            "num_queries": args.num_queries, "heads": args.heads,
            "cond_rank": args.cond_rank,
        },
    }


def _flatten_summary(row):
    h = row["holdout"]["train_mean_centered"]
    return {
        "name": row.get("run_name", ""),
        "kind": row["kind"],
        "source": row["source"],
        "direction": row["direction"],
        "split_seed": row["split_seed"],
        "model_seed": row["model_seed"],
        "null": row["null"],
        "selected_step": row["selected_step"],
        "val_loss": row["best_val_loss_standardized"],
        "holdout_i2t_count": h["i2t"]["top1_count"],
        "holdout_t2i_count": h["t2i"]["top1_count"],
        "holdout_mean_top1": h["mean_top1"],
        "holdout_mean_mrr": h["mean_mrr"],
        "holdout_centered_r2": row["holdout"].get("r2_split_centered"),
        "attention_entropy": row["attention"].get("attention_entropy_mean"),
        "attention_max_weight": row["attention"].get("attention_max_weight_mean"),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", nargs="+", required=True,
                   help="name=/path/tokens.npz；可给多个 checkpoint 缓存")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--splits", default="123")
    p.add_argument("--model-seeds", default="42")
    p.add_argument("--directions", default="cross")
    p.add_argument("--kinds", default="mean,static,conditional")
    p.add_argument("--null-seeds", type=int, default=0)
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-queries", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--cond-rank", type=int, default=32)
    args = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for spec in args.rows:
        if "=" not in spec:
            raise SystemExit(f"--rows 需要 name=path，收到 {spec!r}")
        name, path = spec.split("=", 1)
        archive = load_archive(path)
        for split_seed in [int(v) for v in args.splits.split(",") if v.strip()]:
            for model_seed in [int(v) for v in args.model_seeds.split(",") if v.strip()]:
                for source in ("image", "text"):
                    for direction in [v.strip() for v in args.directions.split(",") if v.strip()]:
                        for kind in [v.strip() for v in args.kinds.split(",") if v.strip()]:
                            tag = f"{name}_s{split_seed}_m{model_seed}_{source}_{direction}_{kind}"
                            print(f"[run] {tag}", flush=True)
                            row = run_one(archive, source, direction, kind, split_seed,
                                          model_seed, args, device)
                            row["run_name"] = name
                            row["rows_metadata"] = archive["metadata"]
                            (out_dir / f"{tag}.json").write_text(
                                json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
                            all_rows.append(row)
                            h = row["holdout"]["train_mean_centered"]
                            print(f"  step={row['selected_step']} "
                                  f"top1={h['i2t']['top1_count']}/{h['t2i']['top1_count']} "
                                  f"mean={h['mean_top1']:.4f}", flush=True)
                # 置换只针对 cross 条件读出，数量由 null-seeds 控制。
                if args.null_seeds and "cross" in {v.strip() for v in args.directions.split(",")}:
                    n = int(archive["arrays"]["teacher_image"].size(0))
                    train, val, _ = deterministic_split(n, seed=split_seed)
                    gen = torch.Generator().manual_seed(20261212 + split_seed + model_seed)
                    fit_n = len(train) + len(val)
                    for null_seed in range(args.null_seeds):
                        perm = torch.randperm(fit_n, generator=gen)
                        for source in ("image", "text"):
                            kind = "conditional"
                            tag = (f"{name}_s{split_seed}_m{model_seed}_{source}_cross_"
                                   f"{kind}_null{null_seed}")
                            print(f"[null] {tag}", flush=True)
                            row = run_one(archive, source, "cross", kind, split_seed,
                                          model_seed, args, device, null_perm=perm)
                            row["run_name"] = name
                            row["null_seed"] = null_seed
                            row["rows_metadata"] = archive["metadata"]
                            (out_dir / f"{tag}.json").write_text(
                                json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
                            all_rows.append(row)
    if all_rows:
        fields = list(_flatten_summary(all_rows[0]))
        with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(_flatten_summary(row) for row in all_rows)
    print(f"[done] {len(all_rows)} runs -> {out_dir}")


if __name__ == "__main__":
    main()
