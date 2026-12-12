"""Read-only token-level cross-modal subspace CCA / Procrustes probe.

为什么不是逐 token 的 CCA：
- 图像 token 与文本 token 没有真实对应；架构也明确禁止用相同数组下标建立
  图文位置对应。
- 对中心化 token 云，"所有 token 对均匀配对" 的交叉协方差恒等于样本均值
  外积 = 0，所以均匀配对的 centered CCA 在数学上恒为零，不能判断 token
  几何；用模型自身特征再做 OT 软配对又会把"是否已对齐"混进配对构造里。
- 可辨识的对象是每个样本 token 云张成的**子空间**：两个子空间之间的
  canonical angles 与基的选取无关，也不受任一模态整体旋转影响。最小
  subspace Procrustes 残差就是 ``1 - mean(sigma_i)``，其中 sigma_i 是
  ``U_x^T U_y`` 的奇异值（canonical correlations）。

因此本探针测的是：token 云是否共享低维子空间，而不是逐 token 对应。

视图：
  centered : 每个样本减去自身 token 均值（样本内几何）
  raw      : 原始 token 云（包含样本均值，作为 pooled 成分的对照）

对每个 rank r：
  overlap   = mean_i mean_j sigma_{i,j}^2   （1=子空间完全重合，0=正交）
  residual  = mean_i (1 - mean_j sigma_{i,j})（subspace Procrustes 残差）
  同时报告 split-half 同模态子空间 overlap（有限样本上限）与样本置换 null。

实现为每样本只做一次 eigendecomposition，预计算 top-max_rank 子空间；所有
rank 与 null 置换复用同一批基，null 只改变样本配对。

边界：
- 子空间重合是必要不充分条件；它不证明存在逐 token 对应、语义对齐或
  decoder 使用。
- split 按样本；null 置换样本配对；token 数不足的样本在该 rank 跳过并报告。
- 有限样本线性诊断；不证明旋转唯一性。

用法（无默认 run）：
  python dev/probe_crossmodal_token_cca.py --ckpt CKPT --eval-pt EVAL.pt \
      --output out.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model, load_blob  # noqa: E402
from dev.common.retrieval_geometry import deterministic_split  # noqa: E402

_TINY = 1e-12


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_record(path: Path) -> dict:
    p = Path(path)
    return {
        "path": str(p),
        "sha256": _sha256(p) if p.is_file() else None,
        "bytes": int(p.stat().st_size) if p.is_file() else None,
    }


def _load_eval(path: str, skip: int, limit: int):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    images = blob["images"]
    text_ids = blob["text_ids"]
    captions = list(blob.get("captions") or [])
    meta = dict(blob.get("meta") or {})
    n = int(images.size(0))
    if skip < 0 or skip >= n:
        raise SystemExit(f"--skip={skip} 超出 eval 行数 {n}")
    stop = n if limit <= 0 else min(n, skip + int(limit))
    return (images[skip:stop], text_ids[skip:stop], captions[skip:stop],
            meta, skip, stop)


def _extract_tokens(model, images, text_ids, pad_id, batch_size, device):
    """返回逐样本 token 云列表（CPU float32）与有效 token 数。"""
    img_tokens, txt_tokens, lens_t = [], [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, int(images.size(0)), int(batch_size)):
            img = images[start:start + batch_size].float().to(device) / 255.0
            ids = text_ids[start:start + batch_size].long().to(device)
            z_i, v_i = model.image_online(img)
            z_t, v_t = model.text_online(ids, pad_id=pad_id)
            z_i = z_i.float()
            z_t = z_t.float()
            for b in range(int(z_i.size(0))):
                xi = z_i[b][v_i[b]].detach().cpu()
                yt = z_t[b][v_t[b]].detach().cpu()
                if xi.size(0) == 0 or yt.size(0) == 0:
                    raise RuntimeError("出现空 token 云")
                if not torch.isfinite(xi).all() or not torch.isfinite(yt).all():
                    raise FloatingPointError("token 出现非有限值")
                img_tokens.append(xi)
                txt_tokens.append(yt)
                lens_t.append(int(yt.size(0)))
    return img_tokens, txt_tokens, torch.tensor(lens_t, dtype=torch.long)


def _top_subspace(x, rank, center):
    """单样本 top-rank 子空间 [d,r]；r 不足则返回 None。"""
    x = x.double()
    if center:
        x = x - x.mean(dim=0, keepdim=True)
    n = int(x.size(0))
    r = min(int(rank), n - 1 if center else n, int(x.size(1)))
    if r < 1:
        return None
    cov = x.t() @ x / max(n - 1 if center else n, 1)
    _, evecs = torch.linalg.eigh(0.5 * (cov + cov.t()))
    return evecs[:, -r:].flip(dims=[1])


def _precompute(tokens, max_rank, center):
    """每样本只做一次 eigendecomposition，返回 top-max_rank 子空间列表。"""
    return [_top_subspace(t, max_rank, center) for t in tokens]


def _canonical_stats(ux, uy):
    r = min(int(ux.size(1)), int(uy.size(1)))
    sigma = torch.linalg.svdvals(ux[:, :r].t() @ uy[:, :r]).clamp(0.0, 1.0)
    return {
        "r": int(r),
        "sigma": [float(v) for v in sigma],
        "overlap": float(sigma.square().mean()),
        "residual": float(1.0 - sigma.mean()),
        "angle_mean_deg": float(torch.arccos(sigma).mean() * 180.0 / math.pi),
    }


def _paired_from_pre(ux_list, uy_list, idx, rank, perm=None):
    """从预计算子空间按样本配对，返回平均 overlap/residual 与有效样本数。"""
    rows = []
    for pos, i in enumerate(idx):
        j = int(idx[int(perm[pos])]) if perm is not None else int(i)
        ux = ux_list[int(i)]
        uy = uy_list[j]
        if ux is None or uy is None:
            continue
        r = min(int(rank), int(ux.size(1)), int(uy.size(1)))
        if r < int(rank):
            continue
        rows.append(_canonical_stats(ux[:, :r], uy[:, :r]))
    if not rows:
        return {"n_used": 0, "overlap": None, "residual": None,
                "angle_mean_deg": None, "sigma_mean": []}
    r = int(rank)
    sigma_mean = [
        sum(row["sigma"][k] for row in rows) / len(rows) for k in range(r)]
    return {
        "n_used": len(rows),
        "overlap": float(sum(row["overlap"] for row in rows) / len(rows)),
        "residual": float(sum(row["residual"] for row in rows) / len(rows)),
        "angle_mean_deg": float(
            sum(row["angle_mean_deg"] for row in rows) / len(rows)),
        "sigma_mean": sigma_mean,
    }


def _split_half_pre(tokens, idx, max_rank, center, seed):
    """测试样本的 split-half 子空间，返回两个按 idx 顺序对齐的列表。"""
    gen = torch.Generator().manual_seed(int(seed))
    left, right = [], []
    for i in idx:
        x = tokens[int(i)]
        n = int(x.size(0))
        if n < 4:
            left.append(None)
            right.append(None)
            continue
        perm = torch.randperm(n, generator=gen)
        h = n // 2
        left.append(_top_subspace(x[perm[:h]], max_rank, center))
        right.append(_top_subspace(x[perm[h:2 * h]], max_rank, center))
    return left, right


def _rank_block(ux, uy, ux_half, uy_half, splits, rank,
                permutations, seed):
    tr, va, te = splits
    true_va = _paired_from_pre(ux, uy, va, rank)
    true_te = _paired_from_pre(ux, uy, te, rank)
    gen = torch.Generator().manual_seed(int(seed) + 941)
    null_va, null_te = [], []
    for _ in range(int(permutations)):
        perm = torch.randperm(len(va), generator=gen)
        null_va.append(_paired_from_pre(ux, uy, va, rank, perm))
        perm = torch.randperm(len(te), generator=gen)
        null_te.append(_paired_from_pre(ux, uy, te, rank, perm))

    def _agg(rows, key):
        vals = [r[key] for r in rows if r[key] is not None]
        if not vals:
            return None
        t = torch.tensor(vals)
        return {"mean": float(t.mean()), "p95": float(torch.quantile(t, 0.95))}

    # split-half 列表按 te 顺序排列，用位置索引配对。
    pos = list(range(len(te)))
    return {
        "rank": int(rank),
        "val": true_va,
        "test": true_te,
        "null_val_overlap": _agg(null_va, "overlap"),
        "null_test_overlap": _agg(null_te, "overlap"),
        "null_val_residual": _agg(null_va, "residual"),
        "null_test_residual": _agg(null_te, "residual"),
        "split_half_image_test": _paired_from_pre(
            ux_half[0], ux_half[1], pos, rank),
        "split_half_text_test": _paired_from_pre(
            uy_half[0], uy_half[1], pos, rank),
    }


def _parse_ints(text):
    return [int(v) for v in str(text).split(",") if v.strip()]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--eval-pt", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--train-frac", type=float, default=0.6)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--permutations", type=int, default=50)
    p.add_argument("--ranks", default="1,2,4,8,16")
    p.add_argument("--views", default="centered,raw")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    ckpt_path = Path(args.ckpt)
    eval_path = Path(args.eval_pt)
    if not ckpt_path.is_file() or not eval_path.is_file():
        raise SystemExit("--ckpt / --eval-pt 必须是存在的文件（不提供 run 默认值）")
    ckpt_record = _file_record(ckpt_path)
    eval_record = _file_record(eval_path)

    images, text_ids, _captions, eval_meta, skip, stop = _load_eval(
        str(eval_path), args.skip, args.limit)
    blob = load_blob(str(ckpt_path))
    cfg, tok, model = build_model(blob, device, strict=False, eval_mode=True)
    if tok is None:
        raise SystemExit("checkpoint 缺少 tokenizer_meta")
    img_tokens, txt_tokens, text_lens = _extract_tokens(
        model, images, text_ids, int(tok.pad_id), args.batch_size, device)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    n = len(img_tokens)
    train, val, test = deterministic_split(
        n, seed=args.seed, train_frac=args.train_frac, val_frac=args.val_frac)
    splits = (train, val, test)
    ranks = _parse_ints(args.ranks)
    max_rank = max(ranks)
    views = [v.strip() for v in str(args.views).split(",") if v.strip()]
    blocks = {}
    for view in views:
        if view not in ("centered", "raw"):
            raise SystemExit(f"unsupported view: {view} (centered|raw)")
        center = view == "centered"
        ux = _precompute(img_tokens, max_rank, center)
        uy = _precompute(txt_tokens, max_rank, center)
        ux_half = _split_half_pre(img_tokens, test, max_rank, center, args.seed + 11)
        uy_half = _split_half_pre(txt_tokens, test, max_rank, center, args.seed + 13)
        blocks[view] = [
            _rank_block(ux, uy, ux_half, uy_half, splits, rank,
                        args.permutations, args.seed)
            for rank in ranks
        ]

    mean_x = torch.stack([t.double().mean(dim=0) for t in img_tokens])
    mean_y = torch.stack([t.double().mean(dim=0) for t in txt_tokens])

    import dev.common.ckpt as ckpt_mod
    import dev.common.retrieval_geometry as geom_mod
    import model as model_pkg
    import model.config as model_cfg_mod
    import model.encoder as model_enc_mod
    import model.jepa as model_jepa_mod

    code_files = [
        Path(__file__).resolve(),
        Path(model_pkg.__file__).resolve(),
        Path(model_jepa_mod.__file__).resolve(),
        Path(model_enc_mod.__file__).resolve(),
        Path(model_cfg_mod.__file__).resolve(),
        Path(ckpt_mod.__file__).resolve(),
        Path(geom_mod.__file__).resolve(),
    ]
    payload = {
        "meta": {
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "host": platform.node(),
            "device": str(device),
            "torch": torch.__version__,
            "cwd": os.getcwd(),
            "ckpt": {**ckpt_record, "step": blob.get("step")},
            "eval_pt": {**eval_record, "meta": eval_meta},
            "cfg": {
                "dim": int(cfg.dim),
                "image_size": int(cfg.image_size),
                "text_max_len": int(cfg.text_max_len),
                "image_frontend": str(cfg.image_frontend),
                "text_frontend": str(cfg.text_frontend),
            },
            "code": [_file_record(f) for f in code_files if f.is_file()],
        },
        "rows": {
            "n": n,
            "skip": int(skip),
            "stop": int(stop),
            "image_tokens": int(img_tokens[0].size(0)),
            "text_tokens_mean": float(text_lens.double().mean()),
            "text_tokens_min": int(text_lens.min()),
            "text_tokens_max": int(text_lens.max()),
            "mean_image_common_fraction": float(
                (mean_x.square().sum(dim=1)
                 / torch.stack([t.double().square().mean() for t in img_tokens])
                 ).mean()),
            "mean_text_common_fraction": float(
                (mean_y.square().sum(dim=1)
                 / torch.stack([t.double().square().mean() for t in txt_tokens])
                 ).mean()),
        },
        "split": {
            "seed": int(args.seed),
            "train": int(train.numel()),
            "val": int(val.numel()),
            "test": int(test.numel()),
        },
        "views": blocks,
        "boundary": (
            "子空间重合是必要不充分条件；不证明逐 token 对应、语义对齐或 "
            "decoder 使用；split 按样本；null 置换样本配对；token 数不足的 "
            "rank 跳过并记录 n_used。"
        ),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {}
    for view, rows in blocks.items():
        summary[view] = {}
        for row in rows:
            summary[view][str(row["rank"])] = {
                "n_used": row["test"]["n_used"],
                "test_overlap": row["test"]["overlap"],
                "test_residual": row["test"]["residual"],
                "null_test_overlap_p95": (
                    row["null_test_overlap"]["p95"]
                    if row["null_test_overlap"] else None),
                "split_half_image": row["split_half_image_test"]["overlap"],
                "split_half_image_n": row["split_half_image_test"]["n_used"],
                "split_half_text": row["split_half_text_test"]["overlap"],
                "split_half_text_n": row["split_half_text_test"]["n_used"],
                "sigma_mean": row["test"]["sigma_mean"],
            }
    print(json.dumps({
        "ckpt": str(ckpt_path),
        "n": n,
        "split": [int(train.numel()), int(val.numel()), int(test.numel())],
        "views": summary,
        "output": str(out),
        "elapsed_sec": payload["elapsed_sec"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
