"""Token/pooled information-ceiling probe on frozen JEPA representations.

This is an eval-only probe.  It can either extract and cache final-Z token
sequences from a checkpoint, or consume a previously saved ``.npz`` archive.
Only probe parameters are fitted; the encoder and teacher stay frozen.

Representation/readout families:
  * pooled: masked token mean, std, max, mean+std;
  * token: RBF ridge on flattened valid-token summaries (mean/std/max), plus
    an optional trainable single-query attention readout with a linear head.

Directions:
  self : image Z -> teacher image pooler, text Z -> teacher text pooler;
  cross: image Z -> teacher text pooler, text Z -> teacher image pooler.

The decisive evidence is holdout teacher prediction/retrieval against the true
paired target, with target-permutation nulls and a same-modality positive
control.  In-sample memorization is reported but never treated as information.

This does not prove absence of all nonlinear/token-local information.  It is a
finite probe-family lower bound, limited by 307 training pairs, readout class,
regularization and optimization budget.

Examples:
  # CPU: evaluate cached features
  uv run python dev/probe_token_information.py features.npz --output report.json

  # remote GPU: extract 512 fixed-eval pairs and run
  python dev/probe_token_information.py /tmp/rows.npz --ckpt CKPT \
    --eval-pt /root/tf-logs/eval_fixed_512.pt --save-rows /tmp/rows.npz \
    --output /tmp/report.json --attention-steps 150
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.common.information_probe import (
    evaluate_predictions,
    kernel_report,
    masked_token_summaries,
    r2_score,
    standardize_apply,
    standardize_fit,
)
from dev.common.retrieval_geometry import deterministic_split


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_archive(archive, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    arrays = {}
    for key, value in archive["arrays"].items():
        arrays[key] = value.detach().cpu().numpy()
    with open(tmp, "wb") as f:
        import numpy as np
        np.savez_compressed(f, metadata=json.dumps(archive["metadata"]), **arrays)
    tmp.replace(path)


def load_archive(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as blob:
        metadata = json.loads(str(blob["metadata"].item())) if "metadata" in blob.files else {}
        arrays = {
            key: torch.from_numpy(blob[key]).float().cpu()
            for key in blob.files if key != "metadata"
        }
    return {"metadata": metadata, "arrays": arrays}


def extract_features(args):
    if not torch.cuda.is_available():
        raise SystemExit("checkpoint extraction requires CUDA")
    from dev.common.eval_set import load_fixed_eval
    from inference.run import load_checkpoint

    device = torch.device("cuda")
    model, cfg, tokenizer = load_checkpoint(args.ckpt, device)
    model.eval()
    if not args.eval_pt:
        raise SystemExit("当前实现要求 --eval-pt，以保证图文样本与缓存可复现")
    images, text_ids, _captions, _meta = load_fixed_eval(args.eval_pt)
    n_total = min(int(args.samples), int(images.size(0)))
    max_len = int(args.max_tokens)
    levels = [x.strip() for x in str(args.feature_levels or "final").split(",") if x.strip()]
    unknown = sorted(set(levels) - {"head", "final"})
    if unknown:
        raise SystemExit(f"unsupported feature levels: {unknown}; available=head,final")
    arrays = {}
    for modality in ("image", "text"):
        for level in levels:
            key = f"{modality}_tokens" if level == "final" else f"{modality}_{level}_tokens"
            arrays[key] = torch.empty(n_total, max_len, int(cfg.dim), dtype=torch.float32)
        arrays[f"{modality}_valid"] = torch.zeros(n_total, max_len, dtype=torch.bool)
    teacher_rows = {"teacher_image": [], "teacher_text": []}
    captured = {}

    def encoder_head_hook(name):
        def fn(_module, _inputs, output):
            value = output[0] if isinstance(output, (tuple, list)) else output
            captured[f"{name}_head"] = value.detach()
        return fn

    def hook(name):
        def fn(_module, _inputs, output):
            value = getattr(output, "pooler_output", None)
            if value is not None:
                captured[name] = value.detach().float()[0].cpu()
        return fn

    handles = [
        model.image_online.patch_embed.vision.register_forward_hook(hook("teacher_image")),
        model.text_online.patch_embed.text.register_forward_hook(hook("teacher_text")),
    ]
    if "head" in levels:
        handles.extend([
            model.image_online.head.register_forward_hook(encoder_head_hook("image")),
            model.text_online.head.register_forward_hook(encoder_head_hook("text")),
        ])
    kept = 0
    try:
        with torch.no_grad():
            for idx in range(n_total):
                image = images[idx].float().div(255.0).unsqueeze(0).to(device)
                ids = text_ids[idx].long().unsqueeze(0).to(device)
                captured.clear()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zi, vi = model.image_online(image)
                    zt, vt = model.text_online(ids, pad_id=tokenizer.pad_id)
                if int(vt.sum()) == 0:
                    raise RuntimeError(f"fixed eval row {idx} has no valid text token")
                if "teacher_image" not in captured or "teacher_text" not in captured:
                    raise RuntimeError("未捕获 SigLIP pooler；需要冻结 SigLIP 前端")
                for modality, z, valid in (
                    ("image", zi[0].float().cpu(), vi[0].cpu()),
                    ("text", zt[0].float().cpu(), vt[0].cpu()),
                ):
                    length = min(int(z.size(0)), max_len)
                    arrays[f"{modality}_tokens"][kept, :length] = z[:length]
                    arrays[f"{modality}_valid"][kept, :length] = valid[:length].bool()
                    if "head" in levels:
                        h = captured[f"{modality}_head"][0].float().cpu()
                        hlen = min(int(h.size(0)), max_len)
                        arrays[f"{modality}_head_tokens"][kept, :hlen] = h[:hlen]
                teacher_rows["teacher_image"].append(captured["teacher_image"])
                teacher_rows["teacher_text"].append(captured["teacher_text"])
                kept += 1
                if (idx + 1) % 64 == 0:
                    print(f"[extract] {idx + 1}/{n_total}", flush=True)
    finally:
        for handle in handles:
            handle.remove()

    for key in list(arrays):
        arrays[key] = arrays[key][:kept]
    for key, rows in teacher_rows.items():
        arrays[key] = torch.stack(rows)
    metadata = {
        "format": "token_information_rows_v1",
        "ckpt": str(args.ckpt),
        "ckpt_sha256": _sha256(args.ckpt),
        "probe_source_sha256": _sha256(__file__),
        "eval_pt": str(args.eval_pt),
        "eval_pt_sha256": _sha256(args.eval_pt),
        "n": kept,
        "step": args.step,
        "max_tokens": max_len,
        "feature_levels": levels,
        "source": "clean online final-Z and optional pre-core head token sequences + frozen SigLIP pooler; no augmentation",
        "note": "token rows are zero-padded; valid masks distinguish real positions",
    }
    archive = {"metadata": metadata, "arrays": arrays}
    save_archive(archive, args.save_rows)
    print(f"[extract] saved {kept} pairs to {args.save_rows}", flush=True)
    return archive


def _null_targets(y_train, y_val, *, seeds, seed):
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    n_tr = int(y_train.size(0))
    target = torch.cat([y_train, y_val], dim=0)
    out = []
    for _ in range(int(seeds)):
        perm = torch.randperm(target.size(0), generator=gen)
        null = target[perm]
        out.append((null[:n_tr], null[n_tr:]))
    return out


def _run_rbf(x_train, y_train, x_val, y_val, x_test, y_test, args, *, seed):
    lambdas = [float(v) for v in args.kernel_lambdas.split(",") if v.strip()]
    factors = [float(v) for v in args.kernel_gamma_factors.split(",") if v.strip()]
    nulls = _null_targets(y_train, y_val, seeds=args.null_seeds, seed=seed)
    return kernel_report(
        x_train, y_train, x_val, y_val, x_test, y_test,
        lambdas=lambdas, gamma_factors=factors, null_targets=nulls,
        learning_sizes=args.learning_sizes,
        probe_kind="linear" if getattr(args, "probe_kind", "rbf") == "linear" else "rbf",
    )


def shuffle_valid_token_positions(tokens, valid, seed=20261212):
    """Per-row shuffle among valid positions, preserving padding and token bag."""
    x = tokens.clone()
    mask = valid.to(torch.bool)
    for row in range(int(x.size(0))):
        idx = mask[row].nonzero(as_tuple=False).flatten()
        if idx.numel() < 2:
            continue
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + row)
        perm = torch.randperm(idx.numel(), generator=gen)
        x[row, idx] = tokens[row, idx[perm]]
    return x


def _flatten_tokens(tokens, valid, kind):
    """Fixed-length flattening with mask zeroing for ridge on token positions."""
    x = tokens.double() * valid.unsqueeze(-1).double()
    if kind == "flatten":
        return x.flatten(1).float()
    if kind == "flatten_meanstd":
        count = valid.sum(1).clamp_min(1)
        mean = x.sum(1) / count.unsqueeze(-1)
        std = ((x - mean[:, None]) ** 2 * valid.unsqueeze(-1)).sum(1) / count.unsqueeze(-1)
        return torch.cat([x.flatten(1), std.sqrt()], dim=1).float()
    raise ValueError(kind)


class AttentionProbe(torch.nn.Module):
    def __init__(self, dim, out_dim):
        super().__init__()
        self.norm = torch.nn.LayerNorm(dim)
        self.query = torch.nn.Parameter(torch.zeros(dim))
        torch.nn.init.normal_(self.query, std=0.02)
        self.proj = torch.nn.Linear(dim, out_dim, bias=False)

    def forward(self, tokens, valid):
        valid = valid.to(torch.bool)
        has = valid.any(dim=1, keepdim=True)
        z = self.norm(tokens.float())
        scores = (z * self.query).sum(-1) / max(int(tokens.size(-1)) ** 0.5, 1.0)
        scores = scores.masked_fill(~valid, float("-inf"))
        scores = torch.where(has, scores, torch.zeros_like(scores))
        weights = torch.softmax(scores, dim=1)
        weights = torch.where(valid, weights, torch.zeros_like(weights))
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-6)
        pooled = (weights.unsqueeze(-1) * tokens.float()).sum(1)
        pooled = torch.where(has, pooled, torch.zeros_like(pooled))
        return self.proj(pooled), weights


def _attention_report(
    tokens_i, valid_i, tokens_t, valid_t, teacher_i, teacher_t,
    train, val, test, args,
):
    """Train two independent per-modality readouts for both teacher targets.

    One readout per source modality is trained with the *paired other-modality*
    teacher target (cross).  The same features are evaluated against the
    same-modality teacher as positive control by training separate heads.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    n_train = len(train)

    def train_one(source, target, target_name, seed):
        tokens, valid = (tokens_i, valid_i) if source == "image" else (tokens_t, valid_t)
        dim = int(tokens.size(-1))
        out_dim = int(target.size(1))
        torch.manual_seed(seed)
        model = AttentionProbe(dim, out_dim).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.attention_lr, weight_decay=1e-4)
        stats = standardize_fit(target[train])
        y_train_s = standardize_apply(target[train], stats).to(device)
        x_train = tokens[train].to(device)
        v_train = valid[train].to(device)
        batch_size = args.attention_batch
        best = None
        gen = torch.Generator().manual_seed(seed)
        for step in range(1, args.attention_steps + 1):
            model.train()
            perm = torch.randperm(n_train, generator=gen)
            total = 0.0
            for start in range(0, n_train, batch_size):
                idx = perm[start:start + batch_size]
                xb = x_train[idx]
                vb = v_train[idx]
                yb = y_train_s[idx]
                pred, _ = model(xb, vb)
                loss = (pred - yb).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += float(loss.detach()) * len(idx)
            if step % args.attention_eval_every == 0 or step == args.attention_steps:
                model.eval()
                with torch.no_grad():
                    pred_val = []
                    for start in range(0, len(val), batch_size):
                        idx = val[start:start + batch_size]
                        p, _ = model(tokens[idx].to(device), valid[idx].to(device))
                        pred_val.append(p.cpu())
                    pred_val = torch.cat(pred_val)
                    y_val_s = standardize_apply(target[val], stats)
                    val_loss = float((pred_val - y_val_s).square().mean())
                if best is None or val_loss < best["val_loss"]:
                    best = {
                        "val_loss": val_loss,
                        "step": step,
                        "state": copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}),
                    }
        if best is None:
            raise RuntimeError("attention training produced no validation checkpoint")
        model.load_state_dict(best["state"])
        model.eval()

        def predict(indices):
            preds = []
            weights = []
            with torch.no_grad():
                for start in range(0, len(indices), batch_size):
                    idx = indices[start:start + batch_size]
                    p, w = model(tokens[idx].to(device), valid[idx].to(device))
                    preds.append(p.cpu())
                    weights.append(w.cpu())
            pred_std = torch.cat(preds)
            pred_raw = pred_std * stats["std"] + stats["mean"]
            return pred_raw, torch.cat(weights)

        pred_train, w_train = predict(train)
        pred_val, w_val = predict(val)
        pred_test, w_test = predict(test)
        center = stats["mean"]
        return {
            "selected_step": best["step"],
            "best_val_loss_standardized": best["val_loss"],
            "train": evaluate_predictions(
                pred_train, target[train], center=center),
            "val": evaluate_predictions(pred_val, target[val], center=center),
            "holdout": evaluate_predictions(
                pred_test, target[test], center=center, include_records=True),
            "attention_holdout_entropy_mean": float(_attention_entropy(
                w_test, valid[test]).mean()),
            "attention_holdout_max_weight_mean": float(
                _masked_max_weight(w_test, valid[test]).mean()),
        }

    for source, same, other in (
        ("image", teacher_i, teacher_t),
        ("text", teacher_t, teacher_i),
    ):
        for direction, target in (("self", same), ("cross", other)):
            seed = args.seed + 1000 * (source == "text") + 100 * (direction == "cross")
            print(f"[attention] {source}->{direction}", flush=True)
            results[f"{source}_{direction}"] = train_one(
                source, target, direction, seed)
    return results


def _attention_entropy(weights, valid):
    w = weights.double()
    entropy = -(w * w.clamp_min(1e-12).log()).sum(1)
    count = valid.sum(1).clamp_min(1)
    return entropy / count.log().clamp_min(1.0)


def _masked_max_weight(weights, valid):
    return weights.masked_fill(~valid, 0).max(1).values


def _write_report(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows", help="feature .npz; created by --ckpt extraction if missing")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--eval-pt", default=None)
    p.add_argument("--save-rows", default=None)
    p.add_argument("--extract-only", action="store_true",
                   help="extract/load rows and stop before fitting probe parameters")
    p.add_argument("--output", default=None,
                   help="report JSON; required unless --extract-only")
    p.add_argument("--samples", type=int, default=512)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--feature-levels", default="final",
                   help="final and/or head (shared-core input), comma-separated")
    p.add_argument("--source-modalities", default="image,text",
                   help="comma-separated subset for focused replication/control runs")
    p.add_argument("--shuffle-token-positions", type=int, default=0,
                   help="1: independently shuffle valid token positions per row before fitting")
    p.add_argument("--shuffle-seed", type=int, default=20261212)
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--seed", type=int, default=123, help="split seed")
    p.add_argument("--null-seed", type=int, default=20261212)
    p.add_argument("--null-seeds", type=int, default=3)
    p.add_argument("--kernel-lambdas", default="0.01,0.1,1,10,100")
    p.add_argument("--kernel-gamma-factors", default="0.1,0.3,1,3")
    p.add_argument("--learning-sizes", default="64,128,192")
    p.add_argument("--run-rbf", type=int, default=1)
    p.add_argument("--rbf-kinds", default="mean,std,max,meanstd,flatten,length")
    p.add_argument("--only-kinds", default=None,
                   help="逗号分隔；只运行这些 kind，用于补跑控制项")
    p.add_argument("--attention-steps", type=int, default=150)
    p.add_argument("--attention-eval-every", type=int, default=10)
    p.add_argument("--attention-lr", type=float, default=1e-3)
    p.add_argument("--attention-batch", type=int, default=32)
    p.add_argument("--run-attention", type=int, default=1)
    args = p.parse_args(argv)
    if not args.extract_only and not args.output:
        p.error("--output is required unless --extract-only is set")

    rows_path = Path(args.rows)
    if not rows_path.exists():
        if not args.ckpt or not args.save_rows:
            raise SystemExit("rows 不存在时需要 --ckpt、--eval-pt 和 --save-rows")
        archive = extract_features(args)
    else:
        archive = load_archive(rows_path)
    if args.extract_only:
        print(f"[extract-only] rows ready: {rows_path}", flush=True)
        return
    a = archive["arrays"]
    meta = archive["metadata"]
    n = int(a["teacher_image"].size(0))
    train, val, test = deterministic_split(n, seed=args.seed)
    splits = {"train": train, "val": val, "holdout": test}
    ti, tt = a["teacher_image"], a["teacher_text"]
    out = Path(args.output)

    report = {
        "schema": "jepa_token_information_probe/v1",
        "source": {
            "rows_path": str(rows_path.resolve()),
            "rows_sha256": _sha256(rows_path),
            **meta,
        },
        "protocol": {
            "split": "307/102/103 for n=512; deterministic 60/20/20",
            "split_indices": {
                "train": [int(v) for v in train.tolist()],
                "val": [int(v) for v in val.tolist()],
                "holdout": [int(v) for v in test.tolist()],
            },
            "split_seed": args.seed,
            "fit": "probe only; x/y standardization and ridge on train; val R² selection",
            "holdout": "true paired targets, no refit on train+val",
            "null": "permuted train+val targets with repeated val selection; true holdout targets",
            "kernel_lambdas": args.kernel_lambdas,
            "kernel_gamma_factors": args.kernel_gamma_factors,
            "null_seeds": args.null_seeds,
            "attention_steps": args.attention_steps,
            "attention_lr": args.attention_lr,
            "attention_batch": args.attention_batch,
        },
        "rbf": {},
        "rbf_errors": {},
        "attention": {},
    }

    if args.run_rbf:
        levels = [x.strip() for x in str(args.feature_levels or "final").split(",") if x.strip()]
        if not levels:
            levels = ["final"]
        source_modalities = [x.strip() for x in str(
            getattr(args, "source_modalities", "image,text")).split(",") if x.strip()]
        unknown_sources = sorted(set(source_modalities) - {"image", "text"})
        if unknown_sources:
            raise SystemExit(f"unknown source modalities: {unknown_sources}")
        report["protocol"]["shuffle_token_positions"] = bool(
            getattr(args, "shuffle_token_positions", 0))
        report["protocol"]["shuffle_seed"] = args.shuffle_seed
        for level in levels:
            for source in source_modalities:
                token_key = (f"{source}_tokens" if level == "final"
                             else f"{source}_{level}_tokens")
                if token_key not in a:
                    raise SystemExit(
                        f"feature level {level!r} missing in archive: {token_key}; "
                        "re-extract with --feature-levels or use --feature-levels final")
                tokens, valid = a[token_key], a[f"{source}_valid"]
                if getattr(args, "shuffle_token_positions", 0):
                    tokens = shuffle_valid_token_positions(
                        tokens, valid, seed=args.shuffle_seed)
                summaries = masked_token_summaries(
                    tokens, valid, kinds=("mean", "std", "max"))
                if "meanstd" in args.rbf_kinds:
                    summaries["meanstd"] = torch.cat([summaries["mean"], summaries["std"]], dim=1)
                if "flatten" in args.rbf_kinds:
                    summaries["flatten"] = _flatten_tokens(tokens, valid, "flatten")
                if "length" in args.rbf_kinds:
                    # Nuisance-only control: valid length and log length, no content.
                    length = valid.sum(dim=1, keepdim=True).float()
                    summaries["length"] = torch.cat([length, length.log1p()], dim=1)
                only = ({x.strip() for x in args.only_kinds.split(",") if x.strip()}
                        if args.only_kinds else None)
                for kind in [x.strip() for x in args.rbf_kinds.split(",") if x.strip()]:
                    if only is not None and kind not in only:
                        continue
                    if kind not in summaries:
                        raise SystemExit(f"unknown rbf kind {kind}; available={sorted(summaries)}")
                    x = summaries[kind]
                    for direction, target in (
                        ("self", ti if source == "image" else tt),
                        ("cross", tt if source == "image" else ti),
                    ):
                        # Flatten is a high-dimensional position-preserving linear
                        # ridge, not an RBF summary.  Length is also linear.
                        probe_kind = "linear" if kind in ("length", "flatten") else "rbf"
                        level_prefix = "" if level == "final" else f"{level}_"
                        name = f"{source}_{level_prefix}{direction}_{kind}"
                        args.probe_kind = probe_kind
                        print(f"[rbf] {name} d={x.size(1)} kind={probe_kind}", flush=True)
                        try:
                            report["rbf"][name] = _run_rbf(
                                x[train], target[train], x[val], target[val],
                                x[test], target[test], args,
                                seed=args.null_seed + len(report["rbf"]),
                            )
                            h = report["rbf"][name]["holdout"]["train_mean_centered"]
                            print(f"[rbf] {name}: holdout top1={h['mean_top1']:.4f} "
                                  f"mrr={h['mean_mrr']:.4f}", flush=True)
                        except Exception as exc:
                            report["rbf_errors"][name] = {
                                "type": type(exc).__name__, "message": str(exc)[:1000]}
                            print(f"[rbf-error] {name}: {type(exc).__name__}: {exc}", flush=True)
                        _write_report(report, out)

    if args.run_attention:
        if "image_tokens" not in a or "text_tokens" not in a:
            raise SystemExit("attention 目前要求缓存包含 final tokens；"
                             "head-only 请使用 --run-attention 0")
        report["attention"] = _attention_report(
            a["image_tokens"], a["image_valid"].bool(),
            a["text_tokens"], a["text_valid"].bool(), ti, tt,
            train, val, test, args,
        )

    out = Path(args.output)
    _write_report(report, out)
    print(f"[done] {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
