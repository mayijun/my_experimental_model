#!/usr/bin/env python3
"""Read-only reachability probe: masked-context -> clean low-D covariance/energy.

For each paired image/text sample:
  target = EMA target encoder on clean input (stop-gradient/no_grad);
  context = online encoder after random token/patch masking;
  Q = fixed semi-orthogonal d x r projection generated from the probe seed.

Both representations are projected to Q^T z and centered over the ORIGINAL
valid positions.  The target/context statistic is vech(C_Q), where
C_Q = R^T R/N (population, not N-1).  Masked input positions remain valid:
they are mask-token states, not padding removed from the sequence.

A train-split-only standardized kernel ridge maps context statistics to clean
target statistics.  We compare against the train target mean, direct context
statistics and a train-row permutation control.  This is a linear reachability
probe, not an information upper bound, trained predictor or semantic alignment
test.  No clean target statistic is supplied to the context encoder/regressor.

Usage:
  PYTHONPATH=. python dev/probe_stat_block_prediction.py CKPT MANIFEST \
      --rank 8 --output /tmp/stat_probe.json --features-output /tmp/stat.pt
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob, step_of  # noqa: E402
from training.losses import mask_patches, mask_text  # noqa: E402


def projection(dim, rank, seed, device):
    if not 1 <= rank <= dim:
        raise ValueError("rank must be in [1,dim]")
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7901)
    q, _ = torch.linalg.qr(torch.randn(dim, rank, generator=gen, dtype=torch.float64))
    q = q.float().to(device)
    canonical = json.dumps(q.detach().cpu().tolist(), separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return q, digest


def stat_layout(rank):
    diag = torch.arange(rank)
    rows, cols = torch.triu_indices(rank, rank, offset=0)
    diag_positions = (rows == cols)
    return {
        "rows": rows, "cols": cols,
        "diag_mask": diag_positions,
        "offdiag_mask": ~diag_positions,
        "diag_index": diag,
        "dim": rank * (rank + 1) // 2,
    }


def projection_stats(z, valid, q):
    """Return vech(C_Q), N and per-sequence projected mean.

    z: [B,L,d], valid: [B,L].  B=1 is the probed protocol; the function also
    supports B>1 and returns one row per sequence.  Empty/singleton rows are
    invalid; their vector is zero and must not be interpreted as healthy.
    """
    if z.ndim != 3 or valid.shape != z.shape[:2]:
        raise ValueError("expected z [B,L,d] and matching valid [B,L]")
    valid = valid.to(device=z.device, dtype=torch.bool)
    zq = z.float() @ q
    v = valid.to(zq.dtype).unsqueeze(-1)
    n = valid.sum(dim=1)
    safe_n = n.clamp_min(1).to(zq.dtype)
    mean = (zq * v).sum(dim=1) / safe_n.unsqueeze(-1)
    r = (zq - mean.unsqueeze(1)) * v
    cov = torch.einsum("bld,ble->bde", r, r) / safe_n.view(-1, 1, 1)
    rows, cols = torch.triu_indices(q.size(1), q.size(1), offset=0, device=z.device)
    vec = cov[:, rows, cols]
    return vec, n, mean


class Standardizer:
    def __init__(self, x, eps=1e-6):
        self.mean = x.mean(0)
        self.std = x.std(0, unbiased=False).clamp_min(eps)

    def encode(self, x):
        return (x - self.mean) / self.std


class KernelRidge:
    """Train-only standardized kernel ridge; lambda is fixed by the CLI."""

    def __init__(self, x, y, lam, sy=None):
        self.sx = Standardizer(x)
        self.sy = sy if sy is not None else Standardizer(y)
        xs = self.sx.encode(x).double()
        ys = self.sy.encode(y).double()
        self.x_train = xs
        self.y_mean = ys.mean(0)
        yc = ys - self.y_mean
        n = xs.size(0)
        if n < 2:
            raise ValueError("ridge requires at least two train samples")
        gram = xs @ xs.t()
        eye = torch.eye(n, dtype=gram.dtype, device=gram.device)
        self.alpha = torch.linalg.solve(gram + float(lam) * eye, yc)
        self.lam = float(lam)

    def predict_standardized(self, x):
        xs = self.sx.encode(x).double()
        pred = xs @ self.x_train.t() @ self.alpha + self.y_mean
        return self.sy.mean + pred * self.sy.std.double()

    def predict(self, x):
        return self.predict_standardized(x).float()


def evaluate(y_true, pred, baseline, layout):
    y = y_true.double()
    mse = (pred.double() - y).square()
    base_mse = (baseline.double() - y).square()
    out = {
        "n": int(y.size(0)),
        "mse": float(mse.mean()),
        "baseline_mse": float(base_mse.mean()),
        "mse_ratio_to_train_mean": float(mse.mean() / base_mse.mean().clamp_min(1e-12)),
        "r2_vs_train_mean": float(1.0 - mse.sum() / base_mse.sum().clamp_min(1e-12)),
        "mean_cosine": float(torch.nn.functional.cosine_similarity(
            pred.float(), y, dim=1, eps=1e-12).mean()),
    }
    for name, mask in (("diag", layout["diag_mask"]),
                       ("offdiag", layout["offdiag_mask"])):
        if bool(mask.any()):
            out[f"{name}_mse"] = float(mse[:, mask].mean())
            out[f"{name}_baseline_mse"] = float(base_mse[:, mask].mean())
            out[f"{name}_mse_ratio"] = float(
                mse[:, mask].mean() / base_mse[:, mask].mean().clamp_min(1e-12))
    return out


def collect_split(model, tok, cfg, manifest, split, n_samples, skip, seed,
                  mask_ratio, q, device):
    gen = mixture_iterator(
        manifest[split], tok, tok.pad_id, cfg.text_len, cfg.image_size,
        seed=seed, shuffle_buffer=0, include_source=True, augment=False)
    for _ in range(skip):
        next(gen)
    dtype = next(model.image_online.parameters()).dtype
    records = []
    for index in range(n_samples):
        img, ids, source = next(gen)
        img = img.unsqueeze(0).to(device=device, dtype=dtype)
        ids = torch.as_tensor(ids).unsqueeze(0).to(device)
        valid_t = ids != tok.pad_id
        with torch.no_grad():
            img_tgt, valid_i = model.image_target(img)
            txt_tgt, tv_t = model.text_target(ids, pad_id=tok.pad_id)
            valid_i = valid_i.bool()
            tv_t = tv_t.bool()
            imask = mask_patches(1, cfg.n_patches, mask_ratio, device)
            txt_masked = mask_text(ids, tok.mask_id, mask_ratio, device,
                                   pad_id=tok.pad_id)
            img_ctx, _ = model.image_online(img, mask=imask)
            txt_ctx, _ = model.text_online(txt_masked, pad_id=tok.pad_id)
        yi, ni, _ = projection_stats(img_tgt, valid_i, q)
        yt, nt, _ = projection_stats(txt_tgt, tv_t, q)
        xi, _, _ = projection_stats(img_ctx, valid_i, q)
        xt, _, _ = projection_stats(txt_ctx, tv_t, q)
        records.append({
            "index": index, "source": source,
            "image": {"x": xi[0].cpu(), "y": yi[0].cpu(), "n": int(ni[0])},
            "text": {"x": xt[0].cpu(), "y": yt[0].cpu(), "n": int(nt[0])},
            "masked_patches": int(imask.sum()),
            "masked_text_tokens": int((ids != txt_masked).sum()),
            "valid_text": int(valid_t.sum()),
        })
    return records


def rows(records, modality, key):
    return torch.stack([r[modality][key] for r in records
                        if r[modality]["n"] >= 2])


def analyze_modality(train, evals, modality, rank, lam, seed):
    train = [r for r in train if r[modality]["n"] >= 2]
    if len(train) < 2:
        return {"error": "insufficient_valid_train_sequences", "n_train": len(train)}
    x_train, y_train = rows(train, modality, "x"), rows(train, modality, "y")
    ridge = KernelRidge(x_train, y_train, lam)
    perm = torch.Generator().manual_seed(seed + 7902)
    permutation = torch.randperm(len(train), generator=perm)
    perm_ridge = KernelRidge(x_train, y_train[permutation], lam, sy=ridge.sy)
    y_mean = y_train.mean(0)
    layout = stat_layout(rank)
    out = {"n_train": len(train), "lambda_standardized_kernel": lam,
           "target_dim": int(y_train.size(1)), "eval": {}}
    for name, records in evals.items():
        valid = [r for r in records if r[modality]["n"] >= 2]
        if not valid:
            out["eval"][name] = {"error": "no_valid_eval_sequences"}
            continue
        x, y = rows(valid, modality, "x"), rows(valid, modality, "y")
        pred = ridge.predict(x)
        perm_pred = perm_ridge.predict(x)
        out["eval"][name] = {
            "ridge": evaluate(y, pred, y_mean, layout),
            "direct_context_stat": evaluate(y, x, y_mean, layout),
            "train_row_permutation": evaluate(y, perm_pred, y_mean, layout),
            "mean_baseline": {
                "mse": float((y.double() - y_mean.double()).square().mean()),
                "n": int(y.size(0))},
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--mask-ratio", type=float, default=0.5)
    ap.add_argument("--train-samples", type=int, default=64)
    ap.add_argument("--eval-samples", type=int, default=32)
    ap.add_argument("--eval-skips", default="0,32")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--output", required=True)
    ap.add_argument("--features-output", default="")
    args = ap.parse_args()
    if not 0.0 <= args.mask_ratio < 1.0:
        raise SystemExit("--mask-ratio must be in [0,1)")
    if args.lam <= 0:
        raise SystemExit("--lam must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("this native-tower-sized probe requires CUDA")
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.to(torch.bfloat16).eval()
    manifest = json.loads(Path(args.manifest).read_text())
    q, q_hash = projection(cfg.dim, args.rank, args.seed, device)
    train = collect_split(model, tok, cfg, manifest, "train", args.train_samples,
                          0, args.seed, args.mask_ratio, q, device)
    evals = {}
    for skip in [int(x) for x in args.eval_skips.split(",") if x.strip()]:
        evals[f"skip{skip}"] = collect_split(
            model, tok, cfg, manifest, "eval", args.eval_samples, skip,
            args.seed, args.mask_ratio, q, device)
    out = {
        "schema": "stat_block_reachability_v1",
        "ckpt": args.ckpt, "step": step_of(blob), "dim": cfg.dim,
        "rank": args.rank, "projection_sha256": q_hash,
        "mask_ratio": args.mask_ratio, "seed": args.seed,
        "protocol": "EMA clean target; online random-mask context; original valid positions; population C_Q=R^T R/N; vech including diagonal",
        "ridge": "train-only X/Y standardization and kernel solve; fixed lambda; no eval selection",
        "boundary": "linear reachability only; not information upper bound, trained predictor, semantic pairing or anti-collapse evidence",
        "modalities": {},
    }
    for modality in ("image", "text"):
        out["modalities"][modality] = analyze_modality(
            train, evals, modality, args.rank, args.lam, args.seed)
    Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    if args.features_output:
        torch.save({"train": train, "evals": evals, "rank": args.rank,
                    "projection_sha256": q_hash}, args.features_output)
    compact = {m: {k: v for k, v in r.items() if k != "eval"}
               for m, r in out["modalities"].items()}
    for m, r in out["modalities"].items():
        compact[m]["eval"] = {
            name: {k: val for k, val in metrics.items()
                   if k in ("ridge", "direct_context_stat", "train_row_permutation")}
            for name, metrics in r.get("eval", {}).items()}
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
