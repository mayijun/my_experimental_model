#!/usr/bin/env python3
"""C94: paired pooled cross-moment and permutation-null diagnostic.

The probe encodes corresponding image/caption samples one at a time (B=1),
pools each modality over its valid tokens, and merges the resulting paired
rows with the exact Chan recurrence in model.joint_moments.  It does not train,
update Mbar, write checkpoints, or interpret C_IT as patch-token grounding.

Usage:
  python dev/probe_joint_cross_moments.py CKPT MANIFEST --split eval \
      --samples 64 --skips 0,64 --output out.json --features-output feats.pt

Offline analysis can permute the text rows while keeping image rows, lengths,
and marginal spectra fixed.  The resulting null destroys sample identity but
preserves common length/template contributions only insofar as they are carried
by those fixed rows; it is not a semantic-negative audit.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob, step_of  # noqa: E402
from model.encoder import masked_token_mean  # noqa: E402
from model.joint_moments import JointCrossMoments, ema_merge_joint, merge_joint  # noqa: E402


def moment_summary(m: JointCrossMoments, *, rank: int = 16) -> dict:
    """Descriptive cross-block energy and low-rank SVD, not CCA."""
    n = float(m.n.detach())
    d_i, d_t = m.c_it.shape
    if n <= 0:
        return {"n": 0.0, "d_i": d_i, "d_t": d_t}
    c_it = m.c_it.double()
    c_ii = m.c_ii.double()
    c_tt = m.c_tt.double()
    # Unscaled sums are divided by n for population-covariance diagnostics.
    x_energy = float(c_ii.diagonal().sum() / n)
    t_energy = float(c_tt.diagonal().sum() / n)
    cross_fro = float(c_it.square().sum().sqrt() / n)
    cross_diag = float(c_it.diagonal().sum() / n) if d_i == d_t else None
    sv = torch.linalg.svdvals(c_it / n)
    total_sq = float(sv.square().sum().clamp_min(1e-30))
    k = min(rank, sv.numel())
    return {
        "n": n, "d_i": d_i, "d_t": d_t,
        "image_energy": x_energy, "text_energy": t_energy,
        "cross_frobenius_over_n": cross_fro,
        "cross_frobenius_over_sqrt_energies": cross_fro / max(1e-12, (x_energy * t_energy) ** 0.5),
        "matched_coordinate_sum_over_n": cross_diag,
        "singular_values_top16": [float(x) for x in sv[:k]],
        "top1_singular_energy_fraction": float(sv[0].square() / total_sq),
        # sv is descending: rank99 is the smallest k with the top-k energy >=99%.
        "rank99_singular_energy": int((sv.square().cumsum(0) < 0.99 * total_sq).sum().item() + 1),
        "boundary": "SVD of unscaled-centered C_IT/n; no whitening/CCA, semantic identity or generalization claim",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--split", choices=["train", "eval"], default="eval")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--skips", default="0", help="comma-separated eval/train stream offsets")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--shuffle-buffer", type=int, default=0)
    ap.add_argument("--ema-alpha", type=float, default=0.0,
                    help="0=exact finite-window merge; >0 uses weighted EMA diagnostic")
    ap.add_argument("--output", required=True)
    ap.add_argument("--features-output", required=True)
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("this 0.3B probe requires CUDA")
    if args.samples < 2:
        raise SystemExit("samples must be >=2 for a cross-moment window")
    device = torch.device("cuda")
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.to(torch.bfloat16).eval()
    manifest = json.loads(Path(args.manifest).read_text())
    dtype = next(model.image_online.parameters()).dtype
    windows = {}
    for skip in [int(x) for x in args.skips.split(",") if x.strip()]:
        gen = mixture_iterator(
            manifest[args.split], tok, tok.pad_id, cfg.text_len, cfg.image_size,
            seed=args.seed, shuffle_buffer=args.shuffle_buffer,
            include_source=True, augment=False)
        for _ in range(skip):
            next(gen)
        image_rows, text_rows, lengths, ids, sources = [], [], [], [], []
        window = JointCrossMoments.empty(cfg.dim, cfg.dim, device=device)
        ema = JointCrossMoments.empty(cfg.dim, cfg.dim, device=device)
        with torch.no_grad():
            for _ in range(args.samples):
                img, text_ids, source = next(gen)
                img = img.unsqueeze(0).to(device=device, dtype=dtype)
                text_ids = torch.as_tensor(text_ids, device=device).unsqueeze(0)
                zi, vi = model.image_online(img)
                zt, vt = model.text_online(text_ids, pad_id=tok.pad_id)
                pi = masked_token_mean(zi, vi)[0].float()
                pt = masked_token_mean(zt, vt)[0].float()
                block = aggregate_one(pi, pt)
                window = merge_joint(window, block)
                if args.ema_alpha > 0:
                    ema = ema_merge_joint(ema, block, args.ema_alpha)
                image_rows.append(pi.cpu())
                text_rows.append(pt.cpu())
                lengths.append(int(vt.sum().item()))
                ids.append(text_ids[0].cpu())
                sources.append(source)
        key = f"skip{skip}"
        windows[key] = {
            "skip": skip, "samples": len(image_rows),
            "length_mean": sum(lengths) / len(lengths),
            "length_min": min(lengths), "length_max": max(lengths),
            "exact": moment_summary(window),
            "ema": moment_summary(ema) if args.ema_alpha > 0 else None,
        }
        torch.save({
            "image_rows": torch.stack(image_rows),
            "text_rows": torch.stack(text_rows),
            "lengths": torch.tensor(lengths),
            "ids": torch.stack(ids), "sources": sources,
            "ckpt": args.ckpt, "step": step_of(blob), "split": args.split,
            "skip": skip, "seed": args.seed, "shuffle_buffer": args.shuffle_buffer,
            "pooling": "each modality valid-token masked mean, unnormalized fp32",
            "boundary": "paired sample rows only; offline permutations preserve rows but do not create semantic hard negatives",
        }, Path(args.features_output).with_name(
            Path(args.features_output).stem + f"_skip{skip}" + Path(args.features_output).suffix))
        print(key, json.dumps(windows[key]["exact"], ensure_ascii=False), flush=True)
    out = {
        "schema": "c94_joint_cross_moment_probe_v1",
        "ckpt": args.ckpt, "step": step_of(blob), "split": args.split,
        "seed": args.seed, "samples": args.samples,
        "shuffle_buffer": args.shuffle_buffer, "augment": False,
        "ema_alpha": args.ema_alpha, "windows": windows,
        "boundary": "B=1 paired pooled rows; exact merge is across samples, not patch-token pairs; no training or memory writes",
    }
    Path(args.output).write_text(json.dumps(out, indent=2))
    return 0


def aggregate_one(pi: torch.Tensor, pt: torch.Tensor) -> JointCrossMoments:
    """Single-row block; its within-block centered cross moment is zero (J2)."""
    from model.joint_moments import aggregate_joint
    return aggregate_joint(pi.unsqueeze(0), pt.unsqueeze(0))


if __name__ == "__main__":
    raise SystemExit(main())
