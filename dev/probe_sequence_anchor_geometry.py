#!/usr/bin/env python3
"""Per-sequence frozen-anchor geometry and C7 premise audit.

Usage:
  python dev/probe_sequence_anchor_geometry.py CKPT MANIFEST --output out.json

The probe consumes one image/text pair at a time. Unlike the pooled spectrum
probe, every mean/covariance is computed inside that sample's valid sequence,
never across samples. It reports N_g, centered energy E_g, optional per-sequence
spectral summaries, online/anchor centered distance, and C7's direct loss.

Read-only: no optimizer step, memory observation, checkpoint write, or training
data augmentation. Frozen-anchor quality is descriptive evidence, not proof of
semantic correctness, parameter-gradient nonvanishing, or training benefit.
"""
import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, cfg_dict, load_blob, step_of  # noqa: E402
from training.losses import encode_with_frontend_capture  # noqa: E402


def _finite_float(value):
    value = float(value)
    return value if math.isfinite(value) else None


def distribution(values):
    """Count/min/quantiles for finite scalar observations; no imputation."""
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return {"count": 0}
    vals.sort()

    def q(p):
        if len(vals) == 1:
            return vals[0]
        pos = (len(vals) - 1) * p
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)

    return {
        "count": len(vals),
        "mean": _finite_float(statistics.fmean(vals)),
        "min": _finite_float(vals[0]),
        "p10": _finite_float(q(0.10)),
        "p50": _finite_float(q(0.50)),
        "p90": _finite_float(q(0.90)),
        "max": _finite_float(vals[-1]),
    }


def sequence_geometry(z, a, valid_z, valid_a, *, dead_threshold=0.02,
                      compute_spectrum=True):
    """Compute C7 quantities for B=1 tensors without mixing distinct samples."""
    if z.shape[0] != 1 or a.shape[0] != 1:
        raise ValueError("this audit expects B=1 so each sample is one sequence")
    mask = valid_z & valid_a
    mask_mismatch = int((valid_z != valid_a).sum().item())
    zf = z[mask].detach().float()
    af = a[mask].detach().float()
    n, d = zf.shape
    if n == 0:
        return {"n": 0, "d": int(d), "mask_mismatch_positions": mask_mismatch,
                "status": "empty_valid_sequence"}
    if d == 0:
        return {"n": int(n), "d": 0, "mask_mismatch_positions": mask_mismatch,
                "status": "zero_dimension"}

    zmean = zf.mean(dim=0)
    amean = af.mean(dim=0)
    rz = zf - zmean
    ra = af - amean
    denom = float(n * d)
    ez = float(rz.square().sum().item() / denom)
    ea = float(ra.square().sum().item() / denom)
    delta = rz - ra
    loss = float(delta.square().sum().item() / denom)
    cross = float((rz * ra).sum().item() / denom)
    identity_residual = abs(loss - (ez + ea - 2.0 * cross))
    out = {
        "n": int(n),
        "d": int(d),
        "mask_mismatch_positions": mask_mismatch,
        "online_mean_energy": float(zmean.square().mean().item()),
        "anchor_mean_energy": float(amean.square().mean().item()),
        "online_centered_energy": ez,
        "anchor_centered_energy": ea,
        "centered_cross": cross,
        "c7_loss": loss,
        "energy_identity_abs_residual": identity_residual,
        "anchor_exact_constant": bool(ea == 0.0),
        "rank_cap": int(min(d, n - 1)),
        "spectrum_status": "not_computed",
    }
    if not compute_spectrum:
        return out
    if n < 2:
        out["spectrum_status"] = "unavailable_n_lt_2"
        return out

    cov = ra.t() @ ra / float(n)
    ev = torch.linalg.eigvalsh(cov).clamp_min(0).flip(0)
    total = float(ev.sum().item())
    std = cov.diagonal().clamp_min(0).sqrt()
    out["anchor_std_med"] = float(std.median().item())
    out["anchor_dead_below_threshold_fraction"] = float(
        (std < dead_threshold).float().mean().item())
    if total <= 1e-12:
        out["spectrum_status"] = "zero_centered_energy"
        out["anchor_top1"] = None
        out["anchor_pr"] = None
        out["anchor_rank99"] = None
        return out

    p = ev / total
    pr = total * total / float(ev.square().sum().item())
    cumulative = ev.cumsum(0)
    rank99 = int((cumulative < 0.99 * total).sum().item() + 1)
    out.update({
        "spectrum_status": "valid",
        "anchor_top1": float(p[0].item()),
        "anchor_pr": float(pr),
        "anchor_rank99": min(d, rank99),
        "anchor_eigenvalue_total": total,
    })
    return out


def summarize_records(records, thresholds):
    """Aggregate per-sequence observations, never pooled token covariance."""
    eligible = [r for r in records if r.get("n", 0) >= 2]
    positive = [r for r in eligible if r["anchor_centered_energy"] > 0]
    ns = [r["n"] for r in records if r.get("n", 0) > 0]
    summary = {
        "sequences": len(records),
        "nonempty_sequences": len(ns),
        "n_tokens": int(sum(ns)),
        "n_distribution": distribution(ns),
        "singleton_sequences": sum(r.get("n", 0) == 1 for r in records),
        "empty_sequences": sum(r.get("n", 0) == 0 for r in records),
        "eligible_n_ge_2": len(eligible),
        "anchor_exact_constant_sequences": sum(
            bool(r.get("anchor_exact_constant", False)) for r in eligible),
        "anchor_energy_all_nonempty": distribution(
            r["anchor_centered_energy"] for r in records if r.get("n", 0) > 0),
        "anchor_energy_eligible": distribution(
            r["anchor_centered_energy"] for r in eligible),
        "online_energy_eligible": distribution(
            r["online_centered_energy"] for r in eligible),
        "c7_loss_eligible": distribution(r["c7_loss"] for r in eligible),
        "mean_energy_ratio_online_over_anchor": None,
        "low_anchor_energy": {},
        "spectrum_eligible": {
            "pr": distribution(r.get("anchor_pr") for r in eligible),
            "top1": distribution(r.get("anchor_top1") for r in eligible),
            "rank99": distribution(r.get("anchor_rank99") for r in eligible),
            "std_med": distribution(r.get("anchor_std_med") for r in eligible),
            "dead_fraction": distribution(
                r.get("anchor_dead_below_threshold_fraction") for r in eligible),
            "zero_centered_energy_sequences": sum(
                r.get("spectrum_status") == "zero_centered_energy" for r in eligible),
        },
        "max_energy_identity_abs_residual": max(
            (r.get("energy_identity_abs_residual", 0.0) for r in records),
            default=0.0),
        "mask_mismatch_positions": sum(
            r.get("mask_mismatch_positions", 0) for r in records),
    }
    mean_ea = summary["anchor_energy_eligible"].get("mean")
    mean_ez = summary["online_energy_eligible"].get("mean")
    if mean_ea is not None and mean_ea > 0 and mean_ez is not None:
        summary["mean_energy_ratio_online_over_anchor"] = mean_ez / mean_ea
    weighted_tokens = [r for r in records if r.get("n", 0) > 0]
    total_n = sum(r["n"] for r in weighted_tokens)
    if total_n > 0:
        summary["token_weighted"] = {
            "n": total_n,
            "anchor_centered_energy": sum(
                r["n"] * r["anchor_centered_energy"] for r in weighted_tokens) / total_n,
            "online_centered_energy": sum(
                r["n"] * r["online_centered_energy"] for r in weighted_tokens) / total_n,
            "c7_loss": sum(
                r["n"] * r["c7_loss"] for r in weighted_tokens) / total_n,
            "note": "sum_g N_g E_g / sum_g N_g; singleton zero geometry included",
        }
        wa = summary["token_weighted"]["anchor_centered_energy"]
        wz = summary["token_weighted"]["online_centered_energy"]
        summary["token_weighted"]["energy_ratio_online_over_anchor"] = (
            wz / wa if wa > 0 else None)
    for threshold in thresholds:
        key = f"{threshold:g}"
        low_all = [r for r in records if r.get("n", 0) > 0
                   and r["anchor_centered_energy"] <= threshold]
        low_eligible = [r for r in eligible
                        if r["anchor_centered_energy"] <= threshold]
        summary["low_anchor_energy"][key] = {
            "threshold": threshold,
            "all_nonempty_count": len(low_all),
            "all_nonempty_fraction": len(low_all) / max(1, len(ns)),
            "eligible_count": len(low_eligible),
            "eligible_fraction": len(low_eligible) / max(1, len(eligible)),
        }
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--split", choices=("eval", "train"), default="eval",
                    help="manifest data split; train audit uses augment=False")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--shuffle-buffer", type=int, default=0)
    ap.add_argument("--dead-std-threshold", type=float, default=0.02)
    ap.add_argument("--low-energy-thresholds", default="0.001,0.005,0.01")
    ap.add_argument("--no-spectrum", action="store_true",
                    help="只算 N/能量/距离，跳过逐序列 d×d 协方差特征分解")
    ap.add_argument("--space", choices=("z", "frontend"), default="z",
                    help="z=最终共同 Z（旧默认）；frontend=head 前 frontend.norm 输出")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA；该探针按 bf16 加载 checkpoint，并在 fp32 中统计")
    thresholds = [float(x) for x in a.low_energy_thresholds.split(",") if x.strip()]
    if any(x < 0 for x in thresholds):
        raise SystemExit("low-energy thresholds must be non-negative")
    if a.samples <= 0:
        raise SystemExit("--samples must be positive")

    started = time.time()
    device = torch.device("cuda")
    blob = load_blob(a.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.to(dtype=torch.bfloat16)
    if getattr(model, "anchor_image", None) is None:
        raise SystemExit("checkpoint/model 没有冻结 anchor，无法执行 C7 前提审计")
    pad_id = tok.pad_id
    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    if a.split not in man or not man[a.split]:
        raise SystemExit(f"manifest 缺少非空 split: {a.split}")
    gen = mixture_iterator(man[a.split], tok, pad_id, cfg.text_len, cfg.image_size,
                          seed=a.seed, shuffle_buffer=a.shuffle_buffer,
                          include_source=True, augment=False)
    for _ in range(a.skip):
        next(gen)

    records = {"image": [], "text": []}
    sources = {}
    with torch.no_grad():
        for sample_index in range(a.samples):
            img, ids, source = next(gen)
            img = img.unsqueeze(0).to(device, dtype=torch.bfloat16)
            ids = torch.as_tensor(ids).unsqueeze(0).to(device)
            sources[source] = sources.get(source, 0) + 1

            if a.space == "frontend":
                zi, vi, _mi, fi = encode_with_frontend_capture(model.image_online, img)
                zt, vt, _mt, ft = encode_with_frontend_capture(
                    model.text_online, ids, pad_id=pad_id)
                ai, avi, _mai, fai = encode_with_frontend_capture(model.anchor_image, img)
                at, atv, _mat, fat = encode_with_frontend_capture(
                    model.anchor_text, ids, pad_id=pad_id)
                zi, zt, ai, at = fi, ft, fai, fat
            else:
                zi, vi = model.image_online(img)
                zt, vt = model.text_online(ids, pad_id=pad_id)
                ai, avi = model.anchor_image(img)
                at, atv = model.anchor_text(ids, pad_id=pad_id)
            for modality, z, valid_z, anchor, valid_a in (
                    ("image", zi, vi, ai, avi),
                    ("text", zt, vt, at, atv)):
                rec = sequence_geometry(
                    z, anchor, valid_z, valid_a,
                    dead_threshold=a.dead_std_threshold,
                    compute_spectrum=not a.no_spectrum)
                rec.update({"sample_index": sample_index,
                            "data_index": sample_index + a.skip,
                            "source": source})
                records[modality].append(rec)

    cfgd = cfg_dict(blob) or {}
    out = {
        "schema": "sequence_anchor_geometry_v1",
        "space": a.space,
        "feature": "frontend.norm before head/core" if a.space == "frontend" else "final shared Z",
        "ckpt": a.ckpt,
        "checkpoint_step": step_of(blob),
        "samples": a.samples,
        "split": a.split,
        "seed": a.seed,
        "skip": a.skip,
        "shuffle_buffer": a.shuffle_buffer,
        "augment": False,
        "batch_size": 1,
        "sources": sources,
        "config": {k: cfgd.get(k) for k in (
            "dim", "image_size", "text_max_len", "text_frontend",
            "siglip2_text_model", "freeze_text_tower", "anchor_frozen",
            "token_anchor_weight", "gram_anchor_weight")},
        "dead_std_threshold": a.dead_std_threshold,
        "low_energy_thresholds": thresholds,
        "summary": {
            modality: summarize_records(recs, thresholds)
            for modality, recs in records.items()},
        "sequences": records,
        "elapsed_seconds": time.time() - started,
        "boundary": (
            "All means/covariances are within one sample's valid sequence. "
            "Per-sequence PR/top1/rank99 are not pooled-token covariance metrics "
            "and must be interpreted with rank cap min(d,N-1). Singleton sequences "
            "have zero centered geometry and provide no anti-collapse evidence. "
            "Frozen-anchor energy/spectrum does not prove semantic quality, "
            "parameter-gradient nonvanishing, training stability, or alignment."),
    }
    Path(a.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"ckpt": a.ckpt, "step": out["checkpoint_step"],
                      "samples": a.samples, "summary": out["summary"],
                      "elapsed_seconds": out["elapsed_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
