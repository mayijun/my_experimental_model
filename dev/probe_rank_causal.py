#!/usr/bin/env python3
"""C186 (proposed as C185): causal spectral-shape interventions on text q.

Read-only CE32 evaluation with fixed masked ids, image sources, targets and
decoder.  A calibration window (skip64, disjoint from skip0/32 evaluation)
defines each checkpoint/core's mean, eigenvectors and target spectrum.  Only
CE-target text rows of q are transformed before the fixed reader.  No training
or production configuration is changed.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import text_content_mask  # noqa: E402
from dev.common.stats import covariance_spectrum  # noqa: E402
from dev.probe_reader_scale_counterfactual import (  # noqa: E402
    ce_from_read, set_core_attention_position, set_reader_position, summarize,
)
from inference.run import load_checkpoint  # noqa: E402


def target_mask(ids, tok, pad_id):
    valid = ids != pad_id
    content = text_content_mask(ids, tok, pad_id)
    pos = content.long().cumsum(1) - 1
    target = content & (pos[0] % 2 == 1) & (content.sum() >= 4)
    return valid, target


def all_mask_query(ids, valid, mask_id):
    """Hide every valid text position while retaining padding identities."""
    return ids.masked_fill(valid, mask_id)


def collect_samples(model, cfg, tok, manifest, skip, count, device):
    pad_id = tok.pad_id
    gen = mixture_iterator(manifest["eval"], tok, pad_id, cfg.text_len, cfg.image_size,
                           seed=123, shuffle_buffer=0, include_source=True, augment=False)
    for _ in range(skip):
        next(gen)
    dtype = next(model.image_online.parameters()).dtype
    samples = []
    raw_index = skip
    with torch.no_grad():
        while len(samples) < count:
            img, ids, source = next(gen)
            this_raw_index = raw_index
            raw_index += 1
            ids = torch.as_tensor(ids).unsqueeze(0).to(device)
            valid, target = target_mask(ids, tok, pad_id)
            if not target.any():
                continue
            image = img.unsqueeze(0).to(device, dtype=dtype)
            zi, vi = model.image_online(image)
            # Strict all-mask query: labels remain only in ``ids`` for the
            # decoder; every valid text position is hidden before q encoding.
            query_ids = all_mask_query(ids, valid, tok.mask_id)
            samples.append({"ids": ids, "query_ids": query_ids,
                            "valid": valid[0], "target": target[0],
                            "source": str(source), "raw_index": this_raw_index,
                            "zi": zi, "vi": vi})
    return samples


def encode_q(model, sample, core_position, pad_id):
    set_core_attention_position(model, core_position)
    with torch.no_grad():
        q, _ = model.text_online(sample["query_ids"], pad_id=pad_id)
    return q


def fit_spectrum(rows, rng_seed=186):
    """rows [N,d] target-position q values; all fit state is fp32 on device."""
    x = rows.detach().float()
    n, d = x.shape
    mu = x.mean(0)
    xc = x - mu
    C = xc.t() @ xc / max(n, 1)
    C = 0.5 * (C + C.t())
    lam, U = torch.linalg.eigh(C)
    lam = lam.clamp_min(0)
    positive = lam[lam > max(float(lam.max()), 1e-12) * 1e-5]
    weak_floor = float(positive.median()) if positive.numel() else 0.0
    return {"n": n, "d": d, "mu": mu, "lam": lam, "U": U,
            "trace": float(lam.sum()), "weak_floor": weak_floor,
            "positive_count": int(positive.numel()), "seed": rng_seed}


def resized_quantiles(target_lam, d):
    """Map another checkpoint's sorted spectrum to d ranks by linear quantiles."""
    x = target_lam.detach().float()
    if x.numel() == d:
        return x.clone()
    pos = torch.linspace(0, x.numel() - 1, d, device=x.device)
    lo = pos.floor().long().clamp(0, x.numel() - 1)
    hi = pos.ceil().long().clamp(0, x.numel() - 1)
    w = pos - lo.float()
    return x[lo] * (1 - w) + x[hi] * w


def target_lambda(mode, fit, other=None, top_k=8):
    lam = fit["lam"].clone()
    d = lam.numel()
    if mode == "trace_match":
        if other is None:
            raise ValueError("trace_match needs other spectrum")
        total = other["trace"]
        return lam * (total / max(float(lam.sum()), 1e-12))
    if mode == "topflatten":
        k = min(top_k, d)
        cutoff = lam[d - k].clamp_min(1e-12)
        lam[d - k:] = torch.minimum(lam[d - k:], cutoff)
    elif mode == "weakboost":
        eps = max(float(lam.max()), 1e-12) * 1e-5
        positive_idx = torch.nonzero(lam > eps, as_tuple=False).flatten()
        # Sorted eigenvalues put the numerical null space first.  "Lower half"
        # must therefore mean the lower half of *positive* eigenvalues, not
        # d//2 coordinates (which would be entirely null when n_rows << d).
        weak_count = positive_idx.numel() // 2
        if weak_count and fit["weak_floor"] > 0:
            weak = positive_idx[:weak_count]
            lam[weak] = torch.maximum(
                lam[weak], lam[weak] * 0 + 0.5 * fit["weak_floor"])
    elif mode == "target_eigenvalues":
        if other is None:
            raise ValueError("target_eigenvalues needs other spectrum")
        lam = resized_quantiles(other["lam"], d)
    else:
        return lam
    # Shape interventions other than trace_match preserve the source total
    # trace; this prevents an accidental global energy confound.
    lam *= fit["trace"] / max(float(lam.sum()), 1e-12)
    return lam


class SpectralTransform:
    def __init__(self, mode, fit, other=None, seed=186, top_k=8):
        self.mode = mode
        self.base_mode = mode.removesuffix("_rowenergy")
        self.row_energy_match = mode.endswith("_rowenergy")
        self.fit = fit
        lam = fit["lam"]
        d = lam.numel()
        self.target_lam = target_lambda(self.base_mode, fit, other, top_k=top_k)
        eps = max(float(lam.max()), 1e-12) * 1e-5
        if self.base_mode in ("trace_match", "topflatten", "weakboost",
                              "target_eigenvalues"):
            ratio = self.target_lam / lam.clamp_min(eps)
            self.scales = ratio.sqrt().clamp(max=100.0)
            self.scales[lam <= eps] = 1.0
        else:
            self.scales = torch.ones(d, device=lam.device)
        # Optional per-row chord norm for energy-preserving random tangent
        # rotation; the caller matches it to weakboost on the same query.
        self.random_delta_norm = None

    def apply_rows(self, q, rows):
        """q [1,L,d]; rows [M,d] at target positions. Return transformed rows."""
        mode = self.base_mode
        if mode == "identity":
            return rows
        x = rows.float()
        mu = self.fit["mu"]
        xc = x - mu
        U = self.fit["U"]
        if mode == "null_noise":
            # Add fixed-seed noise only in near-null eigen-directions.  The
            # per-row RMS is calibrated to the weakboost perturbation norm.
            lam = self.fit["lam"]
            eps = max(float(lam.max()), 1e-12) * 1e-5
            null = lam <= eps
            if not null.any():
                return rows
            g = torch.Generator(device="cpu").manual_seed(
                1860 + getattr(self, "query_seed", 0) * 1009 + x.size(0))
            coeff = torch.randn(x.size(0), null.sum(), generator=g, device="cpu").to(x.device)
            noise = coeff @ U[:, null].t()
            # Per-row RMS is set by the caller from the matched weakboost
            # perturbation on this same query.
            rms_value = getattr(self, "null_rms", 0.0)
            if not torch.is_tensor(rms_value) and rms_value <= 0:
                return rows
            noise *= (rms_value / noise.square().mean(-1).sqrt().clamp_min(1e-12))[:, None]
            return rows + noise.to(rows.dtype)
        coeff = xc @ U
        if mode == "random_direction":
            rms_value = getattr(self, "random_delta_rms", None)
            if rms_value is None:
                return rows
            # randn_like cannot take a generator; draw on CPU only for the
            # tiny target-row matrix and move it to the query device.
            g = torch.Generator(device="cpu").manual_seed(
                2860 + getattr(self, "query_seed", 0) * 1009 + x.size(0))
            delta = torch.randn(coeff.shape, generator=g, device="cpu").to(x.device)
            # Random planar rotation in span(c, u), where u is orthogonal to
            # c.  This preserves ||c|| exactly.  For chord D=||yc-c|| and
            # R=||c||, D^2=2R^2(1-cos(theta)); cos is clamped only if the
            # requested D exceeds the maximum chord 2R.
            norm_c = coeff.norm(dim=-1, keepdim=True)
            nonzero = norm_c > 1e-12
            proj = (delta * coeff).sum(-1, keepdim=True) / norm_c.square().clamp_min(1e-12)
            u = delta - coeff * torch.where(nonzero, proj, torch.zeros_like(proj))
            u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            rms = torch.as_tensor(rms_value, dtype=x.dtype, device=x.device).reshape(-1, 1)
            target_chord_sq = rms.square() * coeff.size(-1)
            cos_theta = (1 - target_chord_sq /
                         (2 * norm_c.square().clamp_min(1e-12))).clamp(-1.0, 1.0)
            sin_theta = (1 - cos_theta.square()).sqrt()
            rotated = cos_theta * coeff + sin_theta * norm_c * u
            # Exactly zero-centered rows have no rotation plane; give them the
            # requested random chord directly (their original norm is zero).
            zero_row = ~nonzero
            rotated = torch.where(
                nonzero, rotated, rms * math.sqrt(coeff.size(-1)) * u)
            yc = rotated @ U.t()
        elif mode in ("trace_match", "topflatten", "weakboost", "target_eigenvalues"):
            yc = (coeff * self.scales) @ U.t()
        else:
            raise ValueError(mode)
        if self.row_energy_match:
            original_norm = xc.norm(dim=-1, keepdim=True)
            new_norm = yc.norm(dim=-1, keepdim=True)
            yc = yc * (original_norm / new_norm.clamp_min(1e-12))
        return (mu + yc).to(rows.dtype)


def moments_init(d, device):
    return {"n": 0, "sum": torch.zeros(d, device=device, dtype=torch.float64),
            "gram": torch.zeros(d, d, device=device, dtype=torch.float64)}


def moments_add(m, x):
    x = x.double()
    m["n"] += x.size(0)
    m["sum"] += x.sum(0)
    m["gram"] += x.t() @ x


def moments_result(m):
    n = max(m["n"], 1)
    C = m["gram"] / n - torch.outer(m["sum"], m["sum"]) / (n * n)
    C = 0.5 * (C + C.t())
    # ``C`` is already the population covariance C/n.  covariance_spectrum
    # divides its argument by n once more, so pass n=1 here.
    out = covariance_spectrum(C.float(), 1)
    out["rows"] = m["n"]
    mean = m["sum"] / n
    out["mean_vector_sq_over_d"] = float(mean.square().mean())
    return out


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pre_ckpt")
    ap.add_argument("post_ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--window-skip", type=int, required=True)
    ap.add_argument("--eval-samples", type=int, default=32)
    ap.add_argument("--calibration-skip", type=int, default=64)
    ap.add_argument("--calibration-samples", type=int, default=32)
    ap.add_argument("--candidate-batch", type=int, default=8)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    man = json.loads(Path(a.manifest).read_text())
    models = {}
    cfgs = {}
    toks = {}
    for arm, path in (("pre", a.pre_ckpt), ("post", a.post_ckpt)):
        model, cfg, tok = load_checkpoint(path, device)
        model.eval()
        set_reader_position(model, arm)
        models[arm], cfgs[arm], toks[arm] = model, cfg, tok

    # Calibration is independent of the requested evaluation window.
    fits = {}
    for arm in ("pre", "post"):
        model, cfg, tok = models[arm], cfgs[arm], toks[arm]
        cal = collect_samples(model, cfg, tok, man, a.calibration_skip,
                              a.calibration_samples, device)
        rows = []
        for s in cal:
            q = encode_q(model, s, arm, tok.pad_id)
            rows.append(q[0][s["target"]].float())
        fits[arm] = fit_spectrum(torch.cat(rows, 0))
        fits[arm]["raw_indices"] = [s["raw_index"] for s in cal]
        print("FIT", arm, fits[arm]["n"], "trace", fits[arm]["trace"],
              "positive", fits[arm]["positive_count"], "floor", fits[arm]["weak_floor"], flush=True)

    samples = {}
    for arm in ("pre", "post"):
        samples[arm] = collect_samples(models[arm], cfgs[arm], toks[arm], man,
                                       a.window_skip, a.eval_samples, device)
        overlap = set(samples[arm][j]["raw_index"] for j in range(len(samples[arm])))
        overlap &= set(fits[arm]["raw_indices"])
        if overlap:
            raise ValueError(f"calibration/eval overlap for {arm}: {sorted(overlap)}")
    variants = ["identity", "trace_match", "topflatten", "weakboost",
                "target_eigenvalues", "random_direction", "null_noise",
                "topflatten_rowenergy", "weakboost_rowenergy",
                "target_eigenvalues_rowenergy",
                "same_weight_other_core", "full_other_q"]
    spectral_modes = ["trace_match", "topflatten", "weakboost",
                      "target_eigenvalues", "random_direction", "null_noise",
                      "topflatten_rowenergy", "weakboost_rowenergy",
                      "target_eigenvalues_rowenergy"]
    source_controls = ["shuffle_source", "zero_source", "invalid_source"]
    plans = {(arm, mode): SpectralTransform(mode, fits[arm],
                                            fits["post" if arm == "pre" else "pre"])
             for arm in ("pre", "post") for mode in spectral_modes}
    records = []
    moments = {(arm, v): moments_init(cfgs[arm].dim, device)
               for arm in ("pre", "post") for v in variants}
    for qi in range(a.eval_samples):
        s = samples["pre"][qi]
        if not torch.equal(s["ids"], samples["post"][qi]["ids"]):
            raise ValueError(f"query token mismatch between arms at index {qi}")
        qs = {}
        for arm in ("pre", "post"):
            model = models[arm]
            q_native = encode_q(model, s, arm, toks[arm].pad_id)
            q_other_core = encode_q(model, s, "post" if arm == "pre" else "pre",
                                    toks[arm].pad_id)
            qs[arm] = {"identity": q_native, "same_weight_other_core": q_other_core}
        # Full cross-checkpoint q swap uses identical deterministic all-mask ids.
        if a.pre_ckpt == a.post_ckpt:
            qs["pre"]["full_other_q"] = qs["pre"]["same_weight_other_core"]
            qs["post"]["full_other_q"] = qs["post"]["same_weight_other_core"]
        else:
            qs["pre"]["full_other_q"] = qs["post"]["identity"]
            qs["post"]["full_other_q"] = qs["pre"]["identity"]
        perturbation_rms = {}
        for arm in ("pre", "post"):
            other = "post" if arm == "pre" else "pre"
            q0 = qs[arm]["identity"]
            rows = q0[0][s["target"]]
            weak = plans[(arm, "weakboost")]
            weak_rows = weak.apply_rows(q0, rows)
            weak_delta_rms = (weak_rows.float() - rows.float()).square().mean(-1).sqrt()
            weak_rms = float(weak_delta_rms.mean())
            perturbation_rms[arm] = {"weakboost": weak_rms}
            for mode in spectral_modes:
                tr = plans[(arm, mode)]
                # Match random/null controls to each target row's weakboost
                # perturbation RMS.  U/scales remain calibration-fixed.
                tr.query_seed = qi
                if mode == "null_noise":
                    tr.null_rms = weak_delta_rms
                if mode == "random_direction":
                    tr.random_delta_rms = weak_delta_rms
                q = q0.clone()
                q[0][s["target"]] = tr.apply_rows(q0, rows)
                qs[arm][mode] = q
                if mode in ("random_direction", "null_noise"):
                    new_rows = q[0][s["target"]].float()
                    perturbation_rms[arm][mode] = float(
                        (new_rows - rows.float()).square().mean(-1).sqrt().mean())
            for name, q in qs[arm].items():
                moments_add(moments[(arm, name)], q[0][s["target"]])
                if name in spectral_modes:
                    old = rows.float() - fits[arm]["mu"]
                    new = q[0][s["target"]].float() - fits[arm]["mu"]
                    old_rms = old.square().mean(-1).sqrt().clamp_min(1e-12)
                    new_rms = new.square().mean(-1).sqrt()
                    perturbation_rms[arm][name + "_row_energy_ratio"] = float(
                        (new_rms / old_rms).mean())
        row = {"index": qi, "raw_index": s["raw_index"], "source": s["source"],
               "target_tokens": int(s["target"].sum()),
               "perturbation_rms": perturbation_rms, "variants": {}}
        for arm in ("pre", "post"):
            model = models[arm]
            row["variants"][arm] = {}
            for name, q in qs[arm].items():
                ces = []
                controls = {k: [] for k in source_controls}
                arm_samples = samples[arm]
                for start in range(0, len(arm_samples), a.candidate_batch):
                    stop = min(start + a.candidate_batch, len(arm_samples))
                    count = stop - start
                    qb = q.expand(count, -1, -1)
                    vb = s["valid"].unsqueeze(0).expand(count, -1)
                    tb = s["target"].unsqueeze(0).expand(count, -1)
                    zb = torch.cat([arm_samples[j]["zi"] for j in range(start, stop)], 0)
                    zvb = torch.cat([arm_samples[j]["vi"] for j in range(start, stop)], 0)
                    read = model.txt_from_img(qb, zb, q_valid=vb, source_valid=zvb)
                    ce = ce_from_read(model, cfgs[arm], read, s["ids"], vb, tb, False)
                    ces.extend(ce.float().cpu().tolist())
                    if name == "identity":
                        for control in source_controls:
                            if control == "zero_source":
                                zc, vbc = torch.zeros_like(zb), zvb
                            elif control == "shuffle_source":
                                # Fixed derangement within the candidate bank;
                                # candidate order and clean labels stay fixed.
                                n_bank = len(arm_samples)
                                perm = [(j + max(1, n_bank // 2)) % n_bank
                                        for j in range(start, stop)]
                                zc = torch.cat([arm_samples[j]["zi"] for j in perm], 0)
                                vbc = torch.cat([arm_samples[j]["vi"] for j in perm], 0)
                            else:
                                zc = zb
                                vbc = torch.zeros_like(zvb, dtype=torch.bool)
                            rc = model.txt_from_img(qb, zc, q_valid=vb, source_valid=vbc)
                            cc = ce_from_read(model, cfgs[arm], rc, s["ids"], vb, tb, False)
                            controls[control].extend(cc.float().cpu().tolist())
                row["variants"][arm][name] = ces
                for control, values in controls.items():
                    if values:
                        row["variants"][arm][control] = values
        records.append(row)
        if (qi + 1) % 8 == 0:
            print("QUERY", qi + 1, flush=True)

    eval_variants = variants + source_controls
    result = {"schema": "c186_rank_causal_v1", "window_skip": a.window_skip,
              "calibration_skip": a.calibration_skip, "n": len(records),
              "variants": eval_variants, "spectral_variants": variants,
              "records": records,
              "manipulation": {arm: {v: moments_result(moments[(arm, v)])
                                     for v in variants} for arm in ("pre", "post")},
              "args": vars(a),
              "checkpoints": {"pre": a.pre_ckpt, "post": a.post_ckpt},
              "calibration": {
                  arm: {**{k: v for k, v in fits[arm].items()
                           if k not in ("mu", "lam", "U")},
                        "eigenvalues": fits[arm]["lam"].cpu().tolist()}
                  for arm in fits},
              "boundary": ("Calibration eigenvectors/spectra from skip64; target-only q "
                           "transforms. Rank99 is aggregate, not a scalar cause. Null/noise "
                           "and zero-space limits apply; full_other_q changes content/direction "
                           "as well as spectrum. No training or semantic recovery claim.")}
    for arm in ("pre", "post"):
        result.setdefault("summary", {})[arm] = {}
        for name in eval_variants:
            rows = [summarize(r["variants"][arm][name], i) for i, r in enumerate(records)]
            result["summary"][arm][name] = {
                "top1": sum(x["top1"] for x in rows),
                "top3": sum(x["top3"] for x in rows),
                "rank0_mean": sum(x["rank0"] for x in rows) / len(rows),
                "own_ce_mean": sum(x["own"] for x in rows) / len(rows),
                "other_minus_own_mean": sum(x["other_minus_own"] for x in rows) / len(rows),
            }
            for i, r in enumerate(records):
                r.setdefault("summary", {}).setdefault(arm, {})[name] = rows[i]
    Path(a.output).write_text(json.dumps(result, indent=2) + "\n")
    print("WROTE", a.output)


if __name__ == "__main__":
    main()
