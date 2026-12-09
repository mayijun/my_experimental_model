#!/usr/bin/env python3
"""Offline feasibility audit for equal-weight sequence-mean FIFO memory.

Input is a feature file produced by probe_subspace_spectrum.py.  Samples are
ordered only within one fixed-checkpoint data stream; moving FIFO windows are
NOT real optimizer steps or encoder drift.  The audit therefore estimates
finite-window geometry/length sensitivity, not staleness across training.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dev.common.stats import covariance_spectrum  # noqa: E402


def fifo_windows(means, lengths, capacity, stride=1):
    """Yield (end_exclusive, rows, lengths) for full trailing windows."""
    g = means.shape[0]
    if capacity < 2 or capacity > g:
        return
    for end in range(capacity, g + 1, max(1, stride)):
        start = end - capacity
        yield end, means[start:end], lengths[start:end]


def bank_record(rows, lengths):
    g, d = rows.shape
    centered = rows.double() - rows.double().mean(0, keepdim=True)
    gram = centered.t() @ centered
    audit = covariance_spectrum(gram.float(), float(g))
    rank_cap = min(d, g - 1)
    mean_norm = float(rows.double().mean(0).norm())
    # Mean shift relative to total between-row RMS; descriptive only.
    rms = float(rows.double().square().mean().sqrt())
    result = {
        "g": g, "rank_cap": rank_cap, "valid": audit["valid"],
        "pr": float(audit["pr_over_d"] * d) if audit["valid"] else None,
        "pr_over_d": audit["pr_over_d"],
        "top1_energy": audit["top1_energy"],
        "rank99": audit["rank99"],
        "rank99_over_cap": (audit["rank99"] / rank_cap
                            if audit["rank99"] is not None and rank_cap > 0 else None),
        "min_eigenvalue": audit["min_eigenvalue"],
        "negative_eigenvalues": audit["negative_eigenvalues"],
        "mean_norm": mean_norm, "row_rms": rms,
        "length_mean": float(lengths.double().mean()),
        "length_min": int(lengths.min()), "length_max": int(lengths.max()),
        "length_std": float(lengths.double().std(unbiased=False)),
    }
    if g >= 2:
        x = lengths.double()
        xc = x - x.mean()
        result["length_corr_with_mean_norm"] = _corr(lengths, rows.double().norm(dim=1))
    return result


def _corr(x, y):
    x = x.double(); y = y.double()
    xc = x - x.mean(); yc = y - y.mean()
    den = xc.norm() * yc.norm()
    return float(torch.dot(xc, yc) / den) if den > 1e-20 else None


def length_extreme_subset(rows, lengths, capacity):
    """Keep the short and long halves as an explicit length-extreme control.

    This does NOT match lengths or estimate a length-corrected spectrum.  It
    only makes the contribution of length heterogeneity visible; returns None
    for odd capacities.
    """
    if capacity % 2 or rows.shape[0] != capacity:
        return None
    order = torch.argsort(lengths)
    keep = torch.cat([order[:capacity // 2], order[capacity // 2:]])
    return rows[keep], lengths[keep]


def summarize(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    if not values:
        return None
    values = sorted(values)
    return {"n": len(values), "median": values[len(values) // 2],
            "min": values[0], "max": values[-1]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("features")
    ap.add_argument("--capacities", type=int, nargs="+", default=[4, 8, 16, 32])
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    blob = torch.load(a.features, map_location="cpu", weights_only=False)
    samples = blob["samples"]
    output = {"schema": "c127_sequence_bank_feasibility_v1",
              "features": str(a.features), "boundary": (
                  "Fixed-checkpoint ordered eval stream only. FIFO windows are "
                  "not optimizer steps or encoder drift; no train-time staleness, "
                  "semantic benefit or independent sample adequacy is inferred."),
              "modalities": {}}
    for modality in ("image", "text"):
        means = torch.stack([s[f"{modality}_mean"].float() for s in samples])
        lengths = torch.tensor([s[f"{modality}_length"] for s in samples])
        mod = {"n_samples": len(samples), "capacities": {}}
        for capacity in a.capacities:
            records = []
            for end, rows, lens in fifo_windows(means, lengths, capacity, a.stride):
                rec = {"end": end, **bank_record(rows, lens)}
                extremes = length_extreme_subset(rows, lens, capacity)
                if extremes is not None:
                    mrows, mlens = extremes
                    rec["length_extreme_control"] = bank_record(mrows, mlens)
                records.append(rec)
            if not records:
                continue
            cap_summary = {"windows": len(records)}
            for key in ("pr", "pr_over_d", "top1_energy", "rank99",
                        "rank99_over_cap", "min_eigenvalue", "mean_norm",
                        "length_corr_with_mean_norm"):
                cap_summary[key] = summarize([r.get(key) for r in records])
            cap_summary["last"] = records[-1]
            mod["capacities"][str(capacity)] = {"summary": cap_summary, "records": records}
        output["modalities"][modality] = mod
    Path(a.output).write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    for modality, mod in output["modalities"].items():
        print("\n", modality)
        for cap, data in mod["capacities"].items():
            s = data["summary"]
            print("G", cap, "windows", s["windows"],
                  "PR/d med", s["pr_over_d"] and round(s["pr_over_d"]["median"], 5),
                  "rank99 med", s["rank99"] and s["rank99"]["median"],
                  "top1 med", s["top1_energy"] and round(s["top1_energy"]["median"], 4),
                  "len-cos med", s["length_corr_with_mean_norm"] and round(
                      s["length_corr_with_mean_norm"]["median"], 3))
    print("WROTE", a.output)


if __name__ == "__main__":
    main()
