#!/usr/bin/env python3
"""Offline paired analysis for probe_rank_causal JSON outputs.

Inputs are explicit NAME=PATH pairs (for example skip0=.../a.json).  No run,
checkpoint, window or remote path is a built-in default.  The output contains
per-query paired deltas, deterministic query bootstrap intervals and pooled
stratified estimates across the supplied windows.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def summarize_ce(ces, own):
    other = [v for j, v in enumerate(ces) if j != own]
    order = sorted(range(len(ces)), key=lambda j: ces[j])
    return {
        "own": float(ces[own]),
        "other": mean(other),
        "margin": mean(other) - float(ces[own]),
        "rank": order.index(own),
        "top1": int(order[0] == own),
        "top3": int(own in order[:3]),
    }


def bootstrap_stratified(groups, value_fn, seed, samples=4000):
    """Resample queries within each window; return mean and percentile CI."""
    rng = random.Random(seed)
    indexed = []
    for gi, rows in enumerate(groups):
        if not rows:
            continue
        values = [value_fn(r) for r in rows]
        indexed.append(values)
    point = mean([v for values in indexed for v in values])
    if not indexed:
        return {"mean": None, "ci95": None}
    means = []
    for _ in range(samples):
        total = 0.0
        count = 0
        for values in indexed:
            n = len(values)
            total += sum(values[rng.randrange(n)] for _ in range(n))
            count += n
        means.append(total / count)
    means.sort()
    lo = means[int(0.025 * (samples - 1))]
    hi = means[int(0.975 * (samples - 1))]
    return {"mean": point, "ci95": [lo, hi]}


def stable_seed(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def analyze_input(label, data, expected_candidates):
    rows = []
    errors = []
    n = len(data["records"])
    for i, rec in enumerate(data["records"]):
        if int(rec["index"]) != i:
            errors.append(f"nonsequential record index at {i}")
        for arm in ("pre", "post"):
            variants = rec["variants"][arm]
            base = variants["identity"]
            if expected_candidates and len(base) != expected_candidates:
                errors.append(f"{label}/{i}/{arm}: {len(base)} candidates")
            if not all(math.isfinite(float(x)) for x in base):
                errors.append(f"{label}/{i}/{arm}: nonfinite identity CE")
            b = summarize_ce(base, i)
            for variant, ces in variants.items():
                if len(ces) != len(base):
                    errors.append(f"{label}/{i}/{arm}/{variant}: length mismatch")
                if not all(math.isfinite(float(x)) for x in ces):
                    errors.append(f"{label}/{i}/{arm}/{variant}: nonfinite CE")
                s = summarize_ce(ces, i)
                l1 = mean([abs(float(x) - float(y)) for x, y in zip(ces, base)])
                rows.append({
                    "window": label, "arm": arm, "variant": variant,
                    "index": i, "raw_index": rec.get("raw_index"),
                    "target_tokens": rec.get("target_tokens"),
                    "baseline_own": b["own"], "baseline_other": b["other"],
                    "baseline_margin": b["margin"], "baseline_rank": b["rank"],
                    "baseline_top1": b["top1"],
                    "own": s["own"], "other": s["other"],
                    "margin": s["margin"], "rank": s["rank"],
                    "top1": s["top1"], "top3": s["top3"],
                    "delta_own": s["own"] - b["own"],
                    "delta_other": s["other"] - b["other"],
                    "delta_margin": s["margin"] - b["margin"],
                    "delta_rank": s["rank"] - b["rank"],
                    "top1_gained": int(s["top1"] and not b["top1"]),
                    "top1_lost": int(b["top1"] and not s["top1"]),
                    "candidate_ce_l1": l1,
                })
    if errors:
        raise ValueError("; ".join(errors[:12]))
    return rows


def summarize_rows(rows, seed, bootstrap_samples):
    out = {}
    keys = sorted({(r["arm"], r["variant"]) for r in rows})
    for arm, variant in keys:
        subset = [r for r in rows if r["arm"] == arm and r["variant"] == variant]
        by_window = {}
        windows = sorted({r["window"] for r in subset})
        for window in windows:
            wr = [r for r in subset if r["window"] == window]
            by_window[window] = {
                "n": len(wr),
                "top1": sum(r["top1"] for r in wr),
                "baseline_top1": sum(r["baseline_top1"] for r in wr),
                "top1_gained": sum(r["top1_gained"] for r in wr),
                "top1_lost": sum(r["top1_lost"] for r in wr),
                "top3": sum(r["top3"] for r in wr),
                "own_mean": mean([r["own"] for r in wr]),
                "other_mean": mean([r["other"] for r in wr]),
                "margin_mean": mean([r["margin"] for r in wr]),
                "rank0_mean": mean([r["rank"] for r in wr]),
                "delta_own_mean": mean([r["delta_own"] for r in wr]),
                "delta_other_mean": mean([r["delta_other"] for r in wr]),
                "delta_margin_mean": mean([r["delta_margin"] for r in wr]),
                "delta_rank_mean": mean([r["delta_rank"] for r in wr]),
                "margin_improved": sum(r["delta_margin"] > 0 for r in wr),
                "rank_improved": sum(r["delta_rank"] < 0 for r in wr),
                "rank_worsened": sum(r["delta_rank"] > 0 for r in wr),
                "candidate_ce_l1_mean": mean([r["candidate_ce_l1"] for r in wr]),
            }
            for metric in ("delta_own", "delta_other", "delta_margin", "delta_rank"):
                ci = bootstrap_stratified([wr], lambda r, m=metric: r[m],
                                          stable_seed(f"{seed}:{arm}:{variant}:{window}:{metric}"),
                                          bootstrap_samples)
                by_window[window][metric + "_ci95"] = ci["ci95"]
        groups = [[r for r in subset if r["window"] == w] for w in windows]
        base_seed = stable_seed(f"{seed}:{arm}:{variant}")
        pooled = {"n": len(subset), "windows": windows}
        for metric in ("delta_own", "delta_other", "delta_margin", "delta_rank"):
            ci = bootstrap_stratified(groups, lambda r, m=metric: r[m],
                                      base_seed + len(metric), bootstrap_samples)
            pooled[metric + "_mean"] = ci["mean"]
            pooled[metric + "_ci95"] = ci["ci95"]
        pooled.update({
            "top1": sum(r["top1"] for r in subset),
            "baseline_top1": sum(r["baseline_top1"] for r in subset),
            "top1_gained": sum(r["top1_gained"] for r in subset),
            "top1_lost": sum(r["top1_lost"] for r in subset),
            "margin_improved": sum(r["delta_margin"] > 0 for r in subset),
            "candidate_ce_l1_mean": mean([r["candidate_ce_l1"] for r in subset]),
        })
        out[f"{arm}/{variant}"] = {"by_window": by_window, "pooled": pooled}
    return out


def analyze_contrasts(rows, specs, seed, bootstrap_samples):
    index = {(r["window"], r["arm"], r["index"], r["variant"]): r for r in rows}
    result = {}
    for spec in specs:
        try:
            arm, va, vb = spec.split(":", 2)
        except ValueError as exc:
            raise ValueError("contrast must be ARM:VARIANT_A:VARIANT_B") from exc
        keys = sorted({(w, i) for (w, a, i, v) in index if a == arm and v == va})
        by_window_rows = {}
        for window, qi in keys:
            a = index.get((window, arm, qi, va))
            b = index.get((window, arm, qi, vb))
            if a is None or b is None:
                continue
            by_window_rows.setdefault(window, []).append({
                "index": qi,
                "contrast_margin": a["delta_margin"] - b["delta_margin"],
                "contrast_own": a["delta_own"] - b["delta_own"],
                "contrast_rank": a["delta_rank"] - b["delta_rank"],
                "contrast_top1": a["top1"] - b["top1"],
            })
        windows = sorted(by_window_rows)
        groups = [by_window_rows[w] for w in windows]
        item = {"a": va, "b": vb, "arm": arm, "by_window": {}}
        for w, wr in by_window_rows.items():
            item["by_window"][w] = {
                "n": len(wr),
                "margin_mean_a_minus_b": mean([r["contrast_margin"] for r in wr]),
                "own_mean_a_minus_b": mean([r["contrast_own"] for r in wr]),
                "rank_mean_a_minus_b": mean([r["contrast_rank"] for r in wr]),
                "top1_a_minus_b": sum(r["contrast_top1"] for r in wr),
            }
        item["pooled"] = {"n": sum(len(g) for g in groups), "windows": windows}
        for metric in ("margin", "own", "rank", "top1"):
            ci = bootstrap_stratified(groups, lambda r, m=metric: r["contrast_" + m],
                                      stable_seed(f"{seed}:contrast:{arm}:{va}:{vb}:{metric}"),
                                      bootstrap_samples)
            item["pooled"][metric + "_mean_a_minus_b"] = ci["mean"]
            item["pooled"][metric + "_ci95"] = ci["ci95"]
        result[f"{arm}/{va}_minus_{vb}"] = item
    return result


def manipulation_table(inputs):
    out = {}
    for label, data in inputs:
        out[label] = {"calibration": data.get("calibration", {}),
                      "arms": {}}
        for arm, variants in data.get("manipulation", {}).items():
            base = variants.get("identity", variants.get("identity:attn", {}))
            out[label]["arms"][arm] = {}
            for variant, m in variants.items():
                item = dict(m)
                base_key = "identity:attn" if variant.endswith(":attn") else (
                    "identity:residual" if variant.endswith(":residual") else "identity")
                base = variants.get(base_key, {})
                for key in ("rank99", "pr_over_d", "top1_energy", "total_trace"):
                    bv, mv = base.get(key), m.get(key)
                    if isinstance(bv, (int, float)) and isinstance(mv, (int, float)):
                        item["delta_" + key] = mv - bv
                rms = []
                for rec in data["records"]:
                    value = rec.get("perturbation_rms", {}).get(arm, {}).get(variant)
                    if value is None:
                        value = rec.get("perturbation", {}).get(arm, {}).get(variant)
                    if value is not None:
                        rms.append(value)
                item["query_perturbation_rms_mean"] = mean(rms)
                out[label]["arms"][arm][variant] = item
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", action="append", required=True,
                    help="LABEL=path/to/raw.json; repeat for each window")
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--output-csv", required=True)
    ap.add_argument("--output-queries", required=True)
    ap.add_argument("--expected-candidates", type=int, default=32)
    ap.add_argument("--bootstrap-samples", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=186)
    ap.add_argument("--contrast", action="append", default=[],
                    help="ARM:VARIANT_A:VARIANT_B; repeat for direct paired contrasts")
    a = ap.parse_args()
    inputs = []
    rows = []
    for spec in a.input:
        label, path = spec.split("=", 1)
        data = load(path)
        inputs.append((label, data))
        rows.extend(analyze_input(label, data, a.expected_candidates))
    result = {
        "schema": "c186_paired_analysis_v1",
        "inputs": [{"label": label, "path": spec.split("=", 1)[1],
                    "n": len(data["records"]),
                    "window_skip": data.get("window_skip"),
                    "calibration_skip": data.get("calibration_skip"),
                    "checkpoints": data.get("checkpoints"),
                    "args": data.get("args")}
                   for spec, (label, data) in zip(a.input, inputs)],
        "bootstrap": {"samples": a.bootstrap_samples, "seed": a.seed,
                      "scheme": "within-window query resampling; percentile 95%"},
        "paired": summarize_rows(rows, a.seed, a.bootstrap_samples),
        "contrasts": analyze_contrasts(rows, a.contrast, a.seed,
                                        a.bootstrap_samples),
        "manipulation": manipulation_table(inputs),
        "boundary": ("Descriptive fixed-query paired intervals, not independent "
                     "training-seed inference. Many variants are exploratory and "
                     "CIs are unadjusted for multiplicity. Rank99 is an aggregate "
                     "covariance statistic; null-space and finite-n limits apply."),
    }
    Path(a.output_json).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    fields = ["window", "arm", "variant", "n", "baseline_top1", "top1",
              "top1_gained", "top1_lost", "top3", "own_mean", "other_mean",
              "margin_mean", "rank0_mean", "delta_own_mean", "delta_other_mean",
              "delta_margin_mean", "delta_rank_mean", "margin_improved",
              "rank_improved", "rank_worsened", "candidate_ce_l1_mean",
              "delta_own_ci95", "delta_other_ci95", "delta_margin_ci95",
              "delta_rank_ci95"]
    with Path(a.output_csv).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for key, item in result["paired"].items():
            arm, variant = key.split("/", 1)
            for window, s in item["by_window"].items():
                row = {"window": window, "arm": arm, "variant": variant}
                for field in fields[3:]:
                    value = s.get(field)
                    if isinstance(value, list):
                        value = json.dumps(value)
                    row[field] = value
                w.writerow(row)
    qfields = list(rows[0].keys()) if rows else []
    with Path(a.output_queries).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=qfields)
        w.writeheader()
        w.writerows(rows)
    for key, item in result["paired"].items():
        if "/identity" in key:
            continue
        pooled = item["pooled"]
        dm = pooled["delta_margin_mean"]
        ci = pooled["delta_margin_ci95"] or [None, None]
        print("%-38s top1 %s→%s dOwn=%+.6f dMargin=%+.6f CI[%+.6f,%+.6f] L1=%.6f" % (
            key, pooled["baseline_top1"], pooled["top1"],
            pooled["delta_own_mean"], dm, ci[0], ci[1],
            pooled["candidate_ce_l1_mean"]))
    print("WROTE", a.output_json, a.output_csv, a.output_queries)


if __name__ == "__main__":
    main()
