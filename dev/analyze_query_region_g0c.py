#!/usr/bin/env python3
"""Deterministic C187 G0c interaction summaries and decisions.

Usage: python dev/analyze_query_region_g0c.py RAW_JSON OUTPUT_DIR
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dev.probe_query_region_g0c import diagonal_accuracy, interaction  # noqa: E402


def mean(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return statistics.fmean(values) if values else None


def cluster_rows(records):
    by = defaultdict(list)
    for record in records:
        by[record["cluster_id"]].append(record)
    return by


def cluster_mean(records, value_fn):
    by = cluster_rows(records)
    values = [mean([value_fn(r) for r in rows]) for rows in by.values()]
    return mean(values)


def bootstrap_ci(records, value_fn, seed=18701, samples=4000):
    by = cluster_rows(records)
    if len(by) < 2:
        return None
    clusters = sorted(by)
    means = {c: mean([value_fn(r) for r in by[c]]) for c in clusters}
    rng = random.Random(seed)
    estimates = []
    for _ in range(samples):
        chosen = [clusters[rng.randrange(len(clusters))] for _ in clusters]
        estimates.append(mean([means[c] for c in chosen]))
    estimates.sort()
    return [estimates[int(.025 * (samples - 1))], estimates[int(.975 * (samples - 1))]]


def loo(records, value_fn):
    clusters = sorted(cluster_rows(records))
    values = {}
    for cluster in clusters:
        kept = [r for r in records if r["cluster_id"] != cluster]
        values[cluster] = cluster_mean(kept, value_fn)
    finite = {k: v for k, v in values.items() if v is not None}
    if not finite:
        return None
    return {"min": min(finite.values()), "max": max(finite.values()),
            "min_cluster": min(finite, key=finite.get),
            "max_cluster": max(finite, key=finite.get), "n_clusters": len(finite)}


def p95_abs(values):
    values = sorted(abs(x) for x in values)
    if not values:
        return 0.0
    return values[max(0, math.ceil(.95 * len(values)) - 1)]


def clean_values(record, role, score):
    return record["clean"][role][score]


def ce_values(record, role, condition):
    return record["ce"][f"{role}_{condition}"]


def has_ce(record, role, condition):
    values = record.get("ce", {}).get(f"{role}_{condition}")
    return isinstance(values, list) and len(values) >= 2


def gain(record, role, region_index, correct="correct"):
    allmask = ce_values(record, role, "all_content_mask")[region_index]
    context = ce_values(record, role, correct)[region_index]
    return allmask - context


def summarize(records, bootstrap_seed=18701):
    result = {"n_pairs": len(records), "n_images": len({r["image_id"] for r in records}),
              "clean": {}, "masked": {}}
    for score in ("qk_cos", "qk_dot", "raw_z_cos"):
        def value_fn(r, score=score):
            vals = [clean_values(r, "p", score)[0], clean_values(r, "p", score)[1],
                    clean_values(r, "q", score)[0], clean_values(r, "q", score)[1]]
            return interaction(vals)
        result["clean"][score] = {
            "mean": cluster_mean(records, value_fn),
            "phrase_mean": mean([value_fn(r) for r in records]),
            "ci95": bootstrap_ci(records, value_fn, seed=bootstrap_seed),
            "loo": loo(records, value_fn),
            **{k: mean([diagonal_accuracy([
                clean_values(r, "p", score)[0], clean_values(r, "p", score)[1],
                clean_values(r, "q", score)[0], clean_values(r, "q", score)[1]])[k]
                        for r in records]) for k in ("p_correct", "q_correct", "both")},
        }

    def masked_complete(r):
        return all(has_ce(r, role, condition)
                   for role in ("p", "q")
                   for condition in ("correct", "all_content_mask", "nontarget_shuffle"))

    masked_records = [r for r in records if masked_complete(r)]
    result["masked"]["n_complete"] = len(masked_records)

    def correct_interaction(r):
        return interaction([gain(r, "p", 0), gain(r, "p", 1),
                            gain(r, "q", 0), gain(r, "q", 1)])

    def shuffle_interaction(r):
        return interaction([gain(r, "p", 0, "nontarget_shuffle"),
                            gain(r, "p", 1, "nontarget_shuffle"),
                            gain(r, "q", 0, "nontarget_shuffle"),
                            gain(r, "q", 1, "nontarget_shuffle")])

    def correct_minus_shuffle(r):
        return correct_interaction(r) - shuffle_interaction(r)

    for name, fn in (("correct_gain", correct_interaction),
                     ("shuffle_gain", shuffle_interaction),
                     ("correct_minus_shuffle", correct_minus_shuffle)):
        result["masked"][name] = {
            "mean": cluster_mean(masked_records, fn) if masked_records else None,
            "phrase_mean": mean([fn(r) for r in masked_records]),
            "ci95": bootstrap_ci(masked_records, fn, seed=bootstrap_seed) if masked_records else None,
            "loo": loo(masked_records, fn) if masked_records else None,
        }
    # Repeat noise on raw CE, grouped by condition, and on the primary interaction.
    errors = []
    by_condition = defaultdict(list)
    for r in masked_records:
        for role in ("p", "q"):
            for condition in ("correct", "all_content_mask", "nontarget_shuffle"):
                key = f"{role}_{condition}"
                if key not in r.get("repeat_ce", {}):
                    continue
                for j in range(2):
                    error = r["repeat_ce"][key][j] - r["ce"][key][j]
                    errors.append(error)
                    by_condition[condition].append(error)
    result["masked"]["repeat_ce_abs_p95"] = p95_abs(errors)
    result["masked"]["repeat_ce_abs_max"] = max((abs(x) for x in errors), default=0.0)
    result["masked"]["repeat_by_condition"] = {
        condition: {"n": len(values), "abs_p95": p95_abs(values),
                    "abs_max": max((abs(x) for x in values), default=0.0)}
        for condition, values in sorted(by_condition.items())}
    repeat_interactions = []
    for r in masked_records:
        if not all(f"{role}_{condition}" in r.get("repeat_ce", {})
                   for role in ("p", "q")
                   for condition in ("correct", "nontarget_shuffle")):
            continue
        def repeated_d(repeat=False):
            table = r["repeat_ce"] if repeat else r["ce"]
            values = []
            for role in ("p", "q"):
                c = table[f"{role}_correct"]
                s = table[f"{role}_nontarget_shuffle"]
                values.extend([s[0] - c[0], s[1] - c[1]])
            # values order pA,pB,qA,qB: D=shuffle-correct at each cell
            return interaction(values)
        repeat_interactions.append(repeated_d(True) - repeated_d(False))
    result["masked"]["repeat_I_D_abs_p95"] = p95_abs(repeat_interactions)
    result["masked"]["repeat_I_D_abs_max"] = max(
        (abs(x) for x in repeat_interactions), default=0.0)
    return result


FEATURES = ("qk_cos", "qk_dot", "raw_z_cos", "log_area", "center_distance", "log_patch_count")
LAMBDAS = (0.1, 1.0, 10.0, 100.0)


def clean_feature_rows(record):
    """Four rows pA,pB,qA,qB; label 1 only for each phrase's own region."""
    rows = []
    for role, own, _other in (("p", "A", "B"), ("q", "B", "A")):
        for region in ("A", "B"):
            scores = record["clean"][role]
            j = 0 if region == "A" else 1
            box = record["p" if region == "A" else "q"]
            rows.append({
                "x": [scores["qk_cos"][j], scores["qk_dot"][j], scores["raw_z_cos"][j],
                      math.log1p(box["area"]),
                      box["center_distance"] if "center_distance" in box else math.nan,
                      math.log1p(box["patch_count"]) if "patch_count" in box else math.nan],
                "label": float(region == own), "role": role, "region": region,
            })
    return rows


def usable_feature_indices(records):
    rows = [row for record in records for row in clean_feature_rows(record)]
    return [j for j in range(len(FEATURES))
            if all(math.isfinite(row["x"][j]) for row in rows)]


def fit_clean_ridge(records, lam, feature_indices):
    xs, ys = [], []
    for record in records:
        for row in clean_feature_rows(record):
            xs.append([row["x"][j] for j in feature_indices])
            ys.append(row["label"])
    x = torch.tensor(xs, dtype=torch.float64)
    y = torch.tensor(ys, dtype=torch.float64)
    xmean, xscale = x.mean(0), x.std(0, unbiased=False)
    xscale[xscale < 1e-10] = 1.0
    z = (x - xmean) / xscale
    design = torch.cat([torch.ones(len(z), 1, dtype=z.dtype), z], 1)
    penalty = torch.eye(design.size(1), dtype=torch.float64) * lam
    penalty[0, 0] = 0.0
    beta = torch.linalg.solve(design.t() @ design + penalty, design.t() @ y)
    return xmean, xscale, beta


def clean_ridge_interaction(record, model):
    xmean, xscale, beta, feature_indices = model
    x = torch.tensor([[row["x"][j] for j in feature_indices]
                      for row in clean_feature_rows(record)], dtype=torch.float64)
    design = torch.cat([torch.ones(len(x), 1, dtype=x.dtype), (x - xmean) / xscale], 1)
    scores = (design @ beta).tolist()
    return interaction(scores)


def select_and_fit_clean(records):
    orders = sorted({r["image_order"] for r in records})
    if len(orders) < 8:
        return None, {"status": "insufficient_train_images", "n_images": len(orders)}
    split = 96 if len(orders) >= 96 else orders[max(1, int(.75 * len(orders)))]
    fit = [r for r in records if r["image_order"] < split]
    selection = [r for r in records if r["image_order"] >= split]
    indices = usable_feature_indices(records)
    scores = []
    for lam in LAMBDAS:
        model = fit_clean_ridge(fit, lam, indices) + (indices,)
        values = [clean_ridge_interaction(r, model) for r in selection]
        scores.append((mean(values), lam))
    best = max(v for v, _ in scores)
    lam = max(lam for v, lam in scores if v == best)
    model = fit_clean_ridge(records, lam, indices) + (indices,)
    return model, {
        "lambda": lam, "split_image_order": split,
        "features": [FEATURES[j] for j in indices],
        "n_fit_pairs": len(fit), "n_selection_pairs": len(selection),
        "validation": [{"lambda": l, "interaction": v} for v, l in scores]}


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def source_image_order(record):
    """Official split order: eval probes historically store window-relative order."""
    if "source_image_order" in record:
        return int(record["source_image_order"])
    return int(record["window"]) + int(record["image_order"])


def split_halves(records, cutoff=564):
    return {"first": [r for r in records if source_image_order(r) < cutoff],
            "second": [r for r in records if source_image_order(r) >= cutoff]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw_json")
    ap.add_argument("output_dir")
    ap.add_argument("--mode", choices=("c187", "c190-replication", "c190-hard"),
                    default="c187")
    ap.add_argument("--window", action="append", default=[],
                    help="window key; repeat for C190 (default 0,32 for c187)")
    ap.add_argument("--bootstrap-seed", type=int, default=None)
    ap.add_argument("--half-cutoff", type=int, default=564,
                    help="image_order cutoff for C190 hard-negative halves")
    args = ap.parse_args(argv)
    raw_path = Path(args.raw_json)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads(raw_path.read_text())
    if args.window:
        window_keys = [str(x) for x in args.window]
    elif args.mode == "c187":
        window_keys = ["0", "32"]
    else:
        window_keys = sorted(data["records"])
    seed = args.bootstrap_seed if args.bootstrap_seed is not None else (
        18701 if args.mode == "c187" else 19001)
    windows = {s: data["records"][s] for s in window_keys}
    summary = {s: summarize(records, seed) for s, records in windows.items()}
    combined_records = [r for records in windows.values() for r in records]
    combined = summarize(combined_records, seed)

    ridge_model, ridge_selection = select_and_fit_clean(data["records"].get("train", []))
    ridge_summary = {"selection": ridge_selection, "windows": {}, "combined": None}
    if ridge_model is not None:
        for split, records in windows.items():
            fn = lambda r: clean_ridge_interaction(r, ridge_model)  # noqa: E731
            ridge_summary["windows"][split] = {
                "mean": cluster_mean(records, fn),
                "phrase_mean": mean([fn(r) for r in records]),
                "ci95": bootstrap_ci(records, fn, seed), "loo": loo(records, fn)}
        fn = lambda r: clean_ridge_interaction(r, ridge_model)  # noqa: E731
        ridge_summary["combined"] = {
            "mean": cluster_mean(combined_records, fn),
            "ci95": bootstrap_ci(combined_records, fn, seed),
            "loo": loo(combined_records, fn)}

    decision = {}
    if args.mode == "c190-replication":
        endpoint = combined["masked"]["correct_minus_shuffle"]
        coverage_ok = all(summary[s]["n_pairs"] >= 20 for s in summary)
        per_window_ok = all(summary[s]["masked"]["correct_minus_shuffle"]["mean"] > 0
                            for s in summary)
        ci_ok = endpoint["ci95"] is not None and endpoint["ci95"][0] > 0
        loo_ok = endpoint["loo"] is not None and endpoint["loo"]["min"] > 0
        decision["replication_I_D"] = {
            "coverage_ok": coverage_ok, "per_window_positive": per_window_ok,
            "combined_ci_positive": ci_ok, "loo_positive": loo_ok,
            "pass": coverage_ok and per_window_ok and ci_ok and loo_ok,
            "primary": "I_D = I(CE_shuffle - CE_correct)",
        }
    elif args.mode == "c190-hard":
        # C190 stores image_order locally within each collection window; the
        # global half identity can also be recovered as window + image_order.
        halves = split_halves(combined_records, cutoff=args.half_cutoff)
        half_summary = {name: summarize(rows, seed) for name, rows in halves.items()}
        endpoint = combined["clean"]["qk_cos"]
        coverage_ok = (len(combined_records) >= 20
                       and combined["n_images"] >= 10
                       and all(v["n_pairs"] > 0 for v in half_summary.values()))
        ci_ok = endpoint["ci95"] is not None and endpoint["ci95"][0] > 0
        loo_ok = endpoint["loo"] is not None and endpoint["loo"]["min"] > 0
        half_ok = all(v["clean"]["qk_cos"]["mean"] is not None
                      and v["clean"]["qk_cos"]["mean"] > 0
                      for v in half_summary.values())
        by_type = {}
        for kind in sorted({r.get("contrast_type", "unknown") for r in combined_records}):
            rows = [r for r in combined_records if r.get("contrast_type") == kind]
            by_type[kind] = summarize(rows, seed)
        decision["hard_clean_qk_cos"] = {
            "coverage_ok": coverage_ok, "combined_ci_positive": ci_ok,
            "loo_positive": loo_ok, "both_halves_positive": half_ok,
            "pass": coverage_ok and ci_ok and loo_ok and half_ok,
            "n_pairs": len(combined_records), "n_images": combined["n_images"],
        }
    else:
        for track in ("clean", "masked"):
            if track == "clean":
                candidates = {s: summary[s]["clean"]["qk_cos"] for s in summary}
                combined_value = combined["clean"]["qk_cos"]
                per_window_ok = all(v["mean"] is not None and v["mean"] > 0
                                     for v in candidates.values())
            else:
                candidates = {s: summary[s]["masked"]["correct_gain"] for s in summary}
                combined_value = combined["masked"]["correct_gain"]
                per_window_ok = all(v["mean"] is not None and v["mean"] > 0
                                     for v in candidates.values())
            ci_ok = combined_value["ci95"] is not None and combined_value["ci95"][0] > 0
            loo_ok = combined_value["loo"] is not None and combined_value["loo"]["min"] > 0
            coverage_ok = all(summary[s]["n_pairs"] >= 20 for s in summary)
            decision[track] = {"coverage_ok": coverage_ok,
                               "per_window_positive": per_window_ok,
                               "combined_ci_positive": ci_ok, "loo_positive": loo_ok,
                               "pass": coverage_ok and per_window_ok and ci_ok and loo_ok}
        shuffle_delta = combined["masked"]["correct_minus_shuffle"]
        decision["masked"]["shuffle_increment_positive"] = (
            shuffle_delta["mean"] > 0 and shuffle_delta["ci95"] is not None
            and shuffle_delta["ci95"][0] > 0)
        decision["masked"]["pass"] = bool(
            decision["masked"]["pass"] and decision["masked"]["shuffle_increment_positive"])

    rows = []
    for split, records in windows.items():
        for r in records:
            row = {"window": split, "image_id": r["image_id"],
                   "cluster_id": r["cluster_id"],
                   "candidate_id": r.get("candidate_id", ""),
                   "contrast_type": r.get("contrast_type", ""),
                   "p_phrase": r["p"]["phrase"], "q_phrase": r["q"]["phrase"]}
            for score in ("qk_cos", "qk_dot", "raw_z_cos"):
                row[f"clean_{score}_I"] = interaction([
                    clean_values(r, "p", score)[0], clean_values(r, "p", score)[1],
                    clean_values(r, "q", score)[0], clean_values(r, "q", score)[1]])
            if not data.get("clean_only"):
                for condition in ("correct", "all_content_mask", "nontarget_shuffle"):
                    for role in ("p", "q"):
                        for j, region in enumerate(("A", "B")):
                            row[f"ce_{role}_{condition}_{region}"] = ce_values(
                                r, role, condition)[j]
                # Per-record values for auditing.
                row["correct_gain_I"] = interaction([
                    gain(r, "p", 0), gain(r, "p", 1), gain(r, "q", 0), gain(r, "q", 1)])
                row["shuffle_gain_I"] = interaction([
                    gain(r, "p", 0, "nontarget_shuffle"),
                    gain(r, "p", 1, "nontarget_shuffle"),
                    gain(r, "q", 0, "nontarget_shuffle"),
                    gain(r, "q", 1, "nontarget_shuffle")])
                row["I_D"] = row["shuffle_gain_I"] - row["correct_gain_I"]
            rows.append(row)
    write_csv(out / "pair_interactions.csv", rows)
    result = {"schema": "c190-derived/v2" if args.mode != "c187" else "c187-g0c-derived/v1",
              "mode": args.mode, "raw_probe": raw_path.name,
              "bootstrap_seed": seed, "windows": summary, "combined": combined,
              "clean_ridge": ridge_summary, "decision": decision,
              "boundary": data.get("boundary")}
    if args.mode == "c190-hard":
        result["halves"] = half_summary
        result["by_contrast_type"] = by_type
        result["review_manifest"] = data.get("review_manifest")
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"decision": decision,
                      "clean_qk": combined["clean"]["qk_cos"],
                      "masked_correct": combined["masked"]["correct_gain"],
                      "correct_minus_shuffle": combined["masked"]["correct_minus_shuffle"],
                      "counts": {s: summary[s]["n_pairs"] for s in summary}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
