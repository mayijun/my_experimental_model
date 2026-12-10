#!/usr/bin/env python3
"""Deterministic C185 G0b analysis and train-only ridge selection.

Usage: python dev/analyze_region_utility_g0b.py RAW_JSON OUTPUT_DIR
"""
from __future__ import annotations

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
from dev.probe_query_region_g0 import rank_data, spearman  # noqa: E402

LAMBDAS = (0.1, 1.0, 10.0, 100.0)
NUISANCE = ("log_area", "center_distance", "log_patch_count")
FULL = ("qk_cos", "qk_dot", "cos_raw", *NUISANCE)
MIN_INCREMENT = 0.02


def pair_indices(record):
    positive = [i for i, c in enumerate(record["candidates"]) if c["positive"]]
    negative = [i for i, c in enumerate(record["candidates"]) if not c["positive"]]
    return positive, negative


def pair_deltas(record, ce):
    positive, negative = pair_indices(record)
    return [(a, b, ce[a] - ce[b]) for a in positive for b in negative]


def p95(values):
    values = sorted(abs(float(v)) for v in values)
    if not values:
        return 0.0
    # Nearest-rank definition: ceil(0.95*n)-1; with small n this is the max.
    return values[max(0, math.ceil(0.95 * len(values)) - 1)]


def noise_summary(records):
    errors = []
    for record in records:
        correct = record["query_variants"]["correct"]
        for a, b, _delta in pair_deltas(record, correct["ce"]):
            repeat = correct["repeat_ce"]
            original = correct["ce"]
            errors.append((repeat[a] - repeat[b]) - (original[a] - original[b]))
    threshold = max(1e-4, 2.0 * p95(errors))
    coverage = []
    for record in records:
        deltas = pair_deltas(record, record["query_variants"]["correct"]["ce"])
        coverage.extend(abs(delta) > threshold for _a, _b, delta in deltas)
    return {
        "n_pair_errors": len(errors),
        "p95_abs_repeat_pair_error": p95(errors),
        "median_abs_repeat_pair_error": statistics.median(map(abs, errors)) if errors else None,
        "threshold_nats": threshold,
        "valid_pair_fraction": statistics.fmean(coverage) if coverage else None,
        "n_pairs": len(coverage),
    }


def donor_dependence(records, donor):
    correlations, flips, valid_pairs = [], [], []
    for record in records:
        correct = record["query_variants"]["correct"]
        other = record["query_variants"].get(donor)
        if other is None:
            continue
        correlations.append(spearman([-x for x in correct["ce"]], [-x for x in other["ce"]]))
        # Noise threshold is supplied by caller through a transient field.
        threshold = record["_noise_threshold"]
        record_flips = []
        for a, b, delta in pair_deltas(record, correct["ce"]):
            if abs(delta) <= threshold:
                continue
            donor_delta = other["ce"][a] - other["ce"][b]
            original_pref = 1 if delta < 0 else -1  # lower CE preferred
            donor_pref = 1 if donor_delta < 0 else (-1 if donor_delta > 0 else 0)
            record_flips.append(float(donor_pref != original_pref))
        if record_flips:
            flips.append(statistics.fmean(record_flips))
    return {
        "n_records": len(correlations),
        "ce_spearman_mean": statistics.fmean(x for x in correlations if x is not None)
        if any(x is not None for x in correlations) else None,
        "pair_flip_mean_over_records": statistics.fmean(flips) if flips else None,
        "n_records_with_valid_pairs": len(flips),
    }


def feature_row(record, index, variant):
    candidate = record["candidates"][index]
    return {
        "qk_cos": record["query_variants"][variant]["qk_cos"][index],
        "qk_dot": record["query_variants"][variant]["qk_dot"][index],
        "cos_raw": record["query_variants"][variant]["cos_raw"][index],
        "log_area": math.log1p(candidate["area"]),
        "center_distance": candidate["center_distance"],
        "log_patch_count": math.log1p(candidate["patch_count"]),
    }


def matrix(record, variant, features):
    rows = [[feature_row(record, i, variant)[name] for name in features]
            for i in range(len(record["candidates"]))]
    return torch.tensor(rows, dtype=torch.float64)


def centered_utility(ce):
    values = torch.tensor(ce, dtype=torch.float64)
    return values.mean() - values


class StandardizedRidge:
    def __init__(self, mean, scale, beta, features, lam):
        self.mean = mean
        self.scale = scale
        self.beta = beta
        self.features = features
        self.lam = lam

    def predict(self, x):
        z = (x - self.mean) / self.scale
        design = torch.cat([torch.ones(len(z), 1, dtype=z.dtype), z], dim=1)
        return design @ self.beta


def fit_ridge(rows, features, lam):
    """Rows are (record, variant); each phrase gets total weight one."""
    xs, ys, weights = [], [], []
    for record, variant in rows:
        x = matrix(record, variant, features)
        y = centered_utility(record["query_variants"]["correct"]["ce"])
        xs.append(x)
        ys.append(y)
        weights.extend([1.0 / len(x)] * len(x))
    x = torch.cat(xs)
    y = torch.cat(ys)
    w = torch.tensor(weights, dtype=torch.float64)
    mean = (x * w[:, None]).sum(0) / w.sum()
    var = ((x - mean).square() * w[:, None]).sum(0) / w.sum()
    scale = var.sqrt()
    scale[scale < 1e-10] = 1.0
    z = (x - mean) / scale
    design = torch.cat([torch.ones(len(z), 1, dtype=z.dtype), z], dim=1)
    sw = w.sqrt()[:, None]
    a = design * sw
    b = y * w.sqrt()
    penalty = torch.eye(design.size(1), dtype=torch.float64) * float(lam)
    penalty[0, 0] = 0.0
    beta = torch.linalg.solve(a.t() @ a + penalty, a.t() @ b)
    return StandardizedRidge(mean, scale, beta, features, lam)


def pair_concordance(record, prediction):
    pairs = pair_deltas(record, record["query_variants"]["correct"]["ce"])
    values = []
    for a, b, _delta in pairs:
        diff = float(prediction[a] - prediction[b])
        values.append(1.0 if diff > 1e-12 else (0.0 if diff < -1e-12 else 0.5))
    return statistics.fmean(values) if values else None


def evaluate_model(model, records, variant="correct"):
    rows = []
    for record in records:
        if variant != "correct" and variant not in record["query_variants"]:
            continue
        x = matrix(record, variant, model.features)
        pred = model.predict(x)
        ce = record["query_variants"]["correct"]["ce"]
        rho = spearman(pred.tolist(), [-v for v in ce])
        rows.append({
            "image_id": record["image_id"], "cluster_id": record["cluster_id"],
            "window": record["window"], "occurrence": record["occurrence_index"],
            "variant": variant, "n_candidates": len(ce),
            "pair_concordance": pair_concordance(record, pred),
            "spearman": rho,
        })
    return rows


def bootstrap_ci(rows, key, seed=18501, samples=4000):
    by_cluster = defaultdict(list)
    for row in rows:
        if row.get(key) is not None:
            by_cluster[row["cluster_id"]].append(float(row[key]))
    if len(by_cluster) < 2:
        return None
    clusters = sorted(by_cluster)
    means = {c: statistics.fmean(by_cluster[c]) for c in clusters}
    rng = random.Random(seed)
    estimates = []
    for _ in range(samples):
        chosen = [clusters[rng.randrange(len(clusters))] for _ in clusters]
        estimates.append(statistics.fmean(means[c] for c in chosen))
    estimates.sort()
    return [estimates[int(.025 * (samples - 1))], estimates[int(.975 * (samples - 1))]]


def paired_rows(base, other, delta_key="pair_concordance"):
    other_by_key = {(r["cluster_id"], r["occurrence"]): r for r in other}
    rows = []
    for row in base:
        key = (row["cluster_id"], row["occurrence"])
        if key not in other_by_key:
            continue
        value = other_by_key[key][delta_key]
        if row[delta_key] is None or value is None:
            continue
        rows.append({**row, "delta": row[delta_key] - value})
    return rows


def mean(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return statistics.fmean(values) if values else None


def cluster_mean(rows, key="delta"):
    by_cluster = defaultdict(list)
    for row in rows:
        if row.get(key) is not None:
            by_cluster[row["cluster_id"]].append(float(row[key]))
    if not by_cluster:
        return None
    return statistics.fmean(statistics.fmean(values) for values in by_cluster.values())


def loo_delta(base, other):
    rows = paired_rows(base, other)
    clusters = sorted({r["cluster_id"] for r in rows})
    values = {}
    for cluster in clusters:
        values[cluster] = cluster_mean(
            [r for r in rows if r["cluster_id"] != cluster], "delta")
    finite = {k: v for k, v in values.items() if v is not None}
    if not finite:
        return None
    return {"min": min(finite.values()), "max": max(finite.values()), "n_clusters": len(finite)}


def choose_lambda(train_records, features):
    orders = sorted({r["image_order"] for r in train_records})
    if len(orders) < 8:
        raise RuntimeError("too few train image clusters for lambda selection")
    # Protocol default is 96/32 when all requested train images are eligible.
    # Otherwise preserve a deterministic earliest 75% / latest 25% split.
    split_order = 96 if len(orders) >= 96 else orders[max(1, int(0.75 * len(orders)))]
    fit_rows = [(r, "correct") for r in train_records if r["image_order"] < split_order]
    val_rows = [r for r in train_records if r["image_order"] >= split_order]
    if not fit_rows or not val_rows:
        raise RuntimeError("train lambda split produced an empty side")
    scores = []
    for lam in LAMBDAS:
        model = fit_ridge(fit_rows, features, lam)
        eval_rows = evaluate_model(model, val_rows)
        scores.append((mean(eval_rows, "pair_concordance"), lam))
    best_score = max(x[0] for x in scores)
    best_lam = max(lam for score, lam in scores if score == best_score)
    return best_lam, {"split_image_order": split_order,
                      "n_fit_records": len(fit_rows), "n_selection_records": len(val_rows),
                      "scores": [{"lambda": lam, "validation_concordance": score}
                                 for score, lam in scores]}


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    raw_path = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads(raw_path.read_text())
    records = data["records"]
    train = records["train"]
    if not train:
        raise SystemExit("no train records")
    chosen = {}
    selection = {}
    models = {}
    for name, features in (("nuisance", NUISANCE), ("full", FULL)):
        lam, selection[name] = choose_lambda(train, features)
        chosen[name] = lam
        models[name] = fit_ridge([(r, "correct") for r in train], features, lam)

    evaluation = {}
    all_eval_rows = []
    for split in ("0", "32"):
        evaluation[split] = {"records": len(records[split]),
                             "noise": noise_summary(records[split])}
        threshold = evaluation[split]["noise"]["threshold_nats"]
        for record in records[split]:
            record["_noise_threshold"] = threshold
        evaluation[split]["donor_dependence"] = {
            donor: donor_dependence(records[split], donor)
            for donor in ("same_image", "cross_image")}
        evaluation[split]["models"] = {}
        for model_name, model in models.items():
            for variant in ("correct", "same_image", "cross_image"):
                rows = evaluate_model(model, records[split], variant)
                evaluation[split]["models"][f"{model_name}_{variant}"] = {
                    "pair_concordance": mean(rows, "pair_concordance"),
                    "spearman": mean(rows, "spearman"),
                    "n": len(rows),
                }
                for row in rows:
                    row.update(model=model_name, split=split, window=split)
                    all_eval_rows.append(row)

    combined = {}
    deltas = {}
    for model_name in ("nuisance", "full"):
        correct_rows = [r for r in all_eval_rows
                         if r["model"] == model_name and r["variant"] == "correct"]
        for variant in ("correct", "same_image", "cross_image"):
            rows = [r for r in all_eval_rows
                    if r["model"] == model_name and r["variant"] == variant]
            combined[f"{model_name}_{variant}"] = {
                "pair_concordance": mean(rows, "pair_concordance"),
                "spearman": mean(rows, "spearman"),
                "ci95_pair_concordance": bootstrap_ci(rows, "pair_concordance"),
            }
        deltas[f"{model_name}_correct_minus_same"] = {
            "mean": mean(paired_rows(correct_rows, [
                r for r in all_eval_rows if r["model"] == model_name
                and r["variant"] == "same_image"]), "delta"),
            "ci95": bootstrap_ci(paired_rows(correct_rows, [
                r for r in all_eval_rows if r["model"] == model_name
                and r["variant"] == "same_image"]), "delta"),
        }
    full_correct = [r for r in all_eval_rows
                    if r["model"] == "full" and r["variant"] == "correct"]
    nuisance_correct = [r for r in all_eval_rows
                        if r["model"] == "nuisance" and r["variant"] == "correct"]
    rows = paired_rows(full_correct, nuisance_correct)
    deltas["full_minus_nuisance"] = {
        "mean": cluster_mean(rows, "delta"),
        "phrase_weighted_mean": mean(rows, "delta"),
        "ci95": bootstrap_ci(rows, "delta"),
        "loo": loo_delta(full_correct, nuisance_correct),
        "per_window": {
            split: cluster_mean([r for r in rows if r["window"] == split], "delta")
            for split in ("0", "32")},
        "phrase_weighted_per_window": {
            split: mean([r for r in rows if r["window"] == split], "delta")
            for split in ("0", "32")},
    }
    spearman_rows = paired_rows(full_correct, nuisance_correct, delta_key="spearman")
    spearman_delta = {
        "mean": cluster_mean(spearman_rows, "delta"),
        "phrase_weighted_mean": mean(spearman_rows, "delta"),
        "ci95": bootstrap_ci(spearman_rows, "delta"),
        "per_window": {
            split: cluster_mean([r for r in spearman_rows if r["window"] == split], "delta")
            for split in ("0", "32")},
    }
    deltas["spearman_full_minus_nuisance"] = spearman_delta
    full_same = [r for r in all_eval_rows
                 if r["model"] == "full" and r["variant"] == "same_image"]
    rows_same = paired_rows(full_correct, full_same)
    deltas["full_correct_minus_same"] = {
        "mean": cluster_mean(rows_same, "delta"),
        "phrase_weighted_mean": mean(rows_same, "delta"),
        "ci95": bootstrap_ci(rows_same, "delta"),
        "loo": loo_delta(full_correct, full_same),
        "per_window": {
            split: cluster_mean([r for r in rows_same if r["window"] == split], "delta")
            for split in ("0", "32")},
        "phrase_weighted_per_window": {
            split: mean([r for r in rows_same if r["window"] == split], "delta")
            for split in ("0", "32")},
    }

    noise_ok = all(evaluation[s]["noise"]["valid_pair_fraction"] >= .5
                   for s in ("0", "32"))
    increment = deltas["full_minus_nuisance"]["mean"]
    increment_ci = deltas["full_minus_nuisance"]["ci95"]
    increment_loo = deltas["full_minus_nuisance"]["loo"]
    incremental_ok = (
        increment >= MIN_INCREMENT and increment_ci is not None
        and increment_ci[0] > 0
        and all(v >= 0 for v in deltas["full_minus_nuisance"]["per_window"].values())
        and increment_loo is not None and increment_loo["min"] > 0)
    query_delta = deltas["full_correct_minus_same"]["mean"]
    query_ci = deltas["full_correct_minus_same"]["ci95"]
    query_ok = (
        query_delta > 0 and query_ci is not None and query_ci[0] > 0
        and all(v > 0 for v in deltas["full_correct_minus_same"]["per_window"].values()))
    same_coverage = [evaluation[s]["donor_dependence"]["same_image"]["n_records"]
                     for s in ("0", "32")]
    query_coverage_ok = all(n >= 50 for n in same_coverage)
    spearman_delta_value = spearman_delta["mean"]
    spearman_ok = (
        spearman_delta_value is not None
        and all(v >= 0 for v in spearman_delta["per_window"].values())
        and not (spearman_delta["ci95"] is not None
                 and spearman_delta["ci95"][1] < 0))
    if not noise_ok:
        decision = "INCONCLUSIVE_NOISE_OR_COVERAGE"
    elif incremental_ok and query_ok and query_coverage_ok:
        decision = "PASS_TO_LISTWISE_DESIGN"
    elif not incremental_ok:
        decision = "STOP_NO_NUISANCE_INCREMENT"
    else:
        decision = "STOP_NO_QUERY_SPECIFIC_INCREMENT"

    result = {
        "schema": "c185-g0b-derived/v1", "raw_probe": raw_path.name,
        "selected_lambda": chosen, "lambda_selection": selection,
        "evaluation": evaluation, "combined": combined, "paired_deltas": deltas,
        "decision": decision,
        "criteria": {"noise_ok": noise_ok, "incremental_ok": incremental_ok,
                     "query_specific_ok": query_ok,
                     "same_image_coverage_ok": query_coverage_ok,
                     "spearman_auxiliary_ok": spearman_ok,
                     "minimum_increment": MIN_INCREMENT},
        "boundary": data.get("boundary"),
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    write_csv(out / "query_metrics.csv", all_eval_rows)
    # Compact metric table.
    metric_rows = []
    for split, values in evaluation.items():
        for name, metrics in values["models"].items():
            metric_rows.append({"window": split, "model_variant": name, **metrics})
    write_csv(out / "window_metrics.csv", metric_rows)
    print(json.dumps({"decision": decision, "criteria": result["criteria"],
                      "selected_lambda": chosen,
                      "full_minus_nuisance": deltas["full_minus_nuisance"],
                      "correct_minus_same": deltas["full_correct_minus_same"],
                      "noise": {s: evaluation[s]["noise"] for s in evaluation}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
