#!/usr/bin/env python3
"""Summarize fixed-pair QK/V-out optimization traces and optional C115 baseline.

The input JSON files come from probe_fixed_pair_fit.py.  Metrics describe the
same 16x16 candidate matrix before/after optimization; unseen is a later stream
window, not independent semantic generalization.  No significance claim is
made across independently parameterized optimization runs.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dev.analyze_paired_probes import bootstrap_ci  # noqa: E402


def paired_matrix_delta(initial, final):
    a = {int(r["index"]): r for r in initial["records"]}
    b = {int(r["index"]): r for r in final["records"]}
    if set(a) != set(b):
        raise ValueError("initial/final query index mismatch")
    indices = sorted(a)
    own = [b[i]["own_ce"] - a[i]["own_ce"] for i in indices]
    margin = [b[i]["other_minus_own"] - a[i]["other_minus_own"] for i in indices]
    rank = [b[i]["rank_zero_best"] - a[i]["rank_zero_best"] for i in indices]
    return {
        "n": len(indices),
        "own_ce_delta_mean": sum(own) / len(own),
        "own_ce_delta_ci95": bootstrap_ci(own),
        "margin_delta_mean": sum(margin) / len(margin),
        "margin_delta_ci95": bootstrap_ci(margin),
        "margin_improved_count": sum(x > 0 for x in margin),
        "rank_delta_mean": sum(rank) / len(rank),
        "rank_better_count": sum(x < 0 for x in rank),
        "rank_worse_count": sum(x > 0 for x in rank),
    }


def compact(matrix):
    return {k: matrix.get(k) for k in (
        "own_ce", "other_ce", "other_minus_own",
        "own_better_than_other_count", "top1", "top1_fraction",
        "mean_rank_zero_best")}


def analyze(data):
    trace = []
    for row in data["trace"]:
        item = {"update": row["update"],
                "train_micro_ce_mean": row.get("train_micro_ce_mean"),
                "grad_norm_preclip": row.get("grad_norm_preclip"),
                "fit": compact(row["fit"])}
        if "unseen" in row and row["unseen"] is not None:
            item["unseen"] = compact(row["unseen"])
        trace.append(item)
    initial = trace[0]["fit"]
    final = trace[-1]["fit"]
    return {
        "scope": data["protocol"]["scope"],
        "protocol": data["protocol"],
        "trainable_parameters": data["trainable_parameters"],
        "selected_tensor_parameters": data.get("selected_tensor_parameters"),
        "component_audit": data.get("component_audit", []),
        "elapsed_seconds": data.get("elapsed_seconds"),
        "initial_fit": initial,
        "final_fit": final,
        "delta_fit": {k: final[k] - initial[k] for k in (
            "own_ce", "other_ce", "other_minus_own", "mean_rank_zero_best")},
        "paired_fit_update0_to_final": paired_matrix_delta(
            data["trace"][0]["fit"], data["trace"][-1]["fit"]),
        "final_unseen": trace[-1].get("unseen"),
        "trace": trace,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", help="name=fit.json")
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    result = {"schema": "reader-component-fit/v1", "runs": {}}
    rows = []
    for spec in args.runs:
        name, path = spec.split("=", 1)
        data = json.loads(Path(path).read_text())
        analysis = analyze(data)
        result["runs"][name] = analysis
        f, d, u = analysis["final_fit"], analysis["delta_fit"], analysis["final_unseen"]
        print(name, "params", analysis["trainable_parameters"],
              "fit", json.dumps(f), "delta", json.dumps(d),
              "unseen", json.dumps(u))
        rows.append({"run": name, "scope": analysis["scope"],
                     "trainable_parameters": analysis["trainable_parameters"],
                     **{f"final_{k}": f[k] for k in f},
                     **{f"delta_{k}": d[k] for k in d},
                     "unseen_own_ce": u and u["own_ce"],
                     "unseen_margin": u and u["other_minus_own"],
                     "unseen_top1": u and u["top1"],
                     "unseen_rank": u and u["mean_rank_zero_best"],
                     "elapsed_seconds": analysis["elapsed_seconds"]})
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    csv_path = Path(args.output).with_suffix(".csv")
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("WROTE", args.output, "and", csv_path)


if __name__ == "__main__":
    main()
