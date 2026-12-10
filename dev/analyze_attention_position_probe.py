#!/usr/bin/env python3
"""Paired clean-vs-position-intervention analysis for candidate CE JSON.

Unlike two independently seeded A/B arms, clean and transformed scores come
from the same query/candidate/mode record.  Bootstrap resamples query rows.
The result is a diagnostic of whether target-position attention arrangement is
used by the current decoder, not a training/gain/causal necessity estimate.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dev.analyze_paired_probes import bootstrap_ci, mean  # noqa: E402


def compare(data):
    interventions = data.get("attention_position_interventions") or []
    if not interventions:
        raise ValueError("JSON contains no attention position interventions")
    grouped = {}
    rows = []
    for record in data["records"]:
        i = int(record["index"])
        for mode, treatments in record.get(
                "attention_position_interventions", {}).items():
            clean = record["modes"][mode]
            for intervention, treated in treatments.items():
                if len(clean["ce"]) != len(treated["ce"]):
                    raise ValueError(f"candidate count mismatch at {i}/{mode}/{intervention}")
                key = (mode, intervention)
                row = {
                    "index": i, "mode": mode, "intervention": intervention,
                    "own_ce_clean": clean["own"],
                    "own_ce_treated": treated["own"],
                    "delta_own_ce": treated["own"] - clean["own"],
                    "delta_other_minus_own": (
                        treated["other_minus_own"] - clean["other_minus_own"]),
                    "delta_rank_zero_best": (
                        treated["own_rank_zero_best"] - clean["own_rank_zero_best"]),
                    "rank_clean": clean["own_rank_zero_best"],
                    "rank_treated": treated["own_rank_zero_best"],
                    "top1_clean": clean["top1"], "top1_treated": treated["top1"],
                    "candidate_ce_l1_mean_abs_change": mean([
                        abs(a - b) for a, b in zip(clean["ce"], treated["ce"])]),
                    "offdiag_ce_l1_mean_abs_change": mean([
                        abs(a - b) for j, (a, b) in enumerate(zip(clean["ce"], treated["ce"]))
                        if j != i]),
                }
                rows.append(row)
                grouped.setdefault(key, []).append(row)
    summary = {}
    for (mode, intervention), items in sorted(grouped.items()):
        own_delta = [r["delta_own_ce"] for r in items]
        margin_delta = [r["delta_other_minus_own"] for r in items]
        rank_delta = [r["delta_rank_zero_best"] for r in items]
        summary[f"{mode}/{intervention}"] = {
            "n": len(items),
            "own_ce_clean_mean": mean(r["own_ce_clean"] for r in items),
            "paired_own_ce_delta_mean": mean(own_delta),
            "paired_own_ce_delta_ci95": bootstrap_ci(own_delta),
            "own_ce_higher_count": sum(x > 0 for x in own_delta),
            "paired_margin_delta_mean": mean(margin_delta),
            "paired_margin_delta_ci95": bootstrap_ci(margin_delta),
            "margin_improved_count": sum(x > 0 for x in margin_delta),
            "rank_delta_mean": mean(rank_delta),
            "rank_better_count": sum(x < 0 for x in rank_delta),
            "rank_worse_count": sum(x > 0 for x in rank_delta),
            "top1_clean": sum(r["top1_clean"] for r in items),
            "top1_treated": sum(r["top1_treated"] for r in items),
            "candidate_ce_l1_mean_abs_change": mean(
                r["candidate_ce_l1_mean_abs_change"] for r in items),
            "offdiag_ce_l1_mean_abs_change": mean(
                r["offdiag_ce_l1_mean_abs_change"] for r in items),
        }
    return {
        "schema": "attention-position-paired/v1",
        "ckpt": data.get("ckpt"), "skip": data.get("skip"),
        "decoder_fp32_only": data.get("decoder_fp32_only"),
        "decoder_valid": data.get("decoder_valid"),
        "attention_position_shift": data.get("attention_position_shift"),
        "summary": summary, "rows": rows,
        "boundary": "Only CE-target attention rows transformed; q residual, Q/K/V, "
                    "MLP and decoder unchanged. Paired fixed-window descriptives; "
                    "not causal necessity, trainable pooling, semantic grounding or benefit.",
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+", help="name=candidates.json")
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    result = {"windows": {}}
    csv_rows = []
    for spec in args.inputs:
        name, path = spec.split("=", 1)
        data = json.loads(Path(path).read_text())
        analysis = compare(data)
        result["windows"][name] = analysis
        for group, values in analysis["summary"].items():
            csv_rows.append({"window": name, "group": group, **values})
            print(name, group, json.dumps(values, ensure_ascii=False))
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    csv_path = Path(args.output).with_suffix(".csv")
    with csv_path.open("w", newline="") as f:
        fields = ["window", "group"] + [k for k in csv_rows[0] if k not in ("window", "group")]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)
    print("WROTE", args.output, "and", csv_path)


if __name__ == "__main__":
    main()
