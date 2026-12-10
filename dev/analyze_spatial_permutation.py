#!/usr/bin/env python3
"""Paired analysis of own-image patch-permutation CE/rank probe outputs.

Compares clean vs ``image_spatial_permute=own`` records by skip and local query
index.  All other candidate images are unchanged, so own CE and rank changes
are paired within query.  The result measures sensitivity to RGB patch layout;
it does not prove the model has or lacks region-level semantic correspondence.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dev.analyze_paired_probes import bootstrap_ci, mean  # noqa: E402


def load(path):
    data = json.loads(Path(path).read_text())
    assert data["image_spatial_permute"] in ("none", "own")
    return data


def compare(clean, permuted):
    assert clean["skip"] == permuted["skip"]
    assert clean["candidates"] == permuted["candidates"]
    a = {r["index"]: r for r in clean["records"]}
    b = {r["index"]: r for r in permuted["records"]}
    assert set(a) == set(b)
    groups = {}
    for mode in clean["records"][0]["modes"]:
        rows = []
        for index in sorted(a):
            ca = a[index]["modes"][mode]
            cb = b[index]["modes"][mode]
            assert len(ca["ce"]) == len(cb["ce"]) == len(a)
            # In own-permutation mode only cell (i,i) should differ.
            # Only row i's own cell is expected to change: clean and permuted
            # candidate banks are identical for every other query row.
            changed = [j for j, (x, y) in enumerate(zip(ca["ce"], cb["ce"]))
                       if j == index and abs(x - y) > 1e-9]
            offdiag_diff = [abs(x - y) for j, (x, y) in enumerate(
                zip(ca["ce"], cb["ce"])) if j != index]
            rows.append({
                "off_diagonal_max_abs_ce_diff": max(offdiag_diff, default=0.0),
                "index": index,
                "clean_own_ce": ca["own"],
                "permuted_own_ce": cb["own"],
                "delta_own_ce_permuted_minus_clean": cb["own"] - ca["own"],
                "clean_other_minus_own": ca["other_minus_own"],
                "permuted_other_minus_own": cb["other_minus_own"],
                "delta_margin": cb["other_minus_own"] - ca["other_minus_own"],
                "clean_rank_zero_best": ca["own_rank_zero_best"],
                "permuted_rank_zero_best": cb["own_rank_zero_best"],
                "clean_top1": ca["top1"],
                "permuted_top1": cb["top1"],
                "changed_candidate_columns": changed,
            })
        dce = [r["delta_own_ce_permuted_minus_clean"] for r in rows]
        dmargin = [r["delta_margin"] for r in rows]
        drank = [r["permuted_rank_zero_best"] - r["clean_rank_zero_best"] for r in rows]
        groups[mode] = {
            "n": len(rows),
            "delta_own_ce_mean": mean(dce),
            "delta_own_ce_median": statistics.median(dce),
            "delta_own_ce_ci95": bootstrap_ci(dce),
            "delta_own_ce_positive_count": sum(x > 0 for x in dce),
            "abs_delta_own_ce_mean": mean([abs(x) for x in dce]),
            "abs_delta_own_ce_median": statistics.median(
                [abs(x) for x in dce]),
            "delta_margin_mean": mean(dmargin),
            "delta_margin_ci95": bootstrap_ci(dmargin),
            "margin_improved_count_permuted_gt_clean": sum(x > 0 for x in dmargin),
            "delta_rank_mean_zero_best": mean(drank),
            "delta_rank_median_zero_best": statistics.median(drank),
            "rank_worse_count": sum(x > 0 for x in drank),
            "rank_better_count": sum(x < 0 for x in drank),
            "top1_clean": sum(r["clean_top1"] for r in rows),
            "top1_permuted": sum(r["permuted_top1"] for r in rows),
            "own_cell_changed_count": sum(
                r["changed_candidate_columns"] == [r["index"]] for r in rows),
            "own_cell_unchanged_count": sum(
                not r["changed_candidate_columns"] for r in rows),
            "off_diagonal_max_abs_ce_diff": max(
                r["off_diagonal_max_abs_ce_diff"] for r in rows),
            "rows": rows,
        }
    return {
        "skip": clean["skip"],
        "decoder_valid": clean["decoder_valid"],
        "decoder_fp32_only": clean["decoder_fp32_only"],
        "patch_grid": permuted["patch_grid"],
        "spatial_seed_rule": permuted["spatial_seed_rule"],
        "groups": groups,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pair", action="append", required=True,
                    metavar="CLEAN_JSON=PERMUTED_JSON")
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    out = {"schema": "c140-spatial-permutation/v1", "pairs": {}}
    for item in args.pair:
        clean_path, perm_path = item.split("=", 1)
        clean, perm = load(clean_path), load(perm_path)
        key = f"skip{clean['skip']}"
        result = compare(clean, perm)
        out["pairs"][key] = result
        for mode, v in result["groups"].items():
            print(key, mode, json.dumps(
                {k: x for k, x in v.items() if k != "rows"}, ensure_ascii=False))
    out["boundary"] = (
        "Own-image RGB patch permutation changes spatial layout while retaining "
        "within-patch pixels and the unordered patch bag. CE/rank sensitivity is "
        "not a measure of phrase-region correspondence, and no sensitivity does "
        "not prove zero spatial information anywhere in the encoder. One checkpoint, "
        "two 32-row windows, bf16 decoder, fixed target rule and no training.")
    Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print("WROTE", args.output)


if __name__ == "__main__":
    main()
