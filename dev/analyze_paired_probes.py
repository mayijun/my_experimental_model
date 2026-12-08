#!/usr/bin/env python3
"""Paired comparison of two identical-probe experiment arms.

Generic CLI: --arm-a NAME=DIR --arm-b NAME=DIR --output JSON. Directory names
are run-specific and never defaulted. Compares CE records by index/window/
protocol/mode and source records by index; no training or remote access.
"""
import argparse
import json
import math
import statistics
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def mean(values):
    return statistics.fmean(values) if values else None


def bootstrap_ci(values, seed=7900, samples=4000):
    """Deterministic paired bootstrap over sample indices; descriptive only."""
    if not values:
        return None
    import random
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(samples):
        means.append(mean([values[rng.randrange(n)] for _ in range(n)]))
    means.sort()
    return [means[int(0.025 * (samples - 1))], means[int(0.975 * (samples - 1))]]


def load_ce(directory, arm):
    out = {}
    for path in sorted(Path(directory).glob(f"*{arm}_ce32_*.json")):
        name = path.name
        token = name.split("_ce32_", 1)[1][:-5]
        window, protocol = token.rsplit("_", 1)
        data = load(path)
        for record in data["records"]:
            for mode in ("context", "allmask"):
                m = record["modes"][mode]
                key = (window, protocol, mode, int(record["index"]))
                out[key] = {
                    "own": float(m["own"]),
                    "other_minus_own": float(m["other_minus_own"]),
                    "rank0": int(m["own_rank_zero_best"]),
                    "top1": bool(m["top1"]),
                    "ce": [float(x) for x in m["ce"]],
                }
    return out


def load_source(directory, arm):
    out = {}
    for path in sorted(Path(directory).glob(f"*{arm}_source16_*.json")):
        protocol = path.name.rsplit("_source16_", 1)[1][:-5]
        data = load(path)
        for record in data["records"]:
            out[(protocol, int(record["index"]))] = {
                "own": float(record["own"]),
                "other_minus_own": float(record["delta_other_minus_own"]),
                "zero_minus_own": float(record["delta_zeroattn_minus_own"]),
            }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-a", required=True, help="NAME=probe directory (baseline)")
    parser.add_argument("--arm-b", required=True, help="NAME=probe directory (treatment)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    name_a, dir_a = args.arm_a.split("=", 1)
    name_b, dir_b = args.arm_b.split("=", 1)
    ce_a, ce_b = load_ce(dir_a, name_a), load_ce(dir_b, name_b)
    source_a, source_b = load_source(dir_a, name_a), load_source(dir_b, name_b)
    common = sorted(set(ce_a) & set(ce_b))
    grouped = {}
    rows = []
    for key in common:
        window, protocol, mode, index = key
        a, b = ce_a[key], ce_b[key]
        if len(a["ce"]) != len(b["ce"]):
            raise ValueError(f"candidate count mismatch at {key}")
        row = {
            "window": window, "decoder": protocol, "query": mode, "index": index,
            "delta_own_b_minus_a": b["own"] - a["own"],
            "delta_other_minus_own_b_minus_a": b["other_minus_own"] - a["other_minus_own"],
            "delta_rank1_b_minus_a": b["rank0"] - a["rank0"],
            "top1_a": a["top1"], "top1_b": b["top1"],
            "candidate_ce_l1_mean_abs_change": mean(
                [abs(x - y) for x, y in zip(a["ce"], b["ce"])]),
        }
        rows.append(row)
        group = grouped.setdefault((window, protocol, mode), [])
        group.append(row)
    ce_summary = {}
    for group, items in sorted(grouped.items()):
        own_delta = [r["delta_own_b_minus_a"] for r in items]
        margin_delta = [r["delta_other_minus_own_b_minus_a"] for r in items]
        rank_delta = [r["delta_rank1_b_minus_a"] for r in items]
        ce_summary["/".join(group)] = {
            "n": len(items),
            "own_a_mean": mean([ce_a[(r["window"], r["decoder"], r["query"], r["index"])]["own"]
                                for r in items]),
            "own_b_mean": mean([ce_b[(r["window"], r["decoder"], r["query"], r["index"])]["own"]
                                for r in items]),
            "paired_own_delta_mean": mean(own_delta),
            "paired_own_delta_ci95": bootstrap_ci(own_delta),
            "paired_margin_delta_mean": mean(margin_delta),
            "paired_margin_delta_ci95": bootstrap_ci(margin_delta),
            "margin_improved_count_b_gt_a": sum(x > 0 for x in margin_delta),
            "rank_delta_mean": mean(rank_delta),
            "rank_improved_count_b_lt_a": sum(x < 0 for x in rank_delta),
            "top1_a": sum(r["top1_a"] for r in items),
            "top1_b": sum(r["top1_b"] for r in items),
            "candidate_ce_l1_mean_abs_change": mean(
                [r["candidate_ce_l1_mean_abs_change"] for r in items]),
        }
    source_rows = []
    source_summary = {}
    for key in sorted(set(source_a) & set(source_b)):
        protocol, index = key
        a, b = source_a[key], source_b[key]
        source_rows.append({
            "decoder": protocol, "index": index,
            "delta_own_b_minus_a": b["own"] - a["own"],
            "delta_other_minus_own_b_minus_a": b["other_minus_own"] - a["other_minus_own"],
            "delta_zero_minus_own_b_minus_a": b["zero_minus_own"] - a["zero_minus_own"],
        })
    for protocol in sorted({r["decoder"] for r in source_rows}):
        items = [r for r in source_rows if r["decoder"] == protocol]
        delta = [r["delta_other_minus_own_b_minus_a"] for r in items]
        source_summary[protocol] = {
            "n": len(items),
            "paired_margin_delta_mean": mean(delta),
            "paired_margin_delta_ci95": bootstrap_ci(delta),
            "margin_improved_count_b_gt_a": sum(x > 0 for x in delta),
            "paired_own_delta_mean": mean([r["delta_own_b_minus_a"] for r in items]),
        }
    result = {
        "schema": "jepa-paired-probes/v1",
        "arm_a": name_a, "arm_b": name_b,
        "ce_common_records": len(common),
        "ce_unmatched_a": len(set(ce_a) - set(ce_b)),
        "ce_unmatched_b": len(set(ce_b) - set(ce_a)),
        "ce": ce_summary,
        "source16": source_summary,
        "rows": rows,
        "source_rows": source_rows,
        "boundary": "Descriptive paired differences and bootstrap over small fixed samples; "
                    "not independent-seed inference, semantic proof or training benefit.",
    }
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    compact = {k: v for k, v in result.items() if k not in ("rows", "source_rows")}
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
