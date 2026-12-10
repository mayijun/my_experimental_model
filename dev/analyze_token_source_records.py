#!/usr/bin/env python3
"""Aggregate per-position source-CE records from probe_crossmodal_source.py.

Only consumes saved token_records.  Confidence intervals resample whole
sequences (index), treating positions within a caption as dependent.  No new
forward passes, token filtering for training, or semantic labels are inferred.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path


def mean(values):
    return statistics.fmean(values) if values else None


def grouped(records, key_fn):
    groups = defaultdict(list)
    for row in records:
        groups[key_fn(row)].append(row)
    return groups


def sequence_bootstrap(records, value_fn, seed=13301, samples=3000):
    by_seq = defaultdict(list)
    for row in records:
        by_seq[row["index"]].append(value_fn(row))
    seq_values = {i: mean(v) for i, v in by_seq.items() if v}
    keys = sorted(seq_values)
    if not keys:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(samples):
        chosen = [seq_values[keys[rng.randrange(len(keys))]] for _ in keys]
        means.append(mean(chosen))
    means.sort()
    return {"sequence_mean": mean(seq_values.values()),
            "ci95_sequence_bootstrap": [means[int(0.025 * (samples - 1))],
                                       means[int(0.975 * (samples - 1))]],
            "n_sequences": len(keys)}


def summarize(records):
    out = {"n_records": len(records), "groups": {}}

    def add(name, rows):
        if not rows:
            out["groups"][name] = {"n_tokens": 0}
            return
        out["groups"][name] = {
            "n_tokens": len(rows),
            "n_sequences": len({r["index"] for r in rows}),
            "own_ce": mean([r["own_ce"] for r in rows]),
            "other_minus_own": mean([r["other_ce"] - r["own_ce"] for r in rows]),
            "zero_minus_own": mean([r["zero_attention_ce"] - r["own_ce"] for r in rows]),
            "other_worse_fraction": mean([r["other_ce"] > r["own_ce"] for r in rows]),
            "other_delta": sequence_bootstrap(
                rows, lambda r: r["other_ce"] - r["own_ce"]),
            "zero_delta": sequence_bootstrap(
                rows, lambda r: r["zero_attention_ce"] - r["own_ce"]),
        }

    add("all", records)
    add("content", [r for r in records if r["is_content"]])
    add("special", [r for r in records if not r["is_content"]])
    for lo, hi in ((0, 3), (3, 8), (8, 16), (16, 10**9)):
        add(f"content_q{lo}_{hi}", [r for r in records if r["is_content"]
                                    and lo <= r["content_position"] < hi])
    for lo, hi in ((0, 12), (12, 20), (20, 10**9)):
        add(f"length{lo}_{hi}", [r for r in records if lo <= r["valid_length"] < hi])
    for lo, hi in ((0, 4), (4, 7), (7, 10**9)):
        add(f"own_ce{lo}_{hi}", [r for r in records if lo <= r["own_ce"] < hi])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="name=token_source.json")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    result = {"schema": "token_source_strata_v1", "runs": {}}
    for item in args.inputs:
        name, path = item.split("=", 1)
        data = json.loads(Path(path).read_text())
        records = data.get("token_records", [])
        result["runs"][name] = {
            "ckpt": data.get("ckpt"), "skip": data.get("skip"),
            "samples_used": data.get("samples_used"),
            "all_mask_query": data.get("all_mask_query"),
            "all_valid_targets": data.get("all_valid_targets"),
            "decoder_valid": data.get("decoder_valid"),
            "decoder_fp32_only": data.get("decoder_fp32_only"),
            **summarize(records),
        }
    result["boundary"] = (
        "Positions within a caption are resampled as whole sequences; CI describes "
        "only these fixed eval captions. other is the next single image source, not "
        "an audited hard negative; zero-attention measures general source dependence. "
        "No token weighting, semantic POS, CE32 ranking, training benefit or "
        "anti-collapse conclusion follows.")
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for name, run in result["runs"].items():
        print("\n", name, "tokens", run["n_records"])
        for group in ("all", "content", "special", "content_q0_3", "content_q3_8",
                      "content_q8_16", "content_q16_1000000000"):
            g = run["groups"].get(group, {})
            if not g.get("n_tokens"):
                continue
            ci = g.get("other_delta", {}).get("ci95_sequence_bootstrap")
            print(group, "n", g["n_tokens"], "other-own",
                  round(g["other_minus_own"], 6), "zero-own",
                  round(g["zero_minus_own"], 6), "CI", None if ci is None else [
                      round(ci[0], 6), round(ci[1], 6)])
    print("WROTE", args.output)


if __name__ == "__main__":
    main()
