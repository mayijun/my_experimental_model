#!/usr/bin/env python3
"""Summarize C142-style reader attention matrices without inventing pair labels.

Input feature .pt files contain [Q,C] per-cell metrics and [Q,C,H,S] caption
mean attention maps.  Own means diagonal i=j_i; non-own means j!=i.  Bootstrap
resamples query rows, not individual cells.  This is descriptive geometry, not
a retrieval/grounding/CE significance test.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dev.analyze_paired_probes import bootstrap_ci  # noqa: E402


METRICS = (
    "entropy", "max_weight", "position_cosine", "position_tv",
    "output_delta", "actual_v_rms", "uniform_v_rms",
)


def summarize_rows(values):
    values = [float(x) for x in values]
    return {"mean": sum(values) / len(values), "n": len(values),
            "ci95": bootstrap_ci(values)}


def own_nonown_values(x):
    q, c = x.shape
    if q != c:
        raise ValueError("own/non-own requires paired Q=C windows")
    own = torch.arange(q)
    own_values = x[own, own]
    nonown = torch.stack([x[i, torch.arange(c) != i].mean() for i in range(q)])
    return own_values, nonown


def head_map_similarity(wbar):
    """Per-head cosine across captions for fixed source and across sources for fixed caption."""
    q, c, h, s = wbar.shape
    same_source = torch.empty(c, h)
    same_caption = torch.empty(q, h)
    for head in range(h):
        for j in range(c):
            rows = wbar[:, j, head, :]
            normalized = torch.nn.functional.normalize(rows, dim=-1)
            sim = normalized @ normalized.t()
            same_source[j, head] = (
                (sim.sum() - sim.diag().sum()) / (q * (q - 1)))
        for i in range(q):
            rows = wbar[i, :, head, :]
            normalized = torch.nn.functional.normalize(rows, dim=-1)
            sim = normalized @ normalized.t()
            same_caption[i, head] = (
                (sim.sum() - sim.diag().sum()) / (c * (c - 1)))
    source_head_mean = same_source.mean(0)
    caption_head_mean = same_caption.mean(0)
    return {
        "same_source_across_caption_cos_by_head_mean": source_head_mean.tolist(),
        "same_source_min_over_heads": float(source_head_mean.min()),
        "same_source_head_with_min": int(source_head_mean.argmin()),
        "same_caption_across_source_cos_by_head_mean": caption_head_mean.tolist(),
        "same_caption_min_over_heads": float(caption_head_mean.min()),
        "same_caption_head_with_min": int(caption_head_mean.argmin()),
        "boundary": "Post-hoc head description, not a selected/specialized-head test.",
    }


def analyze_blob(blob):
    q, c = blob["entropy"].shape
    if q != c:
        raise ValueError("this summary expects paired Q=C windows")
    own = torch.arange(q)
    out = {"skip": blob.get("skip"), "mode": blob.get("mode"), "q": q, "c": c,
           "source_tokens_mean": float(blob["source_counts"].float().mean()),
           "metrics": {}}
    for name in METRICS:
        x = blob[name].float()
        own_values, nonown = own_nonown_values(x)
        out["metrics"][name] = {
            "own_per_query": summarize_rows(own_values),
            "nonown_mean_per_query": summarize_rows(nonown),
            "own_minus_nonown": summarize_rows(own_values - nonown),
        }
    wbar = blob["wbar"].float()
    # wbar[query, source, head, source_token].  Same-source/cross-caption and
    # same-caption/cross-source map similarities are already computed remotely;
    # retain their empirical dispersion here from stored maps when useful.
    out["attention_map_shape"] = list(wbar.shape)
    out["head_map_similarity"] = head_map_similarity(wbar)
    out["boundary"] = (
        "own/non-own is candidate-index geometry, not audited hard-negative "
        "semantics. Query bootstrap covers only this fixed window; no causal, "
        "grounding, CE or training-generalization conclusion.")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("features", nargs="+", help="name=path.pt")
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    result = {"schema": "reader-attention-condition-summary/v1", "windows": {}}
    rows = []
    for spec in args.features:
        name, path = spec.split("=", 1)
        blob = torch.load(path, map_location="cpu", weights_only=False)
        analysis = analyze_blob(blob)
        result["windows"][name] = analysis
        for metric, values in analysis["metrics"].items():
            rows.append({"window": name, "metric": metric,
                         "own_mean": values["own_per_query"]["mean"],
                         "nonown_mean": values["nonown_mean_per_query"]["mean"],
                         "own_minus_nonown": values["own_minus_nonown"]["mean"],
                         "delta_ci95_low": values["own_minus_nonown"]["ci95"][0],
                         "delta_ci95_high": values["own_minus_nonown"]["ci95"][1]})
            print(name, metric,
                  "own", round(values["own_per_query"]["mean"], 6),
                  "nonown", round(values["nonown_mean_per_query"]["mean"], 6),
                  "delta", round(values["own_minus_nonown"]["mean"], 6),
                  "CI", [round(x, 6) for x in values["own_minus_nonown"]["ci95"]])
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    csv_path = Path(args.output).with_suffix(".csv")
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("WROTE", args.output, "and", csv_path)


if __name__ == "__main__":
    main()
