#!/usr/bin/env python3
"""Sequence-grouped W/B spectrum audit on saved C118-style token features.

For each group of consecutive saved sequences, compute exact token-weighted
W=sum_g C_g, sequence-equal V=sum_g C_g/n_g, C=global centered Gram,
B=C-W, N=sum n_g, G=#groups, nu=N-G.  W/N and V/G are separately normalized
covariances.  B=1 records describe one sequence; G=4/32 unions are diagnostic
reference windows, not claims that the current implementation merges
optimizer-step W across microbatches or persists V.

Read-only: no model, Mbar, optimizer or decoder access.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dev.common.stats import covariance_spectrum  # noqa: E402


def matrix_summary(matrix, n, d, rank_cap):
    rec = covariance_spectrum(matrix, float(n))
    rec["rank_cap"] = int(rank_cap)
    rec["rank99_over_cap"] = (
        rec["rank99"] / rank_cap if rec["rank99"] is not None and rank_cap > 0 else None)
    return rec


def summarize_group(rows, d):
    """rows: list of [n_g,d] valid token rows."""
    rows = [x.float() for x in rows if x.numel()]
    n = sum(int(x.size(0)) for x in rows)
    g = len(rows)
    if n == 0 or g == 0:
        return None
    cat = torch.cat(rows, dim=0)
    mu = cat.mean(0)
    w = cat.new_zeros((d, d))
    v = cat.new_zeros((d, d))
    b = cat.new_zeros((d, d))
    lengths = []
    for x in rows:
        n_g = int(x.size(0))
        lengths.append(n_g)
        xc = x - x.mean(0, keepdim=True)
        c_g = xc.t() @ xc
        w += c_g
        # R26.4: V=sum_g C_g/n_g.  Dividing V by G below gives each
        # sequence equal weight; W/N instead weights sequences by n_g.
        v += c_g / float(n_g)
        delta = x.mean(0) - mu
        b += n_g * torch.outer(delta, delta)
    c = (cat - mu).t() @ (cat - mu)
    nu = n - g
    sigma = (w.diagonal() / max(n, 1)).clamp_min(0).sqrt()
    qs = torch.quantile(sigma, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9]))
    cap = min(d, max(nu, 0))
    lengths_t = torch.tensor(lengths, dtype=torch.float32)
    w_cov = w / float(n)
    v_cov = v / float(g)
    return {
        "n": n, "g": g, "nu": nu, "mean_len": n / g,
        "length_min": min(lengths), "length_max": max(lengths),
        "length_cv": float(lengths_t.std(unbiased=False) / lengths_t.mean()),
        "max_group_token_weight": max(lengths) / n,
        "equal_group_weight": 1.0 / g,
        "w_v_cov_max_abs_diff": float((w_cov - v_cov).abs().max()),
        "trace_w_over_n": float(w.diagonal().sum() / n),
        "trace_v_over_g": float(v.diagonal().sum() / g),
        "trace_b_over_n": float(b.diagonal().sum() / n),
        "trace_c_over_n": float(c.diagonal().sum() / n),
        "sigma_mean": float(sigma.mean()),
        "sigma_q10": float(qs[0]), "sigma_q25": float(qs[1]),
        "sigma_median": float(qs[2]), "sigma_q75": float(qs[3]),
        "sigma_q90": float(qs[4]),
        "W": matrix_summary(w, n, d, cap),
        # V/G is already a covariance.  Passing V and G to the common
        # spectrum helper applies /G exactly once, not a second /n_g.
        "V": matrix_summary(v, g, d, cap),
        "B": matrix_summary(b, n, d, min(d, max(g - 1, 0))),
        "C": matrix_summary(c, n, d, min(d, max(n - 1, 0))),
        "reconstruction_error": float((c - w - b).abs().max()),
    }


def flatten_summary(rec):
    out = {k: v for k, v in rec.items() if k not in ("W", "V", "B", "C")}
    for key in ("W", "V", "B", "C"):
        for metric in ("pr_over_d", "rank99", "rank99_over_cap", "top1_energy",
                       "total_trace", "min_eigenvalue_over_spectral_scale"):
            out[f"{key}_{metric}"] = rec[key].get(metric)
    return out


def aggregate(records):
    keys = [
        "n", "mean_len", "length_cv", "max_group_token_weight",
        "trace_w_over_n", "trace_v_over_g", "trace_b_over_n", "trace_c_over_n",
        "sigma_mean", "sigma_q10", "sigma_q25", "sigma_median",
        "W_pr_over_d", "W_rank99", "W_rank99_over_cap", "W_top1_energy",
        "V_pr_over_d", "V_rank99", "V_rank99_over_cap", "V_top1_energy",
        "B_pr_over_d", "B_rank99", "B_top1_energy",
        "C_pr_over_d", "C_rank99", "C_top1_energy",
    ]
    out = {"n_records": len(records)}
    for key in keys:
        vals = [r[key] for r in records if r.get(key) is not None]
        if vals:
            out[key] = {"median": statistics.median(vals),
                        "min": min(vals), "max": max(vals)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("features")
    ap.add_argument("--modality", choices=("text", "image"), default="text")
    ap.add_argument("--chunk-sizes", type=int, nargs="+", default=[1, 4, 32])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="0=all rows after start")
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    blob = torch.load(args.features, map_location="cpu", weights_only=False)
    samples = blob["samples"]
    end = len(samples) if args.limit <= 0 else min(len(samples), args.start + args.limit)
    samples = samples[args.start:end]
    if not samples:
        raise ValueError("empty sample slice")
    d = int(samples[0][f"{args.modality}_mean"].numel())
    rows = [s[f"{args.modality}_rows"] for s in samples]

    output = {"schema": "sequence_within_spectrum_v1", "features": str(args.features),
              "ckpt": blob.get("ckpt"), "modality": args.modality, "d": d,
              "chunks": {}}
    for size in args.chunk_sizes:
        records = []
        for start in range(0, len(rows), size):
            chunk = rows[start:start + size]
            rec = summarize_group(chunk, d)
            if rec is not None:
                rec["start_index"] = int(samples[start]["index"])
                records.append(flatten_summary(rec))
        output["chunks"][str(size)] = {"aggregate": aggregate(records),
                                       "records": records}
    output["boundary"] = (
        "Saved eval rows only; nu=N-G is an algebraic rank cap, not independent "
        "sample count. Current B=1 training loss sees one sequence; G=4/32 are "
        "exact union diagnostics unless the implementation is changed to merge "
        "step windows. No gradient, semantic pairing, CE or training benefit is "
        "inferred from PR/rank99.")
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    for size, chunk in output["chunks"].items():
        a = chunk["aggregate"]
        def med(key):
            x = a.get(key)
            return None if not x else round(x["median"], 5)
        print("G", size, "records", a["n_records"], "N", med("n"),
              "trW/N", med("trace_w_over_n"), "trB/N", med("trace_b_over_n"),
              "sig25", med("sigma_q25"), "Wpr/d", med("W_pr_over_d"),
              "Wr99", med("W_rank99"), "WcapFrac", med("W_rank99_over_cap"),
              "Vpr/d", med("V_pr_over_d"), "Vr99", med("V_rank99"),
              "Vtop1", med("V_top1_energy"),
              "Wtop1", med("W_top1_energy"), "Br99", med("B_rank99"))
    print("WROTE", args.output)


if __name__ == "__main__":
    main()
