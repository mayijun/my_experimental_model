#!/usr/bin/env python3
"""Leave-one-query-out source-prototype readout for reader message tensors.

Given m[q,j], take the message for query q's own source j_q and compare it with
every source prototype p_j^(-q), where p_j^(-q) is the mean of m[k,j] over all
other queries k.  Candidate columns therefore index prototype source identities.
Score each by negative squared Euclidean distance or cosine.  Raw and per-query
centered matrices are reported separately.  This is source-identity decoding
across different text queries, not paired CE accuracy.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dev.analyze_paired_probes import bootstrap_ci, mean  # noqa: E402


def center_queries(m):
    return m - m.mean(dim=1, keepdim=True)


def geometry(m):
    q, c, d = m.shape
    flat = m.reshape(q * c, d)
    source_means = m.mean(dim=0)
    query_means = m.mean(dim=1)
    total_center = flat - flat.mean(0)
    grand_mean = m.mean(dim=(0, 1))
    source_center = source_means - grand_mean
    query_center = query_means - grand_mean
    total_var = float(total_center.square().sum() / (q * c))
    source_var = float(source_center.square().sum() / c)
    query_var = float(query_center.square().sum() / q)
    residual = (m - source_means.unsqueeze(0) - query_means.unsqueeze(1)
                + grand_mean)
    # All three component energies are mean squared VECTOR norms per cell;
    # do not mix this with the per-coordinate RMS values below.
    residual_var = float(residual.square().sum(dim=-1).mean())
    within_source = m - source_means.unsqueeze(0)
    within_source_rms = float(within_source.square().mean().sqrt())
    cell_rms = float(m.square().mean().sqrt())
    query_dispersion_rms = float(query_center.square().mean().sqrt())
    norm = float(m.norm(dim=-1).mean())
    return {
        "q": q, "c": c, "d": d, "message_rms": norm / (d ** 0.5),
        "cell_rms": cell_rms,
        "within_source_query_rms": within_source_rms,
        "within_source_over_cell_rms": within_source_rms / max(cell_rms, 1e-30),
        "query_mean_dispersion_rms": query_dispersion_rms,
        "total_energy_per_cell": total_var,
        "source_main_energy": source_var,
        "query_main_energy": query_var,
        "additive_residual_energy": residual_var,
        "source_over_total": source_var / max(total_var, 1e-30),
        "query_over_total": query_var / max(total_var, 1e-30),
        "residual_over_total": residual_var / max(total_var, 1e-30),
    }


def _own_indices(q, c, own_indices):
    if q < 2:
        raise ValueError("leave-one-out readout requires at least two queries")
    if c < 2:
        raise ValueError("source classification requires at least two candidates")
    if own_indices is None:
        if q > c:
            raise ValueError("own_indices is required when queries outnumber sources")
        return torch.arange(q)
    own = torch.as_tensor(own_indices, dtype=torch.long)
    if own.shape != (q,):
        raise ValueError("own_indices must contain one source column per query")
    if ((own < 0) | (own >= c)).any():
        raise ValueError("own_indices contains an out-of-range source column")
    return own


def loo_scores(m, metric, own_indices=None):
    q, c, d = m.shape
    own_indices = _own_indices(q, c, own_indices)
    scores = torch.empty(q, c)
    for i in range(q):
        mask = torch.arange(q) != i
        prototypes = m[mask].mean(dim=0)  # [C,D]
        x = m[i, own_indices[i]]  # one own-source message vector [D]
        if metric == "cosine":
            xn = F.normalize(x, dim=-1)
            pn = F.normalize(prototypes, dim=-1)
            scores[i] = (pn * xn.unsqueeze(0)).sum(dim=-1)
        elif metric == "l2":
            scores[i] = -(x.unsqueeze(0) - prototypes).square().sum(dim=-1)
        else:
            raise ValueError(metric)
    return scores


def loo_cell_scores(m, metric, own_indices=None):
    """Return [query, evaluated source column, prototype source column] scores."""
    q, c, d = m.shape
    _own_indices(q, c, own_indices)
    scores = torch.empty(q, c, c)
    for i in range(q):
        prototypes = m[torch.arange(q) != i].mean(dim=0)  # [C,D]
        x = m[i]  # [C,D], including non-own query/source cells
        if metric == "cosine":
            xn = F.normalize(x, dim=-1)
            pn = F.normalize(prototypes, dim=-1)
            scores[i] = xn @ pn.t()
        elif metric == "l2":
            scores[i] = -(x.unsqueeze(1) - prototypes.unsqueeze(0)).square().sum(-1)
        else:
            raise ValueError(metric)
    return scores


def summarize_cell_scores(scores, own_indices=None):
    """Classify every evaluated source column; margins bootstrap over queries."""
    q, c, c2 = scores.shape
    if c != c2:
        raise ValueError("cell scores must be [Q,C,C]")
    own_indices = _own_indices(q, c, own_indices)
    labels = torch.arange(c).unsqueeze(0).expand(q, c)
    rows = torch.arange(c).unsqueeze(0).expand(q, c)
    own_score = scores.gather(2, labels.unsqueeze(-1)).squeeze(-1)
    ranks = (scores > own_score.unsqueeze(-1)).sum(-1)
    margins = own_score - (scores.sum(-1) - own_score) / (c - 1)
    paired_mask = rows == own_indices.unsqueeze(1)
    subsets = {"all_cells": torch.ones_like(paired_mask),
               "paired_cells": paired_mask,
               "nonpaired_cells": ~paired_mask}
    result = {}
    for name, mask in subsets.items():
        query_means = margins[mask].new_zeros(q)
        query_counts = mask.sum(1)
        for i in range(q):
            if query_counts[i]:
                query_means[i] = margins[i, mask[i]].mean()
        active_queries = query_counts > 0
        selected_ranks = ranks[mask]
        selected_margins = margins[mask]
        active_means = query_means[active_queries]
        result[name] = {
            "n_cells": int(mask.sum()),
            "n_queries": int(active_queries.sum()),
            "top1": int((selected_ranks == 0).sum()),
            "top5": int((selected_ranks < 5).sum()),
            "top1_fraction": float((selected_ranks == 0).float().mean()),
            "mean_rank_zero_best": float(selected_ranks.float().mean()),
            "median_rank_zero_best": float(selected_ranks.float().median()),
            "margin_mean_cells": float(selected_margins.mean()),
            "margin_mean_per_query": float(active_means.mean()),
            "margin_query_mean_ci95": bootstrap_ci(active_means.tolist()),
            "own_better_cell_count": int((selected_margins > 0).sum()),
            "chance_top1": 1.0 / c,
        }
    return result


def summarize_scores(scores, own_indices=None):
    q, c = scores.shape
    own_indices = _own_indices(q, c, own_indices)
    rows = torch.arange(q)
    own = scores[rows, own_indices]
    ranks = (scores > own.unsqueeze(1)).sum(dim=1)
    margins = []
    for i in range(q):
        other_mask = torch.arange(c) != own_indices[i]
        margins.append(float(own[i] - scores[i, other_mask].mean()))
    ranks_list = ranks.tolist()
    return {
        "top1": int((ranks == 0).sum()),
        "top5": int((ranks < 5).sum()),
        "mean_rank_zero_best": mean(ranks_list),
        "median_rank_zero_best": float(torch.tensor(ranks_list, dtype=torch.float).median()),
        "own_minus_other_score_mean": mean(margins),
        "own_minus_other_score_ci95": bootstrap_ci(margins),
        "own_better_count": sum(x > 0 for x in margins),
        "rank_zero_best_by_query": ranks_list,
    }


def analyze_blob(blob):
    out = {"ckpt": blob.get("ckpt"), "skip": blob.get("skip"), "modes": {}}
    own_indices = blob.get("own_source_columns")
    for mode, payload in blob["modes"].items():
        m = payload["messages"].float()
        variants = {"raw": m, "query_centered": center_queries(m)}
        out["modes"][mode] = {"geometry": geometry(m), "readouts": {}}
        for name, x in variants.items():
            out["modes"][mode]["readouts"][name] = {}
            for metric in ("cosine", "l2"):
                scores = loo_scores(x, metric, own_indices=own_indices)
                result = summarize_scores(scores, own_indices=own_indices)
                result["chance_top1"] = 1.0 / m.size(1)
                result["cell_classification"] = summarize_cell_scores(
                    loo_cell_scores(x, metric, own_indices=own_indices),
                    own_indices=own_indices)
                out["modes"][mode]["readouts"][name][metric] = result
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("features", nargs="+", help="name=features.pt")
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    result = {"schema": "reader-source-identity-analysis/v1", "windows": {}}
    for spec in args.features:
        name, path = spec.split("=", 1)
        blob = torch.load(path, map_location="cpu", weights_only=False)
        result["windows"][name] = analyze_blob(blob)
        for mode, v in result["windows"][name]["modes"].items():
            print(name, mode, "geom", json.dumps(v["geometry"]))
            for variant, metrics in v["readouts"].items():
                for metric, r in metrics.items():
                    cells = r["cell_classification"]
                    print(" ", variant, metric, "paired top1", r["top1"],
                          "rank", round(r["mean_rank_zero_best"], 3),
                          "margin", round(r["own_minus_other_score_mean"], 6),
                          "CI", [round(x, 6) for x in r["own_minus_other_score_ci95"]],
                          "nonpaired top1",
                          cells["nonpaired_cells"]["top1"],
                          "/", cells["nonpaired_cells"]["n_cells"])
    result["boundary"] = (
        "LOO source prototypes use other queries for every candidate. The paired "
        "readout classifies m[i,j_i]; cell classification separately evaluates "
        "paired and nonpaired (i,j) source columns. High nonpaired accuracy means "
        "source identity preservation, not correct query-source selection. Neither "
        "is semantic retrieval, cross-modal CE improvement, causal source use or "
        "trainable-linear generalization. Query centering removes additive per-query "
        "mean only; raw scores can be dominated by shared query/common-mode direction. "
        "Each window uses its fixed Q/C as recorded in geometry; bootstrap resamples "
        "queries within that window.")
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("WROTE", args.output)


if __name__ == "__main__":
    main()
