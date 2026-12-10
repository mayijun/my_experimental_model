#!/usr/bin/env python3
"""Compare student candidate-CE matrices with native teacher image/text similarity.

Inputs are generic: a directory of ``*<arm>_ce32_skip*.json`` files and native
feature files keyed by skip.  For each query row i, CE[i,j] is the student cost
of source image j for target caption i.  Teacher cosine is oriented as
image_i @ text_j.T in the saved features, so it is transposed to score caption i
against source image j.

The analysis is descriptive.  Native similarity is not a semantic-hard-negative
ground truth, and correlation does not identify a trainable objective.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dev.analyze_paired_probes import bootstrap_ci, load_ce, mean  # noqa: E402


def spearman(xs, ys):
    """Average-rank Spearman with tie handling; returns None for constant input."""
    if len(xs) != len(ys) or len(xs) < 3:
        return None

    def ranks(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        start = 0
        while start < len(order):
            end = start + 1
            while end < len(order) and values[order[end]] == values[order[start]]:
                end += 1
            rank = (start + 1 + end) / 2.0  # average of 1-based ranks start+1..end
            for k in range(start, end):
                out[order[k]] = rank
            start = end
        return out

    rx, ry = ranks(xs), ranks(ys)
    mx, my = mean(rx), mean(ry)
    vx = sum((x - mx) ** 2 for x in rx)
    vy = sum((y - my) ** 2 for y in ry)
    if vx <= 0 or vy <= 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(rx, ry)) / math.sqrt(vx * vy)


def load_teacher(path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    ii = blob["image_projected"].float()
    tt = blob["text_projected"].float()
    ii = ii / ii.norm(dim=1, keepdim=True).clamp_min(1e-12)
    tt = tt / tt.norm(dim=1, keepdim=True).clamp_min(1e-12)
    # rows=text/caption i, columns=image/source j.
    return (tt @ ii.t()).tolist(), blob


def residualize_two_way(matrix):
    """Remove additive caption-row and source-column means; return residual matrix.

    The grand mean is included through row+col-grand so the operation is the
    standard two-way additive projection on a complete matrix.  It removes
    difficulty/popularity main effects, not interactions or semantic alignment.
    """
    n = len(matrix)
    row = [mean(r) for r in matrix]
    col = [mean([matrix[i][j] for i in range(n)]) for j in range(n)]
    grand = mean(row)
    return [[matrix[i][j] - row[i] - col[j] + grand for j in range(n)]
            for i in range(n)]


def analyze_matrix(ce, teacher, n_high=5):
    n = len(ce)
    assert len(teacher) == n and all(len(r) == n for r in teacher)
    rows = []
    for i in range(n):
        other = [j for j in range(n) if j != i]
        rho = spearman([teacher[i][j] for j in range(n)],
                       [-ce[i][j] for j in range(n)])
        high = sorted(other, key=lambda j: teacher[i][j], reverse=True)[:n_high]
        low = sorted(other, key=lambda j: teacher[i][j])[:n_high]
        high_ce = mean([ce[i][j] for j in high])
        low_ce = mean([ce[i][j] for j in low])
        own = ce[i][i]
        rows.append({
            "index": i,
            "own_ce": own,
            "own_teacher_cos": teacher[i][i],
            "row_spearman_teacher_vs_neg_ce": rho,
            "high_teacher_ce_mean": high_ce,
            "low_teacher_ce_mean": low_ce,
            "high_minus_low_ce": high_ce - low_ce,
            "own_minus_high_teacher_ce": own - high_ce,
            "own_minus_low_teacher_ce": own - low_ce,
            "high_teacher_indices": high,
            "low_teacher_indices": low,
        })
    ce_res = residualize_two_way(ce)
    for row in rows:
        i = row["index"]
        high, low = row["high_teacher_indices"], row["low_teacher_indices"]
        high_res = mean([ce_res[i][j] for j in high])
        low_res = mean([ce_res[i][j] for j in low])
        row["high_teacher_residual_ce_mean"] = high_res
        row["low_teacher_residual_ce_mean"] = low_res
        row["high_minus_low_residual_ce"] = high_res - low_res
    offdiag = [(teacher[i][j], -ce[i][j]) for i in range(n) for j in range(n) if i != j]
    pooled_rho = spearman([x for x, _ in offdiag], [y for _, y in offdiag])
    teacher_res = residualize_two_way(teacher)
    off_res = [(teacher_res[i][j], -ce_res[i][j])
               for i in range(n) for j in range(n) if i != j]
    residual_rho = spearman([x for x, _ in off_res], [y for _, y in off_res])
    return {
        "n": n,
        "row_spearman_median": statistics.median(
            [r["row_spearman_teacher_vs_neg_ce"] for r in rows
             if r["row_spearman_teacher_vs_neg_ce"] is not None]),
        "row_spearman_positive_count": sum(
            (r["row_spearman_teacher_vs_neg_ce"] or 0) > 0 for r in rows),
        "pooled_offdiag_spearman": pooled_rho,
        "two_way_residual_offdiag_spearman": residual_rho,
        "high_minus_low_ce_mean": mean([r["high_minus_low_ce"] for r in rows]),
        "high_minus_low_ce_ci95": bootstrap_ci(
            [r["high_minus_low_ce"] for r in rows]),
        "high_minus_low_ce_positive_count": sum(
            r["high_minus_low_ce"] > 0 for r in rows),
        "high_minus_low_residual_ce_mean": mean(
            [r["high_minus_low_residual_ce"] for r in rows]),
        "high_minus_low_residual_ce_ci95": bootstrap_ci(
            [r["high_minus_low_residual_ce"] for r in rows]),
        "high_minus_low_residual_ce_positive_count": sum(
            r["high_minus_low_residual_ce"] > 0 for r in rows),
        "own_minus_high_teacher_ce_mean": mean(
            [r["own_minus_high_teacher_ce"] for r in rows]),
        "own_minus_low_teacher_ce_mean": mean(
            [r["own_minus_low_teacher_ce"] for r in rows]),
        "rows": rows,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ce_dir")
    ap.add_argument("--arm", required=True, help="filename arm token, e.g. control or c134")
    ap.add_argument("--teacher-skip", action="append", required=True,
                    metavar="SKIP=FEATURES_PT", help="repeat for each CE window")
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    teachers = {}
    for item in args.teacher_skip:
        skip, path = item.split("=", 1)
        # load_ce parses the window from the right: ..._ce32_skip0_valid.
        teachers[skip if skip.startswith("skip") else f"skip{skip}"] = load_teacher(path)
    ce = load_ce(args.ce_dir, args.arm)
    groups = {}
    for (window, protocol, mode, index), value in ce.items():
        # Candidate CE records are local to their skip window (0..31); the
        # teacher feature matrix uses the same local row order.
        groups.setdefault((window, protocol, mode), {})[index] = value
    out = {"schema": "teacher-ce-ranking/v1", "arm": args.arm,
           "teacher": "native SigLIP projected cosine; fixed before looking at student CE",
           "groups": {}}
    for (window, protocol, mode), by_index in sorted(groups.items()):
        if window not in teachers:
            continue
        teacher, blob = teachers[window]
        # load_ce values are dicts; only the complete candidate row belongs here.
        ce_rows = {i: value["ce"] for i, value in by_index.items()}
        indices = sorted(ce_rows)
        if indices != list(range(len(indices))):
            raise ValueError(f"{window}/{protocol}/{mode}: non-contiguous local indices {indices}")
        ce_matrix = [ce_rows[i] for i in indices]
        result = analyze_matrix(ce_matrix, teacher)
        result["teacher_model"] = blob.get("model")
        result["teacher_attention_mask"] = blob.get("attention_mask")
        out["groups"][f"{window}/{protocol}/{mode}"] = result
        compact = {k: v for k, v in result.items() if k != "rows"}
        print(window, protocol, mode, json.dumps(compact, ensure_ascii=False))
    Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print("WROTE", args.output)


if __name__ == "__main__":
    main()
