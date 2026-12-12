#!/usr/bin/env python
"""Summarize source-CE sensitivity by frozen-teacher identifiability.

This is a generic, parameterized analysis for source probe JSON produced with
global ``source_index`` fields (or explicit ``--index-base`` for old streams).
It estimates descriptive CE gaps, not conditional mutual information.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from dev.common.bits_ledger import NATS_TO_BITS


def _teacher_margins(features: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(features)
    image = z["teacher_image"].astype(np.float64)
    text = z["teacher_text"].astype(np.float64)
    image /= np.linalg.norm(image, axis=1, keepdims=True)
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    sim = image @ text.T
    n = sim.shape[0]
    diag = np.diag(sim)
    row_other = (sim.sum(axis=1) - diag) / max(n - 1, 1)
    col_other = (sim.sum(axis=0) - diag) / max(n - 1, 1)
    row_margin = diag - row_other
    col_margin = diag - col_other
    ranks = np.array([1 + int(np.count_nonzero(sim[i] > sim[i, i])) for i in range(n)])
    return row_margin, col_margin, ranks


def _bootstrap_mean(values: np.ndarray, rng: np.random.Generator, draws: int) -> list[float | None]:
    n = values.size
    if n < 2 or draws <= 0:
        return [None, None]
    take = rng.integers(0, n, size=(draws, n))
    means = values[take].mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("probe_jsons", nargs="+")
    p.add_argument("--teacher-features", required=True,
                   help="NPZ containing teacher_image/teacher_text for the same eval rows")
    p.add_argument("--threshold", type=float, required=True,
                   help="Fixed row-direction teacher own-other cosine threshold")
    p.add_argument("--index-base", default=None,
                   help="Legacy streams: global own row = index_base + 2*record.index; "
                        "use 'skip' to read each file's own skip; new JSON already stores source_index")
    p.add_argument("--bootstrap-draws", type=int, default=10000)
    p.add_argument("--seed", type=int, default=212)
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)

    row_margin, col_margin, ranks = _teacher_margins(Path(args.teacher_features))
    result = {
        "schema": "source-teacher-strata/v1",
        "boundary": "Exploratory/confirmatory descriptive stratification; not CMI, semantic identity, "
                    "strict image necessity, optimization benefit or generalization proof. "
                    "zero_attention is not a zero-source/unconditional model.",
        "teacher_features": str(args.teacher_features),
        "teacher_features_sha256": hashlib.sha256(Path(args.teacher_features).read_bytes()).hexdigest(),
        "threshold_row_margin": args.threshold,
        "files": [],
    }
    for name in args.probe_jsons:
        path = Path(name)
        data = json.loads(path.read_text(encoding="utf-8"))
        records = data.get("records") or []
        rows, delta, zero, nce = [], [], [], []
        for rec in records:
            if "source_index" in rec and args.index_base is None:
                idx = int(rec["source_index"])
            elif args.index_base is not None:
                base = data.get("skip") if args.index_base == "skip" else args.index_base
                if base is None:
                    raise SystemExit(f"{path}: --index-base=skip requires JSON skip")
                idx = int(base) + 2 * int(rec["index"])
            else:
                raise SystemExit(f"{path}: missing source_index; pass --index-base for a legacy stream")
            if not 0 <= idx < row_margin.size:
                raise SystemExit(f"{path}: source row {idx} outside teacher features {row_margin.size}")
            d_other = float(rec["delta_other_minus_own"]) * NATS_TO_BITS
            d_zero = float(rec["delta_zeroattn_minus_own"]) * NATS_TO_BITS
            n_tokens = int(rec["n_ce"])
            if not (np.isfinite(d_other) and np.isfinite(d_zero) and n_tokens > 0):
                raise SystemExit(f"{path}:{rec.get('index')} has non-finite delta or empty n_ce")
            rows.append(idx)
            delta.append(d_other)
            zero.append(d_zero)
            nce.append(n_tokens)
        idx = np.asarray(rows, dtype=np.int64)
        delta = np.asarray(delta, dtype=np.float64)
        zero = np.asarray(zero, dtype=np.float64)
        nce = np.asarray(nce, dtype=np.float64)
        high = row_margin[idx] >= args.threshold
        rng = np.random.default_rng(args.seed)
        groups = {}
        for group_name, mask in (("all", np.ones(idx.size, dtype=bool)),
                                 ("high", high), ("low", ~high),
                                 ("teacher_top1", ranks[idx] == 1),
                                 ("teacher_rank_le16", ranks[idx] <= 16)):
            x = delta[mask]
            z = zero[mask]
            w = nce[mask]
            ci = _bootstrap_mean(x, rng, args.bootstrap_draws)
            zci = _bootstrap_mean(z, rng, args.bootstrap_draws)
            groups[group_name] = {
                "n": int(mask.sum()),
                "source_rows": idx[mask].tolist(),
                "other_minus_own_bits_per_query_mean": float(x.mean()) if x.size else None,
                "other_minus_own_bits_per_query_ci95": ci,
                "other_minus_own_bits_per_token_weighted": (
                    float(np.average(x, weights=w)) if x.size and w.sum() > 0 else None),
                "zeroattn_minus_own_bits_per_query_mean": float(z.mean()) if z.size else None,
                "zeroattn_minus_own_bits_per_query_ci95": zci,
                "teacher_row_margin_mean": float(row_margin[idx[mask]].mean()) if x.size else None,
                "teacher_col_margin_mean": float(col_margin[idx[mask]].mean()) if x.size else None,
            }
        paired = None
        if high.any() and (~high).any() and args.bootstrap_draws > 0:
            # High-minus-low is an unpaired two-group contrast, although each
            # individual CE gap is paired own/other within a query.
            hi = delta[high]
            lo = delta[~high]
            boot = []
            for _ in range(args.bootstrap_draws):
                a = hi[rng.integers(0, hi.size, hi.size)].mean()
                b = lo[rng.integers(0, lo.size, lo.size)].mean()
                boot.append(a - b)
            paired = {
                "high_minus_low_bits_per_query": float(hi.mean() - lo.mean()),
                "ci95": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
                "note": "independent query bootstrap within high/low; not a paired same-query difference",
            }
        result["files"].append({
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "ckpt": data.get("ckpt"),
            "skip": data.get("skip"),
            "samples_used": data.get("samples_used"),
            "eval_pt_sha256": data.get("eval_pt_sha256"),
            "first_source_row": int(idx[0]) if idx.size else None,
            "last_source_row": int(idx[-1]) if idx.size else None,
            "source_rows_strictly_increasing": bool(np.all(np.diff(idx) > 0)) if idx.size else True,
            "groups": groups,
            "high_minus_low": paired,
        })
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for file_result in result["files"]:
        print(Path(file_result["path"]).name)
        for group in ("all", "high", "low", "teacher_top1"):
            g = file_result["groups"][group]
            print(f"  {group:14s} n={g['n']:3d} dO={g['other_minus_own_bits_per_query_mean']} "
                  f"CI={g['other_minus_own_bits_per_query_ci95']}")
        print("  high-low", file_result["high_minus_low"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
