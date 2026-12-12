"""Summarize teacher-ridge/RBF probe JSON across depths, pools and split seeds.

Usage:
  python dev/summarize_teacher_ridge.py RAW.json [--csv out.csv]

The input is produced by dev/probe_teacher_ridge.py.  This script only reads the
stored metrics; it never recomputes scores or fills missing experiments.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _row(source, modality, key, split, rbf):
    raw = rbf["holdout_retrieval"]
    ctr = rbf["holdout_retrieval_centered"]
    null = rbf.get("null") or []
    # _retrieval names q->k "i2t".  For text-source cross targets the first
    # direction is actually text->image, so swap to true modality directions.
    swap = modality == "text"
    def pair(d, a, b):
        return (d[b], d[a]) if swap else (d[a], d[b])
    raw_i2t, raw_t2i = pair(raw, "i2t_correct", "t2i_correct")
    ctr_i2t, ctr_t2i = pair(ctr, "i2t_correct", "t2i_correct")
    null_i2t = sum(pair(n["holdout_retrieval_centered"], "i2t_correct", "t2i_correct")[0] for n in null) / len(null) if null else None
    null_t2i = sum(pair(n["holdout_retrieval_centered"], "i2t_correct", "t2i_correct")[1] for n in null) / len(null) if null else None
    fit_i2t, fit_t2i = pair(rbf["fit_retrieval"], "i2t_correct", "t2i_correct")
    return {
        "source": source,
        "modality": modality,
        "layer": key,
        "split": split,
        "selection": (rbf.get("selected") or {}).get("selection"),
        "lambda": (rbf.get("selected") or {}).get("lambda"),
        "gamma_factor": (rbf.get("selected") or {}).get("gamma_factor"),
        "r2_holdout": rbf.get("r2_holdout"),
        "raw_i2t": raw_i2t,
        "raw_t2i": raw_t2i,
        "ctr_i2t": ctr_i2t,
        "ctr_t2i": ctr_t2i,
        "n_holdout": raw["n"],
        "null_ctr_i2t_mean": null_i2t,
        "null_ctr_t2i_mean": null_t2i,
        "fit_i2t": fit_i2t,
        "fit_t2i": fit_t2i,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("json", nargs="+")
    p.add_argument("--csv")
    args = p.parse_args(argv)
    rows = []
    for name in args.json:
        path = Path(name)
        report = json.loads(path.read_text(encoding="utf-8"))
        source = path.name
        for modality, layers in report.get("modalities", {}).items():
            for key, entry in layers.items():
                ext = entry.get("external_cross_rbf")
                if ext:
                    rows.append(_row(source, modality, key, "external", ext))
                rbf = entry.get("cross_rbf")
                if not rbf:
                    continue
                rows.append(_row(source, modality, key, "123", rbf))
                for rep in entry.get("split_replicates") or []:
                    rows.append(_row(source, modality, key, str(rep["seed"]), rep["cross_rbf"]))
    fields = list(rows[0]) if rows else []
    if args.csv:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    for row in rows:
        if row["split"] not in ("123", "external"):
            continue
        print(
            f"{row['source']} {row['modality']:5s} {row['layer']:18s} "
            f"R2={row['r2_holdout']:+.3f} "
            f"raw={row['raw_i2t']:3d}/{row['raw_t2i']:3d} "
            f"ctr={row['ctr_i2t']:3d}/{row['ctr_t2i']:3d} "
            f"null={row['null_ctr_i2t_mean']}/{row['null_ctr_t2i_mean']}"
        )
    if args.csv:
        print(f"wrote {len(rows)} rows to {args.csv}")


if __name__ == "__main__":
    main()
