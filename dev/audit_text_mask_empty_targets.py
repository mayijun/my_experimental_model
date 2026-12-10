#!/usr/bin/env python3
"""Audit empty replaced-token frequency for B=1 random text masking.

This is a data/RNG-only audit: no model forward, optimizer, M-bar or checkpoint.
For each real tokenized sequence it samples the production mask Bernoulli rule
for several independent repetitions and reports empty-target frequencies by
non-pad length.  It does NOT measure gradient contribution or prove that empty
targets harm training; other losses remain active and fixed-g averaging simply
gives this particular CE term a zero gradient on that microbatch.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import load_blob, restore_tok  # noqa: E402
from training.losses import mask_text  # noqa: E402


def length_bin(n):
    if n <= 8:
        return "<=8"
    if n <= 16:
        return "9-16"
    if n <= 32:
        return "17-32"
    if n <= 64:
        return "33-64"
    return ">=65"


def summarize(rows, accum):
    by_len = defaultdict(lambda: {"sequences": 0, "trials": 0, "empty": 0})
    for row in rows:
        b = by_len[row["length_bin"]]
        b["sequences"] += 1
        b["trials"] += row["trials"]
        b["empty"] += row["empty_trials"]
    for b in by_len.values():
        b["empty_rate"] = b["empty"] / max(1, b["trials"])
    lengths = [r["nonpad_tokens"] for r in rows]
    # Independent per-sequence mask trials; estimate probability all accum
    # microbatches are empty under random cycling with replacement.
    p_empty = sum(r["empty_trials"] for r in rows) / max(
        1, sum(r["trials"] for r in rows))
    return {
        "sequences": len(rows),
        "length_mean": statistics.fmean(lengths) if lengths else None,
        "length_median": statistics.median(lengths) if lengths else None,
        "length_min": min(lengths) if lengths else None,
        "length_max": max(lengths) if lengths else None,
        "empty_microbatch_rate": p_empty,
        "estimated_all_accum_empty_rate_independent": p_empty ** accum,
        "by_length_bin": dict(sorted(by_len.items())),
        "accum": accum,
        "independence_boundary": "accum estimate assumes independent lengths/masks with replacement; real cyclic data order can correlate lengths",
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--split", choices=["train", "eval"], default="train")
    ap.add_argument("--samples", type=int, default=512)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--trials-per-sample", type=int, default=20)
    ap.add_argument("--mask-ratio", type=float, default=0.15)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if a.samples <= 0 or a.trials_per_sample <= 0:
        raise SystemExit("positive samples/trials required")

    # CPU tokenizer/data only; never allocate the 0.3B model.
    device = torch.device("cpu")
    blob = load_blob(a.ckpt)
    tok = restore_tok(blob)
    if tok is None:
        raise RuntimeError("checkpoint has no supported tokenizer_meta")
    pad_id = tok.pad_id
    text_len = int(blob["cfg"].get("text_len", 1024))
    manifest = json.loads(Path(a.manifest).read_text())
    gen = mixture_iterator(
        manifest[a.split], tok, pad_id, text_len, int(blob["cfg"].get("image_size", 256)),
        seed=a.seed, shuffle_buffer=0, include_source=True, augment=False)
    torch.manual_seed(a.seed + 771)
    rows = []
    for _ in range(a.skip):
        next(gen)
    while len(rows) < a.samples:
        _img, ids, source = next(gen)[:3]
        ids = torch.as_tensor(ids).unsqueeze(0)
        valid = ids != pad_id
        n = int(valid.sum())
        if n == 0:
            continue
        empty = 0
        min_replaced = n
        max_replaced = 0
        for _ in range(a.trials_per_sample):
            masked = mask_text(ids, tok.mask_id, a.mask_ratio, device, pad_id=pad_id)
            count = int((valid & (ids != masked)).sum())
            empty += int(count == 0)
            min_replaced = min(min_replaced, count)
            max_replaced = max(max_replaced, count)
        rows.append({
            "index": len(rows), "source": str(source), "nonpad_tokens": n,
            "length_bin": length_bin(n), "trials": a.trials_per_sample,
            "empty_trials": empty, "min_replaced": min_replaced,
            "max_replaced": max_replaced,
            "analytic_empty_probability_if_independent_bernoulli": (1 - a.mask_ratio) ** n,
        })
        if len(rows) % 128 == 0:
            print("AUDITED", len(rows), flush=True)
    out = {
        "schema": "text_mask_empty_target_audit_v1",
        "ckpt": str(Path(a.ckpt).resolve()), "split": a.split,
        "samples": a.samples, "skip": a.skip,
        "trials_per_sample": a.trials_per_sample,
        "mask_ratio": a.mask_ratio, "seed": a.seed,
        "summary": summarize(rows, a.accum),
        "records": rows,
        "boundary": "Mask-only frequencies; no model forward, CE magnitude, gradient norm or full-total contribution. Special/BOS/EOS positions remain eligible exactly as in production.",
    }
    Path(a.output).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["summary"], indent=2))
    print("WROTE", a.output)


if __name__ == "__main__":
    main()
