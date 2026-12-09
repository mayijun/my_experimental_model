#!/usr/bin/env python3
"""Estimate fixed per-channel RGB statistics from a manifest training stream.

Required explicit inputs avoid silently binding a diagnostic to one run:

  python dev/estimate_rgb_stats.py MANIFEST --tokenizer-ckpt CKPT \
      --images 2048 --image-size 256 --output rgb_stats.json

The stream uses ``augment=False`` and ``shuffle_buffer=0``.  Statistics are
accumulated in float64 from the resized ``[0,1]`` RGB tensors.  They describe
the consumed sample prefix, not an exact full-dataset population estimate.
No model is built and no training occurs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import load_blob, restore_tok  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest")
    ap.add_argument("--tokenizer-ckpt", required=True,
                    help="checkpoint containing tokenizer_meta (weights are not loaded)")
    ap.add_argument("--images", type=int, required=True)
    ap.add_argument("--image-size", type=int, required=True)
    ap.add_argument("--text-len", type=int, default=64)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if a.images <= 0:
        ap.error("--images must be positive")

    blob = load_blob(a.tokenizer_ckpt)
    tok = restore_tok(blob)
    if tok is None:
        raise ValueError("checkpoint lacks tokenizer_meta supported by restore_tok")
    manifest_bytes = Path(a.manifest).read_bytes()
    manifest = json.loads(manifest_bytes)
    if "train" not in manifest:
        raise ValueError("manifest has no train split")
    stream = mixture_iterator(
        manifest["train"], tok, tok.pad_id, a.text_len, a.image_size,
        seed=a.seed, shuffle_buffer=0, augment=False, include_source=True)

    count = 0
    sum_c = torch.zeros(3, dtype=torch.float64)
    sumsq_c = torch.zeros(3, dtype=torch.float64)
    pixels_per_image = a.image_size * a.image_size
    sources = {}
    while count < a.images:
        image, _ids, source = next(stream)
        if image.shape[0] != 3:
            raise ValueError(f"expected RGB first axis 3, got {tuple(image.shape)}")
        x = image.double()
        if not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError("image tensor is non-finite or outside [0,1]")
        sum_c += x.sum(dim=(1, 2))
        sumsq_c += x.square().sum(dim=(1, 2))
        count += 1
        source = str(source)
        sources[source] = sources.get(source, 0) + 1

    n_values = count * pixels_per_image
    mean = sum_c / n_values
    second = sumsq_c / n_values
    var = (second - mean.square()).clamp_min(0.0)
    std = var.sqrt()
    if not torch.isfinite(std).all() or (std <= 0).any():
        raise RuntimeError(f"invalid RGB std: {std.tolist()}")

    result = {
        "schema": "c120_fixed_rgb_stats_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mean": [float(x) for x in mean],
        "scale": [float(x) for x in std],
        "scale_kind": "population_std_over_consumed_pixels",
        "second_moment": [float(x) for x in second],
        "n_images": count,
        "pixels_per_image": pixels_per_image,
        "values_per_channel": n_values,
        "image_size": a.image_size,
        "color": "RGB",
        "value_range": [0.0, 1.0],
        "augment": False,
        "shuffle_buffer": 0,
        "seed": a.seed,
        "text_len": a.text_len,
        "sources": sources,
        "source": (f"manifest train prefix; images={count}; image_size={a.image_size}; "
                   f"augment=False; shuffle_buffer=0; seed={a.seed}"),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "sha256": "",
        "scope": ("Sampled training-stream prefix, not an exact full-dataset estimate. "
                  "Mean/std are fixed constants for subsequent runs; no current-batch "
                  "normalization and no input normalization for the image encoder."),
    }
    canonical = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    result["sha256"] = hashlib.sha256(canonical).hexdigest()
    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in
                      ("mean", "scale", "n_images", "values_per_channel", "sha256")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
