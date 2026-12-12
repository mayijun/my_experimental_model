#!/usr/bin/env python
"""Estimate a fixed pixelwise mean image from a manifest split and score it.

No model forward/GPU required.  The training mean is estimated only from the
selected train stream and then evaluated on separate eval rows.  This is a
low-order color/layout baseline, not a conditional generative model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from model.config import config_from_checkpoint  # noqa: E402
from model.image_recon import normalize_image_target  # noqa: E402


def evaluate_fixed_mean_baseline(mean: torch.Tensor, eval_images: torch.Tensor) -> dict:
    """Pure baseline math for one fixed mean image and all eval targets."""
    if mean.ndim != 4 or mean.shape[0] != 1 or eval_images.ndim != 4:
        raise ValueError("mean must be [1,C,H,W] and eval [N,C,H,W]")
    if mean.shape[1:] != eval_images.shape[1:]:
        raise ValueError("mean/eval image shapes differ")
    scalar = float(mean.mean())
    mse = float((eval_images - mean).square().mean())
    zero = float(eval_images.square().mean())
    return {
        "train_pixelwise_mean_mse_on_eval": mse,
        "train_global_scalar_mean": scalar,
        "train_global_scalar_mean_mse_on_eval": float(
            (eval_images - scalar).square().mean()),
        "zero_prediction_mse_on_eval": zero,
        "relative_mse_vs_zero": mse / max(zero, 1e-12),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest")
    p.add_argument("--tokenizer", default=None,
                   help="Override tokenizer model; default restores checkpoint tokenizer_meta")
    p.add_argument("--ckpt", required=True,
                   help="Checkpoint cfg supplies image_size/text_len/rgb normalization")
    p.add_argument("--train-samples", type=int, default=512)
    p.add_argument("--eval-skip", type=int, default=0)
    p.add_argument("--eval-samples", type=int, default=64)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)
    if args.train_samples < 1 or args.eval_samples < 1:
        raise SystemExit("sample counts must be positive")

    from dev.common.ckpt import restore_tok
    from data_prepare.hf_datasets import SigLIPTokenizer
    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False, mmap=True)
    cfg = config_from_checkpoint(blob["cfg"])
    tok = restore_tok(blob)
    if args.tokenizer:
        tok = SigLIPTokenizer(args.tokenizer)
    if tok is None:
        raise SystemExit("checkpoint tokenizer_meta unavailable; pass --tokenizer explicitly")
    manifest = json.loads(Path(args.manifest).read_text())

    def rows(split, skip, count):
        it = mixture_iterator(
            manifest[split], tok, tok.pad_id, cfg.text_len, cfg.image_size,
            seed=args.seed, shuffle_buffer=0, include_source=True, augment=False)
        for _ in range(skip):
            next(it)
        for i in range(count):
            image, ids, source = next(it)
            yield i, image, source

    total = None
    count = 0
    train_hashes = []
    for i, image, source in rows("train", 0, args.train_samples):
        x = image.float().unsqueeze(0)
        total = x if total is None else total + x
        count += 1
        if i < 16:
            train_hashes.append(hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest())
    train_mean = normalize_image_target(cfg, total / count)
    targets = []
    eval_hashes = []
    for i, image, source in rows("eval", args.eval_skip, args.eval_samples):
        x = normalize_image_target(cfg, image.float().unsqueeze(0))
        targets.append(x)
        if i < 64:
            eval_hashes.append(hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest())
    targets = torch.cat(targets, dim=0)
    if train_mean.shape[-2:] != targets.shape[-2:]:
        raise SystemExit("train/eval image shape mismatch")
    baseline = evaluate_fixed_mean_baseline(train_mean, targets)
    overlap = sorted(set(train_hashes) & set(eval_hashes))
    result = {
        "schema": "image-mean-baseline/v1",
        "manifest": args.manifest,
        "ckpt_cfg_only": args.ckpt,
        "image_size": cfg.image_size,
        "text_len": cfg.text_len,
        "rgb_normalization": cfg.rgb_normalization,
        "train_samples": count,
        "eval_skip": args.eval_skip,
        "eval_samples": args.eval_samples,
        "seed": args.seed,
        "shuffle_buffer": 0,
        "augment": False,
        **baseline,
        "first16_train_first64_eval_tensor_hash_overlap": len(overlap),
        "boundary": "fixed pixelwise mean estimated from train rows only; no model, "
                    "conditional text or instance information. Hash overlap checks only "
                    "first16 train versus first64 eval rows and is not a deduplication audit.",
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
