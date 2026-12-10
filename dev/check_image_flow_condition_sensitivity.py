#!/usr/bin/env python3
"""C165 diagnostic: velocity magnitude and Z sensitivity on cached real data."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import load_blob, restore_tok  # noqa: E402
from model.config import config_from_checkpoint  # noqa: E402
from model.image_flow import image_to_patches  # noqa: E402
from model.image_recon import normalize_image_target  # noqa: E402
from model.jepa import MultimodalJEPA  # noqa: E402
from training.losses import maybe_autocast  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("adapter")
    ap.add_argument("--split", choices=["train", "eval"], default="train")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    device = torch.device("cuda")
    blob = load_blob(a.ckpt)
    cfg = config_from_checkpoint(blob["cfg"])
    cfg.image_flow_weight = 0.1
    tok = restore_tok(blob)
    model = MultimodalJEPA(cfg, blob["vocab_size"]).to(device)
    model.load_state_dict_for_restore(blob["model"], strict=True)
    model.restore_missing_targets_from_online(blob["model"])
    model.image_flow.load_state_dict(torch.load(a.adapter, map_location="cpu",
                                                weights_only=True), strict=False)
    model.to(dtype=torch.bfloat16).eval()
    man = json.loads(Path(a.manifest).read_text())
    gen = mixture_iterator(man[a.split], tok, tok.pad_id, cfg.text_len,
                          cfg.image_size, seed=123, shuffle_buffer=0,
                          include_source=True, augment=False)
    for _ in range(a.skip):
        next(gen)
    records = []
    for index in range(a.samples):
        img, ids, _ = next(gen)
        img = img.unsqueeze(0).to(device, dtype=torch.bfloat16)
        with torch.no_grad(), maybe_autocast(device):
            z, valid = model.image_online(img)
        y = image_to_patches(normalize_image_target(cfg, img.float()),
                             cfg.vision_patch).to(z.dtype)
        noise = torch.zeros_like(y)
        for tv in (0.2, 0.5, 0.8):
            t = z.new_full((1,), tv)
            with torch.no_grad(), maybe_autocast(device):
                pred = model.image_flow.velocity(z, y, t, valid)
                # Token permutation is a Z-sensitivity proxy, not a semantic
                # other-image control.
                generator = torch.Generator(device=device).manual_seed(16500 + index)
                perm = torch.randperm(z.size(1), device=device, generator=generator)
                z_perm = z[:, perm]
                pred_perm = model.image_flow.velocity(z_perm, y, t, valid)
            records.append({"index": index, "t": tv,
                            "pred_rms": float(pred.float().square().mean().sqrt()),
                            "pred_mean_abs": float(pred.float().abs().mean()),
                            "z_perm_relative_rms": float(
                                (pred_perm - pred).float().square().mean().sqrt()
                                / pred.float().square().mean().sqrt().clamp_min(1e-8))})
    out = {"schema": "c165_condition_sensitivity_v1", "split": a.split,
           "records": records,
           "note": "zero noise and clean y state isolate velocity response; token permutation is not semantic control"}
    Path(a.output).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(records, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
