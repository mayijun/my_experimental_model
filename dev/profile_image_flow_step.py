#!/usr/bin/env python3
"""C161 real-checkpoint image-flow preflight.

Loads a checkpoint with the opt-in flow branch, runs one B=1 forward/backward,
an optional four-microbatch accumulation, and fixed-noise Euler sampling.
No optimizer state, EMA, M-bar or checkpoint file is written.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import load_blob, restore_tok  # noqa: E402
from model.image_flow import sample_image_flow  # noqa: E402
from model.jepa import MultimodalJEPA  # noqa: E402
from training.losses import maybe_autocast  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--accum", type=int, default=1, choices=[1, 4])
    ap.add_argument("--optimizer-step", action="store_true",
                    help="apply one AdamW step and run one post-step microbatch")
    ap.add_argument("--flow-weight", type=float, default=0.1)
    ap.add_argument("--sample-steps", type=int, default=2)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for the 0.3B preflight")
    device = torch.device("cuda")
    blob = load_blob(a.ckpt)
    cfg = blob["cfg"]
    # load_blob returns the raw config in this workflow; normalize through the
    # same checkpoint migration used by inference.
    from model.config import config_from_checkpoint
    cfg = config_from_checkpoint(cfg)
    cfg.image_flow_weight = a.flow_weight
    cfg.image_flow_sample_steps = a.sample_steps
    tok = restore_tok(blob)
    model = MultimodalJEPA(cfg, blob["vocab_size"]).to(device)
    model.load_state_dict_for_restore(blob["model"], strict=True)
    model.restore_missing_targets_from_online(blob["model"])
    model.to(dtype=torch.bfloat16).train()
    man = json.loads(Path(a.manifest).read_text())
    gen = mixture_iterator(man["eval"], tok, tok.pad_id, cfg.text_len,
                          cfg.image_size, seed=123, shuffle_buffer=0,
                          include_source=True, augment=False)
    for _ in range(a.skip):
        next(gen)
    torch.cuda.reset_peak_memory_stats(device)
    losses = []
    start = time.time()
    for micro in range(a.accum):
        img, ids, _source = next(gen)
        img = img.unsqueeze(0).to(device, dtype=torch.bfloat16)
        ids = torch.as_tensor(ids).unsqueeze(0).to(device)
        with maybe_autocast(device):
            total, parts, _ = model(
                img, ids, pad_id=tok.pad_id, mask_id=tok.mask_id,
                step=1, total_steps=100, diagnostics=False)
        (total / a.accum).backward()
        losses.append({"total": float(total.detach()),
                       "image_flow": float(parts["image_flow"].detach())})
    optimizer_info = None
    if a.optimizer_step:
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=1e-4)
        before = model.image_flow.patch_in.weight.detach().clone()
        head_before = model.image_flow.velocity_head.weight.detach().clone()
        head_grad_norm = float(model.image_flow.velocity_head.weight.grad.float().norm())
        preclip_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        patch_delta = (model.image_flow.patch_in.weight.detach() - before).abs().max()
        head_delta = (model.image_flow.velocity_head.weight.detach() - head_before).abs().max()
        opt.zero_grad(set_to_none=True)
        img2, ids2, _ = next(gen)
        img2 = img2.unsqueeze(0).to(device, dtype=torch.bfloat16)
        ids2 = torch.as_tensor(ids2).unsqueeze(0).to(device)
        with maybe_autocast(device):
            total2, parts2, _ = model(
                img2, ids2, pad_id=tok.pad_id, mask_id=tok.mask_id,
                step=2, total_steps=100, diagnostics=False)
        total2.backward()
        pg = model.image_flow.patch_in.weight.grad
        optimizer_info = {
            "preclip_grad_norm": float(preclip_norm),
            "head_grad_norm_before_step": head_grad_norm,
            "patch_in_max_delta_after_step": float(patch_delta),
            "velocity_head_max_delta_after_step": float(head_delta),
            "patch_in_changed_after_step": not torch.equal(
                before, model.image_flow.patch_in.weight.detach()),
            "post_step_image_flow": float(parts2["image_flow"].detach()),
            "post_step_patch_in_grad_norm": (
                float(pg.float().norm()) if pg is not None else None),
            "post_step_finite": bool(torch.isfinite(total2)),
        }
        print("OPTIMIZER_INFO", json.dumps(optimizer_info), flush=True)
        # First-step patch_in gradient is exactly zero by zero head init; the
        # meaningful check is that the updated head opens this path afterwards.
        if pg is None or float(pg.float().norm()) <= 0.0:
            raise RuntimeError("patch_in still has zero gradient after head update")
    elapsed = time.time() - start
    grad = model.image_flow.velocity_head.weight.grad
    finite_grad = grad is not None and bool(torch.isfinite(grad).all())
    if not finite_grad or float(grad.float().norm()) <= 0.0:
        raise RuntimeError("missing/non-finite/zero velocity-head gradient")
    patch_grad = model.image_flow.patch_in.weight.grad
    model.eval()
    with torch.no_grad(), maybe_autocast(device):
        z, valid = model.image_online(img)
        g = torch.Generator(device=device).manual_seed(161)
        sample = sample_image_flow(model, z, valid, steps=a.sample_steps, generator=g)
    if sample.ndim != 4 or not bool(torch.isfinite(sample).all()):
        raise RuntimeError("invalid sampled image")
    out = {"schema": "c161_image_flow_preflight_v1", "ckpt": a.ckpt,
           "accum": a.accum, "losses": losses,
           "elapsed_seconds": elapsed,
           "peak_cuda_memory_gb": torch.cuda.max_memory_allocated(device) / 1e9,
           "velocity_head_grad_norm": float(grad.float().norm()),
           "patch_in_grad_norm_before_first_optimizer_step": (
               float(patch_grad.float().norm()) if patch_grad is not None else None),
           "optimizer_info": optimizer_info,
           "sample_shape": list(sample.shape),
           "sample_min": float(sample.min()), "sample_max": float(sample.max()),
           "sample_steps": a.sample_steps,
           "boundary": "one real checkpoint short preflight; no optimizer, EMA, M-bar or ckpt write"}
    Path(a.output).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
