#!/usr/bin/env python
"""Recon/cross gradient norms along image-query and text-query paths.

Read-only: one B=1 forward graph per sample, no optimizer/EMA step and no
persistent M-bar writes.  Raw gradients are not Adam updates or accumulated
g=4 gradients.  Group L2 depends on parameter count; per-parameter RMS is the
same sum of squares divided by group numel and is reported separately.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob  # noqa: E402
try:
    from dev.probe_core_gradient_drift import _ReadOnlyMemory  # noqa: E402
except ModuleNotFoundError as exc:
    if exc.name != "dev.probe_core_gradient_drift":
        raise
    # Remote experiment snapshots often keep both probes beside each other
    # instead of installing the newer C219 module into repo/dev/.
    import importlib.util
    _sibling = Path(__file__).with_name("probe_core_gradient_drift.py")
    _spec = importlib.util.spec_from_file_location("c219_probe_core_drift", _sibling)
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)
    _ReadOnlyMemory = _module._ReadOnlyMemory


GROUPS = (
    "shared_core",
    "image_decoder_head", "image_decoder_backbone",
    "text_decoder_head", "text_decoder_backbone",
    "image_reader_q_adapter", "image_reader_qkv", "image_reader_out",
    "image_reader_mlp", "image_reader_other",
    "text_reader", "image_head", "image_frontend", "image_encoder_other",
    "text_head", "text_frontend", "text_encoder_other", "other",
)


def group_name(name: str) -> str:
    # Shared/duplicate core references are assigned to one group first.
    if name.startswith("shared_online.") or ".core." in name:
        return "shared_core"
    if name.startswith("image_decoder.head."):
        return "image_decoder_head"
    if name.startswith("image_decoder."):
        return "image_decoder_backbone"
    if name.startswith("text_decoder.head."):
        return "text_decoder_head"
    if name.startswith("text_decoder."):
        return "text_decoder_backbone"
    if name.startswith("img_from_txt.q_adapter."):
        return "image_reader_q_adapter"
    if name.startswith("img_from_txt.qkv."):
        return "image_reader_qkv"
    if name.startswith("img_from_txt.out."):
        return "image_reader_out"
    if name.startswith("img_from_txt.mlp."):
        return "image_reader_mlp"
    if name.startswith("img_from_txt."):
        return "image_reader_other"
    if name.startswith("txt_from_img."):
        return "text_reader"
    if name.startswith("image_online.head."):
        return "image_head"
    if name.startswith("text_online.head."):
        return "text_head"
    if name.startswith(("image_online.frontend.", "image_online.patch_embed.")):
        return "image_frontend"
    if name.startswith(("text_online.frontend.", "text_online.patch_embed.",
                        "text_online.embedding.")):
        return "text_frontend"
    if name.startswith("image_online."):
        return "image_encoder_other"
    if name.startswith("text_online."):
        return "text_encoder_other"
    return "other"


def summarize_gradients(named_params, grads) -> dict:
    """Return L2/RMS/numel by path group without retaining gradient vectors."""
    sq = defaultdict(float)
    numel = defaultdict(int)
    present = defaultdict(int)
    seen = set()
    for (name, param), grad in zip(named_params, grads):
        if id(param) in seen:
            continue
        seen.add(id(param))
        group = group_name(name)
        n = param.numel()
        numel[group] += n
        if grad is not None:
            value = grad.detach().float()
            sq[group] += float(value.square().sum())
            present[group] += n
    out = {}
    for group in GROUPS:
        if not numel[group]:
            continue
        norm = math.sqrt(sq[group])
        out[group] = {
            "l2": norm,
            "rms": math.sqrt(sq[group] / max(numel[group], 1)),
            "numel": numel[group],
            "grad_numel": present[group],
        }
    return out


def scaled_summary(summary: dict, factor: float) -> dict:
    """Exact positive scalar scaling of every nonzero gradient norm/RMS."""
    return {
        name: {**values, "l2": values["l2"] * factor,
               "rms": values["rms"] * factor}
        for name, values in summary.items()
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("manifest")
    p.add_argument("--output", required=True)
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--step", type=int, default=400)
    p.add_argument("--total-steps", type=int, default=400)
    p.add_argument("--allow-gpu-memory-mib", type=int, default=2048)
    args = p.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("0.3B path probe requires CUDA")
    _free, total = torch.cuda.mem_get_info()
    used = (total - _free) / 2**20
    if used > args.allow_gpu_memory_mib:
        raise SystemExit(f"REFUSE_GPU_BUSY used_MiB={used:.0f}")

    torch.manual_seed(int(args.seed))
    device = torch.device("cuda")
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.train()
    for module in model.modules():
        if isinstance(module, (torch.nn.Dropout, torch.nn.LayerNorm)):
            module.eval()
    model.float()
    named = []
    seen = set()
    for name, param in model.named_parameters():
        if id(param) in seen or not param.requires_grad:
            continue
        seen.add(id(param))
        named.append((name, param))
    params = [p for _n, p in named]

    manifest = json.loads(Path(args.manifest).read_text())
    iterator = mixture_iterator(
        manifest["train"], tok, tok.pad_id, cfg.text_len, cfg.image_size,
        seed=args.seed, shuffle_buffer=2000, include_source=True)
    for _ in range(args.skip):
        next(iterator)

    from training.losses import curriculum_gates, forward_losses, maybe_autocast
    gates = curriculum_gates(args.step, args.total_steps, cfg)
    image_gate = gates["anchor"] if cfg.anchor_modality == "image" else gates["new"]
    text_gate = gates["new"] if cfg.anchor_modality == "image" else gates["anchor"]
    recon_w = float(cfg.recon_weight)
    cross_i_w = float(cfg.cross_weight)
    cross_t_w = float(cfg.cross_txt_weight if cfg.cross_txt_weight is not None
                      else cfg.cross_weight)
    memory = model.memory_bank
    model.memory_bank = _ReadOnlyMemory(memory)
    records = []
    try:
        for index in range(args.samples):
            image, ids, source = next(iterator)
            image = image.unsqueeze(0).to(device=device, dtype=torch.float32)
            ids = torch.as_tensor(ids).unsqueeze(0).to(device)
            model.zero_grad(set_to_none=True)
            with maybe_autocast(device):
                total, parts, stats, contrib, weighted = forward_losses(
                    model, image, ids, tok.pad_id, tok.mask_id,
                    step=args.step, total_steps=args.total_steps,
                    diagnostics=False, return_contrib=True, return_weighted=True)
            losses = {
                "recon_image": parts["recon_img"] * recon_w * image_gate,
                "recon_text": parts["recon_txt"] * recon_w * text_gate,
                "cross_image_query": parts["cross_img"] * cross_i_w * image_gate,
                "cross_text_query": parts["cross_txt"] * cross_t_w * text_gate,
            }
            grads = {}
            for name, loss in losses.items():
                values = torch.autograd.grad(
                    loss, params, retain_graph=True, allow_unused=True)
                grads[name] = summarize_gradients(named, values)
            record = {
                "index": index,
                "source": source,
                "n_text_valid": int((ids != tok.pad_id).sum()),
                "total_weighted_loss": float(total.detach()),
                "raw_parts": {k: float(parts[k].detach()) for k in
                              ("recon_img", "recon_txt", "cross_img", "cross_txt")},
                "weights_and_gates": {
                    "recon_weight": recon_w, "cross_image_weight": cross_i_w,
                    "cross_text_weight": cross_t_w,
                    "image_gate": float(image_gate), "text_gate": float(text_gate),
                },
                "gradient_groups": grads,
                "linear_counterfactual": {},
            }
            for image_name, text_name in (
                    ("recon_image", "recon_text"),
                    ("cross_image_query", "cross_text_query")):
                i = grads[image_name].get("shared_core", {}).get("l2")
                t = grads[text_name].get("shared_core", {}).get("l2")
                factor = t / i if i and i > 1e-15 and t is not None else None
                record["linear_counterfactual"][image_name] = {
                    "factor_to_equal_text_shared_core_l2": factor,
                    "image_shared_l2_at_768x": i * 768.0 if i is not None else None,
                    "text_shared_l2": t,
                    "note": "positive scalar linearity only; not a recommended weight, "
                            "Adam/update prediction or 768x training result",
                }
            records.append(record)
            print(json.dumps({
                "index": index,
                "raw": record["raw_parts"],
                "shared_l2": {k: v.get("shared_core", {}).get("l2")
                              for k, v in grads.items()},
                "decoder_head_l2": {
                    "recon_image": grads["recon_image"].get(
                        "image_decoder_head", {}).get("l2"),
                    "cross_image_query": grads["cross_image_query"].get(
                        "image_decoder_head", {}).get("l2"),
                    "recon_text": grads["recon_text"].get(
                        "text_decoder_head", {}).get("l2"),
                },
            }), flush=True)
            del total, parts, stats, contrib, weighted, losses, grads, values
    finally:
        model.memory_bank = memory
        model.zero_grad(set_to_none=True)

    output = {
        "schema": "image-gradient-path/v1",
        "ckpt": args.ckpt,
        "checkpoint_step": blob.get("step"),
        "image_recon_reduction": getattr(cfg, "image_recon_reduction", None),
        "seed": args.seed, "skip": args.skip,
        "samples_requested": args.samples, "samples_used": len(records),
        "step": args.step, "total_steps": args.total_steps,
        "scope": "raw weighted B=1 gradients; group L2 and RMS; no Adam, "
                 "g=4, optimizer/EMA, source identity or semantic inference",
        "records": records,
    }
    Path(args.output).write_text(json.dumps(output, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
