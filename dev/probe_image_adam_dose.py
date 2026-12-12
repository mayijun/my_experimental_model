#!/usr/bin/env python
"""Fixed-moment Adam sensitivity for image/text shared-core gradients.

This is NOT a historical update replay.  Saved 8-bit states are decoded with
bitsandbytes, then the current gradient is combined with fixed m/v under the
ordinary Adam formulas.  A one-tensor bnb step validates formula conventions.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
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
    import importlib.util
    _sibling = Path(__file__).with_name("probe_core_gradient_drift.py")
    _spec = importlib.util.spec_from_file_location("c219_probe_core_drift", _sibling)
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)
    _ReadOnlyMemory = _module._ReadOnlyMemory


def cast_float(value, dtype=torch.float32):
    if torch.is_tensor(value) and value.is_floating_point():
        return value.to(dtype)
    return value


def decode_state(state: dict) -> dict:
    """Decode one saved AdamW8bit state; small fp32/bf16 states stay dense."""
    from bitsandbytes.functional import dequantize_blockwise
    out = {"step": int(state["step"])}
    for index in (1, 2):
        q = state.get(f"state{index}")
        if q is None:
            raise ValueError(f"missing state{index}")
        if q.dtype == torch.uint8:
            qmap = state.get(f"qmap{index}")
            absmax = state.get(f"absmax{index}")
            if qmap is None or absmax is None:
                raise ValueError(f"8-bit state{index} lacks qmap/absmax")
            q = dequantize_blockwise(
                q, absmax=absmax.float(), code=qmap.float())
        else:
            q = q.float()
        out[f"m" if index == 1 else "v"] = q.float()
    return out


def adam_direction(g, m_old, v_old, step, beta1=0.9, beta2=0.999,
                   eps=1e-8, scale=1.0):
    m = beta1 * m_old + (1.0 - beta1) * (scale * g)
    vhat = v_old / (1.0 - beta2 ** step)
    mhat = m / (1.0 - beta1 ** step)
    return mhat / (vhat.sqrt() + eps), m


def vector_stats(direction, lr, wd, grad, param):
    d = direction.float()
    decay = wd * param.float()
    update = lr * (d + decay)
    return {
        "direction_l2": float(d.norm()),
        "direction_rms": float(d.square().mean().sqrt()),
        "update_l2_with_decay": float(update.norm()),
        "update_rms_with_decay": float(update.square().mean().sqrt()),
        "weight_decay_share_of_update_l2": float(
            lr * decay.norm() / update.norm().clamp_min(1e-30)),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("manifest")
    p.add_argument("--output", required=True)
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--step", type=int, default=400)
    p.add_argument("--total-steps", type=int, default=400)
    p.add_argument("--scales", default="1,8,22.6,768")
    p.add_argument("--allow-gpu-memory-mib", type=int, default=2048)
    args = p.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("requires CUDA")
    _free, total = torch.cuda.mem_get_info()
    if (total - _free) / 2**20 > args.allow_gpu_memory_mib:
        raise SystemExit("REFUSE_GPU_BUSY")
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.train()
    for module in model.modules():
        if isinstance(module, (torch.nn.Dropout, torch.nn.LayerNorm)):
            module.eval()
    model.float()

    from training.train import make_optimizer
    optimizer = make_optimizer(model, 2e-4, "adamw8bit")
    opt_blob = blob["optimizer"]
    opt_cast = {
        "state": {k: {n: cast_float(v) for n, v in s.items()}
                  for k, s in opt_blob["state"].items()},
        "param_groups": opt_blob["param_groups"],
    }
    optimizer.load_state_dict(opt_cast)
    # Map saved state indices to live parameters.  PyTorch preserves group
    # order and each group's params list in the checkpoint.
    for group_saved, group_live in zip(opt_blob["param_groups"], optimizer.param_groups):
        if group_saved.get("name") != group_live.get("name"):
            raise RuntimeError("optimizer group order/name mismatch")
        if len(group_saved["params"]) != len(group_live["params"]):
            raise RuntimeError("optimizer group parameter count mismatch")

    shared = []
    seen = set()
    for name, param in model.named_parameters():
        if id(param) in seen or not param.requires_grad:
            continue
        seen.add(id(param))
        if name.startswith("shared_online.") or ".core." in name:
            if not any(param is p for p in optimizer.state):
                continue
            state = decode_state(optimizer.state[param])
            group = next(g for g in optimizer.param_groups
                         if any(param is p for p in g["params"]))
            shared.append({"name": name, "param": param, "state": state,
                           "lr": float(group["lr"]), "wd": float(group["weight_decay"])})
    if not shared:
        raise SystemExit("no shared/core optimizer states")
    print(f"shared tensors with Adam state: {len(shared)}", flush=True)

    # Validate the manual bias-corrected formula against torch AdamW using the
    # SAME decoded historical m/v on one real shared tensor.  This validates
    # formula/lr/decay conventions, not recovery of the exact pre-quantization
    # bnb moments or a historical update.
    validation = {}
    check = shared[0]
    ref = torch.nn.Parameter(check["param"].detach().clone())
    opt_fp = torch.optim.AdamW([ref], lr=check["lr"],
                               betas=(0.9, 0.999), eps=1e-8,
                               weight_decay=check["wd"])
    opt_fp.state[ref] = {
        "step": torch.tensor(float(check["state"]["step"])),
        "exp_avg": check["state"]["m"].clone(),
        "exp_avg_sq": check["state"]["v"].clone(),
    }
    test_grad = torch.full_like(ref, 1e-4)
    ref.grad = test_grad.clone()
    before = ref.detach().clone()
    opt_fp.step()
    manual_m = 0.9 * check["state"]["m"] + 0.1 * test_grad
    step = check["state"]["step"]
    manual = check["lr"] * (
        (manual_m / (1 - 0.9 ** step))
        / (check["state"]["v"] / (1 - 0.999 ** step)).sqrt().add_(1e-8)
        + check["wd"] * before)
    diff = (ref.detach() - before + manual).abs()
    validation.update({
        "tensor": check["name"], "step": step,
        "max_abs_formula_minus_torch_update": float(diff.max()),
        "relative_l2": float(diff.norm() / manual.norm().clamp_min(1e-30)),
        "note": "decoded m/v + torch AdamW formula check; not exact bnb state reconstruction",
    })

    manifest = json.loads(Path(args.manifest).read_text())
    iterator = mixture_iterator(
        manifest["train"], tok, tok.pad_id, cfg.text_len, cfg.image_size,
        seed=args.seed, shuffle_buffer=2000, include_source=True)
    from training.losses import curriculum_gates, forward_losses, maybe_autocast
    gates = curriculum_gates(args.step, args.total_steps, cfg)
    image_gate = gates["anchor"] if cfg.anchor_modality == "image" else gates["new"]
    text_gate = gates["new"] if cfg.anchor_modality == "image" else gates["anchor"]
    memory = model.memory_bank
    model.memory_bank = _ReadOnlyMemory(memory)
    scales = [float(x) for x in args.scales.split(",")]
    records = []
    try:
        for index in range(args.samples):
            image, ids, _source = next(iterator)
            image = image.unsqueeze(0).to(device=device, dtype=torch.float32)
            ids = torch.as_tensor(ids).unsqueeze(0).to(device)
            model.zero_grad(set_to_none=True)
            with maybe_autocast(device):
                total, parts, stats, contrib, weighted = forward_losses(
                    model, image, ids, tok.pad_id, tok.mask_id,
                    step=args.step, total_steps=args.total_steps,
                    diagnostics=False, return_contrib=True, return_weighted=True)
            losses = {
                "recon_image": parts["recon_img"] * cfg.recon_weight * image_gate,
                "recon_text": parts["recon_txt"] * cfg.recon_weight * text_gate,
                "cross_image_query": parts["cross_img"] * cfg.cross_weight * image_gate,
                "cross_text_query": parts["cross_txt"] * (
                    cfg.cross_txt_weight if cfg.cross_txt_weight is not None
                    else cfg.cross_weight) * text_gate,
            }
            sample = {"index": index, "losses": {}}
            for loss_name, loss in losses.items():
                grads = torch.autograd.grad(
                    loss, [x["param"] for x in shared],
                    retain_graph=True, allow_unused=True)
                aggregate = {"raw_grad_l2": 0.0, "scales": {}}
                base_direction_sq = 0.0
                base_update_sq = 0.0
                base_numel = 0
                per_scale_sq = {s: 0.0 for s in scales}
                per_scale_update_sq = {s: 0.0 for s in scales}
                raw_sq = 0.0
                for row, grad in zip(shared, grads):
                    if grad is None:
                        continue
                    g = grad.float()
                    raw_sq += float(g.square().sum())
                    st = row["state"]
                    step = st["step"]
                    if step <= 0:
                        continue
                    # Fixed historical v; old m is retained and current g is
                    # inserted at beta1 weight.  No global clipping is applied.
                    for s in scales:
                        d, _m = adam_direction(
                            g, st["m"].to(device), st["v"].to(device), step,
                            scale=s)
                        du = row["lr"] * d
                        per_scale_sq[s] += float(d.square().sum())
                        per_scale_update_sq[s] += float(du.square().sum())
                        if s == 1.0:
                            base_direction_sq += float(d.square().sum())
                            base_update_sq += float(du.square().sum())
                            base_numel += d.numel()
                aggregate["raw_grad_l2"] = math.sqrt(raw_sq)
                for s in scales:
                    aggregate["scales"][str(s)] = {
                        "direction_l2": math.sqrt(per_scale_sq[s]),
                        "direction_rms": math.sqrt(
                            per_scale_sq[s] / max(base_numel, 1)),
                        "lr_scaled_update_l2_no_decay": math.sqrt(
                            per_scale_update_sq[s]),
                    }
                sample["losses"][loss_name] = aggregate
            records.append(sample)
            print(json.dumps({"index": index, "summary": {
                k: {"raw": v["raw_grad_l2"],
                    "adam1_rms": v["scales"]["1.0"]["direction_rms"]}
                for k, v in sample["losses"].items()}}), flush=True)
            del total, parts, stats, contrib, weighted, losses
    finally:
        model.memory_bank = memory
        model.zero_grad(set_to_none=True)

    output = {
        "schema": "image-adam-dose/v1",
        "ckpt": args.ckpt, "step": blob.get("step"),
        "scope": "shared/core only; fixed saved m/v, beta1 mix of current g, "
                 "bias correction, no clipping/full total/weight decay in scale comparison",
        "validation": validation,
        "tensors": len(shared),
        "records": records,
    }
    Path(args.output).write_text(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
