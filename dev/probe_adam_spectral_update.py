#!/usr/bin/env python3
"""C161: Adam-preconditioned PR/CE update counterfactual at a restored state.

One fixed B=1 train sequence per measurement.  The checkpoint's bnb AdamW8bit
moments are dequantized with C106's blockwise routine into independent fp32
AdamW instances for text-head/shared-core parameters.  Three counterfactual
gradient vectors are compared: PR, CE and weighted PR+CE.

Update vectors are measured on independent parameter clones; neither text-head
nor shared-core deltas are applied to the model, so this is not a local CE
post-update experiment or a full C158 training-step reproduction.  No optimizer
state, checkpoint, EMA or M-bar is written.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob, text_content_mask  # noqa: E402
from dev.probe_loss_update_attribution import _param_groups  # noqa: E402
from dev.probe_optimizer_update import (  # noqa: E402
    cast_floating_tree,
    dequantize_state_moments,
)
from training.train import make_optimizer  # noqa: E402
from dev.probe_spectral_task_gradient_conflict import (  # noqa: E402
    cosine,
    flatten_grads,
    projection,
)
from training.losses import (  # noqa: E402
    grouped_spectral_shape_loss,
    maybe_autocast,
    text_reconstruction_loss,
    token_within_between,
)


def global_vector(params, values):
    pieces = []
    for p, value in zip(params, values):
        if value is None:
            value = torch.zeros_like(p)
        pieces.append(value.detach().float().reshape(-1).cpu())
    return torch.cat(pieces)


def clone_moments(state, device):
    return {
        "step": torch.tensor([100.0], device=device),
        "exp_avg": state["exp_avg"].detach().float().to(device).clone(),
        "exp_avg_sq": state["exp_avg_sq"].detach().float().to(device).clone(),
    }


def fresh_moments_like(state, device):
    return {
        "step": torch.tensor([0.0], device=device),
        "exp_avg": torch.zeros_like(state["exp_avg"], device=device),
        "exp_avg_sq": torch.zeros_like(state["exp_avg_sq"], device=device),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--data-seed", type=int, default=42)
    ap.add_argument("--r-goal", type=int, default=8)
    ap.add_argument("--pr-weight", type=float, default=0.0972472691512279)
    ap.add_argument("--ce-weight", type=float, default=0.1)
    ap.add_argument("--text-head-lr", type=float, default=6e-4)
    ap.add_argument("--shared-lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")

    device = torch.device("cuda")
    blob = load_blob(a.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.to(dtype=torch.bfloat16)
    model.eval()
    pad_id, mask_id = tok.pad_id, tok.mask_id
    manifest = json.loads(Path(a.manifest).read_text())
    gen = mixture_iterator(
        manifest["train"], tok, pad_id, cfg.text_len, cfg.image_size,
        seed=a.data_seed, shuffle_buffer=0, include_source=True, augment=False)

    named = list(model.named_parameters())
    groups = _param_groups(model)
    selected = {}
    for group_name in ("text_head", "shared_core"):
        seen, params = set(), []
        for _name, p in groups[group_name]:
            if id(p) not in seen and p.requires_grad:
                seen.add(id(p))
                params.append(p)
        selected[group_name] = params
    all_params = [p for name in ("text_head", "shared_core") for p in selected[name]]

    # Let bnb/PyTorch restore state according to the checkpoint's actual param
    # group indices.  Do NOT infer numeric state keys from named_parameters or
    # a deduplicated ordering: shared parameters and PAC groups make that wrong.
    optimizer8 = make_optimizer(model, 2e-4, "adamw8bit")
    optimizer8.load_state_dict(cast_floating_tree(blob["optimizer"]))
    moments = {}
    for p in all_params:
        state = optimizer8.state.get(p)
        if not state or "state1" not in state:
            raise RuntimeError(f"missing quantized optimizer state for parameter {tuple(p.shape)}")
        restored = dequantize_state_moments(state)
        for key, value in restored.items():
            if not bool(torch.isfinite(value).all()):
                raise RuntimeError(f"nonfinite dequantized {key} for {tuple(p.shape)}")
            if key == "exp_avg_sq" and float(value.min()) < 0.0:
                raise RuntimeError(f"negative exp_avg_sq for {tuple(p.shape)}")
        moments[id(p)] = restored

    records = []
    attempts = 0
    while len(records) < a.samples:
        attempts += 1
        img, ids, source_name = next(gen)[:3]
        ids = torch.as_tensor(ids).unsqueeze(0).to(device)
        valid = ids != pad_id
        content = text_content_mask(ids, tok, pad_id)
        positions = content.long().cumsum(1) - 1
        target = content & (positions % 2 == 1) & (content.sum() >= 4)
        if int(target.sum()) == 0:
            continue
        img = img.unsqueeze(0).to(device, dtype=torch.bfloat16)
        with maybe_autocast(device):
            zi, vi = model.image_online(img)
            z_clean, _ = model.text_online(ids, pad_id=pad_id)
            masked = ids.clone()
            masked[valid] = mask_id
            q, qv = model.text_online(masked, pad_id=pad_id)
        zi = zi.detach()
        decomp = token_within_between(z_clean, valid)
        n, g = int(decomp["n"]), int(decomp["g"])
        pr, info = grouped_spectral_shape_loss(
            decomp["Cw"], n=n, a=g, d=cfg.dim, nu=n-g,
            pr_weight=1.0, energy_weight=0.0, r_goal=a.r_goal,
            eps_t=1e-12, tau_w=0.12, std_eps=1e-6,
            use_energy_gate=False, q0=0.1, q1=0.5)
        with maybe_autocast(device):
            recon, _, _ = text_reconstruction_loss(
                model.text_decoder, z_clean, ids, pad_id,
                source_is_text=True, valid=valid)
            read = model.txt_from_img(q, zi, q_valid=qv, source_valid=vi)
            hidden = model.text_decoder(read, return_logits=False, valid=valid)
            logits = model.text_decoder.head(hidden).float()
        cross_ce = F.cross_entropy(logits[target], ids[target])
        losses = {"pr": pr, "recon": recon, "cross_ce": cross_ce}
        raw_grads = {}
        for name, loss in losses.items():
            gs = torch.autograd.grad(loss, all_params, retain_graph=True, allow_unused=True)
            raw_grads[name] = {id(p): g for p, g in zip(all_params, gs)}

        # Construct independent optimizers per arm/group so moments and updates
        # never leak between counterfactuals.  Weight decay is included in the
        # same lr/wd convention as C158, but history comes from step100 C66.
        updates = {}
        for history_mode in ("restored", "fresh"):
          for arm in ("pr", "ce", "pr_plus_ce"):
            updates[(history_mode, arm)] = {}
            for group_name, params in selected.items():
                lr = a.text_head_lr if group_name == "text_head" else a.shared_lr
                # Each arm gets independent fp32 parameter leaves; the source
                # model and all other arms remain at the step100 values.
                clones = [torch.nn.Parameter(p.detach().float().clone()) for p in params]
                opt = torch.optim.AdamW(clones, lr=lr, weight_decay=a.weight_decay)
                for source, clone in zip(params, clones):
                    make_state = (clone_moments if history_mode == "restored"
                                  else fresh_moments_like)
                    opt.state[clone] = make_state(moments[id(source)], device)
                opt.zero_grad(set_to_none=True)
                for source, clone in zip(params, clones):
                    gp = raw_grads["pr"][id(source)]
                    gc = raw_grads["recon"][id(source)]
                    if arm == "pr":
                        grad = a.pr_weight * gp if gp is not None else None
                    elif arm == "ce":
                        grad = a.ce_weight * gc if gc is not None else None
                    else:
                        grad = ((a.pr_weight * gp if gp is not None else 0.0)
                                + (a.ce_weight * gc if gc is not None else 0.0))
                    clone.grad = (grad.detach().float().clone() if grad is not None
                                  else torch.zeros_like(clone))
                before = [p.detach().clone() for p in clones]
                opt.step()
                delta = [(p.detach() - b).cpu() for p, b in zip(clones, before)]
                updates[(history_mode, arm)][group_name] = global_vector(clones, delta)
                opt.state.clear()
                del clones, opt

        sample = {"index": len(records), "source": str(source_name),
                  "loss": {k: float(v.detach()) for k, v in losses.items()},
                  "groups": {}}
        for group_name, params in selected.items():
            pr_g = global_vector(params, [raw_grads["pr"][id(p)] for p in params])
            ce_g = global_vector(params, [raw_grads["recon"][id(p)] for p in params])
            group_record = {
                "raw_pr_grad_norm": float(pr_g.norm()),
                "raw_ce_grad_norm": float(ce_g.norm()),
                "history_modes": {},
            }
            for history_mode in ("restored", "fresh"):
                pr_u, ce_u, joint_u = (updates[(history_mode, k)][group_name]
                                       for k in ("pr", "ce", "pr_plus_ce"))
                group_record["history_modes"][history_mode] = {
                    "update_pr_norm": float(pr_u.norm()),
                    "update_ce_norm": float(ce_u.norm()),
                    "update_joint_norm": float(joint_u.norm()),
                    "update_pr_cos_ce": cosine(pr_u, ce_u),
                    "update_joint_cos_pr": cosine(joint_u, pr_u),
                    "update_joint_cos_ce": cosine(joint_u, ce_u),
                    "pr_update_on_ce_update": projection(pr_u, ce_u),
                    "pr_update_cos_negative_pr_grad": cosine(pr_u, -pr_g),
                    "ce_update_cos_negative_ce_grad": cosine(ce_u, -ce_g),
                }
            sample["groups"][group_name] = group_record
        records.append(sample)
        print(json.dumps(sample), flush=True)

    out = {
        "schema": "c161_adam_spectral_update_v1",
        "ckpt": str(Path(a.ckpt).resolve()), "samples": len(records),
        "history": "dequantized C66 AdamW8bit state, step=100; independent fp32 AdamW per arm",
        "weights": {"pr": a.pr_weight, "ce": a.ce_weight},
        "scope": "single microbatch; text-head/shared-core update vectors only; no shared-core application or full C158 trajectory",
        "records": records,
        "boundary": "Dequantized history is a checkpoint-roundtrip approximation, not exact fp32 history. One-step update geometry does not prove multi-step CE causality or alignment.",
    }
    Path(a.output).write_text(json.dumps(out, indent=2) + "\n")
    print("WROTE", a.output)


if __name__ == "__main__":
    main()
