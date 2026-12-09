#!/usr/bin/env python3
"""C109: weighted loss-component gradients by stable parameter path.

Usage:
  python dev/probe_loss_path_attribution.py CKPT MANIFEST --step 101 \
      --total-steps 100 --skip 0 --output out.json

One B=1/g accumulation window is replayed with the real training loss.  Every
nonzero entry of ``weighted`` (weights + PAC/curriculum/DDP gate factors) is
differentiated for the two cross-modal readers and the shared core.  The probe
does not step the optimizer, change EMA/M-bar state on disk or save a ckpt.

Raw component vectors are accumulated with the same 1/g divisor as training.
At window end, their sum is compared with the actual pre-clip total gradient.
Cosines are unchanged by the positive global clipping coefficient; norms are
reported both before and after clipping.  This is gradient-path attribution,
not a historical per-loss Adam decomposition or a causal training experiment.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob, step_of  # noqa: E402
from dev.probe_optimizer_update import (  # noqa: E402
    cast_floating_tree,
    classify_parameter,
    dequantize_state_moments,
    make_optimizer,
)
from training.losses import maybe_autocast  # noqa: E402
from training.train import (  # noqa: E402
    _grad_norm_without_redundant_scaling,
    build_param_groups,
)

READER_PREFIXES = {
    "img_from_txt": "img_from_txt_reader",
    "txt_from_img": "txt_from_img_reader",
}


def cosine(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-12):
    x = x.detach().float().cpu()
    y = y.detach().float().cpu()
    nx, ny = float(x.norm()), float(y.norm())
    if nx <= eps or ny <= eps:
        return None
    value = float(torch.dot(x, y) / (nx * ny))
    return value


def coarse_parameter_path(name: str, category: str):
    """Stable coarse buckets for non-reader parameters in ``--all-paths`` mode."""
    if category == "text_decoder":
        if name.startswith("text_decoder.head."):
            return "text_decoder.output_head"
        if name.startswith("text_decoder.decoder."):
            return "text_decoder.backbone"
        return "text_decoder.position_and_other"
    if category == "image_decoder":
        if name.startswith("image_decoder.head."):
            return "image_decoder.output_head"
        if name.startswith("image_decoder.decoder."):
            return "image_decoder.backbone"
        return "image_decoder.position_and_other"
    if name.startswith("predictor."):
        return "predictor"
    if name.startswith("velocity."):
        return "flow_velocity"
    if category in ("image_head", "text_head", "image_input_frontend",
                    "text_input_frontend", "other_trainable"):
        return category
    return None


def path_slices(name: str, shape, dim: int, shared: bool):
    """Map one parameter to one or more stable path slices.

    ``qkv`` is one Parameter, so Q/K/V are exposed as row slices rather than
    pretending they are separately registered modules.  Bias uses the same
    row partition.  Returns ``(path_name, start, end)`` on the flattened tensor;
    for ordinary tensors start=0 and end=numel.
    """
    n = math.prod(shape)
    if shared:
        return [("shared_core", 0, n)]
    category = None
    for prefix, label in READER_PREFIXES.items():
        if name.startswith(prefix + "."):
            category = label
            break
    if category is None:
        return []
    if ".qkv." in name and shape and shape[0] == 3 * dim:
        # Weight: [3d, d], so each Q/K/V block has d*d values.  Bias: [3d],
        # so each block has d values.  Flattened row-major offsets differ.
        block = n // 3
        return [
            (f"{category}.qkv_q", 0, block),
            (f"{category}.qkv_k", block, 2 * block),
            (f"{category}.qkv_v", 2 * block, 3 * block),
        ]
    if ".q_adapter." in name:
        leaf = "q_adapter"
    elif ".out." in name:
        leaf = "attention_out"
    elif ".norm1." in name:
        leaf = "attention_norm"
    elif ".norm2." in name or ".mlp." in name:
        leaf = "mlp"
    else:
        leaf = "other"
    return [(f"{category}.{leaf}", 0, n)]


def vector_slice(flat: torch.Tensor, start: int, end: int):
    return flat[start:end]


def summarize_component(g: torch.Tensor, total: torch.Tensor, m: torch.Tensor,
                         clip_coef: float):
    """Sufficient geometry for one component on one parameter path.

    ``rest = total - g`` norms and cosines are computed from dot products, so
    no extra full-size rest vector needs to be retained.
    """
    g = g.detach().float().cpu()
    total = total.detach().float().cpu()
    m = m.detach().float().cpu()
    has_m = m.numel() > 0
    gsq = float(torch.dot(g, g))
    tsq = float(torch.dot(total, total))
    msq = float(torch.dot(m, m)) if has_m else 0.0
    dtg = float(torch.dot(total, g))
    dmg = float(torch.dot(m, g)) if has_m else 0.0
    dtm = float(torch.dot(total, m)) if has_m else 0.0
    gn, tn, mn = math.sqrt(max(0.0, gsq)), math.sqrt(max(0.0, tsq)), math.sqrt(max(0.0, msq))
    rest_sq = max(0.0, tsq + gsq - 2.0 * dtg)
    rest_norm = math.sqrt(rest_sq)
    dot_g_rest = dtg - gsq
    dot_m_rest = dtm - dmg
    return {
        "grad_norm_raw": gn,
        "grad_norm_clipped": gn * clip_coef,
        "cos_to_total_preclip": dtg / (gn * tn) if gn > 1e-12 and tn > 1e-12 else None,
        "cos_m_to_component": dmg / (mn * gn) if mn > 1e-12 and gn > 1e-12 else None,
        "dot_m_to_component_raw": dmg,
        "rest_norm_raw": rest_norm,
        "cos_component_to_rest": (
            dot_g_rest / (gn * rest_norm) if gn > 1e-12 and rest_norm > 1e-12 else None),
        "cos_m_to_total_minus_component": (
            dot_m_rest / (mn * rest_norm) if mn > 1e-12 and rest_norm > 1e-12 else None),
    }


def component_path_vector(key, path, occurrences, accum):
    """Concatenate one component over ordered parameter slices for a path.

    ``occurrences`` is a list of ``(param_index, total_piece)`` in the same
    stable order used to build total and m.  Missing entries mean that this
    component did not reach that parameter tensor, so a zero piece is valid.
    """
    pieces = []
    for param_index, total_piece in occurrences:
        g = accum.get((key, param_index, path))
        pieces.append(g if g is not None else torch.zeros_like(total_piece))
    return torch.cat(pieces)


def _validate_optimizer_groups(blob, raw, lr):
    saved = blob.get("optimizer", {}).get("param_groups")
    if not saved:
        raise ValueError("checkpoint lacks optimizer.param_groups")
    expected = build_param_groups(raw, lr) if raw.cfg.pac_enabled else [
        {"params": list(raw.parameters())}]
    if len(saved) != len(expected):
        raise ValueError("optimizer group count mismatch")
    for index, (old, new) in enumerate(zip(saved, expected)):
        if new.get("name") is not None and old.get("name") != new.get("name"):
            raise ValueError(f"optimizer group {index} name mismatch")
        if len(old["params"]) != len(new["params"]):
            raise ValueError(f"optimizer group {index} parameter count mismatch")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--split", choices=("eval", "train"), default="eval")
    ap.add_argument("--microbatches", type=int, default=4)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--mask-seed", type=int, default=42)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--total-steps", type=int, required=True)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--output", required=True)
    ap.add_argument("--all-paths", action="store_true",
                    help="also collect decoders, heads, input frontends and other trainable paths")
    ap.add_argument("--include-image-decoder", action="store_true",
                    help="also collect the image decoder bucket (text decoder is omitted)")
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA；本探针在真实 bf16 autocast 路径上收集梯度")
    if a.microbatches < 1:
        raise SystemExit("--microbatches 必须 >=1")

    device = torch.device("cuda")
    blob = load_blob(a.ckpt)
    cfg, tok, raw = build_model(blob, device, eval_mode=False)
    if not blob.get("memory_bank"):
        raise SystemExit("需要 checkpoint 中完整 memory_bank；拒绝以空 M̄ 替代")
    raw.memory_bank.load_state_dict(blob["memory_bank"])
    raw.memory_bank.to(device)
    raw.train()

    saved_groups = blob["optimizer"]["param_groups"]
    lr = float(saved_groups[0].get("base_lr", saved_groups[0]["lr"]))
    _validate_optimizer_groups(blob, raw, lr)
    optimizer = make_optimizer(raw, lr, "adamw8bit")
    optimizer.load_state_dict(cast_floating_tree(blob["optimizer"]))

    shared_ids = {id(p) for p in raw.shared_online.parameters()} \
        if getattr(raw, "shared_online", None) is not None else set()
    names = {}
    for name, p in raw.named_parameters():
        names.setdefault(id(p), name)

    # Focus params: both readers and shared core.  Optional image decoder is an
    # additional coarse bucket; text decoder is intentionally not included by
    # default because its 80M+ parameters would dominate CPU accumulation.
    focus = []
    for p in raw.parameters():
        if not p.requires_grad:
            continue
        name = names.get(id(p), "?")
        category = classify_parameter(name, shared_ids, id(p))
        if category.endswith("_reader") or category == "shared_core":
            focus.append(p)
        elif a.all_paths and coarse_parameter_path(name, category) is not None:
            focus.append(p)
        elif a.include_image_decoder and category == "image_decoder":
            focus.append(p)

    path_defs = []
    param_paths = {}
    for p in focus:
        name = names.get(id(p), "?")
        shared = classify_parameter(name, shared_ids, id(p)) == "shared_core"
        slices = path_slices(name, tuple(p.shape), int(cfg.dim), shared)
        if not slices and (a.all_paths or a.include_image_decoder):
            category = classify_parameter(name, shared_ids, id(p))
            coarse = coarse_parameter_path(name, category)
            if coarse is not None:
                slices = [(coarse, 0, p.numel())]
        param_paths[p] = slices
        for path, start, end in slices:
            if path not in path_defs:
                path_defs.append(path)

    # Historical m is read before any optimizer step (none is taken).
    m_by_path = {path: [] for path in path_defs}
    m_occurrences = {path: [] for path in path_defs}
    states_loaded = 0
    params_without_state = []
    for p in focus:
        state = optimizer.state.get(p)
        if not state:
            # Some trainable special tokens never appeared in a completed update.
            # Their current gradients remain valid, but there is no historical m.
            params_without_state.append(names.get(id(p), "?"))
            continue
        moments = dequantize_state_moments(state)
        mflat = moments["exp_avg"].reshape(-1).float()
        states_loaded += 1
        for path, start, end in param_paths[p]:
            m_by_path[path].append(vector_slice(mflat, start, end).clone())
            m_occurrences[path].append((p, start, end))
    m = {path: torch.cat(pieces) for path, pieces in m_by_path.items() if pieces}

    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    stream = mixture_iterator(
        manifest[a.split], tok, tok.pad_id, cfg.text_len, cfg.image_size,
        seed=a.seed, shuffle_buffer=0, include_source=True, augment=False)
    for _ in range(a.skip):
        next(stream)
    raw._reset_ac_buffer()

    # key -> path -> accumulated raw 1/g gradient on CPU.
    accum = {}
    loss_records = []
    micro_base = blob.get("global_micro_step")
    micro_index_known = micro_base is not None
    if micro_base is None:
        if cfg.cross_pred_query_mode == "alternate":
            raise SystemExit("old ckpt lacks global_micro_step for alternate query schedule")
        micro_base = 0

    for micro_index in range(a.microbatches):
        img, ids, source = next(stream)
        img = img.unsqueeze(0).to(device, dtype=torch.bfloat16)
        ids = torch.as_tensor(ids).unsqueeze(0).to(device)
        torch.manual_seed(a.mask_seed + micro_index)
        torch.cuda.manual_seed_all(a.mask_seed + micro_index)
        with maybe_autocast(device):
            total, _parts, _stats, contrib, weighted = raw(
                img, ids, pad_id=tok.pad_id, mask_id=tok.mask_id,
                step=a.step, total_steps=a.total_steps, diagnostics=False,
                return_contrib=True, return_weighted=True,
                global_micro_step=int(micro_base) + micro_index)

        weighted_sum = sum(weighted.values())
        scalar_gap = float((weighted_sum - total).detach().abs())
        if not math.isfinite(scalar_gap):
            raise RuntimeError("non-finite weighted sum reconciliation")
        loss_records.append({
            "micro": micro_index,
            "source": str(source) if source is not None else None,
            "total": float(total.detach()),
            "weighted_sum": float(weighted_sum.detach()),
            "weighted_sum_abs_gap": scalar_gap,
            "weighted_values": {k: float(v.detach()) for k, v in weighted.items()
                                if bool(torch.isfinite(v.detach())) and float(v.detach()) != 0.0},
        })

        for key, value in weighted.items():
            raw_value = float(value.detach())
            if not raw_value or not value.requires_grad:
                continue
            gs = torch.autograd.grad(
                value / a.microbatches, focus, retain_graph=True, allow_unused=True)
            for param_index, (p, g) in enumerate(zip(focus, gs)):
                if g is None:
                    continue
                gflat = g.detach().float().reshape(-1).cpu()
                if float(gflat.norm()) == 0.0:
                    continue
                for path, start, end in param_paths[p]:
                    piece = vector_slice(gflat, start, end)
                    identity = (key, param_index, path)
                    target = accum.setdefault(identity, torch.zeros_like(piece))
                    target.add_(piece)
        (total / a.microbatches).backward()

    preclip_focus = {p: p.grad.detach().float().reshape(-1).cpu().clone()
                     for p in focus if p.grad is not None}
    preclip_norm = float(torch.nn.utils.get_total_norm(
        [p.grad for p in raw.parameters() if p.requires_grad and p.grad is not None],
        norm_type=2.0).detach())
    _grad_norm_without_redundant_scaling(
        [p for p in raw.parameters() if p.requires_grad], a.max_grad_norm)
    postclip_norm = float(torch.nn.utils.get_total_norm(
        [p.grad for p in raw.parameters() if p.requires_grad and p.grad is not None],
        norm_type=2.0).detach())
    clip_coef = (min(1.0, a.max_grad_norm / (preclip_norm + 1e-6))
                 if a.max_grad_norm > 0 else 1.0)

    paths = {}
    for path in path_defs:
        # Reconstruct total/m/components in the same parameter-index order.
        occurrences = []
        m_occurrences_for_path = []
        for param_index, p in enumerate(focus):
            if p not in preclip_focus:
                continue
            for candidate, start, end in param_paths[p]:
                if candidate == path:
                    piece = vector_slice(preclip_focus[p], start, end)
                    occurrences.append((param_index, piece))
                    if optimizer.state.get(p):
                        m_occurrences_for_path.append((param_index, piece))
        if not occurrences:
            continue
        total = torch.cat([piece for _, piece in occurrences])
        has_m = bool(m_occurrences_for_path)
        if has_m:
            # Keep only state-bearing pieces for both total and component vectors
            # when computing historical-m geometry; do not mix mismatched lengths.
            m_total = torch.cat([piece for _, piece in m_occurrences_for_path])
            m_occ = m_occurrences_for_path
        else:
            m_total = torch.empty(0)
            m_occ = []
        residual = total.clone()
        components = {}
        keys = sorted({key for key, _pi, candidate in accum if candidate == path})
        for key in keys:
            g = component_path_vector(key, path, occurrences, accum)
            if has_m:
                gm = component_path_vector(key, path, m_occ, accum)
                components[key] = summarize_component(gm, m_total, m[path], clip_coef)
            else:
                zero_m = torch.empty(0)
                components[key] = summarize_component(
                    g, total, torch.empty(0), clip_coef)
            components[key]["grad_norm_raw_full_path"] = float(g.norm())
            residual.sub_(g)
        tn = float(total.norm())
        rn = float(residual.norm())
        paths[path] = {
            "numel": total.numel(),
            "total_grad_norm_raw": tn,
            "total_grad_norm_clipped": tn * clip_coef,
            "m_norm": float(m[path].norm()) if has_m else None,
            "m_numel": int(m[path].numel()) if has_m else 0,
            "cos_m_to_total": cosine(m[path], m_total) if has_m else None,
            "total_grad_norm_raw_with_m_state": float(m_total.norm()) if has_m else None,
            "residual_after_listed_components_norm": rn,
            "residual_relative_to_total": rn / tn if tn > 1e-12 else None,
            "residual_cos_to_total": cosine(residual, total),
            "components": components,
        }

    result = {
        "schema": "c109_loss_path_attribution_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "ckpt": str(a.ckpt),
        "checkpoint_step": step_of(blob),
        "checkpoint_global_micro_step": micro_base,
        "forward_schedule_step": a.step,
        "total_steps": a.total_steps,
        "split": a.split,
        "skip": a.skip,
        "seed": a.seed,
        "mask_seed": a.mask_seed,
        "microbatches": a.microbatches,
        "batch_size_per_microbatch": 1,
        "optimizer_states_read": states_loaded,
        "trainable_params_without_adam_state": params_without_state,
        "optimizer_step_taken": False,
        "preclip_total_grad_norm_all_trainable": preclip_norm,
        "postclip_total_grad_norm_all_trainable": postclip_norm,
        "clip_coef_formula": "min(1,max_grad_norm/(preclip_norm+1e-6))",
        "clip_coef": clip_coef,
        "loss_records": loss_records,
        "paths": paths,
        "scope": (
            "Weighted scalar contributions include configured weights and gate factors. "
            "Raw component gradients use the training 1/g divisor and are summed over "
            "microbatches. Cosines use pre-clip vectors; clipping only changes reported "
            "norms. No Adam step, per-loss historical m, causality or training benefit is "
            "inferred. Shared parameter aliases are classified once."),
    }
    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(output), "step": result["checkpoint_step"],
        "preclip_norm": preclip_norm, "clip_coef": clip_coef,
        "paths": list(paths), "loss_micro_count": len(loss_records),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
