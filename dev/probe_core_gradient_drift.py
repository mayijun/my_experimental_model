#!/usr/bin/env python
"""D1: shared-core loss-group gradients and c66->p0h parameter drift.

Read-only diagnostics:
- one B=1 training-forward graph per sample;
- ``torch.autograd.grad`` for each actually nonzero weighted loss component;
- no optimizer step, no EMA update and no checkpoint write.

Memory-bank ``observe`` calls are executed with a temporary read-only memory
bank wrapper for the duration of the forward, so this probe does not consume or
update the persistent M-bar/FIFO state.  Pending sample rows are restored after
each forward.  Model parameters and gradients are never modified.

Raw loss gradients are NOT Adam updates.  p0h uses 8-bit Adam state tensors
(``state1/state2/qmap/absmax``), so this script reports optimizer availability
and deliberately does not pretend ordinary ``exp_avg_sq`` exists.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob  # noqa: E402
from model.encoder import masked_token_mean  # noqa: E402


# Only groups enabled by the p0h/C200 recipe are expected to be nonzero.  The
# mapping is intentionally explicit; unknown nonzero terms fail closed.
GROUP_BY_LOSS = {
    "jepa": "jepa",
    "recon": "recon",
    "cross": "cross",
    "cross_pred": "cross_pred",
    "frozen_bank": "frozen_bank",
    "native_pool": "native_pool",
    "native_pool_residual": "native_pool_residual",
    "token_center_anchor": "center_anchor",
    "token_frontend_center_anchor": "frontend_anchor_text",
    "token_frontend_center_anchor_img": "frontend_anchor_image",
    "gram_anchor": "gram_anchor",
    "token_anchor": "token_anchor",
    "psi_readout": "psi",
    "psi_stop": "psi",
    "psi_var": "psi",
    "psi_h_var": "psi",
    "psi_h_cov": "psi",
    "psi_consist": "psi",
    "psi_nontriv": "psi",
    "psi_gen": "psi",
    "flow": "flow",
    "flow_cond": "flow",
    "score_dsm": "score",
    "score_anchor": "score",
    "stat_pred_img": "stat_pred",
    "stat_pred_txt": "stat_pred",
}


class _ReadOnlyMemory:
    """Read persistent history while suppressing window/EMA commits.

    Unlike ``training=False`` in CumulativeMemoryBank, this keeps
    ``training=True,use_history=True`` so the loss sees the same historical
    moments as real training.  Only writes are intercepted.
    """

    def __init__(self, memory):
        self._memory = memory

    def __getattr__(self, name):
        return getattr(self._memory, name)

    def observe(self, *args, **kwargs):
        original_window = self._memory._commit_window
        original_ema = self._memory._accumulate_pending_ema

        def no_commit(*_args, **_kwargs):
            return None

        self._memory._commit_window = no_commit
        self._memory._accumulate_pending_ema = no_commit
        try:
            return self._memory.observe(*args, **kwargs)
        finally:
            self._memory._commit_window = original_window
            self._memory._accumulate_pending_ema = original_ema


def core_parameters(model):
    rows = []
    seen = set()
    for name, param in model.named_parameters():
        if id(param) in seen or not param.requires_grad:
            continue
        if not (name.startswith("shared_online.")
                or name.startswith("text_online.core.")
                or name.startswith("image_online.core.")):
            continue
        seen.add(id(param))
        if ".blocks." in name:
            block = int(name.split(".blocks.")[1].split(".")[0])
        elif ".layers." in name:
            block = int(name.split(".layers.")[1].split(".")[0])
        elif ".norm." in name or name.endswith(".norm.weight") or name.endswith(".norm.bias"):
            block = "final_norm"
        else:
            block = "other"
        modality = "shared" if name.startswith("shared_online.") else name.split(".")[0]
        rows.append({"name": name, "param": param, "block": block,
                     "modality": modality})
    return rows


def flatten_named(rows, grads):
    """Return global/block vectors and per-tensor norms for a loss gradient."""
    chunks = []
    block_chunks = defaultdict(list)
    tensor_norms = {}
    for row, grad in zip(rows, grads):
        if grad is None:
            value = torch.zeros_like(row["param"], dtype=torch.float32)
        else:
            value = grad.detach().float().cpu()
        flat = value.reshape(-1)
        chunks.append(flat)
        block_chunks[str(row["block"])].append(flat)
        tensor_norms[row["name"]] = float(value.norm())
    vectors = {"all": torch.cat(chunks) if chunks else torch.zeros(0)}
    for block, parts in block_chunks.items():
        vectors[block] = torch.cat(parts)
    return vectors, tensor_norms


def cosine(a, b, eps=1e-12):
    na, nb = float(a.norm()), float(b.norm())
    if na <= eps or nb <= eps:
        return None
    return float(a @ b / (na * nb))


def summarize_vectors(vectors):
    """Norm/cosine/cancellation summaries for one sample's flattened groups."""
    total = torch.stack(list(vectors.values())).sum(0) if vectors else torch.zeros(0)
    norm_total = float(total.norm())
    out = {"group_norm": {}, "group_energy_share": {}, "cosine": {},
           "cancellation_C_G": {}, "total_norm": norm_total}
    total_sq = norm_total ** 2
    for name, vec in vectors.items():
        out["group_norm"][name] = float(vec.norm())
        out["group_energy_share"][name] = (
            float(vec.square().sum() / max(total_sq, 1e-24)))
    names = sorted(vectors)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            out["cosine"][f"{a}|{b}"] = cosine(vectors[a], vectors[b])
    for name, vec in vectors.items():
        rest = total - vec
        out["cancellation_C_G"][name] = float(
            (total_sq - float(rest.square().sum())) / max(total_sq, 1e-24))
    return out


def parameter_drift(p0h_blob, init_blob, rows):
    """Relative L2 drift by block for matching trainable parameter names."""
    current = p0h_blob["model"]
    initial = init_blob["model"] if init_blob else {}
    groups = defaultdict(lambda: {"delta_sq": 0.0, "init_sq": 0.0,
                                  "current_sq": 0.0, "tensors": 0,
                                  "changed_tensors": 0})
    missing = []
    for row in rows:
        name = row["name"]
        if name not in initial or name not in current:
            missing.append(name)
            continue
        a = initial[name].float()
        b = current[name].float()
        if a.shape != b.shape:
            missing.append(name)
            continue
        delta = b - a
        key = str(row["block"])
        g = groups[key]
        g["delta_sq"] += float(delta.square().sum())
        g["init_sq"] += float(a.square().sum())
        g["current_sq"] += float(b.square().sum())
        g["tensors"] += 1
        g["changed_tensors"] += int(float(delta.norm()) > 0.0)
    out = {}
    for key, g in groups.items():
        init_norm = g["init_sq"] ** 0.5
        out[key] = {
            **g,
            "relative_l2_delta": (g["delta_sq"] ** 0.5) / init_norm if init_norm > 1e-12 else None,
            "current_over_init_norm": (g["current_sq"] ** 0.5) / init_norm if init_norm > 1e-12 else None,
            "relative_drift_defined": init_norm > 1e-12,
        }
    return {"by_block": out, "missing_or_shape_mismatch": missing,
            "init_ckpt_available": bool(init_blob)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("manifest")
    p.add_argument("--init-ckpt", default=None, help="c66 init for historical drift")
    p.add_argument("--output", required=True)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--step", type=int, default=400)
    p.add_argument("--total-steps", type=int, default=400)
    p.add_argument("--allow-gpu-memory-mib", type=int, default=2048)
    args = p.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("0.3B gradient probe requires CUDA")
    free_mem, total_mem = torch.cuda.mem_get_info()
    # mem_get_info returns free, total for the current device.
    if (total_mem - free_mem) / 2**20 > args.allow_gpu_memory_mib:
        raise SystemExit(
            f"REFUSE_GPU_BUSY used_MiB={(total_mem-free_mem)/2**20:.0f} "
            f">{args.allow_gpu_memory_mib}; no other training may share the card")
    device = torch.device("cuda")
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    # Training forward semantics (mask generation, gates) but no dropout/BN updates.
    model.train()
    for module in model.modules():
        if isinstance(module, (torch.nn.Dropout, torch.nn.LayerNorm)):
            module.eval()
    # Real training keeps parameters fp32 and wraps forward_losses in autocast.
    # Do not cast the whole model to bf16: auxiliary heads expect fp32 inputs.
    model.float()
    rows = core_parameters(model)
    params = [r["param"] for r in rows]
    if not params:
        raise SystemExit("no shared/core trainable parameters found")
    init_blob = load_blob(args.init_ckpt) if args.init_ckpt else None
    drift = parameter_drift(blob, init_blob, rows)

    manifest = json.loads(Path(args.manifest).read_text())
    iterator = mixture_iterator(
        manifest["train"], tok, tok.pad_id, cfg.text_len, cfg.image_size,
        seed=args.seed, shuffle_buffer=2000, include_source=True)
    for _ in range(args.skip):
        next(iterator)

    memory = model.memory_bank
    model.memory_bank = _ReadOnlyMemory(memory)
    records = []
    try:
        for index in range(args.samples):
            image, ids, _source = next(iterator)
            image = image.unsqueeze(0).to(device=device, dtype=torch.float32)
            ids = torch.as_tensor(ids).unsqueeze(0).to(device)
            model.zero_grad(set_to_none=True)
            before_pending = {}
            for name, value in vars(model).items():
                if not (name.endswith("_pending") or name.endswith("_rows")
                        or name in ("_ac_buf_tok_i", "_ac_buf_tok_t")):
                    continue
                if isinstance(value, list):
                    before_pending[name] = list(value)
                elif isinstance(value, dict):
                    before_pending[name] = dict(value)
                elif torch.is_tensor(value):
                    before_pending[name] = value.clone()
                else:
                    before_pending[name] = value
            from training.losses import forward_losses, maybe_autocast
            with maybe_autocast(device):
                total, parts, stats, contrib, weighted = forward_losses(
                    model, image, ids, tok.pad_id, tok.mask_id,
                    step=args.step, total_steps=args.total_steps,
                    diagnostics=False, return_contrib=True, return_weighted=True)
            nonzero = {k: v for k, v in weighted.items()
                       if torch.is_tensor(v) and bool(v.detach().abs().sum() > 0)}
            unknown = sorted(set(k for k in nonzero if k not in GROUP_BY_LOSS))
            if unknown:
                raise RuntimeError(f"unknown nonzero loss groups; fail-closed: {unknown}")
            group_losses = defaultdict(list)
            for key, value in nonzero.items():
                group_losses[GROUP_BY_LOSS[key]].append(value)
            # Split recon/cross by query modality using the same gates as the
            # training loss assembly.  parts[*_img/*_txt] retain their graphs;
            # jepa_img/jepa_txt are detached in forward_losses and stay combined.
            from training.losses import curriculum_gates
            gates = curriculum_gates(args.step, args.total_steps, cfg)
            image_gate = gates["anchor"] if cfg.anchor_modality == "image" else gates["new"]
            text_gate = gates["new"] if cfg.anchor_modality == "image" else gates["anchor"]
            if "recon" in group_losses:
                group_losses.pop("recon")
                group_losses["recon_image"].append(
                    parts["recon_img"] * cfg.recon_weight * image_gate)
                group_losses["recon_text"].append(
                    parts["recon_txt"] * cfg.recon_weight * text_gate)
            if "cross" in group_losses:
                group_losses.pop("cross")
                cross_txt_weight = (
                    cfg.cross_txt_weight if cfg.cross_txt_weight is not None
                    else cfg.cross_weight)
                group_losses["cross_image_query"].append(
                    parts["cross_img"] * cfg.cross_weight * image_gate)
                group_losses["cross_text_query"].append(
                    parts["cross_txt"] * cross_txt_weight * text_gate)
            vectors = {}
            block_vectors = defaultdict(dict)
            raw_norms = {}
            for group, tensors in sorted(group_losses.items()):
                loss = sum(tensors)
                grads = torch.autograd.grad(
                    loss, params, retain_graph=True, allow_unused=True)
                if all(g is None for g in grads):
                    raw_norms[group] = {"unused_on_core": True}
                    continue
                vecs, tensor_norms = flatten_named(rows, grads)
                vectors[group] = vecs["all"]
                for block, vec in vecs.items():
                    if block != "all":
                        block_vectors[block][group] = vec
                raw_norms[group] = tensor_norms
            sample = {
                "index": index,
                "n_text_valid": int((ids != tok.pad_id).sum()),
                "total_weighted_loss": float(total.detach()),
                "weighted_loss_values": {k: float(v.detach()) for k, v in nonzero.items()},
                "unused_on_core": sorted(
                    g for g, v in raw_norms.items()
                    if isinstance(v, dict) and v.get("unused_on_core")),
                "summary": summarize_vectors(vectors),
                "per_tensor_norm": raw_norms,
            }
            # Block-level aggregate cosine and norm; no full gradient vectors saved.
            block_rows = defaultdict(list)
            for row in rows:
                block_rows[str(row["block"])].append(row)
            block_summary = {}
            for block, brows in sorted(block_rows.items()):
                bsummary = summarize_vectors(block_vectors[block])
                block_summary[block] = {
                    "parameter_tensors": len(brows),
                    "parameter_numel": sum(r["param"].numel() for r in brows),
                    **bsummary,
                }
            sample["blocks"] = block_summary
            records.append(sample)
            print(json.dumps({
                "index": index,
                "loss": sample["total_weighted_loss"],
                "groups": sample["summary"]["group_norm"],
                "total_norm": sample["summary"]["total_norm"],
            }, ensure_ascii=False), flush=True)
            del total, parts, stats, contrib, weighted, nonzero, group_losses
            del vectors, block_vectors, raw_norms
            for name, value in before_pending.items():
                if hasattr(model, name):
                    setattr(model, name, value)
    finally:
        model.memory_bank = memory
        model.zero_grad(set_to_none=True)

    # Aggregate only scalar summaries across samples.
    groups = sorted({g for r in records for g in r["summary"]["group_norm"]})
    aggregate = {}
    for group in groups:
        norms = [r["summary"]["group_norm"].get(group) for r in records]
        norms = [x for x in norms if x is not None]
        aggregate[group] = {
            "n_nonzero_samples": len(norms),
            "grad_norm_mean": sum(norms) / max(len(norms), 1),
            "grad_norm_min": min(norms) if norms else None,
            "grad_norm_max": max(norms) if norms else None,
            "cancellation_C_G_mean": sum(
                r["summary"]["cancellation_C_G"].get(group, 0.0) for r in records
            ) / max(len(records), 1),
        }
    pair_names = sorted({key for r in records for key in r["summary"]["cosine"]})
    cosine_summary = {}
    for pair in pair_names:
        vals = [r["summary"]["cosine"].get(pair) for r in records]
        vals = [v for v in vals if v is not None]
        if vals:
            cosine_summary[pair] = {
                "n": len(vals), "mean": sum(vals) / len(vals),
                "min": min(vals), "max": max(vals),
                "negative_count": sum(v < 0 for v in vals),
            }
    payload = {
        "kind": "c217_core_gradient_drift",
        "ckpt": args.ckpt, "step": blob.get("step"),
        "optimizer": {
            "present": "optimizer" in blob and blob["optimizer"] is not None,
            "kind": "8bit Adam state1/state2/qmap/absmax; not decoded here",
            "adam_preprocess_applied": False,
        },
        "init_ckpt": args.init_ckpt,
        "manifest": args.manifest, "split": "train", "seed": args.seed,
        "skip": args.skip, "samples_requested": args.samples,
        "samples_used": len(records),
        "step_schedule": [args.step, args.total_steps],
        "curriculum_gate_replay": {
            "stage_event_verified": "p0h_s400 train/stage=3 at steps 398-400",
            "method": "curriculum_gates(step=400,total_steps=400,cfg); dynamic drift=None cannot delay past max_s1; PAC p=0.5",
            "anchor_gate": image_gate if cfg.anchor_modality == "image" else text_gate,
            "new_gate": text_gate if cfg.anchor_modality == "image" else image_gate,
            "pac_anchor_probability": 0.5,
            "note": "final-stage gates match p0h; this is not a replay of per-step drift history",
        },
        "core_parameter_tensors": len(rows),
        "core_parameter_numel": sum(r["param"].numel() for r in rows),
        "historical_parameter_drift_c66_to_p0h": drift,
        "aggregate": {"groups": aggregate, "cosine": cosine_summary},
        "records": records,
        "boundary": (
            "one current B=1 graph per sample; raw weighted gradients, not "
            "Adam updates or accumulated g=4 window; historical c66->p0h drift "
            "is cumulative and cannot be attributed to one current loss; "
            "read-only memory observe and restored pending tensors"),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(out), "samples": len(records),
                      "groups": aggregate, "cosine": cosine_summary},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
