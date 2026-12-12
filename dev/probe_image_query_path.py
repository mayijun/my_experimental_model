#!/usr/bin/env python
"""C220: image-query route and token-bottleneck gradient audit.

Read-only diagnostics for the image->text-source reconstruction path:

* verify whether the all-mask image query still depends on image pixels;
* split shared-core gradients of each cross loss into query/source VJP branches;
* report gradient norms for encoder frontends, heads, shared core, readers and
  decoders, so a small shared-core gradient is not mistaken for a frozen image
  encoder/decoder;
* optionally replace the all-mask image query by a clean image query in a
  counterfactual forward/backward, without optimizer/EMA/memory-bank writes.

The query/source split uses autograd linearity.  If ``q = E_i(x)`` and
``s = E_t(y)`` are the reader inputs, then for a scalar loss ``L``:

    dL/dtheta_shared = VJP(q branch) + VJP(s branch)

when those are the only two paths from L to the shared parameters.  The probe
checks this identity numerically instead of inferring it from module names.

Raw gradients are not Adam updates.  Eight B=1 samples are a localization
sample, not a population estimate.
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
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from dev.probe_core_gradient_drift import (  # noqa: E402
    _ReadOnlyMemory,
    core_parameters,
    flatten_named,
)


def parameter_group(name):
    """Map a named trainable parameter to its actual computation stage."""
    if name.startswith("shared_online."):
        return "shared_core"
    if name.startswith("image_online.core."):
        return "image_core"
    if name.startswith("text_online.core."):
        return "text_core"
    if name.startswith("image_online.patch_embed.") \
            or name.startswith("image_online.frontend."):
        return "image_frontend"
    if name in ("image_online.pos_embed", "image_online.mask_token"):
        return "image_input"
    if name.startswith("image_online.head"):
        return "image_head"
    if name.startswith("text_online.patch_embed.") \
            or name.startswith("text_online.frontend.") \
            or name.startswith("text_online.embedding") \
            or name.startswith("text_online.embed_proj") \
            or name == "text_online.pos_embed":
        return "text_frontend"
    if name.startswith("text_online.head"):
        return "text_head"
    if name.startswith("img_from_txt."):
        return "image_reader"
    if name.startswith("txt_from_img."):
        return "text_reader"
    if name.startswith("image_decoder."):
        return "image_decoder"
    if name.startswith("text_decoder."):
        return "text_decoder"
    return "other"


def trainable_rows(model):
    rows = []
    seen = set()
    for name, param in model.named_parameters():
        if id(param) in seen or not param.requires_grad:
            continue
        seen.add(id(param))
        rows.append({"name": name, "param": param, "group": parameter_group(name)})
    return rows


def gradient_norms(rows, grads):
    """Per-group squared norms and missing-gradient counts; no large CPU copy."""
    acc = defaultdict(lambda: {"sq": 0.0, "nonzero_tensors": 0,
                               "none_tensors": 0, "tensors": 0})
    tensor_norms = {}
    for row, grad in zip(rows, grads):
        group = row["group"]
        item = acc[group]
        item["tensors"] += 1
        if grad is None:
            item["none_tensors"] += 1
            tensor_norms[row["name"]] = None
            continue
        value = grad.detach().float()
        norm_sq = float(value.square().sum())
        item["sq"] += norm_sq
        item["nonzero_tensors"] += int(norm_sq > 0.0)
        # Input/head tensors are small and directly answer mask-token/head
        # questions; storing every decoder tensor is unnecessary here.
        if group in ("image_input", "image_head", "text_head"):
            tensor_norms[row["name"]] = norm_sq ** 0.5
    out = {}
    for name, item in acc.items():
        out[name] = {
            "grad_norm": item["sq"] ** 0.5,
            "nonzero_tensors": item["nonzero_tensors"],
            "none_tensors": item["none_tensors"],
            "tensors": item["tensors"],
        }
    return out, tensor_norms


def branch_vector(core_rows, params, outputs, grad_outputs):
    """VJP from one reader activation to shared/core parameters."""
    if grad_outputs is None:
        return None
    grads = torch.autograd.grad(
        outputs, params, grad_outputs=grad_outputs,
        retain_graph=True, allow_unused=True)
    if all(g is None for g in grads):
        return None
    vectors, _ = flatten_named(core_rows, grads)
    return vectors


def cosine(a, b, eps=1e-12):
    if a is None or b is None:
        return None
    na, nb = float(a.norm()), float(b.norm())
    if na <= eps or nb <= eps:
        return None
    return float(a @ b / (na * nb))


def shared_branch_summary(core_rows, params, total_grads, q_vec, s_vec):
    total_vecs, _ = flatten_named(core_rows, total_grads)
    total = total_vecs["all"]
    q = q_vec["all"] if q_vec is not None else torch.zeros_like(total)
    s = s_vec["all"] if s_vec is not None else torch.zeros_like(total)
    total_norm = float(total.norm())
    residual = total - q - s
    qn, sn = float(q.norm()), float(s.norm())
    denominator = max(qn * qn + sn * sn, 1e-24)
    return {
        "total_core_grad_norm": total_norm,
        "query_branch_norm": qn,
        "source_branch_norm": sn,
        "query_energy_fraction": qn * qn / denominator,
        "source_energy_fraction": sn * sn / denominator,
        "query_source_cosine": cosine(q, s),
        "q_plus_s_vs_total_relative_l2_error": (
            float(residual.norm()) / max(total_norm, 1e-12)),
        "vjp_identity_ok": bool(
            float(residual.norm()) <= 0.01 * max(total_norm, 1e-8)),
        "vjp_identity_tolerance": "relative_l2<=1e-2; fp32/autocast repeated "
                                  "backward, while CPU float64 unit test checks "
                                  "the exact linear identity",
        "absolute_residual_norm": float(residual.norm()),
        "note": "energy fractions are q/source branch energies, not loss shares; "
                "branches can cancel in the summed shared gradient",
    }


def _reader_capture(model):
    calls = defaultdict(list)
    clean = {}
    handles = []

    def make_reader_hook(name):
        def hook(_module, args, kwargs, output):
            # Forward hooks with kwargs receive positional q/source and any
            # keyword q_valid/source_valid.  Detach nothing: autograd.grad for
            # the captured inputs needs their original graph nodes.
            q = kwargs.get("q", args[0] if len(args) > 0 else None)
            source = kwargs.get("source", args[1] if len(args) > 1 else None)
            calls[name].append({
                "q": q, "source": source, "output": output,
                "q_valid": kwargs.get("q_valid"),
                "source_valid": kwargs.get("source_valid")})
        return hook

    def make_encoder_hook(modality):
        seen = {"count": 0}

        def hook(_module, _args, output):
            # The first online encoder call in forward_losses is the clean
            # token sequence reused by the main reconstruction reader.
            if seen["count"] == 0:
                clean[modality] = output[0] if isinstance(output, (tuple, list)) else output
            seen["count"] += 1
        return hook

    for name in ("img_from_txt", "txt_from_img"):
        module = getattr(model, name, None)
        if module is not None:
            handles.append(module.register_forward_hook(
                make_reader_hook(name), with_kwargs=True))
    for modality, name in (("image", "image_online"), ("text", "text_online")):
        module = getattr(model, name, None)
        if module is not None:
            handles.append(module.register_forward_hook(make_encoder_hook(modality)))
    return calls, clean, handles


def select_main_reader_call(calls, clean, loss_name):
    """Select reconstruction reader whose source is the clean encoder output.

    cross_prediction subsequently calls the same reader with separately masked
    context.  Tensor identity to the first clean encoder output distinguishes
    the primary recon/cross loss without relying on a fragile call index.
    """
    reader_name = "img_from_txt" if loss_name == "image_cross" else "txt_from_img"
    source_modality = "text" if loss_name == "image_cross" else "image"
    candidates = []
    for index, call in enumerate(calls[reader_name]):
        source = call["source"]
        if source is clean.get(source_modality):
            candidates.append((index, call))
    if len(candidates) != 1:
        return None, {"status": "main_reader_not_unique_by_clean_source",
                      "reader": reader_name,
                      "n_calls": len(calls[reader_name]),
                      "n_matches": len(candidates)}
    index, call = candidates[0]
    return {"index": index, **call}, {"status": "ok", "call_index": index,
                                       "n_reader_calls": len(calls[reader_name])}


def all_mask_query_invariance(model, images, *, autocast_context):
    """Eval-mode structural check: all-mask queries must not encode pixels."""
    module_states = {module: module.training for module in model.modules()}
    model.eval()
    rows = []
    queries = []
    try:
        n_patches = int(model.cfg.n_patches)
        for image in images:
            image = image.unsqueeze(0)
            mask = torch.ones(1, n_patches, dtype=torch.bool, device=image.device)
            with torch.no_grad(), autocast_context():
                q_mask, valid = model.image_online(image, mask=mask)
                q_clean, _ = model.image_online(image)
            qm = q_mask.float()
            qc = q_clean.float()
            queries.append(qm[0].cpu())
            rows.append({
                "all_mask_query_rms": float(qm.square().mean().sqrt()),
                "clean_query_rms": float(qc.square().mean().sqrt()),
                "clean_minus_allmask_relative_l2": float(
                    (qc - qm).norm() / qc.norm().clamp_min(1e-12)),
                "valid_tokens": int(valid.sum()),
            })
        pairwise = []
        for i in range(len(queries)):
            for j in range(i + 1, len(queries)):
                a, b = queries[i], queries[j]
                pairwise.append({
                    "pair": [i, j],
                    "max_absdiff": float((a - b).abs().max()),
                    "relative_l2": float(
                        (a - b).norm() / a.norm().clamp_min(1e-12)),
                })
    finally:
        for module, was_training in module_states.items():
            module.train(was_training)
    return {
        "mode": "eval/no_grad; SigLIP patch masking occurs before frozen visual attention",
        "samples": rows,
        "pairwise_all_mask_query": pairwise,
        "all_mask_queries_identical_within_1e-5": bool(
            all(x["max_absdiff"] <= 1e-5 for x in pairwise)),
        "boundary": "tests query dependence on pixels, not whether text source "
                    "or decoder can reconstruct the image through another route",
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("manifest")
    p.add_argument("--eval-pt", default=None,
                   help="fixed eval images for the all-mask invariance check")
    p.add_argument("--output", required=True)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--invariance-samples", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--step", type=int, default=400)
    p.add_argument("--total-steps", type=int, default=400)
    p.add_argument("--clean-query-counterfactual", type=int, default=1)
    p.add_argument("--allow-gpu-memory-mib", type=int, default=2048)
    args = p.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("query-path gradient probe requires CUDA")
    free_mem, total_mem = torch.cuda.mem_get_info()
    if (total_mem - free_mem) / 2**20 > args.allow_gpu_memory_mib:
        raise SystemExit("REFUSE_GPU_BUSY: another process is using the GPU")
    device = torch.device("cuda")
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.train()
    for module in model.modules():
        if isinstance(module, (torch.nn.Dropout, torch.nn.LayerNorm)):
            module.eval()
    model.float()

    from training.losses import curriculum_gates, maybe_autocast
    autocast_context = lambda: maybe_autocast(device)  # noqa: E731

    invariance = None
    if args.eval_pt:
        images, _ids, _captions, _meta = load_fixed_eval(args.eval_pt)
        n = min(int(args.invariance_samples), int(images.size(0)))
        eval_images = [images[i].float().div(255.0).to(device) for i in range(n)]
        invariance = all_mask_query_invariance(
            model, eval_images, autocast_context=autocast_context)
        del eval_images, images, _ids

    rows = trainable_rows(model)
    params = [r["param"] for r in rows]
    frozen_relevant = defaultdict(lambda: {"tensors": 0, "numel": 0})
    seen_all = set()
    for name, param in model.named_parameters():
        if id(param) in seen_all or param.requires_grad:
            continue
        seen_all.add(id(param))
        group = parameter_group(name)
        if group in ("image_frontend", "image_input", "text_frontend", "text_head"):
            frozen_relevant[group]["tensors"] += 1
            frozen_relevant[group]["numel"] += param.numel()
    core_rows = core_parameters(model)
    core_params = [r["param"] for r in core_rows]
    if not core_params:
        raise SystemExit("no shared/core trainable parameters found")
    shared = model.shared_online is not None
    if shared and model.image_online.core is not model.shared_online:
        raise RuntimeError("shared_online exists but image core is not the same module")
    if shared and model.text_online.core is not model.shared_online:
        raise RuntimeError("shared_online exists but text core is not the same module")

    manifest = json.loads(Path(args.manifest).read_text())
    iterator = mixture_iterator(
        manifest["train"], tok, tok.pad_id, cfg.text_len, cfg.image_size,
        seed=args.seed, shuffle_buffer=2000, include_source=True)
    for _ in range(args.skip):
        next(iterator)

    gates = curriculum_gates(args.step, args.total_steps, cfg)
    image_gate = gates["anchor"] if cfg.anchor_modality == "image" else gates["new"]
    text_gate = gates["new"] if cfg.anchor_modality == "image" else gates["anchor"]
    cross_txt_weight = (
        cfg.cross_txt_weight if cfg.cross_txt_weight is not None else cfg.cross_weight)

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

            calls, clean_z, handles = _reader_capture(model)
            from training.losses import forward_losses
            try:
                with maybe_autocast(device):
                    total, parts, stats, contrib, weighted = forward_losses(
                        model, image, ids, tok.pad_id, tok.mask_id,
                        step=args.step, total_steps=args.total_steps,
                        diagnostics=False, return_contrib=True, return_weighted=True)
            finally:
                for handle in handles:
                    handle.remove()

            losses = {
                "image_cross": parts["cross_img"] * cfg.cross_weight * image_gate,
                "text_cross": parts["cross_txt"] * cross_txt_weight * text_gate,
                "image_recon": parts["recon_img"] * cfg.recon_weight * image_gate,
                "text_recon": parts["recon_txt"] * cfg.recon_weight * text_gate,
            }
            sample = {
                "index": index,
                "total_weighted_loss": float(total.detach()),
                "loss_values": {k: float(v.detach()) for k, v in losses.items()},
                "reader_capture_counts": {k: len(v) for k, v in calls.items()},
                "groups": {},
                "tensor_norms": {},
                "query_source_split": {},
            }

            for loss_name, loss in losses.items():
                grads = torch.autograd.grad(
                    loss, params, retain_graph=True, allow_unused=True)
                norms, tensor_norms = gradient_norms(rows, grads)
                sample["groups"][loss_name] = norms
                sample["tensor_norms"][loss_name] = tensor_norms

                if loss_name in ("image_cross", "text_cross"):
                    captured, selection = select_main_reader_call(
                        calls, clean_z, loss_name)
                    if captured is None:
                        sample["query_source_split"][loss_name] = selection
                    else:
                        q = captured["q"]
                        source = captured["source"]
                        g_q, g_s = torch.autograd.grad(
                            loss, [q, source], retain_graph=True, allow_unused=True)
                        q_vecs = branch_vector(core_rows, core_params, q, g_q)
                        s_vecs = branch_vector(core_rows, core_params, source, g_s)
                        total_core_grads = torch.autograd.grad(
                            loss, core_params, retain_graph=True, allow_unused=True)
                        split = shared_branch_summary(
                            core_rows, core_params, total_core_grads, q_vecs, s_vecs)
                        split["q_shape"] = list(q.shape)
                        split["source_shape"] = list(source.shape)
                        split["q_grad_is_none"] = g_q is None
                        split["source_grad_is_none"] = g_s is None
                        split["reader_selection"] = selection
                        sample["query_source_split"][loss_name] = split
                        del g_q, g_s, q_vecs, s_vecs, total_core_grads
                del grads

            if args.clean_query_counterfactual:
                # Reuse the actual clean text source and valid masks; only the
                # all-mask image query is replaced by a clean image encoding.
                captured, selection = select_main_reader_call(
                    calls, clean_z, "image_cross")
                if captured is None:
                    sample["clean_query_counterfactual"] = {
                        "status": "skipped", "selection": selection}
                else:
                    source = captured["source"]
                    source_valid = captured["source_valid"]
                    q_valid = captured["q_valid"]
                    q_clean, valid_i = model.image_online(image)
                    if q_valid is None:
                        q_valid = valid_i
                    if source_valid is None:
                        source_valid = ids != tok.pad_id
                    z_clean = model.img_from_txt(
                        q_clean, source, q_valid=q_valid, source_valid=source_valid)
                    decoded = model.image_decoder(z_clean, valid=valid_i)
                    from model.image_recon import image_reconstruction_mse
                    raw = image_reconstruction_mse(cfg, decoded, image)
                    cf_loss = raw * cfg.cross_weight * image_gate
                    grads = torch.autograd.grad(
                        cf_loss, params, retain_graph=True, allow_unused=True)
                    norms, tensor_norms = gradient_norms(rows, grads)
                    qg, sg = torch.autograd.grad(
                        cf_loss, [q_clean, source], retain_graph=True, allow_unused=True)
                    q_vecs = branch_vector(core_rows, core_params, q_clean, qg)
                    s_vecs = branch_vector(core_rows, core_params, source, sg)
                    total_core_grads = torch.autograd.grad(
                        cf_loss, core_params, retain_graph=True, allow_unused=True)
                    cf_split = shared_branch_summary(
                        core_rows, core_params, total_core_grads, q_vecs, s_vecs)
                    sample["clean_query_counterfactual"] = {
                        "weighted_loss": float(cf_loss.detach()),
                        "raw_recon_mse": float(raw.detach()),
                        "groups": norms,
                        "tensor_norms": tensor_norms,
                        **cf_split,
                        "boundary": "counterfactual clean-query forward on the same "
                                    "sample/source; not the executed p0h loss",
                    }
                    del grads, qg, sg, q_vecs, s_vecs, total_core_grads

            records.append(sample)
            print(json.dumps({
                "index": index,
                "image_cross_groups": sample["groups"]["image_cross"],
                "image_cross_split": sample["query_source_split"].get("image_cross"),
                "image_recon_shared": sample["groups"]["image_recon"].get("shared_core"),
            }, ensure_ascii=False), flush=True)
            del total, parts, stats, contrib, weighted, losses
            for name, value in before_pending.items():
                if hasattr(model, name):
                    setattr(model, name, value)
    finally:
        model.memory_bank = memory
        model.zero_grad(set_to_none=True)

    def aggregate_group(loss_name, group):
        vals = [r["groups"].get(loss_name, {}).get(group, {}).get("grad_norm")
                for r in records]
        vals = [v for v in vals if v is not None]
        return {"n": len(vals), "mean": sum(vals) / len(vals) if vals else None,
                "min": min(vals) if vals else None,
                "max": max(vals) if vals else None}

    group_names = sorted({g for r in records for loss in r["groups"].values() for g in loss})
    loss_names = sorted({l for r in records for l in r["groups"]})
    aggregate = {loss: {g: aggregate_group(loss, g) for g in group_names}
                 for loss in loss_names}

    split_aggregate = {}
    for loss_name in ("image_cross", "text_cross"):
        rows_split = [r["query_source_split"].get(loss_name, {}) for r in records]
        rows_split = [r for r in rows_split if r.get("status") is None]
        split_aggregate[loss_name] = {"n": len(rows_split)}
        for key in ("total_core_grad_norm", "query_branch_norm",
                    "source_branch_norm", "query_energy_fraction",
                    "source_energy_fraction", "query_source_cosine",
                    "q_plus_s_vs_total_relative_l2_error"):
            vals = [r[key] for r in rows_split if r.get(key) is not None]
            if vals:
                split_aggregate[loss_name][key + "_mean"] = sum(vals) / len(vals)
                split_aggregate[loss_name][key + "_min"] = min(vals)
                split_aggregate[loss_name][key + "_max"] = max(vals)
        split_aggregate[loss_name]["all_vjp_identity_ok"] = all(
            r["vjp_identity_ok"] for r in rows_split) if rows_split else False

    payload = {
        "kind": "c220_image_query_path",
        "ckpt": args.ckpt,
        "step": blob.get("step"),
        "manifest": args.manifest,
        "eval_pt": args.eval_pt,
        "seed": args.seed,
        "skip": args.skip,
        "samples_requested": args.samples,
        "samples_used": len(records),
        "step_schedule": [args.step, args.total_steps],
        "gates": {"image": image_gate, "text": text_gate,
                  "cross_image_weight": cfg.cross_weight,
                  "cross_text_weight": cross_txt_weight},
        "shared_trunk": bool(shared),
        "parameter_groups": {g: sum(1 for r in rows if r["group"] == g)
                             for g in group_names},
        "frozen_relevant_parameters": dict(frozen_relevant),
        "freeze_config": {key: getattr(cfg, key, None) for key in (
            "freeze_frontend_img", "freeze_frontend_txt", "freeze_vision",
            "freeze_text_tower", "freeze_text_head", "share_trunk",
            "cross_text_all_mask_query", "cross_text_decoder_grad_block",
            "ladder_stage", "anchor_modality")},
        "core_parameter_tensors": len(core_rows),
        "core_parameter_numel": sum(r["param"].numel() for r in core_rows),
        "all_mask_query_invariance": invariance,
        "aggregate_group_grad_norm": aggregate,
        "aggregate_query_source_split": split_aggregate,
        "records": records,
        "boundary": "one current B=1 graph per sample; read-only memory observe; "
                    "raw weighted gradients, not Adam updates or accumulated "
                    "g=4 windows; clean-query CF is not the executed training loss",
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(out)
    print(json.dumps({"output": str(out), "samples": len(records),
                      "invariance": None if invariance is None else {
                          "identical": invariance["all_mask_queries_identical_within_1e-5"]},
                      "split": split_aggregate}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
