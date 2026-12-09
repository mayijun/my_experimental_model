#!/usr/bin/env python3
"""P0: B=1 cross-modal direction gradient conflict audit.

Read-only with respect to parameters, optimizer, M-bar history and checkpoints.
One real ``MultimodalJEPA.forward`` graph is built per microbatch; the two
cross-prediction and two cross-reconstruction losses are differentiated
separately with ``torch.autograd.grad``.

Direction notation is *target modality*:
  I2T: text target from image source = cross_pred_t + text cross CE.
  T2I: image target from text source = cross_pred_i + image cross MSE.

The four reconstructed scalar values are checked against ``parts`` from the
actual training loss path before gradients are accepted.  No optimizer step,
history commit or semantic-pairing claim is made.

``--memory-mode window`` keeps M-bar observations across the requested B=1
microbatches and reports the accumulated optimizer-window gradient geometry.
This is the relevant mode for a future shared-core route correction.  The
default ``independent`` mode restores M-bar before every microbatch and keeps
the original C72/C95 per-sample protocol.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob, step_of  # noqa: E402
from training.losses import (  # noqa: E402
    cosine_loss,
    cross_mask_ratio,
    maybe_autocast,
    pac_anchor_prob,
    text_reconstruction_loss,
)
import training.losses as loss_mod  # noqa: E402


def _cos(a, b, eps=1e-12):
    if a is None or b is None or a.numel() != b.numel():
        return None
    na, nb = float(a.norm()), float(b.norm())
    if na <= eps or nb <= eps:
        return None
    return float(torch.dot(a, b) / (na * nb))


def direction_gates(cfg, step, total_steps):
    p_anchor = float(pac_anchor_prob(step, total_steps, cfg))
    if cfg.anchor_modality == "image":
        return 1.0 - p_anchor, p_anchor  # text/new, image/anchor
    return p_anchor, 1.0 - p_anchor


def summarize_agd(samples, ratio_low=0.1, ratio_high=10.0,
                  min_valid=3, priority_fraction=0.75):
    """Apply the P0 triage heuristic to shared-core records.

    The original C72 rule was ``>=3`` events because N was fixed at 4.  For a
    larger audit the same heuristic must be a fraction, otherwise 3/16 would
    be mislabeled as 3/4.  Rows with undefined cosine stay in the norm audit
    but not in the cosine denominator.  The rule is descriptive triage only.
    """
    rows = []
    for sample in samples:
        core = sample["groups"].get("shared_core", {})
        cos = core.get("direction_cos")
        ni = core.get("i2t_norm")
        nt = core.get("t2i_norm")
        ratio = ni / nt if ni is not None and nt not in (None, 0.0) else None
        imbalance = ratio is not None and (ratio >= ratio_high or ratio <= ratio_low)
        rows.append({"sample": sample["sample_index"], "cos": cos,
                     "ratio_i2t_over_t2i": ratio, "imbalance": imbalance})
    valid = [r for r in rows if r["cos"] is not None]
    neg = [r for r in valid if r["cos"] < 0.0]
    imbalanced = [r for r in rows if r["imbalance"]]
    neg_threshold = math.ceil(priority_fraction * len(valid)) if valid else 1
    imbalance_threshold = math.ceil(priority_fraction * len(rows)) if rows else 1
    if len(valid) < min_valid:
        decision = "AGD_INCONCLUSIVE"
        reason = "fewer than 3 microbatches have nonzero shared-core direction gradients"
    elif (len(neg) >= neg_threshold
          or len(imbalanced) >= imbalance_threshold):
        decision = "AGD_PRIORITIZED"
        reason = (f">={priority_fraction:.0%} of valid windows have negative cosine "
                  f"(threshold {neg_threshold}/{len(valid)}) or >=10x/<=0.1x "
                  f"norm ratio (threshold {imbalance_threshold}/{len(rows)})")
    else:
        decision = "AGD_NOT_PRIORITIZED"
        reason = (f"negative cosine {len(neg)}/{len(valid)} and norm imbalance "
                  f"{len(imbalanced)}/{len(rows)} both below {priority_fraction:.0%}")
    return {"decision": decision, "reason": reason, "rows": rows,
            "negative_cosine_count": len(neg),
            "norm_imbalance_count": len(imbalanced),
            "valid_cosine_count": len(valid),
            "priority_fraction": priority_fraction,
            "negative_cosine_threshold": neg_threshold,
            "norm_imbalance_threshold": imbalance_threshold,
            "heuristic_status": "engineering triage only; not an AGD convergence theorem"}


def _groups(model):
    names, seen = [], set()
    for name, p in model.named_parameters():
        if id(p) in seen or not p.requires_grad:
            continue
        seen.add(id(p))
        names.append((name, p))

    def select(predicate):
        return [(name, p) for name, p in names if predicate(name)]

    return {
        "shared_core": select(lambda n: n.startswith("shared_online.") or
                              (".core." in n and not n.startswith(("image_online", "text_online")))),
        "image_input_frontend": select(lambda n: n.startswith((
            "image_online.patch_embed.", "image_online.frontend.",
            "image_online.embedding.", "image_online.embed_proj.", "image_online.pos_embed"))),
        "text_input_frontend": select(lambda n: n.startswith((
            "text_online.patch_embed.", "text_online.frontend.",
            "text_online.embedding.", "text_online.embed_proj.", "text_online.pos_embed"))),
        "image_head": select(lambda n: n.startswith("image_online.head.")),
        "text_head": select(lambda n: n.startswith("text_online.head.")),
        "img_from_txt_reader": select(lambda n: n.startswith("img_from_txt.")),
        "txt_from_img_reader": select(lambda n: n.startswith("txt_from_img.")),
        "predictor": select(lambda n: n.startswith("predictor.")),
        "image_decoder": select(lambda n: n.startswith("image_decoder.")),
        "text_decoder": select(lambda n: n.startswith("text_decoder.")),
        "all_trainable": list(names),
    }


def _hash_mask(mask):
    return hashlib.sha256(mask.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def summarize_window_routes(window):
    """C118 decision rule for one accumulated B=1 x g optimizer window.

    This is descriptive triage, not a convergence or routing-benefit theorem.
    ``cos_ce`` is the primary pre-clip geometry; ``cos_combined`` additionally
    includes each direction's cross-prediction term for comparison with C95.
    """
    ce = window["shared_core"]["ce"]
    combined = window["shared_core"]["combined"]
    return {
        "window_index": window["window_index"],
        "split": window["split"],
        "skip": window["skip"],
        "cos_ce": ce["cos"],
        "ratio_ce_i2t_over_t2i": ce["norm_ratio_i2t_over_t2i"],
        "cos_combined": combined["cos"],
        "ratio_combined_i2t_over_t2i": combined["norm_ratio_i2t_over_t2i"],
    }


def aggregate_window_routes(windows):
    rows = [summarize_window_routes(window) for window in windows]

    def aggregate_key(key):
        values = [row[key] for row in rows if row[key] is not None]
        if not values:
            return {"n": 0, "median": None, "min": None, "max": None,
                    "negative": 0, "by_split": {}}
        ordered = sorted(values)
        middle = len(ordered) // 2
        median = (ordered[middle] if len(ordered) % 2 else
                  0.5 * (ordered[middle - 1] + ordered[middle]))
        by_split = {}
        for split in sorted({row["split"] for row in rows}):
            subset = [row[key] for row in rows
                      if row["split"] == split and row[key] is not None]
            by_split[split] = {
                "n": len(subset),
                "negative": sum(value < 0.0 for value in subset),
                "median": sorted(subset)[len(subset) // 2] if subset else None,
            }
        return {"n": len(values), "median": median,
                "min": min(values), "max": max(values),
                "negative": sum(value < 0.0 for value in values),
                "by_split": by_split}

    ce = aggregate_key("cos_ce")
    negative_total = ce["negative"]
    train = ce["by_split"].get("train", {})
    eval_ = ce["by_split"].get("eval", {})
    median_ok = ce["median"] is not None and ce["median"] <= -0.10
    split_ok = all(item.get("n", 0) >= 4 and
                   item.get("negative", 0) >= 3
                   for item in (train, eval_))
    if ce["n"] < 8:
        decision = "INCONCLUSIVE_INSUFFICIENT_WINDOWS"
    elif negative_total >= 6 and median_ok and split_ok:
        decision = "ALTERNATE_JUSTIFIED_FOR_MATH_GATE"
    else:
        decision = "NO_ALTERNATE_OR_PROJECT_EVIDENCE"
    return {
        "decision": decision,
        "preregistered_rule": {
            "negative_ce_windows_at_least": 6,
            "total_windows": 8,
            "median_ce_cos_at_most": -0.10,
            "each_split_negative_at_least": 3,
            "each_split_windows": 4,
            "norm_imbalance_is_not_projection_evidence": True,
        },
        "ce_cos": ce,
        "combined_cos": aggregate_key("cos_combined"),
        "rows": rows,
        "scope": ("Pre-clip shared_online vectors accumulated over B=1 microbatches "
                  "with 1/g scaling and continuous M-bar observations. No Adam update, "
                  "semantic pairing, convergence or benefit from routing is implied."),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt", nargs="?")
    ap.add_argument("manifest", nargs="?")
    ap.add_argument("--microbatches", type=int, default=4)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--seed", type=int, default=123, help="data stream seed")
    ap.add_argument("--mask-seed", type=int, default=42,
                    help="Torch RNG seed; sample index is added for repeatable distinct masks")
    ap.add_argument("--step", type=int, default=100)
    ap.add_argument("--total-steps", type=int, default=100)
    ap.add_argument("--split", choices=("train", "eval"), default="eval")
    ap.add_argument("--memory-mode", choices=("independent", "window"), default="independent",
                    help="independent restores M-bar per microbatch; window accumulates one optimizer step")
    ap.add_argument("--window-index", type=int, default=0)
    ap.add_argument("--aggregate-dir",
                    help="aggregate all result JSON files in this directory instead of running a checkpoint")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if a.aggregate_dir:
        windows = []
        for path in sorted(Path(a.aggregate_dir).glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and payload.get("window"):
                windows.append(payload["window"])
        if not windows:
            raise SystemExit(f"no result JSON with window found in {a.aggregate_dir}")
        summary = aggregate_window_routes(windows)
        summary["input_dir"] = str(a.aggregate_dir)
        summary["window_count"] = len(windows)
        Path(a.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps({k: summary[k] for k in
                          ("decision", "window_count", "ce_cos", "combined_cos")}, indent=2))
        return 0
    if not a.ckpt or not a.manifest:
        ap.error("ckpt and manifest are required unless --aggregate-dir is used")
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA；模型按 bf16 加载，梯度统计转 fp32")
    if a.microbatches < 1:
        raise SystemExit("--microbatches 必须 >=1")

    device = torch.device("cuda")
    blob = load_blob(a.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=False)
    model.to(dtype=torch.bfloat16)
    # Independent mode retains the original eval/no-current-M-bar protocol.
    # Window mode must execute the training observe path; otherwise its claimed
    # continuous g=4 memory statistics would silently not accumulate.
    model.train() if a.memory_mode == "window" else model.eval()
    raw = model
    pad_id, mask_id = tok.pad_id, tok.mask_id
    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    gen = mixture_iterator(man[a.split], tok, pad_id, cfg.text_len, cfg.image_size,
                          seed=a.seed, shuffle_buffer=0, include_source=True, augment=False)
    for _ in range(a.skip):
        next(gen)
    groups = _groups(raw)
    all_params = [p for _, p in groups["all_trainable"]]
    pindex = {id(p): i for i, p in enumerate(all_params)}

    online_trainable_ids = {id(p) for p in raw.parameters() if p.requires_grad}
    target_modules = [raw.image_target, raw.text_target]
    if raw.shared_target is not None:
        target_modules.append(raw.shared_target)
    target_param_ids = {id(p) for module in target_modules
                        for p in module.parameters()}
    target_cut = {
        "trainable_online_and_target_param_intersection":
            len(online_trainable_ids & target_param_ids),
        "shared_target_is_distinct_module": (
            raw.shared_target is not raw.shared_online
            if raw.shared_online is not None else None),
        "target_outputs_checked_with_grad_fn": 0,
        "target_outputs_with_grad_fn": 0,
    }
    if target_cut["trainable_online_and_target_param_intersection"] != 0:
        raise RuntimeError("target/online trainable parameter ownership intersection is nonempty")
    i2t_gate, t2i_gate = direction_gates(cfg, a.step, a.total_steps)
    cp_weight = float(cfg.cross_mask_weight)
    recon_weight = float(cfg.cross_weight)
    txt_recon_weight = float(getattr(cfg, "cross_txt_weight", None)
                              if getattr(cfg, "cross_txt_weight", None) is not None
                              else cfg.cross_weight)
    ratio = cross_mask_ratio(a.step, a.total_steps, cfg.cross_mask_ratio_start,
                             cfg.cross_mask_ratio_end)

    def snapshot_memory():
        return {
            key: {field: value.detach().cpu().clone() if torch.is_tensor(value) else value
                  for field, value in entry.items()}
            for key, entry in raw.memory_bank._entries.items()
        }

    def restore_memory(snapshot):
        bank = raw.memory_bank
        restored = {}
        for key, entry in snapshot.items():
            restored[key] = {
                field: value.to(bank._device) if torch.is_tensor(value) else value
                for field, value in entry.items()
            }
        bank._entries = restored
        for key, entry in snapshot.items():
            for field, value in entry.items():
                current = bank._entries[key][field]
                if torch.is_tensor(value):
                    if not torch.equal(current.detach().cpu(), value):
                        return False
                elif current != value:
                    return False
        return set(bank._entries) == set(snapshot)

    records = []
    memory_restoration = []
    window_accum = {}
    window_memory_n = {}
    initial_memory = snapshot_memory()
    if a.memory_mode == "window":
        raw._reset_ac_buffer()
        raw.zero_grad(set_to_none=True)
    try:
      for sample_index in range(a.microbatches):
        img, ids, source = next(gen)
        img = img.unsqueeze(0).to(device, dtype=torch.bfloat16)
        ids = torch.as_tensor(ids).unsqueeze(0).to(device)
        torch.manual_seed(a.mask_seed + sample_index)
        torch.cuda.manual_seed_all(a.mask_seed + sample_index)
        if a.memory_mode == "independent":
            raw.zero_grad(set_to_none=True)
        memory_before = snapshot_memory() if a.memory_mode == "independent" else None

        predictor_outputs, target_outputs = [], []
        reader_outputs = {"img_from_txt": [], "txt_from_img": []}
        image_decoder_outputs, text_calls, mask_calls = [], [], []

        def predictor_hook(_m, _i, output):
            predictor_outputs.append(output)

        def target_hook(_m, _i, output):
            tensor = output[0] if isinstance(output, tuple) else output
            target_outputs.append(tensor)
            target_cut["target_outputs_checked_with_grad_fn"] += 1
            if tensor.grad_fn is not None or tensor.requires_grad:
                target_cut["target_outputs_with_grad_fn"] += 1

        def reader_hook(name):
            def hook(_m, _i, output):
                reader_outputs[name].append(output)
            return hook

        def image_decoder_hook(_m, _i, output):
            image_decoder_outputs.append(output)

        def text_loss_wrapper(*args, **kwargs):
            loss, logits, valid = text_reconstruction_loss(*args, **kwargs)
            source_is_text = kwargs.get("source_is_text", args[3] if len(args) > 3 else None)
            tokens = kwargs.get("tokens", args[1] if len(args) > 1 else None)
            text_calls.append({"loss": loss, "source_is_text": source_is_text,
                               "n_valid": int(valid.sum().detach().cpu()),
                               "tokens": tokens})
            return loss, logits, valid

        def mask_wrapper(kind, fn):
            def wrapped(*args, **kwargs):
                out = fn(*args, **kwargs)
                mask = out if kind.startswith("image") else (out != args[0])
                mask_calls.append({"kind": kind, "changed": int(mask.sum().detach().cpu()),
                                    "shape": list(mask.shape), "sha256": _hash_mask(mask.bool())})
                return out
            return wrapped

        handles = [
            raw.predictor.register_forward_hook(predictor_hook),
            raw.image_target.register_forward_hook(target_hook),
            raw.text_target.register_forward_hook(target_hook),
            raw.img_from_txt.register_forward_hook(reader_hook("img_from_txt")),
            raw.txt_from_img.register_forward_hook(reader_hook("txt_from_img")),
            raw.image_decoder.register_forward_hook(image_decoder_hook),
        ]
        originals = {name: getattr(loss_mod, name) for name in
                     ("text_reconstruction_loss", "block_mask_patches", "mask_patches", "mask_text")}
        loss_mod.text_reconstruction_loss = text_loss_wrapper
        loss_mod.block_mask_patches = mask_wrapper("image_block", originals["block_mask_patches"])
        loss_mod.mask_patches = mask_wrapper("image_random", originals["mask_patches"])
        loss_mod.mask_text = mask_wrapper("text", originals["mask_text"])
        try:
            with maybe_autocast(device):
                total, parts, _stats = raw(
                    img, ids, pad_id=pad_id, mask_id=mask_id, step=a.step,
                    total_steps=a.total_steps, diagnostics=False)

            # Four predictor calls: same-modality I/T then cross-pred I/T.
            if len(predictor_outputs) != 4 or len(target_outputs) != 2:
                raise RuntimeError(f"capture counts predictor={len(predictor_outputs)} "
                                   f"target={len(target_outputs)}")
            pred_i, pred_t = predictor_outputs[-2:]
            img_tgt, txt_tgt = target_outputs
            valid_t = ids != pad_id
            # Recompute scalar components under the same autocast context as
            # forward_losses; otherwise near-unit cosine bf16 rounding alone can
            # exceed the strict component-equality tolerance.
            with maybe_autocast(device):
                cp_i = cosine_loss(pred_i, img_tgt)
                cp_t = cosine_loss(pred_t, txt_tgt, valid=valid_t)

                # First reader call in each direction is reconstruction; second
                # is cross-prediction.  CF/ZU are zero in the audited recipe.
                if len(reader_outputs["img_from_txt"]) != 2 or len(reader_outputs["txt_from_img"]) != 2:
                    raise RuntimeError(f"unexpected reader call counts { {k: len(v) for k, v in reader_outputs.items()} }")
                if len(image_decoder_outputs) < 2:
                    raise RuntimeError("image self/cross decoder outputs missing")
                rec_i = F.mse_loss(image_decoder_outputs[1], img)
                cross_text_calls = [c for c in text_calls if c["source_is_text"] is False]
                if len(cross_text_calls) != 1:
                    raise RuntimeError(f"expected one cross text CE, got {len(cross_text_calls)}")
                rec_t = cross_text_calls[0]["loss"]

            checks = {
                "cross_pred_img": (cp_i, parts["cross_pred_img"]),
                "cross_pred_txt": (cp_t, parts["cross_pred_txt"]),
                "cross_img": (rec_i, parts["cross_img"]),
                "cross_txt": (rec_t, parts["cross_txt"]),
            }
            max_abs_diff = 0.0
            for name, (actual, expected) in checks.items():
                diff = abs(float(actual.detach().float()) - float(expected.detach().float()))
                max_abs_diff = max(max_abs_diff, diff)
                if diff > 2e-4:
                    raise RuntimeError(
                        f"component validation failed {name}: recomputed={float(actual.detach()):.9g} "
                        f"parts={float(expected.detach()):.9g} diff={diff:.9g}; "
                        f"pred_shapes={[tuple(x.shape) for x in predictor_outputs]} "
                        f"target_shapes={[tuple(x.shape) for x in target_outputs]}")

            scalars = {"cp_i": cp_i, "cp_t": cp_t, "rec_i": rec_i, "rec_t": rec_t}
            component_vectors = {}
            component_norms = {}
            for comp_name, scalar in scalars.items():
                grads = torch.autograd.grad(scalar, all_params, retain_graph=True,
                                            allow_unused=True)
                norm_sq = sum(float(g.detach().float().square().sum())
                              for g in grads if g is not None)
                component_norms[comp_name] = math.sqrt(norm_sq)
                for group_name, group_params in groups.items():
                    if group_name == "all_trainable":
                        continue
                    pieces = []
                    for name, p in group_params:
                        g = grads[pindex[id(p)]]
                        if g is not None:
                            pieces.append(g.detach().float().reshape(-1).cpu())
                    component_vectors[(comp_name, group_name)] = (
                        torch.cat(pieces) if pieces else None)

            sample_groups = {}
            for group_name, group_params in groups.items():
                if group_name == "all_trainable":
                    continue

                def combine(cp_key, rec_key, gate, include_cp=True):
                    cv = component_vectors[(cp_key, group_name)] if include_cp else None
                    rv = component_vectors[(rec_key, group_name)]
                    if cv is None and rv is None:
                        return None
                    size = (cv if cv is not None else rv).numel()
                    out = torch.zeros(size, dtype=torch.float32)
                    if cv is not None:
                        out += cp_weight * gate * cv
                    if rv is not None:
                        # rec_t is the text-target CE; rec_i is image-target MSE.
                        weight = txt_recon_weight if rec_key == "rec_t" else recon_weight
                        out += weight * gate * rv
                    return out

                i2t = combine("cp_t", "rec_t", i2t_gate)
                t2i = combine("cp_i", "rec_i", t2i_gate)
                ce_i2t = combine("cp_t", "rec_t", i2t_gate, include_cp=False)
                ce_t2i = combine("cp_i", "rec_i", t2i_gate, include_cp=False)
                sample_groups[group_name] = {
                    "n_parameters": sum(p.numel() for _, p in group_params),
                    "component_norms": {
                        comp: (float(component_vectors[(comp, group_name)].norm())
                               if component_vectors.get((comp, group_name)) is not None else None)
                        for comp in ("cp_i", "cp_t", "rec_i", "rec_t")},
                    "i2t_norm": float(i2t.norm()) if i2t is not None else None,
                    "t2i_norm": float(t2i.norm()) if t2i is not None else None,
                    "direction_cos": _cos(i2t, t2i),
                    "ce_i2t_norm": float(ce_i2t.norm()) if ce_i2t is not None else None,
                    "ce_t2i_norm": float(ce_t2i.norm()) if ce_t2i is not None else None,
                    "ce_direction_cos": _cos(ce_i2t, ce_t2i),
                    "cp_cos": _cos(component_vectors[("cp_t", group_name)],
                                   component_vectors[("cp_i", group_name)]),
                    "recon_cos": _cos(component_vectors[("rec_t", group_name)],
                                      component_vectors[("rec_i", group_name)]),
                    "within_i2t_cp_recon_cos": _cos(
                        component_vectors[("cp_t", group_name)],
                        component_vectors[("rec_t", group_name)]),
                    "within_t2i_cp_recon_cos": _cos(
                        component_vectors[("cp_i", group_name)],
                        component_vectors[("rec_i", group_name)]),
                }
                if group_name == "shared_core" and a.memory_mode == "window":
                    for route, vector in (("ce_i2t", ce_i2t), ("ce_t2i", ce_t2i),
                                          ("combined_i2t", i2t), ("combined_t2i", t2i)):
                        if vector is not None:
                            scaled = vector / a.microbatches
                            if route not in window_accum:
                                window_accum[route] = scaled.clone()
                            else:
                                window_accum[route].add_(scaled)

            mask_summary = {}
            for call in mask_calls:
                mask_summary.setdefault(call["kind"], []).append({
                    "changed": call["changed"], "shape": call["shape"], "sha256": call["sha256"]})
            record = {
                "sample_index": sample_index, "source": source,
                "n_text_valid": int(valid_t.sum().cpu()),
                "mask_calls": mask_summary,
                "cross_mask_ratio_at_step": ratio,
                "components": {k: float(v.detach()) for k, v in scalars.items()},
                "component_full_trainable_grad_norm": component_norms,
                "component_validation_max_abs_diff": max_abs_diff,
                "groups": sample_groups,
            }
            if a.memory_mode == "window":
                for modality in ("image", "text"):
                    entry = raw.memory_bank._entries.get((modality, "token"))
                    if entry is not None:
                        n_value = float(entry["window_n"].detach().cpu())
                        previous = window_memory_n.get(modality, 0.0)
                        if n_value < previous:
                            raise RuntimeError(
                                f"{modality} window_n reset inside g={a.microbatches} accumulation")
                        window_memory_n[modality] = n_value
            records.append(record)
            print(json.dumps({"sample": sample_index, "components": record["components"],
                              "shared_core": sample_groups["shared_core"]}, indent=2), flush=True)
            del total, parts, grads, component_vectors
        finally:
            if a.memory_mode == "independent":
                memory_restoration.append(bool(restore_memory(memory_before)))
            loss_mod.text_reconstruction_loss = originals["text_reconstruction_loss"]
            loss_mod.block_mask_patches = originals["block_mask_patches"]
            loss_mod.mask_patches = originals["mask_patches"]
            loss_mod.mask_text = originals["mask_text"]
            for handle in handles:
                handle.remove()
            raw.zero_grad(set_to_none=True)
    finally:
        if a.memory_mode == "window":
            memory_restoration.append(bool(restore_memory(initial_memory)))

    window = None
    if a.memory_mode == "window":
        def route_stats(i_key, t_key):
            i = window_accum.get(i_key)
            t = window_accum.get(t_key)
            ni = float(i.norm()) if i is not None else None
            nt = float(t.norm()) if t is not None else None
            return {
                "i2t_norm": ni,
                "t2i_norm": nt,
                "norm_ratio_i2t_over_t2i": (
                    ni / nt if ni is not None and nt not in (None, 0.0) else None),
                "cos": _cos(i, t),
                "scaling": f"sum of {a.microbatches} per-microbatch vectors / {a.microbatches}",
                "parameter_set": "shared_online only; aliases deduplicated by module construction",
            }

        window = {
            "window_index": a.window_index,
            "split": a.split,
            "skip": a.skip,
            "microbatches": a.microbatches,
            "memory_mode": a.memory_mode,
            "window_memory_n": window_memory_n,
            "memory_restored": bool(memory_restoration and memory_restoration[-1]),
            "shared_core": {
                "ce": route_stats("ce_i2t", "ce_t2i"),
                "combined": route_stats("combined_i2t", "combined_t2i"),
            },
        }

    result = {
        "schema": "p0_direction_conflict_v1",
        "ckpt": a.ckpt,
        "checkpoint_step": step_of(blob),
        "seed_data": a.seed, "skip": a.skip, "mask_seed": a.mask_seed,
        "split": a.split, "memory_mode": a.memory_mode,
        "step": a.step, "total_steps": a.total_steps,
        "pac_gates": {"i2t_text": i2t_gate, "t2i_image": t2i_gate},
        "weights": {"cross_mask_weight": cp_weight, "cross_weight": recon_weight,
                    "cross_txt_weight": txt_recon_weight,
                    "legacy_probe_i2t_used_cross_weight": txt_recon_weight == recon_weight},
        "objective_semantics": {
            "cross_pred_i": "image target, text source; cosine over all image valid positions",
            "cross_pred_t": "text target, image source; cosine over all text valid positions",
            "cross_img": "image target from text source; pixel MSE after image decoder",
            "cross_txt": "text target from image source; CE on configured replaced/content targets",
            "not_symmetric_ce": "T2I reconstruction is continuous image MSE, not text-style CE",
        },
        "scope": (f"B=1 real {a.split} microbatches; four autograd scalar gradients per sample; "
                  f"memory_mode={a.memory_mode}; no optimizer step; memory entries snapshotted "
                  "and restored in finally, pending EMA untouched and no EMA commit; no checkpoint "
                  "write; no Adam update attribution; cosine is not convergence, causality or "
                  "semantic pairing evidence"),
        "agd_triage": summarize_agd(records),
        "memory_restoration_verified": all(memory_restoration),
        "memory_restoration_per_sample": memory_restoration,
        "window": window,
        "samples": records,
    }
    if a.memory_mode == "window" and window is not None and not window["memory_restored"]:
        raise RuntimeError("M-bar window snapshot restoration failed; refusing to label audit valid")
    if (target_cut["trainable_online_and_target_param_intersection"] != 0
            or target_cut["target_outputs_with_grad_fn"] != 0
            or target_cut["target_outputs_checked_with_grad_fn"] != 2 * a.microbatches):
        raise RuntimeError(f"target gradient-cut verification failed: {target_cut}")
    result["target_cut"] = target_cut
    Path(a.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("AGD_TRIAGE", json.dumps(result["agd_triage"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
