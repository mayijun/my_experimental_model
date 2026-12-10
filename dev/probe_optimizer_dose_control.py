#!/usr/bin/env python3
"""C157: fixed-set optimizer/gradient-direction controls for C155.

Each invocation runs ONE arm from a fresh checkpoint load:

* ``pr``: reproduce the calibrated current-sequence within-W PR-only update;
* ``zero_decay``: same forwards/data/optimizer steps but explicit zero gradients,
  so AdamW weight decay still runs (``None`` gradients would skip parameters);
* ``ce``: clean self-reconstruction CE-only update with weight set to the same
  initial text-head/recon gradient-ratio target (0.1 by default).

All arms use B=1, g=4, the same eight train sequences and four held-out eval
sequences.  CE is read-only for cross-modal candidate evaluation; the decoder is
frozen during optimization.  This is not a production recipe or a strict
equal-update/equal-loss comparison: equal initial gradient-norm dose does not
imply equal Adam trajectories.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob, text_content_mask  # noqa: E402
from dev.common.stats import covariance_spectrum  # noqa: E402
from dev.probe_c155_within_pr_reachability import (  # noqa: E402
    aggregate_pr,
    calibrated_pr_weight,
    paired_ce_change,
)
from dev.probe_fixed_pair_fit import summarize_ce_matrix  # noqa: E402
from dev.probe_loss_update_attribution import _param_groups  # noqa: E402
from training.losses import (  # noqa: E402
    grouped_spectral_shape_loss,
    maybe_autocast,
    text_reconstruction_loss,
    token_within_between,
)


def set_zero_gradients(params):
    """Materialize zero grads so AdamW applies weight decay instead of skipping."""
    count = 0
    for p in params:
        p.grad = torch.zeros_like(p)
        count += p.grad.numel()
    return count


def parameter_drift(initial, current):
    """L2 drift and relative L2 for already-detached CPU initial tensors."""
    out = {}
    for name, before in initial.items():
        after = current[name].detach().float().cpu()
        delta = after - before.float()
        before_norm = float(before.float().norm())
        delta_norm = float(delta.norm())
        out[name] = {
            "delta_l2": delta_norm,
            "initial_l2": before_norm,
            "relative_l2": delta_norm / max(before_norm, 1e-12),
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--arm", choices=["pr", "zero_decay", "ce"], required=True)
    ap.add_argument("--fit-samples", type=int, default=8)
    ap.add_argument("--heldout-samples", type=int, default=4)
    ap.add_argument("--heldout-skip", type=int, default=32)
    ap.add_argument("--data-seed", type=int, default=42)
    ap.add_argument("--updates", type=int, default=20)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--r-goal", type=int, default=8)
    ap.add_argument("--target-grad-ratio", type=float, default=0.1)
    ap.add_argument("--text-head-lr", type=float, default=6e-4)
    ap.add_argument("--shared-lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for the 0.3B checkpoint")
    if min(a.fit_samples, a.updates, a.accum, a.eval_every) <= 0:
        raise SystemExit("fit-samples/updates/accum/eval-every must be positive")
    if a.r_goal < 2 or a.target_grad_ratio <= 0:
        raise SystemExit("r_goal>=2 and target-grad-ratio>0 required")

    started = time.time()
    device = torch.device("cuda")
    blob = load_blob(a.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.to(dtype=torch.bfloat16)
    model.eval()
    pad_id, mask_id = tok.pad_id, tok.mask_id
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))

    def load_items(split, count, skip):
        if count <= 0:
            return []
        gen = mixture_iterator(
            manifest[split], tok, pad_id, cfg.text_len, cfg.image_size,
            seed=a.data_seed, shuffle_buffer=0, include_source=True, augment=False)
        for _ in range(skip):
            next(gen)
        items, attempts = [], 0
        while len(items) < count:
            attempts += 1
            img, ids, source = next(gen)[:3]
            ids = torch.as_tensor(ids).unsqueeze(0).to(device)
            valid = ids != pad_id
            content = text_content_mask(ids, tok, pad_id)
            positions = content.long().cumsum(1) - 1
            target = content & (positions % 2 == 1) & (content.sum() >= 4)
            if int(target.sum()) == 0:
                continue
            items.append({
                "image": img.unsqueeze(0).to(device, dtype=torch.bfloat16),
                "ids": ids, "valid": valid, "target": target,
                "source": str(source), "index": len(items),
                "target_tokens": int(target.sum()),
            })
            if attempts > count * 30:
                raise RuntimeError("too many streams without an odd-content target")
        return items

    fit = load_items("train", a.fit_samples, 0)
    heldout = load_items("eval", a.heldout_samples, a.heldout_skip)
    groups = _param_groups(model)
    group_params = {}
    for name in ("text_head", "shared_core"):
        seen, params = set(), []
        for _name, p in groups[name]:
            if id(p) not in seen and p.requires_grad:
                seen.add(id(p))
                params.append(p)
        group_params[name] = params
    all_params = [p for name in group_params for p in group_params[name]]
    if not all_params:
        raise RuntimeError("no trainable text-head/shared-core parameters")
    # Ordered group/index keys avoid collisions between shared parameter aliases.
    initial_params = {
        f"{group}:{index}": p.detach().float().cpu().clone()
        for group, params in group_params.items() for index, p in enumerate(params)
    }

    def encode_text(item, grad):
        context = torch.enable_grad() if grad else torch.no_grad()
        with context, maybe_autocast(device):
            z, valid = model.text_online(item["ids"], pad_id=pad_id)
        return z, valid

    def pr_term(z, valid):
        decomp = token_within_between(z, valid)
        n, g = int(decomp["n"]), int(decomp["g"])
        loss, info = grouped_spectral_shape_loss(
            decomp["Cw"], n=n, a=g, d=cfg.dim, nu=n - g,
            pr_weight=1.0, energy_weight=0.0, r_goal=a.r_goal,
            eps_t=1e-12, tau_w=0.12, std_eps=1e-6,
            use_energy_gate=False, q0=0.1, q1=0.5)
        return loss, info, decomp

    def recon_term(z, item):
        with maybe_autocast(device):
            loss, _logits, _mask = text_reconstruction_loss(
                model.text_decoder, z, item["ids"], pad_id,
                source_is_text=True, valid=item["valid"])
        return loss

    def spectrum(decomp):
        rec = covariance_spectrum(decomp["Cw"], int(decomp["n"]))
        return {"pr_over_d": rec["pr_over_d"], "rank99": rec["rank99"],
                "top1": rec["top1_energy"], "trace": rec["total_trace"]}

    def grad_norm_for(grads, params):
        selected = [g.detach().float() for g in grads if g is not None]
        if not selected:
            return 0.0
        return float(torch.linalg.vector_norm(torch.stack([g.norm() for g in selected])))

    calibration = []
    print("CALIBRATION_START", a.arm, len(fit), flush=True)
    for item in fit:
        z, valid = encode_text(item, grad=True)
        pr, info, decomp = pr_term(z, valid)
        recon = recon_term(z, item)
        pr_grads = torch.autograd.grad(pr, all_params, retain_graph=True, allow_unused=True)
        recon_grads = torch.autograd.grad(recon, all_params, allow_unused=True)
        offset, norms = 0, {}
        for name, params in group_params.items():
            count = len(params)
            norms[name] = {
                "pr": grad_norm_for(pr_grads[offset:offset + count], params),
                "recon": grad_norm_for(recon_grads[offset:offset + count], params),
            }
            offset += count
        ratio = (norms["text_head"]["pr"] / norms["text_head"]["recon"]
                 if norms["text_head"]["recon"] > 0 else None)
        record = {"index": item["index"], "source": item["source"],
                  "reason": info.get("reason"),
                  "pr": float(info["pr"]) if info.get("pr") is not None else None,
                  "h": float(info["h"]) if info.get("h") is not None else None,
                  "gradient_norms": norms, "head_pr_recon_ratio": ratio}
        calibration.append(record)
        print("CALIB", json.dumps(record), flush=True)
        del z, pr, recon, pr_grads, recon_grads

    pr_weight = calibrated_pr_weight(
        [r["head_pr_recon_ratio"] for r in calibration], a.target_grad_ratio)
    if pr_weight is None:
        raise RuntimeError("zero/nonfinite PR calibration; refusing to invent dose")
    # At the median, w_pr*||g_pr||/||g_recon|| = target.  CE weight=target
    # therefore matches the same initial text-head ratio dose for the CE arm.
    ce_weight = a.target_grad_ratio
    result = {
        "schema": "c157_optimizer_dose_control_v1",
        "arm": a.arm,
        "ckpt": str(Path(a.ckpt).resolve()),
        "step": blob.get("step"),
        "manifest": str(Path(a.manifest).resolve()),
        "cfg_dim": int(cfg.dim),
        "cfg": dataclasses.asdict(cfg),
        "protocol": {
            "fit_samples": len(fit), "heldout_samples": len(heldout),
            "data_seed": a.data_seed, "updates": a.updates,
            "microbatch_B": 1, "grad_accum": a.accum,
            "r_goal": a.r_goal, "target_head_grad_ratio": a.target_grad_ratio,
            "optimizer": "AdamW", "text_head_lr": a.text_head_lr,
            "shared_core_lr": a.shared_lr, "weight_decay": a.weight_decay,
            "grad_clip": a.grad_clip,
            "training_loss": {"pr": "calibrated PR only",
                              "zero_decay": "explicit zero gradients; weight decay only",
                              "ce": "clean self-reconstruction CE only"}[a.arm],
            "pr_weight": pr_weight, "ce_weight": ce_weight,
            "ce_dose_derivation": "ce_weight=target; median initial w_pr*g_pr/g_recon=target",
            "ce_eval": "all-mask query; odd content targets; bf16 decoder; cached I/Q endpoints",
        },
        "calibration": calibration,
        "source_sha256": {
            "probe": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "c155_helpers": hashlib.sha256(Path(
                __file__).with_name("probe_c155_within_pr_reachability.py").read_bytes()).hexdigest(),
            "losses": hashlib.sha256((
                Path(__file__).resolve().parents[1] / "training/losses.py").read_bytes()).hexdigest(),
        },
        "elapsed_before_training_seconds": time.time() - started,
    }

    for p in model.parameters():
        p.requires_grad_(False)
    for params in group_params.values():
        for p in params:
            p.requires_grad_(True)
    optimizer = torch.optim.AdamW([
        {"params": group_params["text_head"], "lr": a.text_head_lr},
        {"params": group_params["shared_core"], "lr": a.shared_lr},
    ], weight_decay=a.weight_decay)

    @torch.no_grad()
    def evaluate_pr(items):
        model.eval()
        rows = []
        for item in items:
            z, valid = encode_text(item, grad=False)
            _loss, info, decomp = pr_term(z, valid)
            rows.append({
                "index": item["index"], "source": item["source"],
                "reason": info.get("reason"),
                "pr": float(info["pr"]) if info.get("pr") is not None else None,
                "h": float(info["h"]) if info.get("h") is not None else None,
                **spectrum(decomp),
            })
        return rows

    @torch.no_grad()
    def encode_ce_items(items):
        model.eval()
        encoded = []
        for item in items:
            with maybe_autocast(device):
                zi, vi = model.image_online(item["image"])
                masked = item["ids"].clone()
                masked[item["valid"]] = mask_id
                q, qv = model.text_online(masked, pad_id=pad_id)
            encoded.append({"item": item, "zi": zi.detach(), "vi": vi,
                            "q": q.detach(), "qv": qv})
        return encoded

    @torch.no_grad()
    def evaluate_ce(encoded):
        model.eval()
        n = len(encoded)
        ce = torch.zeros(n, n, dtype=torch.float32)
        for i, query in enumerate(encoded):
            item = query["item"]
            for j, source in enumerate(encoded):
                with maybe_autocast(device):
                    read = model.txt_from_img(
                        query["q"], source["zi"], q_valid=query["qv"],
                        source_valid=source["vi"])
                with maybe_autocast(device):
                    hidden = model.text_decoder(
                        read, return_logits=False, valid=item["valid"])
                    logits = model.text_decoder.head(hidden).float()
                ce[i, j] = F.cross_entropy(
                    logits[item["target"]], item["ids"][item["target"]])
        summary = summarize_ce_matrix(ce)
        summary["sources"] = [x["item"]["source"] for x in encoded]
        return summary

    def mixed_encoded(image_encoded, query_encoded):
        return [{"item": q["item"], "zi": im["zi"], "vi": im["vi"],
                 "q": q["q"], "qv": q["qv"]}
                for im, q in zip(image_encoded, query_encoded)]

    trace = [{"update": 0, "pr": aggregate_pr(evaluate_pr(fit))}]
    ce_trace = {"fit": {}, "heldout": {}}
    initial_encoded = {"fit": encode_ce_items(fit)}
    if heldout:
        initial_encoded["heldout"] = encode_ce_items(heldout)
    initial_fit_ce = evaluate_ce(initial_encoded["fit"])
    initial_heldout_ce = evaluate_ce(initial_encoded["heldout"]) if heldout else None
    ce_trace["fit"]["0"] = initial_fit_ce
    if initial_heldout_ce is not None:
        ce_trace["heldout"]["0"] = initial_heldout_ce
    print("INITIAL_PR", a.arm, json.dumps(trace[0]["pr"]), flush=True)

    cursor = 0
    zero_grad_elements = 0
    for update in range(1, a.updates + 1):
        optimizer.zero_grad(set_to_none=True)
        losses, active = [], 0
        for _micro in range(a.accum):
            item = fit[cursor % len(fit)]
            cursor += 1
            z, valid = encode_text(item, grad=a.arm != "zero_decay")
            pr, info, _decomp = pr_term(z, valid)
            if info.get("pr_active", False):
                active += 1
            if a.arm == "pr":
                loss = pr_weight * pr / float(a.accum)
            elif a.arm == "ce":
                loss = ce_weight * recon_term(z, item) / float(a.accum)
            else:
                # Keep the same forward/statistics path but do not backward.
                loss = None
            if loss is not None:
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at update {update}")
                loss.backward()
                losses.append(float(loss.detach()) * a.accum)
            else:
                losses.append(0.0)
                del z, pr
        if a.arm == "zero_decay":
            zero_grad_elements = set_zero_gradients(all_params)
        grad_norm = torch.nn.utils.clip_grad_norm_(all_params, a.grad_clip)
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"non-finite gradient norm at update {update}")
        optimizer.step()
        row = {"update": update, "train_loss_mean": statistics.fmean(losses),
               "active_microbatches": active, "grad_norm_preclip": float(grad_norm),
               "zero_grad_elements": zero_grad_elements}
        if update % a.eval_every == 0 or update == a.updates:
            row["pr"] = aggregate_pr(evaluate_pr(fit))
            print("EVAL", update, json.dumps(row["pr"]),
                  "loss", row["train_loss_mean"], "grad", float(grad_norm), flush=True)
        trace.append(row)

    final_fit_pr = evaluate_pr(fit)
    final_encoded = {"fit": encode_ce_items(fit)}
    if heldout:
        final_encoded["heldout"] = encode_ce_items(heldout)
    final_fit_ce = evaluate_ce(final_encoded["fit"])
    final_heldout_ce = evaluate_ce(final_encoded["heldout"]) if heldout else None
    ce_trace["fit"][str(a.updates)] = final_fit_ce
    if final_heldout_ce is not None:
        ce_trace["heldout"][str(a.updates)] = final_heldout_ce
    endpoint_ce = {}
    for split in ("fit", "heldout"):
        if split not in final_encoded:
            continue
        i0, q0 = initial_encoded[split], initial_encoded[split]
        i1, q1 = final_encoded[split], final_encoded[split]
        endpoint_ce[split] = {
            "I0Q0": ce_trace[split]["0"],
            "I1Q1": ce_trace[split][str(a.updates)],
            "I0Q1": evaluate_ce(mixed_encoded(i0, q1)),
            "I1Q0": evaluate_ce(mixed_encoded(i1, q0)),
        }
    current_params = {
        f"{group}:{index}": p for group, params in group_params.items()
        for index, p in enumerate(params)
    }
    result.update({
        "status": "COMPLETED",
        "trainable_parameter_counts": {
            name: sum(p.numel() for p in params)
            for name, params in group_params.items()},
        "parameter_drift": parameter_drift(initial_params, current_params),
        "initial_ce_summary_fit": {k: v for k, v in initial_fit_ce.items() if k != "records"},
        "final_ce_summary_fit": {k: v for k, v in final_fit_ce.items() if k != "records"},
        "elapsed_seconds": time.time() - started,
        "final_pr_records": final_fit_pr,
        "trace": trace,
        "ce": ce_trace,
        "endpoint_ce": endpoint_ce,
        "paired_ce_change": {
            "fit": paired_ce_change(initial_fit_ce, final_fit_ce),
            **({"heldout": paired_ce_change(initial_heldout_ce, final_heldout_ce)}
               if initial_heldout_ce is not None and final_heldout_ce is not None else {}),
        },
        "boundary": (
            "Same checkpoint/data order/evaluation across independently loaded arms. "
            "CE dose matches initial median text-head recon gradient-ratio target, not "
            "actual per-step norm, Adam update norm, loss value or optimization trajectory. "
            "zero_decay materializes zero grads so AdamW weight decay is not skipped. "
            "No checkpoint, M-bar, EMA or optimizer state is committed."),
    })
    Path(a.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("WROTE", a.output, "elapsed", result["elapsed_seconds"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
