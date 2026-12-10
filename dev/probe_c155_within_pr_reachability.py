#!/usr/bin/env python3
"""C155: fixed-set reachability diagnostic for current-sequence within-W PR.

This is not a production training run and not a hyperparameter sweep.  One PR
weight is calibrated on the initial fixed items so text-head PR gradient norm
is about ``--target-grad-ratio`` times the clean self-reconstruction gradient
norm; it is then frozen.  Optimization uses PR alone.  CE matrices are read-only
measurements at initialization and at the final update.

No optimizer/EMA/M-bar state is committed and no checkpoint is saved.  The
script fails loudly on non-finite values; a genuinely zero PR gradient is a
valid negative result and is recorded as such rather than replaced by baseline
or synthetic metrics.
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
from dev.probe_loss_update_attribution import _param_groups  # noqa: E402
from dev.probe_fixed_pair_fit import summarize_ce_matrix  # noqa: E402
from training.losses import (  # noqa: E402
    grouped_spectral_shape_loss,
    maybe_autocast,
    text_reconstruction_loss,
    token_within_between,
)


def median(values):
    return statistics.median(values) if values else None


def calibrated_pr_weight(ratios, target_ratio):
    """Return w such that w * median(g_pr / g_recon) = target_ratio."""
    finite = [float(x) for x in ratios
              if x is not None and math.isfinite(float(x)) and float(x) > 0.0]
    if not finite:
        return None
    typical = median(finite)
    if typical <= 0.0 or not math.isfinite(typical):
        return None
    weight = float(target_ratio) / typical
    return weight if math.isfinite(weight) and weight > 0.0 else None


def aggregate_pr(records):
    pr = [r["pr"] for r in records if r.get("pr") is not None]
    h = [r["h"] for r in records if r.get("h") is not None]
    top1 = [r["top1"] for r in records if r.get("top1") is not None]
    rank99 = [r["rank99"] for r in records if r.get("rank99") is not None]
    return {
        "n": len(records),
        "pr_median": median(pr),
        "pr_mean": statistics.fmean(pr) if pr else None,
        "h_median": median(h),
        "h_mean": statistics.fmean(h) if h else None,
        "top1_median": median(top1),
        "rank99_median": median(rank99),
        "pr_ge_goal_count": sum(x >= 8.0 for x in pr),
        "h_zero_count": sum(x <= 0.0 for x in h),
    }


def paired_ce_change(before, after):
    """Paired query-level change for two summarize_ce_matrix outputs."""
    a = {r["index"]: r for r in before["records"]}
    b = {r["index"]: r for r in after["records"]}
    common = sorted(set(a) & set(b))
    if len(common) != len(before["records"]) or len(common) != len(after["records"]):
        raise ValueError("CE record indices changed between evaluations")
    own_delta = [b[i]["own_ce"] - a[i]["own_ce"] for i in common]
    margin_delta = [
        (b[i]["other_minus_own"] - a[i]["other_minus_own"]) for i in common]
    rank_delta = [b[i]["rank_zero_best"] - a[i]["rank_zero_best"] for i in common]
    return {
        "n": len(common),
        "own_ce_delta_mean": statistics.fmean(own_delta),
        "margin_delta_mean": statistics.fmean(margin_delta),
        "margin_improved_count": sum(x > 0.0 for x in margin_delta),
        "rank_improved_count": sum(x < 0 for x in rank_delta),
        "top1_before": sum(a[i]["rank_zero_best"] == 0 for i in common),
        "top1_after": sum(b[i]["rank_zero_best"] == 0 for i in common),
        "records": [
            {"index": i, "own_delta": own_delta[k],
             "margin_delta": margin_delta[k], "rank_delta": rank_delta[k]}
            for k, i in enumerate(common)
        ],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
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

    def spectrum(decomp):
        n = int(decomp["n"])
        rec = covariance_spectrum(decomp["Cw"], n)
        return {"pr_over_d": rec["pr_over_d"], "rank99": rec["rank99"],
                "top1": rec["top1_energy"], "trace": rec["total_trace"]}

    def grad_norm_for(grads, params):
        selected = [g.detach().float() for g, p in zip(grads, params) if g is not None]
        if not selected:
            return 0.0
        return float(torch.linalg.vector_norm(
            torch.stack([g.norm() for g in selected])))

    calibration = []
    print("CALIBRATION_START", len(fit), flush=True)
    for item in fit:
        z, valid = encode_text(item, grad=True)
        pr, info, decomp = pr_term(z, valid)
        with maybe_autocast(device):
            recon, _logits, _mask = text_reconstruction_loss(
                model.text_decoder, z, item["ids"], pad_id,
                source_is_text=True, valid=valid)
        pr_grads = torch.autograd.grad(
            pr, all_params, retain_graph=True, allow_unused=True)
        recon_grads = torch.autograd.grad(
            recon, all_params, allow_unused=True)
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
                  "reason": info.get("reason"), "pr": (
                      float(info["pr"]) if info.get("pr") is not None else None),
                  "h": float(info["h"]) if info.get("h") is not None else None,
                  "gradient_norms": norms, "head_pr_recon_ratio": ratio}
        calibration.append(record)
        print("CALIB", json.dumps(record), flush=True)
        del z, pr, recon, pr_grads, recon_grads

    weight = calibrated_pr_weight(
        [r["head_pr_recon_ratio"] for r in calibration], a.target_grad_ratio)
    result = {
        "schema": "c155_within_pr_reachability_v1",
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
            "grad_clip": a.grad_clip, "training_loss": "calibrated PR only",
            "ce_eval": "all-mask query; odd content targets; bf16 decoder; cached I0/I1 x Q0/Q1 endpoint crosses",
        },
        "calibration": calibration,
        "calibrated_pr_weight": weight,
        "source_sha256": {
            "probe": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "losses": hashlib.sha256(
                (Path(__file__).resolve().parents[1] / "training/losses.py").read_bytes()
            ).hexdigest(),
        },
        "elapsed_before_training_seconds": time.time() - started,
    }
    if weight is None:
        result["status"] = "STOP_ZERO_OR_NONFINITE_PR_GRADIENT"
        Path(a.output).write_text(json.dumps(result, indent=2) + "\n")
        print(result["status"], flush=True)
        return 0

    # PR training does not use the decoder.  Keep the decoder bf16 during
    # calibration so its input and LayerNorm dtypes match; CE uses the same
    # bf16 protocol as C130/C134 for paired comparison.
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
            spec = spectrum(decomp)
            rows.append({
                "index": item["index"], "source": item["source"],
                "reason": info.get("reason"),
                "pr": float(info["pr"]) if info.get("pr") is not None else None,
                "h": float(info["h"]) if info.get("h") is not None else None,
                **spec,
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
        if len(image_encoded) != len(query_encoded):
            raise ValueError("image/query cache length mismatch")
        return [{"item": q["item"], "zi": im["zi"], "vi": im["vi"],
                 "q": q["q"], "qv": q["qv"]}
                for im, q in zip(image_encoded, query_encoded)]

    trace = [{"update": 0, "pr": aggregate_pr(evaluate_pr(fit))}]
    ce_trace = {"fit": {}, "heldout": {}}
    initial_encoded = {"fit": encode_ce_items(fit)}
    if heldout:
        initial_encoded["heldout"] = encode_ce_items(heldout)
    initial_fit_ce = evaluate_ce(initial_encoded["fit"])
    initial_heldout_ce = (evaluate_ce(initial_encoded["heldout"])
                          if heldout else None)
    ce_trace["fit"]["0"] = initial_fit_ce
    if initial_heldout_ce is not None:
        ce_trace["heldout"]["0"] = initial_heldout_ce
    print("INITIAL_PR", json.dumps(trace[0]["pr"]), flush=True)

    cursor = 0
    for update in range(1, a.updates + 1):
        optimizer.zero_grad(set_to_none=True)
        losses, active = [], 0
        for _micro in range(a.accum):
            item = fit[cursor % len(fit)]
            cursor += 1
            z, valid = encode_text(item, grad=True)
            pr, info, _decomp = pr_term(z, valid)
            if info.get("pr_active", False):
                active += 1
            loss = weight * pr / float(a.accum)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite PR loss at update {update}")
            loss.backward()
            losses.append(float(loss.detach()) * a.accum)
        grad_norm = torch.nn.utils.clip_grad_norm_(all_params, a.grad_clip)
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"non-finite gradient norm at update {update}")
        optimizer.step()
        row = {"update": update, "train_pr_loss_mean": statistics.fmean(losses),
               "active_microbatches": active, "grad_norm_preclip": float(grad_norm)}
        if update % a.eval_every == 0 or update == a.updates:
            row["pr"] = aggregate_pr(evaluate_pr(fit))
            print("EVAL_PR", update, json.dumps(row["pr"]),
                  "train_loss", row["train_pr_loss_mean"],
                  "grad", float(grad_norm), flush=True)
        trace.append(row)

    final_fit_pr = evaluate_pr(fit)
    final_encoded = {"fit": encode_ce_items(fit)}
    if heldout:
        final_encoded["heldout"] = encode_ce_items(heldout)
    final_fit_ce = evaluate_ce(final_encoded["fit"])
    final_heldout_ce = (evaluate_ce(final_encoded["heldout"])
                        if heldout else None)
    ce_trace["fit"][str(a.updates)] = final_fit_ce
    if final_heldout_ce is not None:
        ce_trace["heldout"][str(a.updates)] = final_heldout_ce
    # Shared-core updates can change both image and query encoders.  Cross
    # cached endpoints to separate I-only, Q-only and joint endpoint effects;
    # reader/decoder parameters are frozen throughout PR optimization.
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
    result.update({
        "status": "COMPLETED",
        "trainable_parameter_counts": {
            name: sum(p.numel() for p in params)
            for name, params in group_params.items()},
        "initial_ce_summary_fit": {
            k: v for k, v in initial_fit_ce.items() if k != "records"},
        "final_ce_summary_fit": {
            k: v for k, v in final_fit_ce.items() if k != "records"},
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
            "Fixed-set optimization tests reachability of one current-sequence "
            "W/N PR target, not semantic alignment or generalization. The single "
            "weight is calibrated from initial text-head gradient ratios, not "
            "selected by a sweep. CE is read-only and uses all-mask queries; "
            "heldout stream positions are not independent seeds. No checkpoint, "
            "M-bar, EMA or optimizer state is committed."),
    })
    Path(a.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("WROTE", a.output, "elapsed", result["elapsed_seconds"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
