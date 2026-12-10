#!/usr/bin/env python3
"""C159: same-batch gradient geometry for within-W PR and text objectives.

Read-only at C66-LIF: eight fixed B=1 train sequences, no optimizer/EMA/M-bar
updates.  For each sequence it computes PR, clean self-reconstruction CE and
all-mask own-image cross-modal CE gradients on text-head/shared-core params.
The image source is detached for cross-CE so the measured path is query/shared.

Cosine and projection describe local preconditioned-gradient geometry only;
they are not Adam updates, causal attribution, generalization or proof that a
spectral objective must hurt alignment.
"""
from __future__ import annotations

import argparse
import hashlib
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
from training.losses import (  # noqa: E402
    grouped_spectral_shape_loss,
    maybe_autocast,
    text_reconstruction_loss,
    token_within_between,
)


def cosine(a, b, eps=1e-12):
    if a is None or b is None:
        return None
    na, nb = float(a.norm()), float(b.norm())
    if not math.isfinite(na + nb) or na <= eps or nb <= eps:
        return None
    return float(torch.dot(a, b) / (na * nb))


def projection(a, b, eps=1e-12):
    """Least-squares coefficient c minimizing ||a-cb|| and energy ratios."""
    if a is None or b is None:
        return {"status": "MISSING"}
    b2 = float(b.square().sum())
    a2 = float(a.square().sum())
    if b2 <= eps ** 2:
        return {"status": "ZERO_REFERENCE", "a_norm": math.sqrt(a2)}
    if a2 <= eps ** 2:
        return {"status": "ZERO_VECTOR", "coefficient": 0.0}
    coefficient = float(torch.dot(a, b) / b2)
    parallel_sq = coefficient * coefficient * b2
    return {
        "status": "OK", "coefficient": coefficient,
        "cosine": coefficient * math.sqrt(b2 / a2),
        "projection_sq_over_a_sq": max(0.0, min(1.0, parallel_sq / a2)),
        "residual_sq_over_a_sq": max(0.0, 1.0 - parallel_sq / a2),
        "a_norm": math.sqrt(a2), "b_norm": math.sqrt(b2),
    }


def flatten_grads(grads, params):
    pieces = []
    for grad, param in zip(grads, params):
        if grad is not None:
            pieces.append(grad.detach().float().reshape(-1).cpu())
    return torch.cat(pieces) if pieces else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--data-seed", type=int, default=42)
    ap.add_argument("--r-goal", type=int, default=8)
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

    records = []
    attempts = 0
    while len(records) < a.samples:
        attempts += 1
        img, ids, source = next(gen)[:3]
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
        pr, pr_info = grouped_spectral_shape_loss(
            decomp["Cw"], n=n, a=g, d=cfg.dim, nu=n - g,
            pr_weight=1.0, energy_weight=0.0, r_goal=a.r_goal,
            eps_t=1e-12, tau_w=0.12, std_eps=1e-6,
            use_energy_gate=False, q0=0.1, q1=0.5)
        with maybe_autocast(device):
            recon, _, _ = text_reconstruction_loss(
                model.text_decoder, z_clean, ids, pad_id,
                source_is_text=True, valid=valid)
        with maybe_autocast(device):
            read = model.txt_from_img(q, zi, q_valid=qv, source_valid=vi)
            hidden = model.text_decoder(
                read, return_logits=False, valid=valid)
            logits = model.text_decoder.head(hidden).float()
        ce = F.cross_entropy(logits[target], ids[target])

        losses = {"pr": pr, "recon": recon, "cross_ce": ce}
        grads = {}
        for name, loss in losses.items():
            raw_grads = torch.autograd.grad(
                loss, all_params, retain_graph=True, allow_unused=True)
            offset = 0
            grads[name] = {}
            for group_name, params in group_params.items():
                count = len(params)
                grads[name][group_name] = flatten_grads(
                    raw_grads[offset:offset + count], params)
                offset += count

        pair = {}
        for group_name in group_params:
            pair[group_name] = {}
            for ka, kb in (("pr", "recon"), ("pr", "cross_ce"),
                           ("recon", "cross_ce")):
                ga, gb = grads[ka][group_name], grads[kb][group_name]
                pair[group_name][f"{ka}__{kb}"] = {
                    "cosine": cosine(ga, gb),
                    "pr_on_reference": projection(ga, gb) if ka == "pr" else None,
                    "norm_a": None if ga is None else float(ga.norm()),
                    "norm_b": None if gb is None else float(gb.norm()),
                }
        records.append({
            "index": len(records), "source": str(source),
            "target_tokens": int(target.sum()),
            "loss": {name: float(value.detach()) for name, value in losses.items()},
            "pr_info": {"reason": pr_info.get("reason"),
                        "pr": (float(pr_info["pr"])
                               if pr_info.get("pr") is not None else None)},
            "groups": pair,
        })
        print(json.dumps({"index": len(records) - 1,
                          "loss": records[-1]["loss"],
                          "cos": {g: {k: v["cosine"] for k, v in p.items()}
                                  for g, p in pair.items()}}), flush=True)
        del z_clean, q, qv, zi, read, hidden, logits, losses, grads

    summary = {}
    for group_name in group_params:
        summary[group_name] = {}
        for key in ("pr__recon", "pr__cross_ce", "recon__cross_ce"):
            values = [r["groups"][group_name][key]["cosine"]
                      for r in records
                      if r["groups"][group_name][key]["cosine"] is not None]
            projections = [r["groups"][group_name][key]["pr_on_reference"]
                           for r in records
                           if key.startswith("pr__") and
                           r["groups"][group_name][key]["pr_on_reference"] and
                           r["groups"][group_name][key]["pr_on_reference"].get("status") == "OK"]
            summary[group_name][key] = {
                "n": len(values),
                "cosine_mean": statistics.fmean(values) if values else None,
                "cosine_median": statistics.median(values) if values else None,
                "cosine_min": min(values) if values else None,
                "cosine_max": max(values) if values else None,
                "negative_count": sum(x < 0 for x in values),
                "projection_coefficient_median": statistics.median([
                    x["coefficient"] for x in projections]) if projections else None,
                "projection_sq_fraction_median": statistics.median([
                    x["projection_sq_over_a_sq"] for x in projections]) if projections else None,
            }

    out = {
        "schema": "c159_spectral_task_gradient_conflict_v1",
        "ckpt": str(Path(a.ckpt).resolve()), "step": blob.get("step"),
        "data_seed": a.data_seed, "samples": len(records),
        "scope": "C66-LIF fixed train sequences; eval mode; B=1; image source detached; no optimizer/EMA/M-bar write",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "summary": summary, "records": records,
        "boundary": "Local gradient cosine/projection is not Adam direction, update causality, alignment, generalization or a universal conflict theorem.",
    }
    Path(a.output).write_text(json.dumps(out, indent=2) + "\n")
    print("WROTE", a.output)


if __name__ == "__main__":
    main()
