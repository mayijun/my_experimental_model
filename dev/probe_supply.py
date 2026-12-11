#!/usr/bin/env python3
"""Read-only layer supply/transmission audit for any checkpoint and paired data.

Usage:
  PYTHONPATH=. python dev/probe_supply.py CKPT MANIFEST --samples 32 \
      --split eval --output /tmp/supply.json

Two sample units are always kept separate:
- token rows: valid positions, including within-sequence variation;
- sequence rows: one masked mean per paired image/text sequence.

Transmission uses paired rows only.  It is a finite-sample linear association
proxy, not a full Jacobian, nonlinear-information or semantic-causality test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from inference.run import load_checkpoint  # noqa: E402
from model.encoder import masked_token_mean  # noqa: E402
try:  # isolated remote staging directory
    from common.stats import (  # noqa: E402
        crossfit_transmission, representation_geometry,
    )
except ImportError:  # repository checkout: dev.common.stats
    from dev.common.stats import (  # noqa: E402
        crossfit_transmission, representation_geometry,
    )

LAYERS = ("teacher_raw", "embed", "frontend", "frontend_norm", "head", "core",
          "pooled", "contrast", "contrast_norm")


def _json(x):
    if isinstance(x, dict):
        return {str(k): _json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json(v) for v in x]
    if isinstance(x, float) and not torch.isfinite(torch.tensor(x)):
        return None
    return x


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("manifest")
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--allow-repeat", action="store_true",
                   help="allow repeated stream epochs; default stops at first content repeat")
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--shuffle-buffer", type=int, default=0)
    p.add_argument("--split", choices=["eval", "train"], default="eval")
    p.add_argument("--ridge", type=float, default=1e-2)
    p.add_argument("--gamma", type=float, default=9.0)
    p.add_argument("--permutations", type=int, default=2)
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--modes", type=int, default=8)
    p.add_argument("--output", required=True)
    p.add_argument("--step", type=int, default=None,
                   help="optional checkpoint step for report traceability")
    p.add_argument("--repo-root", default="", help="remote staging root when script is outside dev/")
    args = p.parse_args(argv)
    if args.repo_root:
        # Keep the staged probe package first; the repository supplies model
        # and data modules but not necessarily this workspace's new helpers.
        sys.path.append(os.path.abspath(args.repo_root))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("this checkpoint probe currently requires CUDA")
    model, cfg, tokenizer = load_checkpoint(args.ckpt, device)
    model.eval()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if not manifest.get(args.split):
        raise SystemExit(f"manifest has no non-empty split={args.split}")
    gen = mixture_iterator(
        manifest[args.split], tokenizer, tokenizer.pad_id, cfg.text_len,
        cfg.image_size, seed=args.seed, shuffle_buffer=args.shuffle_buffer,
        include_source=False, augment=False)
    for _ in range(args.skip):
        next(gen)

    caps = {}
    handles = []

    def capture(modality, layer):
        def hook(_module, _inputs, output):
            value = output
            if hasattr(value, "last_hidden_state"):
                value = value.last_hidden_state
            if hasattr(value, "hidden_states") and not torch.is_tensor(value):
                value = value.hidden_states[-1]
            if isinstance(value, (tuple, list)):
                value = value[0]
            if not torch.is_tensor(value):
                raise RuntimeError(f"cannot capture {modality}.{layer}: {type(value)}")
            caps[(modality, layer)] = value.detach()
        return hook

    for modality, enc in (("image", model.image_online), ("text", model.text_online)):
        # patch_embed output is the frozen-teacher + trainable connector token
        # sequence (for SigLIP); for patch models it includes the trainable embed.
        handles.append(enc.patch_embed.register_forward_hook(capture(modality, "embed")))
        teacher = getattr(enc.patch_embed, "vision", None) or getattr(
            enc.patch_embed, "text", None)
        if teacher is not None:
            handles.append(teacher.register_forward_hook(
                capture(modality, "teacher_raw")))
        handles.append(enc.frontend.register_forward_hook(capture(modality, "frontend")))
        handles.append(enc.frontend.norm.register_forward_hook(
            capture(modality, "frontend_norm")))
        for index, block in enumerate(enc.frontend.blocks):
            handles.append(block.register_forward_hook(
                capture(modality, f"frontend_block{index}")))
        handles.append(enc.head.register_forward_hook(capture(modality, "head")))

    observed_layers = set(LAYERS)
    # Populate block names before the first forward from module structure.
    for modality, enc in (("image", model.image_online), ("text", model.text_online)):
        if (getattr(enc.patch_embed, "vision", None) is not None
                or getattr(enc.patch_embed, "text", None) is not None):
            observed_layers.add("teacher_raw")
        observed_layers.add("frontend_norm")
        observed_layers.update(f"frontend_block{i}" for i in range(len(enc.frontend.blocks)))
    rows = {(m, layer): [] for m in ("image", "text") for layer in observed_layers}
    valid_rows = {"image": [], "text": []}
    skipped = 0
    seen = set()
    duplicate_stops = 0
    stop_reason = "requested_samples_reached"
    input_dtype = next(model.image_online.parameters()).dtype
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for index in range(int(args.samples)):
                img, ids = next(gen)
                content_key = (
                    hashlib.sha256(img.detach().cpu().numpy().tobytes()).hexdigest(),
                    hashlib.sha256(torch.as_tensor(ids).cpu().numpy().tobytes()).hexdigest(),
                )
                if content_key in seen and not args.allow_repeat:
                    stop_reason = "first_content_repeat_epoch_end"
                    duplicate_stops = 1
                    break
                seen.add(content_key)
                img = img.unsqueeze(0).to(device=device, dtype=input_dtype)
                ids = torch.as_tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
                valid_t = ids != tokenizer.pad_id
                if int(valid_t.sum()) < 2:
                    skipped += 1
                    continue
                caps.clear()
                z_i, valid_i = model.image_online(img)
                z_t, valid_t = model.text_online(ids, pad_id=tokenizer.pad_id)
                # Frozen teacher raw hidden states are optional; do not require
                # them for patch frontends.  The connector output is always kept.
                for modality, z, valid in (
                        ("image", z_i, valid_i), ("text", z_t, valid_t)):
                    valid_rows[modality].append(valid[0].detach().cpu())
                    rows[(modality, "core")].append(z[0].float().cpu())
                    pooled = masked_token_mean(z.float(), valid)[0].cpu()
                    rows[(modality, "pooled")].append(pooled)
                    if model.sample_contrast is not None:
                        projected = model.sample_contrast.project(
                            pooled.to(next(model.sample_contrast.parameters()).dtype),
                            modality)
                        rows[(modality, "contrast")].append(
                            projected[0].float().cpu())
                        rows[(modality, "contrast_norm")].append(
                            torch.nn.functional.normalize(
                                projected.float(), dim=-1)[0].cpu())
                    for layer, x_b in caps.items():
                        if layer[0] != modality:
                            continue
                        x = x_b.float()
                        if x.ndim != 3 or x.shape[1] != valid.shape[1]:
                            raise RuntimeError(
                                f"{modality}.{layer} has shape {tuple(x.shape)}, "
                                f"expected token length {valid.shape[1]}")
                        rows[(modality, layer[1])].append(x[0].cpu())
    finally:
        for handle in handles:
            handle.remove()

    config_keys = (
        "token_spectral_weight", "token_spectral", "spectral_reg",
        "escape_loss_weight", "higher_order_weight", "token_trace_norm_weight",
        "token_corr_weight", "token_within_weight", "sample_contrast_weight",
        "sample_anticollapse_weight", "sample_window_weight",
        "sample_contrast_proj_dim", "sample_contrast_head_kind",
        "sample_contrast_key_source", "token_center_anchor_weight",
        "token_frontend_center_anchor_weight", "gram_anchor_weight",
        "paired_hsic_weight", "paired_contrast_weight", "cross_weight",
        "cross_txt_weight", "native_pool_distill_weight",
        "native_pool_residual_weight", "dim", "hidden_dim", "frontend_depth",
        "core_depth", "share_trunk",
    )
    report = {
        "kind": "layer_supply_transmission_readonly",
        "checkpoint_step": args.step,
        "loss_config": {key: getattr(cfg, key) for key in config_keys
                        if hasattr(cfg, key)},
        "ckpt": args.ckpt,
        "manifest": args.manifest,
        "split": args.split,
        "samples_requested": args.samples,
        "samples_used": len(rows[("image", "core")]),
        "samples_skipped_short_text": skipped,
        "unique_content_pairs_seen": len(seen),
        "repeat_stop_count": duplicate_stops,
        "stop_reason": stop_reason,
        "allow_repeat": bool(args.allow_repeat),
        "skip": args.skip,
        "seed": args.seed,
        "augment": False,
        "ridge": args.ridge,
        "gamma": args.gamma,
        "scope": {
            "token_rows": "all valid positions; includes within-sequence variation; N is not independent samples",
            "sequence_rows": "one masked mean per sequence; G sequences imply rank <= G-1",
            "transmission": "paired finite-sample ridge-linear association; not full Jacobian or nonlinear information",
            "teacher": "teacher_raw is the frozen tower last_hidden_state when available; embed includes the trainable connector after it",
        },
        "layers": {},
        "transmission": {},
    }

    # Keep one global row matrix per layer.  Sequential B=1 inputs are already
    # detached; concatenation gives a single finite window, not a running EMA.
    matrices = {}
    for modality in ("image", "text"):
        for layer in sorted(observed_layers):
            values = rows.get((modality, layer), [])
            if not values:
                continue
            if layer in ("pooled", "contrast", "contrast_norm"):
                seq = torch.stack(values, dim=0).double()  # [G,d]
                tok = None
            else:
                # Each B=1 item may have a different padded text length.  Pack
                # valid rows independently and pool each sequence with its own
                # mask; never concatenate [G,L,d] with a flattened [G*L] mask.
                masks = valid_rows[modality]
                keep_tokens = layer in {
                    "teacher_raw", "embed", "frontend", "frontend_norm", "head", "core"}
                tok = torch.cat([
                    v[torch.as_tensor(m, dtype=torch.bool)]
                    for v, m in zip(values, masks)
                ], dim=0).double() if keep_tokens else None
                seq = torch.stack([
                    v[torch.as_tensor(m, dtype=torch.bool)].double().mean(dim=0)
                    for v, m in zip(values, masks)
                ], dim=0)
            if tok is not None:
                matrices[(modality, layer, "token")] = tok
                report["layers"][f"{modality}:{layer}:token"] = representation_geometry(
                    tok, gamma=args.gamma)
            matrices[(modality, layer, "sequence")] = seq
            report["layers"][f"{modality}:{layer}:sequence"] = representation_geometry(
                seq, gamma=args.gamma)

    # Adjacent supply -> endpoint transmission at both units.  For token rows
    # positions are aligned only when lengths and masks match across adjacent
    # layers; they do here because the hooks preserve sequence length.
    interface_pairs = {
        ("teacher_raw", "embed"), ("embed", "frontend"),
        ("frontend", "head"), ("head", "core"), ("frontend", "core"),
        ("pooled", "contrast"), ("pooled", "contrast_norm"),
    }
    for modality in ("image", "text"):
        layers = sorted({layer for m, layer, unit in matrices if m == modality})
        pairs = set(interface_pairs)
        blocks = sorted(
            (x for x in layers if re.fullmatch(r"frontend_block\d+", x)),
            key=lambda x: int(x.rsplit("block", 1)[1]))
        for lower, upper in zip(blocks, blocks[1:]):
            pairs.add((lower, upper))
        if blocks:
            pairs.add(("embed", blocks[0]))
            pairs.add((blocks[-1], "frontend_norm"))
            pairs.add(("frontend_norm", "head"))
        for lower, upper in pairs:
            h = matrices.get((modality, lower, "sequence"))
            z = matrices.get((modality, upper, "sequence"))
            if h is None or z is None or h.shape[0] != z.shape[0]:
                continue
            result = crossfit_transmission(
                h, z, folds=args.folds, ridge=args.ridge, gamma=args.gamma,
                modes=args.modes, permutations=args.permutations)
            report["transmission"][f"{modality}:{lower}->{upper}:sequence"] = result
    # Paired cross-modal association.  Token rows are only comparable when
    # image/text token counts coincide, so only sequence means are reported.
    for lower in ("teacher_raw", "embed", "frontend_norm", "head", "core",
                  "pooled", "contrast", "contrast_norm"):
        hi = matrices.get(("image", lower, "sequence"))
        zt = matrices.get(("text", lower, "sequence"))
        if hi is not None and zt is not None and hi.shape[0] == zt.shape[0]:
            report["transmission"][f"image↔text:{lower}:sequence"] = \
                crossfit_transmission(
                    hi, zt, folds=args.folds, ridge=args.ridge, gamma=args.gamma,
                    modes=args.modes, permutations=args.permutations)

    # Compact console summary; full singular values live in JSON.
    print(f"samples={report['samples_used']} skipped={skipped} "
          f"stop={stop_reason} unique_pairs={len(seen)}")
    for key, value in report["layers"].items():
        if key.endswith(":sequence") and value.get("valid"):
            print(f"{key:46s} Fexc={value['score']:.4f} "
                  f"varfrac={value['sample_energy_fraction']:.4f} "
                  f"PR={value.get('participation_ratio'):.2f} "
                  f"rank99={value.get('rank99')}")
    print("-- transmission (sequence) --")
    for key, value in report["transmission"].items():
        if key.endswith(":sequence") and value.get("valid"):
            null = value.get("permuted_score_mean")
            print(f"{key:48s} Ftr={value['score']:.4f} perm={null}")
    Path(args.output).write_text(
        json.dumps(_json(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
