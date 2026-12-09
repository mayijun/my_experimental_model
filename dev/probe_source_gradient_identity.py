#!/usr/bin/env python3
"""C97/C120: source-swap sensitivity of cross-modal reconstruction gradients.

For text CE, one fixed text query, target set and context encoding is evaluated
under own image Z, another image Z and zero attention.  With
``--objective image_mse``, one fixed all-mask image query and target image is
evaluated under own/other TEXT source Z and zero ``img_from_txt`` attention.
Source Z blocks are detached by default; ``--detach-source 0`` retains the
source encoder graph.  No optimizer step, EMA/M-bar update or checkpoint write.

Metrics are sensitivity diagnostics, not pairing accuracy, InfoNCE gradients,
semantic correctness or a counterfactual training update.

Usage:
  python dev/probe_source_gradient_identity.py CKPT MANIFEST \
    --split eval --samples 16 --all-mask-query --output out.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob, text_content_mask  # noqa: E402
from training.losses import text_reconstruction_loss  # noqa: E402
from training.losses import block_mask_patches, mask_patches  # noqa: E402
from model.image_recon import image_reconstruction_mse  # noqa: E402


def cosine(a: torch.Tensor, b: torch.Tensor) -> float | None:
    if a is None or b is None:
        return None
    na, nb = float(a.norm()), float(b.norm())
    if na == 0.0 or nb == 0.0:
        return None
    return float(F.cosine_similarity(a, b, dim=0))


def pair_metrics(g_own: torch.Tensor | None, g_other: torch.Tensor | None,
                 g_zero: torch.Tensor | None, eps: float = 1e-12) -> dict:
    """Finite-vector diagnostics; all inputs are flattened fp32 CPU vectors."""
    if g_own is None or g_other is None:
        return {"available": False}
    d = g_own - g_other
    common = 0.5 * (g_own + g_other)
    no = float(g_own.norm())
    na = float(g_other.norm())
    nd = float(d.norm())
    nc = float(common.norm())
    out = {
        "available": True,
        "own_norm": no,
        "other_norm": na,
        "swap_diff_norm": nd,
        "common_norm": nc,
        "swap_relative_to_mean_norm": nd / max(eps, 0.5 * (no + na)),
        "swap_over_common": nd / max(eps, nc),
        "own_other_cos": cosine(g_own, g_other),
        "swap_common_cos": cosine(d, common),
        # Normalized by the two gradient energies; this ratio lies in [0, 2]
        # and is not a bounded fraction of variance explained.
        "swap_energy_fraction_of_two": (nd * nd / max(eps, no * no + na * na)),
        "zero_available": g_zero is not None,
    }
    if g_zero is not None:
        u = g_own - g_zero
        nu = float(u.norm())
        out.update({
            "zero_norm": float(g_zero.norm()),
            "general_source_diff_norm": nu,
            "swap_over_general_source": nd / max(eps, nu),
            "own_zero_cos": cosine(g_own, g_zero),
        })
    return out


def direction_metrics(ce_own: torch.Tensor | None,
                      ce_other: torch.Tensor | None,
                      score_own: torch.Tensor | None,
                      score_other: torch.Tensor | None) -> dict:
    """First-order change of M_S=S_own-S_other under CE-descent directions.

    S is the mean correct-token logit over CE positions.  Positive
    ce_diff_direction_score_change means the synthetic direction -grad(M_CE)
    increases M_S to first order.  This is not a candidate-margin guarantee.
    """
    if any(v is None for v in (ce_own, ce_other, score_own, score_other)):
        return {"available": False}
    dce = ce_own - ce_other
    ds = score_own - score_other
    # Mean CE = mean logsumexp - mean target logit = A-S.  Keep the
    # normalizer gradient separate: -d_CE contains +d_S mechanically.
    normalizer_own = ce_own + score_own
    normalizer_other = ce_other + score_other
    da = normalizer_own - normalizer_other
    minus_dce = -dce
    out = {
        "available": True,
        "score_own_norm": float(score_own.norm()),
        "score_other_norm": float(score_other.norm()),
        "score_diff_norm": float(ds.norm()),
        "ce_diff_score_dot": float(dce @ ds),
        "minus_ce_diff_direction_score_change": float(minus_dce @ ds),
        "minus_ce_diff_score_cos": cosine(minus_dce, ds),
        "minus_own_ce_update_score_change": float((-ce_own) @ ds),
        "minus_own_ce_update_score_cos": cosine(-ce_own, ds),
        "minus_other_ce_update_score_change": float((-ce_other) @ ds),
        "minus_other_ce_update_score_cos": cosine(-ce_other, ds),
        "ce_diff_score_cos": cosine(dce, ds),
        "normalizer_diff_norm": float(da.norm()),
        "minus_normalizer_diff_direction_score_change": float((-da) @ ds),
        "minus_normalizer_diff_score_cos": cosine(-da, ds),
        "score_diff_squared_norm": float(ds @ ds),
        "identity_minus_dce_dot_ds": float((-dce) @ ds),
        "identity_normalizer_plus_score": float((-da) @ ds + ds @ ds),
    }
    return out


def flatten_group_gradients(rows, grads, pindex, name: str) -> torch.Tensor | None:
    """Flatten a parameter group, replacing unused coordinates with exact 0."""
    pieces = []
    for _, p in rows:
        g = grads[name][pindex[id(p)]]
        if g is None:
            g = torch.zeros_like(p)
        pieces.append(g.detach().float().reshape(-1).cpu())
    return torch.cat(pieces) if pieces else None


def accumulate_vectors(accum: dict, vectors: dict) -> dict:
    """Add detached fp32 CPU vectors across independent B=1 microbatches."""
    for name, value in vectors.items():
        if value is None:
            continue
        if accum.get(name) is None:
            accum[name] = value.clone()
        else:
            accum[name].add_(value)
    return accum


def averaged_vectors(accum: dict, count: int) -> dict:
    """Training uses micro_loss/g, so accumulated gradients are divided by g."""
    if count < 1:
        raise ValueError("window count must be positive")
    return {name: (accum.get(name) / float(count)
                   if accum.get(name) is not None else None)
            for name in ("own", "other", "zero")}


def difference_retention(sum_own: torch.Tensor | None,
                         sum_other: torch.Tensor | None,
                         sample_diff_norms: list[float],
                         eps: float = 1e-12) -> float | None:
    """||sum d_i|| / sum ||d_i||; 1 means aligned differences, 0 full cancellation."""
    denominator = float(sum(sample_diff_norms))
    if (sum_own is None or sum_other is None or denominator <= eps):
        return None
    numerator = float((sum_own - sum_other).norm())
    return numerator / max(eps, denominator)


def parameter_groups(model) -> dict[str, list]:
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    unique, seen = [], set()
    for n, p in params:
        if id(p) not in seen:
            seen.add(id(p))
            unique.append((n, p))

    def take(prefixes):
        return [(n, p) for n, p in unique if n.startswith(prefixes)]

    groups = {
        "all_trainable": unique,
        "txt_from_img_reader": take(("txt_from_img.",)),
        "img_from_txt_reader": take(("img_from_txt.",)),
        "image_decoder": take(("image_decoder.",)),
        "text_decoder": take(("text_decoder.",)),
        "text_online_head": take(("text_online.head.",)),
        "text_online_core": take(("text_online.core.", "text_online.trunk.")),
        "shared_online": take(("shared_online.",)),
        "image_online_head": take(("image_online.head.",)),
        "image_online_core": take(("image_online.core.", "image_online.trunk.")),
    }
    # Do not let the all_trainable aggregate absorb the residual group.
    matched = set()
    for group_name, rows in groups.items():
        if group_name not in ("all_trainable", "other_trainable"):
            matched.update(n for n, _ in rows)
    rest = [(n, p) for n, p in unique if n not in matched]
    groups["other_trainable"] = rest
    return groups


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--split", choices=["eval", "train"], default="eval")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--mask-seed", type=int, default=9700)
    ap.add_argument("--all-mask-query", action="store_true")
    ap.add_argument("--decoder-valid", action="store_true",
                    help="pass target valid to decoder; default historical no-valid path")
    ap.add_argument("--detach-source", type=int, default=1,
                    help="1=no source-encoder gradient (default); 0 retains source graph")
    ap.add_argument("--source-kind", choices=["image", "text_oracle"], default="image",
                    help="text_oracle uses clean text Z including answers; diagnostic upper bound only")
    ap.add_argument("--objective", choices=("text_ce", "image_mse"), default="text_ce",
                    help="text CE (original C97) or image reconstruction MSE (C119)")
    ap.add_argument("--image-query", choices=("all_mask", "random_mask"), default="all_mask")
    ap.add_argument("--image-mask-ratio", type=float, default=0.5)
    ap.add_argument("--window", type=int, default=1,
                    help="number of valid B=1 microbatches per accumulated diagnostic window")
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("this 0.3B gradient probe requires CUDA")
    if args.samples < 1:
        raise SystemExit("samples must be positive")
    if args.window < 1:
        raise SystemExit("window must be positive")
    if args.samples % args.window:
        raise SystemExit("samples must be divisible by window for complete windows")

    device = torch.device("cuda")
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=False)
    model.to(dtype=torch.bfloat16).eval()
    pad_id, mask_id = tok.pad_id, tok.mask_id
    manifest = json.loads(Path(args.manifest).read_text())
    if not manifest.get(args.split):
        raise SystemExit(f"manifest has no {args.split} specs")
    gen = mixture_iterator(manifest[args.split], tok, pad_id, cfg.text_len, cfg.image_size,
                           seed=args.seed, shuffle_buffer=0,
                           include_source=True, augment=False)
    for _ in range(args.skip):
        next(gen)

    groups = parameter_groups(model)
    all_params = [p for _, p in groups["all_trainable"]]
    pindex = {id(p): i for i, p in enumerate(all_params)}
    records = []
    windows = []
    # Each entry owns its CPU vectors; no GPU autograd graph survives a sample.
    window_accum = {group: {} for group in groups}
    score_window_accum = {group: {} for group in groups}
    window_diff_norms = {group: [] for group in groups}
    window_indices = []
    input_dtype = next(model.image_online.parameters()).dtype

    for index in range(args.samples):
        torch.manual_seed(args.mask_seed + index)
        torch.cuda.manual_seed_all(args.mask_seed + index)
        img, ids, source = next(gen)
        other_img, other_ids, other_source = next(gen)
        if torch.as_tensor(ids).ndim != 1 or torch.as_tensor(other_ids).ndim != 1:
            raise RuntimeError("unexpected text sample contract; expected 1D token id lists")
        img = img.unsqueeze(0).to(device=device, dtype=input_dtype)
        other_img = other_img.unsqueeze(0).to(device=device, dtype=input_dtype)
        ids = torch.as_tensor(ids).unsqueeze(0).to(device)
        other_ids = torch.as_tensor(other_ids).unsqueeze(0).to(device)
        valid = ids != pad_id
        content = text_content_mask(ids, tok, pad_id)
        qpos = content.to(torch.long).cumsum(1) - 1
        replaced = content & ((qpos[0] % 2 == 1)) & (content.sum() >= 4)
        if args.objective == "text_ce" and int(replaced.sum()) == 0:
            continue
        masked = ids.clone()
        masked[replaced] = mask_id
        if args.all_mask_query:
            masked[valid] = mask_id

        image_query = None
        image_query_valid = None
        image_mask = None
        if args.objective == "image_mse":
            if args.image_query == "all_mask":
                image_mask = torch.ones(1, cfg.n_patches, dtype=torch.bool, device=device)
            else:
                image_mask = mask_patches(
                    1, cfg.n_patches, args.image_mask_ratio, device)
            image_query, image_query_valid = model.image_online(img, mask=image_mask)

        # Image tokens have a fixed patch grid; other-source changes do not also
        # change source length, though image statistics/scene remain confounds.
        context = (model.text_online(masked, pad_id=pad_id)[0]
                   if args.objective == "text_ce" else None)

        def encode_source(image, text_ids=None):
            if args.objective == "image_mse":
                if args.detach_source:
                    with torch.no_grad():
                        z, v = model.text_online(text_ids, pad_id=pad_id)
                    return z.detach(), v
                return model.text_online(text_ids, pad_id=pad_id)
            if args.detach_source:
                with torch.no_grad():
                    z, v = model.image_online(image)
                return z.detach(), v
            z, v = model.image_online(image)
            return z, v

        if args.objective == "image_mse":
            own_z, own_v = encode_source(None, ids)
            other_z, other_v = encode_source(None, other_ids)
        elif args.source_kind == "text_oracle":
            # Deliberate answer-leaking oracle: own/other clean text states.
            # Never use this path as a trainable cross-modal objective.
            with torch.no_grad():
                own_z, own_v = model.text_online(ids, pad_id=pad_id)
                other_z, other_v = model.text_online(other_ids, pad_id=pad_id)
            own_z, other_z = own_z.detach(), other_z.detach()
        else:
            own_z, own_v = encode_source(img)
            other_z, other_v = encode_source(other_img)

        def conditional(source_z, source_valid, zero=False):
            if args.objective == "image_mse":
                q_len = image_query.size(1)
                if zero:
                    with mock.patch.object(
                            model.img_from_txt, "_attend",
                            return_value=source_z.new_zeros(1, q_len, cfg.dim)):
                        read = model.img_from_txt(
                            image_query, source_z, q_valid=image_query_valid,
                            source_valid=source_valid)
                else:
                    read = model.img_from_txt(
                        image_query, source_z, q_valid=image_query_valid,
                        source_valid=source_valid)
                pred = model.image_decoder(read, valid=image_query_valid)
                loss = image_reconstruction_mse(cfg, pred, img)
                return loss, None
            if zero:
                with mock.patch.object(
                        model.txt_from_img, "_attend",
                        return_value=source_z.new_zeros(1, valid.size(1), cfg.dim)):
                    read = model.txt_from_img(context, source_z, q_valid=valid,
                                              source_valid=source_valid)
            else:
                read = model.txt_from_img(context, source_z, q_valid=valid,
                                          source_valid=source_valid)
            _loss, logits, ce_valid = text_reconstruction_loss(
                model.text_decoder, read, ids, pad_id, source_is_text=False,
                valid=valid if args.decoder_valid else None, loss_valid=replaced)
            logits_fp32 = logits.float()
            loss = F.cross_entropy(logits_fp32, ids[ce_valid])
            target_score = logits_fp32.gather(
                1, ids[ce_valid].unsqueeze(1)).mean()
            return loss, target_score

        conditional_outputs = {
            "own": conditional(own_z, own_v),
            "other": conditional(other_z, other_v),
            "zero": conditional(own_z, own_v, zero=True),
        }
        losses = {k: v[0] for k, v in conditional_outputs.items()}
        target_scores = {k: v[1] for k, v in conditional_outputs.items()}
        grads = {}
        score_grads = {}
        for name, loss in losses.items():
            gs = torch.autograd.grad(loss, all_params, retain_graph=True,
                                     allow_unused=True)
            grads[name] = gs
            # The target score shares the CE graph but is a different scalar;
            # image MSE has no target-logit score and skips this second pass.
            if args.objective == "text_ce":
                score_grads[name] = torch.autograd.grad(
                    target_scores[name], all_params, retain_graph=True,
                    allow_unused=True)

        group_stats = {}
        group_vectors = {}
        for group, rows in groups.items():
            vectors = {
                name: flatten_group_gradients(rows, grads, pindex, name)
                for name in ("own", "other", "zero")
            }
            score_vectors = ({
                name: flatten_group_gradients(rows, score_grads, pindex, name)
                for name in ("own", "other")
            } if args.objective == "text_ce" else {})
            group_vectors[group] = vectors
            group_stats[group] = pair_metrics(vectors["own"], vectors["other"],
                                              vectors["zero"])
            if args.objective == "text_ce":
                group_stats[group]["target_score_direction"] = direction_metrics(
                    vectors["own"], vectors["other"],
                    score_vectors["own"], score_vectors["other"])
            accumulate_vectors(window_accum[group], vectors)
            accumulate_vectors(score_window_accum[group], score_vectors)
            if group_stats[group].get("available"):
                window_diff_norms[group].append(
                    group_stats[group]["swap_diff_norm"])
        window_indices.append(index)
        record = {
            "index": index, "source": source, "other_source": other_source,
            "n_text_valid": int(valid.sum()),
            "n_ce": int(replaced.sum()) if args.objective == "text_ce" else None,
            "objective": args.objective,
            "image_query": args.image_query if args.objective == "image_mse" else None,
            "image_mask_changed": (int(image_mask.sum().detach().cpu())
                                    if image_mask is not None else None),
            "losses": {k: float(v.detach()) for k, v in losses.items()},
            "ce": ({k: float(v.detach()) for k, v in losses.items()}
                    if args.objective == "text_ce" else None),
            "mse": ({k: float(v.detach()) for k, v in losses.items()}
                     if args.objective == "image_mse" else None),
            "target_score": ({k: float(v.detach()) for k, v in target_scores.items()}
                             if args.objective == "text_ce" else None),
            "target_score_other_minus_own": (float(
                target_scores["other"].detach() - target_scores["own"].detach())
                if args.objective == "text_ce" else None),
            "delta_other_minus_own": float(losses["other"].detach() - losses["own"].detach()),
            "delta_zero_minus_own": float(losses["zero"].detach() - losses["own"].detach()),
            "groups": group_stats,
        }
        records.append(record)
        core = group_stats["all_trainable"]
        print(json.dumps({"index": index, "losses": record["losses"],
                          "swap_relative": core.get("swap_relative_to_mean_norm"),
                          "swap_over_general": core.get("swap_over_general_source"),
                          "own_other_cos": core.get("own_other_cos")}), flush=True)
        del grads, score_grads, losses, target_scores, context, own_z, other_z, group_vectors

        if len(window_indices) == args.window:
            count = len(window_indices)
            window_stats = {}
            for group in groups:
                averaged = averaged_vectors(window_accum[group], count)
                stats = pair_metrics(averaged["own"], averaged["other"],
                                     averaged["zero"])
                stats["difference_retention"] = difference_retention(
                    window_accum[group].get("own"),
                    window_accum[group].get("other"),
                    window_diff_norms[group])
                stats["sample_diff_norm_sum"] = float(
                    sum(window_diff_norms[group]))
                if args.objective == "text_ce":
                    score_averaged = averaged_vectors(score_window_accum[group], count)
                    stats["target_score_direction"] = direction_metrics(
                        averaged["own"], averaged["other"],
                        score_averaged["own"], score_averaged["other"])
                stats["microbatch_count"] = count
                window_stats[group] = stats
            windows.append({
                "window": len(windows),
                "indices": list(window_indices),
                "microbatch_count": count,
                "gradient_scale": 1.0 / count,
                "groups": window_stats,
            })
            print(json.dumps({"window": len(windows) - 1,
                              "indices": list(window_indices),
                              "swap_relative": window_stats["all_trainable"].get(
                                  "swap_relative_to_mean_norm"),
                              "difference_retention": window_stats["all_trainable"].get(
                                  "difference_retention")}), flush=True)
            window_accum = {group: {} for group in groups}
            score_window_accum = {group: {} for group in groups}
            window_diff_norms = {group: [] for group in groups}
            window_indices = []

    result = {
        "schema": "c98_accumulated_source_gradient_v1",
        "ckpt": args.ckpt, "step": blob.get("step"),
        "split": args.split, "seed": args.seed, "skip": args.skip,
        "mask_seed": args.mask_seed, "all_mask_query": args.all_mask_query,
        "objective": args.objective, "image_query": args.image_query,
        "image_mask_ratio": args.image_mask_ratio,
        "image_recon_reduction": getattr(cfg, "image_recon_reduction", "pixel_mean"),
        "rgb_normalization": getattr(cfg, "rgb_normalization", "none"),
        "decoder_valid": args.decoder_valid, "detach_source": bool(args.detach_source),
        "source_kind": args.source_kind,
        "samples_requested": args.samples, "samples_used": len(records),
        "window": args.window,
        "window_semantics": (
            "windows close after exactly window valid B=1 samples; each scalar is "
            "microbatch mean CE, and vectors use the same 1/window linear scaling as "
            "micro_loss/window.backward(); separate autograd.grad outputs are cast to "
            "fp32 CPU before summation, so this is not a bitwise reproduction of bf16 "
            "parameter-grad accumulation or the full training loss; no optimizer step"),
        "completed_windows": len(windows),
        "incomplete_window_indices": list(window_indices),
        "weight_semantics": "unweighted fp32 CE gradient; PAC/cross weights multiply norms but cancel ratios",
        "boundary": "source-swap sensitivity is not pairing accuracy or semantic identity; other is the next sequential sample and is not an audited hard negative; accumulation is not Adam update or M-bar statistics",
        "records": records,
        "windows": windows,
    }
    Path(args.output).write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
