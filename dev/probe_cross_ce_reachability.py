#!/usr/bin/env python3
"""C163: fixed-pair all-mask cross-modal CE reachability/source dependence.

Trains ONLY text_online.head + trainable shared-core params for 20 B=1/g=4
updates on eight fixed Flickr pairs.  Reader, image encoder and text decoder
stay frozen.  Training CE uses the production replaced-token target generated
by the same mask_text distribution; evaluation uses odd-content CE matrices
compatible with C155/C158.

Source counterfactuals (clean/shuffle/zero) are diagnostic only.  shuffle uses
an explicit permutation of the eight loaded image sources; zero sets all source
valid bits false, exercising reader's safe zero-output branch.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob, text_content_mask  # noqa: E402
from dev.probe_fixed_pair_fit import summarize_ce_matrix  # noqa: E402
from dev.probe_loss_update_attribution import _param_groups  # noqa: E402
from training.losses import mask_text, maybe_autocast  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--fit-samples", type=int, default=8)
    ap.add_argument("--heldout-samples", type=int, default=4)
    ap.add_argument("--heldout-skip", type=int, default=32)
    ap.add_argument("--data-seed", type=int, default=42)
    ap.add_argument("--mask-ratio", type=float, default=0.15)
    ap.add_argument("--updates", type=int, default=20)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--ce-weight", type=float, default=0.1)
    ap.add_argument("--text-head-lr", type=float, default=6e-4)
    ap.add_argument("--shared-lr", type=float, default=2e-4)
    ap.add_argument("--train-reader", action="store_true",
                    help="C164: additionally train model.txt_from_img at reader-lr")
    ap.add_argument("--reader-lr", type=float, default=2e-4)
    ap.add_argument("--train-decoder", action="store_true",
                    help="C165: additionally train model.text_decoder (including head)")
    ap.add_argument("--decoder-lr", type=float, default=6e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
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

    def load(split, count, skip):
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
            pos = content.long().cumsum(1) - 1
            odd = content & (pos % 2 == 1) & (content.sum() >= 4)
            if int(odd.sum()) == 0:
                continue
            items.append({"image": img.unsqueeze(0).to(device, torch.bfloat16),
                          "ids": ids, "valid": valid, "odd": odd,
                          "source": str(source), "index": len(items)})
            if attempts > count * 30:
                raise RuntimeError("cannot collect requested items")
        return items

    fit = load("train", a.fit_samples, 0)
    heldout = load("eval", a.heldout_samples, a.heldout_skip)
    groups = _param_groups(model)
    selected = {}
    for name in ("text_head", "shared_core"):
        seen, params = set(), []
        for _name, p in groups[name]:
            if id(p) not in seen and p.requires_grad:
                seen.add(id(p)); params.append(p)
        selected[name] = params
    if a.train_reader:
        selected["reader"] = [p for p in model.txt_from_img.parameters()
                              if p.requires_grad]
    if a.train_decoder:
        selected["decoder"] = [p for p in model.text_decoder.parameters()
                               if p.requires_grad]
    params = [p for name in selected for p in selected[name]]
    for p in model.parameters():
        p.requires_grad_(False)
    for group in selected.values():
        for p in group:
            p.requires_grad_(True)
    param_groups = [
        {"params": selected["text_head"], "lr": a.text_head_lr},
        {"params": selected["shared_core"], "lr": a.shared_lr},
    ]
    if a.train_reader:
        param_groups.append({"params": selected["reader"], "lr": a.reader_lr})
    if a.train_decoder:
        param_groups.append({"params": selected["decoder"], "lr": a.decoder_lr})
    opt = torch.optim.AdamW(param_groups, weight_decay=a.weight_decay)
    initial_params = {
        name: [p.detach().float().cpu().clone() for p in group]
        for name, group in selected.items()
    }

    def parameter_drift():
        out = {}
        for name, group in selected.items():
            delta_sq = 0.0
            initial_sq = 0.0
            for p, before in zip(group, initial_params[name]):
                after = p.detach().float().cpu()
                delta_sq += float((after - before).square().sum())
                initial_sq += float(before.square().sum())
            out[name] = {"global_delta_l2": delta_sq ** 0.5,
                         "global_relative_l2": (delta_sq / max(initial_sq, 1e-12)) ** 0.5,
                         "parameters": sum(p.numel() for p in group)}
        return out

    def encode_images(items):
        for item in items:
            with torch.no_grad(), maybe_autocast(device):
                z, valid = model.image_online(item["image"])
            item["zi"] = z.detach()
            item["vi"] = valid

    def encode_queries(items, grad):
        context = torch.enable_grad() if grad else torch.no_grad()
        with context, maybe_autocast(device):
            for item in items:
                masked = item["ids"].masked_fill(item["valid"], mask_id)
                q, qv = model.text_online(masked, pad_id=pad_id)
                item["q"] = q
                item["qv"] = qv

    def cross_logits(query, source_z, source_v):
        with maybe_autocast(device):
            read = model.txt_from_img(
                query["q"], source_z, q_valid=query["qv"], source_valid=source_v)
            hidden = model.text_decoder(read, return_logits=False, valid=query["valid"])
            return model.text_decoder.head(hidden).float()

    encode_images(fit)
    encode_images(heldout)

    def source_for(query, source, mode, permutation=None):
        if mode == "clean":
            return source["zi"], source["vi"]
        if mode == "shuffle":
            j = permutation[query["index"]]
            other = fit[j] if source is query else source
            # Matrix evaluation passes explicit source items; permutation is
            # applied by caller constructing the source list.
            return other["zi"], other["vi"]
        if mode == "zero":
            return source["zi"], torch.zeros_like(source["vi"], dtype=torch.bool)
        raise ValueError(mode)

    @torch.no_grad()
    def evaluate_matrix(items):
        encode_queries(items, grad=False)
        n = len(items)
        ce = torch.zeros(n, n)
        for i, query in enumerate(items):
            for j, source in enumerate(items):
                logits = cross_logits(query, source["zi"], source["vi"])
                ce[i, j] = F.cross_entropy(logits[query["odd"]], query["ids"][query["odd"]])
        summary = summarize_ce_matrix(ce)
        summary["sources"] = [x["source"] for x in items]
        # Source counterfactuals for each own pair, with the same odd targets.
        own = []
        for item in items:
            row = {"index": item["index"]}
            for mode in ("clean", "zero"):
                zi, vi = source_for(item, item, mode)
                logits = cross_logits(item, zi, vi)
                row[mode + "_own_ce"] = float(F.cross_entropy(
                    logits[item["odd"]], item["ids"][item["odd"]]))
            own.append(row)
        summary["own_source_counterfactuals"] = own
        return summary

    trace = []
    initial_fit = evaluate_matrix(fit)
    initial_heldout = evaluate_matrix(heldout) if heldout else None
    print("INITIAL_FIT", json.dumps({k: initial_fit[k] for k in
          ("own_ce", "other_minus_own", "top1_fraction")}), flush=True)
    trace.append({"update": 0, "fit": {k: initial_fit[k] for k in
                 ("own_ce", "other_minus_own", "top1_fraction")}})
    cursor = 0
    for update in range(1, a.updates + 1):
        opt.zero_grad(set_to_none=True)
        losses = []
        empty_targets = 0
        for _ in range(a.accum):
            item = fit[cursor % len(fit)]; cursor += 1
            # Recompute query per microbatch so its graph is freed by backward.
            encode_queries([item], grad=True)
            txt_masked = mask_text(item["ids"], mask_id, a.mask_ratio, device,
                                   pad_id=pad_id)
            replaced = item["valid"] & (item["ids"] != txt_masked)
            logits = cross_logits(item, item["zi"], item["vi"])
            if int(replaced.sum()) == 0:
                # Match text_reconstruction_loss's connected exact-zero path.
                loss = logits.sum() * 0.0 + item["q"].sum() * 0.0
                empty_targets += 1
            else:
                loss = F.cross_entropy(logits[replaced], item["ids"][replaced])
            (a.ce_weight * loss / a.accum).backward()
            losses.append(float(loss.detach()))
        grad_norm = torch.nn.utils.clip_grad_norm_(params, a.grad_clip)
        if not torch.isfinite(grad_norm):
            raise RuntimeError("nonfinite grad norm")
        opt.step()
        row = {"update": update, "train_ce_mean": statistics.fmean(losses),
               "grad_norm": float(grad_norm),
               "empty_target_microbatches": empty_targets}
        if update % a.eval_every == 0 or update == a.updates:
            fit_eval = evaluate_matrix(fit)
            row["fit"] = {k: fit_eval[k] for k in
                          ("own_ce", "other_minus_own", "top1_fraction")}
            print("UPDATE", update, json.dumps(row), flush=True)
        trace.append(row)

    final_fit = evaluate_matrix(fit)
    final_heldout = evaluate_matrix(heldout) if heldout else None
    # Fixed derangement for fit source-shuffle diagnostic.
    perm = list(range(len(fit)))
    rng = random.Random(a.data_seed + 991)
    while True:
        rng.shuffle(perm)
        if all(perm[i] != i for i in range(len(fit))):
            break
    encode_queries(fit, grad=False)
    shuffle_rows = []
    with torch.no_grad():
        for i, query in enumerate(fit):
            source = fit[perm[i]]
            logits = cross_logits(query, source["zi"], source["vi"])
            shuffle_ce = F.cross_entropy(
                logits[query["odd"]], query["ids"][query["odd"]])
            shuffle_rows.append({"query_index": i, "source_index": perm[i],
                                 "ce": float(shuffle_ce)})

    out = {
        "schema": "c163_cross_ce_reachability_v1",
        "ckpt": str(Path(a.ckpt).resolve()), "step": blob.get("step"),
        "protocol": {"fit": len(fit), "heldout": len(heldout), "updates": a.updates,
                     "B": 1, "accum": a.accum, "ce_weight": a.ce_weight,
                     "mask_ratio": a.mask_ratio, "training_target": "replaced_txt",
                     "evaluation_target": "odd_content",
                     "reader_trained": bool(a.train_reader),
                     "reader_lr": a.reader_lr if a.train_reader else None,
                     "decoder_trained": bool(a.train_decoder),
                     "decoder_lr": a.decoder_lr if a.train_decoder else None,
                     "image_encoder_frozen": True,
                     "shuffle_permutation": perm},
        "parameter_drift_final": parameter_drift(),
        "trace": trace,
        "initial_fit": initial_fit, "final_fit": final_fit,
        "initial_heldout": initial_heldout, "final_heldout": final_heldout,
        "fit_shuffle_source": shuffle_rows,
        "boundary": "Eight fixed pairs, no independent seed; source-zero is reader's all-invalid branch, not missing-modality training; shuffle uses other fixed image Z and may change length/context. No checkpoint or full production-step claim.",
    }
    Path(a.output).write_text(json.dumps(out, indent=2) + "\n")
    print("WROTE", a.output)


if __name__ == "__main__":
    main()
