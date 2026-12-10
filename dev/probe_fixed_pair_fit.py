#!/usr/bin/env python3
"""Fit a fixed paired window through image Z -> text reader -> decoder.

This is an optimization diagnostic, not a production objective and not a
generalization estimate.  Training always processes one sample per microbatch
and steps after ``--accum`` microbatches (default 4).  Candidate CE matrices are
read-only counterfactual evaluations and are never used as training batches.

Example:
  python dev/probe_fixed_pair_fit.py CKPT MANIFEST --scope reader_decoder \
      --fit-samples 16 --eval-samples 16 --eval-skip 32 --output result.json
"""
import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob, text_content_mask  # noqa: E402
from dev.probe_native_paired_data import summarize as cosine_summary  # noqa: E402
from dev.probe_retrieval_target import spectrum_rows  # noqa: E402
from training.losses import maybe_autocast, token_within_between  # noqa: E402


def training_source_index(query_index, n, mode="own", offset=1):
    """Source paired with a training query; evaluation still uses all pairs."""
    if mode == "own":
        return query_index
    if mode != "rotated_other":
        raise ValueError(f"unknown train source mode: {mode}")
    if n < 2 or not 1 <= offset < n:
        raise ValueError("rotated_other requires n>=2 and 1<=offset<n")
    return (query_index + offset) % n


def summarize_ce_matrix(ce):
    """Summarize lower-is-better candidate CE; diagonal is the own pair."""
    ce = ce.float()
    n = ce.size(0)
    if n < 2:
        raise ValueError("candidate matrix needs at least two rows")
    own = ce.diag()
    other = (ce.sum(dim=1) - own) / (n - 1)
    # Strictly lower CE ranks ahead; ties remain after the own item.
    rank = (ce < own[:, None]).sum(dim=1)
    return {
        "n": int(n),
        "own_ce": float(own.mean()),
        "other_ce": float(other.mean()),
        "other_minus_own": float((other - own).mean()),
        "own_better_than_other_count": int((own < other).sum()),
        "top1": int((rank == 0).sum()),
        "top1_fraction": float((rank == 0).float().mean()),
        "mean_rank_zero_best": float(rank.float().mean()),
        "records": [
            {"index": i, "own_ce": float(own[i]),
             "other_ce_mean": float(other[i]),
             "other_minus_own": float(other[i] - own[i]),
             "rank_zero_best": int(rank[i]),
             "ces": [float(x) for x in ce[i]]}
            for i in range(n)
        ],
    }


def reader_component_mask(name, tensor_shape, dim, scope):
    """Boolean trainable-element mask for fused qkv rows and reader modules."""
    if scope not in ("reader_qk", "reader_vout"):
        raise ValueError(scope)
    mask = torch.zeros(tensor_shape, dtype=torch.bool)
    if name == "qkv.weight" or name == "qkv.bias":
        rows = tensor_shape[0]
        if rows != 3 * dim:
            raise ValueError(f"unexpected qkv shape {tensor_shape}, dim={dim}")
        start, stop = (0, 2 * dim) if scope == "reader_qk" else (2 * dim, 3 * dim)
        mask[start:stop] = True
        return mask
    if scope == "reader_vout" and name in ("out.weight", "out.bias"):
        mask[:] = True
    if scope == "reader_qk" and name.startswith("q_adapter."):
        mask[:] = True
    return mask


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--scope", choices=[
        "reader_decoder", "reader", "decoder", "full", "reader_qk", "reader_vout"],
        required=True)
    ap.add_argument("--fit-split", choices=["train", "eval"], default="train")
    ap.add_argument("--eval-split", choices=["train", "eval"], default="train")
    ap.add_argument("--fit-samples", type=int, default=16)
    ap.add_argument("--eval-samples", type=int, default=16)
    ap.add_argument("--eval-skip", type=int, default=32)
    ap.add_argument("--data-seed", type=int, default=42)
    ap.add_argument("--updates", type=int, default=40)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--reader-lr", type=float, default=2e-4)
    ap.add_argument("--decoder-lr", type=float, default=6e-4)
    ap.add_argument("--lr", type=float, default=2e-4,
                    help="single learning rate for --scope full")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--train-source-mode", choices=["own", "rotated_other"],
                    default="own", help="training-only source pairing; candidate "
                    "evaluation remains the full own/other matrix")
    ap.add_argument("--rotated-offset", type=int, default=1)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA；该诊断按 bf16 加载 0.3B checkpoint")
    if min(a.fit_samples, a.eval_samples, a.updates, a.accum) <= 0:
        raise SystemExit("samples/updates/accum 必须为正")

    device = torch.device("cuda")
    blob = load_blob(a.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.to(dtype=torch.bfloat16)
    model.eval()
    component_masks = {}
    frozen_component_values = {}
    component_audit = []
    if a.scope in ("reader_qk", "reader_vout"):
        for p in model.parameters():
            p.requires_grad_(False)
        reader = model.txt_from_img
        for name, p in reader.named_parameters():
            mask = reader_component_mask(name, tuple(p.shape), cfg.dim, a.scope)
            count = int(mask.sum())
            if count == 0:
                continue
            p.requires_grad_(True)
            component_masks[p] = mask.to(device=device)
            if count != p.numel():
                frozen_component_values[p] = p.detach().clone()
            component_audit.append({
                "name": name, "shape": list(p.shape),
                "trainable_elements": count, "total_elements": p.numel(),
            })
        groups = [{"params": [p for p in component_masks], "lr": a.reader_lr}]
    elif a.scope in ("reader_decoder", "reader", "decoder"):
        for p in model.parameters():
            p.requires_grad_(False)
        modules = {
            "reader": (model.txt_from_img,),
            "decoder": (model.text_decoder,),
            "reader_decoder": (model.txt_from_img, model.text_decoder),
        }[a.scope]
        for module in modules:
            for p in module.parameters():
                p.requires_grad_(True)
        groups = []
        if a.scope in ("reader_decoder", "reader"):
            groups.append({
                "params": [p for p in model.txt_from_img.parameters() if p.requires_grad],
                "lr": a.reader_lr,
            })
        if a.scope in ("reader_decoder", "decoder"):
            groups.append({
                "params": [p for p in model.text_decoder.parameters() if p.requires_grad],
                "lr": a.decoder_lr,
            })
    else:
        # Keep the C18/C53 freeze decisions restored from this checkpoint.
        groups = [{"params": [p for p in model.parameters() if p.requires_grad],
                   "lr": a.lr}]
    trainable = [p for group in groups for p in group["params"]]
    if not trainable:
        raise SystemExit("没有可训练参数")
    optimizer = torch.optim.AdamW(groups, weight_decay=a.weight_decay)
    pad_id, mask_id = tok.pad_id, tok.mask_id
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))

    def load_items(split, count, skip):
        gen = mixture_iterator(
            manifest[split], tok, pad_id, cfg.text_len, cfg.image_size,
            seed=a.data_seed, shuffle_buffer=0, include_source=True, augment=False)
        for _ in range(skip):
            next(gen)
        items = []
        attempts = 0
        while len(items) < count:
            attempts += 1
            item = next(gen)
            img, ids, source = item[:3]
            ids = torch.as_tensor(ids).unsqueeze(0).to(device)
            valid = ids != pad_id
            content = text_content_mask(ids, tok, pad_id)
            positions = content.long().cumsum(1) - 1
            target = content & (positions % 2 == 1) & (content.sum() >= 4)
            if int(target.sum()) == 0:
                continue
            image_id = None
            for extra in item[3:]:
                if isinstance(extra, dict) and "image_id" in extra:
                    image_id = str(extra["image_id"])
            items.append({
                "image": img.unsqueeze(0).to(device, dtype=torch.bfloat16),
                "ids": ids, "valid": valid, "target": target,
                "source": source, "image_id": image_id,
                "target_tokens": int(target.sum()),
            })
            if attempts > count * 20:
                raise RuntimeError("too many samples without an odd-content target")
        return items

    fit = load_items(a.fit_split, a.fit_samples, 0)
    unseen = load_items(a.eval_split, a.eval_samples, a.eval_skip)

    def encode_image(item, grad):
        context = torch.enable_grad() if grad else torch.no_grad()
        with context, maybe_autocast(device):
            return model.image_online(item["image"])

    def encode_query(item, grad):
        context = torch.enable_grad() if grad else torch.no_grad()
        with context, maybe_autocast(device):
            masked = item["ids"].clone()
            masked[item["valid"]] = mask_id
            return model.text_online(masked, pad_id=pad_id)

    def encode(item, grad):
        zi, vi = encode_image(item, grad)
        q, qv = encode_query(item, grad)
        return zi, vi, q, qv

    def ce_from_encoded(query, source):
        with maybe_autocast(device):
            read = model.txt_from_img(
                query["q"], source["z"], q_valid=query["valid"],
                source_valid=source["vi"])
            hidden = model.text_decoder(
                read, return_logits=False, valid=query["valid"])
            logits = model.text_decoder.head(hidden).float()
            return F.cross_entropy(
                logits[query["target"]], query["ids"][query["target"]])

    def encode_clean(item):
        with torch.no_grad(), maybe_autocast(device):
            zi, vi = model.image_online(item["image"])
            zt, vt = model.text_online(item["ids"], pad_id=pad_id)
        return zi, vi, zt, vt

    def geometry(items):
        images_i, texts_i = [], []
        image_rows, text_rows = [], []
        image_z, text_z = [], []
        image_valid, text_valid = [], []
        for item in items:
            zi, vi, zt, vt = encode_clean(item)
            wi = vi.float().unsqueeze(-1)
            wt = vt.float().unsqueeze(-1)
            pi = (zi.float() * wi).sum(1) / wi.sum(1).clamp_min(1)
            pt = (zt.float() * wt).sum(1) / wt.sum(1).clamp_min(1)
            images_i.append(F.normalize(pi[0], dim=0).cpu())
            texts_i.append(F.normalize(pt[0], dim=0).cpu())
            image_rows.append(zi[0][vi[0]].float().cpu())
            text_rows.append(zt[0][vt[0]].float().cpu())
            image_z.append(zi[0].float().cpu())
            text_z.append(zt[0].float().cpu())
            image_valid.append(vi[0].cpu())
            text_valid.append(vt[0].cpu())
        image_sim = torch.stack(images_i) @ torch.stack(texts_i).t()
        # Sequence means are the actual units relevant to pooled retrieval.
        # Reuse token_within_between on the padded fixed-length batch so the
        # between Gram is count-weighted; spectrum_rows divides by G instead,
        # hence report both raw B and its own trace/PR diagnostics separately.
        def between_summary(z, valid):
            zpad = torch.nn.utils.rnn.pad_sequence(z, batch_first=True)
            vpad = torch.nn.utils.rnn.pad_sequence(valid, batch_first=True,
                                                   padding_value=False)
            decomp = token_within_between(zpad, vpad)
            means = decomp["means"]
            return {
                "centered_unweighted_covariance": spectrum_rows(means),
                "count_weighted_between_trace": float(decomp["Cb"].trace()),
                "within_trace": float(decomp["Cw"].trace()),
                "sequence_counts": [int(x) for x in decomp["counts"]],
            }
        return {
            "pooled_projected_cosine": cosine_summary(image_sim),
            "image_token_spectrum": spectrum_rows(torch.cat(image_rows)),
            "text_token_spectrum": spectrum_rows(torch.cat(text_rows)),
            "image_sequence_mean": between_summary(image_z, image_valid),
            "text_sequence_mean": between_summary(text_z, text_valid),
        }

    def evaluate(items, with_geometry=False):
        encoded = []
        for item in items:
            zi, vi, q, qv = encode(item, grad=False)
            encoded.append({"ids": item["ids"], "valid": item["valid"],
                            "target": item["target"], "z": zi.detach(),
                            "vi": vi, "q": q.detach(), "qv": qv})
        n = len(items)
        ce = torch.zeros(n, n, dtype=torch.float32)
        with torch.no_grad():
            for i, query in enumerate(encoded):
                for j, source in enumerate(encoded):
                    ce[i, j] = float(ce_from_encoded(query, source))
        out = summarize_ce_matrix(ce)
        out["sources"] = [item["source"] for item in items]
        out["image_ids"] = [item["image_id"] for item in items]
        out["target_tokens"] = [item["target_tokens"] for item in items]
        if with_geometry:
            out["geometry"] = geometry(items)
        return out

    start_time = time.time()
    trace = []
    initial_fit = evaluate(fit, with_geometry=True)
    initial_unseen = evaluate(unseen, with_geometry=True)
    trace.append({"update": 0, "fit": initial_fit, "unseen": initial_unseen})
    print("INITIAL", json.dumps({
        "fit": {k: v for k, v in initial_fit.items() if k not in {"records", "sources", "image_ids", "target_tokens"}},
        "unseen": {k: v for k, v in initial_unseen.items() if k not in {"records", "sources", "image_ids", "target_tokens"}}
    }, ensure_ascii=False), flush=True)

    micro_cursor = 0
    train_ce_history = []
    train_pair_log = []
    for update in range(1, a.updates + 1):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for _ in range(a.accum):
            query_index = micro_cursor % len(fit)
            item = fit[query_index]
            source_index = training_source_index(
                query_index, len(fit), a.train_source_mode, a.rotated_offset)
            source_item = fit[source_index]
            micro_cursor += 1
            # Query/text encoding and source/image encoding are separate so a
            # rotated training source cannot silently replace the query too.
            zi, vi, _, _ = encode(source_item, grad=True)
            _, _, q, qv = encode(item, grad=True)
            query = {"ids": item["ids"], "valid": item["valid"],
                     "target": item["target"], "q": q, "qv": qv}
            source = {"z": zi, "vi": vi}
            train_pair_log.append({
                "update": update, "micro": micro_cursor,
                "query_index": query_index, "source_index": source_index,
                "query_image_id": item["image_id"],
                "source_image_id": source_item["image_id"],
            })
            loss = ce_from_encoded(query, source) / float(a.accum)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite CE at update {update}")
            loss.backward()
            losses.append(float(loss.detach()) * a.accum)
        if component_masks:
            for p, mask in component_masks.items():
                if p.grad is not None:
                    p.grad.mul_(mask)
                else:
                    # AdamW decoupled decay would otherwise update a selected
                    # tensor even on a step with no gradient for that tensor.
                    p.grad = torch.zeros_like(p)
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, a.grad_clip)
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"non-finite gradient norm at update {update}")
        optimizer.step()
        if frozen_component_values:
            with torch.no_grad():
                for p, initial in frozen_component_values.items():
                    mask = component_masks[p]
                    p.copy_(torch.where(mask, p, initial))
        train_ce_history.append(sum(losses) / len(losses))
        if update % a.eval_every == 0 or update == a.updates:
            fit_eval = evaluate(fit, with_geometry=update == a.updates)
            unseen_eval = (evaluate(unseen, with_geometry=update == a.updates)
                           if update == a.updates else None)
            row = {"update": update, "train_own_ce_mean": train_ce_history[-a.accum:][-1],
                   "train_micro_ce_mean": sum(losses) / len(losses),
                   "grad_norm_preclip": float(grad_norm), "fit": fit_eval}
            if unseen_eval is not None:
                row["unseen"] = unseen_eval
            trace.append(row)
            summary = {k: v for k, v in fit_eval.items()
                       if k not in {"records", "sources", "image_ids", "target_tokens", "geometry"}}
            print("EVAL", update, json.dumps(summary, ensure_ascii=False),
                  "train", row["train_micro_ce_mean"], "grad", float(grad_norm), flush=True)

    result = {
        "experiment": "C102 fixed-pair optimization diagnostic",
        "ckpt": str(Path(a.ckpt).resolve()),
        "manifest": str(Path(a.manifest).resolve()),
        "cfg": dataclasses.asdict(cfg),
        "protocol": {
            "scope": a.scope, "fit_split": a.fit_split, "eval_split": a.eval_split,
            "fit_samples": a.fit_samples, "eval_samples": a.eval_samples,
            "eval_skip": a.eval_skip, "data_seed": a.data_seed,
            "updates": a.updates, "microbatch_B": 1, "grad_accum": a.accum,
            "optimizer": "AdamW",
            "reader_lr": a.reader_lr if a.scope in ("reader_decoder", "reader") else None,
            "decoder_lr": a.decoder_lr if a.scope in ("reader_decoder", "decoder") else None,
            "lr": a.lr if a.scope == "full" else None,
            "weight_decay": a.weight_decay, "grad_clip": a.grad_clip,
            "query": "all valid text positions replaced by mask_id",
            "target": "odd content positions with at least four content tokens",
            "decoder_valid": True, "model_mode": "eval with gradients enabled",
            "candidate_matrix": "read-only counterfactual source substitutions; not training B",
            "fit_order": "cyclic fixed list; four microbatches per update",
            "train_source_mode": a.train_source_mode,
            "rotated_offset": a.rotated_offset,
            "train_pair_semantics": "query index selects text; source index selects image; "
                                    "candidate evaluation always scores the full matrix",
        },
        "trainable_parameters": (
            sum(x["trainable_elements"] for x in component_audit)
            if component_audit else sum(p.numel() for p in trainable)),
        "selected_tensor_parameters": sum(p.numel() for p in trainable),
        "component_audit": component_audit,
        "initial_trainable_parameters_total": sum(
            p.numel() for p in model.parameters() if p.requires_grad),
        "elapsed_seconds": time.time() - start_time,
        "train_own_ce_per_update": train_ce_history,
        "train_pairs": train_pair_log,
        "trace": trace,
        "boundary": ("Fixed-window fit measures optimization/memorization only. "
                     "Unseen samples come from a separate stream position, not an "
                     "independent seed or proof of semantic generalization. No "
                     "checkpoint is saved and no production loss/default changes."),
    }
    Path(a.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("WROTE", a.output, "elapsed", result["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
