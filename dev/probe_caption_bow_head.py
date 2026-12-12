#!/usr/bin/env python
"""Evaluate a trained C209 caption-BOW head on a fixed eval set.

No fitting and no checkpoint writes.  Reports multi-label ranking metrics for
image-pooled and text-pooled predictions, plus non-self caption overlap when
predicted concept vectors retrieve the true caption token-bag gallery.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.probe_caption_concepts import ranking_metrics  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from inference.run import load_checkpoint  # noqa: E402
from model.caption_bow import caption_bag_targets  # noqa: E402
from model.encoder import masked_token_mean  # noqa: E402


def _avg_rows(rows):
    if not rows:
        return None
    total_n = sum(r["n_rows"] for r in rows)
    out = {}
    for key in ("map", "precision_at_10", "recall_at_10", "r_precision"):
        vals = [r[key] for r in rows if r.get(key) is not None]
        weights = [r["n_rows"] for r in rows if r.get(key) is not None]
        out[key] = float(np.average(vals, weights=weights)) if vals else None
    out["n_rows"] = total_n
    return out


@torch.no_grad()
def _semantic_top1(pred, target, documents):
    q = torch.nn.functional.normalize(pred.float(), dim=1)
    k = torch.nn.functional.normalize(target.float(), dim=1)
    sim = q @ k.t()
    sim.fill_diagonal_(-1e9)
    chosen = sim.argmax(1).tolist()
    shares, jaccards = [], []
    for i, j in enumerate(chosen):
        a, b = documents[i], documents[j]
        if not a or not b:
            shares.append(0.0)
            jaccards.append(0.0)
        else:
            shares.append(float(bool(a & b)))
            jaccards.append(len(a & b) / max(1, len(a | b)))
    return {
        "top1_nonself_share": float(np.mean(shares)),
        "top1_nonself_jaccard": float(np.mean(jaccards)),
        "n": len(chosen),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("--eval-pt", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--samples", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA")
    device = torch.device("cuda")
    model, cfg, tokenizer = load_checkpoint(args.ckpt, device)
    model.eval()
    head = getattr(model, "caption_bow_head", None)
    if head is None:
        report = {
            "kind": "caption_bow_head_external", "ckpt": str(args.ckpt),
            "available": False,
            "reason": "caption_bow_weight=0 / no caption_bow_head in this checkpoint",
        }
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(report, ensure_ascii=False))
        return
    pad_id = int(tokenizer.pad_id)
    mask_id = int(getattr(tokenizer, "mask_id", 4))
    images, text_ids, captions, _ = load_fixed_eval(args.eval_pt)
    n = min(int(args.samples), images.size(0))
    all_targets, pred_i, pred_t = [], [], []
    keep_all_i, keep_all_t = [], []
    rows_i, rows_t = [], []
    for start in range(0, n, int(args.batch_size)):
        end = min(start + int(args.batch_size), n)
        image = images[start:end].float().to(device) / 255.0
        ids = text_ids[start:end].long().to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            zi, vi = model.image_online(image)
            zt, vt = model.text_online(ids, pad_id=pad_id)
        pi = masked_token_mean(zi.float(), vi)
        pt = masked_token_mean(zt.float(), vt)
        logits_i = torch.nn.functional.linear(pi, head.weight.float(), head.bias.float())
        logits_t = torch.nn.functional.linear(pt, head.weight.float(), head.bias.float())
        target, content_rows = caption_bag_targets(
            ids, vt, vocab_size=int(cfg.caption_bow_vocab_size),
            pad_id=pad_id, mask_id=mask_id,
            special_ids=getattr(cfg, "text_special_token_ids", ()) or ())
        keep_i = (vi.any(1) & (target.sum(1) > 0)).cpu()
        keep_t = (content_rows & (target.sum(1) > 0)).cpu()
        target_cpu = target.cpu()
        logits_i_cpu = logits_i.float().cpu()
        logits_t_cpu = logits_t.float().cpu()
        if bool(keep_i.any()):
            rows_i.append(ranking_metrics(
                logits_i_cpu[keep_i], target_cpu[keep_i],
                torch.arange(int(keep_i.sum()))))
        if bool(keep_t.any()):
            rows_t.append(ranking_metrics(
                logits_t_cpu[keep_t], target_cpu[keep_t],
                torch.arange(int(keep_t.sum()))))
        all_targets.append(target.cpu())
        pred_i.append(logits_i.cpu())
        pred_t.append(logits_t.cpu())
        keep_all_i.append(keep_i)
        keep_all_t.append(keep_t)

    target = torch.cat(all_targets)
    pred_i = torch.cat(pred_i)
    pred_t = torch.cat(pred_t)
    keep_i = torch.cat(keep_all_i)
    keep_t = torch.cat(keep_all_t)
    from dev.probe_caption_concepts import caption_tokens
    documents = caption_tokens(captions[:n])
    report = {
        "kind": "caption_bow_head_external",
        "ckpt": str(args.ckpt),
        "eval_pt": str(args.eval_pt),
        "n": n,
        "vocab_size": int(cfg.caption_bow_vocab_size),
        "image": _avg_rows(rows_i),
        "text": _avg_rows(rows_t),
        "semantic_image_to_true_bow_text": _semantic_top1(
            pred_i[keep_i], target[keep_i], [d for d, k in zip(documents, keep_i) if k]),
        "semantic_text_to_true_bow_text": _semantic_top1(
            pred_t[keep_t], target[keep_t], [d for d, k in zip(documents, keep_t) if k]),
        "boundary": "token-id bag is a weak lexical proxy; no fitting, no instance identity or grounding proof",
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
