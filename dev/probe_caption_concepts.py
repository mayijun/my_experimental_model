#!/usr/bin/env python
"""External caption token-bag decodability probe for pooled Z features.

This is a frozen-representation, read-only probe.  It builds the vocabulary and
document frequencies from the fit split only, fits ridge regression from each
feature to a multi-label caption token bag, and evaluates on an untouched
external row range.  It does not train an encoder and does not measure exact
instance identity.

The target is a weak lexical/semantic proxy.  It is not a human concept label,
phrase grounding, entailment, or a complete semantic space.  Reuses the C201
caption tokenizer and deterministic split helper.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.analyze_identity_hardneg import STOP, _tokens  # noqa: E402
from dev.probe_teacher_ridge import _split_indices  # noqa: E402


FEATURES = {
    "teacher_image": "teacher_image",
    "image_embed": "image_embed_mean",
    "image_frontend": "image_frontend_mean",
    "image_head": "image_head_mean",
    "image_final": "image_final_mean",
    "text_embed": "text_embed_mean",
    "text_frontend": "text_frontend_mean",
    "text_head": "text_head_mean",
    "text_final": "text_final_mean",
}


def caption_tokens(captions):
    return [set(_tokens(str(c))) for c in captions]


def build_token_bag(documents, fit_indices, n_rows, min_freq=2):
    """Vocabulary from fit rows only; returns [N,V] multi-hot and vocab."""
    counts = Counter(w for i in fit_indices for w in documents[int(i)])
    vocab = sorted(w for w, n in counts.items() if int(n) >= int(min_freq))
    word_index = {w: j for j, w in enumerate(vocab)}
    y = torch.zeros((int(n_rows), len(vocab)), dtype=torch.float32)
    for i, doc in enumerate(documents):
        for word in doc:
            j = word_index.get(word)
            if j is not None:
                y[i, j] = 1.0
    return y, vocab, counts


def fit_ridge(x, y, fit_idx, lam):
    """Standardize X on fit; center Y only by the fit prior (no Y scaling)."""
    xf = x[fit_idx].float()
    mean = xf.mean(0)
    std = xf.std(0, unbiased=False).clamp_min(1e-6)
    xs = (xf - mean) / std
    ym = y[fit_idx].mean(0)
    coef = torch.linalg.solve(
        xs.t() @ xs + float(lam) * torch.eye(xs.size(1), dtype=xs.dtype),
        xs.t() @ (y[fit_idx] - ym),
    )
    return mean, std, ym, coef


def predict_ridge(x, model, indices):
    mean, std, ym, coef = model
    return ((x[indices].float() - mean) / std) @ coef + ym


def average_precision(pred, target):
    """Mean over rows with at least one positive label."""
    order = pred.argsort(dim=1, descending=True)
    aps = []
    for i in range(target.size(0)):
        yi = target[i, order[i]]
        npos = int(yi.sum())
        if npos == 0:
            continue
        cumulative = yi.cumsum(0)
        precision = cumulative / torch.arange(1, yi.numel() + 1, dtype=yi.dtype)
        aps.append(float((precision * yi).sum() / npos))
    return float(np.mean(aps)) if aps else None


def ranking_metrics(pred, target, indices, k=10):
    pred = pred.float()
    target = target[indices].float()
    top = pred.topk(min(int(k), pred.size(1)), dim=1).indices
    hits = torch.gather(target, 1, top)
    true_count = target.sum(1).clamp_min(1.0)
    precision = float((hits.sum(1) / top.size(1)).mean())
    recall = float((hits.sum(1) / true_count).mean())
    r_precision = []
    for i in range(pred.size(0)):
        nr = int(min(max(int(target[i].sum()), 1), pred.size(1)))
        idx = pred[i].topk(nr).indices
        r_precision.append(float(target[i, idx].mean()))
    return {
        "map": average_precision(pred, target),
        "precision_at_10": precision,
        "recall_at_10": recall,
        "r_precision": float(np.mean(r_precision)),
        "n_rows": int(pred.size(0)),
        "n_labels": int(pred.size(1)),
        "rows_with_positive": int((target.sum(1) > 0).sum()),
    }


def semantic_top1(pred, target, documents, row_indices, *, exclude_top=0,
                  word_counts=None, vocab=(), seed=208):
    """Top-1 non-self caption overlap in predicted-concept space.

    If ``exclude_top>0``, the most frequent fit words are removed from both
    query and gallery target vectors before L2 normalization.
    """
    y = target.clone()
    if exclude_top and word_counts is not None:
        frequent = sorted(vocab, key=lambda w: word_counts[w], reverse=True)[:exclude_top]
        columns = [j for j, w in enumerate(vocab) if w in set(frequent)]
        if columns:
            y[:, columns] = 0
    q = torch.nn.functional.normalize(pred.float(), dim=1)
    k = torch.nn.functional.normalize(y.float(), dim=1)
    sim = q @ k.t()
    sim.fill_diagonal_(-1e9)
    chosen = sim.argmax(1).tolist()
    rng = np.random.default_rng(int(seed))
    shares, jaccards, random_shares = [], [], []
    n = len(row_indices)

    def overlap(i, j):
        a, b = documents[int(row_indices[i])], documents[int(row_indices[j])]
        if exclude_top and word_counts is not None:
            a = {w for w in a if w not in set(frequent)}
            b = {w for w in b if w not in set(frequent)}
        if not a or not b:
            return 0.0, 0.0
        return float(bool(a & b)), len(a & b) / max(1, len(a | b))

    for i, j in enumerate(chosen):
        share, jac = overlap(i, j)
        shares.append(share)
        jaccards.append(jac)
        rj = int(rng.integers(0, n - 1))
        rj += rj >= i
        random_shares.append(overlap(i, rj)[0])
    return {
        "exclude_top_frequent": int(exclude_top),
        "top1_nonself_share": float(np.mean(shares)) if shares else None,
        "top1_nonself_jaccard": float(np.mean(jaccards)) if jaccards else None,
        "random_other_share_same_rows": float(np.mean(random_shares)) if random_shares else None,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features", help="NPZ from C206-style feature dump")
    p.add_argument("eval_sidecar", help="JSON containing captions")
    p.add_argument("--source-n", type=int, default=512,
                   help="rows used for the deterministic train/val split")
    p.add_argument("--split-seed", type=int, default=123)
    p.add_argument("--test-start", type=int, default=512)
    p.add_argument("--test-end", type=int, default=1014)
    p.add_argument("--min-freq", type=int, default=2)
    p.add_argument("--lambdas", default="1,10,100,1000")
    p.add_argument("--nulls", type=int, default=5)
    p.add_argument("--features", dest="feature_names", default=",".join(FEATURES))
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)

    archive = np.load(args.features)
    captions = json.loads(Path(args.eval_sidecar).read_text(encoding="utf-8"))["captions"]
    documents = caption_tokens(captions)
    source_n = min(int(args.source_n), len(captions))
    tr, va, te_source = _split_indices(source_n, int(args.split_seed))
    fit = torch.cat([tr, va])
    test = torch.arange(int(args.test_start), min(int(args.test_end), len(captions)))
    if len(test) == 0 or set(test.tolist()) & set(fit.tolist()):
        raise SystemExit("test rows must be nonempty and disjoint from fit rows")
    y, vocab, counts = build_token_bag(documents, fit, len(captions), args.min_freq)
    lambdas = [float(x) for x in args.lambdas.split(",") if x.strip()]
    names = [x for x in args.feature_names.split(",") if x]
    unknown = [x for x in names if x not in FEATURES or FEATURES[x] not in archive]
    if unknown:
        raise SystemExit(f"unknown/missing features: {unknown}; choose from {sorted(FEATURES)}")

    report = {
        "kind": "caption_token_bag_decodability",
        "boundary": "lexical proxy only; vocabulary/fit exclude external test rows",
        "protocol": {
            "source_n": source_n, "split_seed": int(args.split_seed),
            "train": tr.tolist(), "val": va.tolist(), "fit_n": int(fit.numel()),
            "source_holdout_n": int(te_source.numel()),
            "test_start": int(test[0]), "test_end_exclusive": int(test[-1]) + 1,
            "test_n": int(test.numel()), "min_freq": int(args.min_freq),
            "vocab_size": len(vocab), "lambdas": lambdas,
        },
        "prior": ranking_metrics(y[fit].mean(0).repeat(test.numel(), 1), y, test),
        "prior_note": "constant fit word-frequency scores; ties are broken by vocabulary order",
        "features": {},
    }

    for name in names:
        x = torch.from_numpy(archive[FEATURES[name]].astype(np.float32))
        best = None
        for lam in lambdas:
            model = fit_ridge(x, y, tr, lam)
            pred_val = predict_ridge(x, model, va)
            score = average_precision(pred_val, y[va])
            if best is None or score > best[0]:
                best = (score, lam)
        lam = best[1]
        model = fit_ridge(x, y, fit, lam)
        pred = predict_ridge(x, model, test)
        entry = {
            "selected_lambda": lam,
            "val_map": best[0],
            "external": ranking_metrics(pred, y, test),
        }
        if name == "image_final":
            entry["semantic_retrieval"] = {
                str(k): semantic_top1(
                    pred, y[test], documents, test.tolist(), exclude_top=k,
                    word_counts=counts, vocab=vocab)
                for k in (0, 10, 25, 50)
            }
        report["features"][name] = entry
        print(name, json.dumps({"lambda": lam, **entry["external"]}, ensure_ascii=False))

    # Target-pairing nulls permute only fit rows; external targets stay paired.
    if args.nulls > 0 and "image_final" in names:
        x = torch.from_numpy(archive[FEATURES["image_final"]].astype(np.float32))
        null_maps = []
        rng = np.random.default_rng(207)
        for seed in range(int(args.nulls)):
            perm = torch.from_numpy(rng.permutation(fit.numel()))
            yn = y.clone()
            yn[fit] = y[fit][perm]
            best = None
            for lam in lambdas:
                model = fit_ridge(x, yn, tr, lam)
                score = average_precision(predict_ridge(x, model, va), yn[va])
                if best is None or score > best[0]:
                    best = (score, lam)
            model = fit_ridge(x, yn, fit, best[1])
            pred = predict_ridge(x, model, test)
            null_maps.append({"seed": seed, "lambda": best[1],
                              **ranking_metrics(pred, y, test)})
        report["image_final_target_permutation_nulls"] = null_maps

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
