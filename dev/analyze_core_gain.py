#!/usr/bin/env python
"""Offline analysis for probe_core_gain.py features (read-only).

Answers:
- concept MAP at head, every core block, pre/post final norm, encoder output;
- whether a residual head path or a kernel probe recovers the lost directions;
- whether the sparse-positive BCE gradient is dominated by a sample-independent
  prior term, and how much of it lies in the concept-predictive subspace.

The word-bag target is the same weak lexical proxy used by C207.  This script
does not train and does not modify any checkpoint.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.probe_caption_concepts import (  # noqa: E402
    average_precision,
    build_token_bag,
    caption_tokens,
    fit_ridge,
    predict_ridge,
    ranking_metrics,
)
from dev.probe_teacher_ridge import _split_indices  # noqa: E402


def _linear_probe(x, y, tr, va, fit, test, lambdas):
    best = None
    for lam in lambdas:
        model = fit_ridge(x, y, tr, lam)
        pred = predict_ridge(x, model, va)
        score = average_precision(pred, y[va])
        if best is None or score > best[0]:
            best = (score, lam)
    model = fit_ridge(x, y, fit, best[1])
    pred = predict_ridge(x, model, test)
    return {
        "lambda": best[1],
        "val_map": best[0],
        **ranking_metrics(pred, y, test),
    }, model


def _zscore(x, idx):
    xf = x[idx].float()
    return xf.mean(0), xf.std(0, unbiased=False).clamp_min(1e-6)


def _pairwise_sq(x, y):
    x = x.double()
    y = y.double()
    return (x.square().sum(1)[:, None] + y.square().sum(1)[None, :]
            - 2.0 * x @ y.t()).clamp_min(0.0)


def _rbf_probe(x, y, tr, va, fit, test, lambdas, gammas):
    mean = x[fit].float().mean(0)
    std = x[fit].float().std(0, unbiased=False).clamp_min(1e-6)
    xs = ((x.float() - mean) / std).double()
    full = _pairwise_sq(xs[fit], xs[fit])
    positive = full[full > 0]
    scale = float(positive.median().clamp_min(1e-12)) if positive.numel() else 1.0
    best = None
    for factor in gammas:
        gamma = float(factor) / scale
        ktr = torch.exp(-gamma * _pairwise_sq(xs[tr], xs[tr]))
        kva = torch.exp(-gamma * _pairwise_sq(xs[va], xs[tr]))
        ym = y[tr].mean(0)
        ytr = (y[tr] - ym).double()
        yva = (y[va] - ym).double()
        for lam in lambdas:
            alpha = torch.linalg.solve(
                ktr + float(lam) * torch.eye(ktr.size(0), dtype=ktr.dtype), ytr)
            pred = kva @ alpha + ym
            score = average_precision(pred.float(), y[va])
            if best is None or score > best[0]:
                best = (score, float(factor), float(lam), gamma)
    _, factor, lam, gamma = best
    kff = torch.exp(-gamma * _pairwise_sq(xs[fit], xs[fit]))
    ktf = torch.exp(-gamma * _pairwise_sq(xs[test], xs[fit]))
    ym = y[fit].mean(0)
    alpha = torch.linalg.solve(
        kff + float(lam) * torch.eye(kff.size(0), dtype=kff.dtype),
        (y[fit] - ym).double())
    pred = ktf @ alpha + ym
    return {
        "gamma_factor": factor, "lambda": lam, "val_map": best[0],
        **ranking_metrics(pred.float(), y, test),
    }


def _content_ids(ids, special, pad_id, mask_id):
    valid = ids != int(pad_id)
    content = valid & ~np.isin(ids, list(special)) & (ids != int(mask_id))
    return np.unique(ids[content])


def _gradient_geometry(features, y, fit, test, final_model, head_model):
    text_ids = features["text_ids"]
    special = set(int(x) for x in features["special_ids"].tolist())
    pad_id = int(features["pad_id"])
    mask_id = int(features["mask_id"])
    vocab = int(features["vocab_size"]) or 256000
    rows = []
    for r in test:
        pos = _content_ids(text_ids[int(r)], special, pad_id, mask_id)
        if pos.size:
            rows.append((int(r), pos))
    if not rows:
        return {"valid": False, "reason": "no content ids"}
    # Token prior from fit rows, in the same clean-content protocol.
    counts = np.zeros(vocab, dtype=np.float64)
    for r in fit:
        pos = _content_ids(text_ids[int(r)], special, pad_id, mask_id)
        counts[pos] += 1.0
    prior = counts / max(len(fit), 1)
    prior_norm = float(np.sqrt(np.square(prior).sum()))
    logit_ratios, logit_cos = [], []
    for _, pos in rows:
        p_pos = float(prior[pos].sum())
        diff_sq = prior_norm ** 2 - 2.0 * p_pos + float(pos.size)
        diff_norm = np.sqrt(max(diff_sq, 0.0))
        if diff_norm > 0 and prior_norm > 0:
            logit_ratios.append(prior_norm / diff_norm)
            logit_cos.append((prior_norm ** 2 - p_pos) / (prior_norm * diff_norm))
    # Zero-logit Z-space gradient with a fixed random head (objective geometry).
    torch.manual_seed(20261212)
    weight = torch.randn(vocab, 256)
    prior_vec = weight.sum(0)
    grads = []
    for _, pos in rows:
        pos_vec = weight[torch.from_numpy(pos)].sum(0)
        grads.append(0.5 / vocab * prior_vec - 1.0 / vocab * pos_vec)
    grads = torch.stack(grads, 0)
    mean_g = grads.mean(0)
    mean_norm = float(mean_g.norm())
    row_norms = grads.norm(dim=1)
    ratio = mean_norm / float(row_norms.mean().clamp_min(1e-12))
    cos_mean = float(torch.nn.functional.cosine_similarity(
        grads, mean_g.unsqueeze(0), dim=1).mean())
    rng = np.random.default_rng(207)
    pair_cos = []
    for _ in range(200):
        i, j = rng.integers(0, len(grads), 2)
        if i == j:
            continue
        pair_cos.append(float(torch.nn.functional.cosine_similarity(
            grads[i].unsqueeze(0), grads[j].unsqueeze(0), dim=1)))
    # Concept-predictive subspace from the final Z ridge.
    mean, std, _ym, coef = final_model
    weights = (coef.t() / std.unsqueeze(0)).float()
    _u, _s, vh = torch.linalg.svd(weights, full_matrices=False)
    subspace = {}
    for k in (8, 16, 32, 64):
        basis = vh[:k].t()
        prior_energy = float((basis.t() @ prior_vec).square().sum()
                             / prior_vec.square().sum().clamp_min(1e-12))
        mean_energy = float((basis.t() @ mean_g).square().sum()
                            / mean_g.square().sum().clamp_min(1e-12))
        sample_energy = float(torch.stack([
            (basis.t() @ g).square().sum() / g.square().sum().clamp_min(1e-12)
            for g in grads]).mean())
        subspace[str(k)] = {
            "prior_energy_fraction": prior_energy,
            "mean_gradient_energy_fraction": mean_energy,
            "sample_gradient_energy_fraction": sample_energy,
        }
    return {
        "valid": True, "n_rows": len(rows), "vocab": vocab,
        "n_content_tokens_mean": float(np.mean([p.size for _, p in rows])),
        "logit_prior_norm": prior_norm,
        "logit_prior_over_gradient_norm_median": float(np.median(logit_ratios)),
        "logit_prior_cos_median": float(np.median(logit_cos)),
        "z_mean_gradient_over_row_norm": ratio,
        "z_cos_with_mean_median": cos_mean,
        "z_pair_cos_mean": float(np.mean(pair_cos)),
        "concept_subspace_from_final": subspace,
        "boundary": "random-head zero-logit geometry; not a trained head or Adam update",
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features")
    p.add_argument("eval_sidecar")
    p.add_argument("--output", required=True)
    p.add_argument("--source-n", type=int, default=512)
    p.add_argument("--split-seed", type=int, default=123)
    p.add_argument("--test-start", type=int, default=1024)
    p.add_argument("--test-end", type=int, default=1536)
    p.add_argument("--lambdas", default="1,10,100,1000")
    p.add_argument("--rbf-lambdas", default="0.01,0.1,1,10")
    p.add_argument("--rbf-gammas", default="0.1,0.3,1,3")
    args = p.parse_args(argv)
    data = np.load(args.features)
    captions = json.loads(Path(args.eval_sidecar).read_text(encoding="utf-8"))["captions"]
    docs = caption_tokens(captions)
    tr, va, _ = _split_indices(int(args.source_n), int(args.split_seed))
    fit = torch.cat([tr, va])
    test = torch.arange(int(args.test_start), int(args.test_end))
    y, vocab, _counts = build_token_bag(docs, fit, len(captions), min_freq=2)
    lambdas = [float(x) for x in args.lambdas.split(",") if x.strip()]
    rbf_lambdas = [float(x) for x in args.rbf_lambdas.split(",") if x.strip()]
    rbf_gammas = [float(x) for x in args.rbf_gammas.split(",") if x.strip()]
    feature_keys = sorted(
        k for k in data.files
        if k.startswith(("image_", "text_")) and k not in ("text_ids",))
    linear = {}
    models = {}
    for key in feature_keys:
        result, model = _linear_probe(
            torch.from_numpy(data[key]).float(), y, tr, va, fit, test, lambdas)
        linear[key] = result
        models[key] = model
    residual = {}
    for modality in ("image", "text"):
        head_key = f"{modality}_head"
        final_key = f"{modality}_final_norm"
        if head_key not in models or final_key not in models:
            continue
        head = torch.from_numpy(data[head_key]).float()
        final = torch.from_numpy(data[final_key]).float()
        mh, sh = _zscore(head, fit)
        mf, sf = _zscore(final, fit)
        hz = (head - mh) / sh
        fz = (final - mf) / sf
        residual[modality] = {}
        for gamma in (0.0, 0.25, 0.5, 1.0, 2.0):
            result, _ = _linear_probe(
                fz + float(gamma) * hz, y, tr, va, fit, test, lambdas)
            residual[modality][str(gamma)] = result
    rbf = {}
    for key in ("image_head", "image_final_norm", "text_head", "text_final_norm",
                "image_pre_norm", "text_pre_norm"):
        if key not in data.files:
            continue
        rbf[key] = _rbf_probe(
            torch.from_numpy(data[key]).float(), y, tr, va, fit, test,
            rbf_lambdas, rbf_gammas)
    gradient = _gradient_geometry(
        {k: data[k] for k in data.files}, y, fit, test,
        models.get("text_final_norm") or models.get("text_z"),
        models.get("text_head"))
    report = {
        "kind": "core_gain_audit",
        "protocol": {
            "source_n": int(args.source_n), "split_seed": int(args.split_seed),
            "fit_n": int(fit.numel()), "test": [int(test[0]), int(test[-1]) + 1],
            "vocab_size": len(vocab), "lambdas": lambdas,
        },
        "block_types": data["block_types"].tolist() if "block_types" in data.files else [],
        "linear": linear,
        "residual_head_path": residual,
        "rbf": rbf,
        "gradient_geometry": gradient,
        "boundary": (
            "lexical token-bag proxy; no training, no instance identity, no "
            "grounding; residual skip is a read-only linear combination"),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(json.dumps({
        "output": str(out),
        "features": len(feature_keys),
        "block_types": report["block_types"],
        "gradient_valid": gradient.get("valid"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
