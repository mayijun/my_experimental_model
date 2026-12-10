#!/usr/bin/env python3
"""Read-only pooled-mean confound probes on saved C118-style features.

The input contains paired image_mean/text_mean and text_length rows.  Fit
transforms only on a disjoint reference window (or the explicit train split in
future feature files), then evaluate retrieval and spectrum on another window.
No encoder forward, Mbar update, decoder/CE evaluation or training is performed.

This tests whether simple length/common-mode removals change pooled geometry;
it does not establish semantic alignment, CE ranking, gradient benefit or a
trainable loss.  Removal directions fitted on the eval stream are descriptive
and must be labeled as such.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dev.common.stats import covariance_spectrum  # noqa: E402


def load_rows(path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if "samples" not in blob:
        raise ValueError("expected C118-style blob['samples']")
    rows = []
    for sample in blob["samples"]:
        rows.append({
            "index": int(sample["index"]),
            "image": sample["image_mean"].float().reshape(-1),
            "text": sample["text_mean"].float().reshape(-1),
            "length": float(sample["text_length"]),
        })
    return blob, rows


def stack(rows, modality):
    return torch.stack([r[modality] for r in rows])


def fit_length_coefficients(x, lengths):
    """Ridge regression of each coordinate on [1, normalized length].

    Returns intercept, slope and the fixed scaling used for lengths.  lambda=0
    is ordinary least squares on the two columns; n>=3 and nonconstant length
    are required by the caller.
    """
    ell = lengths.float()
    scale = ell.std(unbiased=False).clamp_min(1.0)
    normalized = (ell - ell.mean()) / scale
    design = torch.stack([torch.ones_like(normalized), normalized], dim=1)
    # 2x2 solve in float64 for stable intercept/slope.
    a = design.double()
    beta = torch.linalg.lstsq(a, x.double()).solution
    return beta.float(), float(ell.mean()), float(scale)


def apply_length(x, lengths, fit):
    beta, center, scale = fit
    z = (lengths - center) / scale
    design = torch.stack([torch.ones_like(z), z], dim=1)
    predicted = design @ beta
    return x - predicted


def remove_reference_mean(x, reference_x):
    return x - reference_x.mean(0, keepdim=True)


def remove_top_principal(x, reference_x, k=1):
    """Project out k leading centered covariance directions from all rows."""
    ref = reference_x - reference_x.mean(0, keepdim=True)
    gram = ref.t() @ ref
    _, vecs = torch.linalg.eigh(gram.double())
    q = vecs[:, -int(k):].float()
    q, _ = torch.linalg.qr(q)
    return x - (x @ q) @ q.t()


def remove_random_subspace(x, dim, k=2, seed=13201):
    """Fixed Gaussian-QR control for generic k-direction removal."""
    gen = torch.Generator().manual_seed(int(seed))
    q, _ = torch.linalg.qr(torch.randn(dim, k, generator=gen, dtype=torch.float64))
    q = q.float()
    return x - (x @ q) @ q.t()


def principal_diagnostics(x_train, k=2):
    xc = x_train - x_train.mean(0, keepdim=True)
    gram = xc.t() @ xc
    evals = torch.linalg.eigvalsh(gram.double()).flip(0).clamp_min(0)
    total = float(evals.sum())
    return {
        "top2_train_energy_fraction": float(evals[:k].sum() / total) if total else None,
        "top1_train_energy_fraction": float(evals[:1].sum() / total) if total else None,
        "top2_values": [float(x) for x in evals[:k]],
    }


def principal_overlap(x_train, x_test, k=2):
    qs = []
    for x in (x_train, x_test):
        xc = x - x.mean(0, keepdim=True)
        _, vecs = torch.linalg.eigh((xc.t() @ xc).double())
        qs.append(vecs[:, -int(k):])
    singular = torch.linalg.svdvals(qs[0].t() @ qs[1])
    return {"cosines": [float(v) for v in singular],
            "mean_squared_overlap": float(singular.square().mean())}


def length_fit_diagnostics(x_train, lengths_train, fit):
    beta, center, scale = fit
    predicted = (torch.stack([
        torch.ones_like(lengths_train), (lengths_train - center) / scale], dim=1)
        @ beta)
    residual = x_train - predicted
    sse = float(residual.square().sum())
    baseline = x_train - x_train.mean(0, keepdim=True)
    tss = float(baseline.square().sum())
    return {
        "length_mean": float(lengths_train.mean()),
        "length_std": float(lengths_train.std(unbiased=False)),
        "slope_norm": float(beta[1].norm()),
        "intercept_norm": float(beta[0].norm()),
        "train_linear_r2": 1.0 - sse / tss if tss > 0 else None,
    }


def retrieval(image, text):
    image = torch.nn.functional.normalize(image, dim=-1)
    text = torch.nn.functional.normalize(text, dim=-1)
    sim = image @ text.t()
    n = image.size(0)
    own = sim.diag()
    other = (sim.sum(1) - own) / max(n - 1, 1)
    margin = own - other
    rank_i2t = (sim > own[:, None]).sum(1)
    rank_t2i = (sim.t() > own[None, :]).sum(0)
    return {
        "n": n,
        "i2t_top1": float((rank_i2t == 0).float().mean()),
        "t2i_top1": float((rank_t2i == 0).float().mean()),
        "i2t_mean_rank_one_based": float(rank_i2t.float().mean() + 1),
        "t2i_mean_rank_one_based": float(rank_t2i.float().mean() + 1),
        "own_cos_mean": float(own.mean()),
        "other_cos_mean": float(other.mean()),
        "own_minus_other": float(margin.mean()),
        "records": [{"index": i, "own_minus_other": float(margin[i]),
                     "i2t_top1": bool(rank_i2t[i] == 0),
                     "t2i_top1": bool(rank_t2i[i] == 0)} for i in range(n)],
    }


def paired_margin_bootstrap(raw_records, variant_records, seed=13277, samples=4000):
    import random
    a = [r["own_minus_other"] for r in raw_records]
    b = [r["own_minus_other"] for r in variant_records]
    n = len(a)
    assert n == len(b) and n > 0
    delta = [y - x for x, y in zip(a, b)]
    rng = random.Random(seed)
    means = []
    for _ in range(samples):
        means.append(sum(delta[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return {
        "mean_delta_variant_minus_raw": sum(delta) / n,
        "ci95": [means[int(0.025 * (samples - 1))],
                 means[int(0.975 * (samples - 1))]],
        "improved_count": sum(x > 0 for x in delta),
        "n": n,
    }


def spectrum(x):
    n, d = x.shape
    centered = x - x.mean(0, keepdim=True)
    gram = centered.t() @ centered
    rec = covariance_spectrum(gram.float(), float(n))
    return {
        "n": n, "d": d, "pr": float(rec["pr_over_d"] * d) if rec["valid"] else None,
        "pr_over_d": rec["pr_over_d"], "rank99": rec["rank99"],
        "top1_energy": rec["top1_energy"],
        "std_med": float(x.std(0).median()),
        "mean_norm": float(x.mean(0).norm()),
    }


def length_correlation(x, lengths):
    norms = x.norm(dim=1).double()
    ell = lengths.double()
    nc = norms - norms.mean()
    lc = ell - ell.mean()
    den = nc.norm() * lc.norm()
    return float(torch.dot(nc, lc) / den) if float(den) > 1e-12 else None


def evaluate(image, text, lengths):
    return {"retrieval": retrieval(image, text),
            "image_spectrum": spectrum(image),
            "text_spectrum": spectrum(text),
            "text_length_norm_corr": length_correlation(text, lengths)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("features")
    ap.add_argument("--train-indices", type=int, nargs="+", default=list(range(0, 32)))
    ap.add_argument("--eval-indices", type=int, nargs="+", default=list(range(32, 64)))
    ap.add_argument("--components", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)

    blob, rows = load_rows(args.features)
    by_index = {r["index"]: r for r in rows}
    missing = [i for i in args.train_indices + args.eval_indices if i not in by_index]
    if missing:
        raise ValueError(f"missing row indices: {missing}")
    train = [by_index[i] for i in args.train_indices]
    test = [by_index[i] for i in args.eval_indices]
    lengths_train = torch.tensor([r["length"] for r in train])
    lengths_test = torch.tensor([r["length"] for r in test])

    variants = {"raw": {}}
    fit_diagnostics = {}
    for mod in ("image", "text"):
        x_train, x_test = stack(train, mod), stack(test, mod)
        variants["raw"][mod] = x_test
        fit = fit_length_coefficients(x_train, lengths_train)
        fit_diagnostics[mod] = {
            "length": length_fit_diagnostics(x_train, lengths_train, fit),
            "principal": principal_diagnostics(x_train, k=max(args.components)),
            "principal_overlap_to_eval": principal_overlap(
                x_train, x_test, k=min(2, max(args.components))),
        }
        variants.setdefault("length_residual", {})[mod] = apply_length(
            x_test, lengths_test, fit)
        variants.setdefault("reference_mean", {})[mod] = remove_reference_mean(
            x_test, x_train)
        variants.setdefault("random2_remove", {})[mod] = remove_random_subspace(
            x_test, x_test.size(1), k=2)
        for k in args.components:
            variants.setdefault(f"top{k}_remove", {})[mod] = remove_top_principal(
                x_test, x_train, k)

    output = {"schema": "pooled_confounds_v1", "features": str(args.features),
              "ckpt": blob.get("ckpt"), "train_indices": args.train_indices,
              "eval_indices": args.eval_indices, "length_fit": fit_diagnostics,
              "variants": {}}
    for name, xs in variants.items():
        rec = evaluate(xs["image"], xs["text"], lengths_test)
        if name != "raw":
            rec["paired_margin_vs_raw"] = paired_margin_bootstrap(
                output["variants"]["raw"]["retrieval"]["records"],
                rec["retrieval"]["records"])
        output["variants"][name] = rec
    output["boundary"] = (
        "Reference and eval indices are disjoint within one fixed-checkpoint stream; "
        "train is not an independent encoder-training split. Length/principal fits are "
        "descriptive linear controls only. No CE/source/region, end-to-end gradient, "
        "semantic or anti-collapse benefit is inferred.")
    Path(args.output).write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    for name, rec in output["variants"].items():
        r = rec["retrieval"]; ti = rec["text_spectrum"]
        print(name, "i2t/t2i", r["i2t_top1"], r["t2i_top1"],
              "own-other", round(r["own_minus_other"], 6),
              "textPR", None if ti["pr"] is None else round(ti["pr"], 3),
              "rank99", ti["rank99"], "top1", round(ti["top1_energy"], 4),
              "lenCorr", None if rec["text_length_norm_corr"] is None else round(
                  rec["text_length_norm_corr"], 3))
    print("WROTE", args.output)


if __name__ == "__main__":
    main()
