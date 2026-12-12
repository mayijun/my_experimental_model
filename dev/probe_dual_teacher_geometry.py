#!/usr/bin/env python
"""Compare independent student predictions in a shared native teacher space.

Unlike direct image-Z vs text-Z retrieval, each modality gets its own ridge map
to the SAME teacher target.  The maps are fitted independently on train, lambda
is selected on val, and all reported pairs use holdout rows only.

This is a finite linear probe.  It does not evaluate an existing model head,
prove mutual information, or show that the decoder uses either prediction.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.information_probe import LinearRidgeProbe
from dev.common.retrieval_geometry import (
    deterministic_split,
    retrieval_metrics,
)
from dev.probe_reader_source_information import load_feature_archive


def _scores(pred_i, pred_t, center, *, mode):
    if mode == "centered_dot":
        return (pred_i - center) @ (pred_t - center).t()
    if mode == "centered_cosine":
        return torch.nn.functional.normalize(pred_i - center, dim=-1) @ \
            torch.nn.functional.normalize(pred_t - center, dim=-1).t()
    if mode == "cosine":
        return torch.nn.functional.normalize(pred_i.double(), dim=-1) @ \
            torch.nn.functional.normalize(pred_t.double(), dim=-1).t()
    raise ValueError(mode)


def _pair_rows(pred_i, pred_t, center):
    """Per-row own/donor-independent paired cosine and centered margins."""
    pi = torch.nn.functional.normalize(pred_i.double(), dim=-1)
    pt = torch.nn.functional.normalize(pred_t.double(), dim=-1)
    cos = pi @ pt.t()
    own = cos.diag()
    other = (cos.sum(1) - own) / max(cos.size(0) - 1, 1)
    ci, ct = pred_i.double() - center, pred_t.double() - center
    raw = ci @ ct.t()
    cown = raw.diag()
    cother = (raw.sum(1) - cown) / max(raw.size(0) - 1, 1)
    return {
        "cosine_own_minus_other": [float(x) for x in own - other],
        "centered_own_minus_other": [float(x) for x in cown - cother],
        "cosine_own": [float(x) for x in own],
        "centered_own": [float(x) for x in cown],
    }


def fit_maps(arrays, train, val, test, target_name, sources, lambdas):
    maps = {}
    y = arrays[target_name].double()
    for source in sources:
        x = arrays[source].double()
        probe = LinearRidgeProbe(x[train], y[train])
        best, grid = probe.fit_select(
            x[val], y[val], lambdas=lambdas, gamma_factors=[])
        pred_std = probe.predict(x[test], best)
        pred = (pred_std * probe.y_stats["std"].cpu()
                + probe.y_stats["mean"].cpu())
        true = y[test]
        center = probe.y_stats["mean"].cpu()
        self_metrics = retrieval_metrics(
            (pred - center) @ (true - center).t())
        maps[source] = {
            "pred": pred,
            "true": true,
            "center": center,
            "self_vs_true": self_metrics,
            "selected": {k: v for k, v in best.items()
                         if k not in ("coef", "alpha", "score")},
            "grid": grid,
            "r2_raw": float(1.0 - (pred - true).square().sum() /
                            true.square().sum().clamp_min(1e-12)),
            "r2_centered": float(
                1.0 - (pred - true).square().sum() /
                (true - true.mean(0)).square().sum().clamp_min(1e-12)),
        }
    return maps


def _agreement_stats(pi, pt, true, center):
    """Paired prediction agreement and shared-teacher residual diagnostics."""
    pc_i = pi.double() - center
    pc_t = pt.double() - center
    tc = true.double() - center
    ni = torch.nn.functional.normalize(pc_i, dim=-1)
    nt = torch.nn.functional.normalize(pc_t, dim=-1)
    nt_true = torch.nn.functional.normalize(tc, dim=-1)
    pred_cos = (ni * nt).sum(1)
    img_true_cos = (ni * nt_true).sum(1)
    txt_true_cos = (nt * nt_true).sum(1)
    # Per-row scalar projections onto the true teacher direction.  Comparing
    # these avoids interpreting 768-dimensional Euclidean error as agreement.
    return {
        "prediction_cosine_mean": float(pred_cos.mean()),
        "prediction_cosine_median": float(pred_cos.median()),
        "image_pred_true_cosine_mean": float(img_true_cos.mean()),
        "text_pred_true_cosine_mean": float(txt_true_cos.mean()),
        "prediction_cosine": [float(x) for x in pred_cos],
        "image_pred_true_cosine": [float(x) for x in img_true_cos],
        "text_pred_true_cosine": [float(x) for x in txt_true_cos],
    }


def evaluate_pair(image_map, text_map):
    pi, pt = image_map["pred"], text_map["pred"]
    # Each map has its own train target standardization, but both targets are
    # the same teacher rows, so their fitted centers should agree up to dtype.
    center = image_map["center"]
    out = {
        "center_max_abs_diff": float((center - text_map["center"]).abs().max()),
        "cosine": retrieval_metrics(_scores(pi, pt, center, mode="cosine"),
                                    include_ranks=True),
        "teacher_mean_centered": retrieval_metrics(
            _scores(pi, pt, center, mode="centered_dot"), include_ranks=True),
        "centered_cosine": retrieval_metrics(
            _scores(pi, pt, center, mode="centered_cosine")),
        "image_pred_vs_true_target": retrieval_metrics(
            _scores(pi, image_map["true"], center, mode="centered_dot")),
        "text_pred_vs_true_target": retrieval_metrics(
            _scores(pt, text_map["true"], center, mode="centered_dot")),
        "r2_raw_image_map": image_map["r2_raw"],
        "r2_raw_text_map": text_map["r2_raw"],
        "r2_centered_image_map": image_map["r2_centered"],
        "r2_centered_text_map": text_map["r2_centered"],
        "records": _pair_rows(pi, pt, center),
        "agreement": _agreement_stats(pi, pt, image_map["true"], center),
    }
    # A fixed row permutation tests whether the paired diagonal matters while
    # preserving each prediction's marginal geometry.
    gen = torch.Generator().manual_seed(20261212)
    null = []
    for seed in range(3):
        perm = torch.randperm(pi.size(0), generator=gen)
        null.append({
            "seed": seed,
            "cosine_mean_top1": float(
                (retrieval_metrics(_scores(pi[perm], pt, center, mode="cosine"))
                 ["mean_top1"])),
            "centered_mean_top1": float(
                (retrieval_metrics(_scores(pi[perm], pt, center,
                                           mode="centered_dot"))["mean_top1"])),
        })
    out["row_permutation_null"] = null
    return out


def direct_z_baseline(arrays, train, test):
    """No-learned-map retrieval on the same holdout; train means only."""
    out = {}
    for image_source, text_source in [
        ("image_source", "text_source"),
        ("image_prez", "text_prez"),
    ]:
        xi = arrays[image_source].double()
        xt = arrays[text_source].double()
        mi = xi[train].mean(0)
        mt = xt[train].mean(0)
        pi, pt = xi[test], xt[test]
        out[f"{image_source}__VS__{text_source}"] = {
            "raw_cosine": retrieval_metrics(
                _scores(pi, pt, torch.zeros_like(mi), mode="cosine")),
            "train_mean_centered_cosine": retrieval_metrics(
                _scores(pi - mi, pt - mt, torch.zeros_like(mi),
                        mode="cosine")),
        }
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--student-npz", required=True)
    p.add_argument("--teacher-npz", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--lambdas", default="0.01,0.1,1,10,100,1000")
    p.add_argument("--label", default="")
    args = p.parse_args(argv)

    arrays, meta = load_feature_archive(args.student_npz)
    teachers, tmeta = load_feature_archive(args.teacher_npz)
    n = int(meta["n"])
    if int(tmeta["n"]) != n:
        raise ValueError("student/teacher row count mismatch")
    def row_indices(m):
        rows = m.get("row_indices")
        if rows is not None:
            return list(rows)
        start = int(m.get("skip", 0) or 0)
        return list(range(start, start + n))

    student_rows = row_indices(meta)
    teacher_rows = row_indices(tmeta)
    if student_rows != teacher_rows:
        raise ValueError(f"student/teacher row_indices mismatch: "
                         f"{student_rows[:3]} vs {teacher_rows[:3]}")
    arrays["teacher_text"] = teachers["teacher_text_nomask"]
    arrays["teacher_image"] = teachers["teacher_image"]
    train, val, test = deterministic_split(n, seed=args.seed)
    lambdas = [float(x) for x in args.lambdas.split(",")]
    sources_i = ["image_source", "image_prez"]
    sources_t = ["text_source", "text_prez"]
    report = {
        "schema": "dual-teacher-prediction-geometry/v1",
        "label": args.label,
        "student_meta": meta,
        "teacher_meta": tmeta,
        "split": {"train": train.tolist(), "val": val.tolist(),
                  "holdout": test.tolist()},
        "targets": {},
        "direct_z_holdout": direct_z_baseline(arrays, train, test),
        "boundary": "Independent finite ridge predictions; not model heads, "
                    "direct Z retrieval, MI, decoder use or semantic proof.",
    }
    for target, ti, tt in [
        ("teacher_text", sources_i, sources_t),
        ("teacher_image", sources_i, sources_t),
    ]:
        maps = fit_maps(arrays, train, val, test, target,
                        sorted(set(ti + tt)), lambdas)
        target_out = {"maps": {}, "pairs": {}}
        for source, result in maps.items():
            target_out["maps"][source] = {
                k: v for k, v in result.items()
                if k not in ("pred", "true", "center", "grid")}
            target_out["maps"][source]["selected"] = result["selected"]
            target_out["maps"][source]["self_vs_true"] = result["self_vs_true"]
        for si in ti:
            for st in tt:
                key = f"{si}__VS__{st}"
                target_out["pairs"][key] = evaluate_pair(maps[si], maps[st])
                h = target_out["pairs"][key]["teacher_mean_centered"]
                c = target_out["pairs"][key]["cosine"]
                print(f"{target} {key}: cos={c['mean_top1']:.3f} "
                      f"centered={h['mean_top1']:.3f} "
                      f"MRR={h['mean_mrr']:.3f}", flush=True)
        report["targets"][target] = target_out
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
