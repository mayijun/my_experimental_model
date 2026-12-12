#!/usr/bin/env python
"""D0: instance/paired subspace and common-mode masking audit.

All means, principal components, paired cross-covariance directions and ridge
maps are fitted on the same caller-specified fit rows only.  Evaluation windows
must be disjoint.  This is a finite-sample paired-geometry probe: "paired
subspace" is estimated from exact image-text correspondences, not a verified
human identity space.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.common.retrieval_geometry import retrieval_metrics  # noqa: E402
from dev.probe_teacher_ridge import _split_indices  # noqa: E402


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def centered(x, mean):
    return x.double() - mean


def fit_subspaces(image, text, fit_idx, k=8, r=8):
    xi = image[fit_idx].double()
    xt = text[fit_idx].double()
    mi, mt = xi.mean(0), xt.mean(0)
    xc, tc = xi - mi, xt - mt
    n = int(xc.size(0))
    ci = (xc.t() @ xc) / max(n - 1, 1)
    ct = (tc.t() @ tc) / max(n - 1, 1)
    ei, ui = torch.linalg.eigh(0.5 * (ci + ci.t()))
    et, ut = torch.linalg.eigh(0.5 * (ct + ct.t()))
    ui = ui.flip(1)
    ut = ut.flip(1)
    cross = xc.t() @ tc / max(n - 1, 1)
    u, s, vt = torch.linalg.svd(cross, full_matrices=False)
    max_k = min(k, ui.size(1), n - 1)
    max_r = min(r, u.size(1), n - 1)
    return {
        "mean_i": mi, "mean_t": mt,
        "pc_i": ui[:, :max_k], "pc_t": ut[:, :max_k],
        "paired_u": u[:, :max_r], "paired_v": vt.t()[:, :max_r],
        "pc_eig_i": ei.flip(0), "pc_eig_t": et.flip(0),
        "cross_singular": s,
        "n_fit": n,
    }


def project_out(x, q):
    return x - (x @ q) @ q.t()


def project_only(x, q):
    return (x @ q) @ q.t()


def transform_pair(xi, xt, params, kind, k=8, r=8):
    x = xi.double() - params["mean_i"]
    t = xt.double() - params["mean_t"]
    if kind in ("raw", "center"):
        if kind == "raw":
            return xi.double(), xt.double()
        return x, t
    if kind == "common_remove":
        qi = params["pc_i"][:, :k]
        qt = params["pc_t"][:, :k]
        return project_out(x, qi), project_out(t, qt)
    if kind == "common_only":
        qi = params["pc_i"][:, :k]
        qt = params["pc_t"][:, :k]
        return project_only(x, qi), project_only(t, qt)
    if kind == "paired_only":
        u, v = params["paired_u"][:, :r], params["paired_v"][:, :r]
        return project_only(x, u), project_only(t, v)
    if kind == "paired_remove":
        u, v = params["paired_u"][:, :r], params["paired_v"][:, :r]
        return project_out(x, u), project_out(t, v)
    raise ValueError(f"unknown transform: {kind}")


def score_pair(xi, xt):
    xi = xi.double()
    xt = xt.double()
    return torch.nn.functional.normalize(xi, dim=1) @ torch.nn.functional.normalize(
        xt, dim=1).t()


def query_margins(scores):
    s = scores.double()
    n = s.size(0)
    own = s.diag()
    mi = own - (s.sum(1) - own) / max(n - 1, 1)
    mt = own - (s.sum(0) - own) / max(n - 1, 1)
    return mi, mt


def evaluate_scores(scores, *, records=False):
    metrics = retrieval_metrics(scores, include_ranks=records)
    mi, mt = query_margins(scores)
    out = {
        **{k: metrics[k] for k in (
            "n", "chance_top1", "i2t", "t2i", "mean_top1", "mean_mrr",
            "i2t_own_minus_other", "t2i_own_minus_other")},
        "combined_own_minus_other": float(0.5 * (mi.mean() + mt.mean())),
    }
    if not records:
        for side in ("i2t", "t2i"):
            out[side] = {k: v for k, v in out[side].items() if k != "ranks"}
    if records:
        out["records"] = {
            "i2t_margin": mi.tolist(), "t2i_margin": mt.tolist(),
            "i2t_rank": metrics["i2t"]["ranks"],
            "t2i_rank": metrics["t2i"]["ranks"],
        }
    return out


def bootstrap_indices(n, samples=4000, seed=215):
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randint(0, n, (int(samples), n), generator=gen, dtype=torch.long)


def boot_delta(base, variant, indices):
    """Paired query bootstrap with a fixed gallery and paired I/T resampling."""
    out = {}
    for name, combined in (
        ("combined", True), ("i2t", False), ("t2i", False)
    ):
        if combined:
            b = 0.5 * (base["i2t"] + base["t2i"])
            v = 0.5 * (variant["i2t"] + variant["t2i"])
        else:
            b, v = base[name], variant[name]
        delta = v - b
        values = delta[indices].mean(1)
        lo, hi = torch.quantile(values, torch.tensor([0.025, 0.975], dtype=values.dtype))
        out[name] = {
            "mean_delta": float(delta.mean()),
            "ci95": [float(lo), float(hi)],
            "bootstrap_p_delta_gt_0": float((values > 0).double().mean()),
        }
    return out


def margins_from_records(records):
    return {
        "i2t": torch.tensor(records["i2t_margin"], dtype=torch.float64),
        "t2i": torch.tensor(records["t2i_margin"], dtype=torch.float64),
    }


def _null_summary(values, observed, higher_is_better=True):
    v = torch.tensor(values, dtype=torch.float64)
    obs = float(observed)
    p = ((v >= obs).double().sum() + 1) / (len(v) + 1) if higher_is_better else None
    return {
        "n": len(values), "mean": float(v.mean()),
        "p50": float(v.median()), "p95": float(torch.quantile(v, 0.95)),
        "p99": float(torch.quantile(v, 0.99)), "max": float(v.max()),
        "observed": obs, "empirical_p_ge_observed_plus1": float(p),
        "values": [float(x) for x in values],
    }


def fit_random_projections(d, k, count, seed):
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    for _ in range(int(count)):
        q, _ = torch.linalg.qr(torch.randn(d, k, generator=gen, dtype=torch.float64))
        yield q


def fit_cross_modal_ridge(image, text, tr, va, fit_idx, test, lambdas):
    """Image->text ridge; lambda selected on val paired retrieval margin only."""
    def fit_model(idx, lam):
        x, y = image[idx].double(), text[idx].double()
        xm, xs = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-6)
        ym = y.mean(0)
        xc = (x - xm) / xs
        yc = y - ym
        coef = torch.linalg.solve(
            xc.t() @ xc + float(lam) * torch.eye(xc.size(1), dtype=xc.dtype),
            xc.t() @ yc)
        return xm, xs, ym, coef

    def predict(model, idx):
        xm, xs, ym, coef = model
        return ((image[idx].double() - xm) / xs) @ coef + ym

    best = None
    for lam in lambdas:
        model = fit_model(tr, lam)
        pred = predict(model, va)
        result = evaluate_scores(score_pair(pred, text[va]))
        score = result["combined_own_minus_other"]
        if best is None or score > best[0]:
            best = (score, lam, result)
    model = fit_model(fit_idx, best[1])
    pred = predict(model, test)
    return {
        "lambda": best[1],
        "val_selection": best[2],
        "test": evaluate_scores(score_pair(pred, text[test]), records=True),
        "boundary": "image->text ridge fitted on fit rows; test rows never used for lambda",
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features")
    p.add_argument("--feature-meta", default=None)
    p.add_argument("--output", required=True)
    p.add_argument("--source-n", type=int, default=512)
    p.add_argument("--split-seed", type=int, default=123)
    p.add_argument("--val-new-start", type=int, default=512)
    p.add_argument("--val-new-end", type=int, default=1014)
    p.add_argument("--test-start", type=int, default=1024)
    p.add_argument("--test-end", type=int, default=1536)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--r", type=int, default=8)
    p.add_argument("--sensitivity", default="1,2,32")
    p.add_argument("--nulls", type=int, default=100)
    p.add_argument("--bootstrap", type=int, default=4000)
    p.add_argument("--ridge-lambdas", default="1,10,100,1000")
    p.add_argument("--image-key", default="image_final_norm")
    p.add_argument("--text-key", default="text_final_norm")
    args = p.parse_args(argv)

    data = np.load(args.features)
    image = torch.from_numpy(data[args.image_key]).float()
    text = torch.from_numpy(data[args.text_key]).float()
    n = image.size(0)
    if text.shape != image.shape or image.ndim != 2:
        raise SystemExit("image/text must be same-shape [N,d]")
    if not torch.isfinite(image).all() or not torch.isfinite(text).all():
        raise SystemExit("non-finite features")
    tr, va, source_holdout = _split_indices(int(args.source_n), int(args.split_seed))
    fit = torch.cat([tr, va]).sort().values
    if set(fit.tolist()) & set(source_holdout.tolist()):
        raise SystemExit("fit overlaps source holdout")
    windows = {
        "test512": torch.arange(args.test_start, args.test_end, dtype=torch.long),
        "val_new502": torch.arange(args.val_new_start, args.val_new_end, dtype=torch.long),
    }
    for name, idx in windows.items():
        if idx.numel() == 0 or int(idx.max()) >= n:
            raise SystemExit(f"invalid window {name}: {idx}")
        if set(idx.tolist()) & set(fit.tolist()):
            raise SystemExit(f"window {name} overlaps fit rows")
    if "row_source" in data.files:
        sources = data["row_source"]
        if not np.all(sources[windows["test512"].numpy()] == 1):
            raise SystemExit("test window contains non-test source rows")
        if not np.all(sources[windows["val_new502"].numpy()] == 0):
            raise SystemExit("val-new window contains non-val source rows")

    params = fit_subspaces(image, text, fit, args.k, args.r)
    eig_i = params["pc_eig_i"].clamp_min(0)
    eig_t = params["pc_eig_t"].clamp_min(0)
    trace_i, trace_t = float(eig_i.sum()), float(eig_t.sum())
    sv = params["cross_singular"].double()
    subspace_summary = {
        "fit_n": int(fit.numel()), "d": int(image.size(1)),
        "k": args.k, "r": args.r,
        "common_topk_energy_fraction_image": float(eig_i[:args.k].sum() / trace_i),
        "common_topk_energy_fraction_text": float(eig_t[:args.k].sum() / trace_t),
        "common_top1_energy_fraction_image": float(eig_i[0] / trace_i),
        "common_top1_energy_fraction_text": float(eig_t[0] / trace_t),
        "cross_singular_topr": [float(x) for x in sv[:args.r]],
        "cross_singular_topr_sq_fraction": float(
            sv[:args.r].square().sum() / sv.square().sum().clamp_min(1e-12)),
        "cross_singular_first16": [float(x) for x in sv[:16]],
    }

    main_kinds = ["raw", "center", "common_remove", "paired_only", "paired_remove"]
    results = {}
    margins = {}
    boot_indices = {name: bootstrap_indices(idx.numel(), args.bootstrap, 215)
                    for name, idx in windows.items()}
    for window_name, idx in windows.items():
        xi, xt = image[idx], text[idx]
        results[window_name] = {}
        margins[window_name] = {}
        for kind in main_kinds:
            zi, zt = transform_pair(xi, xt, params, kind, args.k, args.r)
            scores = score_pair(zi, zt)
            record = evaluate_scores(scores, records=True)
            mi, mt = query_margins(scores)
            margins[window_name][kind] = {"i2t": mi, "t2i": mt}
            results[window_name][kind] = record
        # Paired bootstrap deltas against both raw and center.
        for kind in main_kinds:
            if kind in ("raw", "center"):
                continue
            results[window_name][kind]["delta_vs_raw"] = boot_delta(
                margins[window_name]["raw"], margins[window_name][kind],
                boot_indices[window_name])
            results[window_name][kind]["delta_vs_center"] = boot_delta(
                margins[window_name]["center"], margins[window_name][kind],
                boot_indices[window_name])
        for baseline in ("raw",):
            results[window_name]["center"]["delta_vs_raw"] = boot_delta(
                margins[window_name][baseline], margins[window_name]["center"],
                boot_indices[window_name])

    # k/r sensitivity: aggregate metrics only, no per-row records.
    sensitivity = {}
    sens_values = sorted({int(x) for x in args.sensitivity.split(",") if x})
    for window_name, idx in windows.items():
        sensitivity[window_name] = {"common_remove": {}, "paired_only": {}, "paired_remove": {}}
        for k in sens_values:
            for kind in ("common_remove",):
                zi, zt = transform_pair(image[idx], text[idx], params, kind, k, args.r)
                sensitivity[window_name][kind][str(k)] = evaluate_scores(score_pair(zi, zt))
            for kind in ("paired_only", "paired_remove"):
                zi, zt = transform_pair(image[idx], text[idx], params, kind, args.k, k)
                sensitivity[window_name][kind][str(k)] = evaluate_scores(score_pair(zi, zt))

    # Fixed random orthogonal k-dimensional removal controls, centered like PC removal.
    random_controls = {w: [] for w in windows}
    gen_qt = torch.Generator(device="cpu").manual_seed(2150201)
    for q_i in fit_random_projections(image.size(1), args.k, args.nulls, 21501):
        q_t, _ = torch.linalg.qr(
            torch.randn(image.size(1), args.k, generator=gen_qt, dtype=torch.float64))
        for window_name, idx in windows.items():
            x = image[idx].double() - params["mean_i"]
            zi = project_out(x, q_i)
            zt = project_out(text[idx].double() - params["mean_t"], q_t)
            m = evaluate_scores(score_pair(zi, zt))
            random_controls[window_name].append({
                "combined_margin": m["combined_own_minus_other"],
                "i2t_top1": m["i2t"]["top1"], "t2i_top1": m["t2i"]["top1"],
            })
    random_summary = {}
    for w, rows in random_controls.items():
        random_summary[w] = {
            "combined_margin": _null_summary(
                [r["combined_margin"] for r in rows],
                results[w]["common_remove"]["combined_own_minus_other"]),
            "i2t_top1": _null_summary(
                [r["i2t_top1"] for r in rows],
                results[w]["common_remove"]["i2t"]["top1"]),
            "t2i_top1": _null_summary(
                [r["t2i_top1"] for r in rows],
                results[w]["common_remove"]["t2i"]["top1"]),
        }

    # Cross-covariance pairing null: permute text fit rows before every SVD.
    perm_null = {w: {"paired_only": [], "paired_remove": []} for w in windows}
    gen = torch.Generator(device="cpu").manual_seed(21502)
    fit_n = fit.numel()
    for _ in range(int(args.nulls)):
        perm = torch.randperm(fit_n, generator=gen)
        xt_perm = text[fit][perm]
        local_fit = torch.arange(fit_n)
        pn = fit_subspaces(image[fit], xt_perm, local_fit, args.k, args.r)
        for w, idx in windows.items():
            for kind in ("paired_only", "paired_remove"):
                zi, zt = transform_pair(image[idx], text[idx], pn, kind, args.k, args.r)
                m = evaluate_scores(score_pair(zi, zt))
                perm_null[w][kind].append({
                    "combined_margin": m["combined_own_minus_other"],
                    "i2t_top1": m["i2t"]["top1"], "t2i_top1": m["t2i"]["top1"],
                })
    perm_summary = {}
    for w in windows:
        perm_summary[w] = {}
        for kind in ("paired_only", "paired_remove"):
            perm_summary[w][kind] = {
                key: _null_summary(
                    [r[key] for r in perm_null[w][kind]],
                    results[w][kind]["combined_own_minus_other"]
                    if key == "combined_margin" else results[w][kind][key.split("_")[0]]["top1"])
                for key in ("combined_margin", "i2t_top1", "t2i_top1")
            }

    lambdas = [float(x) for x in args.ridge_lambdas.split(",") if x]
    ridge = {}
    for w, idx in windows.items():
        ridge[w] = fit_cross_modal_ridge(image, text, tr, va, fit, idx, lambdas)
        ridge_test_margins = margins_from_records(ridge[w]["test"]["records"])
        for baseline in ("raw", "center"):
            ridge[w]["test"][f"delta_vs_{baseline}"] = boot_delta(
                margins[w][baseline], ridge_test_margins, boot_indices[w])

    checks = {}
    for w in windows:
        d = results[w]["common_remove"]["delta_vs_raw"]["combined"]
        checks[w] = {
            "point_ge_0.001": d["mean_delta"] >= 0.001,
            "ci95_low_gt_0": d["ci95"][0] > 0.0,
            "observed_delta": d["mean_delta"],
        }

    report = {
        "kind": "instance_subspace_d0",
        "input": {
            "features": str(args.features), "sha256": sha256_file(args.features),
            "feature_meta": str(args.feature_meta) if args.feature_meta else None,
            "feature_meta_json": (
                json.loads(Path(args.feature_meta).read_text(encoding="utf-8"))
                if args.feature_meta and Path(args.feature_meta).exists() else None),
            "image_key": args.image_key, "text_key": args.text_key,
        },
        "protocol": {
            "fit_rows": "seed123 train307+val102 within source512; sorted",
            "split_train": tr.tolist(), "split_val": va.tolist(),
            "source_holdout103": source_holdout.tolist(),
            "windows": {w: [int(v[0]), int(v[-1]) + 1] for w, v in windows.items()},
            "k": args.k, "r": args.r, "sensitivity": sens_values,
            "nulls": args.nulls, "bootstrap": args.bootstrap,
            "bootstrap_seed": 215, "random_projection_seed": 21501,
            "pairing_null_seed": 21502,
            "rank_ties": "worst position (>= own), from retrieval_geometry",
        },
        "subspace": subspace_summary,
        "results": results,
        "sensitivity": sensitivity,
        "random_projection_null": random_summary,
        "paired_covariance_permutation_null": perm_summary,
        "cross_modal_ridge": ridge,
        "h1_common_remove_checks": checks,
        "boundary": (
            "paired covariance is not human identity; finite-sample subspaces "
            "and query-bootstrap CIs are not independent training seeds; "
            "transductive evaluation is not used; no test-row fitting"),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(json.dumps({
        "output": str(out), "sha256": report["input"]["sha256"],
        "subspace": subspace_summary,
        "checks": checks,
        "ridge_lambda": {w: ridge[w]["lambda"] for w in ridge},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(min(8, torch.get_num_threads()))
    main()
