#!/usr/bin/env python3
"""Phase 0: offline semantic-anchor signature validation.

Builds shared spherical k-means anchors from cached train teacher poolers,
then evaluates relation signatures on an untouched eval stream.  This is a
read-only analysis tool: it does not construct a JEPA model, modify training,
or claim that unnamed clusters are human-named concepts.

Cache format: a torch file containing `image` and `text` tensors [N,D] from
`experiments/.../cache_teacher_poolers.py`.  Train-only statistics are used
for modality centering and optional joint PCA; eval is never fitted.

Example:
  python dev/probe_semantic_anchors.py \
    --train-cache /path/train.pt --eval-cache /path/eval.pt \
    --anchor-counts 16,32,64,128 --output /path/report.json \
    --anchor-output /path/anchors.pt
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F


def l2(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return F.normalize(x.float(), dim=-1, eps=eps)


def retrieval(q: torch.Tensor, k: torch.Tensor) -> dict:
    qn, kn = l2(q), l2(k)
    sim = qn @ kn.t()
    n = int(sim.size(0))
    if n < 2:
        return {"n": n}
    labels = torch.arange(n)
    own = sim.diag()
    other = (sim.sum(1) - own) / (n - 1)
    ranks_i = (sim > own.unsqueeze(1)).sum(1) + 1
    ranks_t = (sim.t() > own.unsqueeze(1)).sum(1) + 1
    return {
        "n": n,
        "chance_top1": 1.0 / n,
        "i2t_top1": float((sim.argmax(1) == labels).float().mean()),
        "t2i_top1": float((sim.argmax(0) == labels).float().mean()),
        "i2t_mrr": float((1.0 / ranks_i.float()).mean()),
        "t2i_mrr": float((1.0 / ranks_t.float()).mean()),
        "own_minus_other": float((own - other).mean()),
        "own_cos": float(own.mean()),
        "other_cos": float(other.mean()),
    }


def window_retrieval(q: torch.Tensor, k: torch.Tensor, size: int = 4) -> dict:
    n = int(q.size(0))
    if size < 2 or n < size:
        return {"window": size, "n_windows": 0}
    rows = [retrieval(q[s:s + size], k[s:s + size])
            for s in range(0, n - size + 1, size)]
    keys = ("i2t_top1", "t2i_top1", "own_minus_other")
    return {
        "window": size,
        "n_windows": len(rows),
        **{key: float(sum(r[key] for r in rows) / len(rows)) for key in keys},
    }


def kmeans_pp_init(x: torch.Tensor, m: int, gen: torch.Generator) -> torch.Tensor:
    """k-means++ initialization with cosine distance on normalized rows."""
    n = x.size(0)
    first = int(torch.randint(n, (1,), generator=gen).item())
    centers = [x[first]]
    min_dist2 = 2.0 - 2.0 * (x @ centers[0]).clamp(-1.0, 1.0)
    for _ in range(1, m):
        weights = min_dist2.clamp_min(1e-12)
        idx = int(torch.multinomial(weights, 1, generator=gen).item())
        centers.append(x[idx])
        dist2 = 2.0 - 2.0 * (x @ x[idx]).clamp(-1.0, 1.0)
        min_dist2 = torch.minimum(min_dist2, dist2)
    return l2(torch.stack(centers))


def spherical_kmeans(x: torch.Tensor, m: int, *, seed: int,
                     iterations: int, restarts: int,
                     return_assignments: bool = False) -> tuple[torch.Tensor, dict]:
    """Cosine-assignment k-means; returns normalized centroids and diagnostics."""
    if m < 1 or m > x.size(0):
        raise ValueError("anchor count must be in [1, n_rows]")
    best = None
    for restart in range(restarts):
        gen = torch.Generator().manual_seed(seed + 1009 * restart)
        centers = kmeans_pp_init(x, m, gen)
        for _ in range(iterations):
            sim = x @ centers.t()
            assign = sim.argmax(dim=1)
            new = torch.zeros_like(centers)
            new.index_add_(0, assign, x)
            counts = torch.bincount(assign, minlength=m)
            nonempty = counts > 0
            new[nonempty] = l2(new[nonempty])
            # Empty clusters keep their previous center; reported in diagnostics.
            new[~nonempty] = centers[~nonempty]
            if torch.allclose(new, centers, atol=1e-6, rtol=1e-6):
                centers = new
                break
            centers = new
        with torch.no_grad():
            sim = x @ centers.t()
            assign = sim.argmax(dim=1)
            inertia = float((2.0 - 2.0 * sim.gather(
                1, assign.unsqueeze(1)).squeeze(1)).sum())
        if best is None or inertia < best[0]:
            best = (inertia, centers.clone(), assign.clone())
    inertia, centers, assign = best
    return centers, {"inertia": inertia, "empty_clusters": int(
        m - len(torch.unique(assign))),
        **({"assignments": assign} if return_assignments else {})}


def pca_fit(x_i: torch.Tensor, x_t: torch.Tensor, dim: int) -> torch.Tensor:
    """Joint PCA on already modality-centered train rows; returns [D,dim]."""
    joint = torch.cat([x_i, x_t], dim=0)
    _, _, vh = torch.linalg.svd(joint, full_matrices=False)
    if dim > vh.size(0):
        raise ValueError("PCA dim exceeds available components")
    return vh[:dim].t()


def usage_stats(assign: torch.Tensor, m: int) -> dict:
    counts = torch.bincount(assign, minlength=m).float()
    total = counts.sum().clamp_min(1.0)
    p = counts / total
    active = counts > 0
    h = float(-(p[p > 0] * p[p > 0].log()).sum())
    return {
        "active": int(active.sum()),
        "coverage": float(active.float().mean()),
        "normalized_entropy": h / math.log(m) if m > 1 else None,
        "effective_anchors": float(math.exp(h)),
        "max_share": float(p.max()),
        "counts": [int(c) for c in counts.tolist()],
    }


def evaluate_space(name: str, train_i: torch.Tensor, train_t: torch.Tensor,
                   eval_i: torch.Tensor, eval_t: torch.Tensor,
                   anchor_counts: list[int], *, seed: int, iterations: int,
                   restarts: int, anchor_output: dict | None) -> list[dict]:
    train = l2(torch.cat([train_i, train_t], 0))
    rows = []
    direct = retrieval(eval_i, eval_t)
    row = {"space": name, "kind": "direct", "dim": int(eval_i.size(1)),
           "retrieval": direct, "g4": window_retrieval(eval_i, eval_t, 4)}
    rows.append(row)
    print(f"{name:10s} direct  d={eval_i.size(1):3d} "
          f"top1={direct['i2t_top1']:.3f}/{direct['t2i_top1']:.3f} "
          f"margin={direct['own_minus_other']:+.4f}", flush=True)

    n_i = train_i.size(0)
    for m in anchor_counts:
        centers, km_info = spherical_kmeans(
            train, m, seed=seed, iterations=iterations, restarts=restarts)
        with torch.no_grad():
            sig_i = eval_i @ centers.t()
            sig_t = eval_t @ centers.t()
            assign_i = sig_i.argmax(1)
            assign_t = sig_t.argmax(1)
            assign_all = torch.cat([assign_i, assign_t])
        ri = retrieval(sig_i, sig_t)
        row = {
            "space": name,
            "kind": "signature",
            "anchors": m,
            "kmeans": km_info,
            "retrieval": ri,
            "g4": window_retrieval(sig_i, sig_t, 4),
            "signature_pair_cos": float(F.cosine_similarity(
                l2(sig_i), l2(sig_t), dim=1).mean()),
            "usage_image": usage_stats(assign_i, m),
            "usage_text": usage_stats(assign_t, m),
            "usage_joint": usage_stats(assign_all, m),
        }
        # Modality dominance: each anchor's assigned train rows by modality.
        with torch.no_grad():
            train_sig_i = train_i @ centers.t()
            train_sig_t = train_t @ centers.t()
            tr_assign_i = train_sig_i.argmax(1)
            tr_assign_t = train_sig_t.argmax(1)
            mean_i = train_sig_i.mean(0)
            mean_t = train_sig_t.mean(0)
            mean_joint = torch.cat([train_sig_i, train_sig_t], 0).mean(0)
            centered = {
                "per_modality_train_mean": {
                    "retrieval": retrieval(sig_i - mean_i, sig_t - mean_t),
                    "g4": window_retrieval(
                        sig_i - mean_i, sig_t - mean_t, 4),
                },
                "joint_train_mean": {
                    "retrieval": retrieval(
                        sig_i - mean_joint, sig_t - mean_joint),
                    "g4": window_retrieval(
                        sig_i - mean_joint, sig_t - mean_joint, 4),
                },
            }
        ci = torch.bincount(tr_assign_i, minlength=m)
        ct = torch.bincount(tr_assign_t, minlength=m)
        total = (ci + ct).clamp_min(1).float()
        purity = torch.maximum(ci, ct).float() / total
        row["modality_dominance"] = {
            "mean_max_fraction": float(purity.mean()),
            "image_dominated_>=0.8": int(((ci.float() / total) >= 0.8).sum()),
            "text_dominated_>=0.8": int(((ct.float() / total) >= 0.8).sum()),
            "mixed_both>=0.2": int(((ci.float() / total >= 0.2)
                                    & (ct.float() / total >= 0.2)).sum()),
            "train_counts_image": [int(x) for x in ci.tolist()],
            "train_counts_text": [int(x) for x in ct.tolist()],
        }
        row["signature_centering_ablation"] = centered
        rows.append(row)
        u = row["usage_joint"]
        print(f"{name:10s} anchors={m:3d} "
              f"top1={ri['i2t_top1']:.3f}/{ri['t2i_top1']:.3f} "
              f"mrr={ri['i2t_mrr']:.3f} margin={ri['own_minus_other']:+.4f} "
              f"cover={u['coverage']:.2f} eff={u['effective_anchors']:.1f} "
              f"maxshare={u['max_share']:.2f}", flush=True)
        if anchor_output is not None:
            anchor_output[f"{name}__m{m}"] = {
                "centers": centers.cpu(),
                "kmeans": km_info,
            }
    return rows


def paired_bridge_eval(train_i: torch.Tensor, train_t: torch.Tensor,
                       eval_i: torch.Tensor, eval_t: torch.Tensor,
                       counts: list[int], *, seed: int, iterations: int,
                       restarts: int) -> list[dict]:
    """Ablation: modality-specific anchors + train-only linear bridge.

    This is not the shared-anchor proposal.  It measures whether relation
    signatures retain enough paired information after a supervised bridge.
    Ridge is fitted on train pairs only and evaluated on untouched eval.
    """
    rows = []
    for m in counts:
        ci, info_i = spherical_kmeans(
            train_i, m, seed=seed, iterations=iterations, restarts=restarts)
        ct, info_t = spherical_kmeans(
            train_t, m, seed=seed + 17, iterations=iterations,
            restarts=restarts)
        si = train_i @ ci.t()
        st = train_t @ ct.t()
        # Standardize each signature dimension on train; ridge maps I->T sig.
        sm, ss = si.mean(0), si.std(0, unbiased=False).clamp_min(1e-6)
        tm, ts = st.mean(0), st.std(0, unbiased=False).clamp_min(1e-6)
        x = (si - sm) / ss
        y = (st - tm) / ts
        lam = 10.0
        w = torch.linalg.solve(
            x.t() @ x + lam * torch.eye(m), x.t() @ y)
        with torch.no_grad():
            ei = (eval_i @ ci.t() - sm) / ss
            et = eval_t @ ct.t()
            pred_t = ei @ w * ts + tm
        ri = retrieval(pred_t, et)
        row = {
            "kind": "modality_specific_bridge",
            "anchors_per_modality": m,
            "ridge_lambda": lam,
            "retrieval": ri,
            "g4": window_retrieval(pred_t, et, 4),
            "image_kmeans": info_i,
            "text_kmeans": info_t,
            "boundary": "Supervised train-only I-signature -> T-signature "
                        "ridge; not zero-training and not shared anchors.",
        }
        rows.append(row)
        print(f"bridge m={m:3d} top1={ri['i2t_top1']:.3f}/"
              f"{ri['t2i_top1']:.3f} mrr={ri['i2t_mrr']:.3f} "
              f"margin={ri['own_minus_other']:+.4f}", flush=True)
    return rows


def paired_event_anchor_eval(train_i: torch.Tensor, train_t: torch.Tensor,
                             eval_i: torch.Tensor, eval_t: torch.Tensor,
                             counts: list[int], *, seed: int, iterations: int,
                             restarts: int, anchor_output: dict | None = None) -> list[dict]:
    """Paired-event anchors: one event coordinate, one prototype per modality.

    Pair-level k-means defines event clusters from train pairs.  For cluster j,
    image/text prototypes are separate centroids linked by the same event id.
    This avoids assuming raw image/text vectors share spherical clusters.
    """
    rows = []
    pair_rows = l2(torch.cat([train_i, train_t], dim=1))
    for m in counts:
        _, info = spherical_kmeans(
            pair_rows, m, seed=seed, iterations=iterations, restarts=restarts,
            return_assignments=True)
        assign = info["assignments"]
        prototypes_i = torch.zeros(m, train_i.size(1))
        prototypes_t = torch.zeros(m, train_t.size(1))
        for j in range(m):
            mask = assign == j
            if bool(mask.any()):
                prototypes_i[j] = l2(train_i[mask].mean(0, keepdim=True))[0]
                prototypes_t[j] = l2(train_t[mask].mean(0, keepdim=True))[0]
        sig_i = eval_i @ prototypes_i.t()
        sig_t = eval_t @ prototypes_t.t()
        ri = retrieval(sig_i, sig_t)
        row = {
            "kind": "paired_event_anchors",
            "anchors": m,
            "retrieval": ri,
            "g4": window_retrieval(sig_i, sig_t, 4),
            "usage_image": usage_stats(sig_i.argmax(1), m),
            "usage_text": usage_stats(sig_t.argmax(1), m),
            "cluster_sizes": torch.bincount(assign, minlength=m).tolist(),
            "boundary": "Event ids are train-pair clusters; each id has separate "
                        "image/text prototypes. Event naming and causal meaning "
                        "are not established.",
        }
        rows.append(row)
        print(f"paired-event m={m:3d} top1={ri['i2t_top1']:.3f}/"
              f"{ri['t2i_top1']:.3f} mrr={ri['i2t_mrr']:.3f} "
              f"margin={ri['own_minus_other']:+.4f}", flush=True)
        if anchor_output is not None:
            anchor_output[f"paired_event__m{m}"] = {
                "image_centers": prototypes_i,
                "text_centers": prototypes_t,
            }
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-cache", required=True)
    p.add_argument("--eval-cache", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--anchor-output")
    p.add_argument("--anchor-counts", default="16,32,64,128")
    p.add_argument("--pca-dims", default="0,256",
                   help="0=768 hub; additional joint PCA dims, e.g. 256")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--kmeans-iters", type=int, default=30)
    p.add_argument("--kmeans-restarts", type=int, default=2)
    p.add_argument("--paired-bridge", action="store_true",
                   help="额外测试模态独立锚点 + train-only ridge 桥接")
    p.add_argument("--paired-events", action="store_true",
                   help="额外测试配对事件簇 + 分模态原型元组")
    args = p.parse_args()

    train_blob = torch.load(args.train_cache, map_location="cpu", weights_only=False)
    eval_blob = torch.load(args.eval_cache, map_location="cpu", weights_only=False)
    xi, xt = train_blob["image"].float(), train_blob["text"].float()
    ei, et = eval_blob["image"].float(), eval_blob["text"].float()
    if xi.shape != xt.shape or ei.shape != et.shape:
        raise ValueError("当前缓存要求图像/文本同形 [N,D]")
    if xi.size(1) != ei.size(1):
        raise ValueError("train/eval 教师维度不一致")

    mi, mt = xi.mean(0), xt.mean(0)
    xic, xtc = xi - mi, xt - mt
    eic, etc = ei - mi, et - mt
    counts = [int(x) for x in args.anchor_counts.split(",") if x.strip()]
    pca_dims = [int(x) for x in args.pca_dims.split(",") if x.strip()]
    anchor_bank = {
        "version": f"offline-seed{args.seed}",
        "teacher_dim": int(xi.size(1)),
        "center_image": mi,
        "center_text": mt,
        "pca": {},
        "anchors": {},
        "boundary": "Unnamed k-means prototypes, not human-labeled concepts; "
                    "train-only fitting; eval untouched.",
    }
    results = []
    for dim in pca_dims:
        if dim == 0:
            name = "hub768"
            ti, tt = l2(xic), l2(xtc)
            vi, vt = l2(eic), l2(etc)
        else:
            name = f"pca{dim}"
            proj = pca_fit(xic, xtc, dim)
            anchor_bank["pca"][str(dim)] = proj
            ti, tt = l2(xic @ proj), l2(xtc @ proj)
            vi, vt = l2(eic @ proj), l2(etc @ proj)
        results.extend(evaluate_space(
            name, ti, tt, vi, vt, counts, seed=args.seed,
            iterations=args.kmeans_iters, restarts=args.kmeans_restarts,
            anchor_output=anchor_bank["anchors"]))
        if args.paired_bridge and dim == 0:
            results.extend(paired_bridge_eval(
                ti, tt, vi, vt, counts, seed=args.seed,
                iterations=args.kmeans_iters, restarts=args.kmeans_restarts))
        if args.paired_events and dim == 0:
            results.extend(paired_event_anchor_eval(
                ti, tt, vi, vt, counts, seed=args.seed,
                iterations=args.kmeans_iters, restarts=args.kmeans_restarts,
                anchor_output=anchor_bank["anchors"]))

    report = {
        "kind": "semantic_anchor_phase0",
        "train_n": int(xi.size(0)),
        "eval_n": int(ei.size(0)),
        "seed": args.seed,
        "anchor_counts": counts,
        "protocol": (
            "Per-modality train mean centering + L2. Joint PCA, when requested, "
            "is fitted on centered train rows only. Spherical k-means is fitted "
            "on pooled train image+text rows; all metrics use eval only. "
            "All M values are predeclared ablations, not selected on eval."),
        "methods": results,
        "boundary": (
            "Unnamed k-means prototypes test shared reference coverage and "
            "retrieval, not semantic naming, grounding, causality, or student Z "
            "alignment. Bootstrap intervals and multi-seed stability are not "
            "provided by this script. Anchor dominance is descriptive."),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.anchor_output:
        Path(args.anchor_output).parent.mkdir(parents=True, exist_ok=True)
        torch.save(anchor_bank, args.anchor_output)
    print(f"SAVED {args.output}", flush=True)
    if args.anchor_output:
        print(f"SAVED anchors {args.anchor_output}", flush=True)


if __name__ == "__main__":
    main()
