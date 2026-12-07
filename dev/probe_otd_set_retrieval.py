#!/usr/bin/env python3
"""OT-D phase-A read-only set matching on paired token Z (general checkpoint).

This implements the fixed dual-dustbin, fixed-margin, truncated log-Sinkhorn
score from .trae/ot-dustbin-correspondence-handoff.md. It is not a training
loss and does not modify the reader. Each text query is scored against every
candidate image; lower normalized transport cost is better.

Usage:
  python dev/probe_otd_set_retrieval.py CKPT MANIFEST --samples 32 \
      --skip 0 --output otd.json

The raw variant is the primary fixed-cost probe. Sequence/global centering are
diagnostic controls; global centering is transductive. No epsilon/T/dustbin
sweep is performed by this script.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob  # noqa: E402


def normalize_rows(x):
    return F.normalize(x.float(), dim=-1, eps=1e-12)


def sinkhorn_dustbin(cost, epsilon=0.5, iters=20, dustbin_q=1.0,
                     dustbin_s=1.0):
    """Batched augmented transport for one query against B sources.

    cost: [B,nq,ns] in fp32. Returns P and finite-iteration diagnostics.
    Row/col masses are a=[1]*nq+[ns], b=[1]*ns+[nq].
    """
    b, nq, ns = cost.shape
    device = cost.device
    dtype = torch.float32
    cq = torch.full((b, nq, 1), float(dustbin_q), dtype=dtype, device=device)
    cs = torch.full((b, 1, ns), float(dustbin_s), dtype=dtype, device=device)
    zero = torch.zeros(b, 1, 1, dtype=dtype, device=device)
    aug = torch.cat([
        torch.cat([cost.float(), cq], dim=2),
        torch.cat([cs, zero], dim=2),
    ], dim=1)
    log_k = -aug / float(epsilon)
    log_a = torch.cat([
        torch.zeros(nq, dtype=dtype, device=device),  # log(1)=0
        torch.tensor([math.log(float(ns))], dtype=dtype, device=device),
    ]).unsqueeze(0)
    log_b = torch.cat([
        torch.zeros(ns, dtype=dtype, device=device),  # log(1)=0
        torch.tensor([math.log(float(nq))], dtype=dtype, device=device),
    ]).unsqueeze(0)
    f = torch.zeros(b, nq + 1, dtype=dtype, device=device)
    g = torch.zeros(b, ns + 1, dtype=dtype, device=device)
    for _ in range(int(iters)):
        f = log_a - torch.logsumexp(log_k + g[:, None, :], dim=-1)
        g = log_b - torch.logsumexp(log_k + f[:, :, None], dim=-2)
    p = torch.exp(log_k + f[:, :, None] + g[:, None, :])
    row = p.sum(-1)
    col = p.sum(-2)
    row_res = (row - log_a.exp()).abs().sum(-1) / float(nq + ns)
    col_res = (col - log_b.exp()).abs().sum(-1) / float(nq + ns)
    rmar = torch.maximum(row_res, col_res)
    match = p[:, :nq, :ns].sum(dim=(1, 2))
    q_unmatched = p[:, :nq, ns].sum(-1)
    s_unmatched = p[:, nq, :ns].sum(-1)
    pdd = p[:, nq, ns]
    real_cost = (p[:, :nq, :ns] * cost).sum(dim=(1, 2))
    total_cost = (real_cost + float(dustbin_q) * q_unmatched
                  + float(dustbin_s) * s_unmatched) / float(nq + ns)
    return {
        "cost": total_cost,
        "match_mass": match,
        "q_coverage": match / float(nq),
        "s_coverage": match / float(ns),
        "q_unmatched_fraction": q_unmatched / float(nq),
        "s_unmatched_fraction": s_unmatched / float(ns),
        "dummy_dummy_mass": pdd,
        "marginal_residual": rmar,
        "nonfinite": (~torch.isfinite(p)).sum(dim=(1, 2)),
    }


def permutation_test(sim, draws=1024, seed=20261207):
    n = sim.size(0)
    own = sim.diag()
    other = (sim.sum(1) - own) / (n - 1)
    observed = own - other
    gen = torch.Generator(device="cpu").manual_seed(seed)
    row_sum = sim.sum(1)
    null = []
    for _ in range(draws):
        perm = torch.randperm(n, generator=gen)
        own_perm = sim[torch.arange(n), perm]
        other_perm = (row_sum - own_perm) / (n - 1)
        null.append(float((own_perm - other_perm).mean()))
    null_t = torch.tensor(null)
    obs = float(observed.mean())
    return {
        "draws": draws,
        "observed_own_minus_other": obs,
        "null_mean": float(null_t.mean()),
        "null_std": float(null_t.std(unbiased=False)),
        "p_ge_observed": float((null_t >= obs).float().mean()),
    }


def retrieval_from_scores(sim, cost=None):
    n = sim.size(0)
    labels = torch.arange(n)
    own = sim.diag()
    other = (sim.sum(1) - own) / (n - 1)
    order = sim.argsort(dim=1, descending=True)
    out = {
        "n": n,
        "i2t_top1": float((sim.argmax(1) == labels).float().mean()),
        "t2i_top1": float((sim.argmax(0) == labels).float().mean()),
        "own_score_mean": float(own.mean()),
        "other_score_mean": float(other.mean()),
        "own_minus_other": float((own - other).mean()),
        "own_rank_mean_zero_best": float((sim > own[:, None]).sum(1).float().mean()),
        "own_better_than_other_count": int((own > other).sum()),
        "i2t_top3": float((order[:, :3] == labels[:, None]).any(1).float().mean()),
    }
    if cost is not None:
        c_own = cost.diag()
        c_other = (cost.sum(1) - c_own) / (n - 1)
        out.update({
            "own_transport_cost": float(c_own.mean()),
            "other_transport_cost": float(c_other.mean()),
            # Positive means correct pair is cheaper than the mean other pair.
            "other_minus_own_cost": float((c_other - c_own).mean()),
            "cost_own_better_count": int((c_own < c_other).sum()),
        })
    out["label_permutation"] = permutation_test(sim)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--shuffle-buffer", type=int, default=0)
    ap.add_argument("--split", choices=["eval", "train"], default="eval")
    ap.add_argument("--epsilon", type=float, default=0.5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--dustbin-q", type=float, default=1.0)
    ap.add_argument("--dustbin-s", type=float, default=1.0)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA 与真实 checkpoint")
    device = torch.device("cuda")
    cfg, tok, model = build_model(load_blob(a.ckpt), device, eval_mode=True)
    model.to(dtype=torch.bfloat16).eval()
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    gen = mixture_iterator(
        manifest[a.split], tok, tok.pad_id, cfg.text_len, cfg.image_size,
        seed=a.seed, shuffle_buffer=a.shuffle_buffer,
        include_source=True, augment=False)
    for _ in range(a.skip):
        next(gen)
    images, texts, sources = [], [], []
    with torch.no_grad():
        for _ in range(a.samples):
            img, ids, source = next(gen)
            img = img.unsqueeze(0).to(device, dtype=torch.bfloat16)
            ids = torch.as_tensor(ids).unsqueeze(0).to(device)
            zi, vi = model.image_online(img)
            zt, vt = model.text_online(ids, pad_id=tok.pad_id)
            images.append(zi[vi].float())
            texts.append(zt[vt].float())
            sources.append(source)

    variants = {
        "raw": (False, False),
        "sequence_center": (True, False),
        "global_center": (False, True),
    }
    global_image_mean = torch.cat(images).mean(0, keepdim=True)
    global_text_mean = torch.cat(texts).mean(0, keepdim=True)
    out = {
        "ckpt": a.ckpt, "split": a.split, "samples": a.samples,
        "seed": a.seed, "skip": a.skip, "shuffle_buffer": a.shuffle_buffer,
        "sources": sorted(set(sources)),
        "transport": {"epsilon": a.epsilon, "iters": a.iters,
                      "dustbin_q": a.dustbin_q, "dustbin_s": a.dustbin_s,
                      "mass_a": "[1]*nq+[ns]", "mass_b": "[1]*ns+[nq]",
                      "score": "-J; J includes real and dustbin costs divided by nq+ns"},
        "text_token_counts": [int(x.size(0)) for x in texts],
        "image_token_counts": [int(x.size(0)) for x in images],
        "variants": {},
    }
    for variant, (seq_center, global_center) in variants.items():
        ii, tt = [], []
        for x in images:
            if seq_center:
                x = x - x.mean(0, keepdim=True)
            if global_center:
                x = x - global_image_mean
            ii.append(normalize_rows(x))
        for x in texts:
            if seq_center:
                x = x - x.mean(0, keepdim=True)
            if global_center:
                x = x - global_text_mean
            tt.append(normalize_rows(x))
        n = len(ii)
        costs = torch.empty(n, n)
        diags = []
        with torch.no_grad():
            for i in range(n):
                nq, ns = tt[i].size(0), ii[0].size(0)
                # [nq,ns] cosine cost for each image candidate. All image
                # sources in this data path have equal length.
                cost = 1.0 - torch.einsum(
                    "qd,bjd->bqj", tt[i], torch.stack(ii))
                result = sinkhorn_dustbin(
                    cost, epsilon=a.epsilon, iters=a.iters,
                    dustbin_q=a.dustbin_q, dustbin_s=a.dustbin_s)
                costs[i] = result["cost"].cpu()
                for j in range(n):
                    diags.append({
                        "query": i, "candidate": j,
                        **{k: float(v[j].cpu()) for k, v in result.items()},
                    })
        scores = retrieval_from_scores(-costs, cost=costs)
        finite = torch.isfinite(costs)
        own_diag = [d for d in diags if d["query"] == d["candidate"]]
        scores["own_pair_transport_mean"] = {
            "marginal_residual": sum(d["marginal_residual"] for d in own_diag) / n,
            "match_mass": sum(d["match_mass"] for d in own_diag) / n,
            "q_coverage": sum(d["q_coverage"] for d in own_diag) / n,
            "s_coverage": sum(d["s_coverage"] for d in own_diag) / n,
            "q_unmatched_fraction": sum(d["q_unmatched_fraction"] for d in own_diag) / n,
            "s_unmatched_fraction": sum(d["s_unmatched_fraction"] for d in own_diag) / n,
        }
        scores["all_pair_marginal_residual_mean"] = sum(
            d["marginal_residual"] for d in diags) / len(diags)
        scores["all_pair_marginal_residual_max"] = max(
            d["marginal_residual"] for d in diags)
        scores["nonfinite_pair_count"] = int((~finite).sum())
        out["variants"][variant] = {"retrieval": scores, "pair_diagnostics": diags}
    out["boundary"] = (
        "Fixed-cost truncated Sinkhorn is a descriptive set matcher, not a "
        "learned grounding or training objective. Finite T does not satisfy "
        "exact margins; inspect marginal_residual. Global centering uses all "
        "candidates and is transductive. Label permutation tests identity "
        "against random correspondence only; duplicate captions, false "
        "negatives, length confounding and semantic mismatch are not audited. "
        "No claim of convergence, mutual information or full retrieval."
    )
    Path(a.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    compact = {}
    for variant, v in out["variants"].items():
        r = v["retrieval"]
        compact[variant] = {k: r.get(k) for k in (
            "i2t_top1", "t2i_top1", "own_minus_other", "other_minus_own_cost",
            "own_rank_mean_zero_best", "cost_own_better_count",
            "all_pair_marginal_residual_mean", "all_pair_marginal_residual_max",
            "own_pair_transport_mean", "label_permutation")}
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
