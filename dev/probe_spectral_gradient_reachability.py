#!/usr/bin/env python3
"""Spectral loss gradient reachability on real B=1 microbatches.

Usage:
  python dev/probe_spectral_gradient_reachability.py CKPT MANIFEST --output out.json

For each modality this builds the same detached-history/current-block moments as
an optimizer window, then measures:
  dL/dSigma, dL/dZ_current, representative and full-trainable dL/dtheta.
It also reports global C, within-sequence W and between-sequence B spectrum
geometry. No optimizer step, EMA update, checkpoint write or training mutation.

The probe is deliberately not a historical optimizer attribution: eval batches
and counterfactual losses need not match the run that produced the checkpoint.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.common.ckpt import build_model, load_blob, step_of  # noqa: E402
from dev.probe_loss_update_attribution import _param_map  # noqa: E402
from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from model.cumulative_memory import (  # noqa: E402
    aggregate,
    chan_merge,
    minimum_pr_spectral_from_moments,
    rank_adaptive_spectral_from_moments,
    spectral_from_moments,
    trace_normalized_spectral_from_moments,
    var_from_moments,
)
from training.losses import maybe_autocast  # noqa: E402


def _finite_float(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _norm(tensor):
    if tensor is None:
        return None
    return _finite_float(tensor.detach().float().norm())


def _cosine_tensors(a, b):
    if a is None or b is None:
        return None
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    na, nb = float(af.norm()), float(bf.norm())
    if not math.isfinite(na + nb) or na <= 1e-12 or nb <= 1e-12:
        return None
    return _finite_float(torch.dot(af, bf) / (na * nb))


def _flat_grad(grads):
    if grads is None:
        return None
    total = 0.0
    found = False
    for grad in grads:
        if grad is not None:
            total += float(grad.detach().float().square().sum())
            found = True
    return math.sqrt(total) if found else 0.0


def project_gradient_on_row_space(grad, residual, rel_tol=1e-5):
    """Project per-row gradients onto the span of residual rows.

    ``residual`` is [N,d] whose row vectors define S; ``grad`` is [N,d] with
    one gradient row per current token.  The projection is applied to each
    gradient vector in R^d, not to the N×d gradient matrix as a whole.  Thus
    ``off_space_fraction`` measures directions unavailable from the current
    residual span, not the trivial rank<=N bound on the gradient matrix.

    Rank is numerical and explicitly thresholded by singular values.  It is
    not a claim of exact rank or of encoder-parameter reachability.
    """
    g = grad.detach().float()
    r = residual.detach().float()
    if g.ndim != 2 or r.ndim != 2 or g.shape != r.shape:
        raise ValueError(f"grad/residual must share [N,d] shape, got {g.shape}, {r.shape}")
    if g.numel() == 0:
        return {"status": "EMPTY", "rank": 0, "off_space_fraction": None}
    if not (bool(torch.isfinite(g).all()) and bool(torch.isfinite(r).all())):
        return {"status": "NONFINITE", "rank": None, "off_space_fraction": None}
    total = float(g.square().sum())
    if total <= 1e-30:
        return {"status": "ZERO_GRAD", "rank": 0, "off_space_fraction": None,
                "grad_sq_norm": total}
    residual_sq = float(r.square().sum())
    if r.shape[0] == 0 or residual_sq <= 1e-24:
        return {"status": "ZERO_RESIDUAL", "rank": 0,
                "residual_sq_norm": residual_sq,
                "off_space_fraction": 1.0, "grad_sq_norm": total}
    _u, s, vh = torch.linalg.svd(r, full_matrices=False)
    smax = float(s[0]) if s.numel() else 0.0
    threshold = max(rel_tol * smax, 1e-12 * math.sqrt(residual_sq))
    rank = int((s > threshold).sum())
    q = vh[:rank].t() if rank else vh[:0].t()  # [d,rank] basis
    projected = (g @ q) @ q.t() if rank else torch.zeros_like(g)
    off_sq = float((g - projected).square().sum())
    projected_sq = float(projected.square().sum())
    # The two are orthogonal up to SVD roundoff; report both rather than
    # silently forcing their sum to equal total.
    return {
        "status": "OK", "rank": rank, "rel_tol": rel_tol,
        "residual_singular_values_first8": [float(x) for x in s[:8]],
        "grad_sq_norm": total, "projected_sq_norm": projected_sq,
        "off_space_sq_norm": off_sq,
        "off_space_fraction": max(0.0, min(1.0, off_sq / total)),
        "projected_fraction": max(0.0, min(1.0, projected_sq / total)),
    }


def _spectrum(n, C, g=None, r_max=None):
    """Descriptive geometry of an already computed unnormalized Gram."""
    d = int(C.size(0))
    n_value = max(float(n.detach()), 1.0)
    cov = (C.detach().float() / n_value)
    cov = 0.5 * (cov + cov.t())
    trace = float(cov.diagonal().sum())
    out = {
        "n": _finite_float(n), "g": g, "d": d,
        "r_max": r_max, "trace_over_d": trace / d,
        "status": "VALID",
        "std_median": None, "dead_fraction_below_0.02": None,
        "top1": None, "pr": None, "rank99": None,
        "eig_first16": None,
    }
    var = cov.diagonal().clamp_min(0)
    std = var.sqrt()
    out["std_median"] = _finite_float(std.median())
    out["dead_fraction_below_0.02"] = _finite_float((std < 0.02).float().mean())
    if not math.isfinite(trace) or trace <= 1e-12:
        out["status"] = "INVALID_ZERO_OR_NONFINITE_TRACE"
        return out
    eigs = torch.linalg.eigvalsh(cov).clamp_min(0).flip(0)
    total = eigs.sum()
    sq = eigs.square().sum()
    if float(sq) <= 0 or not bool(torch.isfinite(eigs).all()):
        out["status"] = "INVALID_SPECTRUM"
        return out
    out.update({
        "status": "VALID",
        "top1": _finite_float(eigs[0] / total),
        "pr": _finite_float(total.square() / sq),
        "rank99": int((eigs.cumsum(0) < 0.99 * total).sum() + 1),
        "eig_first16": [_finite_float(x) for x in eigs[:16]],
    })
    return out


def _within_gram(z, valid):
    """Sum of per-sequence centered Grams; preserves the current-block graph."""
    zf = z.float()
    W = zf.new_zeros(zf.size(-1), zf.size(-1))
    counts = []
    for b in range(zf.size(0)):
        rows = zf[b][valid[b]]
        n = int(rows.size(0))
        if n == 0:
            continue
        centered = rows - rows.mean(dim=0, keepdim=True)
        W = W + centered.t() @ centered
        counts.append(n)
    return W, len(counts), counts


def _merge(hist, n, mu, C, W, G):
    if hist is None:
        return n, mu, C, W, G
    nh, mh, Ch, Wh, Gh = hist
    n2, mu2, C2 = chan_merge(nh.detach(), mh.detach(), Ch.detach(), n, mu, C)
    return n2, mu2, C2, Wh.detach() + W, Gh.detach() + G


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--samples", type=int, default=4,
                    help="number of consecutive B=1 microbatches; default 4")
    ap.add_argument("--seed", type=int, default=123,
                    help="data seed; with shuffle_buffer=0 eval order may be unchanged")
    ap.add_argument("--skip", type=int, default=0,
                    help="number of initial eval samples to discard before recording; not used in moments")
    ap.add_argument("--step", type=int, default=30)
    ap.add_argument("--total-steps", type=int, default=100)
    ap.add_argument("--full-norm-losses", default="gauss,escape,tn,mpr32",
                    help="comma-separated global losses for all-trainable grad norms; empty disables")
    ap.add_argument("--projection-rel-tol", type=float, default=1e-5,
                    help="singular-value rank threshold relative to max for row-space projection")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA；模型按 bf16 加载，矩和梯度统计使用 fp32")

    device = torch.device("cuda")
    blob = load_blob(a.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.to(dtype=torch.bfloat16)
    raw = model
    pad_id = tok.pad_id
    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    gen = mixture_iterator(man["eval"], tok, pad_id, cfg.text_len, cfg.image_size,
                          seed=a.seed, shuffle_buffer=0, include_source=True,
                          augment=False)
    for _ in range(a.skip):
        next(gen)
    pmap = _param_map(raw)
    # Frozen SigLIP/anchor tensors are valid model parameters but cannot be
    # differentiated targets; allow_unused only handles trainable disconnected
    # parameters, so filter on requires_grad first.
    rep_names = [name for name, p in pmap.items() if p.requires_grad]
    rep_params = [pmap[name] for name in rep_names]
    trainable = [p for p in raw.parameters() if p.requires_grad]
    full_norm_losses = {x.strip() for x in a.full_norm_losses.split(",") if x.strip()}

    histories = {"image": None, "text": None}
    records = []
    torch.cuda.reset_peak_memory_stats(device)
    for sample_index in range(a.samples):
        img, ids, source = next(gen)
        img = img.unsqueeze(0).to(device, dtype=torch.bfloat16)
        ids = torch.as_tensor(ids).unsqueeze(0).to(device)
        sample = {"micro": sample_index, "source": source, "modalities": {}}

        with maybe_autocast(device):
            zi, vi = raw.image_online(img)
            zt, vt = raw.text_online(ids, pad_id=pad_id)

        for mod, z, valid in (("image", zi, vi), ("text", zt, vt)):
            valid = valid.to(device=device, dtype=torch.bool)
            rows = z[valid]
            n, mu, C, _, _ = aggregate(rows)
            W, G, counts = _within_gram(z, valid)
            G = n.new_tensor(float(G))
            n_win, mu_win, C_win, W_win, G_win = _merge(
                histories[mod], n, mu, C, W, G)
            n_value = float(n_win.detach())
            g_value = float(G_win.detach())
            d = int(C.size(0))
            r_global = min(d, max(int(n_value) - 1, 0))
            # Each nonempty sequence contributes n_g-1 degrees of freedom, so
            # sum_g(n_g-1)=N-G exactly; no per-sequence count history is needed
            # for this loose rank upper bound (it need not equal actual rank).
            r_within = min(d, max(int(n_value - g_value), 0))
            B_win = C_win - W_win
            spectra = {
                "global_C": _spectrum(n_win, C_win, g=g_value, r_max=r_global),
                "within_W": _spectrum(n_win, W_win, g=g_value, r_max=r_within),
                "between_B": _spectrum(
                    n_win, B_win, g=g_value,
                    r_max=min(d, max(int(g_value) - 1, 0))),
            }

            losses = {}
            if n_value >= 2:
                losses["gauss"] = spectral_from_moments(n_win, C_win, "gauss")
                losses["escape"] = var_from_moments(n_win, C_win, tau=1.0)
                losses["tn"], tn_valid = trace_normalized_spectral_from_moments(
                    n_win, C_win)
                losses["mpr32"], mpr_info = minimum_pr_spectral_from_moments(
                    n_win, C_win, r_cap=32)
            else:
                tn_valid, mpr_info = False, {"valid": False, "r": 0, "pr": None}
            within_valid = False
            if r_within > 0:
                losses["within_gauss"], _, within_valid = \
                    rank_adaptive_spectral_from_moments(
                        n_win, W_win, r=r_within)

            loss_records = {}
            gradient_vectors = {}
            pairwise_cosines = {}
            for name, loss in losses.items():
                is_within = name == "within_gauss"
                matrix = W_win if is_within else C_win
                # W is built from the full padded Z before boolean selection;
                # global C uses only selected rows. Use the actual graph node
                # needed by each loss so allow_unused does not report false zeros.
                z_target = z if is_within else rows
                grad_targets = [matrix, z_target] + rep_params
                grads = torch.autograd.grad(
                    loss, grad_targets, retain_graph=True, allow_unused=True)
                g_matrix, g_rows = grads[0], grads[1]
                gradient_vectors[name] = (g_matrix, g_rows)
                rep_grads = grads[2:]
                full_norm = None
                if name in full_norm_losses and not is_within:
                    all_grads = torch.autograd.grad(
                        loss, trainable, retain_graph=True, allow_unused=True)
                    full_norm = _flat_grad(all_grads)

                predicted_rel_error = None
                if not is_within and g_matrix is not None and g_rows is not None:
                    # dL/dx_i = (2/n)(x_i-mu)^T (dL/dSigma), Sigma=C/n.
                    R = rows.float() - mu_win.detach()
                    g_sigma = g_matrix.detach().float() * n_value
                    predicted = (2.0 / n_value) * (R @ g_sigma)
                    predicted = predicted.detach()
                    actual = g_rows.detach().float()
                    denom = max(float(actual.norm()),
                                float(predicted.norm()), 1e-12)
                    predicted_rel_error = float(
                        (actual - predicted).norm() / denom)

                loss_records[name] = {
                    "loss": _finite_float(loss.detach()),
                    "valid": (within_valid if is_within else
                              tn_valid if name == "tn" else
                              mpr_info["valid"] if name == "mpr32" else None),
                    "dL_dC_norm": _norm(g_matrix),
                    "dL_dSigma_norm": (
                        _norm(g_matrix * n_value) if g_matrix is not None else None),
                    "dL_dZ_current_norm": _norm(g_rows),
                    "dL_dZ_current_rows": int(rows.size(0)),
                    "dL_dZ_target": "full_padded_Z" if is_within else "valid_rows",
                    "current_residual_to_merged_mean_norm": (
                        _norm(rows.float() - mu_win.detach())
                        if not is_within else None),
                    "gradient_row_space_projection": (
                        project_gradient_on_row_space(
                            g_rows, rows.float() - mu_win.detach(),
                            rel_tol=a.projection_rel_tol)
                        if not is_within and g_rows is not None else None),
                    "grad_vs_residual_formula_rel_error": predicted_rel_error,
                    "representative_param_grad_norm": {
                        pname: _norm(grad)
                        for pname, grad in zip(rep_names, rep_grads)},
                    "full_trainable_grad_norm": full_norm,
                }

            global_names = [name for name in losses if name != "within_gauss"]
            for i, name_a in enumerate(global_names):
                for name_b in global_names[i + 1:]:
                    ca, za = gradient_vectors[name_a]
                    cb, zb = gradient_vectors[name_b]
                    pairwise_cosines[f"{name_a}__{name_b}"] = {
                        "C": _cosine_tensors(ca, cb),
                        "Z_current": _cosine_tensors(za, zb),
                    }

            sample["modalities"][mod] = {
                "n_current": int(n.detach()),
                "n_window": n_value,
                "sequences_current": int(G.detach()),
                "sequences_window": g_value,
                "counts_current": counts,
                "r_within_window_upper": r_within,
                "spectra": spectra,
                "losses": loss_records,
                "pairwise_cosines": pairwise_cosines,
            }
            histories[mod] = (
                n_win.detach(), mu_win.detach(), C_win.detach(),
                W_win.detach(), G_win.detach())
            del rows, C, W, C_win, W_win, B_win, losses

        records.append(sample)
        print(json.dumps({
            "micro": sample_index,
            "image": {m: {k: v["dL_dZ_current_norm"] for k, v in r["losses"].items()}
                      for m, r in sample["modalities"].items()},
        }), flush=True)
        del zi, zt, vi, vt, img, ids

    out = {
        "schema": "spectral_gradient_reachability_v1",
        "ckpt": str(Path(a.ckpt)),
        "checkpoint_step": step_of(blob),
        "seed": a.seed,
        "skip": a.skip,
        "samples": a.samples,
        "step": a.step,
        "scope": (
            "Clean online token path; B=1 real eval microbatches. Window moments "
            "merge detached prior microbatches with the current differentiable "
            "block, without EMA/DDP/optimizer state. Raw unweighted losses. "
            "Counterfactual gradients describe this replay, not the historical run."),
        "peak_cuda_memory_gb": _finite_float(
            torch.cuda.max_memory_allocated(device) / 1e9),
        "records": records,
    }
    Path(a.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {a.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
