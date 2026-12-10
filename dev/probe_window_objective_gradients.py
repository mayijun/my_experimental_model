#!/usr/bin/env python3
"""C176: prefix-window vs final-window spectral gradients for B=1/g.

Production spectral losses observe Chan-merged moments after each microbatch.
Prior blocks are detached, so block k optimizes C_{1:k}, not the final C_{1:g}.
This probe fixes already encoded valid token rows and compares dL/dZ_k under:

* prefix: C_{1:k}, previous blocks detached (the production replay);
* final:  C_{1:g}, all other blocks detached, only block k differentiable.

No encoder parameter gradients, optimizer step, EMA/calib/DDP state or training
update is involved.  The last block must have identical prefix/final graphs.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob, step_of  # noqa: E402
from model.cumulative_memory import (  # noqa: E402
    aggregate,
    chan_merge,
    spectral_from_moments,
    var_from_moments,
)
from training.losses import maybe_autocast  # noqa: E402


def _moments(rows):
    n, mu, C, _m3, _m4 = aggregate(rows)
    return n.detach(), mu.detach(), C.detach()


def _merge_sequence(base, current, k, indices):
    """Merge block indices in order; only k's current moments carry graph."""
    n0, mu0, C0 = base[k]
    n_cur, mu_cur, C_cur = current
    merged = None
    for j in indices:
        if j == k:
            n, mu, C = n_cur, mu_cur, C_cur
        else:
            n, mu, C = base[j]
        if merged is None:
            merged = (n, mu, C)
        else:
            merged = chan_merge(*merged, n, mu, C)
    return merged


def _loss(n, C, kind):
    if kind == "gauss":
        return spectral_from_moments(n, C, "gauss")
    if kind == "escape":
        return var_from_moments(n, C, tau=1.0)
    raise ValueError(f"unsupported kind: {kind}")


def compare_block(rows, k, kind="gauss"):
    """Return prefix/final losses and row gradients for one block.

    ``rows`` is a list of [N_j,d] tensors from the same modality and window.
    Each call rebuilds the current-block graph; encoded values are treated as
    fixed representation coordinates, not as fresh encoder outputs.
    """
    if not 0 <= k < len(rows):
        raise IndexError(k)
    base = [_moments(x) for x in rows]
    z = rows[k].detach().clone().requires_grad_(True)
    current = aggregate(z)[:3]
    n_prefix, _mu_p, C_prefix = _merge_sequence(
        base, current, k, list(range(k + 1)))
    n_final, _mu_f, C_final = _merge_sequence(
        base, current, k, list(range(len(rows))))
    loss_prefix = _loss(n_prefix, C_prefix, kind)
    loss_final = _loss(n_final, C_final, kind)
    gp = torch.autograd.grad(loss_prefix, z, retain_graph=True,
                             allow_unused=True)[0]
    gf = torch.autograd.grad(loss_final, z, retain_graph=True,
                             allow_unused=True)[0]
    if gp is None:
        gp = torch.zeros_like(z)
    if gf is None:
        gf = torch.zeros_like(z)
    return {
        "k": k,
        "n_current": int(rows[k].size(0)),
        "n_prefix": float(n_prefix.detach()),
        "n_final": float(n_final.detach()),
        "loss_prefix": float(loss_prefix.detach()),
        "loss_final": float(loss_final.detach()),
        "grad_prefix": gp.detach(),
        "grad_final": gf.detach(),
    }


def gradient_metrics(gp, gf):
    fp = gp.double().reshape(-1)
    ff = gf.double().reshape(-1)
    np_, nf = float(fp.norm()), float(ff.norm())
    denom = max(np_, nf, 1e-12)
    dot = float(torch.dot(fp, ff))
    cosine = dot / (np_ * nf) if np_ > 1e-12 and nf > 1e-12 else None
    return {
        "prefix_grad_norm": np_,
        "final_grad_norm": nf,
        "cosine": cosine,
        "relative_l2": float((ff - fp).norm() / denom),
        "final_over_prefix_norm_ratio": nf / np_ if np_ > 1e-12 else None,
        "dot_over_prefix_sq": dot / (np_ * np_) if np_ > 1e-12 else None,
        "n_prefix_over_n_final": None,
        "n_adjusted_norm_ratio": None,
    }


def _joint_final_moments(currents):
    """Exact between-block Chan term with every block still differentiable."""
    n_total = sum(x[0] for x in currents)
    mu_total = sum(x[0] * x[1] for x in currents) / n_total
    C_total = sum(
        x[2] + (x[0] * (x[1] - mu_total).unsqueeze(1))
        @ (x[1] - mu_total).unsqueeze(0)
        for x in currents)
    return n_total, mu_total, C_total


def compare_window(rows, kind):
    """Joint gradient comparison over all row blocks in one optimizer window."""
    base = [_moments(x) for x in rows]
    leaves = [x.detach().clone().requires_grad_(True) for x in rows]
    currents = [aggregate(z)[:3] for z in leaves]
    prefix_losses = []
    for k, z in enumerate(leaves):
        # Only block k should carry graph in each prefix term.  Rebuild its
        # current moments while using detached moments for every other block.
        current = aggregate(z)[:3]
        n, _mu, C = _merge_sequence(base, current, k, list(range(k + 1)))
        prefix_losses.append(_loss(n, C, kind))
    prefix_total = torch.stack(prefix_losses).sum()
    gp = torch.autograd.grad(prefix_total, leaves, allow_unused=True)
    n_total, _mu_total, C_total = _joint_final_moments(currents)
    final_loss = _loss(n_total, C_total, kind)
    gf = torch.autograd.grad(final_loss, leaves, allow_unused=True)
    pieces_p, pieces_f = [], []
    for p, f, z in zip(gp, gf, leaves):
        pieces_p.append((p if p is not None else torch.zeros_like(z)).detach())
        pieces_f.append((f if f is not None else torch.zeros_like(z)).detach())
    metrics = gradient_metrics(torch.cat([x.reshape(-1) for x in pieces_p]),
                               torch.cat([x.reshape(-1) for x in pieces_f]))
    metrics["prefix_loss_sum"] = float(prefix_total.detach())
    metrics["final_loss"] = float(final_loss.detach())
    metrics["n_final"] = float(n_total.detach())
    metrics["scope"] = ("sum of per-block prefix losses vs one final-window "
                        "loss; no 1/g factor, encoder Jacobian or Adam")
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--windows", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--samples", type=int, default=8,
                    help="number of B=1 microbatches; must be divisible by accum")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--kinds", default="gauss,escape")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    if a.accum <= 0 or a.samples % a.accum:
        raise SystemExit("samples must be a positive multiple of accum")
    if a.windows <= 0 or a.samples != a.windows * a.accum:
        raise SystemExit("samples must equal windows * accum")
    kinds = [x.strip() for x in a.kinds.split(",") if x.strip()]
    if not kinds or any(x not in ("gauss", "escape") for x in kinds):
        raise SystemExit("kinds must be comma-separated subset of gauss,escape")

    device = torch.device("cuda")
    blob = load_blob(a.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.to(dtype=torch.bfloat16).eval()
    pad_id = tok.pad_id
    manifest = json.loads(Path(a.manifest).read_text())
    gen = mixture_iterator(manifest["eval"], tok, pad_id, cfg.text_len,
                           cfg.image_size, seed=a.seed, shuffle_buffer=0,
                           include_source=True, augment=False)
    for _ in range(a.skip):
        next(gen)
    records = []
    torch.cuda.reset_peak_memory_stats(device)
    for sample_index in range(a.samples):
        img, ids, source = next(gen)
        img = img.unsqueeze(0).to(device, dtype=torch.bfloat16)
        ids = torch.as_tensor(ids).unsqueeze(0).to(device)
        with torch.no_grad(), maybe_autocast(device):
            zi, vi = model.image_online(img)
            zt, vt = model.text_online(ids, pad_id=pad_id)
        # Keep only valid rows as fixed leaves; no encoder graph is retained.
        block = {
            "image": zi[vi.to(device).bool()].detach().float(),
            "text": zt[vt.to(device).bool()].detach().float(),
        }
        records.append({"micro": sample_index, "source": source, "blocks": block})
        print("encoded", sample_index, source,
              {m: int(x.size(0)) for m, x in block.items()}, flush=True)
        del zi, zt, vi, vt, img, ids

    comparisons = []
    window_comparisons = []
    for window_start in range(0, a.samples, a.accum):
        window_records = records[window_start:window_start + a.accum]
        for mod in ("image", "text"):
            rows = [r["blocks"][mod] for r in window_records]
            for k in range(a.accum):
                for kind in kinds:
                    result = compare_block(rows, k, kind)
                    gp, gf = result.pop("grad_prefix"), result.pop("grad_final")
                    result.update(gradient_metrics(gp, gf))
                    n_scale = result["n_prefix"] / max(result["n_final"], 1.0)
                    result["n_prefix_over_n_final"] = n_scale
                    if result["final_over_prefix_norm_ratio"] is not None:
                        result["n_adjusted_norm_ratio"] = (
                            result["final_over_prefix_norm_ratio"] / n_scale)
                    result.update({
                        "window_start": window_start,
                        "modality": mod,
                        "kind": kind,
                    })
                    comparisons.append(result)
            for kind in kinds:
                joint = compare_window(rows, kind)
                joint.update({"window_start": window_start,
                              "modality": mod, "kind": kind})
                window_comparisons.append(joint)
        print("compared window", window_start, flush=True)

    out = {
        "schema": "c175_prefix_final_window_gradient_v1",
        "ckpt": str(Path(a.ckpt)),
        "checkpoint_step": step_of(blob),
        "skip": a.skip,
        "windows": a.windows,
        "accum": a.accum,
        "samples": a.samples,
        "seed": a.seed,
        "kinds": kinds,
        "scope": ("Fixed clean online valid-token rows; window-only exact Chan "
                  "merges with other blocks detached; no EMA/calib/DDP, encoder "
                  "parameter gradient, optimizer update or training trajectory."),
        "peak_cuda_memory_gb": float(torch.cuda.max_memory_allocated(device) / 1e9),
        "comparisons": comparisons,
        "window_comparisons": window_comparisons,
    }
    Path(a.output).write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", a.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
