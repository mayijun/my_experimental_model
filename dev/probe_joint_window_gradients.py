#!/usr/bin/env python3
"""C180: joint shared-parameter gradients for a full B=1/g window.

Unlike C177, all g encoder graphs remain alive.  The production-style prefix
objective is sum_k L(C_{1:k}) with prior blocks detached; the final objective
is one L(C_{1:g}) with every block differentiable.  We compare their summed
gradients on the shared online core only, separately for image and text.

This is still a representation/window counterfactual: no other losses, PAC,
clipping, optimizer, EMA, DDP or training update.  Peak memory and timing are
reported because retaining g graphs is not the production memory contract.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob, step_of  # noqa: E402
from dev.probe_window_objective_gradients import (  # noqa: E402
    _joint_final_moments,
    _loss,
    _merge_sequence,
    _moments,
)
from dev.probe_window_param_gradients import (  # noqa: E402
    gradient_list_metrics,
    parameter_groups,
)
from model.cumulative_memory import aggregate  # noqa: E402
from training.losses import maybe_autocast  # noqa: E402


def build_joint_objectives(rows, kind):
    """Return prefix-sum and joint-final losses for differentiable row blocks."""
    if not rows:
        raise ValueError("rows must be nonempty")
    base = [_moments(x) for x in rows]
    currents = [aggregate(x)[:3] for x in rows]
    prefix_losses = []
    for k, current in enumerate(currents):
        n, _mu, C = _merge_sequence(base, current, k, list(range(k + 1)))
        prefix_losses.append(_loss(n, C, kind))
    prefix_total = torch.stack(prefix_losses).sum()
    n_final, _mu_final, C_final = _joint_final_moments(currents)
    final_loss = _loss(n_final, C_final, kind)
    return prefix_total, final_loss


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--kind", choices=["gauss", "escape"], default="gauss")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    if a.accum <= 0:
        raise SystemExit("accum must be positive")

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
    inputs = []
    with torch.no_grad(), maybe_autocast(device):
        for k in range(a.accum):
            img, ids, source = next(gen)
            inputs.append({
                "image": img.unsqueeze(0).to(device, dtype=torch.bfloat16),
                "text": torch.as_tensor(ids).unsqueeze(0).to(device),
                "source": source,
            })

    records = []
    for mod in ("image", "text"):
        groups = parameter_groups(model, mod)
        params = [p for _n, p in groups["shared_core"]]
        torch.cuda.synchronize()
        start = time.perf_counter()
        rows = []
        for item in inputs:
            if mod == "image":
                with maybe_autocast(device):
                    z, valid = model.image_online(item["image"])
            else:
                with maybe_autocast(device):
                    z, valid = model.text_online(item["text"], pad_id=pad_id)
            rows.append(z[valid.to(device).bool()].float())
        prefix_loss, final_loss = build_joint_objectives(rows, a.kind)
        torch.cuda.synchronize()
        forward_ms = (time.perf_counter() - start) * 1000.0
        mem_after_forward = torch.cuda.max_memory_allocated(device) / 1e9

        torch.cuda.synchronize()
        start = time.perf_counter()
        gp = torch.autograd.grad(prefix_loss, params, retain_graph=True,
                                 allow_unused=True)
        torch.cuda.synchronize()
        prefix_ms = (time.perf_counter() - start) * 1000.0
        start = time.perf_counter()
        gf = torch.autograd.grad(final_loss, params, retain_graph=False,
                                 allow_unused=True)
        torch.cuda.synchronize()
        final_ms = (time.perf_counter() - start) * 1000.0
        metrics = gradient_list_metrics(gp, gf)
        record = {
            "modality": mod, "kind": a.kind, "skip": a.skip,
            "accum": a.accum, **metrics,
            "prefix_loss_sum": float(prefix_loss.detach()),
            "final_loss": float(final_loss.detach()),
            "window_forward_and_moments_ms": forward_ms,
            "prefix_backward_ms": prefix_ms,
            "final_backward_ms": final_ms,
            "peak_memory_gb_at_this_point": mem_after_forward,
            "shared_parameter_tensors": len(params),
        }
        records.append(record)
        print(json.dumps(record), flush=True)
        del rows, prefix_loss, final_loss, gp, gf
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    out = {
        "schema": "c180_joint_window_param_gradient_v1",
        "ckpt": str(Path(a.ckpt)), "checkpoint_step": step_of(blob),
        "skip": a.skip, "accum": a.accum, "kind": a.kind, "seed": a.seed,
        "scope": ("All g encoder graphs retained; shared online core only. "
                  "Prefix sum vs one joint final-window objective; no 1/g, "
                  "other losses, clipping, Adam, DDP or training update."),
        "records": records,
    }
    Path(a.output).write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", a.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
