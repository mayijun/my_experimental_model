#!/usr/bin/env python3
"""C177: encoder-parameter gradients for prefix vs final window spectra.

C176 compared dL/dZ_k.  Here each B=1 block is re-encoded with autograd enabled;
all other blocks enter through detached moments.  For block k we differentiate
the same raw gauss/escape loss under the prefix C_{1:k} and final C_{1:g}
objectives with respect to shared/modality encoder parameters.

Only one block's encoder graph is alive at a time.  No optimizer step, EMA,
M-bar mutation or checkpoint write occurs.  This is not the gradient of one
joint all-block final-window objective, nor an Adam/update-equivalence test.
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
from dev.probe_window_objective_gradients import (  # noqa: E402
    _loss,
    _merge_sequence,
    _moments,
)
from model.cumulative_memory import aggregate  # noqa: E402
from training.losses import maybe_autocast  # noqa: E402


def gradient_list_metrics(prefix, final):
    """Cosine/L2 metrics over corresponding parameter gradient tensors.

    None means the parameter is disconnected and is omitted from both sides;
    it is not fabricated as a zero direction.  Accumulation is in Python float
    after fp32->fp64 conversion, avoiding a large CPU flat vector.
    """
    pp = [p for p in prefix if p is not None]
    ff = [f for f in final if f is not None]
    if len(pp) != len(ff):
        raise ValueError("prefix/final gradient structure mismatch")
    sq_p = sq_f = dot = 0.0
    for p, f in zip(pp, ff):
        pf = p.double()
        ff64 = f.double()
        sq_p += float(pf.square().sum())
        sq_f += float(ff64.square().sum())
        dot += float((pf * ff64).sum())
    np_ = math.sqrt(sq_p)
    nf = math.sqrt(sq_f)
    denom = max(np_, nf, 1e-12)
    cosine = dot / (np_ * nf) if np_ > 1e-12 and nf > 1e-12 else None
    return {
        "prefix_grad_norm": np_,
        "final_grad_norm": nf,
        "cosine": cosine,
        "relative_l2": math.sqrt(max(0.0, sq_p + sq_f - 2.0 * dot)) / denom,
        "final_over_prefix_norm_ratio": nf / np_ if np_ > 1e-12 else None,
        "tensors_with_grad": len(pp),
    }


def parameter_groups(raw, modality):
    """Deduplicated relevant encoder groups; shared membership uses module IDs."""
    shared_ids = set()
    if getattr(raw, "shared_online", None) is not None:
        shared_ids = {id(p) for p in raw.shared_online.parameters()}
    prefix = f"{modality}_online."
    groups = {"all_encoder": [], "shared_core": [],
              "modality_frontend": [], "modality_head": []}
    seen = set()
    for name, p in raw.named_parameters():
        if id(p) in seen or not p.requires_grad:
            continue
        is_shared = id(p) in shared_ids
        if not (is_shared or name.startswith(prefix)):
            continue
        seen.add(id(p))
        groups["all_encoder"].append((name, p))
        if is_shared or ".core." in name:
            groups["shared_core"].append((name, p))
        elif name.startswith(prefix + "head."):
            groups["modality_head"].append((name, p))
        elif name.startswith((prefix + "patch_embed.", prefix + "frontend.",
                              prefix + "embedding.", prefix + "embed_proj.",
                              prefix + "pos_embed")):
            groups["modality_frontend"].append((name, p))
    return groups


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

    # Inputs and detached base moments for the fixed window.
    inputs = []
    detached = {"image": [], "text": []}
    with torch.no_grad(), maybe_autocast(device):
        for k in range(a.accum):
            img, ids, source = next(gen)
            img = img.unsqueeze(0).to(device, dtype=torch.bfloat16)
            ids = torch.as_tensor(ids).unsqueeze(0).to(device)
            zi, vi = model.image_online(img)
            zt, vt = model.text_online(ids, pad_id=pad_id)
            inputs.append({"image": img, "text": ids, "source": source})
            for mod, z, valid in (("image", zi, vi), ("text", zt, vt)):
                rows = z[valid.to(device).bool()].detach().float()
                detached[mod].append(rows)
            print("cached", k, source, flush=True)
            del zi, zt, vi, vt

    records = []
    torch.cuda.reset_peak_memory_stats(device)
    for mod in ("image", "text"):
        groups = parameter_groups(model, mod)
        print(mod, {k: len(v) for k, v in groups.items()}, flush=True)
        for k in range(a.accum):
            if mod == "image":
                with maybe_autocast(device):
                    z, valid = model.image_online(inputs[k]["image"])
            else:
                with maybe_autocast(device):
                    z, valid = model.text_online(
                        inputs[k]["text"], pad_id=pad_id)
            rows = z[valid.to(device).bool()].float()
            current = aggregate(rows)[:3]
            base = [_moments(x) for x in detached[mod]]
            np_, _mp, Cp = _merge_sequence(base, current, k, list(range(k + 1)))
            nf, _mf, Cf = _merge_sequence(base, current, k, list(range(a.accum)))
            lp = _loss(np_, Cp, a.kind)
            lf = _loss(nf, Cf, a.kind)
            all_params = [p for _name, p in groups["all_encoder"]]
            gp = torch.autograd.grad(lp, all_params, retain_graph=True,
                                     allow_unused=True)
            gf = torch.autograd.grad(lf, all_params, retain_graph=True,
                                     allow_unused=True)
            record = {"modality": mod, "k": k,
                      "loss_prefix": float(lp.detach()),
                      "loss_final": float(lf.detach()),
                      "n_prefix": float(np_.detach()),
                      "n_final": float(nf.detach()), "groups": {}}
            by_id_p = {id(p): g for p, g in zip(all_params, gp)}
            by_id_f = {id(p): g for p, g in zip(all_params, gf)}
            for group_name, items in groups.items():
                if group_name == "all_encoder":
                    continue
                pp = [by_id_p[id(p)] for _n, p in items]
                ff = [by_id_f[id(p)] for _n, p in items]
                record["groups"][group_name] = gradient_list_metrics(pp, ff)
            record["groups"]["all_encoder"] = gradient_list_metrics(gp, gf)
            records.append(record)
            print("compared", mod, k,
                  {g: round(v["cosine"], 4) if v["cosine"] is not None else None
                   for g, v in record["groups"].items()}, flush=True)
            del z, valid, rows, current, lp, lf, gp, gf
            torch.cuda.empty_cache()

    out = {
        "schema": "c177_param_prefix_final_window_v1",
        "ckpt": str(Path(a.ckpt)), "checkpoint_step": step_of(blob),
        "skip": a.skip, "accum": a.accum, "kind": a.kind, "seed": a.seed,
        "scope": ("Per-block encoder parameter gradients; same re-encoded "
                  "current graph for prefix/final, other blocks detached. "
                  "Not a joint all-block final objective, Adam/update or "
                  "full-training attribution; no optimizer/EMA/M-bar writes."),
        "peak_cuda_memory_gb": float(torch.cuda.max_memory_allocated(device) / 1e9),
        "records": records,
    }
    Path(a.output).write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", a.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
