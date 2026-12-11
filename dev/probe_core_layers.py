"""Read-only per-layer core geometry probe (C195 follow-up).

Loads a checkpoint, optionally replaces the text head with the C195 fixed JL
matrix, then captures every shared-core block output and the final core norm.
Reports sequence-level PR / rank99 / std per layer on the same eval stream.
No training, no optimizer step, no checkpoint write.

Usage:
  JEPA_REPO=/root/JEPA python dev/probe_core_layers.py CKPT MANIFEST \
    --head jl --output /root/autodl-tmp/c195_head/core_layers_jl.json --samples 128
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(os.environ.get("JEPA_REPO", str(Path(__file__).resolve().parents[1]))).expanduser()
if (_REPO_ROOT / "dev" / "common" / "ckpt.py").is_file():
    sys.path.insert(0, str(_REPO_ROOT))
else:
    sys.path.insert(0, os.getcwd())

from data_prepare.hf_datasets import mixture_iterator
from dev.common.ckpt import build_model, load_blob, step_of
from training.losses import maybe_autocast


def _finite(v):
    if v is None:
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def _jl(out_dim: int, in_dim: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.randn(in_dim, out_dim, generator=gen)
    q, _r = torch.linalg.qr(a)
    return (q.t() * math.sqrt(in_dim / out_dim)).contiguous()


def _geometry(rows: torch.Tensor) -> dict:
    x = rows.detach().float()
    n, p = x.shape
    if n < 2:
        return {"n": int(n), "dim": int(p), "pr": None, "rank99": None,
                "std_mean": None, "rms": None}
    xc = x - x.mean(dim=0)
    cov = xc.t() @ xc / float(n)
    tr = float(torch.diagonal(cov).sum())
    fro2 = float(cov.square().sum())
    out = {"n": int(n), "dim": int(p), "rms": _finite(x.square().mean().sqrt()),
           "std_mean": _finite(torch.diagonal(cov).clamp_min(0).sqrt().mean()),
           "pr": _finite(tr * tr / fro2) if fro2 > 1e-30 else None}
    if tr > 1e-30:
        ev = torch.linalg.eigvalsh(cov).clamp_min(0).flip(0)
        cum = torch.cumsum(ev, dim=0) / tr
        out["rank99"] = int(torch.searchsorted(cum, torch.tensor(0.99, device=cum.device)).item() + 1)
    else:
        out["rank99"] = None
    return out


def _masked_mean(t: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    v = valid.unsqueeze(-1).to(t.dtype)
    return (t * v).sum(dim=1) / valid.sum(dim=1).clamp_min(1).unsqueeze(-1).to(t.dtype)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--output", required=True)
    ap.add_argument("--head", choices=["control", "jl"], default="jl")
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--total-steps", type=int, default=None)
    ap.add_argument("--jl-seed", type=int, default=20261211)
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("this probe requires CUDA")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")

    blob = load_blob(args.ckpt)
    checkpoint_step = step_of(blob)
    replay_step = args.step if args.step is not None else checkpoint_step
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.to(dtype=torch.bfloat16)
    raw = model
    enc = raw.text_online
    head = enc.head
    is_lowrank = hasattr(head, "base") and hasattr(head, "u") and hasattr(head, "v")
    if is_lowrank:
        dim, hidden = int(head.out_dim), int(head.in_dim)
        if args.head == "jl":
            with torch.no_grad():
                head.u.zero_()
                head.v.zero_()
    elif isinstance(head, torch.nn.Linear):
        dim, hidden = int(head.weight.shape[0]), int(head.weight.shape[1])
        if args.head == "jl":
            jl = _jl(dim, hidden, args.jl_seed).to(device=head.weight.device, dtype=head.weight.dtype)
            with torch.no_grad():
                head.weight.copy_(jl)
                if head.bias is not None:
                    head.bias.zero_()
            head.weight.requires_grad_(False)
            if head.bias is not None:
                head.bias.requires_grad_(False)
    else:
        raise SystemExit(f"unsupported text head {type(head).__name__}")

    core = enc.core
    blocks = getattr(core, "blocks", None)
    if blocks is None:
        raise SystemExit("core has no .blocks")
    captured: dict[str, torch.Tensor] = {}
    handles = []
    handles.append(head.register_forward_hook(
        lambda _m, _inp, out: captured.setdefault("head", out.detach())))
    for i, block in enumerate(blocks):
        def _hook(_m, _inp, out, name=f"block{i}"):
            if name not in captured:
                captured[name] = out.detach()
        handles.append(block.register_forward_hook(_hook))
    if hasattr(core, "norm"):
        handles.append(core.norm.register_forward_hook(
            lambda _m, _inp, out: captured.setdefault("core_norm", out.detach())))

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if not manifest.get("eval"):
        raise SystemExit("manifest has no eval specs")
    gen = mixture_iterator(manifest["eval"], tok, tok.pad_id, cfg.text_len,
                           cfg.image_size, seed=args.seed, shuffle_buffer=0,
                           include_source=True, augment=False)
    pad_id = tok.pad_id
    input_dtype = next(enc.parameters()).dtype
    layer_rows: dict[str, list[torch.Tensor]] = {}
    layer_seq: dict[str, list[torch.Tensor]] = {}
    seq_rms: dict[str, list[float]] = {}
    try:
        with torch.no_grad():
            for _ in range(args.samples):
                item = next(gen)
                ids = torch.as_tensor(item[1]).unsqueeze(0).to(device)
                valid = ids != pad_id
                captured.clear()
                with maybe_autocast(device):
                    enc(ids, pad_id=pad_id)
                for name, t in captured.items():
                    if t.ndim != 3:
                        continue
                    layer_rows.setdefault(name, []).append(t[valid].float().cpu())
                    pooled = _masked_mean(t.float(), valid).squeeze(0)
                    layer_seq.setdefault(name, []).append(pooled.cpu())
                    seq_rms.setdefault(name, []).append(float(pooled.norm()))
    finally:
        for h in handles:
            h.remove()

    layers = {}
    for name, chunks in layer_rows.items():
        rows = torch.cat(chunks, dim=0)
        seq = torch.stack(layer_seq[name], dim=0)
        layers[name] = {
            "token": _geometry(rows),
            "sequence": _geometry(seq),
            "seq_mean_norm_mean": _finite(torch.tensor(seq_rms[name]).mean()),
        }

    out = {
        "schema": "core_layer_geometry_v1",
        "scope": "Read-only per-layer PR on valid token rows and masked-mean sequences. "
                 "No training, no optimizer step, no checkpoint write; not semantic alignment.",
        "ckpt": str(args.ckpt),
        "checkpoint_step": checkpoint_step,
        "replay_step": replay_step,
        "head": args.head,
        "jl_seed": args.jl_seed,
        "samples": args.samples,
        "cfg": {"dim": int(cfg.dim), "hidden_dim": int(cfg.hidden_dim or cfg.dim),
                "core_depth": int(getattr(cfg, "core_depth", 0)),
                "core_attn_layers": int(getattr(cfg, "core_attn_layers", 0)),
                "backbone": str(cfg.backbone)},
        "layers": layers,
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, rec in layers.items():
        print(json.dumps({"layer": name, "token_pr": rec["token"]["pr"],
                          "token_rank99": rec["token"]["rank99"],
                          "seq_pr": rec["sequence"]["pr"],
                          "seq_rank99": rec["sequence"]["rank99"]}, ensure_ascii=False), flush=True)
    print("output", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
