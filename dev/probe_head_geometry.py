"""Read-only geometry probe for the text head (hidden_dim -> dim).

Loads a checkpoint, captures the clean text-head input H (frontend output) and
the image pooled Z on the same eval stream, then evaluates several *fixed* head
maps on the identical H rows.  No training, no optimizer step, no checkpoint
write, no production code changes.

Maps compared (all operate on the same H):
  control            W H + b from the checkpoint
  polar              polar(W) H + b (row-orthonormal, same row space)
  jl{d}              fixed row-orthonormal JL projection to d dims
  whiten             per-dim train-split standardization + control W
  whiten_jl{d}       per-dim train-split standardization + fixed JL
  jl_residual{alpha} W H + alpha * P H + b (P fixed JL256)
  grouped            block-diagonal 4x(256->256) sum + b (equals control at init)
  slice{d}           first d coordinates of H (no projection)
  random{d}          fresh dense linear, same shape as control
  identity           Z = H (d = hidden_dim), the exact spectrum reference

The probe reports token/sequence covariance geometry (PR, rank99, std, dead),
per-dimension spectral energy (trace/d), the repo spectral potentials
gauss = mean((lambda-1)^2) and Bures = mean((sqrt(lambda)-1)^2), energy ratios
against the identical H rows, and, for d == cfg.dim maps, direct text->image
retrieval after the shared core.  It does not claim semantic alignment,
information recovery, or causal effects.

Usage:
  JEPA_REPO=/root/JEPA python dev/probe_head_geometry.py CKPT MANIFEST \
    --output /root/autodl-tmp/head_geometry.json --samples 512 --seed 123
"""

from __future__ import annotations

import argparse
import gc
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


def _finite(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _rows(t: torch.Tensor, valid: torch.Tensor) -> dict[str, torch.Tensor]:
    """Token rows and one masked mean row per non-empty sequence."""
    valid = valid.to(device=t.device, dtype=torch.bool)
    token_rows = t[valid]
    counts = valid.sum(dim=1).clamp_min(1).to(t.dtype)
    seq = (t * valid.unsqueeze(-1).to(t.dtype)).sum(dim=1) / counts.unsqueeze(-1)
    return {"token": token_rows, "sequence": seq[valid.any(dim=1)]}


def _geometry(rows: torch.Tensor) -> dict:
    """Centered covariance geometry of a [n, p] row matrix."""
    x = rows.detach().float()
    n, p = x.shape
    out = {"n": int(n), "dim": int(p)}
    if n < 2:
        out.update({"available": False, "reason": "N_LT_2", "pr": None, "rank99": None,
                    "std_mean": None, "dead_fraction": None, "rms": None})
        return out
    xc = x - x.mean(dim=0)
    # Population covariance (denominator n) matches the repo's C/n spectral convention.
    cov = xc.t() @ xc / float(n)
    trace = float(torch.diagonal(cov).sum())
    fro2 = float(cov.square().sum())
    out["rms"] = _finite(x.square().mean().sqrt())
    out["trace"] = _finite(trace)
    out["energy_per_dim"] = _finite(trace / p) if p > 0 else None
    out["std_mean"] = _finite(torch.diagonal(cov).clamp_min(0).sqrt().mean())
    out["pr"] = _finite(trace * trace / fro2) if fro2 > 1e-30 else None
    out["dead_fraction"] = _finite((torch.diagonal(cov) < 1e-10).float().mean())
    if trace > 1e-30:
        evals = torch.linalg.eigvalsh(cov).clamp_min(0).flip(0)
        cum = torch.cumsum(evals, dim=0) / trace
        out["rank99"] = int(torch.searchsorted(cum, torch.tensor(0.99, device=cum.device)).item() + 1)
        out["lambda_max"] = _finite(evals[0])
        out["lambda_min"] = _finite(evals[-1])
        out["lambda_max_fraction"] = _finite(float(evals[0]) / trace)
        # Repo spectral potentials on the same population covariance:
        # gauss = mean((lambda - 1)^2); Bures = mean((sqrt(max(lambda, eps)) - 1)^2).
        out["gauss"] = _finite((evals - 1.0).square().mean())
        out["bures"] = _finite((evals.clamp_min(1e-6).sqrt() - 1.0).square().mean())
    else:
        out["rank99"] = None
        out["lambda_max"] = None
        out["lambda_min"] = None
        out["lambda_max_fraction"] = None
        out["gauss"] = None
        out["bures"] = None
    return out


def _retrieval(text: torch.Tensor, image: torch.Tensor) -> dict:
    """Top-1 text<->image retrieval on paired rows (cosine)."""
    t = torch.nn.functional.normalize(text.float(), dim=-1)
    i = torch.nn.functional.normalize(image.float(), dim=-1)
    sim = t @ i.t()
    g = sim.shape[0]
    i2t = sim.argmax(dim=0)
    t2i = sim.argmax(dim=1)
    correct_i2t = (i2t == torch.arange(g, device=sim.device)).float().mean().item()
    correct_t2i = (t2i == torch.arange(g, device=sim.device)).float().mean().item()
    own = torch.diagonal(sim)
    off = (sim.sum() - own.sum()) / max(g * g - g, 1)
    return {"n": int(g), "i2t_top1": _finite(correct_i2t), "t2i_top1": _finite(correct_t2i),
            "own_minus_other": _finite(own.mean() - off)}


def _row_orthonormal(weight: torch.Tensor) -> torch.Tensor:
    """Polar factor U V^T of W = U S V^T; rows are orthonormal."""
    u, _s, vh = torch.linalg.svd(weight.float(), full_matrices=False)
    return (u @ vh).to(weight.dtype)


def _jl(d_out: int, d_in: int, seed: int, device, dtype) -> torch.Tensor:
    """Fixed row-orthonormal JL map scaled by sqrt(d_in/d_out)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.randn(d_in, d_out, generator=gen)
    q, _r = torch.linalg.qr(a)
    return (q.t() * math.sqrt(d_in / d_out)).to(device=device, dtype=dtype)


class HeadMap:
    def __init__(self, name: str, weight: torch.Tensor | None, bias: torch.Tensor | None,
                 kind: str = "linear", extra: torch.Tensor | None = None, alpha: float = 0.0,
                 out_dim: int | None = None):
        self.name = name
        self.weight = weight
        self.bias = bias
        self.kind = kind
        self.extra = extra
        self.alpha = alpha
        self.out_dim = out_dim if out_dim is not None else (weight.shape[0] if weight is not None else None)

    def __call__(self, h: torch.Tensor) -> torch.Tensor:
        z = h
        if self.kind == "identity":
            return h
        if self.kind == "slice":
            z = h[..., : self.out_dim]
        elif self.kind == "residual":
            z = h @ self.weight.t()
            if self.extra is not None and self.alpha:
                z = z + self.alpha * (h @ self.extra.t())
        elif self.kind == "grouped":
            # weight is [groups, out, in]; sum over groups equals the dense map.
            z = sum(h[..., i * self.weight.shape[2]:(i + 1) * self.weight.shape[2]] @ self.weight[i].t()
                    for i in range(self.weight.shape[0]))
        else:
            z = h @ self.weight.t()
        if self.bias is not None:
            z = z + self.bias
        return z


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--output", required=True)
    ap.add_argument("--samples", type=int, default=512, help="paired eval samples (B=1)")
    ap.add_argument("--train-fraction", type=float, default=0.5,
                    help="first fraction used to fit whitening stats; rest evaluated")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--total-steps", type=int, default=None)
    ap.add_argument("--jl-seed", type=int, default=20261211)
    args = ap.parse_args(argv)

    if args.samples < 4:
        raise SystemExit("--samples must be >= 4")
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
    encoder = raw.text_online
    head = encoder.head
    if hasattr(head, "base") and hasattr(head, "u") and hasattr(head, "v"):
        # Low-rank JL head: effective W = P + U V^T.
        weight = (head.base.detach().float()
                  + head.u.detach().float() @ head.v.detach().float().t())
        bias = None if getattr(head, "bias", None) is None else head.bias.detach().float()
    else:
        weight = getattr(head, "weight", None)
        bias = getattr(head, "bias", None)
        if weight is None or weight.ndim != 2:
            raise SystemExit("text head has no 2D weight and is not a low-rank JL head")
        weight = weight.detach().float()
        bias = None if bias is None else bias.detach().float()
    dim, hidden = int(weight.shape[0]), int(weight.shape[1])
    if dim != int(cfg.dim) or hidden != int(cfg.hidden_dim or cfg.dim):
        raise SystemExit(f"unexpected head shape {tuple(weight.shape)} for cfg dim={cfg.dim} hidden={cfg.hidden_dim}")

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if not manifest.get("eval"):
        raise SystemExit("manifest has no eval specs")
    gen = mixture_iterator(manifest["eval"], tok, tok.pad_id, cfg.text_len,
                           cfg.image_size, seed=args.seed, shuffle_buffer=0,
                           include_source=True, augment=False)
    pad_id = tok.pad_id
    input_dtype = next(encoder.parameters()).dtype

    h_list, valid_list, img_list, src_list = [], [], [], []
    with torch.no_grad():
        for _ in range(args.samples):
            item = next(gen)
            img, ids = item[0], item[1]
            source = next((x for x in item[2:] if isinstance(x, str)), None)
            if img.ndim == 3:
                img = img.unsqueeze(0)
            img = img.to(device=device, dtype=input_dtype)
            ids = torch.as_tensor(ids).unsqueeze(0).to(device)
            valid = ids != pad_id
            # Capture H (input of text head) and pre-core Z.
            captured = {}
            handles = []
            def _pre(_m, inp):
                if "H" not in captured:
                    captured["H"] = inp[0].detach()
            def _post(_m, _inp, out):
                if "Z" not in captured:
                    captured["Z"] = out.detach()
            handles.append(head.register_forward_pre_hook(_pre))
            handles.append(head.register_forward_hook(_post))
            try:
                with maybe_autocast(device):
                    raw.text_online(ids, pad_id=pad_id)
            finally:
                for h in handles:
                    h.remove()
            h = captured.get("H")
            if h is None:
                raise RuntimeError("text head input H was not captured")
            # Image pooled Z from the trained image path.
            with maybe_autocast(device):
                iz, iv = raw.image_online(img)
            iz = iz.float()
            iv = iv.to(dtype=torch.bool)
            pooled = (iz * iv.unsqueeze(-1).float()).sum(dim=1) / iv.sum(dim=1).clamp_min(1).unsqueeze(-1).float()
            h_list.append(h.float().squeeze(0).cpu())
            valid_list.append(valid.squeeze(0).cpu())
            img_list.append(pooled.squeeze(0).cpu())
            src_list.append(source)
            del captured, h, iz, iv, pooled
            gc.collect()
            torch.cuda.empty_cache()

    # Fit whitening stats on the first train_fraction samples (sequence-level),
    # then evaluate geometry/retrieval on the held-out remainder.
    n_train = max(2, int(round(args.samples * args.train_fraction)))
    n_train = min(n_train, args.samples - 2)
    h_train = torch.cat([h_list[i][valid_list[i]] for i in range(n_train)], dim=0)
    mu = h_train.mean(dim=0)
    sigma = h_train.std(dim=0, unbiased=False).clamp_min(1e-3)
    del h_train

    maps: list[HeadMap] = []
    maps.append(HeadMap("identity", None, None, kind="identity", out_dim=hidden))
    maps.append(HeadMap("control", weight, bias))
    maps.append(HeadMap("polar", _row_orthonormal(weight), bias))
    for d in (dim, 512, 1024):
        if d <= hidden:
            p = _jl(d, hidden, args.jl_seed, weight.device, weight.dtype)
            maps.append(HeadMap(f"jl{d}", p, None))
            maps.append(HeadMap(f"whiten_jl{d}", (p / sigma.to(p.device)), (-mu.to(p.device) @ (p / sigma.to(p.device)).t()), kind="linear"))
    # Whitening + control W: (H-mu)/sigma @ W^T + b
    w_white = weight / sigma.to(weight.device)
    b_white = bias - mu.to(weight.device) @ w_white.t() if bias is not None else None
    maps.append(HeadMap("whiten_control", w_white, b_white))
    p256 = _jl(dim, hidden, args.jl_seed, weight.device, weight.dtype)
    for alpha in (0.5, 1.0):
        maps.append(HeadMap(f"jl_residual_{alpha:g}", weight, bias, kind="residual", extra=p256, alpha=alpha))
    # Exact block decomposition: 4 input groups, each a [dim, hidden/4] block;
    # the sum over groups equals the dense map at initialization.
    group_w = torch.stack([weight[:, i * (hidden // 4):(i + 1) * (hidden // 4)] for i in range(4)], dim=0)
    maps.append(HeadMap("grouped", group_w, bias, kind="grouped"))
    maps.append(HeadMap("slice256", weight, None, kind="slice", out_dim=256))
    maps.append(HeadMap("slice512", weight, None, kind="slice", out_dim=512))
    maps.append(HeadMap("slice1024", weight, None, kind="slice", out_dim=1024))
    gen_r = torch.Generator(device="cpu").manual_seed(args.jl_seed + 7)
    maps.append(HeadMap("random256", torch.randn(weight.shape, generator=gen_r).to(weight.device, weight.dtype), bias))

    eval_idx = list(range(n_train, args.samples))
    h_eval = [h_list[i][valid_list[i]].to(device) for i in eval_idx]
    img_eval = torch.stack([img_list[i] for i in eval_idx], dim=0).to(device)
    h_geom = _geometry(torch.cat(h_eval, dim=0))
    e_h = h_geom.get("energy_per_dim") or 0.0
    records = {}
    with torch.no_grad():
        for hm in maps:
            z_tok = hm(torch.cat(h_eval, dim=0))
            z_geom = _geometry(z_tok)
            rec = {"map": hm.name, "out_dim": int(z_tok.shape[1]), "token": z_geom,
                   "sequence": None, "retrieval": None}
            # Energy retention relative to the identical H token rows.
            e_z = z_geom.get("energy_per_dim")
            if e_z is not None and e_h > 1e-30:
                rec["energy_per_dim_ratio_vs_input"] = _finite(e_z / e_h)
                rec["total_energy_ratio_vs_input"] = _finite(
                    (float(z_tok.shape[1]) * e_z) / (float(hidden) * e_h))
            else:
                rec["energy_per_dim_ratio_vs_input"] = None
                rec["total_energy_ratio_vs_input"] = None
            # Sequence-level geometry and, for d == model dim, post-core retrieval.
            seq_rows = []
            post_rows = []
            for i in eval_idx:
                z = hm(h_list[i].to(device))
                valid = valid_list[i].to(device)
                seq_rows.append((z * valid.unsqueeze(-1).float()).sum(0) / valid.sum().clamp_min(1).float())
                if z.shape[1] == dim:
                    with maybe_autocast(device):
                        cz = raw.text_online.core(z.unsqueeze(0), valid=valid.unsqueeze(0))
                    cz = cz.float().squeeze(0)
                    post_rows.append((cz * valid.unsqueeze(-1).float()).sum(0) / valid.sum().clamp_min(1).float())
            seq = torch.stack(seq_rows, dim=0)
            rec["sequence"] = _geometry(seq)
            if post_rows:
                post = torch.stack(post_rows, dim=0)
                rec["post_core_sequence"] = _geometry(post)
                rec["retrieval"] = {
                    "pre_core": _retrieval(seq, img_eval),
                    "post_core": _retrieval(post, img_eval),
                }
            records[hm.name] = rec
            print(json.dumps({"map": hm.name, "pr": rec["sequence"].get("pr"),
                              "rank99": rec["sequence"].get("rank99"),
                              "e_per_dim": z_geom.get("energy_per_dim"),
                              "gauss": z_geom.get("gauss"),
                              "bures": z_geom.get("bures"),
                              "energy_ratio": rec.get("energy_per_dim_ratio_vs_input"),
                              "retrieval": rec["retrieval"]}, ensure_ascii=False), flush=True)

    out = {
        "schema": "text_head_geometry_v1",
        "scope": "Read-only; fixed head maps on identical clean H rows. No training, "
                 "no optimizer step, no checkpoint write. PR/rank99 are descriptive, not "
                 "semantic alignment or information-recovery claims.",
        "ckpt": str(args.ckpt),
        "manifest": str(args.manifest),
        "checkpoint_step": checkpoint_step,
        "replay_step": replay_step,
        "seed": args.seed,
        "samples": args.samples,
        "n_train_stats": n_train,
        "n_eval": len(eval_idx),
        "cfg": {"dim": dim, "hidden_dim": hidden, "text_len": int(cfg.text_len),
                "text_frontend": str(cfg.text_frontend),
                "freeze_frontend_txt": bool(cfg.freeze_frontend_txt)},
        "head_weight": {"shape": list(weight.shape), "fro": _finite(weight.norm()),
                        "rms": _finite(weight.square().mean().sqrt())},
        "whitening": {"mean_norm": _finite(mu.norm()), "sigma_min": _finite(sigma.min()),
                      "sigma_max": _finite(sigma.max()), "sigma_median": _finite(sigma.median()),
                      "fit_split": f"first {n_train} samples, eval on the rest"},
        "input_geometry_token": h_geom,
        "records": records,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output": str(out_path), "maps": list(records)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
