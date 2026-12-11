"""Read-only upper bound: can student tokens linearly recover teacher identity?

For every eval sample this probe captures, in one clean forward pass:

  * student text tokens at several depths (frontend / head / final Z),
  * student image final Z tokens,
  * the frozen SigLIP teacher's native pooler outputs (text, image),
  * the frozen teacher's own token outputs (control).

It then fits ridge maps from several *readouts* of the student tokens to the
teacher's self-modality pooler, and evaluates held-out cross-modal retrieval
between the predicted text feature and the true image pooler (and the reverse).

Readouts compared on the identical token set:

  mean      masked token mean                        [d]
  flatten   fixed token layout, zero-filled          [L*d] / [N*d]
  cov       upper triangle of centered covariance    [d(d+1)/2]

The teacher-token control answers whether the probe can recover identity when
it is present at all.  The student flatten readout is the linear upper bound
for any position-aware linear readout; mean is the current evaluation baseline.

Read-only: loads a checkpoint, never writes weights, does not build
target/anchor/decoder/velocity, and does not touch the optimizer.  This is a
finite held-out linear decodability probe, not semantic alignment, causal
attribution, or a token-grounding proof.

Usage:
  JEPA_REPO=/root/JEPA python dev/probe_token_readout_bound.py CKPT MANIFEST \
    --output /root/autodl-tmp/readout.json --samples 512 --seed 123
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(os.environ.get("JEPA_REPO", str(Path(__file__).resolve().parents[1]))).expanduser()
if (_REPO_ROOT / "dev" / "common" / "ckpt.py").is_file():
    sys.path.insert(0, str(_REPO_ROOT))
else:
    sys.path.insert(0, os.getcwd())

from data_prepare.hf_datasets import mixture_iterator
from inference.run import load_checkpoint
from model.encoder import masked_token_mean


def _finite(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _split_indices(n: int, seed: int, train_frac: float = 0.6, val_frac: float = 0.2):
    gen = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(n, generator=gen)
    n_train = max(1, int(round(train_frac * n)))
    n_val = max(1, int(round(val_frac * n)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1
    return perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]


def _standardize_fit(x: torch.Tensor):
    mean = x.mean(dim=0)
    std = x.std(dim=0, unbiased=False)
    live = std > 1e-8
    std = torch.where(live, std, torch.ones_like(std))
    return mean, std, live


def _ridge_fit_predict(x_fit, y_fit, x_eval, lam: float):
    """Ridge with train-fold standardization; primal or dual by shape."""
    x_fit, y_fit, x_eval = x_fit.float(), y_fit.float(), x_eval.float()
    x_mean, x_std, _ = _standardize_fit(x_fit)
    y_mean, y_std, _ = _standardize_fit(y_fit)
    xf = (x_fit - x_mean) / x_std
    yf = (y_fit - y_mean) / y_std
    xe = (x_eval - x_mean) / x_std
    n, d = xf.shape
    if d <= n:
        gram = xf.t() @ xf
        rhs = xf.t() @ yf
        evals, evecs = torch.linalg.eigh(gram)
        coef = evecs @ ((evecs.t() @ rhs) / (evals + float(lam)).unsqueeze(1))
        pred_std = xe @ coef
    else:
        gram = xf @ xf.t()
        evals, evecs = torch.linalg.eigh(gram)
        alpha = evecs @ ((evecs.t() @ yf) / (evals + float(lam)).unsqueeze(1))
        pred_std = (xe @ xf.t()) @ alpha
    return pred_std * y_std + y_mean, pred_std, (y_mean, y_std)


def _r2(pred_std: torch.Tensor, y_true: torch.Tensor, stats) -> float:
    y_mean, y_std = stats
    target = (y_true - y_mean) / y_std
    residual = (pred_std - target).square().sum()
    total = target.square().sum().clamp_min(1e-12)
    return float(1.0 - residual / total)


def _retrieval(query: torch.Tensor, key: torch.Tensor) -> dict:
    q = F.normalize(query.float(), dim=1)
    k = F.normalize(key.float(), dim=1)
    sim = q @ k.t()
    n = sim.size(0)
    labels = torch.arange(n)
    own = sim.diag()
    other = (sim.sum(dim=1) - own) / max(n - 1, 1)
    return {
        "n": int(n),
        "i2t_top1": _finite((sim.argmax(dim=1) == labels).float().mean()),
        "t2i_top1": _finite((sim.argmax(dim=0) == labels).float().mean()),
        "own_minus_other": _finite((own - other).mean()),
        "own_cos_mean": _finite(own.mean()),
        "chance_top1": _finite(1.0 / n),
    }


def _window_retrieval(query: torch.Tensor, key: torch.Tensor, size: int) -> dict:
    n = int(query.size(0))
    if size < 2 or n < size:
        return {"window": int(size), "n_windows": 0, "top1_mean": None}
    values = []
    for start in range(0, n - size + 1, size):
        res = _retrieval(query[start:start + size], key[start:start + size])
        values.append(0.5 * (res["i2t_top1"] + res["t2i_top1"]))
    return {"window": int(size), "n_windows": len(values),
            "top1_mean": _finite(sum(values) / len(values))}


def _select_lambda(x_tr, y_tr, x_val, y_val, lambdas):
    best = None
    for lam in lambdas:
        _pred, pred_std, stats = _ridge_fit_predict(x_tr, y_tr, x_val, lam)
        score = _r2(pred_std, y_val, stats)
        if best is None or score > best["val_r2"]:
            best = {"lambda": float(lam), "val_r2": float(score)}
    return best


def _ridge_eval(x_tr, y_tr, x_val, y_val, x_hold, y_hold, lambdas):
    chosen = _select_lambda(x_tr, y_tr, x_val, y_val, lambdas)
    x_fit = torch.cat([x_tr, x_val], dim=0)
    y_fit = torch.cat([y_tr, y_val], dim=0)
    pred, pred_std, stats = _ridge_fit_predict(x_fit, y_fit, x_hold, chosen["lambda"])
    return {
        "lambda": chosen["lambda"],
        "val_r2": _finite(chosen["val_r2"]),
        "holdout_r2": _finite(_r2(pred_std, y_hold, stats)),
        "holdout_cos": _finite(F.cosine_similarity(pred, y_hold, dim=1).mean()),
    }, pred


def _readout_features(tokens: torch.Tensor, valid: torch.Tensor, kind: str) -> torch.Tensor:
    """tokens [1,L,d], valid [1,L] -> fixed-length CPU feature."""
    z = tokens[0].float()
    mask = valid[0].to(device=z.device, dtype=torch.bool)
    if kind == "mean":
        return masked_token_mean(z.unsqueeze(0), valid)[0].float().cpu()
    if kind == "flatten":
        filled = torch.where(mask.unsqueeze(-1), z, torch.zeros_like(z))
        return filled.reshape(-1).cpu()
    if kind == "cov":
        zc = z[mask]
        if zc.size(0) < 2:
            return torch.zeros(z.size(-1) * (z.size(-1) + 1) // 2)
        # Autocast would cast this matmul to bf16 and break CPU eigh later.
        with torch.autocast(device_type="cuda", enabled=False):
            cov = zc.float().t() @ zc.float() / float(zc.size(0))
        idx = torch.triu_indices(cov.size(0), cov.size(1))
        return cov[idx[0], idx[1]].float().cpu()
    raise ValueError(kind)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--output", required=True)
    ap.add_argument("--split", choices=["eval", "train"], default="eval")
    ap.add_argument("--samples", type=int, default=512)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--ridge-lambdas", default="1e-3,1e-2,1e-1,1,10")
    ap.add_argument("--depths", default="final,head",
                    help="student text depths to test (frontend is heavier)")
    ap.add_argument("--readouts", default="mean,flatten,cov")
    ap.add_argument("--include-image", type=int, default=1)
    ap.add_argument("--windows", default="2,4,8")
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("this probe requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    model, cfg, tokenizer = load_checkpoint(args.ckpt, device)
    model.eval()
    pad_id = tokenizer.pad_id

    image_enc = model.image_online
    text_enc = model.text_online
    if getattr(image_enc, "frontend_name", "") != "siglip2" or \
            getattr(text_enc, "frontend_name", "") != "siglip2_text":
        raise SystemExit("this probe requires SigLIP2 image + text frontends")

    captured: dict = {}
    handles = []

    def _tower(name):
        def hook(_module, _inputs, output):
            pooler = getattr(output, "pooler_output", None)
            if pooler is None:
                raise RuntimeError(f"{name} tower has no pooler_output")
            captured[f"{name}_pooler"] = pooler.detach()
            hidden = getattr(output, "last_hidden_state", None)
            if hidden is not None:
                captured[f"{name}_tokens"] = hidden.detach()
        return hook

    def _depth(modality, depth):
        def hook(_module, _inputs, output):
            captured[(modality, depth)] = output.detach()
        return hook

    handles.append(image_enc.patch_embed.vision.register_forward_hook(_tower("teacher_image")))
    handles.append(text_enc.patch_embed.text.register_forward_hook(_tower("teacher_text")))
    for depth in str(args.depths).split(","):
        depth = depth.strip()
        if depth not in ("frontend", "head"):
            continue
        handles.append(text_enc.frontend.register_forward_hook(_depth("text", depth)))
        handles.append(text_enc.head.register_forward_hook(_depth("text", depth)))

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if args.split not in manifest or not manifest[args.split]:
        raise SystemExit(f"manifest has no non-empty split={args.split!r}")
    stream = mixture_iterator(manifest[args.split], tokenizer, pad_id, cfg.text_len,
                              cfg.image_size, seed=args.seed,
                              shuffle_buffer=0, include_source=False, augment=False)
    for _ in range(args.skip):
        next(stream)

    depths = [d.strip() for d in str(args.depths).split(",") if d.strip()]
    readouts = [r.strip() for r in str(args.readouts).split(",") if r.strip()]
    lambdas = [float(x) for x in str(args.ridge_lambdas).split(",") if x.strip()]
    text_feats = {f"text:{d}:{r}": [] for d in depths for r in readouts}
    image_feats = {f"image:final:{r}": [] for r in readouts}
    teacher = {"image": [], "text": [], "image_tokens": [], "text_tokens": [],
               "text_valid": [], "image_valid": []}

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for index in range(args.samples):
            img, ids = next(stream)
            img = img.unsqueeze(0).to(device=device, dtype=torch.float32)
            ids = torch.as_tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
            valid_txt = ids != pad_id
            if int(valid_txt.sum()) == 0:
                continue
            captured.clear()
            image_z, image_valid = image_enc(img)
            text_z, _text_valid = text_enc(ids, pad_id=pad_id)
            for key in ("teacher_image_pooler", "teacher_text_pooler"):
                if key not in captured:
                    raise RuntimeError(f"missing {key}; check SigLIP tower hooks")
            teacher["image"].append(captured["teacher_image_pooler"].float().reshape(-1).cpu())
            teacher["text"].append(captured["teacher_text_pooler"].float().reshape(-1).cpu())
            # Teacher token control: zero invalid text positions; image patches all valid.
            t_tokens = captured.get("teacher_text_tokens")
            if t_tokens is not None:
                filled = torch.where(valid_txt.unsqueeze(-1), t_tokens.float(),
                                     torch.zeros_like(t_tokens.float()))
                teacher["text_tokens"].append(filled[0].reshape(-1).cpu())
                teacher["text_valid"].append(valid_txt[0].cpu())
            i_tokens = captured.get("teacher_image_tokens")
            if i_tokens is not None:
                teacher["image_tokens"].append(i_tokens.float()[0].reshape(-1).cpu())
            # Student text readouts at each depth.
            for depth in depths:
                if depth == "final":
                    tokens = text_z
                elif ("text", depth) in captured:
                    tokens = captured[("text", depth)]
                else:
                    continue
                for kind in readouts:
                    text_feats[f"text:{depth}:{kind}"].append(
                        _readout_features(tokens, valid_txt, kind))
            if args.include_image:
                for kind in readouts:
                    image_feats[f"image:final:{kind}"].append(
                        _readout_features(image_z, image_valid, kind))
            if index == 0 or (index + 1) % 64 == 0:
                print(json.dumps({"progress": index + 1, "text_len": int(valid_txt.sum())}),
                      flush=True)
    for handle in handles:
        handle.remove()

    n = len(teacher["image"])
    if n < 60:
        raise SystemExit(f"only {n} valid samples; need at least 60")
    tr, va, ho = _split_indices(n, args.seed)
    y_teacher_img = torch.stack(teacher["image"])
    y_teacher_txt = torch.stack(teacher["text"])

    result = {
        "schema": "token_readout_bound_v1",
        "scope": "Read-only held-out linear decodability. Readouts are fitted on the "
                 "train+val portion of one eval stream and scored on the holdout portion. "
                 "Not semantic alignment, not causal attribution, not a token-grounding proof.",
        "ckpt": str(args.ckpt),
        "manifest": str(args.manifest),
        "split": args.split,
        "samples_used": n,
        "seed": args.seed,
        "cfg": {"dim": int(cfg.dim), "hidden_dim": int(cfg.hidden_dim or cfg.dim),
                "text_len": int(cfg.text_len), "text_frontend": str(cfg.text_frontend)},
        "split_sizes": {"train": len(tr), "val": len(va), "holdout": len(ho)},
        "teacher_native": {
            "all": _retrieval(y_teacher_txt, y_teacher_img),
            "holdout": _retrieval(y_teacher_txt[ho], y_teacher_img[ho]),
        },
        "readouts": {},
    }

    # Teacher token control: flatten the frozen teacher's own tokens -> its pooler.
    if teacher["text_tokens"] and teacher["image_tokens"]:
        try:
            xt = torch.stack(teacher["text_tokens"])
            xi = torch.stack(teacher["image_tokens"])
            stats, pred = _ridge_eval(xt[tr], y_teacher_txt[tr], xt[va], y_teacher_txt[va],
                                      xt[ho], y_teacher_txt[ho], lambdas)
            result["teacher_token_control"] = {
                "text_self": stats,
                "text_to_image_holdout": _retrieval(pred, y_teacher_img[ho]),
            }
            stats_i, pred_i = _ridge_eval(xi[tr], y_teacher_img[tr], xi[va], y_teacher_img[va],
                                          xi[ho], y_teacher_img[ho], lambdas)
            result["teacher_token_control"]["image_self"] = stats_i
            result["teacher_token_control"]["image_to_text_holdout"] = _retrieval(
                pred_i, y_teacher_txt[ho])
            del xt, xi, pred, pred_i
            teacher.pop("text_tokens", None)
            teacher.pop("image_tokens", None)
        except RuntimeError as exc:
            result["teacher_token_control"] = {"error": str(exc)[:300]}

    # Student readouts.
    for key, rows in text_feats.items():
        if not rows or len(rows) != n:
            continue
        x = torch.stack(rows)
        entry = {"in_dim": int(x.size(1))}
        stats, pred = _ridge_eval(x[tr], y_teacher_txt[tr], x[va], y_teacher_txt[va],
                                  x[ho], y_teacher_txt[ho], lambdas)
        entry["text_self"] = stats
        entry["text_to_image_holdout"] = _retrieval(pred, y_teacher_img[ho])
        entry["text_to_image_windows"] = [
            _window_retrieval(pred, y_teacher_img[ho], int(w))
            for w in str(args.windows).split(",") if int(w) >= 2
        ]
        # Permutation control: same predicted rows, deranged image order.
        perm = torch.roll(torch.arange(pred.size(0)), shifts=max(1, pred.size(0) // 2))
        entry["text_to_image_permuted"] = _retrieval(pred, y_teacher_img[ho][perm])
        result["readouts"][key] = entry
        del x, pred

    for key, rows in image_feats.items():
        if not rows or len(rows) != n:
            continue
        if not args.include_image:
            continue
        x = torch.stack(rows)
        entry = {"in_dim": int(x.size(1))}
        stats, pred = _ridge_eval(x[tr], y_teacher_img[tr], x[va], y_teacher_img[va],
                                  x[ho], y_teacher_img[ho], lambdas)
        entry["image_self"] = stats
        entry["image_to_text_holdout"] = _retrieval(pred, y_teacher_txt[ho])
        result["readouts"][key] = entry
        del x, pred

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        "output": str(out_path),
        "teacher_native_holdout": result["teacher_native"]["holdout"],
        "readouts": {k: {"in_dim": v["in_dim"],
                         "text_to_image_top1": v.get("text_to_image_holdout", {}).get("i2t_top1"),
                         "image_to_text_top1": v.get("image_to_text_holdout", {}).get("i2t_top1")}
                     for k, v in result["readouts"].items()},
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
