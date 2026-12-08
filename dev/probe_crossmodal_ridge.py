#!/usr/bin/env python3
"""Direct cross-modal linear readout from frozen pooled Z (generic ckpt CLI).

Fits image->text and text->image ridge maps on a train split, then evaluates
on disjoint eval windows. This is a descriptive probe, not a training loss.

lambda follows the primal objective (X_c^T X_c + lambda I) W = X_c^T Y_c.
For n < d we use the equivalent n-by-n dual solve; no eval samples are used
for centering, fitting or lambda selection.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from data_prepare.hf_datasets import mixture_iterator
from dev.common.ckpt import build_model, load_blob
from model.encoder import masked_token_mean


def retrieval_metrics(image, text):
    """Cosine candidate metrics; mean rank is converted to 1-based here."""
    image = F.normalize(image.float(), dim=1)
    text = F.normalize(text.float(), dim=1)
    sim = image @ text.t()
    n = sim.size(0)
    if n < 2 or sim.shape != (n, n):
        raise ValueError(f"retrieval needs a square n>=2 matrix, got {tuple(sim.shape)}")
    labels = torch.arange(n, device=sim.device)
    own = sim.diag()
    other = (sim.sum(dim=1) - own) / (n - 1)
    row_top1 = float((sim.argmax(dim=1) == labels).float().mean())
    col_top1 = float((sim.argmax(dim=0) == labels).float().mean())
    return {
        "n": n,
        # Legacy names describe matrix axes, not an independent reverse ridge.
        "i2t_top1": row_top1,
        "t2i_top1": col_top1,
        "row_to_column_top1": row_top1,
        "column_to_row_top1": col_top1,
        "own_minus_other": float((own - other).mean()),
        "mean_rank": float((sim > own[:, None]).sum(dim=1).float().mean() + 1.0),
        "column_mean_rank_1based": float((sim > own[None, :]).sum(dim=0).float().mean() + 1.0),
        "paired_cos": float(own.mean()),
    }


class CenteredRidge:
    """Kernel-form ridge with train-only feature/target means."""

    def __init__(self, x_mean, y_mean, xc, alpha, lam):
        self.x_mean = x_mean
        self.y_mean = y_mean
        self.xc = xc
        self.alpha = alpha
        self.lam = float(lam)

    def predict(self, x):
        xc = (x.double() - self.x_mean)
        return (xc @ self.xc.t() @ self.alpha + self.y_mean).float()


def fit_ridge(x, y, lam):
    x = x.double()
    y = y.double()
    x_mean = x.mean(dim=0)
    y_mean = y.mean(dim=0)
    xc = x - x_mean
    yc = y - y_mean
    n = x.size(0)
    if n < 2:
        raise ValueError("ridge fit needs at least two paired samples")
    gram = xc @ xc.t()
    eye = torch.eye(n, dtype=gram.dtype, device=gram.device)
    alpha = torch.linalg.solve(gram + float(lam) * eye, yc)
    return CenteredRidge(x_mean, y_mean, xc, alpha, lam)


def collect_pairs(model, tok, cfg, manifest, split, n, skip, seed, device):
    gen = mixture_iterator(
        manifest[split], tok, tok.pad_id, cfg.text_len, cfg.image_size,
        seed=seed, shuffle_buffer=0, include_source=True, augment=False)
    for _ in range(skip):
        next(gen)
    images, texts = [], []
    model_dtype = next(model.parameters()).dtype
    with torch.no_grad():
        for _ in range(n):
            img, ids, _source = next(gen)
            img = img.unsqueeze(0).to(device=device, dtype=model_dtype)
            ids = torch.as_tensor(ids).unsqueeze(0).to(device)
            zi, vi = model.image_online(img)
            zt, vt = model.text_online(ids, pad_id=tok.pad_id)
            images.append(masked_token_mean(zi, vi)[0].float().cpu())
            texts.append(masked_token_mean(zt, vt)[0].float().cpu())
    return torch.stack(images), torch.stack(texts)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("manifest")
    p.add_argument("--train-samples", type=int, default=128)
    p.add_argument("--eval-samples", type=int, default=32)
    p.add_argument("--train-skip", type=int, default=0)
    p.add_argument("--eval-skips", default="0,32")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--lambdas", default="0.1,1,10,100")
    p.add_argument("--output", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.to(torch.bfloat16 if device.type == "cuda" else torch.float32).eval()
    manifest = json.loads(Path(args.manifest).read_text())
    train_i, train_t = collect_pairs(
        model, tok, cfg, manifest, "train", args.train_samples,
        args.train_skip, args.seed, device)
    eval_windows = {}
    for skip in [int(x) for x in args.eval_skips.split(",") if x.strip()]:
        eval_windows[f"skip{skip}"] = collect_pairs(
            model, tok, cfg, manifest, "eval", args.eval_samples,
            skip, args.seed, device)

    out = {
        "ckpt": args.ckpt, "manifest": args.manifest,
        "step": blob.get("step"), "seed": args.seed,
        "protocol": "clean unmasked online pooled Z; ridge fit on train split; "
                    "train-fit and held-out eval retrieval; 1-based row mean rank; "
                    "for a mapped direction row=query/source and column=candidate; "
                    "column metrics are not a separately fitted reverse map",
        "train_samples": args.train_samples,
        "eval_samples": args.eval_samples,
        "train_baseline": retrieval_metrics(train_i, train_t),
        "results": {},
    }
    for name, (ei, et) in eval_windows.items():
        out.setdefault("eval_baseline", {})[name] = retrieval_metrics(ei, et)

    for lam_text in args.lambdas.split(","):
        lam = float(lam_text)
        for direction, x_train, y_train, x_eval_name in (
            ("i2t", train_i, train_t, "image"),
            ("t2i", train_t, train_i, "text"),
        ):
            ridge = fit_ridge(x_train, y_train, lam)
            train_pred = ridge.predict(x_train)
            out["results"][f"{direction}_lam{lam:g}_trainfit"] = {
                "mapped_to": "text" if direction == "i2t" else "image",
                **retrieval_metrics(train_pred, y_train),
            }
            for name, (ei, et) in eval_windows.items():
                ex = ei if x_eval_name == "image" else et
                target = et if direction == "i2t" else ei
                pred = ridge.predict(ex)
                mse = float((pred - target).square().mean())
                cos = float(F.cosine_similarity(pred, target, dim=1).mean())
                out["results"][f"{direction}_lam{lam:g}_{name}"] = {
                    "mapped_to": "text" if direction == "i2t" else "image",
                    "mse": mse, "paired_cos_direct": cos,
                    **retrieval_metrics(pred, target),
                }
    out["boundary"] = (
        "Linear pooled readout only. The train split may overlap samples consumed "
        "by training and is not an independent encoder-training set. Train-fit "
        "retrieval measures linear fitting on the same rows, not generalization. "
        "No conclusion about nonlinear/token-level maps, mutual information, "
        "semantic equivalence, end-to-end training or anti-collapse.")
    Path(args.output).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
