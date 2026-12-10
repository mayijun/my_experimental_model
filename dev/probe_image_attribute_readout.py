#!/usr/bin/env python3
"""Read-only image-level attribute readout from H_raw, Z and their concat.

Labels are phrase types occurring in ANY official sentence for an image.  This
avoids treating an unmentioned object in the first caption as a negative, but
remains a coarse weak label rather than exhaustive object presence or box
ground truth.  No encoder training or checkpoint write occurs.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import image_transform  # noqa: E402
from dev.probe_region_phrase import read_sentences_official  # noqa: E402
from inference.run import load_checkpoint  # noqa: E402
from training.losses import encode_with_frontend_capture  # noqa: E402

LABELS = ("vehicles", "animals")


def image_phrase_types(entities_root: Path, image_id: str):
    path = entities_root / "Sentences" / f"{image_id}.txt"
    types = set()
    for sentence in read_sentences_official(path):
        for phrase in sentence["phrases"]:
            types.update(str(x) for x in phrase["phrase_type"])
    return types


def auroc(scores, labels):
    positives = [float(s) for s, y in zip(scores, labels) if int(y) == 1]
    negatives = [float(s) for s, y in zip(scores, labels) if int(y) == 0]
    if not positives or not negatives:
        return None
    # Pairwise Mann-Whitney; ties count 0.5. n<=256, so exact and transparent.
    wins = 0.0
    for p in positives:
        for n in negatives:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(positives) * len(negatives))


def fit_ridge_classifier(x, y, lam=10.0):
    """Standardize columns on train only; dual ridge for n <= d."""
    x = x.double()
    y = y.double()
    mean = x.mean(0)
    std = x.std(0, unbiased=False).clamp_min(1e-6)
    xc = (x - mean) / std
    ymean = y.mean()
    yc = y - ymean
    n = x.size(0)
    alpha = torch.linalg.solve(xc @ xc.t() + lam * torch.eye(n, dtype=x.dtype), yc)

    def predict(query):
        q = (query.double() - mean) / std
        return ymean + (q @ xc.t()) @ alpha

    return predict


def collect_ids(root: Path, split: str, skip: int, count: int):
    ids = [x.strip() for x in (root / f"{split}.txt").read_text().splitlines() if x.strip()]
    out = ids[skip:skip + count]
    if len(out) != count:
        raise ValueError(f"requested {count} {split} ids at skip {skip}, got {len(out)}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("entities_root")
    ap.add_argument("images_root")
    ap.add_argument("--train-images", type=int, default=256)
    ap.add_argument("--eval-images", type=int, default=32)
    ap.add_argument("--eval-skips", default="0,32")
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if a.lam <= 0:
        raise SystemExit("lam must be positive")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    model, cfg, _tok = load_checkpoint(a.ckpt, device)
    model.eval()
    dtype = next(model.image_online.parameters()).dtype
    root = Path(a.entities_root)
    images_root = Path(a.images_root)

    def collect(split, skip, count):
        rows = []
        for order, image_id in enumerate(collect_ids(root, split, skip, count)):
            path = images_root / f"{image_id}.jpg"
            if not path.exists():
                path = images_root / image_id
            if not path.exists():
                raise FileNotFoundError(path)
            types = image_phrase_types(root, image_id)
            with Image.open(path) as pil:
                image = image_transform(pil, cfg.image_size, train=False)
            x = image.unsqueeze(0).to(device=device, dtype=dtype)
            with torch.no_grad():
                z, valid, _block, raw = encode_with_frontend_capture(model.image_online, x)
            v = valid[0]
            raw_pool = raw[0][v].float().mean(0).cpu()
            z_pool = z[0][v].float().mean(0).cpu()
            rows.append({"image_id": image_id, "order": order,
                         "labels": {name: int(name in types) for name in LABELS},
                         "raw": raw_pool, "z": z_pool})
        print("COLLECTED", split, skip, len(rows), flush=True)
        return rows

    train = collect("train", 0, a.train_images)
    evals = {f"skip{s}": collect("val", s, a.eval_images)
             for s in [int(x) for x in a.eval_skips.split(",") if x.strip()]}

    def features(rows, mode):
        if mode == "raw":
            return torch.stack([r["raw"] for r in rows])
        if mode == "z":
            return torch.stack([r["z"] for r in rows])
        if mode == "both":
            return torch.cat([torch.stack([r["raw"] for r in rows]),
                              torch.stack([r["z"] for r in rows])], dim=1)
        raise AssertionError(mode)

    out = {"schema": "image_attribute_readout_v1", "ckpt": a.ckpt,
           "labels": LABELS, "label_protocol": "phrase type in any official sentence",
           "train_images": len(train), "eval_images": a.eval_images,
           "lam": a.lam, "pool": "valid-token mean", "results": {}}
    for label in LABELS:
        yt = torch.tensor([r["labels"][label] for r in train])
        prevalence = float(yt.float().mean())
        out.setdefault("train_prevalence", {})[label] = prevalence
        out.setdefault("eval_prevalence", {})[label] = {
            name: statistics.fmean(r["labels"][label] for r in rows)
            for name, rows in evals.items()}
        for mode in ("raw", "z", "both"):
            xt = features(train, mode)
            predict = fit_ridge_classifier(xt, yt, a.lam)
            train_score = predict(xt)
            for split, rows in evals.items():
                ye = [r["labels"][label] for r in rows]
                score = predict(features(rows, mode))
                value = {
                    "auroc": auroc(score, ye),
                    "score_mean": float(score.mean()),
                    "score_std": float(score.std(unbiased=False)),
                    "n_positive": sum(ye), "n_negative": len(ye) - sum(ye),
                }
                out["results"][f"{label}.{mode}.{split}"] = value
            out["results"][f"{label}.{mode}.trainfit"] = {
                "auroc": auroc(train_score, yt), "n_positive": int(yt.sum())}
        # A fixed train-row permutation checks that image-specific pairing matters.
        perm = torch.Generator().manual_seed(1543)
        yp = yt[torch.randperm(len(yt), generator=perm)]
        predict = fit_ridge_classifier(features(train, "both"), yp, a.lam)
        for split, rows in evals.items():
            ye = [r["labels"][label] for r in rows]
            out["results"][f"{label}.both.{split}.trainperm"] = {
                "auroc": auroc(predict(features(rows, "both")), ye)}
    Path(a.output).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out["results"].items()
                      if ".trainfit" not in k}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
