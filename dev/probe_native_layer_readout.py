#!/usr/bin/env python3
"""Layerwise student -> strong native text-pooler linear readout.

Generic checkpoint/manifest CLI; no run-specific defaults.  The teacher target
is the frozen native SigLIP text pooler with attention_mask=None at fixed
length (C55 protocol).  Student features come from the normal masked-valid
online text path at native hidden, proj, frontend, head and final Z, pooled by
valid mean, last valid position and physical last position.

This is a descriptive linear-in-features probe, not a training loss or an
information-theoretic upper bound.  Includes train-row permutation and simple
length/last-token controls.  lambda is fixed by the caller (default 10).
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob  # noqa: E402
from dev.probe_crossmodal_ridge import fit_ridge, retrieval_metrics  # noqa: E402


LAYERS = ("native", "proj", "frontend", "head", "z")
POOLS = ("mean", "valid_last", "physical_last")


def pool_tokens(hidden, valid):
    """Return mean/last-valid/physical-last rows for [B,L,D] features."""
    if hidden.ndim != 3 or valid.shape != hidden.shape[:2]:
        raise ValueError(f"hidden {tuple(hidden.shape)} / valid {tuple(valid.shape)} mismatch")
    if not valid.any(dim=1).all():
        raise ValueError("probe requires at least one valid token in every row")
    v = valid.to(dtype=hidden.dtype)
    mean = (hidden * v.unsqueeze(-1)).sum(1) / v.sum(1).clamp_min(1.0).unsqueeze(-1)
    positions = torch.arange(hidden.size(1), device=hidden.device)
    last_idx = (valid.long() * positions.unsqueeze(0)).max(dim=1).values
    rows = torch.arange(hidden.size(0), device=hidden.device)
    return {
        "mean": mean,
        "valid_last": hidden[rows, last_idx],
        "physical_last": hidden[:, -1],
    }


def r2_score(pred, target):
    residual = (pred - target).double().square().sum()
    total = (target.double() - target.double().mean(0)).square().sum().clamp_min(1e-12)
    return float(1.0 - residual / total)


def _hook_output(output):
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    if isinstance(output, tuple):
        return output[0]
    return output


def collect(model, tok, cfg, manifest, split, n, skip, seed, device):
    gen = mixture_iterator(
        manifest[split], tok, tok.pad_id, cfg.text_len, cfg.image_size,
        seed=seed, shuffle_buffer=0, include_source=True, augment=False)
    for _ in range(skip):
        next(gen)
    text_tower = model.text_online.patch_embed.text
    records = []
    model_dtype = next(model.parameters()).dtype
    for index in range(n):
        _img, ids, source = next(gen)
        ids = torch.as_tensor(ids).unsqueeze(0).to(device)
        valid = ids != tok.pad_id
        store = {}
        handles = []

        def capture(name):
            def hook(_module, _inputs, output):
                store[name] = _hook_output(output).detach()
            return hook

        enc = model.text_online
        native_handle = enc.patch_embed.text.register_forward_hook(capture("native"))
        handles.append(enc.patch_embed.proj.register_forward_hook(capture("proj")))
        handles.append(enc.frontend.register_forward_hook(capture("frontend")))
        handles.append(enc.head.register_forward_hook(capture("head")))
        with torch.no_grad():
            z, zv = enc(ids, pad_id=tok.pad_id)
            # Remove before the teacher call: the same tower is invoked again
            # with attention_mask=None and must not overwrite student native.
            native_handle.remove()
            # C55 strong readout: fixed-length ids, no attention mask.
            teacher = text_tower(input_ids=ids, attention_mask=None).pooler_output
        for handle in handles:
            handle.remove()
        if set(store) != {"native", "proj", "frontend", "head"}:
            raise RuntimeError(f"missing layer captures: {sorted(store)}")
        store["z"] = z
        features = {}
        for layer in LAYERS:
            for pool, value in pool_tokens(store[layer], valid).items():
                features[f"{layer}.{pool}"] = value[0].float().cpu()
        records.append({
            "features": features,
            "teacher": teacher[0].float().cpu(),
            "length": int(valid.sum().item()),
            "valid_last_id": int(ids[0, valid[0].long().sum() - 1].item()),
            "physical_last_id": int(ids[0, -1].item()),
            "source": source,
            "index": index,
        })
    return records


def stack(records, key):
    return torch.stack([r["features"][key] for r in records])


def metrics(pred, target):
    return {
        "r2": r2_score(pred, target),
        "cos": float(F.cosine_similarity(pred, target, dim=1).mean()),
        **retrieval_metrics(pred, target),
    }


def onehot(records, field, vocabulary_size):
    out = torch.zeros(len(records), vocabulary_size)
    for i, record in enumerate(records):
        value = record[field]
        if not 0 <= value < vocabulary_size:
            raise ValueError(f"{field}={value} outside vocabulary size {vocabulary_size}")
        out[i, value] = 1.0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--train-samples", type=int, default=128)
    ap.add_argument("--eval-samples", type=int, default=32)
    ap.add_argument("--eval-skips", default="0,32")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--features-output", required=True,
                    help="real collected features/IDs .pt for offline audit")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    if args.lam <= 0:
        raise SystemExit("--lam must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("this native-tower probe requires CUDA")
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.to(torch.bfloat16).eval()
    manifest = json.loads(Path(args.manifest).read_text())
    train = collect(model, tok, cfg, manifest, "train", args.train_samples,
                    0, args.seed, device)
    evals = {}
    for skip in [int(x) for x in args.eval_skips.split(",") if x.strip()]:
        evals[f"skip{skip}"] = collect(
            model, tok, cfg, manifest, "eval", args.eval_samples,
            skip, args.seed, device)

    y_train = torch.stack([r["teacher"] for r in train])
    all_records = train + [r for rows in evals.values() for r in rows]
    y_eval = {name: torch.stack([r["teacher"] for r in rows])
              for name, rows in evals.items()}
    vocab_size = max(max(r["valid_last_id"], r["physical_last_id"])
                     for r in all_records) + 1
    controls = {
        "length": (
            torch.tensor([[r["length"] / cfg.text_len] for r in train]),
            {name: torch.tensor([[r["length"] / cfg.text_len] for r in rows])
             for name, rows in evals.items()}),
        "valid_last_id": (
            onehot(train, "valid_last_id", vocab_size),
            {name: onehot(rows, "valid_last_id", vocab_size)
             for name, rows in evals.items()}),
        "physical_last_id": (
            onehot(train, "physical_last_id", vocab_size),
            {name: onehot(rows, "physical_last_id", vocab_size)
             for name, rows in evals.items()}),
    }

    out = {
        "schema": "native_layer_readout_v1",
        "ckpt": args.ckpt, "step": blob.get("step"), "seed": args.seed,
        "lam": args.lam, "train_samples": len(train),
        "eval_samples": args.eval_samples,
        "teacher_protocol": "online native text tower, ids fixed length, attention_mask=None, pooler_output",
        "student_protocol": "normal masked-valid clean text ids; no random token mask; hooks native/proj/frontend/head; final z; mean/last-valid/physical-last",
        "ridge": "train-only feature and target means; kernel solve (Xc Xc^T + lam I); no lambda selection",
        "vocab_size_observed": vocab_size,
        "results": {},
    }
    perm = torch.Generator().manual_seed(args.seed + 1701)
    permutation = torch.randperm(len(train), generator=perm)
    mean_pred = y_train.mean(0)[None, :].expand(args.eval_samples, -1)
    for name, target in y_eval.items():
        out.setdefault("mean_baseline", {})[name] = {
            "r2": r2_score(mean_pred, target)}

    feature_keys = [f"{layer}.{pool}" for layer in LAYERS for pool in POOLS]
    for key in feature_keys:
        x_train = stack(train, key)
        ridge = fit_ridge(x_train, y_train, args.lam)
        train_pred = ridge.predict(x_train)
        out["results"][f"{key}.trainfit"] = metrics(train_pred, y_train)
        for name, rows in evals.items():
            pred = ridge.predict(stack(rows, key))
            out["results"][f"{key}.{name}"] = metrics(pred, y_eval[name])
        # Pairing control: fit with permuted train rows, evaluate true pairs.
        perm_ridge = fit_ridge(x_train[permutation], y_train, args.lam)
        for name, rows in evals.items():
            pred = perm_ridge.predict(stack(rows, key))
            out["results"][f"{key}.{name}.trainperm"] = metrics(pred, y_eval[name])

    for key, (x_train, eval_x) in controls.items():
        ridge = fit_ridge(x_train, y_train, args.lam)
        for name, x in eval_x.items():
            pred = ridge.predict(x)
            out["results"][f"control_{key}.{name}"] = metrics(pred, y_eval[name])

    save = {
        "train": train, "evals": evals, "permutation": permutation,
        "vocab_size_observed": vocab_size,
    }
    torch.save(save, args.features_output)
    Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": args.output,
        "feature_keys": len(feature_keys),
        "mean_baseline": out["mean_baseline"],
        "native_mean": {k: v for k, v in out["results"].items()
                         if k.startswith("native.mean.")},
    }, indent=2))


if __name__ == "__main__":
    main()
