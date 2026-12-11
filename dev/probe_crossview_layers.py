#!/usr/bin/env python3
"""E2.1 paired cross-modal signal screen at several encoder depths.

Read-only.  Captures paired sequence means at teacher_raw, embed,
frontend_norm, head and clean core.  Every layer is evaluated with the same
first-half train / second-half test protocol:

- train-mean-only target predictor;
- raw ridge U->V and V->U;
- same-test-fold permuted-pair ridge;
- optional fixed Gaussian random projection to a common width for a
  dimension-matched sensitivity comparison.

The main signal is improvement over BOTH mean-only and permuted-pair ridge,
not absolute MSE versus zero.  This is a linear screen, not nonlinear
information, retrieval, grounding, Jacobian or causal evidence.

Usage:
  python dev/probe_crossview_layers.py CKPT MANIFEST --samples 256 \
      --output layers.pt --report report.json --step 100
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from dev.peira_ridge import heldout_ridge_prediction  # noqa: E402
except ImportError:  # isolated remote staging; repository dev package may be older
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from peira_ridge import heldout_ridge_prediction  # noqa: E402

LAYERS = ("teacher_raw", "teacher_pooler", "embed", "frontend_norm", "head", "core")


def random_projection(x, width, generator):
    """Fixed per-layer Gaussian projection, normalized by source width."""
    d = x.shape[1]
    if d == width:
        return x
    g = torch.Generator(device="cpu").manual_seed(int(generator))
    w = torch.randn(d, width, generator=g, dtype=torch.float64) / (d ** 0.5)
    return x.double() @ w


def evaluate_layer(u, v, *, lam, permutations, seed, project_width=0):
    u, v = u.double(), v.double()
    n = u.shape[0]
    mid = n // 2
    if mid < 2 or n - mid < 2:
        return {"valid": False, "reason": "INSUFFICIENT_ROWS", "n": n}
    if project_width:
        u = random_projection(u, project_width, seed + 17)
        v = random_projection(v, project_width, seed + 19)
    out = {"valid": True, "n": n, "train_n": mid, "test_n": n - mid,
           "width_u": int(u.shape[1]), "width_v": int(v.shape[1]),
           "directions": {}}
    for direction, (a, b) in {
        "i2t": (u, v), "t2i": (v, u),
    }.items():
        at, bt = a[:mid], b[:mid]
        aq, bq = a[mid:], b[mid:]
        zero_mse = float(bq.square().mean())
        mean_pred = bt.mean(dim=0, keepdim=True).expand_as(bq)
        mean_mse = float((mean_pred - bq).square().mean())
        mean_rel = mean_mse / max(zero_mse, 1e-30)
        out["directions"][direction] = {
            "zero_mse": zero_mse,
            "mean_only_mse": mean_mse,
            "mean_only_relative_mse": mean_rel,
            "modes": {},
        }
        for centered in (False, True):
            real = heldout_ridge_prediction(
                at, bt, aq, bq, lam=lam, centered=centered)
            nulls = []
            generator = torch.Generator().manual_seed(seed + 194)
            for _ in range(permutations):
                perm = torch.randperm(aq.shape[0], generator=generator)
                cur = heldout_ridge_prediction(
                    at, bt, aq[perm], bq, lam=lam, centered=centered)
                if cur.get("valid"):
                    nulls.append(cur["relative_mse"])
            perm_mean = sum(nulls) / len(nulls) if nulls else None
            real_rel = real.get("relative_mse") if real.get("valid") else None
            pair_gain = (perm_mean - real_rel) if (
                perm_mean is not None and real_rel is not None) else None
            mean_gain = mean_rel - real_rel if real_rel is not None else None
            mode = "centered" if centered else "raw"
            out["directions"][direction]["modes"][mode] = {
                "ridge": real,
                "perm_relative_mse_mean": perm_mean,
                "perm_relative_mse_min": min(nulls) if nulls else None,
                "pair_specific_relative_mse_gain": pair_gain,
                "ridge_minus_mean_only_relative_mse": (
                    real_rel - mean_rel if real_rel is not None else None),
                "ridge_beats_mean_only": bool(mean_gain > 0) if mean_gain is not None else None,
                "ridge_beats_perm_mean": bool(pair_gain > 0) if pair_gain is not None else None,
            }
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt", nargs="?")
    p.add_argument("manifest", nargs="?")
    p.add_argument("--output", required=True, help="small .pt row archive")
    p.add_argument("--report", required=True, help="JSON metrics")
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--step", type=int)
    p.add_argument("--permutations", type=int, default=16)
    p.add_argument("--lambdas", default="0.03,0.1,0.3")
    p.add_argument("--project-width", type=int, default=256,
                   help="0 disables dimension-matched sensitivity projection")
    p.add_argument("--reuse-rows", action="store_true",
                   help="evaluate an existing --output archive without a model")
    p.add_argument("--splits", type=int, default=1,
                   help="number of deterministic paired-row permutations for stability")
    p.add_argument("--repo-root", default="")
    args = p.parse_args(argv)
    if args.repo_root:
        sys.path.append(str(Path(args.repo_root).resolve()))

    archive_path = Path(args.output)
    if args.reuse_rows:
        archive = torch.load(archive_path, map_location="cpu", weights_only=False)
    else:
        if not torch.cuda.is_available():
            raise SystemExit("checkpoint collection requires CUDA")
        from data_prepare.hf_datasets import mixture_iterator
        from inference.run import load_checkpoint
        from model.encoder import masked_token_mean

        device = torch.device("cuda")
        model, cfg, tokenizer = load_checkpoint(args.ckpt, device)
        model.eval()
        data = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        split = "eval" if data.get("eval") else "test"
        if not data.get(split):
            raise SystemExit("manifest has neither eval nor test rows")
        gen = mixture_iterator(
            data[split], tokenizer, tokenizer.pad_id, cfg.text_len,
            cfg.image_size, seed=args.seed, shuffle_buffer=0,
            include_source=False, augment=False)
        for _ in range(args.skip):
            next(gen)
        caps, handles = {}, []

        def capture(modality, layer):
            def hook(_module, _inputs, output):
                value = output
                if layer == "teacher_pooler":
                    pooled = getattr(output, "pooler_output", None)
                    if pooled is None and isinstance(output, (tuple, list)) and len(output) > 1:
                        pooled = output[1]
                    if pooled is None:
                        return
                    if pooled.ndim == 3:
                        pooled = pooled[:, 0]
                    if pooled.ndim != 2:
                        raise RuntimeError(f"bad pooler shape {tuple(pooled.shape)}")
                    caps[modality, layer] = pooled.detach()
                    return
                if hasattr(value, "last_hidden_state"):
                    value = value.last_hidden_state
                if not torch.is_tensor(value) and isinstance(value, (tuple, list)):
                    value = value[0]
                if not torch.is_tensor(value):
                    raise RuntimeError(f"bad capture {modality}/{layer}: {type(value)}")
                caps[modality, layer] = value.detach()
            return hook

        for modality, enc in (("image", model.image_online), ("text", model.text_online)):
            teacher = (getattr(enc.patch_embed, "vision", None)
                       or getattr(enc.patch_embed, "text", None))
            if teacher is not None:
                handles.append(teacher.register_forward_hook(
                    capture(modality, "teacher_raw")))
                handles.append(teacher.register_forward_hook(
                    capture(modality, "teacher_pooler")))
            handles.append(enc.patch_embed.register_forward_hook(
                capture(modality, "embed")))
            handles.append(enc.frontend.norm.register_forward_hook(
                capture(modality, "frontend_norm")))
            handles.append(enc.head.register_forward_hook(
                capture(modality, "head")))

        rows = {(m, layer): [] for m in ("image", "text") for layer in LAYERS}
        seen = set()
        stop_reason = "requested_samples_reached"
        dtype = next(model.image_online.parameters()).dtype
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(args.samples):
                    img, ids = next(gen)
                    key = (
                        hashlib.sha256(img.numpy().tobytes()).hexdigest(),
                        hashlib.sha256(torch.as_tensor(ids).numpy().tobytes()).hexdigest(),
                    )
                    if key in seen:
                        stop_reason = "first_content_repeat"
                        break
                    seen.add(key)
                    img = img.unsqueeze(0).to(device=device, dtype=dtype)
                    ids = torch.as_tensor(ids).unsqueeze(0).to(device)
                    zi, vi = model.image_online(img)
                    zt, vt = model.text_online(ids, pad_id=tokenizer.pad_id)
                    for modality, z, valid in (
                        ("image", zi, vi), ("text", zt, vt),
                    ):
                        rows[modality, "core"].append(
                            masked_token_mean(z.float(), valid)[0].cpu())
                        for layer in LAYERS[1:-1]:
                            if layer == "teacher_pooler":
                                pooled = caps.get((modality, layer))
                                if pooled is not None:
                                    rows[modality, layer].append(pooled[0].float().cpu())
                                continue
                            x = caps[modality, layer].float()
                            if x.ndim != 3 or x.shape[1] != valid.shape[1]:
                                raise RuntimeError(
                                    f"{modality}/{layer} shape {tuple(x.shape)} "
                                    f"vs valid {tuple(valid.shape)}")
                            rows[modality, layer].append(
                                masked_token_mean(x, valid)[0].cpu())
        finally:
            for handle in handles:
                handle.remove()

        archive = {
            "format": "e21_crossview_layers_v1",
            "ckpt": args.ckpt,
            "manifest": args.manifest,
            "split": split,
            "step": args.step,
            "seed": args.seed,
            "skip": args.skip,
            "n": len(rows["image", "core"]),
            "stop_reason": stop_reason,
            "source": "clean online/teacher token masked means; augment=False",
            "layers": {
                f"{m}:{layer}": torch.stack(rows[m, layer]).float()
                for m in ("image", "text") for layer in LAYERS
                if rows[m, layer]
            },
        }
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(archive, archive_path)

    lambdas = [float(x) for x in args.lambdas.split(",") if x.strip()]
    report = {
        "format": "e21_crossview_signal_report_v1",
        "ckpt": archive.get("ckpt"),
        "step": archive.get("step"),
        "split": archive.get("split"),
        "n": archive.get("n"),
        "seed": args.seed,
        "protocol": "first-half train; second-half test; same rows for all layers",
        "main_lambda": 0.1,
        "decision": "requires positive pair-specific gain over perm and ridge below mean-only",
        "project_width": args.project_width,
        "raw": {},
        "projected": {},
        "split_details": [],
    }
    for layer in LAYERS:
        ui = archive["layers"].get(f"image:{layer}")
        ut = archive["layers"].get(f"text:{layer}")
        if ui is None or ut is None:
            continue
        report["raw"][layer] = {}
        report["projected"][layer] = {}
        for lam in lambdas:
            report["raw"][layer][str(lam)] = evaluate_layer(
                ui, ut, lam=lam, permutations=args.permutations, seed=args.seed)
            if args.project_width:
                report["projected"][layer][str(lam)] = evaluate_layer(
                    ui, ut, lam=lam, permutations=args.permutations,
                    seed=args.seed + 1000, project_width=args.project_width)
            for split_index in range(1, max(1, args.splits)):
                generator = torch.Generator().manual_seed(
                    args.seed + 7919 * split_index)
                perm = torch.randperm(ui.shape[0], generator=generator)
                detail = {"split_index": split_index, "lambda": lam, "layer": layer}
                detail["raw"] = evaluate_layer(
                    ui[perm], ut[perm], lam=lam,
                    permutations=args.permutations, seed=args.seed + split_index)
                if args.project_width:
                    detail["projected"] = evaluate_layer(
                        ui[perm], ut[perm], lam=lam,
                        permutations=args.permutations,
                        seed=args.seed + 1000 + split_index,
                        project_width=args.project_width)
                report["split_details"].append(detail)

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("n={} split={}".format(report["n"], report["split"]))
    for kind in ("raw", "projected"):
        print("--", kind)
        for layer in LAYERS:
            item = report[kind].get(layer, {}).get("0.1")
            if not item or not item.get("valid"):
                continue
            fields = []
            for direction in ("i2t", "t2i"):
                d = item["directions"][direction]
                for mode in ("raw", "centered"):
                    x = d["modes"][mode]
                    ridge = x["ridge"]
                    fields.append(
                        "{}/{} mean={:.4f} ridge={} perm={} pairGain={} meanDelta={}".format(
                            direction, mode, d["mean_only_relative_mse"],
                            "{:.4f}".format(ridge["relative_mse"])
                            if ridge.get("valid") else "NA",
                            "{:.4f}".format(x["perm_relative_mse_mean"])
                            if x["perm_relative_mse_mean"] is not None else "NA",
                            "{:+.5f}".format(x["pair_specific_relative_mse_gain"])
                            if x["pair_specific_relative_mse_gain"] is not None else "NA",
                            "{:+.5f}".format(x["ridge_minus_mean_only_relative_mse"])
                            if x["ridge_minus_mean_only_relative_mse"] is not None else "NA",
                        ))
            print(layer, " | ".join(fields))
    print("wrote", args.report)


if __name__ == "__main__":
    main()
