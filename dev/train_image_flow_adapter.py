#!/usr/bin/env python3
"""C165: adapter-only image-flow velocity training and fixed-t evaluation.

The online image encoder is run once to cache Z.  The shared image decoder is
frozen; only image_flow.patch_in/time_mlp/velocity_head are optimized.  No EMA,
M-bar, full checkpoint or other training loss is updated.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import load_blob, restore_tok  # noqa: E402
from model.config import config_from_checkpoint  # noqa: E402
from model.image_flow import image_flow_loss, image_to_patches  # noqa: E402
from model.image_recon import normalize_image_target  # noqa: E402
from model.jepa import MultimodalJEPA  # noqa: E402
from training.losses import maybe_autocast  # noqa: E402


def finite_mean(values):
    vals = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    return statistics.fmean(vals) if vals else None


def aggregate_eval(rows, primary_t):
    out = {}
    for split in sorted({r["split"] for r in rows}):
        sr = [r for r in rows if r["split"] == split]
        for scope, selected in (("primary", [r for r in sr if r["t"] in primary_t]),
                                ("all_t", sr)):
            if not selected:
                continue
            pred = finite_mean([r["pred_mse"] for r in selected])
            zero = finite_mean([r["zero_mse"] for r in selected])
            mean = finite_mean([r["mean_mse"] for r in selected])
            out[f"{split}/{scope}"] = {
                "n": len(selected), "pred_mse": pred, "zero_mse": zero,
                "mean_baseline_mse": mean,
                "rel_zero": pred / zero if pred is not None and zero else None,
                "rel_mean": pred / mean if pred is not None and mean else None,
            }
        for t in sorted({r["t"] for r in sr}):
            tr = [r for r in sr if r["t"] == t]
            pred = finite_mean([r["pred_mse"] for r in tr])
            zero = finite_mean([r["zero_mse"] for r in tr])
            mean = finite_mean([r["mean_mse"] for r in tr])
            out[f"{split}/t{t:g}"] = {
                "n": len(tr), "pred_mse": pred, "zero_mse": zero,
                "mean_baseline_mse": mean,
                "rel_zero": pred / zero if pred is not None and zero else None,
                "rel_mean": pred / mean if pred is not None and mean else None,
            }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--train-samples", type=int, default=256)
    ap.add_argument("--eval-samples", type=int, default=32)
    ap.add_argument("--eval-skips", default="0,32")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--t-grid", default="0.2,0.5,0.8,1.0")
    ap.add_argument("--primary-t", default="0.2,0.5,0.8")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--resume-adapter", default="")
    a = ap.parse_args(argv)
    if min(a.train_samples, a.eval_samples, a.steps, a.accum) <= 0:
        raise SystemExit("sample counts/steps/accum must be positive")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    out_dir = Path(a.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    t_grid = [float(x) for x in a.t_grid.split(",") if x.strip()]
    primary_t = [float(x) for x in a.primary_t.split(",") if x.strip()]
    if any(t <= 0 or t > 1 for t in t_grid):
        raise SystemExit("t grid must be in (0,1]")

    blob = load_blob(a.ckpt)
    cfg = config_from_checkpoint(blob["cfg"])
    cfg.image_flow_weight = 0.1  # creates the branch; optimization uses raw MSE
    cfg.image_flow_sample_steps = 8
    tok = restore_tok(blob)
    model = MultimodalJEPA(cfg, blob["vocab_size"]).to(device)
    model.load_state_dict_for_restore(blob["model"], strict=True)
    model.restore_missing_targets_from_online(blob["model"])
    model.to(dtype=torch.bfloat16).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    flow_params = []
    for module in (model.image_flow.patch_in, model.image_flow.time_mlp,
                   model.image_flow.velocity_head):
        for p in module.parameters():
            p.requires_grad_(True)
            flow_params.append(p)
    if a.resume_adapter:
        state = torch.load(a.resume_adapter, map_location="cpu", weights_only=True)
        model.image_flow.load_state_dict(state, strict=False)
    opt = torch.optim.AdamW(flow_params, lr=a.lr)

    man = json.loads(Path(a.manifest).read_text())

    def stream(split, skip=0):
        gen = mixture_iterator(man[split], tok, tok.pad_id, cfg.text_len,
                              cfg.image_size, seed=123, shuffle_buffer=0,
                              include_source=True, augment=False)
        for _ in range(skip):
            next(gen)
        return gen

    @torch.no_grad()
    def cache(split, count, skip=0):
        gen = stream(split, skip)
        rows = []
        for index in range(count):
            img, ids, source = next(gen)
            img = img.unsqueeze(0).to(device, dtype=torch.bfloat16)
            with maybe_autocast(device):
                z, valid = model.image_online(img)
            rows.append({"image": img[0].float().cpu(), "z": z[0].cpu(),
                         "valid": valid[0].cpu(), "source": str(source),
                         "index": index, "skip": skip})
        print("CACHED", split, skip, len(rows), flush=True)
        return rows

    train = cache("train", a.train_samples)
    evals = {}
    for skip_text in a.eval_skips.split(","):
        skip = int(skip_text)
        evals[f"skip{skip}"] = cache("eval", a.eval_samples, skip)

    # Conditional-mean baseline for E[xi]=0: mean clean target patch vector.
    sum_y = None
    for row in train:
        y = image_to_patches(normalize_image_target(
            cfg, row["image"].unsqueeze(0)), cfg.vision_patch)[0].double()
        sum_y = y if sum_y is None else sum_y + y
    mean_y = (sum_y / len(train)).float()

    def to_gpu(row):
        return (row["image"].unsqueeze(0).to(device, dtype=torch.bfloat16),
                row["z"].unsqueeze(0).to(device, dtype=torch.bfloat16),
                row["valid"].unsqueeze(0).to(device))

    def evaluate(tag):
        rows = []
        for split, data in evals.items():
            for row in data:
                img, z, valid = to_gpu(row)
                noise_gen = torch.Generator(device="cpu").manual_seed(
                    790000 + row["skip"] * 1000 + row["index"])
                noise = torch.randn(z.shape[0], cfg.n_patches,
                                   cfg.vision_patch ** 2 * cfg.image_channels,
                                   generator=noise_gen).to(device, dtype=z.dtype)
                y = image_to_patches(normalize_image_target(
                    cfg, img.float()), cfg.vision_patch).to(dtype=z.dtype)
                target_v = y - noise
                zero_mse = target_v.float().square().mean().item()
                mean_pred = mean_y.unsqueeze(0).to(device)
                mean_mse = (mean_pred.float() - target_v.float()).square().mean().item()
                for t_value in t_grid:
                    t = z.new_full((1,), t_value)
                    with torch.no_grad(), maybe_autocast(device):
                        pred_mse = image_flow_loss(
                            model, img, z, valid, noise=noise, t=t).item()
                    if not math.isfinite(pred_mse):
                        raise RuntimeError("non-finite fixed-t evaluation")
                    rows.append({"stage": tag, "split": split,
                                 "index": row["index"], "skip": row["skip"],
                                 "t": t_value, "pred_mse": pred_mse,
                                 "zero_mse": zero_mse, "mean_mse": mean_mse})
        summary = aggregate_eval(rows, primary_t)
        print("EVAL", tag, json.dumps(summary), flush=True)
        return rows, summary

    initial_rows, initial_summary = evaluate("initial")
    train_log = []
    rng = random_rng = __import__("random").Random(a.seed)
    order = list(range(len(train)))
    rng.shuffle(order)
    cursor = 0
    step_start = time.time()
    for step in range(1, a.steps + 1):
        opt.zero_grad(set_to_none=True)
        losses = []
        grad_norm = None
        for _micro in range(a.accum):
            if cursor >= len(order):
                order = list(range(len(train)))
                rng.shuffle(order)
                cursor = 0
            row = train[order[cursor]]
            cursor += 1
            img, z, valid = to_gpu(row)
            with maybe_autocast(device):
                loss = image_flow_loss(model, img, z, valid)
            (loss / a.accum).backward()
            losses.append(float(loss.detach()))
        grad_norm = torch.nn.utils.clip_grad_norm_(flow_params, 1.0)
        opt.step()
        if step == 1 or step % a.log_every == 0 or step == a.steps:
            record = {"step": step, "loss_mean": statistics.fmean(losses),
                      "loss_last": losses[-1], "grad_norm": float(grad_norm),
                      "elapsed_seconds": time.time() - step_start}
            train_log.append(record)
            print("TRAIN", json.dumps(record), flush=True)

    final_rows, final_summary = evaluate("final")
    adapter = {k: v.detach().cpu() for k, v in model.image_flow.state_dict().items()}
    torch.save(adapter, out_dir / "adapter.pt")
    result = {
        "schema": "c165_adapter_speed_regression_v1", "ckpt": a.ckpt,
        "train_samples": len(train), "eval_samples": a.eval_samples,
        "eval_skips": list(evals), "steps": a.steps, "accum": a.accum,
        "optimizer": "AdamW adapter-only", "lr": a.lr, "seed": a.seed,
        "t_grid": t_grid, "primary_t": primary_t,
        "initial_summary": initial_summary, "final_summary": final_summary,
        "train_log": train_log,
        "boundary": "cached online Z; frozen encoder and shared decoder; no EMA/M-bar/full ckpt; fixed eval noise and t",
    }
    for window in evals:
        key = f"{window}/primary"
        item = final_summary.get(key, {})
        result.setdefault("gate", {})[window] = {
            "rel_zero": item.get("rel_zero"), "rel_mean": item.get("rel_mean"),
            "pass_zero_lt_0.95": (item.get("rel_zero") is not None and item["rel_zero"] < 0.95),
            "pass_mean_lt_0.95": (item.get("rel_mean") is not None and item["rel_mean"] < 0.95),
        }
    result["gate_pass"] = all(
        v["pass_zero_lt_0.95"] or v["pass_mean_lt_0.95"]
        for v in result["gate"].values())
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    rows = initial_rows + final_rows
    (out_dir / "eval_rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    print("WROTE", out_dir / "summary.json", "GATE", result["gate_pass"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
