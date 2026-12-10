#!/usr/bin/env python3
"""C165 fixed-Z stochastic image-flow sampling diagnostics.

Loads a C66 checkpoint and a small eval panel, restores only flow adapters,
then measures repeatability, noise response, Euler-step change and own/other
condition response.  Optionally saves clamped RGB previews; raw tensors and
unclamped range statistics remain the numerical reference.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import load_blob, restore_tok  # noqa: E402
from model.config import config_from_checkpoint  # noqa: E402
from model.image_flow import sample_image_flow  # noqa: E402
from model.image_recon import denormalize_image  # noqa: E402
from model.jepa import MultimodalJEPA  # noqa: E402
from training.losses import maybe_autocast  # noqa: E402


def rel_rmse(a, b):
    return float((a.float() - b.float()).square().mean().sqrt())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("adapter")
    ap.add_argument("--output", required=True)
    ap.add_argument("--samples-per-window", type=int, default=4)
    ap.add_argument("--eval-skips", default="0,32")
    ap.add_argument("--noises", type=int, default=4)
    ap.add_argument("--steps-grid", default="1,2,4,8")
    ap.add_argument("--reference-steps", type=int, default=16)
    ap.add_argument("--save-previews", action="store_true")
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    blob = load_blob(a.ckpt)
    cfg = config_from_checkpoint(blob["cfg"])
    cfg.image_flow_weight = 0.1
    tok = restore_tok(blob)
    model = MultimodalJEPA(cfg, blob["vocab_size"]).to(device)
    model.load_state_dict_for_restore(blob["model"], strict=True)
    model.restore_missing_targets_from_online(blob["model"])
    adapter = torch.load(a.adapter, map_location="cpu", weights_only=True)
    model.image_flow.load_state_dict(adapter, strict=False)
    model.to(dtype=torch.bfloat16).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    man = json.loads(Path(a.manifest).read_text())
    steps_grid = [int(x) for x in a.steps_grid.split(",") if x.strip()]
    records = []

    for skip_text in a.eval_skips.split(","):
        skip = int(skip_text)
        gen = mixture_iterator(man["eval"], tok, tok.pad_id, cfg.text_len,
                              cfg.image_size, seed=123, shuffle_buffer=0,
                              include_source=True, augment=False)
        for _ in range(skip):
            next(gen)
        cache = []
        for index in range(a.samples_per_window):
            img, ids, source = next(gen)
            img = img.unsqueeze(0).to(device, dtype=torch.bfloat16)
            with torch.no_grad(), maybe_autocast(device):
                z, valid = model.image_online(img)
            cache.append({"image": img, "z": z, "valid": valid,
                          "index": index, "skip": skip, "source": str(source)})

        for row in cache:
            z, valid = row["z"], row["valid"]
            base_seed = 165000 + skip * 100 + row["index"]
            noises = []
            for k in range(a.noises):
                g = torch.Generator(device=device).manual_seed(base_seed + k)
                patch_dim = cfg.vision_patch ** 2 * cfg.image_channels
                noises.append(torch.randn(1, cfg.n_patches, patch_dim,
                                           generator=g, device=device, dtype=z.dtype))
            samples = {}
            with torch.no_grad(), maybe_autocast(device):
                for n in steps_grid + [a.reference_steps]:
                    samples[n] = [sample_image_flow(
                        model, z, valid, steps=n, noise=noise) for noise in noises]
                # Repeat the same noise at the primary 4-step setting.
                repeat = sample_image_flow(model, z, valid, steps=4, noise=noises[0])
                other = cache[(row["index"] + 1) % len(cache)]
                other_z = other["z"]
                other_samples = [sample_image_flow(
                    model, other_z, other["valid"], steps=4, noise=noise)
                    for noise in noises]

            primary = samples[4] if 4 in samples else samples[steps_grid[-1]]
            ref = samples[a.reference_steps]
            step_changes = {}
            for n in steps_grid:
                if n == a.reference_steps:
                    continue
                step_changes[str(n)] = statistics.fmean(
                    rel_rmse(x, y) for x, y in zip(samples[n], ref))
            noise_distances = []
            for i in range(len(primary)):
                for j in range(i + 1, len(primary)):
                    noise_distances.append(rel_rmse(primary[i], primary[j]))
            own_other = [rel_rmse(x, y) for x, y in zip(primary, other_samples)]
            raw_values = torch.cat([x.float().flatten() for x in primary])
            rec = {
                "skip": skip, "index": row["index"], "source": row["source"],
                "repeat_rmse": rel_rmse(primary[0], repeat),
                "noise_pair_rmse_mean": statistics.fmean(noise_distances),
                "noise_pair_rmse_min": min(noise_distances),
                "own_other_rmse_mean": statistics.fmean(own_other),
                "euler_change_to_reference_rmse": step_changes,
                "raw_min": float(raw_values.min()), "raw_max": float(raw_values.max()),
                "raw_outside_0_1_fraction": float(((raw_values < 0) | (raw_values > 1)).float().mean()),
                "finite": bool(torch.isfinite(raw_values).all()),
            }
            records.append(rec)
            print(json.dumps(rec), flush=True)
            if a.save_previews:
                # Preview-only clamping; numerical metrics above use raw output.
                from torchvision.utils import save_image
                preview_dir = Path(a.output).parent / "previews"
                preview_dir.mkdir(exist_ok=True)
                images = [denormalize_image(cfg, x, clamp=True)[0].float().cpu()
                          for x in [row["image"].float()] + primary]
                save_image(torch.stack(images), preview_dir /
                           f"skip{skip}_idx{row['index']}.png", nrow=len(images))

    summary = {}
    for key in ("repeat_rmse", "noise_pair_rmse_mean", "own_other_rmse_mean",
                "raw_outside_0_1_fraction"):
        vals = [r[key] for r in records if math.isfinite(r[key])]
        summary[key] = {"mean": statistics.fmean(vals) if vals else None,
                        "median": statistics.median(vals) if vals else None}
    euler = {}
    for n in steps_grid:
        key = str(n)
        vals = [r["euler_change_to_reference_rmse"].get(key) for r in records]
        vals = [v for v in vals if v is not None]
        if vals:
            euler[key] = statistics.fmean(vals)
    out = {"schema": "c165_sampling_diagnostics_v1", "ckpt": a.ckpt,
           "adapter": a.adapter, "samples": len(records),
           "noises_per_image": a.noises, "steps_grid": steps_grid,
           "reference_steps": a.reference_steps,
           "summary": summary, "euler_change_mean_to_reference": euler,
           "records": records,
           "boundary": ("small fixed eval panel; pixel RMSE does not measure semantic content, "
                        "generation quality or grounding. Other Z is a source-condition control, "
                        "not a verified semantic negative. Raw outputs are not clamped for metrics.")}
    Path(a.output).write_text(json.dumps(out, indent=2) + "\n")
    print("WROTE", a.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
