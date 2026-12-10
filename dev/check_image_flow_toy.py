#!/usr/bin/env python3
"""C165 tiny synthetic conditional-flow mechanism checks.

Two explicitly synthetic regimes:
1. one target per condition: multiple noises should approach that target;
2. multiple appearance variants per condition: noise should select variants.

These are mechanism tests, not real-image evidence or semantic grounding.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.image_flow import ImageFlowDecoder, image_flow_loss, sample_image_flow  # noqa: E402


class ToyCfg:
    vision_patch = 1
    image_channels = 1
    image_size = 2
    dim = 8
    rgb_normalization = "none"


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = ToyCfg()
        from model.decoder import ImageDecoder
        decoder = ImageDecoder(2, 1, 1, 8, 2, depth=1,
                               backbone="transformer", attn_layers=1)
        self.image_decoder = decoder
        self.image_flow = ImageFlowDecoder(decoder, 8, 1)


def train_regime(variants, steps, lr, seed):
    torch.manual_seed(seed)
    model = ToyModel()
    opt = torch.optim.AdamW(model.image_flow.parameters(), lr=lr)
    # One condition vector shared by all samples in this toy regime.
    z = torch.zeros(1, 4, 8)
    valid = torch.ones(1, 4, dtype=torch.bool)
    images = torch.tensor(variants, dtype=torch.float32).reshape(-1, 1, 1, 2, 2)
    losses = []
    for step in range(steps):
        idx = step % len(images)
        opt.zero_grad(set_to_none=True)
        loss = image_flow_loss(model, images[idx], z, valid)
        loss.backward()
        opt.step()
        if step % max(1, steps // 10) == 0:
            losses.append(float(loss.detach()))
    return model, losses


def evaluate(model, variants, noise_count):
    z = torch.zeros(1, 4, 8)
    valid = torch.ones(1, 4, dtype=torch.bool)
    noises = [torch.full((1, 4, 1), value, dtype=torch.float32)
              for value in torch.linspace(-1.0, 1.0, noise_count)]
    samples = []
    for noise in noises:
        # One Euler step with t=0.5 is a diagnostic map, not a quality sampler.
        with torch.no_grad():
            out = sample_image_flow(model, z, valid, steps=4, noise=noise)
        samples.append(out)
    stacked = torch.cat(samples)
    targets = torch.tensor(variants, dtype=torch.float32).reshape(-1, 1, 2, 2)
    distances = torch.stack([(stacked - target.unsqueeze(0)).square().mean((1, 2, 3))
                             for target in targets])
    return {
        "sample_mean": float(stacked.mean()),
        "sample_std_across_noise": float(stacked.std(dim=0).mean()),
        "mean_min_distance_to_variant": float(distances.min(dim=0).values.sqrt().mean()),
        "distance_matrix": [[float(x) for x in row] for row in distances.sqrt().t().tolist()],
        "samples": [float(x) for x in stacked.flatten(1).mean(1).tolist()],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--noise-count", type=int, default=4)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    single = [[0.2, 0.4, 0.6, 0.8]]
    multi = [[0.1, 0.1, 0.1, 0.1], [0.9, 0.9, 0.9, 0.9]]
    out = {"schema": "c165_toy_flow_mechanism_v1", "steps": a.steps,
           "lr": a.lr, "regimes": {}}
    for name, variants in (("single_target", single), ("two_appearances", multi)):
        model, losses = train_regime(variants, a.steps, a.lr, 165)
        metrics = evaluate(model, variants, a.noise_count)
        out["regimes"][name] = {"train_losses": losses, **metrics}
        print(name, json.dumps({k: v for k, v in metrics.items()
                                if k != "distance_matrix"}), flush=True)
    out["boundary"] = ("synthetic explicit conditions only; no real images, semantic labels, "
                       "generalization or grounding claim. A shared condition cannot identify "
                       "which appearance noise should select; this tests coverage, not correctness.")
    Path(a.output).write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
