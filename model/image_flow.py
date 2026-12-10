"""C161: optional stochastic image-patch flow matching.

The flow branch shares the existing image decoder backbone and positional
embedding, but owns its patch input projection, time MLP and velocity head.
The deterministic ``ImageDecoder.forward`` path remains unchanged.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .flow import SinusoidalTimeEmbedding
from .image_recon import normalize_image_target


def image_to_patches(image: torch.Tensor, patch: int) -> torch.Tensor:
    """[B,C,H,W] -> [B,L,p*p*C] in row-major patch order."""
    if image.ndim != 4:
        raise ValueError(f"expected [B,C,H,W], got {tuple(image.shape)}")
    b, c, h, w = image.shape
    if h % patch or w % patch:
        raise ValueError(f"image {h}x{w} not divisible by patch={patch}")
    x = image.reshape(b, c, h // patch, patch, w // patch, patch)
    # [B,C,gy,py,gx,px] -> [B,gy,gx,C,py,px]
    x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
    return x.reshape(b, (h // patch) * (w // patch), c * patch * patch)


def patches_to_image(patches: torch.Tensor, channels: int, patch: int,
                     grid: int) -> torch.Tensor:
    """Inverse of :func:`image_to_patches` for a square grid."""
    if patches.ndim != 3 or patches.size(1) != grid * grid:
        raise ValueError(f"expected [B,{grid * grid},K], got {tuple(patches.shape)}")
    b = patches.size(0)
    x = patches.reshape(b, grid, grid, channels, patch, patch)
    # [B,gy,gx,C,py,px] -> [B,C,gy,py,gx,px]
    x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
    return x.reshape(b, channels, grid * patch, grid * patch)


def sample_image_flow(model, z: torch.Tensor, valid: torch.Tensor | None,
                      *, steps: int, generator: torch.Generator | None = None,
                      noise: torch.Tensor | None = None) -> torch.Tensor:
    """Euler-sample image patches from independent noise using the flow head."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    decoder = model.image_decoder
    flow = getattr(model, "image_flow", None)
    if flow is None:
        raise ValueError("image_flow_weight>0 is required for sampling")
    b, length, d = z.shape
    patch = int(model.cfg.vision_patch)
    channels = int(model.cfg.image_channels)
    grid = int(model.cfg.image_size) // patch
    if length != grid * grid:
        raise ValueError(f"expected {grid * grid} image tokens, got {length}")
    k = channels * patch * patch
    if noise is None:
        noise = torch.randn((b, length, k), device=z.device, dtype=z.dtype,
                            generator=generator)
    elif noise.shape != (b, length, k):
        raise ValueError(f"noise must be {(b, length, k)}, got {tuple(noise.shape)}")
    y = noise
    dt = 1.0 / float(steps)
    for index in range(steps):
        t = z.new_full((b,), (index + 0.5) * dt)
        velocity = flow.velocity(z, y, t, valid=valid)
        y = y + dt * velocity
    return patches_to_image(y.float(), channels, patch, grid)


def image_flow_loss(model, image: torch.Tensor, z: torch.Tensor,
                    valid: torch.Tensor | None, *,
                    generator: torch.Generator | None = None,
                    t: torch.Tensor | None = None,
                    noise: torch.Tensor | None = None) -> torch.Tensor:
    """Conditional image velocity regression over valid patch elements.

    Targets use the same affine RGB protocol as deterministic reconstruction.
    The denominator is ``N_valid * p*p*C``, independent of the legacy pixel and
    patch-sum reductions.  Empty valid sets return a graph-connected zero.
    """
    flow = getattr(model, "image_flow", None)
    if flow is None:
        zero = z.sum() * 0.0
        return zero
    cfg = model.cfg
    target_image = normalize_image_target(cfg, image)
    patch = int(cfg.vision_patch)
    y = image_to_patches(target_image, patch).to(dtype=z.dtype)
    b, length, k = y.shape
    if z.shape[:2] != (b, length):
        raise ValueError(f"z {tuple(z.shape)} incompatible with patches {tuple(y.shape)}")
    if valid is None:
        valid = torch.ones((b, length), dtype=torch.bool, device=z.device)
    if valid.shape != (b, length):
        raise ValueError(f"valid must be {(b, length)}, got {tuple(valid.shape)}")
    if not bool(torch.isfinite(y).all()):
        raise ValueError("non-finite image flow target")
    if noise is None:
        noise = torch.randn(y.shape, device=y.device, dtype=y.dtype,
                            generator=generator)
    elif noise.shape != y.shape:
        raise ValueError(f"noise must be {tuple(y.shape)}, got {tuple(noise.shape)}")
    if t is None:
        t = torch.rand((b,), device=y.device, dtype=y.dtype, generator=generator)
    elif t.shape != (b,):
        raise ValueError(f"t must be [B], got {tuple(t.shape)}")
    t_b = t[:, None, None]
    y_t = (1.0 - t_b) * noise + t_b * y
    target_velocity = y - noise
    pred = flow.velocity(z, y_t, t, valid=valid)
    sq = (pred.float() - target_velocity.float()).square()
    mask = valid.to(dtype=sq.dtype).unsqueeze(-1)
    total = (sq * mask).sum()
    count = valid.sum().to(dtype=sq.dtype) * k
    if float(count.detach()) <= 0:
        # Keep a path to the trainable flow input/head while defining zero for
        # an empty target.  No fake finite statistic or health claim is made.
        return pred.sum() * 0.0
    return total / count.clamp_min(1.0)


class ImageFlowDecoder(nn.Module):
    """Time/patch adapter around the existing deterministic image decoder."""

    def __init__(self, decoder, dim: int, patch_dim: int):
        super().__init__()
        # The backbone stays registered exactly once as ``image_decoder``.
        # Bypassing Module.__setattr__ avoids duplicate state_dict keys while
        # retaining a normal Python reference for the shared forward pass.
        object.__setattr__(self, "decoder", decoder)
        self.patch_in = nn.Linear(patch_dim, dim)
        self.time_embed = SinusoidalTimeEmbedding(dim)
        self.time_mlp = nn.Sequential(nn.Linear(dim, dim), nn.GELU(),
                                      nn.Linear(dim, dim))
        self.velocity_head = nn.Linear(dim, patch_dim)
        # Zero initial output makes the first predicted velocity zero without
        # changing the deterministic decoder head or its initialization.
        nn.init.zeros_(self.velocity_head.weight)
        nn.init.zeros_(self.velocity_head.bias)

    def velocity(self, z: torch.Tensor, noisy_patches: torch.Tensor,
                 t: torch.Tensor, valid: torch.Tensor | None = None):
        if z.shape[:2] != noisy_patches.shape[:2]:
            raise ValueError("z and noisy_patches must share [B,L]")
        h = z + self.patch_in(noisy_patches)
        time = self.time_mlp(self.time_embed(t).to(h.dtype))
        h = h + time.unsqueeze(1)
        h = self.decoder.decoder(h + self.decoder.pos_embed[:, :z.size(1)],
                                valid=valid)
        return self.velocity_head(h)
