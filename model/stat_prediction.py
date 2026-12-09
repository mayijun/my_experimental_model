"""C80: masked prediction of fixed-projection second-order statistics.

The predictor sees only visible context covariance coordinates, their mask and
the context projected mean.  Clean EMA target statistics never enter its input.
See math/dev.md §2.2.16-c80 and MaskedStatPrediction.lean for the exact finite
algebra and its boundaries.
"""
import math

import torch
import torch.nn as nn

from model.cumulative_memory import moment_autocast_disabled


def coordinate_indices(rank, device=None):
    return torch.triu_indices(rank, rank, offset=0, device=device)


def projected_covariance_stats(z, valid, projection):
    """Compute vech(C_Q), projected mean and valid count for each sequence.

    z: [B,L,d]; valid: [B,L]; projection: [d,r].  Statistics use fp32 and the
    population denominator N.  Masked input positions remain valid; padding is
    excluded.  N<2 rows return zero vectors and are marked invalid by caller.
    """
    if z.ndim != 3 or valid.shape != z.shape[:2]:
        raise ValueError("expected z [B,L,d] and matching valid [B,L]")
    q = projection.float()
    if q.ndim != 2 or q.size(0) != z.size(-1):
        raise ValueError("projection must have shape [d,r]")
    valid = valid.to(device=z.device, dtype=torch.bool)
    with moment_autocast_disabled(z.device):
        u = z.float() @ q
        v = valid.to(u.dtype).unsqueeze(-1)
        n = valid.sum(dim=1)
        safe_n = n.clamp_min(1).to(u.dtype)
        mean = (u * v).sum(dim=1) / safe_n.unsqueeze(-1)
        centered = (u - mean.unsqueeze(1)) * v
        cov = torch.einsum("bld,ble->bde", centered, centered) / safe_n.view(-1, 1, 1)
    rows, cols = coordinate_indices(q.size(1), z.device)
    return cov[:, rows, cols], mean, n


def sample_coordinate_mask(batch, num_coords, ratio, device):
    """Bernoulli hidden coordinates; rows with none take the empty-target zero."""
    if not 0.0 <= ratio < 1.0:
        raise ValueError("hidden ratio must be in [0,1)")
    return torch.rand(batch, num_coords, device=device) < ratio


class StatBlockPredictor(nn.Module):
    """Small per-modality MLP over [visible y_c, visible mask, mean_c]."""

    def __init__(self, rank, hidden_dim=None):
        super().__init__()
        self.rank = int(rank)
        self.num_coords = self.rank * (self.rank + 1) // 2
        hidden = int(hidden_dim or max(64, 2 * self.num_coords))
        # Visible y_c, visible mask, projected mean and log1p(valid count).
        input_dim = 2 * self.num_coords + self.rank + 1
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, self.num_coords),
        )

    def forward(self, context_stats, context_mean, hidden, context_count):
        visible = (~hidden).to(context_stats.dtype)
        # This is the exact C80 input boundary: hidden target coordinates are
        # zero before concatenation; the mask distinguishes zero from observed.
        erased = context_stats * visible
        count = torch.log1p(context_count.to(context_stats.dtype)).unsqueeze(-1)
        x = torch.cat([erased, visible, context_mean.to(context_stats.dtype), count], dim=-1)
        return self.net(x)


def masked_stat_prediction_loss(predictor, context_stats, context_mean,
                                context_count, target_stats, valid_rows, hidden):
    """Sequence-equal mean of hidden-coordinate MSE.

    valid_rows requires N>=2 in BOTH context and target.  Rows without a hidden
    coordinate are excluded.  No eligible row returns zero connected to the
    predictor's output parameters, not a claim of perfect prediction.
    """
    if context_stats.shape != target_stats.shape:
        raise ValueError("context/target statistic shape mismatch")
    if hidden.shape != context_stats.shape:
        raise ValueError("hidden mask must match statistic coordinates")
    batch, k = context_stats.shape
    if context_mean.shape != (batch, predictor.rank):
        raise ValueError("context mean shape mismatch")
    hidden = hidden.to(device=context_stats.device, dtype=torch.bool)
    valid_rows = valid_rows.to(device=context_stats.device, dtype=torch.bool)
    pred = predictor(context_stats, context_mean, hidden, context_count)
    sq = (pred - target_stats.detach()).square()
    hf = hidden.to(sq.dtype)
    counts = hf.sum(dim=1)
    per_row = (sq * hf).sum(dim=1) / counts.clamp_min(1.0)
    eligible = valid_rows & (counts > 0)
    if bool(eligible.any()):
        loss = per_row[eligible].mean()
    else:
        loss = predictor.net[-1].weight.sum() * 0.0
    info = {
        "valid": bool(eligible.any().detach()),
        "sequences": int(eligible.sum().detach()),
        "coords": int(counts[eligible].sum().detach()),
        "hidden_fraction": float(counts.mean().detach() / max(k, 1)),
    }
    return loss, info
