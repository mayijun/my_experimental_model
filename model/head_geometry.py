"""C195: text-head geometry helpers (default-off experiment branches).

All modules here are opt-in through ``MJEPAConfig``:
  * ``text_head_input_norm="running_std"``: per-dimension running
    standardization of the text-head input H;
  * ``text_head_residual_scale>0``: fixed row-orthonormal JL residual branch
    added to the trainable linear head;
  * ``freeze_text_head``: freeze the text head's weight/bias (used with a
    checkpoint whose head matrix is a fixed JL map).

The modules are per-token/affine and do not use batch-level statistics in the
loss.  The running standardizer updates its buffers only in training mode.
No semantic alignment, PR preservation, or retrieval benefit is claimed.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def jl_matrix(out_dim: int, in_dim: int, seed: int) -> torch.Tensor:
    """Fixed row-orthonormal JL map [out_dim, in_dim], scaled by sqrt(in/out)."""
    if out_dim <= 0 or in_dim <= 0 or out_dim > in_dim:
        raise ValueError(f"invalid JL shape out={out_dim} in={in_dim}")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    a = torch.randn(in_dim, out_dim, generator=gen)
    q, _r = torch.linalg.qr(a)
    return (q.t() * math.sqrt(in_dim / out_dim)).contiguous()


class RunningTokenStandardizer(nn.Module):
    """Per-dimension running standardization over valid token rows.

    ``mean``/``var`` start at 0/1 (identity transform) and are updated with an
    EMA in training.  Evaluation uses the stored buffers, so there is no
    batch-dependence at inference.  DDP all-reduce is not implemented; this is
    an experimental single-GPU branch.
    """

    def __init__(self, dim: int, momentum: float = 0.01, eps: float = 1e-5):
        super().__init__()
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = int(dim)
        self.momentum = float(momentum)
        self.eps = float(eps)
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))

    def forward(self, h: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        if self.training:
            with torch.no_grad():
                rows = h.detach().float()
                if valid is not None:
                    rows = rows[valid.to(device=rows.device, dtype=torch.bool)]
                else:
                    rows = rows.reshape(-1, rows.size(-1))
                if rows.numel() > 0:
                    batch_mean = rows.mean(dim=0)
                    batch_var = rows.var(dim=0, unbiased=False)
                    self.count += 1
                    # Bias correction: early steps move faster than the EMA.
                    m = max(self.momentum, 1.0 / float(self.count.item()))
                    self.mean.lerp_(batch_mean, m)
                    self.var.lerp_(batch_var, m)
        mean = self.mean.to(device=h.device, dtype=h.dtype)
        var = self.var.to(device=h.device, dtype=h.dtype)
        return (h - mean) / (var + self.eps).sqrt()


class JLResidualHead(nn.Module):
    """Dense linear head plus a fixed row-orthonormal JL residual branch.

    ``Z = W H + b + scale * (P H)``.  The JL buffer is non-persistent and is
    rebuilt deterministically from ``seed`` on construction; checkpoints keep
    only W/b, so old checkpoints load without new keys.
    """

    def __init__(self, out_dim: int, in_dim: int, seed: int, scale: float, bias: bool = True):
        super().__init__()
        if out_dim <= 0 or in_dim <= 0:
            raise ValueError("invalid head shape")
        self.out_dim = int(out_dim)
        self.in_dim = int(in_dim)
        self.scale = float(scale)
        self.weight = nn.Parameter(torch.empty(out_dim, in_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(in_dim) if in_dim > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)
        self.register_buffer("jl_proj", jl_matrix(out_dim, in_dim, seed), persistent=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        out = h @ self.weight.t()
        if self.bias is not None:
            out = out + self.bias
        if self.scale:
            # Keep the fixed JL branch in fp32 regardless of model dtype; cast back.
            p = self.jl_proj.to(device=h.device, dtype=torch.float32)
            residual = (h.float() @ p.t()).to(dtype=h.dtype)
            out = out + self.scale * residual
        return out


class LowRankJLHead(nn.Module):
    """Fixed JL base plus a trainable rank-``r`` residual: ``W = P + U Vᵀ``.

    ``V`` is initialized to zero and ``U`` to a small random matrix, so the
    forward map is exactly ``P H + b`` at initialization while ``V`` already
    receives a non-zero gradient (``U`` is the symmetry-breaking factor).  The
    residual rank is at most ``r``; this limits, but does not prevent, drift of
    the JL geometry.  The base ``P`` is non-persistent and rebuilt from ``seed``.
    Legacy dense ``head.weight`` keys are ignored on load; ``bias`` is reused.
    """

    def __init__(self, out_dim: int, in_dim: int, seed: int, rank: int = 16,
                 bias: bool = True):
        super().__init__()
        if out_dim <= 0 or in_dim <= 0 or rank <= 0:
            raise ValueError("invalid low-rank head shape")
        self.out_dim = int(out_dim)
        self.in_dim = int(in_dim)
        self.rank = int(rank)
        self.register_buffer("base", jl_matrix(out_dim, in_dim, seed), persistent=False)
        self.u = nn.Parameter(torch.empty(out_dim, rank))
        nn.init.normal_(self.u, std=0.02)
        self.v = nn.Parameter(torch.zeros(in_dim, rank))
        self.bias = nn.Parameter(torch.zeros(out_dim)) if bias else None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        hf = h.float()
        base = self.base.to(device=h.device, dtype=torch.float32)
        out = hf @ base.t()
        # V is zero at init, so U Vᵀ is exactly zero; V gets gradient first.
        v = self.v.to(device=h.device, dtype=torch.float32)
        u = self.u.to(device=h.device, dtype=torch.float32)
        out = out + (hf @ v) @ u.t()
        out = out.to(dtype=h.dtype)
        if self.bias is not None:
            out = out + self.bias
        return out

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Old checkpoints store a dense head.weight; the JL base is rebuilt
        # from the seed, so this key is intentionally ignored.
        state_dict.pop(prefix + "weight", None)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)
