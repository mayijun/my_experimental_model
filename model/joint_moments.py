"""Paired image/text second-order moments for C93 (DEV, not used by training).

Mathematics: math/dev.md#sec-2.2.14.27 and
LeanMath/AntiCollapse/SecondOrder/JointCrossMoments.lean.

The two input tensors must already be corresponding observation rows.  In
particular, do not pass the Cartesian product of all image patches and all
text tokens.  This module does not infer alignment, normalize cross-covariance,
compute SVD/CCA, or define a training loss.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch

from model.cumulative_memory import moment_autocast_disabled, moment_matmul


@dataclass
class JointCrossMoments:
    """Unscaled centered moments of paired image/text rows.

    ``C_IT`` is ``sum_b (I_b-mu_I)(T_b-mu_T)^T``; covariance is ``C/n``.
    Empty states have ``n=0`` and zero tensors.  All accumulators are fp32.
    """

    n: torch.Tensor
    mu_i: torch.Tensor
    mu_t: torch.Tensor
    c_ii: torch.Tensor
    c_it: torch.Tensor
    c_tt: torch.Tensor

    @classmethod
    def empty(cls, d_i: int, d_t: int, *, device=None) -> "JointCrossMoments":
        if d_i <= 0 or d_t <= 0:
            raise ValueError("d_i and d_t must be positive")
        z_i = torch.zeros(d_i, device=device, dtype=torch.float32)
        z_t = torch.zeros(d_t, device=device, dtype=torch.float32)
        return cls(
            n=torch.zeros((), device=device, dtype=torch.float32),
            mu_i=z_i,
            mu_t=z_t,
            c_ii=torch.zeros(d_i, d_i, device=device, dtype=torch.float32),
            c_it=torch.zeros(d_i, d_t, device=device, dtype=torch.float32),
            c_tt=torch.zeros(d_t, d_t, device=device, dtype=torch.float32),
        )

    def detach(self) -> "JointCrossMoments":
        return JointCrossMoments(**{k: v.detach() for k, v in self.__dict__.items()})

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.__dict__.items()}

    @classmethod
    def load_state_dict(cls, state: Dict[str, torch.Tensor], *, device=None) -> "JointCrossMoments":
        keys = {"n", "mu_i", "mu_t", "c_ii", "c_it", "c_tt"}
        if set(state) != keys:
            raise ValueError(f"joint moment state keys must be {sorted(keys)}")
        return cls(**{k: torch.as_tensor(v, dtype=torch.float32, device=device)
                      for k, v in state.items()})

    def to(self, device) -> "JointCrossMoments":
        return JointCrossMoments(**{k: v.to(device) for k, v in self.__dict__.items()})


def aggregate_joint(image_rows: torch.Tensor, text_rows: torch.Tensor) -> JointCrossMoments:
    """Aggregate exactly aligned rows with shapes ``[N,d_i]``/``[N,d_t]``.

    Higher-rank tensors are rejected intentionally: flattening patch/token
    dimensions silently creates pairs that were not observed as pairs.
    Empty ``N=0`` returns connected zero moments rather than NaN means.
    """
    if image_rows.ndim != 2 or text_rows.ndim != 2:
        raise ValueError("image_rows and text_rows must be [N,d] aligned rows")
    if image_rows.size(0) != text_rows.size(0):
        raise ValueError("image_rows and text_rows must have the same N")
    if image_rows.size(1) <= 0 or text_rows.size(1) <= 0:
        raise ValueError("feature dimensions must be positive")
    xi = image_rows.float()
    xt = text_rows.float()
    n_value = xi.size(0)
    n = torch.tensor(float(n_value), device=xi.device, dtype=torch.float32)
    if n_value == 0:
        # Matmuls over an empty row dimension are exact zeros and preserve a
        # differentiable path to the caller's empty inputs; no mean is formed.
        return JointCrossMoments(
            n=n,
            # sum(dim=0) preserves [d_i]/[d_t] for an empty row dimension.
            mu_i=xi.sum(dim=0),
            mu_t=xt.sum(dim=0),
            c_ii=moment_matmul(xi.t(), xi),
            c_it=moment_matmul(xi.t(), xt),
            c_tt=moment_matmul(xt.t(), xt),
        )
    with moment_autocast_disabled(xi.device):
        mu_i = xi.mean(dim=0)
        mu_t = xt.mean(dim=0)
        ci = xi - mu_i
        ct = xt - mu_t
    return JointCrossMoments(
        n=n, mu_i=mu_i, mu_t=mu_t,
        c_ii=moment_matmul(ci.t(), ci),
        c_it=moment_matmul(ci.t(), ct),
        c_tt=moment_matmul(ct.t(), ct),
    )


def _check_compatible(a: JointCrossMoments, b: JointCrossMoments) -> None:
    for m in (a, b):
        d_i = m.mu_i.numel()
        d_t = m.mu_t.numel()
        expected = {
            "n": (), "c_ii": (d_i, d_i),
            "c_it": (d_i, d_t), "c_tt": (d_t, d_t),
        }
        for name, shape in expected.items():
            if getattr(m, name).shape != shape:
                raise ValueError(f"invalid {name} shape {getattr(m, name).shape}, expected {shape}")
    if a.mu_i.shape != b.mu_i.shape or a.mu_t.shape != b.mu_t.shape:
        raise ValueError("incompatible image/text feature dimensions")


def _mean_denominator(n: torch.Tensor) -> torch.Tensor:
    """Divide by any positive weighted count, including 0<n<1.

    Only the both-empty n=0 case needs a dummy denominator to avoid 0/0.
    Clamping to 1 would corrupt EMA means after an empty new block.
    """
    return torch.where(n > 0, n, torch.ones_like(n))


def merge_joint(a: JointCrossMoments, b: JointCrossMoments, *,
                detach_old: bool = False) -> JointCrossMoments:
    """Exact Chan merge of two finite blocks.

    Both sides carry gradients by default.  Set ``detach_old=True`` when a is
    historical memory and only the new block should receive gradient.
    """
    _check_compatible(a, b)
    if detach_old:
        a = a.detach()
    n = a.n + b.n
    denom = _mean_denominator(n)
    mu_i = (a.n * a.mu_i + b.n * b.mu_i) / denom
    mu_t = (a.n * a.mu_t + b.n * b.mu_t) / denom
    di = a.mu_i - b.mu_i
    dt = a.mu_t - b.mu_t
    between = a.n * b.n / denom
    return JointCrossMoments(
        n=n,
        mu_i=mu_i,
        mu_t=mu_t,
        c_ii=a.c_ii + b.c_ii + between * di.unsqueeze(1) * di.unsqueeze(0),
        c_it=a.c_it + b.c_it + between * di.unsqueeze(1) * dt.unsqueeze(0),
        c_tt=a.c_tt + b.c_tt + between * dt.unsqueeze(1) * dt.unsqueeze(0),
    )


def ema_merge_joint(old: JointCrossMoments, new: JointCrossMoments,
                    alpha: float, *, detach_old: bool = True) -> JointCrossMoments:
    """Exponentially forget old moments using the weighted Chan recurrence.

    ``alpha=1`` or empty old state returns ``new`` directly.  For
    ``0<alpha<1`` the returned n is a weighted count, not an observed sample
    count, and must not be used for the finite-union ``n-1`` rank bound.
    """
    if not 0.0 < float(alpha) <= 1.0:
        raise ValueError("alpha must be in (0,1]")
    _check_compatible(old, new)
    if alpha >= 1.0 or float(old.n.detach()) == 0.0:
        return new
    if detach_old:
        old = old.detach()
    wa = 1.0 - float(alpha)
    wb = float(alpha)
    n = wa * old.n + wb * new.n
    denom = _mean_denominator(n)
    mu_i = (wa * old.n * old.mu_i + wb * new.n * new.mu_i) / denom
    mu_t = (wa * old.n * old.mu_t + wb * new.n * new.mu_t) / denom
    di = old.mu_i - new.mu_i
    dt = old.mu_t - new.mu_t
    between = wa * wb * old.n * new.n / denom
    return JointCrossMoments(
        n=n,
        mu_i=mu_i,
        mu_t=mu_t,
        c_ii=wa * old.c_ii + wb * new.c_ii
        + between * di.unsqueeze(1) * di.unsqueeze(0),
        c_it=wa * old.c_it + wb * new.c_it
        + between * di.unsqueeze(1) * dt.unsqueeze(0),
        c_tt=wa * old.c_tt + wb * new.c_tt
        + between * dt.unsqueeze(1) * dt.unsqueeze(0),
    )
