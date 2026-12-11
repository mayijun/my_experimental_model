"""Independent C194 PEIRA-style raw ridge-SNR reference operators.

This module is deliberately NOT imported by model/ or training/ and exposes no
production config switch.  It implements the finite empirical objective in
math/dev.md §2.2.14.29 for paired rows ``U,V`` with the same width ``d``:

    Q_U = S_UU/n, Q_V = S_VV/n, C = (S_UV + S_UV.T)/(2n)
    A = Q_U + Q_V + lambda I
    L = -0.5 tr(C A^-1) + 0.5 lambda (tr Q_U + tr Q_V)

Important boundaries:
- raw/uncentered moments add exactly; no Chan mean-shift term;
- lambda > 0 makes A positive definite even when n=1 and covariance is rank 0;
- this is a ridge prediction score, not unbiased CCA or a semantic guarantee;
- ``peira_objective`` differentiates the complete supplied matrix (joint mode).
  Prefix-detached training needs separate window state and is intentionally not
  hidden behind this function;
- DDP global moments must be summed before evaluating the nonlinear objective.
  With torch.distributed.nn.functional.all_reduce (backward SUM), do NOT multiply
  the loss by world size again.  A custom identity-backward reduction instead
  requires local loss*world_size under DDP averaging.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from model.cumulative_memory import moment_autocast_disabled, moment_matmul


@dataclass
class RawPairedMoments:
    """Uncentered paired sums.  All matrices have shape [d,d], n is integer."""

    n: int
    suu: torch.Tensor
    svv: torch.Tensor
    suv: torch.Tensor

    @classmethod
    def zeros(cls, d: int, device=None, dtype=torch.float32):
        return cls(
            n=0,
            suu=torch.zeros(d, d, device=device, dtype=dtype),
            svv=torch.zeros(d, d, device=device, dtype=dtype),
            suv=torch.zeros(d, d, device=device, dtype=dtype),
        )

    @classmethod
    def from_rows(cls, u: torch.Tensor, v: torch.Tensor):
        u, v = _validate_rows(u, v)
        n = int(u.shape[0])
        if n == 0:
            return cls.zeros(u.shape[1], device=u.device, dtype=torch.float32)
        with moment_autocast_disabled(u.device):
            dtype = torch.float64 if u.dtype == torch.float64 or v.dtype == torch.float64 else torch.float32
            uf, vf = u.to(dtype), v.to(dtype)
            return cls(
                n=n,
                suu=moment_matmul(uf.t(), uf),
                svv=moment_matmul(vf.t(), vf),
                suv=moment_matmul(uf.t(), vf),
            )

    def clone(self):
        return RawPairedMoments(self.n, self.suu.clone(), self.svv.clone(),
                                self.suv.clone())

    def detach(self):
        return RawPairedMoments(self.n, self.suu.detach(), self.svv.detach(),
                                self.suv.detach())

    def add(self, other: "RawPairedMoments") -> "RawPairedMoments":
        _check_same(self, other)
        return RawPairedMoments(
            self.n + other.n, self.suu + other.suu,
            self.svv + other.svv, self.suv + other.suv)

    def detached_add_current(self, current: "RawPairedMoments"):
        """Prefix mode: old moments are constants, current graph is retained."""
        _check_same(self, current)
        old = self.detach()
        return RawPairedMoments(
            old.n + current.n, old.suu + current.suu,
            old.svv + current.svv, old.suv + current.suv)

    def to(self, device):
        return RawPairedMoments(self.n, self.suu.to(device), self.svv.to(device),
                                self.suv.to(device))

    def state_dict(self):
        """Step-window state only; optimizer-step-boundary checkpoints do not
        currently persist it.  Never pass a serialized autograd graph."""
        return {"format": "c194_raw_paired_v1", "n": self.n,
                "suu": self.suu.detach().clone(),
                "svv": self.svv.detach().clone(),
                "suv": self.suv.detach().clone()}

    @classmethod
    def from_state_dict(cls, state):
        if state.get("format") != "c194_raw_paired_v1":
            raise ValueError("unsupported C194 moment format")
        n = int(state["n"])
        if n < 0:
            raise ValueError("negative C194 n")
        suu, svv, suv = state["suu"], state["svv"], state["suv"]
        if not (suu.shape == svv.shape == suv.shape and suu.ndim == 2
                and suu.shape[0] == suu.shape[1]):
            raise ValueError("C194 matrices must share square [d,d] shape")
        return cls(n=n, suu=suu, svv=svv, suv=suv)


def _validate_rows(u, v):
    if u.ndim != 2 or v.ndim != 2:
        raise ValueError("PEIRA rows must be [n,d]")
    if u.shape != v.shape:
        raise ValueError(f"PEIRA requires same-shaped paired rows, got {u.shape} / {v.shape}")
    if u.device != v.device:
        raise ValueError("paired rows must be on the same device")
    return u, v


def _check_same(a: RawPairedMoments, b: RawPairedMoments):
    if a.suu.shape != b.suu.shape or a.suv.shape != b.suv.shape:
        raise ValueError("cannot merge PEIRA moments with different widths")
    if a.suu.device != b.suu.device or a.suu.device != b.suv.device:
        raise ValueError("cannot merge PEIRA moments on different devices")


def global_moments_ddp(moments: RawPairedMoments):
    """SUM raw moments across ranks using autograd-aware all-reduce.

    Returns ``(global_moments, loss_scale)``.  ``loss_scale`` is always 1 for
    this backward-SUM convention: DDP's gradient averaging supplies the other
    ``1/W``.  With world_size=1 this is an identity and retains the local graph.
    All ranks must call with the same d and participate even when n=0.
    """
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return moments, 1.0
    world = dist.get_world_size()
    if world == 1:
        return moments, 1.0
    n = torch.tensor([moments.n], dtype=torch.int64, device=moments.suu.device)
    dist.all_reduce(n, op=dist.ReduceOp.SUM)
    from torch.distributed.nn.functional import all_reduce as differentiable_all_reduce
    suu = differentiable_all_reduce(moments.suu, op=dist.ReduceOp.SUM)
    svv = differentiable_all_reduce(moments.svv, op=dist.ReduceOp.SUM)
    suv = differentiable_all_reduce(moments.suv, op=dist.ReduceOp.SUM)
    return RawPairedMoments(int(n.item()), suu, svv, suv), 1.0


def peira_from_moments(moments: RawPairedMoments, *, lam: float,
                       return_info: bool = False):
    """Differentiable joint objective from global raw sums.

    ``moments.n`` must be the global paired-row count and all sums must use the
    same rows.  ``lam`` is absolute in the per-row mean-square scale; callers
    must calibrate it rather than copying ImageNet/CIFAR values.
    """
    lam = float(lam)
    if not (lam > 0.0):
        raise ValueError("PEIRA lam must be > 0 for ridge solvability")
    if moments.n <= 0:
        zero = moments.suu.sum() * 0.0
        return (zero, {"valid": False, "reason": "N_LE_0"}) if return_info else zero
    n = float(moments.n)
    with moment_autocast_disabled(moments.suu.device):
        dtype = (torch.float64 if moments.suu.dtype == torch.float64
                 or moments.svv.dtype == torch.float64
                 or moments.suv.dtype == torch.float64 else torch.float32)
        suu = moments.suu.to(dtype)
        svv = moments.svv.to(dtype)
        suv = moments.suv.to(dtype)
        if not all(bool(torch.isfinite(x).all()) for x in (suu, svv, suv)):
            zero = suu.sum() * 0.0
            return (zero, {"valid": False, "reason": "NON_FINITE"}) if return_info else zero
        qu = suu / n
        qv = svv / n
        # Symmetrize the *cross* term.  The quadratic objective is unchanged
        # for a symmetric A because tr(S_UV A^-1)=tr(S_UV^T A^-1).
        c = (suv + suv.t()) / n  # Sigma_UV, no extra 1/2 (P194.1)
        a = qu + qv
        d = a.shape[0]
        a = 0.5 * (a + a.t()) + lam * torch.eye(
            d, dtype=a.dtype, device=a.device)
        # Cholesky gives a stable positive-definite solve at any n.  The explicit
        # jitter is not silently increased: lam itself is the declared ridge.
        try:
            chol = torch.linalg.cholesky(a)
        except RuntimeError as exc:
            if not return_info:
                raise
            zero = suu.sum() * 0.0
            return zero, {"valid": False, "reason": "CHOLESKY_FAILED", "error": str(exc)[:200]}
        # X=A^-1 C, hence tr(X)=tr(A^-1 C)=tr(C A^-1).  Do NOT use
        # sum(C*X): that is tr(C A^-1 C), a different objective.
        solved = torch.cholesky_solve(c, chol)
        trace_term = torch.diagonal(solved).sum()
        reg = 0.5 * lam * (torch.trace(qu) + torch.trace(qv))
        loss = -0.5 * trace_term + reg
        info = {
            "valid": True,
            "n": moments.n,
            "d": d,
            "lambda": lam,
            "trace_term": float(trace_term.detach()),
            "regularizer": float(reg.detach()),
            "loss": float(loss.detach()),
            "mean_square_u": float(torch.trace(qu).detach() / d),
            "mean_square_v": float(torch.trace(qv).detach() / d),
            "a_min_eigenvalue_lower_bound": lam,
        }
        return (loss, info) if return_info else loss


def peira_objective(u, v, *, lam: float, return_info: bool = False):
    """Convenience wrapper for a complete paired row matrix (joint mode)."""
    _validate_rows(u, v)
    moments = RawPairedMoments.from_rows(u, v)
    return peira_from_moments(moments, lam=lam, return_info=return_info)


def heldout_ridge_prediction(u_train, v_train, u_test, v_test, *, lam: float,
                             centered: bool = False):
    """One-directional ridge U->V fitted without test rows.

    raw: W=(U^T U/n+lam I)^-1 U^T V/n and prediction=U_test W.
    centered: training means are removed before fitting and the training target
    mean is added back at test time (intercept is not ridge-penalized).  This
    is a diagnostic for pair-specific residual information, not the raw PEIRA
    objective.  Relative MSE divides by a zero predictor in both modes.
    """
    _validate_rows(u_train, v_train)
    _validate_rows(u_test, v_test)
    if u_train.shape[1] != u_test.shape[1] or v_train.shape[1] != v_test.shape[1]:
        raise ValueError("train/test width mismatch")
    if not lam > 0:
        raise ValueError("lam must be > 0")
    with torch.no_grad(), moment_autocast_disabled(u_train.device):
        ut, vt = u_train.double(), v_train.double()
        us, vs = u_test.double(), v_test.double()
        target_mean = vt.mean(dim=0) if centered else torch.zeros_like(vt[0])
        if centered:
            ut = ut - ut.mean(dim=0)
            vt = vt - target_mean
            us = us - u_train.double().mean(dim=0)
        n = ut.shape[0]
        if n < 1 or us.shape[0] < 1:
            return {"valid": False, "reason": "EMPTY"}
        qu = ut.t() @ ut / n
        cross = ut.t() @ vt / n
        d = qu.shape[0]
        a = 0.5 * (qu + qu.t()) + lam * torch.eye(
            d, dtype=qu.dtype, device=qu.device)
        try:
            w = torch.linalg.solve(a, cross)
        except RuntimeError as exc:
            return {"valid": False, "reason": "SOLVE_FAILED",
                    "error": str(exc)[:160]}
        pred = us @ w + target_mean
        mse = float((pred - vs).square().mean())
        zero_mse = float(vs.square().mean())
        return {
            "valid": True, "lam": lam, "centered": bool(centered),
            "train_n": n, "test_n": us.shape[0], "mse": mse,
            "zero_prediction_mse": zero_mse,
            "relative_mse": mse / max(zero_mse, 1e-30),
            "prediction_energy": float(pred.square().mean()),
        }


def permuted_pair_null(u, v, *, lam: float, permutation: torch.Tensor):
    """Objective under an explicit row permutation for descriptive nulls."""
    if permutation.ndim != 1 or permutation.shape[0] != v.shape[0]:
        raise ValueError("permutation must have one index per row")
    return peira_objective(u, v[permutation], lam=lam, return_info=True)
