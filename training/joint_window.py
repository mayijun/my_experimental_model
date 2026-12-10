"""C192: first-derivative correction from prefix to final window spectra.

The production loss evaluates a spectral potential on every prefix mean/C and
averages microbatch losses.  This module supplies a detached row coefficient
for replaying a block with the *final* merged moments.  It does not define a new
spectral potential and does not claim second-order/optimizer equivalence to a
single joint loss.
"""
from __future__ import annotations

import torch

from model.cumulative_memory import spectral_from_moments
from training.losses import maybe_autocast, valid_token_rows


def _moment_dtype(t):
    return torch.float64 if t.dtype == torch.float64 else torch.float32


def gauss_derivative_wrt_C(n, C, d):
    """d/dC [(1/d)||C/n - I||_F^2], with n treated as a constant count."""
    dtype = _moment_dtype(C)
    nf = n.detach().to(dtype).clamp_min(1.0)
    Cf = C.detach().to(dtype)
    cov = 0.5 * (Cf + Cf.t())
    return (2.0 / (d * nf)) * (cov / nf - torch.eye(
        d, device=C.device, dtype=dtype))


def row_direction_coefficients(rows, mu, n, C, kind="gauss", eps=1e-6):
    """Return G[i,j] = dL/dX[i,j] for centered Gram C.

    ``rows`` may carry gradients, but the returned coefficient is detached:
    callers must use it as a fixed linear weight in ``(rows * G).sum()``.
    ``n < 2`` and d < 2 follow the production zero-loss bypass.
    """
    if kind != "gauss":
        raise ValueError("C192 correction currently supports only gauss")
    d = rows.size(-1)
    if d < 2 or float(n.detach()) < 2.0:
        return torch.zeros_like(rows)
    A = gauss_derivative_wrt_C(n, C, d)
    # C = sum (x-mu)(x-mu)^T and A is symmetric: dL/dx_i = 2 (x_i-mu) A.
    dtype = _moment_dtype(C)
    xc = rows.detach().to(dtype) - mu.detach().to(dtype).unsqueeze(0)
    G = 2.0 * (xc @ A)
    # Keep the coefficient in moment precision.  In particular, subtracting
    # final-prefix corrections after rounding to bf16 can erase a small delta.
    # Differentiating ``rows * G`` still lets autograd cast the row gradient
    # back to the encoder activation dtype, as the original aggregate path does.
    return G


def correction_coefficients(rows, prefix, final, modality_scale,
                           kind="gauss", eps=1e-6):
    """Final-window row gradient minus the already-backpropagated prefix one.

    ``prefix``/``final`` are (n, mu, C) exactly as returned by the memory bank.
    ``modality_scale`` must include the raw spectral weight, PAC/Adapt factor,
    world size and the outer 1/grad_accum scaling exactly once.
    """
    np_, mup_, Cp_ = prefix
    nf, muf, Cf = final
    gf = row_direction_coefficients(rows, muf, nf, Cf, kind, eps)
    gp = row_direction_coefficients(rows, mup_, np_, Cp_, kind, eps)
    return (gf - gp) * float(modality_scale)


def final_gauss_value(n, C, kind="gauss", eps=1e-6):
    """Detached diagnostic using the same production spectral function."""
    with torch.no_grad():
        return spectral_from_moments(n, C, kind=kind, eps=eps)


class JointWindowCorrection:
    """Per-optimizer-step recorder and replay driver (single-process C192).

    The caller must pass ``1/grad_accum`` in ``accum_scale``.  Replay performs
    clean online encodes only and never calls ``memory_bank.observe``.
    """

    def __init__(self, model, pad_id, grad_accum, world_size=1):
        if world_size != 1:
            raise ValueError("C192 joint-window correction does not support DDP yet")
        cfg = model.cfg
        if str(getattr(cfg, "spectral_reg", "none")) != "gauss":
            raise ValueError("C192 requires spectral_reg=gauss")
        if str(getattr(cfg, "spectral_smallbatch_mode", "full")) == "rank_adaptive":
            raise ValueError("C192 requires full, not rank_adaptive, gauss")
        if not bool(getattr(model.memory_bank, "enabled", False)):
            raise ValueError("C192 requires enabled memory")
        self.model = model
        self.pad_id = int(pad_id)
        self.accum_scale = 1.0 / float(grad_accum)
        self.records = []
        self.last_stats = {}
        self.stats_sink = None

    def record_prefix(self, **kwargs):
        self.records.append(kwargs)

    def reset(self):
        self.records = []
        self.last_stats = {}

    def final_moments(self, modality):
        bank = self.model.memory_bank
        ent = bank._entries[bank._key(modality, "token")]
        hn, hmu, hC, *_ = bank._merged_history(ent)
        return hn.detach(), hmu.detach(), hC.detach()

    def backward(self):
        if not self.records:
            raise RuntimeError("C192 no microbatch records")
        if len(self.records) > 64:
            raise RuntimeError("C192 record count unexpectedly large")
        final = {m: self.final_moments(m) for m in ("image", "text")}
        totals = {"image": 0.0, "text": 0.0}
        nonzero = {"image": 0, "text": 0}
        last_index = len(self.records) - 1
        for rec_index, rec in enumerate(self.records):
            for modality in ("image", "text"):
                scale = (float(rec["raw_weight"]) * float(rec["modality_scales"][modality])
                         * self.accum_scale)
                if not rec["active"] or scale == 0.0:
                    continue
                if rec_index == last_index:
                    # Usually the last prefix is already the final merged moment,
                    # making its correction exactly zero.  With nonempty calib,
                    # different Chan association can leave fp32 roundoff, so skip
                    # only after proving bitwise equality of n/mu/C.
                    pn, pmu, pC = rec["prefixes"][modality]
                    fn, fmu, fC = final[modality]
                    if (torch.equal(pn, fn) and torch.equal(pmu, fmu)
                            and torch.equal(pC, fC)):
                        continue
                with maybe_autocast(next(self.model.parameters()).device):
                    if modality == "image":
                        tokens, _ = self.model.image_online(rec["img"])
                    else:
                        tokens, _ = self.model.text_online(rec["txt"], pad_id=self.pad_id)
                valid = rec["valid_i"] if modality == "image" else rec["valid_t"]
                rows_full = tokens.reshape(-1, tokens.size(-1))
                mask = valid.to(device=tokens.device, dtype=torch.bool).reshape(-1)
                rows = rows_full[mask]
                if rows.numel() == 0:
                    continue
                if not torch.isfinite(rows).all():
                    raise RuntimeError(f"C192 non-finite replay rows: {modality}")
                coeff = correction_coefficients(
                    rows, rec["prefixes"][modality], final[modality], scale)
                if not torch.isfinite(coeff).all():
                    raise RuntimeError(f"C192 non-finite coefficient: {modality}")
                if float(coeff.abs().sum()) > 0.0:
                    # G is detached.  Only the explicit rows factor is differentiated;
                    # this gives 2(x-mu)A, not 4(x-mu)A from differentiating x-mu twice.
                    surrogate = (rows * coeff).sum()
                    surrogate.backward()
                    totals[modality] += float(coeff.detach().float().norm())
                    nonzero[modality] += 1
        if len(self.records) != int(round(1.0 / self.accum_scale)):
            raise RuntimeError(
                f"C192 expected {1.0 / self.accum_scale} records, got {len(self.records)}")
        self.last_stats = {
            "records": float(len(self.records)),
            "image_nonzero_replays": float(nonzero["image"]),
            "text_nonzero_replays": float(nonzero["text"]),
            "image_coefficient_l2_sum": totals["image"],
            "text_coefficient_l2_sum": totals["text"],
        }
        if self.stats_sink is not None:
            self.stats_sink.update({f"joint_window_{k}": v
                                    for k, v in self.last_stats.items()})
        return self.last_stats
