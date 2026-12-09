#!/usr/bin/env python3
"""C106: same-gradient counterfactual AdamW8bit vs fp32 AdamW update audit.

Usage:
  python dev/probe_optimizer_update.py CKPT MANIFEST --output out.json

The checkpoint supplies the parameters, optimizer moments, parameter-group
learning rates and (strictly) M-bar history.  One gradient-accumulation window
is replayed in the real fp32-parameter + bf16-autocast training path.  The same
clipped gradients are then handed to:

1. the restored bitsandbytes AdamW8bit optimizer; and
2. a torch AdamW initialized from dequantized first/second moments.

No checkpoint, TensorBoard event, EMA target or M-bar EMA is committed.  This
measures one post-checkpoint update, not the optimizer's historical trajectory
or a 100-step training comparison.  ``save_dtype=bf16`` means both parameter and
moment states have already undergone a checkpoint round trip.
"""
import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob, step_of  # noqa: E402
from training.losses import maybe_autocast  # noqa: E402
from training.train import (  # noqa: E402
    _grad_norm_without_redundant_scaling,
    apply_pac_schedule,
    build_param_groups,
    make_optimizer,
)


CATEGORIES = (
    "shared_core", "img_from_txt_reader", "txt_from_img_reader",
    "image_decoder", "text_decoder", "image_head", "text_head",
    "image_input_frontend", "text_input_frontend", "other_trainable",
)

COMPONENT_KEYS = (
    "cross", "cross_pred", "recon", "jepa", "token_spectral", "escape_loss",
    "align_higher", "gram_anchor", "token_center_anchor",
    "token_frontend_center_anchor", "native_pool", "native_pool_residual",
)


def cast_floating_tree(value, dtype=torch.float32):
    """Match training resume: all saved floating optimizer state is fp32."""
    if torch.is_tensor(value):
        return value.to(dtype=dtype) if value.is_floating_point() else value
    if isinstance(value, dict):
        return {k: cast_floating_tree(v, dtype) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        converted = [cast_floating_tree(v, dtype) for v in value]
        return type(value)(converted) if isinstance(value, tuple) else converted
    return value


def reader_parameter_names(named_parameters):
    """Return trainable reader params in stable module order (no ID/name inversion)."""
    named_parameters = list(named_parameters)
    return {
        category: [p for name, p in named_parameters
                   if name.startswith(prefix) and p.requires_grad]
        for category, prefix in (
            ("img_from_txt_reader", "img_from_txt."),
            ("txt_from_img_reader", "txt_from_img."),
        )
    }


def subtract_reader_components(reader_params, component_vectors, keys, device):
    """Subtract summed 1/g component gradients using full parameter offsets.

    Vectors must include zeros for parameters unused by a component. This is a
    reader-only counterfactual, not a whole-model weighted-loss ablation.
    """
    for category, params in reader_params.items():
        for key in keys:
            vectors = component_vectors.get((category, key), [])
            active = [v for v in vectors if v is not None]
            if not active:
                continue
            total = torch.stack(active).sum(0).to(device=device)
            expected = sum(p.numel() for p in params)
            if total.numel() != expected:
                raise ValueError(
                    f"{category}/{key} has {total.numel()} values for {expected} parameters")
            offset = 0
            for p in params:
                n = p.numel()
                if p.grad is not None:
                    p.grad.sub_(total[offset:offset + n].reshape(p.shape))
                offset += n


def classify_parameter(name, shared_ids, param_id):
    if param_id in shared_ids or name.startswith("shared_online."):
        return "shared_core"
    if name.startswith("img_from_txt."):
        return "img_from_txt_reader"
    if name.startswith("txt_from_img."):
        return "txt_from_img_reader"
    if name.startswith("image_decoder."):
        return "image_decoder"
    if name.startswith("text_decoder."):
        return "text_decoder"
    if name.startswith("image_online.head."):
        return "image_head"
    if name.startswith("text_online.head."):
        return "text_head"
    if name.startswith((
            "image_online.patch_embed.", "image_online.frontend.",
            "image_online.embedding.", "image_online.embed_proj.",
            "image_online.pos_embed")):
        return "image_input_frontend"
    if name.startswith((
            "text_online.patch_embed.", "text_online.frontend.",
            "text_online.embedding.", "text_online.embed_proj.",
            "text_online.pos_embed")):
        return "text_input_frontend"
    return "other_trainable"


class MomentAccumulator:
    """Sufficient statistics for global cosine/norm metrics over parameter shards."""

    def __init__(self):
        self.n = 0
        self.gsq = 0.0
        self.sq8 = 0.0
        self.sqf = 0.0
        self.sqdiff = 0.0
        self.dot8f = 0.0
        self.dot8neg = 0.0
        self.dotfneg = 0.0
        self.sqdecay = 0.0
        self.sqadaptive = 0.0
        self.dotadaptneg = 0.0
        self.sqm = 0.0
        self.dotmg = 0.0
        self.sqprecond = 0.0
        self.dotprecondg = 0.0
        self.sqmt = 0.0
        self.dotmtg = 0.0
        self.sqmtprecond = 0.0
        self.dotmtprecondg = 0.0
        self.moment_parameters = 0
        self.finite = True

    def add_moments(self, grad, m, v, eps=1e-8, beta1=0.9):
        g = grad.detach().float().reshape(-1)
        mf = m.detach().float().reshape(-1)
        vf = v.detach().float().reshape(-1)
        u = mf / (vf.sqrt() + eps)
        # Adam's update at this step uses m_t=beta1*m_{t-1}+(1-beta1)*g_t,
        # not the restored pre-update m alone.  Keep both geometries separate.
        mt = beta1 * mf + (1.0 - beta1) * g
        ut = mt / (vf.sqrt() + eps)
        if not (torch.isfinite(mf).all() and torch.isfinite(vf).all()
                and torch.isfinite(u).all() and torch.isfinite(mt).all()
                and torch.isfinite(ut).all()):
            self.finite = False
            return
        self.moment_parameters += g.numel()
        self.sqm += float(torch.dot(mf, mf))
        self.dotmg += float(torch.dot(mf, g))
        self.sqprecond += float(torch.dot(u, u))
        self.dotprecondg += float(torch.dot(u, g))
        self.sqmt += float(torch.dot(mt, mt))
        self.dotmtg += float(torch.dot(mt, g))
        self.sqmtprecond += float(torch.dot(ut, ut))
        self.dotmtprecondg += float(torch.dot(ut, g))

    def add(self, grad, delta8, deltaf, decay=None):
        g = grad.detach().float().reshape(-1)
        d8 = delta8.detach().float().reshape(-1)
        df = deltaf.detach().float().reshape(-1)
        if not (torch.isfinite(g).all() and torch.isfinite(d8).all()
                and torch.isfinite(df).all()):
            self.finite = False
            return
        self.n += g.numel()
        self.gsq += float(torch.dot(g, g))
        self.sq8 += float(torch.dot(d8, d8))
        self.sqf += float(torch.dot(df, df))
        diff = d8 - df
        self.sqdiff += float(torch.dot(diff, diff))
        self.dot8f += float(torch.dot(d8, df))
        self.dot8neg -= float(torch.dot(d8, g))
        self.dotfneg -= float(torch.dot(df, g))
        if decay is not None:
            wd = decay.detach().float().reshape(-1)
            adaptive = d8 - wd
            self.sqdecay += float(torch.dot(wd, wd))
            self.sqadaptive += float(torch.dot(adaptive, adaptive))
            self.dotadaptneg -= float(torch.dot(adaptive, g))

    def result(self):
        def sqrt(x):
            return math.sqrt(max(0.0, x))

        gn, n8, nf = sqrt(self.gsq), sqrt(self.sq8), sqrt(self.sqf)
        return {
            "numel": self.n,
            "finite": self.finite,
            "grad_norm": gn,
            "adamw8bit_update_norm": n8,
            "adamw_fp32_update_norm": nf,
            "update_norm_ratio_8bit_over_fp32": n8 / nf if nf > 1e-12 else None,
            "update_cos_8bit_vs_fp32": (
                self.dot8f / (n8 * nf) if n8 > 1e-12 and nf > 1e-12 else None),
            "relative_l2_update_difference": (
                sqrt(self.sqdiff) / nf if nf > 1e-12 else None),
            "update_difference_norm": sqrt(self.sqdiff),
            "cos_8bit_update_to_negative_grad": (
                self.dot8neg / (n8 * gn) if n8 > 1e-12 and gn > 1e-12 else None),
            "cos_fp32_update_to_negative_grad": (
                self.dotfneg / (nf * gn) if nf > 1e-12 and gn > 1e-12 else None),
            "update_norm_over_grad_norm_8bit": n8 / gn if gn > 1e-12 else None,
            "update_norm_over_grad_norm_fp32": nf / gn if gn > 1e-12 else None,
            "decoupled_weight_decay_norm": sqrt(self.sqdecay),
            "adaptive_plus_moment_update_norm": sqrt(self.sqadaptive),
            "weight_decay_norm_over_total_update_norm": (
                sqrt(self.sqdecay) / n8 if n8 > 1e-12 else None),
            "cos_adaptive_update_to_negative_grad": (
                self.dotadaptneg / (sqrt(self.sqadaptive) * gn)
                if self.sqadaptive > 1e-24 and gn > 1e-12 else None),
            "weight_decay_formula": (
                "delta_wd=-lr*weight_decay*w_before; adaptive=delta_8bit-delta_wd; "
                "AdamW uses lr at the evaluated schedule step"),
            "restored_moment_numel": self.moment_parameters,
            "cos_m_to_current_grad": (
                self.dotmg / (sqrt(self.sqm) * gn)
                if self.sqm > 1e-24 and gn > 1e-12 else None),
            "cos_m_over_sqrt_v_to_current_grad": (
                self.dotprecondg / (sqrt(self.sqprecond) * gn)
                if self.sqprecond > 1e-24 and gn > 1e-12 else None),
            "cos_m_t_to_current_grad": (
                self.dotmtg / (sqrt(self.sqmt) * gn)
                if self.sqmt > 1e-24 and gn > 1e-12 else None),
            "cos_m_t_over_sqrt_v_to_current_grad": (
                self.dotmtprecondg / (sqrt(self.sqmtprecond) * gn)
                if self.sqmtprecond > 1e-24 and gn > 1e-12 else None),
            "m_t_formula": "m_t=beta1*m_{t-1}+(1-beta1)*g_t, using the clipped replay g",
            "moment_direction_boundary": (
                "m,v are restored before this update; m_{t-1} and m_t are reported "
                "separately. m/sqrt(v) omits bias correction and the epsilon placement "
                "is diagnostic only, not the exact Adam step"),
        }


class AdamDirectionAccumulator:
    """Linear decomposition of one replay window under a fixed Adam denominator.

    All vectors are concatenated over the same parameters.  ``total_g`` must be
    the clipped gradient actually presented to the optimizer; component vectors
    must already include the same global clipping factor.  The residual captures
    weighted losses not listed in COMPONENT_KEYS and any unavailable component.
    """

    def __init__(self, *, beta1=0.9, beta2=0.999, eps=1e-8,
                 bias_correction1=1.0, bias_correction2=1.0):
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.bc1 = float(bias_correction1)
        self.bc2 = float(bias_correction2)
        self.m_old = []
        self.v_old = []
        self.g = []
        self.pieces = {}
        self.bc1_parts = []
        self.bc2_parts = []
        self._direction = None
        self._g = None

    def add(self, *, m_old, v_old, total_g, components,
            bias_correction1=None, bias_correction2=None):
        m_old = m_old.detach().float().cpu().reshape(-1)
        v_old = v_old.detach().float().cpu().reshape(-1)
        total_g = total_g.detach().float().cpu().reshape(-1)
        if not (m_old.numel() == v_old.numel() == total_g.numel()):
            raise ValueError("Adam direction vectors must have matching numel")
        bc1 = (torch.full_like(total_g, self.bc1) if bias_correction1 is None
               else torch.as_tensor(bias_correction1, dtype=torch.float32).reshape(-1))
        bc2 = (torch.full_like(total_g, self.bc2) if bias_correction2 is None
               else torch.as_tensor(bias_correction2, dtype=torch.float32).reshape(-1))
        if bc1.numel() == 1:
            bc1 = bc1.expand_as(total_g)
        if bc2.numel() == 1:
            bc2 = bc2.expand_as(total_g)
        if bc1.numel() != total_g.numel() or bc2.numel() != total_g.numel():
            raise ValueError("bias correction must be scalar or match parameter numel")
        self.bc1_parts.append(bc1)
        self.bc2_parts.append(bc2)
        self.m_old.append(m_old)
        self.v_old.append(v_old)
        self.g.append(total_g)
        for key, value in components.items():
            if value is None:
                value = torch.zeros_like(total_g)
            value = value.detach().float().cpu().reshape(-1)
            if value.numel() != total_g.numel():
                raise ValueError(f"component {key} has wrong numel")
            self.pieces.setdefault(key, []).append(value)

    def result(self, actual_update=None):
        if not self.g:
            return {"valid": False, "reason": "no_parameters"}
        m_old = torch.cat(self.m_old)
        v_old = torch.cat(self.v_old)
        g = torch.cat(self.g)
        bc1 = torch.cat(self.bc1_parts)
        bc2 = torch.cat(self.bc2_parts)
        components = {key: torch.cat(values) for key, values in self.pieces.items()}
        listed = torch.stack(list(components.values())).sum(0) if components else torch.zeros_like(g)
        components["unlisted_residual"] = g - listed
        v_t = self.beta2 * v_old + (1.0 - self.beta2) * g.square()
        # torch AdamW uses m_hat=m_t/bc1 and v_hat=v_t/bc2.  Per-parameter
        # state steps can differ, so retain one positive scale per coordinate.
        denom = (v_t.sqrt() / bc2.sqrt() + self.eps)
        scale = 1.0 / (bc1 * denom)
        old_contribution = self.beta1 * m_old * scale
        current_factor = (1.0 - self.beta1) * scale
        terms = {"old_momentum": old_contribution}
        for key, value in components.items():
            terms[key] = current_factor * value

        def stats(x):
            x = x.double()
            gd = g.double()
            norm = float(x.norm())
            dot_g = float(torch.dot(x, gd))
            return {"norm": norm, "dot_with_g": dot_g,
                    "cos_to_g": dot_g / (norm * float(g.norm()))
                    if norm > 1e-20 and float(g.norm()) > 1e-20 else None}

        direction = torch.stack(list(terms.values())).sum(0)
        expected = (self.beta1 * m_old + (1.0 - self.beta1) * g) * scale
        reconstruction = float((direction - expected).norm())
        total = stats(direction)
        total.update({
            "valid": bool(torch.isfinite(direction).all() and torch.isfinite(v_t).all()),
            "numel": int(g.numel()),
            "grad_norm": float(g.norm()),
            "reconstruction_abs_l2": reconstruction,
            "reconstruction_relative_l2": reconstruction / max(float(expected.norm()), 1e-30),
            "projection_shares_sum": None,
            "terms": {},
            "boundary": (
                "Fixed v_t and bias-corrected coordinate scaling; additive linear "
                "diagnostic, not independent optimizer steps, causal attribution, "
                "exact 8-bit kernel arithmetic or a weight-tuning recommendation"),
        })
        shares = []
        absolute_dot_sum = 0.0
        total_dot = float(torch.dot(direction, g))
        for key, value in terms.items():
            item = stats(value)
            item["dot_with_total_direction"] = float(torch.dot(value, direction))
            item["projection_share_of_total_dot_g"] = (
                item["dot_with_g"] / total_dot if abs(total_dot) > 1e-20 else None)
            item["absolute_projection_fraction"] = None
            total["terms"][key] = item
            absolute_dot_sum += abs(item["dot_with_g"])
            if item["projection_share_of_total_dot_g"] is not None:
                shares.append(item["projection_share_of_total_dot_g"])
        if absolute_dot_sum > 1e-20:
            for item in total["terms"].values():
                item["absolute_projection_fraction"] = (
                    abs(item["dot_with_g"]) / absolute_dot_sum)
        if len(shares) == len(terms) and abs(total_dot) > 1e-20:
            total["projection_shares_sum"] = sum(shares)
        no_old_direction = (1.0 - self.beta1) * g * scale
        no_old_stats = stats(no_old_direction)
        total["zero_old_momentum_contribution"] = {
            **no_old_stats,
            "norm_ratio_to_baseline_predicted_direction": (
                no_old_stats["norm"] / float(direction.double().norm())
                if float(direction.double().norm()) > 1e-20 else None),
            "delta_cos_to_g_vs_baseline": (
                no_old_stats["cos_to_g"] - total["cos_to_g"]
                if no_old_stats["cos_to_g"] is not None
                and total["cos_to_g"] is not None else None),
            "precision_boundary": (
                "Sets only beta1*m_old to zero while retaining v_t, state-step "
                "bias corrections and current g. This is NOT an Adam reset: a "
                "real reset also changes step, v and bias correction. No optimizer "
                "state or training trajectory is modified by this analytic field."),
        }
        if actual_update is not None:
            delta = actual_update.detach().double().cpu().reshape(-1)
            gd = g.double()
            pred = direction.double()
            if delta.numel() == pred.numel():
                dn, gn, pn = delta.norm(), gd.norm(), pred.norm()
                total["actual_update"] = {
                    "norm": float(dn),
                    "cos_to_negative_grad": (
                        float(torch.dot(-delta, gd) / (dn * gn))
                        if dn > 1e-20 and gn > 1e-20 else None),
                    "cos_predicted_ascent_to_actual_delta": (
                        float(torch.dot(pred, delta) / (pn * dn))
                        if pn > 1e-20 and dn > 1e-20 else None),
                    "cos_predicted_descent_to_actual_delta": (
                        float(torch.dot(-pred, delta) / (pn * dn))
                        if pn > 1e-20 and dn > 1e-20 else None),
                    "weight_decay_included": True,
                }
        return total


def dequantize_state_moments(state):
    """Return fp32 Adam m/v from either 8-bit blockwise or fp32 bnb state.

    bitsandbytes uses 256-element optimizer blocks (see Optimizer2State.init_state),
    which is distinct from the 4096-element default in dequantize_blockwise.
    """
    moments = {}
    for index, (state_key, absmax_key) in enumerate((
            ("state1", "absmax1"), ("state2", "absmax2")), start=1):
        value = state[state_key]
        if value.dtype == torch.uint8:
            from bitsandbytes.functional import dequantize_blockwise
            if absmax_key not in state:
                raise ValueError(f"missing {absmax_key} for quantized {state_key}")
            value = dequantize_blockwise(
                value, absmax=state[absmax_key], code=state[f"qmap{index}"],
                blocksize=256)
        elif value.is_floating_point():
            value = value.float().clone()
        else:
            raise TypeError(f"unsupported optimizer moment dtype {value.dtype}")
        moments["exp_avg" if index == 1 else "exp_avg_sq"] = value
    return moments


def make_fp32_adamw_from_bnb(raw, optimizer8):
    """Construct torch AdamW with copied LR/schedule and dequantized moments."""
    groups = []
    for group in optimizer8.param_groups:
        groups.append({
            "name": group.get("name"),
            "params": group["params"],
            "lr": group["lr"],
            "betas": group["betas"],
            "eps": group["eps"],
            "weight_decay": group["weight_decay"],
        })
    optimizer = torch.optim.AdamW(groups)
    loaded = 0
    for group8, group32 in zip(optimizer8.param_groups, optimizer.param_groups):
        assert len(group8["params"]) == len(group32["params"])
        for p8, p32 in zip(group8["params"], group32["params"]):
            # State must be copied before backward, when p.grad is still None.
            # Gradient presence decides whether this param participates in the
            # later step, not whether its restored Adam history exists.
            state8 = optimizer8.state.get(p8)
            if not state8:
                continue
            state32 = optimizer.state[p32]
            state32.clear()
            step = state8.get("step")
            if torch.is_tensor(step):
                step_value = float(step.detach().reshape(()).float().cpu())
            else:
                step_value = float(step)
            # torch 2.8 AdamW's multi-tensor path requires singleton step tensors.
            state32["step"] = torch.tensor(
                [step_value], dtype=torch.float32, device=p32.device)
            state32.update(dequantize_state_moments(state8))
            loaded += 1
    return optimizer, loaded


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--split", choices=("eval", "train"), default="eval")
    ap.add_argument("--microbatches", type=int, default=4,
                    help="number of B=1 microbatches; loss is averaged by this count")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--shuffle-buffer", type=int, default=0,
                    help="stream shuffle buffer; nonzero changes sample order and RNG use")
    ap.add_argument("--augment", action="store_true",
                    help="enable the same stream augmentation option as training; "
                         "default keeps evaluation-style deterministic images")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--mask-seed", type=int, default=42)
    ap.add_argument("--step", type=int, required=True,
                    help="next optimizer update index (checkpoint step + 1 for continuation)")
    ap.add_argument("--total-steps", type=int, required=True)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--output", required=True)
    ap.add_argument("--per-tensor", action="store_true")
    ap.add_argument("--component-gradients", action="store_true",
                    help="also retain each microbatch graph and attribute weighted "
                         "loss components for the two readers; diagnostic only")
    ap.add_argument("--counterfactual-remove", default="",
                    help="comma-separated weighted components to subtract from the "
                         "accumulated gradient before clipping and both optimizer steps; "
                         "requires --component-gradients and affects all parameters only "
                         "when components were collected for them (currently readers)")
    a = ap.parse_args(argv)
    removed_components = tuple(x.strip() for x in a.counterfactual_remove.split(",")
                               if x.strip())
    if removed_components and not a.component_gradients:
        raise SystemExit("--counterfactual-remove requires --component-gradients")
    unknown = sorted(set(removed_components) - set(COMPONENT_KEYS))
    if unknown:
        raise SystemExit(f"unknown counterfactual components: {unknown}")
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA 与 bitsandbytes；本工具比较 GPU 8-bit optimizer")
    if a.microbatches < 1:
        raise SystemExit("--microbatches 必须 >=1")

    device = torch.device("cuda")
    blob = load_blob(a.ckpt)
    cfg, tok, raw = build_model(blob, device, eval_mode=False)
    if not blob.get("memory_bank"):
        raise SystemExit("该反事实窗口需要 checkpoint 中完整的 memory_bank；拒绝以空 M̄ 替代")
    raw.memory_bank.load_state_dict(blob["memory_bank"])
    raw.memory_bank.to(device)
    raw.train()

    saved_groups = blob.get("optimizer", {}).get("param_groups")
    if not saved_groups:
        raise SystemExit("checkpoint 缺少 optimizer.param_groups")
    lr = float(saved_groups[0].get("base_lr", saved_groups[0]["lr"]))
    expected_groups = build_param_groups(raw, lr) if cfg.pac_enabled else [
        {"params": list(raw.parameters())}]
    if len(saved_groups) != len(expected_groups):
        raise SystemExit("optimizer param-group count does not match current model")
    for index, (saved, current) in enumerate(zip(saved_groups, expected_groups)):
        if current.get("name") is not None and saved.get("name") != current.get("name"):
            raise SystemExit(f"optimizer group {index} name mismatch")
        if len(saved["params"]) != len(current["params"]):
            raise SystemExit(f"optimizer group {index} parameter count mismatch")

    optimizer8 = make_optimizer(raw, lr, "adamw8bit")
    optimizer8.load_state_dict(cast_floating_tree(blob["optimizer"]))
    restored_optimizer_steps = sorted({
        float(state["step"].reshape(()).cpu()) if torch.is_tensor(state["step"])
        else float(state["step"])
        for group in optimizer8.param_groups for p in group["params"]
        if (state := optimizer8.state.get(p)) and "step" in state})
    # train.py applies schedule(step) *after* optimizer.step().  Thus the update
    # executed at `a.step` uses the LR installed by `a.step - 1`; a checkpoint
    # saved immediately after step100 contains the post-step100 schedule.
    lr_schedule_step = max(0, a.step - 1)
    apply_pac_schedule(optimizer8, lr_schedule_step, a.total_steps, cfg)
    optimizer32, states_loaded = make_fp32_adamw_from_bnb(raw, optimizer8)

    shared_ids = {id(p) for p in raw.shared_online.parameters()} \
        if getattr(raw, "shared_online", None) is not None else set()
    names = {}
    for name, p in raw.named_parameters():
        names.setdefault(id(p), name)
    trainable = [p for p in raw.parameters() if p.requires_grad]
    optimizer8.zero_grad(set_to_none=True)

    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    stream = mixture_iterator(
        manifest[a.split], tok, tok.pad_id, cfg.text_len, cfg.image_size,
        seed=a.seed, shuffle_buffer=a.shuffle_buffer, include_source=True,
        augment=a.augment)
    for _ in range(a.skip):
        next(stream)

    raw._reset_ac_buffer()
    micro_records = []
    component_vectors = {}
    reader_params = reader_parameter_names(raw.named_parameters())
    if a.component_gradients:
        for category, params in reader_params.items():
            for key in COMPONENT_KEYS:
                component_vectors[(category, key)] = []
    micro_base = blob.get("global_micro_step")
    micro_index_known = micro_base is not None
    if micro_base is None:
        if cfg.cross_pred_query_mode == "alternate":
            raise SystemExit(
                "old checkpoint lacks global_micro_step; alternate query schedule "
                "cannot be safely reconstructed; pass a compatible newer checkpoint")
        # legacy/ctx do not read the micro index. Zero is only a forward sentinel;
        # JSON records that the checkpoint did not contain the real base index.
        micro_base = 0
    for micro_index in range(a.microbatches):
        img, ids, source = next(stream)
        img = img.unsqueeze(0).to(device, dtype=torch.bfloat16)
        ids = torch.as_tensor(ids).unsqueeze(0).to(device)
        torch.manual_seed(a.mask_seed + micro_index)
        torch.cuda.manual_seed_all(a.mask_seed + micro_index)
        with maybe_autocast(device):
            if a.component_gradients:
                loss, _parts, _stats, _contrib, weighted = raw(
                    img, ids, pad_id=tok.pad_id, mask_id=tok.mask_id,
                    step=a.step, total_steps=a.total_steps, diagnostics=False,
                    return_contrib=True, return_weighted=True,
                    global_micro_step=int(micro_base) + micro_index)
            else:
                loss, _parts, _stats = raw(
                    img, ids, pad_id=tok.pad_id, mask_id=tok.mask_id,
                    step=a.step, total_steps=a.total_steps, diagnostics=False,
                    global_micro_step=int(micro_base) + micro_index)
        if a.component_gradients:
            for category, params in reader_params.items():
                for key in COMPONENT_KEYS:
                    value = weighted.get(key)
                    if value is None or not value.requires_grad:
                        component_vectors[(category, key)].append(None)
                        continue
                    gs = torch.autograd.grad(
                        value / a.microbatches, params, retain_graph=True,
                        allow_unused=True)
                    pieces = [
                        (g.detach().float().reshape(-1) if g is not None
                         else torch.zeros(p.numel(), dtype=torch.float32))
                        for p, g in zip(params, gs)
                    ]
                    component_vectors[(category, key)].append(
                        torch.cat(pieces).cpu())
        (loss / a.microbatches).backward()
        micro_records.append({"micro": micro_index, "loss": float(loss.detach()),
                              "source": str(source) if source is not None else None})

    if removed_components:
        # Reader-only intervention: component gradients were collected only for
        # these parameters. Do not pretend this is a whole-model loss ablation.
        subtract_reader_components(
            reader_params, component_vectors, removed_components, device)

    preclip_norm = float(torch.nn.utils.get_total_norm(
        [p.grad for p in trainable if p.grad is not None], norm_type=2.0).detach())
    clip_returned_norm = float(_grad_norm_without_redundant_scaling(
        trainable, a.max_grad_norm).detach())
    postclip_norm = float(torch.nn.utils.get_total_norm(
        [p.grad for p in trainable if p.grad is not None], norm_type=2.0).detach())
    clip_coef = (min(1.0, a.max_grad_norm / (preclip_norm + 1e-6))
                 if a.max_grad_norm > 0 else 1.0)
    grads = {p: p.grad.detach().clone() for p in trainable if p.grad is not None}
    all_saved_states = sum(
        1 for group in optimizer8.param_groups for p in group["params"]
        if optimizer8.state.get(p))
    if states_loaded != all_saved_states:
        raise RuntimeError(
            f"restored Adam state mismatch: fp32 loaded {states_loaded}, "
            f"8-bit has {all_saved_states}; refusing comparison")
    missing_active = [names.get(id(p), "?") for p in grads
                      if not optimizer8.state.get(p)]
    if missing_active:
        raise RuntimeError(
            f"{len(missing_active)} parameters have gradients but no restored Adam state; "
            f"first names={missing_active[:5]}")
    before = {p: p.detach().clone() for p in grads}
    original_reader_vectors = {}
    if a.component_gradients:
        for category, params in reader_params.items():
            original_reader_vectors[category] = torch.cat([
                grads[p].detach().float().reshape(-1).cpu() for p in params])
    moment_vectors = {}
    direction_accumulators = {}
    reader_offsets = {}
    group_by_param = {p: group for group in optimizer8.param_groups
                      for p in group["params"]}
    if a.component_gradients:
        for category, params in reader_params.items():
            pieces = []
            offset = 0
            for p in params:
                state = optimizer32.state.get(p)
                if state is None:
                    raise RuntimeError(f"missing restored moment for {category} component analysis")
                pieces.append(state["exp_avg"].detach().float().reshape(-1).cpu())
                reader_offsets[(category, p)] = (offset, p.numel())
                offset += p.numel()
            moment_vectors[category] = torch.cat(pieces)
            group = group_by_param[params[0]]
            direction_accumulators[category] = AdamDirectionAccumulator(
                beta1=float(group["betas"][0]), beta2=float(group["betas"][1]),
                eps=float(group["eps"]))
    categories = {}
    tensor_accumulators = {}
    param_records = []

    def category_for(p):
        return classify_parameter(names.get(id(p), "?"), shared_ids, id(p))

    group_eps_by_param = {}
    group_beta1_by_param = {}
    group_beta2_by_param = {}
    for group in optimizer8.param_groups:
        for p in group["params"]:
            group_eps_by_param[p] = float(group["eps"])
            group_beta1_by_param[p] = float(group["betas"][0])
            group_beta2_by_param[p] = float(group["betas"][1])

    # Moment geometry must be measured before either optimizer updates m/v in place.
    # Component decomposition also includes reader params with a zero current
    # grad so its vector layout matches the full reader and residual accounting.
    moment_params = list(grads)
    if a.component_gradients:
        for params in reader_params.values():
            moment_params.extend(p for p in params if p not in grads)
    for p in moment_params:
        grad = grads.get(p)
        category = category_for(p)
        state32 = optimizer32.state.get(p)
        if grad is not None:
            acc = categories.setdefault(category, MomentAccumulator())
            if state32 is not None:
                acc.add_moments(grad, state32["exp_avg"], state32["exp_avg_sq"],
                                group_eps_by_param[p],
                                beta1=group_beta1_by_param[p])
        if (a.component_gradients and category in direction_accumulators
                and state32 is not None and grad is not None):
            components = {}
            current_grad = grad
            for key in COMPONENT_KEYS:
                vectors = component_vectors.get((category, key), [])
                active = [v for v in vectors if v is not None]
                if not active:
                    components[key] = None
                    continue
                # Component vectors were accumulated on CPU with the 1/g divisor.
                # Their sum is clipped once here, matching total p.grad.
                start, n = reader_offsets[(category, p)]
                pieces = [vector[start:start + n] for vector in active]
                components[key] = torch.stack(pieces).sum(0) * clip_coef
            state_step = state32.get("step", 0)
            step_value = (float(state_step.reshape(()).item()) + 1.0
                          if torch.is_tensor(state_step) else float(state_step) + 1.0)
            # The optimizer increments step before computing bias correction.
            bc1 = 1.0 - group_beta1_by_param[p] ** step_value
            bc2 = 1.0 - group_beta2_by_param[p] ** step_value
            direction_accumulators[category].add(
                m_old=state32["exp_avg"], v_old=state32["exp_avg_sq"],
                total_g=current_grad.reshape(-1).cpu(), components=components,
                bias_correction1=bc1, bias_correction2=bc2)
        if a.per_tensor:
            one = MomentAccumulator()
            if state32 is not None:
                one.add_moments(grad, state32["exp_avg"], state32["exp_avg_sq"],
                                group_eps_by_param[p],
                                beta1=group_beta1_by_param[p])
            tensor_accumulators[p] = one

    # First obtain the fp32-Adam delta, then restore parameters and run native 8-bit.
    for p, grad in grads.items():
        p.grad.copy_(grad)
    optimizer32.step()
    delta_fp = {p: (p.detach() - before[p]).clone() for p in grads}

    for p in grads:
        p.data.copy_(before[p])
        p.grad.copy_(grads[p])
    optimizer8.step()

    group_lr_by_param = {}
    group_wd_by_param = {}
    for group in optimizer8.param_groups:
        for p in group["params"]:
            group_lr_by_param[p] = float(group["lr"])
            group_wd_by_param[p] = float(group["weight_decay"])

    actual_reader_deltas = {}
    for p, grad in grads.items():
        d8 = p.detach() - before[p]
        df = delta_fp[p]
        decay = -before[p] * group_lr_by_param[p] * group_wd_by_param[p]
        category = category_for(p)
        if category in direction_accumulators:
            actual_reader_deltas.setdefault(category, []).append(
                d8.detach().float().reshape(-1).cpu())
        categories[category].add(grad, d8, df, decay)
        if a.per_tensor:
            one = tensor_accumulators[p]
            one.add(grad, d8, df, decay)
            result = one.result()
            result.update({
                "name": names.get(id(p), "?"),
                "category": category,
                "shape": list(p.shape),
                "state_step": (
                    float(optimizer8.state[p]["step"].reshape(()).item())
                    if torch.is_tensor(optimizer8.state[p]["step"])
                    else float(optimizer8.state[p]["step"])),
                "state1_dtype": str(optimizer8.state[p]["state1"].dtype),
            })
            param_records.append(result)

    component_summary = {}
    if a.component_gradients:
        for category, params in reader_params.items():
            # ``grads`` was cloned after clip_grad_norm_ scaled p.grad. Component
            # vectors below are raw 1/g-scaled gradients and get clip_coef once.
            total_pieces = [grads[p].detach().float().reshape(-1).cpu() for p in params]
            total_g = torch.cat(total_pieces)
            m = moment_vectors[category]

            def cosine(x, y):
                nx, ny = float(x.norm()), float(y.norm())
                return float(torch.dot(x, y) / (nx * ny)) if nx > 1e-12 and ny > 1e-12 else None

            components = {}
            for key in COMPONENT_KEYS:
                vectors = component_vectors.get((category, key), [])
                active = [v for v in vectors if v is not None]
                if not active:
                    components[key] = None
                    continue
                # Sum the already 1/g-scaled microbatch gradients, then apply the
                # same global clipping coefficient as the real accumulated gradient.
                dim = active[0].numel()
                if any(v.numel() != dim for v in active):
                    raise RuntimeError(f"component shape mismatch for {category}/{key}")
                g = torch.stack(vectors).sum(dim=0) * clip_coef
                components[key] = {
                    "norm": float(g.norm()),
                    "cos_to_total_gradient": cosine(g, total_g),
                    "cos_m_to_component_gradient": cosine(m, g),
                    "microbatches_with_gradient": len(active),
                }
            cross = None
            if components.get("cross") is not None:
                cross_vectors = [v for v in component_vectors[(category, "cross")]
                                 if v is not None]
                cross_g = torch.stack(cross_vectors).sum(0) * clip_coef
                rest = original_reader_vectors[category] - cross_g
                cross_pred_g = None
                if components.get("cross_pred") is not None:
                    cp_vectors = [v for v in component_vectors[(category, "cross_pred")]
                                  if v is not None]
                    cross_pred_g = torch.stack(cp_vectors).sum(0) * clip_coef
                cross = {
                    "rest_norm": float(rest.norm()),
                    "cos_cross_to_rest_gradient": cosine(cross_g, rest),
                    "cos_cross_to_cross_pred_gradient": (
                        cosine(cross_g, cross_pred_g) if cross_pred_g is not None else None),
                    "cos_m_to_total_minus_cross": cosine(m, rest),
                    "cos_rest_to_total_gradient": cosine(rest, total_g),
                    "cross_gradient_norm": float(cross_g.norm()),
                }
            per_microbatch = []
            for micro_index in range(a.microbatches):
                record = {"micro": micro_index}
                for key in ("cross", "cross_pred"):
                    vectors = component_vectors.get((category, key), [])
                    vec = vectors[micro_index] if micro_index < len(vectors) else None
                    record[f"cos_m_to_{key}"] = (
                        cosine(m, vec) if vec is not None else None)
                cv = component_vectors.get((category, "cross"), [])
                pv = component_vectors.get((category, "cross_pred"), [])
                if (micro_index < len(cv) and micro_index < len(pv)
                        and cv[micro_index] is not None
                        and pv[micro_index] is not None):
                    both = cv[micro_index] + pv[micro_index]
                    record["cos_m_to_cross_plus_pred"] = cosine(m, both)
                    record["cross_plus_pred_norm"] = float(both.norm())
                per_microbatch.append(record)
            actual_delta = (torch.cat(actual_reader_deltas[category])
                            if category in actual_reader_deltas else None)
            adam_direction = direction_accumulators[category].result(actual_delta)
            if adam_direction.get("valid"):
                adam_direction["actual_update_note"] = (
                    "predicted direction is pre-LR fixed-v/v_t diagnostic; actual "
                    "delta also contains lr, decoupled decay and 8-bit arithmetic")
            component_summary[category] = {
                "total_gradient_norm": float(total_g.norm()),
                "cos_m_to_total_gradient": cosine(m, total_g),
                "components": components,
                "per_microbatch": per_microbatch,
                "cross_decomposition": cross,
                "adam_direction_decomposition": adam_direction,
                "boundary": ("weighted loss contribution gradients, not unweighted parts; "
                             "unlisted_residual makes the sum exact over recorded reader "
                             "parameters; m is pre-update and clip coefficient is global"),
            }

    group_lrs = []
    for index, group in enumerate(optimizer8.param_groups):
        group_lrs.append({"index": index, "name": group.get("name"),
                          "lr": group["lr"], "base_lr": group.get("base_lr"),
                          "params": len(group["params"]),
                          "weight_decay": group["weight_decay"],
                          "betas": list(group["betas"]), "eps": group["eps"]})

    import bitsandbytes as bnb
    result = {
        "schema": "c106_optimizer_update_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "ckpt": str(a.ckpt),
        "checkpoint_step": step_of(blob),
        "checkpoint_global_micro_step": blob.get("global_micro_step"),
        "global_micro_step_known": micro_index_known,
        "forward_schedule_step": a.step,
        "restored_optimizer_steps": restored_optimizer_steps,
        "is_immediate_continuation": (
            step_of(blob) is not None and a.step == int(step_of(blob)) + 1),
        "lr_schedule_step_used_for_update": lr_schedule_step,
        "checkpoint_schedule_note": (
            "saved param-group LR is post-checkpoint-step; replayed update uses step-1"),
        "total_steps": a.total_steps,
        "split": a.split,
        "skip": a.skip,
        "shuffle_buffer": a.shuffle_buffer,
        "augment": bool(a.augment),
        "data_seed": a.seed,
        "mask_seed": a.mask_seed,
        "microbatches": a.microbatches,
        "batch_size_per_microbatch": 1,
        "loss_divisor": a.microbatches,
        "max_grad_norm": a.max_grad_norm,
        "preclip_total_grad_norm": preclip_norm,
        "clip_returned_preclip_norm": clip_returned_norm,
        "postclip_total_grad_norm": postclip_norm,
        "clip_coef": clip_coef,
        "clipped_total_grad_norm_legacy_alias": clip_returned_norm,
        "parameter_dtype_at_update": "float32",
        "forward_autocast": "cuda.bfloat16",
        "memory_bank_restored": True,
        "memory_window_reset_once_before_accumulation": True,
        "optimizer_states_loaded_to_fp32_adamw": states_loaded,
        "bitsandbytes_version": bnb.__version__,
        "torch_version": torch.__version__,
        "group_lrs": group_lrs,
        "microbatches_records": micro_records,
        "component_attribution": component_summary,
        "counterfactual_removed_components_reader_only": list(removed_components),
        "counterfactual_scope": (
            "Only reader parameter gradients are altered before global clipping; "
            "decoder/shared/encoder gradients and all loss forward values are unchanged. "
            "This is not a full-model loss-weight ablation or a training run."
            if removed_components else None),
        "categories": {key: categories[key].result()
                       for key in CATEGORIES if key in categories},
        "parameters": param_records,
        "scope": (
            "One replayed B=1 gradient-accumulation window at the restored checkpoint. "
            "Both arms use identical clipped gradients and dequantized restored moments; "
            "AdamW8bit still uses its native update kernel. Differences include 8-bit "
            "moment round trip and optimizer-kernel arithmetic, not quantization alone. "
            "Checkpoint weights themselves were bf16-roundtripped. No claim about "
            "historical updates, future trajectory, semantic alignment or convergence."),
    }
    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(output), "step": step_of(blob),
        "preclip_grad_norm": preclip_norm, "clip_coef": clip_coef,
        "states_loaded": states_loaded,
        "categories": result["categories"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
