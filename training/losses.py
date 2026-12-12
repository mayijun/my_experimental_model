"""训练目标与损失：编码 → 对齐/推理 → 解码的前向与分项损失（math.md §2.2、§3.2–3.4）。"""

from contextlib import nullcontext
import math
import os
from unittest import mock

import torch
import torch.nn.functional as F

from evaluation.evidence import Evidence
from model.flow import (
    conditional_flow_loss,
    denoising_score_loss,
    flow_loss,
    score_anchor_loss,
)
from model.encoder import content_position_ids, masked_token_mean
from model.caption_bow import caption_bag_targets, caption_bow_loss
from model.sample_contrast import (
    queue_vicreg,
    sample_level_losses,
    source_margin_loss,
    frozen_bank_contrast_loss,
    target_key_contrast_loss,
    teacher_key_contrast_loss,
)
from model.teacher_cross_gram import teacher_cross_gram_loss
from model.teacher_memory_distill import teacher_memory_distill_loss
from model.image_recon import (
    image_reconstruction_mse,
    normalize_image_target,
)
from model.stat_prediction import (
    masked_stat_prediction_loss,
    projected_covariance_stats,
    sample_coordinate_mask,
)
from model.cumulative_memory import (
    var_from_moments,
    cov_from_moments,
    gauss_from_moments,
    spectral_from_moments,
    higher_order_from_moments,
    higher_order_target,
    excess_trace_energy_from_moments,
    rank_adaptive_spectral_from_moments,
    trace_normalized_spectral_from_moments,
    minimum_pr_spectral_from_moments,
    correlation_spectral_from_moments,
    std_from_moments,
    moment_autocast_disabled,
    moment_matmul,
)


def adapt_lambdas(model, device):
    """Adapt-M5（math.md §2.2.14.11）：从 M̄ 双时间常数诊断算每模态逃逸门控 λ_m。

    λ_m = λ_min + (λ_max−λ_min)·sigmoid(β·def_m − γ·Δ_m)。
    返回 (λ_image, λ_text)，均为带 device 的 fp32 标量张量——从 detach 的 EMA 算出，
    不引入新梯度路径，故只缩放损失幅度；λ>0 不反转已有梯度的符号，但不保证该梯度非零。
    Δ 的符号与平稳性没有矩阵 DS 定理保证，β、γ 反馈仍是启发式。
    关闭时返回 (1,1)（完全旧行为）；冷启动无诊断时 λ=λ_min（保守，保 M5 逐点成立）。
    """
    cfg = model.cfg
    if not getattr(cfg, "adapt_gate_enabled", False):
        one = torch.ones((), device=device, dtype=torch.float32)
        return one, one
    lo = float(cfg.adapt_gate_lambda_min)
    hi = float(cfg.adapt_gate_lambda_max)
    beta = float(cfg.adapt_gate_beta)
    gamma = float(cfg.adapt_gate_gamma)
    space = getattr(cfg, "adapt_gate_space", "token")
    if space in ("align", "pooled"):
        # 旧配置兼容：这两个 M̄ 空间已停止 observe，统一回退到 token 主表征。
        space = "token"
    out = []
    for mod in ("image", "text"):
        diag = model.memory_bank.health_diagnostics(mod, space)
        if diag is None:
            lam = lo                       # 冷启动：最小门控，绝不削弱基线逃逸
        else:
            def_m, delta_m = diag
            z = beta * def_m - gamma * delta_m
            lam = lo + (hi - lo) * float(torch.sigmoid(
                torch.tensor(z, dtype=torch.float32)).item())
        out.append(torch.tensor(lam, device=device, dtype=torch.float32))
    return out[0], out[1]


def sample_pooled(model, tokens, valid):
    """§2.2.28 样本级读出：默认 masked mean；attn 时用模型的 attention pool。

    attention pool 的 query 与 token 可能 dtype 不同（训练 fp32 参数 + bf16
    激活），先对齐到 query dtype，再由 head/anti 统一转 fp32。
    """
    pool = getattr(model, "sample_pool", None)
    if pool is None:
        return masked_token_mean(tokens.float(), valid)
    return pool(tokens.to(dtype=pool.query.dtype), valid)


def mask_patches(batch, n_patches, ratio, device):
    """随机遮住一部分 patch，返回 [B,N] 的 bool 掩码。"""
    return torch.rand(batch, n_patches, device=device) < ratio


def block_mask_patches(batch, n_patches, ratio, device, num_blocks=4):
    """I-JEPA 式多块掩码（§2.2.1）：在 2D patch 网格上采样 num_blocks 个随机矩形块，
    每块面积约 ratio/num_blocks 的 n_patches；返回 [B,N] bool（True=掩）。

    逐位置 Bernoulli 掩码会给「被掩 patch」留下相邻可见 patch（可抄捷径、学不到全局结构），
    连续块掩码的块内部两侧皆掩、无抄捷径（Lean: BlockMask.block_interior_no_shortcut）。
    """
    side = int(round(n_patches ** 0.5))
    mask = torch.zeros(batch, n_patches, dtype=torch.bool, device=device)
    block_area = max(1, int(ratio * n_patches / max(1, num_blocks)))
    for b in range(batch):
        m2d = mask[b].view(side, side)
        for _ in range(num_blocks):
            ar = float(0.5 + 1.5 * torch.rand(1, device=device).item())  # 宽高比 0.5~2.0
            bh = max(1, min(side, int(round((block_area * ar) ** 0.5))))
            bw = max(1, min(side, int(round(block_area / bh))))
            r = torch.randint(0, side - bh + 1, (1,), device=device).item()
            c = torch.randint(0, side - bw + 1, (1,), device=device).item()
            m2d[r:r + bh, c:c + bw] = True
    return mask


def mask_text(ids, mask_id, ratio, device, pad_id=None):
    """随机把一部分**内容** token 替换为 mask_id；pad 位不掩。

    pad_id 给定时排除 pad（与推理侧 `predict_masked_text` 口径一致）：pad 不是内容，
    被掩再预测只会在 cosine_loss 里产生无意义误差、浪费梯度。pad_id=None 时退化为
    旧行为（兼容未传 pad_id 的调用方）。
    """
    out = ids.clone()
    m = torch.rand(ids.shape, device=device) < ratio
    if pad_id is not None:
        m = m & (ids != pad_id)
    out[m] = mask_id
    return out


def text_decoder_cross_forward(decoder, tokens, grad_block=0.0, **kwargs):
    """Run the same text decoder while projecting its parameter gradients.

    ``grad_block=0`` preserves the ordinary module call exactly.  At 1, all
    decoder parameters are detached only for this forward; gradients to the
    input ``tokens`` and other upstream tensors remain connected.  Buffers are
    shared and are not treated as trainable parameters.
    """
    if grad_block == 0.0:
        return decoder(tokens, **kwargs)
    if grad_block != 1.0:
        raise ValueError("grad_block only supports 0 or 1")
    from torch.func import functional_call
    # Keep the same requires_grad metadata as the original parameters.  With
    # activation checkpointing, a detached False leaf changes recomputation's
    # early-stop boundary and can make saved-tensor metadata disagree.  The
    # temporary leaf may receive grads, but the original parameter does not.
    params = {name: value.detach().requires_grad_(value.requires_grad)
              for name, value in decoder.named_parameters()}
    buffers = {name: value for name, value in decoder.named_buffers()}
    return functional_call(decoder, (params, buffers), (tokens,), kwargs)


def text_decoder_head_forward(decoder, hidden, grad_block=0.0):
    """Sparse LM head; at block=1 detach only its weight/bias, not hidden."""
    if grad_block == 0.0:
        return decoder.head(hidden)
    if grad_block != 1.0:
        raise ValueError("grad_block only supports 0 or 1")
    weight = decoder.head.weight.detach().requires_grad_(decoder.head.weight.requires_grad)
    bias = decoder.head.bias
    if bias is not None:
        bias = bias.detach().requires_grad_(bias.requires_grad)
    return F.linear(hidden, weight, bias)


def text_reconstruction_loss(decoder, tokens, target_ids, pad_id, source_is_text=False,
                             valid=None, loss_valid=None, decoder_grad_block=0.0,
                             decoder_input_float=False):
    """文本逐位置 CE 的稀疏实现：默认只为非 pad 位置计算大词表 logits。

    返回 ``(loss, valid_logits, valid_mask)``。``valid_mask`` 是实际参与 CE 的
    位置；默认等于 ``target_ids != pad_id``，因此自重建保持“全非 pad”口径。
    ``valid`` 可显式传给文本 decoder（例如编码器返回的有效位）；``loss_valid``
    可进一步限制 CE 位置，供跨模态文本只监督确实被 mask 替换的目标位置。

    若没有有效目标，则仍在空 token 集合上调用 LM head，并返回同时连接 decoder
    特征/head 与输入 query 的精确零，避免 NaN，也保留良定义的零梯度路径。
    """
    target_valid = target_ids != pad_id
    source_valid = target_valid if valid is None else valid.to(
        device=target_ids.device, dtype=torch.bool)
    ce_valid = target_valid if loss_valid is None else (
        target_valid & loss_valid.to(device=target_ids.device, dtype=torch.bool))
    decoder_tokens = tokens.float() if decoder_input_float else tokens
    if source_is_text or valid is not None:
        h = text_decoder_cross_forward(
            decoder, decoder_tokens, grad_block=decoder_grad_block,
            return_logits=False, valid=source_valid)
    else:
        h = text_decoder_cross_forward(
            decoder, decoder_tokens, grad_block=decoder_grad_block, return_logits=False)
    valid_h = h[ce_valid]
    logits = text_decoder_head_forward(decoder, valid_h, decoder_grad_block)
    if valid_h.numel() == 0:
        zero = logits.sum() * 0.0 + h.sum() * 0.0
        return zero, logits, ce_valid
    loss = F.cross_entropy(logits, target_ids[ce_valid])
    return loss, logits, ce_valid


def masked_mse(pred, target, valid=None):
    """逐元素 MSE；``valid`` 为 [B,L] token mask，空有效集合返回连接 pred 的零。"""
    if valid is None:
        return F.mse_loss(pred, target)
    mask = valid.to(device=pred.device, dtype=pred.dtype)
    while mask.ndim < pred.ndim:
        mask = mask.unsqueeze(-1)
    mask = mask.expand_as(pred)
    denom = mask.sum()
    squared_error = (pred - target).pow(2) * mask
    zero = pred.sum() * 0.0
    return torch.where(denom > 0, squared_error.sum() / denom.clamp_min(1.0), zero)


def ladder_gates(stage):
    """P0 最小 JEPA 阶梯的阶段门（§2.2.35）。

    image → text → shared → cross → decoder 逐级打开：
    - image:   仅图像 self-JEPA；
    - text:    图像 + 文本 self-JEPA（shared 与 text 相同，共享与否由 share_trunk 控制）；
    - shared:  同 text，用于共享核心对照；
    - cross:   + 跨模态预测/重建（cross、cross_pred）；
    - decoder: + 自重建 decoder（recon）；
    - full:    现行完整配方，不做任何重加权。
    非 full 阶段的其余辅助损失在 forward 中整体置零。
    """
    stage = str(stage or "full")
    if stage == "full":
        return {"image": 1.0, "text": 1.0, "cross": 1.0, "decoder": 1.0}
    if stage not in ("image", "text", "shared", "cross", "decoder"):
        raise ValueError(
            "ladder_stage 只支持 full|image|text|shared|cross|decoder")
    return {
        "image": 1.0,
        "text": 1.0 if stage in ("text", "shared", "cross", "decoder") else 0.0,
        "cross": 1.0 if stage in ("cross", "decoder") else 0.0,
        "decoder": 1.0 if stage == "decoder" else 0.0,
    }


def observe_valid_rows(model, modality, space, tokens, valid=None, use_history=True,
                       sequence_decomp=None):
    """把有效 token 行交给 M̄；空集合也走同一 observe/DDP 合并路径。

    ``aggregate`` 对 ``[0,D]`` 返回连接输入的精确零矩和 n=0。不能在此提前
    return：DDP 下若一个 rank 全 pad、另一个 rank 非空，跳过 all_gather 会卡死。
    空块不伪造样本；旧 EMA 非空时仍按本 step 的 α 衰减，旧 EMA 为空时保持 n=0。

    ``sequence_decomp`` 仅用于 token 的只读 W/G 持久化，不改变返回的损失矩。
    """
    rows = valid_token_rows(tokens, valid)
    within = None
    if sequence_decomp is not None:
        within = (sequence_decomp["Cw"], sequence_decomp["g"])
    return model.memory_bank.observe(
        modality, space, rows, training=model.training,
        use_history=use_history, return_higher_valid=True, within=within)


def centered_prediction_loss(pred, target, valid=None, eps=1e-6):
    """Per-sequence token-centered cosine residual (DEV C3, default off).

    The mean is computed independently for every sequence over valid tokens,
    never across the batch.  Positions whose detached target residual has
    norm<=eps are excluded from both numerator and denominator: zero-vector
    cosine is not evidence of a correct prediction.  Empty/all-degenerate
    sequences return a zero connected to pred and count=0/valid=False.
    """
    if pred.shape != target.shape:
        raise ValueError(f"pred/target shape mismatch: {pred.shape} vs {target.shape}")
    if pred.ndim != 3:
        raise ValueError(f"expected [B,L,d], got {tuple(pred.shape)}")
    if valid is None:
        valid = torch.ones(pred.shape[:2], dtype=torch.bool, device=pred.device)
    valid = valid.to(device=pred.device, dtype=torch.bool)
    mask = valid.unsqueeze(-1).to(pred.dtype)
    count = valid.sum(dim=1).clamp_min(1).to(pred.dtype)
    pred_mean = (pred * mask).sum(dim=1) / count.unsqueeze(-1)
    target_mean = (target * mask).sum(dim=1) / count.unsqueeze(-1)
    pred_c = (pred - pred_mean.unsqueeze(1)) * mask
    target_c = (target - target_mean.unsqueeze(1)) * mask
    # Target is stop-gradient in the JEPA branch; detach only for the gate so
    # no thresholding gradient is introduced through the validity decision.
    target_norm = target_c.detach().float().norm(dim=-1)
    use = valid & (target_norm > float(eps))
    cos = F.cosine_similarity(pred_c, target_c, dim=-1)
    weights = use.to(cos.dtype)
    denom = weights.sum()
    zero = pred.sum() * 0.0
    loss = torch.where(denom > 0, ((1.0 - cos) * weights).sum() / denom.clamp_min(1.0), zero)
    info = {"count": int(use.sum().detach().cpu()),
            "valid": bool(denom.detach() > 0),
            "target_residual_norm_mean": float(target_norm[valid].mean().detach().cpu())
            if bool(valid.any()) else 0.0}
    return loss, info


def cross_pred_query_drop(mode, global_micro_step=None):
    """C70：返回 (图像目标 query 全 mask, 文本目标 query 全 mask)。

    legacy/ctx 都保留目标模态上下文；alternate 在偶数块文本 drop、图像 ctx，
    奇数块相反。该函数只做确定性调度，不生成 mask 或改变 source。
    """
    mode = str(mode)
    if mode in ("legacy", "ctx"):
        return False, False
    if mode != "alternate":
        raise ValueError(f"未知 cross_pred_query_mode={mode}")
    if global_micro_step is None:
        raise ValueError("cross_pred_query_mode=alternate 需要 global_micro_step")
    r = int(global_micro_step)
    if r < 0:
        raise ValueError("global_micro_step 必须为非负整数")
    return r % 2 == 1, r % 2 == 0


def cosine_loss(a, b, valid=None):
    """潜空间余弦距离，JEPA 预测目标。

    ``valid`` 为可选的 ``[B,L]`` bool 掩码；文本 pad 等无效位置不参与平均。
    没有有效位置时返回与 a 相连的零，避免 NaN 或无意义的 pad 目标。
    """
    per_pos = 1.0 - F.cosine_similarity(a, b, dim=-1)  # [B,L]
    if valid is None:
        return per_pos.mean()
    mask = valid.to(dtype=per_pos.dtype)
    denom = mask.sum()
    zero = a.sum() * 0.0
    return torch.where(denom > 0, (per_pos * mask).sum() / denom.clamp_min(1.0), zero)


def jepa_target_loss(pred, target, valid=None, kind="cosine", eps=1e-6):
    """JEPA 逐 token 目标：cosine（旧）或 LN 后 L1/L2（V-JEPA 式）。

    LN 只沿最后一维、逐 token，不使用 batch 统计，B=1 有定义；target 始终
    detach。`ln_l1`/`ln_l2` 去掉尺度自由方向，但不等价于反塌缩证明。
    """
    if kind == "cosine":
        return cosine_loss(pred, target, valid=valid)
    if kind not in ("ln_l1", "ln_l2"):
        raise ValueError("jepa_loss_kind 只支持 cosine|ln_l1|ln_l2")
    p = F.layer_norm(pred, (pred.size(-1),), eps=float(eps))
    t = F.layer_norm(target.detach(), (target.size(-1),), eps=float(eps))
    if kind == "ln_l1":
        return masked_l1_loss(p, t, valid=valid)
    return masked_mse(p, t, valid=valid)


def masked_l1_loss(pred, target, valid=None):
    """C75 式 (C75.2)：目标 token 等权、最后一维坐标平均的 L1。

    ``valid`` 为可选的 ``[B,L]`` bool 掩码；空目标返回与 ``pred`` 相连的零。
    target 由调用方 detach；非目标位置和非 active 坐标不进入分子。B>1 时
    一个 microbatch 内所有有效 token 合并计数，梯度累积仍逐块等权平均。
    """
    if pred.shape != target.shape:
        raise ValueError(f"L1 pred/target shape mismatch: {pred.shape} vs {target.shape}")
    per_pos = (pred - target).abs().mean(dim=-1)  # [B,L]，坐标平均
    if valid is None:
        return per_pos.mean()
    mask = valid.to(dtype=per_pos.dtype)
    if mask.shape != per_pos.shape:
        raise ValueError(f"L1 valid shape {mask.shape} != token shape {per_pos.shape}")
    denom = mask.sum()
    zero = pred.sum() * 0.0
    return torch.where(denom > 0, (per_pos * mask).sum() / denom.clamp_min(1.0), zero)


@torch.no_grad()
def cross_prediction_observations(pred, target, source, pred_valid, target_valid,
                                  source_valid, prefix):
    """只读汇总现有跨模态预测的 pooled 几何，不构造新目标或计算梯度。

    所有范数/误差先按序列 masked-mean，再只在 source 与 target 均非空的样本上
    等权平均。另给 token 级 MSE（有效 token 数*d 归一化），两种口径不得混用。
    无有效序列时数值键写零，同时 ``valid_sequences=0``；零不代表完美预测。
    """
    pred = pred.detach().float()
    target = target.detach().float()
    source = source.detach().float()
    pred_valid = pred_valid.to(device=pred.device, dtype=torch.bool)
    target_valid = target_valid.to(device=target.device, dtype=torch.bool)
    source_valid = source_valid.to(device=source.device, dtype=torch.bool)
    paired = pred_valid.any(dim=1) & target_valid.any(dim=1) & source_valid.any(dim=1)
    count = int(paired.sum().item())
    zero = pred.sum() * 0.0
    out = {f"{prefix}_valid_sequences": float(count)}
    if count:
        pred_pool = masked_token_mean(pred, pred_valid)
        target_pool = masked_token_mean(target, target_valid)
        source_pool = masked_token_mean(source, source_valid)
        p, t, s = pred_pool[paired], target_pool[paired], source_pool[paired]
        mse = (p - t).square().mean(dim=-1).mean()
        cos = F.cosine_similarity(p, t, dim=-1, eps=1e-12).mean()
        out.update({
            f"{prefix}_pooled_mse": mse,
            f"{prefix}_pooled_cos": cos,
            f"{prefix}_pred_pooled_rms": p.square().mean(dim=-1).sqrt().mean(),
            f"{prefix}_target_pooled_rms": t.square().mean(dim=-1).sqrt().mean(),
            f"{prefix}_source_pooled_rms": s.square().mean(dim=-1).sqrt().mean(),
        })
    else:
        for key in ("pooled_mse", "pooled_cos", "pred_pooled_rms",
                    "target_pooled_rms", "source_pooled_rms"):
            out[f"{prefix}_{key}"] = zero
    both = pred_valid & target_valid
    n = int(both.sum().item())
    if n:
        d = pred.size(-1)
        token_mse = ((pred - target).square() * both.unsqueeze(-1)).sum() / (n * d)
        out[f"{prefix}_token_mse"] = token_mse
        out[f"{prefix}_valid_tokens"] = float(n)
    else:
        out[f"{prefix}_token_mse"] = zero
        out[f"{prefix}_valid_tokens"] = 0.0
    return out


def valid_token_rows(tokens, valid_mask=None):
    """把 [B,L,d] 的有效 token 展平为 [N_valid,d]；无 mask 时保留全部。"""
    if tokens.ndim != 3:
        raise ValueError(f"tokens 必须为 [B,L,d]，得到 {tuple(tokens.shape)}")
    if valid_mask is None:
        return tokens.reshape(-1, tokens.size(-1))
    mask = valid_mask.to(device=tokens.device, dtype=torch.bool).reshape(-1)
    return tokens.reshape(-1, tokens.size(-1))[mask]


def token_ipr_evidence(tokens, eps=1e-12):
    """返回 IPR 数值与有效性；零迹、n<3、非有限输入均为 INVALID。"""
    from evaluation.evidence import Evidence

    z = tokens.reshape(tokens.size(0), -1).detach().float()
    n = int(z.size(0))
    if n < 3:
        return Evidence.unavailable("INSUFFICIENT_SAMPLES_N_LT_3", n=n)
    if not torch.isfinite(z).all():
        return Evidence.invalid("NON_FINITE_INPUT", n=n)
    zc = z - z.mean(dim=0, keepdim=True)
    # 先统一缩放再平方，避免 1e38 级有限输入在 square/mean 中溢出。
    scale = zc.detach().abs().amax().clamp_min(1e-30)
    zs = zc / scale
    energy = zs.square().mean()
    if not torch.isfinite(energy).all():
        return Evidence.invalid("NON_FINITE_CENTERED_TRACE", n=n)
    if float(energy.cpu()) <= eps:
        return Evidence.invalid("ZERO_CENTERED_TRACE", n=n)
    G = moment_matmul(zs, zs.t()) / float(n)
    ipr = ((G * G).sum() / (G.diagonal().sum() ** 2)).item()
    if not math.isfinite(ipr):
        return Evidence.invalid("NON_FINITE_IPR", n=n)
    return Evidence.valid(ipr, n=n)


def gram_anchor_loss(z_s, z_t, max_tokens=0, valid=None):
    """逐样本的有效 token Gram 锚定（§3.4），支持图文长度不同与 pad。

    每个样本先按 ``valid`` 取 student/teacher 的同位置有效 token，再分别计算
    L2 归一化 Gram 与 MSE，最后对非空样本取平均。``max_tokens>0`` 时在每条序列
    自己的有效位置上无放回采样相同索引，student/teacher 始终一一对应；不同
    样本的 Gram 不拼接，因此长度可以不同。没有非空样本时返回连接 student 的零。
    """
    if z_s.shape[:2] != z_t.shape[:2]:
        raise ValueError("gram_anchor_loss 要求 student/teacher 的 [B,L] 相同；"
                         f"得到 {tuple(z_s.shape[:2])} vs {tuple(z_t.shape[:2])}")
    batch = z_s.size(0)
    if valid is None:
        valid = torch.ones(z_s.shape[:2], dtype=torch.bool, device=z_s.device)
    valid = valid.to(device=z_s.device, dtype=torch.bool)
    losses = []
    for b in range(batch):
        idx = valid[b].nonzero(as_tuple=False).flatten()
        n = int(idx.numel())
        if n == 0:
            continue
        if max_tokens and max_tokens > 0 and n > max_tokens:
            keep = torch.randperm(n, device=z_s.device)[:max_tokens]
            idx = idx[keep]
        stat_dtype = (torch.float64
                      if z_s.dtype == torch.float64 or z_t.dtype == torch.float64
                      else torch.float32)
        xs = F.normalize(z_s[b, idx].to(stat_dtype), dim=-1)
        xg = F.normalize(z_t[b, idx].to(stat_dtype), dim=-1)
        # C121: this is a second-order Gram statistic, not an attention logit.
        # Keep its matmuls fp32 under CUDA/CPU autocast; explicit fp64 inputs
        # are preserved by moment_matmul for numerical reference tests.
        gs = moment_matmul(xs, xs.t())
        gg = moment_matmul(xg, xg.t())
        losses.append(F.mse_loss(gs, gg))
    if not losses:
        return z_s.sum() * 0.0
    return torch.stack(losses).mean()


def frozen_token_anchor_loss(z, anchor, valid=None):
    """有效位置逐元素 MSE 到冻结初始 Z（DEV C6），不做归一化或池化。

    anchor 由调用方在 no_grad 下生成；本函数仍 detach，避免任何意外梯度。
    分母为 d*有效 token 数；空集合返回连接 z 的精确零。
    """
    if z.shape != anchor.shape:
        raise ValueError(f"token anchor shape mismatch: {tuple(z.shape)} vs {tuple(anchor.shape)}")
    anchor = anchor.detach()
    if valid is None:
        valid = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device)
    valid = valid.to(device=z.device, dtype=torch.bool)
    mask = valid.unsqueeze(-1).to(z.dtype)
    denom = mask.sum() * float(z.size(-1))
    squared = (z - anchor).square() * mask
    zero = z.sum() * 0.0
    return torch.where(denom > 0, squared.sum() / denom.clamp_min(1.0), zero)


def _sequence_centered(z, valid):
    """逐序列有效 token 去均值；返回 r、N 和 mask，不跨 batch 混合。"""
    if z.ndim != 3:
        raise ValueError(f"expected [B,L,d], got {tuple(z.shape)}")
    if valid is None:
        valid = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device)
    valid = valid.to(device=z.device, dtype=torch.bool)
    if valid.shape != z.shape[:2]:
        raise ValueError(f"valid shape {tuple(valid.shape)} != {tuple(z.shape[:2])}")
    zf = z.float()
    mask = valid.unsqueeze(-1).to(zf.dtype)
    counts = valid.sum(dim=1)
    n_safe = counts.clamp_min(1).to(zf.dtype)
    mean = (zf * mask).sum(dim=1) / n_safe.unsqueeze(-1)
    centered = (zf - mean.unsqueeze(1)) * mask
    return centered, counts, mask


def centered_cosine_anchor_loss(z, anchor, valid, active):
    """C15：逐序列有效位去均值后，仅在 active 位置计算余弦距离。

    中心化使用完整 valid 集合；active 只决定最终平均位置。空 active 返回
    连接 z 的精确零。返回 (loss, ctx_energy, anchor_energy)，能量为 detach
    的有效位置均方，供识别零居中向量；不把零向量余弦当作有效方向证据。
    """
    rz, _counts, mask = _sequence_centered(z, valid)
    ra, _amask, _ = _sequence_centered(anchor.detach(), valid)
    per_pos = 1.0 - F.cosine_similarity(rz, ra, dim=-1)
    use = active.to(device=z.device, dtype=per_pos.dtype) * mask.squeeze(-1)
    denom = use.sum()
    zero = z.sum() * 0.0
    loss = torch.where(denom > 0, (per_pos * use).sum() / denom.clamp_min(1.0), zero)
    d = int(z.size(-1))
    n_valid = mask.sum().clamp_min(1.0)
    ez = (rz.square().sum() / (n_valid * d)).detach()
    ea = (ra.square().sum() / (n_valid * d)).detach()
    return loss, ez, ea


def centered_anchor_normalized_loss(z, anchor, valid=None, min_energy=0.01,
                                     eps=1e-12):
    """C8.1/C8.2：合格序列的居中锚损失按冻结锚 raw energy 归一化。

    Q={N>=2, E_a>=min_energy}。返回 (loss, info)；无合格序列或锚总能量
    非正时返回连接 z 的零并标记 invalid。分母完全 detach，不产生二阶梯度。
    """
    if z.shape != anchor.shape:
        raise ValueError(f"center anchor shape mismatch: {tuple(z.shape)} vs {tuple(anchor.shape)}")
    if not math.isfinite(float(min_energy)) or min_energy < 0.0:
        raise ValueError("min_energy must be finite and non-negative")
    anchor = anchor.detach()
    valid = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device) if valid is None else valid
    valid = valid.to(device=z.device, dtype=torch.bool)
    rz, counts, mask = _sequence_centered(z, valid)
    ra, _, _ = _sequence_centered(anchor, valid)
    d = int(z.size(-1))
    n_safe = counts.clamp_min(1).to(z.dtype)
    ea = ra.square().sum(dim=(1, 2)) / (n_safe * d)
    eligible = (counts >= 2) & (ea.detach() >= float(min_energy))
    eligible_w = eligible.to(z.dtype)
    raw_a = (ra.detach().square().sum(dim=(1, 2)) * eligible_w).sum()
    raw_l = ((rz - ra).square().sum(dim=(1, 2)) * eligible_w).sum()
    raw_z = (rz.detach().square().sum(dim=(1, 2)) * eligible_w).sum()
    zero = z.sum() * 0.0
    positive = bool(torch.isfinite(raw_a.detach()) and raw_a.detach() > float(eps))
    # C8.1 的分母是实际 raw anchor energy；只有空/非正集合走精确零旁路。
    # 不能 clamp_min(1)：0<raw_a<1 时会额外改变归一化比值。
    loss = raw_l / raw_a if positive else zero
    nq = int(counts[eligible].sum().detach().cpu())
    info = {
        "valid": bool(eligible.any().detach() and positive),
        "sequences": int(eligible.sum().detach().cpu()),
        "tokens": nq,
        "eligible_fraction": float(eligible.float().mean().detach().cpu()) if eligible.numel() else 0.0,
        "anchor_energy": float((raw_a.detach() / (nq * d)).cpu()) if nq else None,
        "online_energy": float((raw_z / (nq * d)).cpu()) if nq else None,
        "raw_anchor_energy": float(raw_a.detach().cpu()),
    }
    return loss, info


def token_variance_floor_loss(z, valid=None, gamma=0.1, eps=1e-6):
    """§2.2.33：逐序列 token 居中总能量的 RMS 下限（B=1 可估计）。

    对每条合格序列（有效 token 数 N>=2）先算逐维居中方差
    ``v_j = (1/N) Σ_i (z_ij - mean_i z_·j)^2``，再算总能量
    ``v = mean_j v_j``，损失为 ``max(0, gamma - sqrt(v + eps))``，
    对合格序列取均值。只使用序列内 token，不做 batch/DDP 统计；N<2 或空序列
    整条旁路并返回连接 z 的精确零。

    与逐维 VICReg 下限不同，这里对**总能量**取下限：逐维 hinge 可能通过把强维
    方差搬到弱维来降低总能量，不能阻止 §4y 观测到的能量塌缩。该下限非尺度不变，
    补 cosine/Gram 的能量盲区；它不约束协方差方向，也不保证对齐。
    """
    if z.ndim != 3:
        raise ValueError(f"token_var 需要 [B,L,d]，实际 {tuple(z.shape)}")
    if not (math.isfinite(float(gamma)) and float(gamma) > 0.0):
        raise ValueError("token_var_gamma 必须是有限正数")
    if not (math.isfinite(float(eps)) and float(eps) > 0.0):
        raise ValueError("token_var_eps 必须是有限正数")
    zf = z.float()
    if valid is None:
        valid = torch.ones(zf.shape[:2], dtype=torch.bool, device=zf.device)
    else:
        valid = valid.to(device=zf.device, dtype=torch.bool)
    counts = valid.sum(dim=1)
    mask = valid.to(zf.dtype).unsqueeze(-1)
    counts_f = counts.clamp_min(1).to(zf.dtype)
    mean = (zf * mask).sum(dim=1, keepdim=True) / counts_f.view(-1, 1, 1)
    centered = (zf - mean) * mask
    var = centered.square().sum(dim=1) / counts_f.view(-1, 1)  # [B,d]
    energy = var.mean(dim=1)  # [B]
    per_seq = (float(gamma) - torch.sqrt(energy.clamp_min(0.0) + float(eps)))
    per_seq = per_seq.clamp_min(0.0)
    eligible = counts >= 2
    n_seq = int(eligible.sum().detach().cpu())
    zero = z.sum() * 0.0
    if n_seq == 0:
        return zero, {"valid": False, "sequences": 0, "tokens": 0,
                      "energy": None, "active_fraction": None}
    w = eligible.to(per_seq.dtype)
    loss = (per_seq * w).sum() / w.sum()
    e = energy[eligible].detach()
    info = {
        "valid": True,
        "sequences": n_seq,
        "tokens": int(counts[eligible].sum().detach().cpu()),
        "energy": float(e.mean().cpu()),
        "active_fraction": float((e < float(gamma) ** 2).to(e.dtype).mean().cpu()),
    }
    return loss, info


def whitened_anchor_projection_loss(z, anchor, valid=None, *, rho=0.01,
                                    r_cap=16, eps=1e-12):
    """C17：detach anchor 特征方向上的逐方向白化完整残差。

    每个序列独立居中并选择 ``lambda_i >= rho*lambda_max`` 的前 ``r_cap`` 个
    anchor 方向。U/lambda 全部 detach；单 token/空序列/零锚迹/非有限输入旁路。
    跨序列按有效 token 数加权，序列内部先对保留方向取平均。返回 (loss, info)。
    """
    if z.shape != anchor.shape:
        raise ValueError(f"C17 shape mismatch: {tuple(z.shape)} vs {tuple(anchor.shape)}")
    if not (math.isfinite(float(rho)) and 0.0 < float(rho) <= 1.0):
        raise ValueError("C17 rho must be finite and in (0, 1]")
    if int(r_cap) < 1:
        raise ValueError("C17 r_cap must be >= 1")
    if not (math.isfinite(float(eps)) and float(eps) >= 0.0):
        raise ValueError("C17 eps must be finite and non-negative")
    valid = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device) if valid is None else valid
    valid = valid.to(device=z.device, dtype=torch.bool)
    rz, counts, _ = _sequence_centered(z, valid)
    ra, _, _ = _sequence_centered(anchor.detach(), valid)
    B, _, d = z.shape
    n_cpu = counts.detach().cpu().tolist()
    observed_tokens = int(counts.sum().detach().cpu())
    zero = z.sum() * 0.0
    reasons = {"empty_valid": 0, "singleton": 0, "zero_anchor_trace": 0,
               "nonfinite": 0}
    reason_tokens = {key: 0 for key in reasons}
    selected = []
    r_values = []
    top_lambdas = []
    last_lambdas = []

    def mark(reason, n):
        reasons[reason] += 1
        reason_tokens[reason] += int(n)

    # 选基和特征值不接入在线图；重根/阈值边界不构造 eigh 旋转导数。
    with torch.no_grad():
        for g in range(B):
            n = int(n_cpu[g])
            if n == 0:
                mark("empty_valid", n)
                continue
            if n == 1:
                mark("singleton", n)
                continue
            rmax = min(int(r_cap), d, n - 1)
            ag = ra[g]
            if (not bool(torch.isfinite(rz[g]).all().cpu())
                    or not bool(torch.isfinite(ag).all().cpu())):
                mark("nonfinite", n)
                continue
            cov_a = moment_matmul(ag.t(), ag) / float(n)
            cov_a = (0.5 * (cov_a + cov_a.t())).float()
            evals_all, evecs_all = torch.linalg.eigh(cov_a)
            if not bool(torch.isfinite(evals_all).all().cpu()):
                mark("nonfinite", n)
                continue
            evals = evals_all.flip(0)[:rmax].clamp_min(0.0)
            top = float(evals[0].cpu()) if evals.numel() else 0.0
            if not math.isfinite(top) or top <= float(eps):
                mark("zero_anchor_trace", n)
                continue
            keep = (evals >= float(rho) * top) & (evals >= float(eps))
            if not bool(keep.any().cpu()):
                mark("zero_anchor_trace", n)
                continue
            lam = evals[keep]
            # eigh 升序；flip 后取前 rmax，再按 keep 选择列。
            u = evecs_all.flip(1)[:, :rmax][:, keep]
            selected.append((g, n, u, lam))
            r_values.append(int(lam.numel()))
            top_lambdas.append(float(lam[0].cpu()))
            last_lambdas.append(float(lam[-1].cpu()))

    info_base = {
        "observed_tokens": observed_tokens,
        "reasons": reasons,
        "reason_tokens": reason_tokens,
    }
    if not selected:
        return zero, {
            "valid": False, "sequences": 0, "tokens": 0,
            "r_mean": None, "r_min": None, "r_max": None,
            "lambda_top_mean": None, "lambda_last_mean": None,
            "online_projection_energy_mean": None,
            "anchor_projection_energy_mean": None,
            "raw_loss": None, **info_base,
        }

    losses = []
    online_energies = []
    anchor_energies = []
    for g, n, u, lam in selected:
        zg = rz[g]
        residual = (zg - ra[g]) @ u
        per_direction = residual.square().sum(dim=0) / (float(n) * lam)
        losses.append(per_direction.mean())
        with torch.no_grad():
            online_proj = zg.detach() @ u
            online_e = (online_proj.square().sum(dim=0) / (float(n) * lam)).mean()
            anchor_proj = ra[g].detach() @ u
            anchor_e = (anchor_proj.square().sum(dim=0) / (float(n) * lam)).mean()
            online_energies.append(float(online_e.cpu()))
            anchor_energies.append(float(anchor_e.cpu()))

    token_weights = [n for _, n, _, _ in selected]
    nr = sum(token_weights)
    loss = sum(n * seq_loss for n, seq_loss in zip(token_weights, losses)) / float(nr)
    raw_value = float(loss.detach().cpu())
    info = {
        "valid": True,
        "sequences": len(selected),
        "tokens": nr,
        "r_mean": sum(r_values) / len(r_values),
        "r_min": min(r_values),
        "r_max": max(r_values),
        "lambda_top_mean": sum(top_lambdas) / len(top_lambdas),
        "lambda_last_mean": sum(last_lambdas) / len(last_lambdas),
        "online_projection_energy_mean": sum(online_energies) / len(online_energies),
        "anchor_projection_energy_mean": sum(anchor_energies) / len(anchor_energies),
        "raw_loss": raw_value,
        **info_base,
    }
    return loss, info


def sequence_energy_gated_pr_loss(z, valid=None, r_cap=4, energy_low=0.01,
                                  energy_high=0.03, eps=1e-12):
    """C8.3/C8.4：当前 microbatch 组内 PR，乘 detach 的绝对能量门。

    只使用 N>=2 的序列。Cw=Σ_g r_gᵀr_g, Σ=Cw/N_R；r=min(d,r_cap,Σ(N_g-1))。
    低能量时 γ=0，但 info.valid 仍表示 PR 数值是否有效；gate 单独记录。
    """
    if not (math.isfinite(energy_low) and math.isfinite(energy_high)
            and 0.0 < energy_low < energy_high):
        raise ValueError("energy gate requires finite 0 < energy_low < energy_high")
    if int(r_cap) < 1:
        raise ValueError("r_cap must be >= 1")
    valid = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device) if valid is None else valid
    rz, counts, mask = _sequence_centered(z, valid)
    eligible = counts >= 2
    weights = eligible.to(z.dtype)
    n = counts.to(z.dtype) * weights
    nr = n.sum()
    d = int(z.size(-1))
    # 先按序列掩码清零，再合并所有合格序列的 centered rows。
    rows = (rz * eligible.view(-1, 1, 1).to(rz.dtype)).reshape(-1, d)
    cov = moment_matmul(rows.t(), rows) / nr.clamp_min(1.0)
    cov = 0.5 * (cov + cov.t())
    trace = cov.diagonal().sum()
    frob = cov.square().sum()
    local_rank = int(sum(min(d, max(0, int(c) - 1))
                         for c in counts.detach().cpu().tolist() if c >= 2))
    r = min(d, int(r_cap), local_rank)
    ez = (rz.square().sum(dim=(1, 2)) * weights).sum() / (nr * d).clamp_min(1.0)
    ez_detached = ez.detach()
    gamma = torch.clamp((ez_detached - energy_low) / (energy_high - energy_low),
                        min=0.0, max=1.0)
    numerical_valid = bool(
        r >= 2 and torch.isfinite(trace.detach()) and trace.detach() > float(eps)
        and torch.isfinite(frob.detach()))
    if numerical_valid:
        pr = (trace * trace) / frob.clamp_min(torch.finfo(frob.dtype).tiny)
        concentration = frob / (trace * trace).clamp_min(torch.finfo(trace.dtype).tiny)
        raw_pr = torch.relu(concentration - 1.0 / float(r)).square()
    else:
        pr = None
        raw_pr = z.sum() * 0.0
    # gamma detached；raw_pr 在无效时已为连接 z 的零。
    loss = gamma * raw_pr
    info = {
        "valid": numerical_valid,
        "gate": float(gamma.cpu()),
        "energy": float(ez_detached.cpu()),
        "r": int(r),
        "pr": float(pr.detach().cpu()) if pr is not None else None,
        "sequences": int(eligible.sum().detach().cpu()),
        "tokens": int(nr.detach().cpu()),
        "raw_loss": float(raw_pr.detach().cpu()),
    }
    return loss, info


def _topr_eigen_loss_fixed_basis(cov, beta, d, eps=1e-12):
    """Top-r 特征值平方误差；detach 特征基并注入固定基一阶梯度。

    直接对 ``eigvalsh`` 反传会在重复零/近零特征值处除以特征值差，可能产生
    NaN。这里前向取真实 top-r 特征值，反向使用
    ``G=(2/d) U_r diag(lambda_r-beta) U_r^T``。重根时 U_r 的选择任意，因此
    这是所选特征基下的次梯度，不是唯一或完整的特征向量旋转导数。
    """
    r = int(beta.numel())
    cov_detached = cov.detach().float()
    all_eigenvalues, eigenvectors = torch.linalg.eigh(cov_detached)
    finite = bool(torch.isfinite(all_eigenvalues).all().detach().cpu())
    trace = float(cov_detached.diagonal().sum().cpu())
    if not finite or not math.isfinite(trace) or trace <= eps:
        return None, {"trace": trace, "finite": finite}
    eigenvalues = all_eigenvalues.flip(0)[:r]
    eigenvectors = eigenvectors.flip(1)[:, :r]
    topr_trace = float(eigenvalues.sum().cpu())
    delta = eigenvalues - beta.to(device=cov.device, dtype=eigenvalues.dtype)
    actual = delta.square().sum() / float(d)
    # G 是 d(actual)/dΣ 的固定特征基表达式；全部量 detach，不构造 eigh 反向图。
    gram = eigenvectors @ torch.diag(delta) @ eigenvectors.t()
    grad_cov = (2.0 / float(d)) * gram
    linear = (cov * grad_cov.to(cov.dtype)).sum()
    # 前向值严格为 actual；去掉 linear 自身数值后，反向只保留上面的固定基梯度。
    loss = linear + (actual.to(cov.dtype) - linear.detach())
    return loss, {"trace": trace, "topr_trace": topr_trace, "finite": finite,
                  "lambda_min_topr": float(eigenvalues[-1].cpu())}


def anchor_spectral_interpolation_loss(z, anchor, valid=None, *, r_cap=16,
                                       eta=0.125, r99_fraction=0.99,
                                       min_anchor_energy=0.01,
                                       energy_low=0.01, energy_high=0.03,
                                       eps=1e-12):
    """C9.1–C9.4：逐序列 top-r 锚谱插值与共同 1/d 归一化。

    仅在 ``N>=2``、锚能量合格且 ``r_g>=2`` 的序列上计算。锚的 r99/β 与在线
    能量门均 detach；在线前 r 个特征值保留梯度。返回 ``(loss, info)``。

    这是 DEV 实验目标，不是完整矩阵谱接口或收敛证明。r99=1 时不强行提到 2；
    选中序列若在线零迹/非有限，整批谱项 invalid 并返回连接 z 的零。
    """
    if z.shape != anchor.shape:
        raise ValueError(f"C9 shape mismatch: {tuple(z.shape)} vs {tuple(anchor.shape)}")
    if int(r_cap) < 2:
        raise ValueError("C9 r_cap must be >= 2")
    if not (math.isfinite(eta) and 0.0 <= eta <= 1.0):
        raise ValueError("C9 eta must be finite in [0,1] for the first implementation")
    if not (0.0 < r99_fraction <= 1.0):
        raise ValueError("C9 r99_fraction must be in (0,1]")
    if not (math.isfinite(min_anchor_energy) and min_anchor_energy >= 0.0):
        raise ValueError("C9 min_anchor_energy must be finite and non-negative")
    if not (math.isfinite(energy_low) and math.isfinite(energy_high)
            and 0.0 < energy_low < energy_high):
        raise ValueError("C9 energy gate requires finite 0 < energy_low < energy_high")
    valid = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device) if valid is None else valid
    valid = valid.to(device=z.device, dtype=torch.bool)
    rz, counts, _ = _sequence_centered(z, valid)
    ra, _, _ = _sequence_centered(anchor.detach(), valid)
    B, L, d = z.shape
    n_cpu = counts.detach().cpu().tolist()
    observed_tokens = int(counts.sum().detach().cpu())
    zero = z.sum() * 0.0
    reasons = {
        "empty_valid": 0, "singleton": 0, "rank_cap_lt_2": 0,
        "anchor_zero_trace": 0, "anchor_low_energy": 0,
        "anchor_r99_lt_2": 0, "online_zero_trace": 0,
        "nonfinite": 0,
    }
    reason_tokens = {key: 0 for key in reasons}

    def mark(reason, n_tokens):
        reasons[reason] += 1
        reason_tokens[reason] += int(n_tokens)

    def top1_fraction_mean():
        return sum(top_fractions) / len(top_fractions) if top_fractions else None

    def reason_diagnostics(selected_tokens=0):
        excluded_tokens = max(0, observed_tokens - selected_tokens)
        return {
            "observed_tokens": observed_tokens,
            "excluded_tokens": excluded_tokens,
            "excluded_fraction": (
                excluded_tokens / observed_tokens if observed_tokens else 0.0),
            "eligible_fraction": (
                selected_tokens / observed_tokens if observed_tokens else 0.0),
            "reasons": dict(reasons),
            "reason_tokens": dict(reason_tokens),
            "anchor_r99_lt_2_top1_fraction_mean": top1_fraction_mean(),
        }

    selected = []
    r_values = []
    r99_values = []
    top_fractions = []
    alpha_values = []
    anchor_energies = []
    # 先在 no_grad 中确定所有序列的资格、r99 与 β；不能把选择逻辑接到在线图。
    with torch.no_grad():
        for g in range(B):
            n = int(n_cpu[g])
            if n == 0:
                mark("empty_valid", n)
                continue
            if n == 1:
                mark("singleton", n)
                continue
            rmax = min(d, n - 1)
            excluded = rmax < 2
            if rmax < 2:
                mark("rank_cap_lt_2", n)
            ag = ra[g]
            raw_a = ag.square().sum()
            ea = float((raw_a / (n * d)).cpu())
            if not math.isfinite(ea):
                mark("nonfinite", n)
                continue
            if float(raw_a.cpu()) <= eps or ea <= 0.0:
                mark("anchor_zero_trace", n)
                continue
            if ea < min_anchor_energy:
                mark("anchor_low_energy", n)
                excluded = True
            cov_a = moment_matmul(ag.t(), ag) / float(n)
            cov_a = (0.5 * (cov_a + cov_a.t())).float()
            ev_a = torch.linalg.eigvalsh(cov_a).clamp_min(0).flip(0).float()
            ta = float(ev_a.sum().cpu())
            if not math.isfinite(ta):
                mark("nonfinite", n)
                continue
            if ta <= eps:
                mark("anchor_zero_trace", n)
                continue
            cumulative = ev_a.cumsum(0)
            threshold = float(r99_fraction) * ta
            hits = (cumulative >= threshold).nonzero(as_tuple=False)
            r99 = int(hits[0, 0].cpu()) + 1 if hits.numel() else min(d, n - 1)
            if r99 < 2:
                mark("anchor_r99_lt_2", n)
                top_fraction = float(ev_a[0].cpu()) / ta
                top_fractions.append(top_fraction)
                excluded = True
            r = min(int(r_cap), r99, rmax)
            if r < 2:
                # rmax>=2 而 r<2 已由 r99<2 标记；RANK_CAP_LT_2 只表示
                # N_g=2/d=1 的可估计秩上限不足，不能把两个原因混成一个。
                excluded = True
            if excluded:
                continue
            lam_a = ev_a[:r]
            ta_r = float(lam_a.sum().cpu())
            if not math.isfinite(ta_r):
                mark("nonfinite", n)
                continue
            # 只有完整 T_a<=eps 才是 ANCHOR_ZERO_TRACE；T_{a,r} 较小或被
            # r99/低能量排除不能另记成零锚迹，也不在此重复判定。
            beta = (1.0 - eta) * lam_a + eta * (ta_r / r)
            selected.append((g, n, r, beta, ea, ta, r99))
            r_values.append(r)
            r99_values.append(r99)
            anchor_energies.append(ea)
            alpha_values.append(ta_r / r)
    if not selected:
        info = {
            "valid": False, "loss_valid": False, "sequences": 0, "tokens": 0,
            "r_mean": None, "r99_mean": None,
            "anchor_energy_mean": None, "online_energy_mean": None,
            **reason_diagnostics(),
        }
        return zero, info

    # 在线总能量门按选中序列 token 加权；E_z 与 γ 完全 detach。
    nr = sum(n for _, n, _, _, _, _, _ in selected)
    raw_z = sum(rz[g].detach().square().sum() for g, *_ in selected)
    ez = float((raw_z / (nr * d)).cpu())
    if not math.isfinite(ez):
        mark("nonfinite", nr)
        info = {"valid": False, "loss_valid": False, "sequences": len(selected),
                "tokens": nr, "r_mean": sum(r_values) / len(r_values),
                "r99_mean": sum(r99_values) / len(r99_values), "gate": 0.0,
                "anchor_energy_mean": sum(anchor_energies) / len(anchor_energies),
                "online_energy_mean": None, **reason_diagnostics(nr)}
        return zero, info
    gamma = min(1.0, max(0.0, (ez - energy_low) / (energy_high - energy_low)))
    gate_state = "off" if gamma == 0.0 else ("ready" if gamma == 1.0 else "partial")
    losses = []
    online_traces = []
    online_topr_traces = []
    numerical_valid = True
    if gamma <= 0.0:
        # 精确常数/近零能量时不做在线 eigh：谱项是零且没有可靠一阶谱方向。
        info = {
            "valid": True, "loss_valid": False, "gate": 0.0,
            "gate_state": "off", "energy": ez, "sequences": len(selected),
            "tokens": nr, "r_mean": sum(r_values) / len(r_values),
            "r_min": min(r_values), "r_max": max(r_values),
            "r99_mean": sum(r99_values) / len(r99_values),
            "anchor_energy_mean": sum(anchor_energies) / len(anchor_energies),
            "online_energy_mean": ez,
            "alpha_top_mean": sum(alpha_values) / len(alpha_values),
            "online_trace_min": None, "online_topr_trace_min": None,
            "raw_loss_d": None,
            **reason_diagnostics(nr),
        }
        return zero, info
    for g, n, r, beta, ea, ta, r99 in selected:
        zg = rz[g]
        cov_z = moment_matmul(zg.t(), zg) / float(n)
        cov_z = (0.5 * (cov_z + cov_z.t())).float()
        seq_loss, eig_info = _topr_eigen_loss_fixed_basis(cov_z, beta, d, eps)
        online_traces.append(eig_info["trace"])
        if "topr_trace" in eig_info:
            online_topr_traces.append(eig_info["topr_trace"])
        if seq_loss is None:
            numerical_valid = False
            mark("online_zero_trace" if eig_info["finite"] else "nonfinite", n)
            continue
        losses.append(seq_loss)
    if not numerical_valid:
        info = {"valid": False, "loss_valid": False, "sequences": len(selected),
                "tokens": nr, "r_mean": sum(r_values) / len(r_values),
                "r99_mean": sum(r99_values) / len(r99_values), "gate": gamma,
                "gate_state": gate_state,
                "anchor_energy_mean": sum(anchor_energies) / len(anchor_energies),
                "online_energy_mean": ez, "online_trace_min": min(online_traces),
                "online_topr_trace_min": (
                    min(online_topr_traces) if online_topr_traces else None),
                **reason_diagnostics(nr)}
        return zero, info

    token_weights = [n for _, n, *_ in selected]
    weighted = sum(w * loss for w, loss in zip(token_weights, losses)) / float(nr)
    loss = gamma * weighted
    info = {
        "valid": True,
        "loss_valid": bool(gamma > 0.0),
        "gate": gamma,
        "gate_state": gate_state,
        "energy": ez,
        "sequences": len(selected),
        "tokens": nr,
        "r_mean": sum(r_values) / len(r_values),
        "r_min": min(r_values), "r_max": max(r_values),
        "r99_mean": sum(r99_values) / len(r99_values),
        "anchor_energy_mean": sum(anchor_energies) / len(anchor_energies),
        "online_energy_mean": ez,
        "alpha_top_mean": sum(alpha_values) / len(alpha_values),
        "online_trace_min": min(online_traces),
        "online_topr_trace_min": min(online_topr_traces),
        "raw_loss_d": float(weighted.detach().cpu()),
        **reason_diagnostics(nr),
    }
    return loss, info


def weak_direction_floor_loss(z, valid=None, *, alpha=0.02, r_cap=16,
                              eps=1e-12):
    """C10.1–C10.6：逐序列第 2..r 个弱特征方向的单侧地板。

    ``h_alpha(lambda)=relu(alpha-lambda)^2/alpha``，top1 永不进入损失。
    仅 N>=3、r>=2、完整协方差迹为正且有限的序列激活；无合格序列返回
    连接 z 的精确零并标记 invalid。反向使用 detach 特征基的固定二次型
    surrogate，不包含特征向量旋转项，也不是完整 ordered-eigh 次微分。
    """
    if not (math.isfinite(alpha) and alpha > 0.0):
        raise ValueError("C10 alpha must be finite and > 0")
    if int(r_cap) < 2:
        raise ValueError("C10 r_cap must be >= 2")
    valid = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device) if valid is None else valid
    rz, counts, _ = _sequence_centered(z, valid)
    B, _, d = z.shape
    n_cpu = counts.detach().cpu().tolist()
    zero = z.sum() * 0.0
    reasons = {"empty_valid": 0, "singleton": 0, "rank_cap_lt_2": 0,
               "zero_trace": 0, "nonfinite": 0}
    reason_tokens = {key: 0 for key in reasons}

    def mark(reason, n_tokens):
        reasons[reason] += 1
        reason_tokens[reason] += int(n_tokens)

    selected = []
    with torch.no_grad():
        for g in range(B):
            n = int(n_cpu[g])
            if n == 0:
                mark("empty_valid", n)
                continue
            if n == 1:
                mark("singleton", n)
                continue
            rmax = min(d, n - 1)
            if rmax < 2:
                mark("rank_cap_lt_2", n)
                continue
            zg = rz[g]
            cov = moment_matmul(zg.t(), zg) / float(n)
            cov = (0.5 * (cov + cov.t())).float()
            trace = float(cov.diagonal().sum().cpu())
            if not math.isfinite(trace):
                mark("nonfinite", n)
                continue
            if trace <= eps:
                mark("zero_trace", n)
                continue
            r = min(int(r_cap), rmax)
            selected.append((g, n, r))

    base_info = {
        "reasons": reasons,
        "reason_tokens": reason_tokens,
        "observed_tokens": int(counts.sum().detach().cpu()),
    }
    if not selected:
        return zero, {"valid": False, "loss_valid": False, "sequences": 0,
                      "tokens": 0, "r_mean": 0.0, **base_info}

    losses = []
    stats = []
    for g, n, r in selected:
        zg = rz[g]
        cov = moment_matmul(zg.t(), zg) / float(n)
        cov = (0.5 * (cov + cov.t())).float()
        all_evals, evecs = torch.linalg.eigh(cov.detach())
        evals = all_evals.flip(0)[:r]
        evecs = evecs.flip(1)[:, :r]
        if not bool(torch.isfinite(evals).all().cpu()):
            mark("nonfinite", n)
            continue
        weak = evals[1:]
        delta = (float(alpha) - weak).clamp_min(0.0)
        actual = delta.square().sum() / (float(alpha) * float(r - 1))
        # d h/dλ = -2(α-λ)_+/α；仅第 2..r 个方向有梯度。
        grad_weak = -2.0 * delta / (float(alpha) * float(r - 1))
        grad_cov = (evecs[:, 1:] * grad_weak.unsqueeze(0)) @ evecs[:, 1:].t()
        linear = (cov * grad_cov.to(cov.dtype)).sum()
        seq_loss = linear + (actual.to(cov.dtype) - linear.detach())
        losses.append((n, seq_loss))
        stats.append({
            "r": r, "trace": float(evals.sum().cpu()),
            "weak_mean": float(weak.mean().cpu()),
            "weak_min": float(weak.min().cpu()),
            "active_directions": int((weak < float(alpha)).sum().cpu()),
        })

    if not losses:
        info = {"valid": False, "loss_valid": False, "sequences": 0,
                "tokens": 0, "r_mean": 0.0, **base_info}
        return zero, info

    nr = sum(n for n, _ in losses)
    loss = sum(n * seq_loss for n, seq_loss in losses) / float(nr)
    info = {
        "valid": True,
        "loss_valid": True,
        "sequences": len(losses),
        "tokens": nr,
        "r_mean": sum(s["r"] for s in stats) / len(stats),
        "weak_mean": sum(s["weak_mean"] for s in stats) / len(stats),
        "weak_min": min(s["weak_min"] for s in stats),
        "active_directions": sum(s["active_directions"] for s in stats),
        "raw_loss": float(loss.detach().cpu()),
        **base_info,
    }
    return loss, info


def encode_with_frontend_capture(encoder, x, block_index=None, **kwargs):
    """Run unchanged encoder and capture optional block output and final norm.

    C11 and C16 can share one clean forward. Hooks are removed in ``finally``;
    captured hidden states do not create a decoder/reader content bypass.
    """
    blocks = getattr(getattr(encoder, "frontend", None), "blocks", None)
    if block_index is not None and blocks is None:
        raise ValueError("C11 requires encoder.frontend.blocks")
    k = int(block_index) if block_index is not None else None
    if k is not None and (k < 0 or k >= len(blocks)):
        raise ValueError(f"C11 block {k} outside [0,{len(blocks) - 1}]")
    store = {}

    handles = []
    if k is not None:
        def capture_block(_module, _inputs, output):
            store["block"] = output
        handles.append(blocks[k].register_forward_hook(capture_block))
    norm = getattr(getattr(encoder, "frontend", None), "norm", None)
    if norm is None:
        raise ValueError("C16 requires encoder.frontend.norm")

    def capture_norm(_module, _inputs, output):
        store["norm"] = output

    handles.append(norm.register_forward_hook(capture_norm))
    try:
        z, valid = encoder(x, **kwargs)
    finally:
        for handle in handles:
            handle.remove()
    if "norm" not in store:
        raise RuntimeError("C16 frontend norm did not execute")
    if k is not None and "block" not in store:
        raise RuntimeError(f"C11 block {k} did not execute")
    return z, valid, store.get("block"), store["norm"]


def cross_mask_ratio(step, total_steps, start, end):
    """交叉掩码递进（§3.4）：ρ_mask(t)=min(end, start+(end-start)·t/T)。"""
    if step is None or total_steps is None:
        return 0.5 * (start + end)
    t = step / max(1, total_steps)
    return min(end, start + (end - start) * t)


def pac_anchor_prob(step, total_steps, cfg):
    """PAC 锚模态采样概率（§3.4 式 21）：p_anchor(t)=p_inf+(p_0-p_inf)·σ(-(t-t0)/τ)。

    单一事实源（train.py 日志与 losses.py 课程门控共用）：t<t0 时锚概率≈p0
    （先由锚模态定 Z），t→1 时降到 pinf=1/K（两模态均衡）。
    """
    t = step / max(1, total_steps)
    p0, pinf, tau, t0 = cfg.pac_anchor_p0, cfg.pac_anchor_pinf, cfg.pac_tau, cfg.pac_t0
    return pinf + (p0 - pinf) * float(torch.sigmoid(torch.tensor(-(t - t0) / tau)))


def curriculum_stage(step, total_steps, cfg, drift=None, mbar_delta=None):
    """§3.4.2 阶段标签：S1 写/建 Z → S2 过渡 → S3 推理/Ψ 改端。

    S4（生成/Flow）是主训练结束后独立的 train_flow_stage，不在此主预训阶段内。
    S2 原为「压/ρ」阶段，压缩子系统已移除（见 math.md §2.6 标注），且 score_anchor
    激活已解耦到独立参数 score_anchor_start（默认 0.0 全程开启），故 S2 当前无独立
    训练内容，仅保留为课程阶段标签向后兼容；S3 的 Ψ 有条件非 Cauchy 推论，
    Flow 仅有目标漂移传递，完整课程链的必要性未形式化，ρ 实例已随压缩移除。
    curriculum_enabled=False 时返回 "off"（旁路，等价旧行为）；缺步数信息时按后期处理。

    S1→S3 边界：curriculum_dynamic_gating=True 时按指标推进（math.md §3.4.2 指标
    动态门控 / Lean CurriculumDynamicGating）：drift<ε 提前进 S3，否则待到
    max_s1_frac 强制推进（前进性，不卡死）；drift=None（前 w 步）仅表示不满足提前
    推进的平稳条件，不影响 t≥max_s1_frac 的强制回退。
    =False 时逐字等价旧固定比例（t 与 curriculum_s3_start 比较）。
    合成门控：curriculum_use_mbar_delta=True 时把 M̄ 尺度漂移 Δ（|Δ|<δ）合取进平稳
    判据（Lean combined_stricter_than_base 已证合成更严=只延迟、不误推进），=False 时不影响。
    """
    if not cfg.curriculum_enabled:
        return "off"
    if step is None or total_steps is None:
        return "S3"
    t = step / max(1, total_steps)
    if getattr(cfg, "curriculum_dynamic_gating", False):
        stationary = (drift is not None) and (drift < cfg.curriculum_eps)
        if getattr(cfg, "curriculum_use_mbar_delta", False):
            # 合成门控（math.md §3.4.2）：|Δ|<δ 合取；mbar_delta=None（M̄ 慢 EMA 未就绪）
            # 视为未满足（保守，保持不误推进），max_s1_frac 回退仍强制前进。
            stationary = stationary and (mbar_delta is not None and abs(mbar_delta) < cfg.curriculum_mbar_delta_eps)
        advanced_s3 = stationary or (t >= cfg.curriculum_max_s1_frac)
        if advanced_s3:
            return "S3"
        if t < cfg.curriculum_s1_end:
            return "S1"
        return "S2"  # S2 空标签：已过 s1_end 但尚未满足 S3 推进条件
    if t < cfg.curriculum_s1_end:
        return "S1"
    if t < cfg.curriculum_s3_start:
        return "S2"
    return "S3"


def curriculum_gates(step, total_steps, cfg, drift=None, mbar_delta=None):
    """§3.4.2 平稳性门控：返回各损失项的门控系数（curriculum_enabled=False 时全 1.0）。

    drift 为目标表征质心的跨步漂移 ‖EMA(Z_tgt,t)−EMA(Z_tgt,t−w)‖（math.md §3.4.2
    指标动态门控）；curriculum_dynamic_gating=True 时用于判 S3 推进（Lean
    CurriculumDynamicGating 已证「不误推进 / 必前进 / 充要刻画」三条安全性质），
    =False 时忽略 drift，逐字走旧固定比例。
  合成门控：curriculum_use_mbar_delta=True 时把 M̄ 尺度漂移 Δ（|Δ|<δ）合取进平稳
  判据（Lean combined_stricter_than_base 已证只延迟、不误推进），=False 时不影响。

    数学边界：Curriculum.lean 只在固定系数、逐步漂移下界和精确追踪等条件下证明
    非 Cauchy；完整四阶段链、一般非平稳的必要性及“平稳充分”均未证。门控规则本身的
    不误提前/回退前进性由 CurriculumDynamicGating.lean 证明，阈值仍是设计断言。
      - flow：flow_in_pretrain=False 时主预训不计 flow（课程工程选择，不是 Lean 推论）；
      - psi_change（L_consist/L_gen）：before_s3 时为 0，是保守调度而非收敛定理；
      - psi_read（readout/stop）：S1/S2 低权重 curriculum_psi_read_scale（学拟合 Z 的头，薄接口先接入）；
      - psi_reg（var/h_var/h_cov）：S1/S2 权重 curriculum_psi_reg_scale（纯正则、固定阈值、目标不漂移，无需薄接入）；
      - anchor/new：PAC p_anchor 缩放锚/新模态损失权重（损失权重门控近似单模态投喂，见 §3.4.2 的调度边界）。
    """
    if not cfg.curriculum_enabled:
        return dict(flow=1.0, psi_read=1.0, psi_reg=1.0, psi_change=1.0,
                    anchor=1.0, new=1.0, score_anchor=1.0)
    if step is None or total_steps is None:
        t = 1.0  # 评估/缺步数：按已收敛处理，不门控
    else:
        t = step / max(1, total_steps)
    flow_gate = 1.0 if cfg.flow_in_pretrain else 0.0
    # —— S3 推进判据（math.md §3.4.2 指标动态门控；Lean CurriculumDynamicGating）——
    # dynamic_gating=False ⇒ 逐字等价旧固定比例（t 与 curriculum_s3_start 比较）；
    # True ⇒ before_s3 = (not stationary) ∧ (t < max_s1_frac)：drift<ε 提前进 S3，
    # 否则最多待到 max_s1_frac 强制推进。drift=None 只关闭提前推进，不阻止回退；
    # 评估走 t=1.0 分支已 ≥max_s1_frac 故 before_s3=False。
    if getattr(cfg, "curriculum_dynamic_gating", False):
        stationary = (drift is not None) and (drift < cfg.curriculum_eps)
        if getattr(cfg, "curriculum_use_mbar_delta", False):
            # 合成门控（math.md §3.4.2）：|Δ|<δ 合取（Lean combined_stricter_than_base）；
            # mbar_delta=None（M̄ 未就绪）视为未满足，max_s1_frac 回退仍强制前进。
            stationary = stationary and (mbar_delta is not None and abs(mbar_delta) < cfg.curriculum_mbar_delta_eps)
        before_s3 = (not stationary) and (t < cfg.curriculum_max_s1_frac)
    else:
        before_s3 = t < cfg.curriculum_s3_start
    psi_read = cfg.curriculum_psi_read_scale if before_s3 else 1.0
    psi_reg = cfg.curriculum_psi_reg_scale if before_s3 else 1.0
    psi_change = 0.0 if before_s3 else cfg.curriculum_psi_change_scale
    # score_anchor（EBReg encoder 反塌缩：‖z+(1+σ²)s‖²，理想高斯零点 c=1）的激活时机由独立参数
    # score_anchor_start 控制（默认 0.0=全程开启），与课程阶段解耦。实测依据（无 ρ 状态下扫描）：
    # 全程开启未加剧塌缩，反而 z_std 更高、readout_cos 更低——score 头虽零初始化，s 几步内学到
    # 非零值，"拉向 0"窗口极短，被 var 正则抵消。
    score_anchor_gate = 0.0 if t < cfg.score_anchor_start else 1.0
    if cfg.pac_enabled:
        if step is None or total_steps is None:
            p = cfg.pac_anchor_pinf
        else:
            p = pac_anchor_prob(step, total_steps, cfg)
        # 期望梯度：锚模态项 ×p、新模态项 ×(1-p)；p→1 时新模态梯度消失（先定 Z），p→0.5 时均衡。
        anchor_gate, new_gate = p, 1.0 - p
    else:
        anchor_gate = new_gate = 1.0
    return dict(flow=flow_gate, psi_read=psi_read, psi_reg=psi_reg, psi_change=psi_change,
                anchor=anchor_gate, new=new_gate, score_anchor=score_anchor_gate)


def psi_losses(model, img_z, txt_z, img_ctx, txt_ctx, img_tgt, txt_tgt,
               img_valid=None, txt_valid=None):
    """PSCO 算子（§3.7.3 + §3.7）的逐有效 token 损失。

    ``star=Ψ(z, valid)``；readout/stop/consist 只在有效位置求均值，psi 输出与
    ``infer_h`` 的 M̄ 观测也只展平有效行。``first_step_disp`` 接收同一 valid。
    全 pad/空集合上的逐项损失与矩正则均为有限零；历史窗口非空时，空当前批次
    不会被误当成新的非空观测，n=0 的占位矩由调用门控屏蔽。
    """
    out = {}
    img_star = model.psi_layer(img_z, valid=img_valid)
    txt_star = model.psi_layer(txt_z, valid=txt_valid)
    out["readout_i"] = masked_mse(model.psi_layer.readout(img_star), img_z, img_valid)
    out["readout_t"] = masked_mse(model.psi_layer.readout(txt_star), txt_z, txt_valid)
    use_hist_psi = bool(getattr(model.cfg, "psi_var_ac_buffer", True))
    n_psi_i, _, C_psi_i, _, _, _ = observe_valid_rows(
        model, "image", "psi", img_star, img_valid, use_history=use_hist_psi)
    n_psi_t, _, C_psi_t, _, _, _ = observe_valid_rows(
        model, "text", "psi", txt_star, txt_valid, use_history=use_hist_psi)
    out["var_i"] = var_from_moments(n_psi_i, C_psi_i) * (n_psi_i > 0).to(C_psi_i.dtype)
    out["var_t"] = var_from_moments(n_psi_t, C_psi_t) * (n_psi_t > 0).to(C_psi_t.dtype)
    out["stop_i"] = masked_mse(img_star, img_z, img_valid)
    out["stop_t"] = masked_mse(txt_star, txt_z, txt_valid)

    h_i = model.psi_layer.infer_h(img_z, pad_mask=img_valid)
    h_t = model.psi_layer.infer_h(txt_z, pad_mask=txt_valid)
    use_hist = bool(getattr(model.cfg, "psi_h_ac_buffer", True))
    n_h_i, _, C_h_i, _, _, _ = observe_valid_rows(
        model, "image", "h", h_i, img_valid, use_history=use_hist)
    n_h_t, _, C_h_t, _, _, _ = observe_valid_rows(
        model, "text", "h", h_t, txt_valid, use_history=use_hist)
    out["h_var_i"] = var_from_moments(n_h_i, C_h_i) * (n_h_i > 0).to(C_h_i.dtype)
    out["h_var_t"] = var_from_moments(n_h_t, C_h_t) * (n_h_t > 0).to(C_h_t.dtype)
    out["h_cov_i"] = cov_from_moments(n_h_i, C_h_i) * (n_h_i > 0).to(C_h_i.dtype)
    out["h_cov_t"] = cov_from_moments(n_h_t, C_h_t) * (n_h_t > 0).to(C_h_t.dtype)

    img_ctx_star = model.psi_layer(img_ctx, valid=img_valid)
    txt_ctx_star = model.psi_layer(txt_ctx, valid=txt_valid)
    out["consist_i"] = masked_mse(img_ctx_star, img_tgt, img_valid)
    out["consist_t"] = masked_mse(txt_ctx_star, txt_tgt, txt_valid)
    disp_i = model.psi_layer.first_step_disp(img_ctx, valid=img_valid)
    disp_t = model.psi_layer.first_step_disp(txt_ctx, valid=txt_valid)
    has_i = (img_valid.any() if img_valid is not None
             else torch.ones((), device=img_z.device, dtype=torch.bool))
    has_t = (txt_valid.any() if txt_valid is not None
             else torch.ones((), device=txt_z.device, dtype=torch.bool))
    out["nontriv_i"] = F.relu(model.cfg.psi_nontriv_eps - disp_i) * has_i.to(disp_i.dtype)
    out["nontriv_t"] = F.relu(model.cfg.psi_nontriv_eps - disp_t) * has_t.to(disp_t.dtype)
    out["img_ctx_star"] = img_ctx_star
    out["txt_ctx_star"] = txt_ctx_star
    return out


def ddp_world_size():
    """当前 DDP world size；非分布式返回 1。"""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_world_size()
    return 1


def maybe_autocast(device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def covariance_rank_diagnostics(n, C):
    """仅用于监控的协方差谱几何：top1 能量占比与归一化参与比。

    使用与谱势相同的总体协方差 ``Σ=C/n``。设特征值 λ_j≥0、T=Σλ_j，则
    ``top1=max λ_j/T``、``PR=T²/Σλ_j²``；返回 ``PR/d``，便于跨维度比较。
    T=0 时返回 NaN 哨兵，由 ``covariance_rank_evidence`` 判为 INVALID；
    不得把零迹时的 PR=0 当成健康。``n`` 必须一并记录：n≪d 时经验协方差
    秩至多 n−1，低 PR 可能主要来自样本不足，不能单独作为编码器坍塌证据。
    """
    d = C.size(-1)
    cov = C.detach().float() / n.detach().float().clamp_min(1.0)
    cov = 0.5 * (cov + cov.t())
    total = cov.diagonal().sum().clamp_min(0.0)
    if float(total.cpu()) <= torch.finfo(cov.dtype).tiny:
        nan = total * float("nan")
        return nan, nan
    # PR = tr(Σ)² / ||Σ||_F² 对对称 PSD 协方差等于 (Σλ)²/Σλ²，无需求全部特征值。
    frob_sq = cov.square().sum().clamp_min(torch.finfo(cov.dtype).tiny)
    pr_frac = (total.square() / frob_sq) / float(d)
    largest = torch.linalg.eigvalsh(cov)[-1].clamp_min(0.0)
    top1 = largest / total
    return top1, pr_frac


def _fp32_gram(a, b):
    """Gram matmul with autocast disabled; preserve explicit float64 tests."""
    ctx = (torch.autocast(device_type="cuda", enabled=False)
           if a.is_cuda else nullcontext())
    with ctx:
        return a @ b


def token_within_between(tokens, valid_mask=None, eps=1e-8):
    """按样本序列分解未缩放 token 离差：C_total=C_within+C_between。

    tokens: [B,L,d]；valid_mask: [B,L]，True=有效 token（图像可省略）。
    返回 dict，其中 n=有效 token 数、g=非空序列数、Cw、Cb、counts、means。
    全 pad 空序列被剔除；B=1 时 Cb=0，但 Cw 仍可非零。
    """
    if tokens.ndim != 3:
        raise ValueError(f"tokens 必须为 [B,L,d]，得到 {tuple(tokens.shape)}")
    b, length, d = tokens.shape
    if valid_mask is None:
        valid_mask = torch.ones(b, length, dtype=torch.bool, device=tokens.device)
    valid_mask = valid_mask.to(device=tokens.device, dtype=torch.bool)
    counts = valid_mask.sum(dim=1)
    nonempty = counts > 0
    if not bool(nonempty.all()):
        tokens = tokens[nonempty]
        valid_mask = valid_mask[nonempty]
        counts = counts[nonempty]
    if tokens.size(0) == 0:
        zero = tokens.sum() * 0.0
        return {"n": 0, "g": 0, "Cw": tokens.new_zeros(d, d),
                "Cb": tokens.new_zeros(d, d), "counts": counts,
                "means": tokens.new_zeros(0, d), "global_mean": tokens.new_zeros(d)}
    # 与 M̄ aggregate 一致：bf16/fp16 token 先转 fp32，避免逐序列均值与 Gram
    # 在低精度下产生不可忽略的 C≠W+B 误差；float64 数值测试保留精度。
    xf = tokens if tokens.dtype == torch.float64 else tokens.float()
    # C119: training runs inside CUDA bf16 autocast, which would otherwise
    # execute these fp32 Gram matmuls in bf16 and return bf16 Cw/Cb.
    with moment_autocast_disabled(tokens.device):
        mask = valid_mask.unsqueeze(-1).to(xf.dtype)
        counts_f = counts.to(xf.dtype)
        means = (xf * mask).sum(dim=1) / counts_f.clamp_min(1.0).unsqueeze(-1)
        centered = (xf - means.unsqueeze(1)) * mask
        Cw = _fp32_gram(centered.reshape(-1, d).t(),
                        centered.reshape(-1, d))
        n_total = counts.sum()
        global_mean = ((means * counts_f.unsqueeze(-1)).sum(dim=0)
                       / counts_f.sum().clamp_min(1.0))
        delta = means - global_mean
        weighted_delta = delta * counts_f.unsqueeze(-1)
        Cb = _fp32_gram(weighted_delta.t(), delta)
    return {"n": int(n_total.detach().cpu()), "g": int(tokens.size(0)),
            "Cw": Cw, "Cb": Cb, "counts": counts,
            "means": means, "global_mean": global_mean}


def position_centered_diagnostics(tokens, valid, state=None, differentiable=False):
    """按内容序号 q 跨样本累积的位置内离差（rank-local、step window）。

    对每个 q 维护 n_q、均值 μ_q 和未缩放 Gram W_q。新块先与历史 detach 状态
    做 Chan 合并，再计算聚合 ``W=Σ_q W_q``。返回总有效 token 数 N、至少两个
    观测的位置数 L2、非空位置数 Q、残差自由度 ν=N-Q、W 以及总离差迹。

    默认 ``differentiable=False``，仅供只读诊断；实验损失显式传 True 时，
    历史仍 detach，当前块 W_B 与均值差项保留梯度。状态始终保存 detach 摘要，
    不是 M̄ checkpoint 状态，不做 DDP 归并；调用方每步重置 state。
    严格 B=1,g=1 时所有 n_q≤1、W=0、ν=0，必须标为证据不足而非健康。
    """
    if tokens.ndim != 3:
        raise ValueError(f"tokens 必须为 [B,L,d]，得到 {tuple(tokens.shape)}")
    b, length, d = tokens.shape
    if valid is None:
        valid = torch.ones(b, length, dtype=torch.bool, device=tokens.device)
    valid = valid.to(device=tokens.device, dtype=torch.bool)
    q = content_position_ids(valid)
    if tokens.dtype == torch.float64:
        xf = tokens if differentiable else tokens.detach()
    else:
        xf = tokens.float() if differentiable else tokens.detach().float()
    if state is None:
        state = {}
    n_old = state.get("n")
    mu_old = state.get("mu")
    W_old = state.get("W")
    if n_old is None:
        n_old = torch.zeros(length, device=tokens.device, dtype=torch.float32)
        mu_old = torch.zeros(length, d, device=tokens.device, dtype=xf.dtype)
        W_old = torch.zeros(d, d, device=tokens.device, dtype=xf.dtype)
        sum_sq_old = xf.new_zeros(())
    else:
        # 历史 microbatch 是常量；即使上一次调用来自可微损失也不保留计算图。
        n_old = n_old.detach()
        mu_old = mu_old.detach()
        W_old = W_old.detach()
        sum_sq_old = state["sum_sq"].detach()

    # 先在当前 microbatch 内按 q 精确聚合；q 是内容序号，不是物理下标。
    n_new = torch.zeros(length, device=tokens.device, dtype=torch.float32)
    n_new.scatter_add_(0, q.reshape(-1), valid.reshape(-1).to(torch.float32))
    with moment_autocast_disabled(xf.device):
        mask_f = valid.unsqueeze(-1).to(xf.dtype)
        sums = torch.zeros(length, d, device=tokens.device, dtype=xf.dtype)
        sums.index_add_(0, q.reshape(-1), (xf * mask_f).reshape(-1, d))
        mu_new = sums / n_new.clamp_min(1.0).unsqueeze(-1)
        centered = (xf - mu_new[q]) * mask_f
        rows = centered.reshape(-1, d)
        W_new = moment_matmul(rows.t(), rows)

        # 不同 microbatch 的物理长度可能不同；缺失的内容槽按零计数补齐。
        common_len = max(int(n_old.numel()), length)
        if n_old.numel() < common_len:
            pad = common_len - n_old.numel()
            n_old = F.pad(n_old, (0, pad))
            mu_old = F.pad(mu_old, (0, 0, 0, pad))
        if n_new.numel() < common_len:
            pad = common_len - n_new.numel()
            n_new = F.pad(n_new, (0, pad))
            mu_new = F.pad(mu_new, (0, 0, 0, pad))

        n_total = n_old + n_new
        denom = n_total.clamp_min(1.0)
        mu_total = (n_old.unsqueeze(-1) * mu_old
                    + n_new.unsqueeze(-1) * mu_new) / denom.unsqueeze(-1)
        delta = mu_old - mu_new
        cross = torch.einsum(
            "q,qi,qj->ij", n_old * n_new / denom, delta, delta)
        W_total = W_old + W_new + cross
        sum_sq_total = sum_sq_old + (xf * mask_f).square().sum()
    # 状态不持有跨 microbatch 的 autograd 图；当前调用的 W_total 仍可微。
    state.update(n=n_total.detach(), mu=mu_total.detach(),
                 W=W_total.detach(), sum_sq=sum_sq_total.detach())
    # 同一 rank-local 样本集的总离差迹：tr(C_total)=Σ‖z‖²−N‖μ_global‖²。
    # 不能直接用可能已跨 rank 合并的 M̄ C 作分母。
    n_value = n_total.sum()
    mu_global = (n_total.unsqueeze(-1) * mu_total).sum(dim=0) / n_value.clamp_min(1.0)
    total_trace = sum_sq_total - n_value * mu_global.square().sum()

    active = n_total >= 2
    n_positions = int(active.sum().item())
    q_nonempty = int((n_total > 0).sum().item())
    nu = int((n_total - 1.0).clamp_min(0.0).sum().item())
    d = int(W_total.size(0))
    r_pooled = min(d, nu)
    r_q = min(d, int(torch.clamp(
        n_total - 1.0, min=0.0, max=float(d)).sum().item()))
    n = float(n_value.item())
    return {
        "n": n,
        "q": q_nonempty,
        "nu": nu,
        "l2": n_positions,
        "r": r_q,
        "r_pooled": r_pooled,
        "W": W_total,
        "n_tensor": n_value.detach(),
        "nu_tensor": n_value.new_tensor(float(nu)),
        "total_trace": total_trace,
        "state": state,
        "active_n": n_total[active],
        "mu": mu_total[active],
    }


def grouped_spectral_shape_loss(
        W, *, n, a, d, nu, r_goal=4, eps_t=1e-12,
        pr_weight=1.0, energy_weight=0.0, tau_w=1.0, std_eps=1e-6,
        use_energy_gate=False, q0=0.1, q1=0.5):
    """DEV §2.2.11.9：分组 W/N 上的固定目标 PR 铰链与可选逐维能量。

    ``W`` 是同一 rank-local 样本并集的未缩放 pooled 离差 Gram；``n,a,nu``
    必须来自同一分组，``nu=n-a``。PR 与能量分别由 ``energy_weight`` 控制：
    PR 始终计算（若调用方启用），能量只在 ``energy_weight>0`` 时计算。
    返回的 ``loss`` 已包含 ``energy_weight`` 与 detach 的 PR 能量门控系数，
    但不包含外部模态权重、PAC、Adapt-M5 或 DDP world size。

    旁路优先级：NON_FINITE → INSUFFICIENT_DF(nu<2) → INVALID_ZERO_TRACE →
    TARGET_UNREACHABLE。目标不可达时仅 PR 为零；nu>=2 的能量仍可计算。
    精确秩 1 时 PR 值为正，但当前 token 收缩梯度为零；本函数不声称能破秩 1。
    """
    r_goal = int(r_goal)
    eps_t = float(eps_t)
    tau_w = float(tau_w)
    std_eps = float(std_eps)
    q0 = float(q0)
    q1 = float(q1)
    if r_goal < 2:
        raise ValueError("token_group_pr_r_goal 必须 >= 2")
    if not math.isfinite(eps_t) or eps_t < 0.0:
        raise ValueError("token_group_pr_eps 必须有限且非负")
    if not math.isfinite(tau_w) or tau_w <= 0.0:
        raise ValueError("token_group_energy_tau 必须为正有限数")
    if not math.isfinite(std_eps) or std_eps < 0.0:
        raise ValueError("token_group_energy_std_eps 必须有限且非负")
    if not (math.isfinite(q0) and math.isfinite(q1) and 0.0 <= q0 < q1 <= 1.0):
        raise ValueError("能量覆盖门要求 0 <= q0 < q1 <= 1")
    n = int(n)
    a = int(a)
    nu = int(nu)
    d = int(d)
    if tuple(W.shape) != (d, d):
        raise ValueError(f"W 形状必须为 ({d},{d})，得到 {tuple(W.shape)}")
    if not bool(torch.isfinite(W).all()):
        # W 含 NaN 时不能用 W.sum()*0 构造“零”，否则仍会传播 NaN。
        zero = W.new_zeros(())
        info = {"reason": "NON_FINITE", "valid": False, "pr_active": False,
                "pr": None, "t": None, "q_sigma": None, "gate": 0.0,
                "energy": None, "r_max": min(d, max(nu, 0)), "h": None,
                "pr_term": zero, "energy_term": zero,
                "pr_raw": zero, "energy_raw": zero}
        return zero, info
    if n <= 0 or a <= 0 or nu < 2 or n - a != nu:
        # 没有合法的当前 pooled 组内方向；能量也不制造虚假的 token 梯度。
        zero = W.sum() * 0.0
        info = {"reason": "INSUFFICIENT_DF", "valid": False, "pr_active": False,
                "pr": None, "t": None, "q_sigma": None, "gate": 0.0,
                "energy": None, "r_max": min(d, max(nu, 0)), "h": None,
                "pr_term": zero, "energy_term": zero,
                "pr_raw": zero, "energy_raw": zero}
        return zero, info

    # 生产 bf16/fp16 提升到 fp32；float64 数值测试保留高精度，不暗中降精度。
    Wf = W if W.dtype == torch.float64 else W.float()
    Sigma = Wf / float(n)
    T = Sigma.diagonal().sum()
    S = Sigma.square().sum()
    r_max = min(d, nu)
    info = {"reason": "", "valid": True, "pr_active": False,
            "pr": None, "t": T.detach(), "q_sigma": None,
            "gate": 1.0, "energy": None, "r_max": r_max, "h": None}

    energy = Wf.new_zeros(())
    q_sigma = None
    if float(energy_weight) > 0.0:
        # max 只处理浮点负对角；精确 PSD 的零对角边界没有唯一经典导数，
        # 但对应组内残差为零。epsilon 同时给门控一个非零的数值底噪。
        diag = Wf.diagonal() / float(n)
        sigma = (diag.clamp_min(0.0) + std_eps).sqrt()
        energy = (tau_w - sigma).clamp_min(0.0).mean()
        q_sigma = (sigma / tau_w).clamp_max(1.0).mean().detach()
        info["energy"] = energy.detach()
        info["q_sigma"] = q_sigma

    pr_loss = Wf.new_zeros(())
    T_value = float(T.detach().cpu())
    if T_value <= eps_t:
        info.update(reason="INVALID_ZERO_TRACE", valid=False)
    elif r_max < r_goal:
        info.update(reason="TARGET_UNREACHABLE", valid=False)
    else:
        c = S / (T * T)
        h = (c - 1.0 / float(r_goal)).clamp_min(0.0)
        pr_loss = h * h
        pr = T * T / S.clamp_min(torch.finfo(S.dtype).tiny)
        info.update(reason="ACTIVE_CAPACITY", pr_active=True,
                    pr=pr.detach(), h=h.detach())

    gate = 1.0
    if use_energy_gate:
        if q_sigma is None:
            with torch.no_grad():
                sigma = (Wf.diagonal() / float(n)).clamp_min(0.0).add(std_eps).sqrt()
                q_sigma = (sigma / tau_w).clamp_max(1.0).mean()
                info["q_sigma"] = q_sigma.detach()
        gate = ((q_sigma - q0) / (q1 - q0)).clamp(0.0, 1.0).detach()
    info["gate"] = gate.detach() if torch.is_tensor(gate) else gate
    pr_term = float(pr_weight) * gate * pr_loss
    energy_term = float(energy_weight) * energy
    total = pr_term + energy_term
    if not bool(torch.isfinite(total).all()):
        zero = W.new_zeros(())
        info.update(reason="NON_FINITE", valid=False, pr_active=False,
                    pr_term=zero, energy_term=zero,
                    pr_raw=zero, energy_raw=zero)
        return zero, info
    info["pr_term"] = pr_term
    info["energy_term"] = energy_term
    info["pr_raw"] = gate * pr_loss
    info["energy_raw"] = energy
    return total, info


def _rbf_median_bandwidth(x, explicit_sigma=0.0):
    """detach 的非零两两距离中位数；无可用距离时返回 1。"""
    if explicit_sigma and explicit_sigma > 0:
        return float(explicit_sigma)
    with torch.no_grad():
        dist = torch.cdist(x.detach().float(), x.detach().float()).square()
        off = ~torch.eye(x.size(0), dtype=torch.bool, device=x.device)
        values = dist[off & (dist > 1e-12)]
        sigma2 = values.median() if values.numel() else x.new_tensor(1.0)
        return float(sigma2.clamp_min(1e-6))


def native_pool_cosine_from_pooled(pool_i, pool_t, teacher_i, teacher_t,
                                   projector_i, projector_t, valid, eps=1e-12):
    """C42 的读出解耦版（§2.2.28 item 6-7）：`pool_i/pool_t` 是已计算的 `[B,d]`
    样本读出（`sample_pooled` 的 masked mean 或 attention 池化），`valid` 是
    `[B]` 配对有效位。这样同一个读出既服务对比也能接稠密教师方向，attention
    query 才可能从逐样本教师目标获得非零梯度。
    """
    if projector_i is None or projector_t is None:
        zero = pool_i.sum() * 0.0 + pool_t.sum() * 0.0
        return zero, {"valid": False, "image_cos": None, "text_cos": None}
    pred_i = projector_i(pool_i.float())
    pred_t = projector_t(pool_t.float())
    teacher_i = teacher_i.detach().float()
    teacher_t = teacher_t.detach().float()
    cos_i = F.cosine_similarity(pred_i, teacher_i, dim=-1, eps=eps)
    cos_t = F.cosine_similarity(pred_t, teacher_t, dim=-1, eps=eps)
    valid = valid.to(device=pool_i.device, dtype=torch.bool)
    if bool(valid.any()):
        loss_i = (1.0 - cos_i[valid]).mean()
        loss_t = (1.0 - cos_t[valid]).mean()
        loss = 0.5 * (loss_i + loss_t)
        info = {
            "valid": True,
            "image_cos": float(cos_i[valid].mean().detach()),
            "text_cos": float(cos_t[valid].mean().detach()),
        }
    else:
        loss = (pred_i.sum() + pred_t.sum()) * 0.0
        info = {"valid": False, "image_cos": None, "text_cos": None}
    return loss, info


def native_pool_cosine_loss(z_i, valid_i, z_t, valid_t, teacher_i, teacher_t,
                            projector_i, projector_t, eps=1e-12):
    """C42：逐样本、逐模态的原生 pooler 方向保持（DEV §2.2.16-c42）。

    学生输入为共同 Z 的有效 token masked mean；教师已 stop-gradient。B=1 有定义，
    不使用 batch other、协方差或跨样本统计。返回未乘权重的图像/文本均值之和的一半。
    """
    if projector_i is None or projector_t is None:
        zero = z_i.sum() * 0.0
        return zero, {"valid": False, "image_cos": None, "text_cos": None}
    pool_i = masked_token_mean(z_i, valid_i)
    pool_t = masked_token_mean(z_t, valid_t)
    return native_pool_cosine_from_pooled(
        pool_i, pool_t, teacher_i, teacher_t, projector_i, projector_t,
        valid_i.any(dim=1) & valid_t.any(dim=1), eps=eps)


def native_token_cosine_loss(z_i, valid_i, z_t, valid_t, teacher_i, teacher_t,
                            projector_i, projector_t, eps=1e-12):
    """C46：逐有效 token 的同模态原生 hidden 方向保持。

    每模态先对有效行求均值，再固定做 0.5(L_I+L_T)；空模态返回连接投影的零，
    但不重新归一化总项。教师必须已 detach，位置对应仅为同序列索引。
    """
    terms = []
    infos = {}
    for mod, z, valid, teacher, projector in (
            ("image", z_i, valid_i, teacher_i, projector_i),
            ("text", z_t, valid_t, teacher_t, projector_t)):
        rows = valid.to(dtype=torch.bool)
        if bool(rows.any()):
            pred = projector(z.float())
            target = teacher.detach().float()
            if pred.shape[:2] != target.shape[:2] or pred.shape[:2] != rows.shape:
                raise ValueError("native token teacher/student 序列形状不一致")
            cos = F.cosine_similarity(pred, target, dim=-1, eps=eps)
            selected = cos[rows]
            term = (1.0 - selected).mean()
            infos[mod] = {"valid": True, "cos": float(selected.mean().detach()),
                          "rows": int(rows.sum())}
        else:
            term = projector.weight.sum() * 0.0
            infos[mod] = {"valid": False, "cos": None, "rows": 0}
        terms.append(term)
    loss = 0.5 * (terms[0] + terms[1])
    return loss, infos


def teacher_token_anchor_loss(z_i, valid_i, z_t, valid_t, teacher_i, teacher_t,
                              proj, eps=1e-6):
    """§2.2.29 token 级教师锚定：逐有效 token 匹配 `R t_j`。

    z_*: `[B,L,d]` 学生 token；teacher_*: `[B,L,D]` 冻结教师 hidden；
    proj: `[d,D]` 固定共享投影（行正交 × sqrt(D/d)），不参与训练。
    逐 token 余弦，B=1 有定义、无 batch 统计；空模态项为零。两侧 token 数
    或维度不匹配时 fail-closed。
    """
    zero = z_i.sum() * 0.0
    info = {"valid": False, "image_cos": None, "text_cos": None,
            "image_tokens": 0, "text_tokens": 0}
    if proj is None:
        return zero, info
    if z_i.size(-1) != proj.size(0) or teacher_i.size(-1) != proj.size(1):
        raise ValueError("teacher_token_anchor 维度不匹配")
    if z_i.size(1) != teacher_i.size(1) or z_t.size(1) != teacher_t.size(1):
        raise ValueError("teacher_token_anchor 要求学生/教师 token 数一致")
    terms = []
    for mod, z, valid, teacher in (("image", z_i, valid_i, teacher_i),
                                   ("text", z_t, valid_t, teacher_t)):
        rows = valid.to(device=z.device, dtype=torch.bool)
        target = teacher.detach().float() @ proj.float().t()
        cos = F.cosine_similarity(z.float(), target, dim=-1, eps=eps)
        if bool(rows.any()):
            terms.append((1.0 - cos[rows]).mean())
            info[f"{mod}_cos"] = float(cos[rows].mean().detach())
            info[f"{mod}_tokens"] = int(rows.sum())
        else:
            terms.append(z.sum() * 0.0)
    loss = 0.5 * (terms[0] + terms[1])
    info["valid"] = info["image_tokens"] > 0 and info["text_tokens"] > 0
    return loss, info


def teacher_global_pred_loss(predictor, p_i, p_t, global_i, global_t, paired,
                             eps=1e-6):
    """§2.2.32 跨模态全局预测：共享 predictor 把内容池化映射到配对模态教师 g。

    p_i/p_t 来自**掩码输入**的内容池化（无全图泄漏）；global_i/global_t 是干净
    输入的教师全局 token（detach）。pred(p_i) 对齐配对文本 g_t，pred(p_t) 对齐
    配对图像 g_i；B=1 逐样本，无 batch 统计，空配对旁路。
    """
    zero = p_i.sum() * 0.0 + p_t.sum() * 0.0
    info = {"valid": False, "image_cos": None, "text_cos": None}
    if predictor is None:
        return zero, info
    valid = paired.to(device=p_i.device, dtype=torch.bool)
    if not bool(valid.any()):
        return zero, info
    q_i = predictor(p_i.float())
    q_t = predictor(p_t.float())
    cos_i = F.cosine_similarity(q_i, global_t.detach().float(), dim=-1, eps=eps)
    cos_t = F.cosine_similarity(q_t, global_i.detach().float(), dim=-1, eps=eps)
    loss = 0.5 * ((1.0 - cos_i[valid]).mean() + (1.0 - cos_t[valid]).mean())
    info.update(valid=True,
                image_cos=float(cos_i[valid].mean().detach()),
                text_cos=float(cos_t[valid].mean().detach()),
                q_i=q_i, q_t=q_t)
    return loss, info


def native_pool_residual_term(projected, teacher, proj_mean, teacher_mean,
                              initialized, eps=1e-12):
    """C43：给定上一 step detach 均值的单模态残差余弦。

    只使用历史 reference，不使用当前 batch 均值；未初始化时精确旁路。
    返回 (loss, info)，info 的 cos 为 detach float 或 None。
    """
    zero = projected.sum() * 0.0
    if not bool(initialized.detach().item()):
        return zero, {"valid": False, "cos": None, "raw": zero.detach()}
    rp = projected - proj_mean.detach()
    rt = teacher.detach() - teacher_mean.detach()
    cos = F.cosine_similarity(rp, rt, dim=-1, eps=eps)
    loss = (1.0 - cos).mean()
    return loss, {"valid": True, "cos": float(cos.mean().detach()),
                  "raw": loss.detach()}


def paired_hsic_loss(rows_i, rows_t, explicit_sigma=0.0, min_pairs=3):
    """配对样本的经验 HSIC（有偏 V-statistic，非无偏估计）。

    rows_i/rows_t: [G,d]，第 g 行必须来自同一 paired sample 的集合均值。
    返回 ``(loss, info)``。G<min_pairs、空配对或任一侧核矩阵近似常数时，
    loss 为连接输入的精确零并标记 valid=False。历史行由调用方 detach。
    """
    if rows_i.ndim != 2 or rows_t.ndim != 2 or rows_i.shape != rows_t.shape:
        raise ValueError("paired HSIC 需要同形 [G,d] 的两个张量")
    G, d = rows_i.shape
    zero = rows_i.sum() * 0.0
    info = {"g": int(G), "valid": False, "sigma2_i": None, "sigma2_t": None}
    if G < max(2, int(min_pairs)):
        return zero, info
    # 先在 fp32 计算距离和带宽，再把核带回原 dtype 以保留当前块梯度。
    xi, xt = rows_i.float(), rows_t.float()
    si = _rbf_median_bandwidth(xi, explicit_sigma)
    st = _rbf_median_bandwidth(xt, explicit_sigma)
    Ki = torch.cdist(xi, xi).square().mul(-1.0 / si).exp()
    Kt = torch.cdist(xt, xt).square().mul(-1.0 / st).exp()
    H = torch.eye(G, device=rows_i.device, dtype=torch.float32) - 1.0 / G
    Kc = H @ Ki @ H
    Lc = H @ Kt @ H
    # 有偏 V-statistic：tr(Kc Lc)/(G-1)^2；不是无偏 HSIC。
    loss = (Kc * Lc).sum() / ((G - 1) ** 2)
    with torch.no_grad():
        # 两侧都常数时 Kc/Lc≈0，HSIC=0；单侧常数同样为零，故不能单独反塌缩。
        valid = bool((Kc.abs().sum() > 1e-8) and (Lc.abs().sum() > 1e-8)
                     and torch.isfinite(loss))
    info.update(valid=valid, sigma2_i=si, sigma2_t=st)
    if not valid:
        return zero, info
    return loss.to(rows_i.dtype), info


def pooled_mean_pr_term(history, current, eps=1e-12, r_cap=None):
    """C103: PR hinge over equally weighted sequence means.

    ``history`` contains detached earlier rows; ``current`` is the current
    connected block ``[K,d]``.  Only valid, nonempty sequences are passed in.
    The function returns ``(loss, info)`` and never clamps a zero trace into a
    seemingly healthy spectrum.  ``r_cap`` is useful for tiny tests; runtime
    uses ``r=min(d,G-1)``.
    """
    history_rows = [h.detach().float() for h in (history or [])]
    n_history = sum(int(h.size(0)) for h in history_rows)
    g = n_history + int(current.size(0))
    d = int(current.size(1))
    q_alg = min(d, max(g - 1, 0))
    r = q_alg
    if r_cap is not None:
        r = min(r, int(r_cap))
    info = {"g": g, "r": r, "pr": None, "trace": None,
            "valid": False, "n_current": int(current.size(0)),
            "rank_mode": "adaptive", "q_alg": q_alg,
            "reason": "PENDING"}
    # The zero path stays connected to finite current entries without turning
    # NaN/Inf into a false finite PR observation.  Other losses still see the
    # original nonfinite activations; this is not a training-wide NaN recovery.
    safe_current = torch.nan_to_num(current, nan=0.0, posinf=0.0, neginf=0.0)
    zero = safe_current.sum() * 0.0
    if current.size(0) == 0:
        info["reason"] = "INVALID_EMPTY_CURRENT"
        return zero, info
    x = torch.cat(history_rows + [current.float()], dim=0)
    if not bool(torch.isfinite(x).all()):
        info["reason"] = "INVALID_NONFINITE"
        return zero, info
    if g < 2 or r < 2:
        info["reason"] = "INVALID_RANK_CAP" if g >= 2 else "INVALID_G_LT_2"
        return zero, info
    centered = x - x.mean(dim=0, keepdim=True)
    c = moment_matmul(centered.t(), centered)
    n = x.new_tensor(float(g))
    loss, pr_info = minimum_pr_spectral_from_moments(
        n, c, r_cap=r if r_cap is None else int(r_cap), eps=float(eps))
    # The shared helper derives r from n-1; for runtime d<=G-1 this equals the
    # requested r.  r_cap only exposes a smaller test/runtime ceiling.
    info.update(pr_info)
    info["g"] = g
    info["n_current"] = int(current.size(0))
    if not bool(pr_info["valid"]):
        info["pr"] = None if pr_info.get("pr") is None else pr_info["pr"]
        info["reason"] = "INVALID_ZERO_TRACE"
        return zero, info
    if not bool(torch.isfinite(loss.detach()).all()):
        info["pr"] = None
        info["reason"] = "INVALID_NONFINITE"
        return zero, info
    info["reason"] = "TARGET_VALID"
    return loss.to(current.dtype), info


def paired_contrastive_loss(rows_i, rows_t, current_count, temperature=0.07):
    """当前窗口 paired pooled 行的对称 InfoNCE（PC1–PC2）。

    rows_i/rows_t: [G,d]，第 g 行必须来自同一条 paired sample；历史行已 detach，
    末尾 current_count 行来自当前 microbatch。G<2 或当前块为空时返回连接输入的
    精确零；只对当前块反向，避免把历史常数损失误报为当前编码器梯度。
    """
    if rows_i.ndim != 2 or rows_t.ndim != 2 or rows_i.shape != rows_t.shape:
        raise ValueError("paired contrast 需要同形 [G,d] 的两个张量")
    G = int(rows_i.size(0))
    current_count = int(current_count)
    zero = rows_i.sum() * 0.0 + rows_t.sum() * 0.0
    info = {"g": G, "current_g": current_count, "valid": False,
            "own_cos": None, "other_cos": None}
    if G < 2 or current_count <= 0:
        return zero, info
    if not (0 < current_count <= G):
        raise ValueError("current_count 必须位于 [0,G]")
    # fp32 计算 logits；归一化与 CE 仍连接当前块输入。
    zi = F.normalize(rows_i.float(), dim=-1)
    zt = F.normalize(rows_t.float(), dim=-1)
    if not math.isfinite(float(temperature)) or temperature <= 0:
        raise ValueError("paired_contrast_temperature 必须为正")
    logits = zi @ zt.t() / float(temperature)
    labels = torch.arange(G, device=rows_i.device)
    # 只保留末尾当前块的梯度通道；历史行和当前块之外的配对均为常量。
    keep = torch.zeros(G, dtype=torch.bool, device=rows_i.device)
    keep[G - current_count:] = True
    loss_i = F.cross_entropy(logits, labels, reduction="none")
    loss_t = F.cross_entropy(logits.t(), labels, reduction="none")
    # 与 PC2 的 1/(2G) 一致；只对当前块对应的行/列求导，历史项不重复反传。
    active = (loss_i * keep).sum() + (loss_t * keep).sum()
    loss = active / (2.0 * G)
    with torch.no_grad():
        sim = zi @ zt.t()
        own = sim.diag()
        other = (sim.sum(dim=1) - own) / max(G - 1, 1)
        info.update(valid=True, own_cos=float(own.mean()),
                    other_cos=float(other.mean()))
    return loss.to(rows_i.dtype), info


def counterfactual_source_ranking_loss(reader, decoder, query_z, target_ids, ce_valid,
                                       own_ce, other_z, other_valid, margin,
                                       other_detach=True, pad_id=0, query_valid=None,
                                       decoder_valid=False):
    """other-source 反事实排序；默认 other 分支 no_grad/detach。

    ``other_detach=False`` 时保留 other reader/decoder/query 的共享参数梯度，
    得到完整的 ``∇own−∇other``；other 源 Z 本身仍 detach。没有负源或有效目标时
    返回连接 query_z 的精确零。返回 ``(loss, info)``，info 只含 detached 标量。
    """
    zero = query_z.sum() * 0.0
    info = {"valid": False, "own_ce": None, "other_ce": None, "x": None}
    if other_z is None or int(ce_valid.sum().detach().cpu()) == 0:
        return zero, info
    if other_z.size(0) != query_z.size(0):
        return zero, info
    other_z = other_z.detach()
    other_valid = None if other_valid is None else other_valid.detach()

    def _other_ce():
        other_query = query_z.detach() if other_detach else query_z
        other_read = reader(other_query, other_z,
                            q_valid=query_valid, source_valid=other_valid)
        if query_valid is not None:
            other_read = other_read * query_valid.to(
                dtype=other_read.dtype).unsqueeze(-1)
        return text_reconstruction_loss(
            decoder, other_read, target_ids, pad_id=pad_id,
            source_is_text=False, valid=query_valid if decoder_valid else None,
            loss_valid=ce_valid)

    if other_detach:
        with torch.no_grad():
            other_ce, _, other_mask = _other_ce()
        other_ce_for_loss = other_ce.detach()
    else:
        other_ce, _, other_mask = _other_ce()
        other_ce_for_loss = other_ce
    if int(other_mask.sum()) == 0:
        return zero, info
    x = float(margin) + own_ce - other_ce_for_loss
    loss = F.softplus(x)
    info.update(valid=True, own_ce=float(own_ce.detach()),
                other_ce=float(other_ce.detach()),
                x=float((float(margin) + own_ce.detach() - other_ce.detach())))
    return loss, info


def hard_pair_token_routing_loss(reader, decoder, query_z, target_ids, ce_valid,
                                 own_ce, query_valid, query_key, bank, *,
                                 margin=0.1, pad_id=0, decoder_valid=False,
                                 teacher_query=None, teacher_gate=True,
                                 teacher_fn_tau=0.9, min_count=1):
    """B=1 hard-pair token-level 路由：从 token replay 选最难源，复用反事实 CE。

    只支持 B=1（``query_z.size(0)==1``）；B>1 精确旁路。bank 存源图像 token Z，
    用 pooled key 选择最难源，再调用 ``counterfactual_source_ranking_loss``。
    教师 gate 只屏蔽教师相似度 >= ``teacher_fn_tau`` 的源，不证明剩余源正确。
    """
    zero = query_z.sum() * 0.0
    info = {"valid": False, "n_sources": 0, "teacher_blocked": 0,
            "hard_sim": None, "hard_index": None}
    if bank is None or int(bank.count) < int(min_count):
        return zero, info
    if int(query_z.size(0)) != 1:
        return zero, info
    tokens, valid, keys, teacher_keys, teacher_valid = bank.snapshot()
    if int(tokens.size(0)) < int(min_count):
        return zero, info
    with torch.no_grad():
        q = F.normalize(query_key.reshape(1, -1).float(), dim=-1, eps=1e-8)
        k = F.normalize(keys.float().to(q), dim=-1, eps=1e-8)
        sim = (q @ k.t()).reshape(-1)
        allowed = torch.ones_like(sim, dtype=torch.bool)
        if (teacher_gate and teacher_query is not None
                and teacher_valid is not None and bool(teacher_valid.any())):
            tq = F.normalize(
                teacher_query.reshape(1, -1).float().to(q), dim=-1, eps=1e-8)
            tk = F.normalize(
                teacher_keys.float().to(q), dim=-1, eps=1e-8)
            tsim = (tq @ tk.t()).reshape(-1)
            allowed = (~teacher_valid.to(q.device)) | (tsim < float(teacher_fn_tau))
            info["teacher_blocked"] = int(
                (teacher_valid.to(q.device) & ~allowed).sum().item())
        if not bool(allowed.any()):
            return zero, info
        masked = sim.masked_fill(~allowed, float("-inf"))
        idx = int(masked.argmax().item())
        info["hard_sim"] = float(sim[idx].item())
        info["hard_index"] = idx
    other_z = tokens[idx:idx + 1].to(query_z)
    other_valid = valid[idx:idx + 1].to(query_z.device)
    loss, cf_info = counterfactual_source_ranking_loss(
        reader, decoder, query_z, target_ids, ce_valid, own_ce,
        other_z, other_valid, float(margin), other_detach=True,
        pad_id=pad_id, query_valid=query_valid, decoder_valid=decoder_valid)
    info.update(cf_info)
    info["n_sources"] = int(tokens.size(0))
    return loss, info


def hard_pair_text_token_routing_loss(reader, decoder, query_z, target_img, valid,
                                      own_mse, query_valid, query_key, bank, cfg, *,
                                      margin=0.0, teacher_query=None,
                                      teacher_gate=True, teacher_fn_tau=0.9,
                                      min_count=1):
    """B=1 对称 image→text token 路由：从文本 token replay 选最难源，做图像重建反事实。

    ``reader``/``decoder`` 应为 ``img_from_txt``/``image_decoder``；bank 存历史
    文本 token Z、valid mask、文本 pooled key 与教师文本 key。当前图像 pooled key
    选最难源（可选教师 gate），在 ``no_grad`` 下用该源重建当前图像，与 own MSE
    组成 ``softplus(margin + own - other)``。只支持 B=1；B>1、bank 不足
    ``min_count`` 或无有效源时返回连接 ``query_z`` 的精确零。MSE 单位与文本 CE
    的 nats 不同，margin 必须单独标定，不能沿用 ``hard_pair_token_margin``。
    """
    zero = query_z.sum() * 0.0
    info = {"valid": False, "n_sources": 0, "teacher_blocked": 0,
            "hard_sim": None, "hard_index": None}
    if bank is None or int(bank.count) < int(min_count):
        return zero, info
    if int(query_z.size(0)) != 1:
        return zero, info
    if int(valid.sum().detach().cpu()) == 0:
        return zero, info
    tokens, token_valid, keys, teacher_keys, teacher_valid = bank.snapshot()
    if int(tokens.size(0)) < int(min_count):
        return zero, info
    with torch.no_grad():
        q = F.normalize(query_key.reshape(1, -1).float(), dim=-1, eps=1e-8)
        k = F.normalize(keys.float().to(q), dim=-1, eps=1e-8)
        sim = (q @ k.t()).reshape(-1)
        allowed = torch.ones_like(sim, dtype=torch.bool)
        if (teacher_gate and teacher_query is not None
                and teacher_valid is not None and bool(teacher_valid.any())):
            tq = F.normalize(
                teacher_query.reshape(1, -1).float().to(q), dim=-1, eps=1e-8)
            tk = F.normalize(
                teacher_keys.float().to(q), dim=-1, eps=1e-8)
            tsim = (tq @ tk.t()).reshape(-1)
            allowed = (~teacher_valid.to(q.device)) | (tsim < float(teacher_fn_tau))
            info["teacher_blocked"] = int(
                (teacher_valid.to(q.device) & ~allowed).sum().item())
        if not bool(allowed.any()):
            return zero, info
        masked = sim.masked_fill(~allowed, float("-inf"))
        idx = int(masked.argmax().item())
        info["hard_sim"] = float(sim[idx].item())
        info["hard_index"] = idx
    other_z = tokens[idx:idx + 1].to(query_z)
    other_valid = token_valid[idx:idx + 1].to(query_z.device)
    with torch.no_grad():
        other_read = reader(query_z.detach(), other_z, q_valid=query_valid,
                            source_valid=other_valid)
        if query_valid is not None:
            other_read = other_read * query_valid.to(
                dtype=other_read.dtype).unsqueeze(-1)
        other_pred = decoder(other_read, valid=valid)
        other_mse = image_reconstruction_mse(cfg, other_pred, target_img)
    x = float(margin) + own_mse.float() - other_mse.float()
    loss = F.softplus(x).to(own_mse.dtype)
    info.update(valid=True, own_mse=float(own_mse.detach()),
                other_mse=float(other_mse.detach()),
                x=float(x.detach()))
    info["n_sources"] = int(tokens.size(0))
    return loss, info


def multi_source_ranking_loss(reader, decoder, query_z, target_ids, ce_valid,
                             own_ce, source_blocks, pad_id=0, query_valid=None,
                             decoder_valid=False, other_detach=False):
    """C111: logistic ranking over multiple same-query cross-encoder CEs.

    ``source_blocks`` is a sequence of detached ``(image_z, image_valid)`` with
    the same batch shape as ``query_z``.  All candidate CEs use the identical
    query, targets and CE mask.  Each block contributes ONE mean CE over all
    valid rows/target positions; B>1 is therefore block-level, not a per-query
    listwise loss.  Source Z is always detached; when ``other_detach`` is false,
    the shared query/reader/decoder still receive other-branch gradients.
    Empty history or empty targets returns an exact zero connected to
    ``query_z``.  No semantic-negative or top1 guarantee.
    """
    zero = query_z.sum() * 0.0
    info = {"valid": False, "sources": 0, "own_ce": None, "other_ce": None,
            "max_violation": None, "own_weight": None, "other_weights": None}
    valid_blocks = []
    if int(ce_valid.sum().detach().cpu()) == 0:
        return zero, info
    for source_z, source_valid in source_blocks:
        if source_z.ndim != 3 or source_z.size(0) != query_z.size(0):
            continue
        if source_z.size(1) == 0 or source_z.size(2) != query_z.size(2):
            continue
        valid_blocks.append((source_z.detach(),
                              None if source_valid is None else source_valid.detach()))
    if not valid_blocks:
        return zero, info

    other_ces = []
    for source_z, source_valid in valid_blocks:
        other_query = query_z.detach() if other_detach else query_z
        if other_detach:
            with torch.no_grad():
                other_ce, _, other_mask = text_reconstruction_loss(
                    decoder, reader(other_query, source_z, q_valid=query_valid,
                                    source_valid=source_valid),
                    target_ids, pad_id=pad_id, source_is_text=False,
                    valid=query_valid if decoder_valid else None,
                    loss_valid=ce_valid)
        else:
            other_ce, _, other_mask = text_reconstruction_loss(
                decoder, reader(other_query, source_z, q_valid=query_valid,
                                source_valid=source_valid),
                target_ids, pad_id=pad_id, source_is_text=False,
                valid=query_valid if decoder_valid else None,
                loss_valid=ce_valid)
        if int(other_mask.sum()) == 0:
            continue
        other_ces.append(other_ce)
    if not other_ces:
        return zero, info

    other = torch.stack([ce.detach() for ce in other_ces]).float()
    # fp32 log-sum-exp; casts preserve gradients to the original CE graphs.
    connected_x = torch.stack([own_ce.float() - ce.float() for ce in other_ces])
    connected_loss = torch.logsumexp(
        torch.cat([connected_x.new_zeros(1), connected_x]), dim=0)
    with torch.no_grad():
        x = connected_x.detach()
        exp_x = torch.exp(x)
        z = 1.0 + exp_x.sum()
        own_weight = exp_x.sum() / z
        other_weights = exp_x / z
        info.update(valid=True, sources=len(other_ces),
                    own_ce=float(own_ce.detach()),
                    other_ce=float(other.mean()),
                    max_violation=float(x.max()),
                    own_weight=float(own_weight),
                    other_weights=[float(v) for v in other_weights])
    return connected_loss, info


def target_logit_source_margin_loss(reader, decoder, query_z, target_ids, ce_valid,
                                    own_logits, other_z, other_valid, margin,
                                    other_detach=True, pad_id=0,
                                    query_valid=None, decoder_valid=False):
    """C100: softplus(m - mean S_own + mean S_other), without logsumexp.

    ``own_logits`` are the already computed own-CE logits at positions selected
    by ``ce_valid``.  Other source Z is always detached.  With
    ``other_detach=True`` the other reader/decoder/query graph is also no-grad;
    otherwise shared parameters receive the other-side derivative.  No valid
    target/source returns a zero connected to ``query_z``.
    """
    zero = query_z.sum() * 0.0
    info = {"valid": False, "own_score": None, "other_score": None,
            "x": None, "max_abs_logit": None}
    if other_z is None or int(ce_valid.sum().detach().cpu()) == 0:
        return zero, info
    if other_z.size(0) != query_z.size(0):
        return zero, info
    if not math.isfinite(float(margin)) or margin < 0.0:
        raise ValueError("target-logit margin 必须为有限非负数")
    other_z = other_z.detach()
    other_valid = None if other_valid is None else other_valid.detach()

    own_score = own_logits.float().gather(
        1, target_ids[ce_valid].unsqueeze(1)).mean()
    info["max_abs_logit"] = float(own_logits.detach().abs().max())

    def _other_score():
        other_query = query_z.detach() if other_detach else query_z
        other_read = reader(other_query, other_z,
                            q_valid=query_valid, source_valid=other_valid)
        if query_valid is not None:
            other_read = other_read * query_valid.to(
                dtype=other_read.dtype).unsqueeze(-1)
        _ce, logits, other_mask = text_reconstruction_loss(
            decoder, other_read, target_ids, pad_id=pad_id,
            source_is_text=False,
            valid=query_valid if decoder_valid else None,
            loss_valid=ce_valid)
        if int(other_mask.sum()) == 0:
            return None, other_mask, logits
        score = logits.float().gather(
            1, target_ids[other_mask].unsqueeze(1)).mean()
        return score, other_mask, logits

    if other_detach:
        with torch.no_grad():
            other_score, other_mask, other_logits = _other_score()
        if other_score is not None:
            other_score = other_score.detach()
    else:
        other_score, other_mask, other_logits = _other_score()
    if other_score is None:
        return zero, info

    x = float(margin) - own_score + other_score
    loss = F.softplus(x)
    info.update(valid=True, own_score=float(own_score.detach()),
                other_score=float(other_score.detach()),
                x=float(x.detach()),
                other_max_abs_logit=float(other_logits.detach().abs().max()))
    return loss, info


def zero_attention_source_utility_loss(reader, decoder, query_z, target_ids, ce_valid,
                                       own_ce, source_z, source_valid, margin, pad_id=0,
                                       query_valid=None, decoder_valid=False):
    """C25: own CE should beat a detached zero-attention source baseline.

    The baseline patches only ``reader._attend`` to return zeros. It therefore
    retains query residual, norm1(0), MLP, query validity and decoder, unlike
    passing an empty source mask (which zeroes the whole reader output). The
    baseline is computed under no_grad and detached; source_z itself is not
    needed for the zero attention result but is passed to preserve the reader
    call signature. No cross-batch negative source is required.

    This rewards source attention being useful for the current CE; it does not
    prove image specificity, correct pairing, grounding or generalization.
    """
    zero = query_z.sum() * 0.0
    info = {"valid": False, "own_ce": None, "zero_ce": None, "x": None}
    if int(ce_valid.sum().detach().cpu()) == 0:
        return zero, info
    if source_valid is not None:
        valid_source = source_valid.to(device=query_z.device, dtype=torch.bool)
        if not bool(valid_source.any(dim=1).all()):
            # Empty-source rows suppress the entire reader state in forward();
            # they are not the zero-attention-with-residual baseline.
            return zero, info

    def _zero_attend(_q, source, _source_valid):
        # Keep dtype/device and a differentiable connection to query_z only in
        # the own path; baseline itself runs under no_grad below.
        return source.new_zeros((source.size(0), _q.size(1), reader.dim))

    with torch.no_grad(), mock.patch.object(reader, "_attend", side_effect=_zero_attend):
        zero_read = reader(query_z, source_z, q_valid=query_valid,
                           source_valid=source_valid)
        # The real reader multiplies q_valid after its residual/MLP. Keep the
        # same invariant even if a test double omits that final masking.
        if query_valid is not None:
            zero_read = zero_read * query_valid.to(dtype=zero_read.dtype).unsqueeze(-1)
        zero_ce, _, zero_mask = text_reconstruction_loss(
            decoder, zero_read, target_ids, pad_id=pad_id,
            source_is_text=False, valid=query_valid if decoder_valid else None,
            loss_valid=ce_valid)
    if int(zero_mask.sum()) == 0:
        return zero, info
    zero_ce = zero_ce.detach()
    x = float(margin) + own_ce - zero_ce
    loss = F.softplus(x)
    info.update(valid=True, own_ce=float(own_ce.detach()),
                zero_ce=float(zero_ce), x=float(x.detach()))
    return loss, info


def _position_spectral_term(model, mod, tokens, valid, dim, pos=None):
    """当前 optimizer window 的 pooled 位置残差谱（默认关闭的实验项）。

    ν=N-Q、r=min(dim,ν)、Σ=W/ν；历史块 detach。r=0 时返回连接 tokens 的精确零。
    这里不使用 DDP 全局矩，也不乘 world size；状态每步由 _reset_ac_buffer 清空。
    """
    attr = f"_pos_diag_{mod}"
    if pos is None:
        pos = position_centered_diagnostics(
            tokens, valid, getattr(model, attr, None), differentiable=True)
        setattr(model, attr, pos["state"])
    r = int(pos["r_pooled"])
    if r <= 0:
        loss = tokens.sum() * 0.0
        valid_rank = False
    else:
        loss, _, valid_rank = rank_adaptive_spectral_from_moments(
            pos["nu_tensor"], pos["W"], r=r)
    info = {"q": pos["q"], "nu": pos["nu"], "r": r, "valid": bool(valid_rank)}
    return loss, info, pos


def covariance_rank_evidence(n, C, rank_cap=None, *, exact_count=True):
    """有效谱几何 + 可估计秩；零迹/非有限输入为 INVALID。

    ``rank_cap`` 只覆盖诊断报告中的有限样本秩上界。例如精确 window 的 W
    应传 ``N-G``，不能用全局 ``N-1``。它不改变 PR/top1/rank99 的数值或损失。
    ``exact_count=False`` 用于 EMA 的分数加权计数：不把 N/G 截断成整数样本数，
    也不套用 n>=2 的独立样本门槛；所得 PR/rank99 仅描述历史混合矩阵。
    """
    from evaluation.evidence import Evidence

    n_value = float(n.detach().cpu())
    n_int = int(n_value) if exact_count else None
    if rank_cap is not None:
        default_cap = int(rank_cap)
    elif exact_count:
        default_cap = max(int(n_value) - 1, 0)
    else:
        default_cap = int(C.size(0))
    r = min(max(default_cap, 0), int(C.size(0)))
    if exact_count and n_int < 2:
        return {"top1": Evidence.unavailable("INSUFFICIENT_N", n=n_int),
                "pr_over_d": Evidence.unavailable("INSUFFICIENT_N", n=n_int),
                "rank99": None, "r": r}
    if not torch.isfinite(C).all():
        bad = Evidence.invalid("NON_FINITE_COVARIANCE", n=n_int)
        return {"top1": bad, "pr_over_d": bad, "rank99": None, "r": r}
    cov = C.detach().float() / n.detach().float().clamp_min(1.0)
    cov = 0.5 * (cov + cov.t())
    eigenvalues = torch.linalg.eigvalsh(cov).flip(0)
    total = cov.diagonal().sum().clamp_min(0.0)
    frob_sq = cov.square().sum().clamp_min(torch.finfo(cov.dtype).tiny)
    tiny = torch.finfo(cov.dtype).tiny
    valid_spectrum = (bool(torch.isfinite(eigenvalues).all())
                      and float(total.cpu()) > tiny
                      and float(frob_sq.cpu()) > tiny)
    if not valid_spectrum:
        bad = Evidence.invalid("ZERO_TRACE_OR_INVALID_SPECTRUM", n=n_int)
        return {"top1": bad, "pr_over_d": bad, "rank99": None, "r": r}
    top1 = eigenvalues[0].clamp_min(0.0) / total
    # 与 covariance_rank_diagnostics 完全一致：PR 用矩阵 Frobenius 平方，
    # 不对特征值先 clamp；rank99 才使用非负谱能量。
    pr = total.square() / frob_sq / float(C.size(0))
    if not (math.isfinite(float(top1)) and math.isfinite(float(pr))):
        bad = Evidence.invalid("ZERO_TRACE_OR_INVALID_SPECTRUM", n=n_int)
        return {"top1": bad, "pr_over_d": bad, "rank99": None, "r": r}
    rank99 = int((eigenvalues.cumsum(0) < 0.99 * total).sum().item() + 1)
    return {"top1": Evidence.valid(top1, n=n_int),
            "pr_over_d": Evidence.valid(pr, n=n_int),
            "rank99": min(rank99, int(C.size(0))), "r": r}


def region_target_jepa_loss(model, img, txt, img_tgt, region_meta, pad_id, device):
    """C92: phrase-only text source -> masked image query -> chain target mean.

    Region metadata is an optional tuple aligned to the image batch.  All valid
    phrase groups in a microbatch are encoded as one small batch.  Empty sets
    return a graph-connected zero and explicit invalid/count observations.
    """
    weight = float(getattr(model.cfg, "region_jepa_weight", 0.0) or 0.0)
    zero = img_tgt.sum() * 0.0
    empty_info = {"groups": 0, "images": 0, "patches": 0, "valid": False,
                  "loss": zero, "pred_rms": zero, "target_rms": zero}
    if weight <= 0.0 or region_meta is None:
        return zero, empty_info

    def connected_zero():
        return next(model.predictor.parameters()).sum() * 0.0 + zero

    n = min(int(img_tgt.size(0)), len(region_meta))
    mask = torch.zeros((n, model.cfg.n_patches), dtype=torch.bool, device=device)
    prepared = []
    total_patches = 0
    for b, meta in enumerate(region_meta[:n]):
        groups = meta.get("groups") if isinstance(meta, dict) else None
        if not groups:
            continue
        for group in groups:
            indices = sorted(set(int(i) for i in group["patch_indices"]
                                 if 0 <= int(i) < model.cfg.n_patches))
            positions = sorted(set(int(j) for j in group["token_positions"]
                                   if 0 <= int(j) < txt.size(1)))
            if not indices or not positions:
                continue
            mask[b, torch.tensor(indices, device=device)] = True
            prepared.append((b, indices, positions))
            total_patches += len(indices)
    if not prepared:
        return connected_zero(), empty_info

    # Every participating chain patch is masked in the shared image context.
    region_img_z, region_img_valid = model.image_online(img[:n], mask=mask)
    if not prepared:
        return region_img_z.sum() * 0.0, empty_info

    g_count = len(prepared)
    phrase_ids = txt.new_full((g_count, txt.size(1)), pad_id)
    phrase_keep = torch.zeros_like(phrase_ids, dtype=torch.bool)
    image_rows = []
    for row, (b, _indices, positions) in enumerate(prepared):
        pos = torch.tensor(positions, device=device)
        phrase_ids[row, pos] = txt[b, pos]
        phrase_keep[row, pos] = True
        image_rows.append(b)
    text_z, text_valid = model.text_online(phrase_ids, pad_id=pad_id)
    text_valid = text_valid & phrase_keep
    image_index = torch.tensor(image_rows, device=device)
    q = region_img_z.index_select(0, image_index)
    q_valid = region_img_valid.index_select(0, image_index)
    read = model.img_from_txt(q, text_z, q_valid=q_valid, source_valid=text_valid)
    pred = model.predictor(read)

    losses, pred_means, target_means, valid_rows = [], [], [], []
    for row, (b, indices, _positions) in enumerate(prepared):
        if not bool(text_valid[row].any()):
            continue
        index = torch.tensor(indices, device=device)
        pred_mean = pred[row, index].mean(dim=0)
        target_mean = img_tgt[b, index].mean(dim=0)
        cos = torch.nn.functional.cosine_similarity(
            pred_mean.float(), target_mean.float().detach(), dim=0, eps=1e-6)
        losses.append(1.0 - cos.to(pred_mean.dtype))
        pred_means.append(pred_mean.detach())
        target_means.append(target_mean.detach())
        valid_rows.append(row)
    if not losses:
        return region_img_z.sum() * 0.0, empty_info
    loss = torch.stack(losses).mean()
    info = {"groups": len(losses), "images": len({image_rows[r] for r in valid_rows}),
            "patches": total_patches, "valid": True, "loss": loss.detach(),
            "pred_rms": torch.stack(pred_means).square().mean().sqrt(),
            "target_rms": torch.stack(target_means).square().mean().sqrt()}
    return loss, info


def forward_losses(model, img, txt, pad_id, mask_id, step=None, total_steps=None, drift=None,
                   mbar_delta=None, diagnostics=True, return_contrib=False,
                   return_weighted=False, global_micro_step=None, region_meta=None,
                   joint_window_recorder=None):
    """跑通「编码 → 对齐/推理 → 解码」；默认返回 (总损失, 原始分项, 诊断统计)。

    ``return_contrib=True`` 时第四项返回与总损失逐项对应的**实际加权贡献**，包括
    PAC/模态缩放、课程 gate、warmup、Adapt-M5、DDP world size 和损失权重。第四项只
    记录 detach 标量，不参与反向；训练循环据此跨 microbatch 求均值并与总损失对账。

    诊断统计不参与反传：潜空间 std、跨模态余弦、文本有效 token/pad 比例与塌缩诊断。
    重诊断项只在 ``diagnostics=True`` 时计算；样本数不足的跨样本指标直接缺席而非写 0。

    step/total_steps 供交叉掩码递进 ρ_mask(t) 与 PAC 锚概率调度使用；None 时取中值。
    """
    cfg = model.cfg
    if return_weighted and not return_contrib:
        raise ValueError("return_weighted=True 要求 return_contrib=True")
    if (getattr(cfg, "cross_text_dense_ce", False)
            and not getattr(cfg, "cross_text_all_mask_query", False)):
        raise ValueError("cross_text_dense_ce=True 要求 cross_text_all_mask_query=True")
    batch = img.size(0)
    device = img.device
    # 训练只需在日志/健康检查步计算昂贵的纯观测项；损失、M̄ 状态和课程门控
    # 不受该开关影响。外部评估与健康检查默认 diagnostics=True。
    full_diagnostics = bool(diagnostics)
    _mid_cos_w = float(getattr(cfg, "token_mid_cos_weight", 0.0) or 0.0)
    _mid_cos_block = int(getattr(cfg, "token_mid_cos_block", 5))
    _front_center_w = float(getattr(cfg, "token_frontend_center_cos_weight", 0.0) or 0.0)
    _front_center_img_w = float(getattr(cfg, "token_frontend_center_cos_img_weight", 0.0) or 0.0)
    _front_anchor_w = float(getattr(cfg, "token_frontend_center_anchor_weight", 0.0) or 0.0)
    _front_anchor_img_w = float(getattr(cfg, "token_frontend_center_anchor_img_weight", 0.0) or 0.0)
    _need_front_capture = (_front_center_w > 0.0 or _front_center_img_w > 0.0
                           or _front_anchor_w > 0.0 or _front_anchor_img_w > 0.0)
    _c17_w = float(getattr(cfg, "token_c17_weight", 0.0) or 0.0)
    _c17_img_w = float(getattr(cfg, "token_c17_img_weight", 0.0) or 0.0)

    # —— Adapt-M5 自适应模态门控（math.md §2.2.14.11）：从上一步 M̄ 的双时间常数诊断算 λ_m ——
    # 读跨 step 持久的 ema（detach），与当前 batch 的 observe 解耦，避免自指循环；
    # 关闭时 lam_i=lam_t=1（完全旧行为）。仅缩放 A 类矩型逃逸项强度，不改梯度方向（M2）。
    lam_i, lam_t = adapt_lambdas(model, device)

    # —— 课程门控（§3.4.2）：上游 ε-平稳前下游目标权重置 0；curriculum_enabled=False 时全 1 ——
    # drift 为目标质心跨步漂移（由 train.py StationarityTracker 维护，one-step-lag：
    # 本步门控用 <t 的历史 drift）；mbar_delta 为 M̄ 尺度漂移 Δ（同理 one-step-lag，
    # curriculum_use_mbar_delta=False 时 None 被忽略）；dynamic_gating=False 时逐字等价旧行为。
    gates = curriculum_gates(step, total_steps, cfg, drift=drift, mbar_delta=mbar_delta)
    anchor_is_img = cfg.anchor_modality == "image"
    # 按“目标模态”而不是“锚/新角色”取门控。默认图像锚定时 text_gate=new；
    # 文本锚定时二者相反，不能把 gates["new"] 硬编码到文本 target 损失。
    image_gate = gates["anchor"] if anchor_is_img else gates["new"]
    text_gate = gates["new"] if anchor_is_img else gates["anchor"]

    # —— 编码（在线，干净 + 掩码）：编码器统一返回 (逐位置 Z, valid) ——
    mid_online_i = mid_online_t = front_online_i = front_online_t = None
    if _mid_cos_w > 0.0 or _need_front_capture:
        img_tokens, valid_i, mid_online_i, front_online_i = encode_with_frontend_capture(
            model.image_online, img, _mid_cos_block if _mid_cos_w > 0.0 else None)
        txt_tokens, valid_t, mid_online_t, front_online_t = encode_with_frontend_capture(
            model.text_online, txt, _mid_cos_block if _mid_cos_w > 0.0 else None,
            pad_id=pad_id)
    else:
        img_tokens, valid_i = model.image_online(img)
        txt_tokens, valid_t = model.text_online(txt, pad_id=pad_id)
    valid_i = valid_i.to(device=device, dtype=torch.bool)
    valid_t = valid_t.to(device=device, dtype=torch.bool)

    img_mask = (
        block_mask_patches(batch, cfg.n_patches, cfg.mask_ratio, device, cfg.block_mask_num)
        if cfg.block_mask else mask_patches(batch, cfg.n_patches, cfg.mask_ratio, device)
    )
    txt_masked = mask_text(txt, mask_id, cfg.mask_ratio, device, pad_id=pad_id)
    replaced_txt = valid_t & (txt != txt_masked)
    img_ctx, _ = model.image_online(img, mask=img_mask)
    txt_ctx, _ = model.text_online(txt_masked, pad_id=pad_id)

    # —— 目标（EMA、无梯度）——
    _np_w = float(getattr(cfg, "native_pool_distill_weight", 0.0) or 0.0)
    _np_rw = float(getattr(cfg, "native_pool_residual_weight", 0.0) or 0.0)
    _nt_w = float(getattr(cfg, "native_token_distill_weight", 0.0) or 0.0)
    _tta_w = float(getattr(cfg, "teacher_token_anchor_weight", 0.0) or 0.0)
    _tgt_w = 1.0 if bool(getattr(cfg, "teacher_global_token", False)) else 0.0
    _tcg_w = float(getattr(cfg, "teacher_cross_gram_weight", 0.0) or 0.0)
    _cpd_w = float(getattr(cfg, "cross_pool_distill_weight", 0.0) or 0.0)
    _tmd_w = float(getattr(cfg, "teacher_memory_distill_weight", 0.0) or 0.0)
    _tk_w = float(getattr(cfg, "teacher_key_contrast_weight", 0.0) or 0.0)
    _tk_src = str(getattr(cfg, "teacher_key_query_source", "content"))
    _tk_tokens = _tk_w > 0.0 and _tk_src == "tokens"
    _fb_w = float(getattr(cfg, "frozen_bank_weight", 0.0) or 0.0)
    global_i = global_t = None
    if (_np_w > 0.0 or _np_rw > 0.0 or _nt_w > 0.0
            or _tcg_w > 0.0 or _cpd_w > 0.0 or _tmd_w > 0.0 or _tgt_w > 0.0
            or _tk_w > 0.0 or _fb_w > 0.0):
        native_teachers = {}
        global_i = global_t = None

        def _capture_native_pool(mod, args, output, key):
            native_teachers[key] = output.pooler_output.detach()
            if _nt_w > 0.0 or _tta_w > 0.0 or _tk_tokens:
                native_teachers[key + "_tokens"] = output.last_hidden_state.detach()

        h_i = model.image_target.patch_embed.vision.register_forward_hook(
            lambda m, i, o: _capture_native_pool(m, i, o, "image"))
        h_t = model.text_target.patch_embed.text.register_forward_hook(
            lambda m, i, o: _capture_native_pool(m, i, o, "text"))
    with torch.no_grad():
        img_tgt, img_tgt_valid = model.image_target(img)
        txt_tgt, txt_tgt_valid = model.text_target(txt, pad_id=pad_id)
        if (_np_w > 0.0 or _np_rw > 0.0 or _nt_w > 0.0
                or _tta_w > 0.0 or _tgt_w > 0.0
                or _tcg_w > 0.0 or _cpd_w > 0.0 or _tmd_w > 0.0):
            h_i.remove()
            h_t.remove()
            required_teachers = (
                {"image", "text"}
                if _nt_w <= 0.0 and _tta_w <= 0.0 else
                {"image", "text", "image_tokens", "text_tokens"})
            if not required_teachers.issubset(native_teachers):
                raise RuntimeError("native pooler hook 未捕获 image/text 教师输出")
            if (_np_w > 0.0
                    and bool(getattr(cfg, "native_pool_text_last_nomask", False))):
                # C56：HF SigLIP 末位 pooler 的“sticky EOS”前提与当前 right-pad
                # 适配器不同。这里显式复现固定长度、无 mask 的经验强读出，只用于
                # 直接 pooler 余弦项；不覆盖 masked-valid text / text_tokens，
                # 因而 JEPA target、C43 残差和 C46 token 教师保持原协议。
                text_frontend = model.text_target.patch_embed
                last_text = text_frontend.text(input_ids=txt, attention_mask=None)
                native_teachers["text_last_nomask"] = last_text.pooler_output.detach()
            model._native_pool_teachers = native_teachers
            if _tgt_w > 0.0:
                # §2.2.30：g = LN(R t_pooler)，R 固定；确定性对齐锚点。
                _R = getattr(model, "teacher_global_proj", None)
                if _R is None:
                    raise RuntimeError(
                        "teacher_global_token=True 但模型缺少 teacher_global_proj")
                with torch.no_grad():
                    global_i = F.layer_norm(
                        native_teachers["image"].detach().float() @ _R.float().t(),
                        (int(cfg.dim),))
                    global_t = F.layer_norm(
                        native_teachers["text"].detach().float() @ _R.float().t(),
                        (int(cfg.dim),))
        # 课程漂移使用明确的逐样本有效 token 均值，再对 batch 求均值；
        # 该质心只用于调度，不是训练主路径的 pooled 表征瓶颈。全 pad 行由
        # masked_token_mean 返回零向量。
        pool_img_tgt = masked_token_mean(img_tgt, img_tgt_valid)
        pool_txt_tgt = masked_token_mean(txt_tgt, txt_tgt_valid)
        model._last_z_tgt_centroid = 0.5 * (
            pool_img_tgt.mean(dim=0) + pool_txt_tgt.mean(dim=0)
        ).detach()
        # 冻结锚点服务 Gram 和可选逐 token 回归；两者都关闭时不做额外前向。
        img_anchor = txt_anchor = None
        mid_anchor_i = mid_anchor_t = front_anchor_i = front_anchor_t = None
        _token_anchor_w = float(getattr(cfg, "token_anchor_weight", 0.0) or 0.0)
        _center_anchor_w = float(getattr(cfg, "token_center_anchor_weight", 0.0) or 0.0)
        _c9_w = float(getattr(cfg, "token_c9_weight", 0.0) or 0.0)
        _center_cos_w = float(getattr(cfg, "token_center_cos_weight", 0.0) or 0.0)
        _center_cos_img_w = float(getattr(cfg, "token_center_cos_img_weight", 0.0) or 0.0)
        _need_anchor_forward = (
            float(getattr(cfg, "gram_anchor_weight", 0.0) or 0.0) > 0.0
            or _token_anchor_w > 0.0 or _center_anchor_w > 0.0 or _c9_w > 0.0
            or _mid_cos_w > 0.0 or _center_cos_w > 0.0 or _center_cos_img_w > 0.0
            or _c17_w > 0.0 or _c17_img_w > 0.0
            or _need_front_capture)
        if (_token_anchor_w > 0.0 or _center_anchor_w > 0.0 or _c9_w > 0.0
                or _mid_cos_w > 0.0 or _center_cos_w > 0.0 or _center_cos_img_w > 0.0
                or _c17_w > 0.0 or _c17_img_w > 0.0
                or _need_front_capture) and getattr(model, "anchor_image", None) is None:
            raise ValueError("token_anchor/C7/C9/C11/C15/C16/C17/C78 实验项>0 要求 anchor_frozen=True")
        if _need_anchor_forward and getattr(model, "anchor_image", None) is not None:
            if _mid_cos_w > 0.0 or _need_front_capture:
                img_anchor, _, mid_anchor_i, front_anchor_i = encode_with_frontend_capture(
                    model.anchor_image, img, _mid_cos_block if _mid_cos_w > 0.0 else None)
                txt_anchor, _, mid_anchor_t, front_anchor_t = encode_with_frontend_capture(
                    model.anchor_text, txt, _mid_cos_block if _mid_cos_w > 0.0 else None,
                    pad_id=pad_id)
            else:
                img_anchor, _ = model.anchor_image(img)
                txt_anchor, _ = model.anchor_text(txt, pad_id=pad_id)

    # —— §2.2.32 跨模态全局预测（无泄漏：内容来自掩码输入，目标为干净教师 g）——
    teacher_global_pred = torch.zeros((), device=device)
    tgp_info = {"valid": False, "image_cos": None, "text_cos": None}
    _tgp_w = float(getattr(cfg, "teacher_global_pred_weight", 0.0) or 0.0)
    if _tgp_w > 0.0:
        _predictor = getattr(model, "teacher_global_predictor", None)
        if _predictor is None or global_i is None:
            raise RuntimeError(
                "teacher_global_pred_weight>0 需要 teacher_global_token 与 predictor")
        teacher_global_pred, tgp_info = teacher_global_pred_loss(
            _predictor,
            masked_token_mean(img_ctx, valid_i),
            masked_token_mean(txt_ctx, valid_t),
            global_i, global_t,
            valid_i.any(dim=1) & valid_t.any(dim=1),
            eps=float(getattr(cfg, "teacher_global_pred_eps", 1e-6)))

    # —— §2.2.34 predictor 输出队列 VICReg：阻止 q 退化为常数 ——
    teacher_global_pred_anti = torch.zeros((), device=device)
    tgp_anti_info = {"valid": False}
    _tgp_anti_w = float(
        getattr(cfg, "teacher_global_pred_anti_weight", 0.0) or 0.0)
    if _tgp_anti_w > 0.0:
        _q = getattr(model, "teacher_global_pred_queue", None)
        if _q is None:
            raise RuntimeError(
                "teacher_global_pred_anti_weight>0 需要模型内 q 队列")
        if tgp_info["valid"]:
            _paired = valid_i.any(dim=1) & valid_t.any(dim=1)
            q_current = torch.cat(
                [tgp_info["q_i"][_paired], tgp_info["q_t"][_paired]], dim=0)
            hist = _q.snapshot().to(device=q_current.device,
                                    dtype=q_current.dtype)
            rows = torch.cat([hist, q_current], dim=0) if hist.numel() else q_current
            teacher_global_pred_anti, tgp_anti_info = queue_vicreg(
                rows, n_current=int(q_current.size(0)),
                gamma=float(getattr(cfg, "teacher_global_pred_anti_gamma", 1.0)),
                cov_weight=float(getattr(cfg, "teacher_global_pred_anti_cov", 0.04)),
                min_count=int(getattr(cfg, "teacher_global_pred_anti_min_count", 32)),
                eps=float(getattr(cfg, "teacher_global_pred_anti_eps", 1e-6)),
                use_scale=False)
            _q.enqueue(q_current.detach())

    # —— §2.2.36 教师键控样本级对比：query=掩码内容池化，key=冻结教师 g ——
    teacher_key_contrast = torch.zeros((), device=device)
    teacher_key_energy = torch.zeros((), device=device)
    tk_info = {"valid": False}
    if _tk_w > 0.0 and model.training:
        _tk_head = getattr(model, "teacher_key_head", None)
        if global_i is None or (_tk_head is None and not _tk_tokens):
            raise RuntimeError(
                "teacher_key_contrast_weight>0 需要教师 g 与 teacher_key_head/token readout")
        _tk_paired = valid_i.any(dim=1) & valid_t.any(dim=1)
        if _tk_tokens:
            _tk_read_i = getattr(model, "token_readout_image", None)
            _tk_read_t = getattr(model, "token_readout_text", None)
            if _tk_read_i is None or _tk_read_t is None:
                raise RuntimeError("teacher_key_query_source=tokens 但模型缺少 token readout")
            if "image_tokens" not in native_teachers or "text_tokens" not in native_teachers:
                raise RuntimeError("teacher_key_query_source=tokens 但未捕获教师 token")
            _tk_pool_i = _tk_read_i(native_teachers["image_tokens"], valid_i)
            _tk_pool_t = _tk_read_t(native_teachers["text_tokens"], valid_t)
        elif getattr(model, "sample_pool", None) is not None:
            # attn/crossattn 都必须经过统一读出，不能按类型名逐个列举。
            _tk_pool_i = sample_pooled(model, img_tokens, valid_i)
            _tk_pool_t = sample_pooled(model, txt_tokens, valid_t)
        else:
            _tk_pool_i = masked_token_mean(img_tokens, valid_i)
            _tk_pool_t = masked_token_mean(txt_tokens, valid_t)
        (teacher_key_contrast, teacher_key_energy, tk_info,
         _tk_g_i, _tk_g_t, _tk_q_i, _tk_q_t) = teacher_key_contrast_loss(
            _tk_head,
            _tk_pool_i,
            _tk_pool_t,
            global_i, global_t, _tk_paired,
            model.teacher_key_queue_image, model.teacher_key_queue_text,
            model.teacher_key_q_queue_image, model.teacher_key_q_queue_text,
            temperature=float(getattr(cfg, "teacher_key_contrast_temperature", 0.07)),
            bias=float(getattr(cfg, "teacher_key_contrast_bias", -10.0)),
            min_queue=int(getattr(cfg, "teacher_key_contrast_min_queue", 32)),
            loss_mode=str(getattr(cfg, "teacher_key_contrast_loss", "siglip")),
            center=bool(getattr(cfg, "teacher_key_contrast_center", True)),
            energy_weight=float(getattr(
                cfg, "teacher_key_contrast_energy_weight", 0.0) or 0.0),
            energy_gamma=float(getattr(
                cfg, "teacher_key_contrast_energy_gamma", 0.2)),
            eps=1e-6)
        for _tk_name, _tk_rows in (("g_image", _tk_g_i), ("g_text", _tk_g_t),
                                   ("q_image", _tk_q_i), ("q_text", _tk_q_t)):
            if _tk_rows.numel():
                model._teacher_key_pending[_tk_name].append(_tk_rows)

    # —— §2.2.36 4f / §2.2.38 P0 冻结教师 pooled 特征 + 可学习 projection + B=1 bank ——
    _fb_w = float(getattr(cfg, "frozen_bank_weight", 0.0) or 0.0)
    frozen_bank = torch.zeros((), device=device)
    fb_info = {"valid": False}
    if _fb_w > 0.0 and model.training:
        _fb_head = getattr(model, "frozen_bank_head", None)
        if _fb_head is None:
            raise RuntimeError("frozen_bank_weight>0 需要模型内 frozen_bank_head")
        _fb_paired = valid_i.any(dim=1) & valid_t.any(dim=1)
        frozen_bank, fb_info, _fb_p_i, _fb_p_t = frozen_bank_contrast_loss(
            _fb_head, native_teachers["image"].detach(),
            native_teachers["text"].detach(), _fb_paired,
            model.frozen_bank_queue_image, model.frozen_bank_queue_text,
            temperature=float(getattr(cfg, "frozen_bank_temperature", 0.07)),
            bias=float(getattr(cfg, "frozen_bank_bias", 0.0)),
            min_queue=int(getattr(cfg, "frozen_bank_min_queue", 32)),
            loss_mode=str(getattr(cfg, "frozen_bank_loss", "siglip")),
            center=bool(getattr(cfg, "frozen_bank_center", True)),
            eps=1e-6)
        for _fb_mod, _fb_rows in (("image", _fb_p_i), ("text", _fb_p_t)):
            if _fb_rows.numel():
                model._frozen_bank_pending[_fb_mod].append(_fb_rows)

    def mscale(img_term, txt_term):
        """按目标模态应用 PAC 门控（损失权重近似单模态投喂，§3.4.2 的调度边界）。"""
        return image_gate * img_term + text_gate * txt_term

    def escale(img_term, txt_term):
        """A 类矩型反塌缩逃逸项的模态缩放：PAC 静态权重 × Adapt-M5 动态 λ_m。

        adapt 关闭时 ≡ mscale（旧行为）。λ_m>0 保 M5 逐点成立（不消除任一模态逃逸），
        只把逃逸力向塌缩模态倾斜（math.md §2.2.14.11）。
        """
        if not getattr(cfg, "adapt_gate_enabled", False):
            return mscale(img_term, txt_term)
        return image_gate * lam_i * img_term + text_gate * lam_t * txt_term

    def adapt_avg(a, b):
        """两模态等权平均的 token 矩型反塌缩项（无 PAC 门控）；开启时乘 λ_m，关闭=0.5(a+b)。"""
        if not getattr(cfg, "adapt_gate_enabled", False):
            return 0.5 * (a + b)
        return 0.5 * (lam_i * a + lam_t * b)

    # —— 推理：图文共享唯一逐位置 JEPA 预测器 ——
    region_jepa, region_info = region_target_jepa_loss(
        model, img, txt, img_tgt, region_meta, pad_id, device)
    img_pred = model.predictor(img_ctx)
    txt_pred = model.predictor(txt_ctx)
    _jepa_kind = str(getattr(cfg, "jepa_loss_kind", "cosine"))
    jepa_i = jepa_target_loss(img_pred, img_tgt, kind=_jepa_kind)
    jepa_t = jepa_target_loss(txt_pred, txt_tgt, valid=valid_t, kind=_jepa_kind)
    # C13：直接约束被替换位置的 context 编码器输出到 stopgrad clean target。
    # 不经过 predictor；空 active 集合由 cosine_loss 的 valid 分母精确旁路。
    _direct_ctx_w = float(getattr(cfg, "token_direct_ctx_weight", 0.0) or 0.0)
    direct_ctx_i = torch.zeros((), device=device)
    direct_ctx_t = torch.zeros((), device=device)
    if _direct_ctx_w > 0.0:
        direct_mask_i = img_mask & valid_i
        direct_mask_t = valid_t & (txt != txt_masked)
        direct_ctx_i = cosine_loss(img_ctx, img_tgt, valid=direct_mask_i)
        direct_ctx_t = cosine_loss(txt_ctx, txt_tgt, valid=direct_mask_t)

    # —— 解码：自重建（文本保持全部非 pad 目标）——
    img_self = model.image_decoder(img_tokens, valid=valid_i)
    recon_img_self = image_reconstruction_mse(cfg, img_self, img)
    _image_flow_w = float(getattr(cfg, "image_flow_weight", 0.0) or 0.0)
    if _image_flow_w > 0.0:
        from model.image_flow import image_flow_loss
        image_flow_raw = image_flow_loss(model, img, img_tokens, valid_i)
    else:
        image_flow_raw = recon_img_self.sum() * 0.0
    recon_txt_self, txt_self_logits, txt_valid = text_reconstruction_loss(
        model.text_decoder, txt_tokens, txt, pad_id, source_is_text=True,
        valid=valid_t,
    )

    # C14：同一份 masked context 的 replaced-only 重建。原 self recon 使用干净
    # img_tokens/txt_tokens，不直接约束这里的 context 是否保留被替换内容。
    _ctx_recon_w = float(getattr(cfg, "token_ctx_recon_weight", 0.0) or 0.0)
    ctx_recon_i = torch.zeros((), device=device)
    ctx_recon_t = torch.zeros((), device=device)
    if _ctx_recon_w > 0.0:
        img_ctx_self = model.image_decoder(img_ctx, valid=valid_i)
        patch = int(cfg.vision_patch)
        pred_patches = F.unfold(
            img_ctx_self, kernel_size=patch, stride=patch).transpose(1, 2)
        # C14 是仅被掩 patch 的元素均方；固定 RGB 时只仿射标准化目标，
        # 不把全图 patch_sum_mean 错套到这个 masked-only 辅助项。
        ctx_target = normalize_image_target(cfg, img)
        target_patches = F.unfold(
            ctx_target, kernel_size=patch, stride=patch).transpose(1, 2)
        ctx_recon_i = masked_mse(
            pred_patches, target_patches, valid=img_mask & valid_i)
        ctx_recon_t, _, _ = text_reconstruction_loss(
            model.text_decoder, txt_ctx, txt, pad_id,
            source_is_text=False, valid=valid_t, loss_valid=replaced_txt,
        )

    # —— 跨模态重建：目标 query + 源 token 的 CrossModalReader，再解码 ——
    # 图像目标使用全 mask query，不能靠可见图像上下文绕过文本源；位置嵌入与
    # mask_token 仍属于目标侧 Z 输入，不是干净图像答案。
    all_img_mask = torch.ones(
        img.shape[0], cfg.n_patches, dtype=torch.bool, device=device)
    img_cross_q, _ = model.image_online(img, mask=all_img_mask)
    img_cross_z = model.img_from_txt(
        img_cross_q, txt_tokens, q_valid=valid_i, source_valid=valid_t)
    img_cross = model.image_decoder(img_cross_z, valid=valid_i)
    recon_img_cross = image_reconstruction_mse(cfg, img_cross, img)
    # 文本：以文本位置为 q，读取图像 token；CE 仅监督原 token 确实被 mask 替换、
    # 且仍是非 pad 目标的位置，避免直接复制干净答案造成泄漏。
    txt_cross_ctx = txt_ctx
    if getattr(cfg, "cross_text_all_mask_query", False):
        # 仅替换有效内容位置；pad 保持 pad。query 不再含可见文本答案，
        # 但位置、mask token 与图像源仍可进入 reader。该分支额外编码一次。
        # 必须保留原 pad id：不能用 valid*mask_id，否则非零 pad_id（LLaDA）
        # 会被写成 0 并被 text_online 重新判为有效内容。
        all_txt_mask = txt.masked_fill(valid_t, mask_id)
        txt_cross_ctx, _ = model.text_online(all_txt_mask, pad_id=pad_id)
    txt_cross_z = model.txt_from_img(
        txt_cross_ctx, img_tokens, q_valid=valid_t, source_valid=valid_i)
    _dense_cross_ce = bool(getattr(cfg, "cross_text_dense_ce", False))
    cross_ce_targets = valid_t if _dense_cross_ce else replaced_txt
    if getattr(cfg, "cross_text_content_only_ce", False):
        special_ids = getattr(cfg, "text_special_token_ids", ()) or ()
        if not special_ids:
            raise ValueError("content-only cross CE 需要显式 text_special_token_ids")
        special_ids = torch.tensor(
            sorted({int(x) for x in special_ids}), dtype=txt.dtype, device=txt.device)
        # 只过滤跨模态 CE 的目标位置；自重建、JEPA 与 cross_pred 的 valid 不变。
        cross_ce_targets = cross_ce_targets & ~torch.isin(txt, special_ids)
    _cross_decoder_valid = bool(getattr(cfg, "cross_text_decoder_valid", False))
    _cross_decoder_grad_block = float(
        getattr(cfg, "cross_text_decoder_grad_block", 0.0) or 0.0)
    recon_txt_cross, cross_logits, cross_ce_valid = text_reconstruction_loss(
        model.text_decoder, txt_cross_z, txt, pad_id,
        source_is_text=False, valid=valid_t if _cross_decoder_valid else None,
        loss_valid=cross_ce_targets,
        decoder_grad_block=_cross_decoder_grad_block,
    )
    cross_cf_loss = torch.zeros((), device=device)
    cf_info = {"valid": False, "own_ce": None, "other_ce": None, "x": None}
    target_logit_loss = torch.zeros((), device=device)
    tl_info = {"valid": False, "own_score": None, "other_score": None, "x": None}
    cross_ms_loss = torch.zeros((), device=device)
    ms_info = {"valid": False, "sources": 0, "own_weight": None,
               "other_weights": None, "max_violation": None}
    zero_util_loss = torch.zeros((), device=device)
    zero_util_info = {"valid": False, "own_ce": None, "zero_ce": None, "x": None}
    hard_pair_token_loss = torch.zeros((), device=device)
    hp_info = {"valid": False, "n_sources": 0, "teacher_blocked": 0,
               "hard_sim": None, "hard_index": None}
    hard_pair_text_token_loss = torch.zeros((), device=device)
    hpt_info = {"valid": False, "n_sources": 0, "teacher_blocked": 0,
                "hard_sim": None, "hard_index": None}
    _hp_w = float(getattr(cfg, "hard_pair_token_weight", 0.0) or 0.0)
    _hpt_w = float(getattr(cfg, "hard_pair_text_token_weight", 0.0) or 0.0)
    _zero_util_w = float(getattr(cfg, "cross_zero_util_weight", 0.0) or 0.0)
    _cf_w = float(getattr(cfg, "cross_cf_weight", 0.0) or 0.0)
    _tl_w = float(getattr(cfg, "cross_target_logit_weight", 0.0) or 0.0)
    _ms_w = float(getattr(cfg, "cross_ms_weight", 0.0) or 0.0)
    if _ms_w > 0.0 and model.training:
        history = getattr(model, "_cross_ms_images", None) or []
        cross_ms_loss, ms_info = multi_source_ranking_loss(
            model.txt_from_img, model.text_decoder, txt_cross_ctx, txt,
            cross_ce_valid, recon_txt_cross, history, pad_id=pad_id,
            query_valid=valid_t, decoder_valid=_cross_decoder_valid,
            other_detach=bool(getattr(cfg, "cross_ms_other_detach", False)))
        max_sources = max(1, int(getattr(cfg, "cross_ms_max_sources", 3)))
        model._cross_ms_images = (history + [(img_tokens.detach(), valid_i.detach())])[-max_sources:]
    if (_cf_w > 0.0 or _tl_w > 0.0) and model.training:
        prev = getattr(model, "_cross_cf_prev_image", None)
        if batch > 1:
            other_z = torch.roll(img_tokens.detach(), shifts=1, dims=0)
            other_valid = torch.roll(valid_i, shifts=1, dims=0)
        elif prev is not None:
            other_z, other_valid = prev
        else:
            other_z = other_valid = None
        if other_z is not None:
            cross_cf_loss, cf_info = counterfactual_source_ranking_loss(
                model.txt_from_img, model.text_decoder, txt_cross_ctx, txt,
                cross_ce_valid, recon_txt_cross, other_z, other_valid,
                float(getattr(cfg, "cross_cf_margin", 0.1)),
                other_detach=bool(getattr(cfg, "cross_cf_other_detach", True)),
                pad_id=pad_id, query_valid=valid_t,
                decoder_valid=_cross_decoder_valid)
        if _tl_w > 0.0 and other_z is not None:
            target_logit_loss, tl_info = target_logit_source_margin_loss(
                model.txt_from_img, model.text_decoder, txt_cross_ctx, txt,
                cross_ce_valid, cross_logits, other_z, other_valid,
                float(getattr(cfg, "cross_cf_margin", 0.1)),
                other_detach=bool(getattr(cfg, "cross_cf_other_detach", True)),
                pad_id=pad_id, query_valid=valid_t,
                decoder_valid=_cross_decoder_valid)
        # 只保存 detach 图像 Z；下一个 B=1 microbatch 使用，step 开始时清空。
        model._cross_cf_prev_image = (img_tokens.detach(), valid_i.detach())
    if _zero_util_w > 0.0 and model.training:
        zero_util_loss, zero_util_info = zero_attention_source_utility_loss(
            model.txt_from_img, model.text_decoder, txt_cross_ctx, txt,
            cross_ce_valid, recon_txt_cross, img_tokens, valid_i,
            float(getattr(cfg, "cross_zero_util_margin", 0.1)), pad_id=pad_id,
            query_valid=valid_t, decoder_valid=_cross_decoder_valid)
    if _hp_w > 0.0 and model.training:
        hard_pair_token_loss, hp_info = hard_pair_token_routing_loss(
            model.txt_from_img, model.text_decoder, txt_cross_ctx, txt,
            cross_ce_valid, recon_txt_cross, valid_t,
            masked_token_mean(txt_tokens, valid_t),
            getattr(model, "hard_pair_token_bank", None),
            margin=float(getattr(cfg, "hard_pair_token_margin", 0.1)),
            pad_id=pad_id, decoder_valid=_cross_decoder_valid,
            teacher_query=global_t,
            teacher_gate=bool(getattr(cfg, "hard_pair_token_teacher_gate", True)),
            teacher_fn_tau=float(getattr(cfg, "teacher_audit_fn_tau", 0.9)),
            min_count=int(getattr(cfg, "hard_pair_token_min_count", 1)))
    if _hpt_w > 0.0 and model.training:
        hard_pair_text_token_loss, hpt_info = hard_pair_text_token_routing_loss(
            model.img_from_txt, model.image_decoder, img_cross_q, img, valid_i,
            recon_img_cross, valid_i,
            masked_token_mean(img_tokens, valid_i),
            getattr(model, "hard_pair_text_token_bank", None), cfg,
            margin=float(getattr(cfg, "hard_pair_text_token_margin", 0.0)),
            teacher_query=global_i,
            teacher_gate=bool(getattr(
                cfg, "hard_pair_text_token_teacher_gate", True)),
            teacher_fn_tau=float(getattr(cfg, "teacher_audit_fn_tau", 0.9)),
            min_count=int(getattr(cfg, "hard_pair_text_token_min_count", 1)))

    _within_w = float(getattr(cfg, "token_within_weight", 0.0) or 0.0)
    _pmpr_w = float(getattr(cfg, "pooled_mean_pr_weight", 0.0) or 0.0)
    _within_pr_w = float(getattr(cfg, "token_within_pr_weight", 0.0) or 0.0)
    _pos_pr_w = float(getattr(cfg, "token_pos_pr_weight", 0.0) or 0.0)
    _within_e_w = float(getattr(cfg, "token_within_energy_weight", 0.0) or 0.0)
    _pos_e_w = float(getattr(cfg, "token_pos_energy_weight", 0.0) or 0.0)
    _group_cfg = dict(
        r_goal=int(getattr(cfg, "token_group_pr_r_goal", 4)),
        eps_t=float(getattr(cfg, "token_group_pr_eps", 1e-12)),
        tau_w=float(getattr(cfg, "token_group_energy_tau", 1.0)),
        std_eps=float(getattr(cfg, "token_group_energy_std_eps", 1e-6)),
        use_energy_gate=bool(getattr(cfg, "token_group_energy_gate", False)),
        q0=float(getattr(cfg, "token_group_energy_q0", 0.1)),
        q1=float(getattr(cfg, "token_group_energy_q1", 0.5)))
    _mbar_enabled = bool(getattr(getattr(model, "memory_bank", None), "enabled", False))
    # EMA W/G 要按 optimizer step 连续提交；若只在诊断步提供分组，其他步
    # 会把非空 token 槽标记为 unknown，并使 EMA 序列证据失效。关闭 M̄ 时
    # 仅局部诊断或显式 within 实验需要计算。
    _need_sequence_state = (
        full_diagnostics or _within_w > 0.0
        or _within_pr_w > 0.0 or _within_e_w > 0.0
        or (model.training and _mbar_enabled))
    seq_i = seq_t = None
    if _need_sequence_state:
        # W/G 是只读记忆状态；仅已启用的 within 实验损失需要保留计算图。
        # 其余训练步在 no_grad 下计算，避免为诊断保留中间激活。
        if _within_w > 0.0 or _within_pr_w > 0.0 or _within_e_w > 0.0:
            seq_i = token_within_between(img_tokens, valid_i)
            seq_t = token_within_between(txt_tokens, valid_t)
        else:
            with torch.no_grad():
                seq_i = token_within_between(img_tokens, valid_i)
                seq_t = token_within_between(txt_tokens, valid_t)
    # token 序列 Z 的 M̄ 观测：图像使用全部有效行，文本只选择 valid；返回高阶
    # 有效位，供谱势/escape/higher 共用同一次 observe，避免重复前向与重复矩。
    n_tok_i, mu_tok_i, C_tok_i, _, M4_tok_i, hv_tok_i = observe_valid_rows(
        model, "image", "token", img_tokens, valid_i, sequence_decomp=seq_i)
    n_tok_t, mu_tok_t, C_tok_t, _, M4_tok_t, hv_tok_t = observe_valid_rows(
        model, "text", "token", txt_tokens, valid_t, sequence_decomp=seq_t)
    # Recorder inputs are attached after the actual spectral gate is known.
    # Storing them here does not alter any loss or M-bar observation.

    # C103：每条有效序列只产生一个 masked mean。历史行在之前 microbatch
    # backward 前 detach；当前块保留梯度，并在计算后才加入历史。
    stats = {}
    pooled_mean_pr = torch.zeros((), device=device)
    pmpr_info = {"image": {"g": 0, "r": 0, "valid": False},
                 "text": {"g": 0, "r": 0, "valid": False}}
    if _pmpr_w > 0.0 and (model.training or full_diagnostics):
        pmpr_terms = []
        for mod, tokens, valid in (
                ("image", img_tokens, valid_i), ("text", txt_tokens, valid_t)):
            # fp32 累加有效 token，再求均值；与 M̄ 的精度边界一致。
            weights = valid.unsqueeze(-1).to(dtype=torch.float32)
            means = ((tokens.float() * weights).sum(dim=1)
                     / weights.sum(dim=1).clamp_min(1.0))
            keep = valid.any(dim=1)
            current = means[keep]
            step_value = None if step is None else int(step)
            fifo = model.sequence_mean_memory
            if model.training and step is None and fifo.enabled:
                raise ValueError("C127 FIFO 训练前向必须提供整数 optimizer step")
            is_training = bool(getattr(model, "training", False))
            prefix_blocks = model._pooled_mean_pr_rows[mod] if is_training else []
            committed = []
            if fifo.enabled:
                if not fifo.row_dim:
                    fifo.row_dim = int(current.size(1))
                elif fifo.row_dim != int(current.size(1)):
                    raise ValueError(
                        f"FIFO {mod} row dim {current.size(1)} != {fifo.row_dim}")
                # Forward-only/eval must not age-evict persistent training state.
                fresh = fifo.fresh_rows(mod, step_value, mutate=model.training)
                if fresh:
                    committed = [torch.cat(fresh, dim=0).to(
                        device=device, dtype=torch.float32)]
            memory_g_available = sum(int(row.size(0)) for row in committed)
            prefix_g = sum(int(row.size(0)) for row in prefix_blocks)
            history = committed + prefix_blocks
            current_k = int(current.size(0))
            history_limit = None
            if fifo.enabled:
                from model.sequence_mean_bank import trailing_history
                # G≤C whenever the connected current block K≤C.  If K>C we
                # keep all current rows (never split/drop them) and record the
                # resulting capacity overflow instead of pretending G≤C.
                history_limit = max(0, fifo.capacity - current_k)
                history = trailing_history(
                    history, history_limit, device=current.device)
            history_g_used = sum(int(row.size(0)) for row in history)
            prefix_g_used = min(prefix_g, history_g_used)
            memory_g_used = history_g_used - prefix_g_used
            term, info = pooled_mean_pr_term(
                history, current,
                eps=float(getattr(cfg, "pooled_mean_pr_eps", 1e-12)))
            pmpr_terms.append(term)
            pmpr_info[mod] = info
            info["memory_g_available"] = memory_g_available
            info["memory_g"] = memory_g_used
            info["history_g"] = history_g_used
            info["step_prefix_g"] = prefix_g_used
            info["step_prefix_g_available"] = prefix_g
            info["history_limit"] = history_limit
            info["capacity_overflow"] = max(
                0, current_k + history_g_used - fifo.capacity) if fifo.enabled else 0
            if current.size(0) and is_training:
                detached = current.detach()
                model._pooled_mean_pr_rows[mod].append(detached)
                if fifo.enabled:
                    # Stay on device until optimizer.step(); commit transfers
                    # each completed block once and then clears pending.
                    model._sequence_mean_pending[mod].append(detached)
        if model.training:
            pooled_mean_pr = 0.5 * (pmpr_terms[0] + pmpr_terms[1])
        if full_diagnostics:
            for mod, info in pmpr_info.items():
                stats[f"pooled_mean_pr_g_{mod}"] = info["g"]
                stats[f"pooled_mean_pr_memory_g_{mod}"] = info.get("memory_g", 0)
                stats[f"pooled_mean_pr_memory_g_available_{mod}"] = info.get(
                    "memory_g_available", 0)
                stats[f"pooled_mean_pr_step_prefix_g_{mod}"] = info.get("step_prefix_g", 0)
                history_limit = info.get("history_limit")
                stats[f"pooled_mean_pr_history_limit_{mod}"] = (
                    -1 if history_limit is None else history_limit)
                stats[f"pooled_mean_pr_capacity_overflow_{mod}"] = info.get(
                    "capacity_overflow", 0)
                reason_code = {
                    "TARGET_VALID": 0, "INVALID_G_LT_2": 1,
                    "INVALID_RANK_CAP": 2, "INVALID_ZERO_TRACE": 3,
                    "INVALID_NONFINITE": 4, "INVALID_EMPTY_CURRENT": 5,
                }.get(info.get("reason"), 99)
                stats[f"pooled_mean_pr_reason_code_{mod}"] = reason_code
                oldest_age = (
                    model.sequence_mean_memory.last_oldest_age[mod]
                    if model.sequence_mean_memory.enabled and is_training else
                    model.sequence_mean_memory.last_read_oldest_age[mod]
                    if model.sequence_mean_memory.enabled else None)
                if oldest_age is not None:
                    stats[f"pooled_mean_pr_oldest_age_{mod}"] = oldest_age
                if fifo.enabled and is_training:
                    # Age eviction occurs before each microbatch; this is the
                    # last microbatch's count, not a whole-step sum.  Capacity
                    # eviction happens at commit and is added by train loop.
                    stats[f"pooled_mean_pr_age_evicted_last_{mod}"] = int(
                        fifo.last_age_evicted[mod])
                stats[f"pooled_mean_pr_q_alg_{mod}"] = info["q_alg"]
                stats[f"pooled_mean_pr_r_{mod}"] = info["r"]
                stats[f"pooled_mean_pr_valid_{mod}"] = int(info["valid"])
                if info["pr"] is not None:
                    stats[f"pooled_mean_pr_value_{mod}"] = info["pr"]
                if info["trace"] is not None:
                    stats[f"pooled_mean_pr_trace_{mod}"] = info["trace"]

    if full_diagnostics:
        with torch.no_grad():
            var_i = var_from_moments(n_tok_i, C_tok_i) * (n_tok_i > 0).to(C_tok_i.dtype)
            var_t = var_from_moments(n_tok_t, C_tok_t) * (n_tok_t > 0).to(C_tok_t.dtype)
            cov_i = cov_from_moments(n_tok_i, C_tok_i) * (n_tok_i > 0).to(C_tok_i.dtype)
            cov_t = cov_from_moments(n_tok_t, C_tok_t) * (n_tok_t > 0).to(C_tok_t.dtype)
    else:
        var_i = var_t = cov_i = cov_t = torch.zeros((), device=device)
    token_spectral = torch.zeros((), device=device)
    token_trace = torch.zeros((), device=device)
    token_trace_norm = torch.zeros((), device=device)
    tn_info = {"img_valid": False, "txt_valid": False}
    token_mpr = torch.zeros((), device=device)
    mpr_info = {"img_r": 0, "txt_r": 0, "img_pr": None, "txt_pr": None,
                "img_valid": False, "txt_valid": False}
    token_corr = torch.zeros((), device=device)
    corr_info = {"img_m": 0, "txt_m": 0, "img_valid": False, "txt_valid": False}
    token_within_spectral = torch.zeros((), device=device)
    token_pos_spectral = torch.zeros((), device=device)
    token_within_pr = torch.zeros((), device=device)
    token_pos_pr = torch.zeros((), device=device)
    token_within_energy = torch.zeros((), device=device)
    token_pos_energy = torch.zeros((), device=device)
    token_within_pr_raw = torch.zeros((), device=device)
    token_pos_pr_raw = torch.zeros((), device=device)
    token_within_energy_raw = torch.zeros((), device=device)
    token_pos_energy_raw = torch.zeros((), device=device)
    grouped_info = {"within_i": None, "within_t": None, "pos_i": None, "pos_t": None}
    pos_loss_i = pos_loss_t = None
    pos_stats_i = pos_stats_t = None
    _pos_w = float(getattr(cfg, "token_pos_spectral_weight", 0.0) or 0.0)
    _need_within_group = model.training and (_within_pr_w > 0.0 or _within_e_w > 0.0)
    if _need_within_group and seq_i is not None and seq_t is not None:
        # 当前 microbatch 的完整序列组；不使用 detach 的 M̄ window_W。
        wi, wt = seq_i["Cw"], seq_t["Cw"]
        ni, nt = int(seq_i["n"]), int(seq_t["n"])
        ai, at = int(seq_i["g"]), int(seq_t["g"])
        li, grouped_info["within_i"] = grouped_spectral_shape_loss(
            wi, n=ni, a=ai, d=cfg.dim, nu=ni-ai,
            pr_weight=_within_pr_w, energy_weight=_within_e_w, **_group_cfg)
        lt, grouped_info["within_t"] = grouped_spectral_shape_loss(
            wt, n=nt, a=at, d=cfg.dim, nu=nt-at,
            pr_weight=_within_pr_w, energy_weight=_within_e_w, **_group_cfg)
        # pr_raw/energy_raw 未乘配置权重；pr_term/energy_term 是实际加权项。
        token_within_pr = escale(
            grouped_info["within_i"]["pr_term"],
            grouped_info["within_t"]["pr_term"])
        token_within_energy = escale(
            grouped_info["within_i"]["energy_term"],
            grouped_info["within_t"]["energy_term"])
        token_within_pr_raw = escale(
            grouped_info["within_i"]["pr_raw"],
            grouped_info["within_t"]["pr_raw"])
        token_within_energy_raw = escale(
            grouped_info["within_i"]["energy_raw"],
            grouped_info["within_t"]["energy_raw"])
    _need_pos_group = model.training and (_pos_w > 0.0 or _pos_pr_w > 0.0 or _pos_e_w > 0.0)
    if _need_pos_group:
        # 实验项共享同一个 rank-local step 窗口，避免重复 Chan 合并当前块。
        pos_stats_i = position_centered_diagnostics(
            img_tokens, valid_i,
            state=getattr(model, "_pos_diag_i", None), differentiable=True)
        pos_stats_t = position_centered_diagnostics(
            txt_tokens, valid_t,
            state=getattr(model, "_pos_diag_t", None), differentiable=True)
        model._pos_diag_i = pos_stats_i["state"]
        model._pos_diag_t = pos_stats_t["state"]
        pos_i = pos_stats_i
        pos_t = pos_stats_t
        if _pos_w > 0.0:
            pos_loss_i, pos_stats_i, pos_i = _position_spectral_term(
                model, "i", img_tokens, valid_i, cfg.dim, pos=pos_stats_i)
            pos_loss_t, pos_stats_t, pos_t = _position_spectral_term(
                model, "t", txt_tokens, valid_t, cfg.dim, pos=pos_stats_t)
            token_pos_spectral = 0.5 * (pos_loss_i + pos_loss_t)
        if _pos_pr_w > 0.0 or _pos_e_w > 0.0:
            pli, grouped_info["pos_i"] = grouped_spectral_shape_loss(
                pos_i["W"], n=pos_i["n"], a=pos_i["q"],
                d=cfg.dim, nu=pos_i["nu"],
                pr_weight=_pos_pr_w, energy_weight=_pos_e_w, **_group_cfg)
            plt, grouped_info["pos_t"] = grouped_spectral_shape_loss(
                pos_t["W"], n=pos_t["n"], a=pos_t["q"],
                d=cfg.dim, nu=pos_t["nu"],
                pr_weight=_pos_pr_w, energy_weight=_pos_e_w, **_group_cfg)
            # q 为 rank-local 图像/文本等权平均，不乘 DDP world size。
            token_pos_pr = 0.5 * (
                grouped_info["pos_i"]["pr_term"] + grouped_info["pos_t"]["pr_term"])
            token_pos_energy = 0.5 * (
                grouped_info["pos_i"]["energy_term"] + grouped_info["pos_t"]["energy_term"])
            token_pos_pr_raw = 0.5 * (
                grouped_info["pos_i"]["pr_raw"] + grouped_info["pos_t"]["pr_raw"])
            token_pos_energy_raw = 0.5 * (
                grouped_info["pos_i"]["energy_raw"] + grouped_info["pos_t"]["energy_raw"])
    native_pool_loss = torch.zeros((), device=device)
    native_pool_info = {"valid": False, "image_cos": None, "text_cos": None}
    np_pairs = {}
    if _np_w > 0.0 or _np_rw > 0.0:
        teachers = getattr(model, "_native_pool_teachers", None) or {}
        # §2.2.28 item 6：C42/C43 必须复用样本级读出，否则 attention query
        # 收不到任何稠密教师梯度；sample_pool_kind=mean 时与旧行为逐位等价。
        pool_i = sample_pooled(model, img_tokens, valid_i)
        pool_t = sample_pooled(model, txt_tokens, valid_t)
        proj_i = model.native_pool_image(pool_i.float())
        proj_t = model.native_pool_text(pool_t.float())
        paired_active = valid_i.any(dim=1) & valid_t.any(dim=1)
        np_pairs = {
            "image": (pool_i, proj_i, teachers["image"].detach().float(),
                      paired_active),
            "text": (pool_t, proj_t, teachers["text"].detach().float(),
                     paired_active),
        }
    if _np_w > 0.0:
        direct_text_teacher = teachers.get("text_last_nomask", teachers["text"])
        native_pool_loss, native_pool_info = native_pool_cosine_from_pooled(
            pool_i, pool_t, teachers["image"], direct_text_teacher,
            model.native_pool_image, model.native_pool_text,
            valid=valid_i.any(dim=1) & valid_t.any(dim=1),
            eps=float(getattr(cfg, "native_pool_distill_eps", 1e-12)))
    native_token_loss = torch.zeros((), device=device)
    native_token_info = {}
    if _nt_w > 0.0:
        teachers = getattr(model, "_native_pool_teachers", None) or {}
        native_token_loss, native_token_info = native_token_cosine_loss(
            img_tokens, valid_i, txt_tokens, valid_t,
            teachers["image_tokens"], teachers["text_tokens"],
            model.native_pool_image, model.native_pool_text,
            eps=float(getattr(cfg, "native_pool_distill_eps", 1e-12)))
    teacher_token_anchor = torch.zeros((), device=device)
    tta_info = {"valid": False, "image_cos": None, "text_cos": None,
                "image_tokens": 0, "text_tokens": 0}
    if _tta_w > 0.0:
        teachers = getattr(model, "_native_pool_teachers", None) or {}
        if "image_tokens" not in teachers or "text_tokens" not in teachers:
            raise RuntimeError(
                "teacher_token_anchor_weight>0 需要捕获教师 hidden tokens")
        teacher_token_anchor, tta_info = teacher_token_anchor_loss(
            img_tokens, valid_i, txt_tokens, valid_t,
            teachers["image_tokens"], teachers["text_tokens"],
            getattr(model, "teacher_token_proj", None),
            eps=float(getattr(cfg, "teacher_token_anchor_eps", 1e-6)))
    native_pool_residual_loss = torch.zeros((), device=device)
    np_residual_info = {}
    if _np_rw > 0.0:
        eps = float(getattr(cfg, "native_pool_distill_eps", 1e-12))
        terms = []
        for mod, (pooled, projected, teacher, row_valid) in np_pairs.items():
            active = row_valid
            if bool(active.any()):
                term, info = native_pool_residual_term(
                    projected[active], teacher[active],
                    getattr(model, f"np_proj_mean_{mod}"),
                    getattr(model, f"np_teacher_mean_{mod}"),
                    getattr(model, f"np_mean_initialized_{mod}"), eps=eps)
            else:
                term = projected.sum() * 0.0
                info = {"valid": False, "cos": None, "raw": term.detach()}
            terms.append(term)
            np_residual_info[mod] = info
            if model.training:
                # pending 在每个 optimizer step 开始清空；这里累积的是 detach
                # 当前 microbatch 的 sum/count，step 末才做一次 EMA 提交。
                z_sum = pooled.detach().float()[active].sum(dim=0)
                p_sum = projected.detach().float()[active].sum(dim=0)
                t_sum = teacher.detach().float()[active].sum(dim=0)
                count = active.sum().float().reshape(())
                pending = model._native_pool_pending
                if mod in pending:
                    old = pending[mod]
                    pending[mod] = tuple(a + b for a, b in zip(
                        old, (z_sum, p_sum, t_sum, count)))
                else:
                    pending[mod] = (z_sum, p_sum, t_sum, count)
        native_pool_residual_loss = 0.5 * sum(terms)
    native_pool_diag = dict(native_pool_info)
    # —— 逐样本跨模态教师蒸馏（CPD，math/active.md §2.2.20；默认关闭）——
    # 每条样本的图像 pooled Z 线性映射到配对 teacher text，文本对称；B=1
    # 逐样本有定义，无队列/负样本。教师 stop-gradient，不做 batch 统计。
    cross_pool_distill = torch.zeros((), device=device)
    cpd_info = {
        "valid": False, "n": 0, "image_cos": None, "text_cos": None,
        "image_cos_mean": None, "text_cos_mean": None,
    }
    if _cpd_w > 0.0 and model.training:
        teachers = getattr(model, "_native_pool_teachers", None) or {}
        if "image" not in teachers or "text" not in teachers:
            raise RuntimeError(
                "cross_pool_distill_weight>0 需要捕获冻结 SigLIP image/text pooler；"
                "请检查前端类型与 freeze 配置")
        if getattr(model, "cross_pool_distill", None) is None:
            raise RuntimeError("cross_pool_distill_weight>0 但模型未创建适配器")
        pool_i = masked_token_mean(img_tokens, valid_i)
        pool_t = masked_token_mean(txt_tokens, valid_t)
        paired_active = valid_i.any(dim=1) & valid_t.any(dim=1)
        # C229: when the existing no-mask native text teacher is captured, use
        # that stronger fixed target for CPD too.  Default runs without this
        # key keep the historical valid-mask teacher and identical behavior.
        cpd_text_teacher = teachers.get("text_last_nomask", teachers["text"])
        cpd_text_mean = getattr(model, "np_teacher_mean_text", None)
        if (getattr(model, "_cpd_text_pending", None) is not None
                and "text_last_nomask" in teachers):
            if bool(model.cpd_text_nomask_mean_initialized.item()):
                cpd_text_mean = model.cpd_text_nomask_teacher_mean
            else:
                # Match CPD-C's first-step zero-mean behavior.
                cpd_text_mean = torch.zeros_like(
                    model.cpd_text_nomask_teacher_mean)
            active_count = int(paired_active.sum().item())
            if model.training and active_count > 0:
                model._cpd_text_pending.append((
                    cpd_text_teacher.detach().float()[paired_active].sum(dim=0),
                    torch.tensor(float(active_count), device=paired_active.device)))
        cross_pool_distill, cpd_info = model.cross_pool_distill(
            pool_i.float(), pool_t.float(),
            teachers["image"], cpd_text_teacher, paired_active,
            eps=float(getattr(cfg, "cross_pool_distill_eps", 1e-6)),
            student_mean_i=getattr(model, "np_z_mean_image", None),
            student_mean_t=getattr(model, "np_z_mean_text", None),
            teacher_mean_i=getattr(model, "np_teacher_mean_image", None),
            teacher_mean_t=cpd_text_mean)
    # —— 教师 Gram 锚定跨模态对齐（TGA，math/active.md §2.2.19；默认关闭）——
    # 只读当前 optimizer step 的 paired pooled Z 与冻结 SigLIP2 teacher pooler；
    # 教师 stop-gradient，历史学生行 detach，当前块保留梯度。G=1 精确旁路。
    teacher_cross_gram = torch.zeros((), device=device)
    tcg_info = {
        "valid": False, "g": 0, "current_g": 0, "mse": 0.0,
        "current_mse": 0.0, "teacher_i2t_top1": None, "teacher_t2i_top1": None,
        "student_i2t_top1": None, "student_t2i_top1": None,
        "teacher_own_minus_other": None, "student_own_minus_other": None,
    }
    if _tcg_w > 0.0 and model.training:
        teachers = getattr(model, "_native_pool_teachers", None) or {}
        if "image" not in teachers or "text" not in teachers:
            raise RuntimeError(
                "teacher_cross_gram_weight>0 需要捕获冻结 SigLIP image/text pooler；"
                "请检查前端类型与 freeze 配置")
        pool_i = masked_token_mean(img_tokens, valid_i)
        pool_t = masked_token_mean(txt_tokens, valid_t)
        paired_active = valid_i.any(dim=1) & valid_t.any(dim=1)
        cur_i = pool_i[paired_active]
        cur_t = pool_t[paired_active]
        cur_ti = teachers["image"].detach()[paired_active]
        cur_tt = teachers["text"].detach()[paired_active]
        current_g = int(cur_i.size(0))
        history = getattr(model, "_teacher_cross_gram_rows", None) or []
        if history:
            old_i = torch.cat([h[0] for h in history], dim=0)
            old_t = torch.cat([h[1] for h in history], dim=0)
            old_ti = torch.cat([h[2] for h in history], dim=0)
            old_tt = torch.cat([h[3] for h in history], dim=0)
            if current_g:
                all_i = torch.cat([old_i, cur_i], dim=0)
                all_t = torch.cat([old_t, cur_t], dim=0)
                all_ti = torch.cat([old_ti, cur_ti], dim=0)
                all_tt = torch.cat([old_tt, cur_tt], dim=0)
            else:
                all_i, all_t, all_ti, all_tt = old_i, old_t, old_ti, old_tt
        else:
            all_i, all_t, all_ti, all_tt = cur_i, cur_t, cur_ti, cur_tt
        if current_g:
            model._teacher_cross_gram_rows = history + [(
                cur_i.detach(), cur_t.detach(),
                cur_ti.detach(), cur_tt.detach())]
        teacher_cross_gram, tcg_info = teacher_cross_gram_loss(
            all_i, all_t, all_ti, all_tt,
            current_count=current_g,
            min_pairs=int(getattr(cfg, "teacher_cross_gram_min_pairs", 2)),
            eps=float(getattr(cfg, "teacher_cross_gram_eps", 1e-6)))
    # —— 冻结教师记忆检索蒸馏（TMRD，math/active.md §2.2.21；默认关闭）——
    teacher_memory_distill = torch.zeros((), device=device)
    tmd_info = {
        "valid": False, "n": 0, "memory_size": 0,
        "image_mse": 0.0, "text_mse": 0.0,
        "teacher_energy_image": 0.0, "teacher_energy_text": 0.0,
        "teacher_top1_image": None, "teacher_top1_text": None,
        "student_top1_image": None, "student_top1_text": None,
        "teacher_margin_image": None, "teacher_margin_text": None,
    }
    if _tmd_w > 0.0 and model.training:
        teachers = getattr(model, "_native_pool_teachers", None) or {}
        if "image" not in teachers or "text" not in teachers:
            raise RuntimeError(
                "teacher_memory_distill_weight>0 需要捕获冻结 SigLIP image/text pooler")
        module = getattr(model, "teacher_memory_distill", None)
        if module is None:
            raise RuntimeError(
                "teacher_memory_distill_weight>0 但模型未创建教师记忆")
        pool_i = masked_token_mean(img_tokens, valid_i)
        pool_t = masked_token_mean(txt_tokens, valid_t)
        paired_active = valid_i.any(dim=1) & valid_t.any(dim=1)
        mem_si, mem_st, mem_ti, mem_tt = module.snapshot()
        teacher_memory_distill, tmd_info = teacher_memory_distill_loss(
            pool_i, pool_t, teachers["image"], teachers["text"],
            mem_si, mem_st, mem_ti, mem_tt, paired_active,
            min_size=int(getattr(cfg, "teacher_memory_min_size", 8)),
            min_energy=float(getattr(cfg, "teacher_memory_min_energy", 1e-4)),
            eps=float(getattr(cfg, "teacher_memory_eps", 1e-6)))
        if bool(paired_active.any()):
            model._teacher_memory_pending.append((
                pool_i[paired_active].detach(), pool_t[paired_active].detach(),
                teachers["image"].detach()[paired_active],
                teachers["text"].detach()[paired_active]))
    paired_hsic = torch.zeros((), device=device)  # 实际加入 total 的 -HSIC
    hsic_info = {"g": 0, "valid": False}
    paired_contrast = torch.zeros((), device=device)
    pc_info = {"g": 0, "current_g": 0, "valid": False,
               "own_cos": None, "other_cos": None}
    caption_bow = torch.zeros((), device=device)
    caption_bow_i = torch.zeros((), device=device)
    caption_bow_t = torch.zeros((), device=device)
    bow_info = {"image_rows": 0, "text_rows": 0,
                "image_skipped": 0, "text_skipped": 0}
    _bow_w = float(getattr(cfg, "caption_bow_weight", 0.0) or 0.0)
    if _bow_w > 0.0:
        _bow_head = getattr(model, "caption_bow_head", None)
        if _bow_head is None:
            raise RuntimeError("caption_bow_weight>0 但模型未创建 caption_bow_head")
        _bow_target, _bow_text_rows = caption_bag_targets(
            txt, valid_t,
            vocab_size=int(getattr(cfg, "caption_bow_vocab_size", 0)),
            pad_id=int(pad_id), mask_id=int(mask_id),
            special_ids=getattr(cfg, "text_special_token_ids", ()) or ())
        _bow_image_rows = valid_i.any(dim=1)
        _bow_pool_i = sample_pooled(model, img_tokens, valid_i)
        _bow_pool_t = sample_pooled(model, txt_tokens, valid_t)
        caption_bow, caption_bow_i, caption_bow_t, bow_info = caption_bow_loss(
            _bow_head, _bow_pool_i, _bow_pool_t, _bow_target,
            _bow_image_rows, _bow_text_rows)
        if full_diagnostics:
            for _key, _value in bow_info.items():
                stats[f"caption_bow_{_key}"] = int(_value.detach().cpu())
    if (_np_w > 0.0 or _np_rw > 0.0 or _nt_w > 0.0
            or _tta_w > 0.0 or _tgt_w > 0.0 or _tgp_w > 0.0) and full_diagnostics:
        if _np_w > 0.0 or _np_rw > 0.0:
            stats["native_pool_valid"] = int(native_pool_diag["valid"])
            if native_pool_diag["image_cos"] is not None:
                stats["native_pool_img_cos"] = native_pool_diag["image_cos"]
                stats["native_pool_txt_cos"] = native_pool_diag["text_cos"]
        for mod, info in native_token_info.items():
            stats[f"native_token_valid_{mod}"] = int(bool(info["valid"]))
            stats[f"native_token_rows_{mod}"] = info["rows"]
            if info["cos"] is not None:
                stats[f"native_token_cos_{mod}"] = info["cos"]
        for mod, info in np_residual_info.items():
            stats[f"native_residual_valid_{mod}"] = int(bool(info["valid"]))
            stats[f"native_residual_raw_{mod}"] = float(info["raw"])
            if info["cos"] is not None:
                stats[f"native_residual_cos_{mod}"] = info["cos"]
        if _tta_w > 0.0:
            stats["teacher_token_anchor_valid"] = int(bool(tta_info["valid"]))
            for mod in ("image", "text"):
                stats[f"teacher_token_anchor_tokens_{mod}"] = tta_info[
                    f"{mod}_tokens"]
                if tta_info[f"{mod}_cos"] is not None:
                    stats[f"teacher_token_anchor_cos_{mod}"] = tta_info[
                        f"{mod}_cos"]
        if _tgt_w > 0.0 and global_i is not None:
            stats["teacher_global_norm_img"] = float(
                global_i.norm(dim=-1).mean())
            stats["teacher_global_norm_txt"] = float(
                global_t.norm(dim=-1).mean())
            _gp = valid_i.any(dim=1) & valid_t.any(dim=1)
            if bool(_gp.any()):
                stats["teacher_global_pair_cos"] = float(F.cosine_similarity(
                    global_i[_gp], global_t[_gp], dim=-1).mean())
        if _tgp_w > 0.0 and tgp_info["valid"]:
            stats["teacher_global_pred_img_cos"] = tgp_info["image_cos"]
            stats["teacher_global_pred_txt_cos"] = tgp_info["text_cos"]
        if _tgp_anti_w > 0.0 and tgp_anti_info.get("valid"):
            stats["teacher_global_pred_anti_n"] = int(tgp_anti_info["n"])
            stats["teacher_global_pred_anti_var"] = float(tgp_anti_info["var_term"])
            stats["teacher_global_pred_anti_cov"] = float(tgp_anti_info["cov_term"])
            stats["teacher_global_pred_anti_cov_eff"] = float(
                tgp_anti_info["cov_weight_effective"])
        if _tk_w > 0.0 and tk_info.get("valid"):
            stats["teacher_key_contrast_n"] = int(tk_info["n_query"])
            stats["teacher_key_contrast_keys"] = int(tk_info["n_key"])
            if tk_info["pos_logit"] is not None:
                stats["teacher_key_contrast_pos"] = float(tk_info["pos_logit"])
                stats["teacher_key_contrast_neg"] = float(tk_info["neg_logit"])
            if tk_info["q_energy_image"] is not None:
                stats["teacher_key_contrast_energy_img"] = float(
                    tk_info["q_energy_image"])
                stats["teacher_key_contrast_energy_txt"] = float(
                    tk_info["q_energy_text"])
        if _fb_w > 0.0 and fb_info.get("valid"):
            stats["frozen_bank_n"] = int(fb_info["n_query"])
            stats["frozen_bank_keys"] = int(fb_info["n_key"])
            if fb_info["pos_logit"] is not None:
                stats["frozen_bank_pos"] = float(fb_info["pos_logit"])
                stats["frozen_bank_neg"] = float(fb_info["neg_logit"])
    if _tcg_w > 0.0 and full_diagnostics:
        stats["teacher_cross_gram_valid"] = int(bool(tcg_info["valid"]))
        stats["teacher_cross_gram_g"] = int(tcg_info["g"])
        stats["teacher_cross_gram_current_g"] = int(tcg_info["current_g"])
        if tcg_info["valid"]:
            stats["teacher_cross_gram_mse"] = float(tcg_info["mse"])
            stats["teacher_cross_gram_current_mse"] = float(tcg_info["current_mse"])
            for key in ("teacher_i2t_top1", "teacher_t2i_top1",
                        "student_i2t_top1", "student_t2i_top1",
                        "teacher_own_minus_other", "student_own_minus_other"):
                if tcg_info[key] is not None:
                    stats[f"teacher_cross_gram_{key}"] = float(tcg_info[key])
    if _cpd_w > 0.0 and full_diagnostics:
        stats["cross_pool_distill_valid"] = int(bool(cpd_info["valid"]))
        stats["cross_pool_distill_n"] = int(cpd_info["n"])
        for key in ("image_cos", "text_cos", "image_cos_mean", "text_cos_mean"):
            if cpd_info[key] is not None:
                stats[f"cross_pool_distill_{key}"] = float(cpd_info[key])
    if _tmd_w > 0.0 and full_diagnostics:
        stats["teacher_memory_distill_valid"] = int(bool(tmd_info["valid"]))
        stats["teacher_memory_distill_n"] = int(tmd_info["n"])
        stats["teacher_memory_size"] = int(tmd_info["memory_size"])
        if tmd_info["valid"]:
            for key in ("image_mse", "text_mse",
                        "teacher_energy_image", "teacher_energy_text",
                        "teacher_top1_image", "teacher_top1_text",
                        "student_top1_image", "student_top1_text",
                        "teacher_margin_image", "teacher_margin_text"):
                if tmd_info[key] is not None:
                    stats[f"teacher_memory_distill_{key}"] = float(tmd_info[key])
    _pc_w = float(getattr(cfg, "paired_contrast_weight", 0.0) or 0.0)
    if _pc_w > 0.0 and model.training:
        # 与 HSIC 相同的 paired masked-mean 行，但单独保存：HSIC 可能跳过无变异
        # 窗口，对比损失仍需要全部配对；两者都不进入 M̄ 或 checkpoint。
        pi = masked_token_mean(img_tokens, valid_i)
        pt = masked_token_mean(txt_tokens, valid_t)
        paired = valid_i.any(dim=1) & valid_t.any(dim=1)
        current_i = pi[paired]
        current_t = pt[paired]
        current_g = int(current_i.size(0))
        history = getattr(model, "_paired_contrast_rows", None) or []
        if history:
            old_i, old_t = (torch.cat([h[k] for h in history], dim=0).detach()
                            for k in (0, 1))
            if current_g:
                all_i = torch.cat([old_i, current_i], dim=0)
                all_t = torch.cat([old_t, current_t], dim=0)
            else:
                all_i, all_t = old_i, old_t
        else:
            all_i, all_t = current_i, current_t
        if current_g:
            model._paired_contrast_rows = history + [(
                current_i.detach(), current_t.detach())]
        if all_i.size(0):
            paired_contrast, pc_info = paired_contrastive_loss(
                all_i, all_t, current_g,
                float(getattr(cfg, "paired_contrast_temperature", 0.07)))
            if full_diagnostics:
                stats["paired_contrast_g"] = pc_info["g"]
                stats["paired_contrast_current_g"] = pc_info["current_g"]
                stats["paired_contrast_valid"] = int(pc_info["valid"])
                if pc_info["own_cos"] is not None:
                    stats["paired_contrast_own_cos"] = pc_info["own_cos"]
                    stats["paired_contrast_other_cos"] = pc_info["other_cos"]
    # —— P1：样本级对比头 + B=1 FIFO 队列 / 当前窗口反塌缩（math/active.md §2.2.18）——
    sample_contrast = torch.zeros((), device=device)
    sample_contrast_anti = torch.zeros((), device=device)
    sample_anti = torch.zeros((), device=device)
    sample_window_anti = torch.zeros((), device=device)
    source_margin = torch.zeros((), device=device)
    sample_info = {}
    source_margin_info = {}
    window_info = {"valid": False, "image": {}, "text": {}}
    _sc_w = float(getattr(cfg, "sample_contrast_weight", 0.0) or 0.0)
    _sa_w = float(getattr(cfg, "sample_anticollapse_weight", 0.0) or 0.0)
    _sw_w = float(getattr(cfg, "sample_window_weight", 0.0) or 0.0)
    _sca_w = float(getattr(cfg, "sample_contrast_anti_weight", 0.0) or 0.0)
    _sm_w = float(getattr(cfg, "source_margin_weight", 0.0) or 0.0)
    _ta_enable = bool(getattr(cfg, "teacher_audit_enable", False))
    _hp_w = float(getattr(cfg, "hard_pair_token_weight", 0.0) or 0.0)
    _hpt_w = float(getattr(cfg, "hard_pair_text_token_weight", 0.0) or 0.0)
    if (_sc_w > 0.0 or _sa_w > 0.0 or _sw_w > 0.0 or _sm_w > 0.0
            or _hp_w > 0.0 or _hpt_w > 0.0) and model.training:
        if _sc_w > 0.0 and getattr(model, "sample_contrast", None) is None:
            raise ValueError("sample_contrast_weight>0 需要 sample_contrast 头")
        _use_teacher_global = bool(getattr(
            cfg, "sample_contrast_use_teacher_global", False))
        if _tgt_w > 0.0 and global_i is not None and _use_teacher_global:
            # §2.2.30：显式 opt-in 时可直接使用确定性教师全局 token；默认关闭，
            # 让学生 Z 接收 InfoNCE/source-margin 梯度并作为条件记忆行。
            pool_i, pool_t = global_i, global_t
        else:
            pool_i = sample_pooled(model, img_tokens, valid_i)
            pool_t = sample_pooled(model, txt_tokens, valid_t)
        paired = valid_i.any(dim=1) & valid_t.any(dim=1)
        if _ta_enable:
            if global_i is None or global_t is None:
                raise RuntimeError(
                    "teacher_audit_enable 需要 teacher_global_token=True 的教师 g")
            _ta_paired = paired
            if bool(_ta_paired.any()):
                model._teacher_audit_pending["teacher_image"].append(
                    global_i[_ta_paired].detach())
                model._teacher_audit_pending["teacher_text"].append(
                    global_t[_ta_paired].detach())
                model._teacher_audit_pending["student_image"].append(
                    masked_token_mean(img_tokens, valid_i)[_ta_paired].detach())
                model._teacher_audit_pending["student_text"].append(
                    masked_token_mean(txt_tokens, valid_t)[_ta_paired].detach())
        if _hp_w > 0.0 and getattr(model, "hard_pair_token_bank", None) is not None:
            _hp_key = masked_token_mean(img_tokens, valid_i).detach()
            model._hard_pair_pending["tokens"].append(img_tokens.detach())
            model._hard_pair_pending["valid"].append(valid_i.detach())
            model._hard_pair_pending["keys"].append(_hp_key)
            if global_i is not None and int(global_i.size(0)) == int(img_tokens.size(0)):
                model._hard_pair_pending["teacher"].append(global_i.detach())
        if _hpt_w > 0.0 and getattr(
                model, "hard_pair_text_token_bank", None) is not None:
            _hpt_key = masked_token_mean(txt_tokens, valid_t).detach()
            model._hard_pair_text_pending["tokens"].append(txt_tokens.detach())
            model._hard_pair_text_pending["valid"].append(valid_t.detach())
            model._hard_pair_text_pending["keys"].append(_hpt_key)
            if global_t is not None and int(global_t.size(0)) == int(txt_tokens.size(0)):
                model._hard_pair_text_pending["teacher"].append(global_t.detach())
        _auto_ctx = (torch.autocast(device_type=device.type, enabled=False)
                     if device.type in ("cuda", "cpu") else nullcontext())
        _key_source = str(getattr(cfg, "sample_contrast_key_source", "online"))
        with _auto_ctx:
            if _key_source == "target" and _sc_w > 0.0:
                if _sa_w > 0.0:
                    raise ValueError(
                        "sample_contrast_key_source=target 不与 sample anti 混用")
                if _tgt_w > 0.0 and global_i is not None:
                    # 教师 pooler 对 online/target 相同（冻结塔），key 与 query 同源。
                    target_pool_i, target_pool_t = global_i, global_t
                else:
                    target_pool_i = sample_pooled(model, img_tgt, img_tgt_valid)
                    target_pool_t = sample_pooled(model, txt_tgt, txt_tgt_valid)
                (sample_contrast, sample_contrast_anti, sample_info,
                 _pending_i, _pending_t) = target_key_contrast_loss(
                    getattr(model, "sample_contrast", None), pool_i, pool_t,
                    target_pool_i, target_pool_t, paired,
                    model.sample_queue_image, model.sample_queue_text,
                    temperature=float(getattr(cfg, "sample_contrast_temperature", 0.07)),
                    bias=float(getattr(cfg, "sample_contrast_bias", -10.0)),
                    min_queue=int(getattr(cfg, "sample_contrast_min_queue", 32)),
                    loss_mode=str(getattr(cfg, "sample_contrast_loss", "infonce")),
                    center=bool(getattr(cfg, "sample_contrast_center", False)),
                    anti_weight=float(getattr(
                        cfg, "sample_contrast_anti_weight", 0.0) or 0.0),
                    anti_gamma=float(getattr(
                        cfg, "sample_contrast_anti_gamma", 1.0)),
                    anti_cov_weight=float(getattr(
                        cfg, "sample_contrast_anti_cov_weight", 0.0)),
                    anti_min_count=int(getattr(
                        cfg, "sample_contrast_anti_min_count", 32)),
                    anti_eps=float(getattr(
                        cfg, "sample_contrast_anti_eps", 1e-6)))
                if _pending_i.numel():
                    model._sample_pending["image"].append(_pending_i)
                if _pending_t.numel():
                    model._sample_pending["text"].append(_pending_t)
            elif _sc_w > 0.0 or _sa_w > 0.0:
                _cond = getattr(model, "conditional_memory", None)
                if _cond is not None:
                    if _key_source != "online":
                        raise ValueError(
                            "conditional_memory 只支持 sample_contrast_key_source=online")
                    _queue_i = _cond.contrast_queue("image")
                    _queue_t = _cond.contrast_queue("text")
                    _anti_queue_i = _cond.stats_queue("image")
                    _anti_queue_t = _cond.stats_queue("text")
                else:
                    _queue_i = model.sample_queue_image
                    _queue_t = model.sample_queue_text
                    _anti_queue_i = None
                    _anti_queue_t = None
                (sample_contrast, sample_anti, sample_info,
                 _pending_i, _pending_t) = sample_level_losses(
                    getattr(model, "sample_contrast", None), pool_i, pool_t, paired,
                    _queue_i, _queue_t,
                    contrast_weight=_sc_w, anti_weight=_sa_w,
                    temperature=float(getattr(cfg, "sample_contrast_temperature", 0.07)),
                    bias=float(getattr(cfg, "sample_contrast_bias", -10.0)),
                    min_queue=int(getattr(cfg, "sample_contrast_min_queue", 32)),
                    var_gamma=float(getattr(cfg, "sample_anticollapse_var_gamma", 1.0)),
                    cov_weight=float(getattr(cfg, "sample_anticollapse_cov_weight", 1.0)),
                    min_count=int(getattr(cfg, "sample_anticollapse_min_count", 16)),
                    eps=float(getattr(cfg, "sample_anticollapse_eps", 1e-6)),
                    loss_mode=str(getattr(cfg, "sample_contrast_loss", "infonce")),
                    anti_queue_i=_anti_queue_i,
                    anti_queue_t=_anti_queue_t,
                    center=bool(getattr(cfg, "sample_contrast_center", False)))
                if _pending_i.numel():
                    model._sample_pending["image"].append(_pending_i)
                if _pending_t.numel():
                    model._sample_pending["text"].append(_pending_t)
                if _sm_w > 0.0:
                    if _cond is None:
                        raise ValueError(
                            "source_margin_weight>0 需要 conditional_memory")
                    _cf_i, _cf_ti = _cond.cf_negatives_with_teacher("image")
                    _cf_t, _cf_tt = _cond.cf_negatives_with_teacher("text")
                    source_margin, source_margin_info = source_margin_loss(
                        getattr(model, "sample_contrast", None),
                        pool_i, pool_t, paired,
                        _cf_i, _cf_t,
                        margin=float(getattr(cfg, "source_margin_margin", 0.1)),
                        mode=str(getattr(cfg, "source_margin_mode", "both")),
                        query_teacher_i=global_i,
                        query_teacher_t=global_t,
                        neg_i_teacher=_cf_ti, neg_t_teacher=_cf_tt,
                        teacher_fn_tau=float(getattr(
                            cfg, "teacher_audit_fn_tau", 0.9)),
                        teacher_gate=bool(getattr(
                            cfg, "source_margin_teacher_gate", True)))
            if _sw_w > 0.0:
                local_i = pool_i.float()[paired]
                local_t = pool_t.float()[paired]
                n_local = int(local_i.size(0))
                if n_local:
                    prev_i = (torch.cat(model._sample_step_rows["image"], dim=0)
                              if model._sample_step_rows["image"]
                              else local_i.new_zeros((0, local_i.size(1))))
                    prev_t = (torch.cat(model._sample_step_rows["text"], dim=0)
                              if model._sample_step_rows["text"]
                              else local_t.new_zeros((0, local_t.size(1))))
                    win_i = torch.cat([prev_i, local_i], dim=0)
                    win_t = torch.cat([prev_t, local_t], dim=0)
                    _wg = float(getattr(cfg, "sample_anticollapse_var_gamma", 1.0))
                    _wc = float(getattr(cfg, "sample_anticollapse_cov_weight", 1.0))
                    _wm = int(getattr(cfg, "sample_window_min_count", 2))
                    _we = float(getattr(cfg, "sample_anticollapse_eps", 1e-6))
                    win_loss_i, win_info_i = queue_vicreg(
                        win_i, n_local, _wg, _wc, _wm, _we)
                    win_loss_t, win_info_t = queue_vicreg(
                        win_t, n_local, _wg, _wc, _wm, _we)
                    sample_window_anti = 0.5 * (win_loss_i + win_loss_t)
                    window_info = {
                        "valid": bool(win_info_i["valid"] and win_info_t["valid"]),
                        "image": win_info_i, "text": win_info_t,
                    }
                    model._sample_step_rows["image"].append(local_i.detach())
                    model._sample_step_rows["text"].append(local_t.detach())
        if full_diagnostics:
            if sample_info:
                stats["sample_contrast_valid"] = int(sample_info["contrast_valid"])
                stats["sample_contrast_n_query"] = int(sample_info["contrast_n_query"])
                stats["sample_contrast_n_key"] = int(sample_info["contrast_n_key"])
                stats["sample_queue_image"] = int(sample_info["queue_image"])
                stats["sample_queue_text"] = int(sample_info["queue_text"])
                stats["sample_global_pairs"] = int(sample_info["n_global_pairs"])
                stats["sample_local_pairs"] = int(sample_info["n_local_pairs"])
                stats["sample_contrast_center"] = int(
                    bool(sample_info.get("center", False)))
                stats["sample_contrast_anti_valid"] = int(
                    sample_info["anti_valid"])
                if sample_info.get("center", False):
                    stats["sample_contrast_center_norm_image"] = \
                        sample_info["center_image_norm"]
                    stats["sample_contrast_center_norm_text"] = \
                        sample_info["center_text_norm"]
                if sample_info["contrast_valid"]:
                    stats["sample_contrast_pos_logit"] = sample_info["contrast_pos_logit"]
                    stats["sample_contrast_neg_logit"] = sample_info["contrast_neg_logit"]
                for _mod in ("image", "text"):
                    _cai = (sample_info["anti_image"] if _mod == "image"
                            else sample_info["anti_text"])
                    if not _cai:
                        stats[f"sample_contrast_anti_n_{_mod}"] = 0
                        stats[f"sample_contrast_anti_full_rank_{_mod}"] = 0
                        continue
                    stats[f"sample_contrast_anti_n_{_mod}"] = int(_cai["n"])
                    stats[f"sample_contrast_anti_full_rank_{_mod}"] = int(
                        _cai["full_rank"])
                    if _cai["valid"]:
                        stats[f"sample_contrast_anti_var_{_mod}"] = _cai["var_term"]
                        stats[f"sample_contrast_anti_corr_{_mod}"] = _cai["cov_term"]
                        stats[f"sample_contrast_anti_corr_eff_{_mod}"] = \
                            _cai["cov_weight_effective"]
                        stats[f"sample_contrast_anti_scale_{_mod}"] = _cai["scale"]
                stats["sample_anti_valid"] = int(sample_info["anti_valid"])
                for _mod in ("image", "text"):
                    _ai = (sample_info["anti_image"] if _mod == "image"
                           else sample_info["anti_text"])
                    if not _ai:
                        stats[f"sample_anti_n_{_mod}"] = 0
                        stats[f"sample_anti_full_rank_{_mod}"] = 0
                        continue
                    stats[f"sample_anti_n_{_mod}"] = int(_ai["n"])
                    stats[f"sample_anti_full_rank_{_mod}"] = int(_ai["full_rank"])
                    if _ai["valid"]:
                        stats[f"sample_anti_var_{_mod}"] = _ai["var_term"]
                        stats[f"sample_anti_corr_{_mod}"] = _ai["cov_term"]
                        stats[f"sample_anti_corr_eff_{_mod}"] = _ai["cov_weight_effective"]
                        stats[f"sample_anti_scale_{_mod}"] = _ai["scale"]
            if _sw_w > 0.0:
                stats["sample_window_valid"] = int(window_info["valid"])
                for _mod in ("image", "text"):
                    _wi = window_info[_mod]
                    stats[f"sample_window_n_{_mod}"] = int(_wi.get("n", 0))
                    stats[f"sample_window_full_rank_{_mod}"] = int(
                        _wi.get("full_rank", 0))
                    if _wi.get("valid", False):
                        stats[f"sample_window_var_{_mod}"] = _wi["var_term"]
                        stats[f"sample_window_corr_{_mod}"] = _wi["cov_term"]
                        stats[f"sample_window_corr_eff_{_mod}"] = _wi["cov_weight_effective"]
                        stats[f"sample_window_scale_{_mod}"] = _wi["scale"]
            _cond_diag = getattr(model, "conditional_memory", None)
            if _cond_diag is not None:
                stats.update(_cond_diag.diagnostics())
            if _sm_w > 0.0:
                stats["source_margin_valid"] = int(
                    source_margin_info.get("valid", False))
                stats["source_margin_n_query"] = int(
                    source_margin_info.get("n_query", 0))
                stats["source_margin_n_neg_image"] = int(
                    source_margin_info.get("n_neg_image", 0))
                stats["source_margin_n_neg_text"] = int(
                    source_margin_info.get("n_neg_text", 0))
                if source_margin_info.get("valid", False):
                    for _k in ("txt_from_img", "img_from_txt",
                               "pos_sim_t2i", "neg_sim_t2i",
                               "pos_sim_i2t", "neg_sim_i2t",
                               "teacher_gate", "teacher_blocked_t2i",
                               "teacher_blocked_i2t",
                               "teacher_available_t2i",
                               "teacher_available_i2t"):
                        _v = source_margin_info.get(_k)
                        if _v is not None:
                            stats[f"source_margin_{_k}"] = _v
    escape_loss = torch.zeros((), device=device)
    align_higher = torch.zeros((), device=device)
    if full_diagnostics:
        stats["cross_txt_ce_tokens_last_microbatch"] = int(
            cross_ce_valid.sum().detach().cpu())
        stats["cross_txt_dense_ce"] = int(_dense_cross_ce)
        stats["cross_txt_content_only_ce"] = int(
            bool(getattr(cfg, "cross_text_content_only_ce", False)))
        stats["cross_cf_valid"] = int(cf_info["valid"])
        if cf_info["valid"]:
            stats["cross_cf_own_ce"] = cf_info["own_ce"]
            stats["cross_cf_other_ce"] = cf_info["other_ce"]
            stats["cross_cf_violation"] = cf_info["x"]
        stats["hard_pair_token_valid"] = int(hp_info.get("valid", False))
        stats["hard_pair_token_n_sources"] = int(hp_info.get("n_sources", 0))
        stats["hard_pair_token_teacher_blocked"] = int(
            hp_info.get("teacher_blocked", 0))
        if hp_info.get("valid", False):
            stats["hard_pair_token_own_ce"] = hp_info.get("own_ce")
            stats["hard_pair_token_other_ce"] = hp_info.get("other_ce")
            stats["hard_pair_token_violation"] = hp_info.get("x")
            stats["hard_pair_token_hard_sim"] = hp_info.get("hard_sim")
        stats["hard_pair_text_token_valid"] = int(hpt_info.get("valid", False))
        stats["hard_pair_text_token_n_sources"] = int(
            hpt_info.get("n_sources", 0))
        stats["hard_pair_text_token_teacher_blocked"] = int(
            hpt_info.get("teacher_blocked", 0))
        if hpt_info.get("valid", False):
            stats["hard_pair_text_token_own_mse"] = hpt_info.get("own_mse")
            stats["hard_pair_text_token_other_mse"] = hpt_info.get("other_mse")
            stats["hard_pair_text_token_violation"] = hpt_info.get("x")
            stats["hard_pair_text_token_hard_sim"] = hpt_info.get("hard_sim")
        stats["cross_ms_valid"] = int(ms_info["valid"])
        stats["cross_ms_sources"] = int(ms_info["sources"])
        if ms_info["valid"]:
            stats["cross_ms_own_weight"] = ms_info["own_weight"]
            other_weights = ms_info["other_weights"] or []
            if other_weights:
                stats["cross_ms_other_weight_mean"] = sum(other_weights) / len(other_weights)
                stats["cross_ms_other_weight_max"] = max(other_weights)
            stats["cross_ms_max_violation"] = ms_info["max_violation"]
        stats["target_logit_valid"] = int(tl_info["valid"])
        if tl_info["valid"]:
            stats["target_logit_own_score"] = tl_info["own_score"]
            stats["target_logit_other_score"] = tl_info["other_score"]
            stats["target_logit_violation"] = tl_info["x"]
            stats["target_logit_own_max_abs"] = tl_info["max_abs_logit"]
            stats["target_logit_other_max_abs"] = tl_info.get("other_max_abs_logit")
        stats["cross_zero_util_valid"] = int(zero_util_info["valid"])
        if zero_util_info["valid"]:
            stats["cross_zero_util_own_ce"] = zero_util_info["own_ce"]
            stats["cross_zero_util_zero_ce"] = zero_util_info["zero_ce"]
            stats["cross_zero_util_violation"] = zero_util_info["x"]
    _esc_w = float(getattr(cfg, "escape_loss_weight", 0.0) or 0.0)
    _higher_w = float(getattr(cfg, "higher_order_weight", 0.0) or 0.0)
    _spec_kind = str(getattr(cfg, "spectral_reg", "none") or "none")
    _tok_spec_w = float(getattr(cfg, "token_spectral_weight", 0.0) or 0.0)
    _trace_w = float(getattr(cfg, "token_trace_weight", 0.0) or 0.0)
    # —— 主干 SSM 选择性扫描谱正则 L_spec（math.md §3.7.4）：软推 Ā=exp(ΔA) 上界远离 1 ——
    #    各 SelectiveSSMBlock 在 forward 时把本层 mean(relu(Ā-(1-γ))²) 存入 .spec_loss；这里聚合。
    #    weight==0 时保持 0，逐字等价旧行为；ssm_selective=False 时无该模块 → 0。
    #    冻结的目标编码器其 spec_loss 不带梯度，求和后只贡献常数（不影响训练梯度）。
    _ssm_spec_w = float(getattr(cfg, "ssm_spec_weight", 0.0) or 0.0)
    ssm_spec = torch.zeros((), device=device)
    if _ssm_spec_w > 0.0:
        from model.encoder import SelectiveSSMBlock
        _specs = [b.spec_loss for b in model.modules()
                  if isinstance(b, SelectiveSSMBlock) and b.spec_loss is not None]
        if _specs:
            ssm_spec = torch.stack(_specs).mean()
    token_between = seq_i if full_diagnostics else None
    if full_diagnostics:
        # 当前 microbatch 的局部分解只作对照；跨 microbatch/DDP 的证据从
        # memory_bank 的 window/EMA 查询，不能把局部 G 当成窗口序列数。
        token_between = {"image": seq_i, "text": seq_t}
    # —— token M̄ 反塌缩：谱势、escape、高阶共用同一次 observe ——
    # 只使用 token_spectral_weight；旧 spectral_weight 已随 align 投影空间删除。
    _token_spec_effective_w = _tok_spec_w
    _rank_adaptive = str(getattr(cfg, "spectral_smallbatch_mode", "full")) == "rank_adaptive"
    if _token_spec_effective_w > 0.0 and _spec_kind != "none":
        if _rank_adaptive:
            _tsp_i, _r_i, _ok_i = rank_adaptive_spectral_from_moments(n_tok_i, C_tok_i)
            _tsp_t, _r_t, _ok_t = rank_adaptive_spectral_from_moments(n_tok_t, C_tok_t)
            if full_diagnostics:
                stats["token_rank_r_img"] = int(_r_i)
                stats["token_rank_r_txt"] = int(_r_t)
                stats["token_rank_target_valid_img"] = int(_ok_i)
                stats["token_rank_target_valid_txt"] = int(_ok_t)
        else:
            _spec_eps = float(getattr(cfg, "spectral_eps", 1e-6))
            _tsp_i = spectral_from_moments(n_tok_i, C_tok_i, _spec_kind, eps=_spec_eps)
            _tsp_t = spectral_from_moments(n_tok_t, C_tok_t, _spec_kind, eps=_spec_eps)
        if bool(getattr(cfg, "token_spectral_pac_ungated", False)):
            # C139: preserve Adapt-M5 lambda, but use equal 1/2 modality
            # coefficients instead of PAC p/(1-p).  This does not affect any
            # other escale/adapt_avg term or the PAC optimizer schedule.
            if getattr(cfg, "adapt_gate_enabled", False):
                token_spectral = 0.5 * (lam_i * _tsp_i + lam_t * _tsp_t)
            else:
                token_spectral = 0.5 * (_tsp_i + _tsp_t)
            if full_diagnostics:
                stats["token_spectral_pac_ungated"] = 1
                stats["token_spectral_gate_img"] = 0.5
                stats["token_spectral_gate_txt"] = 0.5
        else:
            token_spectral = escale(_tsp_i, _tsp_t)
            if full_diagnostics:
                stats["token_spectral_pac_ungated"] = 0
                stats["token_spectral_gate_img"] = float(image_gate)
                stats["token_spectral_gate_txt"] = float(text_gate)

    if joint_window_recorder is not None:
        if not _mbar_enabled:
            raise ValueError("joint-window correction requires enabled M-bar history")
        if _rank_adaptive or _spec_kind != "gauss":
            raise ValueError("joint-window correction supports only full gauss spectral_reg")
        if bool(getattr(cfg, "token_spectral_pac_ungated", False)):
            scales = {
                "image": 0.5 * (lam_i if getattr(cfg, "adapt_gate_enabled", False) else 1.0),
                "text": 0.5 * (lam_t if getattr(cfg, "adapt_gate_enabled", False) else 1.0),
            }
        elif getattr(cfg, "adapt_gate_enabled", False):
            scales = {"image": image_gate * lam_i, "text": text_gate * lam_t}
        else:
            scales = {"image": image_gate, "text": text_gate}
        joint_window_recorder.record_prefix(
            img=img.detach().clone(), txt=txt.detach().clone(), pad_id=pad_id,
            valid_i=valid_i.detach().clone(), valid_t=valid_t.detach().clone(),
            prefixes={"image": (n_tok_i.detach(), mu_tok_i.detach(), C_tok_i.detach()),
                      "text": (n_tok_t.detach(), mu_tok_t.detach(), C_tok_t.detach())},
            modality_scales=scales,
            raw_weight=_tok_spec_w,
            active=bool(_token_spec_effective_w > 0.0 and _spec_kind != "none"))

    if _trace_w > 0.0:
        token_trace = escale(
            excess_trace_energy_from_moments(n_tok_i, C_tok_i),
            excess_trace_energy_from_moments(n_tok_t, C_tok_t),
        )

    _tn_w = float(getattr(cfg, "token_trace_norm_weight", 0.0) or 0.0)
    if _tn_w > 0.0:
        _tn_i, tn_i_ok = trace_normalized_spectral_from_moments(n_tok_i, C_tok_i)
        _tn_t, tn_t_ok = trace_normalized_spectral_from_moments(n_tok_t, C_tok_t)
        token_trace_norm = escale(_tn_i, _tn_t)
        tn_info = {"img_valid": tn_i_ok, "txt_valid": tn_t_ok}

    _mpr_w = float(getattr(cfg, "token_mpr_weight", 0.0) or 0.0)
    if _mpr_w > 0.0:
        _r_cap = int(getattr(cfg, "token_mpr_r_cap", 32))
        _mpr_eps = float(getattr(cfg, "token_mpr_eps", 1e-12))
        _mpr_i, mi_info = minimum_pr_spectral_from_moments(
            n_tok_i, C_tok_i, r_cap=_r_cap, eps=_mpr_eps)
        _mpr_t, mt_info = minimum_pr_spectral_from_moments(
            n_tok_t, C_tok_t, r_cap=_r_cap, eps=_mpr_eps)
        token_mpr = escale(_mpr_i, _mpr_t)
        mpr_info = {
            "img_r": mi_info["r"], "txt_r": mt_info["r"],
            "img_pr": mi_info["pr"], "txt_pr": mt_info["pr"],
            "img_valid": mi_info["valid"], "txt_valid": mt_info["valid"],
        }

    _corr_w = float(getattr(cfg, "token_corr_weight", 0.0) or 0.0)
    if _corr_w > 0.0:
        _corr_eps = float(getattr(cfg, "token_corr_var_eps", 1e-8))
        _corr_i, ci_info = correlation_spectral_from_moments(
            n_tok_i, C_tok_i, var_eps=_corr_eps)
        _corr_t, ct_info = correlation_spectral_from_moments(
            n_tok_t, C_tok_t, var_eps=_corr_eps)
        token_corr = escale(_corr_i, _corr_t)
        corr_info = {
            "img_m": ci_info["m"], "txt_m": ct_info["m"],
            "img_valid": ci_info["valid"], "txt_valid": ct_info["valid"],
        }

    if full_diagnostics:
        # 必须在各实验项计算后写入；否则 TB 只会记录初始化的 False/0。
        stats["token_trace_norm_valid_img"] = int(tn_info["img_valid"])
        stats["token_trace_norm_valid_txt"] = int(tn_info["txt_valid"])
        for _mod in ("img", "txt"):
            stats[f"token_mpr_r_{_mod}"] = mpr_info[f"{_mod}_r"]
            stats[f"token_mpr_valid_{_mod}"] = int(mpr_info[f"{_mod}_valid"])
            if mpr_info[f"{_mod}_pr"] is not None:
                stats[f"token_mpr_pr_{_mod}"] = mpr_info[f"{_mod}_pr"]
        stats["token_corr_m_img"] = corr_info["img_m"]
        stats["token_corr_m_txt"] = corr_info["txt_m"]
        stats["token_corr_valid_img"] = int(corr_info["img_valid"])
        stats["token_corr_valid_txt"] = int(corr_info["txt_valid"])

    if _within_w > 0.0:
        # 现有实验损失仍只使用当前 microbatch 的 Cw；持久化 W/G 是独立
        # 只读状态，不改变这里的 n、r_w、梯度或权重口径。
        def _within_term(decomp):
            r_w = min(cfg.dim, sum(max(int(n) - 1, 0) for n in decomp["counts"].tolist()))
            if r_w <= 0:
                return decomp["Cw"].sum() * 0.0
            n_w = torch.tensor(float(decomp["n"]), device=device)
            loss, _, _ = rank_adaptive_spectral_from_moments(n_w, decomp["Cw"], r=r_w)
            return loss
        token_within_spectral = escale(_within_term(seq_i), _within_term(seq_t))

    _hsic_w = float(getattr(cfg, "paired_hsic_weight", 0.0) or 0.0)
    if _hsic_w > 0.0 and model.training:
        # 每个 paired sequence 只贡献一个 masked mean；历史 microbatch detach，
        # 当前块保留梯度。全 pad 行不进入，也不通过零向量伪造配对样本。
        pi = masked_token_mean(img_tokens, valid_i)
        pt = masked_token_mean(txt_tokens, valid_t)
        paired = valid_i.any(dim=1) & valid_t.any(dim=1)
        current = torch.stack([pi[paired], pt[paired]], dim=1)  # [g,2,d]
        history = getattr(model, "_paired_hsic_rows", None) or []
        if history:
            old = torch.cat(history, dim=0).detach()
            all_rows = torch.cat([old, current], dim=0) if current.numel() else old
        else:
            all_rows = current
        if current.numel():
            # 仅保存 detach 的当前块；window 复位由 train.py 每步执行。
            model._paired_hsic_rows = history + [current.detach()]
        if all_rows.size(0):
            hsic_input_i = all_rows[:, 0]
            hsic_input_t = all_rows[:, 1]
            hsic_value, hsic_info = paired_hsic_loss(
                hsic_input_i, hsic_input_t,
                explicit_sigma=float(getattr(cfg, "paired_hsic_sigma", 0.0)),
                min_pairs=int(getattr(cfg, "paired_hsic_min_pairs", 3)))
            # HSIC 越大表示配对依赖越强；总损失最小化 -HSIC。
            paired_hsic = -hsic_value
            if full_diagnostics:
                stats["paired_hsic_value"] = hsic_value.detach()
                stats["paired_hsic_g"] = hsic_info["g"]
                stats["paired_hsic_valid"] = int(hsic_info["valid"])
                stats["paired_hsic_sigma2_i"] = hsic_info["sigma2_i"]
                stats["paired_hsic_sigma2_t"] = hsic_info["sigma2_t"]

    if _esc_w > 0.0:
        tau = float(getattr(cfg, "escape_loss_tau", 1.0) or 1.0)
        _esc_i = var_from_moments(n_tok_i, C_tok_i, tau=tau) * (n_tok_i >= 2.0)
        _esc_t = var_from_moments(n_tok_t, C_tok_t, tau=tau) * (n_tok_t >= 2.0)
        escape_loss = adapt_avg(_esc_i, _esc_t)

    if _higher_w > 0.0:
        _h_mode = str(getattr(cfg, "higher_order_target_mode", "plug_in"))
        _h_gate = bool(getattr(cfg, "higher_order_joint_gate", False))
        _target_i, _h_ok_i, _h_reason_i = higher_order_target(n_tok_i, _h_mode)
        _target_t, _h_ok_t, _h_reason_t = higher_order_target(n_tok_t, _h_mode)
        _ah_i = higher_order_from_moments(
            n_tok_i, M4_tok_i, valid=hv_tok_i, target=_target_i, joint_gate=_h_gate)
        _ah_t = higher_order_from_moments(
            n_tok_t, M4_tok_t, valid=hv_tok_t, target=_target_t, joint_gate=_h_gate)
        align_higher = adapt_avg(_ah_i, _ah_t)
        if full_diagnostics:
            stats["higher_order_target_img"] = _target_i
            stats["higher_order_target_txt"] = _target_t
            stats["higher_order_joint_valid_img"] = int(_h_ok_i)
            stats["higher_order_joint_valid_txt"] = int(_h_ok_t)
            stats["higher_order_gate_img"] = (
                0.0 if _h_gate and not _h_ok_i else float(hv_tok_i.detach().cpu()))
            stats["higher_order_gate_txt"] = (
                0.0 if _h_gate and not _h_ok_t else float(hv_tok_t.detach().cpu()))
            stats["higher_order_reason_img"] = _h_reason_i
            stats["higher_order_reason_txt"] = _h_reason_t

    # —— 冻结锚点 Gram：只由权重和 anchor 是否存在决定，不再要求 dinov3 ——
    gram_i = gram_t = torch.zeros((), device=device)
    if (float(getattr(cfg, "gram_anchor_weight", 0.0) or 0.0) > 0.0
            and img_anchor is not None and txt_anchor is not None):
        gram_i = gram_anchor_loss(
            img_tokens, img_anchor, cfg.gram_max_tokens, valid=valid_i)
        gram_t = gram_anchor_loss(
            txt_tokens, txt_anchor, cfg.gram_max_tokens, valid=valid_t)
    token_anchor_i = token_anchor_t = torch.zeros((), device=device)
    if _token_anchor_w > 0.0:
        if img_anchor is None or txt_anchor is None:
            raise ValueError("token_anchor_weight>0 需要有效冻结 anchor 前向")
        token_anchor_i = frozen_token_anchor_loss(img_tokens, img_anchor, valid_i)
        token_anchor_t = frozen_token_anchor_loss(txt_tokens, txt_anchor, valid_t)

    _center_cos_w = float(getattr(cfg, "token_center_cos_weight", 0.0) or 0.0)
    _center_cos_img_w = float(getattr(cfg, "token_center_cos_img_weight", 0.0) or 0.0)
    center_cos_t = torch.zeros((), device=device)
    center_cos_energy_t = torch.zeros((), device=device)
    center_cos_anchor_energy_t = torch.zeros((), device=device)
    center_cos_i = torch.zeros((), device=device)
    center_cos_energy_i = torch.zeros((), device=device)
    center_cos_anchor_energy_i = torch.zeros((), device=device)
    if _center_cos_w > 0.0 or _center_cos_img_w > 0.0:
        if txt_anchor is None or img_anchor is None:
            raise ValueError("token_center_cos_*_weight>0 需要 anchor_frozen=True")
    if _center_cos_w > 0.0:
        center_cos_t, center_cos_energy_t, center_cos_anchor_energy_t = \
            centered_cosine_anchor_loss(txt_ctx, txt_anchor, valid_t, replaced_txt)
    if _center_cos_img_w > 0.0:
        center_cos_i, center_cos_energy_i, center_cos_anchor_energy_i = \
            centered_cosine_anchor_loss(img_ctx, img_anchor, valid_i, img_mask & valid_i)

    front_cos_t = torch.zeros((), device=device)
    front_cos_energy_t = torch.zeros((), device=device)
    front_cos_anchor_energy_t = torch.zeros((), device=device)
    front_cos_i = torch.zeros((), device=device)
    front_cos_energy_i = torch.zeros((), device=device)
    front_cos_anchor_energy_i = torch.zeros((), device=device)
    if _front_center_w > 0.0:
        front_cos_t, front_cos_energy_t, front_cos_anchor_energy_t = \
            centered_cosine_anchor_loss(front_online_t, front_anchor_t, valid_t, valid_t)
    if _front_center_img_w > 0.0:
        front_cos_i, front_cos_energy_i, front_cos_anchor_energy_i = \
            centered_cosine_anchor_loss(front_online_i, front_anchor_i, valid_i, valid_i)

    # C78：与 C16 同一 frontend.norm 捕获点，但使用 C8 的非尺度不变、
    # 锚能量归一化平方残差；不与最终 Z 的 C8 项合并或再次 PAC 门控。
    front_anchor_loss_i = front_anchor_loss_t = torch.zeros((), device=device)
    front_anchor_info = {"img": {}, "txt": {}}
    if _front_anchor_w > 0.0:
        if front_online_t is None or front_anchor_t is None:
            raise ValueError("C78 文本项需要同次在线/anchor frontend 输出")
        front_anchor_loss_t, front_anchor_info["txt"] = centered_anchor_normalized_loss(
            front_online_t, front_anchor_t, valid_t,
            min_energy=float(getattr(cfg, "token_center_anchor_min_energy", 0.01)))
    if _front_anchor_img_w > 0.0:
        if front_online_i is None or front_anchor_i is None:
            raise ValueError("C78 图像项需要同次在线/anchor frontend 输出")
        front_anchor_loss_i, front_anchor_info["img"] = centered_anchor_normalized_loss(
            front_online_i, front_anchor_i, valid_i,
            min_energy=float(getattr(cfg, "token_center_anchor_min_energy", 0.01)))

    center_anchor_i = center_anchor_t = torch.zeros((), device=device)
    center_anchor_info = {"img": {}, "txt": {}}
    if _center_anchor_w > 0.0:
        if img_anchor is None or txt_anchor is None:
            raise ValueError("token_center_anchor_weight>0 需要有效冻结 anchor 前向")
        _ca_min_e = float(getattr(cfg, "token_center_anchor_min_energy", 0.01))
        center_anchor_i, center_anchor_info["img"] = centered_anchor_normalized_loss(
            img_tokens, img_anchor, valid_i, min_energy=_ca_min_e)
        center_anchor_t, center_anchor_info["txt"] = centered_anchor_normalized_loss(
            txt_tokens, txt_anchor, valid_t, min_energy=_ca_min_e)

    # —— §2.2.33 逐序列 token 居中方差下限（VICReg 式；只做序列内统计）——
    token_var_i = token_var_t = torch.zeros((), device=device)
    token_var_info = {"img": {}, "txt": {}}
    _var_w = float(getattr(cfg, "token_var_weight", 0.0) or 0.0)
    if _var_w > 0.0:
        _v_gamma_i = float(getattr(cfg, "token_var_gamma_img", 0.2))
        _v_gamma_t = float(getattr(cfg, "token_var_gamma_txt", 0.1))
        _v_eps = float(getattr(cfg, "token_var_eps", 1e-6))
        token_var_i, token_var_info["img"] = token_variance_floor_loss(
            img_tokens, valid_i, gamma=_v_gamma_i, eps=_v_eps)
        token_var_t, token_var_info["txt"] = token_variance_floor_loss(
            txt_tokens, valid_t, gamma=_v_gamma_t, eps=_v_eps)

    c17_i = c17_t = torch.zeros((), device=device)
    c17_info = {"img": {}, "txt": {}}
    if _c17_w > 0.0 or _c17_img_w > 0.0:
        if img_anchor is None or txt_anchor is None:
            raise ValueError("token_c17_*_weight>0 需要有效冻结 anchor 前向")
        c17_kwargs = dict(
            rho=float(getattr(cfg, "token_c17_rho", 0.01)),
            r_cap=int(getattr(cfg, "token_c17_r_cap", 16)),
            eps=float(getattr(cfg, "token_c17_eps", 1e-12)),
        )
        if _c17_img_w > 0.0:
            c17_i, c17_info["img"] = whitened_anchor_projection_loss(
                img_tokens, img_anchor, valid_i, **c17_kwargs)
        if _c17_w > 0.0:
            c17_t, c17_info["txt"] = whitened_anchor_projection_loss(
                txt_tokens, txt_anchor, valid_t, **c17_kwargs)

    center_pr_i = center_pr_t = torch.zeros((), device=device)
    center_pr_info = {"img": {}, "txt": {}}
    _center_pr_w = float(getattr(cfg, "token_center_pr_weight", 0.0) or 0.0)
    if _center_pr_w > 0.0:
        _pr_r_cap = int(getattr(cfg, "token_center_pr_r_cap", 4))
        _pr_low = float(getattr(cfg, "token_center_pr_energy_low", 0.01))
        _pr_high = float(getattr(cfg, "token_center_pr_energy_high", 0.03))
        _pr_eps = float(getattr(cfg, "token_center_pr_eps", 1e-12))
        center_pr_i, center_pr_info["img"] = sequence_energy_gated_pr_loss(
            img_tokens, valid_i, r_cap=_pr_r_cap, energy_low=_pr_low,
            energy_high=_pr_high, eps=_pr_eps)
        center_pr_t, center_pr_info["txt"] = sequence_energy_gated_pr_loss(
            txt_tokens, valid_t, r_cap=_pr_r_cap, energy_low=_pr_low,
            energy_high=_pr_high, eps=_pr_eps)

    c9_i = c9_t = torch.zeros((), device=device)
    c9_info = {"img": {}, "txt": {}}
    if _c9_w > 0.0:
        if img_anchor is None or txt_anchor is None:
            raise ValueError("token_c9_weight>0 需要有效冻结 anchor 前向")
        c9_kwargs = dict(
            r_cap=int(getattr(cfg, "token_c9_r_cap", 16)),
            eta=float(getattr(cfg, "token_c9_eta", 0.125)),
            r99_fraction=float(getattr(cfg, "token_c9_r99_fraction", 0.99)),
            min_anchor_energy=float(getattr(cfg, "token_c9_min_anchor_energy", 0.01)),
            energy_low=float(getattr(cfg, "token_c9_energy_low", 0.01)),
            energy_high=float(getattr(cfg, "token_c9_energy_high", 0.03)),
            eps=float(getattr(cfg, "token_c9_eps", 1e-12)),
        )
        c9_i, c9_info["img"] = anchor_spectral_interpolation_loss(
            img_tokens, img_anchor, valid_i, **c9_kwargs)
        c9_t, c9_info["txt"] = anchor_spectral_interpolation_loss(
            txt_tokens, txt_anchor, valid_t, **c9_kwargs)

    mid_cos_i = mid_cos_t = torch.zeros((), device=device)
    if _mid_cos_w > 0.0:
        if mid_online_i is None or mid_anchor_i is None:
            raise ValueError("token_mid_cos_weight>0 需要同次在线/锚 block 输出")
        mid_cos_i = cosine_loss(mid_online_i, mid_anchor_i.detach(), valid=valid_i)
        mid_cos_t = cosine_loss(mid_online_t, mid_anchor_t.detach(), valid=valid_t)

    c10_i = c10_t = torch.zeros((), device=device)
    c10_info = {"img": {}, "txt": {}}
    _c10_w = float(getattr(cfg, "token_c10_weight", 0.0) or 0.0)
    if _c10_w > 0.0:
        c10_kwargs = dict(
            alpha=float(getattr(cfg, "token_c10_alpha", 0.02)),
            r_cap=int(getattr(cfg, "token_c10_r_cap", 16)),
            eps=float(getattr(cfg, "token_c10_eps", 1e-12)),
        )
        c10_i, c10_info["img"] = weak_direction_floor_loss(
            img_tokens, valid_i, **c10_kwargs)
        c10_t, c10_info["txt"] = weak_direction_floor_loss(
            txt_tokens, valid_t, **c10_kwargs)

    # 交叉掩码：复用共同 Z reader，不要求图文等长；目标为 stop-gradient target Z。
    cross_pred_i = torch.zeros((), device=device)
    cross_pred_t = torch.zeros((), device=device)
    pred_i = pred_t = None
    cross_center_i = torch.zeros((), device=device)
    cross_center_t = torch.zeros((), device=device)
    stat_pred_i = stat_pred_t = torch.zeros((), device=device)
    stat_pred_raw_i = stat_pred_raw_t = torch.zeros((), device=device)
    stat_pred_info = {"img": {}, "txt": {}}
    _sp_w = float(getattr(cfg, "stat_pred_weight", 0.0) or 0.0)
    _sp_iw = float(getattr(cfg, "stat_pred_img_weight", 0.0) or 0.0)
    if _sp_w > 0.0 or _sp_iw > 0.0:
        if getattr(model, "stat_predictors", None) is None:
            raise ValueError("stat_pred_weight>0 requires initialized stat_predictors")
        from model.stat_prediction import coordinate_indices
        rank = int(cfg.stat_pred_rank)
        num_coords = rank * (rank + 1) // 2
        hidden_ratio = float(getattr(cfg, "stat_pred_hidden_ratio", 0.5))
        for mod, enabled, ctx_z, ctx_valid, tgt_z, tgt_valid in (
                ("txt", _sp_w > 0.0, txt_ctx, valid_t, txt_tgt, txt_tgt_valid),
                ("img", _sp_iw > 0.0, img_ctx, valid_i, img_tgt, img_tgt_valid)):
            if not enabled:
                continue
            q = getattr(model, f"stat_q_{'text' if mod == 'txt' else 'image'}")
            ctx_s, ctx_mean, ctx_n = projected_covariance_stats(ctx_z, ctx_valid, q)
            tgt_s, _tgt_mean, tgt_n = projected_covariance_stats(tgt_z, tgt_valid, q)
            hidden = sample_coordinate_mask(ctx_s.size(0), num_coords, hidden_ratio, device)
            valid_rows = (ctx_n >= 2) & (tgt_n >= 2)
            predictor = model.stat_predictors["text" if mod == "txt" else "image"]
            raw, info = masked_stat_prediction_loss(
                predictor, ctx_s, ctx_mean, ctx_n, tgt_s, valid_rows, hidden)
            info["mean_target_var"] = float(
                tgt_s[:, coordinate_indices(rank, device)[0]
                      == coordinate_indices(rank, device)[1]].mean().detach())
            stat_pred_info[mod] = info
            if mod == "txt":
                stat_pred_raw_t = raw
                stat_pred_t = _sp_w * raw
            else:
                stat_pred_raw_i = raw
                stat_pred_i = _sp_iw * raw
    img_drop_query = txt_drop_query = False
    cm_target_valid_i = torch.zeros_like(valid_i, dtype=torch.bool)
    cm_target_valid_t = torch.zeros_like(valid_t, dtype=torch.bool)
    _center_w = float(getattr(cfg, "cross_pred_center_weight", 0.0) or 0.0)
    center_info_i = {"count": 0, "valid": False, "target_residual_norm_mean": 0.0}
    center_info_t = dict(center_info_i)
    if cfg.cross_mask:
        cm_ratio = cross_mask_ratio(
            step, total_steps, cfg.cross_mask_ratio_start, cfg.cross_mask_ratio_end)
        cm_img_mask = mask_patches(batch, cfg.n_patches, cm_ratio, device)
        cm_txt_masked = mask_text(txt, mask_id, cm_ratio, device, pad_id=pad_id)
        cm_src_i, cm_valid_i = model.image_online(img, mask=cm_img_mask)
        cm_src_t, cm_valid_t = model.text_online(cm_txt_masked, pad_id=pad_id)
        cm_q_i, cm_q_t = cm_src_i, cm_src_t
        # C70 的目标集合独立于 query/source valid。legacy 保持全部 valid；
        # ctx/alternate 只监督本次 cross-prediction 实际 mask 的位置。
        cm_target_valid_i = cm_valid_i
        cm_target_valid_t = cm_valid_t
        query_mode = str(getattr(cfg, "cross_pred_query_mode", "legacy"))
        c70_mode = query_mode != "legacy"
        img_drop_query = txt_drop_query = False
        if c70_mode:
            cm_target_valid_i = cm_valid_i & cm_img_mask
            cm_target_valid_t = valid_t & (txt != cm_txt_masked)
            if query_mode == "alternate":
                img_drop_query, txt_drop_query = cross_pred_query_drop(
                    query_mode, global_micro_step)
            # ctx 控制始终使用第二次随机上下文，不受 CE 的全 mask 开关影响。
            if img_drop_query:
                # 与前面的图像 CE 全 mask query 完全相同，复用编码和计算图。
                cm_q_i = img_cross_q
            if txt_drop_query:
                if getattr(cfg, "cross_text_all_mask_query", False):
                    cm_q_t = txt_cross_ctx
                else:
                    all_txt_mask = txt.masked_fill(valid_t, mask_id)
                    cm_q_t, _ = model.text_online(all_txt_mask, pad_id=pad_id)
        elif getattr(cfg, "cross_text_all_mask_query", False):
            # query 与 source 必须分开：只把目标侧 query 全 mask，源上下文
            # 仍保留上面的随机掩码；否则会意外同时移除两侧源信息。
            # CE 分支已经编码过完全相同的全 mask query，直接复用其 Z 与计算图，
            # 避免每个 microbatch 再跑一次图像/文本编码器；两个损失的梯度在同一
            # 图上累加，与两次确定性前向后分别反传等价（编码器无 dropout）。
            cm_q_i = img_cross_q
            cm_q_t = txt_cross_ctx
        # C49：reader 按“目标 query 模态→源模态”命名。预测图像 target 时
        # 必须用 img_from_txt(image_q, text_src)，文本 target 反之；不能因
        # 两个 reader 同构而互换，否则参数会学习相反的 query/source 角色。
        cm_read_i = model.img_from_txt(
            cm_q_i, cm_src_t, q_valid=cm_valid_i, source_valid=cm_valid_t)
        cm_read_t = model.txt_from_img(
            cm_q_t, cm_src_i, q_valid=cm_valid_t, source_valid=cm_valid_i)
        pred_i = model.predictor(cm_read_i)
        pred_t = model.predictor(cm_read_t)
        # C75-J1a：距离与目标集合正交；legacy 下仍为全部 valid 位置。
        _cp_loss_kind = str(getattr(cfg, "cross_pred_loss", "cosine"))
        if _cp_loss_kind == "l1":
            cp_loss = masked_l1_loss
        elif _cp_loss_kind == "cosine":
            cp_loss = cosine_loss
        else:
            raise ValueError("cross_pred_loss 只支持 cosine|l1")
        cross_pred_i = cp_loss(pred_i, img_tgt, valid=cm_target_valid_i)
        cross_pred_t = cp_loss(pred_t, txt_tgt, valid=cm_target_valid_t)
        if _center_w > 0.0:
            cross_center_i, center_info_i = centered_prediction_loss(
                pred_i, img_tgt, valid=cm_target_valid_i,
                eps=float(getattr(cfg, "cross_pred_center_eps", 1e-6)))
            cross_center_t, center_info_t = centered_prediction_loss(
                pred_t, txt_tgt, valid=cm_target_valid_t,
                eps=float(getattr(cfg, "cross_pred_center_eps", 1e-6)))
        else:
            center_info_i = {"count": 0, "valid": False, "target_residual_norm_mean": 0.0}
            center_info_t = dict(center_info_i)
    if full_diagnostics:
        stats["cross_pred_center_n_img"] = center_info_i["count"]
        stats["cross_pred_center_n_txt"] = center_info_t["count"]
        stats["cross_pred_center_valid_img"] = int(center_info_i["valid"])
        stats["cross_pred_center_valid_txt"] = int(center_info_t["valid"])
        stats["cross_pred_center_target_norm_img"] = center_info_i["target_residual_norm_mean"]
        stats["cross_pred_center_target_norm_txt"] = center_info_t["target_residual_norm_mean"]

    # —— PSCO 算子（§3.7.3 + §3.7）：防塌缩五道 + 推理两目标（L_stop / L_consist）——
    psi_readout_i = psi_readout_t = torch.zeros((), device=device)
    psi_var_i = psi_var_t = torch.zeros((), device=device)
    psi_stop_i = psi_stop_t = torch.zeros((), device=device)
    psi_consist_i = psi_consist_t = torch.zeros((), device=device)
    psi_gen_i = psi_gen_t = torch.zeros((), device=device)
    psi_h_var_i = psi_h_var_t = torch.zeros((), device=device)
    psi_h_cov_i = psi_h_cov_t = torch.zeros((), device=device)
    psi_nontriv_i = psi_nontriv_t = torch.zeros((), device=device)
    if cfg.psi_enabled and model.psi_layer is not None:
        p = psi_losses(model, img_tokens, txt_tokens, img_ctx, txt_ctx, img_tgt, txt_tgt,
                       img_valid=valid_i, txt_valid=valid_t)
        psi_readout_i, psi_readout_t = p["readout_i"], p["readout_t"]
        psi_var_i, psi_var_t = p["var_i"], p["var_t"]
        psi_stop_i, psi_stop_t = p["stop_i"], p["stop_t"]
        psi_consist_i, psi_consist_t = p["consist_i"], p["consist_t"]
        psi_h_var_i, psi_h_var_t = p["h_var_i"], p["h_var_t"]
        psi_h_cov_i, psi_h_cov_t = p["h_cov_i"], p["h_cov_t"]
        psi_nontriv_i, psi_nontriv_t = p["nontriv_i"], p["nontriv_t"]
        img_ctx_star, txt_ctx_star = p["img_ctx_star"], p["txt_ctx_star"]
        # §3.9 生成 = D(Ψ(Z))：把算子不动点 Z*=Ψ(Z_ctx)（掩码上下文的完成）解码回目标。
        # L1 效率：gates["psi_change"]==0（S1/S2，t<curriculum_s3_start）时总损失此项乘 0
        # （L633），跳过 decoder 前向 + mse/ce——损失值与梯度完全等价（psi_gen_i/t 已初始化为
        # 0 张量，0*gate(0)≡0；不构建计算图 ⇒ 反向也不遍历该分支）。S3 门控开启后照常计算。
        if gates["psi_change"] > 0:
            img_gen = model.image_decoder(img_ctx_star, valid=valid_i)
            psi_gen_i = image_reconstruction_mse(cfg, img_gen, img)
            psi_gen_t, _, _ = text_reconstruction_loss(
                model.text_decoder, txt_ctx_star, txt, pad_id, source_is_text=True,
                valid=valid_t,
            )

    # —— Flow Matching（§4.1.2 + §4.1.8）：curriculum 门控（flow_in_pretrain=False 时主预训不计）——
    flow_i = flow_t = torch.zeros((), device=device)
    flow_cond_i = flow_cond_t = torch.zeros((), device=device)
    if cfg.flow_enabled and model.velocity is not None and gates["flow"] > 0:
        flow_i = flow_loss(model.velocity, img_tgt, target_valid=valid_i)
        flow_t = flow_loss(model.velocity, txt_tgt, target_valid=valid_t)
        if cfg.flow_cond_enabled:
            # c=源模态目标/条件 token，z1=目标模态；source/target 分别排除 pad。
            flow_cond_i = conditional_flow_loss(
                model.velocity, txt_tgt, img_tgt,
                source_valid=valid_t, target_valid=valid_i)
            flow_cond_t = conditional_flow_loss(
                model.velocity, img_tgt, txt_tgt,
                source_valid=valid_i, target_valid=valid_t)

    # —— EBReg 反塌缩 score 场（§2.2.9 速度-分数对偶）：复用 Flow 速度场主干 + score 头 ——
    # DSM 训 score 头拟合 Z 的 score（z detach，只训 score 网络）；entropy_max 把 encoder 的 Z
    # 推向最大熵目标 N(0,I)（s detach，只训 encoder）。主预训阶段启用（表征层反塌缩，与
    # VICReg/Gram-anchoring 同层）；Flow 生成仍在 S4 冻结 E 单独训速度头（共享主干不冲突）。
    score_dsm_i = score_dsm_t = torch.zeros((), device=device)
    score_anchor_i = score_anchor_t = torch.zeros((), device=device)
    if (cfg.score_enabled and model.velocity is not None and model.velocity.score_enabled
            and (cfg.score_dsm_weight > 0 or cfg.score_anchor_weight > 0)):
        _score_valid_i = valid_i if getattr(cfg, "score_valid_mask", False) else None
        _score_valid_t = valid_t if getattr(cfg, "score_valid_mask", False) else None
        score_dsm_i = denoising_score_loss(
            model.velocity, img_tokens, cfg.score_sigma_min, cfg.score_sigma_max,
            valid=_score_valid_i)
        score_dsm_t = denoising_score_loss(
            model.velocity, txt_tokens, cfg.score_sigma_min, cfg.score_sigma_max,
            valid=_score_valid_t)
        # L1 效率：gates["score_anchor"]==0（t<score_anchor_start）时总损失此项乘 0
        # （L637），跳过 score 头前向——损失值与梯度等价（score_anchor_i/t 已初始化为 0）。
        # 门控=1 后照常计算。DSM 不受影响（始终是表征层反塌缩主信号）。
        if gates["score_anchor"] > 0:
            score_anchor_i = score_anchor_loss(
                img_tokens, model.velocity.score, cfg.score_anchor_sigma,
                valid=_score_valid_i)
            score_anchor_t = score_anchor_loss(
                txt_tokens, model.velocity.score, cfg.score_anchor_sigma,
                valid=_score_valid_t)
        if full_diagnostics:
            stats["score_valid_mask"] = int(bool(getattr(cfg, "score_valid_mask", False)))

    # —— token IPR 诊断：只在完整诊断步按已采集的 detach token 行估计 ——
    # B=2 时单 microbatch 居中恒为秩 1，IPR≡1 是测量假象；窗口内先前 microbatch 的
    # detach token 与当前 token 拼接后再计算。IPR 已不参与损失，非诊断步无需保存
    # 完整 token 副本或计算 Gram。缓冲由 train.py 每 optimizer step 清空。
    token_rank_i = token_rank_t = None
    if full_diagnostics:
        # IPR 的每一行必须是有效内容 token；文本 pad 先剔除，不能进入当前
        # Gram 或跨 microbatch buffer。图像无 pad，按完整样本序列展平。
        img_tok_flat = valid_token_rows(img_tokens.detach(), valid_i)
        txt_tok_flat = valid_token_rows(txt_tokens.detach(), valid_t)
        tok_buf_i = getattr(model, "_ac_buf_tok_i", None) or []
        tok_buf_t = getattr(model, "_ac_buf_tok_t", None) or []
        tok_pool_i = torch.cat([*tok_buf_i, img_tok_flat], dim=0) if tok_buf_i else img_tok_flat
        tok_pool_t = torch.cat([*tok_buf_t, txt_tok_flat], dim=0) if tok_buf_t else txt_tok_flat
        if tok_pool_i.size(0) >= 3:
            token_rank_i = token_ipr_evidence(tok_pool_i)
        if tok_pool_t.size(0) >= 3:
            token_rank_t = token_ipr_evidence(tok_pool_t)
        model._ac_buf_tok_i = tok_buf_i + [img_tok_flat.clone()]
        model._ac_buf_tok_t = tok_buf_t + [txt_tok_flat.clone()]

    # —— 组装总损失：PAC 模态门控（mscale）× 课程阶段门控（gates）——
    # base 只缓存已经算过的张量组合，不重复执行任何编码器/解码器前向。total 保持原有
    # 分组与相加顺序；return_contrib 时另生成逐模态、实际加权后的 detached 归因表。
    world = ddp_world_size()
    _pc_warmup = int(getattr(cfg, "paired_contrast_warmup_steps", 100) or 0)
    if _pc_warmup > 0:
        _pc_ramp = min(1.0, max(0, int(step or 1)) / float(_pc_warmup))
    else:
        _pc_ramp = 1.0
    base = {
        "jepa": cfg.jepa_weight * mscale(jepa_i, jepa_t),
        "recon": cfg.recon_weight * mscale(recon_img_self, recon_txt_self),
        "image_flow": _image_flow_w * image_flow_raw,
        "cross": (cfg.cross_weight * image_gate * recon_img_cross
                  + float(getattr(cfg, "cross_txt_weight", None)
                          if getattr(cfg, "cross_txt_weight", None) is not None
                          else cfg.cross_weight) * text_gate * recon_txt_cross),
        "cross_cf": _cf_w * text_gate * cross_cf_loss,
        "hard_pair_token": _hp_w * text_gate * hard_pair_token_loss,
        "hard_pair_text_token": (
            _hpt_w * image_gate * hard_pair_text_token_loss),
        "target_logit": _tl_w * text_gate * target_logit_loss,
        "cross_ms": _ms_w * text_gate * cross_ms_loss,
        "cross_zero_util": _zero_util_w * zero_util_loss,
        "native_pool": _np_w * native_pool_loss,
        "native_pool_residual": _np_rw * native_pool_residual_loss,
        "native_token": _nt_w * native_token_loss,
        "teacher_token_anchor": _tta_w * teacher_token_anchor,
        "teacher_global_pred": _tgp_w * teacher_global_pred,
        "teacher_global_pred_anti": _tgp_anti_w * teacher_global_pred_anti,
        "teacher_key_contrast": _tk_w * (teacher_key_contrast + teacher_key_energy),
        "frozen_bank": _fb_w * frozen_bank,
        "cross_pool_distill": _cpd_w * cross_pool_distill,
        "teacher_memory_distill": _tmd_w * teacher_memory_distill,
        "teacher_cross_gram": _tcg_w * teacher_cross_gram,
        "token_spectral": _token_spec_effective_w * token_spectral,
        "token_trace": _trace_w * token_trace,
        "token_trace_norm": _tn_w * token_trace_norm,
        "token_mpr": _mpr_w * token_mpr,
        "token_corr": _corr_w * token_corr,
        "token_within": _within_w * token_within_spectral,
        "pooled_mean_pr": _pmpr_w * pooled_mean_pr,
        "token_pos_spectral": _pos_w * token_pos_spectral,
        # 辅助函数已分别乘 PR/能量权重；此处只做总损失组装。
        "token_within_pr": token_within_pr,
        "token_pos_pr": token_pos_pr,
        "token_within_energy": token_within_energy,
        "token_pos_energy": token_pos_energy,
        "paired_hsic": _hsic_w * paired_hsic,
        "paired_contrast": _pc_w * _pc_ramp * paired_contrast,
        "caption_bow": _bow_w * caption_bow,
        "sample_contrast": _sc_w * sample_contrast,
        "source_margin": _sm_w * source_margin,
        "sample_contrast_anti": _sca_w * sample_contrast_anti,
        "sample_anti": _sa_w * sample_anti,
        "sample_window_anti": _sw_w * sample_window_anti,
        "escape_loss": _esc_w * escape_loss,
        "align_higher": _higher_w * align_higher,
        "ssm_spec": _ssm_spec_w * ssm_spec,
        "gram_anchor": cfg.gram_anchor_weight * mscale(gram_i, gram_t),
        "token_anchor": _token_anchor_w * mscale(token_anchor_i, token_anchor_t),
        "token_center_anchor": _center_anchor_w * mscale(center_anchor_i, center_anchor_t),
        "token_var": _var_w * mscale(token_var_i, token_var_t),
        "token_center_pr": _center_pr_w * mscale(center_pr_i, center_pr_t),
        "token_c9": _c9_w * mscale(c9_i, c9_t),
        "token_c10": _c10_w * mscale(c10_i, c10_t),
        "token_mid_cos": _mid_cos_w * mscale(mid_cos_i, mid_cos_t),
        "token_direct_ctx": _direct_ctx_w * mscale(direct_ctx_i, direct_ctx_t),
        "token_ctx_recon": _ctx_recon_w * mscale(ctx_recon_i, ctx_recon_t),
        "token_center_cos": _center_cos_w * center_cos_t,
        "token_center_cos_img": _center_cos_img_w * center_cos_i,
        "token_frontend_center_cos": _front_center_w * front_cos_t,
        "token_frontend_center_cos_img": _front_center_img_w * front_cos_i,
        "token_frontend_center_anchor": _front_anchor_w * front_anchor_loss_t,
        "token_frontend_center_anchor_img": _front_anchor_img_w * front_anchor_loss_i,
        "token_c17": _c17_w * c17_t,
        "token_c17_img": _c17_img_w * c17_i,
        "cross_pred": cfg.cross_mask_weight * mscale(cross_pred_i, cross_pred_t),
        "region_jepa": float(getattr(cfg, "region_jepa_weight", 0.0) or 0.0) * region_jepa,
        "stat_pred_img": stat_pred_i,
        "stat_pred_txt": stat_pred_t,
        "cross_center": _center_w * mscale(cross_center_i, cross_center_t),
        "psi_readout": cfg.psi_readout_weight * mscale(psi_readout_i, psi_readout_t),
        "psi_stop": cfg.psi_stop_weight * mscale(psi_stop_i, psi_stop_t),
        "psi_var": cfg.psi_var_weight * escale(psi_var_i, psi_var_t),
        "psi_h_var": cfg.psi_h_var_weight * escale(psi_h_var_i, psi_h_var_t),
        "psi_h_cov": cfg.psi_h_cov_weight * escale(psi_h_cov_i, psi_h_cov_t),
        "psi_consist": cfg.psi_consist_weight * mscale(psi_consist_i, psi_consist_t),
        "psi_nontriv": cfg.psi_nontriv_weight * mscale(psi_nontriv_i, psi_nontriv_t),
        "psi_gen": cfg.psi_gen_weight * mscale(psi_gen_i, psi_gen_t),
        "flow": cfg.flow_weight * mscale(flow_i, flow_t),
        "flow_cond": cfg.flow_cond_weight * mscale(flow_cond_i, flow_cond_t),
        "score_dsm": cfg.score_dsm_weight * mscale(score_dsm_i, score_dsm_t),
        "score_anchor": cfg.score_anchor_weight * mscale(score_anchor_i, score_anchor_t),
    }
    # —— P0 最小 JEPA 阶梯：只保留当前阶段的损失，其余辅助项整体关闭 ——
    _ladder = ladder_gates(getattr(cfg, "ladder_stage", "full"))
    if _ladder != {"image": 1.0, "text": 1.0, "cross": 1.0, "decoder": 1.0}:
        base["jepa"] = cfg.jepa_weight * (
            _ladder["image"] * image_gate * jepa_i
            + _ladder["text"] * text_gate * jepa_t)
        base["recon"] = cfg.recon_weight * mscale(
            _ladder["decoder"] * recon_img_self,
            _ladder["decoder"] * recon_txt_self)
        base["cross"] = _ladder["cross"] * base["cross"]
        if "cross_pred" in base:
            base["cross_pred"] = _ladder["cross"] * base["cross_pred"]
        for _key in list(base):
            if _key not in ("jepa", "recon", "cross", "cross_pred"):
                base[_key] = base[_key] * 0.0
    # 谱势、escape 与高阶项只计算有效 token 空间，并按 DDP 全局矩口径缩放。
    total = (
        base["jepa"]
        + base["recon"]
        + base["image_flow"]
        + base["cross"]
        + world * (
            base["token_spectral"]
            + base["token_trace"]
            + base["token_trace_norm"]
            + base["token_mpr"]
            + base["token_corr"]
            + base["token_within"]
            + base["escape_loss"]
            + base["align_higher"]
        )
        + base["pooled_mean_pr"]      # C103：rank-local 前缀均值，不跨 rank 归并
        + base["token_pos_spectral"]  # rank-local 位置统计，不乘 DDP world size
        + base["token_within_pr"]      # 当前 microbatch W，rank-local，不乘 world
        + base["token_pos_pr"]
        + base["token_within_energy"]
        + base["token_pos_energy"]
        + base["ssm_spec"]
        + base["gram_anchor"]
        + base["token_anchor"]
        + base["token_center_anchor"]  # 当前 microbatch rank-local，不乘 world
        + base["token_var"]            # §2.2.33 逐序列居中方差下限，rank-local
        + base["token_center_pr"]      # 同上；DDP 只归并参数梯度
        + base["token_c9"]             # 逐序列 rank-local token 加权，不自动做 DDP 全局计数
        + base["token_c10"]            # 同为当前 microbatch 逐序列弱方向目标
        + base["token_mid_cos"]        # 中间前端块方向锚，rank-local
        + base["token_direct_ctx"]     # C13：被替换位置 context→target，rank-local
        + base["token_ctx_recon"]      # C14：masked context 的 replaced-only 重建
        + base["token_center_cos"]     # C15：文本居中 context→anchor，rank-local
        + base["token_center_cos_img"]  # C15：图像同构项，独立开关
        + base["token_frontend_center_cos"]  # C16：文本 frontend norm 输出
        + base["token_frontend_center_cos_img"]  # C16：图像 frontend norm 输出
        + base["token_frontend_center_anchor"]  # C78：文本 frontend 锚能量归一化残差
        + base["token_frontend_center_anchor_img"]  # C78：图像同构项，独立开关
        + base["token_c17"]                      # C17：文本 anchor 白化残差，rank-local
        + base["token_c17_img"]                  # C17：图像独立开关
        + base["cross_pred"]
        + base["region_jepa"]
        + base["stat_pred_img"]
        + base["stat_pred_txt"]
        + base["cross_center"]
        + base["cross_cf"]
        + base["hard_pair_token"]
        + base["hard_pair_text_token"]
        + base["target_logit"]
        + base["cross_ms"]
        + text_gate * base["cross_zero_util"]
        + base["native_pool"]
        + base["native_pool_residual"]
        + base["native_token"]
        + base["teacher_token_anchor"]
        + base["teacher_global_pred"]
        + base["teacher_global_pred_anti"]
        + base["teacher_key_contrast"]
        + base["frozen_bank"]
        + base["cross_pool_distill"]
        + base["teacher_memory_distill"]
        + base["teacher_cross_gram"]
        + base["paired_hsic"]  # rank-local 配对统计，不乘 DDP world size
        + base["paired_contrast"]  # 同为 rank-local 窗口配对，不跨 rank 归并
        + base["caption_bow"]      # C209：B=1 有定义的多标签 BCE，不跨 rank 归并
        + base["sample_contrast"]  # 样本级对比；DDP 只平均 local query 梯度
        + base["source_margin"]    # 反事实源 margin；错误源 detach，rank-local
        + base["sample_contrast_anti"]  # P2：target 队列投影后的 VICReg，rank-local
        + base["sample_anti"]      # 样本级队列 VICReg；同样不乘 world size
        + base["sample_window_anti"]  # 当前 step 窗口 VICReg；rank-local
        + base["psi_readout"] * gates["psi_read"]
        + base["psi_stop"] * gates["psi_read"]
        + world * gates["psi_reg"] * (
            base["psi_var"]
            + base["psi_h_var"]
            + base["psi_h_cov"]
        )
        + base["psi_consist"] * gates["psi_change"]
        + base["psi_nontriv"] * gates["psi_change"]
        + base["psi_gen"] * gates["psi_change"]
        + base["flow"]
        + base["flow_cond"]
        + base["score_dsm"]
        + base["score_anchor"] * gates["score_anchor"]
    )
    parts = {
        "jepa": (_ladder["image"] * jepa_i + _ladder["text"] * jepa_t),
        "jepa_img": jepa_i.detach(),
        "jepa_txt": jepa_t.detach() * _ladder["text"],
        "recon_img": recon_img_self * _ladder["decoder"],
        "recon_txt": recon_txt_self * _ladder["decoder"],
        "image_flow": image_flow_raw * (0.0 if _ladder["decoder"] == 0 else 1.0),
        "cross_img": recon_img_cross * _ladder["cross"],
        "cross_txt": recon_txt_cross * _ladder["cross"],
        "cross_cf": cross_cf_loss * _ladder["cross"],
        "hard_pair_token": hard_pair_token_loss * _ladder["cross"],
        "hard_pair_text_token": hard_pair_text_token_loss * _ladder["cross"],
        "target_logit": target_logit_loss * _ladder["cross"],
        "cross_ms": cross_ms_loss * _ladder["cross"],
        "cross_zero_util": zero_util_loss * _ladder["cross"],
        "native_pool": native_pool_loss,
        "native_pool_residual": native_pool_residual_loss,
        "native_token": native_token_loss,
        "teacher_token_anchor": teacher_token_anchor,
        "teacher_global_pred": teacher_global_pred,
        "teacher_global_pred_anti": teacher_global_pred_anti,
        "teacher_key_contrast": teacher_key_contrast + teacher_key_energy,
        "frozen_bank": frozen_bank,
        "cross_pool_distill": cross_pool_distill,
        "teacher_memory_distill": teacher_memory_distill,
        "teacher_cross_gram": teacher_cross_gram,
        "token_spectral": token_spectral,
        "token_trace": token_trace,
        "token_trace_norm": token_trace_norm,
        "token_mpr": token_mpr,
        "token_corr": token_corr,
        "token_within": token_within_spectral,
        "pooled_mean_pr": pooled_mean_pr,
        "token_pos_spectral": token_pos_spectral,
        "token_within_pr": token_within_pr_raw,
        "token_pos_pr": token_pos_pr_raw,
        "token_within_energy": token_within_energy_raw,
        "token_pos_energy": token_pos_energy_raw,
        "paired_hsic": paired_hsic,  # -HSIC；paired_hsic_value 是原始正值
        "paired_contrast": paired_contrast,
        "caption_bow": caption_bow,
        "caption_bow_img": caption_bow_i.detach(),
        "caption_bow_txt": caption_bow_t.detach(),
        "sample_contrast": sample_contrast,
        "source_margin": source_margin,
        "sample_contrast_anti": sample_contrast_anti,
        "sample_anti": sample_anti,
        "sample_window_anti": sample_window_anti,
        "escape_loss": escape_loss, "align_higher": align_higher,
        "ssm_spec": ssm_spec,
        "gram_anchor": gram_i + gram_t,
        "token_anchor": token_anchor_i + token_anchor_t,
        "token_anchor_img": token_anchor_i.detach(),
        "token_anchor_txt": token_anchor_t.detach(),
        "token_center_anchor": center_anchor_i + center_anchor_t,
        "token_var": token_var_i + token_var_t,
        "token_center_anchor_img": center_anchor_i.detach(),
        "token_center_anchor_txt": center_anchor_t.detach(),
        "token_center_pr": center_pr_i + center_pr_t,
        "token_center_pr_img": center_pr_i.detach(),
        "token_center_pr_txt": center_pr_t.detach(),
        "token_c9": c9_i + c9_t,
        "token_c9_img": c9_i.detach(),
        "token_c9_txt": c9_t.detach(),
        "token_c10": c10_i + c10_t,
        "token_c10_img": c10_i.detach(),
        "token_c10_txt": c10_t.detach(),
        "token_mid_cos": mid_cos_i + mid_cos_t,
        "token_mid_cos_img": mid_cos_i.detach(),
        "token_mid_cos_txt": mid_cos_t.detach(),
        "token_direct_ctx": direct_ctx_i + direct_ctx_t,
        "token_direct_ctx_img": direct_ctx_i.detach(),
        "token_direct_ctx_txt": direct_ctx_t.detach(),
        "token_direct_ctx_count_img": (img_mask & valid_i).sum().detach(),
        "token_direct_ctx_count_txt": replaced_txt.sum().detach(),
        "token_ctx_recon": ctx_recon_i + ctx_recon_t,
        "token_ctx_recon_img": ctx_recon_i.detach(),
        "token_ctx_recon_txt": ctx_recon_t.detach(),
        "token_ctx_recon_count_img": (img_mask & valid_i).sum().detach(),
        "token_ctx_recon_count_txt": replaced_txt.sum().detach(),
        "token_center_cos": center_cos_t.detach(),
        "token_center_cos_energy_txt": center_cos_energy_t,
        "token_center_cos_anchor_energy_txt": center_cos_anchor_energy_t,
        "token_center_cos_count_txt": replaced_txt.sum().detach(),
        "token_center_cos_img_raw": center_cos_i.detach(),
        "token_center_cos_energy_img": center_cos_energy_i,
        "token_center_cos_anchor_energy_img": center_cos_anchor_energy_i,
        "token_center_cos_count_img": (img_mask & valid_i).sum().detach(),
        "token_frontend_center_cos": front_cos_t.detach(),
        "token_frontend_center_cos_energy_txt": front_cos_energy_t,
        "token_frontend_center_cos_anchor_energy_txt": front_cos_anchor_energy_t,
        "token_frontend_center_cos_count_txt": valid_t.sum().detach(),
        "token_frontend_center_cos_img_raw": front_cos_i.detach(),
        "token_frontend_center_cos_energy_img": front_cos_energy_i,
        "token_frontend_center_cos_anchor_energy_img": front_cos_anchor_energy_i,
        "token_frontend_center_cos_count_img": valid_i.sum().detach(),
        "token_frontend_center_anchor": front_anchor_loss_t.detach(),
        "token_frontend_center_anchor_img_raw": front_anchor_loss_i.detach(),
        "token_c17": c17_t.detach(),
        "token_c17_img_raw": c17_i.detach(),
        "cross_pred": cross_pred_i + cross_pred_t,
        "region_jepa": region_info["loss"],
        "region_jepa_groups": float(region_info["groups"]),
        "region_jepa_images": float(region_info["images"]),
        "region_jepa_patches": float(region_info["patches"]),
        "region_jepa_valid": float(region_info["valid"]),
        "region_jepa_pred_rms": region_info["pred_rms"],
        "region_jepa_target_rms": region_info["target_rms"],
        "stat_pred": stat_pred_raw_i + stat_pred_raw_t,
        "stat_pred_img": stat_pred_raw_i.detach(),
        "stat_pred_txt": stat_pred_raw_t.detach(),
        "cross_pred_img": cross_pred_i.detach(),
        "cross_pred_txt": cross_pred_t.detach(),
        "cross_pred_query_img_drop": float(img_drop_query),
        "cross_pred_query_txt_drop": float(txt_drop_query),
        "cross_pred_target_tokens_img": cm_target_valid_i.sum().detach(),
        "cross_pred_target_tokens_txt": cm_target_valid_t.sum().detach(),
        # 单 microbatch 内表示是否存在目标位；经梯度累积日志平均后是非空块比例。
        "cross_pred_target_valid_img": cm_target_valid_i.any().to(torch.float32).detach(),
        "cross_pred_target_valid_txt": cm_target_valid_t.any().to(torch.float32).detach(),
        "cross_center": cross_center_i + cross_center_t,
        "psi_readout": psi_readout_i + psi_readout_t,
        "psi_var": psi_var_i + psi_var_t,
        "psi_h_var": (psi_h_var_i + psi_h_var_t) * gates["psi_reg"],
        "psi_h_cov": (psi_h_cov_i + psi_h_cov_t) * gates["psi_reg"],
        "psi_stop": psi_stop_i + psi_stop_t,
        # 改端（consist/nontriv/gen）记入阶段门控后的值：S1/S2 为 0，S3 起非 0（课程可观测）
        "psi_consist": (psi_consist_i + psi_consist_t) * gates["psi_change"],
        "psi_nontriv": (psi_nontriv_i + psi_nontriv_t) * gates["psi_change"],
        "psi_gen": (psi_gen_i + psi_gen_t) * gates["psi_change"],
        "flow": (flow_i + flow_t) * gates["flow"],
        "flow_cond": (flow_cond_i + flow_cond_t) * gates["flow"],
        "score_dsm": score_dsm_i + score_dsm_t,
        "score_anchor": (score_anchor_i + score_anchor_t) * gates["score_anchor"],
    }
    if full_diagnostics:
        # 纯监控分项只在完整诊断步出现；非诊断步不写假零，也不为它们建图。
        parts.update({"var": var_i + var_t, "cov": cov_i + cov_t})
    # 每步保留模态谱势/能量的未加权观测。与 base 中实际损失不同，这些键不进入
    # total/contrib；train.py 对 grad_accum 块取平均。n/C 是截至当前块的 M̄ window。
    if _token_spec_effective_w > 0.0 and _spec_kind != "none":
        parts.update({
            "token_spectral_window_img": _tsp_i.detach(),
            "token_spectral_window_txt": _tsp_t.detach(),
        })
    for mod, n_x, C_x in (("img", n_tok_i, C_tok_i), ("txt", n_tok_t, C_tok_t)):
        denom = n_x.clamp_min(torch.tensor(1.0, device=n_x.device, dtype=n_x.dtype))
        parts[f"token_window_n_{mod}"] = n_x.detach()
        parts[f"token_window_mean_energy_{mod}"] = (
            C_x.diagonal().sum() / denom / max(1, cfg.dim)).detach()
    if _center_anchor_w > 0.0:
        for mod in ("img", "txt"):
            info = center_anchor_info[mod]
            for key in ("valid", "sequences", "tokens", "eligible_fraction",
                        "anchor_energy", "online_energy"):
                if info.get(key) is not None:
                    value = int(info[key]) if key in ("valid", "sequences", "tokens") else info[key]
                    parts[f"token_center_anchor_{key}_{mod}"] = value
    if _var_w > 0.0:
        for mod in ("img", "txt"):
            info = token_var_info[mod]
            for key in ("valid", "sequences", "tokens", "energy", "active_fraction"):
                if info.get(key) is not None:
                    value = int(info[key]) if key in ("valid", "sequences", "tokens") else info[key]
                    parts[f"token_var_{key}_{mod}"] = value
    if _front_anchor_w > 0.0 or _front_anchor_img_w > 0.0:
        for mod in ("img", "txt"):
            info = front_anchor_info[mod]
            for key in ("valid", "sequences", "tokens", "eligible_fraction",
                        "anchor_energy", "online_energy"):
                if info.get(key) is not None:
                    value = int(info[key]) if key in ("valid", "sequences", "tokens") else info[key]
                    parts[f"token_frontend_center_anchor_{key}_{mod}"] = value
    if _sp_w > 0.0 or _sp_iw > 0.0:
        for mod, info in stat_pred_info.items():
            for key in ("valid", "sequences", "coords", "hidden_fraction",
                        "mean_target_var"):
                if info.get(key) is not None:
                    parts[f"stat_pred_{key}_{mod}"] = info[key]
    if _center_pr_w > 0.0:
        for mod in ("img", "txt"):
            info = center_pr_info[mod]
            for key in ("valid", "gate", "energy", "r", "pr", "sequences", "tokens", "raw_loss"):
                if info.get(key) is not None:
                    value = int(info[key]) if key in ("valid", "r", "sequences", "tokens") else info[key]
                    parts[f"token_center_pr_{key}_{mod}"] = value
    if _c9_w > 0.0:
        for mod in ("img", "txt"):
            info = c9_info[mod]
            for key in ("valid", "loss_valid", "gate", "energy", "sequences", "tokens",
                        "observed_tokens", "excluded_tokens", "eligible_fraction",
                        "excluded_fraction", "r_mean", "r_min", "r_max", "r99_mean",
                        "anchor_energy_mean", "online_energy_mean", "alpha_top_mean",
                        "online_trace_min", "online_topr_trace_min", "raw_loss_d"):
                if info.get(key) is not None:
                    value = int(info[key]) if key in (
                        "valid", "loss_valid", "sequences", "tokens", "observed_tokens",
                        "excluded_tokens", "r_min", "r_max"
                    ) else info[key]
                    parts[f"token_c9_{key}_{mod}"] = value
            for reason, count in info.get("reasons", {}).items():
                parts[f"token_c9_reason_{reason}_{mod}"] = int(count)
            for reason, count in info.get("reason_tokens", {}).items():
                parts[f"token_c9_reason_tokens_{reason}_{mod}"] = int(count)
            top1_fraction = info.get("anchor_r99_lt_2_top1_fraction_mean")
            if top1_fraction is not None:
                parts[f"token_c9_r99_lt_2_top1_fraction_{mod}"] = float(top1_fraction)
    if _c10_w > 0.0:
        for mod in ("img", "txt"):
            info = c10_info[mod]
            for key in ("valid", "loss_valid", "sequences", "tokens", "r_mean",
                        "weak_mean", "weak_min", "active_directions", "raw_loss",
                        "observed_tokens"):
                if info.get(key) is not None:
                    value = info[key]
                    if key in ("valid", "loss_valid", "sequences", "tokens",
                               "active_directions", "observed_tokens"):
                        value = int(value)
                    parts[f"token_c10_{key}_{mod}"] = value
            for reason, count in info.get("reasons", {}).items():
                parts[f"token_c10_reason_{reason}_{mod}"] = int(count)
            for reason, count in info.get("reason_tokens", {}).items():
                parts[f"token_c10_reason_tokens_{reason}_{mod}"] = int(count)
    if _c17_w > 0.0 or _c17_img_w > 0.0:
        for mod, enabled in (("img", _c17_img_w > 0.0), ("txt", _c17_w > 0.0)):
            if not enabled:
                continue
            info = c17_info[mod]
            for key in ("valid", "sequences", "tokens", "r_mean", "r_min", "r_max",
                        "lambda_top_mean", "lambda_last_mean",
                        "online_projection_energy_mean", "anchor_projection_energy_mean",
                        "raw_loss", "observed_tokens"):
                if info.get(key) is not None:
                    value = info[key]
                    if key in ("valid", "sequences", "tokens", "r_min", "r_max",
                               "observed_tokens"):
                        value = int(value)
                    parts[f"token_c17_{key}_{mod}"] = value
            for reason, count in info.get("reasons", {}).items():
                parts[f"token_c17_reason_{reason}_{mod}"] = int(count)
            for reason, count in info.get("reason_tokens", {}).items():
                parts[f"token_c17_reason_tokens_{reason}_{mod}"] = int(count)
    # 细粒度 W/B 与 online/context/target/anchor 局部能量只在完整诊断或显式
    # micro-trace 时计算，避免默认每步额外 GPU→CPU 标量同步。均为只读 detach。
    detail_diagnostics = full_diagnostics or bool(os.environ.get("JEPA_MICRO_TRACE"))
    if detail_diagnostics:
        # M̄ window 的序列内/组间能量分解；完整序列不跨块时成立。
        for mod in ("image", "text"):
            decomp = model.memory_bank.query_sequence_decomposition(mod, "token", "window")
            if decomp is not None and decomp.get("within_valid", False):
                n_dec = decomp["n"].clamp_min(1.0)
                parts[f"token_window_within_energy_{mod}"] = (
                    decomp["W"].diagonal().sum() / n_dec / max(1, cfg.dim)).detach()
                parts[f"token_window_between_energy_{mod}"] = (
                    decomp["B"].diagonal().sum() / n_dec / max(1, cfg.dim)).detach()
                parts[f"token_window_sequences_{mod}"] = decomp["g"].detach()
        # 当前 microbatch 的局部 Z 统计（不跨块），用于区分单块离群与 Chan 项。
        local_sets = [("img", img_tokens, valid_i), ("txt", txt_tokens, valid_t),
                      ("imgctx", img_ctx, valid_i), ("txtctx", txt_ctx, valid_t),
                      ("imgtarget", img_tgt, img_tgt_valid),
                      ("txttarget", txt_tgt, txt_tgt_valid)]
        if img_anchor is not None:
            local_sets += [("imganchor", img_anchor, valid_i),
                           ("txtanchor", txt_anchor, valid_t)]
        prediction_sets = [
            ("jepa", "img", img_pred, img_tgt, valid_i),
            ("jepa", "txt", txt_pred, txt_tgt, valid_t),
        ]
        if pred_i is not None:
            prediction_sets.extend([
                ("cross_pred", "img", pred_i, img_tgt, cm_target_valid_i),
                ("cross_pred", "txt", pred_t, txt_tgt, cm_target_valid_t),
            ])
            # 只读 pooled 几何：img 方向的 source 是文本，txt 方向的 source 是图像。
            parts.update(cross_prediction_observations(
                pred_i, img_tgt, cm_src_t, cm_valid_i, img_tgt_valid, cm_valid_t,
                "cross_pred_i_to_img"))
            parts.update(cross_prediction_observations(
                pred_t, txt_tgt, cm_src_i, cm_valid_t, txt_tgt_valid, cm_valid_i,
                "cross_pred_t_to_txt"))
        for objective, mod, pred, target, valid in prediction_sets:
            pred_rows = valid_token_rows(pred.detach(), valid)
            target_rows = valid_token_rows(target.detach(), valid)
            if pred_rows.numel() and target_rows.numel():
                parts[f"{objective}_pred_rms_{mod}"] = pred_rows.float().square().mean().sqrt()
                parts[f"{objective}_target_rms_{mod}"] = target_rows.float().square().mean().sqrt()
                pred_n = F.normalize(pred_rows.float(), dim=-1, eps=1e-12)
                target_n = F.normalize(target_rows.float(), dim=-1, eps=1e-12)
                parts[f"{objective}_cos_{mod}"] = (pred_n * target_n).sum(-1).mean()
            else:
                zero = pred.sum().detach() * 0.0
                parts[f"{objective}_pred_rms_{mod}"] = zero
                parts[f"{objective}_target_rms_{mod}"] = zero
                parts[f"{objective}_cos_{mod}"] = zero
        for mod, z, valid in local_sets:
            rows = valid_token_rows(z.detach(), valid)
            if rows.numel():
                row_f = rows.float()
                row_mean = row_f.mean(dim=0)
                center_energy = (row_f - row_mean).square().mean()
                mean_energy = row_mean.square().mean()
                if mod in ("img", "txt"):
                    parts[f"token_local_n_{mod}"] = rows.size(0)
                    parts[f"token_local_rms_{mod}"] = row_f.square().mean().sqrt()
                    parts[f"token_local_absmax_{mod}"] = row_f.abs().max()
                    parts[f"token_local_energy_{mod}"] = row_f.square().mean()
                parts[f"token_local_center_energy_{mod}"] = center_energy
                if mod in ("img", "txt"):
                    parts[f"token_local_mean_energy_{mod}"] = mean_energy
            elif mod in ("img", "txt"):
                zero = z.sum().detach() * 0.0
                for suffix in ("n", "rms", "absmax", "energy",
                               "center_energy", "mean_energy"):
                    parts[f"token_local_{suffix}_{mod}"] = zero

    # —— 诊断统计（不参与反传，仅 TensorBoard 观测；验证 math.md 核心命题是否成立）——
    # 课程 gate 的实际效果已由乘 gate 的损失分项与 train/stage 覆盖。
    if full_diagnostics:
        # 1) 潜空间健康度与跨模态对齐：只在完整诊断步做归约/额外投影前向。
        from evaluation.evidence import Evidence
        img_rows = valid_token_rows(img_tokens.detach(), valid_i)
        n_img = int(img_rows.size(0))
        if n_img == 0:
            stats["z_std_img"] = Evidence.unavailable("NO_VALID_IMAGE_TOKEN", n=0)
        elif n_img < 2:
            stats["z_std_img"] = Evidence.unavailable("INSUFFICIENT_N_LT_2", n=n_img)
        else:
            z_img = img_rows.std(dim=0, unbiased=False).mean()
            stats["z_std_img"] = (Evidence.valid(z_img, n=n_img)
                                  if torch.isfinite(z_img)
                                  else Evidence.invalid("NON_FINITE_Z_STD", n=n_img))
        # pad 不是文本内容，不能用同质 pad 表征稀释 token 方差。
        txt_rows = valid_token_rows(txt_tokens.detach(), valid_t)
        n_txt = int(txt_rows.size(0))
        if n_txt == 0:
            stats["z_std_txt"] = Evidence.unavailable("NO_VALID_TEXT_TOKEN", n=0)
        elif n_txt < 2:
            stats["z_std_txt"] = Evidence.unavailable("INSUFFICIENT_N_LT_2", n=n_txt)
        else:
            z_txt = txt_rows.std(dim=0, unbiased=False).mean()
            stats["z_std_txt"] = (Evidence.valid(z_txt, n=n_txt)
                                  if torch.isfinite(z_txt)
                                  else Evidence.invalid("NON_FINITE_Z_STD", n=n_txt))
        # 数据效率口径：non-pad 含 BOS/EOS 等特殊符号，不等同纯语义词数。
        # 固定 text_len 下 pad 比例可直接解释 98% 填充是否仍存在。
        stats["txt_nonpad_tokens"] = valid_t.sum()
        stats["txt_nonpad_frac"] = valid_t.float().mean()
        stats["txt_pad_frac"] = 1.0 - valid_t.float().mean()
        stats["txt_len_mean"] = valid_t.sum(dim=1).float().mean()
        stats["txt_len_min"] = valid_t.sum(dim=1).min()
        stats["txt_len_max"] = valid_t.sum(dim=1).max()
        with torch.no_grad():
            # 位置条件诊断在同一 optimizer step 的 microbatch 间做 Chan 合并；
            # 它不是 M̄/EMA checkpoint 状态，也不做 DDP 全局化。
            if pos_stats_i is None:
                old_pos_i = getattr(model, "_pos_diag_i", None) if model.training else None
                pos_i = position_centered_diagnostics(img_tokens, valid_i, old_pos_i)
                if model.training:
                    model._pos_diag_i = pos_i["state"]
            if pos_stats_t is None:
                old_pos_t = getattr(model, "_pos_diag_t", None) if model.training else None
                pos_t = position_centered_diagnostics(txt_tokens, valid_t, old_pos_t)
                if model.training:
                    model._pos_diag_t = pos_t["state"]
            for mod, pos in (("img", pos_i), ("txt", pos_t)):
                prefix = f"token_pos_{mod}"
                stats[f"{prefix}_n"] = pos["n"]
                stats[f"{prefix}_q"] = pos["q"]
                stats[f"{prefix}_nu"] = pos["nu"]
                stats[f"{prefix}_l2"] = pos["l2"]
                stats[f"{prefix}_rank_r"] = pos["r"]
                stats[f"{prefix}_rank_pooled"] = pos["r_pooled"]
                if _pos_w > 0.0 and pos_stats_i is not None and mod == "img":
                    stats[f"{prefix}_loss_valid"] = int(pos_stats_i["valid"])
                elif _pos_w > 0.0 and pos_stats_t is not None and mod == "txt":
                    stats[f"{prefix}_loss_valid"] = int(pos_stats_t["valid"])
                top1, pr = covariance_rank_diagnostics(
                    pos["W"].new_tensor(pos["n"]), pos["W"])
                if pos["l2"] > 0 and math.isfinite(float(top1)) and math.isfinite(float(pr)):
                    # 总体 token 加权口径 W/N；与全局 C/N 的差包含位置均值项。
                    stats[f"{prefix}_pr_over_d"] = Evidence.valid(pr, n=int(pos["n"]))
                    stats[f"{prefix}_top1_energy"] = Evidence.valid(top1, n=int(pos["n"]))
                    stats[f"{prefix}_within_trace_frac"] = (
                        pos["W"].diagonal().sum() / pos["total_trace"].clamp_min(1e-12))
                else:
                    stats[f"{prefix}_pr_over_d"] = Evidence.unavailable(
                        "NO_POSITION_WITH_N_GE_2_OR_ZERO_WITHIN_GRAM",
                        n=int(pos["n"]))
                ginfo = grouped_info["pos_i" if mod == "img" else "pos_t"]
                if ginfo is not None:
                    for key in ("reason", "r_max"):
                        stats[f"group_pos_{key}_{mod}"] = ginfo[key]
                    for key in ("pr", "t", "q_sigma", "gate", "energy", "h"):
                        value = ginfo[key]
                        if value is not None:
                            stats[f"group_pos_{key}_{mod}"] = (
                                float(value.detach().cpu()) if torch.is_tensor(value) else float(value))
            for mod, key in (("img", "within_i"), ("txt", "within_t")):
                ginfo = grouped_info[key]
                if ginfo is not None:
                    for stat_key in ("reason", "r_max"):
                        stats[f"group_within_{stat_key}_{mod}"] = ginfo[stat_key]
                    for stat_key in ("pr", "t", "q_sigma", "gate", "energy", "h"):
                        value = ginfo[stat_key]
                        if value is not None:
                            stats[f"group_within_{stat_key}_{mod}"] = (
                                float(value.detach().cpu()) if torch.is_tensor(value) else float(value))
                seq = seq_i if mod == "img" else seq_t
                if seq is not None:
                    stats[f"group_within_n_{mod}"] = seq["n"]
                    stats[f"group_within_a_{mod}"] = seq["g"]
                    stats[f"group_within_nu_{mod}"] = seq["n"] - seq["g"]
                else:
                    stats[f"group_within_n_{mod}"] = 0
                    stats[f"group_within_a_{mod}"] = 0
                    stats[f"group_within_nu_{mod}"] = 0
            # 跨模态诊断使用各自有效 token 的 masked mean，仅用于观测，不形成训练 pooled 头。
            zi = F.normalize(masked_token_mean(img_tokens.detach(), valid_i), dim=-1)
            zt = F.normalize(masked_token_mean(txt_tokens.detach(), valid_t), dim=-1)
            paired_valid = valid_i.any(dim=1) & valid_t.any(dim=1)
            if bool(paired_valid.any()):
                stats["cross_cos_sim"] = (
                    (zi * zt).sum(-1)[paired_valid].mean())
            else:
                stats["cross_cos_sim"] = Evidence.unavailable("NO_VALID_PAIRED_TOKEN")
            for mod, n_x, C_x in (("img", n_tok_i, C_tok_i), ("txt", n_tok_t, C_tok_t)):
                if n_x.item() >= 2:
                    stats[f"token_std_{mod}"] = Evidence.valid(
                        std_from_moments(n_x, C_x).mean(), n=int(n_x.item()))
                else:
                    stats[f"token_std_{mod}"] = Evidence.unavailable(
                        "INSUFFICIENT_N_LT_2", n=int(n_x.item()))
                rank = covariance_rank_evidence(n_x, C_x)
                stats[f"token_top1_energy_{mod}"] = rank["top1"]
                stats[f"token_pr_over_d_{mod}"] = rank["pr_over_d"]
                stats[f"token_rank_r_{mod}"] = rank["r"]
    # 文本自重建 token 准确率（排除 pad）：recon_txt 是 CE，曲线看不出实际解码正确率。
    # argmax 要遍历有效位置×词表，属于纯监控；与其他重诊断项同频，避免非诊断步额外扫描 logits。
    if full_diagnostics:
        with torch.no_grad():
            # txt_self_logits 已只含 valid 位置且按行优先排列；无需再对 [B,L,V] argmax。
            if txt_self_logits.numel() > 0:
                pred = txt_self_logits.detach().argmax(-1)
                stats["txt_acc"] = (pred == txt[txt_valid]).float().mean()
            else:
                stats["txt_acc"] = torch.zeros((), device=device)
    # token IPR / within-between 诊断；旧 readout_cos/pooled/align_std 不再伪造。
    if full_diagnostics:
        with torch.no_grad():
            # IPR 证据自带 n<3/零迹/非有限原因，不再用 clamp 伪造成有限值。
            if token_rank_i is not None:
                stats["token_ipr_img"] = token_rank_i
            if token_rank_t is not None:
                stats["token_ipr_txt"] = token_rank_t
            if token_between is not None:
                for mod, decomp in token_between.items():
                    stats[f"token_within_n_{mod}"] = decomp["n"]
                    stats[f"token_between_g_{mod}"] = decomp["g"]
                    if decomp["n"] >= 2 and decomp["g"] >= 1:
                        nw = torch.tensor(float(decomp["n"]))
                        rank_w = covariance_rank_evidence(nw, decomp["Cw"])
                        stats[f"token_within_pr_over_d_{mod}"] = rank_w["pr_over_d"]
                        stats[f"token_within_top1_energy_{mod}"] = rank_w["top1"]
                    if decomp["g"] >= 2:
                        ng = torch.tensor(float(decomp["g"]))
                        rank_b = covariance_rank_evidence(ng, decomp["Cb"])
                        stats[f"token_between_pr_over_d_{mod}"] = rank_b["pr_over_d"]
                        stats[f"token_between_top1_energy_{mod}"] = rank_b["top1"]
                        mean_len = float(decomp["n"]) / float(decomp["g"])
                        stats[f"token_between_mean_len_{mod}"] = mean_len
                    else:
                        stats[f"token_between_pr_over_d_{mod}"] = Evidence.unavailable(
                            "INSUFFICIENT_SEQUENCES_G_LT_2", n=decomp["g"])
            # 跨 microbatch/DDP 的 window 与跨 step EMA 是不同统计口径：
            # window 为精确并集；EMA 的 N/G 为分数计数，只作历史混合诊断。
            # eval 的 observe 走 training=False，不读不写历史；因此这里也不能
            # 把上一训练步遗留的 window/EMA 当成当前 eval batch 的序列证据。
            if model.training and hasattr(model, "memory_bank"):
                for scale in ("window", "ema_fast", "ema_slow"):
                    for mod in ("image", "text"):
                        decomp = model.memory_bank.query_sequence_decomposition(
                            mod, "token", scale=scale)
                        if decomp is None:
                            continue
                        prefix = f"mbar_seq_{scale}_{mod}"
                        n_value = float(decomp["n"].detach().cpu())
                        g_value = float(decomp["g"].detach().cpu())
                        # n/g are independent exact sequence counts; retain them
                        # even when W/B matrices are unavailable for spectrum.
                        stats[f"{prefix}_n"] = n_value
                        stats[f"{prefix}_g"] = g_value
                        if not decomp["within_valid"]:
                            stats[f"{prefix}_within_pr_over_d"] = Evidence.unavailable(
                                "W_G_NOT_RECOVERED_FROM_PRE_V3_OR_FLAT_OBSERVE",
                                n=int(n_value))
                            continue
                        nu_value = n_value - g_value
                        stats[f"{prefix}_within_nu"] = nu_value
                        stats[f"{prefix}_mean_len"] = n_value / max(g_value, 1.0)
                        exact_count = scale == "window"
                        d_value = int(decomp["W"].size(0))
                        if scale == "window":
                            stats[f"{prefix}_within_rank_cap"] = min(
                                max(int(n_value - g_value), 0), d_value)
                            stats[f"{prefix}_between_rank_cap"] = min(
                                max(int(g_value) - 1, 0), d_value)
                        if n_value >= 2 or not exact_count:
                            # Exact disjoint sequences give rank(W) <= N-G. EMA N/G
                            # are fractional mixture counts, so only the matrix-height
                            # bound d is valid there, not a fabricated integer N-G.
                            w_cap = (stats[f"{prefix}_within_rank_cap"]
                                     if scale == "window" else d_value)
                            rank_w = covariance_rank_evidence(
                                decomp["n"], decomp["W"], rank_cap=w_cap,
                                exact_count=exact_count)
                            stats[f"{prefix}_within_pr_over_d"] = rank_w["pr_over_d"]
                            stats[f"{prefix}_within_top1_energy"] = rank_w["top1"]
                            if rank_w["rank99"] is not None:
                                stats[f"{prefix}_within_rank99"] = rank_w["rank99"]
                            stats[f"{prefix}_within_trace_frac"] = (
                                decomp["W"].diagonal().sum()
                                / decomp["C"].diagonal().sum().clamp_min(1e-12))
                        else:
                            stats[f"{prefix}_within_pr_over_d"] = Evidence.unavailable(
                                "INSUFFICIENT_N_LT_2", n=int(n_value))
                        if g_value >= 2.0 or not exact_count:
                            b_cap = (stats[f"{prefix}_between_rank_cap"]
                                     if scale == "window" else d_value)
                            rank_b = covariance_rank_evidence(
                                decomp["g"], decomp["B"], rank_cap=b_cap,
                                exact_count=exact_count)
                            stats[f"{prefix}_between_pr_over_d"] = rank_b["pr_over_d"]
                            stats[f"{prefix}_between_top1_energy"] = rank_b["top1"]
                            if rank_b["rank99"] is not None:
                                stats[f"{prefix}_between_rank99"] = rank_b["rank99"]
                            stats[f"{prefix}_between_trace_frac"] = (
                                decomp["B"].diagonal().sum()
                                / decomp["C"].diagonal().sum().clamp_min(1e-12))
                        else:
                            stats[f"{prefix}_between_pr_over_d"] = Evidence.unavailable(
                                "INSUFFICIENT_SEQUENCES_G_LT_2", n=int(g_value))

    # M̄ 的 slow 方差赤字与 fast−slow 漂移只在其消费者启用时记录：Adapt-M5 读取
    # adapt_gate_space，M̄ Δ 课程门控读取 token；完整逐空间状态可用 dev/diag_mbar.py
    # 从 checkpoint 离线检查，避免每次诊断写 16 条无人消费的曲线。
    mbar_spaces = set()
    if getattr(cfg, "adapt_gate_enabled", False):
        _adapt_space = getattr(cfg, "adapt_gate_space", "token")
        mbar_spaces.add("token" if _adapt_space in ("align", "pooled") else _adapt_space)
    if getattr(cfg, "curriculum_use_mbar_delta", False):
        mbar_spaces.add("token")
    if full_diagnostics and mbar_spaces and hasattr(model, "memory_bank"):
        for mod in ("image", "text"):
            for space in sorted(mbar_spaces):
                diag = model.memory_bank.health_diagnostics(mod, space)
                if diag is not None:
                    def_m, delta_m = diag
                    stats[f"mbar_def_{mod}_{space}"] = float(def_m)
                    stats[f"mbar_delta_{mod}_{space}"] = float(delta_m)

    if return_contrib:
        # 与 total 使用完全相同的 gate/world-size；recon/cross 在原始 parts 中拆成
        # 图像与文本，这里保留总损失的组合键，便于逐项求和与总 loss 对账。
        gate_factor = {
            "jepa": 1.0, "recon": 1.0, "image_flow": 1.0, "cross": 1.0,
            # base["cross_cf"] 已在上面乘过一次 text_gate；total 直接加
            # base["cross_cf"]，这里不得再次门控，否则 weighted 归因变成 g_T²。
            "cross_cf": 1.0,
            "hard_pair_token": 1.0,
            "hard_pair_text_token": 1.0,
            # base["target_logit"] 与 C1 一样已经乘过文本门，不得二次门控。
            "target_logit": 1.0,
            "cross_ms": 1.0,
            "cross_zero_util": text_gate,
            "native_pool": 1.0,
            "native_pool_residual": 1.0,
            "native_token": 1.0,
            "teacher_token_anchor": 1.0,
            "teacher_global_pred": 1.0,
            "teacher_global_pred_anti": 1.0,
            "teacher_key_contrast": 1.0,
            "frozen_bank": 1.0,
            "cross_pool_distill": 1.0,
            "teacher_memory_distill": 1.0,
            "teacher_cross_gram": 1.0,
            "token_spectral": world, "token_trace": world,
            "token_trace_norm": world, "token_mpr": world, "token_corr": world,
            "token_within": world, "pooled_mean_pr": 1.0,
            "token_pos_spectral": 1.0,
            "token_within_pr": 1.0, "token_pos_pr": 1.0,
            "token_within_energy": 1.0, "token_pos_energy": 1.0,
            "paired_hsic": 1.0, "paired_contrast": 1.0,
            "caption_bow": 1.0,
            "sample_contrast": 1.0, "source_margin": 1.0,
            "sample_contrast_anti": 1.0, "sample_anti": 1.0,
            "sample_window_anti": 1.0,
            "escape_loss": world, "align_higher": world,
            "ssm_spec": 1.0, "gram_anchor": 1.0, "token_anchor": 1.0,
            "token_center_anchor": 1.0, "token_center_pr": 1.0,
            "token_var": 1.0,
            "token_c9": 1.0,
            "token_c10": 1.0,
            "token_mid_cos": 1.0,
            "token_direct_ctx": 1.0,
            "token_ctx_recon": 1.0,
            "token_center_cos": 1.0,
            "token_center_cos_img": 1.0,
            "token_frontend_center_cos": 1.0,
            "token_frontend_center_cos_img": 1.0,
            "token_frontend_center_anchor": 1.0,
            "token_frontend_center_anchor_img": 1.0,
            "token_c17": 1.0, "token_c17_img": 1.0,
            "cross_pred": 1.0,
            "region_jepa": 1.0,
            "stat_pred_img": 1.0, "stat_pred_txt": 1.0,
            "cross_center": 1.0,
            "psi_readout": gates["psi_read"], "psi_stop": gates["psi_read"],
            "psi_var": world * gates["psi_reg"],
            "psi_h_var": world * gates["psi_reg"],
            "psi_h_cov": world * gates["psi_reg"],
            "psi_consist": gates["psi_change"], "psi_nontriv": gates["psi_change"],
            "psi_gen": gates["psi_change"], "flow": 1.0, "flow_cond": 1.0,
            "score_dsm": 1.0, "score_anchor": gates["score_anchor"],
        }
        contrib = {
            f"loss_contrib_{key}": (value * gate_factor[key]).detach()
            for key, value in base.items()
        }
        trace_steps = os.environ.get("JEPA_GRAD_TRACE_STEPS", "")
        if os.environ.get("JEPA_GRAD_TRACE") and step in {
                int(s) for s in trace_steps.split(",") if s.strip()}:
            # 只读逐损失梯度探针：复用当前图，对少量代表参数求 grad。retain_graph
            # 保证随后 total.backward 仍可执行；不修改参数或训练梯度。
            probe_params = []
            for modname in ("image_online", "text_online"):
                enc = getattr(model, modname)
                block = enc.frontend.blocks[-1]
                probe_params.append((f"{modname}.frontend.last", block.mlp[-1].weight))
                core_block = enc.core.blocks[-1] if hasattr(enc.core, "blocks") else None
                if core_block is not None:
                    probe_params.append((f"{modname}.core.last", core_block.mlp[-1].weight))
            if getattr(model, "shared_online", None) is not None:
                probe_params.append(("shared.core.last",
                                     model.shared_online.blocks[-1].mlp[-1].weight))
            # 冻结前端（C18/C20 配方）的 last-block 权重不需要梯度；autograd.grad
            # 遇到不需要梯度的输入会整体报错，因此先过滤。对比头是新增探针，
            # 用于比较它和主损失在头/核心上的梯度量级。
            probe_params = [(n, p) for n, p in probe_params if p.requires_grad]
            if getattr(model, "sample_contrast", None) is not None:
                for _n, _p in model.sample_contrast.named_parameters():
                    if _p.ndim > 1 and _p.requires_grad:
                        probe_params.append((f"sample_contrast.{_n}", _p))
                        break
            if getattr(model, "sample_pool", None) is not None:
                probe_params.append(("sample_pool.query", model.sample_pool.query))
                if hasattr(model.sample_pool, "q_down"):
                    probe_params.append(("sample_pool.q_down", model.sample_pool.q_down.weight))
            weighted_losses = {
                "jepa": base["jepa"], "recon": base["recon"], "cross": base["cross"],
                "token_spectral": world * base["token_spectral"],
                "escape": world * base["escape_loss"],
                "higher": world * base["align_higher"],
                "gram_anchor": base["gram_anchor"],
                "token_anchor": base["token_anchor"],
                "token_within_pr": base["token_within_pr"],
                "token_pos_pr": base["token_pos_pr"],
                "token_within_energy": base["token_within_energy"],
                "token_pos_energy": base["token_pos_energy"],
                "cross_pred": base["cross_pred"],
                "cross_pool_distill": base["cross_pool_distill"],
                "teacher_memory_distill": base["teacher_memory_distill"],
                "teacher_cross_gram": base["teacher_cross_gram"],
                "sample_contrast": base["sample_contrast"],
                "source_margin": base["source_margin"],
                "sample_contrast_anti": base["sample_contrast_anti"],
                "sample_anti": base["sample_anti"],
                "sample_window_anti": base["sample_window_anti"],
                # §2.2.28 item 7：C42/C43 的读出梯度必须可见，否则无法区分
                # “query 没有梯度”与“query 有梯度但被共模压小”。
                "native_pool": float(getattr(cfg, "native_pool_distill_weight", 0.0)
                                     or 0.0) * base["native_pool"],
                "native_pool_residual": float(getattr(
                    cfg, "native_pool_residual_weight", 0.0) or 0.0)
                    * base["native_pool_residual"],
                "teacher_token_anchor": float(getattr(
                    cfg, "teacher_token_anchor_weight", 0.0) or 0.0)
                    * base["teacher_token_anchor"],
                "teacher_global_pred": float(getattr(
                    cfg, "teacher_global_pred_weight", 0.0) or 0.0)
                    * base["teacher_global_pred"],
                "teacher_global_pred_anti": float(getattr(
                    cfg, "teacher_global_pred_anti_weight", 0.0) or 0.0)
                    * base["teacher_global_pred_anti"],
                "psi_readout": base["psi_readout"] * gates["psi_read"],
                "psi_var": world * gates["psi_reg"] * base["psi_var"],
                "psi_h_var": world * gates["psi_reg"] * base["psi_h_var"],
                "psi_h_cov": world * gates["psi_reg"] * base["psi_h_cov"],
                "psi_stop": base["psi_stop"] * gates["psi_read"],
                "score_dsm": base["score_dsm"],
                "score_anchor": base["score_anchor"] * gates["score_anchor"],
            }
            grad_records = {}
            for loss_name, loss_tensor in weighted_losses.items():
                try:
                    grads = torch.autograd.grad(
                        loss_tensor, [p for _, p in probe_params],
                        retain_graph=True, allow_unused=True)
                except RuntimeError as exc:
                    grad_records[loss_name] = {"error": str(exc)[:200]}
                    continue
                grad_records[loss_name] = {
                    name: (None if g is None else float(g.detach().float().norm()))
                    for (name, _), g in zip(probe_params, grads)
                }
            stats["grad_trace"] = grad_records
        if return_weighted:
            weighted = {key: value * gate_factor[key] for key, value in base.items()}
            return total, parts, stats, contrib, weighted
        return total, parts, stats, contrib
    return total, parts, stats
