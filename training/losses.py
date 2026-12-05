"""训练目标与损失：编码 → 对齐/推理 → 解码的前向与分项损失（math.md §2.2、§3.2–3.4）。"""

from contextlib import nullcontext
import math

import torch
import torch.nn.functional as F

from model.flow import (
    conditional_flow_loss,
    denoising_score_loss,
    flow_loss,
    score_anchor_loss,
)
from model.encoder import masked_token_mean
from model.cumulative_memory import (
    var_from_moments,
    cov_from_moments,
    gauss_from_moments,
    spectral_from_moments,
    higher_order_from_moments,
    higher_order_target,
    excess_trace_energy_from_moments,
    rank_adaptive_spectral_from_moments,
    std_from_moments,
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


def text_reconstruction_loss(decoder, tokens, target_ids, pad_id, source_is_text=False,
                             valid=None, loss_valid=None):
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
    if source_is_text or valid is not None:
        h = decoder(tokens, return_logits=False, valid=source_valid)
    else:
        h = decoder(tokens, return_logits=False)
    valid_h = h[ce_valid]
    logits = decoder.head(valid_h)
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


def observe_valid_rows(model, modality, space, tokens, valid=None, use_history=True):
    """把有效 token 行交给 M̄；全空时返回有限、仍连接 tokens 的零矩。

    返回与 ``memory_bank.observe(..., return_higher_valid=True)`` 相同的六元组。
    空集合不调用 ``aggregate``（空 mean 会产生 NaN），也不伪造 n=1 的零向量。
    """
    rows = valid_token_rows(tokens, valid)
    if rows.size(0) == 0:
        d = rows.size(-1)
        zero = rows.float().sum() * 0.0
        n = torch.zeros((), device=rows.device, dtype=torch.float32)
        mu = zero.expand(d)
        C = zero.expand(d, d)
        M3 = zero.expand(d)
        M4 = zero.expand(d)
        higher_valid = torch.ones((), device=rows.device, dtype=torch.float32)
        return n, mu, C, M3, M4, higher_valid
    return model.memory_bank.observe(
        modality, space, rows, training=model.training,
        use_history=use_history, return_higher_valid=True)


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


def variance_loss(z):
    """VICReg 方差约束：惩罚标准差 < 1 的维度，抑制特征维度塌缩。"""
    x = z.reshape(-1, z.size(-1)).float()  # fp32 提升小方差下的数值稳定性（bf16 下 std 易失真）
    var = x.var(dim=0, unbiased=False)
    # eps 防止某维度恰好零方差时 sqrt(0) 反向导数 +inf → 梯度 NaN（初始化塌缩维度常见）。
    std = (var + 1e-6).sqrt().to(z.dtype)
    return F.relu(1.0 - std).mean()


def covariance_loss(z):
    """VICReg 协方差约束（§2.2.4(c)）：惩罚维度间协方差，防维度冗余/低秩塌缩。z: [N,d]。

    N 可为 batch（对齐投影空间，CLS 每样本一行）或 batch×位置（token 序列 Z 摊平），
    二者语义一致：把 d 维潜空间的维度间去相关，迫使信息沿 d 个维度铺开而非挤进低秩子空间。
    """
    z = z - z.mean(dim=0, keepdim=True)
    cov = (z.t() @ z) / max(z.size(0) - 1, 1)
    d = cov.size(0)
    off = cov - torch.diag(cov.diag())
    return (off ** 2).sum() / d


def gauss_penalty(z):
    """分布正则（UniJEPA/LeWorldModel 高斯正则的逐维投影，§2.2.4(b) 补强）：mean_j (σ_j²-1)²。

    双端正则：σ<1（塌缩）与 σ>1（发散）都被惩罚，零集（σ≥0）恰为 {σ=1}；严格强于
    relu(1-σ) 的单边 hinge——后者在 σ≥1 处饱和为 0、梯度消失，无法把已塌缩的 σ 拉回
    （Lean: DistributionReg.gauss_strictly_stronger / varPenalty_saturated）。
    """
    std = z.reshape(-1, z.size(-1)).std(dim=0, unbiased=False)
    return ((std ** 2 - 1.0) ** 2).mean()


def token_rank_loss(tokens, eps=1e-12):
    """样本 Gram 的 IPR；调用方必须先排除 n<3 与零迹。

    这里不再用 ``clamp_min`` 把零迹伪装成 IPR=0。若输入不足或居中 Gram 为零，
    返回 NaN 哨兵；诊断入口 :func:`token_ipr_evidence` 会给出明确 INVALID。
    """
    z = tokens.reshape(tokens.size(0), -1)
    b = z.size(0)
    if b < 3:
        return z.sum() * float("nan")
    if not torch.isfinite(z).all():
        return z.sum() * float("nan")
    zc = z - z.mean(dim=0, keepdim=True)
    G = (zc @ zc.t()) / float(b)
    tr = G.diagonal().sum()
    scale = zc.square().mean().detach().clamp_min(1.0)
    if float(tr.detach().cpu()) <= eps * scale:
        return tr * float("nan")
    tr2 = (G * G).sum()
    return tr2 / (tr * tr).clamp_min(torch.finfo(tr.dtype).tiny)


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
    G = (zs @ zs.t()) / float(n)
    ipr = ((G * G).sum() / (G.diagonal().sum() ** 2)).item()
    if not math.isfinite(ipr):
        return Evidence.invalid("NON_FINITE_IPR", n=n)
    return Evidence.valid(ipr, n=n)


def _valid_unit_vectors(z, eps=1e-12):
    """返回归一化向量与逐行有效性；零/非有限向量无效但不污染后续矩阵。"""
    # 大的有限值先在 fp64 中检查/缩放，避免诊断 detach 后 amax 或 mean 溢出；
    # 普通训练仍在 fp32 上完成归一化和后续矩阵乘。
    z_work = z.double() if not torch.is_grad_enabled() else z.float()
    z = z_work.float() if z_work.dtype == torch.float64 else z_work
    if z_work.dtype == torch.float64:
        finite_rows = torch.isfinite(z_work).all(dim=-1)
        max_abs = z_work.abs().amax(dim=-1)
        scale64 = max_abs.clamp_min(1e-30)
        scaled64 = z_work / scale64.unsqueeze(-1)
        scaled_norm64 = scaled64.norm(dim=-1)
        valid64 = (finite_rows & torch.isfinite(scaled_norm64)
                   & (scale64 > eps) & (scaled_norm64 > eps)
                   & (scale64 > torch.finfo(torch.float32).eps))
        safe64 = torch.where(finite_rows.unsqueeze(-1), scaled64,
                             torch.zeros_like(scaled64))
        unit64 = safe64 / scaled_norm64.clamp_min(1e-30).unsqueeze(-1)
        return unit64.float(), valid64
    finite_rows = torch.isfinite(z).all(dim=-1)
    # 非有限行先替换为 0，避免 norm/矩阵乘产生 NaN 梯度；有效性仍为 False。
    safe_z = torch.where(finite_rows.unsqueeze(-1), z, torch.zeros_like(z))
    scale = safe_z.detach().abs().amax(dim=-1).clamp_min(1e-30)
    scaled = safe_z / scale.unsqueeze(-1)
    scaled_norm = scaled.norm(dim=-1)
    # scale>eps 与原相对判据等价；scaled_norm 必须有限，防止 1e38 输入
    # 在平方/范数中溢出后被误判为零方向。另拒绝 fp32 无法可靠归一化的极小行。
    valid = (finite_rows & torch.isfinite(scaled_norm)
             & (scale > eps) & (scaled_norm > eps)
             & (scale > torch.finfo(z.dtype).eps))
    unit = scaled / scaled_norm.clamp_min(1e-30).unsqueeze(-1)
    return unit, valid


def uniformity_loss(z, t=2.0):
    """Wang-Isola 均匀性；含零/非有限向量时返回 0（无效，零梯度）。

    正常非零输入与旧公式一致：log mean_{i≠j} exp(-t(2-2cos))。
    0 在这里只是安全的“无有效信号”值，不代表健康；诊断必须通过
    :func:`uniformity_evidence` 将同一输入标为 INVALID，禁止把 0 当日志成绩。
    """
    n = z.size(0)
    if n < 2:
        return z.sum() * 0.0
    zn, valid = _valid_unit_vectors(z)
    valid_all = valid.all().to(zn.dtype)
    sq = zn @ zn.t()
    dist_sq = 2.0 - 2.0 * sq
    mask = ~torch.eye(n, dtype=torch.bool, device=z.device)
    off_diag = dist_sq.masked_select(mask)
    loss = torch.log(torch.exp(-t * off_diag).mean().clamp_min(1e-8))
    return loss * valid_all


def uniformity_evidence(z, t=2.0):
    """均匀性诊断；样本不足或含零/非有限向量时返回 INVALID。"""
    from evaluation.evidence import Evidence

    n = int(z.size(0))
    if n < 2:
        return Evidence.unavailable("INSUFFICIENT_SAMPLES_N_LT_2", n=n)
    _, valid = _valid_unit_vectors(z.detach())
    if not bool(valid.all()):
        return Evidence.invalid("ZERO_OR_NON_FINITE_VECTOR", n=n)
    value = float(uniformity_loss(z.detach(), t).cpu())
    if not math.isfinite(value):
        return Evidence.invalid("NON_FINITE_UNIFORMITY", n=n)
    return Evidence.valid(value, n=n)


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
        xs = F.normalize(z_s[b, idx], dim=-1)
        xg = F.normalize(z_t[b, idx], dim=-1)
        gs = xs @ xs.t()
        gg = xg @ xg.t()
        losses.append(F.mse_loss(gs, gg))
    if not losses:
        return z_s.sum() * 0.0
    return torch.stack(losses).mean()


def info_nce(zi, zt, temperature):
    """对称 InfoNCE：图像 [CLS] 与文本 [CLS] 的软对齐。"""
    zi = F.normalize(zi, dim=-1)
    zt = F.normalize(zt, dim=-1)
    logits = zi @ zt.t() / temperature  # [B,B]
    labels = torch.arange(zi.size(0), device=zi.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2


def byol_loss(online_img, online_txt, target_img, target_txt):
    """BYOL 跨模态自蒸馏损失（§3.4）：在线预测拟合 EMA 目标，无负样本、无 batch 依赖。"""
    return cosine_loss(online_img, target_txt) + cosine_loss(online_txt, target_img)


def dino_loss(s_img, s_txt, t_img, t_txt, student_temp, teacher_temp):
    """DINO 自蒸馏损失（§3.4）：学生软标签拟合教师软标签（锐化），跨模态对称。"""
    p_i = F.softmax(s_img / student_temp, dim=-1)
    p_t = F.softmax(s_txt / student_temp, dim=-1)
    q_t = F.softmax(t_txt / teacher_temp, dim=-1)  # 教师（已 stop-gradient）
    q_i = F.softmax(t_img / teacher_temp, dim=-1)
    return (
        -(q_t * torch.log(p_i + 1e-8)).sum(-1)
        - (q_i * torch.log(p_t + 1e-8)).sum(-1)
    ).mean()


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
        if getattr(cfg, "curriculum_require_anticollapse", False):
            # 抗塌缩就绪叠加（默认关闭）：预留接口，具体阈值待 tiny 冒烟标定（设计断言）。
            stationary = stationary and getattr(cfg, "_anticollapse_ready", True)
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


def align_weight_schedule(step, cfg):
    """软对齐权重 warmup：前 align_warmup_steps 步把 align_weight 从 0 线性 ramp 到目标值。

    实测依据（math.md §2.2.8 梯度动力学 caveat，fix7 梯度诊断）：DINO 软对齐损失对投影器/
    编码器的梯度范数是反塌缩逃逸项（escape/align_gauss）的 ~1000×，而编码器初始化时
    不同输入的 CLS 已 ~0.93 余弦相似（投影 std≈0.06，起步即退化）。故训练首步对齐梯度就
    把表征锁死在塌缩盆地，逃逸项（即使权重提到 0.5）被完全淹没。warmup 让反塌缩先把表征
    铺开，再逐步介入对齐——直接攻击测得的梯度失衡。
    align_warmup_steps=0 时关闭，恒返回 cfg.align_weight（旧行为，向后兼容）；step=None
    （评估/缺步数）按已收敛处理，返回全权重。
    """
    w = float(cfg.align_weight)
    ws = int(getattr(cfg, "align_warmup_steps", 0))
    if ws <= 0 or step is None:
        return w
    return w * min(1.0, max(0.0, float(step) / float(ws)))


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


def global_vector_pool(pool):
    """跨 rank 合并逐样本向量池，保留本 rank 项的梯度。

    各 rank 的 microbatch 数和 batch size 必须一致（常规 DDP 训练前提）。
    其他 rank 的向量已 detach；本 rank 最后一项可带梯度。返回的全局池用于
    uniformity 等 B 类统计，调用方需乘 ``ddp_world_size()`` 补偿 DDP 的梯度平均。
    """
    world = ddp_world_size()
    if world == 1:
        return pool
    rank = torch.distributed.get_rank()
    local = pool
    gathered = [torch.empty_like(local) for _ in range(world)]
    torch.distributed.all_gather(gathered, local.detach())
    gathered[rank] = local
    return torch.cat(gathered, dim=0)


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
    xf = tokens.float()
    mask = valid_mask.unsqueeze(-1).to(xf.dtype)
    counts_f = counts.to(xf.dtype)
    means = (xf * mask).sum(dim=1) / counts_f.clamp_min(1.0).unsqueeze(-1)
    centered = (xf - means.unsqueeze(1)) * mask
    Cw = centered.reshape(-1, d).t() @ centered.reshape(-1, d)
    n_total = counts.sum()
    global_mean = ((means * counts_f.unsqueeze(-1)).sum(dim=0)
                   / counts_f.sum().clamp_min(1.0))
    delta = means - global_mean
    Cb = ((delta * counts_f.unsqueeze(-1)).t() @ delta)
    return {"n": int(n_total.detach().cpu()), "g": int(tokens.size(0)),
            "Cw": Cw, "Cb": Cb, "counts": counts,
            "means": means, "global_mean": global_mean}


def sequence_between_spectral(decomp, kind="gauss", world=1):
    """序列均值协方差的可选谱损失；等长时以 L=N/G 恢复 Cov(mean) 的单位尺度。"""
    g = decomp["g"]
    n = decomp["n"]
    if g < 2 or n < 2:
        return decomp["Cb"].sum() * 0.0
    # Cb=Σ n_g(μ_g-μ)(μ_g-μ)^T；n=G 时 Σ_b=Cb/G。
    # 等长 n_g=L 时 Cb/G=L·Cov(μ_g)，所以合理目标是 I：
    # L·Cov(μ_g)=I ⇔ Cov(μ_g)=I/L。
    n_t = torch.tensor(float(g), device=decomp["Cb"].device, dtype=torch.float32)
    return spectral_from_moments(n_t, decomp["Cb"], kind)


def covariance_rank_evidence(n, C):
    """有效谱几何 + 可估计秩；零迹/非有限输入为 INVALID。"""
    from evaluation.evidence import Evidence

    n_int = int(float(n.detach().cpu()))
    r = min(max(n_int - 1, 0), int(C.size(0)))
    if n_int < 2:
        return {"top1": Evidence.unavailable("INSUFFICIENT_N", n=n_int),
                "pr_over_d": Evidence.unavailable("INSUFFICIENT_N", n=n_int),
                "r": r}
    if not torch.isfinite(C).all():
        bad = Evidence.invalid("NON_FINITE_COVARIANCE", n=n_int)
        return {"top1": bad, "pr_over_d": bad, "r": r}
    top1, pr = covariance_rank_diagnostics(n, C)
    if not (math.isfinite(float(top1)) and math.isfinite(float(pr))):
        bad = Evidence.invalid("ZERO_TRACE_OR_INVALID_SPECTRUM", n=n_int)
        return {"top1": bad, "pr_over_d": bad, "r": r}
    return {"top1": Evidence.valid(top1, n=n_int),
            "pr_over_d": Evidence.valid(pr, n=n_int), "r": r}


def forward_losses(model, img, txt, pad_id, mask_id, step=None, total_steps=None, drift=None,
                   mbar_delta=None, diagnostics=True, return_contrib=False):
    """跑通「编码 → 对齐/推理 → 解码」；默认返回 (总损失, 原始分项, 诊断统计)。

    ``return_contrib=True`` 时第四项返回与总损失逐项对应的**实际加权贡献**，包括
    PAC/模态缩放、课程 gate、warmup、Adapt-M5、DDP world size 和损失权重。第四项只
    记录 detach 标量，不参与反向；训练循环据此跨 microbatch 求均值并与总损失对账。

    诊断统计不参与反传：潜空间 std、跨模态余弦、文本有效 token/pad 比例与塌缩诊断。
    重诊断项只在 ``diagnostics=True`` 时计算；样本数不足的跨样本指标直接缺席而非写 0。

    step/total_steps 供交叉掩码递进 ρ_mask(t) 与 PAC 锚概率调度使用；None 时取中值。
    """
    cfg = model.cfg
    batch = img.size(0)
    device = img.device
    # 训练只需在日志/健康检查步计算昂贵的纯观测项；损失、M̄ 状态和课程门控
    # 不受该开关影响。外部评估与健康检查默认 diagnostics=True。
    full_diagnostics = bool(diagnostics)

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

    # —— 编码（在线，干净 + 掩码）：编码器统一返回 (逐位置 Z, valid) ——
    img_tokens, valid_i = model.image_online(img)
    txt_tokens, valid_t = model.text_online(txt, pad_id=pad_id)
    valid_i = valid_i.to(device=device, dtype=torch.bool)
    valid_t = valid_t.to(device=device, dtype=torch.bool)

    img_mask = (
        block_mask_patches(batch, cfg.n_patches, cfg.mask_ratio, device, cfg.block_mask_num)
        if cfg.block_mask else mask_patches(batch, cfg.n_patches, cfg.mask_ratio, device)
    )
    txt_masked = mask_text(txt, mask_id, cfg.mask_ratio, device, pad_id=pad_id)
    img_ctx, _ = model.image_online(img, mask=img_mask)
    txt_ctx, _ = model.text_online(txt_masked, pad_id=pad_id)

    # —— 目标（EMA、无梯度）——
    with torch.no_grad():
        img_tgt, img_tgt_valid = model.image_target(img)
        txt_tgt, txt_tgt_valid = model.text_target(txt, pad_id=pad_id)
        # 课程漂移使用明确的逐样本有效 token 均值，再对 batch 求均值；不再依赖
        # 编码器的全局 readout/pooled。全 pad 行由 masked_token_mean 返回零向量。
        pool_img_tgt = masked_token_mean(img_tgt, img_tgt_valid)
        pool_txt_tgt = masked_token_mean(txt_tgt, txt_tgt_valid)
        model._last_z_tgt_centroid = 0.5 * (
            pool_img_tgt.mean(dim=0) + pool_txt_tgt.mean(dim=0)
        ).detach()
        # 冻结锚点只服务 Gram；权重为 0 或模型无锚点时不做额外前向。
        img_anchor = txt_anchor = None
        if (float(getattr(cfg, "gram_anchor_weight", 0.0) or 0.0) > 0.0
                and getattr(model, "anchor_image", None) is not None):
            img_anchor, _ = model.anchor_image(img)
            txt_anchor, _ = model.anchor_text(txt, pad_id=pad_id)

    def mscale(img_term, txt_term):
        """按 PAC p_anchor 缩放锚/新模态损失（损失权重门控近似单模态投喂，§3.4.2 的调度边界）。"""
        a = gates["anchor"] if anchor_is_img else gates["new"]
        n = gates["new"] if anchor_is_img else gates["anchor"]
        return a * img_term + n * txt_term

    def escale(img_term, txt_term):
        """A 类矩型反塌缩逃逸项的模态缩放：PAC 静态权重 × Adapt-M5 动态 λ_m。

        adapt 关闭时 ≡ mscale（旧行为）。λ_m>0 保 M5 逐点成立（不消除任一模态逃逸），
        只把逃逸力向塌缩模态倾斜（math.md §2.2.14.11）。
        """
        if not getattr(cfg, "adapt_gate_enabled", False):
            return mscale(img_term, txt_term)
        a = gates["anchor"] if anchor_is_img else gates["new"]
        n = gates["new"] if anchor_is_img else gates["anchor"]
        return a * lam_i * img_term + n * lam_t * txt_term

    def adapt_avg(a, b):
        """两模态等权平均的反塌缩项（align 系列，无 PAC 门控）；开启时乘 λ_m，关闭=0.5(a+b)。"""
        if not getattr(cfg, "adapt_gate_enabled", False):
            return 0.5 * (a + b)
        return 0.5 * (lam_i * a + lam_t * b)

    # —— 推理：图文共享唯一逐位置 JEPA 预测器 ——
    img_pred = model.predictor(img_ctx)
    txt_pred = model.predictor(txt_ctx)
    jepa_i = cosine_loss(img_pred, img_tgt)
    jepa_t = cosine_loss(txt_pred, txt_tgt, valid=valid_t)

    # —— 解码：自重建（文本保持全部非 pad 目标）——
    img_self = model.image_decoder(img_tokens, valid=valid_i)
    recon_img_self = F.mse_loss(img_self, img)
    recon_txt_self, txt_self_logits, txt_valid = text_reconstruction_loss(
        model.text_decoder, txt_tokens, txt, pad_id, source_is_text=True,
        valid=valid_t,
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
    recon_img_cross = F.mse_loss(img_cross, img)
    # 文本：以文本位置为 q，读取图像 token；CE 仅监督原 token 确实被 mask 替换、
    # 且仍是非 pad 目标的位置，避免直接复制干净答案造成泄漏。
    txt_cross_z = model.txt_from_img(
        txt_ctx, img_tokens, q_valid=valid_t, source_valid=valid_i)
    replaced_txt = valid_t & (txt != txt_masked)
    recon_txt_cross, _, _ = text_reconstruction_loss(
        model.text_decoder, txt_cross_z, txt, pad_id,
        source_is_text=False, loss_valid=replaced_txt,
    )

    align = torch.zeros((), device=device)
    align_w = 0.0
    # token 序列 Z 的 M̄ 观测：图像使用全部有效行，文本只选择 valid；返回高阶
    # 有效位，供谱势/escape/higher 共用同一次 observe，避免重复前向与重复矩。
    n_tok_i, _, C_tok_i, _, M4_tok_i, hv_tok_i = observe_valid_rows(
        model, "image", "token", img_tokens, valid_i)
    n_tok_t, _, C_tok_t, _, M4_tok_t, hv_tok_t = observe_valid_rows(
        model, "text", "token", txt_tokens, valid_t)
    if full_diagnostics:
        with torch.no_grad():
            var_i = var_from_moments(n_tok_i, C_tok_i) * (n_tok_i > 0).to(C_tok_i.dtype)
            var_t = var_from_moments(n_tok_t, C_tok_t) * (n_tok_t > 0).to(C_tok_t.dtype)
            cov_i = cov_from_moments(n_tok_i, C_tok_i) * (n_tok_i > 0).to(C_tok_i.dtype)
            cov_t = cov_from_moments(n_tok_t, C_tok_t) * (n_tok_t > 0).to(C_tok_t.dtype)
    else:
        var_i = var_t = cov_i = cov_t = torch.zeros((), device=device)
    # 已删除 align/proj/embed/readout/pooled 路径；这些键仅作为日志兼容零值。
    align_cov = align_gauss = torch.zeros((), device=device)
    token_spectral = torch.zeros((), device=device)
    token_trace = torch.zeros((), device=device)
    token_within_spectral = torch.zeros((), device=device)
    align_unif = torch.zeros((), device=device)
    readout_unif = pair_readout_align = torch.zeros((), device=device)
    cls_readout_i = cls_readout_t = torch.zeros((), device=device)
    escape_loss = torch.zeros((), device=device)
    align_higher = torch.zeros((), device=device)
    stats = {}
    _esc_w = float(getattr(cfg, "escape_loss_weight", 0.0) or 0.0)
    _spec_w = float(getattr(cfg, "spectral_weight", 0.0) or 0.0)
    _higher_w = float(getattr(cfg, "higher_order_weight", 0.0) or 0.0)
    _spec_kind = str(getattr(cfg, "spectral_reg", "none") or "none")
    _tok_spec_w = float(getattr(cfg, "token_spectral_weight", 0.0) or 0.0)
    _trace_w = float(getattr(cfg, "token_trace_weight", 0.0) or 0.0)
    _within_w = float(getattr(cfg, "token_within_weight", 0.0) or 0.0)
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
    token_between = None
    token_between_loss = torch.zeros((), device=device)
    _between_w = float(getattr(cfg, "token_between_weight", 0.0) or 0.0)
    if _between_w > 0.0 and str(getattr(cfg, "spectral_reg", "gauss")) != "gauss":
        raise ValueError("token_between_weight>0 当前仅支持 spectral_reg='gauss'；"
                         "请显式设置 gauss 或将 token_between_weight=0")
    if full_diagnostics or _between_w > 0.0:
        token_between = {
            "image": token_within_between(img_tokens),
            "text": token_within_between(txt_tokens, valid_mask=valid_t),
        }
        if _between_w > 0.0:
            token_between_loss = escale(
                sequence_between_spectral(token_between["image"], _spec_kind),
                sequence_between_spectral(token_between["text"], _spec_kind),
            )
    # —— token M̄ 反塌缩：谱势、escape、高阶共用同一次 observe ——
    # align 投影空间已删除。统一只使用 token_spectral_weight；旧 spectral_weight
    # 仅为旧 cfg 兼容字段，避免恢复旧配方时把同一 token 谱势权重意外翻倍。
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
            _tsp_i = spectral_from_moments(n_tok_i, C_tok_i, _spec_kind)
            _tsp_t = spectral_from_moments(n_tok_t, C_tok_t, _spec_kind)
        token_spectral = escale(_tsp_i, _tsp_t)

    if _trace_w > 0.0:
        token_trace = escale(
            excess_trace_energy_from_moments(n_tok_i, C_tok_i),
            excess_trace_energy_from_moments(n_tok_t, C_tok_t),
        )

    if _within_w > 0.0:
        # Cw 是当前 microbatch 的序列内 Gram；r_w=min(d,Σ(n_g-1))。
        # 这里不使用跨 step M̄，因为现有 memory 尚未持久化 Cw 分解。
        wi = token_within_between(img_tokens, valid_i)
        wt = token_within_between(txt_tokens, valid_t)
        def _within_term(decomp):
            r_w = min(cfg.dim, sum(max(int(n) - 1, 0) for n in decomp["counts"].tolist()))
            if r_w <= 0:
                return decomp["Cw"].sum() * 0.0
            n_w = torch.tensor(float(decomp["n"]), device=device)
            loss, _, _ = rank_adaptive_spectral_from_moments(n_w, decomp["Cw"], r=r_w)
            return loss
        token_within_spectral = escale(_within_term(wi), _within_term(wt))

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

    # 交叉掩码：复用共同 Z reader，不要求图文等长；目标为 stop-gradient target Z。
    cross_pred_i = torch.zeros((), device=device)
    cross_pred_t = torch.zeros((), device=device)
    if cfg.cross_mask:
        cm_ratio = cross_mask_ratio(
            step, total_steps, cfg.cross_mask_ratio_start, cfg.cross_mask_ratio_end)
        cm_img_mask = mask_patches(batch, cfg.n_patches, cm_ratio, device)
        cm_txt_masked = mask_text(txt, mask_id, cm_ratio, device, pad_id=pad_id)
        cm_img_ctx, cm_valid_i = model.image_online(img, mask=cm_img_mask)
        cm_txt_ctx, cm_valid_t = model.text_online(cm_txt_masked, pad_id=pad_id)
        cm_read_i = model.txt_from_img(
            cm_img_ctx, cm_txt_ctx, q_valid=cm_valid_i, source_valid=cm_valid_t)
        cm_read_t = model.img_from_txt(
            cm_txt_ctx, cm_img_ctx, q_valid=cm_valid_t, source_valid=cm_valid_i)
        cross_pred_i = cosine_loss(model.predictor(cm_read_i), img_tgt, valid=cm_valid_i)
        cross_pred_t = cosine_loss(model.predictor(cm_read_t), txt_tgt, valid=cm_valid_t)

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
            psi_gen_i = F.mse_loss(img_gen, img)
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
        score_dsm_i = denoising_score_loss(model.velocity, img_tokens, cfg.score_sigma_min, cfg.score_sigma_max)
        score_dsm_t = denoising_score_loss(model.velocity, txt_tokens, cfg.score_sigma_min, cfg.score_sigma_max)
        # L1 效率：gates["score_anchor"]==0（t<score_anchor_start）时总损失此项乘 0
        # （L637），跳过 score 头前向——损失值与梯度等价（score_anchor_i/t 已初始化为 0）。
        # 门控=1 后照常计算。DSM 不受影响（始终是表征层反塌缩主信号）。
        if gates["score_anchor"] > 0:
            score_anchor_i = score_anchor_loss(img_tokens, model.velocity.score, cfg.score_anchor_sigma)
            score_anchor_t = score_anchor_loss(txt_tokens, model.velocity.score, cfg.score_anchor_sigma)

    # pooled/readout 空间已删除；保留 psi_pooled_* 日志与贡献键的零值，不 observe。
    pooled_var_i = pooled_var_t = torch.zeros((), device=device)
    pooled_cov_i = pooled_cov_t = torch.zeros((), device=device)
    # —— token IPR 诊断：只在完整诊断步、按当前 grad_accum 窗口的 B_eff 估计 ——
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
            token_rank_i = token_rank_loss(tok_pool_i)
        if tok_pool_t.size(0) >= 3:
            token_rank_t = token_rank_loss(tok_pool_t)
        model._ac_buf_tok_i = tok_buf_i + [img_tok_flat.clone()]
        model._ac_buf_tok_t = tok_buf_t + [txt_tok_flat.clone()]

    # —— 组装总损失：PAC 模态门控（mscale）× 课程阶段门控（gates）——
    # base 只缓存已经算过的张量组合，不重复执行任何编码器/解码器前向。total 保持原有
    # 分组与相加顺序；return_contrib 时另生成逐模态、实际加权后的 detached 归因表。
    world = ddp_world_size()
    base = {
        "jepa": cfg.jepa_weight * mscale(jepa_i, jepa_t),
        "recon": cfg.recon_weight * mscale(recon_img_self, recon_txt_self),
        "cross": cfg.cross_weight * mscale(recon_img_cross, recon_txt_cross),
        # 已删除路径的 base/贡献键保留为精确零，避免旧日志/贡献表 KeyError。
        "align": align_w * align,
        "align_spectral": torch.zeros((), device=device),
        # spectral_weight 与 token_spectral_weight 合并为一个 token 谱权重；
        # 上面的 align_spectral 仅是已删除投影空间的兼容零键。
        "token_spectral": _token_spec_effective_w * token_spectral,
        "token_trace": _trace_w * token_trace,
        "token_within": _within_w * token_within_spectral,
        "token_between": _between_w * token_between_loss,
        "escape_loss": _esc_w * escape_loss,
        "align_higher": _higher_w * align_higher,
        "ssm_spec": _ssm_spec_w * ssm_spec,
        "align_unif": cfg.uniformity_weight * align_unif,
        "readout_unif": cfg.readout_unif_weight * readout_unif,
        "pair_readout_align": cfg.pair_readout_align_weight * pair_readout_align,
        "gram_anchor": cfg.gram_anchor_weight * mscale(gram_i, gram_t),
        "cls_readout": cfg.cls_readout_weight * mscale(cls_readout_i, cls_readout_t),
        "cross_pred": cfg.cross_mask_weight * mscale(cross_pred_i, cross_pred_t),
        "psi_readout": cfg.psi_readout_weight * mscale(psi_readout_i, psi_readout_t),
        "psi_stop": cfg.psi_stop_weight * mscale(psi_stop_i, psi_stop_t),
        "psi_var": cfg.psi_var_weight * escale(psi_var_i, psi_var_t),
        "psi_h_var": cfg.psi_h_var_weight * escale(psi_h_var_i, psi_h_var_t),
        "psi_h_cov": cfg.psi_h_cov_weight * escale(psi_h_cov_i, psi_h_cov_t),
        "psi_pooled_var": cfg.psi_pooled_var_weight * escale(pooled_var_i, pooled_var_t),
        "psi_pooled_cov": cfg.psi_pooled_cov_weight * escale(pooled_cov_i, pooled_cov_t),
        "psi_consist": cfg.psi_consist_weight * mscale(psi_consist_i, psi_consist_t),
        "psi_nontriv": cfg.psi_nontriv_weight * mscale(psi_nontriv_i, psi_nontriv_t),
        "psi_gen": cfg.psi_gen_weight * mscale(psi_gen_i, psi_gen_t),
        "flow": cfg.flow_weight * mscale(flow_i, flow_t),
        "flow_cond": cfg.flow_cond_weight * mscale(flow_cond_i, flow_cond_t),
        "score_dsm": cfg.score_dsm_weight * mscale(score_dsm_i, score_dsm_t),
        "score_anchor": cfg.score_anchor_weight * mscale(score_anchor_i, score_anchor_t),
    }
    # 注意：align/align_spectral/align_unif/readout/cls/pooled 的零兼容键不进入 total；
    # 两个旧谱权重已合并到 token_spectral，只计算一次 token 谱势，贡献表可逐项对账。
    total = (
        base["jepa"]
        + base["recon"]
        + base["cross"]
        + world * (
            base["align_spectral"]
            + base["token_spectral"]
            + base["token_trace"]
            + base["token_within"]
            + base["token_between"]
            + base["escape_loss"]
            + base["align_higher"]
        )
        + base["ssm_spec"]
        + base["gram_anchor"]
        + base["cross_pred"]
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
        "jepa": jepa_i + jepa_t, "recon_img": recon_img_self, "recon_txt": recon_txt_self,
        "cross_img": recon_img_cross, "cross_txt": recon_txt_cross,
        "align": align, "align_spectral": torch.zeros((), device=device),
        "token_spectral": token_spectral,
        "token_trace": token_trace,
        "token_within": token_within_spectral,
        "token_between": token_between_loss,
        "align_unif": align_unif,
        "escape_loss": escape_loss, "align_higher": align_higher,
        "ssm_spec": ssm_spec,
        "readout_unif": readout_unif,
        "pair_readout_align": pair_readout_align,
        "gram_anchor": gram_i + gram_t,
        "cls_readout": cls_readout_i + cls_readout_t,
        "cross_pred": cross_pred_i + cross_pred_t,
        "psi_readout": psi_readout_i + psi_readout_t,
        "psi_var": psi_var_i + psi_var_t,
        "psi_h_var": (psi_h_var_i + psi_h_var_t) * gates["psi_reg"],
        "psi_h_cov": (psi_h_cov_i + psi_h_cov_t) * gates["psi_reg"],
        "psi_pooled_var": (pooled_var_i + pooled_var_t) * gates["psi_reg"],
        "psi_pooled_cov": (pooled_cov_i + pooled_cov_t) * gates["psi_reg"],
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
        parts.update({
            "var": var_i + var_t, "cov": cov_i + cov_t,
            "align_cov": align_cov, "align_gauss": align_gauss,
        })

    # —— 诊断统计（不参与反传，仅 TensorBoard 观测；验证 math.md 核心命题是否成立）——
    # 课程 gate 的实际效果已由乘 gate 的损失分项与 train/stage 覆盖；
    # align_w 用于解释对齐项的 warmup 加权，始终保留。
    stats["align_w"] = float(align_w)
    if full_diagnostics:
        # 1) 潜空间健康度与跨模态对齐：只在完整诊断步做归约/额外投影前向。
        from evaluation.evidence import Evidence
        img_rows = valid_token_rows(img_tokens.detach(), valid_i)
        if img_rows.numel() > 0:
            z_img = img_rows.std(dim=0, unbiased=False).mean()
            stats["z_std_img"] = (Evidence.valid(z_img, n=int(img_rows.size(0)))
                                  if torch.isfinite(z_img)
                                  else Evidence.invalid("NON_FINITE_Z_STD"))
        else:
            stats["z_std_img"] = Evidence.unavailable("NO_VALID_IMAGE_TOKEN")
        # pad 不是文本内容，不能用同质 pad 表征稀释 token 方差。
        if valid_t.any():
            z_txt = txt_tokens.detach()[valid_t].std(dim=0, unbiased=False).mean()
            stats["z_std_txt"] = (Evidence.valid(z_txt, n=int(valid_t.sum().item()))
                                  if torch.isfinite(z_txt)
                                  else Evidence.invalid("NON_FINITE_Z_STD"))
        else:
            stats["z_std_txt"] = Evidence.unavailable("NO_VALID_TEXT_TOKEN")
        # 数据效率口径：non-pad 含 BOS/EOS 等特殊符号，不等同纯语义词数。
        # 固定 text_len 下 pad 比例可直接解释 98% 填充是否仍存在。
        stats["txt_nonpad_tokens"] = valid_t.sum()
        stats["txt_nonpad_frac"] = valid_t.float().mean()
        stats["txt_pad_frac"] = 1.0 - valid_t.float().mean()
        stats["txt_len_mean"] = valid_t.sum(dim=1).float().mean()
        stats["txt_len_min"] = valid_t.sum(dim=1).min()
        stats["txt_len_max"] = valid_t.sum(dim=1).max()
        with torch.no_grad():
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
                stats["token_ipr_img"] = token_ipr_evidence(tok_pool_i)
            if token_rank_t is not None:
                stats["token_ipr_txt"] = token_ipr_evidence(tok_pool_t)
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
            "jepa": 1.0, "recon": 1.0, "cross": 1.0, "align": 1.0,
            "align_spectral": world, "token_spectral": world, "token_trace": world,
            "token_within": world, "token_between": world,
            "escape_loss": world, "align_higher": world,
            "ssm_spec": 1.0, "align_unif": 1.0, "readout_unif": 1.0,
            "pair_readout_align": 1.0, "gram_anchor": 1.0,
            "cls_readout": 1.0, "cross_pred": 1.0,
            "psi_readout": gates["psi_read"], "psi_stop": gates["psi_read"],
            "psi_var": world * gates["psi_reg"],
            "psi_h_var": world * gates["psi_reg"],
            "psi_h_cov": world * gates["psi_reg"],
            "psi_pooled_var": world * gates["psi_reg"],
            "psi_pooled_cov": world * gates["psi_reg"],
            "psi_consist": gates["psi_change"], "psi_nontriv": gates["psi_change"],
            "psi_gen": gates["psi_change"], "flow": 1.0, "flow_cond": 1.0,
            "score_dsm": 1.0, "score_anchor": gates["score_anchor"],
        }
        contrib = {
            f"loss_contrib_{key}": (value * gate_factor[key]).detach()
            for key, value in base.items()
        }
        return total, parts, stats, contrib
    return total, parts, stats
