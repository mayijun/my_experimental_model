"""训练目标与损失：编码 → 对齐/推理 → 解码的前向与分项损失（math.md §2.2、§3.2–3.4）。"""

from contextlib import nullcontext

import torch
import torch.nn.functional as F

from model.flow import (
    conditional_flow_loss,
    denoising_score_loss,
    flow_loss,
    score_anchor_loss,
)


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


def mask_text(ids, mask_id, ratio, device):
    """随机把一部分字符替换为 mask_id。"""
    out = ids.clone()
    out[torch.rand(ids.shape, device=device) < ratio] = mask_id
    return out


def cosine_loss(a, b):
    """潜空间余弦距离，JEPA 预测目标。"""
    return (1.0 - F.cosine_similarity(a, b, dim=-1)).mean()


def variance_loss(z):
    """VICReg 方差约束：惩罚标准差 < 1 的维度，抑制特征维度塌缩。"""
    std = z.reshape(-1, z.size(-1)).std(dim=0, unbiased=False)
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


def token_rank_loss(tokens, eps=1e-8):
    """命题 D（§2.2.8.1.4 修复 2）：居中 token 的样本有效秩倒数 IPR = tr(G²)/tr(G)²。

    G = (1/B) Z_c Z_cᵀ 为 batch 居中、摊平 token 的样本 Gram（PSD）。IPR∈[1/B,1]：
    1 ⟺ 秩≤1（共模吸引子，Lean `commonMode_gram_ipr_one`），1/B ⟺ 各向同性满秩。
    最小化 IPR 直接把编码器推离共模秩-1 吸引子；连续有理函数保 Z 连续，GPU O(B²·N·d)，B 小。
    """
    z = tokens.reshape(tokens.size(0), -1)          # [B, N*d]
    zc = z - z.mean(dim=0, keepdim=True)            # batch 居中
    b = zc.size(0)
    G = (zc @ zc.t()) / float(b)                    # [B, B] 样本 Gram
    tr = G.diagonal().sum().clamp_min(eps)
    tr2 = (G * G).sum()                             # tr(G²) = Σ G_ij²（G 对称）
    ipr = tr2 / (tr * tr).clamp_min(eps)
    return ipr


def uniformity_loss(z, t=2.0):
    """Wang-Isola 均匀性损失（§2.2.9 EBReg/IConE 退化方案）：log Σ_{i≠j} exp(-t·‖z_i-z_j‖²)。

    z 已 ℓ₂ 归一化（作用于 [CLS] 对齐嵌入）。最小化它 = 最大化特征在超球面上的铺开度，
    构造上排除塌缩：塌缩（全同）时 ‖z_i-z_j‖=0 → 损失=log(1)=0（最大值）；存在不同样本时
    对应 exp 项 <1 → 均值 <1 → log<0（严格更小）。Lean: EBReg.distinct_pair_implies_pos_dist。
    无参数、O(B²) batch 内两两排斥（Z @ Zᵀ 一次 matmul 矩阵化）；B<2 时退化为 0。
    """
    n = z.size(0)
    if n < 2:
        return torch.zeros((), device=z.device)
    z = F.normalize(z, dim=-1)
    sq = z @ z.t()  # [B,B] 余弦相似度
    dist_sq = 2.0 - 2.0 * sq  # ‖z_i-z_j‖² = 2(1-cos)，对角线=0
    mask = ~torch.eye(n, dtype=torch.bool, device=z.device)
    off_diag = dist_sq.masked_select(mask)  # [B*(B-1)]
    return torch.log(torch.exp(-t * off_diag).mean().clamp_min(1e-8))


def gram_anchor_loss(z_student, z_teacher, max_tokens=0):
    """DINOv3 Gram-anchoring（§3.4）：锚定 dense 特征 Gram 矩阵到冻结 Gram teacher。

    L_Gram = ‖X_S·X_Sᵀ − X_G·X_Gᵀ‖²_F，X 为 L2 归一化的 dense 特征（[B,N,d] → [B,N,N] Gram）。
    z_teacher 来自冻结锚点（no_grad）；塌缩时学生 Gram 退化为全 1（秩 1），与非塌缩 teacher
    的 Gram 差异 > 0，故把学生从塌缩推开。

    max_tokens>0 且 N>max_tokens 时，对 N 维无放回随机采样 K=max_tokens 个 token，student/teacher
    共用同一组索引（保证两个 Gram 的行列一一对应），显存/算力从 O(N²) 降到 O(K²)。这是完整 Gram
    的随机子采样近似，不改变 L_Gram 的数学形式（§3.4），仅作用于计算实现（A800 80GB 3B 档需要）。
    """
    xs = F.normalize(z_student, dim=-1)
    xg = F.normalize(z_teacher, dim=-1)
    n = xs.size(1)
    if max_tokens and max_tokens > 0 and n > max_tokens:
        idx = torch.randperm(n, device=xs.device)[:max_tokens]
        xs = xs[:, idx]
        xg = xg[:, idx]
    gs = torch.bmm(xs, xs.transpose(1, 2))
    gg = torch.bmm(xg, xg.transpose(1, 2))
    return F.mse_loss(gs, gg)


def rate_loss(b):
    """码率正则（§2.6 式 665）：b_t 的均值 = 每 token 平均码率预算 R。

    最小化 R 即「用更少比特装下同样信息」，与重建失真构成率失真权衡 R+λD；
    梯度经 b_t → ρ → 记忆投影 (k_proj, v_proj) 回传，使记忆学得更会吸收冗余（ρ↓）。
    b 为 None（未启用 ρ 压缩）时返回 None，由调用方置零。
    """
    if b is None:
        return None
    return b.mean()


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


def _maybe_l2_normalize(x, enabled):
    """align_normalize 开启时对对齐张量做 L2 归一化（§2.2.8.2 路径 b / 定理 4）。

    让软对齐损失 A 只依赖表征方向、不依赖整体幅度；F.normalize 在零向量处返回 0（eps 兜底），
    连续映射保 Z 连续（§2.6，不引入量化瓶颈）。enabled=False 时恒等（旧行为，向后兼容）。
    """
    return F.normalize(x, dim=-1) if enabled else x


def alignment_loss(model, img_cls, txt_cls):
    """按 cfg.alignment_method 分派软对齐损失（§3.4），默认 BYOL。

    cfg.align_normalize=True 时，四个对齐张量（online img/txt + target img/txt）在进损失前
    做 L2 归一化：align 与表征幅度解耦（定理 cosineAlignLoss_scale_invariant），无法通过压缩
    跨样本幅度降低损失 ⇒ 削弱 A'(0) 的幅度分量、打破低位锁死（local_min_right_of_collapse）。
    注意：反塌缩 align_gauss/align_var 仍作用在未归一化的 model.embed 原始输出上（forward_losses
    单独取 model.embed），需测原始 std 才能产生逃逸梯度——归一化只影响 align 项，二者解耦。
    byol/infonce 的 cosine 内部已归一化（定理 4 天然满足），归一化幂等无副作用；主要补齐
    dino/dinov3（softmax 对正缩放不不变 + DINOHead.student 无 final LayerNorm ⇒ 幅度自由）。
    """
    cfg = model.cfg
    norm = bool(getattr(cfg, "align_normalize", False))
    if cfg.alignment_method == "infonce":
        # info_nce 内部已 F.normalize，对齐幅度天然解耦（定理 4），无需额外动作
        return info_nce(model.proj(img_cls), model.proj(txt_cls), cfg.temperature)
    if cfg.alignment_method == "byol":
        return byol_loss(
            _maybe_l2_normalize(model.align(img_cls), norm),
            _maybe_l2_normalize(model.align(txt_cls), norm),
            _maybe_l2_normalize(model.align.target(img_cls), norm),
            _maybe_l2_normalize(model.align.target(txt_cls), norm),
        )
    if cfg.alignment_method in ("dino", "dinov3"):
        return dino_loss(
            _maybe_l2_normalize(model.align(img_cls), norm),
            _maybe_l2_normalize(model.align(txt_cls), norm),
            _maybe_l2_normalize(model.align.teacher_forward(img_cls), norm),
            _maybe_l2_normalize(model.align.teacher_forward(txt_cls), norm),
            cfg.dino_student_temp, cfg.dino_teacher_temp,
        )
    return torch.zeros((), device=img_cls.device)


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


def curriculum_stage(step, total_steps, cfg):
    """§3.4.2 阶段标签：S1 写/建 Z → S2 压/ρ → S3 推理/Ψ 改端。

    S4（生成/Flow）是主训练结束后独立的 train_flow_stage，不在此主预训阶段内。
    curriculum_enabled=False 时返回 "off"（旁路，等价旧行为）；缺步数信息时按后期处理。
    """
    if not cfg.curriculum_enabled:
        return "off"
    if step is None or total_steps is None:
        return "S3"
    t = step / max(1, total_steps)
    if t < cfg.curriculum_s1_end:
        return "S1"
    if t < cfg.curriculum_s3_start:
        return "S2"
    return "S3"


def curriculum_gates(step, total_steps, cfg):
    """§3.4.2 平稳性门控：返回各损失项的门控系数（curriculum_enabled=False 时全 1.0）。

    数学根基：Curriculum.lean 定理 1（目标漂移 ⟹ 最优解非 Cauchy 不收敛）
    + 定理 5（阶段适定性链 S1→S2→S3→S4）：在上游表征 ε-平稳前，把依赖它的下游目标门控为 0。
      - flow：flow_in_pretrain=False 时主预训不计 flow（Flow 仅在冻结 E 的 S4 训练）；
      - psi_change（L_consist/L_gen）：t<s3_start 时为 0（Z_tgt 未平稳，改端无稳定最优解）；
      - psi_read（readout/stop）：S1/S2 低权重 curriculum_psi_read_scale（学拟合 Z 的头，薄接口先接入）；
      - psi_reg（var/h_var/h_cov）：S1/S2 权重 curriculum_psi_reg_scale（纯正则、固定阈值、目标不漂移，无需薄接入）；
      - rate：t<rho_start 时码率损失权重 0（前端/主干未平稳时 ρ 记忆不适定，warmup）；
      - anchor/new：PAC p_anchor 缩放锚/新模态损失权重（损失权重门控近似单模态投喂，见 README 问题 14）。
    """
    if not cfg.curriculum_enabled:
        return dict(flow=1.0, psi_read=1.0, psi_reg=1.0, psi_change=1.0, rate=1.0,
                    anchor=1.0, new=1.0, score_anchor=1.0)
    if step is None or total_steps is None:
        t = 1.0  # 评估/缺步数：按已收敛处理，不门控
    else:
        t = step / max(1, total_steps)
    flow_gate = 1.0 if cfg.flow_in_pretrain else 0.0
    before_s3 = t < cfg.curriculum_s3_start
    psi_read = cfg.curriculum_psi_read_scale if before_s3 else 1.0
    psi_reg = cfg.curriculum_psi_reg_scale if before_s3 else 1.0
    psi_change = 0.0 if before_s3 else cfg.curriculum_psi_change_scale
    rate_gate = 0.0 if t < cfg.curriculum_rho_start else 1.0
    # score_anchor（EBReg encoder 反塌缩）依赖 DSM score 头预热 + Z 建立：score 头零初始化时
    # s=0，‖z+s‖² 会把 z 拉向 0（加剧塌缩），故 S1 阶段（先写/建 Z）门控为 0，S2 起启用。
    score_anchor_gate = 0.0 if t < cfg.curriculum_s1_end else 1.0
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
                rate=rate_gate, anchor=anchor_gate, new=new_gate, score_anchor=score_anchor_gate)


def align_weight_schedule(step, cfg):
    """软对齐权重 warmup：前 align_warmup_steps 步把 align_weight 从 0 线性 ramp 到目标值。

    实测依据（math.md §2.2.8 梯度动力学 caveat，fix7 梯度诊断）：DINO 软对齐损失对投影器/
    编码器的梯度范数是反塌缩逃逸项（align_var/align_gauss）的 ~1000×，而编码器初始化时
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


def psi_losses(model, img_z, txt_z, img_ctx, txt_ctx, img_tgt, txt_tgt):
    """PSCO 算子（§3.7.3 + §3.7）损失：防塌缩五道 + 推理两目标。

    - readout（防线 2）：读出头锚定 Z* 重建输入 Z（塌成常数则重建不了）；
    - var（防线 3）：方差正则，防维度塌缩；
    - h_var/h_cov（防线 4）：h=H(Z) 的信息量约束（VICReg 方差 + 协方差），防 h 塌缩为常数
      使算子退化为常值映射；
    - nontriv（防线 5）：轨迹非平凡性，瞬态段首步位移下界，防算子首步跳不动点；
    - stop（§3.7 L_stop）：不动点/停止正则，Ψ_h(Z_clean)≈Z_clean，读端 g_change→0 退化为恒等；
    - consist（§3.7 L_consist）：路径无关一致性，Ψ_h(Z_ctx)≈Z_tgt，改端把上下文变换到目标。

    返回按模态拆分的 dict；供 forward_losses 做 PAC 模态门控与课程阶段门控
    （读端薄接口 readout/stop 属 psi_read 门控，纯正则 var/h_var/h_cov 属 psi_reg 门控，改端 consist/gen/nontriv 属 psi_change 门控）。
    """
    out = {}
    img_star = model.psi_layer(img_z)
    txt_star = model.psi_layer(txt_z)
    out["readout_i"] = (model.psi_layer.readout(img_star) - img_z).pow(2).mean()
    out["readout_t"] = (model.psi_layer.readout(txt_star) - txt_z).pow(2).mean()
    out["var_i"] = variance_loss(img_star)
    out["var_t"] = variance_loss(txt_star)
    # §3.7 L_stop：干净 Z 已是不动点（读端恒等，改分量 g_change→0）
    out["stop_i"] = (img_star - img_z).pow(2).mean()
    out["stop_t"] = (txt_star - txt_z).pow(2).mean()
    # §3.7.3 防线 4：h 信息量约束（VICReg 方差 + 协方差，防 h 塌缩为常数 → 算子退化为常值映射）
    h_i = model.psi_layer.infer_h(img_z)
    h_t = model.psi_layer.infer_h(txt_z)
    # 命题 B（§2.2.8 实现补强第 5 条）：h 的反塌缩统计跨 grad_accum microbatch 合并，
    # 与对齐投影 AC buffer 同语义（BatchNorm：统计共享、梯度只回传当前样本）——
    # 把有效样本从 microbatch B 扩到 grad_accum·B，降低方差/协方差估计噪声、补回组间信号，
    # 使 ψ_h_var/ψ_h_cov 的逃逸梯度在小 B 下也稳定（定理 B2：单样本杠杆 ~1/n）。
    if getattr(model.cfg, "psi_h_ac_buffer", True):
        buf_h_i = getattr(model, "_ac_buf_h_i", None) or []
        buf_h_t = getattr(model, "_ac_buf_h_t", None) or []
        pool_h_i = torch.cat([*buf_h_i, h_i], dim=0) if buf_h_i else h_i
        pool_h_t = torch.cat([*buf_h_t, h_t], dim=0) if buf_h_t else h_t
        model._ac_buf_h_i = buf_h_i + [h_i.detach()]
        model._ac_buf_h_t = buf_h_t + [h_t.detach()]
    else:
        pool_h_i, pool_h_t = h_i, h_t
    out["h_var_i"] = variance_loss(pool_h_i)
    out["h_var_t"] = variance_loss(pool_h_t)
    out["h_cov_i"] = covariance_loss(pool_h_i)
    out["h_cov_t"] = covariance_loss(pool_h_t)
    # §3.7 L_consist：算子把掩码上下文变换到干净目标（改端，改分量 g_change→1）
    img_ctx_star = model.psi_layer(img_ctx)
    txt_ctx_star = model.psi_layer(txt_ctx)
    out["consist_i"] = (img_ctx_star - img_tgt).pow(2).mean()
    out["consist_t"] = (txt_ctx_star - txt_tgt).pow(2).mean()
    # §3.7.3 防线 5：轨迹非平凡性（改端瞬态段首步位移下界，防算子首步跳不动点）
    disp_i = model.psi_layer.first_step_disp(img_ctx)
    disp_t = model.psi_layer.first_step_disp(txt_ctx)
    out["nontriv_i"] = F.relu(model.cfg.psi_nontriv_eps - disp_i)
    out["nontriv_t"] = F.relu(model.cfg.psi_nontriv_eps - disp_t)
    out["img_ctx_star"] = img_ctx_star
    out["txt_ctx_star"] = txt_ctx_star
    return out


def maybe_autocast(device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def forward_losses(model, img, txt, pad_id, mask_id, step=None, total_steps=None):
    """跑通「编码 → 对齐/推理 → 解码」，返回 (总损失, 分项损失 dict, 诊断统计 dict)。

    诊断统计（第三项）不参与反传，仅为 TensorBoard 观测服务：ρ 保留率、潜空间 std/均值、
    跨模态余弦、交叉掩码比例、文本重建准确率，用于验证 math.md 核心命题是否成立。
    未启用的模块对应键不出现（而非写 0），避免曲线噪声。

    step/total_steps 供交叉掩码递进 ρ_mask(t) 与 PAC 锚概率调度使用；None 时取中值。
    """
    cfg = model.cfg
    batch = img.size(0)
    device = img.device

    # —— 课程门控（§3.4.2）：上游 ε-平稳前下游目标权重置 0；curriculum_enabled=False 时全 1 ——
    gates = curriculum_gates(step, total_steps, cfg)
    anchor_is_img = cfg.anchor_modality == "image"
    # §3.4.2 先写后压：S1（t<curriculum_rho_start）时 ρ 压缩休眠（不丢 token、不产生码率信号），
    # S2 起激活（丢 token + 码率 warmup）。curriculum_enabled=False 时 gates["rate"]=1 → 恒激活（旧行为）。
    rho_active = gates["rate"] > 0.0

    # §2.11.2 方向 B：本步用「上一步 EMA 的 s_m」调制 ρ 阈值（滞后反馈，诚实处理循环依赖）。
    # clone：buffer 在本步末尾会被 EMA 原地更新，读取副本避免 autograd 版本冲突；
    # 且 health_s 是统计反馈信号（命题 B3），不参与 θ 反传，detach 正确。
    hi = model.health_s_img.detach().clone() if cfg.rho_health_enabled else None
    ht = model.health_s_txt.detach().clone() if cfg.rho_health_enabled else None

    # —— 编码（在线，干净 + 掩码）——
    img_cls, img_tokens = model.image_online(img, rho_active=rho_active, health_s=hi)
    txt_cls, txt_tokens = model.text_online(txt, rho_active=rho_active, pad_id=pad_id, health_s=ht)
    # 命题 D 修复 1（§2.2.8.1.4）：捕获归一化前 pooled——必须在下方掩码 forward 覆盖
    # last_pooled 之前取，逃逸损失前移需 clean 输入的 pooled（保留计算图，不 detach）。
    img_pooled = model.image_online.last_pooled
    txt_pooled = model.text_online.last_pooled
    # 码率信号 b_t（§2.6 式 665）：取自在线编码器干净输入，表示编码完整输入所需码率。
    # 必须在掩码 forward（下面）覆盖 last_b 之前捕获。
    img_b = model.image_online.last_b
    txt_b = model.text_online.last_b
    # §2.11.1 方向 A：捕获标定后 tokens（下方掩码 forward 会覆盖 last_calib），供方差谱匹配损失。
    calib_img = getattr(model.image_online, "last_calib", None)
    calib_txt = getattr(model.text_online, "last_calib", None)
    # §2.11.2 方向 B：用本步干净 z 算 s_m = (1/d)Σ_j std_ℓ(z)，EMA 回写 buffer 供下一步调制。
    # detach 切断 s_m→ρ 阈值的梯度环（命题 B3 诚实：反馈是统计通路，不参与 θ 反传）。
    if cfg.rho_health_enabled:
        with torch.no_grad():
            s_img = img_tokens.detach().std(dim=1).mean()   # [B,L,d] → std over L → 标量
            s_txt = txt_tokens.detach().std(dim=1).mean()
            tau = cfg.rho_health_ema
            model.health_s_img.mul_(1.0 - tau).add_(tau * s_img)
            model.health_s_txt.mul_(1.0 - tau).add_(tau * s_txt)

    img_mask = (
        block_mask_patches(batch, cfg.n_patches, cfg.mask_ratio, device, cfg.block_mask_num)
        if cfg.block_mask else mask_patches(batch, cfg.n_patches, cfg.mask_ratio, device)
    )
    txt_masked = mask_text(txt, mask_id, cfg.mask_ratio, device)
    _, img_ctx = model.image_online(img, mask=img_mask, rho_active=rho_active, health_s=hi)
    _, txt_ctx = model.text_online(txt_masked, rho_active=rho_active, pad_id=pad_id, health_s=ht)

    # —— 目标（EMA、无梯度）——
    with torch.no_grad():
        _, img_tgt = model.image_target(img, rho_active=rho_active, health_s=hi)
        _, txt_tgt = model.text_target(txt, rho_active=rho_active, pad_id=pad_id, health_s=ht)
        pool_img_tgt = img_tgt.mean(dim=1)
        pool_txt_tgt = txt_tgt.mean(dim=1)
        # 冻结锚点 f₀（§2.2.4(d)）：cls_readout 与 Gram-anchoring 的不漂移目标
        if getattr(model, "anchor_image", None) is not None:
            _, img_anchor = model.anchor_image(img, rho_active=False)
            _, txt_anchor = model.anchor_text(txt, rho_active=False, pad_id=pad_id)
        else:
            img_anchor, txt_anchor = img_tgt, txt_tgt
        pool_img_anchor = img_anchor.mean(dim=1)
        pool_txt_anchor = txt_anchor.mean(dim=1)

    def mscale(img_term, txt_term):
        """按 PAC p_anchor 缩放锚/新模态损失（损失权重门控近似单模态投喂，README 问题 14）。"""
        a = gates["anchor"] if anchor_is_img else gates["new"]
        n = gates["new"] if anchor_is_img else gates["anchor"]
        return a * img_term + n * txt_term

    # —— 推理：JEPA 潜预测（按模态拆分，供 mscale 门控）——
    img_pred = model.image_predictor(img_ctx)
    txt_pred = model.text_predictor(txt_ctx)
    jepa_i = cosine_loss(img_pred, img_tgt)
    jepa_t = cosine_loss(txt_pred, txt_tgt)

    # —— 解码：自重建 ——
    img_self = model.image_decoder(img_tokens)
    txt_self = model.text_decoder(txt_tokens)
    recon_img_self = F.mse_loss(img_self, img)
    recon_txt_self = F.cross_entropy(
        txt_self.reshape(-1, txt_self.size(-1)), txt.reshape(-1), ignore_index=pad_id
    )

    # —— 解码：硬对齐（双向重建，穿过同一个 Z）；按目标模态归属 ——
    img_cross = model.image_decoder(txt_tokens)   # 文本 token → 图像
    txt_cross = model.text_decoder(img_tokens)    # 图像 token → 文本
    recon_img_cross = F.mse_loss(img_cross, img)
    recon_txt_cross = F.cross_entropy(
        txt_cross.reshape(-1, txt_cross.size(-1)), txt.reshape(-1), ignore_index=pad_id
    )

    # 跨模态软对齐：锚/新共同参与（正是「新模态向锚对齐」的信号），不按 p_anchor 门控
    align = alignment_loss(model, img_cls, txt_cls)
    # 软对齐权重 warmup（§2.2.8）：前 align_warmup_steps 步从 0 ramp，让反塌缩先铺开表征。
    align_w = align_weight_schedule(step, cfg)
    var_i = variance_loss(img_tokens)
    var_t = variance_loss(txt_tokens)
    # —— token 序列 Z 的协方差去相关（§2.2.4(c) 补足）：原协方差只作用在对齐投影空间（CLS），
    #    而 token 序列（重建 + JEPA 的核心潜变量）只受方差约束、无去相关，仍可低秩塌缩。
    #    方差管「每个维度有足够方差」，协方差管「维度间不冗余」，二者合起来才是完整 VICReg。
    cov_i = covariance_loss(img_tokens.reshape(-1, img_tokens.size(-1)))
    cov_t = covariance_loss(txt_tokens.reshape(-1, txt_tokens.size(-1)))
    # —— 对齐投影空间反塌缩（VICReg 方差 + 协方差）：补足 BYOL 余弦 + LayerNorm 无防塌缩的缺口。
    #    math.md §2.2.4 ⚠️ 已指出「余弦 + EMA 不能排除塌缩」；CLS 只受对齐损失监督，故需在此显式正则。
    align_var = torch.zeros((), device=device)
    align_cov = torch.zeros((), device=device)
    align_gauss = torch.zeros((), device=device)
    align_unif = torch.zeros((), device=device)
    align_ema_var = torch.zeros((), device=device)
    if model.align is not None or cfg.alignment_method == "infonce":
        align_rep_i = model.embed(img_cls)
        align_rep_t = model.embed(txt_cls)
        # 有效 batch 统计（math.md §2.2.8 梯度动力学 + 小 batch caveat）：per-microbatch 的
        # micro-batch B 太小（显存受限下常为 2–3）时，batch 内二阶统计（var/gauss/cov/uniformity）
        # 估计噪声极大，且 gauss 在 σ≈0 处逃逸梯度消失；grad_accum 只累加梯度、不合并统计，
        # 故有效 batch 并未真正变大。这里把同一 accum 窗口内**先前** microbatch 的对齐投影
        # （detach，不回传梯度）与当前 microbatch 的投影（带梯度）拼接，在
        # B_eff = 窗口内累计样本数上估计统计量——当前样本获得基于更大样本的反塌缩梯度
        # （与 BatchNorm 同语义：统计量跨样本共享、梯度只回传当前样本）。
        # 缓冲由 train.py 在每个 optimizer step 开始时 _reset_ac_buffer() 清空；
        # grad_accum=1 时缓冲恒空，退化为原 per-microbatch 行为（向后兼容）。
        buf_i = getattr(model, "_ac_buf_i", None) or []
        buf_t = getattr(model, "_ac_buf_t", None) or []
        pool_i = torch.cat([*buf_i, align_rep_i], dim=0) if buf_i else align_rep_i
        pool_t = torch.cat([*buf_t, align_rep_t], dim=0) if buf_t else align_rep_t
        align_var = 0.5 * (variance_loss(pool_i) + variance_loss(pool_t))
        align_cov = 0.5 * (covariance_loss(pool_i) + covariance_loss(pool_t))
        align_gauss = 0.5 * (gauss_penalty(pool_i) + gauss_penalty(pool_t))
        # —— EMA 方差估计量反塌缩(命题 9/P3,§2.2.8):目标固定=1,估计量跨 step EMA 平滑降噪声 ——
        # 小 batch 逐维 var 秩亏+噪声大,EMA 把瞬时估计方差降到 α/(2−α) 倍(Lean: weight_sq_sum_tendsto);
        # α=1 退化为瞬时估计,w=0 关闭(默认)。v_ema 写回 model(跨 step 持久,与 _ac_buf 每 step 重置不同)。
        ema_w = float(getattr(cfg, "align_ema_weight", 0.0))
        if ema_w > 0:
            ema_alpha = float(getattr(cfg, "align_ema_alpha", 1.0))
            v_cur_i = pool_i.reshape(-1, pool_i.size(-1)).var(dim=0, unbiased=False)
            v_cur_t = pool_t.reshape(-1, pool_t.size(-1)).var(dim=0, unbiased=False)
            if getattr(model, "_ema_var_buf_i", None) is None:
                model._ema_var_buf_i = v_cur_i.detach()
                model._ema_var_buf_t = v_cur_t.detach()
            model._ema_var_buf_i = ema_alpha * v_cur_i + (1.0 - ema_alpha) * model._ema_var_buf_i.detach()
            model._ema_var_buf_t = ema_alpha * v_cur_t + (1.0 - ema_alpha) * model._ema_var_buf_t.detach()
            align_ema_var = 0.5 * (((model._ema_var_buf_i - 1.0) ** 2).mean()
                                   + ((model._ema_var_buf_t - 1.0) ** 2).mean())
        # Wang-Isola 均匀性（§2.2.9）：超球面铺开排斥，补方差/协方差之外的「样本级」防塌缩。
        align_unif = 0.5 * (uniformity_loss(pool_i, cfg.uniformity_temp)
                            + uniformity_loss(pool_t, cfg.uniformity_temp))
        # 累积当前 microbatch（detach）供同窗口后续 microbatch 的统计估计使用
        model._ac_buf_i = buf_i + [align_rep_i.detach()]
        model._ac_buf_t = buf_t + [align_rep_t.detach()]
    # —— CLS 读出头锚定（§3.7.3 防线 2）：CLS 预测冻结锚点 f₀ 的池化 token（不漂移），防 CLS 退化塌缩 ——
    cls_readout_i = F.mse_loss(model.cls_readout(img_cls), pool_img_anchor)
    cls_readout_t = F.mse_loss(model.cls_readout(txt_cls), pool_txt_anchor)
    # —— readout 均匀性（§2.2.8 修复：塌缩精确发生点=归一化 readout 方向）——
    # 直接把 uniformity_loss 作用在 L2 归一化 readout img_cls/txt_cls（投影前），命中
    # readout_cos_img 可观测坐标（fresh-init 0.94→训练 0.98 的结构性均值池化塌缩；
    # token 主干 rank-1 R²=0.37 未塌，被 N=1024 均值池化洗掉）。无门控、从 step 1 生效
    # （同 align_var/align_gauss）；B<2 时 uniformity_loss 自返 0，安全。
    # 不拼接 ac 缓冲：两点均匀性在 B=2 非退化（Lean: twoPointUnif_*），恰是本配置 microbatch。
    readout_unif = 0.5 * (uniformity_loss(img_cls, cfg.uniformity_temp)
                          + uniformity_loss(txt_cls, cfg.uniformity_temp))
    # —— readout 空间配对跨模态对齐（命题 C，math.md §2.2.8 实现补强第 7 项）——
    # 实测 cross_cos_sim（配对 img-txt 投影余弦）从 0.51 降至 ~0：readout_unif 只推开
    # 同模态对，无项把配对跨模态对拉到一起。本项在 L2 归一化 readout 空间拉近配对对
    # （1-cos = ½‖u-v‖²），与 uniformity 作用在不相交的对上；保 Z 连续、不破坏塌缩排除
    # （Lean Uniformity.pairAlign_continuous / combined_excludes_collapse）。
    # 默认权重 0 = 关闭，向后兼容；B≥1 恒良定义（单配对亦无 0/0）。
    pair_readout_align = (1.0 - F.cosine_similarity(img_cls, txt_cls, dim=-1)).mean()
    # —— DINOv3 Gram-anchoring（§3.4）：dense 特征 Gram 锚到冻结 Gram teacher（anchor f₀）——
    gram_i = gram_t = torch.zeros((), device=device)
    if cfg.alignment_method == "dinov3" and getattr(model, "anchor_image", None) is not None:
        gram_i = gram_anchor_loss(img_tokens, img_anchor, cfg.gram_max_tokens)
        gram_t = gram_anchor_loss(txt_tokens, txt_anchor, cfg.gram_max_tokens)
    # §2.11.3 方向 C：码率拆为 per-modality（命题 C1：共享单 λ 一般无法同时命中两模态紧约束）。
    rate = torch.zeros((), device=device)
    rate_i = torch.zeros((), device=device)
    rate_t = torch.zeros((), device=device)
    if cfg.rho_compress and img_b is not None and txt_b is not None:
        rate_i = img_b.mean()
        rate_t = txt_b.mean()
        rate = 0.5 * (rate_i + rate_t)   # 聚合保留供诊断/旧 parts 键

    # §2.11.1 方向 A：两模态标定后方差谱匹配到共享几何均值 σ̄（命题 A3 压缩 Bures 距离）。
    # σ̂^(m)_j = std_ℓ([C_m(u_m)]_{:,j}) 沿序列 L 取，B 稳健（L≫d，单样本满秩可估）。
    calib_align = torch.zeros((), device=device)
    if cfg.calib_enabled and cfg.calib_var_weight > 0 and calib_img is not None and calib_txt is not None:
        si = calib_img.std(dim=1).mean(0)          # [H]
        st = calib_txt.std(dim=1).mean(0)          # [H]
        sbar = torch.sqrt(si.detach() * st.detach() + 1e-8)   # σ̄ 共享目标（detach 稳定训练）
        calib_align = ((si - sbar) ** 2).mean() + ((st - sbar) ** 2).mean()

    # §2.11.4 方向 D：共享摘要 Ŵ_m = [μ_m; σ_m] 的跨模态方差谱对齐（两模态在 Ŵ 边缘对齐）。
    # 这里取 Ŵ 的 σ 分量（沿 L 聚合，B 稳健），目标 = 两模态几何均值（detach）；使 img/txt 的
    # z 空间方差谱互相靠拢，是 A 在 z 空间的合拢。默认 0 关闭，开启时才产生训练信号。
    summary_align = torch.zeros((), device=device)
    if cfg.summary_align_weight > 0:
        wi = img_tokens.std(dim=1).mean(0)
        wt = txt_tokens.std(dim=1).mean(0)
        wbar = torch.sqrt(wi.detach() * wt.detach() + 1e-8)
        summary_align = ((wi - wbar) ** 2).mean() + ((wt - wbar) ** 2).mean()

    # —— 交叉掩码（§3.2 式 18）：本模态剩余 + 其他模态联合预测被掩部分，防模态坍缩 ——
    cross_pred_i = torch.zeros((), device=device)
    cross_pred_t = torch.zeros((), device=device)
    cm_ratio = None  # 实际使用的交叉掩码比例（供诊断日志，验证递进调度）
    if cfg.cross_mask and model.cross_mask_predictor is not None:
        cm_ratio = cross_mask_ratio(
            step, total_steps, cfg.cross_mask_ratio_start, cfg.cross_mask_ratio_end
        )
        cm_img_mask = mask_patches(batch, cfg.n_patches, cm_ratio, device)
        cm_txt_masked = mask_text(txt, mask_id, cm_ratio, device)
        _, cm_img_ctx = model.image_online(img, mask=cm_img_mask, rho_active=rho_active, health_s=hi)
        _, cm_txt_ctx = model.text_online(cm_txt_masked, rho_active=rho_active, pad_id=pad_id, health_s=ht)
        cm_pred_img, cm_pred_txt = model.cross_mask_predictor(cm_img_ctx, cm_txt_ctx)
        cross_pred_i = cosine_loss(cm_pred_img, img_tgt)
        cross_pred_t = cosine_loss(cm_pred_txt, txt_tgt)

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
        p = psi_losses(model, img_tokens, txt_tokens, img_ctx, txt_ctx, img_tgt, txt_tgt)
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
            img_gen = model.image_decoder(img_ctx_star)
            txt_gen = model.text_decoder(txt_ctx_star)
            psi_gen_i = F.mse_loss(img_gen, img)
            psi_gen_t = F.cross_entropy(
                txt_gen.reshape(-1, txt_gen.size(-1)), txt.reshape(-1), ignore_index=pad_id
            )

    # —— Flow Matching（§4.1.2 + §4.1.8）：curriculum 门控（flow_in_pretrain=False 时主预训不计）——
    flow_i = flow_t = torch.zeros((), device=device)
    flow_cond_i = flow_cond_t = torch.zeros((), device=device)
    if cfg.flow_enabled and model.velocity is not None and gates["flow"] > 0:
        flow_i = flow_loss(model.velocity, img_tgt)
        flow_t = flow_loss(model.velocity, txt_tgt)
        if cfg.flow_cond_enabled:
            # 条件流（§4.1.8）：text→image（目标=图像）+ image→text（目标=文本），按目标模态归属
            flow_cond_i = conditional_flow_loss(model.velocity, txt_tgt, img_tgt)
            flow_cond_t = conditional_flow_loss(model.velocity, img_tgt, txt_tgt)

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
        # L1 效率：gates["score_anchor"]==0（S1，t<curriculum_s1_end）时总损失此项乘 0
        # （L637），跳过 score 头前向——损失值与梯度等价（score_anchor_i/t 已初始化为 0）。
        # S2 起门控=1 后照常计算。DSM 不受影响（始终是表征层反塌缩主信号）。
        if gates["score_anchor"] > 0:
            score_anchor_i = score_anchor_loss(img_tokens, model.velocity.score, cfg.score_anchor_sigma)
            score_anchor_t = score_anchor_loss(txt_tokens, model.velocity.score, cfg.score_anchor_sigma)

    # —— 命题 D（§2.2.8.1.4）：修复 1 逃逸损失前移到归一化前 pooled + 修复 2 token 有效秩 IPR ——
    # 默认权重 0（向后兼容）；gates["psi_reg"] 门控与 h 反塌缩一致（S1/S2 课程缩放）。
    if img_pooled is not None:
        pooled_var_i = variance_loss(img_pooled)
        pooled_cov_i = covariance_loss(img_pooled)
    else:
        pooled_var_i = pooled_cov_i = torch.zeros((), device=device)
    if txt_pooled is not None:
        pooled_var_t = variance_loss(txt_pooled)
        pooled_cov_t = covariance_loss(txt_pooled)
    else:
        pooled_var_t = pooled_cov_t = torch.zeros((), device=device)
    # —— 命题 D 修正：token_rank IPR 必须在 B_eff≥3 上估计 ——
    # B=2 时 batch 居中恒为秩 1（zc=[v;-v]）⇒ IPR≡1（常数、零梯度，Lean
    # centered_two_gram_ipr_one），故 Fix2 在 per-microbatch B=2 完全失效——TF token_ipr_img
    # 钉在 0.9996 是测量假象，并非 token 真塌缩（B=32 实测真值 IPR≈0.20）。把同一 grad_accum
    # 窗口内先前 microbatch 的摊平 token（detach，不回传梯度）与当前 microbatch（带梯度）拼接，
    # 在 B_eff = 窗口累计样本数上估计 IPR——与 align 路径 _ac_buf_{i,t} 同语义（见 L462-486）：
    # 统计量跨样本共享、梯度只回传当前样本。缓冲由 train.py 每 optimizer step _reset_ac_buffer
    # 清空；grad_accum=1 时缓冲恒空，退化为原 per-microbatch 行为（向后兼容）。
    # 显存：仅存 (grad_accum-1) 份 detach 摊平 token；3B 档 N=4096,d=768,B=2,gs=3 ⇒ ~50MB，可忽略。
    tok_buf_i = getattr(model, "_ac_buf_tok_i", None) or []
    tok_buf_t = getattr(model, "_ac_buf_tok_t", None) or []
    img_tok_flat = img_tokens.reshape(img_tokens.size(0), -1)
    txt_tok_flat = txt_tokens.reshape(txt_tokens.size(0), -1)
    tok_pool_i = torch.cat([*tok_buf_i, img_tok_flat], dim=0) if tok_buf_i else img_tok_flat
    tok_pool_t = torch.cat([*tok_buf_t, txt_tok_flat], dim=0) if tok_buf_t else txt_tok_flat
    token_rank_i = token_rank_loss(tok_pool_i)
    token_rank_t = token_rank_loss(tok_pool_t)
    model._ac_buf_tok_i = tok_buf_i + [img_tok_flat.detach()]
    model._ac_buf_tok_t = tok_buf_t + [txt_tok_flat.detach()]

    # §2.11.3 方向 C：解析 per-modality 码率权重 λ_m（自适应从 buffer 读；否则静态 cfg，
    # −1 回退共享 rho_rate_weight 保持向后兼容）。
    if cfg.rho_rate_adaptive:
        # λ_m 是拉格朗日乘子：θ 步内固定，由末尾的对偶上升单独更新 ⇒ detach 不进 θ 梯度图。
        # clone 与 health_s 同理：末尾 .add_().clamp_() 会改 buffer 版本，图里必须用独立副本。
        lam_i = model.lambda_rate_i.detach().clone()
        lam_t = model.lambda_rate_t.detach().clone()
    else:
        lam_i = cfg.rho_rate_weight_i if cfg.rho_rate_weight_i >= 0 else cfg.rho_rate_weight
        lam_t = cfg.rho_rate_weight_t if cfg.rho_rate_weight_t >= 0 else cfg.rho_rate_weight

    # —— 组装总损失：PAC 模态门控（mscale）× 课程阶段门控（gates）——
    total = (
        cfg.jepa_weight * mscale(jepa_i, jepa_t)
        + cfg.recon_weight * mscale(recon_img_self, recon_txt_self)
        + cfg.cross_weight * mscale(recon_img_cross, recon_txt_cross)
        + align_w * align
        + cfg.var_weight * mscale(var_i, var_t)
        + cfg.cov_weight * mscale(cov_i, cov_t)
        + cfg.align_var_weight * align_var
        + cfg.align_cov_weight * align_cov
        + cfg.align_gauss_weight * align_gauss
        + cfg.align_ema_weight * align_ema_var
        + cfg.uniformity_weight * align_unif
        + cfg.readout_unif_weight * readout_unif
        + cfg.pair_readout_align_weight * pair_readout_align
        + cfg.gram_anchor_weight * mscale(gram_i, gram_t)
        + cfg.cls_readout_weight * mscale(cls_readout_i, cls_readout_t)
        + lam_i * rate_i * gates["rate"] + lam_t * rate_t * gates["rate"]
        + cfg.calib_var_weight * calib_align
        + cfg.summary_align_weight * summary_align
        + cfg.cross_mask_weight * mscale(cross_pred_i, cross_pred_t)
        + cfg.psi_readout_weight * mscale(psi_readout_i, psi_readout_t) * gates["psi_read"]
        + cfg.psi_stop_weight * mscale(psi_stop_i, psi_stop_t) * gates["psi_read"]
        + cfg.psi_var_weight * mscale(psi_var_i, psi_var_t) * gates["psi_reg"]
        + cfg.psi_h_var_weight * mscale(psi_h_var_i, psi_h_var_t) * gates["psi_reg"]
        + cfg.psi_h_cov_weight * mscale(psi_h_cov_i, psi_h_cov_t) * gates["psi_reg"]
        + cfg.psi_pooled_var_weight * mscale(pooled_var_i, pooled_var_t) * gates["psi_reg"]
        + cfg.psi_pooled_cov_weight * mscale(pooled_cov_i, pooled_cov_t) * gates["psi_reg"]
        + cfg.token_rank_weight * mscale(token_rank_i, token_rank_t) * gates["psi_reg"]
        + cfg.psi_consist_weight * mscale(psi_consist_i, psi_consist_t) * gates["psi_change"]
        + cfg.psi_nontriv_weight * mscale(psi_nontriv_i, psi_nontriv_t) * gates["psi_change"]
        + cfg.psi_gen_weight * mscale(psi_gen_i, psi_gen_t) * gates["psi_change"]
        + cfg.flow_weight * mscale(flow_i, flow_t)
        + cfg.flow_cond_weight * mscale(flow_cond_i, flow_cond_t)
        + cfg.score_dsm_weight * mscale(score_dsm_i, score_dsm_t)
        + cfg.score_anchor_weight * mscale(score_anchor_i, score_anchor_t) * gates["score_anchor"]
    )
    parts = {
        "jepa": jepa_i + jepa_t, "recon_img": recon_img_self, "recon_txt": recon_txt_self,
        "cross_img": recon_img_cross, "cross_txt": recon_txt_cross,
        "align": align, "var": var_i + var_t, "cov": cov_i + cov_t, "rate": rate,
        "rate_i": rate_i, "rate_t": rate_t,
        "calib_align": calib_align, "summary_align": summary_align,
        "align_var": align_var, "align_cov": align_cov,
        "align_gauss": align_gauss, "align_ema_var": align_ema_var, "align_unif": align_unif,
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
        "token_rank": (token_rank_i + token_rank_t) * gates["psi_reg"],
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

    # —— 诊断统计（不参与反传，仅 TensorBoard 观测；验证 math.md 核心命题是否成立）——
    stats = {}
    # 1) ρ 压缩实际保留率：验证「压缩率随记忆容量自动平衡」是否发生。
    #    rate 下降但 keep_ratio 不变 ⇒ 码率正则在空转（记忆没学会吸收冗余）。
    if cfg.rho_compress:
        ik = getattr(model.image_online, "last_keep", None)
        tk = getattr(model.text_online, "last_keep", None)
        if ik is not None:
            stats["keep_ratio_img"] = ik.float().mean().detach()
        if tk is not None:
            stats["keep_ratio_txt"] = tk.float().mean().detach()
    # 2) 潜空间健康度：var loss 只惩罚 std<1，这里记录实际 std 与均值幅度，
    #    第一时间发现维度塌缩（std→0）或均值漂移（|mean| 塌到 0），不等 loss 发散。
    stats["z_std_img"] = img_tokens.detach().std(dim=(0, 1)).mean()
    stats["z_std_txt"] = txt_tokens.detach().std(dim=(0, 1)).mean()
    # §2.11 诊断：B 的滞后健康标量 s_m、C 的自适应 λ_m（TensorBoard 观测反馈环是否按预期工作）。
    if cfg.rho_health_enabled:
        stats["health_s_img"] = model.health_s_img.detach()
        stats["health_s_txt"] = model.health_s_txt.detach()
    if cfg.rho_rate_adaptive:
        stats["lambda_rate_i"] = model.lambda_rate_i.detach()
        stats["lambda_rate_t"] = model.lambda_rate_t.detach()
    stats["z_mean_img"] = img_tokens.detach().abs().mean()
    stats["z_mean_txt"] = txt_tokens.detach().abs().mean()
    # 3) 跨模态对齐强度（非 loss）：proj 空间配对余弦均值，直观判断软对齐是否收敛。
    with torch.no_grad():
        ai = model.embed(img_cls.detach())
        at = model.embed(txt_cls.detach())
        zi = F.normalize(ai, dim=-1)
        zt = F.normalize(at, dim=-1)
        stats["cross_cos_sim"] = (zi * zt).sum(-1).mean()
        # 对齐投影空间实际标准差：直接观测 CLS 投影是否塌缩（align_var≈0.98 ⟹ std≈0.02）。
        stats["align_std"] = 0.5 * (ai.std(dim=0).mean() + at.std(dim=0).mean())
        # 软对齐有效权重（warmup 后）：观测 ramp 是否按预期从 0 升到 align_weight。
        stats["align_w"] = float(align_w)
        # EMA 方差估计量均值(命题 9):观测 v_ema 是否被拉向目标 1(塌缩→0,健康→1)。
        if getattr(cfg, "align_ema_weight", 0.0) > 0 and getattr(model, "_ema_var_buf_i", None) is not None:
            stats["align_ema_v"] = 0.5 * (model._ema_var_buf_i.detach().mean()
                                          + model._ema_var_buf_t.detach().mean())
    # 4) 交叉掩码实际比例：递进调度 ρ_mask(t)，诊断 cross_pred 曲线变化时需对照。
    if cm_ratio is not None:
        stats["cross_mask_ratio"] = torch.tensor(cm_ratio, device=device)
    # 5) 文本自重建 token 准确率（排除 pad）：recon_txt 是 CE，曲线看不出实际解码正确率。
    with torch.no_grad():
        pred = txt_self.detach().argmax(-1)
        valid = txt != pad_id
        stats["txt_acc"] = ((pred == txt) & valid).sum().float() / valid.sum().clamp_min(1).float()
    # 6) 命题 D 塌缩诊断：readout 两两余弦（→1 全塌缩）、pooled std（修复 1 信号）、token IPR（修复 2 信号）
    with torch.no_grad():
        ri = img_cls.detach()  # readout 已是单位范数
        B = ri.size(0)
        if B > 1:
            cos = ri @ ri.t()
            stats["readout_cos_img"] = (cos.sum() - cos.diagonal().sum()) / float(B * (B - 1))
            # 文本 readout 塌缩诊断（与 img 对称）：此前只有 img，文本侧是盲区。
            rt = txt_cls.detach()
            if rt.size(0) > 1:
                cost = rt @ rt.t()
                stats["readout_cos_txt"] = (cost.sum() - cost.diagonal().sum()) / float(
                    B * (B - 1)
                )
        if img_pooled is not None:
            stats["pooled_std_img"] = img_pooled.detach().std(dim=0).mean()
        if txt_pooled is not None:
            stats["pooled_std_txt"] = txt_pooled.detach().std(dim=0).mean()
        # 命题 D 修正：监控的 IPR 须与损失同口径（pooled B_eff），否则 B=2 时恒为 ~1
        # （centered_two_gram_ipr_one），指标无意义。同时保留 raw per-microbatch B=2 值作对照。
        stats["token_ipr_img"] = token_rank_i.detach()
        stats["token_ipr_txt"] = token_rank_t.detach()
        stats["token_ipr_img_raw_b2"] = token_rank_loss(img_tokens.detach())
        stats["token_ipr_txt_raw_b2"] = token_rank_loss(txt_tokens.detach())

    # §2.11.3 命题 C3：自适应投影超梯度上升 λ_m ← max(0, λ_m + η_m(R_m − R*_m))。
    # 用本步的 R_m 更新，下一步生效（一步滞后对偶上升；与 B 的滞后反馈同构，稳定）。
    # 仅在 rho 激活（gates["rate"]>0）时更新：S1 休眠期 RhoCompressor 返回 b_t=0 占位
    # （encoder.py active=False 分支），并非真实码率；若据此更新会把 (0−R*)<0 的假信号
    # 灌进对偶上升，λ 每步 −η·R* 单调被夹到 0，S2 开门后 C 失效。门控后 S1 冻结 λ 于初值，
    # S2 起才对真实 R_m 做上升——使代码与命题 C3（R_m 为真实码率）的前提一致。
    if (cfg.rho_rate_adaptive and cfg.rho_compress
            and img_b is not None and txt_b is not None
            and gates["rate"] > 0.0):
        with torch.no_grad():
            eta = cfg.rho_rate_lr
            model.lambda_rate_i.add_(eta * (rate_i.detach() - cfg.rho_rate_target_i)).clamp_(min=0)
            model.lambda_rate_t.add_(eta * (rate_t.detach() - cfg.rho_rate_target_t)).clamp_(min=0)

    return total, parts, stats
