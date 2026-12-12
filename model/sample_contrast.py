"""样本级对比头与 B=1 FIFO 队列（math/active.md §2.2.18）。

只处理每条配对样本的 masked pooled Z，不把 pooled 向量接回 decoder、reader 或
生成路径。队列表示是历史 replay 统计，不是当前编码器分布的独立同分布样本。
"""

import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


def _world_rank():
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size(), dist.get_rank()
    return 1, 0


def _all_gather_rows(x):
    """按 rank 顺序拼接 detached 行；world_size=1 时原样返回。"""
    world, _ = _world_rank()
    if world == 1:
        return x
    out = [torch.empty_like(x) for _ in range(world)]
    dist.all_gather(out, x.contiguous())
    return torch.cat(out, dim=0)


def _all_gather_flags(flags):
    world, _ = _world_rank()
    if world == 1:
        return flags
    local = flags.to(torch.uint8).contiguous()
    out = [torch.empty_like(local) for _ in range(world)]
    dist.all_gather(out, local)
    return torch.cat(out, dim=0).to(torch.bool)


class SampleProjectionHead(nn.Module):
    """小投影头；输出不做 BatchNorm，避免 B=1 的批统计依赖。

    ``kind="linear"`` 是无 bias 单线性映射（§2.2.27）：对比特征只能是 Z 的
    线性函数，不能像 2 层 MLP 那样非线性吸收配对匹配。``mlp`` 保持旧行为。
    """

    def __init__(self, dim, proj_dim, kind="mlp"):
        super().__init__()
        self.kind = str(kind)
        if self.kind == "linear":
            self.net = nn.Linear(dim, proj_dim, bias=False)
        elif self.kind == "mlp":
            self.net = nn.Sequential(
                nn.Linear(dim, proj_dim),
                nn.GELU(),
                nn.Linear(proj_dim, proj_dim),
            )
        else:
            raise ValueError("sample_contrast_head_kind 只支持 mlp|linear")

    def forward(self, z):
        return self.net(z)


class SampleContrastiveHead(nn.Module):
    """默认图像/文本各一个投影头；`shared=True` 时两模态共用同一映射。

    共享头是 P0 冻结 SigLIP 基线（共享 MLP + InfoNCE）的结构对应物：它强制
    两个模态经过同一映射，而不是各自吸收对齐。共享头仍可能吸收对齐，必须
    用不经过该头的 Z 探针判定，不能只看头空间 cosine。
    """

    def __init__(self, dim, proj_dim, shared=False, kind="mlp"):
        super().__init__()
        self.shared = bool(shared)
        self.kind = str(kind)
        if self.shared:
            self.shared_proj = SampleProjectionHead(dim, proj_dim, self.kind)
            self.image_proj = None
            self.text_proj = None
        else:
            self.image_proj = SampleProjectionHead(dim, proj_dim, self.kind)
            self.text_proj = SampleProjectionHead(dim, proj_dim, self.kind)

    def project(self, z, modality):
        if self.shared:
            return self.shared_proj(z)
        if modality == "image":
            return self.image_proj(z)
        if modality == "text":
            return self.text_proj(z)
        raise ValueError("modality 只支持 image|text")


class SampleQueue(nn.Module):
    """固定容量 FIFO 环；行是 fp32 pooled Z，随 checkpoint 保存/恢复。"""

    def __init__(self, capacity, dim):
        super().__init__()
        self.capacity = int(capacity)
        self.register_buffer("rows", torch.zeros(self.capacity, dim), persistent=True)
        self.register_buffer("ptr", torch.zeros((), dtype=torch.long), persistent=True)
        self.register_buffer("size", torch.zeros((), dtype=torch.long), persistent=True)

    @torch.no_grad()
    def reset(self):
        self.rows.zero_()
        self.ptr.zero_()
        self.size.zero_()

    @torch.no_grad()
    def enqueue(self, rows):
        rows = rows.detach().to(device=self.rows.device, dtype=self.rows.dtype)
        n = int(rows.size(0))
        if n <= 0:
            return
        if n >= self.capacity:
            self.rows.copy_(rows[-self.capacity:])
            self.size.fill_(self.capacity)
            self.ptr.zero_()
            return
        idx = (self.ptr + torch.arange(n, device=self.rows.device)) % self.capacity
        self.rows[idx] = rows
        self.ptr.copy_((self.ptr + n) % self.capacity)
        self.size.fill_(min(int(self.size.item()) + n, self.capacity))

    @torch.no_grad()
    def snapshot(self):
        n = int(self.size.item())
        if n <= 0:
            return self.rows.new_zeros((0, self.rows.size(1)))
        if n < self.capacity:
            return self.rows[:n].clone()
        p = int(self.ptr.item())
        return torch.cat([self.rows[p:], self.rows[:p]], dim=0).clone()


def infonce_loss(q, k, positive_index, scale):
    """队列 InfoNCE；每个 query 恰有一个正 key，负 key 来自当前全局 batch+队列。

    与 SigLIP 的逐对平均不同，softmax 对正 logit 的梯度量级为 O(1)，不随队列长度
    衰减；这是 B=1 + 大队列时的默认选择。
    """
    if q.ndim != 2 or k.ndim != 2:
        raise ValueError("infonce_loss 需要 [N,d]/[K,d]")
    if q.size(1) != k.size(1):
        raise ValueError("query/key 维度不一致")
    if q.size(0) != positive_index.numel():
        raise ValueError("positive_index 长度必须等于 query 行数")
    if q.size(0) == 0 or k.size(0) == 0:
        return q.sum() * 0.0, {
            "valid": False, "n_query": int(q.size(0)), "n_key": int(k.size(0)),
            "pos_logit": None, "neg_logit": None,
        }
    logits = float(scale) * (q @ k.t())
    loss = F.cross_entropy(logits, positive_index.to(q.device))
    with torch.no_grad():
        rows = torch.arange(q.size(0), device=q.device)
        pos = logits[rows, positive_index.to(q.device)]
        denom = max(logits.numel() - q.size(0), 1)
        neg_mean = (logits.sum() - pos.sum()) / denom
        info = {
            "valid": True,
            "n_query": int(q.size(0)),
            "n_key": int(k.size(0)),
            "pos_logit": pos.mean().detach(),
            "neg_logit": neg_mean.detach(),
        }
    return loss, info


def siglip_pairwise_loss(q, k, positive_index, scale, bias):
    """SigLIP pairwise sigmoid；`q` 为 local query，`k` 为 detached keys。

    正负项分别取均值再 0.5 加权（balanced），而不是把 1 个正样本与 N−1 个
    负样本一起平均：后者会把正样本梯度稀释 1/N，B=1 + 大队列时退化为常数解
    （math/active.md §2.2.36 命题 D）。`bias` 仍由调用方给出；B=1 队列建议 0，
    因为 b=−10 时初始 σ(−10)≈4.5e−5 会让正样本梯度消失。
    """
    if q.ndim != 2 or k.ndim != 2:
        raise ValueError("siglip_pairwise_loss 需要 [N,d]/[K,d]")
    if q.size(1) != k.size(1):
        raise ValueError("query/key 维度不一致")
    if q.size(0) != positive_index.numel():
        raise ValueError("positive_index 长度必须等于 query 行数")
    if q.size(0) == 0 or k.size(0) == 0:
        return q.sum() * 0.0, {
            "valid": False, "n_query": int(q.size(0)), "n_key": int(k.size(0)),
            "pos_logit": None, "neg_logit": None,
        }
    logits = float(scale) * (q @ k.t()) + float(bias)
    rows = torch.arange(q.size(0), device=q.device)
    pos_idx = positive_index.to(q.device)
    pos = logits[rows, pos_idx]
    neg_mask = torch.ones_like(logits, dtype=torch.bool)
    neg_mask[rows, pos_idx] = False
    neg = logits[neg_mask]
    pos_loss = F.softplus(-pos).mean()
    neg_loss = F.softplus(neg).mean() if neg.numel() else pos.new_zeros(())
    loss = 0.5 * (pos_loss + neg_loss)
    with torch.no_grad():
        info = {
            "valid": True,
            "n_query": int(q.size(0)),
            "n_key": int(k.size(0)),
            # 保留 device tensor，只有 full_diagnostics 写日志时才取回主机。
            "pos_logit": pos.mean().detach(),
            "neg_logit": neg.mean().detach() if neg.numel() else pos.new_zeros(()),
        }
    return loss, info


def queue_vicreg(rows, n_current, gamma, cov_weight, min_count, eps,
                 use_scale=True):
    """样本级无偏方差 hinge + 非对角协方差；`rows` 含 historical detached 行。

    ``use_scale=False`` 用于 target-key 队列反塌缩（§2.2.26）：队列行是历史
    replay、不是当前 batch，`N/n_current` 会把 stale 行的统计当作当前梯度放大，
    因此该路径不做正缩放。默认 True 保持旧窗口/在线队列行为。
    """
    n = int(rows.size(0))
    d = int(rows.size(1))
    full_rank = n >= d + 1
    zero = rows.sum() * 0.0
    info = {
        "valid": False, "n": n, "n_current": int(n_current),
        "full_rank": int(full_rank),
        "var_term": 0.0, "cov_term": 0.0, "scale": 1.0,
        "cov_weight_effective": 0.0,
    }
    if n < max(2, int(min_count)) or int(n_current) <= 0:
        return zero, info
    rows = rows.float()
    centered = rows - rows.mean(dim=0, keepdim=True)
    denom = float(n - 1)
    var = centered.square().sum(dim=0) / denom
    std = torch.sqrt(var + float(eps))
    var_term = F.relu(float(gamma) - std).square().mean()
    cov = centered.t() @ centered / denom
    # 用逐维尺度归一的相关矩阵，而不是原始协方差：队列 replay 中少数高方差/
    # 共模方向会让原始 cov 非对角平方和达到 1e1 量级，压过 var hinge。
    # corr_ij = c_ij / (std_i std_j + eps)，零集与协方差零集在正方差下等价。
    std_outer = (std.unsqueeze(1) * std.unsqueeze(0) + float(eps)).clamp_min(1e-12)
    corr = cov / std_outer
    # 理论上非对角平方和非负；fp32 在极小值处可能给出负舍入，clamp 保留零集。
    cov_term = ((corr.square().sum() - corr.diag().square().sum())
                / float(d)).clamp_min(0.0)
    # N<d+1 时协方差零集不可达，强推非对角为零可能把活跃子空间旋转/压到少数
    # 坐标；此阶段只用 variance hinge，等 N>=d+1 再启用相关项。
    cov_eff = float(cov_weight) if full_rank else 0.0
    scale = float(n) / float(n_current) if use_scale else 1.0
    loss = scale * (var_term + cov_eff * cov_term)
    info.update(
        valid=True,
        var_term=var_term.detach(),
        cov_term=cov_term.detach(),
        cov_weight_effective=cov_eff,
        cov_kind="correlation",
        scale=scale,
    )
    return loss, info


def _contrast_loss(q, k, positive_index, scale, bias, mode):
    if mode == "infonce":
        return infonce_loss(q, k, positive_index, scale)
    if mode == "siglip":
        return siglip_pairwise_loss(q, k, positive_index, scale, bias)
    raise ValueError("sample_contrast_loss 只支持 infonce|siglip")


def target_key_contrast_loss(head, query_i, query_t, key_i, key_t, paired,
                             queue_i, queue_t, *, temperature, bias=-10.0,
                             min_queue=32, loss_mode="infonce",
                             center=False, anti_weight=0.0, anti_gamma=1.0,
                             anti_cov_weight=0.0, anti_min_count=32,
                             anti_eps=1e-6):
    """EMA target-key 队列对比（math/active.md §2.2.22；默认不启用）。

    query_i/query_t: `[B,d]` online pooled Z，保留梯度。
    key_i/key_t: `[B,d]` 当前 batch 的 EMA target pooled Z，detach 后作为 key。
    queue_i/queue_t: 存放历史 **target** pooled 行的 FIFO。

    §2.2.26 可选：``center=True`` 用队列投影均值去掉共模后再归一化；
    ``anti_weight>0`` 在中心化后的未归一化投影上做 VICReg variance/covariance，
    队列行 detach、当前行带梯度，且不做 `N/n_current` 正缩放。

    返回 `(contrast, anti, info, pending_i, pending_t)`；pending 是当前 target
    行，供 optimizer step 末入队。与 `sample_level_losses` 不同，这里 key 与
    query 可来自不同编码器（online vs EMA target）。
    """
    if head is None:
        raise ValueError("target_key_contrast_loss 需要投影头")
    if query_i.ndim != 2 or query_t.ndim != 2:
        raise ValueError("target_key_contrast_loss 需要 [B,d] 的 query")
    if key_i.ndim != 2 or key_t.ndim != 2:
        raise ValueError("target_key_contrast_loss 需要 [B,d] 的 key")
    world, rank = _world_rank()
    B = int(query_i.size(0))
    if (query_t.size(0) != B or key_i.size(0) != B or key_t.size(0) != B
            or paired.numel() != B):
        raise ValueError("target_key_contrast_loss 要求同 batch 的 query/key/paired")
    zero = query_i.sum() * 0.0 + query_t.sum() * 0.0
    anti = query_i.sum() * 0.0 + query_t.sum() * 0.0
    # 当前全局 target key；detach 后只作为常数 key。
    gk_i = _all_gather_rows(key_i.detach().float())
    gk_t = _all_gather_rows(key_t.detach().float())
    gp = _all_gather_flags(paired)
    gk_i = gk_i[gp]
    gk_t = gk_t[gp]
    offset = int(gp[: rank * B].sum().item())
    local_q_i = query_i.float()[paired]
    local_q_t = query_t.float()[paired]
    n_local = int(local_q_i.size(0))
    pending_i = key_i.detach()[paired]
    pending_t = key_t.detach()[paired]
    info = {
        "valid": False, "n_query": n_local, "n_key": 0,
        "pos_logit": None, "neg_logit": None,
        "contrast_pos_logit": None, "contrast_neg_logit": None,
        "queue_image": queue_i.size, "queue_text": queue_t.size,
        "contrast_valid": False, "contrast_n_query": n_local,
        "contrast_n_key": 0, "anti_valid": False,
        "anti_image": {}, "anti_text": {},
        "n_global_pairs": int(gk_i.size(0)), "n_local_pairs": n_local,
        "center": int(bool(center)),
        "center_image_norm": 0.0, "center_text_norm": 0.0,
    }
    if n_local == 0:
        return zero, anti, info, pending_i, pending_t
    if offset + n_local > int(gk_i.size(0)):
        raise RuntimeError("target-key 队列全局偏移越界；请检查各 rank batch 是否一致")
    queue_i_rows = queue_i.snapshot().to(gk_i)
    queue_t_rows = queue_t.snapshot().to(gk_t)
    k_i_rows = torch.cat([gk_i, queue_i_rows], dim=0)
    k_t_rows = torch.cat([gk_t, queue_t_rows], dim=0)
    n_key = int(k_i_rows.size(0))
    if n_key < int(min_queue):
        return zero, anti, info, pending_i, pending_t
    # 队列投影只算一次：对比 key 的队列部分与 anti 的 replay 行共用。
    raw_q_i = head.project(local_q_i, "image")
    raw_q_t = head.project(local_q_t, "text")
    with torch.no_grad():
        raw_gk_i = head.project(gk_i, "image")
        raw_gk_t = head.project(gk_t, "text")
        raw_queue_i = head.project(queue_i_rows.float(), "image")
        raw_queue_t = head.project(queue_t_rows.float(), "text")
    k_raw_i = torch.cat([raw_gk_i, raw_queue_i], dim=0)
    k_raw_t = torch.cat([raw_gk_t, raw_queue_t], dim=0)
    if center:
        # 共模用队列均值估计（detach）；不包含当前 batch，避免 B=1 自指。
        center_i = raw_queue_i.mean(dim=0, keepdim=True)
        center_t = raw_queue_t.mean(dim=0, keepdim=True)
        # 保留 device 张量，避免每个 microbatch 为日志触发 GPU→CPU 同步。
        info["center_image_norm"] = center_i.norm().detach()
        info["center_text_norm"] = center_t.norm().detach()
    else:
        center_i = None
        center_t = None
    q_i = F.normalize(raw_q_i if center_i is None else raw_q_i - center_i, dim=-1)
    q_t = F.normalize(raw_q_t if center_t is None else raw_q_t - center_t, dim=-1)
    with torch.no_grad():
        k_i = F.normalize(k_raw_i if center_i is None else k_raw_i - center_i, dim=-1)
        k_t = F.normalize(k_raw_t if center_t is None else k_raw_t - center_t, dim=-1)
    pos = torch.arange(n_local, device=local_q_i.device) + offset
    loss_i2t, info_i2t = _contrast_loss(
        q_i, k_t, pos, 1.0 / float(temperature), bias, loss_mode)
    loss_t2i, info_t2i = _contrast_loss(
        q_t, k_i, pos, 1.0 / float(temperature), bias, loss_mode)
    loss = 0.5 * (loss_i2t + loss_t2i)
    pos_logit = 0.5 * (info_i2t["pos_logit"] + info_t2i["pos_logit"])
    neg_logit = 0.5 * (info_i2t["neg_logit"] + info_t2i["neg_logit"])
    info.update(
        valid=True, n_key=n_key, contrast_valid=True,
        contrast_n_key=n_key,
        pos_logit=pos_logit, neg_logit=neg_logit,
        contrast_pos_logit=pos_logit, contrast_neg_logit=neg_logit,
    )
    if float(anti_weight) > 0.0:
        # 方差/协方差平移不变，anti 直接用未中心化的投影行；只有当前行带梯度。
        anti_i, anti_info_i = queue_vicreg(
            torch.cat([raw_queue_i, raw_q_i], dim=0), n_local,
            anti_gamma, anti_cov_weight, anti_min_count, anti_eps,
            use_scale=False)
        anti_t, anti_info_t = queue_vicreg(
            torch.cat([raw_queue_t, raw_q_t], dim=0), n_local,
            anti_gamma, anti_cov_weight, anti_min_count, anti_eps,
            use_scale=False)
        anti = 0.5 * (anti_i + anti_t)
        info.update(
            anti_valid=bool(anti_info_i["valid"] and anti_info_t["valid"]),
            anti_image=anti_info_i, anti_text=anti_info_t,
        )
    return loss, anti, info, pending_i, pending_t


class TokenIdentityReadout(nn.Module):
    """从冻结 token 序列读出样本向量（math/active.md §2.2.39）。

    对 token ``z_j`` 与有效位 ``m_j``：
    ``s_j = <q, LN(z_j)> / sqrt(D)``、``w = masked_softmax(s)``、
    ``p = Σ_j w_j z_j``、``u = P p``。``P`` 无 bias，``q`` 是每模态独立参数。
    逐样本 softmax，不使用任何 batch 统计，``B=1`` 有定义；全空掩码行输出零。
    """

    def __init__(self, token_dim, out_dim, eps=1e-6):
        super().__init__()
        self.token_dim = int(token_dim)
        self.out_dim = int(out_dim)
        self.eps = float(eps)
        self.norm = nn.LayerNorm(self.token_dim)
        self.query = nn.Parameter(torch.zeros(self.token_dim))
        nn.init.normal_(self.query, std=0.02)
        self.proj = nn.Linear(self.token_dim, self.out_dim, bias=False)

    def forward(self, tokens, valid, return_weights=False):
        if tokens.ndim != 3 or valid.ndim != 2:
            raise ValueError("TokenIdentityReadout 需要 tokens [B,L,D] 与 valid [B,L]")
        if tokens.size(0) != valid.size(0) or tokens.size(1) != valid.size(1):
            raise ValueError("tokens/valid 的 B,L 必须一致")
        if tokens.size(2) != self.token_dim:
            raise ValueError("token 维度与 TokenIdentityReadout 不一致")
        valid = valid.to(torch.bool)
        has = valid.any(dim=1, keepdim=True)
        z = self.norm(tokens.float())
        scores = (z * self.query.float()).sum(dim=-1) / (self.token_dim ** 0.5)
        scores = scores.masked_fill(~valid, float("-inf"))
        scores = torch.where(has.expand_as(scores), scores, torch.zeros_like(scores))
        w = torch.softmax(scores, dim=-1)
        w = torch.where(valid, w, torch.zeros_like(w))
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(self.eps)
        pooled = (w.unsqueeze(-1) * tokens.float()).sum(dim=1)
        pooled = torch.where(has, pooled, torch.zeros_like(pooled))
        out = self.proj(pooled)
        if return_weights:
            return out, w, pooled
        return out


def teacher_key_contrast_loss(head, query_i, query_t, key_i, key_t, paired,
                              key_queue_i, key_queue_t, q_queue_i, q_queue_t, *,
                              temperature, bias=-10.0, min_queue=32,
                              loss_mode="infonce", center=True,
                              energy_weight=0.0, energy_gamma=0.2, eps=1e-6):
    """§2.2.36 教师键控样本级对比：学生内容 query 检索冻结教师 g key。

    ``query_i/query_t`` 是内容池化 ``[B,d]``（带梯度，默认干净输入；掩码上下文
    池化在 §2.2.32 已证信息不足）；``key_i/key_t`` 是
    冻结教师全局 token ``[B,d]``（detach）。key 队列保存历史教师 g，query 队列
    只保存投影后的历史 query 行用于 B=1 中心化均值。返回
    ``(contrast, energy, info, pending_g_i, pending_g_t, pending_q_i, pending_q_t)``。

    边界：队列是教师分布的有限 replay，不是当前 batch 的无偏样本；query 队列
    跨 step 共享同一投影头，头漂移会让均值估计过期。该损失不保证内容 Z 学到
    身份，也不保证不损伤 JEPA/重建。
    """
    if query_i.ndim != 2 or query_t.ndim != 2 or key_i.ndim != 2 or key_t.ndim != 2:
        raise ValueError("teacher_key_contrast_loss 需要 [B,d] 的 query/key")
    if head is None and query_i.size(1) != key_i.size(1):
        raise ValueError("head=None 时 query/key 维度必须一致")
    world, rank = _world_rank()
    B = int(query_i.size(0))
    if (query_t.size(0) != B or key_i.size(0) != B or key_t.size(0) != B
            or paired.numel() != B):
        raise ValueError("teacher_key_contrast_loss 要求同 batch 的 query/key/paired")
    zero = query_i.sum() * 0.0 + query_t.sum() * 0.0
    energy = zero
    gq_i = _all_gather_rows(query_i.float())
    gq_t = _all_gather_rows(query_t.float())
    gk_i = _all_gather_rows(key_i.detach().float())
    gk_t = _all_gather_rows(key_t.detach().float())
    gp = _all_gather_flags(paired)
    gq_i, gq_t, gk_i, gk_t = gq_i[gp], gq_t[gp], gk_i[gp], gk_t[gp]
    offset = int(gp[: rank * B].sum().item())
    n_local = int(gp[rank * B:(rank + 1) * B].sum())
    local_q_i = gq_i[offset:offset + n_local]
    local_q_t = gq_t[offset:offset + n_local]
    pending_g_i = key_i.detach()[paired]
    pending_g_t = key_t.detach()[paired]
    info = {
        "valid": False, "n_query": n_local, "n_key": 0,
        "pos_logit": None, "neg_logit": None,
        "q_energy_image": None, "q_energy_text": None,
        "center_image_norm": None, "center_text_norm": None,
        "queue_image": key_queue_i.size, "queue_text": key_queue_t.size,
        "loss_mode": str(loss_mode),
    }
    if n_local == 0:
        empty = local_q_i.new_zeros((0, local_q_i.size(1)))
        return zero, energy, info, pending_g_i, pending_g_t, empty, empty
    if head is None:
        q_rows_i = local_q_i.float()
        q_rows_t = local_q_t.float()
    else:
        q_rows_i = head.project(local_q_i, "image")
        q_rows_t = head.project(local_q_t, "text")
    trace_i = q_queue_i.snapshot().to(q_rows_i)
    trace_t = q_queue_t.snapshot().to(q_rows_t)
    key_rows_i = torch.cat([gk_i, key_queue_i.snapshot().to(gk_i)], dim=0)
    key_rows_t = torch.cat([gk_t, key_queue_t.snapshot().to(gk_t)], dim=0)
    n_key = int(key_rows_i.size(0))
    info["n_key"] = n_key
    if n_key < int(min_queue):
        return zero, energy, info, pending_g_i, pending_g_t, q_rows_i.detach(), q_rows_t.detach()
    if center:
        mu_q_i = trace_i.mean(dim=0, keepdim=True) if trace_i.numel() else q_rows_i.new_zeros((1, q_rows_i.size(1)))
        mu_q_t = trace_t.mean(dim=0, keepdim=True) if trace_t.numel() else q_rows_t.new_zeros((1, q_rows_t.size(1)))
        mu_k_i = key_queue_i.snapshot().mean(dim=0, keepdim=True) if key_queue_i.size > 0 else gk_i.new_zeros((1, gk_i.size(1)))
        mu_k_t = key_queue_t.snapshot().mean(dim=0, keepdim=True) if key_queue_t.size > 0 else gk_t.new_zeros((1, gk_t.size(1)))
        info["center_image_norm"] = mu_q_i.norm().detach()
        info["center_text_norm"] = mu_q_t.norm().detach()
    else:
        mu_q_i = q_rows_i.new_zeros((1, q_rows_i.size(1)))
        mu_q_t = q_rows_t.new_zeros((1, q_rows_t.size(1)))
        mu_k_i = gk_i.new_zeros((1, gk_i.size(1)))
        mu_k_t = gk_t.new_zeros((1, gk_t.size(1)))
    resid_i = q_rows_i - mu_q_i
    resid_t = q_rows_t - mu_q_t
    energy_i = resid_i.square().mean(dim=1)
    energy_t = resid_t.square().mean(dim=1)
    info["q_energy_image"] = energy_i.mean().detach()
    info["q_energy_text"] = energy_t.mean().detach()
    if float(energy_weight) > 0.0:
        floor_i = F.relu(float(energy_gamma) - torch.sqrt(energy_i + float(eps)))
        floor_t = F.relu(float(energy_gamma) - torch.sqrt(energy_t + float(eps)))
        energy = 0.5 * (floor_i.mean() + floor_t.mean())
    q_i = F.normalize(resid_i, dim=-1, eps=float(eps))
    q_t = F.normalize(resid_t, dim=-1, eps=float(eps))
    k_i = F.normalize(key_rows_i - mu_k_i, dim=-1, eps=float(eps))
    k_t = F.normalize(key_rows_t - mu_k_t, dim=-1, eps=float(eps))
    pos = torch.arange(n_local, device=local_q_i.device) + offset
    loss_i2t, info_i2t = _contrast_loss(
        q_i, k_t, pos, 1.0 / float(temperature), bias, loss_mode)
    loss_t2i, info_t2i = _contrast_loss(
        q_t, k_i, pos, 1.0 / float(temperature), bias, loss_mode)
    loss = 0.5 * (loss_i2t + loss_t2i)
    info.update(
        valid=True,
        pos_logit=0.5 * (info_i2t["pos_logit"] + info_t2i["pos_logit"]),
        neg_logit=0.5 * (info_i2t["neg_logit"] + info_t2i["neg_logit"]),
    )
    if os.environ.get("TK_DEBUG"):
        _p = next(head.parameters())
        _g = _p.grad
        _gn = "None" if _g is None else f"{float(_g.norm()):.3e}"
        print(f"[tkdebug] n={n_local} K={n_key} "
              f"qE={float(energy_i.mean()):.4f}/{float(energy_t.mean()):.4f} "
              f"i2t pos={float(info_i2t['pos_logit']):.3f} neg={float(info_i2t['neg_logit']):.3f} "
              f"t2i pos={float(info_t2i['pos_logit']):.3f} neg={float(info_t2i['neg_logit']):.3f} "
              f"qreq={bool(q_rows_i.requires_grad)} wgrad={_gn}",
              flush=True)
    return loss, energy, info, pending_g_i, pending_g_t, q_rows_i.detach(), q_rows_t.detach()


def source_margin_loss(head, pool_i, pool_t, paired, neg_i_rows, neg_t_rows, *,
                       margin=0.1, mode="both", eps=1e-8,
                       query_teacher_i=None, query_teacher_t=None,
                       neg_i_teacher=None, neg_t_teacher=None,
                       teacher_fn_tau=0.9, teacher_gate=True):
    """反事实 source margin：正确源应比错误源高 ``margin``。

    ``pool_i/pool_t`` 是当前 batch 的 masked pooled Z（保留梯度）；``neg_i_rows``
    是历史图像源 bank，``neg_t_rows`` 是历史文本源 bank（均 detach）。对每个
    query 选 bank 中最相似（最难）的错误源，计算
    ``softplus(margin + s_neg - s_pos)``。只训练 query/positive 侧与投影头；
    错误源不接收梯度。

    若提供 ``query_teacher_*/neg_*_teacher`` 且 ``teacher_gate=True``，教师相似度
    大于等于 ``teacher_fn_tau`` 的负源视为疑似同语义并屏蔽；若某方向所有负源都
    被屏蔽，该方向精确旁路。

    边界：bank 行没有与当前 query 做 image/caption ID 对齐，若同一配对样本在
    窗口内重复出现，可能被误当错误源；教师 gate 只降低假负例风险，不证明剩余
    负例都是语义负例。
    """
    if head is None:
        raise ValueError("source_margin_loss 需要 sample_contrast 头")
    if mode not in ("txt_from_img", "img_from_txt", "both"):
        raise ValueError("source_margin_mode 只支持 txt_from_img|img_from_txt|both")
    if pool_i.ndim != 2 or pool_t.ndim != 2 or pool_i.size(0) != pool_t.size(0):
        raise ValueError("source_margin_loss 需要同 batch 的 [B,d] pool_i/pool_t")
    paired = paired.to(torch.bool)
    if paired.numel() != pool_i.size(0):
        raise ValueError("paired 长度必须等于 pool 行数")
    n_local = int(paired.sum().item())
    zero = pool_i.sum() * 0.0
    info = {
        "valid": False, "n_query": n_local,
        "n_neg_image": int(neg_i_rows.size(0)) if neg_i_rows is not None else 0,
        "n_neg_text": int(neg_t_rows.size(0)) if neg_t_rows is not None else 0,
        "txt_from_img": None, "img_from_txt": None,
        "pos_sim_t2i": None, "neg_sim_t2i": None,
        "pos_sim_i2t": None, "neg_sim_i2t": None,
        "teacher_gate": int(bool(teacher_gate)),
        "teacher_blocked_t2i": 0, "teacher_blocked_i2t": 0,
        "teacher_available_t2i": int(
            query_teacher_t is not None and neg_i_teacher is not None),
        "teacher_available_i2t": int(
            query_teacher_i is not None and neg_t_teacher is not None),
    }
    if n_local <= 0:
        return zero, info

    img = pool_i.float()[paired]
    txt = pool_t.float()[paired]
    losses = []

    def _hardest(sim_neg, allowed):
        if allowed is None:
            idx = sim_neg.argmax(dim=1)
            s = sim_neg.gather(1, idx[:, None]).squeeze(1)
            return s, torch.ones_like(s, dtype=torch.bool)
        masked = sim_neg.masked_fill(~allowed, float("-inf"))
        has = allowed.any(dim=1)
        idx = masked.argmax(dim=1)
        s = masked.gather(1, idx[:, None]).squeeze(1)
        return s, has

    if mode in ("txt_from_img", "both") and neg_i_rows is not None \
            and int(neg_i_rows.size(0)) > 0:
        q_t = F.normalize(head.project(txt, "text"), dim=-1, eps=float(eps))
        k_pos = F.normalize(head.project(img, "image"), dim=-1, eps=float(eps))
        with torch.no_grad():
            k_neg = F.normalize(
                head.project(neg_i_rows.float().to(q_t), "image"),
                dim=-1, eps=float(eps))
        sim_neg = q_t @ k_neg.t()
        allowed = None
        if (teacher_gate and query_teacher_t is not None
                and neg_i_teacher is not None
                and int(neg_i_teacher.size(0)) == int(k_neg.size(0))):
            with torch.no_grad():
                qt = F.normalize(
                    query_teacher_t.float()[paired].to(q_t), dim=-1, eps=float(eps))
                nt = F.normalize(
                    neg_i_teacher.float().to(q_t), dim=-1, eps=float(eps))
                allowed = (qt @ nt.t()) < float(teacher_fn_tau)
                info["teacher_blocked_t2i"] = int((~allowed).sum().item())
        s_neg, has = _hardest(sim_neg, allowed)
        s_pos = (q_t * k_pos).sum(dim=-1)
        if bool(has.any()):
            loss_t2i = F.softplus(float(margin) + s_neg - s_pos)[has].mean()
            losses.append(loss_t2i)
            info["txt_from_img"] = loss_t2i.detach()
            info["pos_sim_t2i"] = s_pos[has].mean().detach()
            info["neg_sim_t2i"] = s_neg[has].mean().detach()

    if mode in ("img_from_txt", "both") and neg_t_rows is not None \
            and int(neg_t_rows.size(0)) > 0:
        q_i = F.normalize(head.project(img, "image"), dim=-1, eps=float(eps))
        k_pos = F.normalize(head.project(txt, "text"), dim=-1, eps=float(eps))
        with torch.no_grad():
            k_neg = F.normalize(
                head.project(neg_t_rows.float().to(q_i), "text"),
                dim=-1, eps=float(eps))
        sim_neg = q_i @ k_neg.t()
        allowed = None
        if (teacher_gate and query_teacher_i is not None
                and neg_t_teacher is not None
                and int(neg_t_teacher.size(0)) == int(k_neg.size(0))):
            with torch.no_grad():
                qi = F.normalize(
                    query_teacher_i.float()[paired].to(q_i), dim=-1, eps=float(eps))
                nt = F.normalize(
                    neg_t_teacher.float().to(q_i), dim=-1, eps=float(eps))
                allowed = (qi @ nt.t()) < float(teacher_fn_tau)
                info["teacher_blocked_i2t"] = int((~allowed).sum().item())
        s_neg, has = _hardest(sim_neg, allowed)
        s_pos = (q_i * k_pos).sum(dim=-1)
        if bool(has.any()):
            loss_i2t = F.softplus(float(margin) + s_neg - s_pos)[has].mean()
            losses.append(loss_i2t)
            info["img_from_txt"] = loss_i2t.detach()
            info["pos_sim_i2t"] = s_pos[has].mean().detach()
            info["neg_sim_i2t"] = s_neg[has].mean().detach()

    if not losses:
        return zero, info
    info["valid"] = True
    return sum(losses) / float(len(losses)), info


def extract_linear_proj_weight(state_dict, *, shared=True, prefix="frozen_bank_head"):
    """从 checkpoint state_dict 取出已训练的线性投影权重（只读工具）。

    只支持 ``SampleProjectionHead(kind="linear")``（无 bias 单线性）。共享头取
    ``<prefix>.shared_proj.net.weight``；非共享头要求 image/text 两个权重逐位相等，
    避免把两个不同映射静默合并。返回值是 fp32 CPU 张量，形状 ``[out,in]``。
    """
    if not isinstance(state_dict, dict):
        raise TypeError("state_dict 必须是 dict")
    if shared:
        key = f"{prefix}.shared_proj.net.weight"
        if key not in state_dict:
            raise KeyError(f"state_dict 缺少共享线性头 {key}")
        w = state_dict[key]
        if w.ndim != 2:
            raise ValueError(f"{key} 必须是二维线性权重")
        return w.detach().float().cpu()
    keys = [f"{prefix}.image_proj.net.weight", f"{prefix}.text_proj.net.weight"]
    missing = [k for k in keys if k not in state_dict]
    if missing:
        raise KeyError("state_dict 缺少非共享线性头 " + ", ".join(missing))
    wi = state_dict[keys[0]].detach().float().cpu()
    wt = state_dict[keys[1]].detach().float().cpu()
    if wi.ndim != 2 or wt.ndim != 2:
        raise ValueError("非共享线性头权重必须是二维")
    if wi.shape != wt.shape:
        raise ValueError(f"image/text 线性头形状不一致: {tuple(wi.shape)} vs {tuple(wt.shape)}")
    if not torch.allclose(wi, wt, rtol=0.0, atol=1e-6):
        raise ValueError("image/text 线性头权重不相等，不能合并为共享 key 映射")
    return wi


def frozen_bank_contrast_loss(head, feat_i, feat_t, paired, queue_i, queue_t, *,
                              temperature, bias=0.0, min_queue=32,
                              loss_mode="siglip", center=True, eps=1e-6):
    """§2.2.36 4f / §2.2.38 P0 冻结教师 pooled 特征 + 可学习 projection + B=1 memory bank。

    ``feat_i/feat_t`` 是冻结 SigLIP pooler 的 ``[B,H]`` 输出（detach），只有
    projection 头 ``head`` 训练；encoder 不回传。key 队列保存历史**原始** H 维
    特征，每步用当前头重新投影（no_grad），避免头漂移让队列过期。返回
    ``(loss, info, pending_i, pending_t)``；pending 为当前配对原始特征。

    这是 P0 冻结基线在模型内的对照：若强特征 + B=1 队列仍学不到检索，说明
    问题在队列/目标，而不是 JEPA 内容表示。
    """
    if head is None:
        raise ValueError("frozen_bank_contrast_loss 需要投影头")
    if feat_i.ndim != 2 or feat_t.ndim != 2:
        raise ValueError("frozen_bank_contrast_loss 需要 [B,H] 的冻结特征")
    world, rank = _world_rank()
    B = int(feat_i.size(0))
    if feat_t.size(0) != B or paired.numel() != B:
        raise ValueError("frozen_bank_contrast_loss 要求同 batch 的 feat/paired")
    zero = feat_i.sum() * 0.0 + feat_t.sum() * 0.0
    gf_i = _all_gather_rows(feat_i.detach().float())
    gf_t = _all_gather_rows(feat_t.detach().float())
    gp = _all_gather_flags(paired)
    gf_i, gf_t = gf_i[gp], gf_t[gp]
    offset = int(gp[: rank * B].sum().item())
    n_local = int(gp[rank * B:(rank + 1) * B].sum())
    local_i = gf_i[offset:offset + n_local]
    local_t = gf_t[offset:offset + n_local]
    pending_i = feat_i.detach()[paired]
    pending_t = feat_t.detach()[paired]
    info = {
        "valid": False, "n_query": n_local, "n_key": 0,
        "pos_logit": None, "neg_logit": None,
        "queue_image": queue_i.size, "queue_text": queue_t.size,
        "loss_mode": str(loss_mode),
    }
    if n_local == 0:
        return zero, info, pending_i, pending_t
    q_i = head.project(local_i, "image")
    q_t = head.project(local_t, "text")
    qi_rows = queue_i.snapshot().to(q_i)
    qt_rows = queue_t.snapshot().to(q_t)
    with torch.no_grad():
        kq_i = head.project(torch.cat([gf_i, qi_rows], dim=0), "image")
        kq_t = head.project(torch.cat([gf_t, qt_rows], dim=0), "text")
    n_key = int(kq_i.size(0))
    if n_key < int(min_queue):
        return zero, info, pending_i, pending_t
    if center:
        n_cur = int(gf_i.size(0))
        hist_q_i, hist_q_t = kq_i[n_cur:], kq_t[n_cur:]
        mu_i = hist_q_i.mean(dim=0, keepdim=True) if hist_q_i.numel() else kq_i.new_zeros((1, kq_i.size(1)))
        mu_t = hist_q_t.mean(dim=0, keepdim=True) if hist_q_t.numel() else kq_t.new_zeros((1, kq_t.size(1)))
    else:
        mu_i = kq_i.new_zeros((1, kq_i.size(1)))
        mu_t = kq_t.new_zeros((1, kq_t.size(1)))
    q_i = F.normalize(q_i - mu_i, dim=-1, eps=eps)
    q_t = F.normalize(q_t - mu_t, dim=-1, eps=eps)
    with torch.no_grad():
        k_i = F.normalize(kq_i - mu_i, dim=-1, eps=eps)
        k_t = F.normalize(kq_t - mu_t, dim=-1, eps=eps)
    pos = torch.arange(n_local, device=local_i.device) + offset
    loss_i2t, info_i2t = _contrast_loss(
        q_i, k_t, pos, 1.0 / float(temperature), bias, loss_mode)
    loss_t2i, info_t2i = _contrast_loss(
        q_t, k_i, pos, 1.0 / float(temperature), bias, loss_mode)
    loss = 0.5 * (loss_i2t + loss_t2i)
    info.update(
        valid=True, n_key=n_key,
        pos_logit=0.5 * (info_i2t["pos_logit"] + info_t2i["pos_logit"]),
        neg_logit=0.5 * (info_i2t["neg_logit"] + info_t2i["neg_logit"]),
    )
    return loss, info, pending_i, pending_t


def sample_level_losses(head, pool_i, pool_t, paired, queue_i, queue_t, *,
                        contrast_weight, anti_weight, temperature, bias,
                        min_queue, var_gamma, cov_weight, min_count, eps,
                        loss_mode="infonce", anti_queue_i=None, anti_queue_t=None,
                        center=False):
    """返回 (contrast, anti, info, pending_i, pending_t)。

    pool_i/pool_t 为 [B,d] 且保留梯度；paired 为同 batch 的配对有效位。pending
    是当前全局 batch 的 detached pooled Z，由调用方在 optimizer step 末入队。
    DDP 下要求各 rank 的 B 相同（当前训练循环的固定 microbatch 假设）。

    ``anti_queue_i/anti_queue_t`` 可选：反塌缩统计使用独立队列（例如条件记忆的
    uniform stats ring），避免 hard-negative 选择偏差污染方差/协方差。缺省时沿用
    ``queue_i/queue_t``，保持旧行为。
    """
    world, rank = _world_rank()
    B = int(pool_i.size(0))
    if pool_t.size(0) != B or paired.numel() != B:
        raise ValueError("sample_level_losses 要求同 batch 的 pool_i/pool_t/paired")
    # 当前全局 batch：key 全部 detach；local query 保留梯度。
    gi = _all_gather_rows(pool_i.detach().float())
    gt = _all_gather_rows(pool_t.detach().float())
    gp = _all_gather_flags(paired)
    gi = gi[gp]
    gt = gt[gp]
    offset = int(gp[: rank * B].sum().item())
    local_i = pool_i.float()[paired]
    local_t = pool_t.float()[paired]
    n_local = int(local_i.size(0))
    if offset + n_local > int(gi.size(0)):
        raise RuntimeError("sample queue 全局偏移越界；请检查各 rank batch 是否一致")

    contrast = pool_i.sum() * 0.0
    anti = pool_i.sum() * 0.0
    info = {
        "contrast_valid": False, "contrast_n_query": 0, "contrast_n_key": 0,
        "contrast_pos_logit": None, "contrast_neg_logit": None,
        "anti_valid": False, "anti_image": {}, "anti_text": {},
        # 队列长度保留为 device tensor，避免每个 microbatch 都触发 GPU→CPU 同步；
        # 只在 full_diagnostics 写日志时取回。
        "queue_image": queue_i.size, "queue_text": queue_t.size,
        "n_global_pairs": int(gi.size(0)), "n_local_pairs": n_local,
    }

    if contrast_weight > 0.0 and head is not None and n_local > 0:
        k_i_rows = torch.cat([gi, queue_i.snapshot().to(gi)], dim=0)
        k_t_rows = torch.cat([gt, queue_t.snapshot().to(gt)], dim=0)
        n_key = int(k_i_rows.size(0))
    else:
        k_i_rows = k_t_rows = None
        n_key = 0
    if contrast_weight > 0.0 and head is not None and n_local > 0 and n_key >= int(min_queue):
        with torch.no_grad():
            kq_i = head.project(k_i_rows, "image")
            kq_t = head.project(k_t_rows, "text")
        if center:
            # 只用历史队列行估计中心，避免 B=1 当前样本自指（§2.2.36 命题 A）。
            n_cur = int(gi.size(0))
            qk_i, qk_t = kq_i[n_cur:], kq_t[n_cur:]
            mu_i = qk_i.mean(dim=0, keepdim=True) if qk_i.numel() else qk_i.new_zeros((1, kq_i.size(1)))
            mu_t = qk_t.mean(dim=0, keepdim=True) if qk_t.numel() else qk_t.new_zeros((1, kq_t.size(1)))
        else:
            mu_i = kq_i.new_zeros((1, kq_i.size(1)))
            mu_t = kq_t.new_zeros((1, kq_t.size(1)))
        q_i = F.normalize(head.project(local_i, "image") - mu_i, dim=-1)
        q_t = F.normalize(head.project(local_t, "text") - mu_t, dim=-1)
        with torch.no_grad():
            k_i = F.normalize(kq_i - mu_i, dim=-1)
            k_t = F.normalize(kq_t - mu_t, dim=-1)
        pos = torch.arange(n_local, device=local_i.device) + offset
        loss_i2t, info_i2t = _contrast_loss(
            q_i, k_t, pos, 1.0 / float(temperature), bias, loss_mode)
        loss_t2i, info_t2i = _contrast_loss(
            q_t, k_i, pos, 1.0 / float(temperature), bias, loss_mode)
        contrast = 0.5 * (loss_i2t + loss_t2i)
        info.update(
            contrast_valid=True,
            contrast_n_query=n_local,
            contrast_n_key=n_key,
            contrast_pos_logit=0.5 * (info_i2t["pos_logit"] + info_t2i["pos_logit"]),
            contrast_neg_logit=0.5 * (info_i2t["neg_logit"] + info_t2i["neg_logit"]),
        )

    if anti_weight > 0.0 and n_local > 0:
        # 当前全局行中只把 local block 换成带梯度版本；其他 rank 的行保持 detach。
        cur_i = torch.cat([gi[:offset], local_i, gi[offset + n_local:]], dim=0)
        cur_t = torch.cat([gt[:offset], local_t, gt[offset + n_local:]], dim=0)
        aq_i = queue_i if anti_queue_i is None else anti_queue_i
        aq_t = queue_t if anti_queue_t is None else anti_queue_t
        rows_i = torch.cat([aq_i.snapshot().to(cur_i), cur_i], dim=0)
        rows_t = torch.cat([aq_t.snapshot().to(cur_t), cur_t], dim=0)
        anti_i, info_i = queue_vicreg(
            rows_i, n_local, var_gamma, cov_weight, min_count, eps)
        anti_t, info_t = queue_vicreg(
            rows_t, n_local, var_gamma, cov_weight, min_count, eps)
        anti = 0.5 * (anti_i + anti_t)
        info.update(anti_valid=bool(info_i["valid"] and info_t["valid"]),
                    anti_image=info_i, anti_text=info_t)

    return contrast, anti, info, gi, gt
