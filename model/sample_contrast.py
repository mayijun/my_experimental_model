"""样本级对比头与 B=1 FIFO 队列（math/active.md §2.2.18）。

只处理每条配对样本的 masked pooled Z，不把 pooled 向量接回 decoder、reader 或
生成路径。队列表示是历史 replay 统计，不是当前编码器分布的独立同分布样本。
"""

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
    """SigLIP pairwise sigmoid；`q` 为 local query，`k` 为 detached keys。"""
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
    labels = -torch.ones_like(logits)
    rows = torch.arange(q.size(0), device=q.device)
    labels[rows, positive_index.to(q.device)] = 1.0
    loss = F.softplus(-labels * logits).mean()
    with torch.no_grad():
        pos = logits[rows, positive_index.to(q.device)]
        total = logits.sum()
        pos_sum = pos.sum()
        denom = max(logits.numel() - q.size(0), 1)
        neg_mean = (total - pos_sum) / denom
        info = {
            "valid": True,
            "n_query": int(q.size(0)),
            "n_key": int(k.size(0)),
            # 保留 device tensor，只有 full_diagnostics 写日志时才取回主机。
            "pos_logit": pos.mean().detach(),
            "neg_logit": neg_mean.detach(),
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


def sample_level_losses(head, pool_i, pool_t, paired, queue_i, queue_t, *,
                        contrast_weight, anti_weight, temperature, bias,
                        min_queue, var_gamma, cov_weight, min_count, eps,
                        loss_mode="infonce"):
    """返回 (contrast, anti, info, pending_i, pending_t)。

    pool_i/pool_t 为 [B,d] 且保留梯度；paired 为同 batch 的配对有效位。pending
    是当前全局 batch 的 detached pooled Z，由调用方在 optimizer step 末入队。
    DDP 下要求各 rank 的 B 相同（当前训练循环的固定 microbatch 假设）。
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
        q_i = F.normalize(head.project(local_i, "image"), dim=-1)
        q_t = F.normalize(head.project(local_t, "text"), dim=-1)
        with torch.no_grad():
            k_i = F.normalize(head.project(k_i_rows, "image"), dim=-1)
            k_t = F.normalize(head.project(k_t_rows, "text"), dim=-1)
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
        rows_i = torch.cat([queue_i.snapshot().to(cur_i), cur_i], dim=0)
        rows_t = torch.cat([queue_t.snapshot().to(cur_t), cur_t], dim=0)
        anti_i, info_i = queue_vicreg(
            rows_i, n_local, var_gamma, cov_weight, min_count, eps)
        anti_t, info_t = queue_vicreg(
            rows_t, n_local, var_gamma, cov_weight, min_count, eps)
        anti = 0.5 * (anti_i + anti_t)
        info.update(anti_valid=bool(info_i["valid"] and info_t["valid"]),
                    anti_image=info_i, anti_text=info_t)

    return contrast, anti, info, gi, gt
