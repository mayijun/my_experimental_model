"""样本级 attention pooling（§2.2.28 / C205 §2.2.40）。

只用于样本级对比/教师蒸馏/探针的 readout，不接 decoder、reader 或生成路径。
空有效行输出零；B=1 逐样本有定义，无 batch 统计。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SampleAttentionPool(nn.Module):
    """对 token 做 masked softmax 加权和；query 为共享可训练向量。

    ``query`` 用小随机初始化而非全零：全零时 softmax 均匀，query 梯度
    ``Σ_j α_j (z_j - p)`` 在均匀权重下恰为零，会成为不会学习的驻点。
    """

    def __init__(self, dim, init_std=0.1):
        super().__init__()
        self.dim = int(dim)
        self.query = nn.Parameter(torch.empty(self.dim))
        nn.init.normal_(self.query, std=float(init_std))
        self.scale = self.dim ** -0.5

    def forward(self, tokens, valid=None, return_weights=False):
        """``return_weights=True`` 时额外返回 ``[B,N]`` attention，供只读诊断
        （熵/均匀度）使用；默认行为不变。"""
        if tokens.ndim != 3 or tokens.size(-1) != self.dim:
            raise ValueError("SampleAttentionPool 需要 [B,N,d] 且 d=dim")
        scores = torch.einsum("bnd,d->bn", tokens, self.query) * self.scale
        if valid is None:
            attn = F.softmax(scores, dim=1)
            pooled = torch.einsum("bn,bnd->bd", attn, tokens)
            return (pooled, attn) if return_weights else pooled
        valid = valid.to(device=tokens.device, dtype=torch.bool)
        has = valid.any(dim=1)
        # 全空行临时允许全部 token 以避免 softmax NaN，随后按 has 显式置零。
        safe = torch.where(has.unsqueeze(1), valid, torch.ones_like(valid))
        scores = scores.masked_fill(~safe, float("-inf"))
        attn = F.softmax(scores, dim=1)
        pooled = torch.einsum("bn,bnd->bd", attn, tokens)
        pooled = pooled * has.unsqueeze(-1).to(pooled.dtype)
        return (pooled, attn) if return_weights else pooled


class SampleCrossAttentionPool(nn.Module):
    """样本条件 latent cross-attention 读出（C205；默认样本池化类型）。

    masked mean 经低秩分支生成 query 偏置；零初始化使训练起点只保留共享
    latent query。K/V 均来自同一源序列，因此不读取目标模态，也不构成答案
    泄漏。每个 query/head 独立做 masked softmax，拼接 head 后对 query 取
    平均，输出仍是 ``[B,d]``，可直接替换原 pooled Z 消费点。

    注意：C205 的冻结 token 外部探针未显示检索收益；默认启用是用户明确
    选择的工程默认，不代表已验证的对齐/收敛改进。
    """

    def __init__(self, dim, *, num_queries=4, heads=4, cond_rank=32,
                 init_std=0.02):
        super().__init__()
        self.dim = int(dim)
        self.num_queries = int(num_queries)
        self.heads = int(heads)
        self.head_dim = self.dim // self.heads
        if self.num_queries < 1:
            raise ValueError("sample_pool_num_queries 必须 >=1")
        if self.heads < 1 or self.dim % self.heads:
            raise ValueError("sample_pool_heads 必须为正且整除 dim")
        if int(cond_rank) < 1:
            raise ValueError("sample_pool_cond_rank 必须 >=1")
        self.norm = nn.LayerNorm(self.dim)
        self.query = nn.Parameter(torch.empty(self.num_queries, self.dim))
        nn.init.normal_(self.query, std=float(init_std))
        self.q_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.k_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.v_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.q_down = nn.Linear(self.dim, int(cond_rank))
        self.q_up = nn.Linear(int(cond_rank), self.num_queries * self.dim)
        nn.init.zeros_(self.q_up.weight)
        nn.init.zeros_(self.q_up.bias)

    def forward(self, tokens, valid=None, return_weights=False):
        if tokens.ndim != 3 or tokens.size(-1) != self.dim:
            raise ValueError("SampleCrossAttentionPool 需要 [B,N,d] 且 d=dim")
        if valid is None:
            valid = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        valid = valid.to(device=tokens.device, dtype=torch.bool)
        if valid.shape != tokens.shape[:2]:
            raise ValueError("valid 形状必须与 tokens 的 [B,N] 一致")
        has = valid.any(dim=1)  # [B]；不要保留 length=1 的中间维，避免广播成 [B,B,d]
        h = self.norm(tokens.float())
        w = valid.unsqueeze(-1).to(h.dtype)
        mean = (h * w).sum(1) / w.sum(1).clamp_min(1.0)
        b, n, d = h.shape
        q0 = self.query.unsqueeze(0).expand(b, -1, -1)
        q_bias = self.q_up(F.gelu(self.q_down(mean)))
        q = self.q_proj(q0 + q_bias.view(b, self.num_queries, d))
        k = self.k_proj(h)
        v = self.v_proj(h)
        q = q.view(b, self.num_queries, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, n, self.heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(b, n, self.heads, self.head_dim).permute(0, 2, 1, 3)
        scores = torch.einsum("bhkd,bhnd->bhkn", q, k) / (self.head_dim ** 0.5)
        # 全空行先使用安全掩码避免 NaN，最终输出由 has 显式置零。
        safe = torch.where(has.unsqueeze(1), valid, torch.ones_like(valid))
        scores = scores.masked_fill(~safe[:, None, None, :], float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        context = torch.einsum("bhkn,bhnd->bhkd", attn, v)
        pooled = context.permute(0, 2, 1, 3).reshape(
            b, self.num_queries, d).mean(dim=1)
        pooled = pooled * has[:, None].to(pooled.dtype)
        if not return_weights:
            return pooled.to(tokens.dtype)
        # 探针沿用旧 SampleAttentionPool 的 [B,N] 接口：对 heads/queries 取均值。
        weights = attn.mean(dim=(1, 2))
        weights = torch.where(valid, weights, torch.zeros_like(weights))
        return pooled.to(tokens.dtype), weights


def build_sample_pool(cfg, dim):
    """唯一的样本读出工厂；mean 返回 None，attn/crossattn 返回模块。"""
    kind = str(getattr(cfg, "sample_pool_kind", "crossattn"))
    if kind == "mean":
        return None
    if kind == "attn":
        return SampleAttentionPool(dim)
    if kind == "crossattn":
        return SampleCrossAttentionPool(
            dim,
            num_queries=int(getattr(cfg, "sample_pool_num_queries", 4)),
            heads=int(getattr(cfg, "sample_pool_heads", 4)),
            cond_rank=int(getattr(cfg, "sample_pool_cond_rank", 32)))
    raise ValueError(f"未知 sample_pool_kind={kind!r}")
