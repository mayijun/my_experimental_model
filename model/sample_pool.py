"""样本级 attention pooling（math/active.md §2.2.28；默认不启用）。

只用于样本级对比/探针的 readout，不接 decoder、reader 或生成路径。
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
