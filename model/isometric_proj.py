"""冻结线性等距前端投影（math/active.md §2.2.23；默认不启用）。

把 SigLIP teacher 维度 D 映射到 hidden_dim H >= D，权重 W 满足 WᵀW=I_D。
在线性映射下保留教师内积与范数，避免随机 MLP 前端在进入共享 core 前破坏
原生跨模态 Gram。只替换 patch_embed.proj，不改塔、core 或解码路径。
"""

import torch
import torch.nn as nn


def make_isometric_linear(in_dim, out_dim, seed, dtype=torch.float32):
    """返回 `nn.Linear(in_dim, out_dim, bias=False)`，权重列正交（WᵀW=I）。

    用 CPU float64 QR 生成确定性权重，再转目标 dtype；QR 的 Q 为
    `[out_dim, in_dim]`，列正交，正好是 Linear.weight 的形状。
    """
    if int(out_dim) < int(in_dim):
        raise ValueError("等距投影要求 out_dim >= in_dim")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    q, _ = torch.linalg.qr(
        torch.randn(int(out_dim), int(in_dim), generator=gen, dtype=torch.float64))
    layer = nn.Linear(int(in_dim), int(out_dim), bias=False)
    with torch.no_grad():
        layer.weight.copy_(q.to(dtype=dtype))
    return layer
