"""表征层 Z：JEPA 潜预测器与目标编码器 EMA 更新（math.md §2.2、§3.5）。

- LatentPredictor（P_φ）：在 Z 内把掩码上下文的潜变量预测成干净目标潜变量；
- update_target：目标编码器 EMA 跟踪在线编码器，提供 stop-gradient 目标。

PSCO（§3.7.3）的算子迭代层也挂在表征层，见 model/psco.py。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import TransformerBlock, _ckpt


class LatentPredictor(nn.Module):
    """P_φ：在 Z 内把掩码上下文的潜变量预测成干净目标潜变量（逐位置共享 MLP）。"""

    def __init__(self, dim, mlp_ratio=4.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, context):
        return self.net(context)  # [B,L,d] -> [B,L,d]


class CrossModalReader(nn.Module):
    """共同 Z 内的 target-query → source-token cross-attention。

    Q 与 K/V 都必须是 d 维 Z 状态；不接受前端 hidden 或编码器 K/V cache。
    source_valid=False 的位置不参与 softmax；整行无有效 source 时输出零。
    """

    def __init__(self, dim, heads, mlp_ratio=4.0, grad_checkpoint=False, depth=1):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        if self.head_dim * heads != dim:
            raise ValueError(f"dim({dim}) 必须能被 heads({heads}) 整除")
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.grad_checkpoint = grad_checkpoint

    def _attend(self, q, source, source_valid):
        B, Lq, d = q.shape
        Ls = source.size(1)
        # Q 来自目标 query，K/V 来自源共同 Z；三者宽度均为 d。
        q_proj = nn.functional.linear(q, self.qkv.weight[:self.dim], self.qkv.bias[:self.dim])
        k_proj = nn.functional.linear(source, self.qkv.weight[self.dim:2*self.dim],
                                      self.qkv.bias[self.dim:2*self.dim])
        v_proj = nn.functional.linear(source, self.qkv.weight[2*self.dim:],
                                      self.qkv.bias[2*self.dim:])
        qv = q_proj.view(B, Lq, self.heads, self.head_dim).transpose(1, 2)
        kv = k_proj.view(B, Ls, self.heads, self.head_dim).transpose(1, 2)
        vv = v_proj.view(B, Ls, self.heads, self.head_dim).transpose(1, 2)
        if source_valid is None:
            key_mask = None
            has_source = torch.ones(B, dtype=torch.bool, device=q.device)
        else:
            source_valid = source_valid.to(device=q.device, dtype=torch.bool)
            has_source = source_valid.any(dim=1)
            # 全空行临时允许全部 key 以避免 NaN；随后用 has_source 将输出显式置零。
            safe = torch.where(has_source.unsqueeze(1), source_valid,
                               torch.ones_like(source_valid))
            key_mask = safe.unsqueeze(1).unsqueeze(1)
        h = F.scaled_dot_product_attention(qv, kv, vv, attn_mask=key_mask)
        h = h.transpose(1, 2).contiguous().view(B, Lq, d)
        h = self.out(h)
        if source_valid is not None:
            h = h * has_source.view(B, 1, 1).to(h.dtype)
        return h

    def forward(self, q, source, q_valid=None, source_valid=None):
        h = _ckpt(self._attend, q, source, source_valid,
                  enabled=self.grad_checkpoint, training=self.training)
        x = q + self.norm1(h)
        x = x + self.mlp(self.norm2(x))
        if source_valid is not None:
            has_source = source_valid.to(device=q.device, dtype=torch.bool).any(dim=1)
            x = x * has_source.view(-1, 1, 1).to(x.dtype)
        if q_valid is not None:
            x = x * q_valid.to(device=q.device, dtype=x.dtype).unsqueeze(-1)
        return x


class CrossMaskPredictor(nn.Module):
    """跨模态掩码预测器（§3.2 式 18）：对 [img_ctx; txt_ctx] 做共享自注意力，
    使图像 token 能补文本被掩缺失、反之亦然，从而防「单模态坍缩」（命题 6）。"""

    def __init__(self, dim, heads, depth=1, mlp_ratio=4.0):
        super().__init__()
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, heads, mlp_ratio) for _ in range(depth)]
        )

    def forward(self, img_ctx, txt_ctx):
        L = img_ctx.size(1)
        x = torch.cat([img_ctx, txt_ctx], dim=1)  # [B, 2L, d]
        for block in self.blocks:
            x = block(x)
        return x[:, :L], x[:, L:]


def _ema_params(online, target, decay):
    """对两个同构模块逐参数 EMA：target ← μ·target + (1−μ)·online。

    在线冻结参数（如共享的 SigLIP 视觉塔）不是学生，不参与 EMA；其 target 可能
    与 online 是同一对象，若不跳过会每步被 μ 缩小。可训练投影层不在此列。
    """
    for o, t in zip(online.parameters(), target.parameters()):
        if not o.requires_grad:
            continue
        t.mul_(decay).add_(o, alpha=1.0 - decay)


def _clean_param_name(name):
    """去掉 torch.compile 的 _orig_mod 包装，保留模块内相对名称。"""
    return name.replace("._orig_mod.", ".").replace("_orig_mod.", "")


def _ema_thin_params(online, target, decay):
    """EMA 模态前端参数；共享 ``core.*`` 由顶层 shared core 单独更新一次。"""
    online_params = {_clean_param_name(n): p for n, p in online.named_parameters()}
    for nt, t in target.named_parameters():
        if nt.startswith("core."):
            continue
        o = online_params.get(nt)
        if o is None:
            raise RuntimeError(f"EMA 薄接口参数 {nt} 在在线编码器中不存在")
        if not o.requires_grad:
            continue
        t.mul_(decay).add_(o, alpha=1.0 - decay)


@torch.no_grad()
def update_target(model, decay):
    """ξ ← μξ + (1−μ)θ，让 JEPA 目标缓慢移动（stop-gradient 防表征塌缩）。

    share_trunk=True 时：共享主干只 EMA 一次（shared_online→shared_target），
    避免因图文都引用同一 trunk 而被 EMA 两次（decay 会变成 μ²）；薄接口各自 EMA。
    """
    if model.shared_online is not None:
        _ema_params(model.shared_online, model.shared_target, decay)
        for online, target in [(model.image_online, model.image_target),
                               (model.text_online, model.text_target)]:
            _ema_thin_params(online, target, decay)
    else:
        for online, target in [(model.image_online, model.image_target),
                               (model.text_online, model.text_target)]:
            _ema_params(online, target, decay)
    # 对齐头（BYOL/DINO）的目标投影 EMA
    align = getattr(model, "align", None)
    if align is not None and hasattr(align, "update_target"):
        align.update_target(decay)
