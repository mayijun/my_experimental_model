"""表征层 Z：JEPA 潜预测器与目标编码器 EMA 更新（math.md §2.2、§3.5）。

- LatentPredictor（P_φ）：在 Z 内把掩码上下文的潜变量预测成干净目标潜变量；
- update_target：目标编码器 EMA 跟踪在线编码器，提供 stop-gradient 目标。

PSCO（§3.7.3）的算子迭代层也挂在表征层，见 model/psco.py。
"""

import torch
import torch.nn as nn

from .encoder import TransformerBlock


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
    """EMA 薄接口参数（跳过共享主干 encoder.*，主干单独 EMA 一次）。

    必须按规范化名称匹配：compile 后在线参数名会变成 ``_orig_mod.encoder.*``，
    直接 ``startswith("encoder.")`` 会让共享主干被 image/text 各多更新一次。
    """
    online_params = {_clean_param_name(n): p for n, p in online.named_parameters()}
    for nt, t in target.named_parameters():
        if nt.startswith("encoder."):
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
