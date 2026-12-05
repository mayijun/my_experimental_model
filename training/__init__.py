"""训练：损失/目标定义与训练循环。"""

from .losses import (
    cosine_loss,
    forward_losses,
    mask_patches,
    mask_text,
    maybe_autocast,
)

__all__ = [
    "mask_patches",
    "mask_text",
    "cosine_loss",
    "maybe_autocast",
    "forward_losses",
]
