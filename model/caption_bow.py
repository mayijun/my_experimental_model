"""C209: clean-caption content-token bag target and pooled-Z BCE.

The target is a multi-hot set over tokenizer ids, not word frequencies.  It is
an auxiliary sample-level readout only; it never supplies hidden states to a
reader, decoder, JEPA predictor, Flow, or memory bank.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def caption_bag_targets(
    txt: torch.Tensor,
    valid: torch.Tensor,
    *,
    vocab_size: int,
    pad_id: int,
    mask_id: int,
    special_ids=(),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``[B,V]`` multi-hot targets and nonempty content-row mask.

    The caller must pass the original clean token ids, not a masked context.
    Empty rows have an all-zero placeholder target but are marked False and
    must be excluded from the loss; zero is not a valid caption target.
    """
    if txt.ndim != 2 or valid.shape != txt.shape:
        raise ValueError("txt/valid 必须同为 [B,L] 且形状一致")
    if int(vocab_size) < 2:
        raise ValueError("vocab_size 必须 >=2")
    if txt.numel():
        if int(txt.min()) < 0 or int(txt.max()) >= int(vocab_size):
            raise ValueError("caption token id 超出 caption_bow_vocab_size；检查 tokenizer/ckpt")
    content = valid.to(dtype=torch.bool)
    excluded = {int(pad_id), int(mask_id), *(int(x) for x in special_ids)}
    for token_id in excluded:
        content = content & (txt != token_id)
    safe_ids = txt.clamp_min(0)
    target = torch.zeros(
        (txt.size(0), int(vocab_size)), dtype=torch.float32, device=txt.device)
    # Excluded positions contribute zero under amax and therefore cannot erase
    # a real one at column 0.  This avoids materialising [B,L,V] one-hot rows.
    index = safe_ids.long()
    target.scatter_reduce_(
        1, index, content.to(torch.float32), reduce="amax", include_self=True)
    rows = content.any(dim=1)
    return target, rows


def _row_bce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(
        logits, target, reduction="none").mean(dim=1)


def caption_bow_loss(
    head: torch.nn.Module,
    pooled_image: torch.Tensor,
    pooled_text: torch.Tensor,
    target: torch.Tensor,
    image_rows: torch.Tensor,
    text_rows: torch.Tensor,
):
    """Shared image/text head; each modality averages rows then modalities sum.

    Returns ``(total, image_loss, text_loss, info)``.  An empty modality uses
    an exact zero connected to that modality's logits, not a fabricated label.
    """
    if target.ndim != 2 or target.size(1) != head.out_features:
        raise ValueError("caption target 维度与 head.out_features 不一致")
    if pooled_image.size(0) != target.size(0) or pooled_text.size(0) != target.size(0):
        raise ValueError("pooled image/text/target batch 不一致")
    image_rows = image_rows.to(device=target.device, dtype=torch.bool)
    text_rows = text_rows.to(device=target.device, dtype=torch.bool)
    # Both modalities predict the same caption target.  An empty content set is
    # not an all-negative caption, so it must be skipped on BOTH sides.
    valid_rows = image_rows & text_rows
    image_rows = valid_rows
    text_rows = valid_rows

    # Keep the large-vocabulary BCE and linear in fp32 even under bf16 autocast.
    device_type = pooled_image.device.type
    with torch.autocast(device_type=device_type, enabled=False):
        wi = head.weight.float()
        bi = None if head.bias is None else head.bias.float()
        logits_i = F.linear(pooled_image.float(), wi, bi)
        logits_t = F.linear(pooled_text.float(), wi, bi)
        target_f = target.float()
        bce_i = _row_bce(logits_i, target_f)
        bce_t = _row_bce(logits_t, target_f)
        if bool(image_rows.any()):
            loss_i = bce_i[image_rows].mean()
        else:
            loss_i = logits_i.sum() * 0.0
        if bool(text_rows.any()):
            loss_t = bce_t[text_rows].mean()
        else:
            loss_t = logits_t.sum() * 0.0
    total = loss_i + loss_t
    info = {
        "image_rows": image_rows.sum().detach(),
        "text_rows": text_rows.sum().detach(),
        "image_skipped": (~image_rows).sum().detach(),
        "text_skipped": (~text_rows).sum().detach(),
    }
    return total, loss_i, loss_t, info
