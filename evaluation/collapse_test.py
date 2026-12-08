"""跨模态条件读取的 collapse smoke：正常 vs 常数源 Z 的目标预测误差。

旧的等长 CrossMaskPredictor 已随 W4 移除；本实验只比较共同 Z reader + 共享
JEPA predictor 在源文本上下文正常/置零时的目标 cosine 误差，不证明训练收益。
"""

import argparse

import torch

from data_prepare.synthetic import build_dataset, synthetic_batch_fn
from model import PRESETS, MultimodalJEPA, build_config
from training.losses import cosine_loss, mask_patches, mask_text


@torch.no_grad()
def cross_mask_loss(model, img, txt, mask_id, ratio=0.5, collapse_text=False, pad_id=None,
                    img_mask=None, txt_masked=None):
    device = img.device
    if img_mask is None:
        img_mask = mask_patches(img.size(0), model.cfg.n_patches, ratio, device)
    if txt_masked is None:
        txt_masked = mask_text(txt, mask_id, ratio, device, pad_id=pad_id)
    img_ctx, valid_i = model.image_online(img, mask=img_mask)
    txt_ctx, valid_t = model.text_online(txt_masked, pad_id=pad_id)
    if collapse_text:
        txt_ctx = torch.zeros_like(txt_ctx)
    img_tgt, _ = model.image_target(img)
    txt_tgt, _ = model.text_target(txt, pad_id=pad_id)
    read_i = model.img_from_txt(img_ctx, txt_ctx, q_valid=valid_i, source_valid=valid_t)
    read_t = model.txt_from_img(txt_ctx, img_ctx, q_valid=valid_t, source_valid=valid_i)
    pred_i = model.predictor(read_i)
    pred_t = model.predictor(read_t)
    return (cosine_loss(pred_i, img_tgt)
            + cosine_loss(pred_t, txt_tgt, valid=valid_t)).item()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=list(PRESETS), default="tiny")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--dataset-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    cfg = build_config(args.preset)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, caption_ids, _, tokenizer = build_dataset(
        args.dataset_size, cfg.image_size, cfg.text_len, seed=args.seed)
    batch_fn = synthetic_batch_fn(images, caption_ids, args.batch_size, device)
    img, txt = batch_fn()
    model = MultimodalJEPA(cfg, tokenizer.vocab_size).to(device)
    model.eval()

    img_mask = mask_patches(img.size(0), cfg.n_patches, 0.5, device)
    txt_masked = mask_text(txt, tokenizer.mask_id, 0.5, device, pad_id=tokenizer.pad_id)
    normal = cross_mask_loss(model, img, txt, tokenizer.mask_id,
                             pad_id=tokenizer.pad_id, img_mask=img_mask,
                             txt_masked=txt_masked)
    collapsed = cross_mask_loss(model, img, txt, tokenizer.mask_id,
                                collapse_text=True, pad_id=tokenizer.pad_id,
                                img_mask=img_mask, txt_masked=txt_masked)
    ratio = collapsed / (normal + 1e-8)
    print(f"条件 JEPA 损失 | 正常源: {normal:.4f} | 常数源: {collapsed:.4f} | ratio={ratio:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
