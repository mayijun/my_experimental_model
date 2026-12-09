"""评测：共同 Z 的 token 集合检索与双向解码。

集合相似度只是独立评测接口，不在训练主干中恢复 pooled readout，也不是
新的集合匹配训练目标。
"""

import torch
import torch.nn.functional as F

from model.encoder import masked_token_mean
from model.image_recon import denormalize_image, image_reconstruction_mse


@torch.no_grad()
def _encode_pair(model, img, txt, pad_id):
    img_z, valid_i = model.image_online(img)
    txt_z, valid_t = model.text_online(txt, pad_id=pad_id)
    return img_z, valid_i, txt_z, valid_t


@torch.no_grad()
def _retrieval_similarity(img_z, valid_i, txt_z, valid_t):
    # 按序列等权的 masked mean 仅用于检索评分；pad 不参与，空集合返回零向量。
    zi = F.normalize(masked_token_mean(img_z, valid_i), dim=-1)
    zt = F.normalize(masked_token_mean(txt_z, valid_t), dim=-1)
    return zi @ zt.t()


@torch.no_grad()
def evaluate(model, images, caption_ids, captions, tokenizer, device, num=16, pad_id=None):
    model.eval()
    if images.size(0) == 0 or num <= 0:
        print("评测集为空或评测样本数为 0，跳过检索与重建。")
        return 0.0, 0.0
    idx = torch.randperm(images.size(0))[:num]
    k = int(idx.numel())
    img = images[idx].to(device)
    txt = caption_ids[idx].to(device)
    if pad_id is None:
        pad_id = getattr(tokenizer, "pad_id", None)
    if k < 2:
        print(f"\n=== 跨模态 token 集合检索：SKIP（候选数 k={k}，至少需要 2 个候选）===")
        return None, None
    img_z, valid_i, txt_z, valid_t = _encode_pair(model, img, txt, pad_id)
    sim = _retrieval_similarity(img_z, valid_i, txt_z, valid_t)
    labels = torch.arange(k, device=device)
    i2t = (sim.argmax(dim=1) == labels).float().mean().item()
    t2i = (sim.argmax(dim=0) == labels).float().mean().item()

    img_self = model.image_decoder(img_z, valid=valid_i)
    txt_self = model.text_decoder(txt_z, valid=valid_t).argmax(-1)
    img_cross_z = model.img_from_txt(img_z, txt_z, q_valid=valid_i, source_valid=valid_t)
    img_cross = model.image_decoder(img_cross_z, valid=valid_i)
    txt_cross_z = model.txt_from_img(txt_z, img_z, q_valid=valid_t, source_valid=valid_i)
    txt_cross = model.text_decoder(txt_cross_z, valid=valid_t).argmax(-1)

    print(f"\n=== 跨模态 token 集合检索（{k} 对；未经集合匹配训练）===")
    print(f"  图像→文本 top-1 = {i2t*100:.1f}% | 文本→图像 top-1 = {t2i*100:.1f}%")
    print("\n=== 重建误差（越低越好）===")
    self_protocol = image_reconstruction_mse(model.cfg, img_self, img).item()
    cross_protocol = image_reconstruction_mse(model.cfg, img_cross, img).item()
    self_pixels = F.mse_loss(
        denormalize_image(model.cfg, img_self), img).item()
    cross_pixels = F.mse_loss(
        denormalize_image(model.cfg, img_cross), img).item()
    print(f"  图像自重建 MSE（训练协议）= {self_protocol:.4f} | "
          f"文本→图像 MSE（训练协议）= {cross_protocol:.4f}")
    if model.cfg.rgb_normalization == "fixed":
        print(f"  图像自重建 MSE（原像素）= {self_pixels:.4f} | "
              f"文本→图像 MSE（原像素）= {cross_pixels:.4f}")
    print("\n=== 样例（真值 / 文本自重建 / 图像→文本）===")
    for i in range(min(4, k)):
        truth = captions[idx[i].item()]
        self_dec = tokenizer.decode(txt_self[i].tolist())
        cross_dec = tokenizer.decode(txt_cross[i].tolist())
        print(f"  真值    : {truth}")
        print(f"  自重建  : {self_dec}")
        print(f"  图像→文本: {cross_dec}")
    return i2t, t2i


@torch.no_grad()
def evaluate_real(model, gen, tokenizer, pad_id, device, num=16):
    """真实数据的跨模态检索 + 图像→文本解码样例。"""
    model.eval()
    imgs, ids = [], []
    for _ in range(max(0, num)):
        try:
            im, tids = next(gen)
        except StopIteration:
            break
        imgs.append(im)
        ids.append(tids)
    if len(imgs) < 2:
        print(f"\n=== 真实数据跨模态检索：SKIP（候选数 k={len(imgs)}，至少需要 2 个候选）===")
        return None, None
    dtype = next(model.parameters()).dtype
    img = torch.stack(imgs).to(device=device, dtype=dtype)
    txt = torch.tensor(ids, dtype=torch.long).to(device)

    img_z, valid_i, txt_z, valid_t = _encode_pair(model, img, txt, pad_id)
    sim = _retrieval_similarity(img_z, valid_i, txt_z, valid_t)
    labels = torch.arange(len(imgs), device=device)
    i2t = (sim.argmax(dim=1) == labels).float().mean().item()
    t2i = (sim.argmax(dim=0) == labels).float().mean().item()

    txt_cross_z = model.txt_from_img(txt_z, img_z, q_valid=valid_t, source_valid=valid_i)
    txt_cross = model.text_decoder(txt_cross_z, valid=valid_t).argmax(-1)
    print(f"\n=== 真实数据跨模态 token 集合检索（{len(imgs)} 对）===")
    print(f"  图像→文本 top-1 = {i2t*100:.1f}% | 文本→图像 top-1 = {t2i*100:.1f}%")
    print("=== 图像→文本解码样例（真值 / 预测）===")
    for i in range(min(3, len(imgs))):
        truth = tokenizer.decode(ids[i], skip_special_tokens=True)
        pred = tokenizer.decode(txt_cross[i].tolist(), skip_special_tokens=True)
        print(f"  真值: {truth}\n  预测: {pred}")
    return i2t, t2i
