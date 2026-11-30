#!/usr/bin/env python3
"""V1 诊断：在训练好的（塌缩的）checkpoint 上对比 mean-pool vs attn-pool 读出的跨样本方差。

隔离命题 A（math.md §2.2.8.1.2）：加载 checkpoint 的编码器权重（固定），只换读出池化方式，
报告 σ_z（token 跨样本 std）、σ_readout（读出）、σ_h（infer_h）for mean vs attn。
attn 的 query 在该 batch 上拟合（最大化读出方差），展示可恢复上界（定理 A4 可达）——
即「如果让注意力学会挑高方差位置，读出/算子 h 能恢复多少被 mean-pool 稀释掉的信号」。

远端用法:
  cd /root/JEPA && PYTHONPATH=/root/JEPA .venv/bin/python dev/diag_readout_collapse.py \\
    --checkpoint /root/autodl-tmp/jepa_autodl/runs/jepa_fix10.pt \\
    --manifest /root/autodl-tmp/jepa_autodl/data/autodl_manifest.json \\
    --batch-size 32 --device cuda --fit-steps 80
"""
import argparse
import json

import torch

from model import MJEPAConfig, MultimodalJEPA
from model.encoder import AttnPool
from data_prepare.hf_datasets import mixture_iterator, real_batch_fn, LLaDATokenizer
from data_prepare.synthetic import CharTokenizer, build_dataset, synthetic_batch_fn


def restore_tok(blob):
    meta = blob.get("tokenizer_meta") or {}
    if meta.get("type") == "llada":
        return LLaDATokenizer(meta["model"])
    if meta.get("type") == "char":
        return CharTokenizer.from_itos(meta["itos"])
    return None


def std0(x):
    """跨样本（dim=0）每维 std 的均值，标量。"""
    return x.std(dim=0, unbiased=False).mean().item()


def fit_query(pool, z, steps, lr=0.2):
    """在固定 token z 上拟合 query，使 attn-pool 读出跨样本方差最大（命题 A4 上界可达）。"""
    opt = torch.optim.Adam([pool.query], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        p = pool(z)
        loss = -p.var(dim=0, unbiased=False).mean()  # 最大化方差
        loss.backward()
        opt.step()
    return pool


def measure(model, img, txt, pad_id, fit_steps, label):
    model.eval()
    with torch.no_grad():
        _, z_img = model.image_online(img, rho_active=False)   # tokens [B, N, d]
        _, z_txt = model.text_online(txt, pad_id=pad_id, rho_active=False)
    d = z_img.shape[-1]
    mean_img = z_img.mean(1)
    mean_txt = z_txt.mean(1)
    has_psi = model.psi_layer is not None
    with torch.no_grad():
        h_img_mean = model.psi_layer.infer_h(z_img) if has_psi else None
        h_txt_mean = model.psi_layer.infer_h(z_txt) if has_psi else None
    # attn：在 token 上拟合 query 最大化读出方差（冻结编码器，模拟训练好的 query 上界）
    ap_img = fit_query(AttnPool(d).to(z_img.device), z_img.detach(), fit_steps)
    ap_txt = fit_query(AttnPool(d).to(z_txt.device), z_txt.detach(), fit_steps)
    with torch.no_grad():
        attn_img = ap_img(z_img)
        attn_txt = ap_txt(z_txt)
        h_img_attn = model.psi_layer.h_proj(attn_img) if has_psi else None
        h_txt_attn = model.psi_layer.h_proj(attn_txt) if has_psi else None
        pos_std_img = z_img.std(dim=0, unbiased=False)  # [N, d]
        pos_std_txt = z_txt.std(dim=0, unbiased=False)

    def r(a, b):
        return a / max(b, 1e-9)

    print(f"\n=== {label}  B={img.shape[0]} ===")
    print(f"  image: σ_z(token)={std0(z_img):.4f}  max-pos-std={pos_std_img.max():.4f}  "
          f"σ_readout[mean]={std0(mean_img):.4f}  σ_readout[attn]={std0(attn_img):.4f}  "
          f"→ attn/mean={r(std0(attn_img), std0(mean_img)):.2f}×")
    if has_psi:
        print(f"  image h: σ_h[mean]={std0(h_img_mean):.4f}  σ_h[attn]={std0(h_img_attn):.4f}  "
              f"→ attn/mean={r(std0(h_img_attn), std0(h_img_mean)):.2f}×  "
              f"(mean 塌缩比 σ_h/σ_z={r(std0(h_img_mean), std0(z_img)):.3f})")
    print(f"  text:  σ_z(token)={std0(z_txt):.4f}  max-pos-std={pos_std_txt.max():.4f}  "
          f"σ_readout[mean]={std0(mean_txt):.4f}  σ_readout[attn]={std0(attn_txt):.4f}  "
          f"→ attn/mean={r(std0(attn_txt), std0(mean_txt)):.2f}×")
    if has_psi:
        print(f"  text h:  σ_h[mean]={std0(h_txt_mean):.4f}  σ_h[attn]={std0(h_txt_attn):.4f}  "
              f"→ attn/mean={r(std0(h_txt_attn), std0(h_txt_mean)):.2f}×")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", default="")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fit-steps", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    device = torch.device(args.device)
    blob = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    # 用 mean 模型提取 token（编码器权重已训练好、固定）；attn 在 token 上另外施加。
    cfg = MJEPAConfig(**blob["cfg"])
    cfg.readout_pool = "mean"
    tok = restore_tok(blob)
    model = MultimodalJEPA(cfg, blob["vocab_size"]).to(device)
    model.load_state_dict(blob["model"], strict=False)
    model.init_target_from_online()
    model.eval()

    if args.manifest:
        manifest = json.load(open(args.manifest))
        gen = mixture_iterator(manifest["train"], tok, tok.pad_id, cfg.text_len, cfg.image_size,
                               seed=args.seed, shuffle_buffer=2000)
        batch_fn = real_batch_fn(gen, args.batch_size, device)
        img, txt = batch_fn()
        measure(model, img, txt, tok.pad_id, args.fit_steps, f"ckpt step={blob.get('step')} real")
    else:
        images, caption_ids, _, tok2 = build_dataset(
            args.batch_size * 2, cfg.image_size, cfg.text_len, seed=args.seed)
        batch_fn = synthetic_batch_fn(images, caption_ids, args.batch_size, device)
        img, txt = batch_fn()
        measure(model, img, txt, tok2.pad_id, args.fit_steps, f"ckpt step={blob.get('step')} synthetic")


if __name__ == "__main__":
    main()
