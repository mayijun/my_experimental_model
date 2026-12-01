#!/usr/bin/env python3
"""精确定位塌缩发生在哪一层：tokens / readout(CLS) / predictor 输出。

在 step-250 from-scratch checkpoint 上，B=32 真实数据，torch.no_grad() 下对比：

  [A] 塌缩起源定位：对同一批 B=32，分别算跨样本两两余弦（off-diag 均值，→1=全同）
      - img_cls         ：在线 readout（attn/mean pool 后 L2 归一化）  ← losses.readout_cos_img 口径
      - token_mean      ：img_tokens.mean(1)（不归一化池化，看池化前是否已塌）
      - token_flat R²   ：居中摊平 token Z_c [B, N*d] 的 rank-1 拟合 R²（共模→1）
      - img_pred        ：image_predictor(img_ctx) 输出（JEPA 学生预测，看是否输出常量）
      → 若 token R² 低 / token_mean 余弦高 / img_cls 余弦更高 ⇒ 塌缩发生在池化读出，
        而非 token 主干；若 img_pred 余弦 ≫ img_ctx ⇒ 预测器把已塌读出进一步钉成常量。

  [B] fresh-init 代理（math.md §2.2.4(d) 锚点 f₀ 的可观测替身）：
      checkpoint 加载时 anchor 被 reset 为当前 online（jepa.py init_target_from_online），
      故无法从 ckpt 恢复真 f₀。改用「同 cfg + 同 seed 42 随机初始化的全新模型」作非塌缩参照，
      测它在同一批上的 img_cls 余弦 / token R² / img_pred 余弦。
      → 若 fresh-init 的 readout 余弦已很高（≈0.9）⇒ 塌缩是架构性的（池化 N=1024 token
        的 CLT 效应，定理 5），训练前就存在，且无任何损失项直接惩罚 readout 多样性。

  [C] attn_pool 熵 + attn-vs-mean 余弦（定理 5：纯幅度共模下 attn≡mean）。
      （token SVD / align gauss 梯度消失 由 dev/diag_rank_structure.py 另行覆盖。）

远端用法:
  cd /root/JEPA && PYTHONPATH=/root/JEPA .venv/bin/python dev/diag_collapse_ckpt.py \\
    --checkpoint /root/autodl-tmp/jepa_autodl/runs/jepa_scratch_fix2b.pt \\
    --manifest /root/autodl-tmp/jepa_autodl/data/autodl_manifest.json \\
    --batch-size 32 --device cuda
"""
import argparse
import json

import torch
import torch.nn.functional as F

from model import MJEPAConfig, MultimodalJEPA
from training.losses import mask_patches
from data_prepare.hf_datasets import mixture_iterator, real_batch_fn, LLaDATokenizer
from data_prepare.synthetic import CharTokenizer


def restore_tok(blob):
    meta = blob.get("tokenizer_meta") or {}
    if meta.get("type") == "llada":
        return LLaDATokenizer(meta["model"])
    if meta.get("type") == "char":
        return CharTokenizer.from_itos(meta["itos"])
    return None


def offdiag_cos(x):
    """x [B,D] → 跨样本两两余弦的 off-diag 均值（与 losses.readout_cos_img 同口径）。"""
    B = x.size(0)
    if B < 2:
        return float("nan")
    xn = F.normalize(x.float().flatten(1), dim=-1)
    cos = xn @ xn.t()
    return ((cos.sum() - cos.diagonal().sum()) / float(B * (B - 1))).item()


def rank1_r2(z):
    """居中摊平 [B,D] 的最佳 rank-1 拟合 R²（共模→1）。"""
    zf = z.flatten(1).float()
    zc = zf - zf.mean(0, keepdim=True)
    u, s, vh = torch.linalg.svd(zc, full_matrices=False)
    z1 = (u[:, :1] * s[:1]) @ vh[:1, :]
    ss_res = ((zc - z1) ** 2).sum()
    ss_tot = (zc ** 2).sum().clamp_min(1e-12)
    eff = (lambda p: (-(p * p.clamp_min(1e-12).log()).sum()).exp().item())(
        (s ** 2).clamp_min(0) / (s ** 2).sum().clamp_min(1e-12))
    return (1.0 - ss_res / ss_tot).item(), eff, s[:5].tolist()


def measure_one(model, img, txt, pad_id, label, cfg):
    """在给定模型上测 [A] 塌缩起源 + [C] attn。"""
    model.eval()
    device = img.device
    with torch.no_grad():
        img_cls, img_tokens = model.image_online(img, rho_active=False)
        txt_cls, txt_tokens = model.text_online(txt, pad_id=pad_id, rho_active=False)

    B = img.size(0)
    # 掩码上下文（与训练 forward_losses L394-424 同口径）
    with torch.no_grad():
        img_mask = mask_patches(B, cfg.n_patches, cfg.mask_ratio, device)
        _, img_ctx = model.image_online(img, mask=img_mask, rho_active=False)
        img_pred = model.image_predictor(img_ctx)

    mean_pool = img_tokens.mean(1)          # [B, d] 池化前（不归一化）
    r2_tok, eff_tok, sv5 = rank1_r2(img_tokens)

    print(f"\n----- {label}  B={B}  N_img={img_tokens.size(1)} d={img_tokens.size(-1)} -----")
    print(f"  [A] 跨样本两两余弦（off-diag 均值，1.0=完全相同）：")
    print(f"      img_cls(readout)  cos = {offdiag_cos(img_cls):.5f}   ← losses.readout_cos_img 口径")
    print(f"      token_mean(preLN) cos = {offdiag_cos(mean_pool):.5f}   ← 池化前均值已塌？")
    print(f"      img_pred           cos = {offdiag_cos(img_pred):.5f}   ← 预测器输出是否常量")
    print(f"      img_ctx(masked)    cos = {offdiag_cos(img_ctx):.5f}   ← 预测器输入多样性")
    print(f"  [A'] token 摊平 Z_c [B,N*d] 居中秩结构：")
    print(f"      rank-1 拟合 R² = {r2_tok:.5f}  (共模塌缩→1.0)   有效秩 exp(H) = {eff_tok:.2f}")
    print(f"      SVD top-5 σ = {[f'{x:.3f}' for x in sv5]}")
    # 读幅度
    print(f"      ‖img_cls‖ 均值 = {img_cls.float().norm(dim=-1).mean():.4f}  "
          f"‖img_tokens‖ 均值 = {img_tokens.float().norm(dim=-1).mean():.4f}  "
          f"‖mean_pool‖ 均值 = {mean_pool.float().norm(dim=-1).mean():.4f}")

    # [C] attn ≡ mean
    enc = model.image_online
    if getattr(enc, "attn_pool", None) is not None:
        with torch.no_grad():
            q = enc.attn_pool.query
            scale = enc.attn_pool.scale
            scores = (img_tokens.float() @ q) * scale
            w = F.softmax(scores, dim=1)
            ent = -(w * w.clamp_min(1e-12).log()).sum(-1).mean()
            attn_pool = (w.unsqueeze(-1) * img_tokens.float()).sum(1)
            cos_am = F.cosine_similarity(
                F.normalize(attn_pool, dim=-1), F.normalize(mean_pool.float(), dim=-1), dim=-1
            ).mean()
        print(f"  [C] attn_pool：权重熵 = {ent.item():.3f}  (均匀上界 log N = "
              f"{torch.tensor(float(img_tokens.size(1))).log():.3f})   "
              f"attn-pool vs mean-pool 余弦 = {cos_am.item():.5f}  (定理5：纯幅度共模→1)")
    else:
        print(f"  [C] readout_pool != attn，跳过（cfg.readout_pool={cfg.readout_pool}）")
    return {
        "cls_cos": offdiag_cos(img_cls), "mean_cos": offdiag_cos(mean_pool),
        "pred_cos": offdiag_cos(img_pred), "ctx_cos": offdiag_cos(img_ctx),
        "r2": r2_tok, "eff": eff_tok,
    }


def build_fresh(cfg_dict, vocab_size, device, seed):
    """同 cfg + 同 seed 的全新随机初始化模型（f₀ 的可观测替身）。"""
    torch.manual_seed(seed)
    cfg = MJEPAConfig(**cfg_dict)
    m = MultimodalJEPA(cfg, vocab_size).to(device)
    m.eval()
    return m, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", default="")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    device = torch.device(args.device)

    blob = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg_dict = blob["cfg"]
    cfg = MJEPAConfig(**cfg_dict)
    tok = restore_tok(blob)
    print(f"ckpt step={blob.get('step')}  readout_pool={cfg.readout_pool}  "
          f"dim={cfg.dim} depth={cfg.depth}  n_patches={cfg.n_patches} mask_ratio={cfg.mask_ratio}")

    # 数据
    if args.manifest:
        manifest = json.load(open(args.manifest))
        gen = mixture_iterator(manifest["train"], tok, tok.pad_id, cfg.text_len,
                               cfg.image_size, seed=args.seed, shuffle_buffer=2000)
        batch_fn = real_batch_fn(gen, args.batch_size, device)
    else:
        from data_prepare.synthetic import build_dataset, synthetic_batch_fn
        images, caption_ids, _, tok2 = build_dataset(
            args.batch_size * 2, cfg.image_size, cfg.text_len, seed=args.seed)
        batch_fn = synthetic_batch_fn(images, caption_ids, args.batch_size, device)
        tok = tok2
    img, txt = batch_fn()
    pad_id = tok.pad_id

    # ── [B] fresh-init 先测（占 GPU，测完释放），再加载训练权重 ──
    print("\n################ [B] FRESH-INIT (random seed=42, f₀ 替身) ################")
    fresh, cfg_f = build_fresh(cfg_dict, blob["vocab_size"], device, args.seed)
    m_fresh = measure_one(fresh, img, txt, pad_id, "fresh-init (random, f₀ proxy)", cfg_f)
    del fresh
    torch.cuda.empty_cache()

    # ── [A/C] 训练后的 online ──
    print("\n################ [A/C] TRAINED online (ckpt step=%s) ################" % blob.get("step"))
    model = MultimodalJEPA(cfg, blob["vocab_size"]).to(device)
    model.load_state_dict(blob["model"], strict=False)
    model.init_target_from_online()  # target/anchor 被 reset 为 online（jepa.py L249-260）
    model.eval()
    m_trained = measure_one(model, img, txt, pad_id, f"trained online step={blob.get('step')}", cfg)

    # ── 汇总对比 ──
    print("\n==================== 汇总：trained vs fresh-init ====================")
    print(f"{'指标':<22}{'trained':>12}{'fresh-init':>12}{'方向':>10}")
    for k, name in [("cls_cos", "img_cls cos"), ("mean_cos", "token_mean cos"),
                    ("pred_cos", "img_pred cos"), ("ctx_cos", "img_ctx cos"),
                    ("r2", "token rank-1 R²"), ("eff", "token eff_rank")]:
        t, f = m_trained[k], m_fresh[k]
        arrow = "↑更塌" if (k != "eff" and t > f) else ("↓更塌" if (k == "eff" and t < f) else "—")
        print(f"{name:<22}{t:>12.4f}{f:>12.4f}{arrow:>10}")
    print("\n判读：")
    print("  • 若 trained cls_cos ≫ fresh 且 token R² 仍低 ⇒ 塌缩集中在 readout 池化，主干未塌。")
    print("  • 若 fresh cls_cos 已 ≈0.9+ ⇒ 池化 N token 的 CLT 结构性塌缩，训练前已存在（定理5）。")
    print("  • 若 img_pred cos ≫ img_ctx cos ⇒ 预测器把已塌读出钉成常量（jepa→0 的直接机制）。")


if __name__ == "__main__":
    main()
