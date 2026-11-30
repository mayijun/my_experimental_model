#!/usr/bin/env python3
"""V2 诊断：直接分析 jepa_attn_ab 训练出的 attn_pool query 参数 + 前向测量。

回答三个互斥假设（为什么 attn_pool 没修复 h/投影塌缩）：
  H1：token 池化前就没有跨样本变异（编码器 token 级已塌）→ attn_pool 无米之炊。
  H2：token 有变异，但训练出的 query ≈ 初始化（注意力近均匀 = mean-pool）→ query 没学会。
  H3：token 有变异、query 也集中了、读出恢复了方差，但下游 align 投影把它塌掉。

测量（真实数据 B=32，图像+文本）：
  (a) token 级跨样本 std σ_z（池化前信息是否存在）+ 高方差位置占比
  (b) 训练 query 的注意力权重：熵、最大权重、跨样本变异（是否近均匀 / 是否数据依赖）
  (c) 读出跨样本 std：mean / 训练attn / 拟合attn(上界) 三者对比
  (d) psi h 跨样本 std：mean / 训练attn / 拟合attn
  (e) query 范数 vs 初始化期望范数（是否学过）
  (f) align 投影空间：readout 有方差但 embed 后是否消失（H3 判别）

远端用法:
  cd /root/JEPA && PYTHONPATH=/root/JEPA .venv/bin/python dev/diag_attn_trained.py \\
    --checkpoint /root/autodl-tmp/jepa_autodl/runs/jepa_attn_ab.pt \\
    --manifest /root/autodl-tmp/jepa_autodl/data/autodl_manifest.json \\
    --batch-size 32 --device cuda --fit-steps 120
"""
import argparse
import json

import torch
import torch.nn.functional as F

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
    """跨样本（dim=0）每维 std 的均值。"""
    return x.std(dim=0, unbiased=False).mean().item()


def attn_weights(pool, x, pad_mask=None):
    """手动算 α = softmax(qᵀk/√d)，[B, L]，避开 SDPA 不暴露权重。"""
    q = pool.query  # [d]
    scale = pool.scale
    scores = (x @ q) * scale  # [B, L]
    if pad_mask is not None:
        scores = scores.masked_fill(~pad_mask, float("-inf"))
    return F.softmax(scores, dim=-1)


def fit_query(pool, z, steps, lr=0.2, pad_mask=None):
    """冻结 token，拟合 query 最大化读出跨样本方差（命题 A4 上界）。"""
    opt = torch.optim.Adam([pool.query], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        p = pool(z, pad_mask=pad_mask) if pad_mask is not None else pool(z)
        loss = -p.var(dim=0, unbiased=False).mean()
        loss.backward()
        opt.step()
    return pool


def summarize(modality, z, trained_pool, model, pad_mask, fit_steps, label):
    """z: [B,L,d]; trained_pool: 该模态训练好的 AttnPool（或 psi 的）；pad_mask [B,L] bool or None."""
    B, L, d = z.shape
    init_norm = 0.02 * (d ** 0.5)
    q_norm = trained_pool.query.norm().item()

    # (a) token 级跨样本变异
    pos_std = z.std(dim=0, unbiased=False)  # [L, d]
    sigma_z = pos_std.mean().item()
    max_pos_std = pos_std.max().item()
    # 高方差位置数：某位置任一维 std > 0.1（占总维度的跨样本信号）
    hi_pos = (pos_std > 0.1).any(dim=-1).sum().item()

    # (b) 训练 query 注意力权重统计
    with torch.no_grad():
        alpha = attn_weights(trained_pool, z, pad_mask)  # [B, L]
        ent = -(alpha * (alpha + 1e-9).log()).sum(dim=-1)  # [B]
        ent_mean = ent.mean().item()
        uniform_ent = (alpha.new_tensor(1.0 / L).log().neg()).item()  # 均匀分布熵 = log L
        max_w = alpha.max(dim=-1).values.mean().item()
        # 注意力跨样本变异：α 在 B 上的 std 均值（数据依赖性）
        alpha_bstd = alpha.std(dim=0, unbiased=False).mean().item()

    # (c) 读出跨样本 std：mean / 训练attn / 拟合attn
    with torch.no_grad():
        mean_readout = z.mean(dim=1)
        attn_readout = trained_pool(z, pad_mask=pad_mask) if pad_mask is not None else trained_pool(z)
    # 拟合上界
    fit_pool = fit_query(AttnPool(d).to(z.device), z.detach(), fit_steps, pad_mask=pad_mask)
    with torch.no_grad():
        fit_readout = fit_pool(z, pad_mask=pad_mask) if pad_mask is not None else fit_pool(z)
        fit_alpha = attn_weights(fit_pool, z, pad_mask)
        fit_ent = (-(fit_alpha * (fit_alpha + 1e-9).log()).sum(-1)).mean().item()
        fit_maxw = fit_alpha.max(-1).values.mean().item()

    s_mean = std0(mean_readout)
    s_attn = std0(attn_readout)
    s_fit = std0(fit_readout)

    print(f"\n=== {label}  {modality}  B={B} L={L} d={d} ===")
    print(f"  query: ‖q‖={q_norm:.4f}  init期望‖q‖={init_norm:.4f}  比值={q_norm/max(init_norm,1e-9):.3f}×  (≈1 = 没学过)")
    print(f"  (a) token: σ_z(跨样本均值)={sigma_z:.4f}  max-pos-std={max_pos_std:.4f}  高方差位置={hi_pos}/{L}")
    print(f"  (b) 训练attn权重: 熵={ent_mean:.3f}(均匀={uniform_ent:.3f}, 越接近均匀越没学)  "
          f"max权重={max_w:.3f}(均匀={1.0/L:.3f})  α跨样本std={alpha_bstd:.5f}(=0 = 所有样本看同样位置)")
    print(f"  (c) 读出跨样本std: mean={s_mean:.4f}  训练attn={s_attn:.4f}  拟合attn(上界)={s_fit:.4f}")
    print(f"       比值: attn/mean={s_attn/max(s_mean,1e-9):.2f}×  fit/mean={s_fit/max(s_mean,1e-9):.2f}×  "
          f"attn/fit={s_attn/max(s_fit,1e-9):.2f}×")
    print(f"       拟合query: 熵={fit_ent:.3f}  max权重={fit_maxw:.3f}  (若 fit≫训练attn 说明信号可恢复但训练没学到)")

    # (d) psi h
    if model.psi_layer is not None:
        with torch.no_grad():
            h_mean = model.psi_layer.h_proj(mean_readout)
            h_attn = model.psi_layer.h_proj(attn_readout)
            h_fit = model.psi_layer.h_proj(fit_readout)
        sh_mean, sh_attn, sh_fit = std0(h_mean), std0(h_attn), std0(h_fit)
        print(f"  (d) psi h 跨样本std: mean={sh_mean:.4f}  训练attn={sh_attn:.4f}  拟合attn(上界)={sh_fit:.4f}")
        print(f"       比值: attn/mean={sh_attn/max(sh_mean,1e-9):.2f}×  fit/mean={sh_fit/max(sh_mean,1e-9):.2f}×  "
              f"attn/fit={sh_attn/max(sh_fit,1e-9):.2f}×")

    return dict(sigma_z=sigma_z, q_norm=q_norm, s_mean=s_mean, s_attn=s_attn, s_fit=s_fit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", default="")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fit-steps", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    device = torch.device(args.device)
    blob = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    # 关键：保留 readout_pool="attn"，加载训练好的 query
    cfg = MJEPAConfig(**blob["cfg"])
    assert cfg.readout_pool == "attn", f"ckpt readout_pool={cfg.readout_pool}, 应为 attn"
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
        real = True
    else:
        images, caption_ids, _, tok2 = build_dataset(
            args.batch_size * 2, cfg.image_size, cfg.text_len, seed=args.seed)
        batch_fn = synthetic_batch_fn(images, caption_ids, args.batch_size, device)
        img, txt = batch_fn()
        tok = tok2
        real = False
    pad_id = tok.pad_id
    lbl = f"ckpt step={blob.get('step')} " + ("real" if real else "synthetic")

    with torch.no_grad():
        _, z_img = model.image_online(img, rho_active=False)
        _, z_txt = model.text_online(txt, pad_id=pad_id, rho_active=False)
    valid_txt = (txt != pad_id)

    # (e) align 投影空间：实际模型（attn 读出）的 embed 后是否塌缩
    with torch.no_grad():
        r_img, _ = model.image_online(img, rho_active=False)
        r_txt, _ = model.text_online(txt, pad_id=pad_id, rho_active=False)
        e_i = model.embed(r_img)
        e_t = model.embed(r_txt)
        from training.losses import gauss_penalty, variance_loss
        align_std = 0.5 * (e_i.std(0).mean() + e_t.std(0).mean())
        align_gauss = 0.5 * (gauss_penalty(e_i) + gauss_penalty(e_t))
    print(f"\n=== (e) align 投影空间（实际模型 attn 读出 → embed）===")
    print(f"  align_std={align_std.item():.4f}  align_gauss={align_gauss.item():.4f}  "
          f"readout_std(img)={std0(r_img):.4f}  readout_std(txt)={std0(r_txt):.4f}")

    summarize("image", z_img, model.image_online.attn_pool, model, None, args.fit_steps, lbl)
    summarize("text", z_txt, model.text_online.attn_pool, model, valid_txt, args.fit_steps, lbl)
    # psi 用的是 psi_layer.attn_pool（独立 query），输入 z 同上
    summarize("psi(image)", z_img, model.psi_layer.attn_pool, model, None, args.fit_steps, lbl)
    summarize("psi(text)", z_txt, model.psi_layer.attn_pool, model, valid_txt, args.fit_steps, lbl)

    # (f) 若读出有方差但 embed 后无 → H3；打印 embed 权重奇异值谱
    with torch.no_grad():
        W = model.embed.weight  # [d_out, d_in] or [d,d]
        s = torch.linalg.svdvals(W.float())
    print(f"\n=== (f) embed 投影矩阵奇异值谱（前10 / 后10）===")
    print(f"  top10={s[:10].tolist()}")
    print(f"  bot10={s[-10:].tolist()}  min={s.min().item():.2e}  max={s.max().item():.4f}  cond={s.max().item()/max(s.min().item(),1e-12):.2e}")


if __name__ == "__main__":
    main()
