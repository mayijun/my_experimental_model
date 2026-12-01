#!/usr/bin/env python3
"""a3 诊断：在已塌缩 checkpoint 上经验化 Fix 2（IPR）失效与 align_gauss 钉死的根因。

加载 jepa_attn_ab.pt（pre-fix 塌缩权重，fix run 未保存权重故这是唯一可检权重），
B=32 真实数据，在 torch.no_grad() 下测量：

  1. token 共模 / 秩结构：居中摊平 token Z_c [B, N*d] 的 SVD 谱、有效秩、rank-1 拟合 R²
     （命题 C 共模 x_{b,l}=c_l y_b ⇒ rank(Z_c)=1）。
  2. B=2 vs B=32 样本 Gram IPR 退化：同一批 B=32 上算 IPR；再抽 ~2000 个随机 2-样本子集，
     画 IPR 直方图——证明 B=2 时 IPR 结构性钉在 ~1（两个相似样本 ⟹ Gram 近外积 ⟹ IPR≈1），
     无论真实分布秩如何，故 Fix 2 用 B=2 无法检测/逃逸共模（假设 1）。
  3. align 投影塌缩：model.embed(readout) 的逐维 std 谱、gauss_penalty、variance_loss，
     以及二者在塌缩点的梯度幅值（gauss 梯度 ∝4σ(σ²-1)→0；var 梯度 -1 恒定）——证明
     align_gauss≈0.99 处逃逸梯度消失（假设 2）。
  4. attn≡mean 验证（定理 5）：训练好的 attn query 权重熵 + 归一化后 attn-pool 与
     mean-pool 读出的余弦（纯幅度共模下应 ≈1）。

远端用法:
  cd /root/JEPA && PYTHONPATH=/root/JEPA .venv/bin/python dev/diag_rank_structure.py \\
    --checkpoint /root/autodl-tmp/jepa_autodl/runs/jepa_attn_ab.pt \\
    --manifest /root/autodl-tmp/jepa_autodl/data/autodl_manifest.json \\
    --batch-size 32 --device cuda
"""
import argparse
import json

import torch
import torch.nn.functional as F

from model import MJEPAConfig, MultimodalJEPA
from training.losses import token_rank_loss, gauss_penalty, variance_loss
from data_prepare.hf_datasets import mixture_iterator, real_batch_fn, LLaDATokenizer
from data_prepare.synthetic import CharTokenizer


def restore_tok(blob):
    meta = blob.get("tokenizer_meta") or {}
    if meta.get("type") == "llada":
        return LLaDATokenizer(meta["model"])
    if meta.get("type") == "char":
        return CharTokenizer.from_itos(meta["itos"])
    return None


def effective_rank(sv):
    """有效秩 = exp(H(p))，p_i = σ_i² / Σσ²。返回 (eff_rank, top2 比 σ1/σ2, 归一化谱)。"""
    p = (sv ** 2)
    p = p / p.sum().clamp_min(1e-12)
    p = p.clamp_min(1e-12)
    ent = -(p * p.log()).sum()
    return ent.exp().item(), (sv[0] / sv[1].clamp_min(1e-12)).item(), p


def rank1_fit_r2(zc):
    """对居中矩阵 Z [B, D] 拟合最佳 rank-1 外积 u vᵀ，报告 R² = 1 - ‖Z-uvᵀ‖²/‖Z‖²。
    共模下 R²≈1（Z 本身就是秩 1）。用 SVD 截断秩 1 即最佳逼近（Eckart–Young）。"""
    zf = zc.flatten(1).float()
    u, s, vh = torch.linalg.svd(zf, full_matrices=False)
    z1 = (u[:, :1] * s[:1]) @ vh[:1, :]
    ss_res = ((zf - z1) ** 2).sum()
    ss_tot = (zf ** 2).sum().clamp_min(1e-12)
    return (1.0 - ss_res / ss_tot).item(), s


def ipr_bxb(z):
    """与 losses.token_rank_loss 完全一致的 IPR（B×B 样本 Gram）。"""
    return token_rank_loss(z).item()


def bsub_ipr_stats(zf, sub, n_draws=2000, seed=0):
    """从 B 个样本里抽 n_draws 个 sub-样本子集（无放回），算每个的 IPR。
    返回 (mean, std, frac_gt_0p99)。B<2 时退化为 (1,0,1)。"""
    B = zf.size(0)
    if sub < 2 or sub > B:
        return 1.0, 0.0, 1.0
    g = torch.Generator(device=zf.device).manual_seed(seed)
    vals = []
    for _ in range(n_draws):
        idx = torch.randperm(B, generator=g, device=zf.device)[:sub]
        vals.append(ipr_bxb(zf[idx]))
    t = torch.tensor(vals, device=zf.device)
    return t.mean().item(), t.std().item(), (t > 0.99).float().mean().item()


def measure(model, img, txt, pad_id, label):
    model.eval()
    device = img.device
    with torch.no_grad():
        img_readout, img_tokens = model.image_online(img, rho_active=False)
        txt_readout, txt_tokens = model.text_online(txt, pad_id=pad_id, rho_active=False)
    B = img.size(0)
    d = img_tokens.size(-1)
    Nimg = img_tokens.size(1)
    Ntxt = txt_tokens.size(1)

    print(f"\n========== {label}  B={B}  N_img={Nimg} N_txt={Ntxt} d={d} ==========")

    # ── 1. token 共模 / 秩结构（图像）──────────────────────────────────────
    zf_img = img_tokens.reshape(B, -1).float()
    zc_img = zf_img - zf_img.mean(dim=0, keepdim=True)
    sv_img = torch.linalg.svdvals(zc_img)
    eff_img, ratio_img, p_img = effective_rank(sv_img)
    r2_img, _ = rank1_fit_r2(zc_img)
    print(f"\n[1] image token Z_c [B={B}, D={Nimg*d}] 秩结构：")
    print(f"    SVD  top-5 σ = {sv_img[:5].tolist()}")
    print(f"    有效秩 exp(H) = {eff_img:.3f}   σ1/σ2 = {ratio_img:.2f}   rank-1 拟合 R² = {r2_img:.5f}")
    print(f"    归一化谱 p 前5 = {[f'{x:.3f}' for x in p_img[:5].tolist()]}  "
          f"(共模 ⇒ p0≈1, 其余≈0)")

    # 文本
    zf_txt = txt_tokens.reshape(B, -1).float()
    zc_txt = zf_txt - zf_txt.mean(dim=0, keepdim=True)
    sv_txt = torch.linalg.svdvals(zc_txt)
    eff_txt, ratio_txt, p_txt = effective_rank(sv_txt)
    r2_txt, _ = rank1_fit_r2(zc_txt)
    print(f"\n[1] text token Z_c [B={B}, D={Ntxt*d}] 秩结构：")
    print(f"    SVD  top-5 σ = {sv_txt[:5].tolist()}")
    print(f"    有效秩 exp(H) = {eff_txt:.3f}   σ1/σ2 = {ratio_txt:.2f}   rank-1 拟合 R² = {r2_txt:.5f}")
    print(f"    归一化谱 p 前5 = {[f'{x:.3f}' for x in p_txt[:5].tolist()]}")

    # ── 2. B=2 vs B=32 样本 Gram IPR 退化（B 曲线）────────────────────────
    def curve(zf, name):
        truth = ipr_bxb(zf)
        print(f"\n[2] {name} 样本 Gram IPR 真值（B={B} 全批）= {truth:.5f}   "
              f"下界 1/B = {1.0/B:.4f}")
        print(f"    subsample 大小 → IPR mean ± std   [frac>0.99]   (2000 次无放回抽样)")
        for sub in [2, 3, 4, 6, 8, 12, 16, 24, 32]:
            if sub > B:
                continue
            m, s, f = bsub_ipr_stats(zf, sub, n_draws=2000)
            print(f"      B_eff={sub:2d}  →  {m:.4f} ± {s:.4f}    frac>0.99={f:.3f}"
                  + ("   ← 当前 fix 配置 (B=2,无 AC buffer)" if sub == 2 else "")
                  + ("   ← 加 AC buffer (grad_accum·B)" if sub == 6 and B >= 6 else ""))
        print(f"    → B=2 结构性钉 ~1（与真值无关）⇒ Fix2 在 B=2 退化、逃逸梯度是纯噪声；")
        print(f"      需 B_eff 足够大（加 AC buffer 把 grad_accum 窗口内样本拼进来）才能测到真值。")
    curve(zf_img, "image")
    curve(zf_txt, "text")

    # ── 3. align 投影塌缩 + gauss 梯度消失 ────────────────────────────────
    with torch.no_grad():
        rep_i = model.embed(img_readout)   # [B, d']
        rep_t = model.embed(txt_readout)
    std_i = rep_i.std(dim=0, unbiased=False)
    std_t = rep_t.std(dim=0, unbiased=False)
    gauss_i = gauss_penalty(rep_i).item()
    var_i = variance_loss(rep_i).item()
    print(f"\n[3] align 投影 model.embed(readout)  图像  维数 d'={rep_i.size(-1)}：")
    print(f"    per-dim σ: median={std_i.median():.4f}  min={std_i.min():.4f}  "
          f"frac(σ<0.01)={(std_i < 0.01).float().mean():.3f}  "
          f"frac(σ<0.05)={(std_i < 0.05).float().mean():.3f}")
    print(f"    gauss_penalty=(σ²-1)² 均值 = {gauss_i:.5f}   "
          f"variance_loss=relu(1-σ) 均值 = {var_i:.5f}")
    # 梯度幅值：对 rep 求 gauss / var 的梯度范数（单步 backward，小图）
    rep_g = model.embed(img_readout.detach()).clone().detach().requires_grad_(True)
    g = gauss_penalty(rep_g)
    g.backward()
    gauss_grad = rep_g.grad.norm().item()
    rep_g2 = model.embed(img_readout.detach()).clone().detach().requires_grad_(True)
    v = variance_loss(rep_g2)
    v.backward()
    var_grad = rep_g2.grad.norm().item()
    print(f"    梯度范数（在当前塌缩点）: ‖∇gauss‖={gauss_grad:.6f}   ‖∇var‖={var_grad:.6f}  "
          f"→ gauss/var = {gauss_grad/max(var_grad,1e-12):.4f}")
    print(f"    (gauss 梯度 ∝4σ(σ²-1)，σ≈0 时 →0；var 梯度 relu'(1-σ) 在 σ<1 处恒为 -1，不消失)")

    # ── 4. attn ≡ mean 验证（定理 5）──────────────────────────────────────
    img_enc = model.image_online
    if img_enc.attn_pool is not None:
        with torch.no_grad():
            q = img_enc.attn_pool.query          # [d]
            scale = img_enc.attn_pool.scale
            scores = (img_tokens.float() @ q) * scale   # [B, N]
            w = F.softmax(scores, dim=1)                # [B, N]
            ent = -(w * w.clamp_min(1e-12).log()).sum(-1).mean()
            attn_pool = (w.unsqueeze(-1) * img_tokens.float()).sum(1)
            mean_pool = img_tokens.float().mean(1)
            cos = F.cosine_similarity(F.normalize(attn_pool, dim=-1),
                                      F.normalize(mean_pool, dim=-1), dim=-1).mean()
        print(f"\n[4] image attn-pool（训练好的 query）：")
        print(f"    attn 权重熵（均匀熵上界 log N = {torch.tensor(float(Nimg)).log():.3f}）"
              f" = {ent.item():.3f}   query 范数 = {q.norm().item():.4f}")
        print(f"    归一化 attn-pool vs mean-pool 余弦 = {cos.item():.5f}  "
              f"(定理 5：纯幅度共模 → ≈1)")
    else:
        print(f"\n[4] ckpt readout_pool != attn，跳过 attn 验证。")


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
    cfg = MJEPAConfig(**blob["cfg"])
    tok = restore_tok(blob)
    model = MultimodalJEPA(cfg, blob["vocab_size"]).to(device)
    model.load_state_dict(blob["model"], strict=False)
    model.init_target_from_online()
    model.eval()
    print(f"loaded ckpt step={blob.get('step')}  readout_pool={cfg.readout_pool}  "
          f"dim={cfg.dim} depth={cfg.depth}")

    if args.manifest:
        manifest = json.load(open(args.manifest))
        gen = mixture_iterator(manifest["train"], tok, tok.pad_id, cfg.text_len,
                               cfg.image_size, seed=args.seed, shuffle_buffer=2000)
        batch_fn = real_batch_fn(gen, args.batch_size, device)
        img, txt = batch_fn()
        measure(model, img, txt, tok.pad_id, f"ckpt step={blob.get('step')} real")
    else:
        # 退化：用 synthetic（无 manifest 时），结构结论仍可看但非真实分布
        from data_prepare.synthetic import build_dataset, synthetic_batch_fn
        images, caption_ids, _, tok2 = build_dataset(
            args.batch_size * 2, cfg.image_size, cfg.text_len, seed=args.seed)
        batch_fn = synthetic_batch_fn(images, caption_ids, args.batch_size, device)
        img, txt = batch_fn()
        measure(model, img, txt, tok2.pad_id, f"ckpt step={blob.get('step')} synthetic")


if __name__ == "__main__":
    main()
