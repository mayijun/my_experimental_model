#!/usr/bin/env python3
"""第七轮（核心机制验证）：align 空间协方差/方差匹配到冻结满秩目标。

根因：B=2 经验协方差秩 ≤2（≪d），逐维 var/gauss/cov 无法把能量铺到全部 d 维 →
幅度拉起来也会塌进低秩子空间（标量锚实验已证）。需固定满秩目标供匹配。

做法：
  1. 先 B=8 预训练一个模型到健康 σ~0.3 → 冻结为「锚模型」，在 B=64 大 batch 上算
     align 投影的逐维方差向量 v*（满秩、低噪声、固定）。
  2. 从 scratch 训新模型 B=2，损失加 var_match = mean(relu(v* − v_current))
     （只把低于目标的维往上推，非消失；v_current 用当前微批，无偏但噪声大，靠 SGD 平均）。
  3. 对照：A 现状、V +var_match、C +cov_match(匹配到冻结协方差)。

用法：
  cd /home/simon-ma/JEPA && PYTHONPATH=. .venv/bin/python dev/diag_frozen_covmatch.py
"""
import argparse
import copy

import torch
import torch.nn.functional as F

from model import MultimodalJEPA
from model.config import build_config
from training.losses import (alignment_loss, align_weight_schedule,
                             variance_loss, covariance_loss, gauss_penalty, uniformity_loss)
from data_prepare.synthetic import build_dataset


def eval_stats(model, eval_img, eval_txt, pad_id):
    model.eval()
    with torch.no_grad():
        ic, _ = model.image_online(eval_img, rho_active=False)
        tc, _ = model.text_online(eval_txt, rho_active=False, pad_id=pad_id)
        ri = model.embed(ic); rt = model.embed(tc)
    model.train()
    return 0.5 * (float(ri.std(0).mean()) + float(rt.std(0).mean()))


def frozen_stats(anchor_model, imgs, caps, pad_id):
    """在大 batch 上算冻结锚的 align 投影逐维方差向量 v* 与协方差 Σ*（detach，固定）。"""
    anchor_model.eval()
    with torch.no_grad():
        ic, _ = anchor_model.image_online(imgs, rho_active=False)
        tc, _ = anchor_model.text_online(caps, rho_active=False, pad_id=pad_id)
        ri = anchor_model.embed(ic); rt = anchor_model.embed(tc)
        reps = torch.cat([ri, rt], 0)
        v_star = reps.var(dim=0, unbiased=False)               # [d]
        rc = reps - reps.mean(0, keepdim=True)
        cov_star = (rc.t() @ rc) / max(reps.size(0) - 1, 1)    # [d,d]
    anchor_model.train()
    return v_star.detach(), cov_star.detach()


def var_match(rep, v_star):
    v_cur = rep.var(dim=0, unbiased=False)
    return F.relu(v_star - v_cur).mean()   # 只推低于目标的维，非消失


def cov_match(rep, cov_star):
    rc = rep - rep.mean(0, keepdim=True)
    cov_cur = (rc.t() @ rc) / max(rep.size(0) - 1, 1)
    off_star = cov_star - torch.diag(cov_star.diag())
    off_cur = cov_cur - torch.diag(cov_cur.diag())
    # 只在当前非零方向上匹配目标的去相关结构（Frobenius）；当前 B=2 秩≤2，但目标满秩提供方向
    return ((off_cur - off_star) ** 2).mean()


def train(model, imgs, caps, pad_id, sd_init, eval_img, eval_txt, cfg,
          kind, v_star, cov_star, w, n_steps, lr):
    model.load_state_dict(sd_init); model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    N = imgs.size(0); sigmas = []
    for step in range(n_steps):
        if step % 25 == 0:
            sigmas.append(eval_stats(model, eval_img, eval_txt, pad_id))
        idx = torch.randint(0, N, (2,))
        ib = imgs[idx]; tb = caps[idx]
        ic, _ = model.image_online(ib, rho_active=False)
        tc, _ = model.text_online(tb, rho_active=False, pad_id=pad_id)
        rep_i = model.embed(ic); rep_t = model.embed(tc)
        aw = align_weight_schedule(step, cfg)
        align = alignment_loss(model, ic, tc)
        esc = 0.5 * (cfg.align_var_weight * variance_loss(rep_i) + cfg.align_cov_weight * covariance_loss(rep_i)
                     + cfg.align_gauss_weight * gauss_penalty(rep_i) + cfg.uniformity_weight * uniformity_loss(rep_i, cfg.uniformity_temp)
                     + cfg.align_var_weight * variance_loss(rep_t) + cfg.align_cov_weight * covariance_loss(rep_t)
                     + cfg.align_gauss_weight * gauss_penalty(rep_t) + cfg.uniformity_weight * uniformity_loss(rep_t, cfg.uniformity_temp))
        if kind == "V":
            esc = esc + w * (var_match(rep_i, v_star) + var_match(rep_t, v_star))
        elif kind == "C":
            esc = esc + w * (cov_match(rep_i, cov_star) + cov_match(rep_t, cov_star))
        loss = aw * align + esc
        if not torch.isfinite(loss):
            print(f"  [{kind} w={w}] step {step}: non-finite, abort"); break
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    sigmas.append(eval_stats(model, eval_img, eval_txt, pad_id))
    return sigmas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-steps", type=int, default=300)
    ap.add_argument("--pre-steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    cfg = build_config(preset="tiny", align_normalize=True)
    cfg.curriculum_enabled = False

    anchor = MultimodalJEPA(cfg, 256)
    if hasattr(anchor, "init_target_from_online"):
        anchor.init_target_from_online()
    anchor.train()
    pool_imgs, pool_caps, _, tok = build_dataset(128, cfg.image_size, cfg.text_len, seed=args.seed)

    # B=8 预训练锚模型到健康态
    print(f"=== B=8 预训练锚模型 {args.pre_steps} 步 ===")
    opt = torch.optim.AdamW([p for p in anchor.parameters() if p.requires_grad], lr=args.lr)
    for i in range(args.pre_steps):
        idx = torch.randint(0, 128, (8,))
        ic, _ = anchor.image_online(pool_imgs[idx], rho_active=False)
        tc, _ = anchor.text_online(pool_caps[idx], rho_active=False, pad_id=tok.pad_id)
        ri = anchor.embed(ic); rt = anchor.embed(tc)
        loss = 0.5 * (variance_loss(ri) + variance_loss(rt) + gauss_penalty(ri) + gauss_penalty(rt))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    v_star, cov_star = frozen_stats(anchor, pool_imgs[:64], pool_caps[:64], tok.pad_id)
    print(f"  锚健康 σ={float(v_star.sqrt().mean()):.4f}, v* min={float(v_star.min()):.4f} max={float(v_star.max()):.4f}")

    # 新模型从 scratch
    model = MultimodalJEPA(cfg, 256)
    if hasattr(model, "init_target_from_online"):
        model.init_target_from_online()
    sd_init = copy.deepcopy(model.state_dict())
    eval_img = pool_imgs[:16]; eval_txt = pool_caps[:16]

    print(f"\n=== 从 scratch B=2, align warmup 开, {args.n_steps} 步（锚 σ≈{float(v_star.sqrt().mean()):.3f}）===")
    print(f"  eval σ 每 25 步：")
    for kind, w, label in [("A", 0.0, "A 现状"),
                           ("V", 0.5, "V +var_match w=0.5"),
                           ("V", 2.0, "V +var_match w=2.0"),
                           ("C", 0.1, "C +cov_match w=0.1")]:
        sig = train(model, pool_imgs, pool_caps, tok.pad_id, sd_init, eval_img, eval_txt,
                    cfg, kind, v_star, cov_star, w, args.n_steps, args.lr)
        print(f"  {label:20s}: {' '.join(f'{x:.3f}' for x in sig)}  end={sig[-1]:.3f}")

    print("\n筛选完成（dev 只读）。")


if __name__ == "__main__":
    main()
