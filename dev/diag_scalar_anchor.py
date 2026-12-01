#!/usr/bin/env python3
"""第六轮（最终候选）：标量幅度锚（B·d 聚合，低噪声，非消失）+ 现有 uniformity 管方向。

假设：B=2 卡死是因为逐维 σ 估计噪声 O(1)，逃逸梯度方向被淹（align_var 虽梯度−1 但估计
本身在抖，AdamW 下有效上推力弱）。标量 mean(rep²) 在 B·d 元素上聚合 → 噪声降 d 倍，
二次型 (mean(rep²)−1)² 梯度非消失 → 提供可靠幅度上推。方向由现有 align_unif（两两，
B=2 非退化）保证。两者都不需要逐维 σ 估计。

候选（从 scratch B=2，align warmup 开，300 步；损失=现状各项 + 可选标量锚）：
  A   现状（var/gauss/cov/unif）
  S1  现状 + scalar_anchor w=0.3
  S2  现状 + scalar_anchor w=1.0
  S3  现状 + scalar_anchor w=3.0
目标标量 = 1.0（与 gauss 的 σ²=1 一致，各向同性单位方差）。

用法：
  cd /home/simon-ma/JEPA && PYTHONPATH=. .venv/bin/python dev/diag_scalar_anchor.py
"""
import argparse
import copy

import torch

from model import MultimodalJEPA
from model.config import build_config
from training.losses import (alignment_loss, align_weight_schedule,
                             variance_loss, covariance_loss, gauss_penalty, uniformity_loss)
from data_prepare.synthetic import build_dataset


def scalar_anchor(rep, target=1.0, w=1.0):
    cur = (rep ** 2).mean()
    return w * (cur - target) ** 2


def eval_stats(model, eval_img, eval_txt, pad_id):
    model.eval()
    with torch.no_grad():
        ic, _ = model.image_online(eval_img, rho_active=False)
        tc, _ = model.text_online(eval_txt, rho_active=False, pad_id=pad_id)
        ri = model.embed(ic); rt = model.embed(tc)
    model.train()
    s = 0.5 * (float(ri.std(0).mean()) + float(rt.std(0).mean()))
    n2 = 0.5 * (float((ri ** 2).mean()) + float((rt ** 2).mean()))
    return s, n2


def train(model, imgs, caps, pad_id, sd_init, eval_img, eval_txt, cfg,
          saw, n_steps, lr):
    model.load_state_dict(sd_init); model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    N = imgs.size(0); sigmas = []; n2s = []
    for step in range(n_steps):
        if step % 25 == 0:
            s, n2 = eval_stats(model, eval_img, eval_txt, pad_id); sigmas.append(s); n2s.append(n2)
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
        if saw > 0:
            esc = esc + scalar_anchor(rep_i, 1.0, saw) + scalar_anchor(rep_t, 1.0, saw)
        loss = aw * align + esc
        if not torch.isfinite(loss):
            print(f"  [saw={saw}] step {step}: non-finite, abort"); break
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    s, n2 = eval_stats(model, eval_img, eval_txt, pad_id); sigmas.append(s); n2s.append(n2)
    return sigmas, n2s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    cfg = build_config(preset="tiny", align_normalize=True)
    cfg.curriculum_enabled = False
    print(f"cfg: align_normalize={cfg.align_normalize} align_w={cfg.align_weight} "
          f"warmup={cfg.align_warmup_steps} var_w={cfg.align_var_weight} gauss_w={cfg.align_gauss_weight}")

    model = MultimodalJEPA(cfg, 256)
    if hasattr(model, "init_target_from_online"):
        model.init_target_from_online()
    model.train()
    pool_imgs, pool_caps, _, tok = build_dataset(128, cfg.image_size, cfg.text_len, seed=args.seed)
    eval_img = pool_imgs[:16]; eval_txt = pool_caps[:16]
    sd_init = copy.deepcopy(model.state_dict())
    s0, n2_0 = eval_stats(model, eval_img, eval_txt, tok.pad_id)
    print(f"\nfresh init: eval σ={s0:.4f}, mean(rep²)={n2_0:.4f} (target=1.0)")

    print(f"\n=== 从 scratch B=2, align warmup 开, {args.n_steps} 步 ===")
    print(f"  (eval σ 每 25 步；现状 3b 卡 σ≈0.10, B=8 健康≈0.35)")
    for saw, label in [(0.0, "A 现状"), (0.3, "S1 +scalar w=0.3"),
                       (1.0, "S2 +scalar w=1.0"), (3.0, "S3 +scalar w=3.0")]:
        sig, n2 = train(model, pool_imgs, pool_caps, tok.pad_id, sd_init, eval_img, eval_txt,
                        cfg, saw, args.n_steps, args.lr)
        print(f"  {label:18s}: σ {' '.join(f'{x:.3f}' for x in sig)}  endσ={sig[-1]:.3f} | mean(rep²) end={n2[-1]:.3f}")

    print("\n筛选完成（dev 只读）。")


if __name__ == "__main__":
    main()
