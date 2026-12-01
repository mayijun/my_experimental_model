#!/usr/bin/env python3
"""第八轮：EMA 作 σ 估计量（目标仍固定=1），绕开陈旧掩盖。

v_ema = α * batch_var(current, 带梯度) + (1-α) * v_ema.detach()
L = w * mean((v_ema - 1)^2)   # 目标固定 1（gauss 语义），估计量低噪声

与 P2 区别：P2 否定「目标=当前 σ EMA」（恒为 0）；这里 TARGET 固定=1，
EMA 只是估计量（降噪声），模型塌缩时 v_ema 跟着下降 → 损失触发，无掩盖。

对照：A 现状；E α=0.1 w=5；E α=0.05 w=10（梯度经 α 稀释，w 补偿）。
用法：
  cd /home/simon-ma/JEPA && PYTHONPATH=. .venv/bin/python dev/diag_ema_estimator.py
"""
import argparse
import copy

import torch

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


def train(model, imgs, caps, pad_id, sd_init, eval_img, eval_txt, cfg,
          alpha, w, n_steps, lr):
    model.load_state_dict(sd_init); model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    N = imgs.size(0); sigmas = []
    v_ema_i = v_ema_t = None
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
        if w > 0:
            v_cur_i = rep_i.var(dim=0, unbiased=False)
            v_cur_t = rep_t.var(dim=0, unbiased=False)
            if v_ema_i is None:
                v_ema_i = v_cur_i.detach(); v_ema_t = v_cur_t.detach()
            v_ema_i = alpha * v_cur_i + (1 - alpha) * v_ema_i.detach()
            v_ema_t = alpha * v_cur_t + (1 - alpha) * v_ema_t.detach()
            esc = esc + w * (((v_ema_i - 1.0) ** 2).mean() + ((v_ema_t - 1.0) ** 2).mean())
        loss = aw * align + esc
        if not torch.isfinite(loss):
            print(f"  [α={alpha} w={w}] step {step}: non-finite, abort"); break
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    sigmas.append(eval_stats(model, eval_img, eval_txt, pad_id))
    return sigmas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    cfg = build_config(preset="tiny", align_normalize=True)
    cfg.curriculum_enabled = False
    print(f"cfg: align_w={cfg.align_weight} warmup={cfg.align_warmup_steps}")

    model = MultimodalJEPA(cfg, 256)
    if hasattr(model, "init_target_from_online"):
        model.init_target_from_online()
    model.train()
    pool_imgs, pool_caps, _, tok = build_dataset(128, cfg.image_size, cfg.text_len, seed=args.seed)
    eval_img = pool_imgs[:16]; eval_txt = pool_caps[:16]
    sd_init = copy.deepcopy(model.state_dict())
    s0 = eval_stats(model, eval_img, eval_txt, tok.pad_id)
    print(f"\nfresh init eval σ={s0:.4f}")

    print(f"\n=== 从 scratch B=2, align warmup 开, {args.n_steps} 步 ===")
    print(f"  eval σ 每 25 步：")
    for alpha, w, label in [(0.0, 0.0, "A 现状"),
                            (0.1, 5.0, "E α=0.1 w=5"),
                            (0.05, 10.0, "E α=0.05 w=10"),
                            (0.2, 3.0, "E α=0.2 w=3")]:
        sig = train(model, pool_imgs, pool_caps, tok.pad_id, sd_init, eval_img, eval_txt,
                    cfg, alpha, w, args.n_steps, args.lr)
        print(f"  {label:16s}: {' '.join(f'{x:.3f}' for x in sig)}  end={sig[-1]:.3f}")

    print("\n筛选完成（dev 只读）。")


if __name__ == "__main__":
    main()
