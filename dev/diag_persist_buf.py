#!/usr/bin/env python3
"""第五轮（决定性）：持久环形 AC buffer vs 现状，真实 combined 训练从 scratch，B=2。

现状：AC buffer 每 optimizer step 重置 → B_eff = grad_accum*B（3b 为 6）。
候选 P：buffer 持久化（maxlen=K，跨 step 不清空）→ B_eff ≈ K*B（K=16 → 34）。
  只改缓冲生命周期，损失项/权重完全不变 → 最小改动、向后兼容（K=1 ⇒ 现状）。

同时测 P2（K=32）看 B_eff 加大的收益曲线，以及 warm（先 B=8 预热 30 步建立健康缓冲）。

用法：
  cd /home/simon-ma/JEPA && PYTHONPATH=. .venv/bin/python dev/diag_persist_buf.py
"""
import argparse
import copy
from collections import deque

import torch
import torch.nn.functional as F

from model import MultimodalJEPA
from model.config import build_config
from training.losses import (alignment_loss, align_weight_schedule,
                             variance_loss, covariance_loss, gauss_penalty, uniformity_loss)
from data_prepare.synthetic import build_dataset


def so_terms_prod(pool, cfg):
    return (cfg.align_var_weight * variance_loss(pool)
            + cfg.align_cov_weight * covariance_loss(pool)
            + cfg.align_gauss_weight * gauss_penalty(pool)
            + cfg.uniformity_weight * uniformity_loss(pool, cfg.uniformity_temp))


def eval_stats(model, eval_img, eval_txt, pad_id):
    model.eval()
    with torch.no_grad():
        ic, _ = model.image_online(eval_img, rho_active=False)
        tc, _ = model.text_online(eval_txt, rho_active=False, pad_id=pad_id)
        ri = model.embed(ic); rt = model.embed(tc)
    model.train()
    return 0.5 * (float(ri.std(0).mean()) + float(rt.std(0).mean()))


def train(model, imgs, caps, pad_id, sd_init, eval_img, eval_txt, cfg,
          buf_policy, K, n_steps, lr, warm_steps=0, warm_bs=8):
    """buf_policy: 'reset_step' (现状, 这里每 microbatch 重置模拟 B_eff=B) 或 'persist'."""
    model.load_state_dict(sd_init); model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    N = imgs.size(0); sigmas = []
    bi = deque(maxlen=K) if buf_policy == "persist" else None
    bt = deque(maxlen=K) if buf_policy == "persist" else None
    for step in range(n_steps):
        if step % 25 == 0:
            sigmas.append(eval_stats(model, eval_img, eval_txt, pad_id))
        bs = warm_bs if step < warm_steps else 2
        idx = torch.randint(0, N, (bs,))
        ib = imgs[idx]; tb = caps[idx]
        ic, _ = model.image_online(ib, rho_active=False)
        tc, _ = model.text_online(tb, rho_active=False, pad_id=pad_id)
        rep_i = model.embed(ic); rep_t = model.embed(tc)
        aw = align_weight_schedule(step, cfg)
        align = alignment_loss(model, ic, tc)
        if buf_policy == "persist":
            pi = torch.cat([*bi, rep_i], 0) if bi else rep_i
            pt = torch.cat([*bt, rep_t], 0) if bt else rep_t
            esc = 0.5 * (so_terms_prod(pi, cfg) + so_terms_prod(pt, cfg))
            bi.append(rep_i.detach()); bt.append(rep_t.detach())
        else:
            esc = 0.5 * (so_terms_prod(rep_i, cfg) + so_terms_prod(rep_t, cfg))
        loss = aw * align + esc
        if not torch.isfinite(loss):
            print(f"  [{buf_policy} K={K}] step {step}: non-finite, abort"); break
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
    print(f"cfg: align_normalize={cfg.align_normalize} align_w={cfg.align_weight} "
          f"warmup={cfg.align_warmup_steps} var_w={cfg.align_var_weight} "
          f"gauss_w={cfg.align_gauss_weight} cov_w={cfg.align_cov_weight} unif_w={cfg.uniformity_weight}")

    model = MultimodalJEPA(cfg, 256)
    if hasattr(model, "init_target_from_online"):
        model.init_target_from_online()
    model.train()

    pool_imgs, pool_caps, _, tok = build_dataset(128, cfg.image_size, cfg.text_len, seed=args.seed)
    eval_img = pool_imgs[:16]; eval_txt = pool_caps[:16]
    sd_init = copy.deepcopy(model.state_dict())
    s0 = eval_stats(model, eval_img, eval_txt, tok.pad_id)
    print(f"\nfresh init eval σ={s0:.4f}")

    print(f"\n=== 从 scratch 训练 B=2，align warmup 开，{args.n_steps} 步 ===")
    print(f"  eval σ 每 25 步（目标 ~0.35 = B=8 健康水平；现状 3b 卡 ~0.10）：")

    tA = train(model, pool_imgs, pool_caps, tok.pad_id, sd_init, eval_img, eval_txt, cfg,
               "reset_step", 1, args.n_steps, args.lr)
    print(f"  A 现状(B_eff=2)        : {' '.join(f'{x:.3f}' for x in tA)}  end={tA[-1]:.3f}")

    tP = train(model, pool_imgs, pool_caps, tok.pad_id, sd_init, eval_img, eval_txt, cfg,
               "persist", 16, args.n_steps, args.lr)
    print(f"  P 持久buf K=16(B_eff~34): {' '.join(f'{x:.3f}' for x in tP)}  end={tP[-1]:.3f}")

    tP2 = train(model, pool_imgs, pool_caps, tok.pad_id, sd_init, eval_img, eval_txt, cfg,
                "persist", 32, args.n_steps, args.lr)
    print(f"  P2持久buf K=32(B_eff~66): {' '.join(f'{x:.3f}' for x in tP2)}  end={tP2[-1]:.3f}")

    tW = train(model, pool_imgs, pool_caps, tok.pad_id, sd_init, eval_img, eval_txt, cfg,
               "persist", 16, args.n_steps, args.lr, warm_steps=30, warm_bs=8)
    print(f"  W 持久buf+前30步B=8预热 : {' '.join(f'{x:.3f}' for x in tW)}  end={tW[-1]:.3f}")

    print("\n筛选完成（dev 只读）。")


if __name__ == "__main__":
    main()
