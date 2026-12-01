#!/usr/bin/env python3
"""第四轮筛选：冻结参考集（frozen reference bank）方案。

R = fresh init 模型在 32 个样本上的 embed 投影，detach、永不更新。
把 so_terms 的统计量算在 concat([rep, R]) 上 → B_eff=B+K 低噪声；
R 的健康分布充当固定目标与方向负样本（P2 只禁「自适应=当前EMA」，固定参考集合法）。

候选（从 scratch，B=2，align warmup 开，250 步）：
  A  baseline       现状（仅当前微批统计）
  I  frozen_ref     so_terms([rep, R]) 管统计量 + 少量 xmodal 管跨模态方向
  I2 frozen_ref     同上 + 去掉 xmodal（隔离 xmodal 贡献）
  J  frozen_ref     so_terms([rep,R]) + 标量锚(R 的 mean‖·‖²) + xmodal（最全）

用法：
  cd /home/simon-ma/JEPA && PYTHONPATH=. .venv/bin/python dev/diag_escape_frozenref.py
"""
import argparse
import copy

import torch
import torch.nn.functional as F

from model import MultimodalJEPA
from model.config import build_config
from training.losses import alignment_loss, align_weight_schedule
from data_prepare.synthetic import build_dataset


def gauss(z):
    std = z.reshape(-1, z.size(-1)).std(dim=0, unbiased=False)
    return ((std ** 2 - 1.0) ** 2).mean()


def var_loss(z):
    std = z.reshape(-1, z.size(-1)).std(dim=0, unbiased=False)
    return F.relu(1.0 - std).mean()


def cov_loss(z):
    z = z - z.mean(dim=0, keepdim=True)
    cov = (z.t() @ z) / max(z.size(0) - 1, 1)
    off = cov - torch.diag(cov.diag())
    return (off ** 2).sum() / cov.size(0)


def unif(z, t=2.0):
    zn = F.normalize(z, dim=-1); sq = zn @ zn.t()
    B = z.size(0); mask = ~torch.eye(B, dtype=bool, device=z.device)
    if B < 2 or not mask.any():
        return torch.zeros((), device=z.device)
    return torch.log(torch.exp(-t * (1.0 - sq[mask])).sum() + 1e-12)


def so_terms(rep, cfg):
    return (cfg.align_gauss_weight * gauss(rep) + cfg.align_var_weight * var_loss(rep)
            + cfg.align_cov_weight * cov_loss(rep) + cfg.uniformity_weight * unif(rep))


def xmodal_contrast(rep_i, rep_t, temp=0.1):
    B = rep_i.size(0)
    if B < 2:
        return torch.zeros((), device=rep_i.device)
    zi = F.normalize(rep_i, dim=-1); zt = F.normalize(rep_t, dim=-1)
    logits = (zi @ zt.t()) / temp
    labels = torch.arange(B, device=rep_i.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def eval_stats(model, eval_img, eval_txt, pad_id):
    model.eval()
    with torch.no_grad():
        ic, _ = model.image_online(eval_img, rho_active=False)
        tc, _ = model.text_online(eval_txt, rho_active=False, pad_id=pad_id)
        ri = model.embed(ic); rt = model.embed(tc)
    model.train()
    return 0.5 * (float(ri.std(0).mean()) + float(rt.std(0).mean()))


def train_cand(model, imgs, caps, pad_id, sd_init, eval_img, eval_txt, cfg,
               kind, ref_i, ref_t, target_n2, n_steps, lr, xw=0.15):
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
        esc = torch.zeros((), device=ib.device)
        if kind == "A":
            esc = esc + 0.5 * (so_terms(rep_i, cfg) + so_terms(rep_t, cfg))
        else:  # I / I2 / J
            pi = torch.cat([rep_i, ref_i], 0); pt = torch.cat([rep_t, ref_t], 0)
            esc = esc + 0.5 * (so_terms(pi, cfg) + so_terms(pt, cfg))
        if kind in ("I", "J"):
            esc = esc + xw * xmodal_contrast(rep_i, rep_t)
        if kind == "J":
            cur_n2 = 0.5 * ((rep_i ** 2).mean() + (rep_t ** 2).mean())
            esc = esc + (cur_n2 - target_n2) ** 2
        loss = aw * align + esc
        if not torch.isfinite(loss):
            print(f"  [{kind}] step {step}: non-finite, abort"); break
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    sigmas.append(eval_stats(model, eval_img, eval_txt, pad_id))
    return sigmas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-steps", type=int, default=250)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--xw", type=float, default=0.15)
    ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    cfg = build_config(preset="tiny", align_normalize=True)
    cfg.curriculum_enabled = False
    print(f"cfg: align_normalize={cfg.align_normalize} align_w={cfg.align_weight} "
          f"warmup={cfg.align_warmup_steps} gauss_w={cfg.align_gauss_weight} var_w={cfg.align_var_weight}")

    model = MultimodalJEPA(cfg, 256)
    if hasattr(model, "init_target_from_online"):
        model.init_target_from_online()
    model.train()

    pool_imgs, pool_caps, _, tok = build_dataset(128, cfg.image_size, cfg.text_len, seed=args.seed)
    eval_img = pool_imgs[:16]; eval_txt = pool_caps[:16]

    # 冻结参考集：fresh init 在 K 个样本上的 embed，detach
    model.eval()
    with torch.no_grad():
        ref_img = pool_imgs[:args.K]; ref_txt = pool_caps[:args.K]
        ric, _ = model.image_online(ref_img, rho_active=False)
        rtc, _ = model.text_online(ref_txt, rho_active=False, pad_id=tok.pad_id)
        ref_i = model.embed(ric).detach(); ref_t = model.embed(rtc).detach()
        target_n2 = float(0.5 * ((ref_i ** 2).mean() + (ref_t ** 2).mean()))
    model.train()
    sd_init = copy.deepcopy(model.state_dict())
    s0 = eval_stats(model, eval_img, eval_txt, tok.pad_id)
    print(f"\nfresh init eval σ={s0:.4f}, ref_i σ={float(ref_i.std(0).mean()):.4f}, "
          f"target mean‖·‖²={target_n2:.4f}, K={args.K}")

    print(f"\n=== 从 scratch 训练，B=2，align warmup 开，{args.n_steps} 步 ===")
    print(f"  eval σ 每 25 步（目标天花板 ~0.35 = B=8 水平）：")

    tA = train_cand(model, pool_imgs, pool_caps, tok.pad_id, sd_init, eval_img, eval_txt,
                    cfg, "A", ref_i, ref_t, target_n2, args.n_steps, args.lr, xw=args.xw)
    print(f"  A baseline        : {' '.join(f'{x:.3f}' for x in tA)}  (end={tA[-1]:.3f})")

    tI = train_cand(model, pool_imgs, pool_caps, tok.pad_id, sd_init, eval_img, eval_txt,
                    cfg, "I", ref_i, ref_t, target_n2, args.n_steps, args.lr, xw=args.xw)
    print(f"  I frozen_ref+xmod : {' '.join(f'{x:.3f}' for x in tI)}  (end={tI[-1]:.3f})")

    tI2 = train_cand(model, pool_imgs, pool_caps, tok.pad_id, sd_init, eval_img, eval_txt,
                     cfg, "I2", ref_i, ref_t, target_n2, args.n_steps, args.lr, xw=args.xw)
    print(f"  I2 frozen_ref only: {' '.join(f'{x:.3f}' for x in tI2)}  (end={tI2[-1]:.3f})")

    tJ = train_cand(model, pool_imgs, pool_caps, tok.pad_id, sd_init, eval_img, eval_txt,
                    cfg, "J", ref_i, ref_t, target_n2, args.n_steps, args.lr, xw=args.xw)
    print(f"  J ref+anchor+xmod : {' '.join(f'{x:.3f}' for x in tJ)}  (end={tJ[-1]:.3f})")

    print("\n筛选完成（dev 只读）。")


if __name__ == "__main__":
    main()
