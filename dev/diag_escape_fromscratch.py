#!/usr/bin/env python3
"""第三轮筛选：从 scratch 真实训练（B=2，align warmup 开），测试标量幅度锚方案。

核心思想：现有 gauss/var 依赖逐维 batch σ 估计，B=2 每维噪声 O(1)，逃逸梯度方向被淹。
标量幅度锚把 mean_batch‖rep‖² 锚到冻结初始化的健康值——梯度在 B·d 上聚合，噪声降 d 倍，
且二次型非消失。配 xmodal 管方向（标量锚管不了方向塌缩）。

候选（都从 fresh init 训练，B=2，align_w 按 500 步 warmup）：
  A  baseline       现状：逐维 gauss/var/cov/unif
  G  scalar_anchor  标量幅度锚（冻结目标）+ xmodal 方向
  H  A + G          逐维正则（收敛到 σ=1）+ 标量锚（早期逃逸）+ xmodal

用法：
  cd /home/simon-ma/JEPA && PYTHONPATH=. .venv/bin/python dev/diag_escape_fromscratch.py
"""
import argparse
import copy
from collections import deque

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


def scalar_anchor(rep, target_norm2, w=1.0):
    """标量幅度锚：mean‖rep‖² 偏离冻结目标 ⇒ 二次惩罚（B·d 聚合，低噪声，非消失）。"""
    cur = (rep ** 2).mean()
    return w * (cur - target_norm2) ** 2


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


def train_candidate(model, imgs, caps, pad_id, sd_init, eval_img, eval_txt, cfg,
                    kind, target_norm2, n_steps, lr, xw=0.2, saw=1.0):
    model.load_state_dict(sd_init); model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    N = imgs.size(0); sigmas = []
    for step in range(n_steps):
        if step % 25 == 0:
            s, n2 = eval_stats(model, eval_img, eval_txt, pad_id)
            sigmas.append(s)
        idx = torch.randint(0, N, (2,))
        ib = imgs[idx]; tb = caps[idx]
        ic, _ = model.image_online(ib, rho_active=False)
        tc, _ = model.text_online(tb, rho_active=False, pad_id=pad_id)
        rep_i = model.embed(ic); rep_t = model.embed(tc)
        aw = align_weight_schedule(step, cfg)
        align = alignment_loss(model, ic, tc)
        esc = torch.zeros((), device=ib.device)
        if kind in ("A", "H"):
            esc = esc + 0.5 * (so_terms(rep_i, cfg) + so_terms(rep_t, cfg))
        if kind in ("G", "H"):
            esc = esc + saw * (scalar_anchor(rep_i, target_norm2) + scalar_anchor(rep_t, target_norm2))
        if kind in ("G", "H"):
            esc = esc + xw * xmodal_contrast(rep_i, rep_t)
        loss = aw * align + esc
        if not torch.isfinite(loss):
            print(f"  [{kind}] step {step}: non-finite, abort"); break
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    s, n2 = eval_stats(model, eval_img, eval_txt, pad_id); sigmas.append(s)
    return sigmas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-steps", type=int, default=250)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--xw", type=float, default=0.2)
    ap.add_argument("--saw", type=float, default=1.0, help="scalar anchor weight")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    cfg = build_config(preset="tiny", align_normalize=True)
    cfg.curriculum_enabled = False  # 探针隔离课程阶段变量，不影响逃逸机制结论
    print(f"cfg: align_normalize={cfg.align_normalize} align_w={cfg.align_weight} "
          f"warmup={cfg.align_warmup_steps} gauss_w={cfg.align_gauss_weight} "
          f"var_w={cfg.align_var_weight} cov_w={cfg.align_cov_weight} unif_w={cfg.uniformity_weight}")

    model = MultimodalJEPA(cfg, 256)
    if hasattr(model, "init_target_from_online"):
        model.init_target_from_online()
    model.train()

    pool_imgs, pool_caps, _, tok = build_dataset(128, cfg.image_size, cfg.text_len, seed=args.seed)
    eval_img = pool_imgs[:16]; eval_txt = pool_caps[:16]

    # 冻结健康目标：fresh init 大 batch 上的 mean‖embed‖²（不训练，自然健康幅度）
    model.eval()
    with torch.no_grad():
        ic, _ = model.image_online(eval_img, rho_active=False)
        target_norm2 = float((model.embed(ic) ** 2).mean())
    model.train()
    sd_init = copy.deepcopy(model.state_dict())
    s_init, n2_init = eval_stats(model, eval_img, eval_txt, tok.pad_id)
    print(f"\nfresh init: eval σ={s_init:.4f}, target mean‖rep‖²={target_norm2:.4f} (n2={n2_init:.4f})")

    print(f"\n=== 从 scratch 训练，B=2，align warmup 开，{args.n_steps} 步 ===")
    print(f"  eval σ 每 25 步：")

    tA = train_candidate(model, pool_imgs, pool_caps, tok.pad_id, sd_init, eval_img, eval_txt,
                         cfg, "A", target_norm2, args.n_steps, args.lr)
    print(f"  A baseline           : {' '.join(f'{x:.3f}' for x in tA)}  (end={tA[-1]:.3f})")

    tG = train_candidate(model, pool_imgs, pool_caps, tok.pad_id, sd_init, eval_img, eval_txt,
                         cfg, "G", target_norm2, args.n_steps, args.lr, xw=args.xw, saw=args.saw)
    print(f"  G scalar_anchor+xmod : {' '.join(f'{x:.3f}' for x in tG)}  (end={tG[-1]:.3f})")

    tH = train_candidate(model, pool_imgs, pool_caps, tok.pad_id, sd_init, eval_img, eval_txt,
                         cfg, "H", target_norm2, args.n_steps, args.lr, xw=args.xw, saw=args.saw)
    print(f"  H A+scalar+xmod      : {' '.join(f'{x:.3f}' for x in tH)}  (end={tH[-1]:.3f})")

    print("\n筛选完成（dev 只读）。")


if __name__ == "__main__":
    main()
