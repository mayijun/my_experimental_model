#!/usr/bin/env python3
"""第二轮筛选：真实 combined 训练（align + escape 变体），B=2，200 步。

对比哪种逃逸方案能在 align 下压力下仍把 σ 维持在健康水平（打破 B=2 stall）。

候选：
  A  baseline   现状（瞬时 batch 二阶统计 + unif）
  D  kbuffer+xmodal  K-step buffer 扩 B_eff + 跨模态对比推开
  E  anchor+xmodal  幅度锚定到冻结 f₀ 初始化方差（固定目标，无陈旧）+ 跨模态对比
  F  anchor+kbuf+xmodal  三者全

用法：
  cd /home/simon-ma/JEPA && PYTHONPATH=. .venv/bin/python dev/diag_escape_full.py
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
    zn = F.normalize(z, dim=-1)
    sq = zn @ zn.t()
    B = z.size(0)
    mask = ~torch.eye(B, dtype=bool, device=z.device)
    if B < 2 or not mask.any():
        return torch.zeros((), device=z.device)
    return torch.log(torch.exp(-t * (1.0 - sq[mask])).sum() + 1e-12)


def xmodal_contrast(rep_i, rep_t, temp=0.1):
    B = rep_i.size(0)
    if B < 2:
        return torch.zeros((), device=rep_i.device)
    zi = F.normalize(rep_i, dim=-1); zt = F.normalize(rep_t, dim=-1)
    logits = (zi @ zt.t()) / temp
    labels = torch.arange(B, device=rep_i.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def so_terms(rep, cfg):
    return (cfg.align_gauss_weight * gauss(rep) + cfg.align_var_weight * var_loss(rep)
            + cfg.align_cov_weight * cov_loss(rep) + cfg.uniformity_weight * unif(rep))


def escape_baseline(rep_i, rep_t, cfg):
    return 0.5 * (so_terms(rep_i, cfg) + so_terms(rep_t, cfg))


def escape_kbuffer(rep_i, rep_t, cfg, bufs, K):
    bi, bt = bufs
    pi = torch.cat([*bi, rep_i], 0) if bi else rep_i
    pt = torch.cat([*bt, rep_t], 0) if bt else rep_t
    l = 0.5 * (so_terms(pi, cfg) + so_terms(pt, cfg))
    bi.append(rep_i.detach()); bt.append(rep_t.detach())
    return l


def anchor_var(rep, anchor_std, w=0.5):
    """E: 逐维 hinge——在线 std 低于冻结锚点 std 时惩罚（固定目标，梯度 -1 不消失）。"""
    std = rep.reshape(-1, rep.size(-1)).std(dim=0, unbiased=False)
    return w * F.relu(anchor_std - std).mean()


def eval_stats(model, eval_img, eval_txt, pad_id):
    model.eval()
    with torch.no_grad():
        ic, _ = model.image_online(eval_img, rho_active=False)
        tc, _ = model.text_online(eval_txt, rho_active=False, pad_id=pad_id)
        ri = model.embed(ic); rt = model.embed(tc)
    model.train()
    s = 0.5 * (float(ri.std(0).mean()) + float(rt.std(0).mean()))
    return s


def run_full(model, imgs, caps, pad_id, sd_base, eval_img, eval_txt, cfg, escape_fn,
             n_steps, lr, label, anchor_std=None, xw=0.3):
    model.load_state_dict(sd_base); model.train()
    # 冻结锚点方差（E/F 用）：从 sd_base 对应的模型状态，在大 batch 上算一次，固定
    bufs = (deque(maxlen=32), deque(maxlen=32)) if 'kbuf' in label else None
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    N = imgs.size(0); sigmas = []
    for step in range(n_steps):
        if step % 20 == 0:
            sigmas.append(eval_stats(model, eval_img, eval_txt, pad_id))
        idx = torch.randint(0, N, (2,))
        ib = imgs[idx]; tb = caps[idx]
        ic, _ = model.image_online(ib, rho_active=False)
        tc, _ = model.text_online(tb, rho_active=False, pad_id=pad_id)
        rep_i = model.embed(ic); rep_t = model.embed(tc)
        aw = align_weight_schedule(step, cfg) if cfg.curriculum_enabled else cfg.align_weight
        align = alignment_loss(model, ic, tc)
        if bufs is not None:
            esc = escape_fn(rep_i, rep_t, cfg, bufs, 32)
        elif anchor_std is not None:
            esc = escape_baseline(rep_i, rep_t, cfg) + 0.5 * (anchor_var(rep_i, anchor_std) + anchor_var(rep_t, anchor_std))
        else:
            esc = escape_baseline(rep_i, rep_t, cfg)
        if 'xmodal' in label:
            esc = esc + xw * xmodal_contrast(rep_i, rep_t)
        loss = aw * align + esc
        if not torch.isfinite(loss):
            print(f"  [{label}] step {step}: non-finite, abort"); break
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    sigmas.append(eval_stats(model, eval_img, eval_txt, pad_id))
    return sigmas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre-steps", type=int, default=100)
    ap.add_argument("--n-steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--xw", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    cfg = build_config(preset="tiny", align_normalize=True)
    # 探针里关闭课程门控以便 align_w 恒定（隔离变量）；真实训练门控不影响逃逸机制结论
    cfg.curriculum_enabled = False
    cfg.align_warmup_steps = 0
    print(f"cfg: align_normalize={cfg.align_normalize} align_w={cfg.align_weight} "
          f"curriculum={cfg.curriculum_enabled}")

    model = MultimodalJEPA(cfg, 256)
    if hasattr(model, "init_target_from_online"):
        model.init_target_from_online()
    model.train()

    pool_imgs, pool_caps, _, tok = build_dataset(128, cfg.image_size, cfg.text_len, seed=args.seed)
    eval_img = pool_imgs[:16]; eval_txt = pool_caps[:16]

    # B=8 预训练到健康状态作为共同起点
    print(f"\n=== B=8 预训练 {args.pre_steps} 步（共同健康起点）===")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    for i in range(args.pre_steps):
        idx = torch.randint(0, 128, (8,))
        ic, _ = model.image_online(pool_imgs[idx], rho_active=False)
        tc, _ = model.text_online(pool_caps[idx], rho_active=False, pad_id=tok.pad_id)
        ri = model.embed(ic); rt = model.embed(tc)
        loss = escape_baseline(ri, rt, cfg) + cfg.align_weight * alignment_loss(model, ic, tc)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    s0 = eval_stats(model, eval_img, eval_txt, tok.pad_id)
    sd_base = copy.deepcopy(model.state_dict())
    # 冻结锚点方差：从健康起点大 batch 算一次
    model.eval()
    with torch.no_grad():
        ic, _ = model.image_online(eval_img, rho_active=False)
        anchor_std = model.embed(ic).std(0)
    model.train()
    print(f"  起点 eval σ={s0:.4f}, 锚点 avg std={float(anchor_std.mean()):.4f}")

    print(f"\n=== 真实 combined 训练（align+escape），B=2，{args.n_steps} 步，从 σ={s0:.3f} 出发 ===")
    print(f"  eval σ 每 20 步：")

    tA = run_full(model, pool_imgs, pool_caps, tok.pad_id, sd_base, eval_img, eval_txt, cfg,
                  None, args.n_steps, args.lr, "A_baseline", xw=args.xw)
    print(f"  A baseline      : {' '.join(f'{x:.3f}' for x in tA)}  (end={tA[-1]:.3f})")

    tD = run_full(model, pool_imgs, pool_caps, tok.pad_id, sd_base, eval_img, eval_txt, cfg,
                  escape_kbuffer, args.n_steps, args.lr, "D_kbuf_xmodal", xw=args.xw)
    print(f"  D kbuf+xmodal   : {' '.join(f'{x:.3f}' for x in tD)}  (end={tD[-1]:.3f})")

    tE = run_full(model, pool_imgs, pool_caps, tok.pad_id, sd_base, eval_img, eval_txt, cfg,
                  None, args.n_steps, args.lr, "E_anchor_xmodal", anchor_std=anchor_std, xw=args.xw)
    print(f"  E anchor+xmodal : {' '.join(f'{x:.3f}' for x in tE)}  (end={tE[-1]:.3f})")

    print("\n筛选完成（dev 只读）。")


if __name__ == "__main__":
    main()
