#!/usr/bin/env python3
"""小 batch 逃逸方案筛选探针（dev 只读，不改生产代码）。

问题：B=2 下瞬时 batch 统计的逃逸梯度被噪声淹没，σ 拉不起来。
筛选候选逃逸损失，从 σ≈0.1（模拟 3b 卡死工况）出发，B=2 多样化数据，
只反传逃逸项（隔离 align 干扰），训 80 步，看 σ 能否被拉起、拉到多高。

候选：
  A baseline   瞬时 batch 统计 gauss+var+cov+unif（现状）
  B kbuffer    最近 K 个 detach 投影 + 当前带梯度拼接（B_eff=K·B，梯度全幅）
  C xmodal     跨模态对比推开（B=2 非退化负样本）
  D B+C        组合

评估读数用固定 B=16 的 eval batch（避免 B=2 训练噪声污染观测）。

用法：
  cd /home/simon-ma/JEPA && PYTHONPATH=. .venv/bin/python dev/diag_escape_b2.py
"""
import argparse
import copy
from collections import deque

import torch
import torch.nn.functional as F

from model import MultimodalJEPA
from model.config import build_config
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
    sq = (zn @ zn.t())  # [B,B] 余弦
    B = z.size(0)
    mask = ~torch.eye(B, dtype=bool, device=z.device)
    if B < 2 or not mask.any():
        return torch.zeros((), device=z.device)
    return torch.log(torch.exp(-t * (1.0 - sq[mask])).sum() + 1e-12)


def escape_second_order(rep_i, rep_t, cfg):
    """A: 瞬时 batch 二阶统计 + unif。"""
    return (cfg.align_gauss_weight * 0.5 * (gauss(rep_i) + gauss(rep_t))
            + cfg.align_var_weight * 0.5 * (var_loss(rep_i) + var_loss(rep_t))
            + cfg.align_cov_weight * 0.5 * (cov_loss(rep_i) + cov_loss(rep_t))
            + cfg.uniformity_weight * 0.5 * (unif(rep_i) + unif(rep_t)))


def escape_kbuffer(rep_i, rep_t, cfg, bufs, K):
    """B: K-step buffer 扩 B_eff，当前样本带梯度、历史 stop-grad。"""
    bi, bt = bufs
    pool_i = torch.cat([*bi, rep_i], dim=0) if bi else rep_i
    pool_t = torch.cat([*bt, rep_t], dim=0) if bt else rep_t
    loss = (cfg.align_gauss_weight * 0.5 * (gauss(pool_i) + gauss(pool_t))
            + cfg.align_var_weight * 0.5 * (var_loss(pool_i) + var_loss(pool_t))
            + cfg.align_cov_weight * 0.5 * (cov_loss(pool_i) + cov_loss(pool_t))
            + cfg.uniformity_weight * 0.5 * (unif(pool_i) + unif(pool_t)))
    bi.append(rep_i.detach()); bt.append(rep_t.detach())
    return loss


def xmodal_contrast(rep_i, rep_t, temp=0.1):
    """C: 跨模态对比推开——img_i 近 txt_i、远 txt_j（B=2 有 1 负样本，非退化）。"""
    B = rep_i.size(0)
    if B < 2:
        return torch.zeros((), device=rep_i.device)
    zi = F.normalize(rep_i, dim=-1)
    zt = F.normalize(rep_t, dim=-1)
    logits = (zi @ zt.t()) / temp
    labels = torch.arange(B, device=rep_i.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def eval_sigma(model, eval_img, eval_txt, pad_id):
    """固定 B=16 eval batch 上的 align_std（干净读数）。"""
    model.eval()
    with torch.no_grad():
        img_cls, _ = model.image_online(eval_img, rho_active=False)
        txt_cls, _ = model.text_online(eval_txt, rho_active=False, pad_id=pad_id)
        ri = model.embed(img_cls); rt = model.embed(txt_cls)
    model.train()
    return 0.5 * (float(ri.std(dim=0).mean()) + float(rt.std(dim=0).mean()))


def rollout(model, imgs, caps, pad_id, sd_base, eval_img, eval_txt, loss_fn, n_steps, lr, label):
    model.load_state_dict(sd_base)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    N = imgs.size(0)
    sigmas = []
    for step in range(n_steps):
        if step % 10 == 0:
            sigmas.append(eval_sigma(model, eval_img, eval_txt, pad_id))
        idx = torch.randint(0, N, (2,))
        img_b = imgs[idx]; txt_b = caps[idx]
        img_cls, _ = model.image_online(img_b, rho_active=False)
        txt_cls, _ = model.text_online(txt_b, rho_active=False, pad_id=pad_id)
        rep_i = model.embed(img_cls); rep_t = model.embed(txt_cls)
        loss = loss_fn(rep_i, rep_t)
        if not torch.isfinite(loss):
            print(f"  [{label}] step {step}: non-finite loss, abort")
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    sigmas.append(eval_sigma(model, eval_img, eval_txt, pad_id))
    return sigmas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre-steps", type=int, default=120, help="B=8 预训练步数得到合理权重")
    ap.add_argument("--n-steps", type=int, default=80)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--xmodal-weight", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    cfg = build_config(preset="tiny", align_normalize=True)
    print(f"cfg: method={cfg.alignment_method} align_normalize={cfg.align_normalize}")
    print(f"  gauss_w={cfg.align_gauss_weight} var_w={cfg.align_var_weight} "
          f"cov_w={cfg.align_cov_weight} unif_w={cfg.uniformity_weight}")

    model = MultimodalJEPA(cfg, 256)
    if hasattr(model, "init_target_from_online"):
        model.init_target_from_online()
    model.train()

    # 多样化数据池：每步随机采 B=2
    pool_imgs, pool_caps, _, tok = build_dataset(128, cfg.image_size, cfg.text_len, seed=args.seed)
    eval_img = pool_imgs[:16]; eval_txt = pool_caps[:16]

    # 学生输出缩放 hook（恒等，仅用于把模型拉到 σ≈0.1 工况）
    model._diag_scale = 1.0
    target = model.align.student

    def hook(mod, inp, out):
        return out * model._diag_scale
    target.register_forward_hook(hook)

    # B=8 预训练，得到合理的权重（而非随机）
    print(f"\n=== B=8 预训练 {args.pre_steps} 步（建立合理权重）===")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    for i in range(1, args.pre_steps + 1):
        idx = torch.randint(0, 128, (8,))
        img_cls, _ = model.image_online(pool_imgs[idx], rho_active=False)
        txt_cls, _ = model.text_online(pool_caps[idx], rho_active=False, pad_id=tok.pad_id)
        rep_i = model.embed(img_cls); rep_t = model.embed(txt_cls)
        loss = escape_second_order(rep_i, rep_t, cfg)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    s_pre = eval_sigma(model, eval_img, eval_txt, tok.pad_id)
    print(f"  预训练后 eval σ={s_pre:.4f}")

    # 缩放 student 输出 → σ≈0.1（模拟 3b 卡死工况）
    s_cur = eval_sigma(model, eval_img, eval_txt, tok.pad_id)
    model._diag_scale = 0.1 / max(s_cur, 1e-6)
    s_low = eval_sigma(model, eval_img, eval_txt, tok.pad_id)
    sd_base = copy.deepcopy(model.state_dict())
    print(f"  缩放 ×{model._diag_scale:.3f} → eval σ={s_low:.4f}（起始工况）")

    print(f"\n=== 筛选：从 σ≈{s_low:.3f} 出发，B=2 只反传逃逸，{args.n_steps} 步 ===")
    print(f"  eval σ 轨迹（每 10 步，B=16 读数）：")

    # A baseline
    trajA = rollout(model, pool_imgs, pool_caps, tok.pad_id, sd_base, eval_img, eval_txt,
                    lambda ri, rt: escape_second_order(ri, rt, cfg), args.n_steps, args.lr, "A")
    print(f"  A baseline: {' '.join(f'{x:.3f}' for x in trajA)}  (Δ={trajA[-1]-trajA[0]:+.3f})")

    # B kbuffer
    bufs = (deque(maxlen=args.K), deque(maxlen=args.K))
    trajB = rollout(model, pool_imgs, pool_caps, tok.pad_id, sd_base, eval_img, eval_txt,
                    lambda ri, rt: escape_kbuffer(ri, rt, cfg, bufs, args.K), args.n_steps, args.lr, "B")
    print(f"  B kbuffer(K={args.K}): {' '.join(f'{x:.3f}' for x in trajB)}  (Δ={trajB[-1]-trajB[0]:+.3f})")

    # C xmodal contrast
    trajC = rollout(model, pool_imgs, pool_caps, tok.pad_id, sd_base, eval_img, eval_txt,
                    lambda ri, rt: args.xmodal_weight * xmodal_contrast(ri, rt), args.n_steps, args.lr, "C")
    print(f"  C xmodal(w={args.xmodal_weight}): {' '.join(f'{x:.3f}' for x in trajC)}  (Δ={trajC[-1]-trajC[0]:+.3f})")

    # D B+C
    bufs2 = (deque(maxlen=args.K), deque(maxlen=args.K))
    def lossD(ri, rt):
        return escape_kbuffer(ri, rt, cfg, bufs2, args.K) + args.xmodal_weight * xmodal_contrast(ri, rt)
    trajD = rollout(model, pool_imgs, pool_caps, tok.pad_id, sd_base, eval_img, eval_txt,
                    lossD, args.n_steps, args.lr, "D")
    print(f"  D kbuffer+xmodal: {' '.join(f'{x:.3f}' for x in trajD)}  (Δ={trajD[-1]-trajD[0]:+.3f})")

    model.load_state_dict(sd_base); model._diag_scale = 1.0
    print("\n筛选完成（dev 只读）。")


if __name__ == "__main__":
    main()
