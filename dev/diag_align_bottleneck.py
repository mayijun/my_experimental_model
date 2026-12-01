#!/usr/bin/env python3
"""align_std plateau 瓶颈诊断探针（dev 只读，不改生产代码）。

回答：σ≈0.1 处的 plateau 是「逃逸梯度太弱」还是「align 仍有残余下压力」？

方法（tiny / CPU，与 3b 同构、损失路径一致，不占远程训练的 GPU）：
  A. 训练 tiny 复现其自然 plateau（align_normalize=on）。
  B. 梯度方向探针（决定性）：在给定 σ 处，分别让 {escape-only, align-only, combined}
     反传，沿各自梯度走一步 ε，测 align_std 的变化 Δσ。符号=方向，大小=强度。
     Δσ<0 ⇒ 该项把 σ 往下压（塌缩力）；Δσ>0 ⇒ 往上推（逃逸力）。
     分别在 (1) tiny 自然 σ、(2) 人为拉到 σ≈0.1（模拟 3b 卡死工况）下测。
  C. per-dim σ 分位数：塌缩是全体维还是少数维拖低均值。
  D. 消融 rollout：从 σ≈0.1 同一起点，escape-only / align-only / combined 各训 50 步，
     看 σ 的动力学归宿。

缩放实现：在 m.align.student 输出上挂恒等 hook（×m._diag_scale，默认 1.0）。
  align_normalize 使 align 损失对该缩放不变 ⇒ 缩放只改变 escape/σ 观测，不改变 align 力，
  从而干净地把模型放到任意 σ 工况下测局部力平衡。

用法：
  cd /home/simon-ma/JEPA && PYTHONPATH=. .venv/bin/python dev/diag_align_bottleneck.py
"""
import argparse
import copy

import torch

from model import MultimodalJEPA
from model.config import build_config
from training.losses import forward_losses
from data_prepare.synthetic import build_dataset, synthetic_batch_fn


def install_scale_hook(m):
    """在 student 投影输出上挂 ×scale hook（默认 1.0=恒等），并捕获输出供 per-dim 用。"""
    m._diag_scale = 1.0
    m._diag_cap = []
    target = m.align.student if (getattr(m, "align", None) is not None) else m.proj

    def hook(mod, inp, out):
        scaled = out * m._diag_scale
        m._diag_cap.append(scaled.detach())
        return scaled

    target.register_forward_hook(hook)
    return target


def reset_buffers(m):
    if hasattr(m, "_reset_ac_buffer"):
        m._reset_ac_buffer()
    if hasattr(m, "align") and hasattr(m.align, "center"):
        m.align.center.zero_()


def measure(m, img, txt, pad, mask, step, total):
    m._diag_cap = []
    with torch.no_grad():
        reset_buffers(m)
        _, parts, stats = forward_losses(m, img, txt, pad, mask, step=step, total_steps=total)
    reps = torch.cat(m._diag_cap, dim=0) if m._diag_cap else None
    per_dim = reps.std(dim=0, unbiased=False) if reps is not None else None
    return (float(stats["align_std"]), float(parts["align_gauss"].detach()),
            float(stats["align_w"]), per_dim)


def make_loss_fn(which, cfg, align_w_eff):
    def fn(parts):
        g = parts["align_gauss"]
        v = parts["align_var"]
        cv = parts.get("align_cov", torch.zeros_like(g))
        uf = parts.get("align_unif", torch.zeros_like(g))
        escape = (cfg.align_gauss_weight * g + cfg.align_var_weight * v
                  + cfg.align_cov_weight * cv + cfg.uniformity_weight * uf)
        al = align_w_eff * parts["align"]
        if which == "escape":
            return escape
        if which == "align":
            return al
        return escape + al
    return fn


def grad_step_probe(m, img, txt, pad, mask, step, total, cfg, sd_base, eps, label):
    print(f"\n=== B. 梯度方向探针 [{label}]（step={step}, ε={eps}）===")
    print(f"{'loss':10s} | {'σ_before':>9s} {'σ_after':>9s} {'Δσ':>9s} {'Δσ/ε':>9s} | 判读")
    for which in ["escape", "align", "combined"]:
        m.load_state_dict(sd_base)
        m.train()
        s0, g0, aw, _ = measure(m, img, txt, pad, mask, step, total)
        m.zero_grad(set_to_none=True)
        reset_buffers(m)
        _, parts, _ = forward_losses(m, img, txt, pad, mask, step=step, total_steps=total)
        loss = make_loss_fn(which, cfg, aw)(parts)
        loss.backward()
        with torch.no_grad():
            for p in m.parameters():
                if p.grad is not None:
                    p.sub_(eps * p.grad)
        s1, _, _, _ = measure(m, img, txt, pad, mask, step, total)
        d = s1 - s0
        verdict = ("↑推σ上升(逃逸)" if d > 1e-5 else
                   "↓压σ下降(塌缩)" if d < -1e-5 else "≈无影响")
        print(f"{which:10s} | {s0:9.4f} {s1:9.4f} {d:+9.5f} {d/eps:+9.4f} | {verdict}")
    m.load_state_dict(sd_base)


def rollout(m, img, txt, pad, mask, step, total, cfg, sd_base, which, n_steps, lr):
    m.load_state_dict(sd_base)
    m.train()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr)
    traj = []
    for i in range(n_steps):
        s, g, aw, _ = measure(m, img, txt, pad, mask, step, total)
        traj.append(s)
        opt.zero_grad(set_to_none=True)
        reset_buffers(m)
        _, parts, _ = forward_losses(m, img, txt, pad, mask, step=step, total_steps=total)
        loss = make_loss_fn(which, cfg, aw)(parts)
        loss.backward()
        opt.step()
    return traj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--target-sigma", type=float, default=0.1, help="模拟 3b 卡死工况的 σ")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    cfg = build_config(preset="tiny", align_normalize=True)
    print(f"cfg: method={cfg.alignment_method} align_normalize={cfg.align_normalize}")
    print(f"  align_gauss_w={cfg.align_gauss_weight} align_var_w={cfg.align_var_weight} "
          f"align_cov_w={cfg.align_cov_weight} uniformity_w={cfg.uniformity_weight} "
          f"align_w_max={cfg.align_weight} warmup={cfg.align_warmup_steps}")

    m = MultimodalJEPA(cfg, 256)
    if hasattr(m, "init_target_from_online"):
        m.init_target_from_online()
    m.train()
    install_scale_hook(m)

    imgs, caps, _, tok = build_dataset(args.batch_size * 4, cfg.image_size, cfg.text_len, seed=args.seed)
    img, txt = synthetic_batch_fn(imgs, caps, args.batch_size, torch.device("cpu"))()
    total = 800

    # ---- A. 训练到自然 plateau ----
    print(f"\n=== A. tiny 训练 {args.steps} 步（自然 plateau, lr={args.lr}）===")
    print(f"{'step':>5s} | {'align_std':>9s} {'gauss':>7s} {'align':>7s} {'align_w':>7s} {'loss':>7s}")
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=args.lr)
    for i in range(1, args.steps + 1):
        reset_buffers(m)
        loss, parts, stats = forward_losses(m, img, txt, tok.pad_id, tok.mask_id, step=i, total_steps=total)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i % 25 == 0 or i == 1 or i == args.steps:
            print(f"{i:5d} | {float(stats['align_std']):9.4f} {float(parts['align_gauss'].detach()):7.4f} "
                  f"{float(parts['align'].detach()):7.3f} {float(stats['align_w']):7.4f} {float(loss.detach()):7.3f}")

    plateau_step = args.steps
    sd_natural = copy.deepcopy(m.state_dict())
    s_nat, g_nat, aw, per_dim = measure(m, img, txt, tok.pad_id, tok.mask_id, plateau_step, total)
    print(f"\n  自然 plateau: σ={s_nat:.4f}  gauss={g_nat:.4f}  align_w_eff={aw:.4f}")

    # ---- C. per-dim σ 分布（自然态）----
    pd = per_dim.tolist()
    pds = sorted(pd)
    q = lambda f: pds[min(len(pds) - 1, int(f * (len(pds) - 1)))]
    collapsed = sum(1 for x in pd if x < 0.05)
    print(f"\n=== C. per-dim σ 分布（自然态, d={len(pd)}）===")
    print(f"  σ 分位数: min={q(0):.4f} p25={q(.25):.4f} med={q(.5):.4f} p75={q(.75):.4f} max={q(1):.4f}")
    print(f"  塌缩维(std<0.05): {collapsed}/{len(pd)} ({100*collapsed/len(pd):.0f}%)")

    # ---- B1. 梯度探针：自然 σ ----
    grad_step_probe(m, img, txt, tok.pad_id, tok.mask_id, plateau_step, total, cfg, sd_natural,
                    args.eps, f"自然 σ={s_nat:.3f}")

    # ---- 人为拉到 σ≈target（模拟 3b 卡死工况）----
    m.load_state_dict(sd_natural)
    s_cur, _, _, _ = measure(m, img, txt, tok.pad_id, tok.mask_id, plateau_step, total)
    m._diag_scale = args.target_sigma / max(s_cur, 1e-6)
    s_low, g_low, aw2, _ = measure(m, img, txt, tok.pad_id, tok.mask_id, plateau_step, total)
    sd_low = copy.deepcopy(m.state_dict())  # 含 hook 缩放语义下的参数快照
    print(f"\n  缩放 student 输出 ×{m._diag_scale:.3f} → σ={s_low:.4f}（目标 {args.target_sigma}）, gauss={g_low:.4f}")

    # ---- B2. 梯度探针：σ≈0.1（3b 工况）----
    grad_step_probe(m, img, txt, tok.pad_id, tok.mask_id, plateau_step, total, cfg, sd_low,
                    args.eps, f"σ≈{args.target_sigma}（3b 卡死工况）")

    # ---- D. 消融 rollout：从 σ≈0.1 出发 ----
    print(f"\n=== D. 消融 rollout（从 σ≈{args.target_sigma} 出发，各 50 步，lr={args.lr}, align_w={aw2:.3f} 固定）===")
    print(f"  σ 轨迹（每 10 步）：")
    for which in ["escape", "align", "combined"]:
        traj = rollout(m, img, txt, tok.pad_id, tok.mask_id, plateau_step, total, cfg, sd_low, which, 50, args.lr)
        line = " ".join(f"{traj[j]:.3f}" for j in range(0, len(traj), 10))
        print(f"  {which:9s}: {line}  (start {traj[0]:.3f} -> end {traj[-1]:.3f}, Δ={traj[-1]-traj[0]:+.3f})")
    m.load_state_dict(sd_natural)
    m._diag_scale = 1.0
    print("\n探针完成（dev 只读，未修改生产代码与远程训练）。")


if __name__ == "__main__":
    main()
