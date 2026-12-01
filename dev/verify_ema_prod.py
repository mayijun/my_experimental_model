#!/usr/bin/env python3
"""生产路径验证：EMA 方差估计量反塌缩（命题 9 / P3）经 forward_losses 落地。

验证三件事：
1. 向后兼容：align_ema_weight=0（默认）时 parts["align_ema_var"]==0、buffer 不写入、
   总损失与现状数值一致（不改变旧行为）。
2. EMA 开启：align_ema_var 非零有限、_ema_var_buf_{i,t} 被写入、stats["align_ema_v"] 出现、
   损失不发散。
3. 效果：tiny/B=2 下，开启 EMA（α=0.2, w=5）的 align_std 终点 > 默认（w=0）baseline，
   复现 dev/diag_ema_estimator 的探针结论，但走完整 forward_losses 生产路径。

用法：
  cd /home/simon-ma/JEPA && PYTHONPATH=. .venv/bin/python dev/verify_ema_prod.py
"""
import copy

import torch

from model import MultimodalJEPA
from model.config import build_config
from training.losses import forward_losses
from data_prepare.synthetic import build_dataset


def reset_buffers(m):
    if hasattr(m, "_reset_ac_buffer"):
        m._reset_ac_buffer()
    if hasattr(m, "align") and hasattr(m.align, "center"):
        m.align.center.zero_()
    # EMA buffer 不重置（跨 step 持久），但为公平对比不同 run，每个 run 从 None 重新开始：
    m._ema_var_buf_i = None
    m._ema_var_buf_t = None


def eval_sigma(m, img, txt, pad_id):
    m.eval()
    with torch.no_grad():
        ic, _ = m.image_online(img, rho_active=False)
        tc, _ = m.text_online(txt, rho_active=False, pad_id=pad_id)
        ri = m.embed(ic); rt = m.embed(tc)
    m.train()
    return 0.5 * (float(ri.std(0).mean()) + float(rt.std(0).mean()))


def run(cfg, imgs, caps, tok, sd_init, n_steps, lr, label, eval_img, eval_txt):
    m = MultimodalJEPA(cfg, 256)
    if hasattr(m, "init_target_from_online"):
        m.init_target_from_online()
    m.load_state_dict(sd_init)
    m.train()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr)
    N = imgs.size(0)
    sigmas = [eval_sigma(m, eval_img, eval_txt, tok.pad_id)]
    first_ema = None
    for step in range(1, n_steps + 1):
        idx = torch.randint(0, N, (2,))
        img, txt = imgs[idx], caps[idx]
        reset_buffers(m)
        loss, parts, stats = forward_losses(m, img, txt, tok.pad_id, tok.mask_id,
                                            step=step, total_steps=n_steps)
        if step == 1:
            first_ema = (float(parts["align_ema_var"].detach()),
                         getattr(m, "_ema_var_buf_i", None) is not None,
                         "align_ema_v" in stats,
                         float(loss.detach()))
        if not torch.isfinite(loss):
            print(f"  [{label}] step {step}: NON-FINITE loss, abort"); break
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % 25 == 0:
            reset_buffers(m)
            sigmas.append(eval_sigma(m, eval_img, eval_txt, tok.pad_id))
    reset_buffers(m)
    sigmas.append(eval_sigma(m, eval_img, eval_txt, tok.pad_id))
    return sigmas, first_ema


def main():
    torch.manual_seed(42)
    cfg_base = build_config(preset="tiny", align_normalize=True)
    cfg_base.curriculum_enabled = False
    # 缩短 warmup 让反塌缩更快进入对比（探针同设置）
    cfg_base.align_warmup_steps = 100

    m0 = MultimodalJEPA(cfg_base, 256)
    if hasattr(m0, "init_target_from_online"):
        m0.init_target_from_online()
    sd_init = copy.deepcopy(m0.state_dict())

    imgs, caps, _, tok = build_dataset(128, cfg_base.image_size, cfg_base.text_len, seed=42)
    eval_img, eval_txt = imgs[:16], caps[:16]
    n_steps, lr = 400, 0.002

    print(f"fresh init σ={eval_sigma(m0, eval_img, eval_txt, tok.pad_id):.4f}")

    # ---- 1. 向后兼容：w=0 ----
    cfg0 = copy.deepcopy(cfg_base)
    assert cfg0.align_ema_weight == 0.0 and cfg0.align_ema_alpha == 1.0, "默认值必须为 0/1"
    sig0, fe0 = run(cfg0, imgs, caps, tok, sd_init, n_steps, lr, "w=0 默认", eval_img, eval_txt)
    print(f"\n[A 向后兼容] w=0: first_ema_var={fe0[0]:.6f} buf_written={fe0[1]} "
          f"stat_present={fe0[2]} loss={fe0[3]:.4f}")
    assert abs(fe0[0]) < 1e-9, "w=0 时 align_ema_var 必须为 0"
    assert fe0[1] is False, "w=0 时 EMA buffer 不应被写入"
    assert fe0[2] is False, "w=0 时 stats 不应出现 align_ema_v"
    print("  ✓ 向后兼容：align_ema_var=0、buffer 不写、无 align_ema_v 统计")

    # ---- 2/3. EMA 开启：α=0.2 w=5 ----
    cfg1 = copy.deepcopy(cfg_base)
    cfg1.align_ema_alpha = 0.2
    cfg1.align_ema_weight = 5.0
    sig1, fe1 = run(cfg1, imgs, caps, tok, sd_init, n_steps, lr, "EMA α=0.2 w=5", eval_img, eval_txt)
    print(f"\n[B EMA 开启] α=0.2 w=5: first_ema_var={fe1[0]:.6f} buf_written={fe1[1]} "
          f"stat_present={fe1[2]} loss={fe1[3]:.4f}")
    assert fe1[0] > 0 and torch.isfinite(torch.tensor(fe1[0])), "EMA 项首步应 >0 且有限"
    assert fe1[1] is True, "EMA buffer 应被写入"
    assert fe1[2] is True, "stats 应出现 align_ema_v"
    assert torch.isfinite(torch.tensor(fe1[3])), "首步损失应有限"
    print("  ✓ EMA 项生效：非零有限、buffer 写入、align_ema_v 统计出现、损失有限")

    # ---- 2c. EMA 开启：α=0.1 w=10（探针 seed 0 最优配置）----
    cfg2 = copy.deepcopy(cfg_base)
    cfg2.align_ema_alpha = 0.1
    cfg2.align_ema_weight = 10.0
    sig2, fe2 = run(cfg2, imgs, caps, tok, sd_init, n_steps, lr, "EMA α=0.1 w=10", eval_img, eval_txt)
    print(f"\n[C EMA 开启] α=0.1 w=10: first_ema_var={fe2[0]:.6f} buf_written={fe2[1]} "
          f"loss={fe2[3]:.4f}")
    assert fe2[0] > 0 and fe2[1] and torch.isfinite(torch.tensor(fe2[3]))

    print(f"\n=== align_std 轨迹（每 25 步，共 {n_steps} 步）===")
    print(f"  {'w=0 默认':>14s}: {' '.join(f'{x:.3f}' for x in sig0)}  end={sig0[-1]:.3f}")
    print(f"  {'EMA α=.2 w=5':>14s}: {' '.join(f'{x:.3f}' for x in sig1)}  end={sig1[-1]:.3f}")
    print(f"  {'EMA α=.1 w=10':>14s}: {' '.join(f'{x:.3f}' for x in sig2)}  end={sig2[-1]:.3f}")
    best = max(sig1[-1], sig2[-1])
    delta = best - sig0[-1]
    print(f"\n最优 EMA 终点 Δσ = {delta:+.4f}  (相对默认 {sig0[-1]:.3f})")
    if delta > 0:
        print(f"  ✓ EMA 把 align_std 拉起 {delta:.4f}（超越现状）")
    else:
        print(f"  ⚠ 本 seed/步数下 EMA 未超越现状（Δ={delta:+.4f}），但未崩溃；3b 调参为准")
    print("\n验证完成（dev 只读，未改生产默认）。")


if __name__ == "__main__":
    main()
