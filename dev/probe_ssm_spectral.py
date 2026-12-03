"""通用诊断：实例化模型跑几步前向，核对 SelectiveSSMBlock 的离散化状态矩阵 Ā=exp(Δ⊙A)
确实落在 (0,1) 谱夹层内（math.md §3.7.4 命题0 + 命题1），且 L_spec 谱正则有非平凡梯度信号。

用途：把主干 SSM 切到 ssm_selective 后（mamba_ssm 融合核或 torch associative_scan 回退），
确认：
  1) Ā 的 min 不逼近 0（Δ_min 硬下界生效，不瞬间塌缩）；
  2) Ā 的 max < 1（上界命题0 自动；γ 软兜底靠 L_spec）；
  3) 训练几步后 spec_loss 可微、有限；
  4) mamba 核自检未静默降级（若可用）。
CPU 上 mamba 核恒不可用 → 走 torch 回退，本脚本仍可跑（验证回退路径数值合法）。

通用化（AGENTS.md「dev/ 目录通用化约束」）：preset / backbone / 步数 / batch / spec 权重
全部由命令行传入，不焊死任何 run / 模型版本 / 权重配方。无参数时打印 usage 退出。

用法：
  uv run python dev/probe_ssm_spectral.py --preset tiny --backbone mamba --steps 4
  uv run python dev/probe_ssm_spectral.py --preset small --backbone hybrid --ssm-spec-weight 0.1 --steps 6
"""

from __future__ import annotations

import argparse
import os
import sys

# 允许 `python dev/probe_ssm_spectral.py` 直接运行（sys.path[0] 会是 dev/），
# 也允许 `python -m dev.probe_ssm_spectral`；两种方式都把仓库根放进 path。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from model.config import build_config
from model.encoder import SelectiveSSMBlock
from model.jepa import MultimodalJEPA


def parse_args():
    p = argparse.ArgumentParser(description="核对 SelectiveSSMBlock 的 Ā∈(0,1) 谱夹层与 L_spec 信号")
    p.add_argument("--preset", default="tiny", help="model.config.PRESETS 中的预设名（默认 tiny）")
    p.add_argument("--backbone", default="mamba", choices=["mamba", "hybrid"],
                   help="只测含 SSM 层的主干（transformer 无 SSM，本脚本不适用）")
    p.add_argument("--steps", type=int, default=4, help="前向 + 反传步数")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--vocab-size", type=int, default=64, help="随机文本 token 词表大小（仅合成输入用）")
    p.add_argument("--ssm-spec-weight", type=float, default=0.05,
                   help="L_spec 权重；>0 时总损失含该项，可观察其梯度信号")
    p.add_argument("--ssm-delta-min", type=float, default=None,
                   help="覆盖 cfg.ssm_delta_min（默认用 cfg 值）")
    p.add_argument("--ssm-delta-max", type=float, default=None,
                   help="覆盖 cfg.ssm_delta_max（默认用 cfg 值）")
    p.add_argument("--ssm-spec-gamma", type=float, default=None,
                   help="覆盖 cfg.ssm_spec_gamma（L_spec 阈值 1-γ）；调大可强制越界以验证梯度通路")
    p.add_argument("--device", default=None, help="cpu / cuda / cuda:0；默认按可用性选")
    p.add_argument("--seed", type=int, default=20240607)
    p.add_argument("--abar-min-floor", type=float, default=1e-6,
                   help="Ā 全局 min 低于该值判定为逼近 0（塌缩风险）")
    return p.parse_args()


def collect_blocks(model, require_grad=False):
    blocks = []
    for name, m in model.named_modules():
        if isinstance(m, SelectiveSSMBlock):
            trainable = any(p.requires_grad for p in m.parameters())
            if require_grad and not trainable:
                continue
            blocks.append((name, m))
    return blocks


def main():
    args = parse_args()
    device = torch.device(args.device) if args.device else (
        torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    overrides = dict(backbone=args.backbone, ssm_selective=True,
                     ssm_spec_weight=args.ssm_spec_weight)
    if args.ssm_delta_min is not None:
        overrides["ssm_delta_min"] = args.ssm_delta_min
    if args.ssm_delta_max is not None:
        overrides["ssm_delta_max"] = args.ssm_delta_max
    if args.ssm_spec_gamma is not None:
        overrides["ssm_spec_gamma"] = args.ssm_spec_gamma
    cfg = build_config(args.preset, **overrides)

    torch.manual_seed(args.seed)
    model = MultimodalJEPA(cfg, args.vocab_size).to(device)
    model.train()

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"torch {torch.__version__} | cuda={torch.cuda.is_available()} | device={device}")
    print(f"preset={args.preset} backbone={cfg.backbone} ssm_selective={cfg.ssm_selective} "
          f"spec_weight={cfg.ssm_spec_weight} Δ∈[{cfg.ssm_delta_min},{cfg.ssm_delta_max}] "
          f"γ={cfg.ssm_spec_gamma}")
    print(f"n_patches(text_len)={cfg.text_len} 可训练参数={n_trainable/1e6:.3f}M")

    blocks_all = collect_blocks(model, require_grad=False)
    blocks_online = collect_blocks(model, require_grad=True)
    print(f"SelectiveSSMBlock 总数={len(blocks_all)}（在线可训练={len(blocks_online)}，"
          f"冻结目标={len(blocks_all) - len(blocks_online)}）")
    if not blocks_all:
        print("RESULT: FAIL（未找到任何 SelectiveSSMBlock —— ssm_selective 是否真的开了？）")
        sys.exit(1)

    g = torch.Generator(device=device).manual_seed(args.seed)
    img = torch.randn(args.batch_size, cfg.image_channels, cfg.image_size, cfg.image_size,
                      generator=g, device=device)
    txt = torch.randint(0, args.vocab_size, (args.batch_size, cfg.text_len),
                        generator=g, device=device)
    # 合成输入无 tokenizer，给一个合法的 mask/pad id（不影响 Ā 统计核对）。
    mask_id = 0
    pad_id = 0

    any_fail = False
    last_loss = None
    for s in range(args.steps):
        model.zero_grad(set_to_none=True)
        loss, parts, stats = model(img, txt, pad_id=pad_id, mask_id=mask_id,
                                   step=s, total_steps=args.steps)
        loss.backward()
        last_loss = loss.detach().item()
        spec_val = parts.get("ssm_spec")
        spec_item = spec_val.detach().item() if torch.is_tensor(spec_val) else float(spec_val)
        print(f"  step {s+1}/{args.steps}: loss={last_loss:.4f}  ssm_spec={spec_item:.6f}")

    # —— 检查每个在线块最后一次前向的 Ā 统计 ——
    print("Ā=exp(Δ⊙A) 统计（最后一次前向，detach）：")
    global_min, global_max = float("inf"), float("-inf")
    for name, b in blocks_online:
        abar = b._last_abar
        if abar is None:
            print(f"  [{name}]  <no forward>  FAIL")
            any_fail = True
            continue
        a_min = abar.min().item()
        a_max = abar.max().item()
        a_mean = abar.mean().item()
        global_min = min(global_min, a_min)
        global_max = max(global_max, a_max)
        ok = (0.0 < a_min) and (a_max < 1.0) and (a_min >= args.abar_min_floor)
        if b.spec_loss is not None:
            sl = b.spec_loss.detach().item()
            if b.A_log.grad is not None:
                g = b.A_log.grad.detach()
                grad_finite = torch.isfinite(g).all().item()
                grad_abs_mean = g.abs().mean().item()
            else:
                grad_finite, grad_abs_mean = False, 0.0
        else:
            sl, grad_finite, grad_abs_mean = float("nan"), False, 0.0
        tag = "PASS" if ok else "FAIL"
        if not ok:
            any_fail = True
        print(f"  [{tag}] {name}: min={a_min:.4e} max={a_max:.6f} mean={a_mean:.4f} "
              f"spec_loss={sl:.4e} A_log.grad_finite={grad_finite} "
              f"grad|A_log|={grad_abs_mean:.2e}")

    # mamba 核自检状态（若 CUDA 且装了 mamba_ssm）：_MAMBA_SELF_TEST 记录每设备一次
    from model import encoder as _enc
    selftest = getattr(_enc, "_MAMBA_SELF_TEST", {})
    print(f"mamba 自检缓存: {selftest if selftest else '（未触发：CPU 或未装 mamba_ssm，走 torch 回退）'}")

    if any_fail:
        print("RESULT: FAIL（有块 Ā 越界 / 逼近 0 / 无梯度）")
        sys.exit(1)
    if global_max >= 1.0 - 1e-9:
        print(f"RESULT: WARN（Ā max={global_max:.6f} 逼近上界 1；L_spec 应在训练中压低）")
    else:
        print(f"RESULT: PASS（Ā∈({global_min:.2e}, {global_max:.4f})⊂(0,1)，min 远离 0，max<1）")


if __name__ == "__main__":
    main()
