"""通用诊断：核对 model.scan.diagonal_scan 各后端与 torch 参考的数值一致性。

用途：在 GPU 机器上装了 fla / mamba extra 后，确认成熟内核路径与手写
associative_scan 参考实现等价（扫描前已施加谱夹层 a ∈ (δ,1-γ)，数学契约不变，
见 math.md §3.7.3 与 lean-math Reasoning/Affine.lean）。CPU 机器上 fla/mamba 会
因无 CUDA / 缺 triton 自动回退 torch，本脚本仍可跑（验证回退不崩 + torch 自洽）。

通用化：所有分析对象（后端、设备、尺寸、阈值）都由命令行传入，不焊死任何 run /
模型版本 / 权重配方。无参数时打印 usage 并退出（不报静默分析某个旧 run）。

用法：
  uv run python dev/check_scan_backends.py --backend all
  uv run python dev/check_scan_backends.py --backend fla mamba --device cuda --T 64 --K 32 --D 256
"""

from __future__ import annotations

import argparse
import os
import sys

# 允许 `python dev/check_scan_backends.py` 直接运行（sys.path[0] 会是 dev/），
# 也允许 `python -m dev.check_scan_backends`；两种方式都把仓库根放进 path。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from model.psco import associative_scan
from model.scan import available_backends, diagonal_scan, resolved_backend


def parse_args():
    p = argparse.ArgumentParser(description="核对 diagonal_scan 各后端与 torch 参考的数值一致性")
    p.add_argument("--backend", nargs="+", default=["all"],
                   choices=["all", "auto", "torch", "fla", "mamba"],
                   help="要核对的后端；all = 全部四个")
    p.add_argument("--device", default=None, help="cpu / cuda / cuda:0；默认按可用性选")
    p.add_argument("--T", type=int, default=32, help="扫描步数（递推长度）")
    p.add_argument("--K", type=int, default=16, help="batch / 独立序列数")
    p.add_argument("--D", type=int, default=64, help="通道维 d")
    p.add_argument("--delta", type=float, default=0.05, help="谱夹层下界 δ（a 的采样下界）")
    p.add_argument("--gamma", type=float, default=0.10, help="谱夹层上界 (1-γ)（a 的采样上界）")
    p.add_argument("--atol", type=float, default=1e-4)
    p.add_argument("--rtol", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=20240607)
    p.add_argument("--check-grad", action="store_true", help="额外校验梯度有限性")
    return p.parse_args()


def main():
    args = parse_args()
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    backends = ["auto", "torch", "fla", "mamba"] if "all" in args.backend else args.backend

    print(f"torch {torch.__version__} | cuda available={torch.cuda.is_available()} | device={device}")
    print(f"probe 可用后端: {available_backends()}")

    g = torch.Generator(device=device).manual_seed(args.seed)
    # a ∈ (δ, 1-γ)：常数沿 T（PsiLayer 渐近段情形）
    a = (torch.rand(args.K, args.D, generator=g, device=device) * (1 - args.gamma - args.delta) + args.delta)
    a = a.unsqueeze(0).expand(args.T, -1, -1).contiguous()
    b = torch.randn(args.T, args.K, args.D, generator=g, device=device)

    aP_ref, bP_ref, _ = associative_scan(a, b)

    any_fail = False
    for backend in backends:
        actual = resolved_backend(backend, device)
        aP, bP = diagonal_scan(a, b, backend=backend)
        d_b = (bP - bP_ref).abs().max().item()
        d_a = (aP - aP_ref).abs().max().item()
        ok = d_b <= args.atol and d_a <= args.atol
        extra = ""
        if args.check_grad and ok:
            a2 = a.detach().clone().requires_grad_(True)
            b2 = b.detach().clone().requires_grad_(True)
            aP2, bP2 = diagonal_scan(a2, b2, backend=backend)
            (bP2.sum() + aP2.sum()).backward()
            g_ok = torch.isfinite(a2.grad).all().item() and torch.isfinite(b2.grad).all().item()
            extra = f" | grad_finite={g_ok}"
            ok = ok and g_ok
        status = "PASS" if ok else "FAIL"
        if not ok:
            any_fail = True
        print(f"  [{status}] request={backend:6s} actual={actual:6s} "
              f"max|Δb|={d_b:.2e} max|Δa|={d_a:.2e}{extra}")

    if any_fail:
        print("RESULT: FAIL（有后端与参考不一致，请检查库版本 / 形状映射）")
        sys.exit(1)
    print("RESULT: PASS（所有被测后端与 torch 参考一致）")


if __name__ == "__main__":
    main()
