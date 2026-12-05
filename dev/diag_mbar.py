#!/usr/bin/env python3
"""只读：dump checkpoint 中增量记忆 M̄ 的矩状态，验证压缩门控是否健康。

通用诊断工具：ckpt 路径作为唯一参数，不绑定任何 run。对每个 (modality, space)
打印各尺度 (window / ema_fast / ema_slow / calib) 的 n、每维 std 均值、gauss、
有效秩占比 (eff_rank/d)，token 槽另打印 G 与 trW/trC、trB/trC，并标记
NaN/Inf 与 window↔ema_slow 的均值漂移。未知 W/G 明确标记，不用零 W 伪造 B。

远程：scp 到 /tmp 后 /root/JEPA/.venv/bin/python /tmp/diag_mbar.py <ckpt>
"""
import argparse
import sys
from pathlib import Path

import torch


def eff_rank_ratio(C):
    """C: [d,d] 中心化 Gram (psd)。返回 (参与比 eff_rank, 数值秩)。"""
    ev = torch.linalg.eigvalsh(C.double()).clamp_min(0.0)
    s = ev.sum()
    if s <= 0:
        return 0.0, 0
    eff = (s * s / (ev * ev).sum().clamp_min(1e-30)).item()
    return eff, int((ev > 1e-6).sum().item())


def stats(n, C):
    n = float(n)
    d = C.size(0)
    var = C.diagonal() / max(n, 1.0)
    std = var.clamp_min(0.0).sqrt()
    gauss = ((var - 1.0) ** 2).mean().item()
    eff, rank = eff_rank_ratio(C)
    return dict(n=n, std_mean=float(std.mean()), gauss=gauss,
                eff_rank_ratio=eff / d, rank=rank)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Dump checkpoint 中增量记忆 M̄ 的矩状态")
    parser.add_argument("ckpt", help="checkpoint 路径")
    args = parser.parse_args(argv)

    path = Path(args.ckpt)
    if not path.is_file():
        print(f"error: checkpoint 文件不存在: {path}", file=sys.stderr)
        return 1

    ck = torch.load(path, map_location="cpu", weights_only=False)
    mb = ck.get("memory_bank")
    step = ck.get("step")
    print(f"== {path}  step={step}  memory_bank entries: {0 if mb is None else len(mb)}")
    if not mb:
        print("  (no memory_bank in ckpt)")
        return 0

    groups = {}
    for full in mb:
        if full.startswith("__bank__::"):
            continue
        mod, sp, field = full.split("::", 2)
        groups.setdefault((mod, sp), {})[field] = mb[full]

    any_nan = False
    for (mod, sp) in sorted(groups):
        ent = groups[(mod, sp)]
        print(f"\n[{mod}::{sp}]  d={ent['window_C'].size(0)}")
        for scale in ("window", "ema_fast", "ema_slow", "calib"):
            n = ent.get(f"{scale}_n")
            C = ent.get(f"{scale}_C")
            if n is None or float(n) == 0:
                print(f"  {scale:10s} n=0 (empty)")
                continue
            nan = bool(torch.isnan(C).any() or torch.isinf(C).any()
                       or torch.isnan(n).any())
            any_nan = any_nan or nan
            s = stats(n, C)
            print(f"  {scale:10s} n={s['n']:10.1f}  std_mean={s['std_mean']:.4f}  "
                  f"gauss={s['gauss']:.4f}  eff_rank/d={s['eff_rank_ratio']:.4f}  "
                  f"rank={s['rank']}" + ("  <-- NaN/Inf!" if nan else ""))
            if sp == "token":
                known = bool(ent.get(f"{scale}_within_valid",
                                     torch.tensor(False)).item())
                if known and f"{scale}_W" in ent and f"{scale}_G" in ent:
                    W = ent[f"{scale}_W"].float()
                    B = C.float() - W
                    trC = C.float().diagonal().sum().clamp_min(1e-12)
                    frac_w = (W.diagonal().sum() / trC).item()
                    frac_b = (B.diagonal().sum() / trC).item()
                    print(f"  {'':10s} G={float(ent[f'{scale}_G']):10.2f}  "
                          f"trW/trC={frac_w:.4f}  trB/trC={frac_b:.4f}"
                          + ("  (EMA 分数计数/混合摘要)" if scale.startswith("ema") else ""))
                else:
                    print(f"  {'':10s} sequence W/G=unknown "
                          "(legacy/v2 或扁平行观测；不能用 B=C-W)")
        wn, en = ent.get("window_n"), ent.get("ema_slow_n")
        if wn is not None and en is not None and float(wn) > 0 and float(en) > 0:
            drift = float((ent["window_mu"] - ent["ema_slow_mu"]).norm())
            print(f"  drift ||mu_window - mu_ema_slow|| = {drift:.4e}")

    print("\n(no NaN/Inf in memory_bank)" if not any_nan
          else "\n*** NaN/Inf detected in memory_bank ***")
    return 0


if __name__ == "__main__":
    sys.exit(main())
