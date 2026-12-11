#!/usr/bin/env python3
"""只读：dump checkpoint 中增量记忆 M̄ 的矩状态并审计 W/G/B 与 EMA。

通用诊断工具：ckpt 路径是唯一必需参数，不绑定任何 run。对每个
(modality, space) × (window/ema_fast/ema_slow/calib) 输出 n、均值范数、
逐维 std 均值、gauss、PR/d、top1、rank99、数值秩上界和 PSD 负谱计数。
token 槽另输出 G、N-G、trW/trC、trB/trC、C-W-B 残差及 W/B 谱。

有限样本秩界只用于精确 window/calib：rank(W)<=min(d,N-G)，
rank(B)<=min(d,G-1)。EMA 的 N/G 是分数加权计数，W/B 是历史混合摘要，
只报告矩阵高度上界 d，不声称它们对应真实有限序列集合。

用法：
  PYTHONPATH=. .venv/bin/python dev/diag_mbar.py <ckpt> --json out.json
远程只需 torch；在 repo 根目录运行以便导入 dev.common.stats。
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dev.common.stats import covariance_spectrum  # noqa: E402

SCALES = ("window", "ema_fast", "ema_slow", "calib")


def _finite(value):
    if value is None:
        return None
    value = float(value)
    return value if value == value and abs(value) != float("inf") else None


def audit_matrix(C, n):
    result = covariance_spectrum(C, n)
    if result["valid"]:
        result["pr_over_d"] = _finite(result["pr_over_d"])
        result["top1_energy"] = _finite(result["top1_energy"])
        result["min_eigenvalue"] = _finite(result["min_eigenvalue"])
    return result


def audit_entry(mod, space, ent):
    d = int(ent["window_C"].size(0))
    entry = {"modality": mod, "space": space, "d": d, "scales": {}}
    for scale in SCALES:
        n_tensor = ent.get(f"{scale}_n")
        C = ent.get(f"{scale}_C")
        if n_tensor is None or C is None:
            continue
        n = float(n_tensor)
        if n == 0.0:
            entry["scales"][scale] = {"n": 0.0, "empty": True}
            continue
        C = C.float()
        mu = ent[f"{scale}_mu"].float()
        spectrum = audit_matrix(C, n)
        var = C.diagonal() / max(n, 1.0)
        std = var.clamp_min(0.0).sqrt()
        gauss = ((var - 1.0) ** 2).mean()
        finite = bool(torch.isfinite(C).all() and torch.isfinite(mu).all()
                      and torch.isfinite(n_tensor))
        record = {
            "n": n, "empty": False, "fractional_count": scale.startswith("ema"),
            "mu_l2": float(mu.norm()), "std_mean": float(std.mean()),
            "std_min": float(std.min()), "std_max": float(std.max()),
            "gauss": float(gauss), "finite": finite,
            "spectrum": spectrum,
        }
        if space == "token":
            known = bool(ent.get(f"{scale}_within_valid",
                                 torch.tensor(False)).item())
            W = ent.get(f"{scale}_W")
            G = ent.get(f"{scale}_G")
            if known and W is not None and G is not None:
                W = W.float()
                G_value = float(G)
                B = C - W
                trC = float(C.diagonal().sum())
                trW = float(W.diagonal().sum())
                trB = float(B.diagonal().sum())
                residual = C - W - B
                exact = scale in ("window", "calib")
                nu = n - G_value
                w_cap = (min(d, max(int(nu), 0)) if exact else d)
                b_cap = (min(d, max(int(G_value) - 1, 0)) if exact else d)
                record["sequence"] = {
                    "within_valid": True, "exact_finite_sample_decomposition": exact,
                    "g": G_value, "nu": nu,
                    "within_rank_cap": w_cap, "between_rank_cap": b_cap,
                    "trW_over_trC": trW / max(trC, 1e-12),
                    "trB_over_trC": trB / max(trC, 1e-12),
                    "trace_residual": trC - trW - trB,
                    "max_abs_C_minus_W_minus_B": float(residual.abs().max()),
                    "W_spectrum": audit_matrix(W, n),
                    "B_spectrum": audit_matrix(B, max(G_value, 1.0)),
                }
            else:
                record["sequence"] = {"within_valid": False}
        entry["scales"][scale] = record
    wn = ent.get("window_n")
    en = ent.get("ema_slow_n")
    if wn is not None and en is not None and float(wn) > 0 and float(en) > 0:
        entry["window_minus_ema_slow_mu_l2"] = float(
            (ent["window_mu"] - ent["ema_slow_mu"]).norm())
    if (float(ent.get("ema_fast_n", torch.tensor(0.0))) > 0
            and float(ent.get("ema_slow_n", torch.tensor(0.0))) > 0):
        entry["ema_fast_minus_slow_mu_l2"] = float(
            (ent["ema_fast_mu"] - ent["ema_slow_mu"]).norm())
    return entry


def _fmt(value, spec=".4f"):
    return format(float(value), spec) if value is not None else "nan"


def render(report):
    lines = [f"== {report['ckpt']}  step={report['step']}  "
             f"memory_bank entries: {report['entry_count']}"]
    if not report["entries"]:
        lines.append("  (no memory_bank entries in ckpt)")
    for entry in report["entries"]:
        lines.append(f"\n[{entry['modality']}::{entry['space']}] d={entry['d']}")
        for scale, s in entry["scales"].items():
            if s.get("empty"):
                lines.append(f"  {scale:10s} n=0 (empty)")
                continue
            sp = s["spectrum"]
            lines.append(
                f"  {scale:10s} n={s['n']:10.3f}"
                f"{'*' if s['fractional_count'] else ' '}"
                f" std={s['std_mean']:.4f} gauss={s['gauss']:.4f}"
                f" PR/d={_fmt(sp['pr_over_d'], '.5f')}"
                f" top1={_fmt(sp['top1_energy'])}"
                f" r99={sp['rank99']} cap={entry['d']}"
                f" minλ={_fmt(sp['min_eigenvalue'], '.2e')}"
                f" neg>{_fmt(sp.get('psd_tolerance'), '.1e')}:"
                f"{sp.get('psd_negative_count_above_tolerance')}"
                + ("  <-- nonfinite" if not s["finite"] else ""))
            seq = s.get("sequence")
            if seq and seq["within_valid"]:
                sw, sb = seq["W_spectrum"], seq["B_spectrum"]
                lines.append(
                    f"  {'':10s} G={seq['g']:.3f} N-G={seq['nu']:.3f}"
                    f" trW/C={seq['trW_over_trC']:.4f} trB/C={seq['trB_over_trC']:.4f}"
                    f" max|C-W-B|={seq['max_abs_C_minus_W_minus_B']:.2e}"
                    + ("  (fractional EMA mixture; caps=d only)"
                       if not seq["exact_finite_sample_decomposition"] else ""))
                lines.append(
                    f"  {'':10s} W: PR/d={_fmt(sw['pr_over_d'], '.5f')}"
                    f" r99={sw['rank99']} cap={seq['within_rank_cap']}"
                    f" minλ={_fmt(sw['min_eigenvalue'], '.2e')}"
                    f" | B: PR/d={_fmt(sb['pr_over_d'], '.5f')}"
                    f" r99={sb['rank99']} cap={seq['between_rank_cap']}"
                    f" minλ={_fmt(sb['min_eigenvalue'], '.2e')}")
            elif seq is not None:
                lines.append(f"  {'':10s} sequence W/G=unknown "
                             "(legacy/v2 或扁平行观测；不能用 B=C-W)")
        for key in ("window_minus_ema_slow_mu_l2", "ema_fast_minus_slow_mu_l2"):
            if key in entry:
                lines.append(f"  {key} = {entry[key]:.4e}")
    lines.append("\n* EMA n 是分数加权计数，不是独立 token/序列数。")
    lines.append("rank99 是达到 99% 谱能量所需方向数；cap 是代数秩上界，不是实际有效秩。")
    bad = [e for e in report["entries"] for s in e["scales"].values()
           if not s.get("empty") and not s.get("finite", True)]
    lines.append("(no non-finite memory_bank tensors)" if not bad
                 else f"*** {len(bad)} non-finite slots ***")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ckpt", help="checkpoint 路径")
    parser.add_argument("--json", dest="json_path", help="可选：保存机器可读完整审计")
    args = parser.parse_args(argv)
    path = Path(args.ckpt)
    if not path.is_file():
        print(f"error: checkpoint 文件不存在: {path}", file=sys.stderr)
        return 1
    ck = torch.load(path, map_location="cpu", weights_only=False)
    mb = ck.get("memory_bank")
    report = {"ckpt": str(path), "step": ck.get("step"),
              "entry_count": 0, "entries": []}
    if mb:
        groups = {}
        for full in mb:
            if full.startswith("__bank__::"):
                continue
            mod, sp, field = full.split("::", 2)
            groups.setdefault((mod, sp), {})[field] = mb[full]
        report["entry_count"] = len(groups)
        report["entries"] = [audit_entry(mod, sp, groups[(mod, sp)])
                             for mod, sp in sorted(groups)]
    text = render(report)
    print(text)
    if args.json_path:
        Path(args.json_path).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
