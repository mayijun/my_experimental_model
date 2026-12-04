"""通用：对比两个 tfevents run 的标量轨迹（按 step 对齐）。
用法: python dev/compare_runs.py <events1> <events2> [name1 name2]
只读分析，不改代码。用于归档诊断 / 反塌缩判定 / 梯度有效性。
"""
import argparse
import bisect
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("events1", help="第一个 tfevents 文件或目录")
_ap.add_argument("events2", help="第二个 tfevents 文件或目录")
_ap.add_argument("name1", nargs="?", default="run1", help="第一个 run 的显示名")
_ap.add_argument("name2", nargs="?", default="run2", help="第二个 run 的显示名")
_args = _ap.parse_args()
e1, e2, n1, n2 = _args.events1, _args.events2, _args.name1, _args.name2

def load(p):
    ea = EventAccumulator(p, size_guidance={"scalars": 0}); ea.Reload()
    tags = set(ea.Tags().get("scalars", []))
    d = {}
    for t in tags:
        d[t] = dict((e.step, e.value) for e in ea.Scalars(t))
    return d, tags

d1, t1 = load(e1); d2, t2 = load(e2)
s1 = sorted({s for dd in d1.values() for s in dd}); s2 = sorted({s for dd in d2.values() for s in dd})
if not s1 or not s2:
    raise SystemExit("至少一个事件文件没有标量 step，无法比较")
print(f"=== {n1}: {len(s1)} steps [{s1[0]}..{s1[-1]}] | {n2}: {len(s2)} steps [{s2[0]}..{s2[-1]}] ===")

# 对比指标（反塌缩 + 梯度 + ABCD）
metrics = ["train/loss", "train/align", "train/align_gauss", "train/align_ema_var",
           "train/align_ema_v", "train/z_std_img", "train/z_std_txt",
           "train/pooled_std_img", "train/pooled_std_txt",
           "train/health_s_img", "train/health_s_txt",
           "train/token_rank", "train/token_ipr_img", "train/token_ipr_txt",
           "train/rate_i", "train/rate_t", "train/lambda_rate_i", "train/lambda_rate_t",
           "train/calib_align", "train/summary_align", "train/grad_norm",
           "train/psi_gen", "train/psi_consist", "train/p_anchor"]
metrics = [m for m in metrics if m in t1 or m in t2]

def val_at(d, steps, s):
    if not steps: return None
    i = bisect.bisect_right(steps, s) - 1
    return d[steps[i]] if i >= 0 else None

# 共同范围采样
common_end = min(s1[-1], s2[-1])
sample = sorted(set([0, 25, 50, 100, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250] +
                    list(range(0, common_end + 1, 250))))
sample = [s for s in sample if s <= common_end]

def short(t): return t.replace("train/", "").replace("lambda_rate_", "λ_").replace("health_s_", "hs_")\
    .replace("z_std_", "zs_").replace("pooled_std_", "ps_").replace("token_ipr_", "tipr_")\
    .replace("align_ema_", "aem_").replace("summary_align", "sumal").replace("calib_align", "calal")\
    .replace("grad_norm", "gnorm").replace("align_gauss", "agauss")

print(f"\n{'step':>5}  " + "  ".join(f"{short(m):>16}" for m in metrics))
for s in sample:
    row = [f"{s:5d}"]
    for m in metrics:
        v1 = val_at(d1.get(m, {}), sorted(d1.get(m, {}).keys()), s) if m in t1 else None
        v2 = val_at(d2.get(m, {}), sorted(d2.get(m, {}).keys()), s) if m in t2 else None
        if v1 is not None and v2 is not None:
            row.append(f"{v1:8.3f}/{v2:6.3f}")
        elif v1 is not None:
            row.append(f"{v1:8.3f}/{'--':>6}")
        elif v2 is not None:
            row.append(f"{'--':>8}/{v2:6.3f}")
        else:
            row.append(f"{'--':>8}/{'--':>6}")
    print("  ".join(row))
print(f"\n(格式: {n1}/{n2}，-- 表示该 run 无此标签)")

# 首尾趋势对比（各自范围内）
print("\n=== 首尾趋势（各自全程）===")
print(f"{'metric':22s}  {n1:>10s}->{n1+'_end':>10s} (Δ)   |   {n2:>10s}->{n2+'_end':>10s} (Δ)")
for m in metrics:
    def endpoints(d, steps):
        if not steps: return None, None
        return d[steps[0]], d[steps[-1]]
    a, b = endpoints(d1.get(m, {}), sorted(d1.get(m, {}).keys())) if m in t1 else (None, None)
    c, dd = endpoints(d2.get(m, {}), sorted(d2.get(m, {}).keys())) if m in t2 else (None, None)
    def fmt(x, y):
        if x is None: return f"{'--':>10s} {'--':>10s} {'--':>8s}"
        return f"{x:10.4f} {y:10.4f} {y-x:+8.4f}"
    print(f"{short(m):22s}  {fmt(a,b)}   |   {fmt(c,dd)}")

# 反塌缩 & 梯度有效性快速判定
print("\n=== 反塌缩 / 梯度有效性判定 ===")
def last(d, m, steps):
    return d[m][steps[-1]] if m in d and steps else None
for m, target, direction in [
    ("train/align_ema_v", 1.0, "应→1（方差不塌缩）"),
    ("train/z_std_img", None, "应上升"),
    ("train/z_std_txt", None, "应上升"),
    ("train/token_rank", None, "应>0 不降"),
    ("train/health_s_img", None, "追踪 spread"),
    ("train/align_gauss", 0.0, "应→0 下降"),
    ("train/grad_norm", None, "应>0 稳定（梯度活着）"),
]:
    v1e = last(d1, m, s1); v2e = last(d2, m, s2)
    print(f"  {short(m):12s} target={str(target):>5} {direction:18s} | {n1}_end={v1e if v1e is None else f'{v1e:.4f}'}  {n2}_end={v2e if v2e is None else f'{v2e:.4f}'}")
print("[done]")
