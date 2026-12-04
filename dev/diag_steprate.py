#!/usr/bin/env python3
"""只读：从 tfevents 提取 step_time 统计（吞吐 / 卡顿）+ 关键反塌缩曲线的阶段轨迹。

通用诊断工具：把 events 文件路径作为唯一参数传入，不绑定任何 run / ckpt。
远程运行：scp 到 /tmp 后
  /root/JEPA/.venv/bin/python /tmp/diag_steprate.py <events> [--stride N]
"""
import argparse
import statistics

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("events", help="tfevents 文件路径")
    ap.add_argument("--stride", type=int, default=100, help="轨迹采样步长")
    args = ap.parse_args()

    ea = EventAccumulator(args.events, size_guidance={"scalars": 0})
    ea.Reload()
    tags = set(ea.Tags().get("scalars", []))
    print(f"events: {args.events}")
    print(f"scalar tags: {len(tags)}")

    # ---------- 吞吐 / 卡顿 ----------
    t_tag = "train/step_time_ms"
    if t_tag in tags:
        evs = ea.Scalars(t_tag)
        vals = [e.value for e in evs]
        n = len(vals)
        vals_s = sorted(vals)
        mean = statistics.mean(vals)
        med = statistics.median(vals)
        mn, mx = min(vals), max(vals)
        p95 = vals_s[min(n - 1, int(n * 0.95))] if n else 0.0
        stall = [e for e in evs if e.value > 2 * med]
        print(f"\n=== step_time_ms (n={n}, 纯计算步：4 microbatch fwd/bwd + optim + EMA) ===")
        print(f"  mean={mean:8.1f}  median={med:8.1f}  min={mn:8.1f}  max={mx:8.1f}  p95={p95:8.1f}")
        print(f"  -> s/step  mean={mean/1000:5.2f}   median={med/1000:5.2f}")
        print(f"  -> steps/h (mean)={3600/(mean/1000):.0f}   (median)={3600/(med/1000):.0f}")
        if stall:
            print(f"  stalls (>2x median={2*med:.0f}ms): {len(stall)} 次")
            for e in stall[:25]:
                print(f"      step {e.step:5d}  {e.value:8.0f}ms  ({e.value/1000:.2f}s)")
        else:
            print("  stalls (>2x median): none")
        ips = "train/images_per_sec"
        if ips in tags:
            iv = [e.value for e in ea.Scalars(ips)]
            print(f"  images_per_sec: mean={statistics.mean(iv):.2f}  last={iv[-1]:.2f}  "
                  f"(=batch {iv[-1]*(mean/1000):.1f} equiv)")
    else:
        print("\n(no train/step_time_ms tag)")

    # ---------- 阶段轨迹 ----------
    want = [
        "train/loss", "train/align_spectral", "train/token_spectral",
        "train/escape_loss", "train/align_gauss",
        "train/token_ipr_img", "train/z_std_img", "train/z_std_txt",
        "train/pooled_std_img", "train/pooled_std_txt",
        "train/grad_norm", "train/lr", "train/ema_l2",
        "train/stage", "train/p_anchor",
    ]
    data = {t: {e.step: e.value for e in ea.Scalars(t)} for t in want if t in tags}
    steps = sorted({s for d in data.values() for s in d})
    if not steps:
        print("\n(no trajectory tags)")
        return
    s0, s1 = steps[0], steps[-1]
    grid = []
    cur = s0
    while cur <= s1:
        grid.append(cur)
        cur += args.stride
    if grid[-1] != s1:
        grid.append(s1)
    print(f"\n=== trajectory (stride={args.stride}, {len(grid)} pts; step {s0}..{s1}) ===")
    cols = [(t, t.replace("train/", "")[:11]) for t in want if t in data]
    print("step  " + " ".join(s.rjust(11) for _, s in cols))
    for s in grid:
        row = [f"{s:5d}"]
        for t, _ in cols:
            v = data[t].get(s)
            row.append(f"{v:11.4f}" if v is not None else " " * 11)
        print(" ".join(row))


if __name__ == "__main__":
    main()
