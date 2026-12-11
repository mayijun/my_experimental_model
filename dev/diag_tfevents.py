"""Read a TensorBoard events file and dump scalar progress + key anti-collapse metrics.

Usage:
  .venv/bin/python dev/diag_tfevents.py <events_file>
"""
import argparse
import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def print_trajectory(ea):
    tags = set(ea.Tags().get("scalars", []))
    want = ["train/loss", "train/z_std_img", "train/z_std_txt",
            "train/token_ipr_img", "train/align", "train/align_spectral",
            "train/escape_loss", "train/grad_norm"]
    data = {t: [(e.step, e.value) for e in ea.Scalars(t)]
            for t in want if t in tags}
    data = {t: values for t, values in data.items() if values}
    steps = sorted({step for values in data.values() for step, _ in values})
    if not data or not steps:
        print("(no requested scalar data or logged steps found)")
        return 0
    print(f"step range: {steps[0]}..{steps[-1]} ({len(steps)} logged)")
    print("step  " + "  ".join(
        t.replace("train/", "")[:12].rjust(12) for t in want if t in data))
    for step in steps:
        row = [f"{step:5d}"]
        for tag in want:
            if tag in data:
                value = dict(data[tag]).get(step)
                row.append(f"{value:12.4f}" if value is not None else " " * 12)
        print("  ".join(row))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Dump TensorBoard 标量进度和关键反塌缩指标")
    parser.add_argument("events_file", help="TensorBoard events 文件或日志目录")
    parser.add_argument("--trajectory", action="store_true",
                        help="输出关键指标的逐步对齐表（原 diag_traj 功能）")
    args = parser.parse_args(argv)

    path = Path(args.events_file)
    if not path.exists():
        print(f"error: events 文件或目录不存在: {path}", file=sys.stderr)
        return 1

    ea = EventAccumulator(str(path), size_guidance={"scalars": 0})
    ea.Reload()
    if args.trajectory:
        return print_trajectory(ea)
    tags = ea.Tags().get("scalars", [])
    print(f"scalar tags: {len(tags)}")
    if not tags:
        print("(no scalars yet)")
        return 0

    # global max step
    max_step = 0
    per_tag_last = {}
    for t in tags:
        evs = ea.Scalars(t)
        if evs:
            max_step = max(max_step, evs[-1].step)
            per_tag_last[t] = (evs[-1].step, evs[-1].value, len(evs))
    print(f"max step seen: {max_step}")
    print(f"tags with data: {len(per_tag_last)}")

    key_tags = [
        "train/loss", "train/jepa", "train/recon_img", "train/recon_txt",
        "train/align", "train/align_spectral", "train/token_spectral",
        "train/escape_loss", "train/align_higher", "train/align_gauss",
        "train/z_std_img", "train/z_std_txt", "train/pooled_std_img",
        "train/pooled_std_txt", "train/token_ipr_img", "train/token_ipr_txt",
        "train/readout_cos_img", "train/align_std",
        "train/grad_norm", "train/lr",
    ]
    print("\n=== key metrics (last value @ step) ===")
    for t in key_tags:
        if t in per_tag_last:
            s, v, n = per_tag_last[t]
            print(f"  {t:28s} step={s:5d}  value={v:+.4f}  (n={n})")
        else:
            # try without train/ prefix
            alt = t.replace("train/", "")
            found = None
            for tt in tags:
                if tt.endswith("/" + alt) or tt == alt:
                    evs = ea.Scalars(tt)
                    if evs:
                        found = (tt, evs[-1].step, evs[-1].value)
                        break
            if found:
                print(f"  {t:28s} [tag={found[0]}] step={found[1]:5d} value={found[2]:+.4f}")
            else:
                print(f"  {t:28s} (absent)")

    print("\n=== loss trajectory (every ~250 steps) ===")
    for t in ["train/loss", "loss"]:
        if t in tags:
            evs = ea.Scalars(t)
            stride = max(1, len(evs) // 12)
            for e in evs[::stride][:15]:
                print(f"  step {e.step:5d}  loss={e.value:+.4f}")
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
