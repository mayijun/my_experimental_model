"""Dump step-by-step trajectory of collapse/align/ABCD metrics from tfevents."""
import argparse
import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main(argv=None):
    parser = argparse.ArgumentParser(description="Dump TensorBoard 反塌缩/对齐指标的逐步轨迹")
    parser.add_argument("events_file", help="TensorBoard events 文件或日志目录")
    args = parser.parse_args(argv)

    path = Path(args.events_file)
    if not path.exists():
        print(f"error: events 文件或目录不存在: {path}", file=sys.stderr)
        return 1

    ea = EventAccumulator(str(path), size_guidance={"scalars": 0})
    ea.Reload()
    tags = set(ea.Tags().get("scalars", []))

    want = ["train/loss", "train/z_std_img", "train/z_std_txt",
            "train/token_ipr_img", "train/align", "train/align_spectral",
            "train/escape_loss", "train/grad_norm"]

    data = {}
    for t in want:
        if t in tags:
            values = [(e.step, e.value) for e in ea.Scalars(t)]
            if values:
                data[t] = values

    # union of steps
    steps = sorted({s for vs in data.values() for s, _ in vs})
    if not data or not steps:
        print("(no requested scalar data or logged steps found)")
        return 0

    print(f"step range: {steps[0]}..{steps[-1]} ({len(steps)} logged)")
    header = "step  " + "  ".join(
        t.replace("train/", "")[:12].rjust(12) for t in want if t in data
    )
    print(header)
    for s in steps:
        row = [f"{s:5d}"]
        for t in want:
            if t in data:
                d = dict(data[t])
                v = d.get(s)
                row.append(f"{v:12.4f}" if v is not None else " " * 12)
        print("  ".join(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
