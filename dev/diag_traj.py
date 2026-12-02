"""Dump step-by-step trajectory of collapse/align/ABCD metrics from tfevents."""
import sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

path = sys.argv[1]
ea = EventAccumulator(path, size_guidance={"scalars": 0})
ea.Reload()
tags = set(ea.Tags().get("scalars", []))

want = ["train/loss", "train/z_std_img", "train/z_std_txt",
        "train/health_s_img", "train/health_s_txt",
        "train/token_rank", "train/align", "train/align_gauss",
        "train/align_ema_var", "train/rate", "train/rate_i", "train/rate_t",
        "train/calib_align", "train/summary_align",
        "train/lambda_rate_i", "train/lambda_rate_t", "train/grad_norm"]

data = {}
for t in want:
    if t in tags:
        data[t] = [(e.step, e.value) for e in ea.Scalars(t)]

# union of steps
steps = sorted({s for vs in data.values() for s, _ in vs})
print(f"step range: {steps[0]}..{steps[-1]} ({len(steps)} logged)")
header = "step  " + "  ".join(t.replace("train/", "")[:12].rjust(12) for t in want if t in data)
print(header)
for s in steps:
    row = [f"{s:5d}"]
    for t in want:
        if t in data:
            d = dict(data[t])
            v = d.get(s)
            row.append(f"{v:12.4f}" if v is not None else " " * 12)
    print("  ".join(row))
