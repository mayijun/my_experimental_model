"""Read a TensorBoard events file and dump scalar progress + key anti-collapse metrics.

Usage:
  .venv/bin/python dev/diag_tfevents.py <events_file>
"""
import argparse
import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main(argv=None):
    parser = argparse.ArgumentParser(description="Dump TensorBoard 标量进度和关键反塌缩指标")
    parser.add_argument("events_file", help="TensorBoard events 文件或日志目录")
    args = parser.parse_args(argv)

    path = Path(args.events_file)
    if not path.exists():
        print(f"error: events 文件或目录不存在: {path}", file=sys.stderr)
        return 1

    ea = EventAccumulator(str(path), size_guidance={"scalars": 0})
    ea.Reload()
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
