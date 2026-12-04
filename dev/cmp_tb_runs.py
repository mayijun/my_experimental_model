#!/usr/bin/env python3
"""对比两个 TB run 的关键标量在相同 step 上的取值。
远程：/root/JEPA/.venv/bin/python /tmp/cmp_tb.py <runA> <runB>
例：/tmp/cmp_tb.py jepa_scratch_pairalign jepa_scratch_attn_pool
"""
import argparse, os
from tensorboard.backend.event_processing import event_accumulator

_ap = argparse.ArgumentParser(description="对比两个 TensorBoard run 的关键标量在相同 step 上的取值")
_ap.add_argument("runA")
_ap.add_argument("runB")
_ap.add_argument("--base", default=os.environ.get("TB_LOGS_DIR", "/root/tf-logs"),
                 help="TB 日志根目录（runA/runB 是其下子目录）；默认 $TB_LOGS_DIR 或 /root/tf-logs")
_ns = _ap.parse_args()
RUNS = (_ns.runA, _ns.runB)
BASE = _ns.base
TAGS = ["align_gauss", "align_spectral", "token_spectral", "escape_loss",
        "align_std", "token_ipr_img", "readout_cos_img",
        "pooled_std_img", "pooled_std_txt", "z_std_img", "z_std_txt",
        "cross_cos_sim", "psi_pooled_var", "loss"]

def load(run):
    ea = event_accumulator.EventAccumulator(os.path.join(BASE, run),
        size_guidance={"scalars": 0})  # 0 = all
    ea.Reload()
    return ea

eas = {r: load(r) for r in RUNS}
# discover exact tag names (prefix)
for r in RUNS:
    avail = eas[r].Tags().get("scalars", [])
    print(f"\n### {r}: {len(avail)} scalar tags")
    # print matching candidates
    for t in TAGS:
        cands = [a for a in avail if t in a]
        print(f"  {t}: {cands[:3]}")

# align on common steps
series = {}
for r in RUNS:
    ea = eas[r]
    series[r] = {}
    for tag in TAGS:
        cands = [a for a in ea.Tags().get("scalars", []) if tag in a]
        if not cands:
            continue
        # prefer shortest match
        c = sorted(cands, key=len)[0]
        series[r][tag] = {e.step: e.value for e in ea.Scalars(c)}

common_tags = [t for t in TAGS if all(t in series[r] for r in RUNS)]
print("\n=== common tags:", common_tags)
for r in RUNS:
    steps = sorted(set().union(*[set(series[r][t]) for t in common_tags])) if common_tags else []
    print(f"  {r} step range: {steps[0] if steps else '-'}..{steps[-1] if steps else '-'} ({len(steps)} pts)")

# pick comparison steps: union, sample
all_steps = sorted(set().union(*[set(series[RUNS[0]].get(t,{})) for t in common_tags]) &
                    set().union(*[set(series[RUNS[1]].get(t,{})) for t in common_tags])) if common_tags else []
# sample up to 12
idxs = [0, len(all_steps)//8, len(all_steps)//4, 3*len(all_steps)//8, len(all_steps)//2,
        5*len(all_steps)//8, 3*len(all_steps)//4, 7*len(all_steps)//8, len(all_steps)-1]
idxs = sorted(set(i for i in idxs if 0 <= i < len(all_steps)))
cmp_steps = [all_steps[i] for i in idxs]

print(f"\n=== 对比 (共 {len(all_steps)} 共同 step,展示 {len(cmp_steps)} 个) ===")
hdr = f"{'step':>6} | " + " | ".join(f"{t[:14]:^14}" for t in common_tags)
print(hdr); print("-"*len(hdr))
for s in cmp_steps:
    rowA = " | ".join(f"{series[RUNS[0]][t].get(s, float('nan')):^14.4f}" for t in common_tags)
    rowB = " | ".join(f"{series[RUNS[1]][t].get(s, float('nan')):^14.4f}" for t in common_tags)
    print(f"{s:>6}A| {rowA}")
    print(f"{s:>6}B| {rowB}")
