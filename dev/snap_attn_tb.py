#!/usr/bin/env python3
"""提取 attn run TB 关键标量的当前值(step100 快照)。"""
import sys, glob
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
RUN = sys.argv[1] if len(sys.argv) > 1 else "/root/tf-logs/jepa_scratch_attn_pool"
ea = EventAccumulator(RUN, size_guidance={"scalars": 0})
ea.Reload()
tags = ea.Tags().get("scalars", [])
want = ["loss","align_std","align_gauss","align_var","pooled_std","z_std","token_rank","readout_unif","psi_pooled_var","p_anchor","lr","align_w"]
print(f"run={RUN}  n_tags={len(tags)}")
matched = [t for t in tags if any(w in t for w in want)]
for t in sorted(matched):
    ev = ea.Scalars(t)
    if not ev: continue
    last = ev[-1]
    # 打印首/中/末
    pts = ev[::max(1,len(ev)//4)] + [ev[-1]]
    s = "  ".join(f"s{e.step}={e.value:.4f}" for e in pts[-4:])
    print(f"  {t:42s} last(s{last.step})={last.value:.4f}   {s}")
