#!/usr/bin/env python3
"""正确拉取 TB 关键标量真实轨迹,attn vs pairalign 同 step 对齐。"""
import os
from tensorboard.backend.event_processing import event_accumulator

BASE = "/root/tf-logs"
RUNA = "jepa_scratch_pairalign"
RUNB = "jepa_scratch_attn_pool"
KEYS = ["loss","align_gauss","align_std","align_var","pooled_std_img","pooled_std_txt",
        "z_std_img","z_std_txt","token_rank","token_ipr_img","cross_cos_sim",
        "grad_norm","align_ema_v","psi_pooled_var"]

def load(run):
    ea = event_accumulator.EventAccumulator(os.path.join(BASE, run),
        size_guidance={"scalars": 0})
    ea.Reload()
    return ea

eas = {RUNA: load(RUNA), RUNB: load(RUNB)}
series = {}
for r in (RUNA, RUNB):
    tags = eas[r].Tags().get("scalars", [])
    series[r] = {}
    for k in KEYS:
        full = "train/" + k
        if full in tags:
            series[r][k] = {e.step: e.value for e in eas[r].Scalars(full)}
common = [k for k in KEYS if k in series[RUNA] and k in series[RUNB]]
stepsB = sorted(set().union(*[set(series[RUNB][k]) for k in common]))
print(f"B(attn) 进度: step {stepsB[0]}..{stepsB[-1]} ({len(stepsB)} pts)")
# 每 20 步采样 + 首尾
def sample(steps, n=16):
    if len(steps) <= n: return steps
    return [steps[int(i*(len(steps)-1)/(n-1))] for i in range(n)]
cmp = sample(stepsB)
print("\n=== 对齐轨迹 (A=pairalign/mean, B=attn_pool) ===")
for k in common:
    print(f"\n--- {k} ---")
    print(f"{'step':>5} | {'A(mean)':>10} | {'B(attn)':>10} | {'B-A':>9}")
    for s in cmp:
        va = series[RUNA][k].get(s); vb = series[RUNB][k].get(s)
        if va is None or vb is None: continue
        print(f"{s:>5} | {va:10.4f} | {vb:10.4f} | {vb-va:>9.4f}")
# 首尾变化
print("\n=== B(attn) 首→尾 ===")
for k in common:
    vals = series[RUNB][k]; ks = sorted(vals)
    print(f"  {k:18s}: {vals[ks[0]]:.4f} -> {vals[ks[-1]]:.4f}")
print("\n=== A(mean) 同期首→尾(同 step 范围) ===")
for k in common:
    vals = series[RUNA][k]; ks = [s for s in sorted(vals) if s <= stepsB[-1]]
    if ks: print(f"  {k:18s}: {vals[ks[0]]:.4f} -> {vals[ks[-1]]:.4f}  (step {ks[0]}->{ks[-1]})")
