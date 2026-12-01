#!/usr/bin/env python3
"""诊断 jepa_scratch_attn_pool run:
1) TB 关键标量整条轨迹,与 pairalign 同 step 对齐对比(看塌缩是否改善、loss 走势)
2) 用 pairalign ckpt 的 cfg 权重拆解 attn run.log 各 step 的 loss 加权贡献走势
"""
import os, re, sys
import torch
from tensorboard.backend.event_processing import event_accumulator

BASE = "/root/tf-logs"
RUNA = "jepa_scratch_pairalign"   # mean baseline
RUNB = "jepa_scratch_attn_pool"   # attn (current)
CKPT = "/root/autodl-tmp/jepa_autodl/runs/jepa_scratch_pairalign.pt"

def load(run):
    ea = event_accumulator.EventAccumulator(os.path.join(BASE, run),
        size_guidance={"scalars": 0})
    ea.Reload()
    return ea

print("="*70)
print("PART 1: TB 轨迹对比 (A=pairalign/mean, B=attn_pool)")
print("="*70)
eas = {RUNA: load(RUNA), RUNB: load(RUNB)}
avail = eas[RUNB].Tags().get("scalars", [])
KEYS = ["loss","align_gauss","align_std","align_var","pooled_std_img","pooled_std_txt",
        "z_std_img","z_std_txt","token_rank","token_ipr_img","token_ipr_txt",
        "cross_cos_sim","grad_norm","align_ema_v","psi_pooled_var","readout_unif",
        "pair_readout_align","align_weight","lr"]
series = {}
for r in (RUNA, RUNB):
    series[r] = {}
    for k in KEYS:
        cands = [t for t in eas[r].Tags().get("scalars", []) if t.endswith("/"+k) or t==k or ("/"+k+"_ema")]
        # 取非 ema 的最短
        cands = [c for c in cands if not c.endswith("_ema")]
        if cands:
            c = sorted(cands, key=len)[0]
            series[r][k] = {e.step: e.value for e in eas[r].Scalars(c)}
common = [k for k in KEYS if k in series[RUNA] and k in series[RUNB]]
print("共同 tags:", common)
stepsB = sorted(set().union(*[set(series[RUNB][k]) for k in common]))
print(f"B(attn) 进度: step {stepsB[0]}..{stepsB[-1]} ({len(stepsB)} pts)")
# 采样:每 25 步 + 首尾
def sample(steps, n=14):
    if len(steps) <= n: return steps
    idxs = [int(i*(len(steps)-1)/(n-1)) for i in range(n)]
    return [steps[i] for i in sorted(set(idxs))]
cmp_steps = sample(stepsB)
hdr = f"{'step':>5} | " + " | ".join(f"{k[:11]:^11}" for k in common)
print(hdr); print("-"*len(hdr))
for s in cmp_steps:
    def fmt(r,k):
        v = series[r][k].get(s)
        return f"{v:11.4f}" if v is not None else f"{'—':>11s}"
    rowA = " | ".join(fmt(RUNA,k) for k in common)
    rowB = " | ".join(fmt(RUNB,k) for k in common)
    print(f"{s:>5}A| {rowA}")
    print(f"{s:>5}B| {rowB}")

# 趋势摘要:B 首尾变化
print("\n--- B(attn) 首→尾 变化 ---")
for k in common:
    vals = series[RUNB][k]
    ks = sorted(vals)
    if ks:
        print(f"  {k:20s}: {vals[ks[0]]:.4f} -> {vals[ks[-1]]:.4f}  (step {ks[0]}->{ks[-1]})")

print()
print("="*70)
print("PART 2: loss 加权贡献拆解 (用 pairalign ckpt cfg 权重,attn 同配置)")
print("="*70)
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
cfg = ck["cfg"]
WKEYS = ["jepa_weight","recon_weight","cross_weight","align_weight",
    "align_var_weight","align_cov_weight","align_gauss_weight",
    "uniformity_weight","readout_unif_weight","pair_readout_align_weight",
    "gram_anchor_weight","cls_readout_weight","psi_readout_weight","psi_stop_weight",
    "psi_var_weight","psi_h_var_weight","psi_h_cov_weight","psi_pooled_var_weight",
    "psi_pooled_cov_weight","token_rank_weight","score_dsm_weight"]
w = {k: cfg.get(k) for k in WKEYS}
print("cfg 权重:")
for k,v in w.items():
    if v: print(f"  {k:28s}={v}")
aw_warmup = cfg.get("align_warmup_steps", 500)
print(f"  align_warmup_steps={aw_warmup}  (align_w 在 warmup 内爬坡, parts['align'] 是未加权 raw)")

log = open(os.path.join(BASE, RUNB, "run.log")).read()
pat = re.compile(r"step\s+(\d+)\s+\|\s+loss\s+([\d.]+)\s+\|\s+(.*?)\s+\|\s+p_anchor")
rows = []
for m in pat.finditer(log):
    parts = dict(re.findall(r"(\w+)=([-\d.eE+]+)", m.group(3)))
    rows.append((int(m.group(1)), float(m.group(2)), {k:float(v) for k,v in parts.items()}))
print(f"\n解析到 {len(rows)} 个 step 行。各主要加权贡献走势(weight*raw):")
# 算 align_w 爬坡: warmup 内 align_w = align_weight * step/warmup (近似线性)
def align_w(step):
    aw = w.get("align_weight") or 0
    if aw and aw_warmup and step < aw_warmup:
        return aw * step / aw_warmup
    return aw
track = ["loss","align_main","recon_txt","cross_txt","align_gauss","align_var",
         "readout_unif","pair_readout_align","psi_var","psi_h_var","psi_pooled_var",
         "psi_pooled_cov","token_rank","score_dsm","psi_h_cov"]
print(f"{'step':>5} | " + " | ".join(f"{t[:9]:>9}" for t in track))
for step, total, parts in rows:
    c = {}
    c["loss"] = total
    c["align_main"] = align_w(step) * parts.get("align",0)
    c["recon_txt"] = (w.get("recon_weight") or 0)*parts.get("recon_txt",0)
    c["cross_txt"] = (w.get("cross_weight") or 0)*parts.get("cross_txt",0)
    c["align_gauss"] = (w.get("align_gauss_weight") or 0)*parts.get("align_gauss",0)
    c["align_var"] = (w.get("align_var_weight") or 0)*parts.get("align_var",0)
    c["readout_unif"] = (w.get("readout_unif_weight") or 0)*parts.get("readout_unif",0)
    c["pair_readout_align"] = (w.get("pair_readout_align_weight") or 0)*parts.get("pair_readout_align",0)
    c["psi_var"] = (w.get("psi_var_weight") or 0)*parts.get("psi_var",0)
    c["psi_h_var"] = (w.get("psi_h_var_weight") or 0)*parts.get("psi_h_var",0)
    c["psi_pooled_var"] = (w.get("psi_pooled_var_weight") or 0)*parts.get("psi_pooled_var",0)
    c["psi_pooled_cov"] = (w.get("psi_pooled_cov_weight") or 0)*parts.get("psi_pooled_cov",0)
    c["token_rank"] = (w.get("token_rank_weight") or 0)*parts.get("token_rank",0)
    c["score_dsm"] = (w.get("score_dsm_weight") or 0)*parts.get("score_dsm",0)
    c["psi_h_cov"] = (w.get("psi_h_cov_weight") or 0)*parts.get("psi_h_cov",0)
    print(f"{step:>5} | " + " | ".join(f"{c[t]:9.3f}" for t in track))
print("\n[done]")
