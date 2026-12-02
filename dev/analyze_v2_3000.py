"""一次性 master 分析：tfevents 采样轨迹 + ckpt 参数健康 + Adafactor 死参数。
只读；远程运行（ckpt 不下载）。用法: python dev/analyze_v2_3000.py <events> <ckpt>
"""
import sys, collections, math
import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

events, CKPT = sys.argv[1], sys.argv[2]

# ============ 1. tfevents 采样轨迹 ============
ea = EventAccumulator(events, size_guidance={"scalars": 0})
ea.Reload()
tags = set(ea.Tags().get("scalars", []))

want = ["train/loss", "train/jepa", "train/recon_img", "train/recon_txt",
        "train/cross_img", "train/cross_txt", "train/align", "train/var",
        "train/align_gauss", "train/align_ema_var", "train/align_ema_v",
        "train/z_std_img", "train/z_std_txt", "train/pooled_std_img", "train/pooled_std_txt",
        "train/health_s_img", "train/health_s_txt",
        "train/token_rank", "train/token_ipr_img", "train/token_ipr_txt",
        "train/rate", "train/rate_i", "train/rate_t",
        "train/lambda_rate_i", "train/lambda_rate_t",
        "train/calib_align", "train/summary_align",
        "train/grad_norm", "train/psi_gen", "train/psi_consist",
        "train/p_anchor", "train/score_anchor"]

data = {}
for t in want:
    if t in tags:
        d = dict((e.step, e.value) for e in ea.Scalars(t))
        data[t] = d
all_steps = sorted({s for d in data.values() for s in d})
print(f"=== tfevents: {len(all_steps)} logged steps, range {all_steps[0]}..{all_steps[-1]} ===")
missing = [t for t in want if t not in data]
if missing:
    print(f"  [absent tags] {missing}")

# 采样点：每100步 + S2/S3 门控边界
sample = set(range(0, all_steps[-1]+1, 100))
for b in [1340, 1350, 1360, 1380, 1400, 1640, 1650, 1660, 1700]:
    sample.add(b)
sample = sorted(s for s in sample if s <= all_steps[-1])

short = {"train/":"", "lambda_rate_":"λ_", "health_s_":"hs_", "z_std_":"zs_",
         "pooled_std_":"ps_", "token_ipr_":"tipr_", "align_ema_":"aem_",
         "summary_align":"sumal", "calib_align":"calal", "grad_norm":"gnorm",
         "score_anchor":"sc_anc", "p_anchor":"p_anc"}
def shortname(t):
    s = t.replace("train/", "")
    for k, v in short.items():
        s = s.replace(k, v)
    return s[:10]

cols = [t for t in want if t in data]
hdr = "step  " + " ".join(shortname(t).rjust(10) for t in cols)
print(hdr)
for s in sample:
    row = [f"{s:5d}"]
    for t in cols:
        v = data[t].get(s)
        row.append(f"{v:10.4f}" if v is not None else " " * 10)
    print("  ".join(row))

# 关键指标首尾对比 + 是否单调/激活
print("\n=== 关键指标首尾对比 ===")
for t in ["train/loss", "train/align", "train/align_gauss", "train/align_ema_var",
          "train/align_ema_v", "train/z_std_img", "train/z_std_txt",
          "train/pooled_std_img", "train/pooled_std_txt", "train/token_rank",
          "train/token_ipr_img", "train/token_ipr_txt",
          "train/health_s_img", "train/health_s_txt",
          "train/rate_i", "train/rate_t", "train/lambda_rate_i", "train/lambda_rate_t",
          "train/calib_align", "train/summary_align", "train/grad_norm",
          "train/psi_gen", "train/psi_consist", "train/p_anchor"]:
    if t in data:
        vs = data[t]
        first_s, last_s = all_steps[0], all_steps[-1]
        # 取最近已记录值
        fk = min(vs, key=lambda x: abs(x-first_s)); lk = max(vs)
        print(f"  {t:28s} step{fk:5d}={vs[fk]:+.4f}  ->  step{lk:5d}={vs[lk]:+.4f}  (Δ={vs[lk]-vs[fk]:+.4f})")

# ============ 2. ckpt 参数健康 ============
print("\n\n############ CHECKPOINT PARAM HEALTH ############")
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
sd = ck["model"]; cfg = ck.get("cfg", {}); step = ck.get("step", "?")
print(f"=== {CKPT}  step={step} ===")
print("--- cfg ABCD/反塌缩关键项 ---")
for k in ["preset","rho_compress","rho_health_enabled","rho_rate_adaptive",
          "rho_rate_weight_i","rho_rate_weight_t","rho_health_kappa",
          "calib_enabled","calib_var_weight","summary_align_weight",
          "align_var_weight","align_cov_weight","align_gauss_weight",
          "align_ema_weight","align_normalize","batch_size","lr","steps",
          "curriculum_enabled","curriculum_rho_start","curriculum_s3_start",
          "skip_bootstrap"]:
    if k in cfg: print(f"  {k} = {cfg[k]}")

print("\n--- 全局健康 ---")
n_tensors=len(sd); n_nan=n_inf=0; total_elems=0; dtype_count=collections.Counter()
for k,v in sd.items():
    if not isinstance(v, torch.Tensor): continue
    dtype_count[str(v.dtype)]+=1; total_elems+=v.numel()
    if not torch.is_floating_point(v): continue
    if torch.isnan(v).any(): n_nan+=1
    if torch.isinf(v).any(): n_inf+=1
print(f"  tensors={n_tensors}  total_elems={total_elems/1e6:.1f}M  dtypes={dict(dtype_count)}")
print(f"  NaN tensors={n_nan}  Inf tensors={n_inf}")

print("\n--- 按模块前缀 2D weight 统计 (abs-mean / std / ||W||_F / near-zero) ---")
groups=collections.defaultdict(list)
for k,v in sd.items():
    if isinstance(v,torch.Tensor) and v.ndim==2 and k.endswith("weight"):
        groups[k.split(".")[0]].append((k,v))
for pref,lst in sorted(groups.items()):
    absm=std=ne=0.0; nm=0.0; dead=0
    for k,v in lst:
        tf=v.detach().float(); e=tf.numel()
        absm+=tf.abs().mean().item()*e; std+=tf.std().item()*e; nm+=tf.norm().item()**2; ne+=e
        if tf.norm().item()<1e-6: dead+=1
    absm/=ne; std/=ne; nm=math.sqrt(nm)
    print(f"  [{pref:26s}] mats={len(lst):4d} elems={ne/1e6:7.1f}M  absm={absm:.3e} std={std:.3e} ||W||={nm:.3f} dead={dead}")

# 关键层 SVD
def find_keys(sub): return [k for k in sd if sub in k and isinstance(sd[k],torch.Tensor) and sd[k].ndim==2]
def svd(label, keys, topk=10):
    if not keys: print(f"  [{label}] (none)"); return
    print(f"\n--- SVD: {label} ({len(keys)}) ---")
    for k in keys[:6]:
        W=sd[k].detach().float()
        try: s=torch.linalg.svdvals(W)
        except Exception as e: print(f"  {k}: svd fail {e}"); continue
        s=s.sort(descending=True).values
        s1=s[0].item() if len(s) else 0
        cum=torch.cumsum(s**2,0); tot=cum[-1].item() if len(cum) else 0
        eff=(cum<=0.99*tot).sum().item()+1 if tot>0 else len(s)
        top=",".join(f"{x:.3f}" for x in s[:topk].tolist())
        print(f"  {k:52s} {tuple(W.shape)} s1={s1:.3e} rank99={eff}/{len(s)} [{top}]")
svd("embed/proj", find_keys("embed.")[:4]+find_keys("proj")[:4])
svd("cls_readout", find_keys("cls_readout"))
last_blk=max([int(k.split(".")[2]) for k in sd if k.startswith("shared_online.blocks.") and len(k.split("."))>2 and k.split(".")[2].isdigit()], default=-1)
if last_blk>=0:
    svd(f"block{last_blk}", [k for k in sd if f"blocks.{last_blk}." in k and k.endswith("weight") and sd[k].ndim==2][:8])

# ============ 3. Adafactor 死参数（row_var/col_var/variance） ============
print("\n--- optimizer Adafactor 二阶矩死参数 ---")
opt=ck.get("optimizer",{})
state=opt.get("state",{}) if isinstance(opt,dict) else {}
pg=opt.get("param_groups",[])
print(f"  param_groups={len(pg)}  state_entries={len(state)}")
for i,g in enumerate(pg):
    print(f"  group{i}: n={len(g.get('params',[]))} lr={g.get('lr')} name={g.get('name','?')}")
dead=alive=no_state=0; norms=[]
for pid,st in state.items():
    if not isinstance(st,dict): no_state+=1; continue
    sq=None
    for cand in ["row_var","col_var","variance","exp_avg_sq","v"]:
        if cand in st and isinstance(st[cand],torch.Tensor):
            sq=st[cand]; break
    if sq is None: no_state+=1; continue
    nm=sq.detach().float().norm().item(); norms.append(nm)
    if nm<1e-12: dead+=1
    else: alive+=1
print(f"  with_moment={alive+dead} dead(≈0)={dead} alive={alive} no_state_tensor={no_state}")
if norms:
    arr=np.array(norms)
    print(f"  ||2nd_moment|| min={arr.min():.3e} med={np.median(arr):.3e} max={arr.max():.3e}")
    print(f"  <1e-10:{(arr<1e-10).sum()} <1e-8:{(arr<1e-8).sum()} <1e-6:{(arr<1e-6).sum()} <1e-4:{(arr<1e-4).sum()} of {len(arr)}")
print("\n[done]")
