"""诊断 checkpoint 权重健康度与塌缩迹象（dev 只读，不改生产）。

用法: python dev/analyze_ckpt_params.py /path/to/ckpt.pt
远程 CPU 加载；不构建完整模型（省内存），直接对 state_dict 张量统计。
"""
import argparse, collections, math
import torch
import numpy as np

_ap = argparse.ArgumentParser(
    description="checkpoint 权重健康度与塌缩迹象体检（只读；直接对 state_dict 统计，不构建模型，省内存）")
_ap.add_argument("checkpoint", help="checkpoint 路径（.pt）")
CKPT = _ap.parse_args().checkpoint

ck = torch.load(CKPT, map_location="cpu", weights_only=False)
sd = ck["model"]
cfg = ck.get("cfg", {})
step = ck.get("step", "?")
print(f"=== {CKPT}  step={step} ===")

# ---------- 1. cfg 关键项 ----------
print("\n--- cfg 关键项 ---")
for k in ["preset","dim","depth","heads","image_size","patch_size","alignment_method",
          "align_normalize","align_var_weight",  # 旧 ckpt 字段（已删除；新 ckpt 无，自动跳过）
          "escape_loss_weight","escape_loss_tau",  # 取代 align_var
          "spectral_reg","spectral_weight","higher_order_weight",
          "align_cov_weight","align_gauss_weight",
          "align_unif_weight","uniformity_temp","pair_readout_align_weight",
          "token_rank_weight","psi_pooled_var_weight","psi_pooled_cov_weight",
          "batch_size","grad_accum","optim"]:
    if k in cfg:
        print(f"  {k} = {cfg[k]}")

# ---------- 2. 全局健康 ----------
print("\n--- 全局健康 ---")
n_tensors = len(sd)
n_nan = n_inf = n_zero = 0
total_elems = 0
dtype_count = collections.Counter()
frozen = 0
for k, v in sd.items():
    if not isinstance(v, torch.Tensor):
        continue
    dtype_count[str(v.dtype)] += 1
    total_elems += v.numel()
    if not torch.is_floating_point(v):
        continue
    if torch.isnan(v).any(): n_nan += 1
    if torch.isinf(v).any(): n_inf += 1
print(f"  tensors={n_tensors}  total_elems={total_elems/1e6:.1f}M  dtypes={dict(dtype_count)}")
print(f"  NaN tensors={n_nan}  Inf tensors={n_inf}")

# ---------- 3. 按顶层模块前缀分组统计 ----------
print("\n--- 按模块前缀权重统计（仅含 'weight' 的 2D 张量: abs-mean / std / global-norm）---")
groups = collections.defaultdict(list)
for k, v in sd.items():
    if isinstance(v, torch.Tensor) and v.ndim == 2 and k.endswith("weight"):
        pref = k.split(".")[0]
        groups[pref].append((k, v))

def stat(t):
    tf = t.detach().float()
    return tf.abs().mean().item(), tf.std().item(), tf.norm().item(), tf.numel()

for pref, lst in sorted(groups.items()):
    absm, std, nm, ne = 0.0, 0.0, 0.0, 0
    n_dead = 0  # 近零权重矩阵（global-norm 极小）
    for k, v in lst:
        a, s, n, e = stat(v)
        absm += a*e; std += s*e; nm += n*n; ne += e
        if n < 1e-6: n_dead += 1
    absm /= ne; std /= ne; nm = math.sqrt(nm)
    print(f"  [{pref:28s}] mats={len(lst):4d} elems={ne/1e6:7.1f}M  "
          f"abs-mean={absm:.4e}  std={std:.4e}  ||W||_F={nm:.3f}  near-zero-mats={n_dead}")

# ---------- 4. 塌缩关键层奇异值谱 ----------
def find_keys(substr):
    return [k for k in sd if substr in k and isinstance(sd[k], torch.Tensor) and sd[k].ndim == 2]

def svd_report(label, keys, topk=12):
    if not keys:
        print(f"  [{label}] (none)")
        return
    print(f"\n--- SVD 谱: {label} ({len(keys)} 矩阵) ---")
    for k in keys[:8]:
        W = sd[k].detach().float()
        try:
            s = torch.linalg.svdvals(W)
        except Exception as e:
            print(f"  {k}: svd failed {e}"); continue
        s = s.sort(descending=True).values
        s1 = s[0].item() if len(s) else 0.0
        stail = s[1:].tolist() if len(s) > 1 else []
        # 有效秩:能量占比 99% 需要多少奇异值
        cumsum = torch.cumsum(s**2, 0)
        total = cumsum[-1].item() if len(cumsum) else 0.0
        eff = (cumsum <= 0.99*total).sum().item() + 1 if total > 0 else len(s)
        top = ", ".join(f"{x:.3f}" for x in s[:topk].tolist())
        print(f"  {k:55s} shape={tuple(W.shape)}  s1={s1:.3e}  rank99={eff}/{len(s)}  top=[{top}]")

svd_report("对齐投影 embed", find_keys("embed.") + [k for k in sd if "embed" in k and k.endswith("weight") and sd[k].ndim==2])
svd_report("CLS 读出头 cls_readout", find_keys("cls_readout"))
# 主干最后一层注意力输出 / 投影
last_blk = max([int(k.split(".")[2]) for k in sd if k.startswith("shared_online.blocks.") and k.split(".")[2].isdigit()], default=-1)
svd_report(f"主干最后一层 block{last_blk}", [k for k in sd if f"blocks.{last_blk}." in k and k.endswith("weight") and sd[k].ndim==2])
svd_report("mean_pool / 投影头", [k for k in sd if ("pool" in k.lower() or "proj" in k.lower()) and k.endswith("weight") and sd[k].ndim==2][:10])

# ---------- 5. optimizer 死参数检测 ----------
print("\n--- optimizer 死参数检测（梯度二阶矩 ≈ 0 = 长期无梯度）---")
opt = ck.get("optimizer", {})
state = opt.get("state", {}) if isinstance(opt, dict) else {}
pg = opt.get("param_groups", [])
print(f"  param_groups={len(pg)}  state_entries={len(state)}")
# 收集每个 group 的 params 数量
for i, g in enumerate(pg):
    pkeys = g.get("params", [])
    print(f"  group{i}: n_params={len(pkeys)}  lr={g.get('lr')}  keys_sample={list(g.keys())[:6]}")
# state 里找二阶矩范数
dead = 0; alive = 0; no_state = 0; total_sq = 0.0
sq_norms = []
for pid, st in state.items():
    if not isinstance(st, dict):
        no_state += 1; continue
    # Adafactor: 可能有 'exp_avg_sq' / 'v' / 'step' 等
    sq = None
    for cand in ["exp_avg_sq", "v", "exp_avg"]:
        if cand in st and isinstance(st[cand], torch.Tensor):
            sq = st[cand]; break
    if sq is None:
        no_state += 1; continue
    nm = sq.detach().float().norm().item()
    sq_norms.append(nm)
    total_sq += nm
    if nm < 1e-12: dead += 1
    else: alive += 1
print(f"  state-with-moment={alive+dead}  dead(≈0)={dead}  alive={alive}  no_state_tensor={no_state}")
if sq_norms:
    arr = np.array(sq_norms)
    print(f"  ||grad_2nd_moment||  min={arr.min():.3e}  median={np.median(arr):.3e}  max={arr.max():.3e}  sum={total_sq:.3e}")
    print(f"  分布: <1e-10:{(arr<1e-10).sum()}  <1e-8:{(arr<1e-8).sum()}  <1e-6:{(arr<1e-6).sum()}  <1e-4:{(arr<1e-4).sum()}  of {len(arr)}")
print("\n[done]")
