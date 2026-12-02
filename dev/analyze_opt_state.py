"""探查 optimizer param_groups 结构，找 pid->参数名映射，并按模块统计梯度二阶矩强弱。"""
import argparse, collections
import numpy as np
import torch

_ap = argparse.ArgumentParser(
    description="探查 optimizer param_groups 结构与梯度二阶矩强弱（只读；从 ckpt 的 optimizer 字段读取）")
_ap.add_argument("checkpoint", help="checkpoint 路径（.pt，须含 optimizer 字段）")
CKPT = _ap.parse_args().checkpoint
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
opt = ck["optimizer"]; pgs = opt["param_groups"]; state = opt["state"]

print("=== param_groups 结构 ===")
for gi, g in enumerate(pgs):
    print(f"--- group{gi}: keys={list(g.keys())} n_params={len(g.get('params', []))} ---")
    ps = g.get("params", [])
    print(f"  params[0] type={type(ps[0]).__name__}  value={ps[0] if isinstance(ps[0], int) else 'tensor'}")
    for k in g:
        if k == "params":
            continue
        v = g[k]
        if isinstance(v, list):
            print(f"  {k}: list len={len(v)}  sample={v[:4]}")
        else:
            print(f"  {k}: {v}")

# 建 pid -> name 映射（若 group 存了 names 与 params 同序）
pid2name = {}
for g in pgs:
    ps = g.get("params", [])
    names = g.get("names") or g.get("param_names") or []
    if len(names) == len(ps):
        for pid, nm in zip(ps, names):
            pid2name[pid] = nm
print(f"\n=== pid2name 映射到 {len(pid2name)} / {len(state)} 个 state entries ===")
if not pid2name:
    # 退而求其次：按 group 顺序 + state key 顺序推断不了，打印未命名
    print("  (无 names 列表，无法精确映射；下面按 group 聚合)")

# 按模块前缀聚合二阶矩范数
def mom_norm(st):
    moms = [v for v in st.values() if isinstance(v, torch.Tensor) and torch.is_floating_point(v) and v.numel() > 1]
    if not moms:
        return None
    return float(np.mean([m.float().norm().item() for m in moms]))

agg = collections.defaultdict(list)
for pid, st in state.items():
    if not isinstance(st, dict):
        continue
    nm = pid2name.get(pid)
    pref = nm.split(".")[0] if nm else "unknown"
    n = mom_norm(st)
    if n is not None:
        agg[pref].append((nm, n))

print("\n=== 按模块前缀：二阶矩范数（梯度强度代理）===")
print(f"  {'prefix':28s} {'n':>5s}  {'min':>10s}  {'median':>10s}  {'max':>10s}  {'mean':>10s}")
for pref in sorted(agg):
    arr = np.array([x[1] for x in agg[pref]])
    print(f"  {pref:28s} {len(arr):5d}  {arr.min():10.3e}  {np.median(arr):10.3e}  {arr.max():10.3e}  {arr.mean():10.3e}")

# 二阶矩最弱的 20 个参数（可能塌缩不动点 / 梯度消失）
print("\n=== 二阶矩最弱的 25 个参数（梯度≈消失候选）===")
flat = [(nm, n, pref) for pref, lst in agg.items() for nm, n in lst]
flat.sort(key=lambda x: x[1])
for nm, n, pref in flat[:25]:
    print(f"  {n:10.3e}  [{pref:22s}] {nm}")

print("\n=== 二阶矩最强的 15 个参数 ===")
for nm, n, pref in flat[-15:]:
    print(f"  {n:10.3e}  [{pref:22s}] {nm}")

# 按 param_group 聚合（group 有 name + params pid 列表）
print("\n=== 按 param_group 聚合二阶矩（梯度强度）===")
print(f"  {'grp':>3s} {'name':14s} {'lr':>8s} {'n':>5s}  {'min':>10s}  {'median':>10s}  {'max':>10s}  {'mean':>10s}  {'dead<1e-12':>11s}")
for gi, g in enumerate(pgs):
    pids = g.get("params", [])
    gname = str(g.get("name", "?"))
    vals = []
    for pid in pids:
        st = state.get(pid)
        if isinstance(st, dict):
            n = mom_norm(st)
            if n is not None:
                vals.append(n)
    if not vals:
        print(f"  {gi:>3d} {gname:14s} {g.get('lr'):>8} {len(pids):>5d}  (no state)")
        continue
    arr = np.array(vals)
    dead = int((arr < 1e-12).sum())
    print(f"  {gi:>3d} {gname:14s} {g.get('lr'):>8} {len(pids):>5d}  {arr.min():10.3e}  {np.median(arr):10.3e}  {arr.max():10.3e}  {arr.mean():10.3e}  {dead:>11d}")
print("[done]")
