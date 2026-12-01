#!/usr/bin/env python3
"""查三个 attn_pool.query 在 optimizer 中的归属(param_group/lr)+ 是否收到过梯度(二阶矩)。"""
import sys, torch
sys.path.insert(0, "/root/JEPA")

CKPT = "/root/autodl-tmp/jepa_autodl/runs/jepa_scratch_attn_pool.pt"
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
sd = ck["model"]
opt = ck["optimizer"]
step = ck.get("step")
print(f"step={step}  optimizer type={type(opt).__name__}")

# param_groups
groups = opt.get("param_groups", [])
print(f"\nparam_groups: {len(groups)}")
gname = []
for gi, g in enumerate(groups):
    names = [p for p in g.get("params", []) if "attn_pool.query" in p] if isinstance(g.get("params", [None])[0], str) else []
    print(f"  group{gi}: lr={g.get('lr')}  params(attn query)={names}  n_params={len(g.get('params',[]))}")
    gname.append(g.get("name", gi))

# state: key -> tensor
state = opt.get("state", {})
targets = ["image_online.attn_pool.query", "psi_layer.attn_pool.query", "text_online.attn_pool.query"]
print(f"\n--- optimizer state for each query (Adafactor 二阶矩) ---")
for t in targets:
    if t in state:
        s = state[t]
        print(f"\n  {t}: state keys = {list(s.keys())}")
        for k, v in s.items():
            if isinstance(v, torch.Tensor):
                print(f"     {k}: shape={tuple(v.shape)} dtype={v.dtype} abs-mean={v.float().abs().mean():.6e} max={v.float().abs().max():.6e}")
            else:
                print(f"     {k}: {v}")
    else:
        print(f"\n  {t}: NOT in optimizer state (可能被冻结/未更新)")

# 反查:哪些组包含这些 query(遍历 params)
print("\n--- 哪个 param_group 包含这些 query ---")
for gi, g in enumerate(groups):
    for p in g.get("params", []):
        for t in targets:
            if p == t:
                print(f"  {t} -> group{gi} (lr={g.get('lr')})")

# 对比:训练后 - 初始化 的二阶矩大小能反映梯度历史
# 同时打印训练后 query 与 init 差(已知)做交叉验证
