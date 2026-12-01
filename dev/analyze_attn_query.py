#!/usr/bin/env python3
"""分析 step100 ckpt 的 attn_pool.query 是否学到非平凡特征。
对比真实初始化(seed=42 重建)+ 随机基线,判断 query 是否偏离初始化。
"""
import sys, torch
from types import SimpleNamespace
sys.path.insert(0, "/root/JEPA")

CKPT = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/jepa_autodl/runs/jepa_scratch_attn_pool.pt"
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
sd = ck["model"]
cfg = ck["cfg"]
print(f"=== ckpt step={ck.get('step')}  cfg type={type(cfg).__name__} ===")
print(f"ck top keys: {list(ck.keys())}")
# cfg 可能是 dict -> 转 SimpleNamespace
if isinstance(cfg, dict):
    cfg = SimpleNamespace(**{k: (SimpleNamespace(**v) if isinstance(v, dict) else v) for k, v in cfg.items()})

qkeys = sorted([k for k in sd if "attn_pool" in k and "query" in k])
print(f"\nquery keys: {qkeys}")

def st(t):
    t = t.float()
    return f"abs-mean={t.abs().mean():.5f} std={t.std():.5f} ‖q‖={t.norm():.5f} mean={t.mean():.5f}"

trained = {k: sd[k].float() for k in qkeys}
print("\n--- 训练后 ---")
for k, q in trained.items():
    print(f"  {k}: {st(q)}")

# 重建 fresh 模型取真实 init
print("\n--- 重建 fresh(seed=42) ---")
init = {}
try:
    from model import MultimodalJEPA
    from model.config import build_config
    fresh_cfg = build_config(getattr(cfg, "preset", "3b"), readout_pool="attn")
    torch.manual_seed(42)
    vsize = ck.get("vocab_size") or getattr(cfg, "vocab_size", 126350)
    fresh = MultimodalJEPA(fresh_cfg, vsize)
    fsd = fresh.state_dict()
    for k in qkeys:
        if k in fsd:
            init[k] = fsd[k].float()
            print(f"  [init] {k}: {st(fsd[k])}")
        else:
            print(f"  [init] {k}: MISSING in fresh")
    print("  fresh 构建成功")
except Exception as e:
    print(f"  fresh 构建失败: {type(e).__name__}: {e}")

# 随机基线:生成 N 个 0.02*randn 向量,看训练后 query 与随机的 cosine 分布
print("\n--- 随机基线 (N=200 个 0.02*randn 向量) ---")
torch.manual_seed(123)
N = 200
dim = 768
rand_vecs = torch.randn(N, dim) * 0.02
import torch.nn.functional as F
for k, q in trained.items():
    cos_rand = F.cosine_similarity(q.unsqueeze(0), rand_vecs, dim=1)
    cos_init = F.cosine_similarity(q.unsqueeze(0), init[k].unsqueeze(0)).item() if k in init else None
    rel = (q - init[k]).norm().item() / init[k].norm().item() if k in init else None
    growth = q.norm().item() / init[k].norm().item() if k in init else None
    delta = (q - init[k]).abs() if k in init else None
    print(f"\n  {k}:")
    if k in init:
        print(f"    cos(q_trained, q_init) = {cos_init:+.4f}   (1=没动, 0=方向大改)")
        print(f"    ‖Δq‖/‖q_init‖          = {rel:.4f}   (>0.1 = 明显变化)")
        print(f"    ‖q_trained‖/‖q_init‖    = {growth:.3f}")
        print(f"    |Δq|: mean={delta.mean():.5f} max={delta.max():.4f}  >0.01维数={int((delta>0.01).sum())}/768")
    print(f"    cos(q_trained, 随机基线): mean={cos_rand.mean():+.4f} std={cos_rand.std():.4f}  (随机间期望≈0)")
    # 训练后 query 自身结构
    qabs = q.abs()
    print(f"    q 集中度 top5/总L1 = {qabs.topk(5).values.sum()/qabs.sum():.3f}  (均匀≈0.0065)")
    qc = q - q.mean()
    print(f"    q 去均值 std = {qc.std():.5f}  (0=退化为常数)")

print("\n=== 判定 ===")
for k in qkeys:
    if k in init:
        rel = (trained[k]-init[k]).norm().item()/init[k].norm().item()
        cos = F.cosine_similarity(trained[k].unsqueeze(0), init[k].unsqueeze(0)).item()
        verdict = "基本没动(仍≈初始化)" if (cos > 0.9 and rel < 0.05) else ("有变化" if rel > 0.1 else "微小变化")
        print(f"  {k}: cos={cos:.4f} rel={rel:.4f} -> {verdict}")
