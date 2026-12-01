#!/usr/bin/env python3
"""确认 3 个 attn_pool.query 的 requires_grad + 所属 param_group,解释 image 为何没动。"""
import sys, torch
from types import SimpleNamespace
sys.path.insert(0, "/root/JEPA")

CKPT = "/root/autodl-tmp/jepa_autodl/runs/jepa_scratch_attn_pool.pt"
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
cfg = ck["cfg"]
if isinstance(cfg, dict):
    cfg = SimpleNamespace(**{k:(SimpleNamespace(**v) if isinstance(v,dict) else v) for k,v in cfg.items()})

for k in ["anchor_modality","anchor_frozen","pac_enabled","pac_new_lr_scale","curriculum_enabled","readout_pool","lr"]:
    print(f"  cfg.{k} = {getattr(cfg, k, '<missing>')}")

from model import MultimodalJEPA
from model.config import build_config
from training.train import build_param_groups
fc = build_config(getattr(cfg,"preset","3b"), readout_pool="attn")
torch.manual_seed(42)
m = MultimodalJEPA(fc, ck.get("vocab_size",126350))

targets = {
 "image_online.attn_pool.query": m.image_online.attn_pool.query,
 "psi_layer.attn_pool.query": m.psi_layer.attn_pool.query,
 "text_online.attn_pool.query": m.text_online.attn_pool.query,
}
print("\n--- requires_grad ---")
for n,p in targets.items():
    print(f"  {n}: requires_grad={p.requires_grad}")

groups = build_param_groups(m, getattr(cfg,"lr",0.002))
print("\n--- param_groups ---")
for g in groups:
    gnames = []
    for n,p in targets.items():
        if any(p is pp for pp in g["params"]):
            gnames.append(n)
    print(f"  group name={g['name']:14s} lr={g['lr']}  n_params={len(g['params'])}  contains_query={gnames}")
