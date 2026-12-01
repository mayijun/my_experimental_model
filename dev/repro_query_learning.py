#!/usr/bin/env python3
"""受控复现:tiny 同构 + Adafactor + PAC 分组,训 100 步,
测 3 个 query 相对初始化的 cos,验证 ckpt 模式(text/psi 学、image 慢)是架构性的。"""
import sys, copy, torch
import torch.nn.functional as F
sys.path.insert(0, "/home/simon-ma/JEPA")
from model import MultimodalJEPA
from model.config import build_config
from training.losses import forward_losses
from training.train import build_param_groups, build_optimizer
from data_prepare.synthetic import build_dataset
from dev.common.probe import reset_ac_buffers

cfg = build_config("tiny", readout_pool="attn", align_normalize=False, align_warmup_steps=500,
                   curriculum_enabled=True, flow_enabled=False, rho_compress=False,
                   align_weight=0.1, align_var_weight=0.5, align_gauss_weight=0.3, align_cov_weight=0.3,
                   uniformity_weight=0.1, readout_unif_weight=0.2, pair_readout_align_weight=0.1,
                   psi_pooled_var_weight=0.5, psi_pooled_cov_weight=0.1, token_rank_weight=0.05,
                   psi_h_var_weight=0.8, anchor_modality="image", anchor_frozen=True)
LR = 0.002

torch.manual_seed(42)
imgs, caps, _, tok = build_dataset(128, cfg.image_size, cfg.text_len, seed=42)
m = MultimodalJEPA(cfg, tok.vocab_size)
if hasattr(m, "init_target_from_online"): m.init_target_from_online()
m.train()

targets = {"img": m.image_online.attn_pool.query, "psi": m.psi_layer.attn_pool.query, "txt": m.text_online.attn_pool.query}
q0 = {k: v.detach().clone() for k, v in targets.items()}

opt = build_optimizer(build_param_groups(m, LR) if cfg.pac_enabled else m.parameters(), LR, "adafactor")
grad_accum = 3; total = 5000
print(f"PAC groups: {[(g['name'], g['lr']) for g in opt.param_groups]}")

for step in range(1, 101):
    m.zero_grad(set_to_none=True); reset_ac_buffers(m)
    for _ in range(grad_accum):
        idx = torch.randint(0, imgs.size(0), (2,))
        loss, _, _ = forward_losses(m, imgs[idx], caps[idx], tok.pad_id, tok.mask_id, step=step, total_steps=total)
        (loss/grad_accum).backward()
    opt.step()
    if step in (10, 50, 100):
        print(f"step {step:3d} loss={float(loss):.3f}")
        for k, q in targets.items():
            cos = F.cosine_similarity(q.detach().flatten(), q0[k].flatten(), dim=0).item()
            rel = (q.detach()-q0[k]).norm().item()/q0[k].norm().item()
            print(f"   {k:4s}: cos(init)={cos:+.4f}  rel={rel:.4f}")
