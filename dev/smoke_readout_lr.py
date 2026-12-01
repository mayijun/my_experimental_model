#!/usr/bin/env python3
"""方案 B 冒烟:同 seed 对比 pac_readout_lr_scale=1.0(基线)vs 3.0(B),
100 步后三侧 query 相对初始化的变化量,验证 B 加速 image query 学习 + 无 NaN + 不塌缩。"""
import sys, torch
import torch.nn.functional as F
sys.path.insert(0, "/home/simon-ma/JEPA")
from model import MultimodalJEPA
from model.config import build_config
from training.losses import forward_losses
from training.train import build_param_groups, build_optimizer
from data_prepare.synthetic import build_dataset
from dev.common.probe import reset_ac_buffers

def run(scale, steps=100, seed=42):
    cfg = build_config("tiny", readout_pool="attn", align_normalize=False, align_warmup_steps=500,
                       curriculum_enabled=True, flow_enabled=False, rho_compress=False,
                       align_weight=0.1, align_var_weight=0.5, align_gauss_weight=0.3, align_cov_weight=0.3,
                       uniformity_weight=0.1, readout_unif_weight=0.2, pair_readout_align_weight=0.1,
                       psi_pooled_var_weight=0.5, psi_pooled_cov_weight=0.1, token_rank_weight=0.05,
                       psi_h_var_weight=0.8, anchor_modality="image", anchor_frozen=True,
                       pac_readout_lr_scale=scale)
    LR = 0.002
    torch.manual_seed(seed)
    imgs, caps, _, tok = build_dataset(128, cfg.image_size, cfg.text_len, seed=seed)
    m = MultimodalJEPA(cfg, tok.vocab_size)
    if hasattr(m, "init_target_from_online"): m.init_target_from_online()
    m.train()
    targets = {"img": m.image_online.attn_pool.query, "psi": m.psi_layer.attn_pool.query, "txt": m.text_online.attn_pool.query}
    q0 = {k: v.detach().clone() for k, v in targets.items()}
    opt = build_optimizer(build_param_groups(m, LR) if cfg.pac_enabled else m.parameters(), LR, "adafactor")
    has_readout = any(g["name"] == "readout" for g in opt.param_groups)
    grad_accum, total = 3, 5000
    last_loss = None
    for step in range(1, steps + 1):
        m.zero_grad(set_to_none=True); reset_ac_buffers(m)
        for _ in range(grad_accum):
            idx = torch.randint(0, imgs.size(0), (2,))
            loss, _, stats = forward_losses(m, imgs[idx], caps[idx], tok.pad_id, tok.mask_id, step=step, total_steps=total)
            (loss/grad_accum).backward()
        opt.step(); last_loss = float(loss)
    # 汇总
    res = {}
    for k, q in targets.items():
        res[k] = (F.cosine_similarity(q.detach().flatten(), q0[k].flatten(), dim=0).item(),
                  (q.detach()-q0[k]).norm().item()/q0[k].norm().item())
    nan = any(torch.isnan(p).any().item() for p in m.parameters() if p.dtype.is_floating_point)
    # 读一个健康指标:pooled std (从 stats 末步近似) — 用前向取
    return res, last_loss, nan, has_readout, stats

for scale in (1.0, 3.0):
    res, loss, nan, has_readout, stats = run(scale)
    print(f"\n=== scale={scale}  readout_group={has_readout}  loss={loss:.3f}  any_NaN={nan} ===")
    for k in ("img", "psi", "txt"):
        cos, rel = res[k]
        print(f"   {k:4s}: cos(init)={cos:+.4f}  rel=‖Δq‖/‖q0‖={rel:.4f}")
