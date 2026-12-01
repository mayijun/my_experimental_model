#!/usr/bin/env python3
"""梯度流探针(tiny 同构):前向+反向后检查 3 个 attn_pool.query 的梯度范数,
验证 step100 时 image query 是否收到梯度(解释为何 image 没动)。"""
import sys, copy, torch
sys.path.insert(0, "/home/simon-ma/JEPA")
from model import MultimodalJEPA
from model.config import build_config
from training.losses import forward_losses
from data_prepare.synthetic import build_dataset
from dev.common.probe import reset_ac_buffers

# 匹配 3b attn run 的关键结构:anchor=image, anchor_frozen, readout_pool=attn, curriculum 开, D 权重
cfg = build_config("tiny", readout_pool="attn", align_normalize=False, align_warmup_steps=500,
                   curriculum_enabled=True, flow_enabled=False, rho_compress=False,
                   align_weight=0.1, align_var_weight=0.5, align_gauss_weight=0.3, align_cov_weight=0.3,
                   uniformity_weight=0.1, readout_unif_weight=0.2, pair_readout_align_weight=0.1,
                   psi_pooled_var_weight=0.5, psi_pooled_cov_weight=0.1, token_rank_weight=0.05,
                   psi_h_var_weight=0.8, psi_h_ac_buffer=True, anchor_modality="image", anchor_frozen=True)
print("cfg:", {k: getattr(cfg,k) for k in ["anchor_modality","anchor_frozen","curriculum_enabled","readout_pool","pac_enabled"]})

torch.manual_seed(42)
imgs, caps, _, tok = build_dataset(128, cfg.image_size, cfg.text_len, seed=42)
m = MultimodalJEPA(cfg, tok.vocab_size)
if hasattr(m, "init_target_from_online"):
    m.init_target_from_online()
m.train()

targets = {
 "img_query":  m.image_online.attn_pool.query,
 "psi_query":  m.psi_layer.attn_pool.query,
 "txt_query":  m.text_online.attn_pool.query,
}
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=0.002)
grad_accum = 3

for step in [1, 100, 501]:
    m.zero_grad(set_to_none=True)
    reset_ac_buffers(m)
    for _ in range(grad_accum):
        idx = torch.randint(0, imgs.size(0), (2,))
        img, txt = imgs[idx], caps[idx]
        loss, parts, stats = forward_losses(m, img, txt, tok.pad_id, tok.mask_id,
                                            step=step, total_steps=1000)
        (loss/grad_accum).backward()
    print(f"\n=== step {step}  loss={float(loss):.3f} ===")
    for name, p in targets.items():
        g = p.grad
        if g is None:
            print(f"  {name}: grad = None (无梯度回流)")
        else:
            print(f"  {name}: grad ‖·‖₂={g.float().norm():.5e}  abs-mean={g.float().abs().mean():.5e}  max={g.float().abs().max():.5e}")
    # 也看 parts 里各损失相对大小(判断哪项在驱动)
    print("  loss parts:", {k: float(v.detach().mean()) if torch.is_tensor(v) else v for k,v in parts.items()})
