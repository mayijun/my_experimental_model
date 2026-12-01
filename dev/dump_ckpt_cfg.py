#!/usr/bin/env python3
"""只读：加载 checkpoint，打印与反塌缩/读出相关的 cfg 字段 + 训练步数。
远程运行：scp 到 /tmp 后 /root/JEPA/.venv/bin/python /tmp/dump_ckpt_cfg.py <ckpt>
"""
import sys
import torch

KEYS = [
    "readout_pool", "align_normalize", "align_warmup_steps",
    "align_var_weight", "align_gauss_weight", "align_cov_weight",
    "align_ema_weight", "align_ema_alpha",
    "uniformity_weight", "uniformity_temp",
    "readout_unif_weight", "pair_readout_align_weight",
    "psi_pooled_var_weight", "psi_pooled_cov_weight", "token_rank_weight",
    "psi_h_var_weight", "psi_h_cov_weight", "psi_h_ac_buffer",
    "grad_accum", "batch_size", "optim", "seed",
    "patch_embed_bias",  # may not exist
]

def main():
    path = sys.argv[1]
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg") or ck.get("config")
    if cfg is None and isinstance(ck, dict):
        # maybe nested
        for k in ("cfg", "config", "model_cfg"):
            if k in ck:
                cfg = ck[k]; break
    step = ck.get("step") or ck.get("global_step") or ck.get("epoch")
    print(f"== {path}  step={step}")
    if cfg is None:
        print("  (no cfg found; top-level keys:", list(ck.keys())[:10], ")")
        return
    cd = cfg.__dict__ if hasattr(cfg, "__dict__") else dict(cfg)
    for k in KEYS:
        if k in cd:
            print(f"  {k} = {cd[k]!r}")

if __name__ == "__main__":
    main()
