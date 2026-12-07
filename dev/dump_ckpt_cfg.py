#!/usr/bin/env python3
"""只读：加载 checkpoint，打印与反塌缩/读出相关的 cfg 字段 + 训练步数。

默认只打印反塌缩相关的关键字段（KEYS）；加 --all 打印 cfg 全部字段。
本脚本为 standalone（scp 到 /tmp 直接跑，不依赖仓库 PYTHONPATH），
故此处内联实现配置读取与 --all 输出。

远程运行：scp 到 /tmp 后 /root/JEPA/.venv/bin/python /tmp/dump_ckpt_cfg.py <ckpt> [--all]
"""
import sys
import torch

KEYS = [
    "escape_loss_weight", "escape_loss_tau",
    "spectral_reg", "token_spectral_weight",
    "token_mpr_weight", "token_mpr_r_cap",
    "gram_anchor_weight", "token_anchor_weight",
    "token_center_anchor_weight", "token_center_anchor_min_energy",
    "token_center_pr_weight", "token_center_pr_r_cap",
    "token_center_pr_energy_low", "token_center_pr_energy_high",
    "token_c9_weight", "token_c9_r_cap", "token_c9_eta",
    "token_c9_r99_fraction", "token_c9_min_anchor_energy",
    "token_c10_weight", "token_c10_alpha", "token_c10_r_cap",
    "token_mid_cos_weight", "token_mid_cos_block", "token_direct_ctx_weight",
    "token_ctx_recon_weight", "token_center_cos_weight",
    "token_center_cos_img_weight", "token_frontend_center_cos_weight",
    "token_frontend_center_cos_img_weight",
    "freeze_frontend_txt", "freeze_frontend_img",
    "token_c17_weight", "token_c17_img_weight",
    "token_c17_rho", "token_c17_r_cap", "token_c17_eps",
    "ssm_token_center",
    "higher_order_weight",
    "psi_h_var_weight", "psi_h_cov_weight", "psi_h_ac_buffer",
    "grad_accum", "batch_size", "optim", "seed",
]


def _load_cfg(ck):
    cfg = ck.get("cfg") or ck.get("config")
    if cfg is None and isinstance(ck, dict):
        # maybe nested
        for k in ("cfg", "config", "model_cfg"):
            if k in ck:
                cfg = ck[k]
                break
    return cfg


def main():
    argv = sys.argv[1:]
    all_mode = "--all" in argv
    args = [a for a in argv if a != "--all"]
    if not args:
        print("usage: dump_ckpt_cfg.py <ckpt> [--all]", file=sys.stderr)
        sys.exit(2)
    path = args[0]

    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = _load_cfg(ck)
    step = ck.get("step") or ck.get("global_step") or ck.get("epoch")
    print(f"== {path}  step={step}")
    if cfg is None:
        print("  (no cfg found; top-level keys:", list(ck.keys())[:10], ")")
        return
    cd = cfg.__dict__ if hasattr(cfg, "__dict__") else dict(cfg)
    if all_mode:
        for k in sorted(cd.keys()):
            v = cd[k]
            if isinstance(v, (int, float, str, bool)) or v is None:
                print(f"  {k} = {v!r}")
            else:
                print(f"  {k} = <{type(v).__name__}>")
    else:
        for k in KEYS:
            if k in cd:
                print(f"  {k} = {cd[k]!r}")


if __name__ == "__main__":
    main()
