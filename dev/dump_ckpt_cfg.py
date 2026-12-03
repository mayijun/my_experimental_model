#!/usr/bin/env python3
"""只读：加载 checkpoint，打印与反塌缩/读出相关的 cfg 字段 + 训练步数。

默认只打印反塌缩相关的关键字段（KEYS）；加 --all 打印 cfg 全部字段（旧脚本
dev/diff_cfg_vs_default.py 已删除，其能力由本 --all 完全覆盖）。本脚本为
standalone（scp 到 /tmp 直接跑，不依赖仓库 PYTHONPATH），故此处内联实现 --all。

远程运行：scp 到 /tmp 后 /root/JEPA/.venv/bin/python /tmp/dump_ckpt_cfg.py <ckpt> [--all]
"""
import sys
import torch

KEYS = [
    "readout_pool", "align_normalize", "align_warmup_steps",
    "align_var_weight",  # 旧 ckpt 字段（已删除，新 ckpt 无；保留以便对照旧 run）
    "escape_loss_weight", "escape_loss_tau",  # 取代 align_var 的方差 hinge（τ=1.0 等价）
    "align_gauss_weight", "align_cov_weight",
    "spectral_reg", "spectral_weight",  # 谱势反塌缩（默认 gauss/0.3）
    "higher_order_weight",  # 边际高阶矩反塌缩（默认 0.1）
    "align_ema_weight", "align_ema_alpha",
    "uniformity_weight", "uniformity_temp",
    "readout_unif_weight", "pair_readout_align_weight",
    "psi_pooled_var_weight", "psi_pooled_cov_weight", "token_rank_weight",
    "psi_h_var_weight", "psi_h_cov_weight", "psi_h_ac_buffer",
    "grad_accum", "batch_size", "optim", "seed",
    "patch_embed_bias",  # may not exist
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
