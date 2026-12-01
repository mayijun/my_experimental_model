#!/usr/bin/env python3
"""生产路径验证：命题 A（attn-pool 读出）+ 命题 D（逃逸前移 / token_rank）在 tiny/B=2。

三组对照（与 3b baseline jepa_scratch_pairalign 同构，仅 readout_pool / D 权重不同）：
  BASE : readout_pool=mean, D 开(pooled 0.5/0.1, token_rank 0.05), readout_unif 0.2, pair_readout 0.1
         = 当前 3b baseline（已知塌缩 σ≈0.07-0.10）
  ATTN : readout_pool=attn, D 关, readout_unif 0 —— 隔离命题 A 单独效果
  A_D  : readout_pool=attn, D 开, readout_unif 0.2 —— 拟议治疗（与 BASE 唯一差=readout_pool）

走真实 forward_losses 生产路径；grad_accum=2 使 token_rank 在 B_eff=4 上非退化
（B=2 时 IPR≡1 零梯度，Lean centered_two_gram_ipr_one）。curriculum_enabled=False 让逃逸
项无门控从 step1 生效（隔离逃逸动力学；3b 部署用真实课程）。三变体共享同一初始权重。

关键观测：
  pooled_std = last_pooled 跨样本 std（命题A直接指标；attn 应显著 > mean）
  align_std  = model.embed 输出跨样本 std（align_gauss/var 作用空间，目标>0.10）
  token_rank part < 1（非退化，证明 AC buffer 生效）
  loss 有限、无 NaN/Inf

用法：
  cd /home/simon-ma/JEPA && PYTHONPATH=. .venv/bin/python dev/verify_attn_pool_prod.py --n-steps 300
"""
import argparse
import copy

import torch

from model import MultimodalJEPA
from model.config import build_config
from training.losses import forward_losses
from data_prepare.synthetic import build_dataset


def reset_buffers(m):
    if hasattr(m, "_reset_ac_buffer"):
        m._reset_ac_buffer()
    if hasattr(m, "align") and hasattr(m.align, "center"):
        m.align.center.zero_()


def eval_metrics(m, img, txt, pad_id):
    m.eval()
    with torch.no_grad():
        ic, _ = m.image_online(img, rho_active=False)
        tc, _ = m.text_online(txt, rho_active=False, pad_id=pad_id)
        p_i = m.image_online.last_pooled
        p_t = m.text_online.last_pooled
        pooled_std = 0.5 * (float(p_i.std(0).mean()) + float(p_t.std(0).mean()))
        ri = m.embed(ic); rt = m.embed(tc)
        align_std = 0.5 * (float(ri.std(0).mean()) + float(rt.std(0).mean()))
    m.train()
    return pooled_std, align_std


def run_variant(name, cfg, imgs, caps, tok, sd_init, n_steps, grad_accum, lr, eval_img, eval_txt):
    m = MultimodalJEPA(cfg, tok.vocab_size)
    if hasattr(m, "init_target_from_online"):
        m.init_target_from_online()
    m.load_state_dict(sd_init, strict=False)
    m.train()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr)

    N = imgs.size(0)
    pooled_log, align_log, tk_log = [eval_metrics(m, eval_img, eval_txt, tok.pad_id)[0]], [], []
    align_log.append(eval_metrics(m, eval_img, eval_txt, tok.pad_id)[1])
    last_tk = 1.0
    for step in range(1, n_steps + 1):
        reset_buffers(m)
        for _ in range(grad_accum):
            idx = torch.randint(0, N, (2,))
            img, txt = imgs[idx], caps[idx]
            loss, parts, stats = forward_losses(m, img, txt, tok.pad_id, tok.mask_id,
                                                step=step, total_steps=n_steps)
            (loss / grad_accum).backward()
            last_tk = float(parts.get("token_rank", torch.zeros(())).detach().mean())
        if not torch.isfinite(loss):
            print(f"  [{name}] step {step}: NON-FINITE loss, abort"); break
        opt.step(); opt.zero_grad(set_to_none=True)
        if step % 25 == 0 or step == n_steps:
            ps, als = eval_metrics(m, eval_img, eval_txt, tok.pad_id)
            pooled_log.append(ps); align_log.append(als); tk_log.append(last_tk)
            tag = "NaN!" if (not torch.isfinite(loss)) else "ok"
            print(f"  [{name}] step {step:4d} | pooled_std={ps:.4f} align_std={als:.4f} "
                  f"token_rank={last_tk:.3f} loss={float(loss):.3f} {tag}")
    print(f"  === {name} done: pooled_std {pooled_log[0]:.3f}→{pooled_log[-1]:.3f} | "
          f"align_std {align_log[0]:.3f}→{align_log[-1]:.3f} | "
          f"token_rank min={min(tk_log) if tk_log else 1.0:.3f} ===")
    return pooled_log, align_log, tk_log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-steps", type=int, default=300)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=0.002)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    cfg_base = build_config("tiny", align_normalize=False, align_warmup_steps=500,
                            curriculum_enabled=False, flow_enabled=False, rho_compress=False,
                            align_var_weight=0.5, align_gauss_weight=0.3, align_cov_weight=0.3,
                            uniformity_weight=0.1, psi_h_var_weight=0.8, psi_h_cov_weight=0.3,
                            psi_h_ac_buffer=True)
    imgs, caps, _, tok = build_dataset(128, cfg_base.image_size, cfg_base.text_len, seed=args.seed)
    eval_img, eval_txt = imgs[:8], caps[:8]

    # 用 attn cfg 构建共享初始权重（含 attn_pool.query），各变体 load_state_dict(strict=False)：
    # mean 变体忽略多余的 attn_pool key，attn 变体拿到同一初始化 → 公平对照。
    cfg_init = build_config("tiny", readout_pool="attn", align_normalize=False,
                            align_warmup_steps=500, curriculum_enabled=False, flow_enabled=False,
                            rho_compress=False)
    m0 = MultimodalJEPA(cfg_init, tok.vocab_size)
    if hasattr(m0, "init_target_from_online"):
        m0.init_target_from_online()
    sd_init = copy.deepcopy(m0.state_dict())

    variants = [
        ("BASE (mean+D)",  dict(readout_pool="mean",
                                psi_pooled_var_weight=0.5, psi_pooled_cov_weight=0.1,
                                token_rank_weight=0.05, readout_unif_weight=0.2,
                                pair_readout_align_weight=0.1)),
        ("ATTN (attn,noD)", dict(readout_pool="attn",
                                 psi_pooled_var_weight=0.0, psi_pooled_cov_weight=0.0,
                                 token_rank_weight=0.0, readout_unif_weight=0.0,
                                 pair_readout_align_weight=0.1)),
        ("A_D  (attn+D)",  dict(readout_pool="attn",
                                psi_pooled_var_weight=0.5, psi_pooled_cov_weight=0.1,
                                token_rank_weight=0.05, readout_unif_weight=0.2,
                                pair_readout_align_weight=0.1)),
    ]
    print(f"cfg: curriculum=False flow=False align_norm=False warmup=500 | "
          f"B=2 grad_accum={args.grad_accum} (B_eff={2*args.grad_accum}) | lr={args.lr}")
    print(f"init: pooled_std={eval_metrics(m0, eval_img, eval_txt, tok.pad_id)[0]:.4f}")
    del m0
    results = {}
    for name, ov in variants:
        print(f"\n=== {name} ===")
        cfg = build_config("tiny", align_normalize=False, align_warmup_steps=500,
                           curriculum_enabled=False, flow_enabled=False, rho_compress=False,
                           align_var_weight=0.5, align_gauss_weight=0.3, align_cov_weight=0.3,
                           uniformity_weight=0.1, psi_h_var_weight=0.8, psi_h_cov_weight=0.3,
                           psi_h_ac_buffer=True, **ov)
        results[name] = run_variant(name, cfg, imgs, caps, tok, sd_init, args.n_steps,
                                    args.grad_accum, args.lr, eval_img, eval_txt)

    print("\n=== 汇总（end 值）===")
    for name, (pl, al, tk) in results.items():
        print(f"  {name:18s}: pooled_std {pl[-1]:.4f} | align_std {al[-1]:.4f} | "
              f"token_rank {min(tk) if tk else 1.0:.3f}")


if __name__ == "__main__":
    main()
