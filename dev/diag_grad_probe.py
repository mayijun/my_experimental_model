#!/usr/bin/env python3
"""V3 诊断：梯度量级探针——为什么 attn_pool query 学不动。

在 jepa_attn_ab step-300 checkpoint 上跑一次真实前向，分别对 (a) 反塌缩逃逸项
(psi_h_var + align_var + align_gauss + align_unif) 和 (b) align 项做反传，
测量它们流到每个 attn_pool.query 的梯度范数之比。若 escape ≪ align，则 query
被 align 拉力淹没，无法学会集中注意力 → 证实 H2（优化问题，非数学问题）。

同时测 readout 在 L2 归一化前后的成对余弦，确认下游塌缩机制。

远端用法:
  cd /root/JEPA && PYTHONPATH=/root/JEPA .venv/bin/python dev/diag_grad_probe.py \\
    --checkpoint /root/autodl-tmp/jepa_autodl/runs/jepa_attn_ab.pt \\
    --manifest /root/autodl-tmp/jepa_autodl/data/autodl_manifest.json \\
    --batch-size 16 --device cuda
"""
import argparse

import torch
import torch.nn.functional as F

from training.losses import forward_losses
from dev.common.ckpt import load_blob, restore_tok, build_model, make_batch_fn
from dev.common.stats import cos_pairwise


def grad_norm(params):
    total = 0.0
    for p in params:
        if p.grad is not None:
            total += p.grad.detach().float().pow(2).sum().item()
    return total ** 0.5


def zero_all(model):
    for p in model.parameters():
        if p.grad is not None:
            p.grad = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", default="")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--step", type=int, default=300)
    ap.add_argument("--total-steps", type=int, default=700)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    device = torch.device(args.device)
    blob = load_blob(args.checkpoint)
    cfg, tok, model = build_model(blob, device, eval_mode=False)  # train mode 以匹配训练时的梯度路径

    batch_fn, eff_tok = make_batch_fn(cfg, tok, args.manifest, args.batch_size, device, seed=args.seed)
    img, txt = batch_fn()
    tok = eff_tok

    loss, parts, stats = forward_losses(model, img, txt, tok.pad_id, tok.mask_id,
                                        step=args.step, total_steps=args.total_steps)
    print(f"step={args.step} total={args.total_steps}  total_loss={loss.item():.4f}")
    print(f"parts raw: align={parts['align']:.4f}  psi_h_var={parts['psi_h_var']:.4f}  "
          f"align_var={parts['align_var']:.4f}  align_gauss={parts['align_gauss']:.4f}  "
          f"align_unif={parts.get('align_unif',0):.4f}")

    queries = {
        "img_attn_q":  [model.image_online.attn_pool.query],
        "txt_attn_q":  [model.text_online.attn_pool.query],
        "psi_attn_q":  [model.psi_layer.attn_pool.query],
    }
    # 参照组：对齐投影器 + 一个编码器权重
    align_params = [p for n, p in model.named_parameters() if n.startswith("align.") or ".align." in n]
    enc_params = [p for n, p in model.named_parameters() if n.startswith("image_online.encoder")][:4]

    print(f"\n(释放首次前向显存后开始梯度测量)")
    del loss, parts, stats
    torch.cuda.empty_cache()

    print("\n=== 梯度范数：escape 项 / align 项 分别反传（关键比值）；total 尽力 ===")
    print(f"{'param':14s}  {'‖∇escape‖':>12s}  {'‖∇align‖':>12s}  {'‖∇total‖':>12s}  align/escape")
    for name, plist in {**queries, "align_proj": align_params, "encoder_4": enc_params}.items():
        # escape
        zero_all(model)
        l1, p1, _ = forward_losses(model, img, txt, tok.pad_id, tok.mask_id, step=args.step, total_steps=args.total_steps)
        esc1 = p1["psi_h_var"] + p1["align_var"] + p1["align_gauss"] + p1.get("align_unif", torch.zeros_like(l1))
        esc1.backward()
        ge = grad_norm(plist)
        del l1, p1, esc1; torch.cuda.empty_cache()
        # align
        zero_all(model)
        l2, p2, _ = forward_losses(model, img, txt, tok.pad_id, tok.mask_id, step=args.step, total_steps=args.total_steps)
        p2["align"].backward()
        ga = grad_norm(plist)
        del l2, p2; torch.cuda.empty_cache()
        # total（含解码器，可能 OOM；失败则 N/A，不影响关键比值）
        gt = float("nan")
        try:
            zero_all(model)
            l3, p3, _ = forward_losses(model, img, txt, tok.pad_id, tok.mask_id, step=args.step, total_steps=args.total_steps)
            l3.backward()
            gt = grad_norm(plist)
            del l3, p3; torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            gt = float("nan")
        ratio = ga / max(ge, 1e-12)
        gts = f"{gt:12.6f}" if gt == gt else "         N/A"
        print(f"{name:14s}  {ge:12.6f}  {ga:12.6f}  {gts}  {ratio:10.1f}×")

    # readout 成对余弦：归一化前 vs 后
    model.eval()
    with torch.no_grad():
        r_img_pre = model.image_online.attn_pool(model.image_online(img, rho_active=False)[1])
        r_img_post = F.normalize(r_img_pre, dim=-1)
        r_txt_pre = model.text_online.attn_pool(model.text_online(txt, pad_id=tok.pad_id, rho_active=False)[1],
                                                 pad_mask=(txt != tok.pad_id))
        r_txt_post = F.normalize(r_txt_pre, dim=-1)
    print("\n=== readout 成对余弦（1=完全同向=塌缩；0=正交=健康）===")
    print(f"  image: pre-norm cos={cos_pairwise(r_img_pre):.4f}  post-norm cos={cos_pairwise(r_img_post):.4f}")
    print(f"  text:  pre-norm cos={cos_pairwise(r_txt_pre):.4f}  post-norm cos={cos_pairwise(r_txt_post):.4f}")
    print(f"  (post-norm→1 说明读出向量方向跨样本趋同，L2 归一化把幅度变异抹掉 → 对齐投影无信号)")


if __name__ == "__main__":
    main()
