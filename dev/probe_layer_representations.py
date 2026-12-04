#!/usr/bin/env python3
"""通用逐层表征探针：定位塌缩发生在 patch/embedding、哪些 block、还是 pooling/投影。

用法（远程 GPU，与训练并存时建议 --batch-size 1 --samples 4 --no-compile）：
  PYTHONPATH=. .venv/bin/python dev/probe_layer_representations.py \
      --ckpt /path/to/ckpt.pt --manifest /path/to/manifest.json \
      --samples 4 --batch-size 1 --device cuda --dtype bf16

也支持 --synthetic（无需 manifest/tokenizer，固定随机图像与 token id），用于纯权重路径
对照；但真实图文 batch 才能反映训练数据上的跨样本几何。

只读 ckpt；不构建 target/anchor/decoder/velocity，不修改模型或训练状态。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import MJEPAConfig, ImageEncoder, TextEncoder  # noqa: E402
from data_prepare.hf_datasets import (  # noqa: E402
    LLaDATokenizer, mixture_iterator, real_batch_fn,
)


def canon(k: str) -> str:
    return k.replace("._orig_mod.", ".").replace("_orig_mod.", "")


def load_sd(path: str):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    sd = {canon(k): v for k, v in blob["model"].items()}
    return blob, sd


def subset_state(sd, prefix):
    """取子模块参数，并去掉 `prefix.`。share_trunk 下 encoder 单独从 shared_online 加载。"""
    out = {}
    for k, v in sd.items():
        if k.startswith(prefix + "."):
            out[k[len(prefix) + 1:]] = v
    return out


@torch.no_grad()
def repr_stats(x: torch.Tensor):
    """x: [B,N,D] 或 [B,D]。返回 token 维与跨样本维的稳健几何量。"""
    xf = x.detach().float()
    if xf.ndim == 2:
        xf = xf.unsqueeze(1)
    B, N, D = xf.shape
    rms = float(xf.pow(2).mean().sqrt())
    # 对每个 (b,n) 的 D 维向量算维度 std，再平均；以及对所有 token 的跨样本/位置 std。
    dim_std = float(xf.std(dim=-1).mean())
    token_std = float(xf.reshape(B * N, D).std(dim=0).mean()) if B * N > 1 else float("nan")
    # 相邻层增量由 hook 单独算；这里计算 token 向量之间的平均余弦（同一样本内）。
    if N > 1:
        y = F.normalize(xf, dim=-1)
        # 抽样避免 N=1024 时 N² 矩阵过大；最多 128 个位置。
        if N > 128:
            idx = torch.linspace(0, N - 1, 128, device=xf.device).long()
            ys = y[:, idx]
        else:
            ys = y
        cos = torch.einsum("bnd,bmd->bnm", ys, ys)
        n = cos.size(-1)
        off = (cos.sum(dim=(-1, -2)) - n) / max(n * (n - 1), 1)
        token_cos = float(off.mean())
    else:
        token_cos = float("nan")
    # 跨样本 pooled 几何：对每个样本先做 token 均值，再比较 B 个样本。
    pooled = xf.mean(dim=1)
    pstd = float(pooled.std(dim=0).mean()) if B > 1 else float("nan")
    pnorm = float(pooled.norm(dim=-1).mean())
    if B > 1:
        pn = F.normalize(pooled, dim=-1)
        cm = pn @ pn.t()
        cross_cos = float((cm.sum() - cm.diagonal().sum()) / (B * (B - 1)))
        # 跨样本 Gram 的有效秩（居中后的样本协方差），B 很小时只作描述。
        pc = pooled - pooled.mean(dim=0, keepdim=True)
        gram = pc @ pc.t()
        ev = torch.linalg.eigvalsh(gram).clamp_min(0).flip(0)
        tot = float(ev.sum())
        pr = tot * tot / float((ev * ev).sum()) if float((ev * ev).sum()) > 0 else 0.0
        top1 = float(ev[0] / tot) if tot > 0 else float("nan")
    else:
        cross_cos = pr = top1 = float("nan")
    return dict(rms=rms, dim_std=dim_std, token_std=token_std, token_cos=token_cos,
                pooled_std=pstd, pooled_norm=pnorm, cross_cos=cross_cos,
                sample_pr=pr, sample_top1=top1)


def fmt(st):
    return (f"rms={st['rms']:.3e} tokstd={st['token_std']:.3e} "
            f"tokcos={st['token_cos']:+.4f} pstd={st['pooled_std']:.3e} "
            f"pcos={st['cross_cos']:+.4f} pPR={st['sample_pr']:.2f} "
            f"pTop1={st['sample_top1']:.1%}")


def run_modality(name, enc, batches, device, capture_blocks=True):
    print(f"\n=== {name} 逐层表征（{len(batches)} 个 batch；block 指标为各 batch 均值）===")
    rows = []
    handles = []
    state = {"prev": None}

    def make_hook(i):
        def hook(module, args, out):
            x = args[0]
            delta = out - x
            rec = {"layer": i, "x": repr_stats(x), "out": repr_stats(out),
                   "delta_rms": float(delta.float().pow(2).mean().sqrt()),
                   "delta_rel": float(delta.float().pow(2).mean().sqrt()
                                      / x.float().pow(2).mean().sqrt().clamp_min(1e-12))}
            rows.append(rec)
        return hook

    if capture_blocks:
        for i, blk in enumerate(enc.encoder.blocks):
            handles.append(blk.register_forward_hook(make_hook(i)))

    # 最终 norm 决定送入 head/pooling 的 token 尺度；block 输出是 pre-norm 残差流，
    # RMS 随深度累积并不等于最终表征尺度。单独记录 norm。
    norm_out = {}

    def norm_hook(module, args, out):
        norm_out["pre"] = repr_stats(args[0])
        norm_out["post"] = repr_stats(out)

    handles.append(enc.encoder.norm.register_forward_hook(norm_hook))
    enc.eval()
    finals = []
    for batch in batches:
        if name == "image":
            img = batch
            out, tokens = enc(img)
        else:
            ids, pad_id = batch
            out, tokens = enc(ids, pad_id=pad_id)
        # enc.last_pooled 是本次 forward 的归一化前 pooled，文本侧已正确屏蔽 pad。
        finals.append((out, tokens, enc.last_pooled.detach()))
    for h in handles:
        h.remove()

    # 每个 block 的记录按 batch 顺序排列，取各 batch 平均。
    by_layer = {}
    for r in rows:
        by_layer.setdefault(r["layer"], []).append(r)
    print(f"{'layer':>5s} {'drms/x':>8s} {'out_rms':>9s} {'tokstd':>9s} "
          f"{'tokcos':>8s} {'pstd':>9s} {'pcos':>8s} {'pPR':>6s} {'pTop1':>7s}")
    for i in sorted(by_layer):
        rs = by_layer[i]
        def avg(path):
            vals = []
            for r in rs:
                cur = r
                for p in path.split("."):
                    cur = cur[p]
                if cur == cur and math.isfinite(cur):
                    vals.append(cur)
            return sum(vals) / len(vals) if vals else float("nan")
        print(f"{i:5d} {avg('delta_rel'):8.3f} {avg('out.rms'):9.3e} "
              f"{avg('out.token_std'):9.3e} {avg('out.token_cos'):+8.4f} "
              f"{avg('out.pooled_std'):9.3e} {avg('out.cross_cos'):+8.4f} "
              f"{avg('out.sample_pr'):6.2f} {avg('out.sample_top1'):7.1%}")

    outs = torch.cat([x[0].float() for x in finals], 0)
    if norm_out:
        print(f"  encoder.norm PRE : {fmt(norm_out['pre'])}")
        print(f"  encoder.norm POST: {fmt(norm_out['post'])}")
    # h = head(norm(tokens))，[B,N,d]；与训练 z_std 同空间。
    hs = torch.cat([x[1].float() for x in finals], 0)
    h_mean_dim = hs.std(dim=(0, 1)).mean() if hs.size(0) > 1 else float("nan")
    print(f"  head output [B,N,d]={tuple(hs.shape)}: z_std(dim=(0,1) mean)={float(h_mean_dim):.4e}")
    # 直接使用 forward 保存的 pooled（文本侧已屏蔽 pad），与训练 pooled_std 同口径。
    pooled = [x[2].float() for x in finals]
    if pooled:
        p = torch.cat(pooled, 0)
        pstd = p.std(dim=0).mean().item() if p.size(0) > 1 else float("nan")
        pn = F.normalize(p, dim=-1)
        cm = pn @ pn.t()
        cos = ((cm.sum() - cm.diagonal().sum()) / (p.size(0) * (p.size(0) - 1))).item() if p.size(0) > 1 else float("nan")
        print(f"  pooled PRE-normalization: pooled_std(dim0 mean)={pstd:.4e}  "
              f"readout_cos={cos:+.4f}  (训练健康阈值: pstd>0.02, cos<0.992)")
    print(f"  FINAL readout(normalized): {fmt(repr_stats(outs))}")
    return finals


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", default="")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--text-len", type=int, default=0, help="0=用 cfg.text_len")
    ap.add_argument("--no-compile", action="store_true", default=True)
    args = ap.parse_args()

    blob, sd = load_sd(args.ckpt)
    cd = blob["cfg"]
    cfg = MJEPAConfig(**cd)
    if args.text_len:
        cfg.text_len = args.text_len
    device = torch.device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bf16" and device.type == "cuda" else torch.float32
    print(f"ckpt step={blob.get('step')} cfg dim={cfg.dim} hidden={cfg.hidden_dim} "
          f"depth={cfg.depth} attn={cfg.attn_layers} share_trunk={cfg.share_trunk}")

    # 共享主干只实例化一次；两个 encoder 通过 shared_encoder 引用它。
    from model.encoder import build_backbone
    trunk = build_backbone(
        cfg.backbone, cfg.hidden_dim or cfg.dim, cfg.heads, cfg.depth, cfg.mlp_ratio,
        cfg.attn_layers, grad_checkpoint=False, ssm_selective=cfg.ssm_selective,
        ssm_delta_min=cfg.ssm_delta_min, ssm_delta_max=cfg.ssm_delta_max,
        ssm_spec_gamma=cfg.ssm_spec_gamma,
    )
    trunk_sd = subset_state(sd, "shared_online") if cfg.share_trunk else subset_state(sd, "image_online.encoder")
    missing, unexpected = trunk.load_state_dict(trunk_sd, strict=False)
    print(f"trunk load: missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print("  missing sample:", missing[:8])
    if unexpected:
        print("  unexpected sample:", unexpected[:8])

    image_enc = ImageEncoder(
        cfg.image_size, cfg.patch_size, cfg.image_channels, cfg.dim, cfg.heads, cfg.depth,
        cfg.mlp_ratio, hidden_dim=cfg.hidden_dim, backbone=cfg.backbone,
        attn_layers=cfg.attn_layers, image_frontend=cfg.image_frontend,
        siglip2_model=cfg.siglip2_model, freeze_vision=True, grad_checkpoint=False,
        shared_encoder=trunk if cfg.share_trunk else None, readout_pool=cfg.readout_pool,
        ssm_selective=cfg.ssm_selective, ssm_delta_min=cfg.ssm_delta_min,
        ssm_delta_max=cfg.ssm_delta_max, ssm_spec_gamma=cfg.ssm_spec_gamma,
    )
    text_enc = TextEncoder(
        blob["vocab_size"], cfg.text_len, cfg.dim, cfg.heads, cfg.depth, cfg.mlp_ratio,
        hidden_dim=cfg.hidden_dim, backbone=cfg.backbone, attn_layers=cfg.attn_layers,
        embed_factor=cfg.embed_factor, grad_checkpoint=False,
        shared_encoder=trunk if cfg.share_trunk else None, readout_pool=cfg.readout_pool,
        ssm_selective=cfg.ssm_selective, ssm_delta_min=cfg.ssm_delta_min,
        ssm_delta_max=cfg.ssm_delta_max, ssm_spec_gamma=cfg.ssm_spec_gamma,
    )
    if not cfg.share_trunk:
        mi, ui = image_enc.encoder.load_state_dict(subset_state(sd, "image_online.encoder"), strict=False)
        mt, ut = text_enc.encoder.load_state_dict(subset_state(sd, "text_online.encoder"), strict=False)
        print(f"separate trunk load: img missing={len(mi)} unexpected={len(ui)}; "
              f"txt missing={len(mt)} unexpected={len(ut)}")

    # 只加载模态薄接口；共享 encoder 的键不再重复加载。
    img_own = {k: v for k, v in subset_state(sd, "image_online").items()
               if not k.startswith("encoder.")}
    txt_own = {k: v for k, v in subset_state(sd, "text_online").items()
               if not k.startswith("encoder.")}
    mi, ui = image_enc.load_state_dict(img_own, strict=False)
    mt, ut = text_enc.load_state_dict(txt_own, strict=False)
    print(f"image thin-interface load: missing={len(mi)} unexpected={len(ui)}; "
          f"text: missing={len(mt)} unexpected={len(ut)}")
    if mi:
        print("  image missing sample:", mi[:8])
    if mt:
        print("  text missing sample:", mt[:8])

    image_enc.to(device=device, dtype=dtype).eval()
    text_enc.to(device=device, dtype=dtype).eval()

    # align 投影头（若存在），用于判断 pooled→align 是否进一步压缩。
    align_rep = None
    if any(k.startswith("align.") for k in sd):
        try:
            from model.alignment import build_alignment_head
            align = build_alignment_head(cfg)
            ma, ua = align.load_state_dict(subset_state(sd, "align"), strict=False)
            print(f"align load: missing={len(ma)} unexpected={len(ua)}")
            align.to(device=device, dtype=dtype).eval()
            align_rep = align
        except Exception as e:
            print(f"[warn] align head load failed: {type(e).__name__}: {e}")

    # 数据
    if args.synthetic or not args.manifest:
        g = torch.Generator().manual_seed(args.seed)
        imgs = [torch.rand(3, cfg.image_size, cfg.image_size, generator=g)
                for _ in range(args.samples)]
        pad_id = 0
        ids = [torch.randint(1, blob["vocab_size"], (cfg.text_len,), generator=g)
               for _ in range(args.samples)]
        img_batches = [torch.stack(imgs[i:i + args.batch_size]).to(device, dtype=dtype)
                       for i in range(0, args.samples, args.batch_size)]
        txt_batches = [(torch.stack(ids[i:i + args.batch_size]).to(device), pad_id)
                       for i in range(0, args.samples, args.batch_size)]
    else:
        tok = LLaDATokenizer(blob.get("tokenizer_meta", {}).get("model", "GSAI-ML/LLaDA-8B-Instruct"))
        manifest = json.load(open(args.manifest))
        gen = mixture_iterator(manifest["train"], tok, tok.pad_id, cfg.text_len,
                               cfg.image_size, seed=args.seed, shuffle_buffer=200)
        batch_fn = real_batch_fn(gen, args.batch_size, device)
        img_batches, txt_batches = [], []
        n_batches = math.ceil(args.samples / args.batch_size)
        for _ in range(n_batches):
            img, ids = batch_fn()
            img_batches.append(img.to(dtype=dtype))
            txt_batches.append((ids, tok.pad_id))

    image_finals = run_modality("image", image_enc, img_batches, device)
    text_finals = run_modality("text", text_enc, txt_batches, device)

    if align_rep is not None:
        print("\n=== align 投影空间（pooled readout 输入到 representation）===")
        for name, finals in [("image", image_finals), ("text", text_finals)]:
            reps = []
            for out, tok, pooled in finals:
                # out 是归一化 readout；训练时 align 的输入是 img_cls（归一化 readout）。
                reps.append(align_rep.representation(out.to(dtype)))
            z = torch.cat(reps, 0)
            print(f"  {name}: {fmt(repr_stats(z))}")
    print("\n[done]")


if __name__ == "__main__":
    main()
