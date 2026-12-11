#!/usr/bin/env python3
"""Frozen SigLIP dual-tower + projection contrastive baseline (generic CLI).

This is the P0 known-good baseline: the SigLIP image/text towers are frozen,
only a small MLP projection head is trained with InfoNCE or SigLIP pairwise
loss on the same manifest stream.  Evaluation uses the same first-caption
32-sample retrieval protocol as `dev/probe_retrieval_target.py`, plus a
native zero-shot reference.

It is a loss-side probe, not a JEPA model and not evidence of token grounding.
No run names or experiment paths are hardcoded.

Example:
  python dev/train_frozen_siglip_probe.py \
    --manifest /root/tf-logs/flickr_only_manifest.json \
    --steps 300 --batch-size 64 --output /root/tf-logs/p0.json \
    --save-head /root/tf-logs/p0_head.pt
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import SigLIPTokenizer, mixture_iterator  # noqa: E402


class ProjectionHead(nn.Module):
    def __init__(self, dim, proj_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )

    def forward(self, x):
        return self.net(x)


def encode_native(native, imgs, ids, pad_id, device, pooling="native"):
    """Return fp32 pooled image/text features from a frozen SigLIP model.

    ``pooling="native"`` 使用 SigLIP 的 attention pooler；``"mean"`` 使用
    patch/token 的 masked mean，用于诊断“pooler vs token 均值”本身是否
    保留跨模态身份（不训练任何参数）。
    """
    pixels = (imgs.to(device=device, dtype=torch.float32) - 0.5) / 0.5
    input_ids = ids.to(device=device, dtype=torch.long)
    attention_mask = (input_ids != int(pad_id)).long()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        image_out = native.vision_model(
            pixel_values=pixels, interpolate_pos_encoding=True)
        text_out = native.text_model(
            input_ids=input_ids, attention_mask=attention_mask)
    if pooling == "mean":
        image_tokens = image_out.last_hidden_state.float()
        text_tokens = text_out.last_hidden_state.float()
        text_mask = attention_mask.unsqueeze(-1).to(text_tokens.dtype)
        text_mean = (text_tokens * text_mask).sum(1) / text_mask.sum(
            1).clamp_min(1.0)
        return image_tokens.mean(1), text_mean
    if pooling in ("cls", "cls0"):
        image_tokens = image_out.last_hidden_state.float()
        text_tokens = text_out.last_hidden_state.float()
        if pooling == "cls0":
            return image_tokens[:, 0], text_tokens[:, 0]
        # cls：图像 CLS + 文本最后一个有效 token（SigLIP 文本 EOS 约定）。
        lengths = attention_mask.sum(1).clamp_min(1) - 1
        rows = torch.arange(text_tokens.size(0), device=text_tokens.device)
        return image_tokens[:, 0], text_tokens[rows, lengths]
    if pooling != "native":
        raise ValueError("pooling 只支持 native|mean|cls|cls0")
    return image_out.pooler_output.float(), text_out.pooler_output.float()


def contrast_loss(q, k, loss_kind, scale, bias):
    if loss_kind == "infonce":
        logits = float(scale) * (q @ k.t())
        labels = torch.arange(q.size(0), device=q.device)
        return 0.5 * (F.cross_entropy(logits, labels)
                      + F.cross_entropy(logits.t(), labels))
    if loss_kind == "siglip":
        logits = float(scale) * (q @ k.t()) + float(bias)
        labels = -torch.ones_like(logits)
        labels.fill_diagonal_(1.0)
        return F.softplus(-labels * logits).mean()
    raise ValueError("loss kind 只支持 infonce|siglip")


def retrieval_metrics(image, text):
    image = F.normalize(image.float(), dim=1)
    text = F.normalize(text.float(), dim=1)
    sim = image @ text.t()
    n = sim.size(0)
    if n < 2:
        return {"n": int(n), "i2t_top1": None, "t2i_top1": None}
    labels = torch.arange(n, device=sim.device)
    own = sim.diag()
    other = (sim.sum(1) - own) / (n - 1)
    return {
        "n": int(n),
        "i2t_top1": float((sim.argmax(1) == labels).float().mean()),
        "t2i_top1": float((sim.argmax(0) == labels).float().mean()),
        "own_cos_mean": float(own.mean()),
        "other_cos_mean": float(other.mean()),
        "own_minus_other": float((own - other).mean()),
        "own_rank_mean": float((sim > own[:, None]).sum(1).float().mean()),
    }


@torch.no_grad()
def evaluate(native, head, tok, manifest, split, samples, skip, image_size,
             text_len, device, seed, use_head=True, pooling="native"):
    gen = mixture_iterator(
        manifest[split], tok, tok.pad_id, text_len, image_size,
        seed=seed, shuffle_buffer=0, include_source=True, augment=False)
    for _ in range(int(skip)):
        next(gen)
    imgs_list, texts_list = [], []
    for _ in range(int(samples)):
        img, ids, _source = next(gen)
        imgs = img.unsqueeze(0)
        ids = torch.as_tensor(ids).unsqueeze(0)
        fi, ft = encode_native(native, imgs, ids, tok.pad_id, device, pooling)
        if use_head:
            fi = head(fi)
            ft = head(ft)
        imgs_list.append(fi[0].float().cpu())
        texts_list.append(ft[0].float().cpu())
    return retrieval_metrics(torch.stack(imgs_list), torch.stack(texts_list))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default="google/siglip2-base-patch16-224")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--eval-split", default="eval")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--proj-dim", type=int, default=256)
    ap.add_argument("--loss", choices=["infonce", "siglip"], default="infonce")
    ap.add_argument("--pooling", choices=["native", "mean", "cls", "cls0"],
                    default="native",
                    help="native=pooler；mean=token 均值；cls=图像 CLS+文本末位；cls0=首 token")
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--bias", type=float, default=-10.0)
    ap.add_argument("--eval-samples", type=int, default=32)
    ap.add_argument("--eval-skips", default="0,32")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--text-len", type=int, default=64)
    ap.add_argument("--shuffle-buffer", type=int, default=10000)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--output", required=True)
    ap.add_argument("--save-head", default=None)
    ap.add_argument("--features-output", default=None)
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA；该基线按 bf16/GPU 运行")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    tok = SigLIPTokenizer(args.model)

    from transformers import AutoModel
    native = AutoModel.from_pretrained(args.model).to(device).eval()
    for p in native.parameters():
        p.requires_grad_(False)
    feature_dim = int(native.config.vision_config.hidden_size)
    head = ProjectionHead(feature_dim, args.proj_dim).to(device)
    opt = torch.optim.AdamW(
        head.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    gen = mixture_iterator(
        manifest[args.train_split], tok, tok.pad_id, args.text_len,
        args.image_size, seed=args.seed, shuffle_buffer=args.shuffle_buffer,
        include_source=False, augment=True)
    scale = 1.0 / float(args.temperature)
    last_loss = None
    for step in range(1, int(args.steps) + 1):
        imgs_list, ids_list = [], []
        for _ in range(int(args.batch_size)):
            img, ids = next(gen)
            imgs_list.append(img)
            ids_list.append(ids)
        imgs = torch.stack(imgs_list, dim=0)
        ids = torch.tensor(ids_list, dtype=torch.long)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            fi, ft = encode_native(native, imgs, ids, tok.pad_id, device,
                                   args.pooling)
        q = F.normalize(head(fi.float()), dim=-1)
        k = F.normalize(head(ft.float()), dim=-1)
        loss = contrast_loss(q, k, args.loss, scale, args.bias)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.detach())
        if args.log_every and (step == 1 or step % args.log_every == 0
                               or step == args.steps):
            print(f"step {step}/{args.steps} loss={last_loss:.6f}", flush=True)

    skips = [int(x) for x in str(args.eval_skips).split(",") if x.strip()]
    eval_head = {}
    eval_native = {}
    for skip in skips:
        eval_head[f"skip{skip}"] = evaluate(
            native, head, tok, manifest, args.eval_split, args.eval_samples,
            skip, args.image_size, args.text_len, device, args.seed, True,
            args.pooling)
        eval_native[f"skip{skip}"] = evaluate(
            native, head, tok, manifest, args.eval_split, args.eval_samples,
            skip, args.image_size, args.text_len, device, args.seed, False,
            args.pooling)

    out = {
        "kind": "frozen_siglip_projection",
        "manifest": args.manifest,
        "model": args.model,
        "train_split": args.train_split,
        "eval_split": args.eval_split,
        "steps": int(args.steps),
        "batch_size": int(args.batch_size),
        "loss": args.loss,
        "pooling": args.pooling,
        "temperature": args.temperature,
        "proj_dim": args.proj_dim,
        "last_loss": last_loss,
        "eval_samples": int(args.eval_samples),
        "eval_skips": skips,
        "trainable_head": eval_head,
        "native_zero_shot": eval_native,
        "boundary": (
            "Frozen SigLIP pooled features + small MLP head; no JEPA tokens, "
            "no decoder, no anti-collapse queue. Same first-caption 32-sample "
            "retrieval protocol as probe_retrieval_target.py. Native zero-shot "
            "uses pooler_output without a learned projection; this build has no "
            "separate visual/text projection child. Not evidence of token "
            "grounding or semantic negatives."),
    }
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n",
                                 encoding="utf-8")
    if args.save_head:
        torch.save({"state_dict": head.state_dict(), "args": vars(args)},
                   args.save_head)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
