#!/usr/bin/env python3
"""Frozen SigLIP teacher ridge probe: does JEPA pooled Z linearly retain teacher identity?

For each sample we pool JEPA Z at three depths (frontend, head, final) for image and
text, and read the frozen SigLIP towers' native pooler outputs from the same forward
pass.  We then fit ridge maps on a train split and report held-out:

  self  : JEPA Z(m) -> teacher feature(m)
  cross : JEPA Z(image) -> teacher feature(text), and vice versa

Held-out retrieval uses only same-space comparisons:
  - predicted self feature vs true self teacher features
  - predicted cross feature vs true other-modality teacher features
  - native teacher image-vs-text retrieval (calibration)
  - direct JEPA image-vs-text retrieval at each depth

Interpretation:
  high self R2/retrieval  -> teacher identity is linearly present in JEPA Z
  high cross R2/retrieval -> paired other-modality teacher identity is present
  high self but low direct cross -> identity present but unused by the current readout
  low everywhere          -> identity is absent from the student representation

Two auxiliary readouts:
  - pool_entropy: attention entropy of the ckpt's sample pool (only with
    --sample-pooling model).  ~1.0 means the pooling is still near-uniform.
  - sample_contrast_head: held-out retrieval through the ckpt's own contrast
    projection head, with no probe fitting.  This measures whether the learned
    alignment generalizes; it is not the frozen-teacher metric.

Read-only: loads a checkpoint, never writes weights, and does not build
target/anchor/decoder/velocity.  This is a linear decodability probe on a finite
held-out split; it is not semantic alignment, causal attribution, or token
grounding evidence.  Same-modality R2 can reward low-level appearance; the
cross-target and direct-cross numbers are the alignment-relevant ones.

Example:
  python dev/probe_teacher_ridge.py CKPT MANIFEST --samples 512 \
      --output /root/tf-logs/teacher_ridge.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from inference.run import load_checkpoint  # noqa: E402
from model.encoder import masked_token_mean  # noqa: E402

DEPTHS = ("frontend", "head", "final")
MODALITIES = ("image", "text")


def _pool(x, valid, pool_module=None, weights=None):
    """[1,L,d] -> ([d] fp32, 归一化 attention 熵 | None)。

    ``pool_module`` 只作用于同维度的 head/final；前端的宽度与共同 Z 不同，仍用
    masked mean。``weights`` 是教师给定的 token 权重（如冻结 pooler 的 attention
    或文本末位 one-hot），用于检验“教师 token 选择 + 学生 token”能否恢复身份。
    熵只在有权重可解释时给出（0=one-hot，1=均匀）。
    """
    if weights is not None and x.size(1) == weights.size(1):
        w = weights[0].float().to(x.device)
        w = w / w.sum().clamp_min(1e-12)
        pooled = (w.unsqueeze(-1) * x[0].float()).sum(dim=0)
        nz = int((w > 0).sum())
        ent = None
        if nz > 1:
            ent = float(-(w * w.clamp_min(1e-12).log()).sum()
                        / torch.log(torch.tensor(float(nz), device=w.device)))
        return pooled, ent
    if pool_module is not None and x.size(-1) == pool_module.dim:
        pooled, attn = pool_module(x, valid, return_weights=True)
        w = attn[0].float()
        nz = int((w > 0).sum())
        ent = None
        if nz > 1:
            ent = float(-(w * w.clamp_min(1e-12).log()).sum()
                        / torch.log(torch.tensor(float(nz), device=w.device)))
        return pooled[0].float(), ent
    return masked_token_mean(x.float(), valid)[0], None


def _standardize_fit(x):
    mean = x.mean(dim=0)
    std = x.std(dim=0, unbiased=False)
    std = torch.where(std > 1e-8, std, torch.ones_like(std))
    return mean, std


def _ridge_predict(x_fit, y_fit, x_eval, lam):
    """Standardized ridge with an eigendecomposition of X^T X.

    Returns (raw prediction, standardized prediction, fit stats).
    """
    xm, xs = _standardize_fit(x_fit)
    ym, ys = _standardize_fit(y_fit)
    xr = (x_fit - xm) / xs
    yr = (y_fit - ym) / ys
    xe = (x_eval - xm) / xs

    gram = xr.t() @ xr
    cross = xr.t() @ yr
    evals, evecs = torch.linalg.eigh(gram)
    coef = evecs @ ((evecs.t() @ cross) / (evals + float(lam)).unsqueeze(1))
    pred_std = xe @ coef
    pred = pred_std * ys + ym
    return pred, pred_std, {"x_mean": xm, "x_std": xs, "y_mean": ym, "y_std": ys}


def _r2(pred_std, y_std):
    ss_res = (pred_std - y_std).square().sum()
    ss_tot = y_std.square().sum().clamp_min(1e-12)
    return float(1.0 - ss_res / ss_tot)


def _cos(pred, target):
    p = F.normalize(pred.float(), dim=1)
    t = F.normalize(target.float(), dim=1)
    return float((p * t).sum(dim=1).mean())


def _retrieval(q, k):
    """Same-space retrieval; q rows should match k rows by index."""
    qn = F.normalize(q.float(), dim=1)
    kn = F.normalize(k.float(), dim=1)
    sim = qn @ kn.t()
    n = sim.size(0)
    labels = torch.arange(n)
    i2t = (sim.argmax(dim=1) == labels).float().mean()
    t2i = (sim.argmax(dim=0) == labels).float().mean()
    own = sim.diag()
    other = (sim.sum(dim=1) - own) / max(n - 1, 1)
    return {
        "n": int(n),
        "i2t_top1": float(i2t),
        "t2i_top1": float(t2i),
        "own_minus_other": float((own - other).mean()),
        "own_cos_mean": float(own.mean()),
        "other_cos_mean": float(other.mean()),
    }


def _window_retrieval(q, k, size):
    """Consecutive non-overlapping windows; teacher target quality for G=size."""
    n = int(q.size(0))
    size = int(size)
    if size < 2 or n < size:
        return {"window": size, "n_windows": 0, "i2t_top1": None,
                "t2i_top1": None, "own_minus_other": None}
    rows = [_retrieval(q[s:s + size], k[s:s + size])
            for s in range(0, n - size + 1, size)]
    return {
        "window": size,
        "n_windows": len(rows),
        "i2t_top1": float(sum(r["i2t_top1"] for r in rows) / len(rows)),
        "t2i_top1": float(sum(r["t2i_top1"] for r in rows) / len(rows)),
        "own_minus_other": float(sum(r["own_minus_other"] for r in rows) / len(rows)),
    }


def _fit_choose_lambda(x_tr, y_tr, x_val, y_val, lambdas):
    best = None
    for lam in lambdas:
        _pred, pred_std, _ = _ridge_predict(x_tr, y_tr, x_val, lam)
        ym, ys = _standardize_fit(y_tr)
        r2 = _r2(pred_std, (y_val - ym) / ys)
        if best is None or r2 > best["val_r2"]:
            best = {"lambda": float(lam), "val_r2": float(r2)}
    return best["lambda"], best["val_r2"]


def _ridge_report(x_tr, y_tr, x_val, y_val, x_te, y_te, lambdas):
    lam, val_r2 = _fit_choose_lambda(x_tr, y_tr, x_val, y_val, lambdas)
    # Refit on train+val with the selected lambda, then score the untouched holdout.
    x_fit = torch.cat([x_tr, x_val], dim=0)
    y_fit = torch.cat([y_tr, y_val], dim=0)
    pred_fit, pred_std_fit, fit = _ridge_predict(x_fit, y_fit, x_fit, lam)
    del pred_fit
    ym, ys = fit["y_mean"], fit["y_std"]
    y_fit_std = (y_fit - ym) / ys
    pred_te, pred_std_te, _ = _ridge_predict(x_fit, y_fit, x_te, lam)
    y_te_std = (y_te - ym) / ys
    return {
        "lambda": lam,
        "r2_train": _r2(pred_std_fit, y_fit_std),
        "r2_val_selected": val_r2,
        "r2_holdout": _r2(pred_std_te, y_te_std),
        "cos_holdout": _cos(pred_te, y_te),
        "retrieval": _retrieval(pred_te, y_te),
    }, pred_te


def _split_indices(n, seed, train_frac=0.6, val_frac=0.2):
    gen = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(n, generator=gen)
    n_train = int(round(train_frac * n))
    n_val = int(round(val_frac * n))
    n_train = max(n_train, 1)
    n_val = max(n_val, 1)
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1
    return perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]


def _stack(rows):
    return torch.stack([r.float().cpu() for r in rows], dim=0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("manifest")
    p.add_argument("--split", choices=["eval", "train"], default="eval")
    p.add_argument("--samples", type=int, default=512)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--shuffle-buffer", type=int, default=0)
    p.add_argument("--ridge-lambdas", default="1e-3,1e-2,1e-1,1,10,100,1000,10000")
    p.add_argument("--sample-pooling", choices=["mean", "model", "teacher", "global", "pred"],
                   default="mean",
                   help="mean=token masked mean；model=ckpt 内样本级池化；"
                        "teacher=冻结教师 pooler 的 token 权重；global=固定 JL 投影"
                        "的教师 pooler 全局 token（§2.2.30）；pred=干净内容池化经"
                        "ckpt 内 teacher_global_predictor（§2.2.32）")
    p.add_argument("--global-proj-seed", type=int, default=20261211,
                   help="global 模式的固定投影种子（与训练默认一致）")
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("该探针需要 CUDA（checkpoint 按 bf16 加载）")
    # Ridge runs on CPU fp32 in this probe; disable TF32 only for any GPU matmul.
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")

    model, cfg, tokenizer = load_checkpoint(args.ckpt, device)
    model.eval()
    pad_id = tokenizer.pad_id
    pool_module = getattr(model, "sample_pool", None)
    if args.sample_pooling == "model":
        if pool_module is None:
            raise SystemExit("--sample-pooling model 需要 ckpt 内含 sample_pool")
    else:
        pool_module = None
    if args.sample_pooling == "teacher":
        inner = getattr(getattr(getattr(model.image_online, "patch_embed", None),
                                "vision", None), "vision_model", None)
        if inner is None or not hasattr(inner, "head"):
            raise SystemExit("--sample-pooling teacher 需要 SigLIP 图像 attention pooler")

    image_enc, text_enc = model.image_online, model.text_online
    expected_frontends = {"image": "siglip2", "text": "siglip2_text"}
    for name, enc in (("image", image_enc), ("text", text_enc)):
        if getattr(enc, "frontend_name", "") != expected_frontends[name]:
            raise SystemExit(
                f"{name} 编码器前端不是 {expected_frontends[name]}"
                f"（实际 {enc.frontend_name!r}），该 checkpoint 没有可用的冻结 SigLIP teacher。")

    caps = {}
    handles = []

    def tower_hook(name):
        def hook(module, inputs, output):
            pooled = getattr(output, "pooler_output", None)
            if pooled is None:
                raise RuntimeError(f"{name} SigLIP 塔没有 pooler_output")
            caps[name] = pooled.detach()
        return hook

    def layer_hook(modality, depth):
        def hook(module, inputs, output):
            if not torch.is_tensor(output):
                raise RuntimeError(f"{modality}.{depth} 输出不是 tensor")
            caps[(modality, depth)] = output.detach()
        return hook

    handles.append(image_enc.patch_embed.vision.register_forward_hook(
        tower_hook("teacher_image")))
    handles.append(text_enc.patch_embed.text.register_forward_hook(
        tower_hook("teacher_text")))
    for modality, enc in (("image", image_enc), ("text", text_enc)):
        handles.append(enc.frontend.register_forward_hook(
            layer_hook(modality, "frontend")))
        handles.append(enc.head.register_forward_hook(
            layer_hook(modality, "head")))

    if args.sample_pooling == "teacher":
        pooler = image_enc.patch_embed.vision.vision_model.head

        def teacher_attn_hook(module, inputs):
            hidden = inputs[0]
            probe = module.probe.repeat(hidden.size(0), 1, 1)
            with torch.no_grad():
                _out, attn = module.attention(
                    probe, hidden, hidden, need_weights=True,
                    average_attn_weights=True)
            caps["teacher_attn_image"] = attn[:, 0, :].detach()

        handles.append(pooler.register_forward_pre_hook(teacher_attn_hook))

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if args.split not in manifest or not manifest[args.split]:
        raise SystemExit(f"manifest 缺少非空 split={args.split!r}")
    gen = mixture_iterator(
        manifest[args.split], tokenizer, pad_id, cfg.text_len, cfg.image_size,
        seed=args.seed, shuffle_buffer=args.shuffle_buffer,
        include_source=False, augment=False)
    for _ in range(args.skip):
        next(gen)

    rows = {f"{m}:{d}": [] for m in MODALITIES for d in DEPTHS}
    pool_entropy = {f"{m}:{d}": [] for m in MODALITIES for d in DEPTHS}
    teachers = {"image": [], "text": []}
    global_proj = None
    skipped = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(int(args.samples)):
            img, ids = next(gen)
            img = img.unsqueeze(0).to(device=device, dtype=torch.float32)
            ids = torch.as_tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
            valid_t = ids != pad_id
            if int(valid_t.sum()) == 0:
                skipped += 1
                continue
            caps.clear()
            z_i, valid_i = image_enc(img)
            z_t, valid_t = text_enc(ids, pad_id=pad_id)
            if "teacher_image" not in caps or "teacher_text" not in caps:
                raise RuntimeError("未捕获到 SigLIP teacher pooler 输出；请检查前端类型")
            w_i = w_t = None
            if args.sample_pooling == "teacher":
                w_i = caps.get("teacher_attn_image")
                # 文本塔没有 attention pooler（head 是末位 token 的线性投影），
                # 用末位有效 token 的 one-hot 作为教师读出。
                idx = (valid_t.sum(dim=1) - 1).clamp_min(0)
                w_t = torch.zeros_like(valid_t, dtype=torch.float32)
                w_t.scatter_(1, idx.unsqueeze(1), 1.0)
            if args.sample_pooling == "global" and global_proj is None:
                D = int(caps["teacher_image"].size(-1))
                proj_gen = torch.Generator(device="cpu").manual_seed(
                    args.global_proj_seed)
                q, _ = torch.linalg.qr(torch.randn(
                    D, int(cfg.dim), generator=proj_gen, dtype=torch.float64))
                global_proj = (q.float().t() * (D / int(cfg.dim)) ** 0.5).to(device)
            for depth in DEPTHS:
                if depth == "final":
                    x_i, x_t = z_i, z_t
                else:
                    x_i = caps[("image", depth)]
                    x_t = caps[("text", depth)]
                if args.sample_pooling == "global" and depth == "final":
                    # §2.2.30 全局 token：g = LN(R t_pooler)，R 固定、行正交×√(D/d)。
                    gi = F.layer_norm(
                        caps["teacher_image"][0].float() @ global_proj.t(),
                        (int(cfg.dim),))
                    gt = F.layer_norm(
                        caps["teacher_text"][0].float() @ global_proj.t(),
                        (int(cfg.dim),))
                    rows["image:final"].append(gi.cpu())
                    rows["text:final"].append(gt.cpu())
                    continue
                if args.sample_pooling == "pred" and depth == "final":
                    # §2.2.32：干净内容池化 → ckpt 内共享 predictor → 教师 g 空间。
                    predictor = getattr(model, "teacher_global_predictor", None)
                    if predictor is None:
                        raise SystemExit("--sample-pooling pred 需要 ckpt 内的 predictor")
                    pd = next(predictor.parameters()).dtype
                    pi = masked_token_mean(x_i.float(), valid_i)[0]
                    pt = masked_token_mean(x_t.float(), valid_t)[0]
                    with torch.no_grad():
                        qi = predictor(pi.to(pd).unsqueeze(0))[0].float().cpu()
                        qt = predictor(pt.to(pd).unsqueeze(0))[0].float().cpu()
                    rows["image:final"].append(qi)
                    rows["text:final"].append(qt)
                    continue
                v_i, e_i = _pool(x_i, valid_i, pool_module, weights=w_i)
                v_t, e_t = _pool(x_t, valid_t, pool_module, weights=w_t)
                rows[f"image:{depth}"].append(v_i)
                rows[f"text:{depth}"].append(v_t)
                if e_i is not None:
                    pool_entropy[f"image:{depth}"].append(e_i)
                if e_t is not None:
                    pool_entropy[f"text:{depth}"].append(e_t)
            teachers["image"].append(caps["teacher_image"].float()[0].cpu())
            teachers["text"].append(caps["teacher_text"].float()[0].cpu())

    for h in handles:
        h.remove()

    n = len(teachers["image"])
    if len(teachers["text"]) != n or any(len(v) != n for v in rows.values()):
        raise RuntimeError("样本数不一致，探针内部状态损坏")
    if n < 60:
        raise SystemExit(f"有效样本只有 {n}，至少需要 60 才能做 train/val/holdout 切分")

    lambdas = [float(x) for x in str(args.ridge_lambdas).split(",") if x.strip()]
    if not lambdas:
        raise SystemExit("--ridge-lambdas 不能为空")
    idx_tr, idx_val, idx_te = _split_indices(n, args.seed)
    data = {k: _stack(v) for k, v in rows.items()}
    t_i, t_t = _stack(teachers["image"]), _stack(teachers["text"])
    targets = {"image": t_i, "text": t_t}

    # 样本池化的 attention 熵：0=one-hot，1=均匀；仅 attn 池化时有值。
    pool_stats = {}
    for key, vals in pool_entropy.items():
        pool_stats[key] = None if not vals else {
            "n": len(vals),
            "entropy_mean": float(sum(vals) / len(vals)),
            "entropy_min": float(min(vals)),
            "entropy_max": float(max(vals)),
        }

    # 学习到的对比头在 holdout 上的检索：P1 的对齐生活在投影空间，而冻结
    # teacher 空间是更严格的目标。centering 开启时用当前头重新投影队列行，
    # 近似训练期中心（头变化缓慢，是近似而非精确复现）。
    head = getattr(model, "sample_contrast", None)
    head_report = None
    if head is not None:
        hd = next(head.parameters()).dtype
        pi = _stack(rows["image:final"]).to(device)
        pt = _stack(rows["text:final"]).to(device)
        center = bool(getattr(cfg, "sample_contrast_center", False))
        queue_rows = 0
        with torch.no_grad():
            pi = head.project(pi.to(hd), "image").float()
            pt = head.project(pt.to(hd), "text").float()
            if center:
                c_i = c_t = None
                qi = getattr(model, "sample_queue_image", None)
                qt = getattr(model, "sample_queue_text", None)
                if qi is not None and qt is not None:
                    queue_rows = int(qi.size.item())
                    if queue_rows >= 2:
                        c_i = head.project(
                            qi.snapshot().to(device).to(hd), "image").float().mean(
                                0, keepdim=True)
                        c_t = head.project(
                            qt.snapshot().to(device).to(hd), "text").float().mean(
                                0, keepdim=True)
                if c_i is not None:
                    pi = pi - c_i
                    pt = pt - c_t
            pi = pi.cpu()
            pt = pt.cpu()
        idx_te_sorted = torch.sort(idx_te).values
        head_report = {
            "kind": head.kind,
            "shared": bool(head.shared),
            "proj_dim": int(pi.size(1)),
            "center": center,
            "queue_rows": int(queue_rows),
            "all": _retrieval(pi, pt),
            "train": _retrieval(pi[idx_tr], pt[idx_tr]),
            "holdout": _retrieval(pi[idx_te], pt[idx_te]),
            "holdout_windows": [
                _window_retrieval(pi[idx_te_sorted], pt[idx_te_sorted], size)
                for size in (2, 4, 8, 16)],
            "boundary": (
                "检索直接在 ckpt 内的 sample_contrast 投影头输出上计算，"
                "不经过任何探针拟合。它检验学到的对齐是否泛化到未见配对；"
                "头空间命中不等于冻结 teacher 空间对齐或语义 grounding。"),
        }

    # C42/C43 教师适配器空间：若 ckpt 含 native_pool_image/text（线性 d→D），
    # 直接投影 pooled Z 并检索。共享适配器时两个模态落在同一教师坐标系，
    # 这是 §2.2.29(b) 的对齐验收口径；分开适配器时只作诊断。
    adapter = getattr(model, "native_pool_image", None)
    adapter_t = getattr(model, "native_pool_text", None)
    adapter_report = None
    if adapter is not None and adapter_t is not None:
        ad = next(adapter.parameters()).dtype
        with torch.no_grad():
            ai = adapter(_stack(rows["image:final"]).to(device).to(ad)).float().cpu()
            at = adapter_t(_stack(rows["text:final"]).to(device).to(ad)).float().cpu()
        idx_te_sorted_a = torch.sort(idx_te).values
        adapter_report = {
            "shared": adapter is adapter_t,
            "out_dim": int(ai.size(1)),
            "all": _retrieval(ai, at),
            "holdout": _retrieval(ai[idx_te], at[idx_te]),
            "holdout_windows": [
                _window_retrieval(ai[idx_te_sorted_a], at[idx_te_sorted_a], size)
                for size in (2, 4, 8, 16)],
            "boundary": (
                "适配器空间检索：不经过任何探针拟合，但适配器本身由同模态教师"
                "余弦训练。共享适配器时跨模态余弦继承教师；分开适配器不能。"),
        }

    report = {
        "kind": "teacher_ridge_probe",
        "ckpt": str(args.ckpt),
        "manifest": str(args.manifest),
        "split": args.split,
        "seed": int(args.seed),
        "skip": int(args.skip),
        "requested_samples": int(args.samples),
        "valid_samples": int(n),
        "skipped_empty_text": int(skipped),
        "split_sizes": {
            "train": int(idx_tr.numel()),
            "val": int(idx_val.numel()),
            "holdout": int(idx_te.numel()),
        },
        "depths": list(DEPTHS),
        "sample_pooling": args.sample_pooling,
        "pool_entropy": pool_stats,
        "sample_contrast_head": head_report,
        "sample_adapter": adapter_report,
        "teacher": {
            "source": "frozen SigLIP towers inside the checkpoint frontends",
            "image_model": getattr(cfg, "siglip2_model", None),
            "text_model": getattr(cfg, "siglip2_text_model", None),
            "image_dim": int(t_i.size(1)),
            "text_dim": int(t_t.size(1)),
        },
        "modalities": {},
        "jepa_direct_cross": {},
        "teacher_native_cross": {},
        "teacher_cross_windows": [],
        "jepa_direct_cross_windows": {},
        "boundary": (
            "Linearly decodable teacher identity on a finite held-out split. "
            "Ridge is fit on pooled clean JEPA Z and evaluated on frozen SigLIP "
            "pooler features. Same-modality R2 can reflect low-level appearance; "
            "cross-target and direct-cross retrieval are the alignment-relevant "
            "numbers. Not a semantic label, causal attribution, or token-grounding "
            "proof; no weights are modified."),
    }

    def _subset(x, idx):
        return x[idx]

    for modality in MODALITIES:
        other = "text" if modality == "image" else "image"
        report["modalities"][modality] = {}
        for depth in DEPTHS:
            x = data[f"{modality}:{depth}"]
            y_self = targets[modality]
            y_cross = targets[other]
            self_rep, _ = _ridge_report(
                _subset(x, idx_tr), _subset(y_self, idx_tr),
                _subset(x, idx_val), _subset(y_self, idx_val),
                _subset(x, idx_te), _subset(y_self, idx_te), lambdas)
            cross_rep, _ = _ridge_report(
                _subset(x, idx_tr), _subset(y_cross, idx_tr),
                _subset(x, idx_val), _subset(y_cross, idx_val),
                _subset(x, idx_te), _subset(y_cross, idx_te), lambdas)
            report["modalities"][modality][depth] = {
                "dim": int(x.size(1)),
                "self_target": f"teacher_{modality}",
                "cross_target": f"teacher_{other}",
                "self": self_rep,
                "cross": cross_rep,
            }

    # Direct JEPA cross-modal retrieval at each depth (no teacher involved).
    for depth in DEPTHS:
        xi = _subset(data[f"image:{depth}"], idx_te)
        xt = _subset(data[f"text:{depth}"], idx_te)
        if xi.size(1) != xt.size(1):
            report["jepa_direct_cross"][depth] = {
                "skipped": f"dim mismatch {xi.size(1)} vs {xt.size(1)}"}
            continue
        report["jepa_direct_cross"][depth] = _retrieval(xi, xt)

    # Native teacher cross-modal calibration on the same holdout split.
    report["teacher_native_cross"] = _retrieval(
        _subset(t_i, idx_te), _subset(t_t, idx_te))

    # Windowed (G-way) target quality in stream order.  This is descriptive:
    # consecutive holdout samples are not a contiguous stream window, but it
    # shows whether the frozen teacher can rank the paired candidate at the
    # small G used by B=1/g=4 training.
    idx_te_sorted = torch.sort(idx_te).values
    t_i_te = _subset(t_i, idx_te_sorted)
    t_t_te = _subset(t_t, idx_te_sorted)
    for size in (2, 4, 8, 16):
        report["teacher_cross_windows"].append(
            _window_retrieval(t_i_te, t_t_te, size))
    for depth in DEPTHS:
        xi = _subset(data[f"image:{depth}"], idx_te_sorted)
        xt = _subset(data[f"text:{depth}"], idx_te_sorted)
        if xi.size(1) != xt.size(1):
            report["jepa_direct_cross_windows"][depth] = {"dim_mismatch": True}
            continue
        report["jepa_direct_cross_windows"][depth] = [
            _window_retrieval(xi, xt, size) for size in (2, 4, 8, 16)]

    Path(args.output).write_text(json.dumps(report, indent=2) + "\n",
                                 encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
