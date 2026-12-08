#!/usr/bin/env python3
"""C81: read-only reader-aligned cross-covariance predictability probe.

C_IT = M_c^T T_c / N at valid text positions, where M is txt_from_img attention
output and T is the text state.  This is NOT an image-patch/text-token pairing
and NOT a ground-truth region-phrase covariance.  No training or ckpt writes.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob, step_of  # noqa: E402
from dev.probe_stat_block_prediction import projection  # noqa: E402
from training.losses import mask_patches, mask_text  # noqa: E402


def cross_covariance(message, text, valid, q):
    """Return row-major C_Q [B,r,r], N and centered energy diagnostics."""
    if message.shape != text.shape or message.ndim != 3:
        raise ValueError("message/text must have equal [B,L,d] shapes")
    if valid.shape != text.shape[:2]:
        raise ValueError("valid must match [B,L]")
    valid = valid.to(device=text.device, dtype=torch.bool)
    mq = message.float() @ q
    tq = text.float() @ q
    v = valid.to(mq.dtype).unsqueeze(-1)
    n = valid.sum(dim=1)
    safe_n = n.clamp_min(1).to(mq.dtype)
    mm = (mq * v).sum(1) / safe_n.unsqueeze(-1)
    tm = (tq * v).sum(1) / safe_n.unsqueeze(-1)
    mc = (mq - mm.unsqueeze(1)) * v
    tc = (tq - tm.unsqueeze(1)) * v
    cov = torch.einsum("bld,ble->bde", mc, tc) / safe_n.view(-1, 1, 1)
    em = mc.square().sum((1, 2)) / (safe_n * q.size(1))
    et = tc.square().sum((1, 2)) / (safe_n * q.size(1))
    return cov.flatten(1), n, em, et


def message_with_hook(reader, q, source, q_valid, source_valid):
    """Capture reader.out = attention output W_O before residual/LN/MLP."""
    store = {}

    def hook(_module, _inputs, output):
        store["message"] = output.detach()

    handle = reader.out.register_forward_hook(hook)
    try:
        with torch.no_grad():
            read = reader(q, source, q_valid=q_valid, source_valid=source_valid)
    finally:
        handle.remove()
    if "message" not in store:
        raise RuntimeError("reader.out did not execute")
    return store["message"], read


def spectral_summary(cov_flat, rank):
    """Descriptive PR/rank99 for M-side or T-side r×r covariance."""
    cov = cov_flat.reshape(-1, rank, rank).double()
    # The two same-modality Gram matrices built by caller are symmetric.
    ev = torch.linalg.eigvalsh(0.5 * (cov + cov.transpose(1, 2))).clamp_min(0)
    total = ev.sum(-1)
    out = []
    for values, trace in zip(ev, total):
        if float(trace) <= 1e-12:
            out.append({"pr": None, "rank99": None})
            continue
        pr = float(trace * trace / values.square().sum().clamp_min(1e-30))
        cumulative = values.flip(0).cumsum(0)
        rank99 = int((cumulative < 0.99 * trace).sum().item() + 1)
        out.append({"pr": pr, "rank99": min(rank, rank99)})
    return out


def collect_split(model, tok, cfg, manifest, split, n_samples, skip, seed,
                  mask_ratio, q, device, collect_other_source):
    gen = mixture_iterator(
        manifest[split], tok, tok.pad_id, cfg.text_len, cfg.image_size,
        seed=seed, shuffle_buffer=0, include_source=True, augment=False)
    for _ in range(skip):
        next(gen)
    dtype = next(model.image_online.parameters()).dtype
    reader = model.txt_from_img
    records = []
    for index in range(n_samples):
        img, ids, source = next(gen)
        other_img = None
        if collect_other_source:
            other_img, _oids, _osource = next(gen)
            other_img = other_img.unsqueeze(0).to(device=device, dtype=dtype)
        img = img.unsqueeze(0).to(device=device, dtype=dtype)
        ids = torch.as_tensor(ids).unsqueeze(0).to(device)
        valid_t = ids != tok.pad_id
        imask = mask_patches(1, cfg.n_patches, mask_ratio, device)
        txt_masked = mask_text(ids, tok.mask_id, mask_ratio, device, pad_id=tok.pad_id)
        with torch.no_grad():
            img_ctx, valid_i = model.image_online(img, mask=imask)
            txt_ctx, vt = model.text_online(txt_masked, pad_id=tok.pad_id)
        msg_ctx, _ = message_with_hook(reader, txt_ctx, img_ctx, vt, valid_i)
        x, n, em, et = cross_covariance(msg_ctx, txt_ctx, vt, q)

        with torch.no_grad():
            img_tgt, ti = model.image_target(img)
            txt_tgt, tt = model.text_target(ids, pad_id=tok.pad_id)
        msg_tgt, _ = message_with_hook(reader, txt_tgt, img_tgt, tt, ti)
        y, nt, emt, ett = cross_covariance(msg_tgt, txt_tgt, tt, q)

        x_other = None
        if other_img is not None:
            with torch.no_grad():
                other_ctx, ovi = model.image_online(other_img, mask=imask)
            msg_other, _ = message_with_hook(reader, txt_ctx, other_ctx, vt, ovi)
            x_other, _, emo, _ = cross_covariance(msg_other, txt_ctx, vt, q)
        else:
            emo = torch.zeros_like(em)

        # Same-modality projected covariances for message/text health.
        def same_cov(z, valid):
            zf = z.float() @ q
            v = valid.to(zf.dtype).unsqueeze(-1)
            nn_ = valid.sum(1).clamp_min(1).to(zf.dtype)
            mean = (zf * v).sum(1) / nn_.unsqueeze(-1)
            rc = (zf - mean.unsqueeze(1)) * v
            return torch.einsum("bld,ble->bde", rc, rc) / nn_.view(-1, 1, 1)

        cm = same_cov(msg_tgt, tt)
        ct = same_cov(txt_tgt, tt)
        sm = spectral_summary(cm, q.size(1))[0]
        st = spectral_summary(ct, q.size(1))[0]
        records.append({
            "index": index, "source": source,
            "x": x[0].cpu(), "y": y[0].cpu(),
            "x_other": None if x_other is None else x_other[0].cpu(),
            "n": int(n[0]), "n_target": int(nt[0]),
            "msg_energy_ctx": float(em[0]), "text_energy_ctx": float(et[0]),
            "msg_energy_target": float(emt[0]), "text_energy_target": float(ett[0]),
            "msg_energy_other": float(emo[0]),
            "msg_pr_target": sm["pr"], "msg_rank99_target": sm["rank99"],
            "text_pr_target": st["pr"], "text_rank99_target": st["rank99"],
            "masked_text_tokens": int((ids != txt_masked).sum()),
            "masked_patches": int(imask.sum()),
        })
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--mask-ratio", type=float, default=0.5)
    ap.add_argument("--train-samples", type=int, default=64)
    ap.add_argument("--eval-samples", type=int, default=32)
    ap.add_argument("--eval-skips", default="0,32")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--output", required=True)
    ap.add_argument("--features-output", required=True)
    ap.add_argument("--no-other-source", action="store_true")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("this native-sized probe requires CUDA")
    device = torch.device("cuda")
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.to(torch.bfloat16).eval()
    manifest = json.loads(Path(args.manifest).read_text())
    q, q_hash = projection(cfg.dim, args.rank, args.seed, device)
    train = collect_split(model, tok, cfg, manifest, "train", args.train_samples,
                          0, args.seed, args.mask_ratio, q, device, False)
    evals = {}
    for skip in [int(x) for x in args.eval_skips.split(",") if x.strip()]:
        evals[f"skip{skip}"] = collect_split(
            model, tok, cfg, manifest, "eval", args.eval_samples, skip,
            args.seed, args.mask_ratio, q, device, not args.no_other_source)
    torch.save({"train": train, "evals": evals, "rank": args.rank,
                "projection_sha256": q_hash, "protocol": "reader_aligned_cit_v1"},
               args.features_output)
    out = {
        "schema": "reader_aligned_cit_features_v1",
        "ckpt": args.ckpt, "step": step_of(blob), "dim": cfg.dim,
        "rank": args.rank, "projection_sha256": q_hash,
        "mask_ratio": args.mask_ratio, "seed": args.seed,
        "train_samples": len(train), "evals": {k: len(v) for k, v in evals.items()},
        "boundary": "M=txt_from_img attention out; T=text state; C=M_c^T T_c/N; not region/phrase correspondence",
    }
    Path(args.output).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
