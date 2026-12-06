#!/usr/bin/env python3
"""Paired pooled retrieval and online/target spectrum probe (general ckpt CLI).

Usage:
  python dev/probe_retrieval_target.py CKPT MANIFEST --output out.json

Read-only descriptive metrics; pooled cosine retrieval is not a training
objective and does not prove token-level semantic correspondence. The last
batch spectrum is only one image/text pair and must not be read as a held-out
aggregate covariance estimate.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from model.encoder import masked_token_mean  # noqa: E402
from dev.common.ckpt import build_model  # noqa: E402


def spectrum(z, valid=None):
    rows = z.reshape(-1, z.size(-1)) if valid is None else z[valid]
    return spectrum_rows(rows)


def spectrum_rows(rows):
    x = rows.float()
    if x.ndim != 2:
        raise ValueError(f"expected [N,d] rows, got {tuple(x.shape)}")
    x = x - x.mean(0, keepdim=True)
    n = x.size(0)
    if n < 2:
        return {"n": int(n)}
    c = x.t() @ x / n
    ev = torch.linalg.eigvalsh(c).clamp_min(0).flip(0)
    total = ev.sum().clamp_min(1e-12)
    p = ev / total
    pr = total.square() / ev.square().sum().clamp_min(1e-12)
    std = c.diagonal().clamp_min(0).sqrt()
    return {"n": int(n), "top1": float(p[0]), "pr": float(pr),
            "rank99": int((ev.cumsum(0) < 0.99 * total).sum() + 1),
            "std_med": float(std.median()),
            "dead_below_0.02_fraction": float((std < 0.02).float().mean())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--shuffle-buffer", type=int, default=0)
    ap.add_argument("--spectrum-samples", type=int, default=0,
                    help="累积前 N 个样本的有效 token 行计算聚合谱；0=只保留旧最后一对")
    ap.add_argument("--include-anchor-spectrum", action="store_true",
                    help="同时测量冻结 anchor 的同输入干净 token 谱；无 anchor 时记录 unavailable")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA；该探针按 bf16 加载 checkpoint")
    device = torch.device("cuda")
    from dev.common.ckpt import load_blob
    blob = load_blob(a.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.to(dtype=torch.bfloat16)
    pad_id = tok.pad_id
    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    gen = mixture_iterator(man["eval"], tok, pad_id, cfg.text_len, cfg.image_size,
                          seed=a.seed, shuffle_buffer=a.shuffle_buffer,
                          include_source=True, augment=False)
    for _ in range(a.skip):
        next(gen)
    zi, zt, ti, tt, sources = [], [], [], [], []
    oi = vi = ot = vt = yi = yvi = yt = yvt = None
    spectrum_rows_collected = {"image_online": [], "text_online": [],
                               "image_target": [], "text_target": [],
                               "image_anchor": [], "text_anchor": []}
    with torch.no_grad():
        for sample_index in range(a.samples):
            img, ids, source = next(gen)
            img = img.unsqueeze(0).to(device, dtype=torch.bfloat16)
            ids = torch.as_tensor(ids).unsqueeze(0).to(device)
            valid = ids != pad_id
            oi, vi = model.image_online(img)
            ot, vt = model.text_online(ids, pad_id=pad_id)
            yi, yvi = model.image_target(img)
            yt, yvt = model.text_target(ids, pad_id=pad_id)
            ai = ati = av = atv = None
            if a.include_anchor_spectrum:
                if getattr(model, "anchor_image", None) is not None:
                    ai, av = model.anchor_image(img)
                    ati, atv = model.anchor_text(ids, pad_id=pad_id)
            if sample_index < a.spectrum_samples:
                pairs = [("image_online", oi, vi), ("text_online", ot, vt),
                         ("image_target", yi, yvi), ("text_target", yt, yvt)]
                if ai is not None:
                    pairs.extend([("image_anchor", ai, av), ("text_anchor", ati, atv)])
                for name, z, valid_mask in pairs:
                    spectrum_rows_collected[name].append(z[valid_mask].detach().float().cpu())
            zi.append(F.normalize(masked_token_mean(oi, vi)[0].float(), dim=0).cpu())
            zt.append(F.normalize(masked_token_mean(ot, vt)[0].float(), dim=0).cpu())
            ti.append(F.normalize(masked_token_mean(yi, yvi)[0].float(), dim=0).cpu())
            tt.append(F.normalize(masked_token_mean(yt, yvt)[0].float(), dim=0).cpu())
            sources.append(source)
    out = {"ckpt": a.ckpt, "samples": len(zi), "seed": a.seed,
           "skip": a.skip, "shuffle_buffer": a.shuffle_buffer,
           "augment": False, "sources": sorted(set(sources))}
    for name, imgs, txts in (("online", zi, zt), ("target", ti, tt)):
        si = torch.stack(imgs)
        st = torch.stack(txts)
        sim = si @ st.t()
        labels = torch.arange(len(si))
        i2t = (sim.argmax(1) == labels).float().mean().item()
        t2i = (sim.argmax(0) == labels).float().mean().item()
        own = sim.diag()
        other = (sim.sum(1) - own) / (len(si) - 1)
        out[name] = {"i2t_top1": i2t, "t2i_top1": t2i,
                     "own_cos_mean": float(own.mean()),
                     "other_cos_mean": float(other.mean()),
                     "own_minus_other": float((own - other).mean()),
                     "own_rank_mean": float((sim > own[:, None]).sum(1).float().mean())}
    out["spectrum_last_batch"] = {
        "image_online": spectrum(oi, vi), "text_online": spectrum(ot, vt),
        "image_target": spectrum(yi, yvi), "text_target": spectrum(yt, yvt)}
    if a.spectrum_samples > 0:
        out["spectrum_aggregate"] = {
            name: spectrum_rows(torch.cat(rows, dim=0)) if rows else {"n": 0}
            for name, rows in spectrum_rows_collected.items()}
        out["spectrum_aggregate_samples"] = min(a.spectrum_samples, a.samples)
        if a.include_anchor_spectrum and ai is None:
            out["anchor_spectrum_status"] = "unavailable: no frozen anchor in checkpoint/model"
    out["boundary"] = (
        "Pooled masked-mean cosine retrieval; last-pair spectrum and optional "
        "aggregate token-row covariance are descriptive only, not token "
        "correspondence, mutual information, independent-sample covariance, "
        "or semantic proof.")
    Path(a.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
