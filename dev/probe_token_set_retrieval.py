#!/usr/bin/env python3
"""Paired retrieval with token-set Chamfer scores (read-only, general ckpt).

Pooled masked-mean retrieval can discard local token/region information. This
probe compares matched image/text samples using normalized token cosine and
symmetric nearest-token (Chamfer) scores. It is deliberately not a training
loss and does not assume spatial-position correspondence or exact one-to-one
region alignment.

Usage:
  python dev/probe_token_set_retrieval.py CKPT MANIFEST --samples 32 \
      --shuffle-buffer 0 --output token_set.json

Boundary: max/top-k token similarity is sensitive to common directions,
repeated words, background patches and false negatives. A high score is not a
grounding proof; a low score does not exclude a trainable cross-attention
reader or nonlinear token matcher.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob  # noqa: E402


def normalize_rows(x, eps=1e-12):
    return F.normalize(x.float(), dim=-1, eps=eps)


def retrieval_from_scores(sim):
    n = sim.size(0)
    if n < 2:
        return {"n": n}
    labels = torch.arange(n)
    own = sim.diag()
    other = (sim.sum(1) - own) / (n - 1)
    return {
        "n": n,
        "i2t_top1": float((sim.argmax(1) == labels).float().mean()),
        "t2i_top1": float((sim.argmax(0) == labels).float().mean()),
        "own_cos_mean": float(own.mean()),
        "other_cos_mean": float(other.mean()),
        "own_minus_other": float((own - other).mean()),
        "own_rank_mean_zero_best": float((sim > own[:, None]).sum(1).float().mean()),
        "own_better_than_other_count": int((own > other).sum()),
    }


def set_pair_scores(image_tokens, text_tokens, ks):
    """Return directional and symmetric scores for one image/text candidate pair."""
    sim = image_tokens @ text_tokens.t()
    out = {}
    for k in ks:
        # For each query token, top-k over the opposite set; then mean over queries.
        i2t = sim.topk(min(k, sim.size(1)), dim=1).values.mean(dim=1).mean()
        t2i = sim.topk(min(k, sim.size(0)), dim=0).values.mean(dim=0).mean()
        out[f"i2t_top{k}"] = float(i2t)
        out[f"t2i_top{k}"] = float(t2i)
        out[f"sym_top{k}"] = float(0.5 * (i2t + t2i))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--split", choices=["eval", "train"], default="eval")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--shuffle-buffer", type=int, default=0)
    ap.add_argument("--topk", default="1,4")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA 与真实 checkpoint")
    ks = sorted({int(x) for x in a.topk.split(",") if x.strip()})
    if not ks or any(k < 1 for k in ks):
        raise SystemExit("--topk 必须是正整数列表")
    device = torch.device("cuda")
    cfg, tok, model = build_model(load_blob(a.ckpt), device, eval_mode=True)
    model.to(dtype=torch.bfloat16).eval()
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    gen = mixture_iterator(manifest[a.split], tok, tok.pad_id, cfg.text_len,
                           cfg.image_size, seed=a.seed,
                           shuffle_buffer=a.shuffle_buffer,
                           include_source=True, augment=False)
    for _ in range(a.skip):
        next(gen)
    images, texts, sources = [], [], []
    with torch.no_grad():
        for _ in range(a.samples):
            img, ids, source = next(gen)
            img = img.unsqueeze(0).to(device, dtype=torch.bfloat16)
            ids = torch.as_tensor(ids).unsqueeze(0).to(device)
            zi, vi = model.image_online(img)
            zt, vt = model.text_online(ids, pad_id=tok.pad_id)
            images.append(zi[vi].float().cpu())
            texts.append(zt[vt].float().cpu())
            sources.append(source)

    variants = {"raw": (False, False), "sequence_center": (True, False),
                "global_center": (False, True)}
    global_image_mean = torch.cat(images).mean(0, keepdim=True)
    global_text_mean = torch.cat(texts).mean(0, keepdim=True)
    out = {"ckpt": a.ckpt, "split": a.split, "samples": a.samples,
           "seed": a.seed, "skip": a.skip, "shuffle_buffer": a.shuffle_buffer,
           "sources": sorted(set(sources)), "topk": ks, "variants": {}}
    for variant, (seq_center, global_center) in variants.items():
        ii, tt = [], []
        pooled_i, pooled_t = [], []
        for x in images:
            if seq_center:
                x = x - x.mean(0, keepdim=True)
            if global_center:
                x = x - global_image_mean
            pooled_i.append(x.mean(0))
            ii.append(normalize_rows(x))
        for x in texts:
            if seq_center:
                x = x - x.mean(0, keepdim=True)
            if global_center:
                x = x - global_text_mean
            pooled_t.append(x.mean(0))
            tt.append(normalize_rows(x))
        score_names = [f"{direction}_top{k}" for k in ks
                       for direction in ("i2t", "t2i", "sym")]
        matrices = {name: torch.empty(a.samples, a.samples) for name in score_names}
        if not seq_center:
            # Pooled retrieval averages unnormalized (optionally global-centered)
            # token states, then L2-normalizes the sample vector. For sequence
            # centering this vector is exactly zero and has no cosine definition.
            pi = normalize_rows(torch.stack(pooled_i))
            pt = normalize_rows(torch.stack(pooled_t))
            matrices["pooled"] = pi @ pt.t()
        for i in range(a.samples):
            for j in range(a.samples):
                pair = set_pair_scores(ii[i].to(device), tt[j].to(device), ks)
                for name, value in pair.items():
                    matrices[name][i, j] = value
        scores = {name: retrieval_from_scores(mat) for name, mat in matrices.items()}
        scores["pooled"] = ({"undefined": "sequence-centered pooled vector is exactly zero"}
                            if seq_center else retrieval_from_scores(matrices["pooled"]))
        out["variants"][variant] = scores
    out["boundary"] = (
        "Token-set nearest-neighbor scores are descriptive similarities, not "
        "one-to-one region-word alignment, mutual information, or causal use. "
        "Global center uses all candidate rows and is transductive diagnostic "
        "preprocessing; sequence center removes each set's own mean. No DDP, "
        "training loss, negative-semantic audit, or independent-sample covariance."
    )
    Path(a.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    compact = {}
    for variant, scores in out["variants"].items():
        compact[variant] = {
            name: {k: r.get(k) for k in ("i2t_top1", "t2i_top1", "own_minus_other",
                                        "own_rank_mean_zero_best")}
            for name, r in scores.items()}
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
