#!/usr/bin/env python3
"""Read-only query-conditioning diagnostics for image-to-text attention.

For every text query i and image source j, compute per-head attention over
valid source tokens and compare:
  * row entropy/max weight with the uniform-source distribution;
  * attention variation among valid token positions of the same caption;
  * caption-averaged maps for the same source across different captions;
  * weighted V against the uniform mean of the same V (before reader.out).

No CE, source replacement, training, causal intervention or semantic grounding
claim is made.  Q/K/V projections follow CrossModalReader; Q adapter is applied.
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
from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import text_content_mask  # noqa: E402
from inference.run import load_checkpoint  # noqa: E402


def mean_offdiag_cosine(x):
    """Mean pairwise cosine over N rows; leading dimensions are averaged."""
    if x.size(-2) < 2:
        raise ValueError("pairwise cosine requires at least two rows")
    xn = F.normalize(x.float(), dim=-1)
    sim = xn @ xn.transpose(-1, -2)
    n = x.size(-2)
    diag = torch.diagonal(sim, dim1=-2, dim2=-1).sum(-1)
    values = (sim.sum(dim=(-2, -1)) - diag) / (n * (n - 1))
    return float(values.mean())


def mean_tv_from_caption_mean(w):
    """Mean 0.5*L1 distance from the mean map over N query positions."""
    if w.size(-2) < 2:
        raise ValueError("position variation requires at least two rows")
    wf = w.float()
    center = wf.mean(dim=-2, keepdim=True)
    tv = 0.5 * (wf - center).abs().sum(dim=-1)
    return float(tv.mean())


def attention_weights(q, k, source_valid, head_dim):
    """q[H,Q,D], k[C,H,S,D], source_valid[C,S] -> [C,H,Q,S]."""
    scores = torch.einsum("hqd,chsd->chqs", q, k) / math.sqrt(head_dim)
    scores = scores.masked_fill(~source_valid[:, None, None, :], float("-inf"))
    if (~source_valid.any(dim=1)).any():
        raise ValueError("every source needs at least one valid token")
    return scores.softmax(dim=-1)


def weighted_v(w, v):
    """w [C,H,Q,S], v [C,H,S,D] -> [C,H,Q,D]."""
    return torch.einsum("chqs,chsd->chqd", w, v)


def uniform_v_baseline(v, source_valid):
    """Mean V over valid source positions for each source and head."""
    weights = source_valid[:, None, :, None].to(v.dtype)
    counts = source_valid.sum(dim=1)[:, None, None].to(v.dtype)
    return (v * weights).sum(dim=2) / counts.clamp_min(1)


def rms_per_cell(x, valid_q):
    """RMS over heads, valid query positions and head_dim for each source."""
    xq = x[:, :, valid_q, :].float()
    return xq.square().mean(dim=(1, 2, 3)).sqrt()


def summarize_matrix(x):
    x = x.float()
    return {"mean": float(x.mean()), "median": float(x.median()),
            "min": float(x.min()), "max": float(x.max())}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--skips", default="0,32")
    ap.add_argument("--candidates", type=int, default=32)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--shuffle-buffer", type=int, default=0)
    ap.add_argument("--candidate-batch", type=int, default=8)
    ap.add_argument("--output", required=True, help="summary JSON")
    ap.add_argument("--features-dir", required=True, help="per-window .pt tensors")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    model, cfg, tok = load_checkpoint(args.ckpt, device)
    model.eval()
    pad_id, mask_id = tok.pad_id, tok.mask_id
    manifest = json.loads(Path(args.manifest).read_text())
    dtype = next(model.image_online.parameters()).dtype
    reader = model.txt_from_img
    if getattr(reader, "q_adapter", None) is None and cfg.cross_txt_q_adapter != "none":
        raise RuntimeError("configured q adapter was not constructed")
    dim, heads = cfg.dim, reader.heads
    head_dim = dim // heads
    if head_dim * heads != dim:
        raise ValueError("reader dim/heads mismatch")
    Path(args.features_dir).mkdir(parents=True, exist_ok=True)
    output = {"schema": "reader-attention-conditions/v1", "ckpt": args.ckpt,
              "candidates": args.candidates, "seed": args.seed,
              "pooling": "valid text positions; per-head source distributions",
              "output_basis": "weighted V before reader.out, not decoder CE",
              "windows": {}}

    for skip in [int(x) for x in args.skips.split(",") if x.strip()]:
        gen = mixture_iterator(
            manifest["eval"], tok, pad_id, cfg.text_len, cfg.image_size,
            seed=args.seed, shuffle_buffer=args.shuffle_buffer,
            include_source=True, augment=False)
        for _ in range(skip):
            next(gen)
        images, ids, valids, targets, sources = [], [], [], [], []
        with torch.no_grad():
            while len(images) < args.candidates:
                img, text_ids, source = next(gen)
                text_ids = torch.as_tensor(text_ids).unsqueeze(0).to(device)
                valid = text_ids != pad_id
                content = text_content_mask(text_ids, tok, pad_id)
                ordinal = content.to(torch.long).cumsum(dim=1) - 1
                target = content & ((ordinal[0] % 2 == 1)) & (content.sum() >= 4)
                if int(target.sum()) == 0:
                    continue
                images.append(img.unsqueeze(0).to(device, dtype=dtype))
                ids.append(text_ids)
                valids.append(valid)
                targets.append(target)
                sources.append(source)

            source_z = [model.image_online(im) for im in images]
            k_all, v_all, source_valids = [], [], []
            for z, zv in source_z:
                k = F.linear(z, reader.qkv.weight[dim:2 * dim],
                             reader.qkv.bias[dim:2 * dim])
                v = F.linear(z, reader.qkv.weight[2 * dim:],
                             reader.qkv.bias[2 * dim:])
                # [H,S,hd], projections use checkpoint dtype; diagnostics float.
                k_all.append(k[0].view(-1, heads, head_dim).transpose(0, 1).float())
                v_all.append(v[0].view(-1, heads, head_dim).transpose(0, 1).float())
                source_valids.append(zv[0].to(device))
            k_all = torch.stack(k_all)
            v_all = torch.stack(v_all)
            source_valids = torch.stack(source_valids)
            source_counts = source_valids.sum(dim=1)

            for mode in ("context", "allmask"):
                qent = torch.zeros(args.candidates, args.candidates)
                qmax = torch.zeros_like(qent)
                qpos_cos = torch.zeros_like(qent)
                qpos_tv = torch.zeros_like(qent)
                qout_delta = torch.zeros_like(qent)
                qout_rms = torch.zeros_like(qent)
                quniform_rms = torch.zeros_like(qent)
                wbar_all = torch.zeros(args.candidates, args.candidates, heads,
                                       k_all.size(2))
                for i in range(args.candidates):
                    masked = ids[i].clone()
                    if mode == "allmask":
                        masked[valids[i]] = mask_id
                    else:
                        masked[targets[i]] = mask_id
                    q, _ = model.text_online(masked, pad_id=pad_id)
                    if reader.q_adapter is not None:
                        q = reader.q_adapter(q)
                    qp = F.linear(q, reader.qkv.weight[:dim],
                                  reader.qkv.bias[:dim])
                    qp = qp[0].view(-1, heads, head_dim).transpose(0, 1).float()
                    valid_q = valids[i][0]
                    for start in range(0, args.candidates, args.candidate_batch):
                        stop = min(start + args.candidate_batch, args.candidates)
                        kb = k_all[start:stop]
                        vb = v_all[start:stop]
                        count = stop - start
                        source_mask = source_valids[start:stop]
                        w = attention_weights(qp, kb, source_mask, head_dim)
                        wq = w[:, :, valid_q, :]
                        nq = int(valid_q.sum())
                        ent = -(wq * wq.clamp_min(1e-12).log()).sum(-1)
                        norm = torch.log(source_counts[start:stop].float().clamp_min(2))
                        qent[i, start:stop] = (ent / norm[:, None, None]).mean(dim=(1, 2)).cpu()
                        qmax[i, start:stop] = wq.max(-1).values.mean(dim=(1, 2)).cpu()
                        qpos_cos[i, start:stop] = torch.tensor([
                            mean_offdiag_cosine(wq[c]) for c in range(count)])
                        qpos_tv[i, start:stop] = torch.tensor([
                            mean_tv_from_caption_mean(wq[c]) for c in range(count)])
                        wbar = wq.mean(dim=2)
                        wbar_all[i, start:stop] = wbar.cpu()
                        actual = weighted_v(w, vb)
                        uniform_v = uniform_v_baseline(vb, source_mask)
                        uniform = uniform_v[:, :, None, :].expand_as(actual)
                        ar = rms_per_cell(actual, valid_q)
                        ur = rms_per_cell(uniform, valid_q)
                        dr = rms_per_cell(actual - uniform, valid_q)
                        qout_rms[i, start:stop] = ar.cpu()
                        quniform_rms[i, start:stop] = ur.cpu()
                        qout_delta[i, start:stop] = (
                            dr / (0.5 * (ar + ur)).clamp_min(1e-6)).cpu()
                    print(f"skip={skip} mode={mode} query={i + 1}/{args.candidates}",
                          flush=True)

                own = torch.arange(args.candidates)
                diag = qent[own, own]
                cross_cos = torch.tensor([
                    mean_offdiag_cosine(wbar_all[:, j].permute(1, 0, 2))
                    for j in range(args.candidates)])
                cross_tv = torch.tensor([
                    mean_tv_from_caption_mean(wbar_all[:, j].permute(1, 0, 2))
                    for j in range(args.candidates)])
                within_query_cross_source_cos = torch.tensor([
                    mean_offdiag_cosine(wbar_all[i].permute(1, 0, 2))
                    for i in range(args.candidates)])
                metrics = {
                    "attention_normalized_entropy": summarize_matrix(qent),
                    "attention_max_weight": summarize_matrix(qmax),
                    "within_caption_position_cosine": summarize_matrix(qpos_cos),
                    "within_caption_position_tv_from_mean": summarize_matrix(qpos_tv),
                    "weighted_v_minus_uniform_relative_rms": summarize_matrix(qout_delta),
                    "weighted_v_rms": summarize_matrix(qout_rms),
                    "uniform_v_rms": summarize_matrix(quniform_rms),
                    "same_source_across_caption_cos": summarize_matrix(cross_cos),
                    "same_source_across_caption_tv_from_mean": summarize_matrix(cross_tv),
                    "same_caption_across_source_cos": summarize_matrix(within_query_cross_source_cos),
                    "own_source": {
                        "normalized_entropy_mean": float(diag.mean()),
                        "position_cosine_mean": float(qpos_cos[own, own].mean()),
                        "position_tv_mean": float(qpos_tv[own, own].mean()),
                        "output_delta_mean": float(qout_delta[own, own].mean()),
                    },
                }
                output["windows"].setdefault(str(skip), {})[mode] = metrics
                blob = {
                    "schema": "reader-attention-conditions/v1", "skip": skip,
                    "mode": mode, "sources": sources,
                    "source_counts": source_counts.cpu(),
                    "source_valid": source_valids.cpu(),
                    "query_valid": torch.cat(valids).cpu(),
                    "target_valid": torch.cat(targets).cpu(),
                    "wbar": wbar_all,
                    "entropy": qent, "max_weight": qmax,
                    "position_cosine": qpos_cos, "position_tv": qpos_tv,
                    "output_delta": qout_delta, "actual_v_rms": qout_rms,
                    "uniform_v_rms": quniform_rms,
                    "boundary": "Descriptive attention geometry only; no causal or grounding claim.",
                }
                torch.save(blob, Path(args.features_dir) / f"skip{skip}_{mode}.pt")
        Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
        print("WROTE", args.output, flush=True)
    output["boundary"] = (
        "Near-uniform weights and small caption/source map differences do not prove "
        "zero query conditioning at every token/head; large differences do not prove "
        "correct grounding or CE benefit. Uniform-V is a same-V no-selection baseline, "
        "not a causal zero-source or learned pooling counterfactual. Fixed windows, "
        "one checkpoint, per-head distributions and pre-W_O values; no training.")
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
