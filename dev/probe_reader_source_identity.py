#!/usr/bin/env python3
"""Capture query x source reader messages for identity-readout analysis.

For each text query i and candidate image source j, m[i,j] is the valid-query
mean of ``txt_from_img._attend`` output (after reader.out, before residual q).
The saved [Q,C,d] tensor supports leave-one-query-out source prototype tests.
No optimizer, training, source replacement or semantic-pair claim is involved.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import text_content_mask  # noqa: E402
from inference.run import load_checkpoint  # noqa: E402


def pooled_tokens(x, valid):
    w = valid.to(x.dtype).unsqueeze(-1)
    return (x * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--candidates", type=int, default=32)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--shuffle-buffer", type=int, default=0)
    ap.add_argument("--candidate-batch", type=int, default=8)
    ap.add_argument("--output", required=True, help=".pt feature blob")
    ap.add_argument("--metadata-output", required=True)
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    model, cfg, tok = load_checkpoint(args.ckpt, device)
    model.eval()
    pad_id, mask_id = tok.pad_id, tok.mask_id
    manifest = json.loads(Path(args.manifest).read_text())
    gen = mixture_iterator(
        manifest["eval"], tok, pad_id, cfg.text_len, cfg.image_size,
        seed=args.seed, shuffle_buffer=args.shuffle_buffer,
        include_source=True, augment=False)
    for _ in range(args.skip):
        next(gen)
    dtype = next(model.image_online.parameters()).dtype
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
        zv = [z[1] for z in source_z]
        modes = {}
        for mode in ("context", "allmask"):
            messages = []
            queries = []
            for i in range(len(images)):
                masked = ids[i].clone()
                if mode == "allmask":
                    masked[valids[i]] = mask_id
                else:
                    masked[targets[i]] = mask_id
                q, _ = model.text_online(masked, pad_id=pad_id)
                # C66+ may adapt Q before qkv.  Capture the actual attention
                # input while leaving the reader residual/MLP out of messages.
                q_for_attn = (model.txt_from_img.q_adapter(q)
                              if model.txt_from_img.q_adapter is not None else q)
                q_mean = pooled_tokens(q_for_attn, valids[i])[0]
                queries.append(q_mean.float().cpu())
                rows = []
                for start in range(0, len(images), args.candidate_batch):
                    stop = min(start + args.candidate_batch, len(images))
                    count = stop - start
                    qb = q_for_attn.expand(count, -1, -1)
                    zb = torch.cat([z[0] for z in source_z[start:stop]], dim=0)
                    vb = torch.cat([v for v in zv[start:stop]], dim=0)
                    h = model.txt_from_img._attend(qb, zb, vb)
                    hm = pooled_tokens(h, valids[i].expand(count, -1))
                    rows.append(hm.float().cpu())
                messages.append(torch.cat(rows, dim=0))
            modes[mode] = {
                # rows=query i, columns=source candidate j.
                "messages": torch.stack(messages),
                "query_mean": torch.stack(queries),
            }
            print(mode, tuple(modes[mode]["messages"].shape), flush=True)
        source_mean = torch.stack([
            pooled_tokens(z[0], v)[0].float().cpu()
            for z, v in zip(source_z, zv)])
    blob = {
        "schema": "reader-source-identity/v1",
        "ckpt": args.ckpt,
        "skip": args.skip,
        "seed": args.seed,
        "sources": sources,
        "own_source_columns": list(range(len(images))),
        "source_mean_z": source_mean,
        "modes": modes,
        "pooling": "mean over valid query positions of reader._attend output after out, before q residual",
        "boundary": "Source identity readout is not image-text semantic pairing. LOO prototypes use other queries for every candidate; no training or causal conclusion.",
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, args.output)
    metadata = {k: v for k, v in blob.items() if k not in ("modes", "source_mean_z")}
    metadata["shape"] = {m: list(v["messages"].shape) for m, v in modes.items()}
    Path(args.metadata_output).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print("WROTE", args.output)


if __name__ == "__main__":
    main()
