#!/usr/bin/env python
"""Encode captions from an NPZ gallery with the native SigLIP text tower.

The input must contain ``caption`` and row identifiers.  Output rows preserve
input order and include both no-mask and valid-mask pooler outputs for audit.
This is a frozen-teacher utility, not a student encoder or training script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gallery_npz")
    p.add_argument("--output", required=True)
    p.add_argument("--model", default="google/siglip2-base-patch16-224")
    p.add_argument("--text-length", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("caption teacher encoding requires CUDA")

    gallery = np.load(args.gallery_npz, allow_pickle=True)
    captions = [str(x) for x in gallery["caption"]]
    n = len(captions)
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).cuda().eval()
    none_rows, valid_rows = [], []
    with torch.no_grad():
        for start in range(0, n, args.batch_size):
            batch = captions[start:start + args.batch_size]
            enc = tok(batch, padding="max_length", max_length=args.text_length,
                      truncation=True, return_tensors="pt")
            ids = enc.input_ids.cuda()
            # C207 captions were encoded with add_special_tokens=True and right
            # padding; verify that the explicit tokenizer protocol matches.
            if start == 0:
                print("tokenizer keys", list(enc.keys()), "ids", tuple(ids.shape),
                      "pad", tok.pad_token_id, flush=True)
            none_rows.append(model.text_model(
                input_ids=ids, attention_mask=None).pooler_output.float().cpu())
            valid_rows.append(model.text_model(
                input_ids=ids, attention_mask=(ids != tok.pad_token_id).long()
            ).pooler_output.float().cpu())
            if stop := min(start + args.batch_size, n):
                if stop % 512 == 0 or stop == n:
                    print(f"encoded {stop}/{n}", flush=True)

    arrays = {
        "teacher_text_nomask": torch.cat(none_rows).numpy(),
        "teacher_text_valid": torch.cat(valid_rows).numpy(),
    }
    meta = {
        "model": args.model,
        "gallery": args.gallery_npz,
        "gallery_sha256": hashlib.sha256(
            Path(args.gallery_npz).read_bytes()).hexdigest(),
        "n": n,
        "row_indices": list(range(n)),
        "text_length": args.text_length,
        "protocol": "AutoTokenizer max_length padding/truncation; no-mask omits "
                    "attention_mask and uses physical-last pooler; valid passes "
                    "ids!=pad. Output row order is gallery order.",
        "captions": captions,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, metadata=json.dumps(meta), **arrays)
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
