#!/usr/bin/env python
"""Read-only core gain probe: per-block, pre/post final-norm pooled features.

Extracts masked-mean features at the encoder head, every core block, the input
and output of the core's final norm, and the encoder output.  No training, no
weight writes.  Designed for answering where a semantic direction is lost.

Example:
  python dev/probe_core_gain.py CKPT \
    --eval-pt /path/eval_fixed_1024.pt \
    --test-pt /path/test_512.pt \
    --output /path/core_gain.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.common.eval_set import load_fixed_eval  # noqa: E402
from inference.run import load_checkpoint  # noqa: E402
from model.encoder import masked_token_mean  # noqa: E402


def _as_tensor(value):
    if torch.is_tensor(value):
        return value
    if isinstance(value, (tuple, list)) and value and torch.is_tensor(value[0]):
        return value[0]
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("--eval-pt", required=True, help="fit/val fixed eval set")
    p.add_argument("--test-pt", required=True, help="untouched test fixed eval set")
    p.add_argument("--output", required=True, help=".npz output")
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA")
    device = torch.device("cuda")
    model, cfg, tokenizer = load_checkpoint(args.ckpt, device)
    model.eval()
    pad_id = int(tokenizer.pad_id)
    mask_id = int(getattr(tokenizer, "mask_id", 4))
    enc_i, enc_t = model.image_online, model.text_online
    core_i, core_t = enc_i.core, enc_t.core
    shared = core_i is core_t
    current = {"modality": None}
    capture = {}
    pooled = {}
    handles = []

    def put(key, value):
        tensor = _as_tensor(value)
        if tensor is not None:
            capture[key] = tensor.detach()

    def head_hook(modality):
        def fn(_module, _inputs, output):
            put(f"{modality}_head", output)
        return fn

    def core_hooks(core, fixed_modality=None):
        blocks = getattr(core, "blocks", None)
        if blocks is not None:
            for index, block in enumerate(blocks):
                def fn(_module, _inputs, output, index=index):
                    modality = fixed_modality or current["modality"]
                    if modality:
                        put(f"{modality}_block{index}", output)
                handles.append(block.register_forward_hook(fn))
        norm = getattr(core, "norm", None)
        if norm is not None:
            def pre(_module, inputs):
                modality = fixed_modality or current["modality"]
                if modality and inputs:
                    put(f"{modality}_pre_norm", inputs[0])

            def post(_module, _inputs, output):
                modality = fixed_modality or current["modality"]
                if modality:
                    put(f"{modality}_final_norm", output)
            handles.append(norm.register_forward_pre_hook(pre))
            handles.append(norm.register_forward_hook(post))

    handles.append(enc_i.head.register_forward_hook(head_hook("image")))
    handles.append(enc_t.head.register_forward_hook(head_hook("text")))
    if shared:
        core_hooks(core_i)
    else:
        core_hooks(core_i, "image")
        core_hooks(core_t, "text")

    def flush(modality, valid):
        keys = [k for k in capture if k.startswith(modality + "_")]
        for key in keys:
            tensor = capture.pop(key)
            value = masked_token_mean(tensor.float(), valid)
            pooled.setdefault(key, []).append(value.cpu())

    text_ids_all = []
    row_source = []
    n_val = n_test = 0
    try:
        for path, source in ((args.eval_pt, 0), (args.test_pt, 1)):
            images, text_ids, _captions, _meta = load_fixed_eval(path)
            n = int(images.size(0))
            if source == 0:
                n_val = n
            else:
                n_test = n
            for start in range(0, n, int(args.batch_size)):
                end = min(start + int(args.batch_size), n)
                image = images[start:end].float().to(device) / 255.0
                ids = text_ids[start:end].long().to(device)
                current["modality"] = "image"
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    zi, vi = enc_i(image)
                flush("image", vi)
                current["modality"] = "text"
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    zt, vt = enc_t(ids, pad_id=pad_id)
                flush("text", vt)
                pooled.setdefault("image_z", []).append(
                    masked_token_mean(zi.float(), vi).cpu())
                pooled.setdefault("text_z", []).append(
                    masked_token_mean(zt.float(), vt).cpu())
                text_ids_all.append(ids.cpu())
                row_source.extend([source] * (end - start))
    finally:
        for handle in handles:
            handle.remove()

    arrays = {}
    for key, values in pooled.items():
        arrays[key] = torch.cat(values, dim=0).numpy()
    # All rows must be present for every captured key.
    for key, value in arrays.items():
        if value.shape[0] != n_val + n_test:
            raise RuntimeError(f"{key} rows={value.shape[0]} expected {n_val + n_test}")
    max_len = max(x.size(1) for x in text_ids_all)
    text_ids = torch.full((n_val + n_test, max_len), pad_id, dtype=torch.long)
    cursor = 0
    for chunk in text_ids_all:
        text_ids[cursor:cursor + chunk.size(0), :chunk.size(1)] = chunk
        cursor += chunk.size(0)
    arrays["text_ids"] = text_ids.numpy()
    arrays["row_source"] = np.asarray(row_source, dtype=np.int8)
    special = {int(x) for x in (getattr(cfg, "text_special_token_ids", ()) or ())}
    special.update({int(x) for x in (getattr(getattr(tokenizer, "tok", None),
                                              "all_special_ids", []) or [])})
    special.update({pad_id, mask_id})
    arrays["special_ids"] = np.asarray(sorted(special), dtype=np.int64)
    block_types = [type(b).__name__ for b in getattr(core_i, "blocks", [])]
    arrays["block_types"] = np.asarray(block_types)
    arrays["pad_id"] = np.asarray(pad_id, dtype=np.int64)
    arrays["mask_id"] = np.asarray(mask_id, dtype=np.int64)
    arrays["vocab_size"] = np.asarray(
        int(getattr(cfg, "caption_bow_vocab_size", 0) or tokenizer.vocab_size),
        dtype=np.int64)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    meta = {
        "ckpt": str(args.ckpt), "eval_pt": str(args.eval_pt),
        "test_pt": str(args.test_pt), "n_val": n_val, "n_test": n_test,
        "shared_core": bool(shared), "block_types": block_types,
        "features": sorted(k for k in arrays if k.startswith(("image_", "text_"))),
        "boundary": "read-only pooled features; no training or weight writes",
    }
    out.with_suffix(".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
