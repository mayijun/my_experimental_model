#!/usr/bin/env python3
"""Prepare a low-rank LLaDA wte initialization artifact.

Usage:
  python dev/prepare_llada_embedding_init.py --output /path/llada_init.pt
  python dev/prepare_llada_embedding_init.py --wte /path/wte.pt --rank 128 --output init.pt

The default remote path uses HTTP Range requests to fetch only the safetensors
shard bytes containing the word embedding, not the full 8B model.  The output
contains U_r, R_r, eigenvalues and reconstruction-energy metadata.  It is an
initialization artifact, not a checkpoint or a semantic-preservation proof.
"""
import argparse
import json
import struct
import sys
import urllib.request
from pathlib import Path


def _get_range(url, start, end, timeout=180):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        data = response.read()
        status = getattr(response, "status", None)
        content_range = response.headers.get("Content-Range")
    expected = end - start + 1
    if len(data) != expected or status != 206:
        raise RuntimeError(
            f"Range request failed: status={status}, got={len(data)}, "
            f"expected={expected}, Content-Range={content_range}")
    return data


def fetch_wte(model_id, key_hint=None):
    base = f"https://hf-mirror.com/{model_id}/resolve/main/"
    with urllib.request.urlopen(base + "model.safetensors.index.json", timeout=120) as r:
        index = json.load(r)
    weight_map = index["weight_map"]
    candidates = [k for k in weight_map if k.endswith("wte.weight")
                  or k.endswith("embed_tokens.weight")]
    if key_hint:
        candidates = [k for k in candidates if key_hint in k]
    if len(candidates) != 1:
        raise RuntimeError(f"cannot uniquely identify embedding key: {candidates}")
    key = candidates[0]
    shard = weight_map[key]
    url = base + shard
    header_size = struct.unpack("<Q", _get_range(url, 0, 7))[0]
    header = json.loads(_get_range(url, 8, 7 + header_size))
    meta = header[key]
    if meta["dtype"] != "BF16":
        raise RuntimeError(f"expected BF16 wte, got {meta['dtype']}")
    start = 8 + header_size + meta["data_offsets"][0]
    end = 8 + header_size + meta["data_offsets"][1] - 1
    raw = _get_range(url, start, end, timeout=600)
    import torch
    weight = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(meta["shape"])
    return weight, {"model": model_id, "key": key, "shard": shard, "url": url}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-id", default="GSAI-ML/LLaDA-8B-Instruct")
    ap.add_argument("--key-hint", default=None)
    ap.add_argument("--wte", default=None, help="optional local .pt containing 'weight' or a tensor")
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="auto", help="auto|cpu|cuda")
    args = ap.parse_args(argv)
    import torch

    source = {}
    if args.wte:
        blob = torch.load(args.wte, map_location="cpu", weights_only=False)
        weight = blob["weight"] if isinstance(blob, dict) else blob
        source = {"wte": str(args.wte)}
    else:
        weight, source = fetch_wte(args.model_id, args.key_hint)
    if weight.ndim != 2:
        raise ValueError(f"wte must be [V,Q], got {tuple(weight.shape)}")
    v, q = weight.shape
    if not 1 <= args.rank <= min(q, 1024):
        raise ValueError(f"rank must be in [1,min(Q,1024)], got {args.rank}")
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    e = weight.to(device=device, dtype=torch.float32)
    gram = e.t() @ e
    eig, right = torch.linalg.eigh(gram)
    eig = eig.flip(0)[:args.rank].clamp_min(0)
    right = right.flip(1)[:, :args.rank]
    singular = eig.sqrt()
    left = (e @ right) / singular.clamp_min(1e-12).unsqueeze(0)
    total = float(torch.linalg.vector_norm(e).square())
    energy = float(eig.sum() / max(total, 1e-30))
    out = {
        "left_vectors": left.cpu(),
        "right_vectors": right.cpu(),
        "eigenvalues": eig.cpu(),
        "singular_values": singular.cpu(),
        "shape": [v, q],
        "energy_fraction_rank": energy,
        "source": source,
        "boundary": "top-r SVD of wte only; no transformer weights or semantic guarantee",
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.output)
    print(json.dumps({"output": args.output, "shape": [v, q], "rank": args.rank,
                      "energy_fraction_rank": energy, **source}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
