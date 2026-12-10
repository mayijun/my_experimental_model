#!/usr/bin/env python3
"""C169 follow-up: layerwise spectra under pre/post relation normalization.

For each checkpoint and requested forward position, capture each modality's
frontend output, shared-core block outputs and final Z.  Valid token rows from
all samples are pooled into one centered covariance.  Descriptive geometry
only: not independent-sample inference, alignment, or semantic evidence.

Example:
  python dev/probe_norm_position_layers.py CKPT MANIFEST --positions pre,post \
    --samples 32 --output out.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob  # noqa: E402
from dev.common.stats import covariance_spectrum  # noqa: E402
from model.cumulative_memory import aggregate  # noqa: E402
from training.losses import maybe_autocast  # noqa: E402


def set_position(model, position):
    if position not in ("pre", "post"):
        raise ValueError(position)
    modules = [model.img_from_txt, model.txt_from_img]
    if model.shared_online is not None:
        modules.append(model.shared_online)
    for module in modules:
        for block in module.modules():
            if hasattr(block, "norm_position"):
                block.norm_position = position


def spectrum(rows):
    if rows.numel() == 0:
        return {"valid": False, "reason": "no rows"}
    n, mu, C, _m3, _m4 = aggregate(rows)
    out = covariance_spectrum(C, n)
    out["rows"] = int(n.detach())
    out["rms"] = float(rows.detach().float().square().mean().sqrt())
    d = rows.size(-1)
    out["mean_sq_over_d"] = float(mu.detach().square().sum() / d)
    out["centered_trace_over_d"] = out.get("total_trace", 0.0) / d if out.get("valid") else None
    return out


def within_sequence_spectrum(chunks):
    """Center each B=1 sequence separately, then pool unnormalized W."""
    chunks = [x for x in chunks if x.numel()]
    if not chunks:
        return {"valid": False, "reason": "no rows"}
    d = chunks[0].size(-1)
    C = torch.zeros(d, d, dtype=torch.float32, device=chunks[0].device)
    total_n = 0
    for x in chunks:
        n = x.size(0)
        total_n += n
        xc = x.float() - x.float().mean(0, keepdim=True)
        C += xc.t() @ xc
    out = covariance_spectrum(C, float(total_n))
    out["rows"] = total_n
    out["sequences"] = len(chunks)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--positions", default="pre,post")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    blob = load_blob(a.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.to(dtype=torch.bfloat16)
    model.eval()
    manifest = json.loads(Path(a.manifest).read_text())
    gen = mixture_iterator(manifest["eval"], tok, tok.pad_id, cfg.text_len,
                           cfg.image_size, seed=a.seed, shuffle_buffer=0,
                           include_source=True, augment=False)
    for _ in range(a.skip):
        next(gen)
    batches = []
    for i in range(a.samples):
        img, ids, source = next(gen)[:3]
        ids = torch.as_tensor(ids).unsqueeze(0).to(device)
        batches.append((i, str(source), img.unsqueeze(0).to(device, torch.bfloat16),
                        ids, ids != tok.pad_id))

    positions = [x.strip() for x in a.positions.split(",") if x.strip()]
    result = {"schema": "c169_norm_position_layers_v1", "ckpt": a.ckpt,
              "checkpoint_step": blob.get("step"), "samples": a.samples,
              "skip": a.skip, "seed": a.seed, "records": []}
    core = model.shared_online
    for position in positions:
        set_position(model, position)
        stores = {}
        handles = []
        current = {"mod": "image", "valid": None}

        def store(name, value, valid=None):
            if isinstance(value, tuple):
                value = value[0]
            if value.ndim == 2:
                value = value.unsqueeze(0)
            if current["mod"] == "image":
                # SigLIP's native patch grid need not equal cfg.vision_patch;
                # image encoder returns one valid row per actual token.
                valid = torch.ones(value.shape[:2], dtype=torch.bool, device=value.device)
            elif valid is None:
                valid = current["valid"]
            stores.setdefault(name, {"image": [], "text": []})[current["mod"]].append(
                value[valid].detach().float())

        for _mod, encoder in (("image", model.image_online), ("text", model.text_online)):
            handles.append(encoder.frontend.register_forward_hook(
                lambda _m, _i, out: store("frontend_out", out[0])))
            handles.append(encoder.head.register_forward_hook(
                lambda _m, _i, out: store("head_out", out)))
        if core is not None:
            for bi, block in enumerate(core.blocks):
                handles.append(block.register_forward_hook(
                    lambda _m, _i, out, bi=bi: store(f"core_block{bi}", out)))
        for name, reader in (("reader_img_from_txt", model.img_from_txt),
                             ("reader_txt_from_img", model.txt_from_img)):
            handles.append(reader.register_forward_hook(
                lambda _m, _i, out, n=name: store(n, out)))
        try:
            for _index, _source, img, ids, valid in batches:
                current["mod"] = "image"
                with torch.no_grad(), maybe_autocast(device):
                    zi, vi = model.image_online(img)
                store("final_z", zi, vi)
                current["mod"] = "text"
                current["valid"] = valid
                with torch.no_grad(), maybe_autocast(device):
                    zt, vt = model.text_online(ids, pad_id=tok.pad_id)
                store("final_z", zt, vt)
                # Reader geometry uses clean text queries and the paired source;
                # it is not the CE mask/query protocol and is not a retrieval score.
                with torch.no_grad(), maybe_autocast(device):
                    model.img_from_txt(zt, zt, q_valid=vt, source_valid=vt)
                    model.txt_from_img(zt, zi, q_valid=vt, source_valid=vi)
        finally:
            for h in handles:
                h.remove()
        layers = {}
        for name, mods in stores.items():
            layers[name] = {}
            for mod, chunks in mods.items():
                if not chunks:
                    continue
                layers[name][mod] = spectrum(torch.cat(chunks, 0))
                layers[name][mod]["within_sequence"] = within_sequence_spectrum(chunks)
        result["records"].append({"position": position, "layers": layers})
        print("DONE", position, "layers", sorted(layers), flush=True)
    Path(a.output).write_text(json.dumps(result, indent=2) + "\n")
    print("WROTE", a.output)


if __name__ == "__main__":
    main()
