#!/usr/bin/env python3
"""C62: phrase-span cross-modal CE under image-group interventions.

Uses an all-mask text query to prevent direct answer leakage. For each image
state clean/mask-A/mask-B, reads image tokens through txt_from_img and computes
mean NLL over original clean phrase subword positions for A and B.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from data_prepare.hf_datasets import image_transform
from dev.common.ckpt import build_model, load_blob
from dev.probe_region_phrase import (
    box_patch_indices, phrase_token_indices, read_annotations,
    read_sentences_official,
)
from dev.probe_region_cross_intervention import choose_box_groups, image_mask


def span_nll(decoder, reader, query_z, query_valid, source_z, source_valid,
             target_ids, positions, pad_id, decoder_valid):
    z = reader(query_z, source_z, q_valid=query_valid, source_valid=source_valid)
    valid = query_valid if decoder_valid else None
    h = decoder(z, return_logits=False, valid=valid)
    logits = decoder.head(h)[0]
    idx = torch.tensor(sorted(positions), device=logits.device)
    target = target_ids[0, idx]
    return float(F.cross_entropy(logits[idx], target, reduction="mean"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("entities_root")
    ap.add_argument("images_root")
    ap.add_argument("--image-ids-file", required=True)
    ap.add_argument("--max-images", type=int, default=57)
    ap.add_argument("--max-boxes-per-group", type=int, default=4)
    ap.add_argument("--decoder-valid", action="store_true")
    ap.add_argument("--query-mode", choices=["allmask", "visible", "targetmask"], default="allmask",
                    help="allmask removes raw text; visible uses clean ids (leakage diagnostic); "
                         "targetmask replaces only the two phrase spans")
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    device = torch.device("cuda")
    blob = load_blob(a.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.to(torch.bfloat16).eval()
    image_size = int(cfg.image_size)
    patch = 16 if cfg.image_frontend == "siglip2" else int(cfg.vision_patch)
    n_patches = (image_size // patch) ** 2
    root = Path(a.entities_root)
    payload = json.loads(Path(a.image_ids_file).read_text())
    ids = [str(x["image_id"] if isinstance(x, dict) else x)
           for x in payload.get("selected", [])][:a.max_images]
    counts = Counter()
    records = []
    for image_id in ids:
        path = Path(a.images_root) / f"{image_id}.jpg"
        if not path.exists():
            path = Path(a.images_root) / image_id
        anno = read_annotations(root / "Annotations" / f"{image_id}.xml")
        sent = read_sentences_official(root / "Sentences" / f"{image_id}.txt")[0]
        enc = tok.tok(sent["sentence"], add_special_tokens=True, return_offsets_mapping=True)
        raw = enc["input_ids"][:cfg.text_len]
        clean_ids = torch.full((1, cfg.text_len), tok.pad_id, dtype=torch.long, device=device)
        clean_ids[0, :len(raw)] = torch.tensor(raw, device=device)
        valid = clean_ids != tok.pad_id
        phrases = []
        for p in sent["phrases"]:
            if p["phrase_id"] not in anno["boxes"]:
                continue
            pos = phrase_token_indices(sent["sentence"], p["first_word_index"], p["phrase"],
                                        enc["offset_mapping"], cfg.text_len)
            if pos is not None:
                phrases.append({**p, "chain_id": p["phrase_id"], "positions": pos})
        with Image.open(path) as pil:
            w, h = pil.size
            img = image_transform(pil, image_size, train=False).unsqueeze(0).to(
                device=device, dtype=next(model.parameters()).dtype)
        boxes = []
        for cid, bl in anno["boxes"].items():
            for box in bl:
                idx = box_patch_indices(box, w, h, image_size, patch)
                if idx:
                    boxes.append({"chain_id": cid, "indices": idx, "box": box})
        pair = choose_box_groups(boxes, phrases)
        if pair is None:
            counts["skip_pair"] += 1
            continue
        groups = {}
        for role, g in zip(("A", "B"), pair):
            inds = g["box_indices"][:a.max_boxes_per_group]
            groups[role] = sorted({p for i in inds for p in boxes[i]["indices"]})
        if a.query_mode == "allmask":
            query_ids = clean_ids.masked_fill(valid, tok.mask_id)
        elif a.query_mode == "targetmask":
            query_ids = clean_ids.clone()
            for g in pair:
                idx = torch.tensor(g["phrase"]["positions"], device=device)
                query_ids[0, idx] = tok.mask_id
        else:
            query_ids = clean_ids
        with torch.no_grad():
            query_z, qv = model.text_online(query_ids, pad_id=tok.pad_id)
        for state in ("clean", "A", "B"):
            with torch.no_grad():
                mask = None if state == "clean" else image_mask(n_patches, groups[state], device)
                source_z, sv = model.image_online(img, mask=mask)
                for role, g in zip(("A", "B"), pair):
                    nll = span_nll(
                        model.text_decoder, model.txt_from_img, query_z, qv,
                        source_z, sv, clean_ids, g["phrase"]["positions"],
                        tok.pad_id, a.decoder_valid)
                    records.append({
                        "image_id": image_id, "image_state": state, "phrase_role": role,
                        "phrase": g["phrase"]["phrase"], "chain_id": g["phrase"]["phrase_id"],
                        "phrase_type": "/".join(g["phrase"].get("phrase_type", [])),
                        "phrase_words": len(g["phrase"]["phrase"].split()),
                        "first_word_index": g["phrase"]["first_word_index"],
                        "n_positions": len(g["phrase"]["positions"]),
                        "n_boxes": len(g["box_indices"][:a.max_boxes_per_group]),
                        "ce": nll,
                    })
        counts["pairs"] += 1
    summary = {}
    for role in ("A", "B"):
        for target in ("A", "B"):
            vals = []
            by = {(r["image_id"], r["image_state"], r["phrase_role"]): r for r in records}
            for image_id in {r["image_id"] for r in records}:
                base = by[(image_id, "clean", role)]
                t = by[(image_id, target, role)]
                other = "B" if target == "A" else "A"
                o = by[(image_id, other, role)]
                vals.append((t["ce"] - base["ce"]) - (o["ce"] - base["ce"]))
            if vals:
                summary[f"eval={role},target={target}"] = {
                    "n": len(vals), "target_minus_other_delta_ce_mean": sum(vals) / len(vals),
                    "target_worse_fraction": sum(v > 0 for v in vals) / len(vals),
                }
    out = {"ckpt": a.ckpt, "protocol": "all-mask text query; phrase-position mean CE; "
           "image source clean/mask-A/mask-B; target-other relative to clean",
           "decoder_valid": a.decoder_valid, "counts": dict(counts),
           "summary": summary, "records": records,
           "boundary": "Small enriched multi-box sample; CE depends on query mask protocol, "
                       "token positions and large-vocab decoder. Not full candidate retrieval, "
                       "training benefit, causal proof or semantic selectivity."}
    Path(a.output).write_text(json.dumps(out, indent=2))
    print(json.dumps({"counts": counts, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
