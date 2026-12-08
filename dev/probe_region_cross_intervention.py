#!/usr/bin/env python3
"""C61: 2x2 phrase/box cross intervention with optional text-span masking.

For two distinct phrase chains A/B in one sentence, select up to four positive
boxes per chain with disjoint patch unions. Image states are clean/mask-A/
mask-B and text states are clean/mask-span-A/mask-span-B. Every state is
encoded once; all 3x3 combinations are evaluated for both phrases.

Selectivity uses within-pair differences:
  image effect = delta(mask target box) - delta(mask other box)
  text effect  = delta(mask target span) - delta(mask other span)
and the phrase x box interaction (AA - BA) - (AB - BB), where first index is
masked image group and second is evaluated phrase.

Eval-only, same-image annotated boxes. Max four boxes follows the requested
JEPA intervention protocol, not a proof that four is optimal.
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
    box_patch_indices, phrase_token_indices, pool_tokens,
    rank_phrase, read_annotations, read_sentences_official,
)


def choose_box_groups(boxes, phrases):
    """Find two phrase groups with distinct chains and disjoint patch unions."""
    groups = []
    for phrase in phrases:
        indices = [i for i, b in enumerate(boxes) if b["chain_id"] == phrase["chain_id"]]
        if not indices:
            continue
        indices = indices[:4]
        patches = sorted({p for i in indices for p in boxes[i]["indices"]})
        groups.append({"phrase": phrase, "box_indices": indices, "patches": patches})
    for i, a in enumerate(groups):
        for b in groups[i + 1:]:
            if a["phrase"]["chain_id"] == b["phrase"]["chain_id"]:
                continue
            if set(a["patches"]) & set(b["patches"]):
                continue
            if set(a["phrase"]["positions"]) & set(b["phrase"]["positions"]):
                continue
            return a, b
    return None


def mask_ids(ids, positions, mask_id, device):
    out = ids.clone()
    out[0, torch.tensor(sorted(positions), device=ids.device)] = mask_id
    return out.to(device)


def image_mask(n_patches, patches, device):
    m = torch.zeros(1, n_patches, dtype=torch.bool, device=device)
    m[0, torch.tensor(patches, device=device)] = True
    return m


def cos(a, b):
    return float(F.cosine_similarity(a.float(), b.float(), dim=0))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("entities_root")
    p.add_argument("images_root")
    p.add_argument("--eval-images", type=int, default=32)
    p.add_argument("--eval-skip", type=int, default=0)
    p.add_argument("--sentence-index", type=int, default=0)
    p.add_argument("--max-boxes-per-group", type=int, default=4)
    p.add_argument("--image-ids-file", default=None,
                   help="optional JSON from select_c62_ids.py or a plain text ID list")
    p.add_argument("--output", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.to(torch.bfloat16 if device.type == "cuda" else torch.float32).eval()
    image_size = int(cfg.image_size)
    patch_size = 16 if cfg.image_frontend == "siglip2" else int(cfg.vision_patch)
    n_patches = (image_size // patch_size) ** 2
    root = Path(args.entities_root)
    if args.image_ids_file:
        raw_ids = Path(args.image_ids_file).read_text()
        if args.image_ids_file.endswith(".json"):
            payload = json.loads(raw_ids)
            rows = payload.get("selected", payload if isinstance(payload, list) else [])
            ids = [str(x["image_id"] if isinstance(x, dict) else x) for x in rows]
        else:
            ids = [x.strip() for x in raw_ids.splitlines() if x.strip()]
    else:
        ids = [x.strip() for x in (root / "val.txt").read_text().splitlines() if x.strip()]
        ids = ids[args.eval_skip:args.eval_skip + args.eval_images]
    counts = Counter()
    records = []

    for image_id in ids:
        path = Path(args.images_root) / f"{image_id}.jpg"
        if not path.exists():
            path = Path(args.images_root) / image_id
        if not path.exists():
            counts["missing_image"] += 1
            continue
        anno = read_annotations(root / "Annotations" / f"{image_id}.xml")
        sentences = read_sentences_official(root / "Sentences" / f"{image_id}.txt")
        if args.sentence_index >= len(sentences):
            counts["missing_sentence"] += 1
            continue
        sent = sentences[args.sentence_index]
        enc = tok.tok(sent["sentence"], add_special_tokens=True,
                      return_offsets_mapping=True)
        raw = enc["input_ids"][:cfg.text_len]
        text_ids = torch.full((1, cfg.text_len), tok.pad_id, dtype=torch.long)
        text_ids[0, :len(raw)] = torch.tensor(raw)
        text_ids = text_ids.to(device)
        phrases = []
        for phrase in sent["phrases"]:
            if phrase["phrase_id"] not in anno["boxes"]:
                continue
            positions = phrase_token_indices(
                sent["sentence"], phrase["first_word_index"], phrase["phrase"],
                enc["offset_mapping"], cfg.text_len)
            if positions is not None:
                phrases.append({**phrase, "chain_id": phrase["phrase_id"],
                                 "positions": positions})
        with Image.open(path) as pil:
            width, height = pil.size
            img = image_transform(pil, image_size, train=False).unsqueeze(0).to(
                device=device, dtype=next(model.parameters()).dtype)
        boxes = []
        for cid, box_list in anno["boxes"].items():
            for box in box_list:
                indices = box_patch_indices(box, width, height, image_size, patch_size)
                if indices:
                    boxes.append({"chain_id": cid, "box": box, "indices": indices})
        pair = choose_box_groups(boxes, phrases)
        if pair is None:
            counts["skip_no_disjoint_pair"] += 1
            continue
        a, b = pair
        a["box_indices"] = a["box_indices"][:args.max_boxes_per_group]
        b["box_indices"] = b["box_indices"][:args.max_boxes_per_group]
        a["patches"] = sorted({p for i in a["box_indices"] for p in boxes[i]["indices"]})
        b["patches"] = sorted({p for i in b["box_indices"] for p in boxes[i]["indices"]})
        if set(a["patches"]) & set(b["patches"]):
            counts["skip_overlap_after_cap"] += 1
            continue

        # Encode three image states once.
        image_states = {"clean": None, "A": a["patches"], "B": b["patches"]}
        image_z = {}
        for state, patches in image_states.items():
            with torch.no_grad():
                mask = None if state == "clean" else image_mask(n_patches, patches, device)
                z, _ = model.image_online(img, mask=mask)
            image_z[state] = z[0]

        text_states = {"clean": None, "A": a["phrase"]["positions"],
                       "B": b["phrase"]["positions"]}
        text_z = {}
        for state, positions in text_states.items():
            ids_state = text_ids if state == "clean" else mask_ids(
                text_ids, positions, tok.mask_id, device)
            with torch.no_grad():
                zt, _ = model.text_online(ids_state, pad_id=tok.pad_id)
            text_z[state] = zt[0]

        candidate_positive = {}
        for role, group in (("A", a), ("B", b)):
            candidate_positive[role] = [
                i for i, box in enumerate(boxes)
                if box["chain_id"] == group["phrase"]["phrase_id"]]

        for image_state in image_states:
            z = image_z[image_state]
            candidates = [pool_tokens(z, box["indices"]) for box in boxes]
            region_vectors = {
                "A": pool_tokens(z, a["patches"]),
                "B": pool_tokens(z, b["patches"]),
            }
            for text_state in text_states:
                zt = text_z[text_state]
                for role, group in (("A", a), ("B", b)):
                    phrase_vec = pool_tokens(zt, group["phrase"]["positions"])
                    ranked = rank_phrase(phrase_vec, candidates, candidate_positive[role])
                    records.append({
                        "image_id": image_id,
                        "image_state": image_state, "text_state": text_state,
                        "phrase_role": role, "text_masked": text_state,
                        "phrase": group["phrase"]["phrase"],
                        "chain_id": group["phrase"]["phrase_id"],
                        "n_boxes": len(group["box_indices"]),
                        "n_patches": len(group["patches"]),
                        "n_text_tokens": len(group["phrase"]["positions"]),
                        "phrase_words": len(group["phrase"]["phrase"].split()),
                        "first_word_index": group["phrase"]["first_word_index"],
                        "phrase_type": "/".join(group["phrase"].get("phrase_type", [])),
                        "box_areas": [
                            (boxes[i]["box"][2] - boxes[i]["box"][0])
                            * (boxes[i]["box"][3] - boxes[i]["box"][1])
                            for i in group["box_indices"]],
                        "region_cos": cos(region_vectors[role], phrase_vec),
                        "rank": ranked["best_rank"], "top1": ranked["top1_any"],
                        "top5": ranked["top5_any"],
                    })
                    counts["records"] += 1
        counts["pairs"] += 1

    # Baseline-relative effects and double-difference selectivity.
    by_key = {(r["image_id"], r["image_state"], r["text_state"], r["phrase_role"]): r
              for r in records}
    effects = []
    for r in records:
        if r["image_state"] == "clean" and r["text_state"] == "clean":
            continue
        base = by_key[(r["image_id"], "clean", "clean", r["phrase_role"])]
        effects.append({**r, "delta_cos": r["region_cos"] - base["region_cos"],
                        "delta_rank": r["rank"] - base["rank"]})
    # Image-only and text-only target-other contrasts, plus full interaction.
    summary = {}
    for modality in ("image", "text"):
        for evaluated in ("A", "B"):
            rows = []
            for image_id in {r["image_id"] for r in records}:
                target_state = evaluated
                other_state = "B" if evaluated == "A" else "A"
                if modality == "image":
                    tk = (image_id, target_state, "clean", evaluated)
                    ok = (image_id, other_state, "clean", evaluated)
                else:
                    tk = (image_id, "clean", target_state, evaluated)
                    ok = (image_id, "clean", other_state, evaluated)
                if tk not in by_key or ok not in by_key:
                    continue
                base = by_key[(image_id, "clean", "clean", evaluated)]
                t, o = by_key[tk], by_key[ok]
                rows.append({
                    "image_id": image_id,
                    "target_minus_other_delta_cos": (t["region_cos"] - base["region_cos"])
                        - (o["region_cos"] - base["region_cos"]),
                    "target_minus_other_delta_rank": (t["rank"] - base["rank"])
                        - (o["rank"] - base["rank"]),
                })
            if rows:
                summary[f"{modality}_target={evaluated}"] = {
                    "n": len(rows),
                    "target_minus_other_cos_mean": sum(x["target_minus_other_delta_cos"] for x in rows) / len(rows),
                    "target_minus_other_rank_mean": sum(x["target_minus_other_delta_rank"] for x in rows) / len(rows),
                }
    interactions = []
    for image_id in {r["image_id"] for r in records}:
        keys = [(image_id, s, "clean", p) for s in ("A", "B") for p in ("A", "B")]
        if not all(k in by_key for k in keys):
            continue
        aa, ba, ab, bb = [by_key[k] for k in keys]
        # (mask A, eval A - mask B, eval A) - (mask A, eval B - mask B, eval B)
        interactions.append({
            "image_id": image_id,
            "cos_interaction": (aa["region_cos"] - ba["region_cos"])
                - (ab["region_cos"] - bb["region_cos"]),
            "rank_interaction": (aa["rank"] - ba["rank"]) - (ab["rank"] - bb["rank"]),
        })
    if interactions:
        summary["phrase_x_box_interaction"] = {
            "n": len(interactions),
            "cos_mean": sum(x["cos_interaction"] for x in interactions) / len(interactions),
            "rank_mean": sum(x["rank_interaction"] for x in interactions) / len(interactions),
        }
    out = {
        "ckpt": args.ckpt, "step": blob.get("step"), "image_frontend": cfg.image_frontend,
        "patch_size": patch_size, "max_boxes_per_group": args.max_boxes_per_group,
        "protocol": "A/B distinct chains, disjoint patch unions and text spans; up to four boxes/group; "
                    "3 image x 3 text states; rank against all same-image annotated boxes",
        "counts": dict(counts), "summary": summary, "records": records,
        "boundary": "Eval-only small sample. Text masking replaces phrase subwords with mask_id while valid/"
                    "attention mask stays unchanged; image masks are encoder patch masks. Region cosine uses "
                    "the masked group's patch union. No detector proposals, cross-image negatives, training "
                    "benefit or proof of semantic selectivity; max four boxes is not tuned here.",
    }
    Path(args.output).write_text(json.dumps(out, indent=2))
    print(json.dumps({"counts": counts, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
