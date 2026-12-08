#!/usr/bin/env python3
"""C60: causal region-mask interventions for Flickr30k Entities phrases.

Real images are re-encoded with the encoder's patch-mask interface. For each
phrase and one positive box, equal-cardinality masks target:
  - inside the positive box (target)
  - a different annotated box (other_box)
  - uniformly sampled patches anywhere (random_same_n)
  - outside the positive box (outside_same_n)

Metrics are changes in positive-region cosine and same-image best-positive
rank. This is an eval-only intervention, not a training objective.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from data_prepare.hf_datasets import image_transform
from dev.common.ckpt import build_model, load_blob
from dev.probe_region_phrase import (
    box_patch_indices, phrase_token_indices, pool_tokens,
    rank_phrase, read_annotations, read_sentences_official, summarize_rank,
)


def choose_k(indices, fraction, rng):
    n = len(indices)
    k = max(1, int(round(fraction * n))) if fraction > 0 else 0
    k = min(n, k)
    return set(rng.sample(list(indices), k))


def outside_candidates(total, inside):
    return sorted(set(range(total)) - set(inside))


def other_box_candidates(boxes, target_index):
    out = []
    for i, b in enumerate(boxes):
        if i != target_index:
            out.extend(b["indices"])
    return sorted(set(out) - set(boxes[target_index]["indices"]))


def random_any_candidates(total, inside):
    # Sampling may include the target box; this is a global equal-n control, not
    # an exactly disjoint control. outside_same_n is the disjoint background arm.
    return list(range(total))


def make_mask(n_patches, selected, device):
    mask = torch.zeros(1, n_patches, dtype=torch.bool, device=device)
    if selected:
        mask[0, torch.tensor(sorted(selected), device=device)] = True
    return mask


def cos(a, b):
    return float(F.cosine_similarity(a.float(), b.float(), dim=0))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("entities_root")
    p.add_argument("images_root")
    p.add_argument("--eval-images", type=int, default=16)
    p.add_argument("--eval-skip", type=int, default=0)
    p.add_argument("--sentences-per-image", type=int, default=1)
    p.add_argument("--fractions", default="0.5,1.0")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--output", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.to(torch.bfloat16 if device.type == "cuda" else torch.float32).eval()
    image_size = int(cfg.image_size)
    patch_size = int(getattr(cfg, "vision_patch", 16))
    if getattr(cfg, "image_frontend", "patch") == "siglip2":
        patch_size = 16
    grid = image_size // patch_size
    n_patches = grid * grid
    root = Path(args.entities_root)
    ids = [x.strip() for x in (root / "val.txt").read_text().splitlines() if x.strip()]
    ids = ids[args.eval_skip:args.eval_skip + args.eval_images]
    fractions = [float(x) for x in args.fractions.split(",") if x]
    arms = ("clean", "target", "other_box", "random_same_n", "outside_same_n", "all_patches")
    records = []
    counts = Counter()

    for image_id in ids:
        path = Path(args.images_root) / f"{image_id}.jpg"
        if not path.exists():
            path = Path(args.images_root) / image_id
        if not path.exists():
            counts["missing_image"] += 1
            continue
        anno = read_annotations(root / "Annotations" / f"{image_id}.xml")
        sentences = read_sentences_official(root / "Sentences" / f"{image_id}.txt")
        with Image.open(path) as pil:
            width, height = pil.size
            clean_img = image_transform(pil, image_size, train=False).unsqueeze(0).to(
                device=device, dtype=next(model.parameters()).dtype)
        text_ids = None
        phrases = []
        for sent in sentences[:args.sentences_per_image]:
            enc = tok.tok(sent["sentence"], add_special_tokens=True,
                          return_offsets_mapping=True)
            raw = enc["input_ids"][:cfg.text_len]
            text_ids = torch.full((1, cfg.text_len), tok.pad_id, dtype=torch.long)
            text_ids[0, :len(raw)] = torch.tensor(raw)
            with torch.no_grad():
                zt, _ = model.text_online(text_ids.to(device), pad_id=tok.pad_id)
            for phrase in sent["phrases"]:
                cid = phrase["phrase_id"]
                if cid not in anno["boxes"]:
                    continue
                pos = phrase_token_indices(
                    sent["sentence"], phrase["first_word_index"], phrase["phrase"],
                    enc["offset_mapping"], cfg.text_len)
                if pos is None:
                    counts["skip_span"] += 1
                    continue
                phrases.append({
                    "phrase": phrase["phrase"], "chain_id": cid,
                    "text": pool_tokens(zt[0], pos),
                })
        if not phrases:
            continue

        with torch.no_grad():
            clean_z, _ = model.image_online(clean_img)
        boxes = []
        for cid, box_list in anno["boxes"].items():
            for box in box_list:
                indices = box_patch_indices(box, width, height, image_size, patch_size)
                if indices:
                    boxes.append({"chain_id": cid, "box": box, "indices": indices})
        if len(boxes) < 2:
            counts["skip_less_than_two_boxes"] += 1
            continue

        # Each phrase gets its first positive box. Other positives remain in
        # candidate ranking, so this is an intervention on one region instance.
        for phrase_index, phrase in enumerate(phrases):
            wrong_phrase = phrases[(phrase_index + 1) % len(phrases)] if len(phrases) > 1 else None
            positive_boxes = [i for i, b in enumerate(boxes) if b["chain_id"] == phrase["chain_id"]]
            if not positive_boxes:
                continue
            target_index = positive_boxes[0]
            target = boxes[target_index]
            candidates = [pool_tokens(clean_z[0], b["indices"]) for b in boxes]
            positives = [i for i, b in enumerate(boxes) if b["chain_id"] == phrase["chain_id"]]
            clean_rank = rank_phrase(phrase["text"], candidates, positives)
            target_clean = pool_tokens(clean_z[0], target["indices"])
            for fraction in fractions:
                for repeat in range(args.repeats):
                    selected_target = choose_k(target["indices"], fraction, rng)
                    n = len(selected_target)
                    if n == 0:
                        continue
                    outside_pool = outside_candidates(n_patches, target["indices"])
                    other_pool = other_box_candidates(boxes, target_index)
                    if len(outside_pool) < n or len(other_pool) < n:
                        counts["skip_control_pool"] += 1
                        continue
                    controls = {
                        "target": selected_target,
                        "other_box": set(rng.sample(other_pool, n)),
                        "random_same_n": set(rng.sample(random_any_candidates(n_patches, target["indices"]), n)),
                        "outside_same_n": set(rng.sample(outside_pool, n)),
                        "all_patches": set(range(n_patches)),
                    }
                    for arm in arms:
                        if arm == "clean":
                            z = clean_z
                        else:
                            mask = make_mask(n_patches, controls[arm], device)
                            with torch.no_grad():
                                z, _ = model.image_online(clean_img, mask=mask)
                        region = pool_tokens(z[0], target["indices"])
                        cand = [pool_tokens(z[0], b["indices"]) for b in boxes]
                        for text_role, text_phrase in (
                                ("identity", phrase), ("wrong_within_image", wrong_phrase)):
                            if text_phrase is None:
                                continue
                            ranked = rank_phrase(text_phrase["text"], cand, positives)
                            records.append({
                                "image_id": image_id, "phrase": phrase["phrase"],
                                "text_phrase": text_phrase["phrase"], "text_role": text_role,
                                "chain_id": phrase["chain_id"], "fraction": fraction,
                                "repeat": repeat, "arm": arm, "n_masked": n,
                                "n_target_patches": len(target["indices"]),
                                "target_cos": cos(region, text_phrase["text"]),
                                "target_cos_clean": cos(target_clean, text_phrase["text"]),
                                "target_region_delta": cos(region, target_clean),
                                "rank": ranked["best_rank"], "top1": ranked["top1_any"],
                                "top5": ranked["top5_any"],
                                "clean_rank": clean_rank["best_rank"] if text_role == "identity" else None,
                                "clean_top1": clean_rank["top1_any"] if text_role == "identity" else None,
                            })
                            counts["records"] += 1
        counts["images"] += 1

    summary = {}
    for fraction in fractions:
        for arm in arms:
            for role in ("identity", "wrong_within_image"):
                rows = [r for r in records if r["fraction"] == fraction
                        and r["arm"] == arm and r["text_role"] == role]
                if not rows:
                    continue
                summary[f"{fraction:g}/{arm}/{role}"] = {
                    "n": len(rows),
                    "target_cos_mean": sum(r["target_cos"] for r in rows) / len(rows),
                    "target_region_self_delta_mean": sum(r["target_region_delta"] for r in rows) / len(rows),
                    "top1_any": sum(r["top1"] for r in rows) / len(rows),
                    "top5_any": sum(r["top5"] for r in rows) / len(rows),
                    "best_rank_mean": sum(r["rank"] for r in rows) / len(rows),
                    "rank_worse_than_clean": (
                        sum(r["rank"] > r["clean_rank"] for r in rows) / len(rows)
                        if role == "identity" and arm != "clean" else None),
                    "rank_better_than_clean": (
                        sum(r["rank"] < r["clean_rank"] for r in rows) / len(rows)
                        if role == "identity" and arm != "clean" else None),
                }
    # Paired target-control differences, separately for identity and wrong text.
    paired = []
    for fraction in fractions:
        keys = {}
        for r in records:
            if r["fraction"] != fraction or r["arm"] == "clean":
                continue
            key = (r["image_id"], r["phrase"], r["text_role"], r["repeat"])
            keys.setdefault(key, {})[r["arm"]] = r
        for key, arms_rows in keys.items():
            if "target" not in arms_rows:
                continue
            for control in ("other_box", "random_same_n", "outside_same_n"):
                if control not in arms_rows:
                    continue
                t, c = arms_rows["target"], arms_rows[control]
                paired.append({
                    "fraction": fraction, "control": control,
                    "role": key[2], "image_id": key[0], "phrase": key[1],
                    "repeat": key[3],
                    "target_minus_control_cos": t["target_cos"] - c["target_cos"],
                    "target_minus_control_rank": t["rank"] - c["rank"],
                    "target_rank_worse_than_control": t["rank"] > c["rank"],
                })
    paired_summary = {}
    for fraction in fractions:
        for control in ("other_box", "random_same_n", "outside_same_n"):
            for role in ("identity", "wrong_within_image"):
                rows = [r for r in paired if r["fraction"] == fraction
                        and r["control"] == control and r["role"] == role]
                if not rows:
                    continue
                paired_summary[f"{fraction:g}/{control}/{role}"] = {
                    "n": len(rows),
                    "target_minus_control_cos_mean": sum(r["target_minus_control_cos"] for r in rows) / len(rows),
                    "target_rank_worse_fraction": sum(r["target_rank_worse_than_control"] for r in rows) / len(rows),
                    "target_minus_control_rank_mean": sum(r["target_minus_control_rank"] for r in rows) / len(rows),
                }
            by_key = {(r["image_id"], r["phrase"], r["repeat"], r["role"]): r
                      for r in paired if r["fraction"] == fraction and r["control"] == control}
            selective = []
            for r in paired:
                if r["fraction"] != fraction or r["control"] != control or r["role"] != "identity":
                    continue
                wrong = by_key.get((r["image_id"], r["phrase"], r["repeat"], "wrong_within_image"))
                if wrong is not None:
                    selective.append({
                        "cos": r["target_minus_control_cos"] - wrong["target_minus_control_cos"],
                        "rank": r["target_minus_control_rank"] - wrong["target_minus_control_rank"],
                    })
            if selective:
                paired_summary[f"{fraction:g}/{control}/selectivity_identity_minus_wrong"] = {
                    "n": len(selective),
                    "cos_effect_difference_mean": sum(r["cos"] for r in selective) / len(selective),
                    "rank_effect_difference_mean": sum(r["rank"] for r in selective) / len(selective),
                }
    out = {
        "ckpt": args.ckpt, "step": blob.get("step"), "image_frontend": cfg.image_frontend,
        "patch_size": patch_size, "image_size": image_size,
        "protocol": "one positive box per phrase; equal mask cardinality; same-image annotated boxes; 1-based best-positive rank",
        "counts": dict(counts), "summary": summary, "paired": paired_summary,
        "boundary": "Masking uses learned mask tokens for patch frontend or pre-tower raw-patch zeroing for SigLIP; "
                    "these are different input interventions. Equal patch count does not equal equal object-pixel area. "
                    "Eval-only, small sample, other positives remain candidates; no training benefit or semantic proof.",
        "records": records,
    }
    Path(args.output).write_text(json.dumps(out, indent=2))
    print(json.dumps({"counts": counts, "summary": summary, "paired": paired_summary}, indent=2))


if __name__ == "__main__":
    main()
