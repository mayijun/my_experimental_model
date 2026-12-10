#!/usr/bin/env python3
"""C156: raw-pixel phrase-crop positive control over fixed C154 candidates.

The input C154 JSON supplies the fixed 32-source ``other_ce`` values and phrase
token spans.  This probe recomputes only the full own source (consistency check)
and GT/random/wrong raw-image crops.  Every crop is resized to the full visual
grid, so unlike C154 patch-subset interventions it retains 256 source tokens.

Read-only: no training, M-bar observation, optimizer or checkpoint write.
GT boxes and text answers are oracle information, not deployment inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import image_transform  # noqa: E402
from dev.probe_phrase_box_oracle import (  # noqa: E402
    bootstrap_image_ci,
    choose_wrong_box,
    rank_from_other_ce,
)
from dev.probe_region_phrase import (  # noqa: E402
    box_patch_indices,
    read_annotations,
    read_sentences_official,
)
from inference.run import load_checkpoint  # noqa: E402
from training.losses import maybe_autocast  # noqa: E402


def integer_box(box, width, height):
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    x0 = max(0, min(width - 1, int(math.floor(float(box[0])))))
    y0 = max(0, min(height - 1, int(math.floor(float(box[1])))))
    x1 = max(x0 + 1, min(width, int(math.ceil(float(box[2])))))
    y1 = max(y0 + 1, min(height, int(math.ceil(float(box[3])))))
    return x0, y0, x1, y1


def union_box(boxes, indices, width, height):
    selected = [integer_box(boxes[i]["box"], width, height) for i in indices]
    if not selected:
        raise ValueError("GT crop requires a positive box")
    return (min(b[0] for b in selected), min(b[1] for b in selected),
            max(b[2] for b in selected), max(b[3] for b in selected))


def random_same_size_box(width, height, target, rng):
    x0, y0, x1, y1 = integer_box(target, width, height)
    w, h = x1 - x0, y1 - y0
    left = rng.randrange(width - w + 1)
    top = rng.randrange(height - h + 1)
    return left, top, left + w, top + h


def index_c154_records(records):
    by_image = defaultdict(dict)
    for record in records:
        key = (record["chain_id"], record["occurrence_index"])
        if key in by_image[record["image_id"]]:
            raise ValueError(f"duplicate C154 phrase key: {record['image_id']} {key}")
        by_image[record["image_id"]][key] = record
    return by_image


def summarize(records, condition):
    subset = [r for r in records if r["conditions"].get(condition) is not None]
    if not subset:
        return {"n": 0}
    cond = lambda r: r["conditions"][condition]  # noqa: E731
    return {
        "n": len(subset),
        "images": len({r["image_id"] for r in subset}),
        "own_ce_mean": statistics.fmean(cond(r)["own_ce"] for r in subset),
        "margin_mean": statistics.fmean(cond(r)["other_minus_own"] for r in subset),
        "top1": sum(cond(r)["top1"] for r in subset) / len(subset),
        "top3": sum(cond(r)["top3"] for r in subset) / len(subset),
        "top5": sum(cond(r)["top5"] for r in subset) / len(subset),
        "mean_rank_1based": 1.0 + statistics.fmean(
            cond(r)["rank_zero_best"] for r in subset),
        "own_delta_mean_vs_full": statistics.fmean(
            cond(r)["own_delta_vs_full"] for r in subset),
        "margin_delta_mean_vs_full": statistics.fmean(
            cond(r)["margin_delta_vs_full"] for r in subset),
        "margin_delta_ci95_vs_full": bootstrap_image_ci(
            subset, lambda r: cond(r)["margin_delta_vs_full"]),
    }


def paired_control(records, target, control):
    subset = [r for r in records
              if r["conditions"].get(target) is not None
              and r["conditions"].get(control) is not None]
    if not subset:
        return {"n": 0}
    return {
        "n": len(subset),
        "target": target,
        "control": control,
        "target_margin_minus_control_mean": statistics.fmean(
            r["conditions"][target]["other_minus_own"]
            - r["conditions"][control]["other_minus_own"] for r in subset),
        "target_own_minus_control_mean": statistics.fmean(
            r["conditions"][target]["own_ce"]
            - r["conditions"][control]["own_ce"] for r in subset),
        "target_margin_minus_control_ci95": bootstrap_image_ci(
            subset, lambda r: r["conditions"][target]["other_minus_own"]
            - r["conditions"][control]["other_minus_own"]),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("entities_root")
    ap.add_argument("images_root")
    ap.add_argument("c154_json")
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit-images", type=int, default=0,
                    help="optional first N C154 source images for preflight")
    ap.add_argument("--seed", type=int, default=123)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")

    device = torch.device("cuda")
    model, cfg, tok = load_checkpoint(a.ckpt, device)
    model.eval()
    model.text_decoder.float()
    pad_id, mask_id = tok.pad_id, tok.mask_id
    image_size = int(cfg.image_size)
    patch_size = 16 if getattr(cfg, "image_frontend", "patch") == "siglip2" else int(cfg.vision_patch)
    grid = image_size // patch_size
    if image_size % patch_size or grid * grid != int(cfg.n_patches):
        raise ValueError("image patch grid does not match checkpoint")

    source = json.loads(Path(a.c154_json).read_text(encoding="utf-8"))
    by_image = index_c154_records(source["records"])
    image_ids = [x for x in source["source_image_ids"] if x in by_image]
    if a.limit_images > 0:
        image_ids = image_ids[:a.limit_images]
    root = Path(a.entities_root)
    output_records = []
    full_recompute_errors = []
    random_equals_gt = 0
    random_full_image = 0

    for image_order, image_id in enumerate(image_ids):
        image_path = Path(a.images_root) / f"{image_id}.jpg"
        if not image_path.exists():
            image_path = Path(a.images_root) / image_id
        if not image_path.exists():
            raise FileNotFoundError(image_path)
        anno = read_annotations(root / "Annotations" / f"{image_id}.xml")
        sentences = read_sentences_official(root / "Sentences" / f"{image_id}.txt")
        if not sentences:
            raise ValueError(f"missing first sentence for {image_id}")
        sentence = sentences[0]
        with Image.open(image_path) as pil:
            width, height = pil.size
            rgb = pil.convert("RGB")
            full_pixels = image_transform(rgb, image_size, train=False).unsqueeze(0).to(
                device=device, dtype=torch.bfloat16)
        encoded = tok.tok(sentence["sentence"], add_special_tokens=True,
                          return_offsets_mapping=True)
        raw_ids = encoded["input_ids"][:cfg.text_len]
        ids = torch.full((1, cfg.text_len), pad_id, dtype=torch.long)
        ids[0, :len(raw_ids)] = torch.tensor(raw_ids)
        ids = ids.to(device)
        valid = ids != pad_id
        boxes = []
        for chain_id, chain_boxes in anno["boxes"].items():
            for box in chain_boxes:
                patches = box_patch_indices(box, width, height, image_size, patch_size)
                if patches:
                    boxes.append({"chain_id": str(chain_id), "box": box,
                                  "patch_indices": sorted(set(patches))})
        with torch.no_grad(), maybe_autocast(device):
            full_z, full_v = model.image_online(full_pixels)
            masked = ids.clone()
            masked[valid] = mask_id
            q, qv = model.text_online(masked, pad_id=pad_id)

        def ce_for(source_z, source_v, positions):
            count = source_z.size(0)
            q_batch = q.expand(count, -1, -1)
            qv_batch = qv.expand(count, -1)
            with torch.no_grad(), maybe_autocast(device):
                read = model.txt_from_img(q_batch, source_z, q_valid=qv_batch,
                                          source_valid=source_v)
            with torch.no_grad():
                hidden = model.text_decoder(
                    read.float(), return_logits=False, valid=valid)
                logits = model.text_decoder.head(hidden).float()
            pos = positions.to(device)
            selected = logits[:, pos, :]
            labels = ids[0, pos].unsqueeze(0).expand(count, -1)
            ce = F.cross_entropy(selected.reshape(-1, selected.size(-1)),
                                 labels.reshape(-1), reduction="none")
            return ce.reshape(count, len(pos)).float().cpu()

        phrase_by_occurrence = {i: p for i, p in enumerate(sentence["phrases"])}
        for (chain_id, occurrence), old in sorted(
                by_image[image_id].items(), key=lambda kv: kv[0][1]):
            phrase = phrase_by_occurrence[occurrence]
            if str(phrase["phrase_id"]) != chain_id:
                raise ValueError(f"C154 chain mismatch {image_id} {occurrence}")
            positive = [i for i, box in enumerate(boxes) if box["chain_id"] == chain_id]
            if not positive:
                raise ValueError(f"missing positive boxes {image_id} {chain_id}")
            positions = torch.tensor(old["token_positions"], dtype=torch.long)
            full_ce = float(ce_for(full_z, full_v, positions)[0].mean())
            old_full = old["conditions"]["full"]["own_ce"]
            full_recompute_errors.append(abs(full_ce - old_full))

            gt_box = union_box(boxes, positive, width, height)
            wrong_index = old["wrong_box_index"]
            wrong_box = (integer_box(boxes[wrong_index]["box"], width, height)
                         if wrong_index is not None else None)
            rng = random.Random(a.seed + 100000 * int(source["skip"])
                                + 1000 * image_order + occurrence + 777777)
            random_box = random_same_size_box(width, height, gt_box, rng)
            random_equals_gt += int(random_box == gt_box)
            random_full_image += int(random_box == (0, 0, width, height))
            crop_specs = [("gt_crop", gt_box), ("random_crop", random_box)]
            if wrong_box is not None:
                crop_specs.append(("wrong_crop", wrong_box))
            crop_pixels = torch.cat([
                image_transform(rgb.crop(box), image_size, train=False).unsqueeze(0)
                for _name, box in crop_specs
            ]).to(device=device, dtype=torch.bfloat16)
            with torch.no_grad(), maybe_autocast(device):
                crop_z, crop_v = model.image_online(crop_pixels)
            crop_ce = ce_for(crop_z, crop_v, positions)
            other_ces = [x for j, x in enumerate(old["other_ce"])
                          if j != old["query_index"] and x is not None]
            if len(other_ces) != len(source["source_image_ids"]) - 1:
                raise ValueError("C154 other_ce does not cover all non-own sources")
            conditions = {"full": {
                "own_ce": full_ce,
                "other_minus_own": statistics.fmean(other_ces) - full_ce,
                "rank_zero_best": rank_from_other_ce(full_ce, other_ces),
                "own_delta_vs_full": 0.0,
                "margin_delta_vs_full": 0.0,
                "c154_own_ce": old_full,
            }}
            for k, (name, box) in enumerate(crop_specs):
                own_ce = float(crop_ce[k].mean())
                margin = statistics.fmean(other_ces) - own_ce
                rank = rank_from_other_ce(own_ce, other_ces)
                conditions[name] = {
                    "box": box,
                    "own_ce": own_ce,
                    "other_minus_own": margin,
                    "rank_zero_best": rank,
                    "top1": rank == 0,
                    "top3": rank < 3,
                    "top5": rank < 5,
                    "own_delta_vs_full": own_ce - full_ce,
                    "margin_delta_vs_full": margin - conditions["full"]["other_minus_own"],
                }
            conditions["full"].update({
                "top1": conditions["full"]["rank_zero_best"] == 0,
                "top3": conditions["full"]["rank_zero_best"] < 3,
                "top5": conditions["full"]["rank_zero_best"] < 5,
                "box": [0, 0, width, height],
            })
            output_records.append({
                "image_id": image_id, "query_index": old["query_index"],
                "phrase": old["phrase"], "chain_id": chain_id,
                "occurrence_index": occurrence,
                "token_positions": old["token_positions"],
                "gt_patch_count": old["gt_patch_count"],
                "wrong_box_index": wrong_index,
                "random_crop_same_size_as_gt": (
                    random_box[2] - random_box[0] == gt_box[2] - gt_box[0]
                    and random_box[3] - random_box[1] == gt_box[3] - gt_box[1]),
                "other_ce": old["other_ce"],
                "conditions": conditions,
            })
        print("C156_QUERY", image_order, image_id,
              "records", len(output_records), flush=True)

    condition_names = ["full", "gt_crop", "random_crop", "wrong_crop"]
    summary = {name: summarize(output_records, name) for name in condition_names}
    paired = {
        "gt_crop_minus_random_crop": paired_control(
            output_records, "gt_crop", "random_crop"),
        "gt_crop_minus_wrong_crop": paired_control(
            output_records, "gt_crop", "wrong_crop"),
    }
    output = {
        "schema": "c156_phrase_crop_oracle_v1",
        "ckpt": str(Path(a.ckpt).resolve()),
        "c154_json": str(Path(a.c154_json).resolve()),
        "c154_sha256": hashlib.sha256(Path(a.c154_json).read_bytes()).hexdigest(),
        "skip": source["skip"], "seed": a.seed,
        "decoder_dtype": "fp32", "image_size": image_size,
        "patch_size": patch_size, "grid": grid,
        "source_image_ids": source["source_image_ids"],
        "records": output_records, "summary": summary, "paired_controls": paired,
        "audit": {
            "full_ce_recompute_error_max": max(full_recompute_errors, default=None),
            "full_ce_recompute_error_mean": (
                statistics.fmean(full_recompute_errors) if full_recompute_errors else None),
            "random_crop_equals_gt_count": random_equals_gt,
            "random_crop_is_full_image_count": random_full_image,
            "image_count": len(image_ids), "record_count": len(output_records),
        },
        "boundary": (
            "Only own source is cropped; other candidate CE values are reused from "
            "C154, so ranks are own-only counterfactuals, not unified retrieval. "
            "GT is positive-chain bounding union; random has exactly the same raw "
            "pixel width/height; wrong is C154's selected annotated box. Crops are "
            "resized to 256x256 and retain 256 tokens, changing scale and context. "
            "Oracle localization is unavailable at deployment. Image-cluster CI "
            "resamples image means over fixed official-val windows, not independent "
            "seeds; no training, semantic grounding or generalization claim."),
    }
    Path(a.output).write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print("WROTE", a.output, "records", len(output_records),
          "full_err", output["audit"]["full_ce_recompute_error_max"], flush=True)


if __name__ == "__main__":
    main()
