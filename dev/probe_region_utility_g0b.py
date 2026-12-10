#!/usr/bin/env python3
"""C185 G0b: repeatability, query dependence and learnability of region CE utility.

Read-only frozen-checkpoint probe.  For each eligible phrase and same-image
nonoverlap box candidate, CE is computed from ONE mean final student-Z token.
Three query encodings are compared while target IDs/positions and the original
caption validity remain fixed:

- correct: only the current phrase span is masked;
- same-image donor: a different phrase span in the same caption is masked;
- cross-image donor: another image's phrase-masked query encoding.

Q/K features for all three are recorded.  Eval repeats every candidate under a
second deterministic encode for a full noise floor.  No production training.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import image_transform  # noqa: E402
from dev.probe_query_region_g0 import (  # noqa: E402
    center_distance,
    choose_control,
    eligible_candidates,
    image_center_distance,
    qk_scores,
    spearman,
)
from dev.probe_region_phrase import (  # noqa: E402
    box_patch_indices,
    phrase_token_indices,
    read_annotations,
    read_sentences_official,
)
from inference.run import load_checkpoint  # noqa: E402
from training.losses import maybe_autocast  # noqa: E402


def select_occurrences(valid_occurrences, limit, image_order, seed):
    """Deterministic image-local subset, independent of any CE/GT outcome."""
    if limit <= 0 or len(valid_occurrences) <= limit:
        return list(valid_occurrences)
    if limit == 1:
        # Fixed midpoint: avoids always selecting the sentence-initial subject.
        return [valid_occurrences[len(valid_occurrences) // 2]]
    rng = random.Random(seed + 18503 * image_order)
    return sorted(rng.sample(valid_occurrences, limit))


def build_donor_pool(records):
    """One deterministic donor per image, never selected by CE."""
    pool = {}
    for record in records:
        if record["query_variants"]["correct"]["positions"]:
            pool[record["image_id"]] = record
    return pool


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("entities_root")
    ap.add_argument("images_root")
    ap.add_argument("--train-images", type=int, default=128)
    ap.add_argument("--eval-images", type=int, default=32)
    ap.add_argument("--eval-skips", default="0,32")
    ap.add_argument("--train-phrases-per-image", type=int, default=2)
    ap.add_argument("--limit-images", type=int, default=0)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--output", required=True)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    step = blob.get("step")
    del blob
    model, cfg, tok = load_checkpoint(args.ckpt, device)
    model.eval()
    model.text_decoder.float()
    pad_id, mask_id = tok.pad_id, tok.mask_id
    image_size = int(cfg.image_size)
    patch_size = 16 if cfg.image_frontend == "siglip2" else int(cfg.vision_patch)
    grid = image_size // patch_size
    if grid * grid != int(cfg.n_patches):
        raise ValueError("patch grid mismatch")
    root = Path(args.entities_root)
    counts = Counter()

    def encode_query(ids):
        with torch.no_grad(), maybe_autocast(device):
            q, _qv = model.text_online(ids, pad_id=pad_id)
        # All queries share the ORIGINAL caption's shape/valid mask.  Donor IDs
        # only choose which span is masked; cross-image lengths do not leak in.
        return q.detach()

    def ce_at(q, qv, region_z, positions, labels):
        with torch.no_grad(), maybe_autocast(device):
            read = model.txt_from_img(q, region_z, q_valid=qv, source_valid=None)
        with torch.no_grad():
            hidden = model.text_decoder(read.float(), return_logits=False, valid=qv)
            logits = model.text_decoder.head(hidden[:, positions, :]).float()
        return float(F.cross_entropy(logits[0], labels, reduction="none").mean())

    def image_ids(split, skip, limit):
        values = [x.strip() for x in (root / f"{split}.txt").read_text().splitlines() if x.strip()]
        result = values[skip:skip + limit]
        if args.limit_images > 0:
            result = result[:args.limit_images]
        return result

    all_data = {"train": [], "0": [], "32": []}
    cross_pool = {}

    def process_split(split, skip, requested):
        records = []
        ids = image_ids(split, skip, requested)
        previous_image_record = None
        for image_order, image_id in enumerate(ids):
            path = Path(args.images_root) / f"{image_id}.jpg"
            if not path.exists():
                path = Path(args.images_root) / image_id
            if not path.exists():
                counts["missing_image"] += 1
                continue
            anno = read_annotations(root / "Annotations" / f"{image_id}.xml")
            sentences = read_sentences_official(root / "Sentences" / f"{image_id}.txt")
            if not sentences:
                counts["missing_sentence"] += 1
                continue
            sentence = sentences[0]
            with Image.open(path) as pil:
                width, height = pil.size
                image = image_transform(pil, image_size, train=False).unsqueeze(0).to(
                    device=device, dtype=torch.bfloat16)
            encoded = tok.tok(sentence["sentence"], add_special_tokens=True,
                              return_offsets_mapping=True)
            raw_ids = encoded["input_ids"][:cfg.text_len]
            clean_ids = torch.full((1, cfg.text_len), pad_id, dtype=torch.long, device=device)
            clean_ids[0, :len(raw_ids)] = torch.tensor(raw_ids, device=device)
            valid_text = clean_ids != pad_id
            with torch.no_grad(), maybe_autocast(device):
                image_z, _ = model.image_online(image)
                image_z_repeat = None
                if split == "val":
                    image_z_repeat, _ = model.image_online(image)
            z = image_z[0].detach().float().cpu()
            z_repeat = image_z_repeat[0].detach().float().cpu() if image_z_repeat is not None else None
            del image_z, image_z_repeat
            boxes = []
            for chain_id, chain_boxes in anno["boxes"].items():
                for box in chain_boxes:
                    patches = box_patch_indices(box, width, height, image_size, patch_size)
                    if not patches:
                        counts["invalid_box"] += 1
                        continue
                    boxes.append({
                        "chain_id": str(chain_id), "box": box,
                        "patch_indices": sorted(set(patches)),
                        "area": float(max(0, box[2] - box[0]) * max(0, box[3] - box[1])),
                        "image_width": width, "image_height": height,
                    })
            if not boxes:
                counts["no_boxes_image"] += 1
                continue

            # Build all valid phrase shells before deterministic phrase sampling.
            shells = []
            for occurrence, phrase in enumerate(sentence["phrases"]):
                chain_id = str(phrase["phrase_id"])
                positives = [i for i, b in enumerate(boxes) if b["chain_id"] == chain_id]
                if not positives:
                    counts["skip_no_box_chain"] += 1
                    continue
                positions = phrase_token_indices(
                    sentence["sentence"], phrase["first_word_index"], phrase["phrase"],
                    encoded["offset_mapping"], cfg.text_len)
                if not positions:
                    counts["skip_token_span"] += 1
                    continue
                selected, overlap_excluded = eligible_candidates(boxes, positives)
                negative_indices = [i for i in selected if i not in set(positives)]
                if not negative_indices:
                    counts["skip_no_nonoverlap_negative"] += 1
                    continue
                reference = min(positives, key=lambda i: (-boxes[i]["area"], i))
                control = choose_control(selected, boxes, reference)
                if control is None:
                    raise RuntimeError("missing deterministic negative")
                masked_ids = clean_ids.clone()
                index = torch.as_tensor(positions, device=device)
                masked_ids[0, index] = mask_id
                labels = clean_ids[0, index]
                if bool((labels == mask_id).any()):
                    raise RuntimeError("clean target contains mask ID")
                shells.append({
                    "phrase": phrase, "chain_id": chain_id, "occurrence": occurrence,
                    "positions": positions, "positives": positives,
                    "selected": selected, "reference": reference, "control": control,
                    "overlap_excluded": len(overlap_excluded), "masked_ids": masked_ids,
                    "labels": labels,
                })
            chosen_occurrences = set(select_occurrences(
                [s["occurrence"] for s in shells],
                args.train_phrases_per_image if split == "train" else 0,
                image_order, args.seed))
            if split == "train":
                shells = [s for s in shells if s["occurrence"] in chosen_occurrences]
            if not shells:
                continue

            # A same-image donor must be a different phrase shell when available.
            query_cache = {}

            def cached_query(shell):
                key = shell["occurrence"]
                if key not in query_cache:
                    query_cache[key] = encode_query(shell["masked_ids"])
                return query_cache[key]

            for phrase_index, shell in enumerate(shells):
                same_donor = next((other for j, other in enumerate(shells)
                                   if j != phrase_index), None)
                variants = {"correct": shell}
                if same_donor is not None:
                    variants["same_image"] = same_donor
                if previous_image_record is not None:
                    variants["cross_image"] = previous_image_record["_query_shell"]
                query_data = {}
                original_qv = shell["masked_ids"] != pad_id
                original_valid_positions = set(
                    torch.nonzero(original_qv[0]).flatten().tolist())
                for variant_name, donor_shell in variants.items():
                    donor_positions = [p for p in donor_shell["positions"]
                                       if p in original_valid_positions]
                    if not donor_positions:
                        counts[f"skip_{variant_name}_no_valid_donor_position"] += 1
                        continue
                    q = cached_query(donor_shell)
                    q_repeat = None
                    if split == "val" and variant_name == "correct":
                        q_repeat = encode_query(donor_shell["masked_ids"])
                    qv = original_qv
                    positions = torch.as_tensor(shell["positions"], device=device)
                    region_means = torch.stack([
                        z[boxes[i]["patch_indices"]].mean(0) for i in shell["selected"]
                    ])
                    with torch.no_grad(), maybe_autocast(device):
                        qk_cos, qk_dot = qk_scores(
                            model.txt_from_img, q,
                            torch.as_tensor(donor_positions, device=device),
                            region_means.to(device))
                    raw_cos = F.cosine_similarity(
                        q[0, donor_positions].mean(0).float().unsqueeze(0).cpu(),
                        region_means.float(), dim=1).tolist()
                    query_data[variant_name] = {
                        "donor_image_id": (image_id if variant_name != "cross_image"
                                           else previous_image_record["image_id"]),
                        "donor_occurrence": donor_shell["occurrence"],
                        "donor_positions": donor_positions,
                        "qk_cos": qk_cos, "qk_dot": qk_dot, "cos_raw": raw_cos,
                        "ce": [],
                    }
                    for box_index in shell["selected"]:
                        region = z[boxes[box_index]["patch_indices"]].mean(0)
                        region = region.reshape(1, 1, -1).to(device)
                        query_data[variant_name]["ce"].append(ce_at(
                            q, qv, region, positions, shell["labels"]))
                    if split == "val" and variant_name == "correct":
                        repeat_ces = []
                        for box_index in shell["selected"]:
                            region = z_repeat[boxes[box_index]["patch_indices"]].mean(0)
                            region = region.reshape(1, 1, -1).to(device)
                            repeat_ces.append(ce_at(
                                q_repeat, qv, region, positions, shell["labels"]))
                        query_data[variant_name]["repeat_ce"] = repeat_ces
                candidates = []
                for box_index in shell["selected"]:
                    b = boxes[box_index]
                    candidates.append({
                        "box_index": box_index, "chain_id": b["chain_id"],
                        "positive": box_index in set(shell["positives"]),
                        "area": b["area"], "patch_count": len(b["patch_indices"]),
                        "center_distance": image_center_distance(b["box"], width, height),
                        "distance_to_reference": __import__(
                            "dev.probe_query_region_g0", fromlist=["center_distance"]
                        ).center_distance(b["box"], boxes[shell["reference"]]["box"], width, height),
                    })
                record = {
                    "image_id": image_id, "image_order": image_order,
                    "split": split, "window": skip,
                    "cluster_id": f"{skip}:{image_id}" if split == "val" else f"train:{image_id}",
                    "phrase": shell["phrase"]["phrase"], "chain_id": shell["chain_id"],
                    "occurrence_index": shell["occurrence"],
                    "target_positions": shell["positions"],
                    "candidates": candidates,
                    "reference_positive": shell["selected"].index(shell["reference"]),
                    "area_control": shell["selected"].index(shell["control"]),
                    "overlap_excluded_box_count": shell["overlap_excluded"],
                    "query_variants": query_data,
                }
                records.append(record)
                counts[f"{split}_phrases"] += 1
            # One deterministic query shell for the next image's cross-image donor.
            if shells:
                previous_image_record = {"image_id": image_id, "_query_shell": shells[0]}
            counts[f"{split}_images"] += 1
            print("COLLECT", split, skip, image_id, "records", len(records), flush=True)
        return records

    train_records = process_split("train", 0, args.train_images)
    all_data["train"] = train_records
    for skip_text in args.eval_skips.split(","):
        skip = int(skip_text)
        records = process_split("val", skip, args.eval_images)
        all_data[str(skip)] = records
    output = {
        "schema": "c185_region_utility_g0b_v1",
        "ckpt": str(Path(args.ckpt).resolve()), "step": step, "seed": args.seed,
        "image_size": image_size, "patch_size": patch_size,
        "counts": dict(counts), "records": all_data,
        "boundary": "Frozen CE-utility observations; no production training. "
                    "Same/cross donors change query text and validity while target "
                    "IDs/positions stay fixed. Ridge is train-only and fixed-capacity.",
    }
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print("WROTE", args.output, flush=True)


if __name__ == "__main__":
    main()
