#!/usr/bin/env python3
"""C187 G0c: query x region 2x2 interaction audit.

Two tracks share same-image phrase pairs (p,q) and their largest nonoverlap GT
boxes (A,B):

- clean phrase-only Q/K/raw-Z scores, with no full-caption answer leakage;
- masked generation CE under correct context, all-content-mask and non-target
  word shuffle.  EVERY condition masks the original target phrase span.

The interaction I=s(p,A)-s(p,B)+s(q,B)-s(q,A) cancels additive query/region
main effects.  Read-only frozen checkpoint; no training or checkpoint output.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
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
    eligible_candidates,
    image_center_distance,
    qk_scores,
)
from dev.probe_region_phrase import (  # noqa: E402
    box_patch_indices,
    phrase_token_indices,
    read_annotations,
    read_sentences_official,
)
from inference.run import load_checkpoint  # noqa: E402
from training.losses import maybe_autocast  # noqa: E402


def interaction(values):
    """values order: pA,pB,qA,qB; positive means diagonal preference."""
    pa, pb, qa, qb = values
    return pa - pb + qb - qa


def diagonal_accuracy(values):
    pa, pb, qa, qb = values
    return {"p_correct": float(pa > pb), "q_correct": float(qb > qa),
            "both": float(pa > pb and qb > qa)}


def mask_span(ids, positions, mask_id):
    out = ids.clone()
    index = torch.as_tensor(positions, dtype=torch.long, device=ids.device)
    out[0, index] = mask_id
    return out


def shuffle_nontarget_ids(ids, valid, target_positions, special_positions, rng,
                          protected_positions=()):
    """Shuffle only valid non-target, non-special content IDs in place by value."""
    out = ids.clone()
    excluded = set(target_positions) | set(special_positions) | set(protected_positions)
    positions = [i for i in range(ids.size(1))
                 if bool(valid[0, i]) and i not in excluded]
    if len(positions) >= 2:
        values = [int(ids[0, i]) for i in positions]
        rng.shuffle(values)
        for i, value in zip(positions, values):
            out[0, i] = value
    return out, positions


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("entities_root")
    ap.add_argument("images_root")
    ap.add_argument("--train-images", type=int, default=128)
    ap.add_argument("--eval-images", type=int, default=32)
    ap.add_argument("--eval-split", default="val")
    ap.add_argument("--eval-skips", default="0,32")
    ap.add_argument("--limit-images", type=int, default=0)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--reviewed-pairs",
                    help="C190 frozen nominations JSON; only accepted candidates run")
    ap.add_argument("--clean-only", action="store_true",
                    help="skip masked CE for a clean-score cohort")
    ap.add_argument("--skip-train", action="store_true",
                    help="write an empty train record list without reading train")
    ap.add_argument("--output", required=True)
    return ap.parse_args(argv)


def load_reviewed_pairs(path):
    """Return accepted candidates keyed by image and enforce frozen verdicts."""
    payload = json.loads(Path(path).read_text())
    accepted = {}
    for candidate in payload.get("candidates", []):
        review = candidate.get("review", {})
        if review.get("status") != "accepted":
            continue
        if not review.get("reason", "").strip() or not review.get("reviewed_by"):
            raise ValueError(f"accepted candidate lacks review evidence: {candidate.get('candidate_id')}")
        if candidate.get("excluded_after_review"):
            raise ValueError(f"accepted candidate also marked excluded: {candidate.get('candidate_id')}")
        accepted.setdefault(str(candidate["image_id"]), []).append(candidate)
    return payload, accepted


def reviewed_match(candidate, p, q, a, b):
    return (
        int(candidate["p"]["occurrence"]) == p["occurrence"]
        and int(candidate["q"]["occurrence"]) == q["occurrence"]
        and str(candidate["p"]["chain_id"]) == p["chain_id"]
        and str(candidate["q"]["chain_id"]) == q["chain_id"]
        and int(candidate["p"]["box_index"]) == a
        and int(candidate["q"]["box_index"]) == b
        and candidate["p"]["phrase"] == p["phrase"]
        and candidate["q"]["phrase"] == q["phrase"]
    )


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
    review_payload, reviewed = ({}, {})
    review_sha256 = None
    if args.reviewed_pairs:
        if not args.skip_train:
            raise SystemExit("--reviewed-pairs requires --skip-train to avoid train ridge selection")
        review_path = Path(args.reviewed_pairs)
        review_sha256 = hashlib.sha256(review_path.read_bytes()).hexdigest()
        review_payload, reviewed = load_reviewed_pairs(review_path)

    def encode(ids):
        with torch.no_grad(), maybe_autocast(device):
            q, qv = model.text_online(ids, pad_id=pad_id)
        return q.detach(), qv

    def ce_at(q, qv, region, positions, labels):
        with torch.no_grad(), maybe_autocast(device):
            read = model.txt_from_img(q, region, q_valid=qv, source_valid=None)
        with torch.no_grad():
            hidden = model.text_decoder(read.float(), return_logits=False, valid=qv)
            logits = model.text_decoder.head(hidden[:, positions, :]).float()
        return float(F.cross_entropy(logits[0], labels, reduction="none").mean())

    def ids_for(split, skip):
        values = [x.strip() for x in (root / f"{split}.txt").read_text().splitlines() if x.strip()]
        end = skip + (args.train_images if split == "train" else args.eval_images)
        result = values[skip:end]
        if args.limit_images > 0:
            result = result[:args.limit_images]
        return result

    window_keys = [str(int(x)) for x in args.eval_skips.split(",") if x.strip()]
    output_records = {"train": [], **{key: [] for key in window_keys}}

    requested_val_ids = set()
    if args.reviewed_pairs:
        for key in window_keys:
            requested_val_ids.update(ids_for(args.eval_split, int(key)))
        outside = sorted(set(reviewed) - requested_val_ids)
        if outside:
            raise RuntimeError(f"reviewed images outside requested windows: {outside}")
    matched_candidates = set()

    def process(split, skip):
        result = []
        use_reviewed = split != "train" and bool(args.reviewed_pairs)
        for image_order, image_id in enumerate(ids_for(split, skip)):
            if use_reviewed and image_id not in reviewed:
                continue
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
            valid = clean_ids != pad_id
            hf_tok = getattr(tok, "tok", None)
            special_id_set = {pad_id, mask_id}
            if hf_tok is not None:
                special_id_set.update(int(x) for x in getattr(hf_tok, "all_special_ids", []) or [])
            special_positions = [i for i in range(len(raw_ids))
                                  if int(clean_ids[0, i]) in special_id_set]
            with torch.no_grad(), maybe_autocast(device):
                image_z, _ = model.image_online(image)
                image_z_repeat = (model.image_online(image)[0]
                                  if split != "train" and not args.clean_only else None)
            z = image_z[0].detach().float().cpu()
            z_repeat = image_z_repeat[0].detach().float().cpu() if image_z_repeat is not None else None
            del image_z, image_z_repeat
            boxes = []
            for chain_id, chain_boxes in anno["boxes"].items():
                for box in chain_boxes:
                    patches = box_patch_indices(box, width, height, image_size, patch_size)
                    if not patches:
                        continue
                    boxes.append({"chain_id": str(chain_id), "box": box,
                                  "patch_indices": sorted(set(patches)),
                                  "area": float((box[2] - box[0]) * (box[3] - box[1]))})
            shells = []
            for occurrence, phrase in enumerate(sentence["phrases"]):
                positions = phrase_token_indices(
                    sentence["sentence"], phrase["first_word_index"], phrase["phrase"],
                    encoded["offset_mapping"], cfg.text_len)
                if not positions:
                    continue
                chain_id = str(phrase["phrase_id"])
                positives = [i for i, b in enumerate(boxes) if b["chain_id"] == chain_id]
                if not positives:
                    continue
                largest = max(positives, key=lambda i: (boxes[i]["area"], -i))
                # Reuse C175's overlap legality: B must be a legal negative for p.
                selected, _excluded = eligible_candidates(boxes, positives)
                shells.append({
                    "occurrence": occurrence, "phrase": phrase["phrase"],
                    "chain_id": chain_id, "positions": positions,
                    "largest": largest, "legal_candidates": set(selected),
                    "center_distance": image_center_distance(
                        boxes[largest]["box"], width, height),
                    "patch_count": len(boxes[largest]["patch_indices"]),
                    "labels": clean_ids[0, torch.as_tensor(positions, device=device)],
                })
            image_pairs = 0
            for p, q in itertools.combinations(shells, 2):
                A, B = p["largest"], q["largest"]
                if A == B or p["chain_id"] == q["chain_id"]:
                    continue
                if B not in p["legal_candidates"] or A not in q["legal_candidates"]:
                    counts["skip_overlap_or_illegal_cross"] += 1
                    continue
                candidate = None
                if use_reviewed:
                    matches = [c for c in reviewed[image_id]
                               if reviewed_match(c, p, q, A, B)]
                    if not matches:
                        continue
                    if len(matches) != 1:
                        raise RuntimeError(f"duplicate reviewed pair for {image_id}: {len(matches)}")
                    candidate = matches[0]
                    if candidate["candidate_id"] in matched_candidates:
                        raise RuntimeError(f"reviewed pair ran twice: {candidate['candidate_id']}")
                    matched_candidates.add(candidate["candidate_id"])
                pair_rec = {
                    "image_id": image_id, "image_order": image_order, "window": skip,
                    "cluster_id": f"{skip}:{image_id}" if split == "val" else f"train:{image_id}",
                    "p": {"phrase": p["phrase"], "chain_id": p["chain_id"],
                          "occurrence": p["occurrence"], "positions": p["positions"],
                          "box_index": A, "area": boxes[A]["area"],
                          "center_distance": p["center_distance"],
                          "patch_count": p["patch_count"]},
                    "q": {"phrase": q["phrase"], "chain_id": q["chain_id"],
                          "occurrence": q["occurrence"], "positions": q["positions"],
                          "box_index": B, "area": boxes[B]["area"],
                          "center_distance": q["center_distance"],
                          "patch_count": q["patch_count"]},
                    "ce": {}, "repeat_ce": {}, "clean": {},
                }
                if split != "train":
                    pair_rec["cluster_id"] = f"{skip}:{image_id}"
                if candidate is not None:
                    pair_rec["candidate_id"] = candidate["candidate_id"]
                    pair_rec["contrast_type"] = candidate["contrast_type"]
                    pair_rec["review"] = candidate["review"]
                # Clean phrase-only sequences: BOS/EOS are retained by the tokenizer
                # output; no other caption content is visible.
                for role, shell, other in (("p", p, q), ("q", q, p)):
                    ids = clean_ids
                    # Build from original single-sentence special IDs plus phrase IDs.
                    bos = int(raw_ids[0]) if len(raw_ids) else None
                    eos = int(raw_ids[len(raw_ids) - 1]) if len(raw_ids) else None
                    phrase_ids = [int(ids[0, i]) for i in shell["positions"]]
                    values = ([bos] if bos is not None else []) + phrase_ids + (
                        [eos] if eos is not None and eos != bos else [])
                    clean_phrase_ids = torch.full_like(clean_ids, pad_id)
                    clean_phrase_ids[0, :len(values)] = torch.tensor(values, device=device)
                    qclean, qvclean = encode(clean_phrase_ids)
                    region_means = torch.stack([
                        z[boxes[idx]["patch_indices"]].mean(0) for idx in (A, B)
                    ])
                    with torch.no_grad(), maybe_autocast(device):
                        qk_cos, qk_dot = qk_scores(
                            model.txt_from_img, qclean,
                            torch.arange(1, 1 + len(phrase_ids), device=device),
                            region_means.to(device))
                    raw_cos = F.cosine_similarity(
                        qclean[0, 1:1 + len(phrase_ids)].mean(0).float().unsqueeze(0).cpu(),
                        region_means.float(), dim=1).tolist()
                    pair_rec["clean"][role] = {
                        "qk_cos": qk_cos, "qk_dot": qk_dot, "raw_z_cos": raw_cos,
                        "phrase_token_count": len(phrase_ids),
                    }
                # Masked conditions are evaluated for target p and q separately.
                for role, shell in (("p", p), ("q", q)):
                    if args.clean_only:
                        continue
                    target_positions = shell["positions"]
                    target_index = torch.as_tensor(target_positions, device=device)
                    labels = shell["labels"]
                    conditions = {}
                    correct_ids = mask_span(clean_ids, target_positions, mask_id)
                    allmask_ids = clean_ids.clone()
                    content_positions = [i for i in range(len(raw_ids))
                                         if bool(valid[0, i]) and i not in special_positions]
                    allmask_ids[0, content_positions] = mask_id
                    rng = random.Random(args.seed + 18701 * image_order
                                        + 100000 * p["occurrence"] + q["occurrence"])
                    other_positions = (q["positions"] if role == "p" else p["positions"])
                    shuffle_ids, shuffled_positions = shuffle_nontarget_ids(
                        correct_ids, valid, target_positions, special_positions, rng,
                        protected_positions=other_positions)
                    # Hard leakage invariants.
                    for condition_ids in (correct_ids, allmask_ids, shuffle_ids):
                        if not bool((condition_ids[0, target_index] == mask_id).all()):
                            raise RuntimeError(f"target span visible in {role} condition")
                    conditions["correct"] = correct_ids
                    conditions["all_content_mask"] = allmask_ids
                    conditions["nontarget_shuffle"] = shuffle_ids
                    pair_rec.setdefault("mask_audit", {})[role] = {
                        "target_positions": target_positions,
                        "content_masked_count": len(content_positions),
                        "shuffled_positions": shuffled_positions,
                        "protected_other_phrase_positions": other_positions,
                        "target_mask_assertion": True,
                    }
                    for condition, condition_ids in conditions.items():
                        qmasked, qvmasked = encode(condition_ids)
                        q_repeat = None
                        if split != "train" and condition in (
                                "correct", "all_content_mask", "nontarget_shuffle"):
                            q_repeat, _ = encode(condition_ids)
                        ces = []
                        for region_index in (A, B):
                            region = z[boxes[region_index]["patch_indices"]].mean(0)
                            region = region.reshape(1, 1, -1).to(device)
                            ces.append(ce_at(qmasked, qvmasked, region,
                                             target_index, labels))
                        pair_rec["ce"][f"{role}_{condition}"] = ces
                        if q_repeat is not None:
                            repeat = []
                            for region_index in (A, B):
                                region = z_repeat[boxes[region_index]["patch_indices"]].mean(0)
                                region = region.reshape(1, 1, -1).to(device)
                                repeat.append(ce_at(q_repeat, qvmasked, region,
                                                    target_index, labels))
                            pair_rec["repeat_ce"][f"{role}_{condition}"] = repeat
                result.append(pair_rec)
                image_pairs += 1
                counts["pairs"] += 1
            print("COLLECT", split, skip, image_id, "pairs", image_pairs,
                  "total", len(result), flush=True)
        return result

    output_records["train"] = ([] if args.skip_train else process("train", 0))
    for skip_text in args.eval_skips.split(","):
        skip = int(skip_text)
        output_records[str(skip)] = process(args.eval_split, skip)
    if args.reviewed_pairs:
        accepted_ids = {c["candidate_id"] for rows in reviewed.values() for c in rows}
        missing = sorted(accepted_ids - matched_candidates)
        if missing:
            raise RuntimeError(f"accepted reviewed candidates did not run: {missing}")
    output = {
        "schema": "c187_query_region_g0c_v1", "ckpt": str(Path(args.ckpt).resolve()),
        "step": step, "seed": args.seed, "eval_split": args.eval_split,
        "clean_only": bool(args.clean_only), "counts": dict(counts),
        "review_manifest": ({
            "path": str(Path(args.reviewed_pairs).resolve()),
            "sha256": review_sha256,
            "accepted_images": len(reviewed),
            "accepted_pairs": sum(len(rows) for rows in reviewed.values()),
            "review_selection_sha256": hashlib.sha256(
                json.dumps(review_payload, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest(),
        } if args.reviewed_pairs else None),
        "records": output_records,
        "boundary": "Read-only 2x2 largest-box interactions. All masked conditions "
                    "mask the original target span; clean query contains only phrase "
                    "tokens plus BOS/EOS. Additive main effects cancel in interaction.",
    }
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print("WROTE", args.output, flush=True)


if __name__ == "__main__":
    main()
