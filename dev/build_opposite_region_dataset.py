#!/usr/bin/env python3
"""Merge, validate and export reviewed opposite-region phrase pairs.

The nomination JSON is produced by prepare_opposite_region_review.py.  This
tool never reads model scores and never changes a review verdict.  It checks
phrase/chain/box identity against the official Entities annotations, exports
the two largest-box crops, and writes one undirected pair plus two directed
text->positive/negative records per accepted candidate.

Dataset paths in manifests are relative to the dataset root.  Original images
are not copied; their Flickr ID, absolute source path (remote build only),
dimensions and optional SHA-256 are retained for reproducibility.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from PIL import Image

from dev.probe_query_region_g0 import eligible_candidates
from dev.probe_region_phrase import read_annotations, read_sentences_official

SCHEMA = "c192-opposite-region-dataset/v1"
PAIR_SCHEMA = "c192-opposite-pair/v1"
SAMPLE_SCHEMA = "c192-opposite-directed-sample/v1"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def merge_nominations(paths, split):
    """Merge explicit nomination files and reject duplicate candidate IDs."""
    candidates = {}
    source_counts = []
    for path in paths:
        payload = load_json(path)
        if payload.get("split") != split:
            raise ValueError(f"{path}: expected split={split}, got {payload.get('split')}")
        rows = payload.get("candidates", [])
        source_counts.append({"path": str(path), "candidates": len(rows)})
        for row in rows:
            cid = row["candidate_id"]
            if cid in candidates and candidates[cid] != row:
                raise ValueError(f"conflicting duplicate candidate: {cid}")
            candidates[cid] = row
    ordered = [candidates[key] for key in sorted(candidates)]
    return {
        "schema": "c192-opposite-nominations-merged/v1",
        "split": split,
        "candidate_count": len(ordered),
        "counts_by_type": dict(Counter(x["contrast_type"] for x in ordered)),
        "sources": source_counts,
        "selection": "lexical rules + nonoverlap geometry only; no model scores",
        "candidates": ordered,
    }


def _flatten_boxes(anno):
    boxes = []
    for chain_id, chain_boxes in anno["boxes"].items():
        for box in chain_boxes:
            boxes.append({"chain_id": str(chain_id), "box": box})
    return boxes


def validate_candidate(candidate, sentence, anno, boxes, image_size):
    """Check phrase occurrence, chain, box index and two-way legality."""
    width, height = image_size
    if (int(candidate["image_width"]), int(candidate["image_height"])) != (width, height):
        raise ValueError("candidate/image dimension mismatch")
    roles = {}
    for role in ("p", "q"):
        ref = candidate[role]
        occurrence = int(ref["occurrence"])
        if occurrence < 0 or occurrence >= len(sentence["phrases"]):
            raise ValueError(f"{role}: occurrence outside sentence")
        phrase = sentence["phrases"][occurrence]
        if str(phrase["phrase_id"]) != str(ref["chain_id"]):
            raise ValueError(f"{role}: chain does not match occurrence")
        if phrase["phrase"] != ref["phrase"]:
            raise ValueError(f"{role}: phrase text does not match occurrence")
        box_index = int(ref["box_index"])
        if box_index < 0 or box_index >= len(boxes):
            raise ValueError(f"{role}: box index outside flattened annotation")
        expected_box = boxes[box_index]["box"]
        if expected_box != ref["box"] or boxes[box_index]["chain_id"] != str(ref["chain_id"]):
            raise ValueError(f"{role}: box/chain/index mismatch")
        x0, y0, x1, y1 = expected_box
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f"{role}: invalid box {expected_box} for {width}x{height}")
        roles[role] = phrase
    if candidate["p"]["box_index"] == candidate["q"]["box_index"]:
        raise ValueError("p and q use the same box")
    if candidate["p"]["chain_id"] == candidate["q"]["chain_id"]:
        raise ValueError("p and q share a chain")
    # Recompute the same legal-negative rule as nomination: the other largest
    # box must not overlap any box of the positive chain.
    for role, other in (("p", "q"), ("q", "p")):
        positive_chain = str(candidate[role]["chain_id"])
        positive_indices = [i for i, b in enumerate(boxes)
                            if b["chain_id"] == positive_chain]
        legal, _ = eligible_candidates(boxes, positive_indices)
        if int(candidate[other]["box_index"]) not in legal:
            raise ValueError(f"{other} box overlaps {role} positive chain")
    return roles


def _crop(image, box):
    x0, y0, x1, y1 = box
    # Entities coordinates were converted from 1-based inclusive XML bounds
    # to half-open PIL-compatible bounds by read_annotations (xmax-1).  Keep
    # exactly the reviewed rectangle; no hidden margin or model-selected crop.
    return image.crop((x0, y0, x1, y1))


def export_split(reviewed_path, entities_root, images_root, output_dir, split,
                 require_frozen=True, image_sha256=False):
    payload = load_json(reviewed_path)
    if payload.get("split") != split:
        raise ValueError(f"review split mismatch: {payload.get('split')} != {split}")
    candidates = payload.get("candidates", [])
    accepted = [c for c in candidates
                if (c.get("review", {}).get("status") == "accepted"
                    or not require_frozen)
                and not c.get("excluded_after_review", False)]
    if require_frozen and accepted and not payload.get("review_freeze"):
        raise ValueError("accepted nominations require top-level review_freeze")
    output_dir = Path(output_dir)
    crop_dir = output_dir / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = output_dir / "pairs.jsonl"
    samples_path = output_dir / "samples.jsonl"
    entities_root = Path(entities_root)
    images_root = Path(images_root)
    pair_rows, sample_rows = [], []
    errors = []
    seen = set()
    stats = Counter()
    image_cache = {}

    for candidate in accepted:
        cid = candidate["candidate_id"]
        if cid in seen:
            errors.append({"candidate_id": cid, "error": "duplicate"})
            continue
        seen.add(cid)
        review = candidate.get("review", {})
        if require_frozen and (not review.get("reason", "").strip()
                               or not review.get("reviewed_by")):
            errors.append({"candidate_id": cid, "error": "missing review evidence"})
            continue
        image_id = str(candidate["image_id"])
        try:
            if image_id not in image_cache:
                path = images_root / f"{image_id}.jpg"
                if not path.exists():
                    path = images_root / image_id
                anno = read_annotations(entities_root / "Annotations" / f"{image_id}.xml")
                sentences = read_sentences_official(
                    entities_root / "Sentences" / f"{image_id}.txt")
                if not sentences:
                    raise ValueError("missing first sentence")
                image = Image.open(path).convert("RGB")
                image_cache[image_id] = {
                    "path": path, "anno": anno, "sentence": sentences[0],
                    "size": image.size, "image": image,
                }
            item = image_cache[image_id]
            boxes = _flatten_boxes(item["anno"])
            validate_candidate(candidate, item["sentence"], item["anno"],
                               boxes, item["size"])
            source_sha = sha256_file(item["path"]) if image_sha256 else None
            crop_files = {}
            for role in ("p", "q"):
                ref = candidate[role]
                crop = _crop(item["image"], ref["box"])
                filename = f"{cid.replace(':', '_')}_{role}.jpg"
                crop_path = crop_dir / filename
                crop.save(crop_path, quality=95)
                crop_files[role] = {
                    "file": str(crop_path.relative_to(output_dir)),
                    "sha256": sha256_file(crop_path),
                    "width": crop.width, "height": crop.height,
                }
            pair = {
                "schema": PAIR_SCHEMA,
                "pair_id": cid,
                "split": split,
                "image_id": image_id,
                "image_order": candidate.get("image_order"),
                "source_image": {
                    "width": item["size"][0], "height": item["size"][1],
                    "sha256": source_sha,
                },
                "contrast_type": candidate["contrast_type"],
                "sentence": item["sentence"]["sentence"],
                "review": review,
                "p": candidate["p"],
                "q": candidate["q"],
                "crops": crop_files,
                "crop_protocol": "exact reviewed xmin/ymin/xmax/ymax rectangle; no margin",
            }
            pair_rows.append(pair)
            for query_role, other_role in (("p", "q"), ("q", "p")):
                query = pair[query_role]
                positive = pair[query_role]
                negative = pair[other_role]
                sample_rows.append({
                    "schema": SAMPLE_SCHEMA,
                    "record_id": f"{cid}:{query_role}",
                    "pair_id": cid,
                    "split": split,
                    "direction": query_role,
                    "image_id": image_id,
                    "sentence": pair["sentence"],
                    "query": {
                        "phrase": query["phrase"],
                        "occurrence": query["occurrence"],
                        "first_word_index": item["sentence"]["phrases"][
                            query["occurrence"]]["first_word_index"],
                        "chain_id": query["chain_id"],
                    },
                    "positive": {
                        "role": query_role,
                        "chain_id": positive["chain_id"],
                        "box": positive["box"],
                        "crop": crop_files[query_role]["file"],
                        "sha256": crop_files[query_role]["sha256"],
                    },
                    "hard_negative": {
                        "role": other_role,
                        "chain_id": negative["chain_id"],
                        "box": negative["box"],
                        "crop": crop_files[other_role]["file"],
                        "sha256": crop_files[other_role]["sha256"],
                    },
                    "contrast_type": candidate["contrast_type"],
                    "review_status": review["status"],
                    "reviewed_by": review["reviewed_by"],
                })
            stats[candidate["contrast_type"]] += 1
            stats["accepted_pairs"] += 1
            stats["directed_samples"] += 2
        except Exception as exc:
            errors.append({"candidate_id": cid, "error": f"{type(exc).__name__}: {exc}"})
    # Counter cannot serialize a set; track image count separately.
    image_count = len({row["image_id"] for row in pair_rows})
    with pairs_path.open("w", encoding="utf-8") as f:
        for row in pair_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with samples_path.open("w", encoding="utf-8") as f:
        for row in sample_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "schema": SCHEMA,
        "split": split,
        "reviewed_input": str(reviewed_path),
        "nominated": len(candidates),
        "accepted": sum(c.get("review", {}).get("status") == "accepted" for c in candidates),
        "exported_pairs": len(pair_rows),
        "directed_samples": len(sample_rows),
        "images": image_count,
        "by_type": {k: v for k, v in stats.items() if k not in ("accepted_pairs", "directed_samples")},
        "errors": errors,
        "review_freeze": payload.get("review_freeze"),
        "boundary": "Region-level hard negatives, not verified full-image negatives or human ground truth unless reviewed_by identifies a human.",
    }
    (output_dir / "export_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "errors"},
                     ensure_ascii=False, indent=2))
    if errors:
        print(json.dumps({"first_errors": errors[:10]}, ensure_ascii=False, indent=2))
        return 2
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    merge = sub.add_parser("merge", help="merge explicit nomination JSON files")
    merge.add_argument("--split", required=True)
    merge.add_argument("--nominations", nargs="+", required=True)
    merge.add_argument("--output", required=True)
    export = sub.add_parser("export", help="validate accepted reviews and export crops/JSONL")
    export.add_argument("reviewed")
    export.add_argument("--entities-root", required=True)
    export.add_argument("--images-root", required=True)
    export.add_argument("--split", required=True)
    export.add_argument("--output-dir", required=True)
    export.add_argument("--allow-unfrozen", action="store_true",
                        help="only for preflight; formal datasets require review_freeze")
    export.add_argument("--image-sha256", action="store_true",
                        help="hash each original image (slower, stronger provenance)")
    args = ap.parse_args(argv)
    if args.command == "merge":
        result = merge_nominations(args.nominations, args.split)
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({k: result[k] for k in (
            "split", "candidate_count", "counts_by_type")}, indent=2))
        return 0
    return export_split(
        args.reviewed, args.entities_root, args.images_root, args.output_dir,
        args.split, require_frozen=not args.allow_unfrozen,
        image_sha256=args.image_sha256)


if __name__ == "__main__":
    raise SystemExit(main())
