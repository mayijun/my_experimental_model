#!/usr/bin/env python3
"""Nominate lexical opposition phrase pairs and render visual-review sheets.

This is a data-selection utility, not a model probe.  It uses only official
phrase annotations, boxes, image dimensions and deterministic geometry.  Every
candidate starts as ``pending_review``; accepted/rejected verdicts are stored in
the emitted JSON and must be frozen before model scores are inspected.

Example:
  python dev/prepare_opposite_region_review.py ENTITIES IMAGES \
    --split test --start 128 --end 1000 \
    --output nominations.json --sheets-dir review_sheets
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dev.probe_query_region_g0 import eligible_candidates, intersection_area  # noqa: E402
from dev.probe_region_phrase import read_annotations, read_sentences_official  # noqa: E402

COLORS = {
    "red": "red", "blue": "blue", "green": "green", "yellow": "yellow",
    "black": "black", "white": "white", "brown": "brown", "orange": "orange",
    "pink": "pink", "purple": "purple", "gray": "gray", "grey": "gray",
}
GENDER = {
    "man": "male", "men": "male", "male": "male", "guy": "male",
    "guys": "male", "boy": "male_child", "boys": "male_child",
    "woman": "female", "women": "female", "female": "female",
    "lady": "female", "ladies": "female", "girl": "female_child",
    "girls": "female_child",
}
SIZE = {
    "large": "large", "big": "large", "huge": "large", "giant": "large",
    "small": "small", "little": "small", "tiny": "small",
}
SIDE = {"left": "left", "right": "right"}
KIND_GROUPS = [
    {"dog", "cat"}, {"dog", "horse"}, {"cat", "horse"},
    {"car", "truck", "bus"},
]
GENERIC = {
    "a", "an", "the", "this", "that", "these", "those", "of", "in", "on",
    "with", "and", "or", "to", "at", "by", "from", "is", "are", "wearing",
    "wear", "has", "have", "holding", "standing", "sitting", "walking",
    "man", "men", "woman", "women", "person", "people", "guy", "guys", "lady",
    "ladies", "boy", "boys", "girl", "girls", "child", "children", "kid",
    "kids", "large", "big", "huge", "giant", "small", "little", "tiny",
    "left", "right", "side", "one", "two", "three", "four", "five",
    "red", "blue", "green", "yellow", "black", "white", "brown", "orange",
    "pink", "purple", "gray", "grey",
}


def words(phrase):
    return re.findall(r"[a-z]+", phrase.lower())


def informative(phrase):
    return {w for w in words(phrase) if len(w) >= 3 and w not in GENERIC}


def opposition(p, q):
    """Return a pre-registered lexical contrast label, or None."""
    pw, qw = words(p), words(q)
    ps, qs = set(pw), set(qw)
    shared = informative(p) & informative(q)
    pcolors = {COLORS[w] for w in pw if w in COLORS}
    qcolors = {COLORS[w] for w in qw if w in COLORS}
    if len(pcolors) == len(qcolors) == 1 and pcolors.isdisjoint(qcolors) and shared:
        return "color"
    pg = {GENDER[w] for w in pw if w in GENDER}
    qg = {GENDER[w] for w in qw if w in GENDER}
    # Each phrase must contain exactly one gender pole, so compound spans such
    # as "man and woman" are excluded by the set-size check above.
    if len(pg) == len(qg) == 1 and pg.isdisjoint(qg):
        pval, qval = next(iter(pg)), next(iter(qg))
        if {pval, qval} in ({"male", "female"}, {"male_child", "female_child"}):
            return "gender"
    psize = {SIZE[w] for w in pw if w in SIZE}
    qsize = {SIZE[w] for w in qw if w in SIZE}
    if len(psize) == len(qsize) == 1 and psize.isdisjoint(qsize) and shared:
        return "size"
    pside = {SIDE[w] for w in pw if w in SIDE}
    qside = {SIDE[w] for w in qw if w in SIDE}
    if len(pside) == len(qside) == 1 and pside.isdisjoint(qside) and ps & qs:
        return "spatial"
    for group in KIND_GROUPS:
        pk, qk = ps & group, qs & group
        if len(pk) == len(qk) == 1 and pk.isdisjoint(qk):
            return "entity_kind"
    return None


def box_area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def build_candidates(image_id, image_order, sentence, anno, width, height):
    boxes = []
    for chain_id, chain_boxes in anno["boxes"].items():
        for box in chain_boxes:
            boxes.append({"chain_id": str(chain_id), "box": box,
                          "area": box_area(box)})
    shells = []
    for occurrence, phrase in enumerate(sentence["phrases"]):
        chain_id = str(phrase["phrase_id"])
        positive = [i for i, b in enumerate(boxes) if b["chain_id"] == chain_id]
        if not positive:
            continue
        largest = max(positive, key=lambda i: (boxes[i]["area"], -i))
        selected, _ = eligible_candidates(boxes, positive)
        shells.append({"occurrence": occurrence, "phrase": phrase["phrase"],
                       "phrase_type": phrase.get("phrase_type", []),
                       "chain_id": chain_id, "largest": largest,
                       "legal": set(selected)})
    candidates = []
    for i, p in enumerate(shells):
        for q in shells[i + 1:]:
            a, b = p["largest"], q["largest"]
            if a == b or p["chain_id"] == q["chain_id"]:
                continue
            if b not in p["legal"] or a not in q["legal"]:
                continue
            kind = opposition(p["phrase"], q["phrase"])
            if kind is None:
                continue
            candidates.append({
                "candidate_id": f"{image_id}:{p['occurrence']}:{q['occurrence']}:{kind}",
                "image_id": image_id, "image_order": image_order,
                "contrast_type": kind,
                "p": {"occurrence": p["occurrence"], "phrase": p["phrase"],
                      "chain_id": p["chain_id"], "phrase_type": p["phrase_type"],
                      "box_index": a, "box": boxes[a]["box"], "area": boxes[a]["area"]},
                "q": {"occurrence": q["occurrence"], "phrase": q["phrase"],
                      "chain_id": q["chain_id"], "phrase_type": q["phrase_type"],
                      "box_index": b, "box": boxes[b]["box"], "area": boxes[b]["area"]},
                "image_width": width, "image_height": height,
                "review": {"status": "pending_review", "reason": "",
                           "reviewed_by": None},
            })
    return candidates


def fit_rect(width, height, max_w, max_h):
    scale = min(max_w / width, max_h / height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def render_sheet(image_path, candidate, output_path):
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        width, height = image.size
        canvas = Image.new("RGB", (1500, 760), "white")
        draw = ImageDraw.Draw(canvas)
        full = image.copy()
        fd = ImageDraw.Draw(full)
        for role, color in (("p", (220, 30, 30)), ("q", (20, 90, 230))):
            box = candidate[role]["box"]
            fd.rectangle(box, outline=color, width=max(3, width // 250))
        fw, fh = fit_rect(width, height, 880, 590)
        canvas.paste(full.resize((fw, fh)), (20, 130))
        draw.text((20, 15), candidate["candidate_id"], fill="black")
        draw.text((20, 40), f"type={candidate['contrast_type']} order={candidate['image_order']}",
                  fill="black")
        draw.text((20, 70), f"p occurrence={candidate['p']['occurrence']} chain={candidate['p']['chain_id']}",
                  fill=(190, 20, 20))
        draw.text((20, 92), candidate["p"]["phrase"], fill=(190, 20, 20))
        draw.text((20, 112), f"box={candidate['p']['box']}", fill=(190, 20, 20))
        draw.text((930, 70), f"q occurrence={candidate['q']['occurrence']} chain={candidate['q']['chain_id']}",
                  fill=(20, 70, 190))
        draw.text((930, 92), candidate["q"]["phrase"], fill=(20, 70, 190))
        draw.text((930, 112), f"box={candidate['q']['box']}", fill=(20, 70, 190))
        for role, x, color in (("p", 930, (190, 20, 20)), ("q", 1210, (20, 70, 190))):
            box = candidate[role]["box"]
            crop = image.crop(tuple(box))
            cw, ch = fit_rect(max(1, crop.width), max(1, crop.height), 250, 250)
            crop = crop.resize((cw, ch))
            canvas.paste(crop, (x, 160))
            draw.rectangle((x - 2, 158, x + 252, 414), outline=color, width=2)
            draw.text((x, 425), role, fill=color)
        draw.text((930, 480), "Reject if same object/coreference,", fill="black")
        draw.text((930, 505), "wrong box, part/whole, overlapping", fill="black")
        draw.text((930, 530), "entities, or phrase does not denote box.", fill="black")
        draw.text((930, 575), "Verdict is stored in nominations JSON.", fill="black")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(output_path, quality=90)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("entities_root")
    ap.add_argument("images_root")
    ap.add_argument("--split", default="test")
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--sheets-dir")
    ap.add_argument("--max-sheets", type=int, default=0,
                    help="0 = all; deterministic cap only for previews, never model-selected")
    args = ap.parse_args(argv)
    if not 0 <= args.start < args.end:
        raise SystemExit("require 0 <= start < end")
    root = Path(args.entities_root)
    images_root = Path(args.images_root)
    ids = [x.strip() for x in (root / f"{args.split}.txt").read_text().splitlines() if x.strip()]
    candidates = []
    image_ids = []
    for image_order in range(args.start, min(args.end, len(ids))):
        image_id = ids[image_order]
        image_path = images_root / f"{image_id}.jpg"
        if not image_path.exists():
            image_path = images_root / image_id
        if not image_path.exists():
            continue
        anno = read_annotations(root / "Annotations" / f"{image_id}.xml")
        sentences = read_sentences_official(root / "Sentences" / f"{image_id}.txt")
        if not sentences:
            continue
        with Image.open(image_path) as pil:
            width, height = pil.size
        rows = build_candidates(image_id, image_order, sentences[0], anno, width, height)
        if rows:
            image_ids.append(image_id)
            candidates.extend(rows)
    sheet_count = 0
    if args.sheets_dir:
        for candidate in candidates:
            if args.max_sheets and sheet_count >= args.max_sheets:
                break
            image_path = images_root / f"{candidate['image_id']}.jpg"
            if not image_path.exists():
                image_path = images_root / candidate["image_id"]
            filename = candidate["candidate_id"].replace(":", "_").replace("/", "_") + ".jpg"
            candidate["review"]["sheet"] = str(Path(args.sheets_dir) / filename)
            render_sheet(image_path, candidate, Path(args.sheets_dir) / filename)
            sheet_count += 1
    output = {
        "schema": "c190-opposite-review-nominations/v1",
        "split": args.split, "start": args.start, "end": args.end,
        "image_count_with_candidates": len(image_ids),
        "candidate_count": len(candidates),
        "counts_by_type": dict(Counter(c["contrast_type"] for c in candidates)),
        "selection": "lexical rules + nonoverlap geometry only; no model scores read",
        "candidates": candidates,
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: output[k] for k in (
        "image_count_with_candidates", "candidate_count", "counts_by_type")}, indent=2))
    print("WROTE", path, "SHEETS", sheet_count)


if __name__ == "__main__":
    main()
