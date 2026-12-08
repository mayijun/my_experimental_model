"""Flickr30k Entities training stream and occurrence-safe phrase metadata.

The regular HF Flickr parquet stream has no image id/box metadata.  This direct
official-split stream yields the usual image/text tensors plus an optional
region metadata object consumed by the C92 auxiliary JEPA loss.  It never reads
validation skip windows for training when split=train.
"""
import random
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

from data_prepare.hf_datasets import image_transform


def read_sentences(path):
    rows = []
    for sentence in Path(path).read_text().splitlines():
        if not sentence:
            continue
        words, current, in_phrase = [], [], False
        phrases = []
        for token in sentence.split():
            if in_phrase:
                closing = token.endswith("]")
                clean = token[:-1] if closing else token
                current.append(clean)
                words.append(clean)
                if closing:
                    in_phrase = False
                    phrases[-1]["phrase"] = " ".join(current)
                    current = []
            elif token.startswith("["):
                in_phrase = True
                parts = token.split("/")
                phrases.append({"first_word_index": len(words),
                                "phrase_id": parts[1][3:],
                                "phrase_type": parts[2:], "phrase": ""})
            else:
                words.append(token)
        rows.append({"sentence": " ".join(words), "phrases": phrases})
    return rows


def read_boxes(path):
    root = ET.parse(path).getroot()
    boxes = defaultdict(list)
    for obj in root.findall("object"):
        node = obj.find("bndbox")
        cid = obj.findtext("name")
        if cid is None or node is None:
            continue
        box = [int(node.findtext(k)) - 1 for k in ("xmin", "ymin", "xmax", "ymax")]
        if 0 <= box[0] < box[2] and 0 <= box[1] < box[3]:
            boxes[str(cid)].append(box)
    return boxes


def phrase_token_positions(sentence, first, phrase, offsets, text_len):
    words = sentence.split()
    n_words = len(phrase.split())
    end = first + n_words
    if first < 0 or end > len(words):
        return None
    spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", sentence)]
    if len(spans) != len(words):
        return None
    selected = []
    for wi in range(first, end):
        ws, we = spans[wi]
        hit = []
        for ti, (ts, te) in enumerate(offsets[:text_len]):
            if ts == te == 0:
                continue
            if max(ws, ts) < min(we, te):
                hit.append(ti)
        if not hit:
            return None
        selected.extend(hit)
    return sorted(set(selected))


def box_patches(box, width, height, image_size, patch):
    x0, y0, x1, y1 = box
    sx, sy = image_size / width, image_size / height
    bx0, bx1, by0, by1 = x0 * sx, x1 * sx, y0 * sy, y1 * sy
    grid = image_size // patch
    selected = []
    best, best_area = 0, -1.0
    for gy in range(grid):
        for gx in range(grid):
            px0, py0 = gx * patch, gy * patch
            ix0, iy0 = max(bx0, px0), max(by0, py0)
            ix1, iy1 = min(bx1, px0 + patch), min(by1, py0 + patch)
            area = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            if area > best_area:
                best_area, best = area, gy * grid + gx
            cx, cy = px0 + patch / 2, py0 + patch / 2
            if bx0 <= cx <= bx1 and by0 <= cy <= by1:
                selected.append(gy * grid + gx)
    return sorted(set(selected or [best]))


def flip_patch_indices(indices, grid):
    out = []
    for index in indices:
        gy, gx = divmod(int(index), grid)
        out.append(gy * grid + (grid - 1 - gx))
    return sorted(set(out))


def build_sample_metadata(image_id, sentence, phrases, boxes, width, height,
                          offsets, text_len, image_size, patch, flipped, max_groups=8):
    groups, skipped = [], defaultdict(int)
    for occurrence, phrase in enumerate(phrases):
        if len(groups) >= max_groups:
            skipped["max_groups"] += 1
            break
        cid = str(phrase["phrase_id"])
        if cid not in boxes:
            skipped["no_boxes"] += 1
            continue
        positions = phrase_token_positions(
            sentence, int(phrase["first_word_index"]), phrase["phrase"], offsets, text_len)
        if positions is None:
            reason = ("invalid_span" if int(phrase["first_word_index"]) < 0
                      or int(phrase["first_word_index"])
                      + len(phrase["phrase"].split()) > len(sentence.split())
                      else "token_span")
            skipped[reason] += 1
            continue
        patches = []
        for box in boxes[cid]:
            patches.extend(box_patches(box, width, height, image_size, patch))
        patches = sorted(set(patches))
        if flipped:
            patches = flip_patch_indices(patches, image_size // patch)
        if not patches:
            skipped["empty_region"] += 1
            continue
        groups.append({"occurrence_index": occurrence, "chain_id": cid,
                       "token_positions": positions, "patch_indices": patches,
                       "phrase": phrase["phrase"]})
    return {"image_id": str(image_id), "flipped": bool(flipped),
            "groups": groups, "skipped": dict(skipped)}


def bind_region_train_spec(spec, *, vision_patch, max_groups):
    """Bind C92 runtime geometry/group cap without changing the JSON file.

    The region mask and EMA target index the model's ``n_patches`` grid.  A
    mismatched manifest grid would silently point at the wrong tokens, so fail
    fast when an explicit value disagrees.  ``region_jepa_max_groups`` is the
    training-config authority for the per-image occurrence cap.
    """
    if spec.get("type") != "flickr_entities":
        return spec
    configured = spec.get("patch_grid")
    if configured is not None and int(configured) != int(vision_patch):
        raise ValueError(
            f"flickr_entities patch_grid={configured} does not match "
            f"model vision_patch={vision_patch}")
    bound = dict(spec)
    bound["patch_grid"] = int(vision_patch)
    bound["max_groups"] = int(max_groups)
    return bound


def without_region_metadata(specs):
    """Return eval specs that preserve the legacy two-item sample contract."""
    return [
        {**spec, "include_region": False}
        if spec.get("type") == "flickr_entities" else spec
        for spec in specs
    ]


def flickr_entities_stream(spec, tokenizer, pad_id, text_len, image_size,
                           seed=42, shuffle_buffer=0, augment=True, include_source=False,
                           include_region=False):
    """Infinite official-train stream. ``root`` has Sentences/Annotations and
    ``images_root`` contains <image_id>.jpg.  No validation IDs are read."""
    root = Path(spec["root"])
    images_root = Path(spec.get("images_root") or spec.get("image_root") or root / "images")
    split = str(spec.get("split") or "train")
    if split != "train":
        raise ValueError("C92 training stream only authorizes split=train")
    ids = [x.strip() for x in (root / "train.txt").read_text().splitlines() if x.strip()]
    patch = int(spec.get("patch_grid") or 16)
    max_groups = int(spec.get("max_groups") or 8)
    rng = random.Random(seed)
    hf_tok = getattr(tokenizer, "tok", None)
    if hf_tok is None:
        raise ValueError("flickr_entities requires a HuggingFace tokenizer with offsets")

    def encode(sentence):
        encoded = hf_tok(sentence, add_special_tokens=True, return_offsets_mapping=True)
        raw = encoded["input_ids"][:text_len]
        ids_t = torch.full((text_len,), pad_id, dtype=torch.long)
        ids_t[:len(raw)] = torch.tensor(raw, dtype=torch.long)
        return ids_t.tolist(), encoded["offset_mapping"]

    def gen():
        while True:
            order = list(ids)
            rng.shuffle(order)
            for image_id in order:
                path = images_root / f"{image_id}.jpg"
                if not path.exists():
                    path = images_root / image_id
                if not path.exists():
                    continue
                try:
                    sentences = read_sentences(root / "Sentences" / f"{image_id}.txt")
                    if not sentences:
                        continue
                    sentence = sentences[0]["sentence"]
                    ids_t, offsets = encode(sentence)
                    boxes = read_boxes(root / "Annotations" / f"{image_id}.xml")
                    with Image.open(path) as pil:
                        width, height = pil.size
                        do_flip = bool(augment and random.random() < 0.5)
                        image = image_transform(pil, image_size, train=False)
                    if do_flip:
                        image = torch.flip(image, dims=[2])
                    meta = build_sample_metadata(
                        image_id, sentence, sentences[0]["phrases"], boxes,
                        width, height, offsets, text_len, image_size, patch,
                        do_flip, max_groups)
                except (OSError, ValueError, ET.ParseError, IndexError):
                    continue
                source = str(spec.get("name") or "flickr_entities")
                if include_source and include_region:
                    yield image, ids_t, source, meta
                elif include_source:
                    yield image, ids_t, source
                elif include_region:
                    yield image, ids_t, meta
                else:
                    yield image, ids_t

    return gen()
