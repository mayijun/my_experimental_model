#!/usr/bin/env python3
"""Flickr30k Entities region-phrase readout probe (generic ckpt CLI).

Frozen image/text encoders produce final shared-Z and native-tower token
features. Phrase spans and annotated boxes are pooled into region/phrase
vectors. A ridge map is fitted on train images and evaluated on held-out
images by ranking all annotated boxes in the SAME image. Multi-box chains are
multi-positive; unannotated boxes are not asserted to be semantic negatives.

This is a descriptive learnability probe, not a training loss or grounding
benchmark. No detector, pseudo-box, cross-image candidates or eval fitting.

Official phrase metadata is occurrence-specific: one chain_id can occur several
times in one sentence with different first_word_index/phrase_type. Feature rows
therefore carry sentence_index/occurrence_index; downstream analyses must not
build a chain_id -> first/type dict for the current phrase occurrence.
"""
import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from data_prepare.hf_datasets import image_transform
from dev.common.ckpt import build_model, load_blob
from dev.probe_crossmodal_ridge import fit_ridge


def read_sentences_official(path):
    """Parse bracket annotations with the official first-word-index convention.

    The official utility is imported when the Entities directory is on sys.path
    (the remote archive driver does this). The fallback is the same finite
    token state machine, kept so the generic CLI only needs this repository.
    """
    try:
        from flickr30k_entities_utils import get_sentence_data
        return get_sentence_data(path)
    except ImportError:
        pass
    annotations = []
    for sentence in Path(path).read_text().splitlines():
        if not sentence:
            continue
        first_word, phrases, phrase_ids, phrase_types = [], [], [], []
        words, current_phrase, in_phrase = [], [], False
        for token in sentence.split():
            if in_phrase:
                if token[-1] == "]":
                    in_phrase = False
                    token = token[:-1]
                    current_phrase.append(token)
                    phrases.append(" ".join(current_phrase))
                    current_phrase = []
                else:
                    current_phrase.append(token)
                words.append(token)
            elif token[0] == "[":
                in_phrase = True
                first_word.append(len(words))
                parts = token.split("/")
                phrase_ids.append(parts[1][3:])
                phrase_types.append(parts[2:])
            else:
                words.append(token)
        rows = []
        for index, phrase, pid, ptypes in zip(
                first_word, phrases, phrase_ids, phrase_types):
            rows.append({"sentence": " ".join(words), "first_word_index": index,
                         "phrase": phrase, "phrase_id": pid, "phrase_type": ptypes})
        annotations.append({"sentence": " ".join(words), "phrases": rows})
    return annotations


def read_annotations(path):
    root = ET.parse(path).getroot()
    anno = {"boxes": {}, "scene": [], "nobox": []}
    size = root.find("size")
    if size is not None:
        for key in ("width", "height"):
            node = size.find(key)
            if node is not None:
                anno[key] = int(node.text)
    for obj in root.findall("object"):
        box_node = obj.find("bndbox")
        for name in obj.findall("name"):
            cid = name.text
            if box_node is not None:
                coords = [int(box_node.find(k).text) - 1
                          for k in ("xmin", "ymin", "xmax", "ymax")]
                anno["boxes"].setdefault(cid, []).append(coords)
            else:
                nobox = obj.find("nobndbox")
                scene = obj.find("scene")
                if nobox is not None and int(nobox.text) > 0:
                    anno["nobox"].append(cid)
                if scene is not None and int(scene.text) > 0:
                    anno["scene"].append(cid)
    return anno


def word_char_spans(sentence):
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", sentence)]


def phrase_token_indices(sentence, first_word_index, phrase, offsets, max_length):
    """Return non-special token positions covering every phrase word.

    Offsets come from the fast tokenizer on the reconstructed sentence. A word
    is covered when at least one of its subwords overlaps its character span.
    Truncated or incomplete phrases return None rather than a misleading prefix.
    """
    words = sentence.split()
    n_words = len(phrase.split())
    end_word = first_word_index + n_words
    if first_word_index < 0 or end_word > len(words) or n_words <= 0:
        return None
    spans = word_char_spans(sentence)
    if len(spans) != len(words):
        return None
    selected = []
    for wi in range(first_word_index, end_word):
        ws, we = spans[wi]
        hit = []
        for ti, (ts, te) in enumerate(offsets[:max_length]):
            if ts == te == 0:
                continue
            if max(ws, ts) < min(we, te):
                hit.append(ti)
        if not hit:
            return None
        selected.extend(hit)
    return sorted(set(selected))


def box_patch_indices(box, width, height, image_size=256, patch=16):
    """Map original-pixel box to patch centers after non-uniform resize."""
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 and 0 <= y0 < y1 and width > 0 and height > 0):
        return []
    sx, sy = image_size / width, image_size / height
    bx0, bx1 = x0 * sx, x1 * sx
    by0, by1 = y0 * sy, y1 * sy
    grid = image_size // patch
    selected, best, best_area = [], 0, -1.0
    for gy in range(grid):
        for gx in range(grid):
            px0, py0 = gx * patch, gy * patch
            px1, py1 = px0 + patch, py0 + patch
            ix0, iy0 = max(bx0, px0), max(by0, py0)
            ix1, iy1 = min(bx1, px1), min(by1, py1)
            area = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            if area > best_area:
                best_area, best = area, gy * grid + gx
            cx, cy = (px0 + px1) / 2, (py0 + py1) / 2
            if bx0 <= cx <= bx1 and by0 <= cy <= by1:
                selected.append(gy * grid + gx)
    return selected or [best]


def pool_tokens(tokens, indices):
    if not indices:
        raise ValueError("cannot pool empty token set")
    return tokens[indices].mean(dim=0).float().cpu()


def rank_by_scores(scores, positive_indices):
    order = torch.argsort(torch.as_tensor(scores), descending=True)
    positive = set(positive_indices)
    ranks = [int((order == i).nonzero().flatten()[0]) + 1 for i in positive]
    best = min(ranks)
    return {"top1_any": float(best == 1), "top5_any": float(best <= 5),
            "best_rank": best}


def random_positive_expected(n_candidates, positive_indices, k):
    """Probability that top-k contains at least one positive under random order."""
    from math import comb
    p = len(set(positive_indices))
    n = n_candidates
    if not (0 < p <= n):
        return float("nan")
    if k <= 0:
        return 0.0
    if n - p < k:
        return 1.0
    return 1.0 - comb(n - p, k) / comb(n, k)


def rank_phrase(pred, candidates, positive_indices):
    """Best-positive rank for one phrase against same-image boxes."""
    pred = F.normalize(pred.float(), dim=0)
    sims = torch.stack([F.cosine_similarity(pred, c, dim=0) for c in candidates])
    ranked = rank_by_scores(sims, positive_indices)
    positive = set(positive_indices)
    ranked.update({
        "positive_max_sim": float(sims[list(positive)].max()),
        "negative_max_sim": float(sims[[i for i in range(len(candidates)) if i not in positive]].max())
        if len(positive) < len(candidates) else float("nan"),
    })
    return ranked


def summarize_rank(records):
    if not records:
        return {"n": 0}
    ranks = torch.tensor([r["best_rank"] for r in records], dtype=torch.float)
    return {
        "n": len(records),
        "top1_any": sum(r["top1_any"] for r in records) / len(records),
        "top5_any": sum(r["top5_any"] for r in records) / len(records),
        "best_rank_mean": float(ranks.mean()),
        "best_rank_median": float(ranks.median()),
        "positive_minus_negative_max": float(torch.tensor([
            r["positive_max_sim"] - r["negative_max_sim"] for r in records
            if "positive_max_sim" in r and r["negative_max_sim"] == r["negative_max_sim"]]
        ).mean()) if any("positive_max_sim" in r for r in records) else None,
    }


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("entities_root")
    p.add_argument("images_root")
    p.add_argument("--train-images", type=int, default=64)
    p.add_argument("--eval-images", type=int, default=32)
    p.add_argument("--eval-skip", type=int, default=0)
    p.add_argument("--sentences-per-image", type=int, default=1)
    p.add_argument("--image-size", type=int, default=0, help="0=read ckpt cfg")
    p.add_argument("--lambda", dest="lam", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--output", required=True)
    p.add_argument("--features-output", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.to(torch.bfloat16 if device.type == "cuda" else torch.float32).eval()
    image_size = args.image_size or int(cfg.image_size)
    patch_size = int(getattr(cfg, "vision_patch", 16))
    if getattr(cfg, "image_frontend", "patch") == "siglip2":
        patch_size = 16
    if image_size % patch_size:
        raise ValueError(f"image_size={image_size} 不能被 patch={patch_size} 整除")
    root = Path(args.entities_root)

    def image_ids(split, limit, skip=0):
        ids = [x.strip() for x in (root / f"{split}.txt").read_text().splitlines() if x.strip()]
        return ids[skip:skip + limit]

    def collect(split, ids):
        samples = []
        counts = Counter()
        for image_id in ids:
            image_path = Path(args.images_root) / f"{image_id}.jpg"
            if not image_path.exists():
                image_path = Path(args.images_root) / image_id
            if not image_path.exists():
                counts["missing_image"] += 1
                continue
            anno = read_annotations(root / "Annotations" / f"{image_id}.xml")
            sentences = read_sentences_official(root / "Sentences" / f"{image_id}.txt")
            with Image.open(image_path) as pil:
                width, height = pil.size
                img = image_transform(pil, image_size, train=False).unsqueeze(0).to(
                    device=device, dtype=next(model.parameters()).dtype)
            ids_t = None
            store = {}

            def hi(_m, _i, output):
                store["native_image"] = output.last_hidden_state[0].detach()

            def ht(_m, _i, output):
                store["native_text"] = output.last_hidden_state[0].detach()

            h1 = model.image_online.patch_embed.vision.register_forward_hook(hi)
            h2 = model.text_online.patch_embed.text.register_forward_hook(ht)
            with torch.no_grad():
                zi, _vi = model.image_online(img)
                # Tokenization is done below per caption; one forward per sentence.
            h1.remove()
            image_boxes = []
            for cid, boxes in anno["boxes"].items():
                for box in boxes:
                    indices = box_patch_indices(box, width, height, image_size, patch_size)
                    if not indices:
                        counts["invalid_box"] += 1
                        continue
                    image_boxes.append({
                        "chain_id": cid, "box": box, "patch_indices": indices,
                        "area": (box[2] - box[0]) * (box[3] - box[1]),
                        "center_distance": (
                            ((box[0] + box[2]) / 2 - width / 2) ** 2
                            + ((box[1] + box[3]) / 2 - height / 2) ** 2),
                        "student": pool_tokens(zi[0], indices),
                        "native": pool_tokens(store["native_image"], indices),
                    })
            if not image_boxes:
                counts["no_boxes"] += 1
                h2.remove()
                continue
            phrases = []
            for sentence_index, sent in enumerate(sentences[:args.sentences_per_image]):
                encoded = tok.tok(sent["sentence"], add_special_tokens=True,
                                  return_offsets_mapping=True)
                raw_ids = encoded["input_ids"][:cfg.text_len]
                offsets = encoded["offset_mapping"]
                ids_t = torch.full((1, cfg.text_len), tok.pad_id, dtype=torch.long)
                ids_t[0, :len(raw_ids)] = torch.tensor(raw_ids)
                with torch.no_grad():
                    zt, _vt = model.text_online(ids_t.to(device), pad_id=tok.pad_id)
                h2.remove()
                h2 = model.text_online.patch_embed.text.register_forward_hook(ht)
                for occurrence_index, phrase in enumerate(sent["phrases"]):
                    cid = phrase["phrase_id"]
                    if cid not in anno["boxes"]:
                        counts["skip_no_box_chain"] += 1
                        continue
                    positions = phrase_token_indices(
                        sent["sentence"], phrase["first_word_index"], phrase["phrase"],
                        offsets, cfg.text_len)
                    if positions is None:
                        counts["skip_token_span"] += 1
                        continue
                    positives = [i for i, b in enumerate(image_boxes) if b["chain_id"] == cid]
                    if not positives:
                        counts["skip_positive_filtered"] += 1
                        continue
                    phrases.append({
                        "phrase": phrase["phrase"], "chain_id": cid,
                        "sentence_index": sentence_index,
                        "occurrence_index": occurrence_index,
                        "first_word_index": int(phrase["first_word_index"]),
                        "phrase_type": list(phrase.get("phrase_type") or []),
                        "token_positions": positions, "positive_indices": positives,
                        "student": pool_tokens(zt[0], positions),
                        "native": pool_tokens(store["native_text"], positions),
                    })
                    counts["phrases"] += 1
            h2.remove()
            if phrases:
                samples.append({"image_id": image_id, "boxes": image_boxes, "phrases": phrases})
                counts["images"] += 1
        return samples, dict(counts)

    train_ids = image_ids("train", args.train_images)
    eval_ids = image_ids("val", args.eval_images, args.eval_skip)
    train, train_counts = collect("train", train_ids)
    eval_data, eval_counts = collect("val", eval_ids)
    out = {
        "ckpt": args.ckpt, "step": blob.get("step"), "lambda": args.lam,
        "protocol": "same-image annotated-box retrieval; best rank over multi-positive chain; 1-based rank",
        "image_size": image_size, "patch": 16, "train_counts": train_counts,
        "eval_counts": eval_counts, "representations": {},
        "boundary": "Only annotated boxes are candidates; other boxes are not proven negatives. "
                    "Train images fit ridge; eval images are disjoint official val IDs. "
                    "No claim about detector proposals, cross-image retrieval, semantics or end-to-end training.",
    }
    # Candidate-distribution controls do not use phrase vectors or learned maps.
    controls = {}
    for split_name, data in (("trainfit", train), ("eval", eval_data)):
        random_top1, random_top5, largest, centered = [], [], [], []
        candidate_counts, positive_counts = [], []
        for sample in data:
            n = len(sample["boxes"])
            areas = [b["area"] for b in sample["boxes"]]
            distances = [-b["center_distance"] for b in sample["boxes"]]
            for phrase in sample["phrases"]:
                positives = phrase["positive_indices"]
                p = len(set(positives))
                candidate_counts.append(n)
                positive_counts.append(p)
                random_top1.append(random_positive_expected(n, positives, 1))
                random_top5.append(random_positive_expected(n, positives, 5))
                largest.append(rank_by_scores(areas, positives))
                centered.append(rank_by_scores(distances, positives))
        controls[split_name] = {
            "mean_candidates": sum(candidate_counts) / max(1, len(candidate_counts)),
            "mean_positive_boxes": sum(positive_counts) / max(1, len(positive_counts)),
            "random_expected_top1_any": sum(random_top1) / max(1, len(random_top1)),
            "random_expected_top5_any": sum(random_top5) / max(1, len(random_top5)),
            "largest_area": summarize_rank(largest),
            "most_centered": summarize_rank(centered),
        }
    out["controls"] = controls
    for rep in ("student", "native"):
        x_train, y_train, train_meta = [], [], []
        for sample in train:
            for phrase in sample["phrases"]:
                positives = phrase["positive_indices"]
                target = torch.stack([sample["boxes"][i][rep] for i in positives]).mean(0)
                x_train.append(phrase[rep].double())
                y_train.append(target.double())
                train_meta.append((sample, phrase))
        if len(x_train) < 2:
            out["representations"][rep] = {"error": "insufficient train phrases", "n": len(x_train)}
            continue
        ridge = fit_ridge(torch.stack(x_train), torch.stack(y_train), args.lam)
        train_pred = ridge.predict(torch.stack(x_train))
        ss_res = ((train_pred - torch.stack(y_train).float()) ** 2).sum()
        ss_tot = ((torch.stack(y_train).float() - torch.stack(y_train).float().mean(0)) ** 2).sum().clamp_min(1e-12)
        train_r2 = float(1 - ss_res / ss_tot)
        result = {"n_train_phrases": len(x_train), "train_target_r2": train_r2}
        for split_name, data in (("trainfit", train), ("eval", eval_data)):
            direct, mapped = [], []
            for sample in data:
                candidates = [b[rep] for b in sample["boxes"]]
                for phrase in sample["phrases"]:
                    direct.append(rank_phrase(phrase[rep], candidates, phrase["positive_indices"]))
                    x = phrase[rep].double().unsqueeze(0)
                    pred = ridge.predict(x)[0]
                    mapped.append(rank_phrase(pred, candidates, phrase["positive_indices"]))
            result[f"direct_{split_name}"] = summarize_rank(direct)
            result[f"ridge_{split_name}"] = summarize_rank(mapped)
        out["representations"][rep] = result
        print(rep, json.dumps(result, indent=2), flush=True)
    Path(args.output).write_text(json.dumps(out, indent=2))
    if args.features_output:
        torch.save({"train": train, "eval": eval_data, "args": vars(args)}, args.features_output)
    print("WROTE", args.output)


if __name__ == "__main__":
    main()
