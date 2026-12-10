#!/usr/bin/env python3
"""C154: phrase-box source intervention oracle for cross-modal CE.

For each all-mask text query, the complete candidate-image CE matrix is scored
once.  Only the OWN image source is then replaced by GT phrase-box patches,
equal-count random patches, a wrong annotated box, or clean answer-text Z.
Non-own candidates remain intact, so ranks are own-only counterfactual ranks,
not a unified retrieval experiment.

This is a read-only diagnostic: no training, M-bar observation, optimizer, or
checkpoint write.  GT boxes are deployment-unavailable oracle information.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import image_transform  # noqa: E402
from dev.probe_region_phrase import (  # noqa: E402
    box_patch_indices,
    phrase_token_indices,
    read_annotations,
    read_sentences_official,
)
from inference.run import load_checkpoint  # noqa: E402
from training.losses import maybe_autocast  # noqa: E402


def rank_from_other_ce(own_ce, other_ces):
    """Strictly lower other CE ranks ahead; ties do not beat own."""
    return int(sum(float(x) < float(own_ce) for x in other_ces))


def choose_random_patches(all_patch_count, count, rng):
    if not 0 < count <= all_patch_count:
        raise ValueError(f"invalid random patch count {count}/{all_patch_count}")
    return sorted(rng.sample(range(all_patch_count), count))


def make_query_ids(ids, valid, positions, mask_id, mode):
    """Build all-mask or phrase-only-mask query IDs without changing labels."""
    masked = ids.clone()
    if mode == "allmask":
        masked[valid] = mask_id
        return masked
    if mode != "phrase_masked":
        raise ValueError(f"unknown query mode: {mode}")
    if not positions:
        raise ValueError("phrase_masked requires nonempty positions")
    index = torch.as_tensor(positions, dtype=torch.long, device=ids.device)
    if (index < 0).any() or (index >= ids.size(1)).any():
        raise ValueError("phrase position outside text sequence")
    if not bool(valid[0, index].all()):
        raise ValueError("phrase position is not a valid text token")
    masked[0, index] = mask_id
    return masked


def choose_wrong_box(boxes, positive_indices, patch_count):
    """Closest-size box outside every positive chain; deterministic tie order."""
    excluded = set(positive_indices)
    candidates = [i for i, box in enumerate(boxes)
                  if i not in excluded and box["patch_indices"]]
    if not candidates:
        return None
    return min(candidates, key=lambda i: (
        abs(len(boxes[i]["patch_indices"]) - patch_count), i))


def bootstrap_image_ci(records, value_fn, seed=7900, samples=4000):
    """Percentile bootstrap with image_id as the resampling unit.

    ``records`` must contain image_id.  Each image contributes the mean of its
    phrase-level values, so images with more phrases do not get extra weight.
    """
    by_image = defaultdict(list)
    for record in records:
        value = value_fn(record)
        if value is not None:
            by_image[record["image_id"]].append(float(value))
    if len(by_image) < 2:
        return None
    images = sorted(by_image)
    means = {image: statistics.fmean(by_image[image]) for image in images}
    rng = random.Random(seed)
    estimates = []
    for _ in range(samples):
        chosen = [images[rng.randrange(len(images))] for _ in images]
        estimates.append(statistics.fmean(means[image] for image in chosen))
    estimates.sort()
    return [estimates[int(0.025 * (samples - 1))],
            estimates[int(0.975 * (samples - 1))]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("entities_root")
    ap.add_argument("images_root")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--images", type=int, default=32)
    ap.add_argument("--limit-images", type=int, default=0,
                    help="optional cap after --skip for a two-image preflight")
    ap.add_argument("--sentences-per-image", type=int, default=1, choices=[1])
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--candidate-batch", type=int, default=4)
    ap.add_argument("--decoder-dtype", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--query-mode", choices=["allmask", "phrase_masked"],
                    default="allmask",
                    help="allmask=C154 original; phrase_masked masks only current phrase span")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    if a.skip < 0 or a.images <= 0 or a.candidate_batch <= 0:
        raise SystemExit("invalid skip/images/candidate-batch")

    device = torch.device("cuda")
    model, cfg, tok = load_checkpoint(a.ckpt, device)
    model.eval()
    if a.decoder_dtype == "fp32":
        model.text_decoder.float()
    pad_id, mask_id = tok.pad_id, tok.mask_id
    image_size = int(cfg.image_size)
    patch_size = 16 if getattr(cfg, "image_frontend", "patch") == "siglip2" else int(cfg.vision_patch)
    grid = image_size // patch_size
    if image_size % patch_size or grid * grid != int(cfg.n_patches):
        raise ValueError(f"patch grid mismatch: image={image_size}, patch={patch_size}, n={cfg.n_patches}")
    root = Path(a.entities_root)
    all_ids = [x.strip() for x in (root / "val.txt").read_text().splitlines() if x.strip()]
    ids = all_ids[a.skip:a.skip + a.images]
    if a.limit_images > 0:
        ids = ids[:a.limit_images]
    if not ids:
        raise SystemExit("empty official val slice")
    counts = Counter()
    items = []

    for image_order, image_id in enumerate(ids):
        image_path = Path(a.images_root) / f"{image_id}.jpg"
        if not image_path.exists():
            image_path = Path(a.images_root) / image_id
        if not image_path.exists():
            counts["missing_image"] += 1
            continue
        anno = read_annotations(root / "Annotations" / f"{image_id}.xml")
        sentences = read_sentences_official(root / "Sentences" / f"{image_id}.txt")
        if not sentences:
            counts["missing_sentence"] += 1
            continue
        sentence = sentences[0]
        with Image.open(image_path) as pil:
            width, height = pil.size
            image = image_transform(pil, image_size, train=False).unsqueeze(0).to(
                device=device, dtype=torch.bfloat16)
        encoded = tok.tok(sentence["sentence"], add_special_tokens=True,
                          return_offsets_mapping=True)
        raw_ids = encoded["input_ids"][:cfg.text_len]
        offsets = encoded["offset_mapping"]
        ids_t = torch.full((1, cfg.text_len), pad_id, dtype=torch.long)
        ids_t[0, :len(raw_ids)] = torch.tensor(raw_ids)
        ids_t = ids_t.to(device)
        valid = ids_t != pad_id
        boxes = []
        for chain_id, chain_boxes in anno["boxes"].items():
            for box in chain_boxes:
                patches = box_patch_indices(box, width, height, image_size, patch_size)
                if not patches:
                    counts["invalid_box"] += 1
                    continue
                boxes.append({"chain_id": str(chain_id), "box": box,
                              "patch_indices": sorted(set(patches)),
                              "area": (box[2] - box[0]) * (box[3] - box[1])})
        phrases = []
        for occurrence, phrase in enumerate(sentence["phrases"]):
            chain_id = str(phrase["phrase_id"])
            positive_indices = [i for i, box in enumerate(boxes)
                                if box["chain_id"] == chain_id]
            if not positive_indices:
                counts["skip_no_box_chain"] += 1
                continue
            positions = phrase_token_indices(
                sentence["sentence"], phrase["first_word_index"], phrase["phrase"],
                offsets, cfg.text_len)
            if not positions:
                counts["skip_token_span"] += 1
                continue
            positive_patches = sorted({p for i in positive_indices
                                       for p in boxes[i]["patch_indices"]})
            if not positive_patches:
                counts["skip_empty_patches"] += 1
                continue
            rng = random.Random(a.seed + 100000 * a.skip + 1000 * image_order + occurrence)
            wrong = choose_wrong_box(boxes, positive_indices, len(positive_patches))
            phrases.append({
                "phrase": phrase["phrase"], "chain_id": chain_id,
                "occurrence_index": occurrence,
                "token_positions": sorted(set(positions)),
                "positive_box_indices": positive_indices,
                "gt_patch_indices": positive_patches,
                "random_patch_indices": choose_random_patches(
                    grid * grid, len(positive_patches), rng),
                "wrong_box_index": wrong,
                "wrong_patch_indices": (boxes[wrong]["patch_indices"]
                                       if wrong is not None else None),
            })
            counts["phrases"] += 1
        with torch.no_grad(), maybe_autocast(device):
            zi, vi = model.image_online(image)
            clean_zt, clean_vt = model.text_online(ids_t, pad_id=pad_id)
            if a.query_mode == "allmask":
                masked = make_query_ids(ids_t, valid, [], mask_id, a.query_mode)
                q, qv = model.text_online(masked, pad_id=pad_id)
            else:
                q = qv = None
        items.append({
            "image_id": image_id, "image_order": image_order,
            "ids": ids_t, "valid": valid,
            "q": q.detach() if q is not None else None,
            "qv": qv,
            "zi": zi.detach(), "vi": vi,
            "clean_zt": clean_zt.detach(), "clean_vt": clean_vt,
            "boxes": boxes, "phrases": phrases,
        })
        counts["images"] += 1
        if phrases:
            counts["query_images"] += 1
        print("ENCODED", image_order, image_id, "phrases", len(phrases),
              "boxes", len(boxes), flush=True)

    if not items or not any(item["phrases"] for item in items):
        raise RuntimeError("no usable query phrases; refusing to write an empty success result")

    def reader_decoder_ce(query, source_z, source_valid, target_positions):
        """Per-token CE at target positions for one query and one source."""
        count = source_z.size(0)
        q = query["q"].expand(count, -1, -1)
        qv = query["qv"].expand(count, -1)
        with torch.no_grad(), maybe_autocast(device):
            read = model.txt_from_img(q, source_z, q_valid=qv,
                                      source_valid=source_valid)
        decoder_input = read.float() if a.decoder_dtype == "fp32" else read
        with torch.no_grad():
            if a.decoder_dtype == "bf16":
                with maybe_autocast(device):
                    hidden = model.text_decoder(
                        decoder_input, return_logits=False, valid=query["valid"])
                    logits = model.text_decoder.head(hidden).float()
            else:
                hidden = model.text_decoder(
                    decoder_input, return_logits=False, valid=query["valid"])
                logits = model.text_decoder.head(hidden).float()
        positions = target_positions.to(device)
        selected = logits[:, positions, :]
        labels = query["ids"][0, positions].unsqueeze(0).expand(count, -1)
        ce = F.cross_entropy(selected.reshape(-1, selected.size(-1)),
                             labels.reshape(-1), reduction="none")
        return ce.reshape(count, len(positions)).float().cpu()

    records = []
    source_ids = [item["image_id"] for item in items]
    for query_index, query in enumerate(items):
        if not query["phrases"]:
            continue
        union_positions = sorted({p for phrase in query["phrases"]
                                  for p in phrase["token_positions"]})
        target_positions = torch.tensor(union_positions, dtype=torch.long)
        position_column = {p: k for k, p in enumerate(union_positions)}
        clean = []
        if a.query_mode == "allmask":
            for start in range(0, len(items), a.candidate_batch):
                batch = items[start:start + a.candidate_batch]
                zb = torch.cat([item["zi"] for item in batch], dim=0)
                vb = torch.cat([item["vi"] for item in batch], dim=0)
                ce = reader_decoder_ce(query, zb, vb, target_positions)
                clean.extend(list(ce))
            if len(clean) != len(items):
                raise RuntimeError("candidate CE count mismatch")
            text_oracle_union_ce = reader_decoder_ce(
                query, query["clean_zt"], query["clean_vt"], target_positions)[0]
        else:
            text_oracle_union_ce = None
        for phrase in query["phrases"]:
            # Conditions are phrase-specific because GT/random/wrong patch sets
            # and target spans differ.  Recompute only the single own source.
            positions = phrase["token_positions"]
            if a.query_mode == "phrase_masked":
                masked_ids = make_query_ids(
                    query["ids"], query["valid"], positions, mask_id, a.query_mode)
                with torch.no_grad(), maybe_autocast(device):
                    q, qv = model.text_online(masked_ids, pad_id=pad_id)
                phrase_query = dict(query, q=q.detach(), qv=qv)
                phrase_union_positions = torch.tensor(positions, dtype=torch.long)
                phrase_column = {p: k for k, p in enumerate(positions)}
                phrase_clean = []
                for start in range(0, len(items), a.candidate_batch):
                    batch = items[start:start + a.candidate_batch]
                    zb = torch.cat([item["zi"] for item in batch], dim=0)
                    vb = torch.cat([item["vi"] for item in batch], dim=0)
                    ce = reader_decoder_ce(
                        phrase_query, zb, vb, phrase_union_positions)
                    phrase_clean.extend(list(ce))
                phrase_text_oracle_ce = reader_decoder_ce(
                    phrase_query, query["clean_zt"], query["clean_vt"],
                    phrase_union_positions)[0]
                columns = list(range(len(positions)))
                candidate_ce = phrase_clean
                text_oracle_ce = phrase_text_oracle_ce
            else:
                phrase_query = query
                columns = [position_column[p] for p in positions]
                candidate_ce = clean
                text_oracle_ce = text_oracle_union_ce
            other_ces = []
            for j, token_ce in enumerate(candidate_ce):
                if j == query_index:
                    other_ces.append(None)
                else:
                    other_ces.append(float(token_ce[columns].mean()))
            other_values = [x for j, x in enumerate(other_ces) if j != query_index]
            if not other_values:
                raise RuntimeError("oracle requires at least two source images")
            other_mean = statistics.fmean(other_values)
            condition_ce = {"full": float(candidate_ce[query_index][columns].mean())}
            patch_sets = {
                "gt": phrase["gt_patch_indices"],
                "random_patches": phrase["random_patch_indices"],
                "wrong_box": phrase["wrong_patch_indices"],
            }
            available = [(name, patches) for name, patches in patch_sets.items()
                          if patches is not None]
            for name, patches in patch_sets.items():
                if patches is None:
                    condition_ce[name] = None
            if available:
                # Different patch counts are padded with explicit invalid keys;
                # each row keeps only its own selected patch tokens.
                max_len = max(len(patches) for _name, patches in available)
                zs, vs = [], []
                for _name, patches in available:
                    selected = query["zi"][0, patches]
                    pad = selected.new_zeros(max_len - selected.size(0), selected.size(-1))
                    zs.append(torch.cat([selected, pad], dim=0))
                    vs.append(torch.arange(max_len, device=device) < len(patches))
                ce_batch = reader_decoder_ce(
                    phrase_query, torch.stack(zs), torch.stack(vs),
                    torch.tensor(positions, dtype=torch.long))
                for (name, _patches), token_ce in zip(available, ce_batch):
                    # This call scores exactly this phrase's positions.
                    condition_ce[name] = float(token_ce.mean())
            condition_ce["text_oracle"] = float(
                text_oracle_ce.mean() if a.query_mode == "phrase_masked"
                else text_oracle_ce[columns].mean())
            full_diff = abs(
                condition_ce["full"]
                - float(candidate_ce[query_index][columns].mean()))
            if full_diff > 1e-5:
                raise RuntimeError(f"own full CE mismatch: {full_diff}")
            conditions = {}
            for name, own_ce in condition_ce.items():
                if own_ce is None:
                    conditions[name] = None
                    continue
                rank0 = rank_from_other_ce(own_ce, other_values)
                conditions[name] = {
                    "own_ce": own_ce, "other_minus_own": other_mean - own_ce,
                    "rank_zero_best": rank0, "top1": rank0 == 0,
                    "top3": rank0 < 3, "top5": rank0 < 5,
                    "own_delta_vs_full": own_ce - condition_ce["full"],
                    "margin_delta_vs_full": (other_mean - own_ce) - (
                        other_mean - condition_ce["full"]),
                }
            records.append({
                "image_id": query["image_id"], "query_index": query_index,
                "phrase": phrase["phrase"], "chain_id": phrase["chain_id"],
                "occurrence_index": phrase["occurrence_index"],
                "token_positions": positions, "target_tokens": len(positions),
                "query_mode": a.query_mode,
                "masked_positions": (list(positions)
                                     if a.query_mode == "phrase_masked" else None),
                "visible_nonphrase_positions": (
                    int(query["valid"].sum()) - len(positions)
                    if a.query_mode == "phrase_masked" else None),
                "gt_patch_count": len(phrase["gt_patch_indices"]),
                "wrong_box_index": phrase["wrong_box_index"],
                "other_ce": other_ces, "other_ce_mean": other_mean,
                "conditions": conditions,
            })
            counts["records"] += 1
        print("QUERY", query_index, query["image_id"], "records", len(records), flush=True)

    condition_names = ["full", "gt", "random_patches", "wrong_box", "text_oracle"]
    summary = {}
    for name in condition_names:
        subset = [r for r in records if r["conditions"].get(name) is not None]
        if not subset:
            summary[name] = {"n": 0}
            continue
        cond = lambda r: r["conditions"][name]  # noqa: E731
        summary[name] = {
            "n": len(subset), "images": len({r["image_id"] for r in subset}),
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
            "own_delta_ci95_vs_full": bootstrap_image_ci(
                subset, lambda r: cond(r)["own_delta_vs_full"]),
            "margin_delta_ci95_vs_full": bootstrap_image_ci(
                subset, lambda r: cond(r)["margin_delta_vs_full"]),
            "rank_improved_count_vs_full": sum(
                cond(r)["rank_zero_best"] < r["conditions"]["full"]["rank_zero_best"]
                for r in subset),
        }
    paired_controls = {}
    control_pairs = [("random_patches", "gt"), ("wrong_box", "gt")]
    for control, target in control_pairs:
        subset = [r for r in records if r["conditions"].get(control) is not None
                  and r["conditions"].get(target) is not None]
        if not subset:
            continue
        paired_controls[control] = {
            "n": len(subset),
            "target_condition": target,
            "gt_own_minus_control_mean": statistics.fmean(
                r["conditions"][target]["own_ce"] - r["conditions"][control]["own_ce"]
                for r in subset),
            "gt_margin_minus_control_mean": statistics.fmean(
                r["conditions"][target]["other_minus_own"]
                - r["conditions"][control]["other_minus_own"] for r in subset),
            "gt_own_minus_control_ci95": bootstrap_image_ci(
                subset, lambda r: r["conditions"][target]["own_ce"]
                - r["conditions"][control]["own_ce"]),
            "gt_margin_minus_control_ci95": bootstrap_image_ci(
                subset, lambda r: r["conditions"][target]["other_minus_own"]
                - r["conditions"][control]["other_minus_own"]),
        }

    output = {
        "schema": ("c157_phrase_masked_box_oracle_v1"
                   if a.query_mode == "phrase_masked"
                   else "c154_phrase_box_oracle_v1"),
        "ckpt": str(Path(a.ckpt).resolve()), "step": None,
        "entities_root": str(root), "skip": a.skip, "requested_images": a.images,
        "seed": a.seed, "decoder_dtype": a.decoder_dtype,
        "query_mode": a.query_mode,
        "image_size": image_size, "patch_size": patch_size, "grid": grid,
        "source_image_ids": source_ids, "counts": dict(counts),
        "summary": summary, "paired_gt_controls": paired_controls,
        "records": records,
        "boundary": (
            ("Phrase-only-mask query: exactly the current phrase subword span is "
             "masked; other valid text remains visible. "
             if a.query_mode == "phrase_masked" else
             "All-mask query: every valid text position is masked. ") +
            "Phrase-target CE over fixed official val sources. Only own "
            "source is intervened; other candidates stay full, so ranks are not "
            "unified retrieval. GT boxes are oracle and unavailable at inference. "
            "Random/wrong controls match selected patch count but not object area, "
            "semantics or difficulty. Other candidates are not audited hard "
            "negatives. Text oracle contains the answer. Image-cluster bootstrap "
            "uses image_id means and 4000 resamples over this fixed window; no "
            "independent seed, training benefit, grounding or generalization claim."),
    }
    # load_checkpoint does not return the blob step; read it lazily only for audit.
    try:
        blob = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        output["step"] = blob.get("step")
        del blob
    except Exception as exc:  # metadata only; do not invalidate real measurements
        output["step_error"] = str(exc)[:200]
    Path(a.output).write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print("WROTE", a.output, "records", len(records), flush=True)


if __name__ == "__main__":
    main()
