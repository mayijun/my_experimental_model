#!/usr/bin/env python3
"""C175 G0: same-image query->region ranking and score/CE coupling.

Frozen C66-like checkpoints, Flickr30k Entities official validation.  Every
annotated box is a candidate; boxes from the current chain are positives and
other-chain boxes with positive pixel overlap against any positive box are
excluded from the negative set.  Candidate CE uses ONE mean student-Z token,
so candidate token count cannot explain the ranking.

Two query protocols differ only at the current phrase span:
- clean: the original clean caption (answer is visible; positive control);
- masked: only the current phrase span is [MASK], other caption tokens remain.

Primary pre-registered score is multi-head Q/K cosine from the existing
``txt_from_img`` reader.  Q/K dot, raw Z cosine, area, center proximity and
patch count are secondary/confounding scores.  No training, no M-bar updates,
no checkpoint output.  Rank chance is the exact random-best-positive-rank
distribution for each phrase's (K,P), not a constant 1/K when P>1.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import image_transform  # noqa: E402
from dev.probe_phrase_box_oracle import (  # noqa: E402
    bootstrap_image_ci,
    make_query_ids,
)
from dev.probe_region_layer_info import phrase_target_labels  # noqa: E402
from dev.probe_region_phrase import (  # noqa: E402
    box_patch_indices,
    phrase_token_indices,
    read_annotations,
    read_sentences_official,
)
from inference.run import load_checkpoint  # noqa: E402
from training.losses import maybe_autocast  # noqa: E402

QUERY_MODES = ("clean", "masked")
SCORE_NAMES = ("qk_cos", "qk_dot", "cos_raw", "area", "neg_center", "neg_patch_count")
MATCH_AREA_RATIO = 2.0
MATCH_CENTER_DISTANCE = 0.25


def intersection_area(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1]))


def center_distance(box, reference, width, height):
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    cx = 0.5 * (box[0] + box[2])
    cy = 0.5 * (box[1] + box[3])
    rx = 0.5 * (reference[0] + reference[2])
    ry = 0.5 * (reference[1] + reference[3])
    return math.hypot(cx - rx, cy - ry) / math.hypot(width, height)


def eligible_candidates(boxes, positive_indices):
    """Return (positives+nonoverlap negatives, overlap-excluded indices)."""
    positive = set(positive_indices)
    if not positive or not positive.issubset(range(len(boxes))):
        raise ValueError("invalid positive box indices")
    positive_boxes = [boxes[i]["box"] for i in sorted(positive)]
    selected, excluded = [], []
    for i, box in enumerate(boxes):
        if i in positive:
            selected.append(i)
        elif any(intersection_area(box["box"], p) > 0.0 for p in positive_boxes):
            excluded.append(i)
        else:
            selected.append(i)
    return selected, excluded


def image_center_distance(box, width, height):
    """Normalized distance from the box center to the IMAGE center."""
    return center_distance(box, (width / 2, height / 2, width / 2, height / 2),
                           width, height)


def choose_control(candidate_indices, boxes, reference, *, matched=False):
    """Deterministic negative: closest log-area, then center, then box id."""
    ref_box = boxes[reference]["box"]
    ref_area = max(float(boxes[reference]["area"]), 1.0)
    width = boxes[reference].get("image_width")
    height = boxes[reference].get("image_height")
    choices = []
    for i in candidate_indices:
        if i == reference or boxes[i]["chain_id"] == boxes[reference]["chain_id"]:
            continue
        area = max(float(boxes[i]["area"]), 1.0)
        dist = center_distance(boxes[i]["box"], ref_box, width, height)
        # Matching uses distance to the GT reference, not image center.
        ratio = area / ref_area
        if matched and not (1.0 / MATCH_AREA_RATIO <= ratio <= MATCH_AREA_RATIO):
            continue
        if matched and dist > MATCH_CENTER_DISTANCE:
            continue
        choices.append((abs(math.log(ratio)), dist, i))
    return min(choices)[2] if choices else None


def rank_data(values):
    """Average ranks, one-based, for ties."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = 0.5 * (start + end - 1) + 1.0
        for j in range(start, end):
            ranks[order[j]] = rank
        start = end
    return ranks


def pearson(xs, ys):
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    xx = sum((x - mx) ** 2 for x in xs)
    yy = sum((y - my) ** 2 for y in ys)
    if xx <= 1e-15 or yy <= 1e-15:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(xx * yy)


def spearman(scores, utilities):
    if len(scores) < 3:
        return None
    return pearson(rank_data(scores), rank_data(utilities))


def partial_rank_spearman(scores, utilities, covariates):
    """Rank association after OLS-adjusting for log area/center/patch count.

    ``covariates`` is K x C (one row per candidate).  This is descriptive
    fixed-phrase residualization, not a causal estimate or an out-of-sample model.
    """
    if (len(scores) < 6 or len(covariates) != len(scores) or not covariates
            or any(len(row) != len(covariates[0]) for row in covariates)):
        return None
    ranks = torch.tensor([rank_data(scores), rank_data(utilities)], dtype=torch.float64).t()
    cov = [rank_data(list(values)) for values in zip(*covariates)]
    x = torch.tensor([[1.0] + [cov[c][j] for c in range(len(cov))]
                      for j in range(len(scores))], dtype=torch.float64)
    if int(torch.linalg.matrix_rank(x).item()) < x.size(1):
        return None
    residual = []
    for col in range(2):
        y = ranks[:, col]
        beta = torch.linalg.lstsq(x, y.unsqueeze(1)).solution
        residual.append((y - (x @ beta).squeeze(1)).tolist())
    return pearson(residual[0], residual[1])


def best_rank(scores, positive):
    """Strictly higher scores beat a candidate; ties do not."""
    ranks = []
    for i, is_positive in enumerate(positive):
        if is_positive:
            ranks.append(1 + sum(scores[j] > scores[i] for j in range(len(scores)) if j != i))
    if not ranks:
        raise ValueError("at least one positive required")
    return min(ranks)


def exact_chance_best_rank(k, p):
    """Exact random-order distribution of the best positive's 1-based rank."""
    if not (1 <= p <= k):
        raise ValueError("need 1 <= p <= k")
    denominator = math.comb(k, p)
    values = []
    for r in range(1, k - p + 2):
        probability = math.comb(k - r, p - 1) / denominator
        values.append((r, probability))
    total = sum(probability for _r, probability in values)
    if abs(total - 1.0) > 1e-9:
        raise RuntimeError("invalid exact rank distribution")
    return {
        "top1": values[0][1],
        "mrr": sum(probability / r for r, probability in values),
        "mean_rank": sum(probability * r for r, probability in values),
    }


def rank_summary(scores, positive):
    rank = best_rank(scores, positive)
    return {"best_rank": rank, "top1": float(rank == 1),
            "top5": float(rank <= 5), "reciprocal_rank": 1.0 / rank}


def qk_scores(reader, query, positions, region_z):
    """Mean over phrase positions and heads of Q/K cosine or scaled dot."""
    if not hasattr(reader, "qkv") or not hasattr(reader, "dim"):
        raise ValueError("G0 requires CrossModalReader with qkv/dim")
    q = query
    adapter = getattr(reader, "q_adapter", None)
    if adapter is not None:
        q = adapter(q)
    dim = reader.dim
    heads = reader.heads
    head_dim = dim // heads
    if head_dim * heads != dim:
        raise ValueError("reader dim is not divisible by heads")
    q = F.linear(q, reader.qkv.weight[:dim], reader.qkv.bias[:dim])
    q = q.view(1, q.size(1), heads, head_dim)[0, positions]
    region_z = region_z.to(dtype=q.dtype)
    k = F.linear(region_z, reader.qkv.weight[dim:2 * dim],
                 reader.qkv.bias[dim:2 * dim])
    k = k.view(len(region_z), heads, head_dim)
    cos = F.cosine_similarity(q[:, None, :, :], k[None, :, :, :], dim=-1)
    dot = torch.einsum("phd,khd->pkh", q, k) / math.sqrt(head_dim)
    return (cos.mean(dim=(0, 2)).float().cpu().tolist(),
            dot.mean(dim=(0, 2)).float().cpu().tolist())


def image_cluster_bootstrap(rows, value_fn):
    return bootstrap_image_ci(rows, value_fn, seed=7900, samples=4000)


def _mean(values):
    values = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    return statistics.fmean(values) if values else None


def _row_metrics(record, mode):
    candidates = record["candidates"]
    query = record["queries"][mode]
    positive = [bool(c["positive"]) for c in candidates]
    pos_indices = [i for i, p in enumerate(positive) if p]
    neg_indices = [i for i, p in enumerate(positive) if not p]
    ces = query["ce"]
    out = {"n_candidates": len(candidates), "n_positive": len(pos_indices)}
    chance = exact_chance_best_rank(len(candidates), len(pos_indices))
    out["chance_top1"] = chance["top1"]
    out["chance_mrr"] = chance["mrr"]
    out["chance_mean_rank"] = chance["mean_rank"]
    for name in SCORE_NAMES:
        scores = []
        for i, c in enumerate(candidates):
            if name == "area":
                scores.append(c["area"])
            elif name == "neg_center":
                scores.append(-c["center_distance"])
            elif name == "neg_patch_count":
                scores.append(-c["patch_count"])
            else:
                scores.append(query[name][i])
        summary = rank_summary(scores, positive)
        out[f"{name}_top1"] = summary["top1"]
        out[f"{name}_mrr"] = summary["reciprocal_rank"]
        out[f"{name}_mean_rank"] = summary["best_rank"]
        out[f"{name}_excess_mrr"] = summary["reciprocal_rank"] - chance["mrr"]
        out[f"{name}_spearman"] = spearman(scores, [-x for x in ces])
        covariates = [[math.log1p(c["area"]), c["center_distance"], c["patch_count"]]
                      for c in candidates]
        out[f"{name}_adjusted_spearman"] = partial_rank_spearman(
            scores, [-x for x in ces], covariates)
    ce_rank = rank_summary([-x for x in ces], positive)
    out["ce_top1"] = ce_rank["top1"]
    out["ce_mrr"] = ce_rank["reciprocal_rank"]
    pos_ce = statistics.fmean(ces[i] for i in pos_indices)
    neg_ce = statistics.fmean(ces[i] for i in neg_indices)
    out["ce_pos_mean"] = pos_ce
    out["ce_neg_mean"] = neg_ce
    out["ce_all_pos_minus_neg"] = pos_ce - neg_ce
    ref = record["reference_positive"]
    control = record["area_control"]
    out["ce_pair_diff"] = ces[ref] - ces[control]
    out["qk_pair_correct"] = float(query["qk_cos"][ref] > query["qk_cos"][control])
    matched = record["matched_control"]
    if matched is not None:
        out["ce_matched_pair_diff"] = ces[ref] - ces[matched]
        matched_indices = [ref] + [i for i in neg_indices
                                   if _is_matched(record, i)]
        matched_scores = [query["qk_cos"][i] for i in matched_indices]
        matched_positive = [i == ref for i in matched_indices]
        matched_rank = rank_summary(matched_scores, matched_positive)
        matched_chance = exact_chance_best_rank(len(matched_indices), 1)
        out["matched_qk_mrr"] = matched_rank["reciprocal_rank"]
        out["matched_qk_top1"] = matched_rank["top1"]
        out["matched_qk_excess_mrr"] = (matched_rank["reciprocal_rank"]
                                         - matched_chance["mrr"])
        out["matched_chance_mrr"] = matched_chance["mrr"]
        out["matched_n_candidates"] = len(matched_indices)
    repeat = query.get("repeat")
    if repeat is not None:
        original_pair = ces[ref] - ces[control]
        repeat_pair = repeat["ce"][0] - repeat["ce"][1]
        out["repeat_pair_error"] = repeat_pair - original_pair
        out["repeat_abs_pair_error"] = abs(out["repeat_pair_error"])
        out["repeat_abs_ce_error_ref"] = abs(repeat["ce"][0] - ces[ref])
    return out


def _is_matched(record, index):
    c = record["candidates"][index]
    ref = record["candidates"][record["reference_positive"]]
    ratio = max(c["area"], 1.0) / max(ref["area"], 1.0)
    return (1.0 / MATCH_AREA_RATIO <= ratio <= MATCH_AREA_RATIO
            and c["distance_to_reference"] <= MATCH_CENTER_DISTANCE)


PRIMARY = {
    "rank": "qk_cos_excess_mrr",
    "coupling": "qk_cos_spearman",
    "ce_pair": "ce_pair_diff",
    "ce_all": "ce_all_pos_minus_neg",
    "matched_ce": "ce_matched_pair_diff",
    "adjusted": "qk_cos_adjusted_spearman",
}


def summarize_window(records, mode):
    rows = []
    for record in records:
        row = {"image_id": record["cluster_id"], "window": record["window"]}
        row.update(_row_metrics(record, mode))
        rows.append(row)
    result = {"n": len(rows), "metrics": {}}
    keys = sorted({key for row in rows for key in row
                   if key not in ("image_id", "window")})
    for key in keys:
        values = [row.get(key) for row in rows]
        mean = _mean(values)
        ci = image_cluster_bootstrap(rows, lambda r: r.get(key))
        result["metrics"][key] = {"mean": mean, "ci95": ci,
                                  "n_nonnull": sum(v is not None for v in values)}
    return result


def summarize_combined(all_records, mode):
    rows = []
    for record in all_records:
        row = {"image_id": record["cluster_id"], "window": record["window"]}
        row.update(_row_metrics(record, mode))
        rows.append(row)
    out = {"n": len(rows), "metrics": {}, "leave_one_image_out": {}}
    for key in ("qk_cos_excess_mrr", "qk_cos_spearman", "ce_pair_diff",
                "ce_all_pos_minus_neg", "ce_matched_pair_diff",
                "qk_cos_adjusted_spearman", "matched_qk_mrr"):
        out["metrics"][key] = {
            "mean": _mean([r.get(key) for r in rows]),
            "ci95": image_cluster_bootstrap(rows, lambda r: r.get(key)),
        }
        clusters = sorted({r["image_id"] for r in rows})
        estimates = {}
        for cluster in clusters:
            estimates[cluster] = _mean([r.get(key) for r in rows if r["image_id"] != cluster])
        finite = {k: v for k, v in estimates.items() if v is not None}
        if finite:
            out["leave_one_image_out"][key] = {
                "min": min(finite.values()), "max": max(finite.values()),
                "min_cluster": min(finite, key=finite.get),
                "max_cluster": max(finite, key=finite.get),
                "n_clusters": len(finite),
            }
    errors = [r.get("repeat_abs_pair_error") for r in rows]
    errors = [x for x in errors if x is not None]
    if errors:
        ordered = sorted(errors)
        out["repeat_noise"] = {
            "n": len(errors), "median_abs_pair_error": statistics.median(errors),
            "p95_abs_pair_error": ordered[int(0.95 * (len(ordered) - 1))],
            "max_abs_pair_error": max(errors),
        }
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("entities_root")
    ap.add_argument("images_root")
    ap.add_argument("--eval-images", type=int, default=32)
    ap.add_argument("--eval-skips", default="0,32")
    ap.add_argument("--limit-images", type=int, default=0)
    ap.add_argument("--seed", type=int, default=123,
                    help="recorded protocol seed; candidate selection is deterministic")
    ap.add_argument("--output", required=True)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    if args.eval_images < 2:
        raise SystemExit("eval-images must be >=2")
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
        raise ValueError("patch grid does not match cfg.n_patches")
    root = Path(args.entities_root)
    counts = Counter()

    def ce_at(q, qv, source_z, valid, positions, labels):
        with torch.no_grad(), maybe_autocast(device):
            read = model.txt_from_img(q, source_z, q_valid=qv, source_valid=valid)
        with torch.no_grad():
            hidden = model.text_decoder(read.float(), return_logits=False, valid=qv)
            logits = model.text_decoder.head(hidden[:, positions, :]).float()
        ce = F.cross_entropy(logits[0], labels, reduction="none")
        return float(ce.mean())

    windows = {}
    for skip in [int(x) for x in args.eval_skips.split(",") if x.strip()]:
        ids = [x.strip() for x in (root / "val.txt").read_text().splitlines() if x.strip()]
        image_ids = ids[skip:skip + args.eval_images]
        if args.limit_images > 0:
            image_ids = image_ids[:args.limit_images]
        records = []
        for image_order, image_id in enumerate(image_ids):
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
            clean_ids = torch.full((1, cfg.text_len), pad_id, dtype=torch.long,
                                   device=device)
            clean_ids[0, :len(raw_ids)] = torch.tensor(raw_ids, device=device)
            valid_text = clean_ids != pad_id
            with torch.no_grad(), maybe_autocast(device):
                image_z, _ = model.image_online(image)
                image_z_repeat, _ = model.image_online(image)
                clean_q, clean_qv = model.text_online(clean_ids, pad_id=pad_id)
                clean_q_repeat, _ = model.text_online(clean_ids, pad_id=pad_id)
            z = image_z[0].detach().float().cpu()
            z_repeat = image_z_repeat[0].detach().float().cpu()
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
                negatives = [i for i in selected if i not in set(positives)]
                if not negatives:
                    counts["skip_no_nonoverlap_negative"] += 1
                    continue
                reference = min(positives, key=lambda i: (-boxes[i]["area"], i))
                control = choose_control(selected, boxes, reference)
                matched = choose_control(selected, boxes, reference, matched=True)
                if control is None or control in positives:
                    raise RuntimeError("G0 requires one deterministic nonpositive control")
                candidate_positions = selected
                if (len(set(candidate_positions)) != len(candidate_positions)
                        or not set(positives).issubset(candidate_positions)
                        or control not in candidate_positions):
                    raise RuntimeError("candidate domain/index inconsistency")
                candidate_records = []
                for i in candidate_positions:
                    b = boxes[i]
                    candidate_records.append({
                        "box_index": i, "chain_id": b["chain_id"],
                        "positive": i in set(positives), "area": b["area"],
                        "patch_count": len(b["patch_indices"]),
                        "center_distance": image_center_distance(b["box"], width, height),
                        "distance_to_reference": center_distance(
                            b["box"], boxes[reference]["box"], width, height),
                        "box": b["box"],
                    })
                # Indices in the phrase candidate arrays, not original box IDs.
                ref_pos = candidate_positions.index(reference)
                control_pos = candidate_positions.index(control)
                matched_pos = candidate_positions.index(matched) if matched is not None else None
                masked_ids = make_query_ids(clean_ids, valid_text, positions, mask_id,
                                            "phrase_masked")
                labels = phrase_target_labels(clean_ids, masked_ids, positions, mask_id)
                position_tensor = torch.as_tensor(positions, device=device)
                query_data = {}
                for mode in QUERY_MODES:
                    if mode == "clean":
                        ids = clean_ids
                        q, qv = clean_q, clean_qv
                        q_repeat = clean_q_repeat
                    else:
                        ids = masked_ids
                        qv = ids != pad_id
                        with torch.no_grad(), maybe_autocast(device):
                            q, _ = model.text_online(ids, pad_id=pad_id)
                            q_repeat, _ = model.text_online(ids, pad_id=pad_id)
                    q = q.detach()
                    q_repeat = q_repeat.detach()
                    region_means = torch.stack([
                        z[boxes[i]["patch_indices"]].mean(0) for i in candidate_positions
                    ])
                    with torch.no_grad(), maybe_autocast(device):
                        qk_cos, qk_dot = qk_scores(model.txt_from_img, q, positions,
                                                   region_means.to(device))
                    raw_cos = F.cosine_similarity(
                        q[0, positions].mean(0).float().unsqueeze(0).cpu(),
                        region_means.float(), dim=1).tolist()
                    ces = []
                    for i in candidate_positions:
                        region = z[boxes[i]["patch_indices"]].mean(0).reshape(1, 1, -1)
                        source_valid = torch.ones(1, 1, dtype=torch.bool, device=device)
                        ces.append(ce_at(q, qv, region.to(device), source_valid,
                                         position_tensor, labels))
                    full_z = z.unsqueeze(0).to(device)
                    full_valid = torch.ones(1, grid * grid, dtype=torch.bool, device=device)
                    full_token_ce = ce_at(q, qv, full_z, full_valid,
                                          position_tensor, labels)
                    repeat_ce = []
                    for original_index in (control, reference):
                        zr = z_repeat[boxes[original_index]["patch_indices"]].mean(0)
                        zr = zr.reshape(1, 1, -1).to(device)
                        repeat_ce.append(ce_at(q_repeat, qv, zr, None,
                                               position_tensor, labels))
                    # repeat order is [control, reference], analysis wants [ref, control].
                    if not (len(qk_cos) == len(qk_dot) == len(raw_cos) == len(ces)
                            == len(candidate_positions)):
                        raise RuntimeError(f"score/CE length mismatch for {image_id}")
                    if not all(math.isfinite(x) for x in ces + qk_cos + qk_dot):
                        raise RuntimeError(f"nonfinite score/CE for {image_id}")
                    query_data[mode] = {
                        "qk_cos": qk_cos, "qk_dot": qk_dot, "cos_raw": raw_cos,
                        "ce": ces, "full_token_ce": full_token_ce,
                        "repeat": {"ce": [repeat_ce[1], repeat_ce[0]],
                                   "original_box_ids": [reference, control]},
                    }
                record = {
                    "image_id": image_id, "cluster_id": f"{skip}:{image_id}",
                    "window": skip, "image_order": image_order,
                    "phrase": phrase["phrase"], "chain_id": chain_id,
                    "occurrence_index": occurrence, "token_positions": positions,
                    "candidates": candidate_records,
                    "reference_positive": ref_pos, "area_control": control_pos,
                    "matched_control": matched_pos,
                    "overlap_excluded_box_count": len(overlap_excluded),
                    "queries": query_data,
                }
                records.append(record)
                counts["phrases"] += 1
            counts["images"] += 1
            print("COLLECT", skip, image_id, "boxes", len(boxes),
                  "records", len(records), flush=True)
        if not records:
            raise RuntimeError(f"no usable G0 phrases for skip{skip}")
        windows[str(skip)] = {"records": records,
                              "summary": {mode: summarize_window(records, mode)
                                          for mode in QUERY_MODES}}
        print("WINDOW_DONE", skip, len(records), flush=True)
    combined = {mode: summarize_combined(
        [r for w in windows.values() for r in w["records"]], mode)
        for mode in QUERY_MODES}
    output = {
        "schema": "c175_query_region_g0_v1", "ckpt": str(Path(args.ckpt).resolve()),
        "step": step, "seed": args.seed, "image_size": image_size,
        "patch_size": patch_size, "counts": dict(counts),
        "protocol": {
            "candidate_unit": "one annotated box; all chain boxes are positive",
            "negative_filter": "exclude other-chain boxes with positive-area overlap "
                               "with any positive box",
            "ce_source": "one mean final student-Z token per box; B=1; decoder fp32",
            "queries": "clean full caption vs only current phrase span masked; "
                       "CE labels always clean IDs and phrase positions",
            "primary_score": "qk_cos: mean over phrase positions and heads of "
                             "existing reader Q/K cosine",
            "matched_control": f"area ratio in [{1/MATCH_AREA_RATIO:g},"
                               f"{MATCH_AREA_RATIO:g}] and distance to the GT "
                               f"reference <= {MATCH_CENTER_DISTANCE:g} image diagonals; "
                               "center_distance in covariates means distance to IMAGE center",
            "bootstrap": "4000 image-cluster resamples separately for each window; "
                         "combined rows resampled by window:image cluster",
            "chance": "exact random ordering best-positive rank distribution",
            "repeat": "second image/text encode and B=1 CE at reference and area control; "
                      "repeat pair error compares (CE_pos-CE_neg) directly",
        },
        "windows": windows, "combined": combined,
        "boundary": "Annotated other-chain nonoverlap boxes are candidate negatives, "
                    "not exhaustively verified semantic negatives. Coarse area/center "
                    "matching and rank residualization do not remove all confounds. "
                    "One checkpoint, two adjacent val windows, own-candidate CE only; "
                    "no training benefit, mutual information, causal grounding or "
                    "full-sequence attention claim.",
    }
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print("WROTE", args.output, flush=True)


if __name__ == "__main__":
    main()
