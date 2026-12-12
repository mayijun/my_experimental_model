#!/usr/bin/env python
"""Evaluate an image->caption ridge against five captions per image.

The map is fitted only on caption0 of the train rows and selected on val,
matching C228.  Holdout image predictions can then be scored against all
captions of all gallery images.  No test caption is used for fitting.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.information_probe import LinearRidgeProbe
from dev.common.retrieval_geometry import deterministic_split, retrieval_metrics
from dev.probe_reader_source_information import load_feature_archive


def evaluate_gallery(pred, teacher_caps, query_global_rows, image_rows,
                     caption_index, center):
    """Return caption-level and image-group metrics for arbitrary query rows."""
    pred = pred.double()
    caps = teacher_caps.double()
    # Retrieval uses train-centered coordinates; no holdout mean is estimated.
    p = pred - center
    t = caps - center
    scores = p @ t.t()
    q = scores.size(0)
    group_ids = torch.as_tensor(image_rows, dtype=torch.long)
    cap_ids = torch.as_tensor(caption_index, dtype=torch.long)
    query_global_rows = torch.as_tensor(query_global_rows, dtype=torch.long)
    own_mask = group_ids.unsqueeze(0) == query_global_rows.unsqueeze(1)
    own0 = own_mask & (cap_ids == 0).unsqueeze(0)

    # Exact first-caption rank among all 5N captions (worst ties).
    own0_score = (scores * own0).sum(1)
    exact_rank = (scores >= own0_score[:, None]).sum(1)
    # Any same-image caption: best score among the five positives.
    masked = scores.masked_fill(~own_mask, -torch.inf)
    best_own, best_pos = masked.max(1)
    any_rank = (scores >= best_own[:, None]).sum(1)
    # Image-group score = max over its five captions.
    n_images = int(group_ids.max().item()) + 1
    group_scores = torch.full((q, n_images), -torch.inf, dtype=scores.dtype)
    for image_id in range(n_images):
        cols = (group_ids == image_id).nonzero(as_tuple=True)[0]
        group_scores[:, image_id] = scores[:, cols].max(1).values
    own_group_score = group_scores.gather(
        1, query_global_rows.view(-1, 1)).squeeze(1)
    group_rank = (group_scores >= own_group_score[:, None]).sum(1)

    def summarize(rank, prefix):
        rank = rank.double()
        return {
            f"{prefix}_top1": float((rank == 1).float().mean()),
            f"{prefix}_mrr": float((1.0 / rank).mean()),
            f"{prefix}_mean_rank": float(rank.mean()),
            f"{prefix}_top5": float((rank <= 5).float().mean()),
            "ranks": [int(x) for x in rank.tolist()],
        }

    per_caption = {}
    for c in range(5):
        rows = (cap_ids == c)
        # For caption c, only that caption of each image is a candidate.
        sub_scores = scores[:, rows]
        sub_groups = group_ids[rows]
        own = sub_scores.gather(1, query_global_rows.view(-1, 1)).squeeze(1)
        rank = (sub_scores >= own[:, None]).sum(1)
        per_caption[str(c)] = summarize(rank, f"caption{c}")

    return {
        "n_queries": q,
        "n_captions": scores.size(1),
        "n_images": n_images,
        "exact_caption0": summarize(exact_rank, "exact0"),
        "any_same_image": summarize(any_rank, "any"),
        "image_group": summarize(group_rank, "group"),
        "per_caption_gallery": per_caption,
        "own_minus_other_caption_score": [
            float(scores[i][own_mask[i]].mean() -
                  scores[i][~own_mask[i]].mean()) for i in range(q)],
        "best_positive_caption_index": [
            int(cap_ids[best_pos[i]]) for i in range(q)],
        "scores": scores,
        "query_global_rows": query_global_rows.tolist(),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--student-npz", required=True)
    p.add_argument("--gallery-npz", required=True,
                   help="C207-style gallery with image_row/caption_index/caption")
    p.add_argument("--teacher-captions-npz", required=True,
                   help="row-aligned no-mask teacher_text for gallery rows")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--lambdas", default="0.01,0.1,1,10,100,1000")
    p.add_argument("--source", default="image_source")
    args = p.parse_args(argv)

    arrays, meta = load_feature_archive(args.student_npz)
    gallery = np.load(args.gallery_npz, allow_pickle=True)
    teacher, tmeta = load_feature_archive(args.teacher_captions_npz)
    caps = teacher["teacher_text"]
    image_rows = gallery["image_row"]
    caption_index = gallery["caption_index"]
    captions = gallery["caption"]
    if caps.size(0) != len(image_rows):
        raise ValueError("teacher captions and gallery rows differ")
    n = int(meta["n"])
    if int(image_rows.max()) >= n:
        raise ValueError("gallery has images beyond the student feature window")
    expected = np.arange(len(image_rows)) % 5
    if not np.array_equal(caption_index, expected):
        raise ValueError("expected gallery order image_row*5+caption_index")
    cap0 = caps[::5]
    if cap0.size(0) < n:
        raise ValueError("missing caption0 teacher rows")
    train, val, test = deterministic_split(n, seed=args.seed)
    probe = LinearRidgeProbe(arrays[args.source][train].double(),
                             cap0[train].double())
    best, grid = probe.fit_select(
        arrays[args.source][val].double(), cap0[val].double(),
        lambdas=[float(x) for x in args.lambdas.split(",")], gamma_factors=[])
    pred_std = probe.predict(arrays[args.source][test].double(), best)
    pred = pred_std * probe.y_stats["std"].cpu() + probe.y_stats["mean"].cpu()
    center = probe.y_stats["mean"].cpu()

    # C228 103-way sanity check against the first-caption teacher.
    sanity = retrieval_metrics((pred - center) @ (cap0[test] - center).t(),
                               include_ranks=True)
    holdout_set = set(test.tolist())
    holdout_cols = torch.tensor(
        [i for i, row in enumerate(image_rows) if int(row) in holdout_set],
        dtype=torch.long)
    # Remap global image IDs to the compact holdout gallery for group metrics;
    # empty train-row group columns must not become -inf candidates.
    global_to_local = {int(row): i for i, row in enumerate(test.tolist())}
    local_rows = torch.tensor(
        [global_to_local[int(row)] for row in image_rows[holdout_cols]])
    result = evaluate_gallery(
        pred, caps[holdout_cols], torch.arange(len(test)),
        local_rows, caption_index[holdout_cols], center)
    full_result = evaluate_gallery(
        pred, caps, test, image_rows, caption_index, center)
    report = {
        "schema": "multicaption-image-ridge/v1",
        "source": args.source,
        "selected": {k: v for k, v in best.items()
                      if k not in ("coef", "alpha", "score")},
        "split": {"train": train.tolist(), "val": val.tolist(),
                  "holdout": test.tolist()},
        "sanity_103way_caption0": sanity,
        "gallery_holdout_only": {
            k: v for k, v in result.items() if k != "scores"},
        "gallery_all512_including_train_rows_secondary": {
            k: v for k, v in full_result.items() if k != "scores"},
        "teacher_meta": tmeta,
        "student_meta": meta,
        "boundary": "Ridge fitted on caption0 only; any-caption and group "
                    "metrics use five human captions as same-image positives, "
                    "not exhaustive paraphrases or direct Z/decoder grounding.",
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "sanity_mean_top1": sanity["mean_top1"],
        "exact0": result["exact_caption0"]["exact0_top1"],
        "any": result["any_same_image"]["any_top1"],
        "group": result["image_group"]["group_top1"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
