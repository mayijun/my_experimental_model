#!/usr/bin/env python3
"""Multi-positive retrieval over all captions of each Flickr30k image.

The legacy evaluator scores only caption[0] and treats the paired image as the
sole positive.  Flickr30k supplies five captions per image, so the other four
are false negatives under that protocol.  This probe keeps the original first
caption separate and adds all-caption / any-same-image metrics.

Example:
  python dev/probe_multi_caption_retrieval.py --ckpt CKPT --manifest MANIFEST \
      --split eval --images 32 --output multi.json
  python dev/probe_multi_caption_retrieval.py --native-model google/... \
      --manifest MANIFEST --split eval --images 32 --output native.json
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import (  # noqa: E402
    SigLIPTokenizer, _load_spec_dataset, image_transform,
)
from dev.common.ckpt import build_model, load_blob  # noqa: E402


def multi_positive_scores(sim, image_ids, caption_ids, first_caption_indices):
    """Summarize image-caption cosine with image-level positives.

    ``sim`` is [n_images, n_captions].  ``image_ids`` has one entry per image;
    ``caption_ids`` has one image id per caption.  ``first_caption_indices``
    explicitly selects caption[0] for the legacy one-positive diagonal summary.
    """
    sim = sim.float()
    n_images, n_captions = sim.shape
    if len(image_ids) != n_images or len(caption_ids) != n_captions:
        raise ValueError("image/caption identity length mismatch")
    if len(set(image_ids)) != n_images:
        raise ValueError("image_ids must be unique")
    unknown = set(caption_ids) - set(image_ids)
    if unknown:
        raise ValueError(f"caption IDs without image row: {sorted(unknown)[:3]}")
    positive = torch.tensor(
        [[caption_ids[j] == image_ids[i] for j in range(n_captions)]
         for i in range(n_images)], dtype=torch.bool)
    counts = positive.sum(dim=1)
    if bool((counts == 0).any()):
        raise ValueError("every image needs at least one same-image caption")
    if len(first_caption_indices) != n_images:
        raise ValueError("first_caption_indices must contain one index per image")

    # Image -> any caption of the same image.  rank counts captions strictly
    # better than the best positive; exact ties are not arbitrarily broken.
    ranks = []
    margins = []
    top1_hits, no_strictly_better = [], []
    for i in range(n_images):
        pos_scores = sim[i][positive[i]]
        best = pos_scores.max()
        rank = int((sim[i] > best).sum())
        top_index = int(torch.argmax(sim[i]))
        top1 = bool(positive[i, top_index])
        top1_hits.append(top1)
        no_strictly_better.append(rank == 0)
        ranks.append(rank)
        negative = ~positive[i]
        other_mean = float(sim[i][negative].mean()) if negative.any() else float("nan")
        margins.append(float(best) - other_mean)
    i2t = {"top1_any_argmax": float(sum(top1_hits) / n_images),
           "top1_any_no_strictly_better": float(sum(no_strictly_better) / n_images),
           "mean_rank_zero_best": sum(ranks) / n_images,
           "best_positive_minus_other_mean": sum(margins) / n_images,
           "records": [{"image_index": i, "best_rank_zero": ranks[i],
                        "top1_any": top1_hits[i],
                        "no_strictly_better": no_strictly_better[i],
                        "best_positive_minus_other": margins[i],
                        "positive_captions": int(counts[i])}
                       for i in range(n_images)]}

    # Caption -> image.  Every caption has exactly its source image positive.
    image_index = {image_id: i for i, image_id in enumerate(image_ids)}
    caption_ranks = []
    caption_top1 = []
    for j in range(n_captions):
        i = image_index[caption_ids[j]]
        scores = sim[:, j]
        own = scores[i]
        caption_ranks.append(int((scores > own).sum()))
        caption_top1.append(int(torch.argmax(scores)) == i)
    first_indices = [int(j) for j in first_caption_indices]
    first_sim = sim[:, first_indices]
    first_labels = torch.arange(n_images)
    first_i2t = (first_sim.argmax(1) == first_labels)
    first_t2i = (first_sim.argmax(0) == first_labels)
    t2i = {"top1_all_captions_argmax": sum(caption_top1) / n_captions,
           "mean_rank_zero_best_all_captions": sum(caption_ranks) / n_captions,
           "top1_first_caption": float(first_t2i.float().mean()),
           "mean_rank_zero_best_first_caption": float(
               (first_sim > first_sim.diag()[:, None]).sum(1).float().mean()),
           "records": [{"caption_index": j, "rank_zero_best": caption_ranks[j],
                        "top1": caption_top1[j]}
                       for j in range(n_captions)]}
    i2t["top1_first_caption"] = float(first_i2t.float().mean())
    i2t["mean_rank_zero_best_first_caption"] = float(
        (first_sim > first_sim.diag()[:, None]).sum(1).float().mean())
    return {"i2t_any_caption": i2t, "t2i_all_captions": t2i,
            "positive_count_mean": float(counts.float().mean()),
            "first_caption_indices": first_indices,
            "boundary": "same-image captions are positives; other images may "
                        "also contain semantically valid captions and are not "
                        "proven negatives"}


def cluster_bootstrap_i2t(records, seed=104, samples=4000):
    """Bootstrap per-image i2t hit/margin by image cluster, not by caption."""
    import random
    rng = random.Random(seed)
    hits = [float(r["best_rank_zero"] == 0) for r in records]
    margins = [r["best_positive_minus_other"] for r in records]
    out = {}
    for name, values in (("top1_any", hits), ("best_positive_minus_other", margins)):
        means = []
        for _ in range(samples):
            draw = [values[rng.randrange(len(values))] for _ in values]
            means.append(sum(draw) / len(draw))
        means.sort()
        out[name] = {"mean": sum(values) / len(values),
                     "ci95_percentile": [means[int(.025 * samples)],
                                         means[int(.975 * samples) - 1]],
                     "n_images": len(values)}
    return out


def load_parquet_rows(spec, skip, count, image_size, text_len, tokenizer):
    """Read the same ordered parquet stream as the legacy evaluator, retaining
    the complete caption list.  No shuffle and no augmentation."""
    ds = _load_spec_dataset(spec, seed=123, shuffle_buffer=0)
    rows = []
    skipped = 0
    for ex in ds:
        captions = ex.get(spec.get("text_key", "text"))
        if isinstance(captions, str):
            captions = [captions]
        captions = [str(x) for x in (captions or []) if str(x)]
        image = ex.get(spec.get("image_key", "image"))
        if image is None or not captions:
            continue
        if skipped < skip:
            skipped += 1
            continue
        image_tensor = image_transform(image, image_size, train=False)
        encoded = [torch.tensor(tokenizer.encode(c, text_len), dtype=torch.long)
                   for c in captions]
        rows.append({"image": image_tensor, "captions": captions, "ids": encoded})
        if len(rows) == count:
            break
    if len(rows) != count:
        raise RuntimeError(f"requested {count} images, found {len(rows)} after skip={skip}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ckpt")
    src.add_argument("--native-model")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", default="eval")
    ap.add_argument("--images", type=int, default=32)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--text-len", type=int, default=64)
    ap.add_argument("--candidate-batch", type=int, default=8)
    ap.add_argument("--output", required=True)
    ap.add_argument("--features-output")
    a = ap.parse_args(argv)
    if a.images < 2:
        raise SystemExit("images>=2")
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA 与真实 SigLIP 模型")
    device = torch.device("cuda")
    image_size, text_len = a.image_size, a.text_len
    manifest = json.loads(Path(a.manifest).read_text())
    specs = manifest[a.split]
    if len(specs) != 1:
        raise SystemExit("本探针要求单一 parquet source，避免混合流重排；当前 spec 数量="
                         f"{len(specs)}")
    spec = specs[0]
    if spec.get("type") == "flickr_entities" or not spec.get("data_files"):
        raise SystemExit("请使用带完整 captions 列表的 Flickr parquet manifest；"
                         "官方 entities 流只暴露首句")

    if a.ckpt:
        blob = load_blob(a.ckpt)
        cfg, tok, model = build_model(blob, device, eval_mode=True)
        model.to(dtype=torch.bfloat16)
        text_len, image_size = cfg.text_len, cfg.image_size
        if (text_len, image_size) != (a.text_len, a.image_size):
            raise SystemExit("ckpt 配置与显式 text/image 尺寸不一致；请省略或对齐参数")
        pad_id = tok.pad_id
        native = None
    else:
        tok = SigLIPTokenizer(a.native_model)
        pad_id = tok.pad_id
        model = None
        from transformers import AutoModel
        native = AutoModel.from_pretrained(a.native_model).to(device).eval()

    rows = load_parquet_rows(spec, a.skip, a.images, image_size, text_len, tok)
    image_vectors, text_vectors, image_ids, caption_ids = [], [], [], []
    captions_flat, caption_image_index, first_caption_indices = [], [], []
    with torch.no_grad():
        for i, row in enumerate(rows):
            img = row["image"].unsqueeze(0).to(device, dtype=torch.bfloat16)
            if model is not None:
                z, valid = model.image_online(img)
                weights = valid.unsqueeze(-1).float()
                pooled = (z.float() * weights).sum(1) / weights.sum(1).clamp_min(1)
                image_vectors.append(F.normalize(pooled[0], dim=0).cpu())
            else:
                pixels = (img.float() - .5) / .5
                out = native.vision_model(pixel_values=pixels,
                                          interpolate_pos_encoding=True)
                # Match C101: this transformers build has no separate
                # visual_projection child; pooler_output is the native geometry.
                pooled = out.pooler_output.float()
                image_vectors.append(F.normalize(pooled[0], dim=0).cpu())
            first_caption_indices.append(len(captions_flat))
            for caption, ids in zip(row["captions"], row["ids"]):
                captions_flat.append(caption)
                caption_image_index.append(i)
                ids = ids.unsqueeze(0).to(device)
                if model is not None:
                    zt, vt = model.text_online(ids, pad_id=pad_id)
                    w = vt.unsqueeze(-1).float()
                    pooled_t = (zt.float() * w).sum(1) / w.sum(1).clamp_min(1)
                    text_vectors.append(F.normalize(pooled_t[0], dim=0).cpu())
                else:
                    mask = (ids != pad_id).long()
                    out = native.text_model(input_ids=ids, attention_mask=mask)
                    pooled_t = out.pooler_output.float()
                    text_vectors.append(F.normalize(pooled_t[0], dim=0).cpu())
            image_ids.append(str(i))
            caption_ids.extend([str(i)] * len(row["captions"]))
    ii = torch.stack(image_vectors)
    tt = torch.stack(text_vectors)
    sim = ii @ tt.t()
    result = {
        "ckpt": a.ckpt, "native_model": a.native_model, "manifest": a.manifest,
        "split": a.split, "skip": a.skip, "images": a.images,
        "captions": len(captions_flat), "shuffle_buffer": 0, "augment": False,
        "image_size": image_size, "text_len": text_len,
        "protocol": "online masked-mean Z" if model is not None else
                    "native vision/text pooler_output with attention_mask=ids!=pad; "
                    "this build exposes no separate visual/text projection child",
        "metrics": multi_positive_scores(
            sim, image_ids, caption_ids, first_caption_indices),
        "cluster_bootstrap": None,
        "records": [{"image_index": i, "captions": row["captions"]}
                    for i, row in enumerate(rows)],
        "boundary": "Only same-image captions are known positives; captions of "
                    "other images are not audited semantic negatives. This is "
                    "pooled retrieval, not cross-encoder CE, token grounding or "
                    "a training objective.",
    }
    result["cluster_bootstrap"] = cluster_bootstrap_i2t(
        result["metrics"]["i2t_any_caption"]["records"])
    if a.features_output:
        torch.save({"image_vectors": ii, "text_vectors": tt, "similarity": sim,
                    "image_ids": image_ids, "caption_ids": caption_ids,
                    "captions": captions_flat,
                    "caption_image_index": caption_image_index}, a.features_output)
    Path(a.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    summary = {k: v for k, v in result.items() if k not in {"records", "metrics"}}
    summary["metrics"] = {k: v for k, v in result["metrics"].items()
                          if not k.endswith("records")}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
