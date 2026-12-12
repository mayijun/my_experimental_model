#!/usr/bin/env python
"""Read-only Flickr pair/donor quality audit.

The audit separates four claims that are often conflated:

1. parquet path ID / caption provenance (already covered by C136);
2. exact caption duplication within and across splits;
3. transformed RGB / original-file pixel identity and train-eval overlap;
4. whether the ubiquitous ``other = next stream row`` donor is actually a
   distinct image/caption, and how its lexical overlap compares with random pairs.

No dataset is modified, filtered or reordered.  Image hashes here are exact
cryptographic hashes of either original encoded bytes or the same resized RGB
tensor used by evaluation.  They are not semantic near-duplicate embeddings.

Coverage is explicit: caption metadata can be scanned for all rows; image decode
and training-stream replay are bounded by ``--train-image-limit`` and the fixed
eval archive.  Missing/unreadable images are reported, not silently replaced.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalize_caption(text):
    text = unicodedata.normalize("NFKC", str(text or ""))
    text = re.sub(r"\s+", "", text).casefold()
    return text


def content_tokens(text):
    """Small deterministic lexical control, not a semantic relevance judgment."""
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return {x for x in re.findall(r"[a-z0-9]+", text) if len(x) > 2}


def jaccard(a, b):
    if not a and not b:
        return 1.0
    return len(a & b) / max(len(a | b), 1)


def image_id_from_path(path):
    match = re.search(r"(\d+)(?=\.[^.]+$)", str(path or ""))
    return match.group(1) if match else None


def transformed_rgb_bytes(image, size):
    """Match data_prepare.image_transform(augment=False), before float scaling."""
    from PIL import Image

    if hasattr(image, "convert"):
        image = image.convert("RGB")
    else:
        image = Image.fromarray(image).convert("RGB")
    image = image.resize((int(size), int(size)))
    arr = np.asarray(image, dtype=np.uint8)
    return np.ascontiguousarray(arr).tobytes()


def group_rows(rows, key_fn):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        key = key_fn(row)
        if key is not None:
            groups[key].append(index)
    duplicated = {key: indices for key, indices in groups.items() if len(indices) > 1}
    return groups, duplicated


def summarize_duplicates(groups):
    return {
        "unique_keys": len(groups),
        "duplicate_groups": len([1 for rows in groups.values() if len(rows) > 1]),
        "rows_in_duplicate_groups": sum(len(rows) for rows in groups.values() if len(rows) > 1),
        "largest_group_size": max((len(rows) for rows in groups.values()), default=0),
    }


def caption_audit(splits, train_eval_overlap=True):
    """All parquet caption rows; each parquet row may contain five captions."""
    out = {}
    normalized_by_split = {}
    for split, rows in splits.items():
        first = [normalize_caption(row["captions"][0]) for row in rows]
        all_caps = []
        cap_owner = []
        for row_index, row in enumerate(rows):
            for cap_index, caption in enumerate(row["captions"]):
                key = normalize_caption(caption)
                all_caps.append(key)
                cap_owner.append((row_index, cap_index))
        first_groups, first_dup = group_rows(rows, lambda r: normalize_caption(r["captions"][0]))
        cap_counts = Counter(all_caps)
        shared_captions = {
            key: count for key, count in cap_counts.items() if count > 1
        }
        # Cross-image caption sharing is more relevant than repeated captions
        # among the five descriptions of the same image.
        owners_by_caption = defaultdict(set)
        for (row_index, _cap_index), cap_key in zip(cap_owner, all_caps):
            owners_by_caption[cap_key].add(row_index)
        cross_image = []
        for key, count in shared_captions.items():
            # Use actual caption ownership, not first-caption identity.
            owners = owners_by_caption[key]
            if len(owners) > 1:
                cross_image.append({"caption_norm": key, "rows": sorted(owners),
                                    "occurrences": count})
        ids = [row["image_id"] for row in rows]
        id_counts = Counter(ids)
        out[split] = {
            "parquet_rows": len(rows),
            "caption_occurrences": len(all_caps),
            "unique_image_ids": len(set(ids)),
            "duplicate_image_ids": {k: v for k, v in id_counts.items() if v > 1},
            "first_caption": summarize_duplicates(first_groups),
            "all_caption_occurrences": {
                "unique_normalized": len(cap_counts),
                "repeated_normalized": len(shared_captions),
                "occurrences_in_repeated_captions": sum(shared_captions.values()),
            },
            "cross_image_shared_captions": {
                "groups": len(cross_image),
                "examples": cross_image[:30],
            },
            "first_caption_duplicate_examples": [
                {"caption_norm": key, "rows": value[:30]}
                for key, value in list(first_dup.items())[:30]
            ],
        }
        normalized_by_split[split] = {
            "first": first,
            "all": set(all_caps),
            "row_ids": ids,
        }
    if train_eval_overlap and "train" in normalized_by_split and "eval" in normalized_by_split:
        tr, ev = normalized_by_split["train"], normalized_by_split["eval"]
        train_first = Counter(tr["first"])
        eval_first = Counter(ev["first"])
        shared_first = set(train_first) & set(eval_first)
        shared_all = tr["all"] & ev["all"]
        train_id_set, eval_id_set = set(tr["row_ids"]), set(ev["row_ids"])
        out["train_eval_overlap"] = {
            "shared_image_ids": sorted(train_id_set & eval_id_set)[:100],
            "shared_image_id_count": len(train_id_set & eval_id_set),
            "shared_first_caption_count": len(shared_first),
            "eval_first_rows_with_train_match": sum(
                1 for key in ev["first"] if key in train_first),
            "shared_any_caption_count": len(shared_all),
            "examples_first": sorted(shared_first)[:20],
            "boundary": "exact Unicode whitespace/casefold normalization; not paraphrase overlap",
        }
    return out


def donor_quality(rows, donor_indices, *, random_seed=227, random_pairs=2048):
    """Compare actual next-row donors with deterministic random ordered pairs."""
    import random

    values = []
    for i, j in donor_indices:
        if not (0 <= i < len(rows) and 0 <= j < len(rows)):
            continue
        a, b = rows[i], rows[j]
        ta, tb = content_tokens(a.get("caption")), content_tokens(b.get("caption"))
        values.append({
            "own": i, "donor": j,
            "same_image_id": a.get("image_id") == b.get("image_id"),
            "same_transformed_image_sha": bool(
                a.get("image_sha256") and a.get("image_sha256") == b.get("image_sha256")),
            "same_original_sha": bool(
                a.get("original_sha256") and a.get("original_sha256") == b.get("original_sha256")),
            "same_caption_norm": normalize_caption(a.get("caption")) == normalize_caption(b.get("caption")),
            "token_jaccard": jaccard(ta, tb),
            "own_caption": a.get("caption"), "donor_caption": b.get("caption"),
            "own_image_id": a.get("image_id"), "donor_image_id": b.get("image_id"),
        })
    rng = random.Random(int(random_seed))
    random_values = []
    n = len(rows)
    if n >= 2:
        for _ in range(int(random_pairs)):
            i = rng.randrange(n)
            j = rng.randrange(n - 1)
            if j >= i:
                j += 1
            a, b = rows[i], rows[j]
            random_values.append(jaccard(
                content_tokens(a.get("caption")), content_tokens(b.get("caption"))))

    def summarize(items, prefix):
        if not items:
            return {"n": 0}
        jac = np.asarray([x["token_jaccard"] for x in items], dtype=np.float64)
        return {
            "n": len(items),
            "same_image_id_count": sum(x["same_image_id"] for x in items),
            "same_transformed_image_sha_count": sum(x["same_transformed_image_sha"] for x in items),
            "same_original_sha_count": sum(x["same_original_sha"] for x in items),
            "same_caption_count": sum(x["same_caption_norm"] for x in items),
            "jaccard_mean": float(jac.mean()),
            "jaccard_median": float(np.median(jac)),
            "jaccard_p95": float(np.quantile(jac, 0.95)),
            "nonzero_jaccard_count": int((jac > 0).sum()),
            "high_jaccard_ge_0_5_count": int((jac >= 0.5).sum()),
            "boundary": "token Jaccard is lexical overlap, not semantic compatibility",
        }

    return {
        "actual_donors": summarize(values, "actual"),
        "random_ordered_pairs": {
            "n": len(random_values),
            "jaccard_mean": float(np.mean(random_values)) if random_values else None,
            "jaccard_median": float(np.median(random_values)) if random_values else None,
            "jaccard_p95": float(np.quantile(random_values, 0.95)) if random_values else None,
            "nonzero_jaccard_count": sum(x > 0 for x in random_values),
            "high_jaccard_ge_0_5_count": sum(x >= 0.5 for x in random_values),
        },
        "records": values,
    }


def load_parquet_rows(path):
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["image", "caption"])
    rows = []
    for image, captions in zip(table.column("image").to_pylist(),
                               table.column("caption").to_pylist()):
        path_value = image.get("path") if isinstance(image, dict) else None
        if not path_value and isinstance(image, dict) and image.get("bytes"):
            path_value = "<embedded-bytes>"
        caps = [str(x) for x in (captions or []) if x]
        rows.append({
            "path": path_value,
            "image_id": image_id_from_path(path_value),
            "captions": caps,
            "caption": caps[0] if caps else "",
            "embedded_bytes": image.get("bytes") if isinstance(image, dict) else None,
        })
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-parquet", required=True)
    p.add_argument("--eval-parquet", required=True)
    p.add_argument("--eval-pt", default=None,
                   help="fixed eval tensor archive; map its transformed image hashes to parquet")
    p.add_argument("--output", required=True)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--train-image-limit", type=int, default=256,
                   help="number of initial parquet rows for transformed pixel/readability audit; -1=all")
    p.add_argument("--original-hash-limit", type=int, default=64)
    p.add_argument("--train-stream-samples", type=int, default=0,
                   help="optional replay through mixture_iterator; requires --manifest and tokenizer")
    p.add_argument("--manifest", default=None)
    p.add_argument("--ckpt", default=None, help="for tokenizer/config during stream replay")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shuffle-buffer", type=int, default=2000)
    args = p.parse_args(argv)

    train_rows = load_parquet_rows(args.train_parquet)
    eval_rows = load_parquet_rows(args.eval_parquet)
    result = {
        "schema": "flickr-pair-quality/v1",
        "inputs": {
            "train_parquet": args.train_parquet,
            "eval_parquet": args.eval_parquet,
            "eval_pt": args.eval_pt,
            "train_image_limit": args.train_image_limit,
            "original_hash_limit": args.original_hash_limit,
        },
        "coverage": {
            "captions": "all parquet rows and all caption occurrences",
            "eval_images": "all eval parquet rows decoded and resized for hash mapping",
            "train_images": ("all train parquet rows" if args.train_image_limit == -1
                             else f"first {args.train_image_limit} parquet rows only"),
            "semantic_near_duplicates": "not measured",
        },
    }
    result["caption_audit"] = caption_audit({"train": train_rows, "eval": eval_rows})

    # Decode all eval images to map fixed eval rows to their parquet/Flickr IDs.
    from PIL import Image

    eval_hash_to_indices = defaultdict(list)
    eval_errors = []
    for index, row in enumerate(eval_rows):
        try:
            if row.get("embedded_bytes"):
                import io
                image = Image.open(io.BytesIO(row["embedded_bytes"]))
            else:
                image = Image.open(row["path"])
            digest = sha256_bytes(transformed_rgb_bytes(image, args.image_size))
            row["image_sha256"] = digest
            eval_hash_to_indices[digest].append(index)
        except Exception as exc:
            eval_errors.append({"row": index, "path": row.get("path"),
                                "error": f"{type(exc).__name__}: {exc}"})
    result["eval_image_decode"] = {
        "requested": len(eval_rows), "decoded": len(eval_rows) - len(eval_errors),
        "errors": eval_errors[:50], "error_count": len(eval_errors),
    }

    if args.eval_pt:
        import torch
        blob = torch.load(args.eval_pt, map_location="cpu", weights_only=False)
        images = blob["images"]
        captions = blob.get("captions") or []
        fixed_records = []
        unmatched = []
        for i in range(int(images.size(0))):
            arr = images[i].byte().permute(1, 2, 0).contiguous().numpy()
            digest = sha256_bytes(np.ascontiguousarray(arr).tobytes())
            matches = eval_hash_to_indices.get(digest, [])
            if not matches:
                unmatched.append(i)
            parquet_index = matches[0] if matches else None
            row = eval_rows[parquet_index] if parquet_index is not None else {}
            fixed_records.append({
                "fixed_row": i,
                "parquet_rows": matches,
                "image_id": row.get("image_id"),
                "caption": captions[i] if i < len(captions) else None,
                "parquet_first_caption": row.get("caption"),
                "same_as_parquet_first_caption": (
                    normalize_caption(captions[i]) == normalize_caption(row.get("caption"))
                    if row and i < len(captions) else None),
            })
        result["fixed_eval_mapping"] = {
            "n": len(fixed_records), "unmatched_rows": unmatched,
            "unique_image_ids": len({r["image_id"] for r in fixed_records if r["image_id"]}),
            "caption_mismatch_count": sum(
                r["same_as_parquet_first_caption"] is False for r in fixed_records),
            "records": fixed_records,
            "boundary": "exact transformed RGB hash; duplicate parquet rows can yield multiple matches",
        }
        # Actual C224/C225 donor protocol: fixed row i -> i+1 modulo n.
        indexed = []
        for record in fixed_records:
            indexed.append({
                "image_id": record["image_id"] or f"unmatched:{record['fixed_row']}",
                "image_sha256": next((eval_rows[k].get("image_sha256")
                                      for k in record["parquet_rows"]
                                      if eval_rows[k].get("image_sha256")), None),
                "caption": record["caption"],
            })
        donors = [(i, (i + 1) % len(indexed)) for i in range(len(indexed))]
        result["fixed_eval_next_donors"] = donor_quality(indexed, donors)
        from dev.common.retrieval_geometry import deterministic_split
        _train, _val, holdout = deterministic_split(len(indexed), seed=123)
        c224_pairs = [(int(i), (int(i) + 1) % len(indexed)) for i in holdout]
        result["c224_holdout_donors"] = donor_quality(
            indexed, c224_pairs, random_pairs=2048)
        c225_pairs = [(i, i + 1) for i in range(min(128, len(indexed) - 1))]
        result["c225_first128_donors"] = donor_quality(
            indexed, c225_pairs, random_pairs=2048)

    # Bounded train image readability and exact train-eval overlap.
    train_errors = []
    train_hashes = {}
    original_hashes = {}
    limit = len(train_rows) if args.train_image_limit == -1 else min(
        max(args.train_image_limit, 0), len(train_rows))
    for index in range(limit):
        row = train_rows[index]
        try:
            if row.get("embedded_bytes"):
                import io
                image = Image.open(io.BytesIO(row["embedded_bytes"]))
            else:
                image = Image.open(row["path"])
            train_hashes[index] = sha256_bytes(
                transformed_rgb_bytes(image, args.image_size))
            if index < args.original_hash_limit and row.get("path") and not row.get("embedded_bytes"):
                original_hashes[index] = sha256_file(row["path"])
        except Exception as exc:
            train_errors.append({"row": index, "id": row.get("image_id"),
                                 "path": row.get("path"),
                                 "error": f"{type(exc).__name__}: {exc}"})
    train_hash_to_indices = defaultdict(list)
    for index, digest in train_hashes.items():
        train_hash_to_indices[digest].append(index)
    eval_hash_set = set(eval_hash_to_indices)
    overlap = []
    for index, digest in train_hashes.items():
        if digest in eval_hash_set:
            overlap.append({"train_row": index, "image_id": train_rows[index]["image_id"],
                            "eval_rows": eval_hash_to_indices[digest]})
    duplicate_pixel_groups = [
        {"train_rows": rows[:50], "image_ids": [train_rows[i]["image_id"] for i in rows[:50]],
         "group_size": len(rows)}
        for rows in train_hash_to_indices.values() if len(rows) > 1
    ]
    result["train_image_sample"] = {
        "requested_first_rows": limit,
        "decoded": len(train_hashes), "error_count": len(train_errors),
        "errors": train_errors[:50],
        "original_file_hashed": len(original_hashes),
        "train_eval_transformed_overlap": overlap,
        "unique_transformed_hashes": len(train_hash_to_indices),
        "duplicate_transformed_pixel_groups": len(duplicate_pixel_groups),
        "duplicate_transformed_pixel_examples": duplicate_pixel_groups[:50],
        "boundary": ("all train parquet rows" if limit == len(train_rows)
                     else "first parquet rows only; not random or full-train pixel coverage"),
    }

    if args.train_stream_samples:
        caption_index = defaultdict(list)
        for row_index, row in enumerate(train_rows):
            for caption in row["captions"]:
                caption_index[normalize_caption(caption)].append(row["image_id"])
        if not (args.manifest and args.ckpt):
            raise SystemExit("--train-stream-samples requires --manifest and --ckpt")
        import torch
        from data_prepare.hf_datasets import mixture_iterator
        from dev.common.ckpt import restore_tok
        from model.config import config_from_checkpoint

        blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        cfg = config_from_checkpoint(blob["cfg"])
        tok = restore_tok(blob)
        manifest = json.loads(Path(args.manifest).read_text())
        stream = mixture_iterator(
            manifest["train"], tok, tok.pad_id, cfg.text_len, cfg.image_size,
            seed=args.seed, shuffle_buffer=args.shuffle_buffer,
            include_source=True, augment=False)
        id_to_row = {row["image_id"]: i for i, row in enumerate(train_rows)}
        records = []
        unmatched = 0
        for i in range(int(args.train_stream_samples)):
            image, ids, source = next(stream)
            arr = (image.float().clamp(0, 1) * 255).round().byte()
            arr = arr.permute(1, 2, 0).contiguous().numpy()
            digest = sha256_bytes(arr.tobytes())
            matches = train_hash_to_indices.get(digest, [])
            # The bounded hash map only covers initial parquet rows.  When the
            # shuffled stream leaves that prefix, identify by caption instead;
            # exact text is a provenance key, not a unique-image guarantee.
            special = set(getattr(tok.tok, "all_special_ids", []) or [])
            special.update({int(tok.pad_id), int(getattr(tok, "mask_id", 4))})
            id_values = torch.as_tensor(ids).flatten().tolist()
            kept = [int(x) for x in id_values if int(x) not in special]
            caption = tok.tok.decode(kept, skip_special_tokens=True)
            candidate_ids = caption_index.get(normalize_caption(caption), [])[:5]
            if not matches and not candidate_ids:
                unmatched += 1
            records.append({
                "stream_index": i, "source": source,
                "transformed_sha256": digest,
                "prefix_parquet_rows": matches,
                "caption": caption,
                "caption_matched_image_ids": candidate_ids,
            })
        result["train_stream_replay"] = {
            "n": len(records), "seed": args.seed,
            "shuffle_buffer": args.shuffle_buffer,
            "augment": False,
            "unmatched_by_prefix_hash_or_caption": unmatched,
            "records": records,
            "boundary": "single-process replay of current iterator; not proof of historical training cursor or RNG/prefetch equivalence",
        }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(out)
    compact = {k: v for k, v in result.items() if k not in (
        "caption_audit", "fixed_eval_mapping", "train_stream_replay")}
    compact["caption_summary"] = {
        k: v for k, v in result["caption_audit"].items() if k != "train_eval_overlap"}
    compact["train_eval_caption_overlap"] = result["caption_audit"].get("train_eval_overlap")
    if "fixed_eval_mapping" in result:
        compact["fixed_eval"] = {k: v for k, v in result["fixed_eval_mapping"].items()
                                 if k != "records"}
    for donor_key in ("fixed_eval_next_donors", "c224_holdout_donors",
                      "c225_first128_donors"):
        if donor_key in result:
            compact[donor_key] = {
                k: v for k, v in result[donor_key].items() if k != "records"}
    print(json.dumps(compact, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
