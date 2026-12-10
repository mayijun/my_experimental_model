#!/usr/bin/env python3
"""Audit Flickr parquet image-ID/caption pairing against official Sentences.

This is a metadata audit, not an image-pixel or semantic-negative audit.  The
parquet ``image`` column is cast to undecoded ``Image`` so only its stored path
and captions are read.  For each row, the numeric Flickr ID in the image path
selects ``<sentences_dir>/<id>.txt``.  Captions are compared after removing all
whitespace and Unicode casefolding because the Entities tokenizer inserts spaces
around punctuation and the parquet release may capitalize sentence starts.

The manifest and split are required; no dataset, checkpoint or run is hardcoded.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from collections import Counter
from pathlib import Path

from datasets import Image, load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_prepare.flickr_entities import read_sentences  # noqa: E402


def normalized(text):
    return re.sub(r"\s+", "", html.unescape(str(text))).casefold()


def image_id_from_path(path):
    match = re.search(r"(\d+)\.(?:jpg|jpeg|png|webp)$", str(path), re.I)
    return match.group(1) if match else None


def caption_list(value):
    if isinstance(value, (list, tuple)):
        return [str(x) for x in value if str(x)]
    return [str(value)] if value else []


def audit_split(spec, *, sentences_dir, limit=0):
    files = spec.get("data_files") or []
    if not files:
        raise ValueError("audit currently requires local parquet data_files")
    rows = []
    for filename in files:
        ds = load_dataset("parquet", data_files=filename, split="train",
                          streaming=True)
        # Avoid decoding every JPEG just to obtain the path stored by datasets.
        ds = ds.cast_column(spec.get("image_key", "image"), Image(decode=False))
        for source_index, example in enumerate(ds):
            if limit and len(rows) >= limit:
                break
            image = example.get(spec.get("image_key", "image"))
            if isinstance(image, dict):
                path = image.get("path") or image.get("filename")
            else:
                path = getattr(image, "filename", None)
            image_id = image_id_from_path(path)
            captions = caption_list(example.get(spec.get("text_key", "caption")))
            record = {
                "row_index_in_file": source_index,
                "file": filename,
                "image_path": path,
                "image_id": image_id,
                "caption_count": len(captions),
            }
            sentence_path = (sentences_dir / f"{image_id}.txt"
                             if image_id else None)
            if sentence_path is None or not sentence_path.is_file():
                record.update(status="MISSING_OFFICIAL_SENTENCES",
                              first_caption_match=False,
                              matched_caption_indices=[])
            else:
                official = [x["sentence"] for x in read_sentences(sentence_path)]
                official_norm = [normalized(x) for x in official]
                caption_norm = [normalized(x) for x in captions]
                matches = []
                unmatched = []
                for i, caption in enumerate(caption_norm):
                    if caption in official_norm:
                        matches.append(i)
                    else:
                        unmatched.append(i)
                first_match = bool(caption_norm and official_norm
                                   and caption_norm[0] == official_norm[0])
                ordered_set_match = (
                    len(caption_norm) == len(official_norm)
                    and all(a == b for a, b in zip(caption_norm, official_norm)))
                multiset_match = Counter(caption_norm) == Counter(official_norm)
                if not matches:
                    status = "NO_CAPTION_MATCH"
                elif not unmatched:
                    status = "ALL_CAPTIONS_MATCH"
                else:
                    status = "PARTIAL_CAPTION_MATCH"
                record.update(
                    status=status,
                    official_sentence_count=len(official),
                    first_caption_match=first_match,
                    ordered_set_match=ordered_set_match,
                    multiset_match=multiset_match,
                    matched_caption_indices=matches,
                    unmatched_caption_indices=unmatched,
                    unmatched_captions={str(i): captions[i] for i in unmatched},
                )
                if status != "ALL_CAPTIONS_MATCH":
                    # Keep the official side only for exceptions, allowing later
                    # classification of punctuation/version vs different caption.
                    record["official_sentences"] = official
            rows.append(record)
        if limit and len(rows) >= limit:
            break
    ids = [r["image_id"] for r in rows]
    counts = Counter(ids)
    duplicate_ids = {k: v for k, v in counts.items() if k and v > 1}
    status_counts = Counter(r["status"] for r in rows)
    return {
        "spec_name": spec.get("name"),
        "row_count": len(rows),
        "unique_image_id_count": len({x for x in ids if x}),
        "missing_image_id_count": sum(x is None for x in ids),
        "duplicate_image_ids": duplicate_ids,
        "status_counts": dict(status_counts),
        "first_caption_match_count": sum(bool(r.get("first_caption_match")) for r in rows),
        "ordered_set_match_count": sum(bool(r.get("ordered_set_match")) for r in rows),
        "multiset_match_count": sum(bool(r.get("multiset_match")) for r in rows),
        "all_captions_matched_count": sum(
            r["status"] == "ALL_CAPTIONS_MATCH" for r in rows),
        "partial_caption_match_count": sum(
            r["status"] == "PARTIAL_CAPTION_MATCH" for r in rows),
        "no_caption_match_count": sum(
            r["status"] == "NO_CAPTION_MATCH" for r in rows),
        "first_caption_unmatched_but_other_caption_matched_count": sum(
            not r.get("first_caption_match")
            and 0 not in r.get("matched_caption_indices", [])
            and bool(r.get("matched_caption_indices")) for r in rows),
        "rows": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--sentences-dir", required=True,
                        help="official Flickr30k Entities Sentences directory")
    parser.add_argument("--splits", nargs="+", default=["train", "eval"])
    parser.add_argument("--limit", type=int, default=0,
                        help="0=all rows per split; positive limits smoke audit only")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    sentences_dir = Path(args.sentences_dir)
    output = {
        "schema": "flickr-parquet-pairing-audit/v1",
        "manifest": str(Path(args.manifest).resolve()),
        "sentences_dir": str(sentences_dir),
        "comparison": "HTML-unescape, remove all Unicode whitespace and casefold; exact normalized string",
        "boundary": (
            "Checks stored image-path ID and caption provenance against official "
            "Sentences. Does not decode/compare pixels, verify every image exists, "
            "audit semantic negative pairs, prove dataset-wide training order, or "
            "establish model alignment. Duplicate IDs can be legitimate repeated "
            "rows/captions and are reported, not automatically called corruption."),
        "splits": {},
    }
    for split in args.splits:
        summaries = []
        for spec in manifest.get(split, []):
            result = audit_split(spec, sentences_dir=sentences_dir, limit=args.limit)
            summaries.append(result)
        output["splits"][split] = summaries
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    for split, results in output["splits"].items():
        for result in results:
            compact = {k: v for k, v in result.items()
                       if k not in ("rows", "duplicate_image_ids")}
            compact["duplicate_id_count"] = len(result["duplicate_image_ids"])
            print(split, json.dumps(compact, ensure_ascii=False))
    print("WROTE", args.output)


if __name__ == "__main__":
    main()
