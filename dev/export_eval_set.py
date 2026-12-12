"""Export a fixed eval set for reproducible probes.

The streaming manifest iterator can return a different sample order across
processes.  Once a set is exported, every probe that consumes the same file sees
exactly the same images, token ids and captions, so small-n top-1 comparisons are
not confounded by stream order.

The export is one deterministic draw (manifest/split/seed recorded in meta); it
is not a new dataset and it does not change training.  Images are stored as uint8
(the source transform is 8-bit), text ids as int32, captions as decoded strings.

Usage:
  JEPA_REPO=/root/JEPA python dev/export_eval_set.py CKPT MANIFEST \
    --output /root/tf-logs/eval_fixed_512.pt --samples 512 --seed 123
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator
from dev.common.ckpt import load_blob, restore_tok
from model.config import config_from_checkpoint


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("manifest")
    p.add_argument("--split", default="eval")
    p.add_argument("--samples", type=int, default=512)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--shuffle-buffer", type=int, default=0)
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)

    blob = load_blob(args.ckpt)
    cfg = config_from_checkpoint(blob["cfg"])
    tok = restore_tok(blob)
    if tok is None:
        raise SystemExit("checkpoint 没有 tokenizer_meta，无法编码文本")
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if args.split not in manifest or not manifest[args.split]:
        raise SystemExit(f"manifest 缺少非空 split={args.split!r}")
    stream = mixture_iterator(
        manifest[args.split], tok, tok.pad_id, cfg.text_len, cfg.image_size,
        seed=args.seed, shuffle_buffer=args.shuffle_buffer,
        include_source=False, augment=False)

    special = set(getattr(tok.tok, "all_special_ids", []) or [])
    special.update({int(tok.pad_id), int(getattr(tok, "mask_id", 4))})
    images, text_ids, captions = [], [], []
    for _ in range(int(args.samples)):
        d, ids = next(stream)
        if not torch.is_tensor(d):
            d = torch.as_tensor(d)
        images.append((d.float().clamp(0, 1) * 255.0).round().to(torch.uint8))
        ids_t = torch.as_tensor(ids, dtype=torch.long).flatten()
        text_ids.append(ids_t)
        toks = [int(t) for t in ids_t.tolist() if int(t) not in special]
        captions.append(tok.tok.decode(toks, skip_special_tokens=True))
    if not images:
        raise SystemExit("没有导出任何样本")

    shapes = {tuple(x.shape) for x in images}
    if len(shapes) != 1:
        raise SystemExit(f"图像形状不一致: {sorted(shapes)}")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "images": torch.stack(images, dim=0),
        "text_ids": torch.stack(text_ids, dim=0),
        "captions": captions,
        "meta": {
            "ckpt": str(args.ckpt),
            "manifest": str(manifest_path),
            "manifest_sha256": _sha256(manifest_path),
            "split": args.split,
            "seed": int(args.seed),
            "samples": int(len(images)),
            "image_size": int(cfg.image_size),
            "text_len": int(cfg.text_len),
            "pad_id": int(tok.pad_id),
            "shuffle_buffer": int(args.shuffle_buffer),
            "note": "one fixed eval draw; images are uint8 [0,255], text_ids int64",
        },
    }
    torch.save(payload, out)
    side = out.with_suffix(".json")
    side.write_text(json.dumps({
        **payload["meta"], "output_sha256": _sha256(out),
        "captions": captions,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        **payload["meta"], "output": str(out),
        "output_sha256": _sha256(out),
        "images_shape": tuple(payload["images"].shape),
        "text_ids_shape": tuple(payload["text_ids"].shape),
        "sidecar": str(side),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
