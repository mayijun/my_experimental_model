#!/usr/bin/env python
"""Export frozen SigLIP image/text pooler features for a fixed eval archive.

This deliberately evaluates the HF tower directly.  ``--text-mask none`` is the
native fixed-length SigLIP protocol documented in C55: do not pass the JEPA
valid mask, because the HF text pooler reads the physical last position, which
may be padding.  ``valid`` reproduces the project encoder's masked-key variant.

The output is an NPZ with [N,768]-style float32 arrays and JSON metadata.  It
does not load a JEPA checkpoint or modify any student state.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("eval_pt")
    p.add_argument("--model", default="google/siglip2-base-patch16-224")
    p.add_argument("--output", required=True)
    p.add_argument("--samples", type=int, default=512)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--text-length", type=int, default=64)
    p.add_argument("--text-mask", choices=("none", "valid", "both"), default="both")
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("native teacher export requires CUDA")

    from transformers import AutoModel

    from dev.common.eval_set import load_fixed_eval

    images, text_ids, captions, meta = load_fixed_eval(args.eval_pt)
    end = min(args.skip + args.samples, images.size(0))
    images = images[args.skip:end]
    text_ids = text_ids[args.skip:end]
    n = images.size(0)
    if n < 2:
        raise SystemExit("at least two eval rows are required")
    pad_id = int(meta.get("pad_id", 0))
    if pad_id != 0:
        raise ValueError("this native SigLIP audit currently expects pad_id=0; "
                         f"eval meta has {pad_id}")

    model = AutoModel.from_pretrained(args.model).cuda().eval()
    image_rows = []
    text_none_rows = []
    text_valid_rows = []
    with torch.no_grad():
        for start in range(0, n, args.batch_size):
            stop = min(start + args.batch_size, n)
            # Same legal [0,1] -> [-1,1] preprocessing as the JEPA frontend.
            pixels = images[start:stop].float().div(255.0).cuda()
            pixels = torch.nn.functional.interpolate(
                pixels, size=(args.image_size, args.image_size),
                mode="bilinear", align_corners=False)
            pixels = (pixels - 0.5) / 0.5
            vision = model.vision_model(
                pixel_values=pixels,
                interpolate_pos_encoding=args.image_size != 224)
            image_rows.append(vision.pooler_output.float().cpu())

            ids = text_ids[start:stop].long().cuda()
            valid = (ids != pad_id).long()
            if args.text_mask in ("none", "both"):
                text_none_rows.append(model.text_model(
                    input_ids=ids, attention_mask=None).pooler_output.float().cpu())
            if args.text_mask in ("valid", "both"):
                text_valid_rows.append(model.text_model(
                    input_ids=ids, attention_mask=valid).pooler_output.float().cpu())
            if stop % 64 == 0 or stop == n:
                print(f"encoded {stop}/{n}", flush=True)

    arrays = {"teacher_image": torch.cat(image_rows).numpy()}
    if text_none_rows:
        arrays["teacher_text_nomask"] = torch.cat(text_none_rows).numpy()
    if text_valid_rows:
        arrays["teacher_text_valid"] = torch.cat(text_valid_rows).numpy()
    metadata = {
        "model": args.model,
        "eval_pt": args.eval_pt,
        "eval_sha256": hashlib.sha256(Path(args.eval_pt).read_bytes()).hexdigest(),
        "eval_meta": meta,
        "skip": args.skip,
        "row_indices": list(range(args.skip, end)),
        "n": n,
        "image_size": args.image_size,
        "text_length": args.text_length,
        "text_mask": args.text_mask,
        "image_preprocessing": "uint8/255, bilinear resize, (x-.5)/.5, HF interpolate_pos_encoding when size != 224",
        "text_protocol": "fixed exported right-padded ids; none omits attention_mask and uses physical-last pooler; valid passes ids!=0",
        "captions": captions[args.skip:end],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    import numpy as np
    np.savez_compressed(output, metadata=json.dumps(metadata), **arrays)
    print(f"wrote {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
