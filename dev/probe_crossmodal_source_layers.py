#!/usr/bin/env python3
"""Read-only CE sensitivity for intermediate image source layers.

Usage:
  python dev/probe_crossmodal_source_layers.py CKPT MANIFEST --output out.json

Captures frontend.norm/head/core-block/final-Z outputs from the online image
encoder and feeds each as K/V to the trained text reader. Only outputs whose
last dimension equals cfg.dim are scored. This is a diagnostic replacement of
the reader source, not a trained bypass, a new architecture, or evidence that
an intermediate layer is aligned with the text decoder.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob, text_content_mask  # noqa: E402
from dev.probe_retrieval_target import capture_encoder_layers  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--shuffle-buffer", type=int, default=0)
    ap.add_argument("--all-mask-query", action="store_true")
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA")
    device = torch.device("cuda")
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.to(dtype=torch.bfloat16)
    model.eval()
    pad_id, mask_id = tok.pad_id, tok.mask_id
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    gen = mixture_iterator(manifest["eval"], tok, pad_id, cfg.text_len,
                          cfg.image_size, seed=args.seed,
                          shuffle_buffer=args.shuffle_buffer,
                          include_source=True, augment=False)
    for _ in range(args.skip):
        next(gen)
    rows = []
    with torch.no_grad():
        for i in range(args.samples):
            img, ids, source = next(gen)
            other_img, _, _ = next(gen)
            img = img.unsqueeze(0).to(device, dtype=torch.bfloat16)
            other_img = other_img.unsqueeze(0).to(device, dtype=torch.bfloat16)
            ids = torch.as_tensor(ids).unsqueeze(0).to(device)
            valid = ids != pad_id
            content = text_content_mask(ids, tok, pad_id)
            ordinal = content.long().cumsum(1) - 1
            target = content & (ordinal % 2 == 1) & (content.sum() >= 4)
            if int(target.sum()) == 0:
                continue
            masked = ids.clone()
            masked[target] = mask_id
            if args.all_mask_query:
                masked[valid] = mask_id
            q, _ = model.text_online(masked, pad_id=pad_id)
            with capture_encoder_layers(model.image_online) as own_layers:
                final_z, source_valid = model.image_online(img)
            with capture_encoder_layers(model.image_online) as other_layers:
                model.image_online(other_img)

            def ce_for(z):
                if z.size(-1) != cfg.dim:
                    return None
                read = model.txt_from_img(q, z, q_valid=valid,
                                          source_valid=source_valid)
                h = model.text_decoder(read, return_logits=False, valid=valid)
                logits = model.text_decoder.head(h).float()
                return float(F.cross_entropy(logits[target], ids[target]))

            row = {"index": i, "source": source}
            for name, z in own_layers.items():
                own = ce_for(z)
                other = ce_for(other_layers[name]) if name in other_layers else None
                if own is None or other is None:
                    continue
                row[name] = {"own": own, "other": other,
                             "other_minus_own": other - own}
            # final z is also in the capture as core.norm; keep explicit alias.
            own_final = ce_for(final_z)
            other_final = ce_for(other_layers.get("z"))
            if own_final is not None and other_final is not None:
                row["final_z"] = {"own": own_final, "other": other_final,
                                  "other_minus_own": other_final - own_final}
            rows.append(row)
    keys = sorted({k for r in rows for k in r if isinstance(r[k], dict)})
    summary = {"ckpt": args.ckpt, "samples": len(rows), "skip": args.skip,
               "all_mask_query": bool(args.all_mask_query), "layers": {}}
    for key in keys:
        vals = [r[key] for r in rows if key in r]
        summary["layers"][key] = {
            "n": len(vals),
            "own_ce_mean": sum(v["own"] for v in vals) / max(len(vals), 1),
            "other_ce_mean": sum(v["other"] for v in vals) / max(len(vals), 1),
            "other_minus_own_mean": sum(v["other_minus_own"] for v in vals) / max(len(vals), 1),
            "other_worse_count": sum(v["other_minus_own"] > 0 for v in vals),
        }
    summary["boundary"] = ("Intermediate tensors are direct reader sources without "
                           "retraining; dimension compatibility and distribution mismatch "
                           "confound CE. No bypass is trained or recommended; this is not "
                           "retrieval, semantic alignment or information impossibility proof.")
    summary["records"] = rows
    Path(args.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
