#!/usr/bin/env python
"""Text-query placeholder baseline under the exact training mask protocol.

For each fixed eval row, encode:
* ``content``: replace non-special content tokens with mask_id;
* ``all_valid``: replace every non-pad token, including special tokens;
* ``length``: no encoder features, only valid length/log length.

Pooled query features are evaluated with the frozen train/val/holdout ridge
protocol against own teacher-text and teacher-image targets.  This isolates
what the query/position/layout itself can predict; it does not measure the
incremental image-source contribution or mutual information.

The p0h cross-text training path uses ``all_valid`` when
``cross_text_all_mask_query=True``.  C224's query-only feature used ``content``
and must not be substituted for that exact protocol.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.common.ckpt import build_model, text_content_mask
from dev.common.eval_set import load_fixed_eval
from dev.common.information_probe import kernel_report, masked_token_summaries
from dev.common.retrieval_geometry import deterministic_split


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("eval_pt")
    p.add_argument("--output", required=True)
    p.add_argument("--samples", type=int, default=512)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--null-seeds", type=int, default=3)
    p.add_argument("--lambdas", default="0.01,0.1,1,10,100,1000")
    args = p.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("query extraction requires CUDA")
    device = torch.device("cuda")
    from dev.common.ckpt import load_blob
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.eval()
    images, ids_all, _captions, meta = load_fixed_eval(args.eval_pt)
    n = min(args.samples, ids_all.size(0))
    ids_all = ids_all[:n]
    arrays = {"content": [], "all_valid": [], "length": [], "teacher_text": [],
              "teacher_image": []}
    captured = {}

    def teacher_hook(key):
        def hook(_module, _inputs, output):
            value = getattr(output, "pooler_output", None)
            if value is not None:
                captured[key] = value.detach().float()[0].cpu()
        return hook

    handles = [
        model.text_online.patch_embed.text.register_forward_hook(teacher_hook("text")),
        model.image_online.patch_embed.vision.register_forward_hook(teacher_hook("image")),
    ]
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(n):
                ids = ids_all[i].long().unsqueeze(0).to(device)
                valid = ids != tok.pad_id
                content = text_content_mask(ids, tok, tok.pad_id)
                content_ids = ids.masked_fill(content, tok.mask_id)
                all_valid_ids = ids.masked_fill(valid, tok.mask_id)
                captured.clear()
                # Clean text must be encoded BEFORE masked queries: the teacher
                # hook is on the frozen text tower and otherwise captures the
                # masked input, leaking the probe target/query identity.
                model.text_online(ids, pad_id=tok.pad_id)
                # Encode one image only to obtain the paired frozen image target.
                image = images[i].float().div(255.0).unsqueeze(0).to(device)
                model.image_online(image)
                if "text" not in captured or "image" not in captured:
                    raise RuntimeError(f"teacher capture failed at row {i}")
                # Copy clean targets NOW; later masked text forwards invoke the
                # same hook and would overwrite captured["text"].
                clean_teacher_text = captured["text"].clone()
                clean_teacher_image = captured["image"].clone()
                zc, vc = model.text_online(content_ids, pad_id=tok.pad_id)
                za, va = model.text_online(all_valid_ids, pad_id=tok.pad_id)
                for key, z, mask in (("content", zc, vc), ("all_valid", za, va)):
                    pooled = masked_token_summaries(
                        z.float(), mask, kinds=("mean", "std"))
                    arrays[key].append(torch.cat(
                        [pooled["mean"], pooled["std"]], dim=1).cpu())
                length = valid.sum().view(1, 1).float().cpu()
                arrays["length"].append(torch.cat([length, length.log1p()], dim=1))
                arrays["teacher_text"].append(clean_teacher_text.view(1, -1))
                arrays["teacher_image"].append(clean_teacher_image.view(1, -1))
                if (i + 1) % 128 == 0:
                    print(f"encoded {i+1}/{n}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    arrays = {key: torch.cat(rows, 0) for key, rows in arrays.items()}
    train, val, test = deterministic_split(n, seed=args.seed)
    report = {
        "schema": "query-placeholder-baseline/v1",
        "ckpt": args.ckpt,
        "step": blob.get("step"),
        "eval_meta": meta,
        "n": n,
        "protocol": {
            "split": [len(train), len(val), len(test)],
            "split_indices": {k: v.tolist() for k, v in zip(
                ("train", "val", "holdout"), (train, val, test))},
            "content": "mask non-special content; retain special/pad layout",
            "all_valid": "mask every non-pad token, including special tokens; exact p0h cross_text_all_mask_query=True",
            "length": "valid length and log1p length only",
            "fit": "linear ridge; train standardization/fit, val lambda selection, holdout true targets",
        },
        "cfg": {
            "cross_text_all_mask_query": getattr(cfg, "cross_text_all_mask_query", None),
            "cross_text_dense_ce": getattr(cfg, "cross_text_dense_ce", None),
        },
        "fits": {},
        "boundary": "query-only readability, not image-source increment or MI; constant image query is not re-evaluated",
    }
    for source in ("content", "all_valid", "length"):
        for target in ("teacher_text", "teacher_image"):
            y = arrays[target]
            nulls = []
            gen = torch.Generator().manual_seed(227)
            tv = torch.cat([train, val])
            for _ in range(args.null_seeds):
                perm = torch.randperm(len(tv), generator=gen)
                yp = y[tv][perm]
                nulls.append((yp[:len(train)], yp[len(train):]))
            result = kernel_report(
                arrays[source][train], y[train],
                arrays[source][val], y[val],
                arrays[source][test], y[test],
                lambdas=[float(x) for x in args.lambdas.split(",")],
                gamma_factors=[], null_targets=nulls,
                learning_sizes=(), probe_kind="linear")
            name = f"{source}__to__{target}"
            report["fits"][name] = result
            h = result["holdout"]["train_mean_centered"]
            print(name, f"top1={h['mean_top1']:.4f}",
                  f"mrr={h['mean_mrr']:.4f}",
                  f"r2c={result['holdout']['r2_split_centered']:.4f}", flush=True)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
