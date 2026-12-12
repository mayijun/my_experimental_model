#!/usr/bin/env python
"""通用 I_sample checkpoint 探针：采集样本级读出并计算双向检索。

示例（固定 eval 集，前 512 估计内容中心，后 512 外部 holdout）：
  python dev/probe_sample_interface.py CKPT \
    --eval-pt /path/eval_fixed_1024.pt --samples 1024 \
    --batch-size 8 --fit-n 512 --output /path/sample_interface.json

不训练、不写权重、不调用 decoder。content_head/frontend 仅为诊断读出，
teacher_* 只服务样本检索；任何读出都不进入 JEPA/reader/decoder/Flow。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.sample_interface import (  # noqa: E402
    CONTENT_READOUTS,
    SampleFeatures,
    cat_sample_features,
    collect_sample_features,
    evaluate_sample_features,
)
from inference.run import load_checkpoint  # noqa: E402


def _slice_features(features: SampleFeatures, start: int) -> SampleFeatures:
    return SampleFeatures(
        image={k: v[start:] for k, v in features.image.items()},
        text={k: v[start:] for k, v in features.text.items()},
        meta=dict(features.meta or {}),
    )


def _save_npz(path: Path, features: SampleFeatures) -> None:
    import numpy as np

    payload = {}
    for modality, split in (("image", features.image), ("text", features.text)):
        for name, value in split.items():
            payload[f"{modality}_{name}"] = value.numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("manifest", nargs="?", default=None)
    p.add_argument("--eval-pt", default=None, help="dev/export_eval_set.py 导出的固定 eval 集")
    p.add_argument("--split", default="eval")
    p.add_argument("--samples", type=int, default=512)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--shuffle-buffer", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=1, help="固定 eval 集可 >1；流式路径始终 B=1")
    p.add_argument("--fit-n", type=int, default=0,
                   help=">0 时用前 fit_n 行估计各 content 读出均值，并只评测其后的 holdout")
    p.add_argument("--holdout-seed", type=int, default=-1,
                   help=">=0 时按 60/20/20 确定性切分，train+val 估中心，只评测最后 20%% holdout；优先于 --fit-n")
    p.add_argument("--content-weight", type=float, default=0.5)
    p.add_argument("--features-out", default=None, help="可选 .npz 特征输出")
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)

    if args.eval_pt is None and args.manifest is None:
        raise SystemExit("需要 --eval-pt 或位置参数 manifest")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, tokenizer = load_checkpoint(args.ckpt, device)
    model.eval()
    pad_id = tokenizer.pad_id

    images = text_ids = None
    stream = None
    if args.eval_pt:
        from dev.common.eval_set import load_fixed_eval
        images, text_ids, _captions, eval_meta = load_fixed_eval(args.eval_pt)
    else:
        from data_prepare.hf_datasets import mixture_iterator
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        stream = mixture_iterator(
            manifest[args.split], tokenizer, pad_id, cfg.text_len, cfg.image_size,
            seed=args.seed, shuffle_buffer=args.shuffle_buffer,
            include_source=False, augment=False)
        eval_meta = {"manifest": args.manifest, "split": args.split}

    n_total = min(int(args.samples), int(images.size(0)) if images is not None else int(args.samples))
    batch_size = max(1, int(args.batch_size)) if images is not None else 1
    chunks = []
    for start in range(0, n_total, batch_size):
        end = min(start + batch_size, n_total)
        if images is not None:
            image = images[start:end].float() / 255.0
            ids = text_ids[start:end].long()
        else:
            rows = []
            for _ in range(end - start):
                d, ids_row = next(stream)
                rows.append((d, torch.as_tensor(ids_row, dtype=torch.long)))
            image = torch.stack([d for d, _ in rows]).float()
            ids = torch.nn.utils.rnn.pad_sequence(
                [r for _, r in rows], batch_first=True, padding_value=pad_id)
        # 与训练/旧探针一致：图像保持 float32，CUDA 前向由 autocast 转 bf16。
        image = image.to(device=device, dtype=torch.float32)
        ids = ids.to(device)
        chunks.append(collect_sample_features(
            model, image, ids, pad_id=pad_id, content_weight=args.content_weight))
    features = cat_sample_features(chunks)

    fit_n = int(args.fit_n)
    eval_indices = None
    if int(args.holdout_seed) >= 0:
        from dev.probe_teacher_ridge import _split_indices
        tr, va, te = _split_indices(n_total, int(args.holdout_seed))
        fit_idx = torch.cat([tr, va])
        eval_indices = te
        fit_n = int(fit_idx.numel())
    else:
        fit_idx = torch.arange(max(0, fit_n)) if fit_n > 0 else None
    centers = {}
    if fit_idx is not None:
        if fit_n >= n_total - 1:
            raise SystemExit("拟合样本数必须至少留下 2 个 holdout 样本")
        for name in CONTENT_READOUTS:
            if name in features.image and name in features.text:
                centers[name] = (
                    features.image[name][fit_idx].mean(0),
                    features.text[name][fit_idx].mean(0))
        features.meta = dict(features.meta or {})
        for name, (ci, ct) in centers.items():
            features.meta[f"center_{name}_image"] = ci
            features.meta[f"center_{name}_text"] = ct
    if eval_indices is not None:
        eval_features = SampleFeatures(
            image={k: v[eval_indices] for k, v in features.image.items()},
            text={k: v[eval_indices] for k, v in features.text.items()},
            meta=dict(features.meta or {}))
    elif fit_n > 0:
        eval_features = _slice_features(features, fit_n)
    else:
        eval_features = features

    report = {
        "kind": "sample_interface_probe",
        "ckpt": str(args.ckpt),
        "eval_pt": str(args.eval_pt) if args.eval_pt else None,
        "eval_meta": eval_meta,
        "eval_pt_sha256": hashlib.sha256(Path(args.eval_pt).read_bytes()).hexdigest() if args.eval_pt else None,
        "requested_samples": int(args.samples),
        "collected_samples": int(features.image["content_final"].size(0)),
        "fit_n": fit_n,
        "holdout_seed": int(args.holdout_seed),
        "holdout_indices": eval_indices.tolist() if eval_indices is not None else None,
        "evaluated_samples": int(eval_features.image["content_final"].size(0)),
        "batch_size": batch_size,
        "device": str(device),
        **evaluate_sample_features(eval_features),
    }
    if args.features_out:
        _save_npz(Path(args.features_out), features)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
