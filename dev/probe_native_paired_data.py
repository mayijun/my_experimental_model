#!/usr/bin/env python3
"""Validate paired image/text streams with a frozen native SigLIP model.

This is a data diagnostic, not a JEPA alignment metric and not proof that a
student can learn the correspondence. It compares matched image/caption cosine
against all other captions in the same candidate window, using the same image
preprocessing and tokenizer adapter as training/probes. The manifest must use
the matching SigLIP text tokenizer; this is not a LLaDA/Char-tokenizer probe.

Usage:
  python dev/probe_native_paired_data.py MANIFEST --split eval --samples 32 \
      --model google/siglip2-base-patch16-224 --output native.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import SigLIPTokenizer, mixture_iterator  # noqa: E402


def audit_image_ids(image_ids):
    """Summarize authoritative region IDs without treating missing as valid."""
    known = [str(x) for x in image_ids if x is not None]
    counts = Counter(known)
    return {
        "available": len(known),
        "unique": len(counts),
        "duplicate_ids": sorted(k for k, v in counts.items() if v > 1),
        "missing_indices": [i for i, x in enumerate(image_ids) if x is None],
        "semantics": (
            "IDs come from C92 region metadata and cover only datasets that "
            "provide them; unavailable/missing is not verified pairing."),
    }


def summarize(sim):
    n = sim.size(0)
    if n < 2:
        return {"n": n}
    labels = torch.arange(n, device=sim.device)
    own = sim.diag()
    other = (sim.sum(1) - own) / (n - 1)
    return {
        "n": n,
        "i2t_top1": float((sim.argmax(1) == labels).float().mean()),
        "t2i_top1": float((sim.argmax(0) == labels).float().mean()),
        "own_cos_mean": float(own.mean()),
        "other_cos_mean": float(other.mean()),
        "own_minus_other": float((own - other).mean()),
        "own_rank_mean_zero_best": float((sim > own[:, None]).sum(1).float().mean()),
        "own_better_than_other_count": int((own > other).sum()),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest")
    ap.add_argument("--split", choices=["eval", "train"], default="eval")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--shuffle-buffer", type=int, default=0)
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--text-len", type=int, default=64)
    ap.add_argument("--model", default="google/siglip2-base-patch16-224",
                    help="必须同时匹配 manifest 的 SigLIP 文本 tokenizer；LLaDA/Char 流不适用")
    ap.add_argument("--text-no-mask", action="store_true",
                    help="原生文本塔不传 attention_mask；固定长度物理末位 pooler 是 C55 的强读出协议，不是 pad-invariant 句向量")
    ap.add_argument("--candidate-batch", type=int, default=8)
    ap.add_argument("--output", required=True)
    ap.add_argument("--features-output", default=None,
                    help="可选：把归一化前的 image/text pooled 与投影特征保存为 .pt，供离线几何变换复验")
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA；该探针加载 SigLIP 图像/文本塔")
    if a.samples < 2:
        raise SystemExit("samples 至少为 2")
    device = torch.device("cuda")
    from transformers import AutoModel
    full = AutoModel.from_pretrained(a.model).to(device).eval()
    vision = full.vision_model
    text_model = full.text_model
    tokenizer = SigLIPTokenizer(a.model)
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    gen = mixture_iterator(manifest[a.split], tokenizer, tokenizer.pad_id,
                           a.text_len, a.image_size, seed=a.seed,
                           shuffle_buffer=a.shuffle_buffer,
                           include_source=True, augment=False)
    for _ in range(a.skip):
        next(gen)
    images, ids, sources, image_ids, region_flipped = [], [], [], [], []
    for _ in range(a.samples):
        item = next(gen)
        img, text_ids, source = item[:3]
        # flickr_entities may append C92 region metadata after source.  It is
        # the authoritative image_id for auditing path pairing; do not infer
        # IDs from captions or filenames in this generic probe.
        region = next((x for x in item[3:] if isinstance(x, dict)
                        and "image_id" in x), None)
        images.append(img)
        ids.append(torch.as_tensor(text_ids, dtype=torch.long))
        sources.append(source)
        image_ids.append(None if region is None else str(region["image_id"]))
        region_flipped.append(None if region is None else bool(region.get("flipped")))

    image_feats, text_feats = [], []
    image_pooled, text_pooled = [], []
    raw_image_feats, raw_text_feats = [], []
    raw_image_projected, raw_text_projected = [], []
    with torch.no_grad():
        for start in range(0, a.samples, a.candidate_batch):
            stop = min(a.samples, start + a.candidate_batch)
            # Match model.encoder.SigLIP2Frontend: [0,1] -> [-1,1].
            pixels = (torch.stack(images[start:stop]).to(device) - 0.5) / 0.5
            tokens = torch.stack(ids[start:stop]).to(device)
            mask = None if a.text_no_mask else (tokens != tokenizer.pad_id).long()
            iv = vision(pixel_values=pixels, interpolate_pos_encoding=True)
            tv = text_model(input_ids=tokens, attention_mask=mask)
            # SigLIP's native contrastive head may include learned scale/bias;
            # normalized pooler embeddings here test geometry, not exact logits.
            image_pooled.append(iv.pooler_output.float())
            text_pooled.append(tv.pooler_output.float())
            raw_image_feats.append(iv.pooler_output.float().cpu())
            raw_text_feats.append(tv.pooler_output.float().cpu())
            if hasattr(full, "visual_projection") and hasattr(full, "text_projection"):
                image_proj = full.visual_projection(iv.pooler_output).float()
                text_proj = full.text_projection(tv.pooler_output).float()
                image_feats.append(image_proj.cpu())
                text_feats.append(text_proj.cpu())
            else:
                image_proj = iv.pooler_output.float()
                text_proj = tv.pooler_output.float()
                image_feats.append(image_proj.cpu())
                text_feats.append(text_proj.cpu())
            raw_image_projected.append(image_proj.cpu())
            raw_text_projected.append(text_proj.cpu())
    image_feats = F.normalize(torch.cat(image_feats), dim=-1)
    text_feats = F.normalize(torch.cat(text_feats), dim=-1)
    sim = image_feats @ text_feats.t()
    pooled_image = F.normalize(torch.cat(image_pooled).cpu(), dim=-1)
    pooled_text = F.normalize(torch.cat(text_pooled).cpu(), dim=-1)
    pooled_sim = pooled_image @ pooled_text.t()
    records = []
    for i, source in enumerate(sources):
        records.append({"index": i, "source": source,
                        "image_id": image_ids[i],
                        "region_flipped": region_flipped[i],
                        "caption": tokenizer.decode(ids[i].tolist()),
                        "own_cos": float(sim[i, i]),
                        "other_cos_mean": float((sim[i].sum() - sim[i, i]) / (a.samples - 1)),
                        "rank_zero_best": int((sim[i] > sim[i, i]).sum())})
    out = {
        "model": a.model, "split": a.split, "samples": a.samples, "skip": a.skip,
        "manifest_specs": [{k: spec.get(k) for k in
                            ("type", "name", "split", "weight", "include_region")}
                           for spec in manifest[a.split]],
        "seed": a.seed, "shuffle_buffer": a.shuffle_buffer, "augment": False,
        "text_attention_mask": "none" if a.text_no_mask else "valid_ids_ne_pad",
        "native_projected_cosine": summarize(sim),
        "native_pooler_cosine": summarize(pooled_sim),
        "sources": sorted(set(sources)),
        "image_id_audit": audit_image_ids(image_ids),
        "records": records,
        "boundary": ("Native frozen SigLIP projection/pooler geometry on the same paired stream; "
                     "cosine ranking is unchanged by learned logit scale/bias, but this is not "
                     "JEPA student performance or a semantic-negative audit. Duplicate captions/"
                     "images can be false negatives."),
    }
    if a.features_output:
        torch.save({
            "image_pooled": torch.cat(raw_image_feats),
            "text_pooled": torch.cat(raw_text_feats),
            "image_projected": torch.cat(raw_image_projected),
            "text_projected": torch.cat(raw_text_projected),
            "ids": torch.stack(ids),
            "sources": sources, "image_ids": image_ids,
            "region_flipped": region_flipped,
            "model": a.model, "split": a.split, "skip": a.skip,
            "seed": a.seed, "shuffle_buffer": a.shuffle_buffer,
            "attention_mask": "none" if a.text_no_mask else "valid_ids_ne_pad",
            "boundary": "未归一化特征；仅对应本文件记录的单一样本窗口，不是训练集或跨窗口统计。",
        }, a.features_output)
    Path(a.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "records"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
