#!/usr/bin/env python3
"""Read-only grounding nuisance/source counterfactual probe.

For each all-mask (or sparse-context) text query, the clean candidate-image CE
matrix and its other-source CEs are fixed.  Only the OWN source is replaced by a
nuisance transform, another candidate, an outside donor, or an all-invalid
source.  This follows C154's own-only counterfactual ranking convention; it is
not a unified retrieval experiment.

The probe records H_raw (frontend norm), final Z and reader-output changes,
caption-defined applicability, own CE/margin/rank, and unchanged other CEs.
No optimizer, M-bar observe, EMA, checkpoint write or training occurs.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import random
import re
import statistics
import sys
from contextlib import nullcontext
from unittest import mock
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import text_content_mask  # noqa: E402
from dev.probe_crossmodal_candidates import permute_image_patches  # noqa: E402
from inference.run import load_checkpoint  # noqa: E402
from training.losses import encode_with_frontend_capture  # noqa: E402

SCHEMA = "grounding_nuisance_v1"
TRANSFORMS = ("identity_repeat", "brightness", "contrast", "saturation",
              "jpeg75", "flip", "patch_shuffle")
COLOR_RE = re.compile(
    r"\b(red|orange|yellow|green|blue|purple|pink|brown|black|white|gray|grey|"
    r"golden|blond|blonde|colorful|coloured|colored|monochrome)\b", re.I)
LIGHT_RE = re.compile(
    r"\b(dark|dim|night|sunset|sunrise|shadow|silhouette|low[ -]light|bright|sunny)\b",
    re.I)
LIGHT_EXCLUDE_RE = re.compile(
    r"\b(dark|dim|night|sunset|sunrise|shadow|silhouette|low[ -]light)\b", re.I)
TEXTURE_RE = re.compile(
    r"\b(text|letter|letters|word|words|sign|signs|logo|number|numbers|clock|"
    r"small|texture|pattern|detail|details|reading|written)\b", re.I)
SPACE_RE = re.compile(
    r"\b(left|right|clockwise|counterclockwise|horizontal|vertical|mirror|"
    r"facing|profile|side)\b", re.I)


def _finite(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def transform_image(image: torch.Tensor, name: str, *, grid: int = 16) -> torch.Tensor:
    """Apply one fixed-severity transform to a legal RGB [C,H,W] tensor."""
    x = image.detach().float().cpu()
    if x.ndim != 3 or x.size(0) != 3:
        raise ValueError(f"expected [3,H,W], got {tuple(x.shape)}")
    if name in ("identity", "identity_repeat"):
        return x.clone()
    if name == "brightness":
        return (x * 1.1).clamp(0.0, 1.0)
    if name == "contrast":
        mean = x.mean(dim=(1, 2), keepdim=True)
        return ((x - mean) * 1.1 + mean).clamp(0.0, 1.0)
    if name == "saturation":
        gray = x.mean(dim=0, keepdim=True)
        return (gray + 1.1 * (x - gray)).clamp(0.0, 1.0)
    if name == "jpeg75":
        arr = (x.permute(1, 2, 0).mul(255).round().to(torch.uint8).numpy())
        buffer = io.BytesIO()
        Image.fromarray(arr).save(buffer, format="JPEG", quality=75)
        buffer.seek(0)
        with Image.open(buffer) as im:
            im = im.convert("RGB")
            out = torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8)
            out = out.reshape(im.height, im.width, 3).permute(2, 0, 1).float() / 255.0
        return out
    if name == "flip":
        return torch.flip(x, dims=[2]).clone()
    if name == "patch_shuffle":
        return permute_image_patches(x, 9100, grid=grid)
    raise ValueError(f"unknown image transform: {name}")


def flip_patch_indices(grid: int) -> torch.Tensor:
    """Indices f[p] such that flipped_image[:, f[p]] holds original patch p."""
    if grid <= 0:
        raise ValueError("grid must be positive")
    idx = torch.arange(grid * grid, dtype=torch.long).reshape(grid, grid)
    return torch.flip(idx, dims=[1]).reshape(-1)


def applicability(name: str, caption: str) -> tuple[str, str]:
    """Return applicable/uncertain/excluded and a human-readable reason."""
    caption = str(caption)
    if name in ("identity_repeat", "patch_shuffle"):
        return ("control", "repeat noise control" if name == "identity_repeat"
                else "structure-changing control, not a semantic equivalent")
    if name == "brightness":
        if LIGHT_EXCLUDE_RE.search(caption):
            return "excluded", "caption explicitly depends on darkness/lighting"
        if LIGHT_RE.search(caption):
            return "uncertain", "caption mentions lighting or brightness"
        return "applicable", "no explicit lighting dependency detected"
    if name == "contrast":
        if LIGHT_EXCLUDE_RE.search(caption):
            return "excluded", "caption explicitly depends on darkness/lighting"
        return "applicable", "no explicit contrast/lighting dependency detected"
    if name == "saturation":
        if COLOR_RE.search(caption):
            return "excluded", "caption mentions a color or monochrome attribute"
        return "applicable", "no explicit color dependency detected"
    if name == "jpeg75":
        if TEXTURE_RE.search(caption):
            return "uncertain", "caption mentions text/small detail/texture"
        return "applicable", "no explicit text or fine-detail dependency detected"
    if name == "flip":
        if SPACE_RE.search(caption):
            return "excluded", "caption mentions direction, side, facing or orientation"
        return "uncertain", "mirror can change implicit handedness or viewpoint"
    raise ValueError(f"unknown applicability transform: {name}")


def representation_metrics(base, variant, other=None, *, align_indices=None):
    """Compare [1,N,d] tensors; align_indices maps variant rows to base rows."""
    if base.ndim != 3 or variant.ndim != 3 or base.shape != variant.shape:
        raise ValueError(f"representation shape mismatch: {base.shape} vs {variant.shape}")
    b = base.detach().float()
    v = variant.detach().float()
    if align_indices is not None:
        if align_indices.ndim != 1 or align_indices.numel() != v.size(1):
            raise ValueError("align_indices must contain one index per token")
        v = v[:, align_indices.to(v.device)]
    if not (bool(torch.isfinite(b).all()) and bool(torch.isfinite(v).all())):
        return {"status": "NONFINITE"}
    delta = v - b
    base_sq = float(b.square().sum())
    delta_sq = float(delta.square().sum())
    cos = F.cosine_similarity(b, v, dim=-1).mean()
    pooled_cos = F.cosine_similarity(b.mean(dim=1), v.mean(dim=1), dim=-1).mean()
    other_sq = None
    nsr = None
    if other is not None and other.shape == base.shape:
        other_sq = float((other.detach().float() - b).square().sum())
        if other_sq > 1e-20:
            nsr = delta_sq / other_sq
    return {
        "status": "OK",
        "relative_rms": _finite(math.sqrt(delta_sq / max(base_sq, 1e-30))),
        "relative_sq": _finite(delta_sq / max(base_sq, 1e-30)),
        "token_cosine_mean": _finite(cos),
        "pooled_cosine": _finite(pooled_cos),
        "nuisance_to_other_energy_ratio": _finite(nsr),
        "delta_sq": _finite(delta_sq),
        "other_delta_sq": _finite(other_sq),
    }


def make_query_ids(ids, valid, target, mode: str, mask_id: int):
    """Mask query positions without mutating the original CE label IDs."""
    if ids.shape != valid.shape or ids.shape != target.shape:
        raise ValueError("ids/valid/target shapes must match")
    if mode not in ("allmask", "context"):
        raise ValueError(f"unknown query mode {mode}")
    masked = ids.clone()
    if mode == "allmask":
        masked[valid] = mask_id
    else:
        masked[target] = mask_id
    return masked


def rank_from_other(own_ce: float, other_ces: list[float]) -> int:
    return int(sum(float(x) < own_ce for x in other_ces))


def paired_mean_ci(values, *, seed=7900, samples=4000):
    vals = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    if len(vals) < 2:
        return None
    rng = random.Random(seed)
    estimates = []
    for _ in range(samples):
        estimates.append(statistics.fmean(vals[rng.randrange(len(vals))]
                                          for _ in range(len(vals))))
    estimates.sort()
    return [estimates[int(0.025 * (samples - 1))],
            estimates[int(0.975 * (samples - 1))]]


def derangement(n: int, seed=913) -> list[int]:
    if n < 2:
        raise ValueError("derangement needs n>=2")
    rng = random.Random(seed)
    while True:
        p = list(range(n))
        rng.shuffle(p)
        if all(p[i] != i for i in range(n)):
            return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--window-name", default="window")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--candidates", type=int, default=32)
    ap.add_argument("--candidate-batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--query-mode", choices=["allmask", "context"], default="allmask")
    ap.add_argument("--decoder-valid", action="store_true",
                    help="pass target valid to decoder; default matches candidate probe's None")
    ap.add_argument("--no-outside-donors", action="store_true")
    ap.add_argument("--conditions", default="",
                    help="optional comma-separated subset; empty runs the full panel")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    if a.candidates < 2 or a.candidate_batch <= 0 or a.skip < 0:
        raise SystemExit("invalid candidates/batch/skip")

    device = torch.device("cuda")
    model, cfg, tok = load_checkpoint(a.ckpt, device)
    model.eval()
    # C69: small CE differences need fp32 decoder scoring. Encoder/reader stay bf16.
    model.text_decoder.float()
    pad_id, mask_id = tok.pad_id, tok.mask_id
    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    gen = mixture_iterator(man["eval"], tok, pad_id, cfg.text_len, cfg.image_size,
                          seed=a.seed, shuffle_buffer=0, include_source=True,
                          augment=False)
    for _ in range(a.skip):
        next(gen)
    requested_conditions = ({x.strip() for x in a.conditions.split(",") if x.strip()}
                            if a.conditions else None)
    all_condition_names = list(TRANSFORMS) + [
        "other_source", "shuffle_source", "zero_attention", "zero_source"]
    if requested_conditions is not None:
        unknown = requested_conditions - set(all_condition_names + ["outside_donor"])
        if unknown:
            raise SystemExit(f"unknown conditions: {sorted(unknown)}")
    dtype = next(model.image_online.parameters()).dtype
    grid = int(cfg.n_patches ** 0.5)
    if grid * grid != int(cfg.n_patches):
        raise SystemExit("probe expects square patch grid")

    images, ids, valids, targets, sources, captions = [], [], [], [], [], []
    while len(images) < a.candidates:
        img, text_ids, source = next(gen)
        text_ids = torch.as_tensor(text_ids).unsqueeze(0).to(device)
        valid = text_ids != pad_id
        content = text_content_mask(text_ids, tok, pad_id)
        ordinal = content.long().cumsum(1) - 1
        target = content & (ordinal % 2 == 1) & (content.sum() >= 4)
        if int(target.sum()) == 0:
            continue
        images.append(img)
        ids.append(text_ids)
        valids.append(valid)
        targets.append(target)
        sources.append(str(source))
        captions.append(tok.decode(text_ids[0].tolist()))

    donors = []
    if not a.no_outside_donors:
        while len(donors) < a.candidates:
            img, _ids, _source = next(gen)
            donors.append(img)

    @torch.no_grad()
    def encode(img):
        x = img.unsqueeze(0).to(device=device, dtype=dtype)
        z, valid, _block, raw = encode_with_frontend_capture(model.image_online, x)
        return raw.detach(), z.detach(), valid

    @torch.no_grad()
    def score(q, qv, target, label_ids, source_z, source_v, zero_attention=False):
        count = source_z.size(0)
        qb = q.expand(count, -1, -1)
        vb = qv.expand(count, -1)
        context = (mock.patch.object(
            model.txt_from_img, "_attend",
            return_value=source_z.new_zeros(count, q.size(1), cfg.dim))
            if zero_attention else nullcontext())
        with context:
            read = model.txt_from_img(qb, source_z, q_valid=vb, source_valid=source_v)
        h = model.text_decoder(read.float(), return_logits=False,
                               valid=vb if a.decoder_valid else None)
        hh = h[target.expand(count, -1)].reshape(count, -1, cfg.dim)
        logits = model.text_decoder.head(hh).float()
        labels = label_ids[target].unsqueeze(0).expand(count, -1)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                             labels.reshape(-1), reduction="none")
        ce = ce.reshape(count, -1).mean(1)
        return ce, read.detach()

    clean = [encode(img) for img in images]
    clean_z = [x[1] for x in clean]
    clean_v = [x[2] for x in clean]
    donor_z = [encode(img)[1:] for img in donors]
    perm = derangement(len(images))
    flip_idx = flip_patch_indices(grid).to(device)
    records = []

    for i in range(len(images)):
        text_ids, valid, target = ids[i], valids[i], targets[i]
        masked = make_query_ids(text_ids, valid, target, a.query_mode, mask_id)
        with torch.no_grad():
            q, _ = model.text_online(masked, pad_id=pad_id)
        q = q.detach()
        all_ce = []
        own_read = None
        for start in range(0, len(images), a.candidate_batch):
            stop = min(start + a.candidate_batch, len(images))
            zb = torch.cat([clean_z[j] for j in range(start, stop)], dim=0)
            vb = torch.cat([clean_v[j] for j in range(start, stop)], dim=0)
            ce, read = score(q, valid, target, text_ids, zb, vb)
            all_ce.extend(ce.float().cpu().tolist())
            if start <= i < stop:
                own_read = read[i - start:i - start + 1].cpu()
        own_ce = all_ce[i]
        other_ces = [x for j, x in enumerate(all_ce) if j != i]
        other_mean = statistics.fmean(other_ces)
        # Attention/decoder kernels can differ with source batch shape. Score
        # clean own source alone using exactly the same [1,L,d] shape as each
        # counterfactual; deltas below use this reference, not the batched CE.
        clean_own_single, clean_own_read = score(
            q, valid, target, text_ids, clean_z[i], clean_v[i])
        own_ce_single = float(clean_own_single[0])
        own_read = clean_own_read.cpu()
        base_margin = other_mean - own_ce_single
        rec = {"index": i, "source": sources[i], "caption": captions[i],
               "target_tokens": int(target.sum()), "clean_own_ce": own_ce,
               "clean_own_ce_single_source": own_ce_single,
               "clean_own_batch_shape_delta": own_ce_single - own_ce,
               "clean_other_mean": other_mean, "clean_margin": base_margin,
               "clean_rank_zero_best": rank_from_other(own_ce_single, other_ces),
               "other_ces": other_ces, "conditions": {}}

        conditions = list(TRANSFORMS) + ["other_source", "shuffle_source",
                                         "zero_attention", "zero_source"]
        if donor_z:
            conditions.append("outside_donor")
        if requested_conditions is not None:
            conditions = [name for name in conditions if name in requested_conditions]
        for name in conditions:
            if name in TRANSFORMS:
                status, reason = applicability(name, captions[i])
                if status == "excluded":
                    rec["conditions"][name] = {"status": status, "reason": reason,
                                               "executed": False}
                    continue
                x = transform_image(images[i], name, grid=grid)
                raw, z, zv = encode(x)
                other = clean_z[(i + 1) % len(images)]
                align = flip_idx if name == "flip" else None
                raw_metrics = representation_metrics(clean[i][0], raw, align_indices=align)
                z_metrics = representation_metrics(
                    clean_z[i], z, other=other, align_indices=align)
                ce, read = score(q, valid, target, text_ids, z, zv)
                ce_value = float(ce[0])
                read_metrics = representation_metrics(own_read, read.cpu())
                source_kind = "nuisance_or_control"
            elif name == "other_source":
                j = (i + 1) % len(images)
                z, zv = clean_z[j], clean_v[j]
                status, reason, source_kind = "control", "next candidate source", "source_replacement"
                raw_metrics = z_metrics = read_metrics = None
                ce, read = score(q, valid, target, text_ids, z, zv)
                ce_value = float(ce[0])
            elif name == "shuffle_source":
                j = perm[i]
                z, zv = clean_z[j], clean_v[j]
                status, reason, source_kind = "control", "fixed derangement candidate source", "source_replacement"
                raw_metrics = z_metrics = read_metrics = None
                ce, read = score(q, valid, target, text_ids, z, zv)
                ce_value = float(ce[0])
            elif name == "outside_donor":
                z, zv = donor_z[i]
                status, reason, source_kind = "control", "outside candidate-set donor", "source_replacement"
                raw_metrics = z_metrics = read_metrics = None
                ce, read = score(q, valid, target, text_ids, z, zv)
                ce_value = float(ce[0])
            elif name in ("zero_attention", "zero_source"):
                z = clean_z[i]
                zv = (clean_v[i] if name == "zero_attention"
                      else torch.zeros_like(clean_v[i]))
                status = "control"
                reason = ("attend output zero; q residual and MLP remain"
                          if name == "zero_attention" else
                          "all source keys invalid; reader output including q residual is zero")
                source_kind = name
                raw_metrics = z_metrics = None
                ce, read = score(q, valid, target, text_ids, z, zv,
                                 zero_attention=(name == "zero_attention"))
                ce_value = float(ce[0])
                read_metrics = representation_metrics(own_read, read.cpu())
            else:
                raise AssertionError(name)

            rank = rank_from_other(ce_value, other_ces)
            margin = other_mean - ce_value
            rec["conditions"][name] = {
                "status": status, "reason": reason, "source_kind": source_kind,
                "executed": True, "own_ce": ce_value,
                "delta_own_ce": ce_value - own_ce_single,
                "margin": margin, "delta_margin": margin - base_margin,
                "rank_zero_best": rank, "top1": rank == 0,
                "delta_rank_zero_best": rank - rec["clean_rank_zero_best"],
                "raw_h_frontend_norm": raw_metrics,
                "z": z_metrics, "reader": read_metrics,
            }
        records.append(rec)
        print(json.dumps({"index": i, "caption": captions[i][:100],
                          "clean_ce": own_ce,
                          "done": len(rec["conditions"])}), flush=True)

    summary = {}
    for name in list(TRANSFORMS) + ["other_source", "shuffle_source",
                                    "outside_donor", "zero_attention", "zero_source"]:
        executed = [r for r in records
                    if r["conditions"].get(name, {}).get("executed")]
        # Only explicitly applicable nuisance samples enter the primary
        # semantic-equivalent aggregate. Controls and uncertain flips remain
        # visible in all_executed but are not relabelled as nuisances.
        primary = [r for r in executed
                   if r["conditions"][name]["status"] == "applicable"]
        controls = [r for r in executed
                    if r["conditions"][name]["status"] == "control"]
        item = {"executed_n": len(executed), "primary_n": len(primary),
                "control_n": len(controls),
                "excluded_n": sum(r["conditions"].get(name, {}).get("status") == "excluded"
                                  for r in records),
                "uncertain_n": sum(r["conditions"].get(name, {}).get("status") == "uncertain"
                                    for r in records)}
        for label, subset in (("all_executed", executed), ("primary", primary),
                              ("controls", controls)):
            if not subset:
                continue
            dce = [r["conditions"][name]["delta_own_ce"] for r in subset]
            dm = [r["conditions"][name]["delta_margin"] for r in subset]
            ranks = [r["conditions"][name]["rank_zero_best"] for r in subset]
            item[label] = {
                "delta_own_ce_mean": statistics.fmean(dce),
                "delta_own_ce_ci95": paired_mean_ci(dce),
                "delta_margin_mean": statistics.fmean(dm),
                "delta_margin_ci95": paired_mean_ci(dm),
                "margin_improved_count": sum(x > 0 for x in dm),
                "own_ce_decreased_count": sum(x < 0 for x in dce),
                "top1_count": sum(r["conditions"][name]["top1"] for r in subset),
                "mean_rank_zero_best": statistics.fmean(ranks),
                "rank_improved_count": sum(
                    r["conditions"][name]["delta_rank_zero_best"] < 0 for r in subset),
                "z_relative_rms_median": statistics.median([
                    r["conditions"][name]["z"]["relative_rms"]
                    for r in subset
                    if r["conditions"][name].get("z") and
                    r["conditions"][name]["z"].get("relative_rms") is not None])
                    if any(r["conditions"][name].get("z") for r in subset) else None,
                "reader_relative_rms_median": statistics.median([
                    r["conditions"][name]["reader"]["relative_rms"]
                    for r in subset
                    if r["conditions"][name].get("reader") and
                    r["conditions"][name]["reader"].get("relative_rms") is not None])
                    if any(r["conditions"][name].get("reader") for r in subset) else None,
            }
        summary[name] = item

    out = {
        "schema": SCHEMA, "ckpt": str(Path(a.ckpt)), "window_name": a.window_name,
        "skip": a.skip, "seed": a.seed, "candidates": len(records),
        "outside_donors": len(donors), "query_mode": a.query_mode,
        "decoder_fp32": True, "decoder_valid": bool(a.decoder_valid),
        "augment": False, "target_rule": "non_special_content_odd_index_and_min4",
        "ranking": "own-only replacement; other clean candidate CEs fixed; strict lower CE ranks ahead",
        "transform_parameters": {
            "brightness": "x*1.1 clipped to [0,1]", "contrast": "per-channel mean, 1.1x deviation",
            "saturation": "grayscale mean, 1.1x deviation", "jpeg75": "PIL quality 75",
            "flip": "horizontal; representation comparison remapped, CE uses actual positions",
            "patch_shuffle": "CPC-style patch permutation seed 9100, structure control",
        },
        "summary": summary, "records": records,
        "boundary": (
            "Applicability is keyword screening, not human semantic annotation. "
            "Uncertain samples are executed but excluded from primary nuisance aggregates. "
            "H_raw is frontend.norm, not an information upper bound. Only own source is "
            "intervened; other candidates stay clean, so rank/top1 are not unified retrieval. "
            "Two fixed windows do not establish independent-seed or population generality."),
    }
    Path(a.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("WROTE", a.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
