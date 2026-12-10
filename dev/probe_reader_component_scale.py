#!/usr/bin/env python3
"""C179: separate q-residual and source-message scale counterfactuals.

The attention Q/K/V projection still receives the original q.  Only the two
terms entering the first residual fusion are changed:

  Pre : x = alpha*q + beta*norm1(h)
  Post: x = norm1(alpha*q + beta*h)

``source_match`` calibrates beta so beta*h has Pre-norm1(h) RMS for the same
q/source; ``q_ratio_match`` calibrates alpha so alpha*q/beta*h has the same
relative q/source scale as Pre q/norm1(h).  These are local diagnostic
interventions, not architecture/training defaults.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.encoder import _ckpt  # noqa: E402
from dev.probe_reader_scale_counterfactual import (  # noqa: E402
    ce_from_read,
    set_core_attention_position,
    set_reader_position,
    summarize,
)
from dev.common.ckpt import text_content_mask  # noqa: E402
from inference.run import load_checkpoint  # noqa: E402
from data_prepare.hf_datasets import mixture_iterator  # noqa: E402


def rms(x, valid):
    mask = valid.unsqueeze(-1)
    n = (valid.sum(1) * x.size(-1)).clamp_min(1)
    return (x.float().square() * mask).sum((1, 2)) / n


def component_factors(q, h, valid, mode):
    """Return alpha,beta for q and h before the configured fusion."""
    one = torch.ones(q.size(0), device=q.device, dtype=q.dtype)
    if mode in ("identity", "source_match"):
        alpha = one
        if mode == "identity":
            return alpha, one
        # Calibrated by caller using paired Pre norm1(h), because norm1 has
        # affine parameters and is not generally a pure scalar normalization.
        raise ValueError("source_match requires pre_reference")
    if mode == "q_zero":
        return torch.zeros_like(one), one
    if mode == "source_zero":
        return one, torch.zeros_like(one)
    raise ValueError(mode)


class ComponentScale:
    """Patch reader forward without changing q used by attention Q projection."""

    def __init__(self, reader, alpha=None, beta=None):
        self.reader = reader
        self.alpha = alpha
        self.beta = beta
        self.original_forward = None

    def __enter__(self):
        reader = self.reader
        self.original_forward = reader.forward

        def forward(q, source, q_valid=None, source_valid=None):
            if reader.q_adapter is not None:
                q_adapted = reader.q_adapter(q)
            else:
                q_adapted = q
            h = _ckpt(reader._attend, q_adapted, source, source_valid,
                      enabled=reader.grad_checkpoint, training=reader.training)
            alpha = self.alpha
            beta = self.beta
            if alpha is None:
                alpha = torch.ones(q.size(0), device=q.device, dtype=q.dtype)
            if beta is None:
                beta = torch.ones(q.size(0), device=q.device, dtype=q.dtype)
            aq = q_adapted * alpha.to(q_adapted.dtype)[:, None, None]
            bh = h * beta.to(h.dtype)[:, None, None]
            if reader.norm_position == "post":
                x = reader.norm1(aq + bh)
                x = reader.norm2(x + reader.mlp(x))
            else:
                x = aq + reader.norm1(bh)
                x = x + reader.mlp(reader.norm2(x))
            if source_valid is not None:
                has_source = source_valid.to(dtype=torch.bool).any(1)
                x = x * has_source[:, None, None].to(x.dtype)
            if q_valid is not None:
                x = x * q_valid.to(dtype=x.dtype)[:, :, None]
            return x

        reader.forward = forward
        return self

    def __exit__(self, *exc):
        self.reader.forward = self.original_forward
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--candidates", type=int, default=32)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--candidate-batch", type=int, default=8)
    ap.add_argument("--query-core", choices=["pre", "post"], required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    model, cfg, tok = load_checkpoint(a.ckpt, device)
    model.eval()
    pad_id, mask_id = tok.pad_id, tok.mask_id
    man = json.loads(Path(a.manifest).read_text())
    gen = mixture_iterator(man["eval"], tok, pad_id, cfg.text_len, cfg.image_size,
                          seed=a.seed, shuffle_buffer=0, include_source=True, augment=False)
    for _ in range(a.skip):
        next(gen)
    dtype = next(model.image_online.parameters()).dtype
    images, ids, valid, targets, sources, source_z = [], [], [], [], [], []
    with torch.no_grad():
        while len(images) < a.candidates:
            img, text_ids, source = next(gen)
            text_ids = torch.as_tensor(text_ids).unsqueeze(0).to(device)
            v = text_ids != pad_id
            content = text_content_mask(text_ids, tok, pad_id)
            qpos = content.long().cumsum(1) - 1
            target = content & (qpos[0] % 2 == 1) & (content.sum() >= 4)
            if int(target.sum()) == 0:
                continue
            images.append(img.unsqueeze(0).to(device, dtype=dtype))
            ids.append(text_ids)
            valid.append(v)
            targets.append(target)
            sources.append(str(source))
            source_z.append(model.image_online(images[-1]))

    q_scales = [0.25, 0.5, 2.0, 4.0]
    variants = ["pre_identity", "post_identity",
                "post_source_match", "post_qratio_match",
                "pre_source_match", "pre_qratio_match",
                "post_q_zero", "post_source_zero"]
    variants += [f"post_sourcematch_q{str(g).replace('.', 'p')}" for g in q_scales]
    records = []
    with torch.no_grad():
        for i in range(len(images)):
            masked = ids[i].clone()
            masked[valid[i]] = mask_id
            set_core_attention_position(model, a.query_core)
            q, _ = model.text_online(masked, pad_id=pad_id)
            row = {"index": i, "source": sources[i], "variants": {v: [] for v in variants},
                   "factors": {v: [] for v in variants if "match" in v}}
            for start in range(0, len(images), a.candidate_batch):
                stop = min(start + a.candidate_batch, len(images))
                qb = q.expand(stop - start, -1, -1)
                vb = valid[i].expand(stop - start, -1)
                tb = targets[i].expand(stop - start, -1)
                zb = torch.cat([z[0] for z in source_z[start:stop]], 0)
                zvb = torch.cat([z[1] for z in source_z[start:stop]], 0)
                # Capture q_adapter output, raw h and Pre-norm1(h) once.
                reader = model.txt_from_img
                q_adapted = reader.q_adapter(qb) if reader.q_adapter is not None else qb
                h_raw = reader._attend(q_adapted, zb, zvb)
                h_pre_norm = reader.norm1(h_raw)
                q_rms = rms(q_adapted, vb).sqrt()
                h_pre_rms = rms(h_pre_norm, vb).sqrt()
                h_raw_rms = rms(h_raw, vb).sqrt().clamp_min(1e-12)
                beta_source = h_pre_rms / h_raw_rms
                # Match q/Pre-norm1(h) ratio by alpha for both formulas.  For
                # raw-h post, alpha is relative to beta_source*h_raw.
                alpha_qratio = h_pre_rms / q_rms.clamp_min(1e-12)
                alpha_qratio_post = h_pre_rms / (beta_source * h_raw_rms).clamp_min(1e-12)
                plans = {
                    "pre_identity": ("pre", None, None),
                    "post_identity": ("post", None, None),
                    "post_source_match": ("post", None, beta_source),
                    "post_qratio_match": ("post", alpha_qratio_post, beta_source),
                    "pre_source_match": ("pre", None, beta_source),
                    "pre_qratio_match": ("pre", alpha_qratio, None),
                    "post_q_zero": ("post", torch.zeros_like(q_rms), None),
                    "post_source_zero": ("post", None, torch.zeros_like(q_rms)),
                }
                for g in q_scales:
                    name = f"post_sourcematch_q{str(g).replace('.', 'p')}"
                    plans[name] = ("post", torch.full_like(q_rms, g), beta_source)
                for name, (pos, alpha, beta) in plans.items():
                    set_reader_position(model, pos)
                    with ComponentScale(reader, alpha, beta):
                        read = reader(qb, zb, q_valid=vb, source_valid=zvb)
                    ce = ce_from_read(model, cfg, read, ids[i], vb, tb, False)
                    row["variants"][name].extend(ce.float().cpu().tolist())
                    if name == "post_source_match":
                        row["factors"][name].extend(beta_source.float().cpu().tolist())
                    if name == "post_qratio_match":
                        row["factors"][name].extend(alpha_qratio_post.float().cpu().tolist())
                    if name == "pre_qratio_match":
                        row["factors"][name].extend(alpha_qratio.float().cpu().tolist())
            records.append(row)
            if (i + 1) % 8 == 0:
                print("QUERY", i + 1, flush=True)
    result = {"schema": "c179_reader_component_scale_v1", "ckpt": a.ckpt,
              "skip": a.skip, "query_core": a.query_core, "n": len(records),
              "variants": {}, "records": records,
              "boundary": ("Q/K/V use original q; only residual q and h scales change. "
                           "source_match calibrates raw h RMS to same-q/source Pre norm1(h). "
                           "qratio_match changes q relative to source; not a rank intervention "
                           "or proof that rank causes CE.")}
    for name in variants:
        rows = [summarize(r["variants"][name], i) for i, r in enumerate(records)]
        result["variants"][name] = {
            "top1": sum(x["top1"] for x in rows),
            "top3": sum(x["top3"] for x in rows),
            "rank0_mean": sum(x["rank0"] for x in rows) / len(rows),
            "own_ce_mean": sum(x["own"] for x in rows) / len(rows),
            "other_minus_own_mean": sum(x["other_minus_own"] for x in rows) / len(rows),
        }
        for i, r in enumerate(records):
            r.setdefault("summary", {})[name] = rows[i]
    Path(a.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["variants"], indent=2))
    print("WROTE", a.output)


if __name__ == "__main__":
    main()
