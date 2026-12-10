#!/usr/bin/env python3
"""C178: fixed-query reader scale/direction counterfactual on CE candidates.

The data order, odd-content targets, all-mask query, image source bank and
decoder invocation mirror probe_crossmodal_candidates.py.  For every query and
candidate, Pre and Post reader outputs can be computed from the *same* query Z
and source Z.  Interventions after the reader isolate output scale from its
direction; optional query swaps change only the input to the reader, not the
decoder target IDs/positions.

This is a read-only evaluation: no optimizer, EMA, M-bar or checkpoint write.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import text_content_mask  # noqa: E402
from inference.run import load_checkpoint  # noqa: E402


def set_reader_position(model, position):
    if position not in ("pre", "post"):
        raise ValueError(position)
    model.txt_from_img.norm_position = position


def set_core_attention_position(model, position):
    if position not in ("pre", "post"):
        raise ValueError(position)
    core = model.shared_online
    if core is None:
        raise ValueError("2x2 query swap requires shared_online")
    for block in core.blocks:
        if hasattr(block, "norm_position"):
            block.norm_position = position


def masked_rms(y, valid, target=None):
    """RMS over d and selected valid/target positions for each batch row."""
    if target is not None:
        valid = valid & target
    sq = y.float().square()
    mask = valid.unsqueeze(-1)
    count = (valid.sum(1) * y.size(-1)).clamp_min(1).float()
    return (sq * mask).sum((1, 2)) / count


def scale_to_reference(y, ref, valid, mode, target=None, eps=1e-12,
                       per_position=False):
    """Positive RMS matching; scalar per candidate or per target position.

    ``per_position`` matches each physical/target slot over candidates?  No:
    for B=1 repeated across a candidate bank, reference and y have identical
    query positions.  Per-position factors are [B,L,1], computed independently
    at each position over d.  ``target`` only restricts target_rms pooling.
    """
    valid = valid.to(device=y.device, dtype=torch.bool)
    if target is not None:
        target = target.to(device=y.device, dtype=torch.bool)
    if mode == "global_rms":
        den = masked_rms(y, valid).sqrt().clamp_min(eps)
        num = masked_rms(ref, valid).sqrt()
        factor = (num / den).to(y.dtype)
        return y * factor[:, None, None], factor
    if mode == "target_rms":
        if target is None:
            raise ValueError("target_rms requires target")
        den = masked_rms(y, valid, target).sqrt().clamp_min(eps)
        num = masked_rms(ref, valid, target).sqrt()
        factor = (num / den).to(y.dtype)
        return y * factor[:, None, None], factor
    if mode == "position_rms":
        # [B,L] per-position RMS over d; invalid positions are left untouched.
        den = y.float().square().mean(-1).sqrt().clamp_min(eps)
        num = ref.float().square().mean(-1).sqrt()
        factor = (num / den).to(y.dtype)
        factor = torch.where(valid, factor, torch.ones_like(factor))
        return y * factor.unsqueeze(-1), factor
    raise ValueError(mode)


def ce_from_read(model, cfg, read, ids, valid, target, decoder_no_valid):
    vb = valid
    h = model.text_decoder(read, return_logits=False,
                           valid=None if decoder_no_valid else vb)
    hh = h[target].reshape(read.size(0), -1, cfg.dim)
    logits = model.text_decoder.head(hh).float()
    # target is [B,L] expanded over candidates; ids is the original [1,L].
    labels = ids[target[:1]].unsqueeze(0).expand(read.size(0), -1)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                           reduction="none").reshape(read.size(0), -1).mean(1)


def summarize(ces, own):
    order = sorted(range(len(ces)), key=lambda j: ces[j])
    other = [v for j, v in enumerate(ces) if j != own]
    return {
        "ce": ces, "own": ces[own], "other_mean": sum(other) / len(other),
        "other_minus_own": sum(other) / len(other) - ces[own],
        "rank0": order.index(own), "top1": order[0] == own,
        "top3": own in order[:3], "top5": own in order[:5],
        "predicted_index": order[0],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--candidates", type=int, default=32)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--candidate-batch", type=int, default=8)
    ap.add_argument("--query-mode", choices=["allmask", "context"], default="allmask")
    ap.add_argument("--decoder-no-valid", action="store_true")
    ap.add_argument("--decoder-fp32", action="store_true")
    ap.add_argument("--fixed-query-core", choices=["pre", "post", "native"], default="pre",
                    help="core attention position for q used by scale/output variants; native=checkpoint cfg")
    ap.add_argument("--query-mode-2x2", action="store_true",
                    help="additionally encode same masked IDs under both core positions and cross q/reader position")
    ap.add_argument("--position-rms", action="store_true",
                    help="add per-position RMS matching; can be noisy at rare target positions")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    model, cfg, tok = load_checkpoint(a.ckpt, device)
    model.eval()
    if a.decoder_fp32:
        model.text_decoder.float()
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
            q = content.long().cumsum(1) - 1
            target = content & (q[0] % 2 == 1) & (content.sum() >= 4)
            if int(target.sum()) == 0:
                continue
            images.append(img.unsqueeze(0).to(device, dtype=dtype))
            ids.append(text_ids)
            valid.append(v)
            targets.append(target)
            sources.append(str(source))
            source_z.append(model.image_online(images[-1]))

    variants = ["pre", "post", "post_scaled_pre_global", "post_scaled_pre_target",
                "pre_scaled_post_global", "pre_scaled_post_target", "post_pre_output"]
    if a.position_rms:
        variants += ["post_scaled_pre_position", "pre_scaled_post_position"]
    if a.query_mode_2x2:
        variants += ["qpre_rpre", "qpre_rpost", "qpost_rpre", "qpost_rpost"]
    records = []
    with torch.no_grad():
        for i in range(len(images)):
            masked = ids[i].clone()
            if a.query_mode == "allmask":
                masked[valid[i]] = mask_id
            else:
                masked[targets[i]] = mask_id
            fixed_core = (str(cfg.relation_norm_position)
                          if a.fixed_query_core == "native" else a.fixed_query_core)
            q_pre = q_post = None
            if a.query_mode_2x2 or fixed_core == "pre":
                set_core_attention_position(model, "pre")
                q_pre, _ = model.text_online(masked, pad_id=pad_id)
            if a.query_mode_2x2 or fixed_core == "post":
                set_core_attention_position(model, "post")
                q_post, _ = model.text_online(masked, pad_id=pad_id)
            # All scale/output interventions use this same fixed query tensor.
            q = q_pre if fixed_core == "pre" else q_post
            set_core_attention_position(model, "pre")
            row = {"index": i, "source": sources[i], "variants": {v: [] for v in variants},
                   "scale_factors": {v: [] for v in variants if v.endswith(("global", "target"))}}
            for start in range(0, len(images), a.candidate_batch):
                stop = min(start + a.candidate_batch, len(images))
                qb = q.expand(stop - start, -1, -1)
                vb = valid[i].expand(stop - start, -1)
                tb = targets[i].expand(stop - start, -1)
                zb = torch.cat([source_z[j][0] for j in range(start, stop)], 0)
                zvb = torch.cat([source_z[j][1] for j in range(start, stop)], 0)
                reads = {}
                for pos in ("pre", "post"):
                    set_reader_position(model, pos)
                    reads[pos] = model.txt_from_img(qb, zb, q_valid=vb, source_valid=zvb)
                transformed = {
                    "pre": reads["pre"], "post": reads["post"],
                    "post_pre_output": reads["pre"],
                }
                modes = ["global_rms", "target_rms"]
                if a.position_rms:
                    modes += ["position_rms"]
                for mode in modes:
                    key = "post_scaled_pre_" + mode.replace("_rms", "")
                    transformed[key], factor = scale_to_reference(
                        reads["post"], reads["pre"], vb, mode, tb)
                    if mode != "position_rms":
                        row["scale_factors"][key].extend(factor.float().cpu().tolist())
                    key2 = "pre_scaled_post_" + mode.replace("_rms", "")
                    transformed[key2], factor2 = scale_to_reference(
                        reads["pre"], reads["post"], vb, mode, tb)
                    if mode != "position_rms":
                        row["scale_factors"][key2].extend(factor2.float().cpu().tolist())
                if a.query_mode_2x2:
                    for qname, qsource in (("qpre", qb), ("qpost", q_post.expand_as(qb))):
                        for rname in ("pre", "post"):
                            set_reader_position(model, rname)
                            read = model.txt_from_img(qsource, zb, q_valid=vb, source_valid=zvb)
                            transformed[f"{qname}_r{rname}"] = read
                for name, read in transformed.items():
                    ce = ce_from_read(model, cfg, read, ids[i], vb, tb,
                                      a.decoder_no_valid)
                    row["variants"][name].extend(ce.float().cpu().tolist())
            records.append(row)
            if (i + 1) % 8 == 0:
                print("QUERY", i + 1, flush=True)
    summary = {"ckpt": a.ckpt, "skip": a.skip, "seed": a.seed,
               "query_mode": a.query_mode, "query_mode_2x2": bool(a.query_mode_2x2),
               "fixed_query_core": a.fixed_query_core,
               "resolved_fixed_query_core": (str(cfg.relation_norm_position)
                                             if a.fixed_query_core == "native" else a.fixed_query_core),
               "decoder_valid": not a.decoder_no_valid, "n": len(records),
               "target_rule": "non_special_content_odd_index",
               "variants": {}, "records": records,
               "boundary": ("Same query/source/targets/decoder within each row. "
                            "Positive RMS scaling preserves reader-output direction; "
                            "post_pre_output replaces both scale and direction with Pre. "
                            "Rank99 is not directly manipulated, so this cannot identify "
                            "rank as a scalar cause or prove CE/top1 mediation.")}
    for name in variants:
        rows = [summarize(r["variants"][name], r["index"]) for r in records]
        summary["variants"][name] = {
            "top1": sum(r["top1"] for r in rows),
            "top3": sum(r["top3"] for r in rows),
            "rank0_mean": sum(r["rank0"] for r in rows) / len(rows),
            "own_ce_mean": sum(r["own"] for r in rows) / len(rows),
            "other_minus_own_mean": sum(r["other_minus_own"] for r in rows) / len(rows),
            "other_minus_own_positive": sum(r["other_minus_own"] > 0 for r in rows),
        }
        for i, r in enumerate(records):
            r.setdefault("summary", {})[name] = rows[i]
    Path(a.output).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["variants"], indent=2))
    print("WROTE", a.output)


if __name__ == "__main__":
    main()
