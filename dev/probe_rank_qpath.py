#!/usr/bin/env python3
"""C191: separate attention-Q and q-residual spectral interventions.

The transform is defined on q *after* the learned q_adapter.  This differs from
C186, where q was transformed before q_adapter.  All evaluations are read-only;
no optimizer, EMA, memory write or checkpoint save occurs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dev.probe_rank_causal import (  # noqa: E402
    SpectralTransform,
    collect_samples,
    encode_q,
    fit_spectrum,
    moments_add,
    moments_init,
    moments_result,
    target_mask,
)
from dev.probe_reader_scale_counterfactual import (  # noqa: E402
    ce_from_read,
    set_core_attention_position,
    set_reader_position,
    summarize,
)
from inference.run import load_checkpoint  # noqa: E402
from model.encoder import _ckpt  # noqa: E402


class QPathIntervention:
    """Patch one reader forward; leave all model parameters untouched.

    ``q_mode`` controls the attention Q input, ``residual_mode`` controls the
    q added to source h (Pre-LN) or entering norm1(q+h) (Post-LN).  Both use
    q_adapter output as their common baseline.  ``q_mode="identity"`` and
    ``residual_mode="identity"`` are exact native paths.
    """

    def __init__(self, reader, q_mode="identity", residual_mode="identity",
                 q_transform=None, residual_transform=None, target=None,
                 q_attn=None, q_res=None):
        if q_mode not in ("identity", "transformed", "precomputed"):
            raise ValueError(q_mode)
        if residual_mode not in ("identity", "transformed", "precomputed"):
            raise ValueError(residual_mode)
        self.reader = reader
        self.q_mode = q_mode
        self.residual_mode = residual_mode
        self.q_transform = q_transform
        self.residual_transform = residual_transform
        self.target = target
        self.q_attn = q_attn
        self.q_res = q_res
        self.original_forward = None
        self.captured = {}

    def _apply(self, transform, q, target):
        if transform is None or target is None:
            return q
        out = q.clone()
        rows = q[:1][0][target]
        transformed = transform.apply_rows(q[:1], rows)
        out[:, target] = transformed[0]
        return out

    def __enter__(self):
        reader = self.reader
        self.original_forward = reader.forward

        def forward(q, source, q_valid=None, source_valid=None):
            if self.q_mode == "precomputed" or self.residual_mode == "precomputed":
                if self.q_attn is None or self.q_res is None:
                    raise ValueError("precomputed paths require q_attn and q_res")
                q_attn, q_res = self.q_attn, self.q_res
            else:
                q_adapted = reader.q_adapter(q) if reader.q_adapter is not None else q
                # Fit mu/U on adapter output.  Always apply transforms to this
                # same adapted coordinate system, never to pre-adapter q.
                q_attn = (self._apply(self.q_transform, q_adapted, self.target)
                          if self.q_mode == "transformed" else q_adapted)
                q_res = (self._apply(self.residual_transform, q_adapted, self.target)
                         if self.residual_mode == "transformed" else q_adapted)
            # Clone immediately: q_attn/q_res may be caller-owned buffers and
            # must not be aliased after the context exits or later batches run.
            self.captured["q_attention"] = q_attn.detach().clone()
            self.captured["q_residual"] = q_res.detach().clone()
            h = _ckpt(reader._attend, q_attn, source, source_valid,
                      enabled=reader.grad_checkpoint, training=reader.training)
            if reader.norm_position == "post":
                x = reader.norm1(q_res + h)
                x = reader.norm2(x + reader.mlp(x))
            else:
                x = q_res + reader.norm1(h)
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


def variants():
    return [
        "identity",
        "topflatten_both",
        "topflatten_qproj",
        "topflatten_residual",
        "random_both",
        "random_qproj",
        "random_residual",
        "trace_both",
        "same_weight_other_core",
    ]


def intervention_for(name, transforms):
    if name == "identity":
        return "identity", "identity", None, None
    if name.endswith("_both"):
        base = name[:-5]
        return "transformed", "transformed", transforms[base], transforms[base]
    if name.endswith("_qproj"):
        base = name[:-6]
        return "transformed", "identity", transforms[base], None
    if name.endswith("_residual"):
        base = name[:-9]
        return "identity", "transformed", None, transforms[base]
    raise ValueError(name)


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pre_ckpt")
    ap.add_argument("post_ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--window-skip", type=int, required=True)
    ap.add_argument("--eval-samples", type=int, default=32)
    ap.add_argument("--calibration-skip", type=int, default=64)
    ap.add_argument("--calibration-samples", type=int, default=32)
    ap.add_argument("--candidate-batch", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if a.pre_ckpt != a.post_ckpt:
        raise SystemExit("C191 qpath currently requires the same checkpoint in both arms")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    man = json.loads(Path(a.manifest).read_text())
    models, cfgs, toks = {}, {}, {}
    for arm in ("pre", "post"):
        model, cfg, tok = load_checkpoint(a.pre_ckpt, device)
        model.eval()
        set_reader_position(model, arm)
        models[arm], cfgs[arm], toks[arm] = model, cfg, tok

    fits = {}
    for arm in ("pre", "post"):
        model, cfg, tok = models[arm], cfgs[arm], toks[arm]
        cal = collect_samples(model, cfg, tok, man, a.calibration_skip,
                              a.calibration_samples, device)
        rows = []
        for s in cal:
            q = encode_q(model, s, arm, tok.pad_id)
            # Fit on q_adapter output, matching the intervention site.
            q = model.txt_from_img.q_adapter(q) if model.txt_from_img.q_adapter else q
            rows.append(q[0][s["target"]].float())
        fits[arm] = fit_spectrum(torch.cat(rows, 0))
        fits[arm]["raw_indices"] = [s["raw_index"] for s in cal]
        print("FIT", arm, fits[arm]["n"], "trace", fits[arm]["trace"],
              "positive", fits[arm]["positive_count"], flush=True)

    samples = {}
    for arm in ("pre", "post"):
        samples[arm] = collect_samples(models[arm], cfgs[arm], toks[arm], man,
                                       a.window_skip, a.eval_samples, device)
        overlap = {s["raw_index"] for s in samples[arm]} & set(fits[arm]["raw_indices"])
        if overlap:
            raise ValueError(f"calibration/eval overlap for {arm}: {sorted(overlap)}")

    names = variants()
    moment_names = [f"{name}:{path}" for name in names
                    for path in ("attn", "residual")]
    moments = {(arm, name): moments_init(cfgs[arm].dim, device)
               for arm in ("pre", "post") for name in moment_names}
    records = []
    for qi in range(a.eval_samples):
        s = samples["pre"][qi]
        row = {"index": qi, "raw_index": s["raw_index"],
               "target_tokens": int(s["target"].sum()), "variants": {},
               "perturbation": {}}
        for arm in ("pre", "post"):
            model, cfg = models[arm], cfgs[arm]
            tok = toks[arm]
            set_core_attention_position(model, arm)
            q0 = encode_q(model, s, arm, tok.pad_id)
            reader = model.txt_from_img
            q_adapted = reader.q_adapter(q0) if reader.q_adapter is not None else q0
            other = "post" if arm == "pre" else "pre"
            transforms = {
                "topflatten": SpectralTransform(
                    "topflatten_rowenergy", fits[arm], fits[other], top_k=a.top_k),
                "trace": SpectralTransform("trace_match", fits[arm], fits[other]),
                "random": SpectralTransform("random_direction", fits[arm], fits[other]),
            }
            rows = q_adapted[0][s["target"]]
            flat_rows = transforms["topflatten"].apply_rows(q_adapted, rows)
            delta_rms = (flat_rows.float() - rows.float()).square().mean(-1).sqrt()
            transforms["random"].random_delta_rms = delta_rms
            transforms["random"].query_seed = qi
            row["perturbation"][arm] = {
                "topflatten_delta_rms": float(delta_rms.mean()),
                "topflatten_row_energy_ratio": float(
                    ((flat_rows.float() - fits[arm]["mu"]).square().mean(-1).sqrt() /
                     (rows.float() - fits[arm]["mu"]).square().mean(-1).sqrt().clamp_min(1e-12)).mean()),
            }
            row["variants"][arm] = {}
            for name in names:
                if name == "same_weight_other_core":
                    continue  # encoded and evaluated separately below
                q_mode, residual_mode, qt, rt = intervention_for(name, transforms)
                # Spectral bookkeeping uses the same B=1 adapted q and the
                # same deterministic transform as candidate evaluation.  It
                # is independent of candidate-batch SDPA and never used as a
                # B>1 substitute q in the forward pass.
                q_attn_stat = (qt.apply_rows(q_adapted, rows)
                               if q_mode == "transformed" else rows)
                q_res_stat = (rt.apply_rows(q_adapted, rows)
                              if residual_mode == "transformed" else rows)
                moments_add(moments[(arm, name + ":attn")], q_attn_stat)
                moments_add(moments[(arm, name + ":residual")], q_res_stat)
                ces = []
                arm_samples = samples[arm]
                for start in range(0, len(arm_samples), a.candidate_batch):
                    stop = min(start + a.candidate_batch, len(arm_samples))
                    count = stop - start
                    qb = q0.expand(count, -1, -1)
                    vb = s["valid"].unsqueeze(0).expand(count, -1)
                    tb = s["target"].unsqueeze(0).expand(count, -1)
                    zb = torch.cat([arm_samples[j]["zi"] for j in range(start, stop)], 0)
                    zvb = torch.cat([arm_samples[j]["vi"] for j in range(start, stop)], 0)
                    # Re-run q_adapter at the actual candidate batch size.
                    # SDPA has batch-shape-dependent kernels, so expanding a
                    # B=1 adapted q is not bit-equivalent to the native path.
                    # _apply copies the first transformed row to all candidates.
                    with QPathIntervention(reader, q_mode, residual_mode, qt, rt,
                                           s["target"]):
                        read = reader(qb, zb, q_valid=vb, source_valid=zvb)
                    ce = ce_from_read(model, cfg, read, s["ids"], vb, tb, False)
                    ces.extend(ce.float().cpu().tolist())
                row["variants"][arm][name] = ces
            # Same-weight other-core q is encoded separately and evaluated in
            # both paths; this is a direction/geometry control, not a pure eigenvalue swap.
            q_other = encode_q(model, s, other, tok.pad_id)
            reader = model.txt_from_img
            ces = []
            for start in range(0, len(samples[arm]), a.candidate_batch):
                stop = min(start + a.candidate_batch, len(samples[arm]))
                count = stop - start
                qb = q_other.expand(count, -1, -1)
                vb = s["valid"].unsqueeze(0).expand(count, -1)
                tb = s["target"].unsqueeze(0).expand(count, -1)
                zb = torch.cat([samples[arm][j]["zi"] for j in range(start, stop)], 0)
                zvb = torch.cat([samples[arm][j]["vi"] for j in range(start, stop)], 0)
                read = reader(qb, zb, q_valid=vb, source_valid=zvb)
                ce = ce_from_read(model, cfg, read, s["ids"], vb, tb, False)
                ces.extend(ce.float().cpu().tolist())
            row["variants"][arm]["same_weight_other_core"] = ces
            moments_add(moments[(arm, "same_weight_other_core:attn")],
                        q_other[0][s["target"]])
            moments_add(moments[(arm, "same_weight_other_core:residual")],
                        q_other[0][s["target"]])
        records.append(row)
        if (qi + 1) % 8 == 0:
            print("QUERY", qi + 1, flush=True)

    result = {
        "schema": "c191_rank_qpath_v1", "window_skip": a.window_skip,
        "calibration_skip": a.calibration_skip, "top_k": a.top_k,
        "intervention_site": "after q_adapter; before attention Q and/or q residual",
        "n": len(records), "variants": names, "records": records,
        "manipulation": {arm: {name: moments_result(moments[(arm, name)])
                               for name in moment_names}
                         for arm in ("pre", "post")},
        "calibration": {arm: {**{k: v for k, v in fits[arm].items()
                                if k not in ("mu", "lam", "U")},
                              "eigenvalues": fits[arm]["lam"].cpu().tolist()}
                        for arm in fits},
        "args": vars(a), "checkpoints": {"path": a.pre_ckpt},
        "boundary": ("Same C66 checkpoint; pre/post are core-attention/reader formulas, "
                     "not trained arms. q_projection leaves residual q unchanged; "
                     "q_residual leaves attention Q unchanged. Rank99 is an aggregate "
                     "target-row statistic. No training, semantic recovery or general "
                     "rank-independent claim.")}
    for arm in ("pre", "post"):
        result.setdefault("summary", {})[arm] = {}
        for name in names:
            rows = [summarize(r["variants"][arm][name], i) for i, r in enumerate(records)]
            result["summary"][arm][name] = {
                "top1": sum(x["top1"] for x in rows),
                "top3": sum(x["top3"] for x in rows),
                "rank0_mean": sum(x["rank0"] for x in rows) / len(rows),
                "own_ce_mean": sum(x["own"] for x in rows) / len(rows),
                "other_minus_own_mean": sum(x["other_minus_own"] for x in rows) / len(rows),
            }
            for i, r in enumerate(records):
                r.setdefault("summary", {}).setdefault(arm, {})[name] = rows[i]
    Path(a.output).write_text(json.dumps(result, indent=2) + "\n")
    print("WROTE", a.output)


if __name__ == "__main__":
    main()
