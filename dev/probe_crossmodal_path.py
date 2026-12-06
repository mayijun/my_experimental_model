#!/usr/bin/env python3
"""Cross-modal source-path geometry: Z, V, attention and attended output.

Usage:
  python dev/probe_crossmodal_path.py CKPT MANIFEST --samples 8 --output out.json

For each paired sample and a deterministic other source, reports detached fp32
mean absolute differences after RMS-normalization, plus within-sample token
cosine and attention concentration. This is a read-only representation probe;
it does not measure retrieval, semantic correspondence or causal necessity.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from inference.run import load_checkpoint  # noqa: E402


def rms(x, mask=None):
    x = x.detach().float()
    if mask is not None:
        x = x[mask] if x.ndim == 3 else x.transpose(1, 2)[mask]
    return float(x.square().mean().sqrt().clamp_min(1e-12))


def normalized_diff(a, b, mask=None):
    af, bf = a.detach().float(), b.detach().float()
    if mask is not None:
        if af.ndim == 3:
            af, bf = af[mask], bf[mask]
        elif af.ndim == 4:
            af, bf = af.transpose(1, 2)[mask], bf.transpose(1, 2)[mask]
    scale = 0.5 * (af.square().mean().sqrt() + bf.square().mean().sqrt()).clamp_min(1e-12)
    return float((af - bf).abs().mean() / scale)


def token_cos(x):
    y = F.normalize(x.detach().float(), dim=-1)
    if y.size(1) < 2:
        return None
    cm = y[0] @ y[0].t()
    n = y.size(1)
    return float((cm.sum() - n) / (n * (n - 1)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("manifest")
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA")
    device = torch.device("cuda")
    model, cfg, tok = load_checkpoint(args.ckpt, device)
    model.eval()
    pad_id, mask_id = tok.pad_id, tok.mask_id
    manifest = json.loads(Path(args.manifest).read_text())
    gen = mixture_iterator(manifest["eval"], tok, pad_id, cfg.text_len,
                          cfg.image_size, seed=args.seed, shuffle_buffer=0,
                          augment=False)
    dtype = next(model.image_online.parameters()).dtype
    orig_sdpa = F.scaled_dot_product_attention
    records = []

    with torch.no_grad():
        for i in range(args.samples):
            img, ids = next(gen)
            other_img, other_ids = next(gen)
            img = img.unsqueeze(0).to(device, dtype=dtype)
            other_img = other_img.unsqueeze(0).to(device, dtype=dtype)
            ids = torch.as_tensor(ids).unsqueeze(0).to(device)
            valid_t = ids != pad_id
            txt = ids.masked_fill(valid_t, mask_id)
            z, iv = model.image_online(img)
            oz, oiv = model.image_online(other_img)
            q, _ = model.text_online(txt, pad_id=pad_id)
            captured = {"calls": []}
            own_weights = []
            own_attn_out = []

            def sdpa(qv, kv, vv, attn_mask=None, *a, **kw):
                scores = (qv.float() @ kv.float().transpose(-1, -2)) / math.sqrt(qv.size(-1))
                if attn_mask is not None:
                    scores = scores.masked_fill(~attn_mask, float("-inf"))
                w = scores.softmax(-1)
                ent = -(w * w.clamp_min(1e-12).log()).sum(-1)
                attn_out = orig_sdpa(qv, kv, vv, attn_mask=attn_mask)
                call = {
                    "q_rms": rms(qv, valid_t), "k_rms": rms(kv), "v_rms": rms(vv),
                    "logits_std": float(scores.std()),
                    "entropy_over_logL": float((ent / math.log(w.size(-1))).mean()),
                    "effective_keys": float(ent.exp().mean()),
                    "mean_max_weight": float(w.max(-1).values.mean()),
                    "attention_output_rms": rms(attn_out, valid_t),
                }
                captured["calls"].append(call)
                if len(captured["calls"]) == 1:
                    own_weights.append(w.detach().clone())
                    own_attn_out.append(attn_out.detach().clone())
                elif len(captured["calls"]) == 2 and own_weights:
                    captured["weight_l1_other_vs_own"] = float(
                        (w - own_weights[0]).abs().sum(-1).mean())
                    captured["attention_out_norm_absdiff"] = normalized_diff(
                        attn_out, own_attn_out[0], valid_t)
                return attn_out

            branch_outputs = {}
            handles = []
            for name in ("out", "norm1", "norm2", "mlp"):
                module = getattr(model.txt_from_img, name)

                def hook(_mod, _inp, out, name=name):
                    branch_outputs.setdefault(name, []).append(out.detach().clone())

                handles.append(module.register_forward_hook(hook))
            with mock.patch("model.representation.F.scaled_dot_product_attention", side_effect=sdpa):
                own = model.txt_from_img(q, z, q_valid=valid_t, source_valid=iv)
                other = model.txt_from_img(q, oz, q_valid=valid_t, source_valid=oiv)
            for handle in handles:
                handle.remove()
            for name, values in branch_outputs.items():
                if len(values) >= 2:
                    captured[f"{name}_rms"] = rms(values[0], valid_t)
                    captured[f"{name}_other_norm_absdiff"] = normalized_diff(
                        values[1], values[0], valid_t)
            captured["query_input_rms"] = rms(q, valid_t)
            call0 = captured["calls"][0]
            captured.update({k: v for k, v in call0.items() if k != "calls"})
            captured.pop("calls")
            qkv = model.txt_from_img.qkv
            v_proj = F.linear(z, qkv.weight[2 * cfg.dim:], qkv.bias[2 * cfg.dim:])
            ov_proj = F.linear(oz, qkv.weight[2 * cfg.dim:], qkv.bias[2 * cfg.dim:])
            records.append({
                "index": i,
                "n_text": int(valid_t.sum()),
                "z_rms": rms(z), "z_token_cos": token_cos(z),
                "z_other_norm_absdiff": normalized_diff(z, oz),
                "v_rms": rms(v_proj), "v_token_cos": token_cos(v_proj),
                "v_other_norm_absdiff": normalized_diff(v_proj, ov_proj),
                "reader_other_norm_absdiff": normalized_diff(other, own, valid_t),
                "reader_rms": rms(own, valid_t),
                **captured,
            })
            print(json.dumps(records[-1]), flush=True)

    keys = [k for k in records[0] if k not in ("index", "n_text")]
    summary = {"ckpt": args.ckpt, "samples": len(records), "seed": args.seed,
               "mean": {k: sum(r[k] for r in records) / len(records) for k in keys},
               "boundary": "Descriptive geometry only; no retrieval or causal claim.",
               "records": records}
    Path(args.output).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["mean"], indent=2))


if __name__ == "__main__":
    main()
