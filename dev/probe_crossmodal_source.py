#!/usr/bin/env python3
"""配对测量图像 source 对文本条件 CE 的边际影响（通用只读诊断）。

用法：
  python dev/probe_crossmodal_source.py CKPT MANIFEST --samples 16 --output out.json

对同一文本上下文与确定性 mask，比较 own / other / zero-attention：
- other：另一条样本的图像 source；
- zero-attention：仅把 reader 的 _attend 输出置零，保留 query 残差与 MLP。
CE 用 fp32 logits 计算，避免 bf16 把微小差异量化为 0。

边界：这不是检索、配对准确率或语义对齐证明；只覆盖指定 checkpoint、
数据采样、mask 和样本数。不修改权重，不保存梯度或优化器状态。
"""
import argparse
import json
import statistics
import sys
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from inference.run import load_checkpoint  # noqa: E402
from training.losses import text_reconstruction_loss  # noqa: E402
from dev.common.ckpt import text_content_mask  # noqa: E402
from dev.common.reader import scale_reader_query_residual  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("manifest")
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--all-mask-query", action="store_true",
                   help="诊断时把所有有效文本位置替换为 mask")
    p.add_argument("--all-valid-targets", action="store_true",
                   help="CE 评估全部有效文本位置，而非固定奇数内容位置")
    p.add_argument("--token-breakdown", action="store_true",
                   help="额外按非特殊内容词/特殊token汇总逐位置CE；只影响诊断输出")
    p.add_argument("--token-records", action="store_true",
                   help="保存每个目标位置的own/other/zero CE、位置、token id与内容标记；需同时--token-breakdown")
    p.add_argument("--attention-gains", type=float, nargs="+", default=[],
                   help="只读缩放 _attend 原始输出；会被后续 LayerNorm 基本抵消，用于验证尺度不变性")
    p.add_argument("--residual-gains", type=float, nargs="+", default=[],
                   help="只读缩放 norm1(_attend) 后的残差分支；1=原始，作用在 q+gain*norm1(h)")
    p.add_argument("--query-residual-scale", type=float, default=1.0,
                   help="诊断缩放 reader 残差 q：g 时 x=g*q+norm1(h)；0 不移除注意力 Q，只移除残差 q")
    p.add_argument("--direct-text-baseline", action="store_true",
                   help="额外把干净 online 文本 Z 直接送入 text_decoder（绕过 reader/query）")
    p.add_argument("--decoder-valid", action="store_true",
                   help="C47：own/other/zero 文本 decoder 接收目标 valid；默认保持历史 no-valid 训练路径")
    p.add_argument("--decoder-fp32", action="store_true",
                   help="仅将text_decoder权重/输入转fp32；编码器/reader仍bf16，用于评分精度审计")
    p.add_argument("--source-kind", choices=["image", "text"], default="image",
                   help="image=正常图像源；text=干净文本 Z 的 oracle 通路上限，不是可训练跨模态方案")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--skip", type=int, default=0,
                   help="按固定数据流顺序先跳过的样本数；用于不同 eval 窗口")
    p.add_argument("--shuffle-buffer", type=int, default=0)
    p.add_argument("--split", choices=["eval", "train"], default="eval",
                   help="eval=manifest eval（默认）；train=manifest train（训练分布探针，不等于已记忆样本）")
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)
    if args.token_records and not args.token_breakdown:
        p.error("--token-records requires --token-breakdown")

    if not torch.cuda.is_available():
        raise SystemExit("该探针需要 CUDA（checkpoint 按 bf16 加载）")
    device = torch.device("cuda")
    model, cfg, tokenizer = load_checkpoint(args.ckpt, device)
    model.eval()
    if args.decoder_fp32:
        model.text_decoder.float()
    pad_id, mask_id = tokenizer.pad_id, tokenizer.mask_id
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if args.split not in manifest or not manifest[args.split]:
        raise SystemExit(f"manifest 缺少非空 split={args.split!r}")
    gen = mixture_iterator(
        manifest[args.split], tokenizer, pad_id, cfg.text_len, cfg.image_size,
        seed=args.seed, shuffle_buffer=args.shuffle_buffer,
        include_source=True, augment=False)
    for _ in range(args.skip):
        next(gen)
    input_dtype = next(model.image_online.parameters()).dtype

    records = []
    direct_text_records = []
    token_breakdown_values = {"content": [], "special": []}
    token_records = []
    gain_records = {f"attend:{g}": [] for g in args.attention_gains}
    gain_records.update({f"residual:{g}": [] for g in args.residual_gains})
    skipped = 0
    with torch.no_grad():
        for i in range(args.samples):
            img, ids, source = next(gen)
            other_img, other_ids, other_source = next(gen)
            img = img.unsqueeze(0).to(device=device, dtype=input_dtype)
            other_img = other_img.unsqueeze(0).to(device=device, dtype=input_dtype)
            ids = torch.as_tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
            other_ids = torch.as_tensor(other_ids, dtype=torch.long).unsqueeze(0).to(device)
            valid_t = ids != pad_id
            other_valid_t = other_ids != pad_id
            content_t = text_content_mask(ids, tokenizer, pad_id)
            q = content_t.to(torch.long).cumsum(dim=1) - 1
            # 稀疏模式固定选择奇数内容序号，且至少 4 个非特殊 token；不随机变化。
            # all-valid 仍保留原有“全部非 pad 位置”口径，包括句界特殊 token。
            replaced = (valid_t if args.all_valid_targets
                        else content_t & ((q[0] % 2 == 1)) & (content_t.sum() >= 4))
            if int(replaced.sum()) == 0:
                skipped += 1
                continue
            txt_masked = ids.clone()
            txt_masked[replaced] = mask_id
            if args.all_mask_query:
                txt_masked[valid_t] = mask_id
            img_z, valid_i = model.image_online(img)
            own_source_z, own_source_valid = img_z, valid_i
            other_z, other_valid = model.image_online(other_img)
            if args.source_kind == "text":
                # Oracle only: clean text states include the answer tokens. This
                # measures whether the existing reader/decoder can exploit a
                # sample-specific source; it is not a trainable image pathway.
                own_source_z, own_source_valid = model.text_online(ids, pad_id=pad_id)
                other_z, other_valid = model.text_online(other_ids, pad_id=pad_id)
            txt_ctx, _ = model.text_online(txt_masked, pad_id=pad_id)

            def conditional(image_z, image_valid, zero_attention=False, gain=None,
                            residual_gain=None):
                with scale_reader_query_residual(
                        model.txt_from_img, args.query_residual_scale):
                    if zero_attention:
                        with mock.patch.object(
                                model.txt_from_img, "_attend",
                                return_value=img_z.new_zeros(1, valid_t.size(1), cfg.dim)):
                            z = model.txt_from_img(
                                txt_ctx, image_z, q_valid=valid_t, source_valid=image_valid)
                    elif gain is not None and gain != 1.0:
                        original_attend = model.txt_from_img._attend

                        def scaled_attend(*attend_args, **attend_kwargs):
                            return original_attend(*attend_args, **attend_kwargs) * gain

                        with mock.patch.object(model.txt_from_img, "_attend",
                                               side_effect=scaled_attend):
                            z = model.txt_from_img(
                                txt_ctx, image_z, q_valid=valid_t, source_valid=image_valid)
                    elif residual_gain is not None and residual_gain != 1.0:
                        def scale_norm_output(_module, _inputs, output):
                            return output * residual_gain

                        handle = model.txt_from_img.norm1.register_forward_hook(
                            scale_norm_output)
                        try:
                            z = model.txt_from_img(
                                txt_ctx, image_z, q_valid=valid_t, source_valid=image_valid)
                        finally:
                            handle.remove()
                    else:
                        z = model.txt_from_img(
                            txt_ctx, image_z, q_valid=valid_t, source_valid=image_valid)
                _loss, logits, ce_valid = text_reconstruction_loss(
                    model.text_decoder, z, ids, pad_id,
                    source_is_text=False, valid=valid_t if args.decoder_valid else None,
                    loss_valid=replaced, decoder_input_float=args.decoder_fp32)
                loss = F.cross_entropy(logits.float(), ids[ce_valid])
                return loss, z, logits, int(ce_valid.sum())

            own_loss, own_read, own_logits, n_ce = conditional(own_source_z, own_source_valid)
            other_loss, other_read, other_logits, _ = conditional(other_z, other_valid)
            zero_loss, zero_read, zero_logits, _ = conditional(
                own_source_z, own_source_valid, zero_attention=True)
            if args.direct_text_baseline:
                direct_loss, direct_logits, direct_valid = text_reconstruction_loss(
                    model.text_decoder, model.text_online(ids, pad_id=pad_id)[0],
                    ids, pad_id, source_is_text=True, valid=valid_t,
                    loss_valid=replaced)
                direct_text_records.append({
                    "index": i, "ce": float(direct_loss),
                    "n_ce": int(direct_valid.sum()),
                    "target_logit_mean": float(direct_logits.float().gather(
                        -1, ids[replaced].unsqueeze(-1)).mean()),
                })
            if args.token_breakdown:
                # 与 overall CE 使用同一 query/decoder/目标集合，只按目标 id 是否
                # 为非特殊内容词分组；保存逐位置 sum/count，避免短序列均值重复等权。
                with torch.no_grad():
                    # text_reconstruction_loss 只返回 ce_valid 位置的扁平 logits；
                    # 此处 replaced 已是 target_valid & loss_valid 的最终集合。
                    def full_position_ce(logits):
                        values = F.cross_entropy(
                            logits.float(), ids[replaced], reduction="none")
                        out = torch.zeros(ids.shape, device=ids.device, dtype=values.dtype)
                        out[replaced] = values
                        return out

                    per_token_own = full_position_ce(own_logits)
                    per_token_other = full_position_ce(other_logits)
                    per_token_zero = full_position_ce(zero_logits)
                    group_masks = {
                        "content": replaced & content_t,
                        "special": replaced & ~content_t,
                    }
                    if args.token_records:
                        positions = torch.nonzero(replaced[0], as_tuple=False).flatten()
                        for pos in positions.tolist():
                            token_records.append({
                                "index": i, "position": int(pos),
                                "content_position": int(q[0, pos]),
                                "token_id": int(ids[0, pos]),
                                "is_content": bool(content_t[0, pos]),
                                "valid_length": int(valid_t.sum()),
                                "own_ce": float(per_token_own[0, pos]),
                                "other_ce": float(per_token_other[0, pos]),
                                "zero_attention_ce": float(per_token_zero[0, pos]),
                            })
                    for group, mask in group_masks.items():
                        count = int(mask.sum())
                        if count:
                            token_breakdown_values[group].append({
                                "own_sum": float(per_token_own[mask].sum()),
                                "other_sum": float(per_token_other[mask].sum()),
                                "zero_sum": float(per_token_zero[mask].sum()),
                                "count": count,
                            })
            own_loss, other_loss, zero_loss = map(
                lambda x: float(x), (own_loss, other_loss, zero_loss))
            if args.source_kind == "image":
                source_z_diff = float((other_z - own_source_z).abs().mean())
            else:
                def _pooled(z, valid):
                    mask = valid.to(z.dtype).unsqueeze(-1)
                    return (z * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                source_z_diff = float(
                    (_pooled(other_z, other_valid) - _pooled(own_source_z, own_source_valid))
                    .abs().mean())
            for gain_key in gain_records:
                kind, value = gain_key.split(":", 1)
                gain = float(value)
                kwargs = ({"gain": gain} if kind == "attend"
                          else {"residual_gain": gain})
                g_own, g_own_read, g_own_logits, _ = conditional(
                    own_source_z, own_source_valid, **kwargs)
                g_other, g_other_read, g_other_logits, _ = conditional(
                    other_z, other_valid, **kwargs)
                gain_records[gain_key].append({
                    "index": i, "own": float(g_own), "other": float(g_other),
                    "delta_other_minus_own": float(g_other - g_own),
                    "reader_z_absdiff_other_vs_own": float(
                        (g_other_read - g_own_read).abs().mean()),
                    "logits_other_absdiff": float(
                        (g_other_logits.float() - g_own_logits.float()).abs().mean()),
                    "target_logit_other_minus_own": float(
                        (g_other_logits.float() - g_own_logits.float())
                        .gather(-1, ids[replaced].unsqueeze(-1)).mean()),
                })
            records.append({
                "index": i, "source": source, "other_source": other_source,
                "same_source_type": source == other_source,
                "source_kind": args.source_kind,
                "n_ce": n_ce, "n_text": int(valid_t.sum()),
                "image_input_absdiff_other_vs_own": (
                    float((other_img - img).abs().mean()) if args.source_kind == "image" else None),
                "source_z_absdiff_other_vs_own": source_z_diff,
                "reader_z_absdiff_other_vs_own": float((other_read - own_read).abs().mean()),
                "reader_z_absdiff_zeroattn_vs_own": float((zero_read - own_read).abs().mean()),
                "logits_other_absdiff": float((other_logits.float() - own_logits.float()).abs().mean()),
                "logits_zeroattn_absdiff": float((zero_logits.float() - own_logits.float()).abs().mean()),
                "logits_own_rms": float(own_logits.float().square().mean().sqrt()),
                "target_logit_other_minus_own": float(
                    (other_logits.float() - own_logits.float())
                    .gather(-1, ids[replaced].unsqueeze(-1)).mean()),
                "target_logit_zeroattn_minus_own": float(
                    (zero_logits.float() - own_logits.float())
                    .gather(-1, ids[replaced].unsqueeze(-1)).mean()),
                "own": own_loss, "other": other_loss, "zero_attention": zero_loss,
                "delta_other_minus_own": other_loss - own_loss,
                "delta_zeroattn_minus_own": zero_loss - own_loss,
            })

    n = max(len(records), 1)
    def mean(key):
        values = [r[key] for r in records if r.get(key) is not None]
        return sum(values) / len(values) if values else None

    numeric_keys = [
        "n_ce", "own", "other", "zero_attention",
        "delta_other_minus_own", "delta_zeroattn_minus_own",
        "image_input_absdiff_other_vs_own", "source_z_absdiff_other_vs_own",
        "reader_z_absdiff_other_vs_own", "reader_z_absdiff_zeroattn_vs_own",
        "logits_other_absdiff", "logits_zeroattn_absdiff", "logits_own_rms",
        "target_logit_other_minus_own", "target_logit_zeroattn_minus_own",
    ]

    def group_summary(rows):
        if not rows:
            return {"n": 0}
        return {
            "n": len(rows),
            **{f"mean_{k}": (
                sum(r[k] for r in rows if r.get(k) is not None)
                / max(sum(r.get(k) is not None for r in rows), 1)
                if any(r.get(k) is not None for r in rows) else None)
               for k in numeric_keys},
            "other_worse_count": sum(r["delta_other_minus_own"] > 0 for r in rows),
            "zeroattn_worse_count": sum(r["delta_zeroattn_minus_own"] > 0 for r in rows),
            "target_logit_other_higher_count": sum(
                r["target_logit_other_minus_own"] > 0 for r in rows),
        }

    by_source = {}
    for source in sorted({r["source"] for r in records}):
        by_source[source] = group_summary([r for r in records if r["source"] == source])
    by_source["__same_source_type__"] = group_summary(
        [r for r in records if r["same_source_type"]])
    by_source["__cross_source_type__"] = group_summary(
        [r for r in records if not r["same_source_type"]])

    gain_summary = {}
    for gain_text, rows in gain_records.items():
        if rows:
            deltas = [r["delta_other_minus_own"] for r in rows]
            gain_summary[gain_text] = {
                "n": len(rows),
                "mean_own_ce": sum(r["own"] for r in rows) / len(rows),
                "mean_other_ce": sum(r["other"] for r in rows) / len(rows),
                "mean_delta_other_minus_own": sum(deltas) / len(rows),
                "median_delta_other_minus_own": statistics.median(deltas),
                "other_worse_count": sum(x > 0 for x in deltas),
                "mean_reader_z_absdiff_other_vs_own": sum(
                    r["reader_z_absdiff_other_vs_own"] for r in rows) / len(rows),
                "mean_logits_other_absdiff": sum(
                    r["logits_other_absdiff"] for r in rows) / len(rows),
                "mean_target_logit_other_minus_own": sum(
                    r["target_logit_other_minus_own"] for r in rows) / len(rows),
            }

    token_breakdown = {}
    for group, rows in token_breakdown_values.items():
        count = sum(r["count"] for r in rows)
        if count:
            own_sum = sum(r["own_sum"] for r in rows)
            other_sum = sum(r["other_sum"] for r in rows)
            zero_sum = sum(r["zero_sum"] for r in rows)
            token_breakdown[group] = {
                "n_tokens": count, "n_sequences": len(rows),
                "own_ce": own_sum / count, "other_ce": other_sum / count,
                "zero_attention_ce": zero_sum / count,
                "other_minus_own": (other_sum - own_sum) / count,
                "zeroattn_minus_own": (zero_sum - own_sum) / count,
            }
    summary = {
        "ckpt": args.ckpt, "samples_requested": args.samples,
        "samples_used": len(records), "skipped_no_replaced_tokens": skipped,
        "all_mask_query": bool(args.all_mask_query),
        "query_residual_scale": float(args.query_residual_scale),
        "query_residual_semantics": "x=g*q+norm1(_attend); Q/K/V attention unchanged; g=0 does not zero attention Q",
        "all_valid_targets": bool(args.all_valid_targets),
        "decoder_valid": bool(args.decoder_valid),
        "decoder_fp32_only": bool(args.decoder_fp32),
        "source_kind": args.source_kind, "seed": args.seed,
        "skip": args.skip, "shuffle_buffer": args.shuffle_buffer,
        "target_rule": ("all_valid" if args.all_valid_targets
                        else "non_special_content_odd_index"),
        "split": args.split,
        "split_boundary": ("训练分布流；shuffle_buffer=0 且不保证是本 run 实际见过/记住的样本"
                           if args.split == "train" else "未参与本报告训练的 eval 流"),
        "mean_n_ce": mean("n_ce"),
        "mean_own_ce": mean("own"), "mean_other_ce": mean("other"),
        "mean_zero_attention_ce": mean("zero_attention"),
        "mean_delta_other_minus_own": mean("delta_other_minus_own"),
        "mean_delta_zeroattn_minus_own": mean("delta_zeroattn_minus_own"),
        "other_worse_count": sum(r["delta_other_minus_own"] > 0 for r in records),
        "zeroattn_worse_count": sum(r["delta_zeroattn_minus_own"] > 0 for r in records),
        "mean_image_input_absdiff_other_vs_own": mean("image_input_absdiff_other_vs_own"),
        "mean_source_z_absdiff_other_vs_own": mean("source_z_absdiff_other_vs_own"),
        "mean_reader_z_absdiff_other_vs_own": mean("reader_z_absdiff_other_vs_own"),
        "mean_reader_z_absdiff_zeroattn_vs_own": mean("reader_z_absdiff_zeroattn_vs_own"),
        "mean_logits_other_absdiff": mean("logits_other_absdiff"),
        "mean_logits_zeroattn_absdiff": mean("logits_zeroattn_absdiff"),
        "mean_logits_own_rms": mean("logits_own_rms"),
        "mean_target_logit_other_minus_own": mean("target_logit_other_minus_own"),
        "mean_target_logit_zeroattn_minus_own": mean("target_logit_zeroattn_minus_own"),
        "target_logit_other_higher_count": sum(
            r["target_logit_other_minus_own"] > 0 for r in records),
        "direct_text_decoder_baseline": {
            "n": len(direct_text_records),
            "mean_ce": (sum(r["ce"] for r in direct_text_records)
                        / max(1, len(direct_text_records))),
            "mean_target_logit": (sum(r["target_logit_mean"] for r in direct_text_records)
                                  / max(1, len(direct_text_records))),
            "records": direct_text_records,
            "boundary": "干净文本Z直接进入text_decoder，绕过reader和masked query；含答案，仅诊断自重建可读性，不是跨模态检索或严格上界。",
        },
        "by_source": by_source,
        "token_breakdown": token_breakdown,
        "token_records": token_records,
        "attention_gain_summary": gain_summary,
        "attention_gain_records": gain_records,
        "boundary": ("ORACLE clean-text source, including answer tokens; only an upper-bound "
                     "pathway diagnostic, never a trainable image alignment result. "
                     if args.source_kind == "text" else "") +
                    "Only source sensitivity at this checkpoint/sample/mask; "
                    "not retrieval, pairing accuracy, semantic alignment or convergence.",
        "records": records,
    }
    Path(args.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
