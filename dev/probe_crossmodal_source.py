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
import sys
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from inference.run import load_checkpoint  # noqa: E402
from model.encoder import content_position_ids  # noqa: E402
from training.losses import text_reconstruction_loss  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("manifest")
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--all-mask-query", action="store_true",
                   help="诊断时把所有有效文本位置替换为 mask")
    p.add_argument("--all-valid-targets", action="store_true",
                   help="CE 评估全部有效文本位置，而非固定奇数内容位置")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("该探针需要 CUDA（checkpoint 按 bf16 加载）")
    device = torch.device("cuda")
    model, cfg, tokenizer = load_checkpoint(args.ckpt, device)
    model.eval()
    pad_id, mask_id = tokenizer.pad_id, tokenizer.mask_id
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    gen = mixture_iterator(
        manifest["eval"], tokenizer, pad_id, cfg.text_len, cfg.image_size,
        seed=args.seed, shuffle_buffer=0)
    input_dtype = next(model.image_online.parameters()).dtype

    records = []
    skipped = 0
    with torch.no_grad():
        for i in range(args.samples):
            img, ids = next(gen)
            other_img, _ = next(gen)
            img = img.unsqueeze(0).to(device=device, dtype=input_dtype)
            other_img = other_img.unsqueeze(0).to(device=device, dtype=input_dtype)
            ids = torch.as_tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
            valid_t = ids != pad_id
            q = content_position_ids(valid_t)
            # 固定选择奇数内容槽，且至少 4 个有效 token；不随机变化。
            replaced = (valid_t if args.all_valid_targets
                        else valid_t & ((q[0] % 2 == 1)) & (valid_t.sum() >= 4))
            if int(replaced.sum()) == 0:
                skipped += 1
                continue
            txt_masked = ids.clone()
            txt_masked[replaced] = mask_id
            if args.all_mask_query:
                txt_masked[valid_t] = mask_id
            img_z, valid_i = model.image_online(img)
            txt_ctx, _ = model.text_online(txt_masked, pad_id=pad_id)

            def conditional(image_z, image_valid, zero_attention=False):
                if zero_attention:
                    with mock.patch.object(
                            model.txt_from_img, "_attend",
                            return_value=img_z.new_zeros(1, valid_t.size(1), cfg.dim)):
                        z = model.txt_from_img(
                            txt_ctx, image_z, q_valid=valid_t, source_valid=image_valid)
                else:
                    z = model.txt_from_img(
                        txt_ctx, image_z, q_valid=valid_t, source_valid=image_valid)
                _loss, logits, ce_valid = text_reconstruction_loss(
                    model.text_decoder, z, ids, pad_id,
                    source_is_text=False, loss_valid=replaced)
                loss = F.cross_entropy(logits.float(), ids[ce_valid])
                return loss, z, int(ce_valid.sum())

            other_z, other_valid = model.image_online(other_img)
            own_loss, own_read, n_ce = conditional(img_z, valid_i)
            other_loss, other_read, _ = conditional(other_z, other_valid)
            zero_loss, zero_read, _ = conditional(img_z, valid_i, zero_attention=True)
            own_loss, other_loss, zero_loss = map(
                lambda x: float(x), (own_loss, other_loss, zero_loss))
            records.append({
                "index": i, "n_ce": n_ce, "n_text": int(valid_t.sum()),
                "image_input_absdiff_other_vs_own": float((other_img - img).abs().mean()),
                "source_z_absdiff_other_vs_own": float((other_z - img_z).abs().mean()),
                "reader_z_absdiff_other_vs_own": float((other_read - own_read).abs().mean()),
                "reader_z_absdiff_zeroattn_vs_own": float((zero_read - own_read).abs().mean()),
                "own": own_loss, "other": other_loss, "zero_attention": zero_loss,
                "delta_other_minus_own": other_loss - own_loss,
                "delta_zeroattn_minus_own": zero_loss - own_loss,
            })

    n = max(len(records), 1)
    def mean(key):
        return sum(r[key] for r in records) / n

    summary = {
        "ckpt": args.ckpt, "samples_requested": args.samples,
        "samples_used": len(records), "skipped_no_replaced_tokens": skipped,
        "all_mask_query": bool(args.all_mask_query),
        "all_valid_targets": bool(args.all_valid_targets), "seed": args.seed,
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
        "boundary": "Only source sensitivity at this checkpoint/sample/mask; "
                    "not retrieval, pairing accuracy, semantic alignment or convergence.",
        "records": records,
    }
    Path(args.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
