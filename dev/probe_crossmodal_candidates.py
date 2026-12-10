#!/usr/bin/env python3
"""Cross-modal CE ranking over a fixed candidate-image set.

Usage:
  python dev/probe_crossmodal_candidates.py CKPT MANIFEST \
      --candidates 32 --seed 123 --output out.json

For each text query, every candidate image is scored by the same reader and
text decoder on fixed masked target positions. Unlike pooled cosine retrieval,
this directly evaluates the conditional cross-encoder path. It is descriptive:
a small candidate set may contain near-duplicates and does not establish full
retrieval, semantic correspondence or causal image use.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from inference.run import load_checkpoint  # noqa: E402
from dev.common.ckpt import text_content_mask  # noqa: E402
from dev.common.reader import (  # noqa: E402
    attention_target_position_transform,
    scale_reader_query_residual,
)


def permute_image_patches(image, seed, grid=16):
    """Permute complete square-grid RGB patches without changing pixels inside.

    image: [C,H,W] or [1,C,H,W].  CPU generator and a local permutation keep
    this diagnostic independent of training/global RNG.  The inverse permutation
    is not applied afterwards: the returned image has patches at new locations.
    """
    squeeze = image.ndim == 3
    x = image.unsqueeze(0) if squeeze else image
    if x.ndim != 4 or x.size(0) != 1:
        raise ValueError("expected image [C,H,W] or [1,C,H,W]")
    _, channels, height, width = x.shape
    if height != width or height % grid or width % grid:
        raise ValueError(f"square image must be divisible by grid={grid}")
    patch = height // grid
    patches = x[0].reshape(channels, grid, patch, grid, patch)
    # Actual reshape order is [C, gy, py, gx, px]; move gx before py, then
    # flatten row-major (gy,gx) -> [N, C, py, px].
    patches = patches.permute(1, 3, 0, 2, 4).reshape(grid * grid, channels, patch, patch)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    order = torch.randperm(grid * grid, generator=generator)
    shuffled = patches[order]
    out = shuffled.reshape(grid, grid, channels, patch, patch)
    # [gy,gx,C,py,px] -> [C,gy,py,gx,px] -> image.
    out = out.permute(2, 0, 3, 1, 4).reshape(1, channels, height, width)
    return out[0] if squeeze else out


def reduce_source_tokens(z, valid, mode):
    """Apply the same source-length protocol to every candidate in a batch.

    z: [B,L,d], valid: [B,L].  ``mean`` performs per-candidate masked pooling
    and returns one valid token per nonempty source.  Empty sources raise
    instead of silently turning a zero vector into a supposedly valid token.
    """
    if mode == "none":
        return z, valid
    if mode != "mean":
        raise ValueError(f"unknown source reduction: {mode}")
    if z.ndim != 3 or valid.shape != z.shape[:2]:
        raise ValueError(f"expected z [B,L,d] and valid [B,L], got "
                         f"{tuple(z.shape)} / {tuple(valid.shape)}")
    weights = valid.to(z.dtype).unsqueeze(-1)
    counts = valid.sum(dim=1)
    if bool((counts == 0).any()):
        raise ValueError("source-reduction=mean requires every candidate to be nonempty")
    pooled = (z * weights).sum(dim=1) / counts.to(z.dtype).unsqueeze(-1)
    return pooled.unsqueeze(1), torch.ones(
        z.size(0), 1, dtype=torch.bool, device=z.device)


def select_source_bank(query_index, start, stop, source_z, permuted_z, mode):
    """Return the local candidate batch with global [start:stop] semantics."""
    if mode == "all":
        return list(permuted_z[start:stop])
    bank = list(source_z[start:stop])
    if mode == "own" and start <= query_index < stop:
        bank[query_index - start] = permuted_z[query_index]
    return bank


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--candidates", type=int, default=8)
    ap.add_argument("--seed", type=int, default=123,
                    help="仅影响部分数据流；shuffle_buffer=0 的 eval 顺序可能不变，独立窗口请用 --skip")
    ap.add_argument("--split", choices=["eval", "train"], default="eval",
                    help="候选数据流；train 仅作拟合诊断，不得当作 held-out 泛化")
    ap.add_argument("--skip", type=int, default=0,
                    help="按固定 eval 顺序先跳过的样本数；shuffle_buffer=0 时用于构造不同窗口")
    ap.add_argument("--shuffle-buffer", type=int, default=0)
    ap.add_argument("--candidate-batch", type=int, default=8)
    ap.add_argument("--all-mask-query", action="store_true",
                    help="额外评估统一全 mask query 模式；目标 ids/位置不变，pad 不变")
    ap.add_argument("--source-kind", choices=["image", "text"], default="image",
                    help="image=候选图像源；text=候选干净文本 Z 的 oracle 通路上限，不是检索方案")
    ap.add_argument("--source-reduction", choices=["none", "mean"], default="none",
                    help="none=保留各候选原始token；mean=所有候选各自masked mean成1个有效token，"
                         "统一source长度协议，避免只替换own区域造成的长度混杂")
    ap.add_argument("--image-spatial-permute", choices=["none", "all", "own"], default="none",
                    help="all=每个候选图独立置换 patch；own=仅当前 query 的正确图置换；seed=9100+index")
    ap.add_argument("--patch-grid", type=int, default=16,
                    help="空间置换的每边 patch 数；256 图像/SigLIP 为16")
    ap.add_argument("--query-residual-scale", type=float, default=1.0,
                    help="诊断缩放 reader 残差 q：g 时 x=g*q+norm1(h)；不改变 QKV 中的 Q")
    ap.add_argument("--attention-position-interventions", nargs="+",
                    choices=["mean", "shift"], default=[],
                    help="额外在CE目标位置变换_attend输出；clean始终保留，mean=位置均值，shift=目标位循环移位")
    ap.add_argument("--attention-position-shift", type=int, default=1,
                    help="shift模式沿物理位置排序的循环位移量；默认1")
    ap.add_argument("--decoder-fp32", action="store_true",
                    help="仅将 text_decoder 权重/输入转 fp32；编码器和 reader 仍为 bf16，用于评分精度审计")
    ap.add_argument("--decoder-no-valid", action="store_true",
                    help="不把目标文本 valid 传给 text_decoder；默认与历史候选探针一致传 valid")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA")
    device = torch.device("cuda")
    model, cfg, tok = load_checkpoint(a.ckpt, device)
    model.eval()
    if a.decoder_fp32:
        model.text_decoder.float()
    pad_id, mask_id = tok.pad_id, tok.mask_id
    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    gen = mixture_iterator(man[a.split], tok, pad_id, cfg.text_len, cfg.image_size,
                          seed=a.seed, shuffle_buffer=a.shuffle_buffer,
                          include_source=True, augment=False)
    for _ in range(a.skip):
        next(gen)
    dtype = next(model.image_online.parameters()).dtype
    images, ids, valid, targets, sources, source_z = [], [], [], [], [], []
    with torch.no_grad():
        while len(images) < a.candidates:
            img, text_ids, source = next(gen)
            text_ids = torch.as_tensor(text_ids).unsqueeze(0).to(device)
            v = text_ids != pad_id
            # Same deterministic sparse target rule as source perturbation;
            # ordinal counts only non-special content tokens, so BOS/EOS do
            # not shift the parity between tokenizers.
            content = text_content_mask(text_ids, tok, pad_id)
            q = content.to(torch.long).cumsum(dim=1) - 1
            target = content & ((q[0] % 2 == 1)) & (content.sum() >= 4)
            if int(target.sum()) == 0:
                continue
            images.append(img.unsqueeze(0).to(device, dtype=dtype))
            ids.append(text_ids)
            valid.append(v)
            targets.append(target)
            sources.append(source)
        if a.source_kind == "text":
            # Oracle only: each candidate source contains its clean answer.
            source_z = [model.text_online(t, pad_id=pad_id) for t in ids]
        else:
            # Encode clean and all-permuted candidate banks once.  The own
            # condition reuses all-permuted source i only while scoring query i;
            # its other candidates stay clean inside the query loop.
            source_z = [model.image_online(im) for im in images]
            permuted_z = source_z
            if a.image_spatial_permute != "none":
                permuted_z = [model.image_online(permute_image_patches(
                    im, 9100 + j, grid=a.patch_grid)) for j, im in enumerate(images)]
        if a.source_kind == "text":
            permuted_z = source_z

    records = []
    with torch.no_grad():
        for i in range(len(images)):
            row = {"index": i, "source": sources[i], "modes": {}}
            modes = ("context", "allmask", "uniform_allmask") if a.all_mask_query else ("context", "allmask")
            for mode in modes:
                masked = ids[i].clone()
                masked[targets[i]] = mask_id
                if mode in ("allmask", "uniform_allmask"):
                    masked[valid[i]] = mask_id
                q, _ = model.text_online(masked, pad_id=pad_id)
                interventions = ["none"] + list(a.attention_position_interventions)
                ces_by_intervention = {name: [] for name in interventions}
                # Text oracle sources have variable lengths; score one at a
                # time unless padded/bucketed by a future generic batcher.
                batch_size = 1 if a.source_kind == "text" else a.candidate_batch
                for start in range(0, len(images), batch_size):
                    stop = min(start + batch_size, len(images))
                    count = stop - start
                    qb = q.expand(count, -1, -1)
                    vb = valid[i].expand(count, -1)
                    # Always slice the requested global range first.  The
                    # resulting local bank is indexed 0..count-1; never use a
                    # global candidate index on this local list.
                    bank = select_source_bank(
                        i, start, stop, source_z, permuted_z,
                        a.image_spatial_permute)
                    zb = torch.cat([item[0] for item in bank], dim=0)
                    zvb = torch.cat([item[1] for item in bank], dim=0)
                    zb, zvb = reduce_source_tokens(
                        zb, zvb, a.source_reduction)
                    for intervention in interventions:
                        with scale_reader_query_residual(
                                model.txt_from_img, a.query_residual_scale):
                            with attention_target_position_transform(
                                    model.txt_from_img,
                                    targets[i].expand(count, -1),
                                    intervention, a.attention_position_shift):
                                read = model.txt_from_img(
                                    qb, zb, q_valid=vb, source_valid=zvb)
                        decoder_input = read.float() if a.decoder_fp32 else read
                        h = model.text_decoder(
                            decoder_input, return_logits=False,
                            valid=None if a.decoder_no_valid else vb)
                        hh = h[targets[i].expand(count, -1)].reshape(count, -1, cfg.dim)
                        logits = model.text_decoder.head(hh).float()
                        labels = ids[i][targets[i]].unsqueeze(0).expand(count, -1)
                        ce = F.cross_entropy(
                            logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                            reduction="none").reshape(count, -1).mean(dim=1)
                        ces_by_intervention[intervention].extend(ce.cpu().tolist())
                mode_result = {}
                for intervention, ces in ces_by_intervention.items():
                    order = sorted(range(len(images)), key=lambda j: ces[j])
                    own = ces[i]
                    other_mean = (sum(ces[j] for j in range(len(ces)) if j != i)
                                  / (len(ces) - 1))
                    mode_result[intervention] = {
                        "ce": ces, "own": own, "other_mean": other_mean,
                        "other_minus_own": other_mean - own,
                        "own_rank_zero_best": order.index(i),
                        "top1": order[0] == i,
                        "top3": i in order[:3],
                        "top5": i in order[:5],
                        "predicted_index": order[0],
                    }
                # Historical clean schema stays at modes[mode]; interventions
                # are additive and never overwrite it.
                row["modes"][mode] = mode_result["none"]
                for intervention in interventions[1:]:
                    row.setdefault("attention_position_interventions", {})
                    row["attention_position_interventions"].setdefault(mode, {})[
                        intervention] = mode_result[intervention]
            records.append(row)
    n = len(records)
    summary = {"ckpt": a.ckpt, "candidates": n, "seed": a.seed, "split": a.split,
               "skip": a.skip, "shuffle_buffer": a.shuffle_buffer,
               "query_residual_scale": float(a.query_residual_scale),
               "query_residual_semantics": "x=g*q+norm1(_attend); Q/K/V attention unchanged; g=0 does not zero attention Q",
               "attention_position_interventions": list(a.attention_position_interventions),
               "attention_position_shift": int(a.attention_position_shift),
               "attention_position_scope": "CE target positions only; _attend output after out and before norm1; context/q residual/MLP unchanged",
               "augment": False, "target_rule": "non_special_content_odd_index",
               "uniform_allmask_requested": bool(a.all_mask_query),
               "decoder_valid": not bool(a.decoder_no_valid),
               "decoder_fp32_only": bool(a.decoder_fp32),
               "source_kind": a.source_kind,
               "source_reduction": a.source_reduction,
               "source_reduction_scope": ("applied identically to every candidate "
                                          "after clean/permuted bank selection; "
                                          "mean uses valid-token masked pooling"),
               "image_spatial_permute": a.image_spatial_permute,
               "patch_grid": a.patch_grid,
               "spatial_seed_rule": "9100+candidate_index, CPU local generator",
               "modes": {}}
    for mode in row["modes"]:
        rows = [r["modes"][mode] for r in records]
        summary["modes"][mode] = {
            "top1": sum(r["top1"] for r in rows) / n,
            "top3": sum(r["top3"] for r in rows) / n,
            "top5": sum(r.get("top5", False) for r in rows) / n,
            "mean_rank_zero_best": sum(r["own_rank_zero_best"] for r in rows) / n,
            "own_ce_mean": sum(r["own"] for r in rows) / n,
            "other_ce_mean": sum(r["other_mean"] for r in rows) / n,
            "other_minus_own_mean": sum(r["other_minus_own"] for r in rows) / n,
            "own_better_than_other_count": sum(r["other_minus_own"] > 0 for r in rows),
            "top1_correct": sum(r["top1"] for r in rows),
        }
    summary["records"] = records
    summary["boundary"] = (
        ("ORACLE clean-text candidates contain the answer and cannot be interpreted "
         "as retrieval or trainable cross-modal alignment. " if a.source_kind == "text" else "") +
        "Cross-encoder CE ranking over a fixed small candidate set; not a full "
        "retrieval benchmark, semantic proof or causal image-necessity test. "
        "Visible non-target text can provide language context; CE is computed "
        "only at masked target positions.")
    Path(a.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
