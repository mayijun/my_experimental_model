"""把 source/CE32 探针结果换算成统一的 bits 账本。

只读离线汇总，不加载 checkpoint、不运行模型，也不修改训练状态。新测量仍由
``dev/probe_crossmodal_source.py`` 执行；本脚本读取其 JSON，或读取历史 CE32
候选矩阵 JSON。

用法::

  # 两个 eval 窗口的 source16/source256 记录
  python dev/probe_bits_ledger.py raw/skip0/source256.json \\
    raw/skip32/source256.json --output bits_ledger.json --csv bits_rows.csv

  # 历史 CE32 的 all-mask 候选矩阵（只有 bits/token，没有目标 token 数）
  python dev/probe_bits_ledger.py raw/ce32.json --ce-mode allmask \\
    --output ce32_bits.json --records

判定口径：
  G_other = CE_other - CE_own，G_zero = CE_zero - CE_own，单位 bits/token。
  G>0 表示正确 source 比对照 source 更省比特；G≈0 表示没有可测条件收益。
  zero-attention 是“移除图像 attention”的 query-only 对照，不等价于完整的
  无条件语言先验，除非 query 已全 mask 且 decoder 协议一致。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.common.bits_ledger import (  # noqa: E402
    NATS_TO_BITS,
    build_ledger,
    compact_summary,
    nats_to_bits,
)


def _csv_rows(ledger):
    rows = []
    for file_entry in ledger["files"]:
        protocol = file_entry["protocol"]
        for record in file_entry.get("records", []):
            n_tokens = record.get("n_tokens")
            row = {
                "source_file": file_entry["path"],
                "format": file_entry["format"],
                "ce_mode": protocol.get("ce_mode"),
                "skip": protocol.get("skip"),
                "index": record.get("index"),
                "n_target_tokens": n_tokens,
                "n_text": record.get("n_text"),
                "sample_id": record.get("sample_id"),
                "source": record.get("source"),
                "other_source": record.get("other_source"),
                "same_source_type": record.get("same_source_type"),
                "shuffle_candidate_index": record.get("shuffle_candidate_index"),
            }
            for condition in ("own", "other", "shuffle", "zero_attention"):
                ce = record.get(condition)
                row[f"{condition}_nats_per_token"] = ce
                row[f"{condition}_bits_per_token"] = nats_to_bits(ce)
                row[f"{condition}_bits_per_target_set"] = (
                    nats_to_bits(ce * n_tokens)
                    if ce is not None and n_tokens is not None else None
                )
            for comparison in ("other", "shuffle", "zero_attention"):
                own = record.get("own")
                value = record.get(comparison)
                if own is None or value is None:
                    delta = None
                else:
                    delta = value - own
                row[f"G_{comparison}_minus_own_bits_per_token"] = nats_to_bits(delta)
                row[f"G_{comparison}_minus_own_bits_per_target_set"] = (
                    nats_to_bits(delta * n_tokens)
                    if delta is not None and n_tokens is not None else None
                )
            rows.append(row)
    return rows


def write_csv(ledger, path):
    rows = _csv_rows(ledger)
    if not rows:
        raise ValueError("CSV 需要逐样本记录；请加 --records，或输入含 records 的账本")
    fieldnames = list(rows[0])
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _print_summary(summary):
    for row in summary["rows"]:
        print(
            f"\n{row['path']}\n"
            f"  format={row['format']} mode={row['mode']} skip={row['skip']} "
            f"n={row['n']} tokens={row['n_tokens']} "
            f"all_mask={row['all_mask_query']} decoder_valid={row['decoder_valid']} "
            f"fp32_decoder={row['decoder_fp32_only']}"
        )
        print(
            f"  own={row['own_bits_token']} "
            f"other={row['other_bits_token']} "
            f"zero={row['zero_bits_token']} bits/token(seq-macro)"
        )
        print(
            f"  G_other={row['G_other_minus_own_bits_token']} "
            f"CI95={row['G_other_ci95']} bits/token; "
            f"G_shuffle={row.get('G_shuffle_minus_own_bits_token')} "
            f"CI95={row.get('G_shuffle_ci95')} bits/token; "
            f"G_zero={row['G_zero_minus_own_bits_token']} "
            f"CI95={row['G_zero_ci95']} bits/token"
        )
        if row.get("G_other_bits_target_set") is not None:
            print(
                f"  G_other={row['G_other_bits_target_set']} "
                f"bits/target-set; "
                f"G_zero={row['G_zero_bits_target_set']} bits/target-set"
            )
        for group, values in (row.get("token_groups") or {}).items():
            print(
                f"  [{group}] n={values.get('n_tokens')} "
                f"own={values.get('own_bits_per_token')} "
                f"G_other={values.get('G_other_minus_own_bits_per_token')} "
                f"G_zero={values.get('G_zero_minus_own_bits_per_token')} "
                "bits/token"
            )
        for warning in row["warnings"]:
            print(f"  WARNING: {warning}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="source 或 CE32 探针 JSON，可多个")
    parser.add_argument("--output", required=True, help="完整账本 JSON")
    parser.add_argument("--csv", help="可选逐样本长表 CSV；会自动保留 records")
    parser.add_argument("--summary-output", help="可选紧凑汇总 JSON")
    parser.add_argument("--ce-mode", default="allmask",
                        help="CE32 的模式名，默认 allmask；也可选 context")
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--manifest", help="可选：本次测量使用的 manifest，记录路径与 SHA256")
    parser.add_argument("--ckpt-step", type=int, help="可选：显式记录 checkpoint step")
    parser.add_argument("--records", action="store_true",
                        help="在完整 JSON 中保留逐样本换算输入，供 CSV/二次分析")
    args = parser.parse_args(argv)
    if args.bootstrap_draws < 0:
        parser.error("--bootstrap-draws 必须 >= 0")

    ledger = build_ledger(
        args.inputs, ce_mode=args.ce_mode,
        bootstrap_draws=args.bootstrap_draws, seed=args.seed,
        include_records=args.records or bool(args.csv),
        manifest=args.manifest, ckpt_step=args.ckpt_step)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.summary_output:
        summary = compact_summary(ledger)
        summary_path = Path(args.summary_output)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.csv:
        write_csv(ledger, args.csv)
    _print_summary(compact_summary(ledger))
    print(f"\nwrote {output} (1 nat = {NATS_TO_BITS:.9f} bits)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
