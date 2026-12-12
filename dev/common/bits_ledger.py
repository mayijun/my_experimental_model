"""文本条件负对数似然的 bits 账本原语。

所有输入 CE 均以 nats/token 表示。这里只做单位换算、按目标 token 数加权、
配对差值与固定样本 bootstrap，不把码长下降解释成语义对齐或互信息估计。

``other`` 的含义由来源格式决定：source 探针里是下一条样本的图像源，CE32 里
是同一 query 的多个候选源均值。二者都不是经过语义审核的硬负例。
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

NATS_TO_BITS = 1.0 / math.log(2.0)
SCHEMA_VERSION = "bits-ledger/v1"
CONDITIONS = ("own", "other", "shuffle", "zero_attention")


def nats_to_bits(value):
    if value is None:
        return None
    value = float(value)
    return value * NATS_TO_BITS if math.isfinite(value) else None


def _finite(value):
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _valid_rows(rows, condition):
    selected = []
    for row in rows:
        value = row.get(condition)
        if not _finite(value):
            continue
        n_tokens = row.get("n_tokens")
        if n_tokens is not None:
            n_tokens = int(n_tokens)
            if n_tokens <= 0:
                n_tokens = None
        selected.append({"ce": float(value), "n_tokens": n_tokens})
    return selected


def condition_summary(rows, condition):
    """汇总一个条件；有 n_tokens 时同时给 token 加权与序列等权口径。"""
    selected = _valid_rows(rows, condition)
    if not selected:
        return {"n_sequences": 0}
    has_counts = all(row["n_tokens"] is not None for row in selected)
    n_tokens = sum(row["n_tokens"] for row in selected) if has_counts else None
    nats_sum = sum(
        row["ce"] * row["n_tokens"] for row in selected
    ) if has_counts else None
    macro_nats = sum(row["ce"] for row in selected) / len(selected)
    return {
        "n_sequences": len(selected),
        "n_target_tokens": n_tokens,
        "mean_target_tokens_per_sequence": (
            n_tokens / len(selected) if has_counts else None
        ),
        # 每条序列先对自身目标 token 求均值；这是历史探针直接保存的口径。
        "bits_per_token_sequence_macro": nats_to_bits(macro_nats),
        # 仅当所有记录都有目标 token 数时，等价于全目标 token 池化 NLL。
        "bits_per_token_token_weighted": (
            nats_to_bits(nats_sum / n_tokens) if has_counts and n_tokens else None
        ),
        # 只覆盖实际参与 CE 的目标位置集合，不是完整 caption（除非 all_valid）。
        "bits_per_target_set_mean": (
            nats_to_bits(nats_sum / len(selected)) if has_counts else None
        ),
    }


def _quantile(values, q):
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    fraction = position - low
    return ordered[low] + (ordered[high] - ordered[low]) * fraction


def _bootstrap_ci(rows, statistic, draws, seed):
    if draws <= 0 or len(rows) < 2:
        return None
    rng = random.Random(int(seed))
    values = []
    n_rows = len(rows)
    for _ in range(int(draws)):
        sample = [rows[rng.randrange(n_rows)] for _ in range(n_rows)]
        value = statistic(sample)
        if value is not None and math.isfinite(value):
            values.append(value)
    if len(values) < max(2, int(0.9 * draws)):
        return None
    return [_quantile(values, 0.025), _quantile(values, 0.975)]


def _mean_delta(sample):
    return sum(row["delta"] for row in sample) / len(sample) if sample else None


def _token_delta(sample):
    if not sample or any(row.get("n_tokens") is None for row in sample):
        return None
    denominator = sum(int(row["n_tokens"]) for row in sample)
    if denominator <= 0:
        return None
    return sum(
        int(row["n_tokens"]) * row["delta"] for row in sample
    ) / denominator


def _target_set_delta(sample):
    if not sample or any(row.get("n_tokens") is None for row in sample):
        return None
    return sum(
        int(row["n_tokens"]) * row["delta"] for row in sample
    ) / len(sample)


def paired_gain(rows, baseline, comparison, *, bootstrap_draws=2000, seed=20261212):
    """G = R_comparison - R_baseline；正值表示 baseline（通常 own）省比特。"""
    paired = []
    invalid = 0
    for row in rows:
        base_value = row.get(baseline)
        comp_value = row.get(comparison)
        if not (_finite(base_value) and _finite(comp_value)):
            invalid += 1
            continue
        n_tokens = row.get("n_tokens")
        if n_tokens is not None:
            n_tokens = int(n_tokens)
            if n_tokens <= 0:
                n_tokens = None
        paired.append({
            "delta": float(comp_value) - float(base_value),
            "n_tokens": n_tokens,
        })
    if not paired:
        return {
            "comparison": comparison,
            "baseline": baseline,
            "n_sequences": 0,
            "invalid_or_missing": invalid,
        }

    deltas = [row["delta"] for row in paired]
    has_counts = all(row["n_tokens"] is not None for row in paired)
    token_value = _token_delta(paired) if has_counts else None
    target_set_value = _target_set_delta(paired) if has_counts else None
    result = {
        "comparison": comparison,
        "baseline": baseline,
        "definition": f"R_{comparison} - R_{baseline}; >0 favors {baseline}",
        "n_sequences": len(paired),
        "invalid_or_missing": invalid,
        "n_target_tokens": sum(row["n_tokens"] for row in paired) if has_counts else None,
        "bits_per_token_sequence_macro": nats_to_bits(sum(deltas) / len(deltas)),
        "bits_per_token_token_weighted": nats_to_bits(token_value),
        "bits_per_target_set_mean": nats_to_bits(target_set_value),
        "worse_count": sum(delta > 0 for delta in deltas),
        "better_count": sum(delta < 0 for delta in deltas),
        "unchanged_count": sum(delta == 0 for delta in deltas),
        "worse_fraction": sum(delta > 0 for delta in deltas) / len(deltas),
        "ci95_bits_per_token_sequence_macro": None,
        "ci95_bits_per_token_token_weighted": None,
        "ci95_bits_per_target_set_mean": None,
        "bootstrap_draws": int(bootstrap_draws),
        "boundary": (
            "paired resampling of fixed eval-window sequences; not independent-seed "
            "or population confidence interval"
        ),
    }
    if bootstrap_draws > 0 and len(paired) >= 2:
        macro_nats = _bootstrap_ci(
            paired, _mean_delta, bootstrap_draws, seed)
        result["ci95_bits_per_token_sequence_macro"] = (
            [nats_to_bits(value) for value in macro_nats] if macro_nats else None
        )
        if has_counts:
            token_nats = _bootstrap_ci(
                paired, _token_delta, bootstrap_draws, seed + 1)
            target_nats = _bootstrap_ci(
                paired, _target_set_delta, bootstrap_draws, seed + 2)
            result["ci95_bits_per_token_token_weighted"] = (
                [nats_to_bits(value) for value in token_nats] if token_nats else None
            )
            result["ci95_bits_per_target_set_mean"] = (
                [nats_to_bits(value) for value in target_nats]
                if target_nats else None
            )
    return result


def _token_breakdown_bits(raw_breakdown):
    """把 source 探针的 content/special 分组 nats 汇总换算为 bits。"""
    if not isinstance(raw_breakdown, dict):
        return None
    output = {}
    for group, values in raw_breakdown.items():
        if not isinstance(values, dict):
            continue
        count = int(values.get("n_tokens") or 0)
        own_sum = values.get("own_sum")
        other_sum = values.get("other_sum")
        zero_sum = values.get("zero_sum")
        own_ce = values.get("own_ce")
        other_ce = values.get("other_ce")
        zero_ce = values.get("zero_attention_ce")
        output[group] = {
            "n_tokens": count,
            "n_sequences": values.get("n_sequences"),
            "own_bits_per_token": nats_to_bits(own_ce),
            "other_bits_per_token": nats_to_bits(other_ce),
            "zero_attention_bits_per_token": nats_to_bits(zero_ce),
            "G_other_minus_own_bits_per_token": nats_to_bits(
                values.get("other_minus_own")),
            "G_zero_minus_own_bits_per_token": nats_to_bits(
                values.get("zeroattn_minus_own")),
            "own_bits_total": nats_to_bits(own_sum),
            "other_bits_total": nats_to_bits(other_sum),
            "zero_attention_bits_total": nats_to_bits(zero_sum),
            "G_other_minus_own_bits_total": (
                nats_to_bits(float(other_sum) - float(own_sum))
                if _finite(own_sum) and _finite(other_sum) else None
            ),
            "G_zero_minus_own_bits_total": (
                nats_to_bits(float(zero_sum) - float(own_sum))
                if _finite(own_sum) and _finite(zero_sum) else None
            ),
        }
    return output or None


def _protocol_from_source(raw):
    keys = (
        "ckpt", "samples_requested", "samples_used", "skipped_no_replaced_tokens",
        "all_mask_query", "query_residual_scale", "query_residual_semantics",
        "all_valid_targets", "decoder_valid", "decoder_fp32_only", "source_kind",
        "seed", "skip", "shuffle_buffer", "target_rule", "split", "split_boundary",
    )
    return {key: raw.get(key) for key in keys if key in raw}


def _parse_source(raw):
    rows = []
    for record in raw.get("records") or []:
        rows.append({
            "index": record.get("index"),
            "sample_id": record.get("sample_id", record.get("id")),
            "source": record.get("source"),
            "other_source": record.get("other_source"),
            "same_source_type": record.get("same_source_type"),
            "n_text": record.get("n_text"),
            "own": record.get("own"),
            "other": record.get("other"),
            "zero_attention": record.get("zero_attention"),
            "n_tokens": record.get("n_ce"),
        })
    warnings = []
    if raw.get("decoder_fp32_only") is not True:
        warnings.append(
            "decoder_fp32_only=false: margins near floating-point resolution are "
            "not stable evidence")
    if raw.get("all_mask_query") is not True:
        warnings.append(
            "context query: zero_attention still includes visible/masked text "
            "context; it is not an unconditional language prior")
    if raw.get("all_valid_targets") is not True:
        warnings.append(
            "target set is the probe-specific non-special content subset, not the "
            "full caption")
    return {
        "format": "crossmodal-source-v1",
        "protocol": _protocol_from_source(raw),
        "other_semantics": (
            "another stream sample's source, not a reviewed semantic hard negative"),
        "zero_semantics": (
            "txt_from_img._attend output is zeroed; query residual, norm and MLP "
            "remain. With all_mask_query=true this is a no-image-source prior for "
            "the fixed masked query; otherwise it also retains text context."
        ),
        "token_breakdown": _token_breakdown_bits(raw.get("token_breakdown")),
        "warnings": warnings,
        "rows": rows,
    }


def _parse_ce32(raw, mode, *, shuffle_seed=20261212):
    modes = raw.get("modes")
    available = list(modes) if isinstance(modes, dict) else []
    if isinstance(modes, dict) and mode not in modes:
        raise ValueError(f"CE32 没有 mode={mode!r}；可选 {available}")
    rows = []
    shuffle_rng = random.Random(int(shuffle_seed))
    shuffle_invalid = 0
    for record in raw.get("records") or []:
        mode_data = (record.get("modes") or {}).get(mode)
        if not isinstance(mode_data, dict):
            continue
        own = mode_data.get("own")
        other = mode_data.get("other_mean")
        ce_values = mode_data.get("ce") or []
        if other is None and len(ce_values) > 1:
            index = record.get("index")
            if isinstance(index, int) and 0 <= index < len(ce_values):
                other = sum(
                    value for j, value in enumerate(ce_values) if j != index
                ) / (len(ce_values) - 1)
        shuffle = None
        index = record.get("index")
        if (
            isinstance(index, int) and 0 <= index < len(ce_values)
            and _finite(own) and _finite(ce_values[index])
            and abs(float(ce_values[index]) - float(own)) <= 1e-6
        ):
            donors = [
                (j, value) for j, value in enumerate(ce_values)
                if j != index and _finite(value)
            ]
            if donors:
                donor_index, shuffle = shuffle_rng.choice(donors)
        elif ce_values:
            shuffle_invalid += 1
        rows.append({
            "index": index,
            "own": own,
            "other": other,
            "shuffle": shuffle,
            "shuffle_candidate_index": (
                donor_index if shuffle is not None else None),
            "zero_attention": None,
            "n_tokens": None,
        })
    protocol = {
        "ckpt": raw.get("ckpt"),
        "candidates": raw.get("candidates"),
        "seed": raw.get("seed"),
        "split": raw.get("split"),
        "skip": raw.get("skip"),
        "shuffle_buffer": raw.get("shuffle_buffer"),
        "target_rule": raw.get("target_rule"),
        "uniform_allmask_requested": raw.get("uniform_allmask_requested"),
        "decoder_valid": raw.get("decoder_valid"),
        "decoder_fp32_only": raw.get("decoder_fp32_only"),
        "source_kind": raw.get("source_kind"),
        "source_reduction": raw.get("source_reduction"),
        "augment": raw.get("augment"),
        "ce_mode": mode,
        "available_modes": available,
        "shuffle_seed": int(shuffle_seed),
        "shuffle_invalid_own_index": shuffle_invalid,
    }
    warnings = [
        "CE32 历史记录没有保存每行目标 token 数，因此只报告序列等权 bits/token，"
        "不计算 bits/target-set 或 token 加权值",
        "other 是同一文本 query 下其余候选源的平均 CE；shuffle 是按记录 index "
        "排除 own 后固定种子抽取的单个错配候选，两者都不是语义审核硬负例",
    ]
    if shuffle_invalid:
        warnings.append(
            f"{shuffle_invalid} 条记录的 ce[index] 与 own 不一致或 index 越界；"
            "这些记录未生成 shuffle，需核对候选列序")
    if raw.get("decoder_fp32_only") is not True:
        warnings.append(
            "decoder_fp32_only=false: small candidate-CE margins can be numerically "
            "unstable")
    return {
        "format": "crossmodal-ce32-v1",
        "protocol": protocol,
        "other_semantics": "mean over non-own candidate image sources",
        "zero_semantics": None,
        "token_breakdown": None,
        "warnings": warnings,
        "rows": rows,
    }


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_ledger_file(
    path, *, ce_mode="allmask", bootstrap_draws=2000, seed=20261212,
    include_records=False, manifest=None, ckpt_step=None,
):
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw.get("records"), list) and raw.get("mean_own_ce") is not None:
        parsed = _parse_source(raw)
    elif isinstance(raw.get("records"), list) and "candidates" in raw:
        parsed = _parse_ce32(raw, ce_mode)
    else:
        raise ValueError(f"无法识别的探针 JSON 格式：{path}")

    rows = parsed.pop("rows")
    conditions = {}
    for condition in CONDITIONS:
        summary = condition_summary(rows, condition)
        if summary.get("n_sequences"):
            conditions[condition] = summary
    gains = {}
    if "other" in conditions and "own" in conditions:
        gains["other_minus_own"] = paired_gain(
            rows, "own", "other",
            bootstrap_draws=bootstrap_draws, seed=seed)
    if "shuffle" in conditions and "own" in conditions:
        gains["shuffle_minus_own"] = paired_gain(
            rows, "own", "shuffle",
            bootstrap_draws=bootstrap_draws, seed=seed + 50)
    if "zero_attention" in conditions and "own" in conditions:
        gains["zero_attention_minus_own"] = paired_gain(
            rows, "own", "zero_attention",
            bootstrap_draws=bootstrap_draws, seed=seed + 100)
    ledger = {
        "path": str(path),
        "source_sha256": _sha256(path),
        **parsed,
        "rate_roles": {
            "R_cond": "own",
            "R_mismatch": "other",
            "R_prior_proxy": "zero_attention" if "zero_attention" in conditions else None,
            "G_other_minus_cond": "other_minus_own" if "other_minus_own" in gains else None,
            "G_shuffle_minus_cond": (
                "shuffle_minus_own" if "shuffle_minus_own" in gains else None),
            "G_prior_minus_cond": (
                "zero_attention_minus_own"
                if "zero_attention_minus_own" in gains else None
            ),
        },
        "caption_code_length_boundary": (
            "bits_per_target_set_mean covers only positions selected by the probe; "
            "even with all_valid_targets it is not automatically a complete "
            "autoregressive caption code length. Verify causal factorization and "
            "the special-token convention before calling it full-caption bits."
        ),
        "conditions": conditions,
        "gains": gains,
    }
    if include_records:
        ledger["records"] = rows
    if manifest:
        manifest_path = Path(manifest)
        ledger["manifest"] = {
            "path": str(manifest_path),
            "sha256": _sha256(manifest_path),
        }
    if ckpt_step is not None:
        ledger["protocol"]["ckpt_step"] = int(ckpt_step)
    return ledger


def build_ledger(
    paths, *, ce_mode="allmask", bootstrap_draws=2000, seed=20261212,
    include_records=False, manifest=None, ckpt_step=None,
):
    files = [
        load_ledger_file(
            path, ce_mode=ce_mode, bootstrap_draws=bootstrap_draws,
            seed=seed + index * 1000, include_records=include_records,
            manifest=manifest, ckpt_step=ckpt_step)
        for index, path in enumerate(paths)
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "nats_to_bits": NATS_TO_BITS,
        "scope": (
            "Read-only target-token NLL bookkeeping. G is a code-length difference "
            "under the evaluated decoder/query protocol, not mutual information, "
            "full-caption compression, semantic alignment or a population interval."
        ),
        "files": files,
    }


def compact_summary(ledger):
    """去掉协议长字段与记录，只保留适合终端比较的数值。"""
    rows = []
    for file_entry in ledger["files"]:
        own = file_entry["conditions"].get("own", {})
        other = file_entry["conditions"].get("other", {})
        zero = file_entry["conditions"].get("zero_attention", {})
        other_gain = file_entry["gains"].get("other_minus_own", {})
        shuffle_gain = file_entry["gains"].get("shuffle_minus_own", {})
        zero_gain = file_entry["gains"].get("zero_attention_minus_own", {})
        breakdown = file_entry.get("token_breakdown") or {}
        rows.append({
            "path": file_entry["path"],
            "format": file_entry["format"],
            "mode": file_entry["protocol"].get("ce_mode"),
            "skip": file_entry["protocol"].get("skip"),
            "all_mask_query": file_entry["protocol"].get("all_mask_query"),
            "decoder_valid": file_entry["protocol"].get("decoder_valid"),
            "decoder_fp32_only": file_entry["protocol"].get("decoder_fp32_only"),
            "n": own.get("n_sequences", 0),
            "n_tokens": own.get("n_target_tokens"),
            "own_bits_token": own.get("bits_per_token_sequence_macro"),
            "other_bits_token": other.get("bits_per_token_sequence_macro"),
            "zero_bits_token": zero.get("bits_per_token_sequence_macro"),
            "G_other_minus_own_bits_token": other_gain.get(
                "bits_per_token_sequence_macro"),
            "G_other_ci95": other_gain.get(
                "ci95_bits_per_token_sequence_macro"),
            "G_shuffle_minus_own_bits_token": shuffle_gain.get(
                "bits_per_token_sequence_macro"),
            "G_shuffle_ci95": shuffle_gain.get(
                "ci95_bits_per_token_sequence_macro"),
            "G_zero_minus_own_bits_token": zero_gain.get(
                "bits_per_token_sequence_macro"),
            "G_zero_ci95": zero_gain.get(
                "ci95_bits_per_token_sequence_macro"),
            "G_other_bits_target_set": other_gain.get(
                "bits_per_target_set_mean"),
            "G_zero_bits_target_set": zero_gain.get(
                "bits_per_target_set_mean"),
            "token_groups": breakdown,
            "warnings": file_entry["warnings"],
        })
    return {"schema_version": ledger["schema_version"], "rows": rows}
