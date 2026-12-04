"""严格的健康证据门控：PASS / FAIL / INVALID / SKIP。

阈值来自既有远程实测，但“有数值”不再等于“证据有效”。跨样本指标必须同时
满足样本数、非零迹/非零向量和有限性要求；图像与文本逐模态判定，不能用平均值
掩盖单侧塌缩。``expect_collapse`` 只反转真实 PASS/FAIL，不把 INVALID 变成通过。
"""

import math
import sys

import torch

from evaluation.evidence import Evidence, PASS, FAIL, INVALID, SKIP


# (metric_key, op, bound, description, required_when_present)
# required_when_present=False 的键只在模型实际提供该诊断时检查；缺失记 SKIP。
HEALTH_CHECKS = [
    ("readout_cos_img", "<", 0.992, "图像 readout 两两余弦（→1 全塌缩）"),
    ("readout_cos_txt", "<", 0.992, "文本 readout 两两余弦（→1 全塌缩）"),
    ("align_std_img", ">", 0.05, "图像 align 投影 std（→0 CLS 塌缩）"),
    ("align_std_txt", ">", 0.05, "文本 align 投影 std（→0 CLS 塌缩）"),
    ("token_ipr_img", "<", 0.90, "图像 token IPR（→1 共模秩-1）"),
    ("token_ipr_txt", "<", 0.90, "文本 token IPR（→1 共模秩-1）"),
    ("pooled_std_img", ">", 0.02, "图像 pooled 读出 std"),
    ("pooled_std_txt", ">", 0.02, "文本 pooled 读出 std"),
    ("z_std_img", ">", 0.01, "图像 token 内部/边缘 std"),
    ("z_std_txt", ">", 0.01, "文本有效 token std"),
]

# 这些是当前 assert-health 配置下的关键跨样本证据。完全未启用对应模块时，
# 调用方可通过 required_keys=... 显式排除；默认缺失不能被当成可选 SKIP。
DEFAULT_REQUIRED_KEYS = frozenset({
    "align_std_img", "align_std_txt", "z_std_img", "z_std_txt",
})


def _is_reason_key(key):
    """原因键可能是 foo_reason 或 foo_reason_img/txt。"""
    return key.endswith("_reason") or "_reason_" in key


def _as_evidence(value):
    if isinstance(value, Evidence):
        evidence = value
    elif isinstance(value, dict) and "status" in value:
        evidence = Evidence(value.get("value"), str(value["status"]),
                            str(value.get("reason", "")), value.get("n"))
    elif value is None:
        return Evidence.unavailable("MISSING")
    elif isinstance(value, torch.Tensor):
        finite = bool(torch.isfinite(value).all())
        if not finite:
            return Evidence.invalid("NON_FINITE")
        evidence = Evidence.valid(float(value.detach().float().mean()))
    else:
        try:
            evidence = Evidence.valid(float(value))
        except (TypeError, ValueError):
            return Evidence.invalid("NON_NUMERIC")
    # 即使调用方错误地构造了 Evidence.valid(inf)，这里也必须重新校验。
    if evidence.value is not None:
        try:
            finite = math.isfinite(float(evidence.value))
        except (TypeError, ValueError):
            finite = False
        if not finite:
            return Evidence.invalid("NON_FINITE", n=evidence.n)
    return evidence


def check_health(stats, checks=None, expect_collapse=False, required_keys=None):
    """返回 ``(passed, lines)``。

    - 数值有效且满足/违反阈值：PASS/FAIL；负向测试反转二者。
    - Evidence.status=INVALID、非有限值、必需键缺失：INVALID，永不通过。
    - 非必需键缺失：SKIP。
    - ``required_keys=None`` 使用 DEFAULT_REQUIRED_KEYS；传空集合表示所有缺失均可选。
    """
    checks = list(checks or HEALTH_CHECKS)
    # 空报告没有任何证据可供判定；即使调用方把 required_keys 设为空，
    # 也不能把“没有检查项”视为健康通过。
    numeric_check_keys = {item[0] for item in checks}
    if not stats or not any(key in stats for key in numeric_check_keys):
        return False, ["  INVALID health_report      空报告或没有任何可判定的健康指标"]
    if required_keys is None:
        required_keys = DEFAULT_REQUIRED_KEYS
    required_keys = set(required_keys)
    known = {item[0] for item in checks}
    # 额外的健康元数据（如空报告）也必须经过同一有限性/有效性逻辑。
    info_lines = []
    for key in sorted(set(stats) - known - {"batches"}):
        value = stats[key]
        if isinstance(value, Evidence) and value.status == INVALID:
            checks.append((key, "<", 0.0, "健康采集元数据"))
        elif isinstance(value, str) and _is_reason_key(key):
            info_lines.append(f"  INFO    {key:<18} {value}")
    lines = list(info_lines)
    all_ok = True
    for key, op, bound, desc in checks:
        required = key in required_keys
        if key not in stats:
            if required:
                all_ok = False
                lines.append(f"  INVALID {key:<18} 缺少必需证据（不能按模块未启用跳过）")
            else:
                lines.append(f"  SKIP    {key:<18}（未提供；对应模块未启用或本批无此诊断）")
            continue
        raw_value = stats[key]
        if isinstance(raw_value, str):
            if required or key in {item[0] for item in HEALTH_CHECKS}:
                all_ok = False
                lines.append(f"  INVALID {key:<18} 数值健康指标收到字符串 {raw_value!r}")
                continue
            # 只有已知非数值原因/元数据允许作为 INFO，不得用于数值检查项。
            if _is_reason_key(key):
                lines.append(f"  INFO    {key:<18} {raw_value}")
                continue
            all_ok = False
            lines.append(f"  INVALID {key:<18} 未识别的非数值元数据 {raw_value!r}")
            continue
        evidence = _as_evidence(raw_value)
        if evidence.status == INVALID or evidence.value is None:
            all_ok = False
            n_text = f" n={evidence.n}" if evidence.n is not None else ""
            value_text = "None" if evidence.value is None else f"{evidence.value:.6g}"
            lines.append(
                f"  INVALID {key:<18} = {value_text}{n_text}  {evidence.reason} — {desc}")
            continue
        if evidence.status == SKIP:
            if required:
                all_ok = False
                lines.append(f"  INVALID {key:<18} 必需证据被标记 SKIP：{evidence.reason}")
            else:
                lines.append(f"  SKIP    {key:<18} {evidence.reason}")
            continue
        if evidence.status not in (PASS, FAIL):
            all_ok = False
            lines.append(f"  INVALID {key:<18} 未知状态 {evidence.status}: {evidence.reason}")
            continue
        val = evidence.value
        healthy = (val < bound) if op == "<" else (val > bound)
        failed = not healthy
        if expect_collapse:
            healthy = not healthy
        mark = PASS if healthy else FAIL
        if not healthy:
            all_ok = False
        lines.append(
            f"  {mark:<7} {key:<18} = {val:.4f}  阈值 {op} {bound}  — {desc}")
    return all_ok, lines


def collect_health_stats(model, batch_fn, pad_id, mask_id, total_steps, n_batches=4):
    """逐 batch 收集证据，不把独立 batch 的重置窗口平均成更大样本。

    返回 ``{"batches": [stats,...], ...}``，同时保留每 batch 的原始键供日志/调试。
    顶层标量只用于兼容旧调用：仅当某键在所有 batch 都为有效数值时给出均值；
    任一 batch 无效则保留首个 Evidence，避免平均掩盖失败。健康断言应使用
    ``collect_health_reports`` 或遍历 ``batches``。
    """
    batches = collect_health_reports(
        model, batch_fn, pad_id, mask_id, total_steps, n_batches=n_batches)
    merged = {"batches": batches}
    if not batches:
        merged["health_report"] = Evidence.unavailable("NO_HEALTH_BATCHES")
        return merged
    keys = set().union(*(b.keys() for b in batches))
    for key in keys:
        # 原因字符串是逐 batch 元数据，不参与数值 Evidence 聚合；保留首个
        # 非空原因即可，绝不能转成 NON_NUMERIC INVALID 后反过来阻塞健康。
        if _is_reason_key(key):
            merged[key] = next(
                (report[key] for report in batches
                 if isinstance(report.get(key), str) and report[key]), "")
            continue
        # 每个 batch 都必须提供该键；缺失不能从其他 batch 的均值“补齐”。
        if any(key not in report for report in batches):
            merged[key] = Evidence.unavailable("MISSING_IN_ONE_OR_MORE_BATCHES")
            continue
        evidences = [_as_evidence(report[key]) for report in batches]
        bad = next((e for e in evidences
                    if e.status == INVALID or e.value is None), None)
        if bad is not None:
            merged[key] = bad
        elif any(e.status == SKIP for e in evidences):
            merged[key] = next(e for e in evidences if e.status == SKIP)
        else:
            merged[key] = sum(e.value for e in evidences) / len(evidences)
    return merged


def required_keys_for_config(cfg):
    """根据已启用模块生成必需健康键；未启用的可选检查仍可 SKIP。"""
    required = {"z_std_img", "z_std_txt"}
    if cfg is not None and getattr(cfg, "alignment_method", "infonce") != "none":
        required.update({"align_std_img", "align_std_txt"})
    return required


def collect_health_reports(model, batch_fn, pad_id, mask_id, total_steps, n_batches=4):
    """执行 n_batches 次 eval forward，返回逐 batch stats（不写训练记忆）。"""
    model.eval()
    raw = model.module if hasattr(model, "module") else model
    reports = []
    with torch.no_grad():
        for _ in range(n_batches):
            if hasattr(raw, "_reset_ac_buffer"):
                raw._reset_ac_buffer()
            img, txt = batch_fn()
            _loss, _parts, stats = model(
                img, txt, pad_id, mask_id, step=total_steps, total_steps=total_steps)
            reports.append(stats)
    return reports


def assert_health(stats, checks=None, expect_collapse=False, stream=None,
                  required_keys=None):
    """打印健康报告；任一 batch FAIL/INVALID 则退出。"""
    stream = stream or sys.stdout
    if isinstance(stats, dict) and "batches" in stats:
        reports = stats["batches"]
        if not reports:
            reports = [{"health_report": Evidence.unavailable("NO_HEALTH_BATCHES")}]
    else:
        reports = [stats]
    all_lines = []
    passed = True
    # 对 collect_health_stats 的结果，顶层 merged 已传播跨 batch 缺失/INVALID。
    # 聚合时，所有 HEALTH_CHECKS 键都必须在每个 batch 出现；否则就是证据不一致，
    # 不能在顶层当作可选缺失，再由逐 batch SKIP 抵消。
    if isinstance(stats, dict) and stats.get("batches") and required_keys is None:
        required_keys = required_keys_for_config(None)
        required_keys.update({item[0] for item in (checks or HEALTH_CHECKS)
                              if item[0] in stats})
    aggregated = stats if isinstance(stats, dict) and "batches" in stats else None
    if aggregated is not None:
        ok, lines = check_health(
            {k: v for k, v in aggregated.items() if k != "batches"},
            checks=checks, expect_collapse=expect_collapse,
            required_keys=required_keys)
        passed = ok
        all_lines.extend(lines)
    for index, report in enumerate(reports, 1):
        if len(reports) > 1:
            all_lines.append(f"-- health sample {index}/{len(reports)} --")
        ok, lines = check_health(
            report, checks=checks, expect_collapse=expect_collapse,
            required_keys=required_keys)
        passed = passed and ok
        all_lines.extend(lines)
    title = "塌缩确认断言（负向测试 expect_collapse）" if expect_collapse else "训练健康断言"
    print(f"\n=== {title} ===", file=stream)
    for line in all_lines:
        print(line, file=stream)
    if passed:
        tag = "确认塌缩：负向测试通过" if expect_collapse else "全部必需健康证据通过"
        print(f"\n{tag}", file=stream)
        return True
    print("\n健康断言失败：FAIL/INVALID/必需证据缺失均不能被当作通过。", file=stream)
    raise SystemExit(1)
