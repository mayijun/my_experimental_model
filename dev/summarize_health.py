#!/usr/bin/env python3
"""汇总一个或多个训练日志里的「健康断言」块，输出跨 run 对比表。

解析口径与 ``evaluation.health.assert_health`` 打印的格式严格对齐：

    === 训练健康断言 ===
      PASS  readout_cos_img  = 0.1234  阈值 < 0.95  — ...
      FAIL  align_std        = 0.0123  阈值 > 0.05  — ...
    ==> 检测到塌缩 / 退化，训练失败（exit 1）

负向测试（``expect_collapse``）的判定语义已在打印时反转，故这里直接信任 PASS/FAIL 标记。
某个日志没有断言块（训练崩在门控之前）时，该行记为 NO_ASSERT，方便定位崩溃配置。

用法：
    python dev/summarize_health.py run1.log run2.log ...
    python dev/summarize_health.py --format csv --output summary.csv logs/*.log
    python dev/summarize_health.py --labels baseline,fixD_off logs/*.log
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

#   MARK  key  =  val  阈值 op bound
_LINE_RE = re.compile(
    r"^\s*(?P<mark>PASS|FAIL)\s+(?P<key>\S+?)\s*=\s*(?P<val>[-+0-9.eE]+)\s*"
    r"阈值\s*(?P<op>[<>])\s*(?P<bound>[0-9.]+)"
)
_TITLE_RE = re.compile(r"^===\s+.*断言.*\s+===$")
_VERDICT_RE = re.compile(r"^==>\s*(?P<msg>.+?)\s*$")


def _parse_log(path: Path) -> dict:
    """返回 {key: (mark, value_str, op, bound)} 以及 verdict 文本。取日志中最后一个断言块。"""
    metrics: dict = {}
    verdict = ""
    in_block = False
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        return {"__error__": str(e), "__verdict__": "", "__metrics__": metrics}
    for line in text.splitlines():
        if _TITLE_RE.match(line):
            in_block = True
            metrics = {}  # 新块重置，最终保留最后一块
            verdict = ""
            continue
        if in_block:
            m = _LINE_RE.match(line)
            if m:
                metrics[m.group("key")] = (m.group("mark"), m.group("val"))
                continue
            v = _VERDICT_RE.match(line)
            if v:
                verdict = v.group("msg")
                in_block = False
    return {"__metrics__": metrics, "__verdict__": verdict}


def _label(path: Path, labels: list[str], idx: int) -> str:
    if idx < len(labels) and labels[idx]:
        return labels[idx]
    return path.stem


def _result_of(metrics: dict) -> str:
    if not metrics:
        return "NO_ASSERT"
    fails = [k for k, (mark, _) in metrics.items() if mark == "FAIL"]
    return "FAIL(" + ",".join(fails) + ")" if fails else "PASS"


def build_table(logs: list[Path], labels: list[str]) -> tuple[list[str], list[dict]]:
    rows = []
    all_keys: list[str] = []
    seen = set()
    for i, p in enumerate(logs):
        parsed = _parse_log(p)
        label = _label(p, labels, i)
        metrics = parsed["__metrics__"]
        row = {"__label__": label, "__result__": _result_of(metrics),
               "__verdict__": parsed.get("__verdict__", ""),
               "__path__": str(p)}
        for k in metrics:
            if k not in seen:
                seen.add(k)
                all_keys.append(k)
        for k, (mark, val) in metrics.items():
            row[k] = (mark, val)
        rows.append(row)
    return all_keys, rows


def _fmt_cell(row: dict, key: str) -> str:
    v = row.get(key)
    if v is None:
        return "—"
    mark, val = v
    return f"{val} ({mark})"


def render_markdown(all_keys: list[str], rows: list[dict]) -> str:
    header = ["run"] + all_keys + ["result"]
    lines = []
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for r in rows:
        cells = [r["__label__"]] + [_fmt_cell(r, k) for k in all_keys] + [r["__result__"]]
        lines.append("| " + " | ".join(cells) + " |")
    # 汇总
    n_pass = sum(1 for r in rows if r["__result__"] == "PASS")
    n_fail = sum(1 for r in rows if r["__result__"].startswith("FAIL"))
    n_no = sum(1 for r in rows if r["__result__"] == "NO_ASSERT")
    lines.append("")
    lines.append(f"汇总：{len(rows)} 个 run — PASS {n_pass} / FAIL {n_fail} / NO_ASSERT {n_no}")
    for r in rows:
        if r["__result__"] != "PASS":
            lines.append(f"  - {r['__label__']}: {r['__result__']}  ({r['__path__']})")
    return "\n".join(lines)


def render_csv(all_keys: list[str], rows: list[dict]) -> str:
    import csv
    import io

    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["run"] + all_keys + ["result"])
    for r in rows:
        w.writerow([r["__label__"]] + [_fmt_cell(r, k) for k in all_keys] + [r["__result__"]])
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("logs", nargs="+", help="训练日志文件（含健康断言块）")
    ap.add_argument("--format", choices=["markdown", "csv"], default="markdown")
    ap.add_argument("--labels", default="", help="逗号分隔的 run 名，按顺序覆盖文件名标签")
    ap.add_argument("--output", default="", help="写入文件（默认 stdout）")
    args = ap.parse_args()

    logs = [Path(p) for p in args.logs]
    missing = [str(p) for p in logs if not p.is_file()]
    if missing:
        print(f"[summarize] 警告：以下日志不存在，跳过：{missing}", file=sys.stderr)
        logs = [p for p in logs if p.is_file()]
    if not logs:
        print("[summarize] 没有可读的日志文件", file=sys.stderr)
        sys.exit(2)

    labels = [s.strip() for s in args.labels.split(",")] if args.labels else []
    all_keys, rows = build_table(logs, labels)
    out = render_csv(all_keys, rows) if args.format == "csv" else render_markdown(all_keys, rows)
    if args.output:
        Path(args.output).write_text(out + "\n", encoding="utf-8")
        print(f"[summarize] 已写入 {args.output}", file=sys.stderr)
    else:
        print(out)


if __name__ == "__main__":
    main()
