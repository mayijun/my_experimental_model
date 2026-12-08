#!/usr/bin/env python3
"""Compare two JEPA_PAIR_AUDIT JSONL files event by event.

Usage: python compare_paired_rng_audit.py ARM_A.jsonl ARM_B.jsonl [--steps N]
Exit 0 only when event sequence, initial state, batches and masks match exactly.
Training JSON artifacts are not modified.
"""
import argparse
import json
from pathlib import Path


def load(path):
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                record = json.loads(line)
                record["_line"] = line_number
                records.append(record)
    return records


def comparable(record):
    ignored = {"seq", "_line", "event"}
    return {k: v for k, v in record.items() if k not in ignored}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--steps", type=int, default=0,
                        help="expected optimizer steps; 0 only checks observed events")
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--output", help="optional JSON summary path")
    args = parser.parse_args()
    a = load(args.a)
    b = load(args.b)
    mismatches = []
    if len(a) != len(b):
        mismatches.append({"kind": "record_count", "a": len(a), "b": len(b)})
    for index, (ra, rb) in enumerate(zip(a, b)):
        if ra.get("event") == "argv" and rb.get("event") == "argv":
            continue  # arm name/save/log paths intentionally differ
        if ra.get("event") != rb.get("event"):
            mismatches.append({"kind": "event", "index": index,
                               "a": ra.get("event"), "b": rb.get("event")})
            continue
        if comparable(ra) != comparable(rb):
            keys = sorted(set(comparable(ra)) | set(comparable(rb)))
            changed = {k: {"a": ra.get(k), "b": rb.get(k)}
                       for k in keys if ra.get(k) != rb.get(k)}
            mismatches.append({"kind": "payload", "index": index,
                               "event": ra.get("event"), "changed": changed})
    batches_a = [r for r in a if r.get("event") == "batch"]
    batches_b = [r for r in b if r.get("event") == "batch"]
    expected_batches = args.steps * args.grad_accum if args.steps else None
    if expected_batches is not None and len(batches_a) != expected_batches:
        mismatches.append({"kind": "expected_batches_a", "expected": expected_batches,
                           "actual": len(batches_a)})
    if expected_batches is not None and len(batches_b) != expected_batches:
        mismatches.append({"kind": "expected_batches_b", "expected": expected_batches,
                           "actual": len(batches_b)})
    initial_a = next((r for r in a if r.get("event") == "initial_state"), None)
    initial_b = next((r for r in b if r.get("event") == "initial_state"), None)
    if initial_a is None or initial_b is None:
        mismatches.append({"kind": "missing_initial_state"})
    counts_a = {}
    counts_b = {}
    for record in a:
        counts_a[record.get("event")] = counts_a.get(record.get("event"), 0) + 1
    for record in b:
        counts_b[record.get("event")] = counts_b.get(record.get("event"), 0) + 1
    result = {
        "ok": not mismatches,
        "a": str(args.a), "b": str(args.b),
        "records_a": len(a), "records_b": len(b),
        "event_counts_a": counts_a, "event_counts_b": counts_b,
        "batches_a": len(batches_a), "batches_b": len(batches_b),
        "initial_model_sha256_a": initial_a.get("model_sha256") if initial_a else None,
        "initial_model_sha256_b": initial_b.get("model_sha256") if initial_b else None,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:30],
    }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)
    raise SystemExit(0 if result["ok"] else 2)


if __name__ == "__main__":
    main()
