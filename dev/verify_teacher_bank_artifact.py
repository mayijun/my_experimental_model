#!/usr/bin/env python
"""Compare a v1 teacher-bank artifact with its live checkpoint head/queue.

Runs on CPU when the checkpoint can be loaded with ``mmap``; a GPU is not
required for the projection itself.  This is a numerical compatibility check,
not a retrieval-quality experiment.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.common.ckpt import load_blob  # noqa: E402
from evaluation.teacher_bank import TeacherBank, _queue_snapshot  # noqa: E402
from model.config import config_from_checkpoint  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("artifact")
    p.add_argument("--rows", type=int, default=8)
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)

    blob = load_blob(args.checkpoint)
    cfg = config_from_checkpoint(blob["cfg"])
    state = blob["model"]
    bank = TeacherBank.load(args.artifact)
    n = min(int(args.rows), 8)
    gen = torch.Generator().manual_seed(207)
    # Random raw teacher-scale rows exercise the linear/center arithmetic only.
    ti = torch.randn(n, bank.teacher_dim_image, generator=gen)
    tt = torch.randn(n, bank.teacher_dim_text, generator=gen)
    wi = state["frozen_bank_head.shared_proj.net.weight"].float()
    qi = _queue_snapshot(state, "image").float()
    qt = _queue_snapshot(state, "text").float()
    mu_i = (qi @ wi.t()).mean(0)
    mu_t = (qt @ wi.t()).mean(0)
    expected_i = torch.nn.functional.normalize(ti @ wi.t() - mu_i, dim=-1)
    expected_t = torch.nn.functional.normalize(tt @ wi.t() - mu_t, dim=-1)
    actual_i, actual_t = bank.encode_pair(ti, tt)
    diff_i = (actual_i - expected_i).abs().max().item()
    diff_t = (actual_t - expected_t).abs().max().item()
    report = {
        "ok": bool(diff_i < 2e-5 and diff_t < 2e-5),
        "rows": n,
        "max_abs_diff_image": diff_i,
        "max_abs_diff_text": diff_t,
        "queue_rows": [int(qi.size(0)), int(qt.size(0))],
        "checkpoint_step": blob.get("step"),
        "artifact_dim": bank.dim,
        "note": "random teacher-scale vectors test arithmetic only; retrieval validation uses real features separately",
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
