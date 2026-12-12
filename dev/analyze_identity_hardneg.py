"""Length / bag-of-words / hard-negative controls for C201-style feature dumps.

This is a generic post-processor for features produced by
``probe_teacher_ridge.py --feature-dump`` and the matching eval sidecar JSON.
It does not depend on a specific checkpoint or experiment name.

The first ``--fit-n`` rows are split 60/20/20 for ridge selection.  Rows after
that index form the external test bank.  Caption hard negatives are selected
without labels from train-only vocabulary; the true pair is always candidate 0.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.probe_teacher_ridge import (  # noqa: E402
    _fit_choose_lambda,
    _kernel_candidates,
    _kernel_ridge_fit,
    _kernel_ridge_predict,
    _retrieval,
    _ridge_predict,
    _split_indices,
)

STOP = set(
    "a an and are as at be been but by for from has have he her his if in into is it "
    "its of on or she that the their them then there these they this those to was were "
    "will with you your we our not no so than too very can just should now".split()
)


def _tokens(text):
    return [w for w in re.findall(r"[a-zA-Z0-9]+", text.lower()) if len(w) >= 3 and w not in STOP]


def _hard_sets(bow, ks):
    sim = F.normalize(bow, dim=1) @ F.normalize(bow, dim=1).t()
    sim.fill_diagonal_(-1)
    out = {}
    for k in ks:
        nn = sim.topk(k - 1, dim=1).indices
        out[k] = torch.cat([torch.arange(sim.size(0)).unsqueeze(1), nn], dim=1)
    return out


def _hard_metrics(q, k, candidates, center=None):
    qc = kc = center
    if isinstance(center, tuple):
        qc, kc = center
    qq = F.normalize(q - qc if qc is not None else q, dim=1)
    kk = F.normalize(k - kc if kc is not None else k, dim=1)
    hits = 0
    margin = 0.0
    for i in range(q.size(0)):
        c = candidates[i]
        scores = qq[i] @ kk[c].t()
        hits += int(scores.argmax().item() == 0)
        margin += float(scores[0] - (scores.sum() - scores[0]) / (len(c) - 1))
    return {"top1": hits / q.size(0), "correct": hits, "margin": margin / q.size(0)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features")
    p.add_argument("eval_sidecar")
    p.add_argument("--fit-n", type=int, default=512)
    p.add_argument("--split-seed", type=int, default=123)
    p.add_argument("--hard-k", default="16,32")
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)

    if str(args.features).endswith(".npz"):
        import numpy as np
        archive = np.load(args.features)
        blob = {k: torch.from_numpy(archive[k]) for k in archive.files}
    else:
        blob = torch.load(args.features, map_location="cpu", weights_only=False)
    captions = json.loads(Path(args.eval_sidecar).read_text(encoding="utf-8"))["captions"]
    fit_n = int(args.fit_n)
    n = int(blob["teacher_image"].size(0))
    if len(captions) != n or not 60 <= fit_n < n:
        raise SystemExit("captions/features length mismatch or invalid --fit-n")
    tr, va, _ = _split_indices(fit_n, args.split_seed)
    fit = torch.cat([tr, va])
    ext = torch.arange(fit_n, n)
    ks = [int(v) for v in args.hard_k.split(",") if v.strip()]

    docs = [_tokens(c) for c in captions]
    vocab = {}
    for doc in docs[:fit_n]:
        for w in doc:
            vocab.setdefault(w, len(vocab))
    bow = torch.zeros(n, len(vocab))
    for i, doc in enumerate(docs):
        for w in doc:
            j = vocab.get(w)
            if j is not None:
                bow[i, j] += 1
        bow[i] /= bow[i].sum().clamp_min(1)
    hard = {
        "external": _hard_sets(bow[ext], ks),
        "val": _hard_sets(bow[va], [k for k in ks if k <= va.numel()]),
    }

    report = {"fit_n": fit_n, "external_n": int(ext.numel()), "vocab_size": len(vocab), "length": {}, "bow": {}, "students": {}, "direct_z": {}, "teacher_native": {}, "bow_student_ensemble": {}}
    length = blob["text_length"].float().unsqueeze(1)
    xlen = torch.cat([length, length.square(), length.log()], dim=1)
    for target_name, target in (("teacher_image", blob["teacher_image"]), ("teacher_text", blob["teacher_text"])):
        pred, _, info = _ridge_predict(xlen[fit], target[fit], xlen[ext], 10.0)
        from dev.probe_teacher_ridge import _retrieval
        report["length"][target_name] = _retrieval(pred, target[ext])

    lambdas = [0.1, 1.0, 10.0, 100.0, 1000.0]
    for target_name in ("teacher_image", "teacher_text"):
        target = blob[target_name]
        lam, val_r2 = _fit_choose_lambda(bow[tr], target[tr], bow[va], target[va], lambdas)
        pred, _, info = _ridge_predict(bow[fit], target[fit], bow[ext], lam)
        ym = info["y_mean"]
        full = _retrieval(pred, target[ext])
        full_centered = _retrieval(pred - ym, target[ext] - ym)
        report["bow"][target_name] = {"lambda": lam, "val_r2": val_r2, "full": full, "full_centered": full_centered, "hard": {}}
        for k, c in hard["external"].items():
            report["bow"][target_name]["hard"][str(k)] = _hard_metrics(pred, target[ext], c, ym)

    pairs = [
        ("image_final_mean", "teacher_text", "i2t"),
        ("text_embed_mean", "teacher_image", "t2i"),
        ("text_frontend_mean", "teacher_image", "t2i"),
        ("text_head_mean", "teacher_image", "t2i"),
        ("text_final_mean", "teacher_image", "t2i"),
    ]
    kernel_lams = [0.001, 0.01, 0.1, 1.0, 10.0]
    gammas = [0.1, 0.3, 1.0, 3.0, 10.0]
    for feature_name, target_name, direction in pairs:
        if feature_name not in blob:
            continue
        x = blob[feature_name]
        target = blob[target_name]
        best = _kernel_candidates(x[tr], target[tr], x[va], target[va], kernel_lams, gammas, "centered_margin")
        model = _kernel_ridge_fit(x[fit], target[fit], best["lambda"], best["gamma"])
        pred = _kernel_ridge_predict(model, x[ext])
        center = target[fit].mean(0)
        entry = {"direction": direction, "selected": best, "hard": {}}
        for k, c in hard["external"].items():
            entry["hard"][str(k)] = _hard_metrics(pred, target[ext], c, center)
        report["students"][feature_name] = entry

    ti, tt = blob["teacher_image"], blob["teacher_text"]
    for direction, q, k in (("i2t", ti, tt), ("t2i", tt, ti)):
        report["teacher_native"][direction] = {
            str(kname): _hard_metrics(q[ext], k[ext], c) for kname, c in hard["external"].items()
        }

    # Optional ensemble: choose only the weight on validation caption hard-16,
    # then report external metrics.  Both predictions share teacher-image space.
    if "text_final_mean" in blob and "teacher_image" in blob:
        target = blob["teacher_image"]
        lam, _ = _fit_choose_lambda(bow[tr], target[tr], bow[va], target[va], lambdas)
        bp_ext, _, binfo = _ridge_predict(bow[fit], target[fit], bow[ext], lam)
        bp_val, _, vinfo = _ridge_predict(bow[tr], target[tr], bow[va], lam)
        x = blob["text_final_mean"]
        best = _kernel_candidates(x[tr], target[tr], x[va], target[va], kernel_lams, gammas, "centered_margin")
        mf = _kernel_ridge_fit(x[fit], target[fit], best["lambda"], best["gamma"])
        sp_ext = _kernel_ridge_predict(mf, x[ext])
        mv = _kernel_ridge_fit(x[tr], target[tr], best["lambda"], best["gamma"])
        sp_val = _kernel_ridge_predict(mv, x[va])
        weights = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
        best_w = None
        if 16 in hard["val"]:
            for w in weights:
                qv = F.normalize(bp_val - vinfo["y_mean"], dim=1) + w * F.normalize(sp_val - vinfo["y_mean"], dim=1)
                score = _hard_metrics(qv, target[va], hard["val"][16])["top1"]
                if best_w is None or score > best_w[0]:
                    best_w = (score, w)
        w = best_w[1] if best_w else 0.0
        q_ext = F.normalize(bp_ext - binfo["y_mean"], dim=1) + w * F.normalize(sp_ext - binfo["y_mean"], dim=1)
        report["bow_student_ensemble"] = {
            "selected_weight": w, "val_top1": best_w[0] if best_w else None, "hard": {},
            "boundary": "validation-selected ensemble; not evidence of identity beyond caption semantics",
        }
        for kname, c in hard["external"].items():
            report["bow_student_ensemble"]["hard"][str(kname)] = _hard_metrics(q_ext, target[ext], c)

    if "image_final_mean" in blob and "text_final_mean" in blob:
        qi, kt = blob["image_final_mean"], blob["text_final_mean"]
        for direction, q, k in (("i2t", qi, kt), ("t2i", kt, qi)):
            entry = {}
            for kname, c in hard["external"].items():
                entry[str(kname)] = {
                    "raw": _hard_metrics(q[ext], k[ext], c),
                    "centered": _hard_metrics(q[ext], k[ext], c, (q[fit].mean(0), k[fit].mean(0))),
                }
            report["direct_z"][direction] = entry

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
