#!/usr/bin/env python
"""Teacher-semantic readability of source Z and cross-modal reader outputs.

Frozen eval-only features on a fixed paired eval archive.  This complements
probe_token_information.py by adding own/other/zero reader representations.
It does not estimate mutual information or prove correct source conditioning.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.common.information_probe import kernel_report, masked_token_summaries
from dev.common.retrieval_geometry import deterministic_split


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pool(z, valid):
    mean = masked_token_summaries(z, valid, kinds=("mean", "std"), )
    return torch.cat([mean["mean"], mean["std"]], dim=-1).float().cpu()


def load_feature_archive(path):
    """Load a frozen feature archive without importing model code or CUDA."""
    import numpy as np

    with np.load(path, allow_pickle=True) as data:
        feature_meta = json.loads(str(data["metadata"]))
        arrays = {
            key: torch.from_numpy(data[key])
            for key in data.files if key != "metadata"
        }
    n = int(feature_meta["n"])
    bad = {key: tuple(value.shape) for key, value in arrays.items()
           if value.ndim == 0 or value.shape[0] != n}
    if bad:
        raise ValueError(f"feature rows inconsistent with n={n}: {bad}")
    return arrays, feature_meta


def _paired_bootstrap(delta, *, statistic="changed_minus_own",
                      seed=20261212, samples=5000):
    """Paired row bootstrap for a per-row difference vector."""
    import numpy as np

    delta = np.asarray(delta, dtype=np.float64)
    if delta.ndim != 1 or delta.size == 0:
        raise ValueError("delta must be a nonempty vector")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, delta.size, size=(samples, delta.size))
    means = delta[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n": int(delta.size),
        f"mean_{statistic}": float(delta.mean()),
        "median_delta": float(np.median(delta)),
        "positive_count": int((delta > 0).sum()),
        "negative_count": int((delta < 0).sum()),
        "unchanged_count": int((delta == 0).sum()),
        "bootstrap95_mean_delta": [float(lo), float(hi)],
        "bootstrap_samples": int(samples),
        "bootstrap_seed": int(seed),
    }


def _rank_bootstrap(own_ranks, changed_ranks, *, seed=20261212, samples=5000):
    """Paired row bootstrap for changed-minus-own 1-based rank differences."""
    own = torch.as_tensor(own_ranks).double()
    changed = torch.as_tensor(changed_ranks).double()
    if own.shape != changed.shape or own.ndim != 1 or own.numel() == 0:
        raise ValueError("rank arrays must be equal nonempty vectors")
    out = _paired_bootstrap(
        (changed - own).numpy(), statistic="rank_delta_changed_minus_own",
        seed=seed, samples=samples)
    out["worse_count"] = out.pop("positive_count")
    out["improved_count"] = out.pop("negative_count")
    return out


def _paired_score_delta(pred, own_target, donor_target, center):
    """Compare own/donor teacher similarities for the SAME predictions."""
    pred = pred.double()
    own_target = own_target.double()
    donor_target = donor_target.double()
    center = center.double()
    # Match evaluate_predictions: training-mean-centered teacher coordinates.
    p = pred - center
    own = ((own_target - center) * p).sum(dim=1)
    donor = ((donor_target - center) * p).sum(dim=1)
    delta = donor - own
    summary = _paired_bootstrap(
        delta.numpy(), statistic="donor_minus_own_score")
    summary["donor_better_count"] = summary.pop("positive_count")
    summary["own_better_count"] = summary.pop("negative_count")
    return {
        **summary,
        "scores": {
            "own": [float(v) for v in own],
            "donor": [float(v) for v in donor],
            "donor_minus_own": [float(v) for v in delta],
        },
        "boundary": "raw dot-product score in train-centered teacher coordinates; "
                    "not a calibrated probability or source-selection accuracy",
    }


def fixed_own_counterfactuals(arrays, train, val, test, *, lambdas, n):
    """Fit each own model once, then score changed inputs with the SAME model."""
    from dev.common.information_probe import LinearRidgeProbe

    out = {}
    panels = [
        ("image_reader_own", "teacher_image",
         ["image_reader_other", "image_reader_zero", "image_query_allmask"]),
        ("text_reader_own", "teacher_text",
         ["text_reader_other", "text_reader_zero", "text_query_allmask"]),
    ]
    if "image_query_allmask_plus_text_source" in arrays:
        panels.append((
            "image_query_allmask_plus_text_source", "teacher_image",
            ["image_query_allmask_plus_text_source_other",
             "image_query_allmask_plus_text_source_zero"]))
    if "text_query_allmask_plus_image_source" in arrays:
        panels.append((
            "text_query_allmask_plus_image_source", "teacher_text",
            ["text_query_allmask_plus_image_source_other",
             "text_query_allmask_plus_image_source_zero"]))
    for own_name, target_name, alternatives in panels:
        x, y = arrays[own_name].double(), arrays[target_name].double()
        probe = LinearRidgeProbe(x[train], y[train])
        best, grid = probe.fit_select(
            x[val], y[val], lambdas=lambdas, gamma_factors=[])
        center = probe.y_stats["mean"]
        own = probe.evaluate(x[test], y[test], best, include_records=True,
                             center=center)
        own_pred_std = probe.predict(x[test], best)
        own_pred = (own_pred_std * probe.y_stats["std"].cpu()
                    + probe.y_stats["mean"].cpu())
        donor_rows = (test + 1) % n
        panel = {
            "own_donor_target_score": _paired_score_delta(
                own_pred, y[test], y[donor_rows], center),
            "selected": {k: v for k, v in best.items()
                          if k not in ("alpha", "coef", "score")},
            "validation_grid": grid,
            "own_holdout": own,
            "changed": {},
            "boundary": "same fitted own-source model and target coordinates; "
                        "rank delta measures paired sensitivity, not source "
                        "selection accuracy or causal information",
        }
        for name in alternatives:
            pred_std = probe.predict(arrays[name][test], best)
            pred = pred_std * probe.y_stats["std"].cpu() + probe.y_stats["mean"].cpu()
            changed = probe.evaluate(
                arrays[name][test], y[test], best, include_records=True,
                center=center)
            donor_rows = (test + 1) % n
            donor_score = _paired_score_delta(
                pred, y[test], y[donor_rows], center)
            own_contrast = torch.tensor(
                panel["own_donor_target_score"]["scores"]["donor_minus_own"])
            changed_contrast = torch.tensor(
                donor_score["scores"]["donor_minus_own"])
            donor_shift = _paired_bootstrap(
                (changed_contrast - own_contrast).numpy(),
                statistic="donor_contrast_changed_minus_own")
            panel["changed"][name] = {
                "holdout": changed,
                "donor_target_score": donor_score,
                "donor_shift_vs_own": donor_shift,
                "i2t_rank_delta": _rank_bootstrap(
                    own["train_mean_centered"]["i2t"]["ranks"],
                    changed["train_mean_centered"]["i2t"]["ranks"]),
                "t2i_rank_delta": _rank_bootstrap(
                    own["train_mean_centered"]["t2i"]["ranks"],
                    changed["train_mean_centered"]["t2i"]["ranks"]),
            }
        out[f"{own_name}__to__{target_name}"] = panel
    return out


def apply_teacher_override(args, arrays, feature_meta, n):
    if not args.teacher_npz:
        return None
    teachers, meta = load_feature_archive(args.teacher_npz)
    if int(meta["n"]) != n:
        raise ValueError(f"teacher n={meta['n']} does not match student n={n}")
    old_rows = feature_meta.get("row_indices")
    new_rows = meta.get("row_indices")
    if old_rows is not None and new_rows is not None and old_rows != new_rows:
        raise ValueError("teacher and student feature row_indices differ")
    selected = {}
    for target, key in (("teacher_image", args.teacher_image_key),
                        ("teacher_text", args.teacher_text_key)):
        if key not in teachers:
            raise KeyError(f"teacher archive missing {key}; has {sorted(teachers)}")
        arrays[target] = teachers[key]
        selected[target] = key
    return {"path": args.teacher_npz, "selected_keys": selected,
            "row_indices": new_rows, "metadata": meta}


def fit_and_write(args, arrays, feature_meta, n):
    teacher_override = apply_teacher_override(args, arrays, feature_meta, n)
    train, val, test = deterministic_split(n, seed=args.seed)
    report = {
        "schema": "reader-source-information/v1",
        "source": feature_meta,
        "teacher_override": teacher_override,
        "protocol": {
            "train_val_test": [len(train), len(val), len(test)],
            "split_indices": {k: v.tolist() for k, v in
                              zip(("train", "val", "holdout"), (train, val, test))},
            "fit": "train standardization/ridge; val selection; holdout true paired targets",
            "null": "three train+val target permutations with repeated val selection",
            "lambdas": args.lambdas,
            "run_rbf": bool(args.run_rbf),
        },
        "fits": {},
        "boundary": "finite probe-family readability, not MI; coordinate changes can "
                    "alter linear readout without destroying information; other/zero "
                    "reader features are not source-selection accuracy.",
    }
    directions = [
        ("image_source", "teacher_image"),
        ("text_source", "teacher_text"),
        ("text_source", "teacher_image"),
        ("image_prez", "teacher_image"),
        ("text_prez", "teacher_text"),
        ("image_prez", "teacher_text"),
        ("text_prez", "teacher_image"),
        ("image_prez_plus_source", "teacher_text"),
        ("text_prez_plus_source", "teacher_image"),
        ("teacher_image", "teacher_text"),
        ("teacher_text", "teacher_image"),
        ("image_reader_own", "teacher_image"),
        ("image_reader_other", "teacher_image"),
        ("image_reader_zero", "teacher_image"),
        ("image_query_allmask", "teacher_image"),
        ("image_source", "teacher_text"),
        ("text_query_allmask_plus_image_source", "teacher_text"),
        ("text_query_allmask_plus_image_source_other", "teacher_text"),
        ("image_query_allmask_plus_text_source", "teacher_image"),
        ("image_query_allmask_plus_text_source_other", "teacher_image"),
        ("text_reader_own", "teacher_text"),
        ("text_reader_other", "teacher_text"),
        ("text_reader_zero", "teacher_text"),
        ("text_query_allmask", "teacher_text"),
        ("text_length", "teacher_image"),
        ("text_length", "teacher_text"),
    ]
    if "image_prez" in arrays and "image_source" in arrays:
        arrays["image_prez_plus_source"] = torch.cat(
            [arrays["image_prez"], arrays["image_source"]], dim=1)
    if "text_prez" in arrays and "text_source" in arrays:
        arrays["text_prez_plus_source"] = torch.cat(
            [arrays["text_prez"], arrays["text_source"]], dim=1)
    if "text_query_allmask" in arrays and "image_source" in arrays:
        arrays["text_query_allmask_plus_image_source"] = torch.cat(
            [arrays["text_query_allmask"], arrays["image_source"]], dim=1)
        arrays["text_query_allmask_plus_image_source_other"] = torch.cat(
            [arrays["text_query_allmask"], arrays["image_source"].roll(-1, dims=0)], dim=1)
        arrays["text_query_allmask_plus_image_source_zero"] = torch.cat(
            [arrays["text_query_allmask"], torch.zeros_like(arrays["image_source"])], dim=1)
    if "image_query_allmask" in arrays and "text_source" in arrays:
        arrays["image_query_allmask_plus_text_source"] = torch.cat(
            [arrays["image_query_allmask"], arrays["text_source"]], dim=1)
        arrays["image_query_allmask_plus_text_source_other"] = torch.cat(
            [arrays["image_query_allmask"], arrays["text_source"].roll(-1, dims=0)], dim=1)
        arrays["image_query_allmask_plus_text_source_zero"] = torch.cat(
            [arrays["image_query_allmask"], torch.zeros_like(arrays["text_source"])], dim=1)
    optional = {"image_prez", "text_prez",
                "image_prez_plus_source", "text_prez_plus_source",
                "text_query_allmask_plus_image_source",
                "image_query_allmask_plus_text_source"}
    missing = [(x, y) for x, y in directions
               if x not in arrays or y not in arrays]
    required_missing = [(x, y) for x, y in missing if x not in optional]
    if required_missing:
        raise KeyError(f"missing feature arrays for directions: {required_missing}")
    directions = [(x, y) for x, y in directions if (x, y) not in missing]
    lambdas = [float(x) for x in args.lambdas.split(",")]
    gammas = [float(x) for x in args.gamma_factors.split(",")]
    for x_name, y_name in directions:
        x = arrays[x_name].double()
        y = arrays[y_name].double()
        nulls = []
        gen = torch.Generator().manual_seed(20261212)
        for _ in range(args.null_seeds):
            perm = torch.randperm(len(train) + len(val), generator=gen)
            tv = torch.cat([train, val])
            yp = y[tv][perm]
            nulls.append((yp[:len(train)], yp[len(train):]))
        result = kernel_report(
            x[train], y[train], x[val], y[val], x[test], y[test],
            lambdas=lambdas, gamma_factors=gammas, null_targets=nulls,
            learning_sizes=args.learning_sizes, probe_kind="linear")
        if args.run_rbf:
            result["rbf"] = kernel_report(
                x[train], y[train], x[val], y[val], x[test], y[test],
                lambdas=lambdas, gamma_factors=gammas, null_targets=[],
                learning_sizes=(), probe_kind="rbf")
        report["fits"][f"{x_name}__to__{y_name}"] = result
        h = result["holdout"]["train_mean_centered"]
        print(f"{x_name} -> {y_name}: top1={h['mean_top1']:.4f} "
              f"r2c={result['holdout']['r2_split_centered']:.4f} "
              f"train_top1={result['train']['train_mean_centered']['mean_top1']:.4f}",
              flush=True)
    cf_names = ("image_reader_own", "image_reader_other", "image_reader_zero",
                "image_query_allmask", "text_reader_own", "text_reader_other",
                "text_reader_zero", "text_query_allmask")
    if all(name in arrays for name in cf_names):
        report["fixed_own_counterfactuals"] = fixed_own_counterfactuals(
            arrays, train, val, test, lambdas=lambdas, n=n)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.output}", flush=True)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt", nargs="?")
    p.add_argument("eval_pt", nargs="?")
    p.add_argument("--features-npz", default=None,
                   help="skip extraction and fit a previously saved feature archive")
    p.add_argument("--teacher-npz", default=None,
                   help="optional row-aligned native teacher archive replacing targets")
    p.add_argument("--teacher-image-key", default="teacher_image")
    p.add_argument("--teacher-text-key", default="teacher_text")
    p.add_argument("--output", required=True)
    p.add_argument("--save-features", default=None)
    p.add_argument("--extract-only", action="store_true")
    p.add_argument("--samples", type=int, default=512)
    p.add_argument("--skip", type=int, default=0,
                   help="initial fixed-eval row offset; recorded in feature metadata")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--null-seeds", type=int, default=3)
    p.add_argument("--run-rbf", type=int, default=0)
    p.add_argument("--lambdas", default="0.01,0.1,1,10,100,1000")
    p.add_argument("--gamma-factors", default="0.1,0.3,1,3")
    p.add_argument("--learning-sizes", default="128,256")
    args = p.parse_args(argv)
    if args.features_npz:
        arrays, feature_meta = load_feature_archive(args.features_npz)
        return fit_and_write(args, arrays, feature_meta, int(feature_meta["n"]))
    if not args.ckpt or not args.eval_pt:
        p.error("ckpt and eval_pt are required unless --features-npz is used")
    if not torch.cuda.is_available():
        raise SystemExit("feature extraction requires CUDA")

    from dev.common.eval_set import load_fixed_eval
    from dev.common.ckpt import build_model, load_blob, text_content_mask

    device = torch.device("cuda")
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.eval()
    images, text_ids, _captions, meta = load_fixed_eval(args.eval_pt)
    if not 0 <= args.skip < images.size(0):
        raise ValueError(f"--skip must be in [0,{images.size(0) - 1}]")
    end = min(args.skip + args.samples, images.size(0))
    images = images[args.skip:end]
    text_ids = text_ids[args.skip:end]
    n = images.size(0)
    if n < 20:
        raise ValueError(f"selected eval window has only {n} rows")
    arrays = {}
    teacher = {"teacher_image": [], "teacher_text": []}
    captured = {}
    def capture_teacher(key):
        def hook(_module, _inputs, output):
            value = getattr(output, "pooler_output", None)
            if value is not None:
                captured[key] = value.detach().float()[0].cpu()
            # Returning a tensor would replace the HF module output!
            return None
        return hook

    def capture_prez(key):
        def hook(_module, _inputs, output):
            if torch.is_tensor(output):
                # Keep the token tensor on the encoder device until pooling;
                # its valid mask lives there too.
                captured[key] = output.detach().float()[0]
            return None
        return hook

    handles = [
        model.image_online.patch_embed.vision.register_forward_hook(capture_teacher("ti")),
        model.text_online.patch_embed.text.register_forward_hook(capture_teacher("tt")),
        # head output is exactly the shared-core input for both modalities.
        model.image_online.head.register_forward_hook(capture_prez("pi")),
        model.text_online.head.register_forward_hook(capture_prez("pt")),
    ]

    def encode_reader(query_z, query_valid, source_z, source_valid, reader, zero=False):
        if zero:
            with mock.patch.object(reader, "_attend",
                                   return_value=source_z.new_zeros(
                                       1, query_z.size(1), cfg.dim)):
                out = reader(query_z, source_z, q_valid=query_valid,
                             source_valid=source_valid)
        else:
            out = reader(query_z, source_z, q_valid=query_valid,
                         source_valid=source_valid)
        return out

    keys = [
        "text_source", "image_source", "image_prez", "text_prez",
        "image_query_allmask", "text_query_allmask", "text_query_clean",
        "text_reader_own", "text_reader_other", "text_reader_zero",
        "image_reader_own", "image_reader_other", "image_reader_zero",
    ]
    for key in keys:
        arrays[key] = []
    lengths = []
    try:
        with torch.no_grad():
            for i in range(n):
                image = images[i].float().div(255.0).unsqueeze(0).to(device)
                ids = text_ids[i].long().unsqueeze(0).to(device)
                j = (i + 1) % n
                other_ids = text_ids[j].long().unsqueeze(0).to(device)
                captured.clear()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zi, vi = model.image_online(image)
                    zt, vt = model.text_online(ids, pad_id=tok.pad_id)
                    own_pi = captured["pi"]
                    own_pt = captured["pt"]
                    own_ti = captured["ti"].float().cpu().reshape(1, -1)
                    own_tt = captured["tt"].float().cpu().reshape(1, -1)
                    zo, vo = model.text_online(other_ids, pad_id=tok.pad_id)
                    other_image = images[j].float().div(255.0).unsqueeze(0).to(device)
                    zio, vio = model.image_online(other_image)
                    query_mask = torch.ones(1, cfg.n_patches, dtype=torch.bool, device=device)
                    zero_image = torch.zeros_like(image)
                    qi0, qvi0 = model.image_online(zero_image, mask=query_mask)
                    # All content tokens are masked; special/padding layout is
                    # retained, matching the all-mask CE query family.
                    content = text_content_mask(ids, tok, tok.pad_id)
                    masked_ids = ids.masked_fill(content, tok.mask_id)
                    qt, qvt = model.text_online(masked_ids, pad_id=tok.pad_id)
                    ri_own = encode_reader(qi0, qvi0, zt, vt, model.img_from_txt)
                    ri_other = encode_reader(qi0, qvi0, zo, vo, model.img_from_txt)
                    ri_zero = encode_reader(qi0, qvi0, zt, vt, model.img_from_txt, zero=True)
                    rt_own = encode_reader(qt, qvt, zi, vi, model.txt_from_img)
                    rt_other = encode_reader(qt, qvt, zio, vio, model.txt_from_img)
                    rt_zero = encode_reader(qt, qvt, zi, vi, model.txt_from_img, zero=True)
                arrays["text_source"].append(pool(zt, vt))
                arrays["image_source"].append(pool(zi, vi))
                arrays["text_prez"].append(pool(own_pt.unsqueeze(0), vt))
                arrays["image_prez"].append(pool(own_pi.unsqueeze(0), vi))
                arrays["image_query_allmask"].append(pool(qi0, qvi0))
                arrays["text_query_allmask"].append(pool(qt, qvt))
                arrays["text_query_clean"].append(pool(zt, vt))
                arrays["image_reader_own"].append(pool(ri_own, qvi0))
                arrays["image_reader_other"].append(pool(ri_other, qvi0))
                arrays["image_reader_zero"].append(pool(ri_zero, qvi0))
                arrays["text_reader_own"].append(pool(rt_own, vt))
                arrays["text_reader_other"].append(pool(rt_other, vt))
                arrays["text_reader_zero"].append(pool(rt_zero, vt))
                lengths.append(float(vt.sum().item()))
                teacher["teacher_image"].append(own_ti)
                teacher["teacher_text"].append(own_tt)
                if (i + 1) % 50 == 0:
                    print(f"encoded {i+1}/{n}", flush=True)
    finally:
        for handle in handles:
            handle.remove()

    arrays = {key: torch.cat(rows, dim=0) for key, rows in arrays.items()}
    arrays.update({key: torch.cat(rows, dim=0) for key, rows in teacher.items()})
    arrays["text_length"] = torch.tensor(lengths).unsqueeze(1)
    feature_meta = {
        "ckpt": args.ckpt,
        "eval_pt": args.eval_pt,
        "eval_pt_sha256": sha256(args.eval_pt),
        "eval_meta": meta,
        "skip": args.skip,
        "row_indices": [args.skip + i for i in range(n)],
        "n": n,
        "pooling": "masked valid-token mean and std concatenated",
        "prez": "online encoder head output (shared-core input), pooled with the same valid mask; not frozen-teacher/raw-frontend H and not an information upper bound",
        "other_protocol": "next row modulo n; not an audited semantic negative",
        "query_protocol": "image query is zero RGB + all patches masked; text reader query masks every content token while retaining special/padding layout; text_query_clean duplicates text_source and is NOT a query-only control",
        "zero_attention": "reader._attend output zeroed; query residual/norm/MLP retained",
        "precision": "bf16 encoder/reader autocast; pooled features cast float32",
        "step": blob.get("step"),
    }
    if args.save_features:
        path = Path(args.save_features)
        path.parent.mkdir(parents=True, exist_ok=True)
        import numpy as np
        np.savez_compressed(path, metadata=json.dumps(feature_meta),
                            **{k: v.numpy() for k, v in arrays.items()})

    if args.extract_only:
        print(f"[extract-only] {n} rows saved; skipping probe fits", flush=True)
        return 0
    return fit_and_write(args, arrays, feature_meta, n)


if __name__ == "__main__":
    raise SystemExit(main())
