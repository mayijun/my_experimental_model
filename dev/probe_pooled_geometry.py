"""Zero-training pooled-representation geometry and retrieval probe.

Consumes either a row archive produced by ``dev/probe_crossview_layers.py``
(``layers["image:core"]`` / ``layers["text:core"]``) or a small .pt with the
same layer mapping.  No checkpoint, optimizer or GPU is required.

For every paired layer:
  1. deterministic train/val/holdout split;
  2. fit means/PCs/whitening ONLY on train;
  3. select one non-CSLS transform by val mean MRR;
  4. report all candidates on every split and the selected holdout result;
  5. report random-pairing permutation nulls and CSLS separately.

This is a finite-sample, paired-instance retrieval diagnostic.  It does not
measure semantic alignment, causal source use or nonlinear information.  The
train rows may have been consumed by training, so train metrics are not
generalization evidence.  CSLS uses evaluation-query/gallery neighborhood
statistics and is therefore transductive.

Example:
  uv run python dev/probe_pooled_geometry.py ROWS.pt \
    --pairs core,head --output geometry.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.common.retrieval_geometry import (
    apply_transform,
    csls_scores,
    deterministic_split,
    energy_diagnostics,
    fit_transform,
    cosine_scores,
    pairing_permutation_null,
    permutation_p_value,
    retrieval_metrics,
)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rows_archive(path):
    """Load a .pt row archive or a compact .npz evidence archive.

    NPZ stores layer arrays under their original ``image:<layer>`` keys and
    JSON metadata in a scalar ``metadata`` array.  ``allow_pickle=False`` is
    used so untrusted archives cannot execute objects.
    """
    path = Path(path)
    if path.suffix != ".npz":
        return torch.load(path, map_location="cpu", weights_only=False)
    import numpy as np

    with np.load(path, allow_pickle=False) as blob:
        metadata = {}
        if "metadata" in blob.files:
            metadata = json.loads(str(blob["metadata"].item()))
        layers = {
            key: torch.from_numpy(blob[key]).float().cpu()
            for key in blob.files if key != "metadata"
        }
    return {**metadata, "layers": layers}


def save_rows_archive(archive, path):
    """Atomically save row metadata/arrays as .pt or compressed .npz."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".npz":
        import numpy as np

        layers = archive["layers"]
        metadata = {k: v for k, v in archive.items() if k != "layers"}
        arrays = {k: v.detach().cpu().numpy() for k, v in layers.items()}
        with open(tmp, "wb") as f:
            np.savez_compressed(f, metadata=json.dumps(metadata), **arrays)
    else:
        torch.save(archive, tmp)
    tmp.replace(path)


def _specs(d, n_train):
    """Pre-registered candidate grid; PC rank cannot exceed train rank."""
    yield {"kind": "raw", "scope": "none"}
    yield {"kind": "center", "scope": "modality"}
    yield {"kind": "center", "scope": "shared"}
    max_k = min(32, d - 1, n_train - 1)
    for k in (1, 2, 4, 8, 16, 32):
        if k <= max_k:
            yield {"kind": "pc", "scope": "modality", "k": k}
            yield {"kind": "pc", "scope": "shared", "k": k}
    yield {"kind": "diag", "scope": "modality"}
    for gamma in (0.0, 0.1, 0.5, 0.9, 1.0):
        yield {"kind": "shrink", "scope": "modality", "gamma": gamma}


def _fit_pair(x_train, t_train, spec, ridge):
    scope = spec.get("scope", "modality")
    if scope == "none":
        return None, None
    if scope == "shared":
        params = fit_transform(torch.cat([x_train, t_train], dim=0), spec, ridge=ridge)
        return params, params
    return (
        fit_transform(x_train, spec, ridge=ridge),
        fit_transform(t_train, spec, ridge=ridge),
    )


def _apply_pair(x, t, params):
    px, pt = params
    return apply_transform(x, px), apply_transform(t, pt)


def _compact_null(null, keep_values):
    out = {k: v for k, v in null.items() if k not in ("top1_values", "mrr_values")}
    if keep_values:
        out["top1_values"] = null["top1_values"]
        out["mrr_values"] = null["mrr_values"]
    return out


def evaluate_pair(name, image, text, args):
    n = int(image.size(0))
    if text.size(0) != n:
        raise ValueError(f"{name}: image/text row mismatch {image.shape} vs {text.shape}")
    train, val, test = deterministic_split(n, seed=args.seed)
    splits = {"train": train, "val": val, "holdout": test}
    x_train, t_train = image[train], text[train]

    raw_scores = {
        split: cosine_scores(image[idx], text[idx]) for split, idx in splits.items()
    }
    candidates = []
    fitted = {}
    for spec in _specs(int(image.size(1)), len(train)):
        key = json.dumps(spec, sort_keys=True)
        params = _fit_pair(x_train, t_train, spec, args.ridge)
        fitted[key] = (spec, params)
        row = {"spec": spec, "splits": {}}
        for split, idx in splits.items():
            if spec["kind"] == "raw":
                x, t = image[idx], text[idx]
            else:
                x, t = _apply_pair(image[idx], text[idx], params)
            scores = cosine_scores(x, t)
            metrics = retrieval_metrics(scores)
            row["splits"][split] = metrics
        candidates.append(row)

    def val_mrr(row):
        return float(row["splits"]["val"]["mean_mrr"])

    # Deterministic tie-break: MRR, then top1, then pre-registered candidate order.
    selected = max(enumerate(candidates), key=lambda item: (
        val_mrr(item[1]),
        float(item[1]["splits"]["val"]["mean_top1"]),
        -item[0],
    ))[1]
    selected_key = json.dumps(selected["spec"], sort_keys=True)

    # Null distributions for raw and selected transform on holdout only.
    nulls = {}
    for label, spec, params in (
        ("raw", {"kind": "raw", "scope": "none"}, None),
        ("selected", selected["spec"], fitted[selected_key][1]),
    ):
        if spec["kind"] == "raw":
            x, t = image[test], text[test]
        else:
            x, t = _apply_pair(image[test], text[test], params)
        scores = cosine_scores(x, t)
        null = pairing_permutation_null(
            scores, permutations=args.permutations, seed=args.permutation_seed)
        observed = retrieval_metrics(scores)
        nulls[label] = {
            "pairing": _compact_null(null, keep_values=(label == "selected")),
            "mrr_p_one_sided": permutation_p_value(
                null["mrr_values"], observed["mean_mrr"]),
            "top1_p_one_sided": permutation_p_value(
                null["top1_values"], observed["mean_top1"]),
        }

    # CSLS is a separate, transductive family; never used for model selection.
    csls = {}
    for label, spec, params in (
        ("raw", {"kind": "raw", "scope": "none"}, None),
        ("modality_center", {"kind": "center", "scope": "modality"}, None),
        ("selected", selected["spec"], fitted[selected_key][1]),
    ):
        if label == "modality_center":
            center_spec = spec
            params = _fit_pair(x_train, t_train, center_spec, args.ridge)
        csls[label] = {"spec": spec, "splits": {}}
        for split, idx in splits.items():
            if spec["kind"] == "raw":
                x, t = image[idx], text[idx]
            else:
                x, t = _apply_pair(image[idx], text[idx], params)
            base = cosine_scores(x, t)
            corrected, info = csls_scores(base, k=args.csls_k)
            metrics = retrieval_metrics(corrected)
            metrics["score_boundary"] = "CSLS score units, not cosine"
            metrics["csls"] = info
            csls[label]["splits"][split] = metrics

    def best_by(metric):
        return max(
            candidates,
            key=lambda r: float(r["splits"]["holdout"].get(metric) or -1.0),
        )["spec"]

    result = {
        "layer": name,
        "shapes": {"image": list(image.shape), "text": list(text.shape)},
        "split_indices": {k: [int(v) for v in idx.tolist()] for k, idx in splits.items()},
        "selection": {
            "metric": "val mean_mrr",
            "selected_spec": selected["spec"],
            "val_mean_mrr": val_mrr(selected),
            "raw_val_mean_mrr": candidates[0]["splits"]["val"]["mean_mrr"],
            "warning": "selected on val; holdout is the only confirmatory split",
        },
        "raw": {
            split: retrieval_metrics(raw_scores[split]) for split in splits
        },
        "selected_holdout": selected["splits"]["holdout"],
        "delta_selected_minus_raw_holdout": {
            metric: selected["splits"]["holdout"][metric] - candidates[0]["splits"]["holdout"][metric]
            for metric in ("mean_top1", "mean_mrr")
        },
        "oracle_holdout_best_spec_NOT_SELECTABLE": {
            "mean_top1": best_by("mean_top1"),
            "mean_mrr": best_by("mean_mrr"),
            "warning": "uses holdout labels; sensitivity only, never a tuned result",
        },
        "energy": {
            "image_all": energy_diagnostics(image),
            "text_all": energy_diagnostics(text),
            "image_train": energy_diagnostics(image[train]),
            "text_train": energy_diagnostics(text[train]),
            "image_holdout": energy_diagnostics(image[test]),
            "text_holdout": energy_diagnostics(text[test]),
        },
        "permutation_null_holdout": nulls,
        "csls_transductive": csls,
        "candidates": candidates,
        "boundary": (
            "Paired-instance retrieval on a finite Flickr eval draw. "
            "No semantic/human-grounding claim; train rows may have been seen "
            "during training. Transform fitting uses train only; hyperparameter "
            "selection uses val only; holdout is reported without refitting."
        ),
    }
    return result


def extract_core_rows(args):
    """Run clean online encoders and save pooled final-Z rows (no training)."""
    if not args.ckpt:
        raise SystemExit("rows 不存在时必须提供 --ckpt")
    if not torch.cuda.is_available():
        raise SystemExit("checkpoint feature extraction requires CUDA")
    from data_prepare.hf_datasets import mixture_iterator
    from dev.common.eval_set import load_fixed_eval
    from inference.run import load_checkpoint
    from model.encoder import masked_token_mean

    device = torch.device("cuda")
    model, cfg, tokenizer = load_checkpoint(args.ckpt, device)
    model.eval()
    if args.eval_pt:
        images, text_ids, _captions, _meta = load_fixed_eval(args.eval_pt)
        stream = None
        n_total = int(images.size(0))
    else:
        if not args.manifest:
            raise SystemExit("特征提取需要 --manifest 或 --eval-pt")
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        if args.split not in manifest or not manifest[args.split]:
            raise SystemExit(f"manifest 缺少非空 split={args.split!r}")
        stream = mixture_iterator(
            manifest[args.split], tokenizer, tokenizer.pad_id,
            cfg.text_len, cfg.image_size, seed=args.seed,
            shuffle_buffer=0, include_source=False, augment=False)
        for _ in range(args.skip):
            next(stream)
        n_total = int(args.samples)

    image_rows, text_rows = [], []
    with torch.no_grad():
        for idx in range(min(int(args.samples), n_total)):
            if stream is not None:
                image, ids = next(stream)
            else:
                image = images[idx].float() / 255.0
                ids = text_ids[idx].long()
            image = image.unsqueeze(0).to(device=device, dtype=torch.float32)
            ids = torch.as_tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zi, vi = model.image_online(image)
                zt, vt = model.text_online(ids, pad_id=tokenizer.pad_id)
            if int(vt.sum()) == 0:
                continue
            image_rows.append(masked_token_mean(zi.float(), vi)[0].cpu())
            text_rows.append(masked_token_mean(zt.float(), vt)[0].cpu())
            if (idx + 1) % 64 == 0:
                print(f"[extract] {idx + 1}/{min(int(args.samples), n_total)}", flush=True)

    if len(image_rows) < 60:
        raise SystemExit(f"有效样本只有 {len(image_rows)}，至少需要 60")
    archive = {
        "format": "pooled_geometry_rows_v1",
        "ckpt": str(args.ckpt),
        "manifest": str(args.manifest) if args.manifest else None,
        "eval_pt": str(args.eval_pt) if args.eval_pt else None,
        "split": args.split,
        "step": args.step,
        "seed": args.seed,
        "skip": args.skip,
        "n": len(image_rows),
        "source": "clean online final Z token masked means; augment=False",
        "layers": {
            "image:core": torch.stack(image_rows).float(),
            "text:core": torch.stack(text_rows).float(),
        },
    }
    output = Path(args.save_rows)
    save_rows_archive(archive, output)
    print(f"[extract] saved {len(image_rows)} pairs to {output}", flush=True)
    return archive


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows", nargs="?", help="existing row archive .pt with layers mapping")
    p.add_argument("--ckpt", default=None, help="optional: extract final-Z rows from ckpt")
    p.add_argument("--manifest", default=None)
    p.add_argument("--eval-pt", default=None, help="fixed eval set; preferred for confirmation")
    p.add_argument("--split", default="eval")
    p.add_argument("--samples", type=int, default=512)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--save-rows", default=None, help="save extracted row archive here")
    p.add_argument("--pairs", default="core",
                   help="comma-separated layer suffixes; keys image:<name>/text:<name>")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=123, help="split permutation seed")
    p.add_argument("--permutation-seed", type=int, default=20261212)
    p.add_argument("--permutations", type=int, default=300)
    p.add_argument("--csls-k", type=int, default=10)
    p.add_argument("--ridge", type=float, default=1e-2,
                   help="shrinkage-whitening ridge times mean variance")
    args = p.parse_args(argv)

    if args.rows:
        path = Path(args.rows)
    elif args.save_rows:
        path = Path(args.save_rows)
    else:
        raise SystemExit("必须提供 rows，或使用 --save-rows 指定特征输出路径")
    if not path.exists():
        archive = extract_core_rows(args)
    else:
        if args.ckpt:
            print(f"[probe] reuse existing rows {path}; --ckpt ignored", flush=True)
        archive = load_rows_archive(path)
    layers = archive.get("layers", archive)
    pairs = [x.strip() for x in args.pairs.split(",") if x.strip()]
    if not pairs:
        raise SystemExit("--pairs 不能为空")

    report = {
        "schema": "jepa_pooled_geometry_probe/v1",
        "source": {
            "rows_path": str(path.resolve()),
            "rows_sha256": _sha256(path),
            "format": archive.get("format") if isinstance(archive, dict) else None,
            "ckpt": archive.get("ckpt") if isinstance(archive, dict) else None,
            "manifest": archive.get("manifest") if isinstance(archive, dict) else None,
            "eval_pt": archive.get("eval_pt") if isinstance(archive, dict) else None,
            "step": archive.get("step") if isinstance(archive, dict) else None,
            "stream_seed": archive.get("seed") if isinstance(archive, dict) else None,
            "stream_skip": archive.get("skip") if isinstance(archive, dict) else None,
            "n_archive": archive.get("n") if isinstance(archive, dict) else None,
            "source_description": archive.get("source") if isinstance(archive, dict) else None,
        },
        "protocol": {
            "split": "deterministic random permutation 60/20/20",
            "split_seed": args.seed,
            "fit": "means/PC/whitening on train only; no train+val refit",
            "selection": "val mean MRR; one selected spec per layer",
            "ranks": "worst position among exact ties; float64",
            "ridge": args.ridge,
            "csls_k": args.csls_k,
            "csls_transductive": True,
            "permutations": args.permutations,
        },
        "pairs": {},
    }
    for name in pairs:
        ki, kt = f"image:{name}", f"text:{name}"
        if ki not in layers or kt not in layers:
            available = sorted(layers.keys())
            raise SystemExit(f"缺少 {ki}/{kt}; available={available}")
        image = layers[ki].float().cpu()
        text = layers[kt].float().cpu()
        print(f"[probe] {name}: n={image.size(0)} d={image.size(1)}", flush=True)
        report["pairs"][name] = evaluate_pair(name, image, text, args)
        sel = report["pairs"][name]["selection"]["selected_spec"]
        delta = report["pairs"][name]["delta_selected_minus_raw_holdout"]
        print(f"[probe] {name}: selected={sel} delta={delta}", flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out)
    print(f"[done] {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
