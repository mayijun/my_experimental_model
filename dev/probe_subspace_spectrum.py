#!/usr/bin/env python3
"""Read-only token/sequence geometry in fixed random orthogonal subspaces.

Generic checkpoint and manifest: no run-specific defaults.  This probe does
not train, modify M-bar, or compute a new loss.  It collects two contiguous
32-sample windows (stream indices 0:32 and 32:64), evaluates full-space and
fixed projected spectra for chunks of four sequences, and saves per-sample
within-sequence statistics for length-floor analysis.

Token rows are not independent samples.  ``rank_cap`` is only the algebraic
centered-matrix rank bound, not an effective independent-sample count.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob  # noqa: E402
from dev.common.stats import covariance_spectrum  # noqa: E402

MODALITIES = ("image", "text")
UNITS = ("token_global", "token_within", "sequence_mean")


def orthogonal_projections(dim, ranks, seeds):
    """Fixed Gaussian-QR orthonormal columns for every rank/seed pair."""
    out = {}
    for rank in ranks:
        if not 1 <= rank <= dim:
            raise ValueError(f"rank {rank} outside 1..{dim}")
        for seed in seeds:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            a = torch.randn(dim, rank, generator=gen, dtype=torch.float64)
            q, _ = torch.linalg.qr(a, mode="reduced")
            if q.shape != (dim, rank):
                raise RuntimeError("unexpected QR shape")
            out[(int(rank), int(seed))] = q
    return out


def centered_rows(sequences, unit):
    """Return rows and algebraic centered-rank cap for one group."""
    lengths = [int(x.shape[0]) for x in sequences]
    if not sequences or min(lengths) < 1:
        raise ValueError("all sequences must contain at least one row")
    n = sum(lengths)
    g = len(sequences)
    if unit == "token_global":
        rows = torch.cat(sequences, dim=0)
        rows = rows - rows.mean(dim=0, keepdim=True)
        cap = max(n - 1, 0)
        return rows, n, cap
    if unit == "token_within":
        rows = torch.cat([x - x.mean(dim=0, keepdim=True) for x in sequences], dim=0)
        cap = max(n - g, 0)
        return rows, n, cap
    if unit == "sequence_mean":
        rows = torch.stack([x.mean(dim=0) for x in sequences], dim=0)
        rows = rows - rows.mean(dim=0, keepdim=True)
        return rows, g, max(g - 1, 0)
    raise ValueError(f"unknown unit: {unit}")


def spectrum_record(rows, n, rank_cap, projection=None):
    """Full-space when projection=None, otherwise project rows first."""
    if projection is not None:
        rows = rows @ projection.to(dtype=rows.dtype, device=rows.device)
    dim = int(rows.size(1))
    gram = rows.t() @ rows
    audit = covariance_spectrum(gram, float(max(n, 1)))
    cap = min(dim, int(rank_cap))
    result = {
        "valid": audit["valid"], "dim": dim, "n_stat": int(n),
        "rank_cap": cap, "pr": None, "pr_over_dim": audit["pr_over_d"],
        "rank99": audit["rank99"], "top1_energy": audit["top1_energy"],
        "min_eigenvalue": audit["min_eigenvalue"],
        "negative_eigenvalues": audit["negative_eigenvalues"],
        "total_trace": audit["total_trace"], "frobenius_sq": audit["frobenius_sq"],
    }
    if audit["valid"]:
        result["pr"] = float(audit["pr_over_d"] * dim)
        result["rank99_over_cap"] = (
            float(audit["rank99"]) / max(cap, 1) if cap > 0 else None)
        result["rank99_over_dim"] = float(audit["rank99"]) / dim
        result["rank99_exceeds_algebraic_cap"] = bool(audit["rank99"] > cap)
    return result


def file_stem(path):
    return str(path)


def write_csv(path, rows):
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("--split", default="eval")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--samples", type=int, default=64,
                    help="contiguous samples; first/second 32 become skip0/32 windows")
    ap.add_argument("--window-size", type=int, default=32)
    ap.add_argument("--chunk-size", type=int, default=4)
    ap.add_argument("--ranks", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--projection-seeds", type=int, nargs="+",
                    default=[11801, 11802, 11803])
    ap.add_argument("--output", required=True)
    ap.add_argument("--features-output", default=None)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA；该探针按 bf16 加载 0.3B checkpoint")
    if a.samples < 2 * a.window_size or a.window_size % a.chunk_size:
        raise SystemExit("samples>=2*window_size and window_size divisible by chunk_size")

    device = torch.device("cuda")
    blob = load_blob(a.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.to(dtype=torch.bfloat16)
    pad_id = tok.pad_id
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    gen = mixture_iterator(manifest[a.split], tok, pad_id, cfg.text_len,
                           cfg.image_size, seed=a.seed, shuffle_buffer=0,
                           include_source=True, augment=False)
    raw = []
    with torch.no_grad():
        for index in range(a.samples):
            img, ids, source = next(gen)
            img = img.unsqueeze(0).to(device, dtype=torch.bfloat16)
            ids = torch.as_tensor(ids).unsqueeze(0).to(device)
            zi, vi = model.image_online(img)
            zt, vt = model.text_online(ids, pad_id=pad_id)
            item = {
                "index": index, "source": str(source),
                "image_z": zi[0].detach().cpu(),
                "image_valid": vi[0].detach().cpu(),
                "text_z": zt[0].detach().cpu(),
                "text_valid": vt[0].detach().cpu(),
                "text_ids": ids[0].detach().cpu(),
            }
            for modality, z, valid in (("image", zi, vi), ("text", zt, vt)):
                rows = z[0][valid[0]].detach().float().cpu()
                item[f"{modality}_rows"] = rows
                item[f"{modality}_length"] = int(rows.shape[0])
                item[f"{modality}_mean"] = rows.mean(dim=0)
            raw.append(item)
            if (index + 1) % 16 == 0:
                print(f"encoded {index + 1}/{a.samples}", flush=True)

    dim = int(cfg.dim)
    projections = orthogonal_projections(dim, a.ranks, a.projection_seeds)
    spectrum_rows = []
    sample_rows = []
    window_records = []

    def add_spectrum(row_base, sequences_by_modality, group, scope):
        for modality in MODALITIES:
            sequences = sequences_by_modality[modality]
            lengths = [x.shape[0] for x in sequences]
            for unit in UNITS:
                rows, n_stat, cap = centered_rows(sequences, unit)
                full = spectrum_record(rows, n_stat, cap)
                base = dict(row_base, group=group, scope=scope, modality=modality,
                            unit=unit, G=len(sequences), N=sum(lengths),
                            mean_length=sum(lengths) / len(lengths),
                            min_length=min(lengths), max_length=max(lengths),
                            projection_seed="full", r=dim, **full)
                spectrum_rows.append(base)
                for rank in a.ranks:
                    for seed in a.projection_seeds:
                        p = projections[(rank, seed)]
                        projected = spectrum_record(rows, n_stat, cap, p)
                        spectrum_rows.append(dict(
                            row_base, group=group, scope=scope, modality=modality,
                            unit=unit, G=len(sequences), N=sum(lengths),
                            mean_length=sum(lengths) / len(lengths),
                            min_length=min(lengths), max_length=max(lengths),
                            projection_seed=seed, r=rank, **projected))

    for window_index in range(2):
        start = window_index * a.window_size
        stop = start + a.window_size
        items = raw[start:stop]
        skip = start
        row_base = {"arm": Path(a.ckpt).stem, "window": window_index,
                    "skip": skip, "start_index": start, "end_index": stop}
        window_records.append({
            **row_base, "sources": sorted({x["source"] for x in items}),
            "text_lengths": [x["text_length"] for x in items],
            "image_lengths": [x["image_length"] for x in items],
        })
        all_sequences = {m: [x[f"{m}_rows"] for x in items] for m in MODALITIES}
        add_spectrum(row_base, all_sequences, "all", "all32")
        for chunk in range(a.window_size // a.chunk_size):
            lo = chunk * a.chunk_size
            hi = lo + a.chunk_size
            chunk_items = items[lo:hi]
            seq = {m: [x[f"{m}_rows"] for x in chunk_items] for m in MODALITIES}
            add_spectrum(dict(row_base, chunk=chunk), seq, f"chunk{chunk}", "chunk4")

        for local_index, item in enumerate(items):
            global_index = start + local_index
            for modality in MODALITIES:
                rows = item[f"{modality}_rows"]
                length = int(rows.shape[0])
                centered = rows - rows.mean(dim=0, keepdim=True)
                mean = item[f"{modality}_mean"]
                mean_sq = float(mean.square().sum().clamp_min(1e-12))
                sample_base = {
                    "arm": Path(a.ckpt).stem, "window": window_index,
                    "skip": skip, "index": local_index,
                    "global_stream_index": global_index, "source": item["source"],
                    "modality": modality, "length": length,
                    "mean_norm": float(mean.norm()),
                }
                full = spectrum_record(centered, length, max(length - 1, 0))
                sample_rows.append(dict(sample_base, r=dim,
                                        projection_seed="full", **full))
                for rank in a.ranks:
                    for seed in a.projection_seeds:
                        p = projections[(rank, seed)]
                        projected = spectrum_record(
                            centered, length, max(length - 1, 0), p)
                        projected_mean = p.t().double() @ mean.double()
                        sample_rows.append(dict(
                            sample_base, r=rank, projection_seed=seed, **projected,
                            projected_mean_energy_fraction=float(
                                projected_mean.square().sum() / mean_sq)))

    output = {
        "schema": "c118_subspace_spectrum_v1",
        "ckpt": str(Path(a.ckpt).resolve()),
        "manifest": str(Path(a.manifest).resolve()),
        "cfg_dim": dim, "split": a.split, "seed": a.seed,
        "shuffle_buffer": 0, "augment": False,
        "samples": a.samples, "window_size": a.window_size,
        "chunk_size": a.chunk_size, "ranks": [dim, *a.ranks],
        "projection_seeds": a.projection_seeds,
        "projection_rule": "CPU torch.randn(float64, seed=projection_seed), reduced QR; same P for both modalities and all windows",
        "centering": {
            "token_global": "all valid rows pooled, one global mean; N total tokens",
            "token_within": "each sequence centered separately before concatenation; cap=N-G",
            "sequence_mean": "one masked mean per sequence, centered over G; cap=G-1",
        },
        "boundary": "Descriptive fixed-window geometry. Token rows and sequences are correlated; rank_cap is algebraic, not independent sample size. No semantic correspondence, mutual information, convergence, optimal rank, or training benefit is established. CE association requires separate identical-protocol records and is exploratory.",
        "windows": window_records,
        "spectrum_rows": spectrum_rows,
        "sample_rows": sample_rows,
    }
    Path(a.output).write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    write_csv(str(a.output) + ".spectrum.csv", spectrum_rows)
    write_csv(str(a.output) + ".samples.csv", sample_rows)
    if a.features_output:
        torch.save({
            "ckpt": a.ckpt, "seed": a.seed, "skip_windows": [0, a.window_size],
            "samples": raw,
            "boundary": "bf16 padded online Z + valid masks; no decoder/CE features. Same stream protocol as retrieval probe; no input hashes were present in historical CE JSON.",
        }, a.features_output)
    print(json.dumps({"output": a.output, "spectrum_rows": len(spectrum_rows),
                      "sample_rows": len(sample_rows),
                      "text_lengths": [x["text_length"] for x in raw]}, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
