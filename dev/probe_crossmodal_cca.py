"""Read-only cross-modal CCA spectrum and alignment-map probe.

在固定导出 eval 集上，用池化后的 image Z / text Z 估计配对跨模态谱，并比较
三类对齐映射的 held-out 检索与残差：

  direct : 不拟合；raw 与 train-mean-centered cosine 检索
  ridge  : 无约束线性映射（LinearRidgeProbe，lambda 在 val 上选）
  proc   : 截断正交 Procrustes（r 维子空间上的一个旋转）

CCA 使用只在 train 上拟合的 ridge 正则白化；报告 canonical correlation 谱、
谱隙、交叉协方差奇异值谱、participation ratio、rank99，以及配对置换 null。
test 行不参与任何 mean / whitening / 映射拟合。

边界：
- 模型主路径是 token 级 Z，没有样本级池化训练目标；这里的 masked-mean 是只读
  摘要，不是模型的原生表征。
- 检索/R2/CCA 都是有限样本线性诊断，不证明语义对齐、旋转唯一性或 decoder 使用。
- n_train <= d 时协方差秩亏，ridge 必填；谱在 rank_cap 之外不可辨识。
- CCA 的 canonical correlation 在 n≈d 时会明显虚高；必须和置换 null 一起读。

用法（无默认 run，必须显式给 ckpt 与固定 eval 集）：
  python dev/probe_crossmodal_cca.py --ckpt CKPT --eval-pt EVAL.pt \
      --output out.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.cca import (  # noqa: E402
    fit_cca_rows as _cca_fit,
    orthogonal_procrustes,
    projections as _cca_projections,
    rotation_defect as _rotation_defect,
    row_canonical_corr as _canonical_corr,
    spectrum_summary as _spectrum_summary,
)
from dev.common.ckpt import build_model, load_blob  # noqa: E402
from dev.common.information_probe import (  # noqa: E402
    standardize_apply,
    standardize_fit,
)
from dev.common.retrieval_geometry import (  # noqa: E402
    cosine_scores,
    deterministic_split,
    energy_diagnostics,
    pairing_permutation_null,
    retrieval_metrics,
)
from model.encoder import masked_token_mean  # noqa: E402

_TINY = 1e-12


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_record(path: Path) -> dict:
    p = Path(path)
    return {
        "path": str(p),
        "sha256": _sha256(p) if p.is_file() else None,
        "bytes": int(p.stat().st_size) if p.is_file() else None,
    }


def _load_eval(path: str, skip: int, limit: int):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    images = blob["images"]
    text_ids = blob["text_ids"]
    captions = list(blob.get("captions") or [])
    meta = dict(blob.get("meta") or {})
    n = int(images.size(0))
    if skip < 0 or skip >= n:
        raise SystemExit(f"--skip={skip} 超出 eval 行数 {n}")
    stop = n if limit <= 0 else min(n, skip + int(limit))
    images = images[skip:stop]
    text_ids = text_ids[skip:stop]
    captions = captions[skip:stop]
    return images, text_ids, captions, meta, skip, stop


def _pool_features(model, images, text_ids, pad_id, batch_size, device, pool):
    """返回 image/text 池化特征、valid 统计与有限性检查。"""
    pools_i, pools_t, lens_t = [], [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, int(images.size(0)), int(batch_size)):
            img = images[start:start + batch_size].float().to(device) / 255.0
            ids = text_ids[start:start + batch_size].long().to(device)
            z_i, v_i = model.image_online(img)
            z_t, v_t = model.text_online(ids, pad_id=pad_id)
            if pool == "mean":
                p_i = masked_token_mean(z_i.float(), v_i)
                p_t = masked_token_mean(z_t.float(), v_t)
            else:
                raise ValueError(f"unsupported pool: {pool}")
            if not torch.isfinite(p_i).all() or not torch.isfinite(p_t).all():
                raise FloatingPointError("池化特征出现非有限值")
            pools_i.append(p_i.detach().float().cpu())
            pools_t.append(p_t.detach().float().cpu())
            lens_t.append(v_t.sum(dim=1).detach().cpu())
    p_i = torch.cat(pools_i, dim=0)
    p_t = torch.cat(pools_t, dim=0)
    return (
        p_i,
        p_t,
        torch.cat(lens_t, dim=0),
        p_i.double().norm(dim=1),
        p_t.double().norm(dim=1),
    )


def _unique_rows(images, text_ids):
    """固定 eval 集的重复行审计；重复本身不改变谱，但会影响有效样本数。"""
    img_hashes = [
        hashlib.sha1(images[i].contiguous().numpy().tobytes()).hexdigest()
        for i in range(int(images.size(0)))
    ]
    txt_hashes = [
        hashlib.sha1(text_ids[i].contiguous().numpy().tobytes()).hexdigest()
        for i in range(int(text_ids.size(0)))
    ]
    return {
        "unique_images": len(set(img_hashes)),
        "unique_texts": len(set(txt_hashes)),
        "unique_pairs": len(set(zip(img_hashes, txt_hashes))),
        "n": int(images.size(0)),
    }


def _r2(pred, target):
    pred = pred.double()
    target = target.double()
    sse = (pred - target).square().sum()
    sst = target.square().sum().clamp_min(_TINY)
    return float(1.0 - sse / sst)


def _residual(pred, target):
    pred = pred.double()
    target = target.double()
    return float((pred - target).square().sum() / target.square().sum().clamp_min(_TINY))


def _retrieval(pred, target):
    return retrieval_metrics(pred.double() @ target.double().t())


def _pearson(x, y):
    """描述性 Pearson 相关；只用于检查 canonical variate 是否被长度/能量主导。"""
    x = x.double() - x.double().mean()
    y = y.double() - y.double().mean()
    den = x.square().sum().sqrt() * y.square().sum().sqrt()
    return float((x * y).sum() / den.clamp_min(_TINY))


def _procrustes_fit(x, y, rank):
    """行级截断正交 Procrustes：先算 Cxy=X^T Y，再复用 common 原语。"""
    return orthogonal_procrustes(x.double().t() @ y.double(), rank)


def _pairing_null(pred, target, permutations, seed):
    """固定映射的配对置换 null：只置换 test target 行。"""
    gen = torch.Generator().manual_seed(int(seed))
    rows = []
    n = int(target.size(0))
    for _ in range(int(permutations)):
        perm = torch.randperm(n, generator=gen)
        rows.append(retrieval_metrics(pred.double() @ target[perm].double().t()))
    top1 = torch.tensor([r["mean_top1"] for r in rows])
    mrr = torch.tensor([r["mean_mrr"] for r in rows])
    return {
        "permutations": int(permutations),
        "top1_mean": float(top1.mean()),
        "top1_p95": float(torch.quantile(top1, 0.95)),
        "mrr_mean": float(mrr.mean()),
        "mrr_p95": float(torch.quantile(mrr, 0.95)),
    }


def _parse_ints(text):
    return [int(v) for v in str(text).split(",") if v.strip()]


def _parse_floats(text):
    return [float(v) for v in str(text).split(",") if v.strip()]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--eval-pt", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="0=使用 skip 之后的全部行")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--pool", choices=["mean"], default="mean")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--train-frac", type=float, default=0.6)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--ridge-lambdas", default="0.001,0.01,0.1,1,10,100,1000")
    p.add_argument("--cca-ridges", default="0.001,0.01,0.1,1,10")
    p.add_argument("--cca-modes", type=int, default=32)
    p.add_argument("--cca-permutations", type=int, default=50)
    p.add_argument("--map-permutations", type=int, default=200)
    p.add_argument("--procrustes-ranks", default="1,2,4,8,16,32,64,128,256,512")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    ckpt_path = Path(args.ckpt)
    eval_path = Path(args.eval_pt)
    if not ckpt_path.is_file() or not eval_path.is_file():
        raise SystemExit("--ckpt / --eval-pt 必须是存在的文件（不提供 run 默认值）")
    # 先记录 provenance：训练/清理进程可能在本次运行期间删除 ckpt。
    ckpt_record = _file_record(ckpt_path)
    eval_record = _file_record(eval_path)

    images, text_ids, _captions, eval_meta, skip, stop = _load_eval(
        str(eval_path), args.skip, args.limit)
    blob = load_blob(str(ckpt_path))
    cfg, tok, model = build_model(blob, device, strict=False, eval_mode=True)
    if tok is None:
        raise SystemExit("checkpoint 缺少 tokenizer_meta")
    pad_id = int(tok.pad_id)

    x, y, text_lens, image_norms, text_norms = _pool_features(
        model, images, text_ids, pad_id, args.batch_size, device, args.pool)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    n = int(x.size(0))
    train, val, test = deterministic_split(
        n, seed=args.seed, train_frac=args.train_frac, val_frac=args.val_frac)
    split = {
        "seed": int(args.seed),
        "train": int(train.numel()),
        "val": int(val.numel()),
        "test": int(test.numel()),
        "train_frac": float(args.train_frac),
        "val_frac": float(args.val_frac),
    }

    xs = standardize_fit(x[train])
    ys = standardize_fit(y[train])
    x_std = standardize_apply(x, xs)
    y_std = standardize_apply(y, ys)
    xtr, xva, xte = x_std[train], x_std[val], x_std[test]
    ytr, yva, yte = y_std[train], y_std[val], y_std[test]

    rows = {
        "n": n,
        "skip": int(skip),
        "stop": int(stop),
        "unique": _unique_rows(images, text_ids),
        "text_valid_len": {
            "mean": float(text_lens.double().mean()),
            "min": int(text_lens.min()),
            "max": int(text_lens.max()),
        },
        "image_energy": energy_diagnostics(x),
        "text_energy": energy_diagnostics(y),
        "image_dim": int(x.size(1)),
        "text_dim": int(y.size(1)),
    }

    # —— 1) CCA 谱与谱隙 ——
    modes = min(int(args.cca_modes), int(xtr.size(0)) - 1, int(xtr.size(1)), int(ytr.size(1)))
    cca_grid = []
    best = None
    for ridge in _parse_floats(args.cca_ridges):
        m = _cca_fit(xtr, ytr, ridge)
        px, py = _cca_projections(m, modes)
        rho_val = _canonical_corr(xva, yva, px, py)
        score = float(rho_val.mean())
        row = {
            "ridge": float(ridge),
            "val_mean_corr": score,
            "val_corr_top8": [float(v) for v in rho_val[:8]],
            "train_rho_top8": [float(v) for v in m["s"][:8]],
        }
        cca_grid.append(row)
        if best is None or score > best["score"]:
            best = {"score": score, "ridge": float(ridge), "model": m}
    m = best["model"]
    px, py = _cca_projections(m, modes)
    rho_train = m["s"].double().clamp(0.0, 1.0)
    rho_val = _canonical_corr(xva, yva, px, py)
    rho_test = _canonical_corr(xte, yte, px, py)

    # 置换 null：打乱 train 配对后重新拟合白化/CCA，再在未打乱的 val/test 上取相关。
    gen = torch.Generator().manual_seed(int(args.seed) + 991)
    null_spectra, null_val, null_test = [], [], []
    for _ in range(int(args.cca_permutations)):
        perm = torch.randperm(int(xtr.size(0)), generator=gen)
        mn = _cca_fit(xtr[perm], ytr, best["ridge"])
        pxn, pyn = _cca_projections(mn, modes)
        null_spectra.append(mn["s"].double().clamp(0.0, 1.0)[:modes])
        null_val.append(_canonical_corr(xva, yva, pxn, pyn))
        null_test.append(_canonical_corr(xte, yte, pxn, pyn))
    if null_spectra:
        ns = torch.stack(null_spectra)
        nv = torch.stack(null_val)
        nt = torch.stack(null_test)
        null_summary = {
            "permutations": int(args.cca_permutations),
            "spectrum_mean_top8": [float(v) for v in ns.mean(dim=0)[:8]],
            "spectrum_p95_top8": [float(v) for v in torch.quantile(ns, 0.95, dim=0)[:8]],
            "val_mean_corr": float(nv.mean()),
            "val_mean_corr_p95": float(torch.quantile(nv.mean(dim=1), 0.95)),
            "test_mean_corr": float(nt.mean()),
            "test_mean_corr_p95": float(torch.quantile(nt.mean(dim=1), 0.95)),
        }
        val_p95 = torch.quantile(nv, 0.95, dim=0)
        dim_above = int((rho_val > val_p95).sum().item())
    else:
        null_summary = None
        dim_above = None

    # canonical variate 的长度/能量诊断：全行描述性相关，只用于识别共模 nuisance。
    img_cv = x_std.double() @ px
    txt_cv = y_std.double() @ py
    nuisance = []
    for i in range(min(4, int(modes))):
        nuisance.append({
            "mode": int(i),
            "img_text_corr_all": _pearson(img_cv[:, i], txt_cv[:, i]),
            "img_cv_vs_text_len": _pearson(img_cv[:, i], text_lens),
            "txt_cv_vs_text_len": _pearson(txt_cv[:, i], text_lens),
            "img_cv_vs_image_norm": _pearson(img_cv[:, i], image_norms),
            "txt_cv_vs_text_norm": _pearson(txt_cv[:, i], text_norms),
        })

    cca = {
        "selected_ridge": best["ridge"],
        "grid": cca_grid,
        "modes": int(modes),
        "train_rho": [float(v) for v in rho_train[:modes]],
        "val_rho": [float(v) for v in rho_val],
        "test_rho": [float(v) for v in rho_test],
        "train_spectrum": _spectrum_summary(rho_train, (1, 2, 4, 8, 16, 32)),
        "cross_cov_singular": _spectrum_summary(
            torch.linalg.svdvals(m["cxy"].double()), (1, 2, 4, 8, 16, 32)),
        "null": null_summary,
        "nuisance": nuisance,
        "val_dims_above_null_p95": dim_above,
        "rank_cap_train": int(min(xtr.size(0) - 1, xtr.size(1), ytr.size(1))),
    }

    # —— 2) direct cosine ——
    raw_scores = cosine_scores(x[test], y[test])
    center_x = x[train].mean(dim=0, keepdim=True)
    center_y = y[train].mean(dim=0, keepdim=True)
    centered_scores = cosine_scores(x[test] - center_x, y[test] - center_y)
    direct = {
        "raw": retrieval_metrics(raw_scores),
        "train_mean_centered": retrieval_metrics(centered_scores),
        "raw_pairing_null": pairing_permutation_null(
            raw_scores, permutations=args.map_permutations, seed=args.seed + 1),
        "centered_pairing_null": pairing_permutation_null(
            centered_scores, permutations=args.map_permutations, seed=args.seed + 2),
    }

    # —— 3) ridge（双向） ——
    from dev.common.information_probe import LinearRidgeProbe

    def _ridge_direction(src_tr, tgt_tr, src_va, tgt_va, src_te, tgt_te):
        probe = LinearRidgeProbe(src_tr, tgt_tr)
        best_r, grid = probe.fit_select(
            src_va, tgt_va, lambdas=_parse_floats(args.ridge_lambdas))
        pred = probe.predict(src_te, best_r)
        tgt_te_std = standardize_apply(tgt_te, probe.y_stats)
        w = best_r["coef"].double()
        return {
            "selected_lambda": float(best_r["lambda"]),
            "grid": grid,
            "test": {
                "r2_standardized": _r2(pred, tgt_te_std),
                "residual_ratio": _residual(pred, tgt_te_std),
                "retrieval": _retrieval(pred, tgt_te_std),
                "pred_cos_mean": float(
                    (torch.nn.functional.normalize(pred.double(), dim=1)
                     * torch.nn.functional.normalize(tgt_te_std.double(), dim=1)
                     ).sum(dim=1).mean()),
                "pairing_null": _pairing_null(
                    pred, tgt_te_std, args.map_permutations, args.seed + 3),
            },
            "map": {
                "coef_shape": list(w.shape),
                "rotation_defect": _rotation_defect(w),
                "singular_values_top": [
                    float(v) for v in torch.linalg.svdvals(w)[:8]],
                "condition_number": float(
                    torch.linalg.cond(w)) if w.numel() else None,
            },
        }

    ridge = {
        "i2t": _ridge_direction(xtr, ytr, xva, yva, xte, yte),
        "t2i": _ridge_direction(ytr, xtr, yva, xva, yte, xte),
    }

    # —— 4) 截断正交 Procrustes（双向） ——
    def _procrustes_direction(src_tr, tgt_tr, src_va, tgt_va, src_te, tgt_te):
        grid = []
        best_r = None
        for rank in _parse_ints(args.procrustes_ranks):
            if rank > int(min(src_tr.size(0) - 1, src_tr.size(1), tgt_tr.size(1))):
                continue
            w, used, sv = _procrustes_fit(src_tr, tgt_tr, rank)
            pred_va = src_va.double() @ w
            pred_te = src_te.double() @ w
            row = {
                "rank": int(used),
                "val_r2": _r2(pred_va, tgt_va),
                "val_retrieval_mrr": retrieval_metrics(
                    pred_va @ tgt_va.double().t())["mean_mrr"],
            }
            grid.append(row)
            if best_r is None or row["val_r2"] > best_r["val_r2"]:
                best_r = {**row, "w": w}
        if best_r is None:
            return {"valid": False, "reason": "NO_RANK"}
        w = best_r["w"]
        pred_te = src_te.double() @ w
        # 全维 Procrustes 作为“只允许一个旋转”的参照。
        full_rank = int(min(src_tr.size(0) - 1, src_tr.size(1), tgt_tr.size(1)))
        w_full, used_full, _ = _procrustes_fit(src_tr, tgt_tr, full_rank)
        pred_full = src_te.double() @ w_full
        return {
            "valid": True,
            "selected_rank": int(best_r["rank"]),
            "grid": grid,
            "test": {
                "r2_standardized": _r2(pred_te, tgt_te),
                "residual_ratio": _residual(pred_te, tgt_te),
                "retrieval": _retrieval(pred_te, tgt_te),
                "pairing_null": _pairing_null(
                    pred_te, tgt_te, args.map_permutations, args.seed + 4),
            },
            "map": {
                "orthogonality_defect": _rotation_defect(w),
                "singular_values_top": [
                    float(v) for v in torch.linalg.svdvals(w.double())[:8]],
            },
            "full_rank": {
                "rank": int(used_full),
                "test_r2_standardized": _r2(pred_full, tgt_te),
                "test_residual_ratio": _residual(pred_full, tgt_te),
                "test_retrieval": _retrieval(pred_full, tgt_te),
                "orthogonality_defect": _rotation_defect(w_full),
            },
        }

    procrustes = {
        "i2t": _procrustes_direction(xtr, ytr, xva, yva, xte, yte),
        "t2i": _procrustes_direction(ytr, xtr, yva, xva, yte, xte),
    }

    import dev.common.ckpt as ckpt_mod
    import dev.common.information_probe as info_mod
    import dev.common.retrieval_geometry as geom_mod
    import model as model_pkg
    import model.config as model_cfg_mod
    import model.encoder as model_enc_mod
    import model.jepa as model_jepa_mod

    code_files = [
        Path(__file__).resolve(),
        Path(model_pkg.__file__).resolve(),
        Path(model_jepa_mod.__file__).resolve(),
        Path(model_enc_mod.__file__).resolve(),
        Path(model_cfg_mod.__file__).resolve(),
        Path(ckpt_mod.__file__).resolve(),
        Path(info_mod.__file__).resolve(),
        Path(geom_mod.__file__).resolve(),
    ]
    payload = {
        "meta": {
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "host": platform.node(),
            "device": str(device),
            "torch": torch.__version__,
            "cwd": os.getcwd(),
            "python": sys.version.split()[0],
            "ckpt": {**ckpt_record, "step": blob.get("step")},
            "eval_pt": {**eval_record, "meta": eval_meta},
            "cfg": {
                "dim": int(cfg.dim),
                "hidden_dim": int(cfg.hidden_dim),
                "image_size": int(cfg.image_size),
                "text_max_len": int(cfg.text_max_len),
                "share_trunk": bool(cfg.share_trunk),
                "image_frontend": str(cfg.image_frontend),
                "text_frontend": str(cfg.text_frontend),
            },
            "code": [_file_record(f) for f in code_files if f.is_file()],
        },
        "rows": rows,
        "split": split,
        "cca": cca,
        "direct": direct,
        "ridge": ridge,
        "procrustes": procrustes,
        "boundary": (
            "masked-mean 只读摘要；线性有限样本诊断；n_train<=d 时谱秩亏；"
            "CCA 相关需与置换 null 同读；检索不等于语义对齐或 decoder 使用。"
        ),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "ckpt": str(ckpt_path),
        "n": n,
        "split": [split["train"], split["val"], split["test"]],
        "cca_ridge": best["ridge"],
        "cca_train_rho_top8": cca["train_rho"][:8],
        "cca_val_rho_top8": cca["val_rho"][:8],
        "cca_val_above_null": dim_above,
        "cca_null_val_mean_p95": (
            null_summary["val_mean_corr_p95"] if null_summary else None),
        "direct_raw_top1": direct["raw"]["mean_top1"],
        "direct_centered_top1": direct["train_mean_centered"]["mean_top1"],
        "direct_raw_mrr": direct["raw"]["mean_mrr"],
        "ridge_i2t": {
            "lambda": ridge["i2t"]["selected_lambda"],
            "r2": ridge["i2t"]["test"]["r2_standardized"],
            "top1": ridge["i2t"]["test"]["retrieval"]["mean_top1"],
            "mrr": ridge["i2t"]["test"]["retrieval"]["mean_mrr"],
            "defect": ridge["i2t"]["map"]["rotation_defect"],
        },
        "proc_i2t": {
            "rank": procrustes["i2t"].get("selected_rank"),
            "r2": procrustes["i2t"]["test"]["r2_standardized"],
            "top1": procrustes["i2t"]["test"]["retrieval"]["mean_top1"],
            "mrr": procrustes["i2t"]["test"]["retrieval"]["mean_mrr"],
            "full_r2": procrustes["i2t"]["full_rank"]["test_r2_standardized"],
            "full_top1": procrustes["i2t"]["full_rank"]["test_retrieval"]["mean_top1"],
        },
        "output": str(out),
        "elapsed_sec": payload["elapsed_sec"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
