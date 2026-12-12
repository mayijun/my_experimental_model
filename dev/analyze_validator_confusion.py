#!/usr/bin/env python
"""量化“外部验证器”作为伪配对来源时的假正/假负与可用覆盖率。

输入是已导出的样本级特征与多 caption 画廊（均为只读），不训练、不加载权重。
对每种表示分别回答两个问题：

1. 若把验证器的 top-1 当作“正例”，它正确的概率是多少（precision）；
2. 若要求 precision 达到给定门槛，验证器能覆盖多少比例的 query（coverage）。

配对真值由 ``caption_gallery`` 的 ``image_row`` 给出：同一图像的 5 条 caption
互为真实正例，不同图像互为真实负例。该真值不依赖任何教师或学生表示。

用法（路径全部显式传入，无内置默认 run）::

  python dev/analyze_validator_confusion.py \
    --features FEATURES.npz --gallery GALLERY.npz \
    --bank-state BANK.json --output confusion.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# 需要达到的伪标签精度门槛；用于反查最大覆盖率。
PRECISION_TARGETS = (0.5, 0.8, 0.9, 0.95)


def _l2(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norm, 1e-6, None)


def _bank_from_state(state: dict, teacher_image: np.ndarray, teacher_text: np.ndarray):
    """复算 ``normalize(W t - mean(W queue))``，与 TeacherBank.encode 一致。"""
    weight = np.asarray(state["weight"], dtype=np.float32)
    qi = np.asarray(state["qi"], dtype=np.float32)
    qt = np.asarray(state["qt"], dtype=np.float32)
    qi = qi[: int(state.get("qi_size", qi.shape[0]))]
    qt = qt[: int(state.get("qt_size", qt.shape[0]))]
    if weight.shape[1] != teacher_image.shape[1]:
        raise SystemExit(
            f"bank 权重输入维 {weight.shape[1]} 与 teacher 维 {teacher_image.shape[1]} 不一致")
    wi, wt = weight, weight
    ci = (qi @ wi.T).mean(axis=0, keepdims=True)
    ct = (qt @ wt.T).mean(axis=0, keepdims=True)
    return (
        _l2(teacher_image.astype(np.float32) @ wi.T - ci),
        _l2(teacher_text.astype(np.float32) @ wt.T - ct),
    )


def _centered(image: np.ndarray, text: np.ndarray, fit_rows: np.ndarray):
    """用 fit 行均值中心化；中心只来自 fit，不读 query 自身。"""
    ci = image[fit_rows].mean(axis=0, keepdims=True)
    ct = text[fit_rows].mean(axis=0, keepdims=True)
    return _l2(image.astype(np.float32) - ci), _l2(text.astype(np.float32) - ct)


def _pair_scores(query: np.ndarray, key: np.ndarray) -> np.ndarray:
    return query.astype(np.float32) @ key.astype(np.float32).T


def _image_units(
    gallery_rows: np.ndarray,
    n_images: int,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """把 caption 行按图像分组；返回排序行号、稳定排序后的行索引与逐图下标。

    下标相对于“按行号稳定排序后”的 caption 特征，调用方须用同一 order 重排
    特征，避免分组与特征错位。
    """
    order = np.argsort(gallery_rows, kind="stable")
    rows = gallery_rows[order]
    bounds = np.searchsorted(rows, np.arange(n_images + 1))
    groups = [np.arange(bounds[i], bounds[i + 1]) for i in range(n_images)]
    return order, rows, groups


def _auc_buckets(scores: np.ndarray, correct: np.ndarray, bins: int = 20) -> list[dict]:
    """按 top-1 分数分桶报告 precision 与覆盖率。"""
    lo, hi = float(scores.min()), float(scores.max())
    edges = np.linspace(lo, hi, bins + 1)
    out = []
    for i in range(bins):
        upper = scores <= edges[i + 1]
        lower = scores > edges[i] if i > 0 else np.ones_like(scores, dtype=bool)
        mask = upper & lower
        n = int(mask.sum())
        out.append({
            "lo": float(edges[i]),
            "hi": float(edges[i + 1]),
            "n": n,
            "coverage": float(n / scores.size),
            "precision": float(correct[mask].mean()) if n else None,
        })
    return out


def _coverage_at_precision(
    scores: np.ndarray, correct: np.ndarray, targets=PRECISION_TARGETS
) -> dict:
    """从高阈值向低扫描，返回满足 precision 门槛时的最大 coverage。

    阈值取在每个已达 precision 门槛的前缀上；并列分数用 stable 排序，不
    假设分数唯一。未达到任何门槛时 coverage 记 0。
    """
    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    c = correct[order].astype(np.float64)
    cum = np.cumsum(c)
    n = np.arange(1, s.size + 1)
    prec = cum / n
    result = {}
    for target in targets:
        ok = prec >= target
        # 只在分数严格下降处允许切分，避免把并列样本拆到不同阈值两侧。
        boundary = np.ones(s.size, dtype=bool)
        boundary[:-1] = s[1:] < s[:-1]
        valid = ok & boundary
        coverage = float(n[valid].max() / s.size) if valid.any() else 0.0
        result[f"coverage_at_precision_{target}"] = coverage
    return result


def _evaluate_readout(
    name: str,
    image: np.ndarray,
    caption_text: np.ndarray,
    gallery_rows: np.ndarray,
    n_images: int,
    eval_rows: np.ndarray,
) -> dict:
    """对一种表示计算 caption-level / image-level / t2i 与置信度曲线。"""
    order, rows_sorted, groups = _image_units(gallery_rows, n_images)
    img = image[:n_images].astype(np.float32)
    ct = caption_text[order].astype(np.float32)

    # caption-level：query 图 → 全部 5*n 条 caption，命中同图任一即正确。
    sim_ic = img @ ct.T  # [n_img, 5*n]
    top1_cap = sim_ic.argmax(axis=1)
    correct_cap = rows_sorted[top1_cap] == np.arange(n_images)

    # image-level：每图取 5 条 caption 的最大相似度，top-1 必须唯一命中。
    unit = np.full((n_images, n_images), -np.inf, dtype=np.float32)
    for j, g in enumerate(groups):
        unit[:, j] = (img @ ct[g].T).max(axis=1)
    top1_img = unit.argmax(axis=1)
    correct_img = top1_img == np.arange(n_images)
    # 置信度用图单元 top1−top2 的差；不能排除对角线，否则错误 top1 恒为 0。
    top2 = np.sort(unit, axis=1)[:, -2]
    img_score = unit[np.arange(n_images), top1_img]
    img_margin = img_score - top2

    # t2i：每条 caption 为 query，候选为 n_images 个图单元。
    sim_ci = ct @ img.T
    t2i_top1 = sim_ci.argmax(axis=1)
    correct_t2i = t2i_top1 == rows_sorted

    # 双向一致性：i2t 的 top1 caption 反过来是否选中同一图。这是不需要真值的
    # 置信度，用于检验“互相选中”能否筛出可靠伪配对。
    mutual = t2i_top1[top1_cap] == np.arange(n_images)
    mutual_precision = float(correct_cap[mutual].mean()) if mutual.any() else None
    mutual_coverage = float(mutual.mean())

    # 同图文本取均值后的上界：模拟“文本侧完全不变”时图像能否唯一命中。
    centers = _l2(np.stack([ct[g].mean(axis=0) for g in groups]))
    ceiling_top1 = (img @ centers.T).argmax(axis=1)
    correct_ceiling = ceiling_top1 == np.arange(n_images)

    # 多正例一致性：同图 caption 两两相似 vs 跨图。
    same_pairs, diff_pairs = [], []
    for j, g in enumerate(groups):
        if g.size >= 2:
            sub = ct[g] @ ct[g].T
            iu = np.triu_indices(g.size, k=1)
            same_pairs.append(sub[iu])
        if j + 1 < len(groups):
            sub = ct[g] @ ct[groups[j + 1]].T
            diff_pairs.append(sub.ravel())
    same_mean = float(np.concatenate(same_pairs).mean()) if same_pairs else None
    diff_mean = float(np.concatenate(diff_pairs).mean()) if diff_pairs else None

    sel = eval_rows
    out = {
        "readout": name,
        "dim": int(image.shape[1]),
        "n_images": int(n_images),
        "caption_level_i2t_top1": float(correct_cap[sel].mean()),
        "caption_level_i2t_top1_all": float(correct_cap.mean()),
        "image_level_i2t_top1": float(correct_img[sel].mean()),
        "image_level_i2t_top1_all": float(correct_img.mean()),
        "t2i_top1": float(correct_t2i.mean()),
        "mutual_coverage": mutual_coverage,
        "mutual_precision": mutual_precision,
        "multipositive_ceiling_i2t_top1": float(correct_ceiling[sel].mean()),
        "caption_top1_precision": float(correct_cap[sel].mean()),
        "caption_top1_coverage": 1.0,
        "image_top1_precision": float(correct_img[sel].mean()),
        "image_top1_coverage": 1.0,
        "same_image_caption_cos": same_mean,
        "cross_image_caption_cos": diff_mean,
        "multipositive_gap": (
            None if same_mean is None or diff_mean is None else same_mean - diff_mean),
        "buckets_by_margin": _auc_buckets(img_margin[sel], correct_img[sel]),
        "buckets_by_unit_margin": _auc_buckets(img_margin[sel], correct_img[sel]),
        **_coverage_at_precision(img_margin[sel], correct_img[sel]),
    }
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", required=True, help="含 teacher_*/content_* 的 npz，行序与 eval 一致")
    p.add_argument("--gallery", required=True, help="caption_gallery.npz")
    p.add_argument("--bank-state", default=None, help="可选：weight/qi/qt 的 JSON")
    p.add_argument("--n-images", type=int, default=1014, help="前 n 行唯一图像")
    p.add_argument("--fit-rows", type=int, default=409, help="用于估计中心的前若干行（train+val）")
    p.add_argument("--eval-start", type=int, default=512, help="确认窗口起点（默认后 502 新图）")
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)

    feat = np.load(args.features)
    gal = np.load(args.gallery, allow_pickle=True)
    gallery_rows = np.asarray(gal["image_row"], dtype=np.int64)
    gallery_text = np.asarray(gal["text_final_mean"], dtype=np.float32)
    if "teacher_text" in gal.files and gal["teacher_text"].shape[1] != gallery_text.shape[1]:
        gallery_teacher_text = np.asarray(gal["teacher_text"], dtype=np.float32)
    else:
        gallery_teacher_text = None

    n_images = int(args.n_images)
    if gallery_rows.max() + 1 < n_images:
        raise SystemExit(f"gallery 只覆盖 {gallery_rows.max() + 1} 张图，少于 {n_images}")
    fit_rows = np.arange(min(int(args.fit_rows), n_images))
    eval_rows = np.arange(int(args.eval_start), n_images)
    if "teacher_image" not in feat.files:
        raise SystemExit("features 缺少 teacher_image")

    teacher_image = np.asarray(feat["teacher_image"], dtype=np.float32)
    teacher_text = np.asarray(feat["teacher_text"], dtype=np.float32)
    teacher_caption = gallery_teacher_text if gallery_teacher_text is not None else gallery_text
    if teacher_caption.shape[1] != teacher_text.shape[1]:
        raise SystemExit(
            f"gallery teacher 维 {teacher_caption.shape[1]} 与 features teacher 维 "
            f"{teacher_text.shape[1]} 不一致")

    readouts: list[dict] = []
    readouts.append(_evaluate_readout(
        "teacher_native", _l2(teacher_image), _l2(teacher_caption),
        gallery_rows, n_images, eval_rows))

    ci_n, ct_n = _centered(teacher_image, teacher_text, fit_rows)
    # gallery caption 用同一 fit 均值中心化，保持与 query 同协议。
    ct_g = _l2(teacher_caption - teacher_text[fit_rows].mean(axis=0, keepdims=True))
    readouts.append(_evaluate_readout(
        "teacher_centered", ci_n, ct_g, gallery_rows, n_images, eval_rows))

    if args.bank_state:
        state = json.loads(Path(args.bank_state).read_text(encoding="utf-8"))
        bi, _ = _bank_from_state(state, teacher_image, teacher_text)
        # gallery caption 走同一 W 与同一队列中心。
        weight = np.asarray(state["weight"], dtype=np.float32)
        qt = np.asarray(state["qt"], dtype=np.float32)[: int(state.get("qt_size", 256))]
        center_t = (qt @ weight.T).mean(axis=0, keepdims=True)
        bt_cap = _l2(gallery_teacher_text.astype(np.float32) @ weight.T - center_t)
        readouts.append(_evaluate_readout(
            "teacher_bank", bi, bt_cap, gallery_rows, n_images, eval_rows))

    if "image_final_mean" in feat.files and "text_final_mean" in gal.files:
        ci_c, _ = _centered(
            np.asarray(feat["image_final_mean"], dtype=np.float32),
            np.asarray(feat["text_final_mean"], dtype=np.float32),
            fit_rows)
        ct_c = _l2(
            np.asarray(gal["text_final_mean"], dtype=np.float32)
            - np.asarray(feat["text_final_mean"], dtype=np.float32)[fit_rows].mean(
                axis=0, keepdims=True))
        readouts.append(_evaluate_readout(
            "content_final", ci_c, ct_c, gallery_rows, n_images, eval_rows))

    report = {
        "kind": "validator_confusion",
        "features": args.features,
        "gallery": args.gallery,
        "bank_state": args.bank_state,
        "n_images": n_images,
        "fit_rows": int(fit_rows.size),
        "eval_rows": [int(eval_rows.min()), int(eval_rows.max())],
        "boundary": (
            "eval-only pseudo-label audit; ground truth is same-image caption grouping, "
            "not human-verified instance semantics; no training and no decoder"),
        "readouts": readouts,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        r["readout"]: {
            "image_level_i2t_top1_eval": round(r["image_level_i2t_top1"], 4),
            "caption_level_i2t_top1_eval": round(r["caption_level_i2t_top1"], 4),
            "t2i_top1": round(r["t2i_top1"], 4),
            "multipositive_gap": None if r["multipositive_gap"] is None
            else round(r["multipositive_gap"], 4),
            **{k: round(v, 4) for k, v in r.items() if k.startswith("coverage_at_precision_")},
        } for r in readouts
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
