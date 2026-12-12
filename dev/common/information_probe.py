"""Frozen-representation information probes with strict split isolation.

The routines here fit *probe parameters only*: encoder tokens and teacher
targets are fixed.  Means/scales and kernel ridge maps are fitted on train;
hyperparameters are selected on validation; holdout is evaluated afterwards.
Permutation nulls permute train+val target pairing and repeat validation
selection, while holdout inputs/targets remain truly paired.

A high in-sample fit is not evidence of generalizable information, especially
when N is smaller than the probe's effective capacity.  Compare real fits with
the permutation null and holdout retrieval before drawing conclusions.
"""

from __future__ import annotations

import torch

from dev.common.retrieval_geometry import retrieval_metrics


def masked_token_summaries(tokens, valid, kinds=("mean", "std", "max")):
    """Batched training-free token readouts; padded positions never contribute.

    Returns a dict ``kind -> [B, d]``.  ``last_valid`` is also supported for
    right-padded text rows.  These summaries are lossy by construction; a
    failure here does not rule out token-local information.
    """
    x = tokens.double()
    mask = valid.to(dtype=torch.bool)
    if x.ndim != 3 or mask.shape != x.shape[:2]:
        raise ValueError(f"tokens/valid shape mismatch: {x.shape} vs {mask.shape}")
    count = mask.sum(dim=1).clamp_min(1)
    w = mask.unsqueeze(-1).to(x.dtype)
    mean = (x * w).sum(dim=1) / count.unsqueeze(-1)
    out = {}
    for kind in kinds:
        if kind == "meanstd":
            continue
        if kind == "mean":
            value = mean
        elif kind == "std":
            var = ((x - mean[:, None]) ** 2 * w).sum(dim=1) / count.unsqueeze(-1)
            value = (var + 1e-6).sqrt()
        elif kind == "max":
            value = x.masked_fill(~mask.unsqueeze(-1), float("-inf")).amax(dim=1)
            # Fully empty rows have no valid maximum; use zero rather than -inf.
            value = torch.where(mask.any(dim=1).unsqueeze(-1), value, torch.zeros_like(value))
        elif kind == "last_valid":
            idx = (mask.long().cumsum(dim=1) * mask.long()).argmax(dim=1)
            value = x[torch.arange(x.size(0)), idx]
        else:
            raise ValueError(f"unknown token summary: {kind}")
        out[kind] = value.float()
    if "meanstd" in kinds:
        out["meanstd"] = torch.cat([out["mean"], out["std"]], dim=1)
    return out


def standardize_fit(x, floor=1e-6):
    x = x.double()
    mean = x.mean(dim=0)
    std = x.std(dim=0, unbiased=False).clamp_min(floor)
    return {"mean": mean, "std": std}


def standardize_apply(x, stats):
    return (x.double() - stats["mean"]) / stats["std"]


def centered_r2(pred, target):
    """R² after removing each split's true/predicted sample means.

    This is a descriptive sample-residual score.  Split means are used only
    for metric centering, never for fitting a mapping.
    """
    pred = pred.double()
    target = target.double()
    pc = pred - pred.mean(dim=0, keepdim=True)
    tc = target - target.mean(dim=0, keepdim=True)
    sse = (tc - pc).square().sum()
    sst = tc.square().sum().clamp_min(1e-12)
    return float(1.0 - sse / sst)


def r2_score(pred, target):
    pred = pred.double()
    target = target.double()
    sse = (pred - target).square().sum()
    sst = target.square().sum().clamp_min(1e-12)
    return float(1.0 - sse / sst)


def _pairwise_sq(x, y):
    x = x.double()
    y = y.double()
    return (
        x.square().sum(dim=1)[:, None]
        + y.square().sum(dim=1)[None, :]
        - 2.0 * x @ y.t()
    ).clamp_min(0.0)


def evaluate_predictions(pred_raw, target_raw, *, center, include_records=False):
    """Common-coordinate raw/centered retrieval for real and null probes.

    ``center`` is the *original* training target mean, also used for permuted
    and subset probes.  No evaluation-split mean or covariance is subtracted.
    """
    pred_raw = pred_raw.double().cpu()
    target_raw = target_raw.double().cpu()
    center = center.double().cpu()
    centered = retrieval_metrics(
        (pred_raw - center) @ (target_raw - center).t(),
        include_ranks=include_records)
    raw = retrieval_metrics(
        pred_raw @ target_raw.t(), include_ranks=include_records)
    return {
        "raw": raw,
        "train_mean_centered": centered,
        "r2_raw": r2_score(pred_raw, target_raw),
        "r2_split_centered": centered_r2(pred_raw, target_raw),
        "pred_mean_norm": float(pred_raw.mean(dim=0).norm()),
    }


def _selection_score(pred, y):
    # Hyperparameters optimize sample-residual R², not val retrieval top1.
    # Validation-split centering is metric-only; no mean is fitted for mapping.
    metrics = retrieval_metrics(pred @ y.t())
    return (
        centered_r2(pred, y),
        r2_score(pred, y),
        float(metrics["mean_mrr"]),
        float(metrics["mean_top1"]),
    )


class LinearRidgeProbe:
    """Linear ridge in teacher coordinates, with a primal/dual solve.

    For ``d > n`` the primal ``d x d`` system is replaced by the equivalent
    ``n x n`` dual system.  This is essential for flattened token sequences:
    image features can have ~65k dimensions while only 307 rows are available.
    The two forms use the same standardized X/Y and ridge penalty.
    """

    def __init__(self, x_train, y_train, *, device=None):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.x_stats = standardize_fit(x_train)
        self.y_stats = standardize_fit(y_train)
        self.x = standardize_apply(x_train, self.x_stats).double().to(self.device)
        self.y = standardize_apply(y_train, self.y_stats).double().to(self.device)
        self.n = int(self.x.size(0))
        self.d = int(self.x.size(1))

    def fit_select(self, x_val, y_val, *, lambdas, **_kwargs):
        xv = standardize_apply(x_val, self.x_stats).to(self.device)
        yv = standardize_apply(y_val, self.y_stats).to(self.device)
        dual = self.d > self.n
        if dual:
            gram = self.x @ self.x.t()
            gram = 0.5 * (gram + gram.t())
            eigvals, eigvecs = torch.linalg.eigh(gram)
            uy = eigvecs.t() @ self.y
            kv = xv @ self.x.t()
        else:
            xtx = self.x.t() @ self.x
            xty = self.x.t() @ self.y
        best = None
        rows = []
        for lam in lambdas:
            if dual:
                alpha = eigvecs @ (uy / (eigvals.clamp_min(0) + float(lam)).unsqueeze(1))
                pred = kv @ alpha
                model = {"alpha": alpha, "dual": True}
            else:
                coef = torch.linalg.solve(
                    xtx + float(lam) * torch.eye(
                        xtx.size(0), dtype=xtx.dtype, device=self.device), xty)
                pred = xv @ coef
                model = {"coef": coef, "dual": False}
            score = _selection_score(pred, yv)
            row = {"lambda": float(lam), "val_centered_r2": score[0],
                   "solve": "dual_n" if dual else "primal_d"}
            rows.append(row)
            if best is None or score > best["score"]:
                best = {"score": score, "lambda": float(lam), **model}
        return best, rows

    def predict(self, x, model):
        x_s = standardize_apply(x, self.x_stats).to(self.device)
        if model.get("dual"):
            pred = (x_s @ self.x.t()) @ model["alpha"]
        else:
            pred = x_s @ model["coef"]
        return pred.cpu()

    def evaluate(self, x, y, model, *, include_records=False, center=None):
        pred_std = self.predict(x, model)
        y_std = standardize_apply(y, self.y_stats)
        pred_raw = pred_std * self.y_stats["std"] + self.y_stats["mean"]
        metrics = evaluate_predictions(
            pred_raw, y,
            center=self.y_stats["mean"] if center is None else center,
            include_records=include_records,
        )
        metrics["r2_model_standardized"] = r2_score(pred_std, y_std)
        metrics["pred_std_mean_norm"] = float(pred_std.mean(dim=0).norm())
        return metrics


class RBFKernelProbe:
    """RBF ridge with one eigendecomposition per gamma and shared null fits."""

    def __init__(self, x_train, y_train, *, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.x_stats = standardize_fit(x_train)
        self.y_stats = standardize_fit(y_train)
        self.x = standardize_apply(x_train, self.x_stats).to(self.device)
        self.y = standardize_apply(y_train, self.y_stats).to(self.device)
        self.n = int(self.x.size(0))
        dist = _pairwise_sq(self.x, self.x)
        positive = dist[dist > 0]
        if positive.numel() == 0:
            # Constant or duplicate-only features have no positive pairwise
            # distance.  A finite scale keeps gamma well-defined; the kernel
            # is then selected by ridge rather than becoming NaN.
            self.distance_scale = 1.0
        else:
            self.distance_scale = float(positive.median().clamp_min(1e-12))
        self.y_mean = self.y_stats["mean"].to(self.device)
        self.y_std = self.y_stats["std"].to(self.device)

    def _kernels(self, x_eval, gamma):
        x_eval = standardize_apply(x_eval, self.x_stats).to(self.device)
        train_dist = _pairwise_sq(self.x, self.x)
        eval_dist = _pairwise_sq(x_eval, self.x)
        return (
            torch.exp(-float(gamma) * train_dist),
            torch.exp(-float(gamma) * eval_dist),
        )

    def fit_select(
        self,
        x_val,
        y_val,
        *,
        lambdas,
        gamma_factors,
        y_train_override=None,
        y_val_override=None,
    ):
        """Select gamma/lambda on val; return model and all validation rows.

        ``y_*_override`` are raw target tensors for permutation nulls.  When
        provided, they replace the corresponding standardized targets while
        preserving the original train target mean/std?  No: nulls should use
        their own permuted-train mean/std, so caller passes already standardized
        tensors through the dedicated null path instead.
        """
        if y_train_override is not None or y_val_override is not None:
            raise ValueError("use fit_select_standardized for permutation targets")
        return self.fit_select_standardized(
            x_val, standardize_apply(y_val, self.y_stats),
            lambdas=lambdas, gamma_factors=gamma_factors,
        )

    def fit_select_standardized(
        self, x_val, y_val_std, *, lambdas, gamma_factors, y_train_std=None,
    ):
        y_train = self.y if y_train_std is None else y_train_std.double().to(self.device)
        y_val = y_val_std.double().to(self.device)
        x_val_s = standardize_apply(x_val, self.x_stats).to(self.device)
        rows = []
        best = None
        for factor in gamma_factors:
            gamma = float(factor) / self.distance_scale
            k_train = torch.exp(-gamma * _pairwise_sq(self.x, self.x))
            k_val = torch.exp(-gamma * _pairwise_sq(x_val_s, self.x))
            k_train = 0.5 * (k_train + k_train.t())
            # Numerical floor only; lambda remains the selected ridge penalty.
            k_train = k_train + 1e-8 * torch.eye(
                self.n, dtype=k_train.dtype, device=k_train.device)
            eigvals, eigvecs = torch.linalg.eigh(k_train)
            eigvals = eigvals.clamp_min(0)
            uy = eigvecs.t() @ y_train
            for lam in lambdas:
                alpha = eigvecs @ (uy / (eigvals + float(lam)).unsqueeze(1))
                pred_val = k_val @ alpha
                score = _selection_score(pred_val, y_val)
                row = {
                    "gamma_factor": float(factor),
                    "gamma": gamma,
                    "lambda": float(lam),
                    "val_mean_mrr": score[0],
                    "val_mean_top1": score[1],
                }
                rows.append(row)
                if best is None or score > best["score"]:
                    best = {
                        "score": score,
                        "gamma_factor": float(factor),
                        "gamma": gamma,
                        "lambda": float(lam),
                        "alpha": alpha,
                        "val_mean_mrr": score[0],
                        "val_mean_top1": score[1],
                    }
        if best is None:
            raise ValueError("empty kernel hyperparameter grid")
        return best, rows

    def predict(self, x, model):
        x_s = standardize_apply(x, self.x_stats).to(self.device)
        k = torch.exp(-float(model["gamma"]) * _pairwise_sq(x_s, self.x))
        return (k @ model["alpha"]).cpu()

    def evaluate(self, x, y, model, *, include_records=False, center=None):
        pred_std = self.predict(x, model)
        y_std = standardize_apply(y, self.y_stats)
        pred_raw = pred_std * self.y_stats["std"].cpu() + self.y_stats["mean"].cpu()
        metrics = evaluate_predictions(
            pred_raw, y,
            center=self.y_stats["mean"].cpu() if center is None else center,
            include_records=include_records,
        )
        metrics["r2_model_standardized"] = r2_score(pred_std, y_std)
        metrics["pred_std_mean_norm"] = float(pred_std.mean(dim=0).norm())
        return metrics


def kernel_report(
    x_train, y_train, x_val, y_val, x_test, y_test,
    *, lambdas, gamma_factors, null_targets=None, learning_sizes=(),
    probe_kind="rbf",
):
    """Fit/evaluate one source->target direction with optional null targets.

    ``null_targets`` is a list of ``(y_train_null, y_val_null)`` already
    permuted by the caller.  Each null gets its own target standardization to
    avoid leakage from the original pairing.  Holdout always uses the true
    ``y_test``.
    """
    probe_cls = LinearRidgeProbe if probe_kind == "linear" else RBFKernelProbe
    probe = probe_cls(x_train, y_train)
    best, grid = probe.fit_select(
        x_val, y_val, lambdas=lambdas, gamma_factors=gamma_factors)
    train_metrics = probe.evaluate(x_train, y_train, best)
    val_metrics = probe.evaluate(x_val, y_val, best)
    test_metrics = probe.evaluate(x_test, y_test, best, include_records=True)

    original_center = probe.y_stats["mean"].cpu()
    null_rows = []
    for seed, (ytr_null, yva_null) in enumerate(null_targets):
        null_probe = probe_cls(x_train, ytr_null, device=probe.device)
        if probe_kind == "linear":
            null_best, _ = null_probe.fit_select(
                x_val, yva_null, lambdas=lambdas, gamma_factors=gamma_factors)
        else:
            ytr_s = standardize_apply(ytr_null, null_probe.y_stats)
            yva_s = standardize_apply(yva_null, null_probe.y_stats)
            null_best, _ = null_probe.fit_select_standardized(
                x_val, yva_s, lambdas=lambdas, gamma_factors=gamma_factors,
                y_train_std=ytr_s,
            )
        null_train = null_probe.evaluate(
            x_train, ytr_null, null_best, center=original_center)
        null_test = null_probe.evaluate(
            x_test, y_test, null_best, center=original_center)
        null_rows.append({
            "seed": int(seed),
            "selected": {k: v for k, v in null_best.items()
                         if k not in ("alpha", "coef", "score")},
            "train_mean_top1": null_train["train_mean_centered"]["mean_top1"],
            "train_mean_mrr": null_train["train_mean_centered"]["mean_mrr"],
            "train_r2": null_train["r2_model_standardized"],
            "holdout_mean_top1": null_test["train_mean_centered"]["mean_top1"],
            "holdout_mean_mrr": null_test["train_mean_centered"]["mean_mrr"],
            "holdout_r2": null_test["r2_raw"],
        })

    learning_curve = []
    n_train = int(x_train.size(0))
    if isinstance(learning_sizes, str):
        learning_sizes = [s for s in learning_sizes.split(",") if s.strip()]
    for size in sorted({int(s) for s in learning_sizes if 4 <= int(s) < n_train}):
        sub = probe_cls(x_train[:size], y_train[:size], device=probe.device)
        sub_best, _ = sub.fit_select(
            x_val, y_val, lambdas=lambdas, gamma_factors=gamma_factors)
        sub_test = sub.evaluate(x_test, y_test, sub_best, center=original_center)
        sub_train = sub.evaluate(x_train[:size], y_train[:size], sub_best,
                                 center=original_center)
        learning_curve.append({
            "n_train": size,
            "selected": {k: v for k, v in sub_best.items()
                         if k not in ("alpha", "coef", "score")},
            "train_mean_top1": sub_train["train_mean_centered"]["mean_top1"],
            "holdout_mean_top1": sub_test["train_mean_centered"]["mean_top1"],
            "holdout_mean_mrr": sub_test["train_mean_centered"]["mean_mrr"],
            "holdout_r2": sub_test["r2_raw"],
        })

    return {
        "kind": "linear_ridge" if probe_kind == "linear" else "rbf_kernel_ridge",
        "n_train": n_train,
        "distance_scale": getattr(probe, "distance_scale", None),
        "selected": {k: v for k, v in best.items()
                     if k not in ("alpha", "coef", "score")},
        "validation_grid": grid,
        "train": train_metrics,
        "val": val_metrics,
        "holdout": test_metrics,
        "null": null_rows,
        "learning_curve": learning_curve,
        "boundary": (
            "Probe-only RBF ridge on frozen rows; train/val/holdout isolated. "
            "Train fit measures memorization as well as information. Null targets "
            "are permuted in train+val and repeat validation selection; holdout "
            "uses true pairings. R² and retrieval are finite-sample diagnostics."
        ),
    }
