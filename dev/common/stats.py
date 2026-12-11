"""共享统计/几何原语（dev 只读诊断复用）。

``covariance_spectrum`` 与原各脚本内联定义逐字一致，提取目的是消除跨文件
重复且行为不变。纯 torch 依赖，不 import model/training，便于在任何 dev
脚本中引用。新增 excitation/transmission 函数只做有限样本描述统计，不把
统计零集解释成训练收敛保证。
"""
import math

import torch


def covariance_spectrum(C, n, *, psd_rtol=1e-6):
    """总体 Gram ``C/n`` 的只读 PR/top1/rank99 与 PSD 数值审计。

    返回 ``pr_over_d``、``top1_energy``、``rank99``、最小特征值和负谱计数。
    PR 使用 Frobenius 平方，与训练 ``covariance_rank_diagnostics`` 同口径；
    rank99 使用 clamp 后的非负谱能量。零迹/非有限谱返回 valid=False，不把
    零迹时的 PR=0 当成健康。``n`` 可以是 EMA 的分数计数；调用方负责说明
    它不是独立样本数，也不据此声明有限样本秩界。
    """
    n_value = float(n)
    d = int(C.size(0))
    cov = C.detach().double() / max(n_value, 1.0)
    cov = 0.5 * (cov + cov.t())
    eigenvalues = torch.linalg.eigvalsh(cov)
    total = float(cov.diagonal().sum())
    frob_sq = float(cov.square().sum())
    finite = bool(torch.isfinite(eigenvalues).all())
    tiny = torch.finfo(cov.dtype).tiny
    if not finite or total <= tiny or frob_sq <= tiny:
        return {"valid": False, "d": d, "pr_over_d": None,
                "top1_energy": None, "rank99": None,
                "min_eigenvalue": None, "negative_eigenvalues": None,
                "psd_negative_count": None, "total_trace": total,
                "frobenius_sq": frob_sq}
    nonnegative = eigenvalues.clamp_min(0.0).flip(0)
    rank99 = int((nonnegative.cumsum(0) < 0.99 * total).sum().item() + 1)
    spectral_scale = max(float(eigenvalues.abs().max()), tiny)
    scale = max(1.0, spectral_scale)
    negative_count = int((eigenvalues < 0.0).sum().item())
    psd_negative_count = int((eigenvalues < -psd_rtol * scale).sum().item())
    negative_mass = float((-eigenvalues.clamp_max(0.0)).sum())
    return {
        "valid": True, "d": d,
        "pr_over_d": total * total / frob_sq / d,
        "top1_energy": float(nonnegative[0] / total),
        "rank99": min(rank99, d),
        "min_eigenvalue": float(eigenvalues[0]),
        "min_eigenvalue_over_spectral_scale": float(eigenvalues[0] / spectral_scale),
        "negative_eigenvalues": negative_count,
        "psd_negative_count_above_tolerance": psd_negative_count,
        "negative_mass_over_abs_spectral_mass": negative_mass / float(
            eigenvalues.abs().sum().clamp_min(tiny)),
        "psd_tolerance": psd_rtol * scale,
        "total_trace": total,
        "frobenius_sq": frob_sq,
    }


def excitation_score(rows, *, gamma=9.0, energy_floor=1e-12):
    """SADL-style normalized log-det excitation for an ``[N,d]`` matrix.

    The uncentered energy denominator retains a dominant common mean, unlike
    a centered-only effective-rank score.  ``N <= 1`` and zero/non-finite energy
    are INVALID, not healthy zero scores.  A nonzero constant matrix is valid
    and has score zero.
    """
    x = rows.detach().double()
    n, d = x.shape
    if n <= 1 or d < 1:
        return {"valid": False, "reason": "N_LE_1_OR_EMPTY", "n": n, "d": d}
    if not bool(torch.isfinite(x).all()):
        return {"valid": False, "reason": "NON_FINITE", "n": n, "d": d}
    mean = x.mean(dim=0)
    xc = x - mean
    cov = xc.t() @ xc / n
    energy = max(float(x.square().mean()), float(energy_floor))
    m = min(d, n - 1)
    if m < 1 or energy <= energy_floor:
        return {"valid": False, "reason": "ZERO_ENERGY", "n": n, "d": d}
    eigenvalues = torch.linalg.eigvalsh(0.5 * (cov + cov.t())).clamp_min(0.0)
    numerator = float(torch.log1p(gamma * eigenvalues / energy).sum())
    denominator = m * math.log1p(gamma * d / m)
    trace_c = float(cov.trace())
    return {
        "valid": True,
        "n": n,
        "d": d,
        "rank_cap": m,
        "score": numerator / denominator,
        "sample_energy_fraction": trace_c / (d * energy),
        "mean_norm_sq_over_energy": float(mean.square().mean()) / energy,
        "centered_trace_per_dim": trace_c / d,
        "uncentered_energy_per_dim": energy,
        "gamma": gamma,
    }


def representation_geometry(rows, *, gamma=9.0):
    """Excitation plus centered covariance spectrum for one sample unit."""
    x = rows.detach().double()
    exc = excitation_score(x, gamma=gamma)
    n, d = x.shape
    if n <= 1 or not exc.get("valid"):
        return exc
    xc = x - x.mean(dim=0)
    spectrum = covariance_spectrum(xc.t() @ xc, n)
    out = dict(exc)
    out.update({
        "participation_ratio": (
            spectrum["pr_over_d"] * d if spectrum.get("pr_over_d") is not None else None),
        "pr_over_rank_cap": (
            spectrum["pr_over_d"] * d / exc["rank_cap"]
            if spectrum.get("pr_over_d") is not None else None),
        "pr_over_d": spectrum["pr_over_d"],
        "top1_energy": spectrum["top1_energy"],
        "rank99": spectrum["rank99"],
        "min_eigenvalue": spectrum["min_eigenvalue"],
        "negative_eigenvalues": spectrum["negative_eigenvalues"],
    })
    return out


def _fit_whitening(x, ridge, ridge_eps):
    mean = x.mean(dim=0)
    xc = x - mean
    n_fit, d = x.shape
    energy = float(xc.square().mean())
    if energy <= 0.0:
        return None
    cov = xc.t() @ xc / n_fit
    a = cov + ridge * max(energy / d, ridge_eps) * torch.eye(
        d, dtype=x.dtype, device=x.device)
    ev, vec = torch.linalg.eigh(0.5 * (a + a.t()))
    ev = ev.clamp_min(torch.finfo(ev.dtype).tiny)
    w = (vec * ev.rsqrt().unsqueeze(0)) @ vec.t()
    return mean, xc @ w, w


def crossfit_transmission(h, z, *, folds=4, seed=1729, ridge=1e-2,
                          ridge_eps=1e-12, gamma=9.0, modes=8,
                          permutations=2):
    """Held-out correlations along CCA directions fitted on training folds.

    For each fold, means, ridge whitening and at most ``modes`` paired
    canonical directions are estimated on the other rows.  Those fixed
    directions are applied to held-out rows, and Pearson correlation of each
    pair is computed only within the held-out fold.  The normalized score is

      mean_j log(1 + gamma * r_j^2) / log(1 + gamma).

    Permuting held-out z rows gives a within-fold null.  This avoids the
    near-one in-sample CCA obtained when ``N <= dH+dZ``.  It remains a linear,
    finite-sample diagnostic: null-level scores do not prove absence of
    nonlinear information, and it is not a full Jacobian measurement.
    """
    h = h.detach().double()
    z = z.detach().double()
    if h.shape[0] != z.shape[0] or h.ndim != 2 or z.ndim != 2:
        raise ValueError("transmission requires aligned [N,dH] and [N,dZ]")
    n = int(h.shape[0])
    base = {"folds": folds, "seed": seed, "ridge": ridge, "gamma": gamma,
            "modes_requested": modes, "n": n,
            "d_h": int(h.shape[1]), "d_z": int(z.shape[1])}
    if n < 2 * folds:
        return {**base, "valid": False, "reason": "N_LT_2_FOLDS"}

    generator = torch.Generator(device="cpu").manual_seed(seed)
    order = torch.randperm(n, generator=generator)
    fold_id = torch.empty(n, dtype=torch.long)
    fold_id[order] = torch.arange(n, dtype=torch.long) % folds
    fold_rows = []
    all_r = []
    all_null = []
    for fold in range(folds):
        test = fold_id == fold
        train = ~test
        n_test = int(test.sum())
        hw = _fit_whitening(h[train], ridge, ridge_eps)
        zw = _fit_whitening(z[train], ridge, ridge_eps)
        if hw is None or zw is None:
            continue
        hm, hwf, wh = hw
        zm, zwf, wz = zw
        cross = hwf.t() @ zwf / hwf.shape[0]
        u, _s, vh = torch.linalg.svd(cross, full_matrices=False)
        v = vh.t()
        m = min(int(modes), u.shape[1], v.shape[1], hwf.shape[0] - 1,
                n_test - 1)
        if m < 1:
            continue
        a_directions = wh @ u[:, :m]
        b_directions = wz @ v[:, :m]
        ha = (h[test] - hm) @ a_directions
        zb = (z[test] - zm) @ b_directions

        def correlations(z_projected):
            ac = ha - ha.mean(dim=0)
            bc = z_projected - z_projected.mean(dim=0)
            numerator = (ac * bc).sum(dim=0)
            denominator = (ac.square().sum(dim=0)
                           * bc.square().sum(dim=0)).sqrt()
            r = numerator / denominator.clamp_min(torch.finfo(ha.dtype).tiny)
            return r.clamp(-1.0, 1.0)

        r = correlations(zb)

        def score(r_values):
            return float(torch.log1p(gamma * r_values.square()).mean()
                         / math.log1p(gamma))

        value = score(r)
        null_values = []
        null_r = []
        for _ in range(int(permutations)):
            perm = torch.randperm(n_test, generator=generator)
            r_null = correlations(zb[perm])
            null_values.append(score(r_null))
            null_r.append(r_null)
        null_mean = sum(null_values) / len(null_values) if null_values else None
        fold_rows.append({
            "fold": fold, "n_train": int(train.sum()), "n_test": n_test,
            "modes": m, "score": value, "r_squared_mean": float(r.square().mean()),
            "r": [float(v) for v in r],
            "permuted_score_mean": null_mean,
            "permuted_score_max": max(null_values) if null_values else None,
        })
        all_r.extend(float(v) for v in r)
        if null_values:
            all_null.append(null_mean)
    if not fold_rows:
        return {**base, "valid": False, "reason": "NO_VALID_FOLDS"}
    return {
        **base,
        "valid": True,
        "score": sum(row["score"] for row in fold_rows) / len(fold_rows),
        "r_squared_mean": sum(r * r for r in all_r) / len(all_r),
        "r_mean_abs": sum(abs(r) for r in all_r) / len(all_r),
        "permuted_score_mean": (
            sum(all_null) / len(all_null) if all_null else None),
        "folds_detail": fold_rows,
        "scope": "held-out fixed-direction linear canonical correlation; not full Jacobian/nonlinear information",
    }
