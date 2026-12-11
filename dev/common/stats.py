"""共享统计/几何原语（dev 只读诊断复用）。

所有函数与原各脚本内联定义**逐字一致**，提取目的仅是消除跨文件重复；
行为不变。纯 torch 依赖，不 import model/training，便于在任何 dev 脚本中引用。
"""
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
