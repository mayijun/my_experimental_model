"""只读 CCA / 正交 Procrustes 原语（dev 探针复用）。

这里只做有限样本线性代数：ridge 正则白化、canonical correlation 谱、正交
Procrustes 旋转、谱摘要。它不证明语义对齐、旋转唯一性或因果使用。

行级接口用于 "每个样本一个向量" 的池化读出；算子级接口用于 token 集合：
把每个样本的 token 云累计成 ``Cxx/Cyy/Cxy`` 后做同一套 CCA/Procrustes，
其中 ``Cxy`` 是所有样本内 token 对的外积均值，等价于对样本内全部 token 对
做加权最小二乘的充分统计量。
"""

from __future__ import annotations

import math

import torch

_TINY = 1e-12


def whiten_cov(cov, ridge):
    """ridge 正则白化：C + ridge*mean_var*I，返回 W 与正则化后特征值。"""
    cov = 0.5 * (cov + cov.t())
    d = int(cov.size(0))
    scale = float(cov.diagonal().mean().clamp_min(_TINY))
    reg = cov + float(ridge) * scale * torch.eye(d, dtype=cov.dtype)
    evals, evecs = torch.linalg.eigh(reg)
    evals = evals.clamp_min(torch.finfo(reg.dtype).tiny)
    w = (evecs * evals.rsqrt().unsqueeze(0)) @ evecs.t()
    return w, evals


def fit_cca_from_cov(cxx, cyy, cxy, ridge, *, n=None):
    """从协方差/交叉协方差直接拟合 ridge-CCA。"""
    cxx = 0.5 * (cxx + cxx.t())
    cyy = 0.5 * (cyy + cyy.t())
    wx, ex = whiten_cov(cxx, ridge)
    wy, ey = whiten_cov(cyy, ridge)
    # 行级 CCA 的 K = (X Wx)^T (Y Wy)/n = Wx^T Cxy Wy。
    k = wx.t() @ cxy @ wy
    u, s, vh = torch.linalg.svd(k, full_matrices=False)
    return {
        "wx": wx, "wy": wy, "u": u, "s": s, "vh": vh,
        "ex": ex, "ey": ey, "cxx": cxx, "cyy": cyy, "cxy": cxy,
        "n": n, "ridge": float(ridge),
    }


def fit_cca_rows(x, y, ridge):
    """行级 CCA：x/y 为 [n,d]，返回与 fit_cca_from_cov 相同的结构。"""
    n = int(x.size(0))
    return fit_cca_from_cov(
        x.t() @ x / n, y.t() @ y / n, x.t() @ y / n, ridge, n=n)


def projections(model, modes):
    """返回原空间的前 modes 个 canonical 方向 [d,modes]。"""
    px = model["wx"] @ model["u"][:, :modes]
    py = model["wy"] @ model["vh"][:modes].t()
    return px, py


def row_canonical_corr(x, y, px, py):
    """行级 held-out canonical correlation（逐方向 Pearson）。"""
    a = (x @ px).double()
    b = (y @ py).double()
    a = a - a.mean(dim=0)
    b = b - b.mean(dim=0)
    num = (a * b).sum(dim=0)
    den = a.square().sum(dim=0).sqrt() * b.square().sum(dim=0).sqrt()
    return (num / den.clamp_min(torch.finfo(den.dtype).tiny)).clamp(-1.0, 1.0)


def operator_canonical_corr(cxx, cyy, cxy, px, py):
    """算子级 held-out canonical correlation：只读每个 canonical 方向的对角。

    ``Cxy`` 是样本内 token 对的外积均值；``Cxx/Cyy`` 是对应的二阶算子。
    该量衡量固定方向在 held-out 样本 token 云上的协方差对齐，而不是逐行配对
    相关。token 数不等长时仍良定义。
    """
    a = px.double().t() @ cxy.double() @ py.double()
    xx = px.double().t() @ cxx.double() @ px.double()
    yy = py.double().t() @ cyy.double() @ py.double()
    num = torch.diagonal(a)
    den = (torch.diagonal(xx) * torch.diagonal(yy)).sqrt()
    return (num / den.clamp_min(torch.finfo(den.dtype).tiny)).clamp(-1.0, 1.0)


def orthogonal_procrustes(cxy, rank):
    """正交 Procrustes：Cxy=U S V^T，W=U_r V_r^T。"""
    u, s, vh = torch.linalg.svd(cxy.double(), full_matrices=False)
    r = max(1, min(int(rank), int(u.size(1))))
    w = u[:, :r] @ vh[:r]
    return w, r, s


def operator_alignment(cxx, cyy, cxy, w):
    """算子级 Procrustes 指标。

    ``tr(W^T Cxy)`` 是所有样本内 token 对 ``<x W, y>`` 的均值；
    ``tr(Cxx)+tr(Cyy)-2tr(W^T Cxy)`` 是同一批 token 对的归一化平方残差。
    返回 alignment（越大越好）与 residual_ratio（越小越好）。
    """
    cxx = cxx.double()
    cyy = cyy.double()
    cxy = cxy.double()
    num = float(torch.trace(w.double().t() @ cxy.double()))
    tr_x = float(torch.diagonal(cxx).sum())
    tr_y = float(torch.diagonal(cyy).sum())
    den = math.sqrt(max(tr_x, _TINY) * max(tr_y, _TINY))
    total = tr_x + tr_y
    return {
        "alignment": num / max(den, _TINY),
        "residual_ratio": (total - 2.0 * num) / max(total, _TINY),
        "trace_x": tr_x,
        "trace_y": tr_y,
        "cross_trace": num,
    }


def rotation_defect(w):
    """W^T W 与 I 的 Frobenius 偏差 / sqrt(d)；满秩正交旋转为 0。"""
    w = w.double()
    d = int(w.size(1))
    eye = torch.eye(d, dtype=w.dtype, device=w.device)
    return float((w.t() @ w - eye).norm() / math.sqrt(d))


def spectrum_summary(values, ranks):
    """谱摘要：top32、PR、rank99、指定 rank 处的 gap。"""
    v = values.double().clamp_min(0.0)
    sq = v.square()
    total = float(sq.sum())
    out = {
        "top": [float(t) for t in v[:32]],
        "participation_ratio": (
            float(sq.sum().square() / sq.square().sum().clamp_min(_TINY))
            if total > _TINY else None
        ),
        "rank99": (
            int((sq.cumsum(0) < 0.99 * total).sum().item() + 1)
            if total > _TINY else None
        ),
        "total_sq": total,
        "gaps": {},
    }
    for k in ranks:
        if 1 <= k < int(v.numel()) and float(v[k - 1]) > _TINY:
            out["gaps"][str(k)] = {
                "ratio": float(v[k - 1] / v[k]),
                "abs": float(v[k - 1] - v[k]),
                "rel": float((v[k - 1] - v[k]) / v[0].clamp_min(_TINY)),
            }
    return out
