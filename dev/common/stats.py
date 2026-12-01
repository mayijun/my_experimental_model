"""共享统计/几何原语（dev 只读诊断复用）。

所有函数与原各脚本内联定义**逐字一致**，提取目的仅是消除跨文件重复；
行为不变。纯 torch 依赖，不 import model/training，便于在任何 dev 脚本中引用。
"""
import torch
import torch.nn.functional as F


def std0(x):
    """跨样本（dim=0）每维 std 的均值，标量。"""
    return x.std(dim=0, unbiased=False).mean().item()


def offdiag_cos(x):
    """x [B,D]（或可 flatten）→ 跨样本两两余弦的 off-diag 均值（→1=全同）。"""
    B = x.size(0)
    if B < 2:
        return float("nan")
    xn = F.normalize(x.float().flatten(1), dim=-1)
    cos = xn @ xn.t()
    return ((cos.sum() - cos.diagonal().sum()) / float(B * (B - 1))).item()


# grad_probe 历史别名（输入已是 [B,d] 时与 offdiag_cos 等价）
cos_pairwise = offdiag_cos


def effective_rank(sv):
    """有效秩 = exp(H(p))，p_i = σ_i² / Σσ²。返回 (eff_rank, σ1/σ2, 归一化谱 p)。"""
    p = (sv ** 2)
    p = p / p.sum().clamp_min(1e-12)
    p = p.clamp_min(1e-12)
    ent = -(p * p.log()).sum()
    return ent.exp().item(), (sv[0] / sv[1].clamp_min(1e-12)).item(), p


def rank1_fit_r2(zc):
    """对居中矩阵 Z [B, D] 拟合最佳 rank-1 外积，返回 (R², 奇异值张量 s)。"""
    zf = zc.flatten(1).float()
    u, s, vh = torch.linalg.svd(zf, full_matrices=False)
    z1 = (u[:, :1] * s[:1]) @ vh[:1, :]
    ss_res = ((zf - z1) ** 2).sum()
    ss_tot = (zf ** 2).sum().clamp_min(1e-12)
    return (1.0 - ss_res / ss_tot).item(), s


def rank1_r2(z):
    """一次 SVD 同时给出 rank-1 拟合 R²、有效秩 eff、top-5 σ（collapse_ckpt 口径）。"""
    zf = z.flatten(1).float()
    zc = zf - zf.mean(0, keepdim=True)
    u, s, vh = torch.linalg.svd(zc, full_matrices=False)
    z1 = (u[:, :1] * s[:1]) @ vh[:1, :]
    ss_res = ((zc - z1) ** 2).sum()
    ss_tot = (zc ** 2).sum().clamp_min(1e-12)
    eff = (lambda p: (-(p * p.clamp_min(1e-12).log()).sum()).exp().item())(
        (s ** 2).clamp_min(0) / (s ** 2).sum().clamp_min(1e-12))
    return (1.0 - ss_res / ss_tot).item(), eff, s[:5].tolist()


def attn_weights(pool, x, pad_mask=None):
    """手动算 α = softmax(qᵀk/√d)，[B, L]，避开 SDPA 不暴露权重。"""
    q = pool.query  # [d]
    scale = pool.scale
    scores = (x @ q) * scale  # [B, L]
    if pad_mask is not None:
        scores = scores.masked_fill(~pad_mask, float("-inf"))
    return F.softmax(scores, dim=-1)


def fit_query(pool, z, steps, lr=0.2, pad_mask=None):
    """冻结 token，拟合 query 最大化读出跨样本方差（命题 A4 上界可达）。"""
    opt = torch.optim.Adam([pool.query], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        p = pool(z, pad_mask=pad_mask) if pad_mask is not None else pool(z)
        loss = -p.var(dim=0, unbiased=False).mean()
        loss.backward()
        opt.step()
    return pool
