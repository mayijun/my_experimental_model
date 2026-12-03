"""tiny 逃逸探针的二阶项 / 对比原语（dev 探针脚本复用）。

只收**跨脚本逐字一致**的函数，避免合并语义不同的同名变体：
  - gauss / var_loss / cov_loss / unif   —— b2/full/fromscratch/frozenref 四处一致
  - so_terms                              —— full/fromscratch/frozenref 三处一致
  - xmodal_contrast                       —— 四处一致（cross_entropy 版）
  - escape_second_order / escape_baseline —— b2 与 full 数学等价（=0.5·(SO(i)+SO(t))），留双名

各脚本专属变体（scalar_anchor 的 mean‖·‖² 版 vs norm 版、anchor_var 的逐维 hinge 版等）
仍保留在各自脚本内，不做合并。
"""
import torch
import torch.nn.functional as F


def gauss(z):
    std = z.reshape(-1, z.size(-1)).std(dim=0, unbiased=False)
    return ((std ** 2 - 1.0) ** 2).mean()


def var_loss(z):
    std = z.reshape(-1, z.size(-1)).std(dim=0, unbiased=False)
    return F.relu(1.0 - std).mean()


def cov_loss(z):
    z = z - z.mean(dim=0, keepdim=True)
    cov = (z.t() @ z) / max(z.size(0) - 1, 1)
    off = cov - torch.diag(cov.diag())
    return (off ** 2).sum() / cov.size(0)


def unif(z, t=2.0):
    zn = F.normalize(z, dim=-1)
    sq = zn @ zn.t()
    B = z.size(0)
    mask = ~torch.eye(B, dtype=bool, device=z.device)
    if B < 2 or not mask.any():
        return torch.zeros((), device=z.device)
    return torch.log(torch.exp(-t * (1.0 - sq[mask])).sum() + 1e-12)


def so_terms(rep, cfg):
    """单表征二阶项（探针本地口径，unif 固定 t=2.0）。"""
    # align_var_weight 已删除，方差 hinge 现由 escape_loss_weight 承担（τ=1.0 等价）；旧 ckpt 回落 align_var_weight。
    _vw = float(getattr(cfg, "escape_loss_weight", 0.0) or getattr(cfg, "align_var_weight", 0.0) or 0.0)
    # align_cov/align_gauss 已从生产 loss 移除（§2.2.10.7，由谱势等价替代）；新 cfg 无该字段 → 默认 0，旧 ckpt 回落原值。
    _agw = float(getattr(cfg, "align_gauss_weight", 0.0) or 0.0)
    _acw = float(getattr(cfg, "align_cov_weight", 0.0) or 0.0)
    return (_agw * gauss(rep)
            + _vw * var_loss(rep)
            + _acw * cov_loss(rep)
            + cfg.uniformity_weight * unif(rep))


def xmodal_contrast(rep_i, rep_t, temp=0.1):
    """跨模态对比：img_i 近 txt_i、远 txt_j（B=2 有 1 负样本，非退化）。"""
    B = rep_i.size(0)
    if B < 2:
        return torch.zeros((), device=rep_i.device)
    zi = F.normalize(rep_i, dim=-1)
    zt = F.normalize(rep_t, dim=-1)
    logits = (zi @ zt.t()) / temp
    labels = torch.arange(B, device=rep_i.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


# b2 与 full 的 baseline 逃逸数学等价：0.5*(so(i)+so(t))，保留两个历史名
def escape_second_order(rep_i, rep_t, cfg):
    return 0.5 * (so_terms(rep_i, cfg) + so_terms(rep_t, cfg))


escape_baseline = escape_second_order
