"""tiny 逃逸探针的共享 harness（约 10 个 diag_/verify_ 脚本复用）。

消除重复：每个探针原先都内联复制了
  - 构建 tiny cfg + model + 合成数据集 + sd_init 快照（~12 行）
  - eval_stats：image/text online → embed → 跨样本 σ 均值（~8 行）
  - 用 training.losses 算逃逸二阶项（~6 行）
各脚本仍保留自己的训练循环与变体分支，只把公共骨架抽到这里。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import torch

from model import build_config, MultimodalJEPA
from data_prepare.synthetic import build_dataset
from training.losses import (variance_loss, covariance_loss,
                             gauss_penalty, uniformity_loss)


@dataclass
class ProbeSetup:
    cfg: object
    model: MultimodalJEPA
    imgs: torch.Tensor
    caps: torch.Tensor
    tok: object
    eval_img: torch.Tensor
    eval_txt: torch.Tensor
    sd_init: dict


def make_probe_setup(seed=42, *, pool_size=128, eval_size=16, vocab_size=256,
                     build_kwargs=None, cfg_overrides=None):
    """构建 tiny 模型 + 合成数据池 + 初始权重快照。

    build_kwargs 透传给 build_config（如 {"align_normalize": True} 之外的开关）；
    cfg_overrides 在 cfg 建好后逐项 setattr（如 align_warmup_steps=0）。
    """
    torch.manual_seed(seed)
    kwargs = {"align_normalize": True}
    if build_kwargs:
        kwargs.update(build_kwargs)
    cfg = build_config("tiny", **kwargs)
    cfg.curriculum_enabled = False
    if cfg_overrides:
        for k, v in cfg_overrides.items():
            setattr(cfg, k, v)
    model = MultimodalJEPA(cfg, vocab_size)
    model.init_target_from_online()
    model.train()
    imgs, caps, _, tok = build_dataset(pool_size, cfg.image_size, cfg.text_len, seed=seed)
    eval_img, eval_txt = imgs[:eval_size], caps[:eval_size]
    sd_init = copy.deepcopy(model.state_dict())
    return ProbeSetup(cfg, model, imgs, caps, tok, eval_img, eval_txt, sd_init)


def reset_to_init(model, sd_init):
    """回到初始权重（每个变体从同一出发点起跑）。"""
    model.load_state_dict(sd_init)
    model.init_target_from_online()


def reset_ac_buffers(model):
    """重置 AC buffer 与 align center（每个 microbatch / 评估前调用，与生产训练一致）。"""
    if hasattr(model, "_reset_ac_buffer"):
        model._reset_ac_buffer()
    if hasattr(model, "align") and hasattr(model.align, "center"):
        model.align.center.zero_()


def _embed_eval(model, eval_img, eval_txt, pad_id):
    model.eval()
    with torch.no_grad():
        ic, vi = model.image_online(eval_img)
        tc, vt = model.text_online(eval_txt, pad_id=pad_id)
        # 探针只使用独立的 masked mean 评测表示，不恢复训练 pooled 头。
        from model.encoder import masked_token_mean
        ri = masked_token_mean(ic, vi)
        rt = masked_token_mean(tc, vt)
    model.train()
    return ri, rt


def eval_align_sigma(model, eval_img, eval_txt, pad_id):
    """投影空间跨样本 σ 均值（图+文），标量。"""
    ri, rt = _embed_eval(model, eval_img, eval_txt, pad_id)
    return 0.5 * (float(ri.std(0).mean()) + float(rt.std(0).mean()))


def eval_align_sigma_and_norm2(model, eval_img, eval_txt, pad_id):
    """同时返回 σ 与 ‖r‖² 均值（fromscratch/scalar_anchor 需跟踪幅度）。"""
    ri, rt = _embed_eval(model, eval_img, eval_txt, pad_id)
    s = 0.5 * (float(ri.std(0).mean()) + float(rt.std(0).mean()))
    n2 = 0.5 * (float((ri ** 2).sum(1).mean()) + float((rt ** 2).sum(1).mean()))
    return s, n2


# --- 生产口径（training.losses）的逃逸二阶项，供 ema/scalar/persist/frozen_covmatch 用 ---

def escape_prod_terms(rep, cfg):
    # align_var_weight 已删除，方差 hinge 现由 escape_loss_weight 承担（τ=1.0 等价）；旧 ckpt 回落 align_var_weight。
    _vw = float(getattr(cfg, "escape_loss_weight", 0.0) or getattr(cfg, "align_var_weight", 0.0) or 0.0)
    # align_cov/align_gauss 已从生产 loss 移除（§2.2.10.7，由谱势等价替代）；新 cfg 无该字段 → 默认 0，旧 ckpt 回落原值。
    _acw = float(getattr(cfg, "align_cov_weight", 0.0) or 0.0)
    _agw = float(getattr(cfg, "align_gauss_weight", 0.0) or 0.0)
    return (_vw * variance_loss(rep)
            + _acw * covariance_loss(rep)
            + _agw * gauss_penalty(rep)
            + cfg.uniformity_weight * uniformity_loss(rep, cfg.uniformity_temp))


def escape_prod_pair(rep_i, rep_t, cfg):
    """0.5 * (SO(rep_i) + SO(rep_t))，即各脚本内联的 esc。"""
    return 0.5 * (escape_prod_terms(rep_i, cfg) + escape_prod_terms(rep_t, cfg))
