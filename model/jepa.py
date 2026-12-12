"""模型组装：双在线/目标编码器 + 表征层（预测器） + 共享双解码器。"""

import copy

import torch
import torch.nn as nn

from .config import MJEPAConfig
from .decoder import ImageDecoder, TextDecoder
from .encoder import ImageEncoder, TextEncoder, build_backbone
from .representation import (
    CrossModalReader,
    LatentPredictor,
    LinearSourceReader,
    RelationFieldReader,
)
from .sample_pool import build_sample_pool
from .operator import PsiLayer
from .flow import VelocityField, conditional_flow_loss, flow_loss
from .cumulative_memory import CumulativeMemoryBank


def _decoder_heads(dim, head_dim=64):
    """解码器在潜空间 d 内做注意力，返回能整除 d 的注意力头数。"""
    heads = max(1, dim // head_dim)
    while heads > 1 and dim % heads != 0:
        heads -= 1
    return heads


def normalize_state_dict_key(key):
    """去除 DDP / torch.compile 包装产生的模块前缀。"""
    if key.startswith("module."):
        key = key[len("module."):]
    return key.replace("._orig_mod.", ".").replace("_orig_mod.", "")


def normalize_state_dict_keys(state_dict):
    """规范化 checkpoint 的全部键；重复规范键保留首个值并检查冲突。"""
    out = {}
    for key, value in state_dict.items():
        normalized = normalize_state_dict_key(key)
        if normalized in out and out[normalized] is not value:
            # state_dict 中共享参数通常是同一 Tensor 对象；若旧 checkpoint 把
            # 重复别名保存成不同值，不能静默选择其中一个。
            if torch.is_tensor(value) and torch.is_tensor(out[normalized]):
                if value.shape != out[normalized].shape or not torch.equal(value, out[normalized]):
                    raise RuntimeError(f"checkpoint 规范键 {normalized} 存在冲突的重复值")
        out[normalized] = value
    return out


def prefixed_module_keys(module, prefix):
    """子模块 state_dict 键加上 checkpoint 前缀，供“结构是否匹配”检查使用。

    直接对子模块调用 ``state_dict()`` 得到的键没有父模块前缀；而 checkpoint
    键带前缀。比较前必须统一，否则会把已训练的头误判为结构不匹配并静默丢弃。
    """
    return {prefix + normalize_state_dict_key(k) for k in module.state_dict()}


class MultimodalJEPA(nn.Module):
    """图像 + 文本共享 Z 的完整模型：双在线/目标编码器 + 预测器 + 共享双解码器。"""

    def __init__(self, cfg: MJEPAConfig, vocab_size: int):
        super().__init__()
        self.cfg = cfg
        self.dim = cfg.dim
        length = cfg.text_max_len

        # 主干 SSM 选择性扫描后端参数（math.md §3.7.4）：在线/目标/共享主干共用同一份。
        ssm_kw = dict(
            ssm_selective=cfg.ssm_selective, ssm_delta_min=cfg.ssm_delta_min,
            ssm_delta_max=cfg.ssm_delta_max, ssm_spec_gamma=cfg.ssm_spec_gamma,
            ssm_token_center=getattr(cfg, "ssm_token_center", 0.0),
            ssm_scan_residual_scale=getattr(cfg, "ssm_scan_residual_scale", 1.0),
        )
        # —— 共享主干（§2.8 共享 E）：图文复用同一条 trunk，薄接口每模态一份 ——
        if cfg.share_trunk:
            trunk_kwargs = dict(
                backbone=cfg.backbone, dim=cfg.dim, heads=cfg.heads,
                depth=cfg.core_depth, mlp_ratio=cfg.mlp_ratio,
                attn_layers=cfg.core_attn_layers,
                grad_checkpoint=cfg.grad_checkpoint,             **ssm_kw,
                attn_norm_position=getattr(cfg, "relation_norm_position", "pre"),
            )
            self.shared_online = build_backbone(**trunk_kwargs)
            self.shared_target = build_backbone(**trunk_kwargs)
        else:
            self.shared_online = None
            self.shared_target = None

        # —— 编码（在线，接收梯度）——
        self.image_online = ImageEncoder(
            cfg.image_size, cfg.patch_size, cfg.image_channels, cfg.dim,
            cfg.heads, cfg.depth, cfg.mlp_ratio,
            hidden_dim=cfg.hidden_dim, backbone=cfg.backbone, attn_layers=cfg.attn_layers,
            frontend_depth=cfg.frontend_depth, core_depth=cfg.core_depth,
            core_attn_layers=cfg.core_attn_layers,
            core_norm_position=getattr(cfg, "relation_norm_position", "pre"),
            image_frontend=cfg.image_frontend, siglip2_model=cfg.siglip2_model,
            freeze_vision=cfg.freeze_vision,
            grad_checkpoint=cfg.grad_checkpoint, shared_encoder=self.shared_online,
            **ssm_kw,
        )
        self.text_online = TextEncoder(
            vocab_size, length, cfg.dim, cfg.heads, cfg.depth, cfg.mlp_ratio,
            hidden_dim=cfg.hidden_dim, backbone=cfg.backbone, attn_layers=cfg.attn_layers,
            frontend_depth=cfg.frontend_depth, core_depth=cfg.core_depth,
            core_attn_layers=cfg.core_attn_layers,
            core_norm_position=getattr(cfg, "relation_norm_position", "pre"),
            embed_factor=cfg.embed_factor,
            text_frontend=cfg.text_frontend, siglip2_text_model=cfg.siglip2_text_model,
            freeze_text_tower=cfg.freeze_text_tower,
            native_text_no_mask=cfg.native_text_no_mask,
            text_head_input_norm=cfg.text_head_input_norm,
            text_head_norm_momentum=cfg.text_head_norm_momentum,
            text_head_residual_scale=cfg.text_head_residual_scale,
            text_head_lowrank_rank=cfg.text_head_lowrank_rank,
            text_head_jl_seed=cfg.text_head_jl_seed,
            grad_checkpoint=cfg.grad_checkpoint, shared_encoder=self.shared_online,
            **ssm_kw,
        )
        _proj_kind = str(getattr(cfg, "frontend_proj_kind", "mlp"))
        if _proj_kind not in ("mlp", "linear_iso"):
            raise ValueError("frontend_proj_kind 只支持 mlp|linear_iso")
        if _proj_kind == "linear_iso":
            _seed = int(getattr(cfg, "frontend_proj_seed", 20261211))
            _share = bool(getattr(cfg, "share_frontend_proj", False))
            self._apply_frontend_proj_kind(self.image_online, _seed)
            self._apply_frontend_proj_kind(self.text_online, _seed if _share else _seed + 1)
        # 共享冻结前端投影（默认关闭）：image/text 的 SigLIP patch_embed.proj
        # 若是两个独立随机 MLP，各自可旋转教师空间，原生跨模态对齐会在进入
        # 共享 core 前被破坏；共享同一投影对象是归纳偏置，不保证保距/保序。
        if getattr(cfg, "share_frontend_proj", False):
            if cfg.image_frontend != "siglip2" or cfg.text_frontend != "siglip2_text":
                raise ValueError("share_frontend_proj 要求 SigLIP2 image/text 前端")
            img_proj = getattr(self.image_online.patch_embed, "proj", None)
            txt_proj = getattr(self.text_online.patch_embed, "proj", None)
            if img_proj is None or txt_proj is None:
                raise ValueError("share_frontend_proj 需要两个前端都有 patch_embed.proj")

            def _proj_dims(p):
                if isinstance(p, nn.Linear):
                    return int(p.in_features), int(p.out_features)
                return int(p[0].in_features), int(p[-1].out_features)

            if _proj_dims(img_proj) != _proj_dims(txt_proj):
                raise ValueError("image/text 前端投影维度不一致，不能共享")
            self.text_online.patch_embed.proj = img_proj
        # —— 编码（目标，EMA、stop-gradient）——
        shared_vision = (
            self.image_online.patch_embed.vision
            if cfg.image_frontend == "siglip2" and cfg.freeze_vision else None
        )
        shared_text = (
            self.text_online.patch_embed.text
            if cfg.text_frontend == "siglip2_text" and cfg.freeze_text_tower else None
        )
        self.image_target = ImageEncoder(
            cfg.image_size, cfg.patch_size, cfg.image_channels, cfg.dim,
            cfg.heads, cfg.depth, cfg.mlp_ratio,
            hidden_dim=cfg.hidden_dim, backbone=cfg.backbone, attn_layers=cfg.attn_layers,
            frontend_depth=cfg.frontend_depth, core_depth=cfg.core_depth,
            core_attn_layers=cfg.core_attn_layers,
            core_norm_position=getattr(cfg, "relation_norm_position", "pre"),
            image_frontend=cfg.image_frontend, siglip2_model=cfg.siglip2_model,
            freeze_vision=cfg.freeze_vision,
            grad_checkpoint=cfg.grad_checkpoint, shared_encoder=self.shared_target,
            shared_vision=shared_vision, **ssm_kw,
        )
        self.text_target = TextEncoder(
            vocab_size, length, cfg.dim, cfg.heads, cfg.depth, cfg.mlp_ratio,
            hidden_dim=cfg.hidden_dim, backbone=cfg.backbone, attn_layers=cfg.attn_layers,
            frontend_depth=cfg.frontend_depth, core_depth=cfg.core_depth,
            core_attn_layers=cfg.core_attn_layers,
            core_norm_position=getattr(cfg, "relation_norm_position", "pre"),
            embed_factor=cfg.embed_factor,
            text_frontend=cfg.text_frontend, siglip2_text_model=cfg.siglip2_text_model,
            freeze_text_tower=cfg.freeze_text_tower, shared_text_tower=shared_text,
            # C57：只改变在线学生的原生塔 mask；target/anchor 继续提供
            # masked-valid JEPA 目标、Gram 锚和 C42/C43/C46 教师。
            native_text_no_mask=False,
            text_head_input_norm=cfg.text_head_input_norm,
            text_head_norm_momentum=cfg.text_head_norm_momentum,
            text_head_residual_scale=cfg.text_head_residual_scale,
            text_head_lowrank_rank=cfg.text_head_lowrank_rank,
            text_head_jl_seed=cfg.text_head_jl_seed,
            grad_checkpoint=cfg.grad_checkpoint, shared_encoder=self.shared_target,
            **ssm_kw,
        )
        if _proj_kind == "linear_iso":
            # target 前端也换成同形 Linear，随后从 online 复制权重；否则
            # load_state_dict 会因 MLP/Linear 形状不匹配失败。
            self._apply_frontend_proj_kind(self.image_target, _seed)
            self._apply_frontend_proj_kind(
                self.text_target, _seed if _share else _seed + 1)
        self.image_target.load_state_dict(normalize_state_dict_keys(self.image_online.state_dict()))
        self.text_target.load_state_dict(normalize_state_dict_keys(self.text_online.state_dict()))
        # C18：只冻结在线模态的输入嵌入/投影、位置表和 frontend 块；head 与
        # shared/独立 core 仍可训练。必须在 anchor deepcopy 前执行，使锚保持同值。
        self._frozen_online_frontends = []
        self._c18_frozen_param_ids = set()
        for mod_name, enabled in (("text", cfg.freeze_frontend_txt),
                                  ("image", cfg.freeze_frontend_img)):
            if not enabled:
                continue
            encoder = getattr(self, f"{mod_name}_online")
            modules = [encoder.frontend]
            if getattr(encoder, "patch_embed", None) is not None:
                modules.append(encoder.patch_embed)
            if getattr(encoder, "embedding", None) is not None:
                modules.append(encoder.embedding)
            if getattr(encoder, "pos_embed", None) is not None:
                encoder.pos_embed.requires_grad_(False)
            if mod_name == "text" and getattr(encoder, "embed_proj", None) is not None:
                modules.append(encoder.embed_proj)
            for module in modules:
                for p in module.parameters():
                    p.requires_grad_(False)
                    self._c18_frozen_param_ids.add(id(p))
            if getattr(cfg, f"train_native_connector_{'txt' if mod_name == 'text' else 'img'}", False):
                connector = getattr(getattr(encoder, "patch_embed", None), "proj", None)
                if connector is None:
                    raise ValueError(
                        f"train_native_connector_{mod_name}=1 需要 SigLIP patch_embed.proj")
                # 只恢复随机原生连接器；冻结塔本体、frontend 块、位置和其他嵌入仍冻结。
                for p in connector.parameters():
                    p.requires_grad_(True)
                    self._c18_frozen_param_ids.discard(id(p))
            if getattr(encoder, "pos_embed", None) is not None:
                self._c18_frozen_param_ids.add(id(encoder.pos_embed))
            self._frozen_online_frontends.append(mod_name)

        # C195：固定 JL 头对照只冻结在线文本 head；target/anchor 仍冻结。
        if cfg.freeze_text_head:
            for p in self.text_online.head.parameters():
                p.requires_grad_(False)
                self._c18_frozen_param_ids.add(id(p))

        # 目标编码器（含 share_trunk 时的共享目标主干）全部冻结：只被 EMA 更新、仅在
        # no_grad 下前向。冻结 shared_target 还避免 DDP 因「requires_grad 但无梯度」报错。
        target_modules = [self.image_target, self.text_target]
        if self.shared_target is not None:
            target_modules.append(self.shared_target)
        for module in target_modules:
            for p in module.parameters():
                p.requires_grad_(False)

        # —— 冻结初始化锚点 f₀（Human-JEPA / SALT，§2.2.4(d) + DINOv3 Gram teacher）——
        # 在线编码器的冻结副本：永不 EMA 更新，为逐 token Gram-anchoring 提供不漂移的
        # 锚定目标，切断「在线塌缩 → EMA 目标跟塌缩 → 锚点失守」。
        if cfg.anchor_frozen:
            if shared_vision is not None:
                # deepcopy 前暂时摘下常量视觉塔，避免复制第三份预训练权重。
                online_vision = self.image_online.patch_embed.vision
                self.image_online.patch_embed.vision = None
                self.anchor_image = copy.deepcopy(self.image_online)
                self.image_online.patch_embed.vision = online_vision
                self.anchor_image.patch_embed.vision = online_vision
            else:
                self.anchor_image = copy.deepcopy(self.image_online)
            if shared_text is not None:
                online_text = self.text_online.patch_embed.text
                self.text_online.patch_embed.text = None
                self.anchor_text = copy.deepcopy(self.text_online)
                self.text_online.patch_embed.text = online_text
                self.anchor_text.patch_embed.text = online_text
            else:
                self.anchor_text = copy.deepcopy(self.text_online)
            if cfg.text_frontend == "siglip2_text":
                # deepcopy 继承 online 的标志；锚必须保持 masked-valid 协议。
                self.anchor_text.patch_embed.native_no_mask = False
            if cfg.share_trunk:
                # deepcopy 会各自复制一份 trunk；文本锚点复用图像锚点的主干，避免重复两份。
                self.anchor_text.core = self.anchor_image.core
            for m in (self.anchor_image, self.anchor_text):
                for p in m.parameters():
                    p.requires_grad_(False)
        else:
            self.anchor_image = None
            self.anchor_text = None

        # —— W3：图文共享的逐位置 Z-JEPA 预测器 ——
        self.predictor = LatentPredictor(cfg.dim, cfg.mlp_ratio)
        # —— P1：样本级对比头与 B=1 FIFO 队列（math/active.md §2.2.18；默认关闭）——
        # 只读 masked pooled Z，不接回 decoder/reader；队列是历史 replay 统计。
        self.sample_contrast = None
        self.sample_pool = None
        self.sample_queue_image = None
        self.sample_queue_text = None
        _sc_w = float(getattr(cfg, "sample_contrast_weight", 0.0) or 0.0)
        _sa_w = float(getattr(cfg, "sample_anticollapse_weight", 0.0) or 0.0)
        if _sc_w > 0.0 or _sa_w > 0.0:
            from .sample_contrast import SampleContrastiveHead, SampleQueue
            _key_source = str(getattr(cfg, "sample_contrast_key_source", "online"))
            if _key_source not in ("online", "target"):
                raise ValueError("sample_contrast_key_source 只支持 online|target")
            if _key_source == "target" and _sa_w > 0.0:
                raise ValueError(
                    "sample_contrast_key_source=target 暂不与 sample_anticollapse_weight 混用；"
                    "anti 需要 online 行，请先置 0")
            if _sc_w > 0.0:
                self.sample_contrast = SampleContrastiveHead(
                    cfg.dim, int(getattr(cfg, "sample_contrast_proj_dim", 128)),
                    shared=bool(getattr(cfg, "sample_contrast_shared", False)),
                    kind=str(getattr(cfg, "sample_contrast_head_kind", "mlp")))
            self.sample_pool = (
                build_sample_pool(cfg, cfg.dim) if _sc_w > 0.0 else None)
            _qsize = int(getattr(cfg, "sample_contrast_queue_size", 1024))
            self.sample_queue_image = SampleQueue(_qsize, cfg.dim)
            self.sample_queue_text = SampleQueue(_qsize, cfg.dim)
        # 条件样本记忆（默认关闭）：fresh/hard/stats 三层；只有显式启用才创建。
        self.conditional_memory = None
        if bool(getattr(cfg, "conditional_memory_enable", False)):
            from .conditional_memory import ConditionalSampleMemory
            self.conditional_memory = ConditionalSampleMemory(
                cfg.dim,
                fresh_size=int(getattr(cfg, "conditional_memory_fresh_size", 256)),
                hard_size=int(getattr(cfg, "conditional_memory_hard_size", 128)),
                stats_size=int(getattr(cfg, "conditional_memory_stats_size", 256)),
                hard_tau=float(getattr(cfg, "conditional_memory_hard_tau", 0.9)),
                hard_max_age=int(getattr(cfg, "conditional_memory_hard_max_age", 512)),
                hard_max_per_cluster=int(getattr(
                    cfg, "conditional_memory_hard_max_per_cluster", 32)),
                min_count=int(getattr(cfg, "conditional_memory_min_count", 2)),
                cf_size=int(getattr(cfg, "conditional_memory_cf_size", 128)),
                cf_tau=float(getattr(cfg, "conditional_memory_cf_tau", 0.8)),
                cf_max_age=int(getattr(cfg, "conditional_memory_cf_max_age", 512)),
                cf_max_per_cluster=int(getattr(
                    cfg, "conditional_memory_cf_max_per_cluster", 32)),
                cf_min_count=int(getattr(cfg, "conditional_memory_cf_min_count", 2)),
                teacher_audit_enable=bool(getattr(cfg, "teacher_audit_enable", False)),
                teacher_anchor_size=int(getattr(
                    cfg, "teacher_audit_anchor_size", 128)),
                teacher_audit_size=int(getattr(
                    cfg, "teacher_audit_audit_size", 128)),
                teacher_tau_agree=float(getattr(
                    cfg, "teacher_audit_tau_agree", 0.9)),
                teacher_tau_disagree=float(getattr(
                    cfg, "teacher_audit_tau_disagree", 0.5)),
                teacher_fn_tau=float(getattr(cfg, "teacher_audit_fn_tau", 0.9)),
                teacher_audit_max_age=int(getattr(
                    cfg, "teacher_audit_max_age", 512)),
                teacher_audit_max_per_cluster=int(getattr(
                    cfg, "teacher_audit_max_per_cluster", 32)))
        # hard-pair token-level 路由：token 级 replay 只存源图像 Z，默认关闭。
        self.hard_pair_token_bank = None
        if bool(getattr(cfg, "hard_pair_token_enable", False)):
            from .conditional_memory import HardPairTokenBank
            self.hard_pair_token_bank = HardPairTokenBank(
                int(getattr(cfg, "hard_pair_token_capacity", 16)),
                cfg.dim, int(cfg.n_patches))
        self._hard_pair_pending = {
            "tokens": [], "valid": [], "keys": [], "teacher": []}
        # 对称 image→text token 路由：token 级 replay 存源文本 Z，默认关闭。
        self.hard_pair_text_token_bank = None
        if bool(getattr(cfg, "hard_pair_text_token_enable", False)):
            from .conditional_memory import HardPairTokenBank
            self.hard_pair_text_token_bank = HardPairTokenBank(
                int(getattr(cfg, "hard_pair_text_token_capacity", 16)),
                cfg.dim, int(cfg.text_max_len))
        self._hard_pair_text_pending = {
            "tokens": [], "valid": [], "keys": [], "teacher": []}
        # §2.2.36：教师键控样本级对比（默认关闭）。key 是冻结教师 g（dim），
        # query 均值队列只存投影后的当前 query（dim），用于 B=1 去共模。
        self.teacher_key_head = None
        self.token_readout_image = None
        self.token_readout_text = None
        self.teacher_key_queue_image = None
        self.teacher_key_queue_text = None
        self.teacher_key_q_queue_image = None
        self.teacher_key_q_queue_text = None
        _tk_w = float(getattr(cfg, "teacher_key_contrast_weight", 0.0) or 0.0)
        _tk_src = str(getattr(cfg, "teacher_key_query_source", "content"))
        if _tk_w > 0.0:
            from .sample_contrast import (
                SampleContrastiveHead, SampleQueue, TokenIdentityReadout)
            if _tk_src == "tokens":
                _vis = getattr(self.image_target.patch_embed, "vision", None)
                _txt_tower = getattr(self.text_target.patch_embed, "text", None)
                _D_i = int(getattr(getattr(_vis, "config", None), "hidden_size", cfg.dim))
                _D_t = int(getattr(getattr(_txt_tower, "config", None), "hidden_size", cfg.dim))
                self.token_readout_image = TokenIdentityReadout(_D_i, cfg.dim)
                self.token_readout_text = TokenIdentityReadout(_D_t, cfg.dim)
            else:
                self.teacher_key_head = SampleContrastiveHead(
                    cfg.dim, cfg.dim,
                    shared=bool(getattr(cfg, "teacher_key_contrast_shared", True)),
                    kind=str(getattr(cfg, "teacher_key_contrast_kind", "linear")))
            _tk_q = int(getattr(cfg, "teacher_key_contrast_queue", 256))
            self.teacher_key_queue_image = SampleQueue(_tk_q, cfg.dim)
            self.teacher_key_queue_text = SampleQueue(_tk_q, cfg.dim)
            self.teacher_key_q_queue_image = SampleQueue(_tk_q, cfg.dim)
            self.teacher_key_q_queue_text = SampleQueue(_tk_q, cfg.dim)
        self._teacher_key_pending = {
            "g_image": [], "g_text": [], "q_image": [], "q_text": []}
        self._teacher_audit_pending = {
            "teacher_image": [], "teacher_text": [],
            "student_image": [], "student_text": []}
        # §2.2.36 4f / §2.2.38：P0 冻结教师 pooled 特征 + 可学习 projection + B=1 bank。
        # 只训 projection 头，不回传 encoder；队列保存原始教师特征，按当前头重投影。
        self.frozen_bank_head = None
        self.frozen_bank_queue_image = None
        self.frozen_bank_queue_text = None
        _fb_w = float(getattr(cfg, "frozen_bank_weight", 0.0) or 0.0)
        if _fb_w > 0.0:
            from .sample_contrast import SampleContrastiveHead, SampleQueue
            _fb_vision = getattr(self.image_target.patch_embed, "vision", None)
            _fb_h = int(getattr(getattr(_fb_vision, "config", None),
                               "hidden_size", 768))
            self.frozen_bank_head = SampleContrastiveHead(
                _fb_h, cfg.dim,
                shared=bool(getattr(cfg, "frozen_bank_shared", True)),
                kind=str(getattr(cfg, "frozen_bank_head_kind", "linear")))
            _fb_q = int(getattr(cfg, "frozen_bank_queue", 256))
            self.frozen_bank_queue_image = SampleQueue(_fb_q, _fb_h)
            self.frozen_bank_queue_text = SampleQueue(_fb_q, _fb_h)
        self._frozen_bank_pending = {"image": [], "text": []}
        # §2.2.41 C209：共享 caption 内容 token 袋头；只在显式启用时创建。
        self.caption_bow_head = None
        _bow_w = float(getattr(cfg, "caption_bow_weight", 0.0) or 0.0)
        if _bow_w > 0.0:
            _bow_vocab = int(getattr(cfg, "caption_bow_vocab_size", 0))
            if _bow_vocab < 2:
                raise ValueError("caption_bow_weight>0 需要正的 caption_bow_vocab_size")
            # Preserve the RNG stream of the base model when enabling this
            # auxiliary head; control/BoW then share downstream initialization.
            with torch.random.fork_rng():
                self.caption_bow_head = nn.Linear(cfg.dim, _bow_vocab, bias=True)
        # §2.2.28 item 6：样本级读出也可能只由 C42/C43 稠密教师蒸馏驱动（无对比），
        # 所以 attention pool 的存在条件不能只绑 sample_contrast。
        if self.sample_pool is None:
            _np_w = float(getattr(cfg, "native_pool_distill_weight", 0.0) or 0.0)
            _np_rw = float(getattr(cfg, "native_pool_residual_weight", 0.0) or 0.0)
            _tk_pool_w = float(getattr(cfg, "teacher_key_contrast_weight", 0.0) or 0.0)
            _sw_w = float(getattr(cfg, "sample_window_weight", 0.0) or 0.0)
            _sm_w = float(getattr(cfg, "source_margin_weight", 0.0) or 0.0)
            _hp_w = float(getattr(cfg, "hard_pair_token_weight", 0.0) or 0.0)
            _hpt_w = float(getattr(cfg, "hard_pair_text_token_weight", 0.0) or 0.0)
            if (_np_w > 0.0 or _np_rw > 0.0 or _tk_pool_w > 0.0
                    or _sw_w > 0.0 or _sm_w > 0.0 or _hp_w > 0.0 or _hpt_w > 0.0):
                self.sample_pool = build_sample_pool(cfg, cfg.dim)
        self._sample_pending = {"image": [], "text": []}
        self._sample_step_rows = {"image": [], "text": []}
        self._teacher_memory_pending = []
        # 目标 query 读取源共同 Z；图像/文本各有一个模态专用 reader。
        dec_heads = _decoder_heads(cfg.dim)
        self.img_from_txt = CrossModalReader(
            cfg.dim, dec_heads, cfg.mlp_ratio, cfg.grad_checkpoint,
            norm_position=getattr(cfg, "relation_norm_position", "pre"))
        _txt_reader = str(getattr(cfg, "cross_txt_reader", "attention"))
        if _txt_reader == "relation_field":
            self.txt_from_img = RelationFieldReader(
                cfg.dim, dec_heads, cfg.mlp_ratio, cfg.grad_checkpoint,
                relation_k=cfg.relation_field_k,
                relation_rank=cfg.relation_field_rank,
                relation_lambda=cfg.relation_field_lambda,
                relation_eta=cfg.relation_field_eta)
        elif _txt_reader == "attention":
            self.txt_from_img = CrossModalReader(
                cfg.dim, dec_heads, cfg.mlp_ratio, cfg.grad_checkpoint,
                q_adapter=cfg.cross_txt_q_adapter,
                q_adapter_ratio=cfg.cross_txt_q_adapter_ratio,
                q_adapter_beta=cfg.cross_txt_q_adapter_beta,
                q_adapter_threshold=cfg.cross_txt_q_adapter_threshold,
                q_adapter_steps=cfg.cross_txt_q_adapter_steps,
                q_adapter_gamma=cfg.cross_txt_q_adapter_gamma,
                norm_position=getattr(cfg, "relation_norm_position", "pre"))
        elif _txt_reader == "linear":
            # 诊断用线性 reader（§2.2.25）：源信息只经 masked mean + 一次线性映射。
            self.txt_from_img = LinearSourceReader(
                cfg.dim, dec_heads, cfg.mlp_ratio, cfg.grad_checkpoint)
        else:
            raise ValueError(
                "cross_txt_reader 只支持 attention|relation_field|linear")

        # —— 解码（共享，双向可还原）——
        dec_heads = _decoder_heads(cfg.dim)
        self.image_decoder = ImageDecoder(
            cfg.image_size, cfg.vision_patch, cfg.image_channels, cfg.dim,
            dec_heads, cfg.depth, cfg.mlp_ratio,
            backbone=cfg.backbone, attn_layers=cfg.attn_layers, grad_checkpoint=cfg.grad_checkpoint,
        )
        self.text_decoder = TextDecoder(
            vocab_size, length, cfg.dim, dec_heads, cfg.depth, cfg.mlp_ratio,
            backbone=cfg.backbone, attn_layers=cfg.attn_layers, grad_checkpoint=cfg.grad_checkpoint,
        )
        self.image_flow = None
        if float(getattr(cfg, "image_flow_weight", 0.0) or 0.0) > 0.0:
            from model.image_flow import ImageFlowDecoder
            patch_dim = cfg.vision_patch ** 2 * cfg.image_channels
            self.image_flow = ImageFlowDecoder(self.image_decoder, cfg.dim, patch_dim)

        # —— PSCO 状态依赖收缩算子（§3.7.3）：共享 Z 上的自映射，防塌缩 ——
        self.psi_layer = (
            PsiLayer(cfg.dim, cfg.psi_transient_steps, cfg.psi_scan_steps,
                     cfg.psi_delta, cfg.psi_gamma, cfg.psi_residual,
         scan_backend=cfg.scan_backend)
            if cfg.psi_enabled else None
        )

        # —— Flow Matching 速度场（§4.1）：潜空间 v_ψ，欧氏 OT 直线基线 ——
        self.velocity = (
            VelocityField(cfg.dim, cfg.flow_depth, cfg.flow_heads, cfg.mlp_ratio,
                          use_adaln=cfg.flow_adaln, grad_checkpoint=cfg.grad_checkpoint,
                          score_enabled=cfg.score_enabled)
            if cfg.flow_enabled else None
        )

        # —— 增量记忆 M̄（math.md §2.2.14）：跨 microbatch / 跨 step 的矩 (n, μ, C) 累积 ——
        #    window 尺度（每 step 重置，_reset_ac_buffer）提供 B_eff 矩估计，替代旧 _ac_buf_*
        #    拼接对 var/cov/gauss/ema_var 的矩估计；ema 尺度跨 step 持久，替代旧 _ema_var_buf_*。
        #    矩是统计量、不参与梯度，不入模型 state_dict，由 train.py 单独落盘 / 恢复。
        self.memory_bank = CumulativeMemoryBank(cfg)
        # IPR 只读诊断的 detach 有效 token 行；不参与损失，也不跨 optimizer step 保留。
        self._ac_buf_tok_i: list = []
        self._ac_buf_tok_t: list = []
        # 按内容位置 q 的只读诊断窗口：rank-local、不参与损失、不入 checkpoint。
        self._pos_diag_i = None
        self._pos_diag_t = None
        # 配对 HSIC 的当前 optimizer window：历史块 detach，当前块带梯度。
        self._paired_hsic_rows = []
        # 配对对比的当前窗口行：(image pooled, text pooled)；历史由调用方 detach。
        self._paired_contrast_rows = []
        # TGA（§2.2.19）当前窗口行：(image pooled, text pooled, teacher image,
        # teacher text)；历史学生行与教师全部 detach，每 step 清空、不入 checkpoint。
        self._teacher_cross_gram_rows = []
        # other-source 反事实排序的上一 microbatch 图像 Z/valid；每步清空。
        self._cross_cf_prev_image = None
        # C111：本 step 先前 microbatch 的 detach 图像块，最多保留配置要求的数量。
        self._cross_ms_images = []
        # C103：本 optimizer step 更早 microbatch 的 detach 序列均值。
        # 不进入 M̄、DDP 或模型 state_dict；C127 已提交 FIFO 单独落盘。
        self._pooled_mean_pr_rows = {"image": [], "text": []}
        from model.sequence_mean_bank import SequenceMeanFIFO
        self.sequence_mean_memory = SequenceMeanFIFO(
            getattr(cfg, "pooled_mean_pr_memory_capacity", 0),
            getattr(cfg, "pooled_mean_pr_memory_max_age", 0),
            row_dim=int(getattr(cfg, "dim", 0)))
        self._sequence_mean_pending = {"image": [], "text": []}
        self._native_pool_teachers = None
        self.stat_predictors = None
        _sp_w = float(getattr(cfg, "stat_pred_weight", 0.0) or 0.0)
        _sp_iw = float(getattr(cfg, "stat_pred_img_weight", 0.0) or 0.0)
        if _sp_w > 0.0 or _sp_iw > 0.0:
            from model.stat_prediction import StatBlockPredictor
            rank = int(getattr(cfg, "stat_pred_rank", 8))
            seed = int(getattr(cfg, "stat_pred_seed", 7901))
            hidden_dim = int(getattr(cfg, "stat_pred_hidden_dim", 0) or 0) or None
            predictors = {}
            if _sp_w > 0.0:
                predictors["text"] = StatBlockPredictor(rank, hidden_dim)
            if _sp_iw > 0.0:
                predictors["image"] = StatBlockPredictor(rank, hidden_dim)
            self.stat_predictors = nn.ModuleDict(predictors)
            # Fixed random orthogonal basis; never updated by optimizer/EMA.
            # CPU generation keeps initialization independent of GPU RNG.
            for mod in predictors:
                gen = torch.Generator(device="cpu").manual_seed(seed + (0 if mod == "text" else 1))
                q, _ = torch.linalg.qr(torch.randn(
                    cfg.dim, rank, generator=gen, dtype=torch.float64))
                self.register_buffer(f"stat_q_{mod}", q.float(), persistent=True)
        self.native_pool_image = None
        self.native_pool_text = None
        _tcg_w = float(getattr(cfg, "teacher_cross_gram_weight", 0.0) or 0.0)
        if _tcg_w > 0.0:
            # TGA 只读冻结 SigLIP2 pooler；非 SigLIP 前端没有教师，必须 fail-closed。
            from model.encoder import SigLIP2Frontend, SigLIPTextFrontend
            if not isinstance(self.image_online.patch_embed, SigLIP2Frontend):
                raise ValueError("teacher_cross_gram 要求 image_frontend=siglip2")
            if not isinstance(self.text_online.patch_embed, SigLIPTextFrontend):
                raise ValueError("teacher_cross_gram 要求 text_frontend=siglip2_text")
            if not cfg.freeze_vision or not cfg.freeze_text_tower:
                raise ValueError("teacher_cross_gram 要求冻结 SigLIP image/text 塔")
        _np_w = float(getattr(cfg, "native_pool_distill_weight", 0.0) or 0.0)
        _np_rw = float(getattr(cfg, "native_pool_residual_weight", 0.0) or 0.0)
        _nt_w = float(getattr(cfg, "native_token_distill_weight", 0.0) or 0.0)
        _tta_w = float(getattr(cfg, "teacher_token_anchor_weight", 0.0) or 0.0)
        _tgt_w = 1.0 if bool(getattr(cfg, "teacher_global_token", False)) else 0.0
        self._native_pool_pending = {} if _np_rw > 0.0 else None
        if _tta_w <= 0.0:
            self.teacher_token_proj = None
        if _tgt_w <= 0.0:
            self.teacher_global_proj = None
        self.teacher_global_predictor = None
        self.teacher_global_pred_queue = None
        _tgp_w = float(getattr(cfg, "teacher_global_pred_weight", 0.0) or 0.0)
        _tgp_anti_w = float(
            getattr(cfg, "teacher_global_pred_anti_weight", 0.0) or 0.0)
        if _tgp_anti_w > 0.0 and _tgp_w <= 0.0:
            raise ValueError(
                "teacher_global_pred_anti_weight>0 需要 teacher_global_pred_weight>0")
        if _tgp_w > 0.0 and _tgt_w <= 0.0:
            raise ValueError(
                "teacher_global_pred_weight>0 需要 teacher_global_token=True")
        if _np_w > 0.0 or _np_rw > 0.0 or _nt_w > 0.0 or _tta_w > 0.0 or _tgt_w > 0.0:
            from model.encoder import SigLIP2Frontend, SigLIPTextFrontend
            if not isinstance(self.image_online.patch_embed, SigLIP2Frontend):
                raise ValueError("native pool distill 当前要求 image_frontend=siglip2")
            if not isinstance(self.text_online.patch_embed, SigLIPTextFrontend):
                raise ValueError("native pool distill 当前要求 text_frontend=siglip2_text")
            if not cfg.freeze_vision or not cfg.freeze_text_tower:
                raise ValueError("native pool distill 要求冻结 SigLIP 塔以共享教师")
            teacher_dim = int(self.image_online.patch_embed.vision.config.hidden_size)
            if teacher_dim != int(self.text_online.patch_embed.text.config.hidden_size):
                raise ValueError("image/text native pooler 维度必须一致")
            self.native_pool_image = nn.Linear(cfg.dim, teacher_dim, bias=False)
            if bool(getattr(cfg, "native_pool_shared_adapter", False)):
                # §2.2.29(b)：共享同一适配器对象；两个属性指向同一模块，
                # parameters() 去重，state_dict 保留两个键但共享存储。
                self.native_pool_text = self.native_pool_image
            else:
                self.native_pool_text = nn.Linear(cfg.dim, teacher_dim, bias=False)
            if _tta_w > 0.0:
                if int(cfg.dim) > teacher_dim:
                    raise ValueError(
                        "teacher_token_anchor 需要 cfg.dim <= teacher hidden；"
                        "否则固定投影没有正交行")
                # §2.2.29：固定共享 R（行正交 × sqrt(D/d)），把教师 token 投到
                # 共同 Z 空间；不学习，避免适配器吸收。种子独立于训练 seed。
                gen = torch.Generator(device="cpu").manual_seed(
                    int(getattr(cfg, "teacher_token_anchor_seed", 20261211)))
                q, _ = torch.linalg.qr(torch.randn(
                    teacher_dim, cfg.dim, generator=gen, dtype=torch.float64))
                self.register_buffer(
                    "teacher_token_proj",
                    q.float().t() * (teacher_dim / int(cfg.dim)) ** 0.5,
                    persistent=True)
            if _tgt_w > 0.0:
                if int(cfg.dim) > teacher_dim:
                    raise ValueError(
                        "teacher_global_token 需要 cfg.dim <= teacher hidden")
                # §2.2.30：固定共享 JL 投影，把最终教师 pooler 投到共同 d；
                # 全局 token 不学习，对齐由构造保证。
                ggen = torch.Generator(device="cpu").manual_seed(
                    int(getattr(cfg, "teacher_global_token_seed", 20261211)))
                gq, _ = torch.linalg.qr(torch.randn(
                    teacher_dim, cfg.dim, generator=ggen, dtype=torch.float64))
                self.register_buffer(
                    "teacher_global_proj",
                    gq.float().t() * (teacher_dim / int(cfg.dim)) ** 0.5,
                    persistent=True)
            if _tgp_w > 0.0:
                # §2.2.32：共享 predictor，把内容池化映射到配对模态的教师 g。
                _h = int(getattr(cfg, "teacher_global_pred_hidden", 512))
                if _h < 1:
                    raise ValueError("teacher_global_pred_hidden 必须 >=1")
                self.teacher_global_predictor = nn.Sequential(
                    nn.Linear(cfg.dim, _h), nn.GELU(), nn.Linear(_h, cfg.dim))
                if _tgp_anti_w > 0.0:
                    # §2.2.34：q 的 FIFO 队列，用于 B=1 下的样本级 VICReg。
                    from .sample_contrast import SampleQueue
                    _qcap = int(getattr(cfg, "teacher_global_pred_anti_queue", 512))
                    if _qcap < 2:
                        raise ValueError("teacher_global_pred_anti_queue 必须 >=2")
                    self.teacher_global_pred_queue = SampleQueue(_qcap, cfg.dim)
            if _np_rw > 0.0:
                if not 0.0 < float(getattr(cfg, "native_pool_residual_alpha", 0.1)) <= 1.0:
                    raise ValueError("native_pool_residual_alpha 必须在 (0,1]")
                for mod in ("image", "text"):
                    self.register_buffer(f"np_z_mean_{mod}", torch.zeros(cfg.dim))
                    self.register_buffer(f"np_proj_mean_{mod}", torch.zeros(teacher_dim))
                    self.register_buffer(f"np_teacher_mean_{mod}", torch.zeros(teacher_dim))
                    self.register_buffer(
                        f"np_mean_initialized_{mod}", torch.zeros((), dtype=torch.bool))
        # 逐样本跨模态教师蒸馏（§2.2.20）；两个线性适配器只用于损失侧。
        self.cross_pool_distill = None
        self._cpd_text_pending = None
        _cpd_w = float(getattr(cfg, "cross_pool_distill_weight", 0.0) or 0.0)
        if _cpd_w > 0.0:
            from model.encoder import SigLIP2Frontend, SigLIPTextFrontend
            if not isinstance(self.image_online.patch_embed, SigLIP2Frontend):
                raise ValueError("cross_pool_distill 要求 image_frontend=siglip2")
            if not isinstance(self.text_online.patch_embed, SigLIPTextFrontend):
                raise ValueError("cross_pool_distill 要求 text_frontend=siglip2_text")
            if not cfg.freeze_vision or not cfg.freeze_text_tower:
                raise ValueError("cross_pool_distill 要求冻结 SigLIP image/text 塔")
            if _np_rw <= 0.0:
                raise ValueError(
                    "cross_pool_distill 中心化复用 native_pool_residual 的 M̄ 均值；"
                    "请同时启用 native_pool_residual_weight>0")
            image_teacher_dim = int(
                self.image_online.patch_embed.vision.config.hidden_size)
            text_teacher_dim = int(
                self.text_online.patch_embed.text.config.hidden_size)
            from model.cross_pool_distill import CrossPoolDistill
            self.cross_pool_distill = CrossPoolDistill(
                cfg.dim, image_teacher_dim, text_teacher_dim)
            if bool(getattr(cfg, "native_pool_text_last_nomask", False)):
                # C229: CPD's centered text target must not subtract the mean
                # of a different (valid-mask) teacher coordinate.
                self.register_buffer(
                    "cpd_text_nomask_teacher_mean", torch.zeros(text_teacher_dim))
                self.register_buffer(
                    "cpd_text_nomask_mean_initialized", torch.zeros((), dtype=torch.bool))
                self._cpd_text_pending = []
        # 冻结教师记忆检索蒸馏（§2.2.21）；记忆是 persistent buffer。
        self.teacher_memory_distill = None
        _tmd_w = float(getattr(cfg, "teacher_memory_distill_weight", 0.0) or 0.0)
        if _tmd_w > 0.0:
            from model.encoder import SigLIP2Frontend, SigLIPTextFrontend
            if not isinstance(self.image_online.patch_embed, SigLIP2Frontend):
                raise ValueError("teacher_memory_distill 要求 image_frontend=siglip2")
            if not isinstance(self.text_online.patch_embed, SigLIPTextFrontend):
                raise ValueError("teacher_memory_distill 要求 text_frontend=siglip2_text")
            if not cfg.freeze_vision or not cfg.freeze_text_tower:
                raise ValueError("teacher_memory_distill 要求冻结 SigLIP image/text 塔")
            capacity = int(getattr(cfg, "teacher_memory_capacity", 64))
            min_size = int(getattr(cfg, "teacher_memory_min_size", 8))
            if capacity < 2 or min_size < 1 or min_size > capacity:
                raise ValueError("teacher_memory_capacity/min_size 非法")
            image_teacher_dim = int(
                self.image_online.patch_embed.vision.config.hidden_size)
            text_teacher_dim = int(
                self.text_online.patch_embed.text.config.hidden_size)
            from model.teacher_memory_distill import TeacherFeatureMemory
            self.teacher_memory_distill = TeacherFeatureMemory(
                capacity, cfg.dim, image_teacher_dim, text_teacher_dim)
        if getattr(cfg, "share_frontend_proj", False):
            self._tie_shared_frontend_projs()

    def _apply_frontend_proj_kind(self, encoder, seed):
        """按 cfg.frontend_proj_kind 替换 SigLIP patch_embed.proj。

        linear_iso 用冻结线性等距 W（WᵀW=I）保留教师内积；mlp 保持原状。
        只处理 SigLIP 前端；其他前端静默跳过。
        """
        kind = str(getattr(self.cfg, "frontend_proj_kind", "mlp"))
        if kind == "mlp":
            return
        if kind != "linear_iso":
            raise ValueError("frontend_proj_kind 只支持 mlp|linear_iso")
        from model.encoder import SigLIP2Frontend, SigLIPTextFrontend
        front = getattr(encoder, "patch_embed", None)
        if isinstance(front, SigLIP2Frontend):
            in_dim = int(front.vision.config.hidden_size)
        elif isinstance(front, SigLIPTextFrontend):
            in_dim = int(front.text.config.hidden_size)
        else:
            return
        proj = getattr(front, "proj", None)
        if proj is None:
            raise ValueError("linear_iso 需要 SigLIP patch_embed.proj")
        if isinstance(proj, nn.Linear):
            out_dim = int(proj.out_features)
        else:
            out_dim = int(proj[-1].out_features)
        from model.isometric_proj import make_isometric_linear
        front.proj = make_isometric_linear(in_dim, out_dim, seed)

    def _tie_shared_frontend_projs(self):
        """share_frontend_proj 时把 text 的在线/目标/锚前端投影指向 image 的同一对象。

        加载旧 ckpt 时 image/text 可能各有一份投影权重；这里统一保留 image
        副本，避免两个对象在 EMA/冻结路径上再次分叉。只处理 SigLIP 前端的
        patch_embed.proj；其他前端/缺失模块静默跳过。
        """
        if not getattr(self.cfg, "share_frontend_proj", False):
            return
        for img_name, txt_name in (
                ("image_online", "text_online"),
                ("image_target", "text_target"),
                ("anchor_image", "anchor_text")):
            img_mod = getattr(self, img_name, None)
            txt_mod = getattr(self, txt_name, None)
            if img_mod is None or txt_mod is None:
                continue
            img_front = getattr(img_mod, "patch_embed", None)
            txt_front = getattr(txt_mod, "patch_embed", None)
            if img_front is None or txt_front is None:
                continue
            img_proj = getattr(img_front, "proj", None)
            if img_proj is not None and getattr(txt_front, "proj", None) is not None:
                txt_front.proj = img_proj

    def _reset_ac_buffer(self):
        """清空本 optimizer step 的 M̄ window 与只读诊断缓冲。

        token/位置缓冲只在完整诊断步更新；ema / calib 尺度跨 step 持久，不在此重置。
        """
        self.memory_bank.reset_window()
        self._ac_buf_tok_i = []
        self._ac_buf_tok_t = []
        self._pos_diag_i = None
        self._pos_diag_t = None
        self._paired_hsic_rows = []
        self._paired_contrast_rows = []
        self._teacher_cross_gram_rows = []
        self._sample_pending = {"image": [], "text": []}
        self._sample_step_rows = {"image": [], "text": []}
        self._teacher_key_pending = {
            "g_image": [], "g_text": [], "q_image": [], "q_text": []}
        self._frozen_bank_pending = {"image": [], "text": []}
        self._teacher_memory_pending = []
        self._cross_cf_prev_image = None
        self._cross_ms_images = []
        self._pooled_mean_pr_rows = {"image": [], "text": []}
        self._sequence_mean_pending = {"image": [], "text": []}
        self._native_pool_teachers = None
        if self._native_pool_pending is not None:
            self._native_pool_pending = {}
        if self._cpd_text_pending is not None:
            self._cpd_text_pending = []

    def retract_text_head_polar(self) -> dict:
        """C196：把在线文本 head 的 W 替换为极分解 UVᵀ。

        必须在 ``optimizer.step()`` 之后、target EMA 之前调用。SVD 在 fp32
        no_grad 下执行；Adam 的 exp_avg/exp_avg_sq 不重置，因此下一步的一阶/
        二阶矩仍对应回拉前的梯度。只支持普通 2D ``nn.Linear``。
        """
        if not bool(getattr(self.cfg, "text_head_polar_retract", False)):
            return {}
        head = self.text_online.head
        weight = getattr(head, "weight", None)
        if weight is None or weight.ndim != 2:
            raise ValueError("text_head_polar_retract 需要普通 2D text head.weight")
        if not weight.requires_grad:
            raise ValueError("text_head_polar_retract 与 freeze_text_head 不能同时使用")
        with torch.no_grad():
            w = weight.detach().float()
            u, _s, vh = torch.linalg.svd(w, full_matrices=False)
            projected = (u @ vh).to(dtype=weight.dtype)
            before = float((w @ w.t() - torch.eye(w.shape[0], device=w.device)).abs().max())
            weight.copy_(projected)
            after = float((weight.detach().float() @ weight.detach().float().t()
                           - torch.eye(w.shape[0], device=w.device)).abs().max())
        return {"before_gram_max_err": before, "after_gram_max_err": after}

    def commit_sample_queue(self):
        """optimizer step 后把本 step 的全局 pooled Z 行提交到 B=1 FIFO 队列。

        pending 由前向按 microbatch 累积，保存的是 rank-major 的全局行；所有 rank
        提交相同顺序，队列因此保持一致。eval/推理不调用本函数。
        """
        if self.sample_queue_image is None:
            return
        if self.hard_pair_token_bank is not None:
            hp = self._hard_pair_pending
            if hp.get("tokens"):
                tokens = torch.cat(hp["tokens"], dim=0)
                valid = torch.cat(hp["valid"], dim=0)
                keys = torch.cat(hp["keys"], dim=0)
                teacher = None
                if hp.get("teacher"):
                    teacher = torch.cat(hp["teacher"], dim=0)
                    if int(teacher.size(0)) != int(tokens.size(0)):
                        teacher = None
                self.hard_pair_token_bank.update(tokens, valid, keys, teacher)
            self._hard_pair_pending = {
                "tokens": [], "valid": [], "keys": [], "teacher": []}
        if self.hard_pair_text_token_bank is not None:
            hpt = self._hard_pair_text_pending
            if hpt.get("tokens"):
                tokens = torch.cat(hpt["tokens"], dim=0)
                valid = torch.cat(hpt["valid"], dim=0)
                keys = torch.cat(hpt["keys"], dim=0)
                teacher = None
                if hpt.get("teacher"):
                    teacher = torch.cat(hpt["teacher"], dim=0)
                    if int(teacher.size(0)) != int(tokens.size(0)):
                        teacher = None
                self.hard_pair_text_token_bank.update(
                    tokens, valid, keys, teacher)
            self._hard_pair_text_pending = {
                "tokens": [], "valid": [], "keys": [], "teacher": []}
        if getattr(self, "conditional_memory", None) is not None:
            rows_i = self._sample_pending.get("image") or []
            rows_t = self._sample_pending.get("text") or []
            if rows_i and rows_t:
                ii = torch.cat(rows_i, dim=0)
                tt = torch.cat(rows_t, dim=0)
                n = min(int(ii.size(0)), int(tt.size(0)))
                if n > 0:
                    ta = self._teacher_audit_pending
                    ta_ready = (
                        bool(ta.get("teacher_image")) and bool(ta.get("teacher_text"))
                        and bool(ta.get("student_image")) and bool(ta.get("student_text")))
                    if ta_ready:
                        ti = torch.cat(ta["teacher_image"], dim=0)
                        ttg = torch.cat(ta["teacher_text"], dim=0)
                        si = torch.cat(ta["student_image"], dim=0)
                        st = torch.cat(ta["student_text"], dim=0)
                        if min(int(ti.size(0)), int(ttg.size(0)),
                               int(si.size(0)), int(st.size(0))) >= n:
                            self.conditional_memory.update(
                                ii[:n], tt[:n],
                                teacher_image=ti[:n], teacher_text=ttg[:n],
                                student_image=si[:n], student_text=st[:n])
                        else:
                            self.conditional_memory.update(ii[:n], tt[:n])
                    else:
                        self.conditional_memory.update(ii[:n], tt[:n])
            self._sample_pending["image"] = []
            self._sample_pending["text"] = []
            self._teacher_audit_pending = {
                "teacher_image": [], "teacher_text": [],
                "student_image": [], "student_text": []}
            return
        for mod, queue in (("image", self.sample_queue_image),
                          ("text", self.sample_queue_text)):
            rows = self._sample_pending.get(mod) or []
            if rows:
                queue.enqueue(torch.cat(rows, dim=0))
            self._sample_pending[mod] = []

    def commit_teacher_key_queue(self):
        """optimizer step 后提交 §2.2.36 的教师 g 与投影 query 行。

        key 队列保存冻结教师 g，query 队列只用于中心化均值；两者都只在训练
        前向中累积，eval/推理不调用本函数。
        """
        if self.teacher_key_head is None and self.token_readout_image is None:
            self._teacher_key_pending = {
                "g_image": [], "g_text": [], "q_image": [], "q_text": []}
            return
        for name, queue in (
                ("g_image", self.teacher_key_queue_image),
                ("g_text", self.teacher_key_queue_text),
                ("q_image", self.teacher_key_q_queue_image),
                ("q_text", self.teacher_key_q_queue_text)):
            rows = self._teacher_key_pending.get(name) or []
            if rows:
                queue.enqueue(torch.cat(rows, dim=0))
            self._teacher_key_pending[name] = []

    def commit_frozen_bank_queue(self):
        """optimizer step 后提交 §2.2.36 4f / §2.2.38 的原始教师 pooled 特征行。"""
        if self.frozen_bank_head is None:
            self._frozen_bank_pending = {"image": [], "text": []}
            return
        for mod, queue in (("image", self.frozen_bank_queue_image),
                           ("text", self.frozen_bank_queue_text)):
            rows = self._frozen_bank_pending.get(mod) or []
            if rows:
                queue.enqueue(torch.cat(rows, dim=0))
            self._frozen_bank_pending[mod] = []

    def commit_teacher_memory(self):
        """optimizer step 后把本 step 的配对学生/教师行提交到冻结教师记忆。"""
        if self.teacher_memory_distill is None:
            self._teacher_memory_pending = []
            return
        rows = self._teacher_memory_pending
        if rows:
            self.teacher_memory_distill.enqueue(
                torch.cat([r[0] for r in rows], dim=0),
                torch.cat([r[1] for r in rows], dim=0),
                torch.cat([r[2] for r in rows], dim=0),
                torch.cat([r[3] for r in rows], dim=0))
        self._teacher_memory_pending = []

    def commit_sequence_mean_memory(self, step):
        """Commit this optimizer step's detached means after a successful update."""
        if not self.sequence_mean_memory.enabled:
            self._sequence_mean_pending = {"image": [], "text": []}
            return
        self.sequence_mean_memory.commit(self._sequence_mean_pending, step)
        self._sequence_mean_pending = {"image": [], "text": []}

    def commit_native_pool_means(self):
        """optimizer step 后提交本 step 的 pooled 均值（C43，DEV §2.2.16-c43）。

        pending 只保存 detach 的逐模态 sum/count；DDP 先归约再更新 fp32 buffer。
        首步直接赋值，之后按 cfg.native_pool_residual_alpha 做 EMA。未提交的步内
        pending 不入 checkpoint，resume 从上次已提交均值继续，不伪造精确窗口。
        """
        if not self._native_pool_pending:
            return
        import torch.distributed as dist
        keys = sorted(self._native_pool_pending)
        if dist.is_available() and dist.is_initialized():
            for key in keys:
                for tensor in self._native_pool_pending[key]:
                    dist.all_reduce(tensor)
        alpha = float(getattr(self.cfg, "native_pool_residual_alpha", 0.1))
        for key in keys:
            sum_z, sum_proj, sum_teacher, count = self._native_pool_pending[key]
            if float(count) <= 0:
                continue
            values = (sum_z / count, sum_proj / count, sum_teacher / count)
            initialized = getattr(self, f"np_mean_initialized_{key}")
            for kind, value in zip(("z", "proj", "teacher"), values):
                buffer = getattr(self, f"np_{kind}_mean_{key}")
                value = value.to(device=buffer.device, dtype=torch.float32)
                if bool(initialized.item()):
                    buffer.mul_(1.0 - alpha).add_(value, alpha=alpha)
                else:
                    buffer.copy_(value)
            initialized.fill_(True)
        self._native_pool_pending = {}
        self.commit_cpd_text_nomask_mean()

    def commit_cpd_text_nomask_mean(self):
        """Commit the separate no-mask CPD text-teacher EMA once per step."""
        if not self._cpd_text_pending:
            return
        import torch.distributed as dist
        pending = torch.stack([row[0] for row in self._cpd_text_pending]).sum(dim=0)
        count = torch.stack([row[1] for row in self._cpd_text_pending]).sum()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(pending)
            dist.all_reduce(count)
        if float(count.item()) > 0:
            value = (pending / count).to(
                device=self.cpd_text_nomask_teacher_mean.device,
                dtype=torch.float32)
            alpha = float(getattr(self.cfg, "native_pool_residual_alpha", 0.1))
            if bool(self.cpd_text_nomask_mean_initialized.item()):
                self.cpd_text_nomask_teacher_mean.mul_(1.0 - alpha).add_(
                    value, alpha=alpha)
            else:
                self.cpd_text_nomask_teacher_mean.copy_(value)
            self.cpd_text_nomask_mean_initialized.fill_(True)
        self._cpd_text_pending = []

    def forward(self, img, txt, pad_id=None, mask_id=None, step=None, total_steps=None,
                mode="pretrain", drift=None, mbar_delta=None, diagnostics=True,
                return_contrib=False, return_weighted=False, global_micro_step=None,
                region_meta=None, joint_window_recorder=None):
        """训练前向。mode="pretrain"：编码→对齐/推理→解码（§2-§5）；
        mode="flow"：只训速度场 v_ψ（§4.2(e)），冻结 E_ξ/E_θ，仅 velocity 产生梯度。

        包成 model(...) 使 loss 出自 model.forward，从而能被
        torch.nn.parallel.DistributedDataParallel 正确包裹并同步梯度（直接调用
        image_online/text_decoder 等子模块会绕过 DDP 梯度同步）。
        """
        if mode == "flow":
            return self._forward_flow(img, txt, pad_id=pad_id)
        from training.losses import forward_losses

        return forward_losses(self, img, txt, pad_id, mask_id, step=step,
                              total_steps=total_steps, drift=drift, mbar_delta=mbar_delta,
                              diagnostics=diagnostics, return_contrib=return_contrib,
                              return_weighted=return_weighted,
                              global_micro_step=global_micro_step,
                              region_meta=region_meta,
                              joint_window_recorder=joint_window_recorder)

    def _forward_flow(self, img, txt, pad_id=None):
        """Flow 阶段：冻结 online 条件与目标分布，只训练速度场。"""
        if self.velocity is None:
            raise ValueError("Flow 阶段需要 flow_enabled=True（模型未启用速度场 v_ψ）。")
        with torch.no_grad():
            img_tgt, valid_i = self.image_target(img)
            txt_tgt, valid_t = self.text_target(txt, pad_id=pad_id)
            img_cond, _ = self.image_online(img)
            txt_cond, _ = self.text_online(txt, pad_id=pad_id)
        flow = (flow_loss(self.velocity, img_tgt, target_valid=valid_i)
                + flow_loss(self.velocity, txt_tgt, target_valid=valid_t))
        flow_cond = torch.zeros((), device=img_tgt.device)
        if self.cfg.flow_cond_enabled:
            flow_cond = (
                conditional_flow_loss(self.velocity, txt_cond, img_tgt,
                                      source_valid=valid_t, target_valid=valid_i)
                + conditional_flow_loss(self.velocity, img_cond, txt_tgt,
                                        source_valid=valid_i, target_valid=valid_t)
            )
        loss = self.cfg.flow_weight * flow + self.cfg.flow_cond_weight * flow_cond
        # 与 pretrain 分支一致返回三元组 (loss, parts, stats)；flow 阶段暂无额外诊断统计。
        return loss, {"flow": flow, "flow_cond": flow_cond}, {}

    def load_state_dict_for_restore(self, state_dict, *, strict=True):
        """恢复在线权重，兼容 compile / DDP 与旧版重复共享主干 checkpoint。

        ``torch.compile`` 会给被编译子模块加 ``_orig_mod.``，DDP 会在最外层加
        ``module.``。保存时统一规范化，加载旧产物时也先规范化。旧 checkpoint
        可能省略 target/anchor，这些键允许缺失并由调用方重建；share_trunk 下
        W3b 前各模态的 ``encoder.*`` 旧主干键会被显式拒绝；当前 share_trunk
        下各模态的 ``core.*`` 是共享核心别名，加载时过滤并允许缺失。其余键必须匹配。
        """
        normalized = normalize_state_dict_keys(state_dict)
        legacy_markers = (
            ".encoder.blocks.", ".encoder.norm.", "image_predictor.", "text_predictor.",
            "cls_readout.", "align.projector.", "attn_pool.query",
        )
        legacy = [k for k in normalized if any(marker in k for marker in legacy_markers)]
        if legacy:
            raise RuntimeError(
                "检测到 W3b 之前的旧编码器/预测器/pooled checkpoint；新结构不承诺权重迁移。"
                f"请使用旧代码评估或作为新运行初始化。示例: {legacy[:5]}"
            )
        if self.cfg.share_trunk:
            normalized = {
                k: v for k, v in normalized.items()
                if not k.startswith(("image_online.core.", "text_online.core.",
                                     "image_target.core.", "text_target.core.",
                                     "anchor_text.core."))
            }
        else:
            # share_trunk=True 的 init ckpt 只保存 shared_online.*；切到
            # share_trunk=False 做对照时，把它复制到两个模态 core，而不是把
            # 整批 shared_online 当作 unexpected key 拒绝。
            shared_core = {
                k: v for k, v in normalized.items()
                if k.startswith("shared_online.")}
            if shared_core:
                for target in ("image_online.core.", "text_online.core."):
                    for key, value in shared_core.items():
                        new_key = target + key[len("shared_online."):]
                        normalized.setdefault(new_key, value.clone())
                normalized = {
                    k: v for k, v in normalized.items()
                    if not k.startswith("shared_online.")}
            # EMA target core 同理：shared_target.* 是两模态 target core 的冻结副本。
            # 不能依赖 restore_missing_targets_from_online：share_trunk=True 的 ckpt
            # 仍保存 image_target.patch_embed.*，只看前缀会误判 target 已完整，
            # 导致 target core 停在随机初始化（P0 阶梯 share_trunk=0 曾因此被污染）。
            shared_target_core = {
                k: v for k, v in normalized.items()
                if k.startswith("shared_target.")}
            if shared_target_core:
                for target in ("image_target.core.", "text_target.core."):
                    for key, value in shared_target_core.items():
                        new_key = target + key[len("shared_target."):]
                        normalized.setdefault(new_key, value.clone())
                normalized = {
                    k: v for k, v in normalized.items()
                    if not k.startswith("shared_target.")}
            # 冻结 f0 锚点：share_trunk=True 只保存 anchor_image.core（文本锚复用同一
            # 核心）；切到 share_trunk=False 时文本锚必须拿到同一份，不能留随机初始化。
            if getattr(self, "anchor_text", None) is not None:
                anchor_core = {
                    k: v for k, v in normalized.items()
                    if k.startswith("anchor_image.core.")}
                for key, value in anchor_core.items():
                    normalized.setdefault(
                        "anchor_text.core." + key[len("anchor_image.core."):],
                        value.clone())
        # reader 原语之间不承诺权重迁移：linear / attention / relation_field 的
        # txt_from_img 参数语义与形状不同，检测到 ckpt 不是当前原语时整块丢弃，
        # 由当前初始化重建；只有同一原语才逐键恢复。
        _reader_prefix = {
            "attention": "txt_from_img.qkv.",
            "relation_field": "txt_from_img.a.0.",
            "linear": "txt_from_img.source_proj.",
        }[str(getattr(self.cfg, "cross_txt_reader", "attention"))]
        _txt_reader_mismatch = (
            any(k.startswith("txt_from_img.") for k in normalized)
            and not any(k.startswith(_reader_prefix) for k in normalized))
        if _txt_reader_mismatch:
            normalized = {
                k: v for k, v in normalized.items()
                if not k.startswith("txt_from_img.")}
        # 显式关闭样本级头/队列时，旧 checkpoint 的对应键不参与当前模型；
        # anti-only（head=None, queue!=None）仍须恢复队列统计。
        _drop_prefixes = []
        _sample_head_mismatch = False
        _sample_pool_missing = False
        _sample_pool_mismatch = False
        if getattr(self, "native_pool_image", None) is None:
            # NP 蒸馏关闭时（例如 P0 阶梯臂），旧 ckpt 的适配器键不属于当前模型。
            _drop_prefixes.extend(("native_pool_image.", "native_pool_text."))
        if getattr(self, "native_pool_text", None) is None:
            _drop_prefixes.append("native_pool_text.")
        if getattr(self, "sample_contrast", None) is None:
            _drop_prefixes.append("sample_contrast.")
        else:
            # 投影头类型/共享方式变化时参数名与语义不同（MLP net.0.* vs 线性
            # net.weight；shared_proj vs image_proj/text_proj），整块丢弃并由
            # 当前初始化重建，不把旧头权重塞进新结构。
            _cur_head_keys = prefixed_module_keys(self.sample_contrast, "sample_contrast.")
            _ckpt_head_keys = {
                k for k in normalized if k.startswith("sample_contrast.")}
            if _ckpt_head_keys and not (_ckpt_head_keys & _cur_head_keys):
                _drop_prefixes.append("sample_contrast.")
                _sample_head_mismatch = True
        if getattr(self, "sample_queue_image", None) is None:
            _drop_prefixes.extend(("sample_queue_image.", "sample_queue_text."))
        if getattr(self, "conditional_memory", None) is None:
            _drop_prefixes.append("conditional_memory.")
        if getattr(self, "hard_pair_token_bank", None) is None:
            _drop_prefixes.append("hard_pair_token_bank.")
        if getattr(self, "hard_pair_text_token_bank", None) is None:
            _drop_prefixes.append("hard_pair_text_token_bank.")
        if getattr(self, "teacher_key_head", None) is None:
            _drop_prefixes.append("teacher_key_head.")
            _drop_prefixes.extend((
                "teacher_key_queue_image.", "teacher_key_queue_text.",
                "teacher_key_q_queue_image.", "teacher_key_q_queue_text."))
        else:
            _cur_tk_keys = prefixed_module_keys(self.teacher_key_head, "teacher_key_head.")
            _ckpt_tk_keys = {
                k for k in normalized if k.startswith("teacher_key_head.")}
            if _ckpt_tk_keys and not (_ckpt_tk_keys & _cur_tk_keys):
                _drop_prefixes.append("teacher_key_head.")
        if getattr(self, "frozen_bank_head", None) is None:
            _drop_prefixes.append("frozen_bank_head.")
            _drop_prefixes.extend((
                "frozen_bank_queue_image.", "frozen_bank_queue_text."))
        else:
            _cur_fb_keys = prefixed_module_keys(self.frozen_bank_head, "frozen_bank_head.")
            _ckpt_fb_keys = {
                k for k in normalized if k.startswith("frozen_bank_head.")}
            if _ckpt_fb_keys and not (_ckpt_fb_keys & _cur_fb_keys):
                _drop_prefixes.append("frozen_bank_head.")
        if getattr(self, "caption_bow_head", None) is None:
            _drop_prefixes.append("caption_bow_head.")
        else:
            _cur_bow = prefixed_module_keys(self.caption_bow_head, "caption_bow_head.")
            _bow_shapes = {
                k: tuple(v.shape) for k, v in self.caption_bow_head.state_dict().items()}
            _bow_mismatch = any(
                k.startswith("caption_bow_head.") and (
                    k not in _cur_bow
                    or k[len("caption_bow_head."):] not in _bow_shapes
                    or tuple(v.shape) != _bow_shapes[k[len("caption_bow_head."):]])
                for k, v in normalized.items())
            if _bow_mismatch:
                _drop_prefixes.append("caption_bow_head.")
        if getattr(self, "sample_pool", None) is None:
            _drop_prefixes.append("sample_pool.")
        else:
            _cur_pool = prefixed_module_keys(self.sample_pool, "sample_pool.")
            _ckpt_pool = {k: v for k, v in normalized.items()
                          if k.startswith("sample_pool.")}
            if not _ckpt_pool:
                _sample_pool_missing = True
            else:
                _cur_shapes = {
                    k: tuple(v.shape) for k, v in self.sample_pool.state_dict().items()}
                _shape_mismatch = any(
                    k not in _cur_pool
                    or k[len("sample_pool."):] not in _cur_shapes
                    or tuple(v.shape) != _cur_shapes[k[len("sample_pool."):]]
                    for k, v in _ckpt_pool.items())
                if _shape_mismatch:
                    # mean/attn/crossattn 以及 query 数、rank、heads 变化时，
                    # 整块从当前初始化重建，避免只加载恰好同名的部分参数。
                    _drop_prefixes.append("sample_pool.")
                    _sample_pool_mismatch = True
        if getattr(self, "cross_pool_distill", None) is None:
            _drop_prefixes.append("cross_pool_distill.")
        if getattr(self, "teacher_memory_distill", None) is None:
            _drop_prefixes.append("teacher_memory_distill.")
        if getattr(self, "teacher_token_proj", None) is None:
            # 未启用 §2.2.29 时，旧 ckpt 的固定投影 buffer 不属于当前模型。
            _drop_prefixes.append("teacher_token_proj")
        if getattr(self, "teacher_global_proj", None) is None:
            # 未启用 §2.2.30 时，旧 ckpt 的全局 token 投影 buffer 不属于当前模型。
            _drop_prefixes.append("teacher_global_proj")
        if getattr(self, "teacher_global_predictor", None) is None:
            # §2.2.32 predictor 只在权重>0 时创建。
            _drop_prefixes.append("teacher_global_predictor.")
        if getattr(self, "teacher_global_pred_queue", None) is None:
            # §2.2.34 q 队列只在 anti 权重>0 时创建。
            _drop_prefixes.append("teacher_global_pred_queue.")
        if getattr(self, "np_mean_initialized_image", None) is None:
            # C43 残差关闭时，旧 ckpt 的四个运行均值 buffer 不属于当前模型。
            _drop_prefixes.extend((
                "np_z_mean_", "np_proj_mean_", "np_teacher_mean_",
                "np_mean_initialized_"))
        if getattr(self.cfg, "share_frontend_proj", False):
            # 共享投影时只保留 image 副本；text 的独立投影键在 tie 后已无对象。
            _drop_prefixes.extend((
                "text_online.patch_embed.proj.",
                "text_target.patch_embed.proj.",
                "anchor_text.patch_embed.proj.",
            ))
        if getattr(self.cfg, "frontend_proj_kind", "mlp") == "linear_iso":
            # linear_iso 由固定 seed 的 QR 确定性生成；旧 MLP ckpt 的投影键
            # 形状不同，必须丢弃并允许 Linear 投影缺失，不能把 MLP 权重塞进 Linear。
            _drop_prefixes.extend((
                "image_online.patch_embed.proj.",
                "text_online.patch_embed.proj.",
                "image_target.patch_embed.proj.",
                "text_target.patch_embed.proj.",
                "anchor_image.patch_embed.proj.",
                "anchor_text.patch_embed.proj.",
            ))
        if _drop_prefixes:
            normalized = {
                k: v for k, v in normalized.items()
                if not k.startswith(tuple(_drop_prefixes))
            }
        self._sigma_embed_migrated_from_time = False
        velocity = getattr(self, "velocity", None)
        if (velocity is not None and getattr(velocity, "score_enabled", False)
                and not any(k.startswith("velocity.sigma_embed.") for k in normalized)
                and any(k.startswith("velocity.time_embed.") for k in normalized)):
            # 旧 checkpoint 只有 time_embed。复制其权重作为 sigma_embed 的确定性初始化，
            # 仅用于恢复旧 score 分支在加载瞬间的条件映射；此后二者独立训练。
            for key, value in list(normalized.items()):
                if key.startswith("velocity.time_embed."):
                    sigma_key = "velocity.sigma_embed." + key[len("velocity.time_embed."):]
                    normalized[sigma_key] = value.clone()
            self._sigma_embed_migrated_from_time = True
        result = self.load_state_dict(normalized, strict=False)
        allowed_missing = ("image_target.", "text_target.", "shared_target.",
                           "anchor_image.", "anchor_text.",
                           "cross_pool_distill.",
                           "teacher_memory_distill.",
                           "sample_contrast.", "sample_queue_image.",
                           "sample_queue_text.")
        if getattr(self, "conditional_memory", None) is not None:
            # §2.2.37 条件记忆是新增运行状态；从旧 checkpoint 初始化时从空 bank 开始。
            allowed_missing += ("conditional_memory.",)
        if getattr(self, "hard_pair_token_bank", None) is not None:
            # token replay 同样只属于当前实验运行状态，旧 ckpt 不包含历史源 token。
            allowed_missing += ("hard_pair_token_bank.",)
        if getattr(self, "hard_pair_text_token_bank", None) is not None:
            allowed_missing += ("hard_pair_text_token_bank.",)
        if (getattr(self, "teacher_key_head", None) is not None
                or getattr(self, "token_readout_image", None) is not None):
            # §2.2.36/§2.2.39 头、token 读出与队列是新模块；旧 ckpt 从当前初始化/空队列开始。
            allowed_missing += ("teacher_key_head.",
                                "token_readout_image.", "token_readout_text.",
                                "teacher_key_queue_image.", "teacher_key_queue_text.",
                                "teacher_key_q_queue_image.", "teacher_key_q_queue_text.")
        if getattr(self, "frozen_bank_head", None) is not None:
            allowed_missing += ("frozen_bank_head.",
                                "frozen_bank_queue_image.", "frozen_bank_queue_text.")
        if getattr(self, "caption_bow_head", None) is not None:
            allowed_missing += ("caption_bow_head.",)
        # C79 新模块只在权重>0时创建；旧 ckpt 缺少这些键时使用当前固定初始化。
        if (float(getattr(self.cfg, "stat_pred_weight", 0.0) or 0.0) > 0.0
                or float(getattr(self.cfg, "stat_pred_img_weight", 0.0) or 0.0) > 0.0):
            allowed_missing += ("stat_predictors.", "stat_q_text", "stat_q_image")
        if self.cfg.image_frontend == "siglip2" and self.cfg.freeze_vision:
            # 固定视觉塔由 from_pretrained 恢复，不写入实验 checkpoint。
            allowed_missing += ("image_online.patch_embed.vision.",
                                "image_target.patch_embed.vision.",
                                "anchor_image.patch_embed.vision.")
        if self.cfg.text_frontend == "siglip2_text" and self.cfg.freeze_text_tower:
            allowed_missing += ("text_online.patch_embed.text.",
                                "text_target.patch_embed.text.",
                                "anchor_text.patch_embed.text.")
        if getattr(self.cfg, "share_frontend_proj", False):
            # text 的投影与 image 共用同一对象；其独立键被丢弃，参数由 image 键加载。
            allowed_missing += ("text_online.patch_embed.proj.",
                                "text_target.patch_embed.proj.",
                                "anchor_text.patch_embed.proj.")
        if getattr(self.cfg, "frontend_proj_kind", "mlp") == "linear_iso":
            # 投影由 seed 确定性重建；旧 ckpt 的 MLP 键被丢弃，Linear 键允许缺失。
            allowed_missing += ("image_online.patch_embed.proj.",
                                "text_online.patch_embed.proj.",
                                "image_target.patch_embed.proj.",
                                "text_target.patch_embed.proj.",
                                "anchor_image.patch_embed.proj.",
                                "anchor_text.patch_embed.proj.")
        if getattr(self.cfg, "text_head_input_norm", "none") == "running_std":
            # C195：running 标准化缓冲从 0/1 初始化；旧 ckpt 允许缺失。
            allowed_missing += ("text_online.head_norm.", "text_target.head_norm.",
                                "anchor_text.head_norm.")
        if int(getattr(self.cfg, "text_head_lowrank_rank", 0) or 0) > 0:
            # C195b：低秩残差的 U/V 从 U 随机、V=0 初始化；旧 ckpt 允许缺失。
            allowed_missing += ("text_online.head.u", "text_online.head.v",
                                "text_target.head.u", "text_target.head.v",
                                "anchor_text.head.u", "anchor_text.head.v")
        if getattr(self.cfg, "image_flow_weight", 0.0) > 0.0:
            # Opt-in branch: old checkpoints initialize only the new adapters;
            # the shared image_decoder weights still have to match exactly.
            allowed_missing += ("image_flow.patch_in.", "image_flow.time_mlp.",
                                "image_flow.velocity_head.", "image_flow.time_embed.freqs")
        if self.cfg.share_trunk:
            allowed_missing += ("image_online.core.", "text_online.core.")
        if _txt_reader_mismatch:
            allowed_missing += ("txt_from_img.",)
        if _sample_head_mismatch:
            allowed_missing += ("sample_contrast.",)
        if _sample_pool_missing or _sample_pool_mismatch:
            allowed_missing += ("sample_pool.",)
        if (float(getattr(self.cfg, "teacher_token_anchor_weight", 0.0) or 0.0)
                > 0.0 and self.teacher_token_proj is not None):
            # 固定投影由种子确定性重建；旧 ckpt 没有该 buffer 时允许缺失。
            allowed_missing += ("teacher_token_proj",)
        if (bool(getattr(self.cfg, "teacher_global_token", False))
                and self.teacher_global_proj is not None):
            allowed_missing += ("teacher_global_proj",)
        if (float(getattr(self.cfg, "teacher_global_pred_weight", 0.0) or 0.0)
                > 0.0 and self.teacher_global_predictor is not None):
            allowed_missing += ("teacher_global_predictor.",)
        if (getattr(self, "teacher_global_pred_queue", None) is not None
                and float(getattr(self.cfg, "teacher_global_pred_anti_weight", 0.0) or 0.0)
                > 0.0):
            # 队列是运行状态；旧 ckpt 缺少时从空队列开始。
            allowed_missing += ("teacher_global_pred_queue.",)
        if (float(getattr(self.cfg, "native_pool_residual_weight", 0.0) or 0.0)
                > 0.0):
            # C43 运行均值从零初始化；旧 ckpt 没有这些 buffer 时允许缺失。
            allowed_missing += ("np_z_mean_", "np_proj_mean_",
                                "np_teacher_mean_", "np_mean_initialized_")
        if (getattr(self, "cpd_text_nomask_teacher_mean", None) is not None):
            # C229: old checkpoints predate this separate teacher statistic.
            allowed_missing += ("cpd_text_nomask_teacher_mean",
                                "cpd_text_nomask_mean_initialized")
        missing = [k for k in result.missing_keys if not k.startswith(allowed_missing)]
        unexpected = list(result.unexpected_keys)
        if missing or unexpected:
            details = []
            if missing:
                details.append(f"missing({len(missing)}): {missing[:12]}")
            if unexpected:
                details.append(f"unexpected({len(unexpected)}): {unexpected[:12]}")
            message = "checkpoint 与当前模型结构不匹配；请检查 preset/cfg/vocab_size。" + "；".join(details)
            if strict:
                raise RuntimeError(message)
            # 显式 strict=False 是只读诊断工具的兼容通道；普通推理/resume 不使用它。
            print(f"[warn] {message}")
        self._tie_shared_frontend_projs()
        return result

    def state_dict_for_save(self):
        """去重后的落盘 state_dict（§2.8 共享 E）。

        share_trunk 下 `image_online.core` / `text_online.core` 与 `shared_online`
        是同一核心对象，`state_dict()` 会把核心参数序列化多份；目标编码器
        （shared_target/image_target/text_target）是 EMA 副本，落盘也属重复。
        在线共享主干只保留一份；target/anchor 也保留各自的唯一副本，确保 resume
        不改变 EMA 目标、Flow 固定目标分布和冻结 f0。旧 checkpoint 若省略它们，
        加载时仍可从在线初始化以保持兼容。
        """
        full = self.state_dict()
        skip = ()
        if self.cfg.share_trunk:
            skip += ("image_online.core.", "text_online.core.",
                     "image_target.core.", "text_target.core.",
                     "anchor_text.core.")
        if self.cfg.image_frontend == "siglip2" and self.cfg.freeze_vision:
            # 冻结视觉塔由 siglip2_model 重新加载；只保存各分支可训练的 proj。
            skip += ("image_online.patch_embed.vision.",
                     "image_target.patch_embed.vision.",
                     "anchor_image.patch_embed.vision.")
        if self.cfg.text_frontend == "siglip2_text" and self.cfg.freeze_text_tower:
            skip += ("text_online.patch_embed.text.",
                     "text_target.patch_embed.text.",
                     "anchor_text.patch_embed.text.")
        out = {}
        for key, value in full.items():
            if key.startswith(skip):
                continue
            out[normalize_state_dict_key(key)] = value
        return out

    def restore_missing_targets_from_online(self, state_dict):
        """旧 checkpoint 缺 target/anchor 时才重建；新 checkpoint 的值保持原样。"""
        normalized = normalize_state_dict_keys(state_dict)
        if not any(k.startswith("image_target.") for k in normalized):
            self.init_target_from_online()
        elif getattr(self, "anchor_image", None) is not None and not any(
                k.startswith("anchor_image.") for k in normalized):
            self.reset_anchor_from_online()

    def reset_anchor_from_online(self):
        """仅旧 checkpoint 缺少 anchor 时，从当前 online 重建冻结 f0。"""
        if getattr(self, "anchor_image", None) is not None:
            self.anchor_image.load_state_dict(normalize_state_dict_keys(self.image_online.state_dict()))
            self.anchor_text.load_state_dict(normalize_state_dict_keys(self.text_online.state_dict()))

    def init_target_from_online(self):
        """目标编码器从在线编码器重新初始化（EMA 冷启动），resume 时恢复被省略的目标副本。

        image_target.load_state_dict(image_online.state_dict()) 会把在线共享核心
        一并复制进 shared_target（经 image_target.core 引用），故无需单独处理 shared_target。
        """
        self.image_target.load_state_dict(normalize_state_dict_keys(self.image_online.state_dict()))
        self.text_target.load_state_dict(normalize_state_dict_keys(self.text_online.state_dict()))
        # 冻结锚点 f₀ 也从在线编码器重新初始化（resume 时锚点不在 checkpoint 中）。
        if getattr(self, "anchor_image", None) is not None:
            self.anchor_image.load_state_dict(normalize_state_dict_keys(self.image_online.state_dict()))
            self.anchor_text.load_state_dict(normalize_state_dict_keys(self.text_online.state_dict()))
