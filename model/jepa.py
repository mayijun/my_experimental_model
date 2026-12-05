"""模型组装：双在线/目标编码器 + 表征层（预测器） + 共享双解码器。"""

import copy

import torch
import torch.nn as nn

from .config import MJEPAConfig
from .decoder import ImageDecoder, TextDecoder
from .encoder import ImageEncoder, TextEncoder, build_backbone
from .representation import CrossModalReader, LatentPredictor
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
        )
        # —— 共享主干（§2.8 共享 E）：图文复用同一条 trunk，薄接口每模态一份 ——
        if cfg.share_trunk:
            trunk_kwargs = dict(
                backbone=cfg.backbone, dim=cfg.dim, heads=cfg.heads,
                depth=cfg.core_depth, mlp_ratio=cfg.mlp_ratio,
                attn_layers=cfg.core_attn_layers,
                grad_checkpoint=cfg.grad_checkpoint,             **ssm_kw,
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
            embed_factor=cfg.embed_factor,
            grad_checkpoint=cfg.grad_checkpoint, shared_encoder=self.shared_online,
            **ssm_kw,
        )
        # —— 编码（目标，EMA、stop-gradient）——
        shared_vision = (
            self.image_online.patch_embed.vision
            if cfg.image_frontend == "siglip2" and cfg.freeze_vision else None
        )
        self.image_target = ImageEncoder(
            cfg.image_size, cfg.patch_size, cfg.image_channels, cfg.dim,
            cfg.heads, cfg.depth, cfg.mlp_ratio,
            hidden_dim=cfg.hidden_dim, backbone=cfg.backbone, attn_layers=cfg.attn_layers,
            frontend_depth=cfg.frontend_depth, core_depth=cfg.core_depth,
            core_attn_layers=cfg.core_attn_layers,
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
            embed_factor=cfg.embed_factor,
            grad_checkpoint=cfg.grad_checkpoint, shared_encoder=self.shared_target,
            **ssm_kw,
        )
        self.image_target.load_state_dict(normalize_state_dict_keys(self.image_online.state_dict()))
        self.text_target.load_state_dict(normalize_state_dict_keys(self.text_online.state_dict()))
        # 目标编码器（含 share_trunk 时的共享目标主干）全部冻结：只被 EMA 更新、仅在
        # no_grad 下前向。冻结 shared_target 还避免 DDP 因「requires_grad 但无梯度」报错。
        target_modules = [self.image_target, self.text_target]
        if self.shared_target is not None:
            target_modules.append(self.shared_target)
        for module in target_modules:
            for p in module.parameters():
                p.requires_grad_(False)

        # —— 冻结初始化锚点 f₀（Human-JEPA / SALT，§2.2.4(d) + DINOv3 Gram teacher）——
        # 在线编码器的冻结副本：永不 EMA 更新，为 cls_readout（pool 目标）与 Gram-anchoring
        # （Gram teacher）提供不漂移的锚定目标，切断「在线塌缩 → EMA 目标跟塌缩 → 锚点失守」。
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
            self.anchor_text = copy.deepcopy(self.text_online)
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
        # 目标 query 读取源共同 Z；图像/文本各有一个模态专用 reader。
        dec_heads = _decoder_heads(cfg.dim)
        self.img_from_txt = CrossModalReader(
            cfg.dim, dec_heads, cfg.mlp_ratio, cfg.grad_checkpoint)
        self.txt_from_img = CrossModalReader(
            cfg.dim, dec_heads, cfg.mlp_ratio, cfg.grad_checkpoint)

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

        # W4 去池化：不再创建 proj/align/cls_readout；跨模态信号由条件预测与 Gram 提供。
        self.cross_mask_predictor = None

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
        # —— 以下向量缓冲为 M̄ 不可替代的 B 类（需逐样本向量，矩无法还原），予以保留：
        #    _ac_buf_{i,t}：对齐投影向量，供 align uniformity（两两排斥）在 B_eff 上估计；
        #    _ac_buf_tok_{i,t}：摊平 token [B, N*d]，仅供完整诊断步的 token IPR 样本 Gram
        #      估计（IPR 不参与损失；非诊断步不写入，避免额外显存与拷贝）。
        #    _ac_buf_readout_{i,t}：归一化 readout 向量，供 readout_unif 在 B_eff 上估计（§2.2.14.16.3）。
        self._ac_buf_i: list = []
        self._ac_buf_t: list = []
        self._ac_buf_tok_i: list = []
        self._ac_buf_tok_t: list = []
        self._ac_buf_readout_i: list = []
        self._ac_buf_readout_t: list = []

    def _reset_ac_buffer(self):
        """清空跨 microbatch 的反塌缩统计窗口（每个 optimizer step 开始时调用）。

        重置 M̄ 的 window 尺度矩（align/token/pooled/h/psi 各空间），以及保留的向量缓冲
        （_ac_buf_{i,t} 供 align uniformity、_ac_buf_tok_{i,t} 供诊断 IPR、
        _ac_buf_readout_{i,t} 供 readout_unif）：四者同窗口、同语义，B_eff = 窗口内累计样本数；
        token 缓冲只在完整诊断步追加，不影响损失。
        ema / calib 尺度跨 step 持久，不在此重置。
        """
        self.memory_bank.reset_window()
        self._ac_buf_i = []
        self._ac_buf_t = []
        self._ac_buf_tok_i = []
        self._ac_buf_tok_t = []
        self._ac_buf_readout_i = []
        self._ac_buf_readout_t = []

    def forward(self, img, txt, pad_id=None, mask_id=None, step=None, total_steps=None,
                mode="pretrain", drift=None, mbar_delta=None, diagnostics=True,
                return_contrib=False):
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
                              diagnostics=diagnostics, return_contrib=return_contrib)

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
        各模态的 ``encoder.*`` 是共享主干别名，也允许缺失。其余键必须匹配。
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
                           "anchor_image.", "anchor_text.")
        if self.cfg.image_frontend == "siglip2" and self.cfg.freeze_vision:
            # 固定视觉塔由 from_pretrained 恢复，不写入实验 checkpoint。
            allowed_missing += ("image_online.patch_embed.vision.",
                                "image_target.patch_embed.vision.",
                                "anchor_image.patch_embed.vision.")
        if self.cfg.share_trunk:
            allowed_missing += ("image_online.core.", "text_online.core.")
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
        return result

    def state_dict_for_save(self):
        """去重后的落盘 state_dict（§2.8 共享 E）。

        share_trunk 下 `image_online.encoder` / `text_online.encoder` 与 `shared_online`
        是同一主干对象，`state_dict()` 会把主干参数序列化三份；目标编码器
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

        image_target.load_state_dict(image_online.state_dict()) 会把在线共享主干
        一并复制进 shared_target（经 image_target.encoder 引用），故无需单独处理 shared_target。
        """
        self.image_target.load_state_dict(normalize_state_dict_keys(self.image_online.state_dict()))
        self.text_target.load_state_dict(normalize_state_dict_keys(self.text_online.state_dict()))
        # 冻结锚点 f₀ 也从在线编码器重新初始化（resume 时锚点不在 checkpoint 中）。
        if getattr(self, "anchor_image", None) is not None:
            self.anchor_image.load_state_dict(normalize_state_dict_keys(self.image_online.state_dict()))
            self.anchor_text.load_state_dict(normalize_state_dict_keys(self.text_online.state_dict()))
