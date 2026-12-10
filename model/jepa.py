"""模型组装：双在线/目标编码器 + 表征层（预测器） + 共享双解码器。"""

import copy

import torch
import torch.nn as nn

from .config import MJEPAConfig
from .decoder import ImageDecoder, TextDecoder
from .encoder import ImageEncoder, TextEncoder, build_backbone
from .representation import CrossModalReader, LatentPredictor, RelationFieldReader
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
            ssm_token_center=getattr(cfg, "ssm_token_center", 0.0),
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
            grad_checkpoint=cfg.grad_checkpoint, shared_encoder=self.shared_online,
            **ssm_kw,
        )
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
            grad_checkpoint=cfg.grad_checkpoint, shared_encoder=self.shared_target,
            **ssm_kw,
        )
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
        else:
            raise ValueError("cross_txt_reader 只支持 attention|relation_field")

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
        _np_w = float(getattr(cfg, "native_pool_distill_weight", 0.0) or 0.0)
        _np_rw = float(getattr(cfg, "native_pool_residual_weight", 0.0) or 0.0)
        _nt_w = float(getattr(cfg, "native_token_distill_weight", 0.0) or 0.0)
        self._native_pool_pending = {} if _np_rw > 0.0 else None
        if _np_w > 0.0 or _np_rw > 0.0 or _nt_w > 0.0:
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
            self.native_pool_text = nn.Linear(cfg.dim, teacher_dim, bias=False)
            if _np_rw > 0.0:
                if not 0.0 < float(getattr(cfg, "native_pool_residual_alpha", 0.1)) <= 1.0:
                    raise ValueError("native_pool_residual_alpha 必须在 (0,1]")
                for mod in ("image", "text"):
                    self.register_buffer(f"np_z_mean_{mod}", torch.zeros(cfg.dim))
                    self.register_buffer(f"np_proj_mean_{mod}", torch.zeros(teacher_dim))
                    self.register_buffer(f"np_teacher_mean_{mod}", torch.zeros(teacher_dim))
                    self.register_buffer(
                        f"np_mean_initialized_{mod}", torch.zeros((), dtype=torch.bool))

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
        self._cross_cf_prev_image = None
        self._cross_ms_images = []
        self._pooled_mean_pr_rows = {"image": [], "text": []}
        self._sequence_mean_pending = {"image": [], "text": []}
        self._native_pool_teachers = None
        if self._native_pool_pending is not None:
            self._native_pool_pending = {}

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
        if getattr(self.cfg, "image_flow_weight", 0.0) > 0.0:
            # Opt-in branch: old checkpoints initialize only the new adapters;
            # the shared image_decoder weights still have to match exactly.
            allowed_missing += ("image_flow.patch_in.", "image_flow.time_mlp.",
                                "image_flow.velocity_head.", "image_flow.time_embed.freqs")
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
