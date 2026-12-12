"""训练入口：数据源装配 + 训练循环 + 可选 checkpoint 落盘。

用法（CPU 冒烟）：
    .venv/bin/python -m training.train --preset tiny --steps 150 --tokenizer char --backbone transformer
用法（中型，默认）：
    .venv/bin/python -m training.train --preset 0.3b --tokenizer llada --backbone hybrid
用法（缩放）：
    .venv/bin/python -m training.train --preset base --dim 512 --depth 12 --steps 2000
"""

import argparse
import dataclasses
import json
import math
import os
import random
import time
from collections import deque

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from data_prepare.hf_datasets import (
    LLaDATokenizer,
    SigLIPTokenizer,
    ensure_special_tokens,
    load_hf_tokenizer,
    mixture_iterator,
    prefetch_iterator,
    real_batch_fn,
    real_batch_iterator,
)
from data_prepare.synthetic import CharTokenizer, build_dataset, synthetic_batch_fn
from evaluation.health import assert_health, collect_health_stats
from evaluation.metrics import evaluate, evaluate_real
from model import PRESETS, MultimodalJEPA, build_config
from model.config import (
    config_from_checkpoint, validate_cross_modal_config, validate_tokenizer_frontend)
from model.representation import update_target
from training.update_scope import (
    activate_update_scope, resolve_update_scope, scope_stats,
    validate_distributed_scope, validate_param_partition)
from training.losses import (
    block_mask_patches,
    cosine_loss,
    covariance_rank_evidence,
    curriculum_stage,
    mask_patches,
    mask_text,
    maybe_autocast,
    pac_anchor_prob,
    valid_token_rows,
)
from training.train_config import DEFAULTS


class StationarityTracker:
    """§3.4.2 指标动态门控的跨步平稳性追踪器（math.md / Lean CurriculumDynamicGating）。

    维护目标编码器输出质心 Z_tgt 的滑窗，每步计算 drift_t = ‖EMA_now − EMA_{t−w}‖
    的有限窗近似（窗口后段均值 vs 前段均值的 ℓ2 距离）。性质：
      - O(d) 内存（只存质心向量，不存 batch/token 全量），每步标量更新；
      - 全部 detach、不建反传图、不做集合通信 → batch=1/2/4 小 batch 可用；
      - dynamic_gating=False 时不实例化（零开销，逐字等价旧行为）；
      - 前 2 步 drift 为 None（无历史可比），门控按「未平稳」处理（不误推进）。
    drift 以 one-step-lag 喂给 curriculum_gates：第 t 步的门控用 <t 的历史 drift，
    避免自指（不能用本步刚算出的质心给本步门控）。
    """

    def __init__(self, window: int):
        self.window = max(2, int(window))
        self._buf: "deque[np.ndarray]" = deque(maxlen=self.window)

    def update(self, centroid) -> None:
        if isinstance(centroid, torch.Tensor):
            # 保留在原 device 上，避免每个 microbatch 在 backward 前强制 GPU→CPU
            # 同步；drift() 每个 optimizer step 只取回一个标量。
            centroid = centroid.detach().float()
        else:
            centroid = np.asarray(centroid, dtype=np.float32)
        self._buf.append(centroid)

    def drift(self):
        if len(self._buf) < 2:
            return None
        half = max(1, len(self._buf) // 2)
        if isinstance(self._buf[0], torch.Tensor):
            arr = torch.stack(list(self._buf))  # [n, d]，与目标编码器同 device
            recent = arr[-half:].mean(0)
            past = arr[:half].mean(0)
            return float(torch.linalg.vector_norm(recent - past).item())
        arr = np.stack(self._buf)
        recent = arr[-half:].mean(0)
        past = arr[:half].mean(0)
        return float(np.linalg.norm(recent - past))


def setup_distributed():
    """按 torchrun 环境变量初始化分布式；未提供时退回单进程（rank=0, world_size=1）。

    返回 (rank, world_size, device)。多卡时按 LOCAL_RANK 绑定 CUDA 设备，
    `torchrun --nproc_per_node=N -m training.train ...` 即可启动。
    """
    if "RANK" not in os.environ:
        return 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    return rank, world_size, device


def _unwrap(model):
    """DDP 包装下取回裸模型。访问 cfg / 子模块 / state_dict / update_target 时用，
    只有前向（model(...)）必须走 DDP 包装以同步梯度。"""
    return model.module if isinstance(model, DDP) else model


def build_param_groups(model, lr):
    """PAC 分层 lr（§3.4「分层 lr（软锚定）」）。

    锚编码器低 lr、新编码器/新解码器高 lr（~3×）、Z/共享层基准 lr；
    解码器是模态专属解释器（§4.2(a)），
    新模态接入时其解码器应与新编码器同档高 lr；锚解码器仍归 shared（S2 起 ×0.1 防漂移）。
    """
    cfg = model.cfg
    anchor_enc = model.image_online if cfg.anchor_modality == "image" else model.text_online
    new_enc = model.text_online if cfg.anchor_modality == "image" else model.image_online
    new_dec = model.text_decoder if cfg.anchor_modality == "image" else model.image_decoder
    shared_ids = set()
    if model.shared_online is not None:
        shared_ids = {id(p) for p in model.shared_online.parameters()}
    # 仅排除 C18 明确冻结的在线前端；既有冻结塔保留原参数组顺序，避免旧
    # optimizer state_dict 恢复时发生位置漂移。
    c18_frozen_ids = getattr(model, "_c18_frozen_param_ids", set())
    anchor_params = [p for p in anchor_enc.parameters()
                     if id(p) not in shared_ids and id(p) not in c18_frozen_ids]
    new_params = [p for p in new_enc.parameters()
                  if id(p) not in shared_ids and id(p) not in c18_frozen_ids]
    new_dec_params = list(new_dec.parameters())
    anchor_ids = {id(p) for p in anchor_params}
    new_ids = {id(p) for p in new_params}
    new_dec_ids = {id(p) for p in new_dec_params}
    rest = [
        p for p in model.parameters()
        if id(p) not in c18_frozen_ids
        and id(p) not in anchor_ids and id(p) not in new_ids
        and id(p) not in new_dec_ids
    ]
    # §2.2.28：attention query 的梯度在近似均匀 softmax 下远小于 head/core，
    # 用独立参数组放大 lr；mean 池化时 sample_pool 为 None，不产生新组。
    pool_params = []
    if getattr(model, "sample_pool", None) is not None:
        pool_params = list(model.sample_pool.parameters())
    pool_ids = {id(p) for p in pool_params}
    if pool_ids:
        rest = [p for p in rest if id(p) not in pool_ids]
    groups = [
        {"name": "anchor", "params": anchor_params, "lr": lr, "base_lr": lr},
        {"name": "new", "params": new_params, "lr": lr * cfg.pac_new_lr_scale,
         "base_lr": lr * cfg.pac_new_lr_scale},
        {"name": "new_decoder", "params": new_dec_params, "lr": lr * cfg.pac_new_lr_scale,
         "base_lr": lr * cfg.pac_new_lr_scale},
        {"name": "shared", "params": rest, "lr": lr, "base_lr": lr},
    ]
    if pool_params:
        _pool_scale = float(getattr(cfg, "sample_pool_lr_scale", 10.0))
        groups.append({"name": "sample_pool", "params": pool_params,
                       "lr": lr * _pool_scale, "base_lr": lr * _pool_scale})
    return groups


def apply_pac_schedule(optimizer, step, total_steps, cfg):
    """PAC 阶段 lr 缩放（§3.4 表）：S2（50–90%）起 Z/共享层 lr ×pac_z_lr_scale。"""
    if not cfg.pac_enabled:
        return
    t = step / max(1, total_steps)
    z_scale = cfg.pac_z_lr_scale if 0.5 <= t < 0.9 else 1.0
    for g in optimizer.param_groups:
        name = g.get("name", "")
        g["lr"] = g["base_lr"] * (z_scale if name == "shared" else 1.0)


def ema_decay_at(step, total_steps, cfg):
    """§2.2.31 目标编码器 EMA 的常量/cosine 调度。

    cosine: μ_t = μ0 + (μ1−μ0)(1−cos(π t/T))/2，μ(0)=μ0、μ(T)=μ1；
    默认 constant 时逐字返回旧 `ema_decay`。t 超出 [0,1] 时截断。
    """
    if str(getattr(cfg, "ema_decay_schedule", "constant")) != "cosine":
        return float(cfg.ema_decay)
    mu0 = getattr(cfg, "ema_decay_start", None)
    mu0 = float(cfg.ema_decay if mu0 is None else mu0)
    mu1 = float(getattr(cfg, "ema_decay_end", 1.0))
    t = min(max(float(step) / float(max(1, total_steps)), 0.0), 1.0)
    w = 0.5 * (1.0 - math.cos(math.pi * t))
    return mu0 + (mu1 - mu0) * w


def build_optimizer(params, lr, optim):
    """按 §3.4 选优化器（省显存开关）：

    adamw8bit（默认，bitsandbytes，省 ~50%，CUDA-only，未装时自动降级 adamw）
    / adafactor（torch 内置，省 ~50%，T5/PaLM 验证）/ adamw（基线）。
    """
    if optim == "adafactor":
        return torch.optim.Adafactor(params, lr=lr, weight_decay=0.0)
    if optim == "adamw8bit":
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(params, lr=lr)
        except ImportError:
            print("[warn] bitsandbytes 未安装（CUDA-only），回退到 AdamW。装：uv sync --extra train-gpu")
        except RuntimeError as e:
            print(f"[warn] AdamW8bit 初始化失败（{e}），回退到 AdamW。")
    return torch.optim.AdamW(params, lr=lr)


def make_optimizer(model, lr, optim):
    """重建优化器（含 PAC 参数分组），供 resume 恢复 optimizer 状态与 train() 复用。"""
    raw = _unwrap(model)
    params = build_param_groups(raw, lr) if raw.cfg.pac_enabled else raw.parameters()
    return build_optimizer(params, lr, optim)


def _capture_rng():
    """捕获 python/torch/numpy 三套随机状态，供 resume 精确续训。

    注意：HF datasets 的流式 shuffle buffer 内部状态无法序列化，故数据游标不能靠 rng 恢复，
    只能做到「同一 seed 下从头 shuffle」；真正的「不重复」由数据台账去重保证（见 data_prepare/ledger.py）。
    """
    return {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "random": random.getstate(),
    }


def _restore_rng(state):
    """恢复 _capture_rng 捕获的三套随机状态（缺 key 时跳过，兼容旧 checkpoint）。"""
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "random" in state:
        random.setstate(state["random"])


def _restore_tokenizer(blob):
    """从 checkpoint 的 tokenizer_meta 重建词表（resume 用，兼容 llada / char 两种）。"""
    meta = blob.get("tokenizer_meta") or {}
    if meta.get("type") == "llada":
        return LLaDATokenizer(meta["model"])
    if meta.get("type") == "siglip_text":
        return SigLIPTokenizer(meta["model"], mask_id=meta.get("mask_id", 4))
    if meta.get("type") == "char":
        return CharTokenizer.from_itos(meta["itos"])
    return None


def _spec_source(spec):
    """从 manifest spec 推断 source_type 与 source_uri（台账溯源用）。"""
    if spec.get("type") == "imagefolder":
        return "imagefolder", spec.get("root")
    if spec.get("data_files"):
        return "parquet", str(spec.get("data_files"))
    return "hf", spec.get("name")


def register_datasets(ledger, args, data_cfg):
    """训练前把本次要用的公开数据集登记进台账，返回 {dataset_id: spec} 供训练后更新进度。

    来源优先 manifest（--data-config），其次单数据集（--dataset-name / --data-dir）；
    synthetic 数据无公开来源，返回空。
    """
    if data_cfg and data_cfg.get("train"):
        specs = data_cfg["train"]
    elif args.data == "real":
        if args.data_dir:
            specs = [{"name": f"imagefolder:{args.data_dir}", "type": "imagefolder",
                      "root": args.data_dir, "config": "", "split": args.split}]
        else:
            specs = [{"name": args.dataset_name, "config": args.dataset_config or "",
                      "split": args.split, "type": "hf"}]
    else:
        return {}
    out = {}
    for spec in specs:
        source_type, source_uri = _spec_source(spec)
        dsid = ledger.mark_dataset(
            name=spec.get("name") or "", config=spec.get("config", ""),
            split=spec.get("split", "train"),
            source_type=source_type, source_uri=source_uri,
        )
        out[dsid] = spec
    return out


def make_writer(logdir, rank=0):
    """rank0 且 logdir 非空时创建 TensorBoard SummaryWriter；未安装 tensorboard 时返回 None。

    训练默认开启事件记录（`--logdir` 指定目录，空字符串关闭）；AutoDL 默认写入
    `/root/tf-logs`，AutoPanel 内置的 TensorBoard 会直接读取该目录。
    """
    if rank != 0 or not logdir:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        print("[warn] 未安装 tensorboard，跳过事件记录。装：uv sync --extra train")
        return None
    writer = SummaryWriter(log_dir=logdir)
    print(f"TensorBoard: {logdir}（tensorboard --logdir {logdir}）")
    return writer


@torch.no_grad()
def _ema_l2(model):
    """在线 vs 目标编码器参数差的 RMS 范数，监控 EMA 漂移/发散。

    若突然放大说明 ema_decay 不合理或训练发散；此前完全黑盒。share_trunk 下
    共享主干只计一次，避免因图文都引用同一 trunk 而重复统计。无可比参数对时返回 None。
    """
    pairs = []
    if model.shared_online is not None:
        pairs.append((model.shared_online, model.shared_target))
    pairs += [(model.image_online, model.image_target),
              (model.text_online, model.text_target)]
    sq_sum = 0.0
    n = 0
    for online, target in pairs:
        for o, t in zip(online.parameters(), target.parameters()):
            if not o.requires_grad:
                continue  # 共享冻结视觉塔不是 EMA 学生，不计入在线—目标距离。
            sq_sum += (o.detach() - t.detach()).pow(2).sum().item()
            n += o.numel()
    return (sq_sum / n) ** 0.5 if n else None


def _grad_norms_by_param_group(optimizer):
    """裁剪前各参数组的 L2 梯度范数；无梯度组记 0，便于定位消失/爆炸分支。"""
    norms = {}
    for index, group in enumerate(optimizer.param_groups):
        name = str(group.get("name") or f"group{index}")
        grads = [p.grad for p in group["params"] if p.grad is not None]
        if grads:
            norms[name] = torch.nn.utils.get_total_norm(grads, norm_type=2.0)
        else:
            # 冻结整个参数组时 get_total_norm([]) 返回 CPU 零；与其他 CUDA 组
            # 在 _as_float_values 中 stack 会设备混用。放到模型参数所在设备。
            device = next((p.device for p in group["params"]), None)
            norms[name] = torch.zeros((), device=device) if device is not None else 0.0
    return norms


def _update_response_probe(raw, batch, pad_id, mask_id, device):
    """固定输入/mask/target 的真实 optimizer-step 前后响应（仅诊断）。

    在 step 前调用一次返回 ``(before, after)``。mask 在 fork RNG 中生成且只生成
    一次，target 固定；不修改 M̄、EMA、训练 RNG、梯度或优化器状态。
    """
    img, txt = batch
    cfg = raw.cfg
    cuda_devices = [device.index] if device.type == "cuda" and device.index is not None else []
    with torch.random.fork_rng(devices=cuda_devices, enabled=True):
        with torch.no_grad(), maybe_autocast(device):
            img_tgt, img_valid = raw.image_target(img)
            txt_tgt, txt_valid = raw.text_target(txt, pad_id=pad_id)
    with torch.random.fork_rng(devices=cuda_devices, enabled=True):
        img_mask = (block_mask_patches(img.size(0), cfg.n_patches, cfg.mask_ratio, device,
                                       cfg.block_mask_num)
                    if cfg.block_mask else mask_patches(
                        img.size(0), cfg.n_patches, cfg.mask_ratio, device))
        txt_masked = mask_text(txt, mask_id, cfg.mask_ratio, device, pad_id=pad_id)

    def evaluate():
        record = {}
        with torch.random.fork_rng(devices=cuda_devices, enabled=True):
            with torch.no_grad(), maybe_autocast(device):
                img_ctx, _ = raw.image_online(img, mask=img_mask)
                txt_ctx, _ = raw.text_online(txt_masked, pad_id=pad_id)
                img_pred = raw.predictor(img_ctx)
                txt_pred = raw.predictor(txt_ctx)
                for mod, pred, target, valid in (
                        ("img", img_pred, img_tgt, img_valid),
                        ("txt", txt_pred, txt_tgt, txt_valid)):
                    record[f"jepa_{mod}"] = float(cosine_loss(pred, target, valid).detach())
                    pr = valid_token_rows(pred, valid).float()
                    tr = valid_token_rows(target, valid).float()
                    record[f"pred_rms_{mod}"] = float(pr.square().mean().sqrt())
                    record[f"target_rms_{mod}"] = float(tr.square().mean().sqrt())
                    record[f"cos_{mod}"] = float((torch.nn.functional.normalize(pr, dim=-1)
                                                   * torch.nn.functional.normalize(tr, dim=-1)
                                                   ).sum(-1).mean())
        return record

    predictor = raw.predictor
    before_params = {k: v.detach().float().cpu().clone()
                     for k, v in predictor.state_dict().items()}
    representative = []
    modules = [("text_frontend_last", getattr(raw.text_online.frontend, "blocks", [None])[-1])]
    if getattr(raw, "shared_online", None) is not None:
        modules.append(("shared_last", raw.shared_online.blocks[-1]))
    for name, block in modules:
        if block is not None:
            representative.append((name, block.mlp[-1].weight))
    before_rep = {name: p.detach().float().cpu().clone() for name, p in representative}
    before = evaluate()

    def after():
        record = evaluate()
        sq = sum((v.detach().float().cpu() - before_params[k]).square().sum()
                 for k, v in predictor.state_dict().items())
        count = sum(v.numel() for v in before_params.values())
        record["predictor_update_rms"] = float((sq / max(1, count)).sqrt())
        for name, p in representative:
            delta = p.detach().float().cpu() - before_rep[name]
            record[f"{name}_update_rms"] = float(delta.square().mean().sqrt())
        return record

    return before, after


def _source_tag(source):
    """把数据集名称转为稳定 TensorBoard tag；长路径截断，冲突由调用方消歧。"""
    text = str(source)
    clean = "".join(c if c.isalnum() or c in "._-" else "_" for c in text)
    clean = clean.strip("._") or "unknown"
    return clean[:80]


def _grad_norm_without_redundant_scaling(params, max_grad_norm):
    """记录与 clip_grad_norm_(..., max_norm=inf) 相同的 L2 范数，但不做乘 1。

    max_grad_norm<=0 的语义是“只记录、不裁剪”。PyTorch 的 clip_grad_norm_ 即使
    裁剪系数钳到 1，也会 foreach 遍历并缩放全部梯度；大模型上这是额外的显存带宽
    与 kernel launch。这里仅跳过该次恒等缩放，范数算法保持默认 2-norm。
    """
    if max_grad_norm > 0:
        return torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
    grads = [p.grad for p in params if p.grad is not None]
    return torch.nn.utils.get_total_norm(grads, norm_type=2.0)


def train(model, batch_fn, pad_id, mask_id, device, steps, lr, optim="adamw", rank=0,
          writer=None, optimizer=None, start_step=0,
          save_path=None, save_every=0, save_dtype="fp32", vocab_size=0, tokenizer_meta=None,
          max_grad_norm=1.0, grad_accum=4, diag_every=25, schedule_steps=None,
          start_micro_step=None):
    """通用训练循环：从 batch_fn 拉 (img, txt)，跑「编码→对齐/推理→解码」。

    resume 时传入已恢复状态的 optimizer 与 start_step，从 start_step+1 继续；
    steps 为「绝对目标总步数」，resume 后应 > start_step，否则本函数跳过主训练。
    ``schedule_steps`` 只提供课程/PAC/交叉掩码的归一化分母，默认等于 steps；
    用于“按长训练课程进度跑短程诊断”，不会延长实际循环或改变任何调度公式。

    save_every>0 时每 save_every 步原子落盘（写 .tmp 再 os.replace），防止长跑中断
    （OOM/重启/手动停止）丢失全部进度；同一路径覆盖，磁盘只占一份 checkpoint。
    """
    schedule_total = int(steps if schedule_steps is None else schedule_steps)
    if schedule_total <= 0:
        raise ValueError("schedule_steps 必须为正整数")
    update_response_steps = {
        int(s) for s in os.environ.get("JEPA_UPDATE_RESPONSE_STEPS", "").split(",")
        if s.strip()
    }
    update_response_path = os.environ.get("JEPA_UPDATE_RESPONSE", "")
    model.train()
    raw = _unwrap(model)
    cfg = raw.cfg
    if getattr(raw, "sequence_mean_memory", None) is not None \
            and raw.sequence_mean_memory.enabled \
            and dist.is_available() and dist.is_initialized():
        raise ValueError("C127 sequence-mean FIFO 首版仅支持 world_size=1；"
                         "DDP 的跨 rank 行合并尚未定义")
    # §3.4.2 指标动态门控：仅 dynamic_gating=True 时构建（False 时零开销旁路，逐字等价旧行为）。
    tracker = (
        StationarityTracker(cfg.curriculum_stationary_window)
        if getattr(cfg, "curriculum_dynamic_gating", False) else None
    )
    if optimizer is None:
        optimizer = make_optimizer(model, lr, optim)
    next_micro_step = int(start_step * grad_accum if start_micro_step is None
                          else start_micro_step)
    if next_micro_step < 0:
        raise ValueError("start_micro_step 必须为非负整数")
    raw.global_micro_step = next_micro_step

    def _as_float_values(mapping):
        """把 CUDA 标量合并取回；Evidence 仅输出有效数值，不把 None 送进 stack。"""
        from evaluation.evidence import Evidence

        expanded = {}
        for k, v in mapping.items():
            if isinstance(v, Evidence):
                expanded[f"{k}_valid"] = 1.0 if v.value is not None else 0.0
                if v.value is None:
                    continue
                expanded[k] = v.value
                if v.n is not None:
                    expanded[f"{k}_n"] = float(v.n)
            elif isinstance(v, str):
                # 原因字符串只保留在结构化 stats/健康报告中，不写 TensorBoard。
                continue
            else:
                expanded[k] = v
        mapping = expanded
        all_keys = list(mapping)
        tensor_keys = [k for k in all_keys if torch.is_tensor(mapping[k])]
        if not tensor_keys:
            return {k: mapping[k] for k in all_keys}
        # 同一设备的标量先在设备侧 stack，再一次性传回主机，避免逐字段
        # CPU 复制造成大量小同步。CPU/CUDA 标量分组处理；数值与顺序不变。
        values_by_key = {}
        device_groups = {}
        for k in tensor_keys:
            t = mapping[k].detach().float().reshape(())
            device_groups.setdefault(t.device, []).append(k)
        for device, group_keys in device_groups.items():
            flat = torch.stack([mapping[k].detach().float().reshape(()) for k in group_keys])
            for k, value in zip(group_keys, flat.cpu().tolist()):
                values_by_key[k] = value
        values = [values_by_key[k] for k in tensor_keys]
        out = {k: mapping[k] for k in all_keys if k not in set(tensor_keys)}
        out.update({k: v for k, v in zip(tensor_keys, values)})
        return out

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if str(getattr(cfg, "modality_update_mode", "all")) != "all":
        validate_param_partition(raw, trainable_params)
    layer_trace = None
    if rank == 0 and os.environ.get("JEPA_LAYER_TRACE"):
        from dev.layer_trace import install_layer_trace
        trace_steps = os.environ.get("JEPA_LAYER_TRACE_STEPS", "15,18")
        layer_trace = install_layer_trace(
            model, os.environ["JEPA_LAYER_TRACE"],
            [s for s in trace_steps.split(",") if s.strip()])
    source_tags = {}
    for step in range(start_step + 1, steps + 1):
        t_step_wall = time.time()
        t0 = time.time()
        if layer_trace is not None:
            layer_trace.begin_step(step)
        response_before = response_after = None
        optimizer.zero_grad()
        agg_loss = torch.zeros((), device=device)
        samples_this_step = 0
        micro_count = 0
        micro_sources = []
        grad_trace_records = []
        parts, stats = {}, {}
        stats_window = {}
        contrib_sum = {}
        source_counts = {}
        # 文本长度统计按本 optimizer step 的全部 microbatch 汇总；不能只报最后一个 B=1。
        text_nonpad = None
        text_len_min = None
        text_len_max = None
        text_positions = 0
        text_samples = 0
        # Cross-CE target counts cover all microbatches; the stats dict alone
        # retains only the last value. Empty replaced sets have a connected
        # zero loss but still receive zero gradient in fixed-g accumulation.
        cross_ce_tokens_step = 0
        cross_ce_active_microbatches = 0
        cross_ce_counted_microbatches = 0
        parts_sum = {}
        c8_energy_obs = {}
        c9_obs = {}
        c17_obs = {}
        micro_max = {}
        micro_max_arg = {}
        batch_fn_time = 0.0
        # 每个 optimizer step 重建 M̄ window，并清空仅用于只读诊断的 token 缓冲。
        raw._reset_ac_buffer()
        # §3.4.2 指标门控用 one-step-lag drift（本步门控看 <t 的历史，避免自指）。
        drift_val = tracker.drift() if tracker is not None else None
        # 合成门控（math.md §3.4.2）：M̄ 尺度差 Δ 的启发式阈值，同理 one-step-lag（读 <t 的 EMA 历史）。
        # use_mbar_delta=False 时始终 None。取两模态 token 空间 |Δ| 的最大值；
        # Lean 只证明“更严⇒只会延迟”，不证明 Δ 能可靠
        # 检测真实漂移或平稳。矩阵 Chan-EMA 的均值差项、C/n 与 sqrt 不在标量 DS 定理范围内。
        mbar_delta_val = None
        if getattr(cfg, "curriculum_use_mbar_delta", False) and hasattr(raw, "memory_bank"):
            _deltas = []
            for _m in ("image", "text"):
                _diag = raw.memory_bank.health_diagnostics(_m, "token")
                if _diag is not None:
                    _deltas.append(abs(_diag[1]))
            if _deltas:
                mbar_delta_val = max(_deltas)
        # 重诊断与进度日志同频；首尾步始终完整，健康检查/评估另行强制 full。
        full_diagnostics = (step == start_step + 1 or step % max(1, diag_every) == 0
                            or step == steps)
        # 梯度累积：grad_accum 个 micro-batch 累加梯度后再 step，等效增大有效 batch。
        joint_recorder = None
        if bool(getattr(raw.cfg, "joint_window_spectral_correction", False)):
            from training.joint_window import JointWindowCorrection
            _joint_world = (dist.get_world_size()
                            if dist.is_available() and dist.is_initialized() else 1)
            joint_recorder = JointWindowCorrection(
                raw, pad_id, grad_accum, world_size=_joint_world)
            joint_recorder.stats_sink = stats_window
        for micro_index in range(grad_accum):
            # 只测主机侧取数/入队耗时；不做 CUDA 同步，避免扰动异步训练流水。
            t_batch = time.perf_counter()
            img, txt = batch_fn()
            batch_fn_time += time.perf_counter() - t_batch
            if (micro_index == 0 and rank == 0 and update_response_path
                    and step in update_response_steps):
                # 复用本 step 第一个真实 batch，不额外消费数据；固定 mask/target
                # 的前向不参与 M̄，并在 fork RNG 中隔离随机性。
                response_before, response_after = _update_response_probe(
                    raw, (img, txt), pad_id, mask_id, device)
            # real_batch_fn 将可选来源放在副作用属性中，batch 本身始终保持二元，
            # 因此训练后的健康检查/评估可安全复用同一个 batch_fn。
            sources = getattr(batch_fn, "last_sources", None)
            region_meta = getattr(batch_fn, "last_regions", None)
            micro_sources.append(tuple(str(x) for x in sources) if sources else ())
            if sources:
                for source in sources:
                    source_counts[source] = source_counts.get(source, 0) + 1
            samples_this_step += int(img.size(0))
            text_positions += int(txt.numel())
            text_samples += int(txt.size(0))
            if writer is not None:
                # 累加设备端张量，整个 optimizer step 只在写 TensorBoard 时取回一次，
                # 避免每个 microbatch 为文本长度触发 GPU→CPU 同步。
                with torch.no_grad():
                    valid_txt = txt != pad_id
                    nonpad = valid_txt.sum()
                    lengths = valid_txt.sum(dim=1)
                    if text_nonpad is None:
                        text_nonpad = nonpad
                        text_len_min = lengths.min()
                        text_len_max = lengths.max()
                    else:
                        text_nonpad = text_nonpad + nonpad
                        text_len_min = torch.minimum(text_len_min, lengths.min())
                        text_len_max = torch.maximum(text_len_max, lengths.max())
            with maybe_autocast(device):
                # 走 model(...)（而非直接调 forward_losses），使 DDP 能同步梯度。
                micro_outputs = model(
                    img, txt, pad_id, mask_id, step=step, total_steps=schedule_total,
                    drift=drift_val, mbar_delta=mbar_delta_val,
                    diagnostics=full_diagnostics, return_contrib=writer is not None,
                    global_micro_step=next_micro_step + micro_index,
                    region_meta=region_meta,
                    joint_window_recorder=joint_recorder,
                )
            if writer is not None:
                micro_loss, parts, stats, micro_contrib = micro_outputs
                for k, v in micro_contrib.items():
                    contrib_sum[k] = contrib_sum.get(k, 0.0) + v
            else:
                micro_loss, parts, stats = micro_outputs
            if "grad_trace" in stats:
                grad_trace_records.append({"micro": micro_count, "losses": stats["grad_trace"]})
            micro_count += 1
            # 用本步目标质心更新平稳性追踪器（detach，不影响反传），供下一步门控。
            if tracker is not None:
                _c = getattr(raw, "_last_z_tgt_centroid", None)
                if _c is not None:
                    tracker.update(_c)
            (micro_loss / grad_accum).backward()
            agg_loss = agg_loss + micro_loss.detach()
            # parts 是诊断观测：既有未加权核/模态和，也有已部分组合或门控的项，
            # 不能统一当作“未加权损失”。实际计入 total 的权重/PAC/课程/world 因子
            # 见 loss_contrib_*；两者都对 grad_accum 个 microbatch 取均值。
            for k, v in parts.items():
                if torch.is_tensor(v):
                    v = v.detach()
                parts_sum[k] = parts_sum.get(k, 0.0) + v
                if k.startswith(("token_center_anchor_anchor_energy_",
                                 "token_center_anchor_online_energy_",
                                 "token_frontend_center_anchor_anchor_energy_",
                                 "token_frontend_center_anchor_online_energy_")):
                    c8_energy_obs[k] = c8_energy_obs.get(k, 0) + 1
                if k.startswith("token_c9_") and k.endswith((
                        "_img", "_txt")) and any(
                        token in k for token in (
                            "_r_mean_", "_r99_mean_", "_anchor_energy_mean_",
                            "_online_energy_mean_", "_alpha_top_mean_",
                            "_online_trace_min_", "_online_topr_trace_min_",
                            "_raw_loss_d_", "_gate_", "_energy_",
                            "_r99_lt_2_top1_fraction_")):
                    c9_obs[k] = c9_obs.get(k, 0) + 1
                if k.startswith("token_c17_") and any(token in k for token in (
                        "_r_mean_", "_r_min_", "_r_max_", "_lambda_top_mean_",
                        "_lambda_last_mean_", "_online_projection_energy_mean_",
                        "_anchor_projection_energy_mean_", "_raw_loss_")):
                    c17_obs[k] = c17_obs.get(k, 0) + 1
                if (k.startswith("token_local_center_energy_")
                        or k.startswith("token_local_absmax_")
                        or k.startswith("token_spectral_window_")):
                    if v.numel() == 1:
                        # 设备端比较；step 末写 TensorBoard 时才统一取回标量。
                        micro_max.setdefault(k, []).append(v.reshape(()))
            stats_window.update(stats)
            if full_diagnostics and "cross_txt_ce_tokens_last_microbatch" in stats:
                # The count is emitted on diagnostic steps only, avoiding an
                # extra per-microbatch device sync on ordinary steps.
                ce_tokens = int(stats["cross_txt_ce_tokens_last_microbatch"])
                cross_ce_tokens_step += ce_tokens
                cross_ce_active_microbatches += int(ce_tokens > 0)
                cross_ce_counted_microbatches += 1
        stats = stats_window
        if cross_ce_counted_microbatches:
            cross_ce_empty = (cross_ce_counted_microbatches
                              - cross_ce_active_microbatches)
            stats["cross_txt_ce_tokens_step"] = cross_ce_tokens_step
            stats["cross_txt_ce_active_microbatches"] = cross_ce_active_microbatches
            stats["cross_txt_ce_empty_microbatches"] = cross_ce_empty
            stats["cross_txt_ce_empty_fraction"] = (
                cross_ce_empty / cross_ce_counted_microbatches)
        # Final exact window statistics after the last observe. Existing
        # token_std_*/rank_r tags intentionally remain last-microbatch values.
        if writer is not None and full_diagnostics and hasattr(raw, "memory_bank"):
            for mod in ("image", "text"):
                decomp = raw.memory_bank.query_sequence_decomposition(mod, "token", "window")
                if decomp is None:
                    continue
                prefix = f"mbar_final_window_{mod}"
                n_tensor = decomp["n"]
                c_matrix = decomp["C"]
                n_value = float(n_tensor.detach().cpu())
                d_value = int(c_matrix.size(0))
                stats[f"{prefix}_n"] = n_value
                stats[f"{prefix}_mu_l2"] = float(
                    decomp["mu"].detach().norm().cpu())
                sigma = (c_matrix.diagonal() / n_tensor.clamp_min(1.0)).clamp_min(0.0).sqrt()
                stats[f"{prefix}_std_mean"] = float(sigma.mean().cpu())
                stats[f"{prefix}_trace_over_d"] = float(
                    c_matrix.diagonal().sum().detach().cpu()
                    / max(n_value, 1.0) / d_value)

                def _record_spectrum(name, matrix, count, cap):
                    rank = covariance_rank_evidence(count, matrix, rank_cap=cap)
                    if rank["pr_over_d"].value is not None:
                        stats[f"{prefix}_{name}_pr_over_d"] = rank["pr_over_d"].value
                        stats[f"{prefix}_{name}_top1_energy"] = rank["top1"].value
                    if rank["rank99"] is not None:
                        stats[f"{prefix}_{name}_rank99"] = rank["rank99"]
                    stats[f"{prefix}_{name}_rank_cap"] = rank["r"]

                _record_spectrum("total", c_matrix, n_tensor,
                                 min(max(int(n_value) - 1, 0), d_value))
                if not decomp.get("within_valid", False):
                    stats[f"{prefix}_within_valid"] = 0.0
                    continue
                g_value = float(decomp["g"].detach().cpu())
                nu_value = n_value - g_value
                stats[f"{prefix}_g"] = g_value
                stats[f"{prefix}_nu"] = nu_value
                stats[f"{prefix}_within_valid"] = 1.0
                within_cap = min(max(int(nu_value), 0), d_value)
                between_cap = min(max(int(g_value) - 1, 0), d_value)
                stats[f"{prefix}_within_rank_cap"] = within_cap
                stats[f"{prefix}_between_rank_cap"] = between_cap
                _record_spectrum("within", decomp["W"], n_tensor, within_cap)
                _record_spectrum("between", decomp["B"], decomp["g"], between_cap)
                tr_c = c_matrix.diagonal().sum().clamp_min(1e-12)
                stats[f"{prefix}_within_trace_frac"] = float(
                    decomp["W"].diagonal().sum() / tr_c)
                stats[f"{prefix}_between_trace_frac"] = float(
                    decomp["B"].diagonal().sum() / tr_c)
        loss = agg_loss / micro_count
        parts = {k: v / micro_count for k, v in parts_sum.items()}
        # C7-N 能量只在 N_Q>0 的 microbatch 有定义；缺失不能按 0 参与均值。
        # 覆盖率/序列数/token 数仍按全部 microbatch 平均，保留“未覆盖”的事实。
        for prefix in ("token_center_anchor", "token_frontend_center_anchor"):
            for mod in ("img", "txt"):
                for key in ("anchor_energy", "online_energy"):
                    name = f"{prefix}_{key}_{mod}"
                    if name not in parts_sum:
                        continue
                    # parts_sum 只保存累加值；用该 step 的有效 token 数无法逐块恢复
                    # 观测次数，因此在累加阶段另存计数（见 c8_energy_obs）。
                    observations = c8_energy_obs.get(name, 0)
                    if observations:
                        parts[name] = parts_sum[name] / observations
                    else:
                        parts.pop(name, None)
        # C9 的均值/能量/谱尺度只在有选中序列或有效在线迹的 microbatch 出现；
        # 未定义不能按 0 参与平均。计数/原因码沿用 parts 的 microbatch 平均口径。
        for name, observations in c9_obs.items():
            if observations:
                parts[name] = parts_sum[name] / observations
        # 合格率按本 step 全部 microbatch 的选中/观测 token 总数计算，
        # 而不是对各 microbatch 的比例做不加权平均。
        for mod in ("img", "txt"):
            name = f"token_c9_eligible_fraction_{mod}"
            if name not in parts_sum:
                continue
            observed = parts_sum.get(f"token_c9_observed_tokens_{mod}", 0.0)
            selected = parts_sum.get(f"token_c9_tokens_{mod}", 0.0)
            eligible = selected / observed if float(observed) > 0.0 else 0.0
            parts[name] = eligible
            excluded_name = f"token_c9_excluded_fraction_{mod}"
            parts[excluded_name] = 1.0 - eligible
        for name, observations in c17_obs.items():
            if observations:
                parts[name] = parts_sum[name] / observations
        contrib = {k: v / micro_count for k, v in contrib_sum.items()}
        # 梯度范数 + 可选裁剪：max_grad_norm<=0 时不裁剪；有 writer 时仍记录范数，
        # 用于诊断 bf16 下梯度爆炸/消失或某分支梯度为 0（多分支加权损失下 loss 曲线看不出）。
        # max_grad_norm>0 时必须裁剪并取得范数；只记录不裁剪且无 writer 时，
        # total_norm 没有消费者，跳过全参数范数归约，避免纯观测开销。
        update_scope = resolve_update_scope(cfg, step)
        # C192 replay is also backward: apply C193's scope mask only after both
        # the main loss and correction have populated gradients.  Group norms
        # must likewise observe the final, post-correction gradients.
        joint_stats = joint_recorder.backward() if joint_recorder is not None else None
        active_params = activate_update_scope(raw, update_scope, trainable_params)
        if writer is not None:
            stats.update(scope_stats(update_scope, active_params, trainable_params))
        group_norms = (
            _grad_norms_by_param_group(optimizer)
            if writer is not None and full_diagnostics else {}
        )
        total_norm = (
            _grad_norm_without_redundant_scaling(active_params, max_grad_norm)
            if max_grad_norm > 0 or writer is not None else None
        )
        optimizer.step()
        polar_stats = raw.retract_text_head_polar()
        if polar_stats and full_diagnostics:
            stats.update({f"text_head_polar_{k}": v for k, v in polar_stats.items()})
        raw.commit_sample_queue()
        raw.commit_teacher_key_queue()
        raw.commit_frozen_bank_queue()
        raw.commit_teacher_memory()
        raw.commit_sequence_mean_memory(step)
        if writer is not None and getattr(raw, "sequence_mean_memory", None) is not None \
                and raw.sequence_mean_memory.enabled and full_diagnostics:
            for _mod in ("image", "text"):
                stats[f"pooled_mean_pr_capacity_evicted_{_mod}"] = int(
                    raw.sequence_mean_memory.last_capacity_evicted[_mod])
                stats[f"pooled_mean_pr_invalid_committed_{_mod}"] = int(
                    raw.sequence_mean_memory.last_invalid_rows[_mod])
        raw.commit_native_pool_means()
        if response_after is not None and rank == 0:
            import json
            response_record = {"step": step, "before": response_before,
                               "after": response_after()}
            with open(update_response_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(response_record, ensure_ascii=False) + "\n")
        raw.memory_bank.commit_step_ema()
        if joint_stats:
            stats.update(joint_stats)
        apply_pac_schedule(optimizer, step, schedule_total, cfg)
        update_target(raw, ema_decay_at(step, schedule_total, cfg),
                      scope=update_scope)
        next_micro_step += grad_accum
        raw.global_micro_step = next_micro_step
        step_time = time.time() - t0
        if layer_trace is not None:
            layer_trace.end_step(step)
        t_log = time.time()

        if writer is not None:
            loss_value = float(loss.detach())
            parts_cpu = _as_float_values(parts)
            stats_cpu = _as_float_values(stats)
            total_norm_value = float(total_norm)
            writer.add_scalar("train/loss", loss_value, step)
            for k, v in parts_cpu.items():
                writer.add_scalar(f"train/{k}", v, step)
            # 诊断统计：z_std / cross_cos_sim / txt_acc / M̄ 等（重项按 diag_every 采集）。
            for k, v in stats_cpu.items():
                if isinstance(v, dict):
                    continue  # grad_trace 等结构化诊断只写 JSONL
                writer.add_scalar(f"train/{k}", v, step)
            micro_max_cpu = {}
            for k, values in micro_max.items():
                stacked = torch.stack(values)
                argmax = int(stacked.argmax().item())
                max_value = float(stacked.max())
                writer.add_scalar(f"train/{k}_max", max_value, step)
                writer.add_scalar(f"train/{k}_argmax_micro", argmax, step)
                micro_max_arg[k] = argmax
                micro_max_cpu[k] = max_value
            trace_path = os.environ.get("JEPA_MICRO_TRACE", "")
            if trace_path and rank == 0:
                import json
                record = {"step": step, "sources": micro_sources, "max": micro_max_cpu,
                          "argmax": micro_max_arg}
                with open(trace_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if grad_trace_records and rank == 0:
                import json
                grad_path = os.environ.get("JEPA_GRAD_TRACE")
                if grad_path:
                    with open(grad_path, "a", encoding="utf-8") as f:
                        for record in grad_trace_records:
                            f.write(json.dumps({"step": step, **record},
                                               ensure_ascii=False) + "\n")
            # 文本长度是整个 optimizer window 的汇总/极值，覆盖最后一个 microbatch 的
            # 同名字段；nonpad_frac 用总 nonpad / 总位置重新计算，而非各批比例的均值。
            if text_nonpad is not None:
                text_nonpad_value = float(text_nonpad.detach())
                writer.add_scalar("train/txt_nonpad_tokens", text_nonpad_value, step)
                writer.add_scalar("train/txt_nonpad_frac",
                                   text_nonpad_value / max(1, text_positions), step)
                writer.add_scalar("train/txt_pad_frac",
                                   1.0 - text_nonpad_value / max(1, text_positions), step)
                writer.add_scalar("train/txt_len_mean",
                                   text_nonpad_value / max(1, text_samples), step)
                writer.add_scalar("train/txt_len_min", float(text_len_min), step)
                writer.add_scalar("train/txt_len_max", float(text_len_max), step)
            for source, count in source_counts.items():
                if source not in source_tags:
                    base = _source_tag(source)
                    tag = base
                    suffix = 2
                    while tag in source_tags.values():
                        tag = f"{base}_{suffix}"
                        suffix += 1
                    source_tags[source] = tag
            if source_counts:
                for source, tag in source_tags.items():
                    writer.add_scalar(
                        f"data/source_frac/{tag}",
                        source_counts.get(source, 0) / max(1, samples_this_step), step,
                    )
            contrib_cpu = _as_float_values(contrib)
            contrib_sum_value = 0.0
            for k, v in contrib_cpu.items():
                writer.add_scalar(f"train/{k}", v, step)
                contrib_sum_value += v
            writer.add_scalar("train/loss_contrib_sum", contrib_sum_value, step)
            writer.add_scalar("train/loss_recon_residual", loss_value - contrib_sum_value, step)
            for name, norm in _as_float_values(group_norms).items():
                writer.add_scalar(f"train/grad_norm_{name}", norm, step)
            for index, group in enumerate(optimizer.param_groups):
                name = group.get("name") or f"group{index}"
                if group.get("lr") is not None:
                    writer.add_scalar(f"train/lr_{name}", group["lr"], step)
            cur_lr = optimizer.param_groups[0].get("lr")
            if cur_lr is not None:
                writer.add_scalar("train/lr", cur_lr, step)
            writer.add_scalar("train/grad_norm", total_norm_value, step)
            # 与 clip_grad_norm_ 的系数同口径；不在 optimizer.step 前额外读取 CUDA 标量。
            clip_coef = (
                min(1.0, max_grad_norm / (total_norm_value + 1e-6))
                if max_grad_norm > 0 else 1.0
            )
            writer.add_scalar("train/grad_clipped", float(clip_coef < 1.0), step)
            writer.add_scalar("train/grad_clip_coef", clip_coef, step)
            writer.add_scalar("train/step_time_ms", step_time * 1000.0, step)
            writer.add_scalar("train/batch_fn_time_ms", batch_fn_time * 1000.0, step)
            writer.add_scalar("train/images_per_sec", samples_this_step / max(step_time, 1e-9), step)
            if device.type == "cuda":
                writer.add_scalar("train/gpu_mem_gb", torch.cuda.max_memory_allocated() / 1e9, step)
            if full_diagnostics:
                ema_l2 = _ema_l2(raw)
                if ema_l2 is not None:
                    writer.add_scalar("train/ema_l2", ema_l2, step)
            if cfg.pac_enabled:
                writer.add_scalar("train/p_anchor", pac_anchor_prob(step, schedule_total, cfg), step)
            if getattr(cfg, "curriculum_dynamic_gating", False):
                if drift_val is not None:
                    writer.add_scalar("train/z_drift", drift_val, step)
                _stat = 1.0 if (drift_val is not None and drift_val < cfg.curriculum_eps) else 0.0
                writer.add_scalar("train/stationary", _stat, step)
            if getattr(cfg, "curriculum_use_mbar_delta", False):
                if mbar_delta_val is not None:
                    writer.add_scalar("train/mbar_delta", mbar_delta_val, step)
                _dstat = 1.0 if (mbar_delta_val is not None and abs(mbar_delta_val) < cfg.curriculum_mbar_delta_eps) else 0.0
                writer.add_scalar("train/mbar_stationary", _dstat, step)
            if cfg.curriculum_enabled:
                writer.add_scalar(
                    "train/stage",
                    {"S1": 1, "S2": 2, "S3": 3}.get(
                        curriculum_stage(step, schedule_total, cfg, drift=drift_val, mbar_delta=mbar_delta_val), 0
                    ),
                    step,
                )

        log_time = time.time() - t_log
        if writer is not None:
            writer.add_scalar("train/log_time_ms", log_time * 1000.0, step)
        t_ckpt = time.time()
        # 周期落盘（小磁盘友好）：先删旧文件与残留 .tmp 再写，把峰值占用从 2×（旧+新）降到 1×，
        # 使单文件滚动存盘能在仅剩约一个 ckpt 空间的磁盘上持续运行。代价：写盘中途崩溃会丢失上一个
        # checkpoint（最多倒退 save_every 步）；写完成后 os.replace 保证新文件原子可见。
        if rank == 0 and save_path and save_every > 0 and step % save_every == 0 and step < steps:
            tmp = save_path + ".tmp"
            for _p in (tmp, save_path):
                if os.path.exists(_p):
                    os.remove(_p)
            save_checkpoint(tmp, raw, cfg, vocab_size, tokenizer_meta=tokenizer_meta,
                            save_dtype=save_dtype, optimizer=optimizer, step=step,
                            rng_state=_capture_rng(),
                            global_micro_step=next_micro_step)
            os.replace(tmp, save_path)
            print(f"[ckpt] 周期保存 step {step} → {save_path}", flush=True)

        if rank == 0 and (step == 1 or step % 25 == 0 or step == steps):
            if writer is None:
                parts_cpu = _as_float_values(parts)
                loss_value = float(loss.detach())
            detail = " ".join(
                f"{k}={v:.3f}" for k, v in parts_cpu.items()
                if isinstance(v, (int, float))
                and not k.startswith(("token_window_", "token_local_")))
            if not isinstance(loss_value, float):
                loss_value = float(loss_value)
            extra = f" | p_anchor={pac_anchor_prob(step, schedule_total, cfg):.3f}" if cfg.pac_enabled else ""
            stage_str = f" stage={curriculum_stage(step, schedule_total, cfg, drift=drift_val, mbar_delta=mbar_delta_val)}" if cfg.curriculum_enabled else ""
            drift_str = (
                (f" drift={drift_val:.4f}" if drift_val is not None else " drift=none")
                if getattr(cfg, "curriculum_dynamic_gating", False) else ""
            )
            print(f"step {step:4d} | loss {loss_value:.4f} | {detail}{extra}{stage_str}{drift_str}", flush=True)
        if writer is not None:
            writer.add_scalar("train/ckpt_time_ms", (time.time() - t_ckpt) * 1000.0, step)
            writer.add_scalar("train/step_wall_ms", (time.time() - t_step_wall) * 1000.0, step)
    return model


def train_flow_stage(model, batch_fn, device, steps, lr, optim="adamw", rank=0, writer=None,
                     max_grad_norm=1.0, start_step=0, optimizer=None, save_callback=None,
                     save_every=0):
    """Flow 阶段（§4.2(e)）：冻结 E_ξ/E_θ 与解码器，只训速度场 v_ψ，不 update_target。

    p_1（冻结目标 latent 分布）静止是 Flow Matching 运输映射 well-posed 的前提；
    与 V-JEPA 2「冻结世界模型、单独训视觉解码器」同构。主训练完成后调用。
    多卡下走 model(..., mode="flow")：encoder/decoder 参数不参与本前向，靠 DDP 的
    find_unused_parameters=True 跳过，只同步 velocity 梯度（该参数会强制 use_orig_params）。
    """
    raw = _unwrap(model)
    if raw.velocity is None:
        raise ValueError("Flow 阶段需要 flow_enabled=True（模型未启用速度场 v_ψ）。")
    model.train()
    if optimizer is None:
        optimizer = build_optimizer(
            [p for p in raw.velocity.parameters() if p.requires_grad], lr, optim
        )
    def _as_float_values(mapping):
        tensor_keys = [k for k, v in mapping.items() if torch.is_tensor(v)]
        if not tensor_keys:
            return dict(mapping)
        values = torch.stack([mapping[k].detach().float().reshape(()) for k in tensor_keys]).tolist()
        out = {k: v for k, v in mapping.items() if k not in tensor_keys}
        out.update(zip(tensor_keys, values))
        return out

    flow_params = [p for p in raw.velocity.parameters() if p.requires_grad]
    for step in range(start_step + 1, steps + 1):
        t_step_wall = time.time()
        t0 = time.time()
        img, txt = batch_fn()
        with maybe_autocast(device):
            loss, parts, _ = model(img, txt, mode="flow")
        optimizer.zero_grad()
        loss.backward()
        total_norm = (
            _grad_norm_without_redundant_scaling(flow_params, max_grad_norm)
            if max_grad_norm > 0 or writer is not None else None
        )
        optimizer.step()
        step_time = time.time() - t0
        t_log = time.time()
        should_print = rank == 0 and (step == 1 or step % 25 == 0 or step == steps)
        # 无 TensorBoard 且本步不打印时，不把 CUDA 标量拉回主机；否则每个 micro-step
        # 都会为日志额外同步一次，破坏异步流水。需要日志或打印时才统一批量转换。
        if writer is not None or should_print:
            parts_cpu = _as_float_values(parts)
            loss_value = float(loss.detach())
        if writer is not None:
            writer.add_scalar("flow/loss", loss_value, step)
            for k, v in parts_cpu.items():
                writer.add_scalar(f"flow/{k}", v, step)
            writer.add_scalar("flow/grad_norm", float(total_norm), step)
            writer.add_scalar("flow/step_time_ms", step_time * 1000.0, step)
            writer.add_scalar("flow/images_per_sec", img.size(0) / max(step_time, 1e-9), step)
        if should_print:
            print(f"flow-stage {step:4d} | flow {parts_cpu['flow']:.4f} "
                  f"| flow_cond {parts_cpu['flow_cond']:.4f}", flush=True)
        log_time = time.time() - t_log
        if writer is not None:
            writer.add_scalar("flow/log_time_ms", log_time * 1000.0, step)
        # 与主训练共用 save_every：中间步仅按间隔保存，最终步由调用方统一保存。
        # save_every=0 时不再每步写完整模型/优化器；需要逐 step 断点时显式设为 1。
        if (rank == 0 and step < steps and save_callback is not None
                and save_every > 0 and step % save_every == 0):
            save_callback(step, optimizer)
        if writer is not None:
            writer.add_scalar("flow/step_wall_ms", (time.time() - t_step_wall) * 1000.0, step)
    return model, optimizer


def _cast_floating(obj, dtype):
    """递归把 state_dict 中的浮点张量转成 dtype 并移回 CPU（非浮点张量与 python 标量原样保留）。"""
    if torch.is_tensor(obj):
        return obj.detach().to("cpu", dtype) if torch.is_floating_point(obj) else obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _cast_floating(v, dtype) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_cast_floating(v, dtype) for v in obj)
    return obj


def apply_relation_norm_resume_guard(cfg, requested):
    """结构开关在 resume 时只能沿用；换结构必须使用 init-from 新实验。"""
    current = str(getattr(cfg, "relation_norm_position", "pre"))
    if requested is not None and requested != current:
        raise ValueError(
            "resume 不允许切换 relation_norm_position；请用 --init-from 开始新实验")
    return current


def apply_modality_update_resume_guard(cfg, args):
    """课程调度按全局 step 恢复；改变模式/阶段表必须开 init-from 新实验。"""
    fields = ("modality_update_mode", "modality_update_pattern",
              "modality_update_schedule")
    for field in fields:
        requested = getattr(args, field, None)
        current = str(getattr(cfg, field, ""))
        if requested is not None and str(requested) != current:
            raise ValueError(
                f"resume 不允许切换 {field}（{current!r} → {requested!r}）；"
                "请用 --init-from 开始新课程")
    return cfg


def apply_joint_window_resume_guard(cfg, requested):
    """C192 changes gradient accumulation semantics; resume must not toggle it."""
    if requested is not None and bool(requested) != bool(
            getattr(cfg, "joint_window_spectral_correction", False)):
        raise ValueError(
            "resume 不允许切换 joint_window_spectral_correction；"
            "请用 --init-from 开始新实验")
    return cfg


def apply_c70_resume_query_mode(cfg, cli_query_mode):
    """resume 默认沿用 ckpt；显式 CLI 可覆盖这个不改变权重形状的实验开关。"""
    if cli_query_mode is not None:
        if cli_query_mode not in ("legacy", "ctx", "alternate"):
            raise ValueError("cross_pred_query_mode 只支持 legacy|ctx|alternate")
        cfg.cross_pred_query_mode = cli_query_mode
    return cfg


def apply_c111_resume_overrides(cfg, args):
    """Apply explicit resume overrides that cannot change parameter shapes.

    C111 added the source-ranking scalars.  C115 found that grad checkpointing
    and C78 frontend-anchor weights were also silently replaced by checkpoint
    cfg even though their CLI defaults are tri-state/None.  ``None`` preserves
    the restored value; an explicit False/0 must still override it.
    """
    if getattr(args, "cross_ms_weight", None) is not None:
        cfg.cross_ms_weight = args.cross_ms_weight
    if getattr(args, "cross_ms_max_sources", None) is not None:
        cfg.cross_ms_max_sources = args.cross_ms_max_sources
    if getattr(args, "cross_ms_other_detach", None) is not None:
        cfg.cross_ms_other_detach = args.cross_ms_other_detach
    if getattr(args, "grad_checkpoint", None) is not None:
        cfg.grad_checkpoint = bool(args.grad_checkpoint)
    if getattr(args, "cross_text_decoder_grad_block", None) is not None:
        cfg.cross_text_decoder_grad_block = float(args.cross_text_decoder_grad_block)
    for name in ("token_frontend_center_anchor_weight",
                 "token_frontend_center_anchor_img_weight"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(cfg, name, float(value))
    # C127 是可在旧 ckpt 上显式开启的实验开关；None 保留 resume cfg。
    for name in ("pooled_mean_pr_weight", "pooled_mean_pr_eps",
                 "pooled_mean_pr_memory_capacity",
                 "pooled_mean_pr_memory_max_age"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(cfg, name, value)
    if getattr(args, "image_recon_reduction", None) is not None:
        cfg.image_recon_reduction = args.image_recon_reduction
    if getattr(args, "rgb_normalization", None) is not None:
        cfg.rgb_normalization = args.rgb_normalization
    rgb_stats = getattr(args, "_rgb_stats", None)
    if rgb_stats:
        cfg.rgb_normalization = "fixed"
        cfg.rgb_mean = tuple(rgb_stats.get("mean", ()))
        cfg.rgb_scale = tuple(rgb_stats.get("scale", ()))
        cfg.rgb_stats_n_images = int(rgb_stats.get("n_images", 0) or 0)
        cfg.rgb_stats_source = str(rgb_stats.get("source", ""))
        cfg.rgb_stats_sha256 = str(rgb_stats.get("sha256", ""))
    return cfg


def restore_sequence_mean_memory_from_blob(bank, resume_blob, current_step=None):
    """Restore exact rows; never silently lose a nonempty enabled FIFO.

    Missing state is allowed only for a pre-C127/zero-capacity checkpoint.
    An empty schema-v1 state may accompany an explicit first enable.  Capacity
    overrides may keep the newest rows when shrinking; max-age must match.
    """
    sequence_state = resume_blob.get("sequence_mean_memory")
    ckpt_cfg = resume_blob.get("cfg") or {}
    if hasattr(ckpt_cfg, "__dict__"):
        ckpt_cfg = vars(ckpt_cfg)
    ckpt_capacity = int(ckpt_cfg.get("pooled_mean_pr_memory_capacity", 0) or 0)
    if not sequence_state:
        if ckpt_capacity > 0:
            raise RuntimeError(
                "曾启用 pooled_mean_pr_memory_capacity 的 resume 缺少 "
                "sequence_mean_memory；拒绝静默从空 FIFO 续训")
        print("[C127] checkpoint 无 sequence_mean_memory；"
              "本次按显式配置从空 FIFO 冷启动，不恢复历史序列行")
        return
    saved_rows = sequence_state.get("rows") or {}
    nonempty = any(len(saved_rows.get(mod, [])) for mod in ("image", "text"))
    # Capacity overrides intentionally keep the newest rows when shrinking.
    # A previously disabled/empty bank has no age semantics to preserve.
    bank.load_state_dict(
        sequence_state, strict_capacity=False,
        strict_max_age=nonempty or ckpt_capacity > 0)
    if current_step is not None and nonempty:
        newest = max(step for values in bank.steps.values() for step in values)
        if newest > int(current_step):
            raise RuntimeError(
                f"FIFO newest update step {newest} > resume step {current_step}")


def resolve_resume_micro_step(resume_blob, cfg):
    """C70：恢复全局 microbatch 相位；旧 legacy checkpoint 可由 step*g 推导。"""
    if resume_blob is None:
        return None
    value = resume_blob.get("global_micro_step")
    if value is None:
        if getattr(cfg, "cross_pred_query_mode", "legacy") != "legacy":
            raise ValueError("C70 ctx/alternate resume 需要 checkpoint.global_micro_step")
        return None
    value = int(value)
    if value < 0:
        raise ValueError("checkpoint.global_micro_step 必须为非负整数")
    return value


def save_checkpoint(path, model, cfg, vocab_size, tokenizer_meta=None, save_dtype="fp32",
                    optimizer=None, step=0, rng_state=None, flow_optimizer=None,
                    flow_step=0, flow_target_steps=0, global_micro_step=None):
    """落盘模型权重 + 续训所需完整状态（供 inference 加载与 training --resume 续训）。

    tokenizer_meta：字符级为 {"type": "char", "itos": [...]}，
    LLaDA 为 {"type": "llada", "model": "GSAI-ML/LLaDA-8B-Instruct"}。
    save_dtype="bf16" 时权重转 bf16 再落盘（3b 档约 13.7GB，fp32 约 27.4GB）；
    inference 的 load_state_dict 会自动把 bf16 拷贝回 fp32 参数。
    optimizer / step / rng_state 为续训状态（--resume 恢复）；inference 忽略这些键。
    """
    # 小磁盘场景：设 JEPA_SAVE_NO_OPTIMIZER=1 则不持久化优化器状态，ckpt 缩小约 30%（1b 档 ~10G→~7.6G）。
    # resume 时 optimizer 为 None 会被自动跳过（重新初始化优化器），适用于从头训练的磁盘受限过夜场景；
    # 不设该变量时行为不变（仍保存完整续训状态）。
    if os.environ.get("JEPA_SAVE_NO_OPTIMIZER") == "1":
        optimizer = None
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # 统一落盘 dtype：save_dtype="bf16" 时，model 权重与 optimizer moments 降到 bf16；
    # step 保持 fp32（Adafactor bias correction 依赖整数步数精度）；rng 的 uint8 非浮点原样保留。
    state = model.state_dict_for_save()
    # C43 的 pooled EMA 是统计量而非可训练权重：bf16 存档也保留 fp32。
    # 增量记忆 M̄ 的矩以 fp32 单独落盘（不参与 _cast_floating，统计量需精度），resume 时恢复。
    memory_bank_state = model.memory_bank.state_dict() if hasattr(model, "memory_bank") else None
    sequence_mean_state = (model.sequence_mean_memory.state_dict()
                           if hasattr(model, "sequence_mean_memory") else None)
    optimizer_state = optimizer.state_dict() if optimizer is not None else None
    flow_optimizer_state = flow_optimizer.state_dict() if flow_optimizer is not None else None
    if save_dtype == "bf16":
        # 逐张量转到 CPU 再降精度，避免在 GPU 上额外驻留一份权重。
        native_mean_state = {
            k: (v.float() if v.is_floating_point() else v)
            for k, v in state.items()
            if k.startswith("np_") or k.startswith("cpd_text_nomask_")}
        state = _cast_floating(
            {k: v for k, v in state.items() if k not in native_mean_state},
            torch.bfloat16)
        state.update(native_mean_state)
        if optimizer_state is not None:
            # moments（row_var/col_var）降 bf16，load_state_dict 会按 param dtype 自动 cast 回 fp32；
            # step 保持 fp32，避免步数 >256 后 bf16 无法精确表示整数导致的精度损失。
            optimizer_state = {
                "state": {
                    pid: {
                        name: (val if name == "step" else _cast_floating(val, torch.bfloat16))
                        for name, val in pstate.items()
                    }
                    for pid, pstate in optimizer_state["state"].items()
                },
                "param_groups": optimizer_state["param_groups"],
            }
        if flow_optimizer_state is not None:
            flow_optimizer_state = _cast_floating(flow_optimizer_state, torch.bfloat16)
            # 与主 optimizer 相同：step 不降到 bf16。
            for pstate in flow_optimizer_state.get("state", {}).values():
                if "step" in pstate and torch.is_tensor(pstate["step"]):
                    pstate["step"] = pstate["step"].float()
    torch.save(
        {
            "model": state,
            "cfg": dataclasses.asdict(cfg),
            "vocab_size": vocab_size,
            "tokenizer_meta": tokenizer_meta,
            "step": step,
            "optimizer": optimizer_state,
            "flow_optimizer": flow_optimizer_state,
            "flow_step": int(flow_step),
            "flow_target_steps": int(flow_target_steps),
            "global_micro_step": global_micro_step,
            "rng_state": rng_state,
            "memory_bank": memory_bank_state,
            "sequence_mean_memory": sequence_mean_state,
        },
        path,
    )
    print(f"checkpoint 已保存: {path}（dtype={save_dtype}，step={step}）")


def compile_for_training(model, enabled, device):
    """训练侧 torch.compile 开关（不改变数学，仅算子融合 / 代码生成加速）。

    按子模块编译而非整模型：在线编码器主干（image/text/shared_online）+ 预测器
    （image/text_predictor）+ 解码器（image/text_decoder）。编码器内 SSM 的对角扫描
    若触发 graph break，torch.compile 会自动把该段回落 eager、其余线性/注意力/MLP 段
    仍被融合，不影响正确性。

    为什么不整模型编译：DDP(find_unused_parameters=True) + 动态 shape + EMA 目标每步
    load_state_dict 会让整图反复重编译，收益不稳；按子模块编译隔离风险，且编译必须在
    DDP wrap 之前完成（compile → DDP 是推荐顺序）。

    审计结论（除主干外还能加的部分）：
      ✓ 已编译：online 编码器主干、预测器、解码器（纯 matmul/attn/MLP，收益高、风险低）。
      · 可选未编译：target 编码器（EMA、no_grad，结构稳定可编译但收益较低）、
        velocity 流场（含采样循环，可能 graph break，暂缓）、proj（太小不值得）。
      ✗ 不编译：memory_bank（非 nn.Module 的在线统计）、anchor（EMA 副本）。
    CPU 下默认跳过（tiny 冒烟编译开销 > 收益）；--compile 1 可强制在 CPU 上开启用于验证。
    """
    if not enabled or not hasattr(torch, "compile"):
        return
    raw = model.module if isinstance(model, DDP) else model
    # CUDA 上不用 reduce-overhead（CUDA Graphs）：它复用输出张量存储，而本模型一次
    # forward 内多次调用不同 compiled 子模块（online/target encoder、predictor、decoder，
    # image/text），后一次 graph replay 会覆写前一次 backward 仍需的激活 → backward 崩
    # （"accessing tensor output of CUDAGraphs that has been overwritten"）。
    # default 仍走 inductor 算子融合（保留主要加速），但不捕获 graph、输出不复用存储，autograd 安全。
    mode = "default"
    compiled = []
    for name in ("image_online", "text_online", "shared_online", "predictor",
                 "img_from_txt", "txt_from_img", "image_decoder", "text_decoder"):
        mod = getattr(raw, name, None)
        if mod is not None:
            setattr(raw, name, torch.compile(mod, mode=mode))
            compiled.append(name)
    return compiled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=list(PRESETS), default=None,
                        help="模型规模预设（默认见 model/config.py；不传=1b，CUDA 生产默认）")
    # 模型规模（覆盖 preset 默认值）
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--patch-size", type=int, default=None)
    parser.add_argument("--dim", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None, help="解码器层数")
    parser.add_argument("--frontend-depth", type=int, default=None)
    parser.add_argument("--core-depth", type=int, default=None)
    parser.add_argument("--core-attn-layers", type=int, default=None)
    parser.add_argument("--relation-norm-position", choices=["pre", "post"], default=None,
                        help="C169：关系核心 attention 与跨模态 reader 的 Norm 位置；默认 pre，resume 不可切换")
    parser.add_argument("--modality-update-mode",
                        choices=["all", "text", "image", "cycle", "phases"], default=None,
                        help="C193：按 optimizer step 限制参数/EMA；all=旧行为，phases=顺序阶段")
    parser.add_argument("--modality-update-pattern", default=None,
                        help="cycle 模式，如 text,image,joint,joint")
    parser.add_argument("--modality-update-schedule", default=None,
                        help="phases 模式，如 text:100,image:100,joint:300；按全局 step，resume 禁改")
    parser.add_argument("--text-max-len", type=int, default=None)
    parser.add_argument("--heads", type=int, default=None)
    # 主干选型（§2.2.5）
    parser.add_argument("--backbone", choices=["transformer", "mamba", "hybrid"], default=None)
    parser.add_argument("--attn-layers", type=int, default=None)
    # h/psi 反塌缩统计的跨 microbatch M̄ 窗口开关。
    parser.add_argument("--psi-h-ac-buffer", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="h 反塌缩统计跨 grad_accum microbatch 合并（默认开启；传 0 退回 per-microbatch 单因子对照）")
    parser.add_argument("--psi-var-ac-buffer", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="psi 输出 Z* 方差正则接入 M̄（默认开启；传 0 退回 per-microbatch 矩的单因子对照）")
    # 图像前端（§2.2.7）：patch（单层卷积）/ siglip2（LLaDA-V 前端：SigLIP-2 + MLP）
    parser.add_argument("--text-frontend", choices=["patch", "siglip2_text"], default=None)
    parser.add_argument("--siglip2-text-model", type=str, default=None)
    parser.add_argument("--freeze-text-tower", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--image-frontend", choices=["patch", "siglip2"], default=None)
    parser.add_argument("--siglip2-model", type=str, default=None)
    parser.add_argument("--freeze-vision", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--freeze-frontend-txt", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C18：冻结文本输入嵌入/位置/frontend（head 前）；默认 0")
    parser.add_argument("--freeze-frontend-img", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C18：冻结图像 patch 嵌入/位置/frontend（head 前）；默认 0")
    parser.add_argument("--train-native-connector-txt", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C53：冻结文本 frontend 时仅训练 SigLIP patch_embed.proj；默认 0")
    parser.add_argument("--train-native-connector-img", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C53：冻结图像 frontend 时仅训练 SigLIP patch_embed.proj；默认 0")
    parser.add_argument("--native-text-no-mask", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C57：仅取消 SigLIP 原生文本塔内部 key mask，下游 valid 不变；默认 0")
    parser.add_argument("--text-head-input-norm", choices=["none", "running_std"], default=None,
                        help="C195：文本 head 前逐维 running 标准化；默认 none")
    parser.add_argument("--text-head-norm-momentum", type=float, default=None,
                        help="C195：running 标准化 EMA 动量；默认 0.01")
    parser.add_argument("--text-head-residual-scale", type=float, default=None,
                        help="C195：固定 JL 残差分支权重；0 关闭（默认）")
    parser.add_argument("--text-head-lowrank-rank", type=int, default=None,
                        help="C195b：P + U Vᵀ 可训练低秩残差 rank；0 关闭（默认）")
    parser.add_argument("--text-head-jl-seed", type=int, default=None,
                        help="C195：固定 JL 残差/固定头种子；默认 20261211")
    parser.add_argument("--freeze-text-head", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C195：冻结文本 head（配合固定 JL 头 ckpt）；默认 0")
    parser.add_argument("--text-head-polar-retract", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C196：每个 optimizer step 后回拉文本 head 到行正交 polar 因子；默认 0")
    # 训练编排默认值集中在 model/config.py（单一事实源；training/train_config.py 为兼容 re-export）；以下一律 default=None，
    # parse 后由 DEFAULTS 回填。不要在这里写死数值，避免与入口脚本漂移。
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--schedule-steps", type=int, default=None,
                        help="课程/PAC/交叉掩码的归一化总步数（默认=--steps）；短程诊断可设为原长训练步数")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="单次前向 microbatch（默认见 model/config.py=1；资源、更新延迟与样本条件允许时可显式设为 2/4）")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--optim", choices=["adamw", "adafactor", "adamw8bit"], default=None)
    parser.add_argument("--max-grad-norm", type=float, default=None,
                        help="梯度裁剪阈值（0=不裁剪，仍记录 grad_norm 供诊断爆炸/消失；>0 时裁剪到该范数；默认见 model/config.py）")
    parser.add_argument("--grad-accum", type=int, default=None,
                        help="梯度累积步数（>1 等效增大有效 batch；默认见 model/config.py=4，§2.2.14.16.4：让 M̄ B_eff 生效）")
    # 交叉掩码（§3.2 式 18）与 PAC（§3.4 式 21）
    parser.add_argument("--cross-mask", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--cross-text-all-mask-query", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="文本→图像跨模态 CE 使用全 mask 文本 query（默认关闭）")
    parser.add_argument("--cross-text-dense-ce", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="跨模态文本 CE 监督全部有效位置；必须同时开启全 mask query（默认关闭）")
    parser.add_argument("--cross-text-content-only-ce", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C52：dense 跨模态 CE 排除 tokenizer 特殊/句界 ID；默认关闭")
    parser.add_argument("--cross-text-decoder-valid", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C47：跨模态文本 decoder 接收目标 valid（内容位置/pad 隔离）；默认关闭")
    parser.add_argument("--cross-text-decoder-grad-block", type=float, default=None,
                        help="C117：0=旧行为，1=跨模态文本CE不更新decoder参数；自重建不受影响")
    parser.add_argument("--cross-cf-weight", type=float, default=None,
                        help="other-source 反事实 CE 排序权重；other 分支 detach，默认 0")
    parser.add_argument("--cross-cf-margin", type=float, default=None)
    parser.add_argument("--cross-cf-other-detach",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="1=other 分支 stop-gradient（默认）；0=保留完整 own-other 差分梯度")
    parser.add_argument("--cross-target-logit-weight", type=float, default=None,
                        help="C100：正确 token own-other 平均 logit margin 权重；默认 0")
    parser.add_argument("--cross-ms-weight", type=float, default=None,
                        help="C111：同 step 多源 logistic CE ranking 权重；默认 0")
    parser.add_argument("--cross-ms-max-sources", type=int, default=None)
    parser.add_argument("--cross-ms-other-detach",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--cross-zero-util-weight", type=float, default=None,
                        help="C25：own CE 相对 detached zero-attention 基线的 utility 权重，默认 0")
    parser.add_argument("--cross-zero-util-margin", type=float, default=None)
    parser.add_argument("--cross-txt-reader", choices=["attention", "relation_field", "linear"], default=None,
                        help="C28：文本 query 的图像源读取基元，默认 attention")
    parser.add_argument("--relation-field-k", type=int, default=None)
    parser.add_argument("--relation-field-rank", type=int, default=None)
    parser.add_argument("--relation-field-lambda", type=float, default=None)
    parser.add_argument("--relation-field-eta", type=float, default=None)
    parser.add_argument("--cross-txt-q-adapter", choices=["none", "lif", "gelu"],
                        default=None, help="C66：txt_from_img 的逐位置 Q 残差适配器")
    parser.add_argument("--cross-txt-q-adapter-ratio", type=float, default=None)
    parser.add_argument("--cross-txt-q-adapter-beta", type=float, default=None)
    parser.add_argument("--cross-txt-q-adapter-threshold", type=float, default=None)
    parser.add_argument("--cross-txt-q-adapter-steps", type=int, default=None)
    parser.add_argument("--cross-txt-q-adapter-gamma", type=float, default=None)
    parser.add_argument("--native-pool-distill-weight", type=float, default=None)
    parser.add_argument("--native-pool-text-last-nomask",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--native-pool-distill-eps", type=float, default=None)
    parser.add_argument("--native-pool-residual-weight", type=float, default=None)
    parser.add_argument("--native-pool-residual-alpha", type=float, default=None)
    parser.add_argument("--native-token-distill-weight", type=float, default=None)
    parser.add_argument("--native-pool-shared-adapter", type=int, default=None,
                        help="§2.2.29(b)：image/text 教师适配器共享同一线性映射")
    parser.add_argument("--teacher-token-anchor-weight", type=float, default=None,
                        help="§2.2.29 token 级教师锚定权重（固定共享投影，默认 0）")
    parser.add_argument("--teacher-token-anchor-seed", type=int, default=None,
                        help="固定教师 token 投影的构造种子（默认 20261211）")
    parser.add_argument("--teacher-global-token", type=int, default=None,
                        help="§2.2.30：教师 pooler 固定投影全局 token（默认 0）")
    parser.add_argument("--teacher-global-token-seed", type=int, default=None,
                        help="全局 token 固定投影种子（默认 20261211）")
    parser.add_argument("--teacher-global-pred-weight", type=float, default=None,
                        help="§2.2.32 跨模态全局预测权重（默认 0）")
    parser.add_argument("--teacher-global-pred-hidden", type=int, default=None,
                        help="共享 predictor 隐藏维（默认 512）")
    parser.add_argument("--teacher-global-pred-anti-weight", type=float, default=None,
                        help="§2.2.34 predictor 输出队列 VICReg 权重（默认 0）")
    parser.add_argument("--teacher-global-pred-anti-gamma", type=float, default=None)
    parser.add_argument("--teacher-global-pred-anti-cov", type=float, default=None)
    parser.add_argument("--teacher-global-pred-anti-min-count", type=int, default=None)
    parser.add_argument("--teacher-global-pred-anti-queue", type=int, default=None)
    parser.add_argument("--teacher-global-pred-anti-eps", type=float, default=None)
    parser.add_argument("--pac-new-lr-scale", type=float, default=None,
                        help="覆盖新模态前端/解码器参数组 lr 倍率（默认 None→3.0）")
    parser.add_argument("--pac-z-lr-scale", type=float, default=None,
                        help="覆盖 S2 起 shared/Z 参数组 lr 倍率（默认 None→0.1；1=不缩小）")
    parser.add_argument("--recon-weight", type=float, default=None,
                        help="自重建总权重（默认 None→cfg=1.0；仅用于损失平衡实验）")
    parser.add_argument("--cross-mask-weight", type=float, default=None,
                        help="cross_pred 权重（默认 None→cfg.cross_mask_weight=1；0=关闭）")
    parser.add_argument("--cross-pred-query-mode", choices=["legacy", "ctx", "alternate"],
                        default=None,
                        help="C70：legacy 旧行为；ctx 第二次掩码上下文+实际 replaced 目标；alternate 与全 mask query 互补交替")
    parser.add_argument("--cross-pred-loss", choices=["cosine", "l1"], default=None,
                        help="C75：cross-prediction 距离（默认 cosine）；l1=token 等权、坐标平均，不改目标集合")
    parser.add_argument("--cross-weight", type=float, default=None,
                        help="图像/文本跨模态重建基础权重（默认 None→cfg=0.5；文本未单独覆盖时两者相同）")
    parser.add_argument("--cross-txt-weight", type=float, default=None,
                        help="C96：仅文本 target 跨模态 CE 的独立权重；None→沿用 cross-weight")
    parser.add_argument("--image-recon-reduction", choices=("pixel_mean", "patch_sum_mean"),
                        default=None, help="C119：图像重建 MSE 归约；None=沿用 cfg/ckpt")
    parser.add_argument("--rgb-normalization", choices=("none", "fixed"), default=None,
                        help="C119：图像 decoder 输出坐标协议；None=沿用 cfg/ckpt")
    parser.add_argument("--rgb-stats-file", type=str, default=None,
                        help="C119：训练集固定 RGB 统计 JSON（mean/scale/n_images/source/sha256）")
    parser.add_argument("--jepa-weight", type=float, default=None,
                        help="JEPA 总权重（默认 None→cfg=1.0）")
    parser.add_argument("--jepa-loss-kind", choices=["cosine", "ln_l1", "ln_l2"],
                        default=None, help="cosine=旧行为；ln_l1/ln_l2=V-JEPA 式")
    parser.add_argument("--ladder-stage",
                        choices=["full", "image", "text", "shared", "cross", "decoder"],
                        default=None,
                        help="P0 最小 JEPA 阶梯阶段；默认 full（完整配方）")
    parser.add_argument("--ema-decay-schedule", choices=["constant", "cosine"],
                        default=None, help="§2.2.31 目标 EMA 的 cosine 调度，默认 constant")
    parser.add_argument("--ema-decay-start", type=float, default=None,
                        help="cosine EMA 的 μ0，默认取 ema_decay")
    parser.add_argument("--ema-decay-end", type=float, default=None,
                        help="cosine EMA 的 μ1，默认 1.0")
    parser.add_argument("--stat-pred-weight", type=float, default=None,
                        help="C79 文本低维二阶统计掩码预测权重，默认 0")
    parser.add_argument("--stat-pred-img-weight", type=float, default=None,
                        help="C79 图像低维二阶统计掩码预测权重，默认 0")
    parser.add_argument("--stat-pred-rank", type=int, default=None)
    parser.add_argument("--stat-pred-hidden-ratio", type=float, default=None)
    parser.add_argument("--stat-pred-seed", type=int, default=None)
    parser.add_argument("--stat-pred-hidden-dim", type=int, default=None)
    parser.add_argument("--region-jepa-weight", type=float, default=None,
                        help="C92 phrase->masked-region JEPA 权重，默认 0")
    parser.add_argument("--region-jepa-max-groups", type=int, default=None,
                        help="C92 每图最多 phrase group 数，默认 8")
    parser.add_argument("--cross-pred-center-weight", type=float, default=None,
                        help="序列内中心化 cross-prediction 辅助权重，默认 0")
    parser.add_argument("--cross-pred-center-eps", type=float, default=None,
                        help="中心化目标残差范数门限，默认 1e-6")
    parser.add_argument("--pac", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="覆盖 PAC 开关（默认开启；传 0 关闭）")
    parser.add_argument("--anchor-modality", choices=["image", "text"], default=None)
    # 二阶反塌缩统一为谱势（math.md §2.2.10.7，2026-12-03 精简）：--var-weight/--cov-weight/
    # --align-cov-weight/--align-gauss-weight/--align-ema-weight/--align-ema-alpha/--token-rank-weight
    # 均为谱势可等价替代项，已移除；当前由 --token-spectral-weight 承担 token 空间谱势。
    # 注：--align-var-weight 更早已并入 --escape-loss-weight（τ=1.0 逐字等价；escape 保留作 onset 放大器）。
    parser.add_argument("--anchor-frozen", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="冻结初始化锚点 f₀（逐 token Gram teacher；默认开启，传 0 关闭）")
    parser.add_argument("--block-mask", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="图像 block masking（I-JEPA 多块连续掩码；默认开启，传 0 退回逐位置 Bernoulli）")
    parser.add_argument("--block-mask-num", type=int, default=None)          # I-JEPA 式多块掩码的块数
    parser.add_argument("--spectral-reg", type=str, default=None)            # 谱势反塌缩：none|gauss|bures|lower|logdet|logsq；lower=单边低谱（DEV §2.2.11.8，默认 gauss）
    parser.add_argument("--joint-window-spectral-correction",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C192 DEV：步末补最终window与各块前缀gauss的行梯度差；仅单卡/full gauss，默认关闭")
    parser.add_argument("--spectral-eps", type=float, default=None)          # bures/logdet/logsq 特征值 clamp；不传=cfg/旧ckpt 1e-6
    parser.add_argument("--token-spectral-weight", type=float, default=None) # 谱势→有效 token Z；默认 0.3 开启
    parser.add_argument("--token-spectral-pac-ungated",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C139：仅 token_spectral 改用等权1/2模态系数，不影响PAC学习率/其他损失；不传=ckpt/preset")
    parser.add_argument("--token-trace-weight", type=float, default=None) # 平均谱能量 >1 的 hinge²；0=关闭
    parser.add_argument("--token-trace-norm-weight", type=float, default=None,
                        help="迹归一化相对谱集中惩罚；T<=eps 旁路，默认 0")
    parser.add_argument("--token-mpr-weight", type=float, default=None,
                        help="最小参与比铰链；PR>=r 后零惩罚，默认 0（DEV C5.3）")
    parser.add_argument("--token-mpr-r-cap", type=int, default=None,
                        help="r=min(d,n-1,r_cap)，默认 32；r<2/零迹时无效旁路")
    parser.add_argument("--token-mpr-eps", type=float, default=None)
    parser.add_argument("--token-corr-weight", type=float, default=None,
                        help="活跃维相关矩阵非对角均方；m<2/n<2/非有限时旁路，默认 0")
    parser.add_argument("--token-corr-var-eps", type=float, default=None,
                        help="相关谱仅排除 Σ_ii<=eps 的坐标，默认 1e-8")
    parser.add_argument("--text-embedding-init", choices=["random", "llada_pca"],
                        default=None, help="仅全新训练的文本嵌入初始化；resume/init-from 不覆盖权重")
    parser.add_argument("--text-embedding-init-path", type=str, default=None,
                        help="含 left/right_vectors、eigenvalues 的 LLaDA PCA .pt")
    parser.add_argument("--text-embedding-projection", choices=["random_orthogonal", "prefix"],
                        default=None, help="wte 4096→H 的初始化坐标投影，默认固定 seed 随机正交")
    parser.add_argument("--token-within-weight", type=float, default=None) # 序列内 rank-adaptive 谱势；0=关闭
    parser.add_argument("--pooled-mean-pr-weight", type=float, default=None,
                        help="C103：等权序列均值前缀窗口 PR 铰链；G<3/零迹旁路，默认0")
    parser.add_argument("--pooled-mean-pr-eps", type=float, default=None)
    parser.add_argument("--pooled-mean-pr-memory-capacity", type=int, default=None,
                        help="C127：跨step序列均值FIFO容量；0=旧step内前缀，仅单rank")
    parser.add_argument("--pooled-mean-pr-memory-max-age", type=int, default=None,
                        help="C127：历史行最大step年龄；0=不额外按年龄淘汰")
    parser.add_argument("--token-pos-spectral-weight", type=float, default=None,
                        help="按内容位置跨 microbatch 中心化的 pooled 谱；ν=N-Q，默认 0")
    parser.add_argument("--token-within-pr-weight", type=float, default=None,
                        help="DEV §2.2.11.9：当前 microbatch 序列 W/N 的固定目标 PR 铰链，默认 0")
    parser.add_argument("--token-pos-pr-weight", type=float, default=None,
                        help="DEV §2.2.11.9：rank-local 位置 q 窗口 W/N 的 PR 铰链，默认 0")
    parser.add_argument("--token-group-pr-r-goal", type=int, default=None,
                        help="分组 PR 固定目标；必须 >=2 且 <=min(d,ν)，否则精确旁路，默认 4")
    parser.add_argument("--token-group-pr-eps", type=float, default=None)
    parser.add_argument("--token-within-energy-weight", type=float, default=None,
                        help="序列 W/N 的逐坐标未平方 energy hinge；默认 0")
    parser.add_argument("--token-pos-energy-weight", type=float, default=None,
                        help="位置 q W/N 的逐坐标未平方 energy hinge；默认 0")
    parser.add_argument("--token-group-energy-tau", type=float, default=None)
    parser.add_argument("--token-group-energy-std-eps", type=float, default=None)
    parser.add_argument("--token-group-energy-gate",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="是否以 detach q_sigma 在 q0,q1 间门控 PR；默认 0=固定 gate=1")
    parser.add_argument("--token-group-energy-q0", type=float, default=None)
    parser.add_argument("--token-group-energy-q1", type=float, default=None)
    parser.add_argument("--paired-hsic-weight", type=float, default=None,
                        help="当前 step 配对 masked-mean 的 RBF HSIC；G<min-pairs 为 0（默认 0）")
    parser.add_argument("--paired-hsic-sigma", type=float, default=None,
                        help="RBF 带宽平方；0=当前窗口非零距离中位数（默认 0）")
    parser.add_argument("--paired-contrast-weight", type=float, default=None,
                        help="当前 step paired masked-mean 对称对比损失；G<2 为 0（默认 0）")
    parser.add_argument("--paired-contrast-temperature", type=float, default=None)
    parser.add_argument("--paired-contrast-warmup-steps", type=int, default=None)
    parser.add_argument("--caption-bow-weight", type=float, default=None,
                        help="§2.2.41 共享 pooled Z 内容 token 袋 BCE；默认 0")
    parser.add_argument("--teacher-cross-gram-weight", type=float, default=None,
                        help="教师 Gram 锚定跨模态对齐；G=1 旁路（默认 0）")
    parser.add_argument("--teacher-cross-gram-min-pairs", type=int, default=None)
    parser.add_argument("--teacher-cross-gram-eps", type=float, default=None)
    parser.add_argument("--cross-pool-distill-weight", type=float, default=None,
                        help="逐样本跨模态教师蒸馏；B=1 有定义（默认 0）")
    parser.add_argument("--cross-pool-distill-eps", type=float, default=None)
    parser.add_argument("--teacher-memory-distill-weight", type=float, default=None,
                        help="冻结教师记忆检索蒸馏；B=1 有定义（默认 0）")
    parser.add_argument("--teacher-memory-capacity", type=int, default=None)
    parser.add_argument("--teacher-memory-min-size", type=int, default=None)
    parser.add_argument("--teacher-memory-min-energy", type=float, default=None)
    parser.add_argument("--teacher-memory-eps", type=float, default=None)
    parser.add_argument("--sample-contrast-weight", type=float, default=None,
                        help="P1 样本级对比头；B=1 用 FIFO 队列提供负样本（默认 0）")
    parser.add_argument("--sample-contrast-loss", choices=["infonce", "siglip"],
                        default=None, help="默认 infonce；siglip 为逐对 softplus 备选")
    parser.add_argument("--sample-contrast-proj-dim", type=int, default=None)
    parser.add_argument("--sample-contrast-shared", type=int, choices=[0, 1],
                        default=None, help="1=image/text 共用同一投影 MLP")
    parser.add_argument("--sample-contrast-head-kind", choices=["mlp", "linear"],
                        default=None,
                        help="linear=无 bias 单线性投影（§2.2.27）；默认 mlp")
    parser.add_argument("--sample-pool-kind", choices=["mean", "attn", "crossattn"], default=None,
                        help="mean=masked mean；attn=单 query；crossattn=样本条件 latent cross-attention（新建默认）")
    parser.add_argument("--sample-pool-lr-scale", type=float, default=None,
                        help="样本读出参数独立组的 lr 倍率；默认 10")
    parser.add_argument("--sample-pool-num-queries", type=int, default=None)
    parser.add_argument("--sample-pool-heads", type=int, default=None)
    parser.add_argument("--sample-pool-cond-rank", type=int, default=None)
    parser.add_argument("--sample-contrast-use-teacher-global", type=int,
                        choices=[0, 1], default=None)
    parser.add_argument("--sample-contrast-key-source",
                        choices=["online", "target"], default=None,
                        help="target=EMA target pooled Z 作为队列 key（P1-EMA）")
    parser.add_argument("--sample-contrast-queue-size", type=int, default=None)
    parser.add_argument("--sample-contrast-min-queue", type=int, default=None)
    parser.add_argument("--sample-contrast-temperature", type=float, default=None)
    parser.add_argument("--sample-contrast-bias", type=float, default=None)
    parser.add_argument("--sample-anticollapse-weight", type=float, default=None,
                        help="P1 样本级队列 VICReg 方差+协方差；默认 0")
    parser.add_argument("--sample-contrast-center", type=int, choices=[0, 1],
                        default=None,
                        help="1=用 target 队列投影均值去共模后再归一化（§2.2.26）")
    parser.add_argument("--sample-contrast-anti-weight", type=float, default=None,
                        help="P2：target 队列投影后的 VICReg 权重；默认 0")
    parser.add_argument("--sample-contrast-anti-gamma", type=float, default=None)
    parser.add_argument("--sample-contrast-anti-cov-weight", type=float, default=None)
    parser.add_argument("--sample-contrast-anti-min-count", type=int, default=None)
    parser.add_argument("--sample-contrast-anti-eps", type=float, default=None)
    parser.add_argument("--sample-window-weight", type=float, default=None,
                        help="P1 当前 optimizer-step 窗口 VICReg；检测即时塌缩（默认 0）")
    parser.add_argument("--sample-anticollapse-var-gamma", type=float, default=None)
    parser.add_argument("--sample-anticollapse-cov-weight", type=float, default=None)
    parser.add_argument("--sample-anticollapse-min-count", type=int, default=None)
    parser.add_argument("--sample-window-min-count", type=int, default=None)
    parser.add_argument("--sample-anticollapse-eps", type=float, default=None)
    parser.add_argument("--teacher-key-contrast-weight", type=float, default=None,
                        help="§2.2.36 冻结教师 g 作队列 key 的样本级 SigLIP/InfoNCE；默认 0")
    parser.add_argument("--teacher-key-contrast-loss", choices=["siglip", "infonce"],
                        default=None, help="默认 siglip；infonce 为 softmax 备选")
    parser.add_argument("--teacher-key-contrast-shared", type=int, choices=[0, 1],
                        default=None, help="1=image/text 共用同一投影头（默认 1）")
    parser.add_argument("--teacher-key-contrast-kind", choices=["linear", "mlp"],
                        default=None, help="默认 linear（无 bias 单线性）")
    parser.add_argument("--teacher-key-contrast-queue", type=int, default=None)
    parser.add_argument("--teacher-key-contrast-min-queue", type=int, default=None)
    parser.add_argument("--teacher-key-contrast-temperature", type=float, default=None)
    parser.add_argument("--teacher-key-contrast-bias", type=float, default=None)
    parser.add_argument("--teacher-key-contrast-center", type=int, choices=[0, 1],
                        default=None, help="1=用教师/query 队列均值去共模（默认 1）")
    parser.add_argument("--teacher-key-contrast-energy-weight", type=float, default=None,
                        help="query 中心化残差的总能量下限权重；默认 0")
    parser.add_argument("--teacher-key-contrast-energy-gamma", type=float, default=None)
    parser.add_argument("--teacher-key-query-source", choices=["content", "tokens"],
                        default=None, help="§2.2.39 query 来源；默认 content")
    parser.add_argument("--frozen-bank-weight", type=float, default=None,
                        help="§2.2.36 4f / §2.2.38 P0 冻结教师 pooled 特征 + 可学习 projection + B=1 bank；默认 0")
    parser.add_argument("--frozen-bank-loss", choices=["siglip", "infonce"], default=None)
    parser.add_argument("--frozen-bank-bias", type=float, default=None)
    parser.add_argument("--frozen-bank-queue", type=int, default=None)
    parser.add_argument("--frozen-bank-min-queue", type=int, default=None)
    parser.add_argument("--frozen-bank-temperature", type=float, default=None)
    parser.add_argument("--frozen-bank-center", type=int, choices=[0, 1], default=None)
    parser.add_argument("--frozen-bank-head-kind", choices=["linear", "mlp"], default=None)
    parser.add_argument("--frozen-bank-shared", type=int, choices=[0, 1], default=None)
    parser.add_argument("--teacher-global-proj-ckpt", type=str, default=None,
                        help="§2.2.38：从已有 ckpt 的冻结线性 key 头复制 teacher_global_proj；"
                             "需要 --teacher-global-token 1，且不能与 --resume 同用")
    # §2.2.37 条件样本记忆 / source margin / teacher audit / hard-pair token replay。
    parser.add_argument("--conditional-memory-enable", type=int, choices=[0, 1],
                        default=None)
    parser.add_argument("--conditional-memory-fresh-size", type=int, default=None)
    parser.add_argument("--conditional-memory-hard-size", type=int, default=None)
    parser.add_argument("--conditional-memory-stats-size", type=int, default=None)
    parser.add_argument("--conditional-memory-hard-tau", type=float, default=None)
    parser.add_argument("--conditional-memory-hard-max-age", type=int, default=None)
    parser.add_argument("--conditional-memory-hard-max-per-cluster", type=int,
                        default=None)
    parser.add_argument("--conditional-memory-min-count", type=int, default=None)
    parser.add_argument("--conditional-memory-cf-size", type=int, default=None)
    parser.add_argument("--conditional-memory-cf-tau", type=float, default=None)
    parser.add_argument("--conditional-memory-cf-max-age", type=int, default=None)
    parser.add_argument("--conditional-memory-cf-max-per-cluster", type=int,
                        default=None)
    parser.add_argument("--conditional-memory-cf-min-count", type=int, default=None)
    parser.add_argument("--source-margin-weight", type=float, default=None)
    parser.add_argument("--source-margin-margin", type=float, default=None)
    parser.add_argument("--source-margin-mode",
                        choices=["txt_from_img", "img_from_txt", "both"], default=None)
    parser.add_argument("--source-margin-teacher-gate", type=int, choices=[0, 1],
                        default=None)
    parser.add_argument("--teacher-audit-enable", type=int, choices=[0, 1],
                        default=None)
    parser.add_argument("--teacher-audit-anchor-size", type=int, default=None)
    parser.add_argument("--teacher-audit-audit-size", type=int, default=None)
    parser.add_argument("--teacher-audit-tau-agree", type=float, default=None)
    parser.add_argument("--teacher-audit-tau-disagree", type=float, default=None)
    parser.add_argument("--teacher-audit-fn-tau", type=float, default=None)
    parser.add_argument("--teacher-audit-max-age", type=int, default=None)
    parser.add_argument("--teacher-audit-max-per-cluster", type=int, default=None)
    parser.add_argument("--hard-pair-token-enable", type=int, choices=[0, 1],
                        default=None)
    parser.add_argument("--hard-pair-token-weight", type=float, default=None)
    parser.add_argument("--hard-pair-token-margin", type=float, default=None)
    parser.add_argument("--hard-pair-token-capacity", type=int, default=None)
    parser.add_argument("--hard-pair-token-min-count", type=int, default=None)
    parser.add_argument("--hard-pair-token-teacher-gate", type=int, choices=[0, 1],
                        default=None)
    parser.add_argument("--hard-pair-text-token-enable", type=int,
                        choices=[0, 1], default=None,
                        help="对称 image→text token 路由（默认关闭，仅 B=1）")
    parser.add_argument("--hard-pair-text-token-weight", type=float, default=None)
    parser.add_argument("--hard-pair-text-token-margin", type=float, default=None,
                        help="图像重建 MSE 单位的 margin，不能沿用文本 CE 的 nats margin")
    parser.add_argument("--hard-pair-text-token-capacity", type=int, default=None)
    parser.add_argument("--hard-pair-text-token-min-count", type=int, default=None)
    parser.add_argument("--hard-pair-text-token-teacher-gate", type=int,
                        choices=[0, 1], default=None)
    parser.add_argument("--paired-hsic-min-pairs", type=int, default=None,
                        help="HSIC 最少配对序列数，默认 3")
    parser.add_argument("--spectral-smallbatch-mode", choices=["full", "rank_adaptive"],
                        default=None, help="full=完整 C/n-I；rank_adaptive=按 r=min(n-1,d) 重标定 full gauss（非特征子空间选择，R26.0）")
    parser.add_argument("--gram-anchor-weight", type=float, default=None)    # 冻结锚点的逐 token Gram 权重
    parser.add_argument("--token-anchor-weight", type=float, default=None,
                        help="逐 token 有效位 MSE 到冻结初始锚；默认 0（DEV C6）")
    parser.add_argument("--token-center-anchor-weight", type=float, default=None,
                        help="C7-N：锚能量归一化的序列内居中几何；默认 0（DEV C8）")
    parser.add_argument("--token-center-anchor-min-energy", type=float, default=None)
    parser.add_argument("--token-var-weight", type=float, default=None,
                        help="§2.2.33 逐序列 token 居中能量下限；默认 0")
    parser.add_argument("--token-var-gamma-img", type=float, default=None,
                        help="§2.2.33 图像 RMS 能量下限；默认 0.2")
    parser.add_argument("--token-var-gamma-txt", type=float, default=None,
                        help="§2.2.33 文本 RMS 能量下限；默认 0.1")
    parser.add_argument("--token-var-eps", type=float, default=None)
    parser.add_argument("--token-center-pr-weight", type=float, default=None,
                        help="能量门控的当前 microbatch 序列内 PR；默认 0（DEV C8）")
    parser.add_argument("--token-center-pr-r-cap", type=int, default=None)
    parser.add_argument("--token-center-pr-energy-low", type=float, default=None)
    parser.add_argument("--token-center-pr-energy-high", type=float, default=None)
    parser.add_argument("--token-center-pr-eps", type=float, default=None)
    parser.add_argument("--token-c9-weight", type=float, default=None,
                        help="C9：逐序列 top-r 锚谱插值匹配；默认 0（DEV）")
    parser.add_argument("--token-c9-r-cap", type=int, default=None)
    parser.add_argument("--token-c9-eta", type=float, default=None)
    parser.add_argument("--token-c9-r99-fraction", type=float, default=None)
    parser.add_argument("--token-c9-min-anchor-energy", type=float, default=None)
    parser.add_argument("--token-c9-energy-low", type=float, default=None)
    parser.add_argument("--token-c9-energy-high", type=float, default=None)
    parser.add_argument("--token-c9-eps", type=float, default=None)
    parser.add_argument("--token-c10-weight", type=float, default=None,
                        help="C10：第 2..r 弱方向单侧地板；默认 0（DEV）")
    parser.add_argument("--token-c10-alpha", type=float, default=None)
    parser.add_argument("--token-c10-r-cap", type=int, default=None)
    parser.add_argument("--token-c10-eps", type=float, default=None)
    parser.add_argument("--token-mid-cos-weight", type=float, default=None,
                        help="C11：指定 frontend block 到冻结锚的逐 token 余弦；默认 0")
    parser.add_argument("--token-mid-cos-block", type=int, default=None)
    parser.add_argument("--token-direct-ctx-weight", type=float, default=None,
                        help="C13：被替换位置 context Z→EMA target 直接余弦；默认 0")
    parser.add_argument("--token-ctx-recon-weight", type=float, default=None,
                        help="C14：masked context 仅在 replaced 位置做同模态重建；默认 0")
    parser.add_argument("--token-center-cos-weight", type=float, default=None,
                        help="C15：文本逐序列居中 context→frozen anchor 余弦；默认 0")
    parser.add_argument("--token-center-cos-img-weight", type=float, default=None,
                        help="C15：图像逐序列居中 context→frozen anchor 余弦；默认 0")
    parser.add_argument("--token-frontend-center-cos-weight", type=float, default=None,
                        help="C16：文本 frontend 最终 norm 输出的居中 anchor 余弦；默认 0")
    parser.add_argument("--token-frontend-center-anchor-weight", type=float, default=None,
                        help="C78：文本 frontend norm 的锚能量归一化残差，默认 0")
    parser.add_argument("--token-frontend-center-anchor-img-weight", type=float, default=None,
                        help="C78：图像 frontend norm 的锚能量归一化残差，默认 0")
    parser.add_argument("--token-frontend-center-cos-img-weight", type=float, default=None,
                        help="C16：图像 frontend 最终 norm 输出的居中 anchor 余弦；默认 0")
    parser.add_argument("--token-c17-weight", type=float, default=None,
                        help="C17：文本 anchor 特征方向白化残差；默认 0（DEV）")
    parser.add_argument("--token-c17-img-weight", type=float, default=None,
                        help="C17：图像同构项；默认 0（DEV）")
    parser.add_argument("--token-c17-rho", type=float, default=None)
    parser.add_argument("--token-c17-r-cap", type=int, default=None)
    parser.add_argument("--token-c17-eps", type=float, default=None)
    parser.add_argument("--gram-max-tokens", type=int, default=None)         # Gram 采样上限（0=不采样；默认 4096 覆盖最大 N）
    # PSCO 状态依赖收缩算子（§3.7.3）
    parser.add_argument("--psi", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--psi-transient-steps", type=int, default=None)
    parser.add_argument("--psi-scan-steps", type=int, default=None)
    parser.add_argument("--psi-delta", type=float, default=None)
    parser.add_argument("--psi-gamma", type=float, default=None)
    parser.add_argument("--psi-residual", choices=["none", "mlp"], default=None)
    parser.add_argument("--psi-readout-weight", type=float, default=None)
    parser.add_argument("--psi-var-weight", type=float, default=None)
    parser.add_argument("--psi-stop-weight", type=float, default=None)
    parser.add_argument("--psi-consist-weight", type=float, default=None)
    parser.add_argument("--psi-h-var-weight", type=float, default=None)   # 防线 4：h 方差下界（防 h 塌缩为常数）
    parser.add_argument("--psi-h-cov-weight", type=float, default=None)   # 防线 4：h 协方差去相关（防 h 低秩）
    # token IPR 仅保留只读健康诊断，不参与损失。
    parser.add_argument("--psi-nontriv-weight", type=float, default=None) # 防线 5：轨迹非平凡性惩罚
    parser.add_argument("--psi-nontriv-eps", type=float, default=None)    # 防线 5：首步位移下界阈值
    parser.add_argument("--flow", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--flow-depth", type=int, default=None)
    parser.add_argument("--flow-heads", type=int, default=None)
    parser.add_argument("--flow-steps", type=int, default=None)
    parser.add_argument("--flow-weight", type=float, default=None)
    parser.add_argument("--flow-cond", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--flow-cond-weight", type=float, default=None)
    parser.add_argument("--flow-adaln", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    # EBReg 反塌缩 score 场（§2.2.9 速度-分数对偶：复用 Flow 速度场主干 + score 头）
    parser.add_argument("--score", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="EBReg 反塌缩 score 头（共享 Flow 速度场主干；默认开启，传 0 关闭）")
    parser.add_argument("--score-dsm-weight", type=float, default=None)      # DSM score 训练权重（训 score 头拟合 Z 的 score）
    parser.add_argument("--score-anchor-weight", type=float, default=None)   # score 锚权重（‖z+s‖² 推向 N(0,I)）
    parser.add_argument("--score-valid-mask", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C151：score/DSM 屏蔽 pad key 并按有效 token 元素归一化；默认沿用 ckpt/False")
    parser.add_argument("--score-sigma-min", type=float, default=None)       # DSM 噪声尺度下界
    parser.add_argument("--score-sigma-max", type=float, default=None)       # DSM 噪声尺度上界
    parser.add_argument("--score-anchor-sigma", type=float, default=None)    # score 锚平滑评估尺度
    parser.add_argument("--share-trunk", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--share-frontend-proj",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--frontend-proj-kind", choices=["mlp", "linear_iso"],
                        default=None)
    parser.add_argument("--frontend-proj-seed", type=int, default=None)
    parser.add_argument("--embed-factor", type=int, default=None)  # 文本词嵌入低秩分解维 F（0=关闭）
    parser.add_argument("--grad-checkpoint", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)  # 梯度检查点（省激活显存）
    parser.add_argument("--compile", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="torch.compile 训练热路径：不传=auto（CUDA 开 / CPU 关），1=true 强制开，0=false 关。"
                             "编译在线编码器主干 + 预测器 + 解码器（按子模块编译，DDP 前）。")
    # 主干 SSM 选择性扫描后端（math.md §3.7.4）：mamba/hybrid 的 SSM 层用真选择性扫描核
    parser.add_argument("--ssm-selective", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="主干 SSM 用 SelectiveSSMBlock（真选择性扫描，§3.7.4）："
                             "不传=auto（CUDA 且 backbone∈{mamba,hybrid} 时开），1=强制开，0=关。"
                             "CUDA+mamba 可用走融合核，否则回退同递推 torch 实现；False 逐字等价旧行为。")
    parser.add_argument("--ssm-spec-weight", type=float, default=None,
                        help="L_spec 谱正则权重（软推 Ā 上界远离 1，默认 0.0 关闭）")
    parser.add_argument("--ssm-token-center", type=float, default=None,
                        help="C12：SSM norm1 前逐序列 token 共模插值 λ∈[0,1]；默认 None→cfg=0 旧路径")
    parser.add_argument("--ssm-scan-residual-scale", type=float, default=None,
                        help="C195c：SSM 扫描分支残差缩放 α∈[0,1]；默认 None→cfg=1.0 旧行为")
    # 平稳性门控多阶段课程（§3.4.2；默认开启，传 0 退回旧行为）
    parser.add_argument("--curriculum-enabled", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="平稳性门控多阶段课程（默认开启；传 0 关闭，退回旧行为）")
    parser.add_argument("--curriculum-psi-reg-scale", type=float, default=None,
                        help="S1/S2 期间 Ψ 纯正则（var/h_var/h_cov）权重缩放（默认 1.0 全权重，区别于读端薄接口 psi_read ×0.3）")
    parser.add_argument("--curriculum-s1-end", type=float, default=None,
                        help="S1→S2 边界（归一化步数）：S1 只写/建 Z（默认 0.45；score_anchor 激活已解耦到 --score-anchor-start）")
    parser.add_argument("--curriculum-s3-start", type=float, default=None,
                        help="S3 起始（归一化步数），即 Ψ 改端 L_consist/L_gen 激活起点（默认 0.55；动态门控开启时仅作固定比例回退路径的默认值）")
    parser.add_argument("--curriculum-eps", type=float, default=None,
                        help="动态门控 drift_t 平稳阈值 ε（默认 0.02，设计断言，tiny 冒烟标定）")
    parser.add_argument("--curriculum-stationary-window", type=int, default=None,
                        help="动态门控滑窗步数 w（默认 200，设计断言）")
    parser.add_argument("--curriculum-dynamic-gating", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="S1→S3 指标动态门控（默认开启；传 0 退回固定步数比例，等价旧行为）")
    parser.add_argument("--curriculum-max-s1-frac", type=float, default=None,
                        help="动态门控有界回退上界 t_max（默认 0.6）：S3 最迟在该归一化步数强制开启")
    parser.add_argument("--curriculum-use-mbar-delta", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="合成门控：把 M̄ 尺度差 Δ=σ_fast−σ_slow 的启发式阈值合取进 S3 推进判据（默认 False；True 时需 drift<ε 且 |Δ|<δ 才提前推进。Lean 只证合取使调度更严、只延迟；未证 Δ 是平稳证书）")
    parser.add_argument("--curriculum-mbar-delta-eps", type=float, default=None,
                        help="合成门控 Δ 平稳阈值 δ（默认 0.1，设计断言，tiny 冒烟标定）")
    parser.add_argument("--escape-loss-weight", type=float, default=None,
                        help="反塌缩逃逸损失 L_esc 权重 w_esc（默认见 model/config.py=0.5，τ=1.0；math.md §2.2.8.3，Lean 已证 G'(0)≠0）")
    parser.add_argument("--escape-loss-tau", type=float, default=None,
                        help="L_esc 健康阈值 τ（默认 1.0，设计断言；σ_j≥τ 判健康、损失恒 0，绕开 1560× 陷阱）")
    parser.add_argument("--higher-order-weight", type=float, default=None,
                        help="方向 A 边际高阶矩（峰度）反塌缩权重 w_higher（默认见 model/config.py=0.1；math.md §2.2.14.8）")
    parser.add_argument("--higher-order-target-mode", choices=["plug_in", "gaussian_plug_in"],
                        default=None, help="四阶目标：3 或高斯 plug-in 期望校正 3((n-1)/n)^2")
    parser.add_argument("--higher-order-joint-gate", type=lambda s: s.lower() in ("1", "true", "yes"),
                        default=None, help="1=在 n<5 时跳过与二阶单位方差不可联合达标的四阶项")
    parser.add_argument("--score-anchor-start", type=float, default=None,
                        help="score_anchor 激活起点（归一化步数），与课程阶段解耦（默认 0.0=全程开启）")
    parser.add_argument("--image-flow-weight", type=float, default=None,
                        help="C161 图像输出空间 patch flow 权重；默认0，不创建新分支")
    parser.add_argument("--image-flow-sample-steps", type=int, default=None,
                        help="C161 Euler 采样步数，仅生成/评价使用")
    parser.add_argument("--flow-in-pretrain", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="主预训是否计 flow 损失（默认 False：Flow 仅在 --flow-stage-steps 冻结 E 阶段）")
    # —— onset 自适应门控 λ(t)（math.md §2.2.14.11，Lean Adapt-M5 已验证契约安全；默认关闭，待 tiny/3B A/B）——
    parser.add_argument("--adapt-gate", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="开启 onset 门控：def_m 升高 / Δ_m<0 时放大逃逸/谱势/score_anchor 等损失（默认 False=旧行为，λ≡1）")
    parser.add_argument("--adapt-gate-lambda-min", type=float, default=None, help="门控下界 λ_min（默认 0.5）")
    parser.add_argument("--adapt-gate-lambda-max", type=float, default=None, help="门控上界 λ_max（默认 2.0）")
    parser.add_argument("--adapt-gate-beta", type=float, default=None, help="def_m 系数 β（默认 1.0）")
    parser.add_argument("--adapt-gate-gamma", type=float, default=None, help="Δ_m 系数 γ（默认 1.0）")
    parser.add_argument("--adapt-gate-space", choices=["token", "h", "psi"], default=None,
                        help="def/Δ 取自哪个空间的 M̄（默认 token，估计最干净）")
    # 以下编排默认值均集中在 model/config.py（default=None → parse 后回填；training/train_config.py 为兼容 re-export）
    parser.add_argument("--flow-stage-steps", type=int, default=None)  # >0 时主训练后进入 Flow 阶段（§4.2(e)）
    parser.add_argument("--dataset-size", type=int, default=None)
    parser.add_argument("--eval-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--save", type=str, default=None)  # 例如 runs/mjepa.pt；空=不落盘
    parser.add_argument("--save-dtype", choices=["fp32", "bf16"], default=None)  # 落盘精度（默认 fp32；大规模用 bf16）
    parser.add_argument("--save-every", type=int, default=None)  # 每 N 步原子落盘（默认 0=仅结束时）
    parser.add_argument("--resume", type=str, default=None)  # 从 checkpoint 续训：恢复 cfg/权重/优化器/步数/rng
    parser.add_argument("--init-from", type=str, default=None,
                        help="只加载模型权重作为新运行初始化；不恢复 optimizer/step/memory/RNG")
    parser.add_argument("--ledger", type=str, default=None)  # 数据台账 SQLite 路径（空=关闭）
    # TensorBoard：事件写入 --logdir（空字符串关闭）；默认见 model/config.py；AutoDL 用 /root/tf-logs
    parser.add_argument("--logdir", type=str, default=None)
    # —— 健康断言门控（冒烟真实度优化）：训练结束检查塌缩指标，失败则 exit 1 ——
    parser.add_argument("--assert-health", action="store_true",
                        help="训练结束后断言潜空间/读出/对齐空间健康指标，任一塌缩则 exit 1")
    parser.add_argument("--diag-every", type=int, default=None,
                        help="重诊断/IPR/M̄ 健康统计的采集间隔（步）；首尾步始终采集，损失与 M̄ 训练状态每步更新")
    parser.add_argument("--health-samples", type=int, default=None,
                        help="健康断言平均的 batch 数（默认见 model/config.py；降低小 batch 统计噪声）")
    parser.add_argument("--health-expect-collapse", action="store_true",
                        help="反转健康断言语义（负向测试：确认关闭反塌缩后确实塌缩）")
    # 数据源：synthetic（内置合成图文对，离线） / real（HF datasets 真实图文对）
    parser.add_argument("--data", choices=["synthetic", "real"], default=None)
    # 文本 tokenizer：llada（现成词表，内置 mask id，见 math.md §2.2.7） / char（字符级，离线冒烟）
    parser.add_argument("--tokenizer", choices=["char", "llada", "siglip_text"], default=None)
    parser.add_argument("--llada-model", type=str, default=None)
    parser.add_argument("--dataset-name", type=str, default=None)
    parser.add_argument("--dataset-config", type=str, default=None)
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--tokenizer-name", type=str, default=None)
    parser.add_argument("--image-key", type=str, default=None)
    parser.add_argument("--text-key", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)  # 本地 imagefolder，优先于 dataset-name
    parser.add_argument("--data-config", type=str, default=None)  # 中档 manifest（data_prepare.medium 生成）
    parser.add_argument("--shuffle-buffer", type=int, default=None)  # 流式 buffer shuffle（默认见 model/config.py；0=关）
    parser.add_argument("--prefetch", type=int, default=None,
                        help="真实数据后台预取样本数（有界队列；0=关闭；仅在训练/评估流独立时启用）")
    parser.add_argument("--hf-endpoint", type=str, default=None)
    args = parser.parse_args()

    # 训练编排默认值集中在 model/config.py（单一事实源；training/train_config.py 为兼容 re-export）；argparse 一律 default=None，
    # 此处 None 回填 DEFAULTS，避免 train.py 与入口脚本各自维护默认导致漂移。
    for _f in dataclasses.fields(DEFAULTS):
        if getattr(args, _f.name, None) is None:
            setattr(args, _f.name, _f.default)

    # —— 中档 manifest：多数据集加权混合 + 独立 eval 集（data_prepare.medium 生成）——
    data_cfg = None
    if args.data_config:
        with open(args.data_config, encoding="utf-8") as f:
            data_cfg = json.load(f)

    # —— resume：加载 checkpoint（cfg/词表/步数/优化器/rng 都从这里恢复）——
    resume_blob = None
    init_blob = None
    start_step = 0
    if args.init_from:
        init_blob = torch.load(args.init_from, map_location="cpu", weights_only=False)
    if args.resume:
        resume_blob = torch.load(args.resume, map_location="cpu", weights_only=False)
        start_step = int(resume_blob.get("step", 0))

    # —— 分布式初始化（torchrun）：rank/world_size/device；未用 torchrun 时退回单进程 ——
    rank, world_size, device = setup_distributed()

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    random.seed(args.seed + rank)
    if resume_blob is not None and resume_blob.get("rng_state"):
        _restore_rng(resume_blob["rng_state"])

    image_size = args.image_size or (data_cfg or {}).get("image_size")
    rgb_stats = None
    if args.rgb_stats_file:
        with open(args.rgb_stats_file, encoding="utf-8") as f:
            rgb_stats = json.load(f)
        if not isinstance(rgb_stats, dict):
            raise ValueError("--rgb-stats-file 必须包含 JSON object")
    args._rgb_stats = rgb_stats
    cfg = build_config(
        args.preset,
        image_size=image_size,
        patch_size=args.patch_size,
        dim=args.dim,
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        frontend_depth=args.frontend_depth,
        core_depth=args.core_depth,
        core_attn_layers=args.core_attn_layers,
        relation_norm_position=args.relation_norm_position or "pre",
        modality_update_mode=args.modality_update_mode or "all",
        modality_update_pattern=args.modality_update_pattern or "text,image,joint,joint",
        modality_update_schedule=args.modality_update_schedule or "text:100,image:100,joint:300",
        text_max_len=args.text_max_len,
        heads=args.heads,
        backbone=args.backbone,
        attn_layers=args.attn_layers,
        text_frontend=args.text_frontend,
        siglip2_text_model=args.siglip2_text_model,
        freeze_text_tower=args.freeze_text_tower,
        image_frontend=args.image_frontend,
        siglip2_model=args.siglip2_model,
        freeze_vision=args.freeze_vision,
        freeze_frontend_txt=args.freeze_frontend_txt,
        freeze_frontend_img=args.freeze_frontend_img,
        train_native_connector_txt=args.train_native_connector_txt,
        train_native_connector_img=args.train_native_connector_img,
        native_text_no_mask=args.native_text_no_mask,
        text_head_input_norm=args.text_head_input_norm,
        text_head_norm_momentum=args.text_head_norm_momentum,
        text_head_residual_scale=args.text_head_residual_scale,
        text_head_lowrank_rank=args.text_head_lowrank_rank,
        text_head_jl_seed=args.text_head_jl_seed,
        freeze_text_head=args.freeze_text_head,
        text_head_polar_retract=args.text_head_polar_retract,
        anchor_frozen=args.anchor_frozen,
        block_mask=args.block_mask,
        block_mask_num=args.block_mask_num,
        spectral_reg=args.spectral_reg,
        joint_window_spectral_correction=args.joint_window_spectral_correction,
        spectral_eps=getattr(args, "spectral_eps", None),
        token_spectral_weight=args.token_spectral_weight,
        token_spectral_pac_ungated=args.token_spectral_pac_ungated,
        token_trace_weight=args.token_trace_weight,
        token_trace_norm_weight=args.token_trace_norm_weight,
        token_mpr_weight=args.token_mpr_weight,
        token_mpr_r_cap=args.token_mpr_r_cap,
        token_mpr_eps=args.token_mpr_eps,
        token_corr_weight=args.token_corr_weight,
        token_corr_var_eps=args.token_corr_var_eps,
        text_embedding_init=args.text_embedding_init,
        text_embedding_init_path=args.text_embedding_init_path,
        text_embedding_projection=args.text_embedding_projection,
        token_within_weight=args.token_within_weight,
        pooled_mean_pr_weight=args.pooled_mean_pr_weight,
        pooled_mean_pr_eps=args.pooled_mean_pr_eps,
        pooled_mean_pr_memory_capacity=args.pooled_mean_pr_memory_capacity,
        pooled_mean_pr_memory_max_age=args.pooled_mean_pr_memory_max_age,
        token_pos_spectral_weight=args.token_pos_spectral_weight,
        token_within_pr_weight=args.token_within_pr_weight,
        token_pos_pr_weight=args.token_pos_pr_weight,
        token_group_pr_r_goal=args.token_group_pr_r_goal,
        token_group_pr_eps=args.token_group_pr_eps,
        token_within_energy_weight=args.token_within_energy_weight,
        token_pos_energy_weight=args.token_pos_energy_weight,
        token_group_energy_tau=args.token_group_energy_tau,
        token_group_energy_std_eps=args.token_group_energy_std_eps,
        token_group_energy_gate=args.token_group_energy_gate,
        token_group_energy_q0=args.token_group_energy_q0,
        token_group_energy_q1=args.token_group_energy_q1,
        paired_hsic_weight=args.paired_hsic_weight,
        paired_hsic_sigma=args.paired_hsic_sigma,
        paired_hsic_min_pairs=args.paired_hsic_min_pairs,
        paired_contrast_weight=args.paired_contrast_weight,
        paired_contrast_temperature=args.paired_contrast_temperature,
        paired_contrast_warmup_steps=args.paired_contrast_warmup_steps,
        caption_bow_weight=args.caption_bow_weight,
        teacher_cross_gram_weight=args.teacher_cross_gram_weight,
        teacher_cross_gram_min_pairs=args.teacher_cross_gram_min_pairs,
        teacher_cross_gram_eps=args.teacher_cross_gram_eps,
        cross_pool_distill_weight=args.cross_pool_distill_weight,
        cross_pool_distill_eps=args.cross_pool_distill_eps,
        teacher_memory_distill_weight=args.teacher_memory_distill_weight,
        teacher_memory_capacity=args.teacher_memory_capacity,
        teacher_memory_min_size=args.teacher_memory_min_size,
        teacher_memory_min_energy=args.teacher_memory_min_energy,
        teacher_memory_eps=args.teacher_memory_eps,
        sample_contrast_weight=args.sample_contrast_weight,
        sample_contrast_loss=args.sample_contrast_loss,
        sample_contrast_proj_dim=args.sample_contrast_proj_dim,
        sample_contrast_shared=(None if args.sample_contrast_shared is None
                                else bool(args.sample_contrast_shared)),
        sample_contrast_head_kind=args.sample_contrast_head_kind,
        sample_pool_kind=args.sample_pool_kind,
        sample_pool_lr_scale=args.sample_pool_lr_scale,
        sample_pool_num_queries=args.sample_pool_num_queries,
        sample_pool_heads=args.sample_pool_heads,
        sample_pool_cond_rank=args.sample_pool_cond_rank,
        sample_contrast_use_teacher_global=(
            None if args.sample_contrast_use_teacher_global is None
            else bool(args.sample_contrast_use_teacher_global)),
        sample_contrast_key_source=args.sample_contrast_key_source,
        sample_contrast_queue_size=args.sample_contrast_queue_size,
        sample_contrast_min_queue=args.sample_contrast_min_queue,
        sample_contrast_temperature=args.sample_contrast_temperature,
        sample_contrast_bias=args.sample_contrast_bias,
        sample_anticollapse_weight=args.sample_anticollapse_weight,
        sample_contrast_center=(None if args.sample_contrast_center is None
                                else bool(args.sample_contrast_center)),
        sample_contrast_anti_weight=args.sample_contrast_anti_weight,
        sample_contrast_anti_gamma=args.sample_contrast_anti_gamma,
        sample_contrast_anti_cov_weight=args.sample_contrast_anti_cov_weight,
        sample_contrast_anti_min_count=args.sample_contrast_anti_min_count,
        sample_contrast_anti_eps=args.sample_contrast_anti_eps,
        sample_window_weight=args.sample_window_weight,
        sample_anticollapse_var_gamma=args.sample_anticollapse_var_gamma,
        sample_anticollapse_cov_weight=args.sample_anticollapse_cov_weight,
        sample_anticollapse_min_count=args.sample_anticollapse_min_count,
        sample_window_min_count=args.sample_window_min_count,
        sample_anticollapse_eps=args.sample_anticollapse_eps,
        teacher_key_contrast_weight=args.teacher_key_contrast_weight,
        teacher_key_contrast_loss=args.teacher_key_contrast_loss,
        teacher_key_contrast_shared=(None if args.teacher_key_contrast_shared is None
                                     else bool(args.teacher_key_contrast_shared)),
        teacher_key_contrast_kind=args.teacher_key_contrast_kind,
        teacher_key_contrast_queue=args.teacher_key_contrast_queue,
        teacher_key_contrast_min_queue=args.teacher_key_contrast_min_queue,
        teacher_key_contrast_temperature=args.teacher_key_contrast_temperature,
        teacher_key_contrast_bias=args.teacher_key_contrast_bias,
        teacher_key_contrast_center=(None if args.teacher_key_contrast_center is None
                                     else bool(args.teacher_key_contrast_center)),
        teacher_key_contrast_energy_weight=args.teacher_key_contrast_energy_weight,
        teacher_key_contrast_energy_gamma=args.teacher_key_contrast_energy_gamma,
        teacher_key_query_source=args.teacher_key_query_source,
        frozen_bank_weight=args.frozen_bank_weight,
        frozen_bank_loss=args.frozen_bank_loss,
        frozen_bank_bias=args.frozen_bank_bias,
        frozen_bank_queue=args.frozen_bank_queue,
        frozen_bank_min_queue=args.frozen_bank_min_queue,
        frozen_bank_temperature=args.frozen_bank_temperature,
        frozen_bank_center=(None if args.frozen_bank_center is None
                            else bool(args.frozen_bank_center)),
        frozen_bank_head_kind=args.frozen_bank_head_kind,
        frozen_bank_shared=(None if args.frozen_bank_shared is None
                            else bool(args.frozen_bank_shared)),
        conditional_memory_enable=(
            None if args.conditional_memory_enable is None
            else bool(args.conditional_memory_enable)),
        conditional_memory_fresh_size=args.conditional_memory_fresh_size,
        conditional_memory_hard_size=args.conditional_memory_hard_size,
        conditional_memory_stats_size=args.conditional_memory_stats_size,
        conditional_memory_hard_tau=args.conditional_memory_hard_tau,
        conditional_memory_hard_max_age=args.conditional_memory_hard_max_age,
        conditional_memory_hard_max_per_cluster=(
            args.conditional_memory_hard_max_per_cluster),
        conditional_memory_min_count=args.conditional_memory_min_count,
        conditional_memory_cf_size=args.conditional_memory_cf_size,
        conditional_memory_cf_tau=args.conditional_memory_cf_tau,
        conditional_memory_cf_max_age=args.conditional_memory_cf_max_age,
        conditional_memory_cf_max_per_cluster=args.conditional_memory_cf_max_per_cluster,
        conditional_memory_cf_min_count=args.conditional_memory_cf_min_count,
        source_margin_weight=args.source_margin_weight,
        source_margin_margin=args.source_margin_margin,
        source_margin_mode=args.source_margin_mode,
        source_margin_teacher_gate=(
            None if args.source_margin_teacher_gate is None
            else bool(args.source_margin_teacher_gate)),
        teacher_audit_enable=(
            None if args.teacher_audit_enable is None
            else bool(args.teacher_audit_enable)),
        teacher_audit_anchor_size=args.teacher_audit_anchor_size,
        teacher_audit_audit_size=args.teacher_audit_audit_size,
        teacher_audit_tau_agree=args.teacher_audit_tau_agree,
        teacher_audit_tau_disagree=args.teacher_audit_tau_disagree,
        teacher_audit_fn_tau=args.teacher_audit_fn_tau,
        teacher_audit_max_age=args.teacher_audit_max_age,
        teacher_audit_max_per_cluster=args.teacher_audit_max_per_cluster,
        hard_pair_token_enable=(
            None if args.hard_pair_token_enable is None
            else bool(args.hard_pair_token_enable)),
        hard_pair_token_weight=args.hard_pair_token_weight,
        hard_pair_token_margin=args.hard_pair_token_margin,
        hard_pair_token_capacity=args.hard_pair_token_capacity,
        hard_pair_token_min_count=args.hard_pair_token_min_count,
        hard_pair_token_teacher_gate=(
            None if args.hard_pair_token_teacher_gate is None
            else bool(args.hard_pair_token_teacher_gate)),
        hard_pair_text_token_enable=(
            None if args.hard_pair_text_token_enable is None
            else bool(args.hard_pair_text_token_enable)),
        hard_pair_text_token_weight=args.hard_pair_text_token_weight,
        hard_pair_text_token_margin=args.hard_pair_text_token_margin,
        hard_pair_text_token_capacity=args.hard_pair_text_token_capacity,
        hard_pair_text_token_min_count=args.hard_pair_text_token_min_count,
        hard_pair_text_token_teacher_gate=(
            None if args.hard_pair_text_token_teacher_gate is None
            else bool(args.hard_pair_text_token_teacher_gate)),
        spectral_smallbatch_mode=args.spectral_smallbatch_mode,
        gram_anchor_weight=args.gram_anchor_weight,
        token_anchor_weight=args.token_anchor_weight,
        token_center_anchor_weight=args.token_center_anchor_weight,
        token_center_anchor_min_energy=args.token_center_anchor_min_energy,
        token_var_weight=args.token_var_weight,
        token_var_gamma_img=args.token_var_gamma_img,
        token_var_gamma_txt=args.token_var_gamma_txt,
        token_var_eps=args.token_var_eps,
        token_center_pr_weight=args.token_center_pr_weight,
        token_center_pr_r_cap=args.token_center_pr_r_cap,
        token_center_pr_energy_low=args.token_center_pr_energy_low,
        token_center_pr_energy_high=args.token_center_pr_energy_high,
        token_center_pr_eps=args.token_center_pr_eps,
        token_c9_weight=args.token_c9_weight,
        token_c9_r_cap=args.token_c9_r_cap,
        token_c9_eta=args.token_c9_eta,
        token_c9_r99_fraction=args.token_c9_r99_fraction,
        token_c9_min_anchor_energy=args.token_c9_min_anchor_energy,
        token_c9_energy_low=args.token_c9_energy_low,
        token_c9_energy_high=args.token_c9_energy_high,
        token_c9_eps=args.token_c9_eps,
        token_c10_weight=args.token_c10_weight,
        token_c10_alpha=args.token_c10_alpha,
        token_c10_r_cap=args.token_c10_r_cap,
        token_c10_eps=args.token_c10_eps,
        token_mid_cos_weight=args.token_mid_cos_weight,
        token_mid_cos_block=args.token_mid_cos_block,
        token_direct_ctx_weight=args.token_direct_ctx_weight,
        token_ctx_recon_weight=args.token_ctx_recon_weight,
        token_center_cos_weight=args.token_center_cos_weight,
        token_center_cos_img_weight=args.token_center_cos_img_weight,
        token_frontend_center_cos_weight=args.token_frontend_center_cos_weight,
        token_frontend_center_cos_img_weight=args.token_frontend_center_cos_img_weight,
        token_frontend_center_anchor_weight=args.token_frontend_center_anchor_weight,
        token_frontend_center_anchor_img_weight=args.token_frontend_center_anchor_img_weight,
        token_c17_weight=args.token_c17_weight,
        token_c17_img_weight=args.token_c17_img_weight,
        token_c17_rho=args.token_c17_rho,
        token_c17_r_cap=args.token_c17_r_cap,
        token_c17_eps=args.token_c17_eps,
        ssm_token_center=args.ssm_token_center,
        ssm_scan_residual_scale=args.ssm_scan_residual_scale,
        gram_max_tokens=args.gram_max_tokens,
        cross_mask=args.cross_mask,
        cross_mask_weight=args.cross_mask_weight,
        cross_pred_query_mode=args.cross_pred_query_mode,
        cross_pred_loss=args.cross_pred_loss,
        region_jepa_weight=args.region_jepa_weight,
        region_jepa_max_groups=args.region_jepa_max_groups,
        stat_pred_weight=args.stat_pred_weight,
        stat_pred_img_weight=args.stat_pred_img_weight,
        stat_pred_rank=args.stat_pred_rank,
        stat_pred_hidden_ratio=args.stat_pred_hidden_ratio,
        stat_pred_seed=args.stat_pred_seed,
        stat_pred_hidden_dim=args.stat_pred_hidden_dim,
        cross_text_all_mask_query=args.cross_text_all_mask_query,
        cross_text_dense_ce=args.cross_text_dense_ce,
        cross_text_content_only_ce=args.cross_text_content_only_ce,
        cross_text_decoder_valid=args.cross_text_decoder_valid,
        cross_text_decoder_grad_block=args.cross_text_decoder_grad_block,
        cross_cf_weight=args.cross_cf_weight,
        cross_cf_margin=args.cross_cf_margin,
        cross_cf_other_detach=args.cross_cf_other_detach,
        cross_target_logit_weight=args.cross_target_logit_weight,
        cross_ms_weight=args.cross_ms_weight,
        cross_ms_max_sources=args.cross_ms_max_sources,
        cross_ms_other_detach=args.cross_ms_other_detach,
        cross_zero_util_weight=args.cross_zero_util_weight,
        cross_zero_util_margin=args.cross_zero_util_margin,
        cross_txt_reader=args.cross_txt_reader,
        relation_field_k=args.relation_field_k,
        relation_field_rank=args.relation_field_rank,
        relation_field_lambda=args.relation_field_lambda,
        relation_field_eta=args.relation_field_eta,
        cross_txt_q_adapter=args.cross_txt_q_adapter,
        cross_txt_q_adapter_ratio=args.cross_txt_q_adapter_ratio,
        cross_txt_q_adapter_beta=args.cross_txt_q_adapter_beta,
        cross_txt_q_adapter_threshold=args.cross_txt_q_adapter_threshold,
        cross_txt_q_adapter_steps=args.cross_txt_q_adapter_steps,
        cross_txt_q_adapter_gamma=args.cross_txt_q_adapter_gamma,
        native_pool_distill_weight=args.native_pool_distill_weight,
        native_pool_text_last_nomask=args.native_pool_text_last_nomask,
        native_pool_distill_eps=args.native_pool_distill_eps,
        native_pool_residual_weight=args.native_pool_residual_weight,
        native_pool_residual_alpha=args.native_pool_residual_alpha,
        native_token_distill_weight=args.native_token_distill_weight,
        native_pool_shared_adapter=args.native_pool_shared_adapter,
        teacher_token_anchor_weight=args.teacher_token_anchor_weight,
        teacher_token_anchor_seed=args.teacher_token_anchor_seed,
        teacher_global_token=args.teacher_global_token,
        teacher_global_token_seed=args.teacher_global_token_seed,
        teacher_global_pred_weight=args.teacher_global_pred_weight,
        teacher_global_pred_hidden=args.teacher_global_pred_hidden,
        teacher_global_pred_anti_weight=args.teacher_global_pred_anti_weight,
        teacher_global_pred_anti_gamma=args.teacher_global_pred_anti_gamma,
        teacher_global_pred_anti_cov=args.teacher_global_pred_anti_cov,
        teacher_global_pred_anti_min_count=args.teacher_global_pred_anti_min_count,
        teacher_global_pred_anti_queue=args.teacher_global_pred_anti_queue,
        teacher_global_pred_anti_eps=args.teacher_global_pred_anti_eps,
        pac_new_lr_scale=args.pac_new_lr_scale,
        pac_z_lr_scale=args.pac_z_lr_scale,
        recon_weight=args.recon_weight,
        cross_weight=args.cross_weight,
        cross_txt_weight=args.cross_txt_weight,
        image_recon_reduction=args.image_recon_reduction,
        rgb_normalization=(args.rgb_normalization or ("fixed" if rgb_stats else None)),
        rgb_mean=tuple(rgb_stats.get("mean", ())) if rgb_stats else (),
        rgb_scale=tuple(rgb_stats.get("scale", ())) if rgb_stats else (),
        rgb_stats_n_images=(int(rgb_stats.get("n_images", 0) or 0) if rgb_stats else 0),
        rgb_stats_source=(str(rgb_stats.get("source", "")) if rgb_stats else ""),
        rgb_stats_sha256=(str(rgb_stats.get("sha256", "")) if rgb_stats else ""),
        jepa_weight=args.jepa_weight,
        jepa_loss_kind=args.jepa_loss_kind,
        ladder_stage=args.ladder_stage,
        ema_decay_schedule=args.ema_decay_schedule,
        ema_decay_start=args.ema_decay_start,
        ema_decay_end=args.ema_decay_end,
        cross_pred_center_weight=args.cross_pred_center_weight,
        cross_pred_center_eps=args.cross_pred_center_eps,
        pac_enabled=args.pac,
        anchor_modality=args.anchor_modality,
        psi_enabled=args.psi,
        psi_transient_steps=args.psi_transient_steps,
        psi_scan_steps=args.psi_scan_steps,
        psi_delta=args.psi_delta,
        psi_gamma=args.psi_gamma,
        psi_residual=args.psi_residual,
        psi_readout_weight=args.psi_readout_weight,
        psi_var_weight=args.psi_var_weight,
        psi_stop_weight=args.psi_stop_weight,
        psi_consist_weight=args.psi_consist_weight,
        psi_h_var_weight=args.psi_h_var_weight,
        psi_h_cov_weight=args.psi_h_cov_weight,
        psi_h_ac_buffer=args.psi_h_ac_buffer,
        psi_var_ac_buffer=args.psi_var_ac_buffer,
        psi_nontriv_weight=args.psi_nontriv_weight,
        psi_nontriv_eps=args.psi_nontriv_eps,
        flow_enabled=args.flow,
        flow_depth=args.flow_depth,
        flow_heads=args.flow_heads,
        flow_steps=args.flow_steps,
        flow_weight=args.flow_weight,
        flow_cond_enabled=args.flow_cond,
        flow_cond_weight=args.flow_cond_weight,
        flow_adaln=args.flow_adaln,
        image_flow_weight=args.image_flow_weight,
        image_flow_sample_steps=args.image_flow_sample_steps,
        score_enabled=args.score,
        score_dsm_weight=args.score_dsm_weight,
        score_anchor_weight=args.score_anchor_weight,
        score_valid_mask=getattr(args, "score_valid_mask", None),
        score_sigma_min=args.score_sigma_min,
        score_sigma_max=args.score_sigma_max,
        score_anchor_sigma=args.score_anchor_sigma,
        share_trunk=args.share_trunk,
        share_frontend_proj=args.share_frontend_proj,
        frontend_proj_kind=args.frontend_proj_kind,
        frontend_proj_seed=args.frontend_proj_seed,
        embed_factor=args.embed_factor,
        grad_checkpoint=args.grad_checkpoint,
        curriculum_enabled=args.curriculum_enabled,
        curriculum_psi_reg_scale=args.curriculum_psi_reg_scale,
        curriculum_s1_end=args.curriculum_s1_end,
        curriculum_s3_start=args.curriculum_s3_start,
        curriculum_eps=args.curriculum_eps,
        curriculum_stationary_window=args.curriculum_stationary_window,
        curriculum_dynamic_gating=args.curriculum_dynamic_gating,
        curriculum_max_s1_frac=args.curriculum_max_s1_frac,
        curriculum_use_mbar_delta=args.curriculum_use_mbar_delta,
        curriculum_mbar_delta_eps=args.curriculum_mbar_delta_eps,
        escape_loss_weight=args.escape_loss_weight,
        escape_loss_tau=args.escape_loss_tau,
        higher_order_weight=args.higher_order_weight,
        higher_order_target_mode=args.higher_order_target_mode,
        higher_order_joint_gate=args.higher_order_joint_gate,
        score_anchor_start=args.score_anchor_start,
        flow_in_pretrain=args.flow_in_pretrain,
        adapt_gate_enabled=args.adapt_gate,
        adapt_gate_lambda_min=args.adapt_gate_lambda_min,
        adapt_gate_lambda_max=args.adapt_gate_lambda_max,
        adapt_gate_beta=args.adapt_gate_beta,
        adapt_gate_gamma=args.adapt_gate_gamma,
        adapt_gate_space=args.adapt_gate_space,
    )
    if resume_blob is not None:
        # resume：cfg 以 checkpoint 为准，忽略本次 CLI 覆盖项（保证权重形状一致）。
        # 初始化来源是一次性操作元数据，不应在 resume 时重新触发外部 PCA 加载。
        # 过滤掉已删除/未知字段（如历史 ckpt 中的压缩配置 rho_*），兼容旧 ckpt resume。
        # 旧 ckpt 的未知字段过滤与 align_var_weight → escape_loss_weight 迁移
        # 统一由 config_from_checkpoint 完成，推理/诊断共用同一入口。
        cfg = config_from_checkpoint(resume_blob["cfg"])
        apply_relation_norm_resume_guard(cfg, args.relation_norm_position)
        cfg = apply_modality_update_resume_guard(cfg, args)
        cfg = apply_c70_resume_query_mode(cfg, args.cross_pred_query_mode)
        if args.cross_pred_loss is not None:
            if args.cross_pred_loss not in ("cosine", "l1"):
                raise ValueError("cross_pred_loss 只支持 cosine|l1")
            cfg.cross_pred_loss = args.cross_pred_loss
        cfg = apply_c111_resume_overrides(cfg, args)
        if args.image_flow_sample_steps is not None:
            cfg.image_flow_sample_steps = args.image_flow_sample_steps
        if args.image_flow_weight is not None and float(args.image_flow_weight) > 0.0:
            if float(getattr(cfg, "image_flow_weight", 0.0) or 0.0) <= 0.0:
                raise ValueError(
                    "resume 不允许从 image_flow_weight=0 用 CLI 创建新参数分支；"
                    "请作为新初始化运行，或使用已启用 image_flow 的 checkpoint")
            cfg.image_flow_weight = float(args.image_flow_weight)
        # 纯损失标量 / 布尔开关不影响权重形状，resume 时允许 CLI 覆盖对照。
        # 反塌缩逃逸损失（math.md §2.2.8.3）：旧 ckpt 里 weight=0，对照需可开
        if args.escape_loss_weight is not None:
            cfg.escape_loss_weight = args.escape_loss_weight
        if args.escape_loss_tau is not None:
            cfg.escape_loss_tau = args.escape_loss_tau
        # 谱势反塌缩（math.md §2.2.10）：纯损失标量 + 字符串开关，不影响权重形状，resume 对照需可开
        if args.spectral_reg is not None:
            cfg.spectral_reg = args.spectral_reg
        if getattr(args, "spectral_eps", None) is not None:
            cfg.spectral_eps = args.spectral_eps
        if getattr(args, "score_valid_mask", None) is not None:
            cfg.score_valid_mask = bool(args.score_valid_mask)
        if args.token_spectral_weight is not None:
            cfg.token_spectral_weight = args.token_spectral_weight
        if args.token_spectral_pac_ungated is not None:
            cfg.token_spectral_pac_ungated = bool(args.token_spectral_pac_ungated)
        if args.spectral_smallbatch_mode is not None:
            cfg.spectral_smallbatch_mode = args.spectral_smallbatch_mode
        apply_joint_window_resume_guard(cfg, args.joint_window_spectral_correction)
        # 方向 A 边际高阶矩反塌缩（math.md §2.2.14.8）：纯损失标量，不影响权重形状，resume 对照需可开
        if args.higher_order_weight is not None:
            cfg.higher_order_weight = args.higher_order_weight
        if args.higher_order_target_mode is not None:
            cfg.higher_order_target_mode = args.higher_order_target_mode
        if args.higher_order_joint_gate is not None:
            cfg.higher_order_joint_gate = args.higher_order_joint_gate
        # M̄ Δ 合成门控（math.md §3.4.2）：默认关，对照可开
        if args.curriculum_use_mbar_delta is not None:
            cfg.curriculum_use_mbar_delta = bool(args.curriculum_use_mbar_delta)
        if args.curriculum_mbar_delta_eps is not None:
            cfg.curriculum_mbar_delta_eps = args.curriculum_mbar_delta_eps
        # onset 自适应门控 λ(t)（math.md §2.2.14.11）：纯标量/布尔/字符串，不影响权重形状，resume 对照可开
        if args.adapt_gate is not None:
            cfg.adapt_gate_enabled = bool(args.adapt_gate)
        if args.adapt_gate_lambda_min is not None:
            cfg.adapt_gate_lambda_min = float(args.adapt_gate_lambda_min)
        if args.adapt_gate_lambda_max is not None:
            cfg.adapt_gate_lambda_max = float(args.adapt_gate_lambda_max)
        if args.adapt_gate_beta is not None:
            cfg.adapt_gate_beta = float(args.adapt_gate_beta)
        if args.adapt_gate_gamma is not None:
            cfg.adapt_gate_gamma = float(args.adapt_gate_gamma)
        if args.adapt_gate_space is not None:
            cfg.adapt_gate_space = args.adapt_gate_space
        # resume 不重新执行一次性嵌入初始化，也不要求原 PCA 文件仍存在。
        cfg.text_embedding_init = "random"
        cfg.text_embedding_init_path = ""
        cfg.text_embedding_projection = "random_orthogonal"
        validate_cross_modal_config(cfg, require_content_ids=False)
    # —— 主干 SSM 选择性扫描后端（math.md §3.7.4）：显式 CLI >（fresh auto）> ckpt/fresh 默认 ——
    # ssm_selective 是结构开关（换 SSM 层类）：resume 时默认沿用 ckpt（旧 ckpt 缺省 False → 逐字旧行为）；
    # fresh 未显式传时 auto = CUDA 且 backbone∈{mamba,hybrid}。ssm_spec_weight 是纯损失标量，resume 可覆盖。
    if args.ssm_selective is not None:
        cfg.ssm_selective = bool(args.ssm_selective)
    elif resume_blob is None:
        cfg.ssm_selective = bool(device.type == "cuda" and cfg.backbone in ("mamba", "hybrid"))
    if args.ssm_spec_weight is not None:
        cfg.ssm_spec_weight = float(args.ssm_spec_weight)
    if args.ssm_token_center is not None:
        cfg.ssm_token_center = float(args.ssm_token_center)
    assert 0.0 <= float(cfg.ssm_token_center) <= 1.0
    if args.ssm_scan_residual_scale is not None:
        cfg.ssm_scan_residual_scale = float(args.ssm_scan_residual_scale)
    assert 0.0 <= float(cfg.ssm_scan_residual_scale) <= 1.0
    assert cfg.width % cfg.heads == 0, f"前端宽度 ({cfg.width}) 必须能被 heads ({cfg.heads}) 整除"
    assert cfg.dim % cfg.heads == 0, f"Z/核心宽度 ({cfg.dim}) 必须能被 heads ({cfg.heads}) 整除"
    assert cfg.image_size % cfg.vision_patch == 0, "image_size 必须能被前端 patch 边长整除"

    if rank == 0:
        print(f"device: {device} | world_size: {world_size} | preset: {args.preset} "
              f"| d={cfg.dim} d_hidden={cfg.width} "
          f"depth={cfg.depth} heads={cfg.heads} backbone={cfg.backbone} "
          f"frontend={cfg.image_frontend} image={cfg.image_size} patch={cfg.patch_size} "
          f"latent_len={cfg.text_len} "
          f"cross_mask={cfg.cross_mask} pac={cfg.pac_enabled} "
          f"psi={cfg.psi_enabled}")

    # —— 词表（tokenizer）选择 ——
    tokenizer_meta = None
    if resume_blob is not None and resume_blob.get("tokenizer_meta"):
        # resume：优先从 checkpoint 恢复词表，保证 vocab 一致；vocab_size 稍后统一用 checkpoint 值。
        tokenizer_meta = resume_blob["tokenizer_meta"]
        tokenizer = _restore_tokenizer(resume_blob)
        pad_id, mask_id, vocab_size = tokenizer.pad_id, tokenizer.mask_id, tokenizer.vocab_size
    elif args.tokenizer == "llada":
        tokenizer = LLaDATokenizer(args.llada_model)
        pad_id, mask_id, vocab_size = tokenizer.pad_id, tokenizer.mask_id, tokenizer.vocab_size
        tokenizer_meta = {"type": "llada", "model": args.llada_model}
    elif args.tokenizer == "siglip_text":
        tokenizer = SigLIPTokenizer(args.siglip2_text_model)
        pad_id, mask_id, vocab_size = tokenizer.pad_id, tokenizer.mask_id, tokenizer.vocab_size
        tokenizer_meta = {"type": "siglip_text", "model": args.siglip2_text_model,
                          "mask_id": mask_id}
    elif args.data == "real":
        if args.hf_endpoint:
            os.environ["HF_ENDPOINT"] = args.hf_endpoint
        tokenizer = load_hf_tokenizer(args.tokenizer_name)
        pad_id, mask_id, vocab_size = ensure_special_tokens(tokenizer)
    else:
        tokenizer = None  # 由 build_dataset 内部构造 CharTokenizer

    # —— 数据台账（可选）：登记本次公开数据集，训练后记录进度/完成 ——
    ledger = None
    registered = {}
    if args.ledger:
        from data_prepare.ledger import Ledger

        ledger = Ledger(args.ledger)
        registered = register_datasets(ledger, args, data_cfg)
        if rank == 0:
            print(f"数据台账: {args.ledger}（登记 {len(registered)} 个数据集）")

    # —— 数据装配 ——
    eval_gen = None
    if args.data == "real":
        tok_name = (args.llada_model if args.tokenizer == "llada"
                    else args.siglip2_text_model if args.tokenizer == "siglip_text"
                    else args.tokenizer_name)
        if data_cfg and data_cfg.get("train"):
            # 中档 manifest：train 多数据集加权混合 + 独立 eval 集。
            train_specs = data_cfg["train"]
            if cfg.region_jepa_weight > 0:
                from data_prepare.flickr_entities import bind_region_train_spec
                train_specs = [
                    bind_region_train_spec(
                        spec, vision_patch=cfg.vision_patch,
                        max_groups=cfg.region_jepa_max_groups)
                    for spec in train_specs
                ]
            eval_specs = data_cfg.get("eval") or train_specs
            # In-training evaluation always uses the legacy 2-item contract.
            # If no separate eval block exists, do not reuse the region side
            # channel from the training specs.
            from data_prepare.flickr_entities import without_region_metadata
            eval_specs = without_region_metadata(eval_specs)
            gen = mixture_iterator(
                train_specs, tokenizer, pad_id, cfg.text_len, cfg.image_size,
                seed=args.seed + rank, shuffle_buffer=args.shuffle_buffer,
                ledger=ledger, include_source=True,
            )
            eval_gen = mixture_iterator(
                eval_specs, tokenizer, pad_id, cfg.text_len, cfg.image_size,
                seed=args.seed + rank, shuffle_buffer=args.shuffle_buffer,
                augment=False,
            )
            source = f"{len(train_specs)} 个数据集（manifest）"
        else:
            gen = real_batch_iterator(
                args, tokenizer, pad_id, cfg.text_len, cfg.image_size,
                shuffle_buffer=args.shuffle_buffer, seed=args.seed + rank,
            )
            eval_gen = gen
            source = args.data_dir or args.dataset_name
        # manifest 路径的 eval_gen 是独立流，可安全预取；单生成器路径与评估共享，
        # 后台线程会改变评估取到的样本，因此保持同步。
        if data_cfg and data_cfg.get("train") and args.prefetch > 0:
            gen = prefetch_iterator(gen, args.prefetch)
        batch_fn = real_batch_fn(
            gen, args.batch_size, device,
            pin_memory=(device.type == "cuda"), non_blocking=(device.type == "cuda"),
        )
        print(f"数据: 真实图文对（{source}） | tokenizer: {tok_name} | "
              f"vocab={vocab_size} pad={pad_id} mask={mask_id}")
    else:
        images, caption_ids, captions, tokenizer = build_dataset(
            args.dataset_size, cfg.image_size, cfg.text_len, seed=args.seed + rank, tokenizer=tokenizer
        )
        pad_id, mask_id = tokenizer.pad_id, tokenizer.mask_id
        vocab_size = tokenizer.vocab_size
        if tokenizer_meta is None:
            tokenizer_meta = {"type": "char", "itos": getattr(tokenizer, "itos", None)}
        batch_fn = synthetic_batch_fn(images, caption_ids, args.batch_size, device)

    if (getattr(cfg, "cross_text_content_only_ce", False)
            or float(getattr(cfg, "caption_bow_weight", 0.0) or 0.0) > 0.0):
        # 特殊 ID 由实际 tokenizer 提供，避免在通用损失中硬编码 SigLIP 词表。
        # pad/mask 也显式排除；checkpoint cfg 保存同一集合，供恢复和只读探针复核。
        hf_tok = getattr(tokenizer, "tok", None)
        special_ids = set(getattr(hf_tok, "all_special_ids", []) or [])
        special_ids.update({int(pad_id), int(mask_id)})
        cfg.text_special_token_ids = tuple(sorted(special_ids))
    if float(getattr(cfg, "caption_bow_weight", 0.0) or 0.0) > 0.0:
        cfg.caption_bow_vocab_size = int(vocab_size)
    validate_cross_modal_config(cfg)
    validate_tokenizer_frontend(cfg, tokenizer)

    if resume_blob is not None:
        vocab_size = resume_blob["vocab_size"]  # 词表大小以 checkpoint 为准
        if float(getattr(cfg, "caption_bow_weight", 0.0) or 0.0) > 0.0:
            cfg.caption_bow_vocab_size = int(vocab_size)
    validate_cross_modal_config(cfg)
    model = MultimodalJEPA(cfg, vocab_size).to(device)
    raw = _unwrap(model)
    if cfg.text_frontend == "siglip2_text":
        tower_limit = raw.text_online.patch_embed.max_length
        if tower_limit and cfg.text_len > tower_limit:
            raise ValueError(
                f"text_max_len={cfg.text_len} 超过 {cfg.siglip2_text_model} "
                f"文本塔位置上限 {tower_limit}；请显式下调 --text-max-len。"
            )
    if init_blob is not None:
        raw.load_state_dict_for_restore(init_blob["model"])
        raw.restore_missing_targets_from_online(init_blob["model"])
        if rank == 0:
            print(f"init-from: 仅加载模型权重 {args.init_from}；optimizer/step/memory 重新开始")
    if args.teacher_global_proj_ckpt:
        if resume_blob is not None:
            raise ValueError("--teacher-global-proj-ckpt 不能与 --resume 同用；"
                             "恢复实验必须沿用 checkpoint 内固定 R")
        if not bool(getattr(cfg, "teacher_global_token", False)):
            raise ValueError("--teacher-global-proj-ckpt 需要 --teacher-global-token 1")
        _proj_blob = torch.load(
            args.teacher_global_proj_ckpt, map_location="cpu", weights_only=False)
        from model.sample_contrast import extract_linear_proj_weight
        _w = extract_linear_proj_weight(_proj_blob["model"], shared=True)
        _R = getattr(raw, "teacher_global_proj", None)
        if _R is None:
            raise RuntimeError("模型缺少 teacher_global_proj buffer")
        if tuple(_w.shape) != tuple(_R.shape):
            raise ValueError(
                f"frozen-bank 线性头 {tuple(_w.shape)} 与 teacher_global_proj "
                f"{tuple(_R.shape)} 形状不一致")
        with torch.no_grad():
            _R.copy_(_w.to(device=_R.device, dtype=_R.dtype))
        if rank == 0:
            print(f"teacher-global-proj: 从 {args.teacher_global_proj_ckpt} 复制冻结线性 key 映射 "
                  f"{tuple(_R.shape)}（不训练）")
    elif resume_blob is None and cfg.text_embedding_init == "llada_pca":
        if cfg.text_frontend == "siglip2_text":
            raise ValueError("text_embedding_init=llada_pca 与 siglip2_text 不兼容")
        # 只在全新训练且没有 init-from 时应用；resume 永远以 ckpt 权重为准。
        from model.text_init import initialize_text_from_llada, sync_initialized_text_copies
        init_info = initialize_text_from_llada(raw.text_online, cfg, vocab_size)
        sync_initialized_text_copies(raw)
        if rank == 0:
            print("text-embedding-init: " + json.dumps(init_info, ensure_ascii=False))
    if resume_blob is not None:
        raw.load_state_dict_for_restore(resume_blob["model"])
        # 新 checkpoint 保存完整 target/anchor；旧 checkpoint 缺这些键时才从
        # online 重建，避免无条件覆盖已恢复的 EMA 目标与冻结 f0。
        raw.restore_missing_targets_from_online(resume_blob["model"])
        # resume 必须携带完整 v2 记忆；缺键/空 dict/旧格式一律拒绝静默从零开始。
        if not hasattr(raw, "memory_bank"):
            raise RuntimeError("当前模型缺少 memory_bank，无法按严格策略 resume")
        memory_state = resume_blob.get("memory_bank")
        if not memory_state:
            from model.cumulative_memory import IncompleteHigherMomentsError
            raise IncompleteHigherMomentsError(
                "resume checkpoint 缺少/为空 memory_bank（旧格式无 v2 高阶完整度）。"
                "若只需恢复模型权重，请使用评估/诊断入口；若确认要重新初始化统计，"
                "请显式移除 checkpoint 的 memory_bank 后作为新训练运行，而不是 resume。")
        raw.memory_bank.load_state_dict(memory_state)
        raw.memory_bank.to(device)
        if raw.sequence_mean_memory.enabled:
            restore_sequence_mean_memory_from_blob(
                raw.sequence_mean_memory, resume_blob, current_step=start_step)
    if raw.sequence_mean_memory.enabled and dist.is_available() and dist.is_initialized():
        raise ValueError("C127 sequence-mean FIFO 首版仅支持 world_size=1；"
                         "请关闭 distributed 或 pooled_mean_pr_memory_capacity")
    validate_distributed_scope(cfg, world_size)

    # —— torch.compile 训练热路径（不改变数学，仅算子融合加速）——
    # 默认取 cfg.compile（config 默认 True，CUDA 生产开）；CPU 设备守卫自动关，
    # dev/launch_train.sh 还会显式传 --compile 0。必须在 DDP wrap 之前完成（compile → DDP 是推荐顺序）。
    use_compile = args.compile if args.compile is not None else (cfg.compile and device.type == "cuda")
    cfg.compile = use_compile
    if use_compile:
        names = compile_for_training(model, use_compile, device) or []
        if rank == 0:
            print(f"torch.compile: ON mode=default modules={names}")
    elif rank == 0:
        print("torch.compile: OFF（CPU auto 或 --compile 0）")
    if rank == 0:
        _ssm_note = "ON" if cfg.ssm_selective else "OFF"
        if cfg.ssm_selective:
            _ssm_note += f"（spec_weight={cfg.ssm_spec_weight}）"
        print(f"ssm_selective: {_ssm_note}（backbone={cfg.backbone}, math.md §3.7.4）")
    if world_size > 1:
        # find_unused_parameters=True：默认 BYOL 下 proj 等分支本步不参与 loss，
        # 需遍历图跳过未用参数，否则 DDP 报「未参与反向」错。代价是一次图遍历。
        # CPU（gloo）下不传 device_ids；CUDA 下绑定本地卡。
        ddp_kwargs = {"device_ids": [device]} if torch.cuda.is_available() else {}
        model = DDP(model, find_unused_parameters=True, **ddp_kwargs)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if rank == 0:
        print(f"参数: {total/1e6:.2f}M 总 | {trainable/1e6:.2f}M 可训练 | vocab={vocab_size}")

    writer = make_writer(args.logdir, rank)

    # —— 优化器：统一在 main 创建（PAC 参数分组）；resume 时恢复 optimizer 状态（moment 等）——
    optimizer = make_optimizer(_unwrap(model), args.lr, args.optim)
    if resume_blob is not None and resume_blob.get("optimizer") is not None:
        _opt = resume_blob["optimizer"]
        # ckpt 以 save_dtype=bf16 落盘时，optimizer 的浮点 moment（absmax/qmap/exp_avg* 等）
        # 被降到 bf16；bitsandbytes 8-bit 内部以 fp32 维护这些反量化关键量，load 前必须
        # 转回 fp32，否则反量化出 inf/nan，optimizer.step() 把权重更新为 NaN（首步后全崩）。
        _opt = _cast_floating(_opt, torch.float32)
        if getattr(raw, "_sigma_embed_migrated_from_time", False):
            print("[warn] 旧 checkpoint 缺少 velocity.sigma_embed：模型权重已迁移，"
                  "主优化器动量重新初始化，避免参数顺序/状态错位。")
        else:
            optimizer.load_state_dict(_opt)

    resume_micro_step = resolve_resume_micro_step(resume_blob, cfg)
    train(model, batch_fn, pad_id, mask_id, device, args.steps, args.lr, optim=args.optim,
          rank=rank, writer=writer, optimizer=optimizer, start_step=start_step,
          save_path=args.save or None, save_every=args.save_every, save_dtype=args.save_dtype,
          vocab_size=vocab_size, tokenizer_meta=tokenizer_meta,
          max_grad_norm=args.max_grad_norm, grad_accum=args.grad_accum,
          diag_every=args.diag_every, schedule_steps=args.schedule_steps,
          start_micro_step=resume_micro_step)

    flow_optimizer = None
    flow_step = int(resume_blob.get("flow_step", 0)) if resume_blob else 0
    flow_target_steps = int(resume_blob.get("flow_target_steps", 0)) if resume_blob else 0
    # 即使本次跳过 Flow，也保留 checkpoint 中已有的 optimizer 状态，供以后延长阶段。
    if resume_blob and resume_blob.get("flow_optimizer") is not None and _unwrap(model).velocity is not None:
        flow_optimizer = build_optimizer(
            [p for p in _unwrap(model).velocity.parameters() if p.requires_grad],
            args.lr, args.optim)
        flow_opt_state = _cast_floating(resume_blob["flow_optimizer"], torch.float32)
        if getattr(_unwrap(model), "_sigma_embed_migrated_from_time", False):
            print("[warn] 旧 checkpoint 缺少 velocity.sigma_embed：Flow 优化器动量重新初始化。")
        else:
            flow_optimizer.load_state_dict(flow_opt_state)
    if args.flow_stage_steps > 0:
        if flow_step >= args.flow_stage_steps and flow_target_steps == args.flow_stage_steps:
            if rank == 0:
                print(f"\n=== Flow 阶段已完成（{flow_step}/{flow_target_steps} 步），跳过，不重复训练 ===")
        else:
            if rank == 0:
                print(f"\n=== Flow 阶段（§4.2(e)）：冻结 E_ξ/E_θ，只训 v_ψ，"
                      f"{flow_step}→{args.flow_stage_steps} 步 ===")
            if flow_optimizer is None:
                flow_optimizer = build_optimizer(
                    [p for p in _unwrap(model).velocity.parameters() if p.requires_grad],
                    args.lr, args.optim)

            def _save_flow_progress(step, opt):
                if not args.save:
                    return
                tmp = args.save + ".tmp"
                save_checkpoint(tmp, _unwrap(model), cfg, vocab_size,
                                tokenizer_meta=tokenizer_meta, save_dtype=args.save_dtype,
                                optimizer=optimizer, step=max(start_step, args.steps),
                                rng_state=_capture_rng(), flow_optimizer=opt,
                                flow_step=step, flow_target_steps=args.flow_stage_steps,
                                global_micro_step=getattr(raw, "global_micro_step", None))
                os.replace(tmp, args.save)

            _, flow_optimizer = train_flow_stage(
                model, batch_fn, device, args.flow_stage_steps, args.lr, optim=args.optim,
                rank=rank, writer=writer, max_grad_norm=args.max_grad_norm,
                start_step=flow_step, optimizer=flow_optimizer,
                save_callback=_save_flow_progress, save_every=args.save_every)
            flow_step = args.flow_stage_steps
            flow_target_steps = args.flow_stage_steps

    if rank == 0 and args.save:
        # DDP 下 state_dict 键带 "module." 前缀，落盘前解包回裸模型，供 inference 直接加载。
        # 小磁盘友好：先删旧文件与残留 .tmp 再写（峰值 1×），完成后 os.replace 原子可见。
        tmp = args.save + ".tmp"
        for _p in (tmp, args.save):
            if os.path.exists(_p):
                os.remove(_p)
        save_checkpoint(tmp, _unwrap(model), cfg, vocab_size,
                        tokenizer_meta=tokenizer_meta, save_dtype=args.save_dtype,
                        optimizer=optimizer, step=max(start_step, args.steps),
                        rng_state=_capture_rng(), flow_optimizer=flow_optimizer,
                        flow_step=flow_step, flow_target_steps=flow_target_steps,
                        global_micro_step=getattr(raw, "global_micro_step", None))
        os.replace(tmp, args.save)

    # —— 健康断言门控（冒烟真实度优化）：保存后、评测前检查塌缩指标，失败 exit 1 ——
    # 放在 save 之后：即使塌缩也保留 checkpoint 供事后诊断；放在 eval 之前：塌缩模型的检索指标无意义。
    if rank == 0 and args.assert_health:
        hstats = collect_health_stats(
            model, batch_fn, pad_id, mask_id, args.steps, n_batches=args.health_samples,
        )
        from evaluation.health import required_keys_for_config
        assert_health(hstats, expect_collapse=args.health_expect_collapse,
                      required_keys=required_keys_for_config(cfg))

    # —— 数据台账收尾：记录本次训练会话 + 累加数据集进度（仅 rank0）——
    if rank == 0 and ledger is not None:
        trained_steps = max(0, args.steps - start_step)
        ledger.record_run(
            run_id=f"{args.preset}-{int(time.time())}", preset=args.preset,
            ckpt_path=args.save, start_step=start_step,
            end_step=max(start_step, args.steps), steps=args.steps,
            config=dataclasses.asdict(cfg),
        )
        for dsid in registered:
            ledger.update_dataset_progress(dsid, steps=trained_steps)
        ledger.close()

    if rank == 0:
        if args.data == "real":
            i2t, t2i = evaluate_real(_unwrap(model), eval_gen, tokenizer, pad_id, device,
                                     args.eval_samples)
        else:
            i2t, t2i = evaluate(_unwrap(model), images, caption_ids, captions, tokenizer, device,
                                args.eval_samples, pad_id=pad_id)
        if writer is not None and i2t is not None and t2i is not None:
            writer.add_scalar("eval/i2t_top1", i2t, args.steps)
            writer.add_scalar("eval/t2i_top1", t2i, args.steps)

    if writer is not None:
        writer.close()

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
