"""I_sample：独立于 JEPA/decoder 的样本级读出与检索接口。

架构边界（Architecture.md §2.2）：
- ``content_final`` 来自 shared core 后的共同 Z；
- ``content_head`` / ``content_frontend`` 只是 Z 前/入口诊断表示，**不得**
  接入 JEPA 目标、reader、decoder 或 Flow；
- ``teacher_jl`` / ``teacher_bank`` 来自冻结教师 pooler 或 P0 bank 头，只用于
  样本检索/评测，不是 decoder 条件。

本模块不训练、不更新队列、不修改模型。所有池化都使用有效位，空有效行返回
零向量。``evaluate_sample_interface`` 接受已经编码好的批量特征，便于离线复用
或由 ``dev/probe_sample_interface.py`` 从 checkpoint 采集。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from model.encoder import masked_token_mean


READOUT_NAMES = (
    "content_final",
    "content_head",
    "content_frontend",
    "teacher_raw",
    "teacher_jl",
    "teacher_bank",
    "hybrid_bank",
)
CONTENT_READOUTS = ("content_final", "content_head", "content_frontend")


@dataclass
class SampleFeatures:
    """一次图文编码后的样本级特征；缺失读出为 ``None``。"""

    image: dict[str, torch.Tensor]
    text: dict[str, torch.Tensor]
    meta: dict[str, Any] | None = None


def masked_pool(tokens: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
    """返回 [B,D] masked mean；``valid=None`` 时对全部 token 求均值。"""
    if tokens.ndim != 3:
        raise ValueError(f"tokens 需要 [B,L,D]，实际 {tuple(tokens.shape)}")
    if valid is None:
        return tokens.float().mean(dim=1)
    valid = valid.to(device=tokens.device, dtype=torch.bool)
    if valid.shape != tokens.shape[:2]:
        raise ValueError("valid 形状必须与 tokens 的前两维一致")
    return masked_token_mean(tokens.float(), valid)


def _normalize_rows(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.normalize(x.float(), dim=-1, eps=eps)


def retrieval_metrics(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    center_query: torch.Tensor | None = None,
    center_key: torch.Tensor | None = None,
) -> dict[str, Any]:
    """双向 top-1 与 own−other；query 第 i 行对应 key 第 i 行。

    ``center_*`` 是训练/队列均值，只在评测前扣除；不使用当前 eval batch 均值，
    因而 B=1 或不同候选数不会改变中心化估计。
    """
    if query.ndim != 2 or key.ndim != 2:
        raise ValueError("query/key 必须是 [N,D]")
    if query.size(0) != key.size(0) or query.size(0) < 2:
        raise ValueError("query/key 行数必须相同且至少为 2")
    if query.size(1) != key.size(1):
        raise ValueError(
            f"检索空间维度不一致：{query.size(1)} vs {key.size(1)}；"
            "hybrid 只与同构造的另一模态比较")
    q = query.float()
    k = key.float()
    if center_query is not None:
        q = q - center_query.float().view(1, -1)
    if center_key is not None:
        k = k - center_key.float().view(1, -1)
    q = _normalize_rows(q)
    k = _normalize_rows(k)
    sim = q @ k.t()
    n = q.size(0)
    labels = torch.arange(n, device=q.device)
    i2t_correct = int((sim.argmax(dim=1) == labels).sum())
    t2i_correct = int((sim.argmax(dim=0) == labels).sum())
    diag = sim.diag()
    other = (sim.sum(dim=1) - diag) / max(n - 1, 1)
    return {
        "n": int(n),
        "i2t_top1": i2t_correct / n,
        "t2i_top1": t2i_correct / n,
        "i2t_correct": i2t_correct,
        "t2i_correct": t2i_correct,
        "i2t_own_minus_other": float((diag - other).mean()),
        "i2t_own_cos_mean": float(diag.mean()),
        "i2t_other_cos_mean": float(other.mean()),
        "chance_top1": 1.0 / n,
        "centered": center_query is not None or center_key is not None,
    }


def _linear_head_project(head: torch.nn.Module, teacher: torch.Tensor, modality: str) -> torch.Tensor:
    """复用 SampleContrastiveHead.project；兼容 shared/separate 头。"""
    if head is None:
        raise ValueError("bank head unavailable")
    param = next(head.parameters())
    return head.project(teacher.to(param.dtype), modality).float()


@torch.no_grad()
def encode_content_readouts(
    model: torch.nn.Module,
    image: torch.Tensor,
    text_ids: torch.Tensor,
    *,
    pad_id: int | None = None,
) -> SampleFeatures:
    """运行在线编码器并采集 final/head/frontend 的 masked pool。

    只注册临时 forward hook，不改变 encoder 输出、不调用 decoder。``head`` 与
    ``frontend`` 是诊断读出，不是 Z-only 解码路径的一部分。支持 B=1 与 B>1；
    空有效行由 :func:`masked_pool` 返回零向量。
    """
    cache: dict[tuple[str, str], torch.Tensor] = {}
    handles = []
    encoders = (("image", model.image_online), ("text", model.text_online))

    def hook(modality: str, depth: str):
        def fn(_module, _inputs, output):
            if torch.is_tensor(output):
                cache[modality, depth] = output.detach()
        return fn

    for modality, enc in encoders:
        for depth in ("frontend", "head"):
            module = getattr(enc, depth, None)
            if module is not None:
                handles.append(module.register_forward_hook(hook(modality, depth)))
    autocast_enabled = image.device.type == "cuda"
    with torch.autocast(device_type=image.device.type, dtype=torch.bfloat16,
                        enabled=autocast_enabled):
        try:
            z_i, valid_i = model.image_online(image)
            z_t, valid_t = model.text_online(text_ids, pad_id=pad_id)
        finally:
            for handle in handles:
                handle.remove()

    image_features = {"content_final": masked_pool(z_i, valid_i)}
    text_features = {"content_final": masked_pool(z_t, valid_t)}
    for modality, valid, out in (
        ("image", valid_i, image_features),
        ("text", valid_t, text_features),
    ):
        for depth, name in (("head", "content_head"), ("frontend", "content_frontend")):
            tokens = cache.get((modality, depth))
            if tokens is not None:
                out[name] = masked_pool(tokens, valid)
    return SampleFeatures(image=image_features, text=text_features)


class TeacherPoolerCapture:
    """临时捕获 SigLIP 双塔最终 ``pooler_output``；不改变 encoder 前向。"""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.image: torch.Tensor | None = None
        self.text: torch.Tensor | None = None
        self._handles = []

    def __enter__(self):
        for modality, enc in (("image", self.model.image_online), ("text", self.model.text_online)):
            patch = getattr(enc, "patch_embed", None)
            tower = getattr(patch, "vision" if modality == "image" else "text", None)
            if tower is None:
                continue

            def fn(_module, _inputs, output, _modality=modality):
                pooled = getattr(output, "pooler_output", None)
                if torch.is_tensor(pooled):
                    setattr(self, _modality, pooled.detach())

            self._handles.append(tower.register_forward_hook(fn))
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        return False


@torch.no_grad()
def collect_sample_features(
    model: torch.nn.Module,
    image: torch.Tensor,
    text_ids: torch.Tensor,
    *,
    pad_id: int | None = None,
    content_weight: float = 0.5,
    centers: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> SampleFeatures:
    """一次图文编码并组装全部可用 I_sample 读出。

    ``centers`` 可选地为每个 content 读出提供 ``(image_mean, text_mean)``，
    均值应来自独立 fit split，而不是当前 eval batch。
    """
    with TeacherPoolerCapture(model) as teacher:
        features = encode_content_readouts(model, image, text_ids, pad_id=pad_id)
    cfg = getattr(model, "cfg", None)
    dim = int(getattr(cfg, "dim", features.image["content_final"].size(1)))
    seed = int(getattr(cfg, "teacher_global_token_seed", 20261211))
    if teacher.image is not None and teacher.text is not None:
        features.image["teacher_raw"] = teacher.image.float().cpu()
        features.text["teacher_raw"] = teacher.text.float().cpu()
        gi, gt = build_teacher_jl(model, teacher.image, teacher.text, dim=dim, seed=seed)
        features.image["teacher_jl"], features.text["teacher_jl"] = gi.cpu(), gt.cpu()
        bank = build_teacher_bank(model, teacher.image, teacher.text)
        if bank is not None:
            bi, bt = bank
            features.image["teacher_bank"], features.text["teacher_bank"] = bi.cpu(), bt.cpu()
    features.meta = {"hybrid_content_weight": float(content_weight)}
    for name, pair in (centers or {}).items():
        ci, ct = pair
        features.meta[f"center_{name}_image"] = ci
        features.meta[f"center_{name}_text"] = ct
    for split in (features.image, features.text):
        for name, value in list(split.items()):
            split[name] = value.detach().cpu()
    return features


def cat_sample_features(items: list[SampleFeatures]) -> SampleFeatures:
    """拼接逐批采集的特征；只保留所有批次都存在的读出。"""
    if not items:
        raise ValueError("items 不能为空")
    image_keys = set(items[0].image)
    text_keys = set(items[0].text)
    for item in items[1:]:
        image_keys &= set(item.image)
        text_keys &= set(item.text)
    image = {k: torch.cat([item.image[k] for item in items], dim=0) for k in sorted(image_keys)}
    text = {k: torch.cat([item.text[k] for item in items], dim=0) for k in sorted(text_keys)}
    return SampleFeatures(image=image, text=text, meta=dict(items[0].meta or {}))


def build_teacher_jl(
    model: torch.nn.Module,
    teacher_image: torch.Tensor,
    teacher_text: torch.Tensor,
    *,
    dim: int,
    seed: int = 20261211,
) -> tuple[torch.Tensor, torch.Tensor]:
    """教师 pooler → 固定 JL 投影 → 逐样本 LayerNorm（无仿射参数）。"""
    proj = getattr(model, "teacher_global_proj", None)

    def project(teacher: torch.Tensor, width_seed: int) -> torch.Tensor:
        if proj is not None:
            matrix = proj.detach().float()
        else:
            width = int(teacher.size(1))
            gen = torch.Generator(device="cpu").manual_seed(width_seed)
            q, _ = torch.linalg.qr(torch.randn(width, int(dim), generator=gen, dtype=torch.float64))
            matrix = (q.float().t() * (width / int(dim)) ** 0.5).to(teacher.device)
        return F.layer_norm(teacher.float() @ matrix.t(), (int(dim),))

    # 无共享 R 时按各自教师宽度建 JL；同宽同 seed 与旧探针一致。
    gi = project(teacher_image, int(seed))
    gt = project(teacher_text, int(seed) + (0 if teacher_text.size(1) == teacher_image.size(1) else 1))
    return gi, gt


def build_teacher_bank(
    model: torch.nn.Module,
    teacher_image: torch.Tensor,
    teacher_text: torch.Tensor,
    *,
    center: bool = True,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """用 ckpt 内 P0 头和原始教师队列构造 bank key。

    队列均值按 ``mean(W queue_rows)`` 计算，与训练时的中心化一致；队列不存在
    或为空时不中心化，但仍返回未中心化的头输出。缺少头时返回 ``None``。
    """
    head = getattr(model, "frozen_bank_head", None)
    if head is None:
        return None
    qi = getattr(model, "frozen_bank_queue_image", None)
    qt = getattr(model, "frozen_bank_queue_text", None)
    rows_i = qi.snapshot() if qi is not None and hasattr(qi, "snapshot") else None
    rows_t = qt.snapshot() if qt is not None and hasattr(qt, "snapshot") else None
    # 始终走完整 project：覆盖 shared/separate、linear/MLP 与未来可能的 bias。
    proj_i = _linear_head_project(head, teacher_image, "image")
    proj_t = _linear_head_project(head, teacher_text, "text")
    if center:
        if rows_i is not None and rows_i.numel():
            mu_i = _linear_head_project(head, rows_i, "image").mean(0, keepdim=True)
            proj_i = proj_i - mu_i
        if rows_t is not None and rows_t.numel():
            mu_t = _linear_head_project(head, rows_t, "text").mean(0, keepdim=True)
            proj_t = proj_t - mu_t
    return _normalize_rows(proj_i), _normalize_rows(proj_t)


def build_hybrid_bank(
    bank_image: torch.Tensor,
    bank_text: torch.Tensor,
    content_image: torch.Tensor,
    content_text: torch.Tensor,
    *,
    content_weight: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[normalize(bank); w * normalize(content)]``，只用于样本检索。"""
    w = float(content_weight)
    if w < 0:
        raise ValueError("content_weight 必须非负")
    hi = torch.cat([_normalize_rows(bank_image), w * _normalize_rows(content_image)], dim=-1)
    ht = torch.cat([_normalize_rows(bank_text), w * _normalize_rows(content_text)], dim=-1)
    return hi, ht


def evaluate_sample_features(
    features: SampleFeatures,
    *,
    readouts: tuple[str, ...] | list[str] = READOUT_NAMES,
    include_hybrid: bool = True,
) -> dict[str, Any]:
    """对已采集特征计算所有可用读出的双向检索。

    对 content 与 teacher_jl 使用同一内容中心（可选，由采集器提供）；bank 的
    中心化已在构造时完成，这里默认不再扣 eval-batch 均值。
    """
    report: dict[str, Any] = {"readouts": {}, "boundary": (
        "I_sample is read-only and independent of JEPA/reader/decoder/Flow. "
        "content_head/frontend are pre-Z diagnostics, not decoder inputs.")}
    for name in readouts:
        if name == "hybrid_bank":
            continue
        qi = features.image.get(name)
        qt = features.text.get(name)
        if qi is None or qt is None:
            report["readouts"][name] = {"available": False}
            continue
        center_i = (features.meta or {}).get(f"center_{name}_image")
        center_t = (features.meta or {}).get(f"center_{name}_text")
        try:
            metrics = retrieval_metrics(qi, qt, center_query=center_i, center_key=center_t)
        except ValueError as exc:
            report["readouts"][name] = {"available": False, "reason": str(exc)}
            continue
        report["readouts"][name] = {
            "available": True,
            "dim": int(qi.size(1)),
            **metrics,
        }
    if include_hybrid and "hybrid_bank" in readouts:
        bi, bt = features.image.get("teacher_bank"), features.text.get("teacher_bank")
        ci, ct = features.image.get("content_final"), features.text.get("content_final")
        if bi is None or bt is None or ci is None or ct is None:
            report["readouts"]["hybrid_bank"] = {"available": False}
        else:
            w = float((features.meta or {}).get("hybrid_content_weight", 0.5))
            hi, ht = build_hybrid_bank(bi, bt, ci, ct, content_weight=w)
            try:
                metrics = retrieval_metrics(hi, ht)
            except ValueError as exc:
                report["readouts"]["hybrid_bank"] = {"available": False, "reason": str(exc)}
            else:
                report["readouts"]["hybrid_bank"] = {
                    "available": True,
                    "dim": int(hi.size(1)),
                    "content_weight": w,
                    **metrics,
                }
    return report
