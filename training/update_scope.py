"""C193: per-optimizer-step parameter and EMA update masks.

The normal paired batch and full loss graph are unchanged.  After backward,
parameters outside the active scope get ``grad=None`` so optimizers that skip
``None`` gradients also skip momentum and decoupled weight decay.  No
``requires_grad`` or optimizer param-group ordering is changed.
"""
from __future__ import annotations

import torch

SCOPES = ("text", "image", "joint")


def parse_pattern(pattern: str) -> tuple[str, ...]:
    items = tuple(x.strip() for x in str(pattern).split(",") if x.strip())
    if not items or any(x not in SCOPES for x in items):
        raise ValueError("modality_update_pattern 只能包含 text,image,joint")
    return items


def parse_schedule(schedule: str) -> tuple[tuple[str, int], ...]:
    phases = []
    for item in str(schedule).split(","):
        item = item.strip()
        if not item:
            continue
        scope, sep, count = item.partition(":")
        if scope not in SCOPES or not sep:
            raise ValueError("schedule 形如 text:100,image:100,joint:300")
        duration = int(count)
        if duration <= 0:
            raise ValueError("阶段步数必须为正整数")
        phases.append((scope, duration))
    if not phases:
        raise ValueError("schedule 不能为空")
    return tuple(phases)


def resolve_update_scope(cfg, step: int) -> str:
    mode = str(getattr(cfg, "modality_update_mode", "all"))
    if mode == "all":
        return "joint"
    if mode in ("text", "image"):
        return mode
    if mode == "cycle":
        pattern = parse_pattern(getattr(cfg, "modality_update_pattern", ""))
        return pattern[(int(step) - 1) % len(pattern)]
    if mode == "phases":
        elapsed = max(0, int(step) - 1)
        phases = parse_schedule(getattr(cfg, "modality_update_schedule", ""))
        for scope, duration in phases:
            if elapsed < duration:
                return scope
            elapsed -= duration
        # Longer training after the final named phase stays joint rather than
        # silently restarting the single-modality curriculum.
        return phases[-1][0]
    raise ValueError(f"unknown modality_update_mode: {mode}")


def _module_param_ids(module) -> set[int]:
    return ({id(p) for p in module.parameters()}
            if module is not None else set())


def modality_param_ids(raw, scope: str) -> set[int] | None:
    """Return parameter IDs for one query/encoder/decoder side.

    Shared online-core parameters are excluded from both modality sets.  When
    ``share_trunk=False`` they naturally belong to their respective encoder.
    Reader parameters follow their *query* modality even though their source
    keys/values may come from the other modality.  Modality-specific auxiliary
    heads (native-pool projections, stat predictors and image-flow adapters)
    follow the same ownership rule; otherwise enabling an auxiliary loss would
    silently turn its trainable parameters into joint-only parameters.
    """
    if scope == "joint":
        return None
    if scope not in ("text", "image"):
        raise ValueError(f"unknown update scope: {scope}")

    shared_ids = _module_param_ids(getattr(raw, "shared_online", None))
    text_ids = {id(p) for p in raw.text_online.parameters()
                if id(p) not in shared_ids}
    image_ids = {id(p) for p in raw.image_online.parameters()
                 if id(p) not in shared_ids}
    text_ids |= _module_param_ids(raw.text_decoder)
    image_ids |= _module_param_ids(raw.image_decoder)
    text_ids |= _module_param_ids(raw.txt_from_img)
    image_ids |= _module_param_ids(raw.img_from_txt)
    text_ids |= _module_param_ids(getattr(raw, "native_pool_text", None))
    image_ids |= _module_param_ids(getattr(raw, "native_pool_image", None))
    image_ids |= _module_param_ids(getattr(raw, "image_flow", None))
    # P1 样本级对比头：按投影头所属模态归类；队列 buffer 不是参数。
    sample_head = getattr(raw, "sample_contrast", None)
    if sample_head is not None:
        text_ids |= _module_param_ids(getattr(sample_head, "text_proj", None))
        image_ids |= _module_param_ids(getattr(sample_head, "image_proj", None))
    predictors = getattr(raw, "stat_predictors", None)
    if predictors is not None:
        if "text" in predictors:
            text_ids |= _module_param_ids(predictors["text"])
        if "image" in predictors:
            image_ids |= _module_param_ids(predictors["image"])
    return text_ids if scope == "text" else image_ids


def shared_param_ids(raw) -> set[int]:
    """Parameters that remain joint-only in single-modality phases."""
    ids = set()
    for name in ("shared_online", "predictor", "psi_layer", "velocity",
                 "sample_pool"):
        ids |= _module_param_ids(getattr(raw, name, None))
    sample_head = getattr(raw, "sample_contrast", None)
    if sample_head is not None:
        # shared_proj 被两个模态共同调用，不能归给任一单侧；独立 image/text
        # 投影头已在 modality_param_ids 中分别归类。
        ids |= _module_param_ids(getattr(sample_head, "shared_proj", None))
    return ids


def validate_param_partition(raw, params) -> None:
    """Fail closed when a trainable parameter has no explicit scope owner.

    Target encoders, anchors and frozen frontends are normally absent from
    ``params``.  Shared modules are valid only in joint phases; anything else
    indicates a newly added auxiliary module that must be classified rather
    than accidentally frozen until the joint phase.
    """
    params = list(params)
    if not params:
        raise ValueError("cannot validate an empty trainable parameter list")
    text_ids = modality_param_ids(raw, "text")
    image_ids = modality_param_ids(raw, "image")
    shared_ids = shared_param_ids(raw)
    overlap = (text_ids & image_ids) | (text_ids & shared_ids) | (image_ids & shared_ids)
    known = text_ids | image_ids | shared_ids
    missing = [p for p in params if id(p) not in known]
    if overlap:
        raise ValueError(
            "modality update ownership overlap: "
            f"{sum(id(p) in overlap for p in params)} trainable tensors")
    if missing:
        shapes = [tuple(p.shape) for p in missing[:8]]
        raise ValueError(
            f"C193 有 {len(missing)} 个可训练参数未分配 text/image/shared scope，"
            f"shapes={shapes}；请在 update_scope.py 显式归类")


def activate_update_scope(raw, scope: str, params):
    """Keep only active gradients; return parameters eligible for clipping.

    ``None`` gradients are intentional: AdamW skips such parameters entirely,
    including weight decay.  Parameters that never required grad are ignored.
    """
    params = list(params)
    active_ids = modality_param_ids(raw, scope)
    active = []
    for p in params:
        if active_ids is None or id(p) in active_ids:
            active.append(p)
        else:
            p.grad = None
    if not active:
        raise RuntimeError(f"update scope {scope} has no trainable parameters")
    return active


def validate_distributed_scope(cfg, world_size: int) -> None:
    """Reject an unverified DDP mask instead of silently reducing inactive grads.

    Current masking happens after backward.  DDP may already have all-reduced
    gradients before they are cleared, so per-rank post-backward masking is not
    equivalent to a pre-reduction coordinate mask.
    """
    if int(world_size) > 1 and str(getattr(cfg, "modality_update_mode", "all")) != "all":
        raise ValueError(
            "C193 text/image/cycle/phases 当前仅支持单 rank；DDP 需先实现并验证"
            "梯度归约前的 update mask。请使用 all 或 world_size=1")


def scope_stats(scope: str, active_params, all_params) -> dict[str, float]:
    active_ids = {id(p) for p in active_params}
    return {
        "update_scope_text": float(scope == "text"),
        "update_scope_image": float(scope == "image"),
        "update_scope_joint": float(scope == "joint"),
        "update_active_tensors": float(sum(id(p) in active_ids for p in all_params)),
        "update_active_elements": float(sum(p.numel() for p in active_params)),
    }


@torch.no_grad()
def ema_scope_enabled(scope: str, modality: str) -> bool:
    return scope == "joint" or scope == modality
