"""Reader-only counterfactual helpers shared by diagnostic probes."""

import math
from contextlib import contextmanager

import torch


@contextmanager
def scale_reader_query_residual(reader, scale=1.0):
    """Scale the *residual query* in ``x = q + norm1(h)``.

    For ``scale=g``, norm1's output is augmented by ``(g-1)q`` so the reader
    computes ``x_g = gq + norm1(h)``, followed by the unchanged MLP, source
    empty-row gating and q_valid masking.  Q/K/V projection and attention are
    untouched; in particular ``g=0`` does **not** zero Q inside SDPA.

    If the optional C66 q adapter is present, capture its output rather than
    the reader's original input.  ``g=1`` is a no-op without hooks.  This is
    an eval/probe intervention, not a training configuration or proposed
    default architecture.
    """
    if not math.isfinite(float(scale)):
        raise ValueError("query residual scale 必须为有限数")
    if float(scale) == 1.0:
        yield reader
        return

    state = {}

    def capture_input_q(_module, args, kwargs):
        if args:
            state["q"] = args[0]
        elif "q" in kwargs:
            state["q"] = kwargs["q"]
        else:
            raise RuntimeError("reader forward 缺少 q 参数")

    def capture_adapter_q(_module, _inputs, output):
        state["q"] = output

    def scale_norm1_output(_module, _inputs, output):
        if "q" not in state:
            raise RuntimeError("norm1 执行前未捕获 reader query")
        q = state["q"]
        return output + (float(scale) - 1.0) * q.to(output.dtype)

    handles = [
        reader.register_forward_pre_hook(capture_input_q, with_kwargs=True),
        reader.norm1.register_forward_hook(scale_norm1_output),
    ]
    adapter = getattr(reader, "q_adapter", None)
    if adapter is not None:
        handles.append(adapter.register_forward_hook(capture_adapter_q))
    try:
        yield reader
    finally:
        for handle in handles:
            handle.remove()


def transform_attention_target_positions(h, target_valid, mode, shift=1):
    """Transform ``_attend`` output only at per-row target query positions.

    h: [B,L,d]; target_valid: [B,L].  ``mean`` replaces each target row by the
    mean of that row's target positions.  ``shift`` cyclically permutes target
    rows in their original physical-position order.  Other positions and batch
    rows are untouched.  Empty target rows are left unchanged.
    """
    if mode not in ("none", "mean", "shift"):
        raise ValueError(f"unsupported attention position mode: {mode}")
    if mode == "none":
        return h
    if h.ndim != 3 or target_valid.shape != h.shape[:2]:
        raise ValueError("expected h[B,L,d] and target_valid[B,L]")
    if not target_valid.any():
        return h
    out = h.clone()
    for b in range(h.size(0)):
        positions = target_valid[b].nonzero(as_tuple=False).flatten()
        if positions.numel() == 0:
            continue
        rows = h[b, positions]
        if mode == "mean":
            replacement = rows.mean(dim=0, keepdim=True).expand_as(rows)
        else:
            if positions.numel() < 2:
                continue
            amount = int(shift) % positions.numel()
            replacement = torch.roll(rows, shifts=amount, dims=0)
        out[b, positions] = replacement.to(out.dtype)
    return out


@contextmanager
def attention_target_position_transform(reader, target_valid, mode, shift=1):
    """Patch ``_attend`` output for a read-only evaluation counterfactual."""
    if mode == "none":
        yield reader
        return
    original_attend = reader._attend

    def transformed_attend(*args, **kwargs):
        h = original_attend(*args, **kwargs)
        return transform_attention_target_positions(
            h, target_valid, mode=mode, shift=shift)

    reader._attend = transformed_attend
    try:
        yield reader
    finally:
        reader._attend = original_attend
