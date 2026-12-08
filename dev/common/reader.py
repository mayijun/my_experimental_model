"""Reader-only counterfactual helpers shared by diagnostic probes."""

import math
from contextlib import contextmanager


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
