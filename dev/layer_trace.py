"""Opt-in forward RMS trace for encoder blocks (generic checkpoint/model runtime).

Not imported by production. Install with ``install_layer_trace(model, path, steps)``;
hooks only detach scalar statistics and never modify outputs. Intended for short
remote diagnostics where a specific optimizer step must be localized.
"""
import json
from pathlib import Path

import torch


def install_layer_trace(model, path, steps):
    raw = model.module if hasattr(model, "module") else model
    wanted = {int(s) for s in steps}
    records = []
    handles = []

    def make_hook(name):
        def hook(_module, _inputs, output):
            if not records or records[-1].get("step") not in wanted:
                return
            tensor = output[0] if isinstance(output, tuple) else output
            if not hasattr(tensor, "detach") or tensor.ndim != 3:
                return
            with torch.no_grad():
                x = tensor.detach().float()
                rms = float(x.square().mean().sqrt())
                absmax = float(x.abs().max())
            calls = records[-1].setdefault("layers", {}).setdefault(name, [])
            calls.append({"call": len(calls), "rms": rms, "absmax": absmax})
        return hook

    for modality in ("image_online", "text_online"):
        enc = getattr(raw, modality, None)
        if enc is None:
            continue
        for part in ("frontend", "core"):
            backbone = getattr(enc, part, None)
            blocks = getattr(backbone, "blocks", None)
            if blocks is None:
                continue
            for i, block in enumerate(blocks):
                name = f"{modality}.{part}.blocks.{i}"
                handles.append(block.register_forward_hook(make_hook(name)))

    class Trace:
        def begin_step(self, step):
            if int(step) in wanted:
                records.append({"step": int(step), "layers": {}})

        def end_step(self, step):
            if records and records[-1].get("step") == int(step):
                with Path(path).open("a", encoding="utf-8") as f:
                    f.write(json.dumps(records[-1], ensure_ascii=False) + "\n")

        def close(self):
            for h in handles:
                h.remove()

    return Trace()
