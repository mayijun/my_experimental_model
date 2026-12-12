"""Fixed eval-set loader shared by read-only probes.

The streaming iterator is not guaranteed to return the same sample order across
processes.  Probes that compare small-n top-1 numbers should consume an exported
``eval_fixed_*.pt`` (see ``dev/export_eval_set.py``) so every run sees identical
images, ids and captions.
"""

from __future__ import annotations

import torch


def load_fixed_eval(path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    images = blob["images"]
    text_ids = blob["text_ids"]
    captions = list(blob.get("captions") or [])
    meta = dict(blob.get("meta") or {})
    return images, text_ids, captions, meta


def fixed_eval_iter(path, device=None):
    images, text_ids, _captions, _meta = load_fixed_eval(path)
    for i in range(int(images.size(0))):
        d = images[i].float() / 255.0
        ids = text_ids[i].long()
        if device is not None:
            d = d.to(device)
            ids = ids.to(device)
        yield d, ids
