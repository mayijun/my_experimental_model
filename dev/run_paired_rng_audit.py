#!/usr/bin/env python3
"""Run training with non-consuming fingerprints for strict paired-RNG arms.

Set JEPA_PAIR_AUDIT to a JSONL path and invoke exactly like ``python -m
training.train``. The wrapper records one initial model state hash and hashes
batch/mask tensors without drawing random numbers or changing the loss graph.
It is an audit instrument, not a new training objective or checkpoint state.
"""
import hashlib
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import torch

import training.losses as losses
import training.train as train


_HANDLE = None
_SEQUENCE = 0
_COUNTS = {"text": 0, "patches": 0, "blocks": 0, "batches": 0}


def _sha_tensor(value):
    """Hash tensor dtype/shape and raw bytes, moving only a detached copy to CPU."""
    if not torch.is_tensor(value):
        value = torch.as_tensor(value)
    tensor = value.detach().contiguous().cpu()
    digest = hashlib.sha256()
    digest.update(str(tuple(tensor.shape)).encode("ascii"))
    digest.update(str(tensor.dtype).encode("ascii"))
    raw = tensor.reshape(-1).view(torch.uint8)
    digest.update(raw.numpy().tobytes())
    return digest.hexdigest()


def _emit(record):
    global _SEQUENCE
    if _HANDLE is None:
        return
    record = {"seq": _SEQUENCE, **record}
    _SEQUENCE += 1
    _HANDLE.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    _HANDLE.flush()


def _hash_state_dict(state):
    digest = hashlib.sha256()
    tensors = 0
    for name in sorted(state):
        value = state[name]
        if not torch.is_tensor(value):
            continue
        digest.update(name.encode("utf-8"))
        digest.update(_sha_tensor(value).encode("ascii"))
        tensors += 1
    return digest.hexdigest(), tensors


def _rng_state_hash():
    digest = hashlib.sha256()
    digest.update(repr(random.getstate()).encode("ascii"))
    digest.update(repr(np.random.get_state()[1].tolist()).encode("ascii"))
    digest.update(_sha_tensor(torch.get_rng_state()).encode("ascii"))
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            digest.update(str(index).encode("ascii"))
            digest.update(_sha_tensor(torch.cuda.get_rng_state(index)).encode("ascii"))
    return digest.hexdigest()


def _install_optimizer_hook():
    original = train.make_optimizer

    def audited_make_optimizer(model, lr, optim):
        if _COUNTS["batches"] == 0:
            state_hash, tensors = _hash_state_dict(model.state_dict())
            _emit({"event": "initial_state", "model_sha256": state_hash,
                   "tensor_count": tensors})
        return original(model, lr, optim)

    train.make_optimizer = audited_make_optimizer


def _install_batch_hook():
    def audited_factory(original):
        def make_audited(*args, **kwargs):
            batch_fn = original(*args, **kwargs)

            def audited_batch_fn():
                img, txt = batch_fn()
                index = _COUNTS["batches"]
                _COUNTS["batches"] += 1
                _emit({
                    "event": "batch", "index": index,
                    "rng_before_forward_sha256": _rng_state_hash(),
                    "img_sha256": _sha_tensor(img),
                    "txt_sha256": _sha_tensor(txt),
                    "img_shape": list(img.shape), "txt_shape": list(txt.shape),
                })
                return img, txt

            return audited_batch_fn
        return make_audited

    train.real_batch_fn = audited_factory(train.real_batch_fn)
    train.synthetic_batch_fn = audited_factory(train.synthetic_batch_fn)


def _install_mask_hooks():
    original_text = losses.mask_text
    original_patches = losses.mask_patches
    original_blocks = losses.block_mask_patches

    def audited_text(ids, mask_id, ratio, device, pad_id=None):
        out = original_text(ids, mask_id, ratio, device, pad_id=pad_id)
        index = _COUNTS["text"]
        _COUNTS["text"] += 1
        _emit({
            "event": "text_mask", "index": index,
            "input_sha256": _sha_tensor(ids),
            "output_sha256": _sha_tensor(out),
            "shape": list(ids.shape), "ratio": float(ratio),
            "pad_id": None if pad_id is None else int(pad_id),
            "mask_id": int(mask_id),
        })
        return out

    def audited_patches(batch, n_patches, ratio, device):
        out = original_patches(batch, n_patches, ratio, device)
        index = _COUNTS["patches"]
        _COUNTS["patches"] += 1
        _emit({
            "event": "patch_mask", "index": index,
            "output_sha256": _sha_tensor(out),
            "batch": int(batch), "n_patches": int(n_patches),
            "ratio": float(ratio),
        })
        return out

    def audited_blocks(batch, n_patches, ratio, device, num_blocks=4):
        out = original_blocks(batch, n_patches, ratio, device, num_blocks=num_blocks)
        index = _COUNTS["blocks"]
        _COUNTS["blocks"] += 1
        _emit({
            "event": "block_mask", "index": index,
            "output_sha256": _sha_tensor(out),
            "batch": int(batch), "n_patches": int(n_patches),
            "ratio": float(ratio), "num_blocks": int(num_blocks),
        })
        return out

    losses.mask_text = audited_text
    losses.mask_patches = audited_patches
    losses.block_mask_patches = audited_blocks


def main():
    global _HANDLE
    audit_path = os.environ.get("JEPA_PAIR_AUDIT")
    if not audit_path:
        raise SystemExit("JEPA_PAIR_AUDIT must point to a JSONL output path")
    path = Path(audit_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _HANDLE = path.open("w", encoding="utf-8")
    _emit({"event": "argv", "argv": sys.argv})
    _install_optimizer_hook()
    _install_batch_hook()
    _install_mask_hooks()
    try:
        train.main()
    finally:
        _emit({"event": "finished", "counts": dict(_COUNTS)})
        _HANDLE.close()


if __name__ == "__main__":
    main()
