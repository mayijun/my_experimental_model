"""Versioned, inference-only teacher-bank retrieval artifact.

The artifact stores the linear teacher projection and the two *projected*
modality centers.  It deliberately does not store optimizer state, EMA/M-bar
state, student weights, or the FIFO queue.  At inference the caller supplies
frozen SigLIP ``pooler_output`` vectors; this module never runs the student
JEPA/decoder and never supplies content to reader or decoder paths.

Schema ``jepa.teacher_bank/v1`` supports the no-bias linear bank head used by
P0/C200.  MLP heads and unexpected bias/parameter keys are rejected instead
of silently changing the retrieval function.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


FORMAT = "jepa.teacher_bank"
VERSION = 1
LINEAR_PREFIX = "frozen_bank_head."


class TeacherBankFormatError(ValueError):
    """Raised when an artifact or source checkpoint does not match v1."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_float_matrix(value: Any, name: str) -> torch.Tensor:
    if not torch.is_tensor(value) or value.ndim != 2:
        raise TeacherBankFormatError(f"{name} 必须是二维 tensor")
    out = value.detach().cpu().float()
    if out.size(0) < 1 or out.size(1) < 1:
        raise TeacherBankFormatError(f"{name} 不能为空: {tuple(out.shape)}")
    if not bool(torch.isfinite(out).all()):
        raise TeacherBankFormatError(f"{name} 含 NaN/Inf")
    return out.contiguous()


def _as_center(value: Any, dim: int, name: str) -> torch.Tensor:
    if not torch.is_tensor(value) or value.ndim != 1 or value.numel() != dim:
        raise TeacherBankFormatError(f"{name} 必须是 [{dim}] 向量")
    out = value.detach().cpu().float().contiguous()
    if not bool(torch.isfinite(out).all()):
        raise TeacherBankFormatError(f"{name} 含 NaN/Inf")
    return out


def _queue_snapshot(state: dict[str, Any], modality: str) -> torch.Tensor:
    prefix = f"frozen_bank_queue_{modality}"
    rows = state.get(f"{prefix}.rows")
    size_t = state.get(f"{prefix}.size")
    if not torch.is_tensor(rows) or rows.ndim != 2:
        raise TeacherBankFormatError(f"缺少 {prefix}.rows")
    if not torch.is_tensor(size_t) or size_t.numel() != 1:
        raise TeacherBankFormatError(f"缺少 {prefix}.size")
    size = int(size_t.item())
    if size < 0 or size > int(rows.size(0)):
        raise TeacherBankFormatError(f"{prefix}.size={size} 超出队列容量 {rows.size(0)}")
    if size == 0:
        return rows.new_zeros((0, rows.size(1)))
    if size < int(rows.size(0)):
        # Before the ring is full, valid rows occupy rows[:size].
        return rows[:size]
    return rows


def _selected_tokenizer_meta(meta: dict[str, Any] | None) -> dict[str, Any]:
    meta = dict(meta or {})
    # Character tokenizers may carry the complete itos list; a retrieval artifact
    # only needs tokenizer identity and special-id protocol.
    keys = ("type", "model", "mask_id", "pad_id", "bos_id", "eos_id")
    return {key: meta[key] for key in keys if key in meta}


class TeacherBank:
    """Callable projection/center/normalize bundle for raw teacher poolers."""

    def __init__(
        self,
        image_weight: torch.Tensor,
        text_weight: torch.Tensor,
        image_center: torch.Tensor,
        text_center: torch.Tensor,
        metadata: dict[str, Any] | None = None,
    ):
        self.image_weight = _as_float_matrix(image_weight, "image_weight")
        self.text_weight = _as_float_matrix(text_weight, "text_weight")
        dim_i = int(self.image_weight.size(0))
        dim_t = int(self.text_weight.size(0))
        if dim_i != dim_t:
            raise TeacherBankFormatError(
                f"图文输出维度不同: {dim_i} vs {dim_t}，无法组成共同检索空间")
        self.output_dim = dim_i
        self.teacher_dim_image = int(self.image_weight.size(1))
        self.teacher_dim_text = int(self.text_weight.size(1))
        self.image_center = _as_center(image_center, dim_i, "image_center")
        self.text_center = _as_center(text_center, dim_t, "text_center")
        self.metadata = dict(metadata or {})

    @property
    def dim(self) -> int:
        return self.output_dim

    def to(self, device: str | torch.device) -> "TeacherBank":
        self.image_weight = self.image_weight.to(device)
        self.text_weight = self.text_weight.to(device)
        self.image_center = self.image_center.to(device)
        self.text_center = self.text_center.to(device)
        return self

    def encode(
        self,
        teacher: torch.Tensor,
        modality: str,
        *,
        normalize: bool = True,
    ) -> torch.Tensor:
        """Map raw frozen-teacher pooler rows ``[B,D]`` to bank coordinates."""
        if modality == "image":
            weight, center, expected = (
                self.image_weight, self.image_center, self.teacher_dim_image)
        elif modality == "text":
            weight, center, expected = (
                self.text_weight, self.text_center, self.teacher_dim_text)
        else:
            raise ValueError("modality 只支持 image|text")
        if not torch.is_tensor(teacher) or teacher.ndim != 2:
            raise ValueError("teacher 必须是 [B,D] tensor")
        if int(teacher.size(1)) != expected:
            raise ValueError(
                f"{modality} teacher 维度应为 {expected}，实际 {int(teacher.size(1))}")
        if not bool(torch.isfinite(teacher).all()):
            raise ValueError(f"{modality} teacher 含 NaN/Inf")
        weight = weight.to(device=teacher.device, dtype=torch.float32)
        center = center.to(device=teacher.device, dtype=torch.float32)
        z = F.linear(teacher.float(), weight) - center.view(1, -1)
        return F.normalize(z, dim=-1, eps=1e-6) if normalize else z

    def encode_pair(
        self,
        teacher_image: torch.Tensor,
        teacher_text: torch.Tensor,
        *,
        normalize: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.encode(teacher_image, "image", normalize=normalize),
            self.encode(teacher_text, "text", normalize=normalize),
        )

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {
            "image_weight": self.image_weight.detach().cpu(),
            "text_weight": self.text_weight.detach().cpu(),
            "image_center": self.image_center.detach().cpu(),
            "text_center": self.text_center.detach().cpu(),
        }

    def save(self, path: str | os.PathLike, *, overwrite: bool = False) -> Path:
        path = Path(path)
        if path.exists() and not overwrite:
            raise FileExistsError(f"制品已存在（使用 overwrite=True 显式覆盖）: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": FORMAT,
            "version": VERSION,
            "metadata_json": json.dumps(self.metadata, ensure_ascii=False, sort_keys=True),
            **self.state_dict(),
        }
        tmp = path.with_name(path.name + ".tmp")
        try:
            torch.save(payload, tmp)
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
        sidecar = path.with_suffix(".json") if path.suffix == ".pt" else Path(str(path) + ".json")
        sidecar_payload = {
            "format": FORMAT,
            "version": VERSION,
            "artifact": path.name,
            "artifact_sha256": _sha256_file(path),
            "tensor_shapes": {k: list(v.shape) for k, v in self.state_dict().items()},
            "metadata": self.metadata,
        }
        sidecar_tmp = sidecar.with_name(sidecar.name + ".tmp")
        sidecar_tmp.write_text(
            json.dumps(sidecar_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        os.replace(sidecar_tmp, sidecar)
        return path

    @classmethod
    def load(cls, path: str | os.PathLike, *, map_location="cpu") -> "TeacherBank":
        blob = torch.load(path, map_location=map_location, weights_only=True)
        if not isinstance(blob, dict):
            raise TeacherBankFormatError("制品根对象必须是 dict")
        if blob.get("format") != FORMAT:
            raise TeacherBankFormatError(f"不支持的 format: {blob.get('format')!r}")
        if int(blob.get("version", -1)) != VERSION:
            raise TeacherBankFormatError(f"不支持的 version: {blob.get('version')!r}")
        try:
            metadata = json.loads(blob.get("metadata_json", "{}"))
        except (TypeError, json.JSONDecodeError) as exc:
            raise TeacherBankFormatError("metadata_json 不是合法 JSON") from exc
        if not isinstance(metadata, dict):
            raise TeacherBankFormatError("metadata 必须是 JSON object")
        return cls(
            blob["image_weight"], blob["text_weight"],
            blob["image_center"], blob["text_center"], metadata)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | os.PathLike | dict[str, Any],
        *,
        source_path: str | os.PathLike | None = None,
        source_sha256: str | None = None,
    ) -> "TeacherBank":
        """Extract a v1 bank from a full training checkpoint on CPU.

        ``checkpoint`` may be a path or an already loaded blob.  Only model
        tensors and small cfg/tokenizer fields are read by the caller; when a
        path is supplied, mmap avoids materialising optimizer tensors where
        supported by the installed PyTorch.
        """
        if isinstance(checkpoint, dict):
            blob = checkpoint
            origin = Path(source_path) if source_path is not None else None
        else:
            origin = Path(checkpoint)
            try:
                blob = torch.load(
                    origin, map_location="cpu", weights_only=False, mmap=True)
            except TypeError:
                blob = torch.load(origin, map_location="cpu", weights_only=False)
        state = blob.get("model")
        raw_cfg = blob.get("cfg") or {}
        if not isinstance(state, dict):
            raise TeacherBankFormatError("checkpoint 缺少 model state dict")
        cfg = raw_cfg.__dict__ if hasattr(raw_cfg, "__dict__") else dict(raw_cfg)
        if str(cfg.get("frozen_bank_head_kind", "linear")) != "linear":
            raise TeacherBankFormatError("v1 只支持 frozen_bank_head_kind=linear（无 bias）")
        shared = bool(cfg.get("frozen_bank_shared", True))
        if shared:
            weight_keys = {
                "image": LINEAR_PREFIX + "shared_proj.net.weight",
                "text": LINEAR_PREFIX + "shared_proj.net.weight",
            }
        else:
            weight_keys = {
                "image": LINEAR_PREFIX + "image_proj.net.weight",
                "text": LINEAR_PREFIX + "text_proj.net.weight",
            }
        expected_keys = set(weight_keys.values())
        for modality, key in weight_keys.items():
            if key not in state:
                raise TeacherBankFormatError(f"缺少线性 bank 权重 {key}")
        unexpected = [
            k for k in state
            if k.startswith(LINEAR_PREFIX) and k not in expected_keys]
        if unexpected:
            raise TeacherBankFormatError(
                "v1 只接受约定的无 bias 线性头；发现额外/不兼容参数: "
                + ", ".join(sorted(unexpected)[:8]))
        weights = {m: _as_float_matrix(state[k], k) for m, k in weight_keys.items()}
        if weights["image"].size(0) != weights["text"].size(0):
            raise TeacherBankFormatError("图文 bank 输出维度不一致")

        center_enabled = bool(cfg.get("frozen_bank_center", True))
        centers = {}
        queue_sizes = {}
        for modality in ("image", "text"):
            queue = _queue_snapshot(state, modality)
            queue_sizes[modality] = int(queue.size(0))
            if center_enabled:
                if queue.size(0) == 0:
                    raise TeacherBankFormatError(
                        f"{modality} 队列为空，无法导出已启用的投影中心；"
                        "请先产生足够训练行或显式使用未中心化制品")
                with torch.no_grad():
                    projected = queue.float() @ weights[modality].t()
                    centers[modality] = projected.mean(dim=0)
            else:
                centers[modality] = torch.zeros(weights[modality].size(0))

        tokenizer_meta = _selected_tokenizer_meta(blob.get("tokenizer_meta"))
        if tokenizer_meta.get("type") == "siglip_text" and "pad_id" not in tokenizer_meta:
            # SigLIPTokenizer uses the HF pad id when present, otherwise its
            # explicit fallback 0.  Historical ckpt metadata omitted this field.
            tokenizer_meta["pad_id"] = 0
        if tokenizer_meta.get("type") == "siglip_text":
            tokenizer_meta.setdefault("mask_id", 4)
        metadata = {
            "schema": f"{FORMAT}/v{VERSION}",
            "scope": "I_sample retrieval only; not JEPA/reader/decoder/Flow/M-bar",
            "teacher": {
                "image_frontend": cfg.get("image_frontend"),
                "text_frontend": cfg.get("text_frontend"),
                "image_model": cfg.get("siglip2_model"),
                "text_model": cfg.get("siglip2_text_model"),
                "pooler": "pooler_output",
                "image_dim": int(weights["image"].size(1)),
                "text_dim": int(weights["text"].size(1)),
            },
            "projection": {
                "kind": "linear_no_bias",
                "shared": shared,
                "output_dim": int(weights["image"].size(0)),
                "center": center_enabled,
                "normalize": "L2 eps=1e-6 after optional center subtraction",
                "compute_dtype": "float32",
            },
            "training_center": {
                "queue_rows_used": queue_sizes,
                "note": "centers are projected queue means; queue rows are not stored",
            },
            "preprocessing": {
                "image_size": cfg.get("image_size"),
                "image_channels": cfg.get("image_channels"),
                "image_input": "RGB resized to image_size, float [0,1]; no extra eval augmentation",
                "text_max_len": cfg.get("text_max_len"),
                "tokenizer": tokenizer_meta,
                "pad_id": tokenizer_meta.get("pad_id"),
                "mask_id": tokenizer_meta.get("mask_id"),
            },
            "source": {
                "checkpoint": origin.name if origin is not None else None,
                "step": blob.get("step"),
                "vocab_size": blob.get("vocab_size"),
                "sha256": source_sha256,
            },
            "boundary": (
                "Teacher-dependent sample retrieval; not evidence that the student "
                "content Z is aligned and not a cross-domain guarantee."),
        }
        return cls(
            weights["image"], weights["text"],
            centers["image"], centers["text"], metadata)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    export = sub.add_parser("export", help="从完整 ckpt 导出小制品")
    export.add_argument("checkpoint")
    export.add_argument("output")
    export.add_argument("--force", action="store_true")
    export.add_argument("--no-source-sha256", action="store_true",
                        help="不计算 1.7GB 级源 ckpt 的 SHA-256")

    verify = sub.add_parser("verify", help="安全加载并校验制品")
    verify.add_argument("artifact")

    inspect = sub.add_parser("inspect", help="打印制品 JSON 元数据")
    inspect.add_argument("artifact")
    args = parser.parse_args(argv)

    if args.command == "export":
        source = Path(args.checkpoint)
        source_hash = None
        if not args.no_source_sha256:
            source_hash = _sha256_file(source)
        bank = TeacherBank.from_checkpoint(source, source_sha256=source_hash)
        path = bank.save(args.output, overwrite=args.force)
        print(json.dumps({
            "artifact": str(path), "dim": bank.dim,
            "teacher_dims": [bank.teacher_dim_image, bank.teacher_dim_text],
            "metadata": bank.metadata,
        }, ensure_ascii=False, indent=2))
    elif args.command == "verify":
        bank = TeacherBank.load(args.artifact)
        print(json.dumps({
            "ok": True, "dim": bank.dim,
            "teacher_dims": [bank.teacher_dim_image, bank.teacher_dim_text],
            "center_norms": [float(bank.image_center.norm()),
                             float(bank.text_center.norm())],
        }, ensure_ascii=False, indent=2))
    else:
        bank = TeacherBank.load(args.artifact)
        print(json.dumps(bank.metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
