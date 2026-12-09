"""C127: rank-local exact-row FIFO for detached sequence means.

The bank stores previous optimizer-step rows only.  Current-step microbatch
rows remain in ``_pooled_mean_pr_rows`` and are committed by the training loop
after ``optimizer.step()``.  This avoids duplicate rows in the prefix loss and
makes resume semantics explicit.  No cross-rank reduction is performed.

Rows are stored as detached CPU tensors, one row per valid sequence mean.  A
single optimizer step may append several rows (B>1 or several microbatches);
all rows from that step carry the same integer update-step timestamp.
"""
from __future__ import annotations

import torch


def trailing_history(blocks, limit, *, device=None):
    """Return at most the newest ``limit`` rows from a list of row blocks.

    Blocks already on ``device`` are never moved.  Only a block that actually
    has to be split is concatenated, and the concatenation stays on the chosen
    device (by default the first block's device).
    """
    if limit <= 0 or not blocks:
        return []
    total = sum(int(x.size(0)) for x in blocks)
    if total <= limit:
        return list(blocks)
    target_device = device if device is not None else blocks[0].device
    rows = torch.cat([x.detach().float().to(target_device) for x in blocks], dim=0)
    return [rows[-int(limit):]]


class SequenceMeanFIFO:
    def __init__(self, capacity: int = 0, max_age_steps: int = 0, row_dim: int = 0):
        self.capacity = int(capacity)
        # max_age_steps=0 means no additional age limit beyond capacity.
        self.max_age_steps = int(max_age_steps)
        self.row_dim = int(row_dim)
        if self.capacity < 0 or self.max_age_steps < 0 or self.row_dim < 0:
            raise ValueError("sequence mean FIFO capacity/max_age/row_dim must be >= 0")
        self.rows = {"image": [], "text": []}
        self.steps = {"image": [], "text": []}
        self.last_oldest_age = {"image": None, "text": None}
        self.last_read_oldest_age = {"image": None, "text": None}
        self.last_age_evicted = {"image": 0, "text": 0}
        self.last_capacity_evicted = {"image": 0, "text": 0}
        self.last_invalid_rows = {"image": 0, "text": 0}

    @property
    def enabled(self) -> bool:
        return self.capacity > 0

    def _check_modality(self, modality: str) -> None:
        if modality not in self.rows:
            raise KeyError(f"unknown sequence-mean modality: {modality}")

    def _trim_to_capacity(self, modality: str) -> int:
        """Drop oldest rows; return the number actually removed."""
        excess = len(self.rows[modality]) - self.capacity
        if excess <= 0:
            return 0
        del self.rows[modality][:excess]
        del self.steps[modality][:excess]
        return excess

    def fresh_rows(self, modality: str, current_step: int, *, mutate=True):
        """Return age-fresh history; training may evict, evaluation may not.

        ``mutate=False`` returns a filtered list without changing persistent
        state or diagnostics.  Evaluation/forward-only callers therefore cannot
        age-evict the training bank.
        """
        self._check_modality(modality)
        if not self.enabled:
            return []
        current_step = None if current_step is None else int(current_step)
        kept = [(row, int(step)) for row, step in zip(
            self.rows[modality], self.steps[modality])
            if current_step is None or self.max_age_steps <= 0
            or current_step - int(step) <= self.max_age_steps]
        expired = len(self.rows[modality]) - len(kept)
        if mutate and expired:
            self.rows[modality] = [x[0] for x in kept]
            self.steps[modality] = [x[1] for x in kept]
        read_age = (current_step - kept[0][1]
                    if kept and current_step is not None else None)
        self.last_read_oldest_age[modality] = read_age
        if mutate:
            self.last_oldest_age[modality] = (
                current_step - self.steps[modality][0]
                if self.steps[modality] and current_step is not None else None)
            self.last_age_evicted[modality] = expired
        return [x[0] for x in kept]

    def commit(self, pending, step: int) -> None:
        """Commit all detached rows collected during one completed update.

        Pending values may be ``[K,d]`` blocks.  Transfer each nonempty block
        once at commit time, not once per microbatch during forward.
        """
        if not self.enabled:
            return
        step = int(step)
        for modality in ("image", "text"):
            values = pending.get(modality, []) if pending else []
            blocks = []
            for value in values:
                if value is None or value.numel() == 0:
                    continue
                if value.ndim != 2 or value.size(0) == 0:
                    raise ValueError(f"FIFO {modality} pending rows must be [K,d]")
                if self.row_dim and value.size(1) != self.row_dim:
                    raise ValueError(
                        f"FIFO {modality} row dim {value.size(1)} != {self.row_dim}")
                blocks.append(value.detach().float())
            invalid = 0
            if blocks:
                # One concatenation and one device-to-host transfer per
                # optimizer step/modality, after the update completed.
                flat = torch.cat(blocks, dim=0).cpu()
                finite = torch.isfinite(flat).all(dim=1)
                invalid = int((~finite).sum())
                flat = flat[finite]
                # Each persisted entry remains [1,d] (schema v1).  Clone the
                # row so trimming cannot retain a whole discarded B>1 block.
                self.rows[modality].extend(
                    row.clone().unsqueeze(0) for row in flat)
                self.steps[modality].extend([step] * int(flat.size(0)))
            self.last_invalid_rows[modality] = invalid
            self.last_capacity_evicted[modality] = self._trim_to_capacity(modality)

    def state_dict(self):
        return {
            "version": 1,
            "capacity": self.capacity,
            "max_age_steps": self.max_age_steps,
            "row_dim": self.row_dim,
            "rows": {m: [x.clone() for x in self.rows[m]] for m in self.rows},
            "steps": {m: list(self.steps[m]) for m in self.steps},
        }

    def load_state_dict(self, state, *, strict_capacity=True,
                        strict_max_age=True) -> None:
        """Restore rows; an empty state may adopt a newly enabled capacity.

        Nonempty states require matching max age.  For an explicit resume
        override, ``strict_capacity=False`` keeps the newest rows and trims a
        decreased capacity; an increased capacity simply waits for warmup.
        The caller must still validate the resulting configuration.
        """
        if not state:
            raise ValueError("empty sequence mean FIFO state")
        if int(state.get("version", 0)) != 1:
            raise ValueError(f"unsupported sequence mean FIFO version: {state.get('version')}")
        saved_capacity = int(state.get("capacity", -1))
        saved_max_age = int(state.get("max_age_steps", 0))
        saved_row_dim = int(state.get("row_dim", 0) or 0)
        if saved_capacity < 0 or saved_max_age < 0 or saved_row_dim < 0:
            raise ValueError("invalid saved FIFO capacity/max age/row dim")
        if saved_row_dim and self.row_dim and saved_row_dim != self.row_dim:
            raise ValueError(
                f"FIFO row_dim mismatch: cfg={self.row_dim} ckpt={saved_row_dim}")
        if strict_max_age and saved_max_age != self.max_age_steps:
            raise ValueError(
                "sequence mean FIFO max_age differs from checkpoint: "
                f"cfg={self.max_age_steps} ckpt={saved_max_age}")
        rows = state["rows"]
        steps = state["steps"]
        for modality in ("image", "text"):
            values = [x.detach().float().cpu() for x in rows.get(modality, [])]
            ages = [int(x) for x in steps.get(modality, [])]
            if len(values) != len(ages):
                raise ValueError(f"invalid FIFO rows/steps for {modality}")
            if any(value.ndim != 2 or value.size(0) != 1 for value in values):
                raise ValueError(f"FIFO {modality} state entries must be [1,d] rows")
            if any(not bool(torch.isfinite(value).all()) for value in values):
                raise ValueError(f"FIFO {modality} contains nonfinite rows")
            dims = {int(value.size(1)) for value in values}
            if len(dims) > 1 or (dims and self.row_dim and dims != {self.row_dim}):
                raise ValueError(f"FIFO {modality} row dimension mismatch")
            if dims:
                self.row_dim = next(iter(dims))
            if len(values) > saved_capacity:
                raise ValueError(f"FIFO {modality} exceeds saved capacity")
            if any(age < 0 for age in ages):
                raise ValueError(f"FIFO {modality} has negative update step")
            if any(a > b for a, b in zip(ages, ages[1:])):
                raise ValueError(f"FIFO {modality} steps must be nondecreasing")
            if strict_capacity and saved_capacity != self.capacity:
                raise ValueError(
                    "sequence mean FIFO config differs from checkpoint: "
                    f"cfg=({self.capacity},{self.max_age_steps}) "
                    f"ckpt=({saved_capacity},{saved_max_age})")
            self.rows[modality] = values
            self.steps[modality] = ages
            self._trim_to_capacity(modality)

    def to(self, device):
        # Keep exact historical rows on CPU: they are small [G,d] tensors and
        # avoid persistently occupying GPU memory.  Loss use moves them on use.
        return self
