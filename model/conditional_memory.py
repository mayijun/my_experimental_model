"""条件样本记忆：fresh / hard / stats 三层 bank（默认关闭的实验基础设施）。

设计边界（对应 math/dev.md 的条件记忆设计，启用前仍需数学/Lean 门禁）：

- ``fresh``：无条件 FIFO，保存最近若干 optimizer step 的配对 pooled Z；用于标准
  InfoNCE，提供近期、近似均匀的负样本。
- ``hard``：只有“与现有记忆的跨模态相似度超过阈值”的行才插入；按优先级保留，
  并按年龄淘汰。它是有偏采样，不是数据分布的无偏估计。
- ``stats``：无条件 FIFO，只服务样本级反塌缩统计；不能与 hard 共用，否则
  方差/协方差会被难度选择偏差污染。

当前 hard 选择使用原始 pooled Z 的余弦，而不是投影头空间；没有 image/caption
ID 时只按 sample_id 排除同一行，不能证明被选中的是语义负例。该模块只提供
可关闭的基础设施，不改变默认训练配方，也不证明语义对齐收益。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _as_rows(rows: torch.Tensor, dim: int) -> torch.Tensor:
    if rows.ndim != 2 or int(rows.size(1)) != int(dim):
        raise ValueError(f"条件记忆需要 [N,{dim}] 的行，得到 {tuple(rows.shape)}")
    return rows.detach().float()


class FIFOBank(nn.Module):
    """固定容量 FIFO；行与 sample_id 一起保存，供 hard 选择排除同一行。"""

    def __init__(self, capacity: int, dim: int):
        super().__init__()
        if capacity < 2:
            raise ValueError("FIFOBank capacity 必须 >=2")
        self.capacity = int(capacity)
        self.dim = int(dim)
        self.register_buffer("rows", torch.zeros(self.capacity, self.dim))
        self.register_buffer("sample_ids", torch.full((self.capacity,), -1, dtype=torch.long))
        self.register_buffer("ptr", torch.zeros((), dtype=torch.long))
        self.register_buffer("size", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def reset(self):
        self.rows.zero_()
        self.sample_ids.fill_(-1)
        self.ptr.zero_()
        self.size.zero_()

    @torch.no_grad()
    def enqueue(self, rows: torch.Tensor, sample_ids: torch.Tensor | None = None):
        rows = _as_rows(rows, self.dim).to(self.rows.device)
        n = int(rows.size(0))
        if n <= 0:
            return
        if sample_ids is None:
            ids = torch.full((n,), -1, dtype=torch.long, device=rows.device)
        else:
            ids = sample_ids.detach().to(device=rows.device, dtype=torch.long)
            if ids.numel() != n:
                raise ValueError("FIFOBank sample_ids 长度必须与 rows 一致")
        if n >= self.capacity:
            self.rows.copy_(rows[-self.capacity:])
            self.sample_ids.copy_(ids[-self.capacity:])
            self.size.fill_(self.capacity)
            self.ptr.zero_()
            return
        idx = (self.ptr + torch.arange(n, device=self.rows.device)) % self.capacity
        self.rows[idx] = rows
        self.sample_ids[idx] = ids
        self.ptr.copy_((self.ptr + n) % self.capacity)
        self.size.fill_(min(int(self.size.item()) + n, self.capacity))

    @torch.no_grad()
    def snapshot(self) -> torch.Tensor:
        n = int(self.size.item())
        if n <= 0:
            return self.rows.new_zeros((0, self.dim))
        if n < self.capacity:
            return self.rows[:n].clone()
        p = int(self.ptr.item())
        return torch.cat([self.rows[p:], self.rows[:p]], dim=0).clone()

    @torch.no_grad()
    def snapshot_with_ids(self) -> tuple[torch.Tensor, torch.Tensor]:
        n = int(self.size.item())
        if n <= 0:
            return (self.rows.new_zeros((0, self.dim)),
                    self.sample_ids.new_full((0,), -1))
        if n < self.capacity:
            return self.rows[:n].clone(), self.sample_ids[:n].clone()
        p = int(self.ptr.item())
        return (torch.cat([self.rows[p:], self.rows[:p]], dim=0).clone(),
                torch.cat([self.sample_ids[p:], self.sample_ids[:p]], dim=0).clone())

    @property
    def count(self) -> int:
        return int(self.size.item())


class ReservoirBank(nn.Module):
    """按优先级保留的 hard reservoir；支持年龄淘汰与每簇配额。

    ``priority`` 是插入时的跨模态余弦（越大越难）；容量满时替换当前最低优先级。
    这是贪心优先级保留，不是严格蓄水池采样，也不提供无偏性。
    """

    def __init__(self, capacity: int, dim: int, *, max_age: int,
                 max_per_cluster: int, aux_dim: int | None = None):
        super().__init__()
        if capacity < 1:
            raise ValueError("ReservoirBank capacity 必须 >=1")
        if max_age < 1:
            raise ValueError("ReservoirBank max_age 必须 >=1")
        if max_per_cluster < 1:
            raise ValueError("ReservoirBank max_per_cluster 必须 >=1")
        self.capacity = int(capacity)
        self.dim = int(dim)
        self.max_age = int(max_age)
        self.max_per_cluster = int(max_per_cluster)
        self.aux_dim = None if aux_dim is None else int(aux_dim)
        self.register_buffer("rows", torch.zeros(self.capacity, self.dim))
        self.register_buffer("priority", torch.full((self.capacity,), -1.0))
        self.register_buffer("age", torch.zeros(self.capacity, dtype=torch.long))
        self.register_buffer("sample_ids", torch.full((self.capacity,), -1, dtype=torch.long))
        self.register_buffer("cluster_ids", torch.full((self.capacity,), -1, dtype=torch.long))
        self.register_buffer("valid", torch.zeros(self.capacity, dtype=torch.bool))
        if self.aux_dim is not None:
            self.register_buffer("aux_rows", torch.zeros(self.capacity, self.aux_dim))
            self.register_buffer("aux_valid", torch.zeros(self.capacity, dtype=torch.bool))
        else:
            self.aux_rows = None
            self.aux_valid = None

    @torch.no_grad()
    def reset(self):
        self.rows.zero_()
        self.priority.fill_(-1.0)
        self.age.zero_()
        self.sample_ids.fill_(-1)
        self.cluster_ids.fill_(-1)
        self.valid.zero_()
        if self.aux_rows is not None:
            self.aux_rows.zero_()
            self.aux_valid.zero_()

    @torch.no_grad()
    def prune(self, step: int):
        keep = (int(step) - self.age) <= self.max_age
        self.valid.logical_and_(keep)

    @torch.no_grad()
    def cluster_count(self, cluster_id: int) -> int:
        if int(cluster_id) < 0:
            return 0
        return int((self.valid & (self.cluster_ids == int(cluster_id))).sum().item())

    @torch.no_grad()
    def insert(self, row: torch.Tensor, *, priority: float, sample_id: int,
               cluster_id: int, step: int,
               aux: torch.Tensor | None = None) -> bool:
        row = _as_rows(row.reshape(1, -1), self.dim).to(self.rows.device)[0]
        step = int(step)
        self.prune(step)
        if int(sample_id) >= 0 and bool(
                (self.valid & (self.sample_ids == int(sample_id))).any()):
            return False
        if int(cluster_id) >= 0 and self.cluster_count(int(cluster_id)) >= self.max_per_cluster:
            return False
        invalid = (~self.valid).nonzero(as_tuple=False)
        if invalid.numel():
            idx = int(invalid[0].item())
        else:
            idx = int(torch.argmin(self.priority).item())
            if float(priority) <= float(self.priority[idx].item()):
                return False
        self.rows[idx] = row
        self.priority[idx] = float(priority)
        self.age[idx] = step
        self.sample_ids[idx] = int(sample_id)
        self.cluster_ids[idx] = int(cluster_id)
        self.valid[idx] = True
        if self.aux_rows is not None:
            if aux is None:
                self.aux_valid[idx] = False
                self.aux_rows[idx].zero_()
            else:
                self.aux_rows[idx] = aux.detach().float().to(self.aux_rows)
                self.aux_valid[idx] = True
        return True

    @torch.no_grad()
    def snapshot(self) -> torch.Tensor:
        return self.rows[self.valid].clone()

    @torch.no_grad()
    def snapshot_with_meta(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (self.rows[self.valid].clone(),
                self.sample_ids[self.valid].clone(),
                self.cluster_ids[self.valid].clone())

    @torch.no_grad()
    def snapshot_with_aux(self):
        """返回 ``(rows, sample_ids, cluster_ids, aux_rows, aux_valid)``。"""
        idx = self.valid
        rows = self.rows[idx].clone()
        ids = self.sample_ids[idx].clone()
        clusters = self.cluster_ids[idx].clone()
        if self.aux_rows is None:
            return rows, ids, clusters, None, None
        return rows, ids, clusters, self.aux_rows[idx].clone(), self.aux_valid[idx].clone()

    @property
    def count(self) -> int:
        return int(self.valid.sum().item())


class HardPairTokenBank(nn.Module):
    """token 级 replay：保存近期源 token Z，供 hard-pair token-level 路由。

    两个方向共用：text-query 方向存源图像 token，image-query 对称方向存源文本
    token；都不进入 decoder/reader 主路径。采样时用 pooled key 选最难源，再把
    它作为反事实源计算 token-level CE 或图像重建 MSE。容量应保持很小，避免
    token 级显存膨胀；这是有限 replay，不保证语义负例。
    """

    def __init__(self, capacity: int, dim: int, max_len: int):
        super().__init__()
        if capacity < 1:
            raise ValueError("HardPairTokenBank capacity 必须 >=1")
        if max_len < 1:
            raise ValueError("HardPairTokenBank max_len 必须 >=1")
        self.capacity = int(capacity)
        self.dim = int(dim)
        self.max_len = int(max_len)
        self.register_buffer("tokens", torch.zeros(self.capacity, self.max_len, self.dim))
        self.register_buffer("valid", torch.zeros(self.capacity, self.max_len, dtype=torch.bool))
        self.register_buffer("keys", torch.zeros(self.capacity, self.dim))
        self.register_buffer("teacher_keys", torch.zeros(self.capacity, self.dim))
        self.register_buffer("teacher_valid", torch.zeros(self.capacity, dtype=torch.bool))
        self.register_buffer("row_valid", torch.zeros(self.capacity, dtype=torch.bool))
        self.register_buffer("ptr", torch.zeros((), dtype=torch.long))
        self.register_buffer("size", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def reset(self):
        self.tokens.zero_()
        self.valid.zero_()
        self.keys.zero_()
        self.teacher_keys.zero_()
        self.teacher_valid.zero_()
        self.row_valid.zero_()
        self.ptr.zero_()
        self.size.zero_()

    @torch.no_grad()
    def update(self, tokens: torch.Tensor, valid: torch.Tensor, keys: torch.Tensor,
               teacher_keys: torch.Tensor | None = None):
        if tokens.ndim != 3 or int(tokens.size(2)) != self.dim:
            raise ValueError(f"HardPairTokenBank 需要 [N,L,{self.dim}] tokens")
        n = int(tokens.size(0))
        if n <= 0:
            return
        valid = valid.to(device=tokens.device, dtype=torch.bool)
        keep = valid.any(dim=1)
        if not bool(keep.any()):
            return
        tokens = tokens[keep].detach().float()
        valid = valid[keep]
        keys = keys[keep].detach().float().to(self.keys)
        m = int(tokens.size(0))
        if teacher_keys is not None:
            teacher_keys = teacher_keys[keep].detach().float().to(self.teacher_keys)
        else:
            teacher_keys = None
        # 长度不足时右侧补零并标为无效；超长时截断。
        if int(tokens.size(1)) < self.max_len:
            pad = self.max_len - int(tokens.size(1))
            tokens = torch.cat([
                tokens,
                tokens.new_zeros(tokens.size(0), pad, self.dim)], dim=1)
            valid = torch.cat([
                valid, torch.zeros(valid.size(0), pad, dtype=torch.bool,
                                   device=valid.device)], dim=1)
        elif int(tokens.size(1)) > self.max_len:
            tokens = tokens[:, :self.max_len]
            valid = valid[:, :self.max_len]
        if m >= self.capacity:
            tokens = tokens[-self.capacity:]
            valid = valid[-self.capacity:]
            keys = keys[-self.capacity:]
            if teacher_keys is not None:
                teacher_keys = teacher_keys[-self.capacity:]
            idx = torch.arange(self.capacity, device=tokens.device)
            self.ptr.zero_()
        else:
            idx = (self.ptr + torch.arange(m, device=tokens.device)) % self.capacity
            self.ptr.copy_((self.ptr + m) % self.capacity)
        self.tokens[idx] = tokens.to(self.tokens)
        self.valid[idx] = valid.to(self.valid)
        self.keys[idx] = keys.to(self.keys)
        if teacher_keys is not None:
            self.teacher_keys[idx] = teacher_keys.to(self.teacher_keys)
            self.teacher_valid[idx] = True
        else:
            self.teacher_keys[idx].zero_()
            self.teacher_valid[idx] = False
        self.row_valid[idx] = True
        self.size.fill_(min(int(self.size.item()) + m, self.capacity))

    @torch.no_grad()
    def snapshot(self):
        idx = self.row_valid
        return (self.tokens[idx].clone(), self.valid[idx].clone(),
                self.keys[idx].clone(), self.teacher_keys[idx].clone(),
                self.teacher_valid[idx].clone())

    @property
    def count(self) -> int:
        return int(self.row_valid.sum().item())


class TeacherRecordBank(nn.Module):
    """教师审计记录：同一行的 teacher/student 双 key 与一致度。

    anchor 只收师生一致度高的记录；audit 收师生分歧或教师疑似假负例的记录。
    记录只用于审计/诊断，不直接进入 decoder/reader，也不构成教师蒸馏目标。
    """

    def __init__(self, capacity: int, dim: int, *, max_age: int,
                 max_per_cluster: int):
        super().__init__()
        if capacity < 1:
            raise ValueError("TeacherRecordBank capacity 必须 >=1")
        if max_age < 1:
            raise ValueError("TeacherRecordBank max_age 必须 >=1")
        if max_per_cluster < 1:
            raise ValueError("TeacherRecordBank max_per_cluster 必须 >=1")
        self.capacity = int(capacity)
        self.dim = int(dim)
        self.max_age = int(max_age)
        self.max_per_cluster = int(max_per_cluster)
        self.register_buffer("teacher_image", torch.zeros(self.capacity, self.dim))
        self.register_buffer("teacher_text", torch.zeros(self.capacity, self.dim))
        self.register_buffer("student_image", torch.zeros(self.capacity, self.dim))
        self.register_buffer("student_text", torch.zeros(self.capacity, self.dim))
        self.register_buffer("agreement", torch.full((self.capacity,), -1.0))
        self.register_buffer("age", torch.zeros(self.capacity, dtype=torch.long))
        self.register_buffer("sample_ids", torch.full((self.capacity,), -1, dtype=torch.long))
        self.register_buffer("cluster_ids", torch.full((self.capacity,), -1, dtype=torch.long))
        self.register_buffer("valid", torch.zeros(self.capacity, dtype=torch.bool))

    @torch.no_grad()
    def reset(self):
        self.teacher_image.zero_()
        self.teacher_text.zero_()
        self.student_image.zero_()
        self.student_text.zero_()
        self.agreement.fill_(-1.0)
        self.age.zero_()
        self.sample_ids.fill_(-1)
        self.cluster_ids.fill_(-1)
        self.valid.zero_()

    @torch.no_grad()
    def prune(self, step: int):
        self.valid.logical_and_((int(step) - self.age) <= self.max_age)

    @torch.no_grad()
    def cluster_count(self, cluster_id: int) -> int:
        if int(cluster_id) < 0:
            return 0
        return int((self.valid & (self.cluster_ids == int(cluster_id))).sum().item())

    @torch.no_grad()
    def insert(self, *, teacher_image: torch.Tensor, teacher_text: torch.Tensor,
               student_image: torch.Tensor, student_text: torch.Tensor,
               agreement: float, sample_id: int, cluster_id: int, step: int) -> bool:
        step = int(step)
        self.prune(step)
        if int(sample_id) >= 0 and bool(
                (self.valid & (self.sample_ids == int(sample_id))).any()):
            return False
        if int(cluster_id) >= 0 and self.cluster_count(int(cluster_id)) >= self.max_per_cluster:
            return False
        invalid = (~self.valid).nonzero(as_tuple=False)
        if invalid.numel():
            idx = int(invalid[0].item())
        else:
            idx = int(torch.argmin(self.agreement).item())
            if float(agreement) <= float(self.agreement[idx].item()):
                return False
        self.teacher_image[idx] = teacher_image.detach().float().to(self.teacher_image)
        self.teacher_text[idx] = teacher_text.detach().float().to(self.teacher_text)
        self.student_image[idx] = student_image.detach().float().to(self.student_image)
        self.student_text[idx] = student_text.detach().float().to(self.student_text)
        self.agreement[idx] = float(agreement)
        self.age[idx] = step
        self.sample_ids[idx] = int(sample_id)
        self.cluster_ids[idx] = int(cluster_id)
        self.valid[idx] = True
        return True

    @property
    def count(self) -> int:
        return int(self.valid.sum().item())

    @property
    def mean_agreement(self) -> float:
        if self.count <= 0:
            return 0.0
        return float(self.agreement[self.valid].mean().item())


class _QueueView:
    """给 ``sample_level_losses`` 提供只读 snapshot/size 的轻量视图。"""

    def __init__(self, snapshot_fn, count_fn):
        self._snapshot_fn = snapshot_fn
        self._count_fn = count_fn

    @property
    def size(self) -> torch.Tensor:
        return torch.tensor(int(self._count_fn()), dtype=torch.long)

    def snapshot(self) -> torch.Tensor:
        return self._snapshot_fn()


class ConditionalSampleMemory(nn.Module):
    """三层条件记忆；默认不创建，只有显式启用时才接入训练。"""

    def __init__(self, dim: int, *, fresh_size: int = 256, hard_size: int = 128,
                 stats_size: int = 256, hard_tau: float = 0.9,
                 hard_max_age: int = 512, hard_max_per_cluster: int = 32,
                 min_count: int = 2, cf_size: int = 128, cf_tau: float = 0.8,
                 cf_max_age: int = 512, cf_max_per_cluster: int = 32,
                 cf_min_count: int = 2, teacher_audit_enable: bool = False,
                 teacher_anchor_size: int = 128, teacher_audit_size: int = 128,
                 teacher_tau_agree: float = 0.9, teacher_tau_disagree: float = 0.5,
                 teacher_fn_tau: float = 0.9, teacher_audit_max_age: int = 512,
                 teacher_audit_max_per_cluster: int = 32):
        super().__init__()
        if not (0.0 <= float(hard_tau) <= 1.0):
            raise ValueError("hard_tau 必须位于 [0,1]")
        if not (-1.0 <= float(cf_tau) <= 1.0):
            raise ValueError("cf_tau 必须位于 [-1,1]")
        if not (0.0 <= float(teacher_tau_agree) <= 1.0):
            raise ValueError("teacher_tau_agree 必须位于 [0,1]")
        if not (0.0 <= float(teacher_tau_disagree) <= 1.0):
            raise ValueError("teacher_tau_disagree 必须位于 [0,1]")
        if float(teacher_tau_disagree) >= float(teacher_tau_agree):
            raise ValueError("teacher_tau_disagree 必须小于 teacher_tau_agree")
        if not (0.0 <= float(teacher_fn_tau) <= 1.0):
            raise ValueError("teacher_fn_tau 必须位于 [0,1]")
        self.dim = int(dim)
        self.hard_tau = float(hard_tau)
        self.cf_tau = float(cf_tau)
        self.min_count = int(min_count)
        self.cf_min_count = int(cf_min_count)
        self.fresh_image = FIFOBank(fresh_size, dim)
        self.fresh_text = FIFOBank(fresh_size, dim)
        self.stats_image = FIFOBank(stats_size, dim)
        self.stats_text = FIFOBank(stats_size, dim)
        self.hard_image = ReservoirBank(
            hard_size, dim, max_age=hard_max_age,
            max_per_cluster=hard_max_per_cluster)
        self.hard_text = ReservoirBank(
            hard_size, dim, max_age=hard_max_age,
            max_per_cluster=hard_max_per_cluster)
        # 反事实源 bank：只存“与另一模态记忆混淆”的源行，供 source margin 选最难
        # 错误源。它与 hard bank 分开，便于独立阈值/容量/年龄，并避免 source margin
        # 与 InfoNCE 难负例相互耦合。
        self.cf_image = ReservoirBank(
            cf_size, dim, max_age=cf_max_age,
            max_per_cluster=cf_max_per_cluster, aux_dim=dim)
        self.cf_text = ReservoirBank(
            cf_size, dim, max_age=cf_max_age,
            max_per_cluster=cf_max_per_cluster, aux_dim=dim)
        self.teacher_audit_enable = bool(teacher_audit_enable)
        self.teacher_tau_agree = float(teacher_tau_agree)
        self.teacher_tau_disagree = float(teacher_tau_disagree)
        self.teacher_fn_tau = float(teacher_fn_tau)
        if self.teacher_audit_enable:
            self.teacher_anchor = TeacherRecordBank(
                teacher_anchor_size, dim, max_age=teacher_audit_max_age,
                max_per_cluster=teacher_audit_max_per_cluster)
            self.teacher_audit = TeacherRecordBank(
                teacher_audit_size, dim, max_age=teacher_audit_max_age,
                max_per_cluster=teacher_audit_max_per_cluster)
        else:
            self.teacher_anchor = None
            self.teacher_audit = None
        self.register_buffer("step", torch.zeros((), dtype=torch.long))
        self.register_buffer("next_sample_id", torch.zeros((), dtype=torch.long))
        self.register_buffer("teacher_fn_candidates", torch.zeros((), dtype=torch.long))
        self.register_buffer("teacher_fn_candidates_last", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def reset(self):
        self.fresh_image.reset()
        self.fresh_text.reset()
        self.stats_image.reset()
        self.stats_text.reset()
        self.hard_image.reset()
        self.hard_text.reset()
        self.cf_image.reset()
        self.cf_text.reset()
        if self.teacher_anchor is not None:
            self.teacher_anchor.reset()
            self.teacher_audit.reset()
        self.step.zero_()
        self.next_sample_id.zero_()
        self.teacher_fn_candidates.zero_()
        self.teacher_fn_candidates_last.zero_()

    def contrast_queue(self, modality: str) -> _QueueView:
        fresh, hard = self._banks(modality)

        def _rows():
            rows = torch.cat([fresh.snapshot(), hard.snapshot()], dim=0)
            if int(rows.size(0)) < self.min_count:
                return fresh.rows.new_zeros((0, self.dim))
            return rows

        def _count():
            n = fresh.count + hard.count
            return n if n >= self.min_count else 0

        return _QueueView(_rows, _count)

    def stats_queue(self, modality: str) -> _QueueView:
        stats = self.stats_image if modality == "image" else self.stats_text
        return _QueueView(stats.snapshot, lambda: stats.count)

    def cf_negatives(self, modality: str) -> torch.Tensor:
        """反事实源 bank 的只读快照；不足 ``cf_min_count`` 时返回空。"""
        bank = self.cf_image if modality == "image" else self.cf_text
        rows = bank.snapshot()
        if int(rows.size(0)) < self.cf_min_count:
            return self.fresh_image.rows.new_zeros((0, self.dim))
        return rows

    def cf_negatives_with_teacher(self, modality: str):
        """返回 ``(student_rows, teacher_rows_or_None)``，供 audit-gated margin。

        若 bank 中部分行没有教师 key，只返回有教师 key 的行；若全部没有，返回
        全部学生行与 ``None``，调用方退回未 gate 的 source margin。
        """
        bank = self.cf_image if modality == "image" else self.cf_text
        rows, _ids, _clusters, aux, aux_valid = bank.snapshot_with_aux()
        if int(rows.size(0)) < self.cf_min_count:
            empty = self.fresh_image.rows.new_zeros((0, self.dim))
            return empty, None
        if aux is None or not bool(aux_valid.any()):
            return rows, None
        return rows[aux_valid], aux[aux_valid]

    def _banks(self, modality: str):
        if modality == "image":
            return self.fresh_image, self.hard_image
        if modality == "text":
            return self.fresh_text, self.hard_text
        raise ValueError("modality 只支持 image|text")

    @staticmethod
    def _candidate_max_sim(query: torch.Tensor, cand_rows: torch.Tensor,
                           cand_ids: torch.Tensor, sample_id: int) -> float:
        if cand_rows.numel() == 0:
            return float("-inf")
        q = F.normalize(query.reshape(1, -1), dim=-1, eps=1e-8)
        k = F.normalize(cand_rows, dim=-1, eps=1e-8)
        sim = (q @ k.t()).reshape(-1)
        if int(sample_id) >= 0:
            sim = sim[cand_ids != int(sample_id)]
        if sim.numel() == 0:
            return float("-inf")
        return float(sim.max().item())

    def _insert_confusable(self, bank: ReservoirBank, queries: torch.Tensor,
                           cand_rows: torch.Tensor, cand_ids: torch.Tensor,
                           ids: torch.Tensor, clusters: torch.Tensor,
                           tau: float, step: int,
                           aux_queries: torch.Tensor | None = None):
        for i in range(int(queries.size(0))):
            sim = self._candidate_max_sim(
                queries[i], cand_rows, cand_ids, int(ids[i].item()))
            if sim >= float(tau):
                aux = None if aux_queries is None else aux_queries[i]
                bank.insert(
                    queries[i], priority=sim, sample_id=int(ids[i].item()),
                    cluster_id=int(clusters[i].item()), step=int(step),
                    aux=aux)

    @torch.no_grad()
    def _update_teacher_audit(self, teacher_image: torch.Tensor,
                              teacher_text: torch.Tensor,
                              student_image: torch.Tensor,
                              student_text: torch.Tensor,
                              ids: torch.Tensor, clusters: torch.Tensor,
                              step: int):
        """双 key 审计：一致度高进 anchor，分歧或疑似假负例进 audit。"""
        ti = F.normalize(teacher_image.float(), dim=-1, eps=1e-8)
        tt = F.normalize(teacher_text.float(), dim=-1, eps=1e-8)
        si = F.normalize(student_image.float(), dim=-1, eps=1e-8)
        st = F.normalize(student_text.float(), dim=-1, eps=1e-8)
        agree_i = (si * ti).sum(dim=-1)
        agree_t = (st * tt).sum(dim=-1)
        agreement = 0.5 * (agree_i + agree_t)
        # 教师视角的跨样本假负例候选：不同 sample 的图文教师 key 过于相似。
        fn_count = 0
        if int(ti.size(0)) > 1:
            sim = ti @ tt.t()
            eye = torch.eye(int(ti.size(0)), dtype=torch.bool, device=sim.device)
            fn_count = int(((sim >= self.teacher_fn_tau) & (~eye)).sum().item())
            self.teacher_fn_candidates.add_(fn_count)
        self.teacher_fn_candidates_last.fill_(fn_count)
        for i in range(int(ti.size(0))):
            is_fn = False
            if int(ti.size(0)) > 1:
                row = ti[i] @ tt.t()
                mask = torch.ones_like(row, dtype=torch.bool)
                mask[i] = False
                is_fn = bool((row[mask] >= self.teacher_fn_tau).any().item())
            rec = dict(
                teacher_image=teacher_image[i], teacher_text=teacher_text[i],
                student_image=student_image[i], student_text=student_text[i],
                agreement=float(agreement[i].item()),
                sample_id=int(ids[i].item()), cluster_id=int(clusters[i].item()),
                step=int(step))
            if is_fn or float(agreement[i].item()) <= self.teacher_tau_disagree:
                self.teacher_audit.insert(**rec)
            elif float(agreement[i].item()) >= self.teacher_tau_agree:
                self.teacher_anchor.insert(**rec)

    @torch.no_grad()
    def update(self, image_rows: torch.Tensor, text_rows: torch.Tensor,
               cluster_ids: torch.Tensor | None = None, *,
               teacher_image: torch.Tensor | None = None,
               teacher_text: torch.Tensor | None = None,
               student_image: torch.Tensor | None = None,
               student_text: torch.Tensor | None = None) -> dict:
        """optimizer step 末提交当前配对行。

        先按“与已有 fresh/hard 跨模态记忆的最大余弦”筛选 hard 与反事实源，
        再把当前行写入 fresh/stats。条件选择只看当前与历史记忆，不建立跨 step
        的双向梯度。若提供 teacher 双 key，额外更新 teacher anchor/audit 记录。
        """
        image_rows = _as_rows(image_rows, self.dim)
        text_rows = _as_rows(text_rows, self.dim)
        n = min(int(image_rows.size(0)), int(text_rows.size(0)))
        if n <= 0:
            return self.diagnostics()
        if int(image_rows.size(0)) != int(text_rows.size(0)):
            raise ValueError("条件记忆要求 image_rows/text_rows 行数一致")
        image_rows = image_rows.to(self.fresh_image.rows.device)
        text_rows = text_rows.to(self.fresh_text.rows.device)
        self.step.add_(1)
        step = int(self.step.item())
        self.hard_image.prune(step)
        self.hard_text.prune(step)
        self.cf_image.prune(step)
        self.cf_text.prune(step)

        ids = torch.arange(int(self.next_sample_id.item()),
                           int(self.next_sample_id.item()) + n,
                           dtype=torch.long, device=image_rows.device)
        self.next_sample_id.add_(n)
        if cluster_ids is None:
            clusters = torch.full((n,), -1, dtype=torch.long, device=image_rows.device)
        else:
            clusters = cluster_ids.detach().to(device=image_rows.device, dtype=torch.long)
            if clusters.numel() != n:
                raise ValueError("cluster_ids 长度必须与 rows 一致")

        # 教师 key 与当前行对齐；用于 cf bank 的 audit gate 与 teacher audit。
        ta_i = ta_t = None
        if teacher_image is not None and teacher_text is not None:
            ta_i = _as_rows(teacher_image, self.dim).to(image_rows.device)
            ta_t = _as_rows(teacher_text, self.dim).to(text_rows.device)
            if int(ta_i.size(0)) < n or int(ta_t.size(0)) < n:
                raise ValueError("teacher rows 少于当前配对行数")

        # 候选 = 已有 fresh/hard 的另一模态行 + 当前 batch 的另一模态行；
        # 同 sample_id（配对的正样本）由 _candidate_max_sim 排除。
        mem_t_rows, mem_t_ids = self.fresh_text.snapshot_with_ids()
        hard_t_rows, hard_t_ids, _ = self.hard_text.snapshot_with_meta()
        cand_t_rows = torch.cat([mem_t_rows, hard_t_rows, text_rows], dim=0)
        cand_t_ids = torch.cat([mem_t_ids, hard_t_ids, ids], dim=0)
        self._insert_confusable(
            self.hard_image, image_rows, cand_t_rows, cand_t_ids,
            ids, clusters, self.hard_tau, step)
        self._insert_confusable(
            self.cf_image, image_rows, cand_t_rows, cand_t_ids,
            ids, clusters, self.cf_tau, step,
            aux_queries=None if ta_i is None else ta_i[:n])

        mem_i_rows, mem_i_ids = self.fresh_image.snapshot_with_ids()
        hard_i_rows, hard_i_ids, _ = self.hard_image.snapshot_with_meta()
        cand_i_rows = torch.cat([mem_i_rows, hard_i_rows, image_rows], dim=0)
        cand_i_ids = torch.cat([mem_i_ids, hard_i_ids, ids], dim=0)
        self._insert_confusable(
            self.hard_text, text_rows, cand_i_rows, cand_i_ids,
            ids, clusters, self.hard_tau, step)
        self._insert_confusable(
            self.cf_text, text_rows, cand_i_rows, cand_i_ids,
            ids, clusters, self.cf_tau, step,
            aux_queries=None if ta_t is None else ta_t[:n])

        self.fresh_image.enqueue(image_rows, ids)
        self.fresh_text.enqueue(text_rows, ids)
        self.stats_image.enqueue(image_rows, ids)
        self.stats_text.enqueue(text_rows, ids)
        if self.teacher_audit_enable and ta_i is not None and ta_t is not None:
            si = image_rows if student_image is None else _as_rows(
                student_image, self.dim).to(image_rows.device)
            st = text_rows if student_text is None else _as_rows(
                student_text, self.dim).to(text_rows.device)
            if int(si.size(0)) < n or int(st.size(0)) < n:
                raise ValueError("student rows 少于当前配对行数")
            self._update_teacher_audit(
                ta_i[:n], ta_t[:n], si[:n], st[:n], ids, clusters, step)
        return self.diagnostics()

    def diagnostics(self) -> dict:
        anchor = self.teacher_anchor
        audit = self.teacher_audit
        return {
            "conditional_fresh_image": self.fresh_image.count,
            "conditional_fresh_text": self.fresh_text.count,
            "conditional_hard_image": self.hard_image.count,
            "conditional_hard_text": self.hard_text.count,
            "conditional_cf_image": self.cf_image.count,
            "conditional_cf_text": self.cf_text.count,
            "conditional_stats_image": self.stats_image.count,
            "conditional_stats_text": self.stats_text.count,
            "conditional_step": int(self.step.item()),
            "teacher_audit_enable": int(bool(self.teacher_audit_enable)),
            "teacher_anchor_count": 0 if anchor is None else anchor.count,
            "teacher_audit_count": 0 if audit is None else audit.count,
            "teacher_anchor_agreement": 0.0 if anchor is None else anchor.mean_agreement,
            "teacher_audit_agreement": 0.0 if audit is None else audit.mean_agreement,
            "teacher_fn_candidates": int(self.teacher_fn_candidates.item()),
            "teacher_fn_candidates_last": int(self.teacher_fn_candidates_last.item()),
        }
