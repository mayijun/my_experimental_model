"""冻结教师记忆检索蒸馏（math/active.md §2.2.21；默认关闭）。

记忆保存过去 optimizer step 的配对学生 pooled Z 与冻结 SigLIP2 teacher
pooler。当前 query 的 student profile 匹配 teacher profile；教师固定，
学生记忆键 detach 且带滞后。当前配对键直接加入 profile 并保留梯度。
只读 pooled Z，不接回 decoder、reader 或生成路径。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TeacherFeatureMemory(nn.Module):
    """固定容量 FIFO；四个 persistent buffer 随 checkpoint 保存/恢复。"""

    def __init__(self, capacity, student_dim, image_teacher_dim, text_teacher_dim):
        super().__init__()
        self.capacity = int(capacity)
        self.register_buffer("student_image", torch.zeros(self.capacity, student_dim))
        self.register_buffer("student_text", torch.zeros(self.capacity, student_dim))
        self.register_buffer("teacher_image", torch.zeros(self.capacity, image_teacher_dim))
        self.register_buffer("teacher_text", torch.zeros(self.capacity, text_teacher_dim))
        self.register_buffer("ptr", torch.zeros((), dtype=torch.long))
        self.register_buffer("size", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def reset(self):
        self.student_image.zero_()
        self.student_text.zero_()
        self.teacher_image.zero_()
        self.teacher_text.zero_()
        self.ptr.zero_()
        self.size.zero_()

    @torch.no_grad()
    def enqueue(self, student_image, student_text, teacher_image, teacher_text):
        rows = [student_image, student_text, teacher_image, teacher_text]
        n = int(rows[0].size(0))
        if any(int(r.size(0)) != n for r in rows):
            raise ValueError("teacher memory 四类行必须等长")
        if n <= 0:
            return
        rows = [r.detach().to(device=self.student_image.device) for r in rows]
        buffers = [self.student_image, self.student_text,
                   self.teacher_image, self.teacher_text]
        if n >= self.capacity:
            for buf, src in zip(buffers, rows):
                buf.copy_(src[-self.capacity:].to(dtype=buf.dtype))
            self.size.fill_(self.capacity)
            self.ptr.zero_()
            return
        idx = (self.ptr + torch.arange(n, device=self.ptr.device)) % self.capacity
        for buf, src in zip(buffers, rows):
            buf[idx] = src.to(dtype=buf.dtype)
        self.ptr.copy_((self.ptr + n) % self.capacity)
        self.size.fill_(min(int(self.size.item()) + n, self.capacity))

    @torch.no_grad()
    def snapshot(self):
        n = int(self.size.item())
        if n <= 0:
            return tuple(self.student_image.new_zeros((0, s))
                         for s in (self.student_image.size(1),
                                   self.student_text.size(1),
                                   self.teacher_image.size(1),
                                   self.teacher_text.size(1)))
        if n < self.capacity:
            return (self.student_image[:n].clone(),
                    self.student_text[:n].clone(),
                    self.teacher_image[:n].clone(),
                    self.teacher_text[:n].clone())
        p = int(self.ptr.item())
        return (torch.cat([self.student_image[p:], self.student_image[:p]], 0).clone(),
                torch.cat([self.student_text[p:], self.student_text[:p]], 0).clone(),
                torch.cat([self.teacher_image[p:], self.teacher_image[:p]], 0).clone(),
                torch.cat([self.teacher_text[p:], self.teacher_text[:p]], 0).clone())


def _profile_similarity(query, keys, eps):
    """query [1,d] 与 keys [K,d] 的余弦 profile [K]。"""
    q = F.normalize(query.float(), dim=-1, eps=float(eps))
    k = F.normalize(keys.float(), dim=-1, eps=float(eps))
    return (q @ k.t()).squeeze(0)


def _top1_margin(sim):
    """detach profile 的 top-1 是否在 index 0（当前配对键）及 margin。"""
    if sim.numel() == 0:
        return None, None
    top1 = int(sim.argmax().item()) == 0
    if sim.numel() == 1:
        return float(top1), None
    own = float(sim[0])
    other = float(sim[1:].max())
    return float(top1), own - other


def teacher_memory_distill_loss(pool_i, pool_t, teacher_i, teacher_t,
                                mem_si, mem_st, mem_ti, mem_tt, valid, *,
                                min_size=8, min_energy=1e-4, eps=1e-6):
    """返回 `(loss, info)`；B=1 逐样本，记忆键 detach，当前配对键带梯度。

    pool_i/pool_t: `[B,d]`；teacher_*: `[B,D]`；mem_*: `[m,d]`/`[m,D]`。
    当前配对键 `pool_t[i]`/`pool_i[i]` 加入键集首位，教师键为
    `teacher_t[i]`/`teacher_i[i]`；教师 profile 结构能量低于 `min_energy`
    或记忆小于 `min_size` 时该样本旁路。
    """
    if pool_i.ndim != 2 or pool_t.ndim != 2:
        raise ValueError("teacher_memory_distill 需要 [B,d] 的 pooled Z")
    B = int(pool_i.size(0))
    if pool_t.size(0) != B or teacher_i.size(0) != B or teacher_t.size(0) != B:
        raise ValueError("teacher_memory_distill 要求同 batch 的 pooled/teacher 行")
    m = int(mem_si.size(0))
    zero = pool_i.sum() * 0.0 + pool_t.sum() * 0.0
    info = {
        "valid": False, "n": 0, "memory_size": m,
        "image_mse": 0.0, "text_mse": 0.0,
        "teacher_energy_image": 0.0, "teacher_energy_text": 0.0,
        "teacher_top1_image": None, "teacher_top1_text": None,
        "student_top1_image": None, "student_top1_text": None,
        "teacher_margin_image": None, "teacher_margin_text": None,
    }
    if m < int(min_size) or B <= 0:
        return zero, info
    valid = valid.to(device=pool_i.device, dtype=torch.bool)
    n_valid = 0
    losses = []
    img_mse = []
    txt_mse = []
    e_img = []
    e_txt = []
    t_top_i, t_top_t = [], []
    s_top_i, s_top_t = [], []
    t_margin_i, t_margin_t = [], []
    for i in range(B):
        if not bool(valid[i]):
            continue
        # image query vs text keys
        keys_t = torch.cat([pool_t[i:i + 1], mem_st.to(pool_t)], dim=0)
        keys_t_teacher = torch.cat([teacher_t[i:i + 1], mem_tt.to(teacher_t)], dim=0)
        s_u = _profile_similarity(pool_i[i:i + 1], keys_t, eps)
        s_t = _profile_similarity(teacher_i[i:i + 1].detach(), keys_t_teacher, eps)
        s_uc = s_u - s_u.mean()
        s_tc = s_t.detach() - s_t.detach().mean()
        energy_t = s_tc.square().mean()
        if float(energy_t) < float(min_energy):
            continue
        # text query vs image keys
        keys_i = torch.cat([pool_i[i:i + 1], mem_si.to(pool_i)], dim=0)
        keys_i_teacher = torch.cat([teacher_i[i:i + 1], mem_ti.to(teacher_i)], dim=0)
        s_u2 = _profile_similarity(pool_t[i:i + 1], keys_i, eps)
        s_t2 = _profile_similarity(teacher_t[i:i + 1].detach(), keys_i_teacher, eps)
        s_u2c = s_u2 - s_u2.mean()
        s_t2c = s_t2.detach() - s_t2.detach().mean()
        energy_t2 = s_t2c.square().mean()
        if float(energy_t2) < float(min_energy):
            continue
        n_valid += 1
        loss_i = 0.5 * (
            (s_uc - s_tc).square().mean() / (energy_t + float(eps))
            + (s_u2c - s_t2c).square().mean() / (energy_t2 + float(eps)))
        losses.append(loss_i)
        with torch.no_grad():
            img_mse.append(float((s_uc - s_tc).square().mean()))
            txt_mse.append(float((s_u2c - s_t2c).square().mean()))
            e_img.append(float(energy_t))
            e_txt.append(float(energy_t2))
            a, b = _top1_margin(s_tc)
            t_top_i.append(a)
            t_margin_i.append(b)
            a, b = _top1_margin(s_t2c)
            t_top_t.append(a)
            t_margin_t.append(b)
            s_top_i.append(_top1_margin(s_uc)[0])
            s_top_t.append(_top1_margin(s_u2c)[0])
    if n_valid == 0:
        return zero, info
    loss = torch.stack(losses).mean()
    with torch.no_grad():
        info.update(
            valid=True, n=n_valid,
            image_mse=sum(img_mse) / n_valid,
            text_mse=sum(txt_mse) / n_valid,
            teacher_energy_image=sum(e_img) / n_valid,
            teacher_energy_text=sum(e_txt) / n_valid,
            teacher_top1_image=sum(t for t in t_top_i if t is not None) / n_valid,
            teacher_top1_text=sum(t for t in t_top_t if t is not None) / n_valid,
            student_top1_image=sum(t for t in s_top_i if t is not None) / n_valid,
            student_top1_text=sum(t for t in s_top_t if t is not None) / n_valid,
        )
        margins_i = [t for t in t_margin_i if t is not None]
        margins_t = [t for t in t_margin_t if t is not None]
        if margins_i:
            info["teacher_margin_image"] = sum(margins_i) / len(margins_i)
        if margins_t:
            info["teacher_margin_text"] = sum(margins_t) / len(margins_t)
    return loss, info
