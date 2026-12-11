"""逐样本跨模态教师蒸馏（math/active.md §2.2.20；默认关闭）。

两个无 bias 线性适配器把学生 pooled Z 映射到另一模态的冻结 SigLIP2 pooler
方向，用逐样本余弦损失监督。只读 pooled Z，不接回 decoder、reader 或生成
路径；教师始终 stop-gradient，适配器只在损失侧使用。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossPoolDistill(nn.Module):
    """image→text、text→image 两个线性适配器；B=1 逐样本有定义。"""

    def __init__(self, dim, image_teacher_dim, text_teacher_dim):
        super().__init__()
        self.image_to_text = nn.Linear(dim, text_teacher_dim, bias=False)
        self.text_to_image = nn.Linear(dim, image_teacher_dim, bias=False)

    def forward(self, pool_i, pool_t, teacher_i, teacher_t, valid, eps=1e-6,
                student_mean_i=None, student_mean_t=None,
                teacher_mean_i=None, teacher_mean_t=None):
        """返回 `(loss, info)`。

        pool_i/pool_t: `[B,d]` masked pooled Z，保留梯度。
        teacher_i/teacher_t: `[B,D_i]`/`[B,D_t]` 冻结 SigLIP pooler。
        valid: `[B]` bool，配对有效位；空集合返回连接适配器与输入的精确零。
        student_mean_*/teacher_mean_*: 可选的 detached 运行均值（M̄ 缓冲区）。
        给定时先做中心化，避免适配器只学习教师/学生的共模均值；这是
        B=1 下估计样本身份的必要条件。无均值时退化为未中心化 CPD。
        """
        if pool_i.ndim != 2 or pool_t.ndim != 2:
            raise ValueError("cross_pool_distill 需要 [B,d] 的 pooled Z")
        if teacher_i.ndim != 2 or teacher_t.ndim != 2:
            raise ValueError("cross_pool_distill 需要 [B,D] 的教师行")
        B = int(pool_i.size(0))
        if pool_t.size(0) != B or teacher_i.size(0) != B or teacher_t.size(0) != B:
            raise ValueError("cross_pool_distill 要求学生/教师 batch 一致")
        valid = valid.to(device=pool_i.device, dtype=torch.bool)
        n = int(valid.sum())
        zero = (pool_i.sum() + pool_t.sum() + self.image_to_text.weight.sum()
                + self.text_to_image.weight.sum()) * 0.0
        centered = all(x is not None for x in (
            student_mean_i, student_mean_t, teacher_mean_i, teacher_mean_t))
        info = {
            "valid": False, "n": n, "centered": centered,
            "image_cos": None, "text_cos": None,
            "image_cos_mean": None, "text_cos_mean": None,
        }
        if n == 0:
            return zero, info

        # 归一化输入去掉径向尺度；余弦损失本身对正缩放不变。适配器输出
        # 保持未归一化，F.cosine_similarity 内部处理。中心化先于归一化：
        # B=1 无法用 batch 均值，调用方传 M̄/EMA 运行均值。
        pi = pool_i.float()
        pt = pool_t.float()
        ti_raw = teacher_i.detach().float()
        tt_raw = teacher_t.detach().float()
        if centered:
            pi = pi - student_mean_i.float().unsqueeze(0)
            pt = pt - student_mean_t.float().unsqueeze(0)
            ti_raw = ti_raw - teacher_mean_i.float().unsqueeze(0)
            tt_raw = tt_raw - teacher_mean_t.float().unsqueeze(0)
        ui = F.normalize(pi, dim=-1, eps=float(eps))
        ut = F.normalize(pt, dim=-1, eps=float(eps))
        ti = F.normalize(ti_raw, dim=-1, eps=float(eps))
        tt = F.normalize(tt_raw, dim=-1, eps=float(eps))
        pred_t = self.image_to_text(ui)
        pred_i = self.text_to_image(ut)
        cos_t = F.cosine_similarity(pred_t, tt, dim=-1, eps=float(eps))
        cos_i = F.cosine_similarity(pred_i, ti, dim=-1, eps=float(eps))
        loss = 0.5 * ((1.0 - cos_t[valid]).mean() + (1.0 - cos_i[valid]).mean())

        with torch.no_grad():
            mean_t = F.normalize(tt[valid].mean(dim=0), dim=-1, eps=float(eps))
            mean_i = F.normalize(ti[valid].mean(dim=0), dim=-1, eps=float(eps))
            cos_t_mean = F.cosine_similarity(
                pred_t.detach(), mean_t.unsqueeze(0), dim=-1, eps=float(eps))
            cos_i_mean = F.cosine_similarity(
                pred_i.detach(), mean_i.unsqueeze(0), dim=-1, eps=float(eps))
            info.update(
                valid=True,
                image_cos=float(cos_t[valid].mean()),
                text_cos=float(cos_i[valid].mean()),
                image_cos_mean=float(cos_t_mean[valid].mean()),
                text_cos_mean=float(cos_i_mean[valid].mean()),
            )
        return loss, info
