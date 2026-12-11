"""教师锚定的跨模态 Gram 对齐（math/active.md §2.2.19；默认关闭）。

只处理每条配对样本的 masked pooled Z，不把 pooled 向量接回 decoder、reader
或生成路径。教师 Gram 来自冻结 SigLIP2 pooler，始终 stop-gradient；窗口内
历史学生行由调用方 detach，当前块保留梯度。
"""

import torch
import torch.nn.functional as F


def _top1_and_margin(sim):
    """有限方阵的 i2t/t2i top-1 与 own−other 均值；只用于日志。"""
    n = int(sim.size(0))
    labels = torch.arange(n, device=sim.device)
    i2t = (sim.argmax(dim=1) == labels).float().mean()
    t2i = (sim.argmax(dim=0) == labels).float().mean()
    own = sim.diag()
    other = (sim.sum(dim=1) - own) / max(n - 1, 1)
    return float(i2t), float(t2i), float((own - other).mean())


def teacher_cross_gram_loss(rows_i, rows_t, teacher_i, teacher_t, *,
                            current_count, min_pairs=2, eps=1e-6):
    """返回 `(loss, info)`。

    rows_i/rows_t: `[G,d]`，同一窗口的配对 pooled Z；历史行已 detach，末尾
    `current_count` 行来自当前 microbatch 且保留梯度。
    teacher_i/teacher_t: `[G,D_i]`/`[G,D_t]`，冻结 SigLIP2 pooler，调用方已
    detach。

    `G<max(2,min_pairs)` 或当前块为空时返回连接输入的精确零并标记 invalid；
    `G=1` 没有 off-diagonal 排序压力，必须由调用方旁路。损失是逐条目平方
    误差均值，教师和学生 Gram 都先做逐行 L2 归一化。
    """
    if rows_i.ndim != 2 or rows_t.ndim != 2:
        raise ValueError("teacher_cross_gram 需要 [G,d] 的学生行")
    if teacher_i.ndim != 2 or teacher_t.ndim != 2:
        raise ValueError("teacher_cross_gram 需要 [G,D] 的教师行")
    G = int(rows_i.size(0))
    if rows_t.size(0) != G or teacher_i.size(0) != G or teacher_t.size(0) != G:
        raise ValueError("teacher_cross_gram 要求学生/教师窗口行数一致")
    if rows_i.size(1) != rows_t.size(1):
        raise ValueError("学生 image/text pooled 维度必须一致")

    zero = rows_i.sum() * 0.0 + rows_t.sum() * 0.0
    info = {
        "valid": False, "g": G, "current_g": int(current_count),
        "mse": 0.0, "current_mse": 0.0,
        "teacher_i2t_top1": None, "teacher_t2i_top1": None,
        "student_i2t_top1": None, "student_t2i_top1": None,
        "teacher_own_minus_other": None, "student_own_minus_other": None,
    }
    if G < max(2, int(min_pairs)) or int(current_count) <= 0:
        return zero, info

    ui = F.normalize(rows_i.float(), dim=-1, eps=float(eps))
    ut = F.normalize(rows_t.float(), dim=-1, eps=float(eps))
    ti = F.normalize(teacher_i.detach().float(), dim=-1, eps=float(eps))
    tt = F.normalize(teacher_t.detach().float(), dim=-1, eps=float(eps))
    sim_u = ui @ ut.t()
    sim_t = ti @ tt.t()
    diff = sim_u - sim_t
    loss = diff.square().mean()

    with torch.no_grad():
        cur = slice(max(G - int(current_count), 0), G)
        t_i2t, t_t2i, t_margin = _top1_and_margin(sim_t)
        s_i2t, s_t2i, s_margin = _top1_and_margin(sim_u)
        info.update(
            valid=True,
            mse=float(loss.detach()),
            current_mse=float(diff[cur, cur].square().mean()),
            teacher_i2t_top1=t_i2t,
            teacher_t2i_top1=t_t2i,
            student_i2t_top1=s_i2t,
            student_t2i_top1=s_t2i,
            teacher_own_minus_other=t_margin,
            student_own_minus_other=s_margin,
        )
    return loss, info
