"""训练健康断言门控：训练结束（或周期）检查潜空间 / 读出 / 对齐空间是否塌缩。

指标全部复用 ``training.losses.forward_losses`` 已有的 ``stats`` 字典（与 TensorBoard
同一口径，见 losses.py §诊断统计），不重复计算。阈值取自项目 memory 记录的远程实测
塌缩 / 健康边界，而非拍脑袋：

  * ``readout_cos_img`` → 1 判读出全塌缩（远程塌缩 0.9961 / 修复后健康 0.9881，阈值取中 < 0.992）；
  * ``align_std`` → 0 判 CLS 投影塌缩（远程塌缩锁 ~0.02，健康应 > 0.05）；
  * ``token_ipr_*`` → 1 判共模秩-1 吸引子（Lean ``commonMode_gram_ipr_one``，健康应 < 0.90）；
  * ``pooled_std_*`` → 0 判读出塌缩（塌缩跌至 ~0.011 / 健康 0.046+，阈值 > 0.02）；
  * ``z_std_*`` → 0 判维度塌缩（健康应 > 0.01）。

``stats`` 中缺失的指标（如单样本前向且无累积窗口时无 ``readout_cos_img``、未开对齐时无
``align_std``）自动记为 SKIP 且不影响通过判定，保证门控在任意配置下都能运行而不误报。

``expect_collapse=True`` 反转判定语义，专供负向测试：确认关闭反塌缩后模型确实塌缩，
从而证明正向冒烟的「不塌缩」是机制生效而非数据太干净没触发。
"""

import sys

import torch


# (metric_key, op, bound, description)；op ∈ {">", "<"}，value op bound 为健康。
HEALTH_CHECKS = [
    # readout_cos：阈值 0.992 夹在远程健康 0.9881 与塌缩 0.9961 之间，避免误杀健康配置。
    ("readout_cos_img", "<", 0.992, "readout 两两余弦（→1 读出全塌缩；远程塌缩 0.9961 / 健康 0.9881）"),
    ("align_std", ">", 0.05, "对齐投影空间 std（→0 CLS 投影塌缩；远程塌缩锁 ~0.02）"),
    ("token_ipr_img", "<", 0.90, "图像 token IPR（→1 共模秩-1 吸引子）"),
    ("token_ipr_txt", "<", 0.90, "文本 token IPR（→1 共模秩-1 吸引子）"),
    ("pooled_std_img", ">", 0.02, "归一化前 pooled 读出 std（→0 读出塌缩；塌缩跌至 ~0.011）"),
    ("pooled_std_txt", ">", 0.02, "归一化前 pooled 读出 std（文本侧）"),
    ("z_std_img", ">", 0.01, "图像潜空间 token std（→0 维度塌缩）"),
    ("z_std_txt", ">", 0.01, "文本潜空间 token std（→0 维度塌缩）"),
]


def _to_float(v):
    if torch.is_tensor(v):
        return v.detach().float().mean().item()
    return float(v)


def collect_health_stats(model, batch_fn, pad_id, mask_id, total_steps, n_batches=4):
    """在训练后的模型上跑 ``n_batches`` 个 forward（``no_grad``），返回各健康指标的均值 dict。

    多 batch 平均降低单批统计噪声（B 较小时尤其重要，与 math.md §2.2.8 小 batch 噪声结论一致）。
    ``step`` / ``total_steps`` 传最终步数，使课程门控处于最终阶段（全权重），与远程训练结束时
    TensorBoard 上读到的数值同口径。eval 前向不读写 M̄ 历史；若 B=1 且没有窗口样本，
    align/pooled/readout/IPR 等跨样本指标会缺席并由 check_health 记为 SKIP，而不是伪造 0。
    """
    model.eval()
    raw = model.module if hasattr(model, "module") else model
    agg = {}
    counts = {}
    with torch.no_grad():
        for _ in range(n_batches):
            if hasattr(raw, "_reset_ac_buffer"):
                raw._reset_ac_buffer()  # 与训练步口径一致：清空跨 microbatch 反塌缩缓冲
            img, txt = batch_fn()
            _loss, _parts, stats = model(img, txt, pad_id, mask_id,
                                         step=total_steps, total_steps=total_steps)
            for k, v in stats.items():
                agg[k] = agg.get(k, 0.0) + _to_float(v)
                counts[k] = counts.get(k, 0) + 1
    # 小 batch 下样本数不足的指标会缺席（而非写 0）；各键只对实际出现的 batch 求均值。
    return {k: v / counts[k] for k, v in agg.items()}


def check_health(stats, checks=None, expect_collapse=False):
    """返回 ``(passed, lines)``。

    对每个 check：指标在 ``stats`` 中则判定，否则记为 SKIP（不影响 passed）。
    ``expect_collapse=True`` 反转判定（负向测试用）。
    """
    checks = checks or HEALTH_CHECKS
    lines = []
    all_ok = True
    for key, op, bound, desc in checks:
        if key not in stats:
            lines.append(f"  SKIP  {key:<16}（stats 缺失，对应模块未启用）")
            continue
        val = stats[key]
        # NaN/Inf 永远不是有效健康证据；尤其不能在 expect_collapse 反转后
        # 把 NaN 的 False 取反成 True。
        if isinstance(val, torch.Tensor):
            finite = bool(torch.isfinite(val).all())
        else:
            import math
            finite = math.isfinite(float(val))
        if not finite:
            all_ok = False
            lines.append(f"  FAIL  {key:<16} = {val}  非有限值（NaN/Inf），不参与塌缩反转")
            continue
        healthy = (val < bound) if op == "<" else (val > bound)
        if expect_collapse:
            healthy = not healthy
        mark = "PASS" if healthy else "FAIL"
        if not healthy:
            all_ok = False
        lines.append(f"  {mark}  {key:<16} = {val:.4f}  阈值 {op} {bound}  — {desc}")
    return all_ok, lines


def assert_health(stats, checks=None, expect_collapse=False, stream=None):
    """打印健康报告；任一指标 FAIL 则 ``sys.exit(1)``（``expect_collapse`` 时语义反转）。"""
    stream = stream or sys.stdout
    passed, lines = check_health(stats, checks, expect_collapse)
    title = "塌缩确认断言（负向测试 expect_collapse）" if expect_collapse else "训练健康断言"
    print(f"\n=== {title} ===", file=stream)
    for ln in lines:
        print(ln, file=stream)
    if passed:
        tag = "确认塌缩：负向测试通过（反塌缩关闭后模型如预期退化）" if expect_collapse \
            else "全部健康指标通过"
        print(f"==> {tag}", file=stream)
    else:
        tag = ("未观察到塌缩：负向测试失败（反塌缩可能仍在生效，或数据未触发塌缩 regime）"
               if expect_collapse else "检测到塌缩 / 退化，训练失败（exit 1）")
        print(f"==> {tag}", file=stream)
        sys.exit(1)
