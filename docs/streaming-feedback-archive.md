# 流式计算（滚动不动点重规划）—— 归档记录

> **状态**：数学推导完成 + Lean 机械化验证通过（零 sorry、零新增公理）。**代码实现暂停**（用户决定暂不实现）。本文件记录结论、产物、未实现项与未来重启入口，供后续恢复时直接接续。
>
> **归档日期**：2026-11-30

---

## 1. 背景与定义

用户提出：流式处理本质上是一种反馈模式——当算子往某个不动点收敛的 flow 半路上，收到新的指令或反馈，基于当前算子所在位置，重算一次新的不动点和到达它所需的 flow，就是流式计算。

经数学形式化，这个定义立得住，且精确对应 [math.md](../math.md) §3.6 闭环观测器 + §5 自反馈的「**反馈注入点提前到算子迭代中途**」。本质是 $Z$ 空间上的滚动时域控制（receding-horizon MPC）。

**关键区分**：流式发生在 **§3 推理算子的迭代流**（Flow B：$Z^{(k+1)}=\Psi_h(Z^{(k)})\to Z^*$）上，而非 §4 解码生成流（Flow A：Flow Matching 去噪 $z_1$）。二者是不同数学对象。

---

## 2. 推导结论（已在 math.md §3.16 落地）

### 命题 A · 滚动重规划不发散（切换序列一致有界）

对任意切换序列 $\sigma$、任意初值，若每个激活算子 $0\le a_n\le\rho<1$（共享收缩上界 = 谱夹层上界 $1-\gamma$）且 $|b_n|\le B$，则

$$|z_n|\le |z_0|+\frac{B}{1-\rho}\qquad\forall n\in\mathbb N.$$

**意义**：即使反馈疯狂打断、不给收敛留时间，状态也不会发散，最多在有界球内振荡。这是谱夹层「一族算子一致收缩」的稳定性后果。

### 命题 B · 残差公式与 dwell-time 精度界

固定算子迭代 $N$ 步的残差 $|z_N-z^*|=a^N|z_{\text{start}}-z^*|\le\rho^N\cdot 2M$。由 $\rho^N\to0$，对任意 $\varepsilon>0$ 存在驻留步数 $N$ 使残差 $<\varepsilon$——给切换频率加一个下界（dwell-time）就排除球内振荡，保证追踪精度。

### 契约核对（AGENTS 规则，全部不违反）

- $Z$ 保持连续、不引入语义量化瓶颈（命题 1 / §3.15）：全程连续 $\mathbb R$，反馈经 $E$ 编码后注入。
- 反塌缩（§2.9/§3.10）：换 $b$ ⇒ 换不动点，重规划不空转。
- 收缩 / 不动点收敛（§3.7.3 谱夹层）：前提 $a<1$ 由 `make_contractive_a` 结构保证。

### 诚实边界（未覆盖）

- 仅覆盖 PSCO 的**对角仿射线性骨架**（$a$ 为常数）。`PsiLayer` 瞬态段可选的非线性残差 $r_h(Z)$ 使 $a$ 依赖 $Z$，命题 A 需推广到非线性一致收缩（全局 Lipschitz $\le\rho<1$），尚未形式化。
- 命题 A 只保证**有界**（不发散），不保证收敛——要收敛需命题 B 的 dwell-time。

---

## 3. 已完成产物（可核实证据）

| 产物 | 位置 | 状态 |
|---|---|---|
| 数学推导 + 契约核对 + 边界 | [math.md §3.16](../math.md) | ✅ 已写入 |
| Lean 形式化（命题 A/B，无 sorry） | [lean-math/LeanMath/StreamingFeedback.lean](../lean-math/LeanMath/Reasoning/StreamingFeedback.lean) | ✅ 已创建 |
| 主入口注册 | [lean-math/LeanMath.lean](../lean-math/LeanMath.lean) | ✅ 已 import |
| 构建验证 | `cd lean-math && lake build` | ✅ 通过（0 errors，18310 jobs） |

**StreamingFeedback.lean 中的定理**：
- `switched_bounded` — 命题 A（任意切换序列一致有界）
- `iterAff_residual` — 残差公式 $|z_N-z^*|=a^N|z_0-z^*|$
- `dwell_precision` — 追踪精度界 $|z_N-z^*|\le\rho^N\cdot 2M$
- `exists_dwell` — 驻留步数存在性

**复用的既有结论**（非新增）：`reasoner_tendsTo_fixedPoint`（固定算子收敛，§3.10）、`fixedPoint_diff_b_diff_fp`（反塌缩，§3.10）、`LoopedEncoder.affine_iter_error`（赋范空间残差）、`fast_decay` / `persistence_mono`（谱衰减，§3.11）。本次新增的是**切换系统的稳定性**与 **dwell-time 可实现性**。

---

## 4. 未实现项（暂停原因：用户决定暂不实现）

当前代码 `PsiLayer.forward`（[model/operator.py](../model/operator.py)）是**开环一次性到不动点**：

- $h=H(z)$ 只在入口推断一次，迭代中途不刷新；
- 渐近段用并行扫描（O(log N)）一次算出 $Z^*$，**中间态 $Z^{(k)}$ 不暴露、不可被打断**；
- 没有观测器增益 $K$、没有反馈注入点（§3.6 标注 plan P8 未实现，§5 自反馈在 [inference/run.py](../inference/run.py) 里无路径）。

因此「算子 flow 半路收到反馈 → 重算不动点」目前无法在代码层触发。

---

## 5. 未来重启入口（恢复时从这里继续）

要落地流式反馈，按以下阶段推进（每阶段对照 [math.md](../math.md) 验证，先 CPU tiny 档）：

### 阶段 1 · 数学冒烟（不改模型结构契约）

给 `PsiLayer` 加 `iterate(z, n_steps, feedback_cb=None)` 接口：逐步暴露 $Z^{(k)}$，注入合成反馈 $e$。在 tiny 档验证三件事：
1. 不动点随反馈切换且不塌缩（spread $>0$）—— 对应 `fixedPoint_diff_b_diff_fp`；
2. $Z$ 路径连续、不破坏梯度—— 对应命题 1 / §3.15；
3. 整体不发散—— 对应命题 A（`switched_bounded`）。

### 阶段 2 · 接通 §3.6 观测器

反馈来自真实观测 $E(o)$，加观测器增益 $K$，$h$ 随新观测刷新。验证创新 $e$ 的统计（命题 8：模型充分时 $e$ 近白噪声）。

### 阶段 3 · 滚动时域调度

用命题 B 的 dwell-time（`exists_dwell`）定反馈频率下界，验证重规划稳定性。

### 阶段 4 · GPU 规模化

分段扫描 + 状态缓存做高效化，接入机器人观测流。

### 前置条件 / 注意事项

- 恢复时先重新跑 `cd lean-math && lake build` 确认 Lean 证明仍通过；
- 任何模型结构改动（阶段 2 起）必须先对照 [math.md](../math.md) §2/§3 说明对应公式与前提是否仍满足（AGENTS.md 规则）；
- 非线性残差 $r_h(Z)$ 的一致收缩有界性是当前未形式化边界，阶段 1 冒烟若要覆盖非线性瞬态段，需先补 Lean 证明。

---

## 6. 恢复速查

- 数学依据：[math.md §3.16](../math.md)
- Lean 证明：[lean-math/LeanMath/StreamingFeedback.lean](../lean-math/LeanMath/Reasoning/StreamingFeedback.lean)
- 算子现状：[model/operator.py](../model/operator.py) `PsiLayer.forward`（开环，需加可中断接口）
- 构建命令：`cd lean-math && lake build`
