/-
流式反馈 = 滚动不动点重规划（§3.6 闭环观测器 + §5 自反馈的「反馈注入点提前到算子迭代中途」）。

对应 math.md 新增小节（流式计算的数学基础）：

    算子迭代 Z^{(k+1)} = Ψ_h(Z^{(k)}) 收缩到不动点 Z*；
    迭代半路收到新指令/反馈 → 创新 e = E(o) - Z^{(k)} → 状态修正 Z^{(k)} ← Z^{(k)} + K·e
    → 隐含模式 h 刷新 → 以修正后 Z^{(k)} 为新初值，重新迭代到新不动点 Z*'。
    每来一次反馈就重规划一次目标不动点 + 到达它的流 = 流式计算。

本文件机械化该图景的两个核心正确性断言（均无 sorry / 无新增公理，纯实数代数）：

1. **命题 A · 滚动重规划不发散（切换序列一致有界）**：
   对任意切换序列 σ、任意初值 z₀，若每个激活算子都满足 0 ≤ a_n ≤ ρ < 1 且 |b_n| ≤ B
   （共享收缩上界 ρ = 谱夹层上界 1-γ，指令有界），则轨迹始终被锁在有界球内：
       |z_n| ≤ |z₀| + B/(1-ρ)。
   关键：对**任意**切换序列成立——即使反馈疯狂打断、不给收敛留时间，也不会跑到无穷远，
   最多在有界球内振荡。这是谱夹层「一族算子一致收缩」的稳定性后果，现有 Lean 只证了
   「固定算子收敛」（reasoner_tendsTo_fixedPoint）与「切换序列的代数表达力」（sdl），
   未证切换系统的有界性——本文件补上流式反馈真正需要的缺口。

2. **命题 B · dwell-time 精度界**：
   固定算子 (a,b)，从 z_start 迭代 N 步的残差 |z_N - z*| = a^N |z_start - z*|（标量版，
   一般赋范空间版已由 LoopedEncoder.affine_iter_error 证明）；结合命题 A 的球界
   |z_start - z*| ≤ 2M，得 |z_N - z*| ≤ ρ^N · 2M。故给定容差 ε > 0，存在驻留步数 N
   使切换后状态落在当前目标不动点的 ε-邻域内——dwell-time 条件排除了命题 A 允许的
   「球内振荡」，保证追踪精度。

边界（诚实标注）：仅覆盖 PSCO 的对角仿射线性骨架（a 为常数）。PsiLayer 瞬态段可选的
非线性残差 r_h(Z) 使 a 依赖 Z，命题 A 的简单归纳界需推广到非线性一致收缩（全局 Lipschitz
常数 ≤ ρ < 1），是 Banach 不动点的标准结果，但切换系统的非线性一致收缩有界性尚未在本项目
形式化。Z 连续性（命题 1 / §3.15）全程保持——推导在连续 ℝ 上，无量化。
-/

import Mathlib
import LeanMath.Reasoning.TemporalHierarchy   -- 复用 fast_decay / persistence_mono（§3.11 谱衰减）

open scoped BigOperators

namespace StreamingFeedback

/-! ## 0. 实数小引理 -/

/-- 三角不等式（自包含，避免依赖具体 mathlib 引理名）。 -/
lemma tri (x y : ℝ) : |x + y| ≤ |x| + |y| := by
  have h1 : x + y ≤ |x| + |y| := by
    have hx : x ≤ |x| := le_abs_self x
    have hy : y ≤ |y| := le_abs_self y
    linarith
  have hnx : -|x| ≤ x := by exact?
  have hny : -|y| ≤ y := by exact?
  have h2 : -(|x| + |y|) ≤ x + y := by linarith
  rw [abs_le]
  exact ⟨h2, h1⟩

/-! ## 1. 单段仿射迭代与不动点 -/

/-- 固定算子 (a, b) 的 N 步迭代：z_{k+1} = a * z_k + b。 -/
def iterAff (a b : ℝ) : ℕ → ℝ → ℝ
  | 0,     z => z
  | k + 1, z => a * iterAff a b k z + b

/-- 不动点 z* = b / (1 - a)（a < 1 ⇒ 1 - a ≠ 0）。实数除法非计算，故标记 noncomputable。 -/
noncomputable def fixedPoint (a b : ℝ) : ℝ := b / (1 - a)

/-- 不动点方程：a * z* + b = z*。 -/
theorem fixedPoint_is_fixed (a b : ℝ) (ha1 : a < 1) :
    a * fixedPoint a b + b = fixedPoint a b := by
  have hne : (1 - a : ℝ) ≠ 0 := by
    intro h
    have : a = 1 := by linarith
    linarith
  simp only [fixedPoint]
  apply (mul_right_inj' hne).mp
  field_simp [hne]
  ring

/-! ## 2. 命题 B（先证，因命题 A 的应用需要它）：残差公式 -/

/-- 残差递推：误差 e_k = z_k - z* 满足 e_{k+1} = a * e_k（不动点抵消）。
    纯线性推论，故由不动点方程 hfp 经 linarith 直接闭合（避免 rw 改写 fixedPoint 内的 b）。 -/
lemma residual_step (a b : ℝ) (z : ℝ) (ha1 : a < 1) :
    (a * z + b) - fixedPoint a b = a * (z - fixedPoint a b) := by
  have hfp : a * fixedPoint a b + b = fixedPoint a b := fixedPoint_is_fixed a b ha1
  linarith [hfp]

/-- **残差公式**：迭代 N 步后 |z_N - z*| = a^N * |z_start - z*|（a ≥ 0）。
    标量版；一般赋范空间版 `z_t - z* = M^t (z_0 - z*)` 已由
    `LoopedEncoder.affine_iter_error` 证明，此处标量独立证明以保持本文件自洽。 -/
theorem iterAff_residual (a b : ℝ) (z0 : ℝ) (ha0 : 0 ≤ a) (ha1 : a < 1) (n : ℕ) :
    |iterAff a b n z0 - fixedPoint a b| = a ^ n * |z0 - fixedPoint a b| := by
  induction n with
  | zero =>
    simp [iterAff]
  | succ n ih =>
    calc
      |iterAff a b (n + 1) z0 - fixedPoint a b|
          = |a * (iterAff a b n z0 - fixedPoint a b)| := by
            rw [iterAff, residual_step a b (iterAff a b n z0) ha1]
      _ = |a| * |iterAff a b n z0 - fixedPoint a b| := by rw [abs_mul]
      _ = a * |iterAff a b n z0 - fixedPoint a b| := by rw [abs_of_nonneg ha0]
      _ = a * (a ^ n * |z0 - fixedPoint a b|) := by rw [ih]
      _ = a ^ (n + 1) * |z0 - fixedPoint a b| := by ring

/-! ## 3. 命题 A：滚动重规划不发散（切换序列一致有界） -/

/-- 滚动重规划轨迹：每步 n 激活算子 (a n, b n)，z_{n+1} = a n * z_n + b n。
    n ↦ (a n, b n) 是任意切换序列（对应「半路随时收到新反馈/新指令」）。 -/
def switchedTraj (a b : ℕ → ℝ) (z0 : ℝ) : ℕ → ℝ
  | 0     => z0
  | n + 1 => a n * switchedTraj a b z0 n + b n

/-- 命题 A 用的关键不等式：ρ * M + B ≤ M，其中 M = |z0| + B/(1-ρ)。
    差为 (ρ-1)*|z0| ≤ 0（ρ ≤ 1）。 -/
lemma bound_recurrence (z0 B ρ : ℝ) (hρ1 : ρ < 1) :
    ρ * (|z0| + B / (1 - ρ)) + B ≤ |z0| + B / (1 - ρ) := by
  have hpos : 0 < 1 - ρ := by linarith
  have heq : ρ * (|z0| + B / (1 - ρ)) + B - (|z0| + B / (1 - ρ)) = (ρ - 1) * |z0| := by
    field_simp [hpos.ne']
    ring
  have hle : (ρ - 1) * |z0| ≤ 0 := by
    have h1 : ρ - 1 ≤ 0 := by linarith
    have h2 : 0 ≤ |z0| := abs_nonneg z0
    exact mul_nonpos_of_nonpos_of_nonneg h1 h2
  have hle2 : ρ * (|z0| + B / (1 - ρ)) + B - (|z0| + B / (1 - ρ)) ≤ 0 := by
    rw [heq]; exact hle
  linarith

/-- **命题 A · 切换序列一致有界**：若每个激活算子 0 ≤ a n ≤ ρ < 1 且 |b n| ≤ B，
    则对任意切换序列与任意初值，|z_n| ≤ |z0| + B/(1-ρ) 恒成立。
    这是流式反馈「不发散」的数学保证：共享收缩上界 ρ（谱夹层 1-γ）让一族算子一致收缩，
    任意切换都不会把状态推到无穷远。 -/
theorem switched_bounded (a b : ℕ → ℝ) (z0 : ℝ)
    (ρ B : ℝ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hB : 0 ≤ B)
    (ha : ∀ n, 0 ≤ a n ∧ a n ≤ ρ)
    (hb : ∀ n, |b n| ≤ B) :
    ∀ n, |switchedTraj a b z0 n| ≤ |z0| + B / (1 - ρ) := by
  set M : ℝ := |z0| + B / (1 - ρ) with hM
  have hM0 : 0 ≤ M := by
    dsimp only [M]
    have hBdiv : 0 ≤ B / (1 - ρ) := by
      apply div_nonneg hB
      linarith
    have h1 : 0 ≤ |z0| := abs_nonneg z0
    linarith
  intro n
  induction n with
  | zero =>
    dsimp only [M]
    have hBdiv : 0 ≤ B / (1 - ρ) := by
      apply div_nonneg hB
      linarith
    have : |z0| ≤ |z0| + B / (1 - ρ) := by linarith
    simpa [switchedTraj] using this
  | succ n ih =>
    have hstep : switchedTraj a b z0 (n + 1) = a n * switchedTraj a b z0 n + b n := by
      rw [switchedTraj]
    rw [hstep]
    have ha0' : 0 ≤ a n := (ha n).1
    have haρ : a n ≤ ρ := (ha n).2
    have hbb : |b n| ≤ B := hb n
    calc
      |a n * switchedTraj a b z0 n + b n|
          ≤ |a n * switchedTraj a b z0 n| + |b n| := tri (a n * switchedTraj a b z0 n) (b n)
      _ = |a n| * |switchedTraj a b z0 n| + |b n| := by rw [abs_mul]
      _ = a n * |switchedTraj a b z0 n| + |b n| := by rw [abs_of_nonneg ha0']
      _ ≤ a n * M + B := by gcongr <;> linarith
      _ ≤ ρ * M + B := by
        have hleM : a n * M ≤ ρ * M := mul_le_mul_of_nonneg_right haρ hM0
        exact add_le_add hleM (le_refl B)
      _ ≤ M := by
        dsimp only [M] at *
        exact bound_recurrence z0 B ρ hρ1

/-! ## 4. 命题 B 的应用：dwell-time 精度界与驻留步数存在性 -/

/-- **dwell-time 精度界**：若状态 z_start 与目标不动点 z* 都在半径 M 的球内
    （由命题 A，重规划前的任意状态都满足），则切换到新算子 (a, b) 后迭代 N 步，
    残差 |z_N - z*| ≤ ρ^N · 2M。即给收敛留够 N 步，就能把状态拉到当前目标不动点附近。 -/
theorem dwell_precision (a b z_start : ℝ) (ha0 : 0 ≤ a) (ha1 : a < 1)
    (ρ M : ℝ) (haρ : a ≤ ρ) (hM0 : 0 ≤ M)
    (hz : |z_start| ≤ M) (hfp : |fixedPoint a b| ≤ M) (N : ℕ) :
    |iterAff a b N z_start - fixedPoint a b| ≤ ρ ^ N * (2 * M) := by
  have hres : |iterAff a b N z_start - fixedPoint a b|
      = a ^ N * |z_start - fixedPoint a b| := iterAff_residual a b z_start ha0 ha1 N
  rw [hres]
  have hneg : |-(fixedPoint a b)| = |fixedPoint a b| := by rw [abs_neg]
  have hsub : z_start - fixedPoint a b = z_start + (-(fixedPoint a b)) := by ring
  have hdiff : |z_start - fixedPoint a b| ≤ 2 * M := by
    calc
      |z_start - fixedPoint a b|
          = |z_start + (-(fixedPoint a b))| := by rw [hsub]
      _ ≤ |z_start| + |-(fixedPoint a b)| := tri z_start (-(fixedPoint a b))
      _ = |z_start| + |fixedPoint a b| := by rw [hneg]
      _ ≤ M + M := by linarith
      _ = 2 * M := by ring
  have ha0ρ : 0 ≤ a := ha0
  have haρpow : a ^ N ≤ ρ ^ N := TemporalHierarchy.persistence_mono a ρ ha0ρ haρ N
  have h1 : a ^ N * |z_start - fixedPoint a b| ≤ a ^ N * (2 * M) := by
    gcongr
  have h2M0 : 0 ≤ 2 * M := by linarith
  have h2 : a ^ N * (2 * M) ≤ ρ ^ N * (2 * M) := by
    exact mul_le_mul_of_nonneg_right haρpow h2M0
  calc
    a ^ N * |z_start - fixedPoint a b| ≤ a ^ N * (2 * M) := h1
    _ ≤ ρ ^ N * (2 * M) := h2

/-- **驻留步数存在性**：对任意容差 0 < ε < 2M，存在 N 使 ρ^N · 2M < ε。
    即总能选到足够长的 dwell-time 把残差压到 ε 以下（由 ρ^N → 0，fast_decay）。
    这给出「切换频率上界」：只要两次重规划间隔 ≥ N，追踪精度就 ≤ ε。 -/
theorem exists_dwell (ρ : ℝ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (M : ℝ) (ε : ℝ) (hε : 0 < ε) (hε2 : ε < 2 * M) :
    ∃ N : ℕ, ρ ^ N * (2 * M) < ε := by
  have hMpos : 0 < 2 * M := by linarith
  have hlim0 : Filter.Tendsto (fun n : ℕ => ρ ^ n) Filter.atTop (nhds (0 : ℝ)) :=
    TemporalHierarchy.fast_decay ρ hρ0 hρ1
  have hlimM : Filter.Tendsto (fun n : ℕ => (2 * M) * ρ ^ n) Filter.atTop (nhds ((2 * M) * (0 : ℝ))) :=
    hlim0.const_mul (2 * M)
  have heq1 : (fun n : ℕ => ρ ^ n * (2 * M)) = fun n : ℕ => (2 * M) * ρ ^ n := by
    funext n; ring
  have hz : (2 * M) * (0 : ℝ) = 0 := by ring
  have hlim : Filter.Tendsto (fun n : ℕ => ρ ^ n * (2 * M)) Filter.atTop (nhds (0 : ℝ)) := by
    simpa [heq1, hz] using hlimM
  rw [Metric.tendsto_atTop] at hlim
  rcases hlim ε hε with ⟨N, hN⟩
  refine ⟨N, ?_⟩
  have h := hN N (by linarith)
  have hnonneg : 0 ≤ ρ ^ N * (2 * M) := by positivity
  have habs : |ρ ^ N * (2 * M)| < ε := by simpa [Real.dist_eq, sub_zero] using h
  rwa [abs_of_nonneg hnonneg] at habs

end StreamingFeedback
