import Mathlib

open Filter Finset
open scoped Topology

/-! # EMA 方差估计量的反塌缩性质（math.md §2.2.8 命题 9 / P3）

形式化「目标固定 =1、估计量用 EMA 平滑」方案的核心代数与极限性质，
并严格区分于被 P2 否定的「自适应目标 = 当前 σ EMA」。

设定（标量逐维版，各维独立）：观测序列 `x : ℕ → ℝ`（每步 microbatch 的逐维方差估计），
初值 `v0 : ℝ`，EMA 递推
  `ema 0 = v0`
  `ema (n+1) = α * x n + (1 - α) * ema n`
对应 math.md 的 `V_t = α·v̂_t + (1-α)·V_{t-1}`（索引平移等价，不改变代数性质）。
-/

namespace EmaVarianceEstimator

variable {α : ℝ} {x : ℕ → ℝ} {v0 : ℝ}

/-- EMA 递推。`ema n` 纳入了观测 `x 0 .. x (n-1)`，`x (n-1)` 是最新观测（权重最高）。 -/
def ema (α : ℝ) (x : ℕ → ℝ) (v0 : ℝ) : ℕ → ℝ
  | 0 => v0
  | n + 1 => α * x n + (1 - α) * ema α x v0 n

/-- ### 9.1 闭式解（纯 ℝ 代数，归纳）
`ema n = α * Σ_{k<n} (1-α)^(n-1-k) * x k + (1-α)^n * v0`。
即 EMA 是观测的指数衰减加权和（最新观测 `x (n-1)` 权重 α，最旧 `x 0` 权重 α(1-α)^(n-1)），
加上一个按 `(1-α)^n` 消失的初值项。 -/
theorem closed_form (α : ℝ) (x : ℕ → ℝ) (v0 : ℝ) (n : ℕ) :
    ema α x v0 n = α * (∑ k ∈ range n, (1 - α)^(n - 1 - k) * x k) + (1 - α)^n * v0 := by
  induction n with
  | zero => simp [ema]
  | succ n ih =>
    have h_main : ∑ k ∈ range (n + 1), (1 - α)^(n - k) * x k =
        x n + (1 - α) * (∑ k ∈ range n, (1 - α)^(n - 1 - k) * x k) := by
      have h_nn : n - n = 0 := by omega
      rw [sum_range_succ, h_nn, pow_zero, one_mul]
      have h_front : ∑ k ∈ range n, (1 - α)^(n - k) * x k =
          ∑ k ∈ range n, (1 - α) * ((1 - α)^(n - 1 - k) * x k) := by
        apply Finset.sum_congr rfl
        intro k hk
        have hkn : k < n := Finset.mem_range.mp hk
        have h_eq : n - k = (n - 1 - k) + 1 := by omega
        rw [h_eq, pow_succ] <;> ring
      rw [h_front, Finset.mul_sum] <;> ring
    calc
      ema α x v0 (n + 1)
        = α * x n + (1 - α) * ema α x v0 n := by rw [ema]
      _ = α * x n + (1 - α) * (α * (∑ k ∈ range n, (1 - α)^(n - 1 - k) * x k) + (1 - α)^n * v0) := by rw [ih]
      _ = α * (x n + (1 - α) * (∑ k ∈ range n, (1 - α)^(n - 1 - k) * x k)) + (1 - α)^(n + 1) * v0 := by ring
      _ = α * (∑ k ∈ range (n + 1), (1 - α)^(n - k) * x k) + (1 - α)^(n + 1) * v0 := by rw [h_main]

/-- ### 9.2 权重归一化
`α * Σ_{k<n} (1-α)^k = 1 - (1-α)^n`，故 `ema n` 中观测部分的权重和
（在 `n→∞` 时）趋于 1；EMA 是观测的凸组合。 -/
theorem weight_sum_one (α : ℝ) (n : ℕ) :
    α * (∑ k ∈ range n, (1 - α)^k) = 1 - (1 - α)^n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, pow_succ]
    ring_nf at ih ⊢
    linarith

/-- ### 9.2 初值项消失
若 `|1-α| < 1`（即 `0 < α < 2`，应用中 `α ∈ (0,1]`），则初值项 `(1-α)^n * v0 → 0`。
这是 EMA「渐进无偏、忘记初值」的形式化。 -/
theorem init_term_tendsto_zero (α : ℝ) (v0 : ℝ) (h : |1 - α| < 1) :
    Tendsto (fun n : ℕ => (1 - α)^n * v0) atTop (𝓝 0) := by
  have hpow : Tendsto (fun n : ℕ => (1 - α)^n) atTop (𝓝 0) := by
    simpa using h
  have hmul := hpow.const_mul v0
  simpa [mul_comm] using hmul

/-- ### 9.3 稳态方差衰减因子的代数内核
权重平方和 `Σ_{k<n} ((1-α)^2)^k` 收敛到 `1 / (1 - (1-α)^2) = 1 / (α * (2 - α))`。
结合独立观测方差可加性（mathlib `ProbabilityTheory`，与命题 B 引用 Chebyshev 同方式），
得稳态 `Var(V_t) → γ² * α/(2-α)`，即 EMA 把瞬时估计的方差降到 `α/(2-α)` 倍。
注意这是「标量估计量的噪声降低」，不依赖拼接样本成 buffer；它本身不是矩阵 M̄
总协方差或跨编码器摘要的“无陈旧掩盖”证明。 -/
theorem weight_sq_sum_tendsto (α : ℝ) (h : |1 - α| < 1) :
    Tendsto (fun n : ℕ => ∑ k ∈ range n, ((1 - α)^2)^k) atTop
      (𝓝 (1 / (1 - (1 - α)^2))) := by
  set r : ℝ := (1 - α)^2 with hr
  have hnorm : ‖r‖ < 1 := by
    rw [hr]
    have h_nonneg : 0 ≤ ‖1 - α‖ := norm_nonneg (1 - α)
    have h_lt : ‖1 - α‖ < 1 := by simpa [abs_eq] using h
    have h2 : ‖(1 - α)^2‖ = ‖1 - α‖ * ‖1 - α‖ := by
      rw [pow_two, norm_mul]
    rw [h2]
    nlinarith
  have hsum : HasSum (fun k : ℕ => r ^ k) (1 / (1 - (1 - α)^2)) := by
    have hs : HasSum (fun k : ℕ => r ^ k) (1 - r)⁻¹ := hasSum_geometric_of_norm_lt_one hnorm
    have hgoal : (1 - r)⁻¹ = 1 / (1 - (1 - α)^2) := by
      rw [hr]
      field_simp
    rw [hgoal] at hs
    exact hs
  exact hsum.tendsto_sum_nat

/-- ### 9.4 固定目标非恒零
取观测恒为 0、初值 0：`ema (1/2) 0 0 0 = 0`，固定目标损失 `(0 - 1)^2 = 1 ≠ 0`。
故固定目标 `(V - 1)^2` **不恒为零**，能区分塌缩态（V≈0，损失≈1）与健康态（V≈1，损失≈0）。
这是它与被 P2 否定的自适应目标的本质区别。 -/
theorem fixed_target_nonzero :
    ∃ (x : ℕ → ℝ) (v0 : ℝ) (n : ℕ), (ema (1 / 2 : ℝ) x v0 n - 1)^2 ≠ 0 := by
  use fun (_ : ℕ) => (0 : ℝ), (0 : ℝ), (0 : ℕ)
  norm_num [ema]

/-- ### 9.4 自适应目标恒零（P2 标量版复述）
自适应目标损失 `f(v) = (v - v)^2` 恒等于 0，且在任意点导数为 0。
完全丧失塌缩分离信号与逃逸梯度——这正是 P2 拒绝「目标 = 当前 σ EMA」的形式化理由。 -/
theorem adaptive_target_vanishes (x : ℝ) :
    (fun v : ℝ => (v - v)^2) x = 0 ∧
    HasDerivAt (fun v : ℝ => (v - v)^2) 0 x := by
  have h₀ : (fun v : ℝ => (v - v)^2) = fun (_ : ℝ) => (0 : ℝ) := by
    funext v; ring
  rw [h₀]
  exact ⟨by simp, by simpa using hasDerivAt_const x (0 : ℝ)⟩

/-- ### 9.5 对当前观测的梯度非零
把上一步 EMA `V_{t-1}` 视为常数 `c`（detach，不回传梯度），则
`V(t) = α * t + (1-α) * c`，固定目标损失 `(V(t) - 1)^2` 对当前观测 `t` 的导数为
`2 * α * (α * x + (1-α) * c - 1) = 2α(V_t - 1)`。
只要 `α > 0` 且 `V_t ≠ 1`，导数非零——EMA 平滑后只要真值未达目标，梯度持续作用。
（诚实边界：这是对「估计量观测」的灵敏度；单样本梯度在全塌缩时仍消失，由 align_var hinge 兜底。） -/
theorem grad_sensitivity (α c x : ℝ) :
    HasDerivAt (fun t : ℝ => (α * t + (1 - α) * c - 1)^2)
      (2 * α * (α * x + (1 - α) * c - 1)) x := by
  let g : ℝ → ℝ := fun t => α * t + (1 - α) * c - 1
  have hg : HasDerivAt g α x := by
    have h1 := HasDerivAt.add ((hasDerivAt_id x).const_mul α) (hasDerivAt_const x ((1 - α) * c - 1))
    convert h1 using 1
    · funext t; simp; ring
    · ring
  have hmul : HasDerivAt (fun t : ℝ => g t * g t) (α * g x + g x * α) x :=
    HasDerivAt.mul hg hg
  convert hmul using 1
  · funext t; simp only [g]; rw [pow_two]
  · simp only [g]; ring

end EmaVarianceEstimator
