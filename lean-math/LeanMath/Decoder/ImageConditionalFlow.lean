import Mathlib

/-! # C161：图像 patch 条件 flow 的有限代数核心

只覆盖直线路径、逐坐标速度、有限正权重平方误差的均值最优，以及空有效集合
的零损失约定。不覆盖概率条件期望、连续分布 CFM 收敛、训练后的网络、ODE
离散误差、样本质量、语义接地或独立噪声的一般互信息命题。 -/

namespace ImageConditionalFlow

open Finset

/-- 有限坐标的直线插值 `y_t=(1-t)ξ+ty`。 -/
noncomputable def path {k : ℕ} (noise target : Fin k → ℝ) (t : ℝ) : Fin k → ℝ :=
  fun i => (1 - t) * noise i + t * target i

theorem path_zero {k : ℕ} (noise target : Fin k → ℝ) :
    path noise target 0 = noise := by
  funext i
  simp [path]

theorem path_one {k : ℕ} (noise target : Fin k → ℝ) :
    path noise target 1 = target := by
  funext i
  simp [path]

/-- 每个坐标的路径导数都是 `target i-noise i`。 -/
theorem path_hasDerivAt {k : ℕ} (noise target : Fin k → ℝ) (t : ℝ) (i : Fin k) :
    HasDerivAt (fun s : ℝ => path noise target s i) (target i - noise i) t := by
  have h : (fun s : ℝ => path noise target s i)
      = fun s => noise i + s * (target i - noise i) := by
    funext s
    simp [path]
    ring
  rw [h]
  simpa [mul_comm] using
    ((hasDerivAt_id t).mul_const (target i - noise i)).const_add (noise i)

/-- 有限标量 outcome 的加权平方和。向量坐标可逐项应用同一结论。 -/
noncomputable def weightedMSE {n : ℕ} (w u : Fin n → ℝ) (v : ℝ) : ℝ :=
  ∑ i, w i * (v - u i) ^ 2

noncomputable def weightedMean {n : ℕ} (w u : Fin n → ℝ) : ℝ :=
  (∑ i, w i * u i) / (∑ i, w i)

/-- 相对加权均值的方差分解；不要求权重非负，但均值分母必须非零。 -/
theorem weightedMSE_eq_mean_add {n : ℕ} (w u : Fin n → ℝ)
    (hden : ∑ i, w i ≠ 0) (v : ℝ) :
    weightedMSE w u v =
      weightedMSE w u (weightedMean w u)
        + (v - weightedMean w u) ^ 2 * ∑ i, w i := by
  let μ := weightedMean w u
  have hμ : μ * (∑ i, w i) = ∑ i, w i * u i := by
    dsimp [μ, weightedMean]
    field_simp [hden]
  have hcross : ∑ i, w i * (u i - μ) = 0 := by
    calc
      ∑ i, w i * (u i - μ) = (∑ i, w i * u i) - μ * ∑ i, w i := by
        rw [show μ * ∑ i, w i = ∑ i, μ * w i from Finset.mul_sum _ _ _]
        rw [← sum_sub_distrib]
        apply sum_congr rfl
        intro i _
        ring
      _ = 0 := by rw [hμ]; ring
  have hpoint (i : Fin n) :
      w i * (v - u i) ^ 2 =
        w i * (v - μ) ^ 2 + w i * (μ - u i) ^ 2
          + 2 * (v - μ) * (w i * (μ - u i)) := by
    ring
  calc
    weightedMSE w u v = ∑ i, (w i * (v - μ) ^ 2
        + w i * (μ - u i) ^ 2 + 2 * (v - μ) * (w i * (μ - u i))) := by
      apply sum_congr rfl
      intro i _
      exact hpoint i
    _ = (∑ i, w i * (v - μ) ^ 2) + (∑ i, w i * (μ - u i) ^ 2)
        + 2 * (v - μ) * ∑ i, w i * (μ - u i) := by
      rw [sum_add_distrib, sum_add_distrib]
      have htwo : ∑ i, 2 * (v - μ) * (w i * (μ - u i))
          = 2 * (v - μ) * ∑ i, w i * (μ - u i) := by
        rw [← Finset.mul_sum]
      rw [htwo]
    _ = weightedMSE w u μ + (v - μ) ^ 2 * ∑ i, w i
        + 2 * (v - μ) * ∑ i, w i * (μ - u i) := by
      simp only [weightedMSE]
      rw [show (v - μ) ^ 2 * ∑ i, w i = ∑ i, w i * (v - μ) ^ 2 by
        calc
          (v - μ) ^ 2 * ∑ i, w i = ∑ i, (v - μ) ^ 2 * w i := Finset.mul_sum _ _ _
          _ = ∑ i, w i * (v - μ) ^ 2 := by
            apply sum_congr rfl
            intro i _
            ring]
      ring
    _ = weightedMSE w u μ + (v - μ) ^ 2 * ∑ i, w i := by
      have hcross' : ∑ i, w i * (μ - u i) = 0 := by
        calc
          ∑ i, w i * (μ - u i) = -∑ i, w i * (u i - μ) := by
            rw [← sum_neg_distrib]
            apply sum_congr rfl
            intro i _
            ring
          _ = 0 := by rw [hcross]; ring
      rw [hcross']
      ring

/-- 非负权重且总权重为正时，加权均值最小化有限平方和。 -/
theorem weightedMean_minimizes {n : ℕ} (w u : Fin n → ℝ)
    (hw : ∀ i, 0 ≤ w i) (hpos : 0 < ∑ i, w i) (v : ℝ) :
    weightedMSE w u (weightedMean w u) ≤ weightedMSE w u v := by
  rw [weightedMSE_eq_mean_add w u (ne_of_gt hpos) v]
  have hsum : 0 ≤ ∑ i, w i := sum_nonneg fun i _ => hw i
  have hextra : 0 ≤ (v - weightedMean w u) ^ 2 * ∑ i, w i :=
    mul_nonneg (sq_nonneg _) hsum
  linarith

/-- 实现的有限有效集合归一化约定：空集精确为零。 -/
noncomputable def activeMean {n : ℕ} (s : Finset (Fin n)) (loss : Fin n → ℝ) : ℝ :=
  if s = ∅ then 0 else (∑ i ∈ s, loss i) / (s.card : ℝ)

@[simp] theorem activeMean_empty {n : ℕ} (loss : Fin n → ℝ) :
    activeMean (∅ : Finset (Fin n)) loss = 0 := by
  simp [activeMean]

end ImageConditionalFlow
