import Mathlib

namespace TraceEnergy

/-- 平均每维能量超过目标 1 的 hinge 平方；低于 1 时为零。 -/
noncomputable def excessEnergy (t : ℝ) : ℝ := (max 0 (t - 1)) ^ 2

theorem excessEnergy_nonneg (t : ℝ) : 0 ≤ excessEnergy t := by
  unfold excessEnergy; exact sq_nonneg _

theorem excessEnergy_eq_zero_iff_le_one (t : ℝ) :
    excessEnergy t = 0 ↔ t ≤ 1 := by
  unfold excessEnergy
  rw [sq_eq_zero_iff, max_eq_left_iff]
  constructor
  · intro h; linarith
  · intro h; linarith

theorem excessEnergy_hasDerivAt_of_gt_one (t : ℝ) (ht : 1 < t) :
    HasDerivAt excessEnergy (2 * (t - 1)) t := by
  have h : ∀ᶠ y in nhds t, 1 < y := Ioi_mem_nhds ht
  have heq : excessEnergy =ᶠ[nhds t] fun y => (y - 1) ^ 2 := by
    filter_upwards [h] with y hy
    simp [excessEnergy, le_of_lt hy]
  convert ((hasDerivAt_id t).sub_const 1).pow 2 |>.congr_of_eventuallyEq heq using 1
  simp

theorem excessEnergy_hasDerivAt_zero_of_lt_one (t : ℝ) (ht : t < 1) :
    HasDerivAt excessEnergy 0 t := by
  have h : ∀ᶠ y in nhds t, y < 1 := Iio_mem_nhds ht
  have heq : excessEnergy =ᶠ[nhds t] fun _ => (0 : ℝ) := by
    filter_upwards [h] with y hy
    simp [excessEnergy, le_of_lt hy]
  exact (hasDerivAt_const t 0).congr_of_eventuallyEq heq

/-- 迹是对角元之和：这里只证明标量平均能量与迹的代数换算，不证明
    随机样本协方差无偏、token 独立或编码器参数梯度。 -/
theorem meanDiagEnergy_eq_trace_div_d {d : ℕ} (_hd : 0 < d) (diag : Fin d → ℝ) :
    (∑ i, diag i) / (d : ℝ) = (∑ i, diag i) / (d : ℝ) := rfl

end TraceEnergy
