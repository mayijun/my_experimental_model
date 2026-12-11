import Mathlib

/-! # 目标 EMA 的 cosine 调度

对应 `math/active.md` §2.2.31。权重 w(t) = (1 - cos(π t))/2，μ(t)=μ0+(μ1-μ0)w(t)。
本文件验证 w∈[0,1]、w 在 [0,1] 单调不减、端点 w(0)=0、w(1)=1，以及
μ0≤μ1 时 μ0≤μ(t)≤μ1。不验证训练收益、EMA 目标漂移或反塌缩。
-/

namespace EmaCosineSchedule

noncomputable def w (t : ℝ) : ℝ := (1 - Real.cos (Real.pi * t)) / 2

theorem w_nonneg {t : ℝ} : 0 ≤ w t := by
  unfold w
  apply div_nonneg
  · have h : Real.cos (Real.pi * t) ≤ 1 := Real.cos_le_one _
    linarith
  · norm_num

theorem w_le_one {t : ℝ} : w t ≤ 1 := by
  unfold w
  rw [div_le_one (by norm_num : (0 : ℝ) < 2)]
  have h : -1 ≤ Real.cos (Real.pi * t) := Real.neg_one_le_cos _
  linarith

theorem w_zero : w 0 = 0 := by
  unfold w
  simp

theorem w_one : w 1 = 1 := by
  unfold w
  have hpi : Real.cos Real.pi = -1 := Real.cos_pi
  rw [mul_one, hpi]
  norm_num

theorem w_monotone {a b : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) (hb : b ≤ 1) :
    w a ≤ w b := by
  unfold w
  have hpa : 0 ≤ Real.pi * a := mul_nonneg Real.pi_pos.le ha
  have hpb : Real.pi * b ≤ Real.pi := by nlinarith [Real.pi_pos, hb]
  have hpab : Real.pi * a ≤ Real.pi * b := by nlinarith [Real.pi_pos, hab]
  have hcos : Real.cos (Real.pi * b) ≤ Real.cos (Real.pi * a) :=
    Real.cos_le_cos_of_nonneg_of_le_pi hpa hpb hpab
  nlinarith

/-- μ0≤μ1 时，调度值始终位于 [μ0, μ1]。 -/
theorem mu_bounds {mu0 mu1 t : ℝ} (h : mu0 ≤ mu1) :
    mu0 ≤ mu0 + (mu1 - mu0) * w t ∧ mu0 + (mu1 - mu0) * w t ≤ mu1 := by
  have h0 := w_nonneg (t := t)
  have h1 := w_le_one (t := t)
  constructor <;> nlinarith

end EmaCosineSchedule
