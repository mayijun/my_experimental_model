import Mathlib

/-!
C43: finite algebraic core of subtracting a detached historical mean from
student/teacher pooler vectors.

These lemmas only describe translations, pairwise differences, and arithmetic
means. They do not prove that an EMA estimates the current data mean, that
centering preserves cosine/nearest-neighbour rankings, that residual vectors
are nonzero or learnable, or that cross-modal retrieval/generalization follows.
-/

namespace NativePoolerResidual

noncomputable section

/-- A common translation cancels when the same historical mean is subtracted. -/
theorem residual_translation_cancel (x m c : ℝ) :
    (x + c) - (m + c) = x - m := by
  ring

/-- The difference of two residuals is the original difference minus the
difference of their reference means. -/
theorem residual_pair_difference (x y mx my : ℝ) :
    (x - mx) - (y - my) = (x - y) - (mx - my) := by
  ring

/-- Two modalities generally use different references, so no common translation
cancellation or cosine preservation follows from this construction. -/
theorem separate_reference_difference (x y mx my : ℝ) :
    (x - mx) - (y - my) = (x - y) + (my - mx) := by
  ring

/-- Sum of deviations from the arithmetic mean is zero for a finite nonempty
index type. This does not cover EMA or a detached stale reference. -/
theorem sum_sub_mean_eq_zero {N : ℕ} (hN : 0 < N) (x : Fin N → ℝ) :
    ∑ i, (x i - (∑ j, x j) / N) = 0 := by
  simp [Finset.sum_sub_distrib, Finset.sum_const]
  field_simp
  ring

/-- First EMA update with an empty history assigns the current value when the
weight is one; general EMA is a convex combination for `0 ≤ α ≤ 1`. -/
theorem first_ema_assigns (x : ℝ) : (1 : ℝ) * x = x := by
  ring

theorem ema_convex_bounds (old current α : ℝ)
    (hα₀ : 0 ≤ α) (hα₁ : α ≤ 1)
    (ho₀ : 0 ≤ old) (ho₁ : old ≤ 1)
    (hc₀ : 0 ≤ current) (hc₁ : current ≤ 1) :
    0 ≤ (1 - α) * old + α * current ∧
      (1 - α) * old + α * current ≤ 1 := by
  constructor
  · nlinarith [mul_nonneg (sub_nonneg.mpr hα₁) ho₀, mul_nonneg hα₀ hc₀]
  · nlinarith [mul_nonneg (sub_nonneg.mpr hα₁) (sub_nonneg.mpr ho₁),
      mul_nonneg hα₀ (sub_nonneg.mpr hc₁)]

end

end NativePoolerResidual
