import Mathlib

/-!
# C195c: SSM scan-branch residual scaling

The SSM block update is `x + scan(norm(x)) + mlp(norm(x))`.  C195c introduces a
scalar `α ∈ [0,1]` on the scan branch.  These lemmas cover the finite prefix
recurrence algebra only:

* scaling the scan branch by `α` is equivalent to scaling its input sequence;
* `α = 0` removes the scan contribution exactly;
* the amplitude of the scaled contribution is non-increasing in `α`.

They do not formalize the learned gates, the full block, image quality, PR, or
retrieval.
-/

namespace SSMScanScale

noncomputable section

/-- Zero-initial-state scalar prefix recurrence `s_{n+1} = a_{n+1} s_n + b_{n+1}`. -/
def pref (a b : ℕ → ℝ) : ℕ → ℝ
  | 0 => b 0
  | n + 1 => a (n + 1) * pref a b n + b (n + 1)

/-- Scaling the scan branch by `α` equals scaling its input sequence by `α`. -/
theorem pref_scale (a b : ℕ → ℝ) (α : ℝ) (n : ℕ) :
    pref a (fun k => α * b k) n = α * pref a b n := by
  induction n with
  | zero => simp [pref]
  | succ n ih =>
      simp [pref, ih]
      ring

/-- `α = 0` removes the scan contribution exactly. -/
theorem scan_zero (x s : ℝ) : x + 0 * s = x := by
  ring

/-- For `α ∈ [0,1]`, the scaled contribution has no larger amplitude. -/
theorem scan_scale_abs_le (α s : ℝ) (h0 : 0 ≤ α) (h1 : α ≤ 1) :
    |α * s| ≤ |s| := by
  have hα : |α| ≤ 1 := by
    rw [abs_of_nonneg h0]
    exact h1
  calc
    |α * s| = |α| * |s| := abs_mul α s
    _ ≤ 1 * |s| := mul_le_mul_of_nonneg_right hα (abs_nonneg s)
    _ = |s| := one_mul _

end

end SSMScanScale
