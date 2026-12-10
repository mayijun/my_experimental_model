import Mathlib

/-! # C139: PAC-gated versus equal-weight token spectral scalar algebra

Only finite scalar loss values and derivatives are covered.  No claim is made
about shared parameters receiving both modality gradients, real autograd,
clipping, Adam, DDP, convergence, anti-collapse, semantic alignment or benefit.
-/

namespace PacSpectralGate

noncomputable section

def pac (p li lt : ℝ) : ℝ := p * li + (1 - p) * lt

def equal (li lt : ℝ) : ℝ := (li + lt) / 2

theorem pac_half_eq_equal (li lt : ℝ) : pac (1 / 2) li lt = equal li lt := by
  simp [pac, equal]
  ring

theorem equal_sub_pac (p li lt : ℝ) :
    equal li lt - pac p li lt = (1 / 2 - p) * (li - lt) := by
  simp [pac, equal]
  ring

theorem text_only_derivative (p dlt : ℝ) :
    (1 / 2 : ℝ) * dlt - (1 - p) * dlt = (p - 1 / 2) * dlt := by
  ring

theorem image_only_derivative (p dli : ℝ) :
    (1 / 2 : ℝ) * dli - p * dli = (1 / 2 - p) * dli := by
  ring

theorem text_gate_zero_at_one (li lt : ℝ) : pac 1 li lt = li := by
  simp [pac]

theorem text_equal_at_one (li lt : ℝ) : equal li lt = (li + lt) / 2 := rfl

theorem pac_text_has_deriv (p : ℝ) {f : ℝ → ℝ} {x f' : ℝ}
    (hf : HasDerivAt f f' x) :
    HasDerivAt (fun y => (1 - p) * f y) ((1 - p) * f') x :=
  hf.const_mul (1 - p)

theorem equal_text_has_deriv {f : ℝ → ℝ} {x f' : ℝ}
    (hf : HasDerivAt f f' x) :
    HasDerivAt (fun y => f y / 2) (f' / 2) x := by
  simpa [div_eq_mul_inv, mul_comm] using hf.const_mul (1 / 2 : ℝ)

theorem text_derivative_ratio_of_positive_gate (p : ℝ) (hp : p < 1) (dlt : ℝ) :
    (1 - p) * dlt = 0 ↔ dlt = 0 := by
  have h : 1 - p ≠ 0 := by linarith
  exact mul_eq_zero.trans (or_iff_right h)

end

end PacSpectralGate
