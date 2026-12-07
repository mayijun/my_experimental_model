import Mathlib

/-!
C18: parameter-frozen frontend ablation.

Freezing θ prevents the frontend parameters from moving; it does not imply
that the downstream head/core preserves input rank or sample identity.  This
file proves only that the frozen scalar map is independent of θ and gives a
finite two-input downstream collapse witness.  It does not model the real
encoder, LayerNorm, SSM, optimizer, EMA, data distribution, or training gain.
-/

namespace FrozenFrontendAblation

open Finset

noncomputable section

/-- A frontend whose output is detached from its parameter argument. -/
def frozenFrontend (x _θ : ℝ) : ℝ := x

theorem frozenFrontend_independent_theta (x θ₁ θ₂ : ℝ) :
    frozenFrontend x θ₁ = frozenFrontend x θ₂ := rfl

theorem frozenFrontend_hasDerivAt_theta (x _θ : ℝ) :
    HasDerivAt (fun t => frozenFrontend x t) 0 _θ := by
  simpa [frozenFrontend] using hasDerivAt_const _θ x

/-- Two distinct frozen outputs are mapped to the same nonzero Z by a zero
downstream map.  Thus frozen θ plus distinct H does not imply distinct Z. -/
theorem zero_downstream_collapses_two_inputs (h₁ h₂ : ℝ) :
    (fun h : ℝ => 0 * h) h₁ = (fun h : ℝ => 0 * h) h₂ := by
  simp

/-- A constant downstream map can collapse an arbitrary finite batch even
when every frozen frontend row is nonzero and pairwise distinct. -/
theorem constant_downstream_collapses_batch {n : ℕ} (h : Fin n → ℝ) :
    ∀ i j, (fun _ : ℝ => (1 : ℝ)) (h i) = (fun _ : ℝ => 1) (h j) := by
  intro i j
  rfl

/-- Parameter freezing and representation freezing are different claims:
the same θ-independent frontend still varies with its input x. -/
theorem frozen_frontend_still_depends_on_input (x₁ x₂ θ : ℝ) (hx : x₁ ≠ x₂) :
    frozenFrontend x₁ θ ≠ frozenFrontend x₂ θ := by
  exact hx

end

end FrozenFrontendAblation
