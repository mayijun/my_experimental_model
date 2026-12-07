import Mathlib

/-!
C22: block-coordinate freezing for the short reader/decoder vs head/core
diagnostic.  The scalar quadratic exposes the cross term that remains when
one parameter block is frozen.  It does not model a real encoder, optimizer
state, EMA, data stream, convergence, rank preservation or semantic pairing.
-/

namespace AlternatingFreeze

noncomputable section

def loss (θ φ y : ℝ) : ℝ := (θ * φ - y) ^ 2

theorem theta_quadratic_expansion (θ φ y t : ℝ) :
    loss (θ + t) φ y =
      loss θ φ y + 2 * t * φ * (θ * φ - y) + t ^ 2 * φ ^ 2 := by
  unfold loss
  ring

theorem phi_quadratic_expansion (θ φ y t : ℝ) :
    loss θ (φ + t) y =
      loss θ φ y + 2 * t * θ * (θ * φ - y) + t ^ 2 * θ ^ 2 := by
  unfold loss
  ring

/-- Freezing φ as an updatable coordinate does not erase sensitivity to θ. -/
theorem frozen_phi_theta_cross_term_nonzero_witness :
    ∃ θ φ y : ℝ, φ = 1 ∧ θ * φ - y ≠ 0 ∧
      2 * φ * (θ * φ - y) ≠ 0 := by
  refine ⟨1, 1, 0, rfl, ?_, ?_⟩ <;> norm_num

/-- If the downstream map is exactly zero, the upstream first-order cross
term vanishes; this is a premise about the map, not about requires_grad. -/
theorem zero_phi_kills_theta_cross_term (θ y t : ℝ) :
    loss (θ + t) 0 y = loss θ 0 y := by
  unfold loss
  ring

end

end AlternatingFreeze
