import Mathlib

/-!
C117: finite scalar algebra for projecting only the cross-modal CE gradient
of text-decoder parameters.

`project δ g = (1 - δ) * g`, with `0 ≤ δ ≤ 1` in the intended interpretation.
The implementation target is `δ = 1`; no optimality or training benefit is
claimed.  Theorems cover scalar linearity and isolation from a second
(reconstruction) loss only.  They do not prove `functional_call`/autograd
behavior, input-gradient preservation, nonzero parameter gradients, DDP,
optimization, generalization, semantics, anti-collapse or empirical benefit.
-/

namespace CrossDecoderGradProjection

noncomputable section

def project (δ g : ℝ) : ℝ := (1 - δ) * g

theorem project_zero (g : ℝ) : project 0 g = g := by
  unfold project
  ring

theorem project_one (g : ℝ) : project 1 g = 0 := by
  unfold project
  ring

theorem project_add (δ g h : ℝ) :
    project δ (g + h) = project δ g + project δ h := by
  unfold project
  ring

theorem project_mul (δ c g : ℝ) :
    project δ (c * g) = c * project δ g := by
  unfold project
  ring

theorem projected_total_gradient (δ g_cross g_recon : ℝ) :
    project δ g_cross + g_recon = (1 - δ) * g_cross + g_recon := by
  rfl

theorem full_block_leaves_recon (g_cross g_recon : ℝ) :
    project 1 g_cross + g_recon = g_recon := by
  rw [project_one]
  ring

theorem scaled_loss_hasDerivAt (δ L : ℝ) :
    HasDerivAt (fun t : ℝ => (1 - δ) * t) (1 - δ) L := by
  simpa [mul_comm] using (hasDerivAt_id L).const_mul (1 - δ)

theorem scaled_loss_deriv (δ L : ℝ) :
    deriv (fun t : ℝ => (1 - δ) * t) L = 1 - δ :=
  (scaled_loss_hasDerivAt δ L).deriv

end

end CrossDecoderGradProjection
