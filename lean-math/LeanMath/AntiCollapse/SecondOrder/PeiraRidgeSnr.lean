import Mathlib

/-! # PEIRA-style raw second-moment ridge SNR (C194 / §2.2.14.29)

Minimal finite-real-algebra gates:
1. raw (uncentered) paired moments add exactly over disjoint windows;
2. in one dimension, for `0 < lam < 1`, the origin is not a local minimum;
3. standard autograd-aware SUM all-reduce backward plus DDP `1/W` averaging
   has the expected scalar chain-rule scale.

These theorems do NOT prove general matrix strict-saddle/global-min claims,
nonlinear CCA convergence, estimator unbiasedness, encoder parameter-gradient
nonzeroness, semantic alignment, or actual distributed/NCCL execution.
-/

namespace PeiraRidgeSnr

open BigOperators Finset

noncomputable section

/-- Raw cross moment `∑ i∈s, u i p * v i q`, without centering. -/
def rawCrossOn {n dI dT : ℕ} (s : Finset (Fin n))
    (u : Fin n → (Fin dI → ℝ)) (v : Fin n → (Fin dT → ℝ))
    (p : Fin dI) (q : Fin dT) : ℝ :=
  ∑ i ∈ s, u i p * v i q

/-- Raw uncentered moments need only finite-sum additivity; there is no
Chan mean-shift term. -/
theorem raw_cross_window_merge {n dI dT : ℕ}
    (u : Fin n → (Fin dI → ℝ)) (v : Fin n → (Fin dT → ℝ))
    (s₁ s₂ : Finset (Fin n))
    (h_disj : Disjoint s₁ s₂)
    (h_union : s₁ ∪ s₂ = (Finset.univ : Finset (Fin n)))
    (p : Fin dI) (q : Fin dT) :
    rawCrossOn Finset.univ u v p q
      = rawCrossOn s₁ u v p q + rawCrossOn s₂ u v p q := by
  unfold rawCrossOn
  rw [← h_union, Finset.sum_union h_disj]

/-- One-dimensional empirical PEIRA objective. -/
def scalarObjective (lam u v : ℝ) : ℝ :=
  -(u * v) / (u ^ 2 + v ^ 2 + lam) + (lam / 2) * (u ^ 2 + v ^ 2)

theorem scalarObjective_diag (lam t : ℝ) (hlam : 0 < lam) :
    scalarObjective lam t t
      = t ^ 2 * (lam ^ 2 + 2 * lam * t ^ 2 - 1) / (lam + 2 * t ^ 2) := by
  have hden : lam + 2 * t ^ 2 ≠ 0 := by positivity
  rw [scalarObjective]
  field_simp
  ring

/-- For `0<lam<1`, the explicit nonzero displacement `t=(1-lam)/2` decreases
the objective below its value at the origin.  This is only a scalar witness. -/
theorem scalarObjective_diag_negative_of_lt_one
    (lam : ℝ) (hlam0 : 0 < lam) (hlam1 : lam < 1) :
    ∃ t : ℝ, t ≠ 0 ∧ scalarObjective lam t t < scalarObjective lam 0 0 := by
  let t := (1 - lam) / 2
  have ht : 0 < t := div_pos (sub_pos.mpr hlam1) (by norm_num)
  have hden : 0 < lam + 2 * t ^ 2 := by positivity
  have hsmall : 2 * lam * t ^ 2 < 1 - lam ^ 2 := by
    have hprod : lam * (1 - lam) ≤ 1 / 4 := by
      nlinarith [sq_nonneg (lam - 1 / 2)]
    have hnonneg : 0 ≤ lam * (1 - lam) :=
      mul_nonneg hlam0.le (sub_nonneg.mpr hlam1.le)
    have hstrict : lam * (1 - lam) < 2 := by nlinarith
    dsimp [t]
    nlinarith
  have hnum : lam ^ 2 + 2 * lam * t ^ 2 - 1 < 0 := by nlinarith
  refine ⟨t, ne_of_gt ht, ?_⟩
  have hzero : scalarObjective lam 0 0 = 0 := by
    simp [scalarObjective]
  rw [hzero, scalarObjective_diag lam t hlam0]
  exact div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg (sq_pos_of_pos ht) hnum) hden

/-- Scalar abstraction of standard SUM-all-reduce backward (`W*G` at every
rank) followed by DDP averaging over the same `W` ranks.  `J r` is a local
parameter-to-statistic Jacobian and `G` the upstream derivative at the global
statistic. -/
theorem ddp_sum_allreduce_backward_scale
    {ι : Type*} (s : Finset ι) (hs : s.Nonempty) (G : ℝ) (J : ι → ℝ) :
    (∑ r ∈ s, ((s.card : ℝ) * G * J r)) / (s.card : ℝ)
      = ∑ r ∈ s, G * J r := by
  have hcard : (s.card : ℝ) ≠ 0 := by
    exact_mod_cast (Finset.card_ne_zero.mpr hs)
  calc
    (∑ r ∈ s, ((s.card : ℝ) * G * J r)) / (s.card : ℝ)
        = ((s.card : ℝ) * ∑ r ∈ s, G * J r) / (s.card : ℝ) := by
          congr 1
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro r _
          ring
    _ = ∑ r ∈ s, G * J r := by
          field_simp [hcard]

end

end PeiraRidgeSnr
