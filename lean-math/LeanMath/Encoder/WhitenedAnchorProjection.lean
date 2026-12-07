import Mathlib

/-!
C17: one detached anchor direction with a positive eigenvalue scale.

For centered online rows `R`, anchor rows `A`, a unit direction `u` and
`λ > 0`, the per-direction loss is

  q = ∑_i ((R_i - A_i) · u)^2 / (N λ).

The anchor eigenbasis and λ are detached in the actual objective.  This file
proves only the finite quadratic form: nonnegativity, zero iff every residual
projection is zero, value at equality, and the derivative in `R`.  It does not
prove that an empirical eigenvector is accurate or unique, that `λ` is a
population eigenvalue, that the encoder Jacobian is nonsingular, or any
training/semantic benefit.
-/

noncomputable section

namespace WhitenedAnchorProjection

open Finset

variable {N d : ℕ}

/-- Residual projection on one fixed direction. -/
def residualProjection (r a : Fin N → Fin d → ℝ) (u : Fin d → ℝ) (i : Fin N) : ℝ :=
  ∑ j, (r i j - a i j) * u j

/-- C17 one-direction normalized sum. -/
def loss (r a : Fin N → Fin d → ℝ) (u : Fin d → ℝ) (lam : ℝ) : ℝ :=
  (∑ i, residualProjection r a u i ^ 2) / (N * lam)

theorem loss_nonneg (r a : Fin N → Fin d → ℝ) (u : Fin d → ℝ) {lam : ℝ}
    (_hN : 0 < N) (hlam : 0 < lam) : 0 ≤ loss r a u lam := by
  unfold loss
  apply div_nonneg
  · exact Finset.sum_nonneg (fun i _ => sq_nonneg _)
  · exact mul_nonneg (Nat.cast_nonneg N) hlam.le

theorem loss_eq_zero_iff (r a : Fin N → Fin d → ℝ) (u : Fin d → ℝ) {lam : ℝ}
    (hN : 0 < N) (hlam : 0 < lam) :
    loss r a u lam = 0 ↔ ∀ i, residualProjection r a u i = 0 := by
  have hden : (N : ℝ) * lam ≠ 0 := by
    exact mul_ne_zero (by exact_mod_cast hN.ne') hlam.ne'
  unfold loss
  rw [div_eq_zero_iff]
  constructor
  · rintro (h | h)
    · intro i
      have hsum : ∑ k, residualProjection r a u k ^ 2 = 0 := h
      have hsq := (Finset.sum_eq_zero_iff_of_nonneg
        (fun i _ => sq_nonneg (residualProjection r a u i))).mp hsum i (mem_univ i)
      exact sq_eq_zero_iff.mp hsq
    · exact (hden h).elim
  · intro h
    left
    exact Finset.sum_eq_zero (fun i _ => by rw [h i]; simp)

theorem loss_equal_rows (a : Fin N → Fin d → ℝ) (u : Fin d → ℝ) {lam : ℝ}
    (_hlam : 0 < lam) : loss a a u lam = 0 := by
  unfold loss residualProjection
  simp

/-- Differential along an arbitrary row-space perturbation `v`.  The factor
`2/(Nλ)` is the exact derivative of the quadratic residual sum. -/
theorem loss_directional_derivative
    (r a v : Fin N → Fin d → ℝ) (u : Fin d → ℝ) {lam t : ℝ}
    (hN : 0 < N) (hlam : 0 < lam) :
    loss (fun i j => r i j + t * v i j) a u lam =
      loss r a u lam +
        (2 * t / ((N : ℝ) * lam)) *
          ∑ i, residualProjection r a u i * residualProjection v (fun _ _ => 0) u i +
        t ^ 2 * loss v (fun _ _ => 0) u lam := by
  have hden : (N : ℝ) * lam ≠ 0 := by
    exact mul_ne_zero (by exact_mod_cast hN.ne') hlam.ne'
  unfold loss residualProjection
  -- Reduce each squared residual to a quadratic polynomial in t.
  have hproj : ∀ i, (∑ j, (r i j + t * v i j - a i j) * u j) =
      (∑ j, (r i j - a i j) * u j) + t * (∑ j, v i j * u j) := by
    intro i
    calc
      ∑ j, (r i j + t * v i j - a i j) * u j =
          ∑ j, ((r i j - a i j) * u j + t * (v i j * u j)) := by
        apply Finset.sum_congr rfl
        intro j _
        ring
      _ = (∑ j, (r i j - a i j) * u j) + ∑ j, t * (v i j * u j) :=
        Finset.sum_add_distrib
      _ = (∑ j, (r i j - a i j) * u j) + t * (∑ j, v i j * u j) := by
        congr 1
        rw [Finset.mul_sum]
  simp_rw [hproj]
  have hsum : ∑ i, ((∑ j, (r i j - a i j) * u j) +
      t * (∑ j, v i j * u j)) ^ 2 =
      ∑ i, ((∑ j, (r i j - a i j) * u j) ^ 2 +
        2 * t * (∑ j, (r i j - a i j) * u j) * (∑ j, v i j * u j) +
        t ^ 2 * (∑ j, v i j * u j) ^ 2) := by
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [hsum, Finset.sum_add_distrib, Finset.sum_add_distrib]
  simp_rw [sub_zero]
  have hcross : ∑ i, 2 * t * (∑ j, (r i j - a i j) * u j) *
      (∑ j, v i j * u j) =
      (2 * t) * ∑ i, (∑ j, (r i j - a i j) * u j) * (∑ j, v i j * u j) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  have ht2 : ∑ i, t ^ 2 * (∑ j, v i j * u j) ^ 2 =
      t ^ 2 * ∑ i, (∑ j, v i j * u j) ^ 2 := by
    rw [Finset.mul_sum]
  rw [hcross, ht2]
  field_simp

/-- Moving a exactly-zero online row block halfway toward the detached anchor
strictly decreases the loss whenever at least one selected anchor projection
is nonzero.  This is a finite first-order escape witness, not a claim about
encoder parameters, optimization, or rank99. -/
theorem loss_half_anchor_lt_zero_online
    (a : Fin N → Fin d → ℝ) (u : Fin d → ℝ) {lam : ℝ}
    (hN : 0 < N) (hlam : 0 < lam)
    (hpos : 0 < ∑ i, residualProjection (fun _ _ => 0) a u i ^ 2) :
    loss (fun i j => (1 / 2 : ℝ) * a i j) a u lam <
      loss (fun _ _ => 0) a u lam := by
  have hden : (N : ℝ) * lam ≠ 0 := by
    exact mul_ne_zero (by exact_mod_cast hN.ne') hlam.ne'
  have hL : 0 < loss (fun _ _ => 0) a u lam := by
    unfold loss
    exact div_pos hpos (mul_pos (by exact_mod_cast hN) hlam)
  have hscale : loss (fun i j => (1 / 2 : ℝ) * a i j) a u lam =
      (1 / 4 : ℝ) * loss (fun _ _ => 0) a u lam := by
    unfold loss residualProjection
    have hp : ∀ i, (∑ j, ((1 / 2 : ℝ) * a i j - a i j) * u j) =
        (1 / 2 : ℝ) * ∑ j, ((0 : ℝ) - a i j) * u j := by
      intro i
      calc
        ∑ j, ((1 / 2 : ℝ) * a i j - a i j) * u j =
            ∑ j, (1 / 2 : ℝ) * (((0 : ℝ) - a i j) * u j) := by
          apply Finset.sum_congr rfl
          intro j _
          ring
        _ = (1 / 2 : ℝ) * ∑ j, ((0 : ℝ) - a i j) * u j := by
          rw [Finset.mul_sum]
    simp_rw [hp]
    rw [show ∑ i, ((1 / 2 : ℝ) *
        ∑ j, ((0 : ℝ) - a i j) * u j) ^ 2 =
        (1 / 4 : ℝ) * ∑ i, (∑ j, ((0 : ℝ) - a i j) * u j) ^ 2 by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      ring]
    field_simp
  rw [hscale]
  nlinarith

end WhitenedAnchorProjection
