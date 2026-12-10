import LeanMath.AntiCollapse.SecondOrder.ChanCurrentGradient

/-! # C192: fixed-direction surrogate for a joint final-window spectral loss

For a fixed symmetric matrix `D` and fixed merged mean `μ`, the exact derivative
of a centered Gram contraction with respect to row `X i j` is represented by
`G i j = 2 * Σ k (X i k - μ k) * D k j`.  This file proves that a linear
surrogate with detached `G` has derivative `Σ V i j * G i j` in direction `V`.

It does not prove that joint-window training improves alignment, convergence,
generalization, GPU throughput, or that the surrogate's scalar value equals the
original spectral loss.  Only first derivatives at the construction point match.
-/

namespace JointWindowSurrogate

open Finset

/-- Linear row-direction surrogate used by the replay implementation. -/
noncomputable def rowSurrogate {n d : ℕ}
    (X G : Fin n → Fin d → ℝ) : ℝ :=
  ∑ i : Fin n, ∑ j : Fin d, X i j * G i j

theorem rowSurrogate_path_hasDerivAt {n d : ℕ}
    (X G V : Fin n → Fin d → ℝ) :
    HasDerivAt
      (fun t : ℝ => rowSurrogate (fun i j => X i j + t * V i j) G)
      (∑ i : Fin n, ∑ j : Fin d, V i j * G i j) 0 := by
  have hij : ∀ i j, HasDerivAt
      (fun t : ℝ => (X i j + t * V i j) * G i j)
      (V i j * G i j) 0 := by
    intro i j
    have h : HasDerivAt (fun t : ℝ => X i j + t * V i j) (V i j) 0 := by
      simpa [mul_comm] using
        ((hasDerivAt_id (0 : ℝ)).mul_const (V i j)).const_add (X i j)
    exact h.mul_const (G i j)
  have hj : ∀ i, HasDerivAt
      (fun t : ℝ => ∑ j : Fin d, (X i j + t * V i j) * G i j)
      (∑ j : Fin d, V i j * G i j) 0 := by
    intro i
    convert HasDerivAt.sum (u := Finset.univ) (fun j _ => hij i j) using 1
    · funext t; simp
  have hi := HasDerivAt.sum (u := Finset.univ) (fun i _ => hj i)
  convert hi using 1
  · funext t; simp [rowSurrogate]

/-- The merged-Gram derivative is the row-direction surrogate coefficient. -/
theorem mergedLoss_deriv_eq_row_direction {nB d : ℕ}
    (X V : Fin nB → Fin d → ℝ) (μ : Fin d → ℝ)
    (D : Fin d → Fin d → ℝ) :
    (2 * ∑ i : Fin nB, ∑ j : Fin d, ∑ k : Fin d,
        (X i k - μ k) * D k j * V i j)
      = ∑ i : Fin nB, ∑ j : Fin d,
        V i j * (2 * ∑ k : Fin d, (X i k - μ k) * D k j) := by
  simp only [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  apply Finset.sum_congr rfl
  intro k _
  ring

end JointWindowSurrogate
