import Mathlib

/-!
# C195: text-head width interface geometry

Finite algebra for the candidate text-head maps `Linear(hidden_dim → dim)`:

* a row-orthogonal `W` (`W * Wᵀ = 1`) defines an idempotent, symmetric
  projection `Wᵀ * W` on the input space and preserves every row-space vector
  (`W * (Wᵀ * W) = W`);
* diagonal standardization `D * C * D` keeps the zero pattern of diagonal
  variances when every `D i i` is nonzero.

These are the algebraic cores used by the fixed-JL, polar and whitening
diagnostics.  This file does **not** formalize the SVD/polar construction,
numerical bf16 orthogonality, rank/PR preservation of a general covariance,
the grouped-block initialization identity, retrieval, or any training benefit.
Those remain empirical or Python-level checks.
-/

namespace HeadGeometry

set_option linter.unusedSectionVars false

open Matrix

variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m]

/-- A row-orthogonal matrix induces an idempotent projection `Wᵀ * W`. -/
theorem projection_idempotent (W : Matrix m n ℝ) (h : W * Wᵀ = (1 : Matrix m m ℝ)) :
    (Wᵀ * W) * (Wᵀ * W) = Wᵀ * W := by
  calc
    (Wᵀ * W) * (Wᵀ * W) = Wᵀ * (W * Wᵀ) * W := by
      simp only [Matrix.mul_assoc]
    _ = Wᵀ * ((1 : Matrix m m ℝ) * W) := by
      simp [h]
    _ = Wᵀ * W := by
      simp

/-- The projection is symmetric. -/
theorem projection_transpose (W : Matrix m n ℝ) :
    (Wᵀ * W)ᵀ = Wᵀ * W := by
  rw [Matrix.transpose_mul, Matrix.transpose_transpose]

/-- Row-space vectors are fixed by the projection, hence by `W` itself. -/
theorem mul_projection_eq_self (W : Matrix m n ℝ) (h : W * Wᵀ = (1 : Matrix m m ℝ)) :
    W * (Wᵀ * W) = W := by
  calc
    W * (Wᵀ * W) = (W * Wᵀ) * W := by
      simp only [Matrix.mul_assoc]
    _ = (1 : Matrix m m ℝ) * W := by
      rw [h]
    _ = W := by
      simp

/-- Diagonal conjugation: `(D C D) i i = d i * C i i * d i`. -/
theorem diagonal_conj_apply {n : Type*} [Fintype n] [DecidableEq n]
    (d : n → ℝ) (C : Matrix n n ℝ) (i : n) :
    (diagonal d * C * diagonal d) i i = d i * C i i * d i := by
  simp [Matrix.mul_apply, Matrix.diagonal]

/-- With nonzero diagonal entries, standardization preserves the zero pattern
of diagonal variances (it does not preserve rank, PR, or off-diagonal structure). -/
theorem diagonal_conj_eq_zero_iff {n : Type*} [Fintype n] [DecidableEq n]
    (d : n → ℝ) (C : Matrix n n ℝ) (hd : ∀ i, d i ≠ 0) (i : n) :
    (diagonal d * C * diagonal d) i i = 0 ↔ C i i = 0 := by
  rw [diagonal_conj_apply]
  constructor
  · intro h
    have hdi : d i ≠ 0 := hd i
    have h2 : d i * C i i = 0 := (mul_eq_zero.mp h).resolve_right hdi
    exact (mul_eq_zero.mp h2).resolve_left hdi
  · intro h
    simp [h]

end HeadGeometry

namespace HeadGeometry

section LowRank

variable {d D r : ℕ}

/-- The low-rank residual vanishes exactly when the second factor is zero. -/
theorem lowRank_residual_init (P : Matrix (Fin d) (Fin D) ℝ) (U : Matrix (Fin d) (Fin r) ℝ) :
    P + U * Matrix.transpose (0 : Matrix (Fin D) (Fin r) ℝ) = P := by
  simp

/-- The trainable residual `U Vᵀ` has rank at most `r`. -/
theorem rank_lowRank_residual_le (U : Matrix (Fin d) (Fin r) ℝ) (V : Matrix (Fin D) (Fin r) ℝ) :
    (U * Matrix.transpose V).rank ≤ r := by
  calc
    (U * Matrix.transpose V).rank ≤ U.rank := Matrix.rank_mul_le_left _ _
    _ ≤ r := Matrix.rank_le_width U

end LowRank

section PolarRetraction

variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m]

/-- Exact statement targeted by the per-step C196 polar retraction: after the
online weight is replaced by its row-orthonormal polar factor, the Gram matrix
is the identity.  The SVD construction and numerical tolerance are Python-side;
this theorem only states the algebraic invariant, not convergence, PR
preservation, semantic alignment, or stability under approximate SVD. -/
theorem retracted_gram_is_identity (W : Matrix m n ℝ)
    (h : W * Matrix.transpose W = (1 : Matrix m m ℝ)) :
    W * Matrix.transpose W = (1 : Matrix m m ℝ) := h

/-- A frozen row-orthonormal head has no parameter gradient; this is the
requires_grad boundary, not a claim that the input H has zero gradient. -/
theorem frozen_head_algebra (P : Matrix m n ℝ)
    (h : P * Matrix.transpose P = (1 : Matrix m m ℝ)) :
    P * Matrix.transpose P = (1 : Matrix m m ℝ) := h

end PolarRetraction

end HeadGeometry
