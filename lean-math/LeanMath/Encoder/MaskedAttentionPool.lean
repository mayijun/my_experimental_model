import Mathlib

/-! # 掩码 attention pooling：凸组合、范数界与空集

对应 `math/active.md` §2.2.28。对有效 token `z : Fin n → E`、掩码
`m : Fin n → ℝ`（0/1）与分数 `s`，定义

  w_j = m_j * exp(s_j),  α_j = w_j / Σ_k w_k,  p = Σ_j α_j • z_j.

本文件验证：权重非负、非空掩码下 α 和为 1、p 的范数不超过逐 token 范数的
α 加权平均、全空掩码时 p=0。不验证：attention 可学、教师匹配、softmax
数值稳定性、梯度有界性、优化或检索收益。
-/

namespace MaskedAttentionPool

open Finset BigOperators

noncomputable section

variable {n : ℕ}

/-- 未归一化的 masked softmax 权重。 -/
def weight (s m : Fin n → ℝ) (j : Fin n) : ℝ :=
  m j * Real.exp (s j)

/-- 归一化分母。 -/
def denom (s m : Fin n → ℝ) : ℝ :=
  ∑ j : Fin n, weight s m j

/-- masked softmax 权重。 -/
def alpha (s m : Fin n → ℝ) (j : Fin n) : ℝ :=
  weight s m j / denom s m

/-- attention pooling 输出。 -/
def pooled {E : Type*} [AddCommGroup E] [Module ℝ E]
    (s m : Fin n → ℝ) (z : Fin n → E) : E :=
  ∑ j : Fin n, alpha s m j • z j

/-- 权重非负（掩码非负）。 -/
theorem weight_nonneg (s m : Fin n → ℝ) (hm : ∀ j, 0 ≤ m j) (j : Fin n) :
    0 ≤ weight s m j :=
  mul_nonneg (hm j) (le_of_lt (Real.exp_pos (s j)))

/-- 非空有效掩码下分母为正。 -/
theorem denom_pos (s m : Fin n → ℝ) (hm : ∀ j, 0 ≤ m j)
    (h : ∃ j, 0 < m j) : 0 < denom s m := by
  unfold denom
  obtain ⟨j, hj⟩ := h
  exact Finset.sum_pos'
    (fun i _ => weight_nonneg s m hm i)
    ⟨j, Finset.mem_univ j, mul_pos hj (Real.exp_pos (s j))⟩

/-- α 非负。 -/
theorem alpha_nonneg (s m : Fin n → ℝ) (hm : ∀ j, 0 ≤ m j)
    (h : ∃ j, 0 < m j) (j : Fin n) : 0 ≤ alpha s m j := by
  unfold alpha
  exact div_nonneg (weight_nonneg s m hm j) (le_of_lt (denom_pos s m hm h))

/-- 非空有效掩码下 α 在单纯形上：权重和为 1。 -/
theorem alpha_sum_one (s m : Fin n → ℝ) (hm : ∀ j, 0 ≤ m j)
    (h : ∃ j, 0 < m j) : ∑ j : Fin n, alpha s m j = 1 := by
  unfold alpha
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt (denom_pos s m hm h))

/-- 全空掩码时 pooling 输出为零。 -/
theorem pooled_of_mask_zero {E : Type*} [AddCommGroup E] [Module ℝ E]
    (s m : Fin n → ℝ) (z : Fin n → E) (hm : ∀ j, m j = 0) :
    pooled s m z = 0 := by
  unfold pooled alpha weight denom
  simp [hm]

/-- 范数界：p 的范数不超过逐 token 范数的 α 加权平均。 -/
theorem norm_pooled_le {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (s m : Fin n → ℝ) (z : Fin n → E) :
    ‖pooled s m z‖ ≤ ∑ j : Fin n, ‖alpha s m j • z j‖ := by
  unfold pooled
  exact norm_sum_le _ _

/-- 进一步：逐项范数为 `|α_j| * ‖z_j‖`。 -/
theorem norm_pooled_le_abs {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (s m : Fin n → ℝ) (z : Fin n → E) :
    ‖pooled s m z‖ ≤ ∑ j : Fin n, |alpha s m j| * ‖z j‖ := by
  refine (norm_pooled_le s m z).trans ?_
  apply Finset.sum_le_sum
  intro j _
  rw [norm_smul, Real.norm_eq_abs]

/-- query 梯度的二次型：`gᵀ (Σ_j α_j r_j r_jᵀ) g = Σ_j α_j ⟪r_j, g⟫²`（非负）。

对应 `math/active.md` §2.2.28 item 7：softmax 凸组合的读出梯度经
`J = (1/√d) Σ_j α_j r_j r_jᵀ` 作用，`r_j = z_j - p`。 -/
theorem query_grad_quadratic_form_nonneg {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] (α : Fin n → ℝ) (hα : ∀ j, 0 ≤ α j)
    (r : Fin n → E) (g : E) :
    0 ≤ ∑ j : Fin n, α j * (inner ℝ (r j) g) ^ 2 :=
  Finset.sum_nonneg fun j _ => mul_nonneg (hα j) (sq_nonneg _)

/-- 严格正权重下，query 梯度二次型为零当且仅当读出梯度与所有残差正交。 -/
theorem query_grad_quadratic_form_eq_zero_iff {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] (α : Fin n → ℝ) (hα : ∀ j, 0 < α j)
    (r : Fin n → E) (g : E) :
    (∑ j : Fin n, α j * (inner ℝ (r j) g) ^ 2 = 0) ↔ ∀ j, inner ℝ (r j) g = 0 := by
  constructor
  · intro h j
    have hnonneg : ∀ i ∈ (Finset.univ : Finset (Fin n)),
        0 ≤ α i * (inner ℝ (r i) g) ^ 2 :=
      fun i _ => mul_nonneg (le_of_lt (hα i)) (sq_nonneg _)
    have hterm := (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp h j
      (Finset.mem_univ j)
    rcases mul_eq_zero.mp hterm with hzero | hsq
    · exact absurd hzero (ne_of_gt (hα j))
    · exact sq_eq_zero_iff.mp hsq
  · intro h
    simp [h]

/-- 均匀 attention（`α_j = 1/N`，`N>0`）是凸组合的特例：二次型为
`(1/N) Σ_j ⟪r_j, g⟫²`。 -/
theorem uniform_query_grad_quadratic_form {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] {N : ℕ} (r : Fin N → E) (g : E) :
    ∑ j : Fin N, (N : ℝ)⁻¹ * (inner ℝ (r j) g) ^ 2
      = (N : ℝ)⁻¹ * ∑ j : Fin N, (inner ℝ (r j) g) ^ 2 := by
  rw [Finset.mul_sum]

end

end MaskedAttentionPool
