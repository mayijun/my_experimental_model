import Mathlib

/-! # token 级教师锚定：线性读出与等距保余弦

对应 `math/active.md` §2.2.29。固定投影 `R` 把教师 token `t_j` 映到共同 Z 空间；
若学生 token `z_j = R t_j`，则任何凸权重的 pooled 读出满足
`Σ_j w_j • z_j = R (Σ_j w_j • t_j)`。若 `R` 是线性等距，pooled 读出的余弦
相似度与教师侧完全相同。本文件只验证这两条代数事实；不验证 R 的随机构造、
JL 近似、优化可达、训练收益或语义泛化。
-/

namespace TeacherTokenAnchor

open Finset BigOperators
open scoped InnerProductSpace

noncomputable section

variable {n : ℕ}
variable {E F : Type*}
variable [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- 线性映射与凸组合交换：`Σ_j w_j • R(t_j) = R (Σ_j w_j • t_j)`。 -/
theorem map_convex_combination (R : E →ₗ[ℝ] F) (w : Fin n → ℝ) (t : Fin n → E) :
    (∑ j : Fin n, w j • R (t j)) = R (∑ j : Fin n, w j • t j) := by
  rw [map_sum]
  simp only [map_smul]

/-- 逐 token 完美匹配时，pooled 读出是教师 pooled token 的线性像。 -/
theorem pooled_of_token_match (R : E →ₗ[ℝ] F) (w : Fin n → ℝ)
    (t : Fin n → E) :
    (∑ j : Fin n, w j • R (t j)) = R (∑ j : Fin n, w j • t j) :=
  map_convex_combination R w t

/-- 线性等距保持余弦相似度（分母形式，未单独处理零向量）。 -/
theorem cosine_isometry (R : E →ₗᵢ[ℝ] F) (x y : E) :
    (⟪R x, R y⟫_ℝ) / (‖R x‖ * ‖R y‖) = (⟪x, y⟫_ℝ) / (‖x‖ * ‖y‖) := by
  rw [R.inner_map_map, R.norm_map, R.norm_map]

/-- 等距下，pooled 读出的余弦与教师 pooled token 的余弦相同。 -/
theorem pooled_cosine_isometry (R : E →ₗᵢ[ℝ] F) (w : Fin n → ℝ)
    (t_i t_t : Fin n → E) :
    (⟪R (∑ j, w j • t_i j), R (∑ j, w j • t_t j)⟫_ℝ)
        / (‖R (∑ j, w j • t_i j)‖ * ‖R (∑ j, w j • t_t j)‖)
      = (⟪∑ j, w j • t_i j, ∑ j, w j • t_t j⟫_ℝ)
        / (‖∑ j, w j • t_i j‖ * ‖∑ j, w j • t_t j‖) := by
  rw [R.inner_map_map, R.norm_map, R.norm_map]

/-- 单位向量的余弦扰动界：若学生读出与教师特征的误差都不超过 ε，
则跨模态内积（余弦）的逐条目误差不超过 2ε。教师 margin 为 m 时，
只有 2ε < m 才能保证排序不变。 -/
theorem inner_perturbation (p u q v : E) (ε : ℝ)
    (hq : ‖q‖ = 1) (hu : ‖u‖ = 1)
    (hpu : ‖p - u‖ ≤ ε) (hqv : ‖q - v‖ ≤ ε) :
    |⟪p, q⟫_ℝ - ⟪u, v⟫_ℝ| ≤ 2 * ε := by
  have hsplit : ⟪p, q⟫_ℝ - ⟪u, v⟫_ℝ = ⟪p - u, q⟫_ℝ + ⟪u, q - v⟫_ℝ := by
    rw [inner_sub_left, inner_sub_right]
    ring
  rw [hsplit]
  have h1 : |⟪p - u, q⟫_ℝ| ≤ ε := by
    calc |⟪p - u, q⟫_ℝ| ≤ ‖p - u‖ * ‖q‖ := abs_real_inner_le_norm _ _
      _ = ‖p - u‖ := by rw [hq, mul_one]
      _ ≤ ε := hpu
  have h2 : |⟪u, q - v⟫_ℝ| ≤ ε := by
    calc |⟪u, q - v⟫_ℝ| ≤ ‖u‖ * ‖q - v‖ := abs_real_inner_le_norm _ _
      _ = ‖q - v‖ := by rw [hu, one_mul]
      _ ≤ ε := hqv
  calc |⟪p - u, q⟫_ℝ + ⟪u, q - v⟫_ℝ|
      ≤ |⟪p - u, q⟫_ℝ| + |⟪u, q - v⟫_ℝ| := abs_add_le _ _
    _ ≤ ε + ε := add_le_add h1 h2
    _ = 2 * ε := by ring

/-- 若预测精确命中配对教师，则预测空间的余弦等于教师空间的余弦（§2.2.32）。 -/
theorem pred_cosine_of_exact (q_i q_t g_i g_t : E)
    (h1 : q_i = g_t) (h2 : q_t = g_i) :
    (inner ℝ q_i q_t) / (‖q_i‖ * ‖q_t‖)
      = (inner ℝ g_t g_i) / (‖g_t‖ * ‖g_i‖) := by
  rw [h1, h2]

end

end TeacherTokenAnchor
