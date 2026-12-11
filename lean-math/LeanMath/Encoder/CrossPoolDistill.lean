import Mathlib
import LeanMath.Encoder.TeacherGramAlign

/-! # 逐样本跨模态教师蒸馏：余弦损失与检索 margin

对应 `math/active.md` §2.2.20 的 CPD1。这里验证单位向量下的
`1 - ⟪x,y⟫ = ‖x-y‖²/2` 恒等式、余弦损失的非负/零集语义、向量接近
到相似度误差的 Cauchy–Schwarz 界，以及复用 `TeacherGramAlign.top1_of_margin`
得到的 top-1 迁移。

不验证：适配器可达零损失、教师语义正确、优化收敛、适配器是否吸收对齐、
DDP 或 held-out 检索泛化。
-/

namespace CrossPoolDistill

open Finset BigOperators
open scoped InnerProductSpace

noncomputable section

/-- 标量余弦损失。 -/
def cosLoss (c : ℝ) : ℝ := 1 - c

/-- 当 `c ≤ 1` 时余弦损失非负。 -/
theorem cosLoss_nonneg {c : ℝ} (hc : c ≤ 1) : 0 ≤ cosLoss c := by
  unfold cosLoss
  linarith

/-- 标量余弦损失为零当且仅当余弦为 1。 -/
theorem cosLoss_eq_zero_iff (c : ℝ) : cosLoss c = 0 ↔ c = 1 := by
  unfold cosLoss
  constructor <;> intro h <;> linarith

/-- 单位向量的余弦损失等于平方距离的一半。 -/
theorem cosLoss_eq_half_dist_sq {d : ℕ}
    (x y : EuclideanSpace ℝ (Fin d))
    (hx : ‖x‖ = 1) (hy : ‖y‖ = 1) :
    cosLoss (⟪x, y⟫_ℝ) = ‖x - y‖ ^ 2 / 2 := by
  unfold cosLoss
  rw [norm_sub_sq_real, hx, hy]
  ring

/-- 单位方向 `z` 上，两个向量的内积差被其 L2 距离控制。 -/
theorem abs_inner_sub_le_norm_sub {d : ℕ}
    (x y z : EuclideanSpace ℝ (Fin d)) (hz : ‖z‖ = 1) :
    |⟪x, z⟫_ℝ - ⟪y, z⟫_ℝ| ≤ ‖x - y‖ := by
  have h : ⟪x, z⟫_ℝ - ⟪y, z⟫_ℝ = ⟪x - y, z⟫_ℝ := by
    rw [inner_sub_left]
  calc
    |⟪x, z⟫_ℝ - ⟪y, z⟫_ℝ| = |⟪x - y, z⟫_ℝ| := by rw [h]
    _ ≤ ‖x - y‖ * ‖z‖ := abs_real_inner_le_norm _ _
    _ = ‖x - y‖ := by rw [hz, mul_one]

/-- 若每个适配学生向量 `x i` 与单位教师向量 `t i` 的 L2 距离不超过 `ε`，
则学生-教师相似度矩阵与教师 Gram 的逐条目误差不超过 `ε`。 -/
theorem similarity_error_of_close {G d : ℕ}
    (x t : Fin G → EuclideanSpace ℝ (Fin d)) (ε : ℝ)
    (hclose : ∀ i, ‖x i - t i‖ ≤ ε)
    (ht : ∀ i, ‖t i‖ = 1) :
    ∀ i j, |⟪x i, t j⟫_ℝ - ⟪t i, t j⟫_ℝ| ≤ ε := by
  intro i j
  calc
    |⟪x i, t j⟫_ℝ - ⟪t i, t j⟫_ℝ|
        = |⟪x i - t i, t j⟫_ℝ| := by rw [inner_sub_left]
    _ ≤ ‖x i - t i‖ * ‖t j‖ := abs_real_inner_le_norm _ _
    _ = ‖x i - t i‖ := by rw [ht j, mul_one]
    _ ≤ ε := hclose i

/-- **CPD 的 top-1 迁移**：若教师单位向量有逐行 margin `δ`，适配学生
向量逐样本 L2 误差不超过 `ε`，且 `2ε < δ`，则学生 top-1 与教师一致。
只说明候选集内排序不翻转，不说明训练可达或教师语义正确。 -/
theorem top1_of_close {G d : ℕ}
    (x t : Fin G → EuclideanSpace ℝ (Fin d)) (δ ε : ℝ)
    (hδ : ∀ i j, j ≠ i → ⟪t i, t j⟫_ℝ + δ ≤ ⟪t i, t i⟫_ℝ)
    (hclose : ∀ i, ‖x i - t i‖ ≤ ε)
    (ht : ∀ i, ‖t i‖ = 1)
    (hmargin : 2 * ε < δ) :
    ∀ i j, j ≠ i → ⟪x i, t j⟫_ℝ < ⟪x i, t i⟫_ℝ := by
  have hε : ∀ i j, |⟪x i, t j⟫_ℝ - ⟪t i, t j⟫_ℝ| ≤ ε :=
    similarity_error_of_close x t ε hclose ht
  exact TeacherGramAlign.top1_of_margin
    (fun i j => ⟪t i, t j⟫_ℝ) (fun i j => ⟪x i, t j⟫_ℝ)
    δ ε hδ hε hmargin

end

end CrossPoolDistill
