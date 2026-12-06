import Mathlib

/-! # 预训练词嵌入的低秩因子初始化

对应 `math/active.md` §2.2.7 的初始化边界。`A = E R`、`B = Rᵀ`（省略正的
对角缩放）时，查表与线性投影的复合是 `E R Rᵀ`。本文件证明其有限求和恒等式，
以及 `RᵀR=I` 时投影对每个保留方向 `R_l` 的恒等作用。

不证明 SVD 的存在性/最优性、数值 SVD 精度、语义保留、文本可学习性、
训练收益或 checkpoint 兼容性。
-/

namespace EmbeddingLowRankInit

open Finset BigOperators

noncomputable section

/-- 低秩因子复合：`A i k = ∑ j, E i j * R j k` 后接 `B k h = R h k`。 -/
def factored (E : Fin v → Fin q → ℝ) (R : Fin q → Fin r → ℝ)
    (i : Fin v) (h : Fin q) : ℝ :=
  ∑ k : Fin r, (∑ j : Fin q, E i j * R j k) * R h k

/-- 均衡因子 `A=U√S, B=√S Rᵀ` 的乘积；`S k` 是奇异值（不是平方）。 -/
def balanced (U : Fin v → Fin r → ℝ) (S : Fin r → ℝ)
    (R : Fin q → Fin r → ℝ) (i : Fin v) (h : Fin q) : ℝ :=
  ∑ k : Fin r, U i k * S k * R h k

/-- 精确 SVD 的列关系 `E R = U S` 下，均衡因子与未缩放因子 `(E R)Rᵀ` 相同。 -/
theorem balanced_eq_factored (E : Fin v → Fin q → ℝ)
    (U : Fin v → Fin r → ℝ) (S : Fin r → ℝ) (R : Fin q → Fin r → ℝ)
    (hER : ∀ i k, ∑ j : Fin q, E i j * R j k = U i k * S k)
    (i : Fin v) (h : Fin q) :
    balanced U S R i h = factored E R i h := by
  unfold balanced factored
  apply Finset.sum_congr rfl
  intro k _
  rw [← hER i k]

theorem factored_eq_projection (E : Fin v → Fin q → ℝ)
    (R : Fin q → Fin r → ℝ) (i : Fin v) (h : Fin q) :
    factored E R i h = ∑ j : Fin q, E i j * ∑ k : Fin r, R j k * R h k := by
  unfold factored
  simp_rw [Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  apply Finset.sum_congr rfl
  intro k _
  ring

/-- `P = R Rᵀ` 对任一保留列 `R_l` 恒等：`P R_l = R_l`。 -/
theorem projection_preserves_retained_column
    (R : Fin q → Fin r → ℝ)
    (horth : ∀ k l, ∑ j : Fin q, R j k * R j l = if k = l then 1 else 0)
    (l : Fin r) (h : Fin q) :
    ∑ j : Fin q, R j l * (∑ k : Fin r, R j k * R h k) = R h l := by
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  calc
    ∑ k : Fin r, ∑ j : Fin q, R j l * (R j k * R h k)
        = ∑ k : Fin r, R h k * (∑ j : Fin q, R j l * R j k) := by
          apply Finset.sum_congr rfl
          intro k _
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro j _
          ring
    _ = ∑ k : Fin r, R h k * (if l = k then 1 else 0) := by
          apply Finset.sum_congr rfl
          intro k _
          rw [horth l k]
    _ = R h l := by simp [eq_comm]

end

end EmbeddingLowRankInit
