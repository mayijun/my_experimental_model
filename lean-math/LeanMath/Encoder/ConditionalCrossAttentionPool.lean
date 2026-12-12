import LeanMath.Encoder.MaskedAttentionPool

/-! # 样本条件 latent cross-attention 读出：凸组合与空集边界

对应 C205 与 `math/active.md` §2.2.40。条件 query 可以依赖整个样本的 masked
mean，但在固定样本上它只是一组有限分数。因此每个 query/head 的 masked
softmax 仍满足 `MaskedAttentionPool` 的单纯形性质；多个 query/head 的等权
平均以及随后的线性教师头不改变“读出是 token 的凸组合”这一事实（线性头在
凸组合之后应用）。

本文件不证明：条件 query 能学到区域选择、检索/对齐收益、收敛、梯度非零、
GPU kernel 等价性或语义 grounding。C205 的有限实验为阴性；默认启用是用户
明确决定的工程选择，不是数学或经验上的对齐改进结论。
-/

namespace ConditionalCrossAttentionPool

open Finset BigOperators
open MaskedAttentionPool

noncomputable section

variable {n k h : ℕ}

/-- 任意样本条件 query 产生的第 `q` 个分数；这里不展开 query 的网络结构。 -/
def conditionalScores (score : Fin k → Fin n → ℝ) (q : Fin k) : Fin n → ℝ :=
  score q

/-- 每个 latent query 的权重非负。 -/
theorem weights_nonneg (score : Fin k → Fin n → ℝ) (m : Fin n → ℝ)
    (hm : ∀ j, 0 ≤ m j) (hne : ∃ j, 0 < m j) (q : Fin k) (j : Fin n) :
    0 ≤ alpha (conditionalScores score q) m j :=
  alpha_nonneg (conditionalScores score q) m hm hne j

/-- 非空有效集合上，每个 latent query 的权重和为 1。 -/
theorem weights_sum_one (score : Fin k → Fin n → ℝ) (m : Fin n → ℝ)
    (hm : ∀ j, 0 ≤ m j) (hne : ∃ j, 0 < m j) (q : Fin k) :
    ∑ j : Fin n, alpha (conditionalScores score q) m j = 1 :=
  alpha_sum_one (conditionalScores score q) m hm hne

/-- 每个 latent query 的上下文都是有效 token 的凸组合。 -/
theorem context_convex (score : Fin k → Fin n → ℝ) (m : Fin n → ℝ)
    (z : Fin n → ℝ) (q : Fin k) :
    (∑ j : Fin n, alpha (conditionalScores score q) m j • z j)
      = pooled (conditionalScores score q) m z := rfl

/-- 多个 query 的等权平均仍是非负权重，且权重总和为 1。

`β q j = α q j / k` 是先对每个 query 归一化、再对 `k` 个 query 取平均后的
token 系数。这里要求 `0 < k`，与生产实现的 `num_queries ≥ 1` 对应。 -/
def averagedAlpha (score : Fin k → Fin n → ℝ) (m : Fin n → ℝ)
    (q : Fin k) (j : Fin n) : ℝ :=
  (k : ℝ)⁻¹ * alpha (conditionalScores score q) m j

theorem averagedAlpha_nonneg (score : Fin k → Fin n → ℝ) (m : Fin n → ℝ)
    (hm : ∀ j, 0 ≤ m j) (hne : ∃ j, 0 < m j) (q : Fin k) (j : Fin n) :
    0 ≤ averagedAlpha score m q j := by
  unfold averagedAlpha
  exact mul_nonneg (inv_nonneg.mpr (Nat.cast_nonneg k))
    (alpha_nonneg _ m hm hne j)

theorem averagedAlpha_sum_one {k : ℕ} (hk : 0 < k)
    (score : Fin k → Fin n → ℝ) (m : Fin n → ℝ)
    (hm : ∀ j, 0 ≤ m j) (hne : ∃ j, 0 < m j) :
    ∑ q : Fin k, ∑ j : Fin n, averagedAlpha score m q j = 1 := by
  simp only [averagedAlpha]
  have hq : ∀ q : Fin k, ∑ j : Fin n,
      alpha (conditionalScores score q) m j = 1 :=
    fun q => alpha_sum_one (conditionalScores score q) m hm hne
  calc
    ∑ q : Fin k, ∑ j : Fin n, (k : ℝ)⁻¹ * alpha (conditionalScores score q) m j
        = ∑ q : Fin k, (k : ℝ)⁻¹ * ∑ j : Fin n,
            alpha (conditionalScores score q) m j := by
          apply Finset.sum_congr rfl
          intro q _
          rw [Finset.mul_sum]
    _ = ∑ _q : Fin k, (k : ℝ)⁻¹ := by simp_rw [hq, mul_one]
    _ = 1 := by
      simp [Finset.card_univ, Nat.cast_ne_zero.mpr (ne_of_gt hk)]

/-- 全空掩码时，底层 `pooled` 对任意条件分数均为零。

生产实现先对 safe-all-ones 掩码做 softmax，再用 `has` 将整行输出显式置零；
因此这里证明的是最终显式零分支所复用的同一代数边界，而不是声称空集合上的
未掩码 softmax 有定义。 -/
theorem empty_mask_output_zero (score : Fin k → Fin n → ℝ)
    (z : Fin n → ℝ) (q : Fin k) :
    pooled (conditionalScores score q) (fun _ => 0) z = 0 :=
  pooled_of_mask_zero _ _ z (fun _ => rfl)

end

end ConditionalCrossAttentionPool
