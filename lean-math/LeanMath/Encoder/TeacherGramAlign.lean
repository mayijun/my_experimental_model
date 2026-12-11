import Mathlib

/-! # 教师 Gram 锚定跨模态对齐：有限代数与检索 margin

对应 `math/active.md` §2.2.19 的 TGA1。这里只验证有限实矩阵层面的
非负性、零集、`G=1` 无负样本退化、常数塌缩正值，以及教师 margin 到
学生 top-1 的逐条目迁移。实现中的 `1/G²` 是正缩放，不改变零集。

不验证：向量 L2 归一化的完整实现、编码器 Jacobian 或参数梯度非零、
教师 pooler 的语义正确性、假负例、DDP、优化器更新、训练收敛或
held-out 检索泛化。
-/

namespace TeacherGramAlign

open Finset BigOperators

noncomputable section

/-- 未归一化的逐条目平方误差和；实现除以正数 `G²` 不改变零集。 -/
def gramLoss {G : ℕ} (A B : Fin G → Fin G → ℝ) : ℝ :=
  ∑ i : Fin G, ∑ j : Fin G, (A i j - B i j) ^ 2

/-- 逐条目平方误差和非负。 -/
theorem gramLoss_nonneg {G : ℕ} (A B : Fin G → Fin G → ℝ) :
    0 ≤ gramLoss A B := by
  unfold gramLoss
  apply Finset.sum_nonneg
  intro i _
  apply Finset.sum_nonneg
  intro j _
  exact sq_nonneg _

/-- 零集：损失为零当且仅当所有条目相等。 -/
theorem gramLoss_eq_zero_iff {G : ℕ} (A B : Fin G → Fin G → ℝ) :
    gramLoss A B = 0 ↔ ∀ i j, A i j = B i j := by
  unfold gramLoss
  constructor
  · intro h i j
    have hinner_nonneg : ∀ i : Fin G,
        0 ≤ ∑ j : Fin G, (A i j - B i j) ^ 2 :=
      fun i => Finset.sum_nonneg (fun j _ => sq_nonneg (A i j - B i j))
    have houter :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => hinner_nonneg i)).mp h
    have hi := houter i (Finset.mem_univ i)
    have hterm :=
      (Finset.sum_eq_zero_iff_of_nonneg
        (fun j _ => sq_nonneg (A i j - B i j))).mp hi
    have hj := hterm j (Finset.mem_univ j)
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp hj)
  · intro h
    apply Finset.sum_eq_zero
    intro i _
    apply Finset.sum_eq_zero
    intro j _
    rw [h i j]
    ring

/-- `G=1` 时 TGA 只有一个条目，没有 off-diagonal 排序压力。 -/
theorem gramLoss_one (a b : ℝ) :
    gramLoss (fun _ _ : Fin 1 => a) (fun _ _ : Fin 1 => b) = (a - b) ^ 2 := by
  unfold gramLoss
  simp

/-- 学生所有归一化行相同（Gram 全 1）时，损失为零当且仅当教师 Gram 也全 1。 -/
theorem collapsed_gram_loss_eq_zero_iff {G : ℕ}
    (T : Fin G → Fin G → ℝ) :
    gramLoss (fun _ _ => (1 : ℝ)) T = 0 ↔ ∀ i j, T i j = 1 := by
  rw [gramLoss_eq_zero_iff]
  constructor
  · intro h i j
    exact (h i j).symm
  · intro h i j
    exact (h i j).symm

/-- 若教师 Gram 不是全 1，常数塌缩（学生 Gram 全 1）严格正损失。 -/
theorem collapsed_gram_loss_pos {G : ℕ}
    (T : Fin G → Fin G → ℝ) (h : ∃ i j, T i j ≠ 1) :
    0 < gramLoss (fun _ _ => (1 : ℝ)) T := by
  have hnonneg : 0 ≤ gramLoss (fun _ _ : Fin G => (1 : ℝ)) T :=
    gramLoss_nonneg _ _
  have hne : gramLoss (fun _ _ : Fin G => (1 : ℝ)) T ≠ 0 := by
    intro hzero
    rcases h with ⟨i, j, hij⟩
    exact hij ((collapsed_gram_loss_eq_zero_iff T).mp hzero i j)
  exact lt_of_le_of_ne hnonneg (Ne.symm hne)

/-- **教师 margin 迁移**：若教师每行有间隔 `δ`，学生 Gram 逐条目误差不超过
`ε`，且 `2ε < δ`，则学生每行的对角条目严格大于所有非对角条目。它只说明
top-1 不翻转，不说明学生训练能达到该误差，也不说明教师 top-1 语义正确。 -/
theorem top1_of_margin {G : ℕ} (S_T S_U : Fin G → Fin G → ℝ)
    (δ ε : ℝ)
    (hδ : ∀ i j, j ≠ i → S_T i j + δ ≤ S_T i i)
    (hε : ∀ i j, |S_U i j - S_T i j| ≤ ε)
    (hmargin : 2 * ε < δ) :
    ∀ i j, j ≠ i → S_U i j < S_U i i := by
  intro i j hij
  have h1 : S_U i j ≤ S_T i j + ε := by
    have h := (abs_le.mp (hε i j)).2
    linarith
  have h2 : S_T i i - ε ≤ S_U i i := by
    have h := (abs_le.mp (hε i i)).1
    linarith
  have h3 : S_T i j + ε < S_T i i - ε := by
    have h := hδ i j hij
    linarith
  linarith

end

end TeacherGramAlign
