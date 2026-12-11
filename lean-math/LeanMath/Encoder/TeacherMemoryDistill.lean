import Mathlib
import LeanMath.Encoder.TeacherGramAlign

/-! # 冻结教师记忆检索蒸馏：profile 误差与 top-1 margin

对应 `math/active.md` §2.2.21 的 TMRD1。只验证有限 profile 的
平方误差非负、零集、常数学生 profile 正值，以及教师 profile margin
到学生 top-1 的迁移。实现中的 `1/K` 与教师能量分母是正缩放/旁路，
不改变零集。

不验证：记忆漂移、教师语义、优化收敛、DDP、学生历史键质量或
held-out 检索泛化。
-/

namespace TeacherMemoryDistill

open Finset BigOperators

noncomputable section

/-- 未归一化的 profile 平方误差和；实现除以 `K>0` 不改变零集。 -/
def profileLoss {K : ℕ} (a b : Fin K → ℝ) : ℝ :=
  ∑ j : Fin K, (a j - b j) ^ 2

/-- profile 误差非负。 -/
theorem profileLoss_nonneg {K : ℕ} (a b : Fin K → ℝ) :
    0 ≤ profileLoss a b := by
  unfold profileLoss
  exact Finset.sum_nonneg (fun j _ => sq_nonneg (a j - b j))

/-- 零集：profile 误差为零当且仅当逐条目相等。 -/
theorem profileLoss_eq_zero_iff {K : ℕ} (a b : Fin K → ℝ) :
    profileLoss a b = 0 ↔ ∀ j, a j = b j := by
  unfold profileLoss
  constructor
  · intro h j
    have hterm :=
      (Finset.sum_eq_zero_iff_of_nonneg
        (fun j _ => sq_nonneg (a j - b j))).mp h
    have hj := hterm j (Finset.mem_univ j)
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp hj)
  · intro h
    apply Finset.sum_eq_zero
    intro j _
    rw [h j]
    ring

/-- 常数学生 profile（全 0）在教师 profile 有非零条目时严格正损失。 -/
theorem profileLoss_const_pos {K : ℕ} (b : Fin K → ℝ)
    (h : ∃ j, b j ≠ 0) :
    0 < profileLoss (fun _ => (0 : ℝ)) b := by
  have hnonneg : 0 ≤ profileLoss (fun _ : Fin K => (0 : ℝ)) b :=
    profileLoss_nonneg _ _
  have hne : profileLoss (fun _ : Fin K => (0 : ℝ)) b ≠ 0 := by
    intro hzero
    rcases h with ⟨j, hj⟩
    have hzero_all :=
      (profileLoss_eq_zero_iff (fun _ : Fin K => (0 : ℝ)) b).mp hzero
    exact hj (hzero_all j).symm
  exact lt_of_le_of_ne hnonneg (Ne.symm hne)

/-- **profile top-1 迁移**：若教师 profile 在 `i` 处有 margin `δ`，学生
profile 逐条目误差不超过 `ε`，且 `2ε < δ`，则学生 profile 在 `i` 处严格
最大。只说明候选集内排序不翻转，不说明教师排序语义正确或训练可达。 -/
theorem top1_of_profile_margin {K : ℕ}
    (sT sU : Fin K → ℝ) (i : Fin K) (δ ε : ℝ)
    (hδ : ∀ j, j ≠ i → sT j + δ ≤ sT i)
    (hε : ∀ j, |sU j - sT j| ≤ ε)
    (hmargin : 2 * ε < δ) :
    ∀ j, j ≠ i → sU j < sU i := by
  intro j hij
  have h1 : sU j ≤ sT j + ε := by
    have h := (abs_le.mp (hε j)).2
    linarith
  have h2 : sT i - ε ≤ sU i := by
    have h := (abs_le.mp (hε i)).1
    linarith
  have h3 : sT j + ε < sT i - ε := by
    have h := hδ j hij
    linarith
  linarith

end

end TeacherMemoryDistill
