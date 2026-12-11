import Mathlib

/-! # JEPA LN 后 L1/L2 目标的有限维代数

对应 `math/active.md` §2.2.24。这里只验证逐 token L1/L2 的非负与零集；
LayerNorm 的实现、cosine 对比、参数梯度、训练收益和跨模态对齐不在覆盖内。
-/

namespace JepaTarget

open Finset BigOperators

noncomputable section

/-- 逐 token L1（未做 `1/d` 正缩放，不改变零集）。 -/
def l1 {d : ℕ} (x y : Fin d → ℝ) : ℝ :=
  ∑ j : Fin d, |x j - y j|

/-- 逐 token L2（未做 `1/d` 正缩放，不改变零集）。 -/
def l2 {d : ℕ} (x y : Fin d → ℝ) : ℝ :=
  ∑ j : Fin d, (x j - y j) ^ 2

theorem l1_nonneg {d : ℕ} (x y : Fin d → ℝ) : 0 ≤ l1 x y := by
  unfold l1
  exact Finset.sum_nonneg (fun j _ => abs_nonneg _)

theorem l1_eq_zero_iff {d : ℕ} (x y : Fin d → ℝ) :
    l1 x y = 0 ↔ ∀ j, x j = y j := by
  unfold l1
  constructor
  · intro h j
    have hterm :=
      (Finset.sum_eq_zero_iff_of_nonneg
        (fun j _ => abs_nonneg (x j - y j))).mp h
    have hj := hterm j (Finset.mem_univ j)
    exact sub_eq_zero.mp (abs_eq_zero.mp hj)
  · intro h
    apply Finset.sum_eq_zero
    intro j _
    rw [h j]
    simp

theorem l2_nonneg {d : ℕ} (x y : Fin d → ℝ) : 0 ≤ l2 x y := by
  unfold l2
  exact Finset.sum_nonneg (fun j _ => sq_nonneg (x j - y j))

theorem l2_eq_zero_iff {d : ℕ} (x y : Fin d → ℝ) :
    l2 x y = 0 ↔ ∀ j, x j = y j := by
  unfold l2
  constructor
  · intro h j
    have hterm :=
      (Finset.sum_eq_zero_iff_of_nonneg
        (fun j _ => sq_nonneg (x j - y j))).mp h
    have hj := hterm j (Finset.mem_univ j)
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp hj)
  · intro h
    apply Finset.sum_eq_zero
    intro j _
    rw [h j]
    ring

end

end JepaTarget
