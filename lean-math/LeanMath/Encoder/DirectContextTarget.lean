import Mathlib

/-! # C13：被替换位置 context→target 直接余弦损失的有限代数

对应 `math/dev.md` §2.2.16 C13。只定义有效位置集合上的 masked 余弦均值、
空集合零、同向量零、反向边界与计数关系。不证明 Torch eps/零向量协议、
真实 mask 生成、EMA target、编码器 Jacobian、参数梯度、跨模态对应或训练收益。
-/

namespace DirectContextTarget

open BigOperators Finset

noncomputable section

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

def cosine (x y : ι → ℝ) : ℝ :=
  (∑ i, x i * y i) / (Real.sqrt (∑ i, x i * x i) * Real.sqrt (∑ i, y i * y i))

def loss (x y : ι → ℝ) : ℝ := 1 - cosine x y

def active (targetValid replaced : ι → Bool) : Finset ι :=
  Finset.univ.filter (fun i => targetValid i && replaced i)

theorem active_subset_target (targetValid replaced : ι → Bool) (i : ι)
    (hi : i ∈ active targetValid replaced) : targetValid i = true := by
  have h := (Finset.mem_filter.mp hi).2
  simp only [Bool.and_eq_true] at h
  exact h.1

theorem active_subset_replaced (targetValid replaced : ι → Bool) (i : ι)
    (hi : i ∈ active targetValid replaced) : replaced i = true := by
  have h := (Finset.mem_filter.mp hi).2
  simp only [Bool.and_eq_true] at h
  exact h.2

theorem maskedLoss_empty (targetValid replaced : ι → Bool) (x y : ι → ι → ℝ)
    (h : active targetValid replaced = ∅) :
    (if (active targetValid replaced).card = 0 then (0 : ℝ)
     else (∑ i ∈ active targetValid replaced, loss (x i) (y i)) /
       (active targetValid replaced).card) = 0 := by
  rw [h]
  simp

theorem cosine_eq_one_same (x : ι → ℝ) (hx : x ≠ 0) : cosine x x = 1 := by
  have hpos : 0 < ∑ i, x i * x i := by
    rcases Function.ne_iff.mp hx with ⟨i, hi⟩
    apply Finset.sum_pos'
    · intro j _; exact mul_self_nonneg (x j)
    · exact ⟨i, Finset.mem_univ i, mul_self_pos.mpr hi⟩
  have hs : 0 < Real.sqrt (∑ i, x i * x i) := Real.sqrt_pos.mpr hpos
  unfold cosine
  rw [Real.mul_self_sqrt (le_of_lt hpos)]
  exact div_self (ne_of_gt hpos)

theorem loss_eq_zero_same (x : ι → ℝ) (hx : x ≠ 0) : loss x x = 0 := by
  unfold loss; rw [cosine_eq_one_same x hx]; ring

end

end DirectContextTarget
