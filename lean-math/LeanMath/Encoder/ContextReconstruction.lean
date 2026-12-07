import Mathlib

/-! # C14：masked-context 同模态重建的有效位置集合代数

对应 `math/dev.md` §2.2.16 C14。只证明 replaced-active 集合是有效集合的子集、
空集合均值为零、全部有效位置均被替换时两集合相等，以及非负损失的子集和上界。
不证明图像 patch 分母、稀疏文本 CE、softmax 数值稳定、decoder/encoder Jacobian、
真实 mask、DDP、优化收敛、跨模态配对或训练收益。
-/

namespace ContextReconstruction

open BigOperators Finset

noncomputable section

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

def active (valid replaced : ι → Bool) : Finset ι :=
  Finset.univ.filter (fun i => valid i && replaced i)

def validActive (valid : ι → Bool) : Finset ι :=
  Finset.univ.filter (fun i => valid i)

def lossSum (valid replaced : ι → Bool) (loss : ι → ℝ) : ℝ :=
  ∑ i ∈ active valid replaced, loss i

def lossMean (valid replaced : ι → Bool) (loss : ι → ℝ) : ℝ :=
  if (active valid replaced).card = 0 then 0
  else lossSum valid replaced loss / (active valid replaced).card

theorem active_subset_valid (valid replaced : ι → Bool) :
    active valid replaced ⊆ validActive valid := by
  intro i hi
  have h : (valid i && replaced i) = true := by simpa [active] using hi
  have hv := (Bool.and_eq_true_iff.mp h).1
  simpa [validActive] using hv

theorem active_subset_replaced (valid replaced : ι → Bool) (i : ι)
    (hi : i ∈ active valid replaced) : replaced i = true := by
  have h := (Finset.mem_filter.mp hi).2
  exact (Bool.and_eq_true_iff.mp h).2

theorem lossMean_empty (valid replaced : ι → Bool) (loss : ι → ℝ)
    (h : active valid replaced = ∅) : lossMean valid replaced loss = 0 := by
  rw [lossMean, h]
  simp

theorem active_eq_valid_of_all_replaced (valid replaced : ι → Bool)
    (h : ∀ i, valid i → replaced i) : active valid replaced = validActive valid := by
  ext i
  simp only [active, validActive, mem_filter, mem_univ, true_and]
  constructor
  · intro hi
    exact (Bool.and_eq_true_iff.mp hi).1
  · intro hv
    exact Bool.and_eq_true_iff.mpr ⟨hv, h i hv⟩

theorem lossSum_le_validSum (valid replaced : ι → Bool) (loss : ι → ℝ)
    (hloss : ∀ i, 0 ≤ loss i) :
    lossSum valid replaced loss ≤ ∑ i ∈ validActive valid, loss i := by
  unfold lossSum
  exact Finset.sum_le_sum_of_subset_of_nonneg
    (active_subset_valid valid replaced)
    (fun i _hi _ => hloss i)

end

end ContextReconstruction
