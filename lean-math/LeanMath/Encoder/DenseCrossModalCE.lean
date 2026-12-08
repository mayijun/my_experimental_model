import Mathlib
import LeanMath.Encoder.MaskedJepaLoss
import LeanMath.Reasoning.SharedZAlgebra

/-! # 全 mask query 上的 dense 跨模态文本 CE

对应 `math/dev.md` §2.2.16 的 D1。这里只验证有限目标集合与均值代数：

* 稀疏替换目标 `Y_rep` 是有效位置 `V` 的子集；
* 非负逐位置损失的稀疏总和不超过 dense 总和；
* `Y_rep=V` 时两个总和相等；
* 全 pad / 空有效位置时 dense 均值为零；
* 全 mask query 与原始标签无关由 `SharedZAlgebra` 既有定理覆盖。

不证明交叉熵学习动态、源梯度、注意力选择、语义配对或训练收益。
-/

namespace DenseCrossModalCE

open BigOperators Finset
open MaskedJepaLoss

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- dense 目标只由有效位置组成，等价于 `target=true` 的 masked mean。 -/
noncomputable def denseMean (valid : ι → Bool) (loss : ι → ℝ) : ℝ :=
  maskedMean valid (fun _ => true) loss

/-- 稀疏替换目标集合 `Y_rep = {i ∈ V | replaced i}`。 -/
def replacedActive (valid replaced : ι → Bool) : Finset ι :=
  Finset.univ.filter (fun i => valid i && replaced i)

theorem replacedActive_subset_valid (valid replaced : ι → Bool) :
    replacedActive valid replaced
      ⊆ Finset.univ.filter (fun i => active valid (fun _ => true) i) := by
  intro i hi
  have hv : valid i := by
    have hb : (valid i && replaced i) = true := by
      simpa [replacedActive] using hi
    exact Bool.and_eq_true_iff.mp hb |>.1
  simpa [active] using hv

/-- 非负逐位置损失下，稀疏目标的总和不超过全部有效位置的总和。 -/
theorem replacedSum_le_denseSum (valid replaced : ι → Bool) (loss : ι → ℝ)
    (hloss : ∀ i, 0 ≤ loss i) :
    ∑ i ∈ replacedActive valid replaced, loss i
      ≤ targetSum valid (fun _ => true) loss := by
  unfold targetSum
  exact Finset.sum_le_sum_of_subset_of_nonneg
    (replacedActive_subset_valid valid replaced)
    (fun i _hi _ => hloss i)

/-- 当所有有效位置都被替换时，稀疏目标集合就是 `V`，两者总和相等。 -/
theorem replacedSum_eq_denseSum_of_all_replaced (valid : ι → Bool) (loss : ι → ℝ)
    (h : ∀ i, valid i → replaced i) :
    ∑ i ∈ replacedActive valid replaced, loss i
      = targetSum valid (fun _ => true) loss := by
  unfold replacedActive targetSum
  congr 1
  apply Finset.filter_congr
  intro i _
  have hi : valid i → replaced i := h i
  simp only [active]
  by_cases hv : valid i <;> simp [hv, hi]

/-- 全 pad 时 dense 计数为 0、均值为 0。 -/
theorem denseMean_zero_of_no_valid (valid : ι → Bool) (loss : ι → ℝ)
    (h : ∀ i, ¬ valid i) : denseMean valid loss = 0 := by
  exact all_pad_target_zero valid loss h

/-- 所有位置有效时，`targetCount` 等于有限类型的基数。 -/
theorem targetCount_all_true (valid : ι → Bool) (h : ∀ i, valid i) :
    targetCount valid (fun _ => true) = Fintype.card ι := by
  unfold targetCount active
  simp [h, Finset.filter_true_of_mem (fun _ _ => True.intro)]

/-- 全 mask query 对任意两个原始标签序列给出相同的确定性编码器输入；
这是既有 `SharedZAlgebra` 定理的直接引用，不额外扩张其边界。 -/
theorem allMask_query_independent_of_raw_labels {α β : Type*} {n : ℕ}
    (E : (Fin n → α) → β) (rawX rawY : Fin n → α) (maskToken : α) :
    E (SharedZAlgebra.applyMask rawX (fun _ => true) maskToken)
      = E (SharedZAlgebra.applyMask rawY (fun _ => true) maskToken) :=
  SharedZAlgebra.allMask_encoder_independent_of_raw_labels E rawX rawY maskToken

/-! ### C52: 从 dense 有效目标中排除特殊/句界 token -/

/-- 非特殊内容目标：有效且不在显式 special 集合中。 -/
def contentActive (valid special : ι → Bool) : Finset ι :=
  Finset.univ.filter (fun i => active valid (fun _ => true) i && !special i)

/-- 被排除的特殊目标：有效且 special。 -/
def specialActive (valid special : ι → Bool) : Finset ι :=
  Finset.univ.filter (fun i => active valid (fun _ => true) i && special i)

theorem contentActive_subset_valid (valid special : ι → Bool) :
    contentActive valid special
      ⊆ Finset.univ.filter (fun i => active valid (fun _ => true) i) := by
  intro i hi
  have hb : (active valid (fun _ => true) i && !special i) = true := by
    simpa [contentActive] using hi
  have ha : active valid (fun _ => true) i = true := (Bool.and_eq_true_iff.mp hb).1
  simpa using ha

theorem contentActive_disjoint_special (valid special : ι → Bool) :
    Disjoint (contentActive valid special) (specialActive valid special) := by
  refine Finset.disjoint_left.mpr ?_
  intro i hc hs
  have hcb : (active valid (fun _ => true) i && !special i) = true := by
    simpa [contentActive] using hc
  have hsb : (active valid (fun _ => true) i && special i) = true := by
    simpa [specialActive] using hs
  have hnot : (!special i) = true := (Bool.and_eq_true_iff.mp hcb).2
  have hyes : special i = true := (Bool.and_eq_true_iff.mp hsb).2
  simp [hyes] at hnot

/-- 有效目标恰好分为非特殊内容与特殊两部分；这是求和分解而非均值单调性。 -/
theorem targetSum_eq_content_add_special
    (valid special : ι → Bool) (loss : ι → ℝ) :
    targetSum valid (fun _ => true) loss =
      ∑ i ∈ contentActive valid special, loss i
        + ∑ i ∈ specialActive valid special, loss i := by
  classical
  unfold targetSum contentActive specialActive
  let V := Finset.univ.filter (fun i => active valid (fun _ => true) i)
  let C := Finset.univ.filter (fun i => active valid (fun _ => true) i && !special i)
  let S := Finset.univ.filter (fun i => active valid (fun _ => true) i && special i)
  have hCS : Disjoint C S := by
    refine Finset.disjoint_left.mpr ?_
    intro i hc hs
    have hcb : (active valid (fun _ => true) i && !special i) = true := by simpa [C] using hc
    have hsb : (active valid (fun _ => true) i && special i) = true := by simpa [S] using hs
    have hnot : (!special i) = true := (Bool.and_eq_true_iff.mp hcb).2
    have hyes : special i = true := (Bool.and_eq_true_iff.mp hsb).2
    simp [hyes] at hnot
  have hUnion : C ∪ S = V := by
    ext i
    simp only [C, S, V, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_union]
    constructor
    · rintro (h | h)
      · exact (Bool.and_eq_true_iff.mp h).1
      · exact (Bool.and_eq_true_iff.mp h).1
    · intro h
      by_cases hs : special i
      · exact Or.inr (Bool.and_eq_true_iff.mpr ⟨h, hs⟩)
      · exact Or.inl (Bool.and_eq_true_iff.mpr ⟨h, by simp [hs]⟩)
  change ∑ i ∈ V, loss i = ∑ i ∈ C, loss i + ∑ i ∈ S, loss i
  rw [← Finset.sum_union hCS, hUnion]

/-- 若全部有效位置都是 special，则内容目标为空；实现必须走精确零均值旁路。 -/
theorem contentActive_empty_of_all_special (valid special : ι → Bool)
    (h : ∀ i, active valid (fun _ => true) i = true → special i = true) :
    contentActive valid special = ∅ := by
  simp only [contentActive, Finset.filter_eq_empty_iff]
  intro i _hi hv
  have ha : active valid (fun _ => true) i = true := (Bool.and_eq_true_iff.mp hv).1
  have hnot : (!special i) = true := (Bool.and_eq_true_iff.mp hv).2
  have hs : special i = true := h i ha
  simp [hs] at hnot

end DenseCrossModalCE
