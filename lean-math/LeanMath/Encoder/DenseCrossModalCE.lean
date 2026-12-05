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

end DenseCrossModalCE
