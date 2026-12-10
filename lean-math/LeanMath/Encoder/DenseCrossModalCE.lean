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

/-! ### C168: B=1/g 个微批的 CE 归一化

第 i 个微批有 `n i` 个实际 CE 目标，`loss i` 是该微批在非空目标集上的均值。
生产路径在 `n i=0` 时返回连接零，因此额外假设 `loss i=0`。这里只比较给定
mask 后的有限和/商；不证明任何归一化在随机 mask 下无偏、方差更小、收敛更快
或更有利于图文配对，也不形式化 autograd/DDP。
-/

/-- 有至少一个 CE 目标的微批。 -/
def activeMicrobatches {g : ℕ} (n : Fin g → ℕ) : Finset (Fin g) :=
  Finset.univ.filter (fun i => 0 < n i)

/-- 固定 `1/g` 的微批等权平均；Lean 的除零为零，但主定理另设 `0<g`。 -/
noncomputable def fixedGMicrobatchMean {g : ℕ} (loss : Fin g → ℝ) : ℝ :=
  (∑ i, loss i) / g

/-- 只在活跃微批上等权平均；无活跃微批时基数为零，商按 Lean 约定为零。 -/
noncomputable def activeMicrobatchMean {g : ℕ} (n : Fin g → ℕ) (loss : Fin g → ℝ) : ℝ :=
  (∑ i ∈ activeMicrobatches n, loss i) / (activeMicrobatches n).card

/-- 先汇总各微批目标损失总和，再除以全部目标 token 数。 -/
noncomputable def tokenTargetMean {g : ℕ} (n : Fin g → ℕ) (loss : Fin g → ℝ) : ℝ :=
  (∑ i, (n i : ℝ) * loss i) / ∑ i, (n i : ℝ)

private theorem sum_univ_eq_sum_active_of_vanishing {g : ℕ}
    (n : Fin g → ℕ) (f : Fin g → ℝ)
    (hzero : ∀ i, ¬ 0 < n i → f i = 0) :
    ∑ i, f i = ∑ i ∈ activeMicrobatches n, f i := by
  classical
  rw [← Finset.sum_filter_add_sum_filter_not
    Finset.univ (fun i => 0 < n i) f]
  have hnot : ∑ i ∈ Finset.univ.filter (fun i => ¬ 0 < n i), f i = 0 := by
    apply Finset.sum_eq_zero
    intro i hi
    exact hzero i (Finset.mem_filter.mp hi).2
  rw [hnot, add_zero]
  rfl

/-- 固定 `1/g` 等于活跃比例乘活跃微批均值；无活跃微批时两者都为零。 -/
theorem fixedG_eq_activeFraction_mul_activeMean {g : ℕ} (hg : 0 < g)
    (n : Fin g → ℕ) (loss : Fin g → ℝ)
    (hzero : ∀ i, n i = 0 → loss i = 0) :
    fixedGMicrobatchMean loss =
      ((activeMicrobatches n).card : ℝ) / g * activeMicrobatchMean n loss := by
  have hsum : ∑ i, loss i = ∑ i ∈ activeMicrobatches n, loss i := by
    apply sum_univ_eq_sum_active_of_vanishing
    intro i hi
    have hn : n i = 0 := Nat.eq_zero_of_not_pos hi
    exact hzero i hn
  rw [fixedGMicrobatchMean, hsum, activeMicrobatchMean]
  by_cases ha : (activeMicrobatches n).card = 0
  · have hempty : activeMicrobatches n = ∅ := Finset.card_eq_zero.mp ha
    rw [hempty]
    simp
  · have hg' : (g : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hg)
    have ha' : ((activeMicrobatches n).card : ℝ) ≠ 0 := by
      exact_mod_cast ha
    field_simp [hg', ha']

/-- 活跃微批目标数都为 k>0 时，token 加权等于活跃微批等权平均。
非活跃微批的 n=0 使其在 token 总和与计数中自然消失。 -/
theorem tokenTargetMean_eq_activeMean_of_equal_counts {g : ℕ}
    (n : Fin g → ℕ) (loss : Fin g → ℝ) (k : ℕ) (hk : 0 < k)
    (hcounts : ∀ i, 0 < n i → n i = k) :
    tokenTargetMean n loss = activeMicrobatchMean n loss := by
  classical
  have hnum : ∑ i, (n i : ℝ) * loss i
      = ∑ i ∈ activeMicrobatches n, (n i : ℝ) * loss i := by
    apply sum_univ_eq_sum_active_of_vanishing
    intro i hi
    have hn : n i = 0 := Nat.eq_zero_of_not_pos hi
    simp [hn]
  have hden : ∑ i, (n i : ℝ) = ∑ i ∈ activeMicrobatches n, (n i : ℝ) := by
    have h := sum_univ_eq_sum_active_of_vanishing n (fun i => (n i : ℝ)) (by
      intro i hi
      have hn : n i = 0 := Nat.eq_zero_of_not_pos hi
      simp [hn])
    exact h
  rw [tokenTargetMean, hnum, hden, activeMicrobatchMean]
  by_cases ha : (activeMicrobatches n).card = 0
  · have hempty : activeMicrobatches n = ∅ := Finset.card_eq_zero.mp ha
    rw [hempty]
    simp
  · have hsumL : ∑ i ∈ activeMicrobatches n, (n i : ℝ) * loss i
        = (k : ℝ) * ∑ i ∈ activeMicrobatches n, loss i := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i hi
      have hnpos : 0 < n i := (Finset.mem_filter.mp hi).2
      rw [hcounts i hnpos]
    have hsumN : ∑ i ∈ activeMicrobatches n, (n i : ℝ)
        = (activeMicrobatches n).card * (k : ℝ) := by
      have hconst : ∑ i ∈ activeMicrobatches n, (n i : ℝ)
          = ∑ i ∈ activeMicrobatches n, (k : ℝ) := by
        apply Finset.sum_congr rfl
        intro i hi
        exact_mod_cast hcounts i (Finset.mem_filter.mp hi).2
      rw [hconst, Finset.sum_const, nsmul_eq_mul]
    rw [hsumL, hsumN]
    have hk' : (k : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hk)
    have ha' : ((activeMicrobatches n).card : ℝ) ≠ 0 := by
      exact_mod_cast ha
    field_simp [hk', ha']

/-- 三种口径可以全部不同：n=(1,3,0)、均值损失 (2,4,0) 时，
固定 1/g 均值为 2，活跃微批均值为 3，token 加权为 7/2。 -/
theorem normalization_values_witness :
    fixedGMicrobatchMean (g := 3) (fun i => if i = 0 then 2 else if i = 1 then 4 else 0) = 2 ∧
    activeMicrobatchMean (g := 3) (fun i => if i = 0 then 1 else if i = 1 then 3 else 0)
        (fun i => if i = 0 then 2 else if i = 1 then 4 else 0) = 3 ∧
    tokenTargetMean (g := 3) (fun i => if i = 0 then 1 else if i = 1 then 3 else 0)
        (fun i => if i = 0 then 2 else if i = 1 then 4 else 0) = 7 / 2 := by
  have ha : activeMicrobatches (g := 3)
      (fun i => if i = 0 then 1 else if i = 1 then 3 else 0)
      = ({0, 1} : Finset (Fin 3)) := by
    ext i
    fin_cases i <;> simp [activeMicrobatches]
  constructor
  · norm_num [fixedGMicrobatchMean, Fin.sum_univ_three]
  · constructor
    · simp only [activeMicrobatchMean]
      rw [ha]
      norm_num [Fin.sum_univ_three]
    · norm_num [tokenTargetMean, Fin.sum_univ_three]

end DenseCrossModalCE
