import Mathlib

/-!
# M2：有效位置 JEPA 损失、空集合与多模态归一化

对应 `math/current-contract.md` §2.1 的有效目标损失口径。这里把三个布尔概念显式分开：

* `valid`：非 pad、可参与统计的位置；mask token 仍是 valid；
* `target`：该位置是否计入 JEPA 目标损失，不等同于输入 mask；
* `active = valid && target`：本次真正参与分子的位置。

证明范围是有限求和与归一化代数。不证明余弦在零向量处的具体数值语义、
kernel 实现、梯度非零、DDP 通信实现或训练收益。
-/

namespace MaskedJepaLoss

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- 真正计入 JEPA 损失的位置。 -/
def active (valid target : ι → Bool) (i : ι) : Bool :=
  valid i && target i

/-- 有效目标位置数 `N_m`。 -/
def targetCount (valid target : ι → Bool) : ℕ :=
  (Finset.univ.filter (fun i => active valid target i)).card

/-- 有效目标位置的损失和 `S_m`。 -/
def targetSum (valid target : ι → Bool) (loss : ι → ℝ) : ℝ :=
  ∑ i ∈ Finset.univ.filter (fun i => active valid target i), loss i

/-- 有效位置均值；`N_m=0` 时显式为零。 -/
noncomputable def maskedMean (valid target : ι → Bool) (loss : ι → ℝ) : ℝ :=
  if targetCount valid target = 0 then 0
  else targetSum valid target loss / (targetCount valid target : ℝ)

@[simp] theorem mem_active (valid target : ι → Bool) (i : ι) :
    i ∈ Finset.univ.filter (fun j => active valid target j) ↔
      valid i ∧ target i := by
  simp [active]

/-- **L1（无效位置不影响分子）**：两组损失在有效目标位置相同，则加权和相同。
特别是只修改 pad 或非目标位置的 loss，不会改变结果。 -/
theorem targetSum_congr_on_active (valid target : ι → Bool)
    (lossX lossY : ι → ℝ)
    (h : ∀ i, valid i → target i → lossX i = lossY i) :
    targetSum valid target lossX = targetSum valid target lossY := by
  unfold targetSum
  apply Finset.sum_congr rfl
  intro i hi
  have hv : valid i := (mem_active valid target i).mp hi |>.1
  have ht : target i := (mem_active valid target i).mp hi |>.2
  exact h i hv ht

/-- **L1M（无效位置不影响均值）**：在 L1 的相同前提下，完整 masked mean 相同。 -/
theorem maskedMean_congr_on_active (valid target : ι → Bool)
    (lossX lossY : ι → ℝ)
    (h : ∀ i, valid i → target i → lossX i = lossY i) :
    maskedMean valid target lossX = maskedMean valid target lossY := by
  unfold maskedMean
  rw [targetSum_congr_on_active valid target lossX lossY h]

/-- **L2（全无效集合为零）**：没有有效目标位置时，计数为 0，均值走零分支。 -/
theorem all_invalid_zero (valid target : ι → Bool) (loss : ι → ℝ)
    (hempty : ∀ i, ¬ (valid i ∧ target i)) :
    targetCount valid target = 0 ∧ maskedMean valid target loss = 0 := by
  have hfilter : Finset.univ.filter (fun i => active valid target i) = ∅ := by
    apply Finset.eq_empty_of_forall_notMem
    intro i hi
    have hv := (mem_active valid target i).mp hi |>.1
    have ht := (mem_active valid target i).mp hi |>.2
    exact hempty i ⟨hv, ht⟩
  constructor
  · simp [targetCount, hfilter]
  · simp [maskedMean, targetCount, hfilter]

/-- 文本全 pad 且目标取全部 valid 位置时，是 L2 的直接实例。 -/
theorem all_pad_target_zero (valid : ι → Bool) (loss : ι → ℝ)
    (hpad : ∀ i, ¬ valid i) :
    maskedMean valid (fun _ => true) loss = 0 := by
  apply (all_invalid_zero valid (fun _ => true) loss ?_).2
  intro i hi
  exact hpad i hi.1

/-- **L3（存在有效目标时计数为正）**。 -/
theorem targetCount_pos_of_exists (valid target : ι → Bool)
    (hex : ∃ i, valid i ∧ target i) : 0 < targetCount valid target := by
  rcases hex with ⟨i, hv, ht⟩
  apply Finset.card_pos.mpr
  exact ⟨i, (mem_active valid target i).mpr ⟨hv, ht⟩⟩

/-- **L3R（正计数的实数归一化分母为正）**。 -/
theorem normalizer_positive_of_count_pos (valid target : ι → Bool)
    (h : 0 < targetCount valid target) :
    0 < (targetCount valid target : ℝ) := by
  exact_mod_cast h

/-- 计数为零时均值为零，不执行除零。 -/
theorem maskedMean_zero_of_count_zero (valid target : ι → Bool) (loss : ι → ℝ)
    (h : targetCount valid target = 0) :
    maskedMean valid target loss = 0 := by
  simp [maskedMean, h]

/-- **L4（共享 Z-JEPA 的模态分解）**：一个共享预测器对应同一个风险函数，
总损失按显式模态权重分解；两个 `P` 只是同一参数在不同模态上的调用。 -/
noncomputable def sharedJepaLoss (alphaI alphaT : ℝ)
    (validI targetI validT targetT : ι → Bool)
    (lossI lossT : ι → ℝ) : ℝ :=
  alphaI * maskedMean validI targetI lossI
    + alphaT * maskedMean validT targetT lossT

theorem sharedJepa_weighted_sum (alphaI alphaT : ℝ)
    (validI targetI validT targetT : ι → Bool)
    (lossI lossT : ι → ℝ) :
    sharedJepaLoss alphaI alphaT validI targetI validT targetT lossI lossT
      = alphaI * maskedMean validI targetI lossI
        + alphaT * maskedMean validT targetT lossT := by
  rfl

/-! ## 5. 梯度累积与 DDP：等权口径何时一致 -/

/-- 一个 optimizer window 内各 microbatch 的等权平均。 -/
noncomputable def microbatchAverage {g : ℕ} (loss : Fin g → ℝ) : ℝ :=
  (∑ k, loss k) / g

/-- 全 window 的有效 token 均值；分母为零时显式为零。 -/
noncomputable def globalTokenMean {g : ℕ} (count sum : Fin g → ℝ) : ℝ :=
  let totalCount := ∑ k, count k
  if totalCount = 0 then 0 else (∑ k, sum k) / totalCount

/-- 若每个 microbatch 的有效目标数相同且非零，则 microbatch 等权平均等于
全 window token 均值。`mean k` 是第 k 个 microbatch 的有效位置平均损失，
其损失和为 `c * mean k`。DDP 各 rank 等计数时同理。有效数不同时一般不成立。 -/
theorem microbatchAverage_eq_globalTokenMean_of_equal_counts {g : ℕ}
    (hg : 0 < g) (c : ℝ) (hc : c ≠ 0) (mean : Fin g → ℝ) :
    microbatchAverage mean
      = globalTokenMean (fun _ => c) (fun k => c * mean k) := by
  have hgR : (g : ℝ) ≠ 0 := by exact_mod_cast Nat.ne_of_gt hg
  unfold microbatchAverage globalTokenMean
  have hcount : ∑ _k : Fin g, c = (g : ℝ) * c := by
    simp [Finset.sum_const, nsmul_eq_mul]
  have hsum : ∑ k : Fin g, c * mean k = c * ∑ k, mean k := by
    rw [Finset.mul_sum]
  have htotal : (∑ _k : Fin g, c) ≠ 0 := by
    rw [hcount]
    exact mul_ne_zero hgR hc
  simp only [ite_eq_right htotal]
  rw [hcount, hsum]
  field_simp [hgR, hc]

/-- 两个 microbatch 的有效数为 1 和 100、平均损失为 0 和 1 时，
等权平均为 1/2，而全局 token 均值为 100/101。有效数不同时两种口径不等价。 -/
theorem unequal_counts_microbatchAverage_ne_globalTokenMean :
    microbatchAverage (![0, 1]) ≠
      globalTokenMean (![1, 100]) (![0, 100]) := by
  norm_num [microbatchAverage, globalTokenMean, Fin.sum_univ_two]

end MaskedJepaLoss
