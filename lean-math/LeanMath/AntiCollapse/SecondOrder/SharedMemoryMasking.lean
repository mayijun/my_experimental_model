import Mathlib
import LeanMath.AntiCollapse.SecondOrder.CumulativeMemory

open BigOperators Finset

/-! # 双份 M̄ 可行性审计：私有矩 + 跨模态共享矩（math.md §2.2.14.15）

形式化「在每模态私有 $\bar M_m$ 之外，再维护一份全模态共享矩
$\bar M_{\text{shared}} = \mathrm{merge}(\bar M_i, \bar M_t)$」这一候选方向的**可行性**。
共享矩的逐维度标量核就是 `CumulativeMemory.pooled_var`（Chan 合并 = 全方差公式），
故本节**不重复证明**全方差分解，直接引用 `pooled_var` 的定义式，给出两条决定性命题：

  - **S1**（`s1_shared_healthy_if_private_healthy`）：若两模态各自方差 ≥ 目标 τ，
    则合并（共享）方差 ≥ τ。⇒ 共享健康被私有健康蕴含，共享在塌缩检测上**无增量信息**。
  - **S2**（`s2_shared_masks_collapse`）：存在构型使两模态**完全塌缩**（方差 = 0 < τ），
    但合并方差 ≥ τ（共享误报健康）。⇒ 共享矩**能掩盖塌缩**，不可作健康判据或损失驱动器。

两条都是纯 ℝ 代数（S2 用到 `Real.sqrt` 构造反例），无测度论、无 sorry、无新增公理。
按 AGENTS.md 规则 3，S2 的否定结论意味着 $\bar M_{\text{shared}}$ 不得驱动反塌缩损失或
门控 λ_m——本文件即是该停止决策的形式化凭据。
-/

namespace SharedMemoryMasking

/-- 方便书写：合并（共享）方差就是 `CumulativeMemory.pooled_var`。 -/
noncomputable def shared_var (nA mA mA2 nB mB mB2 : ℝ) : ℝ :=
  CumulativeMemory.pooled_var nA mA mA2 nB mB mB2

/-! ## S1：私有健康 ⇒ 共享健康（共享无增量检测信息） -/

/-- **S1**：两模态方差均 ≥ τ 时，合并（共享）方差 ≥ τ。
    组间项 $w_Aw_B(\mu_A-\mu_B)^2\ge 0$，故共享 ≥ 组内加权平均 ≥ τ。 -/
theorem s1_shared_healthy_if_private_healthy
    (τ nA nB mA mB mA2 mB2 : ℝ)
    (hnA : 0 < nA) (hnB : 0 < nB)
    (hA : τ ≤ mA2 / nA)
    (hB : τ ≤ mB2 / nB) :
    τ ≤ shared_var nA mA mA2 nB mB mB2 := by
  have hNpos : 0 < nA + nB := by linarith
  have hNne : nA + nB ≠ 0 := hNpos.ne'
  -- 组间项非负 ⇒ 共享 ≥ 组内加权和 / N
  have h_between_nonneg : 0 ≤ (nA * nB / (nA + nB)) * (mA - mB) ^ 2 := by
    apply mul_nonneg
    · apply div_nonneg <;> positivity
    · exact sq_nonneg _
  have h_sum_le : mA2 + mB2 ≤ mA2 + mB2 + (nA * nB / (nA + nB)) * (mA - mB) ^ 2 := by
    linarith [h_between_nonneg]
  have h_avg_le_shared : (mA2 + mB2) / (nA + nB) ≤ shared_var nA mA mA2 nB mB mB2 := by
    simp only [shared_var, CumulativeMemory.pooled_var, CumulativeMemory.pooled_m2]
    exact div_le_div_of_nonneg_right h_sum_le hNpos.le
  -- τ ≤ 组内加权和 / N
  have h1 : nA * τ ≤ mA2 := by
    have : nA * τ ≤ nA * (mA2 / nA) := by gcongr
    have : nA * (mA2 / nA) = mA2 := by
      field_simp [hnA.ne']
    linarith
  have h2 : nB * τ ≤ mB2 := by
    have : nB * τ ≤ nB * (mB2 / nB) := by gcongr
    have : nB * (mB2 / nB) = mB2 := by
      field_simp [hnB.ne']
    linarith
  have h_sum : (nA + nB) * τ ≤ mA2 + mB2 := by linarith
  have h_avg : τ ≤ (mA2 + mB2) / (nA + nB) := by
    calc τ
        = ((nA + nB) * τ) / (nA + nB) := by field_simp [hNne]
      _ ≤ (mA2 + mB2) / (nA + nB) := by gcongr
  exact le_trans h_avg h_avg_le_shared

/-! ## S2：共享能掩盖塌缩（核心否定） -/

/-- **S2**：存在构型使两模态完全塌缩（方差 = 0 < τ），但合并方差 ≥ τ。
    反例：$n_A=n_B=1$，两模态均为常数（$\sigma^2=0$），取 $\mu_A=2\sqrt\tau,\ \mu_B=0$，
    则 $\sigma^2_{\text{shared}}=\frac14(2\sqrt\tau)^2=\tau\ge\tau$。 -/
theorem s2_shared_masks_collapse (τ : ℝ) (hτ : 0 < τ) :
    ∃ (nA nB mA mB mA2 mB2 : ℝ),
      0 < nA ∧ 0 < nB ∧
      (mA2 / nA = 0) ∧   -- 模态 A 方差 = 0（完全塌缩）
      (mB2 / nB = 0) ∧   -- 模态 B 方差 = 0（完全塌缩）
      τ ≤ shared_var nA mA mA2 nB mB mB2 := by  -- 共享却报告健康
  refine' ⟨1, 1, 2 * Real.sqrt τ, 0, 0, 0, ?_⟩
  constructor; norm_num
  constructor; norm_num
  constructor; norm_num
  constructor; norm_num
  have hsq : (2 * Real.sqrt τ) ^ 2 = 4 * τ := by
    calc (2 * Real.sqrt τ) ^ 2
        = 4 * (Real.sqrt τ) ^ 2 := by ring
      _ = 4 * τ := by
        rw [Real.sq_sqrt (by linarith)]
  have h_main : shared_var 1 (2 * Real.sqrt τ) 0 1 0 0 = τ := by
    simp only [shared_var, CumulativeMemory.pooled_var, CumulativeMemory.pooled_m2]
    calc
      (0 + 0 + 1 * 1 / (1 + 1) * (2 * Real.sqrt τ - 0) ^ 2) / (1 + 1)
          = (1 * 1 / (1 + 1) * (2 * Real.sqrt τ) ^ 2) / (1 + 1) := by ring
        _ = (1 * 1 / (1 + 1) * (4 * τ)) / (1 + 1) := by rw [hsq]
        _ = τ := by field_simp; ring
  rw [h_main]

end SharedMemoryMasking
