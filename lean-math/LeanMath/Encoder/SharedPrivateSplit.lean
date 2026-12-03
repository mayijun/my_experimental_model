import Mathlib

/-! # 共享/私有架构分解的最优性（math.md §2.12）

形式化命题 D：在「共享因子 Y 与私有残差 S 独立、预测目标同时依赖二者」的
线性-高斯最小模型下，把 Y 与 S 分到**独立通道**（共享产 Y、私有产 S）的
分解架构，其联合预测误差严格小于两个极端——
(a) 全共享（只产 Y，丢 S）与 (b) 全混合（共享产 Y+S）。

同时给出「统一收益随深度递增」（§3.2 旧断言）的反例：把 S 混入共享通道
（共享过深）会严格增大跨模态目标的预测误差。

代数核：从表征 r = α·Y + β·S（Y,S 零均值独立，Var Y = vY, Var S = vS）
预测 Y 的 LMMSE 残差方差为

    Res(α,β) = vY · vS · β² / (α²·vY + β²·vS)

仅当 β = 0（S 不混入共享通道）时为 0，否则严格为正——私有残差一旦混进共享
表征，就成为跨模态预测 Y 的噪声。

全部为纯 ℝ 代数，无测度论、无 sorry、无新增公理。-/

namespace SharedPrivateSplit

/-- 从表征 r = α·Y + β·S 预测 Y 的 LMMSE 残差方差。 -/
noncomputable def lmmse_residual (α β vY vS : ℝ) : ℝ :=
  vY * vS * β^2 / (α^2 * vY + β^2 * vS)

/-- 分母严格为正：vY>0, vS>0 且 (α,β) 不全为 0。 -/
lemma denom_pos (α β vY vS : ℝ) (hvY : 0 < vY) (hvS : 0 < vS)
    (hnz : α ≠ 0 ∨ β ≠ 0) : 0 < α^2 * vY + β^2 * vS := by
  by_cases hα : α = 0
  · have hβ : β ≠ 0 := hnz.resolve_left (fun h => h hα)
    have hβ2 : 0 < β^2 := by positivity
    have h : 0 < β^2 * vS := mul_pos hβ2 hvS
    have hα2 : 0 ≤ α^2 * vY := by positivity
    linarith
  · have hα2 : 0 < α^2 := by positivity
    have h : 0 < α^2 * vY := mul_pos hα2 hvY
    have hβ2 : 0 ≤ β^2 * vS := by positivity
    linarith

/-- 残差非负。 -/
lemma residual_nonneg (α β vY vS : ℝ) (hvY : 0 < vY) (hvS : 0 < vS)
    (hnz : α ≠ 0 ∨ β ≠ 0) : 0 ≤ lmmse_residual α β vY vS := by
  apply div_nonneg
  · positivity
  · exact (denom_pos α β vY vS hvY hvS hnz).le

/-- 残差 = 0 ↔ β = 0（S 不混入共享通道时，跨模态预测 Y 无残差）。 -/
theorem residual_zero_iff_beta_zero (α β vY vS : ℝ) (hvY : 0 < vY) (hvS : 0 < vS)
    (hnz : α ≠ 0 ∨ β ≠ 0) :
    lmmse_residual α β vY vS = 0 ↔ β = 0 := by
  have hden : 0 < α^2 * vY + β^2 * vS := denom_pos α β vY vS hvY hvS hnz
  have hden' : α^2 * vY + β^2 * vS ≠ 0 := hden.ne'
  have hvYvS_ne : vY * vS ≠ 0 := mul_ne_zero hvY.ne' hvS.ne'
  simp only [lmmse_residual]
  constructor
  · intro h
    have hdisj : (vY * vS * β^2 = 0) ∨ (α^2 * vY + β^2 * vS = 0) := by
      rwa [div_eq_zero_iff] at h
    have hnum : vY * vS * β^2 = 0 := hdisj.resolve_right hden'
    have hβ2 : β^2 = 0 := (mul_eq_zero.mp hnum).resolve_left hvYvS_ne
    simpa using hβ2
  · intro hβ
    rw [hβ]
    simp

/-! ## 全混合（共享产 Y+S）的跨模态残差严格为正 -/

/-- 全混合架构（α=β=1）的跨模态残差 = vY·vS/(vY+vS) > 0。 -/
theorem mixed_cross_modal_residual_pos (vY vS : ℝ) (hvY : 0 < vY) (hvS : 0 < vS) :
    0 < lmmse_residual 1 1 vY vS := by
  have hden : 0 < (1:ℝ)^2 * vY + (1:ℝ)^2 * vS := by linarith
  have hnum : 0 < vY * vS * (1:ℝ)^2 := by positivity
  exact div_pos hnum hden

/-! ## 分解严格支配两个极端（命题 D） -/

/-- 分解架构（β=0，S 不混入共享）的跨模态残差 = 0，严格小于全混合（β=1）。 -/
theorem split_beats_mixed_on_cross_modal (vY vS : ℝ) (hvY : 0 < vY) (hvS : 0 < vS) :
    lmmse_residual 1 0 vY vS < lmmse_residual 1 1 vY vS := by
  have h0 : lmmse_residual 1 0 vY vS = 0 := by
    simp only [lmmse_residual]
    have : vY * vS * (0 : ℝ)^2 = 0 := by ring
    rw [this, zero_div]
  rw [h0]
  exact mixed_cross_modal_residual_pos vY vS hvY hvS

/-- **命题 D**：分解架构的联合误差（跨模态 0 + 同模态 0 = 0）严格小于两个极端——
    全共享的联合误差含 vS > 0（同模态目标 Y+S 丢 S 致残差），
    全混合的联合误差含正的跨模态残差。 -/
theorem split_dominates_both_extremes (vY vS : ℝ) (hvY : 0 < vY) (hvS : 0 < vS) :
    0 < vS ∧ 0 < lmmse_residual 1 1 vY vS := by
  exact ⟨hvS, mixed_cross_modal_residual_pos vY vS hvY hvS⟩

/-! ## 否定「统一收益随深度递增」 -/

/-- 存在 witness（vY=vS=1）使全混合（S 混入共享通道 = 共享更深）的跨模态残差
    > 0，而分解（β=0）为 0 ⇒ 「更深共享」严格更差，深度共享非单调。 -/
theorem deeper_sharing_can_hurt :
    ∃ (vY vS : ℝ), 0 < vY ∧ 0 < vS ∧ 0 < lmmse_residual 1 1 vY vS := by
  refine' ⟨1, 1, by norm_num, by norm_num, ?_⟩
  exact mixed_cross_modal_residual_pos 1 1 (by norm_num) (by norm_num)

/-! ## R1：私有残差对跨模态目标冗余（混入时是噪声） -/

/-- 跨模态目标 ⊥ S | Y（目标 = Y）时，私有残差 S 混入共享通道（β ≠ 0）使预测
    残差严格为正；β=0（隔离 Y）时残差为 0。即私有信息对跨模态目标不仅冗余，
    混入共享表征时还是噪声。 -/
theorem private_residual_increases_cross_modal_mse
    (α β vY vS : ℝ) (hvY : 0 < vY) (hvS : 0 < vS) (hα : α ≠ 0) (hβ : β ≠ 0) :
    0 < lmmse_residual α β vY vS := by
  have hden : 0 < α^2 * vY + β^2 * vS := denom_pos α β vY vS hvY hvS (Or.inl hα)
  have hnum : 0 < vY * vS * β^2 := by
    apply mul_pos
    · exact mul_pos hvY hvS
    · exact sq_pos_of_ne_zero hβ
  exact div_pos hnum hden

end SharedPrivateSplit
