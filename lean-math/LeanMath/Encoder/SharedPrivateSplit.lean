import Mathlib

/-! # 共享/私有架构分解的最优性（math.md §2.12）

形式化命题 D：在「共享因子 Y 与私有残差 S 独立、预测目标同时依赖二者」的
线性-高斯最小模型，且分解架构的私有通道能精确恢复 S 的理想化假设下，
把 Y 与 S 分到**独立通道**（共享产 Y、私有产 S）的分解架构，
其跨模态与同模态联合预测误差严格小于两个极端——
(a) 全共享（只产 Y，丢 S）与 (b) 全混合（共享产 Y+S）。
这不是对一般编码器、估计器或损失权重的全局最优性证明。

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

/-! ### 三架构的联合 MSE：跨模态项 + 同模态项

这是理想化的精确恢复模型，不是对任意编码器、估计器或损失权重的一般最优性证明：
分解架构的私有通道被假定能无损恢复 S，且两个目标都能精确预测。跨模态目标为 Y；
同模态目标为 Y+S。三种架构的误差分量如下：

| 架构 | 跨模态 MSE（预测 Y） | 同模态 MSE（预测 Y+S） | 联合 MSE |
| --- | --- | --- | --- |
| 全共享（只产 Y，丢 S） | 0 | vS | vS |
| 全混合（产 Y+S） | r_mix > 0 | 0 | r_mix |
| 分解（Y 与 S 分通道） | 0 | 0 | 0 |

按任务约定，联合目标直接取两项之和（等权），并把上述误差分量作为模型原语；
LMMSE 公式只为全混合的跨模态项 r_mix 提供代数解释，不参与同模态 vS 的推导。 -/

/-- 联合 MSE 的简单等权定义：跨模态 MSE + 同模态 MSE。 -/
def jointMse (crossModalMse sameModalMse : ℝ) : ℝ :=
  crossModalMse + sameModalMse

/-- 全共享：跨模态保留 Y，误差为 0；同模态丢失 S，误差为 vS。 -/
noncomputable def sharedOnlyJointMse (_vY vS : ℝ) : ℝ := jointMse 0 vS

/-- 全混合：同模态保留 Y+S，误差为 0；跨模态受 S 干扰，误差为 r_mix。 -/
noncomputable def mixedJointMse (vY vS : ℝ) : ℝ :=
  jointMse (lmmse_residual 1 1 vY vS) 0

/-- 分解：跨模态隔离 S、同模态由私有通道精确恢复 S，两项误差均为 0。 -/
noncomputable def splitJointMse (_vY _vS : ℝ) : ℝ := jointMse 0 0

/-- 分量恒等式：全共享的联合 MSE 确为 vS。 -/
theorem sharedOnly_jointMse_eq (vY vS : ℝ) :
    sharedOnlyJointMse vY vS = vS := by
  simp [sharedOnlyJointMse, jointMse]

/-- 分量恒等式：全混合的联合 MSE 确为正的跨模态 LMMSE 残差。 -/
theorem mixed_jointMse_eq (vY vS : ℝ) :
    mixedJointMse vY vS = lmmse_residual 1 1 vY vS := by
  simp [mixedJointMse, jointMse]

/-- 分量恒等式：分解的联合 MSE 为 0。 -/
theorem split_jointMse_eq (vY vS : ℝ) :
    splitJointMse vY vS = 0 := by
  simp [splitJointMse, jointMse]

/-- 旧名称的准确含义：它只给出两个极端各自的误差分量严格为正，
    并不是“分解联合误差严格更小”的完整比较；完整结论见
    `split_joint_mse_strictly_dominates_both_extremes`。为兼容既有引用保留。 -/
theorem split_joint_error_components (vY vS : ℝ) (hvY : 0 < vY) (hvS : 0 < vS) :
    0 < vS ∧ 0 < lmmse_residual 1 1 vY vS := by
  exact ⟨hvS, mixed_cross_modal_residual_pos vY vS hvY hvS⟩

/-- **命题 D（严格联合比较）**：在上述精确恢复 S 的理想化模型中，
    分解联合 MSE = 0，严格小于全共享的 vS > 0 与全混合的 r_mix > 0。 -/
theorem split_joint_mse_strictly_dominates_both_extremes
    (vY vS : ℝ) (hvY : 0 < vY) (hvS : 0 < vS) :
    splitJointMse vY vS < sharedOnlyJointMse vY vS ∧
      splitJointMse vY vS < mixedJointMse vY vS := by
  rw [split_jointMse_eq, sharedOnly_jointMse_eq, mixed_jointMse_eq]
  exact ⟨hvS, mixed_cross_modal_residual_pos vY vS hvY hvS⟩

/-- 兼容旧名：返回完整的联合 MSE 严格不等式合取。 -/
theorem split_dominates_both_extremes (vY vS : ℝ) (hvY : 0 < vY) (hvS : 0 < vS) :
    splitJointMse vY vS < sharedOnlyJointMse vY vS ∧
      splitJointMse vY vS < mixedJointMse vY vS :=
  split_joint_mse_strictly_dominates_both_extremes vY vS hvY hvS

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
