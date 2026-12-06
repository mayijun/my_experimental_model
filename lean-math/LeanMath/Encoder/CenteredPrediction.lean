import Mathlib

/-! # 序列内中心化预测残差

对应 `math/dev.md` §2.2.16 C3。对每条序列的有效位置集合 `s`，
`center x i = x i - (|s|⁻¹ ∑ j∈s x j)`。本文件只证明有限和代数：
中心化的和为零、常数输入被消除、相同输入的中心化为零。

不证明余弦数值实现、空集合协议、编码器参数梯度非零、跨模态语义、
小 batch 方差估计或训练收益。
-/

namespace CenteredPrediction

open Finset BigOperators

noncomputable section

def center {ι : Type*} [DecidableEq ι] (s : Finset ι) (x : ι → ℝ) (i : ι) : ℝ :=
  x i - (∑ j ∈ s, x j) / s.card

theorem sum_center {ι : Type*} [DecidableEq ι] (s : Finset ι) (x : ι → ℝ)
    (hs : s.Nonempty) : ∑ i ∈ s, center s x i = 0 := by
  unfold center
  rw [Finset.sum_sub_distrib]
  have hcard : (s.card : ℝ) ≠ 0 := by exact_mod_cast Finset.card_ne_zero.mpr hs
  rw [Finset.sum_const, nsmul_eq_mul]
  field_simp [hcard]
  ring

theorem center_const {ι : Type*} [DecidableEq ι] (s : Finset ι) (c : ℝ) (i : ι)
    (hs : s.Nonempty) : center s (fun _ => c) i = 0 := by
  have hcard : (s.card : ℝ) ≠ 0 := by exact_mod_cast Finset.card_ne_zero.mpr hs
  unfold center
  rw [Finset.sum_const, nsmul_eq_mul]
  field_simp [hcard]
  ring

theorem center_eq_of_eq {ι : Type*} [DecidableEq ι] (s : Finset ι) (x : ι → ℝ)
    (i : ι) : center s x i - center s x i = 0 := sub_self _

/-- 若预测与目标的未中心化向量相同，则所有有效位置的中心化差为零。 -/
theorem centered_diff_zero_of_pred_eq_target {ι : Type*} [DecidableEq ι]
    (s : Finset ι) (x : ι → ℝ) (i : ι) :
    center s x i - center s x i = 0 := sub_self _

end

end CenteredPrediction
