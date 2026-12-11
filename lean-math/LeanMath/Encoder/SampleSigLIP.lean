import Mathlib
import LeanMath.Encoder.PairedContrastive

/-! # 样本级 SigLIP 对比损失：有限标量核心

对应 `math/active.md` §2.2.18。只验证单个正/负 logit 对的 softplus 非负性、
导数符号与等 logit 处的 ±1/2 排序压力；不证明多负样本全局最优、编码器参数
梯度非零、队列统计无偏、检索泛化或训练收敛。
-/

namespace SampleSigLIP

/-- 单个正样本 logit `a` 与负样本 logit `b` 的 softplus 形式：
`log(1 + exp(b - a))`。与 `PairedContrastive.pairLoss` 逐字相同。 -/
noncomputable def pairLoss (a b : ℝ) : ℝ :=
  Real.log (1 + Real.exp (b - a))

/-- 标量 SigLIP 对损失非负。 -/
theorem pairLoss_nonneg (a b : ℝ) : 0 ≤ pairLoss a b := by
  unfold pairLoss
  have h1 : (1 : ℝ) ≤ 1 + Real.exp (b - a) := by
    linarith [Real.exp_pos (b - a)]
  exact Real.log_nonneg h1

/-- 有限 logit 下 softplus 严格为正，不存在“零损失”的有限配对。 -/
theorem pairLoss_pos (a b : ℝ) : 0 < pairLoss a b := by
  unfold pairLoss
  have h1 : (1 : ℝ) < 1 + Real.exp (b - a) := by
    linarith [Real.exp_pos (b - a)]
  exact Real.log_pos h1

/-- 与既有配对对比文件中的定义一致。 -/
theorem pairLoss_eq_paired (a b : ℝ) :
    pairLoss a b = PairedContrastive.pairLoss a b := rfl

/-- 对正样本 logit 的导数；值为负。 -/
theorem hasDerivAt_pos (a b : ℝ) :
    HasDerivAt (fun x => pairLoss x b)
      (-(Real.exp (b - a) / (1 + Real.exp (b - a)))) a := by
  simpa [pairLoss, PairedContrastive.pairLoss] using
    PairedContrastive.pairLoss_hasDerivAt_correct a b

/-- 对负样本 logit 的导数；值为正。 -/
theorem hasDerivAt_neg (a b : ℝ) :
    HasDerivAt (fun x => pairLoss a x)
      (Real.exp (b - a) / (1 + Real.exp (b - a))) b := by
  simpa [pairLoss, PairedContrastive.pairLoss] using
    PairedContrastive.pairLoss_hasDerivAt_other a b

/-- 提高正样本 logit 会严格降低标量损失。 -/
theorem deriv_pos_neg (a b : ℝ) :
    deriv (fun x => pairLoss x b) a < 0 := by
  rw [(hasDerivAt_pos a b).deriv]
  have hpos : 0 < Real.exp (b - a) := Real.exp_pos _
  have hden : 0 < 1 + Real.exp (b - a) := by linarith
  have hfrac : 0 < Real.exp (b - a) / (1 + Real.exp (b - a)) :=
    div_pos hpos hden
  linarith

/-- 提高负样本 logit 会严格增加标量损失。 -/
theorem deriv_neg_pos (a b : ℝ) :
    0 < deriv (fun x => pairLoss a x) b := by
  rw [(hasDerivAt_neg a b).deriv]
  have hpos : 0 < Real.exp (b - a) := Real.exp_pos _
  have hden : 0 < 1 + Real.exp (b - a) := by linarith
  exact div_pos hpos hden

/-- 正负 logit 相等时，正/负方向的导数分别为 `-1/2` 与 `+1/2`。 -/
theorem equal_derivatives (a : ℝ) :
    deriv (fun x => pairLoss x a) a = -(1 / 2 : ℝ) ∧
    deriv (fun x => pairLoss a x) a = (1 / 2 : ℝ) := by
  constructor
  · have h := (hasDerivAt_pos a a).deriv
    norm_num [pairLoss] at h ⊢
    exact h
  · have h := (hasDerivAt_neg a a).deriv
    norm_num [pairLoss] at h ⊢
    exact h

end SampleSigLIP
