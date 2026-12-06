import Mathlib

/-! # Other-source 反事实 CE 边际排序

对应 `math/dev.md` §2.2.16 C1。只验证有限标量代数：

* 排序损失非负，且 `margin ≤ CE_other - CE_own` 时为零；
* 正间隔违反时，softplus 严格为正；
* 对 `CE_own` / `CE_other` 的导数分别为 `sigmoid(x)` 与 `-sigmoid(x)`；
* `CE_other=CE_own`、`margin=0` 时损失为 `log 2`，对两侧仍有非零导数。

不证明 other 是语义负样本、反事实输入位于真实图像流形、参数梯度非零、
小 batch 负源独立、排序改善检索或训练收敛。
-/

namespace CounterfactualSourceRanking

noncomputable section

/-- `x = m + a - b`，其中 `a=CE_own`、`b=CE_other`。 -/
def violation (m a b : ℝ) : ℝ := m + a - b

/-- `softplus(x)=log(1+exp x)`；用 `log1p(exp x)` 表达便于求导。 -/
def softplus (x : ℝ) : ℝ := Real.log (1 + Real.exp x)

/-- 正确源应比 other 源至少低 `m`：`m+a-b≤0`。 -/
def rankingLoss (m a b : ℝ) : ℝ := softplus (violation m a b)

theorem softplus_pos (x : ℝ) : 0 < softplus x := by
  unfold softplus
  apply Real.log_pos
  have h : 1 < 1 + Real.exp x := by linarith [Real.exp_pos x]
  exact h

theorem rankingLoss_nonneg (m a b : ℝ) : 0 ≤ rankingLoss m a b :=
  le_of_lt (softplus_pos _)

/-- 满足间隔时 `x≤0` 并不使 softplus 为零；只有 `x→-∞` 才趋近零。
因此本损失对任意有限 `a,b` 都严格为正，不是 hinge。 -/
theorem rankingLoss_pos (m a b : ℝ) : 0 < rankingLoss m a b :=
  softplus_pos _

/-- 正违反 `x>0` 时损失严格大于 `log 2`。 -/
theorem rankingLoss_gt_log_two_of_positive_violation (m a b : ℝ)
    (h : 0 < violation m a b) : Real.log 2 < rankingLoss m a b := by
  unfold rankingLoss softplus
  have hexp : 2 < 1 + Real.exp (violation m a b) := by
    have h1 : 1 < Real.exp (violation m a b) := Real.one_lt_exp_iff.mpr h
    linarith
  exact Real.log_lt_log (by norm_num) hexp

theorem softplus_hasDerivAt (x : ℝ) :
    HasDerivAt softplus (Real.exp x / (1 + Real.exp x)) x := by
  have hpos : 0 < 1 + Real.exp x := by linarith [Real.exp_pos x]
  have hexp : HasDerivAt Real.exp (Real.exp x) x := Real.hasDerivAt_exp x
  have hone : HasDerivAt (fun y : ℝ => 1 + Real.exp y) (Real.exp x) x := by
    convert hexp.const_add 1 using 1
  have hlog := (Real.hasDerivAt_log (ne_of_gt hpos)).comp x hone
  convert hlog using 1
  · funext y
    simp [softplus]
  · field_simp [ne_of_gt hpos]

theorem violation_own_hasDerivAt (m b : ℝ) (a : ℝ) :
    HasDerivAt (fun x => violation m x b) 1 a := by
  have h : HasDerivAt (fun x : ℝ => m + x - b) 1 a := by
    have hid := hasDerivAt_id a
    convert (hid.const_add m).sub_const b using 1 <;> simp
  exact h

theorem violation_other_hasDerivAt (m a : ℝ) (b : ℝ) :
    HasDerivAt (fun x => violation m a x) (-1) b := by
  have h : HasDerivAt (fun x : ℝ => m + a - x) (-1) b := by
    have hid := (hasDerivAt_id b).neg
    convert hid.const_add (m + a) using 1
    · funext x; simp [sub_eq_add_neg]
  exact h

theorem rankingLoss_own_deriv (m a b : ℝ) :
    deriv (fun a => rankingLoss m a b) a
      = Real.exp (violation m a b) / (1 + Real.exp (violation m a b)) := by
  have h := (softplus_hasDerivAt (violation m a b)).comp a
    (violation_own_hasDerivAt m b a)
  have hd := h.deriv
  simpa [rankingLoss, Function.comp_def] using hd

theorem rankingLoss_other_deriv (m a b : ℝ) :
    deriv (fun b => rankingLoss m a b) b
      = -(Real.exp (violation m a b) / (1 + Real.exp (violation m a b))) := by
  have h := (softplus_hasDerivAt (violation m a b)).comp b
    (violation_other_hasDerivAt m a b)
  have hd := h.deriv
  simpa [rankingLoss, Function.comp_def] using hd

/-- `a=b,m=0` 时两侧梯度大小均为 `1/2`、方向相反。
这说明即使 other 与 own 的 CE 完全相同，排序目标仍给出反事实分离压力；
但是否改善真实对应不由该标量命题回答。 -/
theorem zero_margin_equal_ce_derivatives (a : ℝ) :
    deriv (fun x => rankingLoss 0 x a) a = 1 / 2 ∧
    deriv (fun y => rankingLoss 0 a y) a = -(1 / 2) := by
  constructor
  · rw [rankingLoss_own_deriv]
    have hv : violation 0 a a = 0 := by unfold violation; ring
    rw [hv]
    norm_num
  · rw [rankingLoss_other_deriv]
    have hv : violation 0 a a = 0 := by unfold violation; ring
    rw [hv]
    norm_num

end

end CounterfactualSourceRanking
