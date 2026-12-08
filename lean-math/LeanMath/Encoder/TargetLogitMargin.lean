import Mathlib

/-!
C100: finite scalar algebra for an other-source margin on mean target logits.

If `a = S_own` and `b = S_other`, define `x = m - a + b` and
`L = softplus x`.  These theorems prove positivity and the two scalar
derivative signs only.  They do not prove the real token-mean implementation,
logit boundedness, nonzero parameter gradients, optimizer behavior, retrieval,
semantic pairing, anti-collapse or training benefit.
-/

namespace TargetLogitMargin

noncomputable section

def softplus (x : ℝ) : ℝ := Real.log (1 + Real.exp x)

def violation (m a b : ℝ) : ℝ := m - a + b

def loss (m a b : ℝ) : ℝ := softplus (violation m a b)

theorem softplus_pos (x : ℝ) : 0 < softplus x := by
  unfold softplus
  apply Real.log_pos
  linarith [Real.exp_pos x]

theorem loss_pos (m a b : ℝ) : 0 < loss m a b :=
  softplus_pos _

theorem loss_gt_log_two_of_positive_violation (m a b : ℝ)
    (h : 0 < violation m a b) : Real.log 2 < loss m a b := by
  unfold loss softplus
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
    HasDerivAt (fun x => violation m x b) (-1) a := by
  have h : HasDerivAt (fun x : ℝ => m - x + b) (-1) a := by
    convert (hasDerivAt_id a).neg.const_add (m + b) using 1
    · funext x
      simp [sub_eq_add_neg, add_comm, add_left_comm, add_assoc]
  exact h

theorem violation_other_hasDerivAt (m a : ℝ) (b : ℝ) :
    HasDerivAt (fun x => violation m a x) 1 b := by
  have h : HasDerivAt (fun x : ℝ => m - a + x) 1 b := by
    convert (hasDerivAt_id b).const_add (m - a) using 1
    · funext x
      simp [sub_eq_add_neg, add_assoc]
  exact h

theorem loss_own_deriv (m a b : ℝ) :
    deriv (fun a => loss m a b) a
      = -(Real.exp (violation m a b) / (1 + Real.exp (violation m a b))) := by
  have h := (softplus_hasDerivAt (violation m a b)).comp a
    (violation_own_hasDerivAt m b a)
  have hd := h.deriv
  simpa [loss, Function.comp_def] using hd

theorem loss_other_deriv (m a b : ℝ) :
    deriv (fun b => loss m a b) b
      = Real.exp (violation m a b) / (1 + Real.exp (violation m a b)) := by
  have h := (softplus_hasDerivAt (violation m a b)).comp b
    (violation_other_hasDerivAt m a b)
  have hd := h.deriv
  simpa [loss, Function.comp_def] using hd

theorem zero_margin_equal_logit_derivatives (a : ℝ) :
    deriv (fun x => loss 0 x a) a = -(1 / 2) ∧
    deriv (fun y => loss 0 a y) a = 1 / 2 := by
  constructor
  · rw [loss_own_deriv]
    have hv : violation 0 a a = 0 := by unfold violation; ring
    rw [hv]
    norm_num
  · rw [loss_other_deriv]
    have hv : violation 0 a a = 0 := by unfold violation; ring
    rw [hv]
    norm_num

/-- Sufficient finite-margin condition for a negative violation. -/
theorem violation_nonpos_of_other_le_own_sub_margin
    {m a b : ℝ} (h : b ≤ a - m) : violation m a b ≤ 0 := by
  unfold violation
  linarith

end

end TargetLogitMargin
