/-
Copyright (c) 2026 JEPA. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.

C209: finite scalar core of the caption token-bag auxiliary objective.

This file proves only binary-label BCE nonnegativity, its logit derivative and
its sign, the empty-list convention, and additivity for two shared-head
terms.  It does not prove semantic alignment, retrieval, generalization,
convergence, tokenizer semantics, or small-batch variance health.
-/

import Mathlib

namespace JEPA.CaptionBagObjective

noncomputable def softplus (x : ℝ) : ℝ := Real.log (1 + Real.exp x)

/-- Binary target encoded as a Bool: false=0, true=1. -/
noncomputable def bce (y : Bool) (x : ℝ) : ℝ :=
  softplus x - (if y then x else 0)

theorem one_add_exp_pos (x : ℝ) : 0 < 1 + Real.exp x := by
  have h := Real.exp_pos x
  linarith

theorem softplus_nonneg (x : ℝ) : 0 ≤ softplus x := by
  unfold softplus
  apply Real.log_nonneg
  have h := Real.exp_pos x
  linarith

theorem softplus_sub_self (x : ℝ) : softplus x - x = Real.log (1 + Real.exp (-x)) := by
  unfold softplus
  have hpos : 0 < 1 + Real.exp x := one_add_exp_pos x
  have h : 1 + Real.exp (-x) = (1 + Real.exp x) / Real.exp x := by
    rw [Real.exp_neg]
    field_simp [Real.exp_ne_zero x]
    ring
  rw [h, Real.log_div (ne_of_gt hpos) (Real.exp_ne_zero x), Real.log_exp]

theorem bce_nonneg (y : Bool) (x : ℝ) : 0 ≤ bce y x := by
  cases y with
  | false =>
      simpa [bce] using softplus_nonneg x
  | true =>
      simp only [bce, ite_true]
      rw [softplus_sub_self]
      apply Real.log_nonneg
      have h := Real.exp_pos (-x)
      linarith

theorem hasDerivAt_softplus (x : ℝ) :
    HasDerivAt softplus (Real.sigmoid x) x := by
  have hexp : HasDerivAt (fun z : ℝ => Real.exp z) (Real.exp x) x :=
    Real.hasDerivAt_exp x
  have hden : HasDerivAt (fun z : ℝ => 1 + Real.exp z) (0 + Real.exp x) x :=
    (hasDerivAt_const x (1 : ℝ)).add hexp
  have hlog := hden.log (ne_of_gt (one_add_exp_pos x))
  change HasDerivAt softplus ((0 + Real.exp x) / (1 + Real.exp x)) x at hlog
  have heq : Real.exp x / (1 + Real.exp x) = Real.sigmoid x := by
    rw [Real.sigmoid]
    rw [Real.exp_neg]
    field_simp [Real.exp_ne_zero x]
    ring
  rw [zero_add, heq] at hlog
  exact hlog

theorem hasDerivAt_bce (y : Bool) (x : ℝ) :
    HasDerivAt (bce y) (Real.sigmoid x - (if y then 1 else 0)) x := by
  have hs := hasDerivAt_softplus x
  cases y with
  | false =>
      have heq : bce false = softplus := by funext z; simp [bce]
      rw [heq]
      simpa using hs
  | true =>
      have hx : HasDerivAt (fun z : ℝ => z) 1 x := hasDerivAt_id x
      have hsub := hs.sub hx
      have heq : bce true = (fun z => softplus z - z) := by
        funext z; simp [bce]
      rw [heq]
      exact hsub

theorem bce_derivative_sign (y : Bool) (x : ℝ) :
    (y = false ∧ 0 < Real.sigmoid x - (if y then 1 else 0)) ∨
    (y = true ∧ Real.sigmoid x - (if y then 1 else 0) < 0) := by
  cases y with
  | false =>
      exact Or.inl ⟨rfl, by simpa using Real.sigmoid_pos x⟩
  | true =>
      exact Or.inr ⟨rfl, by simpa using Real.sigmoid_lt_one x⟩

/-- Empty content-target list: exact zero, no fabricated label or denominator. -/
noncomputable def listLoss (ys : List Bool) (xs : List ℝ) : ℝ :=
  (List.zipWith bce ys xs).sum

@[simp] theorem listLoss_nil : listLoss [] [] = 0 := by
  simp [listLoss]

theorem listLoss_nonneg (ys : List Bool) (xs : List ℝ) :
    0 ≤ listLoss ys xs := by
  induction ys generalizing xs with
  | nil => simp [listLoss]
  | cons y ys ih =>
      cases xs with
      | nil => simp [listLoss]
      | cons x xs =>
          simp only [listLoss, List.zipWith_cons_cons, List.sum_cons]
          exact add_nonneg (bce_nonneg y x) (ih xs)

/-- Two modalities sharing one output head add their scalar logit derivatives. -/
theorem shared_head_two_modalities_derivative (yI yT : Bool) (x : ℝ) :
    HasDerivAt (fun z => bce yI z + bce yT z)
      ((Real.sigmoid x - (if yI then 1 else 0)) +
       (Real.sigmoid x - (if yT then 1 else 0))) x := by
  exact (hasDerivAt_bce yI x).add (hasDerivAt_bce yT x)

end JEPA.CaptionBagObjective
