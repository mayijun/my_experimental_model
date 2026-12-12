/-
Copyright (c) 2026 JEPA. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.

C212 (DEV): calibration and weighting boundaries for a low-budget concept-bag
probe.

This file proves three finite scalar facts used by the low-budget tier-C
design:

* M1: soft-label BCE with `y ∈ [0,1]` is non-negative and has derivative
  `sigmoid x - y`;
* M6: a positive coordinate weight changes the derivative magnitude but not
  the zero-gradient condition, so frequency weighting alone cannot change the
  per-coordinate stationary target `sigmoid x = y`;
* M2: a constant readout whose bias is the logit of the marginal label rate
  is stationary.  The bag objective therefore has a collapsed/marginal
  stationary point and is NOT an anti-collapse mechanism;
* M4: an always-absent label (`y = 0`) has strictly positive logit derivative
  for every finite `x`, and a nonempty list of such coordinates has positive
  summed derivative.  This is the formal core of coverage bias; it does not
  quantify dataset-specific bias.

No theorem here proves convergence, semantic alignment, retrieval,
generalization, or that a particular training run collapses.
-/

import LeanMath.Reasoning.CaptionBagObjective

namespace JEPA.CaptionBagObjective

/-- Soft-label BCE: `y` may be any real, but non-negativity requires `y ∈ [0,1]`. -/
noncomputable def softBce (y x : ℝ) : ℝ := softplus x - y * x

theorem softBce_zero_label (x : ℝ) : softBce 0 x = bce false x := by
  simp [softBce, bce]

theorem softBce_one_label (x : ℝ) : softBce 1 x = bce true x := by
  simp [softBce, bce]

theorem softplus_sub_self_nonneg (x : ℝ) : 0 ≤ softplus x - x := by
  rw [softplus_sub_self]
  apply Real.log_nonneg
  have h := Real.exp_pos (-x)
  linarith

/-- M1 non-negativity for soft labels, by convex combination of the two
hard-label losses: `softBce y x = y * (softplus x - x) + (1-y) * softplus x`. -/
theorem softBce_nonneg {y x : ℝ} (hy0 : 0 ≤ y) (hy1 : y ≤ 1) :
    0 ≤ softBce y x := by
  have h1 : 0 ≤ softplus x - x := softplus_sub_self_nonneg x
  have h2 : 0 ≤ softplus x := softplus_nonneg x
  have hr : softBce y x = y * (softplus x - x) + (1 - y) * softplus x := by
    unfold softBce
    ring
  rw [hr]
  exact add_nonneg (mul_nonneg hy0 h1) (mul_nonneg (by linarith) h2)

/-- M1 derivative: `∂_x softBce y x = sigmoid x - y`. -/
theorem hasDerivAt_softBce (y x : ℝ) :
    HasDerivAt (softBce y) (Real.sigmoid x - y) x := by
  have hs := hasDerivAt_softplus x
  have hx : HasDerivAt (fun z : ℝ => y * z) y x := by
    simpa using (hasDerivAt_id x).const_mul y
  exact hs.sub hx

/-- M6: for `w > 0`, weighting preserves the zero-gradient set exactly. -/
theorem weighted_derivative_zero_iff {w y x : ℝ} (hw : 0 < w) :
    w * (Real.sigmoid x - y) = 0 ↔ Real.sigmoid x = y := by
  rw [mul_eq_zero]
  constructor
  · rintro (h | h)
    · exact absurd h (ne_of_gt hw)
    · linarith
  · intro h
    exact Or.inr (by linarith)

theorem hasDerivAt_weighted_softBce (w y x : ℝ) :
    HasDerivAt (fun z : ℝ => w * softBce y z)
      (w * (Real.sigmoid x - y)) x :=
  (hasDerivAt_softBce y x).const_mul w

/-- M6 specialization to the C209 hard-label derivative. -/
theorem weighted_bce_derivative_zero_iff {w : ℝ} (hw : 0 < w) (y : Bool) (x : ℝ) :
    w * (Real.sigmoid x - (if y then 1 else 0)) = 0 ↔
      Real.sigmoid x = (if y then 1 else 0) :=
  weighted_derivative_zero_iff hw

/-- Non-negative weighted soft loss for `w ≥ 0` and `y ∈ [0,1]`. -/
theorem weighted_softBce_nonneg {w y x : ℝ}
    (hw : 0 ≤ w) (hy0 : 0 ≤ y) (hy1 : y ≤ 1) :
    0 ≤ w * softBce y x :=
  mul_nonneg hw (softBce_nonneg hy0 hy1)

/-- Inverse sigmoid at an interior marginal rate `p ∈ (0,1)`. -/
noncomputable def logit (p : ℝ) : ℝ := Real.log (p / (1 - p))

theorem sigmoid_logit {p : ℝ} (hp0 : 0 < p) (hp1 : p < 1) :
    Real.sigmoid (logit p) = p := by
  have h1 : 0 < 1 - p := by linarith
  have hq : 0 < p / (1 - p) := div_pos hp0 h1
  unfold Real.sigmoid logit
  rw [Real.exp_neg, Real.exp_log hq]
  field_simp [ne_of_gt hp0, ne_of_gt h1]
  ring

/-- M2: the marginal logit makes the scalar derivative zero. -/
theorem marginal_logit_stationary {p : ℝ} (hp0 : 0 < p) (hp1 : p < 1) :
    Real.sigmoid (logit p) - p = 0 := by
  rw [sigmoid_logit hp0 hp1]
  ring

/-- M2 collapsed-readout witness: with zero head weight and bias equal to the
marginal logit, every pooled vector `z` gives the same zero derivative.  This
is an existence statement about a stationary head, not a claim that training
converges to it. -/
theorem constant_readout_stationary {p : ℝ} (hp0 : 0 < p) (hp1 : p < 1) (z : ℝ) :
    Real.sigmoid (0 * z + logit p) - p = 0 := by
  simpa using marginal_logit_stationary hp0 hp1

/-- M4: a coordinate whose label is always absent still receives a strictly
positive logit gradient (`sigmoid x > 0`). -/
theorem absent_label_deriv_pos (x : ℝ) : 0 < Real.sigmoid x - (0 : ℝ) := by
  simpa using Real.sigmoid_pos x

theorem weighted_absent_label_deriv_pos {w : ℝ} (hw : 0 < w) (x : ℝ) :
    0 < w * (Real.sigmoid x - (0 : ℝ)) :=
  mul_pos hw (absent_label_deriv_pos x)

theorem sigmoid_list_sum_nonneg : ∀ xs : List ℝ, 0 ≤ (xs.map Real.sigmoid).sum
  | [] => by simp
  | x :: xs => by
      simp only [List.map_cons, List.sum_cons]
      exact add_nonneg (le_of_lt (Real.sigmoid_pos x)) (sigmoid_list_sum_nonneg xs)

/-- M4 list form: a nonempty set of all-absent coordinates has positive
summed derivative, so absence is not a zero-gradient / ignored label. -/
theorem sigmoid_list_sum_pos_of_nonempty : ∀ xs : List ℝ, xs ≠ [] →
    0 < (xs.map Real.sigmoid).sum
  | [], h => absurd rfl h
  | [x], _ => by simpa using Real.sigmoid_pos x
  | x :: y :: ys, _ => by
      simp only [List.map_cons, List.sum_cons]
      have hx := Real.sigmoid_pos x
      have hrest : 0 < (Real.sigmoid y :: (ys.map Real.sigmoid)).sum := by
        have hy := Real.sigmoid_pos y
        have hys := sigmoid_list_sum_nonneg ys
        simp only [List.sum_cons]
        linarith
      simp only [List.sum_cons] at hrest
      linarith

/-! ### M3: shared-head weight-coordinate gradient

For one output coordinate and pooled vector `p`, varying weight entry `w j`
changes the logit by `δ * p j`.  Hence the loss derivative is
`(σ(u) - y) * p j`: the `(v,j)` entry of the outer product
`(σ(u) - y) pᵀ`.  Two modalities (and, more generally, a finite sample set)
add these contributions through the shared weight.

These statements are scalar/coordinate-wise.  They do not prove anything
about matrix-valued autograd implementations, encoder Jacobians, gradient
conflict, Adam updates, or convergence. -/

/-- Logit `u = ∑_j w_j p_j + b` for one output coordinate. -/
noncomputable def weightLogit {ι : Type*} [Fintype ι]
    (p : ι → ℝ) (b : ℝ) (w : ι → ℝ) : ℝ :=
  (∑ j, w j * p j) + b

theorem weightLogit_update {ι : Type*} [Fintype ι] [DecidableEq ι]
    (p : ι → ℝ) (b : ℝ) (w : ι → ℝ) (j : ι) (z : ℝ) :
    weightLogit p b (Function.update w j z) =
      z * p j + ((∑ k ∈ Finset.univ.erase j, w k * p k) + b) := by
  unfold weightLogit
  have hmem : j ∈ (Finset.univ : Finset ι) := Finset.mem_univ j
  rw [← Finset.add_sum_erase Finset.univ
    (fun k => Function.update w j z k * p k) hmem]
  simp only [Function.update_self]
  have herase : ∑ k ∈ Finset.univ.erase j, Function.update w j z k * p k =
      ∑ k ∈ Finset.univ.erase j, w k * p k := by
    apply Finset.sum_congr rfl
    intro k hk
    have hkj : k ≠ j := (Finset.mem_erase.mp hk).1
    rw [Function.update_of_ne hkj]
  rw [herase]
  ring

theorem hasDerivAt_weightLogit_update {ι : Type*} [Fintype ι] [DecidableEq ι]
    (p : ι → ℝ) (b : ℝ) (w : ι → ℝ) (j : ι) :
    HasDerivAt (fun z => weightLogit p b (Function.update w j z)) (p j) (w j) := by
  have hfun : (fun z => weightLogit p b (Function.update w j z)) =
      fun z => z * p j + ((∑ k ∈ Finset.univ.erase j, w k * p k) + b) := by
    funext z
    exact weightLogit_update p b w j z
  rw [hfun]
  have hmul := (hasDerivAt_id (w j)).mul_const (p j)
  have hadd := hmul.add_const ((∑ k ∈ Finset.univ.erase j, w k * p k) + b)
  simpa using hadd

set_option maxHeartbeats 800000 in
/-- M3 single-sample weight-coordinate derivative. -/
theorem hasDerivAt_bce_weight_coord {ι : Type*} [Fintype ι] [DecidableEq ι]
    (p : ι → ℝ) (b : ℝ) (w : ι → ℝ) (j : ι) (y : ℝ) :
    HasDerivAt (fun z => softBce y (weightLogit p b (Function.update w j z)))
      ((Real.sigmoid (weightLogit p b w) - y) * p j) (w j) := by
  have hinner := hasDerivAt_weightLogit_update p b w j
  have houter := hasDerivAt_softBce y
    (weightLogit p b (Function.update w j (w j)))
  have hcomp := houter.comp (w j) hinner
  have hupd : Function.update w j (w j) = w := Function.update_eq_self j w
  convert hcomp using 1
  · funext z
    rfl
  · rw [hupd]

/-- M3 two modalities sharing one head: the two outer-product entries add. -/
theorem shared_head_two_modalities_weight_coord_deriv
    {ι : Type*} [Fintype ι] [DecidableEq ι]
    (pI pT : ι → ℝ) (b : ℝ) (w : ι → ℝ) (j : ι) (yI yT : ℝ) :
    HasDerivAt
      (fun z => softBce yI (weightLogit pI b (Function.update w j z)) +
                softBce yT (weightLogit pT b (Function.update w j z)))
      ((Real.sigmoid (weightLogit pI b w) - yI) * pI j +
       (Real.sigmoid (weightLogit pT b w) - yT) * pT j) (w j) :=
  (hasDerivAt_bce_weight_coord pI b w j yI).add
    (hasDerivAt_bce_weight_coord pT b w j yT)

/-- M3 finite-sample form: derivative of a Finset sum is the sum of the
outer-product entries over samples. -/
theorem shared_head_batch_weight_coord_deriv
    {ι β : Type*} [Fintype ι] [DecidableEq ι]
    (s : Finset β) (p : β → ι → ℝ) (b : ℝ) (w : ι → ℝ)
    (j : ι) (y : β → ℝ) :
    HasDerivAt
      (fun z => ∑ k ∈ s, softBce (y k) (weightLogit (p k) b (Function.update w j z)))
      (∑ k ∈ s, (Real.sigmoid (weightLogit (p k) b w) - y k) * p k j) (w j) := by
  have hsum := HasDerivAt.sum
    (u := s)
    (A := fun k z => softBce (y k) (weightLogit (p k) b (Function.update w j z)))
    (A' := fun k => (Real.sigmoid (weightLogit (p k) b w) - y k) * p k j)
    (x := w j) (fun k _hk => hasDerivAt_bce_weight_coord (p k) b w j (y k))
  convert hsum using 1
  funext z
  simp

/-! ### M5: stop-gradient / frozen-trunk content derivative

`I` is the sample-level interface readout as a function of the content
variable `z`.  If `I` has zero Fréchet derivative at `z0` (the autograd
boundary created by `detach` or a frozen constant input), the bag loss has
zero content derivative by the chain rule.  This does NOT say the head-weight
gradient is zero: M3 applies with `p` equal to the detached pooled value.

The formal statement assumes the zero-Jacobian premise; it does not verify
that PyTorch `detach`, `no_grad`, or parameter freezing is implemented
correctly in the training loop.  In particular, freezing only the trunk
parameters does NOT by itself imply zero derivative with respect to a content
activation `z` that still carries autograd history; the bag branch must use
`detach`/`no_grad` or an independent frozen feature copy. -/

theorem content_grad_zero_of_interface_fderiv_zero
    {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (I : E → F) (z0 : E) (L : F → ℝ) (L' : F →L[ℝ] ℝ)
    (hI : HasFDerivAt I (0 : E →L[ℝ] F) z0)
    (hL : HasFDerivAt L L' (I z0)) :
    HasFDerivAt (fun z => L (I z)) (0 : E →L[ℝ] ℝ) z0 := by
  have hcomp := hL.comp z0 hI
  have hzero : (L'.comp (0 : E →L[ℝ] F)) = 0 := by
    ext v
    simp
  rw [hzero] at hcomp
  exact hcomp

/-- M5 global independence form: if `I z = i0` for every content `z`, no
differentiability assumption on `L` is needed because the composition is the
constant function `L i0`. -/
theorem stopgrad_content_zero
    {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (I : E → F) (i0 : F) (hI : ∀ z, I z = i0) (L : F → ℝ) (z0 : E) :
    HasFDerivAt (fun z => L (I z)) (0 : E →L[ℝ] ℝ) z0 := by
  have heq : (fun z => L (I z)) = fun _ : E => L i0 := by
    funext z
    rw [hI z]
  rw [heq]
  exact hasFDerivAt_const (L i0) z0

theorem sigmoid_zero_eq_half : Real.sigmoid 0 = 1 / 2 := by
  norm_num [Real.sigmoid]

/-- Without the stop-gradient premise, content derivative can be nonzero.
Scalar identity pooling and absent label at `z = 0` give `σ(0) = 1/2`. -/
theorem non_detached_content_deriv_witness :
    ∃ (f : ℝ → ℝ) (d : ℝ), HasDerivAt f d 0 ∧ d ≠ 0 := by
  refine ⟨fun z => softBce 0 z, Real.sigmoid 0, ?_, ?_⟩
  · simpa using hasDerivAt_softBce 0 0
  · rw [sigmoid_zero_eq_half]
    norm_num

end JEPA.CaptionBagObjective
