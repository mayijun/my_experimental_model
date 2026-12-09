import Mathlib
import LeanMath.Encoder.LorentzConeTransport

/-!
C129: Hyperbolic Frechet uniqueness and the algebraic Ganea aperture bound.

This file proves only statements that are made explicit below.

* On the c=1 upper Lorentz sheet, q(x,y)=cosh d(x,y) >= 1.  We derive the
  hyperbolic triangle inequality from tangent-space Cauchy--Schwarz, then
  prove strict midpoint convexity of squared distances and uniqueness of a
  minimizer of a finite nonnegative weighted Frechet energy.  Existence of a
  minimizer is NOT asserted.
* For Ganea's aperture function, we prove the common-determinant sine-law
  core, the angle-order step giving sin(psi_b)sinh R_b <= sin(psi_a)sinh R_a,
  and the conversion to h(r)=r*sin psi(r)/(1-r^2).  We also prove that if h
  is non-increasing, the largest admissible pointwise aperture for fixed
  epsilon and K is the closed-form candidate, and that the epsilon threshold
  is equivalent to K <= epsilon/(1-epsilon^2).
  We do NOT prove the boundary-radius existence fact (for every r<r' there is
  a boundary point at radius r'), the full derivation of the angle-order
  hypotheses from nested-cone transitivity, or sufficiency of the candidate
  for global nested-cone transitivity.
-/

namespace HyperbolicMeanAndConeOptimality

open BigOperators Finset LorentzConeTransport

noncomputable section

variable {d : ℕ}

private def ladd (u v : LPoint 1 d) := vadd u v
private def lsmul (a : ℝ) (u : LPoint 1 d) := vsmul a u

private theorem ladd_right (p q r : LPoint 1 d) :
    lorentz 1 p (vadd q r) = lorentz 1 p q + lorentz 1 p r := by
  unfold lorentz vadd
  simp only [mul_add, Finset.sum_add_distrib]
  ring

private theorem ladd_left (p q r : LPoint 1 d) :
    lorentz 1 (vadd p q) r = lorentz 1 p r + lorentz 1 q r := by
  unfold lorentz vadd
  simp only [add_mul, Finset.sum_add_distrib]
  ring

private theorem lsmul_right (a : ℝ) (p q : LPoint 1 d) :
    lorentz 1 p (vsmul a q) = a * lorentz 1 p q := by
  unfold lorentz vsmul
  rw [show (∑ i, p.x i * (a * q.x i)) = a * ∑ i, p.x i * q.x i by
    simp_rw [show ∀ i, p.x i * (a * q.x i) = a * (p.x i * q.x i) from
      fun i => by ring]
    rw [Finset.mul_sum]]
  ring

private theorem lsmul_left (a : ℝ) (p q : LPoint 1 d) :
    lorentz 1 (vsmul a p) q = a * lorentz 1 p q := by
  unfold lorentz vsmul
  rw [show (∑ i, (a * p.x i) * q.x i) = a * ∑ i, p.x i * q.x i by
    simp_rw [show ∀ i, (a * p.x i) * q.x i = a * (p.x i * q.x i) from
      fun i => by ring]
    rw [Finset.mul_sum]]
  ring

private theorem lsymm (p q : LPoint 1 d) :
    lorentz 1 p q = lorentz 1 q p := by
  unfold lorentz
  simp only [mul_comm]

private theorem sum_sq_nonneg (z : Fin d → ℝ) : 0 ≤ spatialNormSq z := by
  exact Finset.sum_nonneg fun i _ => sq_nonneg _

private theorem sheet1 (x : LPoint 1 d) (hx : OnSheet 1 x) :
    x.t ^ 2 - spatialNormSq x.x = 1 := by
  simpa only [one_mul] using hx.1

theorem qdist_symm (a b : LPoint 1 d) : qdist 1 a b = qdist 1 b a := by
  unfold qdist
  simp only [one_mul]
  rw [mul_comm a.t b.t]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem qdist_self (x : LPoint 1 d) (hx : OnSheet 1 x) : qdist 1 x x = 1 :=
  qdist_self_of_onSheet 1 x hx

/-- Reverse spatial Cauchy--Schwarz on the upper sheet gives q>=1. -/
theorem qdist_ge_one (x y : LPoint 1 d)
    (hx : OnSheet 1 x) (hy : OnSheet 1 y) : 1 ≤ qdist 1 x y := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq
    (Finset.univ : Finset (Fin d)) x.x y.x
  have hx1 := sheet1 x hx
  have hy1 := sheet1 y hy
  have hxt : 1 ≤ x.t ^ 2 := by nlinarith [sum_sq_nonneg x.x]
  have hyt : 1 ≤ y.t ^ 2 := by nlinarith [sum_sq_nonneg y.x]
  have hxtpos : 0 < x.t := hx.2
  have hytpos : 0 < y.t := hy.2
  have hxpos0 : 0 ≤ x.t * y.t := mul_nonneg hxtpos.le hytpos.le
  have hxy_sq : (∑ i, x.x i * y.x i) ^ 2 ≤
      (x.t ^ 2 - 1) * (y.t ^ 2 - 1) := by
    have hX : spatialNormSq x.x = x.t ^ 2 - 1 := by linarith
    have hY : spatialNormSq y.x = y.t ^ 2 - 1 := by linarith
    change (∑ i, x.x i * y.x i) ^ 2 ≤
      spatialNormSq x.x * spatialNormSq y.x at hcs
    rw [hX, hY] at hcs
    exact hcs
  have hxy_le : ∑ i, x.x i * y.x i ≤
      Real.sqrt ((x.t ^ 2 - 1) * (y.t ^ 2 - 1)) := by
    have hnonneg : 0 ≤ (x.t ^ 2 - 1) * (y.t ^ 2 - 1) := by positivity
    have habs : |∑ i, x.x i * y.x i| ≤
        Real.sqrt ((x.t ^ 2 - 1) * (y.t ^ 2 - 1)) := by
      apply abs_le_of_sq_le_sq _ (Real.sqrt_nonneg _)
      rw [Real.sq_sqrt hnonneg]
      exact hxy_sq
    exact (le_abs_self _).trans habs
  have hsqrt_le : Real.sqrt ((x.t ^ 2 - 1) * (y.t ^ 2 - 1)) ≤ x.t * y.t - 1 := by
    have hrhs : 0 ≤ x.t * y.t - 1 := by nlinarith [mul_nonneg hxtpos.le hytpos.le]
    apply (Real.sqrt_le_left hrhs).2
    nlinarith [sq_nonneg (x.t * y.t), sq_nonneg (x.t - y.t)]
  unfold qdist
  simp only [one_mul]
  linarith

/-- Hyperbolic distance on the upper sheet, defined via arcosh q. -/
def hdist (x y : LPoint 1 d) : ℝ := Real.arcosh (qdist 1 x y)

theorem cosh_hdist (x y : LPoint 1 d)
    (hx : OnSheet 1 x) (hy : OnSheet 1 y) :
    Real.cosh (hdist x y) = qdist 1 x y := by
  exact Real.cosh_arcosh (qdist_ge_one x y hx hy)

theorem hdist_nonneg (x y : LPoint 1 d)
    (hx : OnSheet 1 x) (hy : OnSheet 1 y) : 0 ≤ hdist x y :=
  Real.arcosh_nonneg (qdist_ge_one x y hx hy)

/-! ## 1. Distance triangle inequality via tangent Cauchy--Schwarz -/

/-- Unit timelike radial vector used to project ambient vectors to T_x. -/
private def radial (x : LPoint 1 d) : LPoint 1 d :=
  ⟨x.x, x.t⟩

private theorem radial_eq_self (x : LPoint 1 d) : radial x = x := rfl

/-- Project an ambient vector orthogonally (Lorentz) onto x^⊥. -/
def tangentProject (x v : LPoint 1 d) : LPoint 1 d :=
  vadd v (vsmul (lorentz 1 x v) x)

theorem tangentProject_tangent (x v : LPoint 1 d)
    (hxx : lorentz 1 x x = -1) :
    tangentAt 1 x (tangentProject x v) := by
  unfold tangentAt tangentProject
  rw [ladd_right, lsmul_right, hxx]
  ring

private theorem tangentProject_lorentz (x u v : LPoint 1 d)
    (hxx : lorentz 1 x x = -1)
    (hu : tangentAt 1 x u) (hv : tangentAt 1 x v) :
    lorentz 1 (tangentProject x u) (tangentProject x v) = lorentz 1 u v := by
  have hxu : lorentz 1 x u = 0 := hu
  have hxv : lorentz 1 x v = 0 := hv
  have hux : lorentz 1 u x = 0 := by rw [lsymm]; exact hxu
  have hvx : lorentz 1 v x = 0 := by rw [lsymm]; exact hxv
  unfold tangentProject
  simp only [ladd_left, ladd_right,
    lsmul_left, lsmul_right]
  rw [hxx, hxu, hxv]
  ring

/-- On x^⊥ the Lorentz form is positive definite for an upper-sheet x. -/
theorem tangent_lorentz_nonneg (x u : LPoint 1 d)
    (hx : OnSheet 1 x) (hu : tangentAt 1 x u) :
    0 ≤ lorentz 1 u u := by
  have hxt : 0 < x.t := hx.2
  have hx1 : x.t ^ 2 - spatialNormSq x.x = 1 := sheet1 x hx
  have hu0 : ∑ i, x.x i * u.x i = x.t * u.t := by
    unfold tangentAt lorentz at hu
    linarith
  by_cases hX : spatialNormSq x.x = 0
  · have hxs : ∀ i, x.x i = 0 := by
      have hsq : ∑ i, x.x i ^ 2 = 0 := hX
      intro i
      have hnonneg : ∀ j ∈ Finset.univ, 0 ≤ x.x j ^ 2 := fun j _ => sq_nonneg _
      have hi : x.x i ^ 2 = 0 :=
        (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp hsq i (Finset.mem_univ i)
      nlinarith
    have hcross0 : ∑ i, x.x i * u.x i = 0 := by
      apply Finset.sum_eq_zero
      intro i _
      rw [hxs i]
      ring
    have hut : u.t = 0 := by
      rw [hcross0] at hu0
      exact (mul_eq_zero.mp hu0.symm).resolve_left (ne_of_gt hxt)
    unfold lorentz
    rw [hut]
    simp only [mul_zero, sub_zero]
    have hsum : (∑ i, u.x i * u.x i) = ∑ i, u.x i ^ 2 := by
      apply Finset.sum_congr rfl
      intro i _
      ring
    rw [hsum]
    exact Finset.sum_nonneg fun i _ => sq_nonneg (u.x i)
  · have hXpos : 0 < spatialNormSq x.x :=
      lt_of_le_of_ne (sum_sq_nonneg x.x) (Ne.symm hX)
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq
      (Finset.univ : Finset (Fin d)) x.x u.x
    have hcross : (x.t * u.t) ^ 2 ≤
        spatialNormSq x.x * ∑ i, u.x i ^ 2 := by
      rw [hu0] at hcs
      exact hcs
    have hxt2 : x.t ^ 2 = spatialNormSq x.x + 1 := by linarith
    have hcross' : (x.t ^ 2) * u.t ^ 2 ≤
        spatialNormSq x.x * ∑ i, u.x i ^ 2 := by
      have htt : (x.t * u.t) ^ 2 = x.t ^ 2 * u.t ^ 2 := by ring
      rw [htt] at hcross
      exact hcross
    rw [hxt2] at hcross'
    have hXq : 0 ≤ spatialNormSq x.x *
        (∑ i, u.x i ^ 2 - u.t ^ 2) := by nlinarith
    have hXq' : 0 ≤ (∑ i, u.x i ^ 2 - u.t ^ 2) * spatialNormSq x.x := by
      nlinarith
    have hq : 0 ≤ ∑ i, u.x i ^ 2 - u.t ^ 2 :=
      nonneg_of_mul_nonneg_left hXq' hXpos
    unfold lorentz
    have hut : u.t * u.t = u.t ^ 2 := by ring
    have hsum : (∑ i, u.x i * u.x i) = ∑ i, u.x i ^ 2 := by
      apply Finset.sum_congr rfl
      intro i _
      ring
    rw [hut, hsum]
    exact hq

/-- Cauchy--Schwarz for the positive semidefinite tangent form.  The proof
uses the discriminant of <u+av,u+av>; degenerate v is handled separately. -/
theorem tangent_cauchy_schwarz (x u v : LPoint 1 d)
    (hx : OnSheet 1 x) (hu : tangentAt 1 x u) (hv : tangentAt 1 x v) :
    lorentz 1 u v ^ 2 ≤ lorentz 1 u u * lorentz 1 v v := by
  have hqn : ∀ a : ℝ, 0 ≤ lorentz 1 (vadd u (vsmul a v))
      (vadd u (vsmul a v)) := fun a =>
    tangent_lorentz_nonneg x _ hx (by
      unfold tangentAt
      rw [ladd_right, lsmul_right]
      have hu0 : lorentz 1 x u = 0 := hu
      have hv0 : lorentz 1 x v = 0 := hv
      simp [hu0, hv0])
  have hexpand (a : ℝ) :
      lorentz 1 (vadd u (vsmul a v)) (vadd u (vsmul a v)) =
        lorentz 1 u u + 2 * a * lorentz 1 u v + a ^ 2 * lorentz 1 v v := by
    simp only [ladd_left, ladd_right,
      lsmul_left, lsmul_right]
    rw [lsymm v u]
    ring
  by_cases hvv : lorentz 1 v v = 0
  · -- If q(v,v)=0, positivity of every u+a v forces <u,v>=0.
    have hlin : ∀ a : ℝ, 0 ≤ lorentz 1 u u + 2 * a * lorentz 1 u v := by
      intro a
      have h := hqn a
      rw [hexpand a, hvv] at h
      simpa only [mul_zero, sq, add_zero] using h
    have huv : lorentz 1 u v = 0 := by
      by_contra hne
      have hneg : ∃ a : ℝ, lorentz 1 u u + 2 * a * lorentz 1 u v < 0 := by
        by_cases hsign : 0 < lorentz 1 u v
        · let a : ℝ := -(lorentz 1 u u + 1) / (2 * lorentz 1 u v)
          refine ⟨a, ?_⟩
          have hden : 2 * lorentz 1 u v ≠ 0 := by positivity
          have hcancel : 2 * a * lorentz 1 u v = -(lorentz 1 u u + 1) := by
            dsimp [a]
            field_simp [hden]
          linarith
        · have hsign' : lorentz 1 u v < 0 :=
            lt_of_le_of_ne (by linarith) hne
          let a : ℝ := -(lorentz 1 u u + 1) / (2 * lorentz 1 u v)
          refine ⟨a, ?_⟩
          have hden : 2 * lorentz 1 u v ≠ 0 := by
            exact mul_ne_zero two_ne_zero hne
          have hcancel : 2 * a * lorentz 1 u v = -(lorentz 1 u u + 1) := by
            dsimp [a]
            field_simp [hden]
          linarith
      rcases hneg with ⟨a, ha⟩
      linarith [hlin a]
    rw [huv, hvv]
    norm_num
  · have hvv_nonneg : 0 < lorentz 1 v v :=
      lt_of_le_of_ne (tangent_lorentz_nonneg x v hx hv) (Ne.symm hvv)
    set a : ℝ := -lorentz 1 u v / lorentz 1 v v
    have ha := hqn a
    rw [hexpand a] at ha
    have hne : lorentz 1 v v ≠ 0 := ne_of_gt hvv_nonneg
    have hdisc : lorentz 1 u v ^ 2 ≤ lorentz 1 u u * lorentz 1 v v := by
      have hmul := mul_nonneg ha hvv_nonneg.le
      have hidentity :
          (lorentz 1 u u + 2 * a * lorentz 1 u v +
              a ^ 2 * lorentz 1 v v) * lorentz 1 v v =
            lorentz 1 u u * lorentz 1 v v - lorentz 1 u v ^ 2 := by
        dsimp [a]
        field_simp [hne]
        ring
      rw [hidentity] at hmul
      nlinarith
    exact hdisc

/-! ## 2. Equality q=1 and the distance triangle inequality -/

theorem qdist_eq_one_implies_eq (a b : LPoint 1 d)
    (ha : OnSheet 1 a) (hb : OnSheet 1 b) (hq : qdist 1 a b = 1) : a = b := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq
    (Finset.univ : Finset (Fin d)) a.x b.x
  have hX : spatialNormSq a.x = a.t ^ 2 - 1 := by linarith [sheet1 a ha]
  have hY : spatialNormSq b.x = b.t ^ 2 - 1 := by linarith [sheet1 b hb]
  have hZ : ∑ i, a.x i * b.x i = a.t * b.t - 1 := by
    unfold qdist at hq
    linarith
  have hcs' : (a.t * b.t - 1) ^ 2 ≤ (a.t ^ 2 - 1) * (b.t ^ 2 - 1) := by
    change (∑ i, a.x i * b.x i) ^ 2 ≤
      spatialNormSq a.x * spatialNormSq b.x at hcs
    rw [← hZ]
    calc
      (∑ i, a.x i * b.x i) ^ 2 ≤
          spatialNormSq a.x * spatialNormSq b.x := hcs
      _ = (a.t ^ 2 - 1) * (b.t ^ 2 - 1) := by rw [hX, hY]
  have htt : a.t = b.t := by nlinarith [sq_nonneg (a.t - b.t)]
  have hXeqY : spatialNormSq a.x = spatialNormSq b.x := by
    rw [hX, hY, htt]
  have hZeq : ∑ i, a.x i * b.x i = spatialNormSq a.x := by
    rw [hZ, htt]
    nlinarith [sheet1 a ha]
  have hsum : ∑ i, (a.x i - b.x i) ^ 2 = 0 := by
    calc
      ∑ i, (a.x i - b.x i) ^ 2 =
          spatialNormSq a.x + spatialNormSq b.x - 2 * ∑ i, a.x i * b.x i := by
        unfold spatialNormSq
        simp only [sub_sq, Finset.sum_sub_distrib, Finset.sum_add_distrib]
        rw [show (∑ i : Fin d, 2 * a.x i * b.x i) =
            2 * ∑ i, a.x i * b.x i by
          rw [show (fun i => 2 * a.x i * b.x i) =
              (fun i => 2 * (a.x i * b.x i)) from funext fun i => by ring]
          rw [← Finset.mul_sum]]
        ring
      _ = 0 := by nlinarith
  have hxs : ∀ i, a.x i = b.x i := by
    have hnonneg : ∀ i ∈ Finset.univ, 0 ≤ (a.x i - b.x i) ^ 2 :=
      fun i _ => sq_nonneg _
    intro i
    have hi : (a.x i - b.x i) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp hsum i (Finset.mem_univ i)
    nlinarith
  cases a with
  | mk ax at_ =>
    cases b with
    | mk bx bt =>
      simp only [LPoint.mk.injEq]
      constructor
      · funext i
        exact hxs i
      · exact htt

theorem hdist_pos_of_ne (a b : LPoint 1 d)
    (ha : OnSheet 1 a) (hb : OnSheet 1 b) (hne : a ≠ b) :
    0 < hdist a b := by
  have hq1 : 1 < qdist 1 a b := by
    by_contra h
    have hle : qdist 1 a b ≤ 1 := by linarith
    have hge := qdist_ge_one a b ha hb
    have heq : qdist 1 a b = 1 := by linarith
    exact hne (qdist_eq_one_implies_eq a b ha hb heq)
  exact Real.arcosh_pos hq1

/-- Lorentz decomposition b=(b-q(a,b)a)+q(a,b)a. -/
private theorem decompose_chord (a b : LPoint 1 d) :
    b = vadd (chordTangent 1 a b) (vsmul (qdist 1 a b) a) := by
  cases a with
  | mk ax at_ =>
    cases b with
    | mk bx bt =>
      congr 1
      · funext i
        simp [chordTangent, vadd, vsmul]
      · simp [chordTangent, vadd, vsmul]

theorem qdist_triangle (a b c : LPoint 1 d)
    (ha : OnSheet 1 a) (hb : OnSheet 1 b) (hc : OnSheet 1 c) :
    qdist 1 b c ≤ qdist 1 a b * qdist 1 a c +
      Real.sqrt (qdist 1 a b ^ 2 - 1) * Real.sqrt (qdist 1 a c ^ 2 - 1) := by
  have hqab := qdist_ge_one a b ha hb
  have hqac := qdist_ge_one a c ha hc
  have hqab2 : 0 ≤ qdist 1 a b ^ 2 - 1 := by nlinarith
  have hqac2 : 0 ≤ qdist 1 a c ^ 2 - 1 := by nlinarith
  have haa := lorentz_self_of_onSheet 1 a one_pos ha
  have hu := chordTangent_tangent 1 a b one_pos ha
  have hv := chordTangent_tangent 1 a c one_pos ha
  have huu := chordTangent_norm_sq 1 a b one_pos ha hb
  have hvv := chordTangent_norm_sq 1 a c one_pos ha hc
  have hcs := tangent_cauchy_schwarz a _ _ ha hu hv
  rw [huu, hvv] at hcs
  have habs : |lorentz 1 (chordTangent 1 a b) (chordTangent 1 a c)| ≤
      Real.sqrt (qdist 1 a b ^ 2 - 1) * Real.sqrt (qdist 1 a c ^ 2 - 1) := by
    have hprod_nonneg : 0 ≤ (qdist 1 a b ^ 2 - 1) * (qdist 1 a c ^ 2 - 1) :=
      mul_nonneg hqab2 hqac2
    have hsqrt_sq : (Real.sqrt (qdist 1 a b ^ 2 - 1) *
        Real.sqrt (qdist 1 a c ^ 2 - 1)) ^ 2 =
        (qdist 1 a b ^ 2 - 1) * (qdist 1 a c ^ 2 - 1) := by
      rw [mul_pow, Real.sq_sqrt hqab2, Real.sq_sqrt hqac2]
    apply abs_le_of_sq_le_sq _ (by positivity)
    rw [hsqrt_sq]
    simpa only [one_div, div_one] using hcs
  have hlow : -(Real.sqrt (qdist 1 a b ^ 2 - 1) *
      Real.sqrt (qdist 1 a c ^ 2 - 1)) ≤
      lorentz 1 (chordTangent 1 a b) (chordTangent 1 a c) :=
    (abs_le.mp habs).1
  have hub : lorentz 1 b c =
      -qdist 1 a b * qdist 1 a c +
        lorentz 1 (chordTangent 1 a b) (chordTangent 1 a c) := by
    conv_lhs => rw [decompose_chord a b, decompose_chord a c]
    simp only [ladd_left, ladd_right, lsmul_left, lsmul_right]
    have hua : lorentz 1 a (chordTangent 1 a b) = 0 := hu
    have hva : lorentz 1 a (chordTangent 1 a c) = 0 := hv
    have hbu : lorentz 1 (chordTangent 1 a b) a = 0 := by rw [lsymm]; exact hu
    rw [hva, hbu, haa]
    ring
  have hqbc : qdist 1 b c = -lorentz 1 b c := by
    have h := qdist_eq_neg_c_lorentz 1 b c
    simpa only [one_mul, neg_mul] using h
  rw [hqbc, hub]
  linarith

theorem hdist_triangle (a b c : LPoint 1 d)
    (ha : OnSheet 1 a) (hb : OnSheet 1 b) (hc : OnSheet 1 c) :
    hdist b c ≤ hdist a b + hdist a c := by
  have hqab := qdist_ge_one a b ha hb
  have hqac := qdist_ge_one a c ha hc
  have hqbc := qdist_ge_one b c hb hc
  have hA : hdist a b = Real.arcosh (qdist 1 a b) := rfl
  have hC : hdist a c = Real.arcosh (qdist 1 a c) := rfl
  have hsinh_ab : Real.sinh (hdist a b) = Real.sqrt (qdist 1 a b ^ 2 - 1) := by
    exact Real.sinh_arcosh hqab
  have hsinh_ac : Real.sinh (hdist a c) = Real.sqrt (qdist 1 a c ^ 2 - 1) := by
    exact Real.sinh_arcosh hqac
  have hcos_ab := cosh_hdist a b ha hb
  have hcos_ac := cosh_hdist a c ha hc
  have hcosh_sum : Real.cosh (hdist a b + hdist a c) =
      qdist 1 a b * qdist 1 a c +
        Real.sqrt (qdist 1 a b ^ 2 - 1) *
          Real.sqrt (qdist 1 a c ^ 2 - 1) := by
    rw [Real.cosh_add, hcos_ab, hcos_ac, hsinh_ab, hsinh_ac]
  have hle_q := qdist_triangle a b c ha hb hc
  rw [← hcosh_sum] at hle_q
  have hsum_nonneg : 0 ≤ hdist a b + hdist a c := by
    exact add_nonneg (hdist_nonneg a b ha hb) (hdist_nonneg a c ha hc)
  have hpos_qbc : 0 < qdist 1 b c := by linarith
  have hpos_sum : 0 < Real.cosh (hdist a b + hdist a c) := Real.cosh_pos _
  have har := (Real.arcosh_le_arcosh hpos_qbc hpos_sum).2 hle_q
  rwa [Real.arcosh_cosh hsum_nonneg] at har

/-- Reverse triangle bound in the form needed for two distances to z. -/
theorem abs_hdist_sub_le (a b z : LPoint 1 d)
    (ha : OnSheet 1 a) (hb : OnSheet 1 b) (hz : OnSheet 1 z) :
    |hdist a z - hdist b z| ≤ hdist a b := by
  have h1 : hdist a z ≤ hdist a b + hdist b z := by
    have h := hdist_triangle b a z hb ha hz
    have hsymm : hdist b a = hdist a b := by
      unfold hdist qdist
      simp only [one_mul]
      congr 2
      · ring
      · apply Finset.sum_congr rfl
        intro i _
        ring
    rw [hsymm] at h
    exact h
  have h2 : hdist b z ≤ hdist a b + hdist a z := by
    have h := hdist_triangle a b z ha hb hz
    linarith
  exact abs_le.mpr ⟨by linarith, by linarith⟩

/-! ## 3. Strict midpoint improvement and Frechet uniqueness -/

def midpointScale (a b : LPoint 1 d) : ℝ :=
  Real.sqrt (2 * (qdist 1 a b + 1))

def midpoint (a b : LPoint 1 d) : LPoint 1 d :=
  vsmul (1 / midpointScale a b) (vadd a b)

theorem midpointScale_pos (a b : LPoint 1 d)
    (ha : OnSheet 1 a) (hb : OnSheet 1 b) : 0 < midpointScale a b := by
  have hq := qdist_ge_one a b ha hb
  exact Real.sqrt_pos.2 (by linarith)

private theorem onSheet_of_lorentz_neg_one (x : LPoint 1 d)
    (ht : 0 < x.t) (hxx : lorentz 1 x x = -1) : OnSheet 1 x := by
  constructor
  · unfold lorentz at hxx
    have hsum : (∑ i, x.x i * x.x i) = spatialNormSq x.x := by
      simp [spatialNormSq, pow_two]
    rw [hsum] at hxx
    have htt : x.t * x.t = x.t ^ 2 := by ring
    rw [htt] at hxx
    linarith
  · exact ht

theorem midpoint_onSheet (a b : LPoint 1 d)
    (ha : OnSheet 1 a) (hb : OnSheet 1 b) : OnSheet 1 (midpoint a b) := by
  have hs := midpointScale_pos a b ha hb
  have hne : midpointScale a b ≠ 0 := ne_of_gt hs
  have haa := lorentz_self_of_onSheet 1 a one_pos ha
  have hbb := lorentz_self_of_onSheet 1 b one_pos hb
  have hab : lorentz 1 a b = -qdist 1 a b := by
    have h := qdist_eq_neg_c_lorentz 1 a b
    linarith
  have hsq : midpointScale a b ^ 2 = 2 * (qdist 1 a b + 1) := by
    exact Real.sq_sqrt (by have hq := qdist_ge_one a b ha hb; linarith)
  have hxx : lorentz 1 (midpoint a b) (midpoint a b) = -1 := by
    unfold midpoint
    simp only [lsmul_left, lsmul_right, ladd_left, ladd_right]
    rw [haa, hbb, hab]
    have hba : lorentz 1 b a = -qdist 1 a b := by
      rw [lsymm]
      exact hab
    rw [hba]
    field_simp [hne]
    nlinarith
  apply onSheet_of_lorentz_neg_one _ _ hxx
  · change 0 < (1 / midpointScale a b) * (a.t + b.t)
    exact mul_pos (one_div_pos.mpr hs) (add_pos ha.2 hb.2)

theorem qdist_midpoint_a (a b : LPoint 1 d)
    (ha : OnSheet 1 a) (hb : OnSheet 1 b) :
    qdist 1 a (midpoint a b) = midpointScale a b / 2 := by
  have hs := midpointScale_pos a b ha hb
  have hne : midpointScale a b ≠ 0 := ne_of_gt hs
  have haa := lorentz_self_of_onSheet 1 a one_pos ha
  have hab : lorentz 1 a b = -qdist 1 a b := by
    have h := qdist_eq_neg_c_lorentz 1 a b
    linarith
  have hq : qdist 1 a (midpoint a b) = -lorentz 1 a (midpoint a b) := by
    have h := qdist_eq_neg_c_lorentz 1 a (midpoint a b)
    simpa only [one_mul, neg_mul] using h
  rw [hq]
  unfold midpoint
  rw [lsmul_right, ladd_right, haa, hab]
  have hs2 : midpointScale a b ^ 2 = 2 * (qdist 1 a b + 1) :=
    Real.sq_sqrt (by have hq := qdist_ge_one a b ha hb; linarith)
  field_simp [hne]
  nlinarith [hs2]

theorem hdist_midpoint_a (a b : LPoint 1 d)
    (ha : OnSheet 1 a) (hb : OnSheet 1 b) :
    hdist a (midpoint a b) = hdist a b / 2 := by
  have hm := midpoint_onSheet a b ha hb
  have hs := midpointScale_pos a b ha hb
  have hq := qdist_ge_one a b ha hb
  have hL : 0 ≤ hdist a b := hdist_nonneg a b ha hb
  have hcosh_half : Real.cosh (hdist a b / 2) ^ 2 =
      (Real.cosh (hdist a b) + 1) / 2 := by
    have htwo := Real.cosh_two_mul (hdist a b / 2)
    have hid := Real.cosh_sq_sub_sinh_sq (hdist a b / 2)
    have hL2 : 2 * (hdist a b / 2) = hdist a b := by ring
    rw [hL2] at htwo
    nlinarith
  have hcosh_L : Real.cosh (hdist a b) = qdist 1 a b := cosh_hdist a b ha hb
  have hscale_half : midpointScale a b / 2 = Real.cosh (hdist a b / 2) := by
    have hsq1 : (midpointScale a b / 2) ^ 2 =
        Real.cosh (hdist a b / 2) ^ 2 := by
      have hs2 : midpointScale a b ^ 2 = 2 * (qdist 1 a b + 1) :=
        Real.sq_sqrt (by linarith)
      rw [div_pow, hs2]
      have hCL : Real.cosh (hdist a b) = qdist 1 a b := hcosh_L
      rw [← hCL, hcosh_half]
      ring
    have hpos1 : 0 < midpointScale a b / 2 := by positivity
    have hpos2 : 0 < Real.cosh (hdist a b / 2) := Real.cosh_pos _
    nlinarith [sq_nonneg (midpointScale a b / 2 - Real.cosh (hdist a b / 2))]
  have hqma := qdist_midpoint_a a b ha hb
  rw [hscale_half] at hqma
  have hcos : Real.cosh (hdist a (midpoint a b)) =
      Real.cosh (hdist a b / 2) := by
    rw [cosh_hdist a (midpoint a b) ha hm, hqma]
  have hnonneg1 : 0 ≤ hdist a (midpoint a b) := hdist_nonneg a (midpoint a b) ha hm
  have hnonneg2 : 0 ≤ hdist a b / 2 := by linarith
  have hle1 := Real.cosh_le_cosh.mp hcos.le
  have hle2 := Real.cosh_le_cosh.mp hcos.symm.le
  have habs : |hdist a (midpoint a b)| = |hdist a b / 2| :=
    le_antisymm hle1 hle2
  rwa [abs_of_nonneg hnonneg1, abs_of_nonneg hnonneg2] at habs

theorem midpointScale_eq_two_cosh_half (a b : LPoint 1 d)
    (ha : OnSheet 1 a) (hb : OnSheet 1 b) :
    midpointScale a b = 2 * Real.cosh (hdist a b / 2) := by
  have hs := midpointScale_pos a b ha hb
  have hcosh_half : Real.cosh (hdist a b / 2) ^ 2 =
      (Real.cosh (hdist a b) + 1) / 2 := by
    have htwo := Real.cosh_two_mul (hdist a b / 2)
    have hid := Real.cosh_sq_sub_sinh_sq (hdist a b / 2)
    have hL2 : 2 * (hdist a b / 2) = hdist a b := by ring
    rw [hL2] at htwo
    nlinarith
  have hcosh_L := cosh_hdist a b ha hb
  have hsq : midpointScale a b ^ 2 = 2 * (qdist 1 a b + 1) :=
    Real.sq_sqrt (by have hq := qdist_ge_one a b ha hb; linarith)
  have hsq2 : midpointScale a b ^ 2 = (2 * Real.cosh (hdist a b / 2)) ^ 2 := by
    rw [hsq]
    have hCL : Real.cosh (hdist a b) = qdist 1 a b := hcosh_L
    rw [← hCL]
    have hhalf := hcosh_half
    nlinarith
  exact (sq_eq_sq₀ hs.le (by positivity)).mp hsq2

theorem qdist_midpoint_z (a b z : LPoint 1 d)
    (ha : OnSheet 1 a) (hb : OnSheet 1 b) (_hz : OnSheet 1 z) :
    qdist 1 (midpoint a b) z =
      (qdist 1 a z + qdist 1 b z) / midpointScale a b := by
  have hs := midpointScale_pos a b ha hb
  have hne : midpointScale a b ≠ 0 := ne_of_gt hs
  have hq : qdist 1 (midpoint a b) z = -lorentz 1 (midpoint a b) z := by
    have h := qdist_eq_neg_c_lorentz 1 (midpoint a b) z
    simpa only [one_mul, neg_mul] using h
  rw [hq]
  unfold midpoint
  rw [lsmul_left, ladd_left]
  have ha' : qdist 1 a z = -lorentz 1 a z := by
    have h := qdist_eq_neg_c_lorentz 1 a z
    simpa only [one_mul, neg_mul] using h
  have hb' : qdist 1 b z = -lorentz 1 b z := by
    have h := qdist_eq_neg_c_lorentz 1 b z
    simpa only [one_mul, neg_mul] using h
  field_simp [hne]
  linarith

/-- Strict squared-distance improvement at the normalized Lorentz midpoint. -/
theorem midpoint_sq_dist_lt (a b z : LPoint 1 d)
    (ha : OnSheet 1 a) (hb : OnSheet 1 b) (hz : OnSheet 1 z)
    (hne : a ≠ b) :
    hdist (midpoint a b) z ^ 2 <
      (hdist a z ^ 2 + hdist b z ^ 2) / 2 := by
  have hm := midpoint_onSheet a b ha hb
  have hL : 0 < hdist a b := hdist_pos_of_ne a b ha hb hne
  have hs := midpointScale_pos a b ha hb
  have hsc := midpointScale_eq_two_cosh_half a b ha hb
  set A := hdist a z
  set B := hdist b z
  set M := (A + B) / 2
  set δ := (A - B) / 2
  have hA0 : 0 ≤ A := hdist_nonneg a z ha hz
  have hB0 : 0 ≤ B := hdist_nonneg b z hb hz
  have hAB : |A - B| ≤ hdist a b := abs_hdist_sub_le a b z ha hb hz
  have hδ : |δ| ≤ hdist a b / 2 := by
    dsimp [δ]
    rw [show |(A - B) / 2| = |A - B| / 2 by
      rw [abs_div]; norm_num]
    linarith
  have hcoshδ : Real.cosh δ ≤ Real.cosh (hdist a b / 2) := by
    rw [Real.cosh_le_cosh]
    simpa only [abs_of_nonneg (by linarith : 0 ≤ hdist a b / 2)] using hδ
  have hqaz : qdist 1 a z = Real.cosh A := (cosh_hdist a z ha hz).symm
  have hqbz : qdist 1 b z = Real.cosh B := (cosh_hdist b z hb hz).symm
  have hqm : qdist 1 (midpoint a b) z =
      Real.cosh M * Real.cosh δ / Real.cosh (hdist a b / 2) := by
    rw [qdist_midpoint_z a b z ha hb hz, hqaz, hqbz, hsc]
    have hsum : Real.cosh A + Real.cosh B =
        2 * Real.cosh M * Real.cosh δ := by
      have hMA : M + δ = A := by dsimp [M, δ]; ring
      have hMB : M - δ = B := by dsimp [M, δ]; ring
      rw [← hMA, ← hMB, Real.cosh_add, Real.cosh_sub]
      ring
    rw [hsum]
    ring
  have hqM : qdist 1 (midpoint a b) z ≤ Real.cosh M := by
    rw [hqm]
    have hch : 0 < Real.cosh (hdist a b / 2) := Real.cosh_pos _
    have hcM : 0 ≤ Real.cosh M := (Real.cosh_pos M).le
    calc
      Real.cosh M * Real.cosh δ / Real.cosh (hdist a b / 2) ≤
          Real.cosh M * Real.cosh (hdist a b / 2) /
            Real.cosh (hdist a b / 2) := by
        gcongr
      _ = Real.cosh M := by
        field_simp [ne_of_gt hch]
  have hdm : 0 ≤ hdist (midpoint a b) z := hdist_nonneg _ z hm hz
  have hM0 : 0 ≤ M := by dsimp [M]; linarith
  have hqpos : 0 < qdist 1 (midpoint a b) z := by
    have hq := qdist_ge_one _ z hm hz
    linarith
  have hcosMpos : 0 < Real.cosh M := Real.cosh_pos M
  have hdm_le_M : hdist (midpoint a b) z ≤ M := by
    have har := (Real.arcosh_le_arcosh hqpos hcosMpos).2 hqM
    have hcosM : Real.cosh M = Real.cosh M := rfl
    have hM_ar : Real.arcosh (Real.cosh M) = M := Real.arcosh_cosh hM0
    rw [hM_ar] at har
    exact har
  by_cases hABeq : A = B
  · have hδ0 : δ = 0 := by dsimp [δ]; linarith
    have hMA : M = A := by dsimp [M]; linarith
    have hchL : 1 < Real.cosh (hdist a b / 2) := by
      rw [Real.one_lt_cosh]
      exact div_ne_zero (ne_of_gt hL) two_ne_zero
    have hq_strict : qdist 1 (midpoint a b) z < Real.cosh M := by
      rw [hqm, hδ0, Real.cosh_zero]
      have hch : 0 < Real.cosh (hdist a b / 2) := Real.cosh_pos _
      rw [div_lt_iff₀ hch]
      nlinarith
    have hcosM : Real.cosh M = qdist 1 a z := by
      rw [hMA]
      exact cosh_hdist a z ha hz
    have hqa_pos : 0 < qdist 1 a z := by
      have hq := qdist_ge_one a z ha hz
      linarith
    have hdm_lt_M : hdist (midpoint a b) z < M := by
      have hq_strict_a : qdist 1 (midpoint a b) z < qdist 1 a z := by
        rw [← hcosM]
        exact hq_strict
      have har := (Real.arcosh_lt_arcosh hqpos hqa_pos).2 hq_strict_a
      have hda : Real.cosh A = qdist 1 a z := cosh_hdist a z ha hz
      have hdar : Real.arcosh (qdist 1 a z) = A := by
        rw [← hda, Real.arcosh_cosh hA0]
      have hdm_lt_A : hdist (midpoint a b) z < A := by
        change Real.arcosh (qdist 1 (midpoint a b) z) < A
        rwa [hdar] at har
      rwa [hMA]
    nlinarith [sq_nonneg (hdist (midpoint a b) z), sq_nonneg A]
  · have hM_sq : M ^ 2 < (A ^ 2 + B ^ 2) / 2 := by
      dsimp [M]
      nlinarith [sq_pos_of_ne_zero (sub_ne_zero.mpr hABeq)]
    have hdm_sq_le : hdist (midpoint a b) z ^ 2 ≤ M ^ 2 := by nlinarith
    have havg : M ^ 2 < (A ^ 2 + B ^ 2) / 2 := hM_sq
    linarith

variable {ι : Type*} [Fintype ι]

def weightedSqEnergy (w : ι → ℝ) (points : ι → LPoint 1 d)
    (m : LPoint 1 d) : ℝ :=
  ∑ i, w i * hdist m (points i) ^ 2

/-- Strict weighted energy decrease if at least one sample has positive weight. -/
theorem weightedEnergy_midpoint_lt_avg (w : ι → ℝ)
    (points : ι → LPoint 1 d) (a b : LPoint 1 d)
    (ha : OnSheet 1 a) (hb : OnSheet 1 b)
    (hp : ∀ i, OnSheet 1 (points i))
    (hw : ∀ i, 0 ≤ w i) (i0 : ι) (hi0 : 0 < w i0) (hne : a ≠ b) :
    weightedSqEnergy w points (midpoint a b) <
      (weightedSqEnergy w points a + weightedSqEnergy w points b) / 2 := by
  have hterm_le (i : ι) :
      w i * hdist (midpoint a b) (points i) ^ 2 ≤
        w i * ((hdist a (points i) ^ 2 + hdist b (points i) ^ 2) / 2) := by
    exact mul_le_mul_of_nonneg_left
      (le_of_lt (midpoint_sq_dist_lt a b (points i) ha hb (hp i) hne)) (hw i)
  have hterm_lt :
      w i0 * hdist (midpoint a b) (points i0) ^ 2 <
        w i0 * ((hdist a (points i0) ^ 2 + hdist b (points i0) ^ 2) / 2) := by
    exact mul_lt_mul_of_pos_left
      (midpoint_sq_dist_lt a b (points i0) ha hb (hp i0) hne) hi0
  have hsum_lt :
      ∑ i, w i * hdist (midpoint a b) (points i) ^ 2 <
        ∑ i, w i * ((hdist a (points i) ^ 2 + hdist b (points i) ^ 2) / 2) := by
    exact Finset.sum_lt_sum (fun i _ => hterm_le i)
      ⟨i0, Finset.mem_univ i0, hterm_lt⟩
  have hrhs : ∑ i, w i * ((hdist a (points i) ^ 2 + hdist b (points i) ^ 2) / 2) =
      (weightedSqEnergy w points a + weightedSqEnergy w points b) / 2 := by
    unfold weightedSqEnergy
    have hpoint (i : ι) :
        w i * ((hdist a (points i) ^ 2 + hdist b (points i) ^ 2) / 2) =
          (w i * hdist a (points i) ^ 2) / 2 +
            (w i * hdist b (points i) ^ 2) / 2 := by ring
    simp_rw [hpoint]
    rw [Finset.sum_add_distrib]
    have hdivA : (∑ i, w i * hdist a (points i) ^ 2 / 2) =
        (∑ i, w i * hdist a (points i) ^ 2) / 2 := by
      rw [Finset.sum_div]
    have hdivB : (∑ i, w i * hdist b (points i) ^ 2 / 2) =
        (∑ i, w i * hdist b (points i) ^ 2) / 2 := by
      rw [Finset.sum_div]
    rw [hdivA, hdivB]
    ring
  rw [← hrhs]
  exact hsum_lt

def IsWeightedEnergyMinimizer (w : ι → ℝ) (points : ι → LPoint 1 d)
    (a : LPoint 1 d) : Prop :=
  OnSheet 1 a ∧ ∀ m, OnSheet 1 m → weightedSqEnergy w points a ≤
    weightedSqEnergy w points m

/-- At most one global weighted Frechet minimizer on the upper Lorentz sheet.
Existence is not asserted.  If all weights vanish, uniqueness is false. -/
theorem weightedFrechet_unique (w : ι → ℝ)
    (points : ι → LPoint 1 d) (a b : LPoint 1 d)
    (hp : ∀ i, OnSheet 1 (points i))
    (hw : ∀ i, 0 ≤ w i) (i0 : ι) (hi0 : 0 < w i0)
    (ha : IsWeightedEnergyMinimizer w points a)
    (hb : IsWeightedEnergyMinimizer w points b) : a = b := by
  by_contra hne
  have hm := midpoint_onSheet a b ha.1 hb.1
  have hma := ha.2 (midpoint a b) hm
  have hmb := hb.2 (midpoint a b) hm
  have hstrict := weightedEnergy_midpoint_lt_avg w points a b ha.1 hb.1
    hp hw i0 hi0 hne
  linarith

/-- Unweighted finite-sample uniqueness on a nonempty index type. -/
theorem frechet_unique {ι : Type*} [Fintype ι] [Nonempty ι]
    (points : ι → LPoint 1 d) (a b : LPoint 1 d)
    (hp : ∀ i, OnSheet 1 (points i))
    (ha : IsWeightedEnergyMinimizer (fun _ => 1) points a)
    (hb : IsWeightedEnergyMinimizer (fun _ => 1) points b) : a = b := by
  exact weightedFrechet_unique (fun _ => 1) points a b hp
    (fun _ => zero_le_one) (Classical.arbitrary ι) one_pos ha hb

theorem zero_weight_all_minimizers (w : ι → ℝ) (hw : ∀ i, w i = 0)
    (points : ι → LPoint 1 d) (m : LPoint 1 d) :
    weightedSqEnergy w points m = 0 := by
  unfold weightedSqEnergy
  apply Finset.sum_eq_zero
  intro i _
  rw [hw i]
  ring

/-! ## 4. Ganea aperture: algebraic pointwise optimality

These definitions use the Poincare Euclidean radius r=||x||, NOT the Lorentz
spatial radius of C128.  The monotonicity of h is a hypothesis here; deriving
it from nested-cone transitivity and proving sufficiency of the candidate
are separate planar hyperbolic-geometric theorems not proved in this file.
-/

def ganeaH (r ψ : ℝ) : ℝ := r / (1 - r ^ 2) * Real.sin ψ

def ganeaOptimalAperture (K r : ℝ) : ℝ :=
  Real.arcsin (K * (1 - r ^ 2) / r)

def ganeaEpsilonMin (K : ℝ) : ℝ :=
  2 * K / (1 + Real.sqrt (1 + 4 * K ^ 2))

private theorem one_sub_r2_pos {r : ℝ} (hr0 : 0 < r) (hr1 : r < 1) :
    0 < 1 - r ^ 2 := by nlinarith [sq_nonneg r]

private theorem ganea_r_factor_mono {ε r : ℝ}
    (hε : 0 < ε) (her : ε ≤ r) (hr1 : r < 1) :
    ε / (1 - ε ^ 2) ≤ r / (1 - r ^ 2) := by
  have hr0 : 0 < r := lt_of_lt_of_le hε her
  have hε1 : ε < 1 := lt_of_le_of_lt her hr1
  have hεd : 0 < 1 - ε ^ 2 := one_sub_r2_pos hε hε1
  have hrd : 0 < 1 - r ^ 2 := one_sub_r2_pos hr0 hr1
  rw [div_le_div_iff₀ hεd hrd]
  nlinarith [mul_nonneg (sub_nonneg.mpr her) (add_nonneg zero_le_one
    (mul_nonneg hε.le hr0.le))]

/-- Under h(r)≤K and the usual aperture range, the closed-form aperture is
the pointwise maximum.  The additional threshold ε ensures the arcsin input
is at most one for all r≥ε. -/
theorem ganea_aperture_le_closed_form (K ε r ψ : ℝ)
    (hK : 0 < K) (hε : 0 < ε) (her : ε ≤ r) (hr1 : r < 1)
    (hψ0 : 0 ≤ ψ) (hψ2 : ψ ≤ Real.pi / 2)
    (hh : ganeaH r ψ ≤ K)
    (hKε : K ≤ ε / (1 - ε ^ 2)) :
    ψ ≤ ganeaOptimalAperture K r := by
  have hr0 : 0 < r := lt_of_lt_of_le hε her
  have hrd : 0 < 1 - r ^ 2 := one_sub_r2_pos hr0 hr1
  have hcoef : 0 < r / (1 - r ^ 2) := div_pos hr0 hrd
  have hsin : Real.sin ψ ≤ K * (1 - r ^ 2) / r := by
    have hh' : r / (1 - r ^ 2) * Real.sin ψ ≤ K := hh
    calc
      Real.sin ψ ≤ K / (r / (1 - r ^ 2)) :=
        (le_div_iff₀ hcoef).2 (by simpa [mul_comm] using hh')
      _ = K * (1 - r ^ 2) / r := by
        field_simp [ne_of_gt hr0, ne_of_gt hrd]
  have hinput_nonneg : 0 ≤ K * (1 - r ^ 2) / r := by positivity
  have hinput_le_one : K * (1 - r ^ 2) / r ≤ 1 := by
    have hfactor := ganea_r_factor_mono hε her hr1
    have hrd' : 0 < 1 - r ^ 2 := hrd
    have hrne : r ≠ 0 := ne_of_gt hr0
    have hε1 : ε < 1 := lt_of_le_of_lt her hr1
    have hεd : 0 < 1 - ε ^ 2 := one_sub_r2_pos hε hε1
    have hKpos : 0 < K := hK
    have hKr : K * (1 - r ^ 2) / r ≤ K * (1 - ε ^ 2) / ε := by
      have hcoefr : (1 - r ^ 2) / r ≤ (1 - ε ^ 2) / ε := by
        rw [div_le_div_iff₀ hr0 hε]
        nlinarith [mul_nonneg (sub_nonneg.mpr her) (add_nonneg zero_le_one
          (mul_nonneg hε.le hr0.le))]
      simpa only [mul_div_assoc] using mul_le_mul_of_nonneg_left hcoefr hK.le
    have hKε' : K * (1 - ε ^ 2) / ε ≤ 1 := by
      rw [div_le_iff₀ hε]
      rw [le_div_iff₀ hεd] at hKε
      nlinarith
    exact le_trans hKr hKε'
  unfold ganeaOptimalAperture
  calc
    ψ = Real.arcsin (Real.sin ψ) :=
      (Real.arcsin_sin (by linarith [Real.pi_pos]) hψ2).symm
    _ ≤ Real.arcsin (K * (1 - r ^ 2) / r) := Real.arcsin_le_arcsin hsin

theorem ganeaH_optimal_eq_K (K r : ℝ)
    (hK : 0 < K) (hr0 : 0 < r) (hr1 : r < 1)
    (hinput : -1 ≤ K * (1 - r ^ 2) / r ∧ K * (1 - r ^ 2) / r ≤ 1) :
    ganeaH r (ganeaOptimalAperture K r) = K := by
  have hrd : 0 < 1 - r ^ 2 := one_sub_r2_pos hr0 hr1
  unfold ganeaH ganeaOptimalAperture
  rw [Real.sin_arcsin hinput.1 hinput.2]
  field_simp [ne_of_gt hr0, ne_of_gt hrd]

/-- The closed-form aperture is attainable and satisfies h(r)=K under the
same epsilon threshold. -/
theorem ganea_optimal_has_h_eq_K (K ε r : ℝ)
    (hK : 0 < K) (hε : 0 < ε) (her : ε ≤ r) (hr1 : r < 1)
    (hKε : K ≤ ε / (1 - ε ^ 2)) :
    ganeaH r (ganeaOptimalAperture K r) = K ∧
      0 ≤ ganeaOptimalAperture K r ∧
      ganeaOptimalAperture K r ≤ Real.pi / 2 := by
  have hr0 : 0 < r := lt_of_lt_of_le hε her
  have hrd : 0 < 1 - r ^ 2 := one_sub_r2_pos hr0 hr1
  have hε1 : ε < 1 := lt_of_le_of_lt her hr1
  have hεd : 0 < 1 - ε ^ 2 := one_sub_r2_pos hε hε1
  have hcoefr : (1 - r ^ 2) / r ≤ (1 - ε ^ 2) / ε := by
    rw [div_le_div_iff₀ hr0 hε]
    nlinarith [mul_nonneg (sub_nonneg.mpr her) (add_nonneg zero_le_one
      (mul_nonneg hε.le hr0.le))]
  have hinput_nonneg : 0 ≤ K * (1 - r ^ 2) / r := by positivity
  have hinput_le_one : K * (1 - r ^ 2) / r ≤ 1 := by
    have hKr : K * (1 - r ^ 2) / r ≤ K * (1 - ε ^ 2) / ε := by
      simpa only [mul_div_assoc] using
        mul_le_mul_of_nonneg_left hcoefr hK.le
    have hKε' : K * (1 - ε ^ 2) / ε ≤ 1 := by
      rw [div_le_iff₀ hε]
      rw [le_div_iff₀ hεd] at hKε
      nlinarith
    exact le_trans hKr hKε'
  have hH := ganeaH_optimal_eq_K K r hK hr0 hr1
    ⟨by linarith, hinput_le_one⟩
  constructor
  · exact hH
  · constructor
    · exact Real.arcsin_nonneg.mpr hinput_nonneg
    · exact Real.arcsin_le_pi_div_two _

/-- If h(r)=K, the maximal aperture is exactly the closed-form value. -/
theorem ganea_aperture_eq_closed_form (K r ψ : ℝ)
    (_hK : 0 < K) (hr0 : 0 < r) (hr1 : r < 1)
    (hψ0 : 0 ≤ ψ) (hψ2 : ψ ≤ Real.pi / 2)
    (hh : ganeaH r ψ = K) :
    ψ = Real.arcsin (K * (1 - r ^ 2) / r) := by
  have hrd : 0 < 1 - r ^ 2 := one_sub_r2_pos hr0 hr1
  have hcoef : 0 < r / (1 - r ^ 2) := div_pos hr0 hrd
  have hsin : Real.sin ψ = K * (1 - r ^ 2) / r := by
    have hh' : r / (1 - r ^ 2) * Real.sin ψ = K := hh
    rw [← hh']
    field_simp [ne_of_gt hr0, ne_of_gt hrd]
  rw [← hsin, Real.arcsin_sin (by linarith [Real.pi_pos]) hψ2]

/-- The explicit epsilon threshold is the positive root of
Kε²+ε-K=0, equivalently K≤ε/(1-ε²). -/
theorem ganea_epsilonMin_threshold (K ε : ℝ)
    (hK : 0 < K) (hε0 : 0 < ε) (hε1 : ε < 1) :
    ganeaEpsilonMin K ≤ ε ↔ K ≤ ε / (1 - ε ^ 2) := by
  have hs : 0 < Real.sqrt (1 + 4 * K ^ 2) := Real.sqrt_pos.2 (by positivity)
  have hs2 : Real.sqrt (1 + 4 * K ^ 2) ^ 2 = 1 + 4 * K ^ 2 :=
    Real.sq_sqrt (by positivity)
  have hKne : K ≠ 0 := ne_of_gt hK
  have hepos : 0 < ganeaEpsilonMin K := by
    unfold ganeaEpsilonMin
    positivity
  have he1 : ganeaEpsilonMin K < 1 := by
    unfold ganeaEpsilonMin
    have hs2K : 2 * K < Real.sqrt (1 + 4 * K ^ 2) := by
      have hsq : (2 * K) ^ 2 < Real.sqrt (1 + 4 * K ^ 2) ^ 2 := by
        rw [hs2]
        nlinarith
      nlinarith [Real.sqrt_nonneg (1 + 4 * K ^ 2), mul_pos two_pos hK]
    rw [div_lt_one (by positivity)]
    linarith
  have hroot : K * ganeaEpsilonMin K ^ 2 + ganeaEpsilonMin K - K = 0 := by
    unfold ganeaEpsilonMin
    have hden : 1 + Real.sqrt (1 + 4 * K ^ 2) ≠ 0 := by positivity
    field_simp [hden]
    have hs2' : Real.sqrt (1 + K ^ 2 * 4) ^ 2 = 1 + 4 * K ^ 2 := by
      rw [show 1 + K ^ 2 * 4 = 1 + 4 * K ^ 2 by ring]
      exact hs2
    have hpoly : 2 * (2 * K ^ 2 + (1 + Real.sqrt (1 + K ^ 2 * 4))) -
        (1 + Real.sqrt (1 + K ^ 2 * 4)) ^ 2 = 0 := by
      nlinarith [hs2']
    have hpoly' : 2 * (K ^ 2 * 2 + (1 + Real.sqrt (1 + K ^ 2 * 4))) -
        (1 + Real.sqrt (1 + K ^ 2 * 4)) ^ 2 = 0 := by
      calc
        _ = 2 * (2 * K ^ 2 + (1 + Real.sqrt (1 + K ^ 2 * 4))) -
            (1 + Real.sqrt (1 + K ^ 2 * 4)) ^ 2 := by ring
        _ = 0 := hpoly
    rw [hpoly']
    ring
  have hfactor : K * ε ^ 2 + ε - K =
      (ε - ganeaEpsilonMin K) *
        (K * (ε + ganeaEpsilonMin K) + 1) := by
    have hsum : K * ganeaEpsilonMin K ^ 2 + ganeaEpsilonMin K = K := by
      linarith
    nlinarith [hsum, sq_nonneg ε, sq_nonneg (ganeaEpsilonMin K)]
  have hposfactor : 0 < K * (ε + ganeaEpsilonMin K) + 1 := by positivity
  have hsign : 0 ≤ K * ε ^ 2 + ε - K ↔ ganeaEpsilonMin K ≤ ε := by
    rw [hfactor]
    constructor
    · intro h
      have h' : 0 ≤ (K * (ε + ganeaEpsilonMin K) + 1) *
          (ε - ganeaEpsilonMin K) := by nlinarith
      have : 0 ≤ ε - ganeaEpsilonMin K :=
        nonneg_of_mul_nonneg_right h' hposfactor
      linarith
    · intro h
      exact mul_nonneg (sub_nonneg.mpr h) hposfactor.le
  have hεd : 0 < 1 - ε ^ 2 := one_sub_r2_pos hε0 hε1
  have hK_iff : K ≤ ε / (1 - ε ^ 2) ↔ K * (1 - ε ^ 2) ≤ ε := by
    rw [le_div_iff₀ hεd]
  have hpoly : K * (1 - ε ^ 2) ≤ ε ↔ 0 ≤ K * ε ^ 2 + ε - K := by
    constructor <;> intro h <;> linarith
  rw [hK_iff, hpoly]
  exact hsign.symm

theorem ganea_epsilonMin_lt_one (K : ℝ) (hK : 0 < K) :
    ganeaEpsilonMin K < 1 := by
  have hs : 0 < Real.sqrt (1 + 4 * K ^ 2) := Real.sqrt_pos.2 (by positivity)
  unfold ganeaEpsilonMin
  rw [div_lt_one (by positivity)]
  have hsq : (2 * K) ^ 2 < Real.sqrt (1 + 4 * K ^ 2) ^ 2 := by
    rw [Real.sq_sqrt (by positivity)]
    nlinarith
  have h2K : 0 < 2 * K := by positivity
  nlinarith [Real.sqrt_nonneg (1 + 4 * K ^ 2)]

/-! ## 5. Hyperbolic sine-law core of Ganea's h monotonicity

For a triangle with vertices O,a,b, let R_a=d(O,a), R_b=d(O,b),
L=d(a,b), and let e_a,e_b be the two exterior/chord angles used in C128.
The determinant identity gives the common positive factor
  D²=X_a X_b-(a_s·b_s)².
This yields sin e_a/sinh R_b = sin e_b/sinh R_a.  Combining this with the
transitivity inequality angle_b≥ψ_b and angle_a=π-ψ_a gives the pointwise
inequality sin ψ_b sinh R_b≤sin ψ_a sinh R_a.
-/

def poincareSinhRadius (r : ℝ) : ℝ := 2 * r / (1 - r ^ 2)

theorem poincareSinhRadius_eq_sinh (r : ℝ) (hr0 : 0 < r) (hr1 : r < 1) :
    poincareSinhRadius r = Real.sinh (2 * Real.artanh r) := by
  have hden : 0 < 1 - r ^ 2 := one_sub_r2_pos hr0 hr1
  have hartanh : Real.artanh r = Real.log ((1 + r) / (1 - r)) / 2 := by
    rw [Real.artanh_eq_half_log ⟨by linarith, by linarith⟩]
    ring
  rw [hartanh]
  have hpos1 : 0 < 1 + r := by linarith
  have hpos2 : 0 < 1 - r := by linarith
  rw [show 2 * (Real.log ((1 + r) / (1 - r)) / 2) =
    Real.log ((1 + r) / (1 - r)) by ring]
  rw [Real.sinh_log (div_pos hpos1 hpos2)]
  unfold poincareSinhRadius
  field_simp [ne_of_gt hpos1, ne_of_gt hpos2, ne_of_gt hden]
  ring

theorem sineLaw_common_factor_sq (a b : LPoint 1 d)
    (ha : OnSheet 1 a) (hb : OnSheet 1 b) :
    spatialNormSq a.x * (qdist 1 a b ^ 2 - 1) - extNum 1 a b ^ 2 =
      spatialNormSq a.x * spatialNormSq b.x -
        (∑ i, a.x i * b.x i) ^ 2 := by
  have hid := exterior_identity 1 a b ha.1 hb.1
  change spatialNormSq a.x * (qdist 1 a b ^ 2 - 1) - extNum 1 a b ^ 2 = _
  simpa only [one_mul, extNum] using hid

/-- Sine law for triangle O-a-b: sin e_a / sinh R_b = sin e_b / sinh R_a.
Here sinh R_a = r_a (the spatial radius on the c=1 sheet). -/
theorem hyperbolic_sine_law (a b : LPoint 1 d)
    (ha : OnSheet 1 a) (hb : OnSheet 1 b)
    (hra : 0 < spatialNormSq a.x) (hrb : 0 < spatialNormSq b.x)
    (hq : 1 < qdist 1 a b) :
    Real.sin (Real.arccos (extCos 1 a b)) / Real.sqrt (spatialNormSq b.x) =
      Real.sin (Real.arccos (extCos 1 b a)) / Real.sqrt (spatialNormSq a.x) := by
  set A := spatialNormSq a.x with hAdef
  set B := spatialNormSq b.x with hBdef
  set Q := qdist 1 a b ^ 2 - 1 with hQdef
  set Z := ∑ i, a.x i * b.x i with hZdef
  set D2 := A * B - Z ^ 2 with hDdef
  have hQ : 0 < Q := by dsimp [Q]; nlinarith
  have hq' : 1 < qdist 1 b a := by rw [qdist_symm]; exact hq
  have hqa2 : 0 < qdist 1 a b ^ 2 - 1 := hQ
  have hqb2 : 0 < qdist 1 b a ^ 2 - 1 := by
    rw [qdist_symm]
    exact hQ
  have hxa := extCos_abs_le_one 1 a b one_pos ha hb hra hq
  have hxb := extCos_abs_le_one 1 b a one_pos hb ha hrb hq'
  have hid_ab := sineLaw_common_factor_sq a b ha hb
  have hid_ba := sineLaw_common_factor_sq b a hb ha
  have hZba : (∑ i, b.x i * a.x i) = Z := by
    dsimp [Z]
    apply Finset.sum_congr rfl
    intro i _
    ring
  have hq_symm : qdist 1 b a = qdist 1 a b := (qdist_symm a b).symm
  have hid_a : A * Q - extNum 1 a b ^ 2 = D2 := by
    simpa only [hAdef, hQdef, hDdef] using hid_ab
  have hid_b : B * Q - extNum 1 b a ^ 2 = D2 := by
    simpa only [hBdef, hQdef, hq_symm, hZba, hDdef, mul_comm] using hid_ba
  have hSA : Real.sqrt A ^ 2 = A := Real.sq_sqrt hra.le
  have hSB : Real.sqrt B ^ 2 = B := Real.sq_sqrt hrb.le
  have hSQ : Real.sqrt Q ^ 2 = Q := Real.sq_sqrt hQ.le
  have hcos_a : extCos 1 a b ^ 2 = extNum 1 a b ^ 2 / (A * Q) := by
    unfold extCos extDen
    rw [div_pow, mul_pow, hSA, hSQ]
  have hcos_b : extCos 1 b a ^ 2 = extNum 1 b a ^ 2 / (B * Q) := by
    unfold extCos extDen
    rw [div_pow, mul_pow, hSB]
    rw [show qdist 1 b a ^ 2 - 1 = Q by dsimp [Q]; rw [hq_symm]]
    rw [hSQ]
  have hone_a : 0 ≤ 1 - extCos 1 a b ^ 2 := by
    have hb := abs_le.mp hxa
    nlinarith [hb.1, hb.2, sq_nonneg (extCos 1 a b)]
  have hone_b : 0 ≤ 1 - extCos 1 b a ^ 2 := by
    have hb := abs_le.mp hxb
    nlinarith [hb.1, hb.2, sq_nonneg (extCos 1 b a)]
  have hsin_sq_a : Real.sin (Real.arccos (extCos 1 a b)) ^ 2 = D2 / (A * Q) := by
    rw [Real.sin_arccos, Real.sq_sqrt hone_a, hcos_a]
    field_simp [ne_of_gt hra, ne_of_gt hQ]
    linarith
  have hsin_sq_b : Real.sin (Real.arccos (extCos 1 b a)) ^ 2 = D2 / (B * Q) := by
    rw [Real.sin_arccos, Real.sq_sqrt hone_b, hcos_b]
    field_simp [ne_of_gt hrb, ne_of_gt hQ]
    linarith
  have hsinna : 0 ≤ Real.sin (Real.arccos (extCos 1 a b)) := by
    rw [Real.sin_arccos]
    exact Real.sqrt_nonneg _
  have hsinnb : 0 ≤ Real.sin (Real.arccos (extCos 1 b a)) := by
    rw [Real.sin_arccos]
    exact Real.sqrt_nonneg _
  have hsqrtB : 0 < Real.sqrt B := Real.sqrt_pos.2 hrb
  have hsqrtA : 0 < Real.sqrt A := Real.sqrt_pos.2 hra
  have hposa : 0 ≤ Real.sin (Real.arccos (extCos 1 a b)) / Real.sqrt B :=
    div_nonneg hsinna hsqrtB.le
  have hposb : 0 ≤ Real.sin (Real.arccos (extCos 1 b a)) / Real.sqrt A :=
    div_nonneg hsinnb hsqrtA.le
  apply (sq_eq_sq₀ hposa hposb).mp
  rw [div_pow, div_pow, hsin_sq_a, hsin_sq_b, hSB, hSA]
  field_simp [ne_of_gt hra, ne_of_gt hrb, ne_of_gt hQ]

/-- Abstract angle/order step in Ganea's proof.  `angle_b≥ψ_b`,
`angle_a=π-ψ_a`, and ψ_a≤π/2 give sin angle_b≥sin ψ_b; the sine law then
yields the monotonicity inequality. -/
theorem ganea_transitivity_step (ψa ψb angleA angleB Ra Rb : ℝ)
    (hψa0 : 0 ≤ ψa) (hψa2 : ψa ≤ Real.pi / 2)
    (hψb0 : 0 ≤ ψb) (_hψb2 : ψb ≤ Real.pi / 2)
    (hangleB_ge : ψb ≤ angleB) (hangleB_le : angleB ≤ Real.pi / 2)
    (hangleA : angleA = Real.pi - ψa)
    (hRa : 0 < Ra) (hRb : 0 < Rb)
    (hsine : Real.sin angleB / Ra = Real.sin angleA / Rb) :
    Real.sin ψb * Rb ≤ Real.sin ψa * Ra := by
  have hsin_mono : Real.sin ψb ≤ Real.sin angleB := by
    apply Real.sin_le_sin_of_le_of_le_pi_div_two
    · linarith [Real.pi_pos]
    · exact hangleB_le
    · exact hangleB_ge
  have hsinA : Real.sin angleA = Real.sin ψa := by
    rw [hangleA, Real.sin_pi_sub]
  rw [hsinA] at hsine
  have hmul : Real.sin angleB * Rb = Real.sin ψa * Ra := by
    field_simp [ne_of_gt hRa, ne_of_gt hRb] at hsine
    linarith
  nlinarith [mul_le_mul_of_nonneg_right hsin_mono hRb.le]

/-- Conversion from sinh hyperbolic radius to Ganea's h function. -/
theorem ganea_h_le_of_sinh_le (r r' ψ ψ' : ℝ)
    (hr : 0 < r) (hr1 : r < 1) (hr' : 0 < r') (hr1' : r' < 1)
    (h : Real.sin ψ' * poincareSinhRadius r' ≤
      Real.sin ψ * poincareSinhRadius r) :
    ganeaH r' ψ' ≤ ganeaH r ψ := by
  have hden : 0 < 1 - r ^ 2 := one_sub_r2_pos hr hr1
  have hden' : 0 < 1 - r' ^ 2 := one_sub_r2_pos hr' hr1'
  unfold ganeaH
  unfold poincareSinhRadius at h
  have hrne : r ≠ 0 := ne_of_gt hr
  have hrne' : r' ≠ 0 := ne_of_gt hr'
  field_simp [hrne, hrne', ne_of_gt hden, ne_of_gt hden'] at h ⊢
  nlinarith

end

end HyperbolicMeanAndConeOptimality
