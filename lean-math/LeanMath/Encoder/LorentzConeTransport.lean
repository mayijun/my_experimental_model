import Mathlib

/-!
C128: Lorentz exterior angle, near-origin aperture, and parallel transport.

Curvature convention: c>0 and c*(t²-‖x‖²)=1, hence
<x,y>_L = x·y - x_t y_t and q(x,y) = -c<x,y>_L = c(x_t y_t-x·y).
The exterior angle formula uses
cos e = (y_t-qx_t) / (r_x sqrt(q²-1)).
The half-aperture formula separately contains sqrt(c)*r_x.

Only finite-dimensional real algebra is proved.  The file does not prove
Ganea's optimal-cone theorem, geodesic completeness for arbitrary inputs,
Fréchet uniqueness, semantic entailment, transitivity of learned losses, or
training benefit.  Parallel transport is an isometry; the failure proved at the
end is identifying coordinates at different base points WITHOUT transport, not
a failure of transport itself.
-/

namespace LorentzConeTransport

open BigOperators Finset

noncomputable section

variable {d : ℕ}

/-! ## 1. General-c Lorentz points and exterior angle -/

structure LPoint (c : ℝ) (d : ℕ) where
  x : Fin d → ℝ
  t : ℝ

def spatialNormSq {d : ℕ} (x : Fin d → ℝ) : ℝ := ∑ i, x i ^ 2

def lorentz (c : ℝ) (p q : LPoint c d) : ℝ :=
  (∑ i, p.x i * q.x i) - p.t * q.t

def qdist (c : ℝ) (p q : LPoint c d) : ℝ :=
  c * (p.t * q.t - ∑ i, p.x i * q.x i)

def OnSheet (c : ℝ) (p : LPoint c d) : Prop :=
  c * (p.t ^ 2 - spatialNormSq p.x) = 1 ∧ 0 < p.t

/-- Numerator in the exterior-angle cosine for general c. -/
def extNum (c : ℝ) (x y : LPoint c d) : ℝ :=
  y.t - qdist c x y * x.t

def extDen (c : ℝ) (x y : LPoint c d) : ℝ :=
  Real.sqrt (spatialNormSq x.x) * Real.sqrt (qdist c x y ^ 2 - 1)

def extCos (c : ℝ) (x y : LPoint c d) : ℝ :=
  extNum c x y / extDen c x y

theorem exterior_identity (c : ℝ) (x y : LPoint c d)
    (hx : c * (x.t ^ 2 - spatialNormSq x.x) = 1)
    (hy : c * (y.t ^ 2 - spatialNormSq y.x) = 1) :
    spatialNormSq x.x * (qdist c x y ^ 2 - 1)
        - (y.t - qdist c x y * x.t) ^ 2
      = c * (spatialNormSq x.x * spatialNormSq y.x
        - (∑ i, x.x i * y.x i) ^ 2) := by
  have hxc : c * (x.t ^ 2 - spatialNormSq x.x) - 1 = 0 := by linarith
  have hyc : c * (y.t ^ 2 - spatialNormSq y.x) - 1 = 0 := by linarith
  simp only [qdist]
  rw [show spatialNormSq x.x = ∑ i, x.x i ^ 2 from rfl] at hxc ⊢
  rw [show spatialNormSq y.x = ∑ i, y.x i ^ 2 from rfl] at hyc ⊢
  linear_combination
    (-c * x.t ^ 2 * y.t ^ 2 + 2 * c * x.t * y.t * (∑ i, x.x i * y.x i)
      + y.t ^ 2 - c * (∑ i, x.x i * y.x i) ^ 2) * hxc
    + (∑ i : Fin d, x.x i ^ 2) * hyc

/-- The key numerator inequality follows from spatial Cauchy–Schwarz. -/
theorem extNum_sq_le_den_sq (c : ℝ) (x y : LPoint c d)
    (hc : 0 < c) (hx : OnSheet c x) (hy : OnSheet c y) :
    extNum c x y ^ 2 ≤
      spatialNormSq x.x * (qdist c x y ^ 2 - 1) := by
  have hid := exterior_identity c x y hx.1 hy.1
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq
    (Finset.univ : Finset (Fin d)) x.x y.x
  have hnonneg : 0 ≤ c * (spatialNormSq x.x * spatialNormSq y.x
      - (∑ i, x.x i * y.x i) ^ 2) := by
    exact mul_nonneg (le_of_lt hc) (by simpa [spatialNormSq] using hcs)
  unfold extNum
  linarith

/-- Under r_x>0 and q>1, the exterior cosine lies in [-1,1]. -/
theorem extCos_abs_le_one (c : ℝ) (x y : LPoint c d)
    (hc : 0 < c) (hx : OnSheet c x) (hy : OnSheet c y)
    (hr : 0 < spatialNormSq x.x) (hq : 1 < qdist c x y) :
    |extCos c x y| ≤ 1 := by
  have hnum := extNum_sq_le_den_sq c x y hc hx hy
  have hq2 : 0 < qdist c x y ^ 2 - 1 := by nlinarith
  have hr2 : 0 < spatialNormSq x.x := hr
  have hden_pos : 0 < extDen c x y := by
    unfold extDen
    exact mul_pos (Real.sqrt_pos.2 hr2) (Real.sqrt_pos.2 hq2)
  have hsqrt_r : Real.sqrt (spatialNormSq x.x) ^ 2 = spatialNormSq x.x :=
    Real.sq_sqrt (le_of_lt hr)
  have hsqrt_q : Real.sqrt (qdist c x y ^ 2 - 1) ^ 2 = qdist c x y ^ 2 - 1 :=
    Real.sq_sqrt (by linarith)
  have hden_sq : extDen c x y ^ 2 =
      spatialNormSq x.x * (qdist c x y ^ 2 - 1) := by
    unfold extDen
    rw [mul_pow, hsqrt_r, hsqrt_q]
  have hnum_sq_le : extNum c x y ^ 2 ≤ extDen c x y ^ 2 := by
    rw [hden_sq]
    exact hnum
  have habs_num : |extNum c x y| ≤ extDen c x y := by
    have hden_nonneg := le_of_lt hden_pos
    nlinarith [abs_nonneg (extNum c x y), sq_abs (extNum c x y)]
  unfold extCos
  rw [abs_div, abs_of_pos hden_pos]
  rw [div_le_iff₀ hden_pos]
  simpa using habs_num

/-- Therefore arccos(cos e)=e when e is constructed by arccos. -/
theorem exteriorAngle_cos_arccos (c : ℝ) (x y : LPoint c d)
    (hc : 0 < c) (hx : OnSheet c x) (hy : OnSheet c y)
    (hr : 0 < spatialNormSq x.x) (hq : 1 < qdist c x y) :
    let e := Real.arccos (extCos c x y)
    Real.cos e = extCos c x y := by
  have hb := extCos_abs_le_one c x y hc hx hy hr hq
  apply Real.cos_arccos
  · have hb' := abs_le.mp hb
    linarith
  · have hb' := abs_le.mp hb
    linarith

/-! ### Lorentz vector operations used by tangent and transport formulas -/

def vadd (u v : LPoint c d) : LPoint c d :=
  ⟨fun i => u.x i + v.x i, u.t + v.t⟩

def vsmul (a : ℝ) (u : LPoint c d) : LPoint c d :=
  ⟨fun i => a * u.x i, a * u.t⟩

def tangentAt (c : ℝ) (x u : LPoint c d) : Prop :=
  lorentz c x u = 0

private theorem lorentz_add_right (c : ℝ) (p q r : LPoint c d) :
    lorentz c p (vadd q r) = lorentz c p q + lorentz c p r := by
  unfold lorentz vadd
  simp only [mul_add, Finset.sum_add_distrib]
  ring

private theorem lorentz_add_left (c : ℝ) (p q r : LPoint c d) :
    lorentz c (vadd p q) r = lorentz c p r + lorentz c q r := by
  unfold lorentz vadd
  simp only [add_mul, Finset.sum_add_distrib]
  ring

private theorem lorentz_smul_right (κ a : ℝ) (p q : LPoint κ d) :
    lorentz κ p (vsmul a q) = a * lorentz κ p q := by
  unfold lorentz vsmul
  rw [show (∑ i, p.x i * (a * q.x i)) = a * ∑ i, p.x i * q.x i by
    simp_rw [show ∀ i, p.x i * (a * q.x i) = a * (p.x i * q.x i) from
      fun i => by ring]
    rw [Finset.mul_sum]]
  ring

private theorem lorentz_smul_left (κ a : ℝ) (p q : LPoint κ d) :
    lorentz κ (vsmul a p) q = a * lorentz κ p q := by
  unfold lorentz vsmul
  rw [show (∑ i, (a * p.x i) * q.x i) = a * ∑ i, p.x i * q.x i by
    simp_rw [show ∀ i, (a * p.x i) * q.x i = a * (p.x i * q.x i) from
      fun i => by ring]
    rw [Finset.mul_sum]]
  ring

private theorem lorentz_symm (κ : ℝ) (p q : LPoint κ d) :
    lorentz κ p q = lorentz κ q p := by
  unfold lorentz
  simp only [mul_comm]

/-! ### Tangent derivation of the exterior cosine

Write r=‖x_s‖ and q=-c<x,y>_L.  The x-to-y chord tangent is u=y-qx.  The
outward unit radial tangent is R_x=(√c x_t x_s/r, √c r).  The computations
below identify extCos with <R_x,u>_L/‖u‖_L, rather than merely bounding an
arbitrary scalar expression.
-/

def spatialRadius (c : ℝ) (x : LPoint c d) : ℝ :=
  Real.sqrt (spatialNormSq x.x)

def radialUnit (c : ℝ) (x : LPoint c d) : LPoint c d :=
  let r := spatialRadius c x
  ⟨fun i => Real.sqrt c * x.t * x.x i / r, Real.sqrt c * r⟩

def chordTangent (c : ℝ) (x y : LPoint c d) : LPoint c d :=
  vadd y (vsmul (-qdist c x y) x)

private theorem sum_mul_self_div_r (a r : ℝ) (z : Fin d → ℝ) :
    (∑ i, z i * (a * z i / r)) = a / r * spatialNormSq z := by
  calc
    (∑ i, z i * (a * z i / r)) = ∑ i, (a / r * (z i ^ 2)) := by
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = a / r * ∑ i, z i ^ 2 := by rw [← Finset.mul_sum]
    _ = a / r * spatialNormSq z := rfl

private theorem sum_sq_mul_div_r (a r : ℝ) (z : Fin d → ℝ) :
    (∑ i, (a * z i / r) * (a * z i / r)) =
      a ^ 2 / r ^ 2 * spatialNormSq z := by
  calc
    (∑ i, (a * z i / r) * (a * z i / r)) =
        ∑ i, (a ^ 2 / r ^ 2 * (z i ^ 2)) := by
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = a ^ 2 / r ^ 2 * ∑ i, z i ^ 2 := by rw [← Finset.mul_sum]
    _ = a ^ 2 / r ^ 2 * spatialNormSq z := rfl

private theorem sum_cross_div_r (a r : ℝ) (z w : Fin d → ℝ) :
    (∑ i, (a * z i / r) * w i) = a / r * ∑ i, z i * w i := by
  calc
    (∑ i, (a * z i / r) * w i) = ∑ i, (a / r * (z i * w i)) := by
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = a / r * ∑ i, z i * w i := by rw [← Finset.mul_sum]

theorem qdist_eq_neg_c_lorentz (c : ℝ) (x y : LPoint c d) :
    qdist c x y = -c * lorentz c x y := by
  unfold qdist lorentz
  ring

private theorem sheet_sub_eq_inv_c (c : ℝ) (x : LPoint c d)
    (hc : 0 < c) (hx : OnSheet c x) :
    x.t ^ 2 - spatialNormSq x.x = 1 / c := by
  have hcne : c ≠ 0 := ne_of_gt hc
  calc
    x.t ^ 2 - spatialNormSq x.x =
        (c * (x.t ^ 2 - spatialNormSq x.x)) / c := by
      field_simp [hcne]
    _ = 1 / c := by rw [hx.1]

theorem lorentz_self_of_onSheet (c : ℝ) (x : LPoint c d)
    (hc : 0 < c) (hx : OnSheet c x) : lorentz c x x = -1 / c := by
  have hcne : c ≠ 0 := ne_of_gt hc
  have h := hx.1
  unfold lorentz
  rw [show (∑ i, x.x i * x.x i) = spatialNormSq x.x by
    simp [spatialNormSq, pow_two]]
  have htt : x.t * x.t = x.t ^ 2 := by ring
  rw [htt]
  field_simp [hcne] at h ⊢
  nlinarith

theorem radialUnit_tangent (c : ℝ) (x : LPoint c d)
    (hc : 0 < c) (hx : OnSheet c x) (hr : 0 < spatialNormSq x.x) :
    tangentAt c x (radialUnit c x) := by
  have hs : 0 < Real.sqrt c := Real.sqrt_pos.2 hc
  have hrpos : 0 < spatialRadius c x := Real.sqrt_pos.2 hr
  have hr2 : spatialRadius c x ^ 2 = spatialNormSq x.x :=
    Real.sq_sqrt (le_of_lt hr)
  have hsheet := sheet_sub_eq_inv_c c x hc hx
  unfold tangentAt lorentz radialUnit
  simp only
  rw [sum_mul_self_div_r (Real.sqrt c * x.t) (spatialRadius c x) x.x]
  have hcne : c ≠ 0 := ne_of_gt hc
  have hs_sq : Real.sqrt c ^ 2 = c := Real.sq_sqrt hc.le
  have hgoal : √c * x.t * (spatialNormSq x.x - spatialRadius c x ^ 2) = 0 := by
    rw [hr2]
    ring
  field_simp [ne_of_gt hrpos, hcne]
  simpa only [mul_zero] using hgoal

theorem radialUnit_norm (c : ℝ) (x : LPoint c d)
    (hc : 0 < c) (hx : OnSheet c x) (hr : 0 < spatialNormSq x.x) :
    lorentz c (radialUnit c x) (radialUnit c x) = 1 := by
  have hs : 0 < Real.sqrt c := Real.sqrt_pos.2 hc
  have hrpos : 0 < spatialRadius c x := Real.sqrt_pos.2 hr
  have hr2 : spatialRadius c x ^ 2 = spatialNormSq x.x :=
    Real.sq_sqrt (le_of_lt hr)
  have hsheet := sheet_sub_eq_inv_c c x hc hx
  unfold lorentz radialUnit
  simp only
  rw [sum_sq_mul_div_r (Real.sqrt c * x.t) (spatialRadius c x) x.x]
  have hcne : c ≠ 0 := ne_of_gt hc
  have hrne : spatialRadius c x ≠ 0 := ne_of_gt hrpos
  have hs_sq : Real.sqrt c ^ 2 = c := Real.sq_sqrt hc.le
  rw [hr2]
  have hcX : c * x.t ^ 2 - c * spatialNormSq x.x = 1 := by
    rw [← mul_sub]
    exact hx.1
  have hsqrt_mul : Real.sqrt c ^ 2 = c := hs_sq
  field_simp [hrne, hcne]
  nlinarith [hcX, hsqrt_mul]

theorem chordTangent_tangent (c : ℝ) (x y : LPoint c d)
    (hc : 0 < c) (hx : OnSheet c x) :
    tangentAt c x (chordTangent c x y) := by
  have hxx := lorentz_self_of_onSheet c x hc hx
  have hxy := qdist_eq_neg_c_lorentz c x y
  have hcne : c ≠ 0 := ne_of_gt hc
  unfold tangentAt chordTangent
  rw [lorentz_add_right, lorentz_smul_right]
  rw [hxx, hxy]
  field_simp [hcne]
  ring

theorem chordTangent_norm_sq (c : ℝ) (x y : LPoint c d)
    (hc : 0 < c) (hx : OnSheet c x) (hy : OnSheet c y) :
    lorentz c (chordTangent c x y) (chordTangent c x y) =
      (qdist c x y ^ 2 - 1) / c := by
  have hxx := lorentz_self_of_onSheet c x hc hx
  have hyy := lorentz_self_of_onSheet c y hc hy
  have hxy := qdist_eq_neg_c_lorentz c x y
  have hcne : c ≠ 0 := ne_of_gt hc
  have hyx : lorentz c y x = lorentz c x y := lorentz_symm c y x
  have hqx : lorentz c x y = -qdist c x y / c := by
    rw [hxy]
    field_simp [hcne]
  unfold chordTangent
  simp only [lorentz_add_left, lorentz_add_right,
    lorentz_smul_left, lorentz_smul_right]
  rw [hxx, hyy, hyx, hqx]
  field_simp [hcne]
  ring

theorem radialUnit_chordTangent_lorentz (c : ℝ) (x y : LPoint c d)
    (hc : 0 < c) (hx : OnSheet c x)
    (hr : 0 < spatialNormSq x.x) :
    lorentz c (radialUnit c x) (chordTangent c x y) =
      extNum c x y / (Real.sqrt c * spatialRadius c x) := by
  have hs : 0 < Real.sqrt c := Real.sqrt_pos.2 hc
  have hrpos : 0 < spatialRadius c x := Real.sqrt_pos.2 hr
  have hr2 : spatialRadius c x ^ 2 = spatialNormSq x.x :=
    Real.sq_sqrt (le_of_lt hr)
  have hsheet := sheet_sub_eq_inv_c c x hc hx
  have hxc : lorentz c (radialUnit c x) x = 0 := by
    rw [lorentz_symm]
    exact radialUnit_tangent c x hc hx hr
  unfold chordTangent
  rw [lorentz_add_right, lorentz_smul_right, hxc, mul_zero, add_zero]
  unfold lorentz radialUnit extNum qdist
  simp only
  rw [sum_cross_div_r (Real.sqrt c * x.t) (spatialRadius c x) x.x y.x]
  have hcne : c ≠ 0 := ne_of_gt hc
  have hrne : spatialRadius c x ≠ 0 := ne_of_gt hrpos
  have hs_sq : Real.sqrt c ^ 2 = c := Real.sq_sqrt hc.le
  have hcX : c * x.t ^ 2 - c * spatialNormSq x.x = 1 := by
    rw [← mul_sub]
    exact hx.1
  field_simp [hcne, hrne]
  rw [show spatialRadius c x ^ 2 = spatialNormSq x.x from hr2]
  rw [hs_sq]
  linear_combination y.t * hcX

/-- The tangent-space angle cosine equals the general-c exterior cosine. -/
theorem radial_chord_angle_cos_eq_extCos (c : ℝ) (x y : LPoint c d)
    (hc : 0 < c) (hx : OnSheet c x) (hy : OnSheet c y)
    (hr : 0 < spatialNormSq x.x) (hq : 1 < qdist c x y) :
    lorentz c (radialUnit c x) (chordTangent c x y) /
        Real.sqrt (lorentz c (chordTangent c x y) (chordTangent c x y)) =
      extCos c x y := by
  have hs : 0 < Real.sqrt c := Real.sqrt_pos.2 hc
  have hrpos : 0 < spatialRadius c x := Real.sqrt_pos.2 hr
  have hq2 : 0 < qdist c x y ^ 2 - 1 := by nlinarith
  have hu := chordTangent_norm_sq c x y hc hx hy
  have hsqrt_u : Real.sqrt (lorentz c (chordTangent c x y) (chordTangent c x y)) =
      Real.sqrt (qdist c x y ^ 2 - 1) / Real.sqrt c := by
    rw [hu]
    rw [Real.sqrt_div (by linarith)]
  have hdot := radialUnit_chordTangent_lorentz c x y hc hx hr
  rw [hdot, hsqrt_u]
  unfold extCos extDen spatialRadius
  field_simp [ne_of_gt hs]

theorem qdist_self_of_onSheet (c : ℝ) (x : LPoint c d)
    (hx : OnSheet c x) : qdist c x x = 1 := by
  unfold qdist
  rw [show (∑ i, x.x i * x.x i) = spatialNormSq x.x by
    simp [spatialNormSq, pow_two]]
  have htt : x.t * x.t = x.t ^ 2 := by ring
  rw [htt]
  exact hx.1

/-- At q=1 the chord has zero Lorentz squared length. -/
theorem chordTangent_norm_sq_zero_of_q_eq_one (c : ℝ) (x y : LPoint c d)
    (hc : 0 < c) (hx : OnSheet c x) (hy : OnSheet c y)
    (hq : qdist c x y = 1) :
    lorentz c (chordTangent c x y) (chordTangent c x y) = 0 := by
  rw [chordTangent_norm_sq c x y hc hx hy, hq]
  norm_num

/-- At q=1 the exterior denominator vanishes; in particular this includes
coincident points.  The angle is undefined even if Lean totalizes the quotient. -/
theorem extDen_eq_zero_of_q_eq_one (c : ℝ) (x y : LPoint c d)
    (hq : qdist c x y = 1) : extDen c x y = 0 := by
  unfold extDen
  rw [hq]
  norm_num

theorem extNum_eq_zero_of_q_eq_one (c : ℝ) (x y : LPoint c d)
    (hc : 0 < c) (hx : OnSheet c x) (hy : OnSheet c y)
    (hq : qdist c x y = 1) : extNum c x y = 0 := by
  have hn := extNum_sq_le_den_sq c x y hc hx hy
  rw [hq] at hn
  norm_num at hn
  nlinarith [sq_nonneg (extNum c x y)]

/-! ### Origin degeneracy of the exterior cosine

These lemmas deliberately describe both the geometric degeneracy and Lean's
totalized real division.  `extCos = 0` at r_x=0 is NOT a theorem that the
exterior angle is π/2; the radial direction and the angle itself are undefined.
-/

theorem extNum_eq_zero_of_spatial_origin (c : ℝ) (x y : LPoint c d)
    (hx : c * x.t ^ 2 = 1) (hxs : spatialNormSq x.x = 0) :
    extNum c x y = 0 := by
  have hxs' : ∑ i, x.x i ^ 2 = 0 := hxs
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq
    (Finset.univ : Finset (Fin d)) x.x y.x
  rw [hxs', zero_mul] at hcs
  have hcross_sq : (∑ i, x.x i * y.x i) ^ 2 = 0 := by
    nlinarith [sq_nonneg (∑ i, x.x i * y.x i)]
  have hcross : (∑ i, x.x i * y.x i) = 0 := by nlinarith
  have hq : qdist c x y = c * (x.t * y.t) := by
    unfold qdist
    rw [hcross]
    ring
  unfold extNum
  rw [hq]
  calc
    y.t - c * (x.t * y.t) * x.t = (1 - c * x.t ^ 2) * y.t := by ring
    _ = 0 := by rw [hx]; ring

theorem extDen_eq_zero_of_spatial_origin (c : ℝ) (x y : LPoint c d)
    (hxs : spatialNormSq x.x = 0) : extDen c x y = 0 := by
  unfold extDen
  rw [hxs]
  simp

theorem extCos_totalized_zero_of_spatial_origin (c : ℝ) (x y : LPoint c d)
    (hxs : spatialNormSq x.x = 0) : extCos c x y = 0 := by
  unfold extCos
  rw [extDen_eq_zero_of_spatial_origin c x y hxs]
  simp

/-! ## 2. Near-origin half-aperture and a safe radius -/

/-- Clamped half-aperture.

Here r is a spatial radius, hence r≥0 in the geometric setting.  The r=0
branch is the continuous extension of the clamped ratio: for K>0 its limiting
value is 1, giving π/2.  Without this branch Lean's totalized real division
would turn 2K/0 into 0 and falsely report a zero aperture at the origin.
Negative r is outside the geometric domain and is assigned the same fallback.
-/
def halfAperture (c K r : ℝ) : ℝ :=
  if 0 < r then
    Real.arcsin (min 1 (2 * K / (Real.sqrt c * r)))
  else
    Real.pi / 2

theorem halfAperture_eq_pi_div_two_at_origin (c K : ℝ) :
    halfAperture c K 0 = Real.pi / 2 := by
  simp [halfAperture]

theorem halfAperture_nonneg_le_pi_div_two (c K r : ℝ)
    (hc : 0 < c) (hK : 0 < K) (hr : 0 ≤ r) :
    0 ≤ halfAperture c K r ∧ halfAperture c K r ≤ Real.pi / 2 := by
  by_cases hr0 : r = 0
  · subst r
    rw [halfAperture_eq_pi_div_two_at_origin]
    constructor <;> linarith [Real.pi_pos]
  · have hrpos : 0 < r := lt_of_le_of_ne hr (Ne.symm hr0)
    simp only [halfAperture, hrpos, ite_true]
    have hs : 0 < Real.sqrt c := Real.sqrt_pos.2 hc
    have hratio : 0 ≤ 2 * K / (Real.sqrt c * r) := by positivity
    have hmin0 : 0 ≤ min 1 (2 * K / (Real.sqrt c * r)) :=
      le_min zero_le_one hratio
    exact ⟨Real.arcsin_nonneg.2 hmin0, Real.arcsin_le_pi_div_two _⟩

theorem halfAperture_antitone_in_r (c K r₁ r₂ : ℝ)
    (hc : 0 < c) (hK : 0 < K) (h0 : 0 ≤ r₁) (hr : r₁ ≤ r₂) :
    halfAperture c K r₂ ≤ halfAperture c K r₁ := by
  have hs : 0 < Real.sqrt c := Real.sqrt_pos.2 hc
  have hr2 : 0 ≤ r₂ := le_trans h0 hr
  by_cases h1 : r₁ = 0
  · subst r₁
    rw [halfAperture_eq_pi_div_two_at_origin]
    exact (halfAperture_nonneg_le_pi_div_two c K r₂ hc hK hr2).2
  · have h1pos : 0 < r₁ := lt_of_le_of_ne h0 (Ne.symm h1)
    have h2pos : 0 < r₂ := lt_of_lt_of_le h1pos hr
    simp only [halfAperture, h1pos, h2pos, ite_true]
    have hden : Real.sqrt c * r₁ ≤ Real.sqrt c * r₂ :=
      mul_le_mul_of_nonneg_left hr hs.le
    have hratio : 2 * K / (Real.sqrt c * r₂) ≤
        2 * K / (Real.sqrt c * r₁) :=
      div_le_div_of_nonneg_left (by positivity) (mul_pos hs h1pos) hden
    have hmin : min 1 (2 * K / (Real.sqrt c * r₂)) ≤
        min 1 (2 * K / (Real.sqrt c * r₁)) := by
      exact min_le_min (le_refl 1) hratio
    exact Real.arcsin_le_arcsin hmin

/-- At and below the un-clipped threshold, clamping forces the degenerate π/2 cone. -/
theorem halfAperture_eq_pi_div_two_near_origin (c K r : ℝ)
    (hc : 0 < c) (hK : 0 < K) (hr : 0 < r)
    (hsmall : r ≤ 2 * K / Real.sqrt c) :
    halfAperture c K r = Real.pi / 2 := by
  simp only [halfAperture, hr, ite_true]
  have hs : 0 < Real.sqrt c := Real.sqrt_pos.2 hc
  have hratio : 1 ≤ 2 * K / (Real.sqrt c * r) := by
    rw [le_div_iff₀ (mul_pos hs hr)]
    have : Real.sqrt c * r ≤ 2 * K := by
      calc
        Real.sqrt c * r ≤ Real.sqrt c * (2 * K / Real.sqrt c) :=
          mul_le_mul_of_nonneg_left hsmall (le_of_lt hs)
        _ = 2 * K := by
          field_simp [ne_of_gt hs]
    simpa [mul_comm] using this
  rw [min_eq_left hratio]
  rw [show (1 : ℝ) = Real.sin (Real.pi / 2) by norm_num [Real.sin_pi_div_two]]
  exact Real.arcsin_sin (by linarith [Real.pi_pos]) (by linarith [Real.pi_pos])

/-- A positive maximum aperture gives an explicit parent-radius lower bound. -/
def safeRadius (c K aMax : ℝ) : ℝ :=
  2 * K / (Real.sqrt c * Real.sin aMax)

theorem halfAperture_le_aMax_of_safeRadius (c K aMax r : ℝ)
    (hc : 0 < c) (hK : 0 < K) (ha0 : 0 < aMax) (ha1 : aMax < Real.pi / 2)
    (hr : safeRadius c K aMax ≤ r) :
    halfAperture c K r ≤ aMax := by
  have hs : 0 < Real.sqrt c := Real.sqrt_pos.2 hc
  have hsin : 0 < Real.sin aMax :=
    Real.sin_pos_of_pos_of_lt_pi ha0 (by linarith [Real.pi_pos])
  have hsafe : 0 < safeRadius c K aMax := by
    unfold safeRadius
    positivity
  have hrpos : 0 < r := lt_of_lt_of_le hsafe hr
  have hratio : 2 * K / (Real.sqrt c * r) ≤ Real.sin aMax := by
    rw [div_le_iff₀ (mul_pos hs hrpos)]
    have hsafe_eq : Real.sqrt c * safeRadius c K aMax * Real.sin aMax = 2 * K := by
      unfold safeRadius
      field_simp [ne_of_gt hs, ne_of_gt hsin]
    have hmul : Real.sqrt c * safeRadius c K aMax ≤ Real.sqrt c * r :=
      mul_le_mul_of_nonneg_left hr (le_of_lt hs)
    have : Real.sqrt c * safeRadius c K aMax * Real.sin aMax
        ≤ Real.sqrt c * r * Real.sin aMax :=
      mul_le_mul_of_nonneg_right hmul (le_of_lt hsin)
    nlinarith
  have hmin : min 1 (2 * K / (Real.sqrt c * r)) ≤ Real.sin aMax := by
    exact le_trans (min_le_right _ _) hratio
  have hsin_le_one : Real.sin aMax ≤ 1 := Real.sin_le_one _
  simp only [halfAperture, hrpos, ite_true]
  calc
    Real.arcsin (min 1 (2 * K / (Real.sqrt c * r)))
        ≤ Real.arcsin (Real.sin aMax) := Real.arcsin_le_arcsin hmin
    _ = aMax := Real.arcsin_sin (by linarith [Real.pi_pos]) (by linarith)

/-! ## 3. Parallel transport is an isometry on tangent spaces -/

/-- Algebraic parallel-transport formula with q=-c<x,y> and q>1.
This file proves tangent membership and Lorentz isometry on tangent inputs;
it does not prove existence/uniqueness of a geodesic or a connection. -/
def transport (c : ℝ) (x y u : LPoint c d) : LPoint c d :=
  vadd u (vsmul (c * lorentz c y u / (qdist c x y + 1)) (vadd x y))

theorem transport_tangent (c : ℝ) (x y u : LPoint c d)
    (hyy : lorentz c y y = -1 / c)
    (hxy : qdist c x y = -c * lorentz c x y)
    (hq : 1 < qdist c x y) :
    tangentAt c y (transport c x y u) := by
  have hc : c ≠ 0 := by
    intro h
    subst c
    simp only [qdist] at hq
    linarith
  have hqne : qdist c x y + 1 ≠ 0 := by linarith
  have hyx : lorentz c y x = lorentz c x y := lorentz_symm c y x
  have hys : lorentz c y (vadd x y) = -(qdist c x y + 1) / c := by
    rw [lorentz_add_right, hyx, hyy]
    rw [hxy]
    field_simp [hc]
    ring
  unfold tangentAt transport
  rw [lorentz_add_right, lorentz_smul_right, hys]
  field_simp [hc, hqne]
  ring

theorem transport_preserves_lorentz (c : ℝ) (x y u v : LPoint c d)
    (hxx : lorentz c x x = -1 / c) (hyy : lorentz c y y = -1 / c)
    (hxy : qdist c x y = -c * lorentz c x y)
    (hxu : tangentAt c x u) (hxv : tangentAt c x v)
    (hq : 1 < qdist c x y) :
    lorentz c (transport c x y u) (transport c x y v) = lorentz c u v := by
  have hc : c ≠ 0 := by
    intro h
    subst c
    simp only [qdist] at hq
    linarith
  have hqne : qdist c x y + 1 ≠ 0 := by linarith
  have hyx : lorentz c y x = lorentz c x y := lorentz_symm c y x
  have hqx : lorentz c x y = -qdist c x y / c := by
    rw [hxy]
    field_simp [hc]
  have hxu0 : lorentz c x u = 0 := hxu
  have hxv0 : lorentz c x v = 0 := hxv
  have hsv : lorentz c (vadd x y) v = lorentz c y v := by
    rw [lorentz_add_left, hxv0, zero_add]
  have hsu : lorentz c u (vadd x y) = lorentz c u y := by
    rw [lorentz_add_right]
    have hux : lorentz c u x = 0 := by
      rw [lorentz_symm, hxu0]
    rw [hux, zero_add]
  have hss : lorentz c (vadd x y) (vadd x y) =
      -2 * (qdist c x y + 1) / c := by
    rw [lorentz_add_left, lorentz_add_right, lorentz_add_right,
      hxx, hyy, hyx, hqx]
    field_simp [hc]
    ring
  have hxv' : lorentz c x v = 0 := hxv
  have hux' : lorentz c u x = 0 := by rw [lorentz_symm, hxu]
  have hvx' : lorentz c v x = 0 := by rw [lorentz_symm, hxv]
  have huy : lorentz c u y = lorentz c y u := lorentz_symm c u y
  unfold transport
  simp only [lorentz_add_left, lorentz_add_right,
    lorentz_smul_left, lorentz_smul_right]
  rw [hxv', hux', hxx, hyx, hqx, hyy, huy]
  field_simp [hc, hqne]
  ring

/-! ## 4. Moving base points: coordinate identification is not transport

The witness uses c=1, d=2, and the two perpendicular spatial directions.
x=(sinh a,0,cosh a) and y=(0,sinh b,cosh b) lie on the upper sheet.  The
vectors u=(cosh a,0,sinh a) and v=(0,cosh b,sinh b) are their unit Lorentzian
tangent radial directions (the derivatives with respect to a and b).  Their
ambient coordinates are NOT interchangeable between T_x and T_y.
-/

private def e0 : Fin 2 → ℝ := fun i => if i = 0 then 1 else 0
private def e1 : Fin 2 → ℝ := fun i => if i = 1 then 1 else 0

private theorem e0_dot_e1 (a b : ℝ) :
    (∑ i : Fin 2, (a * e0 i) * (b * e1 i)) = 0 := by
  simp [e0, e1]

/-- Radial tangent at x in the first spatial direction. -/
def radialX (a : ℝ) : LPoint 1 2 :=
  ⟨fun i => Real.cosh a * e0 i, Real.sinh a⟩

/-- A second point y is moved in the perpendicular spatial direction. -/
def pointY (b : ℝ) : LPoint 1 2 :=
  ⟨fun i => Real.sinh b * e1 i, Real.cosh b⟩

def pointX (a : ℝ) : LPoint 1 2 :=
  ⟨fun i => Real.sinh a * e0 i, Real.cosh a⟩

def radialY (b : ℝ) : LPoint 1 2 :=
  ⟨fun i => Real.cosh b * e1 i, Real.sinh b⟩

theorem pointX_onSheet (a : ℝ) : OnSheet 1 (pointX a) := by
  constructor
  · simp only [pointX, one_mul, spatialNormSq]
    rw [show (∑ i : Fin 2, (Real.sinh a * e0 i) ^ 2) = Real.sinh a ^ 2 by
      simp [e0]]
    linarith [Real.cosh_sq_sub_sinh_sq a]
  · exact Real.cosh_pos a

theorem pointY_onSheet (b : ℝ) : OnSheet 1 (pointY b) := by
  constructor
  · simp only [pointY, one_mul, spatialNormSq]
    rw [show (∑ i : Fin 2, (Real.sinh b * e1 i) ^ 2) = Real.sinh b ^ 2 by
      simp [e1]]
    linarith [Real.cosh_sq_sub_sinh_sq b]
  · exact Real.cosh_pos b

theorem radialX_tangent (a : ℝ) : tangentAt 1 (pointX a) (radialX a) := by
  unfold tangentAt lorentz pointX radialX
  rw [show (∑ i : Fin 2, (Real.sinh a * e0 i) * (Real.cosh a * e0 i))
      = Real.sinh a * Real.cosh a by simp [e0]]
  ring

theorem radialY_tangent (b : ℝ) : tangentAt 1 (pointY b) (radialY b) := by
  unfold tangentAt lorentz pointY radialY
  rw [show (∑ i : Fin 2, (Real.sinh b * e1 i) * (Real.cosh b * e1 i))
      = Real.sinh b * Real.cosh b by simp [e1]]
  ring

/-- The two ambient radial directions have a nonzero Lorentz inner product. -/
theorem radialX_radialY_lorentz (a b : ℝ) :
    lorentz 1 (radialX a) (radialY b) = -Real.sinh a * Real.sinh b := by
  unfold lorentz radialX radialY
  rw [e0_dot_e1]
  ring

theorem pointX_radialY_lorentz (a b : ℝ) :
    lorentz 1 (pointX a) (radialY b) = -Real.cosh a * Real.sinh b := by
  unfold lorentz pointX radialY
  rw [e0_dot_e1]
  ring

private theorem sinh_pos_of_pos {b : ℝ} (hb : 0 < b) : 0 < Real.sinh b := by
  have hnonneg : 0 ≤ Real.sinh b := by
    rw [← Real.sinh_zero]
    exact Real.sinh_le_sinh.mpr hb.le
  have hne : Real.sinh b ≠ 0 := by
    intro h
    have hb0 : b = 0 := Real.sinh_eq_zero.mp h
    linarith
  exact lt_of_le_of_ne hnonneg (Ne.symm hne)

/-- Reusing the coordinates of v as if they belonged to T_x is invalid:
`v` generally fails the tangent condition at x. -/
theorem radialY_not_tangent_at_pointX_of_b_pos (a b : ℝ)
    (hb : 0 < b) :
    ¬ tangentAt 1 (pointX a) (radialY b) := by
  have hs := sinh_pos_of_pos hb
  rw [tangentAt, pointX_radialY_lorentz]
  intro hzero
  exact mul_ne_zero (ne_of_gt (Real.cosh_pos a)) (ne_of_gt hs)
    (by linarith)

/-- Consequently, adding an untransported vector from T_y to a vector in
T_x need not produce an element of T_x.  This is the direct algebraic reason
not to merge raw coordinates from different base points. -/
theorem untransported_add_not_tangent_at_pointX (a b : ℝ)
    (u : LPoint 1 2) (hu : tangentAt 1 (pointX a) u) (hb : 0 < b) :
    ¬ tangentAt 1 (pointX a) (vadd u (radialY b)) := by
  rw [tangentAt, lorentz_add_right]
  have hu0 : lorentz 1 (pointX a) u = 0 := hu
  rw [hu0, zero_add, pointX_radialY_lorentz]
  have hs := sinh_pos_of_pos hb
  intro hzero
  exact mul_ne_zero (ne_of_gt (Real.cosh_pos a)) (ne_of_gt hs)
    (by linarith)

/-- Adding untransported vectors from different tangent spaces is not a
Lorentz-isometric operation.  Even the simplest comparison, the ambient inner
product of u and v, differs from the Euclidean coordinate dot product. -/
theorem untransported_cross_inner_product_differs (a b : ℝ) :
    lorentz 1 (radialX a) (radialY b) -
      (∑ i, (radialX a).x i * (radialY b).x i)
      = -Real.sinh a * Real.sinh b := by
  rw [radialX_radialY_lorentz]
  unfold radialX radialY
  rw [e0_dot_e1]
  ring

/-- Concrete numerical instance: at a=b=log 2, the untransported vectors are
not orthogonal, while their spatial coordinate dot product is zero. -/
theorem moving_basepoint_numeric_witness :
    let a := Real.log 2
    let u := radialX a
    let v := radialY a
    tangentAt 1 (pointX a) u ∧
      ¬ tangentAt 1 (pointX a) v ∧
      lorentz 1 u v = -9 / 16 := by
  have ha : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hsinh : Real.sinh (Real.log 2) = 3 / 4 := by
    rw [Real.sinh_log (by norm_num : (0 : ℝ) < 2)]
    norm_num
  refine ⟨radialX_tangent _, ?_, ?_⟩
  · exact radialY_not_tangent_at_pointX_of_b_pos _ _ ha
  · rw [radialX_radialY_lorentz, hsinh]
    norm_num

/-- Isometry fails if the tangent-input hypotheses are dropped.  Here x=O,
q=cosh b=5/4, and u=x is not in T_x: the transported self-inner-product is
1/9, whereas <x,x>=-1.  This does not contradict the tangent-only theorem. -/
theorem transport_non_tangent_norm_counterexample :
    let b := Real.log 2
    let x := pointX 0
    let y := pointY b
    let u := x
    1 < qdist 1 x y ∧
      ¬ tangentAt 1 x u ∧
      lorentz 1 u u = -1 ∧
      lorentz 1 (transport 1 x y u) (transport 1 x y u) = 1 / 9 := by
  have hC : Real.cosh (Real.log 2) = 5 / 4 := by
    rw [Real.cosh_log (by norm_num : (0 : ℝ) < 2)]
    norm_num
  have hS : Real.sinh (Real.log 2) = 3 / 4 := by
    rw [Real.sinh_log (by norm_num : (0 : ℝ) < 2)]
    norm_num
  have hxx : lorentz 1 (pointX 0) (pointX 0) = -1 := by
    have h := lorentz_self_of_onSheet 1 (pointX 0) one_pos
      (pointX_onSheet 0)
    simpa using h
  have hyy : lorentz 1 (pointY (Real.log 2)) (pointY (Real.log 2)) = -1 := by
    have h := lorentz_self_of_onSheet 1 (pointY (Real.log 2)) one_pos
      (pointY_onSheet (Real.log 2))
    simpa using h
  have hxy : lorentz 1 (pointX 0) (pointY (Real.log 2)) =
      -Real.cosh (Real.log 2) := by
    unfold lorentz pointX pointY
    simp [e0, e1]
  have hq : qdist 1 (pointX 0) (pointY (Real.log 2)) =
      Real.cosh (Real.log 2) := by
    rw [qdist_eq_neg_c_lorentz]
    rw [hxy]
    ring
  have hq1 : 1 < qdist 1 (pointX 0) (pointY (Real.log 2)) := by
    rw [hq, hC]
    norm_num
  have hxu : ¬ tangentAt 1 (pointX 0) (pointX 0) := by
    rw [tangentAt, hxx]
    norm_num
  refine ⟨hq1, hxu, hxx, ?_⟩
  have hyx : lorentz 1 (pointY (Real.log 2)) (pointX 0) =
      -Real.cosh (Real.log 2) := by
    rw [lorentz_symm, hxy]
  have hss : lorentz 1 (vadd (pointX 0) (pointY (Real.log 2)))
      (vadd (pointX 0) (pointY (Real.log 2))) =
      -2 * (Real.cosh (Real.log 2) + 1) := by
    rw [lorentz_add_left, lorentz_add_right, lorentz_add_right,
      hxx, hyy, hxy, hyx]
    ring
  have hyu : lorentz 1 (pointY (Real.log 2)) (pointX 0) =
      -Real.cosh (Real.log 2) := hyx
  set a : ℝ := -Real.cosh (Real.log 2) /
    (qdist 1 (pointX 0) (pointY (Real.log 2)) + 1) with ha
  have hcoef : 1 * lorentz 1 (pointY (Real.log 2)) (pointX 0) /
      (qdist 1 (pointX 0) (pointY (Real.log 2)) + 1) = a := by
    rw [hyu, ha]
    ring
  unfold transport
  rw [hcoef]
  simp only [lorentz_add_left, lorentz_add_right,
    lorentz_smul_left, lorentz_smul_right]
  rw [hxx, hxy, hyx, hyy]
  have haval : a = -(5 / 4 : ℝ) / (5 / 4 + 1) := by
    rw [ha, hq, hC]
  rw [haval, hC]
  norm_num

/-! ### Transport domain restrictions

These are not failures of the isometry theorem.  They mark where its formula
cannot be applied: c=0 is outside the hyperboloid convention, and q=-1 is the
zero denominator of this particular transport expression.
-/

theorem transport_denominator_zero_at_q_eq_neg_one (c : ℝ) (x y _u : LPoint c d)
    (hq : qdist c x y = -1) :
    qdist c x y + 1 = 0 := by linarith

theorem transport_c0_outside_sheet (x : LPoint 0 d) :
    ¬ OnSheet 0 x := by
  intro h
  nlinarith [h.1]

end

end LorentzConeTransport
