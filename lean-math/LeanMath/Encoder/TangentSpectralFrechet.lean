import Mathlib
import LeanMath.AntiCollapse.SecondOrder.RankDeficiencyMemory

/-!
C126: fixed-origin tangent moments and the distinction between tangent
arithmetic averaging and a hyperbolic Fréchet mean.

The spectral part is a direct instantiation of `GroupedDispersion` and
`RankDeficiencyMemory`: after mapping every point to the SAME tangent space
`T_O H`, the usual Euclidean Gram decomposition and rank bounds apply.  It does
NOT validate those formulas for arbitrary manifold means, moving reference
points, parallel-transported coordinates, EMA mixtures or raw Lorentz ambient
coordinates.

The second part gives an explicit two-point counterexample in H².  No general
existence, uniqueness or closed form of Fréchet means is proved.  The final part
shows that PR is scale invariant and therefore cannot replace a trace/energy
anti-collapse condition.
-/

namespace TangentSpectralFrechet

open BigOperators Finset Matrix
open GroupedDispersion

set_option maxHeartbeats 1600000

noncomputable section

/-! ## 1. Fixed-origin tangent coordinates inherit the Euclidean identities -/

/-- C = W + B in the fixed tangent coordinates. -/
theorem tangent_total_eq_within_add_between {G d : ℕ} {N : Fin G → ℕ}
    (u : (g : Fin G) → Fin (N g) → Fin d → ℝ)
    (s : Finset (Fin G)) (hN : ∀ g ∈ s, 0 < N g)
    (hs : 0 < totalN N s) (p q : Fin d) :
    totalAt u s (blockMean N s (groupMean u)) p q =
      within u s p q + between N s (groupMean u) p q :=
  totalAt_global_eq_within_add_between u s hN hs p q

/-- rank W ≤ min d (N-G) for complete, nonempty groups. -/
theorem tangent_within_rank_le {G d : ℕ} {N : Fin G → ℕ}
    (u : (g : Fin G) → Fin (N g) → Fin d → ℝ) :
    Matrix.rank (withinFullMatrix u Finset.univ)
      ≤ min d (∑ g : Fin G, (N g - 1)) :=
  RankDeficiencyMemory.within_rank_le_min_dim_N_sub_G u

/-- rank B ≤ G-1 for nonempty groups. -/
theorem tangent_between_rank_le {G d : ℕ} {N : Fin G → ℕ}
    (u : (g : Fin G) → Fin (N g) → Fin d → ℝ)
    (hN : ∀ g, 0 < N g) (hG : 0 < G) :
    Matrix.rank (fun p q => between N Finset.univ (groupMean u) p q) ≤ G - 1 :=
  RankDeficiencyMemory.between_rank_le_pred_G (groupMean u) hN hG

/-- Population PR T²/S is invariant under multiplication of the Gram by a>0. -/
theorem pr_scale_invariant (T S a : ℝ) (ha : 0 < a) (hT : 0 < T) :
    (a * T) ^ 2 / (a ^ 2 * S) = T ^ 2 / S := by
  have ha0 : a ≠ 0 := ne_of_gt ha
  by_cases hS : S = 0
  · subst S
    simp
  · calc
      (a * T) ^ 2 / (a ^ 2 * S) = a ^ 2 * T ^ 2 / (a ^ 2 * S) := by ring
      _ = T ^ 2 / S := by field_simp [ha0, hS]

/-- For εI in dimension four, PR=4 while the trace is 4ε. -/
theorem pr_does_not_control_trace (ε : ℝ) (hε : 0 < ε) :
    let d : ℕ := 4
    let T := (d : ℝ) * ε
    let S := (d : ℝ) * ε ^ 2
    T ^ 2 / S = 4 ∧ T = 4 * ε := by
  dsimp
  constructor
  · field_simp [ne_of_gt hε]
  · ring

/-! ## 2. Direction and entailment scalar algebra -/

/-- Cosine of the angle between spatial ambient vectors. -/
def directionCos {d : ℕ} (x y : Fin d → ℝ) : ℝ :=
  (∑ i, x i * y i) /
    (Real.sqrt (∑ i, x i ^ 2) * Real.sqrt (∑ i, y i ^ 2))

/-- Positive radial scaling leaves direction cosine unchanged. -/
theorem directionCos_scale_pos {d : ℕ} (x y : Fin d → ℝ) (a b : ℝ)
    (ha : 0 < a) (hb : 0 < b)
    (hx : 0 < ∑ i, x i ^ 2) (hy : 0 < ∑ i, y i ^ 2) :
    directionCos (fun i => a * x i) (fun i => b * y i) = directionCos x y := by
  have ha0 : a ≠ 0 := ne_of_gt ha
  have hb0 : b ≠ 0 := ne_of_gt hb
  have hsx : Real.sqrt (∑ i, x i ^ 2) ≠ 0 :=
    ne_of_gt (Real.sqrt_pos.2 hx)
  have hsy : Real.sqrt (∑ i, y i ^ 2) ≠ 0 :=
    ne_of_gt (Real.sqrt_pos.2 hy)
  unfold directionCos
  have hsumx : ∑ i, (a * x i) ^ 2 = a ^ 2 * ∑ i, x i ^ 2 := by
    simp_rw [mul_pow, Finset.mul_sum]
  have hsumy : ∑ i, (b * y i) ^ 2 = b ^ 2 * ∑ i, y i ^ 2 := by
    simp_rw [mul_pow, Finset.mul_sum]
  have hcross : ∑ i, (a * x i) * (b * y i) =
      a * b * ∑ i, x i * y i := by
    simp_rw [← mul_assoc]
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [hsumx, hsumy, hcross]
  have hsqrtx : Real.sqrt (a ^ 2 * ∑ i, x i ^ 2) =
      a * Real.sqrt (∑ i, x i ^ 2) := by
    rw [Real.sqrt_mul (sq_nonneg a), Real.sqrt_sq (le_of_lt ha)]
  have hsqrty : Real.sqrt (b ^ 2 * ∑ i, y i ^ 2) =
      b * Real.sqrt (∑ i, y i ^ 2) := by
    rw [Real.sqrt_mul (sq_nonneg b), Real.sqrt_sq (le_of_lt hb)]
  rw [hsqrtx, hsqrty]
  field_simp [ha0, hb0, hsx, hsy]

/-- MERU-style exterior-angle hinge in radians. -/
def entailHinge (e a : ℝ) : ℝ := max 0 (e - a)

theorem entailHinge_nonneg (e a : ℝ) : 0 ≤ entailHinge e a :=
  le_max_left _ _

/-- Zero set is exactly cone membership e≤a, with no margin or validity claim. -/
theorem entailHinge_zero_iff (e a : ℝ) : entailHinge e a = 0 ↔ e ≤ a := by
  unfold entailHinge
  rw [max_eq_left_iff]
  constructor
  · intro h
    linarith
  · intro h
    linarith

/-- Squared hinge has the same zero set and remains nonnegative. -/
def entailHingeSq (e a : ℝ) : ℝ := entailHinge e a ^ 2

theorem entailHingeSq_zero_iff (e a : ℝ) : entailHingeSq e a = 0 ↔ e ≤ a := by
  unfold entailHingeSq
  rw [sq_eq_zero_iff, entailHinge_zero_iff]

/-! ## 3. A concrete H² counterexample -/

/-- Lorentz ambient point [x,y,t], curvature -1. -/
structure H2 where
  x : ℝ
  y : ℝ
  t : ℝ

/-- Lorentz inner product, not the Riemannian positive inner product. -/
def lorentz (p q : H2) : ℝ :=
  p.x * q.x + p.y * q.y - p.t * q.t

/-- Origin O=[0,0,1]. -/
def O : H2 := ⟨0, 0, 1⟩

/-- Cosine of hyperbolic distance: q(p,q)=cosh d(p,q). -/
def qdist (p q : H2) : ℝ := -lorentz p q

/-- Hyperbolic distance via arcosh; valid on the upper sheet. -/
def hdist (p q : H2) : ℝ := Real.arcosh (qdist p q)

/-- Point at radial coordinate k along a unit Euclidean direction v. -/
def hyper (k vx vy : ℝ) : H2 :=
  ⟨Real.sinh k * vx, Real.sinh k * vy, Real.cosh k⟩

/-- The origin Log in ambient coordinates; its time projection is zero. -/
def logSpace (p : H2) : ℝ × ℝ :=
  let q := p.t
  let a := Real.arcosh q / Real.sqrt (q ^ 2 - 1)
  (a * p.x, a * p.y)

/-- For k>0 and a unit direction, Log_O(hyper k v)=k v. -/
theorem log_hyper (k vx vy : ℝ) (hk : 0 < k)
    (_hv : vx ^ 2 + vy ^ 2 = 1) :
    logSpace (hyper k vx vy) = (k * vx, k * vy) := by
  have hc : 1 ≤ Real.cosh k := Real.one_le_cosh k
  have hq2 : Real.cosh k ^ 2 - 1 = Real.sinh k ^ 2 := by
    linarith [Real.cosh_sq_sub_sinh_sq k]
  have hs : 0 < Real.sinh k := by
    have hnonneg : 0 ≤ Real.sinh k := by
      rw [← Real.sinh_zero]
      exact Real.sinh_le_sinh.mpr hk.le
    have hne : Real.sinh k ≠ 0 := by
      intro h
      have hk0 : k = 0 := Real.sinh_eq_zero.mp h
      linarith
    exact lt_of_le_of_ne hnonneg (Ne.symm hne)
  have hsqrt : Real.sqrt (Real.cosh k ^ 2 - 1) = Real.sinh k := by
    rw [hq2, Real.sqrt_sq_eq_abs, abs_of_nonneg hs.le]
  have har : Real.arcosh (Real.cosh k) = k := Real.arcosh_cosh hk.le
  unfold logSpace hyper
  simp only
  rw [har, hsqrt]
  apply Prod.ext <;> field_simp [ne_of_gt hs]

/-- q between two points on radial unit directions. -/
theorem qdist_hyper (a b vx vy wx wy : ℝ) :
    qdist (hyper a vx vy) (hyper b wx wy) =
      Real.cosh a * Real.cosh b - Real.sinh a * Real.sinh b * (vx * wx + vy * wy) := by
  unfold qdist lorentz hyper
  ring

/-- Fréchet energy for two equal-weight samples. -/
def energy (p x y : H2) : ℝ := (hdist p x ^ 2 + hdist p y ^ 2) / 2

/-- Upper sheet of the curvature -1 Lorentz hyperboloid. -/
def OnUpperHyperboloid (p : H2) : Prop :=
  qdist p p = 1 ∧ 0 < p.t

/-- Global minimizer over valid points of the upper hyperboloid only. -/
def IsFrechetMean (m x y : H2) : Prop :=
  ∀ p : H2, OnUpperHyperboloid p → energy m x y ≤ energy p x y

private theorem cosh_mul_log_two (n : ℕ) :
    Real.cosh ((n : ℝ) * Real.log 2) = ((2 ^ n : ℝ) + (2 ^ n : ℝ)⁻¹) / 2 := by
  rw [← Real.log_pow, Real.cosh_log (by positivity)]

private theorem sinh_mul_log_two (n : ℕ) :
    Real.sinh ((n : ℝ) * Real.log 2) = ((2 ^ n : ℝ) - (2 ^ n : ℝ)⁻¹) / 2 := by
  rw [← Real.log_pow, Real.sinh_log (by positivity)]

/-- Exact rational comparison q(m,x)<q(t,x) for the explicit witness below. -/
theorem q_m_lt_q_t :
    qdist (hyper (Real.log 2) 1 0) (hyper (10 * Real.log 2) (3 / 5) (4 / 5)) <
    qdist (hyper (6 * Real.log 2) 1 0) (hyper (10 * Real.log 2) (3 / 5) (4 / 5)) := by
  rw [qdist_hyper, qdist_hyper]
  simp only [zero_mul, add_zero]
  -- q(k)=cosh k*C-(3/5)sinh k*S for the first sample direction.
  have hC := cosh_mul_log_two 10
  have hS := sinh_mul_log_two 10
  have hc1 := cosh_mul_log_two 1
  have hs1 := sinh_mul_log_two 1
  have hc6 := cosh_mul_log_two 6
  have hs6 := sinh_mul_log_two 6
  norm_num at hC hS hc1 hs1 hc6 hs6
  rw [hC, hS, hc1, hs1, hc6, hs6]
  have hSpos : (0 : ℝ) < 1048575 / 2048 := by norm_num
  have hCS : (1048575 : ℝ) / 2048 < 1048577 / 2048 := by norm_num
  nlinarith

/-- The tangent-arithmetic candidate t is not a global Fréchet minimizer. -/
theorem tangent_mean_not_frechet_mean :
    let x := hyper (10 * Real.log 2) (3 / 5) (4 / 5)
    let y := hyper (10 * Real.log 2) (3 / 5) (-(4 / 5))
    let t := hyper (6 * Real.log 2) 1 0
    ((logSpace x).1 + (logSpace y).1) / 2 = 6 * Real.log 2 ∧
      ((logSpace x).2 + (logSpace y).2) / 2 = 0 ∧
      (logSpace t).1 = 6 * Real.log 2 ∧ (logSpace t).2 = 0 ∧
      ¬ IsFrechetMean t x y := by
  dsimp
  have hL : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hvx : (3 / 5 : ℝ) ^ 2 + (4 / 5 : ℝ) ^ 2 = 1 := by norm_num
  have hvy : (3 / 5 : ℝ) ^ 2 + (-(4 / 5 : ℝ)) ^ 2 = 1 := by norm_num
  have hlogx := log_hyper (10 * Real.log 2) (3 / 5) (4 / 5) (by positivity) hvx
  have hlogy := log_hyper (10 * Real.log 2) (3 / 5) (-(4 / 5)) (by positivity) hvy
  have hlogt := log_hyper (6 * Real.log 2) 1 0 (by positivity) (by norm_num)
  have hq1pos : 1 ≤ qdist (hyper (Real.log 2) 1 0)
      (hyper (10 * Real.log 2) (3 / 5) (4 / 5)) := by
    rw [qdist_hyper]
    have hc1 := cosh_mul_log_two 1
    have hs1 := sinh_mul_log_two 1
    have hC := cosh_mul_log_two 10
    have hS := sinh_mul_log_two 10
    norm_num at hc1 hs1 hC hS
    rw [hc1, hs1]
    nlinarith
  have hq6pos : 1 ≤ qdist (hyper (6 * Real.log 2) 1 0)
      (hyper (10 * Real.log 2) (3 / 5) (4 / 5)) := by
    rw [qdist_hyper]
    have hc6 := cosh_mul_log_two 6
    have hs6 := sinh_mul_log_two 6
    have hC := cosh_mul_log_two 10
    have hS := sinh_mul_log_two 10
    norm_num at hc6 hs6 hC hS
    rw [hc6, hs6]
    nlinarith
  have hltx : hdist (hyper (Real.log 2) 1 0) (hyper (10 * Real.log 2) (3 / 5) (4 / 5)) <
      hdist (hyper (6 * Real.log 2) 1 0) (hyper (10 * Real.log 2) (3 / 5) (4 / 5)) := by
    unfold hdist
    apply (Real.arcosh_lt_arcosh (lt_of_lt_of_le zero_lt_one hq1pos)
      (lt_of_lt_of_le zero_lt_one hq6pos)).2
    exact q_m_lt_q_t
  have hq_my : qdist (hyper (Real.log 2) 1 0) (hyper (10 * Real.log 2) (3 / 5) (-(4 / 5))) =
      qdist (hyper (Real.log 2) 1 0) (hyper (10 * Real.log 2) (3 / 5) (4 / 5)) := by
    rw [qdist_hyper, qdist_hyper]
    ring
  have hq_ty : qdist (hyper (6 * Real.log 2) 1 0) (hyper (10 * Real.log 2) (3 / 5) (-(4 / 5))) =
      qdist (hyper (6 * Real.log 2) 1 0) (hyper (10 * Real.log 2) (3 / 5) (4 / 5)) := by
    rw [qdist_hyper, qdist_hyper]
    ring
  have hlty : hdist (hyper (Real.log 2) 1 0) (hyper (10 * Real.log 2) (3 / 5) (-(4 / 5))) <
      hdist (hyper (6 * Real.log 2) 1 0) (hyper (10 * Real.log 2) (3 / 5) (-(4 / 5))) := by
    unfold hdist
    rw [hq_my, hq_ty]
    exact hltx
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [hlogx, hlogy]
    ring
  · rw [hlogx, hlogy]
    simp
  · have h := congrArg Prod.fst hlogt
    rw [h]
    ring
  · have h := congrArg Prod.snd hlogt
    rw [h]
    ring
  · intro hfree
    have hmvalid : OnUpperHyperboloid (hyper (Real.log 2) 1 0) := by
      constructor
      · rw [qdist_hyper]
        have hc1 := cosh_mul_log_two 1
        have hs1 := sinh_mul_log_two 1
        norm_num at hc1 hs1
        rw [hc1, hs1]
        norm_num
      · exact Real.cosh_pos _
    have hle := hfree (hyper (Real.log 2) 1 0) hmvalid
    unfold energy at hle
    have hx0 : 0 ≤ hdist (hyper (Real.log 2) 1 0)
        (hyper (10 * Real.log 2) (3 / 5) (4 / 5)) := by
      unfold hdist
      exact Real.arcosh_nonneg hq1pos
    have hy0 : 0 ≤ hdist (hyper (Real.log 2) 1 0)
        (hyper (10 * Real.log 2) (3 / 5) (-(4 / 5))) := by
      unfold hdist
      exact Real.arcosh_nonneg (by rw [hq_my]; exact hq1pos)
    nlinarith [sq_nonneg (hdist (hyper (Real.log 2) 1 0)
        (hyper (10 * Real.log 2) (3 / 5) (4 / 5))),
      sq_nonneg (hdist (hyper (Real.log 2) 1 0)
        (hyper (10 * Real.log 2) (3 / 5) (-(4 / 5)))),
      sq_nonneg (hdist (hyper (6 * Real.log 2) 1 0)
        (hyper (10 * Real.log 2) (3 / 5) (4 / 5))),
      sq_nonneg (hdist (hyper (6 * Real.log 2) 1 0)
        (hyper (10 * Real.log 2) (3 / 5) (-(4 / 5))))]

end

end TangentSpectralFrechet
