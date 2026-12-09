import Mathlib

/-!
C111: finite scalar algebra for multi-source logistic cross-encoder ranking.

For own CE `a` and other CEs `b : Fin K → ℝ`, define
`x j = a - b j` and `L = log (1 + ∑ j, exp (x j))`.
Theorems require `[Nonempty (Fin K)]`, i.e. at least one other source; the
runtime empty-history case is an exact bypass. They cover positivity, K=1
softplus identity, derivatives and weight sums only. They do not prove real
token-mean CE, reader/decoder Jacobians, semantic negative validity, nonzero
parameter gradients, optimization, retrieval, anti-collapse or benefit.
-/

namespace MultiSourceRanking

noncomputable section

def x (a b : ℝ) : ℝ := a - b

def Z (a : ℝ) (b : Fin K → ℝ) : ℝ :=
  1 + ∑ j, Real.exp (x a (b j))

def loss (a : ℝ) (b : Fin K → ℝ) : ℝ := Real.log (Z a b)

def ownWeight (a : ℝ) (b : Fin K → ℝ) : ℝ :=
  (∑ j, Real.exp (x a (b j))) / Z a b

def otherWeight (a : ℝ) (b : Fin K → ℝ) (j : Fin K) : ℝ :=
  Real.exp (x a (b j)) / Z a b

theorem exp_sum_pos (a : ℝ) (b : Fin K → ℝ) [Nonempty (Fin K)] :
    0 < ∑ j, Real.exp (x a (b j)) := by
  apply Finset.sum_pos
  · intro i _
    exact Real.exp_pos _
  · exact Finset.univ_nonempty

theorem Z_pos (a : ℝ) (b : Fin K → ℝ) [Nonempty (Fin K)] : 0 < Z a b := by
  unfold Z
  linarith [exp_sum_pos a b]

theorem loss_pos (a : ℝ) (b : Fin K → ℝ) [Nonempty (Fin K)] : 0 < loss a b := by
  unfold loss Z
  apply Real.log_pos
  linarith [exp_sum_pos a b]

theorem Z_eq_one_add_exp (a b₀ : ℝ) :
    Z (K := 1) a (fun _ => b₀) = 1 + Real.exp (x a b₀) := by
  simp [Z]

theorem loss_one_eq_softplus (a b₀ : ℝ) :
    loss (K := 1) a (fun _ => b₀) = Real.log (1 + Real.exp (a - b₀)) := by
  unfold loss
  rw [Z_eq_one_add_exp]
  rfl

theorem Z_hasDerivAt_own (b : Fin K → ℝ) (a : ℝ) :
    HasDerivAt (fun t => Z t b) (∑ j, Real.exp (x a (b j))) a := by
  have hterm : ∀ j ∈ (Finset.univ : Finset (Fin K)),
      HasDerivAt (fun t => Real.exp (t - b j)) (Real.exp (a - b j)) a := by
    intro j _
    convert (Real.hasDerivAt_exp (a - b j)).comp a
      ((hasDerivAt_id a).sub_const (b j)) using 1
    · funext t
      rfl
    · simp
  have hsum := HasDerivAt.sum (u := Finset.univ) hterm
  have hz := hsum.const_add 1
  convert hz using 1
  · funext t
    simp [Z, x, Finset.sum_apply]
  · simp [x]

theorem loss_hasDerivAt_own (a : ℝ) (b : Fin K → ℝ) [Nonempty (Fin K)] :
    HasDerivAt (fun t => loss t b) (ownWeight a b) a := by
  have hz := Z_hasDerivAt_own b a
  have hpos := ne_of_gt (Z_pos a b)
  have hlog := (Real.hasDerivAt_log hpos).comp a hz
  convert hlog using 1
  · funext t
    simp [loss, Function.comp_def]
  · simp [ownWeight, div_eq_mul_inv, mul_comm]

theorem loss_own_deriv (a : ℝ) (b : Fin K → ℝ) [Nonempty (Fin K)] :
    deriv (fun t => loss t b) a = ownWeight a b :=
  (loss_hasDerivAt_own a b).deriv

private def replaceAt (j : Fin K) (b : Fin K → ℝ) (t : ℝ) : Fin K → ℝ :=
  fun i => if i = j then t else b i

theorem Z_hasDerivAt_other (a : ℝ) (b : Fin K → ℝ) (j : Fin K) :
    HasDerivAt (fun t => Z a (replaceAt j b t))
      (-Real.exp (x a (b j))) (b j) := by
  have hterm : ∀ i ∈ (Finset.univ : Finset (Fin K)),
      HasDerivAt (fun t => Real.exp (a - replaceAt j b t i))
        (if i = j then -Real.exp (a - b j) else 0) (b j) := by
    intro i _
    by_cases hi : i = j
    · subst i
      have h := (Real.hasDerivAt_exp (a - b j)).comp (b j)
        ((hasDerivAt_id (b j)).const_sub a)
      convert h using 1
      · funext t
        simp [replaceAt]
      · simp
    · have hconst : (fun t => Real.exp (a - replaceAt j b t i)) =
          fun _ => Real.exp (a - b i) := by
        funext t
        simp [replaceAt, hi]
      rw [hconst]
      simp [hi]
      exact hasDerivAt_const (b j) _
  have hsum0 := HasDerivAt.sum (u := Finset.univ) hterm
  have hsum' : HasDerivAt
      (fun t => ∑ i, Real.exp (a - replaceAt j b t i))
      (-Real.exp (a - b j)) (b j) := by
    convert hsum0 using 1
    · funext t
      simp only [Finset.sum_apply]
    · simp [Finset.sum_ite_eq', Finset.mem_univ, replaceAt]
  have hz := hsum'.const_add 1
  convert hz using 1
  · funext t
    simp [Z, x, Finset.sum_apply]
  · simp [x]

set_option maxHeartbeats 800000 in
theorem loss_hasDerivAt_other (a : ℝ) (b : Fin K → ℝ) (j : Fin K)
    [Nonempty (Fin K)] :
    HasDerivAt (fun t => loss a (replaceAt j b t))
      (-otherWeight a b j) (b j) := by
  have hz := Z_hasDerivAt_other a b j
  have hb : Z a (replaceAt j b (b j)) = Z a b := by
    unfold Z x
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    by_cases hi : i = j
    · subst i; simp [replaceAt]
    · simp [replaceAt, hi]
  have hpos : Z a (replaceAt j b (b j)) ≠ 0 := by
    rw [hb]
    exact ne_of_gt (Z_pos a b)
  have hlog : HasDerivAt
      (fun t => Real.log (Z a (replaceAt j b t)))
      (-Real.exp (x a (b j)) / Z a b) (b j) := by
    have hc := (Real.hasDerivAt_log hpos).comp (b j) hz
    rw [hb] at hc
    convert hc using 1
    · funext t
      rfl
    · simp only [div_eq_mul_inv, mul_neg, one_mul, mul_comm]
  convert hlog using 1
  · funext t
    rfl
  · simp [loss, otherWeight, x, div_eq_mul_inv]

theorem loss_other_deriv (a : ℝ) (b : Fin K → ℝ) (j : Fin K)
    [Nonempty (Fin K)] :
    deriv (fun t => loss a (replaceAt j b t)) (b j)
      = -otherWeight a b j :=
  (loss_hasDerivAt_other a b j).deriv

theorem ownWeight_pos_lt_one (a : ℝ) (b : Fin K → ℝ) [Nonempty (Fin K)] :
    0 < ownWeight a b ∧ ownWeight a b < 1 := by
  unfold ownWeight Z
  have hs := exp_sum_pos a b
  constructor
  · exact div_pos hs (by linarith)
  · apply (div_lt_one (by linarith)).mpr
    linarith

theorem ownWeight_eq_sum_otherWeights (a : ℝ) (b : Fin K → ℝ) :
    ownWeight a b = ∑ j, otherWeight a b j := by
  unfold ownWeight otherWeight Z
  rw [← Finset.sum_div]

theorem ownWeight_equal_ce (a : ℝ) :
    ownWeight (K := K) a (fun _ => a) = (K : ℝ) / ((K : ℝ) + 1) := by
  have hsum : ∑ _j : Fin K, Real.exp (x a a) = (K : ℝ) := by
    simp [x, Finset.sum_const]
  unfold ownWeight Z
  rw [hsum]
  ring

end

end MultiSourceRanking
