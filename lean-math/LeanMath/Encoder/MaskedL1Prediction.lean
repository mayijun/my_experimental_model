import LeanMath.Encoder.MaskedJepaLoss

/-!
# C75：跨模态 prediction 的 masked-L1

对应 `math/dev.md` §2.2.16 C75。位置集合 `ι` 与坐标集合 `κ` 均有限；
`valid/target` 的语义与 `MaskedJepaLoss` 相同：只有 `valid && target`
的位置进入分母。每个位置先对 `κ` 个坐标的绝对值求平均，再对目标位置求平均。

证明范围仅为有限实数代数、一元坐标导数和梯度累积线性。不证明真实
PyTorch 在零点的行为、bf16/fp32 kernel、完整编码器 Jacobian、DDP 通信、
优化器/resume、跨模态对应、反塌缩或训练收益。
-/

namespace MaskedL1Prediction

open MaskedJepaLoss

variable {ι κ : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ]

/-- 单个目标 token 的坐标平均绝对误差。`card κ = 0` 时按 Lean 的除零约定为 0；
实际模型的 `d > 0`，坐标导数定理显式要求这一前提。 -/
noncomputable def tokenL1 (r : κ → ℝ) : ℝ :=
  (∑ j : κ, |r j|) / (Fintype.card κ : ℝ)

/-- C75 式 (C75.2)：目标 token 等权、坐标平均，空目标由 `maskedMean` 显式归零。 -/
noncomputable def maskedL1 (valid target : ι → Bool) (r : ι → κ → ℝ) : ℝ :=
  maskedMean valid target (fun i => tokenL1 (r i))

theorem tokenL1_nonneg (r : κ → ℝ) : 0 ≤ tokenL1 r := by
  unfold tokenL1
  exact div_nonneg (Finset.sum_nonneg fun j _ => abs_nonneg (r j))
    (Nat.cast_nonneg _)

theorem tokenL1_zero_of_all_zero (r : κ → ℝ) (h : ∀ j, r j = 0) :
    tokenL1 r = 0 := by
  unfold tokenL1
  have hsum : (∑ j : κ, |r j|) = 0 := by
    apply Finset.sum_eq_zero
    intro j _
    rw [h j, abs_zero]
  rw [hsum, zero_div]

theorem tokenL1_zero_iff_of_card_pos (hd : 0 < Fintype.card κ) (r : κ → ℝ) :
    tokenL1 r = 0 ↔ ∀ j, r j = 0 := by
  have hdR : (Fintype.card κ : ℝ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hd)
  constructor
  · intro h j
    have hdiv : (∑ k : κ, |r k|) / (Fintype.card κ : ℝ) = 0 := h
    have hsum : (∑ k : κ, |r k|) = 0 :=
      (div_eq_zero_iff.mp hdiv).resolve_right hdR
    have hnonneg : ∀ k ∈ (Finset.univ : Finset κ), 0 ≤ |r k| :=
      fun k _ => abs_nonneg (r k)
    have hzero := (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp hsum j
      (Finset.mem_univ j)
    exact abs_eq_zero.mp hzero
  · exact tokenL1_zero_of_all_zero r

/-- 非空坐标维上，masked L1 为零当且仅当所有 active 残差坐标为零。
目标集合为空时，右侧的 active 前提天然为假，因此等价仍成立。 -/
theorem maskedL1_zero_iff (hd : 0 < Fintype.card κ)
    (valid target : ι → Bool) (r : ι → κ → ℝ) :
    maskedL1 valid target r = 0 ↔
      ∀ i, valid i → target i → ∀ j, r i j = 0 := by
  constructor
  · intro h i hv ht j
    have hnpos : 0 < targetCount valid target :=
      targetCount_pos_of_exists valid target ⟨i, hv, ht⟩
    have hnR : (targetCount valid target : ℝ) ≠ 0 := by
      exact_mod_cast (Nat.ne_of_gt hnpos)
    have hmean : maskedMean valid target (fun k => tokenL1 (r k)) = 0 := h
    unfold maskedMean at hmean
    rw [if_neg (Nat.ne_of_gt hnpos)] at hmean
    have hsum : targetSum valid target (fun k => tokenL1 (r k)) = 0 :=
      (div_eq_zero_iff.mp hmean).resolve_right hnR
    have hnonneg : ∀ k ∈ Finset.univ.filter (fun k => active valid target k),
        0 ≤ tokenL1 (r k) := fun k _ => tokenL1_nonneg (r k)
    have hi : i ∈ Finset.univ.filter (fun k => active valid target k) :=
      (mem_active valid target i).mpr ⟨hv, ht⟩
    have hzero := (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp hsum i hi
    exact (tokenL1_zero_iff_of_card_pos hd (r i)).mp hzero j
  · intro h
    have hsum : targetSum valid target (fun i => tokenL1 (r i)) = 0 := by
      unfold targetSum
      apply Finset.sum_eq_zero
      intro i hi
      have hv : valid i := (mem_active valid target i).mp hi |>.1
      have ht : target i := (mem_active valid target i).mp hi |>.2
      exact tokenL1_zero_of_all_zero (r i) (h i hv ht)
    unfold maskedL1 maskedMean
    by_cases hc : targetCount valid target = 0
    · rw [if_pos hc]
    · rw [if_neg hc, hsum, zero_div]

theorem maskedL1_nonneg (valid target : ι → Bool) (r : ι → κ → ℝ) :
    0 ≤ maskedL1 valid target r := by
  unfold maskedL1 maskedMean
  split_ifs with hc
  · exact le_rfl
  · apply div_nonneg _ (Nat.cast_nonneg _)
    exact Finset.sum_nonneg fun i _ => tokenL1_nonneg (r i)

/-- 只修改 pad、非目标位置或非 active 坐标，不改变 masked L1。 -/
theorem maskedL1_congr_on_active (valid target : ι → Bool)
    (rX rY : ι → κ → ℝ)
    (h : ∀ i, valid i → target i → ∀ j, rX i j = rY i j) :
    maskedL1 valid target rX = maskedL1 valid target rY := by
  apply maskedMean_congr_on_active
  intro i hv ht
  unfold tokenL1
  congr 1
  apply Finset.sum_congr rfl
  intro j _
  rw [h i hv ht j]

theorem maskedL1_empty_zero (valid target : ι → Bool) (r : ι → κ → ℝ)
    (hempty : ∀ i, ¬ (valid i ∧ target i)) :
    maskedL1 valid target r = 0 :=
  (all_invalid_zero valid target (fun i => tokenL1 (r i)) hempty).2

theorem tokenL1_const_mul (c : ℝ) (hc : 0 ≤ c) (r : κ → ℝ) :
    tokenL1 (fun j => c * r j) = c * tokenL1 r := by
  unfold tokenL1
  have hsum : (∑ j : κ, |c * r j|) = c * ∑ j : κ, |r j| := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    rw [abs_mul, abs_of_nonneg hc]
  rw [hsum, mul_div_assoc]

theorem maskedMean_const_mul (valid target : ι → Bool) (c : ℝ) (loss : ι → ℝ) :
    maskedMean valid target (fun i => c * loss i) =
      c * maskedMean valid target loss := by
  unfold maskedMean
  by_cases hc : targetCount valid target = 0
  · simp [hc]
  · have hsum : targetSum valid target (fun i => c * loss i) =
        c * targetSum valid target loss := by
      unfold targetSum
      rw [Finset.mul_sum]
    rw [if_neg hc, if_neg hc, hsum, mul_div_assoc]

theorem maskedL1_scale (valid target : ι → Bool) (c : ℝ) (hc : 0 ≤ c)
    (r : ι → κ → ℝ) :
    maskedL1 valid target (fun i j => c * r i j) =
      c * maskedL1 valid target r := by
  unfold maskedL1
  have hfun : (fun i => tokenL1 (fun j => c * r i j)) =
      fun i => c * tokenL1 (r i) := by
    funext i
    exact tokenL1_const_mul c hc (r i)
  rw [hfun, maskedMean_const_mul]

theorem tokenL1_add_le (r s : κ → ℝ) :
    tokenL1 (fun j => r j + s j) ≤ tokenL1 r + tokenL1 s := by
  unfold tokenL1
  have hsum : (∑ j : κ, |r j + s j|) ≤
      (∑ j : κ, |r j|) + ∑ j : κ, |s j| := by
    calc
      (∑ j : κ, |r j + s j|) ≤ ∑ j : κ, (|r j| + |s j|) :=
        Finset.sum_le_sum fun j _ => abs_add_le (r j) (s j)
      _ = (∑ j : κ, |r j|) + ∑ j : κ, |s j| := Finset.sum_add_distrib
  have hdiv := div_le_div_of_nonneg_right hsum (Nat.cast_nonneg (Fintype.card κ))
  rwa [add_div] at hdiv

theorem maskedMean_mono (valid target : ι → Bool) (f g : ι → ℝ)
    (h : ∀ i, valid i → target i → f i ≤ g i) :
    maskedMean valid target f ≤ maskedMean valid target g := by
  unfold maskedMean targetSum
  split_ifs with hc
  · exact le_rfl
  · apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
    apply Finset.sum_le_sum
    intro i hi
    have hv : valid i := (mem_active valid target i).mp hi |>.1
    have ht : target i := (mem_active valid target i).mp hi |>.2
    exact h i hv ht

theorem maskedL1_triangle (valid target : ι → Bool) (r s : ι → κ → ℝ) :
    maskedL1 valid target (fun i j => r i j + s i j) ≤
      maskedL1 valid target r + maskedL1 valid target s := by
  have hmono : maskedL1 valid target (fun i j => r i j + s i j) ≤
      maskedMean valid target (fun i => tokenL1 (r i) + tokenL1 (s i)) := by
    apply maskedMean_mono
    intro i _ _
    exact tokenL1_add_le (r i) (s i)
  have hlinear : maskedMean valid target (fun i => tokenL1 (r i) + tokenL1 (s i)) =
      maskedL1 valid target r + maskedL1 valid target s := by
    unfold maskedL1 maskedMean targetSum
    by_cases hc : targetCount valid target = 0
    · simp [hc]
    · rw [if_neg hc, if_neg hc, if_neg hc, Finset.sum_add_distrib, add_div]
  rwa [hlinear] at hmono

/-- 有限向量的 Cauchy–Schwarz 平方和形式。 -/
theorem abs_sum_sq_le_card_mul_sq_sum (s : Finset κ) (r : κ → ℝ) :
    (∑ j ∈ s, |r j|) ^ 2 ≤ (s.card : ℝ) * ∑ j ∈ s, (r j) ^ 2 := by
  have h := sq_sum_le_card_mul_sum_sq (s := s) (f := fun j => |r j|)
  simpa only [sq_abs] using h

/-- C75 式 (C75.3) 的均值形式：平均绝对误差不超过坐标均方根。 -/
theorem tokenL1_le_sqrt_mean_sq (hd : 0 < Fintype.card κ) (r : κ → ℝ) :
    tokenL1 r ≤ Real.sqrt ((∑ j : κ, (r j) ^ 2) / (Fintype.card κ : ℝ)) := by
  let c : ℝ := Fintype.card κ
  let A : ℝ := ∑ j : κ, |r j|
  let Q : ℝ := ∑ j : κ, (r j) ^ 2
  have hc : 0 < c := by
    dsimp [c]
    exact_mod_cast hd
  have hc0 : c ≠ 0 := ne_of_gt hc
  have hA : A ^ 2 ≤ c * Q := by
    simpa [c, A, Q] using abs_sum_sq_le_card_mul_sq_sum (Finset.univ) r
  have hsq : A ^ 2 ≤ c ^ 2 * (Q / c) := by
    have heq : c ^ 2 * (Q / c) = c * Q := by
      field_simp [hc0]
    rw [heq]
    exact hA
  have hsqrt : A ≤ c * Real.sqrt (Q / c) := by
    have h := Real.le_sqrt_of_sq_le hsq
    rwa [Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq (le_of_lt hc)] at h
  have hdiv := div_le_div_of_nonneg_right hsqrt (le_of_lt hc)
  have hright : (c * Real.sqrt (Q / c)) / c = Real.sqrt (Q / c) := by
    field_simp [hc0]
  rw [hright] at hdiv
  simpa [tokenL1, c, A, Q] using hdiv

theorem abs_hasDerivAt_of_ne_zero {r : ℝ} (hr : r ≠ 0) :
    HasDerivAt (fun x : ℝ => |x|) (SignType.sign r : ℝ) r :=
  hasDerivAt_abs hr

theorem abs_zero_not_differentiable :
    ¬ DifferentiableAt ℝ (fun x : ℝ => |x|) 0 :=
  not_differentiableAt_abs_zero

/-- 固定其他坐标，只让第 `j` 个坐标变化时，单个 token L1 的导数为
`sgn(r_j)/d`。位置均值的 `1/n` 因子由 `maskedMean` 另行保持。 -/
theorem tokenL1_hasDerivAt_coord [DecidableEq κ]
    (j : κ) (r : κ → ℝ) (hr : r j ≠ 0) :
    HasDerivAt
      (fun x : ℝ => tokenL1 (fun k => if k = j then x else r k))
      ((SignType.sign (r j) : ℝ) / (Fintype.card κ : ℝ)) (r j) := by
  have hderiv : ∀ k ∈ (Finset.univ : Finset κ),
      HasDerivAt (fun x : ℝ => |if k = j then x else r k|)
        (if k = j then (SignType.sign (r j) : ℝ) else 0) (r j) := by
    intro k _
    by_cases hk : k = j
    · subst k
      simpa using (hasDerivAt_abs hr)
    · have hconst : (fun x : ℝ => |if k = j then x else r k|) =
          fun _ : ℝ => |r k| := by
        funext x
        simp [hk]
      rw [hconst]
      simp [hk]
      exact hasDerivAt_const (r j) _
  have hsum := HasDerivAt.fun_sum hderiv
  have hsum' : HasDerivAt
      (fun x : ℝ => ∑ k : κ, |if k = j then x else r k|)
      (SignType.sign (r j) : ℝ) (r j) := by
    simpa using hsum
  simpa [tokenL1] using hsum'.div_const (Fintype.card κ : ℝ)

/-- C75 式 (C75.5) 的平滑候选；默认精确 L1 不启用它。 -/
noncomputable def smoothAbs (ε r : ℝ) : ℝ :=
  Real.sqrt (r ^ 2 + ε ^ 2)

theorem smoothAbs_ge_abs (r ε : ℝ) : |r| ≤ smoothAbs ε r := by
  unfold smoothAbs
  rw [← Real.sqrt_sq_eq_abs]
  exact Real.sqrt_le_sqrt (by nlinarith [sq_nonneg ε])

theorem smoothAbs_le_abs_add_eps (r ε : ℝ) (hε : 0 ≤ ε) :
    smoothAbs ε r ≤ |r| + ε := by
  unfold smoothAbs
  rw [Real.sqrt_le_iff]
  constructor
  · exact add_nonneg (abs_nonneg r) hε
  · have habs : |r| ^ 2 = r ^ 2 := sq_abs r
    nlinarith [mul_nonneg (abs_nonneg r) hε]

theorem smoothAbs_hasDerivAt (r ε : ℝ) (hε : 0 < ε) :
    HasDerivAt (fun x : ℝ => smoothAbs ε x)
      (r / Real.sqrt (r ^ 2 + ε ^ 2)) r := by
  have hpos : 0 < r ^ 2 + ε ^ 2 := by
    nlinarith [sq_nonneg r, sq_pos_of_pos hε]
  have hne : r ^ 2 + ε ^ 2 ≠ 0 := ne_of_gt hpos
  have hsne : Real.sqrt (r ^ 2 + ε ^ 2) ≠ 0 := by
    exact (Real.sqrt_pos.mpr hpos).ne'
  have hf : HasDerivAt (fun x : ℝ => x ^ 2 + ε ^ 2) (2 * r) r := by
    simpa using ((hasDerivAt_id r).pow 2).add_const (ε ^ 2)
  have hd := hf.sqrt hne
  have hd' : HasDerivAt (fun x : ℝ => smoothAbs ε x)
      (r / Real.sqrt (r ^ 2 + ε ^ 2)) r := by
    convert hd using 1
    · funext x
      simp [smoothAbs]
    · field_simp [hsne]
  exact hd'

/-- `microbatchAverage` 的线性；g=0 时沿用 Lean 的除零约定，
实际训练窗口要求 g>0。 -/
theorem microbatchAverage_linear {g : ℕ} (wI wT : ℝ) (lI lT : Fin g → ℝ) :
    microbatchAverage (fun k => wI * lI k + wT * lT k) =
      wI * microbatchAverage lI + wT * microbatchAverage lT := by
  unfold microbatchAverage
  have hI : (∑ k : Fin g, wI * lI k) = wI * ∑ k : Fin g, lI k := by
    rw [Finset.mul_sum]
  have hT : (∑ k : Fin g, wT * lT k) = wT * ∑ k : Fin g, lT k := by
    rw [Finset.mul_sum]
  rw [Finset.sum_add_distrib, hI, hT]
  ring

theorem g4_window_eq_sum_four (loss : Fin 4 → ℝ) :
    microbatchAverage loss = (loss 0 + loss 1 + loss 2 + loss 3) / 4 := by
  rw [microbatchAverage, Fin.sum_univ_four]
  ring

end MaskedL1Prediction
