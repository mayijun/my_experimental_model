import Mathlib

/-! # token 居中能量下限（B=1 可估计）

对应 `math/active.md` §2.2.33。对每个序列、每一维定义居中方差
`v_j = (1/N) Σ_i (x_ij - mean_j)^2`，总能量 `v̄ = mean_j v_j`，下限损失为
`L = max(0, γ - sqrt(v̄))`。

本文件验证：
- 逐维方差与总能量的非负、居中平移不变、按尺度平方缩放（`cvarMean`）；
- 下限项非负；
- 零集等价于 `v̄ ≥ γ²`（γ≥0）；
- 在 `v̄ < γ²` 时把表示缩小 c<1 会严格增大下限损失。

不验证：多样本/多模态聚合、随机梯度、训练收益、与对比/重建损失的相互作用。
这些属于实现边界，不能由本文件的代数结论推出。
-/

namespace TokenVarianceFloor

noncomputable def mean {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  (∑ i, x i) / (n : ℝ)

noncomputable def cvar {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  (∑ i, (x i - mean x) ^ 2) / (n : ℝ)

theorem mean_shift {n : ℕ} (hn : n ≠ 0) (x : Fin n → ℝ) (c : ℝ) :
    mean (fun i => x i + c) = mean x + c := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  unfold mean
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  simp only [nsmul_eq_mul]
  field_simp

theorem mean_scale {n : ℕ} (x : Fin n → ℝ) (c : ℝ) :
    mean (fun i => c * x i) = c * mean x := by
  unfold mean
  rw [← Finset.mul_sum]
  ring

theorem cvar_shift {n : ℕ} (hn : n ≠ 0) (x : Fin n → ℝ) (c : ℝ) :
    cvar (fun i => x i + c) = cvar x := by
  unfold cvar
  rw [mean_shift hn]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  have h : x i + c - (mean x + c) = x i - mean x := by ring
  rw [h]

theorem cvar_scale {n : ℕ} (x : Fin n → ℝ) (c : ℝ) :
    cvar (fun i => c * x i) = c ^ 2 * cvar x := by
  unfold cvar
  rw [mean_scale (x := x) (c := c)]
  have h : ∀ i, (c * x i - c * mean x) ^ 2 = c ^ 2 * (x i - mean x) ^ 2 := by
    intro i
    ring
  simp_rw [h]
  rw [← Finset.mul_sum, mul_div_assoc]

theorem cvar_nonneg {n : ℕ} (hn : n ≠ 0) (x : Fin n → ℝ) : 0 ≤ cvar x := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast Nat.pos_of_ne_zero hn
  unfold cvar
  exact div_nonneg (Finset.sum_nonneg (fun i _ => sq_nonneg _)) hn'.le

theorem mean_const {n : ℕ} (hn : n ≠ 0) (c : ℝ) :
    mean (fun _ : Fin n => c) = c := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  unfold mean
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  simp only [nsmul_eq_mul]
  field_simp

theorem cvar_const {n : ℕ} (hn : n ≠ 0) (c : ℝ) :
    cvar (fun _ : Fin n => c) = 0 := by
  unfold cvar
  rw [mean_const hn]
  simp

/-- 逐维方差的均值（总居中能量），是 §2.2.33 实际使用的标量。 -/
noncomputable def cvarMean {n d : ℕ} (x : Fin n → Fin d → ℝ) : ℝ :=
  (∑ j, cvar (fun i => x i j)) / (d : ℝ)

theorem cvarMean_shift {n d : ℕ} (hn : n ≠ 0) (x : Fin n → Fin d → ℝ) (c : ℝ) :
    cvarMean (fun i j => x i j + c) = cvarMean x := by
  unfold cvarMean
  congr 1
  apply Finset.sum_congr rfl
  intro j _
  exact cvar_shift hn (fun i => x i j) c

theorem cvarMean_scale {n d : ℕ} (x : Fin n → Fin d → ℝ) (c : ℝ) :
    cvarMean (fun i j => c * x i j) = c ^ 2 * cvarMean x := by
  unfold cvarMean
  have h : ∀ j, cvar (fun i => c * x i j) = c ^ 2 * cvar (fun i => x i j) := by
    intro j
    exact cvar_scale (fun i => x i j) c
  simp_rw [h]
  rw [← Finset.mul_sum, mul_div_assoc]

theorem cvarMean_nonneg {n d : ℕ} (hn : n ≠ 0) (x : Fin n → Fin d → ℝ) :
    0 ≤ cvarMean x := by
  unfold cvarMean
  have hd : (0 : ℝ) ≤ d := by positivity
  exact div_nonneg
    (Finset.sum_nonneg (fun j _ => cvar_nonneg hn (fun i => x i j))) hd

/-- 单维下限项 `max(0, γ - sqrt v)`。 -/
noncomputable def hinge (γ v : ℝ) : ℝ := max 0 (γ - Real.sqrt v)

theorem hinge_nonneg (γ v : ℝ) : 0 ≤ hinge γ v := le_max_left _ _

theorem hinge_eq_zero_iff {γ v : ℝ} (hγ : 0 ≤ γ) (hv : 0 ≤ v) :
    hinge γ v = 0 ↔ γ ^ 2 ≤ v := by
  unfold hinge
  constructor
  · intro h
    have hle : γ - Real.sqrt v ≤ 0 := by
      have := (max_eq_left_iff).mp h
      exact this
    have hs : γ ≤ Real.sqrt v := by linarith
    have hss : γ * γ ≤ Real.sqrt v * Real.sqrt v :=
      mul_le_mul hs hs hγ (le_trans hγ hs)
    have hv' : (Real.sqrt v) ^ 2 = v := Real.sq_sqrt hv
    calc
      γ ^ 2 = γ * γ := by ring
      _ ≤ (Real.sqrt v) ^ 2 := by simpa [pow_two] using hss
      _ = v := hv'
  · intro h
    have hs : γ ≤ Real.sqrt v := by
      have h2 : γ ^ 2 ≤ (Real.sqrt v) ^ 2 := by
        rw [Real.sq_sqrt hv]
        exact h
      calc
        γ = Real.sqrt (γ ^ 2) := (Real.sqrt_sq hγ).symm
        _ ≤ Real.sqrt ((Real.sqrt v) ^ 2) := Real.sqrt_le_sqrt h2
        _ = Real.sqrt v := by rw [Real.sqrt_sq (Real.sqrt_nonneg v)]
    have hzero : γ - Real.sqrt v ≤ 0 := by linarith
    rw [max_eq_left hzero]

/-- 表示整体缩小 `c<1` 时，低于下限的维度损失严格增大。 -/
theorem hinge_scale_lt {γ v c : ℝ} (hγ : 0 ≤ γ) (hv : 0 < v)
    (hc0 : 0 < c) (hc1 : c < 1) (hfloor : v < γ ^ 2) :
    hinge γ v < hinge γ (c ^ 2 * v) := by
  have hcv : 0 ≤ c ^ 2 * v := by positivity
  have hs : Real.sqrt (c ^ 2 * v) = c * Real.sqrt v := by
    rw [Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc0.le]
  have hsv : 0 < Real.sqrt v := Real.sqrt_pos.mpr hv
  have hlt : Real.sqrt v < γ := by
    calc
      Real.sqrt v < Real.sqrt (γ ^ 2) := Real.sqrt_lt_sqrt hv.le hfloor
      _ = γ := Real.sqrt_sq hγ
  have hv1 : hinge γ v = γ - Real.sqrt v := by
    unfold hinge
    rw [max_eq_right (by linarith)]
  have hv2 : hinge γ (c ^ 2 * v) = γ - c * Real.sqrt v := by
    unfold hinge
    rw [hs, max_eq_right]
    nlinarith [hsv, hlt]
  rw [hv1, hv2]
  have hshrink : c * Real.sqrt v < 1 * Real.sqrt v :=
    mul_lt_mul_of_pos_right hc1 hsv
  have hshrink' : c * Real.sqrt v < Real.sqrt v := by simpa using hshrink
  linarith

end TokenVarianceFloor
