/-
# 谱 log-square 势：标量代数与导数边界

候选势为 `ρ(x) = (log x)^2`。本文件只证明正谱变量 `x > 0` 上的事实：

1. `(log x)^2 ≥ 0`，且 `(log x)^2 = 0 ↔ x = 1`；
2. `HasDerivAt (fun y => (log y)^2) (2 * log x / x) x`；
3. 导数在 `0 < x < 1` 时为负、在 `x > 1` 时为正；
4. 在 `0 < x < 1` 上，`|2 * log x / x| > |2 * (x - 1)|`，
   并给出 `x = 10^-4` 的显式 witness。

## 不形式化的内容

- `Real.log x` 在 `x ≤ 0` 时被 mathlib 全化为 `0`；本文件不把这一约定解释为
  零特征值处有定义的 log barrier，也不声称负特征值属于适用范围。
- `clampLogSquareρ eps x` 在 `0 < x ≤ eps` 上恒为常数 `(log eps)^2`。
  本文件对 `0 < x < eps` 证明双侧 `HasDerivAt ... 0`，对 `x = eps` 只证明
  常数侧集合 `Set.Ioc 0 eps` 内的 `HasDerivWithinAt ... 0`，不主张双侧可微。
  `eps` 的具体数值未定，也不固定为 `1e-12`。
- 不形式化 PyTorch `eigh` 的反向。重特征值处特征向量不唯一，本文件没有
  特征值扰动公式、矩阵链式法则或编码器参数梯度定理。
- 不证明训练逃逸、收敛、编码器梯度非零或语义对齐。
-/

import Mathlib

namespace SpectralLogBarrier

/-- 理想正谱 log-square 势。其实际适用域是 `x > 0`；`x ≤ 0` 不在数学解释内。 -/
noncomputable def logSquareρ (x : ℝ) : ℝ := (Real.log x) ^ 2

/-- 对 `x > 0`，log-square 势非负。 -/
theorem logSquareρ_nonneg (x : ℝ) (_hx : 0 < x) : 0 ≤ logSquareρ x := by
  unfold logSquareρ
  exact sq_nonneg (Real.log x)

/-- 对 `x > 0`，log-square 势为零当且仅当 `x = 1`。 -/
theorem logSquareρ_eq_zero_iff (x : ℝ) (hx : 0 < x) :
    logSquareρ x = 0 ↔ x = 1 := by
  unfold logSquareρ
  rw [sq_eq_zero_iff, Real.log_eq_zero]
  constructor
  · rintro (hzero | hone | hneg_one)
    · exact False.elim (hx.ne' hzero)
    · exact hone
    · linarith
  · intro hone
    exact Or.inr (Or.inl hone)

/-- 等价的正向零点形式，便于直接使用 `Real.eq_one_of_pos_of_log_eq_zero`。 -/
theorem eq_one_of_logSquareρ_eq_zero (x : ℝ) (hx : 0 < x)
    (hzero : logSquareρ x = 0) : x = 1 :=
  (logSquareρ_eq_zero_iff x hx).mp hzero

/-- 正谱变量处的导数：`ρ'(x) = 2 log x / x`。 -/
theorem logSquareρ_hasDerivAt (x : ℝ) (hx : 0 < x) :
    HasDerivAt logSquareρ (2 * Real.log x / x) x := by
  have hlog : HasDerivAt Real.log x⁻¹ x := Real.hasDerivAt_log hx.ne'
  have hpow := hlog.pow 2
  convert hpow using 1
  · ext y
    simp [logSquareρ]
  · simp only [Nat.cast_ofNat]
    ring

/-- 导数公式的 `deriv` 形式。 -/
theorem deriv_logSquareρ (x : ℝ) (hx : 0 < x) :
    deriv logSquareρ x = 2 * Real.log x / x :=
  (logSquareρ_hasDerivAt x hx).deriv

/-- `0 < x < 1` 时导数严格为负。 -/
theorem logSquareρ_deriv_neg_of_lt_one (x : ℝ) (hx0 : 0 < x) (hx1 : x < 1) :
    2 * Real.log x / x < 0 := by
  have hlog : Real.log x < 0 := Real.log_neg hx0 hx1
  have hxinv : 0 < x⁻¹ := inv_pos.mpr hx0
  have hmul : Real.log x * x⁻¹ < 0 := mul_neg_of_neg_of_pos hlog hxinv
  rw [div_eq_mul_inv]
  linarith

/-- `x > 1` 时导数严格为正。 -/
theorem logSquareρ_deriv_pos_of_gt_one (x : ℝ) (hx1 : 1 < x) :
    0 < 2 * Real.log x / x := by
  have hx0 : 0 < x := lt_trans zero_lt_one hx1
  have hlog : 0 < Real.log x := Real.log_pos hx1
  have hxinv : 0 < x⁻¹ := inv_pos.mpr hx0
  have hmul : 0 < Real.log x * x⁻¹ := mul_pos hlog hxinv
  rw [div_eq_mul_inv]
  linarith

/-- 导数符号定理的 `deriv` 形式：小于 1 时指向增大特征值的下降方向。 -/
theorem deriv_logSquareρ_neg_of_lt_one (x : ℝ) (hx0 : 0 < x) (hx1 : x < 1) :
    deriv logSquareρ x < 0 := by
  rw [deriv_logSquareρ x hx0]
  exact logSquareρ_deriv_neg_of_lt_one x hx0 hx1

/-- 导数符号定理的 `deriv` 形式：大于 1 时指向减小特征值的下降方向。 -/
theorem deriv_logSquareρ_pos_of_gt_one (x : ℝ) (hx1 : 1 < x) :
    0 < deriv logSquareρ x := by
  have hx0 : 0 < x := lt_trans zero_lt_one hx1
  rw [deriv_logSquareρ x hx0]
  exact logSquareρ_deriv_pos_of_gt_one x hx1

/--
在 `0 < x < 1` 上，log-square 的标量导数绝对值严格大于 Gauss 势
`(x - 1)^2` 的导数绝对值 `|2 * (x - 1)|`。

这里比较的只是**同一谱变量 x 上的导数模**，不是特征值对矩阵或编码器参数的梯度，
也不推出训练速度、逃逸或收敛结论。
-/
theorem logSquareρ_abs_deriv_gt_gauss_of_lt_one (x : ℝ) (hx0 : 0 < x) (hx1 : x < 1) :
    |2 * Real.log x / x| > |2 * (x - 1)| := by
  have hx_ne_one : x ≠ 1 := ne_of_lt hx1
  have hlog_upper : Real.log x < x - 1 :=
    Real.log_lt_sub_one_of_pos hx0 hx_ne_one
  have hlog_neg : Real.log x < 0 := Real.log_neg hx0 hx1
  have hone_sub_x : 0 < 1 - x := by linarith
  have hneg_log : 1 - x < -Real.log x := by linarith
  have hxinv_one : 1 < x⁻¹ := by
    rw [one_lt_inv₀ hx0]
    exact hx1
  have hcompare : 1 - x < -Real.log x / x := by
    calc
      1 - x < (1 - x) * x⁻¹ := by
        nlinarith [mul_lt_mul_of_pos_left hxinv_one hone_sub_x]
      _ = (1 - x) / x := by rw [div_eq_mul_inv]
      _ < -Real.log x / x := by
        exact (div_lt_div_iff_of_pos_right hx0).mpr hneg_log
  have hleft_abs : |2 * Real.log x / x| = -2 * Real.log x / x := by
    have hquot : Real.log x / x < 0 := div_neg_of_neg_of_pos hlog_neg hx0
    have htwoquot : 2 * (Real.log x / x) < 0 := by linarith
    rw [show 2 * Real.log x / x = 2 * (Real.log x / x) by ring]
    rw [abs_of_neg htwoquot]
    ring
  have hright_abs : |2 * (x - 1)| = 2 * (1 - x) := by
    have hneg : 2 * (x - 1) < 0 := by linarith
    rw [abs_of_neg hneg]
    ring
  rw [hleft_abs, hright_abs]
  have hmul : 2 * (1 - x) < 2 * (-Real.log x / x) :=
    mul_lt_mul_of_pos_left hcompare (by norm_num)
  have hright : 2 * (-Real.log x / x) = -2 * Real.log x / x := by ring
  rw [hright] at hmul
  exact hmul

/-- 数值 witness：`x = 1e-4 = 1/10000` 时，log-square 导数模大于 Gauss 导数模。 -/
theorem logSquareρ_abs_deriv_gt_gauss_at_ten_pow_minus_four :
    |2 * Real.log (1 / 10000) / (1 / 10000 : ℝ)| >
      |2 * ((1 / 10000 : ℝ) - 1)| := by
  have hxpos : (0 : ℝ) < 1 / 10000 := by norm_num
  have hxlt : (1 / 10000 : ℝ) < 1 := by norm_num
  exact logSquareρ_abs_deriv_gt_gauss_of_lt_one _ hxpos hxlt

/-! ## clamp 区域的严格边界

实现可用 `max x eps` 后再取 log-square。为避免把 `x = eps` 处的拼接可微性
误写成已证事实，这里用 `x < eps` 的分支定义常数区。`eps` 的具体数值尚未确定。
-/

/-- clamp 模型：`x < eps` 时取常数 `(log eps)^2`，否则取 `(log x)^2`；
    因而在 `x = eps` 处两式一致。有意义的谱域仍要求 `x > 0`，使用时应取 `0 < eps`。 -/
noncomputable def clampLogSquareρ (eps x : ℝ) : ℝ :=
  if x < eps then (Real.log eps) ^ 2 else (Real.log x) ^ 2

/-- 对 `0 < x ≤ eps`，clamp 后的势等于常数 `(log eps)^2`。
    注意该函数值结论包含拼接点 `x = eps`。 -/
theorem clampLogSquareρ_eq_constant_of_le (eps x : ℝ) (_hx0 : 0 < x) (hxle : x ≤ eps) :
    clampLogSquareρ eps x = (Real.log eps) ^ 2 := by
  by_cases hxlt : x < eps
  · simp [clampLogSquareρ, hxlt]
  · have hxe : x = eps := le_antisymm hxle (le_of_not_gt hxlt)
    subst x
    simp [clampLogSquareρ]

/-- 在整个常数侧区间 `Set.Ioc 0 eps` 上，限制于该集合的导数均为 `0`；
    特别包含 `x = eps`。这不是拼接点处的双侧导数定理。 -/
theorem clampLogSquareρ_hasDerivWithinAt_zero_of_mem_Ioc
    (eps x : ℝ) (hx : x ∈ Set.Ioc (0 : ℝ) eps) :
    HasDerivWithinAt (clampLogSquareρ eps) 0 (Set.Ioc (0 : ℝ) eps) x := by
  have hconst : ∀ y ∈ Set.Ioc (0 : ℝ) eps,
      clampLogSquareρ eps y = (Real.log eps) ^ 2 := fun y hy =>
    clampLogSquareρ_eq_constant_of_le eps y hy.1 hy.2
  exact HasDerivWithinAt.congr
    (hasDerivWithinAt_const x (Set.Ioc (0 : ℝ) eps) ((Real.log eps) ^ 2)) hconst (hconst x hx)

/-- 若 `0 < x < eps`，则 `x` 的某个邻域仍在常数区，因此该点双侧导数为 `0`。
    这不覆盖拼接边界 `x = eps`，也不主张 `x ≤ 0` 有谱势意义。 -/
theorem clampLogSquareρ_hasDerivAt_zero_of_lt (eps x : ℝ) (hx0 : 0 < x) (hx : x < eps) :
    HasDerivAt (clampLogSquareρ eps) 0 x := by
  have heventually : ∀ᶠ y in nhds x, clampLogSquareρ eps y = (Real.log eps) ^ 2 := by
    filter_upwards [Iio_mem_nhds hx, Ioi_mem_nhds hx0] with y hy_lt hy_pos
    exact clampLogSquareρ_eq_constant_of_le eps y hy_pos hy_lt.le
  exact (hasDerivAt_const x ((Real.log eps) ^ 2)).congr_of_eventuallyEq heventually

/-- 常数区内部函数值的便捷形式，便于按 `x < eps` 直接使用。 -/
theorem clampLogSquareρ_eq_constant_of_lt (eps x : ℝ) (hx0 : 0 < x) (hx : x < eps) :
    clampLogSquareρ eps x = (Real.log eps) ^ 2 :=
  clampLogSquareρ_eq_constant_of_le eps x hx0 hx.le

/-- `clampLogSquareρ eps x` 的零点分类。要求 `0 < eps`；不要求 `x>0`，
    因为实现先取 `max x eps`，但负 x 会落入常数 clamp 区。 -/
theorem clampLogSquareρ_eq_zero_iff (eps x : ℝ) (heps : 0 < eps) :
    clampLogSquareρ eps x = 0 ↔
      (eps < 1 ∧ x = 1) ∨ (eps = 1 ∧ x ≤ 1) := by
  have hdef : clampLogSquareρ eps x = (Real.log (max x eps)) ^ 2 := by
    unfold clampLogSquareρ
    by_cases hx : x < eps
    · simp [hx, max_eq_right hx.le]
    · simp [hx, max_eq_left (le_of_not_gt hx)]
  rw [hdef, sq_eq_zero_iff]
  constructor
  · intro hlog
    have hmax1 : max x eps = 1 := by
      rcases Real.log_eq_zero.mp hlog with (hzero | hone | hneg)
      · have hpos : 0 < max x eps := lt_max_of_lt_right heps
        linarith
      · exact hone
      · have hpos : 0 < max x eps := lt_max_of_lt_right heps
        linarith
    by_cases hx : x ≤ eps
    · have hmaxeps : max x eps = eps := max_eq_right hx
      rw [hmaxeps] at hmax1
      exact Or.inr ⟨hmax1, hx.trans (le_of_eq hmax1)⟩
    · have hxgt : eps ≤ x := le_of_lt (lt_of_not_ge hx)
      rw [max_eq_left hxgt] at hmax1
      exact Or.inl ⟨by linarith, hmax1⟩
  · rintro (⟨heps1, rfl⟩ | ⟨rfl, hxle⟩)
    · rw [max_eq_left (le_of_lt heps1), Real.log_one]
    · rw [max_eq_right hxle]
      simp

/-- 有限维均值版的逐项零集；这里给出未除 d 的和。 -/
theorem clampedLogSquareSum_eq_zero_iff {d : ℕ} (hd : 0 < d) (eps : ℝ) (heps : 0 < eps)
    (lam : Fin d → ℝ) :
    ∑ i : Fin d, clampLogSquareρ eps (lam i) = 0 ↔
      if eps = 1 then ∀ i, lam i ≤ 1 else eps < 1 ∧ ∀ i, lam i = 1 := by
  constructor
  · intro hsum
    have hnonneg : ∀ i, 0 ≤ clampLogSquareρ eps (lam i) := by
      intro i
      unfold clampLogSquareρ
      split_ifs <;> exact sq_nonneg _
    have heach : ∀ i, clampLogSquareρ eps (lam i) = 0 := by
      intro i
      have hle : clampLogSquareρ eps (lam i) ≤
          ∑ j : Fin d, clampLogSquareρ eps (lam j) :=
        Finset.single_le_sum (fun j _ => hnonneg j) (Finset.mem_univ i)
      rw [hsum] at hle
      exact le_antisymm hle (hnonneg i)
    by_cases he1 : eps = 1
    · simp only [he1, ite_true]
      intro i
      exact ((clampLogSquareρ_eq_zero_iff eps (lam i) heps).mp (heach i)).resolve_left
        (fun h => h.1.ne he1) |>.2
    · simp only [he1, ite_false]
      have heps1 : eps < 1 := by
        by_contra hnot
        have hgt : 1 < eps := lt_of_le_of_ne (le_of_not_gt hnot) (Ne.symm he1)
        have hi : Fin d := ⟨0, hd⟩
        rcases (clampLogSquareρ_eq_zero_iff eps (lam hi) heps).mp (heach hi) with
          ⟨hlt, _⟩ | ⟨heq, _⟩
        · linarith
        · exact he1 heq
      exact ⟨heps1, fun i =>
        ((clampLogSquareρ_eq_zero_iff eps (lam i) heps).mp (heach i)).resolve_right
          (fun h => he1 h.1) |>.2⟩
  · intro h
    apply Finset.sum_eq_zero
    intro i _
    by_cases he1 : eps = 1
    · have hle : ∀ i, lam i ≤ 1 := by
        simpa only [he1, ite_true] using h
      exact (clampLogSquareρ_eq_zero_iff eps (lam i) heps).mpr
        (Or.inr ⟨he1, hle i⟩)
    · have hlt : eps < 1 ∧ ∀ i, lam i = 1 := by
        simpa only [he1, ite_false] using h
      exact (clampLogSquareρ_eq_zero_iff eps (lam i) heps).mpr
        (Or.inl ⟨hlt.1, hlt.2 i⟩)

end SpectralLogBarrier
