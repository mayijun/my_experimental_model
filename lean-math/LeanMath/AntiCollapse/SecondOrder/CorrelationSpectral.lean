import Mathlib

/-! # 活跃维相关矩阵的非对角谱势

对应 `math/dev.md` §2.2.11.7。对 `m` 个方差为正的坐标，
`R_ij = C_ij / sqrt(C_ii C_jj)`。本文件只验证有限实数代数：
相关系数的逐维尺度不变性、对角为 1、非对角损失的非负/零集与 m=2 闭式。
不处理零方差维的剔除协议、浮点 epsilon、矩阵 PSD、编码器参数梯度或训练收益。
-/

namespace CorrelationSpectral

open Finset BigOperators

noncomputable section

/-- 总体协方差的逐维相关系数；正方差前提在使用时单独给出。 -/
def corr (C : Fin m → Fin m → ℝ) (i j : Fin m) : ℝ :=
  C i j / Real.sqrt (C i i * C j j)

/-- 非对角平方和；实现中的 `L_corr` 再除以 `m(m-1)/2` 的相应倍数。 -/
def offDiagSqSum (C : Fin m → Fin m → ℝ) : ℝ :=
  ∑ i : Fin m, ∑ j : Fin m, if i ≠ j then corr C i j ^ 2 else 0

theorem corr_diag {C : Fin m → Fin m → ℝ} (i : Fin m)
    (hii : 0 < C i i) : corr C i i = 1 := by
  unfold corr
  have hsqrt : Real.sqrt (C i i * C i i) = C i i := by
    rw [← sq, Real.sqrt_sq_eq_abs, abs_of_pos hii]
  rw [hsqrt]
  exact div_self (ne_of_gt hii)

/-- **CR1（逐维尺度不变）**：`D=diag(a_i), a_i>0` 时相关系数不变。 -/
theorem corr_scale_invariant {C : Fin m → Fin m → ℝ} (a : Fin m → ℝ)
    (ha : ∀ i, 0 < a i) (i j : Fin m) (hii : 0 < C i i) (hjj : 0 < C j j) :
    corr (fun p q => a p * a q * C p q) i j = corr C i j := by
  unfold corr
  have hai : 0 < a i := ha i
  have haj : 0 < a j := ha j
  have hci : 0 < C i i := hii
  have hcj : 0 < C j j := hjj
  have hprod : a i * a i * C i i * (a j * a j * C j j)
      = (a i * a j) ^ 2 * (C i i * C j j) := by ring
  rw [hprod, Real.sqrt_mul (sq_nonneg (a i * a j)),
    Real.sqrt_sq_eq_abs, abs_of_pos (mul_pos hai haj)]
  have hden : a i * a j * Real.sqrt (C i i * C j j) ≠ 0 := by
    exact mul_ne_zero (ne_of_gt (mul_pos hai haj))
      (ne_of_gt (Real.sqrt_pos.mpr (mul_pos hci hcj)))
  field_simp [hden]

/-- **CR2（非负）**：任意有限 C 的非对角平方和非负；零方差处分母为 0，
Lean 的除零约定会产生 0，但实现必须先排除这些坐标而不能依赖该约定。 -/
theorem offDiagSqSum_nonneg (C : Fin m → Fin m → ℝ) :
    0 ≤ offDiagSqSum C := by
  unfold offDiagSqSum
  exact Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => by
    split_ifs
    · exact sq_nonneg _
    · exact le_rfl))

/-- **CR3（零集：所有非对角相关为 0）**：平方和为零当且仅当每对 i≠j 的相关为 0。 -/
theorem offDiagSqSum_eq_zero_iff (C : Fin m → Fin m → ℝ) :
    offDiagSqSum C = 0 ↔ ∀ i j, i ≠ j → corr C i j = 0 := by
  constructor
  · intro h i j hij
    have hnonneg : ∀ p ∈ (Finset.univ : Finset (Fin m)),
        0 ≤ ∑ q : Fin m, (if p ≠ q then corr C p q ^ 2 else 0) := by
      intro p _
      exact Finset.sum_nonneg (fun q _ => by split_ifs <;> positivity)
    have hi : (∑ q : Fin m, (if i ≠ q then corr C i q ^ 2 else 0)) = 0 := by
      have hsum := Finset.sum_eq_zero_iff_of_nonneg hnonneg
      exact (hsum.mp h) i (Finset.mem_univ i)
    have hterm : (if i ≠ j then corr C i j ^ 2 else 0) = 0 := by
      have hn : ∀ q ∈ (Finset.univ : Finset (Fin m)),
          0 ≤ (if i ≠ q then corr C i q ^ 2 else 0) := by
        intro q _; split_ifs <;> positivity
      exact (Finset.sum_eq_zero_iff_of_nonneg hn).mp hi j (Finset.mem_univ j)
    rw [if_pos hij] at hterm
    have hsq : corr C i j ^ 2 = 0 := hterm
    exact sq_eq_zero_iff.mp hsq
  · intro h
    unfold offDiagSqSum
    apply Finset.sum_eq_zero
    intro i _
    apply Finset.sum_eq_zero
    intro j _
    by_cases hij : i ≠ j
    · simp [h i j hij]
    · simp [hij]

/-- **CR4（m=2 闭式）**：对称协方差的非对角平方和为 `2ρ²`。 -/
theorem offDiagSqSum_two (C : Fin 2 → Fin 2 → ℝ) (hsym : C 0 1 = C 1 0) :
    offDiagSqSum C = 2 * corr C 0 1 ^ 2 := by
  have hcorr : corr C 1 0 = corr C 0 1 := by
    unfold corr
    rw [hsym]
    rw [show C 1 1 * C 0 0 = C 0 0 * C 1 1 by ring]
  unfold offDiagSqSum
  norm_num [Fin.sum_univ_two, hcorr]
  ring

/-- m=2 时归一化损失 `R` 恰为 `ρ²`（实现除以 m(m-1)=2 的 Frobenius 形式）。 -/
theorem normalized_loss_two (C : Fin 2 → Fin 2 → ℝ) (hsym : C 0 1 = C 1 0) :
    (∑ i : Fin 2, ∑ j : Fin 2,
      if i ≠ j then corr C i j ^ 2 else 0) / (2 : ℝ)
      = corr C 0 1 ^ 2 := by
  have h := offDiagSqSum_two C hsym
  unfold offDiagSqSum at h
  rw [h]
  ring

end

end CorrelationSpectral
