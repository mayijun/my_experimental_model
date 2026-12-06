import Mathlib
import LeanMath.AntiCollapse.ReadoutCollapse.EscapeLossFeasibility

/-! # 迹归一化谱势：相对能量集中的有限维边界

对应 `math/dev.md` §2.2.11.4（新增候选）。对非负谱 `λ : Fin d → ℝ`、
`T=Σλ>0`，定义

`L_tn = (d Σλ_i² - T²) / ((d-1) T²)`.

它是 `Σ p_i²` 在 `p_i=λ_i/T` 上的仿射变换。这里只证明有限实数代数：
尺度不变、`0≤L≤1`、均匀谱零点、秩 1 为 1 以及 `d=2` 闭式。
不证明一般矩阵特征值转换、任意秩的零集逆命题、编码器参数梯度、
训练稳定性、语义对齐或收益。`T=0` 时本式无定义，实现必须旁路。
-/

namespace TraceNormalizedSpectral

open Finset BigOperators

noncomputable section

/-- 归一化谱 `p_i=λ_i/T`。 -/
def normalizedSpectrum {d : ℕ} (lam : Fin d → ℝ) (T : ℝ) (i : Fin d) : ℝ :=
  lam i / T

/-- 迹归一化谱势；调用前提为 `d>1,T>0`。 -/
def loss {d : ℕ} (lam : Fin d → ℝ) (T : ℝ) : ℝ :=
  ((d : ℝ) * ∑ i, lam i ^ 2 - T ^ 2) / (((d - 1 : ℕ) : ℝ) * T ^ 2)

theorem T_eq_sum {d : ℕ} (lam : Fin d → ℝ) :
    (∑ i : Fin d, lam i) = ∑ i : Fin d, lam i := rfl

/-- **TN1（尺度不变）**：`c>0` 时 `L(cλ)=L(λ)`。 -/
theorem loss_scale_invariant {d : ℕ} (lam : Fin d → ℝ) (T c : ℝ)
    (hT : T = ∑ i, lam i) (hc : 0 < c) :
    loss (fun i => c * lam i) (c * T) = loss lam T := by
  unfold loss
  have hsum : ∑ i : Fin d, (c * lam i) ^ 2 = c ^ 2 * ∑ i : Fin d, lam i ^ 2 := by
    simp_rw [mul_pow, Finset.mul_sum]
  rw [hsum]
  by_cases hTzero : T = 0
  · -- 两边分母都为 0；Lean 的除零约定使两边均为 0。
    simp [hTzero]
  · have hc2 : c ^ 2 ≠ 0 := pow_ne_zero 2 (ne_of_gt hc)
    rw [hT]
    field_simp [hc2, hTzero]

/-- `p=λ/T` 的和为 1。 -/
theorem normalized_sum_eq_one {d : ℕ} (lam : Fin d → ℝ) (T : ℝ)
    (hT : T = ∑ i, lam i) (hTpos : 0 < T) :
    ∑ i, normalizedSpectrum lam T i = 1 := by
  unfold normalizedSpectrum
  have h : ∑ i : Fin d, lam i / T = (∑ i : Fin d, lam i) / T := by
    simp [div_eq_mul_inv, Finset.sum_mul]
  rw [h, ← hT]
  exact div_self (ne_of_gt hTpos)

/-- **TN2（非负）**：非负谱、正迹、`d>1` 时 `L≥0`。 -/
theorem loss_nonneg {d : ℕ} (hd : 1 < d) (lam : Fin d → ℝ) (T : ℝ)
    (hnonneg : ∀ i, 0 ≤ lam i) (hT : T = ∑ i, lam i) (hTpos : 0 < T) :
    0 ≤ loss lam T := by
  have hd0 : d ≠ 0 := by omega
  have hpnonneg : ∀ i, 0 ≤ normalizedSpectrum lam T i := fun i =>
    div_nonneg (hnonneg i) (le_of_lt hTpos)
  have hsum := normalized_sum_eq_one lam T hT hTpos
  have hcs := EscapeLossFeasibility.ipr_lower_bound hd0
    (normalizedSpectrum lam T) hpnonneg hsum
  have hTne : T ≠ 0 := ne_of_gt hTpos
  have hsum_sq : ∑ i, (normalizedSpectrum lam T i) ^ 2
      = (∑ i, lam i ^ 2) / T ^ 2 := by
    unfold normalizedSpectrum
    simp_rw [div_pow]
    rw [Finset.sum_div]
  rw [hsum_sq] at hcs
  unfold loss
  have hdreal : (0 : ℝ) < ((d - 1 : ℕ) : ℝ) := by
    have : 0 < d - 1 := by omega
    exact_mod_cast this
  have hden : 0 < ((d - 1 : ℕ) : ℝ) * T ^ 2 :=
    mul_pos hdreal (sq_pos_of_pos hTpos)
  have hnum : 0 ≤ (d : ℝ) * ∑ i, lam i ^ 2 - T ^ 2 := by
    have hdpos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (lt_trans Nat.zero_lt_one hd)
    have hcross : T ^ 2 / (d : ℝ) ≤ ∑ i, lam i ^ 2 := by
      calc
        T ^ 2 / (d : ℝ) = T ^ 2 * (1 / (d : ℝ)) := by ring
        _ ≤ T ^ 2 * ((∑ i, lam i ^ 2) / T ^ 2) :=
          mul_le_mul_of_nonneg_left hcs (sq_nonneg T)
        _ = ∑ i, lam i ^ 2 := by field_simp [hTne]
    have := mul_le_mul_of_nonneg_left hcross (le_of_lt hdpos)
    have hdne : (d : ℝ) ≠ 0 := ne_of_gt hdpos
    have hcancel : (d : ℝ) * (T ^ 2 / (d : ℝ)) = T ^ 2 := by
      field_simp [hdne]
    rw [hcancel] at this
    linarith
  exact div_nonneg hnum (le_of_lt hden)

/-- **TN3（均匀谱零值）**：所有 `λ_i=c`、`c>0` 时 `L=0`。 -/
theorem loss_uniform_eq_zero {d : ℕ} (hd : 1 < d) (c : ℝ) (hc : 0 < c) :
    loss (fun _ : Fin d => c) ((d : ℝ) * c) = 0 := by
  unfold loss
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hdreal : (d : ℝ) ≠ 0 := by
    have : 0 < d := by omega
    exact_mod_cast (ne_of_gt this)
  have hdm1 : ((d - 1 : ℕ) : ℝ) = (d : ℝ) - 1 := by
    rw [Nat.cast_sub (by omega)]
    norm_num
  have hc2 : c ^ 2 ≠ 0 := pow_ne_zero 2 (ne_of_gt hc)
  rw [hdm1]
  field_simp [hdreal, hc2]
  ring

/-- **TN4（秩 1 上界）**：只有一个非零特征值 `T`，其余为 0 时 `L=1`。 -/
theorem loss_rank_one_eq_one {d : ℕ} (hd : 1 < d) (T : ℝ) (hT : 0 < T)
    (lam : Fin d → ℝ) (i0 : Fin d) (hi0 : lam i0 = T)
    (hzero : ∀ i, i ≠ i0 → lam i = 0) (_hsum : ∑ i, lam i = T) :
    loss lam T = 1 := by
  have hsq : ∑ i : Fin d, lam i ^ 2 = T ^ 2 := by
    rw [Finset.sum_eq_single i0]
    · rw [hi0]
    · intro i _ hi
      rw [hzero i hi]
      norm_num
    · intro h
      exact (h (Finset.mem_univ i0)).elim
  unfold loss
  rw [hsq]
  have hdreal : (d : ℝ) ≠ 0 := by
    have : 0 < d := by omega
    exact_mod_cast (ne_of_gt this)
  have hdm1 : ((d - 1 : ℕ) : ℝ) = (d : ℝ) - 1 := by
    rw [Nat.cast_sub (by omega)]
    norm_num
  have hTne : T ^ 2 ≠ 0 := pow_ne_zero 2 (ne_of_gt hT)
  rw [hdm1]
  have hd1 : (d : ℝ) - 1 ≠ 0 := by
    have : 1 < (d : ℝ) := by exact_mod_cast hd
    linarith
  field_simp [hTne, hd1]

/-- **TN5（d=2 闭式）**：`L=(λ1-λ0)²/(λ0+λ1)²`。 -/
theorem loss_two (a b : ℝ) (_hab : a + b ≠ 0) :
    loss (fun i : Fin 2 => if i = 0 then a else b) (a + b)
      = (a - b) ^ 2 / (a + b) ^ 2 := by
  unfold loss
  norm_num [Fin.sum_univ_two]
  ring

end

end TraceNormalizedSpectral
