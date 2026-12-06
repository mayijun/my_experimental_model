import Mathlib
import LeanMath.AntiCollapse.ReadoutCollapse.EscapeLossFeasibility

/-! # 最小参与比铰链：相对谱集中与可达秩的有限代数

对应 `math/dev.md` §2.2.16 C5.2。对非负谱 `λ : Fin d → ℝ`、`T=Σλ>0`、
`S=Σλ_i²`、`C=S/T²`、`PR=T²/S=1/C`，定义

`h=relu(C-1/r)`, `L_R=h²`.

这里只证明有限实数代数：Cauchy 谱界、整体正尺度不变、零集
`PR≥r`、秩 1 正值以及 `r=1` 时任意正谱零损失。未形式化 PSD 矩阵到
特征值的转换、动态 `r=min(d,n-1,r_cap)`、零迹旁路、浮点协议、矩阵/
编码器梯度、DDP、训练收敛、能量保持、语义对齐或任何实验收益。
-/

namespace MinimumParticipationRatio

open Finset BigOperators AntiCollapse

noncomputable section

def T {d : ℕ} (lam : Fin d → ℝ) : ℝ := ∑ i, lam i

def S {d : ℕ} (lam : Fin d → ℝ) : ℝ := ∑ i, lam i ^ 2

def concentration {d : ℕ} (lam : Fin d → ℝ) : ℝ :=
  S lam / T lam ^ 2

def participationRatio {d : ℕ} (lam : Fin d → ℝ) : ℝ :=
  T lam ^ 2 / S lam

def hinge {d : ℕ} (r : ℝ) (lam : Fin d → ℝ) : ℝ :=
  relu (concentration lam - 1 / r)

def loss {d : ℕ} (r : ℝ) (lam : Fin d → ℝ) : ℝ :=
  hinge r lam ^ 2

theorem S_pos_of_T_pos {d : ℕ} (lam : Fin d → ℝ) (hT : 0 < T lam) :
    0 < S lam := by
  by_contra h
  have hS : S lam ≤ 0 := le_of_not_gt h
  have hsum : ∑ i, lam i ^ 2 ≤ 0 := hS
  have hnonneg : 0 ≤ ∑ i, lam i ^ 2 :=
    Finset.sum_nonneg (fun i _ => sq_nonneg (lam i))
  have heach : ∀ i, lam i ^ 2 = 0 := by
    have hzero : ∑ i, lam i ^ 2 = 0 := le_antisymm hsum hnonneg
    have h := (Finset.sum_eq_zero_iff_of_nonneg
      (fun i _ => sq_nonneg (lam i))).mp hzero
    intro i
    exact h i (Finset.mem_univ i)
  have hlam : ∀ i, lam i = 0 := by
    intro i
    exact sq_eq_zero_iff.mp (heach i)
  have hT0 : T lam = 0 := by
    unfold T
    apply Finset.sum_eq_zero
    intro i _
    exact hlam i
  linarith

theorem T_sq_le_d_mul_S {d : ℕ} (_hd : 0 < d) (lam : Fin d → ℝ) :
    T lam ^ 2 ≤ (d : ℝ) * S lam := by
  have h := sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := lam)
  simpa [T, S] using h

theorem S_le_T_sq_of_nonneg {d : ℕ} (lam : Fin d → ℝ)
    (hnonneg : ∀ i, 0 ≤ lam i) : S lam ≤ T lam ^ 2 := by
  have h := Finset.sum_sq_le_sq_sum_of_nonneg
    (s := Finset.univ) (f := lam) (fun i _ => hnonneg i)
  simpa [T, S] using h

theorem concentration_bounds {d : ℕ} (hd : 0 < d) (lam : Fin d → ℝ)
    (hnonneg : ∀ i, 0 ≤ lam i) (hT : 0 < T lam) :
    1 / (d : ℝ) ≤ concentration lam ∧ concentration lam ≤ 1 := by
  have hTne : T lam ≠ 0 := ne_of_gt hT
  have hT2 : 0 < T lam ^ 2 := sq_pos_of_pos hT
  have hTS := T_sq_le_d_mul_S hd lam
  have hST := S_le_T_sq_of_nonneg lam hnonneg
  constructor
  · have hdpos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast hd
    have htarget : 1 / (d : ℝ) * T lam ^ 2 ≤ S lam := by
      have heq : 1 / (d : ℝ) * T lam ^ 2 = T lam ^ 2 / (d : ℝ) := by
        field_simp [ne_of_gt hdpos]
      rw [heq, div_le_iff₀ hdpos]
      nlinarith
    unfold concentration
    rw [le_div_iff₀ hT2]
    exact htarget
  · unfold concentration
    exact (div_le_one hT2).mpr hST

theorem scale_invariant {d : ℕ} (lam : Fin d → ℝ) (c : ℝ) (hc : 0 < c) :
    concentration (fun i => c * lam i) = concentration lam := by
  have hT : T (fun i => c * lam i) = c * T lam := by
    unfold T
    exact Finset.mul_sum Finset.univ lam c |>.symm
  have hS : S (fun i => c * lam i) = c ^ 2 * S lam := by
    unfold S
    simp_rw [mul_pow, Finset.mul_sum]
  unfold concentration
  rw [hT, hS]
  by_cases hzero : T lam = 0
  · simp [hzero]
  · have hc2 : c ^ 2 ≠ 0 := pow_ne_zero 2 (ne_of_gt hc)
    field_simp [hzero]

theorem loss_scale_invariant {d : ℕ} (r c : ℝ) (hc : 0 < c)
    (lam : Fin d → ℝ) : loss r (fun i => c * lam i) = loss r lam := by
  unfold loss hinge
  rw [scale_invariant lam c hc]

theorem loss_nonneg {d : ℕ} (r : ℝ) (lam : Fin d → ℝ) :
    0 ≤ loss r lam := sq_nonneg _

theorem loss_eq_zero_iff_pr_ge {d : ℕ} (r : ℝ) (hr : 0 < r)
    (lam : Fin d → ℝ) (hT : 0 < T lam) :
    loss r lam = 0 ↔ r ≤ participationRatio lam := by
  have hTne : T lam ≠ 0 := ne_of_gt hT
  have hS : 0 < S lam := S_pos_of_T_pos lam hT
  have hSne : S lam ≠ 0 := ne_of_gt hS
  have hrne : r ≠ 0 := ne_of_gt hr
  have hCle : concentration lam ≤ 1 / r ↔ r ≤ participationRatio lam := by
    have hT2 : 0 < T lam ^ 2 := sq_pos_of_pos hT
    unfold concentration participationRatio
    rw [div_le_iff₀ hT2]
    constructor
    · intro h
      have hrs : 0 < r * S lam := mul_pos hr hS
      have h' : S lam * r ≤ T lam ^ 2 := by
        calc
          S lam * r ≤ ((1 / r) * T lam ^ 2) * r := mul_le_mul_of_nonneg_right h hr.le
          _ = T lam ^ 2 := by
            field_simp [hrne]
      rw [le_div_iff₀ hS]
      nlinarith
    · intro h
      have h' : r * S lam ≤ T lam ^ 2 := (le_div_iff₀ hS).mp h
      have hgoal : S lam ≤ T lam ^ 2 / r := by
        rw [le_div_iff₀ hr]
        nlinarith
      have heq : (1 / r) * T lam ^ 2 = T lam ^ 2 / r := by
        field_simp [hrne]
      rw [heq]
      exact hgoal
  unfold loss hinge relu
  constructor
  · intro h
    have hsq : max (concentration lam - 1 / r) 0 = 0 := sq_eq_zero_iff.mp h
    have hle : concentration lam - 1 / r ≤ 0 := by
      by_contra hpos
      have hpos' : 0 < concentration lam - 1 / r := lt_of_not_ge hpos
      rw [max_eq_left (le_of_lt hpos')] at hsq
      linarith
    exact hCle.mp (by linarith)
  · intro h
    have hle := hCle.mpr h
    have hnonpos : concentration lam - 1 / r ≤ 0 := by linarith
    rw [max_eq_right hnonpos]
    norm_num

theorem rank_one_loss_pos {d : ℕ} (_hd : 1 < d) (r : ℝ) (hr : 1 < r)
    (lam : Fin d → ℝ) (i0 : Fin d) (hTpos : 0 < T lam)
    (hi0 : lam i0 = T lam) (hzero : ∀ i, i ≠ i0 → lam i = 0) :
    0 < loss r lam := by
  have hS : S lam = T lam ^ 2 := by
    unfold S
    rw [Finset.sum_eq_single i0]
    · rw [hi0]
    · intro i _ hi
      rw [hzero i hi]
      norm_num
    · intro h
      exact (h (Finset.mem_univ i0)).elim
  have hC : concentration lam = 1 := by
    unfold concentration
    rw [hS]
    exact div_self (pow_ne_zero 2 (ne_of_gt hTpos))
  have h1r : 1 / r < 1 := by
    rw [div_lt_one (by linarith)]
    linarith
  unfold loss hinge relu
  rw [hC, max_eq_left (by linarith)]
  exact sq_pos_of_pos (by linarith)

theorem r_eq_one_zero_for_nonneg_spectrum {d : ℕ}
    (lam : Fin d → ℝ) (hnonneg : ∀ i, 0 ≤ lam i) (hT : 0 < T lam) :
    loss 1 lam = 0 := by
  have hC : concentration lam ≤ 1 := by
    have h := S_le_T_sq_of_nonneg lam hnonneg
    unfold concentration
    exact (div_le_one (sq_pos_of_pos hT)).mpr h
  unfold loss hinge relu
  have hnonpos : concentration lam - 1 / 1 ≤ 0 := by
    norm_num
    linarith
  rw [max_eq_right hnonpos]
  norm_num

end

end MinimumParticipationRatio
