import Mathlib
import LeanMath.Encoder.FrozenTokenAnchor

/-! # C7：居中冻结锚几何保持

对应 `math/dev.md` §2.2.16 C7。对有限位置集合 `s` 和坐标 `Fin d`，
`center s x i j = x i j - mean_s(x·j)`，`loss` 是 `(d*|s|)⁻¹ Σ δ²`。

已证明：居中求和为零、平移不变、空集合/常数/单 token 边界、损失非负与
零集、零集处能量相等、能量恒等式与上下界、反向三角不等式、一般方向导数
与单坐标偏导、常数在线序列在锚能量为正时严格下降、锚恒定时的常数零集，
以及多序列 token 加权的全局归一化恒等式。

未证明：真实锚质量、编码器参数 Jacobian/梯度不抵消、Adam 更新、DDP
自动全局 token 加权、训练稳定、跨模态语义对齐或实验收益。
-/

namespace CenteredFrozenAnchor

open Finset BigOperators
open FrozenTokenAnchor (quadratic_hasDerivAt)

noncomputable section

def mean {n d : ℕ} (s : Finset (Fin n)) (x : Fin n → Fin d → ℝ) (j : Fin d) : ℝ :=
  (∑ i ∈ s, x i j) / s.card

def center {n d : ℕ} (s : Finset (Fin n)) (x : Fin n → Fin d → ℝ)
    (i : Fin n) (j : Fin d) : ℝ :=
  x i j - mean s x j

def delta {n d : ℕ} (s : Finset (Fin n)) (z a : Fin n → Fin d → ℝ)
    (i : Fin n) (j : Fin d) : ℝ :=
  center s z i j - center s a i j

def rawEnergy {n d : ℕ} (s : Finset (Fin n)) (x : Fin n → Fin d → ℝ) : ℝ :=
  ∑ i ∈ s, ∑ j, center s x i j ^ 2

def energy {n d : ℕ} (s : Finset (Fin n)) (x : Fin n → Fin d → ℝ) : ℝ :=
  rawEnergy s x / ((d : ℝ) * s.card)

def rawLoss {n d : ℕ} (s : Finset (Fin n))
    (z a : Fin n → Fin d → ℝ) : ℝ :=
  ∑ i ∈ s, ∑ j, delta s z a i j ^ 2

def loss {n d : ℕ} (s : Finset (Fin n))
    (z a : Fin n → Fin d → ℝ) : ℝ :=
  rawLoss s z a / ((d : ℝ) * s.card)

def cross {n d : ℕ} (s : Finset (Fin n))
    (z a : Fin n → Fin d → ℝ) : ℝ :=
  ∑ i ∈ s, ∑ j, center s z i j * center s a i j

theorem card_real_ne_zero {n : ℕ} {s : Finset (Fin n)} (hs : s.Nonempty) :
    (s.card : ℝ) ≠ 0 := by
  exact_mod_cast Finset.card_ne_zero.mpr hs

theorem denom_pos {n d : ℕ} {s : Finset (Fin n)} (hd : 0 < d) (hs : s.Nonempty) :
    0 < (d : ℝ) * s.card := by
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  exact mul_pos hd' (by exact_mod_cast Finset.card_pos.mpr hs)

/-- 任意有限索引集合上的 ℓ2 三角不等式；C7 的双下标求和通过 product finset 实例化。 -/
theorem sqrt_sum_sq_add_le {ι : Type*} (s : Finset ι) (u v : ι → ℝ) :
    Real.sqrt (∑ i ∈ s, (u i + v i) ^ 2) ≤
      Real.sqrt (∑ i ∈ s, u i ^ 2) + Real.sqrt (∑ i ∈ s, v i ^ 2) := by
  set SU := ∑ i ∈ s, u i ^ 2 with hSU
  set SV := ∑ i ∈ s, v i ^ 2 with hSV
  set Sab := ∑ i ∈ s, u i * v i with hSab
  have hSU0 : 0 ≤ SU := by
    dsimp only [SU]; exact Finset.sum_nonneg (fun i _ => sq_nonneg (u i))
  have hSV0 : 0 ≤ SV := by
    dsimp only [SV]; exact Finset.sum_nonneg (fun i _ => sq_nonneg (v i))
  have hcs : Sab ^ 2 ≤ SU * SV := by
    dsimp only [Sab, SU, SV]
    exact sum_mul_sq_le_sq_mul_sq s u v
  have h1 : Sab ≤ Real.sqrt SU * Real.sqrt SV := by
    have h : Sab ≤ Real.sqrt (Sab ^ 2) := by
      rw [Real.sqrt_sq_eq_abs]; exact le_abs_self Sab
    have h2 : Real.sqrt (Sab ^ 2) ≤ Real.sqrt (SU * SV) := Real.sqrt_le_sqrt hcs
    have h3 : Real.sqrt (SU * SV) = Real.sqrt SU * Real.sqrt SV := by
      rw [Real.sqrt_mul]; linarith
    linarith
  have hsum : ∑ i ∈ s, (u i + v i) ^ 2 = SU + 2 * Sab + SV := by
    dsimp only [SU, SV, Sab]
    calc
      _ = ∑ i ∈ s, (u i ^ 2 + 2 * (u i * v i) + v i ^ 2) := by
        apply Finset.sum_congr rfl
        intro i _
        ring
      _ = _ := by
        rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
        simp only [Finset.mul_sum]
  rw [hsum]
  have h4 : SU + 2 * Sab + SV ≤ (Real.sqrt SU + Real.sqrt SV) ^ 2 := by
    have hsq : (Real.sqrt SU + Real.sqrt SV) ^ 2
        = SU + 2 * (Real.sqrt SU * Real.sqrt SV) + SV := by
      have hSU2 : Real.sqrt SU ^ 2 = SU := Real.sq_sqrt hSU0
      have hSV2 : Real.sqrt SV ^ 2 = SV := Real.sq_sqrt hSV0
      nlinarith
    rw [hsq]
    linarith
  have h5 : 0 ≤ Real.sqrt SU + Real.sqrt SV := by positivity
  have h6 : Real.sqrt ((Real.sqrt SU + Real.sqrt SV) ^ 2)
      = Real.sqrt SU + Real.sqrt SV := by
    rw [Real.sqrt_sq h5]
  simpa [h6] using Real.sqrt_le_sqrt h4

theorem sum_pair_eq {n d : ℕ} (s : Finset (Fin n)) (f : Fin n → Fin d → ℝ) :
    ∑ p ∈ s ×ˢ (Finset.univ : Finset (Fin d)), f p.1 p.2
      = ∑ i ∈ s, ∑ j, f i j := by
  rw [Finset.sum_product]

theorem rawEnergy_eq_product_sum {n d : ℕ} (s : Finset (Fin n))
    (x : Fin n → Fin d → ℝ) :
    rawEnergy s x = ∑ q ∈ s ×ˢ (Finset.univ : Finset (Fin d)),
      center s x q.1 q.2 ^ 2 := by
  unfold rawEnergy
  exact (sum_pair_eq s (fun i j => center s x i j ^ 2)).symm

theorem rawLoss_eq_product_sum {n d : ℕ} (s : Finset (Fin n))
    (z a : Fin n → Fin d → ℝ) :
    rawLoss s z a = ∑ q ∈ s ×ˢ (Finset.univ : Finset (Fin d)),
      (center s z q.1 q.2 - center s a q.1 q.2) ^ 2 := by
  unfold rawLoss delta
  exact (sum_pair_eq s (fun i j =>
    (center s z i j - center s a i j) ^ 2)).symm

theorem rawLoss_symm {n d : ℕ} (s : Finset (Fin n))
    (z a : Fin n → Fin d → ℝ) : rawLoss s z a = rawLoss s a z := by
  unfold rawLoss delta
  apply Finset.sum_congr rfl
  intro i hi
  apply Finset.sum_congr rfl
  intro j hj
  ring

theorem loss_empty {n d : ℕ} (z a : Fin n → Fin d → ℝ) :
    loss (∅ : Finset (Fin n)) z a = 0 := by
  simp [loss, rawLoss]

theorem sum_center {n d : ℕ} (s : Finset (Fin n))
    (x : Fin n → Fin d → ℝ) (j : Fin d) (hs : s.Nonempty) :
    ∑ i ∈ s, center s x i j = 0 := by
  unfold center mean
  rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
  field_simp [card_real_ne_zero hs]
  ring

theorem center_const {n d : ℕ} (s : Finset (Fin n)) (c : Fin d → ℝ)
    (i : Fin n) (j : Fin d) (hs : s.Nonempty) :
    center s (fun _ l => c l) i j = 0 := by
  unfold center mean
  rw [Finset.sum_const, nsmul_eq_mul]
  field_simp [card_real_ne_zero hs]
  ring

theorem center_translation {n d : ℕ} (s : Finset (Fin n))
    (x : Fin n → Fin d → ℝ) (c : Fin d → ℝ)
    (i : Fin n) (j : Fin d) (hs : s.Nonempty) :
    center s (fun k l => x k l + c j) i j = center s x i j := by
  unfold center mean
  simp only
  rw [Finset.sum_add_distrib]
  have hc : (∑ k ∈ s, c j) = (s.card : ℝ) * c j := by
    rw [Finset.sum_const, nsmul_eq_mul]
  rw [hc]
  field_simp [card_real_ne_zero hs]
  ring

theorem center_card_one_at {n d : ℕ} (s : Finset (Fin n))
    (x : Fin n → Fin d → ℝ) (i : Fin n) (j : Fin d)
    (hi : i ∈ s) (hcard : s.card = 1) : center s x i j = 0 := by
  have hs : s.Nonempty := ⟨i, hi⟩
  have hmean : mean s x j = x i j := by
    unfold mean
    have hsingle : ∑ k ∈ s, x k j = x i j := by
      rw [Finset.sum_eq_single i]
      · intro k hks hki
        have hki' : k = i := Finset.card_le_one.mp
          (show s.card ≤ 1 by omega) k hks i hi
        exact (hki hki').elim
      · intro h; exact (h hi).elim
    rw [hsingle, hcard]
    norm_num
  unfold center
  rw [hmean]
  ring

theorem loss_card_one {n d : ℕ} (s : Finset (Fin n))
    (z a : Fin n → Fin d → ℝ) (hcard : s.card = 1) : loss s z a = 0 := by
  have hsum : rawLoss s z a = 0 := by
    rcases Finset.card_eq_one.mp hcard with ⟨i0, rfl⟩
    have hz : ∀ j, center ({i0} : Finset (Fin n)) z i0 j = 0 := fun j =>
      center_card_one_at {i0} z i0 j (Finset.mem_singleton_self i0) rfl
    have ha : ∀ j, center ({i0} : Finset (Fin n)) a i0 j = 0 := fun j =>
      center_card_one_at {i0} a i0 j (Finset.mem_singleton_self i0) rfl
    unfold rawLoss delta
    rw [Finset.sum_eq_zero]
    intro i hi
    have hi0 : i = i0 := Finset.mem_singleton.mp hi
    subst i
    rw [Finset.sum_eq_zero]
    intro j hj
    rw [hz j, ha j]
    norm_num
  unfold loss
  rw [hsum]
  simp

theorem rawEnergy_nonneg {n d : ℕ} (s : Finset (Fin n))
    (x : Fin n → Fin d → ℝ) : 0 ≤ rawEnergy s x := by
  unfold rawEnergy
  exact Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => sq_nonneg _))

theorem energy_nonneg {n d : ℕ} (s : Finset (Fin n))
    (x : Fin n → Fin d → ℝ) : 0 ≤ energy s x := by
  unfold energy
  by_cases hd : 0 < d
  · by_cases hs : s.Nonempty
    · exact div_nonneg (rawEnergy_nonneg s x) (le_of_lt (denom_pos hd hs))
    · have hempty : s = ∅ := Finset.not_nonempty_iff_eq_empty.mp hs
      subst s
      simp [rawEnergy]
  · have hd0 : d = 0 := by omega
    subst d
    simp

theorem loss_nonneg {n d : ℕ} (s : Finset (Fin n))
    (z a : Fin n → Fin d → ℝ) : 0 ≤ loss s z a := by
  unfold loss rawLoss
  apply div_nonneg
  · exact Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => sq_nonneg _))
  · exact mul_nonneg (Nat.cast_nonneg d) (Nat.cast_nonneg s.card)

theorem rawLoss_eq_zero_iff {n d : ℕ} (s : Finset (Fin n))
    (z a : Fin n → Fin d → ℝ) :
    rawLoss s z a = 0 ↔ ∀ i ∈ s, ∀ j, center s z i j = center s a i j := by
  constructor
  · intro h i hi j
    have hnonneg : ∀ k ∈ s, 0 ≤ ∑ j, delta s z a k j ^ 2 := fun k _ =>
      Finset.sum_nonneg (fun j _ => sq_nonneg _)
    have hi_zero := (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp h i hi
    have hj := (Finset.sum_eq_zero_iff_of_nonneg
      (fun j _ => sq_nonneg (delta s z a i j))).mp hi_zero j (Finset.mem_univ j)
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp hj)
  · intro h
    unfold rawLoss
    apply Finset.sum_eq_zero
    intro i hi
    apply Finset.sum_eq_zero
    intro j _
    rw [show delta s z a i j = 0 by unfold delta; rw [h i hi j]; ring]
    norm_num

theorem loss_eq_zero_iff {n d : ℕ} (s : Finset (Fin n))
    (z a : Fin n → Fin d → ℝ) (hd : 0 < d) (hs : s.Nonempty) :
    loss s z a = 0 ↔ ∀ i ∈ s, ∀ j, center s z i j = center s a i j := by
  have hden : (d : ℝ) * s.card ≠ 0 := ne_of_gt (denom_pos hd hs)
  unfold loss
  rw [div_eq_zero_iff]
  constructor
  · rintro (h | h)
    · exact (rawLoss_eq_zero_iff s z a).mp h
    · exact False.elim (hden h)
  · intro h
    exact Or.inl ((rawLoss_eq_zero_iff s z a).mpr h)

theorem energy_eq_of_loss_zero {n d : ℕ} (s : Finset (Fin n))
    (z a : Fin n → Fin d → ℝ) (hd : 0 < d) (hs : s.Nonempty)
    (h : loss s z a = 0) : energy s z = energy s a := by
  have hc := (loss_eq_zero_iff s z a hd hs).mp h
  unfold energy rawEnergy
  congr 1
  apply Finset.sum_congr rfl
  intro i hi
  apply Finset.sum_congr rfl
  intro j _
  rw [hc i hi j]

theorem rawLoss_eq_expansion {n d : ℕ} (s : Finset (Fin n))
    (z a : Fin n → Fin d → ℝ) :
    rawLoss s z a = rawEnergy s z + rawEnergy s a - 2 * cross s z a := by
  unfold rawLoss rawEnergy cross delta
  simp_rw [sub_sq]
  have hsum : ∑ i ∈ s, ∑ j,
      (center s z i j ^ 2 - 2 * center s z i j * center s a i j + center s a i j ^ 2)
      = (∑ i ∈ s, ∑ j, center s z i j ^ 2)
        + (∑ i ∈ s, ∑ j, center s a i j ^ 2)
        - 2 * ∑ i ∈ s, ∑ j, center s z i j * center s a i j := by
    calc
      _ = ∑ i ∈ s, (∑ j, center s z i j ^ 2
            - ∑ j, 2 * center s z i j * center s a i j
            + ∑ j, center s a i j ^ 2) := by
          apply Finset.sum_congr rfl
          intro i _
          rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
      _ = _ := by
          rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
          simp only [Finset.mul_sum]
          ring
  exact hsum

theorem loss_eq_energy_add_energy_sub_cross {n d : ℕ} (s : Finset (Fin n))
    (z a : Fin n → Fin d → ℝ) (hd : 0 < d) (hs : s.Nonempty) :
    loss s z a = energy s z + energy s a
      - 2 * cross s z a / ((d : ℝ) * s.card) := by
  unfold loss energy
  rw [rawLoss_eq_expansion]
  field_simp [ne_of_gt (denom_pos hd hs)]

theorem loss_upper_bound {n d : ℕ} (s : Finset (Fin n))
    (z a : Fin n → Fin d → ℝ) (hd : 0 < d) (hs : s.Nonempty) :
    loss s z a ≤ 2 * (energy s z + energy s a) := by
  have hcross : -2 * cross s z a ≤ rawEnergy s z + rawEnergy s a := by
    have hneg : -2 * cross s z a
        = ∑ i ∈ s, ∑ j, -(2 * (center s z i j * center s a i j)) := by
      unfold cross
      simp only [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      ring
    rw [hneg]
    have hpoint : ∀ i ∈ s, ∀ j,
        -(2 * (center s z i j * center s a i j))
          ≤ center s z i j ^ 2 + center s a i j ^ 2 := by
      intro i hi j
      nlinarith [sq_nonneg (center s z i j + center s a i j)]
    calc
      ∑ i ∈ s, ∑ j, -(2 * (center s z i j * center s a i j))
          ≤ ∑ i ∈ s, ∑ j,
              (center s z i j ^ 2 + center s a i j ^ 2) := by
        apply Finset.sum_le_sum
        intro i hi
        apply Finset.sum_le_sum
        intro j hj
        exact hpoint i hi j
      _ = rawEnergy s z + rawEnergy s a := by
        unfold rawEnergy
        simp only [Finset.sum_add_distrib]
  have hraw : rawLoss s z a ≤ 2 * (rawEnergy s z + rawEnergy s a) := by
    rw [rawLoss_eq_expansion]
    linarith
  have hden : 0 < (d : ℝ) * s.card := denom_pos hd hs
  unfold loss energy
  calc
    rawLoss s z a / ((d : ℝ) * s.card)
        ≤ (2 * (rawEnergy s z + rawEnergy s a)) / ((d : ℝ) * s.card) :=
      div_le_div_of_nonneg_right hraw (le_of_lt hden)
    _ = 2 * (rawEnergy s z / ((d : ℝ) * s.card)
          + rawEnergy s a / ((d : ℝ) * s.card)) := by
      rw [mul_add, add_div]
      ring

/-- 归一化后的反向三角不等式：`sqrt(L) ≥ |sqrt(Ez)-sqrt(Ea)|`。 -/
theorem loss_sqrt_ge_abs_sqrt_energy_sub {n d : ℕ} (s : Finset (Fin n))
    (z a : Fin n → Fin d → ℝ) (hd : 0 < d) (hs : s.Nonempty) :
    |Real.sqrt (energy s z) - Real.sqrt (energy s a)| ≤ Real.sqrt (loss s z a) := by
  let p : Finset (Fin n × Fin d) := s ×ˢ (Finset.univ : Finset (Fin d))
  have hp : p = s ×ˢ (Finset.univ : Finset (Fin d)) := rfl
  have hEz : ∑ q ∈ p, center s z q.1 q.2 ^ 2 = rawEnergy s z := by
    rw [hp]; exact (rawEnergy_eq_product_sum s z).symm
  have hEa : ∑ q ∈ p, center s a q.1 q.2 ^ 2 = rawEnergy s a := by
    rw [hp]; exact (rawEnergy_eq_product_sum s a).symm
  have hLza : ∑ q ∈ p, (center s z q.1 q.2 - center s a q.1 q.2) ^ 2
      = rawLoss s z a := by
    rw [hp]; exact (rawLoss_eq_product_sum s z a).symm
  have hLaz : ∑ q ∈ p, (center s a q.1 q.2 - center s z q.1 q.2) ^ 2
      = rawLoss s z a := by
    rw [hp, rawLoss_symm s z a]
    exact (rawLoss_eq_product_sum s a z).symm
  have hz_le : Real.sqrt (rawEnergy s z) - Real.sqrt (rawEnergy s a)
      ≤ Real.sqrt (rawLoss s z a) := by
    have h1 := sqrt_sum_sq_add_le p
      (fun q => center s z q.1 q.2 - center s a q.1 q.2)
      (fun q => center s a q.1 q.2)
    have hraw1 : ∑ q ∈ p,
        ((center s z q.1 q.2 - center s a q.1 q.2) + center s a q.1 q.2) ^ 2
        = ∑ q ∈ p, center s z q.1 q.2 ^ 2 := by
      simp only [sub_add_cancel]
    rw [hraw1, hLza, hEa, hEz] at h1
    linarith
  have ha_le : Real.sqrt (rawEnergy s a) - Real.sqrt (rawEnergy s z)
      ≤ Real.sqrt (rawLoss s z a) := by
    have h1 := sqrt_sum_sq_add_le p
      (fun q => center s a q.1 q.2 - center s z q.1 q.2)
      (fun q => center s z q.1 q.2)
    have hraw1 : ∑ q ∈ p,
        ((center s a q.1 q.2 - center s z q.1 q.2) + center s z q.1 q.2) ^ 2
        = ∑ q ∈ p, center s a q.1 q.2 ^ 2 := by
      simp only [sub_add_cancel]
    rw [hraw1, hLaz, hEz, hEa] at h1
    linarith
  have habs : |Real.sqrt (rawEnergy s z) - Real.sqrt (rawEnergy s a)|
      ≤ Real.sqrt (rawLoss s z a) := by
    rw [abs_le]
    constructor <;> linarith
  have hden : 0 < (d : ℝ) * s.card := denom_pos hd hs
  have hsqrt_div : ∀ x : ℝ, 0 ≤ x →
      Real.sqrt (x / ((d : ℝ) * s.card))
        = Real.sqrt x / Real.sqrt ((d : ℝ) * s.card) := by
    intro x hx
    rw [Real.sqrt_div (by positivity)]
  have hLoss_nonneg_raw : 0 ≤ rawLoss s z a := by
    rw [rawLoss_eq_product_sum]
    exact Finset.sum_nonneg (fun q _ => sq_nonneg _)
  rw [show energy s z = rawEnergy s z / ((d : ℝ) * s.card) from rfl,
      show energy s a = rawEnergy s a / ((d : ℝ) * s.card) from rfl,
      show loss s z a = rawLoss s z a / ((d : ℝ) * s.card) from rfl,
      hsqrt_div _ (rawEnergy_nonneg s z), hsqrt_div _ (rawEnergy_nonneg s a),
      hsqrt_div _ hLoss_nonneg_raw]
  rw [div_sub_div_same, abs_div]
  have hden_sqrt_nonneg : 0 ≤ Real.sqrt ((d : ℝ) * s.card) :=
    le_of_lt (Real.sqrt_pos.mpr hden)
  rw [abs_of_nonneg hden_sqrt_nonneg]
  exact div_le_div_of_nonneg_right habs hden_sqrt_nonneg

theorem loss_eq_energy_z_of_centered_anchor_zero {n d : ℕ}
    (s : Finset (Fin n)) (z a : Fin n → Fin d → ℝ)
    (ha : ∀ i ∈ s, ∀ j, center s a i j = 0) : loss s z a = energy s z := by
  unfold loss energy rawLoss rawEnergy delta
  have hraw : ∑ i ∈ s, ∑ j, (center s z i j - center s a i j) ^ 2
      = ∑ i ∈ s, ∑ j, center s z i j ^ 2 := by
    apply Finset.sum_congr rfl
    intro i hi
    apply Finset.sum_congr rfl
    intro j _
    rw [ha i hi j]
    ring
  rw [hraw]

/-- 锚在 `s` 内恒定时，C7 的零损失恰好是在线表示在该集合内恒定。 -/
theorem loss_zero_iff_constant_of_centered_anchor_zero {n d : ℕ}
    (s : Finset (Fin n)) (z a : Fin n → Fin d → ℝ)
    (hd : 0 < d) (hs : s.Nonempty)
    (ha : ∀ i ∈ s, ∀ j, center s a i j = 0) :
    loss s z a = 0 ↔ ∀ i ∈ s, ∀ k ∈ s, ∀ j, z i j = z k j := by
  rw [loss_eq_zero_iff s z a hd hs]
  constructor
  · intro h i hi k hk j
    have hzi : center s z i j = 0 := by
      have hz := h i hi j
      rw [ha i hi j] at hz
      linarith
    have hzk : center s z k j = 0 := by
      have hz := h k hk j
      rw [ha k hk j] at hz
      linarith
    unfold center mean at hzi hzk
    linarith
  · intro h i hi j
    have hmean : mean s z j = z i j := by
      unfold mean
      have hsum : ∑ k ∈ s, z k j = (s.card : ℝ) * z i j := by
        calc
          _ = ∑ k ∈ s, z i j := by
            apply Finset.sum_congr rfl
            intro k hk
            exact h k hk i hi j
          _ = (s.card : ℝ) * z i j := by
            rw [Finset.sum_const, nsmul_eq_mul]
      rw [hsum]
      field_simp [card_real_ne_zero hs]
    have ha0 : a i j - mean s a j = 0 := ha i hi j
    unfold center
    rw [hmean]
    linarith

/-- 多序列总损失的 token 加权形式：`Σ_g N_g L_g / Σ_g N_g`。
`groups` 只作为有限索引类型，`members g` 是第 g 个序列的有效位置集合。 -/
theorem multi_loss_token_weighted {G n d : ℕ} (groups : Finset (Fin G))
    (members : Fin G → Finset (Fin n)) (z a : Fin G → Fin n → Fin d → ℝ) :
    (∑ g ∈ groups, ((members g).card : ℝ) * loss (members g) (z g) (a g))
        / (∑ g ∈ groups, ((members g).card : ℝ))
      = (∑ g ∈ groups, rawLoss (members g) (z g) (a g))
        / ((d : ℝ) * ∑ g ∈ groups, ((members g).card : ℝ)) := by
  have hterm : ∀ g ∈ groups,
      ((members g).card : ℝ) * loss (members g) (z g) (a g)
        = rawLoss (members g) (z g) (a g) / (d : ℝ) := by
    intro g hg
    by_cases hd : d = 0
    · subst d
      simp [loss, rawLoss]
    · have hd' : (d : ℝ) ≠ 0 := by exact_mod_cast hd
      by_cases hN : ((members g).card : ℝ) = 0
      · have hcard : (members g).card = 0 := by exact_mod_cast hN
        have hempty : members g = ∅ := Finset.card_eq_zero.mp hcard
        have hloss : loss (members g) (z g) (a g) = 0 := by
          rw [hempty]
          exact loss_empty (z g) (a g)
        have hraw : rawLoss (members g) (z g) (a g) = 0 := by
          rw [hempty]
          simp [rawLoss]
        rw [hN, hloss, hraw]
        simp
      · unfold loss
        field_simp [hd', hN]
  calc
    _ = (∑ g ∈ groups, rawLoss (members g) (z g) (a g) / (d : ℝ))
          / (∑ g ∈ groups, ((members g).card : ℝ)) := by
      congr 1
      apply Finset.sum_congr rfl
      intro g hg
      exact hterm g hg
    _ = ((∑ g ∈ groups, rawLoss (members g) (z g) (a g)) / (d : ℝ))
          / (∑ g ∈ groups, ((members g).card : ℝ)) := by
      rw [← Finset.sum_div]
    _ = _ := by
      rw [div_div]

theorem center_path {n d : ℕ} (s : Finset (Fin n))
    (z v : Fin n → Fin d → ℝ) (t : ℝ) (i : Fin n) (j : Fin d)
    (hs : s.Nonempty) :
    center s (fun k l => z k l + t * v k l) i j
      = center s z i j + t * center s v i j := by
  unfold center mean
  rw [Finset.sum_add_distrib]
  have hv : ∑ k ∈ s, t * v k j = t * ∑ k ∈ s, v k j := by
    rw [Finset.mul_sum]
  rw [hv]
  field_simp [card_real_ne_zero hs]
  ring

/-- 原始平方和的方向导数，暂不除以 `d*N`。 -/
theorem rawLoss_hasDerivAt {n d : ℕ} (s : Finset (Fin n))
    (z a v : Fin n → Fin d → ℝ) (hs : s.Nonempty) :
    HasDerivAt (fun t : ℝ => rawLoss s (fun i j => z i j + t * v i j) a)
      (2 * ∑ i ∈ s, ∑ j, delta s z a i j * center s v i j) 0 := by
  have hpath : ∀ t i j, delta s (fun k l => z k l + t * v k l) a i j
      = delta s z a i j + t * center s v i j := by
    intro t i j
    unfold delta
    rw [center_path s z v t i j hs]
    ring
  have h := HasDerivAt.sum (u := s) (fun i _ =>
    HasDerivAt.sum (u := (Finset.univ : Finset (Fin d))) (fun j _ => by
      have hq := quadratic_hasDerivAt (delta s z a i j) 0 (center s v i j)
      simpa using hq))
  convert h using 1
  · funext t
    simp only [Finset.sum_apply]
    unfold rawLoss
    apply Finset.sum_congr rfl
    intro i hi
    apply Finset.sum_congr rfl
    intro j _
    rw [hpath t i j]
    ring
  · simp only [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    ring

theorem sum_delta_mul_center_eq_mul_v {n d : ℕ} (s : Finset (Fin n))
    (z a v : Fin n → Fin d → ℝ) (hs : s.Nonempty) (j : Fin d) :
    ∑ i ∈ s, delta s z a i j * center s v i j
      = ∑ i ∈ s, delta s z a i j * v i j := by
  have hsum_delta : ∑ i ∈ s, delta s z a i j = 0 := by
    unfold delta
    rw [Finset.sum_sub_distrib, sum_center s z j hs, sum_center s a j hs]
    ring
  have hmean : ∑ i ∈ s, delta s z a i j * center s v i j
      = ∑ i ∈ s, delta s z a i j * v i j
        - mean s v j * ∑ i ∈ s, delta s z a i j := by
    calc
      _ = ∑ i ∈ s, (delta s z a i j * v i j
            - delta s z a i j * mean s v j) := by
          apply Finset.sum_congr rfl
          intro i _
          unfold center
          ring
      _ = _ := by
          rw [Finset.sum_sub_distrib]
          congr 1
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro i _
          ring
  rw [hmean, hsum_delta]
  ring

theorem loss_hasDerivAt {n d : ℕ} (s : Finset (Fin n))
    (z a v : Fin n → Fin d → ℝ) (hd : 0 < d) (hs : s.Nonempty) :
    HasDerivAt (fun t : ℝ => loss s (fun i j => z i j + t * v i j) a)
      (2 * (∑ i ∈ s, ∑ j, delta s z a i j * v i j) / ((d : ℝ) * s.card)) 0 := by
  have hraw := rawLoss_hasDerivAt s z a v hs
  have hden : (d : ℝ) * s.card ≠ 0 := ne_of_gt (denom_pos hd hs)
  have hscaled := hraw.const_mul (((d : ℝ) * s.card)⁻¹)
  convert hscaled using 1
  · funext t
    unfold loss
    ring
  · -- Replace the centered tangent by the original tangent using ∑ᵢδᵢⱼ=0.
    have hsum' : ∑ i ∈ s, ∑ j, delta s z a i j * center s v i j
        = ∑ i ∈ s, ∑ j, delta s z a i j * v i j := by
      rw [Finset.sum_comm (s := s) (t := (Finset.univ : Finset (Fin d))),
          Finset.sum_comm (s := s) (t := (Finset.univ : Finset (Fin d)))]
      apply Finset.sum_congr rfl
      intro j _
      exact sum_delta_mul_center_eq_mul_v s z a v hs j
    rw [hsum']
    rw [div_eq_inv_mul]

/-- 只改变一个在线坐标时的偏导路径；`i0 ∈ s` 保证该坐标属于有效集合。 -/
theorem loss_coord_hasDerivAt {n d : ℕ} (s : Finset (Fin n))
    (z a : Fin n → Fin d → ℝ) (i0 : Fin n) (j0 : Fin d)
    (hi0 : i0 ∈ s) (hd : 0 < d) (hs : s.Nonempty) :
    HasDerivAt (fun t : ℝ => loss s
      (fun i j => z i j + t * (if i = i0 ∧ j = j0 then 1 else 0)) a)
      (2 * delta s z a i0 j0 / ((d : ℝ) * s.card)) 0 := by
  let v : Fin n → Fin d → ℝ := fun i j => if i = i0 ∧ j = j0 then 1 else 0
  have h := loss_hasDerivAt s z a v hd hs
  have hsum : ∑ i ∈ s, ∑ j, delta s z a i j * v i j = delta s z a i0 j0 := by
    rw [Finset.sum_eq_single i0]
    · rw [Finset.sum_eq_single j0]
      · simp [v]
      · intro j hj hj0
        simp [v, hj0]
      · intro hnot
        exact (hnot (Finset.mem_univ j0)).elim
    · intro i hi hi0
      apply Finset.sum_eq_zero
      intro j hj
      simp [v, hi0]
    · intro hnot
      exact (hnot hi0).elim
  convert h using 1
  rw [hsum]

/-- 在线序列初始为常数 `c`，切向量取锚的居中几何：
导数为 `-2*energy a`；锚有正内部能量时严格为负。 -/
theorem constant_online_anchor_tangent_deriv {n d : ℕ}
    (s : Finset (Fin n)) (c : Fin d → ℝ) (a : Fin n → Fin d → ℝ)
    (hd : 0 < d) (hs : s.Nonempty) :
    deriv (fun t : ℝ => loss s
      (fun i j => c j + t * center s a i j) a) 0 = -2 * energy s a := by
  let z : Fin n → Fin d → ℝ := fun i j => c j
  have hdloss := loss_hasDerivAt s z a (fun i j => center s a i j) hd hs
  have hzpath : (fun t : ℝ => loss s
      (fun i j => c j + t * center s a i j) a)
      = (fun t => loss s (fun i j => z i j + t * center s a i j) a) := rfl
  rw [hzpath, hdloss.deriv]
  have hzc : ∀ i j, center s z i j = 0 := fun i j => center_const s c i j hs
  have hdelta : ∀ i j, delta s z a i j = -center s a i j := by
    intro i j
    unfold delta
    rw [hzc i j]
    ring
  have hsum : ∑ i ∈ s, ∑ j, delta s z a i j * center s a i j
      = -rawEnergy s a := by
    calc
      _ = ∑ i ∈ s, ∑ j, -(center s a i j ^ 2) := by
        apply Finset.sum_congr rfl
        intro i hi
        apply Finset.sum_congr rfl
        intro j _
        rw [hdelta i j]
        ring
      _ = -rawEnergy s a := by
        unfold rawEnergy
        simp only [Finset.sum_neg_distrib]
  rw [hsum]
  unfold energy
  have hden : (d : ℝ) * s.card ≠ 0 := ne_of_gt (denom_pos hd hs)
  field_simp [hden]

theorem constant_online_neg_of_anchor_energy {n d : ℕ}
    (s : Finset (Fin n)) (c : Fin d → ℝ) (a : Fin n → Fin d → ℝ)
    (hd : 0 < d) (hs : s.Nonempty) (hE : 0 < energy s a) :
    deriv (fun t : ℝ => loss s
      (fun i j => c j + t * center s a i j) a) 0 < 0 := by
  rw [constant_online_anchor_tangent_deriv s c a hd hs]
  linarith

end

end CenteredFrozenAnchor
