import Mathlib
import LeanMath.Encoder.FrozenTokenAnchor

/-! # C7：居中冻结锚几何保持

对应 `math/dev.md` §2.2.16 C7。对有限位置集合 `s` 和坐标 `Fin d`，
`center s x i j = x i j - mean_s(x·j)`，`loss` 是 `(d*|s|)⁻¹ Σ δ²`。

已证明：居中求和为零、平移不变、常数/单 token 序列居中为零、损失非负与
零集、零集处能量相等、能量恒等式、一般方向导数、常数在线序列在锚能量
为正时严格下降，以及多序列 token 加权的全局归一化恒等式。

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

theorem sum_center {n d : ℕ} (s : Finset (Fin n))
    (x : Fin n → Fin d → ℝ) (j : Fin d) (hs : s.Nonempty) :
    ∑ i ∈ s, center s x i j = 0 := by
  unfold center mean
  rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
  field_simp [card_real_ne_zero hs]
  ring

theorem center_const {n d : ℕ} (s : Finset (Fin n)) (c : Fin d → ℝ)
    (i : Fin n) (j : Fin d) (hs : s.Nonempty) :
    center s (fun k l => c l) i j = 0 := by
  unfold center mean
  rw [Finset.sum_const, nsmul_eq_mul]
  field_simp [card_real_ne_zero hs]
  ring

theorem center_translation {n d : ℕ} (s : Finset (Fin n))
    (x c : Fin n → Fin d → ℝ) (i : Fin n) (j : Fin d) (hs : s.Nonempty) :
    center s (fun k l => x k l + c l) i j = center s x i j := by
  unfold center mean
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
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
      · intro k _ hki; exact (hki rfl).elim
      · intro h; exact (h hi).elim
    rw [hsingle, hcard]
    norm_num
  unfold center
  rw [hmean]
  ring

theorem loss_card_one {n d : ℕ} (s : Finset (Fin n))
    (z a : Fin n → Fin d → ℝ) (hcard : s.card = 1) : loss s z a = 0 := by
  have hsum : rawLoss s z a = 0 := by
    rcases Finset.card_eq_one.mp hcard with ⟨i, rfl⟩
    simp only [Finset.mem_singleton]
    have hz : ∀ j, center s z i j = 0 := fun j =>
      center_card_one_at s z i j (Finset.mem_singleton_self i) rfl
    have ha : ∀ j, center s a i j = 0 := fun j =>
      center_card_one_at s a i j (Finset.mem_singleton_self i) rfl
    unfold rawLoss delta
    simp only [hz, ha, sub_zero, zero_pow (by norm_num : 2 ≠ 0),
      Finset.sum_const_zero]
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
      simp [rawEnergy, energy]
  · have hd0 : d = 0 := by omega
    subst d
    simp [energy]

theorem loss_nonneg {n d : ℕ} (s : Finset (Fin n))
    (z a : Fin n → Fin d → ℝ) : 0 ≤ loss s z a := by
  unfold loss rawLoss
  apply div_nonneg
  · exact Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => sq_nonneg _))
  · exact Nat.cast_nonneg _

theorem rawLoss_eq_zero_iff {n d : ℕ} (s : Finset (Fin n))
    (z a : Fin n → Fin d → ℝ) :
    rawLoss s z a = 0 ↔ ∀ i ∈ s, ∀ j, center s z i j = center s a i j := by
  constructor
  · intro h i hi j
    have hi_zero : ∀ i ∈ s, ∑ j, delta s z a i j ^ 2 = 0 := by
      have hnonneg : ∀ i ∈ s, 0 ≤ ∑ j, delta s z a i j ^ 2 := fun i _ =>
        Finset.sum_nonneg (fun j _ => sq_nonneg _)
      exact (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp h i hi
    have hj := (Finset.sum_eq_zero_iff_of_nonneg
      (fun j _ => sq_nonneg (delta s z a i j))).mp (hi_zero i hi) j (Finset.mem_univ j)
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
  congr 2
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
  rw [Finset.sum_sub_distrib]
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
          apply Finset.sum_congr rfl
          intro j _
          ring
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
  ring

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
  have h := HasDerivAt.sum (s := s) (fun i _ =>
    HasDerivAt.sum (s := Finset.univ) (fun j _ => by
      have hq := quadratic_hasDerivAt (delta s z a i j) 0 (center s v i j)
      have hfun : (fun t : ℝ =>
          (delta s z a i j + t * center s v i j) ^ 2)
          = (fun t => (delta s z a i j + center s v i j * t - 0) ^ 2) := by
        funext t; ring
      rw [hfun]
      simpa using hq))
  convert h using 1
  · funext t
    unfold rawLoss
    apply Finset.sum_congr rfl
    intro i hi
    apply Finset.sum_congr rfl
    intro j _
    rw [hpath t i j]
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
  rw [hmean, hsum_delta]
  ring

theorem loss_hasDerivAt {n d : ℕ} (s : Finset (Fin n))
    (z a v : Fin n → Fin d → ℝ) (hd : 0 < d) (hs : s.Nonempty) :
    HasDerivAt (fun t : ℝ => loss s (fun i j => z i j + t * v i j) a)
      (2 * ∑ i ∈ s, ∑ j, delta s z a i j * v i j / ((d : ℝ) * s.card)) 0 := by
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
      rw [Finset.sum_comm, Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro j _
      exact sum_delta_mul_center_eq_mul_v s z a v hs j
    rw [hsum']
    field_simp [hden]
    ring

/-- 在线序列初始为常数 `c`，切向量取锚的居中几何：
导数为 `-2*energy a`；锚有正内部能量时严格为负。 -/
theorem constant_online_anchor_tangent_deriv {n d : ℕ}
    (s : Finset (Fin n)) (c : Fin d → ℝ) (a : Fin n → Fin d → ℝ)
    (hd : 0 < d) (hs : s.Nonempty) :
    deriv (fun t : ℝ => loss s
      (fun i j => c j + t * center s a i j) a) 0 = -2 * energy s a := by
  let z : Fin n → Fin d → ℝ := fun i j => c j
  let v : Fin n → Fin d → ℝ := fun _ _ => 0 -- replaced below by the actual tangent
  have hv : ∀ i j, center s a i j = center s a i j := fun _ _ => rfl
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
  unfold energy rawEnergy
  have hden : (d : ℝ) * s.card ≠ 0 := ne_of_gt (denom_pos hd hs)
  calc
    2 * ∑ i ∈ s, ∑ j, delta s z a i j * center s a i j / ((d : ℝ) * s.card)
        = 2 * ∑ i ∈ s, ∑ j, -(center s a i j ^ 2) / ((d : ℝ) * s.card) := by
          congr 1
          apply Finset.sum_congr rfl
          intro i hi
          apply Finset.sum_congr rfl
          intro j _
          rw [hdelta i j]
          ring
    _ = -2 * (rawEnergy s a / ((d : ℝ) * s.card)) := by
          unfold rawEnergy
          simp only [Finset.sum_neg_distrib]
          field_simp [hden]
          ring

theorem constant_online_neg_of_anchor_energy {n d : ℕ}
    (s : Finset (Fin n)) (c : Fin d → ℝ) (a : Fin n → Fin d → ℝ)
    (hd : 0 < d) (hs : s.Nonempty) (hE : 0 < energy s a) :
    deriv (fun t : ℝ => loss s
      (fun i j => c j + t * center s a i j) a) 0 < 0 := by
  rw [constant_online_anchor_tangent_deriv s c a hd hs]
  linarith

end

end CenteredFrozenAnchor
