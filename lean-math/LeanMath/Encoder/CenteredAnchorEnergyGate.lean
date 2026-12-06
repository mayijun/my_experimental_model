import Mathlib
import LeanMath.Encoder.CenteredFrozenAnchor
import LeanMath.AntiCollapse.Spectral.MinimumParticipationRatio

/-! # C8：锚能量归一化 C7 + 绝对能量门控的序列内 PR

对应 `math/dev.md` §2.2.16 C8。这里只证明有限集合代数与一维方向导数：

* `normalizedLoss = Σ R^L / Σ R^A`，分母为冻结锚的 raw centered energy；
* 非负、零集、常数在线时为 1、一般方向导数按 `D_R / A` 缩放；
* 空/零锚能量旁路；
* detach 能量门的三段截断、`γ∈[0,1]`、低能量关闭与高能量全开；
* 门控 PR 非负，`γ=0` 时为零，`γ=1` 时退化为 PR；
* PR 的尺度不变与 `PR≥r` 零集直接复用 C5/MPR 定理。

未证明：资格阈值 `0.01` 的经验合理性、真实矩阵到谱/秩的转换、
动态 `r=min(d,r_cap,Σ min(d,N_g-1))` 的全部矩阵接口、自动微分、
编码器参数 Jacobian、DDP 全局 token 加权、Adam 更新、训练稳定或语义收益。
-/

namespace CenteredAnchorEnergyGate

open Finset BigOperators
open CenteredFrozenAnchor (center delta rawEnergy rawLoss)
open MinimumParticipationRatio (T S concentration participationRatio)

noncomputable section

section Normalized

variable {G n d : ℕ} (Q : Finset (Fin G))
  (members : Fin G → Finset (Fin n))
  (z a : Fin G → Fin n → Fin d → ℝ)

/-- `Σ_g rawLoss_g`，即 C8.1 的总平方残差 `Σ R^L`。 -/
def totalRawLoss : ℝ := ∑ g ∈ Q, rawLoss (members g) (z g) (a g)

/-- `Σ_g rawEnergy^a_g`，即 C8.1 的 `Σ R^A`，不含 `d*N_g` 除数。 -/
def totalAnchorRawEnergy : ℝ := ∑ g ∈ Q, rawEnergy (members g) (a g)

def normalizedLoss : ℝ := totalRawLoss Q members z a / totalAnchorRawEnergy Q members a

/-- `A_Q = Σ N_g E_g(a)/N_Q`；仅在 `N_Q>0` 时使用。 -/
def anchorMeanEnergy (NQ : ℝ) : ℝ :=
  totalAnchorRawEnergy Q members a / ((d : ℝ) * NQ)

theorem totalAnchorRawEnergy_nonneg : 0 ≤ totalAnchorRawEnergy Q members a := by
  exact Finset.sum_nonneg (fun g _ => CenteredFrozenAnchor.rawEnergy_nonneg _ _)

theorem totalRawLoss_nonneg : 0 ≤ totalRawLoss Q members z a := by
  exact Finset.sum_nonneg (fun g _ => by
    unfold rawLoss
    exact Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => sq_nonneg _)))

theorem normalizedLoss_nonneg (hA : 0 < totalAnchorRawEnergy Q members a) :
    0 ≤ normalizedLoss Q members z a := by
  exact div_nonneg (totalRawLoss_nonneg Q members z a) (le_of_lt hA)

/-- 空合格集合或零锚能量时的形式化零旁路；Python 实现仍须保留在线计算图。 -/
theorem normalizedLoss_zero_of_anchor_energy_zero
    (hA : totalAnchorRawEnergy Q members a = 0) :
    normalizedLoss Q members z a = 0 := by
  unfold normalizedLoss
  rw [hA, div_zero]

theorem normalizedLoss_empty_Q (hQ : Q = ∅) :
    normalizedLoss Q members z a = 0 := by
  have hA : totalAnchorRawEnergy Q members a = 0 := by
    unfold totalAnchorRawEnergy
    rw [hQ]
    simp
  exact normalizedLoss_zero_of_anchor_energy_zero Q members z a hA

theorem normalizedLoss_eq_zero_iff (hA : 0 < totalAnchorRawEnergy Q members a) :
    normalizedLoss Q members z a = 0 ↔
      ∀ g ∈ Q, ∀ i ∈ members g, ∀ j,
        center (members g) (z g) i j = center (members g) (a g) i j := by
  have hAne : totalAnchorRawEnergy Q members a ≠ 0 := ne_of_gt hA
  unfold normalizedLoss
  rw [div_eq_zero_iff]
  constructor
  · rintro (h | h)
    · have hsum : ∑ g ∈ Q, rawLoss (members g) (z g) (a g) = 0 := h
      have hnonneg : ∀ g ∈ Q, 0 ≤ rawLoss (members g) (z g) (a g) := fun g _ => by
        unfold rawLoss
        exact Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => sq_nonneg _))
      have hzero := (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp hsum
      intro g hg i hi j
      have hgzero := (CenteredFrozenAnchor.rawLoss_eq_zero_iff
        (members g) (z g) (a g)).mp (hzero g hg)
      exact hgzero i hi j
    · exact False.elim (hAne h)
  · intro h
    left
    apply Finset.sum_eq_zero
    intro g hg
    exact (CenteredFrozenAnchor.rawLoss_eq_zero_iff
      (members g) (z g) (a g)).mpr (h g hg)

/-- 所有合格在线序列在各自集合内为常数时，归一化损失为 1。 -/
theorem normalizedLoss_constant_online_eq_one
    (hA : 0 < totalAnchorRawEnergy Q members a)
    (_c : Fin G → Fin d → ℝ)
    (hc : ∀ g ∈ Q, ∀ i j, center (members g) (z g) i j = 0) :
    normalizedLoss Q members z a = 1 := by
  have hnum : totalRawLoss Q members z a = totalAnchorRawEnergy Q members a := by
    unfold totalRawLoss totalAnchorRawEnergy rawLoss rawEnergy delta
    apply Finset.sum_congr rfl
    intro g hg
    apply Finset.sum_congr rfl
    intro i hi
    apply Finset.sum_congr rfl
    intro j _
    rw [hc g hg i j]
    ring
  unfold normalizedLoss
  rw [hnum, div_self (ne_of_gt hA)]

/-- 归一化前的 token 加权平均 `Σ N_g L_g/N_Q` 与 raw total 的关系。 -/
theorem normalizedLoss_eq_mean_div_anchorMean
    (NQ : ℝ) (hNQ : NQ ≠ 0) (hd : (d : ℝ) ≠ 0)
    (hA : 0 < totalAnchorRawEnergy Q members a) :
    normalizedLoss Q members z a =
      (totalRawLoss Q members z a / ((d : ℝ) * NQ)) /
        anchorMeanEnergy Q members a NQ := by
  have hAne : totalAnchorRawEnergy Q members a ≠ 0 := ne_of_gt hA
  unfold normalizedLoss anchorMeanEnergy
  field_simp [hNQ, hd, hAne]

/-- 一般方向导数：分母固定为锚能量，不对其求导。 -/
theorem normalizedLoss_hasDerivAt
    (hs : ∀ g ∈ Q, (members g).Nonempty)
    (v : Fin G → Fin n → Fin d → ℝ)
    (_hA : 0 < totalAnchorRawEnergy Q members a) :
    HasDerivAt (fun t : ℝ => normalizedLoss Q members
      (fun g i j => z g i j + t * v g i j) a)
      ((2 * ∑ g ∈ Q, ∑ i ∈ members g, ∑ j,
          delta (members g) (z g) (a g) i j * v g i j)
        / totalAnchorRawEnergy Q members a) 0 := by
  have hraw : HasDerivAt (fun t : ℝ => totalRawLoss Q members
      (fun g i j => z g i j + t * v g i j) a)
      (2 * ∑ g ∈ Q, ∑ i ∈ members g, ∑ j,
        delta (members g) (z g) (a g) i j * v g i j) 0 := by
    have h := HasDerivAt.sum (u := Q) (fun g hg =>
      CenteredFrozenAnchor.rawLoss_hasDerivAt
        (members g) (z g) (a g) (v g) (hs g hg))
    have hfun : (fun t : ℝ => totalRawLoss Q members
        (fun g i j => z g i j + t * v g i j) a)
        = fun t => ∑ g ∈ Q, rawLoss (members g)
          (fun i j => z g i j + t * v g i j) (a g) := by
      funext t
      unfold totalRawLoss
      apply Finset.sum_congr rfl
      intro g hg
      rfl
    rw [hfun]
    have hderiv : ∑ g ∈ Q, 2 * ∑ i ∈ members g, ∑ j,
        delta (members g) (z g) (a g) i j * center (members g) (v g) i j
        = 2 * ∑ g ∈ Q, ∑ i ∈ members g, ∑ j,
            delta (members g) (z g) (a g) i j * v g i j := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro g hg
      have hsum' : ∑ i ∈ members g, ∑ j,
          delta (members g) (z g) (a g) i j * center (members g) (v g) i j
          = ∑ i ∈ members g, ∑ j,
              delta (members g) (z g) (a g) i j * v g i j := by
        rw [Finset.sum_comm (s := members g) (t := (Finset.univ : Finset (Fin d))),
            Finset.sum_comm (s := members g) (t := (Finset.univ : Finset (Fin d)))]
        apply Finset.sum_congr rfl
        intro j _
        exact CenteredFrozenAnchor.sum_delta_mul_center_eq_mul_v
          (members g) (z g) (a g) (v g) (hs g hg) j
      rw [hsum']
    rw [← hderiv]
    have hfun' : (fun t => ∑ g ∈ Q,
        rawLoss (members g) (fun i j => z g i j + t * v g i j) (a g))
        = ∑ g ∈ Q, (fun t => rawLoss (members g)
          (fun i j => z g i j + t * v g i j) (a g)) := by
      funext t
      simp only [Finset.sum_apply]
    rw [hfun']
    exact h
  exact hraw.div_const (totalAnchorRawEnergy Q members a)

/-- 常数在线 + 锚切方向：导数为 `-2`，与锚能量大小无关。 -/
theorem normalized_constant_online_anchor_tangent_deriv
    (hs : ∀ g ∈ Q, (members g).Nonempty)
    (hA : 0 < totalAnchorRawEnergy Q members a)
    (c : Fin G → Fin d → ℝ) :
    deriv (fun t : ℝ => normalizedLoss Q members
      (fun g i j => c g j + t * center (members g) (a g) i j) a) 0 = -2 := by
  let zc : Fin G → Fin n → Fin d → ℝ := fun g _ j => c g j
  let v : Fin G → Fin n → Fin d → ℝ := fun g i j => center (members g) (a g) i j
  have hderiv := normalizedLoss_hasDerivAt (Q := Q) (members := members)
    (z := zc) (a := a) (v := v) hs hA
  have hpath : (fun t : ℝ => normalizedLoss Q members
      (fun g i j => c g j + t * center (members g) (a g) i j) a)
      = (fun t => normalizedLoss Q members
        (fun g i j => zc g i j + t * v g i j) a) := rfl
  rw [hpath]
  have hsum : (∑ g ∈ Q, ∑ i ∈ members g, ∑ j,
      delta (members g) (zc g) (a g) i j
        * center (members g) (a g) i j)
      = -totalAnchorRawEnergy Q members a := by
    unfold totalAnchorRawEnergy rawEnergy delta
    have hc : ∀ g ∈ Q, ∀ i j,
        center (members g) (zc g) i j = 0 :=
      fun g hg i j => CenteredFrozenAnchor.center_const
        (members g) (c g) i j (hs g hg)
    calc
      _ = ∑ g ∈ Q, ∑ i ∈ members g, ∑ j,
          -(center (members g) (a g) i j ^ 2) := by
        apply Finset.sum_congr rfl
        intro g hg
        apply Finset.sum_congr rfl
        intro i hi
        apply Finset.sum_congr rfl
        intro j _
        rw [hc g hg i j]
        ring
      _ = -∑ g ∈ Q, ∑ i ∈ members g, ∑ j,
          center (members g) (a g) i j ^ 2 := by
        simp only [Finset.sum_neg_distrib]
  rw [hderiv.deriv, hsum]
  field_simp [ne_of_gt hA]

end Normalized

section EnergyGate

/-- detach 能量门的纯标量定义；调用方必须保证 `ez` 来自 detached 统计。 -/
def energyGate (ez low high : ℝ) : ℝ :=
  min 1 (max 0 ((ez - low) / (high - low)))

theorem energyGate_nonneg_le_one {ez low high : ℝ} (_hlh : low < high) :
    0 ≤ energyGate ez low high ∧ energyGate ez low high ≤ 1 := by
  unfold energyGate
  constructor
  · exact le_min (by norm_num) (le_max_left 0 _)
  · exact min_le_left _ _

theorem energyGate_zero_of_le_low {ez low high : ℝ}
    (hlh : low < high) (h : ez ≤ low) : energyGate ez low high = 0 := by
  have hden : 0 < high - low := by linarith
  have hx : (ez - low) / (high - low) ≤ 0 := by
    exact div_nonpos_of_nonpos_of_nonneg (by linarith) (le_of_lt hden)
  unfold energyGate
  rw [max_eq_left hx, min_eq_right (by norm_num)]

theorem energyGate_one_of_ge_high {ez low high : ℝ}
    (hlh : low < high) (h : high ≤ ez) : energyGate ez low high = 1 := by
  have hden : 0 < high - low := by linarith
  have hx : 1 ≤ (ez - low) / (high - low) := by
    rw [le_div_iff₀ hden]
    linarith
  have hmax : 1 ≤ max 0 ((ez - low) / (high - low)) :=
    le_max_of_le_right hx
  unfold energyGate
  exact min_eq_left hmax

theorem energyGate_linear_between {ez low high : ℝ}
    (hlh : low < high) (hlo : low ≤ ez) (hhi : ez ≤ high) :
    energyGate ez low high = (ez - low) / (high - low) := by
  have hden : 0 < high - low := by linarith
  have hx0 : 0 ≤ (ez - low) / (high - low) := by
    exact div_nonneg (by linarith) (le_of_lt hden)
  have hx1 : (ez - low) / (high - low) ≤ 1 := by
    rw [div_le_one hden]
    linarith
  unfold energyGate
  rw [max_eq_right hx0, min_eq_right hx1]

def gatedPR (gamma prLoss : ℝ) : ℝ := gamma * prLoss

theorem gatedPR_nonneg {gamma prLoss : ℝ}
    (hg : 0 ≤ gamma) (hp : 0 ≤ prLoss) : 0 ≤ gatedPR gamma prLoss :=
  mul_nonneg hg hp

theorem gatedPR_zero_of_gate_zero {prLoss : ℝ} : gatedPR 0 prLoss = 0 := by
  simp [gatedPR]

theorem gatedPR_eq_PR_of_gate_one {prLoss : ℝ} : gatedPR 1 prLoss = prLoss := by
  simp [gatedPR]

theorem gatedPR_eq_zero_iff_of_gate_pos {gamma prLoss : ℝ} (hg : 0 < gamma) :
    gatedPR gamma prLoss = 0 ↔ prLoss = 0 := by
  exact mul_eq_zero.trans (or_iff_right (ne_of_gt hg))

/-- C8.3 的零集直接复用 MPR：`r>0,T>0` 时 `L_PR=0 ↔ r≤PR`。 -/
theorem pr_loss_eq_zero_iff_pr_ge {d : ℕ} (r : ℝ) (hr : 0 < r)
    (lam : Fin d → ℝ) (hT : 0 < T lam) :
    MinimumParticipationRatio.loss r lam = 0 ↔ r ≤ participationRatio lam :=
  MinimumParticipationRatio.loss_eq_zero_iff_pr_ge r hr lam hT

/-- 动态秩上限的纯算术部分；不证明矩阵实际具有该秩。 -/
def dynamicRankCap (d rCap sumLocal : ℕ) : ℕ := min d (min rCap sumLocal)

theorem dynamicRankCap_le_rCap {d rCap sumLocal : ℕ} :
    dynamicRankCap d rCap sumLocal ≤ rCap := by
  exact le_trans (min_le_right _ _) (min_le_left _ _)

theorem dynamicRankCap_le_sumLocal {d rCap sumLocal : ℕ} :
    dynamicRankCap d rCap sumLocal ≤ sumLocal := by
  exact le_trans (min_le_right _ _) (min_le_right _ _)

theorem dynamicRankCap_le_d {d rCap sumLocal : ℕ} :
    dynamicRankCap d rCap sumLocal ≤ d := min_le_left _ _

end EnergyGate

end

end CenteredAnchorEnergyGate
