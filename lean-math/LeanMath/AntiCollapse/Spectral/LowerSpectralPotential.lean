import Mathlib
import LeanMath.AntiCollapse.SecondOrder.AntiCollapse

/-! # 单边低谱势：只惩罚低于目标的特征值

对应 `math/dev.md` §2.2.11.8。`ρ₋(λ) = relu(1-λ)^2` 在 λ<1 时等于 gauss
`(λ-1)^2`，在 λ≥1 时恒为零。因此零集是 `∀ i, 1 ≤ λ_i`，不是 `λ=1`，
也不是各向同性或能量上界。

只证明有限实数和标量代数；不证明矩阵特征值实现、eigh 反向、编码器参数
梯度非零、小 batch 可达性、训练稳定性、语义对齐或任何实验收益。
-/

namespace LowerSpectralPotential

open BigOperators

noncomputable section

open AntiCollapse (relu)

def rho (lam : ℝ) : ℝ := relu (1 - lam) ^ 2

def loss {d : ℕ} (lam : Fin d → ℝ) : ℝ :=
  (∑ i : Fin d, rho (lam i)) / d

theorem rho_nonneg (lam : ℝ) : 0 ≤ rho lam := by
  unfold rho
  exact sq_nonneg _

theorem rho_eq_zero_iff_one_le (lam : ℝ) : rho lam = 0 ↔ 1 ≤ lam := by
  unfold rho relu
  constructor
  · intro h
    have hs : max (1 - lam) 0 = 0 := by
      exact sq_eq_zero_iff.mp h
    have hle : 1 - lam ≤ 0 := by
      by_contra hpos
      have hpos' : 0 < 1 - lam := lt_of_not_ge hpos
      rw [max_eq_left (le_of_lt hpos')] at hs
      linarith
    linarith
  · intro h
    have hle : 1 - lam ≤ 0 := by linarith
    rw [max_eq_right hle]
    norm_num

theorem rho_collapse_pos : 0 < rho 0 := by
  norm_num [rho, relu]

theorem rho_eq_gauss_below_one {lam : ℝ} (h : lam ≤ 1) :
    rho lam = (lam - 1) ^ 2 := by
  unfold rho relu
  have hnonneg : 0 ≤ 1 - lam := by linarith
  rw [max_eq_left hnonneg]
  ring

theorem rho_zero_above_one {lam : ℝ} (h : 1 ≤ lam) : rho lam = 0 :=
  (rho_eq_zero_iff_one_le lam).mpr h

theorem loss_nonneg {d : ℕ} (lam : Fin d → ℝ) : 0 ≤ loss lam := by
  unfold loss
  apply div_nonneg
  · exact Finset.sum_nonneg (fun i _ => rho_nonneg (lam i))
  · exact_mod_cast Nat.zero_le d

theorem loss_eq_zero_iff_all_ge_one {d : ℕ} (hd : 0 < d)
    (lam : Fin d → ℝ) : loss lam = 0 ↔ ∀ i, 1 ≤ lam i := by
  unfold loss
  have hdne : (d : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hd)
  constructor
  · intro h
    have hsum : ∑ i : Fin d, rho (lam i) = 0 := by
      exact (div_eq_zero_iff.mp h).resolve_right hdne
    have heach : ∀ i, rho (lam i) = 0 := by
      have hnonneg : ∀ i ∈ Finset.univ, 0 ≤ rho (lam i) :=
        fun i _ => rho_nonneg (lam i)
      intro i
      exact (Finset.sum_eq_zero_iff_of_nonneg hnonneg |>.mp hsum) i (Finset.mem_univ i)
    intro i
    exact (rho_eq_zero_iff_one_le (lam i)).mp (heach i)
  · intro h
    have hsum : ∑ i : Fin d, rho (lam i) = 0 := by
      apply Finset.sum_eq_zero
      intro i _
      exact (rho_eq_zero_iff_one_le (lam i)).mpr (h i)
    rw [hsum, zero_div]

/-- 高能方向不被本目标惩罚：任意 λ≥1 的标量 witness 均为零。 -/
theorem high_energy_unpenalized {lam : ℝ} (h : 1 ≤ lam) : rho lam = 0 :=
  rho_zero_above_one h

end

end LowerSpectralPotential
