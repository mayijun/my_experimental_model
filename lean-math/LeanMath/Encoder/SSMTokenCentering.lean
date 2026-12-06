import Mathlib

/-! # C12：SSM 归一化前逐序列共模插值的有限代数

对应 `math/dev.md` §2.2.16 C12。只覆盖非空有限 token 集合上的均值、
逐坐标差分、均值缩放、幂等、λ=0 与常数输入边界。LayerNorm 的逐 token
特征维归一化、输入投影、递归扫描、真实 autograd、参数梯度、训练稳定、
谱恢复与跨模态配对均不在证明范围内。
-/

namespace SSMTokenCentering

open BigOperators Finset

noncomputable section

variable {ι κ : Type*} [Fintype ι]

def N (ι : Type*) [Fintype ι] : ℝ := Fintype.card ι

def mean (x : ι → κ → ℝ) (j : κ) : ℝ :=
  (∑ i, x i j) / N ι

def center (lam : ℝ) (x : ι → κ → ℝ) (i : ι) (j : κ) : ℝ :=
  x i j - lam * mean x j

theorem center_zero_lam (x : ι → κ → ℝ) : center 0 x = x := by
  funext i j
  unfold center
  ring

theorem center_sub (lam : ℝ) (x : ι → κ → ℝ) (i k : ι) (j : κ) :
    center lam x i j - center lam x k j = x i j - x k j := by
  unfold center
  ring

theorem sum_center (hN : N ι ≠ 0) (lam : ℝ) (x : ι → κ → ℝ) (j : κ) :
    ∑ i, center lam x i j = (1 - lam) * ∑ i, x i j := by
  unfold center mean N
  unfold N at hN
  rw [Finset.sum_sub_distrib]
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  field_simp [hN]

theorem mean_center (hN : N ι ≠ 0) (lam : ℝ) (x : ι → κ → ℝ) (j : κ) :
    mean (center lam x) j = (1 - lam) * mean x j := by
  unfold mean
  rw [sum_center hN lam x j]
  ring

theorem sum_center_one (hN : N ι ≠ 0) (x : ι → κ → ℝ) (j : κ) :
    ∑ i, center 1 x i j = 0 := by
  rw [sum_center hN 1 x j]
  ring

theorem mean_center_one (hN : N ι ≠ 0) (x : ι → κ → ℝ) (j : κ) :
    mean (center 1 x) j = 0 := by
  rw [mean_center hN 1 x j]
  ring

theorem center_one_idempotent (hN : N ι ≠ 0) (x : ι → κ → ℝ) :
    center 1 (center 1 x) = center 1 x := by
  funext i j
  rw [center, mean_center_one hN x j]
  ring

theorem center_one_constant (hN : N ι ≠ 0) (u : κ → ℝ) (i : ι) (j : κ) :
    center 1 (fun (_i : ι) => u) i j = 0 := by
  have hmean : mean (fun (_i : ι) => u) j = u j := by
    unfold mean N
    unfold N at hN
    simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    field_simp [hN]
  unfold center
  rw [hmean]
  ring

end

end SSMTokenCentering
