import Mathlib

/-! # C152：非中心化二阶矩谱的显式边界 witness

对单个有限 token 块，`Q = C/n + μμᵀ = (1/n)∑ x_i x_iᵀ`。
本文件只证明两个足以阻止过强解释的二维事实：

1. raw Q=I 不蕴含均值为 0 或 centered C=I；
2. 在单位秩 1 常数表示 `c=(1,0)` 处，即使 `Q≠I`、损失为 1/2，
   对任意单一扰动的一阶时间导数仍为 0。

一般 d 的常数路径公式 `4/d (‖c‖²-1)(c·V̄)` 只在 math/dev.md 中作为
代数推导给出，本文件不声称已形式化一般公式。也不覆盖 detach 历史、EMA、
编码器 Jacobian、一般低秩状态、训练收敛或其他 Q 目标。
-/

namespace UncenteredSpectral

open BigOperators Finset

noncomputable section

/-- 任意有限 token 块的算术均值。 -/
def meanVec {n d : ℕ} (V : Fin n → Fin d → ℝ) (p : Fin d) : ℝ :=
  (∑ i : Fin n, V i p) / (n : ℝ)

/-- 原始二阶矩阵 `(1/n)∑ x_i x_iᵀ`。 -/
def rawQ {n d : ℕ} (X : Fin n → Fin d → ℝ) (p q : Fin d) : ℝ :=
  (∑ i : Fin n, X i p * X i q) / (n : ℝ)

/-- centered 总体协方差，仅用于二维零集反例。 -/
def centeredCov {n d : ℕ} (X : Fin n → Fin d → ℝ) (p q : Fin d) : ℝ :=
  (∑ i : Fin n, (X i p - meanVec X p) * (X i q - meanVec X q)) / (n : ℝ)

/-- 候选 Frobenius gauss 损失 `(1/d)‖Q-I‖_F²`。 -/
def rawGauss {d : ℕ} (Q : Fin d → Fin d → ℝ) : ℝ :=
  (∑ p : Fin d, ∑ q : Fin d,
    (Q p q - if p = q then (1 : ℝ) else 0) ^ 2) / (d : ℝ)

def twoPointX : Fin 2 → Fin 2 → ℝ := fun i p =>
  if i = 0 then (if p = 0 then 1 else 1)
  else (if p = 0 then 1 else -1)

/-- `(1,1),(1,-1)` 的 raw Q=I，但均值为 `(1,0)`。 -/
theorem rawQ_identity_with_nonzero_mean :
    rawQ twoPointX = (fun p q => if p = q then (1 : ℝ) else 0) ∧
      meanVec twoPointX 0 = 1 ∧ meanVec twoPointX 1 = 0 := by
  constructor
  · funext p q
    fin_cases p <;> fin_cases q <;>
      norm_num [rawQ, twoPointX, Fin.sum_univ_two]
  · constructor <;> norm_num [meanVec, twoPointX, Fin.sum_univ_two]

/-- 同一两点的 centered 总体协方差是 `diag(0,1)`，不是 I。 -/
theorem rawQ_identity_but_centered_cov_not_identity :
    centeredCov twoPointX = fun p q => if p = 0 ∧ q = 0 then 0
      else if p = q then 1 else 0 := by
  funext p q
  fin_cases p <;> fin_cases q <;>
    norm_num [centeredCov, meanVec, twoPointX, Fin.sum_univ_two]

private def loss2 (a b t : ℝ) : ℝ :=
  ((1 + t * a) ^ 2 - 1) ^ 2
    + 2 * (t * b + t ^ 2 * a * b) ^ 2
    + (-1 + t ^ 2 * b ^ 2) ^ 2

/-- `rawGauss` 在 `c=(1,0)`、n=1、d=2 的任意扰动 `V0=(a,b)` 下的展开。 -/
private theorem rawGauss_unit_rank_one_path_eq_loss2 (a b t : ℝ) :
    rawGauss (rawQ (fun (_i : Fin 1) (r : Fin 2) =>
      (if r = 0 then 1 else 0) + t * (if r = 0 then a else b))) =
      loss2 a b t / 2 := by
  simp [rawGauss, rawQ, Fin.sum_univ_two, loss2]
  ring

/-- 损失在 t=0 为 1/2，而不是 0：Q=diag(1,0)≠I。 -/
theorem rawGauss_unit_rank_one_value_at_zero :
    rawGauss (rawQ (fun (_i : Fin 1) (r : Fin 2) =>
      if r = 0 then (1 : ℝ) else 0)) = 1 / 2 := by
  simp [rawGauss, rawQ, Fin.sum_univ_two]

/-- 单位秩 1 常数点对任意 a,b 的一阶时间导数为零。 -/
theorem rawGauss_unit_rank_one_constant_path_deriv_zero (a b : ℝ) :
    HasDerivAt (fun t : ℝ => rawGauss (rawQ (fun (_i : Fin 1) (r : Fin 2) =>
      (if r = 0 then 1 else 0) + t * (if r = 0 then a else b)))) 0 0 := by
  have heq : (fun t : ℝ => rawGauss (rawQ (fun (_i : Fin 1) (r : Fin 2) =>
      (if r = 0 then 1 else 0) + t * (if r = 0 then a else b)))) =
      fun t => loss2 a b t / 2 := by
    funext t
    exact rawGauss_unit_rank_one_path_eq_loss2 a b t
  rw [heq]
  have hpoly : (fun t : ℝ => loss2 a b t / 2) =
      fun t => 1 / 2 + t ^ 2 * (2 * a ^ 2
        + t * (2 * a * (a ^ 2 + b ^ 2))
        + t ^ 2 * ((a ^ 2 + b ^ 2) ^ 2 / 2)) := by
    funext t
    unfold loss2
    ring
  rw [hpoly]
  have h2 : HasDerivAt (fun t : ℝ => t ^ 2) 0 0 := by
    simpa using (hasDerivAt_pow 2 (0 : ℝ))
  have hlin : HasDerivAt (fun t : ℝ => t * (2 * a * (a ^ 2 + b ^ 2)))
      (2 * a * (a ^ 2 + b ^ 2)) 0 := by
    simpa using (hasDerivAt_id (0 : ℝ)).mul_const (2 * a * (a ^ 2 + b ^ 2))
  have hquad : HasDerivAt
      (fun t : ℝ => t ^ 2 * ((a ^ 2 + b ^ 2) ^ 2 / 2)) 0 0 := by
    simpa using (hasDerivAt_pow 2 (0 : ℝ)).mul_const ((a ^ 2 + b ^ 2) ^ 2 / 2)
  have hp0 := hlin.add hquad
  have hp0' : HasDerivAt (fun t : ℝ =>
      t * (2 * a * (a ^ 2 + b ^ 2))
      + t ^ 2 * ((a ^ 2 + b ^ 2) ^ 2 / 2))
      (2 * a * (a ^ 2 + b ^ 2)) 0 := by
    convert hp0 using 1; ring
  have hp := hp0'.add_const (2 * a ^ 2)
  have hprod := h2.mul hp
  have hfinal := hprod.add_const (1 / 2 : ℝ)
  convert hfinal using 1
  · funext t
    simp only [Pi.mul_apply]
    ring
  · simp

end

end UncenteredSpectral
