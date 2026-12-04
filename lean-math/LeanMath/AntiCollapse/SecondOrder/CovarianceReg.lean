/-
全协方差度量的升级路线（math.md §2.2.9 改进 1 的落地推导）

现状：VICReg 协方差损失 = Σ_{i≠j} C_ij²（off-diagonal 平方和），只约束协方差矩阵 Σ 的非对角
元；VICReg 方差 = relu(1-σ_i) 只约束对角元。二者**不能保证 Σ→I**：Σ 可能对角元=1 但特征值
分布退化（如 λ_1=d, λ_2..d=0，tr=d 但 det=0，低秩塌缩）。

升级：直接把「非对角元约束」升级为「谱约束」——对 batch 统计的 d×d 协方差矩阵 Σ 施加
Σ→I 的全协方差度量（作用于特征值谱，非每个样本）。

本文件形式化两种全协方差度量的核心代数性质（对角特征值谱 λ_i ≥ 0）：

1. Bures-Wasserstein 协方差匹配（首选，度量 + GPU 友好）：
   d_B(Σ,I)² = tr(Σ) + d - 2 tr(Σ^{1/2}) = Σ_i (√λ_i - 1)²。
   命题 `bures_penalty_nonneg` / `bures_penalty_zero_iff_identity` / `bures_penalty_collapse`：
   正定度量、等号 ⟺ Σ=I、塌缩（λ_i=0）时惩罚值 ≥ 1。
   注意：损失值在 λ=0 处有界，不代表梯度有界；`(√λ−1)²` 在 λ→0⁺ 的导数无界。

2. log-det 协方差惩罚（SACReg 风格，防低秩强正则）：
   -log det Σ = -Σ log λ_i。
   命题 `logdet_penalty_identity` / `logdet_penalty_ge_trace_gap`：全 1 时 = 0；下界 d - tr(λ)
   （配合尺度约束 tr(λ)=d 时 ≥ 0，λ_i→0 无界发散）。

GPU 友善论据（见 math.md 落地）：两者都作用在 batch 统计的单个 d×d 协方差矩阵 Σ 上（per batch
一次），tr(Σ^{1/2}) 用 `torch.linalg.eigvalsh`（O(d³)，d=768 GPU ~ms）或 Newton-Schulz 迭代
（纯 matmul、无 SVD、可微）计算；-log det 用 `torch.slogdet`。对比 VICReg 的 O(d²)，O(d³)
在 d=768 且 per batch 一次下可忽略。
-/

import Mathlib

namespace CovarianceReg

open BigOperators

/-- Bures-Wasserstein 协方差匹配（对角化）：d_B(Σ,I)² = Σ_i (√λ_i - 1)²。
    对角特征值谱 λ_i（协方差矩阵 Σ 半正定）。 -/
noncomputable def buresPenalty {d : ℕ} (lam : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, (Real.sqrt (lam i) - 1)^2

/-- log-det 协方差惩罚（SACReg 风格）：-log det Σ = -Σ log λ_i = Σ_i (-log λ_i)。 -/
noncomputable def logDetPenalty {d : ℕ} (lam : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, -Real.log (lam i)

/-- Bures 惩罚非负（平方和）。 -/
theorem bures_penalty_nonneg {d : ℕ} (lam : Fin d → ℝ) : 0 ≤ buresPenalty lam := by
  unfold buresPenalty
  exact Finset.sum_nonneg (fun i _ => sq_nonneg (Real.sqrt (lam i) - 1))

/-- Bures 惩罚为零 ⟺ 每个特征值 = 1（即 Σ=I）。度量正定性的代数根基。 -/
theorem bures_penalty_zero_iff_identity {d : ℕ} (lam : Fin d → ℝ) (hlam : ∀ i, 0 ≤ lam i) :
    buresPenalty lam = 0 ↔ ∀ i : Fin d, lam i = 1 := by
  unfold buresPenalty
  constructor
  · intro h i
    have hnonneg : ∀ j, 0 ≤ (Real.sqrt (lam j) - 1)^2 := fun j => sq_nonneg _
    have hterm_eq : (Real.sqrt (lam i) - 1)^2 = 0 := by
      have hi_le : (Real.sqrt (lam i) - 1)^2 ≤ ∑ j : Fin d, (Real.sqrt (lam j) - 1)^2 :=
        Finset.single_le_sum (fun j _ => hnonneg j) (Finset.mem_univ i)
      rw [h] at hi_le
      exact le_antisymm hi_le (hnonneg i)
    have hsqrt : Real.sqrt (lam i) - 1 = 0 := sq_eq_zero_iff.mp hterm_eq
    have hsqrt1 : Real.sqrt (lam i) = 1 := sub_eq_zero.mp hsqrt
    have hsq : (Real.sqrt (lam i))^2 = 1 := by
      rw [hsqrt1]
      ring
    have hlami : lam i = 1 := by
      rw [Real.sq_sqrt (hlam i)] at hsq
      simpa using hsq
    exact hlami
  · intro h
    simp [h]

/-- 塌缩（存在特征值 = 0，即低秩）⟹ Bures 惩罚 ≥ 1。
    对比 log-det 的无界发散（λ→0 时 -log λ→+∞），Bures 惩罚值在 λ=0 处 = 1；
    但这不是“梯度有界”的证明：√λ 在 0 处不可微，λ→0⁺ 时导数无界。 -/
theorem bures_penalty_collapse {d : ℕ} (lam : Fin d → ℝ) (hcollapse : ∃ i, lam i = 0) :
    1 ≤ buresPenalty lam := by
  unfold buresPenalty
  rcases hcollapse with ⟨i, hi⟩
  have hterm : (Real.sqrt (lam i) - 1)^2 = 1 := by
    rw [hi, Real.sqrt_zero]
    ring
  have hle : (Real.sqrt (lam i) - 1)^2 ≤ ∑ j : Fin d, (Real.sqrt (lam j) - 1)^2 :=
    Finset.single_le_sum (fun j _ => sq_nonneg (Real.sqrt (lam j) - 1)) (Finset.mem_univ i)
  rw [hterm] at hle
  exact hle

/-- log-det 惩罚在全 1（Σ=I）时 = 0。 -/
theorem logdet_penalty_identity {d : ℕ} :
    logDetPenalty (fun _ : Fin d => (1 : ℝ)) = 0 := by
  unfold logDetPenalty
  simp [Real.log_one]

/-- **否定零点唯一性**：`-log det` 只强制 `det Σ = 1`，并不强制每个特征值为 1。
    二维谱 `(2, 1/2)` 的乘积为 1，故 log-det 为零，但 `Σ ≠ I`。
    因此 log-det 不满足 `SpectralPotential.zero_iff_one`，除非另加迹约束
    （例如 `tr Σ = d`）或其它各向同性尺度前提。 -/
theorem logdet_zero_not_imply_all_one :
    logDetPenalty (fun i : Fin 2 => if i = 0 then (2 : ℝ) else 1 / 2) = 0 ∧
      ¬ ∀ i : Fin 2, (if i = 0 then (2 : ℝ) else 1 / 2) = 1 := by
  constructor
  · unfold logDetPenalty
    rw [Fin.sum_univ_two]
    have h0 : (fun i : Fin 2 => if i = 0 then (2 : ℝ) else 1 / 2) 0 = 2 := by simp
    have h1 : (fun i : Fin 2 => if i = 0 then (2 : ℝ) else 1 / 2) 1 = 1 / 2 := by simp
    rw [h0, h1]
    have hhalf : (1 / 2 : ℝ) = (2 : ℝ)⁻¹ := by norm_num
    rw [hhalf, Real.log_inv]
    ring
  · intro h
    have h0 := h 0
    simp at h0

/-- log-det 下界：-log x ≥ 1 - x（x>0），故 log-det 惩罚 ≥ d - tr(λ)。
    当尺度约束 tr(λ)=d（各维方差和 = 维度）时 log-det ≥ 0，且 λ_i 偏离 1 越远惩罚越大、
    λ_i→0 时无界发散（防低秩强正则）。 -/
theorem logdet_penalty_ge_trace_gap {d : ℕ} (lam : Fin d → ℝ) (hlam : ∀ i, 0 < lam i) :
    (∑ i : Fin d, (1 - lam i)) ≤ logDetPenalty lam := by
  unfold logDetPenalty
  apply Finset.sum_le_sum
  intro i _
  have h := Real.log_le_sub_one_of_pos (hlam i)  -- log lam_i ≤ lam_i - 1
  linarith

end CovarianceReg
