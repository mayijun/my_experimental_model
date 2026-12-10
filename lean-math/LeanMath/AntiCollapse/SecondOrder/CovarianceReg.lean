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

/-! ## 3. 生产实现的 clamp-logdet：精确零集不是 `det Σ = 1`

`model/cumulative_memory.py` 的 `logdet` 实际计算
`-(1/d) ∑ log (max λ_i eps)`。本节去掉 `1/d`，直接刻画其未均值形式。
这里不需要假设原谱非负：`max λ_i eps` 总为正。 -/

/-- 与生产代码一致的 clamp-logdet（未除以 d）。 -/
noncomputable def clampedLogDetPenalty {d : ℕ} (eps : ℝ) (lam : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, -Real.log (max (lam i) eps)

/-- clamp-logdet 等于 clamp 后乘积对数的负值。 -/
theorem clampedLogDetPenalty_eq_neg_log_prod {d : ℕ} (eps : ℝ) (heps : 0 < eps)
    (lam : Fin d → ℝ) :
    clampedLogDetPenalty eps lam =
      -Real.log (∏ i : Fin d, max (lam i) eps) := by
  unfold clampedLogDetPenalty
  have hne : ∀ i ∈ Finset.univ, max (lam i) eps ≠ 0 := by
    intro i _
    exact (lt_max_of_lt_right heps).ne'
  rw [Finset.sum_neg_distrib, Real.log_prod hne]

/-- **精确零集**：clamp-logdet 为零 iff `∏ max λ_i eps = 1`。
    这不是原谱乘积 `∏ λ_i = 1`，也不要求每个 λ_i=1。 -/
theorem clampedLogDetPenalty_zero_iff_prod_max_eq_one {d : ℕ} (eps : ℝ)
    (heps : 0 < eps) (lam : Fin d → ℝ) :
    clampedLogDetPenalty eps lam = 0 ↔
      ∏ i : Fin d, max (lam i) eps = 1 := by
  rw [clampedLogDetPenalty_eq_neg_log_prod eps heps lam]
  let P := ∏ i : Fin d, max (lam i) eps
  have hPpos : 0 < P := by
    dsimp [P]
    exact Finset.prod_pos (fun i _ => lt_max_of_lt_right heps)
  constructor
  · intro h
    have hlog : Real.log P = 0 := by linarith
    rcases Real.log_eq_zero.mp hlog with (hzero | hone | hneg)
    · linarith
    · exact hone
    · linarith
  · intro hP
    rw [hP, Real.log_one]
    ring

/-- 二维显式反例：`eps ≤ 1` 时谱 `(0, eps⁻¹)` 的原行列式为 0，
    但 clamp-logdet 为零。因而不能把代码零点写成 `det Σ = 1`，
    也不能声称它排除了精确零特征值。该零点不是极小值或训练稳定性的证明。 -/
theorem clampedLogDet_zero_with_original_det_zero (eps : ℝ)
    (heps : 0 < eps) (hle : eps ≤ 1) :
    let lam : Fin 2 → ℝ := fun i => if i = 0 then 0 else eps⁻¹
    clampedLogDetPenalty eps lam = 0 ∧ lam 0 * lam 1 = 0 := by
  let lam : Fin 2 → ℝ := fun i => if i = 0 then 0 else eps⁻¹
  have hinv : 1 ≤ eps⁻¹ := (one_le_inv₀ heps).mpr hle
  have hprod : ∏ i : Fin 2, max (lam i) eps = 1 := by
    rw [Fin.prod_univ_two]
    have h0 : lam 0 = 0 := by simp [lam]
    have h1 : lam 1 = eps⁻¹ := by simp [lam]
    rw [h0, h1, max_eq_right (le_of_lt heps), max_eq_left (le_trans hle hinv)]
    exact mul_inv_cancel₀ heps.ne'
  constructor
  · exact (clampedLogDetPenalty_zero_iff_prod_max_eq_one eps heps lam).mpr hprod
  · simp

/-- clamp-bures 单项零点的完整分类（`eps>0`）：
    `eps<1` 时只有 `x=1`；`eps=1` 时所有 `x≤1`；`eps>1` 时无解。 -/
theorem clampedBuresTerm_eq_zero_iff (eps x : ℝ) (heps : 0 < eps) :
    (Real.sqrt (max x eps) - 1)^2 = 0 ↔
      (eps < 1 ∧ x = 1) ∨ (eps = 1 ∧ x ≤ 1) := by
  have hmaxpos : 0 < max x eps := lt_max_of_lt_right heps
  constructor
  · intro hsq
    have hsqrt : Real.sqrt (max x eps) = 1 := by
      have hsub : Real.sqrt (max x eps) - 1 = 0 := sq_eq_zero_iff.mp hsq
      linarith
    have hmax1 : max x eps = 1 := by
      have hsq1 : (Real.sqrt (max x eps))^2 = 1 := by rw [hsqrt]; norm_num
      rw [Real.sq_sqrt hmaxpos.le] at hsq1
      exact hsq1
    by_cases hx : x ≤ eps
    · have hmaxeps : max x eps = eps := max_eq_right hx
      rw [hmaxeps] at hmax1
      exact Or.inr ⟨hmax1, hx.trans (le_of_eq hmax1)⟩
    · have hxgt : eps ≤ x := le_of_lt (lt_of_not_ge hx)
      rw [max_eq_left hxgt] at hmax1
      exact Or.inl ⟨by linarith, hmax1⟩
  · rintro (⟨heps1, rfl⟩ | ⟨rfl, hxle⟩)
    · have hmax : max 1 eps = 1 := max_eq_left (le_of_lt heps1)
      rw [hmax]
      norm_num
    · rw [max_eq_right hxle]
      norm_num

/-- `0 < eps < 1` 时，`max x eps = 1` 仍等价于 `x = 1`。 -/
theorem max_eq_one_iff_eq_one_of_lt_one {eps x : ℝ} (_heps : 0 < eps) (heps1 : eps < 1) :
    max x eps = 1 ↔ x = 1 := by
  constructor
  · intro hmax
    by_cases hx : x ≤ eps
    · rw [max_eq_right hx] at hmax
      linarith
    · have hxgt : eps ≤ x := le_of_lt (lt_of_not_ge hx)
      rw [max_eq_left hxgt] at hmax
      exact hmax
  · intro hx
    rw [hx, max_eq_left (le_of_lt heps1)]

/-- 生产 clamp-bures 的未均值形式。 -/
noncomputable def clampedBuresPenalty {d : ℕ} (eps : ℝ) (lam : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, (Real.sqrt (max (lam i) eps) - 1)^2

/-- `0 < eps < 1` 时，clamp-bures 为零 iff 全部特征值为 1；
    默认 `eps=1e-6` 属于此情形。`eps=1` 时零集扩大为所有 λ≤1，
    `eps>1` 时没有零点，故不能对任意 eps 沿用“零集全 1”。 -/
theorem clampedBuresPenalty_zero_iff_all_one_of_lt_one {d : ℕ} (eps : ℝ)
    (heps : 0 < eps) (heps1 : eps < 1) (lam : Fin d → ℝ) :
    clampedBuresPenalty eps lam = 0 ↔ ∀ i : Fin d, lam i = 1 := by
  unfold clampedBuresPenalty
  constructor
  · intro hsum i
    let f : Fin d → ℝ := fun j => (Real.sqrt (max (lam j) eps) - 1)^2
    have hnonneg : ∀ j, 0 ≤ f j := fun j => sq_nonneg _
    have hi_le : f i ≤ ∑ j : Fin d, f j :=
      Finset.single_le_sum (fun j _ => hnonneg j) (Finset.mem_univ i)
    have hterm : f i = 0 := by
      rw [hsum] at hi_le
      exact le_antisymm hi_le (hnonneg i)
    change (Real.sqrt (max (lam i) eps) - 1)^2 = 0 at hterm
    have hsqrt : Real.sqrt (max (lam i) eps) = 1 := by
      have hsub : Real.sqrt (max (lam i) eps) - 1 = 0 := sq_eq_zero_iff.mp hterm
      linarith
    have hmax : max (lam i) eps = 1 := by
      have hnonnegx : 0 ≤ max (lam i) eps := le_of_lt (lt_max_of_lt_right heps)
      have hsq : (Real.sqrt (max (lam i) eps))^2 = 1 := by rw [hsqrt]; norm_num
      rw [Real.sq_sqrt hnonnegx] at hsq
      exact hsq
    exact (max_eq_one_iff_eq_one_of_lt_one heps heps1).mp hmax
  · intro hall
    apply Finset.sum_eq_zero
    intro i _
    rw [hall i]
    simp [max_eq_left (le_of_lt heps1)]

/-- clamp-bures 有限维和的完整零集；`d>0` 用于排除空和使 eps 条件失真。 -/
theorem clampedBuresPenalty_sum_zero_iff {d : ℕ} (hd : 0 < d) (eps : ℝ)
    (heps : 0 < eps) (lam : Fin d → ℝ) :
    clampedBuresPenalty eps lam = 0 ↔
      if eps = 1 then ∀ i, lam i ≤ 1 else eps < 1 ∧ ∀ i, lam i = 1 := by
  unfold clampedBuresPenalty
  constructor
  · intro hsum
    have hnonneg : ∀ i, 0 ≤ (Real.sqrt (max (lam i) eps) - 1)^2 :=
      fun i => sq_nonneg _
    have heach : ∀ i, (Real.sqrt (max (lam i) eps) - 1)^2 = 0 := by
      intro i
      have hle : (Real.sqrt (max (lam i) eps) - 1)^2 ≤
          ∑ j : Fin d, (Real.sqrt (max (lam j) eps) - 1)^2 :=
        Finset.single_le_sum (fun j _ => hnonneg j) (Finset.mem_univ i)
      rw [hsum] at hle
      exact le_antisymm hle (hnonneg i)
    by_cases he1 : eps = 1
    · simp only [he1, ite_true]
      intro i
      exact ((clampedBuresTerm_eq_zero_iff eps (lam i) heps).mp (heach i)).resolve_left
        (fun h => h.1.ne he1) |>.2
    · simp only [he1, ite_false]
      have heps1 : eps < 1 := by
        by_contra hnot
        have hgt : 1 < eps := lt_of_le_of_ne (le_of_not_gt hnot) (Ne.symm he1)
        have hi : Fin d := ⟨0, hd⟩
        rcases (clampedBuresTerm_eq_zero_iff eps (lam hi) heps).mp (heach hi) with
          ⟨hlt, _⟩ | ⟨heq, _⟩
        · linarith
        · exact he1 heq
      exact ⟨heps1, fun i =>
        ((clampedBuresTerm_eq_zero_iff eps (lam i) heps).mp (heach i)).resolve_right
          (fun h => he1 h.1) |>.2⟩
  · intro h
    apply Finset.sum_eq_zero
    intro i _
    by_cases he1 : eps = 1
    · have hle : ∀ i, lam i ≤ 1 := by simpa only [he1, ite_true] using h
      exact (clampedBuresTerm_eq_zero_iff eps (lam i) heps).mpr
        (Or.inr ⟨he1, hle i⟩)
    · have hlt : eps < 1 ∧ ∀ i, lam i = 1 := by
        simpa only [he1, ite_false] using h
      exact (clampedBuresTerm_eq_zero_iff eps (lam i) heps).mpr
        (Or.inl ⟨hlt.1, hlt.2 i⟩)

end CovarianceReg
