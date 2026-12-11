import Mathlib

/-! # 样本级队列反塌缩：有限样本方差 / 协方差核心

对应 `math/active.md` §2.2.18。只验证无偏样本方差/协方差的非负性、零集、
常数 collapse 正值、`N=2`（B=1 + 一行历史）闭式以及正缩放不改变零集；
不证明 `N<d+1` 的秩可达性、队列漂移、DDP autograd、优化器更新或训练收益。
-/

namespace SampleQueueReg

open Finset BigOperators

noncomputable section

/-- 有限样本均值。 -/
def mean {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  (∑ i : Fin n, x i) / (n : ℝ)

/-- 居中样本。 -/
def centered {n : ℕ} (x : Fin n → ℝ) (i : Fin n) : ℝ :=
  x i - mean x

/-- 无偏样本方差，分母 `n-1`；调用方必须保证 `2 ≤ n`。 -/
def var {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  (∑ i : Fin n, (centered x i) ^ 2) / ((n - 1 : ℕ) : ℝ)

/-- 无偏样本协方差，分母 `n-1`；调用方必须保证 `2 ≤ n`。 -/
def cov {n : ℕ} (x y : Fin n → ℝ) : ℝ :=
  (∑ i : Fin n, centered x i * centered y i) / ((n - 1 : ℕ) : ℝ)

/-- 常数样本的均值等于该常数。 -/
theorem mean_const {n : ℕ} (hn : 0 < n) (a : ℝ) :
    mean (fun _ : Fin n => a) = a := by
  unfold mean
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hn' : ((n : ℕ) : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hn)
  field_simp [hn']

/-- 常数样本居中后为零。 -/
theorem centered_const {n : ℕ} (hn : 0 < n) (a : ℝ) (i : Fin n) :
    centered (fun _ : Fin n => a) i = 0 := by
  unfold centered
  rw [mean_const hn a]
  ring

/-- 常数样本的无偏方差为零。 -/
theorem var_const_zero {n : ℕ} (hn : 2 ≤ n) (a : ℝ) :
    var (fun _ : Fin n => a) = 0 := by
  unfold var
  have hn0 : 0 < n := by omega
  have hzero : ∀ i : Fin n, centered (fun _ : Fin n => a) i = 0 :=
    fun i => centered_const hn0 a i
  simp [hzero]

/-- 无偏样本方差非负（`2 ≤ n`）。 -/
theorem var_nonneg {n : ℕ} (hn : 2 ≤ n) (x : Fin n → ℝ) :
    0 ≤ var x := by
  unfold var
  apply div_nonneg
  · exact Finset.sum_nonneg (fun i _ => sq_nonneg (centered x i))
  · have hpos : (0 : ℝ) < ((n - 1 : ℕ) : ℝ) := by
      have h : 0 < n - 1 := by omega
      exact_mod_cast h
    exact le_of_lt hpos

/-- 无偏方差为零当且仅当所有居中样本为零（即样本为常数）。 -/
theorem var_eq_zero_iff_centered_zero {n : ℕ} (hn : 2 ≤ n)
    (x : Fin n → ℝ) :
    var x = 0 ↔ ∀ i : Fin n, centered x i = 0 := by
  unfold var
  have hdenpos : (0 : ℝ) < ((n - 1 : ℕ) : ℝ) := by
    have h : 0 < n - 1 := by omega
    exact_mod_cast h
  rw [div_eq_zero_iff]
  constructor
  · intro h
    rcases h with hsum | hden0
    · have hnonneg : ∀ i ∈ (Finset.univ : Finset (Fin n)),
          0 ≤ (centered x i) ^ 2 :=
        fun i _ => sq_nonneg (centered x i)
      have hzero := (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp hsum
      intro i
      exact sq_eq_zero_iff.mp (hzero i (Finset.mem_univ i))
    · exact (hdenpos.ne' hden0).elim
  · intro h
    left
    apply Finset.sum_eq_zero
    intro i _
    rw [h i]
    ring

/-- 单维方差 hinge：`[max(0, γ - sqrt(v))]^2`。 -/
def varHinge (γ v : ℝ) : ℝ :=
  (max (γ - Real.sqrt v) 0) ^ 2

/-- 方差 hinge 非负。 -/
theorem varHinge_nonneg (γ v : ℝ) : 0 ≤ varHinge γ v :=
  sq_nonneg _

/-- 方差 hinge 为零当且仅当 `γ ≤ sqrt(v)`。 -/
theorem varHinge_eq_zero_iff (γ v : ℝ) :
    varHinge γ v = 0 ↔ γ ≤ Real.sqrt v := by
  unfold varHinge
  rw [sq_eq_zero_iff]
  constructor
  · intro h
    by_contra hle
    have hpos : 0 < γ - Real.sqrt v := sub_pos.mpr (not_le.mp hle)
    have hmax : max (γ - Real.sqrt v) 0 = γ - Real.sqrt v :=
      max_eq_left (le_of_lt hpos)
    rw [hmax] at h
    linarith
  · intro h
    have hle : γ - Real.sqrt v ≤ 0 := sub_nonpos.mpr h
    rw [max_eq_right hle]

/-- 非对角协方差平方和。 -/
def covPenalty {d n : ℕ} (X : Fin d → Fin n → ℝ) : ℝ :=
  ∑ j : Fin d, ∑ k : Fin d,
    if j = k then 0 else (cov (X j) (X k)) ^ 2

/-- 协方差惩罚非负。 -/
theorem covPenalty_nonneg {d n : ℕ} (X : Fin d → Fin n → ℝ) :
    0 ≤ covPenalty X := by
  unfold covPenalty
  apply Finset.sum_nonneg
  intro j _
  apply Finset.sum_nonneg
  intro k _
  by_cases hjk : j = k
  · simp [hjk]
  · simp [hjk, sq_nonneg]

/-- 协方差惩罚为零当且仅当所有非对角协方差为零。 -/
theorem covPenalty_eq_zero_iff {d n : ℕ} (X : Fin d → Fin n → ℝ) :
    covPenalty X = 0 ↔
      ∀ j k : Fin d, j ≠ k → cov (X j) (X k) = 0 := by
  unfold covPenalty
  have hterm_nonneg : ∀ j k : Fin d,
      0 ≤ (if j = k then 0 else (cov (X j) (X k)) ^ 2) := by
    intro j k
    by_cases hjk : j = k
    · simp [hjk]
    · simp [hjk, sq_nonneg]
  have hinner_nonneg : ∀ j : Fin d,
      0 ≤ ∑ k : Fin d, (if j = k then 0 else (cov (X j) (X k)) ^ 2) :=
    fun j => Finset.sum_nonneg (fun k _ => hterm_nonneg j k)
  constructor
  · intro h j k hjk
    have houter :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => hinner_nonneg j)).mp h
    have hj := houter j (Finset.mem_univ j)
    have hinner :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun k _ => hterm_nonneg j k)).mp hj
    have hk := hinner k (Finset.mem_univ k)
    simp [hjk] at hk
    exact hk
  · intro h
    apply Finset.sum_eq_zero
    intro j _
    apply Finset.sum_eq_zero
    intro k _
    by_cases hjk : j = k
    · simp [hjk]
    · simp [hjk, h j k hjk]

/-- 尺度归一相关系数 `c_ij / (σ_i σ_j)`；正方差时与协方差同零集。 -/
def corr {n : ℕ} (x y : Fin n → ℝ) : ℝ :=
  cov x y / (Real.sqrt (var x) * Real.sqrt (var y))

/-- 正方差下，相关系数为零当且仅当协方差为零。 -/
theorem corr_eq_zero_iff {n : ℕ} (x y : Fin n → ℝ)
    (hx : 0 < var x) (hy : 0 < var y) :
    corr x y = 0 ↔ cov x y = 0 := by
  unfold corr
  have hx' : 0 < Real.sqrt (var x) := Real.sqrt_pos.mpr hx
  have hy' : 0 < Real.sqrt (var y) := Real.sqrt_pos.mpr hy
  rw [div_eq_zero_iff]
  constructor
  · intro h
    rcases h with hcov | hden
    · exact hcov
    · exact (False.elim) ((mul_pos hx' hy').ne' hden)
  · intro h
    left
    exact h

/-- 非对角相关系数平方和。 -/
def corrPenalty {d n : ℕ} (X : Fin d → Fin n → ℝ) : ℝ :=
  ∑ j : Fin d, ∑ k : Fin d,
    if j = k then 0 else (corr (X j) (X k)) ^ 2

/-- 相关惩罚非负。 -/
theorem corrPenalty_nonneg {d n : ℕ} (X : Fin d → Fin n → ℝ) :
    0 ≤ corrPenalty X := by
  unfold corrPenalty
  apply Finset.sum_nonneg
  intro j _
  apply Finset.sum_nonneg
  intro k _
  by_cases hjk : j = k
  · simp [hjk]
  · simp [hjk, sq_nonneg]

/-- 正方差下，相关惩罚为零当且仅当所有非对角协方差为零。 -/
theorem corrPenalty_eq_zero_iff {d n : ℕ} (X : Fin d → Fin n → ℝ)
    (hvar : ∀ j : Fin d, 0 < var (X j)) :
    corrPenalty X = 0 ↔
      ∀ j k : Fin d, j ≠ k → cov (X j) (X k) = 0 := by
  unfold corrPenalty
  have hterm_nonneg : ∀ j k : Fin d,
      0 ≤ (if j = k then 0 else (corr (X j) (X k)) ^ 2) := by
    intro j k
    by_cases hjk : j = k
    · simp [hjk]
    · simp [hjk, sq_nonneg]
  have hinner_nonneg : ∀ j : Fin d,
      0 ≤ ∑ k : Fin d, (if j = k then 0 else (corr (X j) (X k)) ^ 2) :=
    fun j => Finset.sum_nonneg (fun k _ => hterm_nonneg j k)
  constructor
  · intro h j k hjk
    have houter :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => hinner_nonneg j)).mp h
    have hj := houter j (Finset.mem_univ j)
    have hinner :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun k _ => hterm_nonneg j k)).mp hj
    have hk := hinner k (Finset.mem_univ k)
    simp [hjk] at hk
    exact (corr_eq_zero_iff (X j) (X k) (hvar j) (hvar k)).mp hk
  · intro h
    apply Finset.sum_eq_zero
    intro j _
    apply Finset.sum_eq_zero
    intro k _
    by_cases hjk : j = k
    · simp [hjk]
    · simp [hjk, (corr_eq_zero_iff (X j) (X k) (hvar j) (hvar k)).mpr
        (h j k hjk)]

/-- 逐坐标方差 hinge 的平均。 -/
def varTerm {d n : ℕ} (γ : ℝ) (X : Fin d → Fin n → ℝ) : ℝ :=
  (1 / (d : ℝ)) * ∑ j : Fin d, varHinge γ (var (X j))

/-- 方差项非负。 -/
theorem varTerm_nonneg {d n : ℕ} (γ : ℝ) (X : Fin d → Fin n → ℝ) :
    0 ≤ varTerm γ X := by
  unfold varTerm
  apply mul_nonneg
  · positivity
  · exact Finset.sum_nonneg (fun j _ => varHinge_nonneg _ _)

/-- 方差项为零当且仅当每个坐标的 hinge 为零（`d>0`）。 -/
theorem varTerm_eq_zero_iff {d n : ℕ} (hd : 0 < d) (γ : ℝ)
    (X : Fin d → Fin n → ℝ) :
    varTerm γ X = 0 ↔ ∀ j : Fin d, varHinge γ (var (X j)) = 0 := by
  unfold varTerm
  have hdpos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast hd
  have hscale : (1 / (d : ℝ)) ≠ 0 :=
    div_ne_zero one_ne_zero (ne_of_gt hdpos)
  rw [mul_eq_zero]
  constructor
  · intro h
    rcases h with hscale0 | hsum
    · exact (hscale hscale0).elim
    · intro j
      exact (Finset.sum_eq_zero_iff_of_nonneg
        (fun j _ => varHinge_nonneg _ _)).mp hsum j (Finset.mem_univ j)
  · intro h
    right
    apply Finset.sum_eq_zero
    intro j _
    exact h j

/-- 样本级反塌缩总损失：方差 hinge + 非对角协方差。 -/
def combinedLoss {d n : ℕ} (γ covWeight : ℝ)
    (X : Fin d → Fin n → ℝ) : ℝ :=
  varTerm γ X + covWeight * covPenalty X

/-- 总损失非负（`covWeight ≥ 0`）。 -/
theorem combinedLoss_nonneg {d n : ℕ} (γ covWeight : ℝ)
    (hcov : 0 ≤ covWeight) (X : Fin d → Fin n → ℝ) :
    0 ≤ combinedLoss γ covWeight X := by
  unfold combinedLoss
  exact add_nonneg (varTerm_nonneg γ X)
    (mul_nonneg hcov (covPenalty_nonneg X))

/-- `covWeight=0` 时总损失退化为纯 variance hinge。这是 `N<d+1` 的实现路径：
协方差零集不可达时只保留方差压力。 -/
theorem combinedLoss_zero_cov_eq_varTerm {d n : ℕ} (γ : ℝ)
    (X : Fin d → Fin n → ℝ) :
    combinedLoss γ 0 X = varTerm γ X := by
  unfold combinedLoss
  ring

/-- 纯 variance 路径的零集：每个坐标的标准差至少 `γ`。 -/
theorem combined_zero_cov_iff {d n : ℕ} (hd : 0 < d) (γ : ℝ)
    (X : Fin d → Fin n → ℝ) :
    combinedLoss γ 0 X = 0 ↔ ∀ j : Fin d, γ ≤ Real.sqrt (var (X j)) := by
  rw [combinedLoss_zero_cov_eq_varTerm]
  constructor
  · intro h j
    exact (varHinge_eq_zero_iff γ (var (X j))).mp
      ((varTerm_eq_zero_iff hd γ X).mp h j)
  · intro h
    apply (varTerm_eq_zero_iff hd γ X).mpr
    intro j
    exact (varHinge_eq_zero_iff γ (var (X j))).mpr (h j)

/-- 总损失零集：所有坐标方差达标，且所有非对角协方差为零。 -/
theorem combined_zero_iff {d n : ℕ} (hd : 0 < d) {γ covWeight : ℝ}
    (hcov : 0 < covWeight) (X : Fin d → Fin n → ℝ) :
    combinedLoss γ covWeight X = 0 ↔
      (∀ j : Fin d, γ ≤ Real.sqrt (var (X j))) ∧
      (∀ j k : Fin d, j ≠ k → cov (X j) (X k) = 0) := by
  unfold combinedLoss
  have hA : 0 ≤ varTerm γ X := varTerm_nonneg γ X
  have hB : 0 ≤ covWeight * covPenalty X :=
    mul_nonneg (le_of_lt hcov) (covPenalty_nonneg X)
  constructor
  · intro h
    have hA0 : varTerm γ X = 0 := by
      have hle : varTerm γ X ≤ varTerm γ X + covWeight * covPenalty X :=
        le_add_of_nonneg_right hB
      rw [h] at hle
      exact le_antisymm hle hA
    have hB0 : covWeight * covPenalty X = 0 := by
      have hle : covWeight * covPenalty X ≤
          varTerm γ X + covWeight * covPenalty X :=
        le_add_of_nonneg_left hA
      rw [h] at hle
      exact le_antisymm hle hB
    constructor
    · intro j
      exact (varHinge_eq_zero_iff γ (var (X j))).mp
        ((varTerm_eq_zero_iff hd γ X).mp hA0 j)
    · intro j k hjk
      have hcov0 : covPenalty X = 0 :=
        (mul_eq_zero.mp hB0).resolve_left (ne_of_gt hcov)
      exact (covPenalty_eq_zero_iff X).mp hcov0 j k hjk
  · intro h
    have hA0 : varTerm γ X = 0 := by
      apply (varTerm_eq_zero_iff hd γ X).mpr
      intro j
      exact (varHinge_eq_zero_iff γ (var (X j))).mpr (h.1 j)
    have hB0 : covPenalty X = 0 :=
      (covPenalty_eq_zero_iff X).mpr h.2
    rw [hA0, hB0]
    ring

/-- 常数 collapse 被严格惩罚：所有样本相同、`γ>0` 时总损失为正。 -/
theorem constant_collapse_positive {d n : ℕ} (hd : 0 < d) (hn : 2 ≤ n)
    {γ covWeight : ℝ} (hγ : 0 < γ) (hcov : 0 ≤ covWeight)
    (a : Fin d → ℝ) :
    0 < combinedLoss γ covWeight (fun j (_ : Fin n) => a j) := by
  unfold combinedLoss
  have hvar0 : ∀ j : Fin d,
      varHinge γ (var (fun _ : Fin n => a j)) = γ ^ 2 := by
    intro j
    rw [var_const_zero hn (a j)]
    unfold varHinge
    rw [Real.sqrt_zero, sub_zero]
    have hmax : max γ 0 = γ := max_eq_left (le_of_lt hγ)
    rw [hmax]
  have hvarTerm : varTerm γ (fun j (_ : Fin n) => a j) = γ ^ 2 := by
    unfold varTerm
    rw [Finset.sum_congr rfl (fun j _ => hvar0 j)]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hdne : (d : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hd)
    field_simp [hdne]
  have hpos : 0 < varTerm γ (fun j (_ : Fin n) => a j) := by
    rw [hvarTerm]
    positivity
  have hcov_nonneg : 0 ≤ covWeight * covPenalty (fun j (_ : Fin n) => a j) :=
    mul_nonneg hcov (covPenalty_nonneg _)
  linarith

/-- `N=2`（B=1 加一行历史）的无偏方差闭式。 -/
theorem var_two (x : Fin 2 → ℝ) :
    var x = (x 0 - x 1) ^ 2 / 2 := by
  unfold var
  simp only [centered, mean]
  rw [Fin.sum_univ_two, Fin.sum_univ_two]
  norm_num
  ring

/-- `N=2` 的无偏协方差闭式。 -/
theorem cov_two (x y : Fin 2 → ℝ) :
    cov x y = (x 0 - x 1) * (y 0 - y 1) / 2 := by
  unfold cov
  simp only [centered, mean]
  rw [Fin.sum_univ_two, Fin.sum_univ_two]
  norm_num
  ring

/-- `N=2` 时方差为零当且仅当两行相同。 -/
theorem var_two_eq_zero_iff (x : Fin 2 → ℝ) :
    var x = 0 ↔ x 0 = x 1 := by
  rw [var_two]
  have htwo : (2 : ℝ) ≠ 0 := by norm_num
  rw [div_eq_zero_iff]
  constructor
  · intro h
    rcases h with hsq | htwo0
    · have hsub : x 0 - x 1 = 0 := sq_eq_zero_iff.mp hsq
      linarith
    · exact (htwo htwo0).elim
  · intro h
    left
    rw [h]
    ring

/-- 正缩放不改变零集：`(N/n) * L = 0 ↔ L = 0`。 -/
theorem scaled_eq_zero_iff {N n : ℕ} (hN : 0 < N) (hn : 0 < n)
    (L : ℝ) :
    ((N : ℝ) / (n : ℝ)) * L = 0 ↔ L = 0 := by
  have hNpos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast hN
  have hnpos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hcoef : ((N : ℝ) / (n : ℝ)) ≠ 0 :=
    div_ne_zero (ne_of_gt hNpos) (ne_of_gt hnpos)
  exact mul_eq_zero.trans (or_iff_right hcoef)

/-- §2.2.34：常数队列（方差为 0）在 `γ>√ε` 时方差 hinge 严格为正，
即“常数 q”不是 VICReg 零集。 -/
theorem const_hinge_pos {γ ε : ℝ} (h : Real.sqrt ε < γ) :
    0 < max 0 (γ - Real.sqrt ε) := by
  have hpos : 0 < γ - Real.sqrt ε := sub_pos.mpr h
  exact lt_of_lt_of_le hpos (le_max_right _ _)

end

end SampleQueueReg
