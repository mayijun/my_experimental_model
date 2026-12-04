/-
# 防塌缩机制的冗余性分析（math.md §2.2.4 / §2.2.8）

本文件形式化验证当前实装的若干二阶防塌缩损失之间的**蕴含（冗余）关系**，
回答「某个机制是否可由另一个机制推导/隐含，从而可以简略」。

核心结论（均在有限 batch、纯 ℝ 代数下证明，不依赖测度论，与 EBReg.lean 风格一致）：

1. **链 1 —— gauss 严格强于 var（同空间）**：
     gauss 损失 = 0 ⟹ var 损失 = 0，但反之不成立（边际方差 v=2 时 var=0、gauss≠0）。
     ⟹ 对齐投影空间上 `align_gauss`（权重 0.3）已隐含 `align_var`（0.3）的零集约束，
        `align_var` 在最优处冗余，可删（仅保留 gauss 作对角约束）。

2. **链 2 —— 各向同性协方差 C=I 统一三者**：
     居中 batch 的协方差矩阵 C = I
       ⟺ （gauss 损失 = 0 ∧ cov 损失 = 0）   [对角全 1 ∧ 非对角全 0]
       ⟹ var 损失 = 0。
     而 EBReg `score_anchor` 的目标分布是 𝒩(0,I)，其协方差恰为 I。故：
       score_anchor 收敛到 𝒩(0,I) ⟹ C = I ⟹ var = gauss = cov = 0。
     ⟹ `score_anchor` 是「主」正则，收敛后在同一空间上**蕴含全部二阶正则**；
        var/cov/gauss 是它的二阶近似与早期（S1 门控关闭时）兜底，而非独立约束。

3. **不可过度简化（证伪反向蕴含，防误删）**：
     - gauss ⇏ cov：存在对角全 1 但非对角非零的 batch（gauss=0、cov≠0）；
     - cov  ⇏ gauss/var：常数塌缩 batch 的 C=0（cov=0）但 var=gauss=1≠0。
     故 gauss（管对角）与 cov（管非对角）**互补、不能互相替代**；唯一安全删减是
     被 gauss 蕴含的 align_var。

注：代码中 covariance_loss 用 /(n−1) 归一、variance_loss/gauss_penalty 用 /n（unbiased=False），
相差一个正常数因子，不改变任何 {· = 0} 零集，故本文件统一用 /n 总体协方差，零集结论与代码一致。
-/

import Mathlib
import LeanMath.AntiCollapse.SecondOrder.AntiCollapse
import LeanMath.AntiCollapse.SecondOrder.JEPAAntiCollapse

namespace AntiCollapseRedundancy

open AntiCollapse DistributionReg

/-! ## 1. 有限 batch 的二阶统计量定义 -/

variable {n d : ℕ}

/-- 居中：每个维度减去该维 batch 均值。batch：n 个样本 × d 维，行 = 样本。 -/
noncomputable def center (X : Fin n → Fin d → ℝ) : Fin n → Fin d → ℝ :=
  fun i j => X i j - (∑ k : Fin n, X k j) / (n : ℝ)

/-- 总体协方差矩阵 C[j1,j2] = (1/n) Σ_i (Xc i j1)(Xc i j2)。 -/
noncomputable def covMatrix (X : Fin n → Fin d → ℝ) (j1 j2 : Fin d) : ℝ :=
  (∑ i : Fin n, center X i j1 * center X i j2) / (n : ℝ)

/-- 样本协方差矩阵：与当前实现 `cov_from_moments` 的 `C/(n−1)` 同口径。
    注意：下面的 gaussLoss / covarianceLoss / 谱势桥接使用总体 `1/n`；
    两者只在非对角零集上等价，不能混用“C=I”的零点目标。 -/
noncomputable def sampleCovMatrix (X : Fin n → Fin d → ℝ) (j1 j2 : Fin d) : ℝ :=
  (∑ i : Fin n, center X i j1 * center X i j2) / ((n - 1 : ℕ) : ℝ)

/-- 中心化对加法是线性的。 -/
theorem center_add (X Y : Fin n → Fin d → ℝ) :
    center (fun i j => X i j + Y i j) = fun i j => center X i j + center Y i j := by
  funext i j
  unfold center
  simp only [Finset.sum_add_distrib]
  ring

/-- 中心化对标量乘法是线性的。 -/
theorem center_smul (t : ℝ) (X : Fin n → Fin d → ℝ) :
    center (fun i j => t * X i j) = fun i j => t * center X i j := by
  funext i j
  unfold center
  simp only [Pi.mul_apply]
  rw [← Finset.mul_sum]
  ring

/-- **精确塌缩处没有一阶协方差扰动**：若 `X` 已中心化到 0（例如所有样本完全相同），
    则沿任意方向 `V`、任意步长 `t` 扰动后，协方差恰为 `t² cov(V)`，没有 `t` 的线性项。
    因而 `C(X+tV)` 在 `t=0` 的导数为 0。这里证明的是 `dC=0`，不是 `∂ρ/∂λ`。 -/
theorem covMatrix_constant_add_smul_eq_sq (X V : Fin n → Fin d → ℝ)
    (hX : center X = 0) (t : ℝ) (j1 j2 : Fin d) :
    covMatrix (fun i j => X i j + t * V i j) j1 j2 = t ^ 2 * covMatrix V j1 j2 := by
  have hc : center (fun i j => X i j + t * V i j) = fun i j => t * center V i j := by
    rw [center_add, center_smul, hX]
    funext i j
    simp
  unfold covMatrix
  rw [hc]
  simp only [Finset.mul_sum]
  have hsum : (∑ i : Fin n, (t * center V i j1) * (t * center V i j2)) =
      t ^ 2 * ∑ i : Fin n, center V i j1 * center V i j2 := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [hsum]
  ring

/-- 上述二阶扰动公式的直接导数形式：任意矩阵元在精确塌缩路径上的一阶导数为 0。 -/
theorem covMatrix_constant_path_hasDerivAt_zero (X V : Fin n → Fin d → ℝ)
    (hX : center X = 0) (j1 j2 : Fin d) :
    HasDerivAt (fun t : ℝ => covMatrix (fun i j => X i j + t * V i j) j1 j2) 0 0 := by
  have hfun : (fun t : ℝ => covMatrix (fun i j => X i j + t * V i j) j1 j2) =
      fun t : ℝ => t ^ 2 * covMatrix V j1 j2 := by
    funext t
    exact covMatrix_constant_add_smul_eq_sq X V hX t j1 j2
  rw [hfun]
  have hd := (hasDerivAt_pow 2 (0 : ℝ)).mul_const (covMatrix V j1 j2)
  simpa using hd

/-- 总体与样本协方差只差正标量 `n/(n−1)`（n>1）。因此非对角元素是否为零不受影响，
    但若要求样本协方差为 I，则总体协方差为 `(n−1)/n • I`，不是 I。 -/
theorem sampleCovMatrix_eq_ratio_mul_population (X : Fin n → Fin d → ℝ)
    (hn : 1 < n) (j1 j2 : Fin d) :
    sampleCovMatrix X j1 j2 = (n : ℝ) / ((n - 1 : ℕ) : ℝ) * covMatrix X j1 j2 := by
  unfold sampleCovMatrix covMatrix
  have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt (Nat.lt_trans Nat.zero_lt_one hn))
  have hn1 : ((n - 1 : ℕ) : ℝ) ≠ 0 := by
    exact_mod_cast (Nat.sub_ne_zero_of_lt hn)
  field_simp [hn0, hn1]

/-- 若样本协方差为单位阵，则总体协方差为 `(n−1)/n • I`。
    这直接说明 `n−1` 与 `n` 口径下“谱势零点 = C=I”不能逐字复用。 -/
theorem populationCov_eq_scale_of_sampleCov_id (X : Fin n → Fin d → ℝ)
    (hn : 1 < n) (hid : ∀ j1 j2, sampleCovMatrix X j1 j2 = if j1 = j2 then 1 else 0) :
    ∀ j1 j2, covMatrix X j1 j2 = ((n - 1 : ℕ) : ℝ) / (n : ℝ) * (if j1 = j2 then 1 else 0) := by
  intro j1 j2
  have hr := sampleCovMatrix_eq_ratio_mul_population X hn j1 j2
  have hn0 : (n : ℝ) ≠ 0 := by
    exact_mod_cast (ne_of_gt (Nat.lt_trans Nat.zero_lt_one hn))
  have hn1 : ((n - 1 : ℕ) : ℝ) ≠ 0 := by exact_mod_cast (Nat.sub_ne_zero_of_lt hn)
  rw [hid j1 j2] at hr
  rw [hr]
  field_simp [hn0, hn1]

/-- 边际方差 v_j = C[j,j] = σ_j²（总体方差）。 -/
noncomputable def marginVar (X : Fin n → Fin d → ℝ) (j : Fin d) : ℝ :=
  covMatrix X j j

/-- 边际方差非负（平方和 / n，n > 0）。 -/
theorem marginVar_nonneg (X : Fin n → Fin d → ℝ) (j : Fin d) (hn : n ≠ 0) :
    0 ≤ marginVar X j := by
  unfold marginVar covMatrix
  have hpos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast (Nat.pos_of_ne_zero hn)
  have hsq : 0 ≤ ∑ i : Fin n, center X i j * center X i j := by
    apply Finset.sum_nonneg
    intro i _
    simpa [pow_two] using sq_nonneg (center X i j)
  exact div_nonneg hsq (le_of_lt hpos)

/-- 方差损失：(1/d) Σ_j relu(1 - σ_j)，σ_j = √v_j。对应 variance_loss。 -/
noncomputable def varianceLoss (X : Fin n → Fin d → ℝ) : ℝ :=
  (∑ j : Fin d, varPenalty (Real.sqrt (marginVar X j))) / (d : ℝ)

/-- 高斯损失：(1/d) Σ_j (σ_j² - 1)² = (1/d) Σ_j (v_j - 1)²。对应 gauss_penalty。 -/
noncomputable def gaussLoss (X : Fin n → Fin d → ℝ) : ℝ :=
  (∑ j : Fin d, gaussPenalty (Real.sqrt (marginVar X j))) / (d : ℝ)

/-- 协方差损失：(1/d) Σ_{i ≠ j} C[i,j]²。对应 covariance_loss。 -/
noncomputable def covarianceLoss (X : Fin n → Fin d → ℝ) : ℝ :=
  (∑ j1 : Fin d, ∑ j2 : Fin d, (if j1 ≠ j2 then (covMatrix X j1 j2) ^ 2 else 0)) / (d : ℝ)

/-! ## 2. 单维零集引理 -/

/-- var 单维零集：varPenalty(√v) = 0 ⟺ v ≥ 1（v ≥ 0）。 -/
theorem varPenalty_sqrt_zero_iff (v : ℝ) (hv : 0 ≤ v) :
    varPenalty (Real.sqrt v) = 0 ↔ 1 ≤ v := by
  rw [varPenalty_eq_zero_iff]
  have hsv : 0 ≤ Real.sqrt v := Real.sqrt_nonneg v
  have hsq : (Real.sqrt v) ^ 2 = v := Real.sq_sqrt hv
  constructor
  · intro h
    have h1 : (1 : ℝ) ≤ Real.sqrt v := h
    nlinarith
  · intro h
    have h1 : (1 : ℝ) ≤ Real.sqrt v := by nlinarith
    exact h1

/-- gauss 单维零集：gaussPenalty(√v) = 0 ⟺ v = 1（v ≥ 0）。 -/
theorem gaussPenalty_sqrt_zero_iff (v : ℝ) (hv : 0 ≤ v) :
    gaussPenalty (Real.sqrt v) = 0 ↔ v = 1 := by
  have hsq : (Real.sqrt v) ^ 2 = v := Real.sq_sqrt hv
  unfold gaussPenalty
  rw [hsq]
  constructor
  · intro h
    have : v - 1 = 0 := sq_eq_zero_iff.mp h
    linarith
  · intro h
    rw [h]
    ring

/-- 非负项有限和 = 0 ⟹ 每一项 = 0。 -/
theorem sum_nonneg_eq_zero {α : Type _} (s : Finset α) (f : α → ℝ)
    (hnonneg : ∀ x ∈ s, 0 ≤ f x) (hsum : ∑ x ∈ s, f x = 0) :
    ∀ x ∈ s, f x = 0 := by
  intro x hx
  exact Finset.sum_eq_zero_iff_of_nonneg hnonneg |>.mp hsum x hx

/-- (Σ f) / d = 0（d ≠ 0）⟹ Σ f = 0。用于从损失 = 0 反推分子和 = 0。 -/
theorem div_sum_eq_zero {d : ℕ} (hd : d ≠ 0) (f : Fin d → ℝ)
    (h : (∑ j : Fin d, f j) / (d : ℝ) = 0) : ∑ j : Fin d, f j = 0 := by
  have hd' : (d : ℝ) ≠ 0 := by exact_mod_cast hd
  exact (div_eq_zero_iff).mp h |>.resolve_right hd'

/-- 有限维非负项之和为 0 ⟹ 每一项为 0（直接返回 ∀ j，无 ∈ 前提，便于 apply/unify）。 -/
theorem sum_univ_nonneg_eq_zero {d : ℕ} (f : Fin d → ℝ)
    (hnonneg : ∀ j : Fin d, 0 ≤ f j) (hsum : ∑ j : Fin d, f j = 0) :
    ∀ j : Fin d, f j = 0 := by
  intro j
  exact (Finset.sum_eq_zero_iff_of_nonneg (fun x _ => hnonneg x)).mp hsum j (Finset.mem_univ j)

/-! ## 3. 主定理：各向同性协方差 C = I ⟹ 三者全为零 -/

/-- 协方差矩阵为单位阵（各向同性）：对角 = 1、非对角 = 0。 -/
def IsIsotropic (X : Fin n → Fin d → ℝ) : Prop :=
  ∀ j1 j2 : Fin d, covMatrix X j1 j2 = if j1 = j2 then 1 else 0

/-- 主定理：C = I ⟹ var 损失 = 0 ∧ gauss 损失 = 0 ∧ cov 损失 = 0。
    这是「score_anchor 目标 𝒩(0,I)（协方差 I）蕴含全部二阶正则」的形式化骨干：
    𝒩(0,I) 的协方差 = I ⟹ 本定理适用 ⟹ var/gauss/cov 同时归零。 -/
theorem isotropic_implies_all_zero (X : Fin n → Fin d → ℝ)
    (_hn : n ≠ 0) (hd : d ≠ 0) (hiso : IsIsotropic X) :
    varianceLoss X = 0 ∧ gaussLoss X = 0 ∧ covarianceLoss X = 0 := by
  have hpos_d : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (Nat.pos_of_ne_zero hd)
  have hdiag : ∀ j : Fin d, marginVar X j = 1 := by
    intro j
    have h := hiso j j
    simpa [marginVar] using h
  have hv : ∀ j : Fin d, varPenalty (Real.sqrt (marginVar X j)) = 0 := by
    intro j
    rw [hdiag j]
    have h1 : varPenalty (Real.sqrt 1) = 0 := (varPenalty_sqrt_zero_iff 1 (by norm_num)).mpr (by norm_num)
    simpa using h1
  have hg : ∀ j : Fin d, gaussPenalty (Real.sqrt (marginVar X j)) = 0 := by
    intro j
    rw [hdiag j]
    have h2 : gaussPenalty (Real.sqrt 1) = 0 := (gaussPenalty_sqrt_zero_iff 1 (by norm_num)).mpr (by norm_num)
    simpa using h2
  have hoff : ∀ j1 j2 : Fin d, j1 ≠ j2 → covMatrix X j1 j2 = 0 := by
    intro j1 j2 hne
    have h := hiso j1 j2
    rw [ite_eq_right hne] at h
    exact h
  have hcov_term : ∀ j1 j2 : Fin d, (if j1 ≠ j2 then (covMatrix X j1 j2) ^ 2 else 0) = 0 := by
    intro j1 j2
    by_cases hne : j1 ≠ j2
    · rw [ite_eq_left hne, hoff j1 j2 hne]
      ring
    · rw [ite_eq_right hne]
  have hsum_var : (∑ j : Fin d, varPenalty (Real.sqrt (marginVar X j))) = 0 := by
    rw [Finset.sum_congr rfl (fun j _ => hv j)]
    simp
  have hsum_gauss : (∑ j : Fin d, gaussPenalty (Real.sqrt (marginVar X j))) = 0 := by
    rw [Finset.sum_congr rfl (fun j _ => hg j)]
    simp
  have hsum_cov : (∑ j1 : Fin d, ∑ j2 : Fin d, (if j1 ≠ j2 then (covMatrix X j1 j2) ^ 2 else 0)) = 0 := by
    rw [Finset.sum_congr rfl (fun j1 _ => Finset.sum_congr rfl (fun j2 _ => hcov_term j1 j2))]
    simp
  exact ⟨by rw [varianceLoss, hsum_var]; ring,
         by rw [gaussLoss, hsum_gauss]; ring,
         by rw [covarianceLoss, hsum_cov]; ring⟩

/-! ## 4. 等价：gauss = 0 ∧ cov = 0 ⟺ C = I，且 ⟹ var = 0 -/

/-- 反方向：gauss = 0 ∧ cov = 0 ⟹ C = I。结合主定理得等价。 -/
theorem gauss_cov_zero_implies_isotropic (X : Fin n → Fin d → ℝ)
    (hn : n ≠ 0) (hd : d ≠ 0)
    (hg : gaussLoss X = 0) (hc : covarianceLoss X = 0) : IsIsotropic X := by
  let fg : Fin d → ℝ := fun j => gaussPenalty (Real.sqrt (marginVar X j))
  have hsum_g : (∑ j : Fin d, fg j) = 0 :=
    div_sum_eq_zero hd fg (by simpa only [gaussLoss] using hg)
  have hg_each : ∀ j : Fin d, fg j = 0 :=
    sum_univ_nonneg_eq_zero fg (fun j => gaussPenalty_nonneg (Real.sqrt (marginVar X j))) hsum_g
  have hdiag : ∀ j : Fin d, marginVar X j = 1 := by
    intro j
    exact (gaussPenalty_sqrt_zero_iff (marginVar X j) (marginVar_nonneg X j hn)).mp (hg_each j)
  let fcov : Fin d → Fin d → ℝ := fun j1 j2 => (if j1 ≠ j2 then (covMatrix X j1 j2) ^ 2 else 0)
  have hsum_c : (∑ j1 : Fin d, ∑ j2 : Fin d, fcov j1 j2) = 0 := by
    have hc' : ((∑ j1 : Fin d, ∑ j2 : Fin d, fcov j1 j2) / (d : ℝ)) = 0 := by
      simpa only [covarianceLoss] using hc
    exact div_sum_eq_zero hd (fun j1 => ∑ j2 : Fin d, fcov j1 j2) hc'
  have hnonneg_c : ∀ j1 j2 : Fin d, 0 ≤ fcov j1 j2 := by
    intro j1 j2
    unfold fcov
    by_cases h : j1 ≠ j2
    · simp [h]
      exact sq_nonneg (covMatrix X j1 j2)
    · simp [h]
  have h_inner : ∀ j1 : Fin d, (∑ j2 : Fin d, fcov j1 j2) = 0 :=
    sum_univ_nonneg_eq_zero (fun j1 => ∑ j2 : Fin d, fcov j1 j2)
      (fun j1 => Finset.sum_nonneg (fun j2 _ => hnonneg_c j1 j2)) hsum_c
  have hoff_each : ∀ j1 j2 : Fin d, j1 ≠ j2 → (covMatrix X j1 j2) ^ 2 = 0 := by
    intro j1 j2 hne
    have h_each2 : ∀ j2 : Fin d, fcov j1 j2 = 0 :=
      sum_univ_nonneg_eq_zero (fun j2 => fcov j1 j2) (fun j2 => hnonneg_c j1 j2) (h_inner j1)
    have hfc : fcov j1 j2 = (covMatrix X j1 j2) ^ 2 := by simp [fcov, hne]
    have hgoal : fcov j1 j2 = 0 := h_each2 j2
    rw [hfc] at hgoal
    exact hgoal
  have hoff : ∀ j1 j2 : Fin d, j1 ≠ j2 → covMatrix X j1 j2 = 0 := by
    intro j1 j2 hne
    exact sq_eq_zero_iff.mp (hoff_each j1 j2 hne)
  intro j1 j2
  by_cases heq : j1 = j2
  · have h1 : covMatrix X j1 j2 = marginVar X j1 := by simp [marginVar, heq]
    have h2 : (if j1 = j2 then (1 : ℝ) else 0) = 1 := by simp [heq]
    rw [h1, hdiag j1, h2]
  · have h2 : (if j1 = j2 then (1 : ℝ) else 0) = 0 := by simp [heq]
    rw [h2]
    exact hoff j1 j2 heq

/-- 等价定理：gauss = 0 ∧ cov = 0 ⟺ C = I（各向同性协方差）。
    即「对角全 1 + 非对角全 0」精确刻画各向同性协方差，是 gauss 与 cov 联合的完整目标。 -/
theorem gauss_cov_zero_iff_isotropic (X : Fin n → Fin d → ℝ)
    (hn : n ≠ 0) (hd : d ≠ 0) :
    (gaussLoss X = 0 ∧ covarianceLoss X = 0) ↔ IsIsotropic X := by
  constructor
  · rintro ⟨hg, hc⟩
    exact gauss_cov_zero_implies_isotropic X hn hd hg hc
  · intro hiso
    have ⟨_, hg, hc⟩ := isotropic_implies_all_zero X hn hd hiso
    exact ⟨hg, hc⟩

/-- 链 2 推论：C = I ⟹ var = 0（gauss 已隐含 var，故各向同性自动满足 var）。 -/
theorem isotropic_implies_var_zero (X : Fin n → Fin d → ℝ)
    (hn : n ≠ 0) (hd : d ≠ 0) (hiso : IsIsotropic X) :
    varianceLoss X = 0 :=
  (isotropic_implies_all_zero X hn hd hiso).1

/-! ## 5. 链 1：gauss = 0 ⟹ var = 0（多维聚合损失版） -/

/-- 多维聚合：gauss 损失 = 0 ⟹ var 损失 = 0。
    把 DistributionReg.gauss_zero_implies_vicreg_zero 的单维结论提升到聚合损失，
    直接对应代码中同一空间同时启用 align_gauss 与 align_var 的情形。 -/
theorem gaussLoss_zero_implies_varianceLoss_zero (X : Fin n → Fin d → ℝ)
    (hn : n ≠ 0) (hd : d ≠ 0) (hg : gaussLoss X = 0) :
    varianceLoss X = 0 := by
  let fg : Fin d → ℝ := fun j => gaussPenalty (Real.sqrt (marginVar X j))
  have hsum_g : (∑ j : Fin d, fg j) = 0 :=
    div_sum_eq_zero hd fg (by simpa [gaussLoss] using hg)
  have hg_each : ∀ j : Fin d, fg j = 0 :=
    sum_univ_nonneg_eq_zero fg (fun j => gaussPenalty_nonneg (Real.sqrt (marginVar X j))) hsum_g
  have hv_each : ∀ j : Fin d, varPenalty (Real.sqrt (marginVar X j)) = 0 := by
    intro j
    have hmv : 0 ≤ marginVar X j := marginVar_nonneg X j hn
    have heq1 : marginVar X j = 1 :=
      (gaussPenalty_sqrt_zero_iff (marginVar X j) hmv).mp (hg_each j)
    rw [heq1]
    exact (varPenalty_sqrt_zero_iff 1 (by norm_num)).mpr (by norm_num)
  have hsum_v : (∑ j : Fin d, varPenalty (Real.sqrt (marginVar X j))) = 0 := by
    rw [Finset.sum_congr rfl (fun j _ => hv_each j)]
    simp
  rw [varianceLoss, hsum_v]
  ring

/-! ## 6. 严格性反例：证伪反向蕴含（防误删） -/

/-- 显式 witness：n=2, d=1，样本为 2 和 -2（已居中）。 -/
def witnessVarNotGauss : Fin 2 → Fin 1 → ℝ :=
  fun i _ => if i = (0 : Fin 2) then 2 else -2

/-- 反例 1（具体）：该 batch 的方差损失 = 0 但高斯损失 ≠ 0。 -/
theorem var_not_imply_gauss_witness :
    varianceLoss (witnessVarNotGauss) = 0 ∧ gaussLoss (witnessVarNotGauss) ≠ 0 := by
  have hmv : marginVar witnessVarNotGauss (0 : Fin 1) = 4 := by
    simp [marginVar, covMatrix, center, witnessVarNotGauss, Fin.sum_univ_two] <;> norm_num
  have hv : varPenalty (Real.sqrt 4) = 0 :=
    (varPenalty_sqrt_zero_iff 4 (by norm_num)).mpr (by norm_num)
  have hg_ne : gaussPenalty (Real.sqrt 4) ≠ 0 := by
    unfold gaussPenalty
    rw [Real.sq_sqrt (show (0 : ℝ) ≤ 4 by norm_num)]
    norm_num
  have hsum_v : (∑ j : Fin 1, varPenalty (Real.sqrt (marginVar witnessVarNotGauss j))) = 0 := by
    rw [Fin.sum_univ_one, hmv]
    exact hv
  have hsum_g : (∑ j : Fin 1, gaussPenalty (Real.sqrt (marginVar witnessVarNotGauss j))) = 9 := by
    rw [Fin.sum_univ_one, hmv]
    unfold gaussPenalty
    rw [Real.sq_sqrt (show (0 : ℝ) ≤ 4 by norm_num)]
    norm_num
  constructor
  · rw [varianceLoss, hsum_v] <;> norm_num
  · rw [gaussLoss, hsum_g] <;> norm_num

/-- 反例 2：gauss ⇏ cov。对角全 1 但非对角非零 ⟹ gauss=0、cov≠0。
    batch：n=2, d=2，样本 (1,1) 和 (-1,-1)（已居中）。
    C = [[1,1],[1,1]]：对角 =1（gauss=0），非对角 =1（cov=1≠0）。 -/
def witnessGaussNotCov : Fin 2 → Fin 2 → ℝ :=
  fun i _ => if i = (0 : Fin 2) then 1 else -1

theorem gauss_not_imply_cov_witness :
    gaussLoss (witnessGaussNotCov) = 0 ∧ covarianceLoss (witnessGaussNotCov) ≠ 0 := by
  have hmv0 : marginVar witnessGaussNotCov (0 : Fin 2) = 1 := by
    simp [marginVar, covMatrix, center, witnessGaussNotCov, Fin.sum_univ_two] <;> norm_num
  have hmv1 : marginVar witnessGaussNotCov (1 : Fin 2) = 1 := by
    simp [marginVar, covMatrix, center, witnessGaussNotCov, Fin.sum_univ_two] <;> norm_num
  have hoff : covMatrix witnessGaussNotCov (0 : Fin 2) (1 : Fin 2) = 1 := by
    simp [covMatrix, center, witnessGaussNotCov, Fin.sum_univ_two] <;> norm_num
  have hoff' : covMatrix witnessGaussNotCov (1 : Fin 2) (0 : Fin 2) = 1 := by
    simp [covMatrix, center, witnessGaussNotCov, Fin.sum_univ_two] <;> norm_num
  have hg_each : ∀ j : Fin 2, gaussPenalty (Real.sqrt (marginVar witnessGaussNotCov j)) = 0 := by
    intro j; fin_cases j <;> simp [hmv0, hmv1, gaussPenalty] <;> norm_num
  have hsum_g : (∑ j : Fin 2, gaussPenalty (Real.sqrt (marginVar witnessGaussNotCov j))) = 0 := by
    rw [Finset.sum_congr rfl (fun j _ => hg_each j)]; simp
  have hcov_term : ∀ j1 j2 : Fin 2, (if j1 ≠ j2 then (covMatrix witnessGaussNotCov j1 j2) ^ 2 else 0) =
      (if j1 ≠ j2 then 1 else 0) := by
    intro j1 j2
    fin_cases j1 <;> fin_cases j2 <;> simp [hoff, hoff'] <;> norm_num
  have hsum_c : (∑ j1 : Fin 2, ∑ j2 : Fin 2, (if j1 ≠ j2 then (covMatrix witnessGaussNotCov j1 j2) ^ 2 else 0)) = 2 := by
    rw [Finset.sum_congr rfl (fun j1 _ => Finset.sum_congr rfl (fun j2 _ => hcov_term j1 j2))]
    simp [Fin.sum_univ_two] <;> norm_num
  constructor
  · rw [gaussLoss, hsum_g] <;> norm_num
  · rw [covarianceLoss, hsum_c] <;> norm_num

/-- 反例 3：cov ⇏ gauss / var。常数塌缩 batch 的 C = 0：cov=0 但 var=gauss=1≠0。
    batch：n=2, d=2，全 0（常数）。 -/
def witnessCovNotGauss : Fin 2 → Fin 2 → ℝ := fun _ _ => 0

theorem cov_not_imply_gauss_witness :
    covarianceLoss (witnessCovNotGauss) = 0 ∧ gaussLoss (witnessCovNotGauss) ≠ 0 := by
  have hoff : ∀ j1 j2 : Fin 2, covMatrix witnessCovNotGauss j1 j2 = 0 := by
    intro j1 j2
    have hsum : (∑ i : Fin 2, center witnessCovNotGauss i j1 * center witnessCovNotGauss i j2) = 0 := by
      simp [center, witnessCovNotGauss]
    rw [covMatrix, hsum]
    simp
  have hmv : ∀ j : Fin 2, marginVar witnessCovNotGauss j = 0 := by
    intro j
    simpa [marginVar] using hoff j j
  have h_each : ∀ j1 j2 : Fin 2,
      (if j1 ≠ j2 then (covMatrix witnessCovNotGauss j1 j2) ^ 2 else 0) = 0 := by
    intro j1 j2
    fin_cases j1 <;> fin_cases j2 <;> simp [hoff] <;> norm_num
  have hsum_c : (∑ j1 : Fin 2, ∑ j2 : Fin 2, (if j1 ≠ j2 then (covMatrix witnessCovNotGauss j1 j2) ^ 2 else 0)) = 0 := by
    rw [Finset.sum_congr rfl (fun j1 _ => Finset.sum_congr rfl (fun j2 _ => h_each j1 j2))]
    simp
  have hg_each : ∀ j : Fin 2, gaussPenalty (Real.sqrt (marginVar witnessCovNotGauss j)) = 1 := by
    intro j
    fin_cases j <;> simp [hmv, gaussPenalty] <;> norm_num
  have hsum_g : (∑ j : Fin 2, gaussPenalty (Real.sqrt (marginVar witnessCovNotGauss j))) = 2 := by
    rw [Finset.sum_congr rfl (fun j _ => hg_each j)]
    rw [Fin.sum_univ_two]
    norm_num
  constructor
  · rw [covarianceLoss, hsum_c] <;> norm_num
  · rw [gaussLoss, hsum_g] <;> norm_num

/-! ## 7. score_anchor 蕴含链的文档化推论 -/

/-- 推论（score_anchor 主正则）：EBReg score_anchor 的目标分布 𝒩(0,I) 具有**各向同性
    协方差 C = I**；由 `isotropic_implies_all_zero`，任何达到该二阶目标的 batch 自动满足
    var = gauss = cov = 0。即：当 score_anchor 在某空间收敛到 𝒩(0,I) 时，该空间上的
    全部二阶正则（方差 / 高斯 / 协方差）在最优处冗余。

    形式上我们证明确定性有限 batch 版本（C = I ⟹ 三者归零）作为骨干；
    「𝒩(0,I) 的协方差 = I」是其分布定义的二阶事实（EBReg.gaussScore = -id 即该分布的 score），
    与 EBReg.lean 一致地采用纯代数表述、不引入测度论。 -/
theorem score_anchor_target_subsumes_second_order (X : Fin n → Fin d → ℝ)
    (hn : n ≠ 0) (hd : d ≠ 0) (hiso : IsIsotropic X) :
    varianceLoss X = 0 ∧ gaussLoss X = 0 ∧ covarianceLoss X = 0 :=
  isotropic_implies_all_zero X hn hd hiso

end AntiCollapseRedundancy
