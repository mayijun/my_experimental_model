import Mathlib
import LeanMath.AntiCollapse.SecondOrder.DirectionGuidance

/-! # 有限样本几何、二阶/四阶联合边界、score 尺度与 token 离差分解

本文件是反塌缩证据规格 Task 1 的增量形式化，只使用有限维线性代数与实数有限和：

  * `n > 0` 时，中心化样本张成空间和总体协方差矩阵的秩至多 `n - 1`；
    因而 `0 < n ≤ d` 时不存在 `C = I_d`，并且存在与所有中心化样本正交的非零方向。
  * `n = 2` 时，逐维总体方差 `m2` 与四阶中心矩满足 `m4 = m2^2`；
    `m2 = 1` 强制 `m4 = 1`，与 `m4 = 3` 不相容。
  * 高斯平滑 score 的显式代数：新锚 `z + (1 + σ²) * (-z / (c + σ²))`
    在 `c = 1` 时为零；旧锚的 `c + σ² = 1` 零点一般不是 `c = 1`。
  * 显式特征值支撑集上的秩自适应谱损失：Cauchy–Schwarz 下界、非负性、
    零集的必要迹/能量条件、`r` 个 1 的充分零集，以及 `r=1` 的单点闭式。
  * 变长 token 分组的总离差平方和严格等于组内离差加组间加权离差；
    另给出逐维欧氏平方范数版本。

本文件不包含 `sorry`、`admit` 或新增公理。`n = 3,4` 的一般峰度上界、
高斯期望公式以及真实矩阵特征值计数到谱支撑的转换不在本文件中形式化。
-/

namespace FiniteSampleGeometry

open Finset BigOperators Matrix
open DirectionGuidance

/-! ## 1. 中心化样本的秩界与 `n ≤ d` 盲区 -/

/-- 所有中心化样本之和为零向量。这是秩至多 `n-1` 的线性依赖来源。 -/
theorem centeredSample_sum_zero {n d : ℕ} (z : Fin n → Fin d → ℝ) (hn : 0 < n) :
    ∑ k : Fin n, centeredSample z k = 0 := by
  let k0 : Fin n := ⟨0, hn⟩
  have hne : (Finset.univ : Finset (Fin n)).Nonempty := ⟨k0, Finset.mem_univ k0⟩
  ext p
  simp only [Finset.sum_apply, Pi.zero_apply]
  change ∑ k : Fin n, (z k p - CumulativeMemory.meanVecOn Finset.univ z p) = 0
  simpa [CumulativeMemory.meanVecOn] using
    AcBufferH.residual_sum_zero (Finset.univ : Finset (Fin n)) (fun k => z k p) hne

/-- 中心化样本张成空间的有限秩上界：去掉一个样本后，其余 `n-1` 个生成元已经足够。 -/
theorem sampleSpan_finrank_le_pred {n d : ℕ} (z : Fin n → Fin d → ℝ) (hn : 0 < n) :
    Module.finrank ℝ (sampleSpan z) ≤ n - 1 := by
  let k0 : Fin n := ⟨0, hn⟩
  let E : Finset (Fin d → ℝ) := (Finset.univ.erase k0).image (centeredSample z)
  let W : Submodule ℝ (Fin d → ℝ) := Submodule.span ℝ (E : Set (Fin d → ℝ))
  have hsplit : centeredSample z k0 + ∑ k ∈ Finset.univ.erase k0, centeredSample z k
      = ∑ k : Fin n, centeredSample z k :=
    Finset.add_sum_erase Finset.univ (centeredSample z) (Finset.mem_univ k0)
  have hk0sum : centeredSample z k0 = -∑ k ∈ Finset.univ.erase k0, centeredSample z k := by
    have hzero : centeredSample z k0 + ∑ k ∈ Finset.univ.erase k0, centeredSample z k = 0 := by
      rw [hsplit, centeredSample_sum_zero z hn]
    exact eq_neg_of_add_eq_zero_left hzero
  have hgen : ∀ k : Fin n, centeredSample z k ∈ W := by
    intro k
    by_cases hk : k = k0
    · subst k
      rw [hk0sum]
      apply Submodule.neg_mem
      apply Submodule.sum_mem
      intro i hi
      apply Submodule.subset_span
      exact Finset.mem_coe.mpr (Finset.mem_image.mpr ⟨i, hi, rfl⟩)
    · have hki : k ∈ Finset.univ.erase k0 :=
        Finset.mem_erase.mpr ⟨hk, Finset.mem_univ k⟩
      apply Submodule.subset_span
      exact Finset.mem_coe.mpr (Finset.mem_image.mpr ⟨k, hki, rfl⟩)
  have hspan_le : sampleSpan z ≤ W := by
    rw [sampleSpan]
    apply Submodule.span_le.mpr
    intro v hv
    rcases Set.mem_range.mp hv with ⟨k, rfl⟩
    exact hgen k
  have hW_le : Module.finrank ℝ W ≤ E.card := by
    simpa [W, Set.finrank] using finrank_span_finset_le_card (R := ℝ) E
  have hE_card : E.card ≤ n - 1 := by
    calc
      E.card ≤ (Finset.univ.erase k0).card := Finset.card_image_le
      _ = n - 1 := by
        rw [Finset.card_erase_of_mem (Finset.mem_univ k0), Finset.card_univ,
          Fintype.card_fin]
  exact (Submodule.finrank_mono hspan_le).trans (hW_le.trans hE_card)

/-- `DirectionGuidance.centeredSample` 与 `AntiCollapseRedundancy.center` 逐点相同。 -/
theorem centeredSample_eq_center {n d : ℕ} (z : Fin n → Fin d → ℝ) (k : Fin n) (p : Fin d) :
    centeredSample z k p = AntiCollapseRedundancy.center z k p := by
  simp [centeredSample, CumulativeMemory.meanVecOn, AcBufferH.meanOn,
    AntiCollapseRedundancy.center]

/-- 总体协方差矩阵的乘法像包含于中心化样本张成空间。 -/
theorem covariance_mulVec_in_sampleSpan {n d : ℕ}
    (z : Fin n → Fin d → ℝ) (w : Fin d → ℝ) :
    Matrix.mulVec (AntiCollapseRedundancy.covMatrix z) w ∈ sampleSpan z := by
  let C : Matrix (Fin d) (Fin d) ℝ := AntiCollapseRedundancy.covMatrix z
  let G : Matrix (Fin d) (Fin d) ℝ := CumulativeMemory.gramOn Finset.univ z
  have hG : Matrix.mulVec G w ∈ sampleSpan z := directionD_mulVec_gram_in_span z w
  have hC : C = (n : ℝ)⁻¹ • G := by
    ext p q
    change AntiCollapseRedundancy.covMatrix z p q
      = (n : ℝ)⁻¹ * CumulativeMemory.gramOn Finset.univ z p q
    unfold AntiCollapseRedundancy.covMatrix CumulativeMemory.gramOn
    have hsum : ∑ i : Fin n, AntiCollapseRedundancy.center z i p
          * AntiCollapseRedundancy.center z i q
        = ∑ i ∈ Finset.univ, (z i p - CumulativeMemory.meanVecOn Finset.univ z p)
          * (z i q - CumulativeMemory.meanVecOn Finset.univ z q) := by
      apply Finset.sum_congr rfl
      intro i _
      rw [← centeredSample_eq_center z i p, ← centeredSample_eq_center z i q]
      rfl
    rw [hsum]
    rw [div_eq_mul_inv]
    ring
  have hCw : Matrix.mulVec C w = (n : ℝ)⁻¹ • Matrix.mulVec G w := by
    calc
      Matrix.mulVec C w = Matrix.mulVec ((n : ℝ)⁻¹ • G) w :=
        congrArg (fun A : Matrix (Fin d) (Fin d) ℝ => Matrix.mulVec A w) hC
      _ = (n : ℝ)⁻¹ • Matrix.mulVec G w := Matrix.smul_mulVec _ _ _
  change Matrix.mulVec C w ∈ sampleSpan z
  rw [hCw]
  exact Submodule.smul_mem (sampleSpan z) (n : ℝ)⁻¹ hG

/-- `rank C ≤ n-1`（`n>0`，总体 `1/n` 协方差；不依赖 `d`）。 -/
theorem covariance_rank_le_pred {n d : ℕ} (z : Fin n → Fin d → ℝ) (hn : 0 < n) :
    Matrix.rank (AntiCollapseRedundancy.covMatrix z) ≤ n - 1 := by
  let C : Matrix (Fin d) (Fin d) ℝ := AntiCollapseRedundancy.covMatrix z
  have hrange_le : LinearMap.range C.mulVecLin ≤ sampleSpan z := by
    intro v hv
    obtain ⟨w, hw⟩ := LinearMap.mem_range.mp hv
    rw [← hw]
    change C.mulVec w ∈ sampleSpan z
    exact covariance_mulVec_in_sampleSpan z w
  change C.rank ≤ n - 1
  unfold Matrix.rank
  exact (Submodule.finrank_mono hrange_le).trans (sampleSpan_finrank_le_pred z hn)

/-- 完整的秩上界 `rank C ≤ min (n-1) d`。 -/
theorem covariance_rank_le_min {n d : ℕ} (z : Fin n → Fin d → ℝ) (hn : 0 < n) :
    Matrix.rank (AntiCollapseRedundancy.covMatrix z) ≤ min (n - 1) d := by
  let C : Matrix (Fin d) (Fin d) ℝ := AntiCollapseRedundancy.covMatrix z
  change C.rank ≤ min (n - 1) d
  apply le_min
  · exact covariance_rank_le_pred z hn
  · have hd : C.rank ≤ Fintype.card (Fin d) := Matrix.rank_le_card_width C
    simpa using hd

/-- `0<n≤d` 时不可能有 `C=I_d`。这包含原有 `n<d` 结论未覆盖的 `n=d` 边界。 -/
theorem isotropic_impossible_of_le_dim {n d : ℕ}
    (z : Fin n → Fin d → ℝ) (hn : 0 < n) (hnd : n ≤ d) :
    ¬ AntiCollapseRedundancy.IsIsotropic z := by
  intro hiso
  have hC : AntiCollapseRedundancy.covMatrix z
      = (1 : Matrix (Fin d) (Fin d) ℝ) := by
    ext p q
    rw [Matrix.one_apply]
    exact hiso p q
  have hrank := covariance_rank_le_pred z hn
  rw [hC] at hrank
  change Matrix.rank (1 : Matrix (Fin d) (Fin d) ℝ) ≤ n - 1 at hrank
  rw [Matrix.rank_one] at hrank
  simp only [Fintype.card_fin] at hrank
  omega

/-- `C=I_d` 的必要样本条件：`d>0` 时必须有 `d+1≤n`。
    这里使用总体协方差；样本协方差的分母不同，但秩界相同。 -/
theorem isotropic_requires_dim_add_one {n d : ℕ}
    (z : Fin n → Fin d → ℝ) (hd : 0 < d)
    (hiso : AntiCollapseRedundancy.IsIsotropic z) : d + 1 ≤ n := by
  have hn : 0 < n := by
    by_contra hn0
    have hnzero : n = 0 := Nat.eq_zero_of_not_pos hn0
    subst n
    let j : Fin d := ⟨0, hd⟩
    have h := hiso j j
    simp [AntiCollapseRedundancy.covMatrix, AntiCollapseRedundancy.center] at h
  by_contra h
  have hnd : n ≤ d := by omega
  exact isotropic_impossible_of_le_dim z hn hnd hiso

/-- 坐标求和线性映射 `y ↦ ∑ k, y k`。 -/
def coordSum (n : ℕ) : (Fin n → ℝ) →ₗ[ℝ] ℝ where
  toFun y := ∑ k, y k
  map_add' y w := by simp [Finset.sum_add_distrib]
  map_smul' c y := by simp [Finset.mul_sum]

/-- `n≤d` 时存在非零向量与所有中心化样本正交；特别地，`n=d` 仍有非零盲点。 -/
theorem small_batch_has_blind_directions_of_le {n d : ℕ}
    (z : Fin n → Fin d → ℝ) (hn : 0 < n) (hnd : n ≤ d) :
    ∃ v : Fin d → ℝ, v ≠ 0 ∧ ∀ w ∈ sampleSpan z, dot v w = 0 := by
  let T : (Fin d → ℝ) →ₗ[ℝ] (Fin n → ℝ) :=
    { toFun := fun v k => dot v (centeredSample z k)
      map_add' := by
        intro v w
        ext k
        rw [dot_add_left]
        rfl
      map_smul' := by
        intro c v
        ext k
        rw [dot_smul_left]
        rfl }
  have hT_sum : ∀ v : Fin d → ℝ, coordSum n (T v) = 0 := by
    intro v
    change ∑ k : Fin n, dot v (centeredSample z k) = 0
    have hswap : (∑ k : Fin n, dot v (centeredSample z k))
        = dot v (∑ k : Fin n, centeredSample z k) := by
      simp only [dot]
      rw [Finset.sum_comm]
      simp [Finset.mul_sum, Finset.sum_apply]
    rw [hswap, centeredSample_sum_zero z hn]
    simp [dot]
  have hrange_le_ker_sum : LinearMap.range T ≤ (coordSum n).ker := by
    intro y hy
    obtain ⟨v, hv⟩ := LinearMap.mem_range.mp hy
    rw [← hv]
    exact LinearMap.mem_ker.mpr (hT_sum v)
  have hsurj : Function.Surjective (coordSum n) := by
    intro r
    let k0 : Fin n := ⟨0, hn⟩
    refine ⟨fun k => if k = k0 then r else 0, ?_⟩
    change ∑ k : Fin n, (if k = k0 then r else 0) = r
    rw [Finset.sum_eq_single k0]
    · simp
    · intro k _ hk
      simp [hk]
    · intro hk0
      exact False.elim (hk0 (Finset.mem_univ k0))
  have hsum_range : LinearMap.range (coordSum n) = ⊤ := LinearMap.range_eq_top.mpr hsurj
  have hsum_rank := (coordSum n).finrank_range_add_finrank_ker
  rw [hsum_range, finrank_top, Module.finrank_self] at hsum_rank
  have hker_sum_rank : Module.finrank ℝ (coordSum n).ker = n - 1 := by
    have hncard : Module.finrank ℝ (Fin n → ℝ) = n := by
      simpa using Module.finrank_fintype_fun_eq_card ℝ (η := Fin n)
    rw [hncard] at hsum_rank
    omega
  have hT_range_le : Module.finrank ℝ (LinearMap.range T) ≤ n - 1 := by
    have hmono := Submodule.finrank_mono hrange_le_ker_sum
    omega
  have hrank_nullity := T.finrank_range_add_finrank_ker
  have hdcard : Module.finrank ℝ (Fin d → ℝ) = d := by
    simpa using Module.finrank_fintype_fun_eq_card ℝ (η := Fin d)
  rw [hdcard] at hrank_nullity
  have hker_pos : 0 < Module.finrank ℝ T.ker := by omega
  have hker_ne_bot : T.ker ≠ (⊥ : Submodule ℝ (Fin d → ℝ)) := by
    intro h
    rw [h] at hker_pos
    simp at hker_pos
  obtain ⟨v, hvk, hv0⟩ := Submodule.exists_mem_ne_zero_of_ne_bot hker_ne_bot
  have hv_ortho : ∀ k : Fin n, dot v (centeredSample z k) = 0 := by
    intro k
    have hvk' : T v = 0 := hvk
    exact congrFun hvk' k
  exact ⟨v, hv0, dot_ortho_iff_span.mpr hv_ortho⟩

/-! ## 2. `n=2` 的二阶—四阶联合不可达 -/

/-- 两个标量的总体方差（除以 `n=2`）。 -/
noncomputable def pairM2 (x0 x1 : ℝ) : ℝ := (x0 - x1) ^ 2 / 4

/-- 两个标量的总体四阶中心矩（除以 `n=2`）。 -/
noncomputable def pairM4 (x0 x1 : ℝ) : ℝ := (x0 - x1) ^ 4 / 16

theorem pairM4_eq_pairM2_sq (x0 x1 : ℝ) : pairM4 x0 x1 = (pairM2 x0 x1) ^ 2 := by
  unfold pairM4 pairM2
  ring

theorem n2_covMatrix_diag_eq_pairM2 {d : ℕ} (X : Fin 2 → Fin d → ℝ) (j : Fin d) :
    AntiCollapseRedundancy.covMatrix X j j = pairM2 (X 0 j) (X 1 j) := by
  unfold AntiCollapseRedundancy.covMatrix AntiCollapseRedundancy.center pairM2
  simp only [Fin.sum_univ_two]
  ring

theorem n2_fourthMoment_eq_pairM4 {d : ℕ} (X : Fin 2 → Fin d → ℝ) (j : Fin d) :
    GeneralizedSpectralAntiCollapse.fourthMoment 2 d X j = pairM4 (X 0 j) (X 1 j) := by
  unfold GeneralizedSpectralAntiCollapse.fourthMoment AntiCollapseRedundancy.center pairM4
  simp only [Fin.sum_univ_two]
  ring

/-- `n=2` 时若 `C_jj/n=1`（这里 `covMatrix` 已除以 `n`），则 `m4=1`，而非高斯目标的 `3`。 -/
theorem n2_variance_one_implies_fourthMoment_one {d : ℕ}
    (X : Fin 2 → Fin d → ℝ) (j : Fin d)
    (hvar : AntiCollapseRedundancy.covMatrix X j j = 1) :
    GeneralizedSpectralAntiCollapse.fourthMoment 2 d X j = 1 := by
  calc
    GeneralizedSpectralAntiCollapse.fourthMoment 2 d X j
        = pairM4 (X 0 j) (X 1 j) := n2_fourthMoment_eq_pairM4 X j
    _ = (pairM2 (X 0 j) (X 1 j)) ^ 2 := pairM4_eq_pairM2_sq _ _
    _ = (AntiCollapseRedundancy.covMatrix X j j) ^ 2 := by
      rw [n2_covMatrix_diag_eq_pairM2 X j]
    _ = 1 := by rw [hvar]; norm_num

/-- `n=2` 时 `m2=1` 与 `m4=3` 不可联合达到。 -/
theorem n2_variance_one_fourth_three_incompatible {d : ℕ}
    (X : Fin 2 → Fin d → ℝ) (j : Fin d) :
    ¬ (AntiCollapseRedundancy.covMatrix X j j = 1
      ∧ GeneralizedSpectralAntiCollapse.fourthMoment 2 d X j = 3) := by
  rintro ⟨hvar, hfourth⟩
  have hone := n2_variance_one_implies_fourthMoment_one X j hvar
  linarith

/-! ## 3. score 锚的 `1+σ²` 尺度修正 -/

/-- 协方差 `cI` 加方差 `σ²` 的高斯平滑最优 score（`c+σ²>0` 时定义良好）。 -/
noncomputable def noisyGaussScore (c σ z : ℝ) : ℝ := -z / (c + σ ^ 2)

/-- 修正后的锚：`z + (1+σ²)s(z)`。 -/
noncomputable def scaledScoreAnchor (c σ z : ℝ) : ℝ :=
  z + (1 + σ ^ 2) * noisyGaussScore c σ z

/-- 旧锚：`z+s(z)`。 -/
noncomputable def unscaledScoreAnchor (c σ z : ℝ) : ℝ := z + noisyGaussScore c σ z

theorem one_add_sq_pos (σ : ℝ) : 0 < 1 + σ ^ 2 := by
  nlinarith [sq_nonneg σ]

/-- 理想高斯 score、`c=1` 时，新锚对任意 `σ` 和 `z` 都为零。 -/
theorem scaledScoreAnchor_zero_at_c_one (σ z : ℝ) : scaledScoreAnchor 1 σ z = 0 := by
  unfold scaledScoreAnchor noisyGaussScore
  have hden : 1 + σ ^ 2 ≠ 0 := ne_of_gt (one_add_sq_pos σ)
  field_simp [hden]
  ring

/-- 在 `c+σ²≠0` 时，新锚可写成 `z(c-1)/(c+σ²)`。 -/
theorem scaledScoreAnchor_eq_mul_c_sub_one_div
    (c σ z : ℝ) (hden : c + σ ^ 2 ≠ 0) :
    scaledScoreAnchor c σ z = z * (c - 1) / (c + σ ^ 2) := by
  unfold scaledScoreAnchor noisyGaussScore
  field_simp [hden]
  ring

/-- `c+σ²>0`、`z≠0` 时，新锚为零当且仅当 `c=1`。 -/
theorem scaledScoreAnchor_zero_iff_c_one_of_z_ne_zero
    (c σ z : ℝ) (hden : 0 < c + σ ^ 2) (hz : z ≠ 0) :
    scaledScoreAnchor c σ z = 0 ↔ c = 1 := by
  rw [scaledScoreAnchor_eq_mul_c_sub_one_div c σ z (ne_of_gt hden)]
  rw [div_eq_zero_iff]
  constructor
  · rintro (h | h)
    · rcases mul_eq_zero.mp h with hz0 | hc1
      · exact False.elim (hz hz0)
      · linarith
    · exact False.elim ((ne_of_gt hden) h)
  · intro hc
    left
    rw [hc]
    ring

/-- 旧公式在 `c+σ²=1` 时为零；这个零点条件并不等价于 `c=1`。 -/
theorem unscaledScoreAnchor_zero_of_c_add_sq_eq_one
    (c σ z : ℝ) (h : c + σ ^ 2 = 1) : unscaledScoreAnchor c σ z = 0 := by
  unfold unscaledScoreAnchor noisyGaussScore
  have hden : c + σ ^ 2 ≠ 0 := by linarith
  rw [h]
  field_simp
  ring

/-- 特别地，`σ>0` 时旧零点 `c=1-σ²` 与 `c=1` 不同。 -/
theorem old_zero_c_not_one_of_sigma_pos (c σ : ℝ) (hσ : 0 < σ)
    (h : c + σ ^ 2 = 1) : c ≠ 1 := by
  nlinarith [sq_pos_of_pos hσ]

/-- 新尺度下，旧零点 `c=1-σ²` 对 `σ>0,z≠0` 不再给出零锚。 -/
theorem scaledScoreAnchor_nonzero_at_old_zero
    (σ z : ℝ) (hσ : 0 < σ) (hz : z ≠ 0) :
    scaledScoreAnchor (1 - σ ^ 2) σ z ≠ 0 := by
  have hden_eq : (1 - σ ^ 2) + σ ^ 2 = 1 := by ring
  have hden : (1 - σ ^ 2) + σ ^ 2 ≠ 0 := by rw [hden_eq]; norm_num
  rw [scaledScoreAnchor_eq_mul_c_sub_one_div (1 - σ ^ 2) σ z hden]
  have hσ2 : σ ^ 2 ≠ 0 := pow_ne_zero 2 (ne_of_gt hσ)
  have hzσ2 : z * ((1 - σ ^ 2) - 1) ≠ 0 := by
    have : (1 - σ ^ 2) - 1 = -(σ ^ 2) := by ring
    rw [this]
    exact mul_ne_zero hz (neg_ne_zero.mpr hσ2)
  intro hzero
  have hnum : z * ((1 - σ ^ 2) - 1) = 0 := by
    rw [div_eq_zero_iff] at hzero
    rcases hzero with h | h
    · exact h
    · exact False.elim (hden h)
  exact hzσ2 hnum

/-! ## 4. 显式低秩谱支撑上的秩自适应损失

这里的输入已经是特征值列表 `λ`，并用 `s` 显式承载至多 `r` 个可能非零的位置。
因此下列命题不依赖对称矩阵谱定理，也不把“矩阵秩 ≤ r”自动转换成特征值支撑基数；
该转换仍是矩阵接口层的证明义务。 -/

/-- `S=∑ λ_i²`、`T=∑ λ_i` 后的秩自适应谱损失
    `(S - 2T + r)/r`。矩阵版 `∑_{ij} Σ_ij²` 对对称矩阵等于 `S`，但此处直接使用谱量。 -/
noncomputable def rankAdaptiveSpectralLoss (r : ℕ) (lam : Fin d → ℝ) : ℝ :=
  ((∑ i, lam i ^ 2) - 2 * (∑ i, lam i) + r) / (r : ℝ)

/-- 均值版 full gauss：`(1/d) ∑ i (λ_i-1)²`。 -/
noncomputable def meanGaussSpectralLoss (d : ℕ) (lam : Fin d → ℝ) : ℝ :=
  (∑ i, (lam i - 1) ^ 2) / (d : ℝ)

/-- `r<d` 时 rank-adaptive 与 full gauss 只差常数缩放/平移；不需要 PSD、
低秩支撑或矩阵—特征值接口。常数项不影响任何非平凡可微点的梯度，因此
该模式本身不产生新的谱方向，只把表示/参数梯度放大 `d/r`。 -/
theorem rankAdaptiveSpectralLoss_eq_scaled_full_gauss
    {d r : ℕ} (hd : 0 < d) (hr : 0 < r) (lam : Fin d → ℝ) :
    rankAdaptiveSpectralLoss r lam =
      (d : ℝ) / (r : ℝ) * meanGaussSpectralLoss d lam + 1 - (d : ℝ) / (r : ℝ) := by
  have hd0 : (d : ℝ) ≠ 0 := by exact_mod_cast hd.ne'
  have hr0 : (r : ℝ) ≠ 0 := by exact_mod_cast hr.ne'
  unfold rankAdaptiveSpectralLoss meanGaussSpectralLoss
  simp_rw [sub_sq]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    Finset.mul_sum]
  field_simp
  abel

/-- 所有非零特征值都在 `s` 中；`s.card≤r` 是非零项至多 `r` 个的显式版本。 -/
def SupportedOn {d : ℕ} (lam : Fin d → ℝ) (s : Finset (Fin d)) : Prop :=
  ∀ i, i ∉ s → lam i = 0

theorem sums_eq_sum_of_supportedOn {d : ℕ} (lam : Fin d → ℝ)
    (s : Finset (Fin d)) (hs : SupportedOn lam s) :
    ∑ i : Fin d, lam i = ∑ i ∈ s, lam i := by
  symm
  exact Finset.sum_subset (Finset.subset_univ s) (fun i _ hi => hs i hi)

theorem sum_sq_eq_sum_of_supportedOn {d : ℕ} (lam : Fin d → ℝ)
    (s : Finset (Fin d)) (hs : SupportedOn lam s) :
    ∑ i : Fin d, lam i ^ 2 = ∑ i ∈ s, lam i ^ 2 := by
  symm
  exact Finset.sum_subset (Finset.subset_univ s) (fun i _ hi => by rw [hs i hi]; ring)

/-- Cauchy–Schwarz：`T² ≤ s.card * S ≤ r*S`。不需要非负特征值。 -/
theorem sq_sum_le_r_mul_sum_sq_of_supportedOn {d r : ℕ} (lam : Fin d → ℝ)
    (s : Finset (Fin d)) (hs : SupportedOn lam s) (hsr : s.card ≤ r) :
    (∑ i : Fin d, lam i) ^ 2 ≤ (r : ℝ) * ∑ i : Fin d, lam i ^ 2 := by
  rw [sums_eq_sum_of_supportedOn lam s hs, sum_sq_eq_sum_of_supportedOn lam s hs]
  have hcauchy := sq_sum_le_card_mul_sum_sq (s := s) (f := lam)
  have hcard : (s.card : ℝ) ≤ (r : ℝ) := by exact_mod_cast hsr
  have hsq_nonneg : 0 ≤ ∑ i ∈ s, lam i ^ 2 := by
    exact Finset.sum_nonneg (fun i _ => sq_nonneg (lam i))
  exact hcauchy.trans (mul_le_mul_of_nonneg_right hcard hsq_nonneg)

/-- `r>0` 时 `L_r ≥ (T/r-1)²`。 -/
theorem rankAdaptiveSpectralLoss_ge_sq_trace_div_sub_one {d r : ℕ}
    (lam : Fin d → ℝ) (s : Finset (Fin d)) (hs : SupportedOn lam s)
    (hsr : s.card ≤ r) (hr : 0 < r) :
    ((∑ i, lam i) / (r : ℝ) - 1) ^ 2 ≤ rankAdaptiveSpectralLoss r lam := by
  have hr0 : (r : ℝ) ≠ 0 := by exact_mod_cast hr.ne'
  have hc := sq_sum_le_r_mul_sum_sq_of_supportedOn lam s hs hsr
  have hmain : ((∑ i, lam i) - (r : ℝ)) ^ 2
      ≤ (r : ℝ) * ((∑ i, lam i ^ 2) - 2 * (∑ i, lam i) + r) := by
    nlinarith [hc, sq_nonneg (∑ i, lam i - (r : ℝ))]
  unfold rankAdaptiveSpectralLoss
  have hrpos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hleft : ((∑ i, lam i) / (r : ℝ) - 1) ^ 2
      = ((∑ i, lam i) - (r : ℝ)) ^ 2 / (r : ℝ) ^ 2 := by
    field_simp [hr0]
  rw [hleft]
  rw [div_le_div_iff₀ (sq_pos_of_ne_zero hr0) hrpos]
  have hmul := mul_le_mul_of_nonneg_right hmain hrpos.le
  calc
    ((∑ i, lam i) - (r : ℝ)) ^ 2 * (r : ℝ)
        ≤ ((r : ℝ) * ((∑ i, lam i ^ 2) - 2 * (∑ i, lam i) + r)) * (r : ℝ) := hmul
    _ = ((∑ i, lam i ^ 2) - 2 * (∑ i, lam i) + r) * (r : ℝ) ^ 2 := by ring

/-- Full gauss loss with at most `r` supported directions and `r ≤ d` has the
standard rank-deficiency floor `1 - r/d`.  This holds for every trace `T`. -/
theorem fullGaussSpectralLoss_ge_one_sub_r_div_d {d r : ℕ}
    (lam : Fin d → ℝ) (s : Finset (Fin d)) (hs : SupportedOn lam s)
    (hsr : s.card ≤ r) (hr : 0 < r) (hrd : r ≤ d) :
    1 - (r : ℝ) / d ≤ ((∑ i, lam i ^ 2) - 2 * (∑ i, lam i) + d) / d := by
  have hr0 : (r : ℝ) ≠ 0 := by exact_mod_cast hr.ne'
  have hrpos : (0 : ℝ) < r := by exact_mod_cast hr
  have hdpos : 0 < d := lt_of_lt_of_le hr hrd
  have hd0 : (d : ℝ) ≠ 0 := by exact_mod_cast hdpos.ne'
  have hc := sq_sum_le_r_mul_sum_sq_of_supportedOn lam s hs hsr
  have hmain : (r : ℝ) * ((∑ i, lam i ^ 2) - 2 * (∑ i, lam i) + r)
      ≥ ((∑ i, lam i) - r) ^ 2 := by
    nlinarith [hc, sq_nonneg (∑ i, lam i - (r : ℝ))]
  have hprod : 0 ≤ (r : ℝ) * ((∑ i, lam i ^ 2) - 2 * (∑ i, lam i) + r) :=
    (sq_nonneg _).trans hmain
  have hnum : 0 ≤ (∑ i, lam i ^ 2) - 2 * (∑ i, lam i) + r :=
    (mul_nonneg_iff_of_pos_left hrpos).mp hprod
  have hmain2 : (d : ℝ) * ((d : ℝ) - r)
      ≤ (d : ℝ) * ((∑ i, lam i ^ 2) - 2 * (∑ i, lam i) + d) := by
    have hrd' : (r : ℝ) ≤ d := by exact_mod_cast hrd
    exact mul_le_mul_of_nonneg_left (by linarith) (by exact_mod_cast hdpos.le)
  have hleft : 1 - (r : ℝ) / d = ((d : ℝ) - r) / d := by
    field_simp [hd0]
  rw [hleft]
  rw [div_le_div_iff₀ (by exact_mod_cast (lt_of_lt_of_le hr hrd))
    (by exact_mod_cast (lt_of_lt_of_le hr hrd))]
  simpa [mul_comm] using hmain2

/-- If the trace is at least `d` (as when every population standard deviation is
at least one) and `0 < r ≤ d`, full gauss has the stronger floor `d/r - 1`.
This is a static zero-set/feasibility bound, not a training-gradient theorem. -/
theorem fullGaussSpectralLoss_ge_d_div_r_sub_one_of_trace_ge_dim {d r : ℕ}
    (lam : Fin d → ℝ) (s : Finset (Fin d)) (hs : SupportedOn lam s)
    (hsr : s.card ≤ r) (hr : 0 < r) (hrd : r ≤ d)
    (hT : (d : ℝ) ≤ ∑ i, lam i) :
    (d : ℝ) / r - 1 ≤ ((∑ i, lam i ^ 2) - 2 * (∑ i, lam i) + d) / d := by
  have hr0 : (r : ℝ) ≠ 0 := by exact_mod_cast hr.ne'
  have hdpos : 0 < d := lt_of_lt_of_le hr hrd
  have hd0 : (d : ℝ) ≠ 0 := by exact_mod_cast hdpos.ne'
  have hrpos : (0 : ℝ) < r := by exact_mod_cast hr
  have hrd' : (r : ℝ) ≤ d := by exact_mod_cast hrd
  have hc := sq_sum_le_r_mul_sum_sq_of_supportedOn lam s hs hsr
  have hdr_nonneg : 0 ≤ (d : ℝ) - r := by linarith
  have hTdr : (d : ℝ) - r ≤ (∑ i, lam i) - r := by linarith
  have hsq : ((d : ℝ) - r) ^ 2 ≤ ((∑ i, lam i) - r) ^ 2 := by
    gcongr
  have hmain : (r : ℝ) * ((∑ i, lam i ^ 2) - 2 * (∑ i, lam i) + d)
      ≥ (d : ℝ) * ((d : ℝ) - r) := by
    nlinarith [hc, hsq]
  have hleft : (d : ℝ) / r - 1 = ((d : ℝ) - r) / r := by
    field_simp [hr0]
  rw [hleft]
  rw [div_le_div_iff₀ hrpos (by exact_mod_cast hdpos)]
  simpa [mul_comm] using hmain

/-- 因此 `L_r ≥ 0`。 -/
theorem rankAdaptiveSpectralLoss_nonneg {d r : ℕ}
    (lam : Fin d → ℝ) (s : Finset (Fin d)) (hs : SupportedOn lam s)
    (hsr : s.card ≤ r) (hr : 0 < r) : 0 ≤ rankAdaptiveSpectralLoss r lam := by
  exact sq_nonneg _ |>.trans (rankAdaptiveSpectralLoss_ge_sq_trace_div_sub_one lam s hs hsr hr)

/-- `L_r=0` 的必要条件：`T=r` 且 `S=r`。仅需实特征值和低支撑假设。 -/
theorem rankAdaptiveSpectralLoss_eq_zero_implies_trace_and_energy {d r : ℕ}
    (lam : Fin d → ℝ) (s : Finset (Fin d)) (hs : SupportedOn lam s)
    (hsr : s.card ≤ r) (hr : 0 < r) (hzero : rankAdaptiveSpectralLoss r lam = 0) :
    ∑ i, lam i = r ∧ ∑ i, lam i ^ 2 = r := by
  have hr0 : (r : ℝ) ≠ 0 := by exact_mod_cast hr.ne'
  have hbound := rankAdaptiveSpectralLoss_ge_sq_trace_div_sub_one lam s hs hsr hr
  rw [hzero] at hbound
  have htrace_ratio : (∑ i, lam i) / (r : ℝ) - 1 = 0 := by
    have hsq : ((∑ i, lam i) / (r : ℝ) - 1) ^ 2 = 0 := by nlinarith
    have hmul : ((∑ i, lam i) / (r : ℝ) - 1)
        * ((∑ i, lam i) / (r : ℝ) - 1) = 0 := by simpa [pow_two] using hsq
    rcases mul_eq_zero.mp hmul with hzero | hzero <;> exact hzero
  have htrace : ∑ i, lam i = r := by
    field_simp [hr0] at htrace_ratio
    linarith
  have henergy : ∑ i, lam i ^ 2 - 2 * (∑ i, lam i) + r = 0 := by
    unfold rankAdaptiveSpectralLoss at hzero
    exact (div_eq_zero_iff.mp hzero).resolve_right hr0
  refine ⟨htrace, ?_⟩
  rw [htrace] at henergy
  linarith

/-- 若恰有 `r` 个位置为 1、其余为 0，则 `L_r=0`。
    `s.card=r` 与支撑条件一起明确给出“`r` 个 1”的解释；允许 `r=0` 的空支撑。 -/
theorem rankAdaptiveSpectralLoss_eq_zero_of_ones_on {d r : ℕ}
    (lam : Fin d → ℝ) (s : Finset (Fin d)) (hs : SupportedOn lam s)
    (hcard : s.card = r) (hones : ∀ i ∈ s, lam i = 1) :
    rankAdaptiveSpectralLoss r lam = 0 := by
  have hT : ∑ i : Fin d, lam i = (r : ℝ) := by
    rw [sums_eq_sum_of_supportedOn lam s hs]
    have hsum : ∑ i ∈ s, lam i = ∑ _i ∈ s, (1 : ℝ) := by
      apply Finset.sum_congr rfl
      intro i hi
      rw [hones i hi]
    rw [hsum, Finset.sum_const, nsmul_eq_mul, hcard]
    simp
  have hS : ∑ i : Fin d, lam i ^ 2 = (r : ℝ) := by
    rw [sum_sq_eq_sum_of_supportedOn lam s hs]
    have hsum : ∑ i ∈ s, lam i ^ 2 = ∑ _i ∈ s, (1 : ℝ) := by
      apply Finset.sum_congr rfl
      intro i hi
      rw [hones i hi]
      norm_num
    rw [hsum, Finset.sum_const, nsmul_eq_mul, hcard]
    simp
  unfold rankAdaptiveSpectralLoss
  rw [hS, hT]
  have hnum : (r : ℝ) - 2 * (r : ℝ) + (r : ℝ) = 0 := by ring
  rw [hnum, zero_div]

/-- `r=1` 且唯一可能非零位置为 `i0` 时，所有其他特征值为 0，
    损失精确化为 `(λ_i0-1)²`。 -/
theorem rankAdaptiveSpectralLoss_one_eq_single_sq {d : ℕ}
    (lam : Fin d → ℝ) (i0 : Fin d) (hzero : ∀ i, i ≠ i0 → lam i = 0) :
    rankAdaptiveSpectralLoss 1 lam = (lam i0 - 1) ^ 2 := by
  let s : Finset (Fin d) := {i0}
  have hs : SupportedOn lam s := by
    intro i hi
    apply hzero i
    simpa [s] using hi
  have hT : ∑ i : Fin d, lam i = lam i0 := by
    rw [sums_eq_sum_of_supportedOn lam s hs]
    simp [s]
  have hS : ∑ i : Fin d, lam i ^ 2 = lam i0 ^ 2 := by
    rw [sum_sq_eq_sum_of_supportedOn lam s hs]
    simp [s]
  unfold rankAdaptiveSpectralLoss
  rw [hS, hT]
  ring

/-! ## 5. 变长 token 分组的 within/between 离差分解 -/

/-- 第 `i` 组有效 token 的逐坐标标量均值。`N i` 是该组有效位置数。 -/
noncomputable def tokenGroupMean {B : ℕ} {N : Fin B → ℕ}
    (x : (i : Fin B) → Fin (N i) → ℝ) (i : Fin B) : ℝ :=
  (∑ j : Fin (N i), x i j) / (N i : ℝ)

/-- 对任意共同中心 `μ`，每组中心化交叉项都为零，因此总平方和 = 组内平方和 + 组间项。
    这里不要求 `μ` 是全局均值；取全局均值正是实现使用的特例。 -/
theorem token_within_between_decomposition {B : ℕ} {N : Fin B → ℕ}
    (x : (i : Fin B) → Fin (N i) → ℝ) (μ : ℝ) (hN : ∀ i, 0 < N i) :
    ∑ i : Fin B, ∑ j : Fin (N i), (x i j - μ) ^ 2
      = (∑ i : Fin B, ∑ j : Fin (N i), (x i j - tokenGroupMean x i) ^ 2)
        + ∑ i : Fin B, (N i : ℝ) * (tokenGroupMean x i - μ) ^ 2 := by
  have hi : ∀ i : Fin B,
      ∑ j : Fin (N i), (x i j - μ) ^ 2
        = (∑ j : Fin (N i), (x i j - tokenGroupMean x i) ^ 2)
          + (N i : ℝ) * (tokenGroupMean x i - μ) ^ 2 := by
    intro i
    let j0 : Fin (N i) := ⟨0, hN i⟩
    have hne : (Finset.univ : Finset (Fin (N i))).Nonempty := ⟨j0, Finset.mem_univ j0⟩
    have hmean : tokenGroupMean x i = AcBufferH.meanOn Finset.univ (x i) := by
      simp [tokenGroupMean, AcBufferH.meanOn]
    have hres := AcBufferH.residual_sum_zero
      (Finset.univ : Finset (Fin (N i))) (x i) hne
    have hshift := CumulativeMemory.sum_sq_shift_center
      (Finset.univ : Finset (Fin (N i))) (x i) (AcBufferH.meanOn Finset.univ (x i)) μ
    rw [hres] at hshift
    have hshift' : ∑ j : Fin (N i), (x i j - μ) ^ 2
        = (∑ j : Fin (N i), (x i j - AcBufferH.meanOn Finset.univ (x i)) ^ 2)
          + (N i : ℝ) * (AcBufferH.meanOn Finset.univ (x i) - μ) ^ 2 := by
      simpa using hshift
    rw [hmean]
    exact hshift'
  calc
    ∑ i : Fin B, ∑ j : Fin (N i), (x i j - μ) ^ 2
        = ∑ i : Fin B, ((∑ j : Fin (N i), (x i j - tokenGroupMean x i) ^ 2)
            + (N i : ℝ) * (tokenGroupMean x i - μ) ^ 2) := by
          apply Finset.sum_congr rfl
          intro i _
          exact hi i
    _ = _ := Finset.sum_add_distrib

/-- 逐维欧氏平方范数 `∑ p, v p²`，避免给 `Fin d → ℝ` 额外选择内积实例。 -/
def euclideanSq {d : ℕ} (v : Fin d → ℝ) : ℝ := ∑ p : Fin d, v p ^ 2

/-- 向量版 token 组均值：每个坐标分别取组内均值。 -/
noncomputable def tokenMeanVec {B : ℕ} {N : Fin B → ℕ} {d : ℕ}
    (x : (i : Fin B) → Fin (N i) → Fin d → ℝ) (i : Fin B) : Fin d → ℝ :=
  fun p => tokenGroupMean (fun i' j => x i' j p) i

/-- 逐维欧氏范数版本的 token 总离差 = within + 按 `N_i` 加权的 between。 -/
theorem token_within_between_decomposition_euclidean {B d : ℕ} {N : Fin B → ℕ}
    (x : (i : Fin B) → Fin (N i) → Fin d → ℝ) (μ : Fin d → ℝ)
    (hN : ∀ i, 0 < N i) :
    ∑ i : Fin B, ∑ j : Fin (N i), euclideanSq (x i j - μ)
      = (∑ i : Fin B, ∑ j : Fin (N i), euclideanSq (x i j - tokenMeanVec x i))
        + ∑ i : Fin B, (N i : ℝ) * euclideanSq (tokenMeanVec x i - μ) := by
  have hp : ∀ p : Fin d,
      ∑ i : Fin B, ∑ j : Fin (N i), (x i j p - μ p) ^ 2
        = (∑ i : Fin B, ∑ j : Fin (N i), (x i j p - tokenMeanVec x i p) ^ 2)
          + ∑ i : Fin B, (N i : ℝ) * (tokenMeanVec x i p - μ p) ^ 2 := by
    intro p
    exact token_within_between_decomposition (fun i j => x i j p) (μ p) hN
  calc
    ∑ i : Fin B, ∑ j : Fin (N i), euclideanSq (x i j - μ)
        = ∑ i : Fin B, ∑ j : Fin (N i), ∑ p : Fin d, (x i j p - μ p) ^ 2 := by
          simp only [euclideanSq, Pi.sub_apply]
    _ = ∑ i : Fin B, ∑ p : Fin d, ∑ j : Fin (N i), (x i j p - μ p) ^ 2 := by
          apply Finset.sum_congr rfl
          intro i _
          exact Finset.sum_comm
    _ = ∑ p : Fin d, ∑ i : Fin B, ∑ j : Fin (N i), (x i j p - μ p) ^ 2 :=
          Finset.sum_comm
    _ = ∑ p : Fin d, ((∑ i : Fin B, ∑ j : Fin (N i),
              (x i j p - tokenMeanVec x i p) ^ 2)
            + ∑ i : Fin B, (N i : ℝ) * (tokenMeanVec x i p - μ p) ^ 2) := by
          apply Finset.sum_congr rfl
          intro p _
          exact hp p
    _ = (∑ p : Fin d, ∑ i : Fin B, ∑ j : Fin (N i),
              (x i j p - tokenMeanVec x i p) ^ 2)
          + ∑ p : Fin d, ∑ i : Fin B, (N i : ℝ)
              * (tokenMeanVec x i p - μ p) ^ 2 := Finset.sum_add_distrib
    _ = (∑ i : Fin B, ∑ j : Fin (N i), euclideanSq (x i j - tokenMeanVec x i))
          + ∑ i : Fin B, (N i : ℝ) * euclideanSq (tokenMeanVec x i - μ) := by
      have hwithin : ∑ p : Fin d, ∑ i : Fin B, ∑ j : Fin (N i),
            (x i j p - tokenMeanVec x i p) ^ 2
          = ∑ i : Fin B, ∑ j : Fin (N i), euclideanSq (x i j - tokenMeanVec x i) := by
        calc
          ∑ p : Fin d, ∑ i : Fin B, ∑ j : Fin (N i),
              (x i j p - tokenMeanVec x i p) ^ 2
              = ∑ i : Fin B, ∑ p : Fin d, ∑ j : Fin (N i),
                  (x i j p - tokenMeanVec x i p) ^ 2 := Finset.sum_comm
          _ = ∑ i : Fin B, ∑ j : Fin (N i), ∑ p : Fin d,
                  (x i j p - tokenMeanVec x i p) ^ 2 := by
                apply Finset.sum_congr rfl
                intro i _
                exact Finset.sum_comm
          _ = _ := by simp only [euclideanSq, Pi.sub_apply]
      have hbetween : ∑ p : Fin d, ∑ i : Fin B, (N i : ℝ)
            * (tokenMeanVec x i p - μ p) ^ 2
          = ∑ i : Fin B, (N i : ℝ) * euclideanSq (tokenMeanVec x i - μ) := by
        calc
          ∑ p : Fin d, ∑ i : Fin B, (N i : ℝ) * (tokenMeanVec x i p - μ p) ^ 2
              = ∑ i : Fin B, ∑ p : Fin d, (N i : ℝ)
                  * (tokenMeanVec x i p - μ p) ^ 2 := Finset.sum_comm
          _ = ∑ i : Fin B, (N i : ℝ) * ∑ p : Fin d,
                  (tokenMeanVec x i p - μ p) ^ 2 := by
                apply Finset.sum_congr rfl
                intro i _
                rw [Finset.mul_sum]
          _ = _ := by simp only [euclideanSq, Pi.sub_apply]
      rw [hwithin, hbetween]

end FiniteSampleGeometry
