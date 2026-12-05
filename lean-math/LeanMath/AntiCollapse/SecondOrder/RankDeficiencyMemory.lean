import Mathlib
import LeanMath.AntiCollapse.SecondOrder.GroupedDispersion
import LeanMath.AntiCollapse.SecondOrder.PositionPooledSpectral

/-! # 秩亏记忆的目标、序列等权摘要与 between 秩界

对应 `math/dev.md` §2.2.14.26。这里只补有限样本实数代数：

* 秩自适应损失在显式低秩支撑上的完整零集；
* 跨序列 `W` 的秩不超过 `Σ_g min d (n_g-1) ≤ N-G`；
* `V=Σ_g C_g/n_g` 与只累加 `n_g≥2` 序列的 `V₂` 相同，且对完整序列块可加；
* 变长、按 `n_g` 加权的 `B` 秩至多 `G-1`（同时至多 `d`）；
* 一个抽象凸 EMA 混合反例：不能把分数计数代入有限并集的秩界。

不证明概率无偏性、EMA 的实际 Chan 递推、矩阵谱支撑自动存在、当前编码器参数
梯度非零、训练收敛或任何语义/收益结论。
-/

namespace RankDeficiencyMemory

open BigOperators Finset Matrix
open GroupedDispersion

noncomputable section

/-! ## 1. 秩自适应零集：迹/能量条件加强为恰有 r 个 1 -/

/-- 在固定支撑 `s`、`s.card≤r` 上，`L_r=0` 当且仅当 `s.card=r` 且 `s` 上全为 1。
这里不需要额外假设特征值非负；`T=S=r` 与平方和恒等式已经排除其他取值。 -/
theorem rankAdaptive_eq_zero_iff_ones_on {d r : ℕ}
    (lam : Fin d → ℝ) (s : Finset (Fin d))
    (hs : FiniteSampleGeometry.SupportedOn lam s) (hsr : s.card ≤ r) (hr : 0 < r) :
    FiniteSampleGeometry.rankAdaptiveSpectralLoss r lam = 0 ↔
      s.card = r ∧ ∀ i ∈ s, lam i = 1 := by
  constructor
  · intro hzero
    obtain ⟨hT, hS⟩ :=
      FiniteSampleGeometry.rankAdaptiveSpectralLoss_eq_zero_implies_trace_and_energy
        lam s hs hsr hr hzero
    have hsum_sq : ∑ i ∈ s, (lam i - 1) ^ 2 = ((s.card : ℝ) - r) := by
      have hT' : ∑ i ∈ s, lam i = r := by
        rw [← FiniteSampleGeometry.sums_eq_sum_of_supportedOn lam s hs]
        exact hT
      have hS' : ∑ i ∈ s, lam i ^ 2 = r := by
        rw [← FiniteSampleGeometry.sum_sq_eq_sum_of_supportedOn lam s hs]
        exact hS
      calc
        ∑ i ∈ s, (lam i - 1) ^ 2
            = ∑ i ∈ s, lam i ^ 2 - 2 * ∑ i ∈ s, lam i
                + ∑ _i ∈ s, (1 : ℝ) := by
          simp_rw [sub_sq]
          rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
          simp only [Finset.sum_const, nsmul_eq_mul]
          have hcross : ∑ i ∈ s, 2 * lam i * 1 = 2 * ∑ i ∈ s, lam i := by
            rw [Finset.mul_sum]
            apply Finset.sum_congr rfl
            intro i _
            ring
          rw [hcross]
          ring
        _ = (s.card : ℝ) - r := by
          rw [hS', hT']
          simp only [Finset.sum_const, nsmul_eq_mul, mul_one]
          ring
    have hnonneg : 0 ≤ ∑ i ∈ s, (lam i - 1) ^ 2 :=
      Finset.sum_nonneg (fun i _ => sq_nonneg (lam i - 1))
    have hnonneg' : 0 ≤ (s.card : ℝ) - r := by
      rw [← hsum_sq]
      exact hnonneg
    have hcard : s.card = r := by
      have hsr' : (s.card : ℝ) ≤ r := by exact_mod_cast hsr
      have hcr : (s.card : ℝ) = r := by linarith
      exact_mod_cast hcr
    have hterms : ∀ i ∈ s, (lam i - 1) ^ 2 = 0 := by
      have hsum0 : ∑ i ∈ s, (lam i - 1) ^ 2 = 0 := by
        rw [hsum_sq, hcard]
        ring
      exact (Finset.sum_eq_zero_iff_of_nonneg
        (fun i _ => sq_nonneg (lam i - 1))).mp hsum0
    refine ⟨hcard, ?_⟩
    intro i hi
    have hsquare := hterms i hi
    have hsub : lam i - 1 = 0 := by
      simpa [pow_two] using hsquare
    linarith
  · rintro ⟨hcard, hones⟩
    exact FiniteSampleGeometry.rankAdaptiveSpectralLoss_eq_zero_of_ones_on
      lam s hs hcard hones

/-! ## 2. 跨序列 `W` 的秩界 -/

/-- `groupGram` 与 `positionGram` 是同一个未缩放中心化 Gram。 -/
theorem groupGram_eq_positionGram {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ) (g : Fin G) :
    withinMatrix x g = PositionPooledSpectral.positionGram (x g) := by
  ext p q
  simp [withinMatrix, groupGram, groupMean,
    PositionPooledSpectral.positionGram, CumulativeMemory.gramOn,
    CumulativeMemory.meanVecOn, AcBufferH.meanOn,
    Finset.card_univ, Fintype.card_fin]

/-- 全部完整序列的 `W` 与把每个序列当作一个位置组的 pooled Gram 相同。 -/
theorem withinFullMatrix_eq_pooledGram {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ) :
    withinFullMatrix x Finset.univ = PositionPooledSpectral.pooledGram N x := by
  ext p q
  simp only [withinFullMatrix, within,
    PositionPooledSpectral.pooledGram, Matrix.sum_apply]
  apply Finset.sum_congr rfl
  intro g _
  exact congrFun (congrFun (groupGram_eq_positionGram x g) p) q

/-- `rank W ≤ Σ_g min d (n_g-1)`。这是逐序列秩上界之和，不声称这些方向不重叠。 -/
theorem within_rank_le_sum_min {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ) :
    Matrix.rank (withinFullMatrix x Finset.univ)
      ≤ ∑ g : Fin G, min d (N g - 1) := by
  rw [withinFullMatrix_eq_pooledGram x]
  apply (PositionPooledSpectral.pooledGram_rank_le_sum N x).trans
  apply Finset.sum_le_sum
  intro g _
  exact PositionPooledSpectral.positionGram_rank_le_residual (x g)

/-- `N-G = Σ_g(n_g-1)` 使用 Nat 截断减法；空序列也贡献 0。 -/
theorem totalN_sub_card_eq_sum_pred {G : ℕ} (N : Fin G → ℕ)
    (_hN : ∀ g, 0 < N g) :
    totalN N Finset.univ - ((Finset.univ : Finset (Fin G)).card : ℝ)
      = ∑ g : Fin G, ((N g : ℝ) - 1) := by
  unfold totalN
  rw [Finset.sum_sub_distrib]
  simp

/-- **M25.2 的 W 部分**：`rank W ≤ N-G`，同时由矩阵高度得到 `rank W≤d`。 -/
theorem within_rank_le_min_dim_N_sub_G {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ) :
    Matrix.rank (withinFullMatrix x Finset.univ)
      ≤ min d (∑ g : Fin G, (N g - 1)) := by
  apply le_min
  · simpa using Matrix.rank_le_height (withinFullMatrix x Finset.univ)
  · exact (within_rank_le_sum_min x).trans (by
      apply Finset.sum_le_sum
      intro g _
      exact min_le_right _ _)

/-! ## 3. 序列等权摘要 V 与 V₂ 相同，且可加 -/

/-- 序列等权摘要：`V=Σ_g C_g/n_g`。Lean 的除零约定使空序列项为 0。 -/
def seqWeighted {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ) (p q : Fin d) : ℝ :=
  ∑ g : Fin G, groupGram x g p q / (N g : ℝ)

/-- 只累加至少含两个 token 的序列。 -/
def seqWeighted2 {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ) (p q : Fin d) : ℝ :=
  ∑ g ∈ (Finset.univ.filter (fun g => 2 ≤ N g)),
    groupGram x g p q / (N g : ℝ)

theorem groupGram_zero_of_le_one {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ) (g : Fin G) (hg : N g ≤ 1) :
    groupGram x g = 0 := by
  have hr : Matrix.rank (withinMatrix x g) ≤ 0 := by
    rw [groupGram_eq_positionGram x g]
    exact (PositionPooledSpectral.positionGram_rank_le_residual (x g)).trans (by
      simp only [min_le_iff]
      exact Or.inr (Nat.sub_eq_zero_of_le hg |>.le))
  have hr0 : Matrix.rank (withinMatrix x g) = 0 := Nat.eq_zero_of_le_zero hr
  have hrange : LinearMap.range (withinMatrix x g).mulVecLin = ⊥ := by
    have hfin : Module.finrank ℝ (LinearMap.range (withinMatrix x g).mulVecLin) = 0 := hr0
    exact Submodule.finrank_eq_zero.mp hfin
  funext p q
  have hv : (withinMatrix x g).mulVec (Pi.single q 1) ∈ (⊥ : Submodule ℝ (Fin d → ℝ)) := by
    rw [← hrange]
    exact LinearMap.mem_range_self _ _
  have hvzero : (withinMatrix x g).mulVec (Pi.single q 1) = 0 := by simpa using hv
  have hcoord := congrFun hvzero p
  simpa [withinMatrix, Matrix.mulVec, dotProduct, Pi.single_apply] using hcoord

/-- singleton 的 `C_g=0`，所以是否把它放进分母只改变 `G/G₂`，不改变矩阵分子。 -/
theorem seqWeighted_eq_seqWeighted2 {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ) (p q : Fin d) :
    seqWeighted x p q = seqWeighted2 x p q := by
  classical
  unfold seqWeighted seqWeighted2
  rw [← Finset.sum_filter_add_sum_filter_not
    (Finset.univ : Finset (Fin G)) (fun g => 2 ≤ N g)]
  have hnot : ∑ g ∈ (Finset.univ.filter (fun g => ¬2 ≤ N g)),
      groupGram x g p q / (N g : ℝ) = 0 := by
    apply Finset.sum_eq_zero
    intro g hg
    have hle : N g ≤ 1 := by
      have hn : ¬2 ≤ N g := (Finset.mem_filter.mp hg).2
      omega
    rw [groupGram_zero_of_le_one x g hle]
    simp
  rw [hnot, add_zero]

/-- 完整序列不跨块时，`V` 对序列集合直接可加。这里用 `Fin G` 的两个不相交子集。 -/
theorem seqWeighted_union {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ)
    {s₁ s₂ : Finset (Fin G)} (hdisj : Disjoint s₁ s₂) (p q : Fin d) :
    ∑ g ∈ s₁ ∪ s₂, groupGram x g p q / (N g : ℝ) =
      (∑ g ∈ s₁, groupGram x g p q / (N g : ℝ))
      + ∑ g ∈ s₂, groupGram x g p q / (N g : ℝ) :=
  Finset.sum_union hdisj

/-! ## 4. 变长、token 加权的 between 秩至多 G-1 -/

/-- 块全局均值向量。 -/
def meanVector {G d : ℕ} (N : Fin G → ℕ)
    (μ : Fin G → Fin d → ℝ) : Fin d → ℝ :=
  fun p => blockMean N Finset.univ μ p

/-- between 矩阵的列是中心化组均值的加权线性组合。 -/
theorem between_mulVec_in_meanSpan {G d : ℕ} {N : Fin G → ℕ}
    (μ : Fin G → Fin d → ℝ) (w : Fin d → ℝ) (p : Fin d) :
    Matrix.mulVec (fun p q => between N Finset.univ μ p q) w p =
      ∑ g : Fin G, (N g : ℝ)
        * (∑ q : Fin d, (μ g q - meanVector N μ q) * w q)
        * (μ g p - meanVector N μ p) := by
  simp only [Matrix.mulVec, dotProduct, between, betweenAt, meanVector,
    Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro g _
  calc
    ∑ q : Fin d, (N g : ℝ) * (μ g p - blockMean N Finset.univ μ p)
        * (μ g q - blockMean N Finset.univ μ q) * w q
        = (∑ q : Fin d, (N g : ℝ) * (μ g q - blockMean N Finset.univ μ q) * w q)
            * (μ g p - blockMean N Finset.univ μ p) := by
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro q _
      ring
    _ = ((N g : ℝ) * ∑ q : Fin d,
          (μ g q - blockMean N Finset.univ μ q) * w q)
        * (μ g p - blockMean N Finset.univ μ p) := by
      congr 1
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro q _
      ring

/-- 所有中心化组均值张成的子空间。 -/
def centeredMeanSpan {G d : ℕ} (N : Fin G → ℕ)
    (μ : Fin G → Fin d → ℝ) : Submodule ℝ (Fin d → ℝ) :=
  Submodule.span ℝ (Set.range (fun g p => μ g p - meanVector N μ p))

theorem between_mulVec_mem_centeredMeanSpan {G d : ℕ} {N : Fin G → ℕ}
    (μ : Fin G → Fin d → ℝ) (w : Fin d → ℝ) :
    Matrix.mulVec (fun p q => between N Finset.univ μ p q) w ∈
      centeredMeanSpan N μ := by
  rw [show Matrix.mulVec (fun p q => between N Finset.univ μ p q) w =
    ∑ g : Fin G, ((N g : ℝ)
      * (∑ q : Fin d, (μ g q - meanVector N μ q) * w q))
      • (fun p => μ g p - meanVector N μ p) from by
        funext p
        simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
        exact between_mulVec_in_meanSpan μ w p]
  apply Submodule.sum_mem
  intro g _
  apply Submodule.smul_mem
  exact Submodule.subset_span ⟨g, rfl⟩

/-- 去掉一个非空组后，其余中心化组均值仍生成同一个张成空间；
加权残差和为零提供被删组的线性表示。 -/
theorem centeredMeanSpan_eq_erase {G d : ℕ} {N : Fin G → ℕ}
    (μ : Fin G → Fin d → ℝ) (g0 : Fin G) (hN0 : 0 < N g0)
    (hN : 0 < totalN N Finset.univ) :
    centeredMeanSpan N μ = Submodule.span ℝ
      (Set.range (fun g : {g : Fin G // g ≠ g0} =>
        μ g - meanVector N μ)) := by
  let v : Fin G → Fin d → ℝ := fun g p => μ g p - meanVector N μ p
  let W : Submodule ℝ (Fin d → ℝ) := Submodule.span ℝ
    (Set.range (fun g : {g : Fin G // g ≠ g0} => v g))
  have hsum : ∑ g : Fin G, (N g : ℝ) • v g = 0 := by
    ext p
    simpa [v, meanVector] using
      weighted_residual_sum_zero (N := N) Finset.univ μ hN p
  have hsplit : ∑ g : Fin G, (N g : ℝ) • v g =
      (N g0 : ℝ) • v g0 + ∑ g ∈ Finset.univ.erase g0, (N g : ℝ) • v g := by
    rw [Finset.add_sum_erase Finset.univ (fun g => (N g : ℝ) • v g)
      (Finset.mem_univ g0)]
  have hv0 : v g0 = -((N g0 : ℝ)⁻¹) •
      ∑ g ∈ Finset.univ.erase g0, (N g : ℝ) • v g := by
    have hN0ne : (N g0 : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hN0)
    have heq : (N g0 : ℝ) • v g0 =
        -∑ g ∈ Finset.univ.erase g0, (N g : ℝ) • v g := by
      have hzero : (N g0 : ℝ) • v g0
          + ∑ g ∈ Finset.univ.erase g0, (N g : ℝ) • v g = 0 := by
        rw [← hsplit]
        exact hsum
      exact eq_neg_of_add_eq_zero_left hzero
    calc
      v g0 = (N g0 : ℝ)⁻¹ • ((N g0 : ℝ) • v g0) := by
        rw [smul_smul, inv_mul_cancel₀ hN0ne, one_smul]
      _ = -((N g0 : ℝ)⁻¹) •
          ∑ g ∈ Finset.univ.erase g0, (N g : ℝ) • v g := by
        rw [heq]
        simp only [smul_neg, neg_smul]
  apply le_antisymm
  · rw [centeredMeanSpan]
    apply Submodule.span_le.mpr
    intro u hu
    obtain ⟨g, rfl⟩ := hu
    by_cases hg : g = g0
    · subst g
      change v g0 ∈ W
      rw [hv0]
      rw [neg_smul]
      apply W.neg_mem
      apply W.smul_mem
      apply Submodule.sum_mem
      intro g hg
      have hne : g ≠ g0 := by
        intro h
        exact (Finset.mem_erase.mp hg).1 h
      have hvg : v g ∈ W := Submodule.subset_span ⟨⟨g, hne⟩, rfl⟩
      exact W.smul_mem _ hvg
    · exact Submodule.subset_span ⟨⟨g, hg⟩, rfl⟩
  · apply Submodule.span_le.mpr
    intro u hu
    obtain ⟨g, rfl⟩ := hu
    exact Submodule.subset_span ⟨g.val, rfl⟩

/-- **M25.2 的 B 部分**：非空序列的全局 between 秩至多 `G-1`。 -/
theorem between_rank_le_pred_G {G d : ℕ} {N : Fin G → ℕ}
    (μ : Fin G → Fin d → ℝ) (hN : ∀ g, 0 < N g) (hG : 0 < G) :
    Matrix.rank (fun p q => between N Finset.univ μ p q) ≤ G - 1 := by
  let g0 : Fin G := ⟨0, hG⟩
  have htotal : 0 < totalN N Finset.univ := by
    unfold totalN
    exact Finset.sum_pos (fun g _ => by exact_mod_cast hN g) ⟨g0, Finset.mem_univ g0⟩
  let B : Matrix (Fin d) (Fin d) ℝ := fun p q => between N Finset.univ μ p q
  have hrange : LinearMap.range B.mulVecLin ≤ centeredMeanSpan N μ := by
    intro u hu
    obtain ⟨w, hw⟩ := LinearMap.mem_range.mp hu
    rw [← hw]
    exact between_mulVec_mem_centeredMeanSpan μ w
  have hspan_eq := centeredMeanSpan_eq_erase μ g0 (hN g0) htotal
  let E : Finset (Fin d → ℝ) := (Finset.univ : Finset (Fin G)).erase g0 |>.image
    (fun g => μ g - meanVector N μ)
  have hW_eq : Submodule.span ℝ (Set.range
      (fun g : {g : Fin G // g ≠ g0} => μ g - meanVector N μ))
      = Submodule.span ℝ (E : Set (Fin d → ℝ)) := by
    unfold E
    rw [Finset.coe_image]
    congr 1
    ext u
    simp only [Set.mem_range, Set.mem_image, Finset.coe_erase,
      Set.mem_sdiff, Set.mem_singleton_iff]
    constructor
    · rintro ⟨g, rfl⟩
      exact ⟨g.val, ⟨Finset.mem_univ _, g.property⟩, rfl⟩
    · rintro ⟨g, ⟨_, hne⟩, rfl⟩
      exact ⟨⟨g, hne⟩, rfl⟩
  have hfinrank : Module.finrank ℝ (centeredMeanSpan N μ) ≤ G - 1 := by
    rw [hspan_eq, hW_eq]
    have hcard : E.card ≤ G - 1 := by
      calc
        E.card ≤ (Finset.univ.erase g0).card := Finset.card_image_le
        _ = G - 1 := by
          rw [Finset.card_erase_of_mem (Finset.mem_univ g0),
            Finset.card_univ, Fintype.card_fin]
    exact (finrank_span_finset_le_card E).trans hcard
  change B.rank ≤ G - 1
  unfold Matrix.rank
  exact (Submodule.finrank_mono hrange).trans hfinrank

/-- between 同时受 `d` 与 `G-1` 限制。 -/
theorem between_rank_le_min_dim_pred_G {G d : ℕ} {N : Fin G → ℕ}
    (μ : Fin G → Fin d → ℝ) (hN : ∀ g, 0 < N g) (hG : 0 < G) :
    Matrix.rank (fun p q => between N Finset.univ μ p q) ≤ min d (G - 1) := by
  apply le_min
  · simpa using Matrix.rank_le_height (fun p q => between N Finset.univ μ p q)
  · exact between_rank_le_pred_G μ hN hG

/-! ## 5. EMA 分数计数不能套用有限并集的秩界 -/

/-- 抽象凸混合 witness：`nα=5/2`，但两个秩一 Gram 的等权混合可以是 `I₂`。
这不是实际 `_ema_merge` 的完整公式，只否定“用分数 `nα-1` 限制混合矩阵秩”的推理。 -/
def emaCA : Matrix (Fin 2) (Fin 2) ℝ :=
  fun p q => if p = 0 ∧ q = 0 then 2 else 0

def emaCB : Matrix (Fin 2) (Fin 2) ℝ :=
  fun p q => if p = 1 ∧ q = 1 then 2 else 0

theorem emaCA_eq : emaCA = Matrix.diagonal ![2, 0] := by
  ext p q
  fin_cases p <;> fin_cases q <;> norm_num [emaCA, Matrix.diagonal]

theorem emaCB_eq : emaCB = Matrix.diagonal ![0, 2] := by
  ext p q
  fin_cases p <;> fin_cases q <;> norm_num [emaCB, Matrix.diagonal]

/-- 抽象凸混合 witness：`nα=5/2`，但两个秩一 Gram 的等权混合可以是 `I₂`。
这不是实际 `_ema_merge` 的完整公式，只否定“用分数 `nα-1` 限制混合矩阵秩”的推理。 -/
theorem ema_fractional_count_rank_counterexample :
    let nα : ℝ := (1 - 1 / 2) * 3 + (1 / 2 : ℝ) * 2
    let Cα : Matrix (Fin 2) (Fin 2) ℝ := (1 / 2 : ℝ) • emaCA + (1 / 2 : ℝ) • emaCB
    nα = 5 / 2 ∧ nα - 1 < 2 ∧ Cα = 1 ∧ Matrix.rank Cα = 2 := by
  have hC : (1 / 2 : ℝ) • emaCA + (1 / 2 : ℝ) • emaCB
      = (1 : Matrix (Fin 2) (Fin 2) ℝ) := by
    rw [emaCA_eq, emaCB_eq]
    ext p q
    fin_cases p <;> fin_cases q <;> norm_num [Matrix.diagonal]
  refine ⟨by norm_num, by norm_num, hC, ?_⟩
  rw [hC]
  exact Matrix.rank_one

end

end RankDeficiencyMemory
