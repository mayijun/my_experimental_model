/-
# 反塌缩机制的可替代性边界 + 更一般机制：广义谱势族（Generalized Spectral Potential）

## 本文件回答 math.md §2.2.10 之后的三个问题

### Q1. 谱势族 L_ρ = Σ ρ(λᵢ) 可以替代 math.md 里哪些反塌缩机制？哪些不能？

**可以替代（同对象 = 居中 batch 经验协方差 C，零集等价或被蕴含）—— 已在上一文件证明：**
  - 方差 L_var：spectralPenalty = 0 ⟹ varianceLoss = 0
    （SpectralAntiCollapse.spectralPenalty_zero_implies_all_second_order_zero）
  - 高斯 L_gauss ∧ 协方差 L_cov：spectralPenalty = 0 ⟺ gaussLoss = 0 ∧ covarianceLoss = 0
    （SpectralAntiCollapse.spectralPenalty_zero_iff_gauss_cov_zero）
  - Bures：取 ρ = (√s−1)² 即还原 CovarianceReg.buresPenalty
    （SpectralAntiCollapse.bures_eq_spectralPenalty）
  - log-det：取 ρ = −log s，同族（更强低秩惩罚）
    （SpectralAntiCollapse.logdet_zero_at_isotropic）

**不能替代（本文件用有限 batch 纯 ℝ 代数 witness 证伪蕴含）：**
  - 全分布 / 高阶矩匹配（MMD / SIGReg / 均匀性形状 / score 高阶）：
    存在协方差 C = I（谱势零目标）但边际 4 阶矩 ≠ 3（非高斯）的 batch，
    故谱势 = 0 ⇏ 高阶矩对齐。witness：d=2, n=4 的 (±√2,0),(0,±√2)，C=I 但 m4=2。
  - 算子谱夹层 L_spec（§3.7.3）：作用对象是算子骨架 Ã_h 的谱（不是表征协方差 C），
    目标集是区间 (δ,1−γ)（不是点 {1}）；两者零集互不蕴含（见 GSP 非平凡性 witness）。
  - 锚点对比（cls-readout / gram-anchor / frozen f₀）：与冻结参考比较，不是单矩阵谱。
  - 结构 / 动力学（EMA、交叉掩码、轨迹非平凡性）：不是对某矩阵谱的损失。

### Q2. 更一般的反塌缩机制（其他机制是它的特例），GPU 友好

**广义谱势族 GSP** 把谱势族沿两个正交方向推广：
  (1) **对象**：从协方差谱 → 任意对称 PSD「健康矩阵」M 的谱
      （协方差 C / 算子骨架 Ã_h / 时延协方差 / ……）；
  (2) **目标集**：从点 {1} → 任意健康集 S ⊆ ℝ
      （点 {1} / 区间 (δ,1−γ) / 下界 [δ,∞) / ……）。

GSP 结构 (φ : ℝ→ℝ, healthy : ℝ→Prop) 满足：φ≥0、φ=0 ⟺ healthy、连续、塌缩值 0 不在
healthy 且 φ(0)>0。一般损失 L = Σᵢ φ(λᵢ(M))。

**已证特例（即「其他机制是 GSP 的特例」）：**
  - 谱势族：取 healthy s := s = 1、φ := ρ（点目标实例 pointTarget）；
    genSpectralPenalty (pointTarget sp) = spectralPenalty sp（rfl）。
  - 算子谱夹层：取 healthy s := δ ≤ s ≤ 1−γ、φ(s) := relu(δ−s)² + relu(s−(1−γ))²
    （区间实例 intervalPotential，δ>0）；这正是 §3.7.3 L_spec 的两侧推广。

**GSP 严格性（非塌缩）witness：** 点目标实例与区间实例的零集互不蕴含
（interval_zero_not_point_zero / point_zero_not_interval_zero），故 GSP 不能塌缩回
点目标谱势族——它是真推广，且算子夹层（谱势族无法替代）被它包含。

### Q3. 分类（见 math.md §2.2.11 的总表）

沿四条轴：作用对象 / 统计阶数 / 目标集 / 所防塌缩类型。本文件只形式化「对象 = 单矩阵谱」
这一可代数化的轴上的可替代性与推广；全分布、锚点、结构、动力学各列在分类表中但不属于
单矩阵谱机制，需各自的数学框架（MMD / OT / 不动点）。

GPU 友好：GSP 仍只需求一个 d×d 对称矩阵的特征值（每 batch 一次 eigvalsh 或 Newton–Schulz，
O(d³)），与谱势族 / CovarianceReg 落地口径完全一致；连续 φ 保持 §2.6 Z 连续契约。
-/

import Mathlib
import LeanMath.AntiCollapse.Spectral.SpectralAntiCollapse

open BigOperators

namespace GeneralizedSpectralAntiCollapse

open AntiCollapse (relu)

/-! ## 1. 广义谱势结构与一般损失 -/

/-- 广义谱势 (φ, healthy)：把「惩罚某健康矩阵谱偏离目标集」抽象出来。
    healthy 是目标集 S，φ 是到 S 的逐维差异：φ(s)=0 ⟺ s ∈ S。
    塌缩值 0 必在 S 之外且被严格正惩罚 ⇒ 塌缩不可能是零损失点。 -/
structure GeneralizedSpectralPotential where
  φ : ℝ → ℝ
  healthy : ℝ → Prop
  nonneg : ∀ s : ℝ, 0 ≤ φ s
  zero_iff_healthy : ∀ s : ℝ, φ s = 0 ↔ healthy s
  cont : Continuous φ
  collapse_unhealthy : ¬ healthy 0
  collapse_pos : 0 < φ 0

/-- 广义谱反塌缩损失：对健康矩阵 M 的谱 lam 逐维施加 φ 并求和。 -/
def genSpectralPenalty (gsp : GeneralizedSpectralPotential) {d : ℕ} (lam : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, gsp.φ (lam i)

/-! ## 2. 一般定理（纯 ℝ 代数，平行于谱势族） -/

/-- 广义谱损失非负。 -/
theorem gen_nonneg (gsp : GeneralizedSpectralPotential) {d : ℕ} (lam : Fin d → ℝ) :
    0 ≤ genSpectralPenalty gsp lam := by
  unfold genSpectralPenalty
  exact Finset.sum_nonneg (fun i _ => gsp.nonneg (lam i))

/-- 广义谱损失为零 ⟺ 每个特征值都在健康集内（∀ i, healthy (lam i)）。
    由非负性：和为 0 ⟹ 每项 0；再由 zero_iff_healthy。 -/
theorem gen_zero_iff_all_healthy (gsp : GeneralizedSpectralPotential) {d : ℕ} (lam : Fin d → ℝ) :
    genSpectralPenalty gsp lam = 0 ↔ ∀ i : Fin d, gsp.healthy (lam i) := by
  unfold genSpectralPenalty
  let f : Fin d → ℝ := fun i => gsp.φ (lam i)
  have hnonneg : ∀ i : Fin d, 0 ≤ f i := fun i => gsp.nonneg (lam i)
  constructor
  · intro h
    have hall : ∀ i : Fin d, f i = 0 :=
      SpectralAntiCollapse.sum_univ_nonneg_eq_zero f hnonneg h
    intro i
    exact (gsp.zero_iff_healthy (lam i)).mp (hall i)
  · intro h
    have hall : ∀ i : Fin d, f i = 0 := by
      intro i
      exact (gsp.zero_iff_healthy (lam i)).mpr (h i)
    have hsum : (∑ i : Fin d, f i) = 0 := by
      rw [Finset.sum_congr rfl (fun i _ => hall i)]
      simp
    exact hsum

/-- 低秩 / 塌缩（∃ i, λ_i = 0）⟹ 广义谱损失 ≥ φ(0) > 0。
    因为 0 不在健康集，塌缩特征值被严格正惩罚。 -/
theorem gen_collapse_lower_bound (gsp : GeneralizedSpectralPotential) {d : ℕ} (lam : Fin d → ℝ)
    (hcollapse : ∃ i : Fin d, lam i = 0) :
    gsp.φ 0 ≤ genSpectralPenalty gsp lam := by
  rcases hcollapse with ⟨i0, hi0⟩
  unfold genSpectralPenalty
  have hterm : gsp.φ (lam i0) = gsp.φ 0 := by rw [hi0]
  have hle : gsp.φ (lam i0) ≤ ∑ i : Fin d, gsp.φ (lam i) :=
    Finset.single_le_sum (fun i _ => gsp.nonneg (lam i)) (Finset.mem_univ i0)
  rw [hterm] at hle
  exact hle

/-- 塌缩 ⟹ 广义谱损失严格正（塌缩解不可能是零损失点）。 -/
theorem gen_collapse_strict_pos (gsp : GeneralizedSpectralPotential) {d : ℕ} (lam : Fin d → ℝ)
    (hcollapse : ∃ i : Fin d, lam i = 0) :
    0 < genSpectralPenalty gsp lam := by
  have hlb : gsp.φ 0 ≤ genSpectralPenalty gsp lam :=
    gen_collapse_lower_bound gsp lam hcollapse
  exact lt_of_lt_of_le gsp.collapse_pos hlb

/-- 全部塌缩（∀ i, λ_i = 0）⟹ 损失 = d · φ(0) > 0。 -/
theorem gen_full_collapse (gsp : GeneralizedSpectralPotential) {d : ℕ}
    (lam : Fin d → ℝ) (hall : ∀ i : Fin d, lam i = 0) :
    genSpectralPenalty gsp lam = (d : ℝ) * gsp.φ 0 := by
  unfold genSpectralPenalty
  have heach : ∀ i : Fin d, gsp.φ (lam i) = gsp.φ 0 := by
    intro i; rw [hall i]
  rw [Finset.sum_congr rfl (fun i _ => heach i)]
  simp [Finset.sum_const]

/-! ## 3. 特例 A：点目标 —— 原谱势族是 GSP 的特例 -/

/-- 点目标实例：healthy s := s = 1，φ := sp.ρ。
    这恰好是 SpectralAntiCollapse.SpectralPotential 的结构，故原谱势族 ⊆ GSP。 -/
def pointTarget (sp : SpectralAntiCollapse.SpectralPotential) : GeneralizedSpectralPotential where
  φ := sp.ρ
  healthy := fun s => s = 1
  nonneg := sp.nonneg
  zero_iff_healthy := sp.zero_iff_one
  cont := sp.cont
  collapse_unhealthy := by norm_num  -- ¬ (0 = 1)
  collapse_pos := sp.collapse_pos

/-- 点目标实例的广义损失 = 原谱损失（逐字相等）。即谱势族是 GSP 的一个截面。 -/
theorem pointTarget_eq_spectral (sp : SpectralAntiCollapse.SpectralPotential) {d : ℕ}
    (lam : Fin d → ℝ) :
    genSpectralPenalty (pointTarget sp) lam = SpectralAntiCollapse.spectralPenalty sp lam := by
  rfl

/-! ## 4. 特例 B：区间目标 —— 算子谱夹层（§3.7.3 L_spec）是 GSP 的特例 -/

/-- 小引理：relu x = 0 ⟺ x ≤ 0。 -/
lemma relu_zero_iff_nonpos (x : ℝ) : relu x = 0 ↔ x ≤ 0 := by
  unfold relu
  by_cases h : x ≤ 0
  · rw [show (max x 0 : ℝ) = 0 from by rw [max_eq_right h]]
    simp [h]
  · have h' : 0 < x := by linarith
    rw [show (max x 0 : ℝ) = x from by rw [max_eq_left (by linarith)]]
    constructor
    · intro h2; linarith
    · intro h2; linarith

/-- 小引理：relu 非负。 -/
lemma relu_nonneg (x : ℝ) : 0 ≤ relu x := by
  unfold relu
  exact le_max_right _ _

/-- 小引理：relu 连续（max 连续）。 -/
lemma relu_cont : Continuous relu := by
  unfold relu
  have hconst : Continuous (fun (_ : ℝ) => (0 : ℝ)) := continuous_const
  exact continuous_id.max hconst

/-- 区间目标实例：healthy s := δ ≤ s ∧ s ≤ 1−γ，
    φ(s) := relu(δ−s)² + relu(s−(1−γ))²。
    这是 §3.7.3 算子谱夹层 L_spec = relu(‖Ã‖₂−(1−γ))² 的「两侧」推广（同时加下界 δ，
    封死 Ã→0）。参数 δ>0 保证塌缩值 0 被惩罚（φ(0)=δ²>0），与 math.md 的谱夹层口径一致。 -/
def intervalPotential (δ γ : ℝ) (hδ_pos : 0 < δ) (hδ_lt : δ < 1 - γ) :
    GeneralizedSpectralPotential where
  φ := fun s => (relu (δ - s)) ^ 2 + (relu (s - (1 - γ))) ^ 2
  healthy := fun s => δ ≤ s ∧ s ≤ 1 - γ
  nonneg := by
    intro s
    have h1 : 0 ≤ (relu (δ - s)) ^ 2 := sq_nonneg _
    have h2 : 0 ≤ (relu (s - (1 - γ))) ^ 2 := sq_nonneg _
    linarith
  zero_iff_healthy := by
    intro s
    have hsq1 : (relu (δ - s)) ^ 2 = 0 ↔ relu (δ - s) = 0 := sq_eq_zero_iff
    have hsq2 : (relu (s - (1 - γ))) ^ 2 = 0 ↔ relu (s - (1 - γ)) = 0 := sq_eq_zero_iff
    have h1 : relu (δ - s) = 0 ↔ δ - s ≤ 0 := relu_zero_iff_nonpos (δ - s)
    have h2 : relu (s - (1 - γ)) = 0 ↔ s - (1 - γ) ≤ 0 := relu_zero_iff_nonpos (s - (1 - γ))
    have hsum : (relu (δ - s)) ^ 2 + (relu (s - (1 - γ))) ^ 2 = 0 ↔
        (relu (δ - s)) ^ 2 = 0 ∧ (relu (s - (1 - γ))) ^ 2 = 0 := by
      have ha : 0 ≤ (relu (δ - s)) ^ 2 := sq_nonneg _
      have hb : 0 ≤ (relu (s - (1 - γ))) ^ 2 := sq_nonneg _
      constructor
      · intro h; exact ⟨by nlinarith, by nlinarith⟩
      · rintro ⟨h3, h4⟩; linarith
    simpa [hsq1, hsq2, h1, h2] using hsum
  cont := by
    have hcr : Continuous relu := relu_cont
    have hcδ : Continuous (fun (_ : ℝ) => δ) := continuous_const
    have hc1mγ : Continuous (fun (_ : ℝ) => 1 - γ) := continuous_const
    have h1 : Continuous (fun s : ℝ => relu (δ - s)) :=
      hcr.comp (hcδ.sub continuous_id)
    have h2 : Continuous (fun s : ℝ => relu (s - (1 - γ))) :=
      hcr.comp (continuous_id.sub hc1mγ)
    exact (h1.pow 2).add (h2.pow 2)
  collapse_unhealthy := by
    intro h
    have hle : δ ≤ (0 : ℝ) := h.1
    linarith
  collapse_pos := by
    have hγ_lt_one : γ < 1 := by linarith
    have h1 : relu (δ - (0 : ℝ)) = δ := by
      rw [show (δ - (0 : ℝ)) = δ by ring]
      unfold relu
      rw [max_eq_left (by linarith)]
    have h2 : relu ((0 : ℝ) - (1 - γ)) = 0 := by
      rw [show ((0 : ℝ) - (1 - γ)) = -(1 - γ) by ring]
      rw [relu_zero_iff_nonpos]
      <;> linarith
    rw [h1, h2]
    have hsq : 0 < δ ^ 2 := by nlinarith
    linarith

/-! ## 5. GSP 严格性（非塌缩）：点目标与区间目标零集互不蕴含

这证明两件事：
  (i)  GSP 是真推广（不能塌缩回点目标谱势族）；
  (ii) 谱势族（点目标）**无法替代**算子谱夹层（区间目标）—— 反之亦然。
取 δ = 0.05, γ = 0.10（健康区间 (0.05, 0.90)），中点 m = 0.475。 -/

/-- 区间实例（δ=0.05, γ=0.10）。 -/
def sandwich0510 : GeneralizedSpectralPotential :=
  intervalPotential (0.05 : ℝ) (0.10 : ℝ) (by norm_num) (by norm_num)

/-- 点目标实例（谱高斯 ρ(s)=(s−1)²）。 -/
def pointGauss : GeneralizedSpectralPotential :=
  pointTarget SpectralAntiCollapse.gaussSpectralPotential

/-- 小引理：x ≤ 0 ⇒ relu x = 0。 -/
lemma relu_eq_zero_of_nonpos {x : ℝ} (h : x ≤ 0) : relu x = 0 :=
  (relu_zero_iff_nonpos x).mpr h

/-- 小引理：0 ≤ x ⇒ relu x = x。 -/
lemma relu_eq_self_of_nonneg {x : ℝ} (h : 0 ≤ x) : relu x = x := by
  unfold relu
  rw [max_eq_left h]

/-- 一维（d=1）时广义损失就是单点 φ(λ₀)。 -/
lemma genSpectralPenalty_one (gsp : GeneralizedSpectralPotential) (lam : Fin 1 → ℝ) :
    genSpectralPenalty gsp lam = gsp.φ (lam 0) := by
  unfold genSpectralPenalty
  rw [Fin.sum_univ_one]

/-- witness (d=1, λ=0.475)：区间损失 = 0（0.475 ∈ [0.05,0.90]），
    但点目标（谱高斯）损失 = (0.475−1)² ≠ 0。
    ⟹ 算子夹层零损失 ⇏ 谱势族零损失。 -/
theorem interval_zero_not_point_zero :
    ∃ (d : ℕ) (lam : Fin d → ℝ),
      genSpectralPenalty sandwich0510 lam = 0 ∧
      genSpectralPenalty pointGauss lam ≠ 0 := by
  let lam : Fin 1 → ℝ := fun (_ : Fin 1) => (0.475 : ℝ)
  use 1, lam
  have ha : relu ((0.05 : ℝ) - (0.475 : ℝ)) = 0 := relu_eq_zero_of_nonpos (by norm_num)
  have hb : relu ((0.475 : ℝ) - (1 - (0.10 : ℝ))) = 0 := relu_eq_zero_of_nonpos (by norm_num)
  have h1 : genSpectralPenalty sandwich0510 lam = 0 := by
    rw [genSpectralPenalty_one]
    have hφ : sandwich0510.φ (lam 0) =
        (relu ((0.05 : ℝ) - (0.475 : ℝ))) ^ 2 +
        (relu ((0.475 : ℝ) - (1 - (0.10 : ℝ)))) ^ 2 := by rfl
    rw [hφ, ha, hb] <;> norm_num
  have h2 : genSpectralPenalty pointGauss lam ≠ 0 := by
    rw [genSpectralPenalty_one]
    unfold pointGauss pointTarget SpectralAntiCollapse.gaussSpectralPotential
      SpectralAntiCollapse.gaussSpectralρ
    ring_nf
    <;> norm_num
  exact ⟨h1, h2⟩

/-- witness (d=1, λ=1)：点目标（谱高斯）损失 = 0，
    但区间损失 = relu(1−0.90)² = 0.01 ≠ 0（1 ∉ [0.05,0.90]）。
    ⟹ 谱势族零损失 ⇏ 算子夹层零损失。
    合起来：谱势族与算子夹层零集互不蕴含，二者都被 GSP 包含 ⇒ GSP 真推广。 -/
theorem point_zero_not_interval_zero :
    ∃ (d : ℕ) (lam : Fin d → ℝ),
      genSpectralPenalty pointGauss lam = 0 ∧
      genSpectralPenalty sandwich0510 lam ≠ 0 := by
  let lam : Fin 1 → ℝ := fun (_ : Fin 1) => (1 : ℝ)
  use 1, lam
  have hpoint_zero : genSpectralPenalty pointGauss lam = 0 := by
    unfold pointGauss
    rw [pointTarget_eq_spectral]
    exact (SpectralAntiCollapse.gaussSpectralPenalty_zero_iff_isotropic lam).mpr
      (by intro i; fin_cases i; rfl)
  have ha : relu ((0.05 : ℝ) - (1 : ℝ)) = 0 := relu_eq_zero_of_nonpos (by norm_num)
  have hb : relu ((1 : ℝ) - (1 - (0.10 : ℝ))) = (1 : ℝ) - (1 - (0.10 : ℝ)) :=
    relu_eq_self_of_nonneg (by norm_num)
  have hinterval_ne : genSpectralPenalty sandwich0510 lam ≠ 0 := by
    rw [genSpectralPenalty_one]
    have hφ : sandwich0510.φ (lam 0) =
        (relu ((0.05 : ℝ) - (1 : ℝ))) ^ 2 +
        (relu ((1 : ℝ) - (1 - (0.10 : ℝ)))) ^ 2 := by rfl
    rw [hφ, ha, hb] <;> norm_num
  exact ⟨hpoint_zero, hinterval_ne⟩

/-! ## 6. 谱势族（乃至 GSP 单矩阵谱）无法替代：全分布 / 高阶矩匹配

谱势族的零目标是「协方差 C = I」（二阶）。但 C = I 并不强制分布的高阶矩对齐高斯：
存在 C = I 但边际 4 阶矩 ≠ 3（非高斯）的有限 batch。witness：d=2, n=4 的
(±√2, 0), (0, ±√2) —— 协方差恰为 I，但 m4 = (1/4)(4+4) = 2 ≠ 3。
故「谱势 = 0」⇏「高阶矩 / 全分布匹配 = 0」——单矩阵谱机制的表达力止于二阶。 -/

open AntiCollapseRedundancy (covMatrix center IsIsotropic gaussLoss covarianceLoss varianceLoss)

/-- 边际 4 阶矩（有限 batch）：m4ⱼ = (1/n) Σᵢ (center X i j)⁴。 -/
noncomputable def fourthMoment (n d : ℕ) (X : Fin n → Fin d → ℝ) (j : Fin d) : ℝ :=
  (∑ i : Fin n, (center X i j) ^ 4) / (n : ℝ)

/-- 高阶矩残差：Σⱼ (m4ⱼ − 3)²。𝒩(0,1) 的边际 4 阶矩 = 3，故残差 = 0 是全分布匹配的
    必要条件；它只约束高阶矩，是二阶（协方差=I）族无法表达的量。 -/
noncomputable def kurtosisResidual (n d : ℕ) (X : Fin n → Fin d → ℝ) : ℝ :=
  ∑ j : Fin d, (fourthMoment n d X j - 3) ^ 2

/-- witness：d=2, n=4，四点 (±√2, 0), (0, ±√2)。 -/
noncomputable def witnessIsoNonGaussian : Fin 4 → Fin 2 → ℝ :=
  fun i j =>
    if i = (0 : Fin 4) then (if j = (0 : Fin 2) then Real.sqrt 2 else 0)
    else if i = (1 : Fin 4) then (if j = (0 : Fin 2) then -(Real.sqrt 2) else 0)
    else if i = (2 : Fin 4) then (if j = (0 : Fin 2) then 0 else Real.sqrt 2)
    else (if j = (0 : Fin 2) then 0 else -(Real.sqrt 2))

/-- 该 witness 协方差 = I（各向同性）—— 谱势族 / 二阶族的零目标成立。 -/
theorem witness_isotropic : IsIsotropic witnessIsoNonGaussian := by
  have hsqrt2_sq : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  intro j1 j2
  fin_cases j1 <;> fin_cases j2
  <;> simp [IsIsotropic, covMatrix, center, witnessIsoNonGaussian, Fin.sum_univ_four, hsqrt2_sq]
  <;> ring_nf
  <;> norm_num

/-- 该 witness 边际 4 阶矩 = 2（≠ 3），故高阶矩残差 = 2 > 0。 -/
theorem witness_kurtosis_pos : 0 < kurtosisResidual 4 2 witnessIsoNonGaussian := by
  have hsqrt2_sq : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hsqrt2_4 : (Real.sqrt 2) ^ 4 = 4 := by
    calc
      (Real.sqrt 2) ^ 4 = ((Real.sqrt 2) ^ 2) ^ 2 := by ring
      _ = 2 ^ 2 := by rw [hsqrt2_sq]
      _ = 4 := by norm_num
  have hfm0 : fourthMoment 4 2 witnessIsoNonGaussian (0 : Fin 2) = 2 := by
    unfold fourthMoment
    simp [center, witnessIsoNonGaussian, Fin.sum_univ_four, hsqrt2_sq, hsqrt2_4]
    <;> ring_nf
    <;> simp [hsqrt2_sq, hsqrt2_4]
    <;> norm_num
  have hfm1 : fourthMoment 4 2 witnessIsoNonGaussian (1 : Fin 2) = 2 := by
    unfold fourthMoment
    simp [center, witnessIsoNonGaussian, Fin.sum_univ_four, hsqrt2_sq, hsqrt2_4]
    <;> ring_nf
    <;> simp [hsqrt2_sq, hsqrt2_4]
    <;> norm_num
  unfold kurtosisResidual
  rw [Fin.sum_univ_two, hfm0, hfm1]
  <;> norm_num

/-- 主结论：存在 batch 满足谱势族零目标（协方差各向同性 ⇒ 谱损失 = 0），
    但其高阶矩残差严格为正。
    ⟹ 谱势族（乃至任何单矩阵谱机制）**无法替代**全分布 / 高阶矩匹配；
    全分布匹配（MMD / SIGReg / score 高阶）是谱势族向高阶的严格超越。 -/
theorem spectral_family_cannot_substitute_higher_moment :
    ∃ (X : Fin 4 → Fin 2 → ℝ) (lam : Fin 2 → ℝ),
      SpectralAntiCollapse.spectralPenalty
        SpectralAntiCollapse.gaussSpectralPotential lam = 0 ∧
      0 < kurtosisResidual 4 2 X ∧
      IsIsotropic X := by
  let X : Fin 4 → Fin 2 → ℝ := witnessIsoNonGaussian
  let lam : Fin 2 → ℝ := fun _ => (1 : ℝ)
  have hiso : IsIsotropic X := witness_isotropic
  have hn : (4 : ℕ) ≠ 0 := by decide
  have hd : (2 : ℕ) ≠ 0 := by decide
  let covM : Matrix (Fin 2) (Fin 2) ℝ :=
    SpectralAntiCollapse.covMatrixAsMatrix X
  have hcov_one : covM = 1 :=
    (SpectralAntiCollapse.covMatrix_eq_one_iff_isotropic X).mpr hiso
  have hdiag : SpectralAntiCollapse.Diagonalizable covM lam := by
    letI : Invertible (1 : Matrix (Fin 2) (Fin 2) ℝ) := invertibleOne
    have hdiag1 : Matrix.diagonal lam = (1 : Matrix (Fin 2) (Fin 2) ℝ) := by
      ext i j
      simp [lam, Matrix.diagonal_apply, Matrix.one_apply]
      <;> fin_cases i <;> fin_cases j <;> simp
    refine' ⟨1, ⟨inferInstance⟩, _⟩
    have hmul : (1 : Matrix (Fin 2) (Fin 2) ℝ) * (1 : Matrix (Fin 2) (Fin 2) ℝ) *
          (1 : Matrix (Fin 2) (Fin 2) ℝ)⁻¹ = (1 : Matrix (Fin 2) (Fin 2) ℝ) := by
      calc
        (1 : Matrix (Fin 2) (Fin 2) ℝ) * (1 : Matrix (Fin 2) (Fin 2) ℝ) *
            (1 : Matrix (Fin 2) (Fin 2) ℝ)⁻¹
          = (1 : Matrix (Fin 2) (Fin 2) ℝ) * (1 : Matrix (Fin 2) (Fin 2) ℝ)⁻¹ := by
            rw [Matrix.one_mul]
        _ = (1 : Matrix (Fin 2) (Fin 2) ℝ) := Matrix.mul_inv_of_invertible (A := (1 : Matrix (Fin 2) (Fin 2) ℝ))
    calc
      covM
        = (1 : Matrix (Fin 2) (Fin 2) ℝ) := hcov_one
      _ = (1 : Matrix (Fin 2) (Fin 2) ℝ) * (1 : Matrix (Fin 2) (Fin 2) ℝ) *
            (1 : Matrix (Fin 2) (Fin 2) ℝ)⁻¹ := hmul.symm
      _ = (1 : Matrix (Fin 2) (Fin 2) ℝ) * Matrix.diagonal lam *
            (1 : Matrix (Fin 2) (Fin 2) ℝ)⁻¹ := by rw [← hdiag1]
  have ⟨hg, hc⟩ := (AntiCollapseRedundancy.gauss_cov_zero_iff_isotropic X hn hd).mpr hiso
  have hsp_zero : SpectralAntiCollapse.spectralPenalty
      SpectralAntiCollapse.gaussSpectralPotential lam = 0 :=
    (SpectralAntiCollapse.spectralPenalty_zero_iff_gauss_cov_zero
      SpectralAntiCollapse.gaussSpectralPotential X hn hd lam hdiag).mpr ⟨hg, hc⟩
  exact ⟨X, lam, hsp_zero, witness_kurtosis_pos, hiso⟩

end GeneralizedSpectralAntiCollapse
