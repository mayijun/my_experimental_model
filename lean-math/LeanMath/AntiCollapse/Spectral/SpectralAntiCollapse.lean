/-
# 一般反塌缩机制：谱势族（Spectral Potential Family）—— 把现行所有二阶 / 谱反塌缩正则统一为特例

## 动机（对照 math.md §2.2.8 的「塌缩共性根因」）

math.md §2.2.8 把所有塌缩归结为一句话：*模型找到一个使损失为零、却不携带输入信息的平凡解*。
代数上，这种退化总可以通过**居中 batch 的经验协方差矩阵 C = (1/n) X^T X 的谱**检测：

  - 常数塌缩   ⟹ C = 0        ⟹ 全部特征值 λ_i = 0
  - 低秩塌缩   ⟹ rank(C) < d   ⟹ ∃ i, λ_i = 0
  - 各向异性   ⟹ 谱分布不均     ⟹ 某些 λ_i → 0，某些过大
  - 健康（满秩 + 全空间利用）⟺ C = I ⟺ 全部 λ_i = 1（各向同性）

现行机制全部是 C（或其 Gram 对偶 G = X X^T，二者非零特征值相同）的函数，惩罚偏离 C = I：
  - 方差 relu(1-σ_j)（§2.2.4(b)）：约束 C 的对角 σ_j² = C_jj；
  - 高斯 (σ_j²-1)²（§2.2.4(b′)）：约束 C 的对角；
  - 协方差 Σ_{i≠j} C_ij²（§2.2.4(c)）：约束 C 的非对角；
  - Bures Σ(√λ_i-1)²（§2.2.9，CovarianceReg）：约束 C 的**谱**；
  - log-det -Σ log λ_i（§2.2.9 SACReg，CovarianceReg）：约束 C 的**谱**；
  - score_anchor / EBReg（§2.2.9）：目标 𝒩(0,I) 的协方差恰为 C = I；
  - 均匀性 / IConE 多样性（§2.2.9）：pairwise 距离是 Gram 矩阵的函数，与 C 共享非零谱。

即：它们都是「把经验协方差谱拉向均匀谱 (1,…,1)」的不同标量化。

## 一般机制（本文件形式化）

定义**谱势** ρ : ℝ → ℝ，满足：
  (ρ1) 非负 ρ(s) ≥ 0（合法损失）；
  (ρ2) 唯一各向同性零点 ρ(s) = 0 ⟺ s = 1（唯一零损失谱 = 全 1 = 各向同性满秩）；
  (ρ3) 塌缩严格正 ρ(0) > 0（常数 / 低秩塌缩 ⟹ 损失严格正，被排除）；
  (ρ4) 连续（保持 Z 全程连续契约 §2.6，不引入量化瓶颈）。

对居中 batch 的经验协方差谱 λ = (λ_1,…,λ_d)，一般谱反塌缩损失：
  L_ρ(X) = Σ_i ρ(λ_i)。

### 一般定理（纯 ℝ 代数，不依赖测度论 / 矩阵谱定理）
  1. L_ρ ≥ 0；
  2. L_ρ = 0 ⟺ ∀ i, λ_i = 1（零损失 ⟺ 各向同性满秩，精确排除塌缩）；
  3. 低秩 / 常数塌缩（∃ i, λ_i = 0）⟹ L_ρ ≥ ρ(0) > 0（塌缩解不可能是零损失点）；
  4. 全部塌缩（∀ i, λ_i = 0）⟹ L_ρ = d · ρ(0) > 0。

### 现行机制是特例（实例化）
  - Bures（CovarianceReg）：取 ρ_B(s) = (√s − 1)² ⟹ L_{ρ_B} = buresPenalty；
  - 谱高斯：取 ρ_G(s) = (s − 1)² ⟹ 零集 {∀i λ_i=1} 与 gauss∧cov 的 {C=I} 一致（见下文
    对角化桥接），是 gauss+cov 的**谱统一形式**（不再区分对角 / 非对角）；
  - log-det（SACReg）：取 ρ_L(s) = −log s（s>0），属于同一「谱偏离各向同性」模板，
    且塌缩时 ρ_L(0⁺) = +∞，比 (ρ3) 更强（无界防低秩）。见 CovarianceReg 的
    logdet_penalty_ge_trace_gap。

### GPU 友善
L_ρ 只依赖一个 d×d 经验协方差矩阵的特征值谱：每 batch 一次 `torch.linalg.eigvalsh`
（O(d³)，d=768 时 GPU ~ms，per batch 一次可忽略）或 Newton–Schulz 迭代（纯 matmul、
无 SVD、可微），完全 batch 并行、无跨样本串行依赖。与 CovarianceReg 的落地口径一致。
-/

import Mathlib
import LeanMath.AntiCollapse.SecondOrder.CovarianceReg
import LeanMath.AntiCollapse.SecondOrder.AntiCollapseRedundancy

open BigOperators

namespace SpectralAntiCollapse

/-! ## 1. 谱势结构与一般损失定义 -/

/-- 谱势 ρ 的公理包：把「惩罚经验协方差谱偏离均匀谱 (1,…,1)」的合法反塌缩标量化抽象出来。
    任意满足这四条的 ρ 都给出一条构造上排除塌缩的反塌缩损失 L_ρ = Σ ρ(λ_i)。 -/
structure SpectralPotential where
  ρ : ℝ → ℝ
  nonneg : ∀ s : ℝ, 0 ≤ ρ s
  zero_iff_one : ∀ s : ℝ, ρ s = 0 ↔ s = 1
  collapse_pos : 0 < ρ 0
  cont : Continuous ρ

/-- 一般谱反塌缩损失：对经验协方差谱 λ（Fin d → ℝ，每个 λ_i ≥ 0）施加逐维谱势并求和。 -/
def spectralPenalty (sp : SpectralPotential) {d : ℕ} (lam : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, sp.ρ (lam i)

/-! ## 2. 一般定理（纯 ℝ 代数） -/

/-- (定理 1) 一般谱损失非负：合法损失。 -/
theorem spectralPenalty_nonneg (sp : SpectralPotential) {d : ℕ} (lam : Fin d → ℝ) :
    0 ≤ spectralPenalty sp lam := by
  unfold spectralPenalty
  exact Finset.sum_nonneg (fun i _ => sp.nonneg (lam i))

/-- 有限和非负项 = 0 ⟹ 每一项 = 0（复用 AntiCollapseRedundancy 的通用引理）。 -/
theorem sum_univ_nonneg_eq_zero {d : ℕ} (f : Fin d → ℝ)
    (hnonneg : ∀ j : Fin d, 0 ≤ f j) (hsum : ∑ j : Fin d, f j = 0) :
    ∀ j : Fin d, f j = 0 :=
  AntiCollapseRedundancy.sum_univ_nonneg_eq_zero f hnonneg hsum

/-- (定理 2) 一般谱损失为零 ⟺ 谱为各向同性（全部 λ_i = 1）。
    由 (ρ1) 非负性：和为 0 ⟹ 每项为 0；由 (ρ2)：每项 ρ(λ_i)=0 ⟺ λ_i=1。
    故唯一零损失谱 = (1,…,1) = 满秩各向同性，构造上排除任何塌缩。 -/
theorem spectralPenalty_zero_iff_isotropic (sp : SpectralPotential) {d : ℕ} (lam : Fin d → ℝ) :
    spectralPenalty sp lam = 0 ↔ ∀ i : Fin d, lam i = 1 := by
  unfold spectralPenalty
  let f : Fin d → ℝ := fun i => sp.ρ (lam i)
  have hnonneg : ∀ i : Fin d, 0 ≤ f i := fun i => sp.nonneg (lam i)
  constructor
  · intro h
    have heach : ∀ i : Fin d, f i = 0 := sum_univ_nonneg_eq_zero f hnonneg h
    intro i
    have : sp.ρ (lam i) = 0 := heach i
    exact (sp.zero_iff_one (lam i)).mp this
  · intro h
    have heach : ∀ i : Fin d, f i = 0 := by
      intro i
      have : sp.ρ (lam i) = 0 := (sp.zero_iff_one (lam i)).mpr (h i)
      exact this
    have hsum : (∑ i : Fin d, f i) = 0 := by
      rw [Finset.sum_congr rfl (fun i _ => heach i)]
      simp
    exact hsum

/-- (定理 3) 低秩 / 常数塌缩（∃ i, λ_i = 0）⟹ 一般谱损失 ≥ ρ(0) > 0。
    由 (ρ3) ρ(0) > 0，且其余项非负，故塌缩解不可能是零损失极小点。
    这是「方差正则在 σ=0 处 = 1 > 0」（AntiCollapse.lean）、「Bures 塌缩惩罚 ≥ 1」
    （CovarianceReg.bures_penalty_collapse）的一般化：对任意合法谱势都成立。 -/
theorem spectralPenalty_collapse_lower_bound (sp : SpectralPotential) {d : ℕ} (lam : Fin d → ℝ)
    (hcollapse : ∃ i : Fin d, lam i = 0) :
    sp.ρ 0 ≤ spectralPenalty sp lam := by
  rcases hcollapse with ⟨i0, hi0⟩
  unfold spectralPenalty
  have hterm : sp.ρ (lam i0) = sp.ρ 0 := by rw [hi0]
  have hle : sp.ρ (lam i0) ≤ ∑ i : Fin d, sp.ρ (lam i) :=
    Finset.single_le_sum (fun i _ => sp.nonneg (lam i)) (Finset.mem_univ i0)
  rw [hterm] at hle
  exact hle

/-- (定理 3 推论) 塌缩 ⟹ 一般谱损失严格为正。 -/
theorem spectralPenalty_collapse_strict_pos (sp : SpectralPotential) {d : ℕ} (lam : Fin d → ℝ)
    (hcollapse : ∃ i : Fin d, lam i = 0) :
    0 < spectralPenalty sp lam := by
  have hlb : sp.ρ 0 ≤ spectralPenalty sp lam :=
    spectralPenalty_collapse_lower_bound sp lam hcollapse
  exact lt_of_lt_of_le sp.collapse_pos hlb

/-- (定理 4) 全部塌缩（∀ i, λ_i = 0，即常数表征 C = 0）⟹ 损失 = d · ρ(0) > 0。 -/
theorem spectralPenalty_full_collapse (sp : SpectralPotential) {d : ℕ}
    (lam : Fin d → ℝ) (hall : ∀ i : Fin d, lam i = 0) :
    spectralPenalty sp lam = (d : ℝ) * sp.ρ 0 := by
  unfold spectralPenalty
  have heach : ∀ i : Fin d, sp.ρ (lam i) = sp.ρ 0 := by
    intro i
    rw [hall i]
  rw [Finset.sum_congr rfl (fun i _ => heach i)]
  simp [Finset.sum_const]

/-! ## 3. 实例 1：Bures–Wasserstein 协方差匹配是谱势特例 -/

/-- Bures 谱势：ρ_B(s) = (√s − 1)²。对应 CovarianceReg.buresPenalty。
    依赖 Real.sqrt，故标记 noncomputable（与 CovarianceReg.buresPenalty 一致）。 -/
noncomputable def buresρ (s : ℝ) : ℝ := (Real.sqrt s - 1) ^ 2

/-- ρ_B 非负（平方）。 -/
theorem buresρ_nonneg (s : ℝ) : 0 ≤ buresρ s := by
  unfold buresρ
  exact sq_nonneg _

/-- ρ_B 的零集恰为 {1}（s ≥ 0 时 √s=1 ⟺ s=1；s < 0 时 Lean 的 Real.sqrt s = 0，
    ρ_B = 1 ≠ 0，与 s=1 同为假）。满足 (ρ2)。 -/
theorem buresρ_zero_iff_one (s : ℝ) : buresρ s = 0 ↔ s = 1 := by
  unfold buresρ
  have hsq : (Real.sqrt s - 1) ^ 2 = 0 ↔ Real.sqrt s - 1 = 0 := sq_eq_zero_iff
  rw [hsq]
  have hsub : Real.sqrt s - 1 = 0 ↔ Real.sqrt s = 1 := by
    constructor <;> intro h <;> linarith
  rw [hsub]
  by_cases h : 0 ≤ s
  · have hsqrt1 : Real.sqrt s = 1 ↔ s = 1 := by
      constructor
      · intro hsq1
        have h2 : (Real.sqrt s) ^ 2 = s := Real.sq_sqrt h
        rw [hsq1] at h2
        linarith
      · intro hs1
        rw [hs1]
        norm_num
    rw [hsqrt1]
  · have hneg : s < 0 := by linarith
    have hsqrt0 : Real.sqrt s = 0 := Real.sqrt_eq_zero_of_nonpos (by linarith)
    rw [hsqrt0]
    -- 目标变为 (0 : ℝ) = 1 ↔ s = 1；两侧均为假（0 ≠ 1 且 s < 0 ⟹ s ≠ 1）
    constructor
    · intro h2; linarith
    · intro h2; linarith

/-- ρ_B(0) = 1 > 0：塌缩被严格惩罚（且有界，对比 log-det 的无界）。满足 (ρ3)。 -/
theorem buresρ_collapse_pos : 0 < buresρ 0 := by
  unfold buresρ
  norm_num

/-- ρ_B 连续：Real.sqrt 连续、多项式连续。满足 (ρ4)，相容 §2.6 Z 连续契约。 -/
theorem buresρ_cont : Continuous buresρ := by
  unfold buresρ
  continuity

/-- Bures 谱势构成合法 SpectralPotential。 -/
noncomputable def buresPotential : SpectralPotential where
  ρ := buresρ
  nonneg := buresρ_nonneg
  zero_iff_one := buresρ_zero_iff_one
  collapse_pos := buresρ_collapse_pos
  cont := buresρ_cont

/-- 实例还原：Bures 损失 CovarianceReg.buresPenalty 恰好是一般谱损失在 buresPotential 下的取值。
    即 Bures 是一般谱势族的一个特例。 -/
theorem bures_eq_spectralPenalty {d : ℕ} (lam : Fin d → ℝ) :
    CovarianceReg.buresPenalty lam = spectralPenalty buresPotential lam := by
  rfl

/-! ## 4. 实例 2：谱高斯 (s − 1)² 是谱势特例（gauss+cov 的谱统一形式） -/

/-- 谱高斯势：ρ_G(s) = (s − 1)²。直接惩罚每个特征值偏离 1。 -/
def gaussSpectralρ (s : ℝ) : ℝ := (s - 1) ^ 2

theorem gaussSpectralρ_nonneg (s : ℝ) : 0 ≤ gaussSpectralρ s := by
  unfold gaussSpectralρ; exact sq_nonneg _

theorem gaussSpectralρ_zero_iff_one (s : ℝ) : gaussSpectralρ s = 0 ↔ s = 1 := by
  unfold gaussSpectralρ
  rw [sq_eq_zero_iff]
  constructor <;> intro h <;> linarith

theorem gaussSpectralρ_collapse_pos : 0 < gaussSpectralρ 0 := by
  unfold gaussSpectralρ; norm_num

theorem gaussSpectralρ_cont : Continuous gaussSpectralρ := by
  unfold gaussSpectralρ; continuity

/-- 谱高斯势构成合法 SpectralPotential。 -/
def gaussSpectralPotential : SpectralPotential where
  ρ := gaussSpectralρ
  nonneg := gaussSpectralρ_nonneg
  zero_iff_one := gaussSpectralρ_zero_iff_one
  collapse_pos := gaussSpectralρ_collapse_pos
  cont := gaussSpectralρ_cont

/-- 谱高斯损失：Σ_i (λ_i − 1)²。其零集 {∀i λ_i=1} 即各向同性满秩谱。 -/
def gaussSpectralPenalty {d : ℕ} (lam : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, (lam i - 1) ^ 2

/-- 当前代码使用的均值版谱损失 `(1/d) Σ_i ρ(λ_i)`，`d>0`。 -/
noncomputable def meanSpectralPenalty (sp : SpectralPotential) {d : ℕ} (lam : Fin d → ℝ) : ℝ :=
  spectralPenalty sp lam / (d : ℝ)

/-- 均值化不改变零集（`d>0`），因此代码的 `pen.mean()` 与求和版有相同的 C=I 零点。 -/
theorem meanSpectralPenalty_zero_iff_isotropic (sp : SpectralPotential)
    {d : ℕ} (hd : d ≠ 0) (lam : Fin d → ℝ) :
    meanSpectralPenalty sp lam = 0 ↔ ∀ i : Fin d, lam i = 1 := by
  unfold meanSpectralPenalty
  have hd' : (d : ℝ) ≠ 0 := by exact_mod_cast hd
  rw [div_eq_zero_iff]
  constructor
  · rintro (h | h)
    · exact (spectralPenalty_zero_iff_isotropic sp lam).mp h
    · exact False.elim (hd' h)
  · intro h
    exact Or.inl ((spectralPenalty_zero_iff_isotropic sp lam).mpr h)

/-- 均值版谱高斯零集；供 `spectral_from_moments(kind="gauss")` 的 `mean` 口径直接引用。 -/
theorem meanGaussSpectralPenalty_zero_iff_isotropic {d : ℕ} (hd : d ≠ 0)
    (lam : Fin d → ℝ) :
    meanSpectralPenalty gaussSpectralPotential lam = 0 ↔ ∀ i : Fin d, lam i = 1 :=
  meanSpectralPenalty_zero_iff_isotropic gaussSpectralPotential hd lam

/-- 谱高斯损失零集 ⟺ 各向同性谱（一般定理 2 的实例）。 -/
theorem gaussSpectralPenalty_zero_iff_isotropic {d : ℕ} (lam : Fin d → ℝ) :
    gaussSpectralPenalty lam = 0 ↔ ∀ i : Fin d, lam i = 1 :=
  spectralPenalty_zero_iff_isotropic gaussSpectralPotential lam

/-- 谱高斯损失塌缩（∃ λ_i=0）⟹ 严格正（一般定理 3 的实例）。 -/
theorem gaussSpectralPenalty_collapse_pos {d : ℕ} (lam : Fin d → ℝ)
    (h : ∃ i : Fin d, lam i = 0) : 0 < gaussSpectralPenalty lam :=
  spectralPenalty_collapse_strict_pos gaussSpectralPotential lam h

/-! ## 5. 实例 3（同族，更强）：log-det（SACReg）拟合「谱偏离各向同性」模板

log-det 损失 Σ_i (−log λ_i) 的标量势 ρ_L(s) = −log s 在 s=0 处为 +∞（Lean 把 log 0 全化为 0，
故 ρ_L(0)=0 不满足有限形式的 (ρ3)）。它属于同一「惩罚谱偏离均匀」模板，但比 (ρ3) 更强：
λ_i → 0⁺ 时 −log λ_i → +∞，无界防低秩。其反塌缩保证由 CovarianceReg 已证：
logdet_penalty_identity（全 1 时 = 0，即各向同性是一个零点）与
logdet_penalty_ge_trace_gap（λ_i → 0 无界发散）。
注意：它不是满足 `zero_iff_one` 的谱势；`(2,1/2)` 给出零损失但非全 1 的反例
`CovarianceReg.logdet_zero_not_imply_all_one`。只有另加 `tr λ = d` 等尺度条件，
才可能把零集收紧到全 1。 -/

/-- log-det 势（仅在 s > 0 上有真实意义；Lean 的 Real.log 在 s ≤ 0 时取 0，故此处对 s ≤ 0
    视为 +∞ 的全化近似，反塌缩强度由 CovarianceReg 的下界定理刻画）。 -/
noncomputable def logdetρ (s : ℝ) : ℝ := -Real.log s

/-- log-det 在各向同性点 s = 1 处取 0（各向同性是零点之一，并非唯一零点）。 -/
theorem logdetρ_one_zero : logdetρ 1 = 0 := by
  unfold logdetρ
  simp [Real.log_one]

/-- log-det 在 0 < s < 1（塌缩方向）严格正：−log s > 0（无界，s → 0⁺ 时 → +∞）。 -/
theorem logdetρ_pos_of_lt_one (s : ℝ) (hpos : 0 < s) (hlt : s < 1) : 0 < logdetρ s := by
  unfold logdetρ
  have hlog : Real.log s < 0 := Real.log_neg hpos hlt
  linarith

/-- log-det 损失在全 1 谱处 = 0（各向同性是零点，非唯一零点）。 -/
theorem logdet_zero_at_isotropic {d : ℕ} :
    CovarianceReg.logDetPenalty (fun _ : Fin d => (1 : ℝ)) = 0 :=
  CovarianceReg.logdet_penalty_identity

/-! ## 6. 桥接：一般谱势的零集 = 各向同性协方差 C = I（⟹ 现行二阶全归零）

现行二阶正则（var / gauss / cov）的联合零集是「逐元协方差 C = I」（各向同性），已由
AntiCollapseRedundancy.gauss_cov_zero_iff_isotropic 证明：gauss=0 ∧ cov=0 ⟺ C=I，且
C=I ⟹ var=gauss=cov=0（isotropic_implies_all_zero）。

本节证明：对任意**可对角化**矩阵（经验协方差 C 对称半正定，由谱定理必可对角化），
「C = I（逐元）」⟺ 「全部特征值 = 1」。因此一般谱损失 L_ρ 的零集 {∀i λ_i=1} 与
gauss∧cov 的零集 {C=I} **完全一致**——一般谱势族在零集层面统一了全部二阶正则，
且是它们的**严格加强**（单一谱损失即可，不必分对角 gauss + 非对角 cov）。

注：我们只假设「可对角化」这一前提（对协方差矩阵恒成立），不重新证明谱定理本身，
与本仓库其它文件把标准线性代数结果作为前提的风格一致。 -/

variable {d : ℕ}

/-- 方阵 M 可对角化、特征值为 lam：存在可逆 P 使 M = P · diag(lam) · P⁻¹。
    经验协方差 C 对称半正定，由实谱定理恒可对角化，故本前提对协方差总成立。
    Invertible P 是数据（Type），在 Prop 中用 Nonempty 截断。 -/
def Diagonalizable (M : Matrix (Fin d) (Fin d) ℝ) (lam : Fin d → ℝ) : Prop :=
  ∃ P : Matrix (Fin d) (Fin d) ℝ, Nonempty (Invertible P) ∧
    M = P * Matrix.diagonal lam * P⁻¹

/-- 可对角化矩阵：逐元 M = 1（单位阵）⟺ 全部特征值 = 1。
    证明是纯代数：P · D · P⁻¹ = I ⟺ D = I（左右乘 P / P⁻¹），D = diag(lam) = I ⟺ ∀i, lam i = 1。 -/
theorem diagonalizable_matrix_eq_one_iff_spectrum_isotropic
    (M : Matrix (Fin d) (Fin d) ℝ) (lam : Fin d → ℝ)
    (hdiag : Diagonalizable M lam) :
    M = 1 ↔ ∀ i : Fin d, lam i = 1 := by
  rcases hdiag with ⟨P, hPinvert, hM⟩
  haveI : Invertible P := hPinvert.some
  rw [hM]
  have hinv : P⁻¹ * P = 1 := Matrix.inv_mul_of_invertible (A := P)
  constructor
  · -- P D P⁻¹ = 1 ⟹ D = 1 ⟹ ∀i, lam i = 1
    intro h
    have hD : P * Matrix.diagonal lam * P⁻¹ = 1 := h
    -- 右乘 P：P D P⁻¹ = 1 ⟹ P D = P
    have hPD : P * Matrix.diagonal lam = P := by
      calc
        P * Matrix.diagonal lam
          = (P * Matrix.diagonal lam) * (P⁻¹ * P) := by
            rw [hinv]; simp
        _ = ((P * Matrix.diagonal lam) * P⁻¹) * P := by
            rw [← Matrix.mul_assoc]
        _ = (1 : Matrix (Fin d) (Fin d) ℝ) * P := by rw [hD]
        _ = P := by simp
    -- 左乘 P⁻¹：P D = P ⟹ D = 1
    have hD1 : Matrix.diagonal lam = 1 := by
      calc
        Matrix.diagonal lam
          = P⁻¹ * (P * Matrix.diagonal lam) := by
            rw [← Matrix.mul_assoc, hinv]; simp
        _ = P⁻¹ * P := by rw [hPD]
        _ = 1 := by rw [hinv]
    intro i
    have heval : (Matrix.diagonal lam) i i = 1 := by
      rw [hD1]; simp
    simpa [Matrix.diagonal_apply] using heval
  · -- ∀i, lam i = 1 ⟹ D = 1 ⟹ P D P⁻¹ = 1
    intro h
    have hD1 : Matrix.diagonal lam = 1 := by
      ext i j
      simp [Matrix.diagonal_apply, h, Matrix.one_apply]
    calc
      P * Matrix.diagonal lam * P⁻¹
        = P * (1 : Matrix (Fin d) (Fin d) ℝ) * P⁻¹ := by rw [hD1]
      _ = P * P⁻¹ := by simp
      _ = 1 := by rw [Matrix.mul_inv_of_invertible (A := P)]

variable {n : ℕ}

/-! ## 7. 主推论：一般谱势零集 ⟺ 二阶 gauss∧cov 零集（统一并严格加强二阶族）

把 §6 的矩阵桥接与 AntiCollapseRedundancy 的二阶等价定理缝合：对居中 batch X，若其经验
协方差 covMatrix X 可对角化且特征值为 lam（对称半正定协方差由谱定理恒可对角化，故前提恒成立），则

    一般谱损失 L_ρ(λ) = 0
    ⟺ 全部 λ_i = 1                           （定理 2）
    ⟺ covMatrix X = 1（逐元 C = I）           （§6 可对角化桥接）
    ⟺ gaussLoss X = 0 ∧ covarianceLoss X = 0  （AntiCollapseRedundancy 等价）
    ⟹ varianceLoss X = 0                      （AntiCollapseRedundancy）

即：**一般谱势族的零集与现行二阶正则 gauss + cov 的联合零集完全一致**，且在零集层面蕴含
方差正则。一条谱损失即可统一「对角 gauss + 非对角 cov」的分工，是它们的谱形式一般化；
Bures / log-det 则是同一家族中对谱形状的不同标量化（更强的低秩 / 各向异性惩罚）。 -/

/-- 把 covMatrix X 视为 Matrix 类型：让 `1` 解析为单位阵 Matrix.one（而非逐点全 1 函数
    Pi.one），与 §6 的 M = 1（单位阵）保持一致。 -/
noncomputable abbrev covMatrixAsMatrix (X : Fin n → Fin d → ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  AntiCollapseRedundancy.covMatrix X

/-- 桥接小引理：covMatrix X = I（矩阵等式）⟺ IsIsotropic X（逐元各向同性）。 -/
theorem covMatrix_eq_one_iff_isotropic (X : Fin n → Fin d → ℝ) :
    covMatrixAsMatrix X = 1 ↔ AntiCollapseRedundancy.IsIsotropic X := by
  constructor
  · intro h j1 j2
    have h' := congr_fun (congr_fun h j1) j2
    simpa [Matrix.one_apply] using h'
  · intro hiso
    ext j1 j2
    simpa [Matrix.one_apply] using hiso j1 j2

/-- 主推论：一般谱损失 = 0 ⟺ gauss = 0 ∧ cov = 0（协方差可对角化前提下恒成立）。
    这精确表明：一般谱势族在零集层面**统一**了现行二阶 gauss + cov 反塌缩正则，
    现有二阶机制是一般谱势族的特例（同零集、谱形式加强）。 -/
theorem spectralPenalty_zero_iff_gauss_cov_zero
    (sp : SpectralPotential) (X : Fin n → Fin d → ℝ)
    (hn : n ≠ 0) (hd : d ≠ 0) (lam : Fin d → ℝ)
    (hdiag : Diagonalizable (covMatrixAsMatrix X) lam) :
    spectralPenalty sp lam = 0 ↔
      AntiCollapseRedundancy.gaussLoss X = 0 ∧ AntiCollapseRedundancy.covarianceLoss X = 0 := by
  have hbridge : covMatrixAsMatrix X = 1 ↔ ∀ i : Fin d, lam i = 1 :=
    diagonalizable_matrix_eq_one_iff_spectrum_isotropic (covMatrixAsMatrix X) lam hdiag
  have hiso_iff : covMatrixAsMatrix X = 1 ↔ AntiCollapseRedundancy.IsIsotropic X :=
    covMatrix_eq_one_iff_isotropic X
  constructor
  · intro hsp
    have hall : ∀ i : Fin d, lam i = 1 := (spectralPenalty_zero_iff_isotropic sp lam).mp hsp
    have hcov1 : covMatrixAsMatrix X = 1 := hbridge.mpr hall
    have hiso : AntiCollapseRedundancy.IsIsotropic X := hiso_iff.mp hcov1
    have ⟨_, hg, hc⟩ := AntiCollapseRedundancy.isotropic_implies_all_zero X hn hd hiso
    exact ⟨hg, hc⟩
  · rintro ⟨hg, hc⟩
    have hiso : AntiCollapseRedundancy.IsIsotropic X :=
      (AntiCollapseRedundancy.gauss_cov_zero_iff_isotropic X hn hd).mp ⟨hg, hc⟩
    have hcov1 : covMatrixAsMatrix X = 1 := hiso_iff.mpr hiso
    have hall : ∀ i : Fin d, lam i = 1 := hbridge.mp hcov1
    exact (spectralPenalty_zero_iff_isotropic sp lam).mpr hall

/-- 推论：一般谱损失 = 0 ⟹ 全部二阶正则（var / gauss / cov）同时归零。
    即谱势族在最优点处蕴含整个二阶反塌缩族，是其严格加强（单一谱损失替代 gauss+cov 分工）。 -/
theorem spectralPenalty_zero_implies_all_second_order_zero
    (sp : SpectralPotential) (X : Fin n → Fin d → ℝ)
    (hn : n ≠ 0) (hd : d ≠ 0) (lam : Fin d → ℝ)
    (hdiag : Diagonalizable (covMatrixAsMatrix X) lam)
    (hsp : spectralPenalty sp lam = 0) :
    AntiCollapseRedundancy.varianceLoss X = 0 ∧
    AntiCollapseRedundancy.gaussLoss X = 0 ∧
    AntiCollapseRedundancy.covarianceLoss X = 0 := by
  have ⟨hg, hc⟩ := (spectralPenalty_zero_iff_gauss_cov_zero sp X hn hd lam hdiag).mp hsp
  have hiso : AntiCollapseRedundancy.IsIsotropic X :=
    (AntiCollapseRedundancy.gauss_cov_zero_iff_isotropic X hn hd).mp ⟨hg, hc⟩
  exact AntiCollapseRedundancy.isotropic_implies_all_zero X hn hd hiso

/-! ## 8. 谱变量导数：ρ_G'(0)=−2（不是 dL/dX 或编码器梯度定理）

§2.2.8.2 的 gauss 结论是 G(σ)=(σ²−1)² 对 σ 的导数在 0 处为 0；本节对应的是 ρ_G(s)=(s−1)²
对**谱变量 s** 的导数在 0 处为 −2。两者变量不同，不能直接比较强弱，也不能由此声称精确常数
塌缩批上的 dL/dX 非零或训练加速。下面第 8b 节反而证明：X 精确中心化到 0 时 dC/dt=0。 -/

/-- 谱高斯势 ρ_G(s)=(s−1)² 是 s 的多项式，处处可微。 -/
theorem gaussSpectralρ_differentiable : Differentiable ℝ gaussSpectralρ := by
  unfold gaussSpectralρ
  fun_prop

/-- 谱高斯势对谱变量 s 在 0 处的导数 = −2 ≠ 0。
    这不是 `dL/dX`、`dL/dθ` 或“精确塌缩时编码器有非零梯度”的证明；完整链式法则还需
    特征值对 X 的导数，而精确常数批上的一阶协方差扰动为 0（见下文）。 -/
theorem gaussSpectralρ_hasDerivAt_collapse : HasDerivAt gaussSpectralρ (-2) 0 := by
  have hd : DifferentiableAt ℝ gaussSpectralρ 0 := gaussSpectralρ_differentiable.differentiableAt
  have hder : deriv gaussSpectralρ 0 = -2 := by
    unfold gaussSpectralρ
    simp [deriv_pow, deriv_sub, deriv_const]
  have h : HasDerivAt gaussSpectralρ (deriv gaussSpectralρ 0) 0 := hd.hasDerivAt
  rw [hder] at h
  exact h

/-- 谱高斯势在塌缩点的导数严格非零：逃逸梯度存在（−2 ≠ 0）。 -/
theorem gaussSpectralρ_collapse_deriv_ne_zero :
    ∃ c : ℝ, c ≠ 0 ∧ HasDerivAt gaussSpectralρ c 0 :=
  ⟨-2, by norm_num, gaussSpectralρ_hasDerivAt_collapse⟩

/-- **逃逸方向单调**：对任意 s < 1（健康目标下方），ρ_G'(s) = 2(s−1) < 0，
    即损失沿「s 增大」方向严格下降——从塌缩到健康的整段区间内处处指向健康目标，
    无 gauss 式的平坦停滞。配合 gaussSpectralρ_hasDerivAt_collapse 给出「整条逃逸路径有非零梯度」。 -/
theorem gaussSpectralρ_deriv_neg_below_one (s : ℝ) (hs : s < 1) :
    deriv gaussSpectralρ s < 0 := by
  have hd : DifferentiableAt ℝ gaussSpectralρ s := gaussSpectralρ_differentiable.differentiableAt
  have hder : deriv gaussSpectralρ s = 2 * (s - 1) := by
    unfold gaussSpectralρ
    simp [deriv_pow, deriv_sub, deriv_const]
  rw [hder]
  linarith

/-- 若一个可微谱势在 `s=0` 处有非零标量导数，也不能由此声称 `dL/dX ≠ 0`：
    在精确常数塌缩批上，协方差矩阵元沿任意 X 扰动方向的导数均为 0。
    本定理进一步证明任意固定矩阵权重与 C 的双有限和，其路径导数仍为 0；
    这是链式法则中 `dC=0` 的关键事实，但尚未形式化完整的特征值导数或编码器参数梯度。 -/
theorem spectral_covariance_chain_has_zero_derivative_at_constant_batch
    {n d : ℕ} (X V : Fin n → Fin d → ℝ) (W : Fin d → Fin d → ℝ)
    (hX : AntiCollapseRedundancy.center X = 0) :
    HasDerivAt
      (fun t : ℝ => ∑ j1 : Fin d, ∑ j2 : Fin d,
        W j1 j2 * AntiCollapseRedundancy.covMatrix
          (fun i j => X i j + t * V i j) j1 j2) 0 0 := by
  have hinner : ∀ j1 : Fin d,
      HasDerivAt
        (fun t : ℝ => ∑ j2 : Fin d, W j1 j2 * AntiCollapseRedundancy.covMatrix
          (fun i j => X i j + t * V i j) j1 j2) 0 0 := by
    intro j1
    have h := HasDerivAt.fun_sum (u := Finset.univ)
      (A := fun j2 t => W j1 j2 * AntiCollapseRedundancy.covMatrix
        (fun i j => X i j + t * V i j) j1 j2)
      (A' := fun _ => (0 : ℝ)) (x := (0 : ℝ)) (by
        intro j2 _
        simpa using
          (AntiCollapseRedundancy.covMatrix_constant_path_hasDerivAt_zero X V hX j1 j2).const_mul
            (W j1 j2))
    simpa using h
  have h := HasDerivAt.fun_sum (u := Finset.univ)
    (A := fun j1 t => ∑ j2 : Fin d, W j1 j2 * AntiCollapseRedundancy.covMatrix
      (fun i j => X i j + t * V i j) j1 j2)
    (A' := fun _ => (0 : ℝ)) (x := (0 : ℝ)) (fun j1 _ => hinner j1)
  simpa using h

/-! ## 9. 契约下放到任意空间：backbone token Z 的反塌缩零集不变

§7 的主桥接定理对任意可对角化协方差成立。backbone token Z 的经验协方差是对称半正定矩阵，
由实谱定理恒可对角化，故谱势族的零集契约（spectralPenalty=0 ⟺ gauss=0 ∧ cov=0 ⟺ C=I）
在 token 空间逐字成立。下面把它显式具名为「下放别名」，作为把 spectral_from_moments 从
align 空间的 C_i 复用到 token 空间 C_tok 的 Lean 凭据（空间无关，仅换 observe 的 space 键）。 -/

/-- **契约下放**：对任意可对角化协方差（backbone token Z 经验协方差对称半正定 ⇒ 恒可对角化），
    谱损失 = 0 ⟺ gauss=0 ∧ cov=0 ⟺ C=I。即谱势族下放到 backbone 不改变反塌缩零集契约，
    token 空间的 var/cov 被谱势统一并严格加强。证明即 §7 主推论对任意 X/lam 的实例化。 -/
theorem spectral_contract_transfers_to_backbone
    (sp : SpectralPotential) (X : Fin n → Fin d → ℝ)
    (hn : n ≠ 0) (hd : d ≠ 0) (lam : Fin d → ℝ)
    (hdiag : Diagonalizable (covMatrixAsMatrix X) lam) :
    spectralPenalty sp lam = 0 ↔
      AntiCollapseRedundancy.gaussLoss X = 0 ∧ AntiCollapseRedundancy.covarianceLoss X = 0 :=
  spectralPenalty_zero_iff_gauss_cov_zero sp X hn hd lam hdiag

/-! ## 10. 谱高斯的 Frobenius 重写（工程等价，不是训练动力学等价）

对对称、可相似对角化的 `C`，有
`∑ i (λ i - 1)^2 = ‖C - I‖_F^2`。因此实现可避开 `eigvalsh` 及其反向，
直接计算逐元素平方和；这不删除或替换任何损失项。前提与 §6 的
`Diagonalizable` 相同，不额外声称任意非对称矩阵的谱等式。 -/

/-- 可逆相似不改变平方矩阵的迹：`trace ((P D P⁻¹)^2) = trace (D^2)`。 -/
theorem trace_sq_similarity
    (C P D : Matrix (Fin d) (Fin d) ℝ)
    (hP : Nonempty (Invertible P))
    (hC : C = P * D * P⁻¹) :
    Matrix.trace (C * C) = Matrix.trace (D * D) := by
  haveI : Invertible P := hP.some
  have hinv : P⁻¹ * P = 1 := Matrix.inv_mul_of_invertible (A := P)
  subst C
  calc
    Matrix.trace ((P * D * P⁻¹) * (P * D * P⁻¹))
        = Matrix.trace ((P * D * P⁻¹) * P * D * P⁻¹) := by
          congr 1
          noncomm_ring
    _ = Matrix.trace (P * D * (P⁻¹ * P) * D * P⁻¹) := by
          congr 1
          noncomm_ring
    _ = Matrix.trace (P * D * D * P⁻¹) := by rw [hinv]; simp
    _ = Matrix.trace (D * D) := by
          rw [Matrix.trace_mul_cycle]
          have hinvD : P⁻¹ * (P * D) = D := by
            rw [← Matrix.mul_assoc, hinv, Matrix.one_mul]
          rw [show P⁻¹ * (P * D) * D = (P⁻¹ * (P * D)) * D from rfl, hinvD]

/-- 对称矩阵的平方迹等于全部元素平方和（Frobenius 范数平方）。 -/
theorem trace_sq_eq_sum_entries_sq
    (C : Matrix (Fin d) (Fin d) ℝ) (hC : Matrix.transpose C = C) :
    Matrix.trace (C * C) = ∑ i : Fin d, ∑ j : Fin d, C i j ^ 2 := by
  simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply]
  calc
    (∑ i : Fin d, ∑ k : Fin d, C i k * C k i)
        = ∑ i : Fin d, ∑ k : Fin d, C i k * C i k := by
          apply Finset.sum_congr rfl
          intro i _
          apply Finset.sum_congr rfl
          intro k _
          have hki : C k i = C i k := by
            have := congrFun (congrFun hC k) i
            simpa [Matrix.transpose_apply] using this.symm
          rw [hki]
    _ = ∑ i : Fin d, ∑ k : Fin d, C i k ^ 2 := by
          apply Finset.sum_congr rfl
          intro i _
          apply Finset.sum_congr rfl
          intro k _
          ring

/-- 对角矩阵平方的迹等于特征值平方和。 -/
theorem trace_sq_diagonal (lam : Fin d → ℝ) :
    Matrix.trace (Matrix.diagonal lam * Matrix.diagonal lam) = ∑ i : Fin d, lam i ^ 2 := by
  simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Matrix.diagonal_apply]
  rw [Finset.sum_eq_single i]
  · simp; ring
  · intro j _ hji
    simp [if_neg hji]
  · intro hi
    exact (hi (Finset.mem_univ i)).elim

/-- **谱高斯 Frobenius 恒等式（均值版）**：
`(1/d) ∑ i (λ_i-1)^2 = (1/d) ‖C-I‖_F^2`。 -/
theorem mean_gaussSpectral_eq_frobenius
    (C : Matrix (Fin d) (Fin d) ℝ) (lam : Fin d → ℝ)
    (hC : Matrix.transpose C = C) (hdiag : Diagonalizable C lam) :
    meanSpectralPenalty gaussSpectralPotential lam =
      (1 / (d : ℝ)) * ∑ i : Fin d, ∑ j : Fin d, (C i j - (1 : Matrix _ _ ℝ) i j) ^ 2 := by
  rcases hdiag with ⟨P, hP, hM⟩
  have htrC : Matrix.trace (C * C) = ∑ i, lam i ^ 2 := by
    calc
      Matrix.trace (C * C) = Matrix.trace (Matrix.diagonal lam * Matrix.diagonal lam) :=
        trace_sq_similarity C P (Matrix.diagonal lam) hP hM
      _ = ∑ i, lam i ^ 2 := trace_sq_diagonal lam
  -- 两边展开为 tr(C²) - 2 tr(C) + d；Frobenius 侧使用对称性展开。
  simp only [meanSpectralPenalty, spectralPenalty, gaussSpectralPotential,
    gaussSpectralρ]
  have hsum : ∑ i : Fin d, (lam i - 1) ^ 2 =
      ∑ i, lam i ^ 2 - 2 * Matrix.trace C + d := by
    have htrace : Matrix.trace C = ∑ i, lam i := by
      -- 由同一相似关系及 trace_mul_comm 得 tr(C)=tr(diag λ)。
      haveI : Invertible P := hP.some
      calc
        Matrix.trace C = Matrix.trace (P * Matrix.diagonal lam * P⁻¹) := by rw [hM]
        _ = Matrix.trace (P⁻¹ * P * Matrix.diagonal lam) := by
              rw [Matrix.trace_mul_cycle]
        _ = Matrix.trace (Matrix.diagonal lam) := by
              rw [Matrix.inv_mul_of_invertible (A := P)]; simp
        _ = ∑ i, lam i := Matrix.trace_diagonal lam
    have hexpand_lam : ∀ i : Fin d, (lam i - 1) ^ 2 = lam i ^ 2 - 2 * lam i + 1 := by
      intro i; ring
    have hsum_expand : ∑ i : Fin d, (lam i - 1) ^ 2 =
        ∑ i : Fin d, (lam i ^ 2 - 2 * lam i + 1) :=
      Finset.sum_congr rfl (fun i _ => hexpand_lam i)
    rw [hsum_expand]
    simp [Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.mul_sum, htrace]
  have hfrob : ∑ i : Fin d, ∑ j : Fin d, (C i j - (1 : Matrix _ _ ℝ) i j) ^ 2 =
      Matrix.trace (C * C) - 2 * Matrix.trace C + d := by
    have hsymm : Matrix.transpose (C - 1) = C - 1 := by
      rw [Matrix.transpose_sub, hC, Matrix.transpose_one]
    have htrace_sq := trace_sq_eq_sum_entries_sq (C - 1) hsymm
    have hentries : (∑ i : Fin d, ∑ j : Fin d, (C i j - (1 : Matrix _ _ ℝ) i j) ^ 2) =
        ∑ i : Fin d, ∑ j : Fin d, (C - 1) i j ^ 2 := by
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      rw [Matrix.sub_apply]
    rw [hentries, ← htrace_sq]
    have hexpand : (C - 1) * (C - 1) = C * C - (2 : ℝ) • C + 1 := by
      rw [sub_mul, mul_sub, mul_one, one_mul]
      simp [two_smul]
      abel
    rw [hexpand]
    simp only [Matrix.trace_add, Matrix.trace_sub, Matrix.trace_one]
    rw [Matrix.trace_smul]
    simp [mul_comm]
  rw [hsum, hfrob, htrC]
  ring

end SpectralAntiCollapse
