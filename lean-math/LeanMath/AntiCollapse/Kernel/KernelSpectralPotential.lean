/-
# 全分布谱势族：把谱势族从协方差谱（二阶）推广到中心化核 Gram 谱（全分布）

## 对照 math.md §2.2.13

继 §2.2.12（核技巧 / MMD 证明核机制严格强于二阶）之后，本节把 **谱势族** 这个
反塌缩模板本身从「协方差谱」推广到「中心化核 Gram 谱」——即用**同一个**谱势 ρ，
作用对象从协方差 C 的谱换成中心化核 Gram K_c 的谱：

    L_ρ^k(X) = Σ_i ρ(λ_i(K_c^k / n))

要点：
1. **线性核恢复 GSP**：k 取线性核时，中心化线性 Gram K_c^lin 的非零谱 = 协方差 C 的谱
   （Sylvester 恒等式 `Matrix.charpoly_mul_comm'`；迹层面由一般恒等式给出
   K_c^lin/n 的迹 = 方差），故 L_ρ^lin 退化为二阶 GSP。
2. **目前只证明核迹可区分，未证明合法谱势损失严格更强**：原 X2/Y6 的均值、方差相同，
   未归一化 Gaussian 核迹不同；但样本数不同，且“取迹”不满足谱势唯一零点公理。
   新增 X6/Y6 同 n 反例显示归一化迹方向也不能由原比较推出。因此“核谱势族严格强于二阶”
   仍需对具体 ρ、`K_c/n` 的实际谱损失另证；MMD 的严格强弱由 KernelFullDistribution 独立支持。
3. **GPU 友善**：K_c = (I−J)K(I−J) 由一次 matmul + 逐元素 op 得到；谱势只需一次
   `eigvalsh`（与 GSP 同路径）；连续核保 Z 连续，不引入量化瓶颈。

`lake build` 通过、无 sorry / 无新增公理。
-/

import Mathlib
import LeanMath.AntiCollapse.Spectral.SpectralAntiCollapse
import LeanMath.AntiCollapse.Kernel.KernelFullDistribution

open BigOperators Finset Real

namespace KernelSpectralPotential

/- ======================================================================== -/
-- 0. 中心化核 Gram 与核谱迹（纯 ℝ 代数，不依赖谱定理 / 测度论）
/- ======================================================================== -/

/-- 核 Gram：K_{ij} = k(X_i, X_j)。 -/
def kernelGram (k : ℝ → ℝ → ℝ) {n : ℕ} (X : Fin n → ℝ) : Fin n → Fin n → ℝ :=
  fun i j => k (X i) (X j)

/-- 行均值 m_i = (1/n) Σ_j k(X_i, X_j)。 -/
noncomputable def rowMean (k : ℝ → ℝ → ℝ) {n : ℕ} (X : Fin n → ℝ) (i : Fin n) : ℝ :=
  (∑ j : Fin n, k (X i) (X j)) / (n : ℝ)

/-- 全局均值 m̄ = (1/n²) Σ_{i,j} k(X_i, X_j)。 -/
noncomputable def grandMean (k : ℝ → ℝ → ℝ) {n : ℕ} (X : Fin n → ℝ) : ℝ :=
  (∑ i : Fin n, ∑ j : Fin n, k (X i) (X j)) / ((n : ℝ) * (n : ℝ))

/-- 中心化核 Gram：K_c = (I−J) K (I−J)，即
    (K_c)_{ij} = k(X_i,X_j) − m_i − m_j + m̄。 -/
noncomputable def centeredKernelGram (k : ℝ → ℝ → ℝ) {n : ℕ} (X : Fin n → ℝ) :
    Fin n → Fin n → ℝ :=
  fun i j => kernelGram k X i j - rowMean k X i - rowMean k X j + grandMean k X

/-- 核谱迹 = Σ_i (K_c)_{ii} = 谱的一阶幂和（不依赖基，只依赖谱）。 -/
noncomputable def kernelGramTrace (k : ℝ → ℝ → ℝ) {n : ℕ} (X : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, centeredKernelGram k X i i

/- ======================================================================== -/
-- 1. 迹的一般化简：tr(K_c) = Σ_i k(X_i,X_i) − (1/n) Σ_{i,j} k(X_i,X_j)
/- ======================================================================== -/

/-- 纯代数化简：Σ_i (a i − b i − b i + c) = Σ a i − 2·Σ b i + n·c。 -/
lemma sum_double_centering {n : ℕ} (a b : Fin n → ℝ) (c : ℝ) :
    (∑ i : Fin n, (a i - b i - b i + c)) =
      (∑ i : Fin n, a i) - 2 * (∑ i : Fin n, b i) + (n : ℝ) * c := by
  simp [Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_const]
  <;> ring

/-- Σ_i m_i = n · m̄。 -/
lemma sum_rowMean_eq (k : ℝ → ℝ → ℝ) {n : ℕ} (X : Fin n → ℝ) (hn : 0 < n) :
    (∑ i : Fin n, rowMean k X i) = (n : ℝ) * grandMean k X := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  simp only [rowMean, grandMean]
  rw [← Finset.sum_div]
  field_simp [hn'] <;> ring

/-- 一般恒等式：tr(K_c) = Σ_i K_{ii} − (1/n) Σ_{i,j} K_{ij}。 -/
theorem kernelGramTrace_eq (k : ℝ → ℝ → ℝ) {n : ℕ} (X : Fin n → ℝ) (hn : 0 < n) :
    kernelGramTrace k X =
      (∑ i : Fin n, k (X i) (X i)) - (1 : ℝ) / (n : ℝ) * (∑ i : Fin n, ∑ j : Fin n, k (X i) (X j)) := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have hsumrow : (∑ i : Fin n, rowMean k X i) = (n : ℝ) * grandMean k X :=
    sum_rowMean_eq k X hn
  simp only [kernelGramTrace, centeredKernelGram, kernelGram]
  rw [sum_double_centering (a := fun i => k (X i) (X i)) (b := rowMean k X) (c := grandMean k X),
      hsumrow]
  simp only [grandMean]
  field_simp [hn'] <;> ring

/- ======================================================================== -/
-- 2. 恢复定理（迹层面，一般）：线性核的中心化 Gram 迹 = n · 方差 ⇒ 二阶
/- ======================================================================== -/

/-- 线性核行均值 = X_i · μ（μ = 均值）。 -/
lemma linear_rowMean_eq (n : ℕ) (X : Fin n → ℝ) (hn : 0 < n) (i : Fin n) :
    rowMean KernelFullDistribution.linKer X i =
      X i * KernelFullDistribution.mean1D n X := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  simp only [rowMean, KernelFullDistribution.linKer, KernelFullDistribution.mean1D]
  rw [← Finset.mul_sum]
  field_simp [hn'] <;> ring

/-- 线性核全局均值 = μ²。 -/
lemma linear_grandMean_eq (n : ℕ) (X : Fin n → ℝ) (hn : 0 < n) :
    grandMean KernelFullDistribution.linKer X =
      (KernelFullDistribution.mean1D n X) ^ 2 := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have hmean : (∑ i : Fin n, X i * KernelFullDistribution.mean1D n X) =
      KernelFullDistribution.mean1D n X * (∑ i : Fin n, X i) := by
    rw [← Finset.sum_mul, mul_comm]
  simp only [grandMean, KernelFullDistribution.linKer]
  rw [← Fintype.sum_mul_sum]
  simp only [KernelFullDistribution.mean1D]
  field_simp [hn'] <;> ring

/-- 中心化线性 Gram 对角元 = (X_i − μ)²。 -/
lemma linear_centered_diag (n : ℕ) (X : Fin n → ℝ) (hn : 0 < n) (i : Fin n) :
    centeredKernelGram KernelFullDistribution.linKer X i i =
      (X i - KernelFullDistribution.mean1D n X) ^ 2 := by
  simp only [centeredKernelGram, kernelGram, KernelFullDistribution.linKer]
  rw [linear_rowMean_eq n X hn i, linear_grandMean_eq n X hn]
  <;> ring

/-- 恢复定理（迹层面，一般 n）：中心化线性 Gram 的迹 = n · 方差。
    即线性核的谱势（取迹这一谱统计量）恰好是二阶量——恢复谱势族在协方差上的口径。 -/
theorem linear_kernel_trace_eq_n_variance (n : ℕ) (X : Fin n → ℝ) (hn : 0 < n) :
    kernelGramTrace KernelFullDistribution.linKer X =
      (n : ℝ) * KernelFullDistribution.variance1D n X := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  simp only [kernelGramTrace, KernelFullDistribution.variance1D]
  field_simp [hn']
  apply Finset.sum_congr rfl
  intro i _
  exact linear_centered_diag n X hn i

/- ======================================================================== -/
-- 3. 谱势族作用在核 Gram 谱上（同一个 SpectralPotential ρ）
/- ======================================================================== -/

/-- 核谱势：把谱势 ρ 作用在中心化核 Gram 的谱 lam 上（lam 为 K_c 的特征值，
    与 SpectralAntiCollapse 完全相同的 `spectralPenalty`；lam 作为数据传入，
    与该文件把「可对角化 / 谱」作为前提的风格一致）。
    线性核 ⇒ lam 非零部分 = 协方差谱（见 §2 与 charpoly 定理）⇒ 退化为 GSP。 -/
def kernelSpectralPenalty (sp : SpectralAntiCollapse.SpectralPotential)
    {n : ℕ} (lam : Fin n → ℝ) : ℝ :=
  SpectralAntiCollapse.spectralPenalty sp lam

/-- 核谱势只依赖谱的多重集：置换特征值不改变损失（谱函数的坐标无关性）。 -/
theorem kernelSpectralPenalty_permutation_invariant
    (sp : SpectralAntiCollapse.SpectralPotential) {n : ℕ} (lam : Fin n → ℝ)
    (σ : Equiv.Perm (Fin n)) :
    kernelSpectralPenalty sp (lam ∘ σ) = kernelSpectralPenalty sp lam := by
  simp only [kernelSpectralPenalty, SpectralAntiCollapse.spectralPenalty, Function.comp_apply]
  exact Equiv.sum_comp σ (fun i => sp.ρ (lam i))

/- ======================================================================== -/
-- 4. Sylvester：中心化线性 Gram 与协方差特征多项式相同（非零谱一致）
/- ======================================================================== -/

/-- Sylvester 恢复：对任意 batch 矩阵 A_c（n×d，行 = 中心化后的样本），中心化线性 Gram
    A_c·A_cᵀ（n×n）与协方差阵 A_cᵀ·A_c（d×d）的特征多项式只差 X 的幂
    ⇒ **非零特征值完全相同**。取 d=1 即一维：非零特征值 = A_cᵀA_c = Σ(X_i−μ)² = n·方差，
    与协方差标量一致；配合 `linear_kernel_trace_eq_n_variance`（迹层面），这是
    「线性核谱 = 协方差谱」在特征多项式层面的机器验证。谱定理的解释见 math.md。 -/
theorem linear_gram_covariance_charpoly_same_nonzero
    {n d : ℕ} (A_c : Matrix (Fin n) (Fin d) ℝ) :
    (Polynomial.X : Polynomial ℝ) ^ Fintype.card (Fin d) * (A_c * A_c.transpose).charpoly =
    (Polynomial.X : Polynomial ℝ) ^ Fintype.card (Fin n) * (A_c.transpose * A_c).charpoly := by
  exact Matrix.charpoly_mul_comm' A_c A_c.transpose

/- ======================================================================== -/
-- 5. Witness：二阶归一化线性核迹相同，但 Gaussian 未归一化核迹不同。
--    这不是合法谱势 ρ 的损失比较，也不证明核谱势族严格强于二阶。
/- ======================================================================== -/

/-- 复用 §2.2.12 的 witness：X={−1,1}，Y={−2,1,1,0,0,0}，二者均值 0、方差 1。
    用 abbrev 使其对 rw 透明（与 KernelFullDistribution 中的定义可直接合一）。 -/
abbrev witnessX : Fin 2 → ℝ := KernelFullDistribution.witnessX
abbrev witnessY : Fin 6 → ℝ := KernelFullDistribution.witnessY

/-- 二者二阶（方差 / 线性核谱迹 / n）完全相同：都等于 1。 -/
theorem witness_second_order_trace_equal :
    kernelGramTrace KernelFullDistribution.linKer witnessX / (2 : ℝ) =
    kernelGramTrace KernelFullDistribution.linKer witnessY / (6 : ℝ) := by
  rw [linear_kernel_trace_eq_n_variance 2 witnessX (by norm_num),
      linear_kernel_trace_eq_n_variance 6 witnessY (by norm_num),
      KernelFullDistribution.witnessX_variance_one,
      KernelFullDistribution.witnessY_variance_one] <;> norm_num

/-- 中心化 Gaussian Gram 在 X 上的迹 = 1 − e⁻²。 -/
theorem witness_gauss_trace_X :
    kernelGramTrace KernelFullDistribution.gaussKer witnessX = 1 - Real.exp (-2) := by
  rw [kernelGramTrace_eq KernelFullDistribution.gaussKer witnessX (by norm_num)]
  simp [kernelGram, witnessX, KernelFullDistribution.witnessX, KernelFullDistribution.gaussKer,
        Fin.sum_univ_two] <;> ring

/-- 中心化 Gaussian Gram 在 Y 上的迹 = 11/3 − (2/3)e⁻⁹ᐟ² − e⁻² − 2e⁻¹ᐟ²。 -/
theorem witness_gauss_trace_Y :
    kernelGramTrace KernelFullDistribution.gaussKer witnessY =
      (11 / 3 : ℝ) - (2 / 3 : ℝ) * Real.exp (-(9 / 2 : ℝ))
      - Real.exp (-2) - 2 * Real.exp (-(1 / 2 : ℝ)) := by
  rw [kernelGramTrace_eq KernelFullDistribution.gaussKer witnessY (by norm_num)]
  simp [kernelGram, witnessY, KernelFullDistribution.witnessY, KernelFullDistribution.gaussKer,
        Fin.sum_univ_six] <;> ring

/-- 关键严格不等式：4 > e⁻⁹ᐟ² + 3·e⁻¹ᐟ²（因 −9/2 < 0、−1/2 < 0，由 Real.exp_lt_one_iff
    得两个指数都严格 < 1）。无需 Bernoulli 有理界——比 MMD 证明更简单。 -/
lemma exp_bound_for_trace :
    Real.exp (-(9 / 2 : ℝ)) + 3 * Real.exp (-(1 / 2 : ℝ)) < 4 := by
  have h1 : Real.exp (-(9 / 2 : ℝ)) < 1 := Real.exp_lt_one_iff.mpr (by norm_num)
  have h2 : Real.exp (-(1 / 2 : ℝ)) < 1 := Real.exp_lt_one_iff.mpr (by norm_num)
  linarith

/-- 未归一化 Gaussian 核迹不等式：X < Y。
    迹是谱的一阶幂和，故可说明两个 Gram 的谱不同；但“取迹”不满足谱势唯一零点公理，
    且这里没有计算 `K_c/n` 上具体合法 ρ 的损失，因此不能据此声称核谱势族严格强于二阶。 -/
theorem witness_gauss_trace_X_lt_Y :
    kernelGramTrace KernelFullDistribution.gaussKer witnessX <
    kernelGramTrace KernelFullDistribution.gaussKer witnessY := by
  rw [witness_gauss_trace_X, witness_gauss_trace_Y]
  have h : (8 / 3 : ℝ) - (2 / 3 : ℝ) * Real.exp (-(9 / 2 : ℝ)) - 2 * Real.exp (-(1 / 2 : ℝ)) > 0 := by
    have : (4 : ℝ) > Real.exp (-(9 / 2 : ℝ)) + 3 * Real.exp (-(1 / 2 : ℝ)) := exp_bound_for_trace
    linarith
  linarith

/-- 综合：X 与 Y 二阶谱迹（/n）相同，但 Gaussian 核谱迹不同。
    注意：这里的 Gaussian 比较是**未除以 n 的迹**，不是 `K_c/n` 的谱势损失。 -/
theorem witness_kernel_spectral_trace_distinction :
    kernelGramTrace KernelFullDistribution.linKer witnessX / (2 : ℝ) =
      kernelGramTrace KernelFullDistribution.linKer witnessY / (6 : ℝ) ∧
    kernelGramTrace KernelFullDistribution.gaussKer witnessX ≠
      kernelGramTrace KernelFullDistribution.gaussKer witnessY := by
  exact ⟨witness_second_order_trace_equal, ne_of_lt witness_gauss_trace_X_lt_Y⟩

/-- 兼容旧名，但名称中的 “strictly_stronger” 只表示上述迹区分；
    它不是合法谱势 ρ 的损失不等式，也不是 `K_c/n` 口径下的严格强弱证明。 -/
theorem witness_kernel_spectral_strictly_stronger :
    kernelGramTrace KernelFullDistribution.linKer witnessX / (2 : ℝ) =
      kernelGramTrace KernelFullDistribution.linKer witnessY / (6 : ℝ) ∧
    kernelGramTrace KernelFullDistribution.gaussKer witnessX ≠
      kernelGramTrace KernelFullDistribution.gaussKer witnessY :=
  witness_kernel_spectral_trace_distinction

/- ======================================================================== -/
-- 6. 同 n 与 K_c/n 口径：重复 X 构造及归一化迹方向检查
/- ======================================================================== -/

/-- 将二点 witness 各重复三次，得到与 Y 相同样本数 n=6 的 batch。 -/
def witnessX6 : Fin 6 → ℝ := fun i => if i.val < 3 then -1 else 1

theorem witnessX6_mean_zero : KernelFullDistribution.mean1D 6 witnessX6 = 0 := by
  simp [KernelFullDistribution.mean1D, witnessX6, Fin.sum_univ_six] <;> norm_num

theorem witnessX6_variance_one : KernelFullDistribution.variance1D 6 witnessX6 = 1 := by
  simp [KernelFullDistribution.variance1D, witnessX6, KernelFullDistribution.mean1D,
    Fin.sum_univ_six] <;> norm_num

/-- 重复样本不改变均值/方差；X6 与 Y6 的一阶、二阶矩相同。 -/
theorem witnessX6_Y_same_mean_variance :
    KernelFullDistribution.mean1D 6 witnessX6 = KernelFullDistribution.mean1D 6 witnessY ∧
    KernelFullDistribution.variance1D 6 witnessX6 =
      KernelFullDistribution.variance1D 6 witnessY := by
  rw [witnessX6_mean_zero, witnessX6_variance_one,
    KernelFullDistribution.witnessY_mean_zero, KernelFullDistribution.witnessY_variance_one]
  exact ⟨rfl, rfl⟩

/-- 重复三次使核 Gram 迹恰为原二点 batch 的三倍。 -/
theorem witness_gauss_trace_X6 :
    kernelGramTrace KernelFullDistribution.gaussKer witnessX6 =
      3 * (1 - Real.exp (-2)) := by
  rw [kernelGramTrace_eq KernelFullDistribution.gaussKer witnessX6 (by norm_num)]
  simp only [KernelFullDistribution.gaussKer]
  simp [witnessX6, Fin.sum_univ_six]
  <;> ring

/-- 同 n=6 时，重复 X 的未归一化 Gaussian 迹严格大于 Y。
    这与原二点 `X2 < Y6` 的方向不同，说明直接比较不同 n 的未归一化迹会产生误导。 -/
theorem witness_gauss_trace_Y_lt_X6 :
    kernelGramTrace KernelFullDistribution.gaussKer witnessY <
      kernelGramTrace KernelFullDistribution.gaussKer witnessX6 := by
  rw [witness_gauss_trace_X6, witness_gauss_trace_Y]
  have hc := KernelFullDistribution.exp_ge_bernoulli (-1 / 2) 10 (by norm_num) (by norm_num)
  have hc' : (19 / 20 : ℝ) ^ 10 ≤ Real.exp (-1 / 2) := by
    convert hc using 1 <;> norm_num
  have hc59 : (59 / 100 : ℝ) ≤ Real.exp (-1 / 2) :=
    le_trans (by norm_num) hc'
  have he2 := KernelFullDistribution.exp_ge_bernoulli 2 4 (by norm_num) (by norm_num)
  have he2' : (3 / 2 : ℝ) ^ 4 ≤ Real.exp 2 := by
    convert he2 using 1 <;> norm_num
  have h5 : (5 : ℝ) < Real.exp 2 := lt_of_lt_of_le (by norm_num) he2'
  have hb : Real.exp (-2) < 1 / 5 := by
    rw [Real.exp_neg]
    have hepos : 0 < Real.exp 2 := Real.exp_pos 2
    have h := one_div_lt_one_div_of_lt (by norm_num : (0 : ℝ) < 5) h5
    simpa using h
  have ha : 0 < Real.exp (-(9 / 2 : ℝ)) := Real.exp_pos _
  linarith

/-- 同 n=6 的归一化迹：Y 的 `tr(K_c)/6` 严格小于 X6。
    原 X2/Y6 的未归一化方向是 X2<Y6；统一 n 后为 Y<X6。故不能用原 witness
    的迹方向推断同一个 `K_c/n` 谱势损失的大小或严格强弱。 -/
theorem witness_normalized_gauss_trace_Y_lt_X6 :
    kernelGramTrace KernelFullDistribution.gaussKer witnessY / (6 : ℝ) <
      kernelGramTrace KernelFullDistribution.gaussKer witnessX6 / (6 : ℝ) := by
  have hpos : (0 : ℝ) < 6 := by norm_num
  exact (div_lt_div_iff_of_pos_right hpos).mpr witness_gauss_trace_Y_lt_X6

/-- 二阶线性核的归一化迹在 X6 与 Y 上相同（都等于方差 1）。 -/
theorem witness_second_order_trace_X6_Y_equal :
    kernelGramTrace KernelFullDistribution.linKer witnessX6 / (6 : ℝ) =
      kernelGramTrace KernelFullDistribution.linKer witnessY / (6 : ℝ) := by
  rw [linear_kernel_trace_eq_n_variance 6 witnessX6 (by norm_num),
      linear_kernel_trace_eq_n_variance 6 witnessY (by norm_num),
      witnessX6_variance_one, KernelFullDistribution.witnessY_variance_one]
  <;> norm_num

/- ======================================================================== -/
-- 7. 常数 batch 的双重居中 Gram 精确为零（§2.2.13.8.7 第1项）
/- ======================================================================== -/

/-- 若所有样本等于同一个 z0，则任意核的 Gram 每一行均值、全局均值都等于 k z0 z0。
    因而每个双重居中元素 k₀ − k₀ − k₀ + k₀ = 0。
    这里只要求 n>0；不要求核对称、正定、连续或为 RBF。 -/
theorem kernel_collapse_centered_zero (k : ℝ → ℝ → ℝ) {n : ℕ}
    (X : Fin n → ℝ) (z0 : ℝ) (hn : 0 < n) (hconst : ∀ i, X i = z0) :
    ∀ i j : Fin n, centeredKernelGram k X i j = 0 := by
  have hk : ∀ i j, k (X i) (X j) = k z0 z0 := by
    intro i j
    rw [hconst i, hconst j]
  have hrow : ∀ i, rowMean k X i = k z0 z0 := by
    intro i
    simp only [rowMean]
    have hsum : (∑ j : Fin n, k (X i) (X j)) = (n : ℝ) * k z0 z0 := by
      rw [Finset.sum_congr rfl (fun j _ => hk i j), Finset.sum_const]
      simp
    rw [hsum]
    field_simp [Nat.cast_ne_zero.mpr hn.ne']
  have hgrand : grandMean k X = k z0 z0 := by
    simp only [grandMean]
    have hsum : (∑ i : Fin n, ∑ j : Fin n, k (X i) (X j)) =
        (n : ℝ) * (n : ℝ) * k z0 z0 := by
      rw [Finset.sum_congr rfl (fun i _ =>
        Finset.sum_congr rfl (fun j _ => hk i j))]
      simp [mul_assoc]
    rw [hsum]
    field_simp [Nat.cast_ne_zero.mpr hn.ne']
  intro i j
  simp only [centeredKernelGram, kernelGram]
  rw [hk i j, hrow i, hrow j, hgrand]
  ring

/-- 常数 batch 的全部核 Gram 特征值取零时，合法谱势的总惩罚为 n·ρ(0)。
    这里的 lam=0 是谱输入前提，不是由矩阵零自动推导谱定理；矩阵情形的
    `kernel_collapse_centered_zero` 与谱对角化之间的桥梁保持为外部前提。 -/
theorem kernel_collapse_spectral_penalty (sp : SpectralAntiCollapse.SpectralPotential)
    {n : ℕ} :
    kernelSpectralPenalty sp (fun _ : Fin n => 0) = (n : ℝ) * sp.ρ 0 := by
  simp only [kernelSpectralPenalty, SpectralAntiCollapse.spectralPenalty]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  ring

end KernelSpectralPotential
