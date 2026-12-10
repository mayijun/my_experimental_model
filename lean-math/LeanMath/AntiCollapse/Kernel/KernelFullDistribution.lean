/-
# 从协方差（二阶）到全分布：核技巧 / 核谱 —— GPU 友好的高阶推广

## 对照 math.md §2.2.12

回答用户问题：「为什么常见协方差只到二阶？可以推导到全分布吗？」

**结论：可以。** 协方差只到二阶，因为它是**线性特征图** φ(x)=x 的 Gram 矩阵；
线性核 k(x,y)=⟨x,y⟩ 只能配对坐标、只携带二阶统计。把线性核换成**特征核**
（characteristic kernel，如 Gaussian RBF），核 Gram 矩阵的谱 / MMD 就携带
**全分布**信息：Gaussian 核的均值嵌入 μ_P = E[k(X,·)] 是单射（P = Q ⟺ μ_P = μ_Q），
故匹配它 = 匹配整个分布。

**为什么是纯 ℝ 代数（无需测度论）**：本文件形式化「向全分布推广」的**可机器检验核心**——
存在两个有限 batch，它们的均值与方差（即全部二阶统计）完全相同，但 Gaussian 核的
MMD² > 0（核机制能区分、二阶不能）。这证明核机制严格强于二阶统计。
「Gaussian 核特征 ⇒ 均值嵌入单射」是标准定理（需测度论 / Fourier 唯一性），
math.md §2.2.12 以 prose 记录，不在本纯代数 Lean 中证明（与 §1.0 的证明边界 同口径）。

## GPU 友善性
MMD²(X,Y) = (1/n²)Σᵢⱼ k(xᵢ,xⱼ) + (1/m²)Σᵢⱼ k(yᵢ,yⱼ) − (2/(nm))Σᵢⱼ k(xᵢ,yⱼ)：
k 的 Gram 矩阵由一次 matmul（线性核）或逐元素 exp（Gaussian 核）得到，纯张量运算、
batch 完全并行、无跨样本串行依赖；连续 k 保持 Z 连续性契约（不引入量化瓶颈）。

`lake build` 通过、无 sorry / 无新增公理。
-/

import Mathlib

open Real BigOperators Finset

namespace KernelFullDistribution

/- ======================================================================== -/
-- 辅助：Bernoulli 有理界（把 Real.exp 的比较化为有理比较，交给 norm_num）
/- ======================================================================== -/

lemma pow_mono {a b : ℝ} (ha : 0 ≤ a) (h : a ≤ b) (n : ℕ) : a ^ n ≤ b ^ n := by
  induction n with
  | zero => norm_num
  | succ n ih =>
    have hb : 0 ≤ b := le_trans ha h
    have h1 : a * a ^ n ≤ b * a ^ n := mul_le_mul_of_nonneg_right h (pow_nonneg ha n)
    have h2 : b * a ^ n ≤ b * b ^ n := mul_le_mul_of_nonneg_left ih hb
    have h12 : a * a ^ n ≤ b * b ^ n := le_trans h1 h2
    have ha_comm : a * a ^ n = a ^ (n + 1) := by ring
    have hb_comm : b * b ^ n = b ^ (n + 1) := by ring
    rw [←ha_comm, ←hb_comm]; exact h12

/-- e^x ≥ (1 + x/k)^k，要求底 1+x/k ≥ 0（即 x ≥ -k）。 -/
lemma exp_ge_bernoulli (x : ℝ) (k : ℕ) (hk : 0 < k) (hbase : 0 ≤ 1 + x / (k : ℝ)) :
    (1 + x / (k : ℝ)) ^ k ≤ Real.exp x := by
  have hkne : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hk.ne'
  have hkmul : (k : ℝ) * (x / (k : ℝ)) = x := by field_simp [hkne]
  have heq : Real.exp x = (Real.exp (x / (k : ℝ))) ^ k := by
    rw [← Real.exp_nat_mul (x / (k : ℝ)) k, hkmul]
  rw [heq]
  have h2 : 1 + x / (k : ℝ) ≤ Real.exp (x / (k : ℝ)) := by
    linarith [Real.add_one_le_exp (x / (k : ℝ))]
  exact pow_mono hbase h2 k

/-- e^x ≤ (1 - x/k)^(-k)，要求 x < k。 -/
lemma exp_le_bernoulli (x : ℝ) (k : ℕ) (hk : 0 < k) (h : x < (k : ℝ)) :
    Real.exp x ≤ ((1 - x / (k : ℝ))⁻¹) ^ k := by
  have hkne : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hk.ne'
  have hkpos : (0 : ℝ) < (k : ℝ) := by positivity
  have hpos : 0 < 1 - x / (k : ℝ) := by
    have hdiv : x / (k : ℝ) < 1 := (div_lt_one hkpos).mpr h
    linarith
  have hkmul : (k : ℝ) * (x / (k : ℝ)) = x := by field_simp [hkne]
  have heq : Real.exp x = (Real.exp (x / (k : ℝ))) ^ k := by
    rw [← Real.exp_nat_mul (x / (k : ℝ)) k, hkmul]
  rw [heq]
  set y := x / (k : ℝ) with hy
  have h41 : 1 - y ≤ Real.exp (-y) := by linarith [Real.add_one_le_exp (-y)]
  have h4 : 1 - y ≤ (Real.exp y)⁻¹ := by rw [Real.exp_neg] at h41; exact h41
  have hi : Real.exp y ≤ (1 - y)⁻¹ := (le_inv_comm₀ (Real.exp_pos y) hpos).mpr h4
  exact pow_mono (Real.exp_pos y).le hi k

/- ======================================================================== -/
-- 定义
/- ======================================================================== -/

noncomputable def mean1D (n : ℕ) (X : Fin n → ℝ) : ℝ := (∑ i : Fin n, X i) / (n : ℝ)

noncomputable def variance1D (n : ℕ) (X : Fin n → ℝ) : ℝ :=
  (∑ i : Fin n, (X i - mean1D n X) ^ 2) / (n : ℝ)

/-- 有限样本（有偏）MMD²：E_{XX'}k + E_{YY'}k − 2 E_{XY}k。 -/
noncomputable def kernelMMD2 (k : ℝ → ℝ → ℝ) {n m : ℕ}
    (X : Fin n → ℝ) (Y : Fin m → ℝ) : ℝ :=
  (∑ i : Fin n, ∑ j : Fin n, k (X i) (X j)) / ((n : ℝ) * (n : ℝ))
  + (∑ i : Fin m, ∑ j : Fin m, k (Y i) (Y j)) / ((m : ℝ) * (m : ℝ))
  - 2 * (∑ i : Fin n, ∑ j : Fin m, k (X i) (Y j)) / ((n : ℝ) * (m : ℝ))

/-- Gaussian RBF 核（特征核）：k(u,v) = exp(−‖u−v‖²/2)。一维即 exp(−(u−v)²/2)。 -/
noncomputable def gaussKer (u v : ℝ) : ℝ := Real.exp (-(u - v) ^ 2 / 2)

/-- 线性核：k(u,v) = u·v。其 Gram = 中心化后的协方差，只到二阶。 -/
def linKer (u v : ℝ) : ℝ := u * v

/- ======================================================================== -/
-- 一般事实
/- ======================================================================== -/

theorem mmd2_self_zero (k : ℝ → ℝ → ℝ) {n : ℕ} (hn : 0 < n) (X : Fin n → ℝ) :
    kernelMMD2 k X X = 0 := by
  simp [kernelMMD2, mul_comm]
  <;> field_simp
  <;> ring

/-- 线性核的 MMD² 只依赖均值：MMD²_lin(X,Y) = (μ_X − μ_Y)²。
    这说明：即使用 MMD 框架，**线性核**也只能看到一阶矩；要超越二阶必须用非线性（特征）核。 -/
theorem mmd2_lin_eq_mean_dist_sq {n m : ℕ} (hn : 0 < n) (hm : 0 < m)
    (X : Fin n → ℝ) (Y : Fin m → ℝ) :
    kernelMMD2 linKer X Y = (mean1D n X - mean1D m Y) ^ 2 := by
  have hXX : (∑ i : Fin n, ∑ j : Fin n, linKer (X i) (X j)) = (∑ i : Fin n, X i) ^ 2 := by
    simp only [linKer]; rw [← Fintype.sum_mul_sum]; ring
  have hYY : (∑ i : Fin m, ∑ j : Fin m, linKer (Y i) (Y j)) = (∑ i : Fin m, Y i) ^ 2 := by
    simp only [linKer]; rw [← Fintype.sum_mul_sum]; ring
  have hXY : (∑ i : Fin n, ∑ j : Fin m, linKer (X i) (Y j)) = (∑ i : Fin n, X i) * (∑ j : Fin m, Y j) := by
    simp only [linKer]; rw [← Fintype.sum_mul_sum]
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have hm' : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
  simp only [kernelMMD2, mean1D]
  rw [hXX, hYY, hXY]
  field_simp [hn', hm']; ring

/- ======================================================================== -/
-- Witness：X = {−1, 1}，Y = {−2, 1, 1, 0, 0, 0}
-- 二者均值 = 0、方差 = 1（全部二阶统计一致），但 Gaussian 核 MMD² > 0。
/- ======================================================================== -/

def witnessX : Fin 2 → ℝ := fun i => if i = 0 then (-1 : ℝ) else 1

def witnessY : Fin 6 → ℝ := fun i =>
  if i = 0 then -2 else if i = 1 then 1 else if i = 2 then 1 else 0

theorem witnessX_mean_zero : mean1D 2 witnessX = 0 := by
  simp [mean1D, witnessX, Fin.sum_univ_two] <;> norm_num

theorem witnessY_mean_zero : mean1D 6 witnessY = 0 := by
  simp [mean1D, witnessY, Fin.sum_univ_six] <;> norm_num

theorem witnessX_variance_one : variance1D 2 witnessX = 1 := by
  rw [variance1D, witnessX_mean_zero]
  simp [witnessX, Fin.sum_univ_two] <;> norm_num

theorem witnessY_variance_one : variance1D 6 witnessY = 1 := by
  rw [variance1D, witnessY_mean_zero]
  simp [witnessY, Fin.sum_univ_six] <;> norm_num

/-- X 与 Y 二阶统计完全一致：均值都为 0、方差都为 1。
    因此任何只依赖均值与协方差（二阶矩）的反塌缩损失（含谱势族 / GSP 在协方差上的点目标）
    对 X 与 Y 给出完全相同的值——二阶族无法区分二者。 -/
theorem witness_equal_second_order :
    mean1D 2 witnessX = mean1D 6 witnessY ∧ variance1D 2 witnessX = variance1D 6 witnessY := by
  exact ⟨by rw [witnessX_mean_zero, witnessY_mean_zero],
          by rw [witnessX_variance_one, witnessY_variance_one]⟩

/-- 把 witness 的 MMD² 展开为闭式：5/9 + (1/3)e⁻² − (5/6)e⁻¹ᐟ² − (1/18)e⁻⁹ᐟ²。 -/
theorem witness_mmd2_closed_form :
    kernelMMD2 gaussKer witnessX witnessY =
      (5 / 9 : ℝ) + (1 / 3 : ℝ) * Real.exp (-2)
      - (5 / 6 : ℝ) * Real.exp (-(1 / 2 : ℝ))
      - (1 / 18 : ℝ) * Real.exp (-(9 / 2 : ℝ)) := by
  have hXX : (∑ i : Fin 2, ∑ j : Fin 2, gaussKer (witnessX i) (witnessX j)) =
        (2 : ℝ) + 2 * Real.exp (-2) := by
    simp [gaussKer, witnessX, Fin.sum_univ_two] <;> ring
  have hYY : (∑ i : Fin 6, ∑ j : Fin 6, gaussKer (witnessY i) (witnessY j)) =
        (14 : ℝ) + 4 * Real.exp (-(9 / 2 : ℝ)) + 6 * Real.exp (-2) + 12 * Real.exp (-(1 / 2 : ℝ)) := by
    simp [gaussKer, witnessY, Fin.sum_univ_six] <;> ring
  have hXY : (∑ i : Fin 2, ∑ j : Fin 6, gaussKer (witnessX i) (witnessY j)) =
        (2 : ℝ) + 7 * Real.exp (-(1 / 2 : ℝ)) + 2 * Real.exp (-2) + Real.exp (-(9 / 2 : ℝ)) := by
    simp [gaussKer, witnessX, witnessY, Fin.sum_univ_two, Fin.sum_univ_six] <;> ring
  rw [kernelMMD2, hXX, hYY, hXY]
  <;> norm_num
  <;> ring

/-- 主结论：二阶统计完全相同（mean=0, var=1）的两个 batch，Gaussian 核 MMD² 严格为正。
    即：核机制携带二阶统计之外的分布信息——协方差 / 谱势族 / GSP 的协方差点目标都无法
    区分 X 与 Y，但 Gaussian 核 MMD 可以。这就是「从二阶推导到全分布」的可检验证据。 -/
theorem equal_second_order_but_gaussian_mmd2_pos :
    mean1D 2 witnessX = mean1D 6 witnessY
    ∧ variance1D 2 witnessX = variance1D 6 witnessY
    ∧ 0 < kernelMMD2 gaussKer witnessX witnessY := by
  have hsec := witness_equal_second_order
  have hpos : 0 < kernelMMD2 gaussKer witnessX witnessY := by
    rw [witness_mmd2_closed_form]
    -- Bernoulli 有理界：下界正项 e^{-2}、上界负项 e^{-1/2}, e^{-9/2}，再交给 norm_num
    have he2 : ((15 : ℝ) / 16) ^ 32 ≤ Real.exp (-2) := by
      have h := exp_ge_bernoulli (-2) 32 (by norm_num) (by norm_num)
      norm_num at h ⊢; exact h
    have he12 : ((9 : ℝ) / 8) ^ 4 ≤ Real.exp (1 / 2 : ℝ) := by
      have h := exp_ge_bernoulli (1 / 2 : ℝ) 4 (by norm_num) (by norm_num)
      norm_num at h ⊢; exact h
    have he12' : Real.exp (-(1 / 2 : ℝ)) ≤ ((8 : ℝ) / 9) ^ 4 := by
      have hi : 1 / Real.exp (1 / 2 : ℝ) ≤ 1 / (((9 : ℝ) / 8) ^ 4) :=
        one_div_le_one_div_of_le (by positivity) he12
      have eq1 : Real.exp (-(1 / 2 : ℝ)) = 1 / Real.exp (1 / 2 : ℝ) := by
        rw [Real.exp_neg]; ring
      have eq2 : (1 : ℝ) / (((9 : ℝ) / 8) ^ 4) = ((8 : ℝ) / 9) ^ 4 := by ring
      rw [eq1, ←eq2]; exact hi
    have he92 : ((3 : ℝ) / 2) ^ 9 ≤ Real.exp (9 / 2 : ℝ) := by
      have h := exp_ge_bernoulli (9 / 2 : ℝ) 9 (by norm_num) (by norm_num)
      norm_num at h ⊢; exact h
    have he92' : Real.exp (-(9 / 2 : ℝ)) ≤ ((2 : ℝ) / 3) ^ 9 := by
      have hi : 1 / Real.exp (9 / 2 : ℝ) ≤ 1 / (((3 : ℝ) / 2) ^ 9) :=
        one_div_le_one_div_of_le (by positivity) he92
      have eq1 : Real.exp (-(9 / 2 : ℝ)) = 1 / Real.exp (9 / 2 : ℝ) := by
        rw [Real.exp_neg]; ring
      have eq2 : (1 : ℝ) / (((3 : ℝ) / 2) ^ 9) = ((2 : ℝ) / 3) ^ 9 := by ring
      rw [eq1, ←eq2]; exact hi
    set lb : ℝ := (5 / 9 : ℝ) + (1 / 3 : ℝ) * (((15 : ℝ) / 16) ^ 32)
      - (5 / 6 : ℝ) * (((8 : ℝ) / 9) ^ 4) - (1 / 18 : ℝ) * (((2 : ℝ) / 3) ^ 9) with hlbdef
    have a : (1 / 3 : ℝ) * (((15 : ℝ) / 16) ^ 32) ≤ (1 / 3 : ℝ) * Real.exp (-2) :=
      mul_le_mul_of_nonneg_left he2 (by norm_num)
    have b : (5 / 6 : ℝ) * Real.exp (-(1 / 2 : ℝ)) ≤ (5 / 6 : ℝ) * (((8 : ℝ) / 9) ^ 4) :=
      mul_le_mul_of_nonneg_left he12' (by norm_num)
    have c : (1 / 18 : ℝ) * Real.exp (-(9 / 2 : ℝ)) ≤ (1 / 18 : ℝ) * (((2 : ℝ) / 3) ^ 9) :=
      mul_le_mul_of_nonneg_left he92' (by norm_num)
    have hlb : lb ≤ (5 / 9 : ℝ) + (1 / 3 : ℝ) * Real.exp (-2)
        - (5 / 6 : ℝ) * Real.exp (-(1 / 2 : ℝ)) - (1 / 18 : ℝ) * Real.exp (-(9 / 2 : ℝ)) := by
      simp only [hlbdef]; linarith
    have hmain : 0 < lb := by simp only [hlbdef]; norm_num
    linarith
  exact ⟨hsec.1, hsec.2, hpos⟩

/- ======================================================================== -/
-- 有限维特征图：MMD² = ‖mean φ(X) − mean φ(Y)‖² ≥ 0
/- ======================================================================== -/

/-- 对显式有限维特征图 φ，核定义为特征向量点积。
    这覆盖线性核与有限多项式特征；不声称所有正定核都有有限维表示。 -/
def featureKernel {r : ℕ} (φ : ℝ → Fin r → ℝ) (u v : ℝ) : ℝ :=
  ∑ a : Fin r, φ u a * φ v a

/-- 有限特征图的经验 MMD² 等于两个经验特征均值之差的平方范数。
    n,m>0 用于均值分母；不要求 n=m，也不要求 X/Y 同分布。 -/
theorem kernelMMD2_feature_eq_norm_sq {n m r : ℕ} (hn : 0 < n) (hm : 0 < m)
    (φ : ℝ → Fin r → ℝ) (X : Fin n → ℝ) (Y : Fin m → ℝ) :
    kernelMMD2 (featureKernel φ) X Y =
      ∑ a : Fin r,
        ((∑ i : Fin n, φ (X i) a) / (n : ℝ)
          - (∑ j : Fin m, φ (Y j) a) / (m : ℝ)) ^ 2 := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have hm' : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
  simp only [kernelMMD2, featureKernel]
  -- Exchange the finite feature/sample sums, then expand each squared coordinate.
  have hswapXX : (∑ i : Fin n, ∑ j : Fin n, ∑ a : Fin r,
      φ (X i) a * φ (X j) a) =
      ∑ a : Fin r, ∑ i : Fin n, ∑ j : Fin n, φ (X i) a * φ (X j) a := by
    rw [Finset.sum_congr rfl (fun _ _ => Finset.sum_comm), Finset.sum_comm]
  have hswapYY : (∑ i : Fin m, ∑ j : Fin m, ∑ a : Fin r,
      φ (Y i) a * φ (Y j) a) =
      ∑ a : Fin r, ∑ i : Fin m, ∑ j : Fin m, φ (Y i) a * φ (Y j) a := by
    rw [Finset.sum_congr rfl (fun _ _ => Finset.sum_comm), Finset.sum_comm]
  have hswapXY : (∑ i : Fin n, ∑ j : Fin m, ∑ a : Fin r,
      φ (X i) a * φ (Y j) a) =
      ∑ a : Fin r, ∑ i : Fin n, ∑ j : Fin m, φ (X i) a * φ (Y j) a := by
    rw [Finset.sum_congr rfl (fun _ _ => Finset.sum_comm), Finset.sum_comm]
  rw [hswapXX, hswapYY, hswapXY]
  have hxx : ∀ a : Fin r,
      (∑ i : Fin n, φ (X i) a) * (∑ j : Fin n, φ (X j) a) =
        ∑ i : Fin n, ∑ j : Fin n, φ (X i) a * φ (X j) a := by
    intro a; rw [Finset.sum_mul_sum]
  have hyy : ∀ a : Fin r,
      (∑ i : Fin m, φ (Y i) a) * (∑ j : Fin m, φ (Y j) a) =
        ∑ i : Fin m, ∑ j : Fin m, φ (Y i) a * φ (Y j) a := by
    intro a; rw [Finset.sum_mul_sum]
  have hxy : ∀ a : Fin r,
      (∑ i : Fin n, φ (X i) a) * (∑ j : Fin m, φ (Y j) a) =
        ∑ i : Fin n, ∑ j : Fin m, φ (X i) a * φ (Y j) a := by
    intro a; rw [Finset.sum_mul_sum]
  simp only [← hxx, ← hyy, ← hxy]
  rw [show (∑ a : Fin r, (∑ i : Fin n, φ (X i) a) * (∑ j : Fin n, φ (X j) a)) /
      ((n : ℝ) * (n : ℝ)) =
      ∑ a : Fin r, ((∑ i : Fin n, φ (X i) a) * (∑ j : Fin n, φ (X j) a)) /
        ((n : ℝ) * (n : ℝ)) by rw [Finset.sum_div],
    show (∑ a : Fin r, (∑ i : Fin m, φ (Y i) a) * (∑ j : Fin m, φ (Y j) a)) /
      ((m : ℝ) * (m : ℝ)) =
      ∑ a : Fin r, ((∑ i : Fin m, φ (Y i) a) * (∑ j : Fin m, φ (Y j) a)) /
        ((m : ℝ) * (m : ℝ)) by rw [Finset.sum_div],
    show (2 * ∑ a : Fin r, (∑ i : Fin n, φ (X i) a) * (∑ j : Fin m, φ (Y j) a)) /
      ((n : ℝ) * (m : ℝ)) =
      ∑ a : Fin r, (2 * (∑ i : Fin n, φ (X i) a) * (∑ j : Fin m, φ (Y j) a)) /
        ((n : ℝ) * (m : ℝ)) by
      rw [Finset.mul_sum, Finset.sum_div]
      apply Finset.sum_congr rfl; intro a _; ring]
  rw [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro a _
  field_simp [hn', hm']
  ring

/-- 有限特征图经验 MMD² 非负。 -/
theorem kernelMMD2_feature_nonneg {n m r : ℕ} (hn : 0 < n) (hm : 0 < m)
    (φ : ℝ → Fin r → ℝ) (X : Fin n → ℝ) (Y : Fin m → ℝ) :
    0 ≤ kernelMMD2 (featureKernel φ) X Y := by
  rw [kernelMMD2_feature_eq_norm_sq hn hm φ X Y]
  exact Finset.sum_nonneg (fun a _ => sq_nonneg _)

/-- 一维恒等特征图给出线性核，因此有限样本线性 MMD² 非负。
    这与 `mmd2_lin_eq_mean_dist_sq` 的均值差公式一致，但不涉及 Gaussian。 -/
theorem kernelMMD2_lin_nonneg {n m : ℕ} (hn : 0 < n) (hm : 0 < m)
    (X : Fin n → ℝ) (Y : Fin m → ℝ) :
    0 ≤ kernelMMD2 linKer X Y := by
  have hk : linKer = featureKernel (r := 1) (fun x _ => x) := by
    funext u v
    simp [linKer, featureKernel]
  rw [hk]
  exact kernelMMD2_feature_nonneg hn hm (fun x _ => x) X Y

end KernelFullDistribution
