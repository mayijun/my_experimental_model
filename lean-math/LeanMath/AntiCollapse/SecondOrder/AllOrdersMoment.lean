import Mathlib
import LeanMath.AntiCollapse.SecondOrder.CumulativeMemory
import LeanMath.AntiCollapse.ReadoutCollapse.AcBufferH

open BigOperators Finset
open CumulativeMemory (mean_direct mu_w m1_mean_eq m1_m2_eq m2On m3On m4On)
open AcBufferH (meanOn residual_sum_zero sum_eq_card_mul_mean)

/-! # 全阶中心矩的在线等价与梯度局部性（math.md §2.2.14 方向 A 的全阶推广）

把 `CumulativeMemory` 中已证到三阶 / 四阶的 Pébay 在线递推与梯度局部性，**推广到任意阶**
$k\in\mathbb N$。核心是一个对所有 $k$ 统一的中心平移恒等式（二项式定理），它同时蕴含：

  - **全阶在线等价**（`mk_eq`）：在线递推 `moments_w` 与全量直接计算 `mk_direct` 对任意
    $k,n$ 逐元素相等——有限步归纳，纯 $\mathbb R$ 代数，是 `m1_m2_eq` / `a1_m3_eq` /
    `a1_m4_eq` 的统一推广。
  - **M2 高阶梯度局部性**：固定目标损失对当前 block 聚合量的导数只经当前 block 的
    $(\mu_B,\{M_{j,B}\}_{j\le k})$ 传递，旧数据只以常数进入——补 `m2_grad_wrt_mB2` 到
    高阶的缺口（上一轮审计指出 A 部分缺这条）。

与 `CumulativeMemory` 的关系：不重复证明，引用其 `mean_direct` / `mu_w` / `m1_mean_eq`，
并把已有的 k=2,3,4 结论作为本文件全阶定理的实例。保持无 sorry、无新增公理。
-/

namespace AllOrdersMoment

variable {n : ℕ}

/-! ## 通用中心平移恒等式（任意阶） -/

/-- **全阶中心平移**：把 $\sum_{i\in s}(f_i-m')^k$ 的中心从 $m$ 移到 $m'$，等于
    $\sum_{j=0}^k \binom{k}{j}\bigl(\sum_{i\in s}(f_i-m)^j\bigr)(m-m')^{k-j}$。
    这是 `sum_sq_shift_center` / `sum_cube_shift_center` / `sum_fourth_shift_center`
    对任意 $k$ 的统一推广，是全阶在线等价与全阶批组合的共同代数根基（二项式定理）。 -/
lemma sum_pow_shift_center {α : Type _} [DecidableEq α] (s : Finset α) (f : α → ℝ)
    (m m' : ℝ) (k : ℕ) :
    ∑ i ∈ s, (f i - m') ^ k
    = ∑ j ∈ range (k + 1), (k.choose j : ℝ) * (m - m') ^ (k - j) * (∑ i ∈ s, (f i - m) ^ j) := by
  have h_exp : ∀ i ∈ s, (f i - m') ^ k
      = ∑ j ∈ range (k + 1), (k.choose j : ℝ) * (f i - m) ^ j * (m - m') ^ (k - j) := by
    intro i _
    have h : (f i - m') = (f i - m) + (m - m') := by ring
    rw [h]
    rw [add_pow]
    apply Finset.sum_congr rfl
    intro j _
    ring
  rw [Finset.sum_congr rfl (fun i hi => h_exp i hi)]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  have h_each : ∀ i ∈ s, (k.choose j : ℝ) * (f i - m) ^ j * (m - m') ^ (k - j)
      = (k.choose j : ℝ) * (m - m') ^ (k - j) * (f i - m) ^ j := by
    intro i _; ring
  rw [Finset.sum_congr rfl h_each, Finset.mul_sum]

/-! ## 全阶在线矩：定义与等价性 -/

/-- 直接（全量）$k$ 阶未缩放中心矩：$M_k^{\mathrm{dir}}(n)=\sum_{i<n}(x_i-\bar x_n)^k$。
    推广 `m2_direct` / `m3_direct` / `m4_direct` 到任意 $k$。 -/
noncomputable def mk_direct (x : ℕ → ℝ) (k n : ℕ) : ℝ :=
  ∑ i ∈ range n, (x i - mean_direct x n) ^ k

/-- 在线递推维护的所有阶中心矩：`moments_w x n k` 是到第 $n$ 步的 $k$ 阶中心矩。
    初值全 0；递推一步时，对每个 $k$ 用全阶中心平移把已有矩从旧中心 $\mu_n$ 移到新中心
    $\mu_{n+1}$，再加上新样本的贡献。这是 Pébay 2008 在线公式对任意 $k$ 的统一形式：
    $M_k(n{+}1)=\sum_{j=0}^k\binom{k}{j}M_j(n)(\mu_n-\mu_{n+1})^{k-j}+(x_n-\mu_{n+1})^k$。 -/
noncomputable def moments_w (x : ℕ → ℝ) : ℕ → (ℕ → ℝ)
  | 0 => fun _ => 0
  | n + 1 => fun k =>
      let mu := mu_w x n
      let mu' := mu_w x (n + 1)
      (∑ j ∈ range (k + 1), (k.choose j : ℝ) * (mu - mu') ^ (k - j) * (moments_w x n j))
      + (x n - mu') ^ k

/-- **全阶在线等价（`mk_eq`）**：对任意 $k,n$，在线递推 `moments_w x n k` 与全量直接计算
    `mk_direct x k n` 相等。归纳步只用 `sum_pow_shift_center` + 归纳假设
    `∀ j, moments_w x n j = mk_direct x j n`，以及 `m1_mean_eq`（在线均值 = 全量均值）。
    这是 `m1_m2_eq` / `a1_m3_eq` / `a1_m4_eq` 的统一推广。 -/
theorem mk_eq (x : ℕ → ℝ) : ∀ n k, moments_w x n k = mk_direct x k n := by
  intro n
  induction n with
  | zero =>
    intro k
    simp [moments_w, mk_direct, mean_direct]
  | succ n ih =>
    intro k
    set μ := mean_direct x n with hμ
    set μ' := mean_direct x (n + 1) with hμ'
    have hmu : mu_w x n = μ := by rw [m1_mean_eq x n]
    have hmu' : mu_w x (n + 1) = μ' := by rw [m1_mean_eq x (n + 1)]
    have h_shift : ∑ i ∈ range n, (x i - μ') ^ k
        = ∑ j ∈ range (k + 1), (k.choose j : ℝ) * (μ - μ') ^ (k - j) * (mk_direct x j n) := by
      rw [sum_pow_shift_center (range n) x μ μ' k]
      apply Finset.sum_congr rfl
      intro j _
      have h_def : ∑ i ∈ range n, (x i - μ) ^ j = mk_direct x j n := by
        unfold mk_direct; rw [hμ]
      rw [h_def]
    have h_sum_succ : mk_direct x k (n + 1)
        = ∑ i ∈ range n, (x i - μ') ^ k + (x n - μ') ^ k := by
      rw [mk_direct, hμ', Finset.sum_range_succ]
    calc
      moments_w x (n + 1) k
        = (∑ j ∈ range (k + 1), (k.choose j : ℝ) * (μ - μ') ^ (k - j) * (moments_w x n j))
            + (x n - μ') ^ k := by
          rw [moments_w, hmu, hmu']
      _ = (∑ j ∈ range (k + 1), (k.choose j : ℝ) * (μ - μ') ^ (k - j) * (mk_direct x j n))
            + (x n - μ') ^ k := by
          rw [Finset.sum_congr rfl (fun j _ => by rw [ih j])]
      _ = ∑ i ∈ range n, (x i - μ') ^ k + (x n - μ') ^ k := by rw [← h_shift]
      _ = mk_direct x k (n + 1) := h_sum_succ.symm

/-- **推论：已有的 k=2,3,4 在线等价是全阶定理的实例**（不重复证明，仅链接）。 -/
theorem mk_eq_inst2 (x : ℕ → ℝ) (n : ℕ) : moments_w x n 2 = mk_direct x 2 n := mk_eq x n 2
theorem mk_eq_inst3 (x : ℕ → ℝ) (n : ℕ) : moments_w x n 3 = mk_direct x 3 n := mk_eq x n 3
theorem mk_eq_inst4 (x : ℕ → ℝ) (n : ℕ) : moments_w x n 4 = mk_direct x 4 n := mk_eq x n 4

/-! ## 全阶批组合与 M2 高阶梯度局部性（任意阶）

这一节补上一轮审计指出的缺口：`CumulativeMemory` 的 A 部分证了三阶 / 四阶矩的**在线等价**
（A1）与**批组合**（A2），也证了高阶损失的非负 / 检测性（A3/A4），但**没有证高阶损失的
梯度局部性**——即合并矩对旧块原始样本的依赖只经其聚合量传递。这里用**聚合不变性**刻画
梯度局部性（`mk_aggregate_invariance`），对任意阶成立，避免逐阶求导；k=2,3,4 的显式导数
可由 `mk_batch_decompose` 经链式法则机械得到（与 `m2_grad_wrt_mB2` 同套路）。 -/

/-- 任意有限集 s 上的未缩放 $k$ 阶中心矩：$M_k(s)=\sum_{i\in s}(x_i-\bar x_s)^k$。
    推广 `m2On`/`m3On`/`m4On` 到任意 $k$；`mkOn s x 2 = m2On s x`、`mkOn s x 3 = m3On s x`、
    `mkOn s x 4 = m4On s x` 均为定义相等（见下方实例）。 -/
noncomputable def mkOn {n : ℕ} (s : Finset (Fin n)) (x : Fin n → ℝ) (k : ℕ) : ℝ :=
  ∑ i ∈ s, (x i - meanOn s x) ^ k

@[simp] theorem mkOn_eq_m2On {n} (s : Finset (Fin n)) (x : Fin n → ℝ) : mkOn s x 2 = m2On s x := rfl
@[simp] theorem mkOn_eq_m3On {n} (s : Finset (Fin n)) (x : Fin n → ℝ) : mkOn s x 3 = m3On s x := rfl
@[simp] theorem mkOn_eq_m4On {n} (s : Finset (Fin n)) (x : Fin n → ℝ) : mkOn s x 4 = m4On s x := rfl

/-- **全阶批组合（`mk_batch_decompose`，任意 $k$）**：合并（全集）$k$ 阶中心矩等于把每块
    从自身均值 $\bar x_s$ 平移到合并均值 $m$ 后的和，每块展开为
    $\sum_{j=0}^k\binom{k}{j}(\bar x_s-m)^{k-j}M_j(s)$。这是 `a2_m3_batch_welford` /
    `a2_m4_batch_welford` 的统一推广（k=3,4 展开即得显式闭式），且**右端只含块聚合量**
    （块均值与各阶矩，不含块内原始样本）——M2 高阶梯度局部性的代数根基。 -/
theorem mk_batch_decompose {n : ℕ} (x : Fin n → ℝ) (s₁ s₂ : Finset (Fin n))
    (h_disj : Disjoint s₁ s₂) (h_union : s₁ ∪ s₂ = (Finset.univ : Finset (Fin n))) (k : ℕ) :
    mkOn (Finset.univ : Finset (Fin n)) x k
    = ∑ j ∈ range (k + 1), (k.choose j : ℝ)
        * ((meanOn s₁ x - meanOn (Finset.univ : Finset (Fin n)) x) ^ (k - j) * mkOn s₁ x j
            + (meanOn s₂ x - meanOn (Finset.univ : Finset (Fin n)) x) ^ (k - j) * mkOn s₂ x j) := by
  set m := meanOn (Finset.univ : Finset (Fin n)) x with hm
  set m₁ := meanOn s₁ x with hm₁
  set m₂ := meanOn s₂ x with hm₂
  have h₁ : ∑ i ∈ s₁, (x i - m) ^ k
      = ∑ j ∈ range (k + 1), (k.choose j : ℝ) * (m₁ - m) ^ (k - j) * mkOn s₁ x j := by
    rw [sum_pow_shift_center s₁ x m₁ m k]
    apply Finset.sum_congr rfl
    intro j _
    rfl
  have h₂ : ∑ i ∈ s₂, (x i - m) ^ k
      = ∑ j ∈ range (k + 1), (k.choose j : ℝ) * (m₂ - m) ^ (k - j) * mkOn s₂ x j := by
    rw [sum_pow_shift_center s₂ x m₂ m k]
    apply Finset.sum_congr rfl
    intro j _
    rfl
  have h_union_sum : ∑ i ∈ (Finset.univ : Finset (Fin n)), (x i - m) ^ k
      = ∑ i ∈ s₁, (x i - m) ^ k + ∑ i ∈ s₂, (x i - m) ^ k := by
    rw [← h_union, Finset.sum_union h_disj]
  have h_rhs : (∑ j ∈ range (k + 1), (k.choose j : ℝ) * (m₁ - m) ^ (k - j) * mkOn s₁ x j)
      + (∑ j ∈ range (k + 1), (k.choose j : ℝ) * (m₂ - m) ^ (k - j) * mkOn s₂ x j)
      = ∑ j ∈ range (k + 1), (k.choose j : ℝ)
          * ((m₁ - m) ^ (k - j) * mkOn s₁ x j + (m₂ - m) ^ (k - j) * mkOn s₂ x j) := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro j _
    ring
  simpa [mkOn, hm, hm₁, hm₂] using calc
    mkOn (Finset.univ : Finset (Fin n)) x k
      = ∑ i ∈ (Finset.univ : Finset (Fin n)), (x i - m) ^ k := by rfl
    _ = ∑ i ∈ s₁, (x i - m) ^ k + ∑ i ∈ s₂, (x i - m) ^ k := h_union_sum
    _ = (∑ j ∈ range (k + 1), (k.choose j : ℝ) * (m₁ - m) ^ (k - j) * mkOn s₁ x j)
          + (∑ j ∈ range (k + 1), (k.choose j : ℝ) * (m₂ - m) ^ (k - j) * mkOn s₂ x j) := by
        rw [h₁, h₂]
    _ = ∑ j ∈ range (k + 1), (k.choose j : ℝ)
          * ((m₁ - m) ^ (k - j) * mkOn s₁ x j + (m₂ - m) ^ (k - j) * mkOn s₂ x j) := h_rhs

/-- **M2 高阶梯度局部性（`mk_aggregate_invariance`，任意阶）**：若两个数据集在旧块 s₁ 上的
    全部 $j\le k$ 阶聚合量（均值与 $M_j$）相同、在新块 s₂ 上逐样本相同，则合并 $k$ 阶矩相同。
    形式化地说：合并矩对旧块原始样本的依赖**只经其聚合量**传递——保持聚合量不变地扰动旧样本，
    合并矩不变。这是 `m2_grad_wrt_mB2` 的任意阶推广（用聚合不变性刻画梯度局部性，避免逐阶
    求导；k=2,3,4 的显式导数可由 `mk_batch_decompose` 链式法则机械得到）。 -/
theorem mk_aggregate_invariance {n : ℕ} (x y : Fin n → ℝ) (s₁ s₂ : Finset (Fin n))
    (h_disj : Disjoint s₁ s₂) (h_union : s₁ ∪ s₂ = (Finset.univ : Finset (Fin n)))
    (h₁ne : s₁.Nonempty) (h₂ne : s₂.Nonempty) (k : ℕ)
    (h_agg : ∀ j ∈ range (k + 1), mkOn s₁ x j = mkOn s₁ y j)
    (h_mean₁ : meanOn s₁ x = meanOn s₁ y)
    (h_s2 : ∀ i ∈ s₂, x i = y i) :
    mkOn (Finset.univ : Finset (Fin n)) x k = mkOn (Finset.univ : Finset (Fin n)) y k := by
  have h_mean₂ : meanOn s₂ x = meanOn s₂ y := by
    simp [meanOn, Finset.sum_congr rfl h_s2]
  have h_mk₂ : ∀ j ∈ range (k + 1), mkOn s₂ x j = mkOn s₂ y j := by
    intro j _
    have h_eq_sum : ∑ i ∈ s₂, (x i - meanOn s₂ x) ^ j = ∑ i ∈ s₂, (y i - meanOn s₂ y) ^ j := by
      apply Finset.sum_congr rfl
      intro i hi
      rw [h_s2 i hi, h_mean₂]
    simpa [mkOn] using h_eq_sum
  have h_sum₁ : ∑ i ∈ s₁, x i = ∑ i ∈ s₁, y i := by
    rw [sum_eq_card_mul_mean s₁ x h₁ne, sum_eq_card_mul_mean s₁ y h₁ne, h_mean₁]
  have h_sum₂ : ∑ i ∈ s₂, x i = ∑ i ∈ s₂, y i := by
    rw [Finset.sum_congr rfl h_s2]
  have h_pool_mean : meanOn (Finset.univ : Finset (Fin n)) x = meanOn (Finset.univ : Finset (Fin n)) y := by
    simp [meanOn, ← h_union, Finset.sum_union h_disj, h_sum₁, h_sum₂]
  rw [mk_batch_decompose x s₁ s₂ h_disj h_union k,
      mk_batch_decompose y s₁ s₂ h_disj h_union k]
  apply Finset.sum_congr rfl
  intro j hj
  rw [h_agg j hj, h_mk₂ j hj, h_mean₁, h_mean₂, h_pool_mean]

/-! ## 小样本门控：n<2 时高阶峰度不可估计（math.md §2.2.14.8 命题 A5）

单样本的中心矩必为零；若仍计算 `(0−3)²`，得到的是与数据和参数无关的常数伪惩罚。
这里分别证明原 `kurtosisResidual` 在 `n=1` 的正值，以及实现实际使用的 M4 矩估计量
在 `n<2` 时旁路、`n≥2` 时与未门控定义完全相同。 -/

/-- n=1 时每个坐标的四阶中心矩为 0。 -/
theorem fourthMoment_one (d : ℕ) (X : Fin 1 → Fin d → ℝ) (j : Fin d) :
    GeneralizedSpectralAntiCollapse.fourthMoment 1 d X j = 0 := by
  unfold GeneralizedSpectralAntiCollapse.fourthMoment
    AntiCollapseRedundancy.center
  simp

/-- 原未门控高阶残差在 n=1、d=1 时恒为 9，而非观测到的非高斯信号。 -/
theorem kurtosisResidual_one_spurious (X : Fin 1 → Fin 1 → ℝ) :
    GeneralizedSpectralAntiCollapse.kurtosisResidual 1 1 X = 9 := by
  unfold GeneralizedSpectralAntiCollapse.kurtosisResidual
  simp only [Fin.sum_univ_one, fourthMoment_one]
  norm_num

/-- 与 `higher_order_from_moments` 的 sum 版本对应：M4 为未缩放四阶中心矩求和。
    实现中的 mean over d 仅差正因子 1/d。 -/
noncomputable def higherOrderM4Residual (n d : ℕ) (M4 : Fin d → ℝ) : ℝ :=
  ∑ j : Fin d, (M4 j / (n : ℝ) - 3) ^ 2

/-- 小样本门控：仅在 n≥2 时保留高阶残差，否则返回可微的零常数（对 M4 无依赖）。 -/
noncomputable def gatedHigherOrderM4Residual (n d : ℕ) (M4 : Fin d → ℝ) : ℝ :=
  if 2 ≤ n then higherOrderM4Residual n d M4 else 0

/-- n=1、M4=0 时，M4 估计量的每个坐标同样产生 `(0−3)²=9`。 -/
theorem higherOrderM4Residual_one_spurious (d : ℕ) (M4 : Fin d → ℝ)
    (hM4 : ∀ j, M4 j = 0) : higherOrderM4Residual 1 d M4 = 9 * (d : ℝ) := by
  unfold higherOrderM4Residual
  calc
    (∑ j : Fin d, (M4 j / (1 : ℝ) - 3) ^ 2)
        = ∑ _j : Fin d, (9 : ℝ) := by
      apply Finset.sum_congr rfl
      intro j _
      rw [hM4 j]
      norm_num
    _ = 9 * (d : ℝ) := by
      simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_comm]

/-- n<2（含 n=0 与 n=1）时门控损失严格为 0。 -/
theorem gatedHigherOrderResidual_small_sample_zero {n d : ℕ} (hn : n < 2)
    (M4 : Fin d → ℝ) : gatedHigherOrderM4Residual n d M4 = 0 := by
  unfold gatedHigherOrderM4Residual
  have h : ¬ 2 ≤ n := by omega
  simp [h]

/-- n≥2 时门控估计量逐字退回原高阶残差，因此 A3/A4 的零点与非负性保持不变。 -/
theorem gatedHigherOrderResidual_eq_ungated {n d : ℕ} (hn : 2 ≤ n)
    (M4 : Fin d → ℝ) :
    gatedHigherOrderM4Residual n d M4 = higherOrderM4Residual n d M4 := by
  unfold gatedHigherOrderM4Residual
  simp [hn]

/-- 门控高阶残差始终非负：有效样本时是平方和，小样本旁路时为 0。 -/
theorem gatedHigherOrderResidual_nonneg {n d : ℕ} (M4 : Fin d → ℝ) :
    0 ≤ gatedHigherOrderM4Residual n d M4 := by
  by_cases hn : 2 ≤ n
  · rw [gatedHigherOrderResidual_eq_ungated hn]
    exact Finset.sum_nonneg (fun j _ => sq_nonneg _)
  · have h : n < 2 := by omega
    rw [gatedHigherOrderResidual_small_sample_zero h]

end AllOrdersMoment
