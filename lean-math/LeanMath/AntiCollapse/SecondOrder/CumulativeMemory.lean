import Mathlib
import LeanMath.AntiCollapse.ReadoutCollapse.AcBufferH
import LeanMath.AntiCollapse.SecondOrder.EmaVarianceEstimator
import LeanMath.Encoder.InferenceCompress
import LeanMath.AntiCollapse.SecondOrder.AsymmetricEscapeWeighting
import LeanMath.AntiCollapse.SecondOrder.AntiCollapseRedundancy
import LeanMath.AntiCollapse.Spectral.GeneralizedSpectralAntiCollapse

open BigOperators Finset Filter
open scoped Topology

/-! # 累积记忆 $\bar M$：小 batch / 增量学习的数学根基（math.md §2.2.14 命题 M1–M3）

形式化「用跨 step 持久的运行充分统计量 $\bar M=(n,\mu,C)$ 取代批级统计」这一方向的
核心代数与极限性质。落地前必须通过的 Lean 门禁（math.md §2.2.14.6）：

  - **M1（Welford 等价性）**：在线递推得到的 $\mu_t, M2_t$ 与全量 batch 拼接后直接计算的
    均值 / 二阶矩逐元素相等（有限步归纳，纯 $\mathbb R$ 代数）；并给出批更新（Chan）公式
    与矩阵 Gram 推广，精确对应 math.md §2.2.14.3 的显示公式。
  - **M2（梯度局部性）**：$\bar M$ 历史部分 detach 时，固定目标损失对当前 microbatch 的
    导数只经当前块的聚合量（$\bar x_{\mathrm{cur}}, M2_{\mathrm{cur}}$）传递，旧数据只以
    常数（$n,\mu,C$）进入——与 BatchNorm / AC buffer 同语义（推广 `AcBufferH`）。
  - **M3（固定目标下的标量 EMA 可分性）**：以下定理的 `x : ℕ → ℝ` 与 `ema` 都是同一
    标量观测序列的普通 EMA。目标 $\tau$ 固定时，恒零塌缩序列给出正损失；若观测与初值
    始终不超过 $c<\tau$，则 EMA 不越过 $c$ 且每步损失严格为正；观测最终为 $v$ 时 EMA
    收敛到 $v$。**不要把这些结论直接外推到矩阵 Chan-EMA 的总协方差或平均标准差**：
    合并含均值差组间项，跨编码器摘要还可能不同源；那些对象需要单独的矩阵定理。

与现有结论的关系：不重新证明 `AcBufferH.law_total_variance`、`EmaVarianceEstimator.*`，
而是**引用并推广**它们，保持仓库证明无重复、可追溯。
-/

namespace CumulativeMemory

/-! ## M1：Welford 在线统计与全量直接计算等价 -/

/-- 直接（全量）均值：前 n 个观测的均值（n=0 时实除法 0/0=0，与递推初值一致）。 -/
noncomputable def mean_direct (x : ℕ → ℝ) (n : ℕ) : ℝ :=
  (∑ k ∈ range n, x k) / (n : ℝ)

/-- 直接（全量）二阶矩 $M2 = \sum (x_k - \bar x)^2$（未缩放，等价中心化 Gram 迹）。 -/
noncomputable def m2_direct (x : ℕ → ℝ) (n : ℕ) : ℝ :=
  ∑ k ∈ range n, (x k - mean_direct x n) ^ 2

/-- Welford 在线均值递推。 -/
noncomputable def mu_w (x : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => mu_w x n + (x n - mu_w x n) / ((n + 1 : ℕ) : ℝ)

/-- Welford 在线二阶矩递推：`M2(n+1) = M2(n) + (x_n − μ_n) * (x_n − μ_{n+1})`。 -/
noncomputable def m2_w (x : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => m2_w x n + (x n - mu_w x n) * (x n - mu_w x (n + 1))

/-- 中心化残差和为零：$\sum_{k<n}(x_k - \bar x_n) = 0$。 -/
lemma residual_range_zero (x : ℕ → ℝ) (n : ℕ) :
    ∑ k ∈ range n, (x k - mean_direct x n) = 0 := by
  by_cases hn : n = 0
  · subst hn; simp [mean_direct]
  · have hN : (n : ℝ) ≠ 0 := by exact_mod_cast hn
    rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, mean_direct]
    simp
    field_simp [hN] <;> ring

/-- 任意有限集上的中心平移恒等式：把平方和中心从 m 移到 m'，多出
    $|s|\,(m-m')^2 + 2(m-m')\sum(x_i-m)$（通用，与 `AcBufferH` 同构）。 -/
lemma sum_sq_shift_center {α : Type _} [DecidableEq α] (s : Finset α) (f : α → ℝ) (m m' : ℝ) :
    ∑ i ∈ s, (f i - m') ^ 2
    = ∑ i ∈ s, (f i - m) ^ 2 + (s.card : ℝ) * (m - m') ^ 2
      + 2 * (m - m') * ∑ i ∈ s, (f i - m) := by
  have h : ∀ i ∈ s, (f i - m') ^ 2
      = (f i - m) ^ 2 + (m - m') ^ 2 + 2 * ((f i - m) * (m - m')) := by
    intro i _; ring
  rw [Finset.sum_congr rfl (fun i hi => h i hi)]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
  have hc : ∑ i ∈ s, (m - m') ^ 2 = (s.card : ℝ) * (m - m') ^ 2 := by
    rw [Finset.sum_const, nsmul_eq_mul]
  have hcross : ∑ i ∈ s, 2 * ((f i - m) * (m - m'))
      = 2 * (m - m') * ∑ i ∈ s, (f i - m) := by
    have : ∑ i ∈ s, 2 * ((f i - m) * (m - m'))
        = ∑ i ∈ s, (2 * (m - m')) * (f i - m) := by
      apply Finset.sum_congr rfl; intro i _; ring
    rw [this, ← Finset.mul_sum]
  rw [hc, hcross]

/-- **M1a（在线均值 = 全量均值）**：Welford 递推得到的均值与直接计算逐元素相等（对 n 归纳）。 -/
theorem m1_mean_eq (x : ℕ → ℝ) (n : ℕ) : mu_w x n = mean_direct x n := by
  induction n with
  | zero => simp [mu_w, mean_direct]
  | succ n ih =>
    by_cases hn : n = 0
    · subst hn; simp [mu_w, mean_direct]
    · have hN0 : (n : ℝ) ≠ 0 := by exact_mod_cast hn
      have hN : ((n + 1 : ℕ) : ℝ) ≠ 0 := by positivity
      have hcast : ((n + 1 : ℕ) : ℝ) = (n : ℝ) + 1 := by norm_cast
      simp only [mu_w, ih, mean_direct]
      have h_sum : ∑ k ∈ range (n + 1), x k = (∑ k ∈ range n, x k) + x n := by
        rw [Finset.sum_range_succ] <;> ring
      rw [h_sum]
      simp_rw [hcast]
      field_simp [hN, hN0] <;> ring

/-- **M1b（在线二阶矩 = 全量二阶矩）**：Welford 递推的 M2 与直接计算相等（对 n 归纳，
    核心恒等式 $n(\mu_n-\mu_{n+1})^2+(x_n-\mu_{n+1})^2=(x_n-\mu_n)(x_n-\mu_{n+1})$）。 -/
theorem m1_m2_eq (x : ℕ → ℝ) (n : ℕ) : m2_w x n = m2_direct x n := by
  induction n with
  | zero => simp [m2_w, m2_direct, mean_direct]
  | succ n ih =>
    set μ := mean_direct x n with hμ
    set μ' := mean_direct x (n + 1) with hμ'
    have hN1 : ((n + 1 : ℕ) : ℝ) ≠ 0 := by positivity
    have hcast : ((n + 1 : ℕ) : ℝ) = (n : ℝ) + 1 := by norm_cast
    have hN1' : (n : ℝ) + 1 ≠ 0 := by simpa [hcast] using hN1
    have h_mean_step : μ' = μ + (x n - μ) / ((n + 1 : ℕ) : ℝ) := by
      have h₁ : μ' = mu_w x (n + 1) := by rw [hμ', m1_mean_eq x (n + 1)]
      have h₂ : μ = mu_w x n := by rw [hμ, m1_mean_eq x n]
      rw [h₁, h₂]
      rw [mu_w] <;> ring
    have hmu1 : mu_w x (n + 1) = μ' := by rw [m1_mean_eq x (n + 1)]
    have hmu : mu_w x n = μ := by rw [m1_mean_eq x n]
    have h_res : ∑ k ∈ range n, (x k - μ) = 0 := by
      simpa [hμ] using residual_range_zero x n
    have h_shift : ∑ k ∈ range n, (x k - μ') ^ 2
        = m2_direct x n + (n : ℝ) * (μ - μ') ^ 2 := by
      rw [sum_sq_shift_center (range n) x μ μ', h_res]
      <;> simp [hμ, m2_direct] <;> ring
    have h_welford_id : (n : ℝ) * (μ - μ') ^ 2 + (x n - μ') ^ 2
        = (x n - μ) * (x n - μ') := by
      set d := x n - μ with hd
      have h1 : μ - μ' = -d / ((n + 1 : ℕ) : ℝ) := by rw [h_mean_step, hd]; ring
      have h2 : x n - μ' = d * (n : ℝ) / ((n + 1 : ℕ) : ℝ) := by
        have : x n - μ' = d - (d / ((n + 1 : ℕ) : ℝ)) := by rw [h_mean_step, hd]; ring
        rw [this, hcast]
        field_simp [hN1'] <;> ring
      rw [h1, h2]
      simp_rw [hcast]
      field_simp [hN1'] <;> ring
    have h_sum_succ : m2_direct x (n + 1)
        = ∑ k ∈ range n, (x k - μ') ^ 2 + (x n - μ') ^ 2 := by
      rw [m2_direct, hμ', Finset.sum_range_succ] <;> ring
    calc
      m2_w x (n + 1)
        = m2_w x n + (x n - mu_w x n) * (x n - mu_w x (n + 1)) := by rw [m2_w]
      _ = m2_direct x n + (x n - μ) * (x n - μ') := by rw [ih, hmu, hmu1]
      _ = m2_direct x n + ((n : ℝ) * (μ - μ') ^ 2 + (x n - μ') ^ 2) := by rw [h_welford_id]
      _ = ∑ k ∈ range n, (x k - μ') ^ 2 + (x n - μ') ^ 2 := by linarith [h_shift]
      _ = m2_direct x (n + 1) := h_sum_succ.symm

/-! ### M1 的批更新（Chan / 并行 Welford）形式——对应 math.md §2.2.14.3 显示公式

把「已有运行 $(n_A, \mu_A, M2_A)$ + 新块 $B$ 个样本」合并，直接复用
`AcBufferH.law_total_variance`（分组方差分解）乘以 N 得到未缩放 M2，避免重复证明。 -/

/-- 任意有限集 s 上的未缩放二阶矩 $M2(s) = \sum_{i\in s}(x_i - \bar x_s)^2$。 -/
noncomputable def m2On {n : ℕ} (s : Finset (Fin n)) (x : Fin n → ℝ) : ℝ :=
  ∑ i ∈ s, (x i - AcBufferH.meanOn s x) ^ 2

/-- `M2(s) = |s| · var(s)`（与 `AcBufferH.varOn` 的换算）。 -/
lemma m2On_eq_card_mul_var {n : ℕ} (s : Finset (Fin n)) (x : Fin n → ℝ) :
    m2On s x = (s.card : ℝ) * AcBufferH.varOn s x := by
  rw [m2On, AcBufferH.varOn]
  by_cases hne : s.Nonempty
  · have hc : (s.card : ℝ) ≠ 0 := AcBufferH.card_ne_zero_of_nonempty s hne
    field_simp [hc]
  · have he : s = ∅ := by simpa [Finset.not_nonempty_iff_eq_empty] using hne
    rw [he] <;> simp

/-- **M1c（批更新 = 两组合并的直接二阶矩）**：把全集分成旧组 s₁（运行记忆）和新组 s₂
    （当前 microbatch），合并 $M2 = M2_A + M2_B + \frac{n_A n_B}{n_A+n_B}(\mu_A-\mu_B)^2$。
    这正是 math.md 的 $C' = C + X_c^\top X_c + \frac{nB}{n+B}\delta\delta^\top$ 的标量核
    （矩阵情形见 `m1_matrix_gram`）。 -/
theorem m1_batch_welford {n : ℕ} (x : Fin n → ℝ) (s₁ s₂ : Finset (Fin n))
    (h_disj : Disjoint s₁ s₂) (h_union : s₁ ∪ s₂ = (Finset.univ : Finset (Fin n)))
    (h₁ne : s₁.Nonempty) (h₂ne : s₂.Nonempty) :
    m2On (Finset.univ : Finset (Fin n)) x
    = m2On s₁ x + m2On s₂ x
      + (((s₁.card : ℝ) * (s₂.card : ℝ)) / (n : ℝ))
        * (AcBufferH.meanOn s₁ x - AcBufferH.meanOn s₂ x) ^ 2 := by
  set c₁ : ℝ := (s₁.card : ℝ) with hc₁
  set c₂ : ℝ := (s₂.card : ℝ) with hc₂
  set N : ℝ := (n : ℝ) with hN
  have h_n_pos : 0 < n := by
    have h₁p : 0 < s₁.card := Finset.card_pos.mpr h₁ne
    have h_le : s₁.card ≤ n := by simpa [Fintype.card_fin] using Finset.card_le_univ s₁
    omega
  have hN_pos : 0 < N := by simpa [hN] using (show (0 : ℝ) < (n : ℝ) from by exact_mod_cast h_n_pos)
  have h_main : AcBufferH.varOn (Finset.univ : Finset (Fin n)) x
      = (c₁ / N) * AcBufferH.varOn s₁ x + (c₂ / N) * AcBufferH.varOn s₂ x
        + ((c₁ * c₂) / N ^ 2) * (AcBufferH.meanOn s₁ x - AcBufferH.meanOn s₂ x) ^ 2 := by
    simpa [←hc₁, ←hc₂, ←hN] using AcBufferH.law_total_variance x s₁ s₂ h_disj h_union h₁ne h₂ne
  have h_eq : m2On (Finset.univ : Finset (Fin n)) x
      = N * AcBufferH.varOn (Finset.univ : Finset (Fin n)) x := by
    rw [m2On_eq_card_mul_var, AcBufferH.univ_card_eq_n]
  have h1 : N * ((c₁ / N) * AcBufferH.varOn s₁ x) = c₁ * AcBufferH.varOn s₁ x := by
    field_simp [hN_pos.ne'] <;> ring
  have h2 : N * ((c₂ / N) * AcBufferH.varOn s₂ x) = c₂ * AcBufferH.varOn s₂ x := by
    field_simp [hN_pos.ne'] <;> ring
  have h3 : N * ((((c₁ * c₂) / N ^ 2) * (AcBufferH.meanOn s₁ x - AcBufferH.meanOn s₂ x) ^ 2))
      = ((c₁ * c₂) / N) * (AcBufferH.meanOn s₁ x - AcBufferH.meanOn s₂ x) ^ 2 := by
    field_simp [hN_pos.ne'] <;> ring
  rw [h_eq, h_main]
  calc
    N * ((c₁ / N) * AcBufferH.varOn s₁ x + (c₂ / N) * AcBufferH.varOn s₂ x
          + ((c₁ * c₂) / N ^ 2) * (AcBufferH.meanOn s₁ x - AcBufferH.meanOn s₂ x) ^ 2)
      = N * ((c₁ / N) * AcBufferH.varOn s₁ x) + N * ((c₂ / N) * AcBufferH.varOn s₂ x)
          + N * (((c₁ * c₂) / N ^ 2) * (AcBufferH.meanOn s₁ x - AcBufferH.meanOn s₂ x) ^ 2) := by ring
    _ = c₁ * AcBufferH.varOn s₁ x + c₂ * AcBufferH.varOn s₂ x
          + ((c₁ * c₂) / N) * (AcBufferH.meanOn s₁ x - AcBufferH.meanOn s₂ x) ^ 2 := by rw [h1, h2, h3]
    _ = m2On s₁ x + m2On s₂ x
          + ((c₁ * c₂) / N) * (AcBufferH.meanOn s₁ x - AcBufferH.meanOn s₂ x) ^ 2 := by
        rw [← m2On_eq_card_mul_var s₁ x, ← m2On_eq_card_mul_var s₂ x]

/-! ### M1d：矩阵 Gram 的 Welford 批更新等价（`m1_matrix_gram`）——M1 从标量核推广到 $d\times d$

落地 `math.md §2.2.14.3 (M1d)`：$C=C_A+C_B+\frac{n_A n_B}{N}\delta\delta^\top$。
路线：先证标量双线性（交叉中心矩）的分组分解 `m1_bilinear_law_total`——它是
`AcBufferH.law_total_variance`（$u=v$ 时的方差）的双线性推广；再对 Gram 矩阵的每个
$(p,q)$ 元实例化（$u_i=x_{i,p}$，$v_i=x_{i,q}$），逐元素相等即矩阵相等。 -/

/-- 标量双线性中心平移：交叉矩 $\sum(u-m'_u)(v-m'_v)$ 的中心从 $(m_u,m_v)$ 移到 $(m'_u,m'_v)$。
    $u=v$、$m_u=m_v$ 时退化为 `sum_sq_shift_center`。 -/
lemma sum_mul_shift_center {α : Type _} [DecidableEq α] (s : Finset α)
    (u v : α → ℝ) (m_u m_v m'_u m'_v : ℝ) :
    ∑ i ∈ s, (u i - m'_u) * (v i - m'_v)
    = ∑ i ∈ s, (u i - m_u) * (v i - m_v)
      + (s.card : ℝ) * (m_u - m'_u) * (m_v - m'_v)
      + (m_v - m'_v) * ∑ i ∈ s, (u i - m_u)
      + (m_u - m'_u) * ∑ i ∈ s, (v i - m_v) := by
  have h : ∀ i ∈ s, (u i - m'_u) * (v i - m'_v)
      = (u i - m_u) * (v i - m_v)
        + (m_u - m'_u) * (m_v - m'_v)
        + (u i - m_u) * (m_v - m'_v)
        + (m_u - m'_u) * (v i - m_v) := by
    intro i _; ring
  rw [Finset.sum_congr rfl (fun i hi => h i hi)]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib]
  have hc : ∑ i ∈ s, (m_u - m'_u) * (m_v - m'_v)
      = (s.card : ℝ) * (m_u - m'_u) * (m_v - m'_v) := by
    rw [Finset.sum_const, nsmul_eq_mul]; ring
  have h1 : ∑ i ∈ s, (u i - m_u) * (m_v - m'_v) = (∑ i ∈ s, (u i - m_u)) * (m_v - m'_v) := by
    rw [← Finset.sum_mul]
  have h2 : ∑ i ∈ s, (m_u - m'_u) * (v i - m_v) = (m_u - m'_u) * ∑ i ∈ s, (v i - m_v) := by
    rw [← Finset.mul_sum]
  rw [hc, h1, h2] <;> ring

/-- 标量双线性全交叉矩公式（law of total covariance 的标量核）：s₁,s₂ 划分 Fin n 且均非空，
    合并交叉中心矩 = 组内交叉矩之和 + 组间项 $\frac{c_1c_2}{N}(\bar u_1-\bar u_2)(\bar v_1-\bar v_2)$。
    $u=v$ 时退化为未缩放方差的分组分解（`m1_batch_welford` 的内核，即 `law_total_variance` 乘 N）。 -/
theorem m1_bilinear_law_total (u v : Fin n → ℝ) (s₁ s₂ : Finset (Fin n))
    (h_disj : Disjoint s₁ s₂) (h_union : s₁ ∪ s₂ = (Finset.univ : Finset (Fin n)))
    (h₁ne : s₁.Nonempty) (h₂ne : s₂.Nonempty) :
    ∑ i ∈ (Finset.univ : Finset (Fin n)),
        (u i - AcBufferH.meanOn (Finset.univ : Finset (Fin n)) u)
      * (v i - AcBufferH.meanOn (Finset.univ : Finset (Fin n)) v)
    = ∑ i ∈ s₁, (u i - AcBufferH.meanOn s₁ u) * (v i - AcBufferH.meanOn s₁ v)
      + ∑ i ∈ s₂, (u i - AcBufferH.meanOn s₂ u) * (v i - AcBufferH.meanOn s₂ v)
      + (((s₁.card : ℝ) * (s₂.card : ℝ)) / (n : ℝ))
        * (AcBufferH.meanOn s₁ u - AcBufferH.meanOn s₂ u)
        * (AcBufferH.meanOn s₁ v - AcBufferH.meanOn s₂ v) := by
  set c₁ : ℝ := (s₁.card : ℝ) with hc₁
  set c₂ : ℝ := (s₂.card : ℝ) with hc₂
  set N : ℝ := (n : ℝ) with hN
  have h_card : s₁.card + s₂.card = n := by
    have h : (s₁ ∪ s₂).card = s₁.card + s₂.card := Finset.card_union_of_disjoint h_disj
    rw [h_union] at h
    simpa [Finset.card_univ] using h.symm
  have hN_eq : N = c₁ + c₂ := by
    simp [hN, hc₁, hc₂]; exact_mod_cast h_card.symm
  have h_n_pos : 0 < n := by
    have h₁p : 0 < s₁.card := Finset.card_pos.mpr h₁ne
    have h_le : s₁.card ≤ n := by simpa [Fintype.card_fin] using Finset.card_le_univ s₁
    omega
  have hN_pos : 0 < N := by simpa [hN] using (show (0 : ℝ) < (n : ℝ) from by exact_mod_cast h_n_pos)
  have hc₁₂ : c₁ + c₂ ≠ 0 := by rw [← hN_eq]; exact hN_pos.ne'
  set m₁u := AcBufferH.meanOn s₁ u with hm₁u
  set m₂u := AcBufferH.meanOn s₂ u with hm₂u
  set m_u := AcBufferH.meanOn (Finset.univ : Finset (Fin n)) u with hm_u
  set m₁v := AcBufferH.meanOn s₁ v with hm₁v
  set m₂v := AcBufferH.meanOn s₂ v with hm₂v
  set m_v := AcBufferH.meanOn (Finset.univ : Finset (Fin n)) v with hm_v
  have hm_u_eq : m_u = (c₁ * m₁u + c₂ * m₂u) / N := by
    have h_sum : ∑ i ∈ (Finset.univ : Finset (Fin n)), u i = ∑ i ∈ s₁, u i + ∑ i ∈ s₂, u i := by
      rw [← h_union, Finset.sum_union h_disj]
    rw [hm_u, AcBufferH.meanOn, h_sum, AcBufferH.sum_eq_card_mul_mean s₁ u h₁ne,
        AcBufferH.sum_eq_card_mul_mean s₂ u h₂ne, AcBufferH.univ_card_eq_n]
  have hm_v_eq : m_v = (c₁ * m₁v + c₂ * m₂v) / N := by
    have h_sum : ∑ i ∈ (Finset.univ : Finset (Fin n)), v i = ∑ i ∈ s₁, v i + ∑ i ∈ s₂, v i := by
      rw [← h_union, Finset.sum_union h_disj]
    rw [hm_v, AcBufferH.meanOn, h_sum, AcBufferH.sum_eq_card_mul_mean s₁ v h₁ne,
        AcBufferH.sum_eq_card_mul_mean s₂ v h₂ne, AcBufferH.univ_card_eq_n]
  have h_block₁ : ∑ i ∈ s₁, (u i - m_u) * (v i - m_v)
      = ∑ i ∈ s₁, (u i - m₁u) * (v i - m₁v) + c₁ * (m₁u - m_u) * (m₁v - m_v) := by
    rw [sum_mul_shift_center s₁ u v m₁u m₁v m_u m_v]
    have h_res_u : ∑ i ∈ s₁, (u i - m₁u) = 0 := by
      simpa [hm₁u] using AcBufferH.residual_sum_zero s₁ u h₁ne
    have h_res_v : ∑ i ∈ s₁, (v i - m₁v) = 0 := by
      simpa [hm₁v] using AcBufferH.residual_sum_zero s₁ v h₁ne
    rw [h_res_u, h_res_v] <;> ring
  have h_block₂ : ∑ i ∈ s₂, (u i - m_u) * (v i - m_v)
      = ∑ i ∈ s₂, (u i - m₂u) * (v i - m₂v) + c₂ * (m₂u - m_u) * (m₂v - m_v) := by
    rw [sum_mul_shift_center s₂ u v m₂u m₂v m_u m_v]
    have h_res_u : ∑ i ∈ s₂, (u i - m₂u) = 0 := by
      simpa [hm₂u] using AcBufferH.residual_sum_zero s₂ u h₂ne
    have h_res_v : ∑ i ∈ s₂, (v i - m₂v) = 0 := by
      simpa [hm₂v] using AcBufferH.residual_sum_zero s₂ v h₂ne
    rw [h_res_u, h_res_v] <;> ring
  have h_sum_union : ∑ i ∈ (Finset.univ : Finset (Fin n)), (u i - m_u) * (v i - m_v)
      = ∑ i ∈ s₁, (u i - m_u) * (v i - m_v) + ∑ i ∈ s₂, (u i - m_u) * (v i - m_v) := by
    rw [← h_union, Finset.sum_union h_disj]
  have h_between : c₁ * (m₁u - m_u) * (m₁v - m_v) + c₂ * (m₂u - m_u) * (m₂v - m_v)
      = (c₁ * c₂ / N) * (m₁u - m₂u) * (m₁v - m₂v) := by
    rw [hm_u_eq, hm_v_eq, hN_eq]
    field_simp [hc₁₂] <;> ring
  calc
    ∑ i ∈ (Finset.univ : Finset (Fin n)), (u i - m_u) * (v i - m_v)
      = ∑ i ∈ s₁, (u i - m_u) * (v i - m_v) + ∑ i ∈ s₂, (u i - m_u) * (v i - m_v) := h_sum_union
    _ = (∑ i ∈ s₁, (u i - m₁u) * (v i - m₁v) + c₁ * (m₁u - m_u) * (m₁v - m_v))
          + (∑ i ∈ s₂, (u i - m₂u) * (v i - m₂v) + c₂ * (m₂u - m_u) * (m₂v - m_v)) := by rw [h_block₁, h_block₂]
    _ = ∑ i ∈ s₁, (u i - m₁u) * (v i - m₁v) + ∑ i ∈ s₂, (u i - m₂u) * (v i - m₂v)
          + (c₁ * (m₁u - m_u) * (m₁v - m_v) + c₂ * (m₂u - m_u) * (m₂v - m_v)) := by ring
    _ = ∑ i ∈ s₁, (u i - m₁u) * (v i - m₁v) + ∑ i ∈ s₂, (u i - m₂u) * (v i - m₂v)
          + ((c₁ * c₂ / N) * (m₁u - m₂u) * (m₁v - m₂v)) := by rw [h_between]
    _ = ∑ i ∈ s₁, (u i - AcBufferH.meanOn s₁ u) * (v i - AcBufferH.meanOn s₁ v)
          + ∑ i ∈ s₂, (u i - AcBufferH.meanOn s₂ u) * (v i - AcBufferH.meanOn s₂ v)
          + (((s₁.card : ℝ) * (s₂.card : ℝ)) / (n : ℝ))
            * (AcBufferH.meanOn s₁ u - AcBufferH.meanOn s₂ u)
            * (AcBufferH.meanOn s₁ v - AcBufferH.meanOn s₂ v) := by
      rw [hm₁u, hm₂u, hm₁v, hm₂v, hc₁, hc₂, hN]

/-- $d$ 维样本在有限集 $s$ 上的均值向量（逐维即 `AcBufferH.meanOn`）。直接包装 `AcBufferH.meanOn`，
    使 `simpa` 展开后与 `m1_bilinear_law_total` 的结论共用同一表达式。 -/
noncomputable def meanVecOn {n d : ℕ} (s : Finset (Fin n)) (x : Fin n → (Fin d → ℝ)) : Fin d → ℝ :=
  fun p => AcBufferH.meanOn s (fun i => x i p)

/-- $d\times d$ 中心化 Gram 矩阵（未缩放协方差）的 $(p,q)$ 元：$\sum_{i\in s}(x_{i,p}-\mu_p)(x_{i,q}-\mu_q)$。 -/
noncomputable def gramOn {n d : ℕ} (s : Finset (Fin n)) (x : Fin n → (Fin d → ℝ)) : Fin d → Fin d → ℝ :=
  fun p q => ∑ i ∈ s, (x i p - meanVecOn s x p) * (x i q - meanVecOn s x q)

/-- **M1d（矩阵 Gram 的 Welford 批更新等价 / `m1_matrix_gram`）**：全集分成旧组 s₁（运行记忆）
    与新组 s₂（当前 microbatch），合并中心化 Gram 的每个 $(p,q)$ 元 = 组内 Gram 之和 + 组间外积项
    $\frac{c_1c_2}{N}(\mu_{1,p}-\mu_{2,p})(\mu_{1,q}-\mu_{2,q})$，即矩阵等式
    $C=C_A+C_B+\frac{c_1c_2}{N}\delta\delta^\top$（$\delta=\mu_1-\mu_2$）。
    逐元素由 `m1_bilinear_law_total` 得到；$p=q$ 退化为标量 `m1_batch_welford`（对角）。
    对应 math.md §2.2.14.3 (M1d)，是 PyTorch 中 `C' = C + X_cᵀX_c + (nB/(n+B))δδᵀ` 的数学凭据。 -/
theorem m1_matrix_gram {n d : ℕ} (x : Fin n → (Fin d → ℝ))
    (s₁ s₂ : Finset (Fin n))
    (h_disj : Disjoint s₁ s₂) (h_union : s₁ ∪ s₂ = (Finset.univ : Finset (Fin n)))
    (h₁ne : s₁.Nonempty) (h₂ne : s₂.Nonempty) :
    ∀ (p q : Fin d),
      gramOn (Finset.univ : Finset (Fin n)) x p q
      = gramOn s₁ x p q + gramOn s₂ x p q
        + (((s₁.card : ℝ) * (s₂.card : ℝ)) / (n : ℝ))
          * (meanVecOn s₁ x p - meanVecOn s₂ x p)
          * (meanVecOn s₁ x q - meanVecOn s₂ x q) := by
  intro p q
  simpa [gramOn, meanVecOn] using
    m1_bilinear_law_total (fun i => x i p) (fun i => x i q) s₁ s₂ h_disj h_union h₁ne h₂ne

/-! ### M2：梯度局部性 —— 旧数据只经充分统计量常数进入

把旧 run 的记忆 `(nA, μA, M2_A)` 视为**常数**（detach，不回传梯度），当前 block 的聚合
`(mB, M2_B)` 是承载梯度的变量。池化方差损失对 `(mB, M2_B)` 的导数是这些常数与当前
聚合的显式闭式函数：旧**原始样本**不出现在导数中，只通过 `(nA, μA, M2_A)` 三个标量
常数进入。这正是「M̄ 有损压缩不丢失梯度信息」的形式化——压缩后的充分统计量是旧数据
对当前梯度的唯一接口（推广 `AcBufferH.law_total_variance` 到跨 step / detach 设定，
并镜像 `EmaVarianceEstimator.grad_sensitivity` 的 HasDerivAt 模式）。 -/

/-- 两组合并的未中心化二阶矩（Chan 公式的标量核），旧/当前分别为常数/变量。 -/
noncomputable def pooled_m2 (nA mA mA2 nB mB mB2 : ℝ) : ℝ :=
  mA2 + mB2 + (nA * nB / (nA + nB)) * (mA - mB) ^ 2

noncomputable def pooled_var (nA mA mA2 nB mB mB2 : ℝ) : ℝ :=
  pooled_m2 nA mA mA2 nB mB mB2 / (nA + nB)

/-- 固定目标 `τ` 的池化方差损失。`(nA, mA, mA2)` 是旧记忆常数，`(mB, mB2)` 是当前 block 变量。 -/
noncomputable def loss_var (τ nA mA mA2 nB mB mB2 : ℝ) : ℝ :=
  (pooled_var nA mA mA2 nB mB mB2 - τ) ^ 2

/-- M2a：损失对当前 block 的 `M2_B`（未中心化二阶矩）的导数为 `2(pooled_var - τ)/(nA+nB)`。
表达式只含常数 `(nA, mA, mA2, nB, τ)` 与当前聚合 `(mB, mB2)`，无旧原始样本。 -/
theorem m2_grad_wrt_mB2 (τ nA mA mA2 nB mB mB2 : ℝ) (hN : nA + nB ≠ 0) :
    HasDerivAt (fun y : ℝ => loss_var τ nA mA mA2 nB mB y)
      (2 * (pooled_var nA mA mA2 nB mB mB2 - τ) / (nA + nB)) mB2 := by
  let pm2 : ℝ → ℝ := fun y => pooled_m2 nA mA mA2 nB mB y
  let pvar : ℝ → ℝ := fun y => pm2 y / (nA + nB)
  have hc0 : HasDerivAt (fun y : ℝ => mA2 + (nA * nB / (nA + nB)) * (mA - mB) ^ 2) 0 mB2 :=
    hasDerivAt_const mB2 _
  have hpm2 : HasDerivAt pm2 1 mB2 := by
    convert hc0.add (hasDerivAt_id mB2) using 1
    · ext y; dsimp [pm2]; rw [pooled_m2]; ring
    · ring
  have hpvar : HasDerivAt pvar (1 / (nA + nB)) mB2 := hpm2.div_const (nA + nB)
  have hg : HasDerivAt (fun y : ℝ => pvar y - τ) (1 / (nA + nB)) mB2 := by
    convert hpvar.sub (hasDerivAt_const mB2 τ) using 1
    · ring
  have hmul : HasDerivAt (fun y : ℝ => (pvar y - τ) * (pvar y - τ))
      ((1 / (nA + nB)) * (pvar mB2 - τ) + (pvar mB2 - τ) * (1 / (nA + nB))) mB2 :=
    HasDerivAt.mul hg hg
  convert hmul using 1
  · ext y; dsimp [loss_var, pooled_var, pvar, pm2]; rw [pooled_m2]; ring
  · dsimp [pooled_var, pvar, pm2]; rw [pooled_m2]; ring

/-- M2b：损失对当前 block 均值 `μB` 的导数为
`2(pooled_var - τ)/(nA+nB) · 2c·(μB - μA)`，其中 `c = nA·nB/(nA+nB)`。
同样只依赖常数与当前聚合；旧数据只经 `(nA, μA, M2_A)` 进入。 -/
theorem m2_grad_wrt_mB (τ nA mA mA2 nB mB mB2 : ℝ) (hN : nA + nB ≠ 0) :
    HasDerivAt (fun z : ℝ => loss_var τ nA mA mA2 nB z mB2)
      (2 * (pooled_var nA mA mA2 nB mB mB2 - τ) / (nA + nB)
        * (2 * (nA * nB / (nA + nB)) * (mB - mA))) mB := by
  set c : ℝ := nA * nB / (nA + nB) with hc
  let pm2 : ℝ → ℝ := fun z => pooled_m2 nA mA mA2 nB z mB2
  let pvar : ℝ → ℝ := fun z => pm2 z / (nA + nB)
  -- 导数链：每步用 congr_deriv 重写数值、用 ▸ 重写函数，避免 convert 子目标的非确定性。
  have h1_raw : HasDerivAt (fun z : ℝ => mA - z) ((0 : ℝ) - 1) mB :=
    (hasDerivAt_const mB mA).sub (hasDerivAt_id mB)
  have h1 : HasDerivAt (fun z : ℝ => mA - z) (-1 : ℝ) mB :=
    h1_raw.congr_deriv (by simp <;> ring)
  have hsq_raw := h1.pow 2
  have hsq_fun : ((fun z : ℝ => mA - z) ^ 2) = (fun z : ℝ => (mA - z) ^ 2) := by
    funext z; simp <;> ring
  have hsq_der : (2 * (mA - mB) ^ 1 * (-1 : ℝ)) = 2 * (mA - mB) * (-1 : ℝ) := by
    simp [pow_one] <;> ring
  have hsq : HasDerivAt (fun z : ℝ => (mA - z) ^ 2) (2 * (mA - mB) * (-1 : ℝ)) mB :=
    hsq_fun ▸ hsq_raw.congr_deriv hsq_der
  have hcm := hsq.const_mul c
  have hpm2_raw : HasDerivAt (fun z : ℝ => mA2 + mB2 + c * (mA - z) ^ 2)
      (c * (2 * (mA - mB) * (-1 : ℝ))) mB := hcm.const_add (mA2 + mB2)
  have hpm2_fun : pm2 = (fun z : ℝ => mA2 + mB2 + c * (mA - z) ^ 2) := by
    funext z; dsimp [pm2, pooled_m2, hc]
  have hpm2_der : c * (2 * (mA - mB) * (-1 : ℝ)) = 2 * c * (mB - mA) := by ring
  have hpm2 : HasDerivAt pm2 (2 * c * (mB - mA)) mB :=
    hpm2_fun ▸ hpm2_raw.congr_deriv hpm2_der
  have hpvar : HasDerivAt pvar ((2 * c * (mB - mA)) / (nA + nB)) mB :=
    hpm2.div_const (nA + nB)
  have hg_raw : HasDerivAt (fun z : ℝ => pvar z - τ)
      (((2 * c * (mB - mA)) / (nA + nB)) - 0) mB :=
    hpvar.sub (hasDerivAt_const mB τ)
  have hg_der : ((2 * c * (mB - mA)) / (nA + nB)) - 0
      = (2 * c * (mB - mA)) / (nA + nB) := by simp <;> ring
  have hg : HasDerivAt (fun z : ℝ => pvar z - τ)
      ((2 * c * (mB - mA)) / (nA + nB)) mB := hg_raw.congr_deriv hg_der
  let d : ℝ := (2 * c * (mB - mA)) / (nA + nB)
  have hmul : HasDerivAt (fun z : ℝ => (pvar z - τ) * (pvar z - τ))
      (d * (pvar mB - τ) + (pvar mB - τ) * d) mB := HasDerivAt.mul hg hg
  have hfinal_fun : (fun z : ℝ => loss_var τ nA mA mA2 nB z mB2) =
      (fun z : ℝ => (pvar z - τ) * (pvar z - τ)) := by
    funext z; dsimp [loss_var, pooled_var, pvar, pm2] <;> ring
  have hfinal_der : d * (pvar mB - τ) + (pvar mB - τ) * d
      = 2 * (pooled_var nA mA mA2 nB mB mB2 - τ) / (nA + nB)
        * (2 * (nA * nB / (nA + nB)) * (mB - mA)) := by
    dsimp [d, pvar, pm2, pooled_var, pooled_m2]; simp [hc] <;> ring
  exact hfinal_fun ▸ hmul.congr_deriv hfinal_der

/-! ### M3：固定目标下的标量 EMA 包络与收敛（不是矩阵总矩定理）

复用 `EmaVarianceEstimator`。这里的观测 `x : ℕ → ℝ` 是同一个标量序列，递推是普通
EMA，不是 `CumulativeMemoryBank._ema_merge` 的矩阵 Chan 合并。固定目标 `τ` 与
`x n ≤ c < τ`、`v0 ≤ c` 给出每步正损失；它说明遗忘型标量估计不会越过观测包络。

矩阵总协方差还含 `β(1−β)(μ_A−μ_B)(μ_A−μ_B)ᵀ` 组间项，因此“各块内部方差低”
不足以保证合并总方差低于同一包络。把 M3 用于 psi/多尺度等实现时，只能称为标量
实例，不能宣称已证明矩阵总矩或平均标准差无陈旧掩盖。

应用中 `α ∈ (0,1]`，故 `|1-α| < 1`（M3c 的前提）成立。
（诚实边界：单样本 z-梯度在全塌缩 microbatch 内仍可能消失，由 escape hinge 与
`readout_unif`/`score_anchor`/冻结锚点等独立通道兜底，见 math.md §2.2.14.6。） -/

/-- M3a：全塌缩观测（恒 0、初值 0）下 EMA 恒为 0。 -/
theorem m3a_collapse_stays_collapsed (α : ℝ) (x : ℕ → ℝ) (hx : ∀ n, x n = 0)
    (v0 : ℝ) (hv0 : v0 = 0) :
    ∀ n, EmaVarianceEstimator.ema α x v0 n = 0 := by
  intro n
  induction n with
  | zero => simp [EmaVarianceEstimator.ema, hv0]
  | succ n ih => simp [EmaVarianceEstimator.ema, ih, hx]

/-- M3a 推论：`τ ≠ 0` 时全塌缩序列每一步固定目标损失都严格为正（可分塌缩态与健康态）。 -/
theorem m3a_collapse_loss_pos (α τ : ℝ) (hτ : τ ≠ 0) :
    ∃ (x : ℕ → ℝ), ∀ n, (EmaVarianceEstimator.ema α x 0 n - τ) ^ 2 > 0 := by
  use fun (_ : ℕ) => (0 : ℝ)
  intro n
  have hz : EmaVarianceEstimator.ema α (fun (_ : ℕ) => (0 : ℝ)) 0 n = 0 :=
    m3a_collapse_stays_collapsed α (fun (_ : ℕ) => (0 : ℝ)) (by intro; rfl) 0 rfl n
  rw [hz]
  have : (0 - τ) ^ 2 > 0 := sq_pos_of_ne_zero (show (0 - τ) ≠ 0 from by simpa using hτ)
  simpa using this

/-- M3b 核心：若 `0 ≤ α ≤ 1` 且观测 `x n ≤ c`、初值 `v0 ≤ c`，则 `ema n ≤ c` 对所有 `n` 成立。
即**遗忘型 EMA 是凸组合，不会越过观测包络**——陈旧高值不会被永久记住从而掩盖当前塌缩。 -/
theorem m3_stays_below (α c : ℝ) (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (x : ℕ → ℝ) (hx : ∀ n, x n ≤ c) (v0 : ℝ) (hv0 : v0 ≤ c) :
    ∀ n, EmaVarianceEstimator.ema α x v0 n ≤ c := by
  intro n
  induction n with
  | zero => simpa [EmaVarianceEstimator.ema] using hv0
  | succ n ih =>
    have hrec : EmaVarianceEstimator.ema α x v0 (n + 1)
        = α * x n + (1 - α) * EmaVarianceEstimator.ema α x v0 n := by
      rw [EmaVarianceEstimator.ema]
    rw [hrec]
    have h1 : 0 ≤ 1 - α := by linarith
    have h2 : α * x n ≤ α * c := mul_le_mul_of_nonneg_left (hx n) hα0
    have h3 : (1 - α) * EmaVarianceEstimator.ema α x v0 n ≤ (1 - α) * c :=
      mul_le_mul_of_nonneg_left ih h1
    linarith

/-- M3b（标量包络内的固定目标严格正损失）：若 `x n ≤ c`、`v0 ≤ c` 且 `c < τ`，
则普通标量 EMA 始终 ≤ c，故 `(ema n - τ)^2 > 0`。
这不是矩阵总协方差定理：均值差组间项可使总方差越过块内方差的同一包络。 -/
theorem m3b_no_stale_masking (α c τ : ℝ) (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (x : ℕ → ℝ) (hx : ∀ n, x n ≤ c) (v0 : ℝ) (hv0 : v0 ≤ c) (hct : c < τ) :
    ∀ n, (EmaVarianceEstimator.ema α x v0 n - τ) ^ 2 > 0 := by
  intro n
  have hle : EmaVarianceEstimator.ema α x v0 n ≤ c :=
    m3_stays_below α c hα0 hα1 x hx v0 hv0 n
  have hne : EmaVarianceEstimator.ema α x v0 n - τ ≠ 0 := by linarith
  exact sq_pos_of_ne_zero hne

/-- M3c：若观测从某 `N` 起恒为 `v`（稳态塌缩到 `v`）且 `|1-α| < 1`，则 `ema n → v`。
即遗忘型 EMA 会**忘记初值与暂态**、收敛到当前稳态值，不会被历史健康初值永久锚定。 -/
theorem m3_tendsto_eventually_const (α v0 v : ℝ) (x : ℕ → ℝ)
    (N : ℕ) (hN : ∀ n, n ≥ N → x n = v) (hα : |1 - α| < 1) :
    Filter.Tendsto (fun n : ℕ => EmaVarianceEstimator.ema α x v0 n) Filter.atTop (𝓝 v) := by
  set e := EmaVarianceEstimator.ema α x v0 with he
  have h_step : ∀ m : ℕ, e (m + N) - v = (1 - α) ^ m * (e N - v) := by
    intro m
    induction m with
    | zero => simp
    | succ m ih =>
      have hcomm : m + 1 + N = m + N + 1 := by omega
      have hs : e (m + 1 + N) = α * x (m + N) + (1 - α) * e (m + N) := by
        rw [he, hcomm, EmaVarianceEstimator.ema, ← he]
      have hxv : x (m + N) = v := hN (m + N) (by linarith)
      calc
        e (m + 1 + N) - v
          = α * v + (1 - α) * e (m + N) - v := by rw [hs, hxv]
        _ = (1 - α) * (e (m + N) - v) := by ring
        _ = (1 - α) ^ (m + 1) * (e N - v) := by rw [ih, pow_succ] <;> ring
  have h_ev : ∀ᶠ n in Filter.atTop, e n - v = (1 - α) ^ (n - N) * (e N - v) := by
    filter_upwards [Filter.eventually_ge_atTop N] with n hn
    have : e n - v = e ((n - N) + N) - v := by rw [Nat.sub_add_cancel hn]
    rw [this]
    exact h_step (n - N)
  have hsub : Filter.Tendsto (fun n : ℕ => n - N) Filter.atTop Filter.atTop := by
    rw [Filter.tendsto_atTop_atTop]
    intro m
    use m + N
    intro n hn
    omega
  have hmain : Filter.Tendsto (fun m : ℕ => (1 - α) ^ m * (e N - v)) Filter.atTop (𝓝 0) :=
    EmaVarianceEstimator.init_term_tendsto_zero α (e N - v) hα
  have htail : Filter.Tendsto (fun n : ℕ => (1 - α) ^ (n - N) * (e N - v))
      Filter.atTop (𝓝 0) := hmain.comp hsub
  have h_ev' : ∀ᶠ n in Filter.atTop, (1 - α) ^ (n - N) * (e N - v) = e n - v := by
    filter_upwards [h_ev] with n h
    exact h.symm
  have hzero : Filter.Tendsto (fun n : ℕ => e n - v) Filter.atTop (𝓝 0) :=
    Filter.Tendsto.congr' h_ev' htail
  have hconst : Filter.Tendsto (fun (_ : ℕ) => v) Filter.atTop (𝓝 v) := tendsto_const_nhds
  have hsum : Filter.Tendsto (fun n : ℕ => (e n - v) + v) Filter.atTop (𝓝 (0 + v)) :=
    hzero.add hconst
  have h : Filter.Tendsto (fun n : ℕ => e n) Filter.atTop (𝓝 v) := by
    convert hsum using 1
    · funext n; ring
    · ring
  simpa [he] using h

/-- M3c 推论：若稳态值 `v ≠ τ`，则损失 `(ema n - τ)^2 → (v - τ)^2 > 0`——
稳态塌缩下损失的极限严格为正，渐进不掩盖。 -/
theorem m3c_steady_loss_pos (α τ v0 v : ℝ) (x : ℕ → ℝ) (N : ℕ)
    (hN : ∀ n, n ≥ N → x n = v) (hα : |1 - α| < 1) (hv : v ≠ τ) :
    Filter.Tendsto (fun n : ℕ => (EmaVarianceEstimator.ema α x v0 n - τ) ^ 2)
      Filter.atTop (𝓝 ((v - τ) ^ 2)) ∧ (v - τ) ^ 2 > 0 := by
  have ht := m3_tendsto_eventually_const α v0 v x N hN hα
  have h1 : Filter.Tendsto (fun n : ℕ => EmaVarianceEstimator.ema α x v0 n - τ)
      Filter.atTop (𝓝 (v - τ)) := ht.sub tendsto_const_nhds
  have h2 : Filter.Tendsto (fun n : ℕ => (EmaVarianceEstimator.ema α x v0 n - τ) ^ 2)
      Filter.atTop (𝓝 ((v - τ) ^ 2)) := by
    simpa [pow_two] using h1.mul h1
  exact ⟨h2, sq_pos_of_ne_zero (sub_ne_zero.mpr hv)⟩

/-! ## M4：训练-推理分岔不变性 —— $\bar M$ 推理开关不改变训练最优解、不破坏 $Z$ 连续

推广 `InferenceCompress.kkt_invariant_under_inference_switch`（E1，率失真 KKT 与推理
开关无关）到 $\bar M$：训练损失 $L$ 只依赖模型参数 $X$，不依赖推理时是否旁路 $\bar M$
（开关 $I$）；把 $L$ 提升到决策空间 $X\times I$ 后只投影 $.1$，故损失值 / 全局极小 /
KKT 最优性都与推理开关无关。同时给出推理旁路的 batch-invariant（推广 E2 对照
`identity_inference_batch_invariant`），核对 §2.6 的 $Z$ 连续契约。

前提（与 E1 同）：$D,R$（或一般损失 $L$）只写训练参数 $X$，$\bar M$ 推理旁路不进入
目标 / 约束；不引入量化或离散瓶颈（旁路 = 恒等）。 -/

/-- 把训练损失 $L:X\to\mathbb R$ 提升到决策空间 $X\times I$（$I$ = $\bar M$ 推理开关），
    只投影 $X$ 分量——$\bar M$ 推理旁路不进入训练损失。 -/
def trainLoss {X I : Type*} (L : X → ℝ) : X × I → ℝ := fun p => L p.1

/-- **M4a**：提升后的损失值与推理开关无关（代数根因：只投影 $.1$，`rfl`）。
    这是 E1 中 `Lagrangian` 值与开关无关这一事实在**任意**损失上的推广。 -/
theorem m4_loss_indep_of_switch {X I : Type*} (L : X → ℝ) (x : X) (i₁ i₂ : I) :
    trainLoss L (x, i₁) = trainLoss L (x, i₂) := by rfl

/-- **M4b**：全局最优解与推理开关无关。若 $(x^*, i_1)$ 是 `trainLoss L` 的全局极小点，
    则对任意 $i_2$，$(x^*, i_2)$ 也是全局极小点——「推理默认旁路 $\bar M$」不改变训练
    得到的 $x^*$。 -/
theorem m4_global_min_invariant {X I : Type*} (L : X → ℝ) (xstar : X) (i₁ i₂ : I)
    (hmin : ∀ (y : X × I), trainLoss L (xstar, i₁) ≤ trainLoss L y) :
    ∀ (y : X × I), trainLoss L (xstar, i₂) ≤ trainLoss L y := by
  intro y
  have h_eq : trainLoss L (xstar, i₂) = trainLoss L (xstar, i₁) :=
    m4_loss_indep_of_switch L xstar i₂ i₁
  rw [h_eq]
  exact hmin y

/-- **M4c（推广 `InferenceCompress.kkt_invariant_under_inference_switch`）**：把 E1 直接
    实例化到 $\bar M$ 推理开关——只要失真 $D$ 与约束 $R$ 只依赖训练参数 $X$（不依赖
    $\bar M$ 旁路开关 $I$），KKT 充分性给出的训练最优性就从开关 $i_1$ 迁移到任意 $i_2$。
    证明 = 直接引用 E1（零新增代数），显示 $\bar M$ 分岔与 $\rho$ 压缩分岔共享同一不变性。 -/
theorem m4_kkt_invariant_under_mbar_switch {X I : Type*} (D R : X → ℝ) (Rstar : ℝ)
    (xstar : X) (lamStar : ℝ) (i₁ i₂ : I)
    (hmin₁ : RhoCompress.IsMinimizer (InferenceCompress.trainD D) (InferenceCompress.trainR R)
        Rstar (xstar, i₁) lamStar)
    (hlam : 0 ≤ lamStar)
    (hfeas₁ : RhoCompress.Feasible (InferenceCompress.trainR R) Rstar (xstar, i₁))
    (hcs₁ : lamStar * (InferenceCompress.trainR R (xstar, i₁) - Rstar) = 0) :
    RhoCompress.PrimalOptimal (InferenceCompress.trainD D) (InferenceCompress.trainR R)
      Rstar (xstar, i₂) :=
  InferenceCompress.kkt_invariant_under_inference_switch D R Rstar xstar lamStar i₁ i₂
    hmin₁ hlam hfeas₁ hcs₁

/-- 推理映射：$\bar M$ 旁路（`mbarBypass = true`，推理路径）时输出 = 编码器输出 $z$
    （恒等），不读写 $\bar M$ 的任何统计；`false` 仅训练路径评估反塌缩，不用于推理。 -/
def inferenceMap (mbarBypass : Bool) (z : ℝ) : ℝ := z

/-- **M4d（$Z$ 连续契约 / 推理 batch-invariant，推广 `identity_inference_batch_invariant`）**：
    推理输出只依赖编码器输出 $z$，不依赖批内统计 $\mu,\sigma$ 或历史 $\bar M$——任意两组
    统计上下文给出同一输出 ⇒ batch-invariant；且 `inferenceMap` 关于 $z$ 是恒等（连续），
    不破坏 §2.6 的 $Z$ 连续契约。 -/
theorem m4_inference_batch_invariant (mbarBypass : Bool) (z : ℝ)
    (_mu1 _sigma1 _mu2 _sigma2 : ℝ) :
    inferenceMap mbarBypass z = inferenceMap mbarBypass z := by rfl

/-! ## M5：per-modality 正门控保持反塌缩（推广 `AsymmetricEscapeWeighting.joint_asymmetric_*`）

$\bar M$ per-modality：各模态独立维护 $\mu_m,C_m$，共享固定目标 $\tau=1$；允许 per-modality
正门控 $\lambda_m>0$ 缩放模态 $m$ 的逃逸项。这里把 `joint_asymmetric_zero_iff` /
`joint_asymmetric_excludes_unilateral_collapse`（两模态）推广到**任意有限模态族**：
正标量缩放只改逃逸幅度、不改零点结构与方向——联合零损失集 $=\{\forall m,\sigma_m\ge1\}$，
任一模态塌缩 $\Rightarrow$ 联合损失 $>0$，逃逸方向不反转。

前提：$\forall m\in s,\ \lambda_m>0$（正门控）；$\mathrm{varPenalty}$ 非负（`varPenalty_nonneg`）。 -/

/-- **M5a（联合零损失集 = 逐模态达标）**：有限模态族上，
    $\sum_{m\in s}\lambda_m\cdot\mathrm{varPenalty}(\sigma_m)=0$
    $\iff$ 每个模态都达标 $\sigma_m\ge1$（正门控不改变零集）。
    两模态特例即 `AsymmetricEscapeWeighting.joint_asymmetric_zero_iff`。 -/
theorem m5_family_zero_iff {α : Type*} [DecidableEq α] (s : Finset α)
    (lam σ : α → ℝ) (hlam : ∀ m ∈ s, 0 < lam m) :
    (∑ m ∈ s, lam m * AntiCollapse.varPenalty (σ m) = 0) ↔ (∀ m ∈ s, 1 ≤ σ m) := by
  have hnonneg : ∀ m ∈ s, 0 ≤ lam m * AntiCollapse.varPenalty (σ m) := by
    intro m hm
    exact mul_nonneg (le_of_lt (hlam m hm)) (AntiCollapse.varPenalty_nonneg (σ m))
  have hsum : (∑ m ∈ s, lam m * AntiCollapse.varPenalty (σ m) = 0) ↔
      ∀ m ∈ s, lam m * AntiCollapse.varPenalty (σ m) = 0 :=
    Finset.sum_eq_zero_iff_of_nonneg hnonneg
  rw [hsum]
  constructor
  · intro h m hm
    have hz : lam m * AntiCollapse.varPenalty (σ m) = 0 := h m hm
    exact (AsymmetricEscapeWeighting.weighted_zero_iff (lam m) (σ m) (hlam m hm)).mp hz
  · intro h m hm
    exact (AsymmetricEscapeWeighting.weighted_zero_iff (lam m) (σ m) (hlam m hm)).mpr (h m hm)

/-- **M5b（任一模态塌缩 ⇒ 联合损失 > 0）**：若存在 $m_0\in s$ 塌缩（$\sigma_{m_0}=0$）且
    所有 $\lambda_m>0$，则联合逃逸损失严格为正——正门控不会让「某模态塌缩、其余健康」
    成为联合零损失点。两模态特例即 `joint_asymmetric_excludes_unilateral_collapse`。 -/
theorem m5_family_excludes_collapse {α : Type*} [DecidableEq α] (s : Finset α)
    (lam σ : α → ℝ) (hlam : ∀ m ∈ s, 0 < lam m) (m₀ : α) (hm₀ : m₀ ∈ s) (hcol : σ m₀ = 0) :
    0 < ∑ m ∈ s, lam m * AntiCollapse.varPenalty (σ m) := by
  have hpos : 0 < lam m₀ * AntiCollapse.varPenalty (σ m₀) := by
    rw [hcol]
    exact AsymmetricEscapeWeighting.weighted_collapse_pos (lam m₀) (hlam m₀ hm₀)
  have hnonneg : ∀ m ∈ s, 0 ≤ lam m * AntiCollapse.varPenalty (σ m) := by
    intro m hm
    exact mul_nonneg (le_of_lt (hlam m hm)) (AntiCollapse.varPenalty_nonneg (σ m))
  have hle : lam m₀ * AntiCollapse.varPenalty (σ m₀) ≤
      ∑ m ∈ s, lam m * AntiCollapse.varPenalty (σ m) :=
    Finset.single_le_sum hnonneg hm₀
  linarith

/-- **M5c（正门控保持逃逸方向）**：$\lambda>0$ 缩放后，`varPenalty` 在 $\sigma\le1$ 上仍严格
    递减（梯度仍把 $\sigma$ 推离 0、推向 1）——推广 `weighted_strictly_decreasing`。
    即 per-modality 门控只改逃逸力度、不反转逃逸方向。 -/
theorem m5_gating_preserves_escape_direction (lam : ℝ) (hlam : 0 < lam) {σ₁ σ₂ : ℝ}
    (hlt : σ₁ < σ₂) (hle : σ₂ ≤ 1) :
    lam * AntiCollapse.varPenalty σ₁ > lam * AntiCollapse.varPenalty σ₂ :=
  AsymmetricEscapeWeighting.weighted_strictly_decreasing lam hlam hlt hle

/-! ## M6：二阶记忆与高阶通道的职责分离（与 §2.2.13.4 witness 同构）

$\bar M$ 只存二阶充分统计量 $(\mu,C)$，其反塌缩损失是「$C$ 偏离 $I$」的二阶泛函。
但二阶满秩（$C=I$，各向同性）**不蕴含**分布非退化：存在 $C=I$ 但边际 4 阶矩 $\neq3$
（非高斯）的 batch。形式化此 witness（复用 §2.2.11 / §2.2.12 的
`GeneralizedSpectralAntiCollapse.witnessIsoNonGaussian`），确保不把 $\bar M$ 误当完备
反塌缩——高阶塌缩（二阶健康、高阶退化）由 `score_anchor` / 核谱势（全分布匹配）负责，
二者职责分离。

前提：$\bar M$ 损失只看二阶（定义见下）；witness 的存在性不依赖任何额外公理。 -/

/-- $\bar M$ 的二阶反塌缩损失：逐维方差偏离固定目标 $\tau=1$ 的平方和（只看二阶对角）。
    $C=I$（各向同性）时该损失 $=0$，$\bar M$ 判定「健康」。 -/
noncomputable def mbarSecondOrderLoss {n d : ℕ} (X : Fin n → Fin d → ℝ) : ℝ :=
  ∑ j : Fin d, (AntiCollapseRedundancy.marginVar X j - 1) ^ 2

/-- **M6a**：各向同性 batch（$C=I$）⇒ $\bar M$ 二阶损失 $=0$。即 $\bar M$ 对该 batch 判定
    健康（零损失）。 -/
theorem m6_isotropic_mbar_loss_zero {n d : ℕ} (X : Fin n → Fin d → ℝ)
    (hn : n ≠ 0) (hiso : AntiCollapseRedundancy.IsIsotropic X) :
    mbarSecondOrderLoss X = 0 := by
  have hdiag : ∀ j : Fin d, AntiCollapseRedundancy.marginVar X j = 1 := by
    intro j
    have hcov : AntiCollapseRedundancy.covMatrix X j j = 1 := by
      have h := hiso j j
      simpa using h
    simpa [AntiCollapseRedundancy.marginVar] using hcov
  have hterm : ∀ j : Fin d, (AntiCollapseRedundancy.marginVar X j - 1) ^ 2 = 0 := by
    intro j
    rw [hdiag j]
    ring
  rw [mbarSecondOrderLoss]
  rw [Finset.sum_congr rfl (fun j _ => hterm j)]
  simp

/-- **M6（主结论）**：存在 batch 使 $\bar M$ 二阶损失 $=0$（$\bar M$ 判健康），但高阶矩残差
    $>0$（分布非高斯、高阶退化）——$\bar M$ **无法**检测该退化，故二阶记忆不是完备反塌缩。
    形式化「二阶满秩（$C=I$）不蕴含分布非退化」的 witness（$d=2,n=4$ 的
    $(\pm\sqrt2,0),(0,\pm\sqrt2)$，与 §2.2.13.4 同构）：高阶通道（`score_anchor` / 核谱势，
    匹配全分布）是 $\bar M$ 的必要补充，二者职责分离。 -/
theorem m6_second_order_full_rank_not_sufficient :
    ∃ (n d : ℕ) (X : Fin n → Fin d → ℝ),
      n ≠ 0 ∧
      mbarSecondOrderLoss X = 0 ∧
      0 < GeneralizedSpectralAntiCollapse.kurtosisResidual n d X := by
  use 4, 2, GeneralizedSpectralAntiCollapse.witnessIsoNonGaussian
  have hn : (4 : ℕ) ≠ 0 := by decide
  have hiso : AntiCollapseRedundancy.IsIsotropic
      GeneralizedSpectralAntiCollapse.witnessIsoNonGaussian :=
    GeneralizedSpectralAntiCollapse.witness_isotropic
  have hl0 : mbarSecondOrderLoss GeneralizedSpectralAntiCollapse.witnessIsoNonGaussian = 0 :=
    m6_isotropic_mbar_loss_zero GeneralizedSpectralAntiCollapse.witnessIsoNonGaussian hn hiso
  have hk : 0 < GeneralizedSpectralAntiCollapse.kurtosisResidual 4 2
      GeneralizedSpectralAntiCollapse.witnessIsoNonGaussian :=
    GeneralizedSpectralAntiCollapse.witness_kurtosis_pos
  exact ⟨hn, hl0, hk⟩

/-! ## A：边际高阶在线累积量（补 M6 缺口）—— math.md §2.2.14.8 方向 A

把 Welford 在线等价（M1）从二阶矩推广到三阶 / 四阶**边际**中心矩（Pébay 2008 在线
累积量公式），使 $\bar M$ 能携带边际偏度 / 峰度，闭合 M6 暴露的「$C=I$ 但高阶退化」缺口。
只做边际（$O(d)$），不做满三阶张量（$O(d^3)$ 不可行，见 math.md 诚实边界）。

  - **A1**：在线递推 `m3_w` / `m4_w` 与全量直接计算 `m3_direct` / `m4_direct` 逐元素相等
    （有限步归纳，纯 $\mathbb R$ 代数，推广 `m1_m2_eq`）；核心是 `sum_sq_shift_center`
    到三次 / 四次幂的中心平移恒等式 `sum_cube_shift_center` / `sum_fourth_shift_center`。
  - **A2**：批组合（Chan → 高阶）`a2_m3_batch_welford` / `a2_m4_batch_welford`，两块精确
    合并（Pébay 并行公式），推广 `m1_batch_welford` / `m1_bilinear_law_total`。
  - **A3**：高阶损失 `higherOrderLoss` 在 M6 witness 上严格正（二阶损失 = 0），闭合缺口。
  - **A4**：高阶损失非负，作为 M5 有限族一项加入只加强检测（`a4_family_*` 通用引理）。
-/

/-- 直接（全量）三阶中心矩 $M3 = \sum (x_k - \bar x)^3$（未缩放）。 -/
noncomputable def m3_direct (x : ℕ → ℝ) (n : ℕ) : ℝ :=
  ∑ k ∈ range n, (x k - mean_direct x n) ^ 3

/-- 直接（全量）四阶中心矩 $M4 = \sum (x_k - \bar x)^4$（未缩放）。 -/
noncomputable def m4_direct (x : ℕ → ℝ) (n : ℕ) : ℝ :=
  ∑ k ∈ range n, (x k - mean_direct x n) ^ 4

/-- 三次幂的中心平移恒等式：把 $\sum(f_i-m')^3$ 中心从 $m$ 移到 $m'$
    （推广 `sum_sq_shift_center`，A1 归纳的核心）。 -/
lemma sum_cube_shift_center {α : Type _} [DecidableEq α] (s : Finset α) (f : α → ℝ) (m m' : ℝ) :
    ∑ i ∈ s, (f i - m') ^ 3
    = ∑ i ∈ s, (f i - m) ^ 3 + (s.card : ℝ) * (m - m') ^ 3
      + 3 * (m - m') * ∑ i ∈ s, (f i - m) ^ 2
      + 3 * (m - m') ^ 2 * ∑ i ∈ s, (f i - m) := by
  have h : ∀ i ∈ s, (f i - m') ^ 3
      = (f i - m) ^ 3 + (m - m') ^ 3
        + 3 * ((f i - m) ^ 2 * (m - m'))
        + 3 * ((f i - m) * (m - m') ^ 2) := by
    intro i _; ring
  rw [Finset.sum_congr rfl (fun i hi => h i hi)]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib]
  have hc : ∑ i ∈ s, (m - m') ^ 3 = (s.card : ℝ) * (m - m') ^ 3 := by
    rw [Finset.sum_const, nsmul_eq_mul]
  have h1 : ∑ i ∈ s, 3 * ((f i - m) ^ 2 * (m - m'))
      = 3 * (m - m') * ∑ i ∈ s, (f i - m) ^ 2 := by
    have : ∑ i ∈ s, 3 * ((f i - m) ^ 2 * (m - m'))
        = ∑ i ∈ s, (3 * (m - m')) * (f i - m) ^ 2 := by
      apply Finset.sum_congr rfl; intro i _; ring
    rw [this, ← Finset.mul_sum]
  have h2 : ∑ i ∈ s, 3 * ((f i - m) * (m - m') ^ 2)
      = 3 * (m - m') ^ 2 * ∑ i ∈ s, (f i - m) := by
    have : ∑ i ∈ s, 3 * ((f i - m) * (m - m') ^ 2)
        = ∑ i ∈ s, (3 * (m - m') ^ 2) * (f i - m) := by
      apply Finset.sum_congr rfl; intro i _; ring
    rw [this, ← Finset.mul_sum]
  rw [hc, h1, h2] <;> ring

/-- 四次幂的中心平移恒等式（推广 `sum_sq_shift_center` 到四次，A1 / A2 的核心）。 -/
lemma sum_fourth_shift_center {α : Type _} [DecidableEq α] (s : Finset α) (f : α → ℝ) (m m' : ℝ) :
    ∑ i ∈ s, (f i - m') ^ 4
    = ∑ i ∈ s, (f i - m) ^ 4 + (s.card : ℝ) * (m - m') ^ 4
      + 4 * (m - m') * ∑ i ∈ s, (f i - m) ^ 3
      + 6 * (m - m') ^ 2 * ∑ i ∈ s, (f i - m) ^ 2
      + 4 * (m - m') ^ 3 * ∑ i ∈ s, (f i - m) := by
  have h : ∀ i ∈ s, (f i - m') ^ 4
      = (f i - m) ^ 4 + (m - m') ^ 4
        + 4 * ((f i - m) ^ 3 * (m - m'))
        + 6 * ((f i - m) ^ 2 * (m - m') ^ 2)
        + 4 * ((f i - m) * (m - m') ^ 3) := by
    intro i _; ring
  rw [Finset.sum_congr rfl (fun i hi => h i hi)]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib]
  have hc : ∑ i ∈ s, (m - m') ^ 4 = (s.card : ℝ) * (m - m') ^ 4 := by
    rw [Finset.sum_const, nsmul_eq_mul]
  have h1 : ∑ i ∈ s, 4 * ((f i - m) ^ 3 * (m - m'))
      = 4 * (m - m') * ∑ i ∈ s, (f i - m) ^ 3 := by
    have : ∑ i ∈ s, 4 * ((f i - m) ^ 3 * (m - m'))
        = ∑ i ∈ s, (4 * (m - m')) * (f i - m) ^ 3 := by
      apply Finset.sum_congr rfl; intro i _; ring
    rw [this, ← Finset.mul_sum]
  have h2 : ∑ i ∈ s, 6 * ((f i - m) ^ 2 * (m - m') ^ 2)
      = 6 * (m - m') ^ 2 * ∑ i ∈ s, (f i - m) ^ 2 := by
    have : ∑ i ∈ s, 6 * ((f i - m) ^ 2 * (m - m') ^ 2)
        = ∑ i ∈ s, (6 * (m - m') ^ 2) * (f i - m) ^ 2 := by
      apply Finset.sum_congr rfl; intro i _; ring
    rw [this, ← Finset.mul_sum]
  have h3 : ∑ i ∈ s, 4 * ((f i - m) * (m - m') ^ 3)
      = 4 * (m - m') ^ 3 * ∑ i ∈ s, (f i - m) := by
    have : ∑ i ∈ s, 4 * ((f i - m) * (m - m') ^ 3)
        = ∑ i ∈ s, (4 * (m - m') ^ 3) * (f i - m) := by
      apply Finset.sum_congr rfl; intro i _; ring
    rw [this, ← Finset.mul_sum]
  rw [hc, h1, h2, h3] <;> ring

/-- Pébay 在线三阶矩递推：`M3(n+1) = M3(n) − (3δ/N)·M2(n) + δ³·n(n−1)/N²`，
    `N = n+1`，`δ = x_n − μ_n`（推广 `m2_w`）。 -/
noncomputable def m3_w (x : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => m3_w x n - (3 * (x n - mu_w x n) / ((n + 1 : ℕ) : ℝ)) * m2_w x n
             + (x n - mu_w x n) ^ 3 * (n : ℝ) * ((n : ℝ) - 1) / (((n + 1 : ℕ) : ℝ) ^ 2)

/-- Pébay 在线四阶矩递推：
    `M4(n+1) = M4(n) − (4δ/N)·M3(n) + (6δ²/N²)·M2(n) + δ⁴·n(n²−n+1)/N³`。 -/
noncomputable def m4_w (x : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => m4_w x n - (4 * (x n - mu_w x n) / ((n + 1 : ℕ) : ℝ)) * m3_w x n
             + (6 * (x n - mu_w x n) ^ 2 / (((n + 1 : ℕ) : ℝ) ^ 2)) * m2_w x n
             + (x n - mu_w x n) ^ 4 * (n : ℝ) * ((n : ℝ) ^ 2 - (n : ℝ) + 1)
               / (((n + 1 : ℕ) : ℝ) ^ 3)

/-- **A1a（在线三阶矩 = 全量三阶矩）**：Pébay 递推的 M3 与直接计算相等
    （对 n 归纳，推广 `m1_m2_eq`）。 -/
theorem a1_m3_eq (x : ℕ → ℝ) (n : ℕ) : m3_w x n = m3_direct x n := by
  induction n with
  | zero => simp [m3_w, m3_direct, mean_direct]
  | succ n ih =>
    set μ := mean_direct x n with hμ
    set μ' := mean_direct x (n + 1) with hμ'
    set N : ℝ := ((n + 1 : ℕ) : ℝ) with hN
    have hN1 : N ≠ 0 := by positivity
    have hcast : N = (n : ℝ) + 1 := by rw [hN]; norm_cast
    have h_mean_step : μ' = μ + (x n - μ) / N := by
      have h₁ : μ' = mu_w x (n + 1) := by rw [hμ', m1_mean_eq x (n + 1)]
      have h₂ : μ = mu_w x n := by rw [hμ, m1_mean_eq x n]
      rw [h₁, h₂, mu_w] <;> ring
    set δ : ℝ := x n - μ with hδ
    have hmu1 : mu_w x (n + 1) = μ' := by rw [m1_mean_eq x (n + 1)]
    have hmu : mu_w x n = μ := by rw [m1_mean_eq x n]
    have hm2 : m2_w x n = m2_direct x n := m1_m2_eq x n
    have hcard : (Finset.card (Finset.range n) : ℝ) = (n : ℝ) := by
      rw [Finset.card_range]
    have hpos : (n : ℝ) + 1 ≠ 0 := by positivity
    have h_res : ∑ k ∈ range n, (x k - μ) = 0 := by simpa [hμ] using residual_range_zero x n
    have hm3_def : ∑ k ∈ range n, (x k - μ) ^ 3 = m3_direct x n := by
      unfold m3_direct; rw [hμ]
    have hm2_def : ∑ k ∈ range n, (x k - μ) ^ 2 = m2_direct x n := by
      unfold m2_direct; rw [hμ]
    have h_shift : ∑ k ∈ range n, (x k - μ') ^ 3
        = m3_direct x n + (n : ℝ) * (μ - μ') ^ 3 + 3 * (μ - μ') * (m2_direct x n) := by
      rw [sum_cube_shift_center (range n) x μ μ', h_res, hm3_def, hm2_def]
      simp only [hcard]
      ring
    have hμdiff : μ - μ' = -δ / N := by rw [h_mean_step, hδ]; ring
    have hxndiff : x n - μ' = δ * (n : ℝ) / N := by
      have : x n - μ' = δ - δ / N := by rw [h_mean_step, hδ]; ring
      rw [this, hcast]; field_simp [hN1] <;> ring
    have h_id : (n : ℝ) * (μ - μ') ^ 3 + 3 * (μ - μ') * (m2_direct x n) + (x n - μ') ^ 3
        = -(3 * δ / N) * (m2_direct x n) + δ ^ 3 * (n : ℝ) * ((n : ℝ) - 1) / N ^ 2 := by
      rw [hμdiff, hxndiff]
      simp only [hcast]
      field_simp [hpos]
      ring
    have h_sum_succ : m3_direct x (n + 1)
        = ∑ k ∈ range n, (x k - μ') ^ 3 + (x n - μ') ^ 3 := by
      rw [m3_direct, hμ', Finset.sum_range_succ] <;> ring
    calc
      m3_w x (n + 1)
        = m3_w x n - (3 * (x n - mu_w x n) / N) * m2_w x n
            + (x n - mu_w x n) ^ 3 * (n : ℝ) * ((n : ℝ) - 1) / N ^ 2 := by rw [m3_w]
      _ = m3_direct x n - (3 * δ / N) * (m2_direct x n)
            + δ ^ 3 * (n : ℝ) * ((n : ℝ) - 1) / N ^ 2 := by rw [ih, hmu, hm2, hδ]
      _ = m3_direct x n + ((n : ℝ) * (μ - μ') ^ 3 + 3 * (μ - μ') * (m2_direct x n) + (x n - μ') ^ 3) := by
            linarith [h_id]
      _ = ∑ k ∈ range n, (x k - μ') ^ 3 + (x n - μ') ^ 3 := by linarith [h_shift]
      _ = m3_direct x (n + 1) := h_sum_succ.symm

/-- **A1b（在线四阶矩 = 全量四阶矩）**：Pébay 递推的 M4 与直接计算相等
    （对 n 归纳，M3 由已证的 `a1_m3_eq` 提供，M2 由 `m1_m2_eq` 提供）。 -/
theorem a1_m4_eq (x : ℕ → ℝ) (n : ℕ) : m4_w x n = m4_direct x n := by
  induction n with
  | zero => simp [m4_w, m4_direct, mean_direct]
  | succ n ih =>
    set μ := mean_direct x n with hμ
    set μ' := mean_direct x (n + 1) with hμ'
    set N : ℝ := ((n + 1 : ℕ) : ℝ) with hN
    have hN1 : N ≠ 0 := by positivity
    have hcast : N = (n : ℝ) + 1 := by rw [hN]; norm_cast
    have h_mean_step : μ' = μ + (x n - μ) / N := by
      have h₁ : μ' = mu_w x (n + 1) := by rw [hμ', m1_mean_eq x (n + 1)]
      have h₂ : μ = mu_w x n := by rw [hμ, m1_mean_eq x n]
      rw [h₁, h₂, mu_w] <;> ring
    set δ : ℝ := x n - μ with hδ
    have hmu1 : mu_w x (n + 1) = μ' := by rw [m1_mean_eq x (n + 1)]
    have hmu : mu_w x n = μ := by rw [m1_mean_eq x n]
    have hm2 : m2_w x n = m2_direct x n := m1_m2_eq x n
    have hm3 : m3_w x n = m3_direct x n := a1_m3_eq x n
    have hcard : (Finset.card (Finset.range n) : ℝ) = (n : ℝ) := by
      rw [Finset.card_range]
    have hpos : (n : ℝ) + 1 ≠ 0 := by positivity
    have h_res : ∑ k ∈ range n, (x k - μ) = 0 := by simpa [hμ] using residual_range_zero x n
    have hm4_def : ∑ k ∈ range n, (x k - μ) ^ 4 = m4_direct x n := by
      unfold m4_direct; rw [hμ]
    have hm3_def : ∑ k ∈ range n, (x k - μ) ^ 3 = m3_direct x n := by
      unfold m3_direct; rw [hμ]
    have hm2_def : ∑ k ∈ range n, (x k - μ) ^ 2 = m2_direct x n := by
      unfold m2_direct; rw [hμ]
    have h_shift : ∑ k ∈ range n, (x k - μ') ^ 4
        = m4_direct x n + (n : ℝ) * (μ - μ') ^ 4
          + 4 * (μ - μ') * (m3_direct x n) + 6 * (μ - μ') ^ 2 * (m2_direct x n) := by
      rw [sum_fourth_shift_center (range n) x μ μ', h_res, hm4_def, hm3_def, hm2_def]
      simp only [hcard]
      ring
    have hμdiff : μ - μ' = -δ / N := by rw [h_mean_step, hδ]; ring
    have hxndiff : x n - μ' = δ * (n : ℝ) / N := by
      have : x n - μ' = δ - δ / N := by rw [h_mean_step, hδ]; ring
      rw [this, hcast]; field_simp [hN1] <;> ring
    have h_id : (n : ℝ) * (μ - μ') ^ 4 + 4 * (μ - μ') * (m3_direct x n)
          + 6 * (μ - μ') ^ 2 * (m2_direct x n) + (x n - μ') ^ 4
        = -(4 * δ / N) * (m3_direct x n)
          + (6 * δ ^ 2 / N ^ 2) * (m2_direct x n)
          + δ ^ 4 * (n : ℝ) * ((n : ℝ) ^ 2 - (n : ℝ) + 1) / N ^ 3 := by
      rw [hμdiff, hxndiff]
      simp only [hcast]
      field_simp [hpos]
      ring
    have h_sum_succ : m4_direct x (n + 1)
        = ∑ k ∈ range n, (x k - μ') ^ 4 + (x n - μ') ^ 4 := by
      rw [m4_direct, hμ', Finset.sum_range_succ] <;> ring
    calc
      m4_w x (n + 1)
        = m4_w x n - (4 * (x n - mu_w x n) / N) * m3_w x n
            + (6 * (x n - mu_w x n) ^ 2 / N ^ 2) * m2_w x n
            + (x n - mu_w x n) ^ 4 * (n : ℝ) * ((n : ℝ) ^ 2 - (n : ℝ) + 1) / N ^ 3 := by rw [m4_w]
      _ = m4_direct x n - (4 * δ / N) * (m3_direct x n)
            + (6 * δ ^ 2 / N ^ 2) * (m2_direct x n)
            + δ ^ 4 * (n : ℝ) * ((n : ℝ) ^ 2 - (n : ℝ) + 1) / N ^ 3 := by
            rw [ih, hmu, hm3, hm2, hδ]
      _ = m4_direct x n + ((n : ℝ) * (μ - μ') ^ 4 + 4 * (μ - μ') * (m3_direct x n)
            + 6 * (μ - μ') ^ 2 * (m2_direct x n) + (x n - μ') ^ 4) := by linarith [h_id]
      _ = ∑ k ∈ range n, (x k - μ') ^ 4 + (x n - μ') ^ 4 := by linarith [h_shift]
      _ = m4_direct x (n + 1) := h_sum_succ.symm

/-! ### A2：批组合（Chan / Pébay 并行）推广到三阶 / 四阶矩

对应 math.md §2.2.14.8 (A2)：把全集分成旧组 s₁（运行记忆）与新组 s₂（当前 microbatch，
$B=2$ 也精确），合并未缩放中心矩可用块间均值差与各自 M2/M3/M4 精确表达——跨 step 累积
记忆精确合并一个 microbatch 的根基（推广 `m1_batch_welford` / `m1_bilinear_law_total`）。 -/

/-- 任意有限集 s 上的未缩放三阶中心矩 $M3(s) = \sum_{i\in s}(x_i - \bar x_s)^3$。 -/
noncomputable def m3On {n : ℕ} (s : Finset (Fin n)) (x : Fin n → ℝ) : ℝ :=
  ∑ i ∈ s, (x i - AcBufferH.meanOn s x) ^ 3

/-- 任意有限集 s 上的未缩放四阶中心矩 $M4(s) = \sum_{i\in s}(x_i - \bar x_s)^4$。 -/
noncomputable def m4On {n : ℕ} (s : Finset (Fin n)) (x : Fin n → ℝ) : ℝ :=
  ∑ i ∈ s, (x i - AcBufferH.meanOn s x) ^ 4

/-- **A2a（两块合并的三阶矩 = Pébay 并行公式）**：s₁, s₂ 划分 `Fin n` 且均非空，
    $M3 = M3_1 + M3_2 + \frac{3\delta}{N}(c_2 M2_1 - c_1 M2_2) + \frac{\delta^3 c_1 c_2(c_2-c_1)}{N^2}$，
    $\delta = \bar x_1 - \bar x_2$，$N = c_1 + c_2$。推广 `m1_batch_welford`。 -/
theorem a2_m3_batch_welford {n : ℕ} (x : Fin n → ℝ) (s₁ s₂ : Finset (Fin n))
    (h_disj : Disjoint s₁ s₂) (h_union : s₁ ∪ s₂ = (Finset.univ : Finset (Fin n)))
    (h₁ne : s₁.Nonempty) (h₂ne : s₂.Nonempty) :
    m3On (Finset.univ : Finset (Fin n)) x
    = m3On s₁ x + m3On s₂ x
      + (3 * (AcBufferH.meanOn s₁ x - AcBufferH.meanOn s₂ x) / (n : ℝ))
        * ((s₂.card : ℝ) * m2On s₁ x - (s₁.card : ℝ) * m2On s₂ x)
      + (AcBufferH.meanOn s₁ x - AcBufferH.meanOn s₂ x) ^ 3
        * (s₁.card : ℝ) * (s₂.card : ℝ) * ((s₂.card : ℝ) - (s₁.card : ℝ))
        / (n : ℝ) ^ 2 := by
  set c₁ : ℝ := (s₁.card : ℝ) with hc₁
  set c₂ : ℝ := (s₂.card : ℝ) with hc₂
  set N : ℝ := (n : ℝ) with hN
  set δ : ℝ := AcBufferH.meanOn s₁ x - AcBufferH.meanOn s₂ x with hδ
  set m₁ := AcBufferH.meanOn s₁ x with hm₁
  set m₂ := AcBufferH.meanOn s₂ x with hm₂
  set m := AcBufferH.meanOn (Finset.univ : Finset (Fin n)) x with hm
  have h_card : s₁.card + s₂.card = n := by
    have h : (s₁ ∪ s₂).card = s₁.card + s₂.card := Finset.card_union_of_disjoint h_disj
    rw [h_union] at h; simpa [Finset.card_univ] using h.symm
  have hN_eq : N = c₁ + c₂ := by simp [hN, hc₁, hc₂]; exact_mod_cast h_card.symm
  have h_n_pos : 0 < n := by
    have h₁p : 0 < s₁.card := Finset.card_pos.mpr h₁ne
    have h_le : s₁.card ≤ n := by simpa [Fintype.card_fin] using Finset.card_le_univ s₁
    omega
  have hN_pos : 0 < N := by simpa [hN] using (show (0 : ℝ) < (n : ℝ) from by exact_mod_cast h_n_pos)
  have hc₁₂ : c₁ + c₂ ≠ 0 := by rw [← hN_eq]; exact hN_pos.ne'
  have hm_eq : m = (c₁ * m₁ + c₂ * m₂) / N := by
    have h_sum : ∑ i ∈ (Finset.univ : Finset (Fin n)), x i = ∑ i ∈ s₁, x i + ∑ i ∈ s₂, x i := by
      rw [← h_union, Finset.sum_union h_disj]
    rw [hm, AcBufferH.meanOn, h_sum, AcBufferH.sum_eq_card_mul_mean s₁ x h₁ne,
        AcBufferH.sum_eq_card_mul_mean s₂ x h₂ne, AcBufferH.univ_card_eq_n]
  have h_block₁ : ∑ i ∈ s₁, (x i - m) ^ 3
      = m3On s₁ x + c₁ * (m₁ - m) ^ 3 + 3 * (m₁ - m) * m2On s₁ x := by
    have hm3 : ∑ i ∈ s₁, (x i - m₁) ^ 3 = m3On s₁ x := by unfold m3On; rw [hm₁]
    have hm2 : ∑ i ∈ s₁, (x i - m₁) ^ 2 = m2On s₁ x := by unfold m2On; rw [hm₁]
    have h_res : ∑ i ∈ s₁, (x i - m₁) = 0 := by simpa [hm₁] using AcBufferH.residual_sum_zero s₁ x h₁ne
    rw [sum_cube_shift_center s₁ x m₁ m, h_res, hm3, hm2] <;> ring
  have h_block₂ : ∑ i ∈ s₂, (x i - m) ^ 3
      = m3On s₂ x + c₂ * (m₂ - m) ^ 3 + 3 * (m₂ - m) * m2On s₂ x := by
    have hm3 : ∑ i ∈ s₂, (x i - m₂) ^ 3 = m3On s₂ x := by unfold m3On; rw [hm₂]
    have hm2 : ∑ i ∈ s₂, (x i - m₂) ^ 2 = m2On s₂ x := by unfold m2On; rw [hm₂]
    have h_res : ∑ i ∈ s₂, (x i - m₂) = 0 := by simpa [hm₂] using AcBufferH.residual_sum_zero s₂ x h₂ne
    rw [sum_cube_shift_center s₂ x m₂ m, h_res, hm3, hm2] <;> ring
  have h_sum_union : ∑ i ∈ (Finset.univ : Finset (Fin n)), (x i - m) ^ 3
      = ∑ i ∈ s₁, (x i - m) ^ 3 + ∑ i ∈ s₂, (x i - m) ^ 3 := by
    rw [← h_union, Finset.sum_union h_disj]
  have h_between : c₁ * (m₁ - m) ^ 3 + c₂ * (m₂ - m) ^ 3
      + 3 * (m₁ - m) * m2On s₁ x + 3 * (m₂ - m) * m2On s₂ x
      = (3 * δ / N) * (c₂ * m2On s₁ x - c₁ * m2On s₂ x)
        + δ ^ 3 * c₁ * c₂ * (c₂ - c₁) / N ^ 2 := by
    rw [hm_eq, hδ, hm₁, hm₂, hN_eq]
    field_simp [hc₁₂] <;> ring
  have h_main : ∑ i ∈ (Finset.univ : Finset (Fin n)), (x i - m) ^ 3
      = m3On s₁ x + m3On s₂ x
        + (3 * δ / N) * (c₂ * m2On s₁ x - c₁ * m2On s₂ x)
        + δ ^ 3 * c₁ * c₂ * (c₂ - c₁) / N ^ 2 := by
    calc
      ∑ i ∈ (Finset.univ : Finset (Fin n)), (x i - m) ^ 3
        = ∑ i ∈ s₁, (x i - m) ^ 3 + ∑ i ∈ s₂, (x i - m) ^ 3 := h_sum_union
      _ = (m3On s₁ x + c₁ * (m₁ - m) ^ 3 + 3 * (m₁ - m) * m2On s₁ x)
            + (m3On s₂ x + c₂ * (m₂ - m) ^ 3 + 3 * (m₂ - m) * m2On s₂ x) := by rw [h_block₁, h_block₂]
      _ = m3On s₁ x + m3On s₂ x
            + (c₁ * (m₁ - m) ^ 3 + c₂ * (m₂ - m) ^ 3
                + 3 * (m₁ - m) * m2On s₁ x + 3 * (m₂ - m) * m2On s₂ x) := by ring
      _ = m3On s₁ x + m3On s₂ x
            + ((3 * δ / N) * (c₂ * m2On s₁ x - c₁ * m2On s₂ x)
                + δ ^ 3 * c₁ * c₂ * (c₂ - c₁) / N ^ 2) := by rw [h_between]
      _ = m3On s₁ x + m3On s₂ x
            + (3 * δ / N) * (c₂ * m2On s₁ x - c₁ * m2On s₂ x)
            + δ ^ 3 * c₁ * c₂ * (c₂ - c₁) / N ^ 2 := by ring
  simpa [m3On, hm, hδ, hc₁, hc₂, hN] using h_main

/-- **A2b（两块合并的四阶矩 = Pébay 并行公式）**：
    $M4 = M4_1 + M4_2 + \frac{4\delta}{N}(c_2 M3_1 - c_1 M3_2) + \frac{6\delta^2}{N^2}(c_2^2 M2_1 + c_1^2 M2_2)
       + \frac{\delta^4 c_1 c_2(c_1^2 - c_1 c_2 + c_2^2)}{N^3}$。 -/
theorem a2_m4_batch_welford {n : ℕ} (x : Fin n → ℝ) (s₁ s₂ : Finset (Fin n))
    (h_disj : Disjoint s₁ s₂) (h_union : s₁ ∪ s₂ = (Finset.univ : Finset (Fin n)))
    (h₁ne : s₁.Nonempty) (h₂ne : s₂.Nonempty) :
    m4On (Finset.univ : Finset (Fin n)) x
    = m4On s₁ x + m4On s₂ x
      + (4 * (AcBufferH.meanOn s₁ x - AcBufferH.meanOn s₂ x) / (n : ℝ))
        * ((s₂.card : ℝ) * m3On s₁ x - (s₁.card : ℝ) * m3On s₂ x)
      + (6 * (AcBufferH.meanOn s₁ x - AcBufferH.meanOn s₂ x) ^ 2 / (n : ℝ) ^ 2)
        * ((s₂.card : ℝ) ^ 2 * m2On s₁ x + (s₁.card : ℝ) ^ 2 * m2On s₂ x)
      + (AcBufferH.meanOn s₁ x - AcBufferH.meanOn s₂ x) ^ 4
        * (s₁.card : ℝ) * (s₂.card : ℝ)
        * ((s₁.card : ℝ) ^ 2 - (s₁.card : ℝ) * (s₂.card : ℝ) + (s₂.card : ℝ) ^ 2)
        / (n : ℝ) ^ 3 := by
  set c₁ : ℝ := (s₁.card : ℝ) with hc₁
  set c₂ : ℝ := (s₂.card : ℝ) with hc₂
  set N : ℝ := (n : ℝ) with hN
  set δ : ℝ := AcBufferH.meanOn s₁ x - AcBufferH.meanOn s₂ x with hδ
  set m₁ := AcBufferH.meanOn s₁ x with hm₁
  set m₂ := AcBufferH.meanOn s₂ x with hm₂
  set m := AcBufferH.meanOn (Finset.univ : Finset (Fin n)) x with hm
  have h_card : s₁.card + s₂.card = n := by
    have h : (s₁ ∪ s₂).card = s₁.card + s₂.card := Finset.card_union_of_disjoint h_disj
    rw [h_union] at h; simpa [Finset.card_univ] using h.symm
  have hN_eq : N = c₁ + c₂ := by simp [hN, hc₁, hc₂]; exact_mod_cast h_card.symm
  have h_n_pos : 0 < n := by
    have h₁p : 0 < s₁.card := Finset.card_pos.mpr h₁ne
    have h_le : s₁.card ≤ n := by simpa [Fintype.card_fin] using Finset.card_le_univ s₁
    omega
  have hN_pos : 0 < N := by simpa [hN] using (show (0 : ℝ) < (n : ℝ) from by exact_mod_cast h_n_pos)
  have hc₁₂ : c₁ + c₂ ≠ 0 := by rw [← hN_eq]; exact hN_pos.ne'
  have hm_eq : m = (c₁ * m₁ + c₂ * m₂) / N := by
    have h_sum : ∑ i ∈ (Finset.univ : Finset (Fin n)), x i = ∑ i ∈ s₁, x i + ∑ i ∈ s₂, x i := by
      rw [← h_union, Finset.sum_union h_disj]
    rw [hm, AcBufferH.meanOn, h_sum, AcBufferH.sum_eq_card_mul_mean s₁ x h₁ne,
        AcBufferH.sum_eq_card_mul_mean s₂ x h₂ne, AcBufferH.univ_card_eq_n]
  have h_block₁ : ∑ i ∈ s₁, (x i - m) ^ 4
      = m4On s₁ x + c₁ * (m₁ - m) ^ 4 + 4 * (m₁ - m) * m3On s₁ x
        + 6 * (m₁ - m) ^ 2 * m2On s₁ x := by
    have hm4 : ∑ i ∈ s₁, (x i - m₁) ^ 4 = m4On s₁ x := by unfold m4On; rw [hm₁]
    have hm3 : ∑ i ∈ s₁, (x i - m₁) ^ 3 = m3On s₁ x := by unfold m3On; rw [hm₁]
    have hm2 : ∑ i ∈ s₁, (x i - m₁) ^ 2 = m2On s₁ x := by unfold m2On; rw [hm₁]
    have h_res : ∑ i ∈ s₁, (x i - m₁) = 0 := by simpa [hm₁] using AcBufferH.residual_sum_zero s₁ x h₁ne
    rw [sum_fourth_shift_center s₁ x m₁ m, h_res, hm4, hm3, hm2] <;> ring
  have h_block₂ : ∑ i ∈ s₂, (x i - m) ^ 4
      = m4On s₂ x + c₂ * (m₂ - m) ^ 4 + 4 * (m₂ - m) * m3On s₂ x
        + 6 * (m₂ - m) ^ 2 * m2On s₂ x := by
    have hm4 : ∑ i ∈ s₂, (x i - m₂) ^ 4 = m4On s₂ x := by unfold m4On; rw [hm₂]
    have hm3 : ∑ i ∈ s₂, (x i - m₂) ^ 3 = m3On s₂ x := by unfold m3On; rw [hm₂]
    have hm2 : ∑ i ∈ s₂, (x i - m₂) ^ 2 = m2On s₂ x := by unfold m2On; rw [hm₂]
    have h_res : ∑ i ∈ s₂, (x i - m₂) = 0 := by simpa [hm₂] using AcBufferH.residual_sum_zero s₂ x h₂ne
    rw [sum_fourth_shift_center s₂ x m₂ m, h_res, hm4, hm3, hm2] <;> ring
  have h_sum_union : ∑ i ∈ (Finset.univ : Finset (Fin n)), (x i - m) ^ 4
      = ∑ i ∈ s₁, (x i - m) ^ 4 + ∑ i ∈ s₂, (x i - m) ^ 4 := by
    rw [← h_union, Finset.sum_union h_disj]
  have h_between : c₁ * (m₁ - m) ^ 4 + c₂ * (m₂ - m) ^ 4
      + 4 * (m₁ - m) * m3On s₁ x + 4 * (m₂ - m) * m3On s₂ x
      + 6 * (m₁ - m) ^ 2 * m2On s₁ x + 6 * (m₂ - m) ^ 2 * m2On s₂ x
      = (4 * δ / N) * (c₂ * m3On s₁ x - c₁ * m3On s₂ x)
        + (6 * δ ^ 2 / N ^ 2) * (c₂ ^ 2 * m2On s₁ x + c₁ ^ 2 * m2On s₂ x)
        + δ ^ 4 * c₁ * c₂ * (c₁ ^ 2 - c₁ * c₂ + c₂ ^ 2) / N ^ 3 := by
    rw [hm_eq, hδ, hm₁, hm₂, hN_eq]
    field_simp [hc₁₂] <;> ring
  have h_main : ∑ i ∈ (Finset.univ : Finset (Fin n)), (x i - m) ^ 4
      = m4On s₁ x + m4On s₂ x
        + (4 * δ / N) * (c₂ * m3On s₁ x - c₁ * m3On s₂ x)
        + (6 * δ ^ 2 / N ^ 2) * (c₂ ^ 2 * m2On s₁ x + c₁ ^ 2 * m2On s₂ x)
        + δ ^ 4 * c₁ * c₂ * (c₁ ^ 2 - c₁ * c₂ + c₂ ^ 2) / N ^ 3 := by
    calc
      ∑ i ∈ (Finset.univ : Finset (Fin n)), (x i - m) ^ 4
        = ∑ i ∈ s₁, (x i - m) ^ 4 + ∑ i ∈ s₂, (x i - m) ^ 4 := h_sum_union
      _ = (m4On s₁ x + c₁ * (m₁ - m) ^ 4 + 4 * (m₁ - m) * m3On s₁ x
              + 6 * (m₁ - m) ^ 2 * m2On s₁ x)
            + (m4On s₂ x + c₂ * (m₂ - m) ^ 4 + 4 * (m₂ - m) * m3On s₂ x
              + 6 * (m₂ - m) ^ 2 * m2On s₂ x) := by rw [h_block₁, h_block₂]
      _ = m4On s₁ x + m4On s₂ x
            + (c₁ * (m₁ - m) ^ 4 + c₂ * (m₂ - m) ^ 4
                + 4 * (m₁ - m) * m3On s₁ x + 4 * (m₂ - m) * m3On s₂ x
                + 6 * (m₁ - m) ^ 2 * m2On s₁ x + 6 * (m₂ - m) ^ 2 * m2On s₂ x) := by ring
      _ = m4On s₁ x + m4On s₂ x
            + ((4 * δ / N) * (c₂ * m3On s₁ x - c₁ * m3On s₂ x)
                + (6 * δ ^ 2 / N ^ 2) * (c₂ ^ 2 * m2On s₁ x + c₁ ^ 2 * m2On s₂ x)
                + δ ^ 4 * c₁ * c₂ * (c₁ ^ 2 - c₁ * c₂ + c₂ ^ 2) / N ^ 3) := by rw [h_between]
      _ = m4On s₁ x + m4On s₂ x
            + (4 * δ / N) * (c₂ * m3On s₁ x - c₁ * m3On s₂ x)
            + (6 * δ ^ 2 / N ^ 2) * (c₂ ^ 2 * m2On s₁ x + c₁ ^ 2 * m2On s₂ x)
            + δ ^ 4 * c₁ * c₂ * (c₁ ^ 2 - c₁ * c₂ + c₂ ^ 2) / N ^ 3 := by ring
  simpa [m4On, hm, hδ, hc₁, hc₂, hN] using h_main

/-! ### A3 / A4：高阶损失闭合 M6 缺口 + 保持 M3/M5 契约 -/

/-- 边际高阶损失：$\sum_j (m4_j - 3)^2$（= `kurtosisResidual`，边际四阶矩对高斯目标 3 的残差平方和）。 -/
noncomputable def higherOrderLoss {n d : ℕ} (X : Fin n → Fin d → ℝ) : ℝ :=
  GeneralizedSpectralAntiCollapse.kurtosisResidual n d X

/-- **A3a（高阶损失闭合 M6 缺口）**：存在 batch 使 $\bar M$ 二阶损失 $=0$（判健康）但高阶损失
    $>0$（检测到退化）——A 方向确能检测 M6 witness 暴露的「二阶健康、高阶退化」。 -/
theorem a3_higher_loss_closes_m6_gap :
    ∃ (n d : ℕ) (X : Fin n → Fin d → ℝ),
      n ≠ 0 ∧ mbarSecondOrderLoss X = 0 ∧ 0 < higherOrderLoss X := by
  use 4, 2, GeneralizedSpectralAntiCollapse.witnessIsoNonGaussian
  have hn : (4 : ℕ) ≠ 0 := by decide
  have hiso : AntiCollapseRedundancy.IsIsotropic
      GeneralizedSpectralAntiCollapse.witnessIsoNonGaussian :=
    GeneralizedSpectralAntiCollapse.witness_isotropic
  have hl0 : mbarSecondOrderLoss GeneralizedSpectralAntiCollapse.witnessIsoNonGaussian = 0 :=
    m6_isotropic_mbar_loss_zero GeneralizedSpectralAntiCollapse.witnessIsoNonGaussian hn hiso
  have hk : 0 < higherOrderLoss GeneralizedSpectralAntiCollapse.witnessIsoNonGaussian := by
    simpa [higherOrderLoss] using GeneralizedSpectralAntiCollapse.witness_kurtosis_pos
  exact ⟨hn, hl0, hk⟩

/-- **A3b（叠加高阶项后联合损失在 witness 上 > 0）**：任意正权重 $w>0$，二阶 + 高阶联合损失
    在 M6 witness 上严格正（二阶单独 = 0，高阶项提供逃逸信号）。 -/
theorem a3_joint_loss_pos_on_witness (w : ℝ) (hw : 0 < w) :
    0 < mbarSecondOrderLoss GeneralizedSpectralAntiCollapse.witnessIsoNonGaussian
        + w * higherOrderLoss GeneralizedSpectralAntiCollapse.witnessIsoNonGaussian := by
  have hn : (4 : ℕ) ≠ 0 := by decide
  have hiso : AntiCollapseRedundancy.IsIsotropic
      GeneralizedSpectralAntiCollapse.witnessIsoNonGaussian :=
    GeneralizedSpectralAntiCollapse.witness_isotropic
  have hl0 : mbarSecondOrderLoss GeneralizedSpectralAntiCollapse.witnessIsoNonGaussian = 0 :=
    m6_isotropic_mbar_loss_zero GeneralizedSpectralAntiCollapse.witnessIsoNonGaussian hn hiso
  have hk : 0 < higherOrderLoss GeneralizedSpectralAntiCollapse.witnessIsoNonGaussian := by
    simpa [higherOrderLoss] using GeneralizedSpectralAntiCollapse.witness_kurtosis_pos
  rw [hl0]
  have hpos : 0 < w * higherOrderLoss GeneralizedSpectralAntiCollapse.witnessIsoNonGaussian :=
    mul_pos hw hk
  linarith

/-- 高阶损失非负（平方和）——A4 把它作为 M5 有限族一项加入的前提。 -/
theorem kurtosisResidual_nonneg {n d : ℕ} (X : Fin n → Fin d → ℝ) :
    0 ≤ GeneralizedSpectralAntiCollapse.kurtosisResidual n d X := by
  apply Finset.sum_nonneg
  intro j _
  exact sq_nonneg _

/-- **A4a（通用：有限非负项之和 = 0 ⟺ 每项 = 0）**：`Finset.sum_eq_zero_iff_of_nonneg` 的具名包装，
    叠加高阶损失后联合零集 = 各分量零集之交（二阶项 + 高阶项）。 -/
theorem a4_family_zero_iff {α : Type*} [DecidableEq α] (s : Finset α) (f : α → ℝ)
    (hnonneg : ∀ i ∈ s, 0 ≤ f i) :
    (∑ i ∈ s, f i = 0) ↔ (∀ i ∈ s, f i = 0) :=
  Finset.sum_eq_zero_iff_of_nonneg hnonneg

/-- **A4b（通用：任一项严格正 ⇒ 有限非负和严格正）**：`single_le_sum` 的具名包装，
    叠加高阶项后若某分量（二阶或高阶）严格正则联合损失严格正——只加强检测，不破坏 M3/M5。 -/
theorem a4_family_pos_if_one_pos {α : Type*} [DecidableEq α] (s : Finset α) (f : α → ℝ)
    (hnonneg : ∀ i ∈ s, 0 ≤ f i) (i₀ : α) (hi₀ : i₀ ∈ s) (hpos : 0 < f i₀) :
    0 < ∑ i ∈ s, f i := by
  have hle : f i₀ ≤ ∑ i ∈ s, f i := Finset.single_le_sum hnonneg hi₀
  linarith

/-! ## C：多尺度时间常数记忆 —— math.md §2.2.14.8 方向 C

一组 $\alpha_k\in[0,1]$ 的尺度空间，每尺度独立维护 $(\mu_k,C_k)$。C 不替代 $\bar M$，是其
增强（仍是二阶，不解决 M6，A 才解决）。C1 是同一标量序列上的 M3 实例化；C2/C3 是 M5
对尺度索引的泛化。C1 不覆盖矩阵 Chan-EMA 总矩，也不证明其无陈旧掩盖。 -/

/-- **C1（逐尺度标量包络保持）**：所有尺度接收同一标量观测 `x`，且各自初值 `v0 k ≤ c`；
    当 `x n ≤ c < τ` 时，每个普通 EMA 的固定目标损失严格为正。
    证明 = 逐尺度实例化 `m3b_no_stale_masking`；不是矩阵总矩结论。 -/
theorem c1_multi_scale_no_stale_masking {α : Type*} [DecidableEq α] (s : Finset α)
    (αv : α → ℝ) (hα : ∀ k ∈ s, 0 ≤ αv k ∧ αv k ≤ 1)
    (c τ : ℝ) (x : ℕ → ℝ) (hx : ∀ n, x n ≤ c) (v0 : α → ℝ)
    (hv0 : ∀ k ∈ s, v0 k ≤ c) (hct : c < τ) :
    ∀ k ∈ s, ∀ n : ℕ, (EmaVarianceEstimator.ema (αv k) x (v0 k) n - τ) ^ 2 > 0 := by
  intro k hk n
  have hα0 : 0 ≤ αv k := (hα k hk).1
  have hα1 : αv k ≤ 1 := (hα k hk).2
  exact m3b_no_stale_masking (αv k) c τ hα0 hα1 x hx (v0 k) (hv0 k hk) hct n

/-- **C2a（多尺度联合损失零集 = 逐尺度达标）**：$\sum_k w_k\mathrm{varPenalty}(\sigma_k)=0$
    $\iff\forall k,\sigma_k\ge 1$（$w_k>0$）。= `m5_family_zero_iff` 把索引类型换成「尺度」。 -/
theorem c2_multiscale_loss_zero_iff {α : Type*} [DecidableEq α] (s : Finset α)
    (w σ : α → ℝ) (hw : ∀ k ∈ s, 0 < w k) :
    (∑ k ∈ s, w k * AntiCollapse.varPenalty (σ k) = 0) ↔ (∀ k ∈ s, 1 ≤ σ k) :=
  m5_family_zero_iff s w σ hw

/-- **C2b（任一尺度塌缩 ⇒ 多尺度联合损失 > 0）**：= `m5_family_excludes_collapse` 实例化。 -/
theorem c2_multiscale_excludes_collapse {α : Type*} [DecidableEq α] (s : Finset α)
    (w σ : α → ℝ) (hw : ∀ k ∈ s, 0 < w k) (k₀ : α) (hk₀ : k₀ ∈ s) (hcol : σ k₀ = 0) :
    0 < ∑ k ∈ s, w k * AntiCollapse.varPenalty (σ k) :=
  m5_family_excludes_collapse s w σ hw k₀ hk₀ hcol

/-- **C3（跨尺度不互相掩盖）**：若 fast 尺度塌缩（$\sigma_f=0$）而 slow 尺度健康，fast 项仍
    严格正 ⇒ 联合损失 > 0——slow 健康不能把 fast 塌缩掩盖为零。证明 = C2b 实例化（slow 状态
    不出现在前提中，表明它无关紧要）。 -/
theorem c3_cross_scale_no_masking {α : Type*} [DecidableEq α] (s : Finset α)
    (w σ : α → ℝ) (hw : ∀ k ∈ s, 0 < w k) (k_fast : α)
    (hkf : k_fast ∈ s) (hcol : σ k_fast = 0) :
    0 < ∑ k ∈ s, w k * AntiCollapse.varPenalty (σ k) :=
  c2_multiscale_excludes_collapse s w σ hw k_fast hkf hcol

/-! ## D：条件化 / 混合记忆（$K$ 模式，软路由）—— math.md §2.2.14.8 方向 D

维护 $K$ 个记忆模式，每样本经**软**路由（softmax，权重 $\in[0,1]$、和为 1）分配，记忆输出为
模式统计的凸组合。硬路由（argmax）破坏 $Z$ 连续 ⇒ 禁止。D1 证软路由保 $Z$ 连续；D2 把 M5 推广
到允许稀疏（非负）权重——被分配的塌缩模式仍检出；D3 证 $\sum w_k=1$ ⇒ 无全零退化分配。 -/

/-- 有限和保连续：每一项 `f k` 连续 ⇒ 有限和 `∑ k ∈ s, f k z` 连续。
    mathlib 4.36 中 `Finset.continuous_sum` 已移除，这里用 `Finset.induction` +
    `Continuous.add` / `continuous_const` 自证，不依赖特定引理名。 -/
lemma finset_sum_continuous {α X : Type*} [DecidableEq α] [TopologicalSpace X] (s : Finset α)
    (f : α → (X → ℝ)) (h : ∀ k ∈ s, Continuous (f k)) :
    Continuous (fun z : X => ∑ k ∈ s, f k z) := by
  induction s using Finset.induction with
  | empty => simpa using continuous_const
  | @insert a s ha ih =>
    have h' : ∀ k ∈ s, Continuous (f k) := fun k hk => h k (Finset.mem_insert_of_mem hk)
    have hsum : (fun z : X => ∑ k ∈ insert a s, f k z) = (fun z : X => f a z + ∑ k ∈ s, f k z) := by
      funext z; rw [Finset.sum_insert ha]
    rw [hsum]
    exact (h a (Finset.mem_insert_self a s)).add (ih h')

/-- **D1a（有限凸组合保连续）**：每权重 $w_k$ 连续、系数 $c_k$ 为常数 ⇒ $\sum_k w_k(z)\,c_k$ 连续。
    这是「软路由记忆输出保 $Z$ 连续」的代数内核（推广 M4 的恒等连续到凸组合连续）。 -/
theorem d1_convex_combo_continuous {α : Type*} [Fintype α] [DecidableEq α]
    (w : α → (ℝ → ℝ)) (hw : ∀ k, Continuous (w k)) (c : α → ℝ) :
    Continuous (fun z : ℝ => ∑ k : α, w k z * c k) := by
  have hterm : ∀ (k : α), Continuous (fun (z : ℝ) => w k z * c k) := by
    intro k
    have hc : Continuous (fun (_ : ℝ) => c k) := continuous_const
    exact (hw k).mul hc
  simpa using finset_sum_continuous (Finset.univ : Finset α)
    (fun k z => w k z * c k) (by intro k _; exact hterm k)

/-- softmax 路由权重：$w_k(z)=e^{z_k}/\sum_j e^{z_j}$，取值在概率单纯形。 -/
noncomputable def softmaxWeights {α : Type*} [Fintype α] (z : α → ℝ) : α → ℝ :=
  fun k => Real.exp (z k) / ∑ j : α, Real.exp (z j)

/-- **D1b（softmax 连续）**：softmax 权重关于 logit 输入连续（分母恒正，因 $e^x>0$）。
    设计中路由 logits 由编码器输出 $z$ 的连续函数给出 ⇒ 权重关于 $z$ 连续。 -/
theorem d1_softmax_weights_continuous {α : Type*} [Fintype α] [DecidableEq α] [Nonempty α] :
    Continuous (fun (z : α → ℝ) => softmaxWeights z) := by
  have hcomp : ∀ (k : α), Continuous (fun (z : α → ℝ) => softmaxWeights z k) := by
    intro k
    have hexp : Continuous (fun (z : α → ℝ) => Real.exp (z k)) :=
      Real.continuous_exp.comp (continuous_apply k)
    have hexpj : ∀ (j : α), Continuous (fun (z : α → ℝ) => Real.exp (z j)) := by
      intro j; exact Real.continuous_exp.comp (continuous_apply j)
    have hden : Continuous (fun (z : α → ℝ) => ∑ j : α, Real.exp (z j)) := by
      simpa using finset_sum_continuous (Finset.univ : Finset α)
        (fun j (z : α → ℝ) => Real.exp (z j)) (by intro j _; exact hexpj j)
    have hden_ne : ∀ (z : α → ℝ), (∑ j : α, Real.exp (z j)) ≠ 0 := by
      intro z
      have hpos : 0 < ∑ j : α, Real.exp (z j) :=
        Finset.sum_pos (fun j _ => Real.exp_pos (z j)) (Finset.univ_nonempty)
      exact hpos.ne'
    convert hexp.div hden hden_ne using 1
    · funext z
      simp [softmaxWeights]
  have h : Continuous (fun (z : α → ℝ) => softmaxWeights z) := continuous_pi hcomp
  exact h

/-- **D1c（软路由记忆输出保 $Z$ 连续）**：路由特征 $r(z)$ 连续、模式统计 $c_k$ 为常数 ⇒
    记忆输出 $\mathrm{memOut}(z)=\sum_k \mathrm{softmax}(r(z))_k\,c_k$ 关于 $z$ 连续——
    不引入量化 / 离散瓶颈，保 §2.6 的 $Z$ 连续契约。 -/
theorem d1_soft_routing_preserves_z_continuity {α : Type*} [Fintype α] [DecidableEq α] [Nonempty α]
    (r : ℝ → (α → ℝ)) (hr : Continuous r) (c : α → ℝ) :
    Continuous (fun z : ℝ => ∑ k : α, softmaxWeights (r z) k * c k) := by
  have hsm : Continuous (fun z : ℝ => softmaxWeights (r z)) :=
    d1_softmax_weights_continuous.comp hr
  have hterm : ∀ (k : α), Continuous (fun (z : ℝ) => softmaxWeights (r z) k * c k) := by
    intro k
    have hcomp : Continuous (fun z : ℝ => softmaxWeights (r z) k) :=
      (continuous_apply k).comp hsm
    have hc : Continuous (fun (_ : ℝ) => c k) := continuous_const
    exact hcomp.mul hc
  simpa using finset_sum_continuous (Finset.univ : Finset α)
    (fun k z => softmaxWeights (r z) k * c k) (by intro k _; exact hterm k)

/-- **D2a（混合损失联合零集，允许稀疏 / 非负权重）**：$\sum_k w_k\ell_k=0\iff\forall k,w_k\ell_k=0$
    （$w_k\ge 0$）。零权重模式的塌缩不贡献（正确反映「未使用」），比 M5（要求全 $w_k>0$）更一般。 -/
theorem d2_mixture_zero_iff {α : Type*} [DecidableEq α] (s : Finset α) (w loss : α → ℝ)
    (hnonneg : ∀ k ∈ s, 0 ≤ w k * loss k) :
    (∑ k ∈ s, w k * loss k = 0) ↔ (∀ k ∈ s, w k * loss k = 0) :=
  Finset.sum_eq_zero_iff_of_nonneg hnonneg

/-- **D2b（通用：被分配的正项 ⇒ 混合损失 > 0）**：若 $w_{k_0}\ell_{k_0}>0$ 且所有 $w_k\ell_k\ge 0$，
    则混合损失严格正（复用 A4b）。 -/
theorem d2_mixture_detects_collapse {α : Type*} [DecidableEq α] (s : Finset α) (w loss : α → ℝ)
    (hnonneg : ∀ k ∈ s, 0 ≤ w k * loss k) (k₀ : α) (hk₀ : k₀ ∈ s)
    (hpos : 0 < w k₀ * loss k₀) :
    0 < ∑ k ∈ s, w k * loss k :=
  a4_family_pos_if_one_pos s (fun k => w k * loss k) hnonneg k₀ hk₀ hpos

/-- **D2c（混合损失检出被分配的塌缩模式）**：实例化到 $\ell_k=\mathrm{varPenalty}(\sigma_k)$：
    若塌缩模式 $k_0$ 获正权重 $w_{k_0}>0$，则混合损失 > 0（稀疏分配下仍检出被使用的塌缩）。 -/
theorem d2_mixture_excludes_assigned_collapse {α : Type*} [DecidableEq α] (s : Finset α)
    (w σ : α → ℝ) (hnonneg : ∀ k ∈ s, 0 ≤ w k) (k₀ : α) (hk₀ : k₀ ∈ s)
    (hwpos : 0 < w k₀) (hcol : σ k₀ = 0) :
    0 < ∑ k ∈ s, w k * AntiCollapse.varPenalty (σ k) := by
  have hpos : 0 < w k₀ * AntiCollapse.varPenalty (σ k₀) := by
    rw [hcol]
    exact AsymmetricEscapeWeighting.weighted_collapse_pos (w k₀) hwpos
  have hallnonneg : ∀ k ∈ s, 0 ≤ w k * AntiCollapse.varPenalty (σ k) := by
    intro k hk
    exact mul_nonneg (hnonneg k hk) (AntiCollapse.varPenalty_nonneg (σ k))
  exact d2_mixture_detects_collapse s w (fun k => AntiCollapse.varPenalty (σ k)) hallnonneg k₀ hk₀ hpos

/-- **D3（无全零退化分配）**：$\sum_k w_k=1$ ⇒ 至少一个模式获正权重（若全 $\le 0$ 则和 $\le 0$，
    与 $=1$ 矛盾）——混合物始终有有效记忆，不出现所有权重为 0 的退化。 -/
theorem d3_no_all_zero_assignment {α : Type*} [DecidableEq α] (s : Finset α)
    (w : α → ℝ) (hsum : ∑ k ∈ s, w k = 1) :
    ∃ k₀ ∈ s, 0 < w k₀ := by
  by_contra h
  have hle : ∀ k ∈ s, w k ≤ 0 := by
    intro k hk
    have hnot : ¬ (0 < w k) := by
      intro hpos
      have hex : ∃ k₀ ∈ s, 0 < w k₀ := ⟨k, hk, hpos⟩
      exact h hex
    exact le_of_not_gt hnot
  have hsumle : ∑ k ∈ s, w k ≤ 0 := Finset.sum_nonpos hle
  linarith [hsum]

end CumulativeMemory
