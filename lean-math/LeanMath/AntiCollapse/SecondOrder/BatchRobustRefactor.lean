import Mathlib
import LeanMath.AntiCollapse.SecondOrder.AntiCollapse
import LeanMath.AntiCollapse.SecondOrder.CumulativeMemory
import LeanMath.AntiCollapse.SecondOrder.EmaVarianceEstimator
import LeanMath.AntiCollapse.SecondOrder.Uniformity

open BigOperators Finset Filter
open scoped Topology

/-! # 小 batch 鲁棒重构的形式化门禁（math.md §2.2.14.16）

本次代码重构针对「小 batch 下反塌缩统计量退化」，四处改动对应数学命题：

  (A) **psi_var 接入 M̄**（新增私有 space "psi"）：等价性 / 梯度局部性 / 标量 M3 实例 /
      塌缩排除——分别由 M1 / M2 / M3b / M5 保证。本文件给出实例化引理，使门禁可逐行追溯。
  (B) **DINO centering 改为「窗口池化均值 → 跨 step EMA」**：centering EMA 的平稳偏差
      闭式、渐近无偏、偏差几何衰减、稳态方差降低的代数核，以及信号期望保持（塌缩不动点
      不变）。**本节唯一新增内容**。
  (C) **readout_unif 接入跨 microbatch 缓冲**（_ac_buf_readout）：缓冲是当前集的超集，
      非塌缩可检测性在超集嵌入下单调保持（Uniformity）。
  (D) 默认 readout_pool=attn / 默认 grad_accum≥4 / 非零 mbar_ema_fast·slow_alpha——
      均激活已验证机制（AttentionPooling 命题 A、M̄ M1/M2、DualTimeScale），不新增命题。

全文件纯 ℝ 代数与拓扑极限，无 sorry、无新增公理。 -/

namespace BatchRobustRefactor

/-! ## A. psi_var 接入 M̄：等价性 / 梯度局部性 / 标量 M3 实例 / 塌缩排除（引用 M1/M2/M3b/M5） -/

/-- **A1（M1 实例化）**：psi 空间的 M̄ Chan 合并矩精确还原「历史 ∪ 当前 microbatch」的
    中心化 Gram 对角元，故 `var_from_moments`（逐维 `relu(1 − √(C_jj/n))`）在合并矩上 ≡
    `variance_loss` 在并集上直接计算。psi 与 token / align / h / pooled 走**同一**合并公式
    （M1c `m1_batch_welford` / M1d `m1_matrix_gram`），不是新估计量，不引入语义量化瓶颈，
    Z 保持连续（矩是统计量、不参与梯度图的变量替换）。 -/
theorem a1_psi_mbar_recovers_union_gram {n d : ℕ} (x : Fin n → (Fin d → ℝ))
    (s₁ s₂ : Finset (Fin n))
    (h_disj : Disjoint s₁ s₂) (h_union : s₁ ∪ s₂ = (Finset.univ : Finset (Fin n)))
    (h₁ne : s₁.Nonempty) (h₂ne : s₂.Nonempty) :
    ∀ (p q : Fin d),
      CumulativeMemory.gramOn (Finset.univ : Finset (Fin n)) x p q
      = CumulativeMemory.gramOn s₁ x p q + CumulativeMemory.gramOn s₂ x p q
        + (((s₁.card : ℝ) * (s₂.card : ℝ)) / (n : ℝ))
          * (CumulativeMemory.meanVecOn s₁ x p - CumulativeMemory.meanVecOn s₂ x p)
          * (CumulativeMemory.meanVecOn s₁ x q - CumulativeMemory.meanVecOn s₂ x q) :=
  CumulativeMemory.m1_matrix_gram x s₁ s₂ h_disj h_union h₁ne h₂ne

/-- **A2（M2 实例化）**：psi_var 的逃逸梯度只回传当前 microbatch，历史矩是 detach 常数——
    不产生陈旧梯度回传，不破坏反传图局部性。引用 `m2_grad_wrt_mB2`（固定目标 τ = 1）。 -/
theorem a2_psi_var_grad_local (nA mA mA2 nB mB mB2 : ℝ) (hN : nA + nB ≠ 0) :
    HasDerivAt (fun y : ℝ => CumulativeMemory.loss_var 1 nA mA mA2 nB mB y)
      (2 * (CumulativeMemory.pooled_var nA mA mA2 nB mB mB2 - 1) / (nA + nB)) mB2 :=
  CumulativeMemory.m2_grad_wrt_mB2 1 nA mA mA2 nB mB mB2 hN

/-- **A3（仅 M3b 的标量实例化）**：这里的 `x` 是同一标量观测序列，`ema` 是普通标量 EMA。
    若 `x n ≤ c`、`v0 ≤ c` 且 `c < τ`，每步固定目标损失严格为正。
    这不是 psi 矩阵 Chan-EMA 总协方差/平均标准差的定理；矩阵均值差交叉项不在此命题内。 -/
theorem a3_psi_ema_no_stale_masking (α c τ : ℝ) (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (x : ℕ → ℝ) (hx : ∀ n, x n ≤ c) (v0 : ℝ) (hv0 : v0 ≤ c) (hct : c < τ) :
    ∀ n, (EmaVarianceEstimator.ema α x v0 n - τ) ^ 2 > 0 :=
  CumulativeMemory.m3b_no_stale_masking α c τ hα0 hα1 x hx v0 hv0 hct

/-- **A4（M5 实例化：塌缩排除保持）**：把 psi 作为第 5 个私有（per-modality / per-space）
    逃逸项加入后，M5 的塌缩排除保证不变——任一模态/空间塌缩（σ = 0）⇒ 联合逃逸损失 > 0，
    正权重门控 `λ > 0` 只改逃逸幅度、不改零点结构与方向（`m5_family_excludes_collapse`）。
    与 §2.2.14.15（SharedMemoryMasking）的否定结论不冲突：psi 是**私有**矩，不是共享矩。 -/
theorem a4_psi_additive_preserves_collapse_exclusion {α : Type*} [DecidableEq α]
    (s : Finset α) (lam σ : α → ℝ) (hlam : ∀ m ∈ s, 0 < lam m)
    (m₀ : α) (hm₀ : m₀ ∈ s) (hcol : σ m₀ = 0) :
    0 < ∑ m ∈ s, lam m * AntiCollapse.varPenalty (σ m) :=
  CumulativeMemory.m5_family_excludes_collapse s lam σ hlam m₀ hm₀ hcol

/-! ## B. DINO centering：窗口池化均值 → 跨 step EMA（新增命题）

设 `mu t` 为第 `t` 个 optimizer step 的教师投影均值（在 B_eff = grad_accum·B 上池化），
centering 递推 `c_{t+1} = m·c_t + (1-m)·mu t`，`m ∈ [0,1)` 为动量（`m = 0` 退化为瞬时
centering）。`center_ema` 与 `EmaVarianceEstimator.ema` 互补（令 `α = 1 - m`）。 -/

/-- centering EMA 递推。`center_ema m mu c0 (n+1) = m * c_n + (1-m) * mu n`。 -/
def center_ema (m : ℝ) (mu : ℕ → ℝ) (c0 : ℝ) : ℕ → ℝ
  | 0 => c0
  | n + 1 => m * center_ema m mu c0 n + (1 - m) * mu n

/-- **B1**：`center_ema m` ≡ `EmaVarianceEstimator.ema (1-m)`（互补参数化）。故 EMA 估计量
    的全部既有性质（闭式、权重归一、初值消失、方差衰减）自动迁移到 centering。 -/
theorem b1_eq_ema (m : ℝ) (mu : ℕ → ℝ) (c0 : ℝ) :
    ∀ n, center_ema m mu c0 n = EmaVarianceEstimator.ema (1 - m) mu c0 n := by
  intro n
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [center_ema, EmaVarianceEstimator.ema]
    rw [ih]
    <;> ring

/-- **B2（平稳偏差闭式）**：若每步 batch 均值恒为 `μ̄`（平稳），则 centering 偏差按 `m^n`
    几何衰减：`c_n − μ̄ = m^n · (c0 − μ̄)`。纯 ℝ 代数（归纳 + ring），无极限公理。 -/
theorem b2_stationary_bias (m mubar c0 : ℝ) (n : ℕ) :
    center_ema m (fun (_ : ℕ) => mubar) c0 n - mubar
    = m ^ n * (c0 - mubar) := by
  induction n with
  | zero => simp [center_ema]
  | succ n ih =>
    set c : ℕ → ℝ := center_ema m (fun (_ : ℕ) => mubar) c0 with hc
    have h : c (n + 1) = m * c n + (1 - m) * mubar := by
      rw [hc, center_ema]
    have ihn : c n - mubar = m ^ n * (c0 - mubar) := by simpa [hc] using ih
    calc
      c (n + 1) - mubar
        = m * c n + (1 - m) * mubar - mubar := by rw [h]
      _ = m * (c n - mubar) := by ring
      _ = m * (m ^ n * (c0 - mubar)) := by rw [ihn]
      _ = m ^ (n + 1) * (c0 - mubar) := by ring

/-- **B3（渐近无偏）**：`m ∈ [0,1)` 时 centering `c_n → μ̄`（忘记初值）。引用
    `EmaVarianceEstimator.init_term_tendsto_zero`（`|1−α| < 1`，取 `α = 1−m` ⇒ `|m| < 1`）。
    ⇒ 用「真值 `μ̄` centering」与「EMA centering」的期望偏差 → 0。 -/
theorem b3_asymptotically_unbiased (m mubar c0 : ℝ) (hm : 0 ≤ m) (hm1 : m < 1) :
    Filter.Tendsto (fun n : ℕ => center_ema m (fun (_ : ℕ) => mubar) c0 n)
      Filter.atTop (𝓝 mubar) := by
  set α : ℝ := 1 - m with hα
  have h_abs : |1 - α| < 1 := by
    have h1 : 1 - α = m := by simp [hα]
    have ham : |m| = m := abs_of_nonneg hm
    rw [h1, ham]
    exact hm1
  have h0 : Filter.Tendsto (fun n : ℕ => (1 - α) ^ n * (c0 - mubar))
      Filter.atTop (𝓝 0) :=
    EmaVarianceEstimator.init_term_tendsto_zero α (c0 - mubar) h_abs
  have h_form : ∀ n, center_ema m (fun (_ : ℕ) => mubar) c0 n
      = mubar + (1 - α) ^ n * (c0 - mubar) := by
    intro n
    have hb := b2_stationary_bias m mubar c0 n
    have h2 : (1 - α) ^ n = m ^ n := by
      have h3 : 1 - α = m := by simp [hα]
      rw [h3]
    have h_step : center_ema m (fun (_ : ℕ) => mubar) c0 n
        = mubar + m ^ n * (c0 - mubar) := by linarith
    rw [h_step, h2]
  have h_goal : Filter.Tendsto (fun n : ℕ => mubar + (1 - α) ^ n * (c0 - mubar))
      Filter.atTop (𝓝 mubar) := by
    simpa [add_zero] using h0.const_add mubar
  have h_congr : ∀ n, (mubar + (1 - α) ^ n * (c0 - mubar))
      = center_ema m (fun (_ : ℕ) => mubar) c0 n :=
    fun n => (h_form n).symm
  exact Filter.Tendsto.congr h_congr h_goal

/-- **B4（偏差绝对值单调几何衰减）**：`|c_n − μ̄| = |m|^n · |c0 − μ̄|`，故 `|m| < 1` 时偏差
    单调趋于 0。这是「信号期望保持」的形式化内核：DINO 教师目标依赖 `E[t_c − c_t]`，平稳下
    `E[c_t] = μ̄ + m^t(c0−μ̄) → μ̄`，故 `E[t_c − c_t] → E[t_c] − μ̄`——与「用真值 centering」
    的期望结构**相同**。centering EMA 只降低估计噪声、不改变目标期望 ⇒ DINO 的塌缩不动点
    （依赖 `E[偏差] = 0` 跨类）不变。期望论证在 math.md §2.2.14.16.2，此处形式化偏差本身。 -/
theorem b4_bias_abs_decays (m mubar c0 : ℝ) (n : ℕ) :
    |center_ema m (fun (_ : ℕ) => mubar) c0 n - mubar|
    = |m| ^ n * |c0 - mubar| := by
  rw [b2_stationary_bias m mubar c0 n, abs_mul, abs_pow]

/-- **B5（稳态方差降低的代数核）**：引用 `EmaVarianceEstimator.weight_sq_sum_tendsto`
    （取 `α = 1−m`）：权重平方和 `Σ_{k<n} ((1−α)^2)^k → 1/(1−m²) = 1/((1−m)(1+m))`。结合
    独立观测方差可加性（与 EmaVarianceEstimator §9.3 同一引用模式，mathlib
    `ProbabilityTheory`），得稳态 `Var(c_t) → (1−m)/(1+m) · Var(μ)`。对 `m ∈ (0,1)`，
    `(1−m)/(1+m) < 1`——centering EMA 把估计方差降到 `(1−m)/(1+m)` 倍，小 batch 噪声被压。
    这里形式化纯代数核（收敛）；概率步与既有命题同口径、不新增公理。 -/
theorem b5_weight_sq_sum_converges (m : ℝ) (hm : 0 ≤ m) (hm1 : m < 1) :
    Filter.Tendsto (fun n : ℕ => ∑ k ∈ Finset.range n, ((1 - (1 - m)) ^ 2) ^ k)
      Filter.atTop (𝓝 (1 / (1 - (1 - (1 - m)) ^ 2))) := by
  set α : ℝ := 1 - m with hα
  have h_abs : |1 - α| < 1 := by
    have h1 : 1 - α = m := by simp [hα]
    have ham : |m| = m := abs_of_nonneg hm
    rw [h1, ham]
    exact hm1
  simpa [hα] using EmaVarianceEstimator.weight_sq_sum_tendsto α h_abs

/-! ## C. readout_unif 接入跨 microbatch 缓冲：逃逸可检测性单调保持（引用 Uniformity） -/

/-- **C1**：缓冲上的均匀性损失在「存在一对不同值」时严格 < 0（逃逸），在「全同」时 = 0
    （塌缩）——直接引用 `Uniformity.unifLoss_nonconstant_neg`。readout 缓冲把历史 readout
    （detach）与当前 microbatch 拼接，使均匀性在 B_eff 上估计（与 align_unif 的 `_ac_buf`
    同语义）。 -/
theorem c1_buffer_uniformity_escape {n : ℕ} (hn : n ≠ 0) (w : Fin n → ℝ)
    (hne : ∃ i j : Fin n, w i ≠ w j) (t : ℝ) (ht : 0 < t) :
    Uniformity.unifLoss w t < 0 :=
  Uniformity.unifLoss_nonconstant_neg w hne ht

/-- **C2（超集嵌入保持非恒定）**：若当前 batch `z` 非恒定，缓冲 `w`（在包含 `z` 的域上经单射
    `inj` 与 `z` 一致）也非恒定。即**拼接历史不可能把一个非塌缩的当前 batch 误判为塌缩**
    （不会掩盖逃逸信号）；反过来若缓冲全同（历史与当前都塌缩），则由 A4/M5 的方差项兜底。
    形式化「非恒定在单射下逆向保持」。 -/
theorem c2_superset_preserves_nonconst {α β : Type*}
    (z : α → ℝ) (w : β → ℝ) (inj : α → β) (hinj : Function.Injective inj)
    (hag : ∀ a : α, w (inj a) = z a) (hne : ∃ a₁ a₂ : α, z a₁ ≠ z a₂) :
    ∃ b₁ b₂ : β, w b₁ ≠ w b₂ := by
  rcases hne with ⟨a₁, a₂, hne⟩
  refine ⟨inj a₁, inj a₂, ?_⟩
  have h₁ : w (inj a₁) = z a₁ := hag a₁
  have h₂ : w (inj a₂) = z a₂ := hag a₂
  rw [h₁, h₂]
  exact hne

end BatchRobustRefactor
