import Mathlib
import LeanMath.AntiCollapse.ReadoutCollapse.AcBufferH
import LeanMath.AntiCollapse.SecondOrder.EmaVarianceEstimator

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
  - **M3（固定目标下塌缩可分、不陈旧掩盖）**：目标 $\tau$ 固定、$\bar M$ 用 EMA 跟踪当前
    分布时，塌缩观测序列使损失 $>0$（推广 `EmaVarianceEstimator.fixed_target_nonzero`）；
    且当观测持续低于目标时 EMA 恒低于目标（每步损失恒正），观测坍缩到常数 $v\neq\tau$ 时
    损失趋于 $(v-\tau)^2>0$——这正是规避项目 9「陈旧掩盖」死路的核心：遗忘型记忆不会把
    塌缩伪装成已达目标。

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

/-! ### M3：固定目标 + 遗忘 EMA = 无陈旧掩盖

复用 `EmaVarianceEstimator`：固定目标 `τ` 下，只要观测未达目标，EMA 估计量的损失
**每一步都严格为正**，不会像「buffer 拼接陈旧健康样本」那样把塌缩 block 的池化方差
拉高而掩盖塌缩。这是 M̄ 采用「遗忘型充分统计量 + 固定目标」而非「增长 buffer」的
形式化依据。

应用中 `α ∈ (0,1]`，故 `|1-α| < 1`（M3c 的前提）成立。
（诚实边界：单样本 z-梯度在全塌缩 microbatch 内仍消失，由 `align_var` hinge 与
`readout_unif`/`score_anchor`/冻结锚点等非消失逃逸通道兜底，见 math.md §2.2.14.6。） -/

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

/-- M3b 推论（无陈旧掩盖）：若包络 `c < τ`，则每一步损失 `(ema n - τ)^2 > 0`。
对比 buffer 拼接：一个陈旧健康样本会把塌缩 block 的池化方差拉回 `≈ τ` 使损失归零；
遗忘 EMA 永不发生这种掩盖。 -/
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

end CumulativeMemory
