import Mathlib
import LeanMath.AntiCollapse.SecondOrder.AntiCollapse

open BigOperators Finset

/-!
# 读出塌缩的共模（rank-1）根因：为什么换池化（mean → attn）无法逃逸

**动机**（对应 `math.md` §2.2.8.1.3，jepa_attn_ab step-300 checkpoint 实测）：
`AttentionPooling.lean` 的命题 A 证明了在**位置不相关** regime（`∀ l≠m, Cov=0`）下，
注意力池化相对 mean-pooling 最多可恢复 L×（最坏 L²×）跨样本方差。但 attn_ab 实测：
  - 图像 query 训练后 ‖q‖ 与初始化期望范数比 ≈1.009（基本没动），注意力熵 = ln L 精确均匀；
  - 训练 attn 读出 ≡ mean 读出；但从零拟合 query 的上界仅 1.83×（远非 L 或 L²）；
  - 图像 mean-pool 读出 std 0.107 ≈ token 平均位置 std 0.134 → mean-pool 几乎没稀释信号；
  - 读出跨样本成对余弦 = 0.9815 → 方向近常数，L2 归一化后 std 从 0.107 塌到 0.006。

**根因（本文件形式化）**：图像编码器的 token 跨样本变异是**共模 / 秩 1** 的——位置 l 的
样本变异可分解为「位置增益 c_l」×「样本分 y_b」（`X b l = c l * y b`）。在该 regime：
  1. 任意单纯形权重 α 下，池化值 = (Σ_l α_l c_l) · y_b，只是公共信号 y 的标量缩放
     （`pool_commonMode` / `poolVar_commonMode`）；
  2. 位置协方差 `Cov(x_{·,l}, x_{·,m}) = c_l c_m · Var(y) ≠ 0`（`posCov_commonMode`），
     故命题 A 的不相关前提被违反，L×/L²× 上界不适用（`commonMode_not_uncorrelated`）；
  3. 任意池化方差 ≤ (max_l c_l)² · Var(y)（`poolVar_le_maxgain`），与 mean 的差距仅由
     位置增益的离散程度决定——c_l 近似相等时 attn 仅 ≈ mean（解释实测 1.83×）；
  4. 若 c_l > 0 且 y_b > 0（纯幅度变异、方向固定），则 L2 归一化读出恒等于 1，
     与 α 无关（`normalized_pool_constant` / `normalizedPool_variance_zero`），
     故 mean 与 attn 给出**完全相同**的归一化读出（`mean_and_attn_normalized_equal`）——
     这就是实测「训练 attn 读出 ≡ mean 读出」的精确数学原因。

结论：读出塌缩的瓶颈不在池化算子的选择，而在编码器输出的跨样本变异是秩 1 / 共模的。
风格与 `AttentionPooling.lean` / `AntiCollapse.lean` 一致：有限 batch、纯 ℝ 代数。
-/

namespace ReadoutRankCollapse

variable {L B : ℕ}

/-- 样本 b 经权重 α 池化后的值：Σ_l α_l · x_{b,l} -/
noncomputable def pool (X : Fin B → Fin L → ℝ) (α : Fin L → ℝ) (b : Fin B) : ℝ :=
  ∑ l : Fin L, α l * X b l

/-- 池化值的跨样本方差 -/
noncomputable def poolVar (X : Fin B → Fin L → ℝ) (α : Fin L → ℝ) : ℝ :=
  AntiCollapse.variance (fun b : Fin B => pool X α b)

/-- 单纯形权重：α_l ≥ 0 且 Σ α_l = 1 -/
def isSimplex (α : Fin L → ℝ) : Prop :=
  (∀ l : Fin L, 0 ≤ α l) ∧ (∑ l : Fin L, α l = 1)

/-- 共模（位置间秩 1）：位置 l 的样本变异 = 位置增益 c_l × 样本分 y_b。 -/
def commonMode (X : Fin B → Fin L → ℝ) (c : Fin L → ℝ) (y : Fin B → ℝ) : Prop :=
  ∀ (b : Fin B) (l : Fin L), X b l = c l * y b

/-- 位置 l 的跨样本均值 -/
noncomputable def posMean (X : Fin B → Fin L → ℝ) (l : Fin L) : ℝ :=
  (∑ b : Fin B, X b l) / (B : ℝ)

/-- 位置 l,m 之间的跨样本协方差 -/
noncomputable def posCov (X : Fin B → Fin L → ℝ) (l m : Fin L) : ℝ :=
  (∑ b : Fin B, (X b l - posMean X l) * (X b m - posMean X m)) / (B : ℝ)

/-- 标量 L2 归一化（1 维）：x / |x|。 -/
noncomputable def normVal (x : ℝ) : ℝ := x / |x|

-- ===== 基础引理 =====

lemma mean_const_mul (x : Fin B → ℝ) (k : ℝ) :
    AntiCollapse.mean (fun i : Fin B => k * x i) = k * AntiCollapse.mean x := by
  simp only [AntiCollapse.mean]
  have h : (∑ i : Fin B, k * x i) = k * (∑ i : Fin B, x i) := by
    rw [Finset.mul_sum]
  rw [h]
  ring

/-- 方差对常数缩放二次齐次：Var(k·x) = k²·Var(x)。 -/
theorem variance_const_mul (x : Fin B → ℝ) (k : ℝ) :
    AntiCollapse.variance (fun i : Fin B => k * x i) = k^2 * AntiCollapse.variance x := by
  have hm : AntiCollapse.mean (fun i : Fin B => k * x i) = k * AntiCollapse.mean x :=
    mean_const_mul x k
  simp only [AntiCollapse.variance, hm]
  have hsq : (∑ i : Fin B, (k * x i - k * AntiCollapse.mean x) ^ 2)
      = k^2 * (∑ i : Fin B, (x i - AntiCollapse.mean x) ^ 2) := by
    have hsq1 : (∑ i : Fin B, (k * x i - k * AntiCollapse.mean x) ^ 2)
        = ∑ i : Fin B, k^2 * (x i - AntiCollapse.mean x) ^ 2 := by
      apply Finset.sum_congr rfl
      intro i _
      ring
    rw [hsq1, Finset.mul_sum]
  rw [hsq]
  ring

lemma variance_nonneg (x : Fin B → ℝ) : 0 ≤ AntiCollapse.variance x := by
  have h₁ : 0 ≤ ∑ i : Fin B, (x i - AntiCollapse.mean x) ^ 2 := by
    apply Finset.sum_nonneg
    intro i _
    exact sq_nonneg _
  have h₂ : AntiCollapse.variance x
      = (∑ i : Fin B, (x i - AntiCollapse.mean x) ^ 2) / (B : ℝ) := rfl
  rw [h₂]
  by_cases hB : B = 0
  · simp [hB]
  · have h₃ : (0 : ℝ) < (B : ℝ) := by exact_mod_cast (Nat.pos_of_ne_zero hB)
    exact div_nonneg h₁ (by positivity)

-- ===== 定理 1：共模下池化 = 公共信号的标量缩放 =====

/-- **定理 1**：共模下，任意权重 α 的池化值 = (Σ_l α_l c_l) · y_b，
    即池化只是对同一个样本信号 y 做标量缩放，方向与 α 无关。 -/
theorem pool_commonMode (X : Fin B → Fin L → ℝ) (c : Fin L → ℝ) (y : Fin B → ℝ)
    (hcm : commonMode X c y) (α : Fin L → ℝ) (b : Fin B) :
    pool X α b = (∑ l : Fin L, α l * c l) * y b := by
  simp only [pool]
  have h₁ : (∑ l : Fin L, α l * X b l) = ∑ l : Fin L, α l * (c l * y b) := by
    apply Finset.sum_congr rfl
    intro l _
    rw [hcm b l]
  rw [h₁]
  have h₂ : (∑ l : Fin L, α l * (c l * y b)) = (∑ l : Fin L, α l * c l) * y b := by
    have h₂₁ : (∑ l : Fin L, α l * (c l * y b)) = ∑ l : Fin L, (α l * c l) * y b := by
      apply Finset.sum_congr rfl
      intro l _
      ring
    rw [h₂₁, Finset.sum_mul]
  exact h₂

/-- **推论 1**：共模下池化方差 = (Σ_l α_l c_l)² · Var(y)。
    跨样本变异模式 y 完全不依赖 α；α 只改变标量幅度。 -/
theorem poolVar_commonMode (X : Fin B → Fin L → ℝ) (c : Fin L → ℝ) (y : Fin B → ℝ)
    (hcm : commonMode X c y) (α : Fin L → ℝ) (hB : B ≠ 0) :
    poolVar X α = (∑ l : Fin L, α l * c l)^2 * AntiCollapse.variance y := by
  have hseq : (fun b : Fin B => pool X α b) = fun b : Fin B => (∑ l : Fin L, α l * c l) * y b := by
    funext b
    exact pool_commonMode X c y hcm α b
  rw [poolVar, hseq]
  exact variance_const_mul y (∑ l : Fin L, α l * c l)

-- ===== 定理 2：共模违反命题 A 的不相关前提 =====

lemma posMean_commonMode (X : Fin B → Fin L → ℝ) (c : Fin L → ℝ) (y : Fin B → ℝ)
    (hcm : commonMode X c y) (l : Fin L) (hB : B ≠ 0) :
    posMean X l = c l * AntiCollapse.mean y := by
  have hN : (B : ℝ) ≠ 0 := by exact_mod_cast hB
  simp only [posMean, AntiCollapse.mean]
  have h : (∑ b : Fin B, X b l) = c l * (∑ b : Fin B, y b) := by
    have h₂ : (∑ b : Fin B, X b l) = ∑ b : Fin B, c l * y b := by
      apply Finset.sum_congr rfl
      intro b _
      rw [hcm b l]
    rw [h₂, Finset.mul_sum]
  rw [h]
  field_simp [hN] <;> ring

/-- **定理 2**：共模下位置协方差 = c_l · c_m · Var(y)。当 c_l,c_m ≠ 0 且 Var(y)>0 时
    协方差非零 ⇒ 命题 A（A2–A6）的「位置不相关」前提被违反，L×/L²× 上界不适用。 -/
theorem posCov_commonMode (X : Fin B → Fin L → ℝ) (c : Fin L → ℝ) (y : Fin B → ℝ)
    (hcm : commonMode X c y) (l m : Fin L) (hB : B ≠ 0) :
    posCov X l m = (c l * c m) * AntiCollapse.variance y := by
  have hN : (B : ℝ) ≠ 0 := by exact_mod_cast hB
  have hml := posMean_commonMode X c y hcm l hB
  have hmm := posMean_commonMode X c y hcm m hB
  simp only [posCov, hml, hmm]
  have hcent : ∀ b : Fin B, (X b l - c l * AntiCollapse.mean y) * (X b m - c m * AntiCollapse.mean y)
      = (c l * c m) * (y b - AntiCollapse.mean y) ^ 2 := by
    intro b
    rw [hcm b l, hcm b m]
    ring
  rw [Finset.sum_congr rfl (fun b _ => hcent b)]
  have hsum : (∑ b : Fin B, (c l * c m) * (y b - AntiCollapse.mean y) ^ 2)
      = (c l * c m) * (∑ b : Fin B, (y b - AntiCollapse.mean y) ^ 2) := by
    rw [Finset.mul_sum]
  rw [hsum]
  have hdiv : ((c l * c m) * (∑ b : Fin B, (y b - AntiCollapse.mean y) ^ 2)) / (B : ℝ)
      = (c l * c m) * ((∑ b : Fin B, (y b - AntiCollapse.mean y) ^ 2) / (B : ℝ)) := by ring
  rw [hdiv]
  rfl

/-- 共模 + 非零增益 + 非退化样本 ⟹ 位置协方差 ≠ 0 ⟹ 不相关假设为假。 -/
theorem commonMode_not_uncorrelated (X : Fin B → Fin L → ℝ) (c : Fin L → ℝ) (y : Fin B → ℝ)
    (hcm : commonMode X c y) (hB : B ≠ 0) (l m : Fin L)
    (hvar : 0 < AntiCollapse.variance y) (hcl : c l ≠ 0) (hcm2 : c m ≠ 0) :
    posCov X l m ≠ 0 := by
  rw [posCov_commonMode X c y hcm l m hB]
  exact mul_ne_zero (mul_ne_zero hcl hcm2) (ne_of_gt hvar)

-- ===== 定理 3：共模下 attn 相对 mean 的增益由位置增益离散度决定（非 L²） =====

lemma exists_max_abs (c : Fin L → ℝ) (hL : L ≠ 0) :
    ∃ l₀ : Fin L, ∀ l : Fin L, |c l| ≤ |c l₀| := by
  have hLpos : 0 < L := by omega
  let k₀ : Fin L := ⟨0, hLpos⟩
  have hne : (Finset.univ : Finset (Fin L)).Nonempty := ⟨k₀, mem_univ k₀⟩
  obtain ⟨l₀, _, hl₀⟩ := Finset.exists_max_image (Finset.univ : Finset (Fin L))
    (fun l => |c l|) hne
  exact ⟨l₀, fun l => hl₀ l (mem_univ l)⟩

/-- **定理 3**：共模下，任意单纯形 α 的池化方差 ≤ (max_l c_l)² · Var(y)。
    因此 attn 相对 mean 的增益上界是 (max|c| · L / Σc)²，由位置增益的离散程度决定——
    c_l 近似相等时 attn ≈ mean（解释图像实测 fit 上界仅 1.83×）。 -/
theorem poolVar_le_maxgain (X : Fin B → Fin L → ℝ) (c : Fin L → ℝ) (y : Fin B → ℝ)
    (hcm : commonMode X c y) (α : Fin L → ℝ) (hs : isSimplex α) (hB : B ≠ 0) (hL : L ≠ 0) :
    ∃ l₀ : Fin L, poolVar X α ≤ (c l₀)^2 * AntiCollapse.variance y := by
  obtain ⟨l₀, hl₀⟩ := exists_max_abs c hL
  refine ⟨l₀, ?_⟩
  rw [poolVar_commonMode X c y hcm α hB]
  have hsq : (∑ l : Fin L, α l * c l)^2 ≤ (c l₀)^2 := by
    have habs : |∑ l : Fin L, α l * c l| ≤ ∑ l : Fin L, |α l * c l| :=
      Finset.abs_sum_le_sum_abs (fun l => α l * c l) (Finset.univ : Finset (Fin L))
    have habs2 : ∀ l : Fin L, |α l * c l| = α l * |c l| := by
      intro l
      have hα : 0 ≤ α l := hs.1 l
      rw [abs_mul, abs_of_nonneg hα]
    have h₃ : (∑ l : Fin L, |α l * c l|) = ∑ l : Fin L, α l * |c l| := by
      apply Finset.sum_congr rfl
      intro l _
      exact habs2 l
    rw [h₃] at habs
    have h₄ : (∑ l : Fin L, α l * |c l|) ≤ ∑ l : Fin L, α l * |c l₀| := by
      apply Finset.sum_le_sum
      intro l _
      have h₅ : |c l| ≤ |c l₀| := hl₀ l
      have h₆ : 0 ≤ α l := hs.1 l
      nlinarith
    have h₅ : (∑ l : Fin L, α l * |c l₀|) = |c l₀| * (∑ l : Fin L, α l) := by
      rw [← Finset.sum_mul]
      ring
    rw [h₅, hs.2] at h₄
    have h₆ : |∑ l : Fin L, α l * c l| ≤ |c l₀| := by linarith
    exact sq_le_sq.mpr h₆
  have hvy : 0 ≤ AntiCollapse.variance y := variance_nonneg y
  nlinarith

-- ===== 定理 4：纯幅度共模下，L2 归一化读出与 α 无关 → 换池化不可能逃逸 =====

lemma mean_is_simplex (hL : L ≠ 0) : isSimplex (fun _ : Fin L => (1 : ℝ) / (L : ℝ)) := by
  constructor
  · intro l
    positivity
  · have h : (∑ l : Fin L, ((1 : ℝ) / (L : ℝ))) = (L : ℝ) * ((1 : ℝ) / (L : ℝ)) := by
      simp [Finset.sum_const, Finset.card_fin]
    rw [h]
    field_simp [hL]

lemma normVal_of_pos {x : ℝ} (h : 0 < x) : normVal x = 1 := by
  have ha : |x| = x := abs_of_pos h
  have hx : x ≠ 0 := ne_of_gt h
  simp only [normVal, ha]
  field_simp [hx]

lemma simplex_has_pos_weight (α : Fin L → ℝ) (hs : isSimplex α) (hL : L ≠ 0) :
    ∃ l₁ : Fin L, 0 < α l₁ := by
  by_contra h
  push_neg at h
  have h_all_zero : ∀ l : Fin L, α l = 0 := by
    intro l
    have hle : α l ≤ 0 := h l
    have hge : 0 ≤ α l := hs.1 l
    linarith
  have hsum0 : (∑ l : Fin L, α l) = 0 := by
    rw [Finset.sum_congr rfl (fun l _ => h_all_zero l)]
    simp
  have hsum1 := hs.2
  rw [hsum0] at hsum1
  norm_num at hsum1

/-- **定理 4**：若位置增益 c_l > 0、样本分 y_b > 0（纯幅度变异、方向固定），
    则任意单纯形 α 的归一化池化值恒为 1，与 α 完全无关。 -/
theorem normalized_pool_constant (X : Fin B → Fin L → ℝ) (c : Fin L → ℝ) (y : Fin B → ℝ)
    (hcm : commonMode X c y) (α : Fin L → ℝ) (hs : isSimplex α)
    (hc : ∀ l : Fin L, 0 < c l) (hy : ∀ b : Fin B, 0 < y b) (hL : L ≠ 0) :
    ∀ b : Fin B, normVal (pool X α b) = 1 := by
  have hsum_pos : 0 < ∑ l : Fin L, α l * c l := by
    rcases simplex_has_pos_weight α hs hL with ⟨l₁, hαl₁⟩
    have hterm : 0 < α l₁ * c l₁ := mul_pos hαl₁ (hc l₁)
    have hrest : 0 ≤ ∑ l : Fin L, α l * c l := by
      apply Finset.sum_nonneg
      intro l _
      exact mul_nonneg (hs.1 l) (le_of_lt (hc l))
    have hle : α l₁ * c l₁ ≤ ∑ l : Fin L, α l * c l := by
      exact Finset.single_le_sum (fun l _ => mul_nonneg (hs.1 l) (le_of_lt (hc l))) (mem_univ l₁)
    exact lt_of_lt_of_le hterm hle
  intro b
  have hp : 0 < pool X α b := by
    rw [pool_commonMode X c y hcm α b]
    exact mul_pos hsum_pos (hy b)
  exact normVal_of_pos hp

/-- 推论：定理 4 条件下，归一化池化值的跨样本方差 = 0（读出完全塌缩），且与 α 无关。 -/
theorem normalizedPool_variance_zero (X : Fin B → Fin L → ℝ) (c : Fin L → ℝ) (y : Fin B → ℝ)
    (hcm : commonMode X c y) (α : Fin L → ℝ) (hs : isSimplex α)
    (hc : ∀ l : Fin L, 0 < c l) (hy : ∀ b : Fin B, 0 < y b) (hL : L ≠ 0) (hB : B ≠ 0) :
    AntiCollapse.variance (fun b : Fin B => normVal (pool X α b)) = 0 := by
  have hconst : (fun b : Fin B => normVal (pool X α b)) = fun _ : Fin B => (1 : ℝ) := by
    funext b
    exact normalized_pool_constant X c y hcm α hs hc hy hL b
  rw [hconst]
  have hmean : AntiCollapse.mean (fun _ : Fin B => (1 : ℝ)) = 1 := by
    have hN : (B : ℝ) ≠ 0 := by exact_mod_cast hB
    simp only [AntiCollapse.mean, Finset.sum_const, Finset.card_fin]
    have hsmul : (B • (1 : ℝ)) = (B : ℝ) := by simp
    rw [hsmul]
    field_simp [hN]
  simp only [AntiCollapse.variance, hmean]
  have h : (∑ b : Fin B, ((1 : ℝ) - 1) ^ 2) = 0 := by
    simp
  rw [h]
  simp

/-- **定理 5（核心结论）**：在纯幅度共模（c_l>0, y_b>0）下，mean-pool 与任意注意力池化 α
    产生**完全相同**的归一化读出。故把读出从 mean-pool 换成 attn-pool 不可能改变归一化
    读出，也就不可能修复读出塌缩——实测「训练 attn 读出 ≡ mean 读出」是这一命题的实例。 -/
theorem mean_and_attn_normalized_equal (X : Fin B → Fin L → ℝ) (c : Fin L → ℝ) (y : Fin B → ℝ)
    (hcm : commonMode X c y) (α : Fin L → ℝ) (hs : isSimplex α)
    (hc : ∀ l : Fin L, 0 < c l) (hy : ∀ b : Fin B, 0 < y b) (hL : L ≠ 0) :
    (fun b : Fin B => normVal (pool X α b))
      = (fun b : Fin B => normVal (pool X (fun _ : Fin L => (1 : ℝ) / (L : ℝ)) b)) := by
  have hsmean := mean_is_simplex hL
  funext b
  rw [normalized_pool_constant X c y hcm α hs hc hy hL b,
      normalized_pool_constant X c y hcm (fun _ => (1 : ℝ) / (L : ℝ)) hsmean hc hy hL b]

end ReadoutRankCollapse
