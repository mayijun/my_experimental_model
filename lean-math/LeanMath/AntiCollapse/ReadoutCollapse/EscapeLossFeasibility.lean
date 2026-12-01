import Mathlib
import LeanMath.AntiCollapse.SecondOrder.AntiCollapse
import LeanMath.AntiCollapse.ReadoutCollapse.ReadoutRankCollapse

open BigOperators Finset

/-!
# 两个修复方案的可行性形式化（math.md §2.2.8.1.4）

`ReadoutRankCollapse.lean`（命题 C）证明了读出塌缩的根因是编码器输出的跨样本变异为
**共模 / 秩 1**：(1) 池化 = 公共信号 y 的标量缩放（方向与 α 无关）；(2) L2 归一化把仅剩
的幅度变异也抹平 → 归一化读出跨样本方差 = 0。于是换池化（mean→attn）不可能逃逸。

本文件形式化**两个修复方案**在数学上是可行的——即在共模吸引子处能产生**非零、非退化**的
逃逸梯度，并保持 $Z$ 连续（§2.6，不引入语义量化瓶颈）：

  **修复 1（首选，低风险）**：把逃逸方差/协方差损失从归一化后的 readout 前移到归一化前
    的 pooled。证明：共模下 `Var(pooled) = s²·Var(y) > 0`（逃逸信号存活），但
    `Var(normalize(pooled)) = 0`（逃逸信号死亡）——故前移是恢复逃逸梯度的必要操作。
    仅恢复幅度信号，不恢复方向秩（须配合修复 2）。

  **修复 2（治本，直接打根因）**：对编码器输出的居中 token 施加样本有效秩正则（IPR）：
    $G = \tfrac1B Z_c Z_c^\top$，$\mathrm{IPR} = \mathrm{tr}(G^2)/\mathrm{tr}(G)^2 = \sum_i p_i^2$
    （$p_i = \lambda_i/\mathrm{tr}\,G$ 为归一化谱）。证明：
    (a) 对谱 $p_i\ge 0,\ \sum p_i=1$，$\mathrm{IPR}=1 \iff$ 至多一个 $p_i$ 非零 $\iff$ 秩 $\le 1$；
    (b) 共模居中 token $\Rightarrow G = $ 外积（秩 1）$\Rightarrow \mathrm{IPR}=1$（损失取全局最大）。
    故最小化 IPR 严格把编码器推离共模吸引子——直接打破命题 C 定理 3 的「$c_l$ 均匀」根因。
    IPR 是 $Z$ 的光滑有理函数（一次 $B\times B$ Gram + 两个迹），保 $Z$ 连续；GPU $O(B^2\!Nd)$，$B$ 小。

风格与 `ReadoutRankCollapse.lean` / `AntiCollapse.lean` 一致：有限 batch、纯 $\mathbb R$ 代数。
-/

namespace EscapeLossFeasibility

-- ============================================================
-- 修复 1：逃逸损失前移到归一化前（pooled，readout 归一化之前）
-- ============================================================

/-- 共模下，若 `Var(y) > 0` 且池化标量 `s = Σα_l c_l ≠ 0`，则池化方差严格为正。
    即**归一化前**的 pooled 表征携带非零跨样本变异 ⇒ 方差/协方差逃逸损失有活信号。 -/
theorem poolVar_pos_of_commonMode {L B : ℕ} (X : Fin B → Fin L → ℝ) (c : Fin L → ℝ) (y : Fin B → ℝ)
    (hcm : ReadoutRankCollapse.commonMode X c y) (α : Fin L → ℝ) (hB : B ≠ 0)
    (hvar : 0 < AntiCollapse.variance y) (hs : (∑ l : Fin L, α l * c l) ≠ 0) :
    0 < ReadoutRankCollapse.poolVar X α := by
  rw [ReadoutRankCollapse.poolVar_commonMode X c y hcm α hB]
  have hsq : 0 < (∑ l : Fin L, α l * c l) ^ 2 := sq_pos_of_ne_zero hs
  exact mul_pos hsq hvar

/-- 方差为 0 ⟺ 标准差为 0（标准差是方差的算术平方根，方差非负）。 -/
theorem variance_zero_iff_std_zero {n : ℕ} (x : Fin n → ℝ) :
    AntiCollapse.variance x = 0 ↔ AntiCollapse.std x = 0 := by
  have hn : 0 ≤ AntiCollapse.variance x := ReadoutRankCollapse.variance_nonneg x
  constructor
  · intro h
    rw [AntiCollapse.std, h]
    exact Real.sqrt_zero
  · intro h
    have h0 : Real.sqrt (AntiCollapse.variance x) = 0 := by simpa [AntiCollapse.std] using h
    have hsq : (Real.sqrt (AntiCollapse.variance x)) ^ 2 = AntiCollapse.variance x := Real.sq_sqrt hn
    rw [h0] at hsq
    linarith

/-- **修复 1 可行性（核心）**：共模 + `Var(y) > 0` + `s ≠ 0` ⟹ 归一化前 pooled 方差 > 0
    （逃逸信号存活）；纯幅度共模（`c_l > 0, y_b > 0`）⟹ 归一化后 readout 方差 = 0
    （逃逸信号死亡）。故把逃逸损失从 readout 前移到 pooled 是恢复逃逸梯度的必要操作。 -/
theorem escape_loss_pre_norm_feasible {L B : ℕ} (X : Fin B → Fin L → ℝ) (c : Fin L → ℝ)
    (y : Fin B → ℝ) (α : Fin L → ℝ) (hcm : ReadoutRankCollapse.commonMode X c y) (hB : B ≠ 0)
    (hL : L ≠ 0) (hsimp : ReadoutRankCollapse.isSimplex α)
    (hvar : 0 < AntiCollapse.variance y) (hs : (∑ l : Fin L, α l * c l) ≠ 0)
    (hc : ∀ l : Fin L, 0 < c l) (hy : ∀ b : Fin B, 0 < y b) :
    (0 < ReadoutRankCollapse.poolVar X α) ∧
    (AntiCollapse.variance (fun b : Fin B => ReadoutRankCollapse.normVal
       (ReadoutRankCollapse.pool X α b)) = 0) := by
  exact ⟨poolVar_pos_of_commonMode X c y hcm α hB hvar hs,
         ReadoutRankCollapse.normalizedPool_variance_zero X c y hcm α hsimp hc hy hL hB⟩

/-- 推论：归一化后 readout 方差 = 0 时，VICReg 方差逃逸惩罚 `varPenalty(σ)` 钉在塌缩值 1
    （σ=0 处）——损失饱和、不携带区分样本的方向信息（逃逸通道死亡）。
    对照：归一化前 pooled 方差 > 0 ⟹ σ > 0 ⟹ 惩罚 < 1 且有非零梯度（逃逸通道存活）。 -/
theorem post_norm_escape_penalty_degenerate {L B : ℕ} (X : Fin B → Fin L → ℝ) (c : Fin L → ℝ)
    (y : Fin B → ℝ) (α : Fin L → ℝ) (hcm : ReadoutRankCollapse.commonMode X c y) (hB : B ≠ 0)
    (hL : L ≠ 0) (hsimp : ReadoutRankCollapse.isSimplex α)
    (hc : ∀ l : Fin L, 0 < c l) (hy : ∀ b : Fin B, 0 < y b) :
    AntiCollapse.varPenalty (AntiCollapse.std (fun b : Fin B => ReadoutRankCollapse.normVal
      (ReadoutRankCollapse.pool X α b))) = 1 := by
  have hz : AntiCollapse.variance (fun b : Fin B => ReadoutRankCollapse.normVal
      (ReadoutRankCollapse.pool X α b)) = 0 :=
    ReadoutRankCollapse.normalizedPool_variance_zero X c y hcm α hsimp hc hy hL hB
  have hstd : AntiCollapse.std (fun b : Fin B => ReadoutRankCollapse.normVal
      (ReadoutRankCollapse.pool X α b)) = 0 :=
    (variance_zero_iff_std_zero _).mp hz
  rw [hstd]
  exact AntiCollapse.varPenalty_collapse

-- ============================================================
-- 修复 2：token 级有效秩正则（IPR）显式打破共模吸引子
-- ============================================================

/-- **谱多重集引理**：设 $p_i \ge 0$ 且 $\sum_i p_i = 1$（归一化谱），则
    $\sum_i p_i^2 = 1 \iff \forall i,\ p_i \in \{0, 1\}$，即至多一个 $p_i = 1$（其余为 0）。
    对 PSD Gram 的谱 $\lambda_i$，这正是 $\mathrm{IPR}=1 \iff \mathrm{rank}(G) \le 1$。 -/
theorem ipr_one_iff_at_most_one_nonzero {n : ℕ} (p : Fin n → ℝ)
    (hnonneg : ∀ i : Fin n, 0 ≤ p i) (hsum : ∑ i : Fin n, p i = 1) :
    (∑ i : Fin n, p i ^ 2 = 1) ↔ (∀ i : Fin n, p i = 0 ∨ p i = 1) := by
  have hle_one : ∀ i : Fin n, p i ≤ 1 := by
    intro i
    have hpi_le_sum : p i ≤ ∑ j : Fin n, p j :=
      Finset.single_le_sum (fun j _ => hnonneg j) (Finset.mem_univ i)
    rw [hsum] at hpi_le_sum
    exact hpi_le_sum
  have hsq_le : ∀ i : Fin n, p i ^ 2 ≤ p i := by
    intro i
    have h0 : 0 ≤ p i := hnonneg i
    have h1 : p i ≤ 1 := hle_one i
    nlinarith
  constructor
  · intro hsq1
    have hdiff : ∑ i : Fin n, (p i - p i ^ 2) = 0 := by
      rw [Finset.sum_sub_distrib, hsq1, hsum]
      <;> norm_num
    have hnndiff : ∀ i ∈ (Finset.univ : Finset (Fin n)), 0 ≤ p i - p i ^ 2 := by
      intro i _; have := hsq_le i; linarith
    have hall : ∀ i ∈ (Finset.univ : Finset (Fin n)), p i - p i ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg hnndiff).mp hdiff
    intro i
    have hi : p i - p i ^ 2 = 0 := hall i (Finset.mem_univ i)
    have hpeq : p i ^ 2 = p i := by linarith
    have hmul : p i * (p i - 1) = 0 := by linarith
    exact (mul_eq_zero.mp hmul).elim (fun h => Or.inl h) (fun h => Or.inr (by linarith))
  · intro h01
    have hsq_eq : ∀ i : Fin n, p i ^ 2 = p i := by
      intro i
      rcases h01 i with (h0 | h1)
      · rw [h0]; norm_num
      · rw [h1]; ring
    have hsum_sq : (∑ i : Fin n, p i ^ 2) = ∑ i : Fin n, p i := by
      apply Finset.sum_congr rfl
      intro i _; exact hsq_eq i
    rw [hsum_sq, hsum]

/-- 谱多重集下界：$p_i \ge 0,\ \sum p_i = 1 \Rightarrow \sum p_i^2 \ge 1/n$
    （Cauchy-Schwarz；等号 $\iff$ 所有 $p_i = 1/n$，即满秩均匀谱）。
    故 $\mathrm{IPR} \in [1/n, 1]$：1 = 秩 1 塌缩，$1/n$ = 各向同性满秩。 -/
theorem ipr_lower_bound {n : ℕ} (hn : n ≠ 0) (p : Fin n → ℝ)
    (hnonneg : ∀ i : Fin n, 0 ≤ p i) (hsum : ∑ i : Fin n, p i = 1) :
    (1 : ℝ) / (n : ℝ) ≤ ∑ i : Fin n, p i ^ 2 := by
  have hpos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast (Nat.pos_of_ne_zero hn)
  have hsum1 : (∑ i : Fin n, p i) = ∑ i : Fin n, p i * 1 := by
    apply Finset.sum_congr rfl
    intro i _; ring
  have hcs : (∑ i : Fin n, p i) ^ 2 ≤ (n : ℝ) * (∑ i : Fin n, p i ^ 2) := by
    calc
      (∑ i : Fin n, p i) ^ 2
          = (∑ i : Fin n, p i * 1) ^ 2 := by rw [hsum1]
      _ ≤ (∑ i : Fin n, p i ^ 2) * (∑ i : Fin n, (1 : ℝ) ^ 2) :=
            Finset.sum_mul_sq_le_sq_mul_sq (s := (Finset.univ : Finset (Fin n)))
              (f := p) (g := fun _ => (1 : ℝ))
      _ = (∑ i : Fin n, p i ^ 2) * (n : ℝ) := by simp [Finset.sum_const]
      _ = (n : ℝ) * (∑ i : Fin n, p i ^ 2) := by ring
  rw [hsum] at hcs
  have h : (1 : ℝ) ≤ (n : ℝ) * (∑ i : Fin n, p i ^ 2) := by simpa using hcs
  calc
    (1 : ℝ) / (n : ℝ) ≤ ((n : ℝ) * (∑ i : Fin n, p i ^ 2)) / (n : ℝ) := by gcongr
    _ = ∑ i : Fin n, p i ^ 2 := by field_simp [hpos.ne'] <;> ring

-- 矩阵层：居中共模样本的 Gram 为外积 ⇒ IPR = 1

variable {B D : ℕ}

/-- 未归一化样本 Gram：$W_{ij} = \sum_k v_{i,k} v_{j,k}$（$v$ 为 batch 居中的摊平 token）。 -/
noncomputable def sampleGram (v : Fin B → Fin D → ℝ) (i j : Fin B) : ℝ :=
  ∑ k : Fin D, v i k * v j k

/-- 逆参与比（有效秩的倒数）：$\mathrm{IPR} = \mathrm{tr}(W^2)/\mathrm{tr}(W)^2$。 -/
noncomputable def ipr (v : Fin B → Fin D → ℝ) : ℝ :=
  (∑ i : Fin B, ∑ j : Fin B, sampleGram v i j * sampleGram v j i) /
    (∑ i : Fin B, sampleGram v i i) ^ 2

/-- **居中共模**：摊平 token $v_{b,k} = (y_b - \bar y)\, c_k$——位置增益 $c$ 跨样本共享、
    样本分 $y$ 已居中。这是命题 C 共模 $x_{b,l}=c_l y_b$ 在 batch 居中、摊平到 $D=N\!\cdot\!d$
    后的形式。 -/
def centeredCommonMode (v : Fin B → Fin D → ℝ) (y : Fin B → ℝ) (c : Fin D → ℝ) : Prop :=
  ∀ (b : Fin B) (k : Fin D), v b k = (y b - AntiCollapse.mean y) * c k

/-- 居中共模下 Gram 分解为外积：$W_{ij} = \|c\|^2 \cdot (y_i-\bar y)(y_j-\bar y)$。 -/
theorem commonMode_gram_factor (v : Fin B → Fin D → ℝ) (y : Fin B → ℝ) (c : Fin D → ℝ)
    (hcm : centeredCommonMode v y c) (i j : Fin B) :
    sampleGram v i j = (∑ k : Fin D, c k ^ 2) * ((y i - AntiCollapse.mean y) * (y j - AntiCollapse.mean y)) := by
  let m := AntiCollapse.mean y
  have h₁ : (∑ k : Fin D, v i k * v j k) =
      ∑ k : Fin D, ((y i - m) * (y j - m)) * (c k ^ 2) := by
    apply Finset.sum_congr rfl
    intro k _
    rw [hcm i k, hcm j k]
    ring
  simp only [sampleGram, m]
  rw [h₁, ← Finset.mul_sum]
  ring

/-- **修复 2 可行性（核心）**：居中共模 + 非退化 batch（$\|y-\bar y\|^2>0$）+ 非平凡位置增益
    （$\|c\|^2>0$）⟹ 样本 Gram 的 $\mathrm{IPR} = 1$——即共模吸引子恰是 IPR 损失的全局最大值，
    故最小化 IPR 的梯度严格把编码器推离共模（打破命题 C 定理 3 的「$c_l$ 均匀 ⇒ attn≈mean」根因）。 -/
theorem commonMode_gram_ipr_one (v : Fin B → Fin D → ℝ) (y : Fin B → ℝ) (c : Fin D → ℝ)
    (hcm : centeredCommonMode v y c) (hB : B ≠ 0)
    (hypos : 0 < ∑ b : Fin B, (y b - AntiCollapse.mean y) ^ 2)
    (hcpos : 0 < ∑ k : Fin D, c k ^ 2) :
    ipr v = 1 := by
  let m := AntiCollapse.mean y
  let u : Fin B → ℝ := fun b => y b - m
  let C : ℝ := ∑ k : Fin D, c k ^ 2
  let S : ℝ := ∑ b : Fin B, u b ^ 2
  have hC : 0 < C := hcpos
  have hS : 0 < S := hypos
  have hg : ∀ i j : Fin B, sampleGram v i j = C * (u i * u j) := by
    intro i j
    simpa [m, u, C, S] using commonMode_gram_factor v y c hcm i j
  have hsq_uu : (∑ i : Fin B, u i * u i) = ∑ i : Fin B, u i ^ 2 := by
    apply Finset.sum_congr rfl
    intro i _; ring
  have htr : (∑ i : Fin B, sampleGram v i i) = C * S := by
    calc
      (∑ i : Fin B, sampleGram v i i) = ∑ i : Fin B, C * (u i * u i) := by
            apply Finset.sum_congr rfl; intro i _; exact hg i i
      _ = C * ∑ i : Fin B, u i * u i := by rw [Finset.mul_sum]
      _ = C * ∑ i : Fin B, u i ^ 2 := by rw [hsq_uu]
      _ = C * S := by rfl
  have htr2 : (∑ i : Fin B, ∑ j : Fin B, sampleGram v i j * sampleGram v j i) = (C * S) ^ 2 := by
    have h₄ : ∀ i j : Fin B, sampleGram v i j * sampleGram v j i = C ^ 2 * (u i ^ 2 * u j ^ 2) := by
      intro i j; rw [hg i j, hg j i]; ring
    calc
      (∑ i : Fin B, ∑ j : Fin B, sampleGram v i j * sampleGram v j i)
          = ∑ i : Fin B, ∑ j : Fin B, C ^ 2 * (u i ^ 2 * u j ^ 2) := by
            apply Finset.sum_congr rfl; intro i _
            apply Finset.sum_congr rfl; intro j _; exact h₄ i j
      _ = C ^ 2 * (∑ i : Fin B, ∑ j : Fin B, u i ^ 2 * u j ^ 2) := by
            have h₅₁ : ∀ i : Fin B, ∑ j : Fin B, C ^ 2 * (u i ^ 2 * u j ^ 2)
                = C ^ 2 * ∑ j : Fin B, u i ^ 2 * u j ^ 2 := by
              intro i; rw [← Finset.mul_sum]
            have h₅ : ∑ i : Fin B, ∑ j : Fin B, C ^ 2 * (u i ^ 2 * u j ^ 2)
                = C ^ 2 * (∑ i : Fin B, ∑ j : Fin B, u i ^ 2 * u j ^ 2) := by
              calc
                ∑ i : Fin B, ∑ j : Fin B, C ^ 2 * (u i ^ 2 * u j ^ 2)
                    = ∑ i : Fin B, (C ^ 2 * ∑ j : Fin B, u i ^ 2 * u j ^ 2) := by
                      apply Finset.sum_congr rfl; intro i _; exact h₅₁ i
                _ = C ^ 2 * ∑ i : Fin B, ∑ j : Fin B, u i ^ 2 * u j ^ 2 := by rw [Finset.mul_sum]
            exact h₅
      _ = C ^ 2 * ((∑ i : Fin B, u i ^ 2) * (∑ j : Fin B, u j ^ 2)) := by
            have h₆ : ∑ i : Fin B, ∑ j : Fin B, u i ^ 2 * u j ^ 2
                = (∑ i : Fin B, u i ^ 2) * (∑ j : Fin B, u j ^ 2) := by
              calc
                ∑ i : Fin B, ∑ j : Fin B, u i ^ 2 * u j ^ 2
                    = ∑ i : Fin B, (u i ^ 2 * ∑ j : Fin B, u j ^ 2) := by
                      apply Finset.sum_congr rfl; intro i _; rw [← Finset.mul_sum]
                _ = (∑ i : Fin B, u i ^ 2) * (∑ j : Fin B, u j ^ 2) := by rw [Finset.sum_mul]
            rw [h₆]
      _ = (C * S) ^ 2 := by ring
  have htr_pos : 0 < C * S := mul_pos hC hS
  have htr_ne : (C * S) ≠ 0 := ne_of_gt htr_pos
  simp only [ipr, htr2, htr]
  field_simp [htr_ne]

-- ============================================================
-- 命题 D 修正：B=2 时居中样本 Gram 的 IPR 退化为常数 1（Fix 2 失效根因）
-- ============================================================

/-- batch 居中：把样本矩阵 $v$ 沿 batch 维减均值，得 $\sum_b Z_{b,:}=0$。
    这是 `token_rank_loss` 里 `zc = z - z.mean(0)` 的数学形式。 -/
noncomputable def batchCentered {B D : ℕ} (v : Fin B → Fin D → ℝ) : Fin B → Fin D → ℝ :=
  fun b k => v b k - AntiCollapse.mean (fun b' : Fin B => v b' k)

/-- 两点居中恒反对称：B=2 时居中后两行互为相反数 ⇒ 居中矩阵秩 ≤ 1。
    $\bar z=(z_0+z_1)/2$ ⇒ $z_0-\bar z=-(z_1-\bar z)$。 -/
lemma batchCentered_two_antisymm {D : ℕ} (v : Fin 2 → Fin D → ℝ) (k : Fin D) :
    batchCentered v 1 k = - batchCentered v 0 k := by
  simp only [batchCentered, AntiCollapse.mean, Fin.sum_univ_two]
  ring

/-- **B=2 居中 Gram 退化（根因定理）**：任意两点 $z_0,z_1$（不重合），batch 居中后样本
    Gram 的 $\mathrm{IPR}=1$，与数据真实秩无关。两点居中恒秩 1（`batchCentered_two_antisymm`）
    ⇒ 满足居中共模 `centeredCommonMode`（取 $y=[1,-1]$，$\bar y=0$，$c=z_0-\bar z$），
    由 `commonMode_gram_ipr_one` 得 IPR=1。

    推论：per-microbatch $B=2$ 时 `token_rank_loss` 是常数 1、$\nabla\mathrm{IPR}=0$，
    Fix 2 不提供任何逃逸信号（实测 TF `token_ipr_img` 钉 0.9996 即此测量假象，B=32 真值≈0.20）。
    必须 $B_{\mathrm{eff}}\ge 3$（AC buffer 合并 grad_accum 窗口样本）才能测到真实秩。 -/
theorem centered_two_gram_ipr_one {D : ℕ} (v : Fin 2 → Fin D → ℝ)
    (hnd : 0 < ∑ k : Fin D, (batchCentered v 0 k) ^ 2) :
    ipr (batchCentered v) = 1 := by
  let w : Fin 2 → Fin D → ℝ := batchCentered v
  let y : Fin 2 → ℝ := fun b => if b = 0 then (1 : ℝ) else -1
  let c : Fin D → ℝ := fun k => w 0 k
  have hcm : centeredCommonMode w y c := by
    intro b k
    fin_cases b
    · simp [w, c, y, AntiCollapse.mean, Fin.sum_univ_two]
    · have h := batchCentered_two_antisymm v k
      simp [w, c, y, AntiCollapse.mean, Fin.sum_univ_two] at h ⊢
      <;> linarith
  have hmean : AntiCollapse.mean y = 0 := by
    simp [y, AntiCollapse.mean, Fin.sum_univ_two] <;> norm_num
  have hypos : 0 < ∑ b : Fin 2, (y b - AntiCollapse.mean y) ^ 2 := by
    rw [hmean]
    simp [y, Fin.sum_univ_two] <;> norm_num
  have hcpos : 0 < ∑ k : Fin D, c k ^ 2 := by simpa [c, w] using hnd
  exact commonMode_gram_ipr_one w y c hcm (by norm_num) hypos hcpos

/-- **B≥3 非退化见证**：存在已居中的 B=3 数据使 IPR < 1，证明 $B_{\mathrm{eff}}\ge 3$ 时
    IPR 不是常数、能反映真实秩——与 B=2 的 `centered_two_gram_ipr_one` 精确对照。
    取 $v_0=(1,0),\ v_1=(0,1),\ v_2=(-1,-1)$（已居中 $\sum_b v_b=0$，秩 2）⇒ IPR=5/8。 -/
theorem ipr_three_centered_lt_one :
    ∃ (v : Fin 3 → Fin 2 → ℝ), ipr (batchCentered v) < 1 := by
  let v : Fin 3 → Fin 2 → ℝ := ![![1, 0], ![0, 1], ![-1, -1]]
  have hc : ∀ (b : Fin 3) (k : Fin 2), batchCentered v b k = v b k := by
    intro b k
    simp [batchCentered, v, AntiCollapse.mean, Fin.sum_univ_three]
    <;> fin_cases b <;> fin_cases k <;> norm_num
  have heq : batchCentered v = v := by
    funext b k
    exact hc b k
  refine' ⟨v, _⟩
  rw [heq]
  have hmain : ipr v = 5 / 8 := by
    simp only [ipr, sampleGram, v, Fin.sum_univ_two, Fin.sum_univ_three]
    <;> norm_num
  rw [hmain]
  <;> norm_num

end EscapeLossFeasibility
