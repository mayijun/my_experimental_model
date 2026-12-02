import Mathlib
import LeanMath.AntiCollapse.SecondOrder.CumulativeMemory
import LeanMath.AntiCollapse.SecondOrder.AllOrdersMoment

/-! # 校准集刷新（Calibration Refresh）的形式化验证（math.md §2.2.14 方向 Calib-R）

本文件验证「增量记忆 $\bar M$ + 定期重编码的小校准集」这一设计的数学正确性，作为
落地前的 Lean 门禁（AGENTS.md「先数学推导 + Lean 验证，否定即停止」）。

## 动机（为什么需要校准集，且为何必须「重编码」）

math.md §2.2.8 项目 9 已把「存原始投影张量的 FIFO 队列」判为死路（陈旧掩盖）：把历史
编码器 $f_{\theta_{\text{old}}}$ 的输出缓存下来，与当前 batch 拼接后统计——当模型塌缩时，
**旧**编码仍「看起来健康」，把池化方差拉高，使损失 $\approx 0$，塌缩不被检出。

校准集刷新（本方向）的区别：不缓存历史编码，而是缓存一小批**校准输入**（或其索引），
在检测到漂移时用**当前**编码器 $f_{\theta_{\text{cur}}}$ 重新编码，再把得到的当前聚合量
$(\mu_B^{\text{cur}}, M_{2,B}^{\text{cur}})$ 与存储的聚合量 $\bar M$ 经 Chan 公式合并。
因为重编码走的是当前（可能已塌缩的）编码器，合并统计忠实反映当前状态，不会被历史健康
快照掩盖。

## 命题

- **CR1（刷新精确性）**：用 Chan 公式把「存储聚合量 $\bar M$」与「当前编码器重编码得到
  的校准块聚合量」合并，等于对全部样本直接计算聚合量——刷新是精确的、无近似。这是
  `m1_matrix_gram`（M1d，已证）的直接应用：合并矩只依赖两块的聚合量，右端无原始样本。
- **CR2（重编码检出塌缩 vs 缓存掩盖）**：设存储聚合量恰在目标 $\tau$，校准块被当前编码器
  塌缩到常数（零方差）。则
  * 用当前编码器重编码后合并：合并方差 $< \tau$（严格），损失 $> 0$——**塌缩被检出**；
  * 复用旧健康编码器的缓存编码合并：合并方差 $= \tau$，损失 $= 0$——**塌缩被掩盖**（项目 9）。

  两者的唯一差别是校准块走哪个编码器；这正是「必须重编码」的代数凭据。纯 $\mathbb{R}$
  代数（`ring` / `linarith`），无测度论、无 sorry / 无新增公理。

前提保持：目标 $\tau$ 固定（M3）、不引入量化 / 离散瓶颈（合并是连续函数）、保 $Z$ 连续
（M4）。与方向 E（MoCo 式 target 表征队列，已排除）的边界：方向 E 缓存动量 target 的
投影（随模型塌缩），本方向缓存**输入**、重编码走当前在线编码器——二者根因不同。
-/

namespace CalibrationRefresh

/-! ## CR1：刷新精确性（Chan 合并 = 全量重算） -/

/-- **CR1（刷新精确性）**：把全集划分为「历史块 $s_1$」与「校准块 $s_2$」（用当前编码器
    重编码），合并中心化 Gram 由 `CumulativeMemory.m1_matrix_gram`（M1d）精确给出：右端
    只含两块的聚合量（$\mu_{s_1}, C_{s_1}, \mu_{s_2}, C_{s_2}$）与块计数，**不含任何原始
    样本**。因此「刷新」= 用当前编码器算出 $(\mu_{s_2}, C_{s_2})$ 后代入 Chan 公式，与对
    $s_1 \cup s_2$ 直接计算 `gramOn` 逐元素相等——刷新精确、无近似、无信息损失（超越二阶
    的高阶矩由 `AllOrdersMoment.mk_batch_decompose` 统一覆盖，任意阶成立）。 -/
theorem calibR_refresh_exactness {n d : ℕ} (x : Fin n → (Fin d → ℝ))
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

/-- **CR1'（聚合不变性保证刷新不依赖历史样本细节）**：`AllOrdersMoment.mk_aggregate_invariance`
    （任意阶 $k$，已证）保证：只要历史块 $s_1$ 的各阶聚合量（$\mu, M_j, j\le k$）不变，无论
    历史样本如何扰动，合并矩不变。故刷新只需保存历史聚合量（有损压缩 $O(d^2)$），无需保存
    历史样本——校准块 $s_2$ 用当前编码器重编码后，其对合并矩的贡献只经 $(\mu_{s_2}, M_{j,s_2})$
    传入。 -/
theorem calibR_old_samples_only_through_aggregates {n : ℕ} (x y : Fin n → ℝ)
    (s₁ s₂ : Finset (Fin n))
    (h_disj : Disjoint s₁ s₂) (h_union : s₁ ∪ s₂ = (Finset.univ : Finset (Fin n)))
    (h₁ne : s₁.Nonempty) (h₂ne : s₂.Nonempty) (k : ℕ)
    (h_agg : ∀ j ∈ Finset.range (k + 1), AllOrdersMoment.mkOn s₁ x j = AllOrdersMoment.mkOn s₁ y j)
    (h_mean₁ : AcBufferH.meanOn s₁ x = AcBufferH.meanOn s₁ y)
    (h_s2 : ∀ i ∈ s₂, x i = y i) :
    AllOrdersMoment.mkOn (Finset.univ : Finset (Fin n)) x k
    = AllOrdersMoment.mkOn (Finset.univ : Finset (Fin n)) y k :=
  AllOrdersMoment.mk_aggregate_invariance x y s₁ s₂ h_disj h_union h₁ne h₂ne k h_agg h_mean₁ h_s2

/-! ## CR2：重编码检出塌缩 vs 缓存掩盖（项目 9 死路的代数对比） -/

/-- **CR2a（缓存旧编码 ⇒ 掩盖塌缩）**：存储聚合量恰在目标 $\tau$（$M_{2,A}/n_A = \tau$），
    校准块**缓存的旧编码**也在目标且均值对齐（$M_{2,B}/n_B = \tau$、$\mu_B = \mu_A$，故
    Chan 组间项 $\delta\delta^\top = 0$）。则合并方差 $= \tau$、损失 $= 0$——即便当前编码器
    已塌缩，复用缓存旧编码会把统计拉回目标，**塌缩被掩盖**（项目 9 陈旧掩盖）。 -/
theorem calibR_stale_masks_collapse
    (τ nA mA mA2 nB mB mB2 : ℝ)
    (hτ : 0 < τ) (hnA : 0 < nA) (hnB : 0 < nB)
    (h_old_at_target : mA2 = nA * τ)
    (h_cached_at_target : mB2 = nB * τ)
    (h_means_aligned : mB = mA) :
    CumulativeMemory.loss_var τ nA mA mA2 nB mB mB2 = 0 := by
  have hN : nA + nB ≠ 0 := by linarith
  have hpooled : CumulativeMemory.pooled_var nA mA mA2 nB mB mB2 = τ := by
    dsimp [CumulativeMemory.pooled_var, CumulativeMemory.pooled_m2]
    rw [h_old_at_target, h_cached_at_target, h_means_aligned]
    field_simp [hN] <;> ring
  rw [CumulativeMemory.loss_var, hpooled] <;> ring

/-- **CR2b（当前编码器重编码 ⇒ 检出塌缩）**：同 CR2a 的存储聚合量在目标 $\tau$，但校准块用
    **当前**编码器重编码——当前编码器塌缩（输出全为常数 $\mu_A$，故 $M_{2,B}^{\text{cur}} = 0$、
    $\mu_B^{\text{cur}} = \mu_A$，组间项仍为 0）。则合并方差严格 $< \tau$（因 $n_B > 0$ 稀释了
    目标方差），损失 $> 0$——**塌缩被检出**，不被历史掩盖。

    对比 CR2a：唯一差别是校准块的二阶矩 $M_{2,B}$ 取「当前塌缩值 0」而非「缓存健康值 $n_B\tau$」；
    这就是「校准集必须用当前编码器重编码、不能缓存历史投影」的代数凭据。 -/
theorem calibR_fresh_detects_collapse
    (τ nA mA mA2 nB : ℝ)
    (hτ : 0 < τ) (hnA : 0 < nA) (hnB : 0 < nB)
    (h_old_at_target : mA2 = nA * τ) :
    0 < CumulativeMemory.loss_var τ nA mA mA2 nB mA 0 := by
  have hpos : 0 < nA + nB := by linarith
  have hN : (nA + nB) ≠ 0 := hpos.ne'
  have hpooled : CumulativeMemory.pooled_var nA mA mA2 nB mA 0 = (nA * τ) / (nA + nB) := by
    dsimp [CumulativeMemory.pooled_var, CumulativeMemory.pooled_m2]
    rw [h_old_at_target] <;> ring
  have hlt_num : nA * τ < (nA + nB) * τ := by
    have h1 : nA < nA + nB := by linarith
    exact mul_lt_mul_of_pos_right h1 hτ
  have hbelow : (nA * τ) / (nA + nB) < τ := by
    calc
      (nA * τ) / (nA + nB) < ((nA + nB) * τ) / (nA + nB) := by gcongr
      _ = τ := by field_simp [hN] <;> ring
  have hloss : CumulativeMemory.loss_var τ nA mA mA2 nB mA 0
      = ((nA * τ) / (nA + nB) - τ) ^ 2 := by
    rw [CumulativeMemory.loss_var, hpooled]
  rw [hloss]
  have hdiff : (nA * τ) / (nA + nB) - τ ≠ 0 := by
    intro h
    have heq : (nA * τ) / (nA + nB) = τ := by linarith
    have heq2 : nA * τ = (nA + nB) * τ := by
      field_simp [hN] at heq ⊢ <;> linarith
    have hz : nB * τ = 0 := by linarith
    have hnB0 : nB = 0 := (mul_eq_zero.mp hz).resolve_right hτ.ne'
    linarith
  exact sq_pos_of_ne_zero hdiff

/-- **CR2（合取：重编码严格优于缓存）**：CR2a ∧ CR2b。同一存储聚合量、同一校准输入，
    当前编码器塌缩时——缓存旧编码损失 $=0$（掩盖），当前重编码损失 $>0$（检出）。
    故校准集刷新**必须**走当前编码器，缓存历史投影（项目 9 / 方向 E）被此对比排除。 -/
theorem calibR_refresh_strictly_better_than_cache
    (τ nA mA mA2 nB mB mB2 : ℝ)
    (hτ : 0 < τ) (hnA : 0 < nA) (hnB : 0 < nB)
    (h_old_at_target : mA2 = nA * τ)
    (h_cached_at_target : mB2 = nB * τ)
    (h_means_aligned : mB = mA) :
    CumulativeMemory.loss_var τ nA mA mA2 nB mB mB2 = 0
    ∧ 0 < CumulativeMemory.loss_var τ nA mA mA2 nB mA 0 :=
  ⟨calibR_stale_masks_collapse τ nA mA mA2 nB mB mB2 hτ hnA hnB
     h_old_at_target h_cached_at_target h_means_aligned,
   calibR_fresh_detects_collapse τ nA mA mA2 nB hτ hnA hnB h_old_at_target⟩

end CalibrationRefresh
