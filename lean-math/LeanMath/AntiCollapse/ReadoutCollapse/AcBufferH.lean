import Mathlib
import LeanMath.AntiCollapse.SecondOrder.AntiCollapse

open BigOperators Finset

/-!
# 把 AC buffer 扩展到 h 空间的统计效率（命题 B）

**动机**（对应 `math.md` §2.2.8 实现补强 & §3.7.3 防线 4）：当前 `psi_h_var` / `psi_h_cov` 按
microbatch (B=2) 计算，`_reset_ac_buffer` 只合并 `align_*` 投影，不合并 h。防线 4 的逃逸梯度
（权重 `psi_h_var=0.8`）因此建立在 2 样本方差估计上，噪声大到无法对抗 align 的 ~10³× 梯度主导。
把 AC buffer 扩展到 h：跨 `grad_accum` 个 microbatch 合并 h 统计，有效样本数 n = grad_accum · B。

本文件用纯有限代数证明两件事（不依赖测度论，与 `AntiCollapse.lean` 风格一致）：

  - **定理 B1（有限全方差公式 / 分组方差分解）**：把样本分成两组 s₁, s₂（代表两个 microbatch），
    合并后的方差 = 组内方差加权平均 + 组间方差项 (c₁c₂/n²)(m₁−m₂)² ≥ 0。
    即 per-microbatch 估计漏掉了**组间**信号，合并 buffer 能把它找回。

  - **定理 B2（样本方差的有界差分稳定性）**：改动一个样本 δ，样本方差变化量精确等于
    (2δ/n)(x_k − x̄) + δ²(n−1)/n²；绝对值 ≤ (|δ|/n)(2|x_k − x̄| + |δ|) = O(|δ|/n)。
    即每个样本对方差估计的杠杆随 n 衰减 ~1/n，有效 batch 越大，逃逸梯度越稳定、噪声越小。

这两条确定性事实合起来证明：扩展 AC buffer 到 h 既扩大了方差估计捕捉的信号（B1），又降低了
估计噪声（B2），从而让防线 4 的逃逸梯度真正有效。概率强化（估计量方差 ~1/n、Chebyshev 集中）
见 math.md，引用 mathlib 的 `ProbabilityTheory.meas_ge_le_variance_div_sq`，此处不重复证明。
-/

namespace AcBufferH

variable {n : ℕ}

/-- 有限集 s 上的样本均值 -/
noncomputable def meanOn (s : Finset (Fin n)) (x : Fin n → ℝ) : ℝ :=
  (∑ i ∈ s, x i) / (s.card : ℝ)

/-- 有限集 s 上的总体方差 (1/|s|) Σ (x_i − m_s)² -/
noncomputable def varOn (s : Finset (Fin n)) (x : Fin n → ℝ) : ℝ :=
  (∑ i ∈ s, (x i - meanOn s x) ^ 2) / (s.card : ℝ)

/-! ## 通用有限和辅助引理 -/

/-- 非空有限集的基数（作为实数）非零。 -/
lemma card_ne_zero_of_nonempty (s : Finset (Fin n)) (hne : s.Nonempty) :
    (s.card : ℝ) ≠ 0 := by
  have h : s.card ≠ 0 := by
    simpa [Finset.card_eq_zero, Finset.nonempty_iff_ne_empty] using hne
  exact_mod_cast h

/-- 取出一个元素：∑_{i∈s} f i = f a + ∑_{i∈s.erase a} f i（a ∈ s）。 -/
lemma sum_split {α : Type _} [DecidableEq α] {s : Finset α} {f : α → ℝ} {a : α}
    (ha : a ∈ s) : ∑ i ∈ s, f i = f a + ∑ i ∈ s.erase a, f i :=
  (Finset.add_sum_erase s f ha).symm

/-- 删去一个元素后基数减一：(s.erase a).card = s.card - 1（a ∈ s）。 -/
lemma card_erase_eq {α : Type _} [DecidableEq α] {s : Finset α} {a : α}
    (ha : a ∈ s) : (s.erase a).card = s.card - 1 := by
  have h₁ : a ∉ s.erase a := Finset.notMem_erase a s
  have h₂ : (insert a (s.erase a)).card = (s.erase a).card + 1 :=
    Finset.card_insert_of_notMem h₁
  have h₃ : insert a (s.erase a) = s := Finset.insert_erase ha
  rw [h₃] at h₂
  omega

/-- 中心化残差和为零：Σ_{i∈s} (x_i − m_s) = 0（s 非空） -/
lemma residual_sum_zero (s : Finset (Fin n)) (x : Fin n → ℝ) (hne : s.Nonempty) :
    ∑ i ∈ s, (x i - meanOn s x) = 0 := by
  have hc : (s.card : ℝ) ≠ 0 := card_ne_zero_of_nonempty s hne
  have h₁ : (∑ i ∈ s, (x i - meanOn s x)) = (∑ i ∈ s, x i) - (s.card : ℝ) * meanOn s x := by
    rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
  rw [h₁, meanOn]
  field_simp [hc]
  ring

/-- Σ x = |s| · m_s（s 非空） -/
lemma sum_eq_card_mul_mean (s : Finset (Fin n)) (x : Fin n → ℝ) (hne : s.Nonempty) :
    ∑ i ∈ s, x i = (s.card : ℝ) * meanOn s x := by
  have hc : (s.card : ℝ) ≠ 0 := card_ne_zero_of_nonempty s hne
  rw [meanOn]
  field_simp [hc]

/-- 全集基数 = n。 -/
lemma univ_card_eq_n : ((Finset.univ : Finset (Fin n)).card : ℝ) = (n : ℝ) := by
  simp [Finset.card_univ]

/-! ## 定理 B1：有限全方差公式（分组方差分解） -/

/-- **定理 B1（有限全方差公式）**：s₁, s₂ 是 Fin n 的一个划分（不交且并为全集），两组均非空，则
    合并方差 = (c₁/n)·var(s₁) + (c₂/n)·var(s₂) + (c₁c₂/n²)·(m₁ − m₂)²，
    其中 c₁=|s₁|, c₂=|s₂|, n=c₁+c₂。最后一项 ≥ 0，即合并会补回组间方差项。 -/
theorem law_total_variance (x : Fin n → ℝ) (s₁ s₂ : Finset (Fin n))
    (h_disj : Disjoint s₁ s₂) (h_union : s₁ ∪ s₂ = (Finset.univ : Finset (Fin n)))
    (h₁ne : s₁.Nonempty) (h₂ne : s₂.Nonempty) :
    let c₁ : ℝ := (s₁.card : ℝ); let c₂ : ℝ := (s₂.card : ℝ); let N : ℝ := (n : ℝ);
    varOn (Finset.univ : Finset (Fin n)) x
    = (c₁ / N) * varOn s₁ x + (c₂ / N) * varOn s₂ x
      + ((c₁ * c₂) / N ^ 2) * (meanOn s₁ x - meanOn s₂ x) ^ 2 := by
  set c₁ : ℝ := (s₁.card : ℝ) with hc₁
  set c₂ : ℝ := (s₂.card : ℝ) with hc₂
  set N : ℝ := (n : ℝ) with hN
  have h_card : s₁.card + s₂.card = n := by
    have h : (s₁ ∪ s₂).card = s₁.card + s₂.card := Finset.card_union_of_disjoint h_disj
    rw [h_union] at h
    simpa [Finset.card_univ] using h.symm
  have hN_eq : N = c₁ + c₂ := by
    simp [hN, hc₁, hc₂]
    exact_mod_cast h_card.symm
  have h₁pos : 0 < s₁.card := Finset.card_pos.mpr h₁ne
  have h_le : s₁.card ≤ n := by simpa [Finset.card_univ] using Finset.card_le_univ s₁
  have h_n_pos : 0 < n := by omega
  have hN_pos : (0 : ℝ) < N := by
    simpa [hN] using (show (0 : ℝ) < (n : ℝ) from by exact_mod_cast h_n_pos)
  have hc₁₂ : c₁ + c₂ ≠ 0 := by
    rw [← hN_eq]
    exact hN_pos.ne'
  set m₁ := meanOn s₁ x with hm₁
  set m₂ := meanOn s₂ x with hm₂
  set m := meanOn (Finset.univ : Finset (Fin n)) x with hm
  have hm_eq : m = (c₁ * m₁ + c₂ * m₂) / N := by
    have h_sum : ∑ i ∈ (Finset.univ : Finset (Fin n)), x i
        = ∑ i ∈ s₁, x i + ∑ i ∈ s₂, x i := by
      rw [← h_union, Finset.sum_union h_disj]
    rw [hm, meanOn, h_sum, sum_eq_card_mul_mean s₁ x h₁ne, sum_eq_card_mul_mean s₂ x h₂ne]
    rw [univ_card_eq_n]
  have h_block₁ : ∑ i ∈ s₁, (x i - m) ^ 2 = c₁ * varOn s₁ x + c₁ * (m₁ - m) ^ 2 := by
    have h_exp : ∀ i ∈ s₁, (x i - m) ^ 2
        = (x i - m₁) ^ 2 + (m₁ - m) ^ 2 + 2 * ((x i - m₁) * (m₁ - m)) := by
      intro i _; ring
    rw [Finset.sum_congr rfl (fun i hi => h_exp i hi)]
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
    have h_res : ∑ i ∈ s₁, (x i - m₁) = 0 := residual_sum_zero s₁ x h₁ne
    have h_main : ∑ i ∈ s₁, (x i - m₁) ^ 2 = c₁ * varOn s₁ x := by
      rw [varOn, hc₁]
      have hc : (s₁.card : ℝ) ≠ 0 := card_ne_zero_of_nonempty s₁ h₁ne
      field_simp [hc]
      rw [hm₁]
    have h_const : ∑ i ∈ s₁, (m₁ - m) ^ 2 = c₁ * (m₁ - m) ^ 2 := by
      rw [Finset.sum_const, nsmul_eq_mul]
    have h_cross : ∑ i ∈ s₁, 2 * ((x i - m₁) * (m₁ - m))
        = 2 * (m₁ - m) * ∑ i ∈ s₁, (x i - m₁) := by
      have : ∑ i ∈ s₁, 2 * ((x i - m₁) * (m₁ - m))
          = ∑ i ∈ s₁, (2 * (m₁ - m)) * (x i - m₁) := by
        apply Finset.sum_congr rfl; intro i _; ring
      rw [this, ← Finset.mul_sum]
    simp [h_main, h_const, h_cross, h_res]
  have h_block₂ : ∑ i ∈ s₂, (x i - m) ^ 2 = c₂ * varOn s₂ x + c₂ * (m₂ - m) ^ 2 := by
    have h_exp : ∀ i ∈ s₂, (x i - m) ^ 2
        = (x i - m₂) ^ 2 + (m₂ - m) ^ 2 + 2 * ((x i - m₂) * (m₂ - m)) := by
      intro i _; ring
    rw [Finset.sum_congr rfl (fun i hi => h_exp i hi)]
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
    have h_res : ∑ i ∈ s₂, (x i - m₂) = 0 := residual_sum_zero s₂ x h₂ne
    have h_main : ∑ i ∈ s₂, (x i - m₂) ^ 2 = c₂ * varOn s₂ x := by
      rw [varOn, hc₂]
      have hc : (s₂.card : ℝ) ≠ 0 := card_ne_zero_of_nonempty s₂ h₂ne
      field_simp [hc]
      rw [hm₂]
    have h_const : ∑ i ∈ s₂, (m₂ - m) ^ 2 = c₂ * (m₂ - m) ^ 2 := by
      rw [Finset.sum_const, nsmul_eq_mul]
    have h_cross : ∑ i ∈ s₂, 2 * ((x i - m₂) * (m₂ - m))
        = 2 * (m₂ - m) * ∑ i ∈ s₂, (x i - m₂) := by
      have : ∑ i ∈ s₂, 2 * ((x i - m₂) * (m₂ - m))
          = ∑ i ∈ s₂, (2 * (m₂ - m)) * (x i - m₂) := by
        apply Finset.sum_congr rfl; intro i _; ring
      rw [this, ← Finset.mul_sum]
    simp [h_main, h_const, h_cross, h_res]
  have h_sum_sq : ∑ i ∈ (Finset.univ : Finset (Fin n)), (x i - m) ^ 2
      = ∑ i ∈ s₁, (x i - m) ^ 2 + ∑ i ∈ s₂, (x i - m) ^ 2 := by
    rw [← h_union, Finset.sum_union h_disj]
  have h_between : c₁ * (m₁ - m) ^ 2 + c₂ * (m₂ - m) ^ 2
      = (c₁ * c₂ / N) * (m₁ - m₂) ^ 2 := by
    rw [hm_eq, hN_eq]
    field_simp [hc₁₂]
    ring
  have h_blocks_sum : ∑ i ∈ (Finset.univ : Finset (Fin n)), (x i - m) ^ 2
      = c₁ * varOn s₁ x + c₂ * varOn s₂ x + (c₁ * (m₁ - m) ^ 2 + c₂ * (m₂ - m) ^ 2) := by
    rw [h_sum_sq, h_block₁, h_block₂]
    ring
  have h_var : varOn (Finset.univ : Finset (Fin n)) x
      = (∑ i ∈ (Finset.univ : Finset (Fin n)), (x i - m) ^ 2) / N := by
    rw [varOn, univ_card_eq_n, ← hm]
  have h_total : N * varOn (Finset.univ : Finset (Fin n)) x
      = c₁ * varOn s₁ x + c₂ * varOn s₂ x + (c₁ * c₂ / N) * (m₁ - m₂) ^ 2 := by
    rw [h_var, h_blocks_sum, h_between]
    field_simp [hN_pos.ne']
  calc
    varOn (Finset.univ : Finset (Fin n)) x
        = (c₁ * varOn s₁ x + c₂ * varOn s₂ x + (c₁ * c₂ / N) * (m₁ - m₂) ^ 2) / N := by
          rw [← h_total]; field_simp [hN_pos.ne']
    _ = (c₁ / N) * varOn s₁ x + (c₂ / N) * varOn s₂ x
          + ((c₁ * c₂) / N ^ 2) * (meanOn s₁ x - meanOn s₂ x) ^ 2 := by
          rw [hm₁, hm₂]; field_simp [hN_pos.ne'] <;> ring

/-- 组间方差项非负 → 合并方差 ≥ 组内加权平均（per-microbatch 估计漏掉的信号被找回） -/
theorem pooled_recovers_between (x : Fin n → ℝ) (s₁ s₂ : Finset (Fin n))
    (h_disj : Disjoint s₁ s₂) (h_union : s₁ ∪ s₂ = (Finset.univ : Finset (Fin n)))
    (h₁ne : s₁.Nonempty) (h₂ne : s₂.Nonempty) :
    let c₁ : ℝ := (s₁.card : ℝ); let c₂ : ℝ := (s₂.card : ℝ); let N : ℝ := (n : ℝ);
    varOn (Finset.univ : Finset (Fin n)) x
    ≥ (c₁ / N) * varOn s₁ x + (c₂ / N) * varOn s₂ x := by
  set c₁ : ℝ := (s₁.card : ℝ) with hc₁
  set c₂ : ℝ := (s₂.card : ℝ) with hc₂
  set N : ℝ := (n : ℝ) with hN
  have h_main := law_total_variance x s₁ s₂ h_disj h_union h₁ne h₂ne
  have h₁pos : 0 < s₁.card := Finset.card_pos.mpr h₁ne
  have h_le : s₁.card ≤ n := by simpa [Finset.card_univ] using Finset.card_le_univ s₁
  have h_n_pos : 0 < n := by omega
  have hN_pos : (0 : ℝ) < N := by
    simpa [hN] using (show (0 : ℝ) < (n : ℝ) from by exact_mod_cast h_n_pos)
  have h_nonneg : 0 ≤ ((c₁ * c₂) / N ^ 2) * (meanOn s₁ x - meanOn s₂ x) ^ 2 := by
    apply mul_nonneg
    · apply div_nonneg <;> positivity
    · exact sq_nonneg _
  rw [h_main]
  linarith

/-! ## 定理 B2：样本方差的有界差分稳定性 -/

/-- 把第 k 个坐标改成 x_k + δ 得到的新序列 -/
def updateAt (x : Fin n → ℝ) (k : Fin n) (δ : ℝ) : Fin n → ℝ :=
  fun i => if i = k then x k + δ else x i

/-- 改动一个坐标后均值移动 δ/n -/
lemma mean_shift (x : Fin n → ℝ) (k : Fin n) (δ : ℝ) (hn : n ≠ 0) :
    AntiCollapse.mean (updateAt x k δ) = AntiCollapse.mean x + δ / (n : ℝ) := by
  have hN : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  simp only [updateAt, AntiCollapse.mean]
  have h_sum : ∑ i : Fin n, (if i = k then x k + δ else x i) = (∑ i : Fin n, x i) + δ := by
    have h₁ : ∀ i : Fin n, (if i = k then x k + δ else x i) = x i + (if i = k then δ else 0) := by
      intro i; by_cases hik : i = k <;> simp [hik] <;> ring
    rw [Finset.sum_congr rfl (fun i _ => h₁ i)]
    rw [Finset.sum_add_distrib]
    have h₂ : ∑ i : Fin n, (if i = k then δ else 0) = δ := by
      rw [Finset.sum_eq_single_of_mem (a := k) (mem_univ k)]
      · simp
      · intro i _ hne; rw [ite_eq_right hne]
    rw [h₂]
  rw [h_sum]
  field_simp [hN]

/-- 中心化残差和为零：Σ_i (x_i − x̄) = 0 -/
lemma residual_sum_full (x : Fin n → ℝ) (hn : n ≠ 0) :
    ∑ i : Fin n, (x i - AntiCollapse.mean x) = 0 := by
  have hN : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  have h₁ : (∑ i : Fin n, (x i - AntiCollapse.mean x))
      = (∑ i : Fin n, x i) - (n : ℝ) * AntiCollapse.mean x := by
    rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
    simp
  rw [h₁, AntiCollapse.mean]
  field_simp [hN]
  ring

/-- **定理 B2（样本方差的有界差分，精确恒等式）**：改动第 k 个样本 δ，方差变化量精确等于
    (2δ/n)(x_k − x̄) + δ²(n−1)/n²。每个样本对方差估计的杠杆系数是 2δ/n = O(1/n)。 -/
theorem variance_bounded_difference (x : Fin n → ℝ) (k : Fin n) (δ : ℝ) (hn : n ≠ 0) :
    AntiCollapse.variance (updateAt x k δ) - AntiCollapse.variance x
    = (2 * δ / (n : ℝ)) * (x k - AntiCollapse.mean x) + δ ^ 2 * ((n : ℝ) - 1) / (n : ℝ) ^ 2 := by
  set m := AntiCollapse.mean x with hm
  set y := updateAt x k δ with hy
  let E := (Finset.univ : Finset (Fin n)).erase k
  have hN : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  have hN_pos : 0 < (n : ℝ) := by exact_mod_cast (Nat.pos_of_ne_zero hn)
  have hmy : AntiCollapse.mean y = m + δ / (n : ℝ) := mean_shift x k δ hn
  have h_mem_k : k ∈ (Finset.univ : Finset (Fin n)) := mem_univ k
  have h_n_ge1 : 1 ≤ n := Nat.succ_le_of_lt (Nat.pos_of_ne_zero hn)
  have h_card_erase : (E.card : ℝ) = (n : ℝ) - 1 := by
    have h : E.card = n - 1 := by
      rw [card_erase_eq h_mem_k]
      simp [Finset.card_univ]
    have h₂ : ((n - 1 : ℕ) : ℝ) = (n : ℝ) - 1 := by
      rw [Nat.cast_sub h_n_ge1]
      norm_num
    rw [← h₂]
    exact_mod_cast h
  have h_yk : y k - AntiCollapse.mean y = (x k - m) + δ * (((n : ℝ) - 1) / (n : ℝ)) := by
    have hyk : y k = x k + δ := by simp [y, updateAt]
    rw [hyk, hmy]
    field_simp [hN]
    ring
  have h_yi : ∀ i ∈ E, y i - AntiCollapse.mean y = (x i - m) - δ / (n : ℝ) := by
    intro i hi
    have hik : i ≠ k := (Finset.mem_erase.mp hi).1
    have hyi : y i = x i := by simp [y, updateAt, hik]
    rw [hyi, hmy]
    ring
  have h_res_erase : ∑ i ∈ E, (x i - m) = -(x k - m) := by
    have h_full : ∑ i : Fin n, (x i - m) = 0 := residual_sum_full x hn
    have h_split : ∑ i : Fin n, (x i - m)
        = (x k - m) + ∑ i ∈ E, (x i - m) := by
      rw [sum_split h_mem_k]
    linarith
  have h_sum_exp : ∑ i ∈ E, (((x i - m) - δ / (n : ℝ)) ^ 2 - (x i - m) ^ 2)
      = 2 * (x k - m) * (δ / (n : ℝ)) + (E.card : ℝ) * (δ / (n : ℝ)) ^ 2 := by
    have h_term : ∀ i ∈ E, ((x i - m) - δ / (n : ℝ)) ^ 2 - (x i - m) ^ 2
        = -2 * (δ / (n : ℝ)) * (x i - m) + (δ / (n : ℝ)) ^ 2 := by
      intro i _; ring
    rw [Finset.sum_congr rfl (fun i hi => h_term i hi)]
    rw [Finset.sum_add_distrib]
    have h_cross : ∑ i ∈ E, (-2 * (δ / (n : ℝ)) * (x i - m))
        = -2 * (δ / (n : ℝ)) * ∑ i ∈ E, (x i - m) := by rw [← Finset.mul_sum]
    have h_const : ∑ i ∈ E, (δ / (n : ℝ)) ^ 2 = (E.card : ℝ) * (δ / (n : ℝ)) ^ 2 := by
      rw [Finset.sum_const, nsmul_eq_mul]
    rw [h_cross, h_const, h_res_erase]
    ring
  have h_yk_sq_diff : (y k - AntiCollapse.mean y) ^ 2 - (x k - m) ^ 2
      = 2 * (x k - m) * (δ * (((n : ℝ) - 1) / (n : ℝ)))
        + (δ * (((n : ℝ) - 1) / (n : ℝ))) ^ 2 := by
    rw [h_yk]
    ring
  have h_rearr : ((y k - AntiCollapse.mean y) ^ 2 + ∑ i ∈ E, ((x i - m) - δ / (n : ℝ)) ^ 2)
      - ((x k - m) ^ 2 + ∑ i ∈ E, (x i - m) ^ 2)
      = ((y k - AntiCollapse.mean y) ^ 2 - (x k - m) ^ 2)
        + ∑ i ∈ E, (((x i - m) - δ / (n : ℝ)) ^ 2 - (x i - m) ^ 2) := by
    rw [Finset.sum_sub_distrib]
    ring
  have h_goal : ((y k - AntiCollapse.mean y) ^ 2 + ∑ i ∈ E, ((x i - m) - δ / (n : ℝ)) ^ 2)
      - ((x k - m) ^ 2 + ∑ i ∈ E, (x i - m) ^ 2)
      = 2 * δ * (x k - m) + δ ^ 2 * (((n : ℝ) - 1) / (n : ℝ)) := by
    rw [h_rearr, h_yk_sq_diff, h_sum_exp, h_card_erase]
    field_simp [hN]
    ring
  have h_split_y : ∑ i : Fin n, (y i - AntiCollapse.mean y) ^ 2
      = (y k - AntiCollapse.mean y) ^ 2 + ∑ i ∈ E, (y i - AntiCollapse.mean y) ^ 2 := by
    rw [sum_split h_mem_k]
  have h_sum_erase : ∑ i ∈ E, (y i - AntiCollapse.mean y) ^ 2
      = ∑ i ∈ E, ((x i - m) - δ / (n : ℝ)) ^ 2 := by
    apply Finset.sum_congr rfl
    intro i hi
    rw [h_yi i hi]
  have h_split_x : ∑ i : Fin n, (x i - m) ^ 2
      = (x k - m) ^ 2 + ∑ i ∈ E, (x i - m) ^ 2 := by
    rw [sum_split h_mem_k]
  have h_var : AntiCollapse.variance y - AntiCollapse.variance x
      = ((∑ i : Fin n, (y i - AntiCollapse.mean y) ^ 2) - (∑ i : Fin n, (x i - m) ^ 2)) / (n : ℝ) := by
    simp [AntiCollapse.variance, hm, hy]
    ring
  rw [h_var, h_split_y, h_sum_erase, h_split_x, h_goal]
  field_simp [hN]

/-- **推论 B2'（O(1/n) 稳定性界）**：|Δvariance| ≤ (|δ|/n)·(2|x_k − x̄| + |δ|)，随 n 增大按 1/n 衰减。 -/
theorem variance_stability_bound (x : Fin n → ℝ) (k : Fin n) (δ : ℝ) (hn : n ≠ 0) :
    |AntiCollapse.variance (updateAt x k δ) - AntiCollapse.variance x|
    ≤ (|δ| / (n : ℝ)) * (2 * |x k - AntiCollapse.mean x| + |δ|) := by
  set m := AntiCollapse.mean x with hm
  have h_id := variance_bounded_difference x k δ hn
  rw [h_id]
  have hN_pos : 0 < (n : ℝ) := by exact_mod_cast (Nat.pos_of_ne_zero hn)
  have hN_ne : (n : ℝ) ≠ 0 := hN_pos.ne'
  set a : ℝ := (2 * δ / (n : ℝ)) * (x k - m) with ha
  set b : ℝ := δ ^ 2 * (((n : ℝ) - 1) / (n : ℝ) ^ 2) with hb
  have h1 : |a + b| ≤ |a| + |b| := abs_add_le a b
  have ha_abs : |a| = (2 * |δ| / (n : ℝ)) * |x k - m| := by
    rw [ha, abs_mul, abs_div, abs_mul]
    rw [abs_of_pos hN_pos]
    have h2 : |(2 : ℝ)| = 2 := by norm_num
    rw [h2]
  have h_n_ge1 : 1 ≤ n := Nat.succ_le_of_lt (Nat.pos_of_ne_zero hn)
  have h_nonneg : 0 ≤ (n : ℝ) - 1 := by
    have h : 1 ≤ (n : ℝ) := by exact_mod_cast h_n_ge1
    linarith
  have h₂ : |((n : ℝ) - 1) / (n : ℝ) ^ 2| ≤ 1 / (n : ℝ) := by
    have h₃ : |((n : ℝ) - 1) / (n : ℝ) ^ 2| = ((n : ℝ) - 1) / (n : ℝ) ^ 2 := by
      rw [abs_div, abs_of_nonneg h_nonneg, abs_pow, abs_of_pos hN_pos]
    rw [h₃]
    have h₄ : (n : ℝ) - 1 ≤ (n : ℝ) := by linarith
    have h₅ : 0 ≤ (n : ℝ) ^ 2 := by positivity
    have h₆ : ((n : ℝ) - 1) / (n : ℝ) ^ 2 ≤ (n : ℝ) / (n : ℝ) ^ 2 :=
      div_le_div_of_nonneg_right h₄ h₅
    have h₇ : (n : ℝ) / (n : ℝ) ^ 2 = 1 / (n : ℝ) := by field_simp [hN_ne]
    rw [h₇] at h₆
    exact h₆
  have hb_abs : |b| ≤ |δ| ^ 2 / (n : ℝ) := by
    calc
      |b| = |δ| ^ 2 * |((n : ℝ) - 1) / (n : ℝ) ^ 2| := by rw [hb, abs_mul, abs_pow]
      _ ≤ |δ| ^ 2 * (1 / (n : ℝ)) := by gcongr
      _ = |δ| ^ 2 / (n : ℝ) := by ring
  have h_main : |a + b| ≤ (2 * |δ| / (n : ℝ)) * |x k - m| + |δ| ^ 2 / (n : ℝ) := by
    calc
      |a + b| ≤ |a| + |b| := h1
      _ = (2 * |δ| / (n : ℝ)) * |x k - m| + |b| := by rw [ha_abs]
      _ ≤ (2 * |δ| / (n : ℝ)) * |x k - m| + |δ| ^ 2 / (n : ℝ) := by linarith [hb_abs]
  have h_final_eq : (2 * |δ| / (n : ℝ)) * |x k - m| + |δ| ^ 2 / (n : ℝ)
      = (|δ| / (n : ℝ)) * (2 * |x k - m| + |δ|) := by field_simp [hN_ne]
  have h_m : |a + b| ≤ (|δ| / (n : ℝ)) * (2 * |x k - m| + |δ|) := by
    calc
      |a + b| ≤ (2 * |δ| / (n : ℝ)) * |x k - m| + |δ| ^ 2 / (n : ℝ) := h_main
      _ = (|δ| / (n : ℝ)) * (2 * |x k - m| + |δ|) := h_final_eq
  have h_b' : (δ ^ 2 * ((n : ℝ) - 1)) / (n : ℝ) ^ 2 = b := by
    rw [hb]
    field_simp [hN_ne]
  rw [h_b']
  exact h_m

end AcBufferH
