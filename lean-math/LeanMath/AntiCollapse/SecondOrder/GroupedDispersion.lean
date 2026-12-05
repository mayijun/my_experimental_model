import Mathlib
import LeanMath.AntiCollapse.SecondOrder.CumulativeMemory
import LeanMath.AntiCollapse.SecondOrder.FiniteSampleGeometry

/-! # 分组离差的合并、梯度与目标相容性

对应 `math/dev.md` §2.2.14.25（M25）。本文件只处理有限样本实数代数与一阶方向
展开，不证明概率期望、训练收敛、编码器参数梯度非零或任何小 batch 收益。

模型同时支持变长序列：`N g` 是第 `g` 条序列的有效 token 数，`x g i` 是第 `i` 个
token 向量。block 是序列集合 `Finset (Fin G)`，因此同一序列必须完整属于一个块；
跨 microbatch 截断的序列不能直接使用这里的 `W` 可加性。
-/

namespace GroupedDispersion

open BigOperators Finset Matrix

noncomputable section

/-! ## 1. 组均值、within/between 与总离差 -/

/-- 有限序列集合的 token 总数；在加权组间公式中也是组权重之和。 -/
def totalN {G : ℕ} (N : Fin G → ℕ) (s : Finset (Fin G)) : ℝ :=
  ∑ g ∈ s, (N g : ℝ)

/-- 第 `g` 条序列的逐维 token 均值。 -/
def groupMean {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ) (g : Fin G) (p : Fin d) : ℝ :=
  (∑ i : Fin (N g), x g i p) / (N g : ℝ)

/-- 第 `g` 条序列自身的未缩放中心化 Gram。 -/
def groupGram {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ) (g : Fin G) (p q : Fin d) : ℝ :=
  ∑ i : Fin (N g), (x g i p - groupMean x g p) * (x g i q - groupMean x g q)

/-- 序列集合 `s` 的 within Gram：各完整序列内部 Gram 之和。 -/
def within {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ) (s : Finset (Fin G)) (p q : Fin d) : ℝ :=
  ∑ g ∈ s, groupGram x g p q

/-- 给定每组均值 `μ g` 后，集合 `s` 的 token 加权全局均值。 -/
def blockMean {G d : ℕ} (N : Fin G → ℕ)
    (s : Finset (Fin G)) (μ : Fin G → Fin d → ℝ) (p : Fin d) : ℝ :=
  (∑ g ∈ s, (N g : ℝ) * μ g p) / totalN N s

/-- 相对任意共同中心 `c` 的组间加权离差。 -/
def betweenAt {G d : ℕ} (N : Fin G → ℕ)
    (s : Finset (Fin G)) (μ : Fin G → Fin d → ℝ) (c : Fin d → ℝ) (p q : Fin d) : ℝ :=
  ∑ g ∈ s, (N g : ℝ) * (μ g p - c p) * (μ g q - c q)

/-- 相对集合 `s` 自身加权均值的 between Gram。 -/
def between {G d : ℕ} (N : Fin G → ℕ)
    (s : Finset (Fin G)) (μ : Fin G → Fin d → ℝ) (p q : Fin d) : ℝ :=
  betweenAt N s μ (fun r => blockMean N s μ r) p q

/-- 相对任意共同中心 `c` 的全部 token 双线性离差。 -/
def totalAt {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ)
    (s : Finset (Fin G)) (c : Fin d → ℝ) (p q : Fin d) : ℝ :=
  ∑ g ∈ s, ∑ i : Fin (N g), (x g i p - c p) * (x g i q - c q)

/-- 每组均值相对该组均值的逐坐标残差和为零；这是组内交叉项消失的来源。 -/
theorem group_residual_sum_zero {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ)
    (g : Fin G) (hg : 0 < N g) (p : Fin d) :
    ∑ i : Fin (N g), (x g i p - groupMean x g p) = 0 := by
  have hne : (Finset.univ : Finset (Fin (N g))).Nonempty :=
    ⟨⟨0, hg⟩, Finset.mem_univ _⟩
  have h := AcBufferH.residual_sum_zero (Finset.univ : Finset (Fin (N g)))
    (fun i => x g i p) hne
  simpa [groupMean, AcBufferH.meanOn] using h

/-- 加权组均值的加权残差和为零。 -/
theorem weighted_residual_sum_zero {G d : ℕ} {N : Fin G → ℕ}
    (s : Finset (Fin G)) (μ : Fin G → Fin d → ℝ)
    (hs : 0 < totalN N s) (p : Fin d) :
    ∑ g ∈ s, (N g : ℝ) * (μ g p - blockMean N s μ p) = 0 := by
  have hN : totalN N s ≠ 0 := ne_of_gt hs
  have hmean : blockMean N s μ p = (∑ g ∈ s, (N g : ℝ) * μ g p) / totalN N s := rfl
  rw [hmean]
  simp_rw [mul_sub]
  rw [Finset.sum_sub_distrib]
  have hsecond : ∑ g ∈ s, (N g : ℝ) * ((∑ g ∈ s, (N g : ℝ) * μ g p) / totalN N s)
      = ∑ g ∈ s, (N g : ℝ) * μ g p := by
    rw [← Finset.sum_mul]
    field_simp [hN]
    unfold totalN
    ring
  rw [hsecond]
  ring

/-- 把组间离差从任意中心 `c` 移到 block 自己的均值，交叉项因加权残差为零而消失。 -/
theorem betweenAt_eq_between_add {G d : ℕ} {N : Fin G → ℕ}
    (s : Finset (Fin G)) (μ : Fin G → Fin d → ℝ)
    (hs : 0 < totalN N s) (c : Fin d → ℝ) (p q : Fin d) :
    betweenAt N s μ c p q =
      totalN N s * (blockMean N s μ p - c p) * (blockMean N s μ q - c q)
        + between N s μ p q := by
  have hp := weighted_residual_sum_zero s μ hs p
  have hq := weighted_residual_sum_zero s μ hs q
  have hcross₁ : ∑ g ∈ s, (N g : ℝ) * (μ g p - blockMean N s μ p)
      * (blockMean N s μ q - c q) = 0 := by
    rw [← Finset.sum_mul]
    have : (∑ g ∈ s, (N g : ℝ) * (μ g p - blockMean N s μ p))
        * (blockMean N s μ q - c q) = 0 := by rw [hp]; ring
    simpa [mul_assoc] using this
  have hcross₂ : ∑ g ∈ s, (N g : ℝ) * (blockMean N s μ p - c p)
      * (μ g q - blockMean N s μ q) = 0 := by
    calc
      _ = (blockMean N s μ p - c p)
          * ∑ g ∈ s, (N g : ℝ) * (μ g q - blockMean N s μ q) := by
            rw [Finset.mul_sum]
            apply Finset.sum_congr rfl
            intro g _
            ring
      _ = 0 := by rw [hq]; ring
  unfold betweenAt between
  calc
    ∑ g ∈ s, (N g : ℝ) * (μ g p - c p) * (μ g q - c q)
        = ∑ g ∈ s, ((N g : ℝ) * (μ g p - blockMean N s μ p) * (μ g q - blockMean N s μ q)
          + (N g : ℝ) * (μ g p - blockMean N s μ p) * (blockMean N s μ q - c q)
          + (N g : ℝ) * (blockMean N s μ p - c p) * (μ g q - blockMean N s μ q)
          + (N g : ℝ) * (blockMean N s μ p - c p) * (blockMean N s μ q - c q)) := by
          apply Finset.sum_congr rfl
          intro g _
          ring
    _ = (∑ g ∈ s, (N g : ℝ) * (μ g p - blockMean N s μ p) * (μ g q - blockMean N s μ q))
          + (∑ g ∈ s, (N g : ℝ) * (μ g p - blockMean N s μ p) * (blockMean N s μ q - c q))
          + (∑ g ∈ s, (N g : ℝ) * (blockMean N s μ p - c p) * (μ g q - blockMean N s μ q))
          + ∑ g ∈ s, (N g : ℝ) * (blockMean N s μ p - c p) * (blockMean N s μ q - c q) := by
          rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib]
    _ = between N s μ p q
          + ∑ g ∈ s, (N g : ℝ) * (blockMean N s μ p - c p)
            * (blockMean N s μ q - c q) := by
          rw [hcross₁, hcross₂]
          simp only [add_zero, between, betweenAt]
    _ = totalN N s * (blockMean N s μ p - c p) * (blockMean N s μ q - c q)
          + between N s μ p q := by
          have hlast : ∑ g ∈ s, (N g : ℝ) * (blockMean N s μ p - c p)
              * (blockMean N s μ q - c q)
              = totalN N s * (blockMean N s μ p - c p) * (blockMean N s μ q - c q) := by
            calc
              _ = ∑ g ∈ s, (N g : ℝ)
                  * ((blockMean N s μ p - c p) * (blockMean N s μ q - c q)) := by
                apply Finset.sum_congr rfl
                intro g _
                ring
              _ = (∑ g ∈ s, (N g : ℝ))
                  * ((blockMean N s μ p - c p) * (blockMean N s μ q - c q)) := by
                rw [Finset.sum_mul]
              _ = totalN N s * (blockMean N s μ p - c p)
                  * (blockMean N s μ q - c q) := by
                unfold totalN
                ring
          rw [hlast]
          exact add_comm _ _

/-- **M25.1（双线性版）**：相对全局加权均值的总 token 离差 = within + between。 -/
theorem totalAt_global_eq_within_add_between {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ)
    (s : Finset (Fin G)) (hN : ∀ g ∈ s, 0 < N g)
    (_hs : 0 < totalN N s) (p q : Fin d) :
    totalAt x s (fun r => blockMean N s (groupMean x) r) p q =
      within x s p q + between N s (groupMean x) p q := by
  have hgroup : ∀ g ∈ s,
      ∑ i : Fin (N g), (x g i p - blockMean N s (groupMean x) p)
          * (x g i q - blockMean N s (groupMean x) q)
        = groupGram x g p q
          + (N g : ℝ) * (groupMean x g p - blockMean N s (groupMean x) p)
            * (groupMean x g q - blockMean N s (groupMean x) q) := by
    intro g hg
    have hne : (Finset.univ : Finset (Fin (N g))).Nonempty :=
      ⟨⟨0, hN g hg⟩, Finset.mem_univ _⟩
    have hres := group_residual_sum_zero x g (hN g hg)
    have hresq := group_residual_sum_zero x g (hN g hg) q
    have hshift := CumulativeMemory.sum_mul_shift_center
      (Finset.univ : Finset (Fin (N g))) (fun i => x g i p) (fun i => x g i q)
      (groupMean x g p) (groupMean x g q)
      (blockMean N s (groupMean x) p) (blockMean N s (groupMean x) q)
    simp only [Finset.card_univ, Fintype.card_fin] at hshift
    rw [hres, hresq] at hshift
    simpa [groupGram] using hshift
  unfold totalAt within
  calc
    ∑ g ∈ s, ∑ i : Fin (N g), (x g i p - blockMean N s (groupMean x) p)
        * (x g i q - blockMean N s (groupMean x) q)
        = ∑ g ∈ s, (groupGram x g p q
          + (N g : ℝ) * (groupMean x g p - blockMean N s (groupMean x) p)
            * (groupMean x g q - blockMean N s (groupMean x) q)) := by
          apply Finset.sum_congr rfl
          exact hgroup
    _ = (∑ g ∈ s, groupGram x g p q)
        + ∑ g ∈ s, (N g : ℝ) * (groupMean x g p - blockMean N s (groupMean x) p)
            * (groupMean x g q - blockMean N s (groupMean x) q) := by
          rw [Finset.sum_add_distrib]
    _ = within x s p q + between N s (groupMean x) p q := by
          simp only [within, between, betweenAt]

/-! ## 2. 不相交完整序列块的合并（M25.3–M25.5） -/

/-- `totalN` 对不相交序列集合可加。 -/
theorem totalN_union {G : ℕ} (N : Fin G → ℕ) {s₁ s₂ : Finset (Fin G)}
    (hdisj : Disjoint s₁ s₂) : totalN N (s₁ ∪ s₂) = totalN N s₁ + totalN N s₂ := by
  exact Finset.sum_union hdisj

/-- **M25.3**：完整序列不跨块时，within Gram 直接相加。 -/
theorem within_union {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ) {s₁ s₂ : Finset (Fin G)}
    (hdisj : Disjoint s₁ s₂) (p q : Fin d) :
    within x (s₁ ∪ s₂) p q = within x s₁ p q + within x s₂ p q := by
  exact Finset.sum_union hdisj

/-- 两个非空块的全局均值是按 token 数加权的均值。 -/
theorem blockMean_union {G d : ℕ} {N : Fin G → ℕ}
    {s₁ s₂ : Finset (Fin G)} (hdisj : Disjoint s₁ s₂)
    (h₁ : 0 < totalN N s₁) (h₂ : 0 < totalN N s₂)
    (μ : Fin G → Fin d → ℝ) (p : Fin d) :
    blockMean N (s₁ ∪ s₂) μ p =
      (totalN N s₁ * blockMean N s₁ μ p + totalN N s₂ * blockMean N s₂ μ p)
        / (totalN N s₁ + totalN N s₂) := by
  have h₁ne : totalN N s₁ ≠ 0 := ne_of_gt h₁
  have h₂ne : totalN N s₂ ≠ 0 := ne_of_gt h₂
  have hsum₁ : ∑ g ∈ s₁, (N g : ℝ) * μ g p = totalN N s₁ * blockMean N s₁ μ p := by
    unfold blockMean; field_simp [h₁ne]
  have hsum₂ : ∑ g ∈ s₂, (N g : ℝ) * μ g p = totalN N s₂ * blockMean N s₂ μ p := by
    unfold blockMean; field_simp [h₂ne]
  rw [blockMean, Finset.sum_union hdisj, hsum₁, hsum₂, totalN_union N hdisj]

/-- **M25.5（双线性矩阵元形式）**：两块的 between 合并保留块均值差的 Chan 项。 -/
theorem between_union {G d : ℕ} {N : Fin G → ℕ}
    {s₁ s₂ : Finset (Fin G)} (hdisj : Disjoint s₁ s₂)
    (h₁ : 0 < totalN N s₁) (h₂ : 0 < totalN N s₂)
    (μ : Fin G → Fin d → ℝ) (p q : Fin d) :
    between N (s₁ ∪ s₂) μ p q =
      between N s₁ μ p q + between N s₂ μ p q
        + (totalN N s₁ * totalN N s₂ / (totalN N s₁ + totalN N s₂))
          * (blockMean N s₁ μ p - blockMean N s₂ μ p)
          * (blockMean N s₁ μ q - blockMean N s₂ μ q) := by
  have h₁ne : totalN N s₁ ≠ 0 := ne_of_gt h₁
  have h₂ne : totalN N s₂ ≠ 0 := ne_of_gt h₂
  have hNne : totalN N s₁ + totalN N s₂ ≠ 0 := by positivity
  have hsum : betweenAt N (s₁ ∪ s₂) μ (fun r => blockMean N (s₁ ∪ s₂) μ r) p q
      = betweenAt N s₁ μ (fun r => blockMean N (s₁ ∪ s₂) μ r) p q
        + betweenAt N s₂ μ (fun r => blockMean N (s₁ ∪ s₂) μ r) p q := by
    unfold betweenAt
    rw [Finset.sum_union hdisj]
  rw [between, hsum,
    betweenAt_eq_between_add s₁ μ h₁ (fun r => blockMean N (s₁ ∪ s₂) μ r) p q,
    betweenAt_eq_between_add s₂ μ h₂ (fun r => blockMean N (s₁ ∪ s₂) μ r) p q]
  rw [blockMean_union hdisj h₁ h₂ μ p, blockMean_union hdisj h₁ h₂ μ q]
  field_simp [h₁ne, h₂ne, hNne]
  ring

/-- **M25.4**：总 token 离差的 Chan 合并可由 W/B 合并与 C=W+B 得到。 -/
theorem totalAt_union {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ)
    {s₁ s₂ : Finset (Fin G)} (hdisj : Disjoint s₁ s₂)
    (hN : ∀ g ∈ s₁ ∪ s₂, 0 < N g)
    (h₁ : 0 < totalN N s₁) (h₂ : 0 < totalN N s₂) (p q : Fin d) :
    totalAt x (s₁ ∪ s₂) (fun r => blockMean N (s₁ ∪ s₂) (groupMean x) r) p q =
      totalAt x s₁ (fun r => blockMean N s₁ (groupMean x) r) p q
      + totalAt x s₂ (fun r => blockMean N s₂ (groupMean x) r) p q
      + (totalN N s₁ * totalN N s₂ / (totalN N s₁ + totalN N s₂))
        * (blockMean N s₁ (groupMean x) p - blockMean N s₂ (groupMean x) p)
        * (blockMean N s₁ (groupMean x) q - blockMean N s₂ (groupMean x) q) := by
  have hN₁ : ∀ g ∈ s₁, 0 < N g := fun g hg => hN g (Finset.mem_union_left s₂ hg)
  have hN₂ : ∀ g ∈ s₂, 0 < N g := fun g hg => hN g (Finset.mem_union_right s₁ hg)
  have hUnion : 0 < totalN N (s₁ ∪ s₂) := by rw [totalN_union N hdisj]; linarith
  rw [totalAt_global_eq_within_add_between x (s₁ ∪ s₂) hN hUnion p q,
    totalAt_global_eq_within_add_between x s₁ hN₁ h₁ p q,
    totalAt_global_eq_within_add_between x s₂ hN₂ h₂ p q,
    within_union x hdisj p q, between_union hdisj h₁ h₂ (groupMean x) p q]
  ring

/-! ## 3. 当前块的一阶方向导数（M25.15–M25.18） -/

/-- 沿速度场 `v` 的线性扰动路径；`t=0` 即原表示。 -/
def tokenPath {G d : ℕ} {N : Fin G → ℕ}
    (x v : (g : Fin G) → Fin (N g) → Fin d → ℝ)
    (t : ℝ) (g : Fin G) (i : Fin (N g)) (p : Fin d) : ℝ :=
  x g i p + t * v g i p

theorem groupMean_path {G d : ℕ} {N : Fin G → ℕ}
    (x v : (g : Fin G) → Fin (N g) → Fin d → ℝ)
    (t : ℝ) (g : Fin G) (p : Fin d) :
    groupMean (tokenPath x v t) g p = groupMean x g p + t * groupMean v g p := by
  unfold groupMean
  simp only [tokenPath]
  have hsum : ∑ i : Fin (N g), t * v g i p = t * ∑ i : Fin (N g), v g i p :=
    (Finset.mul_sum Finset.univ (fun i => v g i p) t).symm
  rw [Finset.sum_add_distrib, hsum]
  ring

theorem blockMean_groupMean_path {G d : ℕ} {N : Fin G → ℕ}
    (x v : (g : Fin G) → Fin (N g) → Fin d → ℝ)
    (s : Finset (Fin G)) (t : ℝ) (p : Fin d) :
    blockMean N s (groupMean (tokenPath x v t)) p =
      blockMean N s (groupMean x) p + t * blockMean N s (groupMean v) p := by
  unfold blockMean
  simp only [groupMean_path, mul_add, Finset.sum_add_distrib]
  have hsum : ∑ g ∈ s, (N g : ℝ) * (t * groupMean v g p)
      = t * ∑ g ∈ s, (N g : ℝ) * groupMean v g p := by
    calc
      _ = ∑ g ∈ s, t * ((N g : ℝ) * groupMean v g p) := by
        apply Finset.sum_congr rfl
        intro g _
        ring
      _ = t * ∑ g ∈ s, (N g : ℝ) * groupMean v g p :=
        (Finset.mul_sum s (fun g => (N g : ℝ) * groupMean v g p) t).symm
  rw [hsum]
  ring

/-- 二次乘积在 `t=0` 的导数；用于展开中心化 Gram，而不要求均值是独立变量。 -/
theorem hasDerivAt_centered_product_zero (r a s b : ℝ) :
    HasDerivAt (fun t : ℝ => (r + t * a) * (s + t * b)) (a * s + r * b) 0 := by
  have hid : HasDerivAt (fun t : ℝ => t) 1 0 := hasDerivAt_id 0
  have h₁ : HasDerivAt (fun t : ℝ => r + t * a) a 0 := by
    convert (hasDerivAt_const (0 : ℝ) r).add (hid.mul_const a) using 1
    · ring
  have h₂ : HasDerivAt (fun t : ℝ => s + t * b) b 0 := by
    convert (hasDerivAt_const (0 : ℝ) s).add (hid.mul_const b) using 1
    · ring
  convert h₁.mul h₂ using 1
  · ring

/-- **M25.15 的 within 部分**：所有组均值随同一路径变化时，`W_pq` 的方向导数。 -/
theorem within_hasDerivAt {G d : ℕ} {N : Fin G → ℕ}
    (x v : (g : Fin G) → Fin (N g) → Fin d → ℝ)
    (s : Finset (Fin G)) (p q : Fin d) :
    HasDerivAt (fun t : ℝ => within (tokenPath x v t) s p q)
      (∑ g ∈ s, ∑ i : Fin (N g),
        ((v g i p - groupMean v g p) * (x g i q - groupMean x g q)
          + (x g i p - groupMean x g p) * (v g i q - groupMean v g q))) 0 := by
  have hg : ∀ g ∈ s, HasDerivAt
      (fun t : ℝ => groupGram (tokenPath x v t) g p q)
      (∑ i : Fin (N g),
        ((v g i p - groupMean v g p) * (x g i q - groupMean x g q)
          + (x g i p - groupMean x g p) * (v g i q - groupMean v g q))) 0 := by
    intro g _
    have hi : ∀ i ∈ (Finset.univ : Finset (Fin (N g))), HasDerivAt
        (fun t : ℝ => (tokenPath x v t g i p - groupMean (tokenPath x v t) g p)
          * (tokenPath x v t g i q - groupMean (tokenPath x v t) g q))
        ((v g i p - groupMean v g p) * (x g i q - groupMean x g q)
          + (x g i p - groupMean x g p) * (v g i q - groupMean v g q)) 0 := by
      intro i _
      have heq : (fun t : ℝ =>
          (tokenPath x v t g i p - groupMean (tokenPath x v t) g p)
            * (tokenPath x v t g i q - groupMean (tokenPath x v t) g q))
          = fun t : ℝ => ((x g i p - groupMean x g p)
              + t * (v g i p - groupMean v g p))
            * ((x g i q - groupMean x g q)
              + t * (v g i q - groupMean v g q)) := by
        funext t
        rw [groupMean_path, groupMean_path]
        simp only [tokenPath]
        ring
      rw [heq]
      exact hasDerivAt_centered_product_zero _ _ _ _
    convert HasDerivAt.sum hi using 1
    · funext t
      simp [groupGram]
  convert HasDerivAt.sum hg using 1
  · funext t
    simp [within]

/-- **M25.15 的 between 部分**：组均值和全局均值都随路径变化时，`B_pq` 的导数。 -/
theorem between_hasDerivAt {G d : ℕ} {N : Fin G → ℕ}
    (x v : (g : Fin G) → Fin (N g) → Fin d → ℝ)
    (s : Finset (Fin G)) (p q : Fin d) :
    HasDerivAt (fun t : ℝ => between N s (groupMean (tokenPath x v t)) p q)
      (∑ g ∈ s, (N g : ℝ) *
        ((groupMean v g p - blockMean N s (groupMean v) p)
            * (groupMean x g q - blockMean N s (groupMean x) q)
          + (groupMean x g p - blockMean N s (groupMean x) p)
            * (groupMean v g q - blockMean N s (groupMean v) q))) 0 := by
  have hg : ∀ g ∈ s, HasDerivAt
      (fun t : ℝ => (N g : ℝ)
        * (groupMean (tokenPath x v t) g p
            - blockMean N s (groupMean (tokenPath x v t)) p)
        * (groupMean (tokenPath x v t) g q
            - blockMean N s (groupMean (tokenPath x v t)) q))
      ((N g : ℝ) *
        ((groupMean v g p - blockMean N s (groupMean v) p)
            * (groupMean x g q - blockMean N s (groupMean x) q)
          + (groupMean x g p - blockMean N s (groupMean x) p)
            * (groupMean v g q - blockMean N s (groupMean v) q))) 0 := by
    intro g _
    have heq : (fun t : ℝ => (N g : ℝ)
        * (groupMean (tokenPath x v t) g p
            - blockMean N s (groupMean (tokenPath x v t)) p)
        * (groupMean (tokenPath x v t) g q
            - blockMean N s (groupMean (tokenPath x v t)) q))
        = fun t : ℝ => (N g : ℝ)
          * ((groupMean x g p - blockMean N s (groupMean x) p)
              + t * (groupMean v g p - blockMean N s (groupMean v) p))
          * ((groupMean x g q - blockMean N s (groupMean x) q)
              + t * (groupMean v g q - blockMean N s (groupMean v) q)) := by
      funext t
      rw [groupMean_path, groupMean_path, blockMean_groupMean_path,
        blockMean_groupMean_path]
      ring
    rw [heq]
    have hbase := hasDerivAt_centered_product_zero
      (groupMean x g p - blockMean N s (groupMean x) p)
      (groupMean v g p - blockMean N s (groupMean v) p)
      (groupMean x g q - blockMean N s (groupMean x) q)
      (groupMean v g q - blockMean N s (groupMean v) q)
    simpa [mul_assoc] using hbase.const_mul (N g : ℝ)
  convert HasDerivAt.sum hg using 1
  · funext t
    simp [between, betweenAt]

/-- 固定矩阵系数的一般 W/B 组合损失。`A_W,A_B` 不必对称；若对称，可按正文
把逐坐标导数整理为 `2 A_W r` 与 `2 A_B y` 的内积。 -/
def dispersionLoss {G d : ℕ} {N : Fin G → ℕ}
    (AW AB : Matrix (Fin d) (Fin d) ℝ)
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ)
    (s : Finset (Fin G)) : ℝ :=
  ∑ p : Fin d, ∑ q : Fin d,
    (AW p q * within x s p q + AB p q * between N s (groupMean x) p q)

/-- **M25.15 的链式法则版本**：固定系数矩阵时，组合损失的方向导数存在，且等于
各 `W_pq/B_pq` 方向导数的线性组合。这里不把该标量方向导数冒充完整参数梯度非零。 -/
theorem dispersionLoss_hasDerivAt {G d : ℕ} {N : Fin G → ℕ}
    (AW AB : Matrix (Fin d) (Fin d) ℝ)
    (x v : (g : Fin G) → Fin (N g) → Fin d → ℝ)
    (s : Finset (Fin G)) :
    HasDerivAt (fun t : ℝ => dispersionLoss AW AB (tokenPath x v t) s)
      (∑ p : Fin d, ∑ q : Fin d,
        (AW p q * (∑ g ∈ s, ∑ i : Fin (N g),
          ((v g i p - groupMean v g p) * (x g i q - groupMean x g q)
            + (x g i p - groupMean x g p) * (v g i q - groupMean v g q)))
        + AB p q * (∑ g ∈ s, (N g : ℝ) *
          ((groupMean v g p - blockMean N s (groupMean v) p)
              * (groupMean x g q - blockMean N s (groupMean x) q)
            + (groupMean x g p - blockMean N s (groupMean x) p)
              * (groupMean v g q - blockMean N s (groupMean v) q))))) 0 := by
  have hq : ∀ p q : Fin d, HasDerivAt
      (fun t : ℝ => AW p q * within (tokenPath x v t) s p q
        + AB p q * between N s (groupMean (tokenPath x v t)) p q)
      (AW p q * (∑ g ∈ s, ∑ i : Fin (N g),
          ((v g i p - groupMean v g p) * (x g i q - groupMean x g q)
            + (x g i p - groupMean x g p) * (v g i q - groupMean v g q)))
        + AB p q * (∑ g ∈ s, (N g : ℝ) *
          ((groupMean v g p - blockMean N s (groupMean v) p)
              * (groupMean x g q - blockMean N s (groupMean x) q)
            + (groupMean x g p - blockMean N s (groupMean x) p)
              * (groupMean v g q - blockMean N s (groupMean v) q)))) 0 := by
    intro p q
    exact ((within_hasDerivAt x v s p q).const_mul (AW p q)).add
      ((between_hasDerivAt x v s p q).const_mul (AB p q))
  have hp : ∀ p : Fin d, HasDerivAt
      (fun t : ℝ => ∑ q : Fin d,
        (AW p q * within (tokenPath x v t) s p q
          + AB p q * between N s (groupMean (tokenPath x v t)) p q))
      (∑ q : Fin d,
        (AW p q * (∑ g ∈ s, ∑ i : Fin (N g),
          ((v g i p - groupMean v g p) * (x g i q - groupMean x g q)
            + (x g i p - groupMean x g p) * (v g i q - groupMean v g q)))
        + AB p q * (∑ g ∈ s, (N g : ℝ) *
          ((groupMean v g p - blockMean N s (groupMean v) p)
              * (groupMean x g q - blockMean N s (groupMean x) q)
            + (groupMean x g p - blockMean N s (groupMean x) p)
              * (groupMean v g q - blockMean N s (groupMean v) q))))) 0 := by
    intro p
    convert HasDerivAt.sum (u := Finset.univ) (fun q _ => hq p q) using 1
    · funext t
      simp only [Finset.sum_apply]
  convert HasDerivAt.sum (u := Finset.univ) (fun p _ => hp p) using 1
  · funext t
    simp [dispersionLoss, Finset.sum_apply]

/-- 矩阵向量乘的显式坐标形式，用于陈述正交性。 -/
def matVec {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) (r : Fin d → ℝ) : Fin d → ℝ :=
  fun p => ∑ q : Fin d, A p q * r q

/-- **M25.16**：within 残差经任意固定矩阵映射后，与组均值方向在所有 token 上的
点积总和为零。注意这只是当前 token 欧氏空间的正交性，不是参数空间正交。 -/
theorem within_between_direction_cross_sum_zero {G d : ℕ} {N : Fin G → ℕ}
    (AW AB : Matrix (Fin d) (Fin d) ℝ)
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ)
    (s : Finset (Fin G)) (hN : ∀ g ∈ s, 0 < N g) :
    ∑ g ∈ s, ∑ i : Fin (N g),
      ∑ p : Fin d,
        matVec AW (fun q => x g i q - groupMean x g q) p
        * matVec AB (fun q => groupMean x g q - blockMean N s (groupMean x) q) p = 0 := by
  have hg : ∀ g ∈ s, ∑ i : Fin (N g),
      ∑ p : Fin d,
        matVec AW (fun q => x g i q - groupMean x g q) p
        * matVec AB (fun q => groupMean x g q - blockMean N s (groupMean x) q) p = 0 := by
    intro g hg
    have hres : ∀ q : Fin d, ∑ i : Fin (N g), (x g i q - groupMean x g q) = 0 :=
      group_residual_sum_zero x g (hN g hg)
    calc
      _ = ∑ p : Fin d,
          (∑ i : Fin (N g), matVec AW (fun q => x g i q - groupMean x g q) p)
          * matVec AB (fun q => groupMean x g q - blockMean N s (groupMean x) q) p := by
            simp only [matVec]
            simp_rw [Finset.sum_mul]
            rw [Finset.sum_comm]
      _ = 0 := by
            have hzero : ∀ p : Fin d,
                ∑ i : Fin (N g), matVec AW (fun q => x g i q - groupMean x g q) p = 0 := by
              intro p
              simp only [matVec]
              rw [Finset.sum_comm]
              apply Finset.sum_eq_zero
              intro q _
              rw [← Finset.mul_sum, hres q]
              ring
            simp [hzero]
  rw [Finset.sum_eq_zero hg]

/-- **M25.18 的常数点边界**：所有 token 都是同一向量 `c` 时，within 的一阶方向
导数为零；历史矩阵系数不能改变这个事实。 -/
theorem constant_within_deriv_zero {G d : ℕ} {N : Fin G → ℕ}
    (v : (g : Fin G) → Fin (N g) → Fin d → ℝ)
    (s : Finset (Fin G)) (hN : ∀ g ∈ s, 0 < N g)
    (c : Fin d → ℝ) (p q : Fin d) :
    HasDerivAt
      (fun t : ℝ => within (tokenPath (fun _ _ r => c r) v t) s p q) 0 0 := by
  convert within_hasDerivAt (fun _ _ r => c r) v s p q using 1
  have hmean : ∀ g ∈ s, groupMean (N := N) (fun _ _ r => c r) g = c := by
    intro g hg
    funext r
    have hn : (N g : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt (hN g hg))
    simp [groupMean, Finset.sum_const, hn]
  symm
  apply Finset.sum_eq_zero
  intro g hg
  apply Finset.sum_eq_zero
  intro i _
  rw [congrFun (hmean g hg) q, congrFun (hmean g hg) p]
  ring

/-- **M25.15 的 between 常数点边界**：所有组均值相同，故组间一阶方向导数为零。 -/
theorem constant_between_deriv_zero {G d : ℕ} {N : Fin G → ℕ}
    (v : (g : Fin G) → Fin (N g) → Fin d → ℝ)
    (s : Finset (Fin G)) (hN : ∀ g ∈ s, 0 < N g)
    (hs : 0 < totalN N s) (c : Fin d → ℝ) (p q : Fin d) :
    HasDerivAt
      (fun t : ℝ => between N s
        (groupMean (tokenPath (fun _ _ r => c r) v t)) p q) 0 0 := by
  convert between_hasDerivAt (fun _ _ r => c r) v s p q using 1
  have hmean : ∀ g ∈ s, groupMean (N := N) (fun _ _ r => c r) g = c := by
    intro g hg
    funext r
    have hn : (N g : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt (hN g hg))
    simp [groupMean, Finset.sum_const, hn]
  have hblock : blockMean N s (groupMean (N := N) (fun _ _ r => c r)) = c := by
    funext r
    have hsum : ∑ g ∈ s, (N g : ℝ) * groupMean (N := N) (fun _ _ r => c r) g r
        = totalN N s * c r := by
      calc
        _ = ∑ g ∈ s, (N g : ℝ) * c r := by
          apply Finset.sum_congr rfl
          intro g hg
          rw [congrFun (hmean g hg) r]
        _ = totalN N s * c r := by
          unfold totalN
          rw [Finset.sum_mul]
    unfold blockMean
    rw [hsum]
    field_simp [ne_of_gt hs]
  symm
  apply Finset.sum_eq_zero
  intro g hg
  rw [hmean g hg, hblock]
  ring

/-! ## 4. 自由度与归一化恒等式 -/

/-- 标量计数恒等式 `N = (N-G)+(G-1)` 的实数形式。这里用序列集合基数 `s.card`
代替全局 `G`，因此也适用于 block 子集；要求 `s.Nonempty` 以保证 `G≥1`。 -/
theorem degrees_of_freedom_sum {G : ℕ} (N : Fin G → ℕ) (s : Finset (Fin G))
    (hs : s.Nonempty) (hN : ∀ g ∈ s, 0 < N g) :
    totalN N s - 1 = (totalN N s - (s.card : ℝ)) + ((s.card : ℝ) - 1) := by
  have hcard : 1 ≤ s.card := Finset.card_pos.mpr hs
  have hNi : ∀ g ∈ s, 1 ≤ N g := fun g hg => Nat.succ_le_of_lt (hN g hg)
  have hsc : (s.card : ℝ) ≤ totalN N s := by
    have h : ∑ g ∈ s, (1 : ℝ) ≤ ∑ g ∈ s, (N g : ℝ) := by
      apply Finset.sum_le_sum
      intro g hg
      exact_mod_cast hNi g hg
    simpa [totalN] using h
  ring

/-- **M25.10**：无偏口径下，总离差是 within/between 按自由度的加权平均。 -/
theorem normalized_total_eq_weighted {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ)
    (s : Finset (Fin G)) (_hs : s.Nonempty)
    (hN : ∀ g ∈ s, 0 < N g) (hPos : 0 < totalN N s)
    (hC : totalN N s - 1 ≠ 0)
    (hW : totalN N s - (s.card : ℝ) ≠ 0)
    (hB : (s.card : ℝ) - 1 ≠ 0) (p q : Fin d) :
    totalAt x s (fun r => blockMean N s (groupMean x) r) p q
        / (totalN N s - 1) =
      ((totalN N s - (s.card : ℝ))
          * (within x s p q / (totalN N s - (s.card : ℝ)))
        + ((s.card : ℝ) - 1) * (between N s (groupMean x) p q / ((s.card : ℝ) - 1)))
      / (totalN N s - 1) := by
  rw [totalAt_global_eq_within_add_between x s hN hPos p q]
  field_simp [hC, hW, hB]

/-! ## 5. 秩界与各向同性目标的样本条件（M25.2） -/

/-- 将一条序列的 within Gram 视为 `d×d` 矩阵。 -/
def withinMatrix {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ) (g : Fin G) :
    Matrix (Fin d) (Fin d) ℝ :=
  fun p q => groupGram x g p q

/-- 整个 block 的 within Gram 矩阵。 -/
def withinFullMatrix {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ) (s : Finset (Fin G)) :
    Matrix (Fin d) (Fin d) ℝ :=
  fun p q => within x s p q

/-- 已有协方差函数的显式矩阵包装。 -/
def covMatrixFull {n d : ℕ} (x : Fin n → Fin d → ℝ) :
    Matrix (Fin d) (Fin d) ℝ :=
  AntiCollapseRedundancy.covMatrix x

/-- `groupGram` 与已有 `covMatrix` 的分子相同，只差总体归一化因子 `1/n`。 -/
theorem groupGram_eq_n_mul_covMatrix {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ)
    (g : Fin G) (hg : 0 < N g) (p q : Fin d) :
    groupGram x g p q =
      (N g : ℝ) * AntiCollapseRedundancy.covMatrix (x g) p q := by
  unfold groupGram AntiCollapseRedundancy.covMatrix
  have hn : (N g : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hg)
  have hsum : ∑ i : Fin (N g), (x g i p - groupMean x g p)
      * (x g i q - groupMean x g q)
      = (N g : ℝ) * (((∑ i : Fin (N g),
          (x g i p - (∑ j : Fin (N g), x g j p) / (N g : ℝ))
          * (x g i q - (∑ j : Fin (N g), x g j q) / (N g : ℝ))) / (N g : ℝ))) := by
    rw [mul_div_cancel₀ _ hn]
    apply Finset.sum_congr rfl
    intro i _
    congr 2
  exact hsum

/-- 每条序列自身的 Gram 秩至多 `n_g-1`。 -/
theorem groupGram_rank_le_pred {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ)
    (g : Fin G) (hg : 0 < N g) :
    (withinMatrix x g).rank ≤ N g - 1 := by
  have hcov := FiniteSampleGeometry.covariance_rank_le_min (x g) hg
  have hc : covMatrixFull (x g) = (N g : ℝ)⁻¹ • withinMatrix x g := by
    ext p q
    change AntiCollapseRedundancy.covMatrix (x g) p q
      = (N g : ℝ)⁻¹ * groupGram x g p q
    rw [groupGram_eq_n_mul_covMatrix x g hg p q]
    field_simp [ne_of_gt hg]
  have hr : (withinMatrix x g).rank = (covMatrixFull (x g)).rank := by
    have hsmul := Matrix.rank_smul_of_mem_nonZeroDivisors (withinMatrix x g) (c := (N g : ℝ)⁻¹) (by
      exact mem_nonZeroDivisors_of_ne_zero (inv_ne_zero (by exact_mod_cast (ne_of_gt hg))))
    have hceq := congrArg Matrix.rank hc
    exact hsmul.symm.trans hceq.symm
  exact hr ▸ (le_trans hcov (min_le_left _ _))

/-- 非零标量单位阵的秩为 `d`。 -/
theorem rank_scalar_identity (d : ℕ) {q : ℝ} (hq : q ≠ 0) :
    Matrix.rank (q • (1 : Matrix (Fin d) (Fin d) ℝ)) = d := by
  rw [Matrix.rank_smul_of_mem_nonZeroDivisors _
    (mem_nonZeroDivisors_of_ne_zero hq), Matrix.rank_one]
  simp

/-- 单序列 Gram 达到非零各向同性尺度 `qI` 必须有 `d ≤ n_g-1`。 -/
theorem groupGram_isotropic_requires_degrees {G d : ℕ} {N : Fin G → ℕ}
    (x : (g : Fin G) → Fin (N g) → Fin d → ℝ)
    (g : Fin G) (hg : 0 < N g) {q : ℝ} (hq : q ≠ 0)
    (hG : withinMatrix x g = q • (1 : Matrix (Fin d) (Fin d) ℝ)) :
    d ≤ N g - 1 := by
  have hr := groupGram_rank_le_pred x g hg
  rw [hG, rank_scalar_identity d hq] at hr
  exact hr

/-! ## 6. 两个有限 witness：C 健康不蕴含 W/B 健康（M25.9） -/

/-- `G=2,L=2,d=1`：两组内恒定为 `-1,+1`，总 `C/N=1` 而 `W=0`。 -/
def witnessN : Fin 2 → ℕ := fun _ => 2

def constantWithinWitness (g : Fin 2) (_i : Fin 2) (_p : Fin 1) : ℝ :=
  if g = 0 then -1 else 1

theorem constantWithinWitness_within_zero :
    within constantWithinWitness Finset.univ 0 0 = 0 := by
  norm_num [within, groupGram, groupMean, constantWithinWitness, Fin.sum_univ_two]

theorem constantWithinWitness_total_over_N_one :
    totalAt constantWithinWitness Finset.univ
      (fun _ => blockMean witnessN Finset.univ (groupMean constantWithinWitness) 0) 0 0
      / totalN witnessN Finset.univ = 1 := by
  norm_num [totalAt, totalN, blockMean, between, groupMean,
    constantWithinWitness, witnessN, Fin.sum_univ_two]

/-- 两条序列内部均为 `[-1,1]`，组均值都为 0，因此 `B=0` 而总 `C/N=1`。 -/
def zeroBetweenWitness (_g : Fin 2) (i : Fin 2) (_p : Fin 1) : ℝ :=
  if i = 0 then -1 else 1

theorem zeroBetweenWitness_between_zero :
    between witnessN Finset.univ (groupMean zeroBetweenWitness) 0 0 = 0 := by
  norm_num [between, betweenAt, blockMean, groupMean, zeroBetweenWitness,
    witnessN, Fin.sum_univ_two]

theorem zeroBetweenWitness_total_over_N_one :
    totalAt zeroBetweenWitness Finset.univ
      (fun _ => blockMean witnessN Finset.univ (groupMean zeroBetweenWitness) 0) 0 0
      / totalN witnessN Finset.univ = 1 := by
  norm_num [totalAt, totalN, blockMean, groupMean, zeroBetweenWitness,
    witnessN, Fin.sum_univ_two]

end

end GroupedDispersion
