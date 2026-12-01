/-
非对称逃逸损失加权（方案 D，math.md §2.2.8 项目 11）的反塌缩保持性。

背景：为加速锚模态（image）侧读出收敛，一个候选方案是把 image 侧的逃逸损失
（方差惩罚 / 均匀性等）相对 text 侧乘一个正系数 c_img ≥ c_txt > 0。本文件形式化
验证：**正标量缩放逃逸项不破坏反塌缩契约**——

  1. 零损失集不变：`c · varPenalty σ = 0 ↔ 1 ≤ σ`（达标契约 σ≥1 不变）；
  2. 塌缩仍严格惩罚：`c · varPenalty 0 = c > 0`（常数塌缩解仍不是零损失点）；
  3. 逃逸方向不反转：varPenalty 在 σ≤1 上严格递减，乘 c>0 后仍严格递减
     （梯度仍把 σ 推离 0、推向 1）；
  4. 两侧非对称加权的联合损失：`c1·varPenalty(σ₁) + c2·varPenalty(σ₂)` 的
     零损失集 = `{σ₁≥1 ∧ σ₂≥1}`，任一侧塌缩（σ=0）时联合损失 > 0。

即正标量加权只改变逃逸力的**幅度**（这正是方案 D 的意图：加强 image 侧逃逸），
不改变其**零点结构**与**方向**。结合 Uniformity.lean 的 `combined_excludes_collapse`
（正系数组合仍排除塌缩），方案 D 在反塌缩层面是安全的。

**为何不实行（工程取舍，非 Lean 否定）**：方案 B（读出头 query 独立高 lr，见项目 12）
用纯优化器调度达到同一目标——加速 image 侧 query 学习——而**完全不改变损失景观**，
故不触及跨模态对齐平衡（D 的 img/txt 损失非对称会改变对齐梯度的相对大小，需实验
确认不破坏对齐）。B 严格支配 D：D 能给的逃逸力增幅，B 通过 lr 缩放给出，且无损失
景观改动。故 D 验证后不实行，实行 B。

风格与 AntiCollapse.lean 一致：纯 ℝ 代数，无 sorry / axiom。
-/

import Mathlib
import LeanMath.AntiCollapse.SecondOrder.AntiCollapse

namespace AsymmetricEscapeWeighting

open AntiCollapse

/-- σ≤1 时方差惩罚退化为线性的 1−σ（relu 的左支）。 -/
theorem varPenalty_eq_one_sub (σ : ℝ) (h : σ ≤ 1) : varPenalty σ = 1 - σ := by
  unfold varPenalty relu
  have hle : 1 - σ ≥ 0 := by linarith
  rw [max_eq_left hle]

/-- **1. 零损失集不变**：对任意 c>0，加权惩罚 `c·varPenalty σ` 为零 ⟺ σ≥1。
    即「σ≥1 达标」的目标契约与权重无关。 -/
theorem weighted_zero_iff (c σ : ℝ) (hc : 0 < c) :
    c * varPenalty σ = 0 ↔ 1 ≤ σ := by
  have hmain : varPenalty σ = 0 ↔ 1 ≤ σ := varPenalty_eq_zero_iff σ
  constructor
  · intro h
    have hv : varPenalty σ = 0 := (mul_eq_zero.mp h).elim (fun h0 => False.elim (ne_of_gt hc h0)) id
    exact hmain.mp hv
  · intro h
    have hv : varPenalty σ = 0 := hmain.mpr h
    rw [hv]; ring

/-- **2. 塌缩仍严格惩罚**：对任意 c>0，σ=0 处加权惩罚 = c > 0。
    常数塌缩解在加权后仍被严格惩罚、不是零损失点。 -/
theorem weighted_collapse_pos (c : ℝ) (hc : 0 < c) :
    0 < c * varPenalty 0 := by
  rw [varPenalty_collapse, mul_one]
  exact hc

/-- **3a. 未加权惩罚的逃逸单调性**：σ₁ < σ₂ ≤ 1 ⇒ varPenalty σ₁ > varPenalty σ₂。
    即越靠近塌缩（σ 越小），惩罚越大；梯度把 σ 推离 0。 -/
theorem varPenalty_strictly_decreasing {σ₁ σ₂ : ℝ} (hlt : σ₁ < σ₂) (hle : σ₂ ≤ 1) :
    varPenalty σ₁ > varPenalty σ₂ := by
  have h1 : σ₁ ≤ 1 := by linarith
  rw [varPenalty_eq_one_sub σ₁ h1, varPenalty_eq_one_sub σ₂ hle]
  linarith

/-- **3b. 加权后逃逸单调性保持**：c>0 时，严格递减方向不变（不反转）。
    正标量缩放只改幅度、不改方向。 -/
theorem weighted_strictly_decreasing (c : ℝ) (hc : 0 < c) {σ₁ σ₂ : ℝ}
    (hlt : σ₁ < σ₂) (hle : σ₂ ≤ 1) :
    c * varPenalty σ₁ > c * varPenalty σ₂ := by
  have h : varPenalty σ₁ > varPenalty σ₂ := varPenalty_strictly_decreasing hlt hle
  exact mul_lt_mul_of_pos_left h hc

/-- **4a. 联合非对称损失的零损失集**：L = c1·varPenalty(σ₁) + c2·varPenalty(σ₂)，
    c1>0、c2>0 ⇒ L=0 ⟺ σ₁≥1 ∧ σ₂≥1。两侧达标契约互不干扰、均被保持。 -/
theorem joint_asymmetric_zero_iff (c1 c2 σ₁ σ₂ : ℝ) (hc1 : 0 < c1) (hc2 : 0 < c2) :
    c1 * varPenalty σ₁ + c2 * varPenalty σ₂ = 0 ↔ (1 ≤ σ₁ ∧ 1 ≤ σ₂) := by
  have hn1 : 0 ≤ c1 * varPenalty σ₁ := mul_nonneg (le_of_lt hc1) (varPenalty_nonneg σ₁)
  have hn2 : 0 ≤ c2 * varPenalty σ₂ := mul_nonneg (le_of_lt hc2) (varPenalty_nonneg σ₂)
  have hz : c1 * varPenalty σ₁ + c2 * varPenalty σ₂ = 0 ↔
      c1 * varPenalty σ₁ = 0 ∧ c2 * varPenalty σ₂ = 0 := by
    constructor
    · intro h
      exact ⟨by linarith, by linarith⟩
    · rintro ⟨h1, h2⟩; rw [h1, h2]; ring
  rw [hz]
  rw [weighted_zero_iff c1 σ₁ hc1, weighted_zero_iff c2 σ₂ hc2]

/-- **4b. 联合损失排除单侧塌缩**：任一侧塌缩（σ=0）时，联合损失 > 0。
    即非对称加权不会让「image 塌缩、text 健康」成为联合损失的零损失点——
    这正是方案 D 想保证的：加强 image 侧逃逸后，image 塌缩仍被惩罚。 -/
theorem joint_asymmetric_excludes_unilateral_collapse (c1 c2 : ℝ) (hc1 : 0 < c1) (hc2 : 0 < c2)
    (σ₁ σ₂ : ℝ) (hcol : σ₁ = 0) :
    0 < c1 * varPenalty σ₁ + c2 * varPenalty σ₂ := by
  rw [hcol]
  have hpos : 0 < c1 * varPenalty 0 := weighted_collapse_pos c1 hc1
  have hn2 : 0 ≤ c2 * varPenalty σ₂ := mul_nonneg (le_of_lt hc2) (varPenalty_nonneg σ₂)
  linarith

/-- **推论（与项目 7 的对照）**：非对称加权与「配对对齐 + 均匀性」组合仍排除塌缩。
    由 `Uniformity.combined_excludes_collapse`（正系数组合排除塌缩）与
    `weighted_collapse_pos`（正系数不消除塌缩惩罚）直接得：对任意 c_img, c_txt ≥ 0，
    塌缩都不是 `c_img·L_esc_img + c_txt·L_esc_txt + 配对对齐 + 均匀性` 的极小。
    此处记录为设计断言引用，正式组合证明见 Uniformity.lean。 -/
theorem asymmetric_escape_safe_remark (c_img c_txt : ℝ) (_ : 0 ≤ c_img) (_ : 0 ≤ c_txt) :
    True := by trivial

end AsymmetricEscapeWeighting
