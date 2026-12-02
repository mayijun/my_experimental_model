import LeanMath.InfoTheory.DataProcessing

/-!
# 条件数据处理不等式（有限字母表）

本文件把 [`DataProcessing`](./DataProcessing.lean) 的**边际**数据处理不等式
`I(X; f(Y)) ≤ I(X; Y)` 推广到**条件**形式，以覆盖 `math.md` §8.4 命题 12
（跨模态裁剪的单调占优）。

## 核心结论

在条件独立假设 `X ⫫ C | (Y, Z)`（即 `I(X; C | Y, Z) = 0`，对应 math.md §8.2 式 (51)
`X_m ⫫ X_{m'} | W`，目标 `Y` 决定共同原因 `W`）下，扩大条件集只能缩小残余互信息：

```
I(X; Y | Z, C) ≤ I(X; Y | Z)
```

这正是命题 12 中 `s^cross ≤ s^intra` 的信息论内核（取 `X = x_{m,t}`、`Y` 为目标、
`Z = \tilde x_m`、`C = x_{-m}`）。

## 为何需要条件独立假设

一般地「扩大条件集缩小互信息」并不成立：取 `X, Y` 独立、`C = X ⊕ Y`，则
`I(X;Y) = 0` 但 `I(X;Y|C) = 1`（XOR 反例）。因此必须加上 `X ⫫ C | Y`（或
`X ⫫ C | (Y,Z)`）这一结构前提——它正是多模态「共同原因」建模（式 51）所提供的。

## 证明路线（纯代数 + 已机械化的粗化引理，无测度论）

复用 `condEntropyYX`（= H(X|·)）与 `condEntropyYX_coarsening`（粗化使条件熵不降）：

- 消去条件坐标得到 `H(X|Z,C) ≤ H(X|Z)`，故 `I(X;C|Z) ≥ 0`；
- 链式法则恒等式
  `I(X;Y|Z) − I(X;Y|Z,C) = I(X;C|Z) − I(X;C|Y,Z)`（纯 `ring`）；
- 代入 `I(X;C|Y,Z) = 0`，得 `I(X;Y|Z) − I(X;Y|Z,C) = I(X;C|Z) ≥ 0`。
-/

open scoped BigOperators

namespace Shannon

/-! ## 通用工具：把二元联合的右侧坐标求和掉，是 `condEntropyYX_coarsening` 的投影特例 -/

lemma fiberMerge_proj_right {α β γ : Type*} [Fintype α] [Fintype β] [Fintype γ]
    [DecidableEq α] [DecidableEq β] [DecidableEq γ]
    (p : α × (β × γ) → ℝ) :
    fiberMerge (Prod.fst : (β × γ) → β) p = (fun q : α × β => ∑ c : γ, p (q.1, (q.2, c))) := by
  funext q
  dsimp only [fiberMerge]
  calc
    (∑ b : β × γ, if Prod.fst b = q.2 then p (q.1, b) else 0)
      = ∑ b : β, ∑ c : γ, (if b = q.2 then p (q.1, (b, c)) else 0) := by
        rw [← Finset.univ_product_univ, Finset.sum_product] <;> rfl
    _ = ∑ c : γ, p (q.1, (q.2, c)) := by
        rw [Finset.sum_eq_single q.2]
        · simp
        · intro b' _ hne; simp [hne]
        · simp

/-- 消去右侧坐标使条件熵不降：`H(X | Y, C) ≤ H(X | Y)`。 -/
lemma condEntropyYX_sum_out_right {α β γ : Type*} [Fintype α] [Fintype β] [Fintype γ]
    [DecidableEq α] [DecidableEq β] [DecidableEq γ]
    (p : α × (β × γ) → ℝ) (hp0 : ∀ z, 0 ≤ p z) (hsum : ∑ z, p z = 1) :
    condEntropyYX p ≤ condEntropyYX (fun q : α × β => ∑ c : γ, p (q.1, (q.2, c))) := by
  rw [← fiberMerge_proj_right p]
  exact condEntropyYX_coarsening (Prod.fst : (β × γ) → β) p hp0 hsum

/-! ## 三变量条件 DPI：`X ⫫ C | Y ⟹ I(X;Y|C) ≤ I(X;Y)` -/

section CondDPI3

variable {α β γ : Type*} [Fintype α] [Fintype β] [Fintype γ]
  [DecidableEq α] [DecidableEq β] [DecidableEq γ]

/-- 三元联合 `p : α → β → γ → ℝ`（`X, Y, C`）的二元边缘。 -/
noncomputable def marg3_XY (p : α → β → γ → ℝ) : α × β → ℝ :=
  fun q => ∑ c : γ, p q.1 q.2 c
noncomputable def marg3_XC (p : α → β → γ → ℝ) : α × γ → ℝ :=
  fun q => ∑ b : β, p q.1 b q.2
noncomputable def marg3_XYC (p : α → β → γ → ℝ) : α × (β × γ) → ℝ :=
  fun q => p q.1 q.2.1 q.2.2

noncomputable def hXY (p : α → β → γ → ℝ) : ℝ := condEntropyYX (marg3_XY p)
noncomputable def hXC (p : α → β → γ → ℝ) : ℝ := condEntropyYX (marg3_XC p)
noncomputable def hXYC (p : α → β → γ → ℝ) : ℝ := condEntropyYX (marg3_XYC p)

/-- `I(X;Y|C) := H(X|C) − H(X|Y,C)`。 -/
noncomputable def condMI_Y_given_C (p : α → β → γ → ℝ) : ℝ := hXC p - hXYC p
/-- `I(X;C|Y) := H(X|Y) − H(X|Y,C)`（条件独立 `X ⫫ C|Y` 即此量为 0）。 -/
noncomputable def condMI_C_given_Y (p : α → β → γ → ℝ) : ℝ := hXY p - hXYC p

lemma marg3_XC_nonneg (p : α → β → γ → ℝ) (hp0 : ∀ a b c, 0 ≤ p a b c) :
    ∀ z : α × γ, 0 ≤ marg3_XC p z := by
  intro ⟨a, c⟩
  exact Finset.sum_nonneg (fun b _ => hp0 a b c)

lemma marg3_XC_sum_one (p : α → β → γ → ℝ)
    (hp0 : ∀ a b c, 0 ≤ p a b c) (hsum : ∑ a, ∑ b, ∑ c, p a b c = 1) :
    ∑ z : α × γ, marg3_XC p z = 1 := by
  have h1 : ∑ z : α × γ, marg3_XC p z = ∑ a : α, ∑ c : γ, ∑ b : β, p a b c := by
    rw [← Finset.univ_product_univ, Finset.sum_product] <;> rfl
  rw [h1]
  have h2 : ∑ a : α, ∑ c : γ, ∑ b : β, p a b c = ∑ a : α, ∑ b : β, ∑ c : γ, p a b c := by
    apply Finset.sum_congr rfl
    intro a _
    rw [Finset.sum_comm]
  rw [h2, hsum]

lemma marg3_marginalX_eq (p : α → β → γ → ℝ) :
    marginalX (marg3_XY p) = marginalX (marg3_XC p) := by
  funext a
  dsimp only [marginalX, marg3_XY, marg3_XC]
  rw [Finset.sum_comm]
  <;> rfl

/-- 链式法则：`I(X;Y) − I(X;Y|C) = I(X;C) − I(X;C|Y)`。 -/
lemma cond3_chain_rule (p : α → β → γ → ℝ) :
    mutualInformation (marg3_XY p) - condMI_Y_given_C p =
    mutualInformation (marg3_XC p) - condMI_C_given_Y p := by
  have h1 : mutualInformation (marg3_XY p) = entropy (marginalX (marg3_XY p)) - hXY p := by
    rw [hXY]
    have := (entropy_marginalX_eq_mutualInformation_add_condEntropyYX (marg3_XY p)).symm
    linarith
  have h2 : mutualInformation (marg3_XC p) = entropy (marginalX (marg3_XC p)) - hXC p := by
    rw [hXC]
    have := (entropy_marginalX_eq_mutualInformation_add_condEntropyYX (marg3_XC p)).symm
    linarith
  rw [h1, h2, marg3_marginalX_eq p]
  dsimp only [condMI_Y_given_C, condMI_C_given_Y]
  ring

/-- **三变量条件 DPI**：若 `X ⫫ C | Y`（`I(X;C|Y) = 0`），则 `I(X;Y|C) ≤ I(X;Y)`。
无此前提一般不成立（XOR 反例）。 -/
theorem conditional_data_processing (p : α → β → γ → ℝ)
    (hp0 : ∀ a b c, 0 ≤ p a b c)
    (hsum : ∑ a, ∑ b, ∑ c, p a b c = 1)
    (hCI : condMI_C_given_Y p = 0) :
    condMI_Y_given_C p ≤ mutualInformation (marg3_XY p) := by
  have hchain := cond3_chain_rule p
  have hmi_nonneg : 0 ≤ mutualInformation (marg3_XC p) :=
    mutualInformation_nonneg (marg3_XC p) (marg3_XC_nonneg p hp0) (marg3_XC_sum_one p hp0 hsum)
  linarith [hchain, hCI, hmi_nonneg]

end CondDPI3

/-! ## 四变量条件 DPI（命题 12）：`X ⫫ C | (Y,Z) ⟹ I(X;Y|Z,C) ≤ I(X;Y|Z)` -/

section CondDPI4

variable {α β γ δ : Type*} [Fintype α] [Fintype β] [Fintype γ] [Fintype δ]
  [DecidableEq α] [DecidableEq β] [DecidableEq γ] [DecidableEq δ]

/-- 四元联合 `p : α → β → γ → δ → ℝ`（`X, Y, Z, C`）；全关节点按 `α × ((β×γ) × δ)` 分组，
便于用 `condEntropyYX_sum_out_right` 消去 `C`。 -/
noncomputable def full4 (p : α → β → γ → δ → ℝ) : α × ((β × γ) × δ) → ℝ :=
  fun q => p q.1 q.2.1.1 q.2.1.2 q.2.2

noncomputable def marg4_XZ (p : α → β → γ → δ → ℝ) : α × γ → ℝ :=
  fun q => ∑ b : β, ∑ c : δ, p q.1 b q.2 c
noncomputable def marg4_XZC (p : α → β → γ → δ → ℝ) : α × (γ × δ) → ℝ :=
  fun q => ∑ b : β, p q.1 b q.2.1 q.2.2
noncomputable def marg4_XYZ (p : α → β → γ → δ → ℝ) : α × (β × γ) → ℝ :=
  fun q => ∑ c : δ, p q.1 q.2.1 q.2.2 c

noncomputable def hXZ (p : α → β → γ → δ → ℝ) : ℝ := condEntropyYX (marg4_XZ p)
noncomputable def hXZC (p : α → β → γ → δ → ℝ) : ℝ := condEntropyYX (marg4_XZC p)
noncomputable def hXYZ (p : α → β → γ → δ → ℝ) : ℝ := condEntropyYX (marg4_XYZ p)
noncomputable def hXYZC (p : α → β → γ → δ → ℝ) : ℝ := condEntropyYX (full4 p)

/-- `I(X;Y|Z,C) := H(X|Z,C) − H(X|Y,Z,C)`（命题 12 的 `s^cross`）。 -/
noncomputable def condMI_Y_given_ZC (p : α → β → γ → δ → ℝ) : ℝ := hXZC p - hXYZC p
/-- `I(X;Y|Z) := H(X|Z) − H(X|Y,Z)`（命题 12 的 `s^intra`）。 -/
noncomputable def condMI_Y_given_Z (p : α → β → γ → δ → ℝ) : ℝ := hXZ p - hXYZ p
/-- `I(X;C|Z) := H(X|Z) − H(X|Z,C)`。 -/
noncomputable def condMI_C_given_Z (p : α → β → γ → δ → ℝ) : ℝ := hXZ p - hXZC p
/-- `I(X;C|Y,Z) := H(X|Y,Z) − H(X|Y,Z,C)`（条件独立假设 `X ⫫ C | (Y,Z)`，式 51）。 -/
noncomputable def condMI_C_given_YZ (p : α → β → γ → δ → ℝ) : ℝ := hXYZ p - hXYZC p

lemma full4_nonneg (p : α → β → γ → δ → ℝ) (hp0 : ∀ a b z c, 0 ≤ p a b z c) :
    ∀ t, 0 ≤ full4 p t := by
  intro ⟨a, ⟨⟨b, z⟩, c⟩⟩
  exact hp0 a b z c

lemma full4_sum_one (p : α → β → γ → δ → ℝ)
    (hp0 : ∀ a b z c, 0 ≤ p a b z c) (hsum : ∑ a, ∑ b, ∑ z, ∑ c, p a b z c = 1) :
    ∑ t : α × ((β × γ) × δ), full4 p t = 1 := by
  have h1 : ∑ t : α × ((β × γ) × δ), full4 p t =
      ∑ a : α, ∑ u : (β × γ) × δ, full4 p (a, u) := by
    rw [← Finset.univ_product_univ, Finset.sum_product] <;> rfl
  have h2 : ∑ a : α, ∑ u : (β × γ) × δ, full4 p (a, u) =
      ∑ a : α, ∑ bz : β × γ, ∑ c : δ, p a bz.1 bz.2 c := by
    apply Finset.sum_congr rfl
    intro a _
    rw [← Finset.univ_product_univ, Finset.sum_product] <;> rfl
  have h3 : ∑ a : α, ∑ bz : β × γ, ∑ c : δ, p a bz.1 bz.2 c =
      ∑ a : α, ∑ b : β, ∑ z : γ, ∑ c : δ, p a b z c := by
    apply Finset.sum_congr rfl
    intro a _
    rw [← Finset.univ_product_univ, Finset.sum_product] <;> rfl
  rw [h1, h2, h3, hsum]

lemma marg4_XZC_nonneg (p : α → β → γ → δ → ℝ) (hp0 : ∀ a b z c, 0 ≤ p a b z c) :
    ∀ t, 0 ≤ marg4_XZC p t := by
  intro ⟨a, ⟨z, c⟩⟩
  exact Finset.sum_nonneg (fun b _ => hp0 a b z c)

lemma marg4_XZC_sum_one (p : α → β → γ → δ → ℝ)
    (hp0 : ∀ a b z c, 0 ≤ p a b z c) (hsum : ∑ a, ∑ b, ∑ z, ∑ c, p a b z c = 1) :
    ∑ t : α × (γ × δ), marg4_XZC p t = 1 := by
  have h1 : ∑ t : α × (γ × δ), marg4_XZC p t =
      ∑ a : α, ∑ zd : γ × δ, marg4_XZC p (a, zd) := by
    rw [← Finset.univ_product_univ, Finset.sum_product] <;> rfl
  have h2 : ∑ a : α, ∑ zd : γ × δ, marg4_XZC p (a, zd) =
      ∑ a : α, ∑ b : β, ∑ z : γ, ∑ c : δ, p a b z c := by
    apply Finset.sum_congr rfl
    intro a _
    have ha : ∑ zd : γ × δ, marg4_XZC p (a, zd) = ∑ b : β, ∑ zd : γ × δ, p a b zd.1 zd.2 := by
      dsimp only [marg4_XZC]
      rw [Finset.sum_comm]
    have hb : ∑ b : β, ∑ zd : γ × δ, p a b zd.1 zd.2 = ∑ b : β, ∑ z : γ, ∑ c : δ, p a b z c := by
      apply Finset.sum_congr rfl
      intro b _
      rw [← Finset.univ_product_univ, Finset.sum_product] <;> rfl
    rw [ha, hb]
  rw [h1, h2, hsum]

/-- `marg4_XZ` 与 `marg4_XZC` 消去 `C` 后的分布仅差求和顺序。 -/
lemma marg4_XZ_eq_sum_out_C (p : α → β → γ → δ → ℝ) :
    marg4_XZ p = (fun q : α × γ => ∑ c : δ, marg4_XZC p (q.1, (q.2, c))) := by
  funext q
  dsimp only [marg4_XZ, marg4_XZC]
  rw [Finset.sum_comm]

/-- `H(X|Z,C) ≤ H(X|Z)` ⟹ `0 ≤ I(X;C|Z)`。 -/
lemma hXZC_le_hXZ (p : α → β → γ → δ → ℝ)
    (hp0 : ∀ a b z c, 0 ≤ p a b z c)
    (hsum : ∑ a, ∑ b, ∑ z, ∑ c, p a b z c = 1) :
    hXZC p ≤ hXZ p := by
  have h := condEntropyYX_sum_out_right (marg4_XZC p) (marg4_XZC_nonneg p hp0) (marg4_XZC_sum_one p hp0 hsum)
  rw [← marg4_XZ_eq_sum_out_C p] at h
  simpa [hXZC, hXZ] using h

/-- `marg4_XYZ` 恰好是 `full4` 消去 `C`。 -/
lemma marg4_XYZ_eq_sum_out_C (p : α → β → γ → δ → ℝ) :
    marg4_XYZ p = (fun q : α × (β × γ) => ∑ c : δ, full4 p (q.1, (q.2, c))) := by
  funext q
  rfl

/-- `H(X|Y,Z,C) ≤ H(X|Y,Z)`。 -/
lemma hXYZC_le_hXYZ (p : α → β → γ → δ → ℝ)
    (hp0 : ∀ a b z c, 0 ≤ p a b z c)
    (hsum : ∑ a, ∑ b, ∑ z, ∑ c, p a b z c = 1) :
    hXYZC p ≤ hXYZ p := by
  have h := condEntropyYX_sum_out_right (full4 p) (full4_nonneg p hp0) (full4_sum_one p hp0 hsum)
  rw [← marg4_XYZ_eq_sum_out_C p] at h
  simpa [hXYZC, hXYZ] using h

/-- 链式法则：`I(X;Y|Z) − I(X;Y|Z,C) = I(X;C|Z) − I(X;C|Y,Z)`。纯代数。 -/
lemma cond4_chain_rule (p : α → β → γ → δ → ℝ) :
    condMI_Y_given_Z p - condMI_Y_given_ZC p =
    condMI_C_given_Z p - condMI_C_given_YZ p := by
  dsimp only [condMI_Y_given_Z, condMI_Y_given_ZC, condMI_C_given_Z, condMI_C_given_YZ]
  ring

/-- `0 ≤ I(X;C|Z)`。 -/
lemma condMI_C_given_Z_nonneg (p : α → β → γ → δ → ℝ)
    (hp0 : ∀ a b z c, 0 ≤ p a b z c)
    (hsum : ∑ a, ∑ b, ∑ z, ∑ c, p a b z c = 1) :
    0 ≤ condMI_C_given_Z p := by
  dsimp only [condMI_C_given_Z]
  have hle : hXZC p ≤ hXZ p := hXZC_le_hXZ p hp0 hsum
  linarith

/-- **四变量条件 DPI（命题 12 的精确形式）**：
若 `X ⫫ C | (Y, Z)`（即 `I(X;C|Y,Z) = 0`，对应 math.md §8.2 式 (51) 共同原因条件独立），
则扩大条件集只能缩小残余互信息：

`I(X; Y | Z, C) ≤ I(X; Y | Z)`。

取 `X = x_{m,t}`、`Y` = 目标、`Z = \tilde x_m`、`C = x_{-m}`，即得命题 12 的
`s^cross_{m,t} ≤ s^intra_{m,t}`。 -/
theorem conditional_data_processing_with_context (p : α → β → γ → δ → ℝ)
    (hp0 : ∀ a b z c, 0 ≤ p a b z c)
    (hsum : ∑ a, ∑ b, ∑ z, ∑ c, p a b z c = 1)
    (hCI : condMI_C_given_YZ p = 0) :
    condMI_Y_given_ZC p ≤ condMI_Y_given_Z p := by
  have hchain := cond4_chain_rule p
  have hnonneg : 0 ≤ condMI_C_given_Z p := condMI_C_given_Z_nonneg p hp0 hsum
  linarith [hchain, hCI, hnonneg]

end CondDPI4

end Shannon
