/-
# 表征塌缩的初始化主因：bias 共模 + 深层残差范数爆炸 → 余弦 → 1（B″ 诊断的数学根基）

对应 math.md §2.2.8「实现补强」的 B″ 诊断，以及 fix8 后定位的编码器退化初始化。

远程 3b 实测（init，未训练）：
  - patch_embed 输出 mean-pool 的 cos(img0,img1) = 0.83（已退化）；
  - 零化 patch_embed 的 bias 后，同一指标骤降至 −0.08（健康）；
  - 但过完 32 层 hybrid 主干后 token mean-pool cos 仍升到 0.94，且激活范数 |cls| 从 1.6 爆炸到 188（118×）；
  - CLS 位置 cos 卡在 0.89–0.99（只有 2 层 attention 给它传输入信息，30 层因果 SSM 不刷新 CLS）。

本文件把「为什么会塌缩」提炼成两条可机器验证的代数命题，并证明它们统一服从一个主引理：

  **主引理**：对任意非零 u, v，cos(u,v) ≥ 1 − ‖u−v‖² / (2‖u‖‖v‖)。
  ⟹ 任何让 ‖u‖,‖v‖ 变大、却保持 ‖u−v‖ 有界的机制，都会把余弦推向 1（塌缩）。

  1. **bias 共模**（根因 1）：池化表征 z̄ᵢ = aᵢ + c，c 为输入无关的常数偏置。
     配对差分 z̄ᵢ − z̄ⱼ = aᵢ − aⱼ 与 c 无关（有界），但 ‖z̄ᵢ‖ ≈ ‖c‖。
     由主引理，‖c‖ 越大 → cos → 1。⟹ 零化 c（patch_embed bias=False）移除该 inflation，
     暴露信号真实余弦 cos(aᵢ,aⱼ)。**证明 B″-1 合理且必要。**

  2. **深层残差范数爆炸**（根因 2）：x^{(l+1)} = x^{(l)} + Δ_l，‖x^{(L)}‖ ≤ ‖x^{(0)}‖ + Σ‖Δ_l‖
     （三角不等式，随深度累积）。若配对差分 ‖x^{(L)}ᵢ − x^{(L)}ⱼ‖ 有界而范数随深度增长，
     主引理 ⟹ cos → 1。**证明 B″-2（激活范数有界化 / DeepNorm / 增益缩放）合理。**

CLS 信息饥饿（根因 3）是结构性经验事实（逐层追踪显示 SSM 段 CLS cos 冻结），本文件不单独
形式化扫描因果性，而在 math.md 推导中作为「去 CLS / 改用 token 池化」的动机。

GPU 友善：bias=False 零成本；激活有界化为 per-layer 常数缩放（O(1) 额外乘加）；token 池化
比 CLS 少一个可学习参数、且省去「CLS 需 attention 喂信息」的约束。均不引入 d²/d³ 级新算子。
-/

import Mathlib

namespace InitCollapse

-- 与 mathlib InnerProductSpace.Basic / RhoCompress.lean 对齐：InnerProductSpace 是 mixin，
-- 需先给出 NormedAddCommGroup，否则 ‖·‖ / 减法的实例无法合成。
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

open BigOperators

/-- 两非零向量的余弦相似度：⟪u,v⟫ / (‖u‖·‖v‖)。 -/
noncomputable def cosine (u v : E) : ℝ := inner ℝ u v / (‖u‖ * ‖v‖)

/-! ### 实数辅助 -/

lemma two_mul_le_sq_add_sq (a b : ℝ) : 2 * a * b ≤ a ^ 2 + b ^ 2 := by
  have : 0 ≤ (a - b) ^ 2 := sq_nonneg (a - b)
  nlinarith

/-- 主引理的纯代数内核：a,b,d ≥ 0（a,b>0）⟹ 1 − d/(2ab) ≤ (a²+b²−d)/(2ab)。
    等价于 2ab ≤ a²+b²，即 (a−b)² ≥ 0。 -/
lemma cosine_bound_algebra (a b d : ℝ) (ha : 0 < a) (hb : 0 < b) (hd : 0 ≤ d) :
    1 - d / (2 * a * b) ≤ (a ^ 2 + b ^ 2 - d) / (2 * a * b) := by
  have hab : 0 < 2 * a * b := by positivity
  have hne : (2 * a * b : ℝ) ≠ 0 := hab.ne'
  have h : 2 * a * b - d ≤ a ^ 2 + b ^ 2 - d := by linarith [two_mul_le_sq_add_sq a b]
  have hleft : (2 * a * b - d) / (2 * a * b) = 1 - d / (2 * a * b) := by
    rw [sub_div, div_self hne]
  rw [← hleft]
  exact div_le_div_of_nonneg_right h (by positivity)

/-- 分母放大 → 减去的分数变小 → 1 − D/(2xy) ≤ 1 − D/(2XY)（0 < x ≤ X, 0 < y ≤ Y, D ≥ 0）。
    用于把主引理的分母 ‖u‖‖v‖ 换成更松的下界 M²，得到「差分有界 + 范数大 ⟹ 余弦下界」。 -/
lemma one_minus_frac_monotone (D x y X Y : ℝ) (hD : 0 ≤ D)
    (hx : 0 < x) (hX : x ≤ X) (hy : 0 < y) (hY : y ≤ Y) :
    1 - D / (2 * x * y) ≤ 1 - D / (2 * X * Y) := by
  have hxy : 0 < 2 * x * y := by positivity
  have hle : 2 * x * y ≤ 2 * X * Y := by nlinarith
  have hfrac : D / (2 * X * Y) ≤ D / (2 * x * y) :=
    div_le_div_of_nonneg_left hD hxy hle
  linarith

/-! ## 1. 主引理：余弦下界 —— 统一塌缩原理 -/

/-- 余弦律（实内积）：⟪u,v⟫ = (‖u‖² + ‖v‖² − ‖u−v‖²) / 2。 -/
theorem cosine_law (u v : E) :
    inner ℝ u v = (‖u‖ ^ 2 + ‖v‖ ^ 2 - ‖u - v‖ ^ 2) / 2 := by
  have h := real_inner_sub_sub_self u v
  rw [real_inner_self_eq_norm_sq u, real_inner_self_eq_norm_sq v,
      real_inner_self_eq_norm_sq (u - v)] at h
  linarith

/-- **主引理**：cos(u,v) ≥ 1 − ‖u−v‖²/(2‖u‖‖v‖)（u,v ≠ 0）。
    这是「范数爆炸 + 差分有界 ⟹ 余弦 → 1」的代数根基，bias 共模与深层残差爆炸都归入此。 -/
theorem cosine_lower_bound {u v : E} (hu : u ≠ 0) (hv : v ≠ 0) :
    1 - ‖u - v‖ ^ 2 / (2 * ‖u‖ * ‖v‖) ≤ cosine u v := by
  have hnu : 0 < ‖u‖ := norm_pos_iff.mpr hu
  have hnv : 0 < ‖v‖ := norm_pos_iff.mpr hv
  have hcos : cosine u v = (‖u‖ ^ 2 + ‖v‖ ^ 2 - ‖u - v‖ ^ 2) / (2 * ‖u‖ * ‖v‖) := by
    unfold cosine
    rw [cosine_law u v]
    field_simp
  rw [hcos]
  exact cosine_bound_algebra ‖u‖ ‖v‖ (‖u - v‖ ^ 2) hnu hnv (sq_nonneg _)

/-! ## 2. 根因 1：常数 bias 把余弦推向 1 -/

/-- bias 在配对差分中精确抵消：(a+c) − (b+c) = a − b。
    ⟹ 零化 c 不改变配对差分，故基于差分/协方差的正则（VICReg var/cov、gauss、uniformity）
    在「是否惩罚塌缩」的定性判据上不受 bias 影响；bias 只 inflate 范数与余弦。
    这证明移除 patch_embed bias 对反塌缩正则是安全的。 -/
theorem bias_preserves_differences (a b c : E) : (a + c) - (b + c) = a - b := by
  abel

/-- 反向三角不等式：‖c‖ − ‖a‖ ≤ ‖a + c‖。 -/
theorem norm_add_lower_bound (a c : E) : ‖c‖ - ‖a‖ ≤ ‖a + c‖ := by
  have hneg : ‖(-a)‖ = ‖a‖ := norm_neg a
  have htri : ‖(a + c) + (-a)‖ ≤ ‖a + c‖ + ‖a‖ := by
    have := norm_add_le (a + c) (-a)
    rw [hneg] at this
    exact this
  -- 只把左侧 ‖c‖ 改写成 ‖(a+c)+(-a)‖，不碰右侧 ‖a+c‖ 内部的 c
  have eq : ‖c‖ = ‖(a + c) + (-a)‖ := by congr; abel
  have h : ‖c‖ ≤ ‖a + c‖ + ‖a‖ := by
    rw [eq]
    exact htri
  linarith

/-- **根因 1**：池化表征 z̄ = a + c（c 为输入无关常数偏置），当 ‖c‖ 超过信号范数时，
    cos(z̄ᵢ, z̄ⱼ) ≥ 1 − ‖aᵢ−aⱼ‖² / [2(‖c‖−‖aᵢ‖)(‖c‖−‖aⱼ‖)] → 随 ‖c‖ 增大趋近 1。
    即：**常数偏置 provably 把不同输入的余弦推向 1（塌缩），与信号 aᵢ 无关。**
    取 c = 0 时右边退化为 1 − ‖aᵢ−aⱼ‖²/(2‖aᵢ‖‖aⱼ‖)，暴露信号真实余弦。
    （实证：3b patch mean-pool cos 0.83 → −0.08。） -/
theorem bias_inflates_cosine {a b c : E} (hac : a + c ≠ 0) (hbc : b + c ≠ 0)
    (ha : ‖a‖ < ‖c‖) (hb : ‖b‖ < ‖c‖) :
    1 - ‖a - b‖ ^ 2 / (2 * (‖c‖ - ‖a‖) * (‖c‖ - ‖b‖)) ≤ cosine (a + c) (b + c) := by
  have hx : 0 < ‖c‖ - ‖a‖ := by linarith
  have hy : 0 < ‖c‖ - ‖b‖ := by linarith
  have h1 : ‖c‖ - ‖a‖ ≤ ‖a + c‖ := norm_add_lower_bound a c
  have h2 : ‖c‖ - ‖b‖ ≤ ‖b + c‖ := norm_add_lower_bound b c
  have hdiff : (a + c) - (b + c) = a - b := bias_preserves_differences a b c
  have hmaster : 1 - ‖(a + c) - (b + c)‖ ^ 2 / (2 * ‖a + c‖ * ‖b + c‖) ≤
                     cosine (a + c) (b + c) :=
    cosine_lower_bound hac hbc
  rw [hdiff] at hmaster
  have hmono : 1 - ‖a - b‖ ^ 2 / (2 * (‖c‖ - ‖a‖) * (‖c‖ - ‖b‖)) ≤
               1 - ‖a - b‖ ^ 2 / (2 * ‖a + c‖ * ‖b + c‖) :=
    one_minus_frac_monotone (‖a - b‖ ^ 2) (‖c‖ - ‖a‖) (‖c‖ - ‖b‖) ‖a + c‖ ‖b + c‖
      (sq_nonneg _) hx h1 hy h2
  exact le_trans hmono hmaster

/-! ## 3. 根因 2：深层残差的范数累积 -/

/-- 残差序列：x^{(0)} = x0，x^{(l+1)} = x^{(l)} + Δ_l。
    抽象掉每块的具体算子，只保留「每块加一个残差向量 Δ_l」的骨架。 -/
def residualSeq (x0 : E) (Δ : ℕ → E) : ℕ → E
  | 0 => x0
  | k + 1 => residualSeq x0 Δ k + Δ k

/-- **根因 2**：残差累积的范数上界随深度线性增长：
    ‖x^{(L)}‖ ≤ ‖x^{(0)}‖ + Σ_{l<L} ‖Δ_l‖。
    配合主引理：若配对差分 ‖x^{(L)}ᵢ − x^{(L)}ⱼ‖ 有界（如因果 SSM 不刷新 CLS、或差分被
    各块近似保持），而范数随深度增长到远大于差分，余弦 → 1。
    （实证：3b |cls| 1.6 → 188，cos 钉 0.90；B″-2 用激活有界化压住此增长。） -/
theorem residual_norm_growth (x0 : E) (Δ : ℕ → E) (L : ℕ) :
    ‖residualSeq x0 Δ L‖ ≤ ‖x0‖ + ∑ l ∈ Finset.range L, ‖Δ l‖ := by
  induction L with
  | zero => simp [residualSeq, Finset.sum_range_zero]
  | succ L ih =>
    rw [residualSeq, Finset.sum_range_succ]
    have htri : ‖residualSeq x0 Δ L + Δ L‖ ≤ ‖residualSeq x0 Δ L‖ + ‖Δ L‖ :=
      norm_add_le (residualSeq x0 Δ L) (Δ L)
    linarith

/-- 统一推论：配对差分有界（≤ D）且两端范数 ≥ M ⟹ 余弦 ≥ 1 − D²/(2M²)。
    根因 1（bias 使范数≈‖c‖）与根因 2（深层残差使范数增长）都满足「差分有界、范数大」，
    故都服从此推论 → 余弦被压向 1。 -/
theorem bounded_diff_large_norm_collapse {u v : E} (hu : u ≠ 0) (hv : v ≠ 0)
    {D M : ℝ} (hD : 0 ≤ D) (hM : 0 < M)
    (hdiff : ‖u - v‖ ≤ D) (hnu : M ≤ ‖u‖) (hnv : M ≤ ‖v‖) :
    1 - D ^ 2 / (2 * M ^ 2) ≤ cosine u v := by
  have hmaster := cosine_lower_bound hu hv
  have hnu' : 0 < ‖u‖ := by
    have : 0 < M := hM
    linarith
  have hnv' : 0 < ‖v‖ := by
    have : 0 < M := hM
    linarith
  have hnonneg : 0 ≤ ‖u - v‖ := norm_nonneg (u - v)
  have hsq : ‖u - v‖ ^ 2 ≤ D ^ 2 := by nlinarith
  have hD2 : 0 ≤ D ^ 2 := by positivity
  have hM2 : 0 < 2 * M ^ 2 := by positivity
  have huv : 0 < 2 * ‖u‖ * ‖v‖ := by positivity
  have hdenom : 2 * M ^ 2 ≤ 2 * ‖u‖ * ‖v‖ := by
    have : M ^ 2 ≤ ‖u‖ * ‖v‖ := by nlinarith
    nlinarith
  have h1 : ‖u - v‖ ^ 2 / (2 * ‖u‖ * ‖v‖) ≤ D ^ 2 / (2 * ‖u‖ * ‖v‖) :=
    div_le_div_of_nonneg_right hsq huv.le
  have h2 : D ^ 2 / (2 * ‖u‖ * ‖v‖) ≤ D ^ 2 / (2 * M ^ 2) :=
    div_le_div_of_nonneg_left hD2 hM2 hdenom
  have hfrac : ‖u - v‖ ^ 2 / (2 * ‖u‖ * ‖v‖) ≤ D ^ 2 / (2 * M ^ 2) := le_trans h1 h2
  have hle : 1 - D ^ 2 / (2 * M ^ 2) ≤ 1 - ‖u - v‖ ^ 2 / (2 * ‖u‖ * ‖v‖) := by linarith [hfrac]
  exact le_trans hle hmaster

end InitCollapse
