import LeanMath.InfoTheory.InfoTheory

/-!
# 数据处理不等式（有限字母表，确定信道）

本文件形式化 `math.md` 命题 3（信息瓶颈有限核心）与命题 12（跨模态裁剪单调占优）
的有限核心：

  · **数据处理不等式 (DPI)**：对任意确定映射 `f : β → γ`，后处理不能增加互信息，
    即 `I(X; f(Y)) ≤ I(X; Y)`（`data_processing_inequality`）。
  · **弱上界**：`I(X; Y) ≤ H(Y)`（`mutualInformation_le_entropy`，对应 math.md 式 (6)）。
  · **互信息非负**：`0 ≤ I(X; Y)`（`mutualInformation_nonneg`，DPI 的副产品）。

证明路线：将条件熵 `H(X|Y)` 显式分解为 `∑_b P(Y=b) · H(X|Y=b)`，再用
`x ↦ -x log x` 在 `Set.Ici 0` 上的凹性（`Real.concaveOn_negMulLog`，README 问题 4
背书的工具）说明合并 `Y` 的原子（粗化）只会让 `H(X|·)` 不降，从而 `I(X;·)` 不增。

注：`math.md` 命题 3 的完整断言（连续率失真最优解的存在性）属于测度论，不在本文件
形式化范围内；此处仅覆盖有限字母表上的代数 / 不等式核心。
-/

open scoped BigOperators

namespace Shannon

section DataProcessing

variable {α β γ : Type*} [Fintype α] [Fintype β] [Fintype γ]
  [DecidableEq α] [DecidableEq β] [DecidableEq γ]

/-! ## 辅助事实 -/

/-- 非负且和为 1 的有限族，每个分量都 `≤ 1`（对应概率分布的基本事实）。 -/
lemma le_one_of_nonneg_and_sum_one {δ : Type*} [Fintype δ] (p : δ → ℝ)
    (hp0 : ∀ x, 0 ≤ p x) (hsum : ∑ x, p x = 1) : ∀ x, p x ≤ 1 := by
  intro x
  have hle : p x ≤ ∑ y ∈ (Finset.univ : Finset δ), p y :=
    Finset.single_le_sum (fun i _ => hp0 i) (Finset.mem_univ x)
  linarith [hsum]

/-! ## `negMulLog` 的次可加性 -/

/-- 两点次可加：`- (a+b) log (a+b) ≤ -a log a - b log b`（`a, b ≥ 0`）。
由 `Real.concaveOn_negMulLog` 的两点凹性推出。 -/
lemma negMulLog_add_le {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    Real.negMulLog (a + b) ≤ Real.negMulLog a + Real.negMulLog b := by
  let h := Real.concaveOn_negMulLog
  by_cases hz : a + b = 0
  · have ha0 : a = 0 := by linarith
    have hb0 : b = 0 := by linarith
    simp [ha0, hb0, Real.negMulLog_zero]
  · have hs_pos : 0 < a + b := by
      exact lt_of_le_of_ne (add_nonneg ha hb) (Ne.symm hz)
    set s : ℝ := a + b with hs
    set ta : ℝ := a / s with hta
    set tb : ℝ := b / s with htb
    have hta0 : 0 ≤ ta := by positivity
    have htb0 : 0 ≤ tb := by positivity
    have hne : s ≠ 0 := hs_pos.ne'
    have htsum : ta + tb = 1 := by
      have h2 : a / s + b / s = (a + b) / s := by field_simp [hne]
      have h3 : (a + b) / s = 1 := by
        have : (a + b) / s = (a + b) / (a + b) := by rw [hs]
        rw [this]
        exact div_self hz
      calc
        ta + tb = a / s + b / s := by rfl
        _ = (a + b) / s := h2
        _ = 1 := h3
    have hsi : (s : ℝ) ∈ Set.Ici (0 : ℝ) := hs_pos.le
    have h0i : (0 : ℝ) ∈ Set.Ici (0 : ℝ) := by norm_num
    have htas : ta * s = a := by
      rw [hta]
      field_simp [hne]
    have htbs : tb * s = b := by
      rw [htb]
      field_simp [hne]
    have h1 : ta * Real.negMulLog s ≤ Real.negMulLog a := by
      have hca := h.2 hsi h0i hta0 htb0 htsum
      have hl : ta • Real.negMulLog s + tb • Real.negMulLog (0 : ℝ) = ta * Real.negMulLog s := by
        simp [smul_eq_mul, Real.negMulLog_zero]
      have hmid : ta • (s : ℝ) + tb • (0 : ℝ) = ta * s := by simp [smul_eq_mul]
      have hr : Real.negMulLog (ta • (s : ℝ) + tb • (0 : ℝ)) = Real.negMulLog a := by
        rw [hmid, htas]
      rw [hl, hr] at hca
      exact hca
    have h2 : tb * Real.negMulLog s ≤ Real.negMulLog b := by
      have hcb := h.2 hsi h0i htb0 hta0 (by linarith [htsum])
      have hl : tb • Real.negMulLog s + ta • Real.negMulLog (0 : ℝ) = tb * Real.negMulLog s := by
        simp [smul_eq_mul, Real.negMulLog_zero]
      have hmid : tb • (s : ℝ) + ta • (0 : ℝ) = tb * s := by simp [smul_eq_mul]
      have hr : Real.negMulLog (tb • (s : ℝ) + ta • (0 : ℝ)) = Real.negMulLog b := by
        rw [hmid, htbs]
      rw [hl, hr] at hcb
      exact hcb
    calc
      Real.negMulLog (a + b)
        = (ta + tb) * Real.negMulLog s := by rw [htsum, hs] <;> ring
      _ = ta * Real.negMulLog s + tb * Real.negMulLog s := by ring
      _ ≤ Real.negMulLog a + Real.negMulLog b := by linarith

/-- `negMulLog` 在任意有限集上的次可加性。 -/
lemma negMulLog_sum_le_finset {ι : Type*} (t : Finset ι) (x : ι → ℝ)
    (hx : ∀ i ∈ t, 0 ≤ x i) :
    Real.negMulLog (∑ i ∈ t, x i) ≤ ∑ i ∈ t, Real.negMulLog (x i) := by
  classical
  induction t using Finset.induction with
  | empty =>
    simp [Real.negMulLog_zero]
  | @insert a t ha ih =>
    have hxt : ∀ i ∈ t, 0 ≤ x i := fun i hi => hx i (Finset.mem_insert_of_mem hi)
    have ih' : Real.negMulLog (∑ i ∈ t, x i) ≤ ∑ i ∈ t, Real.negMulLog (x i) := ih hxt
    have hsum_nonneg : 0 ≤ ∑ i ∈ t, x i :=
      Finset.sum_nonneg (fun i hi => hx i (Finset.mem_insert_of_mem hi))
    rw [Finset.sum_insert ha, Finset.sum_insert ha]
    have hstep : Real.negMulLog (x a + ∑ i ∈ t, x i) ≤
        Real.negMulLog (x a) + Real.negMulLog (∑ i ∈ t, x i) :=
      negMulLog_add_le (hx a (Finset.mem_insert_self a t)) hsum_nonneg
    exact le_trans hstep (add_le_add_right ih' (Real.negMulLog (x a)))

/-- `negMulLog` 对整个有限类型的次可加性：`- (∑ xᵢ) log (∑ xᵢ) ≤ ∑ -xᵢ log xᵢ`。 -/
lemma negMulLog_sum_le {ι : Type*} [Fintype ι] (x : ι → ℝ) (hx : ∀ i, 0 ≤ x i) :
    Real.negMulLog (∑ i, x i) ≤ ∑ i, Real.negMulLog (x i) :=
  negMulLog_sum_le_finset (Finset.univ : Finset ι) x (fun i _ => hx i)

/-! ## 条件熵非负（熵的次可加性） -/

/-- `H(Y | X) ≥ 0`：联合熵不小于 X 边缘熵。仅需分量非负。 -/
lemma condEntropy_nonneg (p : α × β → ℝ) (hp0 : ∀ z, 0 ≤ p z) (hsum : ∑ z, p z = 1) :
    0 ≤ condEntropy p := by
  have h : entropy (marginalX p) ≤ entropy p := by
    unfold entropy marginalX
    rw [← Finset.univ_product_univ, Finset.sum_product]
    apply Finset.sum_le_sum
    intro a _
    exact negMulLog_sum_le (fun b => p (a, b)) (fun b => hp0 (a, b))
  have h' : 0 ≤ entropy p - entropy (marginalX p) := sub_nonneg.mpr h
  simpa [condEntropy] using h'

/-- `H(X | Y) ≥ 0`：联合熵不小于 Y 边缘熵。仅需分量非负。 -/
lemma condEntropyYX_nonneg (p : α × β → ℝ) (hp0 : ∀ z, 0 ≤ p z) (hsum : ∑ z, p z = 1) :
    0 ≤ condEntropyYX p := by
  have h : entropy (marginalY p) ≤ entropy p := by
    unfold entropy marginalY
    rw [← Finset.univ_product_univ, Finset.sum_product, Finset.sum_comm]
    apply Finset.sum_le_sum
    intro b _
    exact negMulLog_sum_le (fun a => p (a, b)) (fun a => hp0 (a, b))
  have h' : 0 ≤ entropy p - entropy (marginalY p) := sub_nonneg.mpr h
  simpa [condEntropyYX] using h'

/-! ## 互信息的弱上界（math.md 式 (6)） -/

/-- `I(X; Y) ≤ H(Y)`：互信息不超过任一边缘熵（对应 math.md 式 (6)）。 -/
lemma mutualInformation_le_entropy (p : α × β → ℝ) (hp0 : ∀ z, 0 ≤ p z)
    (hsum : ∑ z, p z = 1) : mutualInformation p ≤ entropy (marginalY p) := by
  rw [mutualInformation_eq_entropy_marginalY_sub_condEntropy]
  linarith [condEntropy_nonneg p hp0 hsum]

/-- `I(X; Y) ≤ H(X)`：对称形式。 -/
lemma mutualInformation_le_entropy_marginalX (p : α × β → ℝ) (hp0 : ∀ z, 0 ≤ p z)
    (hsum : ∑ z, p z = 1) : mutualInformation p ≤ entropy (marginalX p) := by
  have : entropy (marginalX p) = mutualInformation p + condEntropyYX p :=
    entropy_marginalX_eq_mutualInformation_add_condEntropyYX p
  linarith [condEntropyYX_nonneg p hp0 hsum]

/-! ## 条件熵的显式分解：`H(X|Y) = ∑_b P(Y=b) · H(X|Y=b)` -/

section Decomp

variable {α δ : Type*} [Fintype α] [Fintype δ] [DecidableEq α] [DecidableEq δ]

/-- 给定 `Y = b` 时 `X` 的条件分布：`P(X=a | Y=b) = p(a,b) / ∑_{a'} p(a',b)`，
分母为 0 时约定为 0。 -/
noncomputable def condDistYX (p : α × δ → ℝ) (b : δ) : α → ℝ :=
  fun a => let py := ∑ a' : α, p (a', b); if py = 0 then 0 else p (a, b) / py

/-- 当 `P(Y=b) = 0` 时，条件分布恒为 0。 -/
lemma condDistYX_eq_zero_when_marginal_zero (p : α × δ → ℝ) (b : δ)
    (hpy0 : (∑ a' : α, p (a', b)) = 0) : ∀ a : α, condDistYX p b a = 0 := by
  intro a
  simp [condDistYX, hpy0]

/-- 当 `P(Y=b) > 0` 时，`condDistYX p b a = p (a, b) / P(Y=b)`。 -/
lemma condDistYX_eq_div_when_marginal_pos (p : α × δ → ℝ) (b : δ)
    (hpy_pos : 0 < (∑ a' : α, p (a', b))) (a : α) :
    condDistYX p b a = p (a, b) / (∑ a' : α, p (a', b)) := by
  have hpy_ne : (∑ a' : α, p (a', b)) ≠ 0 := hpy_pos.ne'
  simp [condDistYX, hpy_ne] <;> ring

/-- 条件分布分量非负。 -/
lemma condDistYX_nonneg (p : α × δ → ℝ) (hp0 : ∀ z, 0 ≤ p z) (b : δ) (a : α) :
    0 ≤ condDistYX p b a := by
  by_cases hpy0 : (∑ a' : α, p (a', b)) = 0
  · rw [condDistYX_eq_zero_when_marginal_zero p b hpy0 a]
  · have hpy_pos : 0 < (∑ a' : α, p (a', b)) := by
      apply lt_of_le_of_ne (Finset.sum_nonneg (fun a' _ => hp0 (a', b))) (Ne.symm hpy0)
    rw [condDistYX_eq_div_when_marginal_pos p b hpy_pos a]
    apply div_nonneg
    · exact hp0 (a, b)
    · exact hpy_pos.le

/-- 代数恒等式：`py * negMulLog(x / py) = negMulLog x + x * log py`（`py > 0`），
`x = 0` 时两边为 0。用于展开条件熵。 -/
lemma negMulLog_div_mul (x py : ℝ) (hpy : 0 < py) :
    py * Real.negMulLog (x / py) = Real.negMulLog x + x * Real.log py := by
  by_cases hx : x = 0
  · simp [hx, Real.negMulLog_zero]
  · have hpy_ne : py ≠ 0 := hpy.ne'
    rw [Real.negMulLog, Real.negMulLog, Real.log_div hx hpy_ne]
    field_simp [hpy_ne] <;> ring

/-- 单点恒等式：`P(Y=b) · H(X|Y=b) = ∑_a -p(a,b) log p(a,b) - (-P(Y=b) log P(Y=b))`。 -/
lemma condDistYX_entropy_identity (p : α × δ → ℝ) (hp0 : ∀ z, 0 ≤ p z) (b : δ) :
    (marginalY p b) * entropy (condDistYX p b) =
    (∑ a : α, Real.negMulLog (p (a, b))) - Real.negMulLog (marginalY p b) := by
  let py : ℝ := marginalY p b
  have hpy_nonneg : 0 ≤ py := by
    dsimp only [py, marginalY]
    exact Finset.sum_nonneg (fun a _ => hp0 (a, b))
  by_cases hpy0 : py = 0
  · have hsum0 : (∑ a : α, p (a, b)) = 0 := by simpa [py, marginalY] using hpy0
    have hpb0 : ∀ a : α, p (a, b) = 0 := by
      have hall := (Finset.sum_eq_zero_iff_of_nonneg (fun a _ => hp0 (a, b))).mp hsum0
      intro a
      exact hall a (Finset.mem_univ a)
    have hcd0 : ∀ a : α, condDistYX p b a = 0 :=
      condDistYX_eq_zero_when_marginal_zero p b (by simpa [py, marginalY] using hpy0)
    have hent : entropy (condDistYX p b) = 0 := by
      rw [entropy]
      apply Finset.sum_eq_zero
      intro a _
      rw [hcd0 a]
      simp
    simp [hpy0, hent, py, marginalY, hpb0, entropy, Real.negMulLog_zero]
  · have hpy_pos : 0 < py := lt_of_le_of_ne hpy_nonneg (Ne.symm hpy0)
    have hcd : ∀ a : α, condDistYX p b a = p (a, b) / py :=
      condDistYX_eq_div_when_marginal_pos p b (by simpa [py, marginalY] using hpy_pos)
    have h : (marginalY p b) * entropy (condDistYX p b) =
        ∑ a : α, (Real.negMulLog (p (a, b)) + p (a, b) * Real.log py) := by
      rw [entropy]
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro a _
      rw [hcd a]
      exact negMulLog_div_mul (p (a, b)) py hpy_pos
    rw [h]
    rw [Finset.sum_add_distrib, ← Finset.sum_mul]
    have hpy_eq : (∑ a : α, p (a, b)) = py := by simpa [py, marginalY] using rfl
    have hcancel : Real.negMulLog py = -py * Real.log py := by simp [Real.negMulLog]
    rw [hpy_eq, hcancel] <;> ring

/-- 条件熵的显式分解：`H(X|Y) = ∑_b P(Y=b) · H(X|Y=b)`。仅需分量非负。 -/
lemma condEntropyYX_eq_sum (p : α × δ → ℝ) (hp0 : ∀ z, 0 ≤ p z) :
    condEntropyYX p = ∑ b : δ, (marginalY p b) * entropy (condDistYX p b) := by
  have h : ∑ b : δ, (marginalY p b) * entropy (condDistYX p b) =
      (∑ b : δ, ∑ a : α, Real.negMulLog (p (a, b))) -
      ∑ b : δ, Real.negMulLog (marginalY p b) := by
    rw [Finset.sum_congr rfl (fun b _ => condDistYX_entropy_identity p hp0 b)]
    rw [Finset.sum_sub_distrib]
  rw [h]
  have hleft : (∑ b : δ, ∑ a : α, Real.negMulLog (p (a, b))) =
      ∑ z : α × δ, Real.negMulLog (p z) := by
    rw [Finset.sum_comm]
    rw [← Finset.univ_product_univ, Finset.sum_product]
    <;> rfl
  rw [hleft]
  rfl

/-- 熵作为分布的函数是凹的（Jensen）：`H(∑ wᵢ qᵢ) ≥ ∑ wᵢ H(qᵢ)`，权重 `wᵢ ≥ 0`、和为 1。 -/
lemma entropy_concave {ι : Type*} [Fintype ι] (t : Finset ι) (w : ι → ℝ) (q : ι → (α → ℝ))
    (hw_nonneg : ∀ i ∈ t, 0 ≤ w i) (hw_sum : ∑ i ∈ t, w i = 1)
    (hq_nonneg : ∀ i ∈ t, ∀ a : α, 0 ≤ q i a) :
    entropy (fun a : α => ∑ i ∈ t, w i * q i a) ≥ ∑ i ∈ t, w i * entropy (q i) := by
  have hpoint : ∀ a : α, Real.negMulLog (∑ i ∈ t, w i * q i a) ≥
      ∑ i ∈ t, w i * Real.negMulLog (q i a) := by
    intro a
    have hmem : ∀ i ∈ t, q i a ∈ Set.Ici (0 : ℝ) := by
      intro i hi
      exact hq_nonneg i hi a
    have hj := Real.concaveOn_negMulLog.le_map_sum
      (t := t) (w := w) (p := fun i => q i a) hw_nonneg hw_sum hmem
    simpa [smul_eq_mul] using hj
  have hmain : entropy (fun a : α => ∑ i ∈ t, w i * q i a) ≥
      ∑ a : α, ∑ i ∈ t, w i * Real.negMulLog (q i a) := by
    unfold entropy
    exact Finset.sum_le_sum (fun a _ => hpoint a)
  have hswap : (∑ a : α, ∑ i ∈ t, w i * Real.negMulLog (q i a)) =
      ∑ i ∈ t, w i * entropy (q i) := by
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro i _
    rw [← Finset.mul_sum]
    <;> rfl
  rw [hswap] at hmain
  exact hmain

end Decomp

/-! ## 沿第二坐标合并原子（`fiberMerge`）与主引理 -/

/-- 沿确定映射 `f : β → γ` 合并联合分布 `p : α × β → ℝ` 的第二坐标原子，
得到 `p' : α × γ → ℝ`，即 `p'(a, c) = ∑_{b : f b = c} p(a, b)`。 -/
noncomputable def fiberMerge (f : β → γ) (p : α × β → ℝ) : α × γ → ℝ :=
  fun z => ∑ b : β, if f b = z.2 then p (z.1, b) else 0

/-- 合并 Y 不改变 X 边缘：`marginalX (fiberMerge f p) = marginalX p`。 -/
lemma marginalX_fiberMerge (f : β → γ) (p : α × β → ℝ) :
    marginalX (fiberMerge f p) = marginalX p := by
  funext a
  simp only [marginalX, fiberMerge]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro b _
  rw [Finset.sum_eq_single (f b)]
  · simp
  · intro c _ hc
    have : f b ≠ c := hc.symm
    simp [this]
  · intro h
    simp at h

/-- `fiberMerge` 保持分量非负。 -/
lemma fiberMerge_nonneg (f : β → γ) (p : α × β → ℝ) (hp0 : ∀ z, 0 ≤ p z) :
    ∀ z, 0 ≤ fiberMerge f p z := by
  intro z
  dsimp only [fiberMerge]
  apply Finset.sum_nonneg
  intro b _
  split_ifs <;> linarith [hp0 (z.1, b)]

/-- `fiberMerge` 保持总质量为 1。 -/
lemma fiberMerge_sum_one (f : β → γ) (p : α × β → ℝ) (hp0 : ∀ z, 0 ≤ p z)
    (hsum : ∑ z, p z = 1) : ∑ z, fiberMerge f p z = 1 := by
  have h1 : ∑ z : α × γ, fiberMerge f p z = ∑ a : α, marginalX (fiberMerge f p) a := by
    rw [← Finset.univ_product_univ, Finset.sum_product] <;> rfl
  have h2 : ∑ a : α, marginalX p a = ∑ z : α × β, p z := by
    rw [← Finset.univ_product_univ, Finset.sum_product] <;> rfl
  rw [h1, marginalX_fiberMerge f p, h2, hsum]

/-- **核心引理**：合并第二坐标原子使 `H(X|·)` 不降。
即对任意确定映射 `f : β → γ`，`H(X|Y) ≤ H(X|f(Y))`。
这是 DPI 的关键，由条件熵的显式分解与熵的凹性（Jensen）推出。 -/
theorem condEntropyYX_coarsening (f : β → γ) (p : α × β → ℝ)
    (hp0 : ∀ z, 0 ≤ p z) (hsum : ∑ z, p z = 1) :
    condEntropyYX p ≤ condEntropyYX (fiberMerge f p) := by
  set p' : α × γ → ℝ := fiberMerge f p with hp'_def
  set py : β → ℝ := marginalY p with hpy_def
  set denom : γ → ℝ := marginalY p' with hdenom_def
  let fiber : γ → Finset β := fun c => Finset.filter (fun b : β => f b = c) Finset.univ
  let w : γ → β → ℝ := fun c b => py b / denom c
  have hp0' : ∀ z, 0 ≤ p' z := fiberMerge_nonneg f p hp0
  have hpy_nonneg : ∀ b, 0 ≤ py b := by
    intro b
    dsimp only [py, marginalY]
    exact Finset.sum_nonneg (fun a _ => hp0 (a, b))
  have hdenom_nonneg : ∀ c, 0 ≤ denom c := by
    intro c
    dsimp only [denom, marginalY]
    exact Finset.sum_nonneg (fun a _ => hp0' (a, c))
  have hdenom_sum : ∀ c : γ, denom c = ∑ b ∈ fiber c, py b := by
    intro c
    dsimp only [denom, marginalY, p', fiberMerge, py]
    rw [Finset.sum_comm]
    have h_pull : ∀ b : β, (∑ a : α, (if f b = c then p (a, b) else 0)) =
        (if f b = c then ∑ a : α, p (a, b) else 0) := by
      intro b
      by_cases h : f b = c <;> simp [h]
    rw [Finset.sum_congr rfl (fun b _ => h_pull b)]
    rw [← Finset.sum_filter]
    <;> rfl
  have h_main : ∀ c : γ, denom c * entropy (condDistYX p' c) ≥
      ∑ b ∈ fiber c, py b * entropy (condDistYX p b) := by
    intro c
    by_cases hc_pos : 0 < denom c
    · -- denom c > 0：用熵的凹性
      have hdenom_ne : denom c ≠ 0 := hc_pos.ne'
      have hw_nonneg : ∀ b ∈ fiber c, 0 ≤ w c b := by
        intro b hb
        dsimp only [w]
        apply div_nonneg
        · exact hpy_nonneg b
        · exact hc_pos.le
      have hw_sum : ∑ b ∈ fiber c, w c b = 1 := by
        dsimp only [w]
        have hdiv : ∑ b ∈ fiber c, py b / denom c = (∑ b ∈ fiber c, py b) / denom c := by
          rw [Finset.sum_div]
        rw [hdiv, ← hdenom_sum c]
        field_simp [hdenom_ne]
      have hq_nonneg : ∀ b ∈ fiber c, ∀ a : α, 0 ≤ condDistYX p b a := by
        intro b _ a
        exact condDistYX_nonneg p hp0 b a
      have hmix : ∀ a : α, (∑ b ∈ fiber c, w c b * (condDistYX p b) a) =
          (condDistYX p' c) a := by
        intro a
        have hterm : ∀ b ∈ fiber c, w c b * (condDistYX p b) a = p (a, b) / denom c := by
          intro b hb
          have hfb : f b = c := (Finset.mem_filter.mp hb).2
          by_cases hpy0 : py b = 0
          · have hsum0 : (∑ a' : α, p (a', b)) = 0 := by simpa [hpy_def, marginalY] using hpy0
            have hpb0 : p (a, b) = 0 := by
              have hall := (Finset.sum_eq_zero_iff_of_nonneg (fun a' _ => hp0 (a', b))).mp hsum0
              exact hall a (Finset.mem_univ a)
            rw [condDistYX_eq_zero_when_marginal_zero p b
                (by simpa [hpy_def, marginalY] using hpy0) a, hpb0]
            <;> simp
          · have hpy_pos : 0 < py b := lt_of_le_of_ne (hpy_nonneg b) (Ne.symm hpy0)
            rw [condDistYX_eq_div_when_marginal_pos p b
                (by simpa [hpy_def, marginalY] using hpy_pos) a]
            dsimp only [w]
            have hpyb : (∑ a' : α, p (a', b)) = py b := by simpa [hpy_def, marginalY] using rfl
            rw [hpyb]
            field_simp [hpy_pos.ne', hdenom_ne] <;> ring
        calc
          (∑ b ∈ fiber c, w c b * (condDistYX p b) a)
            = ∑ b ∈ fiber c, (p (a, b) / denom c) := by
              apply Finset.sum_congr rfl; intro b hb; exact hterm b hb
          _ = (∑ b ∈ fiber c, p (a, b)) / denom c := by rw [Finset.sum_div]
          _ = p' (a, c) / denom c := by
            have hp'_eq : p' (a, c) = ∑ b ∈ fiber c, p (a, b) := by
              dsimp only [p', fiberMerge]
              rw [Finset.sum_filter] <;> rfl
            rw [hp'_eq]
          _ = (condDistYX p' c) a := by
            rw [condDistYX_eq_div_when_marginal_pos p' c
                (by simpa [hdenom_def, marginalY] using hc_pos) a]
            <;> rfl
      have hmix_fun : (condDistYX p' c) = (fun a : α => ∑ b ∈ fiber c, w c b * (condDistYX p b) a) := by
        funext a
        exact (hmix a).symm
      have hj := entropy_concave (t := fiber c) (w := w c) (q := fun b => condDistYX p b)
        hw_nonneg hw_sum hq_nonneg
      have hj' : entropy (condDistYX p' c) ≥ ∑ b ∈ fiber c, w c b * entropy (condDistYX p b) := by
        rw [hmix_fun]
        exact hj
      have hscale : ∑ b ∈ fiber c, py b * entropy (condDistYX p b) =
          denom c * ∑ b ∈ fiber c, w c b * entropy (condDistYX p b) := by
        have h : ∑ b ∈ fiber c, py b * entropy (condDistYX p b) =
            ∑ b ∈ fiber c, denom c * (w c b * entropy (condDistYX p b)) := by
          apply Finset.sum_congr rfl
          intro b hb
          dsimp only [w]
          field_simp [hdenom_ne] <;> ring
        rw [h, Finset.mul_sum] <;> ring
      rw [hscale]
      exact mul_le_mul_of_nonneg_left hj' hc_pos.le
    · -- denom c = 0：两边贡献均为 0
      have hc0 : denom c = 0 := by linarith [hdenom_nonneg c]
      have hLHS : denom c * entropy (condDistYX p' c) = 0 := by rw [hc0] <;> ring
      have hpy_zero : ∀ b ∈ fiber c, py b = 0 := by
        intro b hb
        have hsum_fiber : (∑ b ∈ fiber c, py b) = 0 := by rw [← hdenom_sum c, hc0]
        have hall : ∀ b ∈ fiber c, py b = 0 :=
          (Finset.sum_eq_zero_iff_of_nonneg (fun b _ => hpy_nonneg b)).mp hsum_fiber
        exact hall b hb
      have hRHS : ∑ b ∈ fiber c, py b * entropy (condDistYX p b) = 0 := by
        apply Finset.sum_eq_zero
        intro b hb
        rw [hpy_zero b hb] <;> ring
      rw [hLHS, hRHS]
  calc
    condEntropyYX p
      = ∑ b : β, py b * entropy (condDistYX p b) := by
        rw [condEntropyYX_eq_sum p hp0] <;> rfl
    _ = ∑ c : γ, ∑ b ∈ fiber c, py b * entropy (condDistYX p b) := by
      rw [Finset.sum_fiberwise (s := (Finset.univ : Finset β)) (g := f)
        (fun b => py b * entropy (condDistYX p b))]
      <;> rfl
    _ ≤ ∑ c : γ, denom c * entropy (condDistYX p' c) := by
      apply Finset.sum_le_sum
      intro c _
      exact h_main c
    _ = condEntropyYX p' := by
      rw [condEntropyYX_eq_sum p' hp0'] <;> rfl

/-! ## 主定理 -/

/-- **数据处理不等式 (DPI)**：确定信道 / 后处理不增加互信息，
`I(X; f(Y)) ≤ I(X; Y)`。这是 math.md 命题 3（信息瓶颈有限核心）与
命题 12（跨模态裁剪单调占优）的有限形式化根基。 -/
theorem data_processing_inequality (f : β → γ) (p : α × β → ℝ)
    (hp0 : ∀ z, 0 ≤ p z) (hsum : ∑ z, p z = 1) :
    mutualInformation (fiberMerge f p) ≤ mutualInformation p := by
  have hmx : marginalX (fiberMerge f p) = marginalX p := marginalX_fiberMerge f p
  have hmx_ent : entropy (marginalX (fiberMerge f p)) = entropy (marginalX p) := by rw [hmx]
  have h1 : entropy (marginalX p) = mutualInformation p + condEntropyYX p :=
    entropy_marginalX_eq_mutualInformation_add_condEntropyYX p
  have h2 : entropy (marginalX (fiberMerge f p)) =
      mutualInformation (fiberMerge f p) + condEntropyYX (fiberMerge f p) :=
    entropy_marginalX_eq_mutualInformation_add_condEntropyYX (fiberMerge f p)
  have hcoarse : condEntropyYX p ≤ condEntropyYX (fiberMerge f p) :=
    condEntropyYX_coarsening f p hp0 hsum
  linarith [hmx_ent, h1, h2, hcoarse]

/-- 互信息非负：`0 ≤ I(X; Y)`。由 DPI 取 `f : β → Fin 1`（把 `Y` 合并为单点）得到：
此时 `I(X; f(Y)) = 0`，故 `0 ≤ I(X;Y)`。 -/
theorem mutualInformation_nonneg (p : α × β → ℝ) (hp0 : ∀ z, 0 ≤ p z)
    (hsum : ∑ z, p z = 1) : 0 ≤ mutualInformation p := by
  let f : β → Fin 1 := fun _ => (0 : Fin 1)
  let p' : α × Fin 1 → ℝ := fiberMerge f p
  have hdp : mutualInformation p' ≤ mutualInformation p :=
    data_processing_inequality (γ := Fin 1) f p hp0 hsum
  have hmy1 : ∀ u : Fin 1, marginalY p' u = 1 := by
    intro u
    have hu : u = (0 : Fin 1) := by fin_cases u <;> rfl
    dsimp only [p', marginalY, fiberMerge, f]
    rw [Finset.sum_comm]
    have h : ∑ b : β, ∑ a : α, (if f b = u then p (a, b) else 0) =
        ∑ b : β, ∑ a : α, p (a, b) := by
      apply Finset.sum_congr rfl
      intro b _
      have hfb : f b = u := by simp [f, hu]
      simp [hfb]
    rw [h]
    rw [← Finset.univ_product_univ, Finset.sum_product] at hsum
    rw [Finset.sum_comm]
    exact hsum
  have hent_my : entropy (marginalY p') = 0 := by
    rw [entropy]
    rw [Finset.sum_congr rfl (fun u _ => by rw [hmy1 u])]
    simp [Real.negMulLog_one]
  have hp'_eq : ∀ (a : α) (u : Fin 1), p' (a, u) = marginalX p a := by
    intro a u
    have hu : u = (0 : Fin 1) := by fin_cases u <;> rfl
    dsimp only [p', fiberMerge, f, marginalX]
    have hfb : ∀ b : β, f b = u := by intro b; simp [f, hu]
    simp [hu, hfb, marginalX]
  have hent_p' : entropy p' = entropy (marginalX p) := by
    rw [entropy, ← Finset.univ_product_univ, Finset.sum_product]
    apply Finset.sum_congr rfl
    intro a _
    have : ∑ u : Fin 1, Real.negMulLog (p' (a, u)) = Real.negMulLog (marginalX p a) := by
      have h₁ : (fun (u : Fin 1) => Real.negMulLog (p' (a, u))) =
                 fun (u : Fin 1) => Real.negMulLog (marginalX p a) := by
        funext u
        rw [hp'_eq a u]
      rw [h₁, Finset.sum_const]
      <;> simp
    exact this
  have hmx : marginalX p' = marginalX p := marginalX_fiberMerge (γ := Fin 1) f p
  have h0 : mutualInformation p' = 0 := by
    rw [mutualInformation, hmx, hent_my, hent_p'] <;> ring
  linarith [hdp, h0]

end DataProcessing

end Shannon
