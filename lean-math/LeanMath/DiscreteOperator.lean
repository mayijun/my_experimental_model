import Mathlib

/-!
# Z 空间能否承载离散算子变换？——数学核心的形式化

对应 math.md §3.15（新增）。回答用户问题：「Z 是连续空间，但世界的抽象概念未必都是
连续算子变换，有时需要离散算子变换——我们的框架支持吗？」

关键澄清：「离散算子」是个含混词，必须拆成**三类**，它们与本框架两条硬约束
（`Z` 保持连续、不引入语义量化瓶颈）的相容性完全不同：

1. **瓶颈离散（Kind 1，禁止）**：算子 `f : Z → Z` 的像为有限集——即把 `Z` 量化到有限
   码本。在无限 `Z` 上必非单射（定理 A），正是命题 1 / `Lossy.lean` 鸽笼在「算子作用于
   Z 自身」上的版本，丢失 `H(Z | f(Z))`。这是 AGENTS 硬约束所禁止的「Z 内语义量化瓶颈」。

2. **结构离散 / 模式开关（Kind 2，允许）**：有限模式开关 `ψ(z) = ψ_{c(z)}(z)`，选择子
   `c : Z → ι` 决定走哪个连续分支 `ψᵢ`。它在判定边界上不连续，但
     - 像保持连续（各分支把 `Z` 映入 `Z`，不坍到有限码本）；
     - **胞内单射**：分支单射 ⇒ 同一选模式胞内不碰撞（定理 C）⇒ 不引入瓶颈；
     - **复合封闭**：两个开关的复合仍是乘积索引上的开关（定理 B）⇒ 构成 `Ω` 的子幺半群。
   故「离散」落在**控制/选择结构**，`Z` 的值空间仍连续。

3. **软离散松弛（Kind 3，可训练）**：用软权重 `wᵢ(z) ≥ 0, Σwᵢ = 1` 替换硬选择
   `z ↦ Σ wᵢ(z) · ψᵢ(z)`。有限和保持连续（定理 D）⇒ 落在连续（可收缩）体制内，可微、可训；
   温度 → 0 逐点恢复定理 C 的硬开关。

4. **边界（诚实）**：硬开关（Kind 2）不连续 ⇒ 不是任何常数下的 Lipschitz 映射（定理 E，
   `LipschitzWith.continuous` 的反用）⇒ Banach 全局不动点定理不直接适用；但在胞不变 +
   各分支收缩时，每个收缩分支在其胞内仍有唯一不动点（逐胞 Banach，见 math.md §3.15 正文，
   本文件给出 `hardSwitch` 作为不连续的具体 witness）。

核心结论：**Z 空间的算子支持离散变换——前提是「离散」落在算子的控制结构（模式 / 路由），
而非 Z 的值空间。** 把 `Z` 量化到有限码本（Kind 1）才是被禁止的；模式开关（Kind 2）与
软松弛（Kind 3）与既有契约完全兼容，且与 `§3.9` 算子谱系、`Semigroup.lean` 幺半群、
`Contractive.lean` 收缩复合、`Lossy.lean` 鸽笼都对齐。

本文件对任意类型 `Z` 成立（代数部分）；分析部分（连续 / Lipschitz）对度量 / 拓扑空间成立。
不依赖测度论，无 `sorry` / `axiom`。
-/

open Filter (Tendsto atTop)
open scoped Topology NNReal

namespace DiscreteOperator

universe u

/-! ## Kind 1：瓶颈离散——有限像算子在无限 Z 上必非单射 -/

/-- 瓶颈离散算子：像为有限集（等价于映射到有限码本，即量化）。
    这正是 `g : Z → 𝒱^L` 的算子内版本——把 `Z` 压到有限点集。 -/
def IsFiniteImage {Z : Type*} (f : Z → Z) : Prop := Set.Finite (Set.range f)

/-- **定理 A**：无限 `Z` 上的有限像算子必非单射（Kind 1 是瓶颈）。

    这是 `Lossy.lean` 鸽笼在「算子作用于 Z 自身」上的版本：像有限 ⟹ 必碰撞 ⟹
    丢失 `H(Z | f(Z))`。它精确刻画了 AGENTS 硬约束「Z 不引入语义量化瓶颈」所禁止的对象：
    **有限像的算子**就是量化算子，无论它写成 `argmax`、`VQ` 还是最近邻投影。 -/
theorem finite_image_noninjective_of_infinite {Z : Type u} [Infinite Z] [DecidableEq Z]
    (f : Z → Z) (hfin : IsFiniteImage f) :
    ∃ z₁ z₂ : Z, z₁ ≠ z₂ ∧ f z₁ = f z₂ := by
  by_contra hno
  push Not at hno
  have hinj : Function.Injective f := by
    intro a b heq
    by_contra hne
    exact hno a b hne heq
  have : Finite Z := by
    exact?
  exact?

/-! ## Kind 2：结构离散——模式开关算子及其子幺半群结构 -/

/-- 模式开关算子（Kind 2）：选择子 `sel` 决定走哪个分支 `branch`。
    `apply z = branch (sel z) z`。`ι` 为模式索引；`ι` 有限时 = 有限离散模式。
    对应 math.md §3.15 的「控制结构离散、值空间连续」。 -/
structure SwitchOp (Z : Type u) : Type (u + 1) where
  ι : Type u
  sel : Z → ι
  branch : ι → (Z → Z)

namespace SwitchOp

variable {Z : Type u}

/-- 作用：`z ↦ branch (sel z) z`。 -/
def apply (s : SwitchOp Z) (z : Z) : Z := s.branch (s.sel z) z

/-- 有限模式：索引类型有限（真正的「有限离散模式」）。 -/
def IsFinite (s : SwitchOp Z) : Prop := Nonempty (Fintype s.ι)

/-- 恒等开关（单分支 = id），`Ω` 的单位元（§3.9 式 30）。命名 `idOp` 以避开内置 `id`。 -/
def idOp : SwitchOp Z where
  ι := PUnit
  sel := fun _ => PUnit.unit
  branch := fun _ => id

/-- 复合：两个开关的复合是乘积索引上的开关（胞加细）。

    这证明**「离散算子复合仍为离散算子」**——开关族在复合下封闭，构成 `Ω` 的子幺半群。
    承接 `Affine.lean` / `Semigroup.lean` 的同一模式：复合律是函数复合的表示同态。 -/
def comp (s₁ s₂ : SwitchOp Z) : SwitchOp Z where
  ι := s₁.ι × s₂.ι
  sel z := (s₁.sel (s₂.branch (s₂.sel z) z), s₂.sel z)
  branch p := s₁.branch p.1 ∘ s₂.branch p.2

/-- **定理 B（表示同态）**：开关的复合 = 函数的复合。
    `apply (comp s₁ s₂) = apply s₁ ∘ apply s₂`，故 `SwitchOp` 嵌入 `Op Z`（`Semigroup.lean`）
    保持复合——开关族是 `Ω` 子幺半群的代数保证。 -/
theorem comp_apply (s₁ s₂ : SwitchOp Z) (z : Z) :
    (comp s₁ s₂).apply z = s₁.apply (s₂.apply z) := by
  dsimp only [apply, comp]
  rfl

/-- 恒等开关的作用 = 恒等函数。 -/
theorem idOp_apply (z : Z) : (idOp : SwitchOp Z).apply z = z := by
  simp [idOp, apply]

/-- 有限模式复合封闭：两个有限开关的复合仍是有限开关（乘积 `Fintype`）。 -/
theorem comp_finite (s₁ s₂ : SwitchOp Z) (h₁ : s₁.IsFinite) (h₂ : s₂.IsFinite) :
    (comp s₁ s₂).IsFinite := by
  rcases h₁ with ⟨i₁⟩
  rcases h₂ with ⟨i₂⟩
  letI : Fintype s₁.ι := i₁
  letI : Fintype s₂.ι := i₂
  have h : Nonempty (Fintype (s₁.ι × s₂.ι)) := ⟨inferInstance⟩
  simpa [IsFinite, comp] using h

/-- 恒等开关是有限模式。 -/
theorem idOp_finite : (idOp : SwitchOp Z).IsFinite := by
  have h : Nonempty (Fintype PUnit) := ⟨inferInstance⟩
  simpa [IsFinite, idOp] using h

/-- **定理 C（胞内单射 = 不引入瓶颈）**：分支单射 ⇒ 同一选模式胞内不碰撞。

    对比定理 A：瓶颈算子把整个 `Z` 坍到有限集（任意两点都可能碰撞）；开关算子只在选择子
    `sel` 已经区分的不同胞之间才可能把点映到同值，**胞内保持单射**。故「结构离散」≠「量化」：
    离散的是选择（哪个分支），不是值空间——这正是 Kind 2 被允许、Kind 1 被禁止的分界线。 -/
theorem injective_on_cells (s : SwitchOp Z)
    (hinj : ∀ i : s.ι, Function.Injective (s.branch i)) :
    ∀ z₁ z₂ : Z, s.sel z₁ = s.sel z₂ → s.apply z₁ = s.apply z₂ → z₁ = z₂ := by
  intro z₁ z₂ hsel heq
  have hb : s.branch (s.sel z₁) z₁ = s.branch (s.sel z₁) z₂ := by
    simpa [apply, hsel] using heq
  exact @hinj (s.sel z₁) z₁ z₂ hb

end SwitchOp

/-! ## 具体实例：`hardSwitch`——一个不量化 Z 的离散算子（Kind 2 的活例子） -/

/-- `hardSwitch x = if 0 ≤ x then x + 1 else x - 1`。

    它是 Kind 2 的具体 witness：
    - 在 0 处不连续（左极限 -1 ≠ 取值 1）；
    - 像 = (-∞,-1) ∪ [1,∞)，无限 ⇒ 非瓶颈（不满足定理 A 的有限像前提）；
    - 两个分支 `x ↦ x ± 1` 均单射 ⇒ 胞内单射（定理 C 实例）。
    它证明「离散算子」不必量化 `Z`：不连续可以，只要像不坍到有限集。 -/
noncomputable def hardSwitch : ℝ → ℝ := fun x => if 0 ≤ x then x + 1 else x - 1

/-- 趋于 0 的负序列：`seq n = -1/(n+2) < 0`，用于见证 `hardSwitch` 在 0 处不连续。 -/
noncomputable def seq : ℕ → ℝ := fun n => -((1 : ℝ) / ((n : ℝ) + 2))

/-- `hardSwitch` 的像无限 ⇒ 它**不是**瓶颈离散算子（不满足 `IsFiniteImage`）。 -/
theorem hardSwitch_not_finite_image : ¬ IsFiniteImage hardSwitch := by
  intro hfin
  have hsub : Set.range (fun n : ℕ => ((n : ℝ) + 1)) ⊆ Set.range hardSwitch := by
    intro y hy
    rcases hy with ⟨n, rfl⟩
    refine ⟨(n : ℝ), ?_⟩
    have hnz : (0 : ℝ) ≤ (n : ℝ) := by exact_mod_cast Nat.cast_nonneg n
    simp [hardSwitch, hnz]
  have hinj : Function.Injective (fun n : ℕ => ((n : ℝ) + 1)) := by
    intro m n h
    simp at h
    exact_mod_cast h
  have : Set.Infinite (Set.range (fun n : ℕ => ((n : ℝ) + 1))) :=
    Set.infinite_range_of_injective hinj
  have hinf : Set.Infinite (Set.range hardSwitch) := Set.Infinite.mono hsub this
  exact hinf hfin

/-- `hardSwitch` 不连续（在 0 处左极限 -1 ≠ 取值 1）。
    结合定理 E，这给出一个**不连续 ⇒ 非 Lipschitz ⇒ 非收缩**的具体实例。 -/
theorem hardSwitch_not_continuous : ¬ Continuous hardSwitch := by
  intro hc
  have hc0 : ContinuousAt hardSwitch 0 := hc.continuousAt
  have ha_neg : ∀ n : ℕ, seq n < 0 := by
    intro n
    simp [seq]
    have h₂ : (0 : ℝ) < 1 / ((n : ℝ) + 2) := by positivity
    linarith
  have h_le1 : ∀ n : ℕ, (0 : ℝ) ≤ (1 : ℝ) / ((n : ℝ) + 2) := by
    intro n; positivity
  have h_le2 : ∀ n : ℕ, (1 : ℝ) / ((n : ℝ) + 2) ≤ (1 : ℝ) / ((n : ℝ) + 1) := by
    intro n
    have h₂ : (0 : ℝ) ≤ (n : ℝ) := by exact_mod_cast Nat.cast_nonneg n
    have h₃ : (n : ℝ) + 1 ≤ (n : ℝ) + 2 := by linarith
    apply one_div_le_one_div_of_le
    · positivity
    · exact h₃
  have h_one_div_add1 : Tendsto (fun n : ℕ => (1 : ℝ) / ((n : ℝ) + 1)) atTop (𝓝 0) :=
    tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)
  have h₆ : Tendsto (fun n : ℕ => (1 : ℝ) / ((n : ℝ) + 2)) atTop (𝓝 0) :=
    squeeze_zero h_le1 h_le2 h_one_div_add1
  have hneg : Tendsto (fun n : ℕ => -((1 : ℝ) / ((n : ℝ) + 2))) atTop (𝓝 0) := by
    simpa using h₆.neg
  have ha_tendsto : Tendsto seq atTop (𝓝 0) := by
    convert hneg using 1
    funext n
    simp [seq]
  have hval : ∀ n : ℕ, hardSwitch (seq n) = seq n - 1 := by
    intro n
    have h₃ : ¬ (0 : ℝ) ≤ seq n := by linarith [ha_neg n]
    simp [hardSwitch, h₃]
  have hmap1 : Tendsto (hardSwitch ∘ seq) atTop (𝓝 (hardSwitch 0)) :=
    hc0.tendsto.comp ha_tendsto
  have hsub2 : (hardSwitch ∘ seq) = (fun n : ℕ => seq n - 1) := by
    funext n
    exact hval n
  have hmap2 : Tendsto (hardSwitch ∘ seq) atTop (𝓝 (-1)) := by
    rw [hsub2]
    have hconst : Tendsto (fun _ : ℕ => (1 : ℝ)) atTop (𝓝 1) := tendsto_const_nhds
    have h : Tendsto (fun n : ℕ => seq n - 1) atTop (𝓝 (0 - 1)) := ha_tendsto.sub hconst
    simpa using h
  have h1 : hardSwitch 0 = 1 := by simp [hardSwitch]
  rw [h1] at hmap1
  have heq : (1 : ℝ) = -1 := tendsto_nhds_unique hmap1 hmap2
  norm_num at heq

/-! ## Kind 3：软离散松弛——连续混合保持连续（可训练 / 可收缩体制） -/

/-- **定理 D**：软权重混合 `z ↦ Σ_{i ∈ s} wᵢ(z) · ψᵢ(z)` 保持连续。

    训练时用 softmax / sigmoid 软路由（Kind 3）得到的是连续算子，可微、且若各分支收缩
    则混合仍收缩（`Contractive.contraction_comp` 的逐点推广）；温度 → 0 时逐点恢复
    定理 C 的硬开关。这是「安全上匝道」：先在连续体制内训，推理时再硬化。 -/
theorem soft_mixture_continuous {Z : Type*} [TopologicalSpace Z] [AddCommGroup Z]
    [ContinuousAdd Z] [Module ℝ Z] [ContinuousSMul ℝ Z] {ι : Type*} [DecidableEq ι]
    (s : Finset ι)
    (w : ι → (Z → ℝ)) (ψ : ι → (Z → Z))
    (hw : ∀ i, Continuous (w i)) (hψ : ∀ i, Continuous (ψ i)) :
    Continuous (fun z : Z => ∑ i ∈ s, (w i z) • (ψ i z)) := by
  let P : Finset ι → Prop := fun t =>
    Continuous (fun z : Z => ∑ i ∈ t, (w i z) • (ψ i z))
  have hterm : ∀ i : ι, Continuous (fun z : Z => (w i z) • (ψ i z)) := by
    intro i
    exact continuous_smul.comp₂ (hw i) (hψ i)
  have hmain : ∀ (t : Finset ι), P t := by
    intro t
    induction t using Finset.induction with
    | empty =>
      simp [P]
      exact continuous_const
    | @insert i s hnot ih =>
      dsimp only [P] at ih ⊢
      have hit : Continuous (fun z : Z => (w i z) • (ψ i z)) := hterm i
      have h : Continuous (fun z : Z =>
          (w i z) • (ψ i z) + ∑ j ∈ s, (w j z) • (ψ j z)) := hit.add ih
      have hgoal : (fun z : Z => ∑ j ∈ (insert i s), w j z • ψ j z) =
          (fun z : Z => w i z • ψ i z + ∑ j ∈ s, w j z • ψ j z) := by
        funext z
        rw [Finset.sum_insert hnot]
      rwa [hgoal]
  exact hmain s

/-! ## 定理 E：边界——Lipschitz（含收缩）必连续，故硬开关不可能全局收缩 -/

/-- **定理 E（边界）**：Lipschitz（含收缩 `K < 1`）映射必连续。

    故硬开关（Kind 2，不连续）**不是**任何常数下的 Lipschitz 映射，因此不满足 Banach
    不动点定理的前提——**全局**收缩保证对它失效。这精确划定了 Kind 2 与 §3.7.3 PSCO
    收缩体制的边界：PSCO 的并行扫描 / 不动点闭式假设连续收缩分支；硬开关需走「逐胞
    收缩 + 胞不变」路线（见 math.md §3.15 正文），或在训练时用 Kind 3 软松弛。 -/
theorem lipschitz_implies_continuous {α β : Type*} [PseudoMetricSpace α] [PseudoMetricSpace β]
    {K : NNReal} {f : α → β} (h : LipschitzWith K f) : Continuous f :=
  h.continuous

/-- 不连续 ⇒ 对任意常数 `K` 都不是 Lipschitz（定理 E 的逆否，定量边界）。 -/
theorem discontinuous_not_lipschitz {α β : Type*} [PseudoMetricSpace α] [PseudoMetricSpace β]
    {f : α → β} (hnc : ¬ Continuous f) : ∀ K : NNReal, ¬ LipschitzWith K f := by
  intro K hK
  exact hnc (lipschitz_implies_continuous hK)

/-- 实例：`hardSwitch` 不连续 ⇒ 不是任何 `K` 下的 Lipschitz ⇒ 不是收缩。 -/
example : ∀ K : NNReal, ¬ LipschitzWith K hardSwitch :=
  discontinuous_not_lipschitz hardSwitch_not_continuous

end DiscreteOperator
