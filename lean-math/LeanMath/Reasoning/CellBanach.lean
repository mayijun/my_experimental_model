import Mathlib
import LeanMath.Reasoning.DiscreteOperator

/-!
# 逐胞 Banach 不动点定理（§3.15 胞内 Banach 的形式化）

对应 math.md §3.15 正文与 `DiscreteOperator.lean` 定理 E 的边界注记：

> 硬开关（Kind 2）不连续 ⇒ 不满足全局 Lipschitz/收缩 ⇒ 全局 Banach 不动点定理不直接适用；
> 但在 **胞不变 + 各分支收缩** 时，每个收缩分支在其胞内仍有唯一不动点（逐胞 Banach）。

本文件把这段 prose 机械化。核心是 mathlib 的 `ContractingWith.exists_fixedPoint'`：
一个在**完备子集** `s` 上前向不变、并在 `s` 上收缩的自映射，在 `s` 内存在不动点。

关键的诚实性修正：prose 隐含了「胞是完备的」这一前提，形式化必须显式写出——
- 对**连续**选择子 `sel`（Kind 3 软松弛 / PSCO 连续分支体制），胞是闭集（T1 空间中单点闭），
  故在完备空间中自动完备（`isComplete_cell_of_continuous_sel`）；
- 对**硬开关** Kind 2（如 `hardSwitch`），胞是半开区间（`[0,∞)` 闭但 `(-∞,0)` 开），
  开胞不完备，故硬开关的逐胞 Banach 要求取闭胞或先软松弛——这正是 prose「边界」的精确内容。

不依赖测度论，无 `sorry` / `axiom`。
-/

open scoped NNReal
open Set (MapsTo)

namespace DiscreteOperator
namespace SwitchOp

universe u

variable {Z : Type u}

/-- 第 `i` 个选模式胞：选择子 `sel` 取值 `i` 的点集。对应 math.md §3.15 的「胞」。 -/
def cell (s : SwitchOp Z) (i : s.ι) : Set Z := {z | s.sel z = i}

variable [MetricSpace Z] [CompleteSpace Z] {K : NNReal} {s : SwitchOp Z}

/-- **逐胞 Banach 不动点定理（§3.15 胞内 Banach）**：

若分支 `branch i` 全局收缩（`ContractingWith K`）、其胞 `cell i` 前向不变（`MapsTo`）、
且该胞是完备子集，则胞内存在 `branch i` 的不动点。

这是 `DiscreteOperator.lean` 定理 E（Lipschitz⇒连续，故硬开关非全局收缩）边界的精确反面：
全局收缩失效时，只要落到「分支收缩 + 胞不变 + 胞完备」体制内，Banach 在胞内逐点成立。
形式化把 prose 隐含的「胞完备」前提显式化。 -/
theorem cell_fixedPoint (i : s.ι)
    (hcon : ContractingWith K (s.branch i))
    (hmt : MapsTo (s.branch i) (s.cell i) (s.cell i))
    (hsc : IsComplete (s.cell i))
    (x₀ : Z) (hx₀ : x₀ ∈ s.cell i)
    (hfin : edist x₀ (s.branch i x₀) ≠ (⊤ : ENNReal)) :
    ∃ y ∈ s.cell i, Function.IsFixedPt (s.branch i) y := by
  have hf' : ContractingWith K (hmt.restrict (s.branch i) (s.cell i) (s.cell i)) :=
    hcon.restrict hmt
  rcases hf'.exists_fixedPoint' hsc hmt (hxs := hx₀) hfin with ⟨y, hy_mem, hfix, _, _⟩
  exact ⟨y, hy_mem, hfix⟩

/-- 度量空间中任意两点的扩展距离恒有限（`≠ ⊤`），故 `cell_fixedPoint` 的 `hfin` 前提
对 `PseudoMetricSpace` 自动成立——这是把 `exists_fixedPoint'` 落到普通度量空间的便利桥。 -/
theorem edist_cell_step_ne_top (i : s.ι) (x₀ : Z) :
    edist x₀ (s.branch i x₀) ≠ (⊤ : ENNReal) := by
  exact edist_ne_top x₀ (s.branch i x₀)

/-- 连续选择子 ⇒ 每个胞是闭集（T1 空间中单点集闭 ⇒ 原像闭），故在完备空间中胞自动完备。

这给出胞完备前提的一条可判定充分条件：在 Kind 3 软松弛 / PSCO 连续分支体制下，
`sel` 连续，逐胞 Banach 的完备性前提免费成立。 -/
theorem isComplete_cell_of_continuous_sel (i : s.ι) [TopologicalSpace s.ι] [T1Space s.ι]
    (hsel : Continuous s.sel) : IsComplete (s.cell i) := by
  have hclosed : IsClosed (s.cell i) := by
    have : s.cell i = s.sel ⁻¹' ({i} : Set s.ι) := by ext z; simp [cell]
    rw [this]
    exact (isClosed_singleton : IsClosed ({i} : Set s.ι)).preimage hsel
  exact hclosed.isComplete

/-- 组合版：连续 `sel` + 分支收缩 + 胞前向不变 ⇒ 胞内不动点（无需手工提供完备性证明）。 -/
theorem cell_fixedPoint_of_continuous_sel (i : s.ι) [TopologicalSpace s.ι] [T1Space s.ι]
    (hsel : Continuous s.sel)
    (hcon : ContractingWith K (s.branch i))
    (hmt : MapsTo (s.branch i) (s.cell i) (s.cell i))
    (x₀ : Z) (hx₀ : x₀ ∈ s.cell i) :
    ∃ y ∈ s.cell i, Function.IsFixedPt (s.branch i) y :=
  cell_fixedPoint i hcon hmt (isComplete_cell_of_continuous_sel i hsel) x₀ hx₀
    (edist_cell_step_ne_top i x₀)

end SwitchOp
end DiscreteOperator
