/-
§3.7.3 谱夹层与 §3.7.1 收缩条件 ρ<1 的精确关系（§3.7.3 的谱夹层边界）。

math.md §3.7.1 的收敛条件是谱半径 ρ(J) < 1；§3.7.3 的谱夹层是**逐维**
    δ < ã_{h,i} < 1-γ        （δ > 0）
只对**对角矩阵** Ã_h = diag(ã_h) 成立，此时谱就是对角元多重集，ρ(Ã_h) = max_i |ã_{h,i}|。

本文件在不引入 mathlib 赋范代数谱半径重型理论的前提下，直接在对角元层面形式化两者的强弱：

  1. `sandwich v → contracting v`：正夹层（δ > 0 下界 + 逐维 < 1）蕴含存在统一模 u < 1
     使 |v_i| ≤ u，即 ρ < 1——夹层**严格强于** ρ<1 的收缩侧；
  2. `contracting v`（ρ<1）蕴含对角迭代逐坐标 → 0（收敛）；
  3. `¬ (contracting v → sandwich v)`：存在负特征值 witness（v = -1/2），|v| = 1/2 < 1
     （ρ<1、收敛成立）但 v < 0 被正夹层 δ > 0 排除——这正是 §3.7.3 的谱夹层边界 的「负特征值
     振荡收敛」反例，证明 ρ<1 **不蕴含**夹层。

结论：谱夹层 = 收缩条件 ρ<1 **与**「禁止一步塌缩 / 负特征值（δ 下界）」的**合取**，
严格强于 ρ<1，二者不可等价混用。
-/

import Mathlib

open scoped BigOperators
open scoped Topology

namespace SpectralSandwich

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- 对角算子 `diag(v)` 作用在 `ι → ℝ` 上：逐维缩放 `x ↦ v * x`。
    对应 §3.7.3 的 Ã_h = diag(ã_h)（对角时特征值 = 对角元）。 -/
def diagOp (v : ι → ℝ) : (ι → ℝ) → (ι → ℝ) := fun x i => v i * x i

/-! ## 对角算子迭代的逐点闭式 -/

/-- `diagOp v` 的 k 次迭代逐坐标等于 `(v i)^k * x i`。 -/
theorem diagOp_pow_apply (v : ι → ℝ) (k : ℕ) (x : ι → ℝ) (i : ι) :
    ((diagOp v)^[k] x) i = (v i) ^ k * x i := by
  induction k with
  | zero => simp
  | succ k ih =>
      have h1 : (diagOp v)^[k + 1] x = diagOp v ((diagOp v)^[k] x) :=
        Function.iterate_succ_apply' (diagOp v) k x
      rw [h1]
      have h2 : (diagOp v ((diagOp v)^[k] x)) i = v i * (((diagOp v)^[k] x) i) := by
        simp [diagOp]
      rw [h2, ih]
      ring

/-! ## 有限集上严格小于 1 ⇒ 存在统一严格上界 -/

/-- 有限集上若 `f x < b` 处处成立，则存在 `c < b` 统一支配 `f`（有限最大值可达）。
    这是「对角元逐维 < 1 ⇒ 存在 u < 1 使 max |v_i| ≤ u」的组合根基——
    无穷集上该结论为假，故必须显式使用 `ι` 的有限性。 -/
lemma exists_strict_upper_bound {β : Type*} [DecidableEq β] {s : Finset β} {f : β → ℝ} {b : ℝ}
    (h : ∀ x ∈ s, f x < b) : ∃ c : ℝ, c < b ∧ ∀ x ∈ s, f x ≤ c := by
  by_cases hs : s.Nonempty
  · let s' : Finset ℝ := s.image f
    have hne' : s'.Nonempty := by
      rcases hs with ⟨x, hx⟩
      exact ⟨f x, Finset.mem_image_of_mem f hx⟩
    let c : ℝ := s'.max' hne'
    have hc_lt : c < b := (Finset.max'_lt_iff s' hne').mpr fun y hy => by
      rcases Finset.mem_image.mp hy with ⟨x, hx, rfl⟩
      exact h x hx
    have h_le : ∀ (y : ℝ), y ∈ s' → y ≤ c :=
      (Finset.max'_le_iff s' hne').mp (le_refl c)
    have h_bound : ∀ x ∈ s, f x ≤ c := fun x hx =>
      h_le (f x) (Finset.mem_image_of_mem f hx)
    exact ⟨c, hc_lt, h_bound⟩
  · refine ⟨b - 1, by linarith, fun x hx => ?_⟩
    exfalso
    exact hs ⟨x, hx⟩

/-! ## 两个条件：ρ<1 侧（contracting）与夹层侧（sandwich） -/

/-- ρ<1 侧（对角）：存在统一模 `u ∈ [0,1)` 使 `|v_i| ≤ u`。对角矩阵中这正是 `ρ(v) < 1`。 -/
def contracting (v : ι → ℝ) : Prop :=
  ∃ u : ℝ, 0 ≤ u ∧ u < 1 ∧ ∀ i : ι, |v i| ≤ u

/-- 谱夹层侧：存在 `δ > 0` 使逐维 `δ < v_i < 1`（正下界排除负特征值与一步塌缩）。 -/
def sandwich (v : ι → ℝ) : Prop :=
  ∃ δ : ℝ, 0 < δ ∧ ∀ i : ι, δ < v i ∧ v i < 1

/-! ## 夹层 ⟹ ρ<1（严格强） -/

/-- 谱夹层蕴含 ρ<1：正夹层给出的 `v_i < 1`（有限 ⇒ 统一 `u < 1`）与 `δ < v_i`（⇒ `|v_i| = v_i`）
    合起来即 `|v_i| ≤ u < 1`。这说明夹层是比 ρ<1 更强的条件。 -/
theorem sandwich_implies_contracting {v : ι → ℝ} (h : sandwich v) : contracting v := by
  rcases h with ⟨δ, hδ_pos, hv⟩
  by_cases hne : Nonempty ι
  · -- 非空：取统一严格上界 u<1，由 δ>0 得 u ≥ v_i > 0，再用 |v_i| = v_i。
    have hlt : ∀ i : ι, v i < 1 := fun i => (hv i).2
    rcases exists_strict_upper_bound (s := Finset.univ) (f := v) (b := 1)
        (fun x _ => hlt x) with ⟨u, hu_lt_one, hu_bound⟩
    have ⟨i⟩ := hne
    have hv_i_pos : 0 < v i := lt_trans hδ_pos (hv i).1
    have hu_nonneg : 0 ≤ u := le_of_lt (lt_of_lt_of_le hv_i_pos (hu_bound i (Finset.mem_univ i)))
    refine ⟨u, hu_nonneg, hu_lt_one, fun j => ?_⟩
    have hvj_pos : 0 < v j := lt_trans hδ_pos (hv j).1
    rw [abs_of_pos hvj_pos]
    exact hu_bound j (Finset.mem_univ j)
  · -- ι 为空：∀ i 空真，直接取 u = 0。
    refine ⟨(0 : ℝ), by norm_num, by norm_num, fun i => ?_⟩
    exfalso
    exact hne ⟨i⟩

/-! ## ρ<1 ⟹ 对角迭代逐坐标收敛到 0 -/

/-- 对角矩阵 ρ<1（`contracting`）⟹ 任意初值的迭代逐坐标趋于 0（收敛）。
    这是 §3.7.1 `ρ(J)<1 ⇒ J^k → 0` 在对角情形的具体形式。 -/
theorem contracting_implies_iterates_tendsto_zero {v : ι → ℝ} (h : contracting v)
    (x : ι → ℝ) (i : ι) :
    Filter.Tendsto (fun k : ℕ => ((diagOp v)^[k] x) i) Filter.atTop (𝓝 0) := by
  rcases h with ⟨u, _, hu_lt_one, hu_bound⟩
  have hvi_le : |v i| ≤ u := hu_bound i
  have hvi_nonneg : 0 ≤ |v i| := abs_nonneg (v i)
  have hvi_lt_one : |v i| < 1 := lt_of_le_of_lt hvi_le hu_lt_one
  have h_pow_zero : Filter.Tendsto (fun k : ℕ => (|v i|) ^ k) Filter.atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one hvi_nonneg hvi_lt_one
  have h_abs_pow : ∀ k : ℕ, |(v i) ^ k * x i| ≤ (|v i|) ^ k * |x i| := by
    intro k
    rw [abs_mul, abs_pow]
  have hg : Filter.Tendsto (fun k : ℕ => (|v i|) ^ k * |x i|) Filter.atTop (𝓝 0) := by
    simpa [mul_zero] using h_pow_zero.mul_const (|x i|)
  have h_abs_tendsto : Filter.Tendsto (fun k : ℕ => |(v i) ^ k * x i|) Filter.atTop (𝓝 0) :=
    squeeze_zero (fun k => abs_nonneg ((v i) ^ k * x i)) h_abs_pow hg
  have h_main : Filter.Tendsto (fun k : ℕ => (v i) ^ k * x i) Filter.atTop (𝓝 0) := by
    have hiff := tendsto_zero_iff_abs_tendsto_zero (l := Filter.atTop) (f := (fun k : ℕ => (v i) ^ k * x i))
    exact hiff.2 h_abs_tendsto
  have h_eq : (fun k : ℕ => ((diagOp v)^[k] x) i) = fun k : ℕ => (v i) ^ k * x i := by
    funext k
    exact diagOp_pow_apply v k x i
  rw [h_eq]
  exact h_main

/-! ## 反例：ρ<1 不蕴含夹层（负特征值） -/

/-- 存在对角元 `v` 满足 ρ<1（`contracting`）但**不**满足谱夹层（`¬ sandwich`）：
    取 `v = -1/2`，则 `|v| = 1/2 < 1`（ρ<1、迭代收敛），但 `v < 0` 被正下界 `δ > 0` 排除。
    这是 §3.7.3 的谱夹层边界 的「负特征值振荡收敛」反例，证明 ρ<1 与夹层**不等价**。 -/
theorem exists_contracting_not_sandwich [Nonempty ι] :
    ∃ (v : ι → ℝ), contracting v ∧ ¬ sandwich v := by
  have hne : Nonempty ι := by infer_instance
  rcases hne with ⟨i₀⟩
  let v : ι → ℝ := fun j => if j = i₀ then -(1 : ℝ) / 2 else 0
  refine ⟨v, ?_, ?_⟩
  · -- contracting：取 u = 1/2；v 只在 i₀ 处取 -1/2，其余为 0
    refine ⟨(1 : ℝ) / 2, by norm_num, by norm_num, fun j => ?_⟩
    have : |v j| ≤ (1 : ℝ) / 2 := by
      unfold v
      by_cases h : j = i₀ <;> simp [h, abs] <;> norm_num
    exact this
  · -- ¬ sandwich：任何 δ > 0 都不可能有 δ < v i₀ = -1/2
    intro h
    rcases h with ⟨δ, hδ_pos, hv⟩
    have h1 : δ < v i₀ := (hv i₀).1
    have h2 : v i₀ = -(1 : ℝ) / 2 := by simp [v]
    rw [h2] at h1
    linarith

/-- 主结论：谱夹层**严格强于** ρ<1。
    `sandwich → contracting` 成立（夹层 ⟹ 收敛契约），但反向不成立（负特征值反例）。 -/
theorem sandwich_strictly_stronger_than_rho_lt_one [Nonempty ι] :
    (∀ (v : ι → ℝ), sandwich v → contracting v) ∧
      ¬ (∀ (v : ι → ℝ), contracting v → sandwich v) := by
  constructor
  · intro v h
    exact sandwich_implies_contracting h
  · intro hall
    rcases exists_contracting_not_sandwich (ι := ι) with ⟨v, hc, hns⟩
    exact hns (hall v hc)

end SpectralSandwich
