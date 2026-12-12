import Mathlib

/-!
# 外部验证器与伪配对闭环的有限代数边界（DEV §2.2.44）

本文件只形式化三条与“用伪配对训练 Z 对应”直接相关的有限命题：

* `positive_only_const_zero`：常数嵌入使正例距离损失为 0；
* `positive_only_nonneg`：正例距离损失非负；
* `negative_hinge_const_eq` / `negative_hinge_const_strict_pos`：非空负例集上，
  常数嵌入的 hinge 损失严格为正；
* `positive_zero_set_equivariant`：正例零集对任意映射复合封闭，即正例约束
  不固定 Z 的坐标系。

这些是列表上的代数恒等式，**不**证明优化收敛、验证器噪声下的泛化、
hinge 可行解存在性，或任何训练收益。
-/

namespace ValidatorPairing

variable {α : Type*}

/-- 正例距离损失：对配对列表求和 `‖e i - e j‖`。 -/
def posLoss {V : Type*} [SeminormedAddCommGroup V]
    (e : α → V) (pairs : List (α × α)) : ℝ :=
  (pairs.map (fun p => ‖e p.1 - e p.2‖)).sum

/-- V1：常数嵌入使正例距离损失恰为 0。 -/
theorem positive_only_const_zero {V : Type*} [SeminormedAddCommGroup V]
    (pairs : List (α × α)) (c : V) :
    posLoss (fun _ => c) pairs = 0 := by
  simp [posLoss]

/-- V1：正例距离损失非负。 -/
theorem positive_only_nonneg {V : Type*} [SeminormedAddCommGroup V]
    (e : α → V) (pairs : List (α × α)) :
    0 ≤ posLoss e pairs := by
  unfold posLoss
  apply List.sum_nonneg
  intro x hx
  rw [List.mem_map] at hx
  obtain ⟨p, _hp, rfl⟩ := hx
  exact norm_nonneg _

/-- 负例 hinge 损失：`Σ max 0 (m - ‖e i - e j‖)`。 -/
def negLoss {V : Type*} [SeminormedAddCommGroup V]
    (e : α → V) (pairs : List (α × α)) (m : ℝ) : ℝ :=
  (pairs.map (fun p => max 0 (m - ‖e p.1 - e p.2‖))).sum

/-- V2：常数嵌入下每个负例对贡献 `max 0 m`。 -/
theorem negative_hinge_const_eq {V : Type*} [SeminormedAddCommGroup V]
    (pairs : List (α × α)) (c : V) (m : ℝ) :
    negLoss (fun _ => c) pairs m = pairs.length * max 0 m := by
  unfold negLoss
  induction pairs with
  | nil => simp
  | cons p ps ih =>
      simp only [sub_self, norm_zero, sub_zero] at ih ⊢
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add,
        Nat.cast_one]
      rw [ih]
      ring

/-- V2：非空负例集且 `m > 0` 时，常数嵌入的 hinge 损失严格为正。 -/
theorem negative_hinge_const_strict_pos {V : Type*} [SeminormedAddCommGroup V]
    (pairs : List (α × α)) (c : V) {m : ℝ}
    (hne : pairs ≠ []) (hm : 0 < m) :
    0 < negLoss (fun _ => c) pairs m := by
  rw [negative_hinge_const_eq]
  have hlen : (0 : ℝ) < pairs.length := by
    exact_mod_cast List.length_pos_iff.mpr hne
  have hmax : 0 < max 0 m := lt_of_lt_of_le hm (le_max_right _ _)
  exact mul_pos hlen hmax

/-- V3：若所有正例对在 `e` 下距离为 0，则任意 `f : V → V` 复合后仍为 0。

因此正例零集对任意重参数化封闭：正例只压类内差异，不固定代表点坐标。 -/
theorem positive_zero_set_equivariant {V : Type*}
    (e : α → V) (pairs : List (α × α))
    (h : ∀ p ∈ pairs, e p.1 = e p.2) (f : V → V) :
    ∀ p ∈ pairs, f (e p.1) = f (e p.2) := by
  intro p hp
  rw [h p hp]

end ValidatorPairing
