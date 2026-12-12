import Mathlib

/-! # 教师键控的样本级对比：中心化偏置、margin 保持与 softplus 正性

对应 `math/active.md` §2.2.36。教师 key 固定，学生 query 由内容池化经投影头得到；
本文件只验证三条有限维代数/分析事实：

1. 对固定 query，key 减均值只改变逐 query 的常数偏置；
2. 若教师 key 的单位化内积 margin 为 `m`，学生 query 与真实 query 的距离不超过
   `ε`，则 `2ε < m` 时正 key 的内积仍严格大于负 key（条件性排序保持）；
3. pairwise sigmoid 的 softplus 在任意有限 logit 上严格为正，故有限参数不存在
   零损失平凡解。

不验证：教师 g 的身份可分性、优化可达性、队列无偏性、B=1 稳定性、训练收益或
语义对齐。Q 与 K 的归一化、温度与 bias 的具体取值也不在本文件的形式化范围内。
-/

namespace TeacherKeyContrast

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- key 中心化是逐 query 的常数偏置：`⟪q, k - μ⟫ = ⟪q, k⟫ - ⟪q, μ⟫`。 -/
theorem centered_inner (q k μ : E) :
    ⟪q, k - μ⟫_ℝ = ⟪q, k⟫_ℝ - ⟪q, μ⟫_ℝ := by
  rw [inner_sub_right]

/-- 单侧内积扰动界：`v` 单位（或范数不超过 1）时，query 误差直接界住内积误差。 -/
theorem inner_error_le_norm (p u v : E) (hv : ‖v‖ ≤ 1) :
    |⟪p, v⟫_ℝ - ⟪u, v⟫_ℝ| ≤ ‖p - u‖ := by
  have h : ⟪p, v⟫_ℝ - ⟪u, v⟫_ℝ = ⟪p - u, v⟫_ℝ := by
    rw [inner_sub_left]
  rw [h]
  calc |⟪p - u, v⟫_ℝ| ≤ ‖p - u‖ * ‖v‖ := abs_real_inner_le_norm _ _
    _ ≤ ‖p - u‖ * 1 := by
      exact mul_le_mul_of_nonneg_left hv (norm_nonneg _)
    _ = ‖p - u‖ := by ring

/-- margin 保持（条件性）：教师 key 的单位化内积 margin 为 `m`，学生 query 误差为
`ε`，则 `2ε < m` 时排序不变。这里只证明“若真实 query 已分离，则小误差 query 仍分离”，
不证明学生能找到该 query。 -/
theorem margin_preserved (p u v w : E) (ε m : ℝ)
    (hv : ‖v‖ ≤ 1) (hw : ‖w‖ ≤ 1)
    (hp : ‖p - u‖ ≤ ε)
    (hm : m ≤ ⟪u, v⟫_ℝ - ⟪u, w⟫_ℝ)
    (hε : 2 * ε < m) :
    ⟪p, w⟫_ℝ < ⟪p, v⟫_ℝ := by
  have h1 : ⟪u, v⟫_ℝ - ε ≤ ⟪p, v⟫_ℝ := by
    have := (abs_le.mp (inner_error_le_norm p u v hv)).1
    linarith
  have h2 : ⟪p, w⟫_ℝ ≤ ⟪u, w⟫_ℝ + ε := by
    have := (abs_le.mp (inner_error_le_norm p u w hw)).2
    linarith
  linarith

/-- softplus 严格正：任意有限 logit 下 pairwise sigmoid 损失没有零解。 -/
theorem softplus_pos (x : ℝ) : 0 < Real.log (1 + Real.exp x) := by
  apply Real.log_pos
  have hx : 0 < Real.exp x := Real.exp_pos x
  linarith

end TeacherKeyContrast
