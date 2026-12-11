import Mathlib

/-! # 线性等距前端投影：保内积与保范数

对应 `math/active.md` §2.2.23。线性等距 `f : E →ₗᵢ[ℝ] F` 保持内积与范数；
因此若 image/text 教师特征经过同一等距进入共享 core，教师跨模态 Gram 在
前端输出处逐条目不变。这里只验证等距映射的代数性质；QR 构造、bf16 数值
正交、core/reader 的非等距扭曲、训练收益与语义泛化均不在覆盖范围内。
-/

namespace IsometricProjection

open scoped InnerProductSpace

variable {E F : Type*}
variable [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- 线性等距保持实内积。 -/
theorem inner_map_map (f : E →ₗᵢ[ℝ] F) (x y : E) :
    ⟪f x, f y⟫_ℝ = ⟪x, y⟫_ℝ :=
  f.inner_map_map x y

/-- 线性等距保持范数。 -/
theorem norm_map (f : E →ₗᵢ[ℝ] F) (x : E) :
    ‖f x‖ = ‖x‖ :=
  f.norm_map x

end IsometricProjection
