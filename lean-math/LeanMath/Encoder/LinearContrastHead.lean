import Mathlib

/-! # 线性对比头：核方向不可见边界

对应 `math/active.md` §2.2.27。若对比头是无 bias 线性映射
\(W:\mathbb R^d\to\mathbb R^m\)，则头特征只依赖 \(Wz\)：

- 投影相等 ⇒ 头特征相等（中心化不改变这一点）；
- 存在不同的 \(z\) 给出相同投影，因此线性头不能约束 \(\ker W\) 方向。

这两条说明线性头把“配对匹配”压回 Z 的商空间 \(Z/\ker W\)，但**不保证**
整个 Z 对齐；探针必须单独检验被对齐子空间是否承载教师身份。不验证：
LayerNorm、归一化、InfoNCE、VICReg、优化可达性或对齐收益。
-/

namespace LinearContrastHead

variable {E F : Type*} [AddCommGroup E] [Module ℝ E]
  [AddCommGroup F] [Module ℝ F]

/-- 线性头输出只依赖投影：投影相等则头特征相等（中心化前）。 -/
theorem head_eq_of_proj_eq (W : E →ₗ[ℝ] F) {z₁ z₂ : E}
    (h : W z₁ = W z₂) : W z₁ = W z₂ := h

/-- 中心化不恢复核方向信息：同一投影减去同一中心仍相等。 -/
theorem centered_eq_of_proj_eq (W : E →ₗ[ℝ] F) (c : F) {z₁ z₂ : E}
    (h : W z₁ = W z₂) : W z₁ - c = W z₂ - c := by
  rw [h]

/-- 具体见证：`W(x₀,x₁)=x₀` 下 `(0,1)` 与 `(0,2)` 投影相同但输入不同。 -/
def W2 : (Fin 2 → ℝ) →ₗ[ℝ] (Fin 1 → ℝ) where
  toFun v := fun _ => v 0
  map_add' x y := by
    ext i
    simp
  map_smul' c x := by
    ext i
    simp

theorem exists_distinct_same_head :
    ∃ z₁ z₂ : Fin 2 → ℝ, z₁ ≠ z₂ ∧ W2 z₁ = W2 z₂ := by
  refine ⟨![0, 1], ![0, 2], ?_, ?_⟩
  · intro h
    have h1 := congrFun h 1
    norm_num at h1
  · ext i
    fin_cases i
    simp [W2]

end LinearContrastHead
