import Mathlib

/-! # 线性源 reader：源路径经 token 均值后的可辨识边界

对应 `math/active.md` §2.2.25。`LinearSourceReader` 的源消息为

  msg(x) = W (mean x),   mean x = n⁻¹ • ∑ᵢ xᵢ,

其中 `W` 是一次线性投影，LayerNorm 与 query 残差在其后。本文件只验证
源路径的代数结构：

- 求和/均值对 source token 置换不变；
- 均值相等 ⇒ 消息相等（消息只能通过均值依赖 source）；
- 存在两个**不同**的 source 排列具有相同均值与相同消息，即线性 reader
  原则上无法区分顺序/排列级信息，只能检验均值级跨模态身份是否足够；
- 均值范数被 token 范数均值界住，source 幅度只线性进入消息。

不验证：LayerNorm 的仿射参数、`W` 的可学习性与优化可达性、注意力
reader 的对照、语义检索收益或跨模态对齐效果。
-/

namespace LinearSourceReader

open Finset

variable {n : ℕ}

/-- 源 token 的均值（mask 只改变求和集，不改变本文件结论）。 -/
noncomputable def tokenMean {E : Type*} [AddCommGroup E] [Module ℝ E]
    (x : Fin n → E) : E :=
  (n : ℝ)⁻¹ • ∑ i, x i

/-- 求和路径对 source token 置换不变。 -/
theorem tokenSum_perm {E : Type*} [AddCommMonoid E]
    (x : Fin n → E) (σ : Equiv.Perm (Fin n)) :
    (∑ i, x (σ i)) = ∑ i, x i :=
  Fintype.sum_equiv σ (fun i => x (σ i)) x (fun _ => rfl)

/-- 均值路径对 source token 置换不变。 -/
theorem tokenMean_perm {E : Type*} [AddCommGroup E] [Module ℝ E]
    (x : Fin n → E) (σ : Equiv.Perm (Fin n)) :
    tokenMean x = tokenMean (fun i => x (σ i)) := by
  unfold tokenMean
  rw [tokenSum_perm]

/-- 消息只通过均值依赖 source：均值相等则任意线性 reader 的消息相等。 -/
theorem message_congr {E F : Type*} [AddCommGroup E] [Module ℝ E]
    [AddCommGroup F] [Module ℝ F]
    (W : E →ₗ[ℝ] F) (x y : Fin n → E) (h : tokenMean x = tokenMean y) :
    W (tokenMean x) = W (tokenMean y) := by
  rw [h]

/-- 均值范数不超过 source token 范数的均值；source 幅度只线性进入消息。 -/
theorem norm_tokenMean_le {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (hn : 0 < n) (x : Fin n → E) :
    ‖tokenMean x‖ ≤ (∑ i, ‖x i‖) / (n : ℝ) := by
  have hn0 : (0 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn.le
  have hninv : (0 : ℝ) ≤ (n : ℝ)⁻¹ := inv_nonneg.mpr hn0
  unfold tokenMean
  rw [norm_smul, Real.norm_of_nonneg hninv, div_eq_mul_inv,
    mul_comm (∑ i, ‖x i‖)]
  exact mul_le_mul_of_nonneg_left (norm_sum_le _ _) hninv

/-- 两个不同的 `Fin 2` 源排列：`[1,-1]` 与 `[-1,1]`。 -/
def x2 : Fin 2 → ℝ := ![1, -1]

/-- `[1,-1]` 的轮换排列。 -/
def y2 : Fin 2 → ℝ := ![-1, 1]

theorem mean_x2 : tokenMean x2 = 0 := by
  simp [tokenMean, x2, Fin.sum_univ_two]

theorem mean_y2 : tokenMean y2 = 0 := by
  simp [tokenMean, y2, Fin.sum_univ_two]

theorem x2_ne_y2 : x2 ≠ y2 := by
  intro h
  have h0 := congrFun h 0
  norm_num [x2, y2] at h0

/-- **可辨识边界**：任意线性消息映射 `W` 都存在两个不同的 source，
其消息完全相同。因此线性 reader 无法恢复仅由 token 排列携带的信息；
实验只能检验“均值级”跨模态身份是否足以驱动解码。 -/
theorem exists_distinct_same_message {F : Type*} [AddCommGroup F] [Module ℝ F]
    (W : ℝ →ₗ[ℝ] F) :
    ∃ x y : Fin 2 → ℝ, x ≠ y ∧ W (tokenMean x) = W (tokenMean y) :=
  ⟨x2, y2, x2_ne_y2, by rw [mean_x2, mean_y2]⟩

end LinearSourceReader
