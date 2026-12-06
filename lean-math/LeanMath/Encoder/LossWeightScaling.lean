import Mathlib

/-! # 损失权重缩放的局部代数

对应 `math/dev.md` §2.2.16 C2。只证明标量可微函数乘非负常数后的导数缩放，
以及欧氏向量范数的正齐次性。不证明 Adam/Adafactor 更新、梯度裁剪、
多步训练稳定性、谱健康或跨模态对齐收益。
-/

namespace LossWeightScaling

noncomputable section

/-- 一维目标乘 `c` 后，导数恰为 `c * f'`。 -/
theorem weighted_deriv (f : ℝ → ℝ) (x c f' : ℝ)
    (h : HasDerivAt f f' x) :
    HasDerivAt (fun y => c * f y) (c * f') x :=
  h.const_mul c

/-- 加权后的总导数 = 加权 recon 项 + 其余项。这是导数的线性性，
不是参数向量或 Adam 更新方向的定理。 -/
theorem weighted_total_deriv (f r : ℝ → ℝ) (x c f' r' : ℝ)
    (hf : HasDerivAt f f' x) (hr : HasDerivAt r r' x) :
    HasDerivAt (fun y => f y + c * r y) (f' + c * r') x :=
  hf.add (hr.const_mul c)

/-- 欧氏向量范数对非负标量的齐次性。 -/
theorem norm_smul_nonneg {d : ℕ} (g : Fin d → ℝ) (c : ℝ) (hc : 0 ≤ c) :
    Real.sqrt (∑ i, (c * g i) ^ 2) = c * Real.sqrt (∑ i, g i ^ 2) := by
  have hsum : ∑ i : Fin d, (c * g i) ^ 2 = c ^ 2 * ∑ i : Fin d, g i ^ 2 := by
    simp_rw [mul_pow, Finset.mul_sum]
  rw [hsum, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs, abs_of_nonneg hc]

end

end LossWeightScaling
