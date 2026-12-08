import Mathlib
import LeanMath.AntiCollapse.SecondOrder.CumulativeMemory

/-! # 联合图文向量的非对称交叉中心矩（C93 / §2.2.14.27）

对同一个已配对观测 i 的图像坐标 `u i p` 与文本坐标 `v i q`，证明两组非空
有限样本合并时，交叉中心矩满足 Chan 均值漂移恒等式。这里不要求 `u=v`，
因此不是现有方阵 Gram 定理的简单复述；图像/文本维度也可以不同。

只覆盖有限实数代数、非空两组与确定性 EMA 权重替换；不覆盖真实数据配对、
pad 掩码、autograd、PSD/SVD、DDP、checkpoint、语义对齐或训练收益。
-/

namespace JointCrossMoments

open BigOperators Finset
open CumulativeMemory (meanVecOn)

noncomputable section

/-- 配对样本的图像—文本未缩放交叉中心矩 `Σ_i (u_i-μI_p)(v_i-μT_q)`。 -/
def crossOn {n dI dT : ℕ} (s : Finset (Fin n))
    (u : Fin n → (Fin dI → ℝ)) (v : Fin n → (Fin dT → ℝ))
    (p : Fin dI) (q : Fin dT) : ℝ :=
  ∑ i ∈ s, (u i p - meanVecOn s u p) * (v i q - meanVecOn s v q)

/-- **J1（交叉 Chan）**：两组非空、不交且并为全集时，全集交叉矩等于组内
交叉矩之和，加 `nA*nB/N*(μIA-μIB)_p*(μTA-μTB)_q`。 -/
theorem cross_chan_merge {n dI dT : ℕ}
    (u : Fin n → (Fin dI → ℝ)) (v : Fin n → (Fin dT → ℝ))
    (s₁ s₂ : Finset (Fin n))
    (h_disj : Disjoint s₁ s₂)
    (h_union : s₁ ∪ s₂ = (Finset.univ : Finset (Fin n)))
    (h₁ne : s₁.Nonempty) (h₂ne : s₂.Nonempty)
    (p : Fin dI) (q : Fin dT) :
    crossOn Finset.univ u v p q
      = crossOn s₁ u v p q + crossOn s₂ u v p q
        + (((s₁.card : ℝ) * (s₂.card : ℝ)) / (n : ℝ))
          * (meanVecOn s₁ u p - meanVecOn s₂ u p)
          * (meanVecOn s₁ v q - meanVecOn s₂ v q) := by
  simpa [crossOn, meanVecOn] using
    CumulativeMemory.m1_bilinear_law_total
      (fun i => u i p) (fun i => v i q)
      s₁ s₂ h_disj h_union h₁ne h₂ne

/-- **J2（单配对样本零交叉矩）**：任意单个有效配对行的块内交叉中心矩为 0。
这是 B=1 pooled 时“当前块不能估计非零协方差”的精确有限样本事实。 -/
theorem crossOn_singleton {n dI dT : ℕ}
    (u : Fin n → (Fin dI → ℝ)) (v : Fin n → (Fin dT → ℝ))
    (i : Fin n) (p : Fin dI) (q : Fin dT) :
    crossOn {i} u v p q = 0 := by
  simp [crossOn, meanVecOn, AcBufferH.meanOn]

end

end JointCrossMoments
