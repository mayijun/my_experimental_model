import Mathlib

/-! # 冻结文本塔、可训练投影与有效位屏蔽

对应 `math/dev.md` §2.2.16 C4。用一维可微玩具模型区分两条路径：
detach 后的塔参数导数为零，而投影参数的导数一般非零；另证明下游
 masked sum 不依赖无效位置的取值。

不证明真实 PyTorch `no_grad`/requires_grad 图、HF 注意力实现、所有投影或
编码器参数梯度非零、masked attention 对 pad 扰动的完整不变性、语义保留、
checkpoint 序列化、跨模态对应或训练收益。
-/

namespace TextTowerFrontend

open Finset BigOperators

noncomputable section

/-- 冻结并 detach 的塔输出 `h` 被视为常量；损失仍通过投影 `p` 可微。 -/
def frozenLoss (ℓ : ℝ → ℝ) (p h : ℝ) (_theta : ℝ) : ℝ := ℓ (p * h)

theorem frozenLoss_independent_theta (ℓ : ℝ → ℝ) (p h θ₁ θ₂ : ℝ) :
    frozenLoss ℓ p h θ₁ = frozenLoss ℓ p h θ₂ := rfl

theorem frozenLoss_hasDerivAt_theta (ℓ : ℝ → ℝ) (p h θ : ℝ) :
    HasDerivAt (fun t => frozenLoss ℓ p h t) 0 θ := by
  simpa [frozenLoss] using hasDerivAt_const θ (ℓ (p * h))

/-- 投影路径的链式法则；`hℓ` 是标量损失在当前投影输出处的导数前提。 -/
theorem projection_hasDerivAt (ℓ : ℝ → ℝ) (ℓ' p h : ℝ)
    (hℓ : HasDerivAt ℓ ℓ' (p * h)) :
    HasDerivAt (fun u => ℓ (u * h)) (ℓ' * h) p := by
  have hmul : HasDerivAt (fun u : ℝ => u * h) h p := by
    simpa using (hasDerivAt_id p).mul_const h
  exact hℓ.comp p hmul

/-- 下游有效位加权和；`v i = true` 才保留该位置。 -/
def maskedSum {n : ℕ} (v : Fin n → Bool) (x : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, if v i then x i else 0

theorem maskedSum_invalid_eq_zero {n : ℕ} (v : Fin n → Bool)
    (x : Fin n → ℝ) (i : Fin n) (hi : v i = false) :
    (if v i then x i else 0) = 0 := by simp [hi]

/-- 只要有效位置的取值相同，无效位置即使不同也不改变下游 masked sum。 -/
theorem maskedSum_independent_of_invalid {n : ℕ} (v : Fin n → Bool)
    (x y : Fin n → ℝ)
    (hvalid : ∀ i, v i = true → x i = y i) :
    maskedSum v x = maskedSum v y := by
  unfold maskedSum
  apply Finset.sum_congr rfl
  intro i _
  cases hi : v i with
  | false => simp
  | true => simp [hvalid i hi]

end

end TextTowerFrontend
