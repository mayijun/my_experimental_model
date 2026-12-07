import Mathlib
import LeanMath.Encoder.CenteredFrozenAnchor

/-! # C15：逐序列居中后的有限余弦与 active 子集

对应 `math/dev.md` §2.2.16 C15。复用 `CenteredFrozenAnchor` 的去均值
和/常数/平移不变性，补充 replaced-active 子集与空集合零。
不证明 Torch 零向量 eps 协议、完整余弦值域、真实 mask/anchor、
编码器 Jacobian、参数梯度、DDP、优化收敛、谱恢复或跨模态配对。
-/

namespace CenteredCosineAnchor

open BigOperators Finset
open CenteredFrozenAnchor

noncomputable section

variable {n d : ℕ}

def replacedActive (s : Finset (Fin n)) (replaced : Fin n → Bool) : Finset (Fin n) :=
  s.filter (fun i => replaced i)

theorem replacedActive_subset (s : Finset (Fin n)) (replaced : Fin n → Bool) :
    replacedActive s replaced ⊆ s := by
  exact Finset.filter_subset _ _

theorem replacedActive_empty (s : Finset (Fin n)) (x a : Fin n → Fin d → ℝ) :
    (∑ i ∈ replacedActive s (fun _ => false),
      (1 - ∑ j, center s x i j * center s a i j /
        (Real.sqrt (∑ j, center s x i j ^ 2) *
         Real.sqrt (∑ j, center s a i j ^ 2)))) = 0 := by
  simp [replacedActive]

theorem allActive_eq_self (s : Finset (Fin n)) (x a : Fin n → Fin d → ℝ) :
    (∑ i ∈ replacedActive s (fun _ => true),
      (1 - ∑ j, center s x i j * center s a i j /
        (Real.sqrt (∑ j, center s x i j ^ 2) *
         Real.sqrt (∑ j, center s a i j ^ 2)))) =
    ∑ i ∈ s, (1 - ∑ j, center s x i j * center s a i j /
        (Real.sqrt (∑ j, center s x i j ^ 2) *
         Real.sqrt (∑ j, center s a i j ^ 2))) := by
  simp [replacedActive]

theorem centered_translation_invariant (s : Finset (Fin n)) (hs : s.Nonempty)
    (x : Fin n → Fin d → ℝ) (c : Fin d → ℝ) :
    ∀ i j, center s (fun k l => x k l + c l) i j = center s x i j := by
  intro i j
  exact center_translation s x c i j hs

theorem constant_center_zero (s : Finset (Fin n)) (hs : s.Nonempty)
    (c : Fin d → ℝ) : ∀ i j, center s (fun _ _ => c j) i j = 0 := by
  intro i j
  exact center_const s (fun _ => c j) i j hs

end

end CenteredCosineAnchor
