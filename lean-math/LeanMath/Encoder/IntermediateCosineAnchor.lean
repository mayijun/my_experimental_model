import Mathlib

/-! # C11：中间层逐 token 余弦锚的有限代数与边界

对应 `math/dev.md` §2.2.16 C11（待建）。只覆盖非零向量的余弦、
有效位置均值、空集合与同向/反向边界；不证明 HF/Torch 的零向量
`F.cosine_similarity` 数值协议、编码器 Jacobian、参数梯度非零、
中间层语义正确、DDP、Adam 或训练收益。
-/

namespace IntermediateCosineAnchor

open BigOperators Finset

noncomputable section

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

def dot (x y : ι → ℝ) : ℝ := ∑ i, x i * y i

def sqNorm (x : ι → ℝ) : ℝ := dot x x

def cosine (x y : ι → ℝ) : ℝ :=
  dot x y / (Real.sqrt (sqNorm x) * Real.sqrt (sqNorm y))

def loss (x y : ι → ℝ) : ℝ := 1 - cosine x y

def activeCount (valid : ι → Bool) : ℕ :=
  (Finset.univ.filter (fun i => valid i)).card

def maskedLoss (valid : ι → Bool) (x y : ι → ι → ℝ) : ℝ :=
  if activeCount valid = 0 then 0
  else (∑ i ∈ Finset.univ.filter (fun i => valid i), loss (x i) (y i))
    / (activeCount valid : ℝ)

theorem sqNorm_nonneg (x : ι → ℝ) : 0 ≤ sqNorm x := by
  unfold sqNorm dot
  exact Finset.sum_nonneg (fun i _ => mul_self_nonneg (x i))

theorem sqNorm_pos_of_ne_zero {x : ι → ℝ} (hx : x ≠ 0) : 0 < sqNorm x := by
  unfold sqNorm dot
  rcases Function.ne_iff.mp hx with ⟨i, hi⟩
  apply Finset.sum_pos'
  · intro j _; exact mul_self_nonneg (x j)
  · have hsq : 0 < x i * x i := by exact mul_self_pos.mpr hi
    exact ⟨i, Finset.mem_univ i, hsq⟩

theorem cosine_eq_one_same {x : ι → ℝ} (hx : x ≠ 0) : cosine x x = 1 := by
  have h := sqNorm_pos_of_ne_zero hx
  have hs : 0 < Real.sqrt (sqNorm x) := Real.sqrt_pos.mpr h
  unfold cosine
  rw [Real.mul_self_sqrt (le_of_lt h)]
  exact div_self (ne_of_gt h)

theorem loss_eq_zero_same {x : ι → ℝ} (hx : x ≠ 0) : loss x x = 0 := by
  unfold loss; rw [cosine_eq_one_same hx]; ring

theorem cosine_eq_neg_one_opposite {x y : ι → ℝ}
    (hx : x ≠ 0) (hy : y = fun i => -x i) : cosine x y = -1 := by
  have h := sqNorm_pos_of_ne_zero hx
  have hdot : dot x y = -sqNorm x := by
    unfold dot
    calc
      (∑ i, x i * y i) = ∑ i, -(x i * x i) := by
        apply Finset.sum_congr rfl; intro i _; rw [hy]; ring
      _ = -∑ i, x i * x i := by
        exact Finset.sum_neg_distrib (fun i => x i * x i)
      _ = -sqNorm x := by rfl
  have hnorm : Real.sqrt (sqNorm x) * Real.sqrt (sqNorm y) = sqNorm x := by
    have hySq : sqNorm y = sqNorm x := by
      unfold sqNorm dot; apply Finset.sum_congr rfl; intro i _; rw [hy]; ring
    rw [hySq, Real.mul_self_sqrt (le_of_lt h)]
  unfold cosine; rw [hdot, hnorm]
  field_simp [ne_of_gt h]

theorem loss_eq_two_opposite {x y : ι → ℝ}
    (hx : x ≠ 0) (hy : y = fun i => -x i) : loss x y = 2 := by
  unfold loss; rw [cosine_eq_neg_one_opposite hx hy]; ring

theorem activeCount_eq_zero_iff_empty (valid : ι → Bool) :
    activeCount valid = 0 ↔ ∀ i, valid i = false := by
  constructor
  · intro h i
    by_contra hi
    have hv : valid i := by exact Bool.eq_true_of_not_eq_false hi
    have hne : (Finset.univ.filter (fun j => valid j)).Nonempty :=
      ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ i, hv⟩⟩
    have hpos := Finset.card_pos.mpr hne
    exact Nat.ne_of_gt hpos h
  · intro h
    have hempty : Finset.univ.filter (fun i => valid i) = ∅ := by
      apply Finset.eq_empty_of_forall_notMem
      intro i hi
      have hv := (Finset.mem_filter.mp hi).2
      rw [h i] at hv
      exact Bool.false_ne_true hv
    simp [activeCount, hempty]

theorem maskedLoss_empty (valid : ι → Bool) (x y : ι → ι → ℝ)
    (h : ∀ i, valid i = false) : maskedLoss valid x y = 0 := by
  unfold maskedLoss; rw [(activeCount_eq_zero_iff_empty valid).mpr h]; simp

theorem maskedLoss_congr_on_valid (valid : ι → Bool) (x x' y y' : ι → ι → ℝ)
    (h : ∀ i, valid i = true → loss (x i) (y i) = loss (x' i) (y' i)) :
    maskedLoss valid x y = maskedLoss valid x' y' := by
  unfold maskedLoss
  have hsum : (∑ i ∈ Finset.univ.filter (fun i => valid i), loss (x i) (y i))
      = ∑ i ∈ Finset.univ.filter (fun i => valid i), loss (x' i) (y' i) := by
    apply Finset.sum_congr rfl
    intro i hi
    exact h i (Finset.mem_filter.mp hi).2
  rw [hsum]

end

end IntermediateCosineAnchor
