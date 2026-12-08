import Mathlib

/-!
C42: finite scalar/vector-free core of per-sample native-pooler cosine keeping.

We model one cosine term by a scalar `c` in `[-1,1]`. The interval premise is
exactly Cauchy–Schwarz for normalized nonzero vectors; this file does not prove
the Euclidean Cauchy–Schwarz theorem itself, representability, optimization,
semantic alignment, anti-collapse or retrieval generalization.
-/

namespace NativePoolerDistill

noncomputable section

/-- Per-pair cosine keeping loss. -/
def cosineLoss (c : ℝ) : ℝ := 1 - c

theorem loss_nonneg_of_cos_le_one {c : ℝ} (h : c ≤ 1) : 0 ≤ cosineLoss c := by
  unfold cosineLoss
  linarith

theorem loss_le_two_of_cos_ge_neg_one {c : ℝ} (h : -1 ≤ c) : cosineLoss c ≤ 2 := by
  unfold cosineLoss
  linarith

theorem loss_bounds {c : ℝ} (h₀ : -1 ≤ c) (h₁ : c ≤ 1) :
    0 ≤ cosineLoss c ∧ cosineLoss c ≤ 2 :=
  ⟨loss_nonneg_of_cos_le_one h₁, loss_le_two_of_cos_ge_neg_one h₀⟩

theorem same_direction_has_zero_loss : cosineLoss 1 = 0 := by
  norm_num [cosineLoss]

theorem zero_loss_implies_cos_one {c : ℝ} (h : cosineLoss c = 0) : c = 1 := by
  unfold cosineLoss at h
  linarith

/-- A one-sample mean has the same bounds; no batch statistic is required. -/
def meanLossSingle (c i : ℝ) : ℝ := (cosineLoss c + cosineLoss i) / 2

theorem meanLossSingle_bounds {c i : ℝ}
    (hc₀ : -1 ≤ c) (hc₁ : c ≤ 1) (hi₀ : -1 ≤ i) (hi₁ : i ≤ 1) :
    0 ≤ meanLossSingle c i ∧ meanLossSingle c i ≤ 2 := by
  unfold meanLossSingle
  have hc := loss_bounds hc₀ hc₁
  have hi := loss_bounds hi₀ hi₁
  constructor <;> linarith

theorem sum_div_by_positive_bounds (N : ℕ) (hN : 0 < N) (f : Fin N → ℝ)
    (h₀ : ∀ n, 0 ≤ f n) (h₁ : ∀ n, f n ≤ 2) :
    0 ≤ (∑ n, f n) / N ∧ (∑ n, f n) / N ≤ 2 := by
  constructor
  · apply div_nonneg
    · exact Finset.sum_nonneg fun n _ => h₀ n
    · exact Nat.cast_nonneg N
  · rw [div_le_iff₀ (Nat.cast_pos.mpr hN)]
    calc
      (∑ n, f n) ≤ ∑ _n : Fin N, (2 : ℝ) :=
        Finset.sum_le_sum fun n _ => h₁ n
      _ = N * 2 := by simp
      _ ≤ 2 * N := by exact le_of_eq (mul_comm (N : ℝ) 2)

/-! C56: the masked-token student pooler and a fixed-last-position teacher
readout are different summaries in general. The scalar witness below is only
the finite two-row algebra; it does not model attention masks or HF kernels. -/

/-- Mean of two rows versus the last row. -/
def meanTwo (a b : ℝ) : ℝ := (a + b) / 2

theorem meanTwo_eq_last_iff (a b : ℝ) : meanTwo a b = b ↔ a = b := by
  unfold meanTwo
  constructor <;> intro h <;> linarith

theorem meanTwo_zero_last_two_diff : meanTwo 0 2 ≠ 2 := by
  norm_num [meanTwo]

theorem meanTwo_constant (a : ℝ) : meanTwo a a = a := by
  unfold meanTwo
  linarith

end

end NativePoolerDistill
