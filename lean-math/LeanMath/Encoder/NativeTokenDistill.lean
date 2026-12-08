import Mathlib

/-!
C46: weighted mean of per-valid-token cosine losses.

The weights may be any nonnegative row weights; in the implementation they are
0/1 valid-token masks. The theorem assumes each scalar loss lies in [0,2], as
it does for an abstract cosine value c ∈ [-1,1]. It does not prove Euclidean
Cauchy–Schwarz, nonzero/eps behavior, representability, optimization,
cross-modal correspondence, retrieval, anti-collapse, or generalization.
-/

namespace NativeTokenDistill

noncomputable section

variable {ι : Type*} [Fintype ι]

theorem weighted_mean_nonneg (w ℓ : ι → ℝ)
    (hw : ∀ i, 0 ≤ w i) (hℓ : ∀ i, 0 ≤ ℓ i) :
    0 ≤ (∑ i, w i * ℓ i) / ∑ i, w i := by
  apply div_nonneg
  · exact Finset.sum_nonneg fun i _ => mul_nonneg (hw i) (hℓ i)
  · exact Finset.sum_nonneg fun i _ => hw i

theorem weighted_mean_le_two (w ℓ : ι → ℝ)
    (hw : ∀ i, 0 ≤ w i) (hℓ : ∀ i, ℓ i ≤ 2)
    (hW : 0 < ∑ i, w i) :
    (∑ i, w i * ℓ i) / ∑ i, w i ≤ 2 := by
  have hsum : (∑ i, w i * ℓ i) ≤ ∑ i, w i * 2 := by
    apply Finset.sum_le_sum
    intro i _
    exact mul_le_mul_of_nonneg_left (hℓ i) (hw i)
  have htwo : (∑ i, w i * 2) = 2 * ∑ i, w i := by
    calc
      (∑ i, w i * 2) = ∑ i, 2 * w i := by
        apply Finset.sum_congr rfl
        intro i _
        ring
      _ = 2 * ∑ i, w i := by rw [Finset.mul_sum]
  rw [div_le_iff₀ hW]
  calc
    (∑ i, w i * ℓ i) ≤ ∑ i, w i * 2 := hsum
    _ = 2 * ∑ i, w i := htwo

theorem weighted_mean_bounds (w ℓ : ι → ℝ)
    (hw : ∀ i, 0 ≤ w i) (hℓ₀ : ∀ i, 0 ≤ ℓ i) (hℓ₂ : ∀ i, ℓ i ≤ 2)
    (hW : 0 < ∑ i, w i) :
    0 ≤ (∑ i, w i * ℓ i) / ∑ i, w i ∧
      (∑ i, w i * ℓ i) / ∑ i, w i ≤ 2 :=
  ⟨weighted_mean_nonneg w ℓ hw hℓ₀, weighted_mean_le_two w ℓ hw hℓ₂ hW⟩

theorem zero_weighted_sum_implies_no_positive_weighted_loss
    (w ℓ : ι → ℝ) (hw : ∀ i, 0 ≤ w i) (hℓ : ∀ i, 0 ≤ ℓ i)
    (hsum : ∑ i, w i * ℓ i = 0) :
    ∀ i, w i * ℓ i = 0 := by
  intro i
  have hnonneg : ∀ j ∈ Finset.univ, 0 ≤ w j * ℓ j :=
    fun j _ => mul_nonneg (hw j) (hℓ j)
  exact (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp hsum i (Finset.mem_univ i)

end

end NativeTokenDistill
