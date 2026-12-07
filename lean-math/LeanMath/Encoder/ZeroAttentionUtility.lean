import Mathlib
import LeanMath.Encoder.CounterfactualSourceRanking

/-!
C25: own source CE versus a detached zero-attention baseline.

The ranking algebra reuses C1.  This file adds only two finite distinctions:
* zero attention leaves the query residual `q`;
* an empty-source reader that also suppresses the residual/MLP is a different
  map and cannot silently be substituted for the zero-attention baseline.

It does not model a real reader, decoder, attention mask, CE, autograd, Adam,
image specificity, convergence or held-out pairing.
-/

namespace ZeroAttentionUtility

open CounterfactualSourceRanking

noncomputable section

/-- Minimal scalar residual model: attention zero leaves `q` unchanged. -/
def zeroAttentionReader (q _source : ℝ) : ℝ := q

/-- A different ablation: empty source suppresses the entire reader state. -/
def emptySourceReader (_q _source : ℝ) : ℝ := 0

theorem zero_attention_preserves_query_residual (q source : ℝ) :
    zeroAttentionReader q source = q := rfl

theorem zero_attention_and_empty_source_differ_witness :
    ∃ q source, zeroAttentionReader q source ≠ emptySourceReader q source := by
  refine ⟨1, 0, ?_⟩
  norm_num [zeroAttentionReader, emptySourceReader]

/-- The utility violation is `m + CE_own - CE_zero`.  A negative value means
the desired margin is already met; softplus remains strictly positive. -/
theorem utility_margin_met_implies_violation_nonpositive
    (m a z : ℝ) (h : a + m ≤ z) : violation m a z ≤ 0 := by
  unfold violation
  linarith

theorem utility_loss_pos (m a z : ℝ) : 0 < rankingLoss m a z :=
  rankingLoss_pos m a z

/-- With equal own/zero CE and zero margin, the own derivative is `1/2`.
The detached zero baseline supplies no parameter gradient. -/
theorem equal_ce_zero_margin_own_deriv (a : ℝ) :
    deriv (fun x => rankingLoss 0 x a) a = 1 / 2 := by
  rw [rankingLoss_own_deriv]
  have hv : violation 0 a a = 0 := by unfold violation; ring
  rw [hv]
  norm_num

end

end ZeroAttentionUtility
