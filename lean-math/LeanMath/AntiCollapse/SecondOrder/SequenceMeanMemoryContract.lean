import Mathlib

/-!
C124: validity threshold for fixed-rank objectives over equally weighted
sequence means.

For `G > 0` nonempty sequences, the centered mean Gram has rank at most
`min d (G - 1)`.  A FIXED target rank `r` is estimable in this algebraic sense
only when `r ≤ min d (G - 1)` and `r ≥ 2` (the existing PR hinge needs at
least two directions).  This is not independent-sample adequacy, statistical
confidence, semantic validity, or a convergence proof.

An adaptive objective may instead choose `q = min r_max (G-1)`; the same
predicate applies to `q`.  Fractional EMA counts are deliberately not modelled
as natural-number `G`: they are historical mixture weights and cannot be
converted into a finite sequence count by truncation.
-/

namespace SequenceMeanMemoryContract

noncomputable section

def rankCap (G d : ℕ) : ℕ := min d (G - 1)

def TargetValid (G r d : ℕ) : Prop :=
  0 < G ∧ 2 ≤ r ∧ r ≤ rankCap G d

theorem targetValid_iff (G r d : ℕ) :
    TargetValid G r d ↔ 2 ≤ r ∧ r ≤ d ∧ r + 1 ≤ G := by
  constructor
  · rintro ⟨hg, hr, hcap⟩
    have hrd : r ≤ d := le_trans hcap (min_le_left d (G - 1))
    have hrg : r ≤ G - 1 := le_trans hcap (min_le_right d (G - 1))
    exact ⟨hr, hrd, by omega⟩
  · rintro ⟨hr, hrd, hG⟩
    have hrg : r ≤ G - 1 := by omega
    exact ⟨by omega, hr, le_min hrd hrg⟩

theorem invalid_of_G_le_r (G r d : ℕ)
    (_hr : 2 ≤ r) (_hrd : r ≤ d) (hGr : G ≤ r) :
    ¬ TargetValid G r d := by
  intro h
  have hG' : r + 1 ≤ G := (targetValid_iff G r d).mp h |>.2.2
  omega

theorem valid_implies_r_lt_G (G r d : ℕ) (h : TargetValid G r d) : r < G := by
  have hG : r + 1 ≤ G := (targetValid_iff G r d).mp h |>.2.2
  omega

theorem G4_r16_invalid_d256 : ¬ TargetValid 4 16 256 := by
  rw [targetValid_iff]
  omega

theorem G17_r16_valid_d256 : TargetValid 17 16 256 := by
  rw [targetValid_iff]
  omega

theorem G4_q3_adaptive_valid_d16 : TargetValid 4 3 16 := by
  rw [targetValid_iff]
  omega

theorem G2_q1_invalid : ¬ TargetValid 2 1 16 := by
  rw [targetValid_iff]
  omega

end

end SequenceMeanMemoryContract
