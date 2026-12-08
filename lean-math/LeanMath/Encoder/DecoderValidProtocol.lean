import LeanMath.Encoder.EncoderPaddingInvariance
import LeanMath.Encoder.MaskedJepaLoss

/-!
C47: target-valid protocol for the text decoder.

The decoder-valid switch changes representation computation, not which positions
participate in CE. The position statements concern canonical content indices in
right/left padded layouts. Pad invariance of an actual decoder follows only under
the existing `ContentSafeOp` assumptions; this file does not prove that Torch
attention, SSM kernels, gradients, training, or retrieval satisfy them.
-/

namespace DecoderValidProtocol

open EncoderPaddingInvariance
open MbarSpaceUnification

variable {α : Type*} [DecidableEq α]

/-- CE active masks do not depend on whether the decoder receives `valid`. -/
def ceActive {ι : Type*} (valid target : ι → Bool) (_decoderValid : Bool) (i : ι) : Bool :=
  valid i && target i

theorem ceActive_independent_of_decoderValid {ι : Type*}
    (valid target : ι → Bool) (flag : Bool) (i : ι) :
    ceActive valid target flag i = ceActive valid target (!flag) i := by
  cases flag <;> rfl

/-- Empty CE target sets have zero masked mean for either decoder protocol. -/
theorem ceMean_empty_zero_for_both_protocols {ι : Type*} [Fintype ι] [DecidableEq ι]
    (valid target : ι → Bool) (loss : ι → ℝ) (_flag : Bool)
    (hempty : ∀ i, ¬ (valid i ∧ target i)) :
    MaskedJepaLoss.maskedMean valid target loss = 0 :=
  (MaskedJepaLoss.all_invalid_zero valid target loss hempty).2

/-- In a right-padded layout, the physical index and content position agree at
the j-th content slot; enabling content positions does not renumber it. -/
theorem rightPadded_physical_eq_contentQ {n p : ℕ} (c : Fin n → α) (j : Fin n) :
    let j' : Fin (contentCount (rightPadded c (p := p))) :=
      Fin.cast (rightPadded_contentCount c).symm j
    (contentIndex (rightPadded c (p := p)) j').val = j.val ∧
      contentQ (rightPadded c (p := p))
        (contentIndex (rightPadded c (p := p)) j') = j.val := by
  constructor
  · rw [rightPadded_contentIndex]
    rfl
  · exact rightPadded_contentQ_eq c j

/-- In a left-padded layout with p>0, physical and content positions differ at
the first content slot. This does not show that either protocol trains better. -/
theorem leftPadded_first_physical_ne_contentQ {n p : ℕ} (hp : 0 < p) (c : Fin n → α)
    (j : Fin n) (_hj : j.val = 0) :
    let j' : Fin (contentCount (leftPadded c (p := p))) :=
      Fin.cast (leftPadded_contentCount c).symm j
    (contentIndex (leftPadded c (p := p)) j').val ≠
      contentQ (leftPadded c (p := p))
        (contentIndex (leftPadded c (p := p)) j') := by
  dsimp only
  have hi := leftPadded_contentIndex (p := p) c j
  have hq := leftPadded_contentQ_eq (p := p) c j
  rw [hq, hi]
  simp only [leftShift, Fin.val_mk]
  omega

/-- Conditional decoder pad invariance: a finite sequence of content-safe layers
gives the same valid-slot outputs for layouts with the same valid/content state. -/
theorem decoder_fold_contentSafe {n : ℕ} {V : Type*}
    (ops : List (ContentSafeOp n V)) (x y : Fin n → V)
    (vx vy : Fin n → Bool) (j : Fin n)
    (hj : vx j) (hv : ∀ k, vx k = vy k)
    (hxy : ∀ k, vx k → x k = y k) :
    ops.foldl (fun z op k => op.run z vx k) x j
      = ops.foldl (fun z op k => op.run z vy k) y j :=
  fold_contentSafe ops x y vx vy j hj hv hxy

end DecoderValidProtocol
