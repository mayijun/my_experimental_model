import Mathlib

/-!
C50: finite scalar identities for PAC modality gates and loss attribution.

These statements cover only the assembly of scalar losses. They do not prove
that PAC improves training, that every experimental term should use the same
gate, or anything about DDP, autograd, gradient accumulation, or optimization.
-/

namespace LossAttribution

inductive AnchorModality where
  | image
  | text
  deriving DecidableEq

def imageGate (a : AnchorModality) (p : ℝ) : ℝ :=
  if a = .image then p else 1 - p

def textGate (a : AnchorModality) (p : ℝ) : ℝ :=
  if a = .image then 1 - p else p

@[simp] theorem image_gate_when_anchor_image (p : ℝ) :
    imageGate .image p = p := by simp [imageGate]

@[simp] theorem text_gate_when_anchor_image (p : ℝ) :
    textGate .image p = 1 - p := by simp [textGate]

@[simp] theorem image_gate_when_anchor_text (p : ℝ) :
    imageGate .text p = 1 - p := by simp [imageGate]

@[simp] theorem text_gate_when_anchor_text (p : ℝ) :
    textGate .text p = p := by simp [textGate]

theorem gates_sum_one (a : AnchorModality) (p : ℝ) :
    imageGate a p + textGate a p = 1 := by
  cases a <;> simp [imageGate, textGate]

/-- `mscale` for a weighted two-modality scalar loss. -/
def scaledPair (w gI gT cI cT : ℝ) : ℝ :=
  w * (gI * cI + gT * cT)

/-- The unweighted modality sum stored in many `parts` observations. -/
def rawPair (w cI cT : ℝ) : ℝ :=
  w * (cI + cT)

theorem scaledPair_image_anchor (w p cI cT : ℝ) :
    scaledPair w (imageGate .image p) (textGate .image p) cI cT =
      w * (p * cI + (1 - p) * cT) := by
  simp [scaledPair]

theorem scaledPair_text_anchor (w p cI cT : ℝ) :
    scaledPair w (imageGate .text p) (textGate .text p) cI cT =
      w * ((1 - p) * cI + p * cT) := by
  simp [scaledPair]

theorem raw_pair_not_gated_pair_witness :
    scaledPair 1 (imageGate .image (3 / 4)) (textGate .image (3 / 4)) 4 8 ≠
      rawPair 1 4 8 := by
  norm_num [scaledPair, imageGate, textGate, rawPair]

/-- CF's `base` already contains one text gate; the attribution factor is 1. -/
def cfBase (w g c : ℝ) : ℝ := w * g * c
def cfContribution (w g c : ℝ) : ℝ := 1 * cfBase w g c

theorem cf_contribution_eq_base (w g c : ℝ) :
    cfContribution w g c = cfBase w g c := by
  simp [cfContribution]

/-- The old report multiplied by the same gate a second time. -/
def cfDoubleGatedReport (w g c : ℝ) : ℝ := g * cfBase w g c

theorem cf_single_minus_double (w g c : ℝ) :
    cfContribution w g c - cfDoubleGatedReport w g c =
      w * g * c * (1 - g) := by
  simp [cfContribution, cfDoubleGatedReport, cfBase]
  ring

theorem cf_double_gated_report_le_single
    {w g c : ℝ} (hw : 0 ≤ w) (hg0 : 0 ≤ g) (hg1 : g ≤ 1) (hc : 0 ≤ c) :
    cfDoubleGatedReport w g c ≤ cfContribution w g c := by
  rw [← sub_nonneg, cf_single_minus_double]
  exact mul_nonneg (mul_nonneg (mul_nonneg hw hg0) hc) (sub_nonneg.mpr hg1)

/-- ZU stores an ungated base and applies the text gate once at total assembly. -/
def zuBase (w c : ℝ) : ℝ := w * c
def zuTotal (w g c : ℝ) : ℝ := g * zuBase w c
def zuContribution (w g c : ℝ) : ℝ := g * zuBase w c

theorem zu_total_eq_contribution (w g c : ℝ) :
    zuTotal w g c = zuContribution w g c := rfl

/-- Hard-coding `1-p` is not the text-target gate when text is the anchor. -/
theorem text_anchor_old_new_gate_differs_at_three_quarters :
    textGate .text (3 / 4 : ℝ) ≠ 1 - (3 / 4 : ℝ) := by
  norm_num [textGate]

theorem text_anchor_cf_total_witness :
    (3 / 4 : ℝ) * (1 / 20) * 2 -
        (1 - 3 / 4) * (1 / 20) * 2 = 1 / 20 := by
  norm_num

/-- C96: image and text cross-reconstruction weights are independent.
`wt = none` preserves the historical shared `wc` for both directions. -/
def crossPairSeparate (wc : ℝ) (wt : Option ℝ) (gI gT rI rT : ℝ) : ℝ :=
  wc * gI * rI + wt.getD wc * gT * rT

theorem crossPairSeparate_default (wc gI gT rI rT : ℝ) :
    crossPairSeparate wc none gI gT rI rT =
      wc * (gI * rI + gT * rT) := by
  simp [crossPairSeparate]
  ring

theorem crossPairSeparate_text_scaled (wc rho gI gT rI rT : ℝ) :
    crossPairSeparate wc (some (rho * wc)) gI gT rI rT =
      wc * gI * rI + rho * (wc * gT * rT) := by
  simp [crossPairSeparate]
  ring

theorem crossPairSeparate_nonneg
    {wc wt gI gT rI rT : ℝ}
    (hwc : 0 ≤ wc) (hwt : 0 ≤ wt) (hgI : 0 ≤ gI) (hgT : 0 ≤ gT)
    (hrI : 0 ≤ rI) (hrT : 0 ≤ rT) :
    0 ≤ crossPairSeparate wc (some wt) gI gT rI rT := by
  unfold crossPairSeparate
  exact add_nonneg
    (mul_nonneg (mul_nonneg hwc hgI) hrI)
    (mul_nonneg (mul_nonneg hwt hgT) hrT)

end LossAttribution
