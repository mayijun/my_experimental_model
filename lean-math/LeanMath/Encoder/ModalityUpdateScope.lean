import Mathlib

/-!
C192: finite update-mask and EMA gates for mixed-pair training.

These theorems concern only coordinate selection and target immobility.  They
do not model AdamW moments/weight decay, autograd, DDP, data order, convergence,
rank recovery or semantic alignment.  The implementation must separately ensure
that inactive parameters receive `grad=None` and are skipped by the optimizer.
-/

namespace ModalityUpdateScope

universe u

section Mask

variable {ι : Type u} [DecidableEq ι]

def active (S : Finset ι) (i : ι) : ℝ := if i ∈ S then 1 else 0

theorem active_sq (S : Finset ι) (i : ι) : active S i * active S i = active S i := by
  unfold active
  by_cases h : i ∈ S <;> simp [h]

theorem inactive_zero {S : Finset ι} {i : ι} (h : i ∉ S) : active S i = 0 := by
  simp [active, h]

theorem disjoint_text_image {T I : Finset ι} (h : Disjoint T I) {i : ι}
    (hi : i ∈ T) : i ∉ I := by
  exact Finset.disjoint_left.mp h hi

end Mask

section EMA

theorem ema_active_update (μ θ t : ℝ) :
    μ * t + (1 - μ) * θ = t + (1 - μ) * (θ - t) := by
  ring

theorem ema_inactive_unchanged (μ θ t : ℝ) :
    t + 0 * ((1 - μ) * (θ - t)) = t := by
  ring

/-- A scope gate of zero leaves the target exactly unchanged for any decay. -/
theorem gated_ema_zero (μ θ t : ℝ) :
    t + 0 * (μ * t + (1 - μ) * θ - t) = t := by
  ring

/-- A scope gate of one is the ordinary EMA expression. -/
theorem gated_ema_one (μ θ t : ℝ) :
    t + 1 * (μ * t + (1 - μ) * θ - t) = μ * t + (1 - μ) * θ := by
  ring

end EMA

section Phases

/-- Absolute optimizer steps covered by text:100, image:100, joint:300. -/
def curriculumScope (step : ℕ) : String :=
  if 1 ≤ step ∧ step ≤ 100 then "text"
  else if 101 ≤ step ∧ step ≤ 200 then "image"
  else "joint"

theorem text_first_100 (step : ℕ) (h1 : 1 ≤ step) (h2 : step ≤ 100) :
    curriculumScope step = "text" := by
  simp [curriculumScope, h1, h2]

theorem image_next_100 (step : ℕ) (h1 : 101 ≤ step) (h2 : step ≤ 200) :
    curriculumScope step = "image" := by
  have hn : ¬(1 ≤ step ∧ step ≤ 100) := by omega
  simp [curriculumScope, hn, h1, h2]

theorem joint_after_200 (step : ℕ) (h : 201 ≤ step) :
    curriculumScope step = "joint" := by
  have h1 : ¬(1 ≤ step ∧ step ≤ 100) := by omega
  have h2 : ¬(101 ≤ step ∧ step ≤ 200) := by omega
  simp [curriculumScope, h1, h2]

theorem joint_phase_has_300_steps :
    curriculumScope 201 = "joint" ∧ curriculumScope 500 = "joint" ∧
      curriculumScope 501 = "joint" := by
  exact ⟨joint_after_200 201 (by omega), joint_after_200 500 (by omega),
    joint_after_200 501 (by omega)⟩

end Phases

end ModalityUpdateScope
