import Mathlib

/-!
C66: scalar algebra for the optional `CrossModalReader` Q-branch adapter.

The theorems cover only hard-reset bookkeeping, zero-input behavior, finite
mean spike rates, and zero output-projection initialization. They do not prove
that the surrogate derivative is the true derivative, that membrane potentials
remain bounded for arbitrary `x` and `β`, that autograd reaches every parameter,
or that query diversity, alignment, CE, retrieval, anti-collapse, convergence,
or speed improves.
-/

namespace ReaderSpikingAdapter

/-- Leaky pre-reset membrane update `v_pre = β v + (1-β)x`. -/
def membraneUpdate (β v x : ℝ) : ℝ :=
  β * v + (1 - β) * x

/-- Hard threshold spike represented as a real `0`/`1` activation. -/
noncomputable def spike (θ v : ℝ) : ℝ :=
  if θ ≤ v then 1 else 0

/-- Hard reset `v ← v - s θ`, where `s` is the forward spike. -/
noncomputable def reset (θ v : ℝ) : ℝ :=
  v - spike θ v * θ

@[simp] theorem spike_eq_zero_of_lt {θ v : ℝ} (h : v < θ) :
    spike θ v = 0 := by
  simp [spike, not_le.mpr h]

@[simp] theorem spike_eq_one_of_le {θ v : ℝ} (h : θ ≤ v) :
    spike θ v = 1 := by
  simp [spike, h]

theorem spike_nonneg (θ v : ℝ) : 0 ≤ spike θ v := by
  unfold spike
  split_ifs <;> norm_num

theorem spike_le_one (θ v : ℝ) : spike θ v ≤ 1 := by
  unfold spike
  split_ifs <;> norm_num

theorem spike_mem_unit_interval (θ v : ℝ) :
    0 ≤ spike θ v ∧ spike θ v ≤ 1 :=
  ⟨spike_nonneg θ v, spike_le_one θ v⟩

theorem reset_eq_sub_spike (θ v : ℝ) :
    reset θ v = v - spike θ v * θ := rfl

theorem reset_of_lt {θ v : ℝ} (h : v < θ) : reset θ v = v := by
  rw [reset, spike_eq_zero_of_lt h, zero_mul, sub_zero]

theorem reset_of_le {θ v : ℝ} (h : θ ≤ v) : reset θ v = v - θ := by
  rw [reset, spike_eq_one_of_le h, one_mul]

theorem zero_input_zero_state_no_spike {β θ : ℝ} (hθ : 0 < θ) :
    membraneUpdate β 0 0 = 0 ∧ spike θ 0 = 0 := by
  constructor
  · simp [membraneUpdate]
  · exact spike_eq_zero_of_lt (by linarith)

/-- Mean of finitely many values in `[0,1]` lies in `[0,1]`. -/
theorem finite_mean_bounds {ι : Type*} (s : Finset ι) (f : ι → ℝ)
    (hne : s.Nonempty) (h0 : ∀ i ∈ s, 0 ≤ f i) (h1 : ∀ i ∈ s, f i ≤ 1) :
    0 ≤ (∑ i ∈ s, f i) / (s.card : ℝ) ∧
      (∑ i ∈ s, f i) / (s.card : ℝ) ≤ 1 := by
  have hcard : 0 < (s.card : ℝ) := by
    exact_mod_cast Finset.card_pos.mpr hne
  constructor
  · exact div_nonneg (Finset.sum_nonneg h0) hcard.le
  · rw [div_le_one hcard]
    calc
      (∑ i ∈ s, f i) ≤ ∑ i ∈ s, 1 := Finset.sum_le_sum h1
      _ = (s.card : ℝ) := by simp

/-- A finite-set mean of hard spikes is a valid rate in `[0,1]`. -/
theorem finite_mean_spike_rate_bounds {ι : Type*} (s : Finset ι)
    (v : ι → ℝ) (θ : ℝ) (hne : s.Nonempty) :
    0 ≤ (∑ i ∈ s, spike θ (v i)) / (s.card : ℝ) ∧
      (∑ i ∈ s, spike θ (v i)) / (s.card : ℝ) ≤ 1 := by
  apply finite_mean_bounds s (fun i => spike θ (v i)) hne
  · intro i _
    exact spike_nonneg θ (v i)
  · intro i _
    exact spike_le_one θ (v i)

/-- Scalar form of the zero-initialized output projection residual. -/
def residual (q γ w a : ℝ) : ℝ :=
  q + γ * w * a

theorem residual_zero_output (q γ a : ℝ) :
    residual q γ 0 a = q := by
  simp [residual]

end ReaderSpikingAdapter
