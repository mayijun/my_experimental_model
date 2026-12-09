import Mathlib

/-!
C127: finite equal-weight sequence-mean FIFO bookkeeping.

This proves only natural-number capacity/age facts for an abstract ordered
history.  It does not prove that rows are independent, that old means follow
the current encoder, that recomputed Gram matrices are statistically valid,
or that a spectral objective improves alignment.
-/

namespace SequenceMeanFifo

/-- Number of retained rows after appending one row to a FIFO of size `g`. -/
def nextSize (capacity g : ℕ) : ℕ := min capacity (g + 1)

/-- The oldest retained update step after appending at `now`.

`firstStep` is the update step of the oldest row before append.  Once the
capacity is exceeded, exactly `g + 1 - capacity` oldest rows are discarded.
The formula is abstract bookkeeping; the implementation must store the actual
per-row steps rather than infer them from `now` when steps can be skipped.
-/
def oldestAfter (capacity g now firstStep : ℕ) : ℕ :=
  if g < capacity then firstStep else now + 1 - capacity

def Fresh (maxAge now oldest : ℕ) : Prop := oldest + maxAge ≥ now

theorem nextSize_le_capacity (c g : ℕ) : nextSize c g ≤ c := by
  exact min_le_left _ _

theorem nextSize_pos_of_capacity_pos (c g : ℕ) (hc : 0 < c) :
    0 < nextSize c g := by
  simp [nextSize, hc]

theorem nextSize_eq_capacity_of_full (c g : ℕ) (h : c ≤ g) :
    nextSize c g = c := by
  have h' : c ≤ g + 1 := by omega
  simp [nextSize, h']

theorem append_grows_until_full (c g : ℕ) (h : g < c) :
    nextSize c g = g + 1 := by
  simp [nextSize, h]

theorem full_age_window_bounded (c now : ℕ) :
    now - c + 1 + (c - 1) ≥ now := by
  omega

/-- At a full FIFO with consecutive update steps, the oldest age is `c-1`. -/
theorem full_oldest_age_eq (c now : ℕ) (hc : 0 < c) (hnow : c - 1 ≤ now) :
    now - (now + 1 - c) = c - 1 := by
  omega

theorem fresh_of_max_age_at_least_capacity_minus_one
    (c maxAge now : ℕ) (hc : 0 < c) (hnow : c - 1 ≤ now)
    (h : c - 1 ≤ maxAge) : Fresh maxAge now (now + 1 - c) := by
  unfold Fresh
  omega

/-- A one-step gap can make the actual oldest row older than the consecutive
formula; per-row timestamps are therefore necessary after resume/skips. -/
theorem stale_possible_with_gaps (now firstStep maxAge : ℕ)
    (h : firstStep + maxAge < now) : ¬ Fresh maxAge now firstStep := by
  unfold Fresh
  omega

/-- Sequential append of `k` rows with oldest-first eviction. -/
def appendMany (c g : ℕ) : ℕ → ℕ
  | 0 => g
  | k + 1 => nextSize c (appendMany c g k)

theorem appendMany_le_capacity (c g k : ℕ) (hg : g ≤ c) :
    appendMany c g k ≤ c := by
  induction k with
  | zero => exact hg
  | succ k ih => exact nextSize_le_capacity c (appendMany c g k)

theorem appendMany_eq_min (c g k : ℕ) (hg : g ≤ c) :
    appendMany c g k = min c (g + k) := by
  induction k with
  | zero => simp [appendMany, hg]
  | succ k ih =>
      simp only [appendMany]
      rw [ih]
      simp [nextSize]
      omega

/-- Number of history rows used before the current connected block.  The
current block has `k` rows and is never split; `h` older rows are available. -/
def windowHistory (c k h : ℕ) : ℕ := min h (c - k)

def windowSize (c k h : ℕ) : ℕ := k + windowHistory c k h

theorem windowSize_le_capacity_of_current_fits (c k h : ℕ) (hk : k ≤ c) :
    windowSize c k h ≤ c := by
  unfold windowSize windowHistory
  omega

theorem windowSize_eq_current_when_current_exceeds_capacity (c k h : ℕ)
    (hk : c < k) : windowSize c k h = k := by
  unfold windowSize windowHistory
  omega

theorem windowHistory_zero_when_current_exceeds_capacity (c k h : ℕ)
    (hk : c < k) : windowHistory c k h = 0 := by
  unfold windowHistory
  omega

end SequenceMeanFifo
