import Mathlib
theorem t1 : 0 < Real.exp (-2) := by norm_num
theorem t2 : Real.exp (-2) ≤ 1 / 3 := by
  have h : Real.exp 2 ≥ 3 := by linarith [Real.add_one_le_exp (2:ℝ), Real.add_one_le_exp (1:ℝ)]
  have h2 : Real.exp (-2) = 1 / Real.exp 2 := by rw [Real.exp_neg]; field_simp
  rw [h2]; rw [one_div_le_one_div (by positivity) h]; linarith
#eval (Real.exp (-2 : ℝ) : ℝ)
