import Mathlib

/-!
C119: finite image-reconstruction reduction and fixed RGB affine normalization.

For `N` scalar outputs, `pixelMse` divides the squared error sum by `N`.  For
`L` patch positions and `P` output channels per position, `patchSumMean`
sums over `P` and divides by `L`.  When `N = L * P`, the latter is exactly
`P * pixelMse`, including its input derivative.

The affine normalization uses FIXED per-channel mean and scale.  It proves the
scalar target/output relation and derivative factor only.  It does not prove
that a training-set estimate is the full population mean/variance, that the
scale is optimal, that image semantics improve, or anything about Adam,
convergence, source specificity, retrieval or anti-collapse.
-/

namespace ImageReconReduction

noncomputable section

def squaredError (y t : ℝ) : ℝ := (y - t) ^ 2

def pixelMse (N : ℕ) (sum : ℝ) : ℝ := sum / N

def patchSumMean (L P : ℕ) (sum : ℝ) : ℝ := sum / L

theorem patchSumMean_eq_P_mul_pixelMse
    {L P : ℕ} (hL : 0 < L) (hP : 0 < P) (sum : ℝ) :
    patchSumMean L P sum = P * pixelMse (L * P) sum := by
  unfold patchSumMean pixelMse
  have hL' : (L : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hL)
  have hP' : (P : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hP)
  push_cast
  field_simp [hL', hP']

theorem squaredError_hasDerivAt (t y : ℝ) :
    HasDerivAt (fun x => squaredError x t) (2 * (y - t)) y := by
  unfold squaredError
  convert (hasDerivAt_id y).sub_const t |>.pow 2 using 1
  · funext x; rfl
  · norm_num

theorem pixelMse_hasDerivAt (N : ℕ) (t y : ℝ) :
    HasDerivAt (fun x => pixelMse N (squaredError x t))
      (2 * (y - t) / N) y := by
  have h := (squaredError_hasDerivAt t y).div_const (N : ℝ)
  simpa [pixelMse] using h

theorem patchSumMean_hasDerivAt (L P : ℕ) (t y : ℝ) :
    HasDerivAt (fun x => patchSumMean L P (squaredError x t))
      (2 * (y - t) / L) y := by
  have h := (squaredError_hasDerivAt t y).div_const (L : ℝ)
  simpa [patchSumMean] using h

theorem patchSumMean_deriv_eq_P_mul_pixelMse_deriv
    {L P : ℕ} (hL : 0 < L) (hP : 0 < P) (t y : ℝ) :
    deriv (fun x => patchSumMean L P (squaredError x t)) y
      = P * deriv (fun x => pixelMse (L * P) (squaredError x t)) y := by
  rw [patchSumMean_hasDerivAt L P t y |>.deriv,
      pixelMse_hasDerivAt (L * P) t y |>.deriv]
  have hL' : (L : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hL)
  have hP' : (P : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hP)
  push_cast
  field_simp [hL', hP']

/-- Fixed affine target normalization; `scale` must be positive. -/
def normalized (mean scale x : ℝ) : ℝ := (x - mean) / scale

theorem normalized_hasDerivAt (mean scale x : ℝ) (hs : scale ≠ 0) :
    HasDerivAt (normalized mean scale) (1 / scale) x := by
  unfold normalized
  convert (hasDerivAt_id x).sub_const mean |>.div_const scale using 1
  · funext y; rfl

theorem normalized_squaredError_deriv
    (mean scale t y : ℝ) (hs : scale ≠ 0) :
    deriv (fun x => squaredError (normalized mean scale x)
      (normalized mean scale t)) y
      = 2 * (normalized mean scale y - normalized mean scale t) / scale := by
  have hy := normalized_hasDerivAt mean scale y hs
  have hsq := squaredError_hasDerivAt (normalized mean scale t)
    (normalized mean scale y)
  have hcomp := hsq.comp y hy
  convert hcomp.deriv using 1
  · simp [Function.comp_def, normalized]
  · simp [div_eq_mul_inv]

theorem normalized_error_eq_error_div_scale
    (mean scale t y : ℝ) :
    normalized mean scale y - normalized mean scale t = (y - t) / scale := by
  unfold normalized
  ring

end

end ImageReconReduction
