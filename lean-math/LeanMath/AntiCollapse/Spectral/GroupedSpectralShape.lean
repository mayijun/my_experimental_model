import Mathlib
import LeanMath.AntiCollapse.Spectral.MinimumParticipationRatio

/-! # 分组残差谱形：固定目标、方向导数与有限边界

对应 `math/dev.md` §2.2.11.9（G6–G11）。只处理有限实数矩阵
`W D : Fin d → Fin d → ℝ` 上的标量统计量及其沿 `W+tD` 的方向导数，
以及固定目标容量的自然数算术和显式有限 witness。

另证一般秩 1 外积 `u uᵀ` 的 `H u=uᵀH=0`、满维 `wI` 的 `H=0`，
以及对称幂等正交投影支撑上的左右零收缩。不证明完整 Fréchet 矩阵分析、
PSD 到特征值转换、一般秩定理、一般谱分解到投影的转换、
PyTorch autograd、真实 token/编码器参数的完整梯度、Chan 历史合并、
DDP、checkpoint、收敛或训练收益。容量通过不等于实际 PR 可达；
`rgoal` 的自然数条件只是容量上界的比较。
-/

namespace GroupedSpectralShape

open Finset BigOperators Matrix
open scoped Topology

noncomputable section

/-- 未归一化迹 `tr W`。 -/
def trW {d : ℕ} (W : Fin d → Fin d → ℝ) : ℝ := ∑ j, W j j

/-- Frobenius 平方 `Σjk Wjk²`，不是 `tr(W²)`。 -/
def frobW {d : ℕ} (W : Fin d → Fin d → ℝ) : ℝ := ∑ j, ∑ k, W j k ^ 2

/-- `T=trW/N`。 -/
def Tstat {d : ℕ} (N : ℝ) (W : Fin d → Fin d → ℝ) : ℝ := trW W / N

/-- `S=frobW/N²`；对对称 PSD 矩阵才等于 `Σ λ²`。 -/
def Sstat {d : ℕ} (N : ℝ) (W : Fin d → Fin d → ℝ) : ℝ := frobW W / N ^ 2

/-- `c=S/T²`。 -/
def cstat {d : ℕ} (N : ℝ) (W : Fin d → Fin d → ℝ) : ℝ :=
  Sstat N W / Tstat N W ^ 2

/-- 固定实数目标 `r` 的铰链高度 `h=max(c-1/r)0`。 -/
def hstat {d : ℕ} (N r : ℝ) (W : Fin d → Fin d → ℝ) : ℝ :=
  max (cstat N W - 1 / r) 0

/-- 平方铰链 `L=h²`。 -/
def Lstat {d : ℕ} (N r : ℝ) (W : Fin d → Fin d → ℝ) : ℝ := hstat N r W ^ 2

/-- G9 的候选矩阵 `H=4h/T² (W/N-S/T I)`。 -/
def Hpr {d : ℕ} (N r : ℝ) (W : Fin d → Fin d → ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  Matrix.of (fun j k => 4 * hstat N r W / Tstat N W ^ 2 *
    (W j k / N - (Sstat N W / Tstat N W) * (if j = k then 1 else 0)))

theorem Hpr_apply {d : ℕ} (N r : ℝ) (W : Fin d → Fin d → ℝ) (j k : Fin d) :
    Hpr N r W j k = 4 * hstat N r W / Tstat N W ^ 2 *
      (W j k / N - (Sstat N W / Tstat N W) * (if j = k then 1 else 0)) := rfl

private theorem trW_line {d : ℕ} (W D : Fin d → Fin d → ℝ) (t : ℝ) :
    trW (fun j k => W j k + t * D j k) = trW W + t * trW D := by
  unfold trW
  rw [Finset.sum_add_distrib]
  congr 1
  exact (Finset.mul_sum Finset.univ (fun j => D j j) t).symm

private theorem frobW_line {d : ℕ} (W D : Fin d → Fin d → ℝ) (t : ℝ) :
    frobW (fun j k => W j k + t * D j k) =
      frobW W + t * (2 * ∑ j, ∑ k, W j k * D j k) + t ^ 2 * frobW D := by
  unfold frobW
  have hrow : ∀ j, ∑ k, (W j k + t * D j k) ^ 2 =
      (∑ k, W j k ^ 2) + t * (2 * ∑ k, W j k * D j k) +
        t ^ 2 * ∑ k, D j k ^ 2 := by
    intro j
    simp_rw [add_sq, mul_pow]
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
    have hcross : ∑ k, 2 * W j k * (t * D j k) =
        t * (2 * ∑ k, W j k * D j k) := by
      calc
        ∑ k, 2 * W j k * (t * D j k) = ∑ k, t * (2 * (W j k * D j k)) :=
          Finset.sum_congr rfl (fun k _ => by ring)
        _ = t * ∑ k, 2 * (W j k * D j k) :=
          (Finset.mul_sum Finset.univ (fun k => 2 * (W j k * D j k)) t).symm
        _ = t * (2 * ∑ k, W j k * D j k) := by
          congr 1
          exact (Finset.mul_sum Finset.univ (fun k => W j k * D j k) 2).symm
    have hlast : ∑ k, t ^ 2 * D j k ^ 2 = t ^ 2 * ∑ k, D j k ^ 2 :=
      (Finset.mul_sum Finset.univ (fun k => D j k ^ 2) (t ^ 2)).symm
    rw [hcross, hlast]
  calc
    ∑ j, ∑ k, (W j k + t * D j k) ^ 2 =
        ∑ j, ((∑ k, W j k ^ 2) + t * (2 * ∑ k, W j k * D j k) +
          t ^ 2 * ∑ k, D j k ^ 2) := Finset.sum_congr rfl (fun j _ => hrow j)
    _ = frobW W + t * (2 * ∑ j, ∑ k, W j k * D j k) + t ^ 2 * frobW D := by
      have hsum : ∑ j, ((∑ k, W j k ^ 2) + t * (2 * ∑ k, W j k * D j k) +
          t ^ 2 * ∑ k, D j k ^ 2) =
          (∑ j, ∑ k, W j k ^ 2) + ∑ j, t * (2 * ∑ k, W j k * D j k) +
            ∑ j, t ^ 2 * ∑ k, D j k ^ 2 := by
        simp only [Finset.sum_add_distrib]
      rw [hsum]
      have hcross : ∑ j, t * (2 * ∑ k, W j k * D j k) =
          t * (2 * ∑ j, ∑ k, W j k * D j k) := by
        calc
          ∑ j, t * (2 * ∑ k, W j k * D j k) = t * ∑ j, 2 * ∑ k, W j k * D j k :=
            (Finset.mul_sum Finset.univ (fun j => 2 * ∑ k, W j k * D j k) t).symm
          _ = t * (2 * ∑ j, ∑ k, W j k * D j k) := by
            congr 1
            exact (Finset.mul_sum Finset.univ (fun j => ∑ k, W j k * D j k) 2).symm
      have hlast : ∑ j, t ^ 2 * ∑ k, D j k ^ 2 = t ^ 2 * ∑ j, ∑ k, D j k ^ 2 :=
        (Finset.mul_sum Finset.univ (fun j => ∑ k, D j k ^ 2) (t ^ 2)).symm
      rw [hcross, hlast]
      rfl

/-- 沿 `W+tD` 的 `trW` 在 0 处的导数。 -/
theorem hasDerivAt_trW_line {d : ℕ} (W D : Fin d → Fin d → ℝ) :
    HasDerivAt (fun t => trW (fun j k => W j k + t * D j k)) (trW D) 0 := by
  have h : (fun t => trW (fun j k => W j k + t * D j k)) =
      fun t => trW W + t * trW D := by
    funext t
    exact trW_line W D t
  rw [h]
  simpa using (hasDerivAt_id (0 : ℝ)).mul_const (trW D) |>.const_add (trW W)

/-- 沿 `W+tD` 的 `frobW` 在 0 处的导数。 -/
theorem hasDerivAt_frobW_line {d : ℕ} (W D : Fin d → Fin d → ℝ) :
    HasDerivAt (fun t => frobW (fun j k => W j k + t * D j k))
      (2 * ∑ j, ∑ k, W j k * D j k) 0 := by
  have h : (fun t => frobW (fun j k => W j k + t * D j k)) =
      fun t => frobW W + t * (2 * ∑ j, ∑ k, W j k * D j k) + t ^ 2 * frobW D := by
    funext t
    exact frobW_line W D t
  rw [h]
  have hlin : HasDerivAt (fun t : ℝ => t * (2 * ∑ j, ∑ k, W j k * D j k))
      (2 * ∑ j, ∑ k, W j k * D j k) 0 := by
    simpa using (hasDerivAt_id (0 : ℝ)).mul_const (2 * ∑ j, ∑ k, W j k * D j k)
  have hquad : HasDerivAt (fun t : ℝ => t ^ 2 * frobW D) 0 0 := by
    have hp := (hasDerivAt_id (0 : ℝ)).pow 2
    have hm := hp.mul_const (frobW D)
    simpa using hm
  convert (hlin.add hquad).const_add (frobW W) using 1
  · funext t
    dsimp
    ring
  · ring

private theorem Tstat_line_eq {d : ℕ} (N : ℝ) (W D : Fin d → Fin d → ℝ) (t : ℝ) :
    Tstat N (fun j k => W j k + t * D j k) = Tstat N W + t * (trW D / N) := by
  unfold Tstat
  rw [trW_line]
  ring

private theorem Wline_zero {d : ℕ} (W D : Fin d → Fin d → ℝ) :
    (fun j k => W j k + (0 : ℝ) * D j k) = W := by
  funext j k
  ring

private theorem Sstat_line_eq {d : ℕ} (N : ℝ) (W D : Fin d → Fin d → ℝ) (t : ℝ) :
    Sstat N (fun j k => W j k + t * D j k) =
      Sstat N W + t * (2 * (∑ j, ∑ k, W j k * D j k) / N ^ 2) +
        t ^ 2 * (frobW D / N ^ 2) := by
  unfold Sstat
  rw [frobW_line]
  simp only [div_eq_mul_inv]
  ring

/-- 活跃铰链处的精确有限实数方向导数，形式与 G9 展开一致。 -/
theorem hasDerivAt_Lstat_line_of_active {d : ℕ} {N r : ℝ}
    (W D : Fin d → Fin d → ℝ) (hN : 0 < N) (hT : Tstat N W ≠ 0)
    (hr : 0 < r) (hc : 1 / r < cstat N W) :
    HasDerivAt (fun t => Lstat N r (fun j k => W j k + t * D j k))
      (4 * hstat N r W *
        ((∑ j, ∑ k, W j k * D j k) / (N ^ 2 * Tstat N W ^ 2) -
          Sstat N W * trW D / (N * Tstat N W ^ 3))) 0 := by
  have hNne : N ≠ 0 := ne_of_gt hN
  have hT2 : Tstat N W ^ 2 ≠ 0 := pow_ne_zero 2 hT
  have hT3 : Tstat N W ^ 3 ≠ 0 := pow_ne_zero 3 hT
  have hcont : ContinuousAt (fun t => cstat N (fun j k => W j k + t * D j k)) 0 := by
    have hTcont : ContinuousAt (fun t => Tstat N (fun j k => W j k + t * D j k)) 0 := by
      rw [show (fun t => Tstat N (fun j k => W j k + t * D j k)) =
        fun t => Tstat N W + t * (trW D / N) from funext (Tstat_line_eq N W D)]
      fun_prop
    have hScont : ContinuousAt (fun t => Sstat N (fun j k => W j k + t * D j k)) 0 := by
      rw [show (fun t => Sstat N (fun j k => W j k + t * D j k)) =
        fun t => Sstat N W + t * (2 * (∑ j, ∑ k, W j k * D j k) / N ^ 2) +
          t ^ 2 * (frobW D / N ^ 2) from funext (Sstat_line_eq N W D)]
      fun_prop
    exact hScont.div (hTcont.pow 2) (by simpa only [Wline_zero] using hT2)
  have hgt : (1 / r) - (1 / r) < cstat N W - 1 / r := by linarith
  have hev : ∀ᶠ t in 𝓝 (0 : ℝ),
      1 / r < cstat N (fun j k => W j k + t * D j k) := by
    have hconst : ContinuousAt (fun _ : ℝ => 1 / r) 0 := continuousAt_const
    apply hconst.eventually_lt hcont
    simpa only [Wline_zero] using hc
  have heq : (fun t => Lstat N r (fun j k => W j k + t * D j k)) =ᶠ[𝓝 (0 : ℝ)]
      fun t => (cstat N (fun j k => W j k + t * D j k) - 1 / r) ^ 2 := by
    filter_upwards [hev] with t ht
    unfold Lstat hstat
    rw [max_eq_left (by linarith)]
  have hTd : HasDerivAt (fun t => Tstat N (fun j k => W j k + t * D j k))
      (trW D / N) 0 := by
    rw [show (fun t => Tstat N (fun j k => W j k + t * D j k)) =
      fun t => Tstat N W + t * (trW D / N) from funext (Tstat_line_eq N W D)]
    simpa using (hasDerivAt_id (0 : ℝ)).mul_const (trW D / N) |>.const_add (Tstat N W)
  have hSd : HasDerivAt (fun t => Sstat N (fun j k => W j k + t * D j k))
      (2 * (∑ j, ∑ k, W j k * D j k) / N ^ 2) 0 := by
    rw [show (fun t => Sstat N (fun j k => W j k + t * D j k)) =
      fun t => Sstat N W + t * (2 * (∑ j, ∑ k, W j k * D j k) / N ^ 2) +
        t ^ 2 * (frobW D / N ^ 2) from funext (Sstat_line_eq N W D)]
    have hlin : HasDerivAt
        (fun t : ℝ => t * (2 * (∑ j, ∑ k, W j k * D j k) / N ^ 2))
        (2 * (∑ j, ∑ k, W j k * D j k) / N ^ 2) 0 := by
      simpa using (hasDerivAt_id (0 : ℝ)).mul_const
        (2 * (∑ j, ∑ k, W j k * D j k) / N ^ 2)
    have hquad : HasDerivAt (fun t : ℝ => t ^ 2 * (frobW D / N ^ 2)) 0 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).pow 2).mul_const (frobW D / N ^ 2)
    convert (hlin.add hquad).const_add (Sstat N W) using 1
    · funext t
      dsimp
      ring
    · ring
  have hT0 : ((fun t => Tstat N (fun j k => W j k + t * D j k)) ^ 2) 0 ≠ 0 := by
    change Tstat N (fun j k => W j k + (0 : ℝ) * D j k) ^ 2 ≠ 0
    rw [Wline_zero]
    exact hT2
  have hcd0 := hSd.div (hTd.pow 2) hT0
  have hS0 : Sstat N (fun j k => W j k + (0 : ℝ) * D j k) = Sstat N W := by
    rw [Wline_zero]
  have hTval0 : Tstat N (fun j k => W j k + (0 : ℝ) * D j k) = Tstat N W := by
    rw [Wline_zero]
  simp only [Pi.pow_apply, hS0, hTval0] at hcd0
  have hcd : HasDerivAt (fun t => cstat N (fun j k => W j k + t * D j k))
      ((2 * (∑ j, ∑ k, W j k * D j k) / N ^ 2) / Tstat N W ^ 2 -
        Sstat N W * (2 * Tstat N W * (trW D / N)) / Tstat N W ^ 4) 0 := by
    convert hcd0 using 1
    · rfl
    · field_simp [hT]
      ring
  have hLd := (hcd.sub_const (1 / r)).pow 2
  norm_num at hLd
  have hLd' : HasDerivAt (fun t => (cstat N (fun j k => W j k + t * D j k) - 1 / r) ^ 2)
      (2 * (cstat N W - 1 / r) *
        ((2 * (∑ j, ∑ k, W j k * D j k) / N ^ 2) / Tstat N W ^ 2 -
          Sstat N W * (2 * Tstat N W * (trW D / N)) / Tstat N W ^ 4)) 0 := by
    convert hLd using 1
    · funext t
      simp only [Pi.pow_apply]
      ring
    · ring
  have hh : hstat N r W = cstat N W - 1 / r := by
    unfold hstat
    exact max_eq_left (by linarith)
  have hcW : cstat N W = Sstat N W / Tstat N W ^ 2 := rfl
  apply hLd'.congr_of_eventuallyEq heq |>.congr_deriv ?_
  rw [hh]
  field_simp [hNne, hT, hT2, hT3]
  ring

/-- 铰链在非活跃区 `c<1/r` 的局部零导数。 -/
theorem hasDerivAt_Lstat_line_of_inactive {d : ℕ} {N r : ℝ}
    (W D : Fin d → Fin d → ℝ) (hT : Tstat N W ≠ 0)
    (hc : cstat N W < 1 / r) :
    HasDerivAt (fun t => Lstat N r (fun j k => W j k + t * D j k)) 0 0 := by
  have hN : N ≠ 0 := by
    intro hN0
    exfalso
    apply hT
    simp [Tstat, hN0]
  have hT2 : Tstat N W ^ 2 ≠ 0 := pow_ne_zero 2 hT
  have hcont : ContinuousAt (fun t => cstat N (fun j k => W j k + t * D j k)) 0 := by
    have hTcont : ContinuousAt (fun t => Tstat N (fun j k => W j k + t * D j k)) 0 := by
      rw [show (fun t => Tstat N (fun j k => W j k + t * D j k)) =
        fun t => Tstat N W + t * (trW D / N) from funext (Tstat_line_eq N W D)]
      fun_prop
    have hScont : ContinuousAt (fun t => Sstat N (fun j k => W j k + t * D j k)) 0 := by
      rw [show (fun t => Sstat N (fun j k => W j k + t * D j k)) =
        fun t => Sstat N W + t * (2 * (∑ j, ∑ k, W j k * D j k) / N ^ 2) +
          t ^ 2 * (frobW D / N ^ 2) from funext (Sstat_line_eq N W D)]
      fun_prop
    exact hScont.div (hTcont.pow 2) (by simpa only [Wline_zero] using hT2)
  have hev : ∀ᶠ t in 𝓝 (0 : ℝ),
      cstat N (fun j k => W j k + t * D j k) < 1 / r := by
    have hconst : ContinuousAt (fun _ : ℝ => 1 / r) 0 := continuousAt_const
    apply hcont.eventually_lt hconst
    simpa only [Wline_zero] using hc
  have heq : (fun t => Lstat N r (fun j k => W j k + t * D j k)) =ᶠ[𝓝 (0 : ℝ)]
      fun _ => 0 := by
    filter_upwards [hev] with t ht
    unfold Lstat hstat
    rw [max_eq_right (by linarith)]
    norm_num
  exact (hasDerivAt_const (0 : ℝ) (0 : ℝ)).congr_of_eventuallyEq heq

/-- G9 矩阵与 `D/N` 的 Frobenius 收缩恰好等于标量方向导数。 -/
theorem Hpr_colon_D_div_N {d : ℕ} {N r : ℝ}
    (W D : Fin d → Fin d → ℝ) (hT : Tstat N W ≠ 0) :
    ∑ j, ∑ k, Hpr N r W j k * (D j k / N) =
      4 * hstat N r W *
        ((∑ j, ∑ k, W j k * D j k) / (N ^ 2 * Tstat N W ^ 2) -
          Sstat N W * trW D / (N * Tstat N W ^ 3)) := by
  have hN : N ≠ 0 := by
    intro hN0
    exfalso
    apply hT
    simp [Tstat, hN0]
  let X : ℝ := ∑ j, ∑ k, W j k * D j k
  let a : ℝ := 4 * hstat N r W / Tstat N W ^ 2
  let b : ℝ := Sstat N W / Tstat N W
  have hentry : ∀ j k, Hpr N r W j k * (D j k / N) =
      a * (W j k * D j k / N ^ 2 -
        b * (if j = k then (1 : ℝ) else 0) * D j k / N) := by
    intro j k
    rw [Hpr_apply]
    dsimp only [a, b]
    ring
  calc
    ∑ j, ∑ k, Hpr N r W j k * (D j k / N) =
        ∑ j, ∑ k, a * (W j k * D j k / N ^ 2 -
          b * (if j = k then (1 : ℝ) else 0) * D j k / N) :=
      Finset.sum_congr rfl (fun j _ =>
        Finset.sum_congr rfl (fun k _ => hentry j k))
    _ = a * (X / N ^ 2 - b * (trW D / N)) := by
      have hsplit : ∀ j, ∑ k, a * (W j k * D j k / N ^ 2 -
          b * (if j = k then (1 : ℝ) else 0) * D j k / N) =
          (∑ k, a * (W j k * D j k / N ^ 2)) -
            ∑ k, a * (b * (if j = k then (1 : ℝ) else 0) * D j k / N) := by
        intro j
        simp_rw [mul_sub]
        rw [Finset.sum_sub_distrib]
      have hX : ∑ j, ∑ k, a * (W j k * D j k / N ^ 2) = a * (X / N ^ 2) := by
        have hrow : ∀ j, ∑ k, a * (W j k * D j k / N ^ 2) =
            a * ∑ k, W j k * D j k / N ^ 2 := fun j =>
          (Finset.mul_sum Finset.univ (fun k => W j k * D j k / N ^ 2) a).symm
        calc
          ∑ j, ∑ k, a * (W j k * D j k / N ^ 2) =
              ∑ j, a * ∑ k, W j k * D j k / N ^ 2 :=
            Finset.sum_congr rfl (fun j _ => hrow j)
          _ = a * ∑ j, ∑ k, W j k * D j k / N ^ 2 :=
            (Finset.mul_sum Finset.univ (fun j => ∑ k, W j k * D j k / N ^ 2) a).symm
          _ = a * (X / N ^ 2) := by
            congr 1
            simp only [X, Finset.sum_div]
      have hI : ∑ j, ∑ k, a * (b * (if j = k then (1 : ℝ) else 0) * D j k / N) =
          a * (b * (trW D / N)) := by
        have hrow : ∀ j, ∑ k, a * (b * (if j = k then (1 : ℝ) else 0) * D j k / N) =
            a * b * D j j / N := by
          intro j
          rw [Finset.sum_eq_single j]
          · simp only [ite_true]
            ring
          · intro k _ hkj
            have hjk : j ≠ k := fun h => hkj h.symm
            simp only [ite_eq_right hjk, mul_zero]
            ring
          · intro hj
            exact (hj (Finset.mem_univ j)).elim
        calc
          ∑ j, ∑ k, a * (b * (if j = k then (1 : ℝ) else 0) * D j k / N) =
              ∑ j, a * b * D j j / N := Finset.sum_congr rfl (fun j _ => hrow j)
          _ = a * b * (trW D / N) := by
            unfold trW
            simp only [div_eq_mul_inv]
            calc
              ∑ j, a * b * D j j * N⁻¹ = ∑ j, (a * b * D j j) * N⁻¹ := rfl
              _ = (∑ j, a * b * D j j) * N⁻¹ :=
                (Finset.sum_mul Finset.univ (fun j => a * b * D j j) N⁻¹).symm
              _ = (a * b * ∑ j, D j j) * N⁻¹ := by
                congr 1
                exact (Finset.mul_sum Finset.univ (fun j => D j j) (a * b)).symm
              _ = a * b * ((∑ j, D j j) * N⁻¹) := by ring
          _ = a * (b * (trW D / N)) := by ring
      calc
        ∑ j, ∑ k, a * (W j k * D j k / N ^ 2 -
            b * (if j = k then (1 : ℝ) else 0) * D j k / N) =
            (∑ j, ∑ k, a * (W j k * D j k / N ^ 2)) -
              ∑ j, ∑ k, a * (b * (if j = k then (1 : ℝ) else 0) * D j k / N) := by
          simp_rw [hsplit]
          rw [Finset.sum_sub_distrib]
        _ = (a * (X / N ^ 2)) - a * (b * (trW D / N)) := by rw [hX, hI]
        _ = a * (X / N ^ 2 - b * (trW D / N)) := by ring
    _ = 4 * hstat N r W *
        (X / (N ^ 2 * Tstat N W ^ 2) -
          Sstat N W * trW D / (N * Tstat N W ^ 3)) := by
      simp only [a, b]
      field_simp [hN, hT]

/-- 固定目标的容量比较：`min d ν < rgoal` 即不可达状态。 -/
def targetUnreachable (d N A rgoal : ℕ) : Prop := min d (N - A) < rgoal

/-- `N=A+ν` 时，`rgoal≤min d ν` 等价于两个独立上界。 -/
theorem goal_le_min_iff {d N A nu rgoal : ℕ}
    (_hNA : N = A + nu) :
    rgoal ≤ min d nu ↔ rgoal ≤ d ∧ rgoal ≤ nu := by
  exact Nat.le_min

/-- 不可达条件与容量合取的否定等价；这只是计数算术。 -/
theorem targetUnreachable_iff_not_capacity {d N A rgoal : ℕ}
    (hNA : N = A + nu) :
    targetUnreachable d N A rgoal ↔ ¬ (rgoal ≤ d ∧ rgoal ≤ nu) := by
  unfold targetUnreachable
  rw [show N - A = nu by omega]
  rw [← goal_le_min_iff hNA]
  omega

/-- `ν<2` 且 `rgoal≥2` 时，固定目标容量不可达。 -/
theorem targetUnreachable_of_nu_lt_two {d N A nu rgoal : ℕ}
    (hNA : N = A + nu) (hnu : nu < 2) (hr : 2 ≤ rgoal) :
    targetUnreachable d N A rgoal := by
  rw [targetUnreachable_iff_not_capacity hNA]
  omega

/-- 显式秩 1 矩阵 `diag(1,0,0)`。 -/
def rankOneW3 : Fin 3 → Fin 3 → ℝ :=
  fun j k => if j = k ∧ j = 0 then 1 else 0

@[simp] theorem rankOneW3_apply (j k : Fin 3) :
    rankOneW3 j k = if j = k ∧ j = 0 then 1 else 0 := rfl

theorem rankOneW3_tr : trW rankOneW3 = 1 := by
  simp [trW, rankOneW3]

theorem rankOneW3_frob : frobW rankOneW3 = 1 := by
  unfold frobW
  have h00 : rankOneW3 0 0 = 1 := by norm_num [rankOneW3]
  have h01 : rankOneW3 0 1 = 0 := by norm_num [rankOneW3]
  have h02 : rankOneW3 0 2 = 0 := by norm_num [rankOneW3]
  have h10 : rankOneW3 1 0 = 0 := by norm_num [rankOneW3]
  have h11 : rankOneW3 1 1 = 0 := by norm_num [rankOneW3]
  have h12 : rankOneW3 1 2 = 0 := by norm_num [rankOneW3]
  have h20 : rankOneW3 2 0 = 0 := by norm_num [rankOneW3]
  have h21 : rankOneW3 2 1 = 0 := by norm_num [rankOneW3]
  have h22 : rankOneW3 2 2 = 0 := by norm_num [rankOneW3]
  simp only [Fin.sum_univ_three, h00, h01, h02, h10, h11, h12, h20, h21, h22]
  norm_num

theorem rankOneW3_T : Tstat 1 rankOneW3 = 1 := by
  simp [Tstat, rankOneW3_tr]

theorem rankOneW3_S : Sstat 1 rankOneW3 = 1 := by
  simp [Sstat, rankOneW3_frob]

theorem rankOneW3_c : cstat 1 rankOneW3 = 1 := by
  simp [cstat, rankOneW3_T, rankOneW3_S]

theorem rankOneW3_h : hstat 1 2 rankOneW3 = 1 / 2 := by
  unfold hstat
  rw [rankOneW3_c]
  norm_num

theorem rankOneW3_L : Lstat 1 2 rankOneW3 = 1 / 4 := by
  unfold Lstat
  rw [rankOneW3_h]
  norm_num

/-- 按 G9 公式，`h=1/2` 时 `H=diag(0,-2,-2)`，所以秩 1 的 `H` 本身非零。 -/
theorem rankOneW3_H_diag :
    Hpr 1 2 rankOneW3 0 0 = 0 ∧
      Hpr 1 2 rankOneW3 1 1 = -2 ∧
      Hpr 1 2 rankOneW3 2 2 = -2 := by
  have hT := rankOneW3_T
  have hS := rankOneW3_S
  have hh := rankOneW3_h
  simp only [Hpr_apply]
  rw [hh, hT, hS]
  norm_num [rankOneW3]

/-- 显式 `e0` 方向在 PR 矩阵的零空间中。 -/
theorem rankOneW3_H_mulVec_e0 :
    Hpr 1 2 rankOneW3 *ᵥ (fun j => if j = 0 then 1 else 0) = 0 := by
  have hT := rankOneW3_T
  have hS := rankOneW3_S
  have hh := rankOneW3_h
  ext j
  fin_cases j <;>
    norm_num [mulVec, dotProduct, Fin.sum_univ_three, Hpr_apply, hh, hT, hS, rankOneW3]

/-- 任意 `R=a e0` 的当前 token 方向收缩为零；`N=1`，因子 2 不改变零。 -/
theorem rankOneW3_token_gradient_zero (a : ℝ) :
    (a • (fun j => if j = 0 then (1 : ℝ) else 0)) ᵥ* Hpr 1 2 rankOneW3 = 0 := by
  have hsymm : (Hpr 1 2 rankOneW3)ᵀ = Hpr 1 2 rankOneW3 := by
    ext j k
    rw [Matrix.transpose_apply, Hpr_apply, Hpr_apply]
    have hif : (if k = j then (1 : ℝ) else 0) = (if j = k then (1 : ℝ) else 0) := by
      by_cases hjk : j = k
      · subst k
        simp
      · simp [hjk, Ne.symm hjk]
    rw [hif]
    have hW : rankOneW3 k j = rankOneW3 j k := by
      by_cases hjk : j = k
      · subst k
        rfl
      · simp [rankOneW3, hjk, Ne.symm hjk]
    rw [hW]
  have hrow : (fun j => if j = 0 then (1 : ℝ) else 0) ᵥ* Hpr 1 2 rankOneW3 = 0 := by
    rw [show (fun j => if j = 0 then (1 : ℝ) else 0) ᵥ* Hpr 1 2 rankOneW3 =
      (Hpr 1 2 rankOneW3)ᵀ *ᵥ (fun j => if j = 0 then (1 : ℝ) else 0) by
        rw [← Matrix.vecMul_transpose]
        simp]
    rw [hsymm]
    exact rankOneW3_H_mulVec_e0
  rw [Matrix.smul_vecMul, hrow]
  simp

/-- 一般秩 1 外积 `W=u uᵀ`，不归一化 `u`。 -/
def rankOneOuter {d : ℕ} (u : Fin d → ℝ) : Fin d → Fin d → ℝ :=
  fun j k => u j * u k

private theorem sum_sq_pos_of_vec_ne_zero {d : ℕ} (u : Fin d → ℝ) (hu : u ≠ 0) :
    0 < ∑ j, u j ^ 2 := by
  have hex : ∃ j, u j ≠ 0 := by
    by_contra hno
    apply hu
    funext j
    by_contra hj
    exact hno ⟨j, hj⟩
  obtain ⟨j, hj⟩ := hex
  exact Finset.sum_pos' (fun i _ => sq_nonneg (u i))
    ⟨j, Finset.mem_univ j, sq_pos_of_ne_zero hj⟩

private theorem trW_rankOneOuter {d : ℕ} (u : Fin d → ℝ) :
    trW (rankOneOuter u) = ∑ j, u j ^ 2 := by
  unfold trW rankOneOuter
  exact Finset.sum_congr rfl (fun j _ => by ring)

private theorem frobW_rankOneOuter {d : ℕ} (u : Fin d → ℝ) :
    frobW (rankOneOuter u) = (∑ j, u j ^ 2) ^ 2 := by
  unfold frobW rankOneOuter
  calc
    ∑ j, ∑ k, (u j * u k) ^ 2 = ∑ j, ∑ k, u j ^ 2 * u k ^ 2 := by
      exact Finset.sum_congr rfl (fun j _ =>
        Finset.sum_congr rfl (fun k _ => by ring))
    _ = (∑ j, u j ^ 2) * ∑ k, u k ^ 2 := by
      exact (Finset.sum_mul_sum Finset.univ Finset.univ
        (fun j => u j ^ 2) (fun k => u k ^ 2)).symm
    _ = (∑ j, u j ^ 2) ^ 2 := by ring

private theorem SdivT_rankOneOuter {d N : ℕ}
    (u : Fin d → ℝ) (hN : 0 < N) (hQ : ∑ j, u j ^ 2 ≠ 0) :
    Sstat N (rankOneOuter u) / Tstat N (rankOneOuter u) =
      (∑ j, u j ^ 2) / N := by
  have hN0 : (N : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hN)
  rw [Sstat, Tstat, frobW_rankOneOuter, trW_rankOneOuter]
  field_simp [hN0, hQ]

private theorem rankOneOuter_row_sum {d N : ℕ} (u : Fin d → ℝ) (j : Fin d) :
    ∑ k, (u j * u k / (N : ℝ) -
      ((∑ i, u i ^ 2) / (N : ℝ)) * (if j = k then (1 : ℝ) else 0)) * u k = 0 := by
  simp only [sub_mul]
  rw [Finset.sum_sub_distrib]
  have hleft : ∑ k, (u j * u k / (N : ℝ)) * u k =
      (u j / (N : ℝ)) * ∑ k, u k ^ 2 := by
    calc
      ∑ k, (u j * u k / (N : ℝ)) * u k =
          ∑ k, (u j / (N : ℝ)) * u k ^ 2 :=
        Finset.sum_congr rfl (fun k _ => by ring)
      _ = (u j / (N : ℝ)) * ∑ k, u k ^ 2 :=
        (Finset.mul_sum Finset.univ (fun k => u k ^ 2) (u j / (N : ℝ))).symm
  have hright : ∑ k, (((∑ i, u i ^ 2) / (N : ℝ)) *
        (if j = k then (1 : ℝ) else 0)) * u k =
      ((∑ i, u i ^ 2) / (N : ℝ)) * u j := by
    calc
      ∑ k, (((∑ i, u i ^ 2) / (N : ℝ)) *
          (if j = k then (1 : ℝ) else 0)) * u k =
          ∑ k, if j = k then ((∑ i, u i ^ 2) / (N : ℝ)) * u k else 0 := by
        apply Finset.sum_congr rfl
        intro k _
        by_cases hjk : j = k
        · simp [hjk]
        · simp [hjk]
      _ = ((∑ i, u i ^ 2) / (N : ℝ)) * u j := by
        rw [Finset.sum_ite_eq Finset.univ j
          (fun k => ((∑ i, u i ^ 2) / (N : ℝ)) * u k)]
        simp
  rw [hleft, hright]
  ring

/-- 一般秩 1 外积的 PR 矩阵零空间：`H_PR u=0`。
只要 `N>0,u≠0`，对任意实数目标 `r` 均成立；不要求铰链活跃。 -/
theorem Hpr_mulVec_rankOneOuter_eq_zero {d N : ℕ} (r : ℝ)
    (u : Fin d → ℝ) (hN : 0 < N) (hu : u ≠ 0) :
    Hpr N r (rankOneOuter u) *ᵥ u = 0 := by
  have hQ : ∑ j, u j ^ 2 ≠ 0 := ne_of_gt (sum_sq_pos_of_vec_ne_zero u hu)
  have hb := SdivT_rankOneOuter (N := N) u hN hQ
  ext j
  simp only [Matrix.mulVec, dotProduct, Pi.zero_apply]
  let a : ℝ := 4 * hstat N r (rankOneOuter u) / Tstat N (rankOneOuter u) ^ 2
  calc
    ∑ k, Hpr N r (rankOneOuter u) j k * u k =
        ∑ k, a * ((u j * u k / (N : ℝ) -
          ((∑ i, u i ^ 2) / (N : ℝ)) * (if j = k then (1 : ℝ) else 0)) * u k) := by
      apply Finset.sum_congr rfl
      intro k _
      rw [Hpr_apply, hb]
      dsimp only [a, rankOneOuter]
      ring
    _ = a * ∑ k, (u j * u k / (N : ℝ) -
          ((∑ i, u i ^ 2) / (N : ℝ)) * (if j = k then (1 : ℝ) else 0)) * u k := by
      rw [Finset.mul_sum]
    _ = 0 := by rw [rankOneOuter_row_sum (N := N) u j]; ring

/-- 任意数乘 `a•u` 的 PR 矩阵收缩均为零，覆盖秩 1 中心化残差的任意标量系数。 -/
theorem Hpr_mulVec_smul_rankOneOuter_eq_zero {d N : ℕ} (r : ℝ)
    (u : Fin d → ℝ) (hN : 0 < N) (hu : u ≠ 0) (a : ℝ) :
    Hpr N r (rankOneOuter u) *ᵥ (a • u) = 0 := by
  rw [Matrix.mulVec_smul, Hpr_mulVec_rankOneOuter_eq_zero r u hN hu]
  simp

private theorem Hpr_transpose_of_symm {d : ℕ} {N r : ℝ}
    (W : Fin d → Fin d → ℝ) (hW : ∀ j k, W j k = W k j) :
    (Hpr N r W)ᵀ = Hpr N r W := by
  ext j k
  simp only [Matrix.transpose_apply, Hpr_apply]
  have hif : (if k = j then (1 : ℝ) else 0) =
      (if j = k then (1 : ℝ) else 0) := by
    by_cases hjk : j = k
    · subst k
      simp
    · simp [hjk, Ne.symm hjk]
  rw [hW k j, hif]

/-- 一般秩 1 外积的左行收缩 `uᵀH=0`。 -/
theorem Hpr_vecMul_rankOneOuter_eq_zero {d N : ℕ} (r : ℝ)
    (u : Fin d → ℝ) (hN : 0 < N) (hu : u ≠ 0) :
    u ᵥ* Hpr N r (rankOneOuter u) = 0 := by
  have hW : ∀ j k, rankOneOuter u j k = rankOneOuter u k j := by
    intro j k
    unfold rankOneOuter
    ring
  have hsymm := Hpr_transpose_of_symm (N := (N : ℝ)) (r := r)
    (rankOneOuter u) hW
  rw [show u ᵥ* Hpr N r (rankOneOuter u) =
      (Hpr N r (rankOneOuter u))ᵀ *ᵥ u by
    rw [← Matrix.vecMul_transpose]
    simp]
  rw [hsymm]
  exact Hpr_mulVec_rankOneOuter_eq_zero r u hN hu

/-- 任意标量秩 1 残差的左行 PR 梯度为零。 -/
theorem Hpr_vecMul_smul_rankOneOuter_eq_zero {d N : ℕ} (r : ℝ)
    (u : Fin d → ℝ) (hN : 0 < N) (hu : u ≠ 0) (a : ℝ) :
    (a • u) ᵥ* Hpr N r (rankOneOuter u) = 0 := by
  rw [Matrix.smul_vecMul, Hpr_vecMul_rankOneOuter_eq_zero r u hN hu]
  simp

/-- 满维均匀谱 `W=wI`。 -/
def isotropicW {d : ℕ} (w : ℝ) : Fin d → Fin d → ℝ :=
  fun j k => if j = k then w else 0

private theorem trW_isotropicW {d : ℕ} (w : ℝ) :
    trW (isotropicW (d := d) w) = (d : ℝ) * w := by
  simp [trW, isotropicW, Finset.sum_const]

private theorem frobW_isotropicW {d : ℕ} (w : ℝ) :
    frobW (isotropicW (d := d) w) = (d : ℝ) * w ^ 2 := by
  unfold frobW isotropicW
  have hrow : ∀ j : Fin d, ∑ k : Fin d, (if j = k then w else 0) ^ 2 = w ^ 2 := by
    intro j
    calc
      ∑ k, (if j = k then w else 0) ^ 2 =
          ∑ k, if j = k then w ^ 2 else 0 := by
        apply Finset.sum_congr rfl
        intro k _
        by_cases hjk : j = k <;> simp [hjk]
      _ = w ^ 2 := by
        rw [Finset.sum_ite_eq Finset.univ j (fun _ => w ^ 2)]
        simp
  calc
    ∑ j, ∑ k, (if j = k then w else 0) ^ 2 = ∑ j, w ^ 2 :=
      Finset.sum_congr rfl (fun j _ => hrow j)
    _ = (d : ℝ) * w ^ 2 := by simp [Finset.sum_const]

private theorem SdivT_isotropicW {d N : ℕ} (w : ℝ)
    (hd : 0 < d) (hN : 0 < N) (hw : w ≠ 0) :
    Sstat N (isotropicW (d := d) w) / Tstat N (isotropicW (d := d) w) =
      w / N := by
  have hd0 : (d : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hd)
  have hN0 : (N : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hN)
  rw [Sstat, Tstat, frobW_isotropicW, trW_isotropicW]
  field_simp [hd0, hN0, hw]

/-- 满维均匀非零谱的 PR 矩阵恒为零；不要求铰链处于活跃段。 -/
theorem Hpr_isotropicW_eq_zero {d N : ℕ} (r : ℝ) (w : ℝ)
    (hd : 0 < d) (hN : 0 < N) (hw : w ≠ 0) :
    Hpr N r (isotropicW (d := d) w) = 0 := by
  have hb := SdivT_isotropicW (N := N) w hd hN hw
  ext j k
  rw [Hpr_apply, hb]
  by_cases hjk : j = k
  · subst k
    simp [isotropicW]
  · simp [isotropicW, hjk]

private theorem trW_smul {d : ℕ} (w : ℝ) (P : Fin d → Fin d → ℝ) :
    trW (fun j k => w * P j k) = w * trW P := by
  unfold trW
  exact (Finset.mul_sum Finset.univ (fun j => P j j) w).symm

private theorem frobW_smul {d : ℕ} (w : ℝ) (P : Fin d → Fin d → ℝ) :
    frobW (fun j k => w * P j k) = w ^ 2 * frobW P := by
  unfold frobW
  simp_rw [mul_pow]
  simp only [Finset.mul_sum]

/-- 任意均匀缩放投影 `W=wP` 的迹线性公式。投影几何由调用方提供，
这里只需要 `frobW P=trW P`、`trW P≠0` 与 `P*ᵥu=u`。 -/
theorem Hpr_mulVec_uniformProjector_eq_zero {d N : ℕ} (r : ℝ)
    (P : Fin d → Fin d → ℝ) (w : ℝ) (u : Fin d → ℝ)
    (hN : 0 < N) (hw : w ≠ 0) (htrP : trW P ≠ 0)
    (hfrobP : frobW P = trW P) (hPu : P *ᵥ u = u) :
    Hpr N r (fun j k => w * P j k) *ᵥ u = 0 := by
  have hN0 : (N : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hN)
  have htrW := trW_smul w P
  have hfrobW := frobW_smul w P
  have hb : Sstat N (fun j k => w * P j k) /
      Tstat N (fun j k => w * P j k) = w / N := by
    rw [Sstat, Tstat, hfrobW, htrW, hfrobP]
    field_simp [hN0, hw, htrP]
  let a : ℝ := 4 * hstat N r (fun j k => w * P j k) /
    Tstat N (fun j k => w * P j k) ^ 2
  have hentry : ∀ j k, Hpr N r (fun j k => w * P j k) j k =
      a * ((w / (N : ℝ)) * P j k -
        (w / (N : ℝ)) * (if j = k then (1 : ℝ) else 0)) := by
    intro j k
    rw [Hpr_apply, hb]
    dsimp only [a]
    ring
  ext j
  simp only [Matrix.mulVec, dotProduct, Pi.zero_apply]
  calc
    ∑ k, Hpr N r (fun j k => w * P j k) j k * u k =
        a * (w / (N : ℝ)) * ((∑ k, P j k * u k) - u j) := by
      simp_rw [hentry]
      have hexpand : ∑ k, a * (w / (N : ℝ) * P j k -
            (w / (N : ℝ)) * (if j = k then (1 : ℝ) else 0)) * u k =
          ∑ k, (a * (w / (N : ℝ)) * P j k * u k -
            a * ((w / (N : ℝ)) * (if j = k then (1 : ℝ) else 0)) * u k) := by
        apply Finset.sum_congr rfl
        intro k _
        ring
      rw [hexpand, Finset.sum_sub_distrib]
      have hP : ∑ k, a * (w / (N : ℝ)) * P j k * u k =
          a * (w / (N : ℝ)) * ∑ k, P j k * u k := by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro k _
        ring
      have hI : ∑ k, a * ((w / (N : ℝ)) *
            (if j = k then (1 : ℝ) else 0)) * u k =
          a * (w / (N : ℝ)) * u j := by
        calc
          ∑ k, a * ((w / (N : ℝ)) *
              (if j = k then (1 : ℝ) else 0)) * u k =
              ∑ k, if j = k then a * (w / (N : ℝ)) * u k else 0 := by
            apply Finset.sum_congr rfl
            intro k _
            by_cases hjk : j = k <;> simp [hjk]
          _ = a * (w / (N : ℝ)) * u j := by
            rw [Finset.sum_ite_eq Finset.univ j
              (fun k => a * (w / (N : ℝ)) * u k)]
            simp
      rw [hP, hI]
      ring
    _ = 0 := by
      have hProw : ∑ k, P j k * u k = u j := congrFun hPu j
      rw [hProw]
      ring

/-- 对称幂等矩阵的 Frobenius 平方等于迹；这是正交投影的代数性质，
不需要先调用谱定理或选择特征基。 -/
theorem frobW_eq_trW_of_symm_idem {d : ℕ} (P : Matrix (Fin d) (Fin d) ℝ)
    (hsymm : ∀ j k, P j k = P k j) (hidem : P * P = P) :
    frobW P = trW P := by
  have htrace : trW (P * P) = ∑ j, ∑ k, P j k * P k j := by
    unfold trW
    apply Finset.sum_congr rfl
    intro j _
    exact Matrix.mul_apply (M := P) (N := P) (i := j) (k := j)
  calc
    frobW P = ∑ j, ∑ k, P j k * P k j := by
      unfold frobW
      apply Finset.sum_congr rfl
      intro j _
      apply Finset.sum_congr rfl
      intro k _
      rw [hsymm k j]
      ring
    _ = trW (P * P) := htrace.symm
    _ = trW P := by rw [hidem]

/-- 一般正交投影支撑上的均匀谱：`Pᵀ=P,P²=P,Pu=u,u≠0` 时 `H u=0`。
这里覆盖任意秩的支撑方向，但不声称 `H` 在正交补方向为零。 -/
theorem Hpr_mulVec_orthogonalProjection_eq_zero {d N : ℕ} (r : ℝ)
    (P : Matrix (Fin d) (Fin d) ℝ) (w : ℝ) (u : Fin d → ℝ)
    (hN : 0 < N) (hw : w ≠ 0) (hu : u ≠ 0)
    (hsymm : ∀ j k, P j k = P k j) (hidem : P * P = P)
    (hPu : P *ᵥ u = u) :
    Hpr N r (fun j k => w * P j k) *ᵥ u = 0 := by
  have hfrobP := frobW_eq_trW_of_symm_idem P hsymm hidem
  have hPne : P ≠ 0 := by
    intro hP0
    have hzero : P *ᵥ u = 0 := by rw [hP0]; exact Matrix.zero_mulVec u
    have hu0 : u = 0 := by rw [← hPu, hzero]
    exact hu hu0
  have hex : ∃ j k, P j k ≠ 0 := by
    by_contra hno
    apply hPne
    funext j k
    by_contra hjk
    exact hno ⟨j, k, hjk⟩
  obtain ⟨j, k, hjk⟩ := hex
  have hfrobpos : 0 < frobW P := by
    unfold frobW
    exact Finset.sum_pos' (fun i _ => Finset.sum_nonneg (fun k _ => sq_nonneg _))
      ⟨j, Finset.mem_univ j, by
        exact Finset.sum_pos' (fun i _ => sq_nonneg _)
          ⟨k, Finset.mem_univ k, sq_pos_of_ne_zero hjk⟩⟩
  have htrP : trW P ≠ 0 := by
    rw [← hfrobP]
    exact ne_of_gt hfrobpos
  exact Hpr_mulVec_uniformProjector_eq_zero r P w u hN hw htrP hfrobP hPu

/-- 正交投影均匀谱的左行 token 收缩 `uᵀH=0`。 -/
theorem Hpr_vecMul_orthogonalProjection_eq_zero {d N : ℕ} (r : ℝ)
    (P : Matrix (Fin d) (Fin d) ℝ) (w : ℝ) (u : Fin d → ℝ)
    (hN : 0 < N) (hw : w ≠ 0) (hu : u ≠ 0)
    (hsymm : ∀ j k, P j k = P k j) (hidem : P * P = P)
    (hPu : P *ᵥ u = u) :
    u ᵥ* Hpr N r (fun j k => w * P j k) = 0 := by
  have hW : ∀ j k, w * P j k = w * P k j := by
    intro j k
    rw [hsymm j k]
  have hHsymm := Hpr_transpose_of_symm (N := (N : ℝ)) (r := r)
    (fun j k => w * P j k) hW
  rw [show u ᵥ* Hpr N r (fun j k => w * P j k) =
      (Hpr N r (fun j k => w * P j k))ᵀ *ᵥ u by
    rw [← Matrix.vecMul_transpose]
    simp]
  rw [hHsymm]
  exact Hpr_mulVec_orthogonalProjection_eq_zero r P w u hN hw hu hsymm hidem hPu

/-- G11：在 `x>0` 的活跃内部坐标，未平方能量铰链的单坐标导数。
只在 `x` 的正邻域成立；`sqrt(x/N+eps)<τ` 排除了 τ 折点。 -/
theorem hasDerivAt_energyCoordinate {N eps tau : ℝ} {x : ℝ}
    (d : ℕ) (hd : 0 < d) (hN : 0 < N) (heps : 0 ≤ eps)
    (hx : 0 < x) (hactive : Real.sqrt (x / N + eps) < tau) :
    HasDerivAt
      (fun w : ℝ => max (tau - Real.sqrt (max (w / N) 0 + eps)) 0 / (d : ℝ))
      (-1 / (2 * (d : ℝ) * N * Real.sqrt (x / N + eps))) x := by
  have hNne : N ≠ 0 := ne_of_gt hN
  have hdreal : (0 : ℝ) < (d : ℝ) := by exact_mod_cast hd
  have harg : 0 < x / N + eps := by
    have hxn : 0 < x / N := div_pos hx hN
    linarith
  have hsqrtne : Real.sqrt (x / N + eps) ≠ 0 :=
    ne_of_gt (Real.sqrt_pos.mpr harg)
  have hcont : ContinuousAt (fun w : ℝ => Real.sqrt (max (w / N) 0 + eps)) x := by
    fun_prop
  have hevpos : ∀ᶠ w in 𝓝 x, 0 < w := by
    exact Ioi_mem_nhds hx
  have hxmax : max (x / N) 0 = x / N := max_eq_left (le_of_lt (div_pos hx hN))
  have hevactive : ∀ᶠ w in 𝓝 x,
      Real.sqrt (max (w / N) 0 + eps) < tau := by
    apply hcont.eventually_lt continuousAt_const
    simpa only [hxmax] using hactive
  have heq : (fun w : ℝ => max (tau - Real.sqrt (max (w / N) 0 + eps)) 0 / (d : ℝ))
      =ᶠ[𝓝 x] fun w => (tau - Real.sqrt (w / N + eps)) / (d : ℝ) := by
    filter_upwards [hevpos, hevactive] with w hw hwa
    have hmax : max (w / N) 0 = w / N := max_eq_left (le_of_lt (div_pos hw hN))
    simp only [hmax] at hwa ⊢
    rw [max_eq_left (by linarith)]
  have hlin : HasDerivAt (fun w : ℝ => w / N + eps) (1 / N) x := by
    have h := (hasDerivAt_id x).div_const N
    simpa using h.const_add eps
  have hsqrt : HasDerivAt (fun w : ℝ => Real.sqrt (w / N + eps))
      ((1 / N) / (2 * Real.sqrt (x / N + eps))) x :=
    hlin.sqrt (ne_of_gt harg)
  have hinner := hsqrt.const_sub tau
  have hdiv := hinner.div_const (d : ℝ)
  apply hdiv.congr_of_eventuallyEq heq |>.congr_deriv ?_
  field_simp [hNne, ne_of_gt hdreal, hsqrtne]

end

end GroupedSpectralShape
