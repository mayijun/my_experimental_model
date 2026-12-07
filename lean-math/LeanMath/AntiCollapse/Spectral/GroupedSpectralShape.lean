import Mathlib
import LeanMath.AntiCollapse.Spectral.MinimumParticipationRatio

/-! # 分组残差谱形：固定目标、方向导数与有限边界

对应 `math/dev.md` §2.2.11.9（G6–G11）。只处理有限实数矩阵
`W D : Fin d → Fin d → ℝ` 上的标量统计量及其沿 `W+tD` 的方向导数，
以及固定目标容量的自然数算术和显式有限 witness。

不证明完整 Fréchet 矩阵分析、PSD 到特征值转换、一般秩定理或一般
秩 1 外积定理、PyTorch autograd、真实 token/编码器参数的完整梯度、
Chan 历史合并、DDP、checkpoint、收敛或训练收益。下面的 token 结论
仅是显式三维 witness 的直接代数收缩。容量通过不等于实际 PR 可达；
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
