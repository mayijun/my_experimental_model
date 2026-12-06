import Mathlib

/-! # 逐 token 冻结锚回归：常数在线表示的直接位置梯度

对应 `math/dev.md` §2.2.16 C6。对在线向量 `z_i` 与冻结锚 `a_i`，定义平方
误差和。只证明有限实数/向量代数：非负、零集、二次导数、常数在线序列在
非常数锚上的负方向导数，以及编码器参数链式法则的限定条件。

不证明真实 anchor 非退化、输入特异性、语义正确、所有参数梯度非零、
共享编码器梯度不抵消、训练稳定、跨模态对齐或实验收益。
-/

namespace FrozenTokenAnchor

open Finset BigOperators

noncomputable section

def lossAt {n d : ℕ} (z a : Fin n → Fin d → ℝ) (i : Fin n) : ℝ :=
  ∑ j : Fin d, (z i j - a i j) ^ 2

def loss {n d : ℕ} (z a : Fin n → Fin d → ℝ) : ℝ :=
  ∑ i : Fin n, lossAt z a i

theorem loss_nonneg {n d : ℕ} (z a : Fin n → Fin d → ℝ) : 0 ≤ loss z a := by
  unfold loss lossAt
  exact Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => sq_nonneg _))

theorem loss_eq_zero_iff {n d : ℕ} (z a : Fin n → Fin d → ℝ) :
    loss z a = 0 ↔ ∀ i j, z i j = a i j := by
  constructor
  · intro h
    have hi : ∀ i, lossAt z a i = 0 := by
      have hnonneg : ∀ i ∈ Finset.univ, 0 ≤ lossAt z a i := fun i _ =>
        Finset.sum_nonneg (fun j _ => sq_nonneg _)
      exact fun i => (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp h i (Finset.mem_univ i)
    intro i j
    have hsumj : ∑ j : Fin d, (z i j - a i j) ^ 2 = 0 := hi i
    have hj := (Finset.sum_eq_zero_iff_of_nonneg
      (fun j _ => sq_nonneg (z i j - a i j))).mp hsumj j (Finset.mem_univ j)
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp hj)
  · intro h
    unfold loss lossAt
    apply Finset.sum_eq_zero
    intro i _
    apply Finset.sum_eq_zero
    intro j _
    rw [h i j]
    norm_num

theorem quadratic_hasDerivAt (z a v : ℝ) :
    HasDerivAt (fun t : ℝ => (z + v * t - a) ^ 2)
      (2 * (z - a) * v) 0 := by
  have h0 := ((hasDerivAt_id (0 : ℝ)).const_mul v).add_const (z - a)
  have h : HasDerivAt (fun t : ℝ => z + v * t - a) v 0 := by
    convert h0 using 1
    · funext t; simp only [id_eq]; ring
    · ring
  have hp := h.pow 2
  convert hp using 1
  simp only [mul_zero]
  ring

/-- 单个位置损失的坐标和导数；`v` 是在线表示的切向量，锚为常数。 -/
theorem lossAt_hasDerivAt {n d : ℕ} (z a v : Fin n → Fin d → ℝ) (i : Fin n) :
    HasDerivAt (fun t : ℝ => lossAt (fun k j => z k j + v k j * t) a i)
      (2 * ∑ j : Fin d, (z i j - a i j) * v i j) 0 := by
  have h := HasDerivAt.sum (u := Finset.univ)
    (fun j _ => quadratic_hasDerivAt (z i j) (a i j) (v i j))
  convert h using 1
  · funext t
    unfold lossAt
    simp only [Finset.sum_apply]
  · simp only [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    ring

/-- 常数在线序列 `z_i=c`、固定锚 `a_i`：只要位置 i 的锚与 c 不同，
沿仅作用于该位置的 `v_i=a_i-c` 的方向导数严格为负。 -/
theorem constant_online_direction_has_neg_deriv {n d : ℕ}
    (c : Fin d → ℝ) (a : Fin n → Fin d → ℝ) (i : Fin n) (h : a i ≠ c) :
    deriv (fun t : ℝ => lossAt
      (fun k j => c j + (if k = i then a i j - c j else 0) * t) a i) 0 < 0 := by
  let v : Fin n → Fin d → ℝ := fun k j => if k = i then a i j - c j else 0
  have hd := lossAt_hasDerivAt (fun _ => c) a v i
  have hne : ∃ j, a i j ≠ c j := by
    by_contra hno
    push Not at hno
    exact h (funext hno)
  rcases hne with ⟨j, hj⟩
  have hsum : 0 < ∑ k : Fin d, (a i k - c k) ^ 2 := by
    apply Finset.sum_pos' (fun k _ => sq_nonneg _)
    exact ⟨j, Finset.mem_univ j, sq_pos_of_ne_zero (sub_ne_zero.mpr hj)⟩
  have hderiv : deriv (fun t : ℝ => lossAt
      (fun k j => c j + (if k = i then a i j - c j else 0) * t) a i) 0
      = -2 * ∑ j : Fin d, (a i j - c j) ^ 2 := by
    rw [hd.deriv]
    have hv : ∀ j, (c j - a i j) * v i j = -(a i j - c j) ^ 2 := by
      intro j
      simp [v]
      ring
    calc
      2 * ∑ j : Fin d, (c j - a i j) * v i j
          = 2 * ∑ j : Fin d, (-(a i j - c j) ^ 2) := by
            congr 1
            exact Finset.sum_congr rfl (fun j _ => hv j)
      _ = -2 * ∑ j : Fin d, (a i j - c j) ^ 2 := by
            rw [Finset.sum_neg_distrib]
            ring
  rw [hderiv]
  linarith

/-- 编码器参数链式法则的标量实例：只有残差 `z-a≠0` 与局部 Jacobian `z'≠0`
同时成立，才保证该参数导数非零。一般向量-Jacobian 和跨位置/模态求和不在内。 -/
theorem encoder_param_deriv_nonzero_of_residual_and_jacobian
    (z a _θ z' : ℝ) (hz : z ≠ a) (hz' : z' ≠ 0) :
    deriv (fun θ : ℝ => (z + θ * z' - a) ^ 2) 0 ≠ 0 := by
  have hres : z - a ≠ 0 := sub_ne_zero.mpr hz
  have h := (quadratic_hasDerivAt z a z').deriv
  have hcomm : (fun θ : ℝ => (z + θ * z' - a) ^ 2)
      = (fun θ => (z + z' * θ - a) ^ 2) := by
    funext θ; ring
  rw [hcomm, h]
  exact mul_ne_zero (mul_ne_zero (by norm_num) hres) hz'

end

end FrozenTokenAnchor
