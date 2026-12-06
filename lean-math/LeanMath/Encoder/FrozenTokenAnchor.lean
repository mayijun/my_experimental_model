import Mathlib

/-! # 逐 token 冻结锚回归：常数在线表示的直接位置梯度

对应 `math/dev.md` §2.2.16 C6。对有效位置集合 `s`，在线向量 `z_i` 与冻结
锚 `a_i`，定义平方误差均值（实现按有效 token 和 d 归一化）。这里只证明有限
实数/向量代数：损失非负、零集为逐位置相等、常数在线序列在非常数锚上的
表示梯度非零，以及编码器参数链式法则的限定条件。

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
    have hsum : ∑ i : Fin n, lossAt z a i = 0 := h
    have hi : ∀ i, lossAt z a i = 0 := by
      have hnonneg : ∀ i ∈ Finset.univ, 0 ≤ lossAt z a i := fun i _ =>
        Finset.sum_nonneg (fun j _ => sq_nonneg _)
      exact fun i => (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp hsum i (Finset.mem_univ i)
    intro i j
    have hj : ∀ j, (z i j - a i j) ^ 2 = 0 := by
      have hsumj : ∑ j : Fin d, (z i j - a i j) ^ 2 = 0 := hi i
      have h := (Finset.sum_eq_zero_iff_of_nonneg
        (fun j _ => sq_nonneg (z i j - a i j))).mp hsumj
      exact fun j => h j (Finset.mem_univ j)
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp (hj j))
  · intro h
    unfold loss lossAt
    apply Finset.sum_eq_zero
    intro i _
    apply Finset.sum_eq_zero
    intro j _
    rw [h i j]
    norm_num

/-- 单个坐标路径上的损失导数；`v` 是在线表示的切向量，锚为常数。 -/
theorem loss_hasDerivAt {n d : ℕ} (z a v : Fin n → Fin d → ℝ) (i : Fin n) :
    HasDerivAt (fun t : ℝ => lossAt (fun k j => z k j + t * v k j) a i)
      (2 * ∑ j : Fin d, (z i j - a i j) * v i j) 0 := by
  have h : ∀ j : Fin d, HasDerivAt
      (fun t : ℝ => (z i j + t * v i j - a i j) ^ 2)
      (2 * (z i j - a i j) * v i j) 0 := by
    intro j
    have hz : HasDerivAt (fun t : ℝ => z i j + v i j * t - a i j) (v i j) 0 := by
      simpa only [id_eq, zero_add] using
        ((hasDerivAt_id (0 : ℝ)).const_mul (v i j)).add_const (z i j - a i j)
    convert hz.pow 2 using 1 <;> ring
  convert HasDerivAt.sum (fun j _ => h j) using 1
  simp only [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  ring

/-- 常数在线序列 `z_i=c`、固定锚 `a_i`：只要位置 i 的锚与 c 不同，
沿 `v_i=a_i-c` 的负方向导数严格为负，因此不是表示梯度的一阶驻点。 -/
theorem constant_online_direction_has_neg_deriv {n d : ℕ}
    (c : Fin d → ℝ) (a : Fin n → Fin d → ℝ) (i : Fin n) (h : a i ≠ c) :
    deriv (fun t : ℝ => lossAt
      (fun k j => (if k = i then c j + t * (a i j - c j) else c j)) a i) 0 < 0 := by
  have hv : ∀ j, (if i = i then a i j - c j else 0) = a i j - c j := by
    intro j; simp
  have hne : ∃ j, a i j ≠ c j := by
    by_contra hno
    push Not at hno
    exact h (funext hno)
  rcases hne with ⟨j, hj⟩
  have hsum : 0 < ∑ k : Fin d, (a i k - c k) ^ 2 := by
    apply Finset.sum_pos' (fun k _ => sq_nonneg _)
    exact ⟨j, Finset.mem_univ j, sq_pos_of_ne_zero (sub_ne_zero.mpr hj)⟩
  have hd := loss_hasDerivAt (fun _ => c) a
    (fun k j => if k = i then a i j - c j else 0) i
  have hderiv : deriv (fun t : ℝ => lossAt
      (fun k j => (if k = i then c j + t * (a i j - c j) else c j)) a i) 0
      = -2 * ∑ j : Fin d, (a i j - c j) ^ 2 := by
    convert hd.deriv using 1
    rw [show (2 : ℝ) * ∑ j : Fin d, (c j - a i j) *
        (if i = i then a i j - c j else 0)
        = 2 * ∑ j : Fin d, (c j - a i j) * (a i j - c j) by
      congr 1
      apply Finset.sum_congr rfl
      intro j _
      simp]
    rw [show (2 : ℝ) * ∑ j : Fin d, (c j - a i j) * (a i j - c j)
        = -2 * ∑ j : Fin d, (a i j - c j) ^ 2 by
      rw [← Finset.mul_sum]; congr 1; apply Finset.sum_congr rfl; intro j _; ring]
  rw [hderiv]
  linarith

/-- 编码器参数链式法则的标量实例：若 `z(θ)` 有导数 `z'`，则平方损失的
参数导数为 `2(z-a)z'`。只有 `z≠a` 且 `z'≠0` 时才保证非零；一般神经网络
的向量-Jacobian 与跨位置/模态求和不在本定理内。 -/
theorem encoder_param_deriv_nonzero_of_residual_and_jacobian
    (z a θ z' : ℝ) (hz : z ≠ a) (hz' : z' ≠ 0) :
    deriv (fun θ : ℝ => (z + θ * z' - a) ^ 2) 0 ≠ 0 := by
  have hres : z - a ≠ 0 := sub_ne_zero.mpr hz
  have h : HasDerivAt (fun θ : ℝ => (z + θ * z' - a) ^ 2)
      (2 * (z - a) * z') 0 := by
    have hzpath : HasDerivAt (fun θ : ℝ => z + θ * z' - a) z' 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).const_mul z').add_const (z - a)
    convert hzpath.pow 2 using 1 <;> ring
  rw [h.deriv]
  exact mul_ne_zero (mul_ne_zero (by norm_num) hres) hz'

end

end FrozenTokenAnchor
