import Mathlib

/-! # 方向原型记忆：历史键直接进入表示梯度

对应 `math/dev.md` §2.2.14.26 第 8 小节。只证明固定历史键、固定目标的有限维
二次相似度损失及其一阶方向导数。历史键视为 stop-gradient 常数，路由器/权重
不参与求导；不证明编码器参数梯度非零、满秩更新、语义正确或避免陈旧。
-/

namespace DirectionPrototypeMemory

open BigOperators

noncomputable section

/-- 显式实内积，避免矩阵/内积类型实例歧义。 -/
def dot {d : ℕ} (a x : Fin d → ℝ) : ℝ := ∑ p, a p * x p

theorem dot_comm {d : ℕ} (a x : Fin d → ℝ) : dot a x = dot x a := by
  unfold dot
  apply Finset.sum_congr rfl
  intro p _
  ring

/-- 沿 `x+t•v` 的内积是仿射函数。 -/
theorem dot_path {d : ℕ} (a x v : Fin d → ℝ) (t : ℝ) :
    dot a (x + t • v) = dot a x + t * dot a v := by
  unfold dot
  calc
    ∑ p, a p * (x + t • v) p
        = ∑ p, (a p * x p + t * (a p * v p)) := by
      apply Finset.sum_congr rfl
      intro p _
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      ring
    _ = ∑ p, a p * x p + t * ∑ p, a p * v p := by
      rw [Finset.sum_add_distrib, Finset.mul_sum]

/-- 单个历史键的平方误差。 -/
def keyedLoss {d : ℕ} (a : Fin d → ℝ) (c : ℝ) (x : Fin d → ℝ) : ℝ :=
  (dot a x - c) ^ 2

theorem keyedLoss_path_hasDerivAt {d : ℕ}
    (a : Fin d → ℝ) (c : ℝ) (x v : Fin d → ℝ) :
    HasDerivAt (fun t => keyedLoss a c (x + t • v))
      (2 * (dot a x - c) * dot a v) (0 : ℝ) := by
  have hdot : HasDerivAt (fun t : ℝ => dot a (x + t • v)) (dot a v) 0 := by
    have hfun : (fun t : ℝ => dot a (x + t • v))
        = fun t => dot a x + t * dot a v := funext (dot_path a x v)
    rw [hfun]
    have hc : HasDerivAt (fun _t : ℝ => dot a x) 0 (0 : ℝ) :=
      hasDerivAt_const (0 : ℝ) (dot a x)
    have hl : HasDerivAt (fun t : ℝ => t * dot a v) (dot a v) (0 : ℝ) := by
      convert (hasDerivAt_id (𝕜 := ℝ) (0 : ℝ)).mul_const (dot a v) using 1
      · funext t
        rfl
      · norm_num
    convert hc.add hl using 1
    · norm_num
  have hsub := hdot.sub (hasDerivAt_const (0 : ℝ) c)
  have hpow := hsub.pow 2
  have hfun : (fun t : ℝ => keyedLoss a c (x + t • v))
      = fun t => (dot a (x + t • v) - c) ^ 2 := rfl
  rw [hfun]
  convert hpow using 1
  simp only [Pi.sub_apply]
  norm_num

theorem keyedLoss_path_deriv {d : ℕ}
    (a : Fin d → ℝ) (c : ℝ) (x v : Fin d → ℝ) :
    deriv (fun t : ℝ => keyedLoss a c (x + t • v)) (0 : ℝ)
      = 2 * (dot a x - c) * dot a v :=
  (keyedLoss_path_hasDerivAt a c x v).deriv

/-- 残差为零时，表示方向导数为零。 -/
theorem keyedLoss_zero_deriv_of_residual_zero {d : ℕ}
    (a : Fin d → ℝ) (c : ℝ) (x v : Fin d → ℝ) (h : dot a x = c) :
    deriv (fun t : ℝ => keyedLoss a c (x + t • v)) (0 : ℝ) = 0 := by
  rw [keyedLoss_path_deriv, h]
  ring

/-- 历史键为零时，损失恒为常数 `c²`，方向导数为零。 -/
theorem keyedLoss_zero_deriv_of_key_zero {d : ℕ}
    (c : ℝ) (x v : Fin d → ℝ) :
    deriv (fun t : ℝ => keyedLoss 0 c (x + t • v)) (0 : ℝ) = 0 := by
  have ha : dot (0 : Fin d → ℝ) x = 0 := by simp [dot]
  rw [keyedLoss_path_deriv]
  simp [dot]

/-- `n=1`、`x=0` 时也可具有非零表示方向导数；这里 `a=v=1,c=1`。 -/
theorem singleton_zero_input_nonzero_deriv :
    deriv (fun t : ℝ => keyedLoss (fun _ : Fin 1 => 1) 1
      ((fun _ => 0) + t • (fun _ => 1))) (0 : ℝ) = -2 := by
  rw [keyedLoss_path_deriv]
  norm_num [dot]

/-- 多键、固定非负权重的总损失是各键方向导数之和。 -/
theorem weightedSum_path_hasDerivAt {K d : ℕ}
    (a : Fin K → Fin d → ℝ) (c ω : Fin K → ℝ) (x v : Fin d → ℝ) :
    HasDerivAt
      (fun t => ∑ j : Fin K, ω j * keyedLoss (a j) (c j) (x + t • v))
      (∑ j : Fin K, ω j * (2 * (dot (a j) x - c j) * dot (a j) v)) (0 : ℝ) := by
  convert HasDerivAt.sum (u := Finset.univ) (fun j _ =>
    (keyedLoss_path_hasDerivAt (a j) (c j) x v).const_mul (ω j)) using 1
  · funext t
    simp

/-- 所有键残差为零时，多键总方向导数为零。 -/
theorem weightedSum_zero_deriv_of_all_residual_zero {K d : ℕ}
    (a : Fin K → Fin d → ℝ) (c ω : Fin K → ℝ) (x v : Fin d → ℝ)
    (h : ∀ j, dot (a j) x = c j) :
    deriv
      (fun t : ℝ => ∑ j : Fin K, ω j * keyedLoss (a j) (c j) (x + t • v)) (0 : ℝ) = 0 := by
  have hd := (weightedSum_path_hasDerivAt a c ω x v).deriv
  rw [hd]
  apply Finset.sum_eq_zero
  intro j _
  rw [h j]
  ring

end

end DirectionPrototypeMemory
