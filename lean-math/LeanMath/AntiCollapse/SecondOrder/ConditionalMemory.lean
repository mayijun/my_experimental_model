import Mathlib
import LeanMath.AntiCollapse.SecondOrder.SampleQueueReg

/-! # 条件样本记忆的有限核心命题

对应条件记忆设计（fresh / hard / stats 三层）的有限边界，不是训练收益证明：

1. 假负例：当“负 key”与正 key 完全相同时，InfoNCE 正样本概率为 `1/2`，
   损失为 `log 2`，而不是零。
2. 优先级采样：按 `1/p` 加权可以纠正有限加权平均的选择偏差；这不证明
   实际优化器更新或语义对齐收益。
3. 统计污染：hard 子集的方差可以为零，而完整数据方差为正；因此 hard bank
   不能替代 uniform stats ring 做反塌缩统计。
-/


namespace ConditionalMemory

open Finset BigOperators
open SampleQueueReg

noncomputable section

/-- 正 key 与一个完全相同的假负 key 的 InfoNCE 损失。 -/
def dupLoss (s : ℝ) : ℝ :=
  -Real.log (Real.exp s / (Real.exp s + Real.exp s))

/-- 假负例使损失至少为 `log 2`；这里给出等号。 -/
theorem dupLoss_eq_log_two (s : ℝ) : dupLoss s = Real.log 2 := by
  unfold dupLoss
  have h : Real.exp s ≠ 0 := Real.exp_ne_zero s
  have hsum : Real.exp s + Real.exp s = 2 * Real.exp s := by ring
  rw [hsum]
  have hhalf : Real.exp s / (2 * Real.exp s) = (1 : ℝ) / 2 := by
    field_simp [h]
  rw [hhalf]
  rw [show (1 : ℝ) / 2 = (2 : ℝ)⁻¹ by norm_num, Real.log_inv]
  ring

/-- 有限逆概率加权和。 -/
def weightedSum {n : ℕ} (p x : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, p i * ((1 / p i) * x i)

/-- 非零概率下，逆概率加权恢复未加权和；这是优先级采样纠偏的有限代数版。 -/
theorem weightedSum_eq_sum {n : ℕ} (p x : Fin n → ℝ)
    (hp : ∀ i : Fin n, p i ≠ 0) :
    weightedSum p x = ∑ i : Fin n, x i := by
  unfold weightedSum
  apply Finset.sum_congr rfl
  intro i _
  field_simp [hp i]

/-- 二维完整数据的第二坐标：`[0,0,1,-1]`。 -/
def fullSecond : Fin 4 → ℝ :=
  fun i => if i = 0 then 0 else if i = 1 then 0 else if i = 2 then 1 else -1

/-- hard 子集的第二坐标：只保留 `[0,0]`。 -/
def hardSecond : Fin 2 → ℝ := fun _ => 0

/-- 完整数据第二坐标方差为正。 -/
theorem fullSecond_var_pos : 0 < var fullSecond := by
  unfold var fullSecond
  simp [centered, mean, Fin.sum_univ_four]

/-- hard 子集第二坐标方差为零。 -/
theorem hardSecond_var_zero : var hardSecond = 0 := by
  unfold hardSecond
  exact var_const_zero (by norm_num) 0

/-- hard bank 的方差为零，而完整数据方差为正：hard 统计不能替代 uniform ring。 -/
theorem hard_var_zero_full_var_pos :
    var hardSecond = 0 ∧ 0 < var fullSecond :=
  ⟨hardSecond_var_zero, fullSecond_var_pos⟩

end

namespace SourceMargin

noncomputable section

/-- 数值 softplus `log(1 + exp x)`；与 PyTorch `F.softplus` 的有限值一致。 -/
def softplus (x : ℝ) : ℝ := Real.log (1 + Real.exp x)

/-- softplus 严格正；因此 source margin 在有限 logit 下没有零损失平凡解。 -/
theorem softplus_pos (x : ℝ) : 0 < softplus x := by
  unfold softplus
  apply Real.log_pos
  have h : 0 < Real.exp x := Real.exp_pos x
  linarith

/-- softplus 单调不减。 -/
theorem softplus_mono : Monotone softplus := by
  intro x y hxy
  unfold softplus
  apply Real.log_le_log
  · positivity
  · have h : Real.exp x ≤ Real.exp y := Real.exp_le_exp.mpr hxy
    linarith

/-- 在有限负样本集合中，取最大（最难）负样本的 margin 损失不小于任取一个负样本。 -/
theorem hardest_negative_loss_ge {n : ℕ} (m sPos : ℝ) (sNeg : Fin n → ℝ)
    (i j : Fin n) (hmax : sNeg j ≤ sNeg i) :
    softplus (m + sNeg j - sPos) ≤ softplus (m + sNeg i - sPos) := by
  apply softplus_mono
  linarith

end

end SourceMargin

/-! 对称 image→text token 路由的有限核心命题。

现有 3d 用文本 query 选历史图像源并做文本 CE；对称方向用图像 query 选历史
文本源并做连续图像重建 MSE。这里只验证：
1. 共同平移不变：只有 own/other 的差进入损失，图像整体难度抵消；
2. 严格单调：降低 own MSE 或提高反事实 MSE 都会降低损失；
3. 等号点仍为 `log 2`，有限输入下没有零损失平凡解；
4. 源盲退化：两个源给出相同预测时，反事实差恰为零，损失退化为常数。
不证明训练收益、源敏感性或语义负例正确性。
-/
namespace SymmetricTokenRouting

open Finset BigOperators
open SourceMargin

noncomputable section

/-- 有限图像重建的均方误差；`n` 为像素/位置数。 -/
def mse {n : ℕ} (pred target : Fin n → ℝ) : ℝ :=
  (∑ i : Fin n, (pred i - target i) ^ 2) / (n : ℝ)

/-- MSE 非负。 -/
theorem mse_nonneg {n : ℕ} (pred target : Fin n → ℝ) : 0 ≤ mse pred target := by
  unfold mse
  apply div_nonneg
  · exact Finset.sum_nonneg (fun i _ => sq_nonneg (pred i - target i))
  · exact Nat.cast_nonneg n

/-- 非空位置上 MSE 为零当且仅当预测与目标逐元素相等。 -/
theorem mse_eq_zero_iff {n : ℕ} (hn : 0 < n) (pred target : Fin n → ℝ) :
    mse pred target = 0 ↔ pred = target := by
  constructor
  · intro h
    have hn' : (n : ℝ) ≠ 0 := ne_of_gt (by exact_mod_cast hn)
    have hsum : ∑ i : Fin n, (pred i - target i) ^ 2 = 0 := by
      unfold mse at h
      exact (div_eq_zero_iff.mp h).resolve_right hn'
    funext i
    have hterm : (pred i - target i) ^ 2 = 0 := by
      have hnonneg : 0 ≤ (pred i - target i) ^ 2 := sq_nonneg _
      have hle : (pred i - target i) ^ 2 ≤
          ∑ j : Fin n, (pred j - target j) ^ 2 :=
        Finset.single_le_sum
          (fun j _ => sq_nonneg (pred j - target j)) (Finset.mem_univ i)
      nlinarith
    have hzero : pred i - target i = 0 := by
      nlinarith [sq_nonneg (pred i - target i)]
    linarith
  · intro h
    rw [h]
    simp [mse]

/-- 反事实损失对 own/other 的共同平移不变：图像整体难度抵消。 -/
theorem common_shift (m own other c : ℝ) :
    softplus (m + (own + c) - (other + c)) = softplus (m + own - other) := by
  have h : m + (own + c) - (other + c) = m + own - other := by ring
  rw [h]

/-- softplus 严格单调。 -/
theorem softplus_strictMono : StrictMono softplus := by
  intro x y hxy
  unfold softplus
  apply Real.log_lt_log
  · positivity
  · have h : Real.exp x < Real.exp y := Real.exp_lt_exp.mpr hxy
    linarith

/-- 固定反事实 MSE 时，own MSE 越小损失越小。 -/
theorem strict_mono_own (m own own' other : ℝ) (h : own < own') :
    softplus (m + own - other) < softplus (m + own' - other) := by
  apply softplus_strictMono
  linarith

/-- 固定 own MSE 时，反事实 MSE 越大损失越小。 -/
theorem strict_antitone_other (m own other other' : ℝ) (h : other < other') :
    softplus (m + own - other') < softplus (m + own - other) := by
  apply softplus_strictMono
  linarith

/-- 等号点 `own + m = other` 的损失为 `log 2`，不是零。 -/
theorem loss_at_equality (m other : ℝ) :
    softplus (m + (other - m) - other) = Real.log 2 := by
  have h : m + (other - m) - other = 0 := by ring
  rw [h]
  unfold softplus
  norm_num

/-- 有限输入下反事实损失严格正：不存在零损失平凡解。 -/
theorem counterfactual_loss_pos (m own other : ℝ) :
    0 < softplus (m + own - other) := softplus_pos _

/-- 源盲退化：正/反事实源给出相同预测时，反事实差为零，损失只剩常数。 -/
theorem source_blind_loss_eq {n : ℕ} (m : ℝ) (target : Fin n → ℝ)
    (f : Bool → Fin n → ℝ) (h : f true = f false) :
    softplus (m + mse (f true) target - mse (f false) target) = softplus m := by
  rw [h]
  have harg : m + mse (f false) target - mse (f false) target = m := by ring
  rw [harg]

end

end SymmetricTokenRouting

end ConditionalMemory
