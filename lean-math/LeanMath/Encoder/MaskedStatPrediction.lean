import LeanMath.Encoder.MaskedJepaLoss

/-!
# C80：低维二阶统计的掩码预测

统计坐标集合 `κ` 是有限的（实现中为 rank r 的上三角协方差坐标）。
`target k=true` 表示该坐标进入预测 MSE；`hidden k=true` 表示该坐标在
predictor 的 context 输入中被置零。两个掩码不必相同。

这里只证明有限坐标代数：选中坐标 MSE 非负、零集、空集、非目标坐标无关，
以及输入擦除语义。不证明真实协方差计算、半正交投影、eigh 稳定性、
编码器/Jacobian、预测器可达、B=1 可估计性、DDP、优化、反塌缩或语义配对。
-/

namespace MaskedStatPrediction

open MaskedJepaLoss

variable {κ : Type*} [Fintype κ] [DecidableEq κ]

/-- 单个统计坐标的平方误差。 -/
def statSqErr (pred target : κ → ℝ) (k : κ) : ℝ :=
  (pred k - target k) ^ 2

/-- 只在 `target k=true` 的坐标上求均值；空目标由 maskedMean 归零。 -/
noncomputable def maskedStatMSE (target : κ → Bool) (pred goal : κ → ℝ) : ℝ :=
  maskedMean (fun _ => true) target (statSqErr pred goal)

theorem maskedStatMSE_nonneg (target : κ → Bool) (pred goal : κ → ℝ) :
    0 ≤ maskedStatMSE target pred goal := by
  unfold maskedStatMSE maskedMean
  split_ifs with hc
  · exact le_rfl
  · apply div_nonneg
    · exact Finset.sum_nonneg fun k _ => sq_nonneg _
    · exact Nat.cast_nonneg _

theorem maskedStatMSE_empty_zero (target : κ → Bool) (pred goal : κ → ℝ)
    (h : ∀ k, ¬ target k) : maskedStatMSE target pred goal = 0 := by
  apply maskedMean_zero_of_count_zero
  apply Finset.card_eq_zero.mpr
  apply Finset.eq_empty_of_forall_notMem
  intro k hk
  have hk' := (mem_active (fun _ => true) target k).mp hk
  exact h k hk'.2

theorem maskedStatMSE_zero_iff (target : κ → Bool) (pred goal : κ → ℝ) :
    maskedStatMSE target pred goal = 0 ↔
      ∀ k, target k → pred k = goal k := by
  constructor
  · intro h k hk
    have hpos : 0 < targetCount (fun _ : κ => true) target :=
      targetCount_pos_of_exists (fun _ => true) target ⟨k, rfl, hk⟩
    have hne : (targetCount (fun _ : κ => true) target : ℝ) ≠ 0 := by
      exact_mod_cast (Nat.ne_of_gt hpos)
    unfold maskedStatMSE maskedMean at h
    rw [if_neg (Nat.ne_of_gt hpos)] at h
    have hsum : targetSum (fun _ : κ => true) target (statSqErr pred goal) = 0 :=
      (div_eq_zero_iff.mp h).resolve_right hne
    have hnonneg : ∀ j ∈ Finset.univ.filter (fun j => active (fun _ => true) target j),
        0 ≤ statSqErr pred goal j := fun j _ => sq_nonneg _
    have hkactive : k ∈ Finset.univ.filter (fun j => active (fun _ => true) target j) := by
      exact (mem_active (fun _ => true) target k).mpr ⟨rfl, hk⟩
    have hkzero := (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp
      hsum k hkactive
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp hkzero)
  · intro h
    have hsum : targetSum (fun _ : κ => true) target (statSqErr pred goal) = 0 := by
      unfold targetSum
      apply Finset.sum_eq_zero
      intro k hk
      have hkt : target k := (mem_active (fun _ => true) target k).mp hk |>.2
      unfold statSqErr
      rw [h k hkt, sub_self]
      simp
    unfold maskedStatMSE maskedMean
    by_cases hc : targetCount (fun _ : κ => true) target = 0
    · rw [if_pos hc]
    · rw [if_neg hc, hsum, zero_div]

theorem maskedStatMSE_congr_on_target (target : κ → Bool)
    (predX predY goalX goalY : κ → ℝ)
    (h : ∀ k, target k → predX k = predY k ∧ goalX k = goalY k) :
    maskedStatMSE target predX goalX = maskedStatMSE target predY goalY := by
  apply maskedMean_congr_on_active
  intro k _ hk
  unfold statSqErr
  rcases h k hk with ⟨hp, hg⟩
  rw [hp, hg]

/-- predictor 输入的显式擦除：hidden=true 的坐标变成零。 -/
def erasedStat (hidden : κ → Bool) (x : κ → ℝ) : κ → ℝ :=
  fun k => if hidden k then 0 else x k

theorem erasedStat_hidden_zero (hidden : κ → Bool) (x : κ → ℝ)
    (k : κ) (hk : hidden k) : erasedStat hidden x k = 0 := by
  simp [erasedStat, hk]

theorem erasedStat_congr_visible (hidden : κ → Bool) (x y : κ → ℝ)
    (h : ∀ k, ¬ hidden k → x k = y k) :
    erasedStat hidden x = erasedStat hidden y := by
  funext k
  by_cases hk : hidden k
  · simp [erasedStat, hk]
  · simp [erasedStat, hk, h k hk]

/-- 被隐藏坐标的输入值不影响擦除后的 predictor 摘要；这不是说编码器
上下文不含任何目标信息，也不是完整计算图无泄漏证明。 -/
theorem erasedStat_independent_of_hidden_values (hidden : κ → Bool)
    (x y : κ → ℝ) (h : ∀ k, ¬ hidden k → x k = y k) :
    erasedStat hidden x = erasedStat hidden y :=
  erasedStat_congr_visible hidden x y h

end MaskedStatPrediction
