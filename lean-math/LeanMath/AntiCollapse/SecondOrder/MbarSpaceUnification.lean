import Mathlib
import LeanMath.AntiCollapse.SecondOrder.CumulativeMemory
import LeanMath.AntiCollapse.SecondOrder.AntiCollapseRedundancy

/-! # M̄ 多空间统一与位置中心化：候选架构的代数边界

对应 `math/dev.md` §2.2.14.17–.18。本文件只验证有限样本、纯实数代数，不证明
训练收敛、编码器参数梯度非零或任何 A/B 收益。

两组结论：

1. **统一损失核**：对总体协方差 `S`，gauss 谱势的 Frobenius 形式恰为对角 gauss
   与非对角 cov 之和。因此它不是 var/escape 的等价替代；后者的单边零集严格更大，
   已有 `var_not_imply_gauss_witness` 给出反例。
2. **位置中心化 token M̄**：全局未缩放 Gram 可拆成位置内 Gram 与位置均值之间的
   组间项。严格 `B=1` 时每个位置只有一个样本，位置内 Gram 对任意输入恒为零；
   这正是其小 batch 边界，不能把 token 总数 `B*L` 误当成位置内有效样本数。
-/

namespace MbarSpaceUnification

open BigOperators Finset

/-! ## 1. gauss 谱 = 对角 gauss + 总体口径非对角 cov（逐点恒等式） -/

/-- 对角 gauss：`(1/d) Σ_j (S_jj - 1)^2`。 -/
noncomputable def diagGauss {d : ℕ} (S : Fin d → Fin d → ℝ) : ℝ :=
  (∑ j : Fin d, (S j j - 1) ^ 2) / (d : ℝ)

/-- 总体口径非对角 cov：`(1/d) Σ_{i≠j} S_ij^2`。 -/
noncomputable def offDiagCov {d : ℕ} (S : Fin d → Fin d → ℝ) : ℝ :=
  (∑ i : Fin d, ∑ j : Fin d, if i ≠ j then (S i j) ^ 2 else 0) / (d : ℝ)

/-- gauss 谱的 Frobenius 形式：`(1/d) ‖S-I‖_F²`。 -/
noncomputable def gaussFrobenius {d : ℕ} (S : Fin d → Fin d → ℝ) : ℝ :=
  (∑ i : Fin d, ∑ j : Fin d, (S i j - (if i = j then (1 : ℝ) else 0)) ^ 2)
    / (d : ℝ)

/-- **U1（精确函数分解）**：`gaussFrobenius S = diagGauss S + offDiagCov S`。

这里不要求 `S` 对称或可对角化，因为直接证明 Frobenius 和的逐元素拆分；若把
`S` 换成 `C/n`，右边就是总体口径的 gauss + cov。它不是训练动力学等价定理。 -/
theorem gaussFrobenius_eq_diagGauss_add_offDiagCov {d : ℕ} (S : Fin d → Fin d → ℝ)
    (_hd : d ≠ 0) :
    gaussFrobenius S = diagGauss S + offDiagCov S := by
  have hpoint : ∀ i j : Fin d,
      (S i j - (if i = j then (1 : ℝ) else 0)) ^ 2 =
        (if i = j then (S i i - 1) ^ 2 else 0)
          + (if i ≠ j then (S i j) ^ 2 else 0) := by
    intro i j
    by_cases hij : i = j
    · subst j
      simp
    · simp [hij]
  have hdiag : ∑ i : Fin d, ∑ j : Fin d,
      (if i = j then (S i i - 1) ^ 2 else 0)
      = ∑ i : Fin d, (S i i - 1) ^ 2 := by
    apply Finset.sum_congr rfl
    intro i _
    rw [Finset.sum_eq_single i]
    · simp
    · intro j _ hji
      have hij : i ≠ j := Ne.symm hji
      simp [hij]
    · intro hi
      exact (hi (Finset.mem_univ i)).elim
  have hsum : ∑ i : Fin d, ∑ j : Fin d,
      (S i j - (if i = j then (1 : ℝ) else 0)) ^ 2
      = (∑ i : Fin d, (S i i - 1) ^ 2)
        + ∑ i : Fin d, ∑ j : Fin d, (if i ≠ j then (S i j) ^ 2 else 0) := by
    calc
      _ = ∑ i : Fin d, ∑ j : Fin d,
          ((if i = j then (S i i - 1) ^ 2 else 0)
            + (if i ≠ j then (S i j) ^ 2 else 0)) := by
        apply Finset.sum_congr rfl
        intro i _
        apply Finset.sum_congr rfl
        intro j _
        exact hpoint i j
      _ = ∑ i : Fin d, ∑ j : Fin d, (if i = j then (S i i - 1) ^ 2 else 0)
          + ∑ i : Fin d, ∑ j : Fin d, (if i ≠ j then (S i j) ^ 2 else 0) := by
        simp only [Finset.sum_add_distrib]
      _ = _ := by rw [hdiag]
  unfold gaussFrobenius diagGauss offDiagCov
  rw [hsum, add_div]

/-- **U2（单边 var 不被 gauss 逐项等价替代；引用已有反例）**：存在有限 batch，
var 损失为 0 而 gauss 损失非零。故“统一五空间”若包含删除 var/escape，只能是
目标集与优化动力学的改变，不能称为同一个损失。 -/
theorem var_not_equivalent_to_gauss :
    ∃ (X : Fin 2 → Fin 1 → ℝ),
      AntiCollapseRedundancy.varianceLoss X = 0 ∧
        AntiCollapseRedundancy.gaussLoss X ≠ 0 :=
  ⟨AntiCollapseRedundancy.witnessVarNotGauss,
    AntiCollapseRedundancy.var_not_imply_gauss_witness⟩

/-! ## 2. 位置中心化 Gram = 位置内 Gram + 位置均值组间项 -/

variable {b l d : ℕ}

/-- 第 `l` 个位置的跨样本均值：`μ_l = (1/b) Σ_i z_{i,l}`。 -/
noncomputable def positionMean (z : Fin b → Fin l → Fin d → ℝ)
    (l0 : Fin l) (p : Fin d) : ℝ :=
  (∑ i : Fin b, z i l0 p) / (b : ℝ)

/-- 位置内未缩放 Gram：先在每个位置上跨样本中心化，再对位置求和。 -/
noncomputable def withinPositionGram (z : Fin b → Fin l → Fin d → ℝ)
    (p q : Fin d) : ℝ :=
  ∑ l0 : Fin l, ∑ i : Fin b,
    (z i l0 p - positionMean z l0 p) * (z i l0 q - positionMean z l0 q)

/-- 所有 `(i,l)` 展平后的全局均值。 -/
noncomputable def globalTokenMean (z : Fin b → Fin l → Fin d → ℝ) (p : Fin d) : ℝ :=
  (∑ i : Fin b, ∑ l0 : Fin l, z i l0 p) / ((b * l : ℕ) : ℝ)

/-- 全局展平 token 的未缩放 Gram。 -/
noncomputable def globalTokenGram (z : Fin b → Fin l → Fin d → ℝ)
    (p q : Fin d) : ℝ :=
  ∑ l0 : Fin l, ∑ i : Fin b,
    (z i l0 p - globalTokenMean z p) * (z i l0 q - globalTokenMean z q)

/-- 各位置均值相对全局 token 均值的组间 Gram，权重为每位置样本数 `b`。 -/
noncomputable def positionBetweenGram (z : Fin b → Fin l → Fin d → ℝ)
    (p q : Fin d) : ℝ :=
  (b : ℝ) * ∑ l0 : Fin l,
    (positionMean z l0 p - globalTokenMean z p)
      * (positionMean z l0 q - globalTokenMean z q)

/-- 每个位置的跨样本中心化残差和为零。 -/
theorem position_residual_sum_zero (z : Fin b → Fin l → Fin d → ℝ)
    (hb : 0 < b) (l0 : Fin l) (p : Fin d) :
    ∑ i : Fin b, (z i l0 p - positionMean z l0 p) = 0 := by
  haveI : Nonempty (Fin b) := Fin.pos_iff_nonempty.mp hb
  have hne : (Finset.univ : Finset (Fin b)).Nonempty := Finset.univ_nonempty
  have h := AcBufferH.residual_sum_zero (Finset.univ : Finset (Fin b))
    (fun i => z i l0 p) hne
  simpa [positionMean, AcBufferH.meanOn] using h

/-- **P1（位置方差分解 / Chan 的位置间版本）**：全局 Gram 恰等于位置内 Gram
加位置均值组间项。这里所有位置具有相同样本数 `b`；文本 pad 导致的变样本数版本
需要逐位置 `n_l`，不能直接使用本定理的等权形式。 -/
theorem globalTokenGram_eq_within_add_between (z : Fin b → Fin l → Fin d → ℝ)
    (hb : 0 < b) (p q : Fin d) :
    globalTokenGram z p q = withinPositionGram z p q + positionBetweenGram z p q := by
  have hpoint : ∀ l0 : Fin l,
      (∑ i : Fin b, (z i l0 p - globalTokenMean z p)
        * (z i l0 q - globalTokenMean z q))
      = (∑ i : Fin b, (z i l0 p - positionMean z l0 p)
          * (z i l0 q - positionMean z l0 q))
        + (b : ℝ) * (positionMean z l0 p - globalTokenMean z p)
          * (positionMean z l0 q - globalTokenMean z q) := by
    intro l0
    have hp := position_residual_sum_zero z hb l0 p
    have hq := position_residual_sum_zero z hb l0 q
    have h := CumulativeMemory.sum_mul_shift_center
      (Finset.univ : Finset (Fin b))
      (fun i => z i l0 p) (fun i => z i l0 q)
      (positionMean z l0 p) (positionMean z l0 q)
      (globalTokenMean z p) (globalTokenMean z q)
    simp only [Finset.card_univ, Fintype.card_fin] at h
    rw [hp, hq] at h
    -- 原式还含两个乘零的交叉项；`ring` 只负责化简这两个零项并保持其余乘积结构。
    linear_combination h
  unfold globalTokenGram withinPositionGram positionBetweenGram
  calc
    _ = ∑ l0 : Fin l,
        ((∑ i : Fin b, (z i l0 p - positionMean z l0 p)
            * (z i l0 q - positionMean z l0 q))
          + (b : ℝ) * (positionMean z l0 p - globalTokenMean z p)
            * (positionMean z l0 q - globalTokenMean z q)) := by
      apply Finset.sum_congr rfl
      intro l0 _
      exact hpoint l0
    _ = (∑ l0 : Fin l, ∑ i : Fin b,
          (z i l0 p - positionMean z l0 p) * (z i l0 q - positionMean z l0 q))
        + (b : ℝ) * ∑ l0 : Fin l,
          (positionMean z l0 p - globalTokenMean z p)
            * (positionMean z l0 q - globalTokenMean z q) := by
      rw [Finset.sum_add_distrib]
      congr 1
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro l0 _
      ring

/-- **P2（严格单样本边界，否定“B=1 位置内统计仍有信号”）**：`b=1` 时每个位置
只有一个样本，位置内 Gram 对任意输入、任意位置数和维度都恒为零。故不能用
`B*L` 很大来论证位置内协方差满秩；`g=1` 时它也不提供编码器梯度。 -/
theorem withinPositionGram_batch_one_zero (z : Fin 1 → Fin l → Fin d → ℝ)
    (p q : Fin d) : withinPositionGram z p q = 0 := by
  unfold withinPositionGram positionMean
  simp [Fin.sum_univ_one]

end MbarSpaceUnification
