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

/-- **U3（M̄ 组间项使“当前块常数 ⇒ 一阶零梯度”失效）**：取历史
`(nA,mA,mA2)=(1,1,0)`、当前块计数 `nB=1` 且当前块内二阶矩 `mB2=0`。当当前块
均值 `mB=t` 变化时，合并方差含 `c(mA-mB)²`，故损失在 `t=0` 的导数为 `3/4`，
不是 0。这里只对聚合均值路径求导，不冒充完整 `dL/dX` 或编码器参数梯度；它否定的是
把无历史的 `covMatrix_constant_path_hasDerivAt_zero` 直接套到 M̄ 合并矩上。 -/
theorem mbar_constant_current_block_mean_path_has_nonzero_deriv :
    HasDerivAt (fun t : ℝ => CumulativeMemory.loss_var 1 1 1 0 1 t 0)
      (3 / 4) 0 := by
  have h := CumulativeMemory.m2_grad_wrt_mB 1 1 1 0 1 0 0 (by norm_num)
  convert h using 1 <;>
    norm_num [CumulativeMemory.pooled_var, CumulativeMemory.pooled_m2]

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
  have hne : (Finset.univ : Finset (Fin b)).Nonempty :=
    ⟨⟨0, hb⟩, Finset.mem_univ _⟩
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
  simp

/-- **P3（全局协方差健康不蕴含位置内健康）**：取 `b=2,l=2,d=1`，两个位置分别
恒为 `-1` 与 `1`，与样本无关。全局展平样本为 `(-1,1)` 的两份拷贝，总体方差为 1；
但每个位置的跨样本方差均为 0。因此全局 `C/n=1` 不能证明样本特异信息存在。 -/
def fixedPositionWitness (_ : Fin 2) (l0 : Fin 2) (_ : Fin 1) : ℝ :=
  if l0 = 0 then -1 else 1

theorem fixedPositionWitness_global_variance_one :
    globalTokenGram fixedPositionWitness 0 0 / ((2 * 2 : ℕ) : ℝ) = 1 := by
  norm_num [globalTokenGram, globalTokenMean, fixedPositionWitness,
    Fin.sum_univ_two]

theorem fixedPositionWitness_within_zero :
    withinPositionGram fixedPositionWitness 0 0 = 0 := by
  norm_num [withinPositionGram, positionMean, fixedPositionWitness,
    Fin.sum_univ_two]

/-! ## 3. 变 `n_l` 的逐位置合并：pad / 空块 / token 加权 / 位置等权

每个位置 `l` 可以有不同的有效 token 数 `nA l`、`nB l`。原始 token 用长度恰为
`nA l` / `nB l` 的 `Fin` 索引表示，等价于在最大 batch 上按 valid mask 过滤后的序列。
与 P1 的等样本数分解不同，这里证明的是**同一位置的两个时间块如何 Chan 合并**。

所有定理都允许 `nA l = 0` 或 `nB l = 0`；只有两块同时为空时，分母才取 1 的安全值。
这与实现中 `denom = n.clamp_min(1)` 的零计数约定一致。 -/

section VariableN

/-- 有限块均值；`n=0` 时按 Lean 的除零约定为 0。 -/
noncomputable def vbMean {n : ℕ} (u : Fin n → ℝ) : ℝ :=
  (∑ i : Fin n, u i) / (n : ℝ)

/-- 有限块未缩放中心化交叉矩；`u=v` 时就是该位置的 `W_l`。 -/
noncomputable def vbCross {n : ℕ} (u v : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, (u i - vbMean u) * (v i - vbMean v)

/-- 零计数安全分母：`nA+nB=0` 时为 1，否则就是实际计数。 -/
noncomputable def vbDen (nA nB : ℕ) : ℝ :=
  max ((nA + nB : ℕ) : ℝ) 1

/-- 合并均值 `(nA μA+nB μB)/max(nA+nB,1)`。 -/
noncomputable def vbMergedMean {nA nB : ℕ}
    (uA : Fin nA → ℝ) (uB : Fin nB → ℝ) : ℝ :=
  ((nA : ℝ) * vbMean uA + (nB : ℝ) * vbMean uB) / vbDen nA nB

/-- 两块原始 token 在给定公共中心 `mU,mV` 下的交叉矩之和。 -/
noncomputable def vbJointAtMean {nA nB : ℕ}
    (uA vA : Fin nA → ℝ) (uB vB : Fin nB → ℝ) (mU mV : ℝ) : ℝ :=
  (∑ i : Fin nA, (uA i - mU) * (vA i - mV))
    + ∑ i : Fin nB, (uB i - mU) * (vB i - mV)

/-- Chan 合并后的位置内交叉矩：`WA+WB+c(μA-μB)(νA-νB)`。 -/
noncomputable def vbChanCross {nA nB : ℕ}
    (uA vA : Fin nA → ℝ) (uB vB : Fin nB → ℝ) : ℝ :=
  vbCross uA vA + vbCross uB vB
    + ((nA : ℝ) * (nB : ℝ) / vbDen nA nB)
      * (vbMean uA - vbMean uB) * (vbMean vA - vbMean vB)

theorem vb_sum_eq_card_mul_mean {n : ℕ} (u : Fin n → ℝ) :
    ∑ i : Fin n, u i = (n : ℝ) * vbMean u := by
  by_cases hn : n = 0
  · subst n; simp
  · have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast hn
    unfold vbMean
    field_simp [hn0]

theorem vb_residual_sum_zero {n : ℕ} (u : Fin n → ℝ) :
    ∑ i : Fin n, (u i - vbMean u) = 0 := by
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul, vb_sum_eq_card_mul_mean]
  ring

/-- **V1（任意两块的 Chan 精确合并，含单侧空块）**：以合并均值为中心的两块
原始交叉矩之和，等于各自块内交叉矩加均值差组间项。无需 `nA,nB>0`。 -/
theorem vb_jointAtMean_eq_chan {nA nB : ℕ}
    (uA vA : Fin nA → ℝ) (uB vB : Fin nB → ℝ) :
    vbJointAtMean uA vA uB vB (vbMergedMean uA uB) (vbMergedMean vA vB)
      = vbChanCross uA vA uB vB := by
  by_cases hN : nA + nB = 0
  · have hA : nA = 0 := by omega
    have hB : nB = 0 := by omega
    subst nA; subst nB
    simp [vbJointAtMean, vbChanCross, vbCross, vbMergedMean, vbMean, vbDen]
  · have hNpos : 0 < nA + nB := Nat.pos_of_ne_zero hN
    have hN1 : 1 ≤ nA + nB := Nat.one_le_iff_ne_zero.mpr hN
    have hden : vbDen nA nB = (nA : ℝ) + (nB : ℝ) := by
      unfold vbDen
      have hcast : ((nA + nB : ℕ) : ℝ) = (nA : ℝ) + (nB : ℝ) := by norm_cast
      rw [hcast]
      exact max_eq_left (by exact_mod_cast hN1)
    have hN0 : (nA : ℝ) + (nB : ℝ) ≠ 0 := by
      exact_mod_cast hN
    have hshiftA := CumulativeMemory.sum_mul_shift_center
      (Finset.univ : Finset (Fin nA)) uA vA
      (vbMean uA) (vbMean vA) (vbMergedMean uA uB) (vbMergedMean vA vB)
    simp only [Finset.card_univ, Fintype.card_fin] at hshiftA
    rw [vb_residual_sum_zero uA, vb_residual_sum_zero vA] at hshiftA
    have hA : ∑ i : Fin nA,
          (uA i - vbMergedMean uA uB) * (vA i - vbMergedMean vA vB)
        = vbCross uA vA
          + (nA : ℝ) * (vbMean uA - vbMergedMean uA uB)
            * (vbMean vA - vbMergedMean vA vB) := by
      simpa [vbCross] using hshiftA
    have hshiftB := CumulativeMemory.sum_mul_shift_center
      (Finset.univ : Finset (Fin nB)) uB vB
      (vbMean uB) (vbMean vB) (vbMergedMean uA uB) (vbMergedMean vA vB)
    simp only [Finset.card_univ, Fintype.card_fin] at hshiftB
    rw [vb_residual_sum_zero uB, vb_residual_sum_zero vB] at hshiftB
    have hB : ∑ i : Fin nB,
          (uB i - vbMergedMean uA uB) * (vB i - vbMergedMean vA vB)
        = vbCross uB vB
          + (nB : ℝ) * (vbMean uB - vbMergedMean uA uB)
            * (vbMean vB - vbMergedMean vA vB) := by
      simpa [vbCross] using hshiftB
    have hAu : vbMean uA - vbMergedMean uA uB
        = (nB : ℝ) / ((nA : ℝ) + (nB : ℝ)) * (vbMean uA - vbMean uB) := by
      unfold vbMergedMean
      rw [hden]
      field_simp [hN0]
      ring
    have hBu : vbMean uB - vbMergedMean uA uB
        = -(nA : ℝ) / ((nA : ℝ) + (nB : ℝ)) * (vbMean uA - vbMean uB) := by
      unfold vbMergedMean
      rw [hden]
      field_simp [hN0]
      ring
    have hAv : vbMean vA - vbMergedMean vA vB
        = (nB : ℝ) / ((nA : ℝ) + (nB : ℝ)) * (vbMean vA - vbMean vB) := by
      unfold vbMergedMean
      rw [hden]
      field_simp [hN0]
      ring
    have hBv : vbMean vB - vbMergedMean vA vB
        = -(nA : ℝ) / ((nA : ℝ) + (nB : ℝ)) * (vbMean vA - vbMean vB) := by
      unfold vbMergedMean
      rw [hden]
      field_simp [hN0]
      ring
    unfold vbJointAtMean vbChanCross
    rw [hA, hB, hAu, hBu, hAv, hBv]
    have hc : (nA : ℝ) * (nB : ℝ) / vbDen nA nB
        = (nA : ℝ) * (nB : ℝ) / ((nA : ℝ) + (nB : ℝ)) := by rw [hden]
    rw [hc]
    field_simp [hN0]
    ring

variable {L d : ℕ}

/-- 每个位置合并后的计数 `n_{A,l}+n_{B,l}`。 -/
def vnlN (nA nB : Fin L → ℕ) (l : Fin L) : ℕ := nA l + nB l

/-- 由逐位置充分统计量计算合并矩阵元；不要求各位置计数相同。 -/
noncomputable def vnlMergedW
    (nA : Fin L → ℕ) (xA : (l : Fin L) → Fin (nA l) → Fin d → ℝ)
    (nB : Fin L → ℕ) (xB : (l : Fin L) → Fin (nB l) → Fin d → ℝ)
    (l : Fin L) (p q : Fin d) : ℝ :=
  vbChanCross
    (fun i => xA l i p) (fun i => xA l i q)
    (fun i => xB l i p) (fun i => xB l i q)

/-- 两个块在合并均值下的逐位置直接交叉矩，用来和 `vnlMergedW` 对照。 -/
noncomputable def vnlJointW
    (nA : Fin L → ℕ) (xA : (l : Fin L) → Fin (nA l) → Fin d → ℝ)
    (nB : Fin L → ℕ) (xB : (l : Fin L) → Fin (nB l) → Fin d → ℝ)
    (l : Fin L) (p q : Fin d) : ℝ :=
  vbJointAtMean
    (fun i => xA l i p) (fun i => xA l i q)
    (fun i => xB l i p) (fun i => xB l i q)
    (vbMergedMean (fun i => xA l i p) (fun i => xB l i p))
    (vbMergedMean (fun i => xA l i q) (fun i => xB l i q))

theorem vnl_jointW_eq_mergedW
    (nA : Fin L → ℕ) (xA : (l : Fin L) → Fin (nA l) → Fin d → ℝ)
    (nB : Fin L → ℕ) (xB : (l : Fin L) → Fin (nB l) → Fin d → ℝ)
    (l : Fin L) (p q : Fin d) :
    vnlJointW nA xA nB xB l p q = vnlMergedW nA xA nB xB l p q :=
  vb_jointAtMean_eq_chan _ _ _ _

/-- **V2（变 `n_l` 的总 W 合并）**：对所有位置求和后，直接并集交叉矩等于
`Σ_l[W_{A,l}+W_{B,l}+c_l δ_lδ_lᵀ]`。因为逐位置应用 V1，`nA l/nB l` 可随 `l` 变化。 -/
theorem vnl_total_joint_eq_mergedW
    (nA : Fin L → ℕ) (xA : (l : Fin L) → Fin (nA l) → Fin d → ℝ)
    (nB : Fin L → ℕ) (xB : (l : Fin L) → Fin (nB l) → Fin d → ℝ)
    (p q : Fin d) :
    (∑ l : Fin L, vnlJointW nA xA nB xB l p q)
      = ∑ l : Fin L, vnlMergedW nA xA nB xB l p q := by
  apply Finset.sum_congr rfl
  intro l _
  exact vnl_jointW_eq_mergedW nA xA nB xB l p q

/-- token 加权的标量协方差：总 W / `max(Σ_l n_l,1)`。 -/
noncomputable def vnlTokenWeighted (n : Fin L → ℕ) (W : Fin L → ℝ) : ℝ :=
  (∑ l : Fin L, W l) / max ((∑ l : Fin L, n l : ℕ) : ℝ) 1

/-- 位置等权只纳入 `n_l≥2` 的位置；没有有效位置时为 0。 -/
noncomputable def vnlEqualWeighted (n : Fin L → ℕ) (W : Fin L → ℝ) : ℝ :=
  let active := Finset.univ.filter (fun l => 2 ≤ n l)
  if active.card = 0 then 0
  else (∑ l ∈ active, W l / (n l : ℝ)) / (active.card : ℝ)

/-- **V3（token 加权口径的精确合并）**：逐位置 Chan 后的 W 可直接进入
`W_total/N_total`；分母是所有位置计数之和，不是 `L` 或 `max n_l`。 -/
theorem vnl_tokenWeighted_merge_exact
    (nA : Fin L → ℕ) (xA : (l : Fin L) → Fin (nA l) → Fin d → ℝ)
    (nB : Fin L → ℕ) (xB : (l : Fin L) → Fin (nB l) → Fin d → ℝ)
    (p q : Fin d) :
    vnlTokenWeighted (vnlN nA nB) (fun l => vnlJointW nA xA nB xB l p q)
      = vnlTokenWeighted (vnlN nA nB) (fun l => vnlMergedW nA xA nB xB l p q) := by
  unfold vnlTokenWeighted
  rw [vnl_total_joint_eq_mergedW nA xA nB xB p q]

/-- **V4（位置等权口径的精确合并）**：只要保存/计算每个位置的 `W_l` 与 `n_l`，
合并后的 `W_l` 可由 V1 得到，再按 `n_l≥2` 的位置等权平均。这里不能把 `W_l`
提前压成只有一个总和；下面的 V5 给出聚合信息不足的具体反例。 -/
theorem vnl_equalWeighted_merge_exact
    (nA : Fin L → ℕ) (xA : (l : Fin L) → Fin (nA l) → Fin d → ℝ)
    (nB : Fin L → ℕ) (xB : (l : Fin L) → Fin (nB l) → Fin d → ℝ)
    (p q : Fin d) :
    vnlEqualWeighted (vnlN nA nB) (fun l => vnlJointW nA xA nB xB l p q)
      = vnlEqualWeighted (vnlN nA nB) (fun l => vnlMergedW nA xA nB xB l p q) := by
  have hW : ∀ l, vnlJointW nA xA nB xB l p q
      = vnlMergedW nA xA nB xB l p q := fun l =>
    vnl_jointW_eq_mergedW nA xA nB xB l p q
  unfold vnlEqualWeighted
  simp only
  split_ifs with hcard
  · rfl
  · congr 1
    apply Finset.sum_congr rfl
    intro l _
    rw [hW l]

/-- V5 使用同一组逐位置计数 `(2,3)`，只改变 W 在位置间的分配。 -/
def vnlWitnessN : Fin 2 → ℕ := fun l => if l = 0 then 2 else 3
def vnlWitnessW1 : Fin 2 → ℝ := fun l => if l = 0 then 2 else 3
def vnlWitnessW2 : Fin 2 → ℝ := fun l => if l = 0 then 4 else 1

theorem vnlWitness_equalValues :
    vnlEqualWeighted vnlWitnessN vnlWitnessW1 = 1 ∧
      vnlEqualWeighted vnlWitnessN vnlWitnessW2 = 7 / 6 := by
  have ha : (Finset.univ.filter (fun l => 2 ≤ vnlWitnessN l))
      = Finset.univ := by
    ext l
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    fin_cases l <;> norm_num [vnlWitnessN]
  have h1 : vnlEqualWeighted vnlWitnessN vnlWitnessW1 = 1 := by
    rw [vnlEqualWeighted, ha]
    norm_num [vnlWitnessN, vnlWitnessW1, Fin.sum_univ_two]
  have h2 : vnlEqualWeighted vnlWitnessN vnlWitnessW2 = 7 / 6 := by
    rw [vnlEqualWeighted, ha]
    norm_num [vnlWitnessN, vnlWitnessW2, Fin.sum_univ_two]
  exact ⟨h1, h2⟩

/-- **V5（逐位置 n + 总 W 仍不足以恢复位置等权）**：两组的逐位置 `n_l` 完全相同，
总 W 也都为 5，但位置等权结果分别为 1 与 7/6。因此位置等权必须保留能恢复各位置
`W_l/n_l` 的额外状态；只存一个总 W 矩阵不够。 -/
theorem vnl_aggregates_insufficient_for_equalWeight :
    ∃ (n : Fin 2 → ℕ) (W1 W2 : Fin 2 → ℝ),
      (∑ l, W1 l = ∑ l, W2 l) ∧
        vnlEqualWeighted n W1 ≠ vnlEqualWeighted n W2 := by
  refine ⟨vnlWitnessN, vnlWitnessW1, vnlWitnessW2, ?_, ?_⟩
  · norm_num [vnlWitnessW1, vnlWitnessW2, Fin.sum_univ_two]
  · rw [vnlWitness_equalValues.1, vnlWitness_equalValues.2]
    norm_num

end VariableN

/-! ## 4. DDP / all-gather 的 R 块组间项

对同一位置的 R 个 rank 直接证明多组全协方差公式。每个 rank 的有效 token 数
`n r` 可以为 0，因此也覆盖不同文本长度与 pad。两两 Chan 合并的顺序无关性由
“都等于同一原始并集的中心化交叉矩”得到，不需要固定 all-gather 的遍历顺序。 -/

section DDP

variable {R : ℕ}

/-- R 个 rank 的全局均值，分母为 `max(Σ n_r,1)`。 -/
noncomputable def rvGlobalMean (n : Fin R → ℕ) {d : ℕ}
    (u : (r : Fin R) → Fin (n r) → Fin d → ℝ) (p : Fin d) : ℝ :=
  (∑ r : Fin R, (n r : ℝ) * vbMean (fun i => u r i p))
    / max ((∑ r : Fin R, n r : ℕ) : ℝ) 1

/-- 各 rank 块内未缩放交叉矩之和。 -/
noncomputable def rvWithin (n : Fin R → ℕ) {d : ℕ}
    (u v : (r : Fin R) → Fin (n r) → Fin d → ℝ) (p q : Fin d) : ℝ :=
  ∑ r : Fin R, vbCross (fun i => u r i p) (fun i => v r i q)

/-- 各 rank 均值相对全局均值的组间项。 -/
noncomputable def rvBetween (n : Fin R → ℕ) {d : ℕ}
    (u v : (r : Fin R) → Fin (n r) → Fin d → ℝ) (p q : Fin d) : ℝ :=
  ∑ r : Fin R, (n r : ℝ)
    * (vbMean (fun i => u r i p) - rvGlobalMean n u p)
    * (vbMean (fun i => v r i q) - rvGlobalMean n v q)

/-- 所有 rank 的原始 token 直接以全局均值中心化后的交叉矩。 -/
noncomputable def rvJoint (n : Fin R → ℕ) {d : ℕ}
    (u v : (r : Fin R) → Fin (n r) → Fin d → ℝ) (p q : Fin d) : ℝ :=
  ∑ r : Fin R, ∑ i : Fin (n r),
    (u r i p - rvGlobalMean n u p) * (v r i q - rvGlobalMean n v q)

/-- **V6（DDP 多 rank 全协方差公式）**：全局直接中心化矩等于各 rank 内矩加
`Σ_r n_r(μ_r-μ)(ν_r-ν)`。无需任何 rank 非空，也不要求 `n_r` 相等。 -/
theorem rv_joint_eq_within_add_between (n : Fin R → ℕ) {d : ℕ}
    (u v : (r : Fin R) → Fin (n r) → Fin d → ℝ) (p q : Fin d) :
    rvJoint n u v p q = rvWithin n u v p q + rvBetween n u v p q := by
  have hr : ∀ r : Fin R,
      (∑ i : Fin (n r),
        (u r i p - rvGlobalMean n u p) * (v r i q - rvGlobalMean n v q))
      = vbCross (fun i => u r i p) (fun i => v r i q)
        + (n r : ℝ) * (vbMean (fun i => u r i p) - rvGlobalMean n u p)
          * (vbMean (fun i => v r i q) - rvGlobalMean n v q) := by
    intro r
    have h := CumulativeMemory.sum_mul_shift_center
      (Finset.univ : Finset (Fin (n r)))
      (fun i => u r i p) (fun i => v r i q)
      (vbMean (fun i => u r i p)) (vbMean (fun i => v r i q))
      (rvGlobalMean n u p) (rvGlobalMean n v q)
    simp only [Finset.card_univ, Fintype.card_fin] at h
    rw [vb_residual_sum_zero (fun i => u r i p),
      vb_residual_sum_zero (fun i => v r i q)] at h
    simpa [vbCross] using h
  unfold rvJoint rvWithin rvBetween
  calc
    _ = ∑ r : Fin R,
        (vbCross (fun i => u r i p) (fun i => v r i q)
          + (n r : ℝ) * (vbMean (fun i => u r i p) - rvGlobalMean n u p)
            * (vbMean (fun i => v r i q) - rvGlobalMean n v q)) := by
      apply Finset.sum_congr rfl
      intro r _
      exact hr r
    _ = _ := by rw [Finset.sum_add_distrib]

end DDP

/-! ## 5. valid mask → 内容序号 q：左右 pad 的统一坐标

`slot L α` 的每个位置是 `None`（pad）或 `Some token`（有效内容，包括 mask token）。
`validPositions` 是有效物理下标的有限集合，`contentAt` 用 `orderEmbOfFin` 将其按
物理位置递增枚举。因此第 `j` 个内容槽就是第 `j` 个有效 token，与它在左、右或中间
的 pad 无关。

本节只证明**索引与收集**的一致性，不证明 RoPE、key mask、SSM 或编码器的 pad
不变性，也不涉及 packing 的跨序列身份。 -/

section ContentPosition

variable {α : Type*} [DecidableEq α] {L : ℕ}

/-- 一个长度固定的文本槽位序列。 -/
abbrev ContentSlots (L : ℕ) (α : Type*) := Fin L → Option α

/-- 有效内容的物理位置集合。 -/
def validPositions (x : ContentSlots L α) : Finset (Fin L) :=
  Finset.univ.filter (fun l => (x l).isSome)

theorem mem_validPositions (x : ContentSlots L α) (l : Fin L) :
    l ∈ validPositions x ↔ (x l).isSome := by
  simp [validPositions]

/-- 有效 token 数，也就是 canonical 内容序列长度。 -/
def contentCount (x : ContentSlots L α) : ℕ := (validPositions x).card

/-- 第 `j` 个有效内容的物理下标。 -/
noncomputable def contentIndex (x : ContentSlots L α) (j : Fin (contentCount x)) : Fin L :=
  (validPositions x).orderEmbOfFin rfl j

@[simp] theorem contentIndex_mem (x : ContentSlots L α) (j : Fin (contentCount x)) :
    contentIndex x j ∈ validPositions x :=
  Finset.orderEmbOfFin_mem _ _ j

/-- 第 `j` 个有效 token；由 `contentIndex_mem` 保证该槽是 `Some`。 -/
noncomputable def contentAt (x : ContentSlots L α) (j : Fin (contentCount x)) : α :=
  Option.get (x (contentIndex x j))
    ((mem_validPositions x (contentIndex x j)).mp (contentIndex_mem x j))

theorem contentIndex_strictMono (x : ContentSlots L α) :
    StrictMono (contentIndex x) :=
  (Finset.orderEmbOfFin (validPositions x) rfl).strictMono

theorem contentIndex_injective (x : ContentSlots L α) :
    Function.Injective (contentIndex x) :=
  (Finset.orderEmbOfFin (validPositions x) rfl).injective

/-- 每个有效物理位置恰好是某个内容槽；pad 不在枚举像中。 -/
theorem contentIndex_range (x : ContentSlots L α) :
    Set.range (contentIndex x) = (validPositions x : Set (Fin L)) :=
  Finset.range_orderEmbOfFin _ _

/-- 全 pad / 空内容的计数为 0；此时不存在任何内容槽 `j : Fin 0`。 -/
theorem contentCount_eq_zero_iff (x : ContentSlots L α) :
    contentCount x = 0 ↔ ∀ l, x l = none := by
  rw [contentCount, Finset.card_eq_zero]
  constructor
  · intro hempty l
    have hl : l ∉ validPositions x := by rw [hempty]; simp
    by_contra hne
    exact hl ((mem_validPositions x l).mpr (Option.isSome_iff_ne_none.mpr hne))
  · intro hnone
    apply Finset.eq_empty_of_forall_notMem
    intro l hl
    have hsome := (mem_validPositions x l).mp hl
    rw [hnone l] at hsome
    simp at hsome

/-- 内容序号 `q`：物理位置 `l` 之前（不含 `l`）的有效 token 数。
实现上等价于 valid mask 的排他 cumsum。 -/
noncomputable def contentQ (x : ContentSlots L α) (l : Fin L) : ℕ :=
  ((validPositions x).filter (fun k => k < l)).card

/-- **Q1（q 与保序枚举一致）**：若 `l = contentIndex x j`，则 `contentQ x l = j.val`。
这是 `cumsum → scatter` 写入槽 `j` 的核心等式。 -/
theorem contentQ_contentIndex (x : ContentSlots L α) (j : Fin (contentCount x)) :
    contentQ x (contentIndex x j) = j.val := by
  let s := validPositions x
  let e := contentIndex x
  have hq : contentQ x (e j) = (s.filter (fun k => k < e j)).card := by
    rfl
  have himage : s.filter (fun k => k < e j) = Finset.image e (Finset.Iio j) := by
    ext k
    constructor
    · intro hk
      have hks : k ∈ s := (Finset.mem_filter.mp hk).1
      have hlt : k < e j := (Finset.mem_filter.mp hk).2
      have hkr : k ∈ Set.range e := by
        have hr := contentIndex_range x
        exact (hr ▸ hks)
      rcases hkr with ⟨i, rfl⟩
      have hij : i < j := (contentIndex_strictMono x).lt_iff_lt.mp hlt
      exact Finset.mem_image.mpr ⟨i, Finset.mem_Iio.mpr hij, rfl⟩
    · intro hk
      rcases Finset.mem_image.mp hk with ⟨i, hi, rfl⟩
      have hij : i < j := Finset.mem_Iio.mp hi
      exact Finset.mem_filter.mpr
        ⟨Finset.orderEmbOfFin_mem s rfl i, contentIndex_strictMono x hij⟩
  rw [hq, himage, Finset.card_image_of_injective _ (contentIndex_injective x),
    Fin.card_Iio]

/-- 右 pad：前 `n` 个位置是内容，其余是 `None`。 -/
def rightPadded {n : ℕ} (c : Fin n → α) (j : Fin (n + p)) : Option α :=
  if h : j.val < n then some (c ⟨j.val, h⟩) else none

/-- 左 pad：前 `p` 个位置为空，之后依次是内容。 -/
def leftPadded {n : ℕ} (c : Fin n → α) (j : Fin (n + p)) : Option α :=
  if h : p ≤ j.val then some (c ⟨j.val - p, by omega⟩) else none

theorem rightPadded_validPositions {n p : ℕ} (c : Fin n → α) :
    validPositions (rightPadded c) = Finset.univ.filter (fun l : Fin (n + p) => l.val < n) := by
  ext l
  simp [validPositions, rightPadded]

/-- 左 pad 内容槽的物理位置 `p+i`，输出长度统一为 `n+p`。 -/
def leftShift (p n : ℕ) (i : Fin n) : Fin (n + p) :=
  ⟨p + i.val, by omega⟩

theorem leftShift_injective (p n : ℕ) : Function.Injective (leftShift p n) := by
  intro i j h
  apply Fin.ext
  have hv := Fin.ext_iff.mp h
  dsimp [leftShift] at hv
  exact Nat.add_left_cancel hv

theorem leftShift_strictMono (p n : ℕ) : StrictMono (leftShift p n) := by
  intro i j hij
  exact Nat.add_lt_add_left hij p

theorem leftPadded_validPositions {n p : ℕ} (c : Fin n → α) :
    validPositions (leftPadded c) = Finset.univ.filter (fun l : Fin (n + p) => p ≤ l.val) := by
  ext l
  simp [validPositions, leftPadded]

theorem rightPadded_contentCount {n p : ℕ} (c : Fin n → α) :
    contentCount (rightPadded c (p := p)) = n := by
  unfold contentCount
  rw [rightPadded_validPositions]
  have h : (Finset.univ.filter (fun l : Fin (n + p) => l.val < n))
      = Finset.image (Fin.castAdd p) Finset.univ := by
    ext l
    constructor
    · intro hl
      have hlt : l.val < n := (Finset.mem_filter.mp hl).2
      exact Finset.mem_image.mpr ⟨⟨l.val, hlt⟩, Finset.mem_univ _, Fin.ext rfl⟩
    · intro hl
      rcases Finset.mem_image.mp hl with ⟨i, _, rfl⟩
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, i.2⟩
  rw [h]
  have hinj : Function.Injective (Fin.castAdd p : Fin n → Fin (n + p)) :=
    Fin.castAdd_injective n p
  rw [Finset.card_image_of_injective _ hinj, Finset.card_univ, Fintype.card_fin]

theorem leftPadded_contentCount {n p : ℕ} (c : Fin n → α) :
    contentCount (leftPadded c (p := p)) = n := by
  unfold contentCount
  rw [leftPadded_validPositions]
  have h : (Finset.univ.filter (fun l : Fin (n + p) => p ≤ l.val))
      = Finset.image (leftShift p n) Finset.univ := by
    ext l
    constructor
    · intro hl
      have hle : p ≤ l.val := (Finset.mem_filter.mp hl).2
      have hlt : l.val - p < n := by
        have hlL : l.val < n + p := l.2
        omega
      refine Finset.mem_image.mpr ⟨⟨l.val - p, hlt⟩, Finset.mem_univ _, ?_⟩
      apply Fin.ext
      simp [leftShift, hle]
    · intro hl
      rcases Finset.mem_image.mp hl with ⟨i, _, rfl⟩
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, Nat.le_add_right _ _⟩
  rw [h]
  rw [Finset.card_image_of_injective _ (leftShift_injective p n), Finset.card_univ,
    Fintype.card_fin]

/-- **Q2R（右 pad 的物理下标就是内容序号）**。 -/
theorem rightPadded_contentIndex {n p : ℕ} (c : Fin n → α) (j : Fin n) :
    contentIndex (rightPadded c (p := p))
      (Fin.cast (rightPadded_contentCount c).symm j) = Fin.castAdd p j := by
  have hmem : ∀ i : Fin n, Fin.castAdd p i ∈ validPositions (rightPadded c (p := p)) := by
    intro i
    rw [mem_validPositions]
    simp [rightPadded, i.isLt]
  have hfun := Finset.orderEmbOfFin_unique
    (s := validPositions (rightPadded c (p := p))) (rightPadded_contentCount c)
    hmem (Fin.strictMono_castAdd p)
  exact (congrFun (by simpa [contentIndex, Function.comp_def] using hfun) j).symm

/-- **Q2L（左 pad 的第 j 个内容位于 p+j）**。 -/
theorem leftPadded_contentIndex {n p : ℕ} (c : Fin n → α) (j : Fin n) :
    contentIndex (leftPadded c (p := p))
      (Fin.cast (leftPadded_contentCount c).symm j) = leftShift p n j := by
  have hmem : ∀ i : Fin n, leftShift p n i ∈ validPositions (leftPadded c (p := p)) := by
    intro i
    rw [mem_validPositions]
    simp [leftPadded, leftShift]
  have hfun := Finset.orderEmbOfFin_unique
    (s := validPositions (leftPadded c (p := p))) (leftPadded_contentCount c)
    hmem (leftShift_strictMono p n)
  exact (congrFun (by simpa [contentIndex, Function.comp_def] using hfun) j).symm

/-- **Q3R**：右 pad 第 j 个 canonical 内容恰为 `c j`。 -/
theorem rightPadded_contentAt {n p : ℕ} (c : Fin n → α) (j : Fin n) :
    contentAt (rightPadded c (p := p)) (Fin.cast (rightPadded_contentCount c).symm j) = c j := by
  unfold contentAt
  simp only [rightPadded_contentIndex, rightPadded, Fin.castAdd, Fin.castLE]
  split_ifs with hj
  · simp only [Option.get_some]
  · exact (hj j.isLt).elim

/-- **Q3L**：左 pad 第 j 个 canonical 内容也恰为 `c j`。 -/
theorem leftPadded_contentAt {n p : ℕ} (c : Fin n → α) (j : Fin n) :
    contentAt (leftPadded c (p := p)) (Fin.cast (leftPadded_contentCount c).symm j) = c j := by
  unfold contentAt
  simp only [leftPadded_contentIndex, leftPadded, leftShift]
  split_ifs with hj
  · simp only [Option.get_some]
    congr 1
    apply Fin.ext
    simp
  · exact (hj (Nat.le_add_right p j.val)).elim

/-- **Q3（左右 pad 的 canonical 内容相同）**：相同原始内容 `c` 的两种布局，
在共同的内容序号 `j : Fin n` 下逐槽相等。这里用计数等式把 `j` 迁入各自的 `Fin n`。 -/
theorem left_right_padded_contentAt_eq {n p : ℕ} (c : Fin n → α) (j : Fin n) :
    contentAt (rightPadded c (p := p)) (Fin.cast (rightPadded_contentCount c).symm j)
      = contentAt (leftPadded c (p := p)) (Fin.cast (leftPadded_contentCount c).symm j) := by
  rw [rightPadded_contentAt, leftPadded_contentAt]

/-- **Q4（packing 中 q 不是全局序列身份）**：两个不同 sequence id 的第 0 个内容
具有相同的 `q=0`，但 `(sequence_id,q)` 不同。因此 per-sequence 状态必须保留
sequence id；若统计目标是跨序列共享的“相对位置桶”，则应明确按 `q` 合并，
不能把这两种键混用。 -/
theorem packing_q_needs_sequence_id :
    (0 : Fin 2) ≠ 1 ∧ (0 : Fin 1) = 0 ∧
      ((0 : Fin 2), (0 : Fin 1)) ≠ ((1 : Fin 2), (0 : Fin 1)) := by
  decide

end ContentPosition

end MbarSpaceUnification
