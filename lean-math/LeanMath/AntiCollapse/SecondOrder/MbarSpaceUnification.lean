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

end MbarSpaceUnification
