/-
Wang & Isola「对齐 + 均匀性」框架的根本化（math.md §2.2.9 第 3 点的深入）

Wang & Isola（ICML 2020, arXiv:2005.10242）证明：InfoNCE 对比损失在负样本数→∞时渐近分解为
两个独立目标——对齐 L_align = E‖f(x)-f(x⁺)‖² 与均匀性 L_unif = log E exp(-t‖f(x)-f(y)‖²)。
其中**均匀性是防塌缩的根本**：塌缩（所有特征相同）时 L_unif 取最大值，最小化它强制特征在
超球面上铺开。

更根本的统一视角（本文件推导 + 验证的根基）：

  塌缩 ⟺ 表征分布 p(Z) 熵退化 ⟺ 互信息 I(X;Z)=0。
  所有防塌缩正则（方差/协方差/Bures/均匀性/score）都是「最大化表征熵」这一根本目标在不同
  几何（欧氏/超球面/离散）与不同约束（二阶矩/球面/单纯形）下的代理：
    - 均匀性（超球面）→ 超球面最大熵 = 均匀分布；
    - VICReg/Bures（欧氏二阶矩）→ 欧氏最大熵 = 各向同性高斯 N(0,I)；
    - score（EBReg）→ 熵梯度的直接估计；
    - 离散均匀 → 防模态塌缩。

更优方案：把防塌缩统一到**分布匹配**框架——用核 MMD / 特征函数直接度量「经验表征分布」与
「最大熵目标分布」的距离（而非仅匹配二阶矩），最小化它。VICReg（多项式核）、均匀性（高斯
核）、Bures（协方差距离）都是其特例/近似。

本文件形式化 Wang-Isola 均匀性损失（精确 log-exp 形式）的塌缩分离性质，以及「对齐单独不足
以检测塌缩」（故均匀性不可省）这一根本命题。纯 ℝ 代数，不依赖测度论/微分熵。
-/

import Mathlib
import LeanMath.AntiCollapse.SecondOrder.EBReg

namespace Uniformity

open BigOperators

/-- Wang-Isola 均匀性损失（精确 log-exp 形式）：
    L_unif(z;t) = log( (1/n²) Σ_{i,j} exp(-t·‖z_i-z_j‖²) )。
    最小化它 ⟺ 最大化特征在超球面上的铺开度（构造排除塌缩）。 -/
noncomputable def unifLoss {n : ℕ} (z : Fin n → ℝ) (t : ℝ) : ℝ :=
  Real.log ((∑ i : Fin n, ∑ j : Fin n, Real.exp (-t * (z i - z j)^2)) / (n : ℝ)^2)

/-- 塌缩（所有特征相同）⟹ 均匀性损失 = 0（最大值）。
    即均匀性损失在塌缩时取到上确界，故最小化它构造上排除塌缩。 -/
theorem unifLoss_constant_zero {n : ℕ} (hn : n ≠ 0) (z : Fin n → ℝ)
    (h : EBReg.IsConstant z) (t : ℝ) : unifLoss z t = 0 := by
  unfold unifLoss
  rcases h with ⟨c, hc⟩
  have hsq : ∀ i j : Fin n, (z i - z j)^2 = 0 := by
    intro i j
    rw [hc, hc]
    simp
  have hsum : (∑ i : Fin n, ∑ j : Fin n, Real.exp (-t * (z i - z j)^2)) = (n : ℝ)^2 := by
    calc
      (∑ i : Fin n, ∑ j : Fin n, Real.exp (-t * (z i - z j)^2))
          = ∑ i : Fin n, ∑ j : Fin n, (1 : ℝ) := by
            apply Finset.sum_congr rfl
            intro i _
            apply Finset.sum_congr rfl
            intro j _
            rw [hsq i j]
            simp [Real.exp_zero]
      _ = (n : ℝ) * (n : ℝ) := by
            simp [Finset.sum_const, Finset.card_fin]
      _ = (n : ℝ)^2 := by ring
  rw [hsum]
  have hnz : (n : ℝ)^2 ≠ 0 := by
    have : (n : ℝ) ≠ 0 := by exact_mod_cast hn
    exact pow_ne_zero 2 this
  field_simp [hnz]
  exact Real.log_one

/-- 非塌缩（存在一对特征不同）+ t>0 ⟹ 均匀性损失 < 0（严格小于塌缩的 0）。
    与 unifLoss_constant_zero 合起来：均匀性损失在塌缩时 = 0、非塌缩时 < 0，严格分离。 -/
theorem unifLoss_nonconstant_neg {n : ℕ} (z : Fin n → ℝ)
    (h : ∃ i j : Fin n, z i ≠ z j) (ht : 0 < t) : unifLoss z t < 0 := by
  unfold unifLoss
  rcases h with ⟨i0, j0, hij⟩
  have hsq_pos : 0 < (z i0 - z j0)^2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hij)
  have hexp_lt : Real.exp (-t * (z i0 - z j0)^2) < 1 := by
    rw [Real.exp_lt_one_iff]
    have hpos : 0 < t * (z i0 - z j0)^2 := mul_pos ht hsq_pos
    linarith
  have hexp_le : ∀ i j : Fin n, Real.exp (-t * (z i - z j)^2) ≤ 1 := by
    intro i j
    rw [Real.exp_le_one_iff]
    have hnonneg : 0 ≤ t * (z i - z j)^2 := mul_nonneg (le_of_lt ht) (sq_nonneg (z i - z j))
    linarith
  -- 总和 < n²（每项 ≤1，且 (i0,j0) 项严格 <1）
  have hsum_lt : (∑ i : Fin n, ∑ j : Fin n, Real.exp (-t * (z i - z j)^2)) < (n : ℝ)^2 := by
    rw [show (n : ℝ)^2 = ∑ i : Fin n, ∑ j : Fin n, (1 : ℝ) by
        simp [Finset.sum_const, Finset.card_fin, pow_two]]
    exact Finset.sum_lt_sum
      (by
        intro i hi
        exact Finset.sum_le_sum (by intro j hj; exact hexp_le i j))
      (by
        refine ⟨i0, Finset.mem_univ i0, ?_⟩
        exact Finset.sum_lt_sum
          (by intro j hj; exact hexp_le i0 j)
          (by refine ⟨j0, Finset.mem_univ j0, hexp_lt⟩))
  have hn_ne : n ≠ 0 := by
    intro hn0
    subst hn0
    exact Fin.elim0 i0
  have hn2_pos : 0 < (n : ℝ)^2 := sq_pos_of_ne_zero (by exact_mod_cast hn_ne)
  have hmean_lt : (∑ i : Fin n, ∑ j : Fin n, Real.exp (-t * (z i - z j)^2)) / (n : ℝ)^2 < 1 := by
    rw [div_lt_one hn2_pos]
    exact hsum_lt
  have hmean_pos : 0 < (∑ i : Fin n, ∑ j : Fin n, Real.exp (-t * (z i - z j)^2)) / (n : ℝ)^2 := by
    exact div_pos
      (Finset.sum_pos
        (by
          intro i hi
          exact Finset.sum_pos (by intro j hj; exact Real.exp_pos (-t * (z i - z j)^2)) ⟨j0, Finset.mem_univ j0⟩)
        ⟨i0, Finset.mem_univ i0⟩)
      hn2_pos
  exact Real.log_neg hmean_pos hmean_lt

/-- 对齐损失（pairwise 距离平方和）在塌缩时 = 0：对齐单独无法检测塌缩。
    这正是「必须引入均匀性」的根本理由——塌缩时对齐损失最小（=0）但均匀性损失最大（=0），
    只有均匀性项能区分塌缩与非塌缩。复用 EBReg.constant_implies_zero_dist。 -/
theorem align_loss_collapse_zero {n : ℕ} (z : Fin n → ℝ) (h : EBReg.IsConstant z) :
    EBReg.pairwiseDistSqSum z = 0 := by
  exact EBReg.constant_implies_zero_dist z h

end Uniformity
