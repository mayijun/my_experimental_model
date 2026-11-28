/-
IConE（batch 无关防塌缩）与本架构适配（math.md §2.2.9 之外的 2026 新方法）

IConE（arXiv:2603.15263）把「多视图一致性」（编码器空间）与「防塌缩」（全局可学习
anchor 表空间）解耦：anchor 表按实例 ID 索引、可学习、施加显式多样性目标（超球面排斥），
编码器只做吸引力（视图一致性 + 与自身 anchor 对齐），从而防塌缩不依赖 batch 统计，
可稳定工作到 batch=1。

本架构（多模态 JEPA，3B 档）的适配结论：instance-level anchor 表是 O(N×d) 参数（ImageNet
级 N=1.28M × d=768 ≈ 10 亿参数 ≈ 4GB bf16），在 3B 多模态规模下显存不现实。故「更优方案」
是取其数学本质——超球面均匀性排斥——退化为**无参数均匀性损失**（O(B²) batch 内两两排斥，
或 EMA 累积全局统计），复用本架构已有的冻结锚点 f₀（anchor_image/anchor_text，§2.2.4(d)）
作锚，不引入新参数表。

本文件形式化三条命题（纯 ℝ 代数，不依赖测度论）：
  1. anchor 表塌缩 ⟹ 多样性距离平方和 = 0；
  2. 存在一对不同实例 ⟹ 多样性距离平方和 > 0（多样性惩罚排除塌缩）；
  3. instance anchor 表参数 O(N×d) 严格大于无参数均匀性 O(1)（退化的显存论据）。
-/

import Mathlib

namespace IConE

/-- anchor 表：N 个实例 × d 维嵌入（IConE 的全局可学习辅助嵌入）。 -/
abbrev AnchorTable (n d : ℕ) := Fin n → Fin d → ℝ

/-- anchor 表塌缩：所有实例的嵌入完全相同（平凡解，等价于所有样本坍为一点）。 -/
def IsCollapsed {n d : ℕ} (E : AnchorTable n d) : Prop :=
  ∀ i j : Fin n, E i = E j

/-- anchor 多样性距离平方和：Σ_{i,j,k} (E_{i,k} - E_{j,k})²。
    越大越铺开（超球面排斥的欧氏代理），塌缩时恰为 0。 -/
def diversityDistSq {n d : ℕ} (E : AnchorTable n d) : ℝ :=
  ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin d, (E i k - E j k)^2

/-- 塌缩 ⟹ 多样性距离平方和 = 0。 -/
theorem collapsed_implies_zero_diversity {n d : ℕ} (E : AnchorTable n d) (h : IsCollapsed E) :
    diversityDistSq E = 0 := by
  unfold diversityDistSq
  apply Finset.sum_eq_zero; intro i _
  apply Finset.sum_eq_zero; intro j _
  apply Finset.sum_eq_zero; intro k _
  have heq : E i k = E j k := congrFun (h i j) k
  rw [heq]
  simp

/-- 存在一对不同实例 ⟹ 多样性距离平方和 > 0。
    与 collapsed_implies_zero_diversity 合起来：多样性度量在塌缩时恰为 0、非塌缩时严格
    为正，故「最大化多样性（或最小化其负）」构造上排除 anchor 表塌缩——这正是 IConE
    把防塌缩从 batch 统计搬到数据集级 anchor 表、又不依赖 batch 大小的数学根基。 -/
theorem distinct_anchor_implies_pos_diversity {n d : ℕ} (E : AnchorTable n d)
    (h : ∃ i j : Fin n, E i ≠ E j) :
    0 < diversityDistSq E := by
  unfold diversityDistSq
  rcases h with ⟨i, j, hij⟩
  -- E i ≠ E j ⟹ ∃ k, E i k ≠ E j k（函数不等 ⟹ 存在某维不等）
  have hk : ∃ k : Fin d, E i k ≠ E j k := by
    by_contra hnot
    have hall : ∀ k : Fin d, E i k = E j k := by
      intro k
      by_contra hk
      exact hnot ⟨k, hk⟩
    have heq : E i = E j := funext hall
    exact hij heq
  rcases hk with ⟨k, hk⟩
  have hpos : 0 < (E i k - E j k)^2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hk)
  have hin : (E i k - E j k)^2 ≤ ∑ k' : Fin d, (E i k' - E j k')^2 := by
    exact Finset.single_le_sum (fun k' _ => sq_nonneg (E i k' - E j k')) (Finset.mem_univ k)
  have hmid : (∑ k' : Fin d, (E i k' - E j k')^2) ≤
      ∑ j' : Fin n, ∑ k' : Fin d, (E i k' - E j' k')^2 := by
    exact Finset.single_le_sum
      (fun j' _ => Finset.sum_nonneg (fun k' _ => sq_nonneg (E i k' - E j' k')))
      (Finset.mem_univ j)
  have houter : (∑ j' : Fin n, ∑ k' : Fin d, (E i k' - E j' k')^2) ≤
      ∑ i' : Fin n, ∑ j' : Fin n, ∑ k' : Fin d, (E i' k' - E j' k')^2 := by
    exact Finset.single_le_sum
      (fun i' _ => Finset.sum_nonneg
        (fun j' _ => Finset.sum_nonneg (fun k' _ => sq_nonneg (E i' k' - E j' k'))))
      (Finset.mem_univ i)
  exact lt_of_lt_of_le hpos (le_trans hin (le_trans hmid houter))

/-- instance-level anchor 表参数量 = n × d。 -/
def anchorTableParams (n d : ℕ) : ℕ := n * d

/-- 无参数均匀性损失的参数量 = 0（纯损失项，不引入可学习参数）。 -/
def uniformityParams : ℕ := 0

/-- instance-level anchor 表参数严格大于无参数均匀性（n>0, d>0）。
    这是本架构「更优方案」的显存论据：instance 表 O(N×d) 在 3B 档显存不现实，退化为
    无参数均匀性损失（或复用冻结 f₀ 锚）可在不引入新参数表的前提下取得同源反塌缩收益。 -/
theorem anchor_table_params_gt_uniformity (n d : ℕ) (hn : 0 < n) (hd : 0 < d) :
    uniformityParams < anchorTableParams n d := by
  unfold anchorTableParams uniformityParams
  exact Nat.mul_pos hn hd

end IConE
