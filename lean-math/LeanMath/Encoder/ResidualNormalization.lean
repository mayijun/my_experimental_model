import Mathlib

/-! # C169：Pre-LN / Post-LN 残差块的有限函数边界

只比较退化残差分支为零时的两个函数：

* Pre-LN：`x + 0 = x`；
* Post-LN：`LN(x + 0) = LN(x)`。

这里用“减去有限维特征均值”表示 LayerNorm 的中心化，不形式化方差除法、
仿射参数、epsilon、真实张量核、autograd 或训练动态。定理只证明两种结构在
退化点不恒等，不证明 Post-LN 更稳定、秩更高、梯度更好或跨模态收益。
-/

namespace ResidualNormalization

open BigOperators

noncomputable section

variable {d : ℕ} [NeZero d]

/-- 有限特征维的均值；`d>0` 由 `NeZero d` 保证。 -/
def featureMean (x : Fin d → ℝ) : ℝ :=
  (∑ j, x j) / d

/-- 仅保留 LayerNorm 的特征维中心化，不含标准差与仿射变换。 -/
def centered (x : Fin d → ℝ) (j : Fin d) : ℝ :=
  x j - featureMean x

/-- 两个子层均为零的退化 Pre-LN 残差块。 -/
def preLNZero (x : Fin d → ℝ) : Fin d → ℝ :=
  fun j => x j + 0

/-- 两个子层均为零的退化 Post-LN 残差块；最终归一化不可省略。 -/
def postLNZero (x : Fin d → ℝ) : Fin d → ℝ :=
  centered (fun j => x j + 0)

theorem preLNZero_eq_id (x : Fin d → ℝ) : preLNZero x = x := by
  funext j
  simp [preLNZero]

theorem postLNZero_sum_zero (x : Fin d → ℝ) :
    ∑ j, postLNZero x j = 0 := by
  have hd : (d : ℝ) ≠ 0 := by exact_mod_cast (NeZero.ne d)
  unfold postLNZero centered
  simp only [add_zero]
  rw [Finset.sum_sub_distrib]
  have hconst : ∑ _j : Fin d, featureMean x = (d : ℝ) * featureMean x := by
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul]
  rw [hconst]
  unfold featureMean
  field_simp [hd]
  ring

/-- 常数输入的特征均值就是该常数，因此中心化后的退化 Post-LN 为零。 -/
theorem postLNZero_constant (u : ℝ) :
    postLNZero (fun _j : Fin d => u) = 0 := by
  have hd : (d : ℝ) ≠ 0 := by exact_mod_cast (NeZero.ne d)
  funext j
  unfold postLNZero centered featureMean
  simp only [add_zero]
  have hsum : ∑ _k : Fin d, u = (d : ℝ) * u := by
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul]
  rw [hsum]
  field_simp [hd]
  simp

/-- 非零常数见证两种退化结构不相等；不声称所有非恒定输入都不同。 -/
theorem preLNZero_ne_postLNZero_on_nonzero_constant
    (u : ℝ) (hu : u ≠ 0) (j : Fin d) :
    preLNZero (fun _k : Fin d => u) j ≠
      postLNZero (fun _k : Fin d => u) j := by
  rw [preLNZero_eq_id, postLNZero_constant]
  simpa using hu

/-- d=2、x=(1,0) 的显式值：Pre-LN 保留 (1,0)，Post-LN 中心化得到 (1/2,-1/2)。 -/
theorem two_dim_witness :
    preLNZero (d := 2) (fun j => if j = 0 then 1 else 0) 0 = 1 ∧
    postLNZero (d := 2) (fun j => if j = 0 then 1 else 0) 0 = 1 / 2 ∧
    postLNZero (d := 2) (fun j => if j = 0 then 1 else 0) 1 = -(1 / 2) := by
  constructor
  · simp [preLNZero]
  · constructor
    · norm_num [postLNZero, centered, featureMean, Fin.sum_univ_two]
    · norm_num [postLNZero, centered, featureMean, Fin.sum_univ_two]

end

end ResidualNormalization
