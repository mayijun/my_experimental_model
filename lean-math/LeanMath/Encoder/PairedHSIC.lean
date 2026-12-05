import Mathlib

/-!
# 配对 HSIC：小样本窗口的有限代数边界

对应 `math/dev.md §2.2.14.19` 的配对统计候选。这里只证明 2 对样本的
中心化核迹恒等式和基本零集，不证明 HSIC 的总体估计性质、特征核完备性、
语义对齐、配对置换必然更差、编码器参数梯度非零或训练收敛。

对两组一维标量核值 `k12`、`l12`，假设 `k11=k22=l11=l22=1`。
`G=2` 的经验中心化 Gram 可写成 `[[a,-a],[-a,a]]`，其中
`a=(1-k12)/2`，`b=(1-l12)/2`，故 `tr(Kc Lc)=4ab=(1-k12)(1-l12)`。
除以 `(G-1)^2=1` 后得到下面的 `hsic2`。
-/

namespace PairedHSIC

/-- 两对样本、对角核均为 1 时的经验 HSIC（分母 `(G-1)^2=1`）。 -/
noncomputable def hsic2 (k12 l12 : ℝ) : ℝ :=
  (1 - k12) * (1 - l12)

/-- **H1（G=2 闭式）**：与 `tr(Kc Lc)/(G-1)^2` 的代数形式一致。 -/
theorem hsic2_eq_trace (k12 l12 : ℝ) :
    hsic2 k12 l12 = 4 * ((1 - k12) / 2) * ((1 - l12) / 2) := by
  unfold hsic2
  ring

/-- 核相似度不超过 1 时 HSIC 非负。RBF 或余弦核在相应归一化下满足该前提；
这里不替任意核证明 `k12≤1`。 -/
theorem hsic2_nonneg {k12 l12 : ℝ} (hk : k12 ≤ 1) (hl : l12 ≤ 1) :
    0 ≤ hsic2 k12 l12 := by
  unfold hsic2
  positivity

/-- **H2（零集边界）**：只要一侧两点核相似度为 1，HSIC 就为 0。
因此任一模态的窗口内表示相同（在该核意义下）都会使该统计量为零；
它不能单独排除单侧塌缩。 -/
theorem hsic2_zero_if_left_eq_one (l12 : ℝ) : hsic2 1 l12 = 0 := by
  norm_num [hsic2]

theorem hsic2_zero_if_right_eq_one (k12 : ℝ) : hsic2 k12 1 = 0 := by
  norm_num [hsic2]

/-- 两侧核相似度都严格小于 1 时，HSIC 严格为正。
这仍不是参数梯度或语义信息的结论。 -/
theorem hsic2_pos_of_both_lt_one {k12 l12 : ℝ}
    (hk : k12 < 1) (hl : l12 < 1) : 0 < hsic2 k12 l12 := by
  unfold hsic2
  positivity

/-- **H3（置换反例边界）**：仅知道错误配对的核相似度 `k_perm/l_perm` 更大，
不能逐对推出 HSIC 更小；需要比较具体数值。这里给出一个构造：
正确 `(k12,l12)=(1,0)` 得 0，错误 `(0,0)` 得 1。 -/
theorem permuted_can_have_larger_hsic :
    ∃ k12 l12 kp lp : ℝ, hsic2 k12 l12 < hsic2 kp lp := by
  refine ⟨1, 0, 0, 0, ?_⟩
  norm_num [hsic2]

end PairedHSIC
