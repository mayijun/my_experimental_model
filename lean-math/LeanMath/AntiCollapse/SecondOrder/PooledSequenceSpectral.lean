import Mathlib
import LeanMath.AntiCollapse.SecondOrder.PositionPooledSpectral
import LeanMath.AntiCollapse.Spectral.MinimumParticipationRatio

/-! # C103：等权序列均值的 PR 谱势边界

每个 `m g` 是一条有效序列的 masked mean。这里把它们视为任意 `G` 个等权
观测，直接复用位置行 Gram 的秩界；它不是按 token 数加权的 `C_B`。

只覆盖有限实数行向量、秩上界和已有 PR 代数的实例化。不证明 masked mean
的真实实现、autograd、前缀窗口梯度、DDP、优化、语义配对或训练收益。
-/

namespace PooledSequenceSpectral

open Matrix

noncomputable section

/-- `C_P = Σ_g (m_g-μ)(m_g-μ)ᵀ` 的未缩放 Gram；等权，不乘 token 数。 -/
def gram {G d : ℕ} (m : Fin G → Fin d → ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  PositionPooledSpectral.positionGram m

/-- 非空 G 个等权均值的中心化 Gram 至多 `min d (G-1)`。 -/
theorem gram_rank_le_min {G d : ℕ} (m : Fin G → Fin d → ℝ) (hG : 0 < G) :
    Matrix.rank (gram m) ≤ min d (G - 1) := by
  simpa [gram, min_comm] using
    PositionPooledSpectral.positionGram_rank_le_min m hG

/-- B=1/g=4 的第四个前缀至多有四个序列均值，故秩至多 3，而不是 d。 -/
theorem gram_rank_le_three_of_four {d : ℕ} (m : Fin 4 → Fin d → ℝ) :
    Matrix.rank (gram m) ≤ 3 := by
  have h := gram_rank_le_min m (by norm_num)
  exact h.trans (min_le_right d 3)

/-- 严格 B=1/g=1 时 G=1，`r=min d (G-1)=0`，实现必须在计算 1/r 前旁路。 -/
theorem effectiveRank_one_microbatch (d : ℕ) : min d (1 - 1) = 0 := by
  simp

/-- 正迹非负谱下，PR 铰链为零当且仅当 `r ≤ PR`。直接复用已证代数。 -/
theorem pr_loss_eq_zero_iff {d : ℕ} (r : ℝ) (hr : 0 < r)
    (lam : Fin d → ℝ) (hT : 0 < MinimumParticipationRatio.T lam) :
    MinimumParticipationRatio.loss r lam = 0 ↔
      r ≤ MinimumParticipationRatio.participationRatio lam := by
  exact MinimumParticipationRatio.loss_eq_zero_iff_pr_ge r hr lam hT

/-- PR 损失对整体正缩放不变；不平移/归一化特征值为 1。 -/
theorem pr_loss_scale_invariant {d : ℕ} (r c : ℝ) (hc : 0 < c)
    (lam : Fin d → ℝ) :
    MinimumParticipationRatio.loss r (fun i => c * lam i)
      = MinimumParticipationRatio.loss r lam := by
  exact MinimumParticipationRatio.loss_scale_invariant r c hc lam

end

end PooledSequenceSpectral
