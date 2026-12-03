/-
# 指标动态门控的安全性质（S1→S3 推进判据）

math.md §3.4.2「指标动态门控（落地实现）」把课程 S1→S3 的推进从固定步数比例改为指标门控：

    advance_S3(t)  :=  (drift_t < ε)  ∨  (t ≥ t_max)
    before_S3(t)   :=  ¬ advance_S3(t)

其中 drift_t = ‖EMA(Z_tgt, t) − EMA(Z_tgt, t−w)‖ 是目标编码器输出质心在滑窗 w 内的漂移
（Curriculum 定理 1「目标漂移 ⟹ 最优解不收敛」的可计算有限差分近似），ε 是平稳阈值，
t_max 是有界回退上界（curriculum_max_s1_frac，默认 0.6）。

本文件形式化该门控规则的两条安全性质（纯 ℝ / 命题逻辑，证明闭合（无未证明占位、无新增公理））：

1. `no_advance_when_nonstationary`：drift ≥ ε 且 t < t_max ⟹ ¬ advance——
   判据不满足（Z_tgt 非平稳）且未到回退上界时，门控绝不开启 S3。
   这是定理 5（four_stage_chain_nonstationary_breaks_downstream：上游非平稳 ⟹ 下游不适定）
   的必要性方向在调度层的具体体现：非平稳时 Ψ 改端（其最优解随 Z_tgt 漂移，见
   Curriculum.psi_change_not_cauchy_of_target_drifts）不被训练。

2. `eventually_advances`：t ≥ t_max ⟹ advance——有界回退保证 S1 不会无限停留，
   训练必然前进到 S3，避免门控判据因数值噪声永不满足而卡死。

并给出门控的充要刻画 `not_advance_iff_nonstationary_and_before_max`：不推进当且仅当
（非平稳 且 未到回退上界）。

〔设计断言，未形式化〕ε、w、t_max 的具体取值依赖表征尺度与 batch 噪声，由 tiny/CPU
冒烟标定，见 math.md §3.4.2 与 model/config.py 默认值。定理 1–5 只保证「漂移 ≥ δ ⟹
不收敛」的必要性，不给出足以判定平稳的 δ 上界。
-/

import Mathlib

namespace CurriculumDynamicGating

/-- 动态门控的推进判据：Z_tgt 漂移低于阈值 ε（已平稳），或训练进度到回退上界 t_max。 -/
def advance (drift t ε t_max : ℝ) : Prop := drift < ε ∨ t ≥ t_max

/-- 不误推进：非平稳（drift ≥ ε）且未到回退上界（t < t_max）时，门控绝不推进。
    即 ¬(drift < ε) ∧ ¬(t ≥ t_max) → ¬ advance。这是 De Morgan：两个析取支都不成立时，
    析取式不成立。调度含义：定理 5 的必要性方向（上游非平稳 ⟹ 下游不适定）得到遵守——
    非平稳时下游目标（Ψ 改端）不开启训练。 -/
theorem no_advance_when_nonstationary
    (drift t ε t_max : ℝ)
    (h_nonstationary : ¬(drift < ε))
    (h_before_max : ¬(t ≥ t_max)) :
    ¬ advance drift t ε t_max := by
  intro h
  rcases h with (h_drift | h_t)
  · exact h_nonstationary h_drift
  · exact h_before_max h_t

/-- 前进性：到达回退上界（t ≥ t_max）时强制推进，保证 S1 不会无限停留。
    即第二个析取支成立 ⟹ 析取式成立。调度含义：即便 drift 因数值噪声始终 ≥ ε，
    训练也不会卡死在 S1，与固定比例课程一样必然前进到 S3。 -/
theorem eventually_advances
    (drift t ε t_max : ℝ)
    (h : t ≥ t_max) :
    advance drift t ε t_max := by
  right
  exact h

/-- 充要刻画：门控不推进，当且仅当（非平稳 且 未到回退上界）。
    统一 `no_advance_when_nonstationary` 与其逆否，作为调度器判定 `before_S3` 的
    逻辑依据。 -/
theorem not_advance_iff_nonstationary_and_before_max
    (drift t ε t_max : ℝ) :
    ¬ advance drift t ε t_max ↔ (¬(drift < ε)) ∧ (¬(t ≥ t_max)) := by
  constructor
  · intro h
    exact ⟨fun h1 => h (Or.inl h1), fun h2 => h (Or.inr h2)⟩
  · rintro ⟨h1, h2⟩
    intro h
    rcases h with (h | h)
    · exact h1 h
    · exact h2 h

end CurriculumDynamicGating
