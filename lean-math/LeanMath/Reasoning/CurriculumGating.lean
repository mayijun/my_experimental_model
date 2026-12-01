/-
# 课程门控可致总损上升而所有分量下降（loss U 型回升的代数根因）

经验现象（jepa_scratch_fix2b，3B，step 62→252）：`loss_ema` 从极小点 4.080 回升到 6.464
（Δ = +2.385），但**所有分项 EMA 在同一窗口都下降**（按固定基权加权和 Δ = −3.978）。
若总损 = Σ w_i · g_i(t) · c_i(t)（w_i 基权、g_i(t) 课程门控、c_i(t) 分量），则分量 c_i 全降
而总损升的唯一可能是某些有效权重 g_i(t) 上升了足够多。本文件把这条推理形式化（纯 ℝ 代数）：

1. `single_term_gate_rise_beats_term_fall`：单项见证——分量下降、门控上升，门控加权贡献
   仍可上升（c: 2→1，g: 1→3，贡献 2→3）。
2. `gate_must_rise_when_contribution_rises_under_falling_term`：必要性——若 c_lo>0、
   分量不增、但贡献上升，则门控必严格上升。即「分量全降 + 总损升」⟹ 必有门控升。
3. `two_term_falling_terms_rising_gates_yield_rising_sum`：两项见证（取自实测
   recon_txt/cross_txt 分量与 PAC new_gate 0.06→0.48）——两项分量都降、两项门控都升，
   加权和严格上升。形式化「分量全降 + 门控升 ⟹ 总损可升」。

对应 math.md §3.4.2 课程门控；经验分解见 dev/analyze_scratch_log.py（实测加权和 −3.98 vs
总损 +2.39，差额 6.37 全部来自 PAC new_gate / psi 门控 ramp / align_w warmup）。
-/

import Mathlib

namespace CurriculumGating

/-- 单项见证：分量 c 下降（c_hi ≤ c_lo）、门控 g 上升（g_lo ≤ g_hi），但门控加权贡献
    g·c 上升。数值：c_lo=2, c_hi=1（c 降），g_lo=1, g_hi=3（g 升），贡献 2→3（升）。 -/
theorem single_term_gate_rise_beats_term_fall :
    ∃ (c_lo c_hi g_lo g_hi : ℝ), c_hi ≤ c_lo ∧ g_lo ≤ g_hi ∧ g_lo * c_lo < g_hi * c_hi := by
  refine' ⟨2, 1, 1, 3, ?_, ?_, ?_⟩ <;> norm_num

/-- 必要性：若 c_lo > 0 且分量不增（c_hi ≤ c_lo），但门控加权贡献上升
    （g_lo·c_lo < g_hi·c_hi），则门控必严格上升（g_lo < g_hi）。

    含义：「所有分量下降、总损却上升」时，差额只能来自某些有效权重（门控）的上升——
    排除了「某个分量发散」的可能（那会使该分量上升，与分量全降矛盾）。 -/
theorem gate_must_rise_when_contribution_rises_under_falling_term
    (c_lo c_hi g_lo g_hi : ℝ) (_hc_pos : 0 < c_lo) (hc_hi_nonneg : 0 ≤ c_hi)
    (hg_nonneg : 0 ≤ g_lo) (h_term : c_hi ≤ c_lo)
    (h_contrib : g_lo * c_lo < g_hi * c_hi) : g_lo < g_hi := by
  by_contra h
  have hge : g_hi ≤ g_lo := by linarith
  have h1 : g_hi * c_hi ≤ g_lo * c_hi :=
    mul_le_mul_of_nonneg_right hge hc_hi_nonneg
  have h2 : g_lo * c_hi ≤ g_lo * c_lo :=
    mul_le_mul_of_nonneg_left h_term hg_nonneg
  have hcontr : g_hi * c_hi ≤ g_lo * c_lo := le_trans h1 h2
  linarith

/-- 两项见证（取自 jepa_scratch_fix2b 实测）：两项分量都下降、两项门控都上升，
    但门控加权和严格上升。
      项1（recon_txt 量级）：c 6.4→4.6（降），g 0.06→0.48（升 ×8）
      项2（cross_txt 量级）：c 6.6→5.6（降），g 0.06→0.48（升 ×8）
    加权和：(0.06·6.4 + 0.06·6.6)=0.780 → (0.48·4.6 + 0.48·5.6)=4.896，升 +4.116，
    而两项 c 均下降。形式化「分量全降 + 门控升 ⟹ 总损可升」。 -/
theorem two_term_falling_terms_rising_gates_yield_rising_sum :
    (46 : ℝ) / 10 ≤ (64 : ℝ) / 10 ∧
    (56 : ℝ) / 10 ≤ (66 : ℝ) / 10 ∧
    (6 : ℝ) / 100 ≤ (48 : ℝ) / 100 ∧
    (6 : ℝ) / 100 * ((64 : ℝ) / 10) + (6 : ℝ) / 100 * ((66 : ℝ) / 10) <
      (48 : ℝ) / 100 * ((46 : ℝ) / 10) + (48 : ℝ) / 100 * ((56 : ℝ) / 10) := by
  norm_num

end CurriculumGating
