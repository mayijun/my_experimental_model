/-
反塌缩逃逸损失（math.md §2.2.8「反塌缩逃逸损失：onset-gated hinge」）的形式化验证。

代数根因（已由 LowVarianceEquilibrium 证明）：
  · gauss G(σ)=(σ²−1)² 在塌缩点 σ=0 处导数为 0（gauss_deriv_zero_at_collapse），
    故调大 gauss 权重无法在塌缩点产生逃逸梯度（「放大零仍为零」）；
  · relu hinge varPenalty=relu(1−σ) 在 σ=0 处导数 = −1（varPenalty_deriv_at_collapse），
    是有效逃逸方向，但全局提升其权重需 ≈1560× 才能追平对齐主导（var_needs_huge_weight），
    会毁掉健康区对齐——「1560× 陷阱」。

本文件证明逃逸损失 L_esc(σ) = w·lam·relu(τ−σ) 的三条核心性质，论证它如何绕开陷阱：
  1. P_esc.1 塌缩点非零逃逸梯度：w>0 ∧ lam>0 时，L_esc 在 σ=0 处导数 = −w·lam < 0 ≠ 0
     （对比 gauss 的 = 0）。故 onset 门控把 lam 拉起时产生真实逃逸力。
  2. P_esc.2 健康点零贡献：σ ≥ τ 时 L_esc ≡ 0 且导数为 0——在健康流形上恒等惰性，
     因此 w 可取很大却不扰动对齐不动点（绕开 1560× 陷阱的关键）。
  3. P_esc.3 门控/权重关闭时完全旁路：lam=0 或 w=0 时 L_esc ≡ 0，逐字等价未启用。

1/d 的均值因子是正系数，不影响零点与导数符号，故逐维核心性质先在标量层证明，
再给出有限维聚合（逐维均值）的塌缩分离结果：全塌缩向量处严格正、全健康向量处为 0。

全部自由参数（w, τ, lam 及阈值取值）在 math.md 中标为〔设计断言〕；本文件只验证
结构安全性质，不绑定具体数值。无新增公理、无未证填充。
-/

import Mathlib
import LeanMath.AntiCollapse.SecondOrder.AntiCollapse
import LeanMath.AntiCollapse.SecondOrder.LowVarianceEquilibrium

open AntiCollapse DistributionReg BigOperators
open scoped Topology

namespace EscapeLoss

/-! ## 标量核心：单维逃逸 hinge -/

/-- 逐维逃逸 hinge：w·lam·relu(τ−σ)。σ 为某一维的标准差，τ>0 目标阈值，
    w≥0 权重，lam≥0 onset 门控。对应 math.md P_esc.1/P_esc.2/P_esc.3。 -/
def escapeLoss (w τ lam : ℝ) (σ : ℝ) : ℝ := w * lam * relu (τ - σ)

/-- 在塌缩点邻域 |σ|<τ 内，τ−σ>0，故 relu(τ−σ)=τ−σ。 -/
lemma escape_eq_near_collapse (τ : ℝ) (_hτ : 0 < τ) :
    ∀ σ : ℝ, σ ∈ Metric.ball (0 : ℝ) τ → relu (τ - σ) = τ - σ := by
  intro σ hσin
  have hσabs : |σ| < τ := by simpa [Metric.mem_ball, Real.dist_eq, sub_zero] using hσin
  have h1pos : 0 < τ - σ := by linarith [abs_lt.mp hσabs]
  unfold relu
  rw [max_eq_left (le_of_lt h1pos)]

/-- **P_esc.1（塌缩点非零逃逸梯度）**：τ>0 时，escapeLoss 在 σ=0 处导数 = −w·lam。
    当 w>0 且 lam>0 时该值 < 0 ≠ 0，与 gauss 在 0 处导数 = 0 形成对照
    （LowVarianceEquilibrium.gauss_deriv_zero_at_collapse）。 -/
theorem escape_deriv_at_collapse (w τ lam : ℝ) (hτ : 0 < τ) :
    HasDerivAt (escapeLoss w τ lam) (-(w * lam)) 0 := by
  have h1 : HasDerivAt (fun σ : ℝ => w * lam * (τ - σ)) (-(w * lam)) 0 := by
    convert ((hasDerivAt_const (0 : ℝ) τ).sub (hasDerivAt_id (0 : ℝ))).const_mul (w * lam) using 1
    · funext σ; simp
    · ring
  have heq : ∀ᶠ σ in 𝓝 (0 : ℝ), escapeLoss w τ lam σ = w * lam * (τ - σ) := by
    have hball : Metric.ball (0 : ℝ) τ ∈ 𝓝 (0 : ℝ) := Metric.ball_mem_nhds 0 hτ
    filter_upwards [hball] with σ hσ
    unfold escapeLoss
    rw [escape_eq_near_collapse τ hτ σ hσ]
  exact h1.congr_of_eventuallyEq heq

/-- 当 w>0 且 lam>0 时，塌缩点导数严格为负（非零逃逸方向成立）。 -/
theorem escape_deriv_neg_at_collapse (w τ lam : ℝ) (hτ : 0 < τ)
    (hw : 0 < w) (hlam : 0 < lam) : deriv (escapeLoss w τ lam) 0 < 0 := by
  have hd : HasDerivAt (escapeLoss w τ lam) (-(w * lam)) 0 := escape_deriv_at_collapse w τ lam hτ
  have hder : deriv (escapeLoss w τ lam) 0 = -(w * lam) := hd.deriv
  rw [hder]
  have hpos : 0 < w * lam := mul_pos hw hlam
  exact neg_neg_of_pos hpos

/-- **P_esc.2（健康点零贡献）**：σ ≥ τ 时 relu(τ−σ)=0 ⇒ L_esc ≡ 0。
    故在健康流形上逃逸损失恒等惰性，不依赖 w 的大小。 -/
theorem escape_zero_when_healthy (w τ lam σ : ℝ) (h : τ ≤ σ) :
    escapeLoss w τ lam σ = 0 := by
  have hnonpos : τ - σ ≤ 0 := by linarith
  have hrelu : relu (τ - σ) = 0 := by
    unfold relu
    rw [max_eq_right hnonpos]
  unfold escapeLoss
  rw [hrelu]
  ring

/-- 健康点导数为零：σ > τ 时 escapeLoss 在 σ 的某邻域内恒为 0，故导数为 0。
    即逃逸损失在健康流形上既无值贡献也无梯度贡献。 -/
theorem escape_deriv_zero_when_healthy (w τ lam : ℝ) (_hτ : 0 < τ) (σ : ℝ) (h : τ < σ) :
    HasDerivAt (escapeLoss w τ lam) 0 σ := by
  have hr : 0 < σ - τ := by linarith
  have hnbhd : Metric.ball σ (σ - τ) ∈ 𝓝 σ := Metric.ball_mem_nhds σ hr
  have heq : ∀ᶠ x in 𝓝 σ, escapeLoss w τ lam x = 0 := by
    filter_upwards [hnbhd] with x hx
    have hxabs : |x - σ| < σ - τ := by simpa [Metric.mem_ball, Real.dist_eq] using hx
    have hgt : τ < x := by linarith [abs_lt.mp hxabs]
    exact escape_zero_when_healthy w τ lam x (le_of_lt hgt)
  exact (hasDerivAt_const σ (0 : ℝ)).congr_of_eventuallyEq heq

/-- **P_esc.3a（门控关闭旁路）**：lam=0 ⇒ L_esc ≡ 0（任意 σ），逐字等价未启用。 -/
theorem escape_inert_when_gate_off (w τ : ℝ) (lam : ℝ) (σ : ℝ) (hlam : lam = 0) :
    escapeLoss w τ lam σ = 0 := by
  unfold escapeLoss
  rw [hlam]
  ring

/-- **P_esc.3b（权重关闭旁路）**：w=0 ⇒ L_esc ≡ 0（任意 σ）。 -/
theorem escape_inert_when_weight_off (τ lam σ : ℝ) (w : ℝ) (hw : w = 0) :
    escapeLoss w τ lam σ = 0 := by
  unfold escapeLoss
  rw [hw]
  ring

/-! ## 有限维聚合：逐维均值的塌缩分离 -/

/-- 逐维均值逃逸损失：w·lam·(1/d)·Σ_j relu(τ−σ_j)。d=0 时和为空、值为 0。 -/
noncomputable def escapeLossMean (w τ lam : ℝ) {d : ℕ} (σ : Fin d → ℝ) : ℝ :=
    w * lam * (∑ j : Fin d, relu (τ - σ j)) / (d : ℝ)

/-- 健康点零贡献的聚合形式：w>0 ∧ lam>0 ∧ τ>0 时，聚合损失为 0 当且仅当**所有**维度
    σ_j ≥ τ（任一维落入塌缩盆地 σ_j<τ 都会使损失严格为正）。 -/
theorem escapeMean_zero_iff_healthy (w τ lam : ℝ) (hw : 0 < w) (hlam : 0 < lam)
    (_hτ : 0 < τ) {d : ℕ} (σ : Fin d → ℝ) :
    escapeLossMean w τ lam σ = 0 ↔ ∀ j : Fin d, τ ≤ σ j := by
  have hwl : 0 < w * lam := mul_pos hw hlam
  have hnonneg : ∀ j : Fin d, 0 ≤ relu (τ - σ j) := by
    intro j
    unfold relu
    exact le_max_right (τ - σ j) 0
  have hequiv : ∀ j : Fin d, relu (τ - σ j) = 0 ↔ τ ≤ σ j := by
    intro j
    have h1 : relu (τ - σ j) = 0 ↔ τ - σ j ≤ 0 := by simp [relu]
    have h2 : τ - σ j ≤ 0 ↔ τ ≤ σ j := by constructor <;> intro h <;> linarith
    exact h1.trans h2
  have hsum : (∑ j : Fin d, relu (τ - σ j)) = 0 ↔ ∀ j : Fin d, τ ≤ σ j := by
    rw [Finset.sum_eq_zero_iff_of_nonneg (fun j _ => hnonneg j)]
    simp [Finset.mem_univ, hequiv]
  by_cases hd : d = 0
  · subst hd
    simp [escapeLossMean]
  · have hdpos : 0 < d := Nat.pos_of_ne_zero hd
    have hdne : (d : ℝ) ≠ 0 := by exact_mod_cast hdpos.ne'
    rw [escapeLossMean, mul_div_assoc]
    have h1 : (w * lam) * ((∑ j : Fin d, relu (τ - σ j)) / (d : ℝ)) = 0 ↔
        (∑ j : Fin d, relu (τ - σ j)) = 0 := by
      rw [mul_eq_zero]
      simp [hwl.ne', hdne]
    constructor
    · intro h; exact hsum.mp (h1.mp h)
    · intro h; exact h1.mpr (hsum.mpr h)

/-- 全塌缩向量（所有 σ_j=0）处聚合损失严格为正（w,lam,τ>0, d>0），与全健康向量处 = 0
    形成塌缩分离：逃逸损失能区分塌缩态与健康态，且在健康态恒等惰性。 -/
theorem escapeMean_positive_at_collapse (w τ lam : ℝ) (hw : 0 < w) (hlam : 0 < lam)
    (hτ : 0 < τ) (d : ℕ) (hd : 0 < d) :
    0 < escapeLossMean w τ lam (fun _ : Fin d => (0 : ℝ)) := by
  have hdne : (d : ℝ) ≠ 0 := by exact_mod_cast hd.ne'
  have hrelu : ∀ j : Fin d, relu (τ - (0 : ℝ)) = τ := by
    intro j
    have hsub : τ - (0 : ℝ) = τ := by ring
    rw [hsub]
    have hpos : (0 : ℝ) ≤ τ := le_of_lt hτ
    unfold relu
    rw [max_eq_left hpos]
  have hsum : (∑ j : Fin d, relu (τ - (0 : ℝ))) = (d : ℝ) * τ := by
    rw [Finset.sum_congr rfl (fun j _ => hrelu j), Finset.sum_const]
    rw [Finset.card_univ, Fintype.card_fin]
    simp
  rw [escapeLossMean, hsum]
  have hcancel : (d : ℝ) * τ / (d : ℝ) = τ := by
    field_simp [hdne]
  rw [mul_div_assoc, hcancel]
  exact mul_pos (mul_pos hw hlam) hτ

end EscapeLoss
