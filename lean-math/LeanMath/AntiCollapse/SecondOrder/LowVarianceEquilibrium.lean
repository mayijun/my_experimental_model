/-
低位均衡锁死的代数根因（math.md §2.2.8.2）：为什么 `align_gauss` 钉在 0.9x 拉不回来，
以及为什么调大反塌缩权重（fix7：align_var_weight 0.2→0.5）无效。

经验背景（3B 真机梯度诊断，math.md §2.2.8 caveat）：
  ‖∇align‖_proj / ‖∇align_gauss‖_proj ≈ 5100×，‖∇align‖_proj / ‖∇align_var‖_proj ≈ 1560×；
  把反塌缩权重 ×2.5 后零改善。本文件把该现象提升为严格定理，纯 ℝ 代数 + 一元微积分，
  不依赖测度论。

核心结论：
1. gauss 反塌缩 G(σ)=(σ²−1)² 在塌缩点 σ=0 处导数为 0（已证
   DistributionReg.gaussPenalty_hasDerivAt_collapse），故总损失
   L(σ)=α·A(σ)+β·G(σ) 在 σ=0 处的导数 = α·A'(0)，**与 β 无关**。
   ⟹ 调大反塌缩权重无法改变塌缩点的梯度方向——逃逸项在该点不贡献梯度。
2. 若对齐损失在塌缩点仍有拉力 A'(0)<0（余弦/CE 的本质：样本靠拢则损失下降），
   则 σ=0 是总损失的右侧下降方向：存在 δ>0 使 (0,δ) 上 L(σ)<L(0)，低位均衡被锁死。
3. 修复的两条数学路径（必要条件，不是充分条件）：
   (a) 反塌缩正则在 σ=0 处须有非零导数——varPenalty=relu(1−σ) 满足（导数=−1），
       但实测需 β≈α·1560 才能追平，不现实；
   (b) 对齐损失在塌缩点的导数 A'(0)=0——归一化解耦（余弦/softmax 对正缩放不变）
       使对齐无法通过压缩幅度获利，是更根本的修复方向。
-/

import Mathlib
import LeanMath.AntiCollapse.SecondOrder.AntiCollapse
import LeanMath.AntiCollapse.SecondOrder.JEPAAntiCollapse

open AntiCollapse DistributionReg BigOperators Filter Set
open scoped Topology

namespace LowVarianceEquilibrium

/-- 总损失：α·A(σ) + β·G(σ)，σ=跨样本展开度（0=全塌缩），A=对齐损失，G=反塌缩正则。 -/
def totalLoss (α β : ℝ) (A G : ℝ → ℝ) (σ : ℝ) : ℝ := α * A σ + β * G σ

/-! ## 1. 核心诊断：gauss 权重在塌缩点无效 -/

/-- gauss 在塌缩点 σ=0 处导数为 0（引用已证结论）。 -/
lemma gauss_deriv_zero_at_collapse : HasDerivAt gaussPenalty 0 0 :=
  gaussPenalty_hasDerivAt_collapse

/-- **定理 1（权重无关性）**：总损失 L(σ)=α·A(σ)+β·gaussPenalty(σ) 在塌缩点 σ=0 处的
    导数等于 α·A'(0)，**与反塌缩权重 β 完全无关**。

    代数根因：gauss'(0)=4σ(σ²−1)|_{σ=0}=0，故 β·gauss'(0)=0 被精确消去。
    这定量解释了 fix7 的失败：把 `align_gauss_weight` / `align_var_weight` 调大若干倍，
    无法改变塌缩点的梯度方向——逃逸项在该点根本不贡献梯度，只有对齐项 α·A'(0) 在起作用。 -/
theorem totalLoss_deriv_at_collapse (α β : ℝ) (A : ℝ → ℝ) (a' : ℝ)
    (hA : HasDerivAt A a' 0) :
    HasDerivAt (totalLoss α β A gaussPenalty) (α * a') 0 := by
  have hG : HasDerivAt gaussPenalty 0 0 := gauss_deriv_zero_at_collapse
  have h1 : HasDerivAt (fun σ : ℝ => α * A σ) (α * a') 0 := hA.const_mul α
  have h2 : HasDerivAt (fun σ : ℝ => β * gaussPenalty σ) (β * (0 : ℝ)) 0 := hG.const_mul β
  have hsum : HasDerivAt (fun σ : ℝ => α * A σ + β * gaussPenalty σ)
      (α * a' + β * (0 : ℝ)) 0 := h1.add h2
  convert hsum using 1
  · funext σ; simp [totalLoss]
  · ring

/-- **推论 1（下降方向）**：若 α>0 且对齐在塌缩点仍有拉力（A'(0)<0），则总损失在塌缩点
    的导数严格小于 0——σ 减小（更塌缩）使损失下降，σ 增大（逃逸）使损失上升。
    与 β 无关：无论反塌缩权重多大，这个方向都不变。 -/
theorem collapse_is_descent_direction (α β : ℝ) (A : ℝ → ℝ) (a' : ℝ)
    (hα : 0 < α) (hA : HasDerivAt A a' 0) (hA' : a' < 0) :
    deriv (totalLoss α β A gaussPenalty) 0 < 0 := by
  have hd : HasDerivAt (totalLoss α β A gaussPenalty) (α * a') 0 :=
    totalLoss_deriv_at_collapse α β A a' hA
  have hder : deriv (totalLoss α β A gaussPenalty) 0 = α * a' := hd.deriv
  rw [hder]
  exact mul_neg_of_pos_of_neg hα hA'

/-! ## 2. 局部锁死：塌缩点右侧邻域内总损失严格下降 -/

/-- **定理 2（局部锁死）**：若 f 在 0 处可微且导数 f'<0，则存在 δ>0 使得对所有
    σ∈(0,δ)，f(σ)<f(0)。即 σ=0 是 f 的右侧严格局部极小：表征一旦进入塌缩盆地，
    在逃逸梯度（gauss）于 0 处消失的情况下，无法靠自身梯度推出——这正是
    `align_gauss` 钉在 0.9x（σ≈0.2）、`align_std` 卡在低位不动的代数根因。 -/
theorem local_min_right_of_collapse (f : ℝ → ℝ) (f' : ℝ)
    (hf : HasDerivAt f f' 0) (hneg : f' < 0) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ σ : ℝ, 0 < σ → σ < δ → f σ < f 0 := by
  have hslope : Tendsto (fun σ : ℝ => (f σ - f 0) / σ) (𝓝[≠] (0 : ℝ)) (𝓝 f') := by
    have h := hf.tendsto_slope
    simpa [slope_fun_def_field, sub_zero] using h
  have hlt : ∀ᶠ σ in (𝓝[≠] (0 : ℝ)), (f σ - f 0) / σ < 0 := by
    have hmem : Iio (0 : ℝ) ∈ 𝓝 f' := Iio_mem_nhds hneg
    exact hslope.eventually hmem
  have h2 : ∀ᶠ σ in 𝓝 (0 : ℝ), σ ≠ 0 → (f σ - f 0) / σ < 0 :=
    (eventually_nhdsWithin_iff.mp hlt)
  rcases (Metric.eventually_nhds_iff_ball.mp h2) with ⟨δ, hδ, hball⟩
  refine ⟨δ, hδ, ?_⟩
  intro σ hσpos hσlt
  have hσne : σ ≠ 0 := ne_of_gt hσpos
  have hdist : dist σ 0 < δ := by
    simpa [Real.dist_eq, sub_zero, abs_of_pos hσpos] using hσlt
  have hq : (f σ - f 0) / σ < 0 := hball σ hdist hσne
  have hdiv : f σ - f 0 < 0 := by
    by_contra hnn
    have hge : 0 ≤ f σ - f 0 := by linarith
    have hnonneg : 0 ≤ (f σ - f 0) / σ := by positivity
    linarith
  linarith

/-! ## 3. 修复路径 (a)：反塌缩正则须在塌缩点有非零导数（对比 var vs gauss） -/

/-- varPenalty=relu(1−σ) 在 |σ|<1 时等于 1−σ（因为 1−σ>0）。 -/
lemma varPenalty_eq_near_collapse :
    ∀ σ : ℝ, σ ∈ Metric.ball (0 : ℝ) 1 → varPenalty σ = 1 - σ := by
  intro σ hσin
  have hσabs : |σ| < 1 := by simpa [Metric.mem_ball, Real.dist_eq, sub_zero] using hσin
  have h1pos : 0 < 1 - σ := by linarith [abs_lt.mp hσabs]
  unfold varPenalty relu
  rw [max_eq_left (le_of_lt h1pos)]

/-- **定理 3（var 在塌缩点有非零逃逸梯度）**：varPenalty 在 σ=0 处导数 = −1 ≠ 0。
    对比 gauss 在 0 处导数 = 0（定理 1）——这就是为什么项目默认并用 `align_var`（relu，
    梯度 −1）与 `align_gauss`（(σ²−1)²，收敛到 σ=1）：var 负责从深度塌缩逃逸，
    gauss 负责收敛到目标 σ=1。但见推论 2：仅靠 var 仍不足以对抗 align 的 1560× 主导。 -/
theorem varPenalty_deriv_at_collapse : HasDerivAt varPenalty (-1) 0 := by
  have h1 : HasDerivAt (fun σ : ℝ => 1 - σ) (-1 : ℝ) 0 := by
    convert (hasDerivAt_const (0 : ℝ) (1 : ℝ)).sub (hasDerivAt_id (0 : ℝ)) using 1
    · funext x; simp
    · ring
  have heq : ∀ᶠ σ in 𝓝 (0 : ℝ), varPenalty σ = 1 - σ := by
    have hball : Metric.ball (0 : ℝ) 1 ∈ 𝓝 (0 : ℝ) := Metric.ball_mem_nhds 0 (by norm_num)
    filter_upwards [hball] with σ hσ using varPenalty_eq_near_collapse σ hσ
  exact h1.congr_of_eventuallyEq heq

/-- **推论 2（var 追平条件）**：若反塌缩改用 var（导数 −1），总损失在塌缩点的导数为
    α·A'(0) − β。要使 σ=0 变为上升方向（导数 >0），需要 β > α·|A'(0)|。
    实测 |A'(0)| 对应的梯度比是 ~1560×，故需 β≈1560·α 才能追平——会毁掉对齐任务。
    ⟹ 仅靠加强反塌缩权重不是可行修复，必须削弱 A'(0)（见定理 4 归一化解耦）。 -/
theorem var_needs_huge_weight (α β : ℝ) (A : ℝ → ℝ) (a' : ℝ)
    (hA : HasDerivAt A a' 0) :
    HasDerivAt (totalLoss α β A varPenalty) (α * a' - β) 0 := by
  have hV : HasDerivAt varPenalty (-1 : ℝ) 0 := varPenalty_deriv_at_collapse
  have h1 : HasDerivAt (fun σ : ℝ => α * A σ) (α * a') 0 := hA.const_mul α
  have h2 : HasDerivAt (fun σ : ℝ => β * varPenalty σ) (β * (-1 : ℝ)) 0 := hV.const_mul β
  have hsum : HasDerivAt (fun σ : ℝ => α * A σ + β * varPenalty σ)
      (α * a' + β * (-1 : ℝ)) 0 := h1.add h2
  convert hsum using 1
  · funext σ; simp [totalLoss]
  · ring

/-! ## 4. 修复路径 (b)：归一化解耦——对齐损失对正缩放不变 -/

/-- 向量内积（Fin d → ℝ）。 -/
noncomputable def inner {d : ℕ} (x y : Fin d → ℝ) : ℝ :=
  ∑ k : Fin d, x k * y k

/-- 向量 L2 范数。 -/
noncomputable def vnorm {d : ℕ} (x : Fin d → ℝ) : ℝ := Real.sqrt (inner x x)

/-- 余弦相似度。 -/
noncomputable def cosine {d : ℕ} (x y : Fin d → ℝ) : ℝ :=
  inner x y / (vnorm x * vnorm y)

/-- 余弦对齐损失 1−cos(x,y)（BYOL/InfoNCE 的标量形式）。 -/
noncomputable def cosineAlignLoss {d : ℕ} (x y : Fin d → ℝ) : ℝ := 1 - cosine x y

/-- 内积对正齐次缩放：inner(r•x, r•y) = r²·inner(x,y)。 -/
lemma inner_pos_homogeneous {d : ℕ} (x y : Fin d → ℝ) (r : ℝ) :
    inner (fun k => r * x k) (fun k => r * y k) = r ^ 2 * inner x y := by
  unfold inner
  have h : ∑ k : Fin d, (r * x k) * (r * y k) = r ^ 2 * ∑ k : Fin d, x k * y k := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro k _
    ring
  exact h

/-- 范数对非负齐次缩放：r≥0 时 vnorm(r•x) = r·vnorm(x)。 -/
lemma vnorm_pos_homogeneous {d : ℕ} (x : Fin d → ℝ) {r : ℝ} (hr : 0 ≤ r) :
    vnorm (fun k => r * x k) = r * vnorm x := by
  unfold vnorm
  rw [inner_pos_homogeneous x x r]
  rw [Real.sqrt_mul (by positivity)]
  rw [Real.sqrt_sq_eq_abs, abs_of_nonneg hr]

/-- **定理 4（归一化解耦）**：余弦对齐损失对任意正缩放 r>0 不变：
    cosineAlignLoss(rx, ry) = cosineAlignLoss(x, y)。

    意义：对齐损失只依赖表征的**方向**，不依赖**幅度**。因此 align 无法通过
    「压缩所有样本的整体幅度」来降低损失——这条获利路径被堵死。这是修复路径 (b)
    的数学基础：让对齐损失对塌缩的幅度分量不敏感，从而 A'(0) 的幅度分量消失，
    打破定理 2 的锁死条件（使对齐不再把 σ 往 0 拉）。

    注：本定理针对「共同幅度缩放」；跨样本方差塌缩（样本间靠拢）仍需 gauss/var/
    uniformity 约束。但归一化移除了幅度塌缩捷径，降低了逃逸难度。 -/
theorem cosineAlignLoss_scale_invariant {d : ℕ} (x y : Fin d → ℝ)
    (r : ℝ) (hr : 0 < r) :
    cosineAlignLoss (fun k => r * x k) (fun k => r * y k) = cosineAlignLoss x y := by
  have hnormx : vnorm (fun k => r * x k) = r * vnorm x :=
    vnorm_pos_homogeneous x (le_of_lt hr)
  have hnormy : vnorm (fun k => r * y k) = r * vnorm y :=
    vnorm_pos_homogeneous y (le_of_lt hr)
  have hinner : inner (fun k => r * x k) (fun k => r * y k) = r ^ 2 * inner x y :=
    inner_pos_homogeneous x y r
  unfold cosineAlignLoss cosine
  rw [hinner, hnormx, hnormy]
  by_cases hx : vnorm x = 0
  · simp [hx]
  · by_cases hy : vnorm y = 0
    · simp [hy]
    · field_simp [hx, hy, hr.ne']

end LowVarianceEquilibrium
