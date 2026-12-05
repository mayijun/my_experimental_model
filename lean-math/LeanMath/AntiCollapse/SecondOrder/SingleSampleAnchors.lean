import Mathlib
import LeanMath.AntiCollapse.SecondOrder.AntiCollapseRedundancy

/-! # 严格 B=1：输入锚、噪声 score 与时间差分目标的梯度边界

对应 math/dev.md §2.2.14.24。只验证有限样本代数、一维方向导数和有限对称噪声平均。
不证明真实编码器/解码器的 Jacobian 非零、score 网络收敛、高斯测度期望、
参数梯度非零、训练稳定性或下游语义恢复。
-/

namespace SingleSampleAnchors

open BigOperators

/-! ## 1. singleton 协方差恒为零，不能提供批内离散度 -/

theorem singleton_center_eq_zero {d : ℕ} (z : Fin 1 → Fin d → ℝ) (j : Fin d) :
    AntiCollapseRedundancy.center z 0 j = 0 := by
  simp [AntiCollapseRedundancy.center]

theorem singleton_covMatrix_eq_zero {d : ℕ} (z : Fin 1 → Fin d → ℝ) (j k : Fin d) :
    AntiCollapseRedundancy.covMatrix z j k = 0 := by
  simp [AntiCollapseRedundancy.covMatrix, AntiCollapseRedundancy.center]

/-! ## 2. 直接输入目标回归：误差非零时表示梯度非零

`target` 是 stop-gradient 的外部输入特定目标；恒等读出的结论不能自动推广到
任意可学习读出 `q`。编码器参数梯度还要求局部编码器导数非零。
-/

/-- 平方误差 `L(z)=(z-a)²` 的一维方向形式。 -/
def squaredError1 (z a : ℝ) : ℝ := (z - a) ^ 2

theorem squaredError1_hasDerivAt (z a : ℝ) :
    HasDerivAt (fun x => squaredError1 x a) (2 * (z - a)) z := by
  have hd : HasDerivAt (fun x : ℝ => x - a) (1 - 0) z :=
    (hasDerivAt_id z).sub (hasDerivAt_const z a)
  have h := hd.pow 2
  simp only [squaredError1]
  convert h using 1
  simp only [Nat.cast_ofNat]
  ring

theorem squaredError1_deriv_at_constant (c a : ℝ) :
    deriv (fun z => squaredError1 z a) c = 2 * (c - a) :=
  (squaredError1_hasDerivAt c a).deriv

theorem squaredError1_gradient_nonzero_of_target_ne {c a : ℝ} (h : c ≠ a) :
    deriv (fun z => squaredError1 z a) c ≠ 0 := by
  rw [squaredError1_deriv_at_constant]
  exact mul_ne_zero (by norm_num) (sub_ne_zero.mpr h)

/-- 链式法则：表示梯度非零不等于参数梯度非零；还需要 `e' θ ≠ 0`。 -/
theorem encoderSquaredError_hasDerivAt (e : ℝ → ℝ) (θ a e' : ℝ)
    (he : HasDerivAt e e' θ) :
    HasDerivAt (fun t => squaredError1 (e t) a) (2 * (e θ - a) * e') θ := by
  exact (squaredError1_hasDerivAt (e θ) a).comp θ he

theorem encoderSquaredError_param_gradient_nonzero
    (e : ℝ → ℝ) (θ a e' : ℝ)
    (he : HasDerivAt e e' θ) (herr : e θ ≠ a) (he' : e' ≠ 0) :
    deriv (fun t => squaredError1 (e t) a) θ ≠ 0 := by
  rw [(encoderSquaredError_hasDerivAt e θ a e' he).deriv]
  exact mul_ne_zero (mul_ne_zero (by norm_num) (sub_ne_zero.mpr herr)) he'

/-- 常数编码器即使输出与目标相差很大，参数导数仍为零。 -/
theorem constantEncoder_param_gradient_zero (c a θ : ℝ) :
    deriv (fun _t => squaredError1 c a) θ = 0 := by
  exact (hasDerivAt_const θ (squaredError1 c a)).deriv

/-- 有限维平方误差 `L(z)=‖z-a‖²`，按坐标有限和定义。 -/
def squaredErrorVec {d : ℕ} (z a : Fin d → ℝ) : ℝ :=
  ∑ j : Fin d, (z j - a j) ^ 2

/-- 朝外部目标插值的一维路径：`γ(t)=z+t(a-z)`。 -/
def towardTarget {d : ℕ} (z a : Fin d → ℝ) (t : ℝ) (j : Fin d) : ℝ :=
  z j + t * (a j - z j)

theorem towardTarget_hasDerivAt {d : ℕ} (z a : Fin d → ℝ) (j : Fin d) :
    HasDerivAt (fun t => towardTarget z a t j) (a j - z j) 0 := by
  have h := (hasDerivAt_const (0 : ℝ) (z j)).add
    ((hasDerivAt_id (0 : ℝ)).mul_const (a j - z j))
  convert h using 1
  · funext t; simp [towardTarget]
  · simp

set_option maxHeartbeats 800000 in
theorem squaredErrorVec_towardTarget_eq {d : ℕ} (z a : Fin d → ℝ) (t : ℝ) :
    squaredErrorVec (towardTarget z a t) a = (1 - t) ^ 2 * squaredErrorVec z a := by
  simp only [squaredErrorVec, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _hj
  simp only [towardTarget]
  ring

set_option maxHeartbeats 800000 in
theorem squaredErrorVec_towardTarget_hasDerivAt {d : ℕ} (z a : Fin d → ℝ) :
    HasDerivAt (fun t => squaredErrorVec (towardTarget z a t) a)
      (-2 * ∑ j : Fin d, (z j - a j) ^ 2) 0 := by
  have hterm : ∀ j ∈ (Finset.univ : Finset (Fin d)),
      HasDerivAt (fun t => (towardTarget z a t j - a j) ^ 2)
        (2 * (z j - a j) * (a j - z j)) 0 := by
    intro j _hj
    let δ : ℝ := z j - a j
    have hpath : (fun t => towardTarget z a t j - a j) = fun t => (1 - t) * δ := by
      funext t
      simp only [towardTarget, δ]
      ring
    have hpathpow : (fun t => (towardTarget z a t j - a j) ^ 2) =
        fun t => ((1 - t) * δ) ^ 2 := by
      funext t
      exact congrArg (fun y : ℝ => y ^ 2) (congrFun hpath t)
    rw [hpathpow]
    have hsub : HasDerivAt (fun t : ℝ => 1 - t) (-1) 0 := by
      have hc := hasDerivAt_const (0 : ℝ) (1 : ℝ)
      have hid := hasDerivAt_id (𝕜 := ℝ) (0 : ℝ)
      convert hc.sub hid using 1
      · funext t; rfl
      · norm_num
    have hlin : HasDerivAt (fun t => (1 - t) * δ) (-δ) 0 := by
      simpa using hsub.mul_const δ
    have hpow : HasDerivAt (fun t => ((1 - t) * δ) ^ 2) (2 * δ * (-δ)) 0 := by
      convert hlin.pow 2 using 1
      simp only [Nat.cast_ofNat]
      ring
    convert hpow using 1
    ring
  have hsum := HasDerivAt.sum (u := (Finset.univ : Finset (Fin d))) hterm
  have hfun : (fun t => squaredErrorVec (towardTarget z a t) a) =
      ∑ j ∈ (Finset.univ : Finset (Fin d)),
        (fun t => (towardTarget z a t j - a j) ^ 2) := by
    funext t
    simp [squaredErrorVec]
  rw [hfun]
  convert hsum using 1
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _hj
  ring

theorem squaredErrorVec_towardTarget_deriv_neg_of_ne
    {d : ℕ} (z a : Fin d → ℝ) (h : z ≠ a) :
    deriv (fun t => squaredErrorVec (towardTarget z a t) a) 0 < 0 := by
  rw [(squaredErrorVec_towardTarget_hasDerivAt z a).deriv]
  have hexists : ∃ j : Fin d, z j ≠ a j := by
    by_contra hno
    push Not at hno
    exact h (funext hno)
  obtain ⟨j, hj⟩ := hexists
  have hnonneg : ∀ k ∈ (Finset.univ : Finset (Fin d)), 0 ≤ (z k - a k) ^ 2 := by
    intro k _hk; exact sq_nonneg _
  have hposj : 0 < (z j - a j) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hj)
  have hsumpos : 0 < ∑ k : Fin d, (z k - a k) ^ 2 := by
    have hle := Finset.single_le_sum hnonneg (Finset.mem_univ j)
    linarith
  nlinarith

/-! ## 3. 纯距离/时间 hinge 在重合点的一阶导数为零 -/

def squaredDistance1 (z c : ℝ) : ℝ := (z - c) ^ 2

theorem squaredDistance1_hasDerivAt_collapse (c : ℝ) :
    HasDerivAt (fun z => squaredDistance1 z c) 0 c := by
  simpa [squaredDistance1, squaredError1] using squaredError1_hasDerivAt c c

def timeHinge1 (τ Δ : ℝ) : ℝ := max 0 (τ - Δ ^ 2)

theorem timeHinge1_hasDerivAt_zero_of_pos {τ : ℝ} (hτ : 0 < τ) :
    HasDerivAt (fun Δ => timeHinge1 τ Δ) 0 0 := by
  have hloc : (fun Δ => timeHinge1 τ Δ) =ᶠ[nhds 0] (fun Δ => τ - Δ ^ 2) := by
    filter_upwards [Metric.ball_mem_nhds 0 (Real.sqrt_pos.mpr hτ)] with x hx
    have hxabs : |x| < Real.sqrt τ := by
      simpa [Real.dist_eq, abs_neg] using hx
    have hx2 : x ^ 2 < τ := by
      have hsq : x ^ 2 < (Real.sqrt τ) ^ 2 := by
        rw [sq_lt_sq]
        simpa [abs_of_pos (Real.sqrt_pos.mpr hτ)] using hxabs
      rwa [Real.sq_sqrt hτ.le] at hsq
    rw [timeHinge1, max_eq_right (sub_nonneg.mpr hx2.le)]
  have hd : HasDerivAt (fun Δ : ℝ => τ - Δ ^ 2) 0 0 := by
    have hp := hasDerivAt_pow 2 (0 : ℝ)
    have hc := hasDerivAt_const (0 : ℝ) τ
    convert hc.sub hp using 1 <;> simp
  exact hd.congr_of_eventuallyEq hloc

theorem timeHinge1_deriv_at_zero {τ : ℝ} (hτ : 0 < τ) :
    deriv (timeHinge1 τ) 0 = 0 :=
  (timeHinge1_hasDerivAt_zero_of_pos hτ).deriv

/-! ## 4. 时间差分回归：Δ=0、A≠0 时有非零方向导数 -/

def temporalError1 (z₀ z₁ a₀ a₁ : ℝ) : ℝ :=
  ((z₁ - z₀) - (a₁ - a₀)) ^ 2

theorem temporalError1_partial_derivs_at_equal (a₀ a₁ c : ℝ) :
    HasDerivAt (fun z₀ => temporalError1 z₀ c a₀ a₁)
      (2 * (a₁ - a₀)) c ∧
    HasDerivAt (fun z₁ => temporalError1 c z₁ a₀ a₁)
      (-2 * (a₁ - a₀)) c := by
  set A : ℝ := a₁ - a₀
  constructor
  · have hfun : (fun z₀ => temporalError1 z₀ c a₀ a₁) =
        fun z₀ => squaredError1 z₀ (c - A) := by
      funext z₀; simp [temporalError1, squaredError1, A]; ring
    rw [hfun]
    have h := squaredError1_hasDerivAt c (c - A)
    convert h using 1
    ring
  · have hfun : (fun z₁ => temporalError1 c z₁ a₀ a₁) =
        fun z₁ => squaredError1 z₁ (c + A) := by
      funext z₁; simp [temporalError1, squaredError1, A]; ring
    rw [hfun]
    have h := squaredError1_hasDerivAt c (c + A)
    convert h using 1
    ring

theorem temporalError1_gradient_nonzero_of_target_change
    {a₀ a₁ c : ℝ} (h : a₁ ≠ a₀) :
    deriv (fun z₀ => temporalError1 z₀ c a₀ a₁) c ≠ 0 := by
  have hd := (temporalError1_partial_derivs_at_equal a₀ a₁ c).1.deriv
  rw [hd]
  exact mul_ne_zero (by norm_num) (sub_ne_zero.mpr h)

/-- 两帧共享同一局部标量编码器、在考察点输出均为 c 且导数同为 e' 时，
两个输出偏导对同一参数的贡献抵消。A≠0 也不能保证共享参数梯度非零。 -/
theorem sharedEncoder_temporal_param_gradient_cancel
    (e : ℝ → ℝ) (θ a₀ a₁ : ℝ) :
    HasDerivAt
      (fun t => temporalError1 (e t) (e t) a₀ a₁) 0 θ := by
  have heq : (fun t => temporalError1 (e t) (e t) a₀ a₁) =
      fun _t => (a₁ - a₀) ^ 2 := by
    funext t
    simp [temporalError1]
    ring
  rw [heq]
  exact hasDerivAt_const θ _

/-- 一般线性化抵消：两帧在该点对共享参数的导数都为 e' 时，差分的导数为 0，
所以无论当前输出误差和 A 是否非零，平方损失的总参数导数都为 0。 -/
theorem sharedEncoder_temporal_deriv_eq_zero
    (e₀ e₁ : ℝ → ℝ) (θ a₀ a₁ e' : ℝ)
    (he₀ : HasDerivAt e₀ e' θ) (he₁ : HasDerivAt e₁ e' θ) :
    deriv (fun t => temporalError1 (e₀ t) (e₁ t) a₀ a₁) θ = 0 := by
  have hfun : (fun t => temporalError1 (e₀ t) (e₁ t) a₀ a₁) =
      fun t => ((e₁ t - e₀ t) - (a₁ - a₀)) ^ 2 := rfl
  rw [hfun]
  have hdiff : HasDerivAt (fun t => e₁ t - e₀ t) (e' - e') θ := he₁.sub he₀
  have hinner : HasDerivAt (fun t => (e₁ t - e₀ t) - (a₁ - a₀))
      (e' - e' - 0) θ := hdiff.sub (hasDerivAt_const θ (a₁ - a₀))
  have hp := hinner.pow 2
  have hderiv : (2 : ℝ) * ((e₁ θ - e₀ θ) - (a₁ - a₀)) * (e' - e' - 0) = 0 := by
    have hz : e' - e' - 0 = 0 := by ring
    rw [hz]
    ring
  have hp0 : HasDerivAt (fun t => ((e₁ t - e₀ t) - (a₁ - a₀)) ^ 2) 0 θ := by
    convert hp using 1
    norm_num
  exact hp0.deriv

/-! ## 5. 理想 delta score：逐噪声非零，但对称均值抵消

对数据分布 δ₀，平滑 score 为 `s(y)=-y/σ²`。anchor 评估时 `s` 必须 stop-gradient：
`L=σ²(y+(1+σ²)s)²`，`y=z+σe`，对 `z` 求导时固定 `s`。
在 `z=0`、`s=-(σe)/σ²` 处，单点导数为 `-2σe`；`e=±1` 的平均导数为 0。
这不是高斯测度定理，也不覆盖学习式 score。
-/

noncomputable def deltaScore (σ y : ℝ) : ℝ := -y / σ ^ 2

noncomputable def fixedScoreAnchor1 (σ z e s : ℝ) : ℝ :=
  σ ^ 2 * (z + σ * e + (1 + σ ^ 2) * s) ^ 2

theorem fixedScoreAnchor1_hasDerivAt (σ z e s : ℝ) :
    HasDerivAt (fun x => fixedScoreAnchor1 σ x e s)
      (2 * σ ^ 2 * (z + σ * e + (1 + σ ^ 2) * s)) z := by
  let a : ℝ := -σ * e - (1 + σ ^ 2) * s
  have h := (squaredError1_hasDerivAt z a).const_mul (σ ^ 2)
  have hfun : (fun x => fixedScoreAnchor1 σ x e s) =
      fun x => σ ^ 2 * squaredError1 x a := by
    funext x
    simp only [fixedScoreAnchor1, squaredError1, a]
    ring
  rw [hfun]
  convert h using 1
  simp only [a]
  ring

theorem delta_bracket_at_zero (σ e : ℝ) (hσ : σ ≠ 0) :
    σ * e + (1 + σ ^ 2) * deltaScore σ (σ * e) = -(σ * e) / σ ^ 2 := by
  simp only [deltaScore]
  have hσ2 : σ ^ 2 ≠ 0 := pow_ne_zero 2 hσ
  field_simp [hσ2]
  ring

theorem noisyDeltaAnchor1_hasDerivAt (σ z e : ℝ) (hσ : σ ≠ 0) :
    HasDerivAt
      (fun x => fixedScoreAnchor1 σ x e (deltaScore σ (z + σ * e)))
      (-2 * (z + σ * e)) z := by
  have h := fixedScoreAnchor1_hasDerivAt σ z e (deltaScore σ (z + σ * e))
  convert h using 1
  have hσ2 : σ ^ 2 ≠ 0 := pow_ne_zero 2 hσ
  simp only [deltaScore]
  field_simp [hσ2]
  ring

theorem noisyDeltaAnchor1_gradient_nonzero_of_eps
    {σ e : ℝ} (hσ : σ ≠ 0) (he : e ≠ 0) :
    deriv (fun z => fixedScoreAnchor1 σ z e (deltaScore σ (0 + σ * e))) 0 ≠ 0 := by
  have hd := (noisyDeltaAnchor1_hasDerivAt σ 0 e hσ).deriv
  rw [hd]
  simp only [zero_add]
  exact mul_ne_zero (by norm_num) (mul_ne_zero hσ he)

/-- 两个等权对称噪声点的平均梯度在原点为零；不使用高斯测度。 -/
theorem noisyDeltaAnchor1_symmetric_mean_deriv_at_zero (σ : ℝ) (hσ : σ ≠ 0) :
    (deriv (fun z => fixedScoreAnchor1 σ z 1 (deltaScore σ (0 + σ * 1))) 0 +
      deriv (fun z => fixedScoreAnchor1 σ z (-1) (deltaScore σ (0 + σ * (-1)))) 0) / 2 = 0 := by
  rw [(noisyDeltaAnchor1_hasDerivAt σ 0 1 hσ).deriv,
    (noisyDeltaAnchor1_hasDerivAt σ 0 (-1) hσ).deriv]
  ring

/-! ## 6. 非零共同均值与现行无 σ² 权重的干净锚

对 δ_μ 平滑后的理想 score 为 `-(y-μ)/σ²`。代入评估点后，括号为
`[(1+σ²)μ-y]/σ²`。因此对称噪声的平均零点是 `z=(1+σ²)μ`，不是 `z=μ`。
它可以给共同表示一个平移方向，但不提供输入间区分方向。
现行 `score_anchor_loss` 没有额外的 σ² 外层权重；是否乘权重只缩放非零梯度，
不改变括号零点。
-/

noncomputable def meanDeltaScore (μ σ y : ℝ) : ℝ := -(y - μ) / σ ^ 2

theorem meanDelta_bracket_eq (μ σ z e : ℝ) (hσ : σ ≠ 0) :
    z + σ * e + (1 + σ ^ 2) * meanDeltaScore μ σ (z + σ * e) =
      ((1 + σ ^ 2) * μ - (z + σ * e)) / σ ^ 2 := by
  have hσ2 : σ ^ 2 ≠ 0 := pow_ne_zero 2 hσ
  simp only [meanDeltaScore]
  field_simp [hσ2]
  ring

theorem noisyMeanDeltaAnchor1_hasDerivAt (μ σ z e : ℝ) (hσ : σ ≠ 0) :
    HasDerivAt
      (fun x => fixedScoreAnchor1 σ x e (meanDeltaScore μ σ (z + σ * e)))
      (2 * ((1 + σ ^ 2) * μ - z - σ * e)) z := by
  have h := fixedScoreAnchor1_hasDerivAt σ z e (meanDeltaScore μ σ (z + σ * e))
  convert h using 1
  rw [meanDelta_bracket_eq μ σ z e hσ]
  have hσ2 : σ ^ 2 ≠ 0 := pow_ne_zero 2 hσ
  field_simp [hσ2]
  ring

theorem noisyMeanDeltaAnchor1_symmetric_mean_deriv_at
    (μ σ z : ℝ) (hσ : σ ≠ 0) :
    (deriv (fun x => fixedScoreAnchor1 σ x 1 (meanDeltaScore μ σ (z + σ * 1))) z +
      deriv (fun x => fixedScoreAnchor1 σ x (-1) (meanDeltaScore μ σ (z + σ * (-1)))) z) / 2
      = 2 * ((1 + σ ^ 2) * μ - z) := by
  rw [(noisyMeanDeltaAnchor1_hasDerivAt μ σ z 1 hσ).deriv,
    (noisyMeanDeltaAnchor1_hasDerivAt μ σ z (-1) hσ).deriv]
  ring

theorem noisyMeanDeltaAnchor1_symmetric_mean_zero_at_scaled_mean
    (μ σ : ℝ) (hσ : σ ≠ 0) :
    (deriv (fun x => fixedScoreAnchor1 σ x 1
        (meanDeltaScore μ σ ((1 + σ ^ 2) * μ + σ * 1))) ((1 + σ ^ 2) * μ) +
      deriv (fun x => fixedScoreAnchor1 σ x (-1)
        (meanDeltaScore μ σ ((1 + σ ^ 2) * μ + σ * (-1)))) ((1 + σ ^ 2) * μ)) / 2 = 0 := by
  rw [noisyMeanDeltaAnchor1_symmetric_mean_deriv_at μ σ ((1 + σ ^ 2) * μ) hσ]
  ring

/-- 现行实现的无外层 σ² 权重、在干净 z 上评估的 score 锚。 -/
noncomputable def cleanScoreAnchor1 (σ z s : ℝ) : ℝ :=
  (z + (1 + σ ^ 2) * s) ^ 2

theorem cleanScoreAnchor1_hasDerivAt (σ z s : ℝ) :
    HasDerivAt (fun x => cleanScoreAnchor1 σ x s)
      (2 * (z + (1 + σ ^ 2) * s)) z := by
  let a : ℝ := -(1 + σ ^ 2) * s
  have h := squaredError1_hasDerivAt z a
  have hfun : (fun x => cleanScoreAnchor1 σ x s) = fun x => squaredError1 x a := by
    funext x
    simp only [cleanScoreAnchor1, squaredError1, a]
    ring
  rw [hfun]
  convert h using 1
  simp only [a]
  ring

theorem currentCleanMeanDeltaAnchor_hasDerivAt (μ σ z : ℝ) (hσ : σ ≠ 0) :
    HasDerivAt
      (fun x => cleanScoreAnchor1 σ x (meanDeltaScore μ σ z))
      (2 * ((1 + σ ^ 2) * μ - z) / σ ^ 2) z := by
  have h := cleanScoreAnchor1_hasDerivAt σ z (meanDeltaScore μ σ z)
  convert h using 1
  have hσ2 : σ ^ 2 ≠ 0 := pow_ne_zero 2 hσ
  simp only [meanDeltaScore]
  field_simp [hσ2]
  ring

/-- 现行干净锚在 μ=0,z=0 时表示导数为零；实际使用还需 σ>0。 -/
theorem currentCleanScoreAnchor_at_origin_hasDerivAt_zero (σ : ℝ) (hσ : σ ≠ 0) :
    HasDerivAt (fun z : ℝ => cleanScoreAnchor1 σ z (meanDeltaScore 0 σ 0)) 0 0 := by
  have h := currentCleanMeanDeltaAnchor_hasDerivAt 0 σ 0 hσ
  simpa using h

end SingleSampleAnchors
