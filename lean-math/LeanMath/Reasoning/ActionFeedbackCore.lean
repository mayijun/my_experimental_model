import Mathlib
import LeanMath.Reasoning.StreamingFeedback
import LeanMath.Reasoning.SharedZAlgebra

/-!
# 动作条件 Z-Core 与内外反馈：有限时域、误差和校正边界

对应 `math/dev.md` §3.17。标量定理给出对角仿射骨架的精确代数；向量定理
只把同一公式用于实赋范空间。动作、观测和安全验证器都是外部输入，本文件
不证明现实转移正确、机器人安全、闭环任务成功或训练收敛。

复用 `StreamingFeedback` 的切换有界性和 dwell-time 结论，以及
`SharedZAlgebra` 的 Lipschitz 解码误差界。
-/

namespace ActionFeedbackCore

open Filter

/-! ## 1. 动作条件仿射算子与动作序列复合 -/

/-- 固定隐含模式 h、目标 g 和动作 u 时的一步标量更新。 -/
def actionStep (a b : ℝ) (u : ℝ) (z : ℝ) : ℝ :=
  a * z + b * u

/-- 两个仿射动作算子的复合仍为仿射算子；这是动作序列可结合扫描的核心。 -/
theorem action_compose (a₁ b₁ a₂ b₂ u₁ u₂ z : ℝ) :
    actionStep a₂ b₂ u₂ (actionStep a₁ b₁ u₁ z) =
      (a₂ * a₁) * z + (a₂ * b₁ * u₁ + b₂ * u₂) := by
  unfold actionStep
  ring

/-- 动作序列轨迹；动作在第 n 步开始前给定，序列之外不读取未来动作。 -/
def controlledTraj (a b : ℝ) (u : ℕ → ℝ) (z₀ : ℝ) : ℕ → ℝ
  | 0 => z₀
  | n + 1 => actionStep a b (u n) (controlledTraj a b u z₀ n)

theorem controlledTraj_succ (a b : ℝ) (u : ℕ → ℝ) (z₀ : ℝ) (n : ℕ) :
    controlledTraj a b u z₀ (n + 1) =
      a * controlledTraj a b u z₀ n + b * u n := rfl

/-- 相同初始状态和相同动作序列给出相同轨迹；不包含随机策略或观测噪声。 -/
theorem controlledTraj_congr (a b : ℝ) (u v : ℕ → ℝ) (z₀ w₀ : ℝ)
    (h₀ : z₀ = w₀) (huv : ∀ n, u n = v n) :
    controlledTraj a b u z₀ = controlledTraj a b v w₀ := by
  funext n
  induction n with
  | zero => simp [controlledTraj, h₀]
  | succ n ih =>
      simp only [controlledTraj]
      rw [ih, huv n]

/-! ## 2. 固定动作的不动点、误差与动作敏感性 -/

noncomputable def actionFixedPoint (a b u : ℝ) : ℝ :=
  StreamingFeedback.fixedPoint a (b * u)

theorem actionFixedPoint_is_fixed (a b u : ℝ) (ha : a < 1) :
    actionStep a b u (actionFixedPoint a b u) = actionFixedPoint a b u := by
  exact StreamingFeedback.fixedPoint_is_fixed a (b * u) ha

theorem controlledTraj_const_eq_iterAff (a b u z₀ : ℝ) (n : ℕ) :
    controlledTraj a b (fun _ => u) z₀ n =
      StreamingFeedback.iterAff a (b * u) n z₀ := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp [controlledTraj, StreamingFeedback.iterAff, actionStep, ih]

/-- 不动点唯一：任意两个满足同一固定动作方程的标量状态相等。 -/
theorem actionFixedPoint_unique (a b u z : ℝ) (ha : a < 1)
    (hz : actionStep a b u z = z) : z = actionFixedPoint a b u := by
  have hfp := actionFixedPoint_is_fixed a b u ha
  have hz' : a * z + b * u = z := hz
  have hfp' : a * actionFixedPoint a b u + b * u = actionFixedPoint a b u := hfp
  have hd : z - actionFixedPoint a b u = a * (z - actionFixedPoint a b u) := by
    linarith
  have hprod : (1 - a) * (z - actionFixedPoint a b u) = 0 := by linarith
  have hne : 1 - a ≠ 0 := by linarith
  exact sub_eq_zero.mp ((mul_eq_zero.mp hprod).resolve_left hne)

/-- 固定动作下，误差每步乘以 a；要求 0≤a 仅用于写成绝对值的几何幂。 -/
theorem action_iter_error (a b u z₀ : ℝ) (ha0 : 0 ≤ a) (ha1 : a < 1) (n : ℕ) :
    |controlledTraj a b (fun _ => u) z₀ n - actionFixedPoint a b u| =
      a ^ n * |z₀ - actionFixedPoint a b u| := by
  rw [controlledTraj_const_eq_iterAff]
  exact StreamingFeedback.iterAff_residual a (b * u) z₀ ha0 ha1 n

/-- 两个动作对应不动点之差的精确公式。分母 1-a>0，不要求 b 有界。 -/
theorem action_fixedPoint_distance (a b u v : ℝ) (ha : a < 1) :
    |actionFixedPoint a b u - actionFixedPoint a b v| =
      |b * (u - v)| / (1 - a) := by
  have hpos : 0 < 1 - a := by linarith
  unfold actionFixedPoint StreamingFeedback.fixedPoint
  have hsub : b * u / (1 - a) - b * v / (1 - a) =
      b * (u - v) / (1 - a) := by
    rw [← sub_div]
    congr 1
    ring
  rw [hsub, abs_div, abs_of_pos hpos]

/-- 若动作编码器/控制距离满足 |b(u)-b(v)|≤L·δ，则不动点敏感性有界。
这里把 `b∘u` 直接记为 b₁,b₂；L 和 δ 可以是任意预先给定的非负常数。 -/
theorem action_fixedPoint_sensitivity (a b₁ b₂ L δ : ℝ)
    (ha : a < 1) (hb : |b₁ - b₂| ≤ L * δ) :
    |StreamingFeedback.fixedPoint a b₁ - StreamingFeedback.fixedPoint a b₂| ≤
      (L / (1 - a)) * δ := by
  have hpos : 0 < 1 - a := by linarith
  have hne : (1 - a : ℝ) ≠ 0 := ne_of_gt hpos
  have hexact : |StreamingFeedback.fixedPoint a b₁ -
      StreamingFeedback.fixedPoint a b₂| = |b₁ - b₂| / (1 - a) := by
    unfold StreamingFeedback.fixedPoint
    have hsub : b₁ / (1 - a) - b₂ / (1 - a) = (b₁ - b₂) / (1 - a) := by
      rw [← sub_div]
    rw [hsub, abs_div, abs_of_pos hpos]
  rw [hexact]
  calc
    |b₁ - b₂| / (1 - a) ≤ (L * δ) / (1 - a) := by
      exact div_le_div_of_nonneg_right hb hpos.le
    _ = (L / (1 - a)) * δ := by
      field_simp [hne]

/-- dwell-time 精度：当前动作的不动点和起始状态都在半径 M 的球内时，
N 步后的误差不超过 ρ^N·2M。 -/
theorem action_dwell_precision (a b u z₀ : ℝ)
    (ha0 : 0 ≤ a) (ha1 : a < 1) (ρ M : ℝ) (haρ : a ≤ ρ)
    (hM : 0 ≤ M) (hz : |z₀| ≤ M)
    (hfp : |actionFixedPoint a b u| ≤ M) (N : ℕ) :
    |controlledTraj a b (fun _ => u) z₀ N - actionFixedPoint a b u| ≤
      ρ ^ N * (2 * M) := by
  rw [controlledTraj_const_eq_iterAff]
  exact StreamingFeedback.dwell_precision a (b * u) z₀ ha0 ha1 ρ M haρ hM hz hfp N

/-- 任意 ε>0 且小于初始球直径时，存在足够长的固定动作驻留时间。 -/
theorem action_exists_dwell (ρ : ℝ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (M ε : ℝ) (hε : 0 < ε) (hε2 : ε < 2 * M) :
    ∃ N : ℕ, ρ ^ N * (2 * M) < ε :=
  StreamingFeedback.exists_dwell ρ hρ0 hρ1 M ε hε hε2

/-- 有限时域状态一般不是不动点：a=1/2,b=1,u=1,z0=0 时一步为 1，
不动点为 2。因此规划器必须能读取中间轨迹，不能只读 z*。 -/
theorem finite_horizon_differs_from_fixedPoint :
    controlledTraj ((1 : ℝ) / 2) 1 (fun _ => 1) 0 1 = 1 ∧
      actionFixedPoint ((1 : ℝ) / 2) 1 1 = 2 := by
  constructor
  · norm_num [controlledTraj, actionStep]
  · norm_num [actionFixedPoint, StreamingFeedback.fixedPoint]

/-- 同一个二元阈值 decoder 可在有限中间状态与不动点给出不同离散输出。
所以“不动点正确”不能替代对必要中间状态的保留。 -/
theorem finite_horizon_can_change_decision :
    ¬ (3 / 2 < controlledTraj ((1 : ℝ) / 2) 1 (fun _ => 1) 0 1) ∧
      (3 / 2 < actionFixedPoint ((1 : ℝ) / 2) 1 1) := by
  rw [finite_horizon_differs_from_fixedPoint.1,
    finite_horizon_differs_from_fixedPoint.2]
  constructor
  · norm_num
  · norm_num

/-! ## 2b. 实赋范 Z 向量上的同一仿射骨架 -/

section VectorCore

variable {Z : Type*} [NormedAddCommGroup Z] [NormedSpace ℝ Z]

def vectorStep (a : ℝ) (b : Z) (z : Z) : Z := a • z + b

def vectorTraj (a : ℝ) (b : Z) (z₀ : Z) : ℕ → Z
  | 0 => z₀
  | n + 1 => vectorStep a b (vectorTraj a b z₀ n)

noncomputable def vectorFixedPoint (a : ℝ) (b : Z) : Z := (1 - a)⁻¹ • b

theorem vectorFixedPoint_fixed (a : ℝ) (b : Z) (ha : a ≠ 1) :
    vectorStep a b (vectorFixedPoint a b) = vectorFixedPoint a b := by
  have hne : 1 - a ≠ 0 := sub_ne_zero.mpr (Ne.symm ha)
  unfold vectorStep vectorFixedPoint
  calc
    a • ((1 - a)⁻¹ • b) + b
        = (a * (1 - a)⁻¹ + 1) • b := by
          rw [smul_smul, add_smul, one_smul]
    _ = (1 - a)⁻¹ • b := by
          congr 1
          field_simp [hne]
          ring

theorem vectorFixedPoint_unique (a : ℝ) (b z : Z) (ha : a ≠ 1)
    (hz : vectorStep a b z = z) : z = vectorFixedPoint a b := by
  have hne : 1 - a ≠ 0 := sub_ne_zero.mpr (Ne.symm ha)
  have hprod : (1 - a) • (z - vectorFixedPoint a b) = 0 := by
    have hfp := vectorFixedPoint_fixed a b ha
    have hz' : a • z + b = z := hz
    have hfp' : a • vectorFixedPoint a b + b = vectorFixedPoint a b := hfp
    have heq : z - vectorFixedPoint a b =
        a • z - a • vectorFixedPoint a b := by
      calc
        z - vectorFixedPoint a b = (a • z + b) - (a • vectorFixedPoint a b + b) := by
          rw [hz', hfp']
        _ = a • z - a • vectorFixedPoint a b := by abel
    rw [sub_smul, one_smul, smul_sub]
    exact sub_eq_zero.mpr heq
  have hinv : (1 - a)⁻¹ • ((1 - a) • (z - vectorFixedPoint a b)) = 0 := by
    rw [hprod, smul_zero]
  have hcancel : (1 - a)⁻¹ • ((1 - a) • (z - vectorFixedPoint a b)) =
      z - vectorFixedPoint a b := by
    calc
      (1 - a)⁻¹ • ((1 - a) • (z - vectorFixedPoint a b))
          = ((1 - a)⁻¹ * (1 - a)) • (z - vectorFixedPoint a b) := by
            rw [smul_smul]
      _ = z - vectorFixedPoint a b := by
            rw [inv_mul_cancel₀ hne, one_smul]
  rw [hcancel] at hinv
  exact sub_eq_zero.mp hinv

theorem vector_iter_error (a : ℝ) (b z₀ : Z) (ha : a ≠ 1) (n : ℕ) :
    vectorTraj a b z₀ n - vectorFixedPoint a b =
      a ^ n • (z₀ - vectorFixedPoint a b) := by
  induction n with
  | zero => simp [vectorTraj]
  | succ n ih =>
      have hfp := vectorFixedPoint_fixed a b ha
      have hbfp : b - vectorFixedPoint a b = -(a • vectorFixedPoint a b) := by
        have hsum : a • vectorFixedPoint a b + (b - vectorFixedPoint a b) = 0 := by
          calc
            a • vectorFixedPoint a b + (b - vectorFixedPoint a b) =
                (a • vectorFixedPoint a b + b) - vectorFixedPoint a b := by abel
            _ = vectorFixedPoint a b - vectorFixedPoint a b := by
                  change vectorStep a b (vectorFixedPoint a b) -
                    vectorFixedPoint a b = _
                  rw [hfp]
            _ = 0 := sub_self _
        have hsum' : (b - vectorFixedPoint a b) + a • vectorFixedPoint a b = 0 := by
          rw [add_comm]
          exact hsum
        exact eq_neg_of_add_eq_zero_left hsum'
      have hstep : vectorTraj a b z₀ (n + 1) - vectorFixedPoint a b =
          a • (vectorTraj a b z₀ n - vectorFixedPoint a b) := by
        dsimp only [vectorTraj, vectorStep]
        calc
          a • vectorTraj a b z₀ n + b - vectorFixedPoint a b =
              a • vectorTraj a b z₀ n + (b - vectorFixedPoint a b) := by abel
          _ = a • vectorTraj a b z₀ n + -(a • vectorFixedPoint a b) := by rw [hbfp]
          _ = a • (vectorTraj a b z₀ n - vectorFixedPoint a b) := by
                rw [smul_sub]
                abel
      rw [hstep, ih, smul_smul, pow_succ]
      exact mul_comm a (a ^ n) ▸ rfl

theorem vector_iter_error_norm (a : ℝ) (b z₀ : Z)
    (ha0 : 0 ≤ a) (ha1 : a < 1) (n : ℕ) :
    ‖vectorTraj a b z₀ n - vectorFixedPoint a b‖ =
      a ^ n * ‖z₀ - vectorFixedPoint a b‖ := by
  rw [vector_iter_error a b z₀ (ne_of_lt ha1) n, norm_smul, Real.norm_eq_abs,
    abs_of_nonneg (pow_nonneg ha0 n)]

theorem vector_fixedPoint_distance_norm (a : ℝ) (b₁ b₂ : Z) (ha : a < 1) :
    ‖vectorFixedPoint a b₁ - vectorFixedPoint a b₂‖ =
      ‖b₁ - b₂‖ / (1 - a) := by
  have hpos : 0 < 1 - a := by linarith
  unfold vectorFixedPoint
  rw [← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hpos)]
  exact (div_eq_inv_mul ‖b₁ - b₂‖ (1 - a)).symm

theorem vector_fixedPoint_sensitivity (a : ℝ) (b₁ b₂ : Z) (L δ : ℝ)
    (ha : a < 1) (hb : ‖b₁ - b₂‖ ≤ L * δ) :
    ‖vectorFixedPoint a b₁ - vectorFixedPoint a b₂‖ ≤
      (L / (1 - a)) * δ := by
  have hpos : 0 < 1 - a := by linarith
  have hne : 1 - a ≠ 0 := ne_of_gt hpos
  rw [vector_fixedPoint_distance_norm a b₁ b₂ ha]
  calc
    ‖b₁ - b₂‖ / (1 - a) ≤ (L * δ) / (1 - a) :=
      div_le_div_of_nonneg_right hb hpos.le
    _ = (L / (1 - a)) * δ := by field_simp [hne]

theorem vector_action_dwell_precision (a : ℝ) (b z₀ : Z)
    (ha0 : 0 ≤ a) (ha1 : a < 1) (ρ M : ℝ) (haρ : a ≤ ρ)
    (hM : 0 ≤ M) (hz : ‖z₀‖ ≤ M) (hfp : ‖vectorFixedPoint a b‖ ≤ M) (N : ℕ) :
    ‖vectorTraj a b z₀ N - vectorFixedPoint a b‖ ≤ ρ ^ N * (2 * M) := by
  rw [vector_iter_error_norm a b z₀ ha0 ha1 N]
  have hdist : ‖z₀ - vectorFixedPoint a b‖ ≤ 2 * M := by
    exact le_trans (norm_sub_le z₀ (vectorFixedPoint a b)) (by linarith)
  have haρpow : a ^ N ≤ ρ ^ N :=
    TemporalHierarchy.persistence_mono a ρ ha0 haρ N
  calc
    a ^ N * ‖z₀ - vectorFixedPoint a b‖ ≤ a ^ N * (2 * M) := by
      gcongr
    _ ≤ ρ ^ N * (2 * M) := by
      exact mul_le_mul_of_nonneg_right haρpow (by linarith)

theorem vector_tendsto_fixed (a : ℝ) (b z₀ : Z)
    (ha0 : 0 ≤ a) (ha1 : a < 1) :
    Tendsto (fun n => vectorTraj a b z₀ n) atTop (nhds (vectorFixedPoint a b)) := by
  rw [tendsto_iff_norm_sub_tendsto_zero]
  have hnorm := vector_iter_error_norm a b z₀ ha0 ha1
  have hpow : Tendsto (fun n : ℕ => a ^ n) atTop (nhds 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one ha0 ha1
  have hmul : Tendsto (fun n : ℕ => a ^ n * ‖z₀ - vectorFixedPoint a b‖)
      atTop (nhds (0 * ‖z₀ - vectorFixedPoint a b‖)) :=
    hpow.mul tendsto_const_nhds
  simpa [hnorm] using hmul

theorem vector_exists_dwell (a : ℝ) (b z₀ : Z)
    (ha0 : 0 ≤ a) (ha1 : a < 1) (ε : ℝ) (hε : 0 < ε) :
    ∃ N : ℕ, ‖vectorTraj a b z₀ N - vectorFixedPoint a b‖ < ε := by
  have ht := vector_tendsto_fixed a b z₀ ha0 ha1
  rw [tendsto_iff_norm_sub_tendsto_zero] at ht
  rw [Metric.tendsto_atTop] at ht
  rcases ht ε hε with ⟨N, hN⟩
  refine ⟨N, ?_⟩
  have h := hN N (le_refl N)
  simpa [Real.dist_eq] using h

end VectorCore

/-! ## 3. 动作切换与有界外部扰动 -/

/-- 每步同时有动作项 b n 和外部观测/扰动 e n 的切换轨迹。 -/
def disturbedTraj (a b e : ℕ → ℝ) (z₀ : ℝ) : ℕ → ℝ
  | 0 => z₀
  | n + 1 => a n * disturbedTraj a b e z₀ n + b n + e n

/-- 一致收缩、动作项和外部扰动均有界时，任意切换序列仍一致有界。
界为 |z0|+(B+E)/(1-ρ)；这是有界性，不是追踪精度或现实正确性。 -/
theorem disturbed_switched_bounded (a b e : ℕ → ℝ) (z₀ : ℝ)
    (ρ B E : ℝ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hB : 0 ≤ B) (hE : 0 ≤ E)
    (ha : ∀ n, 0 ≤ a n ∧ a n ≤ ρ)
    (hb : ∀ n, |b n| ≤ B) (he : ∀ n, |e n| ≤ E) :
    ∀ n, |disturbedTraj a b e z₀ n| ≤
      |z₀| + (B + E) / (1 - ρ) := by
  have hbe : ∀ n, |b n + e n| ≤ B + E := by
    intro n
    exact le_trans (StreamingFeedback.tri (b n) (e n)) (add_le_add (hb n) (he n))
  have h := StreamingFeedback.switched_bounded a (fun n => b n + e n) z₀
    ρ (B + E) hρ0 hρ1 (add_nonneg hB hE) ha hbe
  have heq : disturbedTraj a b e z₀ =
      StreamingFeedback.switchedTraj a (fun n => b n + e n) z₀ := by
    funext n
    induction n with
    | zero => rfl
    | succ n ih =>
        simp only [disturbedTraj, StreamingFeedback.switchedTraj]
        rw [ih]
        ring
  rw [heq]
  exact h

section VectorDisturbance

variable {Z : Type*} [NormedAddCommGroup Z] [NormedSpace ℝ Z]

def vectorDisturbedTraj (a : ℕ → ℝ) (b e : ℕ → Z) (z₀ : Z) : ℕ → Z
  | 0 => z₀
  | n + 1 => a n • vectorDisturbedTraj a b e z₀ n + b n + e n

/-- 向量版切换有界性：一致标量收缩、动作/扰动范数有界时，轨迹始终在
同一半径球内。它仍不证明追踪目标、现实正确或安全。 -/
theorem vector_disturbed_switched_bounded (a : ℕ → ℝ) (b e : ℕ → Z) (z₀ : Z)
    (ρ B E : ℝ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hB : 0 ≤ B) (hE : 0 ≤ E)
    (ha : ∀ n, 0 ≤ a n ∧ a n ≤ ρ)
    (hb : ∀ n, ‖b n‖ ≤ B) (he : ∀ n, ‖e n‖ ≤ E) :
    ∀ n, ‖vectorDisturbedTraj a b e z₀ n‖ ≤
      ‖z₀‖ + (B + E) / (1 - ρ) := by
  have hρpos : 0 < 1 - ρ := by linarith
  have hBE : 0 ≤ B + E := add_nonneg hB hE
  let M := ‖z₀‖ + (B + E) / (1 - ρ)
  have hM0 : 0 ≤ M := by
    dsimp [M]
    exact add_nonneg (norm_nonneg _) (div_nonneg hBE hρpos.le)
  intro n
  induction n with
  | zero =>
      dsimp only [vectorDisturbedTraj, M]
      exact le_add_of_nonneg_right (div_nonneg hBE hρpos.le)
  | succ n ih =>
      have hnorm : ‖a n • vectorDisturbedTraj a b e z₀ n + b n + e n‖ ≤
          a n * ‖vectorDisturbedTraj a b e z₀ n‖ + B + E := by
        calc
          ‖a n • vectorDisturbedTraj a b e z₀ n + b n + e n‖
              ≤ ‖a n • vectorDisturbedTraj a b e z₀ n + b n‖ + ‖e n‖ :=
                norm_add_le _ _
          _ ≤ ‖a n • vectorDisturbedTraj a b e z₀ n‖ + ‖b n‖ + ‖e n‖ := by
                linarith [norm_add_le (a n • vectorDisturbedTraj a b e z₀ n) (b n)]
          _ = |a n| * ‖vectorDisturbedTraj a b e z₀ n‖ + ‖b n‖ + ‖e n‖ := by
                rw [norm_smul, Real.norm_eq_abs]
          _ = a n * ‖vectorDisturbedTraj a b e z₀ n‖ + ‖b n‖ + ‖e n‖ := by
                rw [abs_of_nonneg (ha n).1]
          _ ≤ a n * ‖vectorDisturbedTraj a b e z₀ n‖ + B + E := by
                gcongr
                · exact hb n
                · exact he n
      have hstep : ‖vectorDisturbedTraj a b e z₀ (n + 1)‖ ≤ a n * M + B + E := by
        have hmul : a n * ‖vectorDisturbedTraj a b e z₀ n‖ ≤ a n * M :=
          mul_le_mul_of_nonneg_left ih (ha n).1
        change ‖a n • vectorDisturbedTraj a b e z₀ n + b n + e n‖ ≤ a n * M + B + E
        linarith
      calc
        ‖vectorDisturbedTraj a b e z₀ (n + 1)‖ ≤ a n * M + B + E := hstep
        _ ≤ ρ * M + B + E := by
              have h : a n * M ≤ ρ * M :=
                mul_le_mul_of_nonneg_right (ha n).2 hM0
              linarith
        _ ≤ M := by
              dsimp only [M]
              simpa [abs_of_nonneg (norm_nonneg z₀), add_assoc] using
                StreamingFeedback.bound_recurrence ‖z₀‖ (B + E) ρ hρ1

end VectorDisturbance

/-! ## 4. 内部重编码闭环与外部硬反馈 -/

/-- 内部预测动作重编码后的自反馈修正：`r(z)=z+κ(E(D(z))-z)`。
E/D 是任意确定性重编码/解码映射，不保证它们与真实世界一致。 -/
def internalCorrection {Z : Type*} [AddCommGroup Z] [Module ℝ Z]
    (encode : Z → Z) (κ : ℝ) (z : Z) : Z :=
  z + κ • (encode z - z)

/-- 若重编码恰好恒等，内部软自反馈不改变状态；零创新不证明外部预测正确。 -/
theorem internalCorrection_zero_innovation {Z : Type*}
    [AddCommGroup Z] [Module ℝ Z] (encode : Z → Z) (κ : ℝ) (z : Z)
    (h : encode z = z) : internalCorrection encode κ z = z := by
  simp [internalCorrection, h]

/-- 外部观测目标 y 的比例校正；与内部 E(D(z)) 不同，y 必须来自真实新观测
或独立验证器。 -/
def externalCorrection {Z : Type*} [AddCommGroup Z] [Module ℝ Z]
    (κ : ℝ) (z y : Z) : Z :=
  z + κ • (y - z)

section VectorFeedback

variable {Z : Type*} [NormedAddCommGroup Z] [NormedSpace ℝ Z]

theorem externalCorrection_error (κ : ℝ) (z y : Z) :
    externalCorrection κ z y - y = (1 - κ) • (z - y) := by
  unfold externalCorrection
  module

theorem externalCorrection_error_norm (κ : ℝ) (z y : Z) :
    ‖externalCorrection κ z y - y‖ = |1 - κ| * ‖z - y‖ := by
  rw [externalCorrection_error, norm_smul, Real.norm_eq_abs]

/-- κ∈[0,1] 时外部校正不增大到观测目标 y 的误差；这是相对 y 的误差，
不是相对真实世界状态或安全约束的距离。 -/
theorem externalCorrection_nonexpansive (κ : ℝ) (z y : Z)
    (hκ0 : 0 ≤ κ) (hκ1 : κ ≤ 1) :
    ‖externalCorrection κ z y - y‖ ≤ ‖z - y‖ := by
  rw [externalCorrection_error_norm]
  have h : |1 - κ| ≤ 1 := by
    rw [abs_le]
    constructor <;> linarith
  exact mul_le_of_le_one_left (norm_nonneg _) h

theorem externalCorrection_full (z y : Z) : externalCorrection 1 z y = y := by
  simp [externalCorrection]

theorem externalCorrection_zero (z y : Z) : externalCorrection 0 z y = z := by
  simp [externalCorrection]

end VectorFeedback

/-! ## 5. 解码传播与离散决策间隔 -/

/-- Lipschitz decoder 把 Z 轨迹误差转为有界连续输出误差。 -/
theorem decoder_error_bound {Z Y : Type*} [NormedAddCommGroup Z]
    [NormedAddCommGroup Y] (D : Z → Y) {L : NNReal}
    (hD : LipschitzWith L D) (z y : Z) :
    ‖D z - D y‖ ≤ (L : ℝ) * ‖z - y‖ := by
  simpa [dist_eq_norm] using hD.dist_le_mul z y

/-- 二元阈值 decoder 的稳定性：若当前 z 与决策边界至少相距 m>0，
且另一状态 z' 满足 |z'-z|<m，则二者都在阈值上方。
多分类动作 token 的 logit margin 版本需要逐个 logit 比较，不在此定理内。 -/
theorem binary_decision_stable (m z z' threshold : ℝ) (hm : 0 < m)
    (hz : threshold + m ≤ z) (hzz : |z' - z| < m) :
    threshold < z ∧ threshold < z' := by
  have hzth : threshold < z := by linarith
  have hbelow : z - z' < m := by
    have := (abs_lt.mp hzz).1
    linarith
  have hz'th : threshold < z' := by linarith
  exact ⟨hzth, hz'th⟩

end ActionFeedbackCore
