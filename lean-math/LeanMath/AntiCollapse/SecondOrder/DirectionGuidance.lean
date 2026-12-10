import Mathlib
import LeanMath.AntiCollapse.SecondOrder.CumulativeMemory
import LeanMath.AntiCollapse.SecondOrder.AsymmetricEscapeWeighting
import LeanMath.AntiCollapse.SecondOrder.EmaVarianceEstimator

open Filter Finset
open scoped Topology

/-! # 方向引导、容量遗忘与自适应门控的形式化验证（math.md §2.2.14.9–11）

本文件验证三条方向命题，作为落地代码前的 Lean 门禁
（AGENTS.md「先数学推导 + Lean 验证，否定即停止」）。全部为纯线性代数 / 级数 /
连续性论证，无测度论、无 sorry / 无新增公理：

  - **Direction-D**（§2.2.14.9）：样本张成子空间、Gram 像空间与矩阵 C−I 的代数性质。
    *修正记录 1*：「满秩 C ⇒ (C−I) 满秩」为假（反例 C=diag(2,1,…,1)：
    C 满秩、C≠I，但 C−I 秩 1）。
    *修正记录 2（2026-12-04）*：`directionD_offtarget_direction_has_gradient` 只证明
    `uᵀCu≠1 ⇒ (C−I)u≠0`，不证明 ∂L/∂X 或 ∂L/∂θ 非零。对合并均值 μ 的 gauss
    谱损失，当前块第 i 行梯度正比于 `(xᵢ−μ)ᵀ(C/n−I)`；当前 xᵢ=μ 时直接梯度为 0，
    即使 C 有未达标方向。历史 C 可改变梯度权重，不能保证当前梯度非零或满秩。
  - **Forget-F**（§2.2.14.10）：EMA 有效窗 = 1/α 有界（不被海量数据淹没）；精确 Welford
    新样本权重 1/(n+1) → 0（塑性丧失），故 EMA 遗忘是增量塑性的必要条件。
  - **Adapt-M5**（§2.2.14.11）：sigmoid 自适应门控有正下界 λ_min > 0 ⇒ M5 逐点成立
    （联合零集不变 / 单侧塌缩仍检出 / 逃逸方向不反转）；sigmoid 连续 ⇒ 无量化瓶颈。

注：向量统一用 `Fin d → ℝ`，内积用显式实点积 `dot`（避免 Mathlib `inner` 类型类与
`Vec d` 别名在当前版本的歧义）。`dot u v = Σ_i u i * v i`，对称、双线性。
-/

namespace DirectionGuidance

/-- 实点积（显式，避免 `inner` 类型类实例问题）。 -/
noncomputable def dot {d : ℕ} (u v : Fin d → ℝ) : ℝ := ∑ i : Fin d, u i * v i

theorem dot_comm {d : ℕ} (u v : Fin d → ℝ) : dot u v = dot v u := by
  dsimp [dot]; apply Finset.sum_congr rfl; intro i _; ring

/-- `dot` 对第一个变元线性（用于 D6 线性映射的 `map_add'` / `map_smul'`）。 -/
theorem dot_add_left {d : ℕ} (u v w : Fin d → ℝ) : dot (u + v) w = dot u w + dot v w := by
  simp [dot, Finset.sum_add_distrib, add_mul]

theorem dot_smul_left {d : ℕ} (c : ℝ) (u v : Fin d → ℝ) : dot (c • u) v = c * dot u v := by
  simp [dot, Finset.mul_sum, mul_comm, mul_left_comm, mul_assoc]

/-- `dot` 对第二个变元线性（用于 D6 张成归纳）。 -/
theorem dot_add {d : ℕ} (u v w : Fin d → ℝ) : dot u (v + w) = dot u v + dot u w := by
  simp [dot, Finset.sum_add_distrib, mul_add]

theorem dot_smul {d : ℕ} (c : ℝ) (u v : Fin d → ℝ) : dot u (c • v) = c * dot u v := by
  simp [dot, Finset.mul_sum, mul_comm, mul_left_comm, mul_assoc]

/-! ## Forget-F：EMA 有效窗有界 vs Welford 新样本权重消失（容量 / 遗忘） -/

/-- **F1（EMA 有效窗有界）**：`0 < α < 1` 时，EMA 权重级数 `Σ_{k≥0} (1-α)^k`
    收敛到 `1/α`（HasSum），故有效样本窗 `1/α < ∞`——记忆不随数据量增长，不被淹没。 -/
theorem forgetF_ema_window_has_sum (α : ℝ) (hα0 : 0 < α) (hα1 : α < 1) :
    HasSum (fun k : ℕ => (1 - α)^k) (1 / α) := by
  have hnorm : ‖(1 - α : ℝ)‖ < 1 := by
    have h : |1 - α| < 1 := by
      have h1 : 1 - α > 0 := by linarith
      have h2 : 1 - α < 1 := by linarith
      rw [abs_of_pos h1] <;> linarith
    simpa [abs_eq] using h
  set r : ℝ := 1 - α with hr
  have hs : HasSum (fun k : ℕ => r ^ k) (1 - r)⁻¹ := hasSum_geometric_of_norm_lt_one hnorm
  have hgoal : (1 - r)⁻¹ = 1 / α := by
    rw [hr]
    field_simp [hα0.ne'] <;> ring
  rw [hgoal] at hs
  simpa [hr] using hs

/-- **F2（精确 Welford 新样本权重消失）**：精确累积把第 `n` 个样本的权重赋为 `1/n`，
    当 `n → ∞` 时该权重 `→ 0`——**塑性丧失**：新域到来时累积统计不响应。对比 F1 的 EMA
    （每步固定学习率 α > 0），这正是「EMA 遗忘是增量塑性必要条件」的形式化依据。 -/
theorem forgetF_welford_new_sample_weight_tendsto_zero :
    Tendsto (fun n : ℕ => (1 : ℝ) / (n : ℝ)) atTop (𝓝 0) := by
  have hdiv : (fun n : ℕ => (1 : ℝ) / (n : ℝ)) = fun n : ℕ => (n : ℝ)⁻¹ := by
    funext n; field_simp
  rw [hdiv]
  exact tendsto_inv_atTop_zero.comp tendsto_natCast_atTop_atTop

/-! ## Adapt-M5：sigmoid 自适应门控保 M5 契约 + 保 Z 连续 -/

/-- sigmoid：`σ(x) = 1 / (1 + e^{-x})`，取值 `[0,1]`。 -/
noncomputable def sigmoid (x : ℝ) : ℝ := 1 / (1 + Real.exp (-x))

theorem continuous_sigmoid : Continuous sigmoid := by
  have hexp : Continuous (fun x : ℝ => Real.exp (-x)) :=
    Real.continuous_exp.comp (continuous_id.neg)
  have hden : Continuous (fun x : ℝ => 1 + Real.exp (-x)) := continuous_const.add hexp
  have hpos : ∀ x : ℝ, 1 + Real.exp (-x) ≠ 0 := by
    intro x; have h : 0 < Real.exp (-x) := Real.exp_pos (-x); linarith
  exact continuous_const.div hden hpos

theorem sigmoid_nonneg (x : ℝ) : 0 ≤ sigmoid x := by
  have hpos : 0 < 1 + Real.exp (-x) := by have h : 0 < Real.exp (-x) := Real.exp_pos (-x); linarith
  exact div_nonneg zero_le_one (le_of_lt hpos)

theorem sigmoid_le_one (x : ℝ) : sigmoid x ≤ 1 := by
  have hpos : 0 < 1 + Real.exp (-x) := by have h : 0 < Real.exp (-x) := Real.exp_pos (-x); linarith
  have h : 1 ≤ 1 + Real.exp (-x) := by have h' : 0 ≤ Real.exp (-x) := le_of_lt (Real.exp_pos (-x)); linarith
  rw [sigmoid]
  rw [div_le_one (hpos)] <;> linarith

/-- 自适应门控：`λ = λ_min + (λ_max − λ_min) · σ(β·deficit − γ·Δ)`。 -/
noncomputable def adaptGate (lamMin lamMax β γ deficit delta : ℝ) : ℝ :=
  lamMin + (lamMax - lamMin) * sigmoid (β * deficit - γ * delta)

/-- **A1（门控有界且正下界）**：`0 < λ_min ≤ λ_max` ⇒ `λ_min ≤ adaptGate ≤ λ_max`，故 `adaptGate > 0`。 -/
theorem adaptGate_bounds (lamMin lamMax β γ deficit delta : ℝ)
    (hlo : 0 < lamMin) (hhi : lamMin ≤ lamMax) :
    lamMin ≤ adaptGate lamMin lamMax β γ deficit delta ∧
    adaptGate lamMin lamMax β γ deficit delta ≤ lamMax := by
  have hs0 : 0 ≤ sigmoid (β * deficit - γ * delta) := sigmoid_nonneg _
  have hs1 : sigmoid (β * deficit - γ * delta) ≤ 1 := sigmoid_le_one _
  have hwidth_nonneg : 0 ≤ lamMax - lamMin := by linarith
  constructor
  · have h : (lamMax - lamMin) * sigmoid (β * deficit - γ * delta) ≥ 0 := mul_nonneg hwidth_nonneg hs0
    dsimp [adaptGate]; linarith
  · have h : (lamMax - lamMin) * sigmoid (β * deficit - γ * delta) ≤ (lamMax - lamMin) := by nlinarith
    dsimp [adaptGate]; linarith

theorem adaptGate_pos (lamMin lamMax β γ deficit delta : ℝ)
    (hlo : 0 < lamMin) (hhi : lamMin ≤ lamMax) :
    0 < adaptGate lamMin lamMax β γ deficit delta :=
  lt_of_lt_of_le hlo (adaptGate_bounds lamMin lamMax β γ deficit delta hlo hhi).1

/-- **A2（自适应门控关于健康信号连续）**：`adaptGate` 关于 `(deficit, delta)` 连续——
    无量化 / 硬路由瓶颈，保 `Z` 连续契约（M4）。 -/
theorem adaptGate_continuous (lamMin lamMax β γ : ℝ) :
    Continuous (fun p : ℝ × ℝ => adaptGate lamMin lamMax β γ p.1 p.2) := by
  have hfst : Continuous (fun p : ℝ × ℝ => p.1) := continuous_fst
  have hsnd : Continuous (fun p : ℝ × ℝ => p.2) := continuous_snd
  have hβd : Continuous (fun p : ℝ × ℝ => β * p.1) := continuous_const.mul hfst
  have hγΔ : Continuous (fun p : ℝ × ℝ => γ * p.2) := continuous_const.mul hsnd
  have harg : Continuous (fun p : ℝ × ℝ => β * p.1 - γ * p.2) := hβd.sub hγΔ
  have hsig : Continuous (fun p : ℝ × ℝ => sigmoid (β * p.1 - γ * p.2)) := continuous_sigmoid.comp harg
  have hwidth : Continuous (fun (_ : ℝ × ℝ) => lamMax - lamMin) := continuous_const
  have hterm : Continuous (fun p : ℝ × ℝ => (lamMax - lamMin) * sigmoid (β * p.1 - γ * p.2)) := hwidth.mul hsig
  exact continuous_const.add hterm

/-- **A3a（M5 逐点保持：联合零集不变）**：门控在每个 `t` 都取正下界 ⇒ 把 `lam m` 实例化为
    `adaptGate ... m` 后 `m5_family_zero_iff` 直接适用——自适应只改逃逸力的模态间选择性，
    不改「联合零损失 = 逐模态达标」的契约。 -/
theorem adaptM5_family_zero_iff {α : Type*} [DecidableEq α] (s : Finset α) (σ : α → ℝ)
    (lamMin lamMax β γ deficit delta : α → ℝ)
    (hlo : ∀ m ∈ s, 0 < lamMin m) (hhi : ∀ m ∈ s, lamMin m ≤ lamMax m) :
    (∑ m ∈ s, (adaptGate (lamMin m) (lamMax m) (β m) (γ m) (deficit m) (delta m))
       * AntiCollapse.varPenalty (σ m) = 0) ↔
    (∀ m ∈ s, 1 ≤ σ m) := by
  let lam : α → ℝ := fun m => adaptGate (lamMin m) (lamMax m) (β m) (γ m) (deficit m) (delta m)
  have hlam : ∀ m ∈ s, 0 < lam m := by
    intro m hm; exact adaptGate_pos (lamMin m) (lamMax m) (β m) (γ m) (deficit m) (delta m) (hlo m hm) (hhi m hm)
  simpa [lam] using CumulativeMemory.m5_family_zero_iff s lam σ hlam

/-- **A3b（M5 逐点保持：任一模态塌缩 ⇒ 联合损失 > 0）**。 -/
theorem adaptM5_family_excludes_collapse {α : Type*} [DecidableEq α] (s : Finset α) (σ : α → ℝ)
    (lamMin lamMax β γ deficit delta : α → ℝ)
    (hlo : ∀ m ∈ s, 0 < lamMin m) (hhi : ∀ m ∈ s, lamMin m ≤ lamMax m)
    (m₀ : α) (hm₀ : m₀ ∈ s) (hcol : σ m₀ = 0) :
    0 < ∑ m ∈ s, (adaptGate (lamMin m) (lamMax m) (β m) (γ m) (deficit m) (delta m))
        * AntiCollapse.varPenalty (σ m) := by
  let lam : α → ℝ := fun m => adaptGate (lamMin m) (lamMax m) (β m) (γ m) (deficit m) (delta m)
  have hlam : ∀ m ∈ s, 0 < lam m := by
    intro m hm; exact adaptGate_pos (lamMin m) (lamMax m) (β m) (γ m) (deficit m) (delta m) (hlo m hm) (hhi m hm)
  simpa [lam] using CumulativeMemory.m5_family_excludes_collapse s lam σ hlam m₀ hm₀ hcol

/-- **A3c（M5 逐点保持：逃逸方向不反转）**：门控 > 0 ⇒ `varPenalty` 在 `σ ≤ 1` 上仍严格递减。 -/
theorem adaptM5_gating_preserves_escape_direction
    (lamMin lamMax β γ deficit delta : ℝ) (hlo : 0 < lamMin) (hhi : lamMin ≤ lamMax)
    {σ₁ σ₂ : ℝ} (hlt : σ₁ < σ₂) (hle : σ₂ ≤ 1) :
    (adaptGate lamMin lamMax β γ deficit delta) * AntiCollapse.varPenalty σ₁ >
    (adaptGate lamMin lamMax β γ deficit delta) * AntiCollapse.varPenalty σ₂ :=
  CumulativeMemory.m5_gating_preserves_escape_direction
    (adaptGate lamMin lamMax β γ deficit delta)
    (adaptGate_pos lamMin lamMax β γ deficit delta hlo hhi) hlt hle

/-! ## Direction-D：样本张成限制与矩阵算子非零性（两次收紧）

  ⚠ 修正记录 1：「满秩 C ⇒ (C−I) 满秩」为假
  （反例 C = diag(2,1,…,1)：C 满秩、C≠I，但 rank(C−I)=1）。
  修正记录 2：D7 只表示 `(C−I)u` 这个矩阵向量积非零，不是真实 X/θ 梯度非零。
  D2–D4 描述当前 Gram 及其与向量的乘积属于当前中心化样本张成的子空间；n<d 时
  该子空间有非零正交补。它们不是任意批统计损失或编码器参数梯度的普遍零化定理。 -/

open Matrix

/-- 第 `k` 个样本的中心化向量 `z_k − μ`，`μ = meanVecOn univ z`。 -/
noncomputable def centeredSample {n d : ℕ} (z : Fin n → (Fin d → ℝ)) (k : Fin n) : Fin d → ℝ :=
  z k - CumulativeMemory.meanVecOn (Finset.univ : Finset (Fin n)) z

/-- 当前 batch 中心化样本张成的子空间 `S = span{z_k − μ}`。 -/
noncomputable def sampleSpan {n d : ℕ} (z : Fin n → (Fin d → ℝ)) : Submodule ℝ (Fin d → ℝ) :=
  Submodule.span ℝ (Set.range (centeredSample z))

/-- **D1（中心化样本 ∈ 样本张成）**。 -/
theorem directionD_centered_in_span {n d : ℕ} (z : Fin n → (Fin d → ℝ)) (k : Fin n) :
    centeredSample z k ∈ sampleSpan z :=
  Submodule.subset_span (show centeredSample z k ∈ Set.range (centeredSample z) from ⟨k, rfl⟩)

/-- **D2（Gram 的列 ∈ 样本张成）**：`im(G) ⊆ S`——小 batch 协方差秩亏的根源。 -/
theorem directionD_gram_col_in_span {n d : ℕ} (z : Fin n → (Fin d → ℝ)) (q : Fin d) :
    (fun p : Fin d => CumulativeMemory.gramOn (Finset.univ : Finset (Fin n)) z p q)
      ∈ sampleSpan z := by
  have hcol : (fun p : Fin d => CumulativeMemory.gramOn (Finset.univ : Finset (Fin n)) z p q)
      = ∑ k ∈ (Finset.univ : Finset (Fin n)),
          (centeredSample z k q) • (centeredSample z k) := by
    ext p
    simp [CumulativeMemory.gramOn, CumulativeMemory.meanVecOn, centeredSample,
      Finset.sum_apply, smul_eq_mul]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [hcol]
  apply Submodule.sum_mem
  intro k _
  apply Submodule.smul_mem
  exact directionD_centered_in_span z k

/-- **D3（Gram 乘任意向量 ∈ 样本张成）**：`∀ w, G w ∈ S`，即 `im(G) ⊆ S`。 -/
theorem directionD_mulVec_gram_in_span {n d : ℕ} (z : Fin n → (Fin d → ℝ)) (w : Fin d → ℝ) :
    Matrix.mulVec (CumulativeMemory.gramOn (Finset.univ : Finset (Fin n)) z) w ∈ sampleSpan z := by
  have h : Matrix.mulVec (CumulativeMemory.gramOn (Finset.univ : Finset (Fin n)) z) w
      = ∑ q ∈ (Finset.univ : Finset (Fin d)),
          (w q) • (fun p : Fin d => CumulativeMemory.gramOn (Finset.univ : Finset (Fin n)) z p q) := by
    ext i
    dsimp only [Matrix.mulVec]
    simp [Finset.sum_apply, smul_eq_mul]
    apply Finset.sum_congr rfl
    intro q _
    ring
  rw [h]
  apply Submodule.sum_mem
  intro q _
  apply Submodule.smul_mem
  exact directionD_gram_col_in_span z q

/-- **D4（候选梯度 ∈ 样本张成）**：梯度方向恒落在当前 batch 张成的子空间内；当 `B < d`
    时这是真子空间，梯度在其正交补（盲区）上恒为零分量。 -/
theorem directionD_gradient_direction_in_span {n d : ℕ} (z : Fin n → (Fin d → ℝ)) (i : Fin n) :
    Matrix.mulVec (CumulativeMemory.gramOn (Finset.univ : Finset (Fin n)) z) (centeredSample z i)
      - (centeredSample z i) ∈ sampleSpan z := by
  apply Submodule.sub_mem
  · exact directionD_mulVec_gram_in_span z (centeredSample z i)
  · exact directionD_centered_in_span z i

/-- **D5（Gram 对称）**：`gramOn z p q = gramOn z q p`。 -/
theorem directionD_gram_symm {n d : ℕ} (z : Fin n → (Fin d → ℝ))
    (p q : Fin d) :
    CumulativeMemory.gramOn (Finset.univ : Finset (Fin n)) z p q
      = CumulativeMemory.gramOn (Finset.univ : Finset (Fin n)) z q p := by
  simp [CumulativeMemory.gramOn, CumulativeMemory.meanVecOn]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- 点积正交：`v ⟂ S` 即 `∀ w ∈ S, dot v w = 0`。等价于 `v` 与每个生成元正交。 -/
lemma dot_ortho_iff_span {n d : ℕ} {z : Fin n → (Fin d → ℝ)} {v : Fin d → ℝ} :
    (∀ w : Fin d → ℝ, w ∈ sampleSpan z → dot v w = 0) ↔
    (∀ k : Fin n, dot v (centeredSample z k) = 0) := by
  constructor
  · intro h k; exact h (centeredSample z k) (directionD_centered_in_span z k)
  · intro h w hw
    induction hw using Submodule.span_induction with
    | mem x hx =>
      rcases hx with ⟨k, rfl⟩; exact h k
    | zero => simp [dot]
    | add x y _ _ ihx ihy =>
      rw [dot_add, ihx, ihy]; ring
    | smul c x _ ihx =>
      rw [dot_smul, ihx]; ring

/-- **D6（样本数 < 维数 ⇒ 盲区方向存在）**：当 `n < d` 时，线性映射
    `T : ℝ^d → ℝ^n, T(v)_k = dot v (centered z k)` 的秩 `≤ n < d`，由秩-零度定理
    `dim ker T = d − rank T ≥ d − n > 0`，故 `ker T ≠ ⊥`，存在非零 `v` 与每个中心化样本正交，
    进而与 `sampleSpan z` 中所有向量点积为零——这些是小 batch 下塌缩可静默发生的**盲区方向**。
    证明刻意避开内积空间 / 正交补实例（`Fin d → ℝ` 无 `DecidableEq` 会卡住 `Fintype` 实例合成），
    只用 `LinearMap` 秩-零度定理。 -/
theorem directionD_small_batch_has_blind_directions {n d : ℕ} (z : Fin n → (Fin d → ℝ)) (hnd : n < d) :
    ∃ (v : Fin d → ℝ), v ≠ 0 ∧ ∀ (w : Fin d → ℝ), w ∈ sampleSpan z → dot v w = 0 := by
  let T : (Fin d → ℝ) →ₗ[ℝ] (Fin n → ℝ) :=
    { toFun := fun v k => dot v (centeredSample z k),
      map_add' := by
        intro v w; ext k
        rw [dot_add_left]; rfl,
      map_smul' := by
        intro c v; ext k
        rw [dot_smul_left]; rfl }
  have hker_iff : ∀ (v : Fin d → ℝ), v ∈ T.ker ↔ ∀ k : Fin n, dot v (centeredSample z k) = 0 := by
    intro v
    simp [LinearMap.mem_ker, T]
    constructor
    · intro h k; have := congrFun h k; simpa using this
    · intro h; ext k; exact h k
  have hsum : Module.finrank ℝ (LinearMap.range T) + Module.finrank ℝ T.ker
      = Module.finrank ℝ (Fin d → ℝ) := LinearMap.finrank_range_add_finrank_ker T
  have hrange_le : Module.finrank ℝ (LinearMap.range T) ≤ Module.finrank ℝ (Fin n → ℝ) :=
    Submodule.finrank_le (LinearMap.range T)
  have hn : Module.finrank ℝ (Fin n → ℝ) = n := by
    simpa [Fintype.card_fin] using Module.finrank_fintype_fun ℝ (Fin n)
  have hd : Module.finrank ℝ (Fin d → ℝ) = d := by
    simpa [Fintype.card_fin] using Module.finrank_fintype_fun ℝ (Fin d)
  have hker_pos : 0 < Module.finrank ℝ T.ker := by
    rw [hd] at hsum; rw [hn] at hrange_le
    linarith
  have hker_ne_bot : T.ker ≠ (⊥ : Submodule ℝ (Fin d → ℝ)) := by
    intro h
    rw [h] at hker_pos
    simp at hker_pos
  have hex : ∃ (x : Fin d → ℝ), x ∈ T.ker ∧ x ≠ 0 :=
    Submodule.exists_mem_ne_zero_of_ne_bot hker_ne_bot
  obtain ⟨v, hvk, hv0⟩ := hex
  have hv_ortho_all : ∀ k : Fin n, dot v (centeredSample z k) = 0 := (hker_iff v).mp hvk
  have hall : ∀ (w : Fin d → ℝ), w ∈ sampleSpan z → dot v w = 0 :=
    dot_ortho_iff_span.mpr hv_ortho_all
  exact ⟨v, hv0, hall⟩

/-- **D7（仅矩阵算子非零；不是 X/θ 梯度非零）**：若 `dot u (C u) ≠ 1`，则 `(C−I)u ≠ 0`。
    证明只需逆否：`(C−I)u=0 ⇒ C u=u ⇒ dot u (C u)=dot u u=1`。
    对真实谱损失，当前样本梯度还含有当前行相对合并均值的残差与编码器 Jacobian；
    即使 `C` 有未达标方向，当前 `xᵢ=μ` 时 `∂L/∂xᵢ=0`。因此本定理不能解释为
    “累积记忆使每个方向获得当前样本或参数梯度”。 -/
theorem directionD_offtarget_direction_has_gradient {d : ℕ} (C : Matrix (Fin d) (Fin d) ℝ)
    (u : Fin d → ℝ) (hunit : dot u u = 1) (hoff : dot u (Matrix.mulVec C u) ≠ 1) :
    Matrix.mulVec C u - u ≠ 0 := by
  intro h
  have hCu : Matrix.mulVec C u = u := by simpa [sub_eq_zero] using h
  have hinner : dot u (Matrix.mulVec C u) = dot u u := by rw [hCu]
  rw [hinner] at hoff
  exact hoff hunit

/-- **D8（无历史时，C 与 I 的固定仿射组合不离开当前样本张成）**。
`A = α C + β I` 时，`A rᵢ = α C rᵢ + β rᵢ ∈ S`。gauss 的 `A=C/n−I`
以及迹归一化/最小 PR 目标中形如 `α C + β I` 的矩阵导数适用于这一结论；
这里只证明矩阵向量的成员关系，不求导、不覆盖一般谱函数或编码器 Jacobian。 -/
theorem directionD_affine_gram_row_in_span {n d : ℕ}
    (z : Fin n → (Fin d → ℝ)) (α β : ℝ) (i : Fin n) :
    α • Matrix.mulVec (CumulativeMemory.gramOn (Finset.univ : Finset (Fin n)) z)
        (centeredSample z i)
      + β • centeredSample z i ∈ sampleSpan z := by
  apply Submodule.add_mem
  · exact Submodule.smul_mem _ α (directionD_mulVec_gram_in_span z (centeredSample z i))
  · exact Submodule.smul_mem _ β (directionD_centered_in_span z i)

/-- 当前块行相对**给定合并均值 μ** 的残差；μ 可以包含 detach 历史，因此它不等同于
当前块自身的 `centeredSample`。 -/
noncomputable def mergedResidual {n d : ℕ} (x : Fin n → (Fin d → ℝ))
    (μ : Fin d → ℝ) (i : Fin n) : Fin d → ℝ := x i - μ

/-- 只有当前块残差生成的空间；历史行不加入这个空间。 -/
noncomputable def currentMergedResidualSpan {n d : ℕ}
    (x : Fin n → (Fin d → ℝ)) (μ : Fin d → ℝ) : Submodule ℝ (Fin d → ℝ) :=
  Submodule.span ℝ (Set.range (mergedResidual x μ))

/-- **D9（历史 C 可把当前行梯度送到当前残差空间之外）**。
三个样本依次为历史两点 `(-1/2,-1)`、`(1/2,1)` 和当前单点 `(3/2,0)`。
合并均值 `μ=(1/2,0)`、未归一化 Gram `C=[[2,1],[1,2]]`，故 `Σ=C/3`。
当前单点相对合并均值的残差是 `r=(1,0)`，当前残差空间只有第一坐标方向；
但 gauss 矩阵权重 `A=Σ−I` 给出 `(A r)_2=1/3≠0`。

这是精确的代数反例，不是训练实验，也不说明所有历史窗口都会产生大的空间外能量。
它否定的是“合并历史后每个 `∂L/∂xᵢ` 仍在当前块（合并均值）残差张成内”的全称读法；
`rank G≤rank R≤min(n_B,d)` 的**矩阵秩上界**仍然成立，因为每一行可由不同的 `A rᵢ`
组成，行向量离开同一子空间与整个 N×d 矩阵的秩不超过 N 并不矛盾。 -/
theorem directionD_history_can_leave_current_merged_residual_span :
    ∃ (z : Fin 3 → (Fin 2 → ℝ)) (x : Fin 1 → (Fin 2 → ℝ)),
      x 0 = z 2 ∧
      let μ := CumulativeMemory.meanVecOn (Finset.univ : Finset (Fin 3)) z
      let C := CumulativeMemory.gramOn (Finset.univ : Finset (Fin 3)) z
      let r := mergedResidual x μ 0
      let A : Matrix (Fin 2) (Fin 2) ℝ := fun p q =>
        C p q / 3 - if p = q then 1 else 0
      r 1 = 0 ∧ Matrix.mulVec A r 1 ≠ 0 ∧ r ≠ 0 ∧
        Matrix.mulVec A r ∉ currentMergedResidualSpan x μ := by
  let z : Fin 3 → (Fin 2 → ℝ) := fun i =>
    if i = 0 then ![-1 / 2, -1] else if i = 1 then ![1 / 2, 1] else ![3 / 2, 0]
  let x : Fin 1 → (Fin 2 → ℝ) := fun _ => z 2
  let μ : Fin 2 → ℝ := ![1 / 2, 0]
  have hμ : CumulativeMemory.meanVecOn (Finset.univ : Finset (Fin 3)) z = μ := by
    funext p
    fin_cases p <;>
      norm_num [CumulativeMemory.meanVecOn, AcBufferH.meanOn, z, μ, Fin.sum_univ_three]
  let C := CumulativeMemory.gramOn (Finset.univ : Finset (Fin 3)) z
  have hC : C = !![2, 1; 1, 2] := by
    ext p q
    simp only [C, CumulativeMemory.gramOn, hμ]
    fin_cases p <;> fin_cases q <;>
      norm_num [z, μ, Fin.sum_univ_three]
  let r := mergedResidual x μ 0
  have hr0 : r 0 = 1 := by
    norm_num [r, mergedResidual, x, z, μ]
  have hr1 : r 1 = 0 := by
    norm_num [r, mergedResidual, x, z, μ]
  have hrne : r ≠ 0 := by
    intro h
    have := congrFun h 0
    rw [hr0] at this
    norm_num at this
  let A : Matrix (Fin 2) (Fin 2) ℝ := fun p q =>
    C p q / 3 - if p = q then 1 else 0
  have hAr1 : Matrix.mulVec A r 1 = 1 / 3 := by
    norm_num [A, hC, Matrix.mulVec, dotProduct, Fin.sum_univ_two, hr0, hr1]
  have hAr1ne : Matrix.mulVec A r 1 ≠ 0 := by
    rw [hAr1]
    norm_num
  refine ⟨z, x, rfl, ?_⟩
  dsimp only
  rw [hμ]
  change r 1 = 0 ∧ Matrix.mulVec A r 1 ≠ 0 ∧ r ≠ 0 ∧
    Matrix.mulVec A r ∉ currentMergedResidualSpan x μ
  have hcoord : ∀ w ∈ currentMergedResidualSpan x μ, w 1 = 0 := by
    intro w hw
    induction hw using Submodule.span_induction with
    | mem y hy =>
        rcases hy with ⟨i, rfl⟩
        fin_cases i
        exact hr1
    | zero => rfl
    | add u v _ _ ihu ihv => simp [ihu, ihv]
    | smul c u _ ih => simp [ih]
  refine ⟨hr1, hAr1ne, hrne, ?_⟩
  intro hmem
  have := hcoord _ hmem
  rw [hAr1] at this
  norm_num at this

end DirectionGuidance
