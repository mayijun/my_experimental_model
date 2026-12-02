import Mathlib
import LeanMath.Encoder.RhoCompress

/-! # 跨模态训练速率对齐：编码器侧的统计同空间改造（math.md §2.11 方向 A / B / C）

⚠️ 实现已移除（ARCHIVED）：本文件形式化的方向 A/B/C（模态标定 / 健康调制 / per-modality 自适应码率）
   对应的 Python 实现已于重构前从 model/ 与 training/ 整体删除（见 math.md §2.11「实现状态·已移除」标注）。
   证明保留为归档数学，供未来设计参考；不参与当前代码的正确性验证。

对应 math.md §2.11 的核心命题。纯实线性代数 / 初等分析，不依赖测度论。
三个命名空间：
- `ModalityCalibration`：方向 A — 模态前端可逆仿射标定（保秩 ⇒ 不塌缩、光滑 ⇒ 保 Z 连续、
  方差失配 ⇒ Bures/ℓ2 距离上界）。
- `RhoThresholdModulation`：方向 B — Z 序列级健康信号调制 ρ 阈值（ρ 仍只作用于 input
  token、阈值调制保 keep 单调性与 KKT 结构、反馈符号一致：塌缩 ⇒ 少压缩）。
- `MultiModalRateControl`：方向 C — per-modality 自适应 λ（共享 λ 的代数障碍、可分问题
  块对角 KKT、per-modality 投影更新不动点 ⇒ 逐模态互补松弛；复用 `RhoCompress`）。
所有结论 `lake build` 通过、无 sorry / 无新增公理。 -/

open BigOperators Finset FiniteDimensional

/-! ========================================================================
    方向 A：模态前端可逆仿射标定
   ======================================================================== -/

namespace ModalityCalibration

/-- (A1) 可逆线性映射（左乘 / 右乘皆可）保持子空间的有限秩。
    含义：标定层 $u \mapsto A u + b$（$A$ 可逆）不会降低 batch 特征矩阵的有效秩，
    因此它本身不可能是塌缩的原因（塌缩 = 有效秩下降，见 §2.2.8）。 -/
theorem rank_preserved_by_invertible_left {K V W : Type*} [Field K]
    [AddCommGroup V] [Module K V] [AddCommGroup W] [Module K W] [FiniteDimensional K W]
    (e : W ≃ₗ[K] W) (f : V →ₗ[K] W) :
    Module.finrank K (LinearMap.range ((e : W →ₗ[K] W).comp f)) =
    Module.finrank K (LinearMap.range f) := by
  let e' : W →ₗ[K] W := e
  have h1 : LinearMap.range (e'.comp f) =
             Submodule.map e' (LinearMap.range f) := by
    apply Submodule.ext; intro y
    rw [LinearMap.mem_range, Submodule.mem_map]
    constructor
    · rintro ⟨x, hx⟩
      exact ⟨f x, LinearMap.mem_range.mpr ⟨x, rfl⟩, hx⟩
    · rintro ⟨z, hz, hy⟩
      have hz' : ∃ x, f x = z := by rwa [LinearMap.mem_range] at hz
      rcases hz' with ⟨x, hxz⟩
      have hgoal : e' (f x) = y := by
        have heq : e' (f x) = e' z := congrArg (fun w : W => e' w) hxz
        rw [heq]; exact hy
      exact ⟨x, hgoal⟩
  convert LinearEquiv.finrank_map_eq e (LinearMap.range f)

/-- (A2) 仿射映射 $x \mapsto A x + b$ 处处 $C^\infty$（光滑），$A$ 为连续线性映射。
    含义：标定层是输入的连续可微函数，与主干 / head 复合后 $Z$ 仍为输入的连续映射，
    不引入量化瓶颈，满足命题 1 的 $Z$ 连续性契约。 -/
theorem calibration_smooth {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (A : V →L[ℝ] V) (b : V) : ContDiff ℝ ⊤ (fun x : V => A x + b) :=
  A.contDiff.add contDiff_const

/-- 两对角谱之间的 Bures 距离平方：$d_B(\Lambda,\Mu)^2 = \sum_i (\sqrt{\lambda_i}-\sqrt{\mu_i})^2$。
    当 $\lambda_i = \sigma_i^2$ 时退化为 $\sum_i (\sigma_i-\sigma_i')^2 = \|\sigma-\sigma'\|_2^2$
    （对角协方差情形，与 CovarianceReg.lean 的 `buresPenalty` 同构）。 -/
noncomputable def crossBuresSq {n : ℕ} (lam mu : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, (Real.sqrt (lam i) - Real.sqrt (mu i)) ^ 2

/-- 非负标准差向量代入平方谱后，Bures 距离平方 = ℓ2 距离平方：
    $d_B(\sigma_I^2, \sigma_T^2)^2 = \|\sigma_I - \sigma_T\|_2^2$。 -/
lemma crossBuresSq_of_sq {n : ℕ} (σI σT : Fin n → ℝ)
    (hI : ∀ i, 0 ≤ σI i) (hT : ∀ i, 0 ≤ σT i) :
    crossBuresSq (fun i => (σI i) ^ 2) (fun i => (σT i) ^ 2) =
    ∑ i : Fin n, (σI i - σT i) ^ 2 := by
  have hsqrtI : ∀ i : Fin n, Real.sqrt ((σI i) ^ 2) = σI i := by
    intro i; rw [Real.sqrt_sq_eq_abs, abs_of_nonneg (hI i)]
  have hsqrtT : ∀ i : Fin n, Real.sqrt ((σT i) ^ 2) = σT i := by
    intro i; rw [Real.sqrt_sq_eq_abs, abs_of_nonneg (hT i)]
  unfold crossBuresSq
  apply Finset.sum_congr rfl
  intro i _
  rw [hsqrtI i, hsqrtT i]

/-- ℓ2 Minkowski 不等式（有限和）：$\|a+b\|_2 \le \|a\|_2+\|b\|_2$。
    由 Cauchy–Schwarz 推出。 -/
lemma minkowski {n : ℕ} (a b : Fin n → ℝ) :
    Real.sqrt (∑ i : Fin n, (a i + b i) ^ 2) ≤
    Real.sqrt (∑ i : Fin n, (a i) ^ 2) + Real.sqrt (∑ i : Fin n, (b i) ^ 2) := by
  set SA := ∑ i : Fin n, (a i) ^ 2 with hSA
  set SB := ∑ i : Fin n, (b i) ^ 2 with hSB
  set Sab := ∑ i : Fin n, a i * b i with hSab
  have hSA0 : 0 ≤ SA := by dsimp only [SA]; exact Finset.sum_nonneg (fun i _ => sq_nonneg (a i))
  have hSB0 : 0 ≤ SB := by dsimp only [SB]; exact Finset.sum_nonneg (fun i _ => sq_nonneg (b i))
  have hcs : (Sab) ^ 2 ≤ SA * SB := by
    dsimp only [Sab, SA, SB]
    exact sum_mul_sq_le_sq_mul_sq univ a b
  have h1 : Sab ≤ Real.sqrt SA * Real.sqrt SB := by
    have h : Sab ≤ Real.sqrt (Sab ^ 2) := by
      rw [Real.sqrt_sq_eq_abs]; exact le_abs_self Sab
    have h2 : Real.sqrt (Sab ^ 2) ≤ Real.sqrt (SA * SB) := Real.sqrt_le_sqrt hcs
    have h3 : Real.sqrt (SA * SB) = Real.sqrt SA * Real.sqrt SB := by
      rw [Real.sqrt_mul] <;> linarith
    linarith
  have hsum : ∑ i : Fin n, (a i + b i) ^ 2 = SA + 2 * Sab + SB := by
    dsimp only [SA, SB, Sab]
    have : ∀ i : Fin n, (a i + b i) ^ 2 = (a i) ^ 2 + 2 * (a i * b i) + (b i) ^ 2 := by
      intro i; ring
    calc
      (∑ i, (a i + b i) ^ 2) = ∑ i, ((a i) ^ 2 + 2 * (a i * b i) + (b i) ^ 2) := by
        apply Finset.sum_congr rfl; intro i _; exact this i
      _ = (∑ i, (a i) ^ 2) + 2 * (∑ i, a i * b i) + (∑ i, (b i) ^ 2) := by
        simp [Finset.sum_add_distrib, Finset.mul_sum]
  rw [hsum]
  have h4 : SA + 2 * Sab + SB ≤ (Real.sqrt SA + Real.sqrt SB) ^ 2 := by
    have hsq : (Real.sqrt SA + Real.sqrt SB) ^ 2 = SA + 2 * (Real.sqrt SA * Real.sqrt SB) + SB := by
      have hSA2 : (Real.sqrt SA) ^ 2 = SA := Real.sq_sqrt hSA0
      have hSB2 : (Real.sqrt SB) ^ 2 = SB := Real.sq_sqrt hSB0
      nlinarith
    rw [hsq]; linarith
  have h5 : 0 ≤ (Real.sqrt SA + Real.sqrt SB) := by positivity
  have h6 : Real.sqrt ((Real.sqrt SA + Real.sqrt SB) ^ 2) = Real.sqrt SA + Real.sqrt SB := by
    rw [Real.sqrt_sq h5]
  simpa [h6] using Real.sqrt_le_sqrt h4

/-- (A3) 方差谱失配 ⇒ Bures 距离上界。对对角协方差，$d_B(\Sigma_I,\Sigma_T) = \|\sigma_I-\sigma_T\|_2$，
    再由 ℓ2 三角不等式：$d_B \le \|\sigma_I-\bar\sigma\|_2 + \|\sigma_T-\bar\sigma\|_2$。
    即把各模态方差谱对齐到共享目标 $\bar\sigma$ 会压缩两模态间的二阶分布距离。 -/
theorem var_mismatch_bures_bound {n : ℕ} (σI σT σbar : Fin n → ℝ)
    (hI : ∀ i, 0 ≤ σI i) (hT : ∀ i, 0 ≤ σT i) :
    Real.sqrt (crossBuresSq (fun i => (σI i) ^ 2) (fun i => (σT i) ^ 2)) ≤
    Real.sqrt (∑ i : Fin n, (σI i - σbar i) ^ 2) +
    Real.sqrt (∑ i : Fin n, (σT i - σbar i) ^ 2) := by
  have hrew : Real.sqrt (crossBuresSq (fun i => (σI i) ^ 2) (fun i => (σT i) ^ 2)) =
              Real.sqrt (∑ i : Fin n, (σI i - σT i) ^ 2) := by
    rw [crossBuresSq_of_sq σI σT hI hT]
  rw [hrew]
  have hdec : ∀ i : Fin n, σI i - σT i = (σI i - σbar i) + (σbar i - σT i) := by
    intro i; ring
  have hsum : (∑ i : Fin n, (σI i - σT i) ^ 2) =
             ∑ i : Fin n, ((σI i - σbar i) + (σbar i - σT i)) ^ 2 := by
    apply Finset.sum_congr rfl; intro i _; rw [hdec i]
  rw [hsum]
  have hsq : (∑ i : Fin n, (σbar i - σT i) ^ 2) = ∑ i : Fin n, (σT i - σbar i) ^ 2 := by
    apply Finset.sum_congr rfl; intro i _; ring
  simpa [hsq] using minkowski (fun i => σI i - σbar i) (fun i => σbar i - σT i)

end ModalityCalibration


/-! ========================================================================
    方向 B：Z 序列级健康信号调制 ρ 阈值
   ======================================================================== -/

namespace RhoThresholdModulation

/-- ρ 丢/留作用在 input token 上：被丢弃的 token 替换为常数 `mask`，
    编码器 $Z$ 只依赖"掩码后的输入"。这把"丢弃决策在输入侧"与"$Z$ 值域不变"分离，
    形式化 §2.11.2 命题 B1：$Z$ 从不被丢弃 / 量化。 -/
def masked (u mask : ℝ) (keep : Bool) : ℝ := if keep then u else mask

/-- (B1) $Z$ 只通过掩码后的输入依赖 keep 决策：两个产生相同掩码输入的配置，
    编码器输出相同。即丢弃决策作用于 input、$Z$ 的计算路径与值域不变。 -/
theorem rho_acts_on_input_not_z (enc : ℝ → ℝ)
    (u1 u2 mask : ℝ) (m1 m2 : Bool)
    (h : masked u1 mask m1 = masked u2 mask m2) :
    enc (masked u1 mask m1) = enc (masked u2 mask m2) := by
  rw [h]

/-- keep 判定（阈值参数化）：$\rho_t > \epsilon$。原实现阈值 $=\mu+z\sigma$（$z$ 的增函数），
    这里把阈值抽象为任意标量 $\epsilon$，便于注入由 $Z$ 健康信号调制的 $\epsilon(s)$。 -/
def keep_at_threshold (rho_t eps : ℝ) : Prop := rho_t > eps

/-- 阈值 $\epsilon \uparrow \Rightarrow$ keep 更难满足（单调不增），与 `RhoCompress.keep_antitone_in_z`
    同构。调制只是把常数阈值换成连续函数 $\epsilon(s)$，不破坏该单调性。 -/
theorem keep_antitone_in_threshold (rho_t : ℝ) (eps1 eps2 : ℝ) (h : eps1 ≤ eps2) :
    keep_at_threshold rho_t eps2 → keep_at_threshold rho_t eps1 := by
  intro h2; dsimp only [keep_at_threshold] at h2 ⊢; linarith

/-- 调制后的阈值：$\epsilon(s) = \epsilon_0 - \kappa \cdot \max(0, s_0 - s)$，$\kappa \ge 0$。
    $s$ 为 $Z$ 的序列级健康标量（塌缩时 $s$ 小）。 -/
noncomputable def mod_threshold (eps0 kappa s0 s : ℝ) : ℝ :=
  eps0 - kappa * max 0 (s0 - s)

/-- $\epsilon(s)$ 关于 $s$ 单调不减：$s \uparrow$（更健康）$\Rightarrow \epsilon \uparrow$（keep 更难）。
    即塌缩（$s \downarrow$）$\Rightarrow \epsilon \downarrow$（keep 更容易，保留更多）。 -/
theorem mod_threshold_monotone_in_s (eps0 kappa s0 : ℝ) (hk : 0 ≤ kappa)
    (s1 s2 : ℝ) (h : s1 ≤ s2) :
    mod_threshold eps0 kappa s0 s1 ≤ mod_threshold eps0 kappa s0 s2 := by
  dsimp only [mod_threshold]
  have hmax : max 0 (s0 - s2) ≤ max 0 (s0 - s1) := by
    apply max_le_max <;> linarith
  have hmul : kappa * max 0 (s0 - s2) ≤ kappa * max 0 (s0 - s1) := by
    exact mul_le_mul_of_nonneg_left hmax hk
  linarith

/-- keep 的 Bool 版本，便于表达"保留集合"的包含关系。 -/
noncomputable def keepb_at_threshold (rho_t eps : ℝ) : Bool :=
  if rho_t > eps then true else false

/-- `keepb` 与命题判定的桥：保留 ⟺ $\rho_t > \epsilon$。 -/
lemma keepb_iff (rho_t eps : ℝ) :
    keepb_at_threshold rho_t eps = true ↔ rho_t > eps := by
  dsimp only [keepb_at_threshold]; split_ifs <;> tauto

/-- (B3) 反馈符号一致：$s_1 \le s_2$（$s_1$ 更塌缩）时，凡在健康态 $s_2$ 被保留的 token，
    在塌缩态 $s_1$ 一定也被保留——塌缩触发保留更多，反馈方向指向逃逸塌缩。 -/
theorem feedback_sign_consistent (rho_t eps0 kappa s0 : ℝ) (hk : 0 ≤ kappa)
    (s1 s2 : ℝ) (hcoll : s1 ≤ s2) :
    keepb_at_threshold rho_t (mod_threshold eps0 kappa s0 s2) = true →
    keepb_at_threshold rho_t (mod_threshold eps0 kappa s0 s1) = true := by
  have hle : mod_threshold eps0 kappa s0 s1 ≤ mod_threshold eps0 kappa s0 s2 :=
    mod_threshold_monotone_in_s eps0 kappa s0 hk s1 s2 hcoll
  intro h2
  have hgt : rho_t > mod_threshold eps0 kappa s0 s2 := (keepb_iff _ _).mp h2
  have hgt2 : rho_t > mod_threshold eps0 kappa s0 s1 := by linarith
  exact (keepb_iff _ _).mpr hgt2

/-- (B2) 阈值调制不改变率失真优化的代数结构：对任意决策集 $X$ 与失真 / 码率函数 $D,R$，
    KKT 充分性（`RhoCompress.kkt_sufficient`）原样适用——调制只重参数化"选哪个 $x$"，
    不改变 $L(x,\lambda)=D(x)+\lambda(R(x)-R^*)$ 的形式。本定理直接把该充分性实例化到
    "阈值经 $s$ 调制后"的同一优化问题，证明结构不变。 -/
theorem modulation_preserves_kkt_structure {X : Type*} (D R : X → ℝ) (Rstar : ℝ)
    (xstar : X) (lamStar : ℝ)
    (hmin : RhoCompress.IsMinimizer D R Rstar xstar lamStar)
    (hlam : 0 ≤ lamStar)
    (hfeas : RhoCompress.Feasible R Rstar xstar)
    (hcs : lamStar * (R xstar - Rstar) = 0) :
    RhoCompress.PrimalOptimal D R Rstar xstar :=
  RhoCompress.kkt_sufficient D R Rstar xstar lamStar hmin hlam hfeas hcs

end RhoThresholdModulation


/-! ========================================================================
    方向 C：per-modality 自适应 λ（共享 λ 的代数障碍 + 块对角 KKT）
   ======================================================================== -/

namespace MultiModalRateControl

/-- 共享单一 λ 的代数障碍的有限 witness：两模态速率作为 λ 的仿射函数
    $R_I(\lambda)=4-\lambda$、$R_T(\lambda)=2-\lambda$，目标 $R_I^*=2$、$R_T^*=1$。
    不存在 $\lambda \ge 0$ 同时可行且（若 $\lambda>0$）两约束紧。 -/
def rateI (lam : ℝ) : ℝ := 4 - lam
def rateT (lam : ℝ) : ℝ := 2 - lam
def rIstar : ℝ := 2
def rTstar : ℝ := 1

/-- (C1) 共享 λ 一般无法同时命中两模态的紧约束：此 witness 下不存在 $\lambda \ge 0$
    既可行（$R_I \le R_I^* \wedge R_T \le R_T^*$）又在 $\lambda>0$ 时两约束同时紧。
    一般情形（$R_I(\lambda),R_T(\lambda)$ 截距 / 斜率不同）同此理：两个独立方程、
    一个未知标量，无公共解。 -/
theorem shared_lambda_generically_infeasible :
    ¬ ∃ (lam : ℝ), 0 ≤ lam ∧
      (rateI lam ≤ rIstar ∧ rateT lam ≤ rTstar) ∧
      (0 < lam → rateI lam = rIstar ∧ rateT lam = rTstar) := by
  intro ⟨lam, hnonneg, hfeas, hbind⟩
  by_cases hpos : 0 < lam
  · rcases hbind hpos with ⟨hI, hT⟩
    have hI' : rateI lam = 4 - lam := rfl
    have hrI : rIstar = 2 := rfl
    have hlam2 : lam = 2 := by linarith [hI, hI', hrI]
    rw [hlam2] at hT
    norm_num [rateT, rTstar] at hT
  · have hz : lam = 0 := by linarith
    rw [hz] at hfeas
    norm_num [rateI, rateT, rIstar, rTstar] at hfeas

/-- (C2) 可分多模态率失真问题的块对角 KKT：若每个模态各自达到原始最优
    （`RhoCompress.PrimalOptimal`，由逐模态 KKT 充分性保证），则联合配置
    $(x_I^*,x_T^*)$ 在联合可行集上失真最小。目标与约束按模态解耦是根因。 -/
theorem block_diagonal_kkt {XI XT : Type*}
    (DI RI : XI → ℝ) (DT RT : XT → ℝ) (rI rT : ℝ)
    (xI : XI) (xT : XT)
    (hI : RhoCompress.PrimalOptimal DI RI rI xI)
    (hT : RhoCompress.PrimalOptimal DT RT rT xT) :
    ∀ (yI : XI) (yT : XT),
      RI yI ≤ rI → RT yT ≤ rT →
      DI xI + DT xT ≤ DI yI + DT yT := by
  intro yI yT hyI hyT
  have hI' : DI xI ≤ DI yI := hI.2 yI hyI
  have hT' : DT xT ≤ DT yT := hT.2 yT hyT
  linarith

/-- (C3) per-modality 投影更新不动点 ⇒ 逐模态互补松弛：对每个模态独立应用
    `RhoCompress.update_fixedpoint_implies_cs`，各模态独立命中自身 KKT 条件，
    再由 (C2) 得联合最优。 -/
theorem per_modality_update_fixedpoint_implies_cs {XI XT : Type*}
    (DI RI : XI → ℝ) (DT RT : XT → ℝ) (rI rT : ℝ)
    (xI : XI) (xT : XT) (lamI lamT ηI ηT : ℝ)
    (hηI : 0 < ηI) (hηT : 0 < ηT)
    (hfpI : RhoCompress.ProjectedUpdate RI rI xI lamI ηI = lamI)
    (hfpT : RhoCompress.ProjectedUpdate RT rT xT lamT ηT = lamT)
    (hminI : RhoCompress.IsMinimizer DI RI rI xI lamI)
    (hminT : RhoCompress.IsMinimizer DT RT rT xT lamT) :
    (RI xI ≤ rI ∧ lamI * (RI xI - rI) = 0) ∧
    (RT xT ≤ rT ∧ lamT * (RT xT - rT) = 0) := by
  have hI := RhoCompress.update_fixedpoint_implies_cs DI RI rI xI lamI ηI hηI hfpI hminI
  have hT := RhoCompress.update_fixedpoint_implies_cs DT RT rT xT lamT ηT hηT hfpT hminT
  exact ⟨hI, hT⟩

end MultiModalRateControl
