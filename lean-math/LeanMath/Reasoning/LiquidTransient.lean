/-
液态时间常数叠加到 PsiLayer 瞬态段的数学核心（对应 math.md §3.16）。

把 LNN / CfC 的连续时间 ODE 经指数欧拉离散化后，得到逐时变系数的仿射递推：

    Z^(t+1) = (1 - λ_t) · Z^(t) + λ_t · f(Z^(t), x_t)         （液态离散形式）
            = α_t · Z^(t) + β_t                                 （α_t = 1 - λ_t，β_t = λ_t f）

它把 §3.12 隐式时间轴「恒定 M + 变输入」推广为「变算子 M_t + 变输入 b_t」。核心问题
（用户提出）：变系数下，谱夹层「λ_t ∈ (δ, 1-γ) 每步成立」是否仍足以保收敛 + 反塌缩？
本文件机械化（无 sorry / 无新增公理，纯代数 / 实数 / 范数）回答：

0. 连续→离散桥接：Δt>0, τ>0 ⇒ λ=1-exp(-Δt/τ) ∈ (0,1)，故 α=exp(-Δt/τ) ∈ (0,1)
   ——液态离散系数自动落在 (0,1)，谱夹层上下界的前提天然满足。
1. 变系数递推闭式：Z^(t) = (∏_{i<t} M_i) Z^(0) + Σ_{i<t} (∏_{j=i+1}^{t-1} M_j) b_i，
   推广 §3.12 `iterateSeq_eq_closedForm`（恒定 M 为特例，无重复证明）。
   ⇒ 「输入依赖但状态独立」的液态系数仍可被 PSCO 仿射幺半群前缀扫描（O(log T)）；
     状态依赖的 λ_t(Z) 才破坏扫描合法性。
2. 逐点上界 ⇒ 前缀积 → 0：∀t, 0 ≤ α_t ≤ c < 1 ⇒ ∏ α_i → 0（无需 α 恒定）。
   正面回答收敛方向 ✅。
3. 逐点下界 ⇒ 单步单射：∀i, α_i ≥ δ > 0 ⇒ 一步映射单射（不同输入不被映到同一点）。
   正面回答反塌缩（防单步塌缩）方向 ✅。
4. 液态映射 Lipschitz：f 为 LipschitzWith Lf、λ ∈ [0,1] ⇒ F(z)=(1-λ)z+λf(z) 是
   LipschitzWith ((1-λ)+λ·Lf)；λ>0 且 Lf<1 ⇒ 严格收缩。线性骨架（Lf=0）常数=1-λ<1。
5. 混合架构良定：液态瞬态段（收缩）∘ 恒定 M 渐近段（收缩）仍收缩（复用 Contractive），
   即把液态动力学局限在瞬态段不破坏 §3.7.3 PSCO 扫描与收敛契约。
-/

import Mathlib
import LeanMath.Reasoning.Affine
import LeanMath.Reasoning.Contractive
import LeanMath.Reasoning.TemporalHierarchy

open scoped BigOperators
open scoped NNReal

namespace LiquidTransient

universe u

/-! ## 0. 连续时间 ODE → 离散递推：液态时间常数的离散化自动落在谱夹层内 -/

/-- 液态离散因子：λ = 1 - exp(-Δt/τ)（指数欧拉离散化 LTC ODE 的保留因子）。
    标记 noncomputable 因其依赖 Real.exp。 -/
noncomputable def liquidFactor (Δt τ : ℝ) : ℝ := 1 - Real.exp (-(Δt / τ))

/-- 离散化界：Δt > 0、τ > 0 ⇒ 液态因子 λ ∈ (0, 1)。
    即 LNN 连续时间 ODE 经离散化后，每步保留因子自动落在 (0,1)——
    这是「液态动力学不破坏谱夹层」的连续→离散桥接：
    下界 λ > 0（≡ 收缩系数 α < 1，保收敛）、上界 λ < 1（≡ α > 0，防单步塌缩）。
    工程上再用 sigmoid 把 λ 夹到 [γ, 1-δ] 取得一致常数（命题 2 / 3 所需）。 -/
theorem liquidFactor_in_unit_interval (Δt τ : ℝ) (hΔt : 0 < Δt) (hτ : 0 < τ) :
    0 < liquidFactor Δt τ ∧ liquidFactor Δt τ < 1 := by
  have hpos : 0 < Δt / τ := div_pos hΔt hτ
  have hexp_lt_one : Real.exp (-(Δt / τ)) < 1 := by
    rw [Real.exp_lt_one_iff]
    linarith
  have hexp_pos : 0 < Real.exp (-(Δt / τ)) := Real.exp_pos _
  simp only [liquidFactor]
  constructor
  · linarith
  · linarith

/-- 收缩系数 α = 1 - λ = exp(-Δt/τ) ∈ (0, 1)：上界 < 1（收敛）、下界 > 0（非单步塌缩）。
    与 `liquidFactor_in_unit_interval` 互为表里（α = 1 - λ）。 -/
theorem contractionCoeff_in_unit_interval (Δt τ : ℝ) (hΔt : 0 < Δt) (hτ : 0 < τ) :
    let α := Real.exp (-(Δt / τ)); 0 < α ∧ α < 1 := by
  have hpos : 0 < Δt / τ := div_pos hΔt hτ
  have hexp_lt_one : Real.exp (-(Δt / τ)) < 1 := by
    rw [Real.exp_lt_one_iff]; linarith
  have hexp_pos : 0 < Real.exp (-(Δt / τ)) := Real.exp_pos _
  exact ⟨hexp_pos, hexp_lt_one⟩

/-! ## 1. 变系数仿射递推的闭式（推广 §3.12 恒定 M 到逐时变算子） -/

variable {K : Type*} [Field K]
variable {V : Type u} [AddCommGroup V] [Module K V]

/-- 变系数仿射递推：Z^(t+1) = M_t Z^(t) + b_t（每步线性算子 M_t 与偏移 b_t 均可不同）。
    液态时间常数把每步收缩系数从恒定 a_h 换成逐时 λ_t，即 M_t = (1 - λ_t) · id。
    当 λ_t 只依赖输入 x_t（状态独立）时，(M_t, b_t) 是已知序列 → 仿射幺半群前缀扫描合法；
    当 λ_t 依赖当前状态 Z^(t) 时，M_t 依赖前步输出 → 扫描的「元固定」假设破裂（§3.16 边界）。 -/
def iterateVary (M : ℕ → (V →ₗ[K] V)) (b : ℕ → V) : ℕ → V → V
  | 0, z => z
  | t + 1, z => M t (iterateVary M b t z) + b t

/-- 前缀有序积：prefixProd M t = M_{t-1} ∘ M_{t-2} ∘ ⋯ ∘ M_0（最新在左），齐次解的转移算子。 -/
def prefixProd (M : ℕ → (V →ₗ[K] V)) : ℕ → (V →ₗ[K] V)
  | 0 => 1
  | t + 1 => (M t).comp (prefixProd M t)

/-- 变系数卷积和（零初值强迫响应）：conv(0)=0，conv(t+1)=M_t conv(t) + b_t。
    闭式 = Σ_{i<t} (M_{t-1} ∘ ⋯ ∘ M_{i+1}) b_i（空积 = id）。 -/
def varyingConv (M : ℕ → (V →ₗ[K] V)) (b : ℕ → V) : ℕ → V
  | 0 => 0
  | t + 1 => M t (varyingConv M b t) + b t

lemma prefixProd_succ (M : ℕ → (V →ₗ[K] V)) (t : ℕ) :
    prefixProd M (t + 1) = (M t).comp (prefixProd M t) := rfl

lemma varyingConv_succ (M : ℕ → (V →ₗ[K] V)) (b : ℕ → V) (t : ℕ) :
    varyingConv M b (t + 1) = M t (varyingConv M b t) + b t := rfl

/-- **变系数递推的闭式**：Z^(t) = (prefixProd M t) Z^(0) + varyingConv M b t。
    这是 PSCO 关联扫描对「输入依赖但状态独立」液态系数的合法性根基：系数序列
    (M_t, b_t) 已知 ⇒ 仿射幺半群（§3.7.3 `Aff`）前缀扫描仍适用，O(log T) 并行深度保持。
    状态依赖的 λ_t(Z^(t)) 使 M_t 依赖前步输出，破坏此性质（见 §3.16 诚实边界）。 -/
theorem iterateVary_eq_closedForm (M : ℕ → (V →ₗ[K] V)) (b : ℕ → V) (t : ℕ) (z : V) :
    iterateVary M b t z = (prefixProd M t) z + varyingConv M b t := by
  induction t generalizing z with
  | zero => simp [iterateVary, prefixProd, varyingConv]
  | succ t ih =>
    rw [iterateVary, ih]
    have hlin : M t ((prefixProd M t) z + varyingConv M b t) =
        M t ((prefixProd M t) z) + M t (varyingConv M b t) := map_add (M t) _ _
    rw [hlin, prefixProd_succ, varyingConv_succ]
    rw [LinearMap.comp_apply]
    abel

/-- 恒定 M 是变系数的特例：M_t = M ⇒ prefixProd = powL M t、varyingConv = seqConv M b t，
    故 `iterateVary_eq_closedForm` 直接蕴含 §3.12 `iterateSeq_eq_closedForm`。
    这证明新定理是旧定理的**严格推广**，无重复证明。 -/
theorem varying_reduces_to_constant (M : V →ₗ[K] V) (b : ℕ → V) (t : ℕ) (z : V) :
    iterateVary (fun _ => M) b t z =
      (PSCO.powL M t) z + TemporalHierarchy.seqConv M b t := by
  have h1 : ∀ t : ℕ, prefixProd (fun _ : ℕ => M) t = PSCO.powL M t := by
    intro t; induction t with
    | zero => simp [prefixProd, PSCO.powL]
    | succ t ih => rw [prefixProd_succ, ih, PSCO.powL]
  have h2 : ∀ t : ℕ, varyingConv (fun _ : ℕ => M) b t = TemporalHierarchy.seqConv M b t := by
    intro t; induction t with
    | zero => simp [varyingConv, TemporalHierarchy.seqConv]
    | succ t ih =>
      rw [varyingConv_succ, ih]
      unfold TemporalHierarchy.seqConv
      rw [map_sum]
      have hshift : (∑ i ∈ Finset.range t, M ((PSCO.powL M (t - 1 - i)) (b i)))
                  = (∑ i ∈ Finset.range t, (PSCO.powL M (t - i)) (b i)) := by
        apply Finset.sum_congr rfl
        intro i hi
        have hit : i < t := Finset.mem_range.mp hi
        rw [← LinearMap.comp_apply, TemporalHierarchy.powL_comp_succ_sub M hit]
      rw [hshift]
      rw [show b t = (PSCO.powL M (t - t)) (b t) by simp [PSCO.powL]]
      rw [← Finset.sum_range_succ]
      apply Finset.sum_congr rfl
      intro i _
      simp [Nat.add_sub_cancel]
  rw [iterateVary_eq_closedForm (fun _ => M) b t z, h1 t, h2 t]

/-! ## 2. 逐点上界 ⇒ 前缀积趋于 0（液态瞬态段收敛的代数核心，ℝ） -/

/-- 前缀积：prodSeq a t = ∏_{i<t} a i（ℝ 交换，顺序无关）。 -/
def prodSeq (a : ℕ → ℝ) (t : ℕ) : ℝ := ∏ i ∈ Finset.range t, a i

/-- **逐点上界 ⇒ 前缀积 → 0**。
    若每步收缩系数 0 ≤ α_t ≤ c < 1（谱夹层上界 α_t ≤ 1-γ < 1 逐点成立，c = 1-γ 为一致常数），
    则齐次转移的前缀积 ∏_{i<t} α_i → 0。
    关键：**无需 α_t 恒定**——逐点上界 c < 1 已足够（对比 §3.11 `fast_decay` 需恒定 a）。
    正面回答「λ_t ∈ (δ,1-γ) 每步成立是否足以保收敛」：上界（收敛）方向 ✅。 -/
theorem product_tendsto_zero_of_pointwise_upper_bound (a : ℕ → ℝ) (c : ℝ)
    (ha_upper : ∀ t, 0 ≤ a t ∧ a t ≤ c) (hc : c < 1) (hc0 : 0 ≤ c) :
    Filter.Tendsto (fun t : ℕ => prodSeq a t) Filter.atTop (nhds (0 : ℝ)) := by
  have hge : ∀ t : ℕ, 0 ≤ prodSeq a t := by
    intro t; apply Finset.prod_nonneg; intro i _; exact (ha_upper i).1
  have hle : ∀ t : ℕ, prodSeq a t ≤ c ^ t := by
    intro t
    induction t with
    | zero => simp [prodSeq]
    | succ t ih =>
      have hps : prodSeq a (t + 1) = prodSeq a t * a t := by
        dsimp [prodSeq]
        exact Finset.prod_range_succ (f := a) (n := t)
      rw [hps]
      have hcpow : c ^ (t + 1) = c ^ t * c := by
        simp [pow_succ]
      rw [hcpow]
      have h1 : a t ≤ c := (ha_upper t).2
      have h2 : 0 ≤ prodSeq a t := hge t
      nlinarith
  have htz : Filter.Tendsto (fun t : ℕ => c ^ t) Filter.atTop (nhds (0 : ℝ)) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one hc0 hc
  have hle2 : ∀ t : ℕ, ‖prodSeq a t‖ ≤ c ^ t := by
    intro t; rw [Real.norm_of_nonneg (hge t)]; exact hle t
  exact squeeze_zero_norm hle2 htz

/-! ## 3. 逐点下界 ⇒ 单步单射（防单步塌缩，对角 / 逐元素情形） -/

section Diagonal
variable {ι : Type*}

/-- 液态单步映射（对角 / 逐元素）：(liquidStep α β z) i = α i * z i + β i。
    α 是逐维收缩系数（= 1 - λ），β 是逐维偏移。对应 PSCO 对角骨架的逐时版本。 -/
def liquidStep (α β : ι → ℝ) : (ι → ℝ) → (ι → ℝ) := fun z i => α i * z i + β i

/-- **逐点下界 ⇒ 单步单射（反单步塌缩）**。
    若 ∀ i, α i ≠ 0（由谱夹层下界 α i ≥ δ > 0 保证），则 liquidStep α β 单射：
    不同输入 z₁ ≠ z₂ 在一步内不会被映到同一点。
    这是 `make_contractive_a` 下界 δ（防 a→0 一步把所有 Z 拉到 b）的逐时版本：
    逐点 δ > 0 已足够，无需恒定 α。正面回答反塌缩（防单步塌缩）方向 ✅。 -/
theorem liquidStep_injective_of_nonzero (α β : ι → ℝ) (hα : ∀ i, α i ≠ 0) :
    Function.Injective (liquidStep α β) := by
  intro z w h
  have h_eq : ∀ i, α i * z i + β i = α i * w i + β i := by
    intro i; exact congr_fun h i
  have h_diff : ∀ i, α i * (z i - w i) = 0 := by
    intro i; have := h_eq i; linarith
  have hzw : ∀ i, z i = w i := by
    intro i
    have h1 : α i * (z i - w i) = 0 := h_diff i
    have h2 : z i - w i = 0 := (mul_eq_zero.mp h1).resolve_left (hα i)
    linarith
  exact funext hzw

/-- 谱夹层下界 δ > 0 ⇒ 逐维 α i ≠ 0（下界直接给出单射所需的非零条件）。 -/
theorem nonzero_of_lower_bound (α : ι → ℝ) (δ : ℝ) (hδ : 0 < δ)
    (hαδ : ∀ i, δ ≤ α i) (i : ι) : α i ≠ 0 := by
  have h1 : 0 < α i := lt_of_lt_of_le hδ (hαδ i)
  exact ne_of_gt h1

end Diagonal

/-! ## 4. 液态映射的 Lipschitz 常数（状态依赖 / 非线性情形） -/

section Lipschitz
variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- **液态映射的 Lipschitz 常数**。
    设 f 是 LipschitzWith Lf、lam ∈ [0,1]，则 F(z) = (1-lam)•z + lam•f(z) 是
    LipschitzWith ((1-lam) + lam·Lf)。
    - 线性骨架（f 为常值偏移，Lf = 0）：常数 = 1 - lam < 1（lam > 0），与命题 2 上界一致；
    - 残差 MLP 情形：需 f 自身收缩（Lf < 1，如谱归一化）才严格收缩（见下条推论）。 -/
theorem liquid_map_lipschitz {f : V → V} {Lf : ℝ≥0} (hf : LipschitzWith Lf f)
    {lam : ℝ} (hlam0 : 0 ≤ lam) (hlam1 : lam ≤ 1) :
    ∃ K : ℝ≥0, (K : ℝ) = (1 - lam) + lam * (Lf : ℝ) ∧
      LipschitzWith K (fun z : V => (1 - lam) • z + lam • f z) := by
  let K : ℝ≥0 := ⟨(1 - lam) + lam * (Lf : ℝ), by positivity⟩
  have hKval : (K : ℝ) = (1 - lam) + lam * (Lf : ℝ) := rfl
  refine ⟨K, hKval, ?_⟩
  apply LipschitzWith.of_dist_le_mul
  intro z w
  have hfz : dist (f z) (f w) ≤ (Lf : ℝ) * dist z w := hf.dist_le_mul z w
  have hfz' : ‖f z - f w‖ ≤ (Lf : ℝ) * ‖z - w‖ := by simpa [dist_eq_norm] using hfz
  have heq : ((1 - lam) • z + lam • f z) - ((1 - lam) • w + lam • f w)
          = (1 - lam) • (z - w) + lam • (f z - f w) := by
    have hstep : (1 - lam) • z + lam • f z - ((1 - lam) • w + lam • f w)
              = (1 - lam) • z - (1 - lam) • w + (lam • f z - lam • f w) := by abel
    rw [hstep, ← smul_sub, ← smul_sub]
  have hmain : ‖((1 - lam) • z + lam • f z) - ((1 - lam) • w + lam • f w)‖
      ≤ (K : ℝ) * ‖z - w‖ := by
    rw [heq]
    calc
      ‖(1 - lam) • (z - w) + lam • (f z - f w)‖
          ≤ ‖(1 - lam) • (z - w)‖ + ‖lam • (f z - f w)‖ := norm_add_le _ _
      _ = ‖(1 - lam : ℝ)‖ * ‖z - w‖ + ‖(lam : ℝ)‖ * ‖f z - f w‖ := by
        rw [norm_smul, norm_smul]
      _ = |1 - lam| * ‖z - w‖ + |lam| * ‖f z - f w‖ := by
        simp only [Real.norm_eq_abs]
      _ = (1 - lam) * ‖z - w‖ + lam * ‖f z - f w‖ := by
        rw [abs_of_nonneg (show 0 ≤ 1 - lam by linarith), abs_of_nonneg hlam0]
      _ ≤ (1 - lam) * ‖z - w‖ + lam * ((Lf : ℝ) * ‖z - w‖) := by
        have h3 : lam * ‖f z - f w‖ ≤ lam * ((Lf : ℝ) * ‖z - w‖) :=
          mul_le_mul_of_nonneg_left hfz' hlam0
        linarith
      _ = ((1 - lam) + lam * (Lf : ℝ)) * ‖z - w‖ := by ring
      _ = (K : ℝ) * ‖z - w‖ := by rw [hKval]
  simpa [dist_eq_norm] using hmain

/-- 液态映射严格收缩：lam > 0 且 Lf < 1 ⇒ Lipschitz 常数 < 1。
    故 m 步瞬态段的复合仍严格收缩（由 `Contractive.contraction_comp_contracting` 逐次复合），
    可安全馈入恒定 M 的渐近段扫描。 -/
theorem liquid_map_strictly_contracting {f : V → V} {Lf : ℝ≥0}
    (hf : LipschitzWith Lf f) {lam : ℝ} (hlam0 : 0 < lam) (hlam1 : lam ≤ 1) (hLf : (Lf : ℝ) < 1) :
    ∃ K : ℝ≥0, K < 1 ∧ LipschitzWith K (fun z : V => (1 - lam) • z + lam • f z) := by
  rcases liquid_map_lipschitz hf (le_of_lt hlam0) hlam1 with ⟨K, hKdef, hKlip⟩
  refine ⟨K, ?_, hKlip⟩
  have h : (K : ℝ) < 1 := by
    rw [hKdef]
    have h21 : lam * (Lf : ℝ) < lam * 1 := mul_lt_mul_of_pos_left hLf hlam0
    have h2 : lam * (Lf : ℝ) < lam := by rwa [mul_one] at h21
    linarith
  exact_mod_cast h

end Lipschitz

/-! ## 5. 混合架构良定：液态瞬态段 ∘ 恒定 M 渐近段仍收缩 -/

/-- **混合架构良定**：液态瞬态段 T（Lipschitz Kt < 1）后接恒定 M 渐近段 A（Lipschitz Ka < 1），
    复合 A ∘ T 仍是严格收缩（常数 Kt·Ka < 1）⇒ 整个 PsiLayer 的不动点收敛由两段各自继承。
    这是 `Contractive.contraction_comp_contracting` 的直接实例化，说明把液态动力学
    局限在瞬态段**不破坏** §3.7.3 渐近段的 PSCO 扫描与收敛契约。 -/
theorem transient_asymptotic_composition {α : Type u} [PseudoEMetricSpace α]
    {T A : α → α} {Kt Ka : ℝ≥0}
    (hT : LipschitzWith Kt T) (hA : LipschitzWith Ka A) (hKt : Kt < 1) (hKa : Ka < 1) :
    ∃ K : ℝ≥0, K < 1 ∧ LipschitzWith K (A ∘ T) :=
  Contractive.contraction_comp_contracting hA hT hKa hKt

end LiquidTransient
