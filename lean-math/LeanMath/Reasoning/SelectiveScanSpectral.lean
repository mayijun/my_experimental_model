/-
选择性扫描（mamba_ssm）后端的谱夹层契约：连续 SSM → ZOH 离散化的连续→离散桥接
（对应 math.md §3.7.4）。

主干 SSMBlock（model/encoder.py）当前用手写对角递推 z=a⊙z+b，a∈(δ,1-γ) 由
make_contractive_a 直接钳位。计划把内部扫描换成 mamba_ssm.selective_scan（真选择性
扫描，GPU 融合核）以取得规模化收益。mamba_ssm 的离散化是连续 SSM 的零阶保持（ZOH）：

    dx/dt = A x + B u,   A 对角, A_i < 0（Mamba2 取 A=-exp(A_log) 保证 A<0）
    Ā_i = exp(Δ_i · A_i),   Δ_i > 0 输入依赖（softplus 后 clip 到 [Δ_min, Δ_max]）

本文件机械化（无 sorry / 无新增公理，纯代数 / 实数 / exp 单调）回答门禁问题：
ZOH 离散化是否仍落在谱夹层内、是否保持与手写 SSMBlock 相同的收敛 + 反塌缩契约：

0. Ā_i = exp(Δ_i·A_i)，A_i<0、Δ_i>0 ⇒ 0 < Ā_i < 1（ZOH 自动落 (0,1)，类比
   LiquidTransient.contractionCoeff_in_unit_interval 的 α=exp(-Δt/τ)∈(0,1)）。
   ⇒ 上界 < 1（ρ<1，收敛契约自动满足）、下界 > 0（非单步塌缩）。
1. 给定 Δ_i∈[Δ_lo,Δ_hi]（Δ_lo>0）、A_i∈[A_lo,A_hi]（A_hi<0），指数 Δ_i·A_i 落
   [Δ_hi·A_lo, Δ_lo·A_hi]（f 对 Δ 减、对 A 增，极值在角点），exp 单调保序 ⇒
   Ā_i∈[exp(Δ_hi·A_lo), exp(Δ_lo·A_hi)]；选 δ、γ 使下界留余量、上界 <1-γ ⇒
   SpectralSandwich.sandwich 对 Ā 向量成立（谱夹层上下界同时夹）。
2. 上界 Ā_i ≤ 1-γ ⇒ SpectralSandwich.contracting（ρ<1，齐次前缀积 → 0，收敛）。
3. 退化等价：Δ、A 输入无关（常数）⇒ Ā 逐维为同一常数 c∈(0,1)，匹配 SSMBlock 的
   make_contractive_a 产生的逐维常数 a；且任意 a∈(0,1) 都可由某组 (Δ₀>0,A₀<0)
   经 ZOH 精确还原（满射性）⇒ mamba ZOH 路径严格包含手写路径，选择性是其上的
   严格推广，换实现不丢失既有行为、不破坏层混合与对外接口 x→Z。

工程边界（math.md §3.7.4 详述）：下界靠 Δ 硬 clip（Δ_min>0）而非直接钳 Ā，若
|A| 无界或 Δ_min 选失当仍可能 Ā→0 单步塌缩，故接入层须显式设 Δ_min 并叠加谱正则
L_spec=relu(||Ā||₂-(1-γ))² 软兜底（与 §3.7.3 同式）。
-/

import Mathlib
import LeanMath.Reasoning.SpectralSandwich

open scoped BigOperators

-- 本文件 `variable {ι} [Fintype ι] [DecidableEq ι]` 跨 zohVec 与夹层定理共享；
-- zohVec 本身不依赖有限性，仅 sandwich 系列需要，故个别定理的 section 变量会未用，
-- 属有意的共享声明，关闭该 linter 避免噪音。
set_option linter.unusedSectionVars false

namespace SelectiveScanSpectral

/-! ## 0. ZOH 离散化：Ā = exp(Δ·A) 自动落在 (0,1) -/

/-- 对角 ZOH 离散系数：Ā = exp(Δ · A)（连续 SSM dx/dt=Ax+Bu 的零阶保持，
    A 对角、A<0，Δ>0 为输入依赖步长）。标记 noncomputable 因其依赖 Real.exp。 -/
noncomputable def zohCoeff (Δ A : ℝ) : ℝ := Real.exp (Δ * A)

/-- **ZOH 离散化自动落 (0,1)**：A < 0、Δ > 0 ⇒ 0 < exp(Δ·A) < 1。
    上界 < 1（⇒ ρ<1，收敛契约自动满足，无需像手写 SSMBlock 那样显式钳上界）、
    下界 > 0（Ā 不一步到 0，非单步塌缩）。与 LiquidTransient 中
    `contractionCoeff_in_unit_interval`（α=exp(-Δt/τ)∈(0,1)）同构：都是「连续
    参数经 exp 离散化自动落 (0,1)」的连续→离散桥接。 -/
theorem zohCoeff_in_unit_interval (Δ A : ℝ) (hΔ : 0 < Δ) (hA : A < 0) :
    0 < zohCoeff Δ A ∧ zohCoeff Δ A < 1 := by
  have hprod : Δ * A < 0 := mul_neg_of_pos_of_neg hΔ hA
  have hpos : 0 < Real.exp (Δ * A) := Real.exp_pos (Δ * A)
  have hlt : Real.exp (Δ * A) < 1 := by
    rw [Real.exp_lt_one_iff]; linarith
  simp only [zohCoeff]
  exact ⟨hpos, hlt⟩

/-! ## 1. 逐维 ZOH 在 Δ、A 有界区间内满足谱夹层 -/

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- 逐维 ZOH 系数向量：Ā i = exp(Δ i · A i)。 -/
noncomputable def zohVec (Δ A : ι → ℝ) : ι → ℝ :=
  fun i => Real.exp (Δ i * A i)

/-- **逐维 ZOH 的指数区间夹**：给定 Δ i ∈ [Δ_lo, Δ_hi]（Δ_lo > 0）、
    A i ∈ [A_lo, A_hi]（A_hi < 0），则每维指数 Δ i·A i 落在
    [Δ_hi·A_lo, Δ_lo·A_hi]。注意上下界在角点交换：f(Δ,A)=Δ·A 对 Δ 严格减
    （A<0）、对 A 严格增（Δ>0），故最小值在 (Δ_hi, A_lo)、最大值在 (Δ_lo, A_hi)。
    exp 单调保序 ⇒ Ā i ∈ [exp(Δ_hi·A_lo), exp(Δ_lo·A_hi)]。这是选 δ、γ 使 Ā 落
    谱夹层的代数根基。 -/
lemma zohVec_exp_bounds (Δ A : ι → ℝ) (Δ_lo Δ_hi A_lo A_hi : ℝ)
    (hΔ_lo : 0 < Δ_lo) (hA_hi : A_hi < 0)
    (hΔ : ∀ i, Δ_lo ≤ Δ i ∧ Δ i ≤ Δ_hi)
    (hA : ∀ i, A_lo ≤ A i ∧ A i ≤ A_hi) (i : ι) :
    Δ_hi * A_lo ≤ Δ i * A i ∧ Δ i * A i ≤ Δ_lo * A_hi := by
  have hΔ_lo_i : Δ_lo ≤ Δ i := (hΔ i).1
  have hΔ_hi_i : Δ i ≤ Δ_hi := (hΔ i).2
  have hA_lo_i : A_lo ≤ A i := (hA i).1
  have hA_hi_i : A i ≤ A_hi := (hA i).2
  have hA_i_nonpos : A i ≤ 0 := le_of_lt (lt_of_le_of_lt hA_hi_i hA_hi)
  have hA_lo_nonpos : A_lo ≤ 0 := le_trans hA_lo_i hA_i_nonpos
  have hΔ_lo_nonneg : 0 ≤ Δ_lo := le_of_lt hΔ_lo
  have hΔ_i_nonneg : 0 ≤ Δ i := le_trans hΔ_lo_nonneg hΔ_lo_i
  have hΔ_hi_nonneg : 0 ≤ Δ_hi := le_trans hΔ_i_nonneg hΔ_hi_i
  -- f(Δ,A)=Δ·A 在 Δ∈[Δ_lo,Δ_hi]⊆ℝ≥0、A∈[A_lo,A_hi]⊆ℝ≤0 上对 Δ 减、对 A 增，
  -- 故最小值在 (Δ_hi, A_lo)、最大值在 (Δ_lo, A_hi)。nlinarith 自动处理符号。
  constructor
  · nlinarith
  · nlinarith

/-- **逐维 ZOH 落谱夹层**：若选 δ、γ 使 exp(Δ_hi·A_lo) > δ（下界留余量，δ>0）且
    exp(Δ_lo·A_hi) < 1-γ（上界留余量，γ>0），则 Ā 向量满足
    `SpectralSandwich.sandwich`（∀i, δ < Ā_i < 1）。
    这证明 mamba_ssm 路径在 Δ、A 有界时可被夹进与手写 SSMBlock 相同的谱夹层——
    上界保收敛、下界 δ 封死「Ā→0 一步塌成共享吸引子」（§3.7.3 防线 1）。 -/
theorem zohVec_sandwich (Δ A : ι → ℝ) (Δ_lo Δ_hi A_lo A_hi δ γ : ℝ)
    (hΔ_lo : 0 < Δ_lo) (hA_hi : A_hi < 0) (hδ_pos : 0 < δ) (hγ_pos : 0 < γ)
    (hΔ : ∀ i, Δ_lo ≤ Δ i ∧ Δ i ≤ Δ_hi)
    (hA : ∀ i, A_lo ≤ A i ∧ A i ≤ A_hi)
    (hδ : δ < Real.exp (Δ_hi * A_lo))
    (hγ : Real.exp (Δ_lo * A_hi) < 1 - γ) :
    SpectralSandwich.sandwich (zohVec Δ A) := by
  refine ⟨δ, hδ_pos, fun i => ?_⟩
  have hb := zohVec_exp_bounds Δ A Δ_lo Δ_hi A_lo A_hi hΔ_lo hA_hi hΔ hA i
  have hlo : Real.exp (Δ_hi * A_lo) ≤ Real.exp (Δ i * A i) :=
    Real.exp_le_exp.mpr hb.1
  have hup : Real.exp (Δ i * A i) ≤ Real.exp (Δ_lo * A_hi) :=
    Real.exp_le_exp.mpr hb.2
  have h_lt_lo : δ < Real.exp (Δ i * A i) := lt_of_lt_of_le hδ hlo
  have h_lt_one : Real.exp (Δ i * A i) < 1 := by
    calc Real.exp (Δ i * A i) ≤ Real.exp (Δ_lo * A_hi) := hup
         _ < 1 - γ := hγ
         _ < 1 := by linarith
  simp only [zohVec]
  exact ⟨h_lt_lo, h_lt_one⟩

/-! ## 2. 上界 ⇒ ρ<1（contracting，收敛契约） -/

/-- **ZOH 上界 ⇒ 收敛**：若每维 Ā_i ≤ 1-γ（0<γ≤1），则 Ā 向量满足
    `SpectralSandwich.contracting`（ρ<1，齐次解前缀积 → 0，由
    `SpectralSandwich.contracting_implies_iterates_tendsto_zero`）。
    上界单独即足够收敛（与 §3.7.3 上界语义一致）；下界 δ 另责反单步塌缩。 -/
theorem zohVec_upper_bound_implies_contracting (Δ A : ι → ℝ) (γ : ℝ)
    (hγ_pos : 0 < γ) (hγ_le_one : γ ≤ 1)
    (hupper : ∀ i, Real.exp (Δ i * A i) ≤ 1 - γ) :
    SpectralSandwich.contracting (zohVec Δ A) := by
  refine ⟨1 - γ, by linarith, by linarith, fun i => ?_⟩
  have hpos : 0 < Real.exp (Δ i * A i) := Real.exp_pos _
  have hle : Real.exp (Δ i * A i) ≤ 1 - γ := hupper i
  have habs : |Real.exp (Δ i * A i)| = Real.exp (Δ i * A i) := abs_of_pos hpos
  rw [zohVec, habs]
  exact hle

/-! ## 3. 退化等价：Δ、A 输入无关（常数）⇒ Ā 为常数，匹配 SSMBlock -/

/-- **常数退化**：若 Δ、A 为常数（Δ i = Δ₀, A i = A₀, Δ₀>0, A₀<0），则 Ā 逐维为同一
    常数 c = exp(Δ₀·A₀) ∈ (0,1)（由 `zohCoeff_in_unit_interval`）。
    这正是手写 SSMBlock `make_contractive_a` 产生的逐维常数 a∈(δ,1-γ) 的同构形式——
    当 mamba 的 Δ、A 退化为输入无关时，ZOH 路径与手写路径数值等价（逐维常数对角
    递推 z=c⊙z+b），故把内部扫描换成 mamba_ssm 不破坏既有收敛 / 反塌缩契约。 -/
theorem zoh_constant_degeneration (Δ A : ι → ℝ) (Δ₀ A₀ : ℝ)
    (hΔ₀ : 0 < Δ₀) (hA₀ : A₀ < 0)
    (hΔ : ∀ i, Δ i = Δ₀) (hA : ∀ i, A i = A₀) :
    ∃ c : ℝ, 0 < c ∧ c < 1 ∧ ∀ i, zohVec Δ A i = c := by
  let c : ℝ := Real.exp (Δ₀ * A₀)
  have hc := zohCoeff_in_unit_interval Δ₀ A₀ hΔ₀ hA₀
  refine ⟨c, hc.1, hc.2, fun i => ?_⟩
  simp only [zohVec, hΔ i, hA i]
  rfl

/-- **实现等价（满射性）**：任意给定手写 SSMBlock 的目标系数 a∈(0,1)，都存在
    Δ₀>0、A₀<0 使 ZOH 离散化精确还原它（取 A₀=-1, Δ₀=-log a > 0，因 a<1 ⇒ log a<0）。
    这证明 mamba ZOH 路径**严格包含**手写路径的全部可达系数——换实现不会丢失任何
    既有行为，选择性（输入依赖 Δ/A）是其上的严格推广（输入无关时退化为常数对角）。 -/
theorem exists_zoh_realizes (a : ℝ) (ha_pos : 0 < a) (ha_lt_one : a < 1) :
    ∃ Δ A : ℝ, 0 < Δ ∧ A < 0 ∧ Real.exp (Δ * A) = a := by
  let A : ℝ := -1
  let Δ : ℝ := -Real.log a
  have hlog_neg : Real.log a < 0 := Real.log_neg ha_pos ha_lt_one
  have hΔ_pos : 0 < Δ := by simp [Δ]; linarith
  have hA_neg : A < 0 := by norm_num
  have h_arg : Δ * A = Real.log a := by
    simp only [Δ, A]
    ring
  have h_eq : Real.exp (Δ * A) = a := by
    rw [h_arg, Real.exp_log ha_pos]
  exact ⟨Δ, A, hΔ_pos, hA_neg, h_eq⟩

end SelectiveScanSpectral
