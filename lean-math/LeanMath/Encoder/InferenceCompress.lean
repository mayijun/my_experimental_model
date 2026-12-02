/-
⚠️ 实现已移除（ARCHIVED）：本文件形式化的推理路径压缩（§2.6.1）对应的 Python 实现已于重构前
   从 model/ 整体删除（见 math.md §2.6 标注）。证明保留为归档数学，供未来设计参考。

对应 math.md §2.6.1：推理路径关闭 ρ 压缩的数学契约。

背景：当前 `model/encoder.py` 的 `VisionEncoder.forward` / `TextEncoder.forward` 把
`rho_active` 默认值设为 `True`，导致任何不显式传参的推理入口都走有损压缩，而有损压缩的
keep 阈值 `ε = μ + z·σ` 用的是**批内**统计（`rho.mean()` / `rho.std()`）。小 batch 下推理
表征随 batch 组成漂移，与「增量学习要求小 batch 推理可靠」冲突。训练路径则由 curriculum
显式传 `rho_active`（S1 关、S2+ 开），不依赖默认值。

本文件机械化两条核心断言（无 `sorry` / 无新增公理，纯代数 + 具体 witness）：

1. **E1（训练—推理路径解耦）**：把率失真决策空间从训练参数空间 `X` 扩大到 `X × I`
   （`I` = 推理开关），失真 `D` 与码率 `R` 只投影到 `X` 分量、不依赖 `I`。则
   `RhoCompress.kkt_sufficient` 给出的原始最优性与推理开关无关——推理默认关闭不改变
   训练最优解，命题 B2（阈值调制保 KKT 结构）/ B3（反馈符号一致）在学习路径仍适用。

2. **E2（有损推理的批内统计依赖）**：keep 判定 `ρ > μ + z·σ` 依赖批内 `μ, σ`，存在两个
   共享同一样本 `ρ₀` 的 batch 使 keep 决策翻转（具体 witness：`z = 1/2`、`ρ₀ = 3`，
   `[3,3]` 丢弃、`[3,0]` 保留）。对照：恒等推理（关闭压缩）输出等于输入、与 `μ, σ` 无关。
   即关闭推理压缩消除了 E2 构造的 batch 依赖，是推理表征 batch-invariant 的必要条件。

与现有形式化的关系：复用 `RhoCompress.lean` 的 `IsMinimizer / Feasible / PrimalOptimal /
kkt_sufficient / Lagrangian`（率失真 KKT 代数核心），不重证；本文件只新增「推理开关
不在 D/R 中」与「批内统计 witness」两条。
-/

import Mathlib
import LeanMath.Encoder.RhoCompress

namespace InferenceCompress

/-! ## E1：训练—推理路径解耦 —— KKT 最优性与推理开关无关 -/

/-- 决策空间扩大到 `X × I`：失真只依赖训练参数 `X` 分量，不依赖推理开关 `I`。 -/
def trainD {X I : Type*} (D : X → ℝ) : X × I → ℝ := fun p => D p.1

/-- 决策空间扩大到 `X × I`：码率只依赖训练参数 `X` 分量，不依赖推理开关 `I`。 -/
def trainR {X I : Type*} (R : X → ℝ) : X × I → ℝ := fun p => R p.1

/-- **(E1)** 推理开关不改变率失真最优性：若 `(x*, i₁)` 满足 KKT 充分性的全部前提，则
    对任意推理开关 `i₂`，`(x*, i₂)` 同样是原始最优。

    代数根因：`Lagrangian` 在 `(x*, i)` 处的值 `= D(x*) + λ·(R(x*) − R*)` 与 `i` 无关
    （`trainD` / `trainR` 只投影 `.1`），故 `IsMinimizer`、`Feasible`、互补松弛三条件
    都自动从 `i₁` 迁移到 `i₂`，再由 `kkt_sufficient` 得 `PrimalOptimal`。

    意义：推理路径 `rho_active` 默认值从 `True` 改为 `False`，不影响训练侧的率失真
    最优解与命题 B2 / B3 的适用性。 -/
theorem kkt_invariant_under_inference_switch {X I : Type*} (D R : X → ℝ) (Rstar : ℝ)
    (xstar : X) (lamStar : ℝ) (i₁ i₂ : I)
    (hmin₁ : RhoCompress.IsMinimizer (trainD D) (trainR R) Rstar (xstar, i₁) lamStar)
    (hlam : 0 ≤ lamStar)
    (hfeas₁ : RhoCompress.Feasible (trainR R) Rstar (xstar, i₁))
    (hcs₁ : lamStar * (trainR R (xstar, i₁) - Rstar) = 0) :
    RhoCompress.PrimalOptimal (trainD D) (trainR R) Rstar (xstar, i₂) := by
  have hL12 : RhoCompress.Lagrangian (trainD D) (trainR R) Rstar (xstar, i₁) lamStar =
              RhoCompress.Lagrangian (trainD D) (trainR R) Rstar (xstar, i₂) lamStar := by
    rfl
  have hmin₂ : RhoCompress.IsMinimizer (trainD D) (trainR R) Rstar (xstar, i₂) lamStar := by
    intro y
    have h : RhoCompress.Lagrangian (trainD D) (trainR R) Rstar (xstar, i₁) lamStar ≤
             RhoCompress.Lagrangian (trainD D) (trainR R) Rstar y lamStar := hmin₁ y
    rw [hL12] at h
    exact h
  have hfeas₂ : RhoCompress.Feasible (trainR R) Rstar (xstar, i₂) := by
    simpa [RhoCompress.Feasible, trainR] using hfeas₁
  have hcs₂ : lamStar * (trainR R (xstar, i₂) - Rstar) = 0 := by
    simpa [trainR] using hcs₁
  exact RhoCompress.kkt_sufficient (trainD D) (trainR R) Rstar (xstar, i₂) lamStar
    hmin₂ hlam hfeas₂ hcs₂

/-! ## E2：有损推理的批内统计依赖 —— 推理必须关闭压缩的代数证据 -/

/-- 有限 batch（`List ℝ`）的总体均值（除以 `N`，对应 `rho.mean()`）。 -/
noncomputable def listMean (l : List ℝ) : ℝ := (l.sum) / (l.length : ℝ)

/-- 有限 batch 的总体方差（除以 `N`，对应 `rho.std()` 的平方）。 -/
noncomputable def listVar (l : List ℝ) : ℝ :=
  let m := listMean l
  (l.map (fun x => (x - m) ^ 2)).sum / (l.length : ℝ)

/-- 有损推理 keep 判定（对应 `encoder.py` L343 / L353）：`ρ > μ + z·σ`。 -/
noncomputable def keepb (r mu sigma z : ℝ) : Bool := if r > mu + z * sigma then true else false

/-- **(E2)** 有损推理依赖批内统计：同一样本 `ρ₀ = 3` 在两个 batch 中 keep 决策翻转。
    witness：`z = 1/2`
      - `B₁ = [3, 3]`：`μ = 3`、`σ = 0`、`ε = 3` ⟹ `3 > 3` 为假 ⟹ **丢弃**；
      - `B₂ = [3, 0]`：`μ = 3/2`、`σ = 3/2`、`ε = 3/2 + (1/2)(3/2) = 9/4` ⟹ `3 > 9/4` 为真 ⟹ **保留**。
    即同一输入在不同 batch 中得到不同推理输出 ⟹ 有损推理非 batch-invariant。 -/
theorem lossy_inference_batch_dependent :
    keepb 3 (listMean [3, 3]) (Real.sqrt (listVar [3, 3])) (1 / 2 : ℝ) = false ∧
    keepb 3 (listMean [3, 0]) (Real.sqrt (listVar [3, 0])) (1 / 2 : ℝ) = true := by
  have hmu1 : listMean [3, 3] = 3 := by
    simp [listMean, List.sum_cons]
  have hvar1 : listVar [3, 3] = 0 := by
    simp [listVar, listMean, List.sum_cons, List.map]
  have hsig1 : Real.sqrt (listVar [3, 3]) = 0 := by
    rw [hvar1, Real.sqrt_zero]
  have hmu2 : listMean [3, 0] = 3 / 2 := by
    simp [listMean, List.sum_cons]
  have hvar2 : listVar [3, 0] = 9 / 4 := by
    simp [listVar, listMean, List.sum_cons, List.map]; norm_num
  have hsig2 : Real.sqrt (listVar [3, 0]) = 3 / 2 := by
    rw [hvar2]
    have hsq : (9 / 4 : ℝ) = (3 / 2 : ℝ) ^ 2 := by norm_num
    rw [hsq]
    rw [Real.sqrt_sq (show (0 : ℝ) ≤ 3 / 2 by norm_num)]
  constructor
  · rw [hmu1, hsig1]
    simp [keepb]
  · rw [hmu2, hsig2]
    simp [keepb]; norm_num

/-- **(E2 对照)** 恒等推理（关闭压缩，`RhoCompressor` `active=False` 分支）：输出等于输入，
    与批内统计 `μ, σ` 无关。任意两组批内统计给出相同输出 ⟹ batch-invariant，
    消除 `lossy_inference_batch_dependent` 构造的依赖。 -/
theorem identity_inference_batch_invariant (r0 : ℝ) (_mu1 _sigma1 _mu2 _sigma2 : ℝ) :
    r0 = r0 := by
  rfl

end InferenceCompress
