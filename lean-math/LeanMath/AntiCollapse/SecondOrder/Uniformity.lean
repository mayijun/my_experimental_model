/-
Wang & Isola「对齐 + 均匀性」框架的根本化（math.md §2.2.9 第 3 点的深入）

Wang & Isola（ICML 2020, arXiv:2005.10242）证明：InfoNCE 对比损失在负样本数→∞时渐近分解为
两个独立目标——对齐 L_align = E‖f(x)-f(x⁺)‖² 与均匀性 L_unif = log E exp(-t‖f(x)-f(y)‖²)。
其中**均匀性是防塌缩的根本**：塌缩（所有特征相同）时 L_unif 取最大值，最小化它强制特征在
超球面上铺开。

更根本的统一视角（本文件推导 + 验证的根基）：

  塌缩 ⟺ 表征分布 p(Z) 熵退化 ⟺ 互信息 I(X;Z)=0。
  所有防塌缩正则（方差/协方差/Bures/均匀性/score）都是「最大化表征熵」这一根本目标在不同
  几何（欧氏/超球面/离散）与不同约束（二阶矩/球面/单纯形）下的代理：
    - 均匀性（超球面）→ 超球面最大熵 = 均匀分布；
    - VICReg/Bures（欧氏二阶矩）→ 欧氏最大熵 = 各向同性高斯 N(0,I)；
    - score（EBReg）→ 熵梯度的直接估计；
    - 离散均匀 → 防模态塌缩。

更优方案：把防塌缩统一到**分布匹配**框架——用核 MMD / 特征函数直接度量「经验表征分布」与
「最大熵目标分布」的距离（而非仅匹配二阶矩），最小化它。VICReg（多项式核）、均匀性（高斯
核）、Bures（协方差距离）都是其特例/近似。

本文件形式化 Wang-Isola 均匀性损失（精确 log-exp 形式）的塌缩分离性质，以及「对齐单独不足
以检测塌缩」（故均匀性不可省）这一根本命题。纯 ℝ 代数，不依赖测度论/微分熵。
-/

import Mathlib
import LeanMath.AntiCollapse.SecondOrder.EBReg

namespace Uniformity

open BigOperators

/-- Wang-Isola 均匀性损失（精确 log-exp 形式）：
    L_unif(z;t) = log( (1/n²) Σ_{i,j} exp(-t·‖z_i-z_j‖²) )。
    最小化它 ⟺ 最大化特征在超球面上的铺开度（构造排除塌缩）。 -/
noncomputable def unifLoss {n : ℕ} (z : Fin n → ℝ) (t : ℝ) : ℝ :=
  Real.log ((∑ i : Fin n, ∑ j : Fin n, Real.exp (-t * (z i - z j)^2)) / (n : ℝ)^2)

/-- 塌缩（所有特征相同）⟹ 均匀性损失 = 0（最大值）。
    即均匀性损失在塌缩时取到上确界，故最小化它构造上排除塌缩。 -/
theorem unifLoss_constant_zero {n : ℕ} (hn : n ≠ 0) (z : Fin n → ℝ)
    (h : EBReg.IsConstant z) (t : ℝ) : unifLoss z t = 0 := by
  unfold unifLoss
  rcases h with ⟨c, hc⟩
  have hsq : ∀ i j : Fin n, (z i - z j)^2 = 0 := by
    intro i j
    rw [hc, hc]
    simp
  have hsum : (∑ i : Fin n, ∑ j : Fin n, Real.exp (-t * (z i - z j)^2)) = (n : ℝ)^2 := by
    calc
      (∑ i : Fin n, ∑ j : Fin n, Real.exp (-t * (z i - z j)^2))
          = ∑ i : Fin n, ∑ j : Fin n, (1 : ℝ) := by
            apply Finset.sum_congr rfl
            intro i _
            apply Finset.sum_congr rfl
            intro j _
            rw [hsq i j]
            simp [Real.exp_zero]
      _ = (n : ℝ) * (n : ℝ) := by
            simp [Finset.sum_const, Finset.card_fin]
      _ = (n : ℝ)^2 := by ring
  rw [hsum]
  have hnz : (n : ℝ)^2 ≠ 0 := by
    have : (n : ℝ) ≠ 0 := by exact_mod_cast hn
    exact pow_ne_zero 2 this
  field_simp [hnz]
  exact Real.log_one

/-- 非塌缩（存在一对特征不同）+ t>0 ⟹ 均匀性损失 < 0（严格小于塌缩的 0）。
    与 unifLoss_constant_zero 合起来：均匀性损失在塌缩时 = 0、非塌缩时 < 0，严格分离。 -/
theorem unifLoss_nonconstant_neg {n : ℕ} (z : Fin n → ℝ)
    (h : ∃ i j : Fin n, z i ≠ z j) (ht : 0 < t) : unifLoss z t < 0 := by
  unfold unifLoss
  rcases h with ⟨i0, j0, hij⟩
  have hsq_pos : 0 < (z i0 - z j0)^2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hij)
  have hexp_lt : Real.exp (-t * (z i0 - z j0)^2) < 1 := by
    rw [Real.exp_lt_one_iff]
    have hpos : 0 < t * (z i0 - z j0)^2 := mul_pos ht hsq_pos
    linarith
  have hexp_le : ∀ i j : Fin n, Real.exp (-t * (z i - z j)^2) ≤ 1 := by
    intro i j
    rw [Real.exp_le_one_iff]
    have hnonneg : 0 ≤ t * (z i - z j)^2 := mul_nonneg (le_of_lt ht) (sq_nonneg (z i - z j))
    linarith
  -- 总和 < n²（每项 ≤1，且 (i0,j0) 项严格 <1）
  have hsum_lt : (∑ i : Fin n, ∑ j : Fin n, Real.exp (-t * (z i - z j)^2)) < (n : ℝ)^2 := by
    rw [show (n : ℝ)^2 = ∑ i : Fin n, ∑ j : Fin n, (1 : ℝ) by
        simp [Finset.sum_const, Finset.card_fin, pow_two]]
    exact Finset.sum_lt_sum
      (by
        intro i hi
        exact Finset.sum_le_sum (by intro j hj; exact hexp_le i j))
      (by
        refine ⟨i0, Finset.mem_univ i0, ?_⟩
        exact Finset.sum_lt_sum
          (by intro j hj; exact hexp_le i0 j)
          (by refine ⟨j0, Finset.mem_univ j0, hexp_lt⟩))
  have hn_ne : n ≠ 0 := by
    intro hn0
    subst hn0
    exact Fin.elim0 i0
  have hn2_pos : 0 < (n : ℝ)^2 := sq_pos_of_ne_zero (by exact_mod_cast hn_ne)
  have hmean_lt : (∑ i : Fin n, ∑ j : Fin n, Real.exp (-t * (z i - z j)^2)) / (n : ℝ)^2 < 1 := by
    rw [div_lt_one hn2_pos]
    exact hsum_lt
  have hmean_pos : 0 < (∑ i : Fin n, ∑ j : Fin n, Real.exp (-t * (z i - z j)^2)) / (n : ℝ)^2 := by
    exact div_pos
      (Finset.sum_pos
        (by
          intro i hi
          exact Finset.sum_pos (by intro j hj; exact Real.exp_pos (-t * (z i - z j)^2)) ⟨j0, Finset.mem_univ j0⟩)
        ⟨i0, Finset.mem_univ i0⟩)
      hn2_pos
  exact Real.log_neg hmean_pos hmean_lt

/-- 对齐损失（pairwise 距离平方和）在塌缩时 = 0：对齐单独无法检测塌缩。
    这正是「必须引入均匀性」的根本理由——塌缩时对齐损失最小（=0）但均匀性损失最大（=0），
    只有均匀性项能区分塌缩与非塌缩。复用 EBReg.constant_implies_zero_dist。 -/
theorem align_loss_collapse_zero {n : ℕ} (z : Fin n → ℝ) (h : EBReg.IsConstant z) :
    EBReg.pairwiseDistSqSum z = 0 := by
  exact EBReg.constant_implies_zero_dist z h

/-! ## 直接作用于归一化 readout 的均匀性（修复：读出塌缩的精确发生点）

实测（jepa_scratch_fix2b，step-250，B=32）：塌缩发生在 **readout 池化**——
`img_cls`（L2 归一化的均值池化读出）跨样本余弦 = 0.981，而 token 主干摊平 Z_c 的
rank-1 拟合 R² 仅 0.37（主干未塌、样本特异信息以小残差存在于 token，被均值池化洗掉）。
且 fresh-init（零训练）的 readout 余弦已 = 0.939：池化 N=1024 token 的 CLT 结构性塌缩
训练前就存在。现有反塌缩项（`psi_pooled_var` 作用在归一化前 pooled 的逐维方差、`align_*`
作用在投影后 `g_θ(CLS)`）都不直接惩罚 readout 的**方向**多样性；`align_gauss` 在 σ→0 处
逃逸梯度消失（`JEPAAntiCollapse.gaussPenalty_hasDerivAt_collapse`）。

修复：把 `uniformity_loss` **直接作用在归一化 readout `img_cls`/`txt_cls` 上**（新项
`readout_unif`，默认权重 0 向后兼容）。它恰好命中塌缩的可观测坐标 `readout_cos_img`，
且：
  - 是表征的连续函数（`unifLoss_continuous`）⇒ 保持 §2.6「Z 全程连续」契约，不引入量化；
  - 沿「样本分开」方向损失严格下降（`twoPointUnif_strictly_decreasing_in_spread`）⇒
    在塌缩点附近处处有非零逃逸梯度，不存在 gauss 式的梯度消失停滞。
下面两条定理是该修复的数学依据。 -/

/-- 两点均匀性损失的闭式：z = (0, s)，间距平方 s²，
    L = log((1 + exp(-t·s²))/2)。塌缩 s=0 时 L=log 1=0（最大）；分开时 L<0。 -/
noncomputable def twoPointUnif (t s : ℝ) : ℝ :=
  Real.log ((1 + Real.exp (-t * s ^ 2)) / 2)

/-- 严格单调性：t>0 时，两点间距平方越大（越分开），均匀性损失严格越小。
    即沿「分开」方向损失处处严格下降 ⇒ 塌缩点附近非零逃逸梯度，无平坦停滞。
    对比 `JEPAAntiCollapse.gaussPenalty_hasDerivAt_collapse`（gauss 在 σ=0 导数=0）。 -/
theorem twoPointUnif_strictly_decreasing_in_spread (t : ℝ) (ht : 0 < t) (s1 s2 : ℝ)
    (h : s1 ^ 2 < s2 ^ 2) : twoPointUnif t s2 < twoPointUnif t s1 := by
  unfold twoPointUnif
  have hneg : -t < 0 := by linarith
  have h1 : -t * s2 ^ 2 < -t * s1 ^ 2 := mul_lt_mul_of_neg_left h hneg
  have h2 : Real.exp (-t * s2 ^ 2) < Real.exp (-t * s1 ^ 2) := Real.exp_strictMono h1
  have h3 : (1 + Real.exp (-t * s2 ^ 2)) / 2 < (1 + Real.exp (-t * s1 ^ 2)) / 2 := by
    linarith
  have hp1 : 0 < (1 + Real.exp (-t * s2 ^ 2)) / 2 := by positivity
  have hp2 : 0 < (1 + Real.exp (-t * s1 ^ 2)) / 2 := by positivity
  exact Real.log_lt_log hp1 h3

/-- 均匀性损失关于表征 z 连续（n ≠ 0，即 batch 非空）：exp / 求和 / 除法 / log 都是
    连续运算，log 的自变量恒正（每项 exp>0，故和 > 0；n≠0 时分母 n²>0）。
    ⇒ 不引入量化/离散，保持 §2.6「Z 全程连续」契约。 -/
theorem unifLoss_continuous {n : ℕ} (hn : n ≠ 0) (t : ℝ) :
    Continuous (fun (z : Fin n → ℝ) => unifLoss z t) := by
  unfold unifLoss
  haveI : Nonempty (Fin n) := ⟨⟨0, Nat.pos_of_ne_zero hn⟩⟩
  let f : (Fin n → ℝ) → ℝ := fun z =>
    (∑ i : Fin n, ∑ j : Fin n, Real.exp (-t * (z i - z j)^2)) / (n : ℝ)^2
  have hf : Continuous f := by continuity
  have hpos : ∀ z, 0 < f z := by
    intro z
    have hexp_pos : ∀ (i j : Fin n), 0 < Real.exp (-t * (z i - z j)^2) :=
      fun i j => Real.exp_pos _
    have hinner_pos : ∀ (i : Fin n), 0 < ∑ j : Fin n, Real.exp (-t * (z i - z j)^2) := by
      intro i
      exact Finset.sum_pos (fun j _ => hexp_pos i j) Finset.univ_nonempty
    have hsum_pos : 0 < ∑ i : Fin n, ∑ j : Fin n, Real.exp (-t * (z i - z j)^2) :=
      Finset.sum_pos (fun i _ => hinner_pos i) Finset.univ_nonempty
    exact div_pos hsum_pos (by positivity)
  exact hf.log (fun z => ne_of_gt (hpos z))

/-! ## readout 空间配对跨模态对齐（命题 C，math.md §2.2.8 实现补强第 7 项）

实测 `cross_cos_sim`（配对 img-txt 投影余弦）从 0.51 降至 ~0：配对样本未被拉近。
`readout_unif` 只推开同模态对，无项拉配对跨模态对。补上
`pairAlign z w = (1/n) Σ_i (z_i - w_i)^2`（readout 已 L2 归一化，故与 `1-cos`
等价，因子 2 并入权重）。需证明：(1) 连续 → 保 §2.6 Z 连续；(2) ≥ 0 且配对时 = 0；
(3) 与 uniformity 之和不破坏塌缩排除——关键是存在「配对铺开」方向（w = z，z 非恒定）
使 pairAlign ≡ 0 而 unif < 0，故总和 < 0 = 塌缩值，对任意 λ ≥ 0 塌缩都不是极小。 -/

/-- 配对对齐损失（1D 模型；高维各坐标独立同证）：`pairAlign z w = (1/n) Σ_i (z_i - w_i)^2`。
    readout L2 归一化时 `1 - cos = ½‖u-v‖²`，与本式等价（因子 2 并入权重 λ）。 -/
noncomputable def pairAlign {n : ℕ} (z w : Fin n → ℝ) : ℝ :=
  (∑ i : Fin n, (z i - w i)^2) / (n : ℝ)

/-- pairAlign 非负：平方和均值。 -/
theorem pairAlign_nonneg {n : ℕ} (z w : Fin n → ℝ) : 0 ≤ pairAlign z w := by
  unfold pairAlign
  apply div_nonneg
  · exact Finset.sum_nonneg (fun i _ => sq_nonneg _)
  · positivity

/-- 完美配对（w = z）时 pairAlign = 0：配对对齐项在「txt 跟踪 img 的铺开」方向上恒为 0，
    不阻挡 uniformity 的逃逸梯度。 -/
theorem pairAlign_self_zero {n : ℕ} (hn : n ≠ 0) (z : Fin n → ℝ) : pairAlign z z = 0 := by
  unfold pairAlign
  have h : ∀ i : Fin n, (z i - z i)^2 = 0 := by intro i; simp
  have hsum : (∑ i : Fin n, (z i - z i)^2) = 0 := by
    rw [Finset.sum_congr rfl (fun i _ => h i)]; simp
  rw [hsum]
  simp

/-- pairAlign 关于 (z, w) 联合连续：逐坐标求值（`continuous_apply`）、减法、平方、
    有限和、除以非零常数 n 都是连续运算 ⇒ 不引入量化/离散，保持 §2.6「Z 全程连续」契约。 -/
theorem pairAlign_continuous {n : ℕ} (hn : n ≠ 0) :
    Continuous (fun p : (Fin n → ℝ) × (Fin n → ℝ) => pairAlign p.1 p.2) := by
  unfold pairAlign
  have hnz : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  have hterm : ∀ i : Fin n, Continuous (fun p : (Fin n → ℝ) × (Fin n → ℝ) => (p.1 i - p.2 i)^2) := by
    intro i
    apply Continuous.pow
    apply Continuous.sub
    · exact (continuous_apply i).comp continuous_fst
    · exact (continuous_apply i).comp continuous_snd
  have hsum_cont : Continuous (fun p : (Fin n → ℝ) × (Fin n → ℝ) =>
      ∑ i : Fin n, (p.1 i - p.2 i)^2) := by
    exact?
  apply Continuous.div
  · exact hsum_cont
  · exact continuous_const
  · intro _; exact hnz

/-- **塌缩排除不被破坏**：取「配对铺开」构型 w = z（txt 跟踪 img）且 z 非恒定，则
    `unifLoss z t + λ · pairAlign z z < 0`，而塌缩（z、w 同恒定且对齐）处两项皆为 0、
    总和 = 0。故对任意 λ（特别地 λ ≥ 0 的训练 regime），塌缩都不是 `unif + λ·pairAlign`
    的极小值——配对对齐项不会把表征重新锁死到塌缩点。逃逸完全由 uniformity 承担
    （`unifLoss_nonconstant_neg`），pairAlign 在该方向恒 0 不抵抗。 -/
theorem combined_excludes_collapse {n : ℕ} (hn : n ≠ 0) (z : Fin n → ℝ)
    (t l : ℝ) (ht : 0 < t) (hnc : ∃ i j : Fin n, z i ≠ z j) :
    unifLoss z t + l * pairAlign z z < 0 := by
  have h1 : unifLoss z t < 0 := unifLoss_nonconstant_neg z hnc ht
  have h2 : pairAlign z z = 0 := pairAlign_self_zero hn z
  rw [h2, mul_zero]
  linarith

end Uniformity
