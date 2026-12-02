/-
时间排斥（time-repulsion）：沿时间联合律的无标签反塌缩屏障
（H-JEPA arXiv:2610.06805 附录 L.6，对照 math.md §2.2.15）

背景：JEPA 预测目标在非平稳背景下容许「慢特征塌缩」——编码器只保留
episode 内可预测的背景 b、丢弃与动作/转移相关的前景 x_t（附录 L 定义 1，
χ = E_b[tr Var_t(z_t|b)] / tr Var_{b,t}(z_t) → 0 即精确塌缩）。附录 L 命题 1
证明：任何只看单个 embedding 边际分布 law(z) 的正则 R（VICReg / SIGReg /
谱势族 / GSP / 核谱势 / gauss / EMA 方差），对任意 μ₀ 使 R(μ₀)=0，都存在
编码器 E 与预测器 F（F 在状态变元上取恒等）使 L_pred=0 与 R(law(z))=0 同时
成立——塌缩是边际约束下的可行最优解，边际正则无法排除。屏障必须作用于 z
跨时间的联合分布。

time-repulsion（L_sim = (1/(T-1)) Σ_t ‖z_{t+1} − z_t‖²，权重 λ<0，奖励时变）
作用于相邻对 (z_t, z_{t+1}) 的联合律，无需动作标签。本文件形式化其核心结论
（纯 ℝ 代数 + 有限 witness，不依赖测度论，与 JEPAAntiCollapse.lean
LowVarianceEquilibrium.lean 同风格）：

1. 零集刻画：roughness(z) = 0 ⟺ z 在时间维上前 T 步恒定（忠实检测器）。
2. 变分正性：存在 t<T 使 z_{t+1}≠z_t ⇒ roughness(z) > 0。
3. 屏障：λ<0 时，含时变的表征的 L_sim 严格小于时间常数（塌缩）的 L_sim。
4. 命题 1 不适用性 witness：存在两条边际多重集完全相同、但 L_sim 不同的序列
   ⟹ L_sim 不是边际分布的函数 ⟹ 附录 L 命题 1 的构造不适用于它。
5. Z 连续契约：L_sim 是 z 分量的多项式 ⟹ 连续 ⟹ 不量化 Z（相容 §2.6）。
6. 小 batch 友善：批量 L_sim = 各序列 L_sim 的平均；序列 b 的损失只依赖 z_b
   （无交叉样本统计）⟹ 塌缩 floor 不随 batch 缩小（区别于 gauss/cov 的
   batch 协方差秩亏）。
7. 检测盲区分离：交叉样本边际方差可 >0（gauss 视为健康）而每条样本内部
   时间维恒定（L_sim=0，仍塌缩）——这正是本项目命题 C（位置共模读出塌缩）的
   regime，交叉样本边际正则对其盲，L_sim 直接可见。

诚实边界（math.md §2.2.15 详述）：L_sim 在精确塌缩点的一阶梯度也为 0
（与 gauss 同为二阶屏障）；它的价值不在一阶逃逸，而在 (a) 联合律免疫命题 1、
(b) 检测交叉样本边际正则盲的「样本内时间/位置塌缩」、(c) 无标签。H-JEPA 表 12
实测弱于有标签 IDM，作为互补而非替代；|λ|>1 会剥离 episode 身份。
-/

import Mathlib

namespace TimeRepulsion

open BigOperators Finset

/-! ## 0. 定义 -/

/-- 潜序列：时间步 t 的 d 维潜向量。 -/
def Seq (d : ℕ) := ℕ → (Fin d → ℝ)

/-- 前 T 步的 temporal roughness（time-repulsion 的未归一化形式）：
    Σ_{t<T} ‖z(t+1) − z(t)‖²。H-JEPA 的 L_sim = roughness / (T−1)（T≥2），
    归一化因子为正，不改变零集与严格不等式，故结论对二者同时成立。 -/
noncomputable def roughness {d : ℕ} (T : ℕ) (z : Seq d) : ℝ :=
  ∑ t ∈ Finset.range T, ∑ k : Fin d, (z (t + 1) k - z t k) ^ 2

/-- 标量序列的 roughness（d=1 的等价，便于 witness 的显式计算）。 -/
noncomputable def scRoughness (T : ℕ) (z : ℕ → ℝ) : ℝ :=
  ∑ t ∈ Finset.range T, (z (t + 1) - z t) ^ 2

/-- 标量经验边际多重集 = 前 T 个时间步取值的多重集（离散边际分布替身）。 -/
def scMarginal (T : ℕ) (z : ℕ → ℝ) : Multiset ℝ := (Finset.range T).val.map z

/-- d=1 时 roughness 退化为标量 scRoughness（坐标 0）。 -/
lemma roughness_d1_eq_scRoughness (T : ℕ) (z : ℕ → ℝ) :
    roughness T (fun t (_ : Fin 1) => z t) = scRoughness T z := by
  unfold roughness scRoughness
  apply Finset.sum_congr rfl
  intro t _
  rw [Fin.sum_univ_one]

/-! ## 1. 零集刻画：L_sim = 0 ⟺ 时间维恒定 -/

/-- 有限维向量分量平方和 = 0 ⟺ 向量为 0（纯 ℝ 代数）。 -/
lemma sq_sum_eq_zero_iff {d : ℕ} (a : Fin d → ℝ) :
    (∑ k : Fin d, (a k) ^ 2) = 0 ↔ a = 0 := by
  constructor
  · intro h
    have hle : ∀ k ∈ Finset.univ, 0 ≤ (a k) ^ 2 := fun k _ => sq_nonneg (a k)
    have hall : ∀ k ∈ Finset.univ, (a k) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg hle).mp h
    funext k
    exact sq_eq_zero_iff.mp (hall k (Finset.mem_univ k))
  · intro ha
    rw [ha]
    simp

lemma roughness_nonneg {d T : ℕ} (z : Seq d) : 0 ≤ roughness T z := by
  unfold roughness
  exact Finset.sum_nonneg (fun t _ => Finset.sum_nonneg (fun k _ => sq_nonneg _))

theorem roughness_eq_zero_iff_const {d T : ℕ} (z : Seq d) :
    roughness T z = 0 ↔ ∀ t ∈ Finset.range T, z (t + 1) = z t := by
  have hterm_nonneg : ∀ t ∈ Finset.range T,
      0 ≤ ∑ k : Fin d, (z (t + 1) k - z t k) ^ 2 :=
    fun t _ => Finset.sum_nonneg (fun k _ => sq_nonneg _)
  have hequiv : ∀ t ∈ Finset.range T,
      (∑ k : Fin d, (z (t + 1) k - z t k) ^ 2) = 0 ↔ z (t + 1) = z t := by
    intro t _
    have h1 : (∑ k : Fin d, (z (t + 1) k - z t k) ^ 2) = 0 ↔
        (fun k : Fin d => z (t + 1) k - z t k) = 0 :=
      sq_sum_eq_zero_iff (fun k => z (t + 1) k - z t k)
    have h2 : (fun k : Fin d => z (t + 1) k - z t k) = 0 ↔ z (t + 1) = z t := by
      constructor
      · intro hz; funext k; exact sub_eq_zero.mp (congrFun hz k)
      · intro hz; funext k; exact sub_eq_zero.mpr (congrFun hz k)
    exact h1.trans h2
  rw [roughness, Finset.sum_eq_zero_iff_of_nonneg hterm_nonneg]
  constructor
  · intro h t ht; exact (hequiv t ht).mp (h t ht)
  · intro h t ht; exact (hequiv t ht).mpr (h t ht)

theorem roughness_const_eq_zero {d T : ℕ} (z : Seq d) (c : Fin d → ℝ)
    (h : ∀ t, z t = c) : roughness T z = 0 := by
  rw [roughness_eq_zero_iff_const]
  intro t _
  exact (h (t + 1)).trans (h t).symm

/-! ## 2. 变分正性与屏障：λ<0 时变表征严格优于塌缩 -/

theorem roughness_pos_of_variation {d T : ℕ} (z : Seq d)
    (h : ∃ t ∈ Finset.range T, z (t + 1) ≠ z t) : 0 < roughness T z := by
  rcases h with ⟨t, ht, hne⟩
  let f : ℕ → ℝ := fun t' => ∑ k : Fin d, (z (t' + 1) k - z t' k) ^ 2
  have hdiff : (fun k : Fin d => z (t + 1) k - z t k) ≠ 0 := by
    intro hz
    apply hne
    funext k
    exact sub_eq_zero.mp (congrFun hz k)
  have hsum_ne_zero : f t ≠ 0 := (sq_sum_eq_zero_iff _).not.mpr hdiff
  have hsum_nonneg : 0 ≤ f t := Finset.sum_nonneg (fun k _ => sq_nonneg _)
  have hpos_inner : 0 < f t := lt_of_le_of_ne hsum_nonneg hsum_ne_zero.symm
  have hnn : ∀ t' ∈ Finset.range T, 0 ≤ f t' :=
    fun t' _ => Finset.sum_nonneg (fun k _ => sq_nonneg _)
  have hinner_le : f t ≤ ∑ t' ∈ Finset.range T, f t' := Finset.single_le_sum hnn ht
  have hmain : (∑ t' ∈ Finset.range T, f t') = roughness T z := by rfl
  rw [←hmain]
  exact lt_of_lt_of_le hpos_inner hinner_le

theorem barrier_prefers_variation {d T : ℕ} (z_col z_var : Seq d) (lam : ℝ)
    (hlam : lam < 0) (hcol : roughness T z_col = 0) (hvar : 0 < roughness T z_var) :
    lam * roughness T z_var < lam * roughness T z_col := by
  rw [hcol, mul_zero]
  exact mul_neg_of_neg_of_pos hlam hvar

/-! ## 3. 命题 1 不适用性：L_sim 不是边际分布的函数（有限 witness） -/

/-- witness 序列 A：时间展开 [0, 1, 0, 0, ...]（t≥2 恒 0）。 -/
def witA : ℕ → ℝ
  | 0 => 0
  | 1 => 1
  | _ => 0

/-- witness 序列 B：时间展开 [0, 0, 1, 1, ...]（t≥2 恒 1）。 -/
def witB : ℕ → ℝ
  | 0 => 0
  | 1 => 0
  | _ => 1

lemma witA_roughness : scRoughness 3 witA = 2 := by
  unfold scRoughness
  rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_zero]
  simp [witA]; norm_num

lemma witB_roughness : scRoughness 3 witB = 1 := by
  unfold scRoughness
  rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_zero]
  simp [witB]

lemma witA_marginal : scMarginal 3 witA = (0 : ℝ) ::ₘ 1 ::ₘ 0 ::ₘ ∅ := by
  unfold scMarginal
  have hr : (Finset.range 3).val = (0 : ℕ) ::ₘ 1 ::ₘ 2 ::ₘ ∅ := by decide
  rw [hr]
  simp [witA, Multiset.map_cons]

lemma witB_marginal : scMarginal 3 witB = (0 : ℝ) ::ₘ 0 ::ₘ 1 ::ₘ ∅ := by
  unfold scMarginal
  have hr : (Finset.range 3).val = (0 : ℕ) ::ₘ 1 ::ₘ 2 ::ₘ ∅ := by decide
  rw [hr]
  simp [witB, Multiset.map_cons]

/-- 多重集 {0,1,0} 与 {0,0,1} 相等（顺序无关）。 -/
lemma multiset_perm_eq : (0 : ℝ) ::ₘ 1 ::ₘ 0 ::ₘ ∅ = (0 : ℝ) ::ₘ 0 ::ₘ 1 ::ₘ ∅ := by
  exact (Multiset.ext).mpr (fun x => by
    simp [Multiset.count_cons]
    by_cases h0 : x = 0 <;> by_cases h1 : x = 1 <;> simp [h0, h1])

theorem witness_same_marginal_diff_roughness :
    scMarginal 3 witA = scMarginal 3 witB ∧ scRoughness 3 witA ≠ scRoughness 3 witB := by
  constructor
  · calc
      scMarginal 3 witA = (0 : ℝ) ::ₘ 1 ::ₘ 0 ::ₘ ∅ := witA_marginal
      _ = (0 : ℝ) ::ₘ 0 ::ₘ 1 ::ₘ ∅ := multiset_perm_eq
      _ = scMarginal 3 witB := witB_marginal.symm
  · rw [witA_roughness, witB_roughness]
    norm_num

/-- 推论：L_sim 作用于 d 维 roughness 时同样不是边际的函数——用 d=1 嵌入即可。 -/
theorem witness_d1_diff_roughness :
    scMarginal 3 witA = scMarginal 3 witB ∧
    roughness 3 (fun t (_ : Fin 1) => witA t) ≠
    roughness 3 (fun t (_ : Fin 1) => witB t) := by
  have hA : roughness 3 (fun t (_ : Fin 1) => witA t) = scRoughness 3 witA :=
    roughness_d1_eq_scRoughness 3 witA
  have hB : roughness 3 (fun t (_ : Fin 1) => witB t) = scRoughness 3 witB :=
    roughness_d1_eq_scRoughness 3 witB
  constructor
  · exact witness_same_marginal_diff_roughness.1
  · rw [hA, hB]
    exact witness_same_marginal_diff_roughness.2

/-! ## 4. Z 连续契约：L_sim 是 z 的多项式 ⟹ 连续（不量化 Z） -/

/-- 有限标量序列上的 roughness：z : Fin (n+1) → ℝ，Σ_{i<n} (z_{i+1} − z_i)²。 -/
noncomputable def roughnessFin (n : ℕ) (z : Fin (n + 1) → ℝ) : ℝ :=
  ∑ i : Fin n, (z ⟨i.val + 1, by omega⟩ - z (Fin.castSucc i)) ^ 2

theorem roughnessFin_continuous (n : ℕ) : Continuous (roughnessFin n) := by
  unfold roughnessFin
  continuity

/-- 有限 d 维序列上的 roughness。 -/
noncomputable def roughnessFinD (n d : ℕ) (z : Fin (n + 1) → (Fin d → ℝ)) : ℝ :=
  ∑ i : Fin n, ∑ k : Fin d, (z ⟨i.val + 1, by omega⟩ k - z (Fin.castSucc i) k) ^ 2

theorem roughnessFinD_continuous (n d : ℕ) : Continuous (roughnessFinD n d) := by
  unfold roughnessFinD
  continuity

/-! ## 5. 小 batch 友善：L_sim 按序列分解，floor 不随 batch 缩小 -/

/-- 批量 L_sim = 各序列 L_sim 的平均（归一化 1/B 为正常数，不改变零集）。 -/
noncomputable def batchRoughness (B T d : ℕ) (z : Fin B → Seq d) : ℝ :=
  (1 / (B : ℝ)) * ∑ b : Fin B, roughness T (z b)

theorem batchRoughness_zero_iff {B T d : ℕ} (z : Fin B → Seq d) (hB : 0 < B) :
    batchRoughness B T d z = 0 ↔ ∀ b : Fin B, roughness T (z b) = 0 := by
  have hBne : (B : ℝ) ≠ 0 := by
    have hpos : (0 : ℝ) < (B : ℝ) := by exact_mod_cast hB
    exact hpos.ne'
  have hnonneg : ∀ b ∈ Finset.univ, 0 ≤ roughness T (z b) :=
    fun b _ => roughness_nonneg (z b)
  have hequiv : (∑ b : Fin B, roughness T (z b)) = 0 ↔ ∀ b : Fin B, roughness T (z b) = 0 := by
    have h := (Finset.sum_eq_zero_iff_of_nonneg hnonneg)
    simpa using h
  constructor
  · intro h
    rw [batchRoughness] at h
    have hsum : (∑ b : Fin B, roughness T (z b)) = 0 :=
      (mul_eq_zero.mp h).resolve_left (one_div_ne_zero hBne)
    exact hequiv.mp hsum
  · intro h
    rw [batchRoughness]
    have hsum : (∑ b : Fin B, roughness T (z b)) = 0 := hequiv.mpr (fun b => h b)
    rw [hsum]
    ring

/-! ## 6. 检测盲区分离：交叉样本边际健康 ≠ 样本内时间未塌缩 -/

/-- 交叉样本边际方差（固定时间 t0、坐标 0）：gauss / cov 看的量。 -/
noncomputable def crossSampleVar (B : ℕ) (t0 : ℕ) (samples : Fin B → (ℕ → ℝ)) : ℝ :=
  let m := (∑ b : Fin B, samples b t0) / (B : ℝ)
  (∑ b : Fin B, (samples b t0 - m) ^ 2) / (B : ℝ)

/-- B=2 的塌缩样本族：两条样本各自时间上恒定（取 0 与 1）。 -/
noncomputable def colSamples : Fin 2 → (ℕ → ℝ) := ![fun _ => 0, fun _ => 1]

/-- 标量序列恒定 ⇒ 其 scRoughness = 0（roughness_const_eq_zero 在 d=1 的推论）。 -/
lemma scRoughness_const_eq_zero (T : ℕ) (z : ℕ → ℝ) (c : ℝ) (h : ∀ t, z t = c) :
    scRoughness T z = 0 := by
  rw [show scRoughness T z = roughness T (fun t (_ : Fin 1) => z t)
      from (roughness_d1_eq_scRoughness T z).symm]
  exact roughness_const_eq_zero _ (fun (_ : Fin 1) => c) (fun t => by funext k; exact h t)

/-- 两条样本内部时间维恒定 ⇒ 各自 roughness = 0（仍时间塌缩）。 -/
lemma colSamples_each_roughness_zero : ∀ b : Fin 2, scRoughness 3 (colSamples b) = 0 := by
  intro b
  fin_cases b
  · exact scRoughness_const_eq_zero 3 (colSamples 0) 0 (fun t => by simp [colSamples])
  · exact scRoughness_const_eq_zero 3 (colSamples 1) 1 (fun t => by simp [colSamples])

/-- 交叉样本方差 > 0（gauss 会判为健康）：均值 0.5，方差 0.25。 -/
lemma colSamples_cross_var_pos : 0 < crossSampleVar 2 0 colSamples := by
  unfold crossSampleVar
  simp [colSamples, Fin.sum_univ_two]
  norm_num

/-- 盲区分离定理：存在批量使交叉样本边际方差 > 0（gauss 健康）
    但每条样本的 L_sim = 0（时间塌缩未被边际正则检出）。
    ⟹ 交叉样本边际正则对样本内时间塌缩盲，L_sim 直接可见。 -/
theorem cross_sample_blind_spot :
    0 < crossSampleVar 2 0 colSamples ∧
    ∀ b : Fin 2, scRoughness 3 (colSamples b) = 0 := by
  exact ⟨colSamples_cross_var_pos, colSamples_each_roughness_zero⟩

/-! ## 7. hinge 下界：与慢特征保护（§3.13）兼容的屏障形式

线性 `λ·roughness`（λ<0）奖励一切时变，无界，与 §3.13 慢特征保护冲突——慢特征
跨时间变化缓慢会被持续惩罚；且 |λ| 过大会剥离 episode 身份（见文件头诚实边界）。
hinge 下界只惩罚帧间差分平方 **小于** τ 的项（检出退化），帧间差分平方 ≥ τ 时
损失为 0（不惩罚正常慢变），与慢特征保护兼容。 -/

/-- hinge 下界 barrier：$\sum_t \max(0,\ \tau-\|z_{t+1}-z_t\|^2)$。 -/
noncomputable def hingeRoughness {d : ℕ} (T : ℕ) (τ : ℝ) (z : Seq d) : ℝ :=
  ∑ t ∈ Finset.range T, max 0 (τ - ∑ k : Fin d, (z (t + 1) k - z t k) ^ 2)

/-- hinge 非负。 -/
lemma hingeRoughness_nonneg {d T : ℕ} (τ : ℝ) (z : Seq d) :
    0 ≤ hingeRoughness T τ z := by
  apply Finset.sum_nonneg
  intro t _
  exact le_max_left _ _

/-- 时间退化（`roughness = 0`）且 τ>0、T>0 ⇒ hinge 损失严格正——检出塌缩。 -/
theorem hingeRoughness_pos_when_const {d T : ℕ} (τ : ℝ) (z : Seq d)
    (hτ : 0 < τ) (hT : 0 < T) (hcol : roughness T z = 0) :
    0 < hingeRoughness T τ z := by
  have hall : ∀ t ∈ Finset.range T, z (t + 1) = z t :=
    (roughness_eq_zero_iff_const z).mp hcol
  have hterm : ∀ t ∈ Finset.range T,
      max 0 (τ - ∑ k : Fin d, (z (t + 1) k - z t k) ^ 2) = τ := by
    intro t ht
    have hz : z (t + 1) = z t := hall t ht
    have hinner : (∑ k : Fin d, (z (t + 1) k - z t k) ^ 2) = 0 := by
      have hk : ∀ k : Fin d, z (t + 1) k = z t k := fun k => congrFun hz k
      have : (∑ k : Fin d, (z (t + 1) k - z t k) ^ 2) = ∑ k : Fin d, (0 : ℝ) := by
        apply Finset.sum_congr rfl
        intro k _
        rw [hk k]
        ring
      rw [this]
      simp
    rw [hinner, sub_zero]
    exact max_eq_right hτ.le
  have hsum : hingeRoughness T τ z = ∑ t ∈ Finset.range T, τ := by
    rw [hingeRoughness]
    apply Finset.sum_congr rfl
    intro t ht; exact hterm t ht
  have hcard : (Finset.card (Finset.range T) : ℝ) = (T : ℝ) := by
    rw [Finset.card_range]
  rw [hsum, Finset.sum_const, nsmul_eq_mul, hcard]
  have htT : 0 < (T : ℝ) := by exact_mod_cast hT
  exact mul_pos htT hτ

/-- 所有帧间差分平方 ≥ τ ⇒ hinge 损失 = 0——不惩罚正常慢变（与慢特征保护兼容）。 -/
theorem hingeRoughness_zero_above_threshold {d T : ℕ} (τ : ℝ) (z : Seq d)
    (h : ∀ t ∈ Finset.range T, τ ≤ ∑ k : Fin d, (z (t + 1) k - z t k) ^ 2) :
    hingeRoughness T τ z = 0 := by
  rw [hingeRoughness]
  apply Finset.sum_eq_zero
  intro t ht
  have hle : τ - (∑ k : Fin d, (z (t + 1) k - z t k) ^ 2) ≤ 0 := by
    linarith [h t ht]
  exact max_eq_left hle

/-- 有限 d 维序列上的 hinge barrier（用于连续性证明）。 -/
noncomputable def hingeRoughnessFinD (n d : ℕ) (τ : ℝ)
    (z : Fin (n + 1) → (Fin d → ℝ)) : ℝ :=
  ∑ i : Fin n, max 0 (τ - ∑ k : Fin d, (z ⟨i.val + 1, by omega⟩ k - z (Fin.castSucc i) k) ^ 2)

/-- hinge 关于 z 连续 ⇒ 保 Z 连续契约，不引入量化瓶颈（相容 §2.6）。 -/
theorem hingeRoughnessFinD_continuous (n d : ℕ) (τ : ℝ) :
    Continuous (hingeRoughnessFinD n d τ) := by
  unfold hingeRoughnessFinD
  fun_prop

end TimeRepulsion
