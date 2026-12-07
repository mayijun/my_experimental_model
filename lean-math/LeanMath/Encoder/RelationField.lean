import Mathlib

/-! # 动态关系场（DEV §2.14）：门控、掩码、置换与收缩边界

这里只形式化与具体张量后端无关的最小核心：

* `sigmoid` 门控位于 `[0,1]`，且为 `1/4`-Lipschitz；
* 有效源集合上的加权和在源位置置换下不变，query 重排满足逐位置等变；
* 没有有效源时消息精确为零；
* 平均消息的模不超过 `Vmax * Smax`，不依赖源序列长度；
* 阻尼更新 `q ↦ (1-η)q + ηm` 在 `0≤η≤1` 时非扩张；若消息再以 `ℓ` 为
  Lipschitz 常数，则完整更新的 Lipschitz 常数不超过 `1-η+ηℓ`，当其小于 1
  时为收缩。

不证明真实矩阵算子的谱范数上界、完整编码器/解码器的 Lipschitz 性、
参数梯度非零、跨模态语义对应、收敛到正确配对或训练收益。
-/

namespace RelationField

open Finset

/-! ## 1. 门控 -/

theorem gate_nonneg (x : ℝ) : 0 ≤ Real.sigmoid x := Real.sigmoid_nonneg x

theorem gate_le_one (x : ℝ) : Real.sigmoid x ≤ 1 := Real.sigmoid_le_one x

theorem gate_lipschitz_quarter (a b : ℝ) :
    |Real.sigmoid a - Real.sigmoid b| ≤ (1 / 4 : ℝ) * |a - b| := by
  wlog hab : a ≤ b generalizing a b
  · rw [abs_sub_comm a b, abs_sub_comm (Real.sigmoid a) (Real.sigmoid b)]
    exact this b a (le_of_not_ge hab)
  have hdiff : Real.sigmoid b - Real.sigmoid a ≤ (1 / 4 : ℝ) * (b - a) := by
    have hconv : Convex ℝ (Set.Icc a b) := convex_Icc a b
    have hderiv : ∀ x ∈ Set.Icc a b,
        ‖deriv Real.sigmoid x‖ ≤ (1 / 4 : ℝ) := by
      intro x _
      rw [Real.deriv_sigmoid]
      have hg0 : 0 ≤ Real.sigmoid x := Real.sigmoid_nonneg x
      have hg1 : Real.sigmoid x ≤ 1 := Real.sigmoid_le_one x
      have hprod : Real.sigmoid x * (1 - Real.sigmoid x) ≤ 1 / 4 := by
        nlinarith [sq_nonneg (Real.sigmoid x - 1 / 2)]
      rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg hg0 (sub_nonneg.mpr hg1))]
      exact hprod
    have hbound := hconv.norm_image_sub_le_of_norm_deriv_le
      (fun x _ => differentiable_sigmoid.differentiableAt) hderiv
      (Set.left_mem_Icc.mpr hab) (Set.right_mem_Icc.mpr hab)
    have habs : |Real.sigmoid b - Real.sigmoid a| ≤ (1 / 4 : ℝ) * |b - a| := by
      simpa only [Real.norm_eq_abs] using hbound
    simpa only [abs_of_nonneg (sub_nonneg.mpr hab)] using
      le_trans (le_abs_self (Real.sigmoid b - Real.sigmoid a)) habs
  have hmono : Real.sigmoid a ≤ Real.sigmoid b := Real.sigmoid_le hab
  rw [abs_of_nonpos (sub_nonpos.mpr hmono), abs_of_nonpos (sub_nonpos.mpr hab)]
  linarith

/-! ## 2. 有限有效源集合上的关系和 -/

/-- 单个 query 对全部物理源槽求和；调用方用 `valid` 屏蔽无效位置。 -/
def message {L : ℕ} (valid : Fin L → Bool) (g v : Fin L → ℝ) : ℝ :=
  ∑ j ∈ univ, if valid j then g j * v j else 0

/-- 有效源数量；空集合时为零。 -/
def countValid {L : ℕ} (valid : Fin L → Bool) : ℕ :=
  (univ.filter fun j => valid j).card

/-- 对有效源取平均；无有效源时为零，不制造伪均值。 -/
noncomputable def avgMessage {L : ℕ} (valid : Fin L → Bool) (g v : Fin L → ℝ) : ℝ :=
  if countValid valid = 0 then 0
  else ((countValid valid : ℝ)⁻¹) * message valid g v

theorem message_perm {L : ℕ} (valid : Fin L → Bool) (g v : Fin L → ℝ)
    (σ : Equiv.Perm (Fin L)) :
    message (fun j => valid (σ j)) (g ∘ σ) (v ∘ σ) = message valid g v := by
  simp only [message, Function.comp_apply]
  exact Equiv.sum_comp σ (fun j => if valid j then g j * v j else 0)

theorem message_empty {L : ℕ} (g v : Fin L → ℝ) :
    message (fun _ => false) g v = 0 := by
  simp [message]

theorem avgMessage_empty {L : ℕ} (g v : Fin L → ℝ) :
    avgMessage (fun _ => false) g v = 0 := by
  simp [avgMessage, countValid]

/-- 若重排同时搬运 valid、gate 和 value，则平均消息不变。 -/
theorem avgMessage_perm {L : ℕ} (valid : Fin L → Bool) (g v : Fin L → ℝ)
    (σ : Equiv.Perm (Fin L)) :
    avgMessage (fun j => valid (σ j)) (g ∘ σ) (v ∘ σ) = avgMessage valid g v := by
  have hc : countValid (fun j => valid (σ j)) = countValid valid := by
    simp only [countValid, Finset.card_filter]
    exact Equiv.sum_comp σ (fun j => if valid j then (1 : ℕ) else 0)
  simp only [avgMessage, hc]
  rw [message_perm]

/-- 逐 query 映射；每个输出只读取该 query 和固定源集合。 -/
def queryMap {Lq : ℕ} (f : ℝ → ℝ) (q : Fin Lq → ℝ) : Fin Lq → ℝ :=
  fun i => f (q i)

/-- 重排 query 后，输出按同一排列等变。 -/
theorem query_perm_equivariant {Lq : ℕ} (q : Fin Lq → ℝ)
    (σ : Equiv.Perm (Fin Lq)) (f : ℝ → ℝ) :
    queryMap f (q ∘ σ) = (queryMap f q) ∘ σ := rfl

/-! ## 3. 不依赖源长度的幅度界 -/

theorem message_abs_le {L : ℕ} (valid : Fin L → Bool) (g v : Fin L → ℝ)
    (G V : ℝ)
    (hg : ∀ j, valid j → |g j| ≤ G)
    (hv : ∀ j, valid j → |v j| ≤ V) :
    |message valid g v| ≤ (countValid valid : ℝ) * G * V := by
  have hterm : ∀ j ∈ univ, |(if valid j then g j * v j else 0)| ≤
      if valid j then G * V else 0 := by
    intro j _
    by_cases hj : valid j
    · simp only [hj, ite_true]
      rw [abs_mul]
      exact mul_le_mul (hg j hj) (hv j hj) (abs_nonneg _)
        (le_trans (abs_nonneg _) (hg j hj))
    · simp [hj]
  calc
    |message valid g v| ≤ ∑ j ∈ univ, |(if valid j then g j * v j else 0)| := by
      exact Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j ∈ univ, (if valid j then G * V else 0) := Finset.sum_le_sum hterm
    _ = (countValid valid : ℝ) * G * V := by
      simp only [countValid, ← Finset.sum_filter, Finset.sum_const]
      simp [mul_assoc]

theorem avgMessage_abs_le {L : ℕ} (valid : Fin L → Bool) (g v : Fin L → ℝ)
    (G V : ℝ) (hG : 0 ≤ G) (hV : 0 ≤ V)
    (hg : ∀ j, valid j → |g j| ≤ G)
    (hv : ∀ j, valid j → |v j| ≤ V) :
    |avgMessage valid g v| ≤ G * V := by
  by_cases hn : countValid valid = 0
  · have hzero : avgMessage valid g v = 0 := by simp [avgMessage, hn]
    rw [hzero, abs_zero]
    exact mul_nonneg hG hV
  · have hpos : 0 < (countValid valid : ℝ) := by
      exact_mod_cast Nat.pos_of_ne_zero hn
    have hbound := message_abs_le valid g v G V hg hv
    rw [avgMessage, ite_eq_right_iff.mpr (fun h => (hn h).elim),
      abs_mul, abs_inv, abs_of_pos hpos]
    change (countValid valid : ℝ)⁻¹ * |message valid g v| ≤ G * V
    calc
      (countValid valid : ℝ)⁻¹ * |message valid g v|
          ≤ (countValid valid : ℝ)⁻¹ * ((countValid valid : ℝ) * G * V) := by
            exact mul_le_mul_of_nonneg_left hbound (inv_nonneg.mpr hpos.le)
      _ = G * V := by
            field_simp [hpos.ne']

/-! ## 4. 阻尼更新与收缩 -/

/-- 标量阻尼残差更新：`u = (1-η)q + ηm`。 -/
def damp (η q m : ℝ) : ℝ := (1 - η) * q + η * m

theorem damp_nonexpansive {η q q' m m' : ℝ}
    (hη0 : 0 ≤ η) (hη1 : η ≤ 1) (hm : |m - m'| ≤ ℓ * |q - q'|) :
    |damp η q m - damp η q' m'| ≤ ((1 - η) + η * ℓ) * |q - q'| := by
  have h1 : 0 ≤ 1 - η := sub_nonneg.mpr hη1
  simp only [damp]
  have hdiff : (1 - η) * q + η * m - ((1 - η) * q' + η * m') =
      (1 - η) * (q - q') + η * (m - m') := by ring
  rw [hdiff]
  have htri := abs_add_le ((1 - η) * (q - q')) (η * (m - m'))
  rw [abs_mul, abs_mul, abs_of_nonneg h1, abs_of_nonneg hη0] at htri
  have hm' : η * |m - m'| ≤ η * (ℓ * |q - q'|) :=
    mul_le_mul_of_nonneg_left hm hη0
  nlinarith

theorem contraction_factor_lt_one {η ℓ : ℝ}
    (hη : 0 < η) (hℓ : ℓ < 1) : (1 - η) + η * ℓ < 1 := by
  nlinarith

/-- 当 `ℓ≤1` 且 `0≤η≤1` 时因子不超过 1；严格收缩还需 `η>0` 与 `ℓ<1`。 -/
theorem contraction_factor_le_one {η ℓ : ℝ}
    (hη0 : 0 ≤ η) (_hη1 : η ≤ 1) (hℓ : ℓ ≤ 1) :
    (1 - η) + η * ℓ ≤ 1 := by
  nlinarith

/-! ## 5. 显式计数：低秩不消除 `Lq * Ls` 成对交互 -/

/-- 六个低秩投影 A/B/C/D/W/O 的权重参数总数（不含 bias、norm、输出 MLP）。 -/
def projectionParams (d r K : ℕ) : ℕ := 6 * K * r * d

/-- 每个 query–source 对需要处理的 `K*r` 个关系标量。 -/
def pairScalars (Lq Ls r K : ℕ) : ℕ := Lq * Ls * r * K

theorem pairScalars_le_LqLsD (Lq Ls d r K : ℕ) (h : K * r ≤ d) :
    pairScalars Lq Ls r K ≤ Lq * Ls * d := by
  simp only [pairScalars]
  calc
    Lq * Ls * r * K = Lq * Ls * (r * K) := by ring
    _ ≤ Lq * Ls * d := Nat.mul_le_mul_left (Lq * Ls) (by simpa [Nat.mul_comm] using h)

/-! ## 6. 源值通路与非单射边界 -/

theorem avgMessage_one (g v : ℝ) :
    avgMessage (L := 1) (fun _ => true) (fun _ => g) (fun _ => v) = g * v := by
  simp [avgMessage, countValid, message]

theorem single_source_value_positive (a v : ℝ) (hv : 0 < v) :
    0 < avgMessage (L := 1) (fun _ => true) (fun _ => Real.sigmoid a) (fun _ => v) := by
  rw [avgMessage_one]
  exact mul_pos (Real.sigmoid_pos a) hv

/-- 固定相同门控时，不同源集合可以有相同平均消息。故该算子不保证单射、
    样本身份保持或跨模态语义对应；这些必须由任务与实验另行检验。 -/
theorem avgMessage_not_injective :
    ∃ v₁ v₂ : Fin 2 → ℝ, v₁ ≠ v₂ ∧
      avgMessage (fun _ => true) (fun _ => Real.sigmoid 0) v₁
        = avgMessage (fun _ => true) (fun _ => Real.sigmoid 0) v₂ := by
  refine ⟨![1, 3], ![2, 2], ?_, ?_⟩
  · intro h
    have h0 := congrFun h 0
    norm_num at h0
  · norm_num [avgMessage, countValid, message, Fin.sum_univ_two,
      Real.sigmoid_zero]

end RelationField
