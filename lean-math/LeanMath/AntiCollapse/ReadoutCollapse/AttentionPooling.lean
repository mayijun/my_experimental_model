import Mathlib
import LeanMath.AntiCollapse.SecondOrder.AntiCollapse

open BigOperators Finset

/-!
# 注意力池化的方差保持性质（命题 A）

**动机**（对应 `math.md` §2.2.8.1.2）：实测 fix10 (3b, B=32) 中 token 表征 `z` 仍有跨样本方差
（σ_z_img≈0.125, σ_z_txt≈0.087），但 `F.normalize(z.mean(dim=1))` 读出后塌缩到 σ≈0.005；
`infer_h(z)=h_proj(z.mean(dim=1))` 继承了这个塌缩（σ_h_txt≈0.0012）。

**结构根因**：mean-pooling 在位置维上平均，会把"不同样本在少数位置上的差异"稀释掉。
本文件用纯有限代数证明：对固定单位方向 u，令 x_{b,l}=uᵀz_{b,l}，
  - 任意非负归一化权重 α 下，池化后跨样本方差 = Σ_l Σ_m α_l α_m Cov(x_{·,l}, x_{·,m})；
  - 当各位置跨样本不相关（Cov=0, l≠m）时，池化方差 = Σ_l α_l² · Var(x_{·,l})；
  - mean-pooling（α_l=1/L）只能达到 (1/L²)Σ_l v_l ≤ (1/L)·max_l v_l；
  - 而注意力池化可把权重集中到方差最大的位置，达到 max_l v_l。
故在不相关位置 regime 下，注意力池化最多可恢复 mean-pooling 的 **L 倍**（单位置携带全部方差时为 **L² 倍**）
跨样本方差。注意力权重经 softmax 是光滑函数，保持 Z 的连续性（math.md §2.6），不引入语义量化瓶颈。

风格与 `AntiCollapse.lean` / `CovarianceReg.lean` 一致：有限 batch、纯 ℝ 代数，不依赖测度论。
-/

namespace AttentionPooling

variable {L B : ℕ}

/-- 位置 l 的跨样本均值：(1/B) Σ_b X b l -/
noncomputable def posMean (X : Fin B → Fin L → ℝ) (l : Fin L) : ℝ :=
  (∑ b : Fin B, X b l) / (B : ℝ)

/-- 位置 l 的跨样本方差（总体方差 /B），复用 AntiCollapse.variance -/
noncomputable def posVar (X : Fin B → Fin L → ℝ) (l : Fin L) : ℝ :=
  AntiCollapse.variance (fun b : Fin B => X b l)

/-- 位置 l,m 之间的跨样本协方差（/B）-/
noncomputable def posCov (X : Fin B → Fin L → ℝ) (l m : Fin L) : ℝ :=
  (∑ b : Fin B, (X b l - posMean X l) * (X b m - posMean X m)) / (B : ℝ)

/-- 样本 b 经权重 α 池化后的值：Σ_l α_l · x_{b,l} -/
noncomputable def pool (X : Fin B → Fin L → ℝ) (α : Fin L → ℝ) (b : Fin B) : ℝ :=
  ∑ l : Fin L, α l * X b l

/-- 池化值的跨样本方差 -/
noncomputable def poolVar (X : Fin B → Fin L → ℝ) (α : Fin L → ℝ) : ℝ :=
  AntiCollapse.variance (fun b : Fin B => pool X α b)

/-- 单纯形权重：α_l ≥ 0 且 Σ α_l = 1 -/
def isSimplex (α : Fin L → ℝ) : Prop :=
  (∀ l : Fin L, 0 ≤ α l) ∧ (∑ l : Fin L, α l = 1)

/-- posCov 对角元等于 posVar -/
lemma posCov_diag (X : Fin B → Fin L → ℝ) (l : Fin L) :
    posCov X l l = posVar X l := by
  have hpm : posMean X l = AntiCollapse.mean (fun b : Fin B => X b l) := by
    simp [posMean, AntiCollapse.mean]
  simp only [posCov, posVar, hpm]
  congr 1
  apply Finset.sum_congr rfl
  intro b _
  ring

/-- 总体方差非负（平方和除以 n） -/
lemma variance_nonneg' {n : ℕ} (x : Fin n → ℝ) : 0 ≤ AntiCollapse.variance x := by
  have h₁ : 0 ≤ ∑ i : Fin n, (x i - AntiCollapse.mean x) ^ 2 := by
    apply Finset.sum_nonneg
    intro i _
    exact sq_nonneg _
  have h₂ : AntiCollapse.variance x
      = (∑ i : Fin n, (x i - AntiCollapse.mean x) ^ 2) / (n : ℝ) := rfl
  rw [h₂]
  by_cases hn : n = 0
  · simp [hn]
  · have h₃ : (0 : ℝ) < (n : ℝ) := by exact_mod_cast (Nat.pos_of_ne_zero hn)
    exact div_nonneg h₁ (by positivity)

/-- 池化均值 = Σ_l α_l · posMean_l（交换求和顺序） -/
lemma pool_mean (X : Fin B → Fin L → ℝ) (α : Fin L → ℝ) (hB : B ≠ 0) :
    AntiCollapse.mean (fun b : Fin B => pool X α b) = ∑ l : Fin L, α l * posMean X l := by
  have hN : (B : ℝ) ≠ 0 := by exact_mod_cast hB
  have h₁ : AntiCollapse.mean (fun b : Fin B => pool X α b)
      = (∑ b : Fin B, pool X α b) / (B : ℝ) := by rfl
  rw [h₁]
  have h₂ : (∑ b : Fin B, pool X α b) = ∑ l : Fin L, α l * (∑ b : Fin B, X b l) := by
    have h₂a : ∑ b : Fin B, pool X α b = ∑ b : Fin B, ∑ l : Fin L, α l * X b l := by
      apply Finset.sum_congr rfl
      intro b _
      rfl
    rw [h₂a, Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro l _
    rw [Finset.mul_sum]
  rw [h₂]
  have h₃ : (∑ l : Fin L, α l * (∑ b : Fin B, X b l)) / (B : ℝ)
      = ∑ l : Fin L, α l * ((∑ b : Fin B, X b l) / (B : ℝ)) := by
    have : (∑ l : Fin L, α l * (∑ b : Fin B, X b l)) / (B : ℝ)
        = (1 : ℝ) / (B : ℝ) * (∑ l : Fin L, α l * (∑ b : Fin B, X b l)) := by ring
    rw [this, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro l _
    ring
  rw [h₃]
  apply Finset.sum_congr rfl
  intro l _
  have hpm : ((∑ b : Fin B, X b l) / (B : ℝ)) = posMean X l := by simp [posMean]
  rw [hpm]

/-- 中心化：pool(b) - pool_mean = Σ_l α_l · (x_{b,l} - posMean_l) -/
lemma pool_centered (X : Fin B → Fin L → ℝ) (α : Fin L → ℝ) (hB : B ≠ 0) (b : Fin B) :
    pool X α b - AntiCollapse.mean (fun b : Fin B => pool X α b)
    = ∑ l : Fin L, α l * (X b l - posMean X l) := by
  rw [pool_mean _ _ hB]
  simp only [pool]
  have h : (∑ l : Fin L, α l * X b l) - ∑ l : Fin L, α l * posMean X l
      = ∑ l : Fin L, α l * (X b l - posMean X l) := by
    rw [← sum_sub_distrib]
    apply sum_congr rfl
    intro l _
    ring
  exact h

/-- 中心化残差对位置的求和为零：Σ_b (x_{b,l} - posMean_l) = 0 -/
lemma resid_sum (X : Fin B → Fin L → ℝ) (l : Fin L) (hB : B ≠ 0) :
    ∑ b : Fin B, (X b l - posMean X l) = 0 := by
  have hN : (B : ℝ) ≠ 0 := by exact_mod_cast hB
  have h₁ : (∑ b : Fin B, (X b l - posMean X l))
      = (∑ b : Fin B, X b l) - (B : ℝ) * posMean X l := by
    rw [Finset.sum_sub_distrib, Finset.sum_const]
    <;> simp [nsmul_eq_mul, Finset.card_fin] <;> ring
  rw [h₁, posMean]
  field_simp [hN] <;> ring

/-- **定理 A1（方差分解）**：池化跨样本方差 = Σ_l Σ_m α_l α_m · Cov(x_{·,l}, x_{·,m})。 -/
theorem poolVar_decomposition (X : Fin B → Fin L → ℝ) (α : Fin L → ℝ) (hB : B ≠ 0) :
    poolVar X α = ∑ l : Fin L, ∑ m : Fin L, (α l * α m) * posCov X l m := by
  have h_mean : AntiCollapse.mean (fun b : Fin B => pool X α b) = ∑ l : Fin L, α l * posMean X l :=
    pool_mean X α hB
  have h_var : poolVar X α
      = (∑ b : Fin B, (pool X α b - AntiCollapse.mean (fun b : Fin B => pool X α b)) ^ 2) / (B : ℝ) := by
    simpa [poolVar, AntiCollapse.variance, AntiCollapse.mean] using rfl
  rw [h_var]
  have h_sq : ∀ b : Fin B, (pool X α b - AntiCollapse.mean (fun b : Fin B => pool X α b)) ^ 2
      = (∑ l : Fin L, α l * (X b l - posMean X l)) ^ 2 := by
    intro b
    rw [pool_centered X α hB b]
  rw [Finset.sum_congr rfl (fun b _ => h_sq b)]
  let d : Fin B → Fin L → ℝ := fun b l => X b l - posMean X l
  have h_expand : ∀ b : Fin B, (∑ l : Fin L, α l * d b l) ^ 2
      = ∑ l : Fin L, ∑ m : Fin L, (α l * α m) * (d b l * d b m) := by
    intro b
    have hsq : (∑ l : Fin L, α l * d b l) ^ 2
        = (∑ l : Fin L, α l * d b l) * (∑ m : Fin L, α m * d b m) := by ring
    rw [hsq, Finset.sum_mul_sum]
    apply Finset.sum_congr rfl
    intro l _
    apply Finset.sum_congr rfl
    intro m _
    ring
  rw [Finset.sum_congr rfl (fun b _ => h_expand b)]
  have h_comm : (∑ b : Fin B, ∑ l : Fin L, ∑ m : Fin L, (α l * α m) * (d b l * d b m))
      = ∑ l : Fin L, ∑ m : Fin L, ∑ b : Fin B, (α l * α m) * (d b l * d b m) := by
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro l _
    rw [Finset.sum_comm]
  rw [h_comm]
  have h_final : (∑ l : Fin L, ∑ m : Fin L, ∑ b : Fin B, (α l * α m) * (d b l * d b m)) / (B : ℝ)
      = ∑ l : Fin L, ∑ m : Fin L, (α l * α m) * posCov X l m := by
    set c : ℝ := (1 : ℝ) / (B : ℝ) with hc
    have hdiv : ∀ {A : Type _} (s : Finset A) (f : A → ℝ),
        (∑ i ∈ s, f i) / (B : ℝ) = ∑ i ∈ s, f i / (B : ℝ) := by
      intro A s f
      have h : (∑ i ∈ s, f i) / (B : ℝ) = c * (∑ i ∈ s, f i) := by ring
      rw [h, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      simp [hc] <;> ring
    rw [hdiv]
    apply Finset.sum_congr rfl
    intro l _
    rw [hdiv]
    apply Finset.sum_congr rfl
    intro m _
    have hsum : (∑ b : Fin B, (α l * α m) * (d b l * d b m))
        = (α l * α m) * (∑ b : Fin B, d b l * d b m) := by
      rw [Finset.mul_sum]
    rw [hsum]
    have hcov : (∑ b : Fin B, d b l * d b m) / (B : ℝ) = posCov X l m := by
      simp [posCov, d]
    have : ((α l * α m) * (∑ b : Fin B, d b l * d b m)) / (B : ℝ)
        = (α l * α m) * ((∑ b : Fin B, d b l * d b m) / (B : ℝ)) := by ring
    rw [this, hcov]
  exact h_final

/-- **定理 A2（位置不相关 → 仅对角项）**：若不同位置跨样本不相关（Cov=0），
    则池化方差 = Σ_l α_l² · Var(x_{·,l})。 -/
theorem poolVar_uncorrelated (X : Fin B → Fin L → ℝ) (α : Fin L → ℝ) (hB : B ≠ 0)
    (huncorr : ∀ l m : Fin L, l ≠ m → posCov X l m = 0) :
    poolVar X α = ∑ l : Fin L, (α l) ^ 2 * posVar X l := by
  rw [poolVar_decomposition X α hB]
  have h : ∑ l : Fin L, ∑ m : Fin L, (α l * α m) * posCov X l m
      = ∑ l : Fin L, (α l) ^ 2 * posVar X l := by
    apply sum_congr rfl
    intro l _
    have h_inner : ∑ m : Fin L, (α l * α m) * posCov X l m = (α l) ^ 2 * posVar X l := by
      have h_diag : ∑ m : Fin L, (α l * α m) * posCov X l m
          = (α l * α l) * posCov X l l := by
        rw [Finset.sum_eq_single_of_mem (a := l) (mem_univ l)]
        intro m _ hne
        rw [huncorr l m hne.symm]
        ring
      rw [h_diag, posCov_diag X l]
      ring
    exact h_inner
  exact h

/-- **定理 A3（mean-pooling 的值）**：α_l = 1/L 时，池化方差 = (1/L²) · Σ_l Var(x_{·,l})。 -/
theorem poolVar_mean (X : Fin B → Fin L → ℝ) (hB : B ≠ 0) (hL : L ≠ 0)
    (huncorr : ∀ l m : Fin L, l ≠ m → posCov X l m = 0) :
    poolVar X (fun _ : Fin L => (1 : ℝ) / (L : ℝ))
    = (1 : ℝ) / ((L : ℝ) ^ 2) * ∑ l : Fin L, posVar X l := by
  rw [poolVar_uncorrelated X _ hB huncorr]
  rw [← Finset.mul_sum]
  ring

/-- 单纯形下每个 α_l ≤ 1（其余项非负，总和为 1） -/
lemma simplex_le_one (α : Fin L → ℝ) (hs : isSimplex α) (l : Fin L) : α l ≤ 1 := by
  have h₁ : 0 ≤ α l := hs.1 l
  have h₂ : α l ≤ ∑ i : Fin L, α i := by
    apply single_le_sum (fun i _ => hs.1 i) (mem_univ l)
  rw [hs.2] at h₂
  exact h₂

/-- 单纯形下 Σ_l α_l² ≤ 1（因 0 ≤ α_l ≤ 1 ⇒ α_l² ≤ α_l） -/
lemma sum_sq_le_one (α : Fin L → ℝ) (hs : isSimplex α) :
    ∑ l : Fin L, (α l) ^ 2 ≤ 1 := by
  have h₁ : ∀ l : Fin L, (α l) ^ 2 ≤ α l := by
    intro l
    have h₂ : 0 ≤ α l := hs.1 l
    have h₃ : α l ≤ 1 := simplex_le_one α hs l
    nlinarith
  calc
    ∑ l : Fin L, (α l) ^ 2 ≤ ∑ l : Fin L, α l := Finset.sum_le_sum (fun l _ => h₁ l)
    _ = 1 := hs.2

/-- 有限位置集上存在达到最大位置方差的位置 -/
lemma exists_max_posVar (X : Fin B → Fin L → ℝ) (hL : L ≠ 0) :
    ∃ l₀ : Fin L, ∀ l : Fin L, posVar X l ≤ posVar X l₀ := by
  have hLpos : 0 < L := by omega
  let k₀ : Fin L := ⟨0, hLpos⟩
  have hne : (Finset.univ : Finset (Fin L)).Nonempty := ⟨k₀, mem_univ k₀⟩
  obtain ⟨l₀, _, hl₀⟩ := Finset.exists_max_image (Finset.univ : Finset (Fin L))
    (fun l => posVar X l) hne
  exact ⟨l₀, fun l => hl₀ l (mem_univ l)⟩

/-- **定理 A4（注意力可达上界）**：位置不相关时，任意单纯形权重 α 下池化方差 ≤ max_l Var(x_{·,l})；
    该上界可由把所有权重集中到最大方差位置达到（softmax 温度→0 的极限）。 -/
theorem poolVar_le_max (X : Fin B → Fin L → ℝ) (α : Fin L → ℝ) (hB : B ≠ 0) (hL : L ≠ 0)
    (hs : isSimplex α)
    (huncorr : ∀ l m : Fin L, l ≠ m → posCov X l m = 0) :
    ∃ l₀ : Fin L, (∀ l : Fin L, posVar X l ≤ posVar X l₀) ∧ poolVar X α ≤ posVar X l₀ := by
  obtain ⟨l₀, hl₀⟩ := exists_max_posVar X hL
  refine ⟨l₀, hl₀, ?_⟩
  rw [poolVar_uncorrelated X α hB huncorr]
  have h₁ : ∀ l : Fin L, (α l) ^ 2 * posVar X l ≤ (α l) ^ 2 * posVar X l₀ := by
    intro l
    have h₂ : posVar X l ≤ posVar X l₀ := hl₀ l
    have h₃ : 0 ≤ (α l) ^ 2 := by positivity
    nlinarith
  have h₄ : ∑ l : Fin L, (α l) ^ 2 * posVar X l ≤ (∑ l : Fin L, (α l) ^ 2) * posVar X l₀ := by
    calc
      ∑ l : Fin L, (α l) ^ 2 * posVar X l ≤ ∑ l : Fin L, (α l) ^ 2 * posVar X l₀ :=
        Finset.sum_le_sum (fun l _ => h₁ l)
      _ = (∑ l : Fin L, (α l) ^ 2) * posVar X l₀ := by rw [← Finset.sum_mul]
  have h₅ : (∑ l : Fin L, (α l) ^ 2) * posVar X l₀ ≤ 1 * posVar X l₀ := by
    have h₆ : 0 ≤ posVar X l₀ := by simpa [posVar] using variance_nonneg' (fun b : Fin B => X b l₀)
    nlinarith [sum_sq_le_one α hs]
  linarith

/-- **定理 A5（mean-pooling 仅达 1/L）**：位置不相关时，mean-pooling 方差 ≤ (1/L)·max_l Var(x_{·,l})。 -/
theorem meanPool_le_over_L (X : Fin B → Fin L → ℝ) (hB : B ≠ 0) (hL : L ≠ 0)
    (huncorr : ∀ l m : Fin L, l ≠ m → posCov X l m = 0) :
    ∃ l₀ : Fin L, (∀ l : Fin L, posVar X l ≤ posVar X l₀) ∧
      poolVar X (fun _ : Fin L => (1 : ℝ) / (L : ℝ)) ≤ (1 : ℝ) / (L : ℝ) * posVar X l₀ := by
  obtain ⟨l₀, hl₀⟩ := exists_max_posVar X hL
  refine ⟨l₀, hl₀, ?_⟩
  rw [poolVar_mean X hB hL huncorr]
  have h₁ : ∑ l : Fin L, posVar X l ≤ (L : ℝ) * posVar X l₀ := by
    have h₂ : ∑ l : Fin L, posVar X l ≤ ∑ l : Fin L, posVar X l₀ := by
      apply Finset.sum_le_sum
      intro l _
      exact hl₀ l
    simpa [Finset.sum_const, nsmul_eq_mul] using h₂
  have h₃ : 0 ≤ posVar X l₀ := by simpa [posVar] using variance_nonneg' (fun b : Fin B => X b l₀)
  have h₄ : (1 : ℝ) / ((L : ℝ) ^ 2) * ∑ l : Fin L, posVar X l
      ≤ (1 : ℝ) / ((L : ℝ) ^ 2) * ((L : ℝ) * posVar X l₀) := by
    gcongr
  have h₅ : (1 : ℝ) / ((L : ℝ) ^ 2) * ((L : ℝ) * posVar X l₀)
      = (1 : ℝ) / (L : ℝ) * posVar X l₀ := by
    field_simp [hL] <;> ring
  rw [h₅] at h₄
  exact h₄

/-- **定理 A6（单位置携带全部方差时 mean-pooling 稀释 L² 倍）**：若仅位置 k 有跨样本方差
    （v>0），其余位置方差为 0 且位置不相关，则 mean-pooling 方差 = v / L²，
    而注意力池化可达 v（集中到 k）—— 最坏情形下 mean-pooling 把判别信号稀释 L² 倍。 -/
theorem singlePos_dilution (X : Fin B → Fin L → ℝ) (hB : B ≠ 0) (hL : L ≠ 0) (k : Fin L)
    (v : ℝ) (hv : 0 < v)
    (hk : posVar X k = v)
    (hrest : ∀ l : Fin L, l ≠ k → posVar X l = 0)
    (huncorr : ∀ l m : Fin L, l ≠ m → posCov X l m = 0) :
    poolVar X (fun _ : Fin L => (1 : ℝ) / (L : ℝ)) = v / ((L : ℝ) ^ 2) ∧
    ∃ (α : Fin L → ℝ), isSimplex α ∧ poolVar X α = v := by
  have h_sum : ∑ l : Fin L, posVar X l = v := by
    have h₁ : ∑ l : Fin L, posVar X l = posVar X k := by
      rw [Finset.sum_eq_single_of_mem (a := k) (mem_univ k)]
      intro l _ hne
      exact hrest l hne
    rw [h₁, hk]
  constructor
  · rw [poolVar_mean X hB hL huncorr, h_sum]
    field_simp [hL]
  · let α : Fin L → ℝ := fun l => if l = k then 1 else 0
    refine ⟨α, ?_, ?_⟩
    · -- isSimplex α
      constructor
      · intro l
        simp [α]
        split_ifs <;> linarith
      · have h₂ : ∑ l : Fin L, α l = α k := by
          rw [Finset.sum_eq_single_of_mem (a := k) (mem_univ k)]
          intro l _ hne
          simp [α, hne]
        have h₂k : α k = 1 := by simp [α]
        rw [h₂, h₂k]
    · rw [poolVar_uncorrelated X α hB huncorr]
      have h₃ : ∑ l : Fin L, (α l) ^ 2 * posVar X l = (α k) ^ 2 * posVar X k := by
        rw [Finset.sum_eq_single_of_mem (a := k) (mem_univ k)]
        intro l _ hne
        simp [α, hne, hrest l hne]
      have h₃k : (α k) ^ 2 * posVar X k = v := by
        simp [α, hk]
      rw [h₃, h₃k]

end AttentionPooling
