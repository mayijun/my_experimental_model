import Mathlib

/-! # C9：锚谱插值、共同归一化与低秩门控算术

对应 `math/dev.md` §2.2.16 C9。输入是已经选出的 `Fin r` 个锚/在线特征值，
不覆盖矩阵到有序特征值的接口、重根、autograd 或真实训练。

主要结论：
* β=(1-η)λ_a+η mean(λ_a) 是凸组合（0≤η≤1、λ_a≥0），且保持前 r 维迹；
* S_β 的精确展开、D_a=S_a-T_a²/r 与锚点残差；
* 1/r 与共同 1/d 两种归一化的关系、零集和能量比；
* 目标 PR 的倒数恒等式；
* token 加权平均的非负性/零集；
* N≤1 时 rmax=0，N≤2 且 d>1 时 rmax<2。

不证明 r99 的稳定性、真实锚语义、top-r 投影可微、参数梯度非零、
DDP 全局 token 加权、Adam、训练收敛或跨模态对齐。
-/

namespace AnchorSpectralInterpolation

open BigOperators Finset

noncomputable section

def trace {r : ℕ} (x : Fin r → ℝ) : ℝ := ∑ i, x i

def mean {r : ℕ} (x : Fin r → ℝ) : ℝ := trace x / r

def sumSq {r : ℕ} (x : Fin r → ℝ) : ℝ := ∑ i, x i ^ 2

def beta {r : ℕ} (η : ℝ) (a : Fin r → ℝ) (i : Fin r) : ℝ :=
  (1 - η) * a i + η * mean a

def dispersion {r : ℕ} (a : Fin r → ℝ) : ℝ :=
  ∑ i, (a i - mean a) ^ 2

def spectralLoss {r : ℕ} (η : ℝ) (z a : Fin r → ℝ) : ℝ :=
  (∑ i, (z i - beta η a i) ^ 2) / r

/-- 与 C7 的 `1/d` 能量口径一致：`r/d * (1/r) Σ δ²`。 -/
def normalizedLoss (d r : ℕ) (η : ℝ) (z a : Fin r → ℝ) : ℝ :=
  (r : ℝ) / d * spectralLoss η z a

def targetPR {r : ℕ} (η : ℝ) (a : Fin r → ℝ) : ℝ :=
  trace a ^ 2 / sumSq (beta η a)

def tokenWeighted {G : ℕ} (N : Fin G → ℕ) (loss : Fin G → ℝ) : ℝ :=
  (∑ g, (N g : ℝ) * loss g) / ∑ g, (N g : ℝ)

def rmax (d N : ℕ) : ℕ := min d (N - 1)

theorem cast_r_ne_zero {r : ℕ} (hr : 0 < r) : (r : ℝ) ≠ 0 := by
  exact_mod_cast hr.ne'

theorem sum_beta {r : ℕ} (η : ℝ) (a : Fin r → ℝ) (hr : 0 < r) :
    trace (beta η a) = trace a := by
  have hr0 : (r : ℝ) ≠ 0 := cast_r_ne_zero hr
  change (∑ i, ((1 - η) * a i + η * ((∑ j, a j) / (r : ℝ)))) = ∑ i, a i
  rw [Finset.sum_add_distrib]
  have hfirst : ∑ i, (1 - η) * a i = (1 - η) * ∑ i, a i := by
    rw [Finset.mul_sum]
  have hconst : ∑ _i : Fin r, η * ((∑ j, a j) / (r : ℝ))
      = η * ∑ j, a j := by
    rw [Finset.sum_const, nsmul_eq_mul, Finset.card_univ, Fintype.card_fin]
    field_simp [hr0]
  rw [hfirst, hconst]
  ring

theorem beta_zero {r : ℕ} (a : Fin r → ℝ) (i : Fin r) :
    beta 0 a i = a i := by
  unfold beta
  ring

theorem beta_one {r : ℕ} (a : Fin r → ℝ) (i : Fin r) :
    beta 1 a i = mean a := by
  unfold beta
  ring

theorem beta_nonneg {r : ℕ} (η : ℝ) (a : Fin r → ℝ)
    (hη0 : 0 ≤ η) (hη1 : η ≤ 1) (ha : ∀ i, 0 ≤ a i) (i : Fin r) :
    0 ≤ beta η a i := by
  have hmean : 0 ≤ mean a := by
    unfold mean trace
    exact div_nonneg (Finset.sum_nonneg (fun j _ => ha j)) (Nat.cast_nonneg r)
  unfold beta
  have h1 : 0 ≤ 1 - η := by linarith
  exact add_nonneg (mul_nonneg h1 (ha i)) (mul_nonneg hη0 hmean)

theorem two_eta_sub_eta_sq_nonneg {η : ℝ} (h0 : 0 ≤ η) (h1 : η ≤ 1) :
    0 ≤ 2 * η - η ^ 2 := by
  nlinarith [sq_nonneg (1 - η)]

theorem sumSq_beta {r : ℕ} (η : ℝ) (a : Fin r → ℝ) (hr : 0 < r) :
    sumSq (beta η a)
      = (1 - η) ^ 2 * sumSq a + (2 * η - η ^ 2) * trace a ^ 2 / r := by
  have hr0 : (r : ℝ) ≠ 0 := cast_r_ne_zero hr
  unfold sumSq beta mean trace
  simp_rw [add_sq]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
  have hfirst : ∑ i : Fin r, ((1 - η) * a i) ^ 2
      = (1 - η) ^ 2 * ∑ i, a i ^ 2 := by
    calc
      _ = ∑ i, (1 - η) ^ 2 * a i ^ 2 := by
          apply Finset.sum_congr rfl
          intro i _
          ring
      _ = (1 - η) ^ 2 * ∑ i, a i ^ 2 := (Finset.mul_sum univ (fun i => a i ^ 2) _).symm
  have hcross : ∑ i : Fin r, 2 * ((1 - η) * a i) * (η * ((∑ j, a j) / (r : ℝ)))
      = 2 * η * (1 - η) * (∑ i, a i) * ((∑ j, a j) / (r : ℝ)) := by
    calc
      _ = ∑ i, (2 * η * (1 - η) * ((∑ j, a j) / (r : ℝ))) * a i := by
          apply Finset.sum_congr rfl
          intro i _
          ring
      _ = (2 * η * (1 - η) * ((∑ j, a j) / (r : ℝ))) * ∑ i, a i :=
          (Finset.mul_sum univ a _).symm
      _ = _ := by ring
  rw [hfirst, hcross]
  have hlast : ∑ _i : Fin r, (η * ((∑ j, a j) / (r : ℝ))) ^ 2
      = (r : ℝ) * (η * ((∑ j, a j) / (r : ℝ))) ^ 2 := by
    rw [Finset.sum_const, nsmul_eq_mul, Finset.card_univ, Fintype.card_fin]
  rw [hlast]
  field_simp [hr0]
  ring

theorem dispersion_eq_sumSq_sub_trace_sq_div {r : ℕ} (a : Fin r → ℝ)
    (hr : 0 < r) :
    dispersion a = sumSq a - trace a ^ 2 / r := by
  have hr0 : (r : ℝ) ≠ 0 := cast_r_ne_zero hr
  unfold dispersion mean trace sumSq
  simp_rw [sub_sq]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
  have hcross : ∑ i : Fin r, -2 * a i * ((∑ j, a j) / (r : ℝ))
      = -2 * ((∑ i, a i) / (r : ℝ)) * ∑ i, a i := by
    calc
      _ = ∑ i, (-2 * ((∑ j, a j) / (r : ℝ))) * a i := by
          apply Finset.sum_congr rfl
          intro i _
          ring
      _ = (-2 * ((∑ j, a j) / (r : ℝ))) * ∑ i, a i :=
          (Finset.mul_sum univ a _).symm
      _ = _ := by ring
  have hsub : ∑ i, 2 * a i * ((∑ j, a j) / (r : ℝ))
      = -∑ i, -2 * a i * ((∑ j, a j) / (r : ℝ)) := by
    rw [← Finset.sum_neg_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [hsub, hcross]
  have hlast : ∑ _i : Fin r, ((∑ j, a j) / (r : ℝ)) ^ 2
      = (r : ℝ) * ((∑ j, a j) / (r : ℝ)) ^ 2 := by
    rw [Finset.sum_const, nsmul_eq_mul, Finset.card_univ, Fintype.card_fin]
  rw [hlast]
  field_simp [hr0]
  ring

theorem dispersion_nonneg {r : ℕ} (a : Fin r → ℝ) : 0 ≤ dispersion a := by
  unfold dispersion
  exact Finset.sum_nonneg (fun i _ => sq_nonneg _)

theorem spectralLoss_nonneg {r : ℕ} (η : ℝ) (z a : Fin r → ℝ) :
    0 ≤ spectralLoss η z a := by
  unfold spectralLoss
  exact div_nonneg (Finset.sum_nonneg (fun i _ => sq_nonneg _)) (Nat.cast_nonneg r)

theorem spectralLoss_eq_zero_iff {r : ℕ} (η : ℝ) (z a : Fin r → ℝ)
    (hr : 0 < r) :
    spectralLoss η z a = 0 ↔ ∀ i, z i = beta η a i := by
  have hr0 : (r : ℝ) ≠ 0 := cast_r_ne_zero hr
  unfold spectralLoss
  rw [div_eq_zero_iff]
  constructor
  · rintro (h | h)
    · have hnonneg : ∀ i ∈ (univ : Finset (Fin r)),
          0 ≤ (z i - beta η a i) ^ 2 := fun i _ => sq_nonneg _
      have hz := (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp h
      intro i
      have hi := hz i (mem_univ i)
      exact sub_eq_zero.mp (sq_eq_zero_iff.mp hi)
    · exact False.elim (hr0 h)
  · intro h
    · left
      apply Finset.sum_eq_zero
      intro i _
      rw [show z i - beta η a i = 0 by rw [h i]; ring]
      norm_num

theorem normalizedLoss_eq_sum_div (d r : ℕ) (η : ℝ) (z a : Fin r → ℝ)
    (hd : 0 < d) (hr : 0 < r) :
    normalizedLoss d r η z a = (∑ i, (z i - beta η a i) ^ 2) / d := by
  have hd0 : (d : ℝ) ≠ 0 := by exact_mod_cast hd.ne'
  have hr0 : (r : ℝ) ≠ 0 := cast_r_ne_zero hr
  unfold normalizedLoss spectralLoss
  field_simp [hd0, hr0]

theorem normalizedLoss_nonneg (d r : ℕ) (η : ℝ) (z a : Fin r → ℝ)
    (hd : 0 < d) (hr : 0 < r) : 0 ≤ normalizedLoss d r η z a := by
  rw [normalizedLoss_eq_sum_div d r η z a hd hr]
  exact div_nonneg (Finset.sum_nonneg (fun i _ => sq_nonneg _)) (Nat.cast_nonneg d)

theorem normalizedLoss_eq_zero_iff (d r : ℕ) (η : ℝ) (z a : Fin r → ℝ)
    (hd : 0 < d) (hr : 0 < r) :
    normalizedLoss d r η z a = 0 ↔ ∀ i, z i = beta η a i := by
  have hd0 : (d : ℝ) ≠ 0 := by exact_mod_cast hd.ne'
  rw [normalizedLoss_eq_sum_div d r η z a hd hr]
  constructor
  · intro h
    apply (spectralLoss_eq_zero_iff η z a hr).mp
    unfold spectralLoss
    have hnum : ∑ i, (z i - beta η a i) ^ 2 = 0 := by
      rw [div_eq_zero_iff] at h
      rcases h with h | h
      · exact h
      · exact False.elim (hd0 h)
    rw [hnum, zero_div]
  · intro h
    have hnum : ∑ i, (z i - beta η a i) ^ 2 = 0 := by
      apply Finset.sum_eq_zero
      intro i _
      rw [show z i - beta η a i = 0 by rw [h i]; ring]
      norm_num
    rw [hnum, zero_div]

theorem anchor_spectralLoss (r : ℕ) (η : ℝ) (a : Fin r → ℝ) (hr : 0 < r) :
    spectralLoss η a a = η ^ 2 * dispersion a / r := by
  have hr0 : (r : ℝ) ≠ 0 := cast_r_ne_zero hr
  have hbeta : ∀ i, a i - beta η a i = η * (a i - mean a) := by
    intro i
    unfold beta
    ring
  unfold spectralLoss
  have hsum : ∑ i, (a i - beta η a i) ^ 2 = η ^ 2 * ∑ i, (a i - mean a) ^ 2 := by
    calc
      _ = ∑ i, η ^ 2 * (a i - mean a) ^ 2 := by
          apply Finset.sum_congr rfl
          intro i _
          rw [hbeta i]
          ring
      _ = η ^ 2 * ∑ i, (a i - mean a) ^ 2 := by rw [Finset.mul_sum]
  rw [hsum]
  unfold dispersion
  ring

theorem anchor_normalizedLoss (d r : ℕ) (η : ℝ) (a : Fin r → ℝ)
    (hd : 0 < d) (hr : 0 < r) :
    normalizedLoss d r η a a = η ^ 2 * dispersion a / d := by
  rw [normalizedLoss_eq_sum_div d r η a a hd hr]
  have hr0 : (r : ℝ) ≠ 0 := cast_r_ne_zero hr
  have hbeta : ∀ i, a i - beta η a i = η * (a i - mean a) := by
    intro i
    unfold beta
    ring
  have hsum : ∑ i, (a i - beta η a i) ^ 2 = η ^ 2 * ∑ i, (a i - mean a) ^ 2 := by
    calc
      _ = ∑ i, η ^ 2 * (a i - mean a) ^ 2 := by
          apply Finset.sum_congr rfl
          intro i _
          rw [hbeta i]
          ring
      _ = η ^ 2 * ∑ i, (a i - mean a) ^ 2 := by rw [Finset.mul_sum]
  rw [hsum]
  unfold dispersion
  ring

/-- `Ta` 是调用方指定的分母；若它是全部锚迹，则通常包含 r 之外的尾部。 -/
theorem anchor_normalizedLoss_ratio (d r : ℕ) (η : ℝ) (a : Fin r → ℝ)
    (Ta : ℝ) (hd : 0 < d) (hr : 0 < r) (hTa : 0 < Ta) :
    normalizedLoss d r η a a / (Ta / d) = η ^ 2 * dispersion a / Ta := by
  have hd0 : (d : ℝ) ≠ 0 := by exact_mod_cast hd.ne'
  rw [anchor_normalizedLoss d r η a hd hr]
  field_simp [hd0, ne_of_gt hTa]

theorem targetPR_one {r : ℕ} (a : Fin r → ℝ) (hr : 0 < r)
    (hT : trace a ≠ 0) : targetPR 1 a = r := by
  have hr0 : (r : ℝ) ≠ 0 := cast_r_ne_zero hr
  have hT2 : trace a ^ 2 ≠ 0 := pow_ne_zero 2 hT
  unfold targetPR
  have hbeta : ∀ i, beta 1 a i = trace a / (r : ℝ) := by
    intro i
    rw [beta_one]
    rfl
  have hsum : sumSq (beta 1 a) = (r : ℝ) * (trace a / (r : ℝ)) ^ 2 := by
    unfold sumSq
    calc
      _ = ∑ _i : Fin r, (trace a / (r : ℝ)) ^ 2 := by
          apply Finset.sum_congr rfl
          intro i _
          rw [hbeta i]
      _ = (r : ℝ) * (trace a / (r : ℝ)) ^ 2 := by
          rw [Finset.sum_const, nsmul_eq_mul, Finset.card_univ, Fintype.card_fin]
  rw [hsum]
  field_simp [hr0]

theorem target_pr_inverse_expansion {r : ℕ} (η : ℝ) (a : Fin r → ℝ)
    (hr : 0 < r) (hT : trace a ≠ 0) :
    1 / targetPR η a
      = (1 - η) ^ 2 / (trace a ^ 2 / sumSq a) + (2 * η - η ^ 2) / r := by
  have hr0 : (r : ℝ) ≠ 0 := cast_r_ne_zero hr
  have hT2 : trace a ^ 2 ≠ 0 := pow_ne_zero 2 hT
  unfold targetPR
  rw [sumSq_beta η a hr]
  field_simp [hT2, hr0]

theorem tokenWeighted_nonneg {G : ℕ} (N : Fin G → ℕ) (loss : Fin G → ℝ)
    (hN : ∀ g, 0 ≤ (N g : ℝ)) (hl : ∀ g, 0 ≤ loss g) :
    0 ≤ tokenWeighted N loss := by
  unfold tokenWeighted
  apply div_nonneg
  · exact Finset.sum_nonneg (fun g _ => mul_nonneg (hN g) (hl g))
  · exact Finset.sum_nonneg (fun g _ => hN g)

theorem tokenWeighted_eq_zero_iff {G : ℕ} (N : Fin G → ℕ) (loss : Fin G → ℝ)
    (hN : ∀ g, 0 ≤ (N g : ℝ)) (hl : ∀ g, 0 ≤ loss g)
    (hden : (∑ g, (N g : ℝ)) ≠ 0) :
    tokenWeighted N loss = 0 ↔ ∀ g, 0 < N g → loss g = 0 := by
  have hterm_nonneg : ∀ g ∈ (univ : Finset (Fin G)),
      0 ≤ (N g : ℝ) * loss g := fun g _ => mul_nonneg (hN g) (hl g)
  unfold tokenWeighted
  rw [div_eq_zero_iff]
  constructor
  · rintro (hnum | hzero)
    · have hsum := (Finset.sum_eq_zero_iff_of_nonneg hterm_nonneg).mp hnum
      intro g hg
      have hg' : (N g : ℝ) ≠ 0 := by
        exact_mod_cast (ne_of_gt hg)
      have hprod := hsum g (mem_univ g)
      exact (mul_eq_zero.mp hprod).resolve_left hg'
    · exact False.elim (hden hzero)
  · intro h
    left
    apply Finset.sum_eq_zero
    intro g _
    by_cases hg : 0 < N g
    · rw [h g hg, mul_zero]
    · have hNg : N g = 0 := by omega
      rw [hNg]
      norm_num

theorem rmax_eq_zero_of_le_one (d N : ℕ) (hN : N ≤ 1) : rmax d N = 0 := by
  unfold rmax
  have hsub : N - 1 = 0 := by omega
  rw [hsub]
  exact Nat.min_eq_right (Nat.zero_le d)

theorem rmax_lt_two_of_N_le_two (d N : ℕ)
    (hN : N ≤ 2) : rmax d N < 2 := by
  unfold rmax
  have hsub : N - 1 ≤ 1 := by omega
  exact lt_of_le_of_lt (min_le_right d (N - 1)) (by omega)

/-- 固定特征基下的第 k 个投影谱坐标 `U_kᵀ C U_k`。这是 C9 实现反向所使用的
线性坐标，不是重特征值处唯一可微的 ordered-eigh 接口。 -/
def fixedQuadratic {d r : ℕ} (C : Fin d → Fin d → ℝ)
    (U : Fin d → Fin r → ℝ) (k : Fin r) : ℝ :=
  ∑ i, ∑ j, U i k * C i j * U j k

theorem fixedQuadratic_hasDerivAt {d r : ℕ} (C V : Fin d → Fin d → ℝ)
    (U : Fin d → Fin r → ℝ) (k : Fin r) :
    HasDerivAt
      (fun t : ℝ => fixedQuadratic (fun i j => C i j + t * V i j) U k)
      (fixedQuadratic V U k) 0 := by
  have hrow (i : Fin d) :
      HasDerivAt
        (fun t : ℝ => ∑ j, U i k * (C i j + t * V i j) * U j k)
        (∑ j, U i k * V i j * U j k) 0 := by
    have hterm (j : Fin d) :
        HasDerivAt
          (fun t : ℝ => U i k * (C i j + t * V i j) * U j k)
          (U i k * V i j * U j k) 0 := by
      have ht : HasDerivAt (fun t : ℝ => C i j + t * V i j) (V i j) 0 := by
        simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (V i j)).add_const (C i j)
      have hm := ht.const_mul (U i k * U j k)
      convert hm using 1
      · funext t; ring
      · ring
    have hs := HasDerivAt.sum (u := Finset.univ) (fun j _ => hterm j)
    convert hs using 1
    · funext t; simp only [Finset.sum_apply]
  have hs := HasDerivAt.sum (u := Finset.univ) (fun i _ => hrow i)
  convert hs using 1
  · funext t; simp only [fixedQuadratic, Finset.sum_apply]
  · simp only [fixedQuadratic]

/-- 共同 `1/d` 归一化的固定基平方损失沿任意对称（或一般）矩阵方向的导数。
`δ_k=U_kᵀ C U_k-β_k`。这是固定基代理目标的精确一阶变化；不包含 `U(C)`
随 C 旋转的项，因此不能在重根处冒充完整 eigvalsh 导数。 -/
def fixedBasisLoss {d r : ℕ} (C : Fin d → Fin d → ℝ)
    (U : Fin d → Fin r → ℝ) (β : Fin r → ℝ) : ℝ :=
  (∑ k, (fixedQuadratic C U k - β k) ^ 2) / (d : ℝ)

theorem fixedBasisLoss_hasDerivAt {d r : ℕ} (C V : Fin d → Fin d → ℝ)
    (U : Fin d → Fin r → ℝ) (β : Fin r → ℝ) :
    HasDerivAt
      (fun t : ℝ => fixedBasisLoss (fun i j => C i j + t * V i j) U β)
      ((2 / (d : ℝ)) * ∑ k,
        (fixedQuadratic C U k - β k) * fixedQuadratic V U k) 0 := by
  have hk (k : Fin r) :
      HasDerivAt
        (fun t : ℝ =>
          (fixedQuadratic (fun i j => C i j + t * V i j) U k - β k) ^ 2)
        (2 * (fixedQuadratic C U k - β k) * fixedQuadratic V U k) 0 := by
    have hs := (fixedQuadratic_hasDerivAt C V U k).sub_const (β k)
    have hp := hs.pow 2
    convert hp using 1 <;> ring
  have hsum := HasDerivAt.sum (u := Finset.univ) (fun k _ => hk k)
  have hdiv := hsum.div_const (d : ℝ)
  convert hdiv using 1
  · funext t
    unfold fixedBasisLoss
    simp only [Finset.sum_apply]
  · simp only [Finset.sum_div]
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro k _
    ring

end

end AnchorSpectralInterpolation
