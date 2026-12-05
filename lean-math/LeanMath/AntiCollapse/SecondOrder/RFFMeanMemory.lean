import Mathlib

/-! # RFF 均值记忆：合并非中心特征均值与单样本方向导数

对应 `math/dev.md` §2.2.14.26 第 7 小节。只证明固定特征映射下的有限样本均值、
不相交子集的 Chan 合并、平方特征损失沿单输入路径的导数，以及一个有限特征
不能区分不同常数分布的 witness。不证明 RFF 近似误差、高斯期望、完整分布零集、
编码器参数梯度、训练收敛或 GPU 收益。
-/

namespace RFFMeanMemory

open BigOperators

noncomputable section

/-- 有限样本的非中心特征均值；`n=0` 时沿用 Lean 的除零约定得到 0，
但所有有统计意义的命题都要求 `0<n`。 -/
def featureMean {n m : ℕ} (φ : (Fin n → ℝ) → Fin m → ℝ)
    (X : Fin n → Fin n → ℝ) (j : Fin m) : ℝ :=
  (∑ i : Fin n, φ (X i) j) / (n : ℝ)

/-- 同一索引集的子集上的特征和。 -/
def featureSumOn {n m : ℕ} (φ : (Fin n → ℝ) → Fin m → ℝ)
    (X : Fin n → Fin n → ℝ) (s : Finset (Fin n)) (j : Fin m) : ℝ :=
  ∑ i ∈ s, φ (X i) j

/-- 两个不相交样本子集的加权均值合并。`nA`/`nB` 是子集基数，
不要求它们覆盖整个 `Fin n`；`sA∪sB` 是新的样本集合。 -/
theorem featureMean_union_merge {n m : ℕ}
    (φ : (Fin n → ℝ) → Fin m → ℝ) (X : Fin n → Fin n → ℝ)
    {sA sB : Finset (Fin n)} (hdisj : Disjoint sA sB)
    (hA : 0 < sA.card) (hB : 0 < sB.card) (j : Fin m) :
    featureSumOn φ X (sA ∪ sB) j / ((sA ∪ sB).card : ℝ) =
      ((sA.card : ℝ) * (featureSumOn φ X sA j / (sA.card : ℝ))
        + (sB.card : ℝ) * (featureSumOn φ X sB j / (sB.card : ℝ)))
      / ((sA ∪ sB).card : ℝ) := by
  have hAne : (sA.card : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hA)
  have hBne : (sB.card : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hB)
  have hcard : (sA ∪ sB).card = sA.card + sB.card :=
    Finset.card_union_of_disjoint hdisj
  have hsum : featureSumOn φ X (sA ∪ sB) j =
      featureSumOn φ X sA j + featureSumOn φ X sB j := by
    unfold featureSumOn
    exact Finset.sum_union hdisj
  rw [hsum, hcard]
  field_simp [hAne, hBne]

/-- 单特征平方误差沿输入仿射路径的链式法则。`φ` 的具体 RFF 形式不需要展开；
调用方必须提供该特征坐标的导数 `D`。 -/
theorem featureSquared_path_hasDerivAt {d : ℕ}
    (φ : (Fin d → ℝ) → ℝ) (D : ℝ) (target : ℝ)
    (x v : Fin d → ℝ)
    (hφ : HasDerivAt (fun t : ℝ => φ (x + t • v)) D (0 : ℝ)) :
    HasDerivAt (fun t : ℝ => (φ (x + t • v) - target) ^ 2)
      (2 * (φ x - target) * D) (0 : ℝ) := by
  have hsub := hφ.sub (hasDerivAt_const (0 : ℝ) target)
  have hpow := hsub.pow 2
  convert hpow using 1
  norm_num

/-- 单样本、非中心特征误差的显式方向导数。 -/
theorem singleton_feature_loss_deriv {d : ℕ}
    (φ : (Fin d → ℝ) → ℝ) (D : ℝ) (target : ℝ)
    (x v : Fin d → ℝ)
    (hφ : HasDerivAt (fun t : ℝ => φ (x + t • v)) D (0 : ℝ)) :
    deriv (fun t : ℝ => (φ (x + t • v) - target) ^ 2) (0 : ℝ)
      = 2 * (φ x - target) * D :=
  (featureSquared_path_hasDerivAt φ D target x v hφ).deriv

/-- 余弦特征 `φ(x)=cos(a•x)` 的具体路径导数。这里用一维坐标加权和
`u(t)=∑p a_p(x_p+t v_p)`，避免依赖尚未形式化的多维 Fréchet 导数。 -/
theorem cosineFeature_path_hasDerivAt {d : ℕ} (a x v : Fin d → ℝ) :
    HasDerivAt
      (fun t : ℝ => Real.cos (∑ p : Fin d, a p * (x + t • v) p))
      (-Real.sin (∑ p : Fin d, a p * x p) * (∑ p : Fin d, a p * v p))
      (0 : ℝ) := by
  let u : ℝ → ℝ := fun t => ∑ p, a p * (x + t • v) p
  let slope : ℝ := ∑ p, a p * v p
  have hu : HasDerivAt u slope (0 : ℝ) := by
    have hfun : u = fun t => (∑ p, a p * x p) + t * slope := by
      funext t
      unfold u slope
      calc
        ∑ p, a p * (x + t • v) p
            = ∑ p, (a p * x p + t * (a p * v p)) := by
          apply Finset.sum_congr rfl
          intro p _
          simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
          ring
        _ = (∑ p, a p * x p) + t * ∑ p, a p * v p := by
          rw [Finset.sum_add_distrib, Finset.mul_sum]
    rw [hfun]
    have hc : HasDerivAt (fun _t : ℝ => ∑ p, a p * x p) 0 (0 : ℝ) :=
      hasDerivAt_const (0 : ℝ) _
    have hl : HasDerivAt (fun t : ℝ => t * slope) slope (0 : ℝ) := by
      convert (hasDerivAt_id (𝕜 := ℝ) (0 : ℝ)).mul_const slope using 1
      · funext t
        rfl
      · norm_num
    convert hc.add hl using 1
    · norm_num
  have hcos := (Real.hasDerivAt_cos (u 0)).comp (0 : ℝ) hu
  convert hcos using 1
  · funext t
    rfl
  · simp [u, slope]

/-- 有限余弦特征不能区分常数 0 与周期 `2π/w`；两者的特征值都为 1。
这里只用 `Real.cos_zero` 与 `Real.cos_two_pi`。 -/
theorem cosine_feature_constant_distributions_collide (w : ℝ) :
    Real.cos (w * 0) = Real.cos (w * (2 * Real.pi / w)) := by
  by_cases hw : w = 0
  · subst w
    norm_num
  · have hper : w * (2 * Real.pi / w) = 2 * Real.pi := by
      field_simp [hw]
    rw [hper]
    simp

end

end RFFMeanMemory
