import Mathlib
import LeanMath.AntiCollapse.SecondOrder.CumulativeMemory

/-! # Chan 合并二阶矩对当前块的方向导数（G12–G13）

对应 `math/dev.md` §2.2.11.9。历史均值 `μA` 与历史 Gram `WA` 固定，只有当前块
`X : Fin nB → Fin d → ℝ` 沿 `X + t • V` 变化。对任意对称系数矩阵 `D`，证明
`Σ j k, D j k * Wq j k` 在 `t = 0` 的方向导数为
`2 * Σ i j k, (X i k - μq k) * D k j * V i j`。

本文件只处理有限实数代数、历史量 detach 的一维方向导数与 Chan 合并恒等式；
不证明 autograd、历史块联合梯度、DDP、真实 q 聚合、checkpoint、谱矩阵导数或训练收益。
-/

namespace ChanCurrentGradient

open BigOperators Finset

noncomputable section

/-- 当前块均值 `μB = (Σ i, X i) / nB`。 -/
def currentMean {nB d : ℕ} (X : Fin nB → Fin d → ℝ) (k : Fin d) : ℝ :=
  (∑ i : Fin nB, X i k) / (nB : ℝ)

/-- 总计数 `n = nA + nB` 的实数形式。 -/
def totalCount (nA nB : ℕ) : ℝ :=
  ((nA + nB : ℕ) : ℝ)

/-- 合并均值 `μq = (nA μA + nB μB) / n`。 -/
def mergedMean (nA : ℕ) {nB d : ℕ} (μA : Fin d → ℝ)
    (X : Fin nB → Fin d → ℝ) (k : Fin d) : ℝ :=
  ((nA : ℝ) * μA k + (nB : ℝ) * currentMean X k) / totalCount nA nB

/-- 合并均值沿当前速度场的一阶系数 `nB μV / n`。 -/
def mergedMeanDir (nA nB : ℕ) {d : ℕ} (V : Fin nB → Fin d → ℝ) (k : Fin d) : ℝ :=
  (nB : ℝ) * currentMean V k / totalCount nA nB

/-- 当前块的未缩放居中 Gram `WB`。 -/
def currentGram {nB d : ℕ} (X : Fin nB → Fin d → ℝ) (j k : Fin d) : ℝ :=
  ∑ i : Fin nB, (X i j - currentMean X j) * (X i k - currentMean X k)

/-- Chan 组间项 `(nA nB / n) (μA - μB)(μA - μB)ᵀ` 的矩阵元。 -/
def chanCross (nA : ℕ) {nB d : ℕ} (μA : Fin d → ℝ)
    (X : Fin nB → Fin d → ℝ) (j k : Fin d) : ℝ :=
  ((nA : ℝ) * (nB : ℝ) / totalCount nA nB)
    * (μA j - currentMean X j) * (μA k - currentMean X k)

/-- `Wq = WA + WB + cross` 的矩阵元；`WA` 对当前 `X` 固定。 -/
def mergedGram (nA : ℕ) {nB d : ℕ} (WA : Fin d → Fin d → ℝ)
    (μA : Fin d → ℝ) (X : Fin nB → Fin d → ℝ) (j k : Fin d) : ℝ :=
  WA j k + currentGram X j k + chanCross nA μA X j k

/-- 固定系数矩阵 `D` 与 `Wq` 的完全收缩。 -/
def mergedLoss (nA : ℕ) {nB d : ℕ} (WA : Fin d → Fin d → ℝ)
    (μA : Fin d → ℝ) (D : Fin d → Fin d → ℝ) (X : Fin nB → Fin d → ℝ) : ℝ :=
  ∑ j : Fin d, ∑ k : Fin d, D j k * mergedGram nA WA μA X j k

/-- 线性当前块路径 `X + t V`。 -/
def path {nB d : ℕ} (X V : Fin nB → Fin d → ℝ) (t : ℝ)
    (i : Fin nB) (k : Fin d) : ℝ :=
  X i k + t * V i k

theorem totalCount_eq_add (nA nB : ℕ) :
    totalCount nA nB = (nA : ℝ) + (nB : ℝ) := by
  exact_mod_cast rfl

theorem totalCount_ne_zero_of_pos (nA nB : ℕ) (hB : 0 < nB) :
    totalCount nA nB ≠ 0 := by
  have hn : 0 < nA + nB := by omega
  have hn0 : ((nA + nB : ℕ) : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hn)
  exact hn0

theorem sum_eq_card_mul_currentMean {nB d : ℕ} (hB : 0 < nB)
    (X : Fin nB → Fin d → ℝ) (k : Fin d) :
    ∑ i : Fin nB, X i k = (nB : ℝ) * currentMean X k := by
  have hnB0 : (nB : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hB)
  unfold currentMean
  field_simp [hnB0]

theorem currentMean_path {nB d : ℕ} (X V : Fin nB → Fin d → ℝ)
    (t : ℝ) (k : Fin d) :
    currentMean (path X V t) k = currentMean X k + t * currentMean V k := by
  unfold currentMean path
  rw [Finset.sum_add_distrib, ← Finset.mul_sum]
  ring

theorem mergedMean_path {nA nB d : ℕ} (μA : Fin d → ℝ)
    (X V : Fin nB → Fin d → ℝ) (t : ℝ) (k : Fin d) :
    mergedMean nA μA (path X V t) k
      = mergedMean nA μA X k + t * mergedMeanDir nA nB V k := by
  unfold mergedMean mergedMeanDir
  rw [currentMean_path]
  ring

/-- 当前块均值的残差和为零。 -/
theorem currentMean_residual_sum_zero {nB d : ℕ} (hB : 0 < nB)
    (X : Fin nB → Fin d → ℝ) (k : Fin d) :
    ∑ i : Fin nB, (X i k - currentMean X k) = 0 := by
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul, sum_eq_card_mul_currentMean hB X k]
  ring

/-- `WB_jk = Σ i X_ij X_ik - nB μB_j μB_k`。 -/
theorem currentGram_eq_raw_sub_mean {nB d : ℕ} (hB : 0 < nB)
    (X : Fin nB → Fin d → ℝ) (j k : Fin d) :
    currentGram X j k =
      (∑ i : Fin nB, X i j * X i k)
        - (nB : ℝ) * currentMean X j * currentMean X k := by
  have hj := currentMean_residual_sum_zero hB X j
  have hk := currentMean_residual_sum_zero hB X k
  have hshift := CumulativeMemory.sum_mul_shift_center
    (Finset.univ : Finset (Fin nB)) (fun i => X i j) (fun i => X i k)
    (currentMean X j) (currentMean X k) 0 0
  simp only [Finset.card_univ, Fintype.card_fin] at hshift
  rw [hj, hk] at hshift
  simp only [sub_zero, mul_zero, add_zero] at hshift
  unfold currentGram
  linarith

/-- Chan 展开的纯标量内核。 -/
theorem chan_scalar_identity (a b N Aj Ak Bj Bk R : ℝ)
    (hN : N = a + b) (hN0 : N ≠ 0) :
    R - b * Bj * Bk + a * b / N * (Aj - Bj) * (Ak - Bk)
      = R - N * ((a * Aj + b * Bj) / N) * ((a * Ak + b * Bk) / N)
        + a * Aj * Ak := by
  have hab0 : a + b ≠ 0 := by simpa [hN] using hN0
  rw [hN]
  field_simp [hab0]
  ring

/-- 用合并均值改写 `Wq`：历史项之外只剩当前原始二阶矩、`-n μq μqᵀ` 与常数
`nA μA μAᵀ`。这是 G13 求导时均值随 `X` 变化的代数来源。 -/
theorem mergedGram_eq_raw {nA nB d : ℕ} (hB : 0 < nB)
    (WA : Fin d → Fin d → ℝ) (μA : Fin d → ℝ)
    (X : Fin nB → Fin d → ℝ) (j k : Fin d) :
    mergedGram nA WA μA X j k =
      WA j k + (∑ i : Fin nB, X i j * X i k)
        - totalCount nA nB * mergedMean nA μA X j * mergedMean nA μA X k
        + (nA : ℝ) * μA j * μA k := by
  have hN0 := totalCount_ne_zero_of_pos nA nB hB
  have halg := chan_scalar_identity (nA : ℝ) (nB : ℝ) (totalCount nA nB)
    (μA j) (μA k) (currentMean X j) (currentMean X k)
    (∑ i : Fin nB, X i j * X i k) (totalCount_eq_add nA nB) hN0
  unfold mergedGram chanCross mergedMean
  rw [currentGram_eq_raw_sub_mean hB X j k]
  calc
    WA j k + ((∑ i : Fin nB, X i j * X i k)
          - (nB : ℝ) * currentMean X j * currentMean X k)
        + (nA : ℝ) * (nB : ℝ) / totalCount nA nB
          * (μA j - currentMean X j) * (μA k - currentMean X k)
        = WA j k + ((∑ i : Fin nB, X i j * X i k)
          - (nB : ℝ) * currentMean X j * currentMean X k
          + (nA : ℝ) * (nB : ℝ) / totalCount nA nB
            * (μA j - currentMean X j) * (μA k - currentMean X k)) := by ring
    _ = WA j k + ((∑ i : Fin nB, X i j * X i k)
          - totalCount nA nB
            * (((nA : ℝ) * μA j + (nB : ℝ) * currentMean X j) / totalCount nA nB)
            * (((nA : ℝ) * μA k + (nB : ℝ) * currentMean X k) / totalCount nA nB)
          + (nA : ℝ) * μA j * μA k) := by rw [halg]
    _ = WA j k + (∑ i : Fin nB, X i j * X i k)
          - totalCount nA nB * mergedMean nA μA X j * mergedMean nA μA X k
          + (nA : ℝ) * μA j * μA k := by
        have hprod : totalCount nA nB * mergedMean nA μA X j * mergedMean nA μA X k
            = (((nA : ℝ) * μA j + (nB : ℝ) * currentMean X j)
              * ((nA : ℝ) * μA k + (nB : ℝ) * currentMean X k)) / totalCount nA nB := by
          unfold mergedMean
          field_simp [hN0]
        rw [hprod]
        field_simp [hN0]
        ring

/-- 仿射乘积在零点的方向导数。 -/
theorem affine_mul_hasDerivAt (r a s b : ℝ) :
    HasDerivAt (fun t : ℝ => (r + t * a) * (s + t * b)) (a * s + r * b) 0 := by
  have hid : HasDerivAt (fun t : ℝ => t) 1 0 := hasDerivAt_id 0
  have h₁ : HasDerivAt (fun t : ℝ => r + t * a) a 0 := by
    convert (hasDerivAt_const (0 : ℝ) r).add (hid.mul_const a) using 1
    ring
  have h₂ : HasDerivAt (fun t : ℝ => s + t * b) b 0 := by
    convert (hasDerivAt_const (0 : ℝ) s).add (hid.mul_const b) using 1
    ring
  convert h₁.mul h₂ using 1
  ring

/-- 将 `Wq` 写成原始当前二阶矩后的矩阵元，供求导使用。 -/
def rawMergedGram (nA : ℕ) {nB d : ℕ} (WA : Fin d → Fin d → ℝ)
    (μA : Fin d → ℝ) (X : Fin nB → Fin d → ℝ) (j k : Fin d) : ℝ :=
  WA j k + (∑ i : Fin nB, X i j * X i k)
    - totalCount nA nB * mergedMean nA μA X j * mergedMean nA μA X k
    + (nA : ℝ) * μA j * μA k

theorem mergedGram_eq_rawMergedGram {nA nB d : ℕ} (hB : 0 < nB)
    (WA : Fin d → Fin d → ℝ) (μA : Fin d → ℝ)
    (X : Fin nB → Fin d → ℝ) (j k : Fin d) :
    mergedGram nA WA μA X j k = rawMergedGram nA WA μA X j k :=
  mergedGram_eq_raw hB WA μA X j k

theorem totalCount_mul_mergedMeanDir {nA nB d : ℕ} (hB : 0 < nB)
    (V : Fin nB → Fin d → ℝ) (j : Fin d) :
    totalCount nA nB * mergedMeanDir nA nB V j = ∑ i : Fin nB, V i j := by
  have hN0 := totalCount_ne_zero_of_pos nA nB hB
  rw [mergedMeanDir]
  field_simp [hN0]
  exact (sum_eq_card_mul_currentMean hB V j).symm

/-- 单个 `Wq_jk` 在 `t=0` 的方向导数；两个合并均值因子都在变化。 -/
theorem rawMergedGram_path_hasDerivAt {nA nB d : ℕ}
    (WA : Fin d → Fin d → ℝ) (μA : Fin d → ℝ)
    (X V : Fin nB → Fin d → ℝ) (j k : Fin d) :
    HasDerivAt
      (fun t : ℝ => rawMergedGram nA WA μA (path X V t) j k)
      ((∑ i : Fin nB, (V i j * X i k + X i j * V i k))
        - totalCount nA nB *
          (mergedMeanDir nA nB V j * mergedMean nA μA X k
            + mergedMean nA μA X j * mergedMeanDir nA nB V k)) 0 := by
  have hraw : HasDerivAt
      (fun t : ℝ => ∑ i : Fin nB, path X V t i j * path X V t i k)
      (∑ i : Fin nB, (V i j * X i k + X i j * V i k)) 0 := by
    have h := HasDerivAt.sum (u := Finset.univ) (fun i _ =>
      affine_mul_hasDerivAt (X i j) (V i j) (X i k) (V i k))
    convert h using 1
    · funext t
      simp only [Finset.sum_apply, path]
  have hMj : (fun t : ℝ => mergedMean nA μA (path X V t) j)
      = fun t : ℝ => mergedMean nA μA X j + t * mergedMeanDir nA nB V j := by
    funext t
    exact mergedMean_path μA X V t j
  have hMk : (fun t : ℝ => mergedMean nA μA (path X V t) k)
      = fun t : ℝ => mergedMean nA μA X k + t * mergedMeanDir nA nB V k := by
    funext t
    exact mergedMean_path μA X V t k
  have hmean_fun : (fun t : ℝ => totalCount nA nB
        * mergedMean nA μA (path X V t) j * mergedMean nA μA (path X V t) k)
      = fun t : ℝ => totalCount nA nB
        * (mergedMean nA μA X j + t * mergedMeanDir nA nB V j)
        * (mergedMean nA μA X k + t * mergedMeanDir nA nB V k) := by
    funext t
    rw [congrFun hMj t, congrFun hMk t]
  have hmean : HasDerivAt
      (fun t : ℝ => totalCount nA nB
        * mergedMean nA μA (path X V t) j * mergedMean nA μA (path X V t) k)
      (totalCount nA nB *
        (mergedMeanDir nA nB V j * mergedMean nA μA X k
          + mergedMean nA μA X j * mergedMeanDir nA nB V k)) 0 := by
    rw [hmean_fun]
    convert HasDerivAt.const_mul (totalCount nA nB)
      (affine_mul_hasDerivAt (mergedMean nA μA X j) (mergedMeanDir nA nB V j)
        (mergedMean nA μA X k) (mergedMeanDir nA nB V k)) using 1
    · funext t; ring
  have hC : HasDerivAt
      (fun _t : ℝ => WA j k + (nA : ℝ) * μA j * μA k) 0 0 :=
    hasDerivAt_const 0 _
  have h := (hC.add hraw).sub hmean
  convert h using 1
  · funext t
    simp only [Pi.add_apply, Pi.sub_apply]
    unfold rawMergedGram
    ring
  · simp only [zero_add]

/-- 整个固定矩阵收缩的导数，暂时保留未经对称化的两项。 -/
theorem mergedLoss_hasDerivAt_unsymmetrized {nA nB d : ℕ} (hB : 0 < nB)
    (WA : Fin d → Fin d → ℝ) (μA : Fin d → ℝ)
    (D : Fin d → Fin d → ℝ) (X V : Fin nB → Fin d → ℝ) :
    HasDerivAt (fun t : ℝ => mergedLoss nA WA μA D (path X V t))
      (∑ j : Fin d, ∑ k : Fin d, D j k *
        ((∑ i : Fin nB, (V i j * X i k + X i j * V i k))
          - totalCount nA nB *
            (mergedMeanDir nA nB V j * mergedMean nA μA X k
              + mergedMean nA μA X j * mergedMeanDir nA nB V k))) 0 := by
  have hjk : ∀ j k : Fin d, HasDerivAt
      (fun t : ℝ => D j k * mergedGram nA WA μA (path X V t) j k)
      (D j k * ((∑ i : Fin nB, (V i j * X i k + X i j * V i k))
        - totalCount nA nB *
          (mergedMeanDir nA nB V j * mergedMean nA μA X k
            + mergedMean nA μA X j * mergedMeanDir nA nB V k))) 0 := by
    intro j k
    have h := (rawMergedGram_path_hasDerivAt (nA := nA) WA μA X V j k).const_mul (D j k)
    have heq : (fun t : ℝ => D j k * mergedGram nA WA μA (path X V t) j k)
        = fun t : ℝ => D j k * rawMergedGram nA WA μA (path X V t) j k := by
      funext t
      rw [mergedGram_eq_rawMergedGram hB WA μA (path X V t) j k]
    rw [heq]
    exact h
  have hk : ∀ j : Fin d, HasDerivAt
      (fun t : ℝ => ∑ k : Fin d, D j k * mergedGram nA WA μA (path X V t) j k)
      (∑ k : Fin d, D j k *
        ((∑ i : Fin nB, (V i j * X i k + X i j * V i k))
          - totalCount nA nB *
            (mergedMeanDir nA nB V j * mergedMean nA μA X k
              + mergedMean nA μA X j * mergedMeanDir nA nB V k))) 0 := by
    intro j
    have h := HasDerivAt.sum (u := Finset.univ) (fun k _ => hjk j k)
    convert h using 1
    · funext t
      simp only [Finset.sum_apply]
  have h := HasDerivAt.sum (u := Finset.univ) (fun j _ => hk j)
  convert h using 1
  · funext t
    simp only [Finset.sum_apply, mergedLoss]

/-- 对称 `D` 下，交换两个矩阵指标不改变完全收缩。 -/
theorem symmetric_sum_swap {d : ℕ} (D : Fin d → Fin d → ℝ)
    (hD : ∀ j k, D j k = D k j) (f : Fin d → Fin d → ℝ) :
    (∑ j : Fin d, ∑ k : Fin d, D j k * f j k)
      = ∑ j : Fin d, ∑ k : Fin d, D j k * f k j := by
  calc
    _ = ∑ j : Fin d, ∑ k : Fin d, D k j * f k j := Finset.sum_comm
    _ = _ := by
      apply Finset.sum_congr rfl
      intro j _
      apply Finset.sum_congr rfl
      intro k _
      rw [hD k j]

/-- 原始二阶矩项的指标重排；这里使用 `D` 的对称性。 -/
theorem raw_contract_eq_triple {nB d : ℕ} (D : Fin d → Fin d → ℝ)
    (hD : ∀ j k, D j k = D k j) (X V : Fin nB → Fin d → ℝ) :
    (∑ j : Fin d, ∑ k : Fin d,
      D j k * ∑ i : Fin nB, V i j * X i k)
      = ∑ i : Fin nB, ∑ j : Fin d, ∑ k : Fin d,
        X i k * D k j * V i j := by
  calc
    _ = ∑ j : Fin d, ∑ k : Fin d, ∑ i : Fin nB,
        D j k * (V i j * X i k) := by
      apply Finset.sum_congr rfl
      intro j _
      apply Finset.sum_congr rfl
      intro k _
      rw [Finset.mul_sum]
    _ = ∑ j : Fin d, ∑ i : Fin nB, ∑ k : Fin d,
        D j k * (V i j * X i k) := by
      apply Finset.sum_congr rfl
      intro j _
      exact Finset.sum_comm
    _ = ∑ i : Fin nB, ∑ j : Fin d, ∑ k : Fin d,
        D j k * (V i j * X i k) := Finset.sum_comm
    _ = _ := by
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      apply Finset.sum_congr rfl
      intro k _
      rw [hD j k]
      ring

/-- 合并均值项的指标重排；`n μq'_j = Σi V_ij` 消去了均值速度。 -/
theorem mean_contract_eq_triple {nA nB d : ℕ} (hB : 0 < nB)
    (μA : Fin d → ℝ) (D : Fin d → Fin d → ℝ)
    (hD : ∀ j k, D j k = D k j) (X V : Fin nB → Fin d → ℝ) :
    (∑ j : Fin d, ∑ k : Fin d, D j k *
      (totalCount nA nB *
        (mergedMeanDir nA nB V j * mergedMean nA μA X k)))
      = ∑ i : Fin nB, ∑ j : Fin d, ∑ k : Fin d,
        mergedMean nA μA X k * D k j * V i j := by
  have hN := totalCount_mul_mergedMeanDir (nA := nA) hB V
  calc
    _ = ∑ j : Fin d, ∑ k : Fin d, D j k *
        ((totalCount nA nB * mergedMeanDir nA nB V j)
          * mergedMean nA μA X k) := by
      apply Finset.sum_congr rfl
      intro j _
      apply Finset.sum_congr rfl
      intro k _
      ring
    _ = ∑ j : Fin d, ∑ k : Fin d, D j k *
        ((∑ i : Fin nB, V i j) * mergedMean nA μA X k) := by
      apply Finset.sum_congr rfl
      intro j _
      apply Finset.sum_congr rfl
      intro k _
      rw [hN j]
    _ = ∑ j : Fin d, ∑ k : Fin d, ∑ i : Fin nB,
        D j k * (V i j * mergedMean nA μA X k) := by
      apply Finset.sum_congr rfl
      intro j _
      apply Finset.sum_congr rfl
      intro k _
      rw [Finset.sum_mul, Finset.mul_sum]
    _ = ∑ j : Fin d, ∑ i : Fin nB, ∑ k : Fin d,
        D j k * (V i j * mergedMean nA μA X k) := by
      apply Finset.sum_congr rfl
      intro j _
      exact Finset.sum_comm
    _ = ∑ i : Fin nB, ∑ j : Fin d, ∑ k : Fin d,
        D j k * (V i j * mergedMean nA μA X k) := Finset.sum_comm
    _ = _ := by
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      apply Finset.sum_congr rfl
      intro k _
      rw [hD j k]
      ring

/-- **G13（一般 nA,nB,d）**：历史 `WA,μA` 固定，`0<nB` 保证当前均值有定义；
只假设 `Djk=Dkj`。导数使用随 `X+tV` 变化的合并均值 `μq`，不是固定的 `μB`。 -/
theorem mergedLoss_path_hasDerivAt {nA nB d : ℕ} (hB : 0 < nB)
    (WA : Fin d → Fin d → ℝ) (μA : Fin d → ℝ)
    (D : Fin d → Fin d → ℝ) (hD : ∀ j k, D j k = D k j)
    (X V : Fin nB → Fin d → ℝ) :
    HasDerivAt (fun t : ℝ => mergedLoss nA WA μA D (path X V t))
      (2 * ∑ i : Fin nB, ∑ j : Fin d, ∑ k : Fin d,
        (X i k - mergedMean nA μA X k) * D k j * V i j) 0 := by
  have hu := mergedLoss_hasDerivAt_unsymmetrized (nA := nA) hB WA μA D X V
  have hba : (∑ j : Fin d, ∑ k : Fin d, D j k *
        (∑ i : Fin nB, X i j * V i k))
      = ∑ j : Fin d, ∑ k : Fin d, D j k *
        (∑ i : Fin nB, V i j * X i k) := by
    calc
      _ = ∑ j : Fin d, ∑ k : Fin d, D k j *
          (∑ i : Fin nB, X i k * V i j) := Finset.sum_comm
      _ = _ := by
        apply Finset.sum_congr rfl
        intro j _
        apply Finset.sum_congr rfl
        intro k _
        rw [hD k j]
        apply congrArg (fun z => D j k * z)
        apply Finset.sum_congr rfl
        intro i _
        ring
  have hmean : (∑ j : Fin d, ∑ k : Fin d, D j k *
        (totalCount nA nB *
          (mergedMean nA μA X j * mergedMeanDir nA nB V k)))
      = ∑ j : Fin d, ∑ k : Fin d, D j k *
        (totalCount nA nB *
          (mergedMeanDir nA nB V j * mergedMean nA μA X k)) := by
    calc
      _ = ∑ j : Fin d, ∑ k : Fin d, D k j *
          (totalCount nA nB *
            (mergedMean nA μA X k * mergedMeanDir nA nB V j)) := by
        rw [Finset.sum_comm]
      _ = _ := by
        apply Finset.sum_congr rfl
        intro j _
        apply Finset.sum_congr rfl
        intro k _
        rw [hD k j]
        ring
  have hR1 := raw_contract_eq_triple D hD X V
  have hR2 : (∑ j : Fin d, ∑ k : Fin d, D j k *
        (∑ i : Fin nB, X i j * V i k))
      = ∑ i : Fin nB, ∑ j : Fin d, ∑ k : Fin d,
        X i k * D k j * V i j := by
    rw [hba]
    exact raw_contract_eq_triple D hD X V
  have hM1 := mean_contract_eq_triple (nA := nA) hB μA D hD X V
  have hM2 : (∑ j : Fin d, ∑ k : Fin d, D j k *
        (totalCount nA nB *
          (mergedMean nA μA X j * mergedMeanDir nA nB V k)))
      = ∑ i : Fin nB, ∑ j : Fin d, ∑ k : Fin d,
        mergedMean nA μA X k * D k j * V i j := by
    rw [hmean]
    exact mean_contract_eq_triple hB μA D hD X V
  have halg : (∑ j : Fin d, ∑ k : Fin d, D j k *
        ((∑ i : Fin nB, (V i j * X i k + X i j * V i k))
          - totalCount nA nB *
            (mergedMeanDir nA nB V j * mergedMean nA μA X k
              + mergedMean nA μA X j * mergedMeanDir nA nB V k)))
      = 2 * (∑ i : Fin nB, ∑ j : Fin d, ∑ k : Fin d,
          X i k * D k j * V i j)
        - 2 * (∑ i : Fin nB, ∑ j : Fin d, ∑ k : Fin d,
          mergedMean nA μA X k * D k j * V i j) := by
    have hsplit : (∑ j : Fin d, ∑ k : Fin d, D j k *
        ((∑ i : Fin nB, (V i j * X i k + X i j * V i k))
          - totalCount nA nB *
            (mergedMeanDir nA nB V j * mergedMean nA μA X k
              + mergedMean nA μA X j * mergedMeanDir nA nB V k)))
        = (∑ j : Fin d, ∑ k : Fin d, D j k *
            (∑ i : Fin nB, V i j * X i k))
          + (∑ j : Fin d, ∑ k : Fin d, D j k *
            (∑ i : Fin nB, X i j * V i k))
          - ((∑ j : Fin d, ∑ k : Fin d, D j k *
              (totalCount nA nB *
                (mergedMeanDir nA nB V j * mergedMean nA μA X k)))
            + (∑ j : Fin d, ∑ k : Fin d, D j k *
              (totalCount nA nB *
                (mergedMean nA μA X j * mergedMeanDir nA nB V k)))) := by
      simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib,
        mul_add, mul_sub]
    rw [hsplit, hR1, hR2, hM1, hM2]
    ring
  rw [halg] at hu
  have hres : (∑ i : Fin nB, ∑ j : Fin d, ∑ k : Fin d,
        (X i k - mergedMean nA μA X k) * D k j * V i j)
      = (∑ i : Fin nB, ∑ j : Fin d, ∑ k : Fin d,
          X i k * D k j * V i j)
        - (∑ i : Fin nB, ∑ j : Fin d, ∑ k : Fin d,
          mergedMean nA μA X k * D k j * V i j) := by
    simp only [sub_mul, Finset.sum_sub_distrib]
  convert hu using 1
  rw [hres]
  ring

end

end ChanCurrentGradient
