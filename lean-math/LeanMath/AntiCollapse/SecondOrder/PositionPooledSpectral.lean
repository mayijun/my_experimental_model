import Mathlib
import LeanMath.AntiCollapse.SecondOrder.FiniteSampleGeometry
import LeanMath.AntiCollapse.SecondOrder.MbarSpaceUnification

/-! # 按内容位置 pooled 的残差 Gram：自由度、秩上界与空窗口

对应 `math/dev.md` §2.2.14.18 P8–P11。这里只证明有限样本实数代数：

* `nu = Σ_q max(n_q - 1, 0) = N - Q`，其中 `Q` 是非空位置数；
* `nu=0` 当且仅当每个非空位置恰有一个观测；
* 每个位置未缩放 Gram 的秩至多 `min(d,n_q-1)`，聚合 `W` 的秩至多 `min(d,nu)`；
* 任意两块按位置 Chan 合并的恒等式直接复用 V1/V2。

不证明统计无偏性、逐位置各向同性、矩阵谱支撑到特征值的完整转换、
当前编码器参数梯度非零、DDP 通信或训练收益。
-/

namespace PositionPooledSpectral

open BigOperators Finset Matrix

/-- 非空内容位置数 `Q = #{q | 0 < n_q}`。 -/
def activePositions {L : ℕ} (n : Fin L → ℕ) : ℕ :=
  (Finset.univ.filter (fun q => 0 < n q)).card

/-- 总观测数 `N = Σ_q n_q`。 -/
def totalObservations {L : ℕ} (n : Fin L → ℕ) : ℕ :=
  ∑ q : Fin L, n q

/-- pooled 残差自由度 `ν = Σ_q max(n_q-1,0)`。Nat 截断减法使空位置贡献 0。 -/
def residualDF {L : ℕ} (n : Fin L → ℕ) : ℕ :=
  ∑ q : Fin L, (n q - 1)

theorem totalObservations_eq_active_add_residualDF {L : ℕ} (n : Fin L → ℕ) :
    totalObservations n = activePositions n + residualDF n := by
  unfold totalObservations activePositions residualDF
  classical
  have hterm : ∀ q : Fin L,
      n q = (if 0 < n q then 1 else 0) + (n q - 1) := by
    intro q
    by_cases hq : 0 < n q
    · simp [hq, Nat.add_sub_of_le (Nat.succ_le_of_lt hq)]
    · have hz : n q = 0 := Nat.eq_zero_of_not_pos hq
      simp [hz]
  calc
    ∑ q : Fin L, n q = ∑ q : Fin L,
        ((if 0 < n q then 1 else 0) + (n q - 1)) :=
      Finset.sum_congr rfl (fun q _ => hterm q)
    _ = (∑ q : Fin L, if 0 < n q then 1 else 0)
        + ∑ q : Fin L, (n q - 1) := Finset.sum_add_distrib
    _ = (Finset.univ.filter (fun q => 0 < n q)).card
        + ∑ q : Fin L, (n q - 1) := by
      congr 1
      rw [Finset.sum_ite]
      simp

/-- `N-Q=ν` 的减法形式，便于直接连接实现中的 `N-Q`。 -/
theorem totalObservations_sub_active_eq_residualDF {L : ℕ} (n : Fin L → ℕ) :
    totalObservations n - activePositions n = residualDF n := by
  rw [totalObservations_eq_active_add_residualDF]
  omega

/-- `ν=0` 的逐位置刻画：空位置计数为 0，非空位置计数为 1。 -/
theorem residualDF_eq_zero_iff {L : ℕ} (n : Fin L → ℕ) :
    residualDF n = 0 ↔ ∀ q, n q ≤ 1 := by
  unfold residualDF
  constructor
  · intro h q
    have hq : n q - 1 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => Nat.zero_le _)).mp h q
        (Finset.mem_univ q)
    omega
  · intro h
    apply Finset.sum_eq_zero
    intro q _
    exact Nat.sub_eq_zero_of_le (h q)

/-- 每个内容位置至多一个观测时 `ν=0`；严格 `B=1,g=1` 是其特例。 -/
theorem residualDF_zero_of_each_le_one {L : ℕ} (n : Fin L → ℕ) (h : ∀ q, n q ≤ 1) :
    residualDF n = 0 := (residualDF_eq_zero_iff n).mpr h

/-- 单个位置的未缩放居中 Gram。样本轴是该内容位置跨序列的观测。 -/
noncomputable def positionGram {n d : ℕ} (z : Fin n → Fin d → ℝ) :
    Matrix (Fin d) (Fin d) ℝ :=
  CumulativeMemory.gramOn Finset.univ z

/-- 未缩放 Gram 的秩至多 `n-1`（`n>0`）；归一化 `1/n` 不改变秩上界。 -/
theorem positionGram_rank_le_pred {n d : ℕ} (z : Fin n → Fin d → ℝ) (hn : 0 < n) :
    Matrix.rank (positionGram z) ≤ n - 1 := by
  have hrange_le : LinearMap.range (positionGram z).mulVecLin
      ≤ DirectionGuidance.sampleSpan z := by
    intro v hv
    obtain ⟨w, hw⟩ := LinearMap.mem_range.mp hv
    rw [← hw]
    exact DirectionGuidance.directionD_mulVec_gram_in_span z w
  change (positionGram z).rank ≤ n - 1
  unfold Matrix.rank
  exact (Submodule.finrank_mono hrange_le).trans
    (FiniteSampleGeometry.sampleSpan_finrank_le_pred z hn)

theorem positionGram_rank_le_min {n d : ℕ} (z : Fin n → Fin d → ℝ) (hn : 0 < n) :
    Matrix.rank (positionGram z) ≤ min (n - 1) d := by
  apply le_min
  · exact positionGram_rank_le_pred z hn
  · simpa using Matrix.rank_le_card_width (positionGram z)

/-- 空位置的 Gram 为零矩阵，秩为 0。 -/
theorem positionGram_zero_n0 {d : ℕ} (z : Fin 0 → Fin d → ℝ) :
    positionGram z = 0 := by
  ext p q
  simp [positionGram, CumulativeMemory.gramOn]

/-- 任意位置（包括空位置）都有 `rank W_q ≤ min d (n_q-1)`。 -/
theorem positionGram_rank_le_residual {n d : ℕ} (z : Fin n → Fin d → ℝ) :
    Matrix.rank (positionGram z) ≤ min d (n - 1) := by
  by_cases hn : 0 < n
  · exact positionGram_rank_le_min z hn |>.trans (by omega)
  · have hz : n = 0 := Nat.eq_zero_of_not_pos hn
    subst n
    rw [positionGram_zero_n0]
    simp

/-- 聚合所有位置的未缩放 Gram。各位置可以有不同样本数。 -/
noncomputable def pooledGram {L d : ℕ} (n : Fin L → ℕ)
    (z : (q : Fin L) → Fin (n q) → Fin d → ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  ∑ q : Fin L, positionGram (z q)

/-- `mulVecLin` 与有限矩阵和相容。 -/
theorem pooledGram_mulVecLin_eq_sum {L d : ℕ} (n : Fin L → ℕ)
    (z : (q : Fin L) → Fin (n q) → Fin d → ℝ) :
    (pooledGram n z).mulVecLin
      = ∑ q : Fin L, (positionGram (z q)).mulVecLin := by
  ext w p
  simp [pooledGram, Finset.sum_apply]

/-- 总秩不超过逐位置秩之和。`LinearMap.rank_finsetSum_le` 给出算子秩版本，
再把矩阵秩定义展开为 `finrank`。 -/
theorem pooledGram_rank_le_sum {L d : ℕ} (n : Fin L → ℕ)
    (z : (q : Fin L) → Fin (n q) → Fin d → ℝ) :
    Matrix.rank (pooledGram n z) ≤ ∑ q : Fin L, Matrix.rank (positionGram (z q)) := by
  have h := LinearMap.rank_finsetSum_le (Finset.univ : Finset (Fin L))
    (fun q => (positionGram (z q)).mulVecLin)
  rw [← pooledGram_mulVecLin_eq_sum n z] at h
  simp only [Matrix.rank]
  have hcast : ((∑ q : Fin L, (positionGram (z q)).mulVecLin.rank) : Cardinal)
      = ↑(∑ q : Fin L, Module.finrank ℝ
          (LinearMap.range (positionGram (z q)).mulVecLin)) := by
    simp
  have hleft : (pooledGram n z).mulVecLin.rank
      = ↑(Module.finrank ℝ (LinearMap.range (pooledGram n z).mulVecLin)) :=
    Module.finrank_eq_rank ℝ (LinearMap.range (pooledGram n z).mulVecLin) |>.symm
  rw [hleft] at h
  have h' : (Module.finrank ℝ (LinearMap.range (pooledGram n z).mulVecLin) : Cardinal)
      ≤ ↑(∑ q : Fin L, Module.finrank ℝ
          (LinearMap.range (positionGram (z q)).mulVecLin)) := by
    rw [← hcast]
    exact h
  exact_mod_cast h'

/-- 逐位置截断之和：`rank W ≤ Σ_q min d (n_q-1)`。 -/
theorem pooledGram_rank_le_sum_min {L d : ℕ} (n : Fin L → ℕ)
    (z : (q : Fin L) → Fin (n q) → Fin d → ℝ) :
    Matrix.rank (pooledGram n z) ≤ ∑ q : Fin L, min d (n q - 1) := by
  apply (pooledGram_rank_le_sum n z).trans
  apply Finset.sum_le_sum
  intro q _
  exact positionGram_rank_le_residual (z q)

/-- 保守但便于实现的秩上界：`rank W ≤ Σ_q min d (n_q-1) ≤ ν`。 -/
theorem pooledGram_rank_le_residualDF {L d : ℕ} (n : Fin L → ℕ)
    (z : (q : Fin L) → Fin (n q) → Fin d → ℝ) :
    Matrix.rank (pooledGram n z) ≤ residualDF n := by
  apply (pooledGram_rank_le_sum_min n z).trans
  calc
    ∑ q : Fin L, min d (n q - 1) ≤ ∑ q : Fin L, (n q - 1) := by
      apply Finset.sum_le_sum
      intro q _
      exact min_le_right _ _
    _ = residualDF n := rfl

/-- `rank W ≤ min d ν`，正是 P9 的 `r`。 -/
theorem pooledGram_rank_le_min_dim_residualDF {L d : ℕ} (n : Fin L → ℕ)
    (z : (q : Fin L) → Fin (n q) → Fin d → ℝ) :
    Matrix.rank (pooledGram n z) ≤ min d (residualDF n) := by
  apply le_min
  · simpa using Matrix.rank_le_height (pooledGram n z)
  · exact pooledGram_rank_le_residualDF n z

/-- 单观测位置的 Gram 为零。用显式 `Fin 1` 索引避免依赖 `n_q=1` 的替换。 -/
theorem positionGram_one {d : ℕ} (z : Fin 1 → Fin d → ℝ) :
    positionGram z = 0 := by
  ext p q
  simp only [positionGram, CumulativeMemory.gramOn, CumulativeMemory.meanVecOn,
    Finset.univ_unique, Fin.default_eq_zero, Finset.sum_singleton,
    AcBufferH.meanOn, Finset.card_singleton, Nat.cast_one, div_one,
    Matrix.zero_apply]
  ring

/-- 所有 `n_q≤1` 时 pooled Gram 为零，因此严格 `B=1,g=1` 必须旁路。 -/
theorem pooledGram_eq_zero_of_each_le_one {L d : ℕ} (n : Fin L → ℕ)
    (z : (q : Fin L) → Fin (n q) → Fin d → ℝ) (h : ∀ q, n q ≤ 1) :
    pooledGram n z = 0 := by
  unfold pooledGram
  apply Finset.sum_eq_zero
  intro q _
  have hq : n q = 0 ∨ n q = 1 := by
    have hqle := h q
    omega
  rcases hq with hq0 | hq1
  · have hr : Matrix.rank (positionGram (z q)) = 0 := by
      have hle := positionGram_rank_le_residual (z q)
      have hzero : Matrix.rank (positionGram (z q)) ≤ 0 := by
        simpa [hq0] using hle
      exact Nat.eq_zero_of_le_zero hzero
    have hrange : LinearMap.range (positionGram (z q)).mulVecLin = ⊥ := by
      have hr0 : Module.finrank ℝ (LinearMap.range (positionGram (z q)).mulVecLin) = 0 := hr
      exact Submodule.finrank_eq_zero.mp hr0
    ext p q'
    have hv : (positionGram (z q)).mulVec (Pi.single q' 1) ∈
        (⊥ : Submodule ℝ (Fin d → ℝ)) := by
      rw [← hrange]
      exact LinearMap.mem_range_self _ _
    simpa using congrFun hv p
  · have hle := positionGram_rank_le_residual (z q)
    have hzero : Matrix.rank (positionGram (z q)) ≤ 0 := by
      simpa [hq1] using hle
    have hr : Matrix.rank (positionGram (z q)) = 0 := Nat.eq_zero_of_le_zero hzero
    have hrange : LinearMap.range (positionGram (z q)).mulVecLin = ⊥ := by
      have hr0 : Module.finrank ℝ (LinearMap.range (positionGram (z q)).mulVecLin) = 0 := hr
      exact Submodule.finrank_eq_zero.mp hr0
    ext p q'
    have hv : (positionGram (z q)).mulVec (Pi.single q' 1) ∈
        (⊥ : Submodule ℝ (Fin d → ℝ)) := by
      rw [← hrange]
      exact LinearMap.mem_range_self _ _
    simpa using congrFun hv p

end PositionPooledSpectral
