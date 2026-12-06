import Mathlib

/-! # C10：可达子空间上的单侧弱特征值地板

对应 `math/dev.md` §2.2.16 C10。`m` 是弱方向数量，总秩为 `m+1`；
`Fin m` 显式对应第 2..m+1 个特征方向。`alpha>0`，
`h(x)=[alpha-x]_+²/alpha`。

证明：非负/零集、`h(0)=alpha`、零谱导数 `-2`、达标区零导数、top1 不进入
求和、动态秩上限算术，以及固定基二次型的方向导数。

未证明：矩阵到有序特征值的接口、特征向量旋转/重根次微分、真实 eigh/autograd、
参数 Jacobian、DDP、Adam、训练收敛或语义收益。
-/

namespace WeakDirectionFloor

open BigOperators Finset

noncomputable section

def h (α x : ℝ) : ℝ := (max 0 (α - x)) ^ 2 / α

def weakIndex {m : ℕ} (i : Fin m) : Fin (m + 1) :=
  ⟨i.val + 1, by omega⟩

def topIndex (m : ℕ) : Fin (m + 1) := ⟨0, by omega⟩

def floorLoss {m : ℕ} (α : ℝ) (lam : Fin (m + 1) → ℝ) : ℝ :=
  ∑ i : Fin m, h α (lam (weakIndex i)) / (m : ℝ)

def rmax (d N : ℕ) : ℕ := min d (N - 1)

theorem h_nonneg {α x : ℝ} (hα : 0 < α) : 0 ≤ h α x := by
  exact div_nonneg (sq_nonneg _) (le_of_lt hα)

theorem h_eq_zero_iff {α x : ℝ} (hα : 0 < α) :
    h α x = 0 ↔ α ≤ x := by
  unfold h
  rw [div_eq_zero_iff]
  constructor
  · rintro (hz | hz)
    · have hs : max 0 (α - x) = 0 := sq_eq_zero_iff.mp hz
      by_contra hle
      have hle' : ¬α - x ≤ 0 := by
        intro hx
        exact hle (by linarith)
      have hpos : 0 < α - x := lt_of_not_ge hle'
      rw [max_eq_right (le_of_lt hpos)] at hs
      exact (show α - x ≠ 0 from ne_of_gt hpos) hs
    · exact False.elim ((ne_of_gt hα) hz)
  · intro hx
    have hnonpos : α - x ≤ 0 := by linarith
    rw [max_eq_left hnonpos]
    norm_num

theorem h_zero {α : ℝ} (hα : 0 < α) : h α 0 = α := by
  unfold h
  have hpos : 0 < α - 0 := by linarith
  rw [max_eq_right (le_of_lt hpos)]
  simp only [sub_zero]
  field_simp [ne_of_gt hα]

theorem h_hasDerivAt_below {α x : ℝ} (hx : x < α) :
    HasDerivAt (fun y => h α y) (-2 * (α - x) / α) x := by
  have hnear : ∀ᶠ y in nhds x, y < α := eventually_lt_nhds hx
  have hloc : (fun y => h α y) =ᶠ[nhds x] (fun y => (α - y) ^ 2 / α) := by
    filter_upwards [hnear] with y hy
    unfold h
    have hpos : 0 ≤ α - y := by linarith
    rw [max_eq_right hpos]
  have hp := ((hasDerivAt_id x).const_sub α).pow 2
  have h1 : HasDerivAt (fun y : ℝ => (α - y) ^ 2) (-2 * (α - x)) x := by
    convert hp using 1
    · funext y
      simp only [id_eq, pow_two, Pi.mul_apply]
    · simp only [id_eq]
      ring
  have hd := h1.div_const α
  have hd' : HasDerivAt (fun y : ℝ => (α - y) ^ 2 / α)
      (-2 * (α - x) / α) x := by
    convert hd using 1
  exact hd'.congr_of_eventuallyEq hloc

theorem h_zero_hasDerivAt {α : ℝ} (hα : 0 < α) :
    HasDerivAt (fun y => h α y) (-2) 0 := by
  have hd := h_hasDerivAt_below (show (0 : ℝ) < α from hα)
  convert hd using 1
  simp only [sub_zero]
  field_simp [ne_of_gt hα]

theorem h_hasDerivAt_above {α x : ℝ} (hx : α < x) :
    HasDerivAt (fun y => h α y) 0 x := by
  have hnear : ∀ᶠ y in nhds x, α < y := eventually_gt_nhds hx
  have hloc : (fun y => h α y) =ᶠ[nhds x] (fun _ => 0) := by
    filter_upwards [hnear] with y hy
    unfold h
    have hneg : α - y ≤ 0 := by linarith
    rw [max_eq_left hneg]
    norm_num
  exact (hasDerivAt_const x 0).congr_of_eventuallyEq hloc

theorem floorLoss_nonneg {m : ℕ} (hm : 1 ≤ m) (α : ℝ) (hα : 0 < α)
    (lam : Fin (m + 1) → ℝ) : 0 ≤ floorLoss α lam := by
  have hmnonneg : (0 : ℝ) ≤ (m : ℝ) := by exact_mod_cast (Nat.zero_le _)
  unfold floorLoss
  apply Finset.sum_nonneg
  intro i _
  exact div_nonneg (h_nonneg hα) hmnonneg

theorem floorLoss_eq_zero_iff {m : ℕ} (hm : 1 ≤ m) (α : ℝ) (hα : 0 < α)
    (lam : Fin (m + 1) → ℝ) :
    floorLoss α lam = 0 ↔ ∀ i : Fin m, α ≤ lam (weakIndex i) := by
  have hmne : (m : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hm)
  have hmnonneg : (0 : ℝ) ≤ (m : ℝ) := by exact_mod_cast (Nat.zero_le _)
  unfold floorLoss
  constructor
  · intro hloss i
    have hnonneg : ∀ j ∈ Finset.univ,
        0 ≤ h α (lam (weakIndex j)) / (m : ℝ) :=
      fun j _ => div_nonneg (h_nonneg hα) hmnonneg
    have hz := (Finset.sum_eq_zero_iff_of_nonneg hnonneg).mp hloss i (Finset.mem_univ i)
    have hh : h α (lam (weakIndex i)) = 0 :=
      (div_eq_zero_iff.mp hz).resolve_right hmne
    exact (h_eq_zero_iff hα).mp hh
  · intro hall
    apply Finset.sum_eq_zero
    intro i _
    have hh : h α (lam (weakIndex i)) = 0 :=
      (h_eq_zero_iff hα).mpr (hall i)
    rw [hh]
    norm_num

/-- 第 0 个特征值（top1）不出现在损失中：改变它不改变 `floorLoss`。 -/
theorem floorLoss_independent_of_top1 {m : ℕ} (α : ℝ)
    (lam lam' : Fin (m + 1) → ℝ)
    (htop : ∀ i : Fin (m + 1), i ≠ topIndex m → lam i = lam' i) :
    floorLoss α lam = floorLoss α lam' := by
  unfold floorLoss
  apply Finset.sum_congr rfl
  intro i _
  have hne : weakIndex i ≠ topIndex m := by
    intro heq
    have hval := congrArg Fin.val heq
    simp [weakIndex, topIndex] at hval
  exact congrArg (fun y => h α y / (m : ℝ))
    (htop (weakIndex i) hne)

theorem rmax_le_one_of_N_le_two {d N : ℕ} (hN : N ≤ 2) : rmax d N ≤ 1 := by
  unfold rmax
  exact le_trans (min_le_right _ _) (by omega)

theorem rmax_eq_zero_of_N_le_one {d N : ℕ} (hN : N ≤ 1) : rmax d N = 0 := by
  unfold rmax
  have hz : N - 1 = 0 := by omega
  rw [hz]
  exact min_eq_right (Nat.zero_le d)

/-- 固定单位方向 q(t)=q+t*v 的二次型路径；只证明固定基 surrogate。 -/
theorem fixedQuadratic_hasDerivAt (q v : ℝ) :
    HasDerivAt (fun t : ℝ => q + t * v) v 0 := by
  have h := (hasDerivAt_id (0 : ℝ)).const_mul v
  convert h.add_const q using 1
  · funext t
    simp only [id_eq]
    ring
  · ring

set_option maxHeartbeats 800000 in
theorem fixedLoss_hasDerivAt {α q v : ℝ} (hq : q < α) :
    HasDerivAt (fun t : ℝ => h α (q + t * v))
      (-2 * (α - q) / α * v) 0 := by
  have hq' : HasDerivAt (fun y => h α y) (-2 * (α - q) / α) q :=
    h_hasDerivAt_below hq
  have hp := fixedQuadratic_hasDerivAt q v
  have hpoint : q + 0 * v = q := by ring
  have hq'' : HasDerivAt (fun y => h α y) (-2 * (α - q) / α) (q + 0 * v) := by
    rw [hpoint]
    exact hq'
  exact hq''.comp 0 hp

/-- 精确秩 1 的表示路径：弱坐标 q=0，且沿只改变 top1 行幅度的切向
`q(t)=0+t*0`。虽然 `h'(0)=-2`，经该诱导协方差路径的导数为 0。
这不是说任意矩阵方向 V₂₂ 都为 0；`fixedLoss_hasDerivAt` 已给出一般
V₂₂=v 时的 -2v。此处否定的是把矩阵方向导数当成真实表示逃逸保证。 -/
theorem exact_rank_one_row_tangent_has_zero_deriv {α : ℝ} (hα : 0 < α) :
    deriv (fun t : ℝ => h α (0 + t * (0 : ℝ))) 0 = 0 := by
  have hd := fixedLoss_hasDerivAt (α := α) (q := 0) (v := 0) hα
  simpa using hd.deriv

end

end WeakDirectionFloor
