import Mathlib

/-! # 小窗口配对对比目标：有限 logits 的代数与导数边界

对应 `math/dev.md` §2.2.14.19 的 PC1–PC3。只验证逐行 log-softmax 的有限和
代数，不证明 RBF/余弦归一化的全部性质、假负例语义、编码器参数梯度非零、
检索泛化或训练收敛。
-/

namespace PairedContrastive

open Finset BigOperators

noncomputable section

/-- 一行正确 logit 为 `a`，所有候选 logit 由 `s : Fin G → ℝ` 给出。 -/
def rowLoss {G : ℕ} (s : Fin G → ℝ) (i : Fin G) : ℝ :=
  Real.log (∑ j : Fin G, Real.exp (s j)) - s i

theorem rowLoss_eq_log_sum_exp_sub_correct {G : ℕ} (s : Fin G → ℝ) (i : Fin G) :
    rowLoss s i = Real.log (∑ j : Fin G, Real.exp (s j)) - s i := rfl

/-- 每个指数都为正，因此有限候选的分母严格为正。 -/
theorem denominator_pos {G : ℕ} (s : Fin G → ℝ) (i : Fin G) :
    0 < ∑ j : Fin G, Real.exp (s j) := by
  have hi : i ∈ (Finset.univ : Finset (Fin G)) := Finset.mem_univ i
  have hnonneg : ∀ j ∈ (Finset.univ : Finset (Fin G)), 0 ≤ Real.exp (s j) :=
    fun j _ => le_of_lt (Real.exp_pos _)
  exact Finset.sum_pos (fun j _ => Real.exp_pos _) ⟨i, hi⟩

/-- **PC-L1（非负）**：正确候选的指数不超过分母，故 log 比非负。 -/
theorem rowLoss_nonneg {G : ℕ} (s : Fin G → ℝ) (i : Fin G) :
    0 ≤ rowLoss s i := by
  unfold rowLoss
  have hden : 0 < ∑ j : Fin G, Real.exp (s j) := denominator_pos s i
  have hterm : Real.exp (s i) ≤ ∑ j : Fin G, Real.exp (s j) := by
    apply Finset.single_le_sum (fun j _ => le_of_lt (Real.exp_pos _))
    exact Finset.mem_univ i
  have hlog : s i ≤ Real.log (∑ j : Fin G, Real.exp (s j)) := by
    have := Real.log_le_log (Real.exp_pos (s i)) hterm
    rwa [Real.log_exp] at this
  linarith

/-- 所有 logit 相等时，行损失恰为 `log G`（包括 `G=0` 的空行不可调用）。 -/
theorem rowLoss_constant {G : ℕ} (hG : 0 < G) (c : ℝ) (i : Fin G) :
    rowLoss (fun _ => c) i = Real.log (G : ℝ) := by
  have hG' : (G : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hG)
  unfold rowLoss
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [Real.log_mul hG' (ne_of_gt (Real.exp_pos c)), Real.log_exp]
  ring

/-- **PC-L2**：正确 logit 严格大于所有其他候选时，行损失严格小于 `log G`。
这里只要求其他项严格更小，不要求间隔大小；`G≥2` 时该前提可满足。 -/
theorem rowLoss_lt_log_card_of_correct_max {G : ℕ} (s : Fin G → ℝ) (i : Fin G)
    (hG : 1 < G) (hmax : ∀ j, j ≠ i → s j < s i) :
    rowLoss s i < Real.log (G : ℝ) := by
  have hGpos : 0 < G := lt_trans Nat.zero_lt_one hG
  have hexp : ∀ j, j ≠ i → Real.exp (s j) < Real.exp (s i) :=
    fun j hj => Real.exp_lt_exp.mpr (hmax j hj)
  have hsum : ∑ j : Fin G, Real.exp (s j) < (G : ℝ) * Real.exp (s i) := by
    rw [← Finset.add_sum_erase Finset.univ (fun j => Real.exp (s j))
      (Finset.mem_univ i)]
    have hrest : ∑ j ∈ Finset.univ.erase i, Real.exp (s j)
        < ((G - 1 : ℕ) : ℝ) * Real.exp (s i) := by
      have hcard : (Finset.univ.erase i).card = G - 1 := by
        rw [Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ,
          Fintype.card_fin]
      have hnonempty : (Finset.univ.erase i).Nonempty := by
        obtain ⟨j, hj⟩ := Fintype.exists_ne_of_one_lt_card (by simpa using hG) i
        exact ⟨j, Finset.mem_erase.mpr ⟨hj, Finset.mem_univ j⟩⟩
      have hlt := Finset.sum_lt_sum_of_nonempty hnonempty (fun j hj =>
        hexp j (Finset.mem_erase.mp hj).1)
      have hconst : ∑ _j ∈ Finset.univ.erase i, Real.exp (s i)
          = ((G - 1 : ℕ) : ℝ) * Real.exp (s i) := by
        rw [Finset.sum_const, hcard]
        simp [nsmul_eq_mul]
      rw [hconst] at hlt
      exact hlt
    have hGi : (G : ℝ) = ((G - 1 : ℕ) : ℝ) + 1 := by
      have : G - 1 + 1 = G := Nat.sub_add_cancel (by omega)
      norm_cast; omega
    rw [hGi, add_mul, one_mul]
    linarith
  have hpos : 0 < Real.exp (s i) := Real.exp_pos _
  have hGreal : 0 < (G : ℝ) := by exact_mod_cast hGpos
  have hlog : Real.log (∑ j : Fin G, Real.exp (s j))
      < Real.log ((G : ℝ) * Real.exp (s i)) :=
    Real.log_lt_log (denominator_pos s i) hsum
  rw [Real.log_mul (ne_of_gt hGreal) (ne_of_gt hpos), Real.log_exp] at hlog
  unfold rowLoss
  linarith

/-- `G=2` 单行、正确 logit `a`、错误 logit `b` 的稳定 softplus 形式。 -/
noncomputable def pairLoss (a b : ℝ) : ℝ := Real.log (1 + Real.exp (b - a))

theorem pairLoss_eq_rowLoss (a b : ℝ) :
    rowLoss (fun j : Fin 2 => if j = 0 then a else b) 0 = pairLoss a b := by
  unfold rowLoss pairLoss
  norm_num [Fin.sum_univ_two]
  have ha : Real.exp a ≠ 0 := ne_of_gt (Real.exp_pos a)
  have hb : Real.exp b ≠ 0 := ne_of_gt (Real.exp_pos b)
  rw [show Real.exp a + Real.exp b
      = Real.exp a * (1 + Real.exp (b - a)) by
    rw [Real.exp_sub]
    field_simp [ha]]
  rw [Real.log_mul ha (by linarith [Real.exp_pos (b - a)]), Real.log_exp]
  ring

theorem pairLoss_hasDerivAt_correct (a b : ℝ) :
    HasDerivAt (fun x => pairLoss x b)
      (-(Real.exp (b - a) / (1 + Real.exp (b - a)))) a := by
  have hpos : 0 < 1 + Real.exp (b - a) := by linarith [Real.exp_pos (b - a)]
  have hinner : HasDerivAt (fun x : ℝ => b - x) (-1) a := by
    have h := (hasDerivAt_id a).neg.const_add b
    convert h using 1
    funext x
    simp [sub_eq_add_neg]
  have hexp := (Real.hasDerivAt_exp (b - a)).comp a hinner
  have hone := hexp.const_add 1
  have hlog := (Real.hasDerivAt_log (ne_of_gt hpos)).comp a hone
  convert hlog using 1
  · funext x
    simp [pairLoss]
  · field_simp [ne_of_gt hpos]

theorem pairLoss_hasDerivAt_other (a b : ℝ) :
    HasDerivAt (fun x => pairLoss a x)
      (Real.exp (b - a) / (1 + Real.exp (b - a))) b := by
  have hpos : 0 < 1 + Real.exp (b - a) := by linarith [Real.exp_pos (b - a)]
  have hinner : HasDerivAt (fun x : ℝ => x - a) 1 b := by
    simpa using (hasDerivAt_id b).sub_const a
  have hexp := (Real.hasDerivAt_exp (b - a)).comp b hinner
  have hone := hexp.const_add 1
  have hlog := (Real.hasDerivAt_log (ne_of_gt hpos)).comp b hone
  convert hlog using 1
  · funext x
    simp [pairLoss]
  · field_simp [ne_of_gt hpos]

/-- **PC-L3（相等点非零梯度）**：`a=b` 时正确/错误 logit 的导数分别为 `-1/2`、
`+1/2`。它只说明 logit 层的排序压力，不说明归一化 pooled 编码器的参数梯度。 -/
theorem pairLoss_equal_logits_derivatives (a : ℝ) :
    deriv (fun x => pairLoss x a) a = -(1 / 2 : ℝ) ∧
    deriv (fun x => pairLoss a x) a = (1 / 2 : ℝ) := by
  constructor
  · have h := (pairLoss_hasDerivAt_correct a a).deriv
    norm_num [pairLoss] at h ⊢
    exact h
  · have h := (pairLoss_hasDerivAt_other a a).deriv
    norm_num [pairLoss] at h ⊢
    exact h

end

end PairedContrastive
