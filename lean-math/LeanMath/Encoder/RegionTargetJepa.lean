import LeanMath.Encoder.MaskedJepaLoss

/-!
# C92：phrase→region 目标集合、区域均值与 group 等权损失

有限集合代数：每个 phrase occurrence 对应一个非空 patch 集合；区域 mask 必须
覆盖该集合；区域均值只在该集合上取；空 phrase 集合和空 group 集合显式旁路；
总损失按有效 phrase group 等权平均，而不是按 patch/token 数加权。

不证明 Flickr 标注正确、offset 对齐、水平翻转映射、真实编码器无泄漏、
cosine 的零向量行为、预测器可达、梯度非零、B=1 训练稳定、DDP 通信、
checkpoint/RNG、语义对应或训练收益。
-/

namespace RegionTargetJepa

open MaskedJepaLoss

variable {ι κ γ : Type*} [Fintype ι] [DecidableEq ι]
  [Fintype κ] [DecidableEq κ] [Fintype γ] [DecidableEq γ]

/-- phrase g 的区域 patch 集合。`region g i=true` 表示 patch i 属于该 chain。 -/
def regionCount (region : γ → ι → Bool) (g : γ) : ℕ :=
  (Finset.univ.filter (fun i => region g i)).card

noncomputable def regionMean (region : γ → ι → Bool) (g : γ)
    (z : ι → ℝ) : ℝ :=
  if regionCount region g = 0 then 0
  else (∑ i ∈ Finset.univ.filter (fun i => region g i), z i) / (regionCount region g : ℝ)

/-- 一个有效 group 必须有至少一个区域 patch，且这些 patch 全部在 mask 中。 -/
def groupEligible (region mask : γ → ι → Bool) (g : γ) : Prop :=
  0 < regionCount region g ∧ ∀ i, region g i → mask g i

theorem regionMean_empty_zero (region : γ → ι → Bool) (g : γ) (z : ι → ℝ)
    (h : regionCount region g = 0) : regionMean region g z = 0 := by
  simp [regionMean, h]

theorem regionMask_covers_nonempty_region (region mask : γ → ι → Bool)
    (g : γ) (h : groupEligible region mask g) :
    ∀ i, region g i → mask g i := h.2

theorem regionMean_congr_on_region (region : γ → ι → Bool) (g : γ)
    (z w : ι → ℝ) (h : ∀ i, region g i → z i = w i) :
    regionMean region g z = regionMean region g w := by
  unfold regionMean
  have hsum : (∑ i ∈ Finset.univ.filter (fun i => region g i), z i)
      = ∑ i ∈ Finset.univ.filter (fun i => region g i), w i := by
    apply Finset.sum_congr rfl
    intro i hi
    exact h i ((Finset.mem_filter.mp hi).2)
  rw [hsum]

/-- 每个 group 的标量损失；`valid g` 表示该 phrase 已成功编码且未被截断。 -/
noncomputable def groupLoss (valid : γ → Bool) (loss : γ → ℝ) : ℝ :=
  maskedMean valid (fun _ => true) loss

theorem groupLoss_empty_zero (valid : γ → Bool) (loss : γ → ℝ)
    (h : ∀ g, ¬ valid g) : groupLoss valid loss = 0 := by
  apply (all_invalid_zero valid (fun _ => true) loss ?_).2
  intro g hg
  exact h g hg.1

theorem groupLoss_congr_on_valid (valid : γ → Bool) (loss loss' : γ → ℝ)
    (h : ∀ g, valid g → loss g = loss' g) :
    groupLoss valid loss = groupLoss valid loss' := by
  apply maskedMean_congr_on_active
  intro g hv _
  exact h g hv

/-- group 等权平均与 microbatch 等权累积的组合。不同 microbatch 的 group 数
可以不同；这里不声称等价于全局 phrase 数加权。 -/
noncomputable def microbatchGroupAverage {m : ℕ} (loss : Fin m → ℝ) : ℝ :=
  microbatchAverage loss

theorem microbatchGroupAverage_empty_window_zero {m : ℕ} (loss : Fin m → ℝ)
    (h : ∀ k, loss k = 0) : microbatchGroupAverage loss = 0 := by
  unfold microbatchGroupAverage microbatchAverage
  simp [h]

theorem microbatchGroupAverage_g4 (loss : Fin 4 → ℝ) :
    microbatchGroupAverage loss = (∑ k, loss k) / 4 := by
  rfl

end RegionTargetJepa
