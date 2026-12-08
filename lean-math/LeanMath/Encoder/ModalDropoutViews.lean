import LeanMath.Encoder.MaskedJepaLoss

/-!
# C70：目标内容 dropout 双视图的有限契约

对应 `math/dev.md#sec-2.2.16-c70`。这里只证明：

* replaced 目标是 valid 目标的子集，空目标走既有零均值分支；
* 在“实际改变的位置必被写成 mask id”的前提下，ctx 目标位不保留原 token；
* 全内容 drop 覆盖所有 valid 目标位；
* 全局 microbatch 奇偶调度在两步内换向，标准 `4j` 起始的四步窗口中
  图像/文本各有两次 ctx、两次 drop；
* `g=4` 的等权窗口和可以按两个 ctx、两个 drop 项重新分组。

不证明 RNG、真实 mask kernel、编码器无泄漏、DDP、resume、参数梯度、
跨模态配对、反塌缩或训练收益。
-/

namespace ModalDropoutViews

variable {ι token : Type*} [Fintype ι] [DecidableEq ι] [DecidableEq token]

/-- C70 的实际目标集合：valid 且本次 cross-prediction mask 确实改变了输入。 -/
def target (valid changed : ι → Bool) : ι → Bool :=
  MaskedJepaLoss.active valid changed

@[simp] theorem mem_target (valid changed : ι → Bool) (i : ι) :
    target valid changed i = true ↔ valid i = true ∧ changed i = true := by
  simp [target, MaskedJepaLoss.active]

/-- 目标集合是 valid 集合的子集。 -/
theorem target_subset_valid (valid changed : ι → Bool) (i : ι)
    (hi : target valid changed i = true) : valid i = true :=
  (mem_target valid changed i).mp hi |>.1

/-- 空目标时计数与 masked mean 均为零；复用既有 L2 定理。 -/
theorem empty_target_zero (valid changed : ι → Bool) (loss : ι → ℝ)
    (hempty : ∀ i, ¬ (valid i = true ∧ changed i = true)) :
    MaskedJepaLoss.targetCount valid changed = 0 ∧
      MaskedJepaLoss.maskedMean valid changed loss = 0 := by
  apply MaskedJepaLoss.all_invalid_zero
  intro i hi
  exact hempty i hi

/-- ctx 的直接答案掩码事实：若原 token 被实际改变，且 mask 写入规则成立，
则该位置的 query token 是 `maskId`。`orig ≠ ctx` 是 Prop 形式的实际改变。 -/
theorem ctx_replaced_query_is_mask
    (orig ctx : ι → token) (maskId : token) (i : ι)
    (hwrite : orig i ≠ ctx i → ctx i = maskId)
    (hchanged : orig i ≠ ctx i) : ctx i = maskId :=
  hwrite hchanged

/-- 对布尔目标位使用的 ctx 版本：`changed i=true` 且原/扰动 id 不同。 -/
theorem ctx_target_query_is_mask
    (valid changed : ι → Bool) (orig ctx : ι → token) (maskId : token) (i : ι)
    (hwrite : ∀ j, orig j ≠ ctx j → ctx j = maskId)
    (htarget : target valid changed i = true)
    (hchanged : orig i ≠ ctx i) : ctx i = maskId := by
  have _ := target_subset_valid valid changed i htarget
  exact ctx_replaced_query_is_mask orig ctx maskId i (hwrite i) hchanged

/-- drop 视图覆盖所有 valid 位置，因此也覆盖任意 C70 目标位。 -/
theorem drop_target_query_is_mask
    (valid changed : ι → Bool) (drop : ι → token) (maskId : token) (i : ι)
    (hdrop : ∀ j, valid j = true → drop j = maskId)
    (htarget : target valid changed i = true) : drop i = maskId := by
  exact hdrop i (target_subset_valid valid changed i htarget)

/-- 两种目标内容视图。 -/
inductive View where
  | ctx
  | fullMask

/-- 偶数全局 microbatch：图像 ctx、文本 drop。 -/
def imageView (r : ℕ) : View := if r % 2 = 0 then View.ctx else View.fullMask

/-- 文本与图像相反，保证每个 microbatch 两个方向都计算且模式互补。 -/
def textView (r : ℕ) : View := if r % 2 = 0 then View.fullMask else View.ctx

theorem imageView_even (j : ℕ) : imageView (2 * j) = View.ctx := by
  simp [imageView, Nat.mul_mod]

theorem imageView_odd (j : ℕ) : imageView (2 * j + 1) = View.fullMask := by
  simp [imageView, Nat.add_mod, Nat.mul_mod]

theorem textView_even (j : ℕ) : textView (2 * j) = View.fullMask := by
  simp [textView, Nat.mul_mod]

theorem textView_odd (j : ℕ) : textView (2 * j + 1) = View.ctx := by
  simp [textView, Nat.add_mod, Nat.mul_mod]

/-- 任意相邻两个全局序号中，图像恰好经历 ctx/drop 各一次。 -/
theorem image_next_two_one_each (r : ℕ) :
    (imageView r = View.ctx ∧ imageView (r + 1) = View.fullMask) ∨
      (imageView r = View.fullMask ∧ imageView (r + 1) = View.ctx) := by
  by_cases h : r % 2 = 0
  · left
    constructor
    · simp [imageView, h]
    · simp [imageView, Nat.add_mod, h]
  · right
    have h1 : r % 2 = 1 := by omega
    constructor
    · simp [imageView, h1]
    · have : (r + 1) % 2 = 0 := by omega
      simp [imageView, this]

/-- 文本在任意相邻两步中也各经历 drop/ctx 一次。 -/
theorem text_next_two_one_each (r : ℕ) :
    (textView r = View.fullMask ∧ textView (r + 1) = View.ctx) ∨
      (textView r = View.ctx ∧ textView (r + 1) = View.fullMask) := by
  by_cases h : r % 2 = 0
  · left
    constructor
    · simp [textView, h]
    · have : (r + 1) % 2 = 1 := by omega
      simp [textView, this]
  · right
    have h1 : r % 2 = 1 := by omega
    constructor
    · simp [textView, h1]
    · have : (r + 1) % 2 = 0 := by omega
      simp [textView, this]

/-- 标准 g=4 optimizer window 的四个起点：4j, 4j+1, 4j+2, 4j+3。 -/
theorem image_four_offsets (j : ℕ) :
    imageView (4 * j) = View.ctx ∧
      imageView (4 * j + 1) = View.fullMask ∧
      imageView (4 * j + 2) = View.ctx ∧
      imageView (4 * j + 3) = View.fullMask := by
  constructor
  · simp [imageView, Nat.mul_mod]
  · constructor
    · simp [imageView, Nat.add_mod, Nat.mul_mod]
    · constructor
      · have : (4 * j + 2) % 2 = 0 := by omega
        simp [imageView, this]
      · have : (4 * j + 3) % 2 = 1 := by omega
        simp [imageView, this]

theorem text_four_offsets (j : ℕ) :
    textView (4 * j) = View.fullMask ∧
      textView (4 * j + 1) = View.ctx ∧
      textView (4 * j + 2) = View.fullMask ∧
      textView (4 * j + 3) = View.ctx := by
  constructor
  · simp [textView, Nat.mul_mod]
  · constructor
    · have : (4 * j + 1) % 2 = 1 := by omega
      simp [textView, this]
    · constructor
      · have : (4 * j + 2) % 2 = 0 := by omega
        simp [textView, this]
      · have : (4 * j + 3) % 2 = 1 := by omega
        simp [textView, this]

/-- g=4 等权窗口和的分组恒等式。`loss k` 是第 k 个 microbatch 的块损失，
`w` 是四块共享的既有 PAC/课程/配置权重；本定理不涉及不同目标 token 数。 -/
theorem image_window4_sum_grouped (j : ℕ) (w : ℝ) (loss : Fin 4 → ℝ) :
    (∑ k : Fin 4, w * loss k) / 4 =
      w / 4 * ((loss 0 + loss 2) + (loss 1 + loss 3)) := by
  have h := image_four_offsets j
  rw [Fin.sum_univ_four]
  ring

/-- 文本窗口具有相同的等权分组代数；视图标签与图像互补不改变求和恒等式。 -/
theorem text_window4_sum_grouped (j : ℕ) (w : ℝ) (loss : Fin 4 → ℝ) :
    (∑ k : Fin 4, w * loss k) / 4 =
      w / 4 * ((loss 0 + loss 2) + (loss 1 + loss 3)) := by
  rw [Fin.sum_univ_four]
  ring

/-- 若把 k=0,2 记为 ctx、k=1,3 记为 drop，则分组只是加法交换律；
这里再以显式视图参数写出 C70.6 的形式。 -/
theorem window4_ctx_drop_sum
    (ctx0 ctx2 drop1 drop3 w : ℝ) :
    (w * ctx0 + w * drop1 + w * ctx2 + w * drop3) / 4 =
      w / 4 * ((ctx0 + ctx2) + (drop1 + drop3)) := by
  ring

end ModalDropoutViews
