import Mathlib
import LeanMath.AntiCollapse.SecondOrder.MbarSpaceUnification

/-! # 文本 Encoder Z 的 pad 不变性：当前实现反例与条件性逐层证明

对应 `math/dev.md` §2.2.14.22（候选）与 `math/archive.md` 中“无条件不变”的否定边界。

**结论必须分两层读：**

1. 当前 `TextEncoder` 使用 `x + pos_embed`、无 key padding mask 的注意力和无 pad
   边界重置的 SSM，因此“任意左右 pad 不改变有效内容 Z”是假命题。下面给出绝对
   位置偏置导致首内容不同的有限反例。
2. 若未来实现满足：内容位置只依赖有效内容序号 `q`、跨位置算子对 pad 隔离、
   每个 block 保持该性质、读出只汇聚有效槽，则有效内容槽的表示与 pad 的位置和
   数量无关。这里把跨位置层的隔离性作为**显式算子契约**，不声称现有
   SDPA/associative_scan 已自动满足。

不证明：RoPE 已接入、SSM 已正确 reset、kernel 数值等价、packing 序列隔离、
训练效果或全 pad 时存在语义可读输出。
-/

namespace EncoderPaddingInvariance

open MbarSpaceUnification

/-! ## 1. 当前绝对位置路径的反例 -/

/-- 两个长度为 2 的布局：右 pad `[c,pad]` 与左 pad `[pad,c]`。 -/
def absRight (c : ℝ) : Fin 2 → Option ℝ := fun l => if l = 0 then some c else none
def absLeft (c : ℝ) : Fin 2 → Option ℝ := fun l => if l = 1 then some c else none

/-- 当前入口的抽象：有效内容嵌入 `e(c)` 后加**物理下标**绝对位置向量；
pad 槽也加位置向量并参与后续主干。 -/
def absPosZ (e : ℝ → ℝ) (pos : Fin 2 → ℝ) (x : Fin 2 → Option ℝ) (l : Fin 2) : ℝ :=
  (x l).elim 0 e + pos l

/-- **N1（当前绝对位置编码不可能 pad 不变）**：取 `pos 0=0,pos 1=1`、`e=id`，
同一内容 `c=0` 在右 pad 的内容位置 0 得 0，在左 pad 的内容位置 1 得 1。
因此不能对当前结构证明有效内容 Z 的左右 pad 不变。 -/
theorem absolute_position_not_padding_invariant :
    absPosZ id (fun l => if l = 0 then 0 else 1) (absRight 0) 0
      ≠ absPosZ id (fun l => if l = 0 then 0 else 1) (absLeft 0) 1 := by
  norm_num [absPosZ, absRight, absLeft]

/-! ## 2. 内容规范布局：比较的是有效内容槽，不是 pad 物理槽 -/

variable {α d : Type*} [DecidableEq α]

/-- 一个编码器状态：每个物理槽位携带内容或 pad；内容向量空间为 `V`。 -/
abbrev State (L : ℕ) (V : Type*) := Fin L → Option V

/-- 从原始 token id 到嵌入向量的逐位置映射。它不能读取其它位置。 -/
def embedSlots {L : ℕ} {V : Type*} (embed : α → V) (x : ContentSlots L α) : State L V :=
  fun l => Option.map embed (x l)

/-- 内容位置编码：只对 `Some` 槽加偏置，且偏置只由内容序号 `q` 决定。
这里直接用 `contentIndex` 的逆 `q` 不方便，故以内容槽索引 `j` 为参数；
后续规范布局中 `l=j`，所以 `pos j` 就是 RoPE/内容位置的抽象。 -/
def contentPos {L : ℕ} {V : Type*} [Add V] (pos : ℕ → V) (x : State L V) : State L V :=
  fun l => Option.map (fun v => v + pos l.val) (x l)

/-! ## 3. 跨位置算子的 pad 隔离契约

`SequenceOp` 是任意注意力/SSM/block 的抽象。我们要求：若两个布局在内容槽
`j : Fin n` 上的规范化状态相同，则算子在该内容槽上的输出也相同。

这里的输入下标 `j` 是**规范内容序号**，不是原始物理下标。具体实现需要先完成
`q` 收集，或使用带 valid mask/sequence boundary 的等价计算。 -/

/-- 只在有效槽上要求不变性的序列算子。 -/
structure ContentSafeOp (n : ℕ) (V : Type*) where
  run : (Fin n → V) → (Fin n → Bool) → Fin n → V
  safe : ∀ (x y : Fin n → V) (vx vy : Fin n → Bool) (j : Fin n),
    vx j → (∀ k, vx k = vy k) → (∀ k, vx k → x k = y k) →
    run x vx j = run y vy j

/-- 逐点映射满足内容安全：当前 j 有效时，只需 `x j=y j`。 -/
def pointwiseContentSafe (n : ℕ) {V : Type*} (f : V → V) : ContentSafeOp n V where
  run x _ j := f (x j)
  safe := by
    intro x y vx vy j hj hv hxy
    exact congrArg f (hxy j hj)

/-- 恒等序列算子（残差/归一化等不混合位置的层可视为其组合）。 -/
def identityContentSafe (n : ℕ) (V : Type*) : ContentSafeOp n V where
  run x _ j := x j
  safe := by
    intro x y vx vy j hj hv hxy
    exact hxy j hj

/-- 两个内容安全算子的复合仍内容安全。 -/
def compContentSafe {n : ℕ} {V : Type*}
    (f g : ContentSafeOp n V) : ContentSafeOp n V where
  run x v j := f.run (fun k => g.run x v k) v j
  safe := by
    intro x y vx vy j hj hv hxy
    apply f.safe _ _ vx vy j hj hv
    intro k hk
    exact g.safe x y vx vy k hk hv hxy

/-- **E1（block 复合保持 pad 隔离）**：任意有限个 ContentSafeOp 顺序复合，
在有效槽上只依赖各有效槽的共同规范状态。 -/
theorem fold_contentSafe {n : ℕ} {V : Type*} (ops : List (ContentSafeOp n V))
    (x y : Fin n → V) (vx vy : Fin n → Bool) (j : Fin n)
    (hj : vx j) (hv : ∀ k, vx k = vy k) (hxy : ∀ k, vx k → x k = y k) :
    ops.foldl (fun z op k => op.run z vx k) x j
      = ops.foldl (fun z op k => op.run z vy k) y j := by
  have hall : ∀ k, vx k →
      ops.foldl (fun z op k => op.run z vx k) x k
        = ops.foldl (fun z op k => op.run z vy k) y k := by
    induction ops generalizing x y with
    | nil => exact hxy
    | cons op ops ih =>
        apply ih
        intro k hk
        exact op.safe x y vx vy k hk hv hxy
  exact hall j hj

/-! ## 4. pad-aware 池化 -/

/-- 有效槽均值；无有效槽时返回零向量，避免除零产生伪健康内容。 -/
noncomputable def maskedMean {n : ℕ} {V : Type*} [AddCommGroup V] [Module ℝ V]
    (x : Fin n → V) (valid : Fin n → Bool) : V :=
  let cnt := (Finset.univ.filter (fun k => valid k)).card
  if cnt = 0 then 0
  else (cnt : ℝ)⁻¹ • ∑ k ∈ Finset.univ.filter (fun k => valid k), x k

/-! ### SSM 边界：pad 必须“跳过且保持状态”，不只是把输入置零 -/

/-- 扫描一个 `(valid,token)` 列表；无效项保持状态且不输出。 -/
def scanSkipPad {S V : Type*} (step : S → V → S × V) (s : S) :
    List (Bool × V) → List V
  | [] => []
  | (false, _) :: xs => scanSkipPad step s xs
  | (true, x) :: xs =>
      let (s', y) := step s x
      y :: scanSkipPad step s' xs

/-- **E1S（SSM pad skip）**：过滤无效项不改变有效输出序列。等价地，左/右 pad
只要有效 token 顺序相同，扫描的有效输出就相同。若 `step` 在 pad 上仍更新状态，
该引理不适用。 -/
theorem scanSkipPad_filter_invalid {S V : Type*} (step : S → V → S × V) (s : S)
    (xs : List (Bool × V)) :
    scanSkipPad step s xs
      = scanSkipPad step s (xs.filter (fun p => p.1)) := by
  induction xs generalizing s with
  | nil => rfl
  | cons a xs ih =>
      rcases a with ⟨valid, x⟩
      by_cases hv : valid
      · simp only [hv, List.filter_cons_of_pos, scanSkipPad]
        rcases step s x with ⟨s', y⟩
        simp [ih]
      · simp only [hv, Bool.false_eq_true, List.filter_cons_of_neg, scanSkipPad]
        exact ih s

/-- **E2（masked mean 只依赖有效内容）**：两组 valid 相同、有效位置状态相同，
则池化结果相同。全 pad 时两边都走零分支。 -/
theorem maskedMean_content_invariant {n : ℕ} {V : Type*} [AddCommGroup V] [Module ℝ V]
    (x y : Fin n → V) (vx vy : Fin n → Bool)
    (hv : ∀ k, vx k = vy k) (hxy : ∀ k, vx k → x k = y k) :
    maskedMean x vx = maskedMean y vy := by
  let sx := Finset.univ.filter (fun k => vx k)
  let sy := Finset.univ.filter (fun k => vy k)
  have hfilter : sx = sy := by
    ext k
    simp [sx, sy, hv k]
  have hsum : ∑ k ∈ sx, x k = ∑ k ∈ sy, y k := by
    rw [hfilter]
    apply Finset.sum_congr rfl
    intro k hk
    have hk' : vx k := by rw [hv k]; exact (Finset.mem_filter.mp hk |>.2)
    exact hxy k hk'
  dsimp only [maskedMean]
  change (if sx.card = 0 then 0 else (sx.card : ℝ)⁻¹ • ∑ k ∈ sx, x k)
    = (if sy.card = 0 then 0 else (sy.card : ℝ)⁻¹ • ∑ k ∈ sy, y k)
  rw [hfilter]
  congr 1
  rw [← hsum]
  rw [hfilter]

/-- 注意力池化的抽象：只要注意力权重只由共同的有效集合和有效内容决定，
其输出就满足同样的不变性。具体 softmax/SDPA 实现需另行满足该契约。 -/
structure ContentSafePool (n : ℕ) (V : Type*) where
  pool : (Fin n → V) → (Fin n → Bool) → V
  safe : ∀ x y vx vy, (∀ k, vx k = vy k) → (∀ k, vx k → x k = y k) →
    pool x vx = pool y vy

/-! ## 5. 左右 pad 的直接实例 -/

/-- 原始 token 经 canonical 收集、嵌入和内容位置变换后的序列。
`positionEncode j` 可以表示加性内容位置，或 RoPE 在 Q/K 上的等价预处理；
若 RoPE 在注意力内部作用，则由 ContentSafeOp 的 q 坐标前提承担。 -/
noncomputable def canonicalEmbed {L : ℕ} {n : ℕ} {V : Type*}
    (x : ContentSlots L α) (embed : α → V) (positionEncode : ℕ → V → V)
    (h : contentCount x = n) (j : Fin n) : V :=
  positionEncode j.val (embed (contentAt x (Fin.cast h.symm j)))

/-- **E3（左右 pad 经 canonical 收集后完全相同）**：这是 Q3 的嵌入与内容位置版本。 -/
theorem left_right_canonicalEmbed_eq {n p : ℕ} {V : Type*}
    (c : Fin n → α) (embed : α → V) (positionEncode : ℕ → V → V) (j : Fin n) :
    canonicalEmbed (rightPadded c (p := p)) embed positionEncode (rightPadded_contentCount c) j
      = canonicalEmbed (leftPadded c (p := p)) embed positionEncode
        (leftPadded_contentCount c) j := by
  unfold canonicalEmbed
  rw [left_right_padded_contentAt_eq]

/-- **E4（条件性 Encoder Z 不变性）**：对相同内容 `c`，左右 pad 经 canonical
嵌入后送入同一串内容安全层；任一有效内容槽 `j` 的输出相同。

前提不是“现有 SDPA/SSM 已安全”，而是显式的 `ops` 安全契约、内容位置编码和
canonical 布局。若使用原始物理布局，则还需证明 q/RoPE、key mask 与 SSM 边界
实现共同满足这些前提。 -/
theorem left_right_encoder_z_eq {n p : ℕ} {V : Type*}
    (c : Fin n → α) (embed : α → V) (positionEncode : ℕ → V → V)
    (ops : List (ContentSafeOp n V)) (j : Fin n) :
    ops.foldl (fun z op k => op.run z (fun _ => true) k)
        (canonicalEmbed (rightPadded c (p := p)) embed positionEncode
          (rightPadded_contentCount c)) j
      = ops.foldl (fun z op k => op.run z (fun _ => true) k)
        (canonicalEmbed (leftPadded c (p := p)) embed positionEncode
          (leftPadded_contentCount c)) j := by
  apply fold_contentSafe ops _ _ (fun _ => true) (fun _ => true) j rfl
  · intro k; rfl
  · intro k _
    exact left_right_canonicalEmbed_eq c embed positionEncode k

/-- **E5（Encoder Z + 池化读出）**：在 E4 的同一前提下，再接内容安全池化，
则左右 pad 的 pooled 表示相同。全 pad 没有 `j`，需由池化的零计数分支单独定义；
本定理只处理 `n>0` 的共同内容序列。 -/
theorem left_right_pooled_eq {n p : ℕ} {V : Type*}
    (c : Fin n → α) (embed : α → V) (positionEncode : ℕ → V → V)
    (ops : List (ContentSafeOp n V)) (pool : ContentSafePool n V) :
    pool.pool
        (fun k => ops.foldl (fun z op k => op.run z (fun _ => true) k)
          (canonicalEmbed (rightPadded c (p := p)) embed positionEncode
            (rightPadded_contentCount c)) k)
        (fun _ => true)
      = pool.pool
        (fun k => ops.foldl (fun z op k => op.run z (fun _ => true) k)
          (canonicalEmbed (leftPadded c (p := p)) embed positionEncode
            (leftPadded_contentCount c)) k)
        (fun _ => true) := by
  apply pool.safe
  · intro k; rfl
  · intro k _
    exact left_right_encoder_z_eq c embed positionEncode ops k

/-! ## 6. M1：masked attention 权重、空有效集合与变长 cross-attention -/

/-- 有效 key 的 softmax 分母；空集合为 0。 -/
noncomputable def attnDenom {n : ℕ} (valid : Fin n → Bool) (score : Fin n → ℝ) : ℝ :=
  ∑ k ∈ Finset.univ.filter (fun k => valid k), Real.exp (score k)

/-- 显式零分支的 masked attention 权重。`score` 已包含 \(q\cdot k/\sqrt d\)。 -/
noncomputable def maskedAttnWeight {n : ℕ} (valid : Fin n → Bool)
    (score : Fin n → ℝ) (k : Fin n) : ℝ :=
  if attnDenom valid score = 0 then 0
  else if valid k then Real.exp (score k) / attnDenom valid score else 0

/-- **A1（pad key 权重为 0）**：无效 key 不获得注意力权重。 -/
theorem maskedAttention_weights_masked_keys {n : ℕ} (valid : Fin n → Bool)
    (score : Fin n → ℝ) (k : Fin n) (hk : ¬ valid k) :
    maskedAttnWeight valid score k = 0 := by
  unfold maskedAttnWeight
  by_cases hz : attnDenom valid score = 0
  · simp [hz]
  · simp [hz, hk]

/-- **A2（有效 key 权重和为 1）**：只要至少一个有效 key，softmax 分母为正，
所有位置权重之和为 1。空集合由 A3 单独处理。 -/
theorem maskedAttention_weights_sum_one {n : ℕ} (valid : Fin n → Bool)
    (score : Fin n → ℝ) (hne : ∃ k, valid k) :
    ∑ k : Fin n, maskedAttnWeight valid score k = 1 := by
  have hpos : 0 < attnDenom valid score := by
    rcases hne with ⟨k, hk⟩
    have hmem : k ∈ Finset.univ.filter (fun k => valid k) := by simp [hk]
    exact Finset.sum_pos (fun i hi => Real.exp_pos _) ⟨k, hmem⟩
  have hne0 : attnDenom valid score ≠ 0 := ne_of_gt hpos
  unfold maskedAttnWeight
  simp only [if_neg hne0]
  have hsum : ∑ k : Fin n, (if valid k then Real.exp (score k) / attnDenom valid score else 0)
      = (∑ k ∈ Finset.univ.filter (fun k => valid k), Real.exp (score k))
        / attnDenom valid score := by
    rw [Finset.sum_ite]
    simp only [Finset.sum_const_zero, add_zero, Finset.filter_filter]
    rw [Finset.sum_div]
  rw [hsum]
  exact div_self hne0

/-- **A3（空有效集合归一化为零）**：分母为 0 时，所有注意力权重显式为 0；
不执行 `0/0` 的 softmax，也不伪造均值。 -/
theorem emptyValid_normalizer_zero {n : ℕ} (score : Fin n → ℝ) :
    attnDenom (fun _ => false) score = 0 ∧
      ∀ k, maskedAttnWeight (fun _ => false) score k = 0 := by
  constructor
  · simp [attnDenom]
  · intro k
    simp [maskedAttnWeight]

/-- 一般 query/source 长度不同的 cross-attention 输出（标量 value 足以表达
逐维计算；向量版本对每个坐标分别应用同一定理）。 -/
noncomputable def maskedCrossAttention {nq ns : ℕ}
    (score : Fin nq → Fin ns → ℝ) (value : Fin ns → ℝ)
    (sourceValid : Fin ns → Bool) (j : Fin nq) : ℝ :=
  ∑ k : Fin ns, maskedAttnWeight sourceValid (score j) k * value k

/-- **A4（变长 cross-attention 内容安全）**：\(n_q\neq n_s\) 不影响证明。
对有效 query `j`，只要 query 状态在该位置相同、source valid 相同、有效 source
的 score/value 相同，输出就相同；无效 query/source 的内容不进入结果。 -/
theorem maskedCrossAttention_content_safe {nq ns : ℕ}
    (scoreX scoreY : Fin nq → Fin ns → ℝ) (valueX valueY : Fin ns → ℝ)
    (vx vy : Fin ns → Bool) (j : Fin nq)
    (hv : ∀ k, vx k = vy k)
    (hscore : ∀ k, vx k → scoreX j k = scoreY j k)
    (hvalue : ∀ k, vx k → valueX k = valueY k) :
    maskedCrossAttention scoreX valueX vx j
      = maskedCrossAttention scoreY valueY vy j := by
  have hden : attnDenom vx (scoreX j) = attnDenom vy (scoreY j) := by
    unfold attnDenom
    have hs : Finset.univ.filter (fun k => vx k)
        = Finset.univ.filter (fun k => vy k) := by ext k; simp [hv k]
    rw [hs]
    apply Finset.sum_congr rfl
    intro k hk
    have hky : vy k := (Finset.mem_filter.mp hk).2
    have hk' : vx k := by rw [hv k]; exact hky
    rw [hscore k hk']
  unfold maskedCrossAttention maskedAttnWeight
  rw [hden]
  apply Finset.sum_congr rfl
  intro k _
  by_cases hk : vx k
  · have hky : vy k := by rw [← hv k]; exact hk
    simp only [hk, hky, if_false, if_true]
    rw [hscore k hk, hvalue k hk]
  · have hky : ¬ vy k := by rw [← hv k]; exact hk
    simp [hk, hky]

/-- **A6（空 source 的 query 输出为零）**：没有有效 source key 时，显式零权重
约定使每个 query 的加权和为零。真实实现还必须把残差/MLP 后的 query 状态乘
`has_source`，否则仅让 attention 分支为零并不保证整个 reader 输出为零。 -/
theorem maskedCrossAttention_empty_source_zero {nq ns : ℕ}
    (score : Fin nq → Fin ns → ℝ) (value : Fin ns → ℝ) (j : Fin nq) :
    maskedCrossAttention score value (fun _ => false) j = 0 := by
  unfold maskedCrossAttention
  apply Finset.sum_eq_zero
  intro k _
  rw [maskedAttnWeight]
  simp [attnDenom]

/-- **A5（全 pad mean 为零）**：与 A3 对齐，pool 的零计数分支不产生伪读出。 -/
theorem maskedMean_all_invalid_zero {n : ℕ} {V : Type*} [AddCommGroup V] [Module ℝ V]
    (x : Fin n → V) : maskedMean x (fun _ => false) = 0 := by
  simp [maskedMean]

/-! ## 7. M1S：SSM pad 显式保持状态；仅把输入置零并不足够 -/

/-- 一个标量仿射 SSM 步：\(s'=a s+b x\)。 -/
def ssmStep (a b x s : ℝ) : ℝ := a * s + b * x

/-- **S1（pad 门控的状态保持）**：在 pad 位令 `a=1,b=0`，则无论 pad 输入
和旧状态是什么，状态都保持不变。这是实现必须满足的旁路契约。 -/
theorem ssmPadSkip_preserves_state (x s : ℝ) :
    ssmStep 1 0 x s = s := by
  simp [ssmStep]

/-- **S2（零输入 + 收缩系数仍改变状态）**：取 `a=1/2`、`b=0`、`x=0`、
旧状态 `s=1`，更新后为 `1/2 ≠ 1`。因此“把 pad 输入置零”本身不能保证
pad 不传播历史状态；该反例也适用于任何 `a≠1` 的常见收缩递推。 -/
theorem ssmZeroInput_not_preserves_state :
    ssmStep (1 / 2) 0 0 1 ≠ (1 : ℝ) := by
  norm_num [ssmStep]

/-! ## 8. M7：左右 pad 的内容序号 q=j（与 checkpoint 无关） -/

/-- **Q2R-q**：右 pad 的第 j 个有效内容满足 `contentQ = j`。 -/
theorem rightPadded_contentQ_eq {n p : ℕ} (c : Fin n → α) (j : Fin n) :
    contentQ (rightPadded c (p := p))
      (contentIndex (rightPadded c (p := p))
        (Fin.cast (rightPadded_contentCount c).symm j)) = j.val := by
  apply contentQ_contentIndex

/-- **Q2L-q**：左 pad 的第 j 个有效内容也满足 `contentQ = j`，
尽管其物理下标为 `p+j`。因此同一内容的位置编码与 pad 数无关。 -/
theorem leftPadded_contentQ_eq {n p : ℕ} (c : Fin n → α) (j : Fin n) :
    contentQ (leftPadded c (p := p))
      (contentIndex (leftPadded c (p := p))
        (Fin.cast (leftPadded_contentCount c).symm j)) = j.val := by
  apply contentQ_contentIndex

/-! C57: removing the native tower key mask admits pad values. The scalar
witness uses equal positive logits and one content/one pad key; it does not
model learned Q/K/V, the downstream masked backbone, or training benefit. -/

/-- Two-key unmasked attention output: content value 1 and pad value 100
with equal weights 1/2. -/
noncomputable def unmaskedPadWitness : ℝ := (1 + 100) / 2

/-- Masking the pad key leaves only the content value. -/
def maskedPadWitness : ℝ := 1

theorem unmasked_pad_attention_changes_content_output :
    unmaskedPadWitness ≠ maskedPadWitness := by
  norm_num [unmaskedPadWitness, maskedPadWitness]

theorem unmasked_pad_witness_eq : unmaskedPadWitness = 101 / 2 := by
  norm_num [unmaskedPadWitness]

end EncoderPaddingInvariance
