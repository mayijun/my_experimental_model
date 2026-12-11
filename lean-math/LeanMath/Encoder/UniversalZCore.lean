import Mathlib

/-!
# 任意模态的统一 Z-Core：集合读取、记忆隔离与扩展边界

对应 `math/dev.md` §2.15。模态、类型和版本都只是控制索引；Z 是连续实向量。
本文件证明有限源集合上的加权读取、无效/未来/错版记忆隔离、置换不变性、
值路径梯度条件、非单射边界、O(K) 模块增量和严格冻结的参数恒等式。

不证明注意力 q/k 或编码器 Jacobian 非零、优化收敛、跨模态语义正确、检索
top-1 提升、反塌缩、真实 SDPA/PyTorch 行为、DDP、checkpoint 或 GPU 性能。
-/

namespace UniversalZCore

open Finset BigOperators

/-! ## 1. 有限可见集合上的通用读取 -/

variable {ι : Type*} [Fintype ι]

/-- 每个 source 由模态/记忆控制元数据与一个共同 Z 值组成。 -/
structure Source (μ κ Z : Type*) where
  modality : μ
  control : κ
  value : Z

/-- 注意力的未归一化权重；无效 source 的原始权重精确为 0。 -/
noncomputable def rawWeight (score : ι → ℝ) (valid : ι → Bool) (i : ι) : ℝ :=
  if valid i then Real.exp (score i) else 0

/-- 全零分母时 Lean 的实数除法给出 0；这里因此无需额外的运行时分支。
实现仍须显式处理全空行的 SDPA NaN，并在整个读取块后清零。 -/
noncomputable def weight (score : ι → ℝ) (valid : ι → Bool) (i : ι) : ℝ :=
  rawWeight score valid i / ∑ j, rawWeight score valid j

noncomputable def readMessage (score : ι → ℝ) (valid : ι → Bool)
    (value : ι → ℝ) : ℝ :=
  ∑ i, weight score valid i * value i

@[simp] theorem rawWeight_invalid (score : ι → ℝ) (valid : ι → Bool)
    {i : ι} (h : valid i = false) : rawWeight score valid i = 0 := by
  simp [rawWeight, h]

theorem rawWeight_valid_pos (score : ι → ℝ) (valid : ι → Bool)
    {i : ι} (h : valid i = true) : 0 < rawWeight score valid i := by
  simp [rawWeight, h, Real.exp_pos]

theorem rawWeight_nonneg (score : ι → ℝ) (valid : ι → Bool) (i : ι) :
    0 ≤ rawWeight score valid i := by
  unfold rawWeight
  by_cases h : valid i <;> simp [h, Real.exp_nonneg]

theorem denominator_nonneg (score : ι → ℝ) (valid : ι → Bool) :
    0 ≤ ∑ j, rawWeight score valid j :=
  Finset.sum_nonneg fun j _ => rawWeight_nonneg score valid j

theorem denominator_pos_of_exists_valid (score : ι → ℝ) (valid : ι → Bool)
    (h : ∃ i, valid i = true) : 0 < ∑ j, rawWeight score valid j := by
  rcases h with ⟨i, hi⟩
  exact Finset.sum_pos' (fun j _ => rawWeight_nonneg score valid j)
    ⟨i, Finset.mem_univ i, rawWeight_valid_pos score valid hi⟩

theorem weight_nonneg (score : ι → ℝ) (valid : ι → Bool) (i : ι) :
    0 ≤ weight score valid i := by
  unfold weight
  exact div_nonneg (rawWeight_nonneg score valid i) (denominator_nonneg score valid)

theorem weight_invalid (score : ι → ℝ) (valid : ι → Bool)
    {i : ι} (h : valid i = false) : weight score valid i = 0 := by
  simp [weight, h]

/-- 至少一个有效 source 时，权重和为 1。 -/
theorem weight_sum_one (score : ι → ℝ) (valid : ι → Bool)
    (h : ∃ i, valid i = true) : ∑ i, weight score valid i = 1 := by
  unfold weight
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt (denominator_pos_of_exists_valid score valid h))

/-- 全无效时所有分母为零，所有权重和读取均为零。 -/
theorem all_invalid_weight_zero (score : ι → ℝ) (valid : ι → Bool)
    (h : ∀ i, valid i = false) : ∀ i, weight score valid i = 0 := by
  intro i
  exact weight_invalid score valid (h i)

theorem empty_read_zero (score : ι → ℝ) (valid : ι → Bool)
    (value : ι → ℝ) (h : ∀ i, valid i = false) :
    readMessage score valid value = 0 := by
  unfold readMessage
  apply Finset.sum_eq_zero
  intro i _
  rw [all_invalid_weight_zero score valid h i, zero_mul]

/-- 改变无效位置的内容不改变读取；有效位置的 Z 值保持相同即可。
分数、有效性、模态与版本控制必须相同；若检索分数读取被排除内容，
该前提即被破坏。 -/
theorem invalid_content_irrelevant (score : ι → ℝ) (valid : ι → Bool)
    (value₁ value₂ : ι → ℝ)
    (h : ∀ i, valid i = true → value₁ i = value₂ i) :
    readMessage score valid value₁ = readMessage score valid value₂ := by
  unfold readMessage
  apply Finset.sum_congr rfl
  intro i _
  by_cases hi : valid i = true
  · rw [h i hi]
  · have hi' : valid i = false := by cases hv : valid i <;> simp_all
    rw [weight_invalid score valid hi', zero_mul, zero_mul]

/-- 所有有效值相同，则非空集合上的读取等于该共同值。 -/
theorem readMessage_constant_value (score : ι → ℝ) (valid : ι → Bool)
    (v : ℝ) (hvalid : ∃ i, valid i = true)
    (hvalue : ∀ i, valid i = true → value i = v) :
    readMessage score valid value = v := by
  unfold readMessage
  calc
    ∑ i, weight score valid i * value i
        = ∑ i, weight score valid i * v := by
          apply Finset.sum_congr rfl
          intro i _
          by_cases hi : valid i = true
          · rw [hvalue i hi]
          · have hi' : valid i = false := by cases hv : valid i <;> simp_all
            rw [weight_invalid score valid hi', zero_mul, zero_mul]
    _ = (∑ i, weight score valid i) * v := by rw [Finset.sum_mul]
    _ = v := by rw [weight_sum_one score valid hvalid, one_mul]

/-! ## 2. 版本、命名空间、时间与未来记忆隔离 -/

/-- 一个最小记忆控制键；具体实现可增加 modality、episode、坐标系等字段。 -/
structure MemoryKey (ν τ : Type*) where
  namespaceId : ν
  version : ν
  time : τ
  deriving DecidableEq

structure MemoryPolicy (ν τ : Type*) where
  namespaceId : ν
  version : ν
  now : τ
  notFuture : τ → τ → Bool

/- 这里的 `notFuture now t` 是实现提供的时间比较；不要求 `τ` 本身有序。 -/
def memoryAdmit [DecidableEq ν] (p : MemoryPolicy ν τ) (k : MemoryKey ν τ) : Bool :=
  (k.namespaceId == p.namespaceId) && (k.version == p.version) && p.notFuture p.now k.time

theorem memoryAdmit_false_namespace [DecidableEq ν] (p : MemoryPolicy ν τ)
    (k : MemoryKey ν τ) (h : k.namespaceId ≠ p.namespaceId) :
    memoryAdmit p k = false := by
  simp [memoryAdmit, h]

theorem memoryAdmit_false_version [DecidableEq ν] (p : MemoryPolicy ν τ)
    (k : MemoryKey ν τ) (h : k.version ≠ p.version) :
    memoryAdmit p k = false := by
  simp [memoryAdmit, h]

theorem memoryAdmit_false_future [DecidableEq ν] (p : MemoryPolicy ν τ)
    (k : MemoryKey ν τ) (h : p.notFuture p.now k.time = false) :
    memoryAdmit p k = false := by
  simp [memoryAdmit, h]

/-- 只有一个有效 source 时，读取严格等于该 source 的值（无输出投影时）。
因此该值方向一般有非零系数；经过 V/O/LayerNorm 后是否仍有非零梯度需另证。 -/
theorem single_valid_read (score : ι → ℝ) (valid : ι → Bool)
    (value : ι → ℝ) (i : ι) (hi : valid i = true)
    (hother : ∀ j ≠ i, valid j = false) :
    readMessage score valid value = value i := by
  have hden : ∑ j, rawWeight score valid j = rawWeight score valid i := by
    apply Finset.sum_eq_single i
    · intro j _ hji
      exact rawWeight_invalid score valid (hother j hji)
    · intro hi'
      exact False.elim (hi' (Finset.mem_univ i))
  have hpos : rawWeight score valid i ≠ 0 :=
    ne_of_gt (rawWeight_valid_pos score valid hi)
  have hwi : weight score valid i = 1 := by
    unfold weight
    rw [hden, div_self hpos]
  unfold readMessage
  rw [Finset.sum_eq_single i]
  · rw [hwi, one_mul]
  · intro j _ hji
    rw [weight_invalid score valid (hother j hji), zero_mul]
  · intro hi'
    exact False.elim (hi' (Finset.mem_univ i))

/-- 新增源的指数质量为 E 时，旧源权重乘以 Zs/(Zs+E)。
这里 e 是某个旧源的正指数质量，Zs 是全部旧源的指数质量和。 -/
theorem new_source_weight_scale (e Zs E : ℝ) (hZs : 0 < Zs) (hE : 0 ≤ E) :
    e / (Zs + E) = (Zs / (Zs + E)) * (e / Zs) := by
  have hden : Zs + E ≠ 0 := by linarith
  field_simp [hden, ne_of_gt hZs]

theorem new_source_total_scale_lt_one (Zs E : ℝ) (hZs : 0 < Zs) (hE : 0 < E) :
    Zs / (Zs + E) < 1 := by
  have hden : 0 < Zs + E := by linarith
  rw [div_lt_one hden]
  linarith

/-! ## 3. 置换不变性与非单射边界 -/

/-- 对 source 及其分数/值同时置换后，集合读取不变。 -/
theorem readMessage_perm (score : ι → ℝ) (valid : ι → Bool)
    (value : ι → ℝ) (σ : Equiv.Perm ι) :
    readMessage (score ∘ σ) (valid ∘ σ) (value ∘ σ) =
      readMessage score valid value := by
  have hden : (∑ i, rawWeight (score ∘ σ) (valid ∘ σ) i) =
      ∑ i, rawWeight score valid i := by
    exact Fintype.sum_equiv σ _ _ (fun i => by
      simp only [Function.comp_apply, rawWeight])
  unfold readMessage
  calc
    ∑ i, weight (score ∘ σ) (valid ∘ σ) i * value (σ i)
        = ∑ i, weight score valid (σ i) * value (σ i) := by
          apply Finset.sum_congr rfl
          intro i _
          have hraw : rawWeight (score ∘ σ) (valid ∘ σ) i =
              rawWeight score valid (σ i) := rfl
          unfold weight
          rw [hraw, hden]
    _ = ∑ j, weight score valid j * value j := by
          exact Fintype.sum_equiv σ
            (fun i => weight score valid (σ i) * value (σ i))
            (fun j => weight score valid j * value j) (fun _ => rfl)

/-- 两个不同的二维 source，在等权读取下具有相同消息。 -/
def pairValue₁ : Fin 2 → ℝ := ![1, -1]
def pairValue₂ : Fin 2 → ℝ := ![-1, 1]

theorem pairValue_ne : pairValue₁ ≠ pairValue₂ := by
  intro h
  have h0 := congrFun h 0
  norm_num [pairValue₁, pairValue₂] at h0

theorem pair_collision :
    readMessage (fun _ => 0) (fun _ => true) pairValue₁ = 0 ∧
    readMessage (fun _ => 0) (fun _ => true) pairValue₂ = 0 := by
  constructor <;> norm_num [readMessage, weight, rawWeight, pairValue₁, pairValue₂,
    Fin.sum_univ_two]

/-- 同一 Z=0 对应两个不同目标 0/1；任何确定性 decoder 都不能同时正确。 -/
theorem discarded_hidden_target_unrecoverable (D : ℝ → ℝ) :
    ¬ (D 0 = 0 ∧ D 0 = 1) := by
  intro h
  linarith

/-! ## 4. 可学习值路径：非零导数与空源零梯度 -/

/-- 单 source、有效系数 c 下的平方损失。c 可解释为注意力、V 投影和输出
投影的乘积；真实网络中它们不是一个独立标量。 -/
def valueSqLoss (c v y : ℝ) : ℝ := (c * v - y) ^ 2

theorem valueSqLoss_hasDerivAt (c v y : ℝ) :
    HasDerivAt (fun t : ℝ => valueSqLoss c (v + t) y)
      (2 * c * (c * v - y)) 0 := by
  have hv : HasDerivAt (fun t : ℝ => v + t) 1 0 := by
    have hcomp : (fun t : ℝ => v + t) = (fun t => t + v) := by
      funext t; ring
    rw [hcomp]
    simpa using (hasDerivAt_id (0 : ℝ)).add_const v
  have hlin : HasDerivAt (fun t : ℝ => c * (v + t) - y) (c * 1) 0 :=
    (hv.const_mul c).sub_const y
  have h : HasDerivAt (fun t : ℝ => c * (v + t) - y) c 0 := by
    simpa only [mul_one] using hlin
  have hp := h.pow 2
  convert hp using 1
  · funext t
    simp [valueSqLoss]
  · simp
    ring

theorem value_deriv_nonzero (c v y : ℝ) (hc : c ≠ 0) (hres : c * v ≠ y) :
    deriv (fun t : ℝ => valueSqLoss c (v + t) y) 0 ≠ 0 := by
  rw [(valueSqLoss_hasDerivAt c v y).deriv]
  exact mul_ne_zero (mul_ne_zero (by norm_num) hc) (sub_ne_zero.mpr hres)

/-- 全空 source 时，无论值如何变化，读取恒为零；因此该标量值方向的损失
导数为零。q/k 路径在真实实现中也可能被安全全空分支屏蔽，但需另行形式化。 -/
theorem empty_source_value_deriv_zero (score : ι → ℝ) (valid : ι → Bool)
    (value : ι → ℝ) (h : ∀ i, valid i = false) :
    HasDerivAt (fun _ : ℝ => readMessage score valid value) 0 0 := by
  have hconst : (fun _ : ℝ => readMessage score valid value) = fun _ => (0 : ℝ) := by
    funext t
    exact empty_read_zero score valid value h
  rw [hconst]
  exact hasDerivAt_const 0 0

/-! ## 5. O(K) 模块增量与冻结范围 -/

/-- 有向两两 reader 数；K=0/1 时自然为 0。 -/
def pairwiseReaders (K : ℕ) : ℕ := K * (K - 1)

/-- 共享集合 reader 只有一个；新模态另需自己的 encoder/adapter/decoder。 -/
def sharedReaders (_K : ℕ) : ℕ := 1

theorem pairwiseReaders_succ (K : ℕ) :
    pairwiseReaders (K + 1) = pairwiseReaders K + 2 * K := by
  unfold pairwiseReaders
  cases K with
  | zero => simp
  | succ k => simp [Nat.mul_succ, Nat.add_assoc]; ring

theorem adding_modality_adds_one_shared_reader :
    sharedReaders (K + 1) = sharedReaders K := rfl

/-- 参数更新掩码：inactive 时即使给出候选增量也严格不变。
它不证明 AdamW/weight decay/DDP 会跳过该参数；实现必须令 grad=None 并
把优化器、EMA 与 PAC 分组置于同一冻结范围。 -/
def gatedUpdate (θ u : ℝ) (active : Bool) : ℝ :=
  θ + if active then u else 0

theorem gatedUpdate_inactive (θ u : ℝ) {active : Bool} (h : active = false) :
    gatedUpdate θ u active = θ := by
  simp [gatedUpdate, h]

/-- 新模态更新集合与旧参数集合不相交时，所有旧参数保持不变。 -/
theorem old_parameters_frozen {μ : Type*} (old updated : Finset μ)
    (θ u : μ → ℝ) (active : μ → Bool)
    (hscope : ∀ m, active m = true → m ∈ updated)
    (hdisjoint : Disjoint old updated) :
    ∀ m ∈ old, gatedUpdate (θ m) (u m) (active m) = θ m := by
  intro m hm
  apply gatedUpdate_inactive
  by_cases ha : active m = true
  · exact False.elim ((Finset.disjoint_left.mp hdisjoint) hm (hscope m ha))
  · cases h : active m <;> simp_all

def oldRoute {Z W C : Type*} (core : Z → W) (reader : W → C → Z)
    (source : Z) (control : C) : Z :=
  reader (core source) control

/-- 旧 query 的完整输出由旧参数和它实际可见的 source 决定。
“不读取新 source”对应这里的 `hsource`，与参数冻结并列必要。 -/
theorem old_route_unchanged_if_frozen_and_isolated
    {Z W C : Type*} (oldCore newCore : Z → W)
    (oldReader newReader : W → C → Z) (oldSources newSources : Z)
    (oldControl newControl : C) (hcore : oldCore = newCore)
    (hreader : oldReader = newReader) (hsource : oldSources = newSources)
    (hcontrol : oldControl = newControl) :
    oldRoute oldCore oldReader oldSources oldControl =
      oldRoute newCore newReader newSources newControl := by
  subst newCore newReader newSources newControl
  rfl

/-- 仅冻结旧参数，而允许旧 query 读取不同的新 source，输出一般仍会改变。
这里用恒等读取与数值 source 给出简单反例。 -/
theorem frozen_parameters_do_not_imply_route_invariant :
    (fun sources : ℝ => sources + 1) 0 ≠ (fun sources : ℝ => sources + 1) 1 := by
  norm_num

/-! ## 6. 模态内归一化、零初始化门控与自适应槽位上限 -/

/-- 联合 softmax 中加入其他模态质量 E 后，旧源权重不大于只在旧模态内部
归一化的权重；这是“模态内归一化不被其他模态稀释”的定量对照。 -/
theorem joint_weight_le_within_modality_weight (e Zs E : ℝ)
    (he : 0 ≤ e) (hZs : 0 < Zs) (hE : 0 < E) :
    e / (Zs + E) ≤ e / Zs := by
  exact div_le_div_of_nonneg_left he hZs (by linarith)

/-- 多模态消息先在每个模态内归一化，再由非负、和为 1 的模态门控组合。
这里用标量值表示每个模态已经聚合后的消息。 -/
noncomputable def gatedModalityMessage {κ : Type*} [Fintype κ]
    (msg gate : κ → ℝ) : ℝ :=
  ∑ m, gate m * msg m

theorem gatedModalityMessage_abs_le {κ : Type*} [Fintype κ]
    (msg gate : κ → ℝ) (M : ℝ) (hM : 0 ≤ M)
    (hgate_nonneg : ∀ m, 0 ≤ gate m)
    (hgate_sum : ∑ m, gate m = 1) (hmsg : ∀ m, |msg m| ≤ M) :
    |gatedModalityMessage msg gate| ≤ M := by
  unfold gatedModalityMessage
  calc
    |∑ m, gate m * msg m| ≤ ∑ m, |gate m * msg m| :=
      Finset.abs_sum_le_sum_abs _ _
    _ = ∑ m, gate m * |msg m| := by
      apply Finset.sum_congr rfl
      intro m _
      rw [abs_mul, abs_of_nonneg (hgate_nonneg m)]
    _ ≤ ∑ m, gate m * M := by
      apply Finset.sum_le_sum
      intro m _
      exact mul_le_mul_of_nonneg_left (hmsg m) (hgate_nonneg m)
    _ = M := by rw [← Finset.sum_mul, hgate_sum, one_mul]

/-- 零初始化门控在 β=0 时关闭，但对 β 的导数为 γ，不会把标量门控本身冻死。
这是参数方向的局部导数；不证明完整 attention/encoder/decoder 获得非零梯度。 -/
noncomputable def tanhGate (γ β : ℝ) : ℝ := γ * Real.tanh β

theorem tanhGate_zero (γ : ℝ) : tanhGate γ 0 = 0 := by
  simp [tanhGate]

theorem tanhGate_hasDerivAt_zero (γ : ℝ) :
    HasDerivAt (tanhGate γ) γ 0 := by
  have hcosh : Real.cosh 0 = 1 := by norm_num [Real.cosh_eq]
  have htanh : HasDerivAt Real.tanh 1 0 := by
    have h := (Real.hasDerivAt_sinh 0).div (Real.hasDerivAt_cosh 0) (by norm_num)
    have htanh_eq : Real.tanh = Real.sinh / Real.cosh := by
      funext x
      exact Real.tanh_eq_sinh_div_cosh x
    rw [htanh_eq]
    convert h using 1 <;> norm_num [hcosh]
  have hg := htanh.const_mul γ
  change HasDerivAt (fun y => γ * Real.tanh y) γ 0
  simpa [mul_one] using hg

theorem tanhGate_deriv_zero (γ : ℝ) : deriv (tanhGate γ) 0 = γ :=
  (tanhGate_hasDerivAt_zero γ).deriv

/-- 零门控时，即使新 Adapter 的输出 a 非零，旧残差 f 也严格不变。 -/
theorem zero_gate_residual_eq (f a γ : ℝ) :
    f + tanhGate γ 0 * a = f := by
  rw [tanhGate_zero, zero_mul, add_zero]

/-- 固定旧输出 f 和新 Adapter 输出 a，门控参数在 0 处的导数为 γ*a。
a≠0 且 γ≠0 时非零；若最后一层也零初始化使 a=0，该方向同样没有梯度。 -/
theorem zero_gate_residual_hasDerivAt (f a γ : ℝ) :
    HasDerivAt (fun β => f + tanhGate γ β * a) (γ * a) 0 := by
  have h := (tanhGate_hasDerivAt_zero γ).mul_const a
  simpa [mul_assoc] using h.add_const f

theorem zero_gate_residual_deriv_nonzero (f a γ : ℝ)
    (ha : a ≠ 0) (hγ : γ ≠ 0) :
    deriv (fun β => f + tanhGate γ β * a) 0 ≠ 0 := by
  rw [(zero_gate_residual_hasDerivAt f a γ).deriv]
  exact mul_ne_zero hγ ha

/-- 每个 query 对固定上限 Mmax 个槽位做 softmax，输出是槽位值的凸组合。
这是固定学习型 query 投影和槽位读取共用的代数。 -/
theorem slot_message_convex {Mmax : ℕ} (score : Fin Mmax → ℝ)
    (valid : Fin Mmax → Bool) (h : ∃ j, valid j = true) :
    (∑ j, weight (ι := Fin Mmax) score valid j = 1) ∧
    (∀ j, 0 ≤ weight (ι := Fin Mmax) score valid j) :=
  ⟨weight_sum_one (ι := Fin Mmax) score valid h,
    weight_nonneg (ι := Fin Mmax) score valid⟩

/-- 自适应槽位的硬上限：激活槽位数不超过 Mmax。具体 top-k/阈值/合并算法
尚未形式化；该定理只描述任何合法 slot_valid 的基数约束。 -/
theorem active_slot_count_le_cap {Mmax : ℕ} (slot_valid : Fin Mmax → Bool) :
    (Finset.univ.filter fun j => slot_valid j = true).card ≤ Mmax := by
  have h := Finset.card_le_univ (s := (Finset.univ : Finset (Fin Mmax)).filter
    fun j => slot_valid j = true)
  simpa [Fintype.card_fin] using h

end UniversalZCore
