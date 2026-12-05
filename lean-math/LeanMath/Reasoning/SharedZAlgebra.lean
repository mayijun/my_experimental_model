import Mathlib

/-!
# Architecture 第一阶段 M3–M6：共享 Z 的代数与分析边界

对应 `math/dev.md` §2.2.16。本文件不涉及 checkpoint、参数注册顺序、优化器状态、
数据顺序或训练收益。

* M3：共享预测器的加权梯度相加；参数平均一般不等于函数平均。
* M4：目标位置被统一替换为 mask 后，仅改变这些位置的原标签不会改变模型输入，
  因而确定性编码器/解码器的条件输出也不变。
* M5：有限加权平方风险的条件均值分解；Lipschitz 解码器的端点误差界。
* M6：非恒等 Z 变换可能落在解码器核内。

这些结论不证明语义对齐、模型收敛、Flow 端点可解码性或生成质量。
-/

namespace SharedZAlgebra

/-! ## M3：共享预测器 -/

section Gradient

variable {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F] [CompleteSpace F]

/-- **M3-G**：同一个参数 θ 同时进入两个模态风险时，加权总风险的梯度为
`αI • gI + αT • gT`。这里只使用 Fréchet 导数的线性法则。 -/
theorem sharedPredictor_gradient_sum (αI αT : ℝ)
    {fI fT : F → ℝ} {gI gT x : F}
    (hI : HasGradientAt fI gI x) (hT : HasGradientAt fT gT x) :
    HasGradientAt (fun θ => αI * fI θ + αT * fT θ)
      (αI • gI + αT • gT) x := by
  rw [hasGradientAt_iff_hasFDerivAt] at hI hT ⊢
  change HasFDerivAt (αI • fI + αT • fT)
    (InnerProductSpace.toDual ℝ F (αI • gI + αT • gT)) x
  rw [map_add, map_smul, map_smul]
  exact hI.const_smul αI |>.add (hT.const_smul αT)

end Gradient

/-- 参数化函数 `f_a(x)=a²x`，仅用于说明参数平均与函数平均不同。 -/
def squareParam (a x : ℝ) : ℝ := a ^ 2 * x

/-- **M3-A**：`a=0` 与 `a=2` 的函数平均在 `x=1` 处为 2，
而平均参数 `a=1` 给出 1。故合并预测器时不能把参数平均称为函数等价。 -/
theorem parameter_average_not_function_average :
    (squareParam 0 1 + squareParam 2 1) / 2
      ≠ squareParam ((0 + 2) / 2) 1 := by
  norm_num [squareParam]

/-! ## M4：mask 后目标标签不进入模型输入 -/

/-- 按位置集合把 token 替换为统一 mask；集合外保留原输入。 -/
def applyMask {α : Type*} (raw : Fin n → α) (target : Fin n → Bool)
    (maskToken : α) : Fin n → α :=
  fun j => if target j then maskToken else raw j

/-- **M4-I**：若两个原始序列只允许在目标位置不同，而目标位置都被替换成同一个
mask，则送入编码器的序列完全相同。这里不要求目标位置之外的标签相同。 -/
theorem applyMask_independent_of_target_labels {α : Type*} {n : ℕ}
    (rawX rawY : Fin n → α) (target : Fin n → Bool) (maskToken : α)
    (h : ∀ j, ¬ target j → rawX j = rawY j) :
    applyMask rawX target maskToken = applyMask rawY target maskToken := by
  funext j
  by_cases hj : target j
  · simp [applyMask, hj]
  · simp [applyMask, hj, h j hj]

/-- **M4-E**：确定性编码器对相同 mask 输入产生相同 Z；随机性、dropout 或
不同 RNG 状态不在该定理范围内。 -/
theorem deterministic_encoder_independent_of_masked_labels {α β : Type*} {n : ℕ}
    (E : (Fin n → α) → β) (rawX rawY : Fin n → α)
    (target : Fin n → Bool) (maskToken : α)
    (h : ∀ j, ¬ target j → rawX j = rawY j) :
    E (applyMask rawX target maskToken) = E (applyMask rawY target maskToken) := by
  rw [applyMask_independent_of_target_labels rawX rawY target maskToken h]

/-- **M4-A（全有效位置 query）**：当目标集合包含全部位置时，`applyMask`
恒等于把每个位置写成同一个 mask token，因此与原始标签完全无关。
这只排除 query 中的干净标签回灌，不证明源表示被使用、配对可辨识或训练收敛。 -/
theorem applyMask_all_true_eq_const {α : Type*} {n : ℕ}
    (raw : Fin n → α) (maskToken : α) :
    applyMask raw (fun _ => true) maskToken = fun _ => maskToken := by
  funext j
  simp [applyMask]

/-- **M4-AE**：两个任意原始序列在“全位置 mask”后得到相同的确定性编码器输入。 -/
theorem allMask_encoder_independent_of_raw_labels {α β : Type*} {n : ℕ}
    (E : (Fin n → α) → β) (rawX rawY : Fin n → α) (maskToken : α) :
    E (applyMask rawX (fun _ => true) maskToken)
      = E (applyMask rawY (fun _ => true) maskToken) := by
  rw [applyMask_all_true_eq_const rawX maskToken,
      applyMask_all_true_eq_const rawY maskToken]

/-! ## M5：条件均值风险与解码端点误差 -/

section Risk

variable {ι : Type*} [Fintype ι]

/-- 给定一组权重和目标值，`m` 是该组的加权均值。 -/
noncomputable def weightedMean (w u : ι → ℝ) : ℝ :=
  ∑ i, w i * u i

/-- **M5-R**：在权重和为 1 的组内，预测 v 的平方风险等于均值预测风险加
`(v-m)²`。权重非负时，这同时说明 m 是该有限组的最优常数预测。
它是一般条件均值分解的有限版本，不涉及测度论条件期望。 -/
theorem squaredRisk_eq_meanRisk_add_sq (w u : ι → ℝ) (v : ℝ)
    (hw : ∑ i, w i = 1) :
    (∑ i, w i * (v - u i) ^ 2)
      = (∑ i, w i * (weightedMean w u - u i) ^ 2)
        + (v - weightedMean w u) ^ 2 := by
  unfold weightedMean
  -- 交叉项含 `∑ w_i (m-u_i) = m∑w_i - ∑w_i u_i = 0`。
  have hcross : ∑ i, w i * ((∑ j, w j * u j) - u i) = 0 := by
    simp_rw [mul_sub]
    rw [Finset.sum_sub_distrib]
    have h1 : ∑ i, w i * (∑ j, w j * u j) = ∑ j, w j * u j := by
      calc
        ∑ i, w i * (∑ j, w j * u j)
            = (∑ i, w i) * (∑ j, w j * u j) := by rw [Finset.sum_mul]
        _ = ∑ j, w j * u j := by rw [hw, one_mul]
    rw [h1]
    exact sub_self _
  -- 将平方展开并把总和拆成均值风险、预测偏差和交叉项。
  have hexpand : ∀ i, w i * (v - u i) ^ 2
      = w i * ((v - weightedMean w u) + (weightedMean w u - u i)) ^ 2 := by
    intro i
    congr 2
    ring
  calc
    ∑ i, w i * (v - u i) ^ 2
        = ∑ i, w i * ((v - weightedMean w u) ^ 2
            + 2 * (v - weightedMean w u) * (weightedMean w u - u i)
            + (weightedMean w u - u i) ^ 2) := by
          apply Finset.sum_congr rfl
          intro i _
          rw [hexpand i]
          ring
    _ = (∑ i, w i * (weightedMean w u - u i) ^ 2)
          + (v - weightedMean w u) ^ 2 := by
          simp_rw [mul_add]
          simp only [Finset.sum_add_distrib]
          have hv : ∑ i, w i * (v - weightedMean w u) ^ 2
              = (v - weightedMean w u) ^ 2 := by
            calc
              ∑ i, w i * (v - weightedMean w u) ^ 2
                  = (∑ i, w i) * (v - weightedMean w u) ^ 2 := by
                    rw [Finset.sum_mul]
              _ = (v - weightedMean w u) ^ 2 := by rw [hw, one_mul]
          have hc : ∑ i, w i * (2 * (v - weightedMean w u)
                * (weightedMean w u - u i)) = 0 := by
            have hfactor : ∀ i, w i * (2 * (v - weightedMean w u)
                * (weightedMean w u - u i))
                = (2 * (v - weightedMean w u))
                  * (w i * (weightedMean w u - u i)) := by
              intro i; ring
            simp_rw [hfactor]
            rw [← Finset.mul_sum]
            simp only [weightedMean]
            rw [hcross, mul_zero]
          rw [hv, hc]
          ring

end Risk

section Decoder

variable {F : Type*} [NormedAddCommGroup F]

/-- **M5-D**：若解码器是 `L`-Lipschitz，则 Flow 端点扰动造成的连续输出误差
不超过 `L‖ẑ₁-z₁‖`。离散 token 越过决策边界的风险不在此界内。 -/
theorem decoder_endpoint_error_bound (D : F → F) {L : NNReal}
    (hD : LipschitzWith L D) (zHat z : F) :
    ‖D zHat - D z‖ ≤ (L : ℝ) * ‖zHat - z‖ := by
  simpa [dist_eq_norm] using hD.dist_le_mul zHat z

end Decoder

/-! ## M6：非恒等变换可以不改变解码结果 -/

/-- 只读取第一个坐标的线性解码器。 -/
def readFirst (z : Fin 2 → ℝ) : ℝ := z 0

/-- **M6-N**：`(0,1) ≠ (0,0)`，但 `readFirst` 对二者输出相同。
因此非恒等 Z 变换不保证解码输出改变。 -/
theorem nonidentity_transform_can_be_decode_invisible :
    (![0, 1] : Fin 2 → ℝ) ≠ ![0, 0] ∧
      readFirst ![0, 1] = readFirst ![0, 0] := by
  constructor
  · intro h
    have h1 := congrFun h 1
    norm_num at h1
  · rfl

end SharedZAlgebra
