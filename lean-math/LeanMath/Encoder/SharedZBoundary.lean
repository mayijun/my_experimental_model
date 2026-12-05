import Mathlib

/-!
# W3/W3b 与去池化：共同 Z 接口的结构边界

对应 `math/active.md` §2.2.17。本文件只证明函数依赖、逐位置长度无关和固定系数
扫描的代数性质，不证明 P 单射、信息无损、跨模态语义对齐、共享参数正迁移、
训练收敛或 GPU 性能。

* `same_z_same_decoded` / `frontend_hidden_invisible`：
  下游只读取共同 Z（及其派生状态）和相同控制时，前端隐藏 H 不可见。
* `pointwise_predictor_length_independent`：
  同一个逐位置预测函数可用于任意长度；不同长度的整段序列并不因此相等。
* `tokenwise_affine_coeff_fixed`：
  每个 token 的 a/b 在一次调用开始时固定，N 步扫描不重新读取 h(z_k)。
* `hidden_collision_witness`：
  ℝ² 到 ℝ 的第一坐标投影使不同 H 发生碰撞，防止把非干涉误写成单射。
-/

namespace SharedZBoundary

/-! ## 1. 共同 Z 与前端隐藏信息的不可见性 -/

/-- 下游最小接口：`G` 是 Z 上的共享关系核心，`D` 是解码器 / reader / Flow
等读取端，`c` 汇总位置、valid、时间、噪声和当前生成状态等非内容控制。 -/
def decodeFromSharedZ {Z W C Y : Type*}
    (G : Z → W) (D : W → C → Y) (z : Z) (c : C) : Y :=
  D (G z) c

/-- **共同 Z 决定下游输出**：相同 Z 和相同控制给出相同解码结果。
这里不要求 `G` 或 `D` 单射，也不讨论随机性；随机路径须固定 RNG 等控制。 -/
theorem same_z_same_decoded {Z W C Y : Type*}
    (G : Z → W) (D : W → C → Y) {z₁ z₂ : Z} {c₁ c₂ : C}
    (hz : z₁ = z₂) (hc : c₁ = c₂) :
    decodeFromSharedZ G D z₁ c₁ = decodeFromSharedZ G D z₂ c₂ := by
  simp only [decodeFromSharedZ, hz, hc]

/-- 若共享核心已经给出相同状态，则读取端输出相同；这是相同 Z 结论的直接复合。 -/
theorem same_ztilde_same_decoded {Z W C Y : Type*}
    (G : Z → W) (D : W → C → Y) {z₁ z₂ : Z} (c : C)
    (hG : G z₁ = G z₂) :
    D (G z₁) c = D (G z₂) c := by
  rw [hG]

/-- **前端 H 不可见**：`F` 是模态前端，`P` 是 Z 投影。只要两个输入经
`P ∘ F` 后得到相同 Z，遵守上述接口的下游就无法从输出区分它们。
若存在直接读取 H 的 skip、辅助头或解码旁路，本定理的接口前提即被破坏。 -/
theorem frontend_hidden_invisible {X H Z W C Y : Type*}
    (F : X → H) (P : H → Z) (G : Z → W) (D : W → C → Y)
    {x₁ x₂ : X} (c : C)
    (hP : P (F x₁) = P (F x₂)) :
    decodeFromSharedZ G D (P (F x₁)) c
      = decodeFromSharedZ G D (P (F x₂)) c := by
  exact same_z_same_decoded G D hP rfl

/-- 两个不同的二维隐藏状态。 -/
def hiddenZero : Fin 2 → ℝ := ![0, 0]

/-- 与 `hiddenZero` 只在第二坐标不同的隐藏状态。 -/
def hiddenOne : Fin 2 → ℝ := ![0, 1]

/-- 有限投影 witness：`H₁ ≠ H₂`，但 `P(H₁)=P(H₂)`。
因此“相同 Z 时下游不可区分”绝不蕴含 `P` 单射或信息无损。 -/
theorem hidden_collision_witness :
    hiddenZero ≠ hiddenOne ∧
      (fun h : Fin 2 → ℝ => h 0) hiddenZero
        = (fun h : Fin 2 → ℝ => h 0) hiddenOne := by
  constructor
  · intro h
    have h₁ := congrFun h 1
    norm_num [hiddenZero, hiddenOne] at h₁
  · rfl

/-! ## 2. 任意长度的逐位置共享 predictor -/

/-- 同一个局部预测函数 `q` 作用于 `Fin n` 的每个位置；没有固定长度的
reshape、池化或位置间混合。`V` 是局部 Z 状态，`C` 是局部控制，`W` 是输出。 -/
def pointwisePredictor {V C W : Type*} {n : ℕ}
    (q : V → C → W) (z : Fin n → V) (c : Fin n → C) : Fin n → W :=
  fun i => q (z i) (c i)

/-- **长度无关性**：允许 `n ≠ m`。只要两个位置的局部 Z 与控制相同，
同一 `q` 在这两个位置的输出就相同。它不断言不同长度的完整序列相等，
也不适用于跨位置注意力、SSM 或其他依赖整段上下文的 predictor。 -/
theorem pointwise_predictor_length_independent {V C W : Type*}
    (q : V → C → W) {n m : ℕ}
    (z₁ : Fin n → V) (c₁ : Fin n → C)
    (z₂ : Fin m → V) (c₂ : Fin m → C)
    (i : Fin n) (j : Fin m)
    (hz : z₁ i = z₂ j) (hc : c₁ i = c₂ j) :
    pointwisePredictor q z₁ c₁ i = pointwisePredictor q z₂ c₂ j := by
  simp only [pointwisePredictor, hz, hc]

/-! ## 3. 逐 token、跨扫描步固定的仿射系数 -/

section TokenScan

variable {V : Type*} [Add V] [Mul V]

/-- 扫描状态保留 `(a, b, z)`，以便直接归纳证明 a/b 在迭代中不变。
取 `V = Fin d → ℝ` 时，乘法就是逐维 Hadamard 积。 -/
def scanNext (s : V × V × V) : V × V × V :=
  (s.1, s.2.1, s.1 * s.2.2 + s.2.1)

/-- 从初始 `(a,b,z₀)` 展开 k 步；每一步只使用状态中保存的同一组系数。 -/
def scanIterate (a b z₀ : V) : ℕ → V × V × V
  | 0 => (a, b, z₀)
  | k + 1 => scanNext (scanIterate a b z₀ k)

/-- 辅助命题：任意扫描步数后，状态中的 a/b 仍等于初始 a/b。 -/
theorem scanCoefficients_fixed (a b z₀ : V) (k : ℕ) :
    (scanIterate a b z₀ k).1 = a ∧
      (scanIterate a b z₀ k).2.1 = b := by
  induction k with
  | zero => exact ⟨rfl, rfl⟩
  | succ k ih =>
      change (scanNext (scanIterate a b z₀ k)).1 = a ∧
        (scanNext (scanIterate a b z₀ k)).2.1 = b
      simpa only [scanNext] using ih

/-- **tokenwise PSCO 的固定系数边界**：`h` 在一次调用开始时读取每个 token
的初始 Z，`coeff` 一次性产生该位置的 a/b。对任意 token `i` 和任意扫描步 `k`，
迭代状态仍使用这次计算的 a/b。不同 token 可以有不同系数，但本定理不允许
在第 k 步重新计算 `h(z_i^(k))`；后者会破坏这里的固定系数前提。 -/
theorem tokenwise_affine_coeff_fixed {ι H : Type*}
    (h : V → H) (coeff : H → V × V) (z : ι → V) (i : ι) (k : ℕ) :
    let a := (coeff (h (z i))).1
    let b := (coeff (h (z i))).2
    (scanIterate a b (z i) k).1 = a ∧
      (scanIterate a b (z i) k).2.1 = b := by
  dsimp only
  exact scanCoefficients_fixed (coeff (h (z i))).1 (coeff (h (z i))).2 (z i) k

/-- 第 `k+1` 步的 Z 递推确实使用固定的初始 a/b，而不是只在状态里保存它们。 -/
theorem scanIterate_succ_z (a b z₀ : V) (k : ℕ) :
    (scanIterate a b z₀ (k + 1)).2.2 =
      a * (scanIterate a b z₀ k).2.2 + b := by
  have ha := (scanCoefficients_fixed a b z₀ k).1
  have hb := (scanCoefficients_fixed a b z₀ k).2
  change (scanNext (scanIterate a b z₀ k)).2.2 =
    a * (scanIterate a b z₀ k).2.2 + b
  simp only [scanNext]
  rw [ha, hb]

end TokenScan

end SharedZBoundary
