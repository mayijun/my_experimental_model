/-
EBReg（基于分数的熵最大化防塌缩）与本架构 Flow 速度场的统一（math.md §2.2.9 改进 1 的延续）

EBReg（arXiv:2611.11379, LeCun 组 2026-11）用潜空间 score 场做反塌缩：从变分互信息下界
推导「对齐 + 平滑边际熵最大化」目标，联合训练 encoder 与 score 模型，用 score 场把聚集在
低维子空间的样本推向高熵构型（各向同性高斯）。

本文件形式化其与本架构 Flow 速度场（math.md §4.1）统一的数学根基——**速度-分数对偶**：
  OT 直线路径 z_t = (1-t)z_0 + t z_1（§4.1.1）下，条件速度 u = z_1 - z_0（§4.1.2 回归目标）
  与条件 score s = ∇ log p(z_t|z_1) = -(z_t - t z_1)/(1-t)²（去噪 score matching）是同一向量
  场的两个仿射变换，恒等式 (1-t)·s = t·u - z_t（两边都 = -z_0）。

推论（本任务的核心结论）：
  1. 训练好的 Flow 速度场可直接经仿射变换解析出 score，EBReg 反塌缩零额外参数；
  2. 或共享 VelocityField 主干 + 双头（速度头 + score 头），一次前向两个输出、GPU 代价
     仅多一个 Linear(d,d) 头。

另形式化 EBReg 反塌缩的「高斯 score 锚」（s = -z）与均匀性（Wang-Isola / IConE 共用）
的塌缩惩罚。纯 ℝ 代数，不依赖测度论/微分熵（mathlib 暂缺），与既有 AntiCollapse 风格一致。
-/

import Mathlib

namespace EBReg

/-- OT 直线路径（math.md §4.1.1）：z_t = (1-t)·z_0 + t·z_1。 -/
def otPath (t z0 z1 : ℝ) : ℝ := (1 - t) * z0 + t * z1

/-- 条件速度（math.md §4.1.2）：u = z_1 - z_0（欧氏 OT 直线基线的回归目标）。 -/
def condVelocity (z0 z1 : ℝ) : ℝ := z1 - z0

/-- 条件 score（去噪 score matching）：条件高斯 N(t·z_1, (1-t)²·I) 的对数密度梯度
    s = -(z_t - t·z_1)/(1-t)²。给定 z_1 时 z_t 的 score（Tweedie 公式的去噪方向）。 -/
noncomputable def condScore (t z0 z1 : ℝ) : ℝ := -(otPath t z0 z1 - t * z1) / (1 - t)^2

/-- 速度-分数对偶（左侧）：(1-t)·s = -z_0。OT 直线路径下，score 乘 (1-t) 恰是负噪声
    （z_0 就是噪声，见 §4.1.1 z_0 ~ N(0,I)）。 -/
theorem velocity_score_duality_lhs (t z0 z1 : ℝ) (ht1 : t ≠ 1) :
    (1 - t) * condScore t z0 z1 = -z0 := by
  unfold condScore otPath
  have h1t : (1 - t) ≠ 0 := by
    intro hz
    have : t = 1 := by linarith
    exact ht1 this
  field_simp [h1t]
  ring

/-- 速度-分数对偶（右侧）：t·u - z_t = -z_0（无条件成立，纯代数）。 -/
theorem velocity_score_duality_rhs (t z0 z1 : ℝ) :
    t * condVelocity z0 z1 - otPath t z0 z1 = -z0 := by
  unfold condVelocity otPath
  ring

/-- 速度-分数对偶：OT 直线路径下 (1-t)·s = t·u - z_t。
    左边（score 侧）与右边（速度侧）恒等（都 = -z_0），是「Flow 速度场 ⟺ score 场」
    仿射等价的代数根基——EBReg 复用本架构速度场做反塌缩 score 的合法性来源。 -/
theorem velocity_score_duality (t z0 z1 : ℝ) (ht1 : t ≠ 1) :
    (1 - t) * condScore t z0 z1 = t * condVelocity z0 z1 - otPath t z0 z1 := by
  rw [velocity_score_duality_lhs t z0 z1 ht1, velocity_score_duality_rhs t z0 z1]

/-- 速度由 score 解析重建：u = (z_t + (1-t)·s)/t（t ≠ 0）。
    这是「共享主干 + 双头」之外的最优方案：训练好速度场后，score 可由对偶变换解析得到，
    EBReg 反塌缩零额外参数。数值上 t→0（σ=1-t→1）时除式退化，故工程上仍建议双头
    （score 头在 σ 适中区间用 DSM 单独训练，避开 σ→0 退化），见 math.md 落地建议。 -/
theorem velocity_from_score (t z0 z1 : ℝ) (ht0 : t ≠ 0) (ht1 : t ≠ 1) :
    condVelocity z0 z1 = (otPath t z0 z1 + (1 - t) * condScore t z0 z1) / t := by
  have h := velocity_score_duality t z0 z1 ht1
  rw [h]
  have hsimp : otPath t z0 z1 + (t * condVelocity z0 z1 - otPath t z0 z1) = t * condVelocity z0 z1 := by
    ring
  rw [hsimp]
  field_simp [ht0]

/-- score 由速度解析重建（对偶方向）：s = (t·u - z_t)/(1-t)（t ≠ 1）。 -/
theorem score_from_velocity (t z0 z1 : ℝ) (ht1 : t ≠ 1) :
    condScore t z0 z1 = (t * condVelocity z0 z1 - otPath t z0 z1) / (1 - t) := by
  have h := velocity_score_duality t z0 z1 ht1
  have h1t : (1 - t) ≠ 0 := by
    intro hz
    have : t = 1 := by linarith
    exact ht1 this
  field_simp [h1t] at h ⊢
  rw [h]

/-- 高斯平滑分布 \(N(\mu,\sigma^2 I)\) 的标量 score：\(-(z-\mu)/\sigma^2\)。
这里的 \(\sigma\) 是对当前数据/表征加高斯噪声的标准差，不是 OT 插值时间 `t`。 -/
noncomputable def gaussSmoothScore (μ σ z : ℝ) : ℝ := -(z - μ) / σ^2

/-- **C1（t 与原始噪声 σ 不可直接互换的 witness）**：取 `t=1/2,z0=0,z1=2`，
则 `z_t=1`、OT 条件均值 `t*z1=1`，故 OT 条件 score 为 0；若另取高斯平滑尺度
`σ=1-t=1/2`、数据均值 `z1=2`，同一点 `z=1` 的 score 为 4。二者不相等。

这否定“速度场的 t 与 DSM 的原始 σ 是同一条件变量、可无条件共用条件嵌入”的推断。
它不否定共享主干/双头，也不排除学习一个外部映射或经验上共享参数可能有效。 -/
theorem ot_condScore_ne_gaussSmoothScore_witness :
    condScore (1 / 2) 0 2
      ≠ gaussSmoothScore 2 (1 - 1 / 2) (otPath (1 / 2) 0 2) := by
  norm_num [condScore, gaussSmoothScore, otPath]

/-- 各向同性高斯 N(0,I) 的 score：s(z) = -z（对数密度 -‖z‖²/2 的梯度）。
    EBReg 最大熵目标（二次尺度约束 E‖z‖²=d）的唯一解是各向同性高斯，其 score 是
    线性收缩到原点的 -id。 -/
def gaussScore (z : ℝ) : ℝ := -z

/-- score 锚损失：‖s + z‖²，迫使 score 场逼近高斯 score -z（即逼近 N(0,I)）。 -/
def scoreAnchorLoss (s z : ℝ) : ℝ := (s + z)^2

/-- 高斯 score 使锚损失为零：s = -z 时 (s+z)² = 0（N(0,I) 是锚损失的零解）。 -/
theorem gauss_score_anchor_zero (z : ℝ) : scoreAnchorLoss (gaussScore z) z = 0 := by
  unfold scoreAnchorLoss gaussScore
  ring

/-- 塌缩 score（s = 0，常数映射的平坦 score）使锚损失 = z² ≥ 0。 -/
theorem collapse_score_anchor_nonneg (z : ℝ) : 0 ≤ scoreAnchorLoss 0 z := by
  unfold scoreAnchorLoss
  exact sq_nonneg (0 + z)

/-- 塌缩 score 在非原点处被严格推开：z ≠ 0 ⟹ (0+z)² = z² > 0。
    对比：高斯 score 处处零锚损失，塌缩 score（s=0）在非原点处锚损失严格为正，
    故 score 锚损失从「s 必须携带输入信息（= -z）」的角度排除塌缩。 -/
theorem collapse_score_anchor_pos_of_ne_zero (z : ℝ) (hz : z ≠ 0) :
    0 < scoreAnchorLoss 0 z := by
  unfold scoreAnchorLoss
  exact sq_pos_of_ne_zero (by simpa using hz)

/-- pairwise 距离平方和：Σ_{i,j} (z_i - z_j)²。越大越铺开（多样性/排斥力，Wang-Isola
    均匀性损失 log Σ exp(-t·d²) 的单调等价代理）。 -/
def pairwiseDistSqSum {n : ℕ} (z : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, ∑ j : Fin n, (z i - z j)^2

/-- 塌缩（常数函数）：所有样本相同。 -/
def IsConstant {n : ℕ} (z : Fin n → ℝ) : Prop := ∃ c : ℝ, ∀ i : Fin n, z i = c

/-- 塌缩 ⟹ 两两距离平方和 = 0（多样性为零）。 -/
theorem constant_implies_zero_dist {n : ℕ} (z : Fin n → ℝ) (h : IsConstant z) :
    pairwiseDistSqSum z = 0 := by
  unfold pairwiseDistSqSum
  rcases h with ⟨c, hc⟩
  simp [hc]

/-- 存在一对不同样本 ⟹ 两两距离平方和 > 0（多样性严格为正，未塌缩）。
    与 constant_implies_zero_dist 合起来：多样性度量在塌缩时恰为 0、非塌缩时严格为正，
    故「最大化多样性（或最小化其负）」构造上排除塌缩。 -/
theorem distinct_pair_implies_pos_dist {n : ℕ} (z : Fin n → ℝ)
    (h : ∃ i j : Fin n, z i ≠ z j) :
    0 < pairwiseDistSqSum z := by
  unfold pairwiseDistSqSum
  rcases h with ⟨i, j, hij⟩
  have hpos : 0 < (z i - z j)^2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hij)
  have hin : (z i - z j)^2 ≤ ∑ j' : Fin n, (z i - z j')^2 := by
    exact Finset.single_le_sum (fun j' _ => sq_nonneg (z i - z j')) (Finset.mem_univ j)
  have houter : (∑ j' : Fin n, (z i - z j')^2) ≤
      ∑ i' : Fin n, ∑ j' : Fin n, (z i' - z j')^2 := by
    exact Finset.single_le_sum
      (fun i' _ => Finset.sum_nonneg (fun j' _ => sq_nonneg (z i' - z j')))
      (Finset.mem_univ i)
  exact lt_of_lt_of_le hpos (le_trans hin houter)

end EBReg
