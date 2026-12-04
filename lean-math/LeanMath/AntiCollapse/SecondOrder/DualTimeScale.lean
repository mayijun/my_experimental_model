import Mathlib
import LeanMath.AntiCollapse.SecondOrder.EmaVarianceEstimator
import LeanMath.AntiCollapse.SecondOrder.CumulativeMemory

open Filter Finset
open scoped Topology
open EmaVarianceEstimator (ema)

/-! # 双时间常数分离（$\bar M_{\mathrm{fast}}/\bar M_{\mathrm{slow}}$）的数学根基（math.md §2.2.14.3 命题 DS）

形式化「为何需要两个 EMA 时间常数而非一个」：检测速度与平滑性对平滑系数 $\alpha$ 的偏好
严格相反，故不存在同时最优的单一 $\alpha$；双常数是这一权衡的帕累托解耦。落地 $\bar M$
的长短期分层前必须通过的 Lean 断言（对应 math.md §2.2.14.3「双时间常数分离的数学根基」）：

  - **DS 引理（阶跃响应闭式）**：观测前 $N$ 步恒 $a$、其后恒 $b$，初值 $a$，则 $t\geq N$ 时
    $v_\alpha(t)=b+(1-\alpha)^{t-N}(a-b)$。收敛速度显式给出（`m3_tendsto_eventually_const`
    的有限步精确补全）。
  - **DS-1（漂移可分性 / `dual_scale_step_diff`）**：$0<\alpha_s<\alpha_f\leq 1$ 时差
    $\Delta=v_f-v_s=(a-b)(r_f^{t-N}-r_s^{t-N})$；塌缩 $b<a$ 时对所有 $t>N$ 严格 $\Delta<0$，
    $\Delta(N)=0$。即 $\Delta$ 是分布漂移方向的自参照信号，单一 EMA 无此信号。
  - **DS-2（无漂移时收敛一致 / `dual_scale_no_drift_tendsto_zero`）**：观测最终恒为 $c$
    时 $\Delta\to 0$（两个 `m3_tendsto_eventually_const` 相减）。平稳期不虚假报警。
  - **DS-3（双常数的必要性）**：
      * 检测速度 `detection_decreasing_in_alpha`：阶跃 $a\to b$（$b<a$）下，$v_\alpha(N+k)$
        对 $\alpha$ 严格递减（$k\geq 1$）——$\alpha$ 越大下降越快、检测越及时；
      * 平滑性 `noise_gain_strictly_increasing`：稳态噪声增益 $g(\alpha)=\alpha/(2-\alpha)$
        （由 `weight_sq_sum_tendsto` 的权重平方和极限给出）对 $\alpha$ 严格递增——$\alpha$
        越大对单 microbatch 噪声越敏感；
      * `exists_separated_alphas`：对任意 $\alpha_0\in(0,1)$ 存在 $\alpha_s<\alpha_0<\alpha_f$
        仍落在 $(0,1)$ 内。结合两条单调性：$\alpha_f$ 检测严格更快、$\alpha_s$ 平滑性严格更
        好，故无单一 $\alpha$ 同时最优。

与现有结论的关系：不重证 `EmaVarianceEstimator.closed_form` / `weight_sq_sum_tendsto`、
`CumulativeMemory.m3_tendsto_eventually_const`，而是引用并推广。纯 $\mathbb R$ 代数 +
滤子极限，无 `sorry` / 无新增公理。

适用边界（2026-12-04 收紧）：以上全部定理只处理同一标量观测序列的普通 EMA，
不直接描述矩阵 μ/C 加权 Chan 合并后再开平方的平均标准差差。矩阵合并含均值差
交叉项，有限样本观测也有噪声；因此不能据此宣称当前 Δ=σ_fast−σ_slow 在一般
塌缩下必为负、无漂移时必趋于 0，或 |Δ|<δ 是平稳证书。

前提 $\alpha\in(0,1]$ 不引入量化 / 离散瓶颈，保持
$Z$ 连续契约（与 M4 一并核对）。
-/

namespace DualTimeScale

/-! ## 辅助引理 -/

/-- 幂的严格单调性：$0\leq r_1<r_2$ 时，对 $k\geq 1$ 有 $r_1^k<r_2^k$。
    自证以避免依赖 mathlib 具体引理名（`pow_lt_pow_left` 的实数特化）。 -/
lemma pow_strict_mono (r1 r2 : ℝ) (h0 : 0 ≤ r1) (hlt : r1 < r2) {k : ℕ} (hk : 0 < k) :
    r1 ^ k < r2 ^ k := by
  induction k with
  | zero => exfalso; linarith
  | succ k ih =>
    by_cases hk0 : k = 0
    · subst hk0; simpa using hlt
    · have hk_pos : 0 < k := by omega
      have ih' : r1 ^ k < r2 ^ k := ih hk_pos
      have h2 : 0 < r2 := by linarith
      have h3 : r1 ^ (k + 1) = r1 ^ k * r1 := by rw [pow_succ]
      have h4 : r2 ^ (k + 1) = r2 ^ k * r2 := by rw [pow_succ]
      rw [h3, h4]
      have h5 : r1 ^ k * r1 ≤ r2 ^ k * r1 := mul_le_mul_of_nonneg_right ih'.le h0
      have hr2k_pos : 0 < r2 ^ k := pow_pos h2 k
      have h6 : r2 ^ k * r1 < r2 ^ k * r2 := mul_lt_mul_of_pos_left (by linarith) hr2k_pos
      linarith

/-- 常值序列下 EMA 恒等于常值：若 `x 0..x(N-1)` 恒为 `a` 且初值为 `a`，则 `ema N = a`。
    阶跃 / 脉冲响应闭式的公共基点。 -/
lemma ema_const_eq (α : ℝ) (x : ℕ → ℝ) (a : ℝ) (N : ℕ)
    (h1 : ∀ n < N, x n = a) :
    ema α x a N = a := by
  have h : ∀ n : ℕ, n ≤ N → ema α x a n = a := by
    intro n
    induction n with
    | zero =>
      intro _; simp [ema]
    | succ n ih =>
      intro hle
      have hn : n < N := by omega
      have hx : x n = a := h1 n hn
      rw [ema, hx, ih (by omega)]
      ring
  exact h N (by linarith)

/-! ## DS 引理：阶跃响应闭式 -/

/-- **阶跃响应闭式**：观测在 `t < N` 恒为 `a`、`t ≥ N` 恒为 `b`，初值 `a`（已跟踪旧分布），
    则对 `t ≥ N`，$v_\alpha(t)=b+(1-\alpha)^{t-N}(a-b)$。
    归纳：$t=N$ 由 `ema_const_eq` 得 $a$；递推用 $1-(1-\alpha)=\alpha$ 化简。 -/
theorem step_ema_closed_form (α a b : ℝ) (x : ℕ → ℝ) (N : ℕ)
    (h1 : ∀ n < N, x n = a) (h2 : ∀ n ≥ N, x n = b) (t : ℕ) (ht : N ≤ t) :
    ema α x a t = b + (1 - α)^(t - N) * (a - b) := by
  have hN : ema α x a N = a := ema_const_eq α x a N h1
  set k : ℕ := t - N with hk
  have htk : t = N + k := by omega
  rw [htk]
  have h_main : ∀ k : ℕ, ema α x a (N + k) = b + (1 - α)^k * (a - b) := by
    intro k
    induction k with
    | zero => simpa using hN
    | succ k ih =>
      have hxb : x (N + k) = b := h2 (N + k) (by linarith)
      have hstep : N + (k + 1) = (N + k) + 1 := by omega
      rw [hstep, ema, hxb, ih] <;> ring
  simpa [hk] using h_main k

/-! ## DS-1：漂移可分性 —— 快慢 EMA 差的闭式与符号 -/

/-- **DS-1（差的闭式）**：$0<\alpha_s<\alpha_f\leq 1$，阶跃设定（前 $N$ 步 $a$、其后 $b$，
    同初值 $a$）下，快慢 EMA 的差
    $\Delta(t)=v_f(t)-v_s(t)=(a-b)\bigl((1-\alpha_f)^{t-N}-(1-\alpha_s)^{t-N}\bigr)$。
    逐元素相减 `step_ema_closed_form` 即得，纯 $\mathbb R$ 代数。 -/
theorem dual_scale_step_diff (αf αs a b : ℝ) (x : ℕ → ℝ) (N : ℕ)
    (haf : 0 < αf) (has : 0 < αs) (hlt : αs < αf) (hle : αf ≤ 1)
    (h1 : ∀ n < N, x n = a) (h2 : ∀ n ≥ N, x n = b) (t : ℕ) (ht : N ≤ t) :
    ema αf x a t - ema αs x a t
    = (a - b) * ((1 - αf)^(t - N) - (1 - αs)^(t - N)) := by
  rw [step_ema_closed_form αf a b x N h1 h2 t ht,
      step_ema_closed_form αs a b x N h1 h2 t ht]
  ring

/-- **DS-1 推论（塌缩时差严格为负）**：塌缩 $b<a$ 时，对所有 $t>N$ 严格 $v_f(t)<v_s(t)$，
    且 $\Delta(N)=0$。即差的符号在漂移起点从 0 跳为负，可作为塌缩触发的实时信号。
    根因：$0\leq 1-\alpha_f<1-\alpha_s$、幂严格单调 ⇒ 对 $k=t-N\geq 1$，
    $(1-\alpha_f)^k<(1-\alpha_s)^k$，乘以 $a-b>0$ 得负。 -/
theorem dual_scale_collapse_diff_neg (αf αs a b : ℝ) (x : ℕ → ℝ) (N : ℕ)
    (has : 0 < αs) (hlt : αs < αf) (hle : αf ≤ 1) (hab : b < a)
    (h1 : ∀ n < N, x n = a) (h2 : ∀ n ≥ N, x n = b)
    (t : ℕ) (ht : N < t) :
    ema αf x a t < ema αs x a t := by
  have hleN : N ≤ t := by linarith
  set k : ℕ := t - N with hk
  have hk_pos : 0 < k := by omega
  have hrf0 : 0 ≤ 1 - αf := by linarith
  have hrs0 : 0 ≤ 1 - αs := by linarith
  have hlt_r : 1 - αf < 1 - αs := by linarith
  have hpow : (1 - αf)^k < (1 - αs)^k :=
    pow_strict_mono (1 - αf) (1 - αs) hrf0 hlt_r hk_pos
  have hpow_neg : (1 - αf)^k - (1 - αs)^k < 0 := by linarith
  have hab' : 0 < a - b := by linarith
  have hprod : (a - b) * ((1 - αf)^k - (1 - αs)^k) < 0 :=
    mul_neg_of_pos_of_neg hab' hpow_neg
  have heq : ema αf x a t - ema αs x a t
      = (a - b) * ((1 - αf)^k - (1 - αs)^k) := by
    rw [dual_scale_step_diff αf αs a b x N (by linarith) has hlt hle h1 h2 t hleN, hk]
  have hsub_neg : ema αf x a t - ema αs x a t < 0 := by rw [heq]; exact hprod
  linarith

/-! ## DS-2：无漂移时收敛一致 —— 差趋于 0 -/

/-- $\alpha\in(0,1]$ ⇒ $|1-\alpha|<1$（应用区间内 `m3_tendsto_eventually_const` 的前提）。 -/
lemma alpha_in_range_abs_lt_one (α : ℝ) (h0 : 0 < α) (h1 : α ≤ 1) : |1 - α| < 1 := by
  have h_neg : -1 < 1 - α := by linarith
  have h_pos : 1 - α < 1 := by linarith
  rw [abs_lt]; constructor <;> linarith

/-- **DS-2（无漂移时收敛一致）**：观测从某 $N$ 起恒为 $c$ 时，快慢 EMA 的差 $\Delta\to 0$。
    两个 `m3_tendsto_eventually_const` 分别给出 $v_f\to c$、$v_s\to c$，相减即得。
    平稳期漂移信号自动消失，与 DS-1 合为「有漂移则分离、无漂移则趋同」。 -/
theorem dual_scale_no_drift_tendsto_zero (αf αs v0 c : ℝ) (x : ℕ → ℝ) (N : ℕ)
    (hN : ∀ n, n ≥ N → x n = c)
    (haf : 0 < αf) (hlef : αf ≤ 1) (has : 0 < αs) (hles : αs ≤ 1) :
    Filter.Tendsto (fun t : ℕ => ema αf x v0 t - ema αs x v0 t) Filter.atTop (𝓝 0) := by
  have haf' : |1 - αf| < 1 := alpha_in_range_abs_lt_one αf haf hlef
  have has' : |1 - αs| < 1 := alpha_in_range_abs_lt_one αs has hles
  have hf := CumulativeMemory.m3_tendsto_eventually_const αf v0 c x N hN haf'
  have hs := CumulativeMemory.m3_tendsto_eventually_const αs v0 c x N hN has'
  have hsub : Filter.Tendsto (fun t : ℕ => ema αf x v0 t - ema αs x v0 t) Filter.atTop
      (𝓝 (c - c)) := hf.sub hs
  simpa [sub_self] using hsub

/-! ## DS-3：双常数的必要性 —— 检测速度与平滑性对 α 偏好相反 -/

/-- **DS-3a（检测速度严格递增于 α）**：阶跃 $a\to b$（$b<a$，塌缩方向），$0<\alpha_1<\alpha_2\leq 1$，
    则对任意固定偏移 $k\geq 1$，$v_{\alpha_2}(N+k)<v_{\alpha_1}(N+k)$——$\alpha$ 越大下降越快，
    检测越及时。根因：$v_\alpha(N+k)=b+(1-\alpha)^k(a-b)$ 对 $\alpha$ 严格递减。 -/
theorem detection_decreasing_in_alpha (α1 α2 a b : ℝ) (x : ℕ → ℝ) (N : ℕ)
    (ha1 : 0 < α1) (ha2 : 0 < α2) (hlt : α1 < α2) (hle2 : α2 ≤ 1) (hab : b < a)
    (h1 : ∀ n < N, x n = a) (h2 : ∀ n ≥ N, x n = b)
    (k : ℕ) (hk : 0 < k) :
    ema α2 x a (N + k) < ema α1 x a (N + k) := by
  have h1eq : ema α1 x a (N + k) = b + (1 - α1)^k * (a - b) := by
    have h := step_ema_closed_form α1 a b x N h1 h2 (N + k) (by linarith)
    rw [show (N + k - N) = k from by omega] at h
    exact h
  have h2eq : ema α2 x a (N + k) = b + (1 - α2)^k * (a - b) := by
    have h := step_ema_closed_form α2 a b x N h1 h2 (N + k) (by linarith)
    rw [show (N + k - N) = k from by omega] at h
    exact h
  have hr0 : 0 ≤ 1 - α2 := by linarith
  have hrl : 1 - α2 < 1 - α1 := by linarith
  have hpow : (1 - α2)^k < (1 - α1)^k := pow_strict_mono (1 - α2) (1 - α1) hr0 hrl hk
  have hab' : 0 < a - b := by linarith
  have hmul : (1 - α2)^k * (a - b) < (1 - α1)^k * (a - b) :=
    mul_lt_mul_of_pos_right hpow hab'
  rw [h1eq, h2eq]
  linarith

/-- **DS-3b（平滑性：稳态噪声增益严格递增于 α）**：EMA 对 i.i.d. 观测噪声的稳态方差增益为
    $g(\alpha)=\alpha/(2-\alpha)$（由 `EmaVarianceEstimator.weight_sq_sum_tendsto`：权重平方和
    $\sum r^{2k}\to 1/(\alpha(2-\alpha))$，乘以 $\alpha^2$ 得 $\alpha/(2-\alpha)$）。
    $g$ 在 $\alpha\in(0,2)$ 上严格递增——$\alpha$ 越大，单 microbatch 噪声被放大得越多，
    越不平滑。纯 $\mathbb R$ 代数（比较 $\alpha_1(2-\alpha_2)<\alpha_2(2-\alpha_1)$）。 -/
theorem noise_gain_strictly_increasing (α1 α2 : ℝ)
    (h01 : 0 < α1) (hlt : α1 < α2) (h2 : α2 < 2) :
    α1 / (2 - α1) < α2 / (2 - α2) := by
  have hpos1 : 0 < 2 - α1 := by linarith
  have hpos2 : 0 < 2 - α2 := by linarith
  have hcross : α1 * (2 - α2) < α2 * (2 - α1) := by nlinarith
  have hden_pos : 0 < (2 - α1) * (2 - α2) := by positivity
  calc
    α1 / (2 - α1)
      = (α1 * (2 - α2)) / ((2 - α1) * (2 - α2)) := by
        field_simp [hpos1.ne', hpos2.ne'] <;> ring
    _ < (α2 * (2 - α1)) / ((2 - α1) * (2 - α2)) := by
      exact div_lt_div_of_pos_right hcross hden_pos
    _ = α2 / (2 - α2) := by
        field_simp [hpos1.ne', hpos2.ne'] <;> ring

/-- **DS-3c（可分离的 α 存在）**：对任意 $\alpha_0\in(0,1)$，存在 $\alpha_f>\alpha_0$ 与
    $\alpha_s<\alpha_0$ 仍落在 $(0,1)$ 内（取 $\alpha_f=(\alpha_0+1)/2$、$\alpha_s=\alpha_0/2$）。
    结合 DS-3a（$\alpha_f$ 检测严格快于 $\alpha_0$）与 DS-3b（$\alpha_s$ 噪声增益严格小于
    $\alpha_0$，即更平滑）：检测速度偏好大 $\alpha$、平滑性偏好小 $\alpha$，二者对 $\alpha$
    的偏好严格相反，**不存在同时最优的单一 $\alpha$**。双常数 $\bar M_{\mathrm{fast}}$ /
    $\bar M_{\mathrm{slow}}$ 是这一权衡的帕累托解耦。 -/
theorem exists_separated_alphas (α0 : ℝ) (h0 : 0 < α0) (h1 : α0 < 1) :
    ∃ (αf αs : ℝ), α0 < αf ∧ αf < 1 ∧ 0 < αs ∧ αs < α0 := by
  use (α0 + 1) / 2, α0 / 2
  constructor
  · linarith
  · constructor
    · linarith
    · constructor
      · linarith
      · linarith

/-! ### 直观补充：单步脉冲响应峰值 —— 与 DS-3b 互补的有限样本视角

稳态噪声增益是极限视角；下面给出单 microbatch 尖峰（脉冲）的有限步响应，作为「大 α 不平滑」
的直接 witness：峰值 $v_\alpha(N+1)-b=\alpha\delta$ 对 $\alpha$ 严格递增。-/

/-- 脉冲设定：前 $N$ 步恒 $b$、第 $N$ 步为 $b+\delta$、其后恒 $b$，初值 $b$。
    则单步响应峰值 $v_\alpha(N+1)-b=\alpha\delta$（最新观测权重恰为 $\alpha$）。 -/
theorem impulse_peak (α b δ : ℝ) (x : ℕ → ℝ) (N : ℕ)
    (h1 : ∀ n < N, x n = b) (hN : x N = b + δ) :
    ema α x b (N + 1) - b = α * δ := by
  have hNb : ema α x b N = b := ema_const_eq α x b N h1
  rw [ema, hN, hNb] <;> ring

/-- 脉冲峰值对 $\alpha$ 严格递增：$\delta>0$ 时，$\alpha_1<\alpha_2$ ⇒ 峰值严格更大。
    即大 $\alpha$ 对单 batch 噪声尖峰的瞬时响应更强（更不平滑），与 DS-3b 的极限视角一致。 -/
theorem impulse_peak_increasing (α1 α2 δ : ℝ) (x1 x2 : ℕ → ℝ) (b : ℝ) (N : ℕ)
    (h1 : ∀ n < N, x1 n = b) (hN1 : x1 N = b + δ)
    (h2 : ∀ n < N, x2 n = b) (hN2 : x2 N = b + δ)
    (ha1 : 0 < α1) (hlt : α1 < α2) (hδ : 0 < δ) :
    ema α1 x1 b (N + 1) - b < ema α2 x2 b (N + 1) - b := by
  rw [impulse_peak α1 b δ x1 N h1 hN1, impulse_peak α2 b δ x2 N h2 hN2]
  exact mul_lt_mul_of_pos_right hlt hδ

end DualTimeScale
