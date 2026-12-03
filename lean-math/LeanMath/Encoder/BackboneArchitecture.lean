import Mathlib

/-! # 主干家族与深度的条件最优性（math.md §2.13）

形式化四个代数核心，证明「主干家族选型」与「层数」均为**条件最优**而非无条件：

  - **命题 C**（复杂度交叉）：attention 主导项 $L^2 d$ 与 SSM 主导项 $L d^2$ 仅在 $L=d$ 持平；
    代入仓库各 preset 得每档主导项更省的家族（纯代数，norm_num）。
  - **命题 N**（无免费午餐）：构造内容依赖交换映射 $R$，证明任何**固定线性**混合（SSM 的线性核）
    都无法在三点检验集上等于 $R$（线性性 $f(x+y)=f(x)+f(y)$ 矛盾）⇒ attention 对内容路由目标必要；
    结合命题 C 得 SSM 在另一族目标上更省 ⇒ 无家族无条件最优。
  - **命题 B-comp**（reach 展宽）：局部混合层（conv / 窗口注意力）的 reach 在复合下相加，
    $T$ 层复合 reach $\le T\cdot r$。
  - **命题 B-depth**（深度下界）：$T\cdot r<D$ 时，输出在 $i$ 与距离 $D$ 处输入无关（零影响），
    故局部变体无法拟合耦合该对的目标 ⇒ 需要 $T\ge D/r$。

全部为纯 ℕ / ℤ / ℝ 代数与逻辑，无测度论、无 sorry、无新增公理。
深度的**渐近表达力分离**（Telgarsky 型）、**优化方差常数**、复杂度的**硬件常数因子**
属设计断言，不在此形式化（见 math.md §2.13.6 与 lean-math/README.md 问题栏）。
-/

namespace BackboneArch

/-! ## 命题 C：复杂度交叉 -/

/-- attention 主导项 $L^2 d$，SSM 主导项 $L d^2$（leading-order，常数因子为设计断言）。 -/
def cost_attn (L d : ℝ) : ℝ := L^2 * d
def cost_ssm (L d : ℝ) : ℝ := L * d^2

/-- $L,d>0$ 时两族成本持平 $\iff L=d$。 -/
theorem crossover_attn_eq_ssm_iff (L d : ℝ) (hL : 0 < L) (hd : 0 < d) :
    cost_attn L d = cost_ssm L d ↔ L = d := by
  simp only [cost_attn, cost_ssm]
  have hLne : L ≠ 0 := hL.ne'
  have hdne : d ≠ 0 := hd.ne'
  constructor
  · intro h
    have : L * d * (L - d) = 0 := by linarith
    have hprod : L * d ≠ 0 := mul_ne_zero hLne hdne
    have : L - d = 0 := (mul_eq_zero.mp this).resolve_left hprod
    linarith
  · rintro rfl
    ring

/-- $L,d>0$ 时 attention 更省 $\iff L<d$；SSM 更省 $\iff L>d$。 -/
theorem attn_cheaper_iff (L d : ℝ) (hL : 0 < L) (hd : 0 < d) :
    cost_attn L d < cost_ssm L d ↔ L < d := by
  simp only [cost_attn, cost_ssm]
  have hpos : 0 < L * d := mul_pos hL hd
  constructor
  · intro h
    nlinarith [hpos]
  · intro h
    nlinarith [hpos]

/-- 代入仓库 preset（$L=n_{\text{patches}}$，$d=d_{\text{hidden}}$）的主导项比较。 -/
theorem crossover_presets :
    (cost_attn 16 64 < cost_ssm 16 64) ∧
    (cost_attn 16 128 < cost_ssm 16 128) ∧
    (cost_attn 1024 1024 = cost_ssm 1024 1024) ∧
    (cost_attn 1024 2048 < cost_ssm 1024 2048) ∧
    (cost_ssm 4096 3072 < cost_attn 4096 3072) ∧
    (cost_attn 4096 4096 = cost_ssm 4096 4096) := by
  simp [cost_attn, cost_ssm]
  norm_num

/-! ## 命题 N：无免费午餐 —— 固定线性混合无法实现内容依赖路由 -/

/-- 内容依赖交换：当 $x_1 x_2>0$ 时交换分量，否则保持。
    检验点：$a=(1,0)$、$b=(0,2)$ 处条件不触发（$0\not>0$），但 $a+b=(1,2)$ 处触发交换得 $(2,1)$。 -/
noncomputable def content_swap (x1 x2 : ℝ) : ℝ × ℝ :=
  if x1 * x2 > 0 then (x2, x1) else (x1, x2)

/-- 任何固定线性混合（满足加性）若在 $a=(1,0)$、$b=(0,2)$ 上等于 content_swap，
    则必在 $a+b=(1,2)$ 上取 $(1,2)$，但 content_swap 在该处取 $(2,1)\ne(1,2)$。
    ⇒ 不存在固定线性映射在全空间等于内容依赖交换 ⇒ attention（内容依赖）对这类目标必要。 -/
theorem no_linear_map_matches_content_swap :
    ∀ (f : ℝ → ℝ → ℝ × ℝ),
      (∀ x1 y1 x2 y2 : ℝ,
        f (x1 + x2) (y1 + y2) = ((f x1 y1).1 + (f x2 y2).1, (f x1 y1).2 + (f x2 y2).2)) →
      f 1 0 = (1, 0) → f 0 2 = (0, 2) →
      ∃ x1 x2 : ℝ, f x1 x2 ≠ content_swap x1 x2 := by
  intro f hadd hfa hfb
  refine' ⟨1, 2, _⟩
  have hfab : f 1 2 = (1, 2) := by
    have h_eq : f 1 2 = f (1 + 0) (0 + 2) := by norm_num
    rw [h_eq, hadd 1 0 0 2, hfa, hfb]
    simp
  have hr : content_swap 1 2 = (2, 1) := by simp [content_swap]
  rw [hfab, hr]
  intro h
  have h1 : (1 : ℝ) = (2 : ℝ) := congrArg Prod.fst h
  norm_num at h1

/-! ## 命题 B：局部混合的 reach 展宽与深度下界 -/

/-- 序列位置的线性距离（非循环）。 -/
def dist (i j : ℕ) : ℕ := Int.natAbs ((i : ℤ) - (j : ℤ))

lemma dist_symm (i j : ℕ) : dist i j = dist j i := by
  simp only [dist]
  rw [show (i : ℤ) - (j : ℤ) = -((j : ℤ) - (i : ℤ)) by ring]
  rw [Int.natAbs_neg]

lemma dist_triangle (i j k : ℕ) : dist i k ≤ dist i j + dist j k := by
  simp only [dist]
  have h : (i : ℤ) - (k : ℤ) = ((i : ℤ) - (j : ℤ)) + ((j : ℤ) - (k : ℤ)) := by ring
  rw [h]
  exact Int.natAbs_add_le ((i : ℤ) - (j : ℤ)) ((j : ℤ) - (k : ℤ))

/-- 层 $f$ 的 reach $\le r$：输出在位置 $i$ 只依赖输入在 $\mathrm{dist}(j,i)\le r$ 的位置。 -/
def reach (r : ℕ) (f : (ℕ → ℝ) → (ℕ → ℝ)) : Prop :=
  ∀ (x y : ℕ → ℝ) (i : ℕ), (∀ j, dist j i ≤ r → x j = y j) → f x i = f y i

/-- $f$ 的 $T$ 次自复合（自包含定义，避免依赖 `Function.iterate` 作用域）。 -/
def iter {α : Type _} (f : α → α) : ℕ → (α → α)
  | 0 => id
  | n + 1 => f ∘ iter f n

/-- 复合展宽：reach $r$ 的内层与 reach $s$ 的外层复合，reach $\le r+s$。 -/
theorem reach_comp {r s : ℕ} {f g : (ℕ → ℝ) → (ℕ → ℝ)}
    (hf : reach r f) (hg : reach s g) :
    reach (r + s) (fun x => g (f x)) := by
  intro x y i h
  apply hg
  intro k hk
  apply hf
  intro j hj
  have hle : dist j i ≤ r + s := by
    calc dist j i ≤ dist j k + dist k i := dist_triangle j k i
      _ ≤ r + s := by linarith
  exact h j hle

/-- $T$ 层同构复合的 reach $\le T\cdot r$。 -/
theorem reach_pow (r T : ℕ) {f : (ℕ → ℝ) → (ℕ → ℝ)} (hf : reach r f) :
    reach (T * r) (iter f T) := by
  induction T with
  | zero =>
    intro x y i h
    have hxi : x i = y i := by
      have h0 : dist i i ≤ 0 * r := by simp [dist]
      exact h i h0
    simpa [iter] using hxi
  | succ T ih =>
    have h1 : iter f (T + 1) = fun x => f (iter f T x) := by
      funext x
      simp [iter]
    rw [h1]
    have h2 := reach_comp ih hf
    have h3 : T * r + r = (T + 1) * r := by ring
    exact h3 ▸ h2

/-- 深度下界（逆否形式）：若 $T\cdot r<D$，则 reach $\le T\cdot r$ 的网在位置 $i$ 的输出
    与距离 $D$ 处的输入 $j$ 无关（仅改动 $j$ 不改变 $i$ 处输出）。
    故无法拟合任何耦合 $(i,j)$（距离 $D$）的目标 ⇒ 需要 $T\cdot r\ge D$，即 $T\ge D/r$。 -/
theorem local_depth_lower_bound {r T D : ℕ} (h : T * r < D)
    {f : (ℕ → ℝ) → (ℕ → ℝ)} (hf : reach (T * r) f) :
    ∀ (x y : ℕ → ℝ) (i j : ℕ), dist i j = D →
      (∀ k, k ≠ j → x k = y k) → f x i = f y i := by
  intro x y i j hD hneq
  apply hf
  intro k hk
  by_cases hkj : k = j
  · exfalso
    have hji : dist j i = D := Eq.trans (dist_symm j i) hD
    have hdist : dist k i = D := by rw [hkj]; exact hji
    rw [hdist] at hk
    exact Nat.not_le_of_gt h hk
  · exact hneq k hkj

end BackboneArch
