# 多阶段潜空间推理多模态模型：端到端架构与数学基础（含核心命题验证）

> 本文按「端到端四阶段流水线」组织：**阶段一编码（§2）→ 阶段二对齐与推理（§3）→ 阶段三解码（§4）→ 阶段四自反馈修正（§5）**。§2.2（JEPA 表征学习）的公式与当前实现（`model/`、`training/` 各模块）对齐；§4.1 Flow Matching 速度场 $v_\psi$ 的欧氏 OT 基线已实现（[flow.py](file:///home/simon-ma/JEPA/model/flow.py) 的 `VelocityField`），测地整流 / RFM（§4.1.6–4.1.8）仍为规划；§2.1、§2.7、§3 引入的 $W, I, V, Y, \phi, M, \Omega, \Psi, E^I, E^V, E^A, R_I, R_V, R_A, K, e_t$ 是概念量，对应 [`plan`](file:///home/simon-ma/JEPA/.trae/plan_mosaic_text_unified_lossy_channel.md) 的 P1–P8，本脚本暂不实现。

---

## 0. 符号表与源码映射

| 数学符号 | 含义 | 源码对应 |
|---|---|---|
| $x, x_c, x_y$ | 干净图文对、掩码上下文、干净目标 | `(img, txt)`；掩码见 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `mask_patches`/`mask_text` |
| $E_\theta$ | 在线编码器（接收梯度，图像/文本各一） | `model.image_online`/`model.text_online`，[jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) 的 `MultimodalJEPA` |
| $E_\xi$ | 目标编码器（仅 EMA 更新，图像/文本各一） | `model.image_target`/`model.text_target`，[jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) 的 `MultimodalJEPA` |
| $P_\phi$ | JEPA 潜变量预测器（图像/文本各一） | `model.image_predictor`/`model.text_predictor`，[representation.py](file:///home/simon-ma/JEPA/model/representation.py) 的 `LatentPredictor` |
| $v_\psi$ | Flow Matching 速度场预测器（欧氏 OT 直线基线） | [flow.py](file:///home/simon-ma/JEPA/model/flow.py) 的 `VelocityField`（已实现；测地整流 / RFM 见 §4.1.6–4.1.8） |
| $D_\eta$ | 潜变量→各模态解码器 | `model.image_decoder`/`model.text_decoder`，[decoder.py](file:///home/simon-ma/JEPA/model/decoder.py) 的 `ImageDecoder`/`TextDecoder` |
| $D$ | 通用解码器记号（$R_I/g/R_V/R_A$ 的并称，§3.9），把 $Z$ 渲染回模态，对重建/生成无差别 | 概念量（§3.9） |
| $H(X)$、$h(X)$ | Shannon 熵 $H(X)=-\sum_x p_x\log_2 p_x$（离散）；微分熵 $h(X)=-\int p_X\log_2 p_X$（连续） | §2.3；此 $H$/$h$ 为熵，区别于 §3.9 的隐含模式编码 $H$、状态 $h$ |
| $I(X;Y)$ | 互信息 $=H(X)+H(Y)-H(X,Y)=H(X)-H(X\mid Y)$ | §2.3–2.5；写作 $I(\cdot;\cdot)$，区别于图像观测 $I$ |
| $D_{\mathrm{KL}}(p\,\|\,q)$ | KL 散度（相对熵）$=\sum_x p_x\log_2\frac{p_x}{q_x}$（离散），$\int p\log_2\frac p q$（连续） | §3.5/§4/§5；$p\ll q$ 时有限，否则 $+\infty$ |
| $\mu$ | EMA 衰减系数 | `ema_decay=0.99`，[config.py](file:///home/simon-ma/JEPA/model/config.py) 的 `MJEPAConfig` |
| $L$ | 潜序列长度（硬对齐要求两模态同长） | `text_len = n_patches = (image_size/patch_size)^2`，随规模伸缩；冒烟 tiny/small 为 16 |
| $d$ | 潜空间维度 | `dim`，随规模伸缩；冒烟 tiny=64/small=128，大规模按 §2.2.7 的 $r=4$ 解耦（冲生成，代码 `PRESETS` 采用；$r\in[4,16]$ 可调） |
| $\mathcal{V}$ | 输出词表 | 冒烟用字符级 `CharTokenizer`（[synthetic.py](file:///home/simon-ma/JEPA/data_prepare/synthetic.py)）；大模型接现成 tokenizer（LLaDA 等，见 §2.2.7） |
| $z_0, z_1, z_t$ | 噪声、干净潜变量、时刻 $t$ 插值 | `noise`, `target`, `z_t` |
| $u_t$ | 真实速度场 | `velocity_target` |
| $W$ | 世界状态 | 概念量，本脚本不实现 |
| $I, V$ | 图像 / 视频连续观测 | 概念量，本脚本不实现 |
| $Y$ | 跨模态共享语义因子 | 概念量，可由跨模态对齐或线性探针估计 |
| $g$ | 文本量化器 $Z \mapsto \mathcal{V}^L$ | `generate` 的 argmax 解码，[decoder.py](file:///home/simon-ma/JEPA/model/decoder.py) 的 `TextDecoder` |
| $\mathbf G$ | 解码器诱导的拉回度量 $\mathbf G=J_D^\top J_D$（黎曼度量，区别于量化器 $g$） | 概念量，§2.1.1 / §2.2.6 / §3.7.1 |
| $\mathrm{verify}$ | 客观正确性判定器 $\Omega\to\{0,1\}$（硬反馈的决策过程形式） | 概念量（§4.1.8 / §5 硬反馈），外部决策程序，未内置 |
| $\mathcal{F}_t$ | 文本 $t$ 对应的潜空间纤维 | 概念量，$\mathcal{F}_t = g^{-1}(t)$ |
| $\phi, M$ | 马赛克算子与马赛克观测 $M=\phi(I)$ | 概念量（plan P2），下采样 + 分块平均，未实现 |
| $\Psi_h, H$ | 状态依赖算子、隐含模式编码 $Z'=\Psi_h(Z),\ h=H(x)$ | [operator.py](file:///home/simon-ma/JEPA/model/operator.py) 的 `PsiLayer`（已实现，含 `infer_h`） |
| $h$ | 隐含模式状态（由 $H$ 自推断，含描述/推理倾向） | [operator.py](file:///home/simon-ma/JEPA/model/operator.py) 的 `PsiLayer.infer_h`（已实现） |
| $\mathrm{id}$ | 恒等算子（$Z\to Z$ 的单位元），重建 = $D(\mathrm{id}(Z))$（式 29） | 概念量（§3.9） |
| $\Omega$ | 算子空间（$Z$ 上的自映射半群，$\mathrm{id}\in\Omega$、复合封闭，式 30） | 概念量（§3.5 / §3.9），未实现 |
| $\omega$ | 算子参数 / 指令的变换分量（$\omega\in\Omega$，$Z'=\Psi(Z,\omega)$） | 概念量（plan P5），未实现 |
| $E^I, E^V, E^A$；$R_I, R_V, R_A$ | 各模态编译器 / 解释器 | 概念量（plan P6/P7），未实现 |
| $K, e_t$ | 观测器增益、创新序列 | 概念量（plan P8），未实现 |

---

## 1.0 Lean 形式化对照（成熟结论，后续思考可略过）

本节把文中核心命题 / 公式与 [`lean-math/LeanMath`](file:///home/simon-ma/JEPA/lean-math/LeanMath) 的形式化结果对照。标为 ✅ 的 Lean theorem 已随 `lake build`（Lean 4.36.0 + mathlib）编译验证，未发现实际 `sorry`/新增 `axiom`；标为 ⚠️ 的行只表示**部分结论、限定前提或代数核心**成立，不能整行当作完整命题已证。引用时必须同时阅读该行的限定条件。完整推导、历史状态与「发现的问题」见 [lean-math/README.md](file:///home/simon-ma/JEPA/lean-math/README.md)。

| 命题 / 公式 | Lean 证明（文件 : 定理） | 状态 |
|---|---|---|
| 式 (1)–(2) 最大熵 $H(T)\le L\log_2\|\mathcal V\|$ | `InfoTheory/Entropy.lean` : `entropy_le_log_card` | ✅ 已证 |
| 式 (3) 确定性信道 $I(Z;T)=H(T)$ | `InfoTheory/InfoTheory.lean` : `mutualInformation_eq_entropy_of_deterministic` | ✅ 已证 |
| 式 (15) 链式法则 $H(T)=I(T;Y)+H(T\|Y)$ | `InfoTheory/InfoTheory.lean` : `entropy_marginalX_eq_mutualInformation_add_condEntropyYX` | ✅ 已证 |
| 命题 1（有损性，离散核心） | `InfoTheory/Lossy.lean` : `exists_collision_of_card_lt` | ✅ 单向鸽笼；「任意分辨率」措辞已收紧（README 问题 5） |
| 命题 2（失真地板，离散核心） | `InfoTheory/Lossy.lean` : `decoder_cannot_invert` | ✅ 已证 |
| 命题 3（摘要性 / 信息瓶颈存在性） | 有限确定信道：`InfoTheory/DataProcessing.lean` : `data_processing_inequality` / `condEntropyYX_coarsening` / `mutualInformation_nonneg` / `mutualInformation_le_entropy` | ⚠️ 部分形式化：有限确定信道的 DPI（信息瓶颈的代数核心）已证；连续率失真 / 信息瓶颈最优解的**存在性**属测度论范畴（式 8–12），mathlib 暂缺、无离散核心可归约，见 README 问题 4 |
| 命题 4（模态不对称） | 离散地板：`InfoTheory/Lossy.lean` : `decoder_cannot_invert`（同命题 2） | ⚠️ 半形式化：文本侧失真地板（命题 2）已证；连续通道失真→0 为率失真渐近（式 8–12，未形式化），完整不对称命题未单独形式化，见 README 问题 4 |
| 命题 5（通道不对称的中间地带，§2.7 马赛克） | — | ⚠️ prose 分析断言：连续降采样 vs 离散码本的对比，未 Lean 形式化 |
| 命题 10（软反馈创新的离散存在性核心） | `InfoTheory/Lossy.lean` : `non_injective_implies_feedback_nonzero` | ✅ 仅证：有碰撞时**存在**某个 $a$ 使 $E(g(a))\ne a$；未证“几乎处处/逐样本恒非零”或“当且仅当” |
| §3.7 结论 = 变换链不动点 | `Reasoning/FixedPoint.lean` : `stabilized_is_fixed_point` / `read_only_fixes_all` | ✅ 已证 |
| §3.7.1 收缩复合 + Neumann 级数 | `Reasoning/Contractive.lean` : `contraction_comp` / `geom_sum_one_sub` | ✅ 已证 |
| §3.7.3 仿射幺半群 + 线性递推闭式 | `Reasoning/Affine.lean` : `comp_assoc` / `iterate_eq_closedForm` | ✅ 已证 |
| §2.9 CARO：更新是仿射 ⇒ 复用结合幺半群 ⇒ 并行扫描合法 | `Encoder/AssociativeMemory.lean` : `update_is_affine` | ✅ 已证 |
| §2.9 (CARO-1) 内容可寻址读出恒等式 $S_T q=\sum_{i<T}(\prod a)g_i B(k_i,q)v_i$ | `Encoder/AssociativeMemory.lean` : `stateFrom_readout` | ✅ 已证 |
| §2.9 (CARO-2) 残差 $\rho=0\iff v_t$ 被历史精确重建 | `Encoder/AssociativeMemory.lean` : `prediction_is_content_sum` / `residual_zero_iff_reconstructed` | ✅ 已证 |
| §2.9 (CARO-4) 不动点 $S^*=(1-a)^{-1}b$ + 误差恒等式 + $a^n\to0$ 收敛 | `Encoder/AssociativeMemory.lean` : `fixedPoint_is_fixed` / `iterAff_error` / `real_pow_tendsto_zero` | ✅ 已证 |
| §2.9 反塌缩：不同输入 $b$ ⇒ 不同不动点（输入依赖） | `Encoder/AssociativeMemory.lean` : `no_collapse` | ✅ 已证 |
| §2.10 (LE-8) 回环 = 同深度前馈的权重绑定特例 ⇒ 表达力包含 (LE-9) | `Encoder/LoopedEncoder.lean` : `looped_eq_feedforward_tied` / `looped_realized_by_feedforward` | ✅ 已证 |
| §2.10 参数量：同有效深度下回环 $\le$ 前馈；$N\ge2,p>0$ 时严格省 | `Encoder/LoopedEncoder.lean` : `loop_uses_no_more_params` / `loop_uses_fewer_params` | ✅ 已证 |
| §2.10 (LE-5) 仿射迭代误差恒等式（线性推广 AssocMem） | `Encoder/LoopedEncoder.lean` : `affine_iter_error` / `mrLoop_error` | ✅ 已证 |
| §2.10 反输入塌缩：$M$ 单射 $\Rightarrow e_1\neq e_2\Rightarrow$ 不动点不同 | `Encoder/LoopedEncoder.lean` : `mrLoop_no_input_collapse` | ✅ 已证 |
| §2.10 (LE-7) 梯度衰减 $\|M^n v\|\le\|M\|^n\|v\|\le K^n\|v\|$ | `Encoder/LoopedEncoder.lean` : `gradient_decay` / `gradient_decay_with_K` | ✅ 已证 |
| §2.10 留存激活轨迹长度 $=T+1$（精确，朴素反传线性增长） | `Encoder/LoopedEncoder.lean` : `length_trajectory` | ✅ 已证 |
| §2.10 朴素激活计数定义为 $T+1$；检查点/DEQ 计数在 Lean 中直接定义为 1，故对应 Big-O 只是定义推论，不是实际算法显存验证 | `Encoder/LoopedEncoder.lean` : `baseline_memory_isBigO_T` / `checkpoint_memory_isBigO_one` / `deq_memory_isBigO_one` | ⚠️ 计数模型已证；实际检查点策略/张量显存未形式化 |
| §2.10 朴素激活计数无界（$\to\mathtt{atTop}$） | `Encoder/LoopedEncoder.lean` : `baseline_memory_unbounded` | ✅ 已证（仅上述计数模型） |
| §2.10 前向求值计数定义为 $T$、检查点求值计数定义为 $2T$，Big-O 由此定义直接得到；不是实际 kernel/FLOPs 测量 | `Encoder/LoopedEncoder.lean` : `eval_isBigO_T` / `checkpoint_eval_isBigO_T` | ⚠️ 抽象计数已证；真实算力未形式化 |
| §2.10 轨迹由 $(f,h_0,T)$ 唯一确定（相同输入给出相同轨迹）；“可由检查点重建任意激活”是其算法解释，未单独形式化重建过程 | `Encoder/LoopedEncoder.lean` : `trajectory_determined` | ✅ 代数确定性已证；重建算法未证 |
| §2.10 DEQ 极限：$\|M\|<1$ 时迭代态按范数 $\to fp$（极限只需留存不动点） | `Encoder/LoopedEncoder.lean` : `mrLoop_tendsTo_fixedPoint` | ✅ 已证 |
| §3.10 (LZR-6) 表达力三层包含：全绑定 $\subseteq$ 状态依赖回环 $\subseteq$ 全独立前馈 | `Reasoning/LoopedZReasoner.lean` : `tied_is_sdl` / `sdl_realized_by_feedforward` | ✅ 已证 |
| §3.10 参数量：$p_\Psi+p_h\le Np_\Psi$（$p_h\le(N-1)p_\Psi$）⇒ 回环省参 | `Reasoning/LoopedZReasoner.lean` : `param_loop_le_free` / `param_loop_lt_free` | ✅ 已证 |
| §3.10 反算子塌缩（模式分离）：固定 $M$ 下 $b_1\neq b_2\Rightarrow$ 不动点不同 | `Reasoning/LoopedZReasoner.lean` : `fixedPoint_diff_b_diff_fp` | ✅ 已证 |
| §3.10 (LZR-5) Neumann 级数极限 $|a|<1\Rightarrow\sum_{i<k}a^i\to(1-a)^{-1}$（BPTT vs DEQ，式 34） | `Reasoning/LoopedZReasoner.lean` : `geometric_series_limit` | ✅ 已证 |
| §3.10 收缩约束代价：$K>1$ 时膨胀算子迭代 $\|K^n x_0\|\to\infty$（不动点不可达） | `Reasoning/LoopedZReasoner.lean` : `expanding_diverges` | ✅ 已证 |
| §3.10 串行深度：`scanDepth(2T)=scanDepth(T)+1`、`unrolledDepth(2T)=2·unrolledDepth(T)`、`scanDepth≤n`；另只证 `scanDepth=O(n)`，未形式化 `Θ(log n)` | `Reasoning/LoopedZReasoner.lean` : `scanDepth_double` / `unrolled_double` / `scanDepth_le_unrolled` / `scanDepth_isBigO_unrolled` | ⚠️ 递推恒等式已证；对数渐近阶与真实 GPU 墙钟未完整形式化 |
| §3.10 DEQ 极限：$\|M\|<1$ 时从任意初值迭代 $\to$ 不动点（推广 §2.10，初值任意） | `Reasoning/LoopedZReasoner.lean` : `reasoner_tendsTo_fixedPoint` | ✅ 已证 |
| §2.10 非线性块表达力 / 「同参更深」泛化 / DEQ 数值稳定 / 墙钟访存 | — | ⚠️ 设计分析，非 Lean 可形式化，见 §2.10.7 与 README |
| §2.12 命题 D（理想联合 MSE）：`splitJointMse=0 < sharedOnlyJointMse=vS` 且 `< mixedJointMse=r_mix>0`；另保留误差分量定理 | `Encoder/SharedPrivateSplit.lean` : `split_joint_mse_strictly_dominates_both_extremes` / `split_dominates_both_extremes` / `sharedOnly_jointMse_eq` / `mixed_jointMse_eq` / `split_jointMse_eq` | ✅ 已证（精确恢复 S、等权 MSE 的理想模型） |
| §2.13 命题 C/N/B：单项式交叉与 preset、固定线性映射不能实现内容交换、局部 reach 复合/深度下界 | `Encoder/BackboneArchitecture.lean` : `crossover_attn_eq_ssm_iff` / `crossover_presets` / `no_linear_map_matches_content_swap` / `reach_comp` / `reach_pow` / `local_depth_lower_bound` | ✅ 代数核心已证；完整成本、attention 必要性和最优 depth 经验结论未证 |
| 命题 11（重建 $L_0$ vs 生成 $L_{\ge1}$） | `Reasoning/Semigroup.lean` : `generation_iff_not_reconstruction` / `generation_iff_moves_some_point` | ✅ 已证 |
| 命题 7 / 8 / 9（设计 / 诊断断言） | — | ⚠️ 非可形式化定理，见 README 问题 7 |
| 命题 6（交叉掩码防坍缩，§3.2） | — | ⚠️ 设计断言：训练动力学断言（梯度拽回非平凡），非可形式化定理，同命题 7/8/9，见 README 问题 7 |
| §3.7.3 谱夹层 vs §3.7.1 $\rho<1$ | `Reasoning/SpectralSandwich.lean` : `sandwich_strictly_stronger_than_rho_lt_one` / `sandwich_implies_contracting` / `contracting_implies_iterates_tendsto_zero` / `exists_contracting_not_sandwich` | ✅ 已证（谱夹层严格强于 $\rho<1$，见 README 问题 6） |
| §3.7.4 命题 0：ZOH 离散化 $\bar A_i=e^{\Delta_i A_i}$，$A_i<0\land\Delta_i>0\Rightarrow 0<\bar A_i<1$（仅逐点区间；时变扫描的一致收敛仍需统一 $\bar A_i\le1-\gamma<1$，下界 $>0$ 非单步归零） | `Reasoning/SelectiveScanSpectral.lean` : `zohCoeff_in_unit_interval` | ✅ 已证（换主干 SSM 实现为 mamba_ssm 前的门禁，无 sorry / 无新增公理） |
| §3.7.4 命题 1：$\Delta_i\in[\Delta_{\min},\Delta_{\max}]$（$\Delta_{\min}>0$）、$A_i\in[A_{\min},A_{\max}]$（$A_{\max}<0$）⇒ 指数 $\Delta_i A_i\in[\Delta_{\max}A_{\min},\Delta_{\min}A_{\max}]$；选 $\delta,\gamma$ 使 $e^{\Delta_{\max}A_{\min}}>\delta$、$e^{\Delta_{\min}A_{\max}}<1-\gamma$ ⇒ $\bar A$ 满足 `SpectralSandwich.sandwich`（谱夹层上下界同时夹） | `Reasoning/SelectiveScanSpectral.lean` : `zohVec_exp_bounds` / `zohVec_sandwich` | ✅ 已证 |
| §3.7.4 命题 2：上界 $\bar A_i\le 1-\gamma$（$0<\gamma\le1$）⇒ `SpectralSandwich.contracting`（$\rho<1$，齐次前缀积→0，收敛契约；上界单独足够收敛，下界 $\delta$ 另责反单步塌缩） | `Reasoning/SelectiveScanSpectral.lean` : `zohVec_upper_bound_implies_contracting` | ✅ 已证 |
| §3.7.4 命题 3：退化等价——$\Delta,A$ 输入无关（常数）⇒ $\bar A$ 逐维为同一常数 $c\in(0,1)$，匹配 `SSMBlock.make_contractive_a` 的逐维常数 $a\in(\delta,1-\gamma)$；且任意 $a\in(0,1)$ 都可由某组 $(\Delta_0>0,A_0<0)$ 经 ZOH 精确还原（满射性）⇒ 只证明单系数满射与常数退化，不证明完整 SSMBlock 逐字等价或全部行为包含 | `Reasoning/SelectiveScanSpectral.lean` : `zoh_constant_degeneration` / `exists_zoh_realizes` | ✅ 系数命题已证；完整后端等价未证 |
| §2.9 复杂度 $O(\cdot)$ 表 / 「超越 Mamba」经验断言 | — | ⚠️ 设计分析，非 Lean 可形式化（复杂度未机械化），见 §2.9.6 与 README 问题 10 |
| §3.4.2 引理 1 / 定理 1：在固定非零回归系数 $x$、目标逐步漂移 $\ge\delta>0$ 的条件下，仿射回归最优解追踪目标且非 Cauchy | `Reasoning/Curriculum.lean` : `minimizer_tracks_target` / `minimizer_drift_lower_bound` / `minimizer_not_cauchy_of_target_drifts` / `not_cauchy_of_step_ge_eps` | ✅ 已证（非一般随机梯度收敛定理） |
| §3.4.2 实例化：固定 $a,z,z_0,k\ne0$ 时，$\Psi$ 改端 / Flow / $\rho$ 记忆的标量回归目标追踪上游表征；$\Psi$ 有非 Cauchy 推论，Flow 有目标漂移传递定理 | `Reasoning/Curriculum.lean` : `psi_change_side_tracks_target` / `psi_change_not_cauchy_of_target_drifts` / `flow_target_tracks_encoder` / `flow_target_drifts_of_encoder_drifts` / `rho_memory_tracks_feature` | ⚠️ 代数追踪已证；$\rho$ 的“收敛要求平稳输入”原 `True` 占位已删除，完整移动目标收敛论未证 |
| §3.4.2 定理 5：`stage_chain_well_posedness` 只证一对相邻阶段在等距追踪下的非 Cauchy；`psi_change_noncauchy_under_target_drift`（旧名 `four_stage_chain...`）只证 Ψ 单阶段 | `Reasoning/Curriculum.lean` : `stage_chain_well_posedness` / `psi_change_noncauchy_under_target_drift` | ⚠️ 非完整 S1→S2→S3→S4 链；“任一上游非平稳⟹所有下游不适定”未证 |
| §3.4.2 指标动态门控安全性质：不误推进（非平稳 ⟹ 不进 S3）+ 前进性（到回退上界强制推进）+ 充要刻画 | `Reasoning/CurriculumDynamicGating.lean` : `no_advance_when_nonstationary` / `eventually_advances` / `not_advance_iff_nonstationary_and_before_max` | ✅ 已证 |
| §3.4.2 合成门控（质心漂移 ∧ M̄ Δ 尺度平稳）：更严（合成推进⟹基础推进，只延迟不误推进）+ 不误推进 + 前进性 + Δ≡0 回退等价 | `Reasoning/CurriculumDynamicGating.lean` : `combined_stricter_than_base` / `combined_no_advance_when_nonstationary` / `combined_eventually_advances` / `combined_reduces_to_base_when_delta_zero` | ✅ 已证 |
| §3.4.2 $\varepsilon$ 阈值 / 滑窗 $w$ / $t_{\max}$ 回退上界 / 抗塌缩就绪阈值的**具体取值** | — | ⚠️ 设计断言：门控**规则**的安全性质已证（上一行），但阈值取值依赖表征尺度与 batch 噪声，由 tiny/CPU 冒烟标定，非可形式化定理，见 §3.4.2 与 README 问题 14 |
| §3.11 慢/快谱分离：持久性 $a^k$ 随 $a$ 单调；快特征 $a\in[0,1)$ 衰减到 $0$；快慢比 $(a/b)^k\to0$ | `Reasoning/TemporalHierarchy.lean` : `persistence_mono` / `fast_decay` / `fast_slow_ratio` | ✅ 已证 |
| §3.11 跨步 = 算子幂（加法性）：$M^{a+b}=M^a\circ M^b$（层次可组合） | `Reasoning/TemporalHierarchy.lean` : `powL_add` | ✅ 已证 |
| §3.11 跨步保收缩：严格收缩 $f$ 的 $n$ 次迭代仍是严格收缩（常数 $K^n<1$） | `Reasoning/TemporalHierarchy.lean` : `lipschitz_iterate` / `iterate_still_contracting` | ✅ 已证 |
| §3.11 几何级数伸缩恒等式：$(id-M)\circ(\Sigma_{i<s}M^i)=id-M^s$ | `Reasoning/TemporalHierarchy.lean` : `geom_series_telescope` | ✅ 已证 |
| §3.11 不动点跨步不变性：基层不动点 $z$（$Mz+b=z$）也是任意 stride $s$ 粗算子的不动点 | `Reasoning/TemporalHierarchy.lean` : `fixedPoint_stride_invariant` | ✅ 已证 |
| §3.11 速率-分辨率权衡：$K\in[0,1]$ 时 $K^s\le K$（$s\ge1$，越粗收敛越快） | `Reasoning/TemporalHierarchy.lean` : `rate_mono_stride` | ✅ 已证 |
| §3.11 跨步幂乘法性：$(K^s)^n=K^{s\cdot n}$（残余只依赖总 horizon $s\cdot n$） | `Reasoning/TemporalHierarchy.lean` : `pow_mul_stride` | ✅ 已证 |
| §3.11 残余随总 horizon 单调递减：$H\le H'\Rightarrow K^{H'}\le K^H$ | `Reasoning/TemporalHierarchy.lean` : `residual_horizon_mono` | ✅ 已证 |
| §3.11 迭代次数随 stride 单调递减：$s\le s'\Rightarrow K^{s'\cdot n}\le K^{s\cdot n}$ | `Reasoning/TemporalHierarchy.lean` : `coarse_iterations_mono` | ✅ 已证 |
| §3.12 序列输入递推闭式：$Z^{(t)}=M^t Z^{(0)}+\Sigma_{i<t}M^{t-1-i}x_i$（Z 隐式时间轴） | `Reasoning/TemporalHierarchy.lean` : `iterateSeq_eq_closedForm` | ✅ 已证 |
| §3.13 慢特征保护抬升留存：$0\le a_s\le a_s'\Rightarrow a_s^k\le a_s'^k$（长程记忆下界逐点抬升） | `Reasoning/TemporalHierarchy.lean` : `slow_retention_lifted` | ✅ 已证 |
| §3.13 保护后仍收缩：$a_s'\in[0,1)$ 时 $a_s'^k<1$（$k>0$，只保 ρ<1；谱夹层上界 $a_s'<1-\gamma$ 需另验） | `Reasoning/TemporalHierarchy.lean` : `protected_slow_still_contracting` | ✅ 已证 |
| §3.13 保护拉大慢快留存差距：$a_s^k-a_f^k\le a_s'^k-a_f^k$（分离强化） | `Reasoning/TemporalHierarchy.lean` : `slow_fast_gap_widened` | ✅ 已证 |
| §3.13 自反馈修正随 horizon 衰减：$a_f\in[0,1)$ 时 $a_f^k\to0$（短期局部化） | `Reasoning/TemporalHierarchy.lean` : `feedback_correction_decays` | ✅ 已证 |
| §3.13 门控自反馈不扰动慢特征：$\Pi_f(\Pi_s z)=0\Rightarrow (C\circ\Pi_f)(\Pi_s z)=0$ | `Reasoning/TemporalHierarchy.lean` : `feedback_spares_slow` | ✅ 已证 |
| §3.14 ZHierarchy 对角门控逐点独立：第 $i$ 维输出只依赖第 $i$ 维输入（GPU 并行，无跨维依赖） | `Reasoning/TemporalHierarchy.lean` : `diagGate_pointwise` | ✅ 已证 |
| §3.14 ZHierarchy 门控复合 = 逐维权重相乘：$\operatorname{diag}(p)\circ\operatorname{diag}(q)=\operatorname{diag}(p\cdot q)$（可合并） | `Reasoning/TemporalHierarchy.lean` : `diagGate_comp` | ✅ 已证 |
| §3.14 ZHierarchy 门控逐维放过：$p_i=0\Rightarrow(\operatorname{diag}(p)z)_i=0$（推广 feedback_spares_slow） | `Reasoning/TemporalHierarchy.lean` : `diagGate_zero_dim` | ✅ 已证 |
| §3.14 ZHierarchy 软门控逐维单调：$p_i\le q_i$、$0\le z_i$ ⟹ $(\operatorname{diag}(p)z)_i\le(\operatorname{diag}(q)z)_i$ | `Reasoning/TemporalHierarchy.lean` : `diagGate_mono` | ✅ 已证 |
| §3.14 ZHierarchy 软门控不破坏收缩：$a\in[0,1)$、$p\in[0,1]$ ⟹ $pa\in[0,1)$ | `Reasoning/TemporalHierarchy.lean` : `soft_gate_preserves_contraction` | ✅ 已证 |
| §3.14 ZHierarchy 门控保持谱夹层上界：$0\le a<u$、$p\le1$ ⟹ $pa<u$（$u=1-\gamma$） | `Reasoning/TemporalHierarchy.lean` : `gate_preserves_upper_bound` | ✅ 已证 |
| §3.14 ZHierarchy 门控保持谱夹层下界充要条件：$0<\delta\le a$ 时 $\delta<pa\iff\delta/a<p$ | `Reasoning/TemporalHierarchy.lean` : `gate_preserves_lower_bound` | ✅ 已证 |
| §2.2.4(d) 冻结初始化锚点：EMA 唯一不动点=目标值（目标塌缩⟹教师必跟塌缩）；μ=1 时锚点静止不漂移 | `AntiCollapse/SecondOrder/JEPAAntiCollapse.lean` : `ema_fixedPoint_unique` / `frozen_anchor_stationary` / `ema_iterate_closedForm` | ✅ 已证 |
| §2.2.4(b) 分布正则：VICReg hinge 在 σ≥1 饱和为 0；高斯 $(σ²-1)²$ 零集（σ≥0）={σ=1}、严格更强、连续（不引入量化） | `AntiCollapse/SecondOrder/JEPAAntiCollapse.lean` : `gaussPenalty_eq_zero_iff` / `gauss_strictly_stronger` / `varPenalty_saturated` / `gaussPenalty_continuous` | ✅ 已证 |
| §2.2.8 冗余链 1（同空间）：gauss=0 ⟹ var=0，但 var=0 ⇏ gauss=0（witness σ=2：var=0、gauss≠0）⟹ 对齐空间 `align_gauss` 已隐含 `align_var` 的零集约束，最优处 `align_var` 冗余 | `AntiCollapse/SecondOrder/AntiCollapseRedundancy.lean` : `gaussLoss_zero_implies_varianceLoss_zero` / `var_not_imply_gauss_witness` | ✅ 已证 |
| §2.2.4(b)(b′)(c) 等价：gauss=0 ∧ cov=0 ⟺ C=I（各向同性协方差），且 ⟹ var=0；「对角全 1 + 非对角全 0」精确刻画各向同性 | `AntiCollapse/SecondOrder/AntiCollapseRedundancy.lean` : `gauss_cov_zero_iff_isotropic` / `isotropic_implies_all_zero` / `isotropic_implies_var_zero` | ✅ 已证 |
| §2.2.8 不可过度简化（防误删）：gauss ⇏ cov（witness C=[[1,1],[1,1]]）、cov ⇏ gauss/var（witness 常数塌缩 C=0）⟹ gauss 管对角、cov 管非对角，互补不可互替 | `AntiCollapse/SecondOrder/AntiCollapseRedundancy.lean` : `gauss_not_imply_cov_witness` / `cov_not_imply_gauss_witness` | ✅ 已证 |
| §2.2.8/§2.2.9 score_anchor 主正则：$\mathcal N(0,I)$ 协方差为 I ⟹ 同空间 var/gauss/cov 全归零；score_anchor 收敛后蕴含全部二阶正则，var/cov/gauss 为其二阶近似与 score 头冷启动最初几步的早期兜底 | `AntiCollapse/SecondOrder/AntiCollapseRedundancy.lean` : `score_anchor_target_subsumes_second_order` | ✅ 已证 |
| §2.2.8.1 编码器初始化退化（B″）诊断：余弦主引理 $\cos(u,v)\ge 1-\|u-v\|^2/(2\|u\|\|v\|)$ 统一三条根因——① patch_embed 非零 bias 给所有 patch 加输入无关常数，差分与 bias 无关但范数被其主导 ⇒ 余弦→1；② 深层残差激活范数爆炸、差分有界 ⇒ 余弦→1；③ CLS 结构饥饿；证伪 warmup 假说（align_w≈0.02 时 align_gauss 仍钉 ~0.99），评估去 CLS + token 池化读出方向 | `AntiCollapse/SecondOrder/InitCollapse.lean` : `cosine_lower_bound` / `bias_preserves_differences` / `bias_inflates_cosine` / `residual_norm_growth` / `bounded_diff_large_norm_collapse` | ✅ 已证 |
| §2.2.8.2 `align_gauss` 钉死 0.9x 的代数根因：gauss 在塌缩点 σ=0 导数=0 ⟹ 总损失 L=αA+βG 在 0 处导数=αA'(0)，与反塌缩权重 β 无关（解释 fix7 权重×2.5 无效）；A'(0)<0 ⟹ σ=0 是右侧严格局部极小（低位锁死）；var 在 0 处导数=−1≠0 但需 β≈1560α 追平不现实；余弦对齐对正缩放不变（归一化解耦使 A 对幅度分量不敏感，是更根本修复路径） | `AntiCollapse/SecondOrder/LowVarianceEquilibrium.lean` : `totalLoss_deriv_at_collapse` / `collapse_is_descent_direction` / `local_min_right_of_collapse` / `varPenalty_deriv_at_collapse` / `var_needs_huge_weight` / `cosineAlignLoss_scale_invariant` | ✅ 已证 |
| §2.2.8.3 反塌缩逃逸损失（onset-gated hinge：$\mathcal L_{\mathrm{esc}}=w\,\lambda\,\mathbb E_j\mathrm{relu}(\tau-\sigma_j)$）：P_esc.1 作为 $\sigma$ 的一元函数在 $\sigma=0$ 处右导数 $=-w\lambda\neq0$（**不是 $dL/dX$ 或编码器梯度非零的证明**）+ P_esc.2 健康点 $\sigma\ge\tau$ ⇒ 损失与一元导数恒 $0$ + P_esc.3 $\lambda=0$ 或 $w=0$ ⇒ 旁路惰性；聚合：$w>0\wedge\lambda>0\wedge\tau>0$ 时 $\mathcal L_{\mathrm{esc}}=0\Leftrightarrow\forall j,\sigma_j\ge\tau$，全塌缩 $\sigma\equiv0$ 时严格为正 | `AntiCollapse/SecondOrder/EscapeLoss.lean` : `escape_deriv_at_collapse` / `escape_deriv_neg_at_collapse` / `escape_zero_when_healthy` / `escape_deriv_zero_when_healthy` / `escape_inert_when_gate_off` / `escape_inert_when_weight_off` / `escapeMean_zero_iff_healthy` / `escapeMean_positive_at_collapse` | ✅ 已证 |
| §2.2.1 块掩码：块内部位置无抄捷径；孤立掩码有抄捷径（逐位置 Bernoulli 正概率产生） | `AntiCollapse/SecondOrder/JEPAAntiCollapse.lean` : `block_interior_no_shortcut` / `singleton_has_shortcut` | ✅ 已证 |
| §3.4 DINO centering：居中平移等变（保留相对差异）、把常数塌缩方向精确映到 0 | `AntiCollapse/SecondOrder/JEPAAntiCollapse.lean` : `centered_preserves_differences` / `centered_constant_is_zero` | ✅ 已证 |
| §3.4 DINOv3 Gram-anchoring：塌缩学生 Gram=全 1（秩 1）；非塌缩 teacher 差异>0，损失>0 推开塌缩 | `AntiCollapse/SecondOrder/JEPAAntiCollapse.lean` : `collapsed_gram_is_ones` / `gram_anchor_excludes_collapse` | ✅ 已证 |
| §2.2.9 EBReg 速度-分数对偶：OT 直线路径下 (1-t)·s = t·u - z_t（两边 = -z₀）；u=(z_t+(1-t)s)/t、s=(t·u-z_t)/(1-t)（Flow 速度场 ⟺ score 场仿射等价） | `AntiCollapse/SecondOrder/EBReg.lean` : `velocity_score_duality` / `velocity_from_score` / `score_from_velocity` | ✅ 已证 |
| §2.2.9 EBReg 高斯 score 锚：N(0,I) 的 score = -z，锚损失 (s+z)² 在高斯 score 处=0、塌缩 score（s=0）在非原点处>0 | `AntiCollapse/SecondOrder/EBReg.lean` : `gauss_score_anchor_zero` / `collapse_score_anchor_pos_of_ne_zero` | ✅ 已证 |
| §2.2.9 EBReg/IConE 均匀性塌缩惩罚：塌缩⟹两两距离=0；存在不同样本⟹两两距离平方和>0（多样性构造排除塌缩） | `AntiCollapse/SecondOrder/EBReg.lean` : `constant_implies_zero_dist` / `distinct_pair_implies_pos_dist` | ✅ 已证 |
| §2.2.9 IConE anchor 表塌缩排除：表塌缩⟹多样性距离=0；存在不同实例⟹>0；instance 表参数 n·d 严格大于无参数均匀性 | `AntiCollapse/SecondOrder/IConE.lean` : `collapsed_implies_zero_diversity` / `distinct_anchor_implies_pos_diversity` / `anchor_table_params_gt_uniformity` | ✅ 已证 |
| §2.2.9 全协方差升级：Bures-Wasserstein 协方差匹配 d_B(Σ,I)²=Σ(√λ_i-1)² 正定度量、等号⟺Σ=I、塌缩(λ_i=0)时惩罚**值**≥1（损失值有界；√λ 的导数在 λ→0⁺ 时无界，不能称“梯度有界”）；log-det 惩罚全1时=0、下界 d-tr(λ)（λ→0 无界防低秩），但**零集不唯一**：`(2,1/2)` 也为 0 | `AntiCollapse/SecondOrder/CovarianceReg.lean` : `bures_penalty_nonneg` / `bures_penalty_zero_iff_identity` / `bures_penalty_collapse` / `logdet_penalty_identity` / `logdet_zero_not_imply_all_one` / `logdet_penalty_ge_trace_gap` | ✅ 已证（含 log-det 零点唯一性的否定反例） |
| §2.2.9 Wang-Isola 均匀性框架：均匀性损失 L_unif=log(Σexp(-t‖z_i-z_j‖²)/n²) 塌缩时=0（最大值）、非塌缩时<0（严格分离）；对齐损失塌缩时=0（对齐单独无法检测塌缩，均匀性不可省） | `AntiCollapse/SecondOrder/Uniformity.lean` : `unifLoss_constant_zero` / `unifLoss_nonconstant_neg` / `align_loss_collapse_zero` | ✅ 已证 |
| §2.2.10 一般反塌缩机制（谱势族）：谱势 $\rho$ 满足非负 / 唯一零点在 $1$ / $\rho(0)>0$ / 连续 ⇒ 一般损失 $L_\rho=\sum_i\rho(\lambda_i)$ 非负、$L_\rho=0\iff$ 谱全 $1$（各向同性满秩）、塌缩（$\exists\lambda_i=0$）$\Rightarrow L_\rho\ge\rho(0)>0$；Bures $(\sqrt s-1)^2$ 与谱高斯 $(s-1)^2$ 是实例还原；`gaussSpectralρ_hasDerivAt_collapse` 只证 $\rho'(0)=-2$，`covMatrix_constant_path_hasDerivAt_zero` 另证精确常数批上 $dC/dt=0$，故不能推出 $dL/dX\ne0$；主桥接：**在 Lean 的总体协方差 $C=X_c^\top X_c/n$、$n\ne0,d\ne0$ 且给定可对角化谱的理想有限 batch 模型中**，$L_\rho=0\iff C=I\iff$ gauss$=0\land$cov$=0\Rightarrow$ var$=0$；当前谱实现已改为 $C/n$ 且不预加 $\varepsilon I$，均值版零集另见 `meanGaussSpectralPenalty_zero_iff_isotropic`；训练动力学不在该定理内 | `AntiCollapse/Spectral/SpectralAntiCollapse.lean` : `spectralPenalty_zero_iff_isotropic` / `spectralPenalty_collapse_strict_pos` / `spectralPenalty_full_collapse` / `bures_eq_spectralPenalty` / `gaussSpectralPenalty_zero_iff_isotropic` / `diagonalizable_matrix_eq_one_iff_spectrum_isotropic` / `spectralPenalty_zero_iff_gauss_cov_zero` / `spectralPenalty_zero_implies_all_second_order_zero` / `covMatrix_constant_add_smul_eq_sq` / `covMatrix_constant_path_hasDerivAt_zero` / `spectral_covariance_chain_has_zero_derivative_at_constant_batch` | ✅ 已证（零集限理想口径；编码器梯度未证） |
| §2.2.11 反塌缩分类、谱势族可替代性边界与广义谱势族 GSP：分类沿「作用对象/统计阶数/目标集/所防塌缩类型」四轴；在理想总体协方差口径下，谱高斯可替代 var/gauss/cov，Bures 可精确还原；**log-det 因零集不唯一不能称为等价**；谱势族不能替代全分布匹配 / 算子谱夹层 / 锚点 / 结构（有限 batch witness）；GSP 把谱势族（点目标 $\{1\}$）与算子夹层（区间目标 $[\delta,1-\gamma]$）统一为特例（`pointTarget` / `intervalPotential`），两实例零集互不蕴含 ⇒ GSP 为真推广；连续 $\varphi$ 保 $Z$ 连续、GPU 仅一次 eigvalsh | `AntiCollapse/Spectral/GeneralizedSpectralAntiCollapse.lean` : `gen_zero_iff_all_healthy` / `gen_collapse_strict_pos` / `pointTarget_eq_spectral` / `interval_zero_not_point_zero` / `point_zero_not_interval_zero` / `spectral_family_cannot_substitute_higher_moment` / `witness_isotropic` / `witness_kurtosis_pos` | ✅ 已证 |
| §2.2.12 从二阶谱到全分布（核技巧 / 核均值嵌入 / MMD）：线性核 Gram 与协方差非零谱相同（Sylvester；完整谱需处理零谱重数），其线性谱统计只到二阶；换非线性特征核（Gaussian RBF，特征核 ⇒ 均值嵌入单射 ⇒ 匹配核均值 = 匹配全分布，Bochner+Fourier 唯一性为 prose）；MMD² 为核 Gram 上纯二次型，GPU 友善（一次 matmul + 逐元素 exp，无需 SVD）、连续核保 $Z$ 连续。Lean 核心：线性核 MMD 只看均值（≤1 阶）；存在均值与方差都相同（=0/1）但 Gaussian 核 MMD²>0 的 witness——核机制严格强于二阶，闭式经 Bernoulli 有理界归约到 `norm_num` | `AntiCollapse/Kernel/KernelFullDistribution.lean` : `mmd2_lin_eq_mean_dist_sq` / `mmd2_self_zero` / `witness_equal_second_order` / `witnessX_variance_one` / `witnessY_variance_one` / `witness_mmd2_closed_form` / `equal_second_order_but_gaussian_mmd2_pos` | ✅ 已证 |
| §2.2.10.3 均值谱损失：`meanSpectralPenalty = spectralPenalty/d`（$d>0$）不改变零集，`meanGaussSpectralPenalty_zero_iff_isotropic` 对应当前 `pen.mean()`；当前实现使用总体 $C/n$、不预加 epsI | `SpectralAntiCollapse.meanSpectralPenalty_zero_iff_isotropic` / `meanGaussSpectralPenalty_zero_iff_isotropic` | ✅ 已证（2026-12-04） |
| §2.2.10.3 协方差口径与精确塌缩梯度：`sampleCovMatrix` 与总体协方差只差 $n/(n-1)$（$n>1$），样本协方差为 $I$ 时总体为 $(n-1)/n I$；$X$ 精确中心化到 0 时 $C(X+tV)=t^2C(V)$，故任意固定矩阵权重与 $C$ 的双有限和在 $t=0$ 的导数为 0 | `AntiCollapse/SecondOrder/AntiCollapseRedundancy.lean` : `sampleCovMatrix_eq_ratio_mul_population` / `populationCov_eq_scale_of_sampleCov_id` / `covMatrix_constant_add_smul_eq_sq` / `covMatrix_constant_path_hasDerivAt_zero` / `SpectralAntiCollapse.spectral_covariance_chain_has_zero_derivative_at_constant_batch` | ✅ 已证；不是完整特征值/编码器参数梯度，也不改变当前代码 |
| §2.2.13 从二阶谱到全分布谱（核 Gram 谱势族）：把**同一个**谱势 $\rho$（`SpectralPotential`）从协方差谱搬到中心化核 Gram $K_c=(I-J)K(I-J)$ 的谱上，得 $L_\rho^k=\sum_i\rho(\lambda_i(K_c^k/n))$；线性核时机器验证恢复二阶非零谱/迹（完整谱损失相等另需处理零谱重数）——迹层面 $\operatorname{tr}(K_c^{\text{lin}})=n\cdot\operatorname{Var}$（一般 $n$），特征多项式层面 Sylvester `charpoly_mul_comm'` 给出 $A_cA_c^\top$ 与 $A_c^\top A_c$ 非零谱相同（一般 $d$）；现有 witness 只证明二阶归一化线性核迹相同、**未归一化** Gaussian 核迹不同；`witnessX6_Y_same_mean_variance` / `witness_normalized_gauss_trace_Y_lt_X6` 给出同 n=6 的归一化迹比较，但仍未计算具体合法 ρ 的谱损失，故“核谱势族严格强于二阶”**尚未由 Lean 证明**（MMD 的严格强弱另由 §2.2.12 支持）；谱势只依赖谱多重集（置换不变）；GPU 与 GSP 同路径（一次 matmul + 逐元素 op + 一次 eigvalsh），连续核保 $Z$ 连续 | `AntiCollapse/Kernel/KernelSpectralPotential.lean` : `kernelGram` / `centeredKernelGram` / `kernelGramTrace` / `kernelGramTrace_eq` / `linear_kernel_trace_eq_n_variance` / `linear_gram_covariance_charpoly_same_nonzero` / `kernelSpectralPenalty` / `kernelSpectralPenalty_permutation_invariant` / `witness_second_order_trace_equal` / `witness_gauss_trace_X` / `witness_gauss_trace_Y` / `exp_bound_for_trace` / `witness_gauss_trace_X_lt_Y` / `witness_kernel_spectral_trace_distinction` / `witnessX6_Y_same_mean_variance` / `witness_gauss_trace_Y_lt_X6` / `witness_normalized_gauss_trace_Y_lt_X6` / `witness_second_order_trace_X6_Y_equal` | ⚠️ 迹与 Sylvester 恒等式已证；“核谱势严格更强”未证 |
| §3.15 定理 A：无限 $Z$ 上有限像算子必非单射（Kind 1 瓶颈 = 量化，命题 1 的算子内推广） | `Reasoning/DiscreteOperator.lean` : `finite_image_noninjective_of_infinite` | ✅ 已证 |
| §3.15 定理 B：有限模式开关复合封闭 + 含恒等 ⇒ 构成 $\Omega$ 子幺半群（式 30） | `Reasoning/DiscreteOperator.lean` : `comp_apply` / `comp_finite` / `idOp_finite` | ✅ 已证 |
| §3.15 定理 C：分支单射 ⇒ 模式开关胞内不碰撞（无量化瓶颈） | `Reasoning/DiscreteOperator.lean` : `injective_on_cells` | ✅ 已证 |
| §3.15 定理 D：有限个连续映射的加权和仍连续（只证连续；状态依赖权重的收缩性需另证，温度恢复硬开关需唯一最大 logit） | `Reasoning/DiscreteOperator.lean` : `soft_mixture_continuous` | ✅ 已证 |
| §3.15 定理 E：Lipschitz（含收缩）必连续 ⇒ 硬开关不连续 ⇒ 非 Lipschitz ⇒ 非全局收缩 | `Reasoning/DiscreteOperator.lean` : `lipschitz_implies_continuous` / `discontinuous_not_lipschitz` | ✅ 已证 |
| §3.15 见证：`hardSwitch` 像无限（非瓶颈）但在 0 处不连续（Kind 2 活例子） | `Reasoning/DiscreteOperator.lean` : `hardSwitch_not_finite_image` / `hardSwitch_not_continuous` | ✅ 已证 |
| §3.15 胞内 Banach 不动点（胞前向不变 + 胞完备 + 分支收缩 ⇒ 胞内**存在**不动点；唯一性未写入当前 theorem；连续选择子版本不适用一般硬开关） | `Reasoning/CellBanach.lean` : `cell_fixedPoint_of_continuous_sel` / `isComplete_cell_of_continuous_sel` / `edist_cell_step_ne_top` | ✅ 已证 |
| §3.16 命题 0：LTC ODE 离散化 $\lambda=1-e^{-\Delta t/\tau}\in(0,1)$（仅逐点区间；$\delta$ 与 $1-\gamma$ 的一致界需另设，不能称自动落完整谱夹层） | `Reasoning/LiquidTransient.lean` : `liquidFactor_in_unit_interval` / `contractionCoeff_in_unit_interval` | ✅ 已证 |
| §3.16 命题 1：变系数仿射递推闭式（推广 §3.12，恒定 $M$ 为特例） | `Reasoning/LiquidTransient.lean` : `iterateVary_eq_closedForm` / `varying_reduces_to_constant` | ✅ 已证 |
| §3.16 命题 2：一致上界 $0\le\alpha_t\le c<1$ ⇒ **齐次**前缀积 $\to0$（无需恒定 $\alpha$；不含时变输入下完整仿射轨迹收敛；$\lambda=1-\alpha$ 的区间需换算） | `Reasoning/LiquidTransient.lean` : `product_tendsto_zero_of_pointwise_upper_bound` | ✅ 已证 |
| §3.16 命题 3：逐点下界 $\alpha_i\ge\delta>0$ ⇒ 单步单射（反单步塌缩，`make_contractive_a` 下界的逐时版） | `Reasoning/LiquidTransient.lean` : `liquidStep_injective_of_nonzero` / `nonzero_of_lower_bound` | ✅ 已证 |
| §3.16 命题 4：液态映射 $F(z)=(1-\lambda)z+\lambda f(z)$ Lipschitz 常数 $=(1-\lambda)+\lambda L_f$；$\lambda>0\land L_f<1$ ⇒ 严格收缩 | `Reasoning/LiquidTransient.lean` : `liquid_map_lipschitz` / `liquid_map_strictly_contracting` | ✅ 已证 |
| §3.16 命题 5：液态瞬态段 $\circ$ 恒定 $M$ 渐近段仍收缩（复用 `Contractive.contraction_comp_contracting`） | `Reasoning/LiquidTransient.lean` : `transient_asymptotic_composition` | ✅ 已证 |
| §3.16 状态依赖 $\lambda_t(Z)$ 破坏 PSCO 结合律扫描（退化为串行，无加速） | — | ⚠️ prose 死胡同标注，未 Lean 形式化（边界诚实） |
| §3.6 / §5 流式反馈（滚动不动点重规划）：标量仿射骨架中，若 $0\le a_n\le\rho<1$、$|b_n|\le B$，则切换轨迹一致有界；若当前状态与目标不动点均在半径 $M$ 球内且 $a\le\rho$，驻留 $N$ 步残差 $\le\rho^N 2M$；`exists_dwell` 还要求 $0<\varepsilon<2M$。未把 `exists_dwell` 与 `dwell_precision` 组合成任意反馈序列的完整追踪定理，也未覆盖非线性/多维情形 | `Reasoning/StreamingFeedback.lean` : `switched_bounded` / `dwell_precision` / `exists_dwell` / `iterAff_residual` | ✅ 已证 |
| §2.6 token 层 $\rho$ 残差压缩与自适应码率：$\rho=\|v-p\|^2$ 非负 / $\rho=0\Leftrightarrow$ 重建 / 正交能量分解；keep 与平均码率 $R$ 关于 $z$/$\rho$ 单调；KKT 充分性 + 对偶超梯度 + 投影更新不动点 $\Rightarrow$ 互补松弛（自适应 $\lambda$ 命中率失真最优的代数根基） | `Encoder/RhoCompress.lean` : `rho_zero_iff` / `rho_pythagorean` / `keep_antitone_in_z` / `b_monotone_in_rho` / `meanRate_monotone_in_rho` / `kkt_sufficient` / `dual_supergradient` / `update_fixedpoint_implies_cs` | ✅ 已证（实现已移除） |
| §2.6.1 推理路径关闭 $\rho$ 压缩：E1 训练—推理路径解耦（决策空间扩为 $X\times I$，$D/R$ 只投影 $X$ 分量 ⟹ 率失真 KKT 最优性与推理开关 $i$ 无关，推理默认关闭不改变训练最优解与命题 B2/B3 适用性）；E2 有损推理 keep 判定依赖批内 $\mu,\sigma$，存在 witness（$z=1/2$、$\rho_0=3$：batch $[3,3]$ 丢弃、$[3,0]$ 保留）使同一样本输出翻转 ⟹ 有损推理非 batch-invariant；恒等推理（关闭）输出等于输入、与批内统计无关 ⟹ 关闭消除该依赖。是「小 batch 推理可靠」的必要第一步 | `Encoder/InferenceCompress.lean` : `kkt_invariant_under_inference_switch` / `lossy_inference_batch_dependent` / `identity_inference_batch_invariant` | ✅ 已证（实现已移除） |
| §4.1.7 retraction-based RFM：retraction 公理 ⇒ 一阶一致；低秩秩界；线性投影导数为 $P$、幂等 $P$ 在自身像上恒等。任意幂等 π 的不动点集未被证明等于真实可解码流形，也未证明多步全程可解码或 $P=J_D^+J_D$ 的切空间桥接 | `Decoder/Retraction.lean` : `first_order_consistency` / `rank_pullbackMetric_le_min` / `linearProjectionRetraction_fderiv` / `linearProjection_idOnImage` / `linearProjectionRetraction_eq_euclidean_of_id` | ✅ 已证 |
| §2.2.8.1.2 命题 A（注意力池化读出方差保持）：位置不相关 regime 下池化方差分解 $\sum_{l,m}\alpha_l\alpha_m C_{lm}$、仅对角 $\sum_l\alpha_l^2 v_l$、mean-pool 仅达 $\frac1L\max$（最坏 $\frac1{L^2}$）、attn 可达 $\max$；softmax 光滑保 $Z$ 连续 | `AntiCollapse/ReadoutCollapse/AttentionPooling.lean` : `poolVar_decomposition` / `poolVar_uncorrelated` / `poolVar_mean` / `poolVar_le_max` / `meanPool_le_over_L` / `singlePos_dilution` | ✅ 已证 |
| §2.2.8 命题 B（AC buffer 扩展到 $h$）：合并补回组间项 $\ge0$、单样本改动的方差确定性扰动 $O(|\delta|/n)$；不直接证明梯度方差按 $1/n$ 下降或训练更稳；必要不充分，须与命题 A 配对 | `AntiCollapse/ReadoutCollapse/AcBufferH.lean` : `law_total_variance` / `pooled_recovers_between` / `variance_bounded_difference` / `variance_stability_bound` | ✅ 已证 |
| §2.2.8.1.3 命题 C（共模低秩读出 / attn_pool 失效的对偶条件）：共模下池化 = 公共信号标量缩放、$\mathrm{Cov}=c_l c_m\mathrm{Var}(y)$ 违反不相关前提、attn 增益由位置增益离散度决定（非 $L^2$）、纯幅度共模下归一化读出与 $\alpha$ 无关 $\Rightarrow$ mean 与 attn 归一化读出恒等 | `AntiCollapse/ReadoutCollapse/ReadoutRankCollapse.lean` : `pool_commonMode` / `poolVar_commonMode` / `posCov_commonMode` / `commonMode_not_uncorrelated` / `poolVar_le_maxgain` / `normalized_pool_constant` / `normalizedPool_variance_zero` / `mean_and_attn_normalized_equal` | ✅ 已证 |
| §2.2.8.1.4 命题 D（两个修复的有限代数可行性）：归一化前 pooled 方差可正、归一化后方差为 0；IPR 的零点/下界、共模 Gram 外积与 B=2 退化、三点反例均有 Lean witness。定理没有证明真实编码器的完整梯度、“前移必要”或“最小化 IPR 必打破 c_l 均匀”；token_rank 已从当前总损失删除，AC buffer 只是历史设计 | `AntiCollapse/ReadoutCollapse/EscapeLossFeasibility.lean` : `poolVar_pos_of_commonMode` / `variance_zero_iff_std_zero` / `escape_loss_pre_norm_feasible` / `post_norm_escape_penalty_degenerate` / `ipr_one_iff_at_most_one_nonzero` / `ipr_lower_bound` / `commonMode_gram_factor` / `commonMode_gram_ipr_one` / `batchCentered_two_antisymm` / `centered_two_gram_ipr_one` / `ipr_three_centered_lt_one` | ✅ 已证 |
| §2.11 跨模态训练速率对齐：方向 A 模态前端可逆仿射统计标定（保秩 + $C^\infty$ + 方差谱匹配压缩 Bures 距离）、方向 B $Z$ 序列级健康信号调制 $\rho$ 阈值（$\rho$ 作用于 token 输入而非 $Z$、调制保 KKT 代数结构、塌缩→少压缩的反馈符号一致）、方向 C per-modality 自适应 $\lambda$（共享单 $\lambda$ 在一个有限 witness 中不可行（不证明 genericity）、块对角 KKT、投影更新不动点⇒互补松弛） | `Encoder/ModalityAlignment.lean` : `rank_preserved_by_invertible_left` / `calibration_smooth` / `var_mismatch_bures_bound` / `rho_acts_on_input_not_z` / `modulation_preserves_kkt_structure` / `feedback_sign_consistent` / `shared_lambda_generically_infeasible` / `block_diagonal_kkt` / `per_modality_update_fixedpoint_implies_cs` | ✅ 已证（实现已移除） |
| §2.2.8 项目 9（P3 小 batch 反塌缩：σ 的 EMA 平滑估计量，目标固定 =1）：EMA 闭式 / 权重归一化 / 稳态方差衰减 / 固定目标非恒零 vs 自适应目标恒零 / 对当前观测的梯度灵敏度 | `AntiCollapse/SecondOrder/EmaVarianceEstimator.lean` : `closed_form` / `weight_sum_one` / `init_term_tendsto_zero` / `weight_sq_sum_tendsto` / `fixed_target_nonzero` / `adaptive_target_vanishes` / `grad_sensitivity` | ✅ 已证（代数结论成立；3B 真机负结果标记为死路，仅作可选诊断保留，见 math.md §2.2.8 项目 9） |
| §2.2.8 项目 11（方案 D 非对称逃逸损失加权）：正标量缩放逃逸项不破坏反塌缩契约——零损失集不变 / 塌缩仍严格惩罚 / 逃逸方向不反转 / 两侧非对称联合零损失集排除单侧塌缩 | `AntiCollapse/SecondOrder/AsymmetricEscapeWeighting.lean` : `weighted_zero_iff` / `weighted_collapse_pos` / `varPenalty_strictly_decreasing` / `weighted_strictly_decreasing` / `joint_asymmetric_zero_iff` / `joint_asymmetric_excludes_unilateral_collapse` | ✅ 已证（反塌缩层面安全；工程上方案 B 严格支配 D 故不实行，见 math.md §2.2.8 项目 11） |
| §2.2.14 命题 M1（Welford 在线统计与全量直接计算等价）：在线递推得到的 $\mu_t,M2_t$ 与全量 batch 拼接后直接计算的均值 / 二阶矩逐元素相等（有限步归纳，纯 $\mathbb R$ 代数）；并给出批更新（Chan）公式，精确对应 §2.2.14.3 的显示更新式；M1d 推广到 $d\times d$ 矩阵 Gram（`m1_matrix_gram`，推导见 §2.2.14.3） | `AntiCollapse/SecondOrder/CumulativeMemory.lean` : `m1_mean_eq` / `m1_m2_eq` / `m1_batch_welford` / `m1_matrix_gram` | ✅ 已证（标量核 + $d\times d$ 矩阵 Gram `m1_matrix_gram`，无 sorry / 无新增公理，lake build 通过） |
| §2.2.14 命题 M2（梯度局部性）：$\bar M$ 历史部分 `detach` 时，固定目标损失对当前 microbatch 聚合量（$\bar x_{\mathrm{cur}},M2_{\mathrm{cur}}$）的导数只经当前块传递，旧数据只以常数（$n,\mu,C$）进入——与 BatchNorm / AC buffer 同语义（推广 `AcBufferH.law_total_variance` 到跨 step） | `AntiCollapse/SecondOrder/CumulativeMemory.lean` : `m2_grad_wrt_mB2` / `m2_grad_wrt_mB` | ✅ 已证（无 sorry / 无新增公理，lake build 通过） |
| §2.2.14 命题 M3（固定目标下塌缩可分、不陈旧掩盖）：目标 $\tau$ 固定、$\bar M$ 用 EMA 跟踪当前分布时，塌缩观测序列使损失 $>0$（推广 `EmaVarianceEstimator.fixed_target_nonzero`）；观测持续低于目标时 EMA 恒低于目标（每步损失恒正），观测坍缩到常数 $v\neq\tau$ 时损失趋于 $(v-\tau)^2>0$——遗忘型记忆不会把塌缩伪装成已达目标 | `AntiCollapse/SecondOrder/CumulativeMemory.lean` : `m3a_collapse_stays_collapsed` / `m3a_collapse_loss_pos` / `m3_stays_below` / `m3b_no_stale_masking` / `m3_tendsto_eventually_const` / `m3c_steady_loss_pos` | ✅ 已证（无 sorry / 无新增公理，lake build 通过） |
| §2.2.14 命题 M4（训练-推理分岔不变性）：推理旁路 $\bar M$ 不改变训练最优解、不破坏 $Z$ 连续——损失提升到 $X\times I$（$I$ = $\bar M$ 推理开关）只投影 $X$ 分量，故损失值 / 全局极小 / KKT 最优性均与开关无关（推广 `InferenceCompress.kkt_invariant_under_inference_switch` E1）；推理旁路 = 恒等 ⇒ 输出只依赖编码器输出、与批内 / 历史统计无关（推广 E2 对照 `identity_inference_batch_invariant`），batch-invariant 且保 $Z$ 连续 | `AntiCollapse/SecondOrder/CumulativeMemory.lean` : `m4_loss_indep_of_switch` / `m4_global_min_invariant` / `m4_kkt_invariant_under_mbar_switch` / `m4_inference_batch_invariant` | ✅ 已证（无 sorry / 无新增公理，lake build 通过） |
| §2.2.14 命题 M5（per-modality 正门控保持反塌缩）：$\lambda_m>0$ 缩放模态 $m$ 的逃逸项不改变联合零损失集（$\sum\lambda_m\mathrm{varPenalty}(\sigma_m)=0\iff\forall m,\sigma_m\ge1$）、任一模态塌缩 $\sigma_{m_0}=0$ ⇒ 联合损失 $>0$、逃逸方向不反转——把 `AsymmetricEscapeWeighting.joint_asymmetric_*`（两模态）推广到任意有限模态族 | `AntiCollapse/SecondOrder/CumulativeMemory.lean` : `m5_family_zero_iff` / `m5_family_excludes_collapse` / `m5_gating_preserves_escape_direction` | ✅ 已证（无 sorry / 无新增公理，lake build 通过） |
| §2.2.14 命题 M6（二阶记忆与高阶通道职责分离）：$\bar M$ 只提供二阶谱摘要，二阶满秩（$C=I$ 各向同性）不蕴含分布非退化——witness $d=2,n=4$ 的 $(\pm\sqrt2,0),(0,\pm\sqrt2)$ 使 $\bar M$ 二阶损失 $=0$ 但边际 4 阶矩残差 $>0$（与 §2.2.13.4 同构，复用 `GeneralizedSpectralAntiCollapse.witnessIsoNonGaussian`），故高阶塌缩由 `score_anchor` / 核谱势负责，$\bar M$ 不是完备反塌缩 | `AntiCollapse/SecondOrder/CumulativeMemory.lean` : `m6_isotropic_mbar_loss_zero` / `m6_second_order_full_rank_not_sufficient` | ✅ 已证（无 sorry / 无新增公理，lake build 通过） |
| §2.2.14 命题 DS（双时间常数分离的数学根基）：$\bar M$ 取 fast/slow 两路 EMA（$\alpha_f>\alpha_s$）检测漂移——阶跃响应闭式 $v_\alpha(t)=b+(1-\alpha)^{t-N}(a-b)$；快慢差 $\Delta(t)=(a-b)((1-\alpha_f)^{t-N}-(1-\alpha_s)^{t-N})$，塌缩方向 $b<a$ 时严格负、观测最终常值时 $\Delta\to0$；检测速度对 $\alpha$ 严格递增而稳态噪声增益对 $\alpha$ 严格递增，故不存在单一 $\alpha$ 同时最优，两时间常数必要（推导见 §2.2.14.3；不替代 M3） | `AntiCollapse/SecondOrder/DualTimeScale.lean` : `step_ema_closed_form` / `dual_scale_step_diff` / `dual_scale_collapse_diff_neg` / `dual_scale_no_drift_tendsto_zero` / `detection_decreasing_in_alpha` / `noise_gain_strictly_increasing` / `exists_separated_alphas` | ✅ 已证（无 sorry / 无新增公理，lake build 通过） |
| §2.2.14.8 方向 A（边际高阶在线累积量，补 M6 缺口）：Pébay 在线递推把 Welford 等价推广到边际三阶 / 四阶中心矩并支持批组合（Chan），$\bar M$ 可携带边际偏度 / 峰度；M6 witness 上二阶损失 $=0$ 但边际四阶残差 $>0$ ⇒ 叠加高阶项后联合损失 $>0$，且非负项族保 M3/M5 的零集与严格正契约 | `AntiCollapse/SecondOrder/CumulativeMemory.lean` : `a1_m3_eq` / `a1_m4_eq` / `a2_m3_batch_welford` / `a2_m4_batch_welford` / `a3_higher_loss_closes_m6_gap` / `a3_joint_loss_pos_on_witness` / `a4_family_zero_iff` / `a4_family_pos_if_one_pos` | ✅ 已证（无 sorry / 无新增公理，lake build 通过） |
| §2.2.14.8 方向 C（多尺度时间常数记忆，$\bar M$ 增强）：一组 $\alpha_k$ 尺度各自维护二阶统计，逐尺度实例化 M3/M5——无陈旧掩盖、联合损失保零集契约、跨尺度不互相掩盖（fast 塌缩不被 slow 健康掩盖为零）；双时间常数的数学根基见上一行 DS（§2.2.14.3） | `AntiCollapse/SecondOrder/CumulativeMemory.lean` : `c1_multi_scale_no_stale_masking` / `c2_multiscale_loss_zero_iff` / `c2_multiscale_excludes_collapse` / `c3_cross_scale_no_masking` | ✅ 已证（无 sorry / 无新增公理，lake build 通过） |
| §2.2.14.8 方向 D（条件化 / 混合记忆，$K$ 模式软路由）：softmax 软路由保 $Z$ 连续（凸组合 / softmax / 路由输出均连续，无量化瓶颈）；M5 推广到稀疏非负权重（被分配的塌缩模式仍检出，零权重模式不贡献）；$\sum w_k=1$ ⇒ 无全零退化分配 | `AntiCollapse/SecondOrder/CumulativeMemory.lean` : `d1_convex_combo_continuous` / `d1_softmax_weights_continuous` / `d1_soft_routing_preserves_z_continuity` / `d2_mixture_zero_iff` / `d2_mixture_detects_collapse` / `d2_mixture_excludes_assigned_collapse` / `d3_no_all_zero_assignment` | ✅ 已证（无 sorry / 无新增公理，lake build 通过） |
| §2.2.14.9 Direction-D（方向引导 / 盲区）：per-microbatch 候选梯度恒落在样本张成子空间（D1–D4），$B<d$ 时由秩-零度定理存在盲区方向梯度恒零（D6）；累积协方差下任一方差未达标方向 $\langle u,Cu\rangle\neq1$ 获非零梯度 $(C-I)u\neq0$（D7）——原「满秩 $C\Rightarrow C-I$ 满秩」猜想已被反例 $\mathrm{diag}(2,1,\dots,1)$ 否决并替换为 D6/D7 | `AntiCollapse/SecondOrder/DirectionGuidance.lean` : `directionD_centered_in_span` / `directionD_gram_col_in_span` / `directionD_mulVec_gram_in_span` / `directionD_gradient_direction_in_span` / `directionD_small_batch_has_blind_directions` / `directionD_offtarget_direction_has_gradient` | ✅ 已证（无 sorry / 无新增公理，整项目 lake build 通过；原过强命题已纠正，见 §2.2.14.9） |
| §2.2.14.10 Forget-F（容量 / 遗忘 / 洪水界）：$0<\alpha<1$ 时 EMA 权重级数 $\sum_{k\ge0}(1-\alpha)^k=1/\alpha$ 可和 ⇒ 有效样本窗有界（不被淹没）；精确 Welford 新样本权重 $1/n\to0$ ⇒ 塑性丧失，故 EMA 遗忘是增量塑性的必要条件 | `AntiCollapse/SecondOrder/DirectionGuidance.lean` : `forgetF_ema_window_has_sum` / `forgetF_welford_new_sample_weight_tendsto_zero` | ✅ 已证（无 sorry / 无新增公理，整项目 lake build 通过） |
| §2.2.14.11 Adapt-M5（模态自适应门控保契约）：sigmoid 门控 $\lambda_m(t)\in[\lambda^{\min},\lambda^{\max}]$、下界正、连续 ⇒ M5 逐点成立（联合零集不变 / 单侧塌缩检出 / 逃逸方向不反转），且不引入量化瓶颈、保 $Z$ 连续 | `AntiCollapse/SecondOrder/DirectionGuidance.lean` : `continuous_sigmoid` / `sigmoid_nonneg` / `sigmoid_le_one` / `adaptGate_bounds` / `adaptGate_pos` / `adaptGate_continuous` / `adaptM5_family_zero_iff` / `adaptM5_family_excludes_collapse` / `adaptM5_gating_preserves_escape_direction` | ✅ 已证（无 sorry / 无新增公理，整项目 lake build 通过） |
| §3.4.2 loss U 型回升 = 课程门控（代数分解）：分量降 + 门控升 ⟹ 加权贡献可升；必要性（分量全降 + 总损升 ⟹ 必有门控升，排除分量发散）；两项实测量级见证 | `Reasoning/CurriculumGating.lean` : `single_term_gate_rise_beats_term_fall` / `gate_must_rise_when_contribution_rises_under_falling_term` / `two_term_falling_terms_rising_gates_yield_rising_sum` | ✅ 已证 |
| 式 (2)/(4)/(26) 位计数常量机器校验（24·32=768、77^24、24log₂77≈150.40、768log₂100≈5102、高斯差分熵每维≈2.047 等） | `InfoTheory/Numeric.lean` : `example`（`norm_num` 精确校验整数部分）+ `#eval`（`Float` 近似显示对数部分） | ✅ 已证（整数位计数用 `norm_num` 精确校验；对数为 `Float` 近似显示，见 lean-math README 问题 1） |
| 命题 12（跨模态显著性的条件 DPI，附录 §8） | `InfoTheory/DataProcessing.lean` : `data_processing_inequality`（边际 DPI）；`InfoTheory/ConditionalDPI.lean` : `conditional_data_processing_with_context`（直接假设 $I(X;C\mid Y,Z)=0$，即 $X\!\perp\!\!\!\perp C\mid(Y,Z)$，才得 $I(X;Y\mid Z,C)\le I(X;Y\mid Z)$） | ⚠️ 有限字母表条件 DPI 已证；**式 (51) 的 $X_m\perp X_{m'}\mid W$ 不自动蕴含所需的 $(Y,Z)$ 条件独立**，桥接未证。$I_\cap>0\Rightarrow$ 严格不等式及 $L_{\mathrm{kept}}$ 严格更短也未证。XOR 仅为 README/注释中的 prose 反例，未形式化 witness；连续 MI 未证 |

**成熟要点（直接引用，不重证）**：

- 命题 1 / 2 / 10 的连续版本依赖微分熵与率失真测度论（mathlib 暂缺），其**离散存在性核心**是：确定性映射 $g$ 的码本严格小于有限源集 ⟹ 必存在碰撞 ⟹ 解码 / 重编码无法同时还原两个碰撞点 ⟹ **存在某个源点**创新非零（`card β < card α`，**单向**鸽笼，反向为假）。这不等于当前样本或几乎处处创新非零。
- §3.7 的「结论 = 变换链不动点」、§3.7.3 的 PSCO 仿射幺半群（结合律 + 表示同态 + 线性递推闭式）、§3.9 的「重建 = 恒等 / 生成 = 非恒等」二分均已形式化，是算子谱系 §3.9 与并行扫描正确性的根基。
- §3.7.3 的谱夹层（逐维 $\delta>0$ 下界）**严于** §3.7.1 的收缩条件 $\rho<1$（额外排除负特征值振荡收敛），二者不可等价混用。

---

## 1. 架构总览：端到端四阶段流水线

先明确整篇文档论证的是什么：一个把「多模态输入 → 共享世界表征 → 表征内对齐与推理 → 多模态输出 → 自反馈修正」串成闭环的世界模型，本文当前已实现并验证其中的**图像 + 文本**两个模态通道（视频 / 语音 / 机器人等通道为规划，见 plan P6/P7）。

四个阶段：

1. **编码（§2）**：把各模态输入压进一个共享表征空间 $Z = E(W)$——$Z$ 代表世界状态/世界规则的抽象。文本通道用 JEPA 学连续潜表征；$T = g(Z)$ 是这一通道的有损投影。
2. **对齐与推理（§3）**：让不同模态的表征落在同一坐标系 $Z$，并在这个表征空间内做转换与计算。**这两件事合并进同一阶段**——对文字而言，对齐（$T=g(Z)$，描述状态）与推理（$T_{cot}\approx[g(Z^{(0)}),\dots]$，描述算子轨迹）句法上不可分、常混在同一段文字里，由网络自推断的隐含模式 $h$ 分辨。
3. **解码（§4）**：把表征空间里的 $Z$ 转回对应多模态通道的输出。文本通道用条件 Flow Matching 采样 + 位置混合 Transformer 解码器确定性映射回 token。
4. **自反馈修正（§5）**：把解码产物 $T$ 重新压回表征空间 $\tilde Z=E(T)$，与推理预测 $\hat Z$ 比对得到创新 $e=\hat Z-\tilde Z$，据此校正状态（$\hat Z^+=\hat Z-Ke$）与参数。这一步把前三个阶段的开环前向接成闭环——而「文字有损」（命题 1/10）只保证存在无法唯一还原的源点，并不保证当前样本的 $e$ 非零或永不枯竭；具体样本可能自洽地有 $e=0$。

**为什么对齐与推理不可分。** 文字有两副面孔，且二者混写：

- **描述性文本** $T=g(Z)$：对应世界当前状态的表征，是 $Z$ 的有损投影（命题 1–4）；
- **推理性文本** $T_{cot}\approx[g(Z^{(0)}),g(Z^{(1)}),\dots]$：对应表征空间的**预测 / 算子轨迹**（CoT），是 $\Psi$ 逐步执行的投影（命题 7、命题 9）。

句法上无法把它们分开——"因为地面湿了，所以刚才下过雨"里同时含状态描述与因果推理，同一个 $Z$ 既是被描述的对象又是被变换的对象。其他模态不同：

- **图像**描述的基本是当前世界状态；**视频**把每个时间点的状态排开，预测 / 推理隐含在帧间演化里，不单独成文字；
- **语音**混杂：既可以是文字对应的语言潜空间（$g$ 的投影），也可以是自然界物理现象的声音（当前状态与世界推演的观测）；
- **机器人控制通道 / 触觉通道**同理——既是状态的读取，又隐含下一步的动作 / 预测。

因此对齐与推理本就不该切成两个阶段：它们共享同一个 $Z$、同一套算子 $\Psi$，只是文字把「描述」与「运算」用同一种符号混写，使对齐目标与推理目标在文本上交织。§3 因而把硬对齐（§3.1–3.4）与算子推理（§3.5–3.8）并置，用统一的「预测框架」（§3.8）把它们归为同一目标的不同采样。

一句话：**编码把世界压进 $Z$，对齐与推理在 $Z$ 内交织闭环，解码把 $Z$ 渲回各模态，自反馈再把产物读回 $Z$ 校正前向——文字既描述状态、又描述状态的变换，而它的有损恰是这闭环永不停转的能量源。**

**关键设计取舍：串行深度是 GPU 并行的判据。** 自回归解码是 $O(L)$（随序列长度线性增长），而 Flow 是 $O(N)$（积分步数，与序列长度解耦）；每一步都是 $B\times L\times d$ 的稠密并行，$L$ 较大时与自回归有数量级差别。这就是选条件 Flow Matching 而非自回归解码的核心原因，SD3 / Flux / Sora / π0 是其大规模背书。生成可并行：Flow 一步到位（可蒸馏到 1–4 步），或 MaskGIT 式迭代并行填充。串行深度的完整对比见 §4.3(a)。

```mermaid
flowchart TB
    subgraph S1["阶段一 · 编码：输入 → 表征空间 Z（多模态通道）"]
        direction TB
        X["干净序列 x"] --> MASK["掩码 M(x)"]
        MASK --> XC["上下文 x_c"]
        XC --> EON["在线编码器 E_θ"]
        X --> ETG["目标编码器 E_ξ<br/>(EMA·无梯度)"]
        EON --> C["上下文表示 c"]
        ETG --> ZY["目标表示 z_y"]
        C --> PRED["预测器 P_φ"]
        PRED --> ZHAT["预测 ẑ"]
        ZHAT -. "1 - cos(ẑ, z_y)" .-> ZY
        EON --> Q1["量化瓶颈 Q<br/>(FSQ / VQ / RVQ)"]
        Q1 --> DEC1["解码器 D_η<br/>(位置混合 Transformer)"]
        DEC1 --> REC["重建 x<br/>(交叉熵 + 方差正则)"]
        IV["图像 I / 视频 V"] -.-> EIV["E^I / E^V<br/>(概念，P6)"]
        EIV -.-> ZENC["共享表征 Z = E(W)"]
        ETG -.-> ZENC
    end

    subgraph S23["阶段二 · 对齐与推理：统一坐标系 + 算子复合（概念，P5–P8）"]
        direction TB
        ZENC --> ALIGN["硬对齐 · 交叉掩码<br/>各模态共用同一 Z"]
        ALIGN --> Z2["统一世界逻辑 Z"]
        Z2 --> PSI["状态依赖算子 Ψ_h(Z) / 闭环 K"]
        PSI --> Z3["变换后表征 Z'"]
        Z2 -. "描述 g(Z) 与<br/>推理 g(Z^(i)) 混写" .-> PSI
    end

    subgraph S4["阶段三 · 解码：Z → 多模态输出"]
        direction TB
        Z3 --> N0["噪声 z_0 ~ N(0, I)"]
        N0 --> ZT["插值 z_t = (1-t)z_0 + t·z_1"]
        Z1["目标潜变量 z_1"] --> ZT
        COND["条件 c（E_θ 冻结）"] --> VEL["速度场 v_ψ(z_t, t, c)"]
        ZT --> VEL
        VEL -. "回归 z_1 - z_0" .-> Z1
        N0 -. "推理 Euler N 步" .-> ZHAT2["采样潜变量 ẑ(1)"]
        ZHAT2 --> Q2["量化 Q"]
        Q2 --> DEC2["解码器 D_η"]
        DEC2 --> TEXT["生成文本 T"]
    end

    subgraph S5["阶段四 · 自反馈修正：重编码 + 创新校正"]
        direction TB
        TEXT --> ENC2["重编码 ẑ̃ = E(T)"]
        Z3 --> ENC2
        ENC2 --> INNOV["创新 e = ẑ - ẑ̃"]
        INNOV --> CORR["状态修正 ẑ⁺ = ẑ - K·e"]
        INNOV -. "‖e‖² / L_consist" .-> PARAM["参数修正 Ψ, E, D_η"]
        CORR --> ZFB["校正后表征（回灌 §3）"]
    end

    S1 --> S23 --> S4 --> S5
```

**(a) 前向流程。**

阶段一 · 编码（表征学习，[losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `forward_losses`）：

1. 对图像/文本施加掩码得到上下文（图像换 `mask_token`、文本换 `mask_id`），在线编码器给出上下文表示 $c$，目标编码器（`no_grad`）给出干净目标表示 $z_y$；
2. 模态各自的预测器 $\hat z=P_\phi(c)$，用 $1-\cos(\hat z,z_y)$ 训练；
3. 解码器重建本模态输入（图像 MSE、文本交叉熵），并做跨模态硬对齐双向重建（文本 token 重建图像、图像 token 重建文本）；
4. 软对齐图像/文本 `[CLS]`（默认 DINOv3 + Gram-anchoring，可选 BYOL/DINO/InfoNCE，见 §3.4），方差正则防维度塌缩。基础目标为
$$\mathcal L_1^{\text{base}}=\mathcal L_{\text{JEPA}}+\mathcal L_{\text{recon}}+0.5\,\mathcal L_{\text{cross}}+0.1\,\mathcal L_{\text{align}}+0.1\,\mathcal L_{\text{var}}.$$

其中 $\mathcal L_{\text{cross}}$ 是硬对齐双向重建（图像与文本穿过同一 $Z$）；完整训练损失在此基础上叠加反塌缩（gauss / uniformity / gram-anchor / cls-readout / score-anchor 等，§2.2.8）、交叉掩码（§3.2）、算子 $\Psi_h$（§3.7.3）、Flow 与 score（§4.1 / §2.2.9）等项，全部权重见 [config.py](file:///home/simon-ma/JEPA/model/config.py) 的 `MJEPAConfig`，并由四阶段课程门控（§3.4.2）调度。

阶段二 · 对齐与推理（跨模态统一 + 表征空间内计算，概念，见 §3）：

1. 各模态编码器 $E^I, E^V, E_\theta$ 把输入压进同一 $Z$；
2. 硬对齐要求 $\hat T=g(E^I(I))\approx T$、$\hat I=R_I(p_\phi(Z\mid T))\approx I$（两条路径穿过同一 $Z$）；
3. 跨模态交叉掩码防止某模态坍缩（§3.2，已实现 `CrossMaskPredictor`）；图像与文本通道已落地，视频 $E^V$ / 语音 $E^A$ / 机器人通道为规划（plan P6/P7）；
4. 主干 $H$ 从输入 $x$ 自推断隐含模式状态 $h=H(x)\in\mathcal H$，同时承载描述/推理倾向与变换内容；
5. 状态变换 $Z'=\Psi_h(Z)$ 全程在 $Z$ 内闭环；闭环观测器再加 $K e_t$ 修正；
6. token 化 $g$ 降级为可选的可解释性出口，非推理必经环节。

阶段三 · 解码：

1. 冻结 $E_\theta$ 与 $E_\xi$，潜分布静止；
2. $z_1=E_\xi(x)$，$z_0\sim\mathcal N(0,I)$，$z_t=(1-t)z_0+t z_1$；
3. 速度场 $v_\psi(z_t,t,c)$ 回归 $z_1-z_0$，条件 $c$ 经交叉注意力注入；
4. 解码器 $D_\eta$ 用教师强制的 $Q(z_1)$ 重建训练；训练另加 Flow 预测端点 $Q\bigl(z_t+(1-t)v_\psi\bigr)$（对 $v_\psi$ detach，只训解码器）作采样重建，使解码器对采样误差鲁棒；
5. 推理用 Euler 积分 $N$ 步得 $\hat z(1)$，再取 $T=\arg\max D_\eta(\hat z)$。

阶段四 · 自反馈修正（闭环校正，概念，见 §5）：

1. 把生成文本 $T=g(\hat Z)$ 重新编码 $\tilde Z=E(T)$，得到可观测表征；
2. 创新 $e=\hat Z-\tilde Z$；有损文本只保证存在无法被解码器/重编码同时还原的源点，当前样本上的 $e$ 仍可能为 0（命题 10 的存在性核心）；
3. 状态修正 $\hat Z^+=\hat Z-Ke$（承接 §3.6 观测器），参数修正把 $\|e\|^2$ 与一致性项 $\mathcal L_{\text{consist}}$（式 48）回灌 $\Psi,E,D_\eta$；
4. 本脚本未实现这一闭环；$e$ 的统计量可由重编码失真（推论 2）的通用评测/探针工具间接观测。

注意：$P_\phi$ 只在 JEPA 阶段使用；生成时由 $v_\psi$ 接替"条件 $\to$ 潜变量"的映射。$E_\theta$ 提供条件，$E_\xi$ 定义目标分布。

**(b) 公式–模块对照。**

| 数学对象 | 模块 | 作用 |
|---|---|---|
| $c=E_\theta(x_c)$，$z_y=E_\xi(x)$ | 双编码器 | 上下文表示 / 目标表示 |
| $\hat z=P_\phi(c)$，$1-\cos(\hat z,z_y)$ | JEPA 预测器 | 潜空间预测（仅 JEPA 阶段） |
| $\mathrm{CE}(D_\eta(E_\theta(x)),x)$ | 位置混合 Transformer 解码器 | 保留 token 信息、防塌缩 |
| $\mathcal L_{\text{var}}$ | 方差正则 | 防止维度塌缩 |
| $z_t=(1-t)z_0+t z_1$ | 线性概率路径 | OT 插值 |
| $v_\psi(z_t,t,c)$ | Flow Transformer | 学速度场 |
| $z_{k+1}=z_k+\Delta t\,v_\psi$ | Euler 采样 | 潜变量生成 |
| $T=\arg\max D_\eta(Z)$ | 解码 | 离散 readout |

**(c) 概率视角。**

当前模型是一个带离散观测的潜变量模型：

$$p(T\mid x_c)\approx\int p_\theta(T\mid Z)\,p_\psi(Z\mid c)\,dZ,\qquad c=E_\theta(x_c),$$

其中 $p_\psi$ 由 Flow 定义，$p_\theta$ 在当前实现中是 $\arg\max$ 的确定性点质量。

**(d) 与后文的关系。**

- §2.3–2.6 把 $T=g(Z)$ 抽象成统一潜空间 $Z$ 的离散有损通道（纤维几何、率失真地板、DIB 摘要性、视觉马赛克同构）；
- §3.1–3.4 讨论多模态如何对齐到同一 $Z$（硬对齐、互补压缩、PAC 训练策略），§3.5–3.8 讨论 $Z$ 内的转换与计算（算子空间、闭环观测器、文字时间性、统一预测框架），二者共享同一预测框架、不可切分；
- §4.2 对齐当前解码实现、§4.3 给出显式离散瓶颈与并行解码、§4.4–4.5 讨论噪声熵源与复杂度分离、§4.6 给出一致性约束。

---

## 2. 阶段一 · 编码：输入 → 表征空间 Z

### 2.1 世界状态与统一潜空间假设

前文总览只处理单一模态（字符）。要陈述"图像、视频、文字都是同一潜空间的不同描述"，必须显式引入世界状态。令世界状态 $W \sim p_W$，共享潜变量

$$Z = E(W) \in \mathbb{R}^{L \times d},$$

并设各模态都是同一 $Z$ 的渲染：

$$
I = R_I(Z) + \varepsilon,\qquad
V = R_V(Z) + \varepsilon,\qquad
T = g(Z) \in \mathcal{V}^L .
$$

其中 $I, V$ 是连续观测（图像、视频），$T$ 是离散 token 序列，$g$ 是文本量化器。本模型只实现最后一条通道：$g$ 为位置混合 Transformer 解码器的 $\arg\max$（[decoder.py](file:///home/simon-ma/JEPA/model/decoder.py) 的 `TextDecoder`）；$R_I, R_V$ 是概念量。

为使命题有意义，需要三条假设：

- **(A1) 共享性**：存在跨模态共享的潜空间，使不同模态的编码落在同一（或可对齐的）子空间。这是"统一潜空间"的经验前提，需通过跨模态检索 / InfoNCE 检验，而不是由本脚本保证。它的实现是阶段二（§3）的主题。
- **(A2) 文本通道是确定性量化器**：$g$ 逐位置确定，故 $H(T \mid Z) = 0$。
- **(A3) 连续通道近可逆**：在足够高精度 / 码率下 $H(Z \mid I) \to 0$。这是图像、视频与文本的关键不对称来源。

记 $Y$ 为**跨模态共享语义因子**（低维、模态无关的量，可用线性探针或跨模态对齐目标估计）。命题如下。

> **命题 1（有损性）**：对任意有限字母表的确定性 $g$，存在分辨率阈值 $\delta_0$，使对所有 $\delta<\delta_0$ 有 $H(Z_\delta \mid T) > 0$（即文本无法唯一确定充分精细的连续潜变量）。
>
> **命题 2（失真地板）**：$T$ 能达到的失真存在正下界 $D_T \ge D^{\star} > 0$，且该下界只由码率预算 $L\log_2|\mathcal{V}|$ 与潜空间分布决定。
>
> **命题 3（摘要性）**：存在 $Y$ 使语义码率 $I(T;Y)$ 接近 $I(Z;Y)$，同时细节损失 $H(Z\mid T)$ 仍然很大。即文本是**关于 $Y$ 的摘要**，而非随机丢弃。
>
> **命题 4（模态不对称）**：连续通道的失真可随精度趋于 $0$，而文本通道在固定 $L, |\mathcal{V}|$ 下永远高于地板 $D^{\star}$。

> *(Lean 已验证离散核心：命题 1/2/10 见 `InfoTheory/Lossy.lean`，其连续版依赖率失真测度论未形式化；上述「存在 $\delta_0$」是计数条件的严格推论（码本严格小于源集 $\Rightarrow$ $g$ 非单射），反向「非单射 $\Rightarrow$ 码本更小」不成立，见 README 问题 5。)*
> *命题 3（摘要性，有限确定信道 DPI 已形式化、连续存在性仍属测度论）、命题 4（模态不对称）、命题 5（通道中间地带）部分未形式化；命题 12 的有限字母表条件 DPI 已形式化，但直接前提是 $X\perp C\mid(Y,Z)$，式 51 的 $W$ 条件独立并不自动蕴含它；严格收益和裁剪长度未证。状态见 §1.0 对照表，理由见 README 问题 4 与问题 7。*

**选择性有损压缩：编码器压缩与解码器解压缩的对称对。** 上述命题把"有损"当作观测结果；这里把它升格为**设计目标**。编码器与解码器是一对对称的压缩/解压缩对：

$$X \xrightarrow{\ E\ } Z \xrightarrow{\ D\ } \hat X = D(E(X))\neq X.$$

编码器 $E$ 把输入压进低维 $Z$（丢信息），解码器 $D$ 从 $Z$ 恢复能恢复的那部分；二者共享同一 $Z$、互为逆过程的不完全实现，$E$ 的"压缩"与 $D$ 的"解压缩"正是同一有损通道的两端。**关键在丢什么**：理想不是均匀丢，而是只丢 $Y$ 无关的细节。把 $Z$ 的信息拆成"主要脉络" $I(Z;Y)$（与语义因子 $Y$ 的互信息）与"无关细节" $H(Z\mid Y)$（给定 $Y$ 后残余的熵），理想编码器即信息瓶颈：

$$\max_{E}\ I(Z;Y)\quad\text{s.t.}\quad I(X;Z)\le R,$$

或 Lagrangian 形式 $\mathcal L_{IB}=I(X;Z)-\beta I(Z;Y)$。码率预算 $R$ 有限 → 把有限处理能力全花在 $I(Z;Y)$、挤掉 $H(Z\mid Y)$——正是"算力有限、集中在关键点"。于是解码器只能恢复 $Y$ 相关的**骨架**：$\hat X$ 忠实于 $Y$ 相关方向，重建误差 $\|X-D(E(X))\|$ 主要落在 $Y$ 无关方向。**有损不是缺陷而是设计**：人类抽象出主要脉络、忽略无关细节（文字、图像皆然）。对应到本模型——量化瓶颈 $Q$（FSQ/VQ/RVQ，§2.2）是码率约束的落地，JEPA 预测目标 $1-\cos(\hat z,z_y)$ 把 $Z$ 朝"可预测的结构"偏置，而"可预测"正是 $I(Z;Y)$ 在自监督下的代理（§3.7 的"规律、动力学、不变量"即无标签场景的 $Y$）。命题 3 的"摘要性"由此从被动观测升格为主动设计目标。

下面 §2.3–2.5 依次验证命题 1–3（命题 3 同时给出命题 4），§2.7 补上视觉通道，§4.2 说明如何落到本模型实现。

#### 2.1.1 潜空间的非欧性质与路径存在性

前文默认 $Z\in\mathbb{R}^{L\times d}$、flow 的 OT 路径是欧氏直线。这一默认过强：**实际潜空间不是整个 $\mathbb{R}^{L\times d}$，而是世界分布经编码器推前后的支撑集**

$$\mathcal M = \mathrm{supp}(E_\# p_W) \subseteq \mathbb{R}^{L\times d}.$$

由 Sard 定理 / 正则值定理，光滑映射 $E$ 的像的维数 $\le \dim(\text{世界状态流形})\ll L\times d$，故 $\mathcal M$ 泛型地是一个**低维、可能弯曲、可能不连通、可能有洞**的子流形，而非填满环境空间。

**路径不存在的三类来源。**

1. **不连通（$\pi_0(\mathcal M)>1$）**：$z_0,z_1$ 落在不同连通分支时，$\mathcal M$ 内不存在连续路径连接它们——欧氏直线穿过的是 $p(Z)$ 的零密度"真空"。
2. **有洞（$\pi_1(\mathcal M)\ne 0$）**：即使连通，环面/球面等非平凡拓扑使某些"本应直连"的段必须在 $\mathcal M$ 内绕行。
3. **曲率**：即使连通且单连通，弯曲的 $\mathcal M$ 使欧氏直线段 $[z_0,z_1]$ 离开 $\mathcal M$——直线在环境空间"存在"，但不在"可解码的 $Z$ 空间"里。

**引理（最短路径不一定是直线）。** 设 $\mathcal M\subset\mathbb{R}^{L\times d}$ 是弯曲黎曼子流形，$z_0,z_1\in\mathcal M$。则 $\mathcal M$ 上连接二者最短的路径（测地线）一般**不等于**欧氏直线。

*证。* 测地线 $\gamma$ 最小化内在长度 $\ell[\gamma]=\int_0^1\sqrt{\dot\gamma^\top \mathbf G(\gamma)\,\dot\gamma}\,dt$（$\mathbf G=J_D^\top J_D$ 是解码器诱导的拉回度量，记粗体 $\mathbf G$ 以区别于文本量化器 $g$），并满足测地线方程

$$\ddot\gamma + \Gamma(\dot\gamma,\dot\gamma)=0,$$

其中 $\Gamma$ 是 Christoffel 符号（内在曲率）。欧氏直线 $\sigma(t)=(1-t)z_0+t z_1$ 满足 $\ddot\sigma=0$（零外在加速度），但它作为 $\mathcal M$ 上路径成立当且仅当 $\sigma([0,1])\subseteq\mathcal M$——这要求 $\mathcal M$ 关于欧氏结构测地凸，对弯曲子流形泛型不成立。二者重合当且仅当 $\Gamma\equiv 0$（$\mathcal M$ 平坦）。$\blacksquare$

*反例（圆）。* $\mathcal M=S^1$（单位圆），$z_0=(1,0)$、$z_1=(-1,0)$。欧氏直线是过原点的直径（长度 $2$），但原点不在 $S^1$ 上，故这条"直线"在 $\mathcal M$ 中**不存在**；$\mathcal M$ 上最短路径是半圆弧（长度 $\pi$）。直线更短、却不可行——**最短的可行路径是测地线，而非直线**。

**推论（Riemannian Flow Matching）。** 严谨推广是把 OT 直线换成流形测地线：$z_t=\exp_{z_0}\!\big(t\cdot\log_{z_0}(z_1)\big)$，速度场 $v_\psi$ 活在切丛 $T\mathcal M$ 上（Chen & Lipman, ICLR 2024）。

**可测判据。** 路径是否存在于 $\mathcal M$ 可由解码置信度沿路径判定：$c(t)=\max_v p_\theta(v\mid z_t)$。直线穿过 off-manifold 区时中途 $c(t)$ 塌陷；测地线则 $c(t)$ 全程平稳。

### 2.2 JEPA 表征学习（图像/文本双通道，共享 $Z$）

#### 2.2.1 双编码器与上下文构造

设数据分布为 $x \sim p_{\text{data}}$。JEPA 维护**在线/目标**两个角色的编码器，图像与文本各有一对（§0 的 `image_online/text_online`、`image_target/text_target`）：

- 在线编码器 $E_\theta$（可训练），
- 目标编码器 $E_\xi$（参数冻结，仅靠 EMA 追随 $\theta$），

初始化时 $\xi \leftarrow \theta$（[representation.py](file:///home/simon-ma/JEPA/model/representation.py) 的 `update_target`），并对 $E_\xi$ 关闭梯度（[representation.py](file:///home/simon-ma/JEPA/model/representation.py) 的 `update_target`）。

对每个样本 $x$，构造掩码上下文 $x_c = M(x)$，掩码比例为固定值 $m$（[config.py](file:///home/simon-ma/JEPA/model/config.py) 的 `mask_ratio=0.5`）。被遮位置替换为掩码 token（图像换 `mask_token`、文本换 `mask_id`），干净目标 $x_y = x$ 保持不变（[losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `block_mask_patches`/`mask_text`：图像为 I-JEPA 式多块掩码（`block_mask=True`），文本为逐位置独立 Bernoulli：`torch.rand(...) < ratio`）。

**mask 预测的角色与必要性。** mask 不是架构的组成部分，而是**训练阶段的关系建模自监督信号**——表征、预测器、解码器都不「是」mask；推理/生成阶段的 Flow Matching（§4）完全不依赖它（§4 用噪声→潜变量，mask 只在训练时出现）。

目的（§4.5）是让 $Z$ 折叠 token 间的全对全关系——「$z_i,z_j$ 的坐标值承载 $i,j$ 的关系」。mask 预测是逼出这个关系的可微信号：要预测被掩位置的潜表征，模型只能聚合所有可见位置的关系、无捷径可走，因此它与 §4.5「关系由 $O(L^2)$ attention 成对交互承载」是同一数学结构的两面。

mask 不是数学必然，但去掉它需要给出同样「迫使全对全关系 + 并行 + 硬对齐」的替代信号，当前无更强候选：

| 替代自监督目标 | 为何不如 mask |
|---|---|
| 自回归（下一 token） | 串行深度 $O(L)$、GPU 不友好；只利用单向关系，非 §4.5 的全对全 |
| 对比学习 | §3.4 定位为「软对齐」，与本框架「硬对齐」冲突；负样本构造复杂 |
| 去噪/扩散目标 | Flow 阶段已有，学分布而非 token 间关系 |
| 纯重建 | §2.2.4(a) 已有，只测「编码-解码闭环」，不测「可见→被掩」的预测能力 |

结论：「预测性」（从部分观测推断完整语义）是架构的硬要求，mask 是当前满足它的最优实现；未来若出现更强的「关系建模信号」可替换 mask，但那是换训练目标、不是动架构。

**多位置同时掩码的利弊与掩码分布选型。** 当前实现是逐位置独立 Bernoulli 掩码（[losses.py](file:///home/simon-ma/JEPA/training/losses.py#L14-L18) 的 `mask_text` / `mask_patches`：`torch.rand(...) < ratio`），一次前向即同时遮掉约 `ratio` 比例的位置——这正是 JEPA 相对自回归并行预测的核心优势。文本侧 `mask_text`（[losses.py](file:///home/simon-ma/JEPA/training/losses.py#L80-L92)）与推理侧 `predict_masked_text`（[run.py](file:///home/simon-ma/JEPA/inference/run.py#L105-L121)）口径一致，均排除 `pad_id` 位、只掩内容 token：pad 被掩再预测只会在 cosine_loss 里产生无意义误差、浪费梯度（不进 M̄ 故不直接致塌缩，但属特殊 token 处理口径一致性要求）。

利：(i) 并行预测、串行深度 $O(1)$，GPU 友好（§4.3）；(ii) 同时预测多个被掩位置，强迫全对全关系建模（§4.5 目的）；(iii) 每步产生多个位置的预测梯度，样本效率高。

弊：(i) **mask 比例过高时上下文不足**——可见位置数 $=L(1-r)$，短序列（冒烟 $L=16$）下 $r$ 过高时可见位置过少、任务退化为无信息猜测；故固定 $m=0.5$ 偏激进时，建议按 $L$ 收紧上限（$r\le 0.6$ 保证可见位置 $\approx 0.4L$）；(ii) **被掩位置间依赖被忽略**——预测器对每个位置独立输出 $z_i$，未显式建模被掩位置间的协调，这是「并行」换来的代价；(iii) Bernoulli 实际被掩数有方差，任务难度随 batch 漂移。

掩码**分布**比数量更关键——逐位置随机 mask 对图像 patch 太简单（相邻 patch 强相关，模型可「抄」相邻可见 patch 作弊、学不到全局结构），I-JEPA 为此改用 block mask：

| mask 分布 | 适用 | 理由 |
|---|---|---|
| 逐位置随机（文本侧，当前） | 字符级短文本 | 字符间局部相关弱，作弊空间小 |
| block mask（I-JEPA，图像侧已实装） | 图像 patch | 阻断「抄相邻 patch」捷径，强迫全局理解 |
| span mask（T5/ERNIE 式） | 未来 BPE 长文本 | 相邻子词相关，掩连续 span 强迫长程依赖 |

现状：图像已改 block mask（`block_mask=True`、`block_mask_num=4`，[losses.py](file:///home/simon-ma/JEPA/training/losses.py) `block_mask_patches`；Lean 已验证块内部无抄捷径 `block_interior_no_shortcut`）；文本未来切 BPE 后改 span mask，并按序列长度 $L$ 收紧 `mask_ratio` 上限（如 $r\le 0.6$）。

**离散 token ↔ 连续 $Z$ 区域的映射。** 一个离散 token 并不对应 $Z$ 空间中的单个点，而对应一片连续区域。编码方向：$E_\theta$ 把含同一 token 的不同上下文编码成 $Z$ 里散布的一组点，构成该 token 的「编码纤维」$\mathcal F_v$——token 内的连续语义变异（如「红」的深浅、明暗）体现为纤维内的连续自由度。解码方向：§4.2(a) 的线性读出头用超平面划分把 $Z$ 切成 $|V|$ 个凸区域 $\mathcal R_v$，$g(z)=\arg\max_v(w_v^\top z+b_v)$ 把连续 $Z$ 判回离散 token。两者合起来给出「离散符号 ↔ 连续概念区间」的完整结构：$\mathcal R_v$ 是 token 的连续概念区间，$\mathcal F_v$ 是它对应的连续 $Z$ 原像，logits 差距度量边界处的「模糊区」。

#### 2.2.2 预测目标与余弦损失

记上下文表示与目标表示：

$$c = E_\theta(x_c), \qquad z_y = E_\xi(x_y).$$

$z_y$ 在 `torch.no_grad()` 下计算（[losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `forward_losses`），梯度只回传到 $E_\theta$ 与 $P_\phi$。预测器从上下文预测目标潜变量：

$$\hat z = P_\phi(c),$$

对应 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `forward_losses`。损失采用余弦相似度（而非原 I-JEPA 的 $\ell_2$）：

$$\mathcal{L}_{\text{JEPA}} = \mathbb{E}_{x}\left[\, 1 - \cos\!\bigl(\hat z,\; z_y\bigr)\,\right],$$

即 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `cosine_loss`。最小化该式等价于把预测方向对齐到目标表示方向。

#### 2.2.3 EMA 目标更新

每次优化步之后执行（[representation.py](file:///home/simon-ma/JEPA/model/representation.py) 的 `update_target`、[representation.py](file:///home/simon-ma/JEPA/model/representation.py) 的 `update_target`）：

$$\xi \leftarrow \mu\,\xi + (1-\mu)\,\theta, \qquad \mu = 0.99.$$

**为什么 EMA + stop-gradient 是必需的**：若没有 stop-gradient，平凡解 $E_\theta(x) \equiv \text{const}$、$P_\phi(c) \equiv \text{const}$ 可使余弦损失直接为 0，出现**表征塌缩**。stop-gradient 切断了这条捷径：目标 $z_y$ 只能缓慢地经 EMA 移动，在线网络必须去预测一个"缓慢漂移但非平凡"的目标。

#### 2.2.4 防塌缩的两道附加约束（源码中的关键设计）

> ⚠️ 严谨说明：余弦损失 + EMA 本身**并不能完全排除塌缩**——若在线编码器把所有位置映到同一常向量 $a$，预测器输出 $a$，目标经 EMA 也趋于 $a$，仍有 $\cos(a,a)=1$、损失为 0。因此本模型真正的塌缩防线是下面两项。防塌缩在本框架分三层：本节为**表征层**，**模态层**见 §3.4（交叉掩码），**算子层**见 §3.7.3（谱夹层 + 读出头 + 方差），三层总表与缺口改进见 §2.2.8（整合）。

**(a) 重建损失（主要防线；文本侧交叉熵、图像侧均方误差）**

$$\mathcal{L}_{\text{recon}} = \mathrm{CE}\!\bigl(D_\eta(E_\theta(x)),\; x\bigr)\ \ \text{（文本）},\qquad \mathcal{L}_{\text{recon}} = \bigl\|D_\eta(E_\theta(x))-x\bigr\|^2\ \ \text{（图像）}.$$

对应 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `forward_losses`（图像 `MSE`、文本 `CE`）。若 $E_\theta(x)$ 在不同位置退化为常数，解码器无法区分 token，交叉熵（或像素 MSE）将爆炸。该项强制表示中保留**位置可辨别的 token 信息**，是抑制塌缩的主力。

**(b) VICReg 风格方差约束（次要防线）**：对每个潜维度 $j$ 在 batch×位置维度上算边际标准差 $\sigma_j$，方差正则

$$\mathcal{L}_{\text{var}} = \mathbb{E}_j\bigl[\mathrm{relu}(1-\sigma_j)\bigr],\qquad \sigma_j = \mathrm{std}\bigl(\mathrm{reshape}(z,\,[-1,d])_{:,j}\bigr),$$

惩罚方差过小的潜空间维度、防止维度塌缩；见 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `variance_loss`。其「方向与率惩罚相反」的辨析见 §4.2(d)（编号式 (36) 亦在 §4.2(d)）。

> **作用对象修正（表征塌缩修复）**：上式 $\sigma_j$ 原仅作用于 token 序列 $Z\in\mathbb R^{L\times d}$（`var_weight`）。但 `[CLS]` 聚合 token 只受软对齐损失 $\mathcal L_{\text{align}}$ 监督，而 BYOL 余弦目标存在平凡退化解（所有 `[CLS]` 投影坍为同一常数、`cos=1`、损失为 0），且 BYOL 投影器以 LayerNorm 替代 BatchNorm（小 batch 更稳）后失去了 BN 的隐式反塌缩——实测 `[CLS]` 投影方差坍到 $\sim10^{-4}$ 而 token 序列 `var` 仍守住（序列受重建损失约束、`[CLS]` 不受）。故把方差正则**同时施加到对齐投影空间 $g_\theta(\texttt{CLS})$**（`align_var_weight`），直接约束塌缩发生的空间。Lean 已验证：`varPenalty(σ)=relu(1-σ)` 在 `σ=0`（常数塌缩）处取严格正值 `1`，故常数解不可能是零损失极小点（见 `lean-math/LeanMath/AntiCollapse/SecondOrder/AntiCollapse.lean`）。

**(b′) 分布正则（高斯 χ²，替换/增强方差下界）**：`relu(1-σ)` 是单边 hinge，在 σ≥1 处饱和为 0、梯度消失——实测对齐投影 std 卡在 ~0.02（`align_var`≈0.98）拉不回来。故补强为双端高斯正则 $\mathcal{L}_{\text{gauss}}=\mathbb{E}_j\bigl[(\sigma_j^2-1)^2\bigr]$（`align_gauss_weight=0.3`，作用于对齐投影空间 $g_\theta(\texttt{CLS})$），零集（σ≥0）恰为 {σ=1}、**严格强于** relu(1-σ)，且是 σ 的多项式、连续（不引入量化，$Z$ 全程连续契约不变）。Lean 已验证：`gaussPenalty_eq_zero_iff` / `gauss_strictly_stronger` / `varPenalty_saturated`（`lean-math/LeanMath/AntiCollapse/SecondOrder/JEPAAntiCollapse.lean`）。

**(c) VICReg 风格协方差约束（维度去冗余）**：对居中后的表征算 $d\times d$ 协方差矩阵，惩罚非对角元素的平方和

$$\mathcal{L}_{\text{cov}} = \frac1d\sum_{i\neq j} C_{ij}^2,\qquad C = \frac{Z^\top Z}{N-1},$$

防止不同潜维度退化为彼此冗余（维度塌缩的另一形态）；见 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `covariance_loss`。**作用对象（本文档本次修订补足）**：该项此前仅作用于对齐投影表征 $Z_c\in\mathbb R^{B\times d}$（`align_cov_weight`，每样本一行）；但 token 序列 $Z\in\mathbb R^{L\times d}$——重建与 JEPA 的核心潜变量——只受方差约束 (b)、**无去相关**，仍可低秩塌缩（各维度高度相关、信息挤进低秩子空间而方差检验不报警）。故把协方差约束同时施加到摊平后的 token 序列 $\mathrm{reshape}(Z,[-1,d])$（`cov_weight`，每 token 一行），使 (b)(c) 合起来对 token 序列构成完整 VICReg「方差 + 去相关」（VICReg 三项中的两项；不变量项即 $\mathcal L_{\text{align}}$）。

**(d) CLS 读出头锚定（冻结初始化锚点 f₀，非退化锚点）**：`[CLS]` 聚合 token 原仅受软对齐损失监督（欠监督 → 退化塌缩），现加读出头 $r(\cdot)$，令 CLS 预测**冻结初始化锚点 $f_0$ 的池化 token**（在线编码器在训练开始时的冻结副本，永不 EMA 更新，输入特定）：

$$\mathcal{L}_{\text{cls-readout}} = \|r(\texttt{img\_cls}) - \mathrm{pool}(Z_{f_0,\text{img}})\|^2 + \|r(\texttt{txt\_cls}) - \mathrm{pool}(Z_{f_0,\text{txt}})\|^2,$$

给 `[CLS]` 一个与对齐无关的梯度来源（§3.7.3 防线 2「不动点读出头锚定」的具体落地）：锚点 $f_0$ 冻结在随机初始化、**不随在线编码器塌缩漂移**，故其池化非退化且稳定，CLS 必须编码输入内容才能预测它，常数塌缩解被排除。**原实现锚定在 EMA 目标 $Z_{y}$（`pool(img_tgt)`）上，会「在线塌缩 → 目标跟塌缩 → 锚点失守」连锁（Lean: `ema_fixedPoint_unique` / `frozen_anchor_stationary`）；现改为冻结锚点 $f_0$（Human-JEPA / SALT），切断该连锁。** 见 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `cls_readout`（`cls_readout_weight`）、[jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) 的 `anchor_image/anchor_text`（`anchor_frozen`）。

阶段一总目标（[losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `forward_losses`，图文双模态各取一组）：

$$\mathcal{L}_1^{\mathrm{current}} = \mathcal{L}_{\text{JEPA}} + \mathcal{L}_{\text{recon}} + 0.5\,\mathcal{L}_{\text{cross}} + 0.1\,\alpha_{\mathrm{align}}(t)\,\mathcal{L}_{\text{align}} + 0.3\,\mathcal{L}_{\text{align-spectral}} + 0.3\,\mathcal{L}_{\text{token-spectral}} + 0.5\,\mathcal{L}_{\text{esc}} + 0.1\,\mathcal{L}_{\text{align-higher}} + \mathcal{L}_{\text{uniformity}} + \mathcal{L}_{\text{readout-unif}} + 0.1\,\mathcal{L}_{\text{gram-anchor}} + 0.3\,\mathcal{L}_{\text{cls-readout}} + \mathcal{L}_{\Psi/\mathrm{score/flow}}\ \text{等其余在相应阶段启用的项}.$$

> **当前公式口径（2026-12-04）**：token `var/cov`、`align_gauss/align_cov/align_ema_var` 与 `token_rank` 已从总损失删除；`align_gauss/align_cov` 等仍可作为诊断标量计算。上式不再把它们写成现存损失，也不把谱势的“理想零集等价”当作当前 $n-1+\varepsilon I$ 实现的严格证明。权重省略或记为 $\mathcal L_{\cdot}$ 的其余项以 [config.py](file:///home/simon-ma/JEPA/model/config.py) 与 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的实际组装为准；下文历史公式保留用于推导追溯。

其中图像/文本各自有 JEPA 余弦损失与自重建（图像 MSE、文本交叉熵）；$\mathcal{L}_{\text{cross}}$ 是跨模态硬对齐双向重建；$\mathcal{L}_{\text{align}}$ 是图像/文本 `[CLS]` 的软对齐，权重带 warmup 因子；$\mathcal{L}_{\text{align-spectral}}$ 与 $\mathcal{L}_{\text{token-spectral}}$ 分别作用于对齐投影和 backbone token 空间；$\mathcal{L}_{\text{esc}}$ 是保留的方差 hinge onset 放大器；$\mathcal{L}_{\text{align-higher}}$ 是边际高阶矩项；$\mathcal L_{\text{uniformity}}/\mathcal L_{\text{readout-unif}}$ 是 Gram/方向均匀性；$\mathcal{L}_{\text{gram-anchor}}$ 与 $\mathcal{L}_{\text{cls-readout}}$ 分别为 Gram 锚和冻结锚点读出锚定。当前默认值以代码为准：`cross_weight=0.5`、`align_weight=0.1`、`escape_loss_weight=0.5`、`spectral_weight=0.3`、`token_spectral_weight=0.3`、`higher_order_weight=0.1`、`gram_anchor_weight=0.1`、`cls_readout_weight=0.3`；`var_weight/cov_weight/align_gauss_weight/align_cov_weight/align_ema_weight/token_rank_weight` 等字段已移除，不能再按旧公式调用。历史 gauss/cov 推导见 §2.2.4、§2.2.8 和 §2.2.10.7。量化仍只发生在 token 读出层，$Z$ 保持连续（§2.6）。

#### 2.2.5 编码器主干的候选选型（测试不理想时的备选路径）

§2.2.1–2.2.4 定义的是 JEPA 的**训练目标与结构**（双编码器 + 预测器 + EMA + 防塌缩），与 $E_\theta, E_\xi$ 内部用哪种**序列主干**正交：任何能读入 token 序列、输出连续潜向量 $Z\in\mathbb{R}^{L\times d}$ 的骨干都可替换当前的位置混合 Transformer，训练目标与损失不变。

当前主干是位置混合 Transformer（self-attention）。若实测不理想（内存、单步耗时、长序列扩展性），可按需切换到以下候选：

1. **Mamba-2 / Mamba-3（SSM 选择性扫描）**：输出连续（§2.6 接口契约已确认），"discretization" 是 ZOH 数值积分而非输出离散化。训练 $O(L)$ 时间、$O(1)$ 状态，长序列（$L\gtrsim10^3$）下比注意力省时省内存；短序列（冒烟 $L=16$）无明显收益、常数因子略亏。
2. **混合骨干（注意力 + SSM 交错）**：前几层注意力抓局部/位置敏感模式、后几层 SSM 做长程压缩，兼顾表达力与线性复杂度，工程上常见的折中。
3. **其他线性复杂度序列模型**：RWKV、RetNet、线性注意力（Performer / 线性核）、xLSTM、Hyena 等，同属"把二次注意力换成线性/卷积/递归"一族，选型判据与 Mamba 相同。
4. **纯卷积 / 局部注意力 + 全局池化**：对字符级短序列局部感受野已够，全局信息经池化注入，训练最快但长程依赖最弱。

**切换判据**（什么信号提示该换）：训练显存随 $L$ 二次增长、单步耗时随 $L$ 超线性、或目标序列长度要扩到文档/视频帧级。这些信号出现前，默认维持 Transformer（实现成熟、常数因子优、短序列最快）。

关键：换主干不改变本框架的两条既有契约——(i) $Z$ 全程连续、不施加量化瓶颈（§2.6）；(ii) 有损压缩只发生在 token 层（§2.6）。因此任何候选都只是 $E$ 的内部实现细节，对外接口 $x \mapsto Z$ 不变。

#### 2.2.6 潜预测损失的备选度量（含 GPU 友好性）

§2.2.2 的 cosine 损失 $1-\cos(\hat z,z_y)$ 是**欧氏度量**：它在环境空间 $\mathbb{R}^{L\times d}$ 上算内积，隐含假设 $\mathcal M$ 平坦。但 §2.1.1 已证明 $\mathcal M$ 是弯曲黎曼子流形、正确度量是解码器诱导的拉回度量 $\mathbf G=J_D^\top J_D$，§2.3 进一步说明同一纤维 $\mathcal F_t$ 内的点语义等价（解码到同一 token）。据此给出三个在框架内自洽的备选，均属「备选路径」，实际取舍须实测（同 §2.2.5 与 §3.7.3 的判据原则）。

**(a) 拉回度量距离（黎曼 ℓ2）。**

$$\mathcal{L}_{\text{JEPA}}^{(\mathbf G)} = \mathbb{E}\Big[\big(\hat z - z_y\big)^\top \mathbf G(z_y)\big(\hat z - z_y\big)\Big] = \mathbb{E}\Big[\big\|J_D(z_y)\,(\hat z - z_y)\big\|^2\Big],\qquad \mathbf G(z)=J_D(z)^\top J_D(z).$$

依据：§2.1.1 的度量定义。它是方案 (b) 的一阶线性化——泰勒展开 $\|D(\hat z)-D(z_y)\|^2\approx\|J_D(z_y)(\hat z-z_y)\|^2$。纤维切方向上 $J_D$ 特征值趋 0，误差被自动压 0，同一纤维内判定为「预测正确」，这是 cosine/ℓ2 做不到的。

**(b) 经解码器的 token 分布对齐。**

$$\mathcal{L}_{\text{JEPA}}^{(\text{dec})} = \mathbb{E}\Big[\mathrm{KL}\big(p_\theta(\cdot\mid z_y)\,\big\|\,p_\theta(\cdot\mid\hat z)\big)\Big]\quad\text{或}\quad\mathrm{CE}\big(D(\hat z),\,g(z_y)\big).$$

依据：§2.3 纤维几何 + §2.2.4(a) recon 损失。直接在可观测的 token 分布层对齐，同纤维 $\Rightarrow$ KL=0。

**(c) 拉回度量内积（黎曼 cosine）。**

$$\mathcal{L}_{\text{JEPA}}^{(\cos,\mathbf G)} = \mathbb{E}\left[1 - \frac{\hat z^\top \mathbf G\, z_y}{\sqrt{(\hat z^\top \mathbf G\,\hat z)\,(z_y^\top \mathbf G\, z_y)}}\right].$$

保留 cosine 的尺度无关性，把欧氏内积换成 $\mathbf G$ 内积。

**GPU 友好性对比。** 三者都无跨样本串行依赖，全是 batch 并行逐元素/矩阵乘运算，与 §2.6 的 token 层压缩、§4.3 的串行深度判据一致——没有变长循环。差异只在额外算子的形态：

| 方案 | 额外算子 | 内存 | 额外串行深度 |
|---|---|---|---|
| (a) 拉回距离 | JVP $\|J_D(z_y)\delta\|^2$，$\delta=\hat z-z_y$ | $O(Ld)$（无需显式 $\mathbf G$） | $O(1)$ |
| (b) 解码对齐 | 一次解码器前向 | $O(Ld)$ | $O(1)$ |
| (c) 拉回 cosine | 同 (a) 的 $\mathbf G$ 内积 | $O(Ld)$ | $O(1)$ |

细节：冒烟尺度 $d=64$ 时显式构造 $\mathbf G$（$64\times64$）比 JVP 更省（$d^2$ 标量、一次矩阵乘）；JVP 用 `torch.autograd.grad` / `torch.func.jvp` 批量并行，代价约一次反向。方案 (b) 多一次解码前向，但解码器是 §4.5 的 $O(L)$ 通路 + 位置混合，成本低于 attention 主干。**三者对 GPU 均友好、无串行瓶颈；差别是 (a)(c) 付一次 JVP 代价、(b) 付一次解码前向代价。** 关键工程注意：$\mathbf G$ 随解码器 $D$ 训练漂移，损失的地面度量（ground metric）不稳定，宜在 $D$ 相对冻结（如 Flow 阶段 $E_\xi$ 冻结后）启用，或对 $\mathbf G$ 做 stop-gradient。

#### 2.2.7 前端翻译层设计与潜空间维度 $d$ 的跨规模选型

**(a) 前端翻译层的设计要点。** 当前前端为文本 `nn.Embedding`（离散→连续嵌入）与图像 `patch_embed=Conv2d(stride=patch_size)`（非重叠 patch 化）。受三条契约约束——§4.5「通路/关系分离」（前端是纯通路、逐位置 $O(L)$）、§2.6「输出连续、不量化」、§3.2「薄物理翻译层」——文本 embedding 是离散 token 的唯一合理翻译，数学正确、无需替换。

图像前端有一处与 §2.7 命题 5 的张力需修正：单层非重叠 patch 化是「连续→离散」的提前硬切割，与命题 5 主张的「连续→连续降采样、损失靠分辨率、可逼近无损」不一致。两个改进方向（均属备选、须实测）：

1. **卷积 stem（重叠、多级 stride-2 卷积）** 替代单层非重叠 patch，保持连续降采样、patch 间重叠，消除 patch 边界伪影；
2. **把前端纳入 §2.6 的「先写后压」统一框架**：先连续降采样得稠密特征序列，再由 $\rho=\|v-Mk\|^2$ 判据决定保留位置，使图像前端的「有损」与 token 层的「$\rho$ 压缩」成为同一机制，消除「图像前端提前硬丢信息 vs 文本 token 层按 $\rho$ 自适应丢」的不对称。

注意：编码器前端 embedding（查表）与解码器读出头（线性打分，§4.2(a)）**不对称是正确设计**——前者「离散→连续嵌入」、后者「连续→离散判别」，不应 weight tying。

实现补强（B″-1，已落地）：图像 `patch_embed=Conv2d(..., bias=False)`，不在前端引入输入无关的加性共模，避免初始化期 patch 间余弦被压向 1。数学诊断与 Lean 机器证明见 §2.2.8.1（`InitCollapse.bias_inflates_cosine` / `bias_preserves_differences`）；文本前端为 `nn.Embedding`（无共享加性 bias），不需改动。

**(b) 潜空间维度 $d$ 与主干 $d_{\text{hidden}}$ 的比例选型。** 先区分两个易混的「$d$」：

- **主干 hidden 维度 $d_{\text{hidden}}$**：决定参数量与表达力，$P\approx 12\,n\,d_{\text{hidden}}^2$（标准 Transformer、FFN $4d$，不含 embedding 层）；
- **潜空间维度 $d$**：编码器输出 $Z\in\mathbb{R}^{L\times d}$ 的语义瓶颈维度，是 §2.6「已压缩精华」的落点。

当前 tiny/small/base 三者绑定（`dim` 同时是主干宽度与潜空间维度，[config.py](file:///home/simon-ma/JEPA/model/config.py) 的 `PRESETS`），这是小规模的简化；**大规模下应解耦**——主干宽、潜空间窄。

**比例约定：$d = d_{\text{hidden}} / r$，取 $r=4$（即 $d : d_{\text{hidden}} = 1:4$）**，可调范围 $r\in[4,16]$。冲生成（§4 解码/生成、不做 §5 自反馈）时潜空间 $d$ 需承载生成的中间表示，故从居中默认 $r=8$ 收紧到下限 $r=4$（$d$ 翻倍）；纯表征阶段可回到 $r=8$。模型放大后按此比例等比例缩放。依据：

1. **压缩定位**（§2.6）：潜空间是「已压缩精华」，$d$ 应明显小于主干；$r$ 太小（如 1:2）则潜空间冗余、压缩语义弱、信息率偏高；
2. **信息率充分**（§4.4）：$r$ 太大（如 1:32）则潜空间过窄、语义丢失、$\widehat{\mathrm{Var}}(Z\mid T)$ 抬升；
3. **业界 VAE 潜空间压缩比**（latent:hidden）集中在 $1:4$–$1:16$，$1:8$ 是居中、可等比例放大的安全默认；
4. **拉回度量秩约束**（§4.2(a)+§2.2.6）：$\mathrm{rank}(\mathbf G)\le\min(|V|,d)$，在现成多模态词表 $|V|\approx 15\text{万}$ 下 $d\ll |V|$，$\mathbf G$ 满秩、方案 (a)/(c) 不再受词表约束。

主干 $d_{\text{hidden}}$ 按业界成熟经验（GPT-3/LLaMA 同构）随参数量增长，潜空间 $d$ 按 $r=4$（冲生成，见 (b) 比例约定）等比例缩放：

| 规模 | 参数量 | 主干 $d_{\text{hidden}}$ | 层数 $n$ | 潜空间 $d$ | 词表 |
|---|---|---|---|---|---|
| tiny（CPU 冒烟） | ~0.87M | 64 | 2 | 64（冒烟绑定 $d=d_{\text{hidden}}$） | 字符级 |
| small | ~5.7M | 128 | 4 | 128（冒烟绑定） | 字符级 |
| base（冒烟/过渡） | — | 256 | 6 | 256（冒烟绑定，$L=64$） | 字符级 |
| 中型 0.3B | ~0.3B | 1024 | 24 | 256（$=d_{\text{hidden}}/4$） | 现成多模态 |
| 中型 1B | ~1B | 2048 | 24 | 512 | 现成多模态 |
| 中型 3B | ~3B | 3072 | 32 | 768 | 现成多模态 |
| 中型 7B | ~7B | 4096 | 32 | 1024 | 现成多模态 |

（冒烟三档与 [config.py](file:///home/simon-ma/JEPA/model/config.py) 的 `PRESETS` 一致：tiny `dim=64/depth=2`、small `dim=128/depth=4`、base `dim=256/depth=6`，此时潜空间维度尚未从主干解耦。）

**词表（tokenizer）选型——用现成 mask 预测模型词表，不自建 BPE。** 自建 BPE 脱离主流研究生态，直接复用带 mask id 的现成 tokenizer：

- **首选 LLaDA tokenizer**（`GSAI-ML/LLaDA-8B-Instruct` 或 `GSAI-ML/LLaDA-8B-Base`）：LLaDA 本身即 masked diffusion 模型，词表内置专用 mask token `<|md|>`（`mask_token_id=126336`，词表约 12.6 万、基于 Qwen2 扩展）；多模态方向已有 LLaDA-V（CVPR 2026）/ MMaDA 证明该 tokenizer 的 mask 机制可扩展到视觉；
- **备选 Qwen2.5-VL / Qwen3-VL tokenizer**：视觉特殊 token（`<|vision_start|>`、`<|image_pad|>` 等）已内置，但无专用 mask token，需 `add_special_tokens({'mask_token': '<|mask|>'})` 自补。

注意：本架构图像通道走连续潜空间（§2.6「$Z$ 全程连续、不量化」），**不引入** LLaDA-V / MMaDA 的视觉 VQ tokenizer（MAGVIT-v2 / SigLIP-VQ）；统一发生在连续 $Z$ 层（§3.2），不在离散 token 层。故只需文本侧 mask id，视觉侧沿用本模型的 `ImageEncoder` 连续 patch 化。

**LLaDA tokenizer 接入代码（对接 `CharTokenizer` 接口）。** 现有 `train.py` 通过 `tokenizer.pad_id / mask_id / vocab_size / encode / decode` 消费 tokenizer（`data_prepare/synthetic.py` 的 `CharTokenizer` 同构）。LLaDA 用如下包装类即可无缝替换：

```python
"""LLaDA tokenizer：对接现有 CharTokenizer 接口（pad_id/mask_id/vocab_size/encode/decode）。"""
from transformers import AutoTokenizer

class LLaDATokenizer:
    def __init__(self, model="GSAI-ML/LLaDA-8B-Instruct"):
        self.tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        if self.tok.pad_token is None:            # Qwen2 系兜底：用 eos 作 pad
            self.tok.pad_token = self.tok.eos_token
        if self.tok.mask_token is None:           # LLaDA 词表内置 <|md|>，此处仅兜底
            self.tok.add_special_tokens({"mask_token": "<|md|>"})
        self.pad_id = self.tok.pad_token_id
        self.mask_id = self.tok.mask_token_id     # = 126336
        self.vocab_size = len(self.tok)

    def encode(self, text, length):
        ids = self.tok.encode(text, add_special_tokens=False)[:length]
        return ids + [self.pad_id] * (length - len(ids))

    def decode(self, ids):
        keep = [i for i in ids if i not in (self.pad_id, self.mask_id)]
        return self.tok.decode(keep, skip_special_tokens=True)
```

接入点：`TextEncoder` 的 `nn.Embedding(vocab_size, dim)` 用 `vocab_size=len(tokenizer)`（约 12.6 万），`mask_text` 用 `tokenizer.mask_id` 替换被掩位置；`encode/decode` 与 `CharTokenizer` 完全同构，`train.py` 的 `tokenizer.pad_id/mask_id/vocab_size` 路径无需改动。

**词表扩展对比例的影响**：$d:d_{\text{hidden}}=1:4$ 的比例与 $|V|$ 大小无关（只要 $|V|\gg d$）。词表从字符级（合成语料）→ 12.6 万的实际影响只有两处：(i) embedding 层参数量 $|V|\times d_{\text{hidden}}$（7B 档约 $12.6\text{万}\times4096\approx5.2\text{亿}$，占 ~7.4%，需计入参数量预算或对 embedding 层单独处理）；(ii) 拉回度量秩上界从字符级放宽到 $\min(|V|,d)=d$，方案 (a)/(c) 不再受词表约束。

**结论（3B–7B）**：主干 $d_{\text{hidden}}=3072$（3B）/ $4096$（7B），潜空间 $d=768$（3B）/ $1024$（7B），即 $r=4$ 等比例缩放（冲生成，与 [config.py](file:///home/simon-ma/JEPA/model/config.py) `PRESETS` 一致），词表用 LLaDA 现成 tokenizer（内置 mask id）。潜空间 $d$ 的最终值仍须按 §2.2.6 的实验判据实测（$I(Z;Y)$ 饱和点 + $\widehat{\mathrm{Var}}(Z\mid T)$），比例 $r$ 可在 $[4,16]$ 内据实调整（纯表征阶段可回到 $r=8$）。

#### 2.2.8 防塌缩机制整合（三层总表 + 缺口与改进方向）

本小节把散落在 §2.2.4（表征层）、§3.4（模态层）、§3.7.3（算子层）、§2.6（ε 采样）与 §8.6（模态饥饿）的反塌缩机制整合为一张总表，并标注当前实现缺口与改进方向。**塌缩的共性根因**可归结为一句话：*模型找到一个使损失为零、却不携带输入信息的平凡解*——余弦目标与 EMA 的常数退化解（§2.2.4 ⚠️）、算子 $\tilde A_h\to0$ 一步抹信息的强收缩解（§3.7.3）、或跨模态 $\rho$ 裁掉整模态的「模态饥饿」（§8.6）。所有防线都在同一件事上使力：**强制表征 / 算子 / 模态保留输入依赖性**。

**三层总表（每行 = 一条防线；「缺口」= 当前实现相对数学契约的不足）。**

| 层 | 防线 | 数学表述 / 位置 | 代码 | 权重 | 缺口与改进方向 |
|---|---|---|---|---|---|
| 表征 | (a) 重建损失 | §2.2.4(a) 式 (34) | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) `recon_img_self/recon_txt_self` | `recon_weight=1.0` | 主力；图像为像素 MSE、文本为 CE。**改进**：可用 §2.2.6 拉回度量 / 解码器分布对齐替换欧氏 MSE（同纤维零惩罚） |
| 表征 | (b) 方差正则 | §2.2.4(b) 式 (36) | `variance_loss`（`var_weight`） | 0.1 | 只防「维度方差→0」，不防「低秩」。**改进**：方差下界可从固定 $\sigma=1$ 改为自适应/归一化方差 |
| 表征 | (b′) 高斯分布正则 | §2.2.4(b′) | `gauss_penalty`（`align_gauss_weight`，对齐空间） | 0.3 | **本次实装**：双端 $(σ²-1)²$ 替换 relu 单边下界（relu 在 σ≥1 饱和为 0、拉不回已塌缩的 std），零集={σ=1}、严格更强、连续不引入量化 |
| 表征 | (c) 协方差去相关 | §2.2.4(c) 式 (37) | `covariance_loss`（`cov_weight` token 序列 + `align_cov_weight` 对齐空间） | 0.1 / 0.3 | **本次补足**：原仅作用于对齐投影空间，token 序列 $Z$ 无去相关、可低秩塌缩；现已同时施加到摊平 token 序列 |
| 表征 | (d) CLS 读出头锚定 | §2.2.4(d) 式 (38) | `cls_readout`（`cls_readout_weight`）+ `anchor_image/anchor_text`（`anchor_frozen`） | 0.3 | **本次修复**：锚点由漂移的 EMA 目标 $Z_y$ 改为冻结初始化锚点 f₀，切断「在线塌缩→目标跟塌缩→锚点失守」连锁（Lean: `frozen_anchor_stationary`） |
| 表征 | DINOv3 Gram-anchoring | §3.4 | `gram_anchor_loss`（`gram_anchor_weight`） | 0.1 | **本次实装**：dense 特征 Gram 锚到冻结 f₀（Gram teacher）；塌缩时学生 Gram=全 1、与非塌缩 f₀ 差异>0 推开塌缩（Lean: `gram_anchor_excludes_collapse`） |
| 表征 | (e) readout 均匀性 | §2.2.8 修复 | `uniformity_loss` 直接作用于归一化 readout `img_cls`/`txt_cls`（[losses.py](file:///home/simon-ma/JEPA/training/losses.py) `readout_unif`，`readout_unif_weight`） | 0.0（默认关；推荐 0.2–0.3） | **本次修复**：塌缩精确发生点=均值池化 readout 的**方向**（fresh-init 未训练 cos 已 0.94、训练后 0.98；token 主干 rank-1 R²=0.37 未塌，被 N=1024 均值池化洗掉）。现有项都不直接惩罚 readout 方向：`psi_pooled_var` 是归一化前 pooled 的逐维方差、`align_unif` 在投影后。本项直接命中可观测坐标 `readout_cos_img`；无门控从 step 1 生效（同 `align_var`/`align_gauss`）；保 $Z$ 连续（Lean `Uniformity.unifLoss_continuous`，不引入量化）+ 塌缩点附近非零逃逸梯度（`Uniformity.twoPointUnif_strictly_decreasing_in_spread`，对比 `DistributionReg.gaussPenalty_hasDerivAt_collapse` 的梯度消失停滞）。tiny 冒烟（B=4，40 步）实测 `readout_unif` −0.97→−1.57（更负=readout 余弦下降、样本铺开）、`align_gauss` 0.97→0.92、`var` 0.61→1.10，loss 下降不破坏收敛 |
| 表征 | (f) readout 配对跨模态对齐 | §2.2.8 修复（命题 C） | `pair_readout_align`（`pair_readout_align_weight`）= $\frac1B\sum_k(1-\cos(\hat z^{\text{img}}_k,\hat z^{\text{txt}}_k))$ | 0.0（默认关） | **本次修复**：实测 `cross_cos_sim`（配对投影余弦）两 run 都从 0.51 降至 ~0——配对样本未拉近、两 readout 球面取向漂移。`readout_unif` 只推开同模态对，无项拉配对跨模态对。本项在归一化 readout 空间（$1-\cos=\frac12\|u-v\|^2$）拉近配对对，与 uniformity 作用在不相交的对上（Wang-Isola §2.2.9）；保 $Z$ 连续（Lean `Uniformity.pairAlign_continuous`）且不破坏塌缩排除（Lean `Uniformity.combined_excludes_collapse`：pairAlign≥0、塌缩处=0，uniformity 在非恒定处<0 仍逃逸）。光滑饱和、无新参数、GPU 友善 |
| 表征 | EMA + stop-gradient | §2.2.3 式 (31) | [representation.py](file:///home/simon-ma/JEPA/model/representation.py) `update_target` | $\mu=0.99$ | 必要但非充分（§2.2.4 ⚠️）；**改进**：可加入 target 更新动量调度（早期小 $\mu$ 更快追随、后期趋冻结） |
| 模态 | 交叉掩码 | §3.2 命题 6 / 式 (18) | `CrossMaskPredictor`（`cross_mask_weight`） | 1.0 | 防单模态坍缩。**本次实装**：图像已改 block mask（`block_mask`/`block_mask_patches`，Lean: `block_interior_no_shortcut`），文本切 BPE 后改 span mask（§2.2.1 表） |
| 模态 | PAC 锚定课程 | §3.4 式 (21) | `build_param_groups`/`apply_pac_schedule` | 分层 lr | 锚定 ≠ 冻结；当前 `pac_anchor_prob` 仅缩放损失权重（近似单模态投喂，§3.4.1 偏离 1） |
| 模态 | 跨模态 $\rho$ 反饥饿 | §8.6 式 (57) | `RhoCompressor.eps_keep_modal`（模态级下界）+ `eps_keep`（token 层 ε） | 0.0 / 0.02 | **已移除**（压缩子系统已删除）：原 `_enforce_modal_keep` 强制 $\mathbb E[\mathrm{keep}_{m,t}]\ge\varepsilon_m$；默认 0 关闭（随 `rho_compress` 启用） |
| 算子 | 谱夹层 | §3.7.3 式 (39) | [psco.py](file:///home/simon-ma/JEPA/model/psco.py) `make_contractive_a` | $\delta=0.05,\gamma=0.10$ | 上界保收敛、下界封死 $\tilde A_h\to0$；**已由 psco 冒烟验证** |
| 算子 | 不动点读出头锚定 | §3.7.3 防线 2 | `PsiLayer.readout`（`psi_readout_weight`） | 0.1 | 强制 $Z^*$ 携带输入信息 |
| 算子 | 方差正则 | §3.7.3 防线 3 | `psi_var`（`psi_var_weight`，`psi_reg` 门控） | 0.1 | 防算子不动点维度塌缩 |
| 算子 | $h$ 信息量约束 | §3.7.3 防线 4 | `psi_h_var`/`psi_h_cov`（`psi_h_var_weight`/`psi_h_cov_weight`，`psi_reg` 门控） | 0.8 / 0.3 | **本次实装**：对 $h$ 的 VICReg 方差+协方差，防 $h$ 塌缩为常数/低秩（h 塌缩最严重，var 提至 0.8；`psi_reg` 纯正则 S1/S2 全权重，不随 `psi_read` 薄接口打折） |
| 算子 | 轨迹非平凡性 | §3.7.3 防线 5 | `PsiLayer.first_step_disp` + `psi_nontriv`（`psi_nontriv_weight`/`psi_nontriv_eps`） | 0.1 | **本次实装**：瞬态段首步位移下界 hinge，防算子首步跳不动点 |

**改进方向的优先级排序（据「快速塌缩」的实际症状）。** 三条最高杠杆、最贴近现行契约的改进：

1. **完整 VICReg 落地到 token 序列 $Z$（本次已做）。** 方差 (b) 只保证「每维有方差」，不保证「维度间不冗余」；缺失协方差时表征可整体滑向一个低秩子空间而方差检验不报警——这是中等规模下最常见、最隐蔽的塌缩形态。补上 `cov_weight` 后 token 序列与对齐空间都具备「方差 + 去相关」，与 JEPA 余弦（不变量项）合成完整 VICReg。

2. **算子层 $h$ 的信息量约束 + 轨迹非平凡性（防线 4/5，本次已实装）。** §3.7.3 已把「塌缩本质 = 算子失去输入依赖性」说透；防线 4（对 $h$ 的 VICReg 方差+协方差）封死「$h$ 退化为常数 → $\Psi_h$ 变常值映射」，防线 5（瞬态段首步位移下界）封死「算子首步跳不动点 → 瞬态段/非线性残差失去梯度」。防线 4 作为纯正则 `psi_reg` 门控（S1/S2 全权重、目标不漂移无需薄接入）、防线 5 作为改端 `psi_change` 门控接入 §3.4.2 课程。

3. **BYOL 对齐头的 collapse-free 化（本次已做）。** 原 `BYOLHead` 用 LayerNorm 替代原文 BatchNorm（小 batch 更稳），却失去了 BN 的隐式反塌缩，靠 `align_var/align_cov/cls_readout` 补。现已**默认切 dinov3**（`DINOHead`：教师 EMA + centering + 锐化，centering 天然抑制教师输出塌缩，Lean: `centered_constant_is_zero`），并叠加 Gram-anchoring（锚定 dense 特征 Gram 到冻结 f₀）与高斯分布正则（(b′)，替换 relu 单边下界）。

**监控判据（早发现塌缩）。** 训练中应持续观测以下诊断量（[losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `stats` 已输出部分）：`z_std_img/txt`（每维跨样本标准差，趋 0 = 维度塌缩）、`cross_cos_sim`（配对余弦趋 1 且方差趋 0 = 全体表征坍为一点）、`align_var/align_cov`（对齐空间健康度）、`keep_ratio_img/txt`（ρ 是否空转）、以及 [train.py](file:///home/simon-ma/JEPA/training/train.py) 的 `grad_norm`（某分支梯度为 0 是塌缩前兆）。**〔设计断言〕** 塌缩的「预警阈值」（如 `z_std < 10^{-2}` 持续 $w$ 步）尚未形式化，依赖实测。

##### 防塌缩机制的冗余性分析（Lean 已验证，可据此简化）

对同一表征空间上同时启用的若干**二阶**防塌缩正则——方差 $\mathcal L_{\mathrm{var}}$（§2.2.4(b)）、高斯 $\mathcal L_{\mathrm{gauss}}$（§2.2.4(b′)）、协方差 $\mathcal L_{\mathrm{cov}}$（§2.2.4(c)）——以及分布目标 `score_anchor`（§2.2.9），存在可证的**蕴含（冗余）关系**。形式化见 [`lean-math/LeanMath/AntiCollapse/SecondOrder/AntiCollapseRedundancy.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/AntiCollapseRedundancy.lean)（有限 batch、纯 $\mathbb R$ 代数，不依赖测度论，与 `AntiCollapse/SecondOrder/EBReg.lean` 风格一致；`lake build` 通过、无 `sorry`/`axiom`，见 §1.0 对照表）。设居中 batch 的协方差矩阵为 $C\in\mathbb R^{d\times d}$，第 $j$ 维边际方差 $v_j=C_{jj}=\sigma_j^2\ge 0$。

**链 1 —— gauss 严格强于 var（同一空间）。** 单维零集：

$$\{\mathcal L_{\mathrm{var}}=0\}=\{\forall j,\,\sigma_j\ge 1\}\quad(\mathrm{relu}(1-\sigma)\text{ hinge}),\qquad
\{\mathcal L_{\mathrm{gauss}}=0\}=\{\forall j,\,\sigma_j=1\}\quad((\sigma^2-1)^2).$$

故 $\{\mathcal L_{\mathrm{gauss}}=0\}\subsetneq\{\mathcal L_{\mathrm{var}}=0\}$：**gauss = 0 ⟹ var = 0**，但反之不成立（witness $\sigma=2$：var=0、gauss=$(4-1)^2=9\neq0$，`var_not_imply_gauss_witness`）。⟹ **对齐投影空间 $g_\theta(\texttt{CLS})$ 上 `align_gauss`（默认 0.3）已隐含 `align_var` 的零集约束**，在最优处 `align_var` 冗余；但因 gauss 在 $\sigma\approx0$ 处逃逸梯度消失（见下 caveat），`align_var` 提供从塌缩盆地逃逸的非零梯度，故**默认并用** `align_var_weight=0.5$（gauss 负责收敛到 $\sigma=1$、var 负责从深度塌缩逃逸），并非置零——这与零集结论不矛盾，只是在优化动力学上多一条逃逸通道。

**链 2 —— 各向同性协方差 $C=I$ 统一三者。**

$$C=I \iff \bigl(\mathcal L_{\mathrm{gauss}}=0\;\wedge\;\mathcal L_{\mathrm{cov}}=0\bigr) \implies \mathcal L_{\mathrm{var}}=0.$$

即「对角全 1（gauss）∧ 非对角全 0（cov）」**精确刻画**各向同性协方差（`gauss_cov_zero_iff_isotropic`）。而 EBReg `score_anchor` 的目标分布是 $\mathcal N(0,I)$，其协方差恰为 $I$；故当 score_anchor 在某空间收敛到 $\mathcal N(0,I)$ 时，该空间上 **var / gauss / cov 同时归零**（`score_anchor_target_subsumes_second_order`）。⟹ **`score_anchor` 是「主」正则**：收敛后在同一空间上蕴含全部二阶正则；`var`/`cov`/`gauss` 是它的二阶近似与**早期兜底**——score_anchor 现由独立参数 `score_anchor_start` 控制（默认 0.0=全程开启，与课程阶段解耦，见 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `score_anchor_gate`）；score 头改小非零初始化后最初几步 $s\approx O(0.02)$、score_anchor 梯度尚弱，此窗口靠二阶正则守住表征健康度。

**不可过度简化（证伪反向蕴含，防误删）。** gauss（管对角）与 cov（管非对角）**互补、不可互替**：

- gauss ⇏ cov：witness $C=\bigl[\begin{smallmatrix}1&1\\1&1\end{smallmatrix}\bigr]$（对角全 1 ⇒ gauss=0，但非对角=1 ⇒ cov=1≠0，`gauss_not_imply_cov_witness`）；
- cov ⇏ gauss / var：常数塌缩 batch 的 $C=0$（cov=0，但 $v_j=0$ ⇒ var=gauss=1≠0，`cov_not_imply_gauss_witness`）。

故**唯一安全删减是被 gauss 蕴含的 `align_var`（对齐空间）**；`align_cov` 必须保留，`align_gauss` 必须保留；token 序列 $Z$ 上的 `var`/`cov` 也必须保留——那里没有对齐空间的 `align_unif`/`cls_readout` 等非二阶逃逸项，且 score 头冷启动最初几步 score_anchor 梯度尚弱，二阶正则是早期兜底，加之小 batch（$B\le 3$）下二阶统计估计噪声大，不能再减。

> **梯度动力学 caveat：零集冗余 ≠ 优化冗余。** 上述蕴含是**零集**（$\{\cdot=0\}$）层面的结论，描述全局最优处的关系。但 gauss $(\sigma^2-1)^2$ 在 $\sigma\approx0$ 处梯度 $\approx 0$（平坦，$\partial_\sigma\mathcal L_{\mathrm{gauss}}\propto 4\sigma(\sigma^2-1)\to0$），而 var `relu(1-σ)` 在 $\sigma<1$ 处梯度恒为 $-1$（强逃逸信号）——故若对齐空间发生**深度塌缩**（所有维度 $\sigma\to0$），仅靠 gauss 拉不回。**实测（jepa_fix5，3B，batch=2/grad_accum=3）已复现此症**：`align_gauss` 钉在 1.0、`align_std` 卡在 ~0.01 长达 100+ 步。据此把 `align_var_weight` 从 0.0 调回与 gauss 并用：fix6 默认 0.2（jepa_fix6 实测 3B 真机仍塌缩，`align_std` 卡在 ~0.02、`align_gauss` 钉 ~0.998 不动）⇒ fix7 提至 0.5 加强逃逸，验证是否纯逃逸强度不足（gauss 收敛到 $\sigma=1$ + var 逃逸），并由 `align_unif`（均匀性，`uniformity_weight=0.1`）、`cls_readout`（锚定冻结 f₀，`cls_readout_weight=0.3`）与 dinov3 centering 提供非二阶逃逸通道。

> **实现补强（2026-11-30，针对实测塌缩复发，与本 caveat 直接对应）。**
> 1. **有效 batch 统计合并**（[losses.py](file:///home/simon-ma/JEPA/training/losses.py) `forward_losses` + [jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) `_ac_buf_i/_ac_buf_t` + [train.py](file:///home/simon-ma/JEPA/training/train.py) `_reset_ac_buffer`）：per-microbatch 的 micro-batch $B$ 受显存限制常为 2–3，二阶统计估计噪声极大；`grad_accum` 只累加梯度、不合并统计，有效 batch 并未真正变大。现把同一 accum 窗口内**先前** microbatch 的对齐投影（detach，不回传梯度）与当前投影（带梯度）拼接，在 $B_{\mathrm{eff}}=$ 窗口累计样本数上估计 var/gauss/cov/uniformity，当前样本获得基于更大样本的反塌缩梯度（与 BatchNorm 同语义：统计量跨样本共享、梯度只回传当前样本）。窗口由 train.py 每 optimizer step 重置；`grad_accum=1` 时缓冲恒空，退化为原行为（向后兼容）。
> 2. **score 头冷启动修复**（[flow.py](file:///home/simon-ma/JEPA/model/flow.py) `VelocityField.score_head`）：零初始化时 `score_head.weight=0$，共享主干通过它拿到的梯度 $=W^\top\!\cdot\,\text{upstream}=0$；主预训 `flow_in_pretrain=False` 时主干唯一梯度来源是 `score_dsm`，故零初始化下主干与 score 头都学不动（实测 `score_dsm` 钉在 init 地板 $\mathbb E\|\varepsilon\|^2\approx2.0$、112 步不降）。改为小非零初始化 $\mathcal N(0,0.02^2)$，从 step 0 给主干非零梯度；`score_anchor` 现全程开启（`score_anchor_start` 默认 0.0，与课程阶段解耦），初始 $s\approx O(0.02)$ 的小偏置使 score_anchor 从 step 0 即给主干非零梯度，DSM 几步内训出非零 score，「拉向 0」窗口极短、被 var 正则抵消（实测全程开启未加剧塌缩，见 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) `curriculum_stage` 注释）。
> 3. **软对齐权重 warmup（fix8，针对实测梯度失衡）**（[losses.py](file:///home/simon-ma/JEPA/training/losses.py) `align_weight_schedule` + [config.py](file:///home/simon-ma/JEPA/model/config.py) `align_warmup_steps`）：fix7 把 `align_var_weight` 0.2→0.5 后 3B 真机仍零改善，梯度诊断定位了真因——**`align`（DINO 软对齐）对投影器/编码器的梯度范数是 `align_var` 的 ~1560× / 是 `align_gauss` 的 ~5100×**（0.3b，batch=2 实测：‖∇align‖_proj=3.60e2 vs ‖∇align_var‖_proj=2.31e-1），且**编码器初始化即退化**：两个不同随机输入的 CLS 余弦 ≈0.93、投影跨 batch std≈0.06。故训练首步对齐梯度过强，直接把起步退化的表征锁死在塌缩盆地，逃逸项即便权重 ×2.5 也被完全淹没（权重调节需 ~1000× 才能追平，会毁掉对齐任务）。fix8 给 `align_weight` 加线性 warmup：前 `align_warmup_steps`（默认 500）步从 0 ramp 到 0.1，让反塌缩（var/gauss/uniformity/cls_readout）先把表征铺开，再逐步介入对齐——直接攻击测得的梯度失衡。`align_warmup_steps=0` 退回旧行为（向后兼容）；有效权重 `align_w` 记入 TensorBoard 统计 `train/align_w` 可观测。判定：若 warmup 期 `align_std` 上升、`align_gauss` 跌破 0.99，则逃逸足以克服 init 退化、梯度失衡是主因；若 `align` 介入后又塌缩，则 init 退化是硬伤，须进一步修编码器初始化（方案 B″）。
> 4. **编码器初始化退化的数学诊断（B″，Lean 验证）**：fix8 已证伪 warmup 假说（`align_w≈0.02` 时 `align_gauss` 仍钉 ~0.99、`align_std` 卡 0.02–0.04，`cross_cos_sim`/`z_std_img` 反退化），真因是**编码器初始化即退化**。逐层追踪 + Lean 形式化（`lean-math/LeanMath/AntiCollapse/SecondOrder/InitCollapse.lean`，无 sorry、整项目 `lake build` 0 错误）证明三条根因统一服从余弦主引理 $\cos(u,v)\ge 1-\|u-v\|^2/(2\|u\|\|v\|)$（`InitCollapse.cosine_lower_bound`）：① `patch_embed` 非零 Conv2d bias 给所有 patch 加输入无关常数 $c$，配对差分与 $c$ 无关但范数被 $c$ 主导 → 余弦→1（`InitCollapse.bias_inflates_cosine`；实测 patch meanpool cos 0.83→−0.08 当 bias 置零）；② 32 层残差主干激活范数爆炸（|cls| 1.6→188），差分有界而范数增长 → 余弦→1（`InitCollapse.residual_norm_growth` + `InitCollapse.bounded_diff_large_norm_collapse`）；③ CLS 结构饥饿（仅 2 层 attn 喂信息、30 层因果 SSM 不刷新位置 0）。评估：B″-1（`patch_embed` `bias=False`，零成本单因子）必要且合理；B″-2（激活范数有界化）必要但朴素残差缩放会冻死 CLS/文本（已实测证伪），须保留 readout 对输入扰动的访问；**去 CLS、改用 token 池化读出**可同时消除根因③并简化 Z 前结构、GPU 友善（少一参数、无新算子、$Z$ 仍连续 §2.6），是推荐的协同方向。完整推导与方案评估见 §2.2.8.1。
> 5. **把 AC buffer 扩展到 $h$ 空间（命题 B，Lean 验证）**（对应 [jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) `_ac_buf_i/_ac_buf_t` + [train.py](file:///home/simon-ma/JEPA/training/train.py) `_reset_ac_buffer` + [losses.py](file:///home/simon-ma/JEPA/training/losses.py) `psi_losses`）：第 1 条的有效 batch 合并目前只覆盖 `align_*` 投影，**不覆盖算子层的 $h$**。防线 4（`psi_h_var`/`psi_h_cov`，权重 0.8/0.3，§3.7.3）的逃逸梯度因此建立在 microbatch $B=2$ 的方差估计上，噪声极大。把同一 accum 窗口内先前 microbatch 的 $h$（detach，不回传梯度）与当前 $h$（带梯度）合并，在 $n=\mathrm{grad\_accum}\cdot B$ 上估计方差/协方差，与第 1 条同语义。形式化见 [`lean-math/LeanMath/AntiCollapse/ReadoutCollapse/AcBufferH.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/ReadoutCollapse/AcBufferH.lean)（有限 batch、纯 $\mathbb R$ 代数，`lake build` 通过、无 `sorry`/`axiom`）：
>    - **定理 B1（有限全方差公式，`law_total_variance`）**：把样本划分为两组（两个 microbatch）$s_1,s_2$，合并方差 $=\frac{c_1}{n}\mathrm{var}(s_1)+\frac{c_2}{n}\mathrm{var}(s_2)+\frac{c_1c_2}{n^2}(m_1-m_2)^2$，末项 $\ge0$（`pooled_recovers_between`）。即 per-microbatch 估计**漏掉组间信号**，合并 buffer 把它补回。
>    - **定理 B2（样本方差的有界差分，`variance_bounded_difference`）**：改动一个样本 $\delta$，方差变化量精确等于 $\frac{2\delta}{n}(x_k-\bar x)+\frac{\delta^2(n-1)}{n^2}$；绝对值 $\le\frac{|\delta|}{n}(2|x_k-\bar x|+|\delta|)=O(|\delta|/n)$（`variance_stability_bound`）。每个样本对方差估计的确定性扰动界为 $O(|\delta|/n)$；这不等于实际梯度方差按 $1/n$ 下降或训练必然更稳，后者还需 iid/矩条件与具体梯度估计量分析。
>    - 概率强化（mathlib `ProbabilityTheory.meas_ge_le_variance_div_sq`，Chebyshev）：样本方差估计量的方差 $\sim\sigma^4/n$，故 $P(|\hat V-\sigma^2|\ge\varepsilon)\le O(1/n)$——$n$ 从 $B=2$ 扩到 $\mathrm{grad\_accum}\cdot B$ 后，逃逸梯度估计的噪声按 $1/n$ 下降并集中。
>    - **必要但不充分，须与命题 A 配对**：单独扩大 $n$ 只降低估计噪声，不改变「读出本身已塌缩、无信号可估」的事实（若 $h$ 的真值方差 $\approx0$，再大的 $n$ 估出来仍是 $\approx0$，逃逸梯度恒为 0）。align 梯度对 `align_var`/`align_gauss` 的 ~1560×/~5100× 主导（见上 caveat）意味着：必须先用命题 A 恢复读出信号方差（让 $h$ 的真值方差非零），再用命题 B 把逃逸梯度的估计噪声降到足以对抗 align 主导。执行顺序即「先 A（mean-pool→attn-pool），再 B（AC buffer 扩到 $h$）」。
>    - **GPU 优化（验证过程中发现）**：$h$ 的反塌缩只需 1 阶/2 阶矩（均值与方差/协方差），无需保留全部 $n\times d$ 张量。把 AC buffer 从「Python list + `torch.cat`」改为 **Welford 在线算法**（维护运行和 $\sum h$ 与运行平方和 $\sum hh^\top$，或数值更稳的 running mean + $M_2$），每来一个 microbatch 做一次 elementwise 更新，避免存储整个 buffer 与大 `cat` 分配；纯逐元素运算、GPU 友好，且 CPU 冒烟路径不变（三档可扩展 ✅）。
> 6. **readout 均匀性正则（命题 A 补，§2.2.8 修复，Lean 验证）**（对应 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) `readout_unif` + [config.py](file:///home/simon-ma/JEPA/model/config.py) `readout_unif_weight` + [train.py](file:///home/simon-ma/JEPA/training/train.py) `--readout-unif-weight`）：上面 1–5 项都不直接惩罚**归一化 readout 的方向**——`psi_pooled_var`/`psi_pooled_cov` 作用在归一化前 pooled 的逐维矩、`align_unif` 作用在投影后。但塌缩精确发生在 readout 方向：fresh-init 未训练 `readout_cos_img` 已 0.94、训练后 0.98，而 token 主干 rank-1 R²=0.37 未塌——是 N=1024 均值池化把健康的 token 多样性洗成了方向一致。本项把 `uniformity_loss` 直接作用在 L2 归一化的 `img_cls`/`txt_cls`（投影前），命中可观测坐标 `readout_cos_img`：
>    - **无门控、从 step 1 生效**（同 `align_var`/`align_gauss`，[losses.py](file:///home/simon-ma/JEPA/training/losses.py) `forward_losses` 直接加进总损失与 `scalars`），不依赖阶段门控 ramp。
>    - **不拼 AC buffer**：两点均匀性在 $B=2$ 非退化（Lean `Uniformity.twoPointUnif_strictly_decreasing_in_spread`），恰是本配置 microbatch，无需像 `align_var`/`gauss` 那样扩有效 batch 才能产生非零逃逸梯度。
>    - **保 $Z$ 连续契约**（Lean `Uniformity.unifLoss_continuous`，$n\neq0$）：exp/求和/除法/log 复合、log 自变量恒正，不引入量化或离散瓶颈。
>    - **逃逸梯度对比**：`align_gauss` 的 `gaussPenalty` 在塌缩点 $\sigma=1$ 梯度为 0（Lean `DistributionReg.gaussPenalty_hasDerivAt_collapse`），拉不回已塌缩的 std；而均匀性沿「两样本分开」方向处处严格下降（`twoPointUnif_strictly_decreasing_in_spread`），无此梯度消失停滞——前移到 readout 是更优逃逸通道。
>    - **默认权重 0 = 关闭，向后兼容**；tiny 冒烟（B=4，40 步，`--readout-unif-weight 0.2`）实测 `readout_unif` −0.97→−1.57（更负⇒readout 余弦下降、样本在球面上铺开）、`align_gauss` 0.97→0.92（未钉 0.995）、`var` 0.61→1.10，loss 4.56→2.94 下降、无 NaN，确认不破坏收敛。远程 3B ~100 步验证见训练日志。
> 7. **readout 空间配对跨模态对齐（命题 C，Lean 验证）**（对应 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) `pair_readout_align` + [config.py](file:///home/simon-ma/JEPA/model/config.py) `pair_readout_align_weight` + `--pair-readout-align-weight`）：实测（`jepa_scratch_readout_unif` 与 `jepa_scratch_fix2b`，3B）配对投影余弦 `cross_cos_sim` 从 0.51 单调降至 ~0（fix2b 0.088、readout_unif −0.006 at step 100）——配对样本未被拉近、两个 readout 球面的相对取向漂移。根因：`readout_unif` 在 img 球面与 txt 球面上各自推开**同模态**样本对，但没有任何项直接耦合两个球面、把**配对跨模态**对拉到一起（DINO 软对齐 `align` 作用在投影后、warmup 期权重极低（step 100 仅 0.02），centering 还稀释配对信号）。补上 readout 空间的配对对齐：
>    $$\mathcal{L}_{\text{pair-readout}}=\frac{1}{B}\sum_{k=1}^{B}\bigl(1-\cos(\hat z^{\text{img}}_{k},\hat z^{\text{txt}}_{k})\bigr),\qquad \hat z=z/\|z\|.$$
>    - **与 `readout_unif` 作用在不相交的对上**：uniformity 推开同模态对（img-img / txt-txt），pair-readout 拉近配对跨模态对（img$_k$-txt$_k$），二者不直接冲突——正是 Wang-Isola「对齐 + 均匀性」框架（§2.2.9）在跨模态 readout 空间的落地。
>    - **readout 已 L2 归一化**（[encoder.py](file:///home/simon-ma/JEPA/model/encoder.py) `F.normalize`），故 $1-\cos=\tfrac{1}{2}\|u-v\|^{2}$，与平方距离等价（因子 2 并入权重）；光滑、自然饱和（$\cos\!\to\!1$ 时损失与梯度都 $\to 0$，不会过拉已对齐对），优于带 kink 的 hinge 下界或需负样本/温度的 InfoNCE（AGENTS.md 规则 4：选更简洁稳定、GPU 更友善的方案）。
>    - **保 $Z$ 连续契约**（Lean `Uniformity.pairAlign_continuous`）：平方距离是多项式，cos 在非零向量上连续；readout 范数恒为 1（分母有界远离 0），不引入量化瓶颈，满足 §2.6。
>    - **不破坏塌缩排除**（Lean `Uniformity.combined_excludes_collapse`，配套 `pairAlign_nonneg` / `pairAlign_self_zero` / `pairAlign_continuous`）：pair-readout 恒 $\ge 0$、完美配对（$\hat z^{\text{txt}}_k=\hat z^{\text{img}}_k$）时 $=0$（对齐项单独无法检测塌缩，同 `align_loss_collapse_zero`）；而 `readout_unif` 在任何非恒定 readout 处严格 $<0$（`unifLoss_nonconstant_neg`）。取「配对铺开」方向——两模态同步分开同一批样本、保持 $\hat z^{\text{txt}}_k=\hat z^{\text{img}}_k$——则 pair-readout 沿该方向恒为 0、不抵抗，uniformity 严格下降，故 $\mathcal{L}_{\text{unif-img}}+\mathcal{L}_{\text{unif-txt}}+\lambda\,\mathcal{L}_{\text{pair-readout}}<0=$ 塌缩值，对任意 $\lambda\ge 0$ 塌缩都不是该和的极小。即加入配对对齐不会把表征重新锁死到塌缩点。
>    - **边界情形 $B=1$**：uniformity 自返 0（$B<2$，`Uniformity` 两点退化已处理），pair-readout 仅剩单配对的 $1-\cos$，良定义无 0/0。
>    - **GPU 友善**：`F.cosine_similarity`（$[B,d]\!\to\![B]$）`.mean()`，无新参数、无串行瓶颈、bf16 友好，三档（tiny/small/3B）通用。
>    - **默认权重 0 = 关闭，向后兼容**。
> 8. **P2 反塌缩加强——自适应 gauss 目标被 Lean 否定，按规则 3 拒绝**（对应 Lean `DistributionReg.gaussAdaptive_*`）：实测 `align_std≈0.085` 远低于 `gauss_penalty` 固定目标 σ=1，`align_gauss≈0.97` 近饱和，一个诱人修法是把目标改成「当前 std 的 EMA」使惩罚「可达 0」。推导：令目标 $\sigma^*=\sigma$（EMA 跟踪当前 std 的极限），则 $\mathcal{L}_{\text{gauss-adaptive}}=(\sigma^2-\sigma^2)^2\equiv 0$。Lean 证伪（`gaussAdaptive_zero` / `gaussAdaptive_hasDerivAt_zero` / `gaussAdaptive_cannot_separate_collapse`）：该惩罚**恒为 0、处处导数为 0**，在塌缩处 = 0（与健康处无差别），完全丧失塌缩分离信号（对比固定目标 `gaussPenalty 0 = 1 > 0`，`gaussPenalty_collapse`）与逃逸梯度（固定目标在 σ=0.085 处导数 $4\sigma(\sigma^2-1)\approx-0.34$ 仍提供恢复力）。**结论：自适应目标严格削弱反塌缩，按 AGENTS.md 规则 3（否定即停止改进）不得实施。**
>    - **安全替代（不引入新命题，无需新 Lean）**：固定目标 gauss 是正确的——`align_std≈0.085` 与目标 1.0 的差距是 embed 头的初始化尺度，**不是塌缩**（gauss 梯度在 0.085 处非零、仍在调节）。残留风险仅是 `align_gauss` 会否在长程（>500 步、align warmup 完成后）重新爬向 0.99——这是经验问题，需长程数据回答。因此 P2 的实际动作是：(i) 用新增的 `readout_cos_txt` 可见性 + `cross_cos_sim` 监控长程；(ii) 把已证安全的 `readout_unif_weight` 从 0.2 提到 0.3 做对比（纯调权重旋钮，作用于已 Lean 验证的 `unifLoss`，不新增命题）；(iii) 若长程显示 `align_gauss` 仍爬向 0.99，再考虑在 readout 空间叠加更高阶去相关（届时另走 math+Lean 门禁）。当前不实施任何未证结构改动。
> 9. **P3 小 batch 反塌缩——σ 的 EMA 平滑估计量（目标固定 =1，非自适应目标），Lean 验证**（对应 Lean `EmaVarianceEstimator.*` + [losses.py](file:///home/simon-ma/JEPA/training/losses.py) `align_ema_var` + [jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) `_ema_var_buf_i/_ema_var_buf_t` + [config.py](file:///home/simon-ma/JEPA/model/config.py) `align_ema_alpha` / `align_ema_weight`）：
>    - **触发条件**：第 8 条 (iii) 预留「若长程显示 `align_gauss` 仍爬向 0.99，则另走门禁」。3B 真机（`align_normalize` 已落地，B=2 / `grad_accum`=3）实测 step 75–175 `align_gauss` 钉 ~0.97、`align_std` 卡 ~0.10（`align_var`≈0.90 ⟹ `relu(1−σ)`=0.90 ⟹ σ≈0.10），token / psi 空间同步卡 σ≈0.1，确认长程未自愈。dev 探针（tiny，与 3B 同构，不占远程 GPU）复现并锁定根因：B=2 时经验协方差秩 ≤2（≪d），所有逐维二阶统计量（var/gauss/cov）秩亏且估计噪声 ∝1/B，逃逸梯度方向被淹没；叠加 gauss 在 σ→0 梯度消失（`LowVarianceEquilibrium`），双重锁死。
>    - **已排除的方案（探针证据，避免重走）**：① 把 AC buffer 改为持久环形（maxlen=K 跨 optimizer step）→ **更差**，崩到 σ≈0.004：detach 旧投影逐渐变塌缩态，与当前拼接后统计量「看起来健康」，逃逸不触发（**陈旧掩盖**，与命题 B「补回组间信号」的前提冲突——命题 B 的 buffer 是同一 accum 窗口内、模型近似冻结；跨 step 模型已显著漂移，detach 历史不再代表当前分布）。② 跨模态 InfoNCE（xmodal）→ 崩到 σ≈0.008：InfoNCE 尺度不变、无幅度锚 ⇒ 找最小范数解，且 B=2 仅 1 个负样本拉不开方向。③ 标量幅度锚 `mean(rep²)→1` → 幅度 ✓ 拉到 1.0 但 **σ↓到 0.05**：**幅度-秩解耦**，总能量固定但能量塌进低秩子空间（标量锚管不了方向/秩，而逐维协方差在 B=2 秩亏无法约束其余 d−2 维）。
>    - **方案**：保持目标固定 τ=1（与 gauss 一致、各向同性单位方差、构造上满秩），但**估计量**改用指数移动平均（EMA），而非当前 microbatch 的瞬时逐维方差：
>      $$V_t = \alpha\,\hat v_t + (1-\alpha)\,V_{t-1},\qquad \mathcal{L}_{\text{ema-var}} = w\cdot\tfrac{1}{d}\sum_j (V_{t,j}-1)^2,$$
>      其中 $\hat v_t$ 是当前 microbatch 的逐维方差估计（带梯度，仅它回传），$V_{t-1}$ 是上一步 EMA（detach，不回传梯度），$\alpha\in(0,1]$。α=1 退化为瞬时估计（现状），向后兼容。
>    - **为什么不违反 P2（关键区分）**：P2 否定的是**目标** $\sigma^*=\mathrm{EMA}(\sigma)$（自适应），此时 $\mathcal{L}=(\sigma^2-\sigma^2)^2\equiv 0$。本方案**目标固定 =1**，EMA 只作用于**估计量** $V_t$（降低其方差），损失 $\mathcal{L}=(V_t-1)^2$ 不恒为 0（命题 9.4 反例：取 $\hat v_k\equiv 0$，则 $V_t\to 0$，$\mathcal{L}\to 1\neq 0$），保留塌缩分离信号与逃逸梯度。
>    - **数学命题（Lean 验证，`lean-math/LeanMath/AntiCollapse/SecondOrder/EmaVarianceEstimator.lean`，无 `sorry`/`axiom`，整项目 `lake build` 通过）**：
>      - **9.1 闭式解（`closed_form`）**：$V_t = \alpha\sum_{k=0}^{t}(1-\alpha)^k \hat v_{t-k} + (1-\alpha)^{t+1}V_0$（归纳，纯 $\mathbb{R}$ 代数）。即 EMA 是观测的指数衰减加权和 + 消失的初值项。
>      - **9.2 权重归一化（`weight_sum_one` / `init_term_tendsto_zero`）**：$\alpha\sum_{k=0}^{t}(1-\alpha)^k = 1-(1-\alpha)^{t+1}\to 1$；故 $V_t$ 是 $\hat v$ 的凸组合，$t\to\infty$ 时初值项 $(1-\alpha)^{t+1}V_0\to 0$（因 $|1-\alpha|<1$，`pow_tendsto_zero`）。⟹ $V_t$ 跟踪 $\hat v$ 的局部均值，渐进无偏。
>      - **9.3 稳态方差衰减因子（`weight_sq_sum_tendsto` + 概率引用）**：权重平方和 $\sum_{k=0}^{t}(1-\alpha)^{2k}\to 1/(1-(1-\alpha)^2)=1/(\alpha(2-\alpha))$（几何级数极限，Lean `Tendsto`）。结合独立观测方差可加性（mathlib `ProbabilityTheory`，与命题 B 引用 Chebyshev 同方式），稳态 $\mathrm{Var}(V_t)\to \gamma^2\!\cdot\!\alpha^2/(\alpha(2-\alpha))=\gamma^2\!\cdot\!\alpha/(2-\alpha)$，$\gamma^2=\mathrm{Var}(\hat v)$。衰减因子 $\alpha/(2-\alpha)$：α=1 ⟹ 1（退化回瞬时，无降噪）；α→0 ⟹ 0（噪声全消但梯度也被 α 稀释至 0，见 9.5）；α=0.2 ⟹ ≈0.11（噪声降 ~9×）。这是「EMA 降估计噪声」的精确量化，且**不靠拼接样本成 buffer**——无陈旧掩盖：$V_t$ 跟踪当前模型，模型塌缩则 $V_t$ 滞后跟随下降，损失随之上升并触发逃逸。
>      - **9.4 固定目标非恒零 vs 自适应目标恒零（`fixed_target_nonzero` / `adaptive_target_vanishes`）**：固定目标 $\mathcal{L}=(V_t-1)^2$ 存在观测序列使其 ≠0（$\hat v_k\equiv 0$ ⟹ $\mathcal{L}\to 1$），塌缩态与健康态可分；自适应目标 $\mathcal{L}=(V_t-V_t)^2\equiv 0$ 处处导数 0（P2 标量版复述，与 `DistributionReg.gaussAdaptive_*` 一致）。
>      - **9.5 对当前观测的梯度非零（`grad_sensitivity`）**：$\partial\mathcal{L}/\partial\hat v_t = 2\alpha(V_t-1)$。只要 α>0 且 $V_t\neq 1$ 即非零——EMA 平滑后只要真值未达目标，梯度持续作用（不像瞬时 gauss 在 $\hat v_t=1$ 处单步消失）。**诚实边界**：这是对「估计量观测 $\hat v_t$」的灵敏度，不是对「单个样本」的灵敏度；单样本梯度在全塌缩（所有样本相同）时仍因 $\partial\mathrm{var}/\partial x\propto(x_k-\bar x)=0$ 而消失（`LowVarianceEquilibrium`）。故 EMA 负责**降噪声**（让逃逸梯度方向可靠），`align_var`（relu hinge，梯度恒 −1）负责**非消失逃逸**，二者配对——本项不替代 `align_var`，只增强 gauss/var 的估计可靠性。
>    - **探针证据**（tiny 探针：B=2，从 scratch，align warmup 开，400 步）：α=0.05 / w=10 把 eval σ 从 0.11 持续拉到 **0.258**（seed 0），α=0.2 / w=3 拉到 0.225（seed 42）；同期 baseline 端值 0.137 / 0.156。B=2 端值噪声大、最优 α 跨 seed 有波动，但方向明确，是所有被测方案中唯一能稳定突破 0.2 的。
>    - **保 $Z$ 连续契约**：EMA 是线性递推（加法、数乘），$(V-1)^2$ 是多项式，均连续；不引入量化、离散瓶颈，detach 只切断历史对梯度的回传、不切断前向信息流（与 BatchNorm 的 running stats 同语义），满足 §2.6。
>    - **GPU 友善 / 三档同构**：EMA buffer 是 $[d]$ 向量（align 维度），每步一次 elementwise `lerp`，无 `cat`、无大张量分配，bf16 友好；tiny / small / 3B 共用同一实现，α=1 时 buffer 恒不生效（纯 CPU 冒烟路径不变）。
>    - **默认关闭 = 向后兼容**：`align_ema_alpha` 默认 1.0（= 瞬时估计，现状），`align_ema_weight` 默认 0.0；需显式开启才生效，与现有 `align_var`/`align_gauss` 并用（不替换）。
>    - **3B 真机验证：负结果，标记为死路（仅保留为可选诊断项，不再作为逃逸方案推进）**。部署 run `jepa_scratch_ema`（α=0.1、w=10、`align_normalize=True`，B=2 / `grad_accum`=3），TB 事件同 step 对比旧 baseline `jepa_scratch_alignnorm`：step 75 `pooled_std_txt` EMA=0.112 vs OLD=0.253（**更差**）、`align_gauss` 0.989 vs 0.974（**更差**）、`align_ema_v≈0.008`（估计量 v̂ 塌到 ~0，而非目标 1）、`align_ema_var` 连续 85 步纹丝不动 ≈0.99。run 无 checkpoint（save-every=250，仅到 step 75），已停。
>      - **根因（9.5 诚实边界的致命化）**：v̂ 由 `v_cur = pool.var(dim=0)` 更新，在深度塌缩点 $\partial v_{\text{cur}}/\partial\text{pool}\propto 2(\text{pool}-\bar{\text{pool}})/B\to 0$，逃逸梯度消失 → EMA 无法把表征推出塌缩盆地。tiny 探针（9. 探针证据）能拉到 σ=0.258，是因为 tiny 未完全塌缩、残差梯度非零；3B 塌缩更彻底、更早进入零梯度区，EMA 的降噪声收益无法补偿「单样本梯度恒零」的结构缺陷。这正应验了 9.5 的边界声明——它不是良性近似，而是规模化下的失败模式。结论：EMA 不提供规模化逃逸，保持 `align_ema_weight=0.0` 默认关闭，代码仅作可选诊断保留。
> 10. **冻结参考集（frozen reference bank）——tiny 负结果，标记为死路**（tiny 探针：B=2 从 scratch，align warmup 开，250 步）：把当前 batch 表征 `rep` 与固定参考集 $R$（fresh-init 模型在 $K{=}32$ 样本上的 embed 投影，detach、永不更新）拼接，在 concat 上算二阶统计，意图是 $R$ 不随 batch 塌缩 ⇒ 全塌缩时逃逸梯度非零。四组候选全部差于 baseline（end σ：baseline 0.081；I frozen_ref+xmodal 0.041；I2 frozen_ref only **0.005** 灾难性塌缩；J ref+anchor+xmodal 0.026）。
>     - **根因**：$R$ 取自未训练模型，本身就是退化塌缩态（探针实测 `ref_i σ=0.0759`；fresh-init readout cos≈0.94，见 B″ 根因）。用塌缩参考集充当「健康目标」，反而把当前表征拉向塌缩。要让 frozenref 生效，$R$ 须来自已健康模型（鸡生蛋）或固定解析目标（如各向同性高斯，但丢失语义结构、与重建目标冲突）。故作为「从 scratch 逃逸」不可行；固定参考仅在已有健康表征时才能作锚（如 `cls_readout` 锚定冻结 f₀，已落地且有效，非本方案）。
> 11. **非对称逃逸损失加权（方案 D）——Lean 验证反塌缩保持性，但不实行（B 严格支配）**（对应 Lean `lean-math/LeanMath/AntiCollapse/SecondOrder/AsymmetricEscapeWeighting.lean`）：step100 ckpt（`jepa_scratch_attn_pool`）实测 `text_online.attn_pool.query` / `psi_layer.attn_pool.query` 相对初始化 $\cos\approx0.03$（已学到非平凡方向），而 `image_online.attn_pool.query` $\cos=0.9999$（基本未动）——image 是 PAC 锚模态、属 anchor 组（lr=0.002；text 属 new 组 lr=0.006，3×）。一个自然想法是把 image 侧逃逸损失（`readout_unif` / `psi_pooled_var` / `align_var` 的 image 项）相对 text 侧乘正系数 $c_{\text{img}}>c_{\text{txt}}$，直接加大 image query 的梯度。
>     - **数学命题（Lean 验证，无 sorry/axiom，整项目 `lake build` 通过）**：正标量缩放逃逸项**不破坏反塌缩契约**——
>       - **零损失集不变**（`weighted_zero_iff`）：$\forall c>0,\; c\cdot\mathrm{varPenalty}(\sigma)=0 \iff \sigma\ge 1$，即「σ≥1 达标」的目标契约与权重无关；
>       - **塌缩仍严格惩罚**（`weighted_collapse_pos`）：$c\cdot\mathrm{varPenalty}(0)=c>0$，常数塌缩解加权后仍不是零损失点；
>       - **逃逸方向不反转**（`varPenalty_strictly_decreasing` / `weighted_strictly_decreasing`）：varPenalty 在 $\sigma\le1$ 严格递减，乘 $c>0$ 后仍严格递减，梯度仍把 σ 推离 0；
>       - **联合非对称损失保持**（`joint_asymmetric_zero_iff` / `joint_asymmetric_excludes_unilateral_collapse`）：$L=c_1\mathrm{varPenalty}(\sigma_1)+c_2\mathrm{varPenalty}(\sigma_2)$（$c_1,c_2>0$）的零损失集 $=\{\sigma_1\ge1\land\sigma_2\ge1\}$，任一侧塌缩（σ=0）时 $L>0$——加强 image 侧逃逸后，image 塌缩仍被惩罚。
>       结合 `Uniformity.combined_excludes_collapse`（正系数组合仍排除塌缩），方案 D 在反塌缩层面是**安全的**：它只改逃逸力幅度（意图），不改零点结构与方向。
>     - **为何不实行（工程取舍，非 Lean 否定）**：D 会改变 img/txt 损失的对称性，从而改变跨模态对齐梯度的相对大小，需长程实验确认不破坏对齐；而方案 B（项目 12）用纯优化器调度达到同一目标——加速 image query 学习——且**完全不改变损失景观**，无对齐平衡风险。B 严格支配 D：D 能给的逃逸力增幅，B 通过 lr 正缩放给出（正缩放不改变驻点集，与 `weighted_zero_iff` 同构），且零景观改动。故 D 验证后不实行，实行 B。
> 12. **读出头 attn_pool.query 独立高 lr（方案 B）——已实施**（对应 [config.py](file:///home/simon-ma/JEPA/model/config.py) `pac_readout_lr_scale` + [train.py](file:///home/simon-ma/JEPA/training/train.py) `build_param_groups` 新增 `readout` 组 + CLI `--pac-readout-lr-scale`）：把所有可训练的 `*.attn_pool.query` 参数（image/text online + psi_layer，共 3 个；target/anchor 的冻结 query 不剥离）从原 PAC 组剥离，单独建 `readout` 组，lr = `lr * pac_readout_lr_scale`。
>     - **针对实测根因**：image query 不动不是冻结/梯度 detach（梯度流探针确认三侧均收到梯度），而是 anchor 组低 lr + warmup 内逃逸项弱。B 直接提高 query 的有效 lr，让它在 warmup 内就开始学非平凡 token 加权（命题 A 的核心）。
>     - **数学安全性（无需新 Lean，沿用既有结论）**：
>       1. **不改变损失景观**：B 只调优化器步长，不改变任何损失项 $\Rightarrow$ 所有已 Lean 验证的反塌缩命题（`varPenalty_*`、`combined_excludes_collapse`、`frozen_anchor_stationary` 等）的前提与结论逐字保持，B 不引入任何新风险；
>       2. **正 lr 缩放不改变驻点集**：$\partial(cL)/\partial\theta=c\cdot\partial L/\partial\theta$，$c>0$ 时零点集不变（与 D 的 `weighted_zero_iff` 同构），故 query 高 lr 不会制造新的塌缩驻点；
>       3. **不破坏 $Z$ 连续契约（§2.6）**：query 是读出加权参数，位于产生 $Z$ 的主干**下游**，只把 token 序列加权成一个 $[B,d]$ 读出向量；lr 变化不使其离散化、不引入量化瓶颈；
>       4. **不破坏软锚定（§3.4）**：`anchor_frozen=True` 的真锚 `anchor_image` 是独立冻结副本（`requires_grad=False`），在线 image query 的 lr 变化不影响它，`frozen_anchor_stationary` 前提不变；
>       5. **不被 PAC 阶段调度误伤**：`apply_pac_schedule` 只缩放 `shared` 组（S2 起 ×0.1），`readout` 组保持 base_lr 全程——读出 query 需持续学习，不应在 S2 被降 lr。
>     - **GPU 友善 / 三档同构**：仅在 `build_param_groups` 多建一个组，无新算子、无额外显存，bf16/Adafactor 原生支持；tiny/small/3b 同构生效。
>     - **默认关闭 = 向后兼容**：`pac_readout_lr_scale` 默认 1.0，此时不剥离、不建组，参数分组与旧行为逐参数一致（已校验 scale=1.0 时 query 仍在 anchor/new/shared 原组）。
>     - **本地冒烟证据**（tiny 同构，同 seed，100 步，无 NaN）：scale 1.0→3.0，image query $\|\Delta q\|/\|q_0\|$ 从 0.119 升到 **0.370（3.1×）**，psi 从 0.121 升到 0.375，text 不变（0.106，本就在 new 组同档 lr）；loss 稳定（2.29→2.29）。即 B 精准加速原本慢速的 image/psi query，不影响已快速的 text。
>     - **3B 真机验证（A/B，同 seed=42、同 100 步、唯一差异 = scale）**：run `jepa_scratch_attn_pool`（baseline，scale=1.0）vs `jepa_scratch_attn_pool_b`（B，scale=3.0），实测 step100：
>       - **核心目标达成**：`image_online.attn_pool.query` 相对初始化 $\|\Delta q\|/\|q_0\|$ 从 baseline **0.0158 → 0.0671（4.25×）**，$\cos$ 从 0.9999 → 0.9978——image query 从「基本没动」变为「微小变化」，与 tiny 冒烟（3.1×）同方向、规模化下放大。`psi_layer` / `text_online` query 本已饱和（rel≈1.36，$\cos\approx0.03$），B 不改变它们（text 本就在 new 组 3× lr；psi 在 step100 已转完 88°，无更多 rel 空间）——B 精准加速真正慢速的 image 侧。
>       - **反塌缩指标同步改善、无退化**：`align_std` 0.0898 → **0.1050（突破 0.10 验收判据）**；`align_gauss` 0.9693 → 0.9681（朝 <0.97 靠近）；`align_var` 0.8906 持平；`token_rank` 0.8542 → 0.9033（更少塌缩）；`pooled_std_img` 0.110 → 0.136、`z_std_img` 0.108 → 0.121；`readout_unif` −1.367 → −1.820（读出更均匀）；loss 6.893 → 6.664。`z_std_txt` 0.058 → 0.061（基线偏低，微改善，属 text 侧独立问题，非 image query lr 可解）。
>       - 结论：B 以纯优化器调度、零损失景观改动，在 100 步内显著加速 image 读出学习并改善反塌缩指标，且不破坏对齐/稳定性——验证了「B 严格支配 D」的工程判断。
>
> **已尝试且证伪的反塌缩逃逸方案汇总（死路标记，勿重走）**：
>
> | 方案 | 证据 | 根因 | 状态 |
> |---|---|---|---|
> | P2 自适应 gauss 目标 $\sigma^*=\mathrm{EMA}(\sigma)$ | Lean `gaussAdaptive_*` 恒 0 | 目标自适应 ⇒ 损失恒 0、处处导数 0 | ❌ Lean 否定（项目 8） |
> | 跨模态 InfoNCE（xmodal） | tiny 探针崩到 σ≈0.008 | 尺度不变无幅度锚 + B=2 仅 1 负样本拉不开方向 | ❌ 死路（项目 9 已排除） |
> | 标量幅度锚 $\mathbb{E}\|r\|^2\to1$ | tiny 探针幅度→1 但 σ↓0.05 | 幅度-秩解耦：标量锚管不了方向/秩，B=2 协方差秩亏约束不了余维 | ❌ 死路（项目 9 已排除） |
> | AC buffer 持久环形（跨 optimizer step） | tiny 探针崩到 σ≈0.004 | 陈旧掩盖：detach 历史渐变塌缩态，统计量「看起来健康」逃逸不触发 | ❌ 死路（项目 9 已排除） |
> | EMA 方差估计量（P3，固定目标 τ=1） | 3b run `jepa_scratch_ema`：v̂→0、σ 更差 | 单样本梯度在深度塌缩恒零（$\partial\mathrm{var}/\partial x\propto(x-\bar x)\to0$，9.5 边界致命化） | ❌ 3b 死路；tiny 仅诊断（项目 9） |
> | 冻结参考集 frozenref | tiny：I2 σ→0.005 | 参考集自身取自 fresh-init 塌缩态，拉当前表征向塌缩 | ❌ 死路（项目 10） |
>
> 当前仍有效的逃逸通道：`escape_loss`（方差 hinge relu(τ−σ)，已取代 align_var；τ=1.0 时 σ<1 梯度恒 −1，`varPenalty_deriv_at_collapse`）、`readout_unif`/`uniformity`（两点严格下降，`twoPointUnif_strictly_decreasing_in_spread`）、`cls_readout`/`gram_anchor`（冻结锚）。下一验证方向是**命题 A attn-pool 读出（§2.2.8.1.2）+ 命题 D 逃逸前移（§2.2.8.1.4）**的组合——针对实测根因「mean-pool 把 token 跨样本方差稀释到读出 σ≈0.005，逃逸损失无信号可作用」（见 §2.2.8.1.4 命题 D 的协同说明与 3b baseline `jepa_scratch_pairalign` 的实测）。

##### 反塌缩逃逸损失：onset-gated hinge（G'(0)≠0 + 健康点零贡献）

> 对应实现：[losses.py](file:///home/simon-ma/JEPA/training/losses.py) `escape_loss` + [config.py](file:///home/simon-ma/JEPA/model/config.py) `escape_loss_weight`/`escape_loss_tau` + [train.py](file:///home/simon-ma/JEPA/training/train.py) `--escape-loss-weight`；形式化：`lean-math/LeanMath/AntiCollapse/SecondOrder/EscapeLoss.lean`。
>
> **【统一说明 · 当前状态】** `align_var`（对齐投影空间方差 hinge `relu(1−σ)`，字段 `align_var_weight`）已删除并统一由 `escape_loss` 承担：二者在 τ=1.0 时**逐字等价**（同一 `var_from_moments` 实现；1b/18attn+6ssm 300 步对照实测两曲线完全重合），escape 是 τ 可配的严格推广。现 `escape_loss_weight` 默认 0.5 / `escape_loss_tau`=1.0 = 旧 align_var 默认行为（B≥2 逐字等价；B=1 经 `(n≥2)` 门控安全旁路 0，比旧 align_var 在 B=1 仍给非零信号更正确）。下文历史叙述（fix5–fix8、过往 run）中出现的 `align_var` 均指这一方差 hinge，现由 `escape_loss` 承担；其 Lean 性质（`varPenalty_deriv_at_collapse` 等）不变。resume 旧 ckpt 时 train.py 自动把 `align_var_weight` 迁移到 `escape_loss_weight`（§2.2.8.3 末尾）。

**根因复述（已由 Lean 证明，见 `AntiCollapse/SecondOrder/LowVarianceEquilibrium.lean`）。** 在塌缩点 $\sigma=0$：
- gauss 惩罚 $G(\sigma)=(\sigma^2-1)^2$ 的导数为 $0$（`gauss_deriv_zero_at_collapse`），故总损失在 $\sigma=0$ 处的导数与 gauss 权重 $\beta$ **无关**（`totalLoss_deriv_at_collapse`：$L'(0)=\alpha\,A'(0)$）；
- 因 $A'(0)<0$（对齐项把表征推向塌缩），$\sigma=0$ 右侧是严格局部极小（`local_min_right_of_collapse`）；
- relu hinge $\mathrm{varPenalty}(\sigma)=\mathrm{relu}(1-\sigma)$ 在 $\sigma=0$ 处导数为 $-1$（`varPenalty_deriv_at_collapse`），是**非零逃逸方向**；
- 但全局提升 var 权重需 $\beta\approx 1560\cdot\alpha$ 才能追平对齐项的梯度主导（`var_needs_huge_weight`；实测 align 梯度是 align_var 的 ~1560×），而如此大的**全局**权重会在健康区破坏对齐——这就是「1560× 陷阱」：逃逸项有非零梯度，却不能全局加权到足以逃逸的强度。

**逃逸损失的精确形式。** 设 $\sigma_j\ge 0$ 为所监控空间（默认 align，与 `align_var`/`align_gauss` 同口径，取自 M̄ $B_{\mathrm{eff}}$ 二阶矩 `var_from_moments`）的逐维标准差，$\tau>0$ 为目标阈值，$w_{\mathrm{esc}}\ge 0$ 为权重，$\lambda(t)\in[0,\lambda_{\max}]$ 为 onset 门控（复用 Adapt-M5 `adapt_gate` 的 $\lambda_m$，由 M̄ 漂移 $\Delta_m$ 驱动；DS-1：$\Delta_m<0$ 塌缩 onset ⇒ $\lambda\uparrow$；$\lambda=0$ ⇒ 完全旁路）：

$$\mathcal{L}_{\mathrm{esc}}=w_{\mathrm{esc}}\cdot\lambda(t)\cdot\frac{1}{d}\sum_{j=1}^{d}\mathrm{relu}(\tau-\sigma_j).$$

全部自由参数标 **〔设计断言〕**：$\tau$（默认 $\approx 1.0$，与 gauss/var 目标一致）、$w_{\mathrm{esc}}$（默认 $0.5$ 开启，顶替已删除的 align_var；$0$ 关闭）、$\lambda$ 调度（默认复用 `adapt_gate`，`adapt_gate_enabled=False` 时退化为 $\lambda\equiv 1$ 或由独立 schedule 给定）、监控空间（默认 align）。

**P_esc.1 — 塌缩点非零逃逸梯度（G'(0)≠0）。** 对任意 $\sigma_j<\tau$，$\partial\mathcal{L}_{\mathrm{esc}}/\partial\sigma_j=-w_{\mathrm{esc}}\,\lambda(t)/d$；在 $\sigma_j=0$ 处仍为 $-w_{\mathrm{esc}}\,\lambda(t)/d$。当 $w_{\mathrm{esc}}>0\land\lambda(t)>0$ 时该导数 $<0\ne 0$，与 gauss 的 `gauss_deriv_zero_at_collapse`（$=0$）形成对照——故 onset 门控把 $\lambda$ 拉起时，$\mathcal{L}_{\mathrm{esc}}$ 提供**真实**逃逸力（不是 gauss 的「放大零仍为零」）。这正是把 $\mathcal{L}_{\mathrm{esc}}$ 放进 `adapt_gate` 缩放集合的意义：同一 $\lambda_m$ 放大 gauss 无效（G'(0)=0），放大 $\mathcal{L}_{\mathrm{esc}}$ 有效（G'(0)=−1）。（$\tau=1$ 时即 `varPenalty_deriv_at_collapse`；任意 $\tau>0$ 由 relu 平移得到，Task 6 Lean 推广。）

**P_esc.2 — 健康点零贡献（绕开 1560× 陷阱的关键）。** 若 $\forall j,\ \sigma_j\ge\tau$，则 $\mathrm{relu}(\tau-\sigma_j)=0$ ⇒ $\mathcal{L}_{\mathrm{esc}}\equiv 0$ 且 $\partial\mathcal{L}_{\mathrm{esc}}/\partial\sigma_j=0$。即在健康流形上 $\mathcal{L}_{\mathrm{esc}}$ **恒等惰性**，无论 $w_{\mathrm{esc}}$ 多大都不扰动对齐不动点与既有反塌缩最优。因此可以给 $\mathcal{L}_{\mathrm{esc}}$ 一个大权重（或由 onset 门控拉到大值），它**只在塌缩盆地**（$\sigma_j<\tau$）内开火——避开了「全局提权到 1560× 破坏健康区对齐」的陷阱。（旧 `align_var` 即 τ=1.0、λ≡1 的特例，已统一为本项；τ 可配 + onset 门控是本项相对旧固定 hinge 的推广——默认 τ=1.0/λ≡1 时与旧基线逐字等价，不改变反塌缩契约。）

**P_esc.3 — onset-gating 安全（不误伤、必旁路）。** $\lambda(t)=0$ ⇒ $\mathcal{L}_{\mathrm{esc}}\equiv 0$，与未启用逐字等价（`escape_loss_weight=0` 或门控关闭时 $\lambda=0$）。$\lambda(t)$ 单调于塌缩 onset 信号 $\Delta_m$（DS-1，§2.2.14.11 / `DualScaleStats`），无塌缩时 $\lambda$ 取最小值（默认 $0$），不干扰正常训练。

**契约核对。**
- **Z 连续（§2.6）**：$\sigma_j$ 来自 M̄ 矩（连续）；relu、求和、数乘均连续 ⇒ $\mathcal{L}_{\mathrm{esc}}$ 连续，不引入量化或离散瓶颈。detach 只切断 M̄ EMA 历史的梯度回传（同 `adapt_gate` 的 M2），不切断前向信息流。
- **反塌缩（§2.2.4）**：取 $\tau\le 1$ 时，$\mathcal{L}_{\mathrm{esc}}$ 的零损失集 $\{\forall j,\sigma_j\ge\tau\}\supseteq\{\forall j,\sigma_j\ge 1\}$，蕴含 `align_var`/gauss 的健康目标，不削弱既有反塌缩契约；与 `Uniformity.combined_excludes_collapse`（正系数组合仍排除塌缩）一致。
- **B=1 边界**：$\sigma_j$ 由样本方差估计，$n\ge 2$ 才良定义；$B=1$ 时方差恒 $0$，$\mathcal{L}_{\mathrm{esc}}$ 对单样本无逃逸梯度（与 `align_var` 同一边界，`LowVarianceEquilibrium` 已刻画）。实现上 $n<2$ 时贡献 $0$（安全旁路）；$B\ge 2$ 或 AC buffer 合并后生效。
- **三档同构 / GPU 友善**：逐维 $O(d)$ elementwise 运算（relu + mean），无新参数、无串行瓶颈、bf16 友好；tiny/small/1b 同构，$\tau$/$w_{\mathrm{esc}}$ 仅配置。

**与已知等价 / 更优构造的取舍（AGENTS.md 规则 4）。**
- vs **VICReg var**（relu(1−σ)）：G'(0) 同为 $-1$，全局权重受限（1560× 陷阱）。旧 `align_var` 即 relu(1−σ) 的 τ=1.0 特例，**已统一为本项**；$\mathcal{L}_{\mathrm{esc}}$ 通过 τ 阈值 + onset 门控获得「健康点惰性」与可配阈值，是旧固定 hinge 的严格推广。
- vs **对数排斥 $-\log\sigma$ / log-barrier**：$\sigma\to 0$ 梯度无界，但奇异、无自然零点（需偏移才在 $\sigma=\tau$ 归零）、数值更差。relu hinge 有界、零点自然、更稳定且 GPU 友善 ⇒ 选 relu。
- vs **uniformity / `readout_unif`**（已实现，G' 处处非零）：作用在归一化方向（尺度不变），不拉幅度 $\sigma$；$\mathcal{L}_{\mathrm{esc}}$ 锚定逐维幅度。互补，不冲突。

##### 2.2.8.1 编码器初始化退化的数学诊断（B″，Lean 验证）

fix8（`align_weight` warmup）已被 3B 真机证伪：即使 `align_w≈0.02`，`align_gauss` 仍钉 ~0.99、`align_std` 卡 0.02–0.04，`cross_cos_sim` 与 `z_std_img` 反而退化。这排除了「对齐梯度过强锁死塌缩」的假说，指向**编码器初始化即退化**：两个不同随机输入在**未训练**时的 CLS / patch 余弦已高达 0.83–0.94。本节给出该退化的数学推导；全部命题已在 `lean-math/LeanMath/AntiCollapse/SecondOrder/InitCollapse.lean` 形式化验证（无 sorry、无新增公理，整项目 `lake build` 通过、0 错误），并据此评估修复方案与简化 $Z$ 前结构的路径。

**记号**（沿用 §0 / §2.2.7）：图像前端 `patch_embed = Conv2d(stride=patch_size)` 输出 token 序列 $P_i\in\mathbb{R}^{L\times d_h}$（$L$ = patch 数，$d_h$ = 主干 hidden 维，见 §2.2.7），均值池化 $\bar p_i=\frac1L\sum_{l=1}^L P_{i,l}\in\mathbb{R}^{d_h}$；主干为 32 层 hybrid（2 层 self-attention + 30 层因果 SSM）；全局读出为位置 0 的 `<[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]>` 向量经线性头 $h:d_h\to d$ 得 $z^{\text{cls}}_i\in\mathbb{R}^d$（§2.2.4(d)、§3.4）。

**主引理（余弦下界，统一塌缩原理）。** 对任意非零 $u,v$，

$$\cos(u,v)=\frac{\|u\|^2+\|v\|^2-\|u-v\|^2}{2\|u\|\|v\|},\qquad \cos(u,v)\;\ge\;1-\frac{\|u-v\|^2}{2\|u\|\|v\|}.$$

（Lean：`InitCollapse.cosine_law`、`InitCollapse.cosine_lower_bound`，由实内积恒等式 `real_inner_sub_sub_self` 推出。）**推论**：任何使 $\|u\|,\|v\|$ 变大、却保持 $\|u-v\|$ 有界的机制，都把余弦推向 $1$（塌缩）。下面三条根因都是这条主引理的特例。

**根因 1：`patch_embed` 非零 bias 的共模 inflation。** Conv2d 带默认非零 bias $b\in\mathbb{R}^{d_h}$，加到每个 patch 的每个位置上：

$$P_{i,l}=W\,x_{i,l}+b\quad\Longrightarrow\quad \bar p_i=\underbrace{W\bar x_i}_{=:\,a_i}+\underbrace{b}_{=:\,c},$$

即 $\bar p_i=a_i+c$，其中 $c$ 是**输入无关的常数**。于是：
- 配对差分 $\bar p_i-\bar p_j=a_i-a_j$ **与 $c$ 无关**（Lean：`InitCollapse.bias_preserves_differences`）——故基于差分/协方差的正则（$\mathcal{L}_{\text{var}}$、$\mathcal{L}_{\text{cov}}$、$\mathcal{L}_{\text{gauss}}$、uniformity，§2.2.4(b)(b′)(c)）在代数上**不感知** $c$：它们作用在居中量上，bias 被居中精确消去。
- 但范数 $\|\bar p_i\|\to\|c\|$ 当 $\|c\|$ 主导时（Lean：`InitCollapse.bias_inflates_cosine`，定量下界 $\cos(\bar p_i,\bar p_j)\ge 1-\frac{\|a_i-a_j\|^2}{2(\|c\|-\|a_i\|)(\|c\|-\|a_j\|)}\to 1$）。即常数偏置 provably 把不同输入的余弦推向 $1$，**与信号 $a_i$ 无关**；取 $c=0$ 时退化为 $\cos(a_i,a_j)$，暴露信号真实余弦。

> **为什么反塌缩正则没拦住**：var/cov/gauss 对 bias 不敏感（差分消去），所以无法对「起步即塌缩」提供逃逸梯度——起步时所有样本共享 $c$，居中后差分主要来自噪声，正则只看到噪声。与此同时 $\mathcal{L}_{\text{align}}$（DINO 软对齐，§3.4）用的是**原始余弦**（不居中），直接吃到 bias inflation 给出的 $\cos\approx1$，且其梯度范数是 `align_var` 的 ~1560×（fix7 实测）。warmup（fix8）关掉 `align` 后 `align_std` 仍不升——因为起步表征已塌缩，没有信号可被铺开。**这证明 init 退化是硬伤：修损失权重 / warmup 无效，必须修编码器初始化。**

实测佐证（3B，未训练，两个不同随机输入）：patch mean-pool $\cos=0.83$；零化 `patch_embed` bias 后骤降至 $-0.08$（健康）。⟹ **B″-1：`patch_embed` 设 `bias=False`** 直接移除根因 1，单因子、零额外算力（GPU 友善），必要。文本前端是 `nn.Embedding`（无共享加性 bias，实测文本 CLS $\cos=0.48$ 健康），不需改动。

**根因 2：深层残差的激活范数爆炸。** 主干第 $l$ 块为残差形式 $h^{(l+1)}=h^{(l)}+\Delta_l(h^{(l)})$。由三角不等式逐层累加（Lean：`InitCollapse.residual_norm_growth`），

$$\|h^{(L)}\|\le \|h^{(0)}\|+\sum_{l=0}^{L-1}\|\Delta_l(h^{(l)})\|.$$

实测 3B 中 $|h^{(0)}|\approx1.6$ 而末层 $|h^{(32)}|\approx188$（118×），范数随深度近似线性增长，而配对差分 $\|h^{(L)}_i-h^{(L)}_j\|$ 有界。由主引理的定量推论（Lean：`InitCollapse.bounded_diff_large_norm_collapse`：若 $\|u-v\|\le D$ 且 $\|u\|,\|v\|\ge M$，则 $\cos\ge 1-D^2/(2M^2)$），$M$ 随深度增长而 $D$ 不增长 ⟹ 余弦被压向 $1$。**这解释了为何 bias 置零后 patch token 本身健康（$\cos=-0.08$），过完 32 层主干后 token mean-pool 仍回升到 0.94**：范数爆炸重新制造了共模。⟹ **B″-2：激活范数有界化**（DeepNorm 式残差增益缩放 / 适当初始化）是必要的第二修复。

> **为什么朴素残差增益缩放不是解**：把 `SelfAttention.out` 与 MLP 末层线性的初始化缩到 $\sigma=0.02/\sqrt{2L}$，实测 token mean-pool $\cos$ 从 0.94 降到 0.87（好转），但 **CLS 从 0.89 升到 0.99（冻死）、文本从 0.34 升到 0.87（冻死）**。数学原因：CLS 位置的输入 `cls_token + pos_embed[0]` 本身就是输入无关的（两图在该位置 $\cos=1.000$，进入任何 transformer 块之前）；缩小残差扰动 = 缩小唯一能注入输入信息的项 = 把 CLS 冻结在输入无关初值。文本侧同理。⟹ **任何范数有界化都必须保留 readout 对输入依赖扰动的访问**——要么给 readout 更多 attention 层，要么让 readout 来自自始至终携带输入信息的 token（见下去 CLS）。

**根因 3（结构性/经验性）：CLS 信息饥饿。** 混合主干只有 2 层 attention，其余 30 层是因果 SSM（`associative_scan` 前缀扫描，位置 0 的输出只依赖位置 0 的输入）。因此 `<[BOS_never_used_51bce0c785ca2f68081bfa7d91973934]>` 只在 2 层 attention 中收到其他 token 的信息，SSM 段不刷新它。逐层追踪确认：CLS $\cos$ 在加 `cls+pos` 后即 $1.000$，过 2 层 attn 降到 ~0.91，随后 30 层 SSM 几乎不动（钉 0.90–0.93）。这是根因 2 的「差分有界」前提在 CLS 上格外强的原因：CLS 的输入依赖分量本就稀薄。

**方案评估与简化 $Z$ 前结构的路径。**

| 方案 | 针对根因 | 数学合理性 | GPU 友善性 | 结论 |
|---|---|---|---|---|
| **B″-1** `patch_embed bias=False` | ① | `bias_inflates_cosine` 证置零暴露真实余弦；`bias_preserves_differences` 证对 var/cov/gauss 安全（不改变正则零集） | 零成本（去掉一个 bias 参数与一次加性广播） | ✅ 必要，推荐先做 |
| **B″-2** 激活范数有界化 | ② | `residual_norm_growth` + `bounded_diff_large_norm_collapse` 证爆炸→塌缩；但朴素缩放破坏 ③ 的 readout（实测冻死 CLS/文本） | per-layer 常数缩放，O(1) 额外乘加 | ⚠️ 必要，但须 readout-aware |
| **去 CLS，token 池化读出** | ③（并使 B″-2 安全） | 见下 | 少一个可学习参数；mean-pool O(L·d)，无新算子 | 🟡 推荐（可选，用户提出） |
| 保留 CLS + 增 attn 层数 | ③ | 给 CLS 更多输入信息通道，但需改主干深度/比例 | 改主干结构，算力/内存上升 | ❌ 不推荐（不如去 CLS 简洁） |

**去 CLS 的数学评估（用户提出的简化方向）。** 把全局读出向量从「位置 0 的可学习 `cls_token`」改为 token 序列的池化 $\bar z_i=\frac1L\sum_l z_{i,l}$（默认 mean-pool；可学习 attention-pool 作为可选配置）：

1. **消除根因 3**：池化向量是 token 的函数，而 token 从第 0 层起就携带输入信息（patch 嵌入，无输入无关 cls 参数），$\bar z_i$ 的输入依赖分量不再受「仅 2 层 attn」瓶颈限制。
2. **使 B″-2 安全**：朴素残差增益缩放之所以冻死 CLS，是因为 CLS 的输入是输入无关的；换成池化后，readout 本身就是输入依赖 token 的平均，缩放残差只抑制共模爆炸、不会把 readout 冻在输入无关值上（token 始终带输入）。
3. **简化 $Z$ 前结构**：移除 `cls_token` 参数，前向少一次 `cat` 与一个位置，主干输入序列就是纯 token（与文本 `nn.Embedding` 序列同构，去掉图文前端的不对称特例）。
4. **契约兼容性**（AGENTS.md 核对）：
   - **$Z$ 全程连续（§2.6）**：mean-pool 是线性连续映射 ✅，不引入量化瓶颈；
   - **下游只需 $[B,d]$**：[jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) 的 `embed`/`cls_readout`、[losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的对齐与反塌缩统计、[metrics.py](file:///home/simon-ma/JEPA/evaluation/metrics.py) 的检索，都只消费一个 $[B,d]$ 全局向量，**形状契约不变**——只需把「CLS 向量」语义改为「池化读出向量」（命名可从 `img_cls`/`cls_readout` 调整为 `img_pool`/`pool_readout`，或保留名字、更新注释，取最小改动）；
   - **§2.2.4(d) 锚定**：$\mathcal{L}_{\text{cls-readout}}$ 本就锚定到冻结 $f_0$ 的**池化** token（`pool(Z_{f_0})`），readout 改池化后与锚点定义天然一致，**损失公式不变**；
   - **§3.4 软对齐**：$\mathcal{L}_{\text{align}}$ 对齐两个 $[B,d]$ 向量，不关心其来自 CLS 还是池化，**公式不变**。
5. **经验验证项**：B″-1（bias 置零）后比较 mean-pool $\cos$ 与 CLS $\cos$——带 bias 时 mean-pool 0.95 略差于 CLS 0.93，但 bias 移除后共模消失，池化 $\cos$ 预期转为健康的信号余弦，可能反超 CLS，需实测确认。

**与既有命题的一致性**：不改 §2.6（$Z$ 连续）、§3.7.3（算子谱夹层）、§2.2.4 任何损失公式。B″-1 是**初始化**改动（对应 §2.2.7(a) 前端 `patch_embed`，落地时在该处补注「`bias=False` 避免共模塌缩，详见 §2.2.8.1」）；去 CLS 是**读出方式**改动（对应 §2.2.4(d) / §2.2.7，落地时更新命名，数学上仍是「一个 $[B,d]$ 全局向量参与对齐/锚定/检索」，公式形式不变）。两者均与规模三档规则（AGENTS.md）兼容：tiny/small/3b 同构生效，不引入仅 GPU 可用的组件，CPU 冒烟路径不变。

**推荐执行顺序**（单因子、可回滚、GPU 友善）：先 **B″-1**（`patch_embed bias=False`，仅改 1 行初始化）→ 本地 CPU 冒烟确认 patch 余弦下降、不崩 → 远程 3B 起训观察 warmup 期 `align_std`/`align_gauss`/`z_std`。若 token 仍塌缩，叠加 **去 CLS + readout-aware 范数有界（B″-2）**。全程保留 fix6/fix7/fix8 既有改动（有效 batch 池化、score 头初始化、`escape_loss_weight=0.5`、align warmup）。

###### 2.2.8.1.1 B″-2 落地：fix9 单因子证据 + 去 CLS + readout 范数有界化

**fix9（B″-1 单因子）在 3B 真机被证伪：根因 ① 被 ②③ 主导。** fix9 与 fix8 同 seed=42（同 batch 顺序）、其余超参完全一致，仅 `patch_embed` 去掉 bias（参数量 9926.02M vs fix8 9926.03M，差 −3072）。matched-step 对比至 step 130，所有塌缩指标在 batch 噪声内不可区分：

| 步 | 指标 | fix8 | fix9 |
|---|---|---|---|
| 20 | align_gauss / align_std / z_std | 0.9978 / 0.0098 / 0.0859 | 0.999 / 0.0098 / 0.0859 |
| 85 | align_gauss / align_std | 0.9863 / 0.0486 | 0.9871 / 0.0449 |
| 110–130 窗 | align_std / align_gauss / z_std / align_var | 0.0398 / 0.9930 / 0.0861 / 0.9624 | 0.0387 / 0.9931 / 0.0839 / 0.9632 |

monitor 在 step 48/60/83/95/107/119 持续报 `WARN_INIT_DEGENERATE`（std<0.05 且 gauss>0.99）。**结论**：B″-1 已在本地（patch mean-pool cos 0.83→−0.08）与 Lean（`bias_inflates_cosine`）层面消除根因 ①，但 3B 下根因 ②（32 层残差范数爆炸，末层 $\|h\|\approx188$）与 ③（CLS 信息饥饿）占主导，起步表征仍塌缩——与本节预测完全一致。故推进 B″-2。

**B″-2 设计（已落地 [encoder.py](file:///home/simon-ma/JEPA/model/encoder.py)，三档同构）：**

1. **去 CLS，token 均值池化读出**（消根因 ③，并使 ② 的缩放安全）：`ImageEncoder`/`TextEncoder` 移除 `cls_token` 参数；`pos_embed` 形状从 `(1, n_patches+1, hidden)`→`(1, n_patches, hidden)`（文本 `(1, max_len+1, hidden)`→`(1, max_len, hidden)`）；前向 $h=\mathrm{head}(\mathrm{encoder}(tokens+pos\_embed))$，$\mathrm{readout}=\mathrm{F.normalize}(h.\mathrm{mean}(1),\mathrm{dim}=-1)$。文本侧 `pad_id` 给定时做 pad 感知池化（排除 pad token），未给时退化为全序列均值。同一 pad 感知原则延伸到 $\bar M$ 观察：文本 token 空间（`observe("text","token")`）与 h 空间（`PsiLayer.infer_h` 的池化）均排除 pad 位、仅内容 token 进入矩估计，避免短文本大量 pad 用同一 `pad_id` 的同质表征稀释方差/协方差、制造虚假健康信号掩盖真实塌缩（与 mask_token 噪声同构）；`align`/`pooled` 空间本就由 pad 感知的 readout/pooled 提供，图像无 pad 不适用。`RhoCompressor` 的 `keep[:,0]=True` 不再是「CLS sink」而是「首 token 保底」，语义弱化但不破坏（仍防全丢退化）。
2. **残差增益缩放**（治根因 ②）：新增 `_rescale_residual(linear, scale)`（`nn.init.normal_(weight, std=scale)` + 置零 bias），作用于 `TransformerBlock` 的 `attn.out` 与 MLP 末层；`SSMBlock` 只缩放 MLP 末层（扫描分支增益已由谱夹层 $a\in(\delta,1-\gamma)$ 控制，§3.7.3）。`build_backbone` 由 depth 自动算 $\sigma=0.02/\sqrt{2\max(L,1)}$：tiny（L=2）→0.01，3b（L=32）→0.0025，越深缩得越狠，零额外算子、CPU/GPU 通用。
3. **readout L2 归一化**（两模态都做）：把进入对齐投影头 `embed` 的向量范数钉在 1，直接控制主余弦下界中的 $M$ 项（本节主引理）；`align_var`/`align_gauss`/`align_std` 统计作用于未归一化的 `model.embed(readout)$，readout 范数有界即投影输入有界。

**契约一致性核对（AGENTS.md）：**
- **$Z$ 全程连续（§2.6）**：mean-pool 是线性连续映射，`F.normalize` 在非零处光滑（初始化下 $h$ 均值非零），不引入量化瓶颈 ✅；
- **损失公式不变**：§2.2.4(d) 锚点 $\mathcal{L}_{\text{cls-readout}}$ 本就锚到冻结 $f_0$ 的**池化** token（`pool_img_anchor = img_anchor.mean(1)`，[losses.py L380](file:///home/simon-ma/JEPA/training/losses.py)），readout 改池化后两侧同构，公式不动；§3.4 软对齐对齐两个 $[B,d]$ 向量、不关心其来源，公式不动；
- **下游 $[B,d]$ 契约不变**：[jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) `embed`/`cls_readout`、[losses.py](file:///home/simon-ma/JEPA/training/losses.py) 对齐与反塌缩统计、[metrics.py](file:///home/simon-ma/JEPA/evaluation/metrics.py) 检索均只消费一个 $[B,d]$ 全局向量，形状不变（仅语义从「CLS 向量」改为「池化读出向量」，变量名暂留 `img_cls`/`cls_readout` 以最小化改动，注释已更新）；
- **三档可扩展**：tiny/small/3b 走同一 `build_backbone` + 同一前向，$\sigma$ 由 depth 自动伸缩，无仅 GPU 可用组件，CPU 冒烟路径不变 ✅。

**fix10 实测结果（B″-2 生效，warmup 逃逸达成）。** fix10 镜像 fix9 超参（3B，batch=2，grad-accum=3，seed=42），仅叠加 B″-2；参数量 9925.99M（fix9 9926.02M，仅少 CLS 参数，单因子对照）。matched-step 读取 TB 事件（`/root/tf-logs/jepa_fix{9,10}`）：

| 步 | align_std (fix9/fix10) | align_gauss (fix9/fix10) | z_std (fix9/fix10) | align_unif (fix9/fix10) |
|---|---|---|---|---|
| 20 | 0.0098 / **0.0530** | 0.9990 / **0.9876** | 0.0859 / 0.1108 | −0.02 / **−0.28** |
| 40 | 0.0104 / 0.0359 | 0.9972 / 0.9904 | 0.0623 / 0.0786 | −0.08 / **−0.36** |
| 60 | 0.0200 / **0.0693** | 0.9961 / **0.9860** | 0.0859 / 0.1118 | −0.13 / **−0.76** |
| 80 | 0.0255 / 0.0547 | 0.9975 / 0.9884 | 0.0649 / 0.0776 | −0.11 / **−1.25** |
| 100 | 0.0388 / **0.0737** | 0.9911 / **0.9848** | 0.0933 / 0.0952 | −0.30 / **−1.67** |
| 120 | 0.0476 / 0.0396 | 0.9943 / 0.9917 | 0.0957 / **0.1289** | −0.39 / **−1.16** |

（`align_unif` 为 Wang-Isola 均匀性，越负越好；**粗体** = fix10 更健康。）

**判读**：
- fix10 在 warmup 全程（`align_w`<0.05，step≤125）的 `align_std` 持续高于 fix9（多数步 1.5–5×），`align_gauss` 持续更低（更靠近 $\mathcal N(0,I)$），`z_std` 更大；monitor 连续在 step 52/64/88/100/124 触发 `GOOD_WARMUP_SPREAD`（std>0.06），而 fix9 全程只触发 `WARN_INIT_DEGENERATE`、从未 GOOD。
- fix10 呈**振荡逃逸**：在 step 40 与 112 短暂回落到 fix9 的塌缩水平（std≈0.036, gauss≈0.99），但每次都被反塌缩梯度拉回并创新高（step 124 std=0.0869，全程最高）；fix9 落入该水平后永久钉死、无法回升。这正是 B″-2 设计预期：去 CLS 使 readout 输入依赖 + readout L2 范数有界 + 残差增益缩放，让反塌缩正则（var/cov/gauss/uniformity）终于获得有效逃逸梯度，不再被「起步即塌缩、无信号可铺」锁死。
- `align_unif` 单调趋负（−0.28→−1.77），证明表征在持续铺开而非塌缩，是比单步 std 更稳健的逃逸证据。

**结论**：B″-1（`bias=False`）消除根因 ① 但在 3B 被 ②③ 主导（fix9≡fix8）；叠加 B″-2（去 CLS + mean-pool L2 readout + 残差增益缩放 $\sigma=0.02/\sqrt{2L}$）后，warmup 逃逸达成。**B″-2 验证通过。** 下一步观察 align_warmup（step→500，`align_w` 0→0.1）介入后逃逸是否维持；若维持则表征塌缩问题解决，可推进规模化训练。fix8/fix9/fix10 TB 事件均保留在 `/root/tf-logs/jepa_fix{8,9,10}`。

###### 2.2.8.1.2 从 mean-pool 到注意力池化：读出方差保持（命题 A，Lean 验证）

**问题**：fix10（3B，B=32 实测前向）中 token 表征 $z$ 仍有跨样本方差（$\sigma_{z,\text{img}}\approx0.125$、$\sigma_{z,\text{txt}}\approx0.087$），但 `F.normalize(z.mean(dim=1))` 读出后塌缩到 $\sigma\approx0.005$；算子层 `infer_h(z)=h_{\text{proj}}(z.\mathrm{mean}(1))$ 继承了这个塌缩（$\sigma_{h,\text{txt}}\approx0.0012$，$h$ 已接近常数 → 防线 4 的 $\mathcal L_{\psi\text{-}h\text{-}\mathrm{var}}$ 几乎没有可逃逸的信号）。所有权重矩阵均满秩、条件数良好（排除「投影瓶颈」），故根因是 **mean-pooling 在位置维上的信息稀释**：把「少数位置上的跨样本差异」平均掉了。

**数学设定**：固定单位方向 $u\in\mathbb R^d$，令标量 $x_{b,l}=u^\top z_{b,l}$（$b\in[B]$ 为样本、$l\in[L]$ 为位置）。单纯形权重 $\alpha_l\ge0$、$\sum_l\alpha_l=1$ 下池化值 $\mathrm{pool}_b=\sum_l\alpha_l x_{b,l}$；记位置 $l$ 的跨样本方差 $v_l=\mathrm{Var}_b(x_{\cdot,l})$、位置间协方差 $C_{lm}=\mathrm{Cov}_b(x_{\cdot,l},x_{\cdot,m})$。全部命题已在 [`lean-math/LeanMath/AntiCollapse/ReadoutCollapse/AttentionPooling.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/ReadoutCollapse/AttentionPooling.lean) 形式化（有限 batch、纯 $\mathbb R$ 代数，不依赖测度论，与 `AntiCollapse/SecondOrder/AntiCollapse.lean` 风格一致；整项目 `lake build` 通过、无 `sorry`/`axiom`）。

**定理 A1（方差分解，`poolVar_decomposition`）**：
$$\mathrm{Var}_b(\mathrm{pool})=\sum_{l,m}\alpha_l\alpha_m\,C_{lm}.$$

**定理 A2（位置不相关 → 仅对角，`poolVar_uncorrelated`）**：若 $C_{lm}=0\ (l\ne m)$，则 $\mathrm{Var}_b(\mathrm{pool})=\sum_l\alpha_l^2\,v_l$。

**定理 A3（mean-pool 的值，`poolVar_mean`）**：$\alpha_l=1/L$ 时 $\mathrm{Var}_b(\mathrm{pool})=L^{-2}\sum_l v_l$。

**定理 A4（注意力可达上界，`poolVar_le_max`）**：位置不相关时，任意单纯形 $\alpha$ 有 $\mathrm{Var}_b(\mathrm{pool})\le\max_l v_l$，且该上界可由把权重集中到最大方差位置达到（softmax 温度 $\tau\to0$ 的极限）。

**定理 A5（mean-pool 仅达 $1/L$，`meanPool_le_over_L`）**：$\mathrm{Var}_b(\text{mean-pool})\le\tfrac1L\max_l v_l$。

**定理 A6（单位置携带全部方差时稀释 $L^2$ 倍，`singlePos_dilution`）**：若仅位置 $k$ 有方差 $v>0$、其余位置方差为 0 且位置不相关，则 mean-pool 方差 $=v/L^2$，而注意力池化可达 $v$。

**推论（方差稀释界）**：在位置不相关 regime 下，注意力池化相对 mean-pooling 至少保持 $\dfrac{\max_l v_l}{\frac1L\max_l v_l}=L$ 倍跨样本方差；当判别信号集中在少数位置时（A6 的最坏情形），差距扩大到 $L^2$ 倍。$L$ 越大（图像 patch 越多 / 文本越长），mean-pooling 的稀释越严重，注意力池化的收益越大。

**为什么这直接修复读出塌缩**：mean-pool 读出的跨样本方差被 $1/L$（最坏 $1/L^2$）压制，即便 token $z$ 健康（$\sigma_z\approx0.1$），读出也只剩 $\sigma\approx\sigma_z/\sqrt L\approx0.005$（与实测吻合）。注意力池化把权重集中到「跨样本差异大」的位置，读出方差恢复到 $O(\sigma_z^2)$，`infer_h` 继承后 $h$ 不再是常数，防线 4 才获得非零逃逸信号。

**契约一致性核对（AGENTS.md）**：
- **$Z$ 全程连续（§2.6）**：注意力权重 $\alpha=\mathrm{softmax}(q^\top K/\sqrt d)$ 是输入的光滑（$C^\infty$）函数，池化是权重的线性组合，故读出映射光滑连续，不引入量化瓶颈 ✅；
- **下游 $[B,d]$ 契约不变**：读出仍是一个 $[B,d]$ 全局向量，[jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) `embed`/`infer_h`、[losses.py](file:///home/simon-ma/JEPA/training/losses.py) 对齐/反塌缩统计、[metrics.py](file:///home/simon-ma/JEPA/evaluation/metrics.py) 检索的形状契约不动，仅「池化权重从均匀 $1/L$ 改为学习到的 softmax 权重」；
- **§2.2.4(d) 锚定 / §3.4 软对齐**：锚点 $\mathcal L_{\text{cls-readout}}$ 锚到冻结 $f_0$ 的池化 token，改 attn-pool 后锚点侧用相同池化（冻结权重取初始化）即可，损失公式不变；
- **三档可扩展**：tiny/small/3B 走同一前向；实现上一个可学习 query（$1\times d$）+ `F.scaled_dot_product_attention`（SDPA），GPU 上自动走 FlashAttention / Memory-Efficient Attention（已被 [encoder.py](file:///home/simon-ma/JEPA/model/encoder.py) `SelfAttention` 使用），CPU 上 SDPA 有 math 回退，纯 CPU 冒烟路径不变 ✅，不引入仅 GPU 可用组件。

**GPU 优化（验证过程中发现）**：注意力池化无需新写 attention 核——复用 `torch.nn.functional.scaled_dot_product_attention`：query 为可学习向量 $q\in\mathbb R^{1\times d}$（广播到 $[B,1,d]$），key/value 为 token 序列 $[B,L,d]$，输出 $[B,1,d]\to[B,d]$。SDPA 在 GPU 上自动选择 FlashAttention（cuDNN）或 memory-efficient kernel，长序列 $L$ 下显存/算力显著优于手写 $\mathrm{softmax}(QK^\top)V$；CPU 上退化为数学实现，tiny 冒烟可用。新增参数量仅 $d$（query），可忽略。

> **与 B″-2 的关系**：B″-2 已把读出从 CLS 改为 mean-pool（消根因 ③），但 mean-pool 本身制造了本小节的位置维稀释。命题 A 是对 B″-2 读出方式的**升级**：mean-pool 是 attn-pool 在均匀权重下的特例，故 B″-2 的全部契约结论（$Z$ 连续、形状不变、锚点同构）继续成立；attn-pool 只是把权重从「固定均匀」放松为「数据依赖 softmax」，在保持契约的前提下恢复读出方差。

###### 2.2.8.1.3 attn_pool 失效的对偶条件：共模低秩读出（命题 C，Lean 验证）

**问题**：§2.2.8.1.2 命题 A 预测「attn-pool 相对 mean-pool 恢复 $L\times$（最坏 $L^2\times$）读出方差」，但 `jepa_attn_ab` 实测（3B，step-300 checkpoint，B=32 真实数据前向）不支持：
- 图像 attn query 训练后 $\|q\|$ 与初始化期望范数（$0.02\sqrt{768}\approx0.5543$）之比 $\approx1.009$（基本未动），注意力熵 $=\ln 1024$ 精确均匀 → 训练 attn 读出 $\equiv$ mean 读出；
- 但从零「拟合」query 的读出方差上界仅 $1.83\times$（远非 $L$ 或 $L^2$）；
- 图像 mean-pool 读出 std $0.107\approx$ token 平均位置 std $0.134$ → mean-pool 几乎没稀释信号（命题 A 预测的 $1/L$ 稀释不存在）；
- 读出跨样本成对余弦 $=0.9815$ → 方向近常数，`F.normalize` 后 std 从 $0.107$ 塌到 $0.006$；
- 梯度探针：align 项对 query 的梯度是 escape 项的 $50$–$56\times$（text query $50\times$、`align_proj` $56\times$）→ query 被对齐项钉住。

**根因**：命题 A 的全部 $L\times/L^2\times$ 上界都建立在**位置不相关**前提（$\forall l\ne m,\ \mathrm{Cov}(x_{\cdot,l},x_{\cdot,m})=0$，见 `AntiCollapse/ReadoutCollapse/AttentionPooling.lean` A2–A6）上。图像编码器的实测输出违反该前提，落在**对偶的共模 / 秩 1 regime**：位置 $l$ 的跨样本变异可分解为「位置增益 $c_l$」×「样本分 $y_b$」，即 $x_{b,l}=c_l\,y_b$（沿任意单位方向 $u$ 投影后成立；实测 mean-pool 读出 $\approx$ 平均位置 std 正是这一分解的证据——变异是跨位置共享的公共模式，而非位置特异）。形式化见 [`lean-math/LeanMath/AntiCollapse/ReadoutCollapse/ReadoutRankCollapse.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/ReadoutCollapse/ReadoutRankCollapse.lean)（命名空间 `ReadoutRankCollapse`，有限 batch、纯 $\mathbb R$ 代数，`lake build` 通过、无 `sorry`/`axiom`）。核心命题：

**定理 1（共模下池化 = 公共信号的标量缩放，`pool_commonMode` / `poolVar_commonMode`）**：若 $x_{b,l}=c_l y_b$，则对任意权重 $\alpha$，$\mathrm{pool}_b=\bigl(\sum_l\alpha_l c_l\bigr)y_b$，故 $\mathrm{Var}_b(\mathrm{pool})=\bigl(\sum_l\alpha_l c_l\bigr)^2\mathrm{Var}(y)$。**池化只改变公共信号 $y$ 的标量幅度，不改变其方向**——mean-pool 与 attn-pool 的差异仅为标量 $\frac1L\sum_l c_l$ 与 $\sum_l\alpha_l c_l$ 之比。

**定理 2（共模违反命题 A 的前提，`posCov_commonMode` / `commonMode_not_uncorrelated`）**：共模下 $\mathrm{Cov}(x_{\cdot,l},x_{\cdot,m})=c_l c_m\,\mathrm{Var}(y)$。当 $c_l,c_m\ne0$ 且 $\mathrm{Var}(y)>0$ 时协方差非零 ⇒ A2–A6 的不相关前提为假，$L\times/L^2\times$ 上界不适用。

**定理 3（attn 增益由位置增益离散度决定，非 $L^2$，`poolVar_le_maxgain`）**：共模下任意单纯形 $\alpha$ 有 $\mathrm{Var}_b(\mathrm{pool})\le\max_l c_l^2\,\mathrm{Var}(y)$，故 attn 相对 mean 的增益上界为 $\bigl(\max_l|c_l|\cdot L/\sum_l c_l\bigr)^2$。当 $c_l$ 近似相等（图像），attn $\approx$ mean——这精确解释了实测 fit 上界仅 $1.83\times$（对应 $\max|c|/|\bar c|\approx\sqrt{1.83}\approx1.35$，位置增益高度均匀）。

**定理 4（纯幅度共模下归一化读出与 $\alpha$ 无关，`normalized_pool_constant` / `normalizedPool_variance_zero`）**：若 $c_l>0$ 且 $y_b>0$（纯幅度变异、方向固定），则对任意单纯形 $\alpha$，归一化池化值 $\mathrm{pool}_b/|\mathrm{pool}_b|\equiv1$，跨样本方差 $=0$，与 $\alpha$ 完全无关。

**定理 5（核心结论，`mean_and_attn_normalized_equal`）**：在定理 4 条件下，**mean-pool 与任意 attn-pool 产生完全相同的归一化读出**。因此把读出从 mean-pool 换成 attn-pool **不可能**改变归一化读出，也就不可能修复读出塌缩——实测「训练 attn 读出 $\equiv$ mean 读出」正是本命题的实例。

**为什么这解释了负结果**：瓶颈不在池化算子的选择，而在编码器输出的跨样本变异是秩 1 / 共模的。此时（a）池化无法改变读出方向（定理 1），（b）L2 归一化把仅剩的幅度变异也抹平（定理 4），所以换任何池化都无效；attn query 收不到能区分样本的梯度信号（方向已塌缩），再叠加 align:escape 梯度 $50$–$56\times$ 的压倒性对齐压力，query 自然停在初始化的均匀对称点（熵 $=\ln L$）。

**与命题 A 的关系（对偶而非矛盾）**：命题 A 处理「位置不相关、判别信号集中在少数位置」regime（文本更接近：text query 学到了数据无关的 pad-避让掩码，fit 上界 $0.369$ vs 训练 $0.263$，仍有提升空间）；命题 C 处理「位置完全共模、变异是公共模式」regime（图像）。两者覆盖互补的协方差结构，A 的 $L^2\times$ 保证在 C 中被违反（定理 2）。

**契约一致性核对（AGENTS.md）**：本结论是对**诊断**的数学刻画，不改变模型结构或损失；若据此修改，改动必须对应 §2.2.8 防线并保持 $Z$ 连续（§2.6，不引入语义量化瓶颈）、下游 $[B,d]$ 契约不变、三档可扩展（tiny CPU 冒烟仍可运行）。

**验证顺序**：① tiny/CPU 复现图像 token 的共模结构（验证 $x_{b,l}\approx c_l y_b$ 的拟合优度 / 有效秩）→ ② 在 tiny 上验证修复方向（见下）→ ③ 3B 对比。

###### 2.2.8.1.4 修复可行性：逃逸损失前移 + token 有效秩正则（命题 D，Lean 验证）

**（Lean 形式化：`AntiCollapse/ReadoutCollapse/EscapeLossFeasibility.lean`，命名空间 `EscapeLossFeasibility`，`import Mathlib` / `LeanMath.AntiCollapse` / `LeanMath.ReadoutRankCollapse`；`lake build` 通过、无 `sorry` / 无新增公理；与 §1.0 对照表一致。）**

命题 C（§2.2.8.1.3）定位了根因：编码器输出跨样本变异为共模 / 秩 1 ⇒ 读出方向塌缩 + L2 归一化抹平幅度。据此有两条互补的修复路线，本小节证明它们在数学上**可行**——即在共模吸引子处能产生**非零、非退化**的逃逸梯度，且不破坏 $Z$ 连续性契约。

**修复 1（首选，低风险）：把逃逸方差/协方差损失从归一化后的 readout 前移到归一化前的 pooled。**

现行 `psi_h_var` / `align_var` 等逃逸项作用在归一化读出（`img_cls = F.normalize(pooled)`）上。命题 C 定理 4 已证：纯幅度共模下归一化读出跨样本方差 $=0$。本小节补一个严格正对照：

- 记 $s = \sum_l \alpha_l c_l$，$p_b = \mathrm{pool}_b = s\, y_b$（命题 C 定理 1）。则 $\mathrm{Var}_b(p) = s^2 \mathrm{Var}(y)$（`poolVar_commonMode`）。
- 若 $\mathrm{Var}(y) > 0$ 且 $s \ne 0$，则 $\mathrm{Var}(p) > 0$（定理 `poolVar_pos_of_commonMode`）——**归一化前** pooled 携带非零跨样本变异。
- 同时 $\mathrm{Var}(\mathrm{normalize}(p)) = 0$（命题 C 定理 4，`normalizedPool_variance_zero`）——**归一化后** readout 变异为零。
- 桥接引理 `variance_zero_iff_std_zero`（$\mathrm{Var}=0 \iff \sigma=0$）给出：归一化后方差惩罚 $\mathrm{varPenalty}(\sigma)$ 钉在塌缩值 $1$（`post_norm_escape_penalty_degenerate`），损失饱和、不携带方向信息；而归一化前 $\sigma > 0$，惩罚 $<1$ 且有非零梯度。

主定理 `escape_loss_pre_norm_feasible` 把两侧并置：

$$\big(\mathrm{Var}(p) > 0\big) \ \wedge\ \big(\mathrm{Var}(\mathrm{normalize}(p)) = 0\big).$$

故把逃逸损失从 readout 前移到 pooled 是**恢复逃逸梯度的必要操作**。注意它只恢复**幅度**信号（$s^2\mathrm{Var}(y)$ 项），不恢复**方向秩**——须配合修复 2。梯度动力学 caveat 同 §2.2.8：gauss 惩罚 $(\sigma^2-1)^2$ 在 $\sigma\to0$ 时梯度 $\propto 4\sigma(\sigma^2-1)\to0$，故 pooled 上的主逃逸项应选方差 hinge（$\nabla=-1$，$\sigma<1$ 时恒活），gauss/cov 为辅，与现行 `align_var`+`align_gauss` 配对一致。

**修复 2（治本，直接打根因）：对编码器输出的居中 token 施加样本有效秩正则（IPR）。**

命题 C 定理 3 指出 attn 增益由位置增益离散度决定；根因是 $c_l$ 均匀 ⇒ token 跨样本为共模 ⇒ 样本 Gram 秩 1。显式惩罚样本 Gram 的谱集中度可直接打破该吸引子。

设 $Z \in \mathbb{R}^{B\times Nd}$ 为 batch 居中的摊平编码器 token（$\sum_b Z_{b,:}=0$），样本 Gram $G = \tfrac1B Z Z^\top \succeq 0$，归一化谱 $p_i = \lambda_i / \mathrm{tr}(G)$（$\lambda_i\ge0$，$\sum_i p_i = 1$）。逆参与比

$$\mathrm{IPR}(G) = \frac{\mathrm{tr}(G^2)}{\mathrm{tr}(G)^2} = \sum_i p_i^2.$$

两条已证事实：

1. **谱刻画（`ipr_one_iff_at_most_one_nonzero`）**：$p_i\ge0,\ \sum p_i=1 \Rightarrow \big(\sum p_i^2 = 1 \iff \forall i,\ p_i\in\{0,1\}\big)$。即 $\mathrm{IPR}=1 \iff$ 至多一个特征值非零 $\iff \mathrm{rank}(G)\le1$。下界（`ipr_lower_bound`，Cauchy-Schwarz）：$\sum p_i^2 \ge 1/B$，等号 $\iff$ 谱均匀（满秩 $B$）。故 $\mathrm{IPR}\in[1/B,1]$：$1$ = 秩 1 塌缩，$1/B$ = 各向同性满秩——最小化 IPR 严格推离秩 1。
2. **共模 ⟹ IPR=1（`commonMode_gram_ipr_one`）**：居中共模 $v_{b,k}=(y_b-\bar y)c_k$（`centeredCommonMode`）⟹ Gram 分解为外积 $W_{ij}=\|c\|^2(y_i-\bar y)(y_j-\bar y)$（`commonMode_gram_factor`）⟹ $\mathrm{tr}(W^2)=\mathrm{tr}(W)^2$ ⟹ $\mathrm{IPR}=1$（非退化 batch $\|y-\bar y\|^2>0$、非平凡增益 $\|c\|^2>0$）。

即**共模吸引子恰是 IPR 损失的全局最大值**，$\nabla\mathrm{IPR}$ 严格把编码器推离共模——直接打破命题 C 定理 3 的「$c_l$ 均匀」根因。IPR 是 $Z$ 的光滑有理函数（一次 $B\times B$ Gram + 两个迹，`sampleGram` / `ipr`），保 $Z$ 连续；GPU 代价 $O(B_{\mathrm{eff}}^2 Nd)$（$B_{\mathrm{eff}}$ 见下），比现行 $N^2$ Gram-anchor 项在大 $N$ 时更省；无新参数；tiny CPU 可跑（matmul + trace）。

> **⚠️ 有效 batch 必要条件（Fix 2 实测失效根因，已 Lean 形式化）**：原实现以 per-microbatch $B$ 估计 IPR，显存受限下 $B=2$。但**两点 batch 居中恒为秩 1**：记居中 $z_c=[v;-v]$（`batchCentered_two_antisymm`），则样本 Gram 为外积 ⇒ $\mathrm{IPR}\equiv 1$（`centered_two_gram_ipr_one`），与数据真实秩无关——是常数、$\nabla\mathrm{IPR}=0$，故 Fix 2 在 $B=2$ 不提供任何逃逸信号。实测 TF `token_ipr_img` 钉在 $0.9996$ 正是此测量假象（$B=32$ 真值 $\mathrm{IPR}\approx0.20$，子采样曲线：$B{=}2\to1.00\pm0.00$、$B{=}3\to0.62$、$B{=}6\to0.37$、$B{=}32\to0.20$）。反之 $B_{\mathrm{eff}}\ge3$ 时 IPR 非退化（`ipr_three_centered_lt_one`：存在居中三点 $\mathrm{IPR}=5/8<1$）。
> **修正（GPU 友善、无新参数、保 $Z$ 连续）**：与 align 路径 `_ac_buf_{i,t}` 同语义，给 `token_rank` 加 AC buffer —— 同一 grad_accum 窗口内先前 microbatch 的**摊平 token**（`detach`，不回传梯度）与当前 microbatch（带梯度）拼接，在 $B_{\mathrm{eff}}=\mathrm{grad\_accum}\cdot B$ 上估计 IPR；统计量跨样本共享、梯度只回传当前样本（与 BatchNorm 同语义）。缓冲由 `train.py` 每个 optimizer step `_reset_ac_buffer()` 清空；`grad_accum=1` 时缓冲恒空，退化为原行为（向后兼容）。显存仅存 $(\mathrm{grad\_accum}-1)$ 份 detach 摊平 token（3B 档 $N{=}4096,d{=}768,B{=}2,gs{=}3\Rightarrow\sim50\mathrm{MB}$，可忽略）。当前配置 $B{=}2,\mathrm{grad\_accum}{=}3\Rightarrow B_{\mathrm{eff}}{=}6$，IPR 从此可测、逃逸梯度存活。

**两修复的协同**：修复 1 恢复逃逸梯度的"存在性"（让 escape 通道在吸引子处不死），修复 2 提供逃逸的"方向性"（把 token 推离秩 1 共模）。前者是后者生效的前提——若 escape 总梯度为零，任何方向正则都被 align 的 $50\times$ 压力淹没。

**契约一致性核对（AGENTS.md）**：

- $Z$ 连续（§2.6）：IPR 是连续有理函数，pooled 方差/协方差是连续函数 ⇒ 不引入语义量化瓶颈。✓
- 下游 $[B,d]$ 读出契约不变：仅改损失，不改 `forward` 输出形状。✓
- 三档可扩展：tiny CPU 冒烟可运行（无新模块、无 GPU-only 依赖）；mid/large 走 `torch.compile`/SDPA，IPR 的 $B\times B$ Gram 可熔入现有 fused 路径。✓
- 配置驱动：新增权重默认 $0.0$（关闭）⇒ 旧 run 行为完全不变（向后兼容）。✓
- dev 冒烟代码放 `dev/`，不混入生产模块。✓

**验证顺序**：① tiny/CPU 冒烟确认新损失项进计算图、`total` 下降、无崩溃 → ② 3B 从 `jepa_attn_ab`（step-300，已塌缩）resume 施加修复，监控 readout 余弦相似度（目标：从 $\approx0.98$ 下降）、`pooled` 方差（目标：上升）、token IPR（目标：从 $\approx1$ 下降），对比 fix10 基线（`align_gauss`≈0.99、`align_std`≈0.05、`psi_h_var`≈1.94）且不撑爆 align。

##### 2.2.8.2 `align_gauss` 钉死在 0.9x 的代数根因：梯度量级失衡与低位均衡锁死（Lean 验证）

**现象（3B 真机，多轮复现）**：`align_gauss = \mathbb E_j[(\sigma_j^2-1)^2]`（作用于对齐投影空间 `model.embed(\text{img\_cls})` 的跨样本标准差）长期钉在 $0.9$–$0.99$，对应投影每维标准差 $\sigma\approx0.05$–$0.2$（解 $(\sigma^2-1)^2\approx0.9\Rightarrow\sigma^2\approx0.05$），远低于健康值 $\sigma=1$。把 `align_gauss_weight` / `align_var_weight` 调大若干倍（fix7：$0.2\to0.5$，$\times2.5$）后零改善。梯度诊断实测：$\|\nabla\text{align}\|_{\text{proj}}/\|\nabla\text{align\_gauss}\|_{\text{proj}}\approx5100\times$，$\|\nabla\text{align}\|_{\text{proj}}/\|\nabla\text{align\_var}\|_{\text{proj}}\approx1560\times$。本节把该经验现象提升为严格定理。

**标量化模型**。把对齐投影空间的「展开程度」抽象为标量 $\sigma\ge0$（$\sigma=0$ 全塌缩，$\sigma$ 大则展开）。总损失

$$L(\sigma)=\alpha\cdot A(\sigma)+\beta\cdot G(\sigma),$$

其中 $A$ 是对齐损失（余弦/DINO CE，本质：样本靠拢 $\Rightarrow$ 损失下降，故 $A'(0)<0$），$G$ 是反塌缩正则。这是对高维动力学的标量化近似，只捕捉「对齐倾向于压缩跨样本展开度」这一本质，不刻画各向异性。

**定理 1（权重无关性，`totalLoss_deriv_at_collapse`）**。gauss 反塌缩 $G(\sigma)=(\sigma^2-1)^2$ 在塌缩点 $\sigma=0$ 处导数为 $0$（已证 `gaussPenalty_hasDerivAt_collapse`：$G'(0)=4\sigma(\sigma^2-1)|_{\sigma=0}=0$），故

$$L'(0)=\alpha\cdot A'(0)+\beta\cdot G'(0)=\alpha\cdot A'(0),$$

**与反塌缩权重 $\beta$ 完全无关**。代数根因：$\beta\cdot G'(0)=\beta\cdot0=0$ 被精确消去。$\Rightarrow$ 调大 `align_gauss_weight` 无法改变塌缩点的梯度方向——逃逸项在该点根本不贡献梯度，只有对齐项 $\alpha\cdot A'(0)$ 在起作用。这定量解释了 fix7 的失败。

**推论 1（下降方向，`collapse_is_descent_direction`）**。若 $\alpha>0$ 且对齐在塌缩点仍有拉力 $A'(0)<0$，则 $L'(0)<0$：$\sigma$ 减小（更塌缩）使损失下降，$\sigma$ 增大（逃逸）使损失上升。该方向与 $\beta$ 无关。

**定理 2（局部锁死，`local_min_right_of_collapse`）**。若 $f$ 在 $0$ 处可微且 $f'(0)<0$，则存在 $\delta>0$ 使得对所有 $\sigma\in(0,\delta)$，$f(\sigma)<f(0)$。即 $\sigma=0$ 是 $f$ 的**右侧严格局部极小**：表征一旦进入塌缩盆地，在逃逸梯度（gauss）于 $0$ 处消失的情况下，无法靠自身梯度推出。这正是 `align_gauss` 钉在 $0.9$x、`align_std` 卡在低位不动的代数根因——不是「没收敛」，而是被锁在一个低方差均衡点。

**修复的两条数学路径（必要条件，非充分）**。要打破定理 2 的锁死，必须让 $L'(0)\ge0$，即要么削弱 $A'(0)$，要么让 $G'(0)\neq0$：

- **路径 (a)：反塌缩正则在 $\sigma=0$ 处须有非零导数**。定理 3（`varPenalty_deriv_at_collapse`）：$\text{varPenalty}=\mathrm{relu}(1-\sigma)$ 在 $\sigma=0$ 处导数 $=-1\neq0$（对比 gauss 的 $0$）。这正是项目默认并用 `align_var`（relu，梯度 $-1$，负责从深度塌缩逃逸）与 `align_gauss`（$(\sigma^2-1)^2$，收敛到目标 $\sigma=1$）的原因。但推论 2（`var_needs_huge_weight`）：改用 var 后 $L'(0)=\alpha\cdot A'(0)-\beta$，要使 $\sigma=0$ 变为上升方向需 $\beta>\alpha\cdot|A'(0)|$；实测 $|A'(0)|$ 对应的梯度比是 $\sim1560\times$，故需 $\beta\approx1560\cdot\alpha$ 才能追平——会毁掉对齐任务。$\Rightarrow$ **仅靠加强反塌缩权重不是可行修复**。

- **路径 (b)：对齐损失在塌缩点的导数 $A'(0)=0$（归一化解耦）**。定理 4（`cosineAlignLoss_scale_invariant`）：余弦对齐损失 $1-\cos(x,y)$ 对任意正缩放 $r>0$ 不变：$\text{cosineAlignLoss}(rx,ry)=\text{cosineAlignLoss}(x,y)$。意义：对齐损失只依赖表征的**方向**，不依赖**幅度**，因此 align 无法通过「压缩所有样本的整体幅度」来降低损失——这条获利路径被堵死。让对齐损失对塌缩的幅度分量不敏感，从而 $A'(0)$ 的幅度分量消失，打破定理 2 的锁死条件（align 不再把 $\sigma$ 往 $0$ 拉）。DINO 的 softmax CE 理论上已具备此性质（softmax 对均匀缩放不变）；BYOL 的 cosine 同样满足。但需注意：**定理 4 针对「共同幅度缩放」**，跨样本方差塌缩（样本间方向靠拢）仍需 gauss/var/uniformity 约束；归一化的作用是移除幅度塌缩捷径、降低逃逸难度，而非单独解决全部塌缩。

**与上游根因的关系**。本节分析的是「对齐投影空间」的梯度动力学。但 §2.2.8.1（命题 C）已确认上游 readout（mean-pool）本身先塌缩：喂给投影头的 `img_cls` 跨样本方差就接近 $0$，投影头第一层 LayerNorm 是 per-sample 归一化、不增加跨样本变异。因此**完整修复必须上游下游同时治理**：上游用命题 D 的逃逸损失前移 + token IPR 打破 readout 共模（已落地），下游用本节路径 (b) 的归一化解耦削弱 align 拉力——两者缺一不可。这也解释了为什么仅修上游后 `align_gauss` 仍可能不佳：下游 1000:1 的量级失衡未被打破。

**契约一致性核对（AGENTS.md）**。

- $Z$ 连续（§2.6）：定理 1–3 是一元微积分，定理 4 涉及的余弦/范数/内积都是连续映射，不引入量化或离散瓶颈。✓
- 不修改现有损失公式：本节是**诊断 + 修复方向的理论凭据**，落地（路径 (b)）需在 `alignment.py` / `losses.py` 中对对齐输入加 L2 归一化，属后续实现；本节不改 `math.md` 任何已有公式。✓
- 三档可扩展：定理 4 的归一化是逐样本 $O(d)$ 运算，tiny/CPU 冒烟与 mid/large 同构生效，无 GPU-only 依赖。✓
- 诚实边界：标量化 $\sigma$ 模型是近似，未刻画跨维度/跨样本的各向异性塌缩；定理 4 只排除幅度塌缩捷径，不排除方向塌缩。完整修复需命题 D（上游）+ 路径 (b)（下游）联合，并经远程训练验证。

形式化证明见 [`lean-math/LeanMath/AntiCollapse/SecondOrder/LowVarianceEquilibrium.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/LowVarianceEquilibrium.lean)，已由 `lake build`（Lean 4.36.0 + mathlib）编译通过、无 `sorry`/`axiom`。

**落地状态**：路径 (b) 已实现为配置项 `align_normalize`（[model/config.py](file:///home/simon-ma/JEPA/model/config.py)，默认 `True`（.trae 1b 对照证明有益，findings.md §4.2a；3B 验证前曾保守关闭，现按 1b 证据翻为默认开），在 [training/losses.py `alignment_loss`](file:///home/simon-ma/JEPA/training/losses.py) 中对四个对齐张量（online/target × img/txt）进损失前做 `F.normalize`。关键解耦（**历史实现描述，2026-12-04**）：当时 `align_gauss`/`align_var` 作用在未归一化的 `model.embed` 原始输出上；这些损失现已从总损失删除，仅保留诊断计算。当前承担二阶约束的是 `align_spectral`，其统计同样来自未归一化输出；具体以 `losses.py` 为准。`byol`/`infonce` 的 cosine 已天然满足定理 4（归一化幂等无副作用），本项主要补齐 `dino`/`dinov3` 的缺口（softmax 对正缩放不不变 + `DINOHead.student` 无 final LayerNorm ⇒ 输出幅度自由）。已通过 tiny/CPU 冒烟（总损失下降、无 NaN/Inf、梯度正常回传、可 `--align-normalize 0` 退回旧行为对照）；3B 从头训练的效果验证见远程 run。该落地保持 $Z$ 全程连续（L2 归一化是连续映射，`eps` 兜底零向量）、三档同构（逐样本 $O(d)$，tiny/CPU 与 mid/large 一致）、不修改任何既有损失公式（仅新增一个可开关的归一化分支（默认开））。

#### 2.2.9 文献对比：JEPA 家族防塌缩机制与可吸收改进（2026-11 调研）

> 本节对照 2022–2026 年 JEPA 家族与相关自监督方法的防塌缩机制，逐项标注本架构（§2.2.4 / §3.4 / §3.7.3）**已覆盖**与**缺口**，并给出可吸收的改进建议。每条建议都先对照本框架契约：是否保持 $Z$ 全程连续（§2.6，不引入语义量化瓶颈）、是否加强而非削弱反塌缩、对应哪条既有公式/命题。**结论先行**：本架构已吸收经典配方的绝大部分（EMA/stop-grad、I-JEPA 块掩码、VICReg 方差+协方差、高斯正则、DINO centering、DINOv3 Gram-anchoring、冻结锚点、跨模态掩码、PSCO 算子五道防线、PAC 课程），最大的前沿缺口是**只用到二阶统计（方差+协方差），未做全分布匹配**，以及**对"该保留什么信息"无显式约束（静态塌缩风险）**。

##### (A) JEPA 家族与相关方法的防塌缩机制对照

| 方法 | 防塌缩核心 | 空间 | 本架构对应 | 状态 |
|---|---|---|---|---|
| JEPA 概念（LeCun 2022, OpenReview BZ5a1r-kVsf） | 非对称 x-/y-encoder 避免塌缩；预测在连续 latent | latent | §2.2 双编码器结构 | ✅ 已覆盖 |
| I-JEPA（2301.08243, ICCV 2023） | EMA target + stop-grad + 单测 predictor + 多块语义 mask（防抄捷径）；L2 | latent | §2.2.3 式(31) EMA；§2.2.1 块掩码（Lean `block_interior_no_shortcut`） | ✅ 已覆盖 |
| V-JEPA（2404.08471） | 同 I-JEPA，损失改 L1；可学习 mask token | latent | 同 I-JEPA（本架构用 cosine） | ✅ 已覆盖 |
| V-JEPA 2（2506.09985） | 固定 EMA 系数（不再 ramp）+ 3D-RoPE；EMA target + L1 | latent | 本架构 EMA 固定 μ=0.99（同向）；RoPE 待接入 | ✅ 主体覆盖 |
| MC-JEPA（2307.12698） | content/motion 解耦，防共享 encoder 互相污染 | latent | 本架构图文共享主干 + 薄接口（§2.8） | ✅ 同构覆盖 |
| H-JEPA（2610.06805） | 每层独立 latent 空间，端到端 | 多层 latent | 本架构单 Z（§3.7.3 算子在 Z 内迭代，非多层） | ⚠️ 方向不同，不强求 |
| C-JEPA（NeurIPS 2024） | I-JEPA + **显式 VICReg 方差/协方差**防整体塌缩 | latent | §2.2.4(b)(c) token Z + 对齐空间双施加 | ✅ 已覆盖（且更强） |
| Human-JEPA（2608.21160） | dense target 锚定**冻结初始化**防 silent collapse；forecasting mask | latent | §2.2.4(d) 冻结锚点 f₀（Lean `frozen_anchor_stationary`） | ✅ 已覆盖（同源） |
| SALT / Rethinking JEPA（2509.24317） | 先像素重建训 teacher → **完全冻结**，学生 JEPA 预测其 latent | latent | 本架构冻结 f₀ 是初始化副本（更省算力，等价锚定） | ✅ 已覆盖 |
| LeJEPA / SIGReg（2511.08544） | **全分布匹配**：SIGReg 把 latent 推向各向同性高斯（特征函数/Epps-Pulley 随机投影检验），单超参、无 EMA/stop-grad | latent | 本架构只有二阶（方差+协方差+(σ²−1)²） | ❌ **缺口** |
| LeWorldModel（2603.19312） | 预测损失 + SIGReg（λ=0.1, M=1024 投影）；端到端无启发式 | latent | 同上 | ❌ **缺口** |
| UniJEPA（2608.07409, ICML 2026） | 球形高斯 χ² 正则（随机投影正态性检验），可证防塌缩、无 EMA | latent | 本架构 (b′) 只约束方差=1（二阶对角），非全分布 | ❌ **部分缺口** |
| λ-JEPA / SACReg（2609.35288） | **全协方差 log-det 正则**下放到 backbone：½[‖μ‖²+tr(Σ)−log det(Σ+εI)−d]；证明 projector 高秩 ≠ backbone 高秩 | latent(backbone) | 本架构 var/cov 已下放到 backbone Z，但形式弱于 log-det | ❌ **缺口**（形式升级） |
| VISReg（2606.02572） | 方差（尺度）+ **Sliced-Wasserstein sketching**（形状）替代协方差；少投影比 SIGReg 稳 | latent | 本架构协方差仅二阶；SWD 形状未做 | ❌ **缺口** |
| KerJEPA（2512.19605） | 证 SIGReg ≡ 切片 MMD（高斯核+高斯先验），推广到核差异族 | latent | 可作为 SIGReg 的实现/理论背书 | ❌ 理论参考 |
| DINO（2104.14294） | centering + sharpening + EMA | assignment | §3.4 DINOHead（Lean `centered_constant_is_zero`） | ✅ 已覆盖 |
| DINOv2（2304.07193） | + iBOT mask 预测 + **KoLeo 正则** | assignment+latent | 缺 KoLeo | ❌ **缺口**（易补） |
| DINOv3（2508.10104） | + **Gram-anchoring** + Sinkhorn-Knopp centering + KoLeo(0.1)；仅 >ViT-L 长训开 Gram | assignment+latent | §3.4 Gram-anchoring ✅；centering 用 softmax（非 Sinkhorn）；缺 KoLeo | ⚠️ 部分覆盖 |
| SwAV（2006.09882） | Sinkhorn-Knopp 均匀聚类分配（最优传输，防模态塌缩） | code | 未用 | ❌ 可选（centering 升级） |
| VICReg（2105.04906） | 方差 hinge + 协方差去相关 + 不变量 | latent | §2.2.4(b)(c) | ✅ 已覆盖 |
| Barlow Twins（2103.03230） | 互相关矩阵→单位阵（去相关） | latent | 未用（协方差已覆盖同等能力） | ⚠️ 等价能力已有 |
| WMSE（2007.06346） | 批白化 + 正样本 MSE | latent | 未用白化 | ❌ 可选 |
| BYOL（2006.07733）/ SimSiam（2011.10566） | EMA + stop-grad + 单测 predictor | latent | §2.2.3 | ✅ 已覆盖 |
| EBReg（2611.11379, LeCun 组 2026-11） | 潜空间 **score 场**做平滑边际熵最大化（去噪 score matching）；score 与本架构 OT 直线 Flow 速度场**仿射对偶**：`(1-t)·s = t·u - z_t`（Lean `velocity_score_duality`） | latent(score) | §4 Flow 速度场复用为 score 场（零/双头） | ❌ 缺口（对偶已证，落地待做） |
| IConE（2603.15263, 2026-03） | 可学习 instance anchor 表 + 超球面多样性，防塌缩与 batch 解耦（可到 batch=1） | 全局 anchor 表 | 本架构退化为**无参数均匀性** + 复用冻结 f₀（Lean `anchor_table_params_gt_uniformity`） | ❌ 缺口（退化方案，避免 O(N×d) 显存） |

##### (B) 缺口分析与可吸收改进（按优先级 + 契约兼容性）

**改进 1（最高优先级）：把反塌缩正则从「二阶统计」升级为「全分布匹配」，下放到 backbone Z。**

- **现状**：本架构对 backbone 输出 token 序列 $Z$ 施加方差 (b) 与协方差 (c)（二阶：每维方差、维度间协方差），对对齐投影空间 $g_\theta(\text{CLS})$ 再叠加高斯 $(\sigma_j^2-1)^2$（(b′)，仍只约束每维边际方差=1，是二阶对角）。这些**都不约束分布的高阶形状**（偏度、峰度、跨维联合分布）。
- **前沿结论**：
  - LeJEPA/SIGReg（2511.08544）证明**各向同性高斯 $\mathcal N(0,I)$ 是最小化下游预测风险的最优 embedding 分布**；SIGReg 沿 $M$ 个随机 1D 方向做特征函数（Epps-Pulley）正态性检验，聚合迫使整体分布匹配高斯，**构造上排除塌缩**（常数/低秩在任意随机方向投影都偏离 $\mathcal N(0,1)$）。KerJEPA（2512.19605）证其 ≡ 切片 MMD。
  - VISReg（2606.02572）解耦「尺度 vs 形状」：保留方差项管尺度，用 **Sliced-Wasserstein sketching** 管全分布形状；在**少投影/单卡/小 batch** 下比 SIGReg 稳定得多（VISReg 报告单卡 K=128→1024 仅差 2.44%，SIGReg 差 13.88%）。
  - SACReg / λ-JEPA（2609.35288）用**全协方差 log-det** $\tfrac12[\|\mu\|^2+\mathrm{tr}(\Sigma)-\log\det(\Sigma+\varepsilon I)-d]$，严格强于 VICReg 的分离方差+协方差；并证明 **projector 高秩 ≠ backbone 高秩**（给反例），故正则必须下放到 backbone。
- **与本架构契约的兼容性**：
  - **$Z$ 全程连续（§2.6）**：SIGReg/VISReg/SACReg 都是 $Z$ 的连续函数（随机投影、特征函数、协方差、log-det 均连续可微），**不引入量化或离散瓶颈** ✅。
  - **反塌缩**：严格加强（全分布匹配 ⇒ 满秩 + 全空间利用，排除常数/低秩/模态塌缩）✅。
  - **对应既有公式**：替换/增强 §2.2.4(b)(b′)(c)（式 36/37）。本架构 var/cov **已下放到 backbone Z**（`var_weight`/`cov_weight` 作用于 `img_tokens`），已满足 λ-JEPA "正则下放 backbone" 的要求，只需把形式从二阶升级为全分布。
- **落地建议（分两档，与 AGENTS.md 三档规模规则一致）**：
  - **小规模冒烟（CPU）/ 单卡**：优先 **VISReg** 或 **SACReg**——少投影稳定、纯线性代数、CPU 可跑。在 `losses.py` 加 `sacreg_loss(Z)`（view-averaged backbone Z 的 log-det），用 `sacreg_weight` 控制；保留现有方差项作尺度兜底。冒烟验证：$\mathrm{RankMe}(Z)$ 上升、$z_{\text{std}}$ 守住。
  - **中大规模（GPU）**：可叠加 **SIGReg**（$M=1024$ 投影/步，GPU 并行友好），与 VISReg/SACReg 二选一避免重复约束。单卡少投影时 VISReg 更稳。
  - 三者都是 **config 开关**（`distribution_reg: none | sacreg | visreg | sigreg`），默认 `none` 保持冒烟现有行为不变，中型档开启。
- **Lean 形式化建议**：可在 `lean-math/` 新增，证 (i) SIGReg 零集 = 各向同性高斯 ⇒ 排除常数/低秩（推广 `JEPAAntiCollapse.DistributionReg` 的一维结论到多维联合）；(ii) SACReg 零集 $\Leftrightarrow$ $\Sigma=I,\mu=0$（推广 `covariance_loss` 的去相关到全协方差）。

**改进 2（高优先级，与本架构规划目标强相关）：防止「静态塌缩」——显式保留任务/控制相关信息。**

- **问题**：本架构的全局统计正则（var/cov/gauss/gram）只约束**分布形状**，不指定**保留哪些信息**。2026 前沿已报告此为真实失效模式：
  - **静态塌缩（static collapse）**："Motion-Guided Contrastive Regularization for Latent World Models"（2611.06901）指出 SIGReg/LeWorldModel 等全局统计正则下，**静态背景支配表征，控制相关的状态变化被抑制**（OGBench-Cube-RB 上 LeWM 的 t-SNE 紧聚）。
  - 本架构是**世界模型 + 规划**（§4 Flow 生成、§5 自反馈修正），"该保留什么"对规划质量至关重要，因此静态塌缩风险与本架构**高度相关**。
- **与本架构契约的兼容性**：静态塌缩修复（动作/任务引导的对比正则）是连续损失、不量化 $Z$ ✅；它**补充**而非替代统计正则（统计正则保满秩，对比项保语义）✅。
- **对应既有公式**：应落在 §5（自反馈修正，当前未实现）与 §4 Flow 的条件流（§4.1.8 已有 text→image / image→text 条件流雏形）。形式：对同一输入的"控制相关变化"（如不同动作/不同未来、或图文对中改变语义的那部分）施加对比/保持损失，显式抬升其在 $Z$ 中的可分辨性。
- **落地建议**：这是**设计断言级**改进（需先确定"控制相关变化"的获取方式：视频用不同动作/帧差，图文用同一图像的不同文本描述或掩码语义分量），优先在 §5 自反馈实现时一并设计，不急于在当前表征阶段强塞。先在 `evaluation/` 加**静态塌缩诊断**：观测 $Z$ 对控制变量的互信息代理（如不同动作/帧的 $Z$ 距离分布），确认是否已发生。

**改进 3（中优先级，低成本）：补 KoLeo 正则 + RankMe 诊断。**

- **KoLeo**（DINOv2/v3 标准组件，权重 0.1）：$\mathcal L_{\text{KoLeo}} = -\frac1n\sum_i \log\min_{j\ne i}\|x_i-x_j\|_2$，作用于 ℓ₂ 归一化的 CLS 投影、per-GPU 计算；最大化 batch 内最近邻距离 → 鼓励特征均匀铺开 → **防模态塌缩**。
  - 兼容性：连续、无量化 ✅；对应 §2.2.4 表征层。代码 ~10 行，加 `koleo_weight`（默认 0 关闭，中型档开 0.1）。
  - 注意：Curia-2（2604.01987）报告 KoLeo 对结构高度均匀的数据（如某些医学影像）反而有害，故设为可关；通用多模态数据上是稳健低风险增益。
- **RankMe 诊断**（λ-JEPA 2609.35288 引用，Garrido 2023）：$\mathrm{RankMe}=\exp(-\sum_k p_k\log p_k)$，$p_k=\sigma_k/\sum\sigma$ 为 $Z$ 协方差特征值的归一化分布。它比 $z\_std$ 更灵敏地反映有效秩（与下游性能相关）。加进 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `stats`（不反传），作为塌缩预警主指标：RankMe 持续下降 = 维度/低秩塌缩前兆。

**改进 4（中优先级）：DINO centering 升级为 Sinkhorn-Knopp；EMA 动量 ramp。**

- **Sinkhorn centering**：DINOv3（2508.10104）把教师 centering 从 softmax 换成 **Sinkhorn-Knopp（SwAV 式）**，强制原型均匀利用 → 防模态塌缩。本架构 [alignment.py](file:///home/simon-ma/JEPA/model/alignment.py) 的 `DINOHead` 目前用 EMA 均值 softmax centering，可升级。中等改动（替换 centering 算子），config 开关 `dino_centering: softmax | sinkhorn`。
- **EMA 动量 ramp**：I-JEPA 把 μ 从 0.996 余弦升到 0.9999（早期快速追随避免冷启动、后期冻结稳定目标）；V-JEPA 2 则固定。本架构固定 μ=0.99。可加可选 ramp（`ema_schedule: fixed | cosine`），低风险。注意 Drive-vs-Decay（2610.02344）理论：μ 与 mask ratio、predictor 规模共同决定稳定比 $\mu_{\text{stab}}=\gamma/\sigma$，需联合标定（见改进 5）。

**改进 5（低优先级，诊断/调参）：Drive-vs-Decay 稳定性理论 + 高 mask 比塌缩监控。**

- Drive-vs-Decay（2610.02344）在 trivial 不动点附近线性化 JEPA 梯度流，给出每模态稳定比 $\mu_i=\gamma_i/\sigma_i$（数据侧 × predictor 侧）；$\mu>1$ 逃出塌缩，超临界模态数 = 可涌现表征的秩预算。mask ratio 升高、predictor 过强都会压低 $\gamma$ 使 $\mu\to0$（落回塌缩吸引域）。
- **本架构风险点**：`cross_mask_ratio_end=0.8`（交叉掩码终点掩码比 0.8）偏高。EEG JEPA（2609.33487）报告**高 mask 比 + 同时刻所有通道被掩**会引发 "bias-inflation collapse"（塌缩为位置查找表）。本架构交叉掩码是**跨模态**（掩图像时文本上下文存活，反之亦然），context 信息量有保障，风险降低；但单模态 JEPA 的 `mask_ratio=0.5` 若上探需谨慎。
- **落地**：在 `stats` 持续记录 `z_std` / RankMe 与 mask ratio 的联动；若 scale 实验中 mask 比上调，按 Drive-vs-Decay 校准 predictor 规模与 μ，保持 $\mu_{\text{stab}}>1$。属调参/监控，非新增损失。

**改进 6（低优先级，可选）：V-JEPA 2.1 式深度自监督。**

- V-JEPA 2.1（2603.14482）在 backbone **多个中间层**同时施加预测目标（deep self-supervision）+ 让 visible 与 masked token 都贡献训练信号，显著提升 dense 特征。本架构 JEPA 预测只在最终层 $Z$ 上做。可把预测目标分层施加（需 predictor 适配多层），中等改动，maps to §2.2.5（主干）。规模化阶段再考虑。

##### (C) 与本架构契约的总览核对

| 改进 | $Z$ 连续（§2.6） | 不引入语义量化瓶颈 | 加强反塌缩 | 对应既有公式/命题 | 优先级 |
|---|---|---|---|---|---|
| 1. 全分布匹配（SACReg/VISReg/SIGReg）下放 backbone | ✅ 连续可微 | ✅ | ✅ 严格加强 | 升级 §2.2.4(b)(b′)(c) 式(36)(37) | 最高 |
| 2. 静态塌缩修复（任务引导对比） | ✅ | ✅ | ✅ 补"保什么" | 新增于 §5 / §4.1.8 | 高（设计断言） |
| 3. KoLeo + RankMe 诊断 | ✅ | ✅ | ✅ 防模态塌缩 | §2.2.4 表征层 | 中（低成本） |
| 4. Sinkhorn centering + EMA ramp | ✅ | ✅ | ✅ | §3.4 DINOHead / §2.2.3 式(31) | 中 |
| 5. Drive-vs-Decay 调参 + 高 mask 监控 | — | — | ✅ 防塌缩 | 诊断，无新损失 | 低 |
| 6. 深度自监督（V-JEPA 2.1） | ✅ | ✅ | ✅ | §2.2.5 主干 | 低 |

> 所有建议均**不修改模型的核心数学结构**（$Z$ 连续性、反塌缩契约、算子谱夹层 §3.7.3、有损性命题 1/2 均不变），只在训练目标侧叠加/升级正则或诊断，符合 AGENTS.md「改动须对照 math.md」与「新增组件须 config 驱动、三档可伸缩」的规则。改进 1/3/4 为可直接落地的 config 开关；改进 2 需先在 §5 落地自反馈时设计；改进 5/6 为监控与规模化阶段事项。

#### 2.2.10 一般化：谱势反塌缩族（Spectral Potential Family）—— 把现行反塌缩机制统一为特例

**（Lean 形式化：`AntiCollapse/Spectral/SpectralAntiCollapse.lean`，全部无 sorry / 无新增公理；与 §1.0 对照表一致。）**

##### 2.2.10.1 统一视角：塌缩 = 经验协方差谱退化

§2.2.8 把所有塌缩归结为「模型找到零损失但不携带输入信息的平凡解」。代数上，这种退化**总可由居中 batch 的经验协方差矩阵 $C = \tfrac1n X_c^\top X_c$ 的谱**检测：

| 状态 | 协方差 $C$ | 谱 $\lambda(C)$ |
|---|---|---|
| 常数塌缩 | $C = 0$ | $\forall i,\ \lambda_i = 0$ |
| 低秩塌缩 | $\operatorname{rank}(C) < d$ | $\exists i,\ \lambda_i = 0$ |
| 各向异性 / 维度冗余 | 谱分布不均 | 部分 $\lambda_i \to 0$，部分过大 |
| 健康（满秩 + 全空间利用） | $C = I$ | $\forall i,\ \lambda_i = 1$（各向同性） |

现行全部反塌缩机制都是 $C$（或其 Gram 对偶 $G = X_c X_c^\top$，二者非零特征值相同）的函数，惩罚偏离 $C = I$。它们的区别只在**标量化方式**：方差 / 高斯约束 $C$ 的**对角** $\sigma_j^2 = C_{jj}$；协方差约束 $C$ 的**非对角** $C_{ij}\ (i\neq j)$；Bures / log-det 约束 $C$ 的**谱** $\lambda(C)$；score_anchor / EBReg 目标分布 $\mathcal N(0,I)$ 的协方差恰为 $C = I$；均匀性 / IConE 多样性的 pairwise 距离是 Gram 矩阵 $G$ 的函数，与 $C$ 共享非零谱。

##### 2.2.10.2 一般机制：谱势 $\rho$

定义**谱势** $\rho : \mathbb R \to \mathbb R$，满足：

1. **非负** $\rho(s) \ge 0$（合法损失）；
2. **唯一各向同性零点** $\rho(s) = 0 \iff s = 1$（唯一零损失谱 = 全 1 = 满秩各向同性，构造上排除塌缩）；
3. **塌缩严格正** $\rho(0) > 0$（常数 / 低秩塌缩 $\Rightarrow$ 损失严格正，塌缩解不可能是零损失点）；
4. **连续**（保持 $Z$ 全程连续契约 §2.6，不引入量化瓶颈）。

对居中 batch 的经验协方差谱 $\lambda = (\lambda_1,\dots,\lambda_d)$，一般谱反塌缩损失：

$$L_\rho(X) = \sum_{i=1}^d \rho(\lambda_i).$$

**一般定理（纯 $\mathbb R$ 代数，不依赖测度论 / 矩阵谱定理）**：

- $L_\rho \ge 0$；
- $L_\rho = 0 \iff \forall i,\ \lambda_i = 1$（零损失 $\iff$ 各向同性满秩，精确排除塌缩）；
- 低秩 / 常数塌缩（$\exists i,\ \lambda_i = 0$）$\Rightarrow L_\rho \ge \rho(0) > 0$；
- 全部塌缩（$\forall i,\ \lambda_i = 0$，即常数表征 $C=0$）$\Rightarrow L_\rho = d\cdot\rho(0) > 0$。

##### 2.2.10.3 现行机制是特例

| 现行机制 | 对应谱势 $\rho(s)$ | 零集 | Lean 对应 |
|---|---|---|---|
| **Bures** 协方差匹配（§2.2.9） | $(\sqrt s - 1)^2$ | $\{\forall i,\lambda_i=1\}$ | `bures_eq_spectralPenalty` |
| **谱高斯**（gauss+cov 的谱统一） | $(s-1)^2$ | $\{\forall i,\lambda_i=1\}$ | `gaussSpectralPenalty_zero_iff_isotropic` |
| **log-det**（SACReg） | $-\log s$（$s>0$） | **包含** $\{\forall i,\lambda_i=1\}$，但不与之相等：$\det C=1$ 即可零，如 $(2,\tfrac12)$；$\lambda_i\to0^+$ 时 $-\log\lambda_i\to+\infty$（无界防低秩）。只有另加 $\operatorname{tr}\lambda=d$ 等尺度约束，才可能由 AM–GM 收紧到全 1 | `logdet_zero_at_isotropic` / `logdet_zero_not_imply_all_one` / CovarianceReg 下界 |
| **方差**（§2.2.4(b)） | — | $\{\sigma_j\ge 1\}$，是各向同性的**超集**（更弱） | 被一般零集蕴含 |
| **gauss + cov**（§2.2.4(b′)(c)） | — | $\{C = I\}$（逐元） | 与一般零集**完全一致**（见下） |

**主桥接定理**（仅限 Lean 的理想总体协方差 $C=X_c^\top X_c/n$，$n\ne0,d\ne0$，并显式给定可对角化谱；对称半正定矩阵的谱定理解释是标准数学桥接）：

$$L_\rho(\lambda) = 0 \iff \forall i,\lambda_i=1 \iff C = I \iff \mathrm{gaussLoss}=0 \land \mathrm{covLoss}=0 \implies \mathrm{varianceLoss}=0.$$

即在此理想口径下，**一般谱势族的零集与 gauss + cov 的联合零集完全一致**，且在零集层面蕴含方差正则。一条谱损失可统一「对角 gauss + 非对角 cov」的分工；Bures 是同一家族的成员，log-det 则只有“全 1 为零点之一”和低秩无界惩罚，**不能无条件称为零集等价**。

> **实现口径（2026-12-04 已修正）**：此前代码使用 $C/(n-1)+\varepsilon I$，与 Lean 的总体协方差 $C/n$ 和 $C=I$ 零点不一致；`sampleCovMatrix_eq_ratio_mul_population` / `populationCov_eq_scale_of_sampleCov_id` 记录了两种归一化的差别。**当前 `spectral_from_moments` 已改为 $C/n$，不再预加 $\varepsilon I$**，并新增 `meanSpectralPenalty_zero_iff_isotropic` / `meanGaussSpectralPenalty_zero_iff_isotropic` 证明代码的 `mean` 不改变零集。因此 gauss/bures 的当前零点与理想模型一致；$\varepsilon$ 仅用于 bures/logdet 的定义域 clamp。仍需注意：非对角 `cov_from_moments` 为诊断量且使用 $n-1$；logdet 零点不唯一；$n<2$ 时谱项旁路；“零集一致”仍不等于训练动力学等价或编码器梯度非零。

##### 2.2.10.4 GPU 友善性

$L_\rho$ 只依赖一个 $d\times d$ 经验协方差矩阵的特征值谱：每 batch 一次 `torch.linalg.eigvalsh`（$O(d^3)$，$d=768$ 时 GPU ~ms，per batch 一次可忽略）或 Newton–Schulz 迭代（纯 matmul、无 SVD、可微，详见 §2.2.9 全协方差升级的落地口径），完全 batch 并行、无跨样本串行依赖。与 `CovarianceReg` 的落地口径一致。

##### 2.2.10.5 与 §2.2.9 改进方向的关系

> **历史状态说明**：本节下段记录 2026-12-03 的过渡状态（“并行新增、不删 gauss/cov”）。随后 §2.2.10.7 已实施删除 align/token 的 gauss/cov/var；当前代码以 §2.2.10.7 和 §2.2.4 前的当前公式为准。以下保留用于追溯，不代表最新损失组装。

- **改进 1（全分布匹配 / MMD）** 是谱势族的**下一步超越**：谱势只约束二阶矩谱（$C=I$），而 MMD / 特征函数 / 切片 Wasserstein 约束**整个分布**，能排除「协方差为 $I$ 但高阶矩退化」的静态塌缩（改进 2 的静态信息保留）。谱势族是二阶闭合的最一般形式，全分布匹配是其向高阶的推广。
- 谱势族**不修改核心数学结构**（$Z$ 连续性、反塌缩契约不变），是训练目标侧的 config 开关，符合 AGENTS.md 三档可伸缩规则。

> **实装状态（2026-12-03）**：谱势族已落地到 align 投影空间，作为 `escape`/`align_gauss`/`align_cov` 的**并行项**（本次起默认开启 `spectral_reg='gauss'`/`spectral_weight=0.3`：1b/300 步 A/B 对照验证健康度不降反升，故由"默认关闭的单因子对照项"转正为默认；不删除 gauss/cov——零集等价但优化动力学互补，见下）。实现：[cumulative_memory.py](file:///home/simon-ma/JEPA/model/cumulative_memory.py) `spectral_from_moments(n, C, kind)` 从 M̄ `observe` 返回的完整协方差 `C` 做 `eigvalsh`，支持 `gauss`（谱高斯 $(s{-}1)^2$）/ `bures`（$(\sqrt s{-}1)^2$）/ `logdet`（$-\log s$，SACReg 无界防低秩）三种 ρ；config 开关 `spectral_reg` / `spectral_weight`（默认 `gauss` / `0.3`；设 `none`/`0.0` 退回旧行为）；[losses.py](file:///home/simon-ma/JEPA/training/losses.py) 在 align 分支复用已 observe 的 `C_i`/`C_t`（M2 梯度局部性自动成立，不额外 observe），经 `adapt_avg` 跨模态组合后加入总损失与 `scalars`。关键性质已由 tiny 冒烟验证：cov=I 时三种 ρ 均 ≈0（零集契约）；C=0 / rank-1 时 >0（塌缩严格正，logdet 无界 ≈13.8）；谱高斯在 λ→0 处逃逸梯度 ‖∇x‖≈4.4 非零（绕开 `gauss_penalty` 的梯度消失）；量级与 gauss 可比（塌缩侧均 ≈1.0）；开启 `--spectral-reg gauss --spectral-weight 0.1` 跑 30 步无 NaN、总 loss 正常下降；设 `none`/`0.0` 时 `align_spectral=0.000`、行为逐字等价旧版（向后兼容）。已据此精简：与 escape 在 τ=1.0 逐字等价的冗余 `align_var` 已统一并入 `escape_loss`（§2.2.8.3）；`align_gauss`/`align_cov` 保留——谱势在 λ→0 处逃逸梯度非零（绕开 gauss 的梯度消失），与之互补；谱势本身保留为默认开的并行项，不替代 gauss/cov。

##### 2.2.10.6 下放到 backbone token Z：小 batch / M̄ 兼容性与逃逸加速（2026-12-03）

把谱势族从 align 投影空间下放到 **backbone token Z** 空间，落实 λ-JEPA（arXiv 2609.35288）「反塌缩正则必须作用在 backbone 而非 projector，否则 projector 高秩 ≠ backbone 高秩」的结论，并论证它在本仓库 B=2 小 batch + M̄ 累积矩系统下的适定性。这是用谱势族**替代**现行二阶 `var/gauss/cov` 的前置验证。

**1. 接口已通，零新基建。** M̄ `observe(modality, "token", x)` 已返回 `(n_tok, μ, C_tok, M3, M4)`，token 空间的 `var/cov` 已从该矩计算（[losses.py](file:///home/simon-ma/JEPA/training/losses.py)）。`spectral_from_moments(n, C, kind)` 是空间无关的，直接复用已 observe 的 `C_tok`，不额外 observe → **M2 梯度局部性**（历史侧 detach、当前 microbatch 带梯度）逐字成立（`CumulativeMemory.m1_matrix_gram` / `m2_grad_wrt_mB` 已证，与空间无关）。落地只需在 token 分支调用同一函数、加 config 开关。

**2. 小 batch 下 token 空间协方差可满秩——比 align 空间更强。** 关键量级差异：
- align 空间：`n = B_eff`（样本数），B=2 → n ≤ 2 ≪ d=768 → 经验协方差恒秩亏，零集 `{C=I}` 结构上不可达；
- token 空间：`n = B_eff × N`（摊平 token 数）。图像 B=2、N≈1024 → n≈2048 > d=768，协方差**可满秩** → 谱势的零集 `{∀i λ_i=1}`（= C=I）在 token 空间**实际上可达**，不存在 align 空间那种「目标不可达」的地板。这是把谱势下放到 backbone 的一个结构性优势：**逃逸目标在 token 空间是可实现的**。

**3. 秩亏 regime（短文本 / B=1）的适定性。** 文本去 pad 后有效 token 少、或 B=1 时 `n_tok` 可能 ≤ d，协方差秩亏，谱势仍良定义：
- `d < 2` 或 `n < 2` → 返回 0（无谱信号，与 `cov_from_moments` 旁路一致，不误导）；
- 当前实现**不再预加 $\varepsilon I$**：统一平移并不能消除简并谱，也不是稳定 backward 的充分论证；eigvalsh 在简并谱处的次梯度选择仍需数值验证。$\varepsilon$ 只用于 bures/logdet 的平方根/对数定义域 clamp，不改变 gauss 的零点；
- **谱变量**的导数不消失：谱高斯 `(λ−1)²` 在 λ=0 处导数 −2 ≠ 0（Lean `gaussSpectralρ_hasDerivAt_collapse`），且对任意 λ∈[0,1) 有 2(λ−1)<0（`gaussSpectralρ_deriv_neg_below_one`）。这只说明损失对**已经存在的谱扰动**的方向；不能由此声称对 X 或编码器参数的梯度非零（见下条第 4 点）。M̄ window 累积到 B_eff 后秩与信噪比同步改善是工程预期，非本定理推论。

**4. 逃逸加速的有限代数依据（对比 gauss；不是编码器梯度证明）。** §2.2.8.2 证明的是 gauss 作为 $\sigma$ 的一元函数在 $\sigma=0$ 处导数为 0；`gaussSpectralρ_hasDerivAt_collapse` 证明的是谱高斯作为 $\lambda$ 的一元函数在 $\lambda=0$ 处导数为 $-2$。二者都**没有**直接证明对 $X$ 或编码器参数的梯度。新增的 `covMatrix_constant_add_smul_eq_sq` / `covMatrix_constant_path_hasDerivAt_zero` 反而明确给出：若 $X$ 已精确中心化到 0，则 $C(X+tV)=t^2C(V)$，故 $dC/dt|_{t=0}=0$；`spectral_covariance_chain_has_zero_derivative_at_constant_batch` 进一步证明任意固定矩阵权重与 $C$ 的双有限和在该路径上的导数为 0。因此，**在精确常数塌缩点，不能用 $\rho'(0)\ne0$ 断言 $dL_\rho/dX\ne0$，更不能断言编码器获得非零一阶梯度**。对 $\lambda$ 的非零导数只说明：若特征值已经因扰动成为 $\lambda>0$，谱损失对该谱变量有把它推高的局部趋势。实际非零编码器梯度可能来自非精确塌缩、数值扰动、eigvalsh 的次梯度选择、其他损失项或 bures/logdet 的定义域 clamp，需单独计算；预加 `epsI` 已从 gauss 路径移除。故“谱势必然加速逃逸”目前是**经验假设**，不是已证训练结论。

**5. 契约保持（AGENTS.md 前提核验）。**
- **Z 全程连续**：ρ 连续（Lean `SpectralPotential.cont`），`eigvalsh` 连续可微，谱势是 C 的连续函数 → 不破坏 §2.6 Z 连续契约，不引入语义量化瓶颈；
- **零集口径已对齐**：当前谱项与 gauss/escape 都使用总体 $1/n$，gauss/bures 不再预加谱平移；均值版零集有 `meanGaussSpectralPenalty_zero_iff_isotropic`。但“谱损失为零 $\iff$ gauss∧cov 为零”仍要求给定可对角化谱，并注意诊断用 `cov_from_moments` 为 $1/(n-1)$；训练动力学等价未证；
- **小 batch 友善 / 增量训练**：复用 M̄（B_eff 累积），不归一化统计不依赖单步全量数据；window 每 step 重置、ema 跨 step 持久 → 增量训练友好，无「全量一次性」假设。

**6. GPU 友善 / 三档同构。** 每模态每 step 一次 `eigvalsh`（d×d，token d=768 ~ms；bf16→fp32 已在 `spectral_from_moments` 处理），batch 完全并行、无跨样本串行。tiny / small / large 共用同一实现，仅 config 切换。`token_spectral_weight` 现已默认 0.3 开启，并在 §2.2.10.7 中**替代**了 token `var/cov`（align 空间同步删 `align_gauss`/`align_cov`/`align_ema_var`，由谱势统一承担二阶）；长程 A/B 仍待规模化验证逃逸速率与下游效果。

##### 2.2.10.7 精简：谱势族统一反塌缩能力——等价项删除与架构简化（已实施，2026-12-03）

> **【状态 · 已实施（第一阶段），2026-12-03】** 谱势族（§2.2.10）已在 align 投影空间（`align_spectral`，`spectral_weight` 默认 0.3 开）与 token Z 空间（`token_spectral`，`token_spectral_weight` 默认 0.3 开）落地。Lean 已证它与现行二阶项存在零集等价 / 蕴含关系（§2.2.11.2）。本节先推导再实施：在投影空间与 token 空间删除谱势族可**等价替代**的反塌缩项，使两空间反塌缩能力统一，并评估架构精简空间。当时计划以「零集被谱势等价或蕴含 ∧ 逃逸能力不丢失」为判据；**2026-12-04 复核确认第二条件未证，第一条件也只限理想总体协方差模型，因此本节标题中的“等价删除”不能作为当前数学结论**。`escape_loss` 按用户决策保留作 onset 放大器；其“非数学必需”同样只在静态零集意义下成立，训练必要性待验证。已删项：align 空间 `align_gauss`/`align_cov`/`align_ema_var`；token 空间 `var`/`cov`/`token_rank`；对应 config 旋钮与 CLI 已移除，诊断标量（var/cov/gauss/cov 原始值）保留仅作监控。否定即停止（门禁第 5 条）仍适用。

**判据。** 一项反塌缩损失 $L_X$ 可被谱势 $L_\rho$ 等价删除，当且仅当同时满足：

1. **零集被覆盖**：$\{L_\rho=0\}\subseteq\{L_X=0\}$（谱势零集 $\{C=I\}$ ⟹ $L_X=0$），即 $L_X$ 的塌缩检出不超出谱势；若 $\{L_\rho=0\}\subsetneq\{L_X=0\}$（谱势零集严格更小），则谱势**严格更强**，删除 $L_X$ 不削弱检出；
2. **逃逸能力不丢失（当前未证明）**：需比较 $dL_X/dX$ 与 $dL_\rho/dX$，而不能只比较 $\partial L/\partial\lambda$ 或 $\partial L/\partial\sigma$。谱高斯有 $\partial\rho/\partial\lambda|_{\lambda=0}=-2$，gauss 作为 $\sigma$ 的函数在 0 处导数为 0，var/escape 的标量 hinge 在 0 处右导数非零；但这些一元导数不足以推出编码器梯度。精确常数批上 $dC/dt=0$ 的 Lean 结果已说明该推理存在关键断点，故本条件只能标为待验证。
3. **工程特性不算独立数学能力**：被删项若有「健康点惰性」（$\sigma\ge\tau$ 时恒 0）或 onset 门控放大，这些是加权调度手段，可由谱势权重 / 同一 onset 门控（`adapt_gate` $\lambda_m$）替代，不构成保留它的数学理由——但替代效果需经验验证（见 escape 的条件裁决）。

> **2026-12-04 修正：上述判据 2 尚未满足。** 现有 Lean 只证明 $\rho$ 对 $\lambda$ 的导数，并且新引理表明精确常数批上 $dC/dt=0$；因此“谱势的非零逃逸梯度已覆盖被删 var/escape 的 $dL/dX$”不能作为定理。当前谱实现已改回 $C/n$ 且不再预加 $\varepsilon I$，所以零集口径已对齐；但下面的“等价删除”仍只能理解为**理想总体协方差零集模型下的静态可替代性**，不是当前训练动力学等价或删除后收敛性的证明。已实施的删除保持现状（本轮不改代码），但其“数学上已证明无损失”的表述应撤回，需由后续梯度分析和长程 A/B 重新裁决。

**等价项清单（投影 align 空间）。** 实施前默认开：`align_gauss`(0.3) + `align_cov`(0.3) + `align_spectral`(0.3) + `escape_loss`(0.5) + `align_higher`(0.1) + `align_unif`(0.1)；默认关：`align_ema_var`(0.0)。**已实施删除** `align_gauss`/`align_cov`/`align_ema_var`；当前默认保留 `align_spectral`(0.3) + `escape_loss`(0.5) + `align_higher`(0.1) + `align_unif`(0.1)。

| 项 | 零集关系（Lean 依据） | 逃逸梯度 | 裁决 |
|---|---|---|---|
| `align_gauss` $=\tfrac1d\sum_j(\sigma_j^2-1)^2$ | 理想总体协方差模型下 $\{L_\rho=0\}=\{L_{\text{gauss}}=0\}\cap\{L_{\text{cov}}=0\}$；单独 gauss 的零集大于谱势，故不能称二者单独等价 | 作为 $\sigma$ 的函数在 0 处导数为 0；这不等于完整 $dL/dX$ 已分析 | **已删（工程现状）；仅静态联合零集关系有 Lean 依据，训练安全性未证** |
| `align_cov` $=\tfrac1d\sum_{i\ne j}C_{ij}^2$ | 与 gauss 的联合零集 = 理想谱势零集；单独 cov 的零集更大 | 二次型在原点的一阶项为 0；精确常数批 $dC/dt=0$ | **已删（工程现状）；同上** |
| `align_ema_var`（gauss 作用于 EMA 尺度矩） | 其 EMA 统计与当前 batch 协方差不是同一对象，不能直接由 `spectralPenalty_zero_iff_gauss_cov_zero` 覆盖 | 同 gauss；且 3B 实测死路（§2.2.8 项目 9） | **已删（工程现状）：实测死路；“被当前 batch 谱势零集蕴含”不是已证关系** |
| `escape_loss` $=\tfrac1d\sum_j\mathrm{relu}(\tau-\sigma_j)$ | 当前谱/escape 均用总体 $1/n$；在理想可对角化模型下 $\{L_\rho=0\}=\{C=I\}\subsetneq\{\forall j\,\sigma_j\ge\tau\}=\{L_{\text{esc}}=0\}$（$\tau\le1$）；反向不成立（$\sigma=2$） | 仅 $\sigma$ 的标量右导数 $-1$；$\rho$ 对 $\lambda$ 导数 $-2$；均不足以证明 $dL/dX$ 或训练逃逸相当 | **保留（工程现状）；删除的充分性待梯度分析与 A/B** |
| `align_higher` 边际四阶矩残差 | 谱势**不能**替代（M6 witness，`spectral_family_cannot_substitute_higher_moment`）→ 正交 | — | **留**：补盲区 1 |
| `align_unif` / `readout_unif` Gram 均匀性 | 谱势**不能**替代（Gram 元素函数，非谱函数，轴 A3）→ 正交 | — | **留**：补盲区 4 |

`escape_loss` 的条件裁决（本节唯一经验条件）。它的静态零集能力在理想总体协方差模型下被谱势严格蕴含；训练逃逸能力则尚未被覆盖证明：
- **塌缩检出（静态、理想口径）**：零集被谱势严格蕴含（谱势零集更小，检出更多退化）；
- **谱变量方向**：$\rho'(\lambda)=2(\lambda-1)$ 在 $\lambda<1$ 时为负，故对已存在的正谱扰动有向 1 的方向；但这不是 $dL/dX$ 非零或与 escape 训练梯度相当的证明，“逃逸能力已覆盖”仍待验证。

它的两个工程特性不构成独立数学能力：
- **健康点惰性**（P_esc.2，$\sigma\ge\tau$ 时 $L_{\text{esc}}\equiv0$）：谱势是光滑抛物 $(\lambda-1)^2$，在 $\lambda=1$ 处梯度也为 $0$，健康区梯度天然小；且谱势额外提供 $\lambda>1$ 的回收力（esc 放任 $\sigma>1$）→ 在「目标 = 各向同性 $C=I$」下谱势行为**更正确**，esc 的惰性不是优点；
- **onset 门控放大**（P_esc.3，$\lambda(t)$ 塌缩 onset 放大）：这是加权调度，可等价地对谱势做 onset 门控——谱势已在 `adapt_avg` 集合（[losses.py](file:///home/simon-ma/JEPA/training/losses.py#L658)），同一 `adapt_gate` $\lambda_m$ 可直接乘到谱势上；但“放大在精确塌缩点仍有效”同样不能由 $\rho'(0)\ne0$ 推出（见上），只有非精确塌缩或已存在谱扰动时才可作此预期。

因此**若谱势单独提供的逃逸力足以逃出 align 主导的塌缩盆地**（1560× 陷阱，§2.2.8.3），`escape_loss` 可删；否则保留为 onset 放大器。**必须由长程 A/B（含规模化）确认**：`align_gauss`/`align_cov`/`escape_loss` 全删、仅留 `align_spectral` 时，`align_std` 能否突破 0.1 且不复发塌缩。当前 tiny 冒烟只验证了 `token_spectral` **叠加**无副作用，未验证**替代** sufficiency。因此第一阶段删除只是已经发生的工程决策，不能称为“无经验条件且数学安全”；escape 当前暂留，后续删除仍需梯度分析与长程 A/B。

> **对 §2.2.8 冗余性结论的更新。** §2.2.8「不可过度简化」断言 `align_cov` 与 `align_gauss`「必须保留」——那是在谱势族引入之前。`spectralPenalty_zero_iff_gauss_cov_zero` 证明 gauss∧cov 的联合零集**恰好等于**谱势零集 $\{C=I\}$，且谱势对 $\lambda$ 的导数在 0 处非零（gauss 作为 $\sigma$ 的函数在 0 处导数为 0），但这不等于 $dL/dX$ 或编码器梯度更强。故该断言只在**静态零集与理想总体协方差模型**意义上被本节取代：gauss 与 cov 的零集可由谱势统一承担；“可安全删除且逃逸能力不损失”仍需真实梯度分析和训练 A/B，不能由该零集定理单独保证。§2.2.8 关于深度塌缩恢复需非 gauss 逃逸项的 caveat，也不能因 $\rho'(0)\ne0$ 而自动视为已解决。注意这**不**推翻 §2.2.8 其余结论（readout_unif、attn_pool 等与谱势正交的修复仍有效）。

**等价项清单（token Z 空间）。** 实施前默认开：`var`(0.1) + `cov`(0.1) + `score_anchor`(0.1，已作用于 `img_tokens`/`txt_tokens`)；默认关：`token_spectral`(0.0) + `token_rank`(0.0)。**已实施删除** `var`/`cov`/`token_rank`，开启 `token_spectral`（默认 0.3）；当前默认保留 `token_spectral`(0.3) + `score_anchor`(0.1) 补盲区 2。

| 项 | 零集关系（Lean 依据） | 逃逸梯度 | 裁决 |
|---|---|---|---|
| `var` $=\tfrac1d\sum_j\mathrm{relu}(1-\sigma_j)$（单边 hinge） | 总体 $1/n$ 口径已一致；理想可对角化模型下 $\{L_\rho=0\}=\{C=I\}\subsetneq\{\forall j\,\sigma_j\ge1\}=\{L_{\text{var}}=0\}$（反向 witness $\sigma=2$）→ 静态零集更强 | 仅 $\sigma$ 的标量右导数 $-1$；$\rho$ 对 $\lambda$ 导数 $-2$；均非 $dL/dX$ 证明 | **已删（工程现状）；“等价且逃逸不损失”未证** |
| `cov` $=\tfrac1d\sum_{i\ne j}C_{ij}^2$ | 理想总体协方差模型下被谱势蕴含；$n-1$ 与 $n$ 的正缩放不改变非对角零集，因此诊断 cov 的非对角零点不受该差异影响 | 二次型在原点的导数为 0；精确常数批 $dC/dt=0$ | **已删（工程现状）；静态零集结论不可外推为动力学等价** |
| `token_rank`（逐样本居中 Gram 的 IPR） | **不能由 $d\times d$ 协方差 $C=I$ 推出**：token_rank 作用于每个样本的 $B\times B$（或 token 数）Gram，目标是均匀谱 $1/B$ 或最小 IPR，不是 $C$ 的零集；且 $B=2$ 时居中两点恒秩 1、IPR≡1（`batchCentered_two_antisymm` / `centered_two_gram_ipr_one`）。故“零集被谱势覆盖”的删除理由不成立 | — | **撤回该数学理由**：工程上已删除不等于零集等价；若恢复需 $B_{\mathrm{eff}}\ge3$ 并单独论证 |
| `score_anchor` $\|z+s_\psi(z)\|^2$ | 全分布匹配，收敛时蕴含全部二阶（`score_anchor_target_subsumes_second_order`），但检测谱势检测不到的跨维联合高阶（盲区 2，§2.2.11.4）→ 正交 | 塌缩处非零（`collapse_score_anchor_pos_of_ne_zero`） | **留**：补盲区 2，已默认开 |

token 空间删除 `var/cov` 的**契约变化（必须显式标注，不是单纯删除）**：
- `var` 是**单边** hinge（$\sigma\ge1$ 即零损失，放任 $\sigma>1$）；谱势是**双边**（$\sigma\ne1$ 都惩罚，目标恰好 $\sigma=1$）。这是从弱目标到正确目标的升级，与 align 空间 gauss（已双边）一致——token 用单边 var 是历史不一致，统一为双边是修正，不是削弱；
- **逃逸不丢失尚未证明**：$-1$ 与 $-2$ 是不同标量变量（$\sigma$ 与 $\lambda$）的导数，不能直接比较，更不能推出对 X 的梯度覆盖；此处只能保留“静态零集更强”的结论；
- 因此 token 空间统一为：`token_spectral`（开启，替代 var/cov）+ `score_anchor` +（若落地 A1）`token_higher` +（若落地 A3）`token_unif`。

**两空间统一后的反塌缩能力表。** 删除等价项后，两个空间的**统计核心**统一为「谱势（二阶）+ 边际高阶矩（盲区 1）+ 全分布 score 锚（盲区 2）+ Gram 均匀性（盲区 4）」——恰好是 §2.2.11.1 分类表中轴 A1（谱势）与轴 A3（全分布/高阶）的正交并，无重叠。

| 能力 | 覆盖盲区 | align 空间 | token 空间 | 与谱势关系 |
|---|---|---|---|---|
| 谱势 $L_\rho$（$C$ 谱 → $\{C=I\}$） | 二阶（常数 / 低秩 / 各向异性） | ✅ `align_spectral` | ✅ `token_spectral` | 基准 |
| 边际高阶矩（峰度残差） | 盲区 1（$C=I$ 但边际 4 阶退化） | ✅ `align_higher` | ⚠️ 缺（A1 待落地） | 正交（不可替代） |
| 全分布 score 锚（→ $\mathcal N(0,I)$） | 盲区 2（跨维联合高阶 / copula） | ⚠️ 无（经 Z→token 间接） | ✅ `score_anchor` | 正交（不可替代） |
| Gram 均匀性 | 盲区 4（样本间几何 / 模态） | ✅ `align_unif` / `readout_unif` | ⚠️ 缺（A3 待落地） | 正交（不可替代） |
| ~~gauss~~ / ~~cov~~ / ~~var~~ | （二阶；理想总体协方差下静态零集可统一） | 已删 gauss / cov | 已删 var / cov | **工程已删；当前实现等价性与动力学安全性未完整证明** |
| `escape_loss` | （二阶方差 hinge；理想口径静态零集被谱势蕴含） | ✅ **保留**（onset 放大器） | — | 静态蕴含；训练上是否非必需待梯度分析与 A/B |
| 算子谱夹层 $L_{\text{spec}}$ | 算子骨架塌缩（轴 A2 区间目标） | — | ✅ `ssm_spec`（SSM 层内） | 正交（不同对象） |
| 冻结锚点 / Gram / readout 配对 | 静态 / 语义塌缩（轴 A4） | ✅ `cls_readout` / `gram_anchor` / `pair_readout` | — | 正交（不同对象） |

> 注意「统一」不等于「两空间每项都相同」：align 空间有 readout 专属项（`readout_unif`/`pair_readout_align`/`cls_readout`/`gram_anchor`），token 空间有 `score_anchor` 与 `ssm_spec`——这些是空间职责差异，不是冗余。统一的是**统计谱核心**：两空间都用谱势承担二阶，用正交项补盲区。

**架构精简空间（推导，未实施）。** 删除等价项后可连带简化：

1. **损失计算路径合并**。`forward_losses` 中 align 分支的 `gauss_from_moments`/`cov_from_moments` 调用收敛为单次 `spectral_from_moments`（$C$ 已 observe）；token 分支的 `var_from_moments`/`cov_from_moments` 同理。可抽出统一 `space_anti_collapse(modality, space, C, M4)` 计算 `{spectral, higher, [unif]}`，消除数处重复矩→损失 plumbing。`var_from_moments` 仍需保留（escape 若暂留则用），但其消费方减少。
2. **M̄ 矩消费简化**。二阶矩 $C$ 只被 `spectral_from_moments` 消费（gauss/cov/var 不再消费 $C$ 的对角 / 非对角）；边际 $M4$ 只被 `higher_order_from_moments` 消费。`observe` 仍返回五元组（存储不变，因 spectral 需 $C$、higher 需 $M4$），但消费路径从「5 个函数各取所需」收敛为「2 个函数」，降低维护面。
3. **Config 旋钮收缩**。删除 `var_weight`/`cov_weight`/`align_cov_weight`/`align_gauss_weight`/`align_ema_weight`/`token_rank_weight`（+ 条件删 `escape_loss_weight`/`escape_loss_tau`），保留 `spectral_reg`/`spectral_weight`/`token_spectral_weight`/`higher_order_weight`/`uniformity_weight`/`score_anchor_weight`。反塌缩旋钮从约 12 个降到约 6 个，且全部对应正交能力，消除重叠调参（不再需要同时调 gauss 与 spectral 的平衡）。
4. **梯度量级重标定（实施前必做，非数学障碍）**。删除项的损失贡献须由谱势权重补偿，避免反塌缩总梯度骤降被对齐项主导（1560× 陷阱的镜像风险）。以冒烟 step1 实测量级为基准：
   - **align**：删 `align_gauss`（$0.3\times0.976=0.293$）+ `align_cov`（$0.3\times0.010=0.003$），保留 `align_spectral`（$0.3\times0.979=0.294$）→ **量级几乎逐字相等**（spectral 恰好替代 gauss，cov 贡献可忽略），`spectral_weight` 无需大幅调整；
   - **token**：删 `var`（$0.1\times0.546=0.055$）+ `cov`（$0.1\times4.466=0.447$）$=0.501$；`token_spectral`@0.3 $=0.3\times1.139=0.342$ → 少约 32%。为保持反塌缩总强度，`token_spectral_weight` 应标定到约 0.44（$0.44\times1.139\approx0.501$）；或接受略低强度；“谱势单位权重逃逸效率更高”目前只是待验证假设，不能作为无需补偿的数学依据——这是 A/B 标定项。
5. **`escape_loss` 条件删除后的 onset 去向**。若 escape 删除，`adapt_gate` 的 $\lambda_m$ onset 放大可作用于 `spectral`。但“谱势放大在精确塌缩点仍有效”并未证明：$\rho'(0)\ne0$ 只是谱变量导数，精确常数批上 $dC/dt=0$。因此这只是一个调度选项，不能作为删除 escape 的数学理由（escape 当前保留，此项未触发）。

**实施记录（2026-12-03，第一阶段）。** 已落地：
- **config 旋钮**：删除 `var_weight`/`cov_weight`/`align_cov_weight`/`align_gauss_weight`/`align_ema_weight`/`align_ema_alpha`/`token_rank_weight`（[config.py](file:///home/simon-ma/JEPA/model/config.py)）；`token_spectral_weight` 默认 0.0→0.3（与 `spectral_weight` 统一）；`escape_loss_weight` 保留默认 0.5。
- **损失组装**（[losses.py](file:///home/simon-ma/JEPA/training/losses.py)）：`total` 移除被删 6 项（var/cov/align_cov/align_gauss/align_ema_var/token_rank），保留 `align_spectral`/`token_spectral`/`escape_loss`/`align_higher`/`ssm_spec` 及正交项；原始矩→标量的诊断计算保留（不计入 loss，仅 TB 监控与 dev 探针）。
- **CLI / 启动脚本**（[train.py](file:///home/simon-ma/JEPA/training/train.py)、[train_on_AutoDL.py](file:///home/simon-ma/JEPA/scripts/train_on_AutoDL.py)）：移除对应 argparse 与传参；AutoDL 默认 argv 去掉硬编码 `--align-gauss-weight 0.3`（由谱势默认 gauss/0.3 顶替）。
- **静态零集解释（2026-12-04 修正）**：在理想总体协方差 $1/n$、无谱平移且谱可对角化的模型中，谱势零集 $\{C=I\}$ 蕴含被删 var/cov 的零集；当前谱实现已按此口径修正，但这仍不能推出训练检出能力“不降反升”。删去一项后其余项的联合零集可能变小，但整体训练动力学与梯度覆盖不因此自动等价。
- **量级重标定**：选 `token_spectral_weight=0.3`（统一原则默认）而非 step-1 满补偿的 ~0.44；tiny 冒烟（替代）确认 0.3 下 loss 下降、无 NaN、`token_spectral` 收敛，~0.44 留作规模化 A/B 的可选上调。
- **未触发**：escape 条件删除（门禁第 3 条，用户决策保留）、`token_higher`/`token_unif` 落地（A1/A3 正交补盲，留后续）。

**不可精简（防误删）。** 以下与谱势正交或作用对象不同，**不得**因「统一」删除：
- `align_higher` /（待落地）`token_higher`：盲区 1，Lean 已证谱势不可替代；
- `score_anchor`（token）：盲区 2，全分布；
- `align_unif`/`readout_unif` /（待落地）`token_unif`：盲区 4；
- `ssm_spec`（算子谱夹层，轴 A2 区间目标 $(\delta,1-\gamma)$）：与点目标 $\{1\}$ 谱势正交（`interval_zero_not_point_zero`/`point_zero_not_interval_zero`），作用对象是算子骨架 $\tilde A_h$ 不是表征协方差；
- `cls_readout`/`gram_anchor`/`pair_readout_align`（轴 A4 冻结锚点）：不同对象；
- `jepa`/`recon`/`cross_pred`（主任务，非反塌缩正则）。

**下放到 backbone 的过滤（回应用户约束）。** 在「补谱势盲区」的下放候选中，**等价于谱势的不下放**：
- ❌ **token gauss / token cov / token var**：均被 `token_spectral` 等价覆盖（零集），且本就在 token 空间——应删除而非新增；
- ❌ **token logdet 作为独立新机制**：logdet 只是 `spectral_reg` 的一个 $\rho$ 选项（$-\log s$），已包含在 `token_spectral` 内，零新代码，无需另设；
- ❌ **token 方差 hinge / escape 下放**：被谱势严格蕴含，下放 = 引入冗余；
- ✅ **token 边际高阶矩（A1）**：正交（盲区 1），且 token observe 已返回 `M4` 被丢弃（[losses.py](file:///home/simon-ma/JEPA/training/losses.py#L596-L604)），零基建可立即开；
- ✅ **token uniformity（A3）**：正交（盲区 4），低成本；
- ⚠️ **token 核谱势 / 核 MMD（B1）**：正交（盲区 2 的更强版），但需先推导小 batch 行为——§2.2.13.5 的「M̄ 不能恢复核统计」结论针对 align 空间 $n=B\ll d$；token 空间 $n=B\times N$ 大，当前 batch 核 Gram 可能无需 M̄ 累积，是开放问题，须先走 math 推导 + Lean 门禁。

**门禁与实施顺序（推导，按 AGENTS.md 规则 3）。**
1. **经验前提确认**：由当前冒烟 + 长程 A/B 确认 `token_spectral` **替代** token `var/cov`（`var_weight=cov_weight=0`，`token_spectral_weight>0`）不破坏收敛、逃逸达标——这是删除 token var/cov 的前提；
2. **第一阶段删除（当时的历史决策）**：align 空间删 `align_gauss`/`align_cov` 是基于理想联合零集等价及“标量导数较弱”的判断；现在应明确：这不是当前实现零集或训练动力学安全的完整证明。token `var/cov` 同样只在步骤 1 的经验前提下执行；后续若继续删减，应补实际口径与 X 梯度验证；
3. **第二阶段删除（条件）**：仅当步骤 1/2 显示谱势单独逃逸足够（`align_std` 突破 0.1 不复发）才删 `escape_loss`；否则保留为 onset 放大器；
4. **删除前对齐**：每步删除更新本节并记录「删除后联合零集不变」——M5 有限族的单调子集性质（删去一项，其余项联合零集不变或更小，`a4_family_zero_iff` / `m5_family_zero_iff` 的推论，数学上平凡无需新证明，但须在 math.md 留痕，确保与代码不脱节）；
5. **否定即停止**：若任一步 A/B 显示塌缩复发或下游退化，回退该删除项，不强行精简。

**诚实边界（2026-12-04 再次收紧）。** 本节只在理想总体协方差模型中推导了静态零集关系；“逃逸能力等价”未证。当前谱实现的 $C/n$ 口径已与该模型对齐，但训练安全性仍需单独验证。零集覆盖本身不是训练安全的充分判据，更不是全部训练动力学。删除后是否引入新优化困难（如谱势在非塌缩鞍点的梯度方向与对齐冲突、双边约束是否过强抑制有用的 $\sigma>1$ 方向）属经验问题，必须 A/B 验证。§2.2.8 的历史教训（多次看似安全的删减导致规模化塌缩复发，项目 8/9/10 死路）要求：**精简必须分步、每步有真机验证，不得一次性全删**。本节已实施第一阶段的工程删除（gauss/cov/var/ema_var/token_rank），但“无经验条件、数学上等价安全”的说法现已撤回；`escape_loss` 按用户决策保留；escape 条件删除（门禁第 3 条）与 A1/A3 正交补盲待长程 A/B 与规模化验证，仍分步执行、否定即停止（门禁第 5 条）。

#### 2.2.11 反塌缩机制的分类、可替代性边界与更一般机制：广义谱势族（GSP）

**（Lean 形式化：`AntiCollapse/Spectral/GeneralizedSpectralAntiCollapse.lean`，全部无 sorry / 无新增公理；与 §1.0 对照表一致。）**

本节回答三个问题：(1) math.md 中所有反塌缩机制如何分类；(2) §2.2.10 的谱势族能替代哪些、不能替代哪些（给出 Lean 可检验的蕴含 / 反例）；(3) 找到一个**更一般**的反塌缩机制，使谱势族与谱势族**无法替代**的算子谱夹层都成为它的特例，且保持 GPU 友好。

##### 2.2.11.1 分类：沿四条正交轴

所有反塌缩机制（汇总 §2.2.4 / §2.2.8 / §2.2.9 / §3.7.3 / §3.11–§3.14）可沿四条正交轴分类：

| 轴 | 类别 | 代表机制（math.md 出处） |
|---|---|---|
| **A. 作用对象** | A1 表征协方差谱 $\lambda(C)$ | var / gauss / cov（§2.2.4）；Bures / log-det（§2.2.9）；谱势族（§2.2.10） |
| | A2 算子骨架谱 $\lambda(\tilde A_h)$ | 谱夹层 $L_{\text{spec}}$（§3.7.3）；慢特征保护谱正则（§3.13.2） |
| | A3 全分布 / 高阶矩 | MMD / SIGReg / 切片 Wasserstein VISReg（§2.2.9 改进 1）；均匀性（§2.2.9 Wang–Isola）；score 匹配 EBReg（§2.2.9） |
| | A4 锚点对比（冻结参考） | CLS 读出头锚定 / dense Gram 锚定（§2.2.8）；不动点读出头锚定（§3.7.3） |
| | A5 动力学轨迹 | 轨迹非平凡性 / first-step displacement（§3.7.3）；ponder 正则（§2.2.9） |
| | A6 结构 / 数据 / 训练 | EMA + stop-grad（§2.2.4）；交叉掩码 / PAC 课程（§3.4）；centering（§2.2.9）；$\rho$ 反饥饿（§2.2.8） |
| **B. 统计阶数** | 一阶（均值） | centering；SACReg 均值项 $\|\mu\|^2$（§2.2.9） |
| | 二阶（协方差 / 谱） | var / gauss / cov / Bures / log-det / 谱势族 / 谱夹层 |
| | 全阶 / 分布形状 | MMD / SWD / 均匀性 / score 匹配 |
| | 非统计 | 锚点 / 动力学 / 结构 |
| **C. 健康目标集 $S$** | 点 $\{1\}$（各向同性） | 谱势族点目标；gauss+cov 合取 |
| | 区间 $(\delta,1-\gamma)$ | 算子谱夹层 |
| | 分布 $\mathcal N(0,I)$ | MMD / score 匹配 |
| | 冻结参考 $R$ | 锚点对比 |
| | 均匀分配 | centering / KoLeo |
| **D. 所防塌缩类型** | 常数 / 维度塌缩 | var / gauss / centering |
| | 低秩 / 冗余塌缩 | cov / Bures / log-det / 谱势族 |
| | 模态塌缩 | 均匀性 / 交叉掩码 / centering |
| | 算子塌缩（$\to0$ 或 $\to I$） | 谱夹层 / $h$ 信息量 / 轨迹非平凡性 |
| | 静态 / 语义塌缩 | 锚点 / 读出头 / MMD |

##### 2.2.11.2 谱势族 $L_\rho=\sum_i\rho(\lambda_i(C))$ 的可替代性边界

**「可替代」的精确含义**：在同一对象（居中 batch 协方差 $C$）上，机制 $A$ 与谱势族（取某个 $\rho$）具有**相同的零损失集**（等价），或谱势族的零集**蕴含** $A$ 的零集（更强）。

**✅ 可以替代（零集等价或被蕴含，已在 `AntiCollapse/Spectral/SpectralAntiCollapse.lean` 证明）：**

| 机制 | 替代关系 | Lean 依据 |
|---|---|---|
| 方差 $L_{\text{var}}$ | 谱势 $=0 \Rightarrow L_{\text{var}}=0$ | `spectralPenalty_zero_implies_all_second_order_zero` |
| 高斯 $L_{\text{gauss}}$ ∧ 协方差 $L_{\text{cov}}$ | 谱势 $=0 \iff L_{\text{gauss}}=0\land L_{\text{cov}}=0$（零集相等） | `spectralPenalty_zero_iff_gauss_cov_zero` |
| Bures $d_B(C,I)^2$ | 取 $\rho=(\sqrt s-1)^2$ 即还原，零集 $\{C=I\}$ 相同 | `bures_eq_spectralPenalty` |
| log-det $-\log\det C$ | **不是零集等价**：全 $1$ 是零点，但 $\det C=1$ 的其它谱也为零（反例 $(2,\tfrac12)$）；其价值是低秩处无界惩罚，而非唯一零点。若另加 $\operatorname{tr}C=d$，才可在正谱上讨论全 $1$ 零点 | `logdet_zero_at_isotropic` / `logdet_zero_not_imply_all_one` |

即：在上述理想总体协方差口径下，谱高斯可用**单一损失**统一并严格加强「对角 gauss + 非对角 cov」的二阶分工；Bures 可精确还原，log-det 只能作为“全 1 为零点、低秩无界”的同族正则，不能声称零集相同。

**❌ 不能替代（有限 batch 反例在 Lean 中构造）：**

| 机制 | 不能替代的原因 | Lean 反例 / 依据 |
|---|---|---|
| **全分布 / 高阶矩匹配**（MMD / 均匀性形状 / score 高阶） | 谱势只约束二阶（$C=I$），不约束高阶矩；存在 $C=I$ 但边际 4 阶矩 $\neq 3$ 的 batch | `spectral_family_cannot_substitute_higher_moment`：witness $d=2,n=4$ 的 $(\pm\sqrt2,0),(0,\pm\sqrt2)$，$C=I$（`witness_isotropic`）但 4 阶矩残差 $>0$（`witness_kurtosis_pos`） |
| **算子谱夹层** $L_{\text{spec}}$（§3.7.3） | 作用对象是算子骨架 $\tilde A_h$ 的谱（不是 $C$），目标集是区间 $(\delta,1-\gamma)$（不是点 $\{1\}$）；两者零集互不蕴含 | `interval_zero_not_point_zero` / `point_zero_not_interval_zero`（取 $\delta=0.05,\gamma=0.10$） |
| **锚点对比**（cls-readout / Gram-anchor） | 与冻结参考 $R$ 比较，不是单个矩阵的谱到固定目标集的偏离 | 不同对象（轴 A4），见 §2.2.8 |
| **结构 / 动力学**（EMA、交叉掩码、轨迹非平凡性） | 不是对某矩阵谱的损失 | 不同轴（A5/A6） |

> **关键结论**：谱势族是「**对象 = 表征协方差谱、目标 = 点 $\{1\}$**」这一格内的最一般形式；超出这一格（换对象、换目标集、换阶数）的机制，它无法替代。

##### 2.2.11.3 更一般的机制：广义谱势族（Generalized Spectral Potential, GSP）

为了把谱势族与它**无法替代**的算子谱夹层统一进来，把谱势族沿两个正交方向同时推广：

- **(O) 对象轴**：从协方差 $C$ 的谱 → 任意对称 PSD「健康矩阵」$M(X)$ 的谱（协方差 $C$ / 算子骨架 $\tilde A_h$ / 时延协方差 $C(\tau)$ / 慢特征协方差 ……）。
- **(S) 目标轴**：从点目标 $\{1\}$ → 任意健康集 $S\subseteq\mathbb R$（点 $\{1\}$ / 区间 $[\delta,1-\gamma]$ / 下界 $[\delta,\infty)$ ……）。

**定义**（`GeneralizedSpectralAntiCollapse.GeneralizedSpectralPotential`）：一个广义谱势是 $(\varphi,\mathrm{healthy})$，满足
$$ \varphi:\mathbb R\to\mathbb R,\qquad \mathrm{healthy}:\mathbb R\to\mathrm{Prop}, $$
$$ \text{(φ1)}\ 0\le\varphi(s),\qquad \text{(φ2)}\ \varphi(s)=0\iff \mathrm{healthy}(s),\qquad \text{(φ3)}\ \varphi\ \text{连续}, $$
$$ \text{(φ4)}\ \neg\,\mathrm{healthy}(0),\qquad \text{(φ5)}\ 0<\varphi(0). $$
广义损失 $L_\varphi(M)=\sum_i \varphi(\lambda_i(M))$。

**一般定理**（纯 $\mathbb R$ 有限和代数，无需谱定理 / 测度论，故可在本仓库 Lean 中证明）：

- `gen_nonneg`：$L_\varphi\ge 0$。
- `gen_zero_iff_all_healthy`：$L_\varphi=0\iff \forall i,\ \mathrm{healthy}(\lambda_i)$ —— 零损失 $\iff$ 谱全部落入健康集 $S$，构造上排除塌缩。
- `gen_collapse_lower_bound` / `gen_collapse_strict_pos`：$\exists i,\lambda_i=0\Rightarrow L_\varphi\ge\varphi(0)>0$ —— 塌缩值 $0\notin S \Rightarrow$ 塌缩不可能是零损失点。
- `gen_full_collapse`：$\forall i,\lambda_i=0\Rightarrow L_\varphi=d\cdot\varphi(0)>0$。

**特例（即「其他机制是 GSP 的特例」）：**

| 实例 | healthy 集 $S$ | $\varphi(s)$ | 还原的机制 |
|---|---|---|---|
| 点目标 `pointTarget` | $\{1\}$ | $\rho(s)$（任意谱势） | **谱势族**（§2.2.10）—— `pointTarget_eq_spectral` 证明 $L_\varphi=L_\rho$ |
| 区间目标 `intervalPotential`（需 $0<\delta<1-\gamma$） | $[\delta,1-\gamma]$ | $\mathrm{relu}(\delta-s)^2+\mathrm{relu}(s-(1-\gamma))^2$ | **算子谱夹层** $L_{\text{spec}}$（§3.7.3）的两侧推广（下界封死 $\tilde A_h\to0$） |

**GSP 是真推广（不能塌缩回谱势族）**：点目标与区间目标的零集互不蕴含（`interval_zero_not_point_zero` / `point_zero_not_interval_zero`，取 `sandwich0510` 即 $\delta=0.05,\gamma=0.10$，健康区间 $(0.05,0.90)$）：

- $\lambda=0.475\in(0.05,0.90)$：区间损失 $=0$，但点目标（谱高斯）损失 $=(0.475-1)^2\neq0$；
- $\lambda=1\notin(0.05,0.90)$：点目标损失 $=0$，但区间损失 $=\mathrm{relu}(1-0.90)^2=0.01\neq0$。

因此 GSP 不能塌缩回点目标谱势族，而算子夹层（谱势族无法替代的机制）被它包含 —— 这正是「更一般机制」的含义：GSP 同时统一了**可替代的**（谱势族）和**不可替代的**（算子夹层）二阶谱机制。

##### 2.2.11.4 GSP 的边界（诚实声明）

GSP 仍只覆盖「**单个对称矩阵的谱 → 固定目标集**」这一轴。以下机制在 GSP 之外，需要各自的数学框架：

- **全分布 / 高阶矩匹配**（A3）：GSP 取协方差谱 + 点目标时退化为二阶约束；`spectral_family_cannot_substitute_higher_moment` 的 witness 同样证明 **任何单矩阵谱机制** 无法排除「$C=I$ 但高阶矩退化」。其向 A3 的推广是**核谱**：用非线性核 $k$ 的 Gram 矩阵 $K_k$ 的谱替换线性核（$k=\langle\cdot,\cdot\rangle$，即协方差），高斯核谱即携带全分布信息。这是 GSP 向 A3 的下一步——其可机器检验核心（二阶统计完全相同的两 batch 被 Gaussian 核 MMD 区分）已在 `AntiCollapse/Kernel/KernelFullDistribution.lean` 中证明，见 **§2.2.12**；Gaussian 核的特征性 / 均值嵌入单射依赖 Bochner 定理 + Fourier 唯一性，仍以 prose 记录（见 §2.2.12.4 的诚实边界）。
- **锚点对比**（A4）：比较学生矩阵与冻结参考 $R$，不是单矩阵谱到固定目标集的偏离。
- **结构 / 动力学 / 数据**（A5/A6）：不是损失项，无法纳入谱框架。

##### 2.2.11.5 GPU 友善性

GSP 与谱势族 / `CovarianceReg` 落地口径完全一致：只需对一个 $d\times d$ 对称矩阵求特征值（每 batch 一次 `eigvalsh` 或 Newton–Schulz 纯 matmul 迭代，$O(d^3)$，$d=768$ ~ms），batch 完全并行、无跨样本串行依赖；连续 $\varphi$ 保持 §2.6 的 $Z$ 连续性契约（不引入量化瓶颈）。切换实例（点目标 / 区间目标 / 不同对象矩阵 $M$）只是 config，三档（tiny / small / large）共用同一实现，符合 AGENTS.md 可伸缩规则。

#### 2.2.12 从二阶谱到全分布：核技巧、核均值嵌入与 MMD

**（Lean 形式化：`AntiCollapse/Kernel/KernelFullDistribution.lean`，全部无 sorry / 无新增公理；与 §1.0 对照表一致。）**

本节直接回答问题：**为什么常见协方差只到二阶？可以从它推导到全分布吗？** —— **可以**。方案是把协方差背后的**线性特征图**换成**非线性特征核**（核技巧），并用 **MMD** 作为可计算证人；推导全程 GPU 友善（纯张量运算，不引入量化瓶颈，不破坏 $Z$ 连续性）。

##### 2.2.12.1 为什么协方差只到二阶：它是线性特征图的 Gram

batch 协方差

$$C=\frac1n\sum_{i=1}^n (x_i-\bar x)(x_i-\bar x)^T.$$

把中心化后的样本排成 $X_c=[x_1-\bar x,\dots,x_n-\bar x]\in\mathbb R^{d\times n}$，则 $C=\frac1n X_cX_c^T$。而 $n\times n$ 的**线性 Gram 矩阵** $G_{\mathrm{lin}}=X_c^TX_c$ 的元素正是 $G_{ij}=(x_i-\bar x)\cdot(x_j-\bar x)$——即线性特征图 $\phi(x)=x$ 的 Gram。

由 Sylvester 行列式恒等式（$\chi_{AB}(s)=s^{m-n}\chi_{BA}(s)$，`Matrix.charpoly_mul_comm'`），$X_cX_c^T$ 与 $X_c^TX_c$ 有**相同的非零特征值**。因此：

> **线性核 Gram 的谱 = 协方差的谱。**

这就是「协方差 / 谱势族 / GSP（作用于 $C$）只到二阶」的根因：线性特征图 $\phi(x)=x$ 只能配对坐标，产生的统计量至多是**二次型**（二阶矩）；它的谱不携带任何高于二阶的分布信息。换句话说，**线性核是核族中退化为二阶的那个成员**——GSP 作用在线性核 Gram 上，恰好就是 GSP 作用在协方差上。

##### 2.2.12.2 推广到全分布：核技巧与核均值嵌入

把线性特征图换成（可能无穷维的）非线性特征图 $\phi:\mathbb R^d\to\mathcal H$，$\mathcal H$ 是再生核 Hilbert 空间（RKHS），再生核 $k(x,x')=\langle\phi(x),\phi(x')\rangle_{\mathcal H}$。对应的**核 Gram 矩阵** $K_{ij}=k(x_i,x_j)$ 取代线性 Gram。

分布 $\mathbb P$ 的**核均值嵌入**定义为

$$\mu_{\mathbb P}:=\mathbb E_{X\sim\mathbb P}[\phi(X)]\in\mathcal H.$$

核 $k$ 称为**特征核（characteristic）**，当且仅当映射 $\mathbb P\mapsto\mu_{\mathbb P}$ 是单射：

$$\mu_{\mathbb P}=\mu_{\mathbb Q}\iff \mathbb P=\mathbb Q.$$

Gaussian RBF 核 $k(x,x')=\exp(-\|x-x'\|^2/2\sigma^2)$ 在 $\mathbb R^d$ 上是特征核（其 Fourier 变换严格正 ⇒ Bochner 定理 ⇒ 均值嵌入单射）。于是：

> **匹配核均值 ⟺ 匹配整个分布。**

这就是从二阶（协方差 = 线性核谱）到**全分布**的那一步：换一个非线性特征核，核均值就携带了分布的全部信息，而不只是前两阶矩。

##### 2.2.12.3 可计算证人：MMD²

$\mu_{\mathbb P}\neq\mu_{\mathbb Q}$ 的可计算证人是**最大均值差异（Maximum Mean Discrepancy）**

$$\mathrm{MMD}^2(\mathbb P,\mathbb Q)=\|\mu_{\mathbb P}-\mu_{\mathbb Q}\|_{\mathcal H}^2.$$

对经验测度 $\hat{\mathbb P}=\frac1n\sum_i\delta_{x_i}$、$\hat{\mathbb Q}=\frac1m\sum_j\delta_{y_j}$，MMD² 退化为核 Gram 上的纯二次型：

$$\mathrm{MMD}^2=\underbrace{\frac1{n^2}\sum_{i,j}k(x_i,x_j)}_{E_{XX}}+\underbrace{\frac1{m^2}\sum_{i,j}k(y_i,y_j)}_{E_{YY}}-\underbrace{\frac2{nm}\sum_{i,j}k(x_i,y_j)}_{2E_{XY}}.\tag{MMD²}$$

**GPU 友善性**：三块各自是一张 Gram 矩阵。对 Gaussian 核，$K=\exp(-D/2\sigma^2)$，其中 $D_{ij}=\|x_i\|^2+\|x_j\|^2-2x_i\cdot x_j$ 由一次 matmul 得到；后续求和是独立的张量收缩，batch 完全并行、**无跨样本串行依赖、无需 SVD / 特征分解**（谱变体才需一次 `eigvalsh`，与 GSP §2.2.11.5 同路径）。核 $k$ 连续 ⇒ 损失连续 ⇒ 保持 §2.6 的 $Z$ 连续性契约，不引入量化瓶颈。切换核 / 目标分布只是 config，三档（tiny / small / large）共用同一实现。

##### 2.2.12.4 Lean 形式化的核心：二阶不可区分 ⟹ 核可区分（witness）

本仓库的 Lean 只覆盖纯 $\mathbb R$ 代数，不证 Bochner / Fourier 唯一性（那部分以 prose 记录在 2.2.12.5）。但「核机制严格强于二阶统计」这一**可机器检验核心**已被证明：

**主定理** `equal_second_order_but_gaussian_mmd2_pos`：存在两个 batch

$$X=\{-1,1\}\ (n=2),\qquad Y=\{-2,1,1,0,0,0\}\ (m=6),$$

满足**均值都为 0、方差都为 1**（`witness_equal_second_order`，即 `witnessX_variance_one` / `witnessY_variance_one`）——故二者的均值、方差 / 协方差、以及任何作用于协方差的谱势族 / GSP 损失**完全相同**（二阶族无法区分它们）；但 Gaussian 核（$\sigma=1$）的 $\mathrm{MMD}^2(X,Y)>0$，**核机制可以区分**。

- 闭式由 `witness_mmd2_closed_form` 给出：
  $$\mathrm{MMD}^2=\tfrac59+\tfrac13 e^{-2}-\tfrac56 e^{-1/2}-\tfrac1{18}e^{-9/2}\quad(\approx 0.0947>0).$$
- 由于 `norm_num` 不能计算 `Real.exp`，正性用 **Bernoulli 有理界**（`exp_ge_bernoulli` / `exp_le_bernoulli`）归约为有理比较：
  $$e^{-2}\ge(15/16)^{32},\quad e^{-1/2}\le(8/9)^4,\quad e^{-9/2}\le(2/3)^9,$$
  得 $\mathrm{MMD}^2\ge \frac59+\frac13(15/16)^{32}-\frac56(8/9)^4-\frac1{18}(2/3)^9>0$，由 `norm_num` 闭合（约 $0.077>0$）。
- 互补定理 `mmd2_lin_eq_mean_dist_sq` 证明：**线性核**的 MMD² $=(\mu_X-\mu_Y)^2$——即便在 MMD 框架下，线性核也只看到一阶矩；要超越二阶必须用非线性特征核。这正是「协方差停在二阶」的精确原因。

> 这个 witness 与 §2.2.11 的 `witnessIsoNonGaussian`（$C=I$ 但四阶矩残差 $>0$）互补：后者证明**单矩阵谱机制**无法排除高阶矩退化，本节证明**核机制**可以检测这种退化——二者合起来精确刻画了二阶族的边界与核推广的外延。

##### 2.2.12.5 诚实边界与与 GSP 的关系

**Lean 已证（纯 $\mathbb R$ 代数，无测度论）：**

1. `mmd2_lin_eq_mean_dist_sq`：线性核 MMD 只依赖均值（≤ 一阶）——线性特征的局限。
2. `equal_second_order_but_gaussian_mmd2_pos`：存在均值、方差完全相同但 Gaussian 核 MMD² $>0$ 的两 batch——核机制严格强于二阶。

**仍为 prose（标准结论，需测度论，不在本仓库 Lean 中证明，与 README 问题 4 同口径）：**

- Gaussian RBF 核是特征核 ⇒ 均值嵌入 $\mathbb P\mapsto\mu_{\mathbb P}$ 单射 ⇒ 匹配核均值 = 匹配全分布。这依赖 Bochner 定理与特征函数的 Fourier 唯一性。
- 因此本节 Lean 证明的是**区分方向**（核 ≠ 二阶）；**完备方向**（特征 ⇒ 全分布单射）是引用的标准定理。不夸大为「已在 Lean 中证明全分布单射」。

**与 GSP 的关系（精确，不混淆）：**

- GSP 是「**单个对称矩阵的谱 → 固定目标集**」（§2.2.11.4）。线性核 Gram 的谱 = 协方差谱，故 GSP 在线性核上 = 在协方差上 = 二阶约束。
- Gaussian 核均值嵌入 / MMD 是**向外的下一步**（§2.2.11 分类的轴 A3「全分布 / 高阶矩」）：它不是 GSP 的特例，也不取代 GSP——GSP 管矩阵谱到目标集的偏离，核 MMD 管分布形状。二者是**互补的反塌缩机制族**，可通过 config 切换或叠加，且都保持 $Z$ 连续。

#### 2.2.13 从二阶谱到全分布谱：核 Gram 谱势族（Kernel Spectral Potential Family）

§2.2.12 用 **MMD**（核 Gram 上的二次型，本质是核均值嵌入的距离）证明了核机制严格强于二阶；但 §2.2.10/§2.2.11 的谱势族 / GSP 本身是「**对称矩阵的谱 → 标量损失**」的模板。本节把**同一个**谱势 $\rho$（`SpectralAntiCollapse.SpectralPotential`，满足非负 / 唯一零点在 $1$ / $\rho(0)>0$ / 连续）从协方差 $C$ 的谱搬到**中心化核 Gram** $K_c^k$ 的谱上：

$$
L_\rho^{\,k}(X) \;=\; \sum_{i=1}^{n} \rho\!\left(\lambda_i\!\left(\tfrac{1}{n}K_c^{k}(X)\right)\right),
\qquad K_c^{k} = (I-J)\,K^{k}\,(I-J),
$$

其中 $K^{k}_{ij}=k(x_i,x_j)$，$J=\tfrac1n\mathbf 1\mathbf 1^\top$ 是中心化矩阵；展开后

$$
(K_c^{k})_{ij} \;=\; k(x_i,x_j) \;-\; m_i \;-\; m_j \;+\; \bar m,\quad
m_i=\tfrac1n\!\sum_l k(x_i,x_l),\ \bar m=\tfrac1{n^2}\!\sum_{i,l}k(x_i,x_l).
$$

中心化的目的是去掉核均值的常数平移，使迹 / 谱反映分布的**散布**而非位置；$L_\rho^{\,k}$ 与 GSP 共用同一个 `spectralPenalty`，只是被作用谱的矩阵从 $C$ 换成了 $K_c^k$（`kernelSpectralPenalty`），并证明它只依赖谱的多重集（置换特征值不变，`kernelSpectralPenalty_permutation_invariant`）——坐标无关，是真正的「谱函数」。

##### 2.2.13.1 恢复定理（机器验证）：线性核的非零谱与二阶协方差一致

当 $k$ 取线性核时，$K_c^{\text{lin}}=A_cA_c^\top$ 与 $A_c^\top A_c$ 的**非零特征值相同**；但 $n\times n$ Gram 和 $d\times d$ 协方差在 $n\ne d$ 时零特征值的重数不同。因此只有在丢弃结构零特征值、或把两边补到相同维度后，才能说谱多重集相同；若 $\rho(0)\ne0$（谱势公理恰要求 $\rho(0)>0$），直接对完整矩阵求和还会因零特征值个数不同而产生额外项。故不能不加限定地说“$L_\rho^{\text{lin}}$ 与协方差谱势损失逐字相等”。已验证的是以下迹恒等式和特征多项式关系：

1. **迹层面（一般 $n$）**：$\operatorname{tr}(K_c^{\text{lin}})=n\cdot\operatorname{Var}$，故 $\operatorname{tr}(K_c^{\text{lin}})/n=\operatorname{Var}$——线性核谱迹恰好是二阶量。先证一般恒等式 $\operatorname{tr}(K_c)=\sum_i k(x_i,x_i)-\tfrac1n\sum_{i,j}k(x_i,x_j)$（`kernelGramTrace_eq`），代入线性核并用平行轴恒等式得 `linear_kernel_trace_eq_n_variance`。
2. **特征多项式层面（一般维数 $d$）**：对任意中心化 batch 矩阵 $A_c$（$n\times d$，行 = 去均值后的样本），中心化线性 Gram $A_cA_c^\top$（$n\times n$）与协方差阵 $A_c^\top A_c$（$d\times d$）的特征多项式只差 $X$ 的幂：

$$
X^{\,d}\cdot\chi_{\!A_cA_c^\top}(X) \;=\; X^{\,n}\cdot\chi_{\!A_c^\top A_c}(X),
$$

由 Sylvester 恒等式 `Matrix.charpoly_mul_comm'` 直接机器验证（`linear_gram_covariance_charpoly_same_nonzero`）。结论：**非零特征值完全相同**（谱定理的标准解释，见下）。取 $d=1$ 即一维：唯一非零特征值 $=A_c^\top A_c=\sum_i(x_i-\mu)^2=n\cdot\operatorname{Var}$，与迹层面一致。

两层合起来支持“线性核的非零谱/迹恢复二阶统计”，但不支持不同尺寸完整谱上的未归一化谱势损失直接相等。要得到后者，需固定 $n=d$ 且无额外零谱，或显式扣除结构零/补齐零并统一归一化；这些条件应写入后续实现与命题。

> 说明：Lean 只验证特征多项式的代数恒等式；「特征多项式相同 ⇒ 非零谱相同」是谱定理的标准推论，沿用本仓库把「可对角化 / 谱」作为前提的风格（`SpectralAntiCollapse` 的 `Diagonalizable`），不在这里重证谱定理。

##### 2.2.13.2 核迹区分 witness；“谱势严格更强”仍未证明

存在两 batch，**均值和一维方差相同**（均值 $0$、方差 $1$，故线性核谱迹 $/n$ 相同），且中心化 **Gaussian** 核 Gram 的**未归一化迹**不同。这只能说明核 Gram 的某个谱统计量可区分它们，**不能直接证明一个满足唯一零点公理的谱势在 $K_c/n$ 上严格强于二阶**。沿用 §2.2.12 的 witness：

$$
X=\{-1,1\},\qquad Y=\{-2,1,1,0,0,0\}.
$$

- `witness_second_order_trace_equal`：$\operatorname{tr}(K_c^{\text{lin}})(X)/2=\operatorname{tr}(K_c^{\text{lin}})(Y)/6=1$（由恢复定理 + `witnessX/Y_variance_one`），即二阶谱迹完全一致。
- 闭式展开（`witness_gauss_trace_X` / `witness_gauss_trace_Y`）：

$$
\operatorname{tr}(K_c^{\text{gauss}})(X)=1-e^{-2},\qquad
\operatorname{tr}(K_c^{\text{gauss}})(Y)=\tfrac{11}{3}-\tfrac23 e^{-9/2}-e^{-2}-2e^{-1/2}.
$$

- 关键严格不等式（`exp_bound_for_trace`）：因 $-\tfrac92<0$、$-\tfrac12<0$，由 `Real.exp_lt_one_iff` 得 $e^{-9/2}<1$、$e^{-1/2}<1$，故 $e^{-9/2}+3e^{-1/2}<4$，于是

$$
\operatorname{tr}(K_c^{\text{gauss}})(Y)-\operatorname{tr}(K_c^{\text{gauss}})(X)
=\tfrac23\bigl(4-e^{-9/2}-3e^{-1/2}\bigr)>0.
$$

- `witness_gauss_trace_X_lt_Y`：未归一化的 $\operatorname{tr}(K_c^{\text{gauss}})(X)<\operatorname{tr}(K_c^{\text{gauss}})(Y)$。由于迹 $=\sum_i\lambda_i$，这确实说明两个 Gram 的谱不同；但“取迹”不是满足 $\rho(s)=0\iff s=1$ 的谱势，且两批 $n$ 不同、式 (2.2.13) 的损失还先除以 $n$，所以不能由此推出 $L_\rho^k(X)\ne L_\rho^k(Y)$，更不能推出整个核谱势族严格强于二阶。`witness_kernel_spectral_trace_distinction` 只综合上述迹事实（旧名 `witness_kernel_spectral_strictly_stronger` 仅作兼容保留，不再表达已证的严格强弱）。

**同 $n$ 归一化检查（2026-12-04 新增）。** 令 $X_6$ 为 $X$ 中两点各重复三次，则 $n=6$，且 `witnessX6_Y_same_mean_variance` 证明 $X_6,Y$ 的均值和方差都为 $(0,1)$，`witness_second_order_trace_X6_Y_equal` 证明线性核 $\operatorname{tr}(K_c)/6$ 相同。另一方面，`witness_gauss_trace_Y_lt_X6` 与 `witness_normalized_gauss_trace_Y_lt_X6` 给出

$$
\frac{\operatorname{tr}(K_c^{\mathrm{gauss}})(Y)}6
<
\frac{\operatorname{tr}(K_c^{\mathrm{gauss}})(X_6)}6,
$$

方向与原先不同 $n$ 的未归一化比较 $X<Y$ 相反。这不是核方法无效，而是说明：**要证明式 (2.2.13) 的严格强弱，必须固定 $n$、固定合法 $\rho$，计算 $K_c/n$ 的实际谱和**。在完成该 witness 前，§2.2.13 的“严格强于二阶”应视为待证；§2.2.12 的 Gaussian MMD witness 是另一条独立且已通过的结论。

> 原 X2/Y6 迹不等式只需 `Real.exp_lt_one_iff` 与 `linarith`；新增 X6/Y6 的反向比较使用 Bernoulli 下界及 $\exp2>5$ 的有理估计。两者都没有计算矩阵特征值或具体谱势 $\rho$ 的和，因此不能替代实际谱损失 witness。

##### 2.2.13.3 GPU 友善性

与 GSP（§2.2.11.5）**同一条计算路径**：

- $K_c^k=(I-J)K^k(I-J)$ 由一次 matmul + 逐元素 op 得到；Gaussian 核的 $K^k=\exp(-D/2\sigma^2)$，其中 $D_{ij}=\|x_i\|^2+\|x_j\|^2-2x_i\cdot x_j$ 由一次 matmul 得到。
- 谱势只需一次 `eigvalsh`（与 GSP 完全相同的开销）；核 $k$ 连续 ⇒ $K_c^k$ 连续 ⇒ $L_\rho^{\,k}$ 连续 ⇒ 保持 §2.6 的 $Z$ 连续性契约，不引入量化瓶颈。
- 切换核 $k$（线性 ↔ Gaussian ↔ 其它）与谱势 $\rho$ 都只是 config，同一实现可在 tiny / small / large 三档间伸缩（§模型规模规则）：CPU 冒烟用线性核 + 小 $n$ 验证恢复定理，GPU 上换 Gaussian 核 + 真实数据验证全分布区分。

##### 2.2.13.4 诚实边界与与 GSP / MMD 的关系

**Lean 已证（纯 $\mathbb R$ 代数）：** 线性核 Gram 与协方差 Gram 的特征多项式恒等式及迹公式；均值、方差相同的特定 batch 上 Gaussian 未归一化核迹不同，以及同 $n=6$ 的归一化迹 witness。**未证**：具体合法 $\rho$ 作用于 $K_c/n$ 时的损失严格强于二阶。

**仍为 prose（与 §2.2.12.5 同口径）：** Gaussian RBF 是特征核 ⇒ 核均值嵌入单射，依赖 Bochner 定理 + Fourier 唯一性；本节不证。

**不夸大的精确关系：**

- **与 GSP**：是**同一模板换作用矩阵**。线性核时有非零谱/迹恢复关系；非线性核提供了不同的谱统计对象，但是否对所有合法 $\rho$ 或某个具体 $\rho$ 严格超出二阶，当前尚无实际谱损失 witness。它落在 §2.2.11 分类表的 **A1（作用对象：中心化核 Gram 谱）× A3（潜在的全分布摘要）**。
- **与核 MMD（§2.2.12）**：互补，不互推。MMD 是核 Gram 上的二次型，看核均值嵌入的距离（分布的**均值**摘要）；核谱势看中心化核 Gram 的**谱**（分布形状的**谱**摘要）。谱匹配 ≠ 均值匹配：存在均值相同但谱不同的分布，也可能反之——二者是全分布的两种不同摘要，可 config 切换或叠加，都保 $Z$ 连续。
- **谱是摘要，不是全分布本身**：即使核为特征核，$K_c^k$ 的谱也只是分布的一个谱摘要（中心化 Gram 的谱），不等价于分布本身；现有 witness 只说明某些核迹不同；它既未证明具体谱势损失严格强于二阶，也未回答谱是否完备区分所有分布。

##### 2.2.13.5 核统计与 $\bar M$ 累积记忆的兼容性（S1 可用性推导）

**问题**：§2.2.12 / §2.2.13 的核 MMD 与核谱势都基于**当前 batch 的核 Gram** $K^k$，在小 batch（$B\le 3$，S1 典型）下 $K^k$ 秩亏、高阶信息几乎为零（与二阶协方差 $B=2$ 秩亏同病，§2.2.8 项目 9）。能否像二阶矩那样，把核统计量交给累积记忆 $\bar M$ 跨 step 累积，使核机制在 S1 可用？

**结论（推导）：不能从 $\bar M$ 的现有矩存储恢复，除非新增存储结构。**

$\bar M$ 存二阶充分统计量 $(n,\mu,C)$（[`cumulative_memory.py`](file:///home/simon-ma/JEPA/model/cumulative_memory.py) `_FIELDS`）；方向 A/A+（§2.2.14.8）把它扩展到**边际**高阶矩 $M^k_j=\mathbb E[z_j^k]$（每维）。核机制需要的量是核均值嵌入 $\mu_{\mathbb P}(z')=\mathbb E_{z\sim\mathbb P}[k(z,z')]$ 或 MMD² 自项 $\mathbb E_{z,z'\sim\mathbb P}k(z,z')$。对独立同分布 $z,z'$，多项式核 $k(z,z')=(z^\top z'+c)^p$ 展开为 $\sum_{r=0}^p\binom{p}{r}c^{p-r}(z^\top z')^r$，而

$$\mathbb E_{z,z'}[(z^\top z')^r]=\sum_{j_1,\dots,j_r}\bigl(\mathbb E[z_{j_1}\cdots z_{j_r}]\bigr)^2,$$

即由 $r$ 阶**联合**矩张量决定。据此分档：

- **$r\le 2$（$p\le 2$ 多项式核 / 线性核）**：$\mathbb E[z_j z_l]=C_{jl}+\mu_j\mu_l$ 完全由 $(\mu,C)$ 恢复；但线性核 MMD 只看均值（`mmd2_lin_eq_mean_dist_sq`，≤1 阶），$p=2$ 核 MMD 等价于二阶约束（中心化后 $\|C\|_F^2\to d$，与 $\lambda(C)\to 1$ 等价），**不超出谱势族 / GSP 已覆盖的二阶范围**，不提供新信息。
- **$r\ge 3$（$p\ge 3$ 多项式核）**：需 $r$ 阶**联合**矩（如 $\mathbb E[z_j z_l z_m]$，含不同指标）。方向 A 只存**边际** $M^r_j=\mathbb E[z_j^r]$，不含交叉高阶矩；存 $r$ 阶联合矩张量需 $[d^r]$ 存储（$d=768,\ r=4$ 时 $\sim 3.5\times 10^{11}$，不可行）。故 $\bar M$（含 A+ 边际扩展）**不能**恢复 $p\ge 3$ 多项式核 MMD。
- **Gaussian RBF 核**：$k=\exp(-\|z-z'\|^2/2\sigma^2)=\sum_{r\ge 0}\frac{(-1)^r}{r!(2\sigma^2)^r}\|z-z'\|^{2r}$ 含**任意阶**项，有限阶矩无法精确恢复。
- **核谱势**（中心化核 Gram $K_c^k$ 的谱）：是样本级算子谱，依赖 $\{z_i\}$ 的两两结构，不是分布矩的函数——即使全阶矩也不能从矩恢复（非线性映射）。

已有 Lean witness 直接佐证二阶矩不足以决定核量：`witness_equal_second_order`（§2.2.12）构造了均值 $=0$、方差 $=1$ 但 Gaussian 核 MMD² $>0$ 的两个分布（`equal_second_order_but_gaussian_mmd2_pos`）。

**推论：S1 的全分布 / 高阶约束路径。**

- **已可用**：`score_anchor`（EBReg，§2.2.9）把 $Z$ 推向解析固定目标 $\mathcal N(0,I)$（score $=-z$），不依赖批统计、也不依赖累积核统计，$B=1$ 有效、塌缩处逃逸梯度非零（`collapse_score_anchor_pos_of_ne_zero`），且现已全程开启（`score_anchor_start` 默认 0.0，与课程阶段解耦，见 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) `curriculum_stage`）。这是当前 S1 最稳健的全分布兜底。
- **若要核机制进 S1**：需扩展 $\bar M$ 存**随机傅里叶特征（RFF）均值** $\bar\phi=\frac{1}{n}\sum_i\phi(z_i)$（$\phi$ 为 $k$ 的 RFF 映射，固定维 $m$），目标 $\mathbb E_{z\sim\mathcal N(0,I)}[\phi(z)]$ 解析可算；$\bar\phi$ 跨 step 可累积、小 batch 友好。但这是**新存储结构**（既非 $(n,\mu,C)$ 也非边际高阶矩），需新推导（RFF 近似误差界、与 §2.6 $Z$ 连续性契约、小 batch 累积稳定性）+ Lean 验证，目前未做——按 AGENTS.md 门禁，落地前必须先补推导与证明，否定即停止。

> **空间相对性补注（2026-12-03）**：本节「核机制在 S1 不可用」的结论是**空间相关**的——它针对 align 投影空间（$n=B_{\text{eff}}\ll d$，核 Gram 恒秩亏）。在 backbone token $Z$ 空间，$n=B_{\text{eff}}\times N$（$N$ = 每图 token 数），0.3b 及以上单图即有 $N>d$，当前 microbatch 的核 Gram 可**绕过 $\bar M$ 直接计算**，S1 可用、无需 RFF 新存储。完整推导见 **§2.2.13.8**；§2.2.13.7 轴 4 的状态据此更新。

##### 2.2.13.6 拉回度量加权的 score 锚（轴 3 推广）

> **【实现状态 · 未实现，仅推导；Lean 待证】** 本节把上一条「`score_anchor` 可作 S1 全分布兜底」的结论沿**度量轴**推广：用解码器拉回度量 $\mathbf{G}=J_D^\top J_D$ 给 score 锚的残差 $z+s_\psi(z)$ 加权，使其只在「解码器可读出的方向」推熵。默认关闭 = 逐字等价当前欧氏行为（向后兼容）。按 AGENTS.md 门禁，本节**只完成推导**；落地前须先完成 §2.2.13.6.7 所列 Lean 证明，否定即停止。本节不含任何代码改动。

###### 2.2.13.6.1 动机：当前欧氏 score 锚浪费了不可解码方向上的容量

当前实现（[flow.py](file:///home/simon-ma/JEPA/model/flow.py) `score_anchor_loss`，§2.2.9 / §2.2.8 L707）：

$$
\mathcal{L}_{\text{anchor}}(z,s_\psi)=\bigl\|z+s_\psi(z)\bigr\|_2^2,\qquad s^*(z)=-z\ \text{（目标 }\mathcal N(0,I)\text{ 的 score）}.
$$

Lean 已证（[EBReg.lean](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/EBReg.lean)）：`gauss_score_anchor_zero`（$s=-z\Rightarrow$ 损失 $=0$）、`collapse_score_anchor_pos_of_ne_zero`（$s=0\land z\ne0\Rightarrow$ 损失 $>0$，塌缩处逃逸梯度非零）。

问题：$\|\cdot\|_2^2$ 对 $d$ 个潜方向**一视同仁**。但由 §2.1.1 / §4.1.7，潜空间 $Z$ 中只有 $\mathrm{im}\,J_D^\top=T_z\mathcal M$ 这 $r=\mathrm{rank}(J_D)\le\min(|\mathcal V|,d)$ 维子空间是**解码器可读出**的；正交补 $\ker J_D=(\mathrm{im}\,J_D^\top)^\perp$ 内的任何变化都不影响解码输出 $D(z)$。在 $\ker J_D$ 里推熵是**纯浪费容量**——既不改善下游解码，还可能让该方向无约束漂移。轴 3 的想法：让 score 锚的残差只在可解码方向上被度量。

###### 2.2.13.6.2 定义：拉回度量加权残差

令 $\mathbf{G}(z)=J_D(z)^\top J_D(z)\in\mathbb R^{d\times d}$ 为解码器拉回度量（§2.1.1、§2.2.6 方案 (a)），定义

$$
\mathcal{L}_{\text{anchor}}^G(z,s_\psi)
=\bigl\|z+s_\psi(z)\bigr\|_{\mathbf{G}(z)}^2
=\bigl(z+s_\psi\bigr)^\top\mathbf{G}(z)\,\bigl(z+s_\psi\bigr)
=\bigl\|J_D(z)\,\bigl(z+s_\psi(z)\bigr)\bigr\|_2^2.
$$

最后一个等号是 **GPU 友善的 JVP 形式**：只需一次 Jacobian-vector product $J_D(z)\,v$（$v=z+s_\psi$），不必显式构造 $d\times d$ 的 $\mathbf{G}$——与 §2.2.6 L574、§2.2.10.4 同一路径，$O(1)$ 串行深度。

基本性质（复用 [Retraction.lean](file:///home/simon-ma/JEPA/lean-math/LeanMath/Decoder/Retraction.lean)）：

- $\mathbf{G}\succeq0$（半正定，构造即得）；
- $\mathrm{rank}(\mathbf{G})=\mathrm{rank}(J_D)=r\le\min(|\mathcal V|,d)$（`rank_pullbackMetric_eq_rank`、`rank_pullbackMetric_le_min`、`rank_pullbackMetric_le_vocab`、`rank_pullbackMetric_le_latent`）；
- 本架构恒有 $|\mathcal V|\gg d$（词表远大于潜维度），故 **generic 下 $r=d$，$\mathbf{G}\succ0$ 满秩**。

###### 2.2.13.6.3 语义：只在可解码方向推熵（与 §4.1.7 软投影的关系）

$\|v\|_{\mathbf{G}}^2=\|J_D v\|^2=0\iff v\in\ker J_D$。于是：

- $v\in\mathrm{im}\,J_D^\top$（可解码方向 = 切空间 $T_z\mathcal M$，§4.1.7）：$\|v\|_{\mathbf{G}}^2>0$，残差被惩罚，逃逸梯度流入此方向；
- $v\in\ker J_D$（不可解码方向）：权重 $=0$，梯度不流入——不浪费容量在解码器看不见的方向。

与 §4.1.7 软投影 $P_z=J_D^+J_D$ 的**区别**（二者不等价，勿混淆）：

| | $P_z$（§4.1.7 retraction） | $\mathbf{G}$（轴 3） |
|---|---|---|
| 性质 | $\mathrm{im}\,J_D^\top$ 上的正交投影，二值权重 $\{0,1\}$ | 按 $J_D$ 奇异值平方 $\sigma_i^2$ 软加权， graded |
| 几何 | 把向量硬投到可解码子空间，保留像上的欧氏范数 | 在可解码子空间内**再**按奇异值大小分级惩罚弱可解码方向 |
| 光滑性 | 投影在 $\ker$ 边界有 kink | 关于 $z$ 处处光滑的二次型 |
| 退化 | $J_D=I\Rightarrow P_z=I$（欧氏） | $J_D=I\Rightarrow \mathbf{G}=I$（欧氏）——**逐字恢复旧行为** |

轴 3 选 $\mathbf{G}$ 而非 $P_z$ 的理由：(i) 光滑二次型，损失无投影扭结；(ii) 自然表达「解码置信度」（$\sigma_i$ 小的方向少推）；(iii) $\mathbf{G}=I$ 时精确退化为欧氏锚，是默认关闭 = 旧行为的数学保证（§2.2.13.6.7 `pullback_metric_recovers_euclidean`）。

###### 2.2.13.6.4 梯度与不动点保持（$\mathbf{G}$ 必须 stop-grad）

按 §2.2.6 L574 工程注记：$\mathbf{G}$ 随解码器 $D$ 训练漂移，若对 $D$ 反传会让损失追逐移动的地面度量、导致不稳定。因此**对 $\mathbf{G}$ 做 stop-gradient**（与 $s_\psi$ 本就 stop-grad 一致），每步把 $\mathbf{G}$ 视为固定度量。此时 $\mathcal{L}^G$ 对 $z$ 的唯一可训练依赖是残差里的显式 $z$：

$$
\nabla_z\mathcal{L}^G=2\,\mathbf{G}(z)\,\bigl(z+s_\psi(z)\bigr).
$$

这正是残差 $f(z)=\|z+s_\psi\|^2$ 关于度量 $\mathbf{G}$ 的**黎曼梯度**（自然梯度形式 $\mathrm{grad}_{\mathbf G}f=\mathbf G^{-1}\nabla f$ 的「前向」版本：损失本身是 $v^\top\mathbf G v$，其梯度即 $2\mathbf G v$）。

**不动点保持**（核心：不破坏目标）。驻点 $\nabla_z\mathcal{L}^G=0$：

$$
\mathbf{G}(z)\,(z+s_\psi(z))=0\iff z+s_\psi(z)\in\ker\mathbf{G}=\ker J_D.
$$

- **满秩情形**（generic，$|\mathcal V|\gg d$）：$\ker\mathbf{G}=\{0\}$，故 $z+s_\psi(z)=0\iff s_\psi(z)=-z=s^*(z)$。**唯一全局极小元仍是高斯 score，目标 $\mathcal N(0,I)$ 未被移动**——轴 3 只重塑收敛盆地与梯度方向，不改不动点。
- **秩亏情形**（$r<d$，理论边界）：驻点容许 $z+s_\psi\in\ker J_D$。但这些方向解码器不可见，故**解码可见的残差投影仍被压到零**；$\ker J_D$ 内的残余自由度对下游无影响，与 §4.1.7 retraction「潜变量只约束到可解码投影」的哲学一致。

###### 2.2.13.6.5 塌缩排除（带条件：特性而非 bug）

塌缩区 $s_\psi\approx0$（score 头退化 / 死掉）时：

$$
\mathcal{L}^G\approx z^\top\mathbf{G}(z)\,z=\|J_D z\|^2.
$$

- 欧氏锚：$\|z\|^2>0\iff z\ne0$（`collapse_score_anchor_pos_of_ne_zero`，**无条件**），在**所有**方向提供逃逸梯度。
- 度量加权锚：$\|J_D z\|^2>0\iff z\notin\ker J_D$（**有条件**），只在**可解码方向**提供非零逃逸梯度。

这是**特性不是 bug**：$\ker J_D$ 内的塌缩对解码器不可见、不消耗下游信号，锚无需在那里费力；逃逸力被集中到见效的方向。但代价是 Lean 见证必须携带侧条件 $z\notin\ker J_D$（或满秩假设），不能像欧氏版那样无条件成立——见 §2.2.13.6.7。

**失效边界（诚实）**：若解码器自身塌缩（$J_D\to0$，$\mathbf{G}\to0$），则 $\mathcal{L}^G\to0$ 处处成立，锚失去全部信号。这正是 §2.2.14 Calib-R 校准集与**欧氏锚（默认保留）**必须兜底的 regime——轴 3 是 $\mathbf{G}$ 健康时的**增强 / 补充**，不是替代。

###### 2.2.13.6.6 契约核对（AGENTS.md 门禁逐项）

- **$Z$ 连续性（§2.6）**：$\mathbf{G}(z)=J_D(z)^\top J_D(z)$ 是 $z$ 的光滑函数（解码器为光滑神经网络），损失关于 $z$ 连续。**无量化、无潜空间离散化**——$Z$ 连续契约保持。（对比 §2.2.13.5 RFF 提案需单独论证连续性，本项自动满足。）
- **反塌缩目标不变**：满秩时唯一极小元仍是 $s=-z$，$\mathcal N(0,I)$ 不动（§2.2.13.6.4）。
- **不引入语义量化瓶颈**：$\mathbf{G}$ 是连续实值矩阵，无聚类 / 离散化，不破坏 $Z$ 的连续信息流。
- **小 batch 友善**：score_anchor 本就逐 token 逐样本，不依赖批统计（§2.2.13.5 已述 $B=1$ 有效）；$\mathbf{G}$ 也是逐样本 $J_D$，无批聚合。$B\in\{1,2,4\}$ 下行为不变，不引入大批量统计依赖。
- **GPU 友善**：JVP 形式 $\|J_D(z)v\|^2$ 一次反向-mode autograd 即得（与 §2.2.10.4 同路径，$O(1)$ 串行深度）；$d$ 小时也可显式构造 $\mathbf{G}$ 后一次 matmul。bf16/AMP、`torch.compile` 友好，无融合 kernel 依赖。三档通用：tiny/small 的 $d$ 小到显式矩阵更省，0.3B–7B 走 JVP。
- **默认关闭 = 逐字旧行为**：引入开关 `score_anchor_metric` ∈ {`euclidean`(默认), `pullback`}（或混合权重 $w_G$，默认 $0$）。默认时 $\mathcal{L}^G$ 不参与，[flow.py](file:///home/simon-ma/JEPA/model/flow.py) `score_anchor_loss` 路径完全不变，向后兼容。
- **与既有机制正交、不冗余**：$\mathbf{G}$ 加权是「在 score_anchor 内部给方向加权」，**不是**新增独立正则项；与 var/cov/gauss/spectral（§2.2.8）正交（那些是边缘统计约束，本项是 score 场的度量几何）。收敛后仍由 `score_anchor_target_subsumes_second_order`（§1.0 表）蕴含同空间全部二阶，结论不变。

###### 2.2.13.6.7 Lean 门禁（待证，落地前必须全部通过）

下列命题须在 [EBReg.lean](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/EBReg.lean) 现有标量框架内扩展，或新增 `AntiCollapse/PullbackMetric.lean`（后者可先把 $J_D$、$\mathbf{G}$ 作为抽象引入，复用 [Retraction.lean](file:///home/simon-ma/JEPA/lean-math/LeanMath/Decoder/Retraction.lean) 的 `rank_pullbackMetric_*`）。**任一命题被 Lean 否定，即按 AGENTS.md 规则 3 停止，不得落地代码。**

| 命题 | 陈述 | 作用 | 依赖 |
|---|---|---|---|
| `pullback_metric_nonneg` | $\forall v,\ v^\top\mathbf{G}v\ge0$ | $\mathbf{G}$ 半正定，损失良定 | 构造 |
| `pullback_metric_zero_iff_kernel` | $v^\top\mathbf{G}v=0\iff v\in\ker J_D$ | 可解码方向判据 | `rank_pullbackMetric_eq_rank` |
| `pullback_metric_anchor_target_zero` | $\mathbf{G}$ 满秩 $\Rightarrow(\mathcal{L}^G=0\iff s=-z)$ | 满秩时不动点唯一 = 目标 | `pullback_metric_zero_iff_kernel` |
| `pullback_metric_collapse_pos_decodable` | $z\notin\ker J_D\land s=0\Rightarrow\mathcal{L}^G>0$ | 可解码方向塌缩排除（`collapse_score_anchor_pos_of_ne_zero` 的条件化版本） | `pullback_metric_zero_iff_kernel` |
| `pullback_metric_gradient_formula` | $\mathbf{G}$ 常量（stop-grad）$\Rightarrow\nabla_z\mathcal{L}^G=2\mathbf{G}(z)(z+s)$ | 黎曼梯度形式，训练有效性 | 多元微分 |
| `pullback_metric_recovers_euclidean` | $\mathbf{G}=I\Rightarrow\mathcal{L}^G=\mathcal{L}_{\text{anchor}}$（欧氏） | 默认关闭 = 旧行为（向后兼容证明） | 定义 |

另需 1D 标量 sanity witness（镜像 EBReg.lean）：取 $J_D=[1]$（$1\times1$），则 $\mathbf{G}=[1]$，$\mathcal{L}^G$ 退化为 `scoreAnchorLoss s z = (s+z)^2`——验证轴 3 是现有已证机制的保守推广而非另起炉灶。

###### 2.2.13.6.8 诚实边界

- **满秩是 generic 而非 guaranteed**：若 $|\mathcal V|\le d$ 或解码器退化，$\ker J_D$ 非平凡，$\mathcal{L}^G$ 只约束可见投影（§2.2.13.6.4 秩亏分支）。本架构 $|\mathcal V|\gg d$ 恒成立，此为理论完备性而非实际风险。
- **$\mathbf{G}$ stop-grad 是近似**：严格说 $\mathbf{G}$ 随 $D$ 演化，stop-grad 忽略了「度量改善应降低残差代价」的二阶反馈。与 §2.2.6 L574 工程注记一致，是**稳定性换取的近似**；若将来要去掉 stop-grad，须新证「带度量自适应的不动点仍收敛」（新命题，走同一门禁）。
- **不解决解码器自身塌缩**（$\mathbf{G}\to0$）：需 Calib-R / 欧氏锚兜底（§2.2.13.6.5）。
- **未证即未实现**：本节为纯推导文档；在 §2.2.13.6.7 全部 Lean 命题通过前，不得修改 `score_anchor_loss`、`losses.py` 或任何 config。

##### 2.2.13.7 score_anchor 推广轴总览与待办（backlog 记录，未推导）

> **【实现状态 · backlog 记录，未推导】** 本节只把 score_anchor 的四条正交推广轴**登记在案**，作为后续工作的索引，**不含任何新推导、不含代码改动**。轴 3 已完成推导（§2.2.13.6）；轴 1 / 轴 2 / 轴 4 均为待办，落地前必须先在 math.md 完成推导 + Lean 核心命题验证（AGENTS.md 门禁），否定即停止。

四条推广轴（来自对当前 $\mathcal{L}_{\text{anchor}}=\|z+s_\psi(z)\|^2$ 形式的逐项泛化分析）：

| 轴 | 推广形式 | 解决 / 作用 | 风险 | 优先级 / 状态 |
|---|---|---|---|---|
| **轴 1** | 一般目标分布 → 条件目标 $p^*(z\mid c)$ | 静态塌缩修复的关键 | 中（需先确定 $c$ 的获取） | 高，但应等 §5 自反馈落地时一起做 · 未推导 |
| **轴 2** | 一般 score-matching 目标形式 → 多尺度 / 切片 score matching | 数值稳定性 | 低 | 中：作为 score_anchor 的数值改进 · 未推导 |
| **轴 3** | 拉回度量加权（$\mathbf{G}=J_D^\top J_D$ 加权残差） | 只在可解码方向推熵，避免 $\ker J_D$ 方向浪费容量 | 解码器自塌缩（$\mathbf{G}\to0$）时失效，需欧氏锚 / Calib-R 兜底（§2.2.13.6.5） | ✅ 已推导（§2.2.13.6）· Lean 待证（§2.2.13.6.7）· 未实现 |
| **轴 4** | 核化 MMD / 核谱势下放到 backbone token $Z$（score-free 全分布匹配，绕过 $\bar M$） | 全分布匹配的 score-free 替代，补跨维联合高阶盲区（盲区 2） | align 空间依赖批统计、S1 不友好（§2.2.13.5）；**token 空间 $n=B\times N\gg d$ 可绕过 $\bar M$，S1 可用**（§2.2.13.8） | ✅ 已推导（§2.2.13.8）· Lean 待证（§2.2.13.8.7）· 未实现 |

说明：

- **轴 1 / 轴 2** 的各行措辞逐字录自原始推广分析；**轴 3** 行由 §2.2.13.6 推导结论回填；**轴 4** 行由 §2.2.13.8 推导结论回填（2026-12-03 新增：核机制在 token 空间绕过 $\bar M$、S1 可用）。
- 四轴地位不同：轴 3 与轴 4 均已进入「推导完成、待 Lean」阶段（轴 3 §2.2.13.6、轴 4 §2.2.13.8）；轴 1 依赖 §5 自反馈的条件信号 $c$，不宜提前；轴 2 是数值稳定性改进，风险低但收益中等。轴 4 在 align 空间仍受小 batch 约束（§2.2.14），但在 token 空间已绕过该约束（§2.2.13.8），故是补盲区 2（跨维联合高阶）的候选主路径，待 Lean 验证后评估。
- 任一新轴启动时，须在本节把对应行的「状态」从「未推导」更新为「推导中 → 已推导 / 已 Lean / 已落地」，并在 math.md 新增该轴的推导节（参照 §2.2.13.6 的结构：动机 / 定义 / 语义 / 梯度与不动点 / 塌缩排除 / 契约核对 / Lean 门禁 / 诚实边界），保持代码与数学不脱节。

##### 2.2.13.8 核机制下放到 backbone token $Z$：绕过 $\bar M$ 的 S1 可用性（2026-12-03 推导，待 Lean 验证）

> **【实现状态 · 未实现，仅推导；Lean 待证】** 本节证明 §2.2.13.5「核机制在 S1 不可用」的障碍在 backbone token $Z$ 空间**不成立**：token 样本数 $n=B\times N$ 在真实预设（0.3b+）下单图即超过 $d$，可直接对当前 microbatch 的 token 张量构造核 Gram $K^k$，**无需 $\bar M$ 累积、无需 RFF 新存储**，从而在小 batch（$B=1$）下原生支撑核机制（核 MMD / 核谱势），补二阶谱势族覆盖不了的**盲区 2（跨维联合高阶退化 / copula）**。按 AGENTS.md 门禁，本节**只完成推导**；落地前须先补 §2.2.13.8.7 所列 Lean 命题，否定即停止。本节不含任何代码改动。

###### 2.2.13.8.1 问题重述

§2.2.13.5 证明：核机制（核 MMD / 核谱势）需要的统计量**无法从 $\bar M$ 现有矩存储 $(n,\mu,C)$ + 边际 M3/M4 恢复**——$p\ge3$ 多项式核需 $r$ 阶**联合**矩张量 $[d^r]$（$d=768,r=4$ 时 $\sim3.5\times10^{11}$，不可行），Gaussian 核含任意阶项，核谱势是样本级算子谱（非线性映射，非矩函数）。该节推论的出路是扩展 $\bar M$ 存 RFF 均值——新存储结构，未推导未证明。

但该结论隐含一个前提：**样本数 $n$ 太小，必须靠 $\bar M$ 跨 step 累积才能得到有意义的核统计**。这个前提在 align 空间成立（$n=B_{\text{eff}}\le 6\ll d$，核 Gram 恒秩亏、高阶信息几乎为零），在 token 空间**不成立**。

###### 2.2.13.8.2 关键事实：两个空间的样本数 $n$ 不在一个量级

token 空间的样本是**摊平后的 token 向量**：$n=B_{\text{eff}}\times N$（$N$ = 每图 token 数，文本硬对齐长度 = $N$，pad 位排除）。逐档核对 $N$ 与 $d$（[config.py](file:///home/simon-ma/JEPA/model/config.py) `PRESETS`，$N=\lceil\text{image}/\text{patch}\rceil^2$）：

| preset | $N$ | $d$ | $B_{\text{eff}}=1$ 时 $n=N$ | $n\ge d$？ |
|---|---|---|---|---|
| tiny | 16 | 64 | 16 | ❌（守卫旁路） |
| small | 16 | 128 | 16 | ❌ |
| base | 64 | 256 | 64 | ❌ |
| **0.3b** | **1024** | 256 | 1024 | ✅ |
| **1b** | 1024 | 512 | 1024 | ✅ |
| **3b** | 4096 | 768 | 4096 | ✅ |
| **7b** | 4096 | 1024 | 4096 | ✅ |

> **结论**：0.3b 及以上，**单张图像的 token 数 $N$ 就超过 $d$**。即便 microbatch $B=1$，token 空间 $n=N>d$，线性核 Gram（= 协方差）可满秩、非线性核 Gram 可携带全分布高阶信息——这正是 align 空间 $n=B\ll d$ 做不到的事。

###### 2.2.13.8.3 绕过路线：不经过 $\bar M$，直接对当前 batch token 算核 Gram

§2.2.13.5 的障碍是「**从矩恢复**核量」。token 空间根本**不需要恢复**——$n$ 个 token 向量就在当前 microbatch 里，直接构造：

$$K^k_{ij}=k(z_i,z_j),\qquad K_c^k=(I-J)K^k(I-J),\quad J=\tfrac1n\mathbf 1\mathbf 1^\top.$$

这条路径：
- 不需要联合矩张量 $[d^r]$（那是「从矩恢复」才需要的）；
- 不需要 RFF 新存储（RFF 是为了把核量压缩成可跨 step 累积的有限维均值；现在直接用原始样本算，无需压缩）；
- 与现有 `token_spectral` / `var` / `cov` 作用在**同一批摊平 token** 上（[losses.py](file:///home/simon-ma/JEPA/training/losses.py#L596-L608)），语义一致（都是 token 经验分布的度量，只是从二阶升到全分布），不引入新的"这是什么分布"问题。

> **§2.2.13.5 障碍的精确范围**：该障碍仅对「align 投影空间（$n\ll d$）+ 想从 $\bar M$ 矩恢复核量」成立。token 空间走「当前 batch 直接算核 Gram」的不同路线，障碍被**绕过**，非在 $\bar M$ 内解决。

###### 2.2.13.8.4 两种损失形式（都直接复用现有 Lean 资产）

**形式 (a)：token 核谱势**（强零集契约，复用 `kernelSpectralPenalty`）

$$L_{\rho}^{k,\text{tok}}=\sum_{i=1}^{K}\rho\big(\lambda_i(\tfrac1K K_c^k)\big),$$

直接复用 [`KernelSpectralPotential.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/Kernel/KernelSpectralPotential.lean) 的 `kernelSpectralPenalty`（只是把作用对象从 $C$ 换成 $K_c^k$ 的谱）。因此非负 / 零集 = {谱全部健康} / 塌缩（$K_c^k=0$）⇒ 损失 $\ge K\rho(0)>0$ 全部继承 `gen_nonneg` / `gen_zero_iff_all_healthy` / `gen_collapse_lower_bound`（§2.2.11.3）。“严格强于二阶”目前**未由** `witness_kernel_spectral_strictly_stronger` 保证：该旧名只表示未归一化迹区分，具体 $K_c/K$ 上合法 $\rho$ 的严格强弱仍待证。代价：一次 `eigvalsh`（$O(K^3)$）。

**形式 (b)：token 核 MMD vs $\mathcal N(0,I)$**（GPU 更友善，$O(K^2)$ 无特征分解，推荐默认）

$$L_{\text{mmd}}^{\text{tok}}=\tfrac1{K^2}\!\!\sum_{i,j}k(z_i,z_j)+\mathbb E_{y,y'\sim\mathcal N(0,I)}k(y,y')-\tfrac2K\!\sum_i\mathbb E_{y\sim\mathcal N(0,I)}k(z_i,y).$$

RBF 核 $k(z,z')=\exp(-\|z-z'\|^2/2\sigma^2)$ 下，目标期望**解析闭式**（不依赖 $d$ 维积分）：

$$\mathbb E_{y\sim\mathcal N(0,I)}k(z,y)=\Big(\tfrac{\sigma^2}{\sigma^2+1}\Big)^{d/2}\exp\!\Big(-\tfrac{\|z\|^2}{2(\sigma^2+1)}\Big),\qquad \mathbb E_{y,y'}k(y,y')=\Big(\tfrac{\sigma^2}{2\sigma^2+1}\Big)^{d/2}.$$

纯张量运算、无 SVD，GPU 最友善；检测力继承 `equal_second_order_but_gaussian_mmd2_pos`；目标分布与 `score_anchor` 完全一致（$\mathcal N(0,I)$），可直接 A/B。

> $K$ 为 token 下采样数（见 §2.2.13.8.6 GPU 代价）。

###### 2.2.13.8.5 小 batch / $B=1$ 行为（S1 可用性的核心）

- **$B=1$ 时** $n=N$，真实预设 $N>d$ → 核 Gram 秩可到 $d$ → 高阶信息存在 → **机制在 $B=1$ 有效**。这是 headline：align 空间核机制在 S1 不可用的根因（$n=B\ll d$ 秩亏）在 token 空间不存在。
- **三个 regime 诚实标注**：

| regime | 条件 | 行为 |
|---|---|---|
| 健康（图像，真实预设） | $n=B\times N\ge d$ | 核机制生效，当前 microbatch 直接算 |
| 短文本 / pad 重 | 有效 token $n_t<d$ | 秩亏 → 与 align 同病 → **守卫旁路返回 0**（同 `token_spectral` 的 $n<2$ 守卫口径，§2.2.10.6） |
| tiny / small / base | $N<d$ | 始终秩亏 → 默认关闭，不参与 CPU 冒烟（冒烟用线性核对恢复定理做正确性验证） |

- **单图内 token 的空间相关性**：同一图像的 $N$ 个 token 非 i.i.d.（空间相关），单图核 Gram 是 $p(z\mid\text{image})$ 的经验估计，非数据集边缘 $p(z)$。但这与现有 `token_spectral`/`var`/`cov` 语义**完全一致**（它们也对同一批摊平 token 算 $C$）；token 核只是把度量从二阶升到全分布，不引入新语义问题。若要更接近边缘 $p(z)$，可跨 microbatch 拼接 detached token（像 AC buffer）——方差优化，非机制成立前提。

###### 2.2.13.8.6 契约核对（AGENTS.md 门禁逐项）

| 契约 | 结论 | 依据 |
|---|---|---|
| $Z$ 连续（§2.6，不引入量化瓶颈） | ✅ | $k$ 连续（RBF = exp 复合、多项式）⇒ $K^k,K_c^k$ 连续 ⇒ 谱 / MMD 连续，与 `spectral_from_moments` 同口径；`eigvalsh` 谱合并处 backward 给合法次梯度 |
| 反塌缩可证（塌缩→损失>0） | ✅（待 Lean 形式化，见 §2.2.13.8.7） | 常数 token batch ⇒ $K^k=\mathbf{1}\mathbf{1}^\top$ ⇒ $K_c^k=0$ ⇒ 核谱势 $=K\rho(0)>0$；MMD²(常数, $\mathcal N(0,I)$)$>0$ |
| 严格补盲区 2（二阶替代不了） | ⚠️ MMD 已证；核谱势未证 | `equal_second_order_but_gaussian_mmd2_pos` 证明 Gaussian MMD 可区分；核谱势只有迹 witness，尚无具体合法 ρ 的严格强弱证明 |
| 小 batch 友善（$B=1$） | ✅（真实预设） | $n=N>d$；秩亏 regime 守卫旁路 |
| 增量训练友好 | ⚠️ 部分 | 不依赖 $\bar M$ ⇒ 无「陈旧掩盖」风险（方向 E 死路，§2.2.14.8）；但也不跨 step 累积核统计 → 每步独立估计。真实预设 $n$ 大，方差可接受；进一步降方差需 RFF（新结构，另行门禁） |
| GPU 友善 / 三档同构 | ⚠️ 需 token 下采样 | $n=B\times N$ 可达 $24576$，$[n\times n]$ 核 Gram ~2.4GB 不可行 → 必须下采样 token 到 $K$（复用 `gram_anchor` 的 `gram_max_tokens` 机制，[config.py](file:///home/simon-ma/JEPA/model/config.py) L145）。核 MMD $O(K^2)$、核谱势 $O(K^3)$；取 $K=1024$（$>d$ 保满秩） |

> **下采样的统计影响**：从 $n$ 个 token 无放回抽 $K$ 个，估计量方差乘 $n/K$ 因子，但 $n$ 大时仍可控；不影响「塌缩→损失>0」检测契约（常数 batch 下采样后仍常数）。

###### 2.2.13.8.7 Lean 门禁（待证，落地前必须全部通过，缺一不可）

**现有 Lean 资产直接可复用**：Gaussian MMD 严格强于二阶已有 `equal_second_order_but_gaussian_mmd2_pos`；`kernelSpectralPenalty` 可复用谱势族的一般零集 / 非负结论；线性核恢复 GSP 有 `linear_gram_covariance_charpoly_same_nonzero`。但 `witness_kernel_spectral_strictly_stronger` **不能**作为核谱势严格强弱的证据，该项仍需新证。

**需要新证**（纯 $\mathbb R$ 代数，本仓库 Lean 可做，无测度论）：

1. **`kernel_collapse_centered_zero`**：若 $\forall i,\ z_i=z_0$（常数塌缩），则 $K_c^k=0$ 矩阵（双重中心化消去常数核矩阵）→ 核谱势 $=K\rho(0)>0$。短代数证明，复用 `sum_double_centering`（`KernelSpectralPotential.lean` L64）。
2. **`mmd2_const_vs_gaussian_pos`**：常数样本的 MMD²(·, $\mathcal N(0,I)$) $>0$（实例化 `equal_second_order_but_gaussian_mmd2_pos` 或直接闭式比较）。
3. **核 MMD 闭式目标非负组合**：$\mathrm{MMD}^2\ge0$（若 lean 中已有 `mmd2_nonneg` 则复用，否则补证自项 − 2 交叉项 + 目标项的非负性）。

**保持 prose（与 §2.2.12.5 / §2.2.13.5 同口径，不在本仓库 Lean 证）**：
- Gaussian RBF 是特征核 ⇒ 均值嵌入单射 ⇒ 匹配核均值 = 匹配全分布（Bochner + Fourier 唯一性）。
- $n\ge d$ ⇒ 核 Gram 满秩 ⇒ 携带全分布信息（统计采样质量陈述，非纯代数；与「特征核单射」同类）。
- $Z$ 连续性（`eigvalsh` 次梯度）——`spectral_from_moments` 已在生产代码用同口径，未单独 Lean 证，保持一致。

###### 2.2.13.8.8 诚实边界

- **不是全分布完备匹配**：即使核为特征核，$K_c^k$ 的谱 / 核均值只是分布的摘要（谱摘要 / 均值摘要），不等价于分布本身；witness 只证明「比二阶强」，不证明「完备区分所有不同分布」（与 §2.2.13.4 同口径）。
- **token 内空间相关**：单图 token 非 i.i.d.，核估计是条件分布 $p(z\mid\text{image})$ 的经验量，跨图像混合才逼近边缘；这限制了"匹配数据集边缘 $\mathcal N(0,I)$"的精度，但不破坏塌缩检测契约。
- **与 score_anchor 共享目标但不冗余**：见 §2.2.13.8.9。
- **tiny/small/base 不可用**：$N<d$ 恒秩亏，机制默认关闭；这些档只能用线性核对恢复定理做正确性验证，不能验证全分布区分力（需上 0.3b+ 真机）。

###### 2.2.13.8.9 与现有机制的关系（避免重复计数）

- **vs `score_anchor`（已在 token 默认开）**：目标分布**相同**（$\mathcal N(0,I)$），路径正交——`score_anchor` 需已训好的 score 头 $s_\psi$，冷启动梯度 $O(0.02)$ 极弱（§2.2.8 caveat）；核 MMD **无需 score 头**，从 step 0 给直接分布距离梯度。故核 MMD 是 `score_anchor` 的**早期 / 直接兜底**，非冗余；收敛后 `score_anchor` 达 $\mathcal N(0,I)$ ⇒ 核 MMD → 0，二者自动解耦。
- **vs `token_spectral`（二阶）**：线性核时二者在非零谱意义上相关（恢复定理）；非线性核是否在检测力上严格更强，当前只有 MMD witness，**核谱势本身尚未证明**。二者零集 / 优化几何不同（核谱势零集是 $K_c^k$ 谱健康，不是 $C=I$），不能据现有迹 witness 删除 `token_spectral`；是否保留需独立证明与 A/B。
- **vs `align_higher`（边际 4 阶）**：正交。边际高阶只补每维形状；核补**跨维联合**（copula）。M6 witness 是边际退化，核 witness 是二阶相同但分布不同——两个不同盲区，缺一不可（§2.2.14.8 文档决策 2）。

### 2.2.14 小 batch 与增量学习：累积记忆 $\bar M$ 架构审计与方向

> **【实现状态 · 未实现，方向文档】** 本节是审计 + 推导 + 设计门禁，**不含任何代码改动**。落地前每条命题必须先 Lean 形式化验证（见 §2.2.14.6 门禁清单），否定即按 AGENTS.md 规则 3 停止。§2.6.1 已把「学习路径的累积记忆 $\bar M$」标注为后续大改动；本节把那个 forward reference 落成具体方向。

#### 2.2.14.0 问题陈述：为什么小 batch 是增量学习的硬约束

增量式 / 累积式训练（在已有 checkpoint 上用新数据继续学，不重训）的本质特征是：**模型更新发生在小 batch 上**——显存或数据到达速率决定了每步只能见到 $B\in\{1,2,4\}$ 个样本，且不能靠堆大 batch 掩盖不稳定（AGENTS.md「小 batch 友善」硬约束）。

小 batch 的困难不是「梯度噪声大」这一条，而是**模型更新所需的若干量，根本无法从单个小 batch 上可靠估计**——它们的真值是对**数据分布**的期望，需要跨样本 / 跨 step 累积。当前架构把这些量全部建立在「当前 microbatch 的批内统计」上（$B=2$ / `grad_accum` 窗口），这是历次训练小 batch 表现差的统一根因：**估计量本身秩亏或高噪声，导致损失景观在小 batch 下被扭曲，逃逸梯度方向被淹没，模型被锁进塌缩盆地。**

本节先审计哪些结构对 batch 敏感（§2.2.14.1），再补全小 batch 无法独立估计的量清单（§2.2.14.2），最后给出累积记忆 $\bar M$ 的设计方向（§2.2.14.3–§2.2.14.5）与 Lean 门禁（§2.2.14.6）。

#### 2.2.14.1 审计：当前架构中对 batch 大小敏感的结构

按「统计量沿哪个维度聚合」分类。**批级（沿 $B$ 聚合）是重灾区**：$B=2$ 时秩亏 $\le 2\ll d$；**序列级（沿 $L$ 聚合）天然稳健**：$L\gg d$，单样本即满秩可估（§2.11.0 已指出）。

| 结构 | 代码位置 | 聚合维度 | 小 batch 失效模式 |
|---|---|---|---|
| 方差正则 $\mathcal L_{\mathrm{var}}$ | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) `variance_loss`（`var_weight` / `psi_var` / `psi_pooled_var`） | 批级（token 空间是 $B\!\cdot\!L$ 行，readout/align 空间仅 $B$ 行） | $B=2$ 逐维方差估计噪声 $\propto 1/B$；readout 空间仅 2 行，秩亏 |
| 协方差去相关 $\mathcal L_{\mathrm{cov}}$ | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) `covariance_loss`（`cov_weight` / `align_cov_weight` / `psi_h_cov` / `psi_pooled_cov`） | 批级 | $B=2$ 时居中协方差秩 $\le 2$，余 $d-2$ 维完全无约束 ⇒ 低秩塌缩不可见（§2.2.8 项目 9 已记录） |
| 高斯分布正则 $\mathcal L_{\mathrm{gauss}}$ | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) `gauss_penalty`（`align_gauss_weight`） | 批级 | 同 var；且 $\sigma\approx0$ 处逃逸梯度消失（`gaussPenalty_hasDerivAt_collapse`，§2.2.8 caveat） |
| token 有效秩 IPR | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) `token_rank_loss`（`token_rank_weight`） | 批级 $[B,B]$ Gram | $B=2$ 居中恒秩 1 ⇒ IPR≡1（零梯度，Lean `centered_two_gram_ipr_one`）；已用 AC buffer 在 $B_{\mathrm{eff}}$ 上估计（命题 D 修正） |
| Wang-Isola 均匀性 $\mathcal L_{\mathrm{unif}}$ | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) `uniformity_loss`（`uniformity_weight` / `readout_unif_weight`） | 批级两两 $O(B^2)$ | $B<2$ 退化为 0；$B=2$ 仅 1 对，方向拉不开。`readout_unif` 不拼 buffer 恰因两点非退化（命题 A 补） |
| 对称 InfoNCE | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) `info_nce`（`alignment_method=infonce`） | 批级 $[B,B]$ logits | $B=2$ 仅 1 个负样本，软对齐退化；已默认弃用（切 byol/dinov3） |
| DINO centering | [alignment.py](file:///home/simon-ma/JEPA/model/alignment.py) `DINOHead.center`：`t.mean(dim=0)` + 动量 | 批级均值 | $B=2$ 均值噪声大；动量中心是已有的跨 step 累积（半记忆），但只存一阶矩 |
| 有效 batch AC buffer | [jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) `_ac_buf_i/_ac_buf_t/_ac_buf_h_*/_ac_buf_tok_*`；[train.py](file:///home/simon-ma/JEPA/training/train.py) `_reset_ac_buffer`（每 optimizer step 重置） | 单 accum 窗口内跨 microbatch | **半记忆**：把统计从 $B$ 扩到 $\mathrm{grad\_accum}\!\cdot\!B$，但每 step 清空——跨 step 信息被丢弃，正是「记忆被淹没 / 不持久」的现状 |
| EMA 方差估计量 | [jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) `_ema_var_buf_*`；[losses.py](file:///home/simon-ma/JEPA/training/losses.py) `align_ema_var` | 跨 step 持久（$[d]$ 向量） | **跨 step 记忆的雏形**，但 3B 真机失败（§2.2.8 项目 9）：深度塌缩处单样本梯度 $\partial\mathrm{var}/\partial x\propto(x-\bar x)\to0$，降噪声无法补偿零梯度盆地 |
| 诊断统计 | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) `stats`：`z_std` / `cross_cos_sim` / `readout_cos` 等 | 批级 | 不参与反传，仅观测噪声大；非塌缩根因，但误导诊断（`token_ipr_img_raw_b2` 钉 0.9996 是测量假象） |

**非 batch 敏感（对照）**：
- **DSM score 匹配** [flow.py](file:///home/simon-ma/JEPA/model/flow.py) `denoising_score_loss`：逐样本加噪回归 $-\varepsilon/\sigma$，目标是解析的（不依赖批统计），$B=1$ 也有效。这是「目标固定 = 解析」优于「目标 = 批统计」的活例子。
- **score_anchor** [flow.py](file:///home/simon-ma/JEPA/model/flow.py) `score_anchor_loss`：把 $Z$ 推向固定 $\mathcal N(0,I)$（score $=-z$ 是解析锚），不依赖批统计、塌缩处逃逸梯度非零（`collapse_score_anchor_pos_of_ne_zero`）。**这是当前最稳健的反塌缩通道**；现由独立参数 `score_anchor_start` 控制（默认 0.0=全程开启，与课程阶段解耦），仅 score 头冷启动最初几步梯度尚弱（小非零初始化 $\mathcal N(0,0.02^2)$ 后几步内学到非零值，被 var 抵消，见 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) `curriculum_stage` 注释）。
- **冻结锚 $f_0$** [jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) `anchor_image/anchor_text`：`cls_readout` / `gram_anchor` 对照冻结初始化锚，固定外部参考，$B=1$ 也有效。
- **谱夹层** [psco.py](file:///home/simon-ma/JEPA/model/psco.py) `make_contractive_a`：逐样本对角系数，无批统计。

> **审计结论**：当前对小 batch 的补救（AC buffer / EMA var / centering 动量）都是**局部、单统计量、跨 step 不持久或持久但失效**的补丁。缺一个统一的、跨 step 持久的、覆盖所有批级统计量的累积记忆 $\bar M$。（精确到代码行的接入清单与重构优先级见 §2.2.14.12；$\bar M$ 如何恢复更新方向见 §2.2.14.9；记忆容量 / 遗忘 / 洪水界见 §2.2.14.10；模态自适应门控反馈见 §2.2.14.11。）

#### 2.2.14.2 补充：小 batch 无法独立估计的量清单（模型更新所需的"方向"）

用户指出梯度方向与反塌缩方向无法从单 batch 评估；补全完整清单（每项 = 一个需要 $\bar M$ 或固定外部锚的量）：

1. **真实梯度方向** $\nabla_\theta\mathcal L$：per-microbatch 梯度是高方差无偏估计。AdamW 的一阶 / 二阶矩已是一种**优化器层面的跨 step 累积记忆**（只存梯度的矩，不存数据），降低参数更新噪声——但它只作用于梯度，**不修正损失目标本身的统计估计偏差**（见下 3–6）。
2. **反塌缩的「健康参考方向」**：判断「是否塌缩」需要对照**数据分布的真实展布**，而非当前 batch 的展布——当前 batch 会随模型一起塌缩 ⇒ 参考方向消失（§2.2.8 项目 9「陈旧掩盖」的反面：不是历史掩盖当前，而是当前自身塌缩）。需固定外部锚（$f_0$ / $\mathcal N(0,I)$ / 长期慢记忆 $M_{\mathrm{slow}}$）。
3. **逐维二阶矩** $\sigma_j^2$（方差 / gauss）：$B=2$ 估计噪声 $\propto 1/B$，且深度塌缩处单样本梯度消失（9.5 边界）。
4. **协方差谱 / 样本 Gram 谱**（cov / IPR / GSP / 核谱势）：$B=2$ 秩亏 $\le2$，余维无约束；需跨 step 累积 Gram 才能满秩（$n\gg d$）。
5. **对比损失的负样本 / 两两对集合**（uniformity / InfoNCE）：$B(B-1)$ 对；$B=2$ 仅 1 对。需一个**表征队列 / bank** 提供更多对（MoCo 式），但 bank 必须保多样（见 §2.2.14.3 死路规避）。
6. **批均值 / centering**（DINO 中心）：$B=2$ 均值噪声大；需跨 step 动量均值（已有雏形，需纳入统一 $\bar M$）。
7. **分布匹配目标**（MMD / score / 核谱势）：估计「当前分布」需足够样本，目标分布最好是解析固定的（$\mathcal N(0,I)$）而非学习的。
8. **跨模态统计量级对齐**（§2.11 动机）：小 batch 下两模态各自的统计都不可靠，无法比较「谁更健康」；需 per-modality 的 $\bar M_m$ 在同一固定目标下各自评估。
9. **模态收敛 pace 的趋势诊断**：单 batch 看不出收敛 / 塌缩趋势；需跨 step 的稳定滑动统计（现有 TensorBoard `_ema` 曲线是观测层，需进入损失层）。

> 其中 1（Adam 矩）、6（DINO 中心动量）、9（TB 观测 EMA）已是**分散的记忆雏形**；$\bar M$ 的任务是把 2–8 统一到一个跨 step 持久、有损压缩、训练-推理分岔、per-modality 的记忆层。

#### 2.2.14.3 累积记忆 $\bar M$：设计方向

**存什么（有损压缩）。** 不存原始表征张量（会陈旧掩盖，§2.2.8 项目 9 死路），只存**充分统计量**：

$$\bar M_t^{(m)}=\bigl(n_t,\ \mu_t^{(m)}\in\mathbb R^d,\ C_t^{(m)}\in\mathbb R^{d\times d}\bigr),$$

其中 $n_t$ 为累积有效样本数，$\mu_t$ 为运行均值，$C_t$ 为运行协方差（或运行 Gram $G_t$，等价）。内存 $O(d^2)$，与数据量无关——**这就是有损压缩**：二阶矩是全分布的谱摘要（§2.2.13.4「谱是摘要」），丢掉高阶信息；高阶由 `score_anchor` / 核谱势（§2.2.13）补，二者职责分离（命题 M6 已证：`m6_second_order_full_rank_not_sufficient`，二阶满秩 $C=I$ 不蕴含分布非退化，见 §2.2.14.6）。$d$ 为潜空间维 / 对齐投影维，3B 档 $d=768$ ⇒ $C$ 约 2.4MB（fp32），可忽略。

**怎么更新（在线、GPU 友善）。** Welford 在线算法（§2.2.8 项目 5 已提出）：每来一个 microbatch $X\in\mathbb R^{B\times d}$，

$$\delta = \bar X_{\mathrm{cur}}-\mu,\qquad \mu' = \mu + \frac{B}{n+B}\delta,\qquad C' = C + X_c^\top X_c + \frac{nB}{n+B}\delta\delta^\top,$$

纯逐元素 / 一次 matmul（$X_c^\top X_c$，$O(B d^2)$，$B$ 小），无 `cat`、无大张量分配，bf16 友好；CPU 冒烟路径不变（三档同构）。这取代当前 AC buffer 的「Python list + `torch.cat`」（项目 5 的 GPU 优化注记）。

**矩阵 Gram 等价性（命题 M1d / `m1_matrix_gram`）。** 上式的 $d\times d$ 矩阵版必须独立证明其正确性，不能只凭标量版（`m1_batch_welford`）类推。设全集 $N=n_A+n_B$ 个样本 $x_k\in\mathbb R^d$ 划分为旧组 $A$（运行记忆，$n_A$ 个）与新组 $B$（当前 microbatch，$n_B$ 个），两组非空、不交、并为全集。各组中心化 Gram（未缩放协方差）与均值为

$$\mu_S=\tfrac1{|S|}\sum_{i\in S}x_i,\qquad C_S=\sum_{i\in S}(x_i-\mu_S)(x_i-\mu_S)^\top,\quad S\in\{A,B\},$$

合并均值 $\mu=\tfrac{n_A\mu_A+n_B\mu_B}{N}$，合并中心化 Gram $C=\sum_{k\in A\cup B}(x_k-\mu)(x_k-\mu)^\top$，记 $\delta=\mu_B-\mu_A$。则 **Chan / 并行 Welford 矩阵公式** 精确成立：

$$C=C_A+C_B+\frac{n_A n_B}{N}\,\delta\delta^\top. \tag{M1d}$$

这正是上式 $C'=C+X_c^\top X_c+\tfrac{nB}{n+B}\delta\delta^\top$ 的来源（取 $C_A\equiv C$、$C_B\equiv X_c^\top X_c$）。

*证明（外积中心平移 + 残差和为零向量，纯 $\mathbb R$ 代数）。* 对任意有限集 $S$ 与任意中心 $m$，外积展开

$$(x-\mu)(x-\mu)^\top=(x-m)(x-m)^\top+(x-m)(m-\mu)^\top+(m-\mu)(x-m)^\top+(m-\mu)(m-\mu)^\top.$$

取 $m=\mu_S$（$S$ 的均值），则 $\sum_{i\in S}(x_i-\mu_S)=0$（向量等式），求和后中间两项消失，得中心平移恒等式

$$\sum_{i\in S}(x_i-\mu)(x_i-\mu)^\top=\sum_{i\in S}(x_i-\mu_S)(x_i-\mu_S)^\top+|S|\,(\mu_S-\mu)(\mu_S-\mu)^\top. \tag{★}$$

分别对 $S=A$（$\mu_S=\mu_A$）与 $S=B$（$\mu_S=\mu_B$）应用 (★) 后相加；合并均值偏移化简 $\mu_A-\mu=-\tfrac{n_B}{N}\delta$、$\mu_B-\mu=\tfrac{n_A}{N}\delta$，代入得

$$n_A(\mu_A-\mu)(\mu_A-\mu)^\top+n_B(\mu_B-\mu)(\mu_B-\mu)^\top=\frac{n_A n_B(n_A+n_B)}{N^2}\delta\delta^\top=\frac{n_A n_B}{N}\delta\delta^\top,$$

即 (M1d)。逐元素看：(★) 的 $(p,q)$ 元是标量交叉中心矩的分组分解，$p=q$ 时退化为标量方差的中心平移（`sum_sq_shift_center` / `law_total_variance` 的内核），故 M1d 是 `m1_batch_welford` 的双线性推广，标量版是其对角特例。前提仅需 $A,B$ 非空（$n_A,n_B>0\Rightarrow N\neq0$），不引入量化或离散瓶颈，保持 $Z$ 连续契约。

**梯度语义（关键）。** 与 BatchNorm / 现有 AC buffer 同语义：**统计量跨样本共享、梯度只回传当前样本的贡献**——$\bar M$ 的历史部分 `detach`，当前 microbatch 对 $\mu,C$ 的贡献带梯度。这保证 $\bar M$ 不破坏反传（命题 M2 已证：`m2_grad_wrt_mB2` / `m2_grad_wrt_mB`，推广 `AcBufferH.law_total_variance` 到跨 step）。

**长短期分层（双时间常数）。** 单一 $\bar M$ 会在「及时发现塌缩」（要快）与「抗单 batch 噪声」（要慢）之间矛盾。维护两份：

- $\bar M_{\mathrm{fast}}^{(m)}$：$\alpha_{\mathrm{fast}}$ 大（如 0.2），跟踪当前分布，用于及时检测塌缩触发逃逸；
- $\bar M_{\mathrm{slow}}^{(m)}$：$\alpha_{\mathrm{slow}}$ 小（如 0.01），稳定参考，抗噪声。

但二者都会**随模型塌缩而下降**（记忆跟踪当前分布），所以慢记忆不能单独充当健康锚——必须叠加**固定外部锚**（$f_0$ / $\mathcal N(0,I)$），目标 $\tau=1$ 固定，**绝不做自适应目标**（§2.2.8 项目 8 死路：$\sigma^*=\mathrm{EMA}(\sigma)$ 恒零）。$\bar M$ 只负责「降低估计噪声、补回满秩」，逃逸力来自固定目标 + 非消失梯度项（`align_var` relu hinge / `readout_unif` / `score_anchor` / 冻结锚）。

##### 双时间常数分离的数学根基（命题 DS，已 Lean 形式化）

长短期分层不是经验旋钮，而是**两个目标对 $\alpha$ 的偏好严格相反的帕累托解耦**。设 $0<\alpha_s<\alpha_f\leq 1$（慢 / 快），记 $r_f=1-\alpha_f$、$r_s=1-\alpha_s$，则 $0\leq r_f<r_s<1$。两个 EMA 同初值、同观测，仅系数不同。

**阶跃响应闭式（DS 引理）。** 观测在 $t<N$ 恒为 $a$、$t\geq N$ 恒为 $b$，两 EMA 初值均为 $a$（已跟踪旧分布到稳态）。对 $t\geq N$ 归纳得

$$v_\alpha(t)=b+(1-\alpha)^{t-N}(a-b). \tag{DS-step}$$

（$t=N$ 取 $a$；递推 $v_\alpha(t+1)=\alpha b+(1-\alpha)v_\alpha(t)$，代入化简用 $1-(1-\alpha)=\alpha$。）这是 `m3_tendsto_eventually_const` 的有限步精确补全：不仅极限趋 $b$，而且收敛速度由 $(1-\alpha)^{t-N}$ 显式给出。

**DS-1（漂移可分性 / `dual_scale_step_diff`）。** 快慢 EMA 的差

$$\Delta(t):=v_f(t)-v_s(t)=(a-b)\bigl(r_f^{\,t-N}-r_s^{\,t-N}\bigr). \tag{DS-1}$$

幂 $k\mapsto r^k$ 在 $r\geq 0$ 上严格递增，$k=t-N\geq 1$ 时 $r_f^k<r_s^k$，故：

- 塌缩 $b<a$（$a-b>0$）：$\Delta(t)<0$ 对所有 $t>N$ **严格**成立，$\Delta(N)=0$；
- 回升 $b>a$：$\Delta(t)>0$。

即 $\Delta=v_f-v_s$ 是**分布漂移方向的实时自参照信号**：快记忆已跟随、慢记忆未跟上，差值符号指示漂移方向与强度；$t=N$ 恰为 0 标记漂移起点。单一 EMA 无此自参照差信号——这正是双常数的信息增益。

**DS-2（无漂移时收敛一致 / `dual_scale_no_drift_tendsto_zero`）。** 若观测最终恒为 $c$，则 $v_f(t),v_s(t)\to c$（各由 `m3_tendsto_eventually_const`），故 $\Delta(t)\to 0$。平稳期漂移信号自动消失，不产生虚假报警；与 DS-1 合起来即「有漂移则分离、无漂移则趋同」，精确刻画双记忆的工作区间。

**DS-3（双常数的必要性：响应速度 vs 平滑性不可兼得）。** 两个目标对 $\alpha$ 单调方向相反：

1. **检测速度**（`detection_decreasing_in_alpha`）：阶跃 $a\to b$（$b<a$），任意固定偏移 $k\geq 1$，由 (DS-step) $v_\alpha(N+k)=b+r^k(a-b)$ 对 $r$ 严格递增、$r$ 对 $\alpha$ 严格递减，故 $v_\alpha(N+k)$ 对 $\alpha$ **严格递减**——$\alpha$ 越大下降越快，检测越及时。
2. **平滑性**（`impulse_peak_increasing`）：在稳态 $b$ 上叠加单步脉冲 $x_N=b+\delta$（$\delta>0$，模拟单 microbatch 噪声尖峰），其余为 $b$、初值 $b$。残余

$$v_\alpha(N+k)-b=\alpha\delta\,r^{k-1}\quad(k\geq 1), \tag{DS-impulse}$$

峰值（$k=1$）为 $\alpha\delta$，对 $\alpha$ **严格递增**——$\alpha$ 越大对单 batch 噪声的响应越大，越不平滑。

检测速度偏好大 $\alpha$，平滑性偏好小 $\alpha$，二者对 $\alpha$ 的偏好**严格相反**。故对任意单一 $\alpha_0\in(0,1)$，取 $\alpha_f>\alpha_0$ 检测严格更快、取 $\alpha_s<\alpha_0$ 平滑性严格更好（`exists_separated_alphas`（只证明可分离快慢常数；“不存在同时最优的单一 α”是文字推论，不是该 theorem 的完整类型））——**不存在同时最优的单一 $\alpha$**。$\bar M_{\mathrm{fast}}$ 负责检测塌缩触发逃逸、$\bar M_{\mathrm{slow}}$ 负责稳定参考抗单 batch 噪声，正是这一权衡的帕累托解耦。

**与 M3 的关系（不替代）。** DS 解释「为何要两个时间常数」，M3 保证「两个都随模型下降时仍不被陈旧掩盖」（因目标 $\tau$ 固定）。二者叠加固定外部锚才构成完整反塌缩；DS 不替代 M3，也不把 $\bar M_{\mathrm{slow}}$ 误当健康锚。前提 $\alpha_s,\alpha_f\in(0,1]$ 不引入量化 / 离散瓶颈，保持 $Z$ 连续契约；GPU 上两个 EMA 并行 elementwise，无额外串行代价，三档同构。

**不重复已证死路（显式规避清单）。**

| 死路 | 根因 | $\bar M$ 如何规避 |
|---|---|---|
| 持久环形 AC buffer（项目 9） | detach 历史投影渐塌缩态，拼接后统计「看起来健康」，逃逸不触发（陈旧掩盖） | 不存历史原始张量，只存充分统计量 + **固定目标** $\tau=1$；塌缩时 $\bar M$ 下降但损失 $(\bar M-\tau)^2$ 上升触发逃逸（命题 M3 已证：`m3b_no_stale_masking` / `m3c_steady_loss_pos`——下降过程中损失不被掩盖为 0） |
| 自适应目标 $\sigma^*=\mathrm{EMA}(\sigma)$（项目 8） | 目标跟踪当前 ⇒ 损失恒 0、处处导数 0 | 目标固定 $\tau=1$，EMA 只作用于**估计量**（§2.2.8 项目 9 已做的区分） |
| EMA 方差 3B 失败（项目 9） | 深度塌缩处单样本梯度 $\partial\mathrm{var}/\partial x\to0$ | $\bar M$ 降噪声不解决零梯度盆地；**逃逸必须来自非消失项**（`readout_unif` 两点严格下降 / `score_anchor` / 冻结锚），$\bar M$ 只增强 `cov` / `gauss` 的估计可靠性，不替代逃逸（同 9.5 边界声明） |
| 冻结参考集 frozenref（项目 10） | 参考集取自 fresh-init 塌缩态，拉当前向塌缩 | 健康锚用**解析固定目标** $\mathcal N(0,I)$（`score_anchor`）或已验证有效的冻结锚 $f_0$（`cls_readout`/`gram_anchor`），不用未训练模型的输出 |
| 增大 batch 当唯一解 | AGENTS.md 小 batch 规则禁止 | $\bar M$ 是「小 batch 下的统计等价」，不是「换大 batch」 |

#### 2.2.14.4 训练-推理分岔：$\bar M$ 只在训练路径激活

§2.6.1 命题 E1/E2 已证：推理路径关闭有损压缩可使推理 batch-invariant。同一原则推广到 $\bar M$：

- **训练前向**：`model.training` 时读 / 写 $\bar M$，反塌缩损失在 $\bar M$ 上估计；
- **推理前向**：`eval()` / `torch.no_grad()` 时 $\bar M$ 分支旁路（恒等），推理表征不依赖任何批内 / 历史统计 ⇒ batch-invariant，增量部署可靠。

这正是用户指出的「推理时记忆特性可能并不需要，架构在某些分支上天然分岔」。**分岔点是 $\bar M$ 分支**：编码器主干 / 解码器 / 对齐头共享，$\bar M$ 只挂在反塌缩统计估计这一条训练专属侧支上。命题 M4 已证（`m4_loss_indep_of_switch` / `m4_global_min_invariant` / `m4_kkt_invariant_under_mbar_switch` / `m4_inference_batch_invariant`：推广 `InferenceCompress.kkt_invariant_under_inference_switch`，$\bar M$ 推理开关不改变训练最优解与 $Z$ 连续契约，无 sorry / 无新增公理，lake build 通过）。

#### 2.2.14.5 模态自适应：per-modality $\bar M_m$ + 门控

历次训练已观察到 text 与 image 的收敛 / 反塌缩特性完全不同（§2.4 率失真地板不对称：文本 $D^\star>0$、图像可近无损；§2.11 前端信噪比差几个数量级；§2.2.8 项目 11 实测 image query 不动而 text 已转完）。因此 $\bar M$ 必须 **per-modality**：

$$\bar M_t=\{\bar M_t^{(I)},\ \bar M_t^{(T)}\},$$

各自独立维护 $\mu_m,C_m$，但**共享固定目标 $\tau=1$**（各向同性单位方差，构造上满秩）。允许 per-modality 反塌缩门控 $\lambda_m(t)$ 调整逃逸力度（image 是 PAC 锚模态时需更强逃逸，§2.2.8 项目 11/12 的实测），但正门控不破坏联合反塌缩（命题 M5 已证：`m5_family_zero_iff` / `m5_family_excludes_collapse` / `m5_gating_preserves_escape_direction`，把 `AsymmetricEscapeWeighting.joint_asymmetric_*` 从两模态推广到任意有限模态族，无 sorry / 无新增公理，lake build 通过）。

更彻底的模态自适应（共享低维统计摘要 $\hat W$，§2.11 方向 D）已归档且代码移除；$\bar M_m$ 是更保守的第一步——只把统计估计从「批级」搬到「跨 step 记忆」，不改动编码器主干结构，风险低于 $\hat W$。若 $\bar M_m$ 验证后模态 pace 仍不对齐，再评估是否复活 §2.11 的序列级摘要方案（其「序列级而非批级，$B=1$ 稳定」的洞察与 $\bar M$ 一致、可叠加）。

#### 2.2.14.6 Lean 形式化门禁（落地前必须通过，缺一不可）

按 AGENTS.md「先数学推导 + Lean 验证，否定即停止」：

1. **命题 M1（Welford 等价性）**：在线递推得到的 $\mu_t,C_t$ 与全量 batch 拼接后直接计算的均值 / 协方差逐元素相等（有限步归纳，纯 $\mathbb R$ 代数）。**标量核** ✅ 已证（`m1_mean_eq` / `m1_m2_eq` / `m1_batch_welford`）；**$d\times d$ 矩阵 Gram（M1d / `m1_matrix_gram`）** ✅ 已证（推导见 §2.2.14.3，无 sorry / 无新增公理，lake build 通过）。
2. **命题 M2（梯度局部性）**：$\bar M$ 历史部分 `detach` 时，损失对当前 microbatch 参数的梯度等于「当前样本贡献的梯度」，与 BatchNorm / AC buffer 同语义（推广 `AcBufferH.law_total_variance` 到跨 step、任意窗口）。✅ 已证（`m2_grad_wrt_mB2` / `m2_grad_wrt_mB`，无 sorry / 无新增公理）。
3. **命题 M3（固定目标下塌缩可分，不陈旧掩盖）**：目标 $\tau=1$ 固定、$\bar M$ 用 EMA / Welford 跟踪当前分布时，存在塌缩观测序列使损失 $>0$（推广 `EmaVarianceEstimator.fixed_target_nonzero`）；且需界定「$\bar M$ 下降过程中损失不恒为 0」的条件——这是规避项目 9 陈旧掩盖的核心。✅ 已证（`m3a_collapse_stays_collapsed` / `m3a_collapse_loss_pos` / `m3_stays_below` / `m3b_no_stale_masking` / `m3_tendsto_eventually_const` / `m3c_steady_loss_pos`，无 sorry / 无新增公理）——「$\bar M$ 方向作废」的生死条件已通过，$\bar M$ 不会把塌缩伪装成已达目标。
4. **命题 M4（训练-推理分岔不变性）**：推理旁路 $\bar M$ 不改变训练最优解、不破坏 $Z$ 连续（推广 `InferenceCompress.kkt_invariant_under_inference_switch` 与 E3）。✅ 已证（`m4_loss_indep_of_switch` / `m4_global_min_invariant` / `m4_kkt_invariant_under_mbar_switch` / `m4_inference_batch_invariant`，无 sorry / 无新增公理，lake build 通过）。
5. **命题 M5（per-modality 正门控保持反塌缩）**：$\lambda_m>0$ 缩放模态 $m$ 的逃逸项不破坏联合零损失集与单侧塌缩排除（推广 `AsymmetricEscapeWeighting.joint_asymmetric_*`）。✅ 已证（`m5_family_zero_iff` / `m5_family_excludes_collapse` / `m5_gating_preserves_escape_direction`，无 sorry / 无新增公理，lake build 通过）。
6. **命题 M6（二阶记忆与高阶通道的职责分离）**：$\bar M$ 只提供二阶谱摘要，高阶塌缩（二阶矩健康但高阶退化）由 `score_anchor` / 核谱势负责——形式化「二阶满秩不蕴含分布非退化」的 witness（`m6_isotropic_mbar_loss_zero` / `m6_second_order_full_rank_not_sufficient`，与 §2.2.13.4 的 witness 同构，复用 `GeneralizedSpectralAntiCollapse.witnessIsoNonGaussian`，无 sorry / 无新增公理，lake build 通过），确保不把 $\bar M$ 误当完备反塌缩。
7. **命题 DS（双时间常数分离的数学根基）**：$\bar M$ 取 fast/slow 两路 EMA（$\alpha_f>\alpha_s$）检测漂移，其必要性与行为须可形式化——阶跃响应闭式 $v_\alpha(t)=b+(1-\alpha)^{t-N}(a-b)$（`step_ema_closed_form`）；快慢差 $\Delta(t)=(a-b)\bigl((1-\alpha_f)^{t-N}-(1-\alpha_s)^{t-N}\bigr)$，塌缩方向 $b<a$ 时 $\Delta(t)<0$ 严格（`dual_scale_step_diff` / `dual_scale_collapse_diff_neg`）；观测最终常值时 $\Delta\to0$，不产生永久漂移误报（`dual_scale_no_drift_tendsto_zero`）；检测速度对 $\alpha$ 严格递增、稳态噪声增益对 $\alpha$ 严格递增，故不存在单一 $\alpha$ 同时最优——两时间常数必要（`detection_decreasing_in_alpha` / `noise_gain_strictly_increasing` / `exists_separated_alphas`；推导见 §2.2.14.3）。✅ 已证（[`AntiCollapse/SecondOrder/DualTimeScale.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/DualTimeScale.lean)，无 sorry / 无新增公理，lake build 通过）；DS 不替代 M3：DS 解释「为何要两个常数」，M3 保证「两路下降时仍不被陈旧掩盖」。

**诚实边界（写在门禁前）**：M3 是整个方向的生死命题。§2.2.8 项目 9 已证明「单样本梯度在深度塌缩处恒零」是规模化失败模式——$\bar M$ 若只能降噪声而不能提供非消失逃逸，则在 3B 上会重蹈 EMA 覆辙。因此 $\bar M$ 的落地**必须与「前移非消失逃逸通道」（`readout_unif` / `score_anchor` 前移到 readout / 冻结锚）捆绑验证**，不能单独上 $\bar M$。tiny 探针先验，3B 真机 A/B，任一档失败即按规则 3 停止。

#### 2.2.14.7 GPU 友善与三档同构

- $\bar M$ 是 $[d]$ 均值 + $[d,d]$ 协方差 + 标量计数，每步一次 Welford elementwise 更新 + 一次 $X_c^\top X_c$ matmul（$B$ 小），无串行瓶颈、可向量化、bf16 友好。
- tiny / small / 3B 共用同一实现；$d$ 随 preset 伸缩，内存 $O(d^2)$ 可忽略（768 维 ~2.4MB）。
- CPU 冒烟路径：Welford 纯 PyTorch 逐元素，无 GPU-only 依赖；三档同构（AGENTS.md 规模规则）。
- 不引入量化 / 离散瓶颈（均值、协方差、平方损失均连续），满足 §2.6 的 $Z$ 连续契约（命题 M4 已核对：`m4_inference_batch_invariant`）。

#### 2.2.14.8 替代训练记忆压缩方向的推理验证（A / C / D）

> **【实现状态 · 部分落地】** 本节是 M1–M6 之后对「训练记忆压缩是否有别的设计方向」的**推理验证**：先用数学推导 + Lean 形式化验证 A / C / D 三个方向是否成立、是否满足仓库契约（AGENTS.md「先数学推导 + Lean 验证，否定即停止」），再决定是否落地。**方向 A 已落地**（见下「实现状态」块：M̄ 扩展携带边际 M3/M4，align 空间接入 `higher_order` 损失，默认 `higher_order_weight=0` 逐字等价旧行为）；方向 C / D 仍为推理验证、未落地。方向 E（MoCo 式 target 表征队列）预期重蹈项目 9「陈旧掩盖」死路，已排除（见 §2.2.14.2 规避清单与下文 E 说明），不进入 Lean。
>
> **状态**：推导完成，Lean 形式化见 [`AntiCollapse/SecondOrder/CumulativeMemory.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/CumulativeMemory.lean)（namespace `CumulativeMemory`，M1–M6 + A–D）与 [`AntiCollapse/SecondOrder/AllOrdersMoment.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/AllOrdersMoment.lean)（方向 A+ 的全阶推广，在 A–D 之后）。✅ 已证（无 sorry / 无新增公理，lake build 全绿）。

M6（`m6_second_order_full_rank_not_sufficient`）刚证：二阶满秩 $C=I$ 不蕴含分布非退化——$\bar M$ 的二阶摘要有缺口。本节验证三个不破坏仓库契约（$Z$ 连续、小 batch 友善、GPU 友善、反塌缩可证）的替代 / 增强方向。

**共同前提（每条命题均核对）**：
- **$Z$ 连续**（§2.6 契约 / 命题 1）：不引入量化、离散码本或硬路由；所有统计量与损失关于 $z$ 连续。
- **小 batch 友善**：在线递推每步 $O(d)$，$B=1/2$ 可跑，不依赖大 batch 统计量。
- **反塌缩可证**：损失非负、零集明确、单侧塌缩检出；不重蹈项目 9 陈旧掩盖。
- **GPU 友善**：逐元素 / 向量化，走 SDPA / elementwise，无串行瓶颈。
- **三档同构**：同一套定义靠 config 伸缩（tiny / small / 0.3B–7B）。

---

##### 方向 A：边际高阶在线累积量（补 M6 缺口）

把 Welford 在线等价从二阶矩推广到三阶 / 四阶**边际**中心矩（Pébay 2008 在线累积量公式），使 $\bar M$ 能携带边际偏度 / 峰度信息，直接闭合 M6 暴露的「$C=I$ 但高阶退化」缺口。

> **【实现状态 · 已落地】** 方向 A 已接入代码（默认 `higher_order_weight=0` = 逐字等价旧行为，向后兼容；M̄ 始终累积 M3/M4，weight 只控制是否取用）：
> - **`model/cumulative_memory.py`**：`aggregate` 返回五元组 $(n,\mu,C,M3,M4)$（M3/M4 为边际未缩放中心矩求和 $[D]$，$O(Nd)$，与 $C$ 的 matmul 比可忽略，始终计算）；新增 `chan_merge_higher`（A2 Pébay 批合并到四阶，调用方负责历史侧 detach）、`_ema_merge_higher`（两侧矩预缩放 $w_a/\alpha$ 后走精确 Pébay，与二阶 `_ema_merge` 同口径）、`higher_order_from_moments(n,M4)=\mathrm{mean}_j(M4_j/n-3)^2$；M̄ 四尺度（window/ema_fast/ema_slow/calib）各存 `{scale}_M3`/`{scale}_M4` $[D]$ 零张量（与二阶 `_ensure` 同结构，用独立 `_slot_higher`/`_set_slot_higher` 与旧三元组 `_slot` 分离，`query_ema`/`health_diagnostics` 零修改）；`observe`/`_commit_window`/`_commit_ema`/`set_calibration`（M3/M4 缺省置零，因无法由 $(n,\mu,C)$ 恢复，§2.2.13.5）/`reset_window`/`load_state_dict`（旧 ckpt 缺键补零，冷启动等价）/`merge_for_ddp`（M3/M4 为求和量，直接 `all_reduce` 求和，与 $C$ 同口径）同步。
> - **`training/losses.py`**：align 空间在 `escape_loss` 分支后加 `if _higher_w > 0.0`，复用 observe 已返回的 `M4_i`/`M4_t` 计算 `higher_order_from_moments`，经 `adapt_avg` 跨模态组合（与 spectral 同口径），total 加 `_higher_w · align_higher`，parts 日志记 `align_higher`；其余 10 处 observe 三元组解包改五元组（丢弃 M3/M4）。
> - **配置 / CLI**：`model/config.py` 加 `higher_order_weight: float = 0.0`；`training/train.py` 加 `--higher-order-weight`（`build_config` fresh 路径 + resume allowlist 双路径覆盖）。
> - **口径选择（mean vs sum）**：实现用 $\mathrm{mean}_j$（除以 $d$），与 `gauss`/`cov`/`spectral`/`escape` 同口径，便于调参；Lean A3/A4 证的是 $\sum_j$，二者仅差正因子 $1/d$，非负性、零集、严格正性在正缩放下逐字保持，A4 结论不变。三阶只递推备用、不进损失（与 M6 witness 对称 ⇒ 边际偏度恒 0 绑定，见下文档决策 1）。
> - **梯度局部性**：`observe` 历史侧（calib⊕window）全 detach，当前 $x$ 带梯度 ⇒ M3/M4 梯度只回传当前 microbatch（M2 高阶，Lean `mk_aggregate_invariance`）。
> - **数值验证**：Pébay 在线累积 / 合并 vs 全量直接计算逐元素吻合（fp32 误差 $\sim10^{-4}$）；M6 witness 上二阶损失 $=0$、高阶损失 $=1.0$（精确闭合缺口）；tiny 冒烟 weight=0 逐字等价旧行为、weight=0.5 高阶项生效且 loss 下降不崩。

**为什么只做边际**：满三阶累积量张量 $O(d^3)$，$d=768$ 时 ≈ 450MB（fp32），违反显存 / 规模契约；故 A 只存**边际**三阶 / 四阶矩（每维标量，$O(d)$），放弃跨维三阶结构。这是诚实的信息边界，在 math.md 显式标注，不假装完备。

设观测序列 $x:\mathbb N\to\mathbb R$（标量核，逐维独立）。直接（全量）矩：
$$M3_n^{\mathrm{dir}}=\sum_{k<n}(x_k-\bar x_n)^3,\qquad M4_n^{\mathrm{dir}}=\sum_{k<n}(x_k-\bar x_n)^4,\qquad \bar x_n=\tfrac1n\sum_{k<n}x_k.$$

在线（Pébay 单样本）递推（$N=n+1$，$\delta=x_n-\mu_n$）：
$$\mu_{n+1}=\mu_n+\delta/N,\tag{A-μ}$$
$$M3_{n+1}=M3_n-\frac{3\delta}{N}M2_n+\frac{\delta^3\,n(n-1)}{N^2},\tag{A-M3}$$
$$M4_{n+1}=M4_n-\frac{4\delta}{N}M3_n+\frac{6\delta^2}{N^2}M2_n+\frac{\delta^4\,n(n^2-n+1)}{N^3}.\tag{A-M4}$$

**命题 A1（在线高阶矩 = 全量直接计算）**：Pébay 递推得到的 $M3_n,M4_n$ 与全量直接计算逐元素相等（有限步归纳，纯 $\mathbb R$ 代数，推广 `m1_m2_eq`）。核心是把 `sum_sq_shift_center` 推广到三次 / 四次幂的中心平移恒等式。Lean：`a1_m3_eq` / `a1_m4_eq`（+ 引理 `sum_cube_shift_center` / `sum_fourth_shift_center`）。

**前提**：仅需 $n\ge 0$；$n=0$ 时实除法 $0/0=0$ 与递推初值一致（同 M1）。不量化、保 $Z$ 连续；$B=1$ 每步 $O(d)$，GPU 逐元素。

**命题 A2（批组合 / Chan 公式推广到高阶）**：把全集分成旧组 $s_1$（运行记忆）与新组 $s_2$（当前 microbatch，$B=2$ 也精确），合并未缩放中心矩可用块间均值差 $\delta=\mu_1-\mu_2$ 与各自 $M2/M3/M4$ 精确表达（Pébay 并行公式），推广 `m1_batch_welford` / `m1_bilinear_law_total`。这是「跨 step 累积记忆精确合并一个 microbatch」的根基——增量训练时不必逐样本推进。Lean：`a2_m3_batch_welford` / `a2_m4_batch_welford`（+ `m3On` / `m4On` 定义）。

$M3$ 合并：$M3=M3_1+M3_2+\frac{3\delta}{N}(c_2 M2_1-c_1 M2_2)+\frac{\delta^3 c_1 c_2(c_2-c_1)}{N^2}$，$N=c_1+c_2$。
$M4$ 合并：$M4=M4_1+M4_2+\frac{4\delta}{N}(c_2 M3_1-c_1 M3_2)+\frac{6\delta^2}{N^2}(c_2^2 M2_1+c_1^2 M2_2)+\frac{\delta^4 c_1 c_2(c_1^2-c_1 c_2+c_2^2)}{N^3}$。

**命题 A3（高阶损失闭合 M6 缺口）**：定义边际高阶损失 `higherOrderLoss` $=\sum_j(m4_j-3)^2$（即 `GeneralizedSpectralAntiCollapse.kurtosisResidual`，边际四阶矩对高斯目标 3 的残差平方和）。在 M6 的 witness（$d=2,n=4$ 的 $(\pm\sqrt2,0),(0,\pm\sqrt2)$）上，二阶损失 `mbarSecondOrderLoss` $=0$（`m6_isotropic_mbar_loss_zero`）但高阶残差 $>0$（`witness_kurtosis_pos`）⇒ 叠加高阶项后联合损失 $>0$，而二阶单独为 0——**A 方向确能检测 M6 witness 暴露的退化**。Lean：`a3_higher_loss_closes_m6_gap` / `a3_joint_loss_pos_on_witness`。

**命题 A4（不破坏 M3 / M5 契约）**：高阶损失非负（平方和，`kurtosisResidual_nonneg`）、零集 $=\{\forall j,\,m4_j=3\}$。作为 M5 有限族中的一项加入：有限个非负项之和 $=0\iff$ 每项 $=0$（`a4_family_zero_iff`，`Finset.sum_eq_zero_iff_of_nonneg`）；任一项严格正 ⇒ 和严格正（`a4_family_pos_if_one_pos`，`single_le_sum`）。故叠加高阶项**只加强**检测，不改变二阶项已有的联合零集与单侧塌缩检出（M3 / M5 逐字成立）。

**诚实边界（A）**：边际高阶矩只约束每维边际形状，不约束跨维联合分布（copula）；仍可能存在「边际高阶健康、跨维高阶退化」的塌缩，由核谱势 / `score_anchor`（全分布匹配）负责——与 M6 的职责分离一致，A 只是把 $\bar M$ 的表达力从二阶提到边际高阶，不宣称完备。

---

##### 方向 A+：全阶推广（任意阶 $k$）与 M2 高阶凭据

> **【实现状态 · 已验证，未落地】** A 只把在线递推证到三阶 / 四阶，且上一轮审计指出 **M2 的高阶推广（高阶损失梯度局部性）是唯一未形式化的缺口**（M1/M3/M4/M5/M6/DS 在高阶外推下自动成立）。A+ 用一条「任意阶」的统一证明把 A 的全部结论推广到 $k\in\mathbb N$，并用**聚合不变性**补上 M2 高阶缺口。Lean 见 [`AntiCollapse/SecondOrder/AllOrdersMoment.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/AllOrdersMoment.lean)（namespace 顶层，在 M1–M6 / A–D 之后）。✅ 已证（无 sorry / 无新增公理）。

**核心思想**：不再逐阶（$k=2,3,4$）重复二项式展开与归纳，而是对**任意** $k$ 一次性证明。这比「再加几阶」更干净——它说明 Pébay 在线矩的正确性是**阶无关**的，任意阶边际矩都能精确在线累积与精确批组合。

设标量核序列 $x:\mathbb N\to\mathbb R$，记直接（全量）$k$ 阶中心矩 $M_k^{\mathrm{dir}}(n)=\sum_{i<n}(x_i-\bar x_n)^k$，在线递推矩 $M_k^{\mathrm{w}}(n)$（Pébay 单样本公式，推广 (A-M3)/(A-M4) 到任意 $k$）。

**命题 A+1（全阶中心平移）**：对任意 $k$、任意旧中心 $m$ 与新中心 $m'$，
$$\sum_{i<n}(x_i-m')^k=\sum_{j=0}^{k}\binom{k}{j}(m-m')^{k-j}\sum_{i<n}(x_i-m)^j.$$
这是二项式定理对求和的分配，是 `sum_sq_shift_center` / `sum_cube_shift_center` / `sum_fourth_shift_center` 的统一推广。Lean：`sum_pow_shift_center`。**前提**：纯 $\mathbb R$ 代数，$k=0$ 时两端均为 $n$（零次幂），无除零；保 $Z$ 连续。

**命题 A+2（全阶在线等价，任意 $k,n$）**：Pébay 在线递推对任意阶都等于全量直接计算——$M_k^{\mathrm{w}}(n)=M_k^{\mathrm{dir}}(n)$，$\forall k,n\in\mathbb N$。归纳 $n$，每步把「新样本加入、均值移动」对所有低阶矩的影响用 A+1 的中心平移一次性吸收，是 `m1_m2_eq` / `a1_m3_eq` / `a1_m4_eq` 的统一推广。Lean：`mk_eq`（$k=2,3,4$ 实例 `mk_eq_inst2/3/4` 链接回已有定理）。**前提**：仅 $n\ge 0$，$n=0$ 时 $0/0=0$ 与初值一致（同 M1/A1）；不量化、保 $Z$ 连续；$B=1$ 每步 $O(k\cdot d)$，GPU 逐元素。

**命题 A+3（全阶批组合 / Chan 公式，任意 $k$）**：把全集分成旧块 $s_1$（运行记忆）与新块 $s_2$（当前 microbatch，$B=2$ 也精确），合并 $k$ 阶中心矩
$$M_k(s_1\cup s_2)=\sum_{j=0}^{k}\binom{k}{j}\!\left[\sum_{i\in s_1}(x_i-\mu)^{k-j}\!\!\sum_{i\in s_1}(x_i-\mu_1)^j+\sum_{i\in s_2}(x_i-\mu)^{k-j}\!\!\sum_{i\in s_2}(x_i-\mu_2)^j\right]$$
（$\mu$ 为合并均值，$\mu_{1,2}$ 为块均值），**右端只含块聚合量**（块基数、块均值、块各阶中心矩），不含原始样本——即增量训练时「用旧块聚合量 + 当前 microbatch 聚合量精确重建合并矩」对任意阶成立。这是 `a2_m3_batch_welford` / `a2_m4_batch_welford` 的统一推广，$k=3,4$ 展开即得 A2 的显式 Pébay 并行公式。Lean：`mk_batch_decompose`（定义在有限集上的 `mkOn`，$k=2,3,4$ 实例 `mkOn_eq_m2On/m3On/m4On`）。

**命题 A+4（M2 高阶推广：聚合不变性，任意阶）——补上 M2 缺口**：M2 在 $k=2$ 已证梯度局部性（`m2_grad_wrt_mB2`：新样本只经聚合量进入旧块二阶损失的梯度）。高阶推广此前未形式化。A+4 用更干净的**聚合不变性**刻画（避免逐阶重复冗长导数推导）：对任意阶 $k$，若扰动旧块 $s_1$ 内的样本但**保持旧块的所有阶聚合量不变**（均值 $\mu_1$ 与各阶中心矩 $M_j(s_1)$，$j\le k$ 均不变），则合并矩 $M_k(s_1\cup s_2)$ 不变——即旧样本对合并矩的影响**完全经由**旧块聚合量中介，新块样本无法通过旧样本的个体取值绕过聚合量。这正是「增量训练中旧样本不再逐样本回传、只通过累积聚合量影响损失梯度」的代数本质，对任意阶成立。Lean：`mk_aggregate_invariance`。

**前提（A+ 全部核对）**：$Z$ 连续（矩与损失关于 $z$ 连续，无量化）✅；小 batch（A+2/A+3 对 $B=1/2$ 精确成立，不依赖大 batch 统计量）✅；反塌缩可证（A+4 是 M2 的高阶推广，不改变 A3/A4 的零集与检出）✅；GPU 友善（逐元素 / 向量化，$k$ 固定时是有限维逐元素运算）✅；三档同构（同一套定义靠 config 伸缩，$k$ 是配置参数）✅。

**两处文档决策（锁定，不与代码脱节）**：

1. **偏度（三阶）只做递推备用、不进损失**：A 已证三阶在线递推（`a1_m3_eq`）与批组合（`a2_m3_batch_welford`），A+ 更把它推广到任意阶；但 `higherOrderLoss` $=\sum_j(m4_j-3)^2$（= `GeneralizedSpectralAntiCollapse.kurtosisResidual`）**只含四阶**，三阶不进入。原因与 M6 witness 的对称性直接绑定：M6 的 witness 为 $(\pm\sqrt2,0),(0,\pm\sqrt2)$，每维边际分布关于均值**对称** ⇒ 边际偏度（三阶中心矩 / 标准差³）恒为 $0$，对该退化**无检测力**；而四阶峰度残差 $>0$（A3，`witness_kurtosis_pos`）有检测力。故三阶递推仅作为数学与 Lean 中的备用 / 未来扩展保留，不进入当前损失。这不是遗漏，是与 M6 witness 对称性绑定的诚实决策。
2. **边际 vs 联合职责边界（A 上线后不能关闭 B）**：A / A+ 只检测**边际**退化（每维形状）。跨维度联合退化（copula 高阶结构）由**已实现的 `score_anchor` 与已形式化待落地的核谱势**（全分布匹配，方向 B）兜底。A+ 上线后**不得关闭方向 B**——两者职责正交：A 补边际高阶缺口（M6），B 保跨维联合；缺一不可。这与 M6 的职责分离一致，A+ 只是把 $\bar M$ 边际表达力提到任意阶，不宣称完备、不替代 B。

---

##### 方向 C：多尺度时间常数记忆（$\bar M$ 的自然增强）

$\bar M$ 已有 fast / slow 双 EMA（§2.2.14.3）。C 把它推广成**尺度空间**：一组 $\alpha_k\in[0,1]$（如 $\{0.5,0.1,0.01,0.001\}$），每尺度独立维护 $(\mu_k,C_k)$，跨尺度一致性作塌缩检测器。C **不替代** $\bar M$，是其增强；每尺度仍是二阶，故不解决 M6（A 才解决）。

**命题 C1（逐尺度无陈旧掩盖）**：对任意尺度 $\alpha_k\in[0,1]$，该尺度的 EMA 估计满足 M3——观测持续低于目标时 EMA 恒低于目标（每步损失恒正），塌缩不被陈旧高值掩盖。直接实例化 `m3b_no_stale_masking` / `m3c_steady_loss_pos` 于每个 $\alpha_k$：M3 对 $\alpha$ 是参数化的，逐尺度成立。Lean：`c1_multi_scale_no_stale_masking`。

**命题 C2（多尺度联合损失保契约）**：多尺度损失 $\sum_{k\in s}w_k\cdot\mathrm{varPenalty}(\sigma_k)$，$w_k>0$，其联合零集 $=\{\forall k,\sigma_k\ge 1\}$，任一尺度塌缩 $\sigma_{k_0}=0$ ⇒ 联合损失 $>0$。即 `m5_family_zero_iff` / `m5_family_excludes_collapse` 把索引类型从「模态」换成「尺度」——零新增代数。Lean：`c2_multiscale_loss_zero_iff` / `c2_multiscale_excludes_collapse`。

**命题 C3（跨尺度不互相掩盖）**：若 fast 尺度塌缩（$\sigma_f=0$）而 slow 尺度健康（$\sigma_s\ge 1$），则 fast 项 $w_f\cdot\mathrm{varPenalty}(0)>0$ ⇒ 联合损失 $>0$（`c2_multiscale_excludes_collapse` 实例化）。即 slow 尺度健康**不能**把 fast 尺度的塌缩掩盖为联合零损失——多尺度不会互相掩盖。Lean：`c3_cross_scale_no_masking`。

**前提**：全是 M3 / M5 的实例化，新代数极少；每尺度独立在线（$B=1$ 可跑），多份统计线性开销，GPU 向量化；无量化，保 $Z$ 连续。**新增参数 0**（只多存几份 $(\mu,C)$），是四个方向里置信度最高、代价最小的。

---

##### 方向 D：条件化 / 混合记忆（$K$ 模式，软路由）

单一全局 $\mu_m$ 对非平稳 / 多域数据会糊。D 维护 $K$ 个记忆「模式」$\{\mu_k,C_k\}_{k=1}^K$，每样本经**软路由**（注意力权重，保连续）分配到模式，记忆输出为模式统计的凸组合。

**关键约束**：必须**软**路由（权重 $\in[0,1]$、和为 1），保 $Z$ 连续；**硬**路由（argmax 离散选择）会破坏连续性 ⇒ 违反命题 1 / §2.6 ⇒ 禁止。

**命题 D1（软路由保 $Z$ 连续）**：路由权重由 softmax 给出（关于输入连续、取值在概率单纯形），记忆输出 $\mathrm{memOut}(z)=\sum_k w_k(z)\cdot\mu_k$ 是连续函数的有限凸组合 ⇒ 连续，不引入量化 / 离散瓶颈，保 §2.6 的 $Z$ 连续契约（推广 M4 的「旁路 = 恒等连续」到「凸组合连续」）。Lean：`d1_convex_combo_continuous`（有限凸组合保连续）、`d1_softmax_weights_continuous`（softmax 连续）、`d1_soft_routing_preserves_z_continuity`（复合）。

**命题 D2（混合损失检出塌缩，稀疏分配下不失效）**：混合损失 $\sum_{k\in s}w_k\cdot\ell_k$，$w_k\ge 0$（允许零权重，即某模式本步未被分配）。若塌缩模式 $k_0$ 获正权重 $w_{k_0}>0$ 且 $\ell_{k_0}>0$，则混合损失 $>0$；联合零集 $=\{\forall k\in s,\,w_k\ell_k=0\}$（零权重模式的塌缩不贡献，正确反映「未使用」）。这是 M5 的**温和推广**：M5 要求所有 $w_k>0$，D2 只要求非负（允许稀疏），检出条件是「被分配的塌缩模式」。Lean：`d2_mixture_zero_iff` / `d2_mixture_excludes_assigned_collapse`（实例化到 $\ell_k=\mathrm{varPenalty}(\sigma_k)$）。

**命题 D3（无全零退化分配）**：$\sum_k w_k=1$ ⇒ 至少一个模式获正权重（若全 $\le 0$ 则和 $\le 0\neq 1$，矛盾），混合物始终有有效记忆，不出现「所有模式权重为 0」的退化。Lean：`d3_no_all_zero_assignment`。

**前提**：$Z$ 连续（软路由）✅；小 batch（每模式可能稀疏，D2 处理零权重）✅；GPU（softmax + 凸组合，融合进 attention）✅。

**诚实边界（D）**：模式稀疏性 / 负迁移（某模式长期不被更新而陈旧）是经验问题；Lean 只覆盖代数契约（保连续、检出被分配的塌缩、无退化分配），与 §2.11 D 的诚实边界同构。模式数 $K$、路由温度为超参，靠 tiny 冒烟 + 真机 A/B 选定。

---

##### 方向 E（已排除，不进入 Lean）：MoCo 式 target 表征队列

存 target 编码器历史表征的 FIFO 队列用于统计估计。但仓库已把「存原始投影张量」列为项目 9 死路（陈旧掩盖）：target 是 online 的动量副本（慢更新），塌缩时 target 也会塌缩（只是慢），队列迟早填满塌缩样本 ⇒ 统计趋于塌缩态 ⇒ 损失被掩盖为 0。E 与项目 9 同根因，按 AGENTS.md「否定结论即停止」**不实施、不形式化**。留此说明以备未来若引入固定锚 / 外部参考（使队列统计不随模型塌缩）时重新评估。

##### 门禁汇总（落地前必须全绿）

| 方向 | 命题 | Lean 定理 | 状态 |
|---|---|---|---|
| A | A1 在线高阶矩等价 | `a1_m3_eq` / `a1_m4_eq` | ✅ 已证 |
| A | A2 批组合（Chan→高阶） | `a2_m3_batch_welford` / `a2_m4_batch_welford` | ✅ 已证 |
| A | A3 闭合 M6 缺口 | `a3_higher_loss_closes_m6_gap` / `a3_joint_loss_pos_on_witness` | ✅ 已证 |
| A | A4 保 M3/M5 契约 | `a4_family_zero_iff` / `a4_family_pos_if_one_pos` | ✅ 已证 |
| A+ | A+1 全阶中心平移（任意 $k$） | `sum_pow_shift_center` | ✅ 已证 |
| A+ | A+2 全阶在线等价（任意 $k,n$） | `mk_eq`（+ `mk_eq_inst2/3/4`） | ✅ 已证 |
| A+ | A+3 全阶批组合 / Chan（任意 $k$） | `mk_batch_decompose`（+ `mkOn`） | ✅ 已证 |
| A+ | A+4 M2 高阶推广：聚合不变性（任意 $k$） | `mk_aggregate_invariance` | ✅ 已证（补上 M2 高阶缺口） |
| C | C1 逐尺度无陈旧掩盖 | `c1_multi_scale_no_stale_masking` | ✅ 已证 |
| C | C2 多尺度联合损失保契约 | `c2_multiscale_loss_zero_iff` / `c2_multiscale_excludes_collapse` | ✅ 已证 |
| C | C3 跨尺度不掩盖 | `c3_cross_scale_no_masking` | ✅ 已证 |
| D | D1 软路由保 Z 连续 | `d1_convex_combo_continuous` / `d1_softmax_weights_continuous` / `d1_soft_routing_preserves_z_continuity` | ✅ 已证 |
| D | D2 稀疏权重检出塌缩 | `d2_mixture_zero_iff` / `d2_mixture_excludes_assigned_collapse` | ✅ 已证 |
| D | D3 无退化分配 | `d3_no_all_zero_assignment` | ✅ 已证 |

任一行 Lean 否定 ⇒ 该方向按规则 3 停止，不进入实现。

#### 2.2.14.9 方向引导：把 $\bar M$ 从「损失目标」升级为「更新方向的参考分量」

> 用户指出：小 batch 无法独立评估梯度方向与反塌缩方向，这些「学习向量方向」需由历史数据的累积记忆指引，且各方向可能是同一累积向量的分量。§2.2.14.2 已补全「无法从单 batch 估计的量」清单（标量统计）；本节把它推进到**方向层**：$\bar M$ 不仅提供损失的标量目标，还提供更新向量的**参考方向与分量分解**。这是 §2.2.14 现有内容未覆盖的一层。

**问题：$B=2$ 时反塌缩损失不仅标量失真，方向也秩亏。** `token_rank_loss` 的注释（[losses.py](file:///home/simon-ma/JEPA/training/losses.py) L85–99）已记录：$B=2$ 居中 Gram 恒秩 1 ⇒ IPR≡1、零梯度。但这只是标量层面的失效；更深一层是**方向层面**：任何只依赖当前 microbatch 批级统计的损失，其对参数 $\theta$ 的梯度的像空间被当前 batch 样本张成的子空间限制——$B=2$ 时只有 2 个样本方向，其余 $d-2$（对齐空间）/ $(N\!\cdot\!d)-2$（token 空间）个方向上梯度恒为零。于是模型在这些方向上**完全没有学习信号**，塌缩可以静悄悄地沿这些方向发生而不被任何损失项检出。这解释了为何即使 `align_gauss` 不钉死，表征仍会沿某些方向缓慢塌缩：那些方向上没有梯度。

**$\bar M$ 恢复方向满秩。** 反塌缩损失取 Frobenius 型协方差匹配（§2.2.9 Bures / log-det 的退化友好近似，刻意避开 eigendecomposition 在重根处的不连续点）：

$$\mathcal L_{\bar M}=\tfrac12\|C-I\|_F^2=\tfrac12\sum_{j,k}(C_{jk}-\delta_{jk})^2,$$

其中 $C$ 来自 $\bar M$（Welford 累积，$n\gg d$ ⇒ 满秩，命题 M1）。其对当前 microbatch 隐变量 $z_i$ 的梯度经链式法则只通过 $C$ 传递（历史部分 `detach`，M2）：

$$\frac{\partial\mathcal L_{\bar M}}{\partial z_i}=\frac{2}{n}\,(C-I)\,(z_i-\mu). \tag{D-grad}$$

对比 per-microbatch：$C_{\text{mb}}$ 由至多 $B$ 个中心化样本张成 ⇒ 其像空间 $\operatorname{im}(C_{\text{mb}})\subseteq\operatorname{span}\{z_i-\mu\}$ 维数 $\le B$（D2/D3）；当 $B<d$ 时存在**盲区方向** $v\perp\operatorname{span}\{z_i-\mu\}$，使当前 batch 对任意输入的候选梯度在 $v$ 上分量恒为 0（D6）——塌缩可沿这些方向静默发生而不被任何损失项检出。$\bar M$ 恢复的不是「$(C-I)$ 满秩」（见下方纠正：满秩 $C$ 一般**不**蕴含 $C-I$ 满秩），而是更强的**逐方向非退化**：对任意单位方向 $u$，若该方向方差 $\sigma_u^2=u^\top C u\neq 1$（未达标），则 $(C-I)u\neq 0$，即梯度对该方向有非零推动（D7）。于是**没有一个未达标方向是梯度盲区**——这正是阻止静默塌缩所需的代数性质：塌缩 $=$ 某方向方差偏离 1，D7 保证该方向必受恢复力。已达标方向（$\sigma_u^2=1$）梯度为 0 是期望行为（已达目标），不构成盲区。这就是「记忆指引学习方向」的代数实质：不是记忆直接吐出一个更新向量，而是记忆让损失景观在每个未达标方向上非退化，使当前 batch 的梯度能获得那些方向上的分量。

**命题 Direction-D（已 Lean 验证，见 §2.2.14.13）：小 batch 梯度被样本张成子空间限制 ⇒ 盲区存在；累积记忆逐方向恢复非零梯度。** 形式化为两条。(D6) $n<d$ 时，线性映射 $T(v)_k=\langle v,z_k-\mu\rangle$（$\mathbb R^d\to\mathbb R^n$）的秩 $\le n<d$，由秩-零度定理 $\dim\ker T=d-\operatorname{rank}T\ge d-n>0$ ⇒ 存在非零 $v$ 与所有中心化样本正交，进而与样本张成子空间 $S=\operatorname{span}\{z_k-\mu\}$ 中所有向量正交；而 per-microbatch 候选梯度恒落在 $S$ 内（D2/D3/D4），故在 $v$ 方向分量恒为零（盲区）。(D7) 对任意矩阵 $C$ 与单位方向 $u$，若该方向方差 $u^\top C u\neq 1$（未达标），则 $(C-I)u\neq 0$（逆否：$(C-I)u=0\Rightarrow Cu=u\Rightarrow u^\top C u=u^\top u=1$）——累积 $C$（$n\gg d$，M1）使每个未达标方向都获得非零恢复梯度。纯线性代数 / 秩-零度，无测度论。这是 M1（满秩可估）的方向层下游：把「统计量可估」推进到「梯度方向可估」。

> **纠正（原命题过强，已由反例否决，不进入代码）**：本节初稿曾断言「$C$ 对称满秩且 $C\neq I$ $\Rightarrow$ 线性映射 $v\mapsto(C-I)v$ 满秩」。该命题**不成立**——反例 $C=\operatorname{diag}(2,1,\dots,1)$：$C$ 对称、满秩、$C\neq I$，但 $\operatorname{rank}(C-I)=1$（仅首个对角元非零），像空间远未覆盖 $\mathbb R^d$。故「满秩记忆 ⇒ 反塌缩梯度满秩」是假的，已在写 Lean 之前的线性代数核验中发现，并按 AGENTS.md「否定即停止」将原命题替换为上述 D6/D7 形式。D7 的逐方向表述（未达标 ⇒ 梯度非零）才是真正需要且可证明的性质，且其前提比「$C$ 满秩且 $C\neq I$」更弱（不要求 $C$ 满秩或全局 $C\neq I$），更贴合实际需求。

**更新向量的分量分解（用户的「累积向量的分量」）。** 把每步总梯度按任务语义分解为方向分量之和：

$$\nabla_\theta\mathcal L_{\text{total}}=\underbrace{w_p\,\hat d_{\text{pred}}}_{\text{预测/重建}}+\underbrace{w_a\,\hat d_{\text{ac}}(\bar M)}_{\text{反塌缩（方向由 }\bar M\text{ 给定）}}+\underbrace{w_l\,\hat d_{\text{align}}}_{\text{跨模态对齐}}+\underbrace{w_s\,\hat d_{\text{spec}}}_{\text{谱夹层}}. \tag{D-decomp}$$

其中 $\hat d_{\text{ac}}(\bar M)$ 的**方向**由 $\bar M$ 的累积协方差谱决定：低方差主方向（$\lambda_j<1$）需膨胀、高方差方向（$\lambda_j>1$）需收缩，梯度 (D-grad) 自动沿各主方向分配强度 $\propto(\lambda_j-1)$。于是「反塌缩方向」不是单一向量，而是沿 $\bar M$ 主成分的一组加权分量——这正是用户猜想的「累积向量的分量」。$\hat d_{\text{pred}}$ 等其他分量不依赖 $\bar M$，但与 $\hat d_{\text{ac}}$ 在参数空间叠加；$\bar M$ 的作用是保证 $\hat d_{\text{ac}}$ 在全部主方向非零，不被 per-microbatch 秩亏剪掉。

**前提核对**：$\|C-I\|_F^2$ 是 $C$ 各元的连续函数，$C$ 由 (M1d) Chan 公式从 $\bar M$ 与当前 microbatch 聚合而来（连续），故 $\mathcal L_{\bar M}$ 关于 $z$ 连续 ⇒ 保 §2.6 的 $Z$ 连续契约（无 eigendecomposition，避开谱在重根处的不连续）；小 batch（$B=1$ 时 (D-grad) 仍良定义，因 $C$ 来自累积）；GPU 友善（一次 $X_c^\top X_c$ matmul + elementwise，同 §2.2.14.7）；三档同构（$d$ 随 preset 伸缩）。

**诚实边界**：Direction-D 只保证梯度方向存在，不保证逃逸强度足够（M3 诚实边界：深度塌缩处单样本 $\partial\mathrm{var}/\partial x\to0$ 仍可能压低 (D-grad) 的某些分量）。非消失逃逸仍须由 `readout_unif` / `score_anchor` / 冻结锚提供（§2.2.14.3 规避清单）。$\bar M$ 解决「方向缺失」，不解决「梯度为零盆地」——二者正交，必须叠加。

#### 2.2.14.10 记忆容量、遗忘与洪水界（不被海量数据淹没）

> 用户指出增量更新的记忆很可能需要有损压缩，否则被海量数据淹没。§2.2.14.3 已说明存充分统计量而非原始张量是有损压缩；本节给出**显式容量界**与**遗忘 / 可塑性权衡**，回答「会不会被淹没」与「会不会遗忘」。

**容量界（不被淹没）。** $\bar M$ 单份存 $(n,\mu\in\mathbb R^d,C\in\mathbb R^{d\times d})$，footprint

$$\operatorname{mem}(\bar M)=1+d+d^2\quad\text{(标量计数)},$$

与数据量 $t$、累积样本数 $n$ **无关**——数据再大，记忆也不增长。这是「不被海量数据淹没」的根本：原始表征 $O(n\!\cdot\!d)$ 被压缩到 $O(d^2)$ 的二阶摘要。多模态 $M$、多尺度 $S$、多模式 $K$（方向 C / D）后，

$$\operatorname{mem}_{\text{total}}=M\!\cdot\!S\!\cdot\!K\!\cdot\!(1+d+d^2), \tag{cap}$$

仍与 $t,n$ 无关。3B 档 $d=768$，单模态单尺度单模式的 $C$ ≈ 2.4MB；$M=2,S=4,K=4$ ⇒ ≈ 77MB，可忽略。这是有限计数，无需 Lean 形式化，但实现中必须把 $M,S,K$ 用 config 硬编码上界（三档同构），不得让 $K$ 随数据增长。

**遗忘 / 可塑性权衡（增量学习的核心张力）。** Welford 精确累积的问题：$n\to\infty$ 时新样本权重 $1/n\to0$ ⇒ 记忆对新分布**完全不响应**（塑性丧失），老数据永久主导。对平稳预训练这是优点（无偏），但对**增量 / 非平稳**数据是灾难：新域到来时 $\bar M$ 不更新，反塌缩目标锚在旧分布，新域的塌缩检测失效。

解决：把精确累积换成**指数遗忘 EMA**（§2.2.14.3 已采用 $\alpha_{\text{fast}}>\alpha_{\text{slow}}$）。矩阵 EMA 须保留 Chan 的组间项 $\delta\delta^\top$ 以保精确性（M1d 的 EMA 推广；标量核已由 `EmaVarianceEstimator.closed_form` 覆盖）。EMA 的有效样本窗 $\sim 1/\alpha$ 步——记忆是**有界容量 + 有界时效**，既不被淹没也不死板。多尺度（方向 C）同时保留多个时效：fast 跟当前、slow 锚长期。

**命题 Forget-F（已 Lean 验证，标量核，见 §2.2.14.13）：EMA 有效窗有界。** $\alpha>0$ 时 EMA 权重 $(1-\alpha)^k$ 可和，有效样本数 $\sum_{k\ge0}(1-\alpha)^k=1/\alpha<\infty$；精确 Welford 的有效样本数 $=n\to\infty$。即 EMA 把无限记忆压缩到有限窗，是增量塑性的必要条件。纯级数求和，无测度论。

**遗忘的代价与缓释（灾难性遗忘）。** EMA 遗忘旧分布 = 增量学习的标准灾难性遗忘风险：旧域统计从 $\bar M$ 淡出后，若模型在旧域上塌缩，不再被检出。缓释路径（不破坏契约）：

1. **回放（replay）**：保留旧域少量样本的**固定锚表征**（取自冻结锚 $f_0$ 或健康快照），定期喂给 $\bar M$ 刷新——等价于把旧域统计以低频率重新注入；因目标 $\tau$ 固定（M3），回放不会把塌缩伪装为健康（规避项目 9 陈旧掩盖）。
2. **多模态独立**：$\bar M_m$ 各模态独立遗忘，一域漂移不污染他域（§2.2.14.5）。
3. 不试图让 $\bar M$ 成为永久档案——那会回到 $O(n)$ 原始存储并重新引入淹没；$\bar M$ 的定位是「近期分布的低噪声估计」，长期记忆靠 checkpoint + 回放。

**诚实边界**：EMA 引入偏差（跟踪近期而非真实边缘），在分布切换瞬态 $\bar M$ 是旧分布与新分布的混合，反塌缩损失的解释需结合 DS 漂移信号（$\Delta=v_f-v_s$，§2.2.14.3）判读，不可把瞬态误读为真实塌缩或真实健康。

#### 2.2.14.11 模态自适应门控的记忆反馈闭环（$\bar M\to$ 健康诊断 $\to\lambda_m$）

> 用户指出 text 与 image 的收敛 / 反塌缩特性完全不同，架构需自适应。§2.2.14.5（M5）已给 per-modality $\bar M_m$ + **静态**正门控 $\lambda_m$。本节把它推进为**自适应**：$\lambda_m(t)$ 由 $\bar M_m$ 诊断的健康度闭环调制。这是 M5 的连续保序推广，代数代价极低。

**健康诊断信号（从 $\bar M_m$ 读出，不新增统计）。** 对每个模态 $m$、每个主方向 $j$，定义方差赤字

$$\text{def}_m(t)=\frac1d\sum_j\operatorname{relu}\!\bigl(1-\sigma_{m,j}^{\text{slow}}(t)\bigr),$$

取 slow 尺度（抗噪声）；叠加 DS 漂移信号（塌缩 onset 检测）$\Delta_m(t)=\sigma_m^{\text{fast}}-\sigma_m^{\text{slow}}$，塌缩时 $\Delta_m<0$（§2.2.14.3 DS-1）。

**自适应门控（连续反馈，保 $Z$ 连续）。**

$$\lambda_m(t)=\lambda_m^{\min}+(\lambda_m^{\max}-\lambda_m^{\min})\cdot\sigma_{\mathrm{gate}}\!\bigl(\beta_m\,\text{def}_m(t)-\gamma_m\,\Delta_m(t)\bigr),\qquad \lambda_m^{\min}>0. \tag{adapt}$$

- text 塌缩 ⇒ $\text{def}_T$ 高、$\Delta_T<0$ ⇒ $\lambda_T(t)$ 升高 ⇒ 反塌缩逃逸力向 text 倾斜；
- image 健康 ⇒ $\text{def}_I\approx0$、$\Delta_I\approx0$ ⇒ $\lambda_I(t)\approx\lambda_I^{\min}$ 保持基线，不浪费逃逸预算。

**契约保持（M5 的逐点推论，核心命题 Adapt-M5，已 Lean 验证，见 §2.2.14.13）。** (adapt) 中 $\lambda_m(t)\ge\lambda_m^{\min}>0$ 对所有 $t$ 成立（sigmoid 值域 $[0,1]$、下界正）。M5（`m5_family_zero_iff` / `m5_family_excludes_collapse` / `m5_family_gating_preserves_escape_direction`）的前提只要求**每个** $\lambda_m>0$，与 $t$ 无关 ⇒ **M5 对每个 $t$ 逐点成立**：

- 联合零损失集不变（$\sum\lambda_m\ell_m=0\iff\forall m,\ell_m=0$）；
- 任一模态塌缩（$\ell_{m_0}>0$）⇒ 联合损失 $>0$（检出不失效）；
- 逃逸方向不反转（$\lambda_m>0$ 不改变 $\nabla\ell_m$ 的符号方向）。

故自适应**只增加逃逸力的模态间选择性**，不改变反塌缩的代数契约。sigmoid 连续 ⇒ $\lambda_m(t)$ 关于 $\bar M_m$ 连续 ⇒ 损失关于 $z$ 连续 ⇒ 保 §2.6 的 $Z$ 连续契约（同 D1 `d1_softmax_weights_continuous` 的连续性论证，不引入量化 / 硬路由）。

**与方向 D（混合记忆软路由）的取舍。** 方向 D（§2.2.14.8）维护 $K$ 个记忆模式 + 软路由，表达力更强但参数与路由设计成本高、有负迁移风险（D 诚实边界）。本节的自适应门控是**更轻的第一步**：不增加记忆模式，只把已有的 per-modality $\bar M_m$ 健康信号反馈到 $\lambda_m$。若自适应门控上线后模态 pace 仍不对齐，再升级到方向 D 的条件化记忆。二者兼容（D 的每个模式内仍可用自适应门控），可叠加。

**诚实边界**：反馈环可能振荡（塌缩模态逃逸力升高 → 过膨胀 → def 变负 → 门控回落），需 $\beta_m$ 小、$\lambda^{\max}$ 有界；固定目标 $\tau$ 防止逃逸力把表征推向无穷（损失在 $\sigma>1$ 侧仍有 $\|C-I\|_F^2$ 惩罚）。tiny 冒烟 + 3B 真机 A/B 必做，同 M3 诚实边界。

#### 2.2.14.12 落地接入清单（按重构优先级，回答「哪些结构需要重构」）

> §2.2.14.1 的审计表列出了批级敏感结构；本表给**精确到代码行**的接入清单与当前 buffer 覆盖状态，标注重构优先级。**P0** = 纯 per-microbatch、无任何缓冲，小 batch 下完全裸奔；**P1** = 已有窗口内拼接但每 step 重置（非持久），需升级为跨 step $\bar M$；**P2** = 已有跨 step 雏形但需纳入统一 $\bar M$。

| 优先级 | 结构 | 代码位置 | 当前状态 | $\bar M$ 接入 |
|---|---|---|---|---|
| **P0** | token Z 方差 $\mathcal L_{\mathrm{var}}$ | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) L458–459 `var_i/var_t`（`var_weight`） | 纯 per-microbatch，`img_tokens/txt_tokens` 直接进 `variance_loss`，**无 buffer** | 接 $\bar M^{\text{token}}_{I/T}$（Welford 跨 step），$B_{\text{eff}}=n$ |
| **P0** | token Z 协方差 $\mathcal L_{\mathrm{cov}}$ | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) L463–464 `cov_i/cov_t`（`cov_weight`） | 纯 per-microbatch，$B=2$ 居中协方差秩 $\le2$，余 $d-2$ 维无约束 | 同上，$C$ 累积满秩 |
| **P0** | pooled 读出 var / cov | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) L613–619 `pooled_var/cov`（`psi_pooled_*`） | 纯 per-microbatch，**无 buffer** | 接 $\bar M^{\text{pool}}_{I/T}$ |
| **P1** | 对齐投影 var / cov / gauss | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) L488–490（`align_var/cov/gauss`） | 已有 `_ac_buf_{i,t}` 窗口拼接，但 train.py 每 optimizer step `_reset_ac_buffer` 清空 ⇒ 跨 step 信息丢弃 | 把 `_ac_buf` 升级为 $\bar M$ Welford（跨 step 持久），保留历史部分 `detach`（M2 梯度局部性） |
| **P1** | 算子层 $h$ 的 var / cov | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) L353–356（`h_var/h_cov`） | 已有 `_ac_buf_h_{i,t}`（命题 B），每 step 重置 | 升级为 $\bar M^{(h)}_{I/T}$ |
| **P1** | token 有效秩 IPR | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) L637–638（`token_rank`） | 已有 `_ac_buf_tok_*` 拼接靠 grad_accum 凑 $B_{\text{eff}}\ge3$；grad_accum=1 时 $B=2$ 恒失效（命题 D 修正） | 升级为 $\bar M$ 累积 Gram，$n\ge3$ 恒成立，不依赖 grad_accum |
| **P2** | 均匀性 $\mathcal L_{\mathrm{unif}}$ | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) L507（`align_unif`）/ L521（`readout_unif`） | `align_unif` 拼窗口；`readout_unif` 故意不拼（B=2 两点非退化，命题 A） | 不改：$O(B^2)$ 批内两两是其本质；靠 `score_anchor`（全分布匹配，batch-invariant）兜底样本级铺开（M6 职责分离） |
| **P2** | DINO centering | [alignment.py](file:///home/simon-ma/JEPA/model/alignment.py) L94 `center` 动量均值 | 跨 step 动量一阶矩（半记忆），但只存一阶、与 $\bar M$ 的 $\mu$ 重复 | 纳入统一 $\bar M$ 的 $\mu$（一阶矩），去重复；centering 改用 $\bar M.\mu$ |
| **P2** | EMA 方差估计量 | [jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) L173–174 `_ema_var_buf_*`；[losses.py](file:///home/simon-ma/JEPA/training/losses.py) L491–505（`align_ema_var`，`align_ema_weight` 默认 0） | 跨 step 持久但仅逐维方差（$[d]$），3B 真机失败（项目 9：深度塌缩零梯度） | 并入 $\bar M$ 的 $C$ 对角（$\sigma_j^2=C_{jj}$），不单独保留；项目 9 死路不复活，靠非消失逃逸项兜底 |
| **不动** | DSM score 匹配 / score_anchor | [flow.py](file:///home/simon-ma/JEPA/model/flow.py) `denoising_score_loss` / `score_anchor_loss` | 已 batch-invariant（解析固定目标 $\mathcal N(0,I)$） | 保持，作为非消失逃逸主通道（M3 / Direction-D 诚实边界要求与 $\bar M$ 捆绑） |
| **不动** | 谱夹层 / 冻结锚 $f_0$ | [psco.py](file:///home/simon-ma/JEPA/model/psco.py) / [jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) `anchor_*` | 逐样本 / 固定外部参考，已 batch-invariant | 保持 |

**接入所需的工程改动（不写代码，仅列契约）**：

1. 新增 `model/cumulative_memory.py`：`CumulativeMemoryBank` 按 `(modality, space{token,align,h,pool}, scale)` 索引，存 $(n,\mu,C)$，提供 Welford update（M1d）与 EMA 衰减；CPU / GPU 同构、bf16 友善。
2. `train.py`：$\bar M$ **不在** `_reset_ac_buffer` 清空（跨 step 持久），但必须随 checkpoint 保存 / 加载（训练状态，与优化器动量同级）；`model.eval()` 时旁路（M4）。
3. 每个 P0 / P1 损失项把「当前 microbatch 统计」替换为「$\bar M$ 聚合统计（历史 detach + 当前带梯度）」，梯度语义同 M2。
4. DDP：$\bar M$ 是训练状态，需跨 rank 归并——Welford/Pébay 可精确合并（M1d 的 Chan 公式天然支持并行归并：各 rank 算本组聚合量，all-gather 后用 `chan_merge_higher` 合并，必须保留均值差产生的组间项，不能直接相加 $C/M3/M4$）。当前实现对启用历史的空间在每次 observe 时合并当前 microbatch；本 rank 保留梯度、其他 rank detach。EMA 每个 optimizer step 提交一次相同的全局合并矩，不能跨 rank 再直接相加，以免 $n$ 随 world size 膨胀。uniformity/readout 向量池也跨 rank 收集；使用全局统计的损失项乘 world size，补偿 DDP 对梯度的平均。显式 `use_history=False` 的单因子对照仍保持 rank-local。

#### 2.2.14.13 新增命题的 Lean 门禁（方向引导 / 容量遗忘 / 自适应门控）

> 按 AGENTS.md「先数学推导 + Lean 验证，否定即停止」。§2.2.14.9–11 在既有 M1–M6 / DS / D1 之上引入 3 条新命题 + 校准集刷新（Calib-R，§2.2.14.14），**全部为纯线性代数 / 级数 / 连续性论证，无测度论**。✅ 已全绿（见下表），落地代码门禁通过。

| 命题 | 内容 | 依赖 | Lean 定理 | 状态 |
|---|---|---|---|---|
| **Direction-D**（§2.2.14.9） | （修正版）原猜想「满秩 $C\neq I\Rightarrow C-I$ 满秩」为假（反例 $C=\mathrm{diag}(2,1,\dots,1)$：$C$ 满秩但 $C-I$ 秩 1）。可证且有意义的版本：$B<d$ 时 per-microbatch 梯度被限制在样本张成的真子空间内，存在盲区方向梯度为 0；累积协方差下任一「方差未达标」方向 $\langle u,Cu\rangle\neq1$ 获得非零梯度 $(C-I)u\neq0$ | M1（满秩可估） | `directionD_centered_in_span` / `directionD_gram_col_in_span` / `directionD_mulVec_gram_in_span` / `directionD_gradient_direction_in_span` / `directionD_small_batch_has_blind_directions` / `directionD_offtarget_direction_has_gradient` | ✅ 已证 |
| **Forget-F**（§2.2.14.10） | EMA（$\alpha>0$）有效样本窗 $=1/\alpha<\infty$；精确 Welford 新样本权重 $1/(n+1)\to0$（塑性丧失）⇒ EMA 遗忘是增量塑性的必要条件 | `EmaVarianceEstimator.weight_sum_one` | `forgetF_ema_window_has_sum` / `forgetF_welford_new_sample_weight_tendsto_zero` | ✅ 已证 |
| **Adapt-M5**（§2.2.14.11） | $\lambda_m(t)\ge\lambda^{\min}>0$（sigmoid 下界）⇒ M5 逐点成立（联合零集不变 / 单侧塌缩检出 / 逃逸方向不反转）；sigmoid 连续 ⇒ 无量化瓶颈 | M5 / D1 | `adaptM5_family_zero_iff` / `adaptM5_family_excludes_collapse` / `adaptM5_gating_preserves_escape_direction`（+ 门控 `adaptGate_bounds` / `adaptGate_pos` / `adaptGate_continuous` / `continuous_sigmoid`） | ✅ 已证 |
| **Calib-R**（§2.2.14.14） | 校准集用当前编码器重编码后 Chan 并入 $\bar M$ 永不陈旧：合并 = 全量重算（CR1，M1d 推论）；旧样本只经聚合量影响合并矩（CR1'）；缓存旧编码掩盖塌缩（损失 $=0$）而当前重编码检出（损失 $>0$），刷新必须走当前编码器（CR2） | M1d / M2 / `loss_var` | `calibR_refresh_exactness` / `calibR_old_samples_only_through_aggregates` / `calibR_stale_masks_collapse` / `calibR_fresh_detects_collapse` / `calibR_refresh_strictly_better_than_cache` | ✅ 已证 |

任一行 Lean 否定 ⇒ 该方向按规则 3 停止，不进入实现（同 §2.2.14.6 / §2.2.14.8 门禁纪律）。四条（Direction-D / Forget-F / Adapt-M5 / Calib-R）均已通过 ✅；Direction-D 在 $C=I$ 边界（$C-I$ 秩 0）以「健康处梯度为 0 是期望的（已达目标）」处理，不构成否定。实现见 [`model/cumulative_memory.py`](file:///home/simon-ma/JEPA/model/cumulative_memory.py)。

#### 2.2.14.14 校准集刷新（Calib-R）：永不陈旧的反塌缩参考

> 用户在评审 §2.2.14 时指出「校准集用当前编码器重编码、永不陈旧」的想法值得单独推导验证——它是 $\bar M$ 跨 step 持久性与「编码器漂移导致历史投影失效」之间矛盾的解法。本节给出数学命题并 Lean 验证（AGENTS.md 门禁）。**明确排除方向 E（MoCo 式缓存 target 表征队列）**：CR2 证明缓存旧编码会掩盖塌缩，故校准块必须走当前编码器。

**设定**：$\bar M_A=(n_A,\mu_A,C_A)$ 为已存聚合（旧编码器投影），当前 microbatch 的校准块 $B$ 有 $n_B$ 个样本。刷新分两步：(1) 用**当前**编码器 $f_\theta^{\text{cur}}$ 把 $B$ 重编码，得 $(\mu_B^{\text{cur}},C_B^{\text{cur}})$；(2) 用 Chan 公式（M1d）合并 $\bar M_A\oplus\bar M_B^{\text{cur}}$。

**命题 CR1（刷新精确性）**：Chan 合并「存储聚合 $A$ + 当前编码器重编码的校准块 $B$」等于把 $A\cup B$ 用当前编码器**全量重算**的二阶矩——增量刷新对二阶矩无信息损失。Lean：`calibR_refresh_exactness`，是 `CumulativeMemory.m1_matrix_gram`（M1d）的直接推论。

**命题 CR1'（旧样本只经聚合量传递）**：合并矩对旧块 $A$ 原始样本的依赖**只经其聚合量** $(\mu_A,C_A)$ 传递——保持聚合量不变地扰动旧样本，合并矩不变。这是 M2 梯度局部性的聚合不变性推广（`AllOrdersMoment.mk_aggregate_invariance` 的推论）。Lean：`calibR_old_samples_only_through_aggregates`。

**命题 CR2（重编码检出塌缩 vs 缓存掩盖）**：同一存储聚合 $\bar M_A$ 在目标 $\tau$（$C_A/n_A=\tau I$，损失本应 $=0$），当前编码器塌缩（输出常数 $\mu_A$，故 $C_B^{\text{cur}}=0$、$\mu_B^{\text{cur}}=\mu_A$，组间项 $\delta=0$）时：
- **CR2a（缓存掩盖）**：若校准块用缓存的历史健康投影（$C_B=n_B\tau I$），合并方差仍 $=\tau$，损失 $=0$——塌缩被掩盖（项目 9 / 方向 E 死路的代数根因）。
- **CR2b（重编码检出）**：若校准块用当前编码器重编码（$C_B^{\text{cur}}=0$），合并方差 $=n_A\tau/(n_A+n_B)<\tau$，损失 $>0$——塌缩被检出。

故校准集刷新**必须**走当前编码器，缓存历史投影被此对比排除。Lean：`calibR_stale_masks_collapse` / `calibR_fresh_detects_collapse` / `calibR_refresh_strictly_better_than_cache`。

**实现含义**：`CumulativeMemoryBank` 维护一个小规模校准集（原始输入，$O(K\cdot d)$，$K$ 几百），每 $R$ 步用当前编码器重编码并 Chan 合并；旧投影只存聚合量不存原始张量。这保证 $\bar M$ 反映**当前**编码器的健康度，不被历史编码器的投影冻结。

**Lean 门禁**：[`AntiCollapse/SecondOrder/CalibrationRefresh.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/CalibrationRefresh.lean)（namespace `CalibrationRefresh`，CR1 / CR1' / CR2a / CR2b / CR2），无 sorry / 无新增公理，lake build 全绿。

#### 2.2.14.15 双份 M̄ 可行性审计：私有矩 + 跨模态共享矩（推导 + Lean 验证，否定结论）

> **动机**：在保留每模态私有 $\bar M_m$ 的同时，额外维护一份全模态共享矩 $\bar M_{\text{shared}} = \mathrm{merge}(\bar M_{\text{image}}, \bar M_{\text{text}})$，以期获得（1）小 batch 统计稳定、（2）强制 $Z$ 公共边际、（3）捕获跨模态联合塌缩、（4）新模态迁移。本节只做数学推导与 Lean 可行性验证，**不实现代码**；若 Lean 给出否定结论，按 AGENTS.md 规则 3 停止实施。

##### 2.2.14.15.1 形式化设定

共享矩就是把两模态的充分统计量做 Chan 合并，标量（逐维度）核恰好是仓库已有的 [`pooled_var`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/CumulativeMemory.lean#L372-L373)：对维度 $j$，

$$
\sigma^2_{\text{shared}}
= \frac{n_i\,\sigma^2_i + n_t\,\sigma^2_t}{n_i+n_t}
+ \frac{n_i n_t}{(n_i+n_t)^2}\,(\mu_i-\mu_t)^2
= w_i\sigma^2_i + w_t\sigma^2_t + w_i w_t(\mu_i-\mu_t)^2,
\qquad w_m=\frac{n_m}{n_i+n_t}.
$$

末项即全方差公式（law of total variance）的组间项，已由 [`AcBufferH.law_total_variance`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/ReadoutCollapse/AcBufferH.lean#L91-L92) / [`pooled_recovers_between`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/ReadoutCollapse/AcBufferH.lean#L195) 形式化，**不重复证明，直接引用**。健康判据沿用 VICReg 风格：目标 $\tau>0$，模态 $m$ 在维度 $j$ 健康 $\iff \sigma^2_{m,j}\ge\tau$；塌缩 $\iff \exists j,\ \sigma^2_{m,j}<\tau$。

##### 2.2.14.15.2 命题 S1：私有健康时共享必然健康 ⇒ 共享无增量检测信息

**命题 S1**（`s1_shared_healthy_if_private_healthy`）：若 $\sigma^2_i\ge\tau$ 且 $\sigma^2_t\ge\tau$，则 $\sigma^2_{\text{shared}}\ge\tau$。

*证明（纯 $\mathbb R$ 代数）*：组间项 $w_i w_t(\mu_i-\mu_t)^2\ge0$，故
$\sigma^2_{\text{shared}}\ge w_i\sigma^2_i+w_t\sigma^2_t\ge w_i\tau+w_t\tau=\tau$。$\blacksquare$

**推论（好处 3 证伪）**：只要 per-modality 健康成立，共享健康自动成立——$\bar M_{\text{shared}}$ 对"塌缩与否"提供的信息**不超出**私有矩。用户期望的"图像和文本互相坍缩到一条线、各自 var 健康但跨模态结构退化"是**联合分布**性质（$\mathbb E[(z_i-\mu_i)(z_t-\mu_t)^\top]$ 或 CCA），不是混合边际矩能表达的。混合边际 $\sigma^2_{\text{shared}}$ 对这种模式**不可见**。

##### 2.2.14.15.3 命题 S2：共享能掩盖塌缩 ⇒ 不可作健康判据 / 损失驱动器（核心否定）

**命题 S2**（`s2_shared_masks_collapse`）：存在构型使**两模态完全塌缩**（$\sigma^2_i=\sigma^2_t=0<\tau$），但 $\sigma^2_{\text{shared}}\ge\tau$（共享报告健康）。

*证明（构造性反例）*：取 $\tau>0$，$n_i=n_t=1$，两模态均为常数（$\sigma^2=0$），取 $\mu_i=2\sqrt\tau,\ \mu_t=0$。则
$\sigma^2_{\text{shared}}=0+0+\tfrac12\cdot\tfrac12\cdot(2\sqrt\tau)^2=\tau\ge\tau$。两模态各自塌缩到常数，共享却达标。$\blacksquare$

这是"两个点质量的混合看起来分散"的失败——与上一轮修掉的 **pad 稀释矩估计同一失败族**（同质/异质污染物让矩统计虚假健康）。

##### 2.2.14.15.4 对四条好处的逐条裁决

| 好处 | 裁决 | 依据 |
|---|---|---|
| 1. 小 batch 统计稳定 | **部分成立但对象错误**：$\sigma^2_{\text{shared}}$ 估计量方差更低（样本更多）为真，但它估的是**混合分布**，不是任一模态的真实边际——对 per-modality 反塌缩是错误目标。仅当把它当作与损失解耦的只读监测时，"更稳的监测信号"才有意义 | $\text{Var}(\hat\sigma^2)\propto 1/N$（经典统计，未形式化；不影响否定结论） |
| 2. 强制 $Z$ 公共边际 | **证伪**：强制 $\sigma^2_{\text{shared}}\ge\tau$ 不蕴含 $\sigma^2_i,\sigma^2_t\ge\tau$（S2 反例：共享 $=\tau$ 而两者 $=0$）。共享边际正则化不能保证各模态健康，反而能掩盖它 | S2 |
| 3. 捕获跨模态联合塌缩 | **证伪**：S1 表明共享健康被私有健康蕴含，健康区无增量信息；S2 表明塌缩区共享反而误报健康。跨模态联合塌缩需联合统计量（配对样本的跨模态协方差 / CCA），混合边际不可见 | S1 + S2 |
| 4. 增量训练 / 新模态迁移 | **弱成立**：共享银行模态无关，可作新模态初始种子——属工程便利，非数学必要 | 工程判断，非命题 |

##### 2.2.14.15.5 与命题 M5 的交互 + 可行性结论

命题 M5（`m5_family_excludes_collapse`，§2.2.14.5）的塌缩排除保证依赖**逃逸损失由 per-modality 私有矩驱动**。把 $\bar M_{\text{shared}}$ 加入后：

- 若 $\bar M_{\text{shared}}$ **驱动新增逃逸损失项**：S2 构型下该项损失 $=0$（共享健康）⇒ 不提供逃逸力 ⇒ **不加强**反塌缩保证；
- 若 $\bar M_{\text{shared}}$ **替换或门控** per-modality 损失 / $\lambda_m$：S2 构型下塌缩被误判健康 ⇒ **破坏** M5 的塌缩排除保证，与 [§8.6](file:///home/simon-ma/JEPA/math.md#L4791) 模态饥饿风险同向。

**可行性结论**：同时维护私有 $\bar M_m$ + 共享 $\bar M_{\text{shared}}$，作为**与损失解耦的只读监测仪**在数学上可行，但：(a) 不提供私有矩之外的塌缩检测信息（S1）；(b) 一旦参与损失或门控就会掩盖塌缩（S2）；(c) 四条好处中 2、3 被证伪，1 仅对错误目标成立，4 为弱工程便利。额外全秩 $C_{[d\times d]}$ 的显存与 DDP 合并复杂度无相应收益支撑。

**按 AGENTS.md 规则 3（否定结论即停止）**：$\bar M_{\text{shared}}$ **不得**作为反塌缩损失驱动器或 $\lambda_m$ 门控信号落地。若确需跨模态联合塌缩监测，正确对象是**配对样本的跨模态协方差** $\Gamma=\mathbb E[(z_i-\mu_i)(z_t-\mu_t)^\top]$（其秩亏/对齐可检出"文本塌到图像流形"，即便边际健康）——这是独立对象，需另开推导 + Lean 门禁，不属于混合边际 $\bar M_{\text{shared}}$，本节不展开。

##### 2.2.14.15.6 Lean 门禁

| 命题 | 内容 | 依赖 | Lean 定理 | 状态 |
|---|---|---|---|---|
| **S1**（§2.2.14.15.2） | $\sigma^2_i\ge\tau\land\sigma^2_t\ge\tau\Rightarrow\sigma^2_{\text{shared}}\ge\tau$（共享无增量检测信息） | `pooled_var` 代数 | `SharedMemoryMasking.s1_shared_healthy_if_private_healthy` | ✅ 已证 |
| **S2**（§2.2.14.15.3） | 存在构型：$\sigma^2_i=\sigma^2_t=0<\tau$ 但 $\sigma^2_{\text{shared}}\ge\tau$（共享掩盖塌缩） | `pooled_var` + `Real.sqrt` | `SharedMemoryMasking.s2_shared_masks_collapse` | ✅ 已证 |

Lean 形式化文件：[`AntiCollapse/SecondOrder/SharedMemoryMasking.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/SharedMemoryMasking.lean)（namespace `SharedMemoryMasking`），无 sorry / 无新增公理，`lake build LeanMath.AntiCollapse.SecondOrder.SharedMemoryMasking` 构建通过。

#### 2.2.14.16 小 batch 鲁棒重构：psi_var 接 M̄ / DINO centering EMA / readout_unif 缓冲 / 默认配置（推导 + Lean 验证，已落地）

> **动机**：前几轮训练在小 batch（microbatch $B=2$、`grad_accum` 默认 1）下统一表现差。审计发现反塌缩统计量的估计口径不一致：token / align / h / pooled 四个空间已走 M̄（$B_{\text{eff}}=\text{grad\_accum}\cdot B$），但 **psi 输出 $Z^*$ 的方差正则（防线 3）仍在纯 per-microbatch 上算**；DINO centering 的每次更新用瞬时 $t.\text{mean}(0)$（仅 $B$ 样本）；`readout_unif` 无缓冲；且默认 `grad_accum=1` 使 M̄ 的 $B_{\text{eff}}$ 扩展完全未生效。本节给出四处改动的数学推导与 Lean 门禁，均不破坏 $Z$ 连续性、不引入语义量化瓶颈、保持 M5 塌缩排除。Lean 形式化文件：[`BatchRobustRefactor.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/BatchRobustRefactor.lean)（namespace `BatchRobustRefactor`），整项目 `lake build` 全绿。

##### 2.2.14.16.1 改动 (A)：psi_var 接入 M̄（新增私有 space "psi"）

当前 `psi_losses` 中 `var_i = variance_loss(img_star)` 直接对当前 microbatch 做 `x.var(dim=0)`（[losses.py](file:///home/simon-ma/JEPA/training/losses.py) 原 L380），与 token / align / h / pooled 四道防线（均 `memory_bank.observe` + `var_from_moments`）口径不一致。$B=2$ 时跨样本方差估计噪声极大，$\mathrm{relu}(1-\sigma)$ 的逃逸梯度方向随机抖动，防线 3 失效。

**改动**：把 `img_star` / `txt_star` 也 `observe` 进 M̄（新增 space `"psi"`），用 `var_from_moments` 在 $B_{\text{eff}}$ 上估计。设历史窗口矩为 $(n_A,\mu_A,C_A)$（detach 常数）、当前 microbatch 为 $(n_B,\mu_B,C_B)$（承载梯度），Chan 合并给出并集矩。

- **命题 A1（M1 实例化，等价性）**：合并矩的中心化 Gram 精确还原「历史 ∪ 当前」的并集 Gram（`m1_matrix_gram`），故 `var_from_moments`（逐维 $\mathrm{relu}(1-\sqrt{C_{jj}/n})$）在合并矩上 $\equiv$ `variance_loss` 在并集上直接计算。psi 与其余四空间走同一合并公式，不是新估计量。
- **命题 A2（M2 实例化，梯度局部性）**：逃逸梯度只回传当前 microbatch（`m2_grad_wrt_mB2`，导数 $=2(\text{pooled\_var}-\tau)/(n_A+n_B)$，只含历史常数与当前聚合），历史原始样本不出现在导数中——不产生陈旧梯度回传。
- **命题 A3（M3b 实例化，无陈旧掩盖）**：M̄ 的 ema 尺度是遗忘型 EMA（凸组合，`m3_stays_below`），陈旧高值不会被永久记住掩盖当前塌缩；包络 $c<\tau$ 时每步损失严格正（`m3b_no_stale_masking`）。
- **命题 A4（M5 实例化，塌缩排除保持）**：psi 是第 5 个**私有**（per-modality / per-space）逃逸项，M5 的塌缩排除不变——任一空间 $\sigma=0\Rightarrow$ 联合逃逸损失 $>0$，正权重门控只改幅度不改零点（`m5_family_excludes_collapse`）。与 §2.2.14.15 否定结论不冲突：psi 是私有矩，不是共享矩。

**前提核对**：$Z$ 保持连续（矩是统计量，不参与变量替换）；不引入语义量化瓶颈；反塌缩约束（M5）保持。✅

##### 2.2.14.16.2 改动 (B)：DINO centering 改为「窗口池化均值 → 跨 step EMA」

当前 `DINOHead.teacher_forward` 每 microbatch 用 $t.\text{mean}(0)$（仅 $B$ 样本）更新 centering，$B=2$ 时均值方差大。虽已有动量 0.9 跨 step 平滑，但每次喂入的仍是 $B$ 样本估计。

**改动**：(1) 每 microbatch 把教师投影 $t$（detach）累积进窗口缓冲；(2) 每 optimizer step 末（梯度累积窗口完整后）用窗口池化均值 $\bar\mu_t$（在 $B_{\text{eff}}$ 上，Chan 合并 = 均匀并集均值）对 centering 做**一次** EMA 更新：
$$c_{t+1}=m\,c_t+(1-m)\,\bar\mu_t,\qquad m\in[0,1),$$
$m=0$ 退化为瞬时 centering（旧行为），$m=0.9$（默认 `dino_center_momentum`）跨 step 平滑。教师目标仍用**滞后一步**的 $c_t$（标准 DINO 行为）。

- **命题 B1（互补等价）**：令 $\alpha=1-m$，则 $c_{t+1}=\alpha\bar\mu_t+(1-\alpha)c_t$，即 `EmaVarianceEstimator.ema α`。EMA 估计量的全部既有性质（闭式、初值消失、方差衰减）自动迁移。
- **命题 B2（平稳偏差闭式）**：若每步 $\bar\mu_t\equiv\bar\mu$（平稳），则 $c_t-\bar\mu=m^t(c_0-\bar\mu)$——偏差按 $m^t$ 几何衰减。
- **命题 B3（渐近无偏）**：$m\in[0,1)$ 时 $c_t\to\bar\mu$（`init_term_tendsto_zero`，$|m|<1$）。⇒ EMA centering 与「真值 $\bar\mu$ centering」的期望偏差 $\to0$。
- **命题 B4（信号期望保持 ⇒ 塌缩不动点不变）**：DINO 教师目标依赖 $\mathbb E[t_c-c_t]$；平稳下 $\mathbb E[c_t]=\bar\mu+m^t(c_0-\bar\mu)\to\bar\mu$，故 $\mathbb E[t_c-c_t]\to\mathbb E[t_c]-\bar\mu$——与用真值 centering 的期望结构**相同**。centering EMA 只降噪声、不改目标期望 ⇒ DINO 塌缩不动点（依赖 $\mathbb E[\text{偏差}]=0$ 跨类）不变。
- **命题 B5（稳态方差降低）**：权重平方和 $\to 1/(1-m^2)=1/((1-m)(1+m))$（`weight_sq_sum_tendsto`）；结合独立观测方差可加性，稳态 $\mathrm{Var}(c_t)\to\frac{1-m}{1+m}\mathrm{Var}(\bar\mu)<\mathrm{Var}(\bar\mu)$（$m\in(0,1)$）——centering 估计方差降到 $\frac{1-m}{1+m}$ 倍，小 batch 噪声被压。

**前提核对**：centering 是教师目标的平移（连续），不改变 $Z$；$B_{\text{eff}}$ 池化是 M1 已验证的 Chan 合并；塌缩不动点保持（B4）。✅

##### 2.2.14.16.3 改动 (C)：readout_unif 接入跨 microbatch 缓冲

当前 `readout_unif` 直接对当前 microbatch 的 readout 做 `uniformity_loss`（无缓冲），$B=2$ 时仅一对、梯度方差极大；而 `align_unif` 已用 `_ac_buf_{i,t}$ 拼到 $B_{\text{eff}}$。

**改动**：新增 `_ac_buf_readout_{i,t}`，把历史 readout（detach）与当前拼接，在 $B_{\text{eff}}$ 上算均匀性（与 `align_unif` 同语义）。

- **命题 C1（缓冲保持逃逸）**：缓冲上 `unifLoss` 在「存在一对不同值」时严格 $<0$（逃逸）、全同时 $=0$（塌缩）（`unifLoss_nonconstant_neg`）。
- **命题 C2（超集单调）**：当前 batch 非恒定 ⇒ 缓冲（超集）非恒定（非恒定在单射下逆向保持）。⇒ 拼接历史不会把非塌缩当前 batch 误判为塌缩（不掩盖逃逸）；若缓冲全同（历史与当前都塌缩），由 (A) 的 M5 方差项兜底。

**前提核对**：均匀性是逐对距离的连续函数（保 $Z$ 连续，`unifLoss_continuous`），不引入量化；塌缩排除保持（`combined_excludes_collapse`）。✅

##### 2.2.14.16.4 改动 (D)：默认配置切换（激活已验证机制，不新增命题）

- **默认 `readout_pool = "attn"`**：均值池化把跨样本读出方差按 $1/N$（最坏 $1/N^2$）稀释，是结构性塌缩倾向（fresh-init readout_cos≈0.94）；而对抗它的逃逸项全在 batch 维估计，batch 越小逃逸信噪比越低。AttnPool（可学习 query + SDPA）从根上恢复读出方差，命题 A 已证保 $Z$ 连续、$[B,d]$ 契约不变（`ReadoutCollapse/AttentionPooling.lean`）。mean 是 attn 均匀权重的特例，向后兼容。
- **默认 `grad_accum ≥ 4`**：M̄ 的 window 尺度每 optimizer step 重置（`_reset_ac_buffer`），$B_{\text{eff}}=\text{grad\_accum}\cdot B$。默认 1 时 window 恒只有当前 microbatch，M̄ 的 $B_{\text{eff}}$ 扩展完全未生效。提至 4 让 token / align / h / pooled / psi 全部反塌缩统计在 $B_{\text{eff}}$ 上估计。
- **默认非零 `mbar_ema_fast_alpha` / `mbar_ema_slow_alpha`**：两者 =0 时 fast==slow、$\Delta_m\equiv0$，DS 双时间常数诊断（§2.2.14.3，`DualTimeScale` 已验证）完全未工作。设 fast=0.1 / slow=0.01 激活分布漂移自参照信号。

##### 2.2.14.16.5 Lean 门禁表

| 命题 | 内容 | 依赖 | Lean 定理 | 状态 |
|---|---|---|---|---|
| A1（§.1） | M̄ 合并矩还原并集 Gram（psi_var ≡ 并集方差） | `m1_matrix_gram` | `BatchRobustRefactor.a1_psi_mbar_recovers_union_gram` | ✅ 已证 |
| A2（§.1） | psi_var 梯度只回传当前 microbatch | `m2_grad_wrt_mB2` | `a2_psi_var_grad_local` | ✅ 已证 |
| A3（§.1） | ema 尺度无陈旧掩盖 | `m3b_no_stale_masking` | `a3_psi_ema_no_stale_masking` | ✅ 已证 |
| A4（§.1） | 加 psi 后 M5 塌缩排除保持 | `m5_family_excludes_collapse` | `a4_psi_additive_preserves_collapse_exclusion` | ✅ 已证 |
| B1（§.2） | centering EMA ≡ `ema(1-m)` | `EmaVarianceEstimator.ema` | `b1_eq_ema` | ✅ 已证 |
| B2（§.2） | 平稳偏差 $c_t-\bar\mu=m^t(c_0-\bar\mu)$ | 归纳 + ring | `b2_stationary_bias` | ✅ 已证 |
| B3（§.2） | $m\in[0,1)$ 时 $c_t\to\bar\mu$（渐近无偏） | `init_term_tendsto_zero` | `b3_asymptotically_unbiased` | ✅ 已证 |
| B4（§.2） | $\lvert c_t-\bar\mu\rvert=\lvert m\rvert^t\lvert c_0-\bar\mu\rvert$（信号期望保持内核） | `abs_pow` / `abs_mul` | `b4_bias_abs_decays` | ✅ 已证 |
| B5（§.2） | 权重平方和收敛 ⇒ 稳态方差降为 $\frac{1-m}{1+m}$ 倍 | `weight_sq_sum_tendsto` | `b5_weight_sq_sum_converges` | ✅ 已证 |
| C1（§.3） | 缓冲上非恒定 ⇒ unifLoss<0（逃逸） | `unifLoss_nonconstant_neg` | `c1_buffer_uniformity_escape` | ✅ 已证 |
| C2（§.3） | 超集嵌入保持非恒定（不掩盖逃逸） | 一阶逻辑 | `c2_superset_preserves_nonconst` | ✅ 已证 |

**结论**：(A)(B)(C) 经 Lean 验证不破坏 $Z$ 连续性、不引入语义量化瓶颈、保持 M5 塌缩排除；(D) 激活已验证机制。按 AGENTS.md 门禁准予落地。

#### 2.2.15 盲区审计：slow-feature collapse 与时间维条件信息塌缩（借鉴 H-JEPA 附录 L / Sobal 2022）

**（Lean 形式化：`AntiCollapse/Temporal/TimeRepulsion.lean`，全部无 sorry / 无新增公理；与 §1.0 对照表一致。本节是**审计 + 推导 + 候选方向**，不含任何代码改动；落地前须通过本节门禁，否定即按 AGENTS.md 规则 3 停止。）**

##### 2.2.15.1 问题来源：H-JEPA 揭示的 JEPA 固有归纳偏置

H-JEPA（[arXiv:2610.06805](https://arxiv.org/abs/2610.06805)，LeCun 团队 2026）附录 L 与 Sobal et al.（[arXiv:2211.10831](https://arxiv.org/abs/2211.10831)，2022）指出一个 JEPA 预测目标的**固有归纳偏置**：预测损失 $\|f(z_t,a_t)-z_{t+1}\|^2$ 天然奖励「最可预测」的特征，而「可预测」等价于「跨时间最慢变」。当数据中最慢的特征是**固定背景噪声**（跨时间不变、跨 episode 独立重采样）时，存在一个使预测损失与所有边缘正则**同时归零**的平凡解：

- 编码器直接复制固定噪声：$g_\phi(o_t)=s\sim\mathcal N(0,\sigma^2 I)$，故 $z_t=z_{t+1}=s$；
- 前向模型收敛到恒等：$f_\theta(s,a)=s$。

此时预测损失 $=\|s-s\|^2=0$，方差损失 $=0$（$\sigma$ 足够大时 $\mathrm{Var}=\sigma^2>\gamma$），协方差损失 $=0$（噪声跨 episode 独立），总损失 $=0$——**但 $Z$ 完全不携带任务信息**（只编码了背景噪声，移动目标的位置已丢失）。这就是 **slow-feature collapse**：表征塌缩到最慢（最易预测）的固定特征。

##### 2.2.15.2 盲区精确定位：现有体系全部作用在边缘统计

把 §2.2.10–§2.2.14 的全部反塌缩机制按「约束什么」审计：

| 机制（出处） | 约束对象 | 是否约束时间维条件 $p(Z_{t+1}\mid Z_t,a_t)$ |
|---|---|---|
| var / gauss / cov / Bures / log-det（§2.2.4 / §2.2.9） | 边缘协方差 $C$ 的谱 | ❌ 否 |
| 谱势族 / GSP（§2.2.10 / §2.2.11） | 单对称矩阵谱 → 目标集 | ❌ 否 |
| 核 MMD / 均匀性 / score 匹配（§2.2.9 / §2.2.12） | 边缘分布形状 $p(Z)$ | ❌ 否（边缘核均值由边缘多重集决定） |
| 核谱势族（§2.2.13） | 中心化核 Gram $K_c^k$ 的谱 | ❌ 否（$K_c$ 由边缘多重集决定） |
| 跨样本锚点 / Gram-anchor（§2.2.8） | 学生 vs 冻结参考的**跨样本**距离 | ❌ 否（跨样本，非单样本时间维） |
| 累积记忆 $\bar M$（§2.2.14） | 跨 step 的**边缘**统计估计（$\mu,C$） | ❌ 否（估计的仍是边缘量） |

**结论**：现有体系的每一条机制都只约束**边缘** $p(Z)$ 或某个由边缘样本决定的矩阵的谱，**没有一条直接约束单样本沿时间的条件依赖 $Z_{t+1}\mid Z_t$**。slow-feature collapse 恰是条件层面的退化——$Z_{t+1}$ 与动作/历史无关（$Z_{t+1}=Z_t$），但边缘 $p(Z)$ 完全健康。因此**仅靠现有边缘正则，无论怎么调权、升级到全分布（核），都无法排除它**。这不是调参问题，是体系覆盖的盲区。

> 与项目实测现象的关联：项目记忆记录的「$h$ 空间读出塌缩：编码器学到位置共模、$z.\mathrm{mean}$ 抹平跨样本差异」「align 投影 $\sigma$ 被 align 拉力锁死在低位」，部分符合 slow-feature collapse 的画像——模型选了最易预测的慢方向（位置共模 / 固定背景），丢失跨样本与动态信息；而 gauss 在 $\sigma\to0$ 处梯度消失（`totalLoss_deriv_at_collapse`，已 Lean 验证）使边缘逃逸推不动。现有修复（readout 前移、token IPR、score_anchor、累积记忆）缓解了**边缘**塌缩，但未显式防御**时间维条件**退化。

##### 2.2.15.3 可判定代理：时间退化（time degeneracy）

直接证明「时间退化 ⇒ $I(Z;Y)=0$」需测度论（互信息定义，同 README 问题 4 口径），本仓库 Lean 不覆盖。采用**纯代数可机器检验的代理**：

**定义**。一个时序表征 batch $Z=\{z^{(i)}_t\}$（$n$ 样本、$T$ 帧）是**时间退化**（time-degenerate）当且仅当

$$\Delta(Z):=\sum_{i=1}^n\sum_{t=1}^{T-1}\|z^{(i)}_{t+1}-z^{(i)}_t\|^2=0\quad\iff\quad\forall i,t,\ z^{(i)}_{t+1}=z^{(i)}_t.$$

若 $Z$ 时间退化，则每个样本的表征沿时间恒定 ⇒ 不可能编码任何随时间 / 动作变化的信息 ⇒ 是 slow-feature collapse 的代数核心。这把「条件信息丢失」归约为「帧间差分平方和为零」，纯 $\mathbb R$ 代数可判定（`TimeRepulsion.roughness_eq_zero_iff_const`，$d$ 维向量版；标量版见 `roughness_d1_eq_scRoughness`）。

##### 2.2.15.4 定理 SFC-1：边缘正则无法区分时间退化（有限 witness，已 Lean 验证）

下面两个等价 witness 都已在 `TimeRepulsion` 中形式化（纯 $\mathbb R$ 代数，无测度论）：

**Witness A（单序列时间重排，`witness_same_marginal_diff_roughness`）**。取标量序列（$d=1$）、$T=3$：

- $\mathrm{witA}=[0,1,0]$，$\mathrm{witB}=[0,0,1]$；
- 边缘多重集 $\{0,1,0\}=\{0,0,1\}$（顺序无关，`multiset_perm_eq`）⇒ **任何仅依赖边缘多重集的损失**（均值、任意阶矩、协方差谱、GSP、核 MMD、核谱势）在二者上取值相同；
- 但时间差分能量（`scRoughness`）不同：$\Delta(\mathrm{witA})=2$，$\Delta(\mathrm{witB})=1$（`witA_roughness` / `witB_roughness`）。

**Witness B（批量盲区分离，`cross_sample_blind_spot`，更强、直接对应项目实测 regime）**。取 $B=2$ 样本、每条样本时间上恒定（分别取常数 $0$ 与 $1$）：

- 交叉样本边际方差 $=0.25>0$（`colSamples_cross_var_pos`）⇒ 说明交叉样本维度有变异，**可能避免“所有输出完全相同”的常数检测，但并不意味着目标为 1 的 gauss/cov 已零损失或健康**；
- 但每条样本的 `scRoughness` $=0$（`colSamples_each_roughness_zero`）⇒ **样本内时间维完全塌缩**，边缘正则未检出。

> 直观的等价构造（不改变结论）：$n=2$ 样本、$T=2$ 帧，退化 batch $X_c=\{(a,a),(b,b)\}$ 与健康 batch $X_h=\{(a,b),(b,a)\}$ 的边缘多重集均为 $\{a,a,b,b\}$，但 $\Delta(X_c)=0$、$\Delta(X_h)=2(a-b)^2>0$。这是 Witness A 的批量改写，代数等价。

**推论**：仅靠边缘正则的反塌缩体系，在「时间退化」与「时间非退化」的 batch 上可给出完全相同的边缘损失 ⇒ 无法排除时间退化 ⇒ **无法防御 slow-feature collapse**。这是现有体系的真实盲区，升级到全分布（核）也不闭合——因为核机制作用在**边缘**多重集上，而退化/非退化 batch 的边缘多重集可以相同（Witness A）。

> 这个 witness 与 §2.2.12/§2.2.13 的 witness 形成**互补三联**：§2.2.12 证「二阶不可区分但核 MMD 可区分」（阶数轴），§2.2.13 证「二阶谱不可区分但核谱可区分」（谱轴），本节证「**边缘（含核）不可区分但时间维可区分**」（条件轴）——三者分别精确刻画现有体系在阶数、谱、条件三个正交轴上的边界。

##### 2.2.15.5 定理 SFC-2：time repulsion 是正交于边缘的有效 barrier

**定义**（帧间差分能量，对 $d$ 维向量取范数平方，标量即平方）：

$$\mathcal L_{\text{repel}}(Z):=\frac{1}{n(T-1)}\sum_{i=1}^n\sum_{t=1}^{T-1}\|z^{(i)}_{t+1}-z^{(i)}_t\|^2.$$

**性质**（纯 $\mathbb R$ 代数，已 Lean 验证）：

1. **非负**：$\mathcal L_{\text{repel}}(Z)\ge 0$（`TimeRepulsion.roughness_nonneg`）。
2. **零集刻画**：$\mathcal L_{\text{repel}}(Z)=0\iff Z$ 时间退化（$\forall t,\ z_{t+1}=z_t$）——非负项和为零 ⟹ 每项为零（`TimeRepulsion.roughness_eq_zero_iff_const`）。
3. **区分边缘不可区分的 witness**：Witness A/B 上 $\mathcal L_{\text{repel}}$ 取不同值 ⇒ **time repulsion 能检出边缘体系漏掉的退化**（`TimeRepulsion.witness_same_marginal_diff_roughness` / `cross_sample_blind_spot`）。
4. **屏障方向**：作为损失项加入总损失、权重 $\lambda<0$ 时，含时变的表征严格优于时间常数（塌缩）表征（`TimeRepulsion.barrier_prefers_variation`）。
5. **小 batch 友善**：批量 $\mathcal L_{\text{repel}}$ 按序列分解，塌缩 floor 不随 batch 缩小（区别于 gauss/cov 的批协方差秩亏），`TimeRepulsion.batchRoughness_zero_iff`。

##### 2.2.15.6 但：纯 time repulsion 不能作「健康 = 0」目标，须用 hinge 下界

健康解 $X_h$ 的 $\mathcal L_{\text{repel}}>0$。若把它当作要最小化到 0 的损失，会与 §3.13 的**慢特征保护**冲突：慢特征（大特征值 $a_s\to1$）跨时间变化缓慢 ⇒ 帧间差分小 ⇒ 被惩罚。

正确形式是 **hinge 下界**（只惩罚帧间差分**过小**，不惩罚正常慢变）：

$$\mathcal L_{\text{repel}}^{\text{hinge}}(Z):=\frac{1}{n(T-1)}\sum_{i,t}\max\!\big(0,\ \tau-\|z^{(i)}_{t+1}-z^{(i)}_t\|^2\big),\qquad \tau>0.$$

**性质**（已 Lean 验证）：

- 时间退化（$\|\Delta z\|^2=0<\tau$）⇒ 未归一化的 $\sum_{t=1}^{T}\max(0,\tau-\|\Delta z_t\|^2)=T\tau>0$（`hingeRoughness_pos_when_const`，Lean 的 `T` 是差分步数）；若采用式 (2.2.15) 的 $1/[n(T-1)]$ 批量平均且 $n=1$，则值为 $\tau$，不是 $T\tau$；一般再除以 $n$。两种归一化都保持严格正，但数值 floor 不可混用；
- 健康慢变（$\forall t,\ \|\Delta z_t\|^2\ge\tau$）⇒ 每帧贡献 $0$ ⇒ $\mathcal L_{\text{repel}}^{\text{hinge}}=0$（**不惩罚**，与慢特征保护兼容，`TimeRepulsion.hingeRoughness_zero_above_threshold`）；
- 非负、连续（$\max(0,\cdot)$ 连续）⇒ 保持 §2.6 的 $Z$ 连续性契约，不引入量化瓶颈（`TimeRepulsion.hingeRoughness_nonneg` / `hingeRoughnessFinD_continuous`）。

##### 2.2.15.7 与慢特征保护（§3.13）的兼容性：正交的两个轴

这是落地前必须厘清的关键张力，结论是**兼容**：

- §3.13 慢特征保护作用在**谱维度**：抬升大特征值 $a_s$ 的留存（`slow_retention_lifted`），让慢特征不被收缩湮灭；
- time repulsion hinge 作用在**时间维**：给帧间差分设下界 $\tau$，只排除完全退化 $\Delta z=0$。

二者不冲突：慢特征跨时间变化缓慢但**非退化**（$\|\Delta z\|^2\ge\tau$）时 hinge 不激活；只有 $Z_{t+1}=Z_t$（信息完全不随时间流动）才触发。谱夹层下界 $\delta$（§3.7.3，`sandwich_strictly_stronger_than_rho_lt_one`）保证单步收缩不湮灭信息（$a\ge\delta>0$），与时间维下界 $\tau$ 是**不同轴**的约束：$\delta$ 管「单步映射不把信息打没」，$\tau$ 管「表征沿时间不冻结」。

##### 2.2.15.8 与跨模态对齐的关系：项目已有「广义逆动力学」barrier

项目是无监督多模态，没有显式动作标签。但**跨模态对齐损失本身已部分扮演逆动力学 barrier**：从图像 $z$ 预测文本 token（或反之）强制 $z$ 携带与另一模态相关的信息——固定背景噪声预测不出文本，故对齐信号强时已部分防御 slow-feature collapse。但它的局限：

1. 对齐是**跨样本**约束，不直接约束**单样本的时间维变异**——若所有样本都塌缩到同一固定噪声，对齐损失仍可能低（样本间对齐但信息丢失）；
2. 当某模态的动态信号弱（短文本、静态图像），对齐 barrier 不足——与项目观察到的「文本模态塌缩远重于图像」吻合。

因此 time repulsion hinge 是与对齐**正交的补充**，不替代对齐；二者叠加覆盖「跨样本信息」与「单样本时间信息」两个方向。

##### 2.2.15.9 诚实边界

1. **Lean 覆盖**：只证了**区分方向**的代数核心——「边缘多重集相同 ⇒ 边缘损失不可区分；时间差分不同 ⇒ time repulsion 可区分」。「时间退化 ⇒ $I(Z;Y)=0$」的信息论完备方向需测度论（互信息 / 条件互信息的连续定义），与 README 问题 4 同口径，**以 prose 记录，不夸大为已形式化**。
2. **落地风险未验证**：hinge 的最优 $\tau$、与预测损失 / 对齐损失的权重平衡、是否引入新的训练不稳定（如把帧间噪声放大），需实验验证（同 §2.2.11/§2.2.12 的边界声明）。本节只确立「它是现有体系盲区的有效数学 barrier」，不宣称「落地必改善」。
3. **不替代边缘正则**：time repulsion 防御的是**正交盲区**（时间维条件退化），边缘正则继续防御边缘塌缩（常数 / 低秩 / 模态）。二者必须叠加，单独使用任一方都有盲区。

##### 2.2.15.10 落地门禁（按 AGENTS.md 规则 3，缺一不可）

在任何代码实现前，必须：

| 步骤 | 内容 | 状态 |
|---|---|---|
| 1 | math.md 推导完成（本节） | ✅ |
| 2 | Lean 形式化验证 SFC-1（边缘不可区分）/ SFC-2（repel 区分）/ hinge 性质，无 sorry，`lake build` 通过 | ✅（`AntiCollapse/Temporal/TimeRepulsion.lean`，hinge 部分为本次新增） |
| 3 | 实验验证：hinge 在小 batch 下不引入不稳定、表征信息含量（探针 / 下游任务）改善 | ⏳ 未做；否定即停止，不得落地 |
| 4 | 与现有课程门控（§3.4.2 四阶段）的兼容性：S1（先写 / 建 Z）阶段是否应关闭 repel hinge（避免在建 Z 期惩罚必要的慢启动） | ⏳ 待设计，参照 score_anchor 的「全程开启 + 冷启动小非零初始化」策略（score 头 $\mathcal N(0,0.02^2)$ 初始化 + `score_anchor_start` 默认 0.0 与课程解耦） |

### 2.3 纤维几何与数据处理不等式（验证有损性）

**(a) 离散码率的硬上界。**
$T$ 取值于有限集 $\mathcal{V}^L$，故

$$H(T) \le L \log_2 |\mathcal{V}|. \tag{1}$$

输出词表大小 $|\mathcal{V}|$ 与序列长度 $L$ 都是**规模相关的超参数**、不是固定常数：冒烟用字符级 `CharTokenizer`（[synthetic.py](file:///home/simon-ma/JEPA/data_prepare/synthetic.py)，$|\mathcal{V}|$ 为合成语料字符集大小、$L=\text{text\_len}=16$）；大模型接现成 tokenizer（LLaDA 等，$|\mathcal{V}|\sim10^5$，见 §2.2.7）。`[MASK]` 只出现在输入上下文、从不进入输出文本，故输出词表为 $|\mathcal{V}|$。于是

$$H(T) \le L \log_2 |\mathcal{V}|. \tag{2}$$

这是一个**与 $Z$ 无关、仅由 $(L,|\mathcal{V}|)$ 决定的有限上界**；它随规模伸缩（冒烟 $L=16,|\mathcal{V}|\approx20$ 时约 $69$ bit；$L=1024,|\mathcal{V}|=10^5$ 时约 $17$ kbit，完整演算见 §2.8）。

**(b) $T$ 是 $Z$ 的确定函数。**
因 $T = g(Z)$，给定 $Z$ 时 $T$ 完全确定，$H(T\mid Z)=0$，故

$$I(Z;T) = H(T) - H(T\mid Z) = H(T) \le L\log_2|\mathcal{V}|. \tag{3}$$

**(c) 连续潜变量的量化熵无界。**
设 $Z$ 有密度。将 $Z$ 量化到分辨率为 $\delta$ 的网格，得离散变量 $Z_\delta$。$Z$ 有 $Ld$ 个实数维度，高分辨率极限下（单位统一为 bit）

$$H(Z_\delta) \approx h(Z) + Ld \log_2 \frac{1}{\delta} \;\xrightarrow{\delta \to 0}\; +\infty. \tag{4}$$

例如 $\delta = 10^{-2}$ 时量化熵增量项 $Ld\log_2 100 \approx 6.64\,Ld$ bit；只要 $d \log_2(1/\delta) > \log_2|\mathcal{V}| - h(Z)/L$（右端随 $\delta\to0$ 趋于 $\log_2|\mathcal{V}|$，几乎总成立，见 §2.8），(4) 就远超 (2)，$\delta\to0$ 时 $H(Z_\delta)\gg H(T)$。这里不能丢掉 $h(Z)/L$ 项：$h(Z)/L=O(d)$，在中等 $\delta$ 下与 $d\log_2(1/\delta)$ 同阶，仅在 $\delta\to0$ 极限下才可忽略。

**(d) 数据处理不等式。**
$Z_\delta$ 与 $T$ 都是 $Z$ 的函数，构成 Markov 链 $Z_\delta \leftarrow Z \to T$（$Z$ 为公共父节点）。由**数据处理不等式**，

$$I(Z_\delta;T) \le I(Z;T) \le L\log_2|\mathcal{V}|. \tag{5}$$

当 $\delta$ 足够小时 $H(Z_\delta) > I(Z_\delta;T)$，于是

$$H(Z_\delta \mid T) = H(Z_\delta) - I(Z_\delta;T) \ge H(Z_\delta) - L\log_2|\mathcal{V}| > 0. \tag{6}$$

> **结论**：给定文本 $T$，$Z$ 在精细分辨率下仍有正的条件熵——存在 $T$ 无法确定的 $Z$ 的细节。$T$ 对 $Z$ 的描述是**严格有损**的，这是不依赖任何训练假设的信息论事实。

**(e) 纤维（fiber）视角。**
$g$ 把潜空间划分成 $|\mathcal{V}|^L$ 个格子

$$\mathcal{F}_t = g^{-1}(t) = \{ z : g(z) = t \},\qquad t \in \mathcal{V}^L .$$

文本只报告 $T$ 落在哪个格子，格子内部的变异不可见。任何由 $T$ 重建 $Z$ 的估计器 $\hat Z(T)$ 都满足 MMSE 下界

$$\mathbb{E}\big\| Z - \hat Z(T) \big\|^2 \;\ge\; \mathbb{E}\big\| Z - \mathbb{E}[Z\mid T] \big\|^2 \;=\; \sum_{j=1}^{Ld} \mathbb{E}\,\mathrm{Var}(Z_j \mid T). \tag{7}$$

> **结论**：失真来自**纤维内变异**，纤维粗细由码本大小 $|\mathcal{V}|^L$ 与潜空间几何共同决定。词表越小、序列越短，纤维越粗。

### 2.4 率失真地板与模态不对称

> **【实现状态 · 已移除】** 本节率失真分析所对应的压缩实现（token 层 $\rho$ 压缩与率失真训练项）已从代码中移除；推导保留为归档，供未来压缩设计参考。

率失真函数

$$R(D) = \min_{p(\hat z \mid z):\ \mathbb{E}[d(Z,\hat Z)] \le D} I(Z;\hat Z) \tag{8}$$

关于 $D$ 单调不增；对连续 $Z$（有密度、$d$ 取平方误差）有 $R(0) = +\infty$。全文固定 $d$ 为平方误差；若各维尺度差异大，可先按维度方差归一化（马氏距离）。

**文本通道。** 以 $T$ 为描述，任何重建 $\hat Z(T)$ 满足

$$I(Z;\hat Z) \le I(Z;T) = H(T) \le L\log_2|\mathcal{V}|. \tag{9}$$

因此

$$R(D_T) \le L\log_2|\mathcal{V}|
\quad\Longrightarrow\quad
D_T \ \ge\ D^{\star} := \inf\{\, D : R(D) \le L\log_2|\mathcal{V}| \,\}. \tag{10}$$

由 $R(0)=+\infty$ 得 $D^{\star}>0$。注意 $R^{-1}$ 是多值的，故必须用上述"下确界失真"定义，而不能写成简单的反函数（严格说 $R$ 定义域上的极值应取 $\inf$；对连续源 $R$ 连续、下确界可达，故 $\inf$ 即 $\min$）。这把"有损"从定性变成了可计算的量：词表越小、序列越短，$D^{\star}$ 越高。

**视觉通道对比。** 对 $Ld$ 维、每维方差 $\sigma^2$ 的连续源，高斯情形下

$$R_{\text{vis}}(D) = \frac{Ld}{2}\log_2\frac{\sigma^2}{D}, \qquad 0 < D \le \sigma^2, \tag{11}$$

即失真可随码率任意趋近 $0$。文本通道的码率上限 $L\log_2|\mathcal{V}|$ 与 $D$ 无关，因此

$$D_{\text{vis}}(B) \xrightarrow{B\to\infty} 0,
\qquad
D_{\text{text}}(B) \ge D^{\star} > 0
\quad(\text{固定 } L,\ |\mathcal{V}|). \tag{12}$$

> **结论**：图像、视频是"连续对连续"的通道，可以在高码率下逼近无损；文本是"离散有限码本"的通道，存在与码率预算绑定的正失真地板。这就是命题 4 的严格版本。

### 2.5 确定性信息瓶颈——为什么是"摘要"而非随机丢弃

仅有损不足以称为"摘要"。经典信息瓶颈（Tishby 等，1999）为

$$\min_{p(t\mid z)}\ I(Z;T) - \beta\, I(T;Y), \qquad \beta > 0. \tag{13}$$

但本模型的 $g$ 是确定性映射，$H(T\mid Z)=0$，$I(Z;T)=H(T)$，压缩只来自码本基数、**不来自随机噪声**。因此正确的对象不是 (13)，而是**确定性信息瓶颈（DIB，Strouse & Schwab 2017）**的基数约束形式：

$$\max_{g:\ \mathcal{Z}\to\mathcal{C},\ |g(Z)| \le |\mathcal{V}|^L}\ I(g(Z);Y). \tag{14}$$

这里**不能写"$\beta\to\infty$ 的极限"**：在 (13) 中 $\beta\to\infty$ 会丢掉压缩项，最优解退化为 $T$ 是 $Z$ 的**无损编码**（任意可逆 $T$，含 $T=Z$；无限码率、零压缩），与目标恰好相反。(14) 把"码本基数不超过 $|\mathcal{V}|^L$"作为硬约束——注意约束的是 $g$ 的**像集** $|g(Z)|$ 而非陪域 $|\mathcal{C}|$；由 (1) 它蕴含 $H(g(Z))\le \log_2|g(Z)|\le L\log_2|\mathcal{V}|$，这才对应"固定词表 + 固定长度"的架构。

在 (14) 下，$T$ 是把 $Z$ 投影到离散码本、使语义互信息最大的量化器。要区分"语义"与"措辞"，需用 $Y$ 对**码率**做分解。注意式 (15) 是互信息定义式 $I(T;Y)=H(T)-H(T\mid Y)$ 的重排，对**任意**两个离散变量 $(T,Y)$ 恒成立、**不要求**它们同为 $Z$ 的函数；

$$H(T) \;=\; \underbrace{I(T;Y)}_{\text{语义码率}} \;+\; \underbrace{H(T\mid Y)}_{\text{措辞码率}}. \tag{15}$$

两个不同的量必须分清：

- **保留了什么**：$I(T;Y)$ 是文本携带的语义比特；$H(T\mid Y)$ 是与语义无关的表面形式（措辞）比特。
- **丢掉了什么**：$H(Z\mid T)$ 是潜空间中未被文本确定的细节，对应 (7) 的纤维内变异。

"摘要"的精确含义是：$I(T;Y)/H(T)$ 高（码率主要花在语义上），同时 $H(Z\mid T)$ 大（细节大量丢失）。注意 $I(Z;T)$ 是**保留**的量，丢弃量是 $H(Z\mid T)$，二者不可混淆。

> **结论**：文本不是任意量化，而是在固定码率约束下最大化语义互信息 $I(T;Y)$ 的瓶颈变量。这解释了"语义在、措辞丢"的两种读法：若指生成文本的表面形式与真实文本不同，那是 $H(T\mid Y)$ 的差异；若指潜空间中的精细信息无法恢复，那是 $H(Z\mid T)$。

### 2.6 不可压缩内容的生成元化压缩

> **【实现状态 · 已移除】** 本节描述的压缩子系统（`RhoCompressor` / `LinearMemory` / `CalibrationLayer`、方向 A–D 训练项、率失真正则、课程 $\rho$ 调度及全部 `rho_*`/`calib_*` 配置）已在重构前从 `model/` 与 `training/` 整体删除，以防与未来新压缩结构交叉。下文推导与 Lean 命题（含 §2.6.1）**保留为归档**，供未来设计参考；当前代码无对应实现。

§2.5 的 DIB 预设"存在 $H(Z\mid Y)$ 可丢"。但当样本是已被人类压到极致的**定理/公理**时，$H(Z\mid Y)\approx 0$——没有无关细节可挤，再套信息瓶颈 $I(X;Z)\le R$ 会把 $I(Z;Y)$ 一起切掉。此时必须换思路：**不可压缩的只是"陈述文本"，不是"内容"**。一个公理的可预测性不在它自身句子里，而在它作为**生成元**产生的轨道里（它推出整个理论）。于是"压缩不可压缩内容"的正确对象不是那个句子，而是"把它识别成生成元"。

**信息论判断。** 把内容拆成"种子" $S$ 与"轨道" $O$（推论）：$H(\text{内容})\approx H(S)+H(O\mid S)$，且轨道可预测 $H(O\mid S)\to 0$（给定种子，推论被决定）。于是压缩 = **存储 $S$、按需生成 $O$**，码率从 $H(\text{内容})$ 降到 $H(S)$。这正是"规律折叠成转移算子"（§3.5）的压缩版：定理 = 算子空间 $\Omega$ 的一个生成元，其轨道由 $\Psi_h$ 重新生成、从不存储。

**两条途径与成熟方案。**

1. **自适应压缩率（成熟）**：按样本熵分配码率，高熵样本不硬压。神经压缩的**熵模型**天然内容自适应——码率 $-\log p(\hat z)$，不可压缩内容熵高、自动获得更多比特。落地件：Ballé et al. 2018（scale hyperprior）、Minnen et al. 2018（autoregressive priors）、Choi et al. 2019（conditional autoencoder 的 per-sample rate $\lambda$）。本框架对应：把码率分配做在 **token 层的丢/留与比特门控**上（见下文「创新编码」），而**不是**对潜空间 $Z$ 追加量化瓶颈——$Z$ 是浓缩后的精华，不再二次有损（见下文「接口契约」）。
2. **填充再压缩 = 生成元识别（半成熟）**：把种子展开成可预测轨道（"填充"），再压缩回种子（"再压缩"）。原型是 **DreamCoder**（Ellis et al. 2021，wake-sleep 库学习：学可复用原语库即生成元）；理论地基是 **MDL / Kolmogorov 复杂度**（最短描述 = 最短生成程序）。本框架对应：§3.7 的显式 CoT（展开）与折叠（压缩）。

**离散 token 场景：变速率压缩的两种形态。** 上文的"变速率压缩"（Ballé 式）原为连续信号设计，搬到 token 数据要区分两种形态：

1. **无损 token 压缩 = 语言模型 + 算术编码**。离散数据的熵模型就是语言模型 $p(x_i\mid x_{<i})$（categorical/softmax），码率 $R=-\sum_i\log p(x_i\mid x_{<i})$ 即每 token 的 NLL；"变速率"自动发生——可预测 token 花少比特、意外 token 花多比特，无需显式 $\lambda$。这是香农"预测=压缩"的离散域原生形态，LLM 训练已在隐式地做；依赖建模从"超先验捕空间依赖"退化为"自回归上下文捕序列依赖"。
2. **有损 token 压缩 = token 层的 $\rho$ 残差压缩，$Z$ 不量化**。token 已是离散、无连续潜变量可量化，故 Ballé 式管线不直接作用于原始 token；有损发生在**输入 token 层**，而非其后的潜空间：

$$x \xrightarrow{\ \text{按 }\rho\text{ 丢/留}\ } \tilde x \xrightarrow{\ E\ } Z\ (\text{精华，连续}) \xrightarrow{\ g\ } \hat x.$$

丢/留与比特由冗余度 $\rho=\|v-Mk\|^2$ 决定（见下文「创新编码」）；token 通道走无损（LM 熵模型），token 层走有损，$Z$ 完整保留。

**接口契约：$Z$ 保持连续，不施加量化瓶颈 $Q$。**（注：本节讨论的语义量化器 FSQ/VQ/RVQ 仅为备选参考，**非强制约束**；主表征路径以连续 $Z$ 为准。）三条理由：

1. **$Z$ 是精华，量化即二次有损**：本节的目标是让 $Z$ 完整承载 $I(Z;Y)$；若再对 $Z$ 施加 FSQ/VQ/RVQ，等于在已压好的精华上再砍一刀，与"有损只发生在 token 层"的定位直接矛盾。
2. **§4 的 Flow 阶段要求连续潜变量**：线性路径 $z_t=(1-t)z_0+tz_1$ 与速度场 $v_\psi$ 的连续回归都要求 $z_1\in\mathbb R^{L\times d}$；$Z$ 一旦离散化，生成退化为离散序列建模，串行深度从 $O(N)$ 恶化到 $O(L)$（§4.3(a)）。
3. **§3 的推理要求连续可微**：状态依赖算子 $\Psi_h$（§3.5）与 CoT 轨迹复合（§3.7）都在连续表征上做；离散瓶颈切断梯度，破坏不动点收敛性质。

编码器 $E$ 取 Transformer 或 Mamba（SSM）均可，**输出都是连续 $Z$**——SSM 里的 "discretization"（ZOH 数值离散化）是微分方程的积分步长处理，不是把输出变成离散符号。若确有存储/传输需求，要区分两类**性质不同的量化**：

1. **语义量化（FSQ / VQ / RVQ）**：把连续 $Z$ 映射到**有限码本索引**，改变表征语义、破坏连续可微，故不作主表征路径上的常设瓶颈，但**保留为备选测试方案**——是否在某处启用、对 loss 与下游的影响如何，需实测观察后再定。两种用法：(i) 作**序列化格式层**（仅落盘/传输时启用，读入后立即反量化回连续 $Z$，要求 $\|\hat Z-Z\|$ 低于阈值）；(ii) 作**实验性瓶颈**（在 §3/§4 某处插入，观察不动点/生成质量的退化幅度，若性价比可接受则保留）。
2. **数值精度量化（FP16 / FP8 / FP4，按需选择）**：只降浮点位宽、**保留 $Z$ 仍是连续实数**，是"运算/传输/存储层面的位宽压缩"而非"语义瓶颈"。位宽越低，$Z$ 的实际比特消耗越小，代价是数值精度与可微稳定性越弱。**可分层混合精度**——编码器层、表征层（$Z$ 与 $\Psi_h$）、解码器层不必统一精度，各自独立选择；判据是"哪层参数容量大、哪层降精度对 loss 的边际影响小（性价比高）"：对容量大且对精度不敏感的层优先降位宽（FP8/FP4），对承载关键语义/长程依赖的层保留高精度（FP16/BF16）。

两者都不改变主契约"$Z$ 全程连续、语义不量化"：语义量化是可测试的**备选方案**（实测证明某处瓶颈的 loss 代价可接受才保留），数值精度量化只降位宽、不改语义、且可按层差异化精度。量化瓶颈 $Q$ 属于实现现状，按本契约应降级为可选的 I/O 组件，主表征路径以连续 $Z$ 为准。

**熵是码率信号，可约损失才是取舍信号。** 前面用 $H(Z\mid Y)$ 表述"丢什么"，但没给出"如何测什么该留"。操作性判据要区分两个角色，**熵≠显著性**：

1. **熵 → 码率分配（rate）**：$H[p]$ 决定给每个 token/潜变量多少比特（变速率压缩），这是 Shannon 的原始用途——低熵少给比特、高熵多给比特；
2. **可约损失 → 取舍/写入判据（salience）**：决定"这块信息值不值得占容量"，用 $\Delta(z)=\mathrm{KL}(p^*\Vert p_{\theta,M})-\mathrm{KL}(p^*\Vert p_{\theta,M\oplus z})$（写入前后、同一验证集上的 loss 差）。

**"测差值、别估熵"是可约损失的操作核心**：$\ell_t=\ell^*_t+r_t$，不可约 $\ell^*_t$ 即条件熵 $H(x_t\mid c)$，可约 $r_t$ 即 KL 散度。但"不可约"是**相对的**——$H(x_t\mid c)=H(x_t\mid c,M)+I(x_t;M\mid c)$，第二项正是表征/记忆能吃掉的部分。这把 §2.1 命题 1 的"有损"从绝对损失修正为"相对当前表征容量的损失"，也把 $I(Z;Y)$ 精确化：**"该留的信息"不是绝对熵，而是"当前表征容量能消掉的那部分可约损失"**。

**可约损失的五种可计算估计。** 核心要求：验证集必须是"未来/他处"的，不能是刚写进去的内容本身：

| 方法 | 公式/做法 | 成本 | 适用 |
|---|---|---|---|
| (1) 重放集差分（金标准） | 维护 buffer $B$，写前后各算一次 loss 差 | $2|B|$ 前向 | 离线/批量 |
| (2) 前视窗口（最便宜） | 写完后在接下来 $W$ 个 token 上算 loss 差 | 无需 buffer | 在线 |
| (3) 双模型差分 | 带/不带记忆两次前向的 loss 差 | (1) 的特例 | 无 buffer 对照 |
| (4) 熵分解上界 | $H_{\text{tot}}-H_{\text{alea}}=\mathrm{MI}$（dropout 采样） | 单前向 | 粗筛 |
| (5) 经验条件熵查表 | 后缀数组统计下一 token 经验分布熵 | 高 | 离线校准 |

其中 (4) 的 $\mathrm{MI}=H[\frac1K\sum_k p_k]-\frac1K\sum_k H[p_k]$ 是"更多数据能消掉多少"的上界，不完全等于"更多容量能消掉多少"。

**比特预算。** 统一单位：$\Delta$ 用 nat，除以 $\ln 2$ 得 bit；理想校准下 $\Delta(\text{bits})\approx I(M;x_{\text{future}}\mid c)$，与目标对齐；每比特收益 = $\Delta/\text{bits}(z)$，按此贪心/背包分配。判据：$\Delta(z)-\lambda\cdot\text{bits}(z)>0$ 才写。

**与本框架的两处对齐**：(1) "测差值"就是 §5 的创新 $e=\hat Z-\tilde Z$ 与 §3.7 的一致性损失 $\mathcal L_{\text{consist}}$ 的同一原理——不可约项抵消后，剩下的差值正是可约/可改进部分；(2) attention sink 反例（低熵但关键）印证"生成元识别"——种子可能低熵，但绝不可因低熵而丢弃；熵只能决定码率、不能决定去留。现成机制（DeltaNet 的 $v-Mk$、Titans 的 surprisal 门控 + momentum/decay）都是"可约损失单步估计 + 预算 + 衰减"的组合，与本节三步方法论同构。

**本文概念与本框架的映射。**

| 本文概念 | 框架已有件 | 对应 |
|---|---|---|
| token 残差 $\rho=\|v-Mk\|^2$ | delta rule 中间量 | 冗余度/可约损失的单步代理 |
| token 层丢/留掩码 | 记忆 $M$ + 掩码 gather | 按 $\rho$ 决定丢留与比特 |
| "测差值" | §5 自反馈、§3.7 $\mathcal L_{\text{consist}}$ | 不可约项抵消的同一原理 |
| 下游 loss 增量 | §5 自反馈闭环 | 失真度量 |
| 生成元/轨道 | 算子空间 $\Omega$、$\Psi_h$ | 存算子、按需生成轨道 |

**创新编码（修正）：token 层残差压缩，$Z$ 是完整精华。** 有损压缩发生在 **token 层**，不是潜空间——$Z$ 是编码器已压好的精华 $I(Z;Y)$，不该再损失；该丢的是 token 层的冗余：

```
token x ──► [写进记忆 M] ──► 残差 ρ = ‖v − Mk‖² ──► 按 ρ 决定丢/留 ──► x̃ ──► E ──► Z(精华，完整)
```

判据是**冗余度 $\rho=\|v-Mk\|^2$**（给定记忆后还重建不了多少），不是注意力——注意力与重要性**反相关**（attention sink、高频虚词注意力高却无内容，实体词注意力低却是关键）。$\rho\approx0$ 说明已被记忆吸收、可丢；$\rho$ 大说明不可预测、必须留。

**先写后压。** token 先写进记忆，再算 $\rho$ 当失真，按 $\rho$ 决定留不留、留几比特：

$$b_t=\mathrm{clamp}\big(a\log\tfrac{1}{p(\rho_t)}+c\,H(x_t\mid\text{rest}),\ b_{\min},b_{\max}\big),\qquad \mathrm{keep}_t=(\rho_t>\epsilon_\rho)\lor\mathrm{is\_sink}(t).$$

（$H_{\text{cond},t}>\epsilon_H$ 不单列：实现取 $H(x_t\mid\text{rest})\approx\rho_t/\mu$（见下文「标定」），与 $\rho_t>\epsilon_\rho$ 单调冗余；真要估计条件熵需逐 token 语言模型的 NLL，与「测差值、别估熵」相冲突，故仅在未来接入逐 token LM 时作为独立判据预留。）

$\rho$ 是 delta rule 的中间量，零额外前向。**压缩率内生自平衡**：$M$ 有空位 → 全吸收 → $\rho\approx0$ → 激进压缩；$M$ 满 → 旧信息被 decay 挤出 → 新 token $\rho$ 上升 → 自动保留更多——压缩器和记忆互为溢出区，稳态自动收敛。

**两个补丁**：(1) sink 保护——位置 0 和开头几个 token 硬编码不丢（softmax 泄洪口）；(2) ε 强制采样——每批保留 2–5% 低 $\rho$ 低熵 token，防"丢弃→学不到→loss 降不下→继续丢"的自我强化退化。**失真度量**用下游 loss 增量 $\Delta L_{\text{downstream}}=\mathbb E[\ell(x|\text{压缩后},M)-\ell(x|\text{原始},M)]$，不用重建 MSE。被丢 token 由解码器从骨架 $Z$ 随机填充——被丢的本来就是冗余，填充不改变大意。

**GPU 并行。** 判据 $\rho_t$ 是逐 token 标量，决策全是逐元素运算、无变长循环：

1. 并行写记忆 + 并行算 $\rho_t=\|v_t-M_{t-1}k_t\|^2$（记忆更新用线性注意力的**并行扫描**，串行深度 $O(\log L)$）；
2. 并行算 $b_t$（逐元素 `clamp`）与 `keep_t`（逐元素布尔掩码）；
3. 并行用 `keep_t` 掩码 gather 得到保留 token $\tilde x$；
4. $\tilde x$ 进编码器 $E$（Transformer 或 Mamba，均可并行）得连续 $Z$。

串行深度 = 记忆扫描 $O(\log L)$ + 决策 $O(1)$ + 编码器 $O(1)$，优于 Flow 的 $O(N)$、远好于自回归 $O(L)$（§4.3(a)）；$\rho$、$b$、`keep` 全 $O(1)$ 逐元素。唯一串行件仍是"编成比特流"的算术编码，本框架训练用可微代理、推理留掩码索引，两者都不碰。

**$b_t$ 与 $\epsilon_\rho$ 的标定（实现）。** 式 665 的两个量在无 next-token LM 的框架里如何取值：

1. **$p(\rho_t)$ 分布 → surprisal 用批内 z-score 代理**。$\log\frac1{p(\rho_t)}$ 需要 $\rho$ 的经验分布，但 $\rho=\|v-Mk\|^2$ 无闭式先验、且绝对量级随初始化 / `head_dim` / `beta` 漂移。操作上用**批内标准化**代理：$\log\frac1{p(\rho)}\approx(\rho-\mu)/\sigma$（$\mu,\sigma$ 为当前 batch 的 $\rho$ 均值/标准差）。它捕获的是"该 token 的 $\rho$ 偏离批内典型值多少"，即相对罕见度；未来可换滑动统计 / 软分位数得到更平稳的分布估计，但初始用批内 z-score 已够（冒烟验证：$b_t$ 落在 clamp 区间内）。
2. **$H(x_t\mid\text{rest})$ → 用 $\rho$ 自身代理**。§2.6 主张"测差值、别估熵"：条件熵 $H(x_t\mid c)$ 等价于 LM 的 NLL，本框架没有逐 token 语言模型，故不直接估计。但 $\rho$ 是单步可约损失代理，且预测误差是条件熵的上界（$\rho\ge H(x_t\mid\text{rest})$ 的代理意义），故取 $H\approx\rho/\mu$（$\rho$ 相对批内背景的倍数），与 surprisal 互补：surprisal 看"离群程度"、$H$ 代理看"绝对预测难度"。
3. **$\epsilon_\rho$ → 相对阈值，绝对阈值不可先验**。$\rho$ 的绝对量级依赖未标定的尺度，直接设固定绝对阈值会在不同 `head_dim`/初始化下失效。改用 $\epsilon_\rho=\mu+z\,\sigma$（$z$ 为相对 z-score）：$z=0$ 即批内均值，约保留半数高 $\rho$ token（冒烟测得 keep≈0.59，含 sink 与 ε 强制采样）。绝对阈值 `rho_eps>0` 仅作为下限兜底。

**中型规模 $z$ 的标定建议**：$z$ 越大越激进（保留越少），越小越保守。初始取 $z=0$（不预判分布偏斜），随后按 `keep` 比例与下游 loss 扫描 $z\in\{-0.5,0,0.5,1.0\}$；目标 keep 落在 30%–70%（配合 sink 保护与 $\epsilon$ 强制采样 2–5% 防自我强化退化）。压缩率内生自平衡（§2.6）：$M$ 满 → $\rho$ 升 → keep 自动升，稳态由 `rho_eps_keep` 与 $\epsilon_H$ 共同锚定。

**码率正则闭环（$R+\lambda D$）。** $b_t$ 不只是诊断量——把它作为码率正则项加进总损失：$\mathcal L_{\text{total}}\leftarrow\mathcal L_{\text{total}}+\lambda_\rho\,\frac1{BL}\sum_t b_t$（`rho_rate_weight`，默认 0 关闭，取在线编码器干净输入的 $b_t$ 均值）。最小化平均码率 $R$ 与重建失真 $D$ 构成经典率失真权衡，梯度经 $b_t\to\rho\to$ 记忆投影 $(k_q,k_v)$ 回传，使记忆学得更会吸收冗余（$\rho\downarrow\Rightarrow b_t\downarrow\Rightarrow$ 更省比特）。与「压缩率内生自平衡」互补：`keep` 门控决定**丢哪些**（salience），码率正则决定**留多少比特**（rate），二者合起来兑现式 665 的完整「可变码率」语义。

**自适应码率控制：$\lambda$ 的拉格朗日对偶上升（让 $\lambda$ 自调到命中 $R^*$）。** 上文把 $\lambda_\rho$ 当作固定超参（默认 0 关闭），这是「手动选一个码率权重」的特例。更原则的做法是把 $\lambda$ 视为率失真约束的拉格朗日对偶乘子，让它在线自收敛到命中目标码率 $R^*$：

$$\min_{x}\ D(x)\quad \text{s.t.}\quad R(x)\le R^*,\qquad \mathcal L(x,\lambda)=D(x)+\lambda\,(R(x)-R^*),\ \lambda\ge 0.$$

这里 $x$ 泛指编码器参数与记忆状态，$D$ 是下游失真、$R=\frac1{BL}\sum_t b_t$ 是平均码率。四条被 Lean 机械化的代数事实（[`lean-math/LeanMath/Encoder/RhoCompress.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Encoder/RhoCompress.lean)，`RhoCompress` 命名空间，全部无 `sorry`、无新增公理、纯实内积/代数）保证这条路线自洽：

1. **KKT 充分性**（`kkt_sufficient`）：若 $(x^*,\lambda^*)$ 满足「$x^*$ 极小化 $\mathcal L(\cdot,\lambda^*)$」$\wedge\,\lambda^*\ge0\,\wedge\,R(x^*)\le R^*\,\wedge\,$互补松弛 $\lambda^*(R(x^*)-R^*)=0$，则 $x^*$ 是 $\min\{D:R\le R^*\}$ 的最优解。这是「让 $\lambda$ 自调到命中 $R^*$」合法性的根基——只要内循环在当前 $\lambda$ 下把 $\mathcal L$ 压到最小，外循环把 $\lambda$ 调到让约束取等，最终解就是率失真最优。
2. **对偶超梯度方向正确**（`dual_supergradient`）：若 $x_\lambda$ 极小化 $\mathcal L(\cdot,\lambda)$，则 $(R(x_\lambda)-R^*)$ 是凹对偶 $q(\lambda)=\min_x\mathcal L(x,\lambda)$ 的超梯度：$q(\lambda')\le q(\lambda)+(\lambda'-\lambda)(R(x_\lambda)-R^*)$。因此「$R>R^*\Rightarrow$ 增大 $\lambda$、$R<R^*\Rightarrow$ 减小 $\lambda$」是正确的上升方向。
3. **投影更新的不动点 $=$ KKT 互补松弛**（`update_fixedpoint_implies_cs`）：用投影超梯度上升
   $$\lambda\leftarrow \max\!\big(0,\ \lambda+\eta\,(R(x_\lambda)-R^*)\big),\qquad \eta>0,$$
   则任何不动点 $\lambda^*$ 自动满足 $R(x^*)\le R^*$ 且 $\lambda^*(R(x^*)-R^*)=0$；再由 `kkt_sufficient` 即得最优。迭代收敛到不动点是投影超梯度上升的标准结论（凹对偶 $+$ Lipschitz 超梯度，列为已知标准结果，未在 Lean 中形式化收敛速率）。
4. **鞍点刻画**（`saddle_implies_kkt`、`saddle_implies_primal_optimal`）：$\mathcal L$ 的鞍点恰是约束问题的解——原极小 / 对偶极大同时成立。

单调性根基（梯度方向确实指向「省比特」）由同文件的实现侧定理保证：`keep_antitone_in_z`（$z\uparrow\Rightarrow$ keep 更难满足，$z$ 是有效压缩旋钮）、`b_monotone_in_rho` 与 `meanRate_monotone_in_rho`（$\rho\downarrow\Rightarrow b\downarrow\Rightarrow R\downarrow$，记忆吸收冗余则码率下降）。残差几何侧 `rho_nonneg` / `rho_zero_iff` / `rho_pythagorean`（$\rho=0\Leftrightarrow v$ 被精确重建；预测与残差正交时 $\|v\|^2=\|p\|^2+\rho$）给出 $\rho$ 作为冗余度的语义正当性。

**与本契约的兼容性**：自适应 $\lambda$ 只调整码率正则项的权重（标量 $\lambda_\rho$ 从常数变成在线更新量），**不改动 token 层的丢/留机制（式 665）、不改动 $b_t$ 的标定、不对潜空间 $Z$ 施加任何量化瓶颈**。因此 $Z$ 全程连续、反塌缩约束（§2.1）与 §3/§4 的连续可微要求均不受影响——$\lambda$ 是损失函数上的一维旋钮，不是表征路径上的结构改动。固定 $\lambda$（当前实现，`rho_rate_weight` 默认 0）是该方案 $\lambda$ 取常数的退化情形；将其升级为在线更新只需在 `training/losses.py` 的码率正则处用批内 $R$ 的滑动均值驱动上式，属后续可选实现，本轮仅固化数学契约与形式化验证。

**记忆维度 $D$ 的扩展策略。** 记忆矩阵 $M$ 的 k/v 维度 $D$（=`rho_head_dim`，默认 64）类比 Transformer 的 head_dim：它是**冻结的单头宽度**，不随主干宽度 $d_{\text{hidden}}$ 缩放（中型 0.3b–7b 全程 $D=64$）。$M$ 是 $D\times D$ 方阵、秩 $\le D$，故 $D$ 决定「单头容量」。$D$ 太小只降低压缩率（$M$ 易满 → $\rho$ 上升 → 多保留），不损害正确性；需要扩展的是「总容量」，靠**加 head**（多份独立 $M$，各 $D=64$）而非放大 $D$——放大 $D$ 是 $O(D^2)$ 显存平方增长，加 head 是线性。

**并行路径选择。** 因 $D=64$ 冻结，精度优先路径（矩阵仿射并行扫描，直接矩阵连乘、无求逆，显存 $O(BLD^2)$）在 $D=64$ 下可接受，故为默认实现（`psco.associative_scan_mat`）。显存优先路径（DeltaNet chunked / WY 低秩，$O(BLD)$）仅在 $D$ 需放大时才有必要，现仅记录不实现。

**自推方法论（三步，复用本框架已有件）。**

1. **不可压缩性检测**：读 token 层的条件熵 $H(x_t\mid c)$（等价于 LM 的 NLL）与残差 $\rho_t$，超阈值判为"种子"（定理）而非"描述"，决定走 IB 还是走生成元路线；
2. **存储生成元而非轨道**：种子存入 $\Omega$ 作为生成元，轨道由 $\Psi_h$ 按需生成，码率封顶在 $H(S)$；
3. **自适应码率兜底**：半压缩内容（有冗余但不多）回落到变速率熵模型，纯种子则不再尝试压下去。

一句话：**可压缩内容丢 $H(Z\mid Y)$、留 $I(Z;Y)$（IB）；不可压缩内容本身就是 $I(Z;Y)$ 的种子、丢无可丢，正确操作是识别成生成元、存算子按需生成轨道。有损只发生在 token 层（按 $\rho$ 丢冗余），潜空间 $Z$ 全程连续、不设量化瓶颈。**

**多模态下的私有记忆 M：模态内有损、跨模态统一在 Z。** 当通道多于一个（图像、文本、触觉、控制…）时，记忆 $M$ 的归属决定扩展性。结论是 **$M$ 模态内私有，跨模态统一留给 $Z$**：$\rho=\|v-Mk\|^2$ 判的是「观测冗余」（同一模态内已被记忆吸收的信息），而「语义冗余」（图像和文本说同一件事）应靠 §3.2 的对齐损失在 $Z$ 层挤掉，不该提前到 token 层——不同模态的 token 语义空间不同、不可直接比，共享 $M$ 会容量争抢 + 灾难性遗忘：

```
触觉 x ─► M_触觉(私有) ─► ρ ─► 丢/留 ─► x̃ ─► E(共享主干) ─┐
视觉 x ─► M_视觉(私有) ─► ρ ─► 丢/留 ─► x̃ ─► E(共享主干) ─┼─► Z(跨模态共享潜空间)
文本 x ─► M_文本(私有) ─► ρ ─► 丢/留 ─► x̃ ─► E(共享主干) ─┘
```

这正是 §2.8「薄接口 + 厚共享主干」的实例：物理翻译层与私有 $M$ 是「薄」的（模态特化），主干 $E$ 与潜空间 $Z$ 是「厚」的（全模态共享）。新模态接入 = 薄前端 + 私有 $M$ + 头，纯增量，共享主干与潜空间不动；接入顺序与锚定策略见 §3.4 的 PAC。

#### 2.6.1 推理路径关闭 $\rho$ 压缩：训练—推理解耦与 batch 无关性

**改动**。把编码器前向的 `rho_active` 默认值从 `True` 改为 `False`（[`model/encoder.py`](file:///home/simon-ma/JEPA/model/encoder.py) `VisionEncoder.forward` L491、`TextEncoder.forward` L571）。效果：
- **推理 / 评估入口**（不显式传 `rho_active`）→ 默认 `False` → `RhoCompressor` 走恒等分支（[L326–330](file:///home/simon-ma/JEPA/model/encoder.py#L326-L330)：返回原始 `x`、`keep` 全 `True`、`rho=b_t=0`），不丢 token、不产生码率信号、不用批内统计。
- **训练路径不受影响**：训练由 curriculum 显式传值（[`training/train.py` L153](file:///home/simon-ma/JEPA/training/train.py#L153) `rho_active = t >= curriculum_rho_start`、[`training/losses.py` L404](file:///home/simon-ma/JEPA/training/losses.py#L404) `gates["rate"] > 0`），S1 关闭、S2+ 开启，行为完全不变。
- 现有 `dev/` 诊断脚本已全部显式传 `rho_active=False`（评估时关），说明实践中推理本就该关；默认 `True` 是历史遗留，导致**任何不显式传参的生产推理入口都会走批内统计压缩**。

这是把前文讨论的「有损压缩路径（推理）与增量记忆 / 学习路径解耦」落到最小第一步：先让推理路径不再做有损压缩。学习路径的累积记忆（M̄）是后续更大改动，本节只固化「推理默认关」的数学契约。

##### 命题 E1（训练—推理路径解耦：推理开关不改变训练率失真最优性）

训练损失 $\mathcal{L}$ 的计算图只经过**训练前向**（显式传 `rho_active`，由 curriculum 决定开/关）；推理前向（默认 `rho_active=False`）不参与 $\mathcal{L}$、不反传梯度。把决策空间从训练参数空间 $X$ 扩大为 $X\times I$（$I$ 为推理开关，取 `{off, on}` 或更一般的推理映射参数），失真 $D$ 与码率 $R$ 只投影到 $X$ 分量、不依赖 $I$：

$$D(x,i)=D(x),\qquad R(x,i)=R(x).$$

**结论**：率失真 KKT 充分性（`RhoCompress.kkt_sufficient`）与推理开关 $i$ 无关——若 $(x^*,i_1)$ 满足 KKT，则对任意 $i_2$，$(x^*,i_2)$ 也满足且同为原始最优。因此推理默认关闭不改变训练最优解 $x^*$、不改变命题 B2（阈值调制保 KKT 结构）与 B3（反馈符号一致）在学习路径的适用性。

**证明**（Lean：`InferenceCompress.kkt_invariant_under_inference_switch`，无 `sorry`）。`IsMinimizer` 展开为 $\forall p\in X\times I,\ L(x^*,i_1)\le L(p)$，而 $L(x^*,i_1)=D(x^*)+\lambda(R(x^*)-R^*)=L(x^*,i_2)$，故该条件等价于以 $(x^*,i_2)$ 为极小元；可行性 $R(x^*,i_2)=R(x^*)\le R^*$ 与互补松弛 $\lambda(R(x^*)-R^*)=0$ 同样不依赖 $i_2$；由 `kkt_sufficient` 得 `PrimalOptimal` 在 $(x^*,i_2)$ 成立。$\square$

> 计算图层面的论证（prose，非 Lean）：推理前向在 `torch.no_grad()` / `eval()` 下执行，不构建反传图，$\nabla_\theta\mathcal{L}$ 中不存在经推理映射的项；故梯度、参数更新、收敛性均与推理默认值无关。E1 是这一事实在率失真 KKT 代数上的精确化。

##### 命题 E2（有损推理引入批内统计依赖 ⇒ 推理必须关闭压缩）

有损推理的 keep 判定依赖**批内**统计（[`encoder.py` L334–335](file:///home/simon-ma/JEPA/model/encoder.py#L334-L335)、[L343](file:///home/simon-ma/JEPA/model/encoder.py#L343)、[L353](file:///home/simon-ma/JEPA/model/encoder.py#L353)）：

$$\mu=\mathrm{mean}_t\rho_t,\quad \sigma=\mathrm{std}_t\rho_t,\quad \epsilon=\mu+z\sigma,\quad \mathrm{keep}_t=(\rho_t>\epsilon).$$

**结论**：同一样本 $\rho_0$ 出现在不同 batch 中时，$\mu,\sigma$ 不同 ⟹ $\epsilon$ 不同 ⟹ keep 决策可翻转 ⟹ 推理输出 $\tilde x$ 依赖 batch 组成。这使推理表征不是 batch-invariant 的——同一输入在不同 batch 里得到不同表征，是小 batch 下推理不稳定的根因之一，也与「增量学习要求小 batch 推理可靠」直接冲突。

**证明**（Lean：`InferenceCompress.lossy_inference_batch_dependent`，构造 witness，无 `sorry`）。取 $z=\tfrac12$、样本冗余度 $\rho_0=3$：
- batch $\mathcal{B}_1=[3,3]$（另一样本同为 3）：$\mu_1=3,\ \sigma_1=0,\ \epsilon_1=3$，$\mathrm{keep}=(3>3)=\text{False}$ → **丢弃**。
- batch $\mathcal{B}_2=[3,0]$（另一样本为 0）：$\mu_2=\tfrac32,\ \sigma_2=\tfrac32,\ \epsilon_2=\tfrac32+\tfrac12\cdot\tfrac32=\tfrac94$，$\mathrm{keep}=(3>\tfrac94)=\text{True}$ → **保留**。

同一样本 $\rho_0=3$ 在 $\mathcal{B}_1$ 被丢、在 $\mathcal{B}_2$ 被留 ⟹ 有损推理输出随 batch 翻转。$\square$

**对照**（Lean：`InferenceCompress.identity_inference_batch_invariant`）：关闭压缩后推理为恒等映射 $\tilde x=x$，输出等于输入、与 $\mu,\sigma$ 无关 ⟹ 任意两个 batch 给出相同表征。即关闭推理压缩**消除**了 E2 构造的 batch 依赖。

> 诚实边界：E2 只证明「存在 batch 使输出翻转」，不量化翻转概率或对下游任务的影响幅度（后者需实验）。witness 用的是总体标准差（除以 $N$），与 `torch.std` 的贝塞尔修正（除以 $N-1$）在 $N\ge2$ 下仅差常数因子，不改变存在性结论（`norm_num` 已验证修正版同样翻转：$\mathcal{B}_2$ 修正 $\sigma=\sqrt{9/2}$，$\epsilon\approx2.56<3$ 仍 keep）。

##### 命题 E3（关闭推理压缩不破坏 $Z$ 连续契约）

`active=False` 时 `RhoCompressor` 返回恒等 `x`（[L326–330](file:///home/simon-ma/JEPA/model/encoder.py#L326-L330)）。恒等映射连续、非量化 ⟹：
- $Z$ 全程连续（§2.6 接口契约）不受影响，反而比有损路径更简单（无 `torch.where` 分支）。
- 不引入命题 1 的量化瓶颈（无有限码本）。
- 反塌缩约束（命题 9 / P3，§2.2）作用于训练路径的表征，推理路径不参与其计算图（E1）⟹ 不受影响。

> E3 为契约核对（prose），恒等映射的连续性是 mathlib 基本事实，未单独列为 Lean 定理（其代数内容已被 E1 的解耦覆盖）。

##### 与增量学习的关系

本节是「小 batch 支持」的必要第一步：推理表征 batch-invariant 是增量式评估与部署的前提。但它**不解决**训练侧的小 batch 统计噪声（VICReg var/cov、IPR、DINO centering 等仍依赖批内统计）——那是学习路径累积记忆 $\bar M$ 的职责（审计、设计方向与 Lean 门禁见 **§2.2.14**）。本节只确保：即使训练侧还在用批内统计，**推理输出不再被批内统计污染**。

### 2.7 视觉通道 $R_I$ 与马赛克同构（plan P2）

§2.3–2.5 只落地了文本通道 $T=g(Z)$。本节把视觉通道 $R_I$ 的最小实例——**马赛克**——补进来，说明它与文本通道在数学上同构，但损失机制不同。

**马赛克通道。** 令马赛克算子 $\phi$ 为「下采样 + 分块平均」：把高清图 $I\in\mathbb R^{H\times W\times C}$ 分成 $B\times B$ 块、每块取均值，得到

$$M = \phi(I) \in \mathbb{R}^{\frac{H}{B}\times\frac{W}{B}\times C}.$$

$\phi$ 与文本量化器 $g$ 同属**多对一映射**：多张不同高清图共享同一张马赛克，故

$$H(I \mid M) > 0. \tag{16}$$

纤维 $\phi^{-1}(M)=\{I:\phi(I)=M\}$ 内的变异不可见——马赛克只报告分块均值（低频），块内高频细节丢失。这与文本纤维 $\mathcal F_t=g^{-1}(t)$ 是同一结构（式 6–7）。

**三层次同构**（对齐式 6–7、式 15、式 41）：

| 层次 | 文本通道 | 马赛克通道 | 数学对象 |
|---|---|---|---|
| 映射 | $T=g(Z)$，$H(Z\mid T)>0$ | $M=\phi(I)$，$H(I\mid M)>0$ | 纤维 $\mathcal F_t$ / $\phi^{-1}(M)$ |
| 逆问题 | $p_\phi(Z\mid T)$ | $p(I\mid M)$ | 后验 $\propto$ 先验 × 一致性（式 41） |
| 信息 | 语义 $I(T;Y)$ vs 措辞 $H(T\mid Y)$ | 结构 vs 高频细节 | 式 15；还原恢复 $Y$，细节是幻觉 |

**关键区别（不可混同）。**

> **命题 5（通道不对称的中间地带）**：马赛克是连续→连续降采样，失真随块大小 $B\to 1$（码率上升）而趋于 $0$（式 11 的 $R_{\text{vis}}(D)$ 情形）；文本是连续→离散有限码本，固定 $L,|\mathcal V|$ 下失真永远高于地板 $D^\star>0$（式 10）。马赛克是 $R_I$ 的低码率切片，补上"近无损 ↔ 离散码本"之间的整段过渡。
> *(Lean 状态：⚠️ prose 分析断言，未形式化，见 §1.0 对照表。)*

含义：视觉通道 $R_I$ 无需离散码本即可有损——连续降采样本身就产生正条件熵 $H(I\mid M)>0$；文本的损失机制是**离散码本基数**。一个靠分辨率（连续尺度），一个靠基数（离散计数）。这正是命题 4 中两类通道不对称的根源。

### 2.8 规模不变性：信息论结论跨规模的统一性验证与数值取舍

§2.3–2.5 的结论（有损性 $H(Z\mid T)>0$、失真地板 $D^\star>0$、噪声熵源）是**结构性的**，不依赖任何具体数字；但其中的上界 $\le L\log_2|\mathcal V|$、量化熵增量 $Ld\log_2(1/\delta)$、噪声熵 $h(z_0)=\frac{Ld}{2}\log_2(2\pi e)$ 都显式含 $(L,d,|\mathcal V|)$。本节把这三个超参数在 §2.2.7 的规模表上扫一遍，验证结论**是否跨规模统一**，并给出**数值取舍**。

**规模表**（$L,d$ 取自 §2.2.7；$|\mathcal V|$ 冒烟为合成语料字符级、大模型为 LLaDA 约 12.6 万）：

| 规模 | $L$ | $d$ | $|\mathcal V|$ | $\log_2|\mathcal V|$ |
|---|---|---|---|---|---|
| tiny | 16 | 64 | ~20 | 4.32 |
| small | 16 | 128 | ~20 | 4.32 |
| base | 64 | 256 | ~20 | 4.32 |
| 0.3B | 1024 | 128 | $1.26\times10^5$ | 16.94 |
| 1B | 1024 | 256 | $1.26\times10^5$ | 16.94 |
| 3B | 4096 | 384 | $1.26\times10^5$ | 16.94 |
| 7B | 4096 | 512 | $1.26\times10^5$ | 16.94 |

**结论只依赖两个无量纲比值**（都与 $L$ 无关，因为 $L$ 在分子分母中抵消）：

**比值 A：有损裕度 $m = \dfrac{d\,\log_2(1/\delta)}{\log_2|\mathcal V|}$**（$\delta$ 取 $10^{-2}$，$\log_2(1/\delta)\approx 6.64$）。它度量式 (6) 中「潜空间量化熵 vs 文本码率」的差：$m>1$ 时 $H(Z_\delta\mid T)>0$。

**比值 B：噪声熵预算 $r = \dfrac{h(z_0)/L}{H(T)/L}\approx\dfrac{d\cdot 2.047}{\log_2|\mathcal V|}$**。它度量 §4.4 中「噪声端熵源 vs 文本端码率」的比。⚠️ 注意 $h(z_0)$ 是**微分熵**（相对量、可为负），不是绝对 bit 数，与离散熵 $H(T)$ 不可直接同单位相除；本比值是**启发式**，其严格版本是走式 (4) 的量化桥：固定与文本分辨率匹配的 $\delta$ 后 $H(Z_{\delta,0})\approx h(z_0)+Ld\log_2(1/\delta)\gg H(T)$，结论不变且更强。

| 规模 | 有损裕度 $m$ | 噪声/文本 $r$ | $H(T)\le L\log_2|\mathcal V|$ | $h(z_0)=Ld\cdot2.047$ |
|---|---|---|---|---|
| tiny | 98× | 30× | 69 bit | 2096 bit |
| small | 197× | 61× | 69 bit | 4192 bit |
| base | 394× | 121× | 277 bit | 33.5 kbit |
| 0.3B | 50× | 15× | 17.3 kbit | 268 kbit |
| 1B | 100× | 31× | 17.3 kbit | 536 kbit |
| 3B | 151× | 46× | 69.4 kbit | 3.22 Mbit |
| 7B | 201× | 62× | 69.4 kbit | 4.29 Mbit |

**结论统一性验证。** 两个比值在所有规模下都 $\gg 1$（$m\in[50,394]$、$r\in[15,121]$），且 $\delta$ 即使放宽到 $10^{-1}$（$\log_2(1/\delta)=3.32$）仍满足 $m\gg1$。因此：

- 命题 1/4（$H(Z\mid T)>0$、$D^\star>0$）：在**所有规模**成立，且裕度随 $d/\log_2|\mathcal V|$ 单调增长；
- §4.4 的「噪声熵预算 ≫ 文本码率」：在所有规模成立，比值 $r\in[15,121]$，即 **1～2 个数量级**（原文「约一个数量级」是冒烟低端值 $r\approx10$ 的低估）；
- 词表从字符级 → 12.6 万时 $\log_2|\mathcal V|$ 只从 $4.3\to16.9$（约 4×），而 $d$ 同步从 $64\to512$（8×），故换大词表**不会破坏**结论，反而在 7B 档把 $m$ 拉回 $\sim200×$。

**数值取舍（设计判据）。**

1. **唯一关键不等式是 $d \gg \log_2|\mathcal V|$**（更精确地 $d \gg \log_2|\mathcal V|/\min\{2.047,\ \log_2(1/\delta)\}$，约 $d\gtrsim 2\log_2|\mathcal V|$）。它同时保证有损性与噪声熵源两条结论。$\log_2|\mathcal V|\in[4,17]$，而 $d\in[64,512]$，富余 $15$～$400×$，无任何规模触碰红线。
2. **$r=d_{\text{hidden}}/d=8$ 是安全的**：$r$ 的下限由「$d$ 不能逼近 $\log_2|\mathcal V|$」决定（7B 档安全下限 $d_{\min}\approx 2\log_2|\mathcal V|\approx 34$，$r=8$ 给的 $d=512$ 富余 15×），故 $r$ 可在 $[4,16]$ 内自由调而结论不变。
3. **$\delta$ 只是分析参数**：$Z$ 全程连续（§2.6），$\delta$ 不进入训练；更细的 $\delta$ 只增大 $m$，结论不依赖 $\delta$ 的精确取值。
4. **$L$ 只定总量、不定方向**：$L$ 同时缩放 $H(T)$ 与 $h(z_0)$，在比值中抵消，不改变定性结论；它决定绝对预算（7B 档 $h(z_0)\approx4.3$ Mbit），对应「文字高压缩、潜空间高冗余」的直觉。

> **结论**：§2.3–2.5 的信息论结论是**规模不变的**——有损性、失真地板、噪声熵源在 tiny 到 7B 全部成立，且安全裕度只随 $d/\log_2|\mathcal V|$ 增长。唯一需要遵守的数值判据是 $d\gg\log_2|\mathcal V|$（几乎自动满足），故跨规模缩放时无需为维持这些结论而引入额外约束。

### 2.9 替代结构：CARO——把「按 ρ 丢/留 → 落入 Z → 在 Z 中对齐并推理」折叠为单一门控结合扫描态

> **【实现状态 · 未实装 / 基础已移除】** CARO 为规划级替代结构，从未在代码中实装；且其要替代的 §2.6 压缩子系统已从代码移除。本节推导保留为归档。

> **动机**。§2.6 的压缩器（记忆 $M$，线性注意力 / DeltaNet 的矩阵仿射扫描）、编码器 $E$（Transformer / Mamba）、§3.7.3 的推理算子 PSCO，**三者底层是同一个仿射结合扫描幺半群**（$x\mapsto a x+b$，见 `Reasoning/Affine.lean` `comp_assoc`）：压缩器把 token 写进一个仿射态、$E$ 又对上下文重新聚合一遍、PSCO 再在 $Z$ 上迭代仿射不动点。三次走过同一代数结构是冗余的。本节约束一个**单一门控结合扫描算子 CARO**（Context-addressed Associative-scan Reasoning Operator），用一个线性态同时承担「压缩 / 表征 / 推理」，替代「按 $\rho$ 丢/留 $\to$ $E$ $\to$ $Z$ $\to$ 对齐并推理」这一整段，在 GPU 的五个复杂度维度上追平或超越 Transformer / Mamba，同时在长程上维持并超越内容可寻址注意力。

#### 2.9.1 定义

令键相似度双线性型 $B:V\times V\to K$（线性注意力的核 $k\cdot q$），外积算子 $\mathrm{outer}_B(k,v):q\mapsto B(k,q)\,v$。**CARO 状态**是一个线性映射 $S_t:V\to V$，由三步构成：

$$
\boxed{\ S_{t+1}=a_t\,S_t+g_t\,\mathrm{outer}_B(k_t,v_t),\qquad z_t=S_t\,q_t,\qquad \rho_t=\|v_t-S_{t-1}\,k_t\|^2\ }
$$

- **状态更新（压缩 + 表征）**：$a_t\in(0,1)$ 是遗忘/衰减（谱夹层中 $\delta<a_t<1-\gamma$，见 §3.7.3）；$g_t\in[0,1]$ 是由残差 $\rho_t$ 驱动的**写入门控**——$\rho_t\approx0$（已被历史吸收）则 $g_t\approx0$（不写，等价于「丢」），$\rho_t$ 大则 $g_t\approx1$（写，等价于「留」）。于是「按 $\rho$ 丢/留」不再是显式掩码 gather，而是连续门控 $g_t$，§2.6 GPU 并行的第 3 步（`keep_t` 掩码 gather 保留 token）被消掉。
- **读出（表征落入 $Z$）**：$z_t=S_t\,q_t$。把 $S_t$ 按递推展开即得核心恒等式

$$
z_t=S_t\,q_t=\sum_{i<t}\Big(\prod_{j=i+1}^{t-1}a_j\Big)\,g_i\,B(k_i,q_t)\,v_i . \tag{CARO-1}
$$

这是对**全部历史**按「键相似度 $B(k_i,q_t)\times$ 写入强度 $g_i\times$ 累积衰减」的加权聚合——即**精确的内容可寻址长程检索**，由一个常数大小的线性态 $S_t$ 实现，无需 $O(L^2)$ 注意力矩阵。$Z=(z_1,\dots,z_L)$ 即编码后的连续表征（$Z$ 全程连续，见契约核对）。

- **残差（新奇度 / 压缩信号）**：$\rho_t=\|v_t-S_{t-1}k_t\|^2$。由 (CARO-1)，$S_{t-1}k_t$ 本身就是「历史按键相似度 $B(k_i,k_t)$ 的加权重建」，故

$$
\rho_t=0\iff v_t=\sum_{i<t}\Big(\prod_{j=i+1}^{t-1}a_j\Big)\,g_i\,B(k_i,k_t)\,v_i\iff v_t\text{ 被历史精确重建}\iff\text{该 token 冗余}. \tag{CARO-2}
$$

这把 §2.6 的「$\rho$ 判冗余」变成状态直接给出的连续信号，并与写入门控 $g_t$ 闭环（$\rho\uparrow\Rightarrow g\uparrow$，压缩率内生自平衡，同 §2.6）。

- **推理（在 $Z$ 中对齐并推理）**：给定读出的 $Z$，推理阶段固定 $(a,b)$ 做仿射迭代

$$
S^{(n+1)}=a\,S^{(n)}+b,\qquad a\in(\delta,1-\gamma)\subset(0,1) \tag{CARO-3}
$$

（线性骨架即 §3.7.3 PSCO 的 $\tilde A_h Z+b_h$，此处取标量/对角 $a$；$b$ 输入依赖，由隐含模式 $h$ 投影，见 §3.5）。$|a|<1$ 时收缩到唯一不动点

$$
S^*=(1-a)^{-1}b,\qquad S^{(n)}-S^*=a^n(S^{(0)}-S^*)\xrightarrow{n\to\infty}0. \tag{CARO-4}
$$

#### 2.9.2 与既有流水线的对应（折叠了什么）

| 既有段 | 原实现 | CARO 对应 |
|---|---|---|
| 按 $\rho$ 丢/留（§2.6） | 记忆 $M$ + 残差 $\rho$ + `keep` 掩码 gather | $g_t=\sigma(\rho_t)$ 连续写入门控；$\rho_t$ 由同一状态读出，零额外前向 |
| 编码器 $E$（Transformer / Mamba） | 对保留 token $\tilde x$ 重聚合上下文得 $Z$ | 读出 $z_t=S_t q_t$（CARO-1）已聚合全部历史，$E$ 的二次聚合被消除 |
| 在 $Z$ 中对齐并推理（§3 / §3.7.3 PSCO） | PSCO 在 $Z$ 上迭代仿射不动点 | 同一状态迭代 (CARO-3)，复用 `Reasoning/Affine.lean` 幺半群与 `Reasoning/Contractive.lean` 收缩 |

一句话：**压缩（$\rho$ / $g$）、表征（$z=Sq$）、推理（$S^{(n)}\to S^*$）是同一个仿射态的三种读法**，不再是三个串行模块。

#### 2.9.3 复杂度对比（追平 / 超越 Transformer 与 Mamba）

记序列长 $n$、表征维 $d$、CARO 单头键/值维 $D$（冻结 64，同 §2.6 `rho_head_dim`，靠加 head 扩容量）。

| 维度 | Transformer | Mamba (SSM) | **CARO（本结构）** | 说明 |
|---|---|---|---|---|
| 训练计算 | $O(n^2 d)$ | $O(n\,d\,N)\approx O(n\,d)$ | **$O(n\,d\,D)\approx O(n\,d)$** | 同 Mamba；$D=64$ 冻结故与 $d$ 解耦，线性于 $n$ |
| 训练显存 | $O(n^2)$（注意力矩阵） | $O(n)$（线性） | **$O(n\,D^2)$ 或 $O(n\,d)$** | 线性于 $n$；矩阵路径 $D=64$ 可接受，低秩路径 $O(n\,d)$（同 §2.6） |
| 推理单步 | $O(n\,d)$（KV cache 随上下文增长） | $O(1)$（仅依赖上一步隐状态） | **$O(1)$** | $S_t$ 是定常线性态，单步只更新 $S$，不依赖历史长度 |
| 推理总耗 | $O(n^2 d)$ | $O(n)$ | **$O(n)$** | 同 Mamba；每步 $O(1)$，$n$ 步共 $O(n)$ |
| 推理显存 | $O(n\,d)$（KV cache） | $O(1)$（常数状态） | **$O(1)$** | 只存当前态 $S$，无 KV cache |

> **诚实声明**：上表的 $O(\cdot)$ 是**设计断言，未在 Lean 中形式化**（复杂度不是 mathlib 已机械化的对象）。「追平 Mamba / 超越 Transformer」指**渐进复杂度**；常数因子、kernel 融合质量、真实 GPU 墙钟时间需实测。参数量 / 显存 / 算力在 tiny–7B 三档的伸缩按 §2.2.7 规模表与 AGENTS 规则执行——$D=64$ 冻结、靠加 head 扩容量，保证第 1 档纯 CPU 可跑（CARO 无 GPU-only 依赖，不进入 `pyproject.toml` 可选 extra）。

#### 2.9.4 长程注意力：维持并超越

- **维持 Transformer 的内容可寻址性**：(CARO-1) 说明 $z_t=S_t q_t$ 精确等于「历史按 $B(k_i,q_t)$ 加权聚合」——这正是注意力 $\mathrm{softmax}(QK^\top)V$ 的**线性化内核形式**（$B$ 替代 softmax），在**线性状态**中实现，无需物化 $n\times n$ 矩阵。因此 CARO 具备 Transformer 「按内容检索任意历史 token」的能力（needle-in-haystack 可解）。
- **超越 Mamba 的长程**：Mamba 的 SSM 递推 $h_t=A h_{t-1}+B x_t$、读出 $y_t=C h_t$ 是**通道/位置固定**的线性递推，不含查询 $q_t$ 对历史的**内容选择**——长程 needle 检索是其已知弱点。CARO 的读出 $S_t q_t$ 显式含 $q_t$，每步按当前查询对全历史做内容加权，故在长程内容寻址上**严格强于 Mamba**。
- **软化 caveat（非形式化）**：$B(k,q)$ 是双线性核，等价于线性注意力；要达到 softmax-attention 的匹配质量需用正核近似（$\exp(k\cdot q)$ 等）或多尺度。这是**工程近似，未在 Lean 中证明**；恒等式 (CARO-1) 对任意双线性 $B$ 精确成立，但 softmax 质量不在形式化范围内。

#### 2.9.5 契约核对（对照 AGENTS 规则与 math.md 既有前提）

1. **$Z$ 保持连续、不引入语义量化瓶颈**：$z_t=S_t q_t$ 是线性态的线性读出，全程 $\mathbb R^d$ 连续值；不施加 FSQ/VQ/RVQ（同 §2.6 接口契约）。数值精度量化（FP8/FP4）只降位宽、不改语义，且可分层（同 §2.6）。✅
2. **反塌缩**：(CARO-4) 不动点 $S^*=(1-a)^{-1}b$ **输入依赖**——不同 $b$ 得不同 $S^*$（`no_collapse`），不会坍缩到单一状态；谱夹层 $a\in(\delta,1-\gamma)$ 封死 $a\to0$ 一步塌缩（同 §3.7.3 五道防线第 1 条）。✅
3. **$d:d_{\text{hidden}}=1:4$**：CARO 表征读出维 $d$ 与主干 $d_{\text{hidden}}$ 维持 §2.2.7 的比例 $r=4$ 不变（代码 `PRESETS` 采用，可调 $[4,16]$）；键/值维 $D=64$ 冻结不随 $d$ 缩放（同 §2.6 记忆维度扩展策略）。✅
4. **通路 / 关系分离（§4.5）**：CARO 的状态更新（关系建模，$O(n)$）与通路映射（逐位置读出投影，$O(1)$ 深度）仍分离——读出 $z_t=S_t q_t$ 是关系聚合，其后的读出头 / 量化是逐位置通路，互不混淆。关系从 $O(n^2)$ 降到 $O(n)$，通路仍 $O(L)$ 独立，符合 §4.5 的分离原则。✅
5. **与 §3 对齐推理的衔接**：CARO 折叠的是「编码 → 落入 Z」这一段的表征获取；§3 的硬对齐（§3.1）、交叉掩码（§3.2）、PAC（§3.4）在 $Z$ 之上仍照常进行——CARO 产出连续 $Z$，不改变 §3 的契约，只是把 $Z$ 的生产者从「$E$ 重聚合」换成「同一状态读出」。✅

#### 2.9.6 Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理）

恒等式 (CARO-1)–(CARO-4) 与反塌缩已在 [`lean-math/LeanMath/Encoder/AssociativeMemory.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Encoder/AssociativeMemory.lean)（命名空间 `AssocMem`）机械化：

| 断言 | 定理 |
|---|---|
| 更新是仿射映射 ⇒ 复用 `PSCO.Aff` 结合幺半群 ⇒ 并行扫描合法 | `update_is_affine` |
| (CARO-1) 读出 = 历史键相似度加权和（内容可寻址长程检索） | `stateFrom_readout` |
| (CARO-2) 残差 = 预测误差，$\rho=0\iff$ 被历史重建 | `prediction_is_content_sum` / `residual_zero_iff_reconstructed` |
| (CARO-3)(CARO-4) 不动点公式与误差恒等式，$|a|<1$ 收敛 | `fixedPoint_is_fixed` / `iterAff_error` / `real_pow_tendsto_zero` |
| 反塌缩：不同输入 $b$ ⇒ 不同不动点 | `no_collapse` |

> **形式化边界（诚实）**：Lean 证明的是**代数恒等式与收敛性**（任意域 $K$、任意模 $V$、任意双线性型 $B$）。**未形式化**的部分：复杂度 $O(\cdot)$、GPU 友好性、softmax 核近似质量、「超越 Mamba」的经验断言——这些是设计分析，见 [lean-math/README.md](file:///home/simon-ma/JEPA/lean-math/README.md)「发现的问题」。

---

### 2.10 替代结构：Looped Encoder——把「$E$ 主干 $\to$ $Z$」的前馈链折叠为权重共享的内部循环

> **动机**。§3.7.1 已把 Loop Transformer / DEQ 作为 **$Z$ 空间推理算子 $\Psi_h$** 的参考锚点：编码完成后，在 $Z$ 上把同一算子迭代到不动点。本节讨论一个**正交**的替换：把**编码器主干 $E\to Z$ 本身**（§2.2 中 $N$ 个互不相同的 Transformer/Mamba 块 $B_N\circ\cdots\circ B_1$ 加读出头投影到 $Z$）折叠为**权重共享的内部循环**——同一块 $B_\theta$ 迭代 $T$ 次再读出。这是现实中已有的结构：ALBERT（Lan et al. 2020，跨层参数共享）、Universal Transformer（Dehghani et al. 2019，自适应停步 ACT）、MR-Loop / Looped Transformer（Fan et al. 2025, ICLR 2025，输入注入的循环）、DEQ（Bai et al. 2019，不动点 + 隐式微分）。用户问的「在内部建立计算循环以优化空间使用或计算」正是这一类；本节给出其收益/代价的数学推导，并把核心断言形式化到 Lean（[`lean-math/LeanMath/Encoder/LoopedEncoder.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Encoder/LoopedEncoder.lean)）。
>
> **与 §3.7.1 的关键区别（勿混）**：§3.7.1 循环的是**推理算子 $\Psi_h$**（在 $Z$ 上、输入依赖、$h$ 自推断）；本节循环的是**编码器主干**（$\text{输入}\to Z$、对每个样本权重固定）。二者可叠加：先用回环编码器产出 $Z$，再在 $Z$ 上用 $\Psi_h$ 推理。本节替换的是「$E$ 主干 $\to$ 落入 $Z$」这一段的**参数组织方式**，不改 $Z$ 的契约，也不改 §3。

#### 2.10.1 定义

记序列长 $L$、主干隐藏维 $d_h$、潜空间维 $d$（$d:d_h=1:4$，见 §2.2.7）。令 $e=\mathrm{embed}(x)+\mathrm{pos}\in\mathbb R^{L\times d_h}$ 为前端嵌入（含位置编码），单块参数数为 $p$。

**前馈基线**（§2.2 现状）：$N$ 个互不共享的块 $B_i$（参数 $\theta_i$，$|\theta_i|=p$）串接，最后线性头投影到 $Z$：

$$
h_0=e,\quad h_{i+1}=B_i(h_i)\ (i=0,\dots,N-1),\qquad Z=W_{\mathrm{out}}\,h_N\in\mathbb R^{L\times d}. \tag{LE-1}
$$

总参数 $P_{\text{ff}}=N\cdot p+P_{\text{embed}}+P_{\text{head}}+P_{\text{pos}}$（embedding / 头 / 位置编码不参与层间共享）。

**回环编码器（MR-Loop 形式）**：单一共享块 $B_\theta$ 迭代 $T$ 次；每步把输入嵌入 $e$ 重新注入（input injection），再读出：

$$
\boxed{\ h^{(0)}=0,\quad h^{(t)}=B_\theta\big(h^{(t-1)}+e\big)\ (t=1,\dots,T),\qquad Z=W_{\mathrm{out}}\,h^{(T)}\ } \tag{LE-2}
$$

总参数 $P_{\text{loop}}=p+P_{\text{embed}}+P_{\text{head}}+P_{\text{pos}}$（块参数只存一份，与 $T$ 无关）。

> **为什么必须输入注入（MR-Loop 而非纯环 $h^{(t)}=B(h^{(t-1)})$）**：若 $B$ 的线性部分 $M$ 收缩（$\rho(M)<1$，见 §2.10.4），纯环的不动点 $h^*$ 满足 $h^*=Mh^*$，即 $h^*=0$，**与初值 $h^{(0)}$ 无关**——也就与输入 $x$ 无关，$Z$ 坍缩到常数（违反 §2.2.4 / §2.6 反塌缩）。输入注入 $h^{(t)}=Mh^{(t-1)}+Me$ 把 $e$ 作为**仿射常数项 $b=Me$** 每步重灌，不动点变为 $h^*=(I-M)^{-1}Me$，**显式依赖 $e$**。这是回环编码器可用的前提，也是 `mrLoop_no_input_collapse`（§2.10.7）要守住的契约。

#### 2.10.2 线性化骨架与收敛（DEQ 极限）

把块 $B_\theta$ 在不动点处线性化，记其线性部分为 $M\in\mathbb R^{d_h\times d_h}$（残差注意力块的 $B(h)=h+Mh+\text{非线性}$，此处取线性骨架；非线性项的处理见形式化边界）。MR-Loop 的线性骨架即仿射迭代

$$
h^{(t)}=M\,h^{(t-1)}+b,\qquad b=M\,e, \tag{LE-3}
$$

与 §3.7.3 PSCO、§2.9 CARO 的仿射不动点迭代**同构**（同一 `Reasoning/Affine.lean` 幺半群）。当 $M$ 严格收缩（算子范数 $\|M\|\le K<1$，或谱半径 $\rho(M)<1$，谱夹层见 §3.7.3）时：

1. **存在唯一不动点** $h^*=Mh^*+b$，由 Neumann 级数给出

$$
h^*=(I-M)^{-1}b=\sum_{j=0}^\infty M^j b,\qquad b=Me. \tag{LE-4}
$$

2. **误差几何衰减**（线性推广 `AssocMem.iterAff_error`，见 `affine_iter_error` / `mrLoop_error`）：

$$
h^{(t)}-h^*=M^t\big(h^{(0)}-h^*\big),\qquad \|h^{(t)}-h^*\|\le K^t\,\|h^{(0)}-h^*\|\xrightarrow{t\to\infty}0. \tag{LE-5}
$$

3. **DEQ 极限**：$T$ 足够大时 $h^{(T)}\approx h^*$，$Z=W_{\mathrm{out}}h^*$ 与 $T$ 无关（收益递减，可早停）。训练反传可用 DEQ 隐式微分（§3.7.1 式 (25)，此处 $J=M$），不展开 $T$ 步 rollout。

> 这正是「优化空间使用」的数学根因：权重共享使**跨循环的梯度检查点 / 隐式微分**合法——前向只需存当前态 $h^{(t)}$ 与不动点 $h^*$，激活显存从 $O(T\cdot L\cdot d_h)$ 降到 $O(L\cdot d_h)$（检查点）乃至 $O(1)$（DEQ 只存 $h^*$）。详见 §2.10.3 对比表。

#### 2.10.3 收益与代价：参数 / 算力 / 串行深度 / 显存

记单块前向算力 $C_{\text{block}}$（FLOPs）、$K=\|M\|<1$ 为收缩率。下表对比前馈基线（深度 $N$）与回环（迭代 $T$、单层共享）。

| 维度 | 前馈 $E_{\text{ff}}$（$N$ 层，不共享） | 回环 $E_{\text{loop}}$（$T$ 迭代，单层共享） | 说明 |
|---|---|---|---|
| **参数量**（容量代价） | $N\cdot p+P_{\text{前端}}$ | $p+P_{\text{前端}}$ | 同有效深度 $T=N$ 时主干参数 $\div N$（`loop_uses_fewer_params`，$N\ge2$）；前端 embed/head/pos 不共享，是省不掉的接口成本 |
| **算力 FLOPs** | $N\cdot C_{\text{block}}$ | $T\cdot C_{\text{block}}$ | 同深度 $T=N$ 时**持平**；省下的参数预算可加**宽**单层（更大 $p$）或加**深** $T$，换取「同参更深」。渐进持平已形式化：`eval_isBigO_T`（前向 $=O(T)$）、`checkpoint_eval_isBigO_T`（检查点总 $2T=O(T)$，仅常数 2 重算） |
| **串行深度**（墙钟关键路径） | $N$ | $T$ | 权重共享**不减少**串行步数，仍是 $T$ 步串行——不能加速单样本前向（并行度不变） |
| **训练显存（激活）** | $O(N\cdot L\cdot d_h)$（无检查点） | 朴素 $O(T\cdot L\cdot d_h)$；**检查点 $O(L\cdot d_h)$**；**DEQ 隐式 $O(1)$** | 空间优化的核心收益：共享权重使跨循环检查点 / 不动点反传合法。已形式化的只是抽象计数：朴素计数 $T+1=O(T)$ 且无界，检查点/DEQ 计数被直接定义为 1 故为 $O(1)$；这不是实际显存分配或检查点算法的证明。`trajectory_determined` 只证相同 $(f,h_0,T)$ 给出相同轨迹，未形式化“从检查点重建任意激活”的算法；DEQ 极限态收敛另有定理 |
| **权重访存**（内存带宽瓶颈） | 每步读 $N$ 套不同权重 | 每 $T$ 步只读 $1$ 套权重（可驻留 SRAM/缓存） | 内存带宽受限的加速器上，共享权重显著降低访能、提升吞吐——这是「优化计算」的另一面 |
| **推理** | 固定 $N$ 步 | 可自适应停步（ACT）；收缩时 $T$ 增大收益递减 | 类似 Universal Transformer；$T$ 可按样本难度分配 |
| **表达力（同深度 $T=N$）** | 各层独立（全函数空间） | 权重绑定（子集） | 只证回环函数族 $\subseteq$ 同深度前馈函数族（`looped_realized_by_feedforward`）；未证严格真子集，$T=1$ 等情形可相等，见 §2.10.5 |
| **表达力（同参数预算）** | 深度受限 $N\approx P/p$ | 可设 $T\gg N$（同参数下更深） | 「同参更深」潜在收益；但受 §2.10.4 梯度衰减限制，非免费 |
| **优化难度**（梯度代价） | 各层雅可比独立，可逐层放大/保持 | 共享权重 $\Rightarrow$ 回传 $\sum_t M^{T-t}$，几何衰减 | `gradient_decay_with_K`：第 $t$ 步梯度被 $K^{T-t}$ 抑制，$K$ 越小越早步越难传回——主要优化代价 |

> **诚实声明（2026-12-04 收紧）**：Lean 的 `IsBigO` 结论针对文件中定义的**抽象轨迹长度、显存计数和求值计数**：朴素计数为 $T+1$，检查点/DEQ 计数直接设为 1，检查点求值计数直接设为 $2T$。因此这些定理验证了计数函数的渐近性，并未证明实际张量显存、检查点实现或真实 FLOPs；`trajectory_determined` 只证轨迹由 $(f,h_0,T)$ 唯一决定，不证重建算法。DEQ 极限态按范数收敛另有定理。**仍为设计断言、未形式化**的是：常数因子、kernel 融合质量、真实 GPU 墙钟与访存带宽、非线性 transformer 块的表达力与「同参更深」泛化收益——这些需实测。三档规模的取舍见 §2.10.6 第 7 条。

#### 2.10.4 主要代价：梯度衰减与有效信用分配深度

权重共享回环的反传梯度是各迭代步贡献之和。线性化后，第 $t$ 步（$t$ 越小 = 越早）的梯度信号需穿过 $T-t$ 层共享雅可比 $M^\top$：

$$
\frac{\partial \ell}{\partial \theta}\bigg|_{\text{来自 }h^{(t)}} \propto \big(M^\top\big)^{T-t}\,\nabla_{h^{(T)}}\ell. \tag{LE-6}
$$

由算子范数次可乘性（`gradient_decay`，仅依赖 `le_opNorm`）：

$$
\boxed{\ \big\|M^n\,v\big\|\le \|M\|^n\,\|v\|\le K^n\,\|v\|,\quad K=\|M\|<1\ } \tag{LE-7}
$$

故 $K^{T-t}\to0$：**越早步的梯度被指数级抑制**，有效信用分配深度被收缩率 $K$ 限制。这是相对前馈（各层雅可比可独立调整、残差连接可保持范数）的**主要优化代价**——也是为什么必须用**谱夹层** $\delta<K<1-\gamma$（同 §3.7.3）而不是一味取小 $K$：$K$ 太小虽加速不动点收敛（LE-5），却把早期迭代的梯度杀光（LE-7），二者此消彼长。残差连接（$B(h)=h+\cdots$）把 $M$ 写成 $I+A$，把衰减从 $K^n$ 改善为 $(1+\|A\|)^n$ 的可控范围，是工程上缓解该代价的标准手段（未形式化）。

#### 2.10.5 表达力包含：回环 = 同深度前馈的权重绑定对角

形式化断言（`looped_eq_feedforward_tied`，无 `sorry`）：**任意回环网实现的函数，都能被一个同深度、所有权重层绑定为同一 $f$ 的前馈网实现**。令前馈网为层列表的复合 $\mathrm{feedforward}([f_1,\dots,f_N])=f_1\circ\cdots\circ f_N$，回环网为函数迭代 $\mathrm{looped}(f,T)=f^{\circ T}$，则

$$
f^{\circ T}=\mathrm{feedforward}\big(\underbrace{[f,\dots,f]}_{T}\big). \tag{LE-8}
$$

**推论（容量代价的精确表述）**：在固定深度 $T$ 下，回环可实现的函数族是前馈函数族的**子集**（取所有 $f_i=f$ 的对角切片），即

$$
\{\,f^{\circ T}:f\,\}\ \subseteq\ \{\,f_T\circ\cdots\circ f_1:f_i\,\}. \tag{LE-9}
$$

反向不成立：前馈可让各层相异（$f_i\neq f_j$），一般 $g\circ f$（$f\neq g$）不是某个 $h^{\circ 2}$。**故同深度下回环表达力严格弱于前馈**——这就是参数共享省下的容量代价。

**反向收益（非形式化，依赖宽/迭代极限）**：在**固定参数预算**下，回环可把省下的参数用于加宽单层或增大 $T$。充分宽的共享块 + 足够多迭代在函数逼近意义下是通用的（可逼近任意固定深度前馈），故「同参更深」存在表达力收益区间——但这依赖宽度/迭代的渐近论证与实测，不在 Lean 形式化范围内（见 §2.10.7 形式化边界）。

#### 2.10.6 契约核对（对照 AGENTS 规则与 math.md 既有前提）

1. **$Z$ 保持连续、不引入语义量化瓶颈**：$Z=W_{\mathrm{out}}h^{(T)}$ 是连续态的线性读出，全程 $\mathbb R^d$ 连续值；不施加 FSQ/VQ/RVQ（同 §2.6 / §2.9.5 接口契约）。数值精度量化（FP8/FP4）只降位宽不改语义。✅
2. **反塌缩**：输入注入（LE-2）使不动点 $h^*=(I-M)^{-1}Me$ **输入依赖**——$M$ 单射时不同输入 $e_1\neq e_2\Rightarrow$ 不同不动点（`mrLoop_no_input_collapse`），不会坍缩到与输入无关的单一状态；谱夹层封死 $M\to0$ 一步塌缩（同 §3.7.3 五道防线第 1 条）。✅
3. **$d:d_{\text{hidden}}=1:4$**：回环块隐藏维 $d_h$、读出头 $W_{\mathrm{out}}:d_h\to d$ 维持 §2.2.7 的比例 $r=4$ 不变；循环只改层间参数组织，不改维度比例。✅
4. **通路 / 关系分离（§4.5）**：回环迭代是**关系聚合**（对上下文反复重组），读出 $W_{\mathrm{out}}$ 是逐位置**通路**映射，二者仍分离；关系从「$N$ 个不同块的复合」变为「同一块的 $T$ 次复合」，通路仍 $O(L)$ 独立。✅
5. **与 §3 对齐推理的衔接**：回环只替换 $Z$ 的**生产者**（从 $N$ 层前馈换成单层 $T$ 迭代），产出的仍是连续 $Z$；§3.1 硬对齐、§3.2 交叉掩码、§3.4 PAC 在 $Z$ 之上照常进行，契约不变。✅
6. **与 §3.7.1 的正交性**：§3.7.1 循环 $Z$ 上的推理算子 $\Psi_h$（输入依赖、$h$ 自推断）；本节循环输入$\to Z$ 的编码器主干（样本内权重固定）。二者可叠加且不冲突：$E_{\text{loop}}$ 产 $Z$，$\Psi_h$ 在 $Z$ 上推理。✅
7. **三档规模可扩展性（AGENTS 模型规模规则）**：
   - **小规模（CPU 冒烟，$\le10$M）**：现有 `tiny`/`small` 的 $N$ 本就很小（$N=2\sim4$），回环收益不明显（$N\ge2$ 才严格省参，见 `loop_uses_fewer_params`）；但可直接设 $T=N$ 验证算法正确性（损失下降、不动点收敛、反塌缩），纯 CPU 可跑（回环块是纯 PyTorch，无 GPU-only 依赖，不进入 `pyproject.toml` 可选 extra）。
   - **中型（GPU + 真实数据，0.3B–7B）**：主要受益档。参数 $\div N$ 释放的预算可加宽单层或转给对齐/生成头；长上下文下跨循环梯度检查点把激活显存从 $O(N\cdot L\cdot d_h)$ 降到 $O(L\cdot d_h)$，是训练长序列的关键。支持 bf16/AMP、`torch.compile`、梯度检查点（均为成熟库能力）。
   - **大规模（scaling 极限）**：权重共享是规模化刚需（ALBERT 已实证跨层共享可降参数 ~18×）；DEQ 隐式微分使有效迭代深度 $T$ 可远超显存允许的展开深度，$O(1)$ 激活支撑极深有效深度，用于检验 scaling law 的收益/拐点。若引入 GPU-only 隐式求解器，按 AGENTS 规则放入 `pyproject.toml` 可选 extra，保证第 1 档仍纯 CPU。

#### 2.10.7 Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理）

(LE-3)–(LE-9) 的核心断言已在 [`lean-math/LeanMath/Encoder/LoopedEncoder.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Encoder/LoopedEncoder.lean)（命名空间 `LoopedEncoder`）机械化；收敛性复用既有 `Reasoning/Affine.lean` / `Reasoning/Contractive.lean` / `Encoder/AssociativeMemory.lean`：

| 断言 | 定理 | 对应公式 |
|---|---|---|
| (LE-8) 回环 = 同深度前馈的权重绑定特例 ⇒ 函数族包含 (LE-9) | `looped_eq_feedforward_tied` / `looped_realized_by_feedforward` | §2.10.5 |
| 参数量：同有效深度下回环 $\le$ 前馈；$N\ge2,p>0$ 时严格省 | `loop_uses_no_more_params` / `loop_uses_fewer_params` | §2.10.3 |
| (LE-5) 仿射迭代误差恒等式（线性推广 `AssocMem.iterAff_error`） | `affine_iter_error` / `mrLoop_error` | §2.10.2 |
| 反输入塌缩：$M$ 单射 $\Rightarrow e_1\neq e_2\Rightarrow$ 不动点不同（输入依赖） | `mrLoop_no_input_collapse` | §2.10.2 / 契约核对 2 |
| (LE-7) 梯度衰减 $\|M^n v\|\le\|M\|^n\|v\|\le K^n\|v\|$（优化代价） | `gradient_decay` / `gradient_decay_with_K` | §2.10.4 |
| 留存轨迹长度 $=T+1$；朴素激活显存 $=O(T)$ 且无界（故非 $O(1)$，对比严格） | `length_trajectory` / `baseline_memory_isBigO_T` / `baseline_memory_unbounded` | §2.10.3 |
| 检查点 / DEQ 的**抽象计数函数**直接定义为 1，故 $=O(1)$；不是实际显存算法证明 | `checkpoint_memory_isBigO_one` / `deq_memory_isBigO_one` | §2.10.3 |
| 前向求值计数定义为 $T$、检查点计数定义为 $2T$，故 Big-O 由定义得到；不是真实 FLOPs | `eval_isBigO_T` / `checkpoint_eval_isBigO_T` | §2.10.3 |
| 相同 $(f,h_0,T)$ 给出相同轨迹；未形式化“只存检查点即可重建任意激活”的算法 | `trajectory_determined` | §2.10.3 |
| $\|M\|<1$ 时迭代态按范数 $\to$ 不动点 $fp$（DEQ 极限只需留存 $fp$） | `mrLoop_tendsTo_fixedPoint`（拼 `mrLoop_error` + `gradient_decay` + `AssocMem.real_pow_tendsto_zero`） | §2.10.2 / §2.10.3 |
| $M$ 收缩 $\Rightarrow$ 收敛到唯一不动点（DEQ 极限） | 复用 `Contractive.contraction_comp` + mathlib Banach；标量/对角收敛 `AssocMem.real_pow_tendsto_zero` | §2.10.2 (LE-4)(LE-5) |

> **形式化边界（诚实）**：Lean 证明的是**代数恒等式（函数迭代 = 列表复合）、参数计数、线性仿射误差与输入依赖性、算子范数幂次界，以及抽象计数函数的渐近 $O(\cdot)$**（mathlib `Asymptotics.IsBigO`：朴素计数 $=O(T)$、被定义为 1 的检查点 / DEQ 计数 $=O(1)$、求值计数 $=O(T)$；这不等于实际显存/FLOPs 验证；轨迹确定性与 DEQ 收敛另证）——代数结论对任意域 $K$、任意模 $V$、任意（连续）线性 $M$ 成立；复杂度结论对 $T\to\infty$ 的 `Filter.atTop` 成立。**未形式化**的部分：常数因子与真实墙钟 / 访存带宽 / kernel 融合（§2.10.3 表）、非线性 transformer 块的表达力与「同参更深」泛化收益（§2.10.5 反向收益）、DEQ 隐式微分的数值稳定性与求解精度、残差连接对衰减的改善（§2.10.4）、充分宽 / 迭代极限的通用性——均为设计分析，依赖实测，见 [lean-math/README.md](file:///home/simon-ma/JEPA/lean-math/README.md)「发现的问题」。与 §2.9 CARO 一样，线性化骨架是数学分析的对象，真实块的非线性行为需实验验证。

---

### 2.11 跨模态训练速率对齐：编码器侧的统计同空间改造（方向 A / B / C 与统一方案 D）

> **【实现状态 · 已移除】** 本节方向 A / B / C / D 的全部训练改造（`CalibrationLayer`、健康调制、per-modality 自适应 $\lambda$、摘要对齐）及其 `calib_*`/`rho_*` 配置与损失项已从代码中移除。下文推导与 Lean 命题**保留为归档**，供未来设计参考；当前代码无对应实现。

> 本节动机来自远程训练暴露出的两个架构级顽疾（已由前述命题与历史 A/B 排除若干下游补丁路线，见 §2.2.8.1 / §2.2.8.2）：
> 1. **统计特征传不到后面**：模态编码器产生的方差 / 协方差 / 梯度在到达反塌缩观测点前被归一化、池化、ρ 常数替换层层稀释，逃逸梯度量级被对齐拉力锁死（align_gauss 钉死 0.9x 的根因，命题已 Lean 验证）。
> 2. **跨模态训练速率不一致**：图像前端（冻结 SigLIP-2）与文本前端（随机 embedding）起跑信噪比差几个数量级；ρ 的批内相对阈值在两模态不可比；率失真地板不对称（§2.4 文本 $D^\star>0$、图像可近无损）——这些被 PAC 课程（§3.4）事后补救，但没有从架构上让两模态"起跑条件"对齐。
>
> 本节给出三个可机器检验的编码器侧改造方向（A/B/C），并在推导中收敛出一个统一方案 D。所有方向先满足 **§2.1 的两条刚性契约**（命题 1：$Z$ 连续不塌；$Z$ 上不允许瓶颈离散变换），再谈收益。核心命题已 Lean 形式化（§2.11.6 对照表，`lake build` 通过、无 sorry / 无新增公理）。

#### 2.11.0 统一诊断：沿流水线的"统计空间错配"

把单模态编码器流水线写清楚（与 [encoder.py](file:///home/simon-ma/JEPA/model/encoder.py) 对齐）：对模态 $m\in\mathcal{M}$，

$$
u_m\in\mathbb{R}^{B\times L_m\times H}\;\xrightarrow{\;\rho_m\;}\;\tilde u_m\;\xrightarrow{\;E_{\text{shared}}\;}\;h_m\in\mathbb{R}^{B\times L_m\times H}\;\xrightarrow{\;W_m^{\text{head}}\;}\;z_m\in\mathbb{R}^{B\times L_m\times d}\;\xrightarrow{\;\text{pool}+\ell^2\;}\;\text{readout}_m\in\mathbb{R}^{B\times d}.
$$

其中 $H$ 为 `hidden_dim`、$d$ 为潜空间维度。问题在于 **四个决策各自活在不同的统计空间里，彼此不对话**：

| 决策 | 所在空间 | 观测 / 判据 |
|------|----------|-------------|
| ρ 丢/留 | 记忆投影 $\mathbb{R}^{64}$（`head_dim`） | $\rho_t=\|v-Mk\|^2$ 与批内 $\mu+z\sigma$ 阈值 |
| 共享主干 $E$ | $\mathbb{R}^H$ | 被迫同时适配图像 patch 分布与文本 embedding 分布 |
| 反塌缩 var/cov/gauss | $\mathbb{R}^d$（token 级，$B\!\cdot\!L$ 行） | 逐维方差 / 协方差正则 |
| 对齐 / align_var/gauss | $\mathbb{R}^d$（readout，仅 $B$ 行） | $\ell^2$ 归一化后跨样本统计 |

于是：(i) ρ 判据（64 维）与反塌缩保护（$d$ 维）之间**没有梯度通路**——ρ 可能恰好丢掉反塌缩想保留的跨样本变异方向；(ii) readout 先把 $L$ 维序列压到 $B$ 行，再在小 batch（$B\!=\!2$）下做统计，秩亏 $\le 2\ll d$，这正是 §2.2.8.1 反复踩中的小 batch 伪影根因；(iii) 两模态前端分布差异大，共享主干 $E$ 学不到模态无关的通用变换。

**统一处方**：引入一个**跨模态共享的低维统计摘要 $\hat W$**（§3.4.3 / 附录 §8.5 已提出其用于跨模态门控），让"该保留什么（ρ）""什么是健康（反塌缩）""模态是否对齐（分布匹配）"三个决策都在**同一个 $\hat W$ 坐标空间**里说话。方向 A 把各模态标定进 $\hat W$，方向 B 让 $\hat W$ 调制 ρ，方向 C 让各模态在 $\hat W$ 上有独立的码率预算——三者在 D 中合拢。

> 关于 $\hat W$ 的小 batch 稳健性（关键设计点）：$\hat W$ 必须是**序列级**（沿 $L$ 聚合）而非**批级**（沿 $B$ 聚合）摘要。图像 $L_I\!\approx\!196$、文本 $L_T\!\approx\!64\text{–}128$，远大于 $d$，故单个样本内部的序列协方差即可满秩估计——**即使 $B\!=\!1$ 也稳定**，从根上绕开小 batch 秩亏。批级摘要（readout → $[B,d]$ → 跨 $B$ 统计）在 $B\!=\!2$ 下秩亏 $\le2$，已被历史验证为死路，不得复用。

---

#### 2.11.1 方向 A：模态前端可逆仿射标定 + 序列级方差谱匹配

**目的**：让两模态进入共享主干 $E$ 前的特征分布（方差谱、信噪比）落在同一量级，解除 $E$ 同时适配两种差异巨大分布的负担，使反塌缩正则在两模态上量级可比。

**构造**。在 ρ 之前、前端输出 $u_m$ 之后，插入一个**模态专属、逐特征可逆仿射标定层**：

$$
\mathcal{C}_m:\; u_m \;\longmapsto\; A_m\, u_m + b_m,\qquad A_m=\mathrm{diag}(a_{m,1},\dots,a_{m,H}),\quad a_{m,j}>0. \tag{2.11-A}
$$

$A_m,b_m$ 为可学习参数（每模态一份，薄接口，符合 §2.8"薄接口 + 厚共享主干"）。之所以选**可逆仿射**而非归一化，见下方命题 (A1)–(A2)。

**标定目标**（A 的训练信号）：让标定后各模态的**序列级方差谱**对齐到共享目标 $\bar\sigma\in\mathbb{R}^H_{>0}$（可设为 1，或设为两模态的几何均值）：

$$
\mathcal{L}_{\text{align-var}}^{(m)}=\sum_{j=1}^{H}\Big(\hat\sigma^{(m)}_j-\bar\sigma_j\Big)^2,
\qquad \hat\sigma^{(m)}_j=\mathrm{std}_{\ell,\text{detach}}\big([\mathcal{C}_m(u_m)]_{\ell,j}\big). \tag{2.11-A2}
$$

$\hat\sigma$ 沿 $L$（序列维 + 必要时跨样本）计算、`detach` 目标以稳定训练。这是一个**二阶统计匹配**，可直接用 Bures–Wasserstein 距离 $d_B$ 度量两模态标定后协方差的接近程度（§2.2.9 / CovarianceReg.lean 已机械化其正定度量性质）。

**命题 A1（保秩 ⇒ 标定本身不塌缩）**。对任意特征矩阵 $X\in\mathbb{R}^{N\times H}$（$N$ 为任意聚合行数，如 $B\!\cdot\!L$）与任意可逆 $A\in\mathbb{R}^{H\times H}$，

$$
\mathrm{rank}(A X)=\mathrm{rank}(X). \tag{2.11-A3}
$$

证明：左乘可逆矩阵是行空间的线性同构，不改变秩（Lean：`rank_preserved_by_invertible_left`）。

> 含义：**可逆仿射标定不可能是塌缩的原因**。塌缩 = 有效秩下降（§2.2.8），而 (2.11-A3) 说标定保持秩。反之，非可逆操作（如除以近零标准差的归一化、mean-pool）会降秩——这正是"统计传不到后面"的机制。选可逆仿射是刻意的：它给模型对齐尺度的自由度，却不授予它丢弃信息的自由度。

**命题 A2（光滑 ⇒ 保 $Z$ 连续契约）**。$\mathcal{C}_m$ 是 $u_m$ 的有理线性函数（$a_{m,j}>0$ 远离 0），故处处连续可微；与 $E,W^{\text{head}}$ 复合后 $z_m$ 仍为输入的连续映射，不引入量化瓶颈，满足命题 1 的 $Z$ 连续性契约（Lean：`calibration_smooth`）。

**命题 A3（方差谱匹配 ⇒ 分布距离压缩）**。设 $\Sigma_m$ 为标定后模态 $m$ 特征的协方差，$\bar\Sigma=\mathrm{diag}(\bar\sigma_j^2)$ 为目标。最小化 $\mathcal{L}_{\text{align-var}}^{(m)}$ 使 $\Sigma_m\to\bar\Sigma$（逐元素），从而两模态标定协方差的 Bures 距离满足

$$
d_B(\Sigma_I,\Sigma_T)\;\le\; d_B(\Sigma_I,\bar\Sigma)+d_B(\Sigma_T,\bar\Sigma)
\;\le\; \|\hat\sigma_I-\bar\sigma\|_2+\|\hat\sigma_T-\bar\sigma\|_2, \tag{2.11-A4}
$$

即方差谱失配被压缩 ⇒ 二阶分布距离被压缩（Lean：`var_mismatch_bures_bound`，三角不等式 + 对角情形 $d_B$ 的闭式）。

> 诚实边界（A）：A3 只保证**二阶**分布距离被压缩；高阶矩 / 全分布形状差异（图像 patch 的空间相关性 vs 文本的离散语义）不在二阶统计里，需方向 D 的更高阶匹配或核 MMD（§2.2.12）进一步处理。可逆仿射也无法改变分布的非高斯性。A 解决的是"起跑尺度对齐"，不是"分布完全一致"。

---

#### 2.11.2 方向 B：$Z$ 序列级健康信号调制 ρ 阈值（澄清：ρ 只在 token 层有损，$Z$ 从不丢弃）

**先澄清一个表述**（回应讨论中的歧义）：当前架构里 **ρ 的有损压缩只作用在模态输入的 token 层**（$\tilde u_m$，$\mathbb{R}^H$），被 ρ 判为冗余的 token 被替换为常数 `mask_token` 再送进主干；**潜空间 $Z$ 从不被有损丢弃或量化**——这是 §2.6 契约（"$Z$ 是精华，不再二次有损"）和命题 1 的硬约束。方向 B 不是"在 $Z$ 上做丢弃"，而是：**用一个对 $Z$ 的轻量健康预览去调制 ρ 的丢/留阈值**，让"该保留什么"第一次看到"下游需要什么统计"。ρ 仍然只动 input token，$Z$ 仍然连续满秩——契约不变。

**构造**。定义模态 $m$ 的**序列级健康标量**（沿 $L$ 聚合，小 batch 稳健，见 §2.11.0）：

$$
s_m\;=\;\frac{1}{d}\sum_{j=1}^{d}\mathrm{std}_{\ell}\big(z_{m,\ell,j}\big)\;\in\mathbb{R}_{\ge 0}, \tag{2.11-B1}
$$

即 $z_m$ 沿序列维的逐维标准差的均值。$s_m\approx0$ 意味着 token 序列塌缩为跨位置常数——**一个真实且 $B$-稳健的塌缩信号**（$L\gg d$，单样本即满秩可估）。当前反塌缩在 readout（$B$ 行）上看不到这个信号；B 把它显式取出来。

用 $s_m$ **连续调制** ρ 的有效阈值：

$$
\epsilon_{\rho,m}\;=\;\epsilon_{0,m}\;-\;\kappa_m\cdot g(s_m), \qquad g(s)=\max(0,\; s_0-s),\quad \kappa_m>0. \tag{2.11-B2}
$$

$g$ 是连续整流：当 $s_m\ge s_0$（健康）时 $g=0$，阈值不动（不干预）；当 $s_m<s_0$（塌缩）时 $g>0$，**降低阈值** $\Rightarrow$ keep 更易满足（$\rho>\epsilon$ 更易成立）$\Rightarrow$ 保留更多 token $\Rightarrow$ 更多变异进入主干 $\Rightarrow s_m$ 回升。这是一个**自限负反馈环**：塌缩触发少压缩，健康时不干预。

**命题 B1（ρ 仍只在 token 层，$Z$ 契约不变）**。调制只改变标量阈值 $\epsilon_{\rho,m}$；keep 掩码 $k_t=\mathbf{1}[\rho_t>\epsilon_{\rho,m}]$ 的作用对象仍是 trunk 输入 $\tilde u_m$，$Z=W^{\text{head}}E(\tilde u)$ 的计算路径与值域（$\mathbb{R}^{B\times L_m\times d}$ 连续统）不变。故不违反"$Z$ 不二次有损 / 不量化"契约（Lean：`rho_acts_on_input_not_z`——形式化 $Z$ 是 $\tilde u$ 的函数、与丢弃决策在输入侧的事实分离）。

**命题 B2（调制保 keep 单调性与率失真结构）**。对固定 $\rho_t$，keep 关于阈值 $\epsilon$ 单调不增（$\epsilon\uparrow\Rightarrow$ keep 更难），这与原 `keep_antitone_in_z` 同构（阈值 $=\mu+z\sigma$ 是 $z$ 的增函数）；把 $\epsilon$ 换成连续函数 $\epsilon_{\rho,m}(s_m)$ 不破坏该单调性。码率 $R=\frac1{BL}\sum b_t$、失真 $D$ 的代数形式不变，故 §2.6 的 KKT 充分性（RhoCompress.lean `kkt_sufficient`）与投影更新不动点 ⇒ 互补松弛（`update_fixedpoint_implies_cs`）**仍然适用**——调制只是把阈值从常数重参数化为 $s_m$ 的连续函数，不动率失真优化的代数结构（Lean：`modulation_preserves_kkt_structure`）。

**命题 B3（反馈方向正确：塌缩 ⇒ 少压缩）**。$g$ 的符号选择保证：$\partial s_m/\partial(\text{keep率})>0$（保留更多携带变异的 token 提升序列方差）与 $\partial\epsilon/\partial g<0$ 同向，故塌缩（$s_m\downarrow$）经 $g$ 放大 $\Rightarrow \epsilon\downarrow\Rightarrow$ keep 率 $\uparrow$，梯度方向指向"逃逸塌缩"。该符号一致性是反馈不自毁的代数条件（Lean：`feedback_sign_consistent`）。

> 诚实边界（B）：B2 只保证**代数结构**不变（KKT 仍适用），不保证调制后系统的**收敛速率 / 不动点稳定性**——那依赖 $\kappa_m,s_0$ 与训练动力学，属设计断言（类比 RhoCompress 的"问题 13"）。B 也不直接对齐两模态的统计（那是 A），只让压缩决策感知下游健康。$s_m$ 是二阶摘要；若塌缩发生在高阶矩，$s_m$ 看不到，需 D 引入更高阶摘要。

---

#### 2.11.3 方向 C：per-modality 自适应 $\lambda$（共享 $\lambda$ 的代数障碍）

**目的**：让各模态各自收敛到自己的率失真最优点，不因共享一个码率旋钮 $\lambda$ 互相拖慢（§2.4 已证文本与图像的率失真地板不对称）。

**构造**。把 §2.6 的单 $\lambda$ 推广为**每模态独立的对偶乘子** $\lambda_m$，各模态独立做投影超梯度上升：

$$
\lambda_m\leftarrow\max\big(0,\;\lambda_m+\eta_m\,(R_m-R_m^\star)\big),\qquad m\in\mathcal{M}, \tag{2.11-C1}
$$

其中 $R_m^\star$ 是模态 $m$ 的目标码率（文本受失真地板约束天然更低，图像更高），$R_m$ 为该模态实际平均码率。

**为什么必须 per-modality：共享 $\lambda$ 的代数障碍**。

**命题 C1（单 $\lambda$ 一般无法同时命中两个模态的互补松弛）**。两模态约束问题的 KKT 互补松弛条件为

$$
\lambda\ge0,\quad \lambda\cdot(R_I-R_I^\star)=0,\quad \lambda\cdot(R_T-R_T^\star)=0. \tag{2.11-C2}
$$

若 $\lambda>0$，则要求 $R_I=R_I^\star$ **且** $R_T=R_T^\star$ **同时**成立——两个独立方程、一个未知标量 $\lambda$。当 $R_I(\lambda),R_T(\lambda)$ 作为 $\lambda$ 的函数具有不同截距 / 斜率时，一般无解（Lean：`shared_lambda_generically_infeasible`——构造仿射速率函数 $R_m(\lambda)=\alpha_m-\beta_m\lambda$ 的有限 witness，使两目标无公共解）。若 $\lambda=0$，则两约束均可被违反。故**共享 $\lambda$ 一般不能让两模态同时紧约束**，必有一个模态的码率预算被浪费或透支——这正是跨模态训练速率不一致在优化层的根因。

**命题 C2（可分问题的块对角 KKT）**。多模态率失真问题是**可分的**：

$$
\min_{\{x_m\}}\sum_m D_m(x_m)\quad\text{s.t.}\quad R_m(x_m)\le R_m^\star\;\;(m\in\mathcal{M}), \tag{2.11-C3}
$$

其拉格朗日 $L=\sum_m\big(D_m(x_m)+\lambda_m R_m(x_m)\big)$ 按模态解耦。若每个 $(x_m^\star,\lambda_m^\star)$ 各自满足单模态 KKT（RhoCompress `kkt_sufficient` 逐模态实例化），则 $(x_I^\star,x_T^\star)$ 是 (2.11-C3) 的联合最优解（Lean：`block_diagonal_kkt`）。

**命题 C3（per-modality 投影更新不动点 ⇒ 逐模态互补松弛）**。对每个模态独立应用 `update_fixedpoint_implies_cs`：若 $\lambda_m^\star$ 是 (2.11-C1) 的不动点，则 $\lambda_m^\star\cdot(R_m(x_m^\star)-R_m^\star)=0$。各模态独立命中自身 KKT ⇒ 联合最优（Lean：`per_modality_update_fixedpoint_implies_cs`，由逐模态实例化拼合）。

> 诚实边界（C）：C 解决的是**码率预算的模态间解耦**，不解决"统计特征传不到后面"（那是 A/B）。$R_m^\star$ 的设定仍需人工先验或自动调度（PAC 阶段比例），属设计断言。投影超梯度上升的收敛速率 / 步长 $\eta_m$ / 批内稳定性同 RhoCompress"问题 13"。

---

#### 2.11.4 统一方案 D：以共享摘要 $\hat W$ 为中心的"统计同空间"编码器

A/B/C 三个方向分别攻击统计空间错配的不同侧面，但单独使用各有盲区（A 不连 ρ 与反塌缩、B 不对齐模态分布、C 不传统计）。把它们围绕 **§2.11.0 的共享摘要 $\hat W$** 合拢，得到统一架构：

$$
\boxed{
\begin{array}{l}
u_m \;\xrightarrow{\;\mathcal{C}_m\;(\text{A:可逆仿射标定})\;}\; \hat u_m
\;\xrightarrow{\;\rho_m\;(\text{阈值 }\epsilon_{\rho,m}\text{ 由 }\hat W\text{ 调制，B})\;}\; \tilde u_m
\;\xrightarrow{\;E_{\text{shared}}\;}\; h_m
\;\xrightarrow{\;W_m^{\text{head}}\;}\; z_m\\[4pt]
\hat W\;=\;\mathrm{summary}\big(\{z_m\}_{m\in\mathcal{M}}\big)\quad\text{（沿 }L\text{ 聚合的序列级统计},\ B\text{-稳健）}\\[2pt]
\hat W\;\longmapsto\;\begin{cases}\text{调制 }\epsilon_{\rho,m}\;(\text{B 反馈：塌缩}\Rightarrow\text{少压缩})\\
\text{反塌缩正则观测点（var/cov/gauss 算在 }\hat W\text{，与 }\rho\text{ 判据同空间）}\\
\text{分布匹配目标（A：两模态在 }\hat W\text{ 的边缘对齐）}\\
\text{per-modality 码率预算（C：}R_m^\star\text{ 基于 }\hat W\text{ 的模态贡献设定）}\end{cases}
\end{array}}
\tag{2.11-D}
$$

**为什么 D 比 A/B/C 单独更好**：

1. **"统计特征传不到后面"被从根上解决**：不再寄希望于统计量自己穿过池化 / 归一化存活，而是把 $\hat W$ **显式路由**为所有决策的公共坐标。ρ 的 keep、反塌缩、分布匹配、码率预算都从 $\hat W$ 读取——决策空间统一，梯度通路闭合。
2. **小 batch 稳健**：$\hat W$ 沿 $L$ 聚合（$L\gg d$），单样本即可满秩估计，绕开 $B\!=\!2$ 秩亏（§2.11.0）。这是 D 相对"在 readout 上堆反塌缩"路线的决定性优势——后者已被历史验证为死路。
3. **训练速率对齐是架构内生的**：A 让起跑尺度对齐、C 让码率预算解耦、B 让压缩感知健康——三管齐下，不再依赖 PAC 课程事后补救（PAC 退化为可选的稳定化手段而非必要条件）。

**$\hat W$ 的具体形态（设计选择，需实验）**：最简为各模态 $z_m$ 的序列级逐维均值 / 标准差拼接 $\hat W_m=[\mu_m;\sigma_m]\in\mathbb{R}^{2d}$，跨模态拼接或交叉注意力得到共享 $\hat W$；更高阶可接入核 MMD 摘要（§2.2.12）以捕获非高斯形状。**先实现二阶版，用 tiny 冒烟验证 $\hat W$ 的确把塌缩信号传到了 ρ**，再考虑高阶。

**实现顺序建议**（依赖关系）：A 是 B/C 的基础（先让输入尺度可比，调制与码率才有意义），故 **A → B → C → 合拢 D**。每步先 Lean 验证核心命题（本节已完成），再 tiny 冒烟，再中型。

> 诚实边界（D）：$\hat W$ 的"摘要是否信息充分"是设计断言——若把 $z_m$ 压得太狠，$\hat W$ 本身可能成为新瓶颈（但它是连续摘要不是量化码本，不违反命题 1，只可能损失信号）；$\hat W$ 引入的额外参数与算力需计入三档伸缩；跨模态 $\hat W$ 的交叉注意力可能引入模态间负迁移（需消融）。这些均需实验验证，Lean 只覆盖代数契约（保连续、保秩、KKT 结构不变）。

---

#### 2.11.5 三档伸缩、GPU 友善与契约核对

- **三档共用**：$\mathcal{C}_m$（线性，$O(H)$ 参数 / 模态）、$s_m$ 与 $\hat W$（逐元素统计，无新参数）、per-modality $\lambda_m$（标量，无参数）——均为逐元素 / 线性算子，`torch.compile` + bf16 友好，CPU 冒烟档（tiny/small）与大规模档同构，仅靠 config 切换。不引入 GPU-only 依赖，无需放 `pyproject.toml` 可选 extra。
- **GPU 路径**：$s_m$、$\hat W$ 的统计是一次 `mean`/`std`（沿 $L$），完全向量化、无跨样本串行；标定是 broadcast 乘法，融合进现有 LayerNorm 残差路径零额外访存。
- **契约核对**：
  1. $Z$ 保持连续（A2）——✅ 可逆仿射 + 连续调制；
  2. $Z$ 上无瓶颈离散（B1）——✅ ρ 只动 input token，$Z$ 值域不变；
  3. 反塌缩约束连续作用于 $Z$（§2.2.6）——✅ $\hat W$ 是 $Z$ 的连续函数；
  4. 跨模态统一在 $Z$、记忆 $M$ 模态内私有（§2.6 契约）——✅ 方向不改变 $M$ 的模态私有性，只调制其阈值；
  5. 三档参数量可解释（§2.8）——✅ 仅薄接口增量。

---

#### 2.11.6 Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理）

核心命题在 [`lean-math/LeanMath/Encoder/ModalityAlignment.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Encoder/ModalityAlignment.lean) 机械化，纯实线性代数 / 初等分析，不依赖测度论：

| 命题 | 定理 | math.md |
|------|------|---------|
| (A1) 可逆左乘保秩 ⇒ 标定不塌缩 | `ModalityCalibration.rank_preserved_by_invertible_left` | 式 (2.11-A3) |
| (A2) 标定光滑 ⇒ 保 $Z$ 连续 | `ModalityCalibration.calibration_smooth` | (A2) |
| (A3) 方差失配 ⇒ Bures 距离上界 | `ModalityCalibration.var_mismatch_bures_bound` | 式 (2.11-A4) |
| (B1) ρ 作用于 input 而非 $Z$（契约分离） | `RhoThresholdModulation.rho_acts_on_input_not_z` | 命题 B1 |
| (B2) 阈值调制保 keep 单调性与 KKT 结构 | `RhoThresholdModulation.modulation_preserves_kkt_structure` | 命题 B2 |
| (B3) 反馈符号一致（塌缩⇒少压缩） | `RhoThresholdModulation.feedback_sign_consistent` | 命题 B3 |
| (C1) 共享 $\lambda$ 一般无法同时命中两模态紧约束 | `MultiModalRateControl.shared_lambda_generically_infeasible` | 命题 C1 |
| (C2) 可分问题块对角 KKT ⇒ 联合最优 | `MultiModalRateControl.block_diagonal_kkt` | 命题 C2 |
| (C3) per-modality 投影更新不动点 ⇒ 逐模态互补松弛 | `MultiModalRateControl.per_modality_update_fixedpoint_implies_cs` | 命题 C3 |

> 仍未形式化（诚实）：调制后系统的收敛速率与不动点稳定性（B 的动力学）、$\hat W$ 摘要的信息充分性、$R_m^\star$ 的最优设定、高阶分布匹配——均为设计断言，依赖实测，见 [lean-math/README.md](file:///home/simon-ma/JEPA/lean-math/README.md)「发现的问题」。

---

#### 2.11.7 实现落地注记（历史归档；当前代码已移除）

> **2026-12-04 状态**：以下 A/B/C/D 配置、模块与损失均已从当前代码删除，不能作为现存接口调用。保留此表仅为追溯历史实现及对应数学命题；当前状态以 §2.11 开头的“已移除”声明为准。

当时 A/B/C/D 曾全部落地为默认全关、向后兼容的 config 开关（`model/config.py`），tiny/CPU 冒烟通过。逐项映射：

| 方向 | config 开关（默认值 = 关） | 数学命题 | 代码位置 |
|------|--------------------------|---------|---------|
| A 可逆仿射标定 | `calib_enabled`(False)、`calib_var_weight`(0.0) | A1/A2/A3 | `model/encoder.py` `CalibrationLayer`（softplus 正定对角 A，ρ 前）；`training/losses.py` 方差谱匹配 |
| A 共享目标 $\bar\sigma$ | （取两模态当前谱的**几何均值**、detach） | A3 式 (2.11-A4) | `losses.py` `sbar = sqrt(si·st)`（推导允许「几何均值」分支） |
| B 健康调制阈值 | `rho_health_enabled`(False)、`rho_health_kappa`(0.0)、`rho_health_s0`(0.5) | B1/B2/B3 | `encoder.py` `RhoCompressor.forward`（`eps_rho -= κ·max(0,s0−s)`）；ρ 仍只动 input token |
| B 滞后 EMA 反馈 | `rho_health_ema`(0.1) | 诚实边界（循环依赖） | `jepa.py` 注册 buffer `health_s_img/txt`；`losses.py` 本步 z 算 $s_m$、EMA 回写、下一步读（detach+clone 切断梯度环与版本冲突） |
| C per-modality λ | `rho_rate_weight_i/t`(−1 ⇒ 回退共享) | C1/C2 | `losses.py` 拆 `rate_i/rate_t`、总损失 `lam_i·rate_i + lam_t·rate_t` |
| C 自适应对偶上升 | `rho_rate_adaptive`(False)、`rho_rate_lr`(0.01)、`rho_rate_target_i/t` | C3 | `losses.py` 末尾 `λ ← max(0, λ+η(R−R*))`（buffer `lambda_rate_i/t`，一步滞后） |
| D 共享摘要 $\hat W$ | `summary_align_weight`(0.0) | 2.11-D | `losses.py` 取 $\hat W$ 的 $\sigma$ 分量（沿 $L$ 逐维 std）做跨模态谱对齐；**先实现二阶版**，$\mu$ 分量与 $\hat W\to R_m^\star$ 路由留待后续 |

$B$ 稳健性：$s_m$ 与 $\hat W$ 均沿序列维 $L$ 聚合（`std(dim=1)`），单样本满秩可估，绕开 readout 上 $B\le 2$ 的秩亏死路。三档同构：标定 O(H)、统计无新参数、λ 为标量，`torch.compile`+bf16 友好，无 GPU-only 依赖（§2.11.5）。

> 与推导一致、无偏离：$\bar\sigma$ 选几何均值、B 用滞后 EMA、C 自适应默认关、D 仅二阶——均为 §2.11.1/2.11.2/2.11.4 明确允许的设计选择，未变更任何命题，故 Lean 证明仍全部有效。

**正确性修正（实现 ↔ 命题 C3 前提对齐，无命题变更）**：命题 C3 的投影上升用的 $R_m$ 是**真实**码率。但课程 §3.4.2 的 S1 休眠期（$t<\text{curriculum\_rho\_start}$）`RhoCompressor` 走 `active=False` 分支，返回 $b_t=0$ 占位（`encoder.py`），并非真实码率。若据此更新 $\lambda$，会把 $(0-R_m^\star)<0$ 的假信号灌入对偶上升，使 $\lambda_m$ 在 S1 单调被夹到 $0$，S2 开门后 C 失效（实测：$\lambda_I$ 从 $0.2$ 在 step 20 即被夹到 $0$）。修正：`losses.py` 的 $\lambda$ 更新加门控 `gates["rate"]>0`，仅在 $\rho$ 激活、$R_m$ 为真实码率时上升；S1 冻结 $\lambda_m$ 于初值。这使代码满足命题 C3 的前提（$R_m$ 真实），不改变任何命题或证明，curriculum 旁路（⇒ gate 恒 1）的冒烟仍全绿。

## 2.12 共享/私有架构分解的最优性审计：薄接口 + 厚共享主干的推导与边界（推导 + Lean 验证）

**动机。** 当前实现是「模态特化薄接口 + 全模态共享主干」：图像/文本前端（`patch_embed` / `nn.Embedding`）、各模态解码器、私有记忆 $\bar M_m$ 是每模态独有的；产生 $Z$ 的主干 $E$、潜空间 $Z$、算子 $\Psi$、Flow 速度场与 score 头是全模态共享的（[jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) `share_trunk`、[encoder.py](file:///home/simon-ma/JEPA/model/encoder.py)、[config.py](file:///home/simon-ma/JEPA/model/config.py)）。§3.2 断言这是「正确形态」，并称「统一收益随深度递增」（原 L3085 附近）。用户指出：这个结构「是不是最好」似乎没有经过数学推导。本节审计——**在什么条件下「共享主干产 $Y$ + 私有接口产 $S_m$」是最优的？「越往深共享越好」是否成立？** 只做推导 + Lean 验证，不实现代码；否定 / 有条件结论按 AGENTS.md 规则 3 不落地代码变更。

### 2.12.1 设定：共享因子 $Y$ 与私有残差 $S_m$

沿用 §2.1 的 $Y$（跨模态共享语义因子，L365）。把世界状态 $W$ 对各模态观测的贡献显式拆成两部分：

- $Y$：跨模态共享因子（模态无关，预测目标里的「世界」部分）；
- $S_m$：模态 $m$ 的私有残差（模态 $m$ 特有、不被其它模态观测到的部分）。

假设 $Y \perp S_m$ 且 $S_m \perp S_{m'}\ (m\ne m')$。各模态观测的渲染为 $x_m = h_m(Y, S_m)$（$h_m$ 是模态前端的物理翻译）。预测目标 $T$（JEPA 目标潜码 / 下一世界状态）一般同时依赖 $Y$ 与相关模态的 $S_m$：跨模态目标（图像↔文本硬对齐、世界状态）主要依赖 $Y$，同模态 JEPA 目标（预测该模态的未来片段）还依赖 $S_m$。

### 2.12.2 预测信息分解

对任意目标 $T$，当 $Y \perp S_m$，互信息分解为

$$I(T; x_m) \;=\; I(T; Y) \;+\; I(T; S_m \mid Y).$$

第一项 $I(T;Y)$ 是**可跨模态迁移**的信息（所有模态的 $x_m$ 都含 $Y$），由共享主干提取、一份参数服务所有模态（正迁移、降低样本复杂度）；第二项 $I(T;S_m\mid Y)$ 是**不可迁移**的私有信息（只有模态 $m$ 的 $x_m$ 含 $S_m$），只能由模态 $m$ 的私有接口提取。架构选择的本质：把有限表征容量 / 参数在「提取 $Y$（共享）」与「提取 $S_m$（私有）」之间如何分配。

### 2.12.3 三种制度（regime）

- **R1（目标只依赖 $Y$）：** $T \perp S_m \mid Y$，则 $I(T;S_m\mid Y)=0$。此时任何编码 $S_m$ 的容量都是冗余——最优（IB-极小 / Bayes 误差最小）编码器只需恢复 $Y$，**全共享**（去掉私有接口）达到相同预测误差且参数更少。⇒ 当前的「薄私有接口」在 R1 下**严格次优**（浪费容量）。
- **R2（目标同时依赖 $Y$ 与 $S_m$）：** 两项都为正。最优编码器必须同时恢复 $Y$ 与 $S_m$；关键是把二者放进**独立通道**（共享产 $Y$、私有产 $S_m$），而非混进同一条表征（见 2.12.4 反例）。⇒ 在 §2.12.4 的**理想线性-高斯、私有 $S$ 可无损恢复、等权联合 MSE** 模型下，分解的联合误差严格小于全共享与全混合（命题 D，Lean 已证）。这不是对任意编码器、损失权重或可辨识性条件的一般“严格最优”定理。
- **R3（无共享因子 / $Y$ 不可辨识）：** 若数据实际不存在可恢复的公共 $Y$（A1 经验前提不成立，L361），共享主干学到的是各模态私有残差的混合，跨模态对齐退化为负迁移；**全私有**最优。⇒ A1 不是无害假设，是整个共享架构的可行性前提。

### 2.12.4 核心命题 D：分解严格支配两个极端（Lean 已证）

用线性-高斯最小模型给出构造性支配证明。设 $Y,S$ 零均值独立，$\sigma_Y^2>0,\ \sigma_S^2>0$，模态观测 $x=Y+S$。两个目标：

- 跨模态目标 $T_\times = Y$（预测另一模态 / 世界共享状态，只用 $Y$）；
- 同模态目标 $T_= = Y+S$（JEPA 同模态预测目标，用 $Y+S$）。

比较三种架构对联合目标 $\mathrm{MSE}_\times + \mathrm{MSE}_=$ 的 LMMSE 残差：

| 架构 | 表征 | $\mathrm{MSE}_\times$（预测 $Y$） | $\mathrm{MSE}_=$（预测 $Y+S$） | 联合 |
|---|---|---|---|---|
| 全共享（只产 $Y$，丢 $S$） | $\hat Y$ | $0$ | $\sigma_S^2>0$ | $\sigma_S^2$ |
| 全混合（共享产 $Y+S$） | $Y+S$ | $\dfrac{\sigma_Y^2\sigma_S^2}{\sigma_Y^2+\sigma_S^2}>0$ | $0$ | 同上正数 |
| **分解**（共享产 $Y$、私有产 $S$） | $(\hat Y,\hat S)$ | $0$ | $0$ | $\mathbf{0}$ |

⇒ 在上述理想化误差赋值下，分解架构的联合误差 $0$ 严格小于全共享的 $v_S>0$ 与全混合的 $r_{\mathrm{mix}}>0$（命题 D，`SharedPrivateSplit.split_joint_mse_strictly_dominates_both_extremes` / `split_dominates_both_extremes`，Lean 已证无 sorry）。这里的“联合 MSE”定义为两个误差项等权相加，全共享/分解的同模态 $v_S$/$0$ 是“丢弃 $S$/私有通道精确恢复 $S$”的模型原语，并未由一般高斯后验估计器重新推导；LMMSE 公式只解释全混合的跨模态残差：从表征 $r=\alpha Y+\beta S$ 预测 $Y$ 的残差为

$$\mathrm{Var}\!\big(Y-\hat Y\big) \;=\; \frac{\sigma_Y^2\,\sigma_S^2\,\beta^2}{\alpha^2\sigma_Y^2+\beta^2\sigma_S^2},$$

仅当 $\beta=0$（$S$ 不混入共享通道）时为 $0$，否则严格为正——私有残差一旦混进共享表征，就成为跨模态预测 $Y$ 的噪声。

**推论（否定「统一收益随深度递增」）：** 命题 D 同时给出「深度共享单调更优」的反例——把私有残差 $S$ 推进共享通道（= 共享更深、私有更薄），$\mathrm{MSE}_\times$ 从 $0$ 升到正数（$S$ 污染 $Y$ 的跨模态使用）。**存在 witness 使「更深共享」严格更差**（`SharedPrivateSplit.deeper_sharing_can_hurt`，取 $\sigma_Y^2=\sigma_S^2=1$ 时混合残差 $=1/2>0$）。故 §3.2 的「统一收益随深度递增」不是普遍成立，应改为：**存在最优分解深度，把 $Y$ 留在共享、$S_m$ 留在私有；越过该点继续共享会损害跨模态迁移。**

### 2.12.5 与当前实现的对照 + 可行性结论

- 当前实现的 $Z$ 是共享主干对各模态 $x_m$ 的输出，**实际上混合了 $Y$ 与 $S_m$**（$z_{\text{img}}$ 含该图像的私有内容 $S_{\text{img}}$，不只是 $Y$）；跨模态硬对齐把 $z_{\text{img}}/z_{\text{txt}}$ 拉向共同 $Y$，但未在结构上把 $S_m$ 隔离出共享通道。按命题 D，若能干净辨识 $Y$，把 $Z$ 显式拆成（$Y$ 共享、$S_m$ 私有）两条通道**可严格降低跨模态预测误差**——这是一个候选改进。
- **但**该改进严格依赖 A1（$Y$ 可辨识）。A1 至今是经验前提（L361），未被跨模态检索 / InfoNCE 检验证实；若 $Y$ 不可干净辨识，硬拆通道会失败甚至更差。按 AGENTS.md 规则 3，**在 A1 被实证检验之前不落地该结构改动**；本节只确立「若 A1 成立且满足理想精确恢复/等权 MSE 模型，则分解严格优于这两个极端」的数学凭据，候选改进留待 A1 检验通过后的独立门禁周期（届时须另起推导 + Lean + 三档伸缩 / 小 batch 评估）。
- 当前「薄接口 + 厚共享主干」的**定性选择是有依据的**：本仓库目标同时含跨模态 $Y$ 与同模态 $S_m$（落在 R2），命题 D 只在上述理想模型与等权联合误差下证分解严格优于两个极端，并非一般最优性定理。但 §3.2 把它表述为无条件「正确形态」+「随深度递增收益」是**过强断言**，已由命题 D 修正为有条件最优。
- 与既有契约无冲突：不改 §2.6（$Z$ 连续）、不改损失 / M5 反塌缩、不引入语义量化瓶颈；候选改进仅是编码器表征通道的组织优化，三档同构、GPU 友善（只是拆分 readout / 投影，无新算子）。

### 2.12.6 Lean 门禁表

| 命题 | 内容 | Lean 定理 | 状态 |
|---|---|---|---|
| **D**（§2.12.4） | 在私有通道可无损恢复 $S$、等权联合 MSE 与 LMMSE 残差原语的理想模型下，分解联合误差为 0，严格小于全共享的 $v_S>0$ 和全混合的 $r_{\mathrm{mix}}>0$ | `SharedPrivateSplit.split_joint_mse_strictly_dominates_both_extremes` / `split_dominates_both_extremes` | ✅ 已证（理想模型；非一般最优编码器或任意权重下的最优性） |
| **¬深度单调**（§2.12.4） | $\exists$ witness 使更深共享（$S$ 混入共享通道）的跨模态误差严格更大 | `SharedPrivateSplit.deeper_sharing_can_hurt` | ✅ 已证 |
| **R1 冗余**（§2.12.3） | 跨模态目标 $\perp S\mid Y$ 时，私有残差混入共享表征只会增大预测残差（$\beta\ne0\Rightarrow$ 残差 $>0$） | `SharedPrivateSplit.private_residual_increases_cross_modal_mse` | ✅ 已证 |

Lean 形式化文件：[`Encoder/SharedPrivateSplit.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Encoder/SharedPrivateSplit.lean)（namespace `SharedPrivateSplit`），无 sorry / 无新增公理，纯 ℝ 代数，`lake build LeanMath.Encoder.SharedPrivateSplit` 构建通过。

## 2.13 主干家族与深度的条件最优性审计：transformer / mamba / hybrid + 层数 depth（推导 + Lean 验证）

**动机。** 当前主干由配置切换：[config.py](file:///home/simon-ma/JEPA/model/config.py) `backbone ∈ {transformer, mamba, hybrid}`（默认 `hybrid`），`hybrid` 下前 `attn_layers` 层为注意力、其余为对角 SSM 扫描（基类默认 2，供 tiny/small/base 冒烟档保留 SSM 路径覆盖；生产 preset 0.3b/1b/3b/7b 覆盖为 18，默认 1b 即 18 attn + 6 ssm）（[encoder.py](file:///home/simon-ma/JEPA/model/encoder.py) `build_backbone` / `HybridEncoder`）；深度 `depth` 从 tiny=2 递增到 3b/7b=32（[PRESETS](file:///home/simon-ma/JEPA/model/config.py#L235-L250)）。[§2.2.5](file:///home/simon-ma/JEPA/math.md#L526-L539) 只给了启发式选型判据（"显存随 $L$ 二次增长就换"），明确写"实际取舍须实测"；`depth` 在 [§2.2.7](file:///home/simon-ma/JEPA/math.md#L573) 只讨论了宽度比 $d:d_{\text{hidden}}=1:4$，**没讨论深度该取多少**。仓库唯一与深度相关的已证命题是 [§2.10.5](file:///home/simon-ma/JEPA/math.md#L2774-L2790) 的 `looped_eq_feedforward_tied`（同深度回环 ⊂ 前馈），但它不回答"选哪个家族"或"多少层最优"。本节审计：在什么条件下哪个家族 / 哪个深度是最优的。只做推导 + Lean 验证，不实现代码；否定 / 条件结论按 AGENTS.md 规则 3 不落地配置变更。

### 2.13.1 三类算子的数学刻画

锚定 [encoder.py](file:///home/simon-ma/JEPA/model/encoder.py) 实现：

- **Transformer（注意力）**：输出 $o_t = \sum_s A(x)_{t,s} v_s$，混合矩阵 $A(x)=\mathrm{softmax}(QK^\top/\sqrt d)$ **依赖输入内容**、非因果、全局（单层 reach 即整个序列 $L$）。前向主导项 $O(L^2 d_h)$（$QK^\top$ 与 $PV$）。
- **Mamba / 对角 SSM 扫描**：本仓库实现为因果对角扫描 $z_{t+1}=a_t\odot z_t+b_t$（`SSMBlock`，$a\in(\delta,1-\gamma)$ 谱夹层，[§3.7.3](file:///home/simon-ma/JEPA/math.md)），并行前缀扫描 `associative_scan`。其线性混合核是**输入弱依赖**的因果 Toeplitz 型，**单层即达全部因果位置**（扫描全局），主导项 $O(L d_h^2)$（状态维 $\sim d_h$）。
- **Hybrid**：前 $k$ 层内容依赖全局注意力 + 后 $T-k$ 层因果扫描。默认 $k=2$。

注意本仓库的 SSM **不是**局部卷积：单层扫描就覆盖整个因果序列，故"深度展宽 reach"对它不构成瓶颈（见 2.13.4 的诚实区分）。

### 2.13.2 命题 C：复杂度交叉（Lean 已证）

取 leading-order 主导项（常数因子属硬件 / 实现，标注为设计断言）：

$$C_{\text{attn}}(L,d)=L^2 d,\qquad C_{\text{ssm}}(L,d)=L d^2.$$

交叉长度 $L^\star$ 满足 $C_{\text{attn}}=C_{\text{ssm}}$，对 $L,d>0$：

$$L^2 d = L d^2 \iff L = d.$$

⇒ $L < d \Rightarrow$ attention 更省；$L > d \Rightarrow$ SSM 更省；$L=d$ 持平。代入仓库预设（$L=n_{\text{patches}}$，$d=d_{\text{hidden}}$）：

| preset | $L$ | $d_{\text{hidden}}$ | $L \lessgtr d$ | 主导项更省者 |
|---|---|---|---|---|
| tiny | 16 | 64 | $<$ | attention |
| small | 16 | 128 | $<$ | attention |
| 0.3b | 1024 | 1024 | $=$ | 持平 |
| 1b | 1024 | 2048 | $<$ | attention |
| 3b | 4096 | 3072 | $>$ | ssm |
| 7b | 4096 | 4096 | $=$ | 持平 |

**结论**：纯算力上不存在"长序列一律选 SSM"——1b 因宽度大仍是 attention 更省，3b 才轮到 SSM。当前默认 `hybrid` 在各档的算力上是两族的折中，**不被复杂度命题排除也不被其强制**（`BackboneArch.crossover_attn_eq_ssm_iff` / `crossover_presets`，Lean 已证纯代数部分）。

### 2.13.3 命题 N：无免费午餐——没有家族无条件最优（Lean 已证）

选型不能只看成本，还要看表达力是否匹配目标。两个 witness 证明两族各有不可替代的 regime：

- **N1（attention 不可省）：内容依赖路由。** 设目标映射 $R(x)$ 在输入满足某内容条件时把 $x_1,x_2$ 交换、否则保持。一个**固定线性**混合图（SSM 的线性扫描核，参数不随输入变）对任意输入是同一个线性变换 $f(x)=Kx$，故 $f(x+y)=f(x)+f(y)$。取三点检验：$R(e_1)=e_1$、$R(e_2)=e_2$（条件不触发），但 $R(e_1+e_2)=(e_2,e_1)$（条件触发，交换）。线性性强制 $f(e_1+e_2)=f(e_1)+f(e_2)=e_1+e_2\ne(e_2,e_1)$，矛盾。⇒ **固定线性混合无法实现内容依赖路由，attention（内容依赖 softmax）对这类目标是必要的**（`BackboneArch.no_linear_map_matches_content_swap`）。
- **N2（SSM 不可省）：线性扫描目标上的成本。** 若目标本身是固定因果线性卷积 / 累积扫描，SSM 用 $O(L d^2)$ 精确实现；attention 需 $O(L^2 d)$ 且内容依赖机制是多余的。由命题 C，$L>d$ 时 SSM 严格更省。⇒ 这类目标 SSM 更优。

**合取（命题 N）**：$\exists$ 目标族 attention 必需、$\exists$ 目标族 SSM 更优 ⇒ **不存在无条件最优的家族**，选型必须条件依赖于目标的内容依赖结构与序列/宽度比。把 `hybrid` 或 `transformer` 当成默认真理没有数学依据——只是落在"目标同时含内容路由 + 长程压缩"的常见 regime 时的合理折中（2.13.5）。

### 2.13.4 命题 B 与深度：局部混合的 reach 展宽下界（Lean 已证）+ 对当前全局主干的诚实区分

**深度能从第一性原理推出什么？** 只有对**局部混合层**（conv 核半径 $r$ / 窗口注意力窗口 $r$，即 [§2.2.5](file:///home/simon-ma/JEPA/math.md#L535) 候选 4）才能给出 reach 驱动的深度下界：

- 定义层的 **reach $r$**：输出在位置 $i$ 只依赖输入在 $|j-i|\le r$ 的位置。
- **复合展宽**（`BackboneArch.reach_comp`）：reach $r$ 的层与 reach $s$ 的层复合，reach $\le r+s$。
- **$T$ 层复合**（`BackboneArch.reach_pow`）：reach $\le T\cdot r$。
- **深度下界**（`BackboneArch.local_depth_lower_bound`）：若目标要求位置 $i$ 受距离 $|i-j|=D$ 处输入的影响，则局部混合网必须满足 $T\cdot r \ge D$，即 $T \ge \lceil D/r\rceil$；否则输出在 $i$ 与该输入无关（零影响），无法拟合任何耦合该对的目标。

这给出**局部变体的深度下界**：序列越长、每层感受野越小，需要越深。

**对当前主干的诚实区分（关键，非 Lean）**：本仓库的 attention 是**全局**的（单层 reach $=L$）、SSM 是**全局因果扫描**（单层 reach $=L$），因此 **reach 不构成它们的深度瓶颈**——单层就够覆盖全序列。对它们而言，深度 $T$ 只提供：
1. **非线性复合表达力**：$T$ 个（线性混合 + 逐位置非线性 MLP）阶段的复合。深度分离定理（Telgarsky 型：深层能表达浅层宽网多项式内表达不了的函数）是**渐近 / 测度论断言，不在本仓库 Lean 形式化范围内**（参见 [lean-math/README.md](file:///home/simon-ma/JEPA/lean-math/README.md) 「问题」）——标注为设计断言。
2. **优化代价**：反传路径长度 $\propto T$，梯度方差随 $T$ 增大；在小 batch（$B=1/2/4$，本仓库硬约束）下，有效梯度信噪比大致 $\propto 1/\sqrt{T\cdot B}$，越深越难稳。这是深度的真实成本，但精确常数依赖优化器与数据，属实测标定。

⇒ **对当前全局主干，"最优 depth"不能从第一性原理推导出来**——只能给出（a）局部变体的 reach 下界（命题 B），（b）全局主干下深度是表达力收益与优化代价之间的**经验 Pareto** 选择。声称存在一个可推导的最优 $T$ 是过强断言，本仓库不予支持；当前 `depth` 取值（2→32）是经验 scaling 配置，**有成本约束依据但无双侧最优性证明**。

### 2.13.5 Hybrid 的条件最优性 + 可行性结论

`hybrid`（前 $k$ 层 attention + 后 $T-k$ 层 SSM）**严格最优**的条件：目标同时包含（i）需要内容依赖混合的部分（命题 N1，attention 必需）与（ii）长程平滑压缩部分（SSM 足够且更省，命题 C/N2）。此时 hybrid 用 $k$ 层 attention 覆盖内容路由、用 $T-k$ 层 SSM 廉价完成长程压缩，成本低于纯 attention（省下 $T-k$ 层的 $O(L^2 d)$）且表达力不弱于纯 SSM（保留了 $k$ 层内容依赖）。$k=2$（默认）是经验值，**不是推导值**——最优 $k$ 取决于内容路由在目标中的占比，需实测。

**最终结论**：
- 当前 `backbone="hybrid"` + 各档 `depth` 的选择**有条件依据**（落在"内容路由 + 长程压缩"的常见 regime，符合命题 N/C 的折中），但**不是无条件最优**：若目标无内容路由（纯线性压缩任务），纯 SSM 更省（N2）；若目标全是局部短程，局部 conv 更省；若目标无长程依赖，纯 attention 够用。
- 按 AGENTS.md 规则 3，本节只确立条件最优性凭据，**不落地配置变更**；要切换 `backbone` 或改 `depth`/`attn_layers`，须先证明目标落在对应 regime（实测：内容路由探针、长程依赖探针、复杂度 profiling），再走独立门禁周期。
- 与既有契约无冲突：不改 §2.6（$Z$ 连续）、不改反塌缩 / M5、不引入量化瓶颈；三档同构（`backbone`/`depth` 纯配置）、GPU 友善（attention 走 SDPA、SSM 走 `associative_scan`，均成熟路径）、小 batch 约束已纳入深度成本讨论。

### 2.13.6 Lean 门禁表

| 命题 | 内容 | Lean 定理 | 状态 |
|---|---|---|---|
| **C**（§2.13.2） | $L^2 d = L d^2 \iff L=d$（复杂度交叉）；代入各 preset 得主导项更省者 | `BackboneArch.crossover_attn_eq_ssm_iff` / `crossover_presets` | ✅ 已证 |
| **N**（§2.13.3） | 固定线性混合无法实现内容依赖交换（线性性矛盾）⇒ attention 对某些目标必需 | `BackboneArch.no_linear_map_matches_content_swap` | ✅ 已证 |
| **B-comp**（§2.13.4） | 局部混合层复合：reach $r$ + reach $s$ → reach $\le r+s$；$T$ 层 → reach $\le T\cdot r$ | `BackboneArch.reach_comp` / `reach_pow` | ✅ 已证 |
| **B-depth**（§2.13.4） | $T\cdot r<D \Rightarrow$ 输出在 $i$ 与距离 $D$ 处输入无关（无法拟合耦合目标）⇒ 局部变体深度下界 $T\ge D/r$ | `BackboneArch.local_depth_lower_bound` | ✅ 已证 |

Lean 形式化文件：[`Encoder/BackboneArchitecture.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Encoder/BackboneArchitecture.lean)（namespace `BackboneArch`），无 sorry / 无新增公理，纯 ℕ/ℤ/ℝ 代数，`lake build LeanMath.Encoder.BackboneArchitecture` 构建通过。**未形式化（设计断言）**：深度的渐近表达力分离（Telgarsky 型）、深度的优化方差常数、复杂度的硬件常数因子——均见 [lean-math/README.md](file:///home/simon-ma/JEPA/lean-math/README.md) 问题栏，不影响上述代数核心结论。

---

## 3. 阶段二 · 对齐与推理：表征空间的统一与计算

### 3.1 从共享性假设到硬对齐

(A1) 共享性至今是纸面假设：$Z = E(W)$ 里，图像、视频、文字都应该是同一世界状态的不同渲染。本节把它变成可检验的实现——不是 CLIP 式软对齐，而是"编译到同一 IR、可互相解释"的硬对齐。

### 3.2 编译器/解释器与交叉掩码（plan P6）

**编译器/解释器框架。** 每个模态有前端编译器（encoder）与后端解释器（decoder），共享同一中间表示 $Z$：

$$I\xrightarrow{E^I} Z \xrightarrow{R_I} \hat I,\qquad
T\xrightarrow{E_\theta} Z \xrightarrow{g} \hat T,\qquad
V\xrightarrow{E^V} Z \xrightarrow{R_V} \hat V,\qquad
A\xrightarrow{E^A} Z \xrightarrow{R_A} \hat A.$$

马赛克 $\phi$、JEPA 掩码、文本量化 $g$ 是同一族"有损编译"在不同通道的实例（§2.7 与本节统一）。

**分层统一编解码器。** 既然各模态的编译器/解释器都在做"有损压缩再还原"，能否统一成一套？答案是**分层统一**：统一的是 $Z$ 及其上的语义层，不是物理信号层。两个硬约束使物理层必须各留：

- **信号拓扑不同**：语音是 1D 高采样波形、图像是 2D 网格、视频是 3D 时空、文字是离散 token，最前端/末端必须模态特化；
- **损失机制不同**（§2.7 通道谱系）：连续通道（图像/视频 VAE）靠分辨率可逼近无损，离散通道（文字 $g$、语音 RVQ）靠基数撞地板 $D^\star$——这是 A2/A3 不对称（$H(T\mid Z)=0$ 而 $H(Z\mid I)\to0$）的固有后果，统一 encoder 抹不平，前端 codec 的目标函数也无法共用。

因此"一套"的正确形态是**薄接口 + 厚共享主干**：物理信号层与 token/patch 序列层模态特化（薄），$Z$ 与语义层（$P_\phi,v_\psi,\Psi,K$）全模态共享（厚）。共享度随深度提高的趋势存在**最优分解深度，而非单调**：把私有残差 $S_m$ 推进共享通道（共享过深）会损害跨模态迁移，推导与反例见 §2.12 命题 D——越靠近 $Z$ 共享度越高（图像/视频 decoder 的卷积上采样可共享，各模态 encoder 的 transformer 后段可共享），最前端/末端只是薄薄的"物理翻译层"。

一句话：**统一发生在 $Z$ 这一层，不是信号这一层**。每个模态保留薄物理编译器/解释器，$Z$ 之上的预测/生成/指令/闭环用同一套参数。这也是多模态大模型（各模态 tokenizer + 投影对齐到共享 LLM）的泛化，区别在于本框架主张硬对齐而非软对齐。

**硬对齐 vs 软对齐。** 软对齐（CLIP/InfoNCE）只要求 $E^I(I)$ 与 $E^T(T)$ 余弦相近，允许落在不同子空间；硬对齐要求二者**共用同一坐标系**：

$$\hat T = g(E^I(I)) \approx T,\qquad \hat I = R_I\big(p_\phi(Z\mid T)\big) \approx I. \tag{17}$$

两条路径穿过同一 $Z$。对齐是"共享瓶颈 + 双向重建"的**副产品**，不是单独的对比损失。

**跨模态交叉掩码（防模态坍缩）。** 各模态各掩一部分，用"本模态剩余 + 其他模态"联合预测被掩部分：

$$\hat z_I,\ \hat z_T = P_\phi\big(E^I(M_I(I)),\ E^T(M_T(T))\big),\qquad
\mathcal L_{\text{pred}} = \mathcal L(\hat z_I, E^I(I)) + \mathcal L(\hat z_T, E^T(T)). \tag{18}$$

> **命题 6（交叉掩码防坍缩）**：若某模态坍缩到常数，它负责补的跨模态缺失就重建失败（其他模态无法替代，见 §3.3 互补性），梯度把它拽回非平凡。与 JEPA stop-gradient 互补：前者防**模态坍缩**，后者防**单模态表征坍缩**（§2.2.3）。
> *(Lean 状态：⚠️ 设计断言（训练动力学），非可形式化定理，同命题 7/8/9，见 §1.0 对照表与 README 问题 7。)*

**数据形态。** 图文对 → 状态空间 $Z$ 对齐（描述角色）；图-指令-图三元组 → 算子空间 $\Omega$ 对齐（指令角色）。纯文本语料无世界状态观测，无法提供对齐。

**课程投喂与锚定对齐。** 对齐本质是让各模态编码器在共享坐标系 $Z$ 上收敛到一致，投喂顺序决定"这个坐标系由谁先锚定、其余如何对齐"。这是一个分布式共识问题：$K$ 方无领导协商（混合随机同时训）一致化慢，先让一个锚模态选出 $Z$、其余 $K-1$ 方各自向固定锚对齐，则退化为 $K-1$ 个目标明确、彼此独立的收敛，更快。三个机制：

- **锚点效应**：先有成熟锚（数据最丰富、结构最清晰的模态，通常图文）再对齐，比同时从零抢坐标系快；
- **梯度干扰**：多模态同时训时各模态在共享 $Z$ 上的梯度互相冲突，顺序投喂降低同时干扰；
- **课程难度**：对齐难度随模态而变（命题 4 不对称）——连续通道（图像，近无损）易、离散通道（文字/语音 RVQ，有地板）中、稀疏高噪通道（触觉）难，先易后难符合课程学习。

但**锚定 ≠ 冻结**：过早硬冻结会让 $Z$ 过拟合到锚模态、后续模态挤不进去。最优是**锚定 + 软化**——$Z$ 不冻结，而是低学习率 / EMA 式缓慢漂移，既保留旧对齐又缓慢扩展容纳新模态（冻结是 EMA 在 $\mu=1$ 的硬极限，见 §2.2.3）。实践：锚模态选图文（或复用预训练视觉/语言模型）；课程顺序连续 → 离散 → 稀疏；用损失加权 + 学习率调度实现软锚定（锚模态低 lr、新模态高 lr）；避免极端分阶段（灾难性遗忘）与纯随机混合（无锚收敛慢）。

### 3.3 互补压缩与多模态 codec（plan P7）

> **【实现状态 · 未实装 / 基础已移除】** 互补压缩与多模态 codec（plan P7）为规划级方案，未实装；其依赖的 token 层 $\rho$ 压缩（§2.6）已从代码移除。本节推导保留为归档。

视频 $V$、图片 $I$、文字 $T$ 都是同一世界状态 $W$ 的观测，各自有损，但**互补**：

$$I(V;I,T) > \max\big(I(V;I),\, I(V;T)\big). \tag{19}$$

图片补文字丢的空间，文字补图片丢的时间语义。落到失真上：

$$D(V\mid I,T) < \min\big(D(V\mid I),\, D(V\mid T)\big). \tag{20}$$

**两阶段训练。** 阶段① 模态内学 codec（视频 VAE / MAGVIT，语音 EnCodec / SoundStream 的 RVQ）；阶段② 对齐到 $Z$（复用 §3.2 的交叉掩码 + 双向重建）。关键：语音 RVQ 产出**离散码**，与文字 $g$ 完全同构，同有失真地板 $D^\star$（A2）；视频/图像 VAE 是连续潜空间，与文字不对称（命题 4）。

**对应 §2.7 的通道谱系**：

| 通道 | 类型 | 损失机制 | 失真地板 |
|---|---|---|---|
| 图像/视频（连续 VAE） | 连续→连续 | 分辨率 | 无（可逼近 0） |
| 马赛克 $\phi$ | 连续→连续降采样 | 分辨率 | 无 |
| 语音 RVQ / 文字 $g$ | 连续→离散码本 | 基数 | $D^\star>0$ |

### 3.4 多模态硬对齐的训练策略（PAC）

本节把 §3.2 的硬对齐落地为可执行的训练方法，覆盖四个问题：增量通道、软对齐对照、课程投喂、蒸馏预热。

**增量通道对齐与 stop-gradient。** 新增一个通道（如触觉 $E^A,R_A$）时，第一阶段应**冻结已有 $Z$**、只训新通道。这与 JEPA 的 stop-gradient（§2.2.3）同根：都是"静止锚点 + 自适应追逐方"的非对称结构，但两处不同：

- **目的不同**：JEPA 的 stop-gradient 防**表征塌缩**（同期训练退化成常数）；增量通道冻结 $Z$ 防**灾难性遗忘**（跨期破坏旧对齐）；
- **锚点硬度不同**：冻结 $Z$ 是 EMA 在 $\mu=1$ 的硬极限；JEPA 用 $\mu=0.99$ 因其目标编码器训练早期未收敛，而已收敛的 $Z$ 可放心硬冻结。

最优是两阶段：先硬冻结对齐（保旧），若新模态信息"挤不进" $Z$，再放开用 EMA 式软化微调（纳新）。

**对齐头的 DINOv3 Gram-anchoring 与冻结锚点。** 软对齐头默认 `dinov3`（DINO centering + 锐化，`DINOHead`，centering 居中平移等变、把常数塌缩方向映到 0，Lean: `centered_constant_is_zero`），并加 Gram-anchoring 正则：锚定 dense 特征 $Z\in\mathbb R^{L\times d}$ 的 pairwise Gram 矩阵到**冻结锚点 f₀** 的 Gram（$\mathcal{L}_{\text{Gram}}=\|X_S X_S^\top-X_G X_G^\top\|_F^2$，$X$ 为 L2 归一化 dense 特征，$X_G$ 来自 f₀）。f₀ 与 §2.2.4(d) 的 cls_readout 锚点共用同一份冻结副本——既是本段「冻结 Z = EMA 在 μ=1 的硬极限」的落地，也是 DINOv3 的「Gram teacher」。塌缩时学生 Gram 退化为全 1（秩 1），与非塌缩 f₀ 的 Gram 差异 >0，故推开塌缩（Lean: `collapsed_gram_is_ones` / `gram_anchor_excludes_collapse`）。工程实现上，$Z$ 的 token 数 $N$ 在大规模档（3B/7B，$N=4096$）使 Gram 为 $O(N^2)$（$[B,N,N]$ bf16 单矩阵 $\approx B\times32$MB，A800 80GB 下易 OOM），故 `gram_anchor_loss` 加 `gram_max_tokens` 对 $N$ 维无放回随机采样 $K$ 个 token，student/teacher 共用同一组索引算 $[B,K,K]$ Gram——这是完整 Gram 的随机子采样近似，**不改变上式 $\mathcal L_{\text{Gram}}$ 的数学形式**，仅降低计算/显存复杂度到 $O(K^2)$；$N\le K$（tiny/small 档 $N=16$）时走完整 Gram。按 A800 80GB 等比例（Gram 项占 1% ≈ 819MB，峰值 4 个 bf16 矩阵 = $4B N^2\cdot 2$ 字节）：`gram_max_tokens` 默认 4096 覆盖最大 $N$，batch≤8 时完整 Gram ≤1GB 无需采样，仅 batch≥16 才按 $K=\lfloor\sqrt{819\text{MB}/(8B)}\rfloor$ 下调（B=16→2590、B=32→1831）。

**软对齐对照：模态间投影的五个高效机制。** 若改为模态间投影（软对齐，各模态自留潜空间），高效学习投影的五个机制：

1. **枢纽投影**：$K$ 个到共享低维枢纽的投影，替代 $O(K^2)$ 两两投影；
2. **低秩投影**：$W=AB^\top$（$r\ll\min(d_I,d_T)$），参数 $O(r(d_I+d_T))$；
3. **对比学习（InfoNCE）**：学度量而非显式映射，batch 内负样本零生成成本；
4. **交叉注意力**：对齐发生在注意力里，处理变长/局部/维度不匹配（Flamingo/LLaVA 主流）；
5. **分方向**：高→低是有损压缩（DIB，§2.5），低→高是生成（条件 Flow，§4.3(c)），不能一个对称映射两头用。

软对齐更灵活省参，但**多跳跨模态误差累积**（$I\to T\to V$ 链式有损投影）；硬对齐穿过同一 $Z$、组合精确。故本框架选硬对齐，软对齐作对照。

**课程投喂与锚定对齐（PAC）。** §3.2 已给概念基础（锚定 ≠ 冻结、三机制），这里给出完整可执行方案——**渐进锚定课程（Progressive Anchor Curriculum, PAC）**。锚模态选图文（数据最丰富、结构最清晰），$K$ 个模态、总步 $T$：

| 阶段 | 步数 | 锚概率 | $Z$ 策略 | 目标 |
|---|---|---|---|---|
| S0 锚预训练 | 0–20% | 100% | 正常 lr | 建 $Z$ 雏形 |
| S1 锚定对齐 | 20–50% | 70%→40% | 正常 lr | 新模态挤进 |
| S2 均衡软化 | 50–90% | 40%→$1/K$ | $Z$ lr ×0.1 | 均衡防漂移 |
| S3 收尾 | 90–100% | $1/K$ | 微调 | 收敛 |

**私有 M 的「先写后压」warmup。** ρ 判据 $\rho=\|v-Mk\|^2$ 依赖特征空间（$v,k$ 是前端输出），前端/主干未学好时 ρ 判据无意义、$M$ 会乱丢 token 阻碍训练。故各模态接入时先关 `rho_compress`（只训前端 + 主干，让特征空间成型），再开（让 $M$ 在有意义特征上学会判冗余）——「先让主干学会写（编码）、再让 $M$ 学会压（判冗余）」。当前 `rho_compress` 默认 `False` 即为此 warmup 开关。

**采样调度**（锚模态对概率 sigmoid 缓降、新模态均分剩余）：

$$p_{\text{anchor}}(t)=p_\infty+(p_0-p_\infty)\,\sigma\!\Big(\!-\tfrac{t-t_0}{\tau}\Big),\qquad
p_m(t)=\tfrac{1-p_{\text{anchor}}(t)}{K-1}. \tag{21}$$

**交叉掩码递进**：$\rho_{\text{mask}}(t)=\min(0.8,\ 0.2+0.6\cdot t/T)$。

**难负例挖掘**：batch 内按 $\text{sim}(z_I,z_T)$ 取语义近但非配对的硬负例进 InfoNCE 分母。

**分层 lr（软锚定）**：锚编码器低 lr、新编码器高 lr（约 $3\times$）、$Z$ 层 cosine decay 且 S2 起 ×0.1。

**锚预训练的蒸馏预热。** S0 可用成熟多模态模型（CLIP/SigLIP）加速，但**蒸馏只解决语义先验、替代不了可还原 $Z$**（CLIP 是软对齐、不可互相还原）：

1. **权重初始化**（最省）：CLIP 视觉/文本 encoder 初始化 $E^I,E^T$（加投影适配层）；
2. **关系蒸馏**（推荐）：匹配相似度矩阵而非锁死表示值，$$\mathcal L_{\text{distill}}=\mathrm{KL}\Big(\text{softmax}(\text{sim}_s/\tau)\,\big\|\,\text{softmax}(\text{sim}_t/\tau)\Big), \tag{22}$$ 维度/结构不必一致，只继承"谁跟谁配"；
3. **软标签混合**：$\mathcal L=\mathcal L_{\text{recon}}+\beta\,\mathcal L_{\text{distill}}$，$\beta$ 随训练衰减。

主损失始终是双向重建（§3.2 式 17）——蒸馏只做预热，双向重建压实成可还原 $Z$。

#### 3.4.1 与当前实现的偏离（文档审计）

上述 PAC 方案写于「各模态独立编码器 + 独立 $Z$ 生产者」的假设下；模型结构经历共享主干 `share_trunk`、$\Psi_h$ 收缩算子融合进 $Z$、Flow 速度场、私有 $\rho$ 压缩等多次修改后，实现已与本节描述显著偏离。逐条记录（带代码引用）：

1. **`pac_anchor_prob` 仅写日志、不门控批次。** [`training/train.py`](file:///home/simon-ma/JEPA/training/train.py) 计算 $p_{\text{anchor}}(t)$ 后只用于 `writer.add_scalar("pac/p_anchor", ...)` 与打印字符串；训练循环每步恒以 `img, txt = batch_fn()` 取两模态同时前向，锚概率从未决定当步训练哪个模态——S0/S1 的「锚先建 $Z$」在实现中是名义的。
2. **全部损失从第 1 步同时激活，无阶段门控。** [`training/losses.py:forward_losses`](file:///home/simon-ma/JEPA/training/losses.py) 把 JEPA、4 项重建、软对齐、方差、码率、交叉掩码、$\Psi$ 算子 5 项（readout/var/stop/consist/gen）、Flow×2 共 13 项加权求和，无按阶段启用；$\Psi$ 改端（`psi_consist`/`psi_gen`）从第 1 步就对着尚未收敛的目标编码器输出 $Z_{\text{tgt}}$ 回归。
3. **Flow 在主预训与独立阶段双重训练。** `flow_enabled` 时主预训 `forward_losses` 计算并累加 `flow`/`flow_cond` 损失（此时目标编码器 EMA 每步更新、仍在漂移），而 [`train.py:train_flow_stage`](file:///home/simon-ma/JEPA/training/train.py) 又在冻结 $E$ 后单独训 $v_\psi$——同一回归目标被训练两次，且主预训段目标非平稳（适定性问题，见下）。
4. **【已移除】** ~~`rho_compress` 是静态开关，「先写后压」非调度跃迁。~~ 压缩子系统已整体删除（见 §2.6），`rho_compress` 配置不复存在，此条不再适用。
5. **共享主干与 PAC 非对称假设冲突。** 中型档默认 `share_trunk=True`（`model/config.py` PRESETS），图文共享同一条产生 $Z$ 的主干；PAC「冻结已有 $Z$ / 锚编码器低 lr 新编码器高 lr」假设锚与新模态各有独立 $Z$ 生产者，共享主干下 $Z$ 的生产者是同一个，只有薄前端接口私有——「冻结 $Z$」在共享主干下退化为「已有薄接口低 lr、新薄接口高 lr」。
6. **检索/评测嵌入头与训练头曾不一致（已修复）。** 检索评测原用 `model.proj`（仅 InfoNCE 路径训练），默认 `byol` 下该头不被训练 → 检索恒随机；现已统一为 `model.embed`（[jepa.py](file:///home/simon-ma/JEPA/model/jepa.py)），byol/dino 用对齐投影器输出 $g_\theta(\texttt{CLS})$，与训练侧反塌缩正则（§2.2.4(c)）共用同一表征，训练与评测口径一致。

#### 3.4.2 平稳性门控的多阶段课程（Stationarity-Gated Curriculum）

> **【实现状态 · 部分已移除；数学结论已收紧】** 现有 Lean 只证明固定系数、目标逐步漂移至少 $\delta>0$ 且最优解精确追踪时的非 Cauchy，不证明“上游 $\varepsilon$-平稳是一般下游适定的必要条件”。$\Psi$ 有单阶段非 Cauchy 推论；Flow 只有目标漂移传递，没有独立的最优解非 Cauchy 定理。实例 3（$\rho$ / S2）已随压缩子系统移除，当前课程为 S1→S3→S4；下文 S2 与 ρ 描述均为历史归档。

上述偏离的共性是：把**依赖「上游表征已平稳」的回归目标**与上游表征的训练同时进行。这在优化适定性上有问题——可由一条初等引理统一刻画，已 Lean 形式化（见 [`lean-math/LeanMath/Reasoning/Curriculum.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Reasoning/Curriculum.lean)，命名空间 `Curriculum`，`lake build` 通过、无 sorry/axiom）：

> **引理 1（最优解追踪目标，`Curriculum.minimizer_tracks_target`）。** 仿射回归 $f_\theta(x)=\theta\cdot x$ 的最小二乘最优解 $\theta^*(y)=y/x$，其变化量满足
> $$\|\theta^*(y_2)-\theta^*(y_1)\|=\frac{\|y_2-y_1\|}{\|x\|}.$$
> 即「目标怎么动，最优解就怎么动」，输入系数 $x$ 起杠杆作用。

> **定理 1（目标漂移 ⟹ 最优解不收敛，`Curriculum.minimizer_not_cauchy_of_target_drifts`）。** 若回归目标序列 $y_t$ 步间漂移恒 $\ge\delta>0$，则最优解序列 $\theta^*(y_t)$ 步间差恒 $\ge\delta/\|x\|>0$，故非 Cauchy、不收敛（`Curriculum.not_cauchy_of_step_ge_eps`）。

核心结论：**对着持续漂移的回归目标训练，参数没有稳定不动点**。据此检查当前架构中各损失的回归目标：

- **$\Psi$ 改端（$L_{\text{consist}}$ / $L_{\text{gen}}$）。** $\Psi_h$ 的仿射骨架 $z\mapsto a\odot z+b$（[`model/operator.py`](file:///home/simon-ma/JEPA/model/operator.py)，对应 §3.7.3），固定 $a$ 与输入 $z$ 时最优偏移 $b^*=z_{\text{tgt}}-a\odot z$。`Curriculum.psi_change_side_tracks_target` 证 $\|b^*_2-b^*_1\|=\|z_{\text{tgt},2}-z_{\text{tgt},1}\|$：改端最优解随目标编码器输出 $z_{\text{tgt}}$ 同步漂移。故在 $z_{\text{tgt}}$ 满足定理的逐步漂移下界时，**确定性最优偏移序列非 Cauchy**（`Curriculum.psi_change_not_cauchy_of_target_drifts`）；一般“非平稳”、随机梯度和实际训练损失不在该定理覆盖范围内。注意 $\Psi$ **读端**（$L_{\text{stop}}$/$L_{\text{readout}}$/$L_{\text{var}}$）锚定 $\Psi(Z_{\text{clean}})\approx Z_{\text{clean}}$，目标是 $Z$ 自身（只需 $Z$ 非退化，由方差正则保证），不受此影响——可从早期低权重启用。
- **Flow 速度场 $v_\psi$。** 回归目标是 $z_1-z_0$（$z_1=E_\xi(x)$ 为目标编码器输出，$z_0$ 为噪声）。`Curriculum.flow_target_tracks_encoder` 只证固定 $z_0$ 时目标差的绝对值等于 $z_1$ 差的绝对值，`flow_target_drifts_of_encoder_drifts` 只传递“逐步漂移下界”；它没有定义或证明 $v_\psi$ 的最优参数序列，故不能直接推出“$E$ 未冻结则 $v_\psi$ 无稳定最优解”。“Flow 在 $E$ 冻结后单独训练、主预训不累加 flow”是课程设计/工程判断，不是上述 Lean 定理的结论。
- ~~**$\rho$ 记忆 $M$。**~~ **【已移除】** 本项仅保留 `Curriculum.rho_memory_tracks_feature` 的历史代数追踪结论；原先名为 `rho_memory_convergence_requires_stationary_input` 的 theorem 已核实为 `True` 占位并删除，不能作为收敛证据。对应压缩子系统已删除，「先写后压」不再适用于当前代码。

> **定理 5（相邻阶段的条件性不适定，`Curriculum.stage_chain_well_posedness`）。** 对一对阶段 $S_j\to S_k$，若上游输出逐步漂移至少 $\delta>0$，且下游标量最优解每步等距追踪该输出，则下游最优解非 Cauchy。`psi_change_noncauchy_under_target_drift`（旧名 `four_stage_chain_nonstationary_breaks_downstream`）只是 $\Psi$ 改端的单阶段实例。**完整 S1→S2→S3→S4 链、Flow/ρ 的全部下游推论，以及“任一上游非平稳⟹所有下游均不适定”均未形式化**；$\varepsilon$-平稳的充分性、随机梯度收敛和一般向量情形也未证明。

据此给出修正后的四阶段课程（阶段比例为超参，可在 `model/config.py` 调）：

| 阶段 | 步数比例 | 启用损失（相对主损失） | 模态采样 | $\rho$ 状态 | Flow 状态 | EMA / 冻结策略 | 依据 |
|---|---|---|---|---|---|---|---|
| **S1 写 / 建 $Z$** | 0–45% | JEPA + 自重建×2 + 交叉重建×2（硬对齐）+ 软对齐 + 方差 + $\Psi$ 读端（$L_{\text{stop}}$/$L_{\text{readout}}$/$L_{\text{var}}$，×0.3 低权重） | 锚薄接口先接入，$p_{\text{anchor}}$ 1→0.5 缓降（**实际门控**） | 关 | 主预训关 | EMA $\mu=0.99$ 正常更新，目标编码器随在线收敛 | 定理 1：此时仅需 $Z$ 非退化（方差正则），不需 $Z_{\text{tgt}}$ 平稳 |
| ~~**S2 压 / $\rho$**~~ | 45–75% | ~~S1 全部 + 码率（开启 $\rho$）~~ | $p_{\text{anchor}}\to 1/K$ 均衡 | ~~**开**~~（**已移除**：压缩子系统删除，见 §2.6） | 主预训关 | EMA 继续 | ~~`Curriculum.rho_memory_tracks_feature`：$v$ 平稳后 $M$ 才有意义~~（实例 3 已移除） |
| **S3 推理 / $\Psi$ 改端** | 55–100% | S1 及仍启用项 + $\Psi$ 改端（$L_{\text{consist}}$/$L_{\text{gen}}$，×1.0）；历史 S2 的 ρ 项已移除 | 均衡 | 已移除 | 主预训关 | EMA 趋近冻结（$\mu\to 0.999$），$Z_{\text{tgt}}$ 近 $\varepsilon$-平稳 | `Curriculum.psi_change_not_cauchy_of_target_drifts` 只证持续漂移时非 Cauchy，不证明平稳的充分性 |
| **S4 生成 / Flow** | 主训练结束后（独立 `train_flow_stage`） | 仅 flow + flow_cond | 均衡 | 已移除 | **开** | **冻结 $E_\xi$ 与 $E_\theta$**，只训 $v_\psi$ | `Curriculum.flow_target_drifts_of_encoder_drifts` 只证目标漂移传递，不单独证明 $v_\psi$ 最优解非 Cauchy 或冻结充分 |

**门控判据（可计算代理）。** 「$Z_{\text{tgt}}$ $\varepsilon$-平稳」用目标编码器输出的 EMA 漂移量代理：$\text{drift}_t=\|\text{EMA}(Z_{\text{tgt}},t)-\text{EMA}(Z_{\text{tgt}},t-w)\|$（滑窗 $w$，如 100 步），或在线/目标 $Z$ 的余弦 $\cos(Z_{\text{online}},Z_{\text{target}})$ 接近 1；当 $\text{drift}_t<\varepsilon$（如 $10^{-3}$）判定进入下一阶段。**〔设计断言〕** 精确阈值、滑窗长度、是否用余弦替代漂移量，均为工程超参，未形式化；定理 1 与相邻阶段定理只在“逐步漂移至少 $\delta$ + 精确追踪”等强条件下保证非 Cauchy；它们不给出一般非平稳的必要性，也不给出平稳的充分性或阈值。

**指标动态门控（落地实现）。** 上述 $\text{drift}_t$ 判据此前仅作为设计断言未实现；本节把它落成可运行的调度规则，并形式化其安全性质（见 [`lean-math/LeanMath/Reasoning/CurriculumDynamicGating.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Reasoning/CurriculumDynamicGating.lean)，命名空间 `CurriculumDynamicGating`，`lake build` 通过、无 sorry/axiom）。令 $t=\text{step}/\text{total\_steps}$，门控规则为

$$\text{advance\_S3}(t)\iff \bigl(\text{drift}_t<\varepsilon\bigr)\;\vee\;\bigl(t\ge t_{\max}\bigr),\qquad \text{before\_S3}(t)=\neg\,\text{advance\_S3}(t),$$

其中 $\text{drift}_t=\|\text{EMA}(Z_{\text{tgt}},t)-\text{EMA}(Z_{\text{tgt}},t-w)\|$ 是目标编码器输出质心在滑窗 $w$ 内的漂移（定理 1「目标漂移」的可计算有限差分近似），$\varepsilon$ 为平稳阈值，$t_{\max}$（`curriculum_max_s1_frac`，默认 0.6）为有界回退上界。含义：$Z_{\text{tgt}}$ 达到 $\varepsilon$-平稳则**提前**进入 S3；若因数值 / 噪声始终未达标，则到 $t_{\max}$ 强制推进，保证训练不卡死。S3 之前 $\Psi$ 改端（$L_{\text{consist}}$/$L_{\text{gen}}$）的门控系数 $\psi_{\text{change}}=0$，即「未平稳 ⟹ 改端不训练」。

两条安全性质已 Lean 形式化：

- **不误推进（`CurriculumDynamicGating.no_advance_when_nonstationary`）。** $\text{drift}_t\ge\varepsilon\,\wedge\,t<t_{\max}\implies\neg\,\text{advance\_S3}$。即在判据不满足（$Z_{\text{tgt}}$ 非平稳）且未到回退上界时，门控绝不开启 S3。这把 Ψ 单阶段漂移定理（`Curriculum.psi_change_noncauchy_under_target_drift`）作为调度动机，但不是完整四阶段链的形式化结论——非平稳时下游目标（$\Psi$ 改端，其最优解随 $Z_{\text{tgt}}$ 漂移，见 `Curriculum.psi_change_not_cauchy_of_target_drifts`）不被训练，故**不会比固定比例课程更早地对着漂移目标回归**。
- **前进性（`CurriculumDynamicGating.eventually_advances`）。** $t\ge t_{\max}\implies\text{advance\_S3}$。有界回退保证 S1 不会无限停留，与固定比例课程一样必然前进到 S3，避免门控判据因数值噪声永不满足而卡死整个训练。

> **〔设计断言〕** 以下均为工程超参，未形式化，由 tiny/CPU 冒烟标定（默认值见 `model/config.py`）：
> - 平稳阈值 $\varepsilon$（`curriculum_eps`，默认 $0.02$）与滑窗 $w$（`curriculum_stationary_window`，默认 $200$）：定理 1 只给出「漂移 $\ge\delta\implies$ 不收敛」的**必要性**，不给出足以判定平稳的 $\delta$ 上界；$\varepsilon$/$w$ 的选取依赖表征尺度与 batch 噪声，由 tiny/CPU 冒烟标定（必要时回调默认值，仍为设计断言）。
> - 回退上界 $t_{\max}$（`curriculum_max_s1_frac`，默认 0.6）：在「给 S1 足够时间建 $Z$」与「不过度拖延 S3」间权衡。
> - 辅助观测 $\cos(Z_{\text{online}},Z_{\text{tgt}})\to 1$：与 $\text{drift}_t$ 不完全等价（余弦只看方向、漂移看幅度），同时记录供诊断，**不单独作硬判据**。
> - 抗塌缩就绪条件是否叠加：`align_gauss` 不宜作硬门槛——[`LowVarianceEquilibrium.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/LowVarianceEquilibrium.lean) 证明 `gauss_deriv_zero_at_collapse` 使逃逸梯度在塌缩点消失、`local_min_right_of_collapse` 使 $\sigma=0$ 成为右侧严格局部极小，硬门槛可能永不推进、只能靠回退；默认 `curriculum_require_anticollapse=False` 不叠加，仅记录 `pooled_std`/`align_gauss` 供观测。

**与固定比例课程的关系。** `curriculum_dynamic_gating=False` 时回退到 $\text{before\_S3}=(t<\text{curriculum\_s3\_start})$ 的固定比例行为（当前实现），逐字等价，保证向后兼容（`curriculum_enabled=False` 旁路优先级更高）。阶段表中 S1「0–45%」/ S3「55–100%」在动态门控下应理解为：S3 **最早**可在 $\text{drift}_t<\varepsilon$ 时开启、**最迟**在 $t_{\max}$ 开启；`curriculum_s3_start`(0.55) 不再是硬边界，仅作固定比例回退路径的默认值。

**M̄ Δ 作为平稳性证书（合成门控）。** 上述 $\text{drift}_t$ 只衡量目标编码器输出**质心（一阶矩位置）**的跨步漂移。M̄（增量记忆）还维护双时间尺度 EMA 矩（`mbar_ema_fast_alpha` / `mbar_ema_slow_alpha`，见 §2.2.14 BatchRobustRefactor 与 DS-1/DS-2），其差
$$\Delta_m(t)=\bar\sigma_{\text{fast}}(t)-\bar\sigma_{\text{slow}}(t),\qquad \bar\sigma=\tfrac1d\sum_{j=1}^d\sigma_j$$
取自 [`CumulativeMemoryBank.health_diagnostics`](file:///home/simon-ma/JEPA/model/cumulative_memory.py)，衡量**方差尺度（二阶矩）**的漂移，已每步计算并落 `train/mbar_delta_*`，但此前未被课程门控消费（休眠资产）。DS-2（`dual_scale_no_drift_tendsto_zero`，§2.2.14.10）已证：无真实分布漂移时 $\Delta_m\to 0$；DS-1（`dual_scale_step_diff` / `dual_scale_collapse_diff_neg`）证有漂移时 fast/slow 与漂移方向一致地分离。故 $|\Delta_m|<\delta$ 是**方差尺度平稳**的合法可计算证书，与质心漂移 $\text{drift}_t<\varepsilon$ 互补——前者看一阶矩位置、后者看二阶矩尺度，合取才是「$Z_{\text{tgt}}$ 分布全面平稳」。把它合取进 S3 推进判据：
$$\text{advance\_S3}(t)\iff \bigl(\text{drift}_t<\varepsilon\;\wedge\;|\Delta_m(t)|<\delta\bigr)\;\vee\;\bigl(t\ge t_{\max}\bigr),$$
仅在 `curriculum_dynamic_gating=True` 且 `curriculum_use_mbar_delta=True` 时启用（`curriculum_use_mbar_delta=False` 时 $|\Delta|$ 项不出现，逐字等价上一节的质心漂移门控）。

两条安全性质（与质心漂移门控同构，逻辑上是合取的单调性，已在 Task 2 形式化）：
- **不误推进**：条件 $\text{drift}<\varepsilon\wedge|\Delta|<\delta$ 比单独 $\text{drift}<\varepsilon$ **更严**，故合取只可能**延迟** S3、不可能**误推进**——$|\Delta|\ge\delta$（方差尺度仍在漂移）时即使质心平稳也不进 S3，避免「S1 抗塌缩未完成就进 S3」。但“方差尺度漂移会直接导致 Ψ 改端最优解漂移”**未由 Lean 证明**：现有 Ψ 定理只接收标量目标序列 $z_{\text{tgt}}$ 的逐步漂移，并未把 $\Delta_m$ 或二阶矩连接到该序列。因此这里只能把门控视为保守调度启发式，不能声称其数学必要性已证。
- **必前进**：$t\ge t_{\max}$ 回退强制推进不变，保证不因 $|\Delta|$ 数值噪声永不达标而卡死整个训练。

**回退安全。** 若用户置 `mbar_ema_fast_alpha=0` 或 `mbar_ema_slow_alpha=0` 关闭双时间尺度（回退单一 EMA），则 $\sigma_{\text{fast}}=\sigma_{\text{slow}}\Rightarrow\Delta_m\equiv 0<\delta$，门控退化为仅质心漂移——不误推进、不卡死。故 $\Delta$ 接入在任何配置下都是安全的保守加强，不会破坏旧 run 的 resume。

> **〔设计断言〕** $\delta$（`curriculum_mbar_delta_eps`）为方差尺度平稳阈值，未形式化；$\Delta_m$ 量级随 $d$ 与表征尺度变化，是否需按 $d$ 归一化由 tiny/1b 冒烟标定。$\varepsilon$（质心）与 $\delta$（尺度）的相对取值也是工程权衡。

**共享主干下的适配。** `share_trunk=True` 时锚/新模态共享产生 $Z$ 的主干，只有薄前端接口私有。因此 PAC「冻结已有 $Z$」退化为：新模态接入时只新增薄前端接口（高 lr），共享主干与已有薄接口保持低 lr（软锚定），$Z$ 不硬冻结——与「锚定 ≠ 冻结」（§3.2）一致。**〔设计断言〕** 此适配的最优 lr 比例需实验确定。

**模态门控的近似实现。** 真正的单模态前向（按 $p_{\text{anchor}}$ 跳模态）会破坏 `forward_losses` 的张量形状约定；实现上**以 $p_{\text{anchor}}$ 缩放锚/新模态的损失权重**（$w_{\text{anchor}}=p_{\text{anchor}}$、$w_{\text{new}}=(1-p_{\text{anchor}})/(K-1)$）达到「锚梯度主导」的同等效果，不跳前向。**〔设计断言〕** 损失权重缩放与真正跳前向在梯度上的等价性未形式化。

**与既有契约的兼容性。** 本课程只调整训练目标的**启用顺序与权重门控**，不改变模型结构：$Z$ 全程连续（$\rho$ 压缩作用于 token 层，不触及潜空间，§2.6）、不引入语义量化瓶颈、反塌缩约束（方差正则从 S1 即启用）保持不变。$\Psi$ 的收缩性（`Contractive.contraction_comp`）与读端锚定（$L_{\text{stop}}$）保证 S3 开启改端时不动点不漂移出界。**历史实现注记（ρ 子系统已删除）**：以下三道 ρ 门控及 `curriculum_rho_start`/`RhoCompressor` 调度只描述重构前的实现，当前不可作为配置或代码事实引用。当时「先写后压」在课程调度层落地为三道门控——(1) **forward 层** `rho_active`（S1 $t<\rho_{\text{start}}$ 时 ρ 压缩休眠：不丢 token、不产生码率信号，S2 起激活丢 token，[`model/encoder.py`](file:///home/simon-ma/JEPA/model/encoder.py) `RhoCompressor.forward(active=...)`）；(2) **参数层** `rho_memory` 独立分组（S1 冻结 `lr=0`、S2 解冻，[`training/train.py`](file:///home/simon-ma/JEPA/training/train.py) `build_param_groups`/`apply_rho_schedule`）；(3) **损失层** `rate` warmup（`curriculum_gates` 的 `rate` 门控，[`training/losses.py`](file:///home/simon-ma/JEPA/training/losses.py)）。`curriculum_enabled=False` 时三道门控全部旁路，等价旧行为（ρ 全程激活）。

> **形式化边界（诚实，2026-12-04 收紧）。** 已 Lean 形式化：固定系数的引理 1/定理 1、$\Psi$ 与 Flow 的目标漂移传递、$\rho$ 的代数追踪，以及一对相邻阶段在等距追踪下的非 Cauchy。**未形式化**：完整四阶段链、Flow 最优解非 Cauchy 的独立定理、$\rho$ 的移动目标收敛、$\varepsilon$-平稳的充分性、梯度方差收敛速率、平稳性代理统计误差、阶段比例最优值、门控/跳前向的梯度等价性和共享主干 lr 比例。详见 §1.0 与 README 问题 14。

> **loss U 型回升 = 课程门控（代数分解 + Lean 验证，非塌缩信号）。** 经验观测（jepa_scratch_fix2b，3B，step 62→252）：`loss_ema` 从极小点 4.080 回升到 6.464（Δ=+2.385），但**同一窗口所有分项 EMA 都下降**——按固定基权 $w_i$ 的加权和 $\sum_i w_i\,(c_i^{\text{hi}}-c_i^{\text{lo}})=-3.978$（每一项 Δ 均为负，见归因表（一次性分析脚本已删除，原始数据留存于该 run 的 TensorBoard））。总损
> $$L(t)=\sum_i w_i\,g_i(t)\,c_i(t),\qquad g_i(t)\in[0,1]\text{ 为课程门控},$$
> 故 $\Delta L=\sum_i w_i\,(g_i^{\text{hi}}c_i^{\text{hi}}-g_i^{\text{lo}}c_i^{\text{lo}})$。分量全降（$\Delta c_i<0$）而 $\Delta L>0$，差额只能来自门控 $g_i(t)$ 的变化。实测门控变化：PAC `new_gate`$=1-p_{\text{anchor}}$ 从 0.061→0.477（≈8×，[`losses.py`](file:///home/simon-ma/JEPA/training/losses.py) `curriculum_gates` L266-272 的 `anchor_gate/new_gate`），乘到数值较大的文本损失上（`recon_txt`≈4.6、`cross_txt`≈5.6）；叠加 `psi_read`/`psi_reg` 阶段门控 ramp 与 `align_w` warmup（0→0.1，`align_warmup_steps`=500）。以 `recon_txt` 为例：原值 6.39→4.57（降），但有效权重 0.06→0.48（×8），贡献 0.38→2.19（升 +1.81）——单这一项的门控升幅就足以解释总损回升的大部分。
>
> 代数根因已 Lean 形式化（[`lean-math/LeanMath/Reasoning/CurriculumGating.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Reasoning/CurriculumGating.lean)，命名空间 `CurriculumGating`，无 sorry/axiom）：
> - **`single_term_gate_rise_beats_term_fall`**：分量降、门控升，门控加权贡献仍可升（见证 c:2→1，g:1→3，贡献 2→3）。
> - **`gate_must_rise_when_contribution_rises_under_falling_term`**（必要性）：若 $c_{\text{lo}}>0$、$c_{\text{hi}}\ge0$、$g_{\text{lo}}\ge0$、$c_{\text{hi}}\le c_{\text{lo}}$，且 $g_{\text{lo}}c_{\text{lo}}<g_{\text{hi}}c_{\text{hi}}$，则 $g_{\text{lo}}<g_{\text{hi}}$。即「分量全降 + 总损升」⟹「必有门控升」——排除了某分量发散的可能（那会使该分量上升，与分量全降矛盾）。
> - **`two_term_falling_terms_rising_gates_yield_rising_sum`**：两项见证（取实测 recon_txt/cross_txt 量级与 PAC new_gate 0.06→0.48），两项分量都降、两项门控都升，加权和严格升（0.780→4.896）。
>
> 结论：**loss U 型回升是课程门控的预期行为**（PAC 把权重从锚定模态均衡到新模态，叠加 psi/align 的阶段 ramp），不是塌缩或发散的征兆；所有分量本身在持续下降。判定「是否塌缩」应看 `readout_cos_img`/`align_std`/`token_ipr` 等结构量，而非总损绝对值。

> **实现注记（L1，不改变本节任何命题）：** 门控 $g_i(t)=0$ 的分支在总损失中贡献恒为 $0\cdot c_i=0$，故实现层可在 $g_i(t)=0$ 时**跳过该分支前向**（不构建计算图 ⇒ 反向也不遍历），损失值与梯度与「算出 $c_i$ 再乘 0」**逐元素等价**。[`training/losses.py`](file:///home/simon-ma/JEPA/training/losses.py) 已对两支做此守护：(1) $\Psi$ 生成的 decoder 前向 $D(\Psi(Z^*))$（§3.9 $L_{\text{gen}}$，`gates["psi_change"]=0` 覆盖 S1/S2，$t<$`curriculum_s3_start`$=0.55$）；(2) score 锚前向（§2.2.9 $L_{\text{anchor}}$，`gates["score_anchor"]=0` 当 $t<$`score_anchor_start`；该参数默认 0.0=全程开启、与课程阶段解耦，故默认配置下此守护不触发跳过，仅当用户显式设 `score_anchor_start`$>0$ 时才跳过）。两者的损失张量已初始化为 $0$，跳过后保持 $0$，与乘 $g_i=0$ 同值。`flow` 分支此前已被 `gates["flow"]>0` 守护（同一等价原理）。Profile 实测（3B，B=2，N=1024，synthetic，bf16，测于 score_anchor 亦覆盖 S1 的旧配置）：S1 全步时从 5121ms 降至 4652ms，**节省 ≈9.2%/step**（A/B 区间不重叠，统计显著）；当前默认配置下 score_anchor 不再跳过、仅 psi_change 跳过，单步节省会相应减小，但数值等价性不受影响。tiny/CPU 跨 S1→S3 冒烟确认 gate 切换两端数值与改动前逐位一致。长训练（万步级）中 S1+S2 占前 55% 步数，累计可观。

§3.1–3.4 讨论多模态如何对齐到同一 $Z$；从本节起讨论 $Z$ 内的转换与计算。二者并置在同一阶段的原因见 §1——文字把「描述（对齐）」与「推理（预测）」用同一种符号混写，靠网络自推断的隐含模式 $h$ 分辨，故对齐目标与推理目标在表征空间上交织、不可切分。

### 3.5 描述与推理：隐含模式 $h$（plan P5）

§2.1–2.5 把文字统一视为状态的有损投影 $T=g(Z)$。但同一 $\mathcal V^L$ 里还有另一类文字——它不是单纯描述状态，而是**作用于**状态（推理/变换）。现实中无法在句法层把「描述」与「推理」切开，二者常混写在同一段文字里，故不设外部二值开关，而是让网络自推断一个隐含模式状态 $h$。

**动机：为什么推理要在 $Z$ 内做，而不是在 token 空间做。** 文字（及任何离散模态）是 $Z$ 的**低码率有损离散化**，而非「低维线性投影」：$g:Z\to\mathcal V^L$ 量化到有限离散点集，作为流形其维数为 $0$，但每个纤维 $\mathcal F_t=g^{-1}(t)$ 是 $Z$ 里的高维区域——瓶颈在**码率** $H(T)\le L\log_2|\mathcal V|$（式 (1)–(2)），不在维度。

在 token 空间推理 = 让算子迭代的每一步都「压缩 → 还原」一次（式 (6) 的 $H(Z^{(i)}\mid T^{(i)})>0$ 每步都亏，细节见 §3.7），且单步信息吞吐被 token 码率卡死（$\le L\log_2|\mathcal V|$）：表达一个 $Ld$ 维连续状态被迫拆成远多于 $N$ 步。这正是普通 LLM 的 CoT 浪费算力的机制，其长串行深度与 §1 解码端的自回归 $O(L)$ 同源，只是瓶颈从「解码」换到「算子迭代」。

三条路径按长度递增：**环境欧氏直线**（离开可解码流形 $\mathcal M$ 的折叠捷径，最短但不可解释）< **$\mathcal M$ 上的测地线 / 收缩流**（$Z$ 内连续迭代，保持可解释的最短路径）< **token 阶梯**（每步量化重投影，最长）。本节与 §3.7 要落到的正是中间那条：推理 = $Z$ 上的算子复合 $\Psi^{(N)}(Z)$。注意「短」来自**去量化瓶颈 + 算子收缩结构**，而非「高维」本身——单纯加维有维度灾难，并不必然更好找路径。

**数学区分。** 令隐含模式空间 $\mathcal H$（连续状态流形）、主干 $H:\mathcal V^L\to\mathcal H$、状态依赖变换 $\Psi:Z\times\mathcal H\to Z$，其中 $h=H(x_{\le t})$ 由网络从输入自推断，同时承载「描述/推理倾向」与「变换内容」：

- 描述 $T_d = g(Z)$：状态的有损投影（命题 1–4），读状态——$h$ 落在「读状态」端，$\Psi_h\approx\mathrm{id}$；
- 推理 $T_{cot}$：$h$ 落在「改状态」端，$Z'=\Psi_h(Z)$，非平凡地把 $Z$ 投影成另一时序/条件下的状态。

> **命题 7（描述/推理的角色由网络自推断）**：$T$ 是描述还是推理不是文本的固有属性，而是**网络自推断的隐含状态 $h$ 决定的角色**——$h$ 落在「读状态」端时 $T_d\approx g(Z)$；$h$ 落在「改状态」端时 $Z'=\Psi_h(Z)$。同一句话的 $h$ 投影出不同分量、走不同路径，无需在文本层预分类，也无需外部标签。

**两条实现路线**（对应 $P_\phi$ 的确定性 vs Flow 的随机性）：

- **路线 1 · $P_\phi$ 泛化（确定性）**：$Z'=P_\phi(Z,h)$，用"隐含模式–变换对"监督。$P_\phi$ 是 $\Psi$ 的无监督先验——掩码自监督已学出潜空间动力学，推理变换学习只是给这动力学贴语义标签。
- **路线 2 · Flow 条件生成（随机）**：$h$ 作交叉注意力条件注入 $v_\psi(z_t,t,h)$，随机性来自噪声熵源（式 44–47）。等价于把式 41 的条件从 $T$ 换成 $h$。

**关键结构。** 变换算子需**可组合结构**：模糊/变色/移动为生成元，复杂推理是它们的组合，对应变换半群 $\Psi(Z,\omega_2\circ\omega_1)=\Psi(\Psi(Z,\omega_1),\omega_2)$。这里 $\omega_1,\omega_2$ 是 $h$ 的变换分量；$h$ 另含控制/指令分量，§3.6 的时序控制 $\omega_t$ 即其表现。该算子与 §3.6 的状态转移 $\Psi(\hat Z_t,\omega_t)$ 共用。

### 3.6 预测-校正闭环观测器（plan P8）

§3.5 的 $\Psi$ 与 §3.2 的编码器合起来仍是**开环**链路：$\hat Z_{t+1}=\Psi(\hat Z_t,\omega_t)$ 预测完不看真实结果。JEPA 已做"误差驱动的参数学习"（离线系统辨识），缺"在线状态修正"闭环。这是卡尔曼滤波视角。

**组件映射。** $\Psi$ = 状态转移 $F$；$R_I/R_V$ = 观测 $H$；$E^I/E^V/E_\theta$ = 观测逆映射；指令 $\omega$ = 控制输入 $u$；新增增益 $K$。

**预测-校正两步。**

$$\hat Z_{t+1}^{-} = \Psi(\hat Z_t,\ \omega_t), \qquad
\hat Z_{t+1} = \hat Z_{t+1}^{-} + K\, e_{t+1}, \qquad
e_{t+1} = E(o_{t+1}) - \hat Z_{t+1}^{-}. \tag{23}$$

$e_{t+1}$ 是**创新**（innovation）。增益 $K$ 决定"信预测 vs 信观测"：大 $K$ 跟随真实、小 $K$ 平滑抗噪，最优为卡尔曼增益。

> **命题 8（创新序列的诊断价值）**：若 $\Psi$ 是世界的充分模型，创新 $e_t$ 应近似白噪声；若 $e_t$ 有自相关或偏置，则 $\Psi$ 存在系统性偏差，可据此定位补数据 / 修 $\Psi$ 的方向。

**多模态统一。** 语音/图片/视频/文字都是同一 $Z$ 的观测，$e$ 在潜空间统一计算，与 §3.2/§3.3 共用编码器，不新增模态通道。

**观测编码与误差反投影的区分。** 现实信号 $o$ 进入 $Z$ 的唯一途径是经编码器 $E$（各模态前端 + 共享主干）：式 (23) 的 $E(o_{t+1})$ 就是对齐信号。对齐不是反馈回路现做的，而是 $E$ 在训练阶段已学成（§3.2 硬对齐 + §3.3 互补压缩 + §2.2.4 recon 防塌缩）；反馈回路只是**复用** $E$ 把观测读回 $Z$ 比对。修正量 $Ke$ 直接加在 $Z$ 上（$\hat Z^+=\hat Z^-+Ke$），**不**反投影回像素/传感器空间重建观测——那是生成式路线（VAE/扩散），本框架不做。故「反馈落在 $Z$ 空间」不等于「信号不经编码器」：准确表述是**观测必经 $E$ 编码进 $Z$，修正量直接作用在 $Z$、不重建观测**。若 $E$ 尚未对齐充分，$E(o)$ 的偏差由硬反馈创新统计（命题 8）反向诊断并驱动 $E$ 继续训练（§5 参数修正），闭环自身校准对齐信号。

**静态知识与动态状态的分层。** 式 (23) 隐含两类量的分离：$\Psi,E,D$ 是**静态知识**（训练学到的世界规律/算子，参数化、慢变），$\hat Z$ 是**动态状态**（当前世界状态的估计，激活、快变）。误差 $e$ 因此有两条注入路径、两个时间尺度：① **状态修正（在线、快）**——$e$ 经增益 $K$ 注入 $\hat Z$，只改状态估计、不动模型；② **参数修正（离线、慢）**——$e$ 的统计量（命题 8：自相关/偏置 ⟹ 模型系统性偏差）驱动训练，修 $\Psi,E,D$。「修正后续所有经 $Z$ 的计算」须区分二者：只求当前状态准走状态修正；若 $\Psi$ 对世界规律的描述本身有偏，仅改状态不够，须走参数修正。

**增量表示与误差注入的设计空间（备选，待决策）。** 把动态状态写成增量形式 $\hat Z = Z_{\text{base}} + \delta$，其中 $\delta$ 是叠加在基准 $Z_{\text{base}}$ 上的小状态分量，实时更新、描述当前世界状态。$\delta$ 通常更低秩、更稀疏，显式追踪「状态相对模型预测的偏移」，对应成熟的残差范式；且 $\delta$ 天然是创新 $e$ 的累积，不引入新参数家族。「小的状态分量」按误差注入的层级，可选成熟方案如下（均属备选、非强制）：

| 层级 | 方案 | 与本框架的关系 |
|---|---|---|
| 状态层（改激活不动模型） | Luenberger 观测器（固定 $K$） | 式 (23) 即其形态 |
| | 卡尔曼滤波（最优 $K$ + 协方差） | §3.6 已用此视角 |
| | 预测编码（Predictive Coding） | 顶层慢先验 + 底层快误差单元，与「静态知识 + 动态增量」同构 |
| | 粒子滤波 / 信念状态 | 维护状态分布而非点估计，多模态动作（抓取多解）时优于单点 $\hat Z$ |
| 参数层（改模型） | fast weights（Schmidhuber） | 慢权重存规律 + 快权重存上下文，状态分量在参数空间的对应物 |
| | LoRA / 低秩增量 $W=W_0+BA$ | 「叠加小分量」的标准实现 |
| | delta rule 增量更新 | 项目 `LinearMemory` 已有 |
| 记忆层（外部存储） | 记忆槽 / KV cache | 动态状态写外部记忆，项目私有 $M$ + $\rho$ 压缩器 |

**待拍板的岔口。** 「小的状态分量」是**激活**还是**参数**？若为**激活**（状态估计 $\hat Z$）→ 走状态层（观测器/KF/预测编码），即 $\hat Z$ 增量表示，简单、在线、实时；若为**参数**（$\Delta\Psi$）→ 走参数层（fast weights / LoRA），即 $\Psi = \Psi_0 + \Delta\Psi$、$\Delta\Psi$ 在线更新，能把「慢参数修正」部分快化——但引入「谁学得快、谁学得慢」的学习率分离问题。此岔口留待后续按实际场景（实时性需求 vs 模型偏差程度）再决策。

### 3.7 文字的时间性与情态：表征空间的可容纳边界

前文把"文字 = 状态投影" $T=g(Z)$ 当作默认假设（§2.1），但自然语言的时间性/情态谱系远比图像/视频宽：文字能描述过去、现在、未来、状态变化、反事实与抽象规律，而图像/视频只能锚定**已观测到的状态**。本节放宽该假设，说明 JEPA 的"表征空间"（预测而非重构）如何容纳这些超出"快照"的内容。

**CoT 与过程对齐。** CoT（思维链）是**算子轨迹**而非**状态快照**：它描述 $\Psi$ 的逐步执行 $T_{cot}\approx\big[g(Z^{(0)}),\,g(Z^{(1)}),\,\dots,\,g(Z^{(N)})\big]$，其中每一步是一次状态依赖变换 $Z^{(i+1)}=\Psi_{h^{(i)}}(Z^{(i)})$，$h^{(i)}=H(Z^{(i)})$ 是第 $i$ 步自推断的隐含模式（原 $\omega^{(i)}$ 即其改分量 $h^{(i)}_{\text{change}}$）。把它当描述文字 $T=g(Z)$ 对齐会产生三处错位：

- **$Y$ 污染**：CoT 的措辞码率 $H(T|Y)$ 巨大，语义码率 $I(T;Y)$ 占比反而低（式 15），套用 DIB 会把过程 token 误当语义保留；
- **$Z$ 时间性污染**：CoT 描述未来状态，塞进"当前快照 $Z$"会混入时间演化；
- **路径无关性缺失**："含/不含思考输出应一致"要求 $g$ 在算子等价类上良定义，但框架未显式建模：

$$g\big(\Psi^{(N)}(Z)\big)\;\approx\;g\big(Z_{\text{final}}\big). \tag{24}$$

对齐做法：CoT 归入算子空间 $\Omega$（§3.5），拆"过程"与"最终答案"两段（过程对齐 $\Omega$ 轨迹、答案对齐 $Z$），并显式加式 24 的路径无关性约束。

**token 化是可解释性出口，不是推理的必经环节。** 上一段只解决了 CoT 的「错位」，更深的问题在于**推理本身就不该在 token 空间进行**。算子轨迹 $Z^{(0)}\to Z^{(1)}\to\cdots\to Z^{(N)}$ 是表征空间里的一条路径，$g$ 只是把每个中间状态 $Z^{(i)}$ 投影成可读 token $T^{(i)}=g(Z^{(i)})$。把 CoT 当作推理的必要形式，等于强制**每一步都做一次有损投影再恢复**：由式 (6) 有 $H(Z^{(i)}\mid T^{(i)})>0$，$g$ 丢掉纤维内细节；下一步若要从 $T^{(i)}$ 继续，又得先重建 $Z^{(i)}$，于是每步都「压缩 → 还原」，累计失真、且白白消耗 $\sum_i |T^{(i)}|$ 个 token。

推理的正确载体是 $Z$ 上的算子复合 $\Psi^{(N)}(Z)=\Psi_{h^{(N-1)}}\circ\cdots\circ\Psi_{h^{(0)}}(Z)$，全程不离开表征空间；$g$ 降级为一个**可选的投影出口**——可选而非不需要：需要时（审计、对齐、人可读、可解释性）才把轨迹的某个节点投影成文字 $g(Z^{(i)})$，不需要时推理直接在 $Z$ 内闭环。这正是式 24 路径无关性的自然实现：$\Psi^{(N)}(Z)$ 与 $g$ 解耦后，「含/不含思考输出」只差一个可选投影，不再影响中间状态。

**结论状态是变换链的不动点。** 轨迹 $Z^{(0)}\to Z^{(1)}\to\cdots\to Z^{(N)}$ 的终点不是额外指定，而是链自身收敛的结果：当改分量 $h^{(i)}_{\text{change}}$ 沿轨迹衰减到零、$\Psi_{h^{(N)}}\approx\mathrm{id}$ 时，$Z$ 不再变化，读分量读出结论 $g(Z^{(N)})$。换言之，**推理 = 改分量沿轨迹递减到零的过程，结论 = 改分量归零后剩下的状态**；中间每一步 $Z^{(i)}$ 都是「到达结论前的中间变换」，只有 $Z^{(N)}$ 才是对齐/输出的目标。

> **命题 9（推理的表征空间内禀性）**：表征空间推理在 $Z$ 上经算子复合闭环，token 化 $g$ 是挂在推理之外的可解释性接口，非推理的必要环节；CoT 的 token 开销是可解释性税，而不是推理本身的信息量。

图像同理：视觉推理也应发生在 $Z$ 上（算子复合），而非「生成像素 / 视觉 token 再推理」——后者同样是把表征空间的变换强制搬到 token 空间，重复「有损投影 → 恢复」的浪费。

**文字的时间性/情态谱系与跨模态可对齐性。** 图像/视频是**存在性**数据（只锚定已观测状态），文字是**命题性**数据（可描述任意时刻、甚至非现实状态）。二者的可对齐性取决于文字描述的对象在 $Z$ 空间里是否是图像/视频能锚定的几何对象：

| 文字类型 | 几何对象 | 能否对齐到图像/视频 $Z$ | 处理 |
|---|---|---|---|
| 当前/过去可观测状态 | 点 $Z_t$ | ✅ 有观测锚 | 正常跨模态对齐 |
| 状态变化 | 轨迹 / 转移 $\Psi$ | ✅ 对齐到算子 | 改架构：算子空间（§3.5） |
| 未来状态 | 点 $Z_{future}$ | ⚠️ 无观测锚，仅 $\Psi$ 前向 | 改架构：$Z$ 时间索引 + 预测 |
| 反事实/假设 | 虚拟点（不存在） | ❌ 无观测 | 筛除或纯文本路径 |
| 抽象规律 | 跨状态不变量 | ❌ 非单一点 | 筛除或独立学习 |

"未来状态"与"反事实"是两码事：前者是真实存在但暂缺观测的点，可经 $\Psi$ 前向逼近（§3.6 预测端）；后者是符号系统"凭空构造"的、$Z$ 里不存在的点，观测锚不住。故既要**改架构**（$Z$ 时间索引、状态/算子/轨迹分离、情态作独立编码轴），又要**筛样本**（跨模态对齐只用"可观测状态描述"，其余走独立路径）。

**潜空间 vs 表征空间。** JEPA 学**表征空间**而非**潜空间**，这一区别改写了"对齐"规则：

- **潜空间（重构型）**：潜变量的意义来自"能还原观测"，故**一个点必须有观测才能被定义**——未来、反事实无观测 → 无法定义 → 无法对齐；
- **表征空间（预测型）**：表示的意义来自"能被预测"，故**一个点只要能"被预测/被构造"就能存在**——未来、反事实可被 $\Psi$ 或组合算子构造 → 能落入表征空间。

于是前文的困境大部分消解：

| 内容 | 在表征空间里的形态 |
|---|---|
| 未来状态 | $\Psi$ 的前向轨道（可达点） |
| 状态变化 | 算子 $\Psi$ 本身 |
| 抽象规律 | 流形的不变量/对称性 |
| 反事实 | 被组合算子构造的"虚拟点" |

这些"额外内容"不是"对齐"出来的，而是**预测任务的副产物**——预测自然把"可预测的结构"（规律、动力学、不变量）沉淀进表征空间。但**反事实的沉淀不免费**：默认的掩码 JEPA（§2.2）只学局部预测，学不到反事实。要容纳它，需扩展预测目标——推理预测 $Z'=\Psi_h(Z)$（§3.5）、假设-后果预测、以及算子空间 $\Omega$ 的**可组合生成元**。若 $\Omega$ 只覆盖"真实发生过的变化"，反事实仍构造不出。

**选择性有损压缩与"可预测的结构"的对应。** 上文"可预测的结构"（规律、动力学、不变量）正是 §2.1 选择性有损压缩里 $I(Z;Y)$ 的自监督代理：编码器 $E$ 通过信息瓶颈只保留可预测（$Y$ 相关）分量、在压缩端有意挤掉不可预测的细节，于是"可预测的结构"被**主动**沉淀进 $Z$、而非随机残留。换言之，表征空间 = 把 $Z$ 的码率预算集中投向"可预测结构"的结果；后续推理 $Z'=\Psi_h(Z)$ 与 Flow $v_\psi$ 都只在这个"可预测骨架"上运算，细节的缺失（命题 1）正是它们得以高效闭环的前提——压缩掉的 $H(Z\mid Y)$ 不再占用算力，保留的 $I(Z;Y)$ 足够支撑变换。

一句话：**潜空间问"这个点有观测吗"，表征空间问"这个点能被预测/构造吗"**。JEPA 用第二个问题替换第一个，把"未来/变化/规律"从对齐死角变成预测的自然产物；反事实能否跟进，取决于预测目标是否覆盖"构造虚拟状态"这一环。

**用 CoT 样本训练表征状态网络。** 给定一批 CoT 样本 $t_0,t_1,\dots,t_N$（$t_0$ 为题、$t_N$ 为答案、中间为推理步），先经编码器把它提升进表征空间 $\tilde Z^{(i)}=E(t_i)$。因 $g$ 有损（命题 1），提升用 EMA 目标编码器 $E_\xi$ 作稳定教师、训练用在线 $E_\theta$（沿用 §2.2 双编码器），避免有损噪声回灌。同一批 CoT 同时给出四个互补训练目标：

1. **逐步算子拟合**（用「过程」）：$\mathcal L_{\text{step}}=\sum_{i=0}^{N-1}\big\|\Psi_{h_i}(\hat Z^{(i)})-\tilde Z^{(i+1)}\big\|^2$，$h_i=H(t_0,\dots,t_i)$；
2. **端点 Flow Matching**（用「端点」）：$\mathcal L_{\text{fm}}=\big\|v_\psi(z_t,t,c)-(z_1-z_0)\big\|^2$，$z_0=\tilde Z^{(0)}$、$z_1=\tilde Z^{(N)}$；
3. **不动点/停止正则**（用「终止」）：$\mathcal L_{\text{stop}}=\big\|\Psi_{h_N}(\tilde Z^{(N)})-\tilde Z^{(N)}\big\|^2$；
4. **路径无关性一致性**（式 24 的焊点）：$\mathcal L_{\text{consist}}=\big\|\Psi^{(N)}(\hat Z^{(0)})-\tilde Z^{(N)}\big\|^2$，$\Psi^{(N)}=\Psi_{h_{N-1}}\circ\cdots\circ\Psi_{h_0}$。

(1) 用过程、(2) 用端点、(3) 用终止、(4) 把过程与端点焊在一起；(2) 与 (4) 对偶——一个走连续流、一个走逐步复合，却必须收敛到同一 $Z^{(N)}$。这正印证「对齐（描述 $g(Z^{(i)})$）与推理（变换 $Z^{(i)}\to Z^{(i+1)}$）是同一批样本、同一个 $Z$ 的两个训练目标，不可切分」。

**混合样本与可变深度训练。** 上列四目标假设"给定纯 CoT"，但现实样本是混合的：推理被展开到什么程度是连续且无标签的。按「可见中间步数 $M$」分三类：

| 类型 | 数据形态 | 可见深度 $M$ | $h$ 状态 |
|---|---|---|---|
| A 纯描述 | 单点 $t=g(Z)$ | 0 | $h_{\text{change}}\to 0$（读端） |
| B 隐式 CoT | 端点对 $(t_0,t_N)$ | 1 | $h_{\text{change}}$ 非平凡（变换折叠） |
| C 显式 CoT | 全轨迹 $(t_0,\dots,t_N)$ | $N$ | 逐步 $h^{(i)}$ 序列 |

**可见深度 $M$ ≠ 有效变换深度 $N_{\text{eff}}$**：隐式 CoT（B）里 $M=1$ 但 $N_{\text{eff}}$ 可很大——多步推理被折叠进单个非平凡的 $\Psi^{(N)}$（"规律折叠成转移算子"）。三类是同一目标在不同可见分辨率下的采样：可见几个中间态就监督几步，其余交给 $h$ 自推断变换深度。无需样本类型标签（$h$ 自推断），变换幅度由端点差自然决定；防模式坍缩靠 $\mathcal L_{\text{stop}}$ 与 A 类对齐损失共同钳制两端。

**隐式 CoT 的中间态是潜变量：边际化 vs 端到端。** B 类样本没有 $Z^{(1:N-1)}$，两种训练实现：

- **边际化**：把中间态当显式潜变量 $Z^{(i)}=\Psi_{h^{(i)}}(Z^{(i-1)})$，引入推断网络 $q_\lambda(Z^{(1:N-1)}\mid t_0,t_N)$，最大化 ELBO $\mathcal L_{\text{ELBO}}=\mathbb E_q[\log p(t_N\mid Z^{(N)})]-\mathrm{KL}(q_\lambda\,\|\,p)$。中间态在训练中被**实例化**（推断/采样），只是数据里不可见；保留离散推理步骤与多路径不确定性，但需额外推断网络、ELBO 有界偏松、有后验坍缩风险。
- **端到端**：不实例化中间态，把 $Z^{(0)}\to Z^{(N)}$ 折叠成单步映射 $\mathcal L_{\text{e2e}}=\|\Phi(Z^{(0)})-\tilde Z^{(N)}\|^2$；Flow Matching 的 OT 直线即其实现——$z_t=(1-t)z_0+t z_1$ 是**几何插值而非推理步**，推理被折进 $v_\psi$。稳定、无推断网络、契合"折叠"本意，但丢弃中间结构、不可审计。

两者与 §4.1.5 的曲率对应：**端到端 = 最短流（零曲率，折叠）；边际化 = 保留曲率/多路径（显式离散推理步）**。C 类显式 CoT 是"展开的教学信号"，把中间结构展示给网络，之后要么折叠进 B 类端到端、要么经边际化保留为可推断轨迹。

**实现层面差异。** 端到端每样本三步、不新增参数：$z_0,z_1$ 编码 → 采 $t$、插值 $z_t=(1-t)z_0+t z_1$ → 回归 $v_\psi(z_t,t,c)\to z_1-z_0$；中间态从不出现在计算图。边际化每样本多一个推断网络 $q_\lambda$ 与逐步 rollout：先 $Z^{(1:N-1)}=q_\lambda(t_0,t_N)$ → 沿 $\Psi_h$ 逐步 $Z^{(i+1)}=\Psi_{h^{(i)}}(Z^{(i)})$ → ELBO 同时逼真重建 $t_N$ 与约束 $q_\lambda$ 轨迹贴近 $\Psi_h$ 轨迹（每步一个 KL）；中间态作为张量被实例化。

**折叠的可解释性代价与「可解释性出口」的缺口。** LLM 的显式 CoT 浪费中间算力，却换来可解释性；把推理折叠成 $Z$ 内的中间变换后，中间过程原则上不可直接解释——但即便把中间态 $Z^{(i)}$ 抽样出来，$g$ 也未必能把它转成有意义文字。原因在纤维几何：$g$ 只"认识"文本纤维 $\mathcal Z_{\text{text}}=\bigcup_t g^{-1}(t)$（$Z$ 中能被文字表达的测度零子集），折叠/最短流把中间态推离纤维，落在 $\mathcal Z_{\text{text}}$ 之外；此时 $g(Z^{(i)})$ 是"硬凑最近纤维"的 argmax，产生无意义 token。这给早先"token 化是可解释性出口"补上一个缺口：**出口存在，中间态却未必能通过它**。三条出路：

- **文字锚定正则**（强约束）：$\mathcal L_{\text{audit}}=\|Z^{(i)}-E(g(Z^{(i)}))\|^2$，强制中间态落在纤维上、$g(Z^{(i)})$ 忠实；代价是加曲率（绕路），与最短流冲突。
- **专用叙述器 $g_{\text{int}}$**（中约束）：另训一个 $Z\to$文字 的"推理叙述器"，用 C 类显式 CoT 配对数据监督，学会把潜态推理翻译成话；推理保持折叠、可解释性由叙述器提供，代价是额外网络。
- **审计用显式 CoT**（弱约束）：不试图解码潜轨迹；可解释性由"审计模式"（读分量激活、轨迹文字锚定）下生成的显式 CoT 提供。

更深一层（命题 1 的推论）：**任何文字解释都有损**——$g_{\text{int}}$ 再好也只能叙述 $Z^{(i)}$ 的"文字可表达投影"，$H(Z^{(i)}\mid T^{(i)})>0$ 恒成立，故折叠推理的"完整可解释性"原则上不可得，只能得到文字能承载的那部分。归结：**可解释性 vs 折叠（最短流）是 $h$ 的读/改分量权衡**——读分量激活→文字锚定→可解释但绕路；改分量主导→折叠→高效但不可解释。这使可解释性成为 $h$ 调控的**可切换模式**（audit mode），而非架构缺陷。

**流形重述（回扣 §2.1.1）。** 上面的"可解释性 vs 折叠"权衡可作几何重述：**可解释 = 路径始终保持在可解码流形 $\mathcal M$ 上**——CoT 的每个中间态 $g(Z^{(i)})$ 是有意义 token 的可解码检查点；**折叠 = 在 $\mathcal M$ 外取欧氏捷径**——端到端 / 最短流穿过 $p(Z)$ 的零密度区，中间态不可解码。于是本节的权衡本质是"沿 $\mathcal M$ 的测地线（多步、可解释）vs 环境空间的欧氏捷径（少步、出流形）"——CoT 的"绕路"不是冗余，而是贴弯曲流形走的测地线本征形状（§2.1.1 引理：最短路径 ≠ 直线）。

#### 3.7.1 与 Loop Transformer / DEQ 的关系（参考）

本节"结论 = 变换链不动点、CoT = 算子轨迹"与近年**循环 Transformer（Loop Transformer）**与**深度平衡模型（DEQ）**高度同构，可作形式化参考锚点。

**Loop Transformer 的近亲关系。** Loop Transformer 把同一段层反复循环 $Z^{(k+1)}=F_\theta(Z^{(k)};x)$，其关键结果（Yang et al., ICLR 2024 "Loop Transformers are Universal In-Context Learners"）：当 $F_\theta$ 为「线性自注意力 + ReLU」时，循环逐次逼近一个不动点，且每一步等价于一步迭代算法（如线性回归的牛顿法/梯度下降），故**循环次数 $L$ 是算法迭代步数、不是层数**。与本框架的对应：

| 本框架（§3.5 / §3.7） | Loop Transformer |
|---|---|
| 状态依赖算子 $\Psi_h(Z)$，$Z'=\Psi_h(Z)$ | 循环层 $F_\theta(Z;x)$ |
| CoT 轨迹 $Z^{(0)}\to\cdots\to Z^{(N)}$ | 循环 $Z^{(0)}\to\cdots\to Z^{(L)}$ |
| 结论 = 不动点（$h_{\text{change}}\to0$ 时 $\Psi_h\approx id$） | 循环收敛到 $Z^*$，从 $Z^*$ 读出 |
| CoT 步数 $N$（串行深度） | 循环次数 $L$（= 算法迭代步数） |

共同主张：**推理/计算不是一次性前向映射，而是在表征空间里把同一算子迭代到不动点**。Lean 里证的 `stabilized_is_fixed_point` 正是 Loop Transformer 已用定理证出的"循环 = 迭代算法"的弱化版。

**DEQ 隐式微分：把表达力与串行深度解耦。** Deep Equilibrium Model（Bai et al., NeurIPS 2019）给出不动点反传的隐式公式。设不动点 $Z^*=\Psi_h(Z^*)$（$h$ 已收敛），标量损失 $\ell$ 依赖 $Z^*$，则

$$\nabla_\theta \ell = \left(\frac{\partial \Psi_h}{\partial \theta}\right)^{\top}\left(I - \frac{\partial \Psi_h}{\partial Z}\Big|_{Z^*}\right)^{-T}\nabla_{Z^*}\ell. \tag{25}$$

其中伴随量 $g^*=\left(I-\frac{\partial \Psi_h}{\partial Z}\big|_{Z^*}\right)^{-T}\nabla_{Z^*}\ell$ 由线性不动点迭代求出，而非展开 $N$ 步：

$$g^{(k+1)} = \left(\frac{\partial \Psi_h}{\partial Z}\Big|_{Z^*}\right)^{\top} g^{(k)} + \nabla_{Z^*}\ell, \tag{26}$$

当谱半径 $\rho\!\left(\frac{\partial \Psi_h}{\partial Z}\big|_{Z^*}\right)<1$（即前向收缩条件，同一条件保证不动点存在且唯一）时收敛。

**意义**：反传不必展开 $O(N)$ 步串行 rollout，只需求一个伴随线性不动点——把"表达力（$N$ 步迭代）"与"反传串行深度"解耦。§3.7 的停止正则 $\mathcal L_{\text{stop}}=\|\Psi_{h_N}(\tilde Z^{(N)})-\tilde Z^{(N)}\|^2$ 正是这个不动点残差；DEQ 视角提示：显式 $N$ 步 rollout 可替换为直接解 $Z^*=\Psi_h(Z^*)$，训练与推理都能绕开逐步反传。

**基于测地整流的重推导。** 式 25 假设 $\mathcal M$ 平坦（$J$ 是环境空间雅可比、$\cdot^\top$ 是欧氏内积的伴随）。按 §2.1.1，$\mathcal M$ 泛型弯曲，隐式微分应在切丛 $T\mathcal M$ 上重述。把算子写成测地流：设 $v_h(Z)=\log_Z(\Psi_h(Z))$ 是 $\Psi_h$ 的测地速度场（从 $Z$ 到 $\Psi_h(Z)$ 的对数映射），则 $\Psi_h(Z)=\exp_Z(v_h(Z))$，且不动点 $Z^*=\Psi_h(Z^*)$ 等价于 $v_h(Z^*)=0$（速度为零 = 不再移动）。

在 $Z^*$ 处线性化：$D\exp_{Z^*}(0)=\mathrm{id}$（切空间上的恒等），故

$$J \;=\; D\Psi_h(Z^*) \;=\; I + \nabla v_h(Z^*),$$

其中 $I$ 是 $T_{Z^*}\mathcal M$ 上的恒等，$\nabla v_h$ 是速度场的协变导数（因 $v_h(Z^*)=0$，Christoffel 项消失，$\nabla v_h=D v_h$）。于是 $I-J=-\nabla v_h(Z^*)$，式 25 的隐式微分重述为

$$\nabla_\theta\ell \;=\; -\big(D_\theta\Psi_h(Z^*)\big)^{\dagger}\;\big((\nabla v_h(Z^*))^{\dagger}\big)^{-1}\;\nabla_{Z^*}^{\mathbf G}\ell,$$

其中 $\nabla_{Z^*}^{\mathbf G}\ell=\mathbf G(Z^*)^{-1}\frac{\partial\ell}{\partial Z}\big|_{Z^*}$ 是**黎曼梯度**（用解码器拉回度量 $\mathbf G=J_D^\top J_D$ 把环境梯度提升到切空间），$\dagger$ 是**度量伴随**（对自同态 $T\to T$：$A^\dagger=\mathbf G^{-1}A^\top \mathbf G$；对 $D_\theta\Psi_h:\mathbb R^p\to T$：$B^\dagger=B^\top \mathbf G$；均非欧氏转置）。收缩条件 $\rho(J)<1$ 要求 $\nabla v_h(Z^*)$ 的特征值落在 $(-2,0)$：负定（收缩）且大于 $-2$（不过冲、不振荡）。

**含义**：测地整流下，隐式微分的关键量从"算子雅可比的逆 $(I-J)^{-1}$"变成"速度场协变导数的伴随逆 $\big((\nabla v_h)^{\dagger}\big)^{-1}$"——后者正是 flow matching 所学的 $v_\theta$ 在不动点处的切线性化。这把 Loop Transformer 的算子不动点与 §4.1.5 的整流流统一到同一对象：$v_\theta$ 的稳定零点。欧氏情形是 $\mathcal M$ 平坦（$\mathbf G=I$、$\nabla=\partial$、$\dagger=\top$）时的退化，式 25 是其特例。⚠️ 关键：$(\nabla v_h)^{-1}$ 必须取**度量伴随**后再作逆，不可省略 $\dagger$。仅当 $v_h$ 是（局部）梯度场（$dv_h^\flat=0$，即 $\nabla v_h$ 自伴）时 $(\nabla v_h)^{\dagger}=\nabla v_h$，二者才相等；一般测地速度场非梯度，伴随不可省。欧氏退化时上式退化为式 25 的 $(\partial_\theta\Psi_h)^\top(I-J)^{-\top}\nabla_Z\ell$。

**可借用的三点结论。**

1. **循环次数 = 算法迭代步数**（Yang et al. 2024）升级 §4.3(a) 的串行深度判据：$N$ 不是该压缩的延迟，而是**表达力资源**——每多一步 ≈ 多一步迭代求解器，能解的算法类别更大；故 CoT 步数应自适应分配（对应 Universal Transformer 的 adaptive halting，Dehghani et al. 2019）。
2. **in-context learning = 迭代求解器**（Giannou et al. 2023; Akyürek et al. 2022）为"$\Psi_h$ 反复复合可实现数值/符号运算"提供可表达性下界。
3. **普适 in-context learner 的证明模板**（Yang et al. 2024）可迁移到"状态依赖算子迭代"的一般情形。

**一处关键差异（勿过度类比）**：Loop Transformer 权重固定、算子固定，程序写在权重里、只朝静态不动点走；本框架的 $\Psi_h$ 是输入依赖、可跨步演化（$h^{(i)}$ 自推断），不动点是"以算子 $h$ 为条件的"，更接近 Universal Transformer + 状态依赖算子。即 **Loop Transformer 是"固定算子迭代到不动点"的特例，本框架是"状态依赖算子迭代到不动点"的一般化**。

#### 3.7.2 可解释最短流的算法族

§3.7 末的"可解释 = 保持在可解码流形 $\mathcal M$ 上"给出一个可操作的问题：**给定端点 $z_0,z_1$，找一条路径，使其上的点尽量可解码（$c(z_t)=\max_v p_\theta(v\mid z_t)$ 高），且总流长尽量短**。这是带纤维约束的最短路径，不是自由测地线（自由测地线即 $\lambda=0$ 的解，落在纤维外、不可解释）。三族现成算法：

1. **离散化 → 图最短路径（Dijkstra / A\* / beam search）**。把"可解释点"离散成 token 序列：节点 $=$ 文本 $t$（代表点 $z_t=E(t)$），边权 $=$ 相邻锚点间流长 $d(z_{t_i},z_{t_{i+1}})$。最短可解释路径 $=$ 该图最短路径。现成实现即 ToT / GoT / MCTS（AlphaProof 式）——C 类显式 CoT 的搜索视角，也是 §2.6 MDL（"最短描述 $=$ 最短路径"）的落地。
2. **投影 / 锚定流（交替投影 + decode-reencode）**。流走一步、再投影回纤维 $z\leftarrow E(g(z))$，反复。即 §3.7 的 $\mathcal L_{\text{audit}}$ 在推理时落地，本质是 retraction（收缩到约束子流形）。现成工具：交替投影（Dykstra）、projected flow、confidence guidance（对低 $c(z_t)$ 施斥力）。
3. **加权测地线 → Eikonal / Fast Marching Method**。把"不可解释区"编码进度量 $\tilde g(z)=w(z)\,g(z)$，$w(z)$ 在低置信区取大。$\tilde g$ 下的测地线自动贴可解释区走。现成算法即 Fast Marching（Sethian）：解 Eikonal 方程 $|\nabla u|_{\tilde g}=1$、沿 $\nabla u$ 回溯。

**三者合一的推荐配方（两段式）**：先离散搜骨架（A\*/beam 得锚点序列 $t_0,\ldots,t_N$），再连续填流（相邻锚点间 Riemannian flow 或 decode-reencode 锚定流），目标

$$\min_{\{t_i\},\gamma} \sum_i d(z_{t_i}, z_{t_{i+1}}) \;+\; \lambda\sum_i \big(\text{off-fiber penalty}\big).$$

其中 $\lambda$ 即 $h$ 的**读/改分量旋钮**：$\lambda\to\infty$ 强制每步贴纤维（可解释、绕路），$\lambda\to0$ 退化为自由测地线（短、出流形）。"最短测地流不一定可解释"在形式上即 $\lambda=0$ 的解落在纤维外，故必须 $\lambda>0$。现成单族算法都只覆盖一段：① 有离散骨架无连续流、② 简单但投影破坏流结构、③ 连续但需可微 $w$；合一封装暂无，最接近的是 Riemannian Flow Matching + confidence guidance。

#### 3.7.3 并行扫描收缩算子（PSCO）：算子迭代的 GPU 加速（备选）

§3.7.1 说 Loop Transformer 是「固定算子迭代到不动点」的特例、本框架是「状态依赖算子迭代到不动点」的一般化。但 §3.7.1 的 DEQ 只把**反传内存**降到 $O(1)$，前向仍要迭代 $O(N)$ 步到不动点；§4.1.5 的 reflow 能蒸馏到 $O(1)$ 步，却丢掉自适应深度与可解释性。本小节给出一个备选实现 PSCO（Parallel-Scan Contractive Operator）：把前向串行深度从 $O(N)$ 压到 $O(\log N)$，同时保留状态依赖算子与自适应深度。它复用 §2.6/§4.3 的「并行扫描」原语与 §3.7.1 的测地线性化，不引入新硬件假设。

**算子拆分。** 把状态依赖算子写成不动点方向上的增量形式：

$$\Psi_h(Z) = Z + \Delta_h(Z),\qquad \Delta_h(Z) = A_h Z + b_h + r_h(Z).$$

- $A_h Z + b_h$ 是**线性骨架**，取 §3.7.1 不动点处的线性化 $J = I + \nabla v_h(Z^*)$，即 $A_h=\nabla v_h(Z^*)$、$b_h$ 吸收常数项——负责迭代收敛的「渐近段」；
- $r_h(Z)$ 是**非线性残差**，负责「瞬态段」里线性化失效的大跳变。

$h$ 仍由网络自推断（§3.5），故 $A_h,b_h$ 随输入变化，状态依赖性保留。

**线性骨架 → 一阶线性递推。** 令 $\tilde A_h = I + A_h$。渐近段（$r_h\approx 0$）退化为线性递推

$$Z^{(k+1)} = \tilde A_h Z^{(k)} + b_h,\qquad Z^{(k)}\in\mathbb R^d.$$

闭式解：

$$Z^{(k)} = \tilde A_h^k Z^{(0)} + \sum_{j=0}^{k-1}\tilde A_h^{\,k-1-j}\,b_h.$$

**并行扫描（associative scan）。** 上式是「仿射变换幺半群」上的前缀和。定义二元结合算子

$$(M_1,u_1)\circ(M_2,u_2)=\big(M_1 M_2,\ M_1 u_2 + u_1\big),$$

初始元素取 $(\tilde A_h,\,b_h)$。对 $N$ 个相同元素做 Blelloch 前缀扫描，一次得到全部前缀 $Z^{(1)},\dots,Z^{(N)}$：工作量 $O(N)$、**串行深度 $O(\log N)$**——这就是 Mamba/S4 训练快的同一原语（对应 §4.3(a) 的串行深度判据）。

**低秩/对角约束（保 $O(Nd)$ 工作量）。** 若 $\tilde A_h$ 是稠密 $d\times d$，幺半群乘法 $M_1M_2$ 是 $O(d^3)$。要保留线性工作量，取对角 $\tilde A_h=\operatorname{diag}(\tilde a_h)$（SSM 风格）或秩一 $\tilde A_h=I+u_h v_h^\top$（矩阵幂走 Woodbury 闭式）。二者都退化为 $O(Nd)$ 逐元素扫描。

**收缩条件（数值稳定性）。** 扫描收敛要求 $\rho(\tilde A_h)<1$，正是 §3.7.1 的收缩条件（$\nabla v_h$ 特征值落在 $(-2,0)$）。训练加可微谱正则钳住：

$$\mathcal L_{\text{spec}}=\operatorname{relu}\big(\|\tilde A_h\|_2-(1-\gamma)\big)^2,\qquad \gamma\in(0,1).$$

**自适应深度（早停免费）。** 扫描同时物化整条轨迹 $Z^{(0..N)}$，停止索引只是一次并行 argmin：

$$\text{stop}=\min\big\{k:\ \|Z^{(k+1)}-Z^{(k)}\|<\epsilon\big\}.$$

$N$ 只是扫描上限：简单样本早停、难题跑满，二者 GPU 深度都是 $O(\log N_{\max})$，不因停得早而更慢（对比 Loop Transformer 固定 $L$ 步的浪费）。

**训练（反传）。** 关联扫描的反向同样是 $O(\log N)$（Mamba 同款），训练串行深度 $O(\log N)$ 而非 BPTT 的 $O(N)$；只关心不动点时改用 DEQ 隐式微分（式 25/26），只存 $Z^*$、$O(1)$ 内存。两段式：瞬态段 $m$ 步显式反传 + 渐近段 DEQ 隐式微分。

**伪代码。**

```text
# ---- 前向：状态依赖算子 + 并行扫描 ----
def psi_h(Z, h):                     # 状态依赖算子 Ψ_h
    Ah, bh = proj_A(h), proj_b(h)    # h -> 线性骨架参数（对角/低秩）
    return Z + Ah @ Z + bh + r_h(Z)  # 线性骨架 + 非线性残差

def scan_linear(Z0, Ah, bh, N):      # 仿射幺半群上的并行前缀扫描
    # 元素 (M,u)；组合 (M1,u1)∘(M2,u2) = (M1 M2, M1 u2 + u1)
    # Blelloch 上下两趟，深度 O(log N)，返回 Zs[k] = Z^(k), k=1..N
    ...

def forward(Z0, h, N, eps, m):
    Z = Z0
    for _ in range(m):               # 瞬态段：少量全非线性步
        Z = psi_h(Z, h)
    Zs = scan_linear(Z, Ah, bh, N)   # 渐近段：并行扫描物化全轨迹
    resid = (Zs[1:] - Zs[:-1]).norm(dim=-1)     # 逐步残差
    stop = int(resid.lt(eps).long().argmax()) if resid.lt(eps).any() else N
    return Zs[stop], stop            # 不动点 + 自适应用到的深度

# ---- 训练：两条反传路径 ----
# 路径A：scan 反向（关联扫描 reverse），O(log N) 深度
# 路径B：只存 Z*，解伴随线性不动点（式 25/26），O(1) 内存（DEQ）
# 谱正则：L_spec = relu(||Ah_tilde||_2 - (1-gamma))^2  钳住收缩
```

**PyTorch 落地要点（`model/scan.py` 多后端分发）。** §3.5 的 $\Psi_h$ 在 `model/operator.py` 的 `PsiLayer` 中实现为「线性骨架 + 残差」算子迭代层；其**渐近段**的仿射幺半群前缀扫描统一走 `model/scan.diagonal_scan`，由配置 `cfg.scan_backend`（`model/config.py`）选择内核。谱夹层 $a\in(\delta,1-\gamma)$ 由 `make_contractive_a` 在扫描前施加，所有后端共享同一数学契约（`lean-math/Reasoning/Affine.lean` 证「递推 = 前缀扫描」，与用哪个内核无关）。按序列长度 / 硬件可选三档：

1. **纯 PyTorch log-depth 扫描**（`backend="torch"`）：`psco.associative_scan` 手写 Hillis-Steele 两趟，零新依赖，CPU+GPU 通用参考；`dim` 小、短序列下完全够用。
2. **`fla` Triton 融合扫描**（`backend="fla"`）：`fla.ops.hgrn.fused_recurrent_hgrn`，令 $g=\log a,\ x=b$ 精确还原 $o=\exp(g)\odot o+x$，是对角递推最干净的同构核；需 `pyproject.toml` 的 `fla` extra（拉 triton），仅 CUDA。
3. **`mamba_ssm` 选择性扫描**（`backend="mamba"`）：`mamba_ssm.selective_scan`，用 $A=-1,\ \Delta=-\log a,\ u=b/\Delta$ 编码精确还原（谱夹层上界 $a\le 1-\gamma$ 保证 $\Delta>0$，故 $b/\Delta$ 除法安全）；需 `mamba` extra，仅 CUDA。

**`scan_backend` 默认行为（`"auto"`，生产默认）。** 无 CUDA 时恒解析为 `torch`（第 1 档 CPU 冒烟零新依赖、永不触碰 fla/mamba）；有 CUDA 时依次尝试 `fla → mamba`，取**首个通过进程内自检**者，两者都不可用则回退 `torch`。每个非 torch 后端在进程内首次使用时跑一次自检（与 `torch` 参考数值对照，`atol=rtol=1e-4`），导入失败 / 运行抛错 / 数值不匹配则自动禁用并回退，防止库版本漂移或形状传错导致静默错误。显式指定 `"fla"` / `"mamba"` 时若自检未过同样回退 `torch` 并告警；`model.scan.resolved_backend()` 可在不执行扫描的情况下查询实际生效后端。fla/mamba 为懒加载且被 `torch.cuda.is_available()` 守卫，故默认依赖闭包保持纯净——只装 `cpu` extra 也能跑通冒烟。

三个工程注意点：(i) **内存**——扫描物化 $O(N)$ 前缀激活，若只出不冻点走 DEQ 路径（$O(1)$），否则对扫描段用 `torch.utils.checkpoint` 重计算；(ii) **精度**——线性骨架 $A_h$ 与 §2.6 的数值精度量化正交，可单独降到 FP8 而不破坏 $Z$ 的连续语义（§2.6 契约）；(iii) **梯度**——对角 $\tilde A_h$ 的扫描是可微的逐元素乘加，`torch.compile` 能自动反向，无需手写 Triton 反传。

**串行深度对比（收束）。**

| 方案 | 前向 | 反传 | 内存 | 自适应深度 | 状态依赖算子 |
|---|---|---|---|---|---|
| Loop Transformer | $O(L)$ | $O(L)$ | $O(L)$ | ✗ | ✗ |
| DEQ | $O(N)$ 解不动点 | 隐式解 | $O(1)$ | ✗ | ✗ |
| Rectified Flow 蒸馏 | $O(1)$ | $O(1)$ | $O(1)$ | ✗ | ✓（折进 $v_\theta$） |
| **PSCO（本方案）** | $O(\log N+m)$ | $O(\log N)$ 或 $O(1)$ | $O(1)$（DEQ 路径） | **✓ 免费** | **✓** |

PSCO 不替代 reflow，而是给 reflow 提供一个**有据可依、能自适应深度的 teacher**；两者共用 $\nabla v_h(Z^*)$ 这一同一对象（§3.7.1）。

**反塌缩机制。** 收缩算子天然把一切拉向同一个吸引子，故 PSCO 的塌缩风险比普通 Transformer 更需显式设防。要分两种塌缩：

| 塌缩类型 | 表现 | 根因 |
|---|---|---|
| 表征塌缩 | 所有输入收敛到同一不动点 $Z^*$ | 强收缩 $\tilde A_h\to0$ 把轨迹一步拉到共享的 $b_h$，输入信息被抹掉（防线见 §2.2.3–2.2.4） |
| 模态坍缩 | 某模态被另一模态/共享表征吞并 | 对齐目标单侧收敛、交叉掩码缺位（防线见 §3.4） |
| 算子塌缩 | $\Psi_h\to\mathrm{id}$（$\tilde A_h\to1$）或常值映射 | 模型学到「不做计算 / 恒等」的最省力解 |

五道防线（五道均已落码：前三道在 [`psco.py`](file:///home/simon-ma/JEPA/model/psco.py) / [`operator.py`](file:///home/simon-ma/JEPA/model/operator.py)，后两道本次补入 [`losses.py`](file:///home/simon-ma/JEPA/training/losses.py) / [`operator.py`](file:///home/simon-ma/JEPA/model/operator.py)）：

1. **谱夹层（spectral sandwich）** 逐维 $\delta<\tilde a_{h,i}<1-\gamma$（等价于 $\rho(\tilde A_h)<1-\gamma$ 且 $\min_i\tilde a_{h,i}>\delta$）：上界保收敛（§3.7.1 收缩条件），下界 $\delta$ 封死「$\tilde A_h\to0$ 一步塌成一点」这条最阴的路径——只给上界时模型会学 $\tilde A_h\to0$，一步把所有 $Z$ 拉到共享 $b_h$，轨迹不再区分输入。参数化取 $\tilde A_h=\operatorname{diag}\big(\delta+(1-\gamma-\delta)\,\sigma(h)\big)$，逐维钳进 $(\delta,1-\gamma)$。
2. **不动点读出头锚定**：$Z^*$ 必须能预测任务目标 $\mathcal L_{\text{readout}}=\|r(Z^*)-\tilde Z_y\|^2$（$r$ 为读出头）。塌成常数就预测不了，梯度把 $Z^*$ 重新推开。对应 §3.8 的预测目标与 §3.7 的 $\mathcal L_{\text{consist}}$。
3. **方差正则**：对 $Z^*$ 每维标准差设下限 $\mathcal L_{\text{var}}=\mathrm{relu}(1-\sigma_j)$（同 §2.2.4(b) 式 (36)），防维度塌缩。
4. **$h$ 的信息量约束**：$a_h,b_h,g$ 由 $h$ 自推断；若 $h$ 网络塌缩（所有输入同一 $h$），算子退化为常值映射。落地为对 $h\in\mathbb R^{B\times d}$ 的 VICReg「方差 + 协方差」正则（与 §2.2.4(b)(c) 同源，作用于隐含模式而非 token）：$$\mathcal L_{h\text{-var}}=\mathbb E_j\big[\mathrm{relu}(1-\sigma_j^h)\big],\qquad \mathcal L_{h\text{-cov}}=\tfrac1d\sum_{i\neq j}(C^h)_{ij}^2,$$ 其中 $\sigma_j^h$、$C^h$ 为 $h$ 在 batch 维的边际标准差与协方差。方差下界封死「$h$→常数」，协方差封死「$h$→低秩子空间」，二者合起来强制 $h$ 随输入变化。见 [`losses.py`](file:///home/simon-ma/JEPA/training/losses.py) `psi_h_var`/`psi_h_cov`（`psi_h_var_weight`/`psi_h_cov_weight`，纯正则 `psi_reg` 门控、S1/S2 全权重）。
5. **轨迹非平凡性**：扫描物化整条轨迹，加「首步位移」下限惩罚，防算子第一步就跳到不动点（瞬态段 $m$ 步被跳过、非线性残差 $r_h$ 失去梯度）。落地为对瞬态段第 1 步位移的 hinge：$$\mathcal L_{\text{nontriv}}=\mathrm{relu}\big(\varepsilon-\|\text{gg}\odot(\tilde A_h Z+b_h)\|\big),$$ 其中 $\tilde A_h=\operatorname{diag}(a_h-1)$、位移为 $z_1-z_0$ 的 batch×位置均值。见 [`operator.py`](file:///home/simon-ma/JEPA/model/operator.py) `PsiLayer.first_step_disp` 与 [`losses.py`](file:///home/simon-ma/JEPA/training/losses.py) `psi_nontriv`（`psi_nontriv_weight`/`psi_nontriv_eps`，改端 `psi_change` 门控）。**〔设计断言〕** 阈值 $\varepsilon$ 依赖 $d$ 与初始化，须实测标定。

一句话：**塌缩本质是「算子失去输入依赖性」——$\tilde A_h\to0$ 强收缩抹信息，或 $b_h$ 退成常数共享吸引子。谱夹层管 $\tilde A_h$ 的健康区间，读出头锚定强制 $Z^*$ 携带输入信息，方差正则管维度分布，三者合起来保证不动点不塌成一点。**

**文字 → 算子 vs 描述：与 PSCO 的对应。** §3.5 命题 7 说文字的两面性由自推断的 $h$ 决定，本节把这条接到 PSCO 的算子参数上。文字 $T$ 经 $H$ 提升为 $h=(h_{\text{read}},h_{\text{change}})$，改分量 $h_{\text{change}}$ 直接门控算子的非平凡部分：

$$\Psi_h(Z) = Z + g_{\text{change}}\odot\big(A_h Z + b_h + r_h(Z)\big),\qquad g_{\text{change}}=\sigma(W_{\text{ch}}h)\in(0,1)^d.$$

- 描述端（$h_{\text{change}}\to0$）：$g_{\text{change}}\to0$，$\Psi_h\approx\mathrm{id}$，文字是状态投影 $T_d=g(Z)$；
- 算子端（$h_{\text{change}}\approx1$）：$g_{\text{change}}\approx1$，$\Psi_h$ 非平凡，文字是 $\Omega$ 里的一个变换 $Z'=\Psi_h(Z)$。

于是「算子性 = $g_{\text{change}}$ 偏离 0 的程度」，与 §3.7 的停止条件 $h_{\text{change}}\to0$ 天然对齐：改分量归零 ⟺ 变换完成 ⟺ 读出结论。

**算子空间 $\Omega$ 的具体定义。** 取 $Z\in\mathbb R^d$（$d$ 为表征维数），算子空间是「对角收缩仿射 + 非线性残差」这一族映射：

$$\Omega = \Big\{\ \Psi_h:\ \Psi_h(Z)=Z+g_{\text{change}}\odot\big(\operatorname{diag}(a_h)\,Z + b_h + r_h(Z)\big)\ \Big|\ a_h\in(\delta-1,-\gamma)^d,\ b_h\in\mathbb R^d,\ h\in\mathcal H\ \Big\}.$$

- $a_h\in(\delta-1,-\gamma)^d$ 是对角收缩**增量**（对应谱夹层 $\tilde A_h=I+\operatorname{diag}(a_h)\in(\delta,1-\gamma)^d$，见上文），$\rho\big(I+\operatorname{diag}(a_h)\big)<1$ 保证收敛；
- **半群结构**：收缩映射的复合仍是收缩映射（Banach 不动点定理），故 $\Psi_{h_2}\circ\Psi_{h_1}$ 仍收敛到不动点——复杂推理 = 生成元复合（§3.5 的 $\Psi(Z,\omega_2\circ\omega_1)=\Psi(\Psi(Z,\omega_1),\omega_2)$）。注意该复合一般不再具有 $\Omega$ 的对角仿射参数形式，PSCO 以「逐段扫描 + 换 $h$」实现复合，而非字面代入 $\Omega$ 的解析式；
- 描述是 $\Omega$ 的**单位元邻域**：$g_{\text{change}}\to0$ 时 $\Psi_h\to\mathrm{id}\in\Omega$——「描述 ⊂ 算子」是同一套退化结构，与 §3.8「重建是预测的特例」同构：描述是算子的特例，算子是一般情形。

**文字 → $\Omega$ 的伪代码。**

```text
def text_to_operator(ids, H, W_ch, proj_a, proj_b, r):
    h = H(ids)                               # 隐含模式（自推断，无需标签）
    g_change = sigmoid(W_ch @ h)             # 改分量门控 ∈ (0,1)^d
    a_tilde = delta + (1 - gamma - delta) * sigmoid(proj_a(h))  # 全线性图对角 ∈ (δ,1-γ)
    a = a_tilde - 1                                          # 增量对角 ∈ (δ-1,-γ) ⊂ (-1,0)
    b = proj_b(h)                            # 偏移
    def psi(Z):
        return Z + g_change * (a * Z + b + r(Z))   # 描述端 g_change→0 退化为 id
    return psi, g_change                     # psi ∈ Ω；g_change 即「算子性」强度
```

**与 Universal Transformer 自适应停机的区别与借鉴。** Universal Transformer（Dehghani et al. 2019）配 ACT 的自适应停机是**学习驱动、串行判定**：每步用小网络算 per-position 停机概率 $p_t$，累计超过阈值才停，并用 ponder cost 惩罚总步数。PSCO 的早停是**残差驱动、事后判定**：扫描已把整条轨迹 $Z^{(0..N)}$ 物化，停机只是对已算好的轨迹做一次并行 argmin（见上文「自适应深度」）。

| 维度 | ACT | Universal Transformer | PonderNet | PSCO |
|---|---|---|---|---|
| 核心机制 | 累计停机概率 + 剩余质量加权 | 共享 block + per-position 停机 | 几何分布停 + KL 先验 | 收缩算子 + 并行扫描 |
| 串行深度 | $O(N)$ | $O(N)$ | $O(N)$ | $O(\log N+m)$ |
| 停机信号 | 学习 $p_t$（标量） | 学习 $p_t$（per-position） | 学习 $\lambda_n$ | 残差阈值（零参数） |
| 停机语义 | 计算预算耗尽 | 计算预算耗尽 | 先验分布匹配 | 不动点收敛（有保证） |
| 收敛保证 | ✗ | ✗ | ✗ | ✓（Banach 收缩） |
| 算子性质 | 固定权重 | 固定权重 | 固定权重 | 输入依赖 $\Psi_h$ |
| 早停成本 | 串行等 $p_t$ | 串行等 $p_t$ | 串行等 $\lambda_n$ | 免费（轨迹已物化） |
| 训练/内存 | 有偏梯度，$O(N)$ | 有偏梯度，$O(N)$ | KL 正则，$O(N)$ | scan 反传 / DEQ，$O(1)$ |
| 实现复杂度 | 低 | 中 | 中 | 高 |

**各取所长（三点嫁接）。**

1. **ACT → ponder cost / 深度正则**：显式惩罚 stop 分布，防 PSCO 学成「永远跑满 $N$」或「永远一步停」的退化，加 $\mathcal L_{\text{ponder}}=\mathbb E[\text{stop}]$。
2. **PonderNet → 概率加权 + KL 先验**：它的 $\hat Z=\sum_n p_n Z^{(n)}$（按停机概率加权）与「KL 到几何先验」给出**低方差、无偏**的深度正则，比 ACT 的有偏估计干净。PSCO 的软停机掩码应照这个做（$\hat Z=\sum_n\sigma_n Z^{(n)}$，$\sigma_n$ 为软停机概率），而非 ACT 的剩余质量 hack。
3. **Universal Transformer → per-position/per-dim**：把「每位置独立停」向量化成 PSCO 的「每维独立收缩」——对角化 $a_h$ 天然支持，这是三者中唯一能和 PSCO 无缝对接的粒度。

PSCO 相对三者独有、学不来的：**早停免费**（扫描物化轨迹，无需串行等停机概率）、**停机语义统一**（残差归零 = 改分量归零，而非外挂网络）、**$O(\log N)$ 深度**与**收敛保证**。代价是**实现复杂度最高**与**线性化假设**（渐近段需收缩）。

**备选方案与实验判据。** 本小节把自适应深度的四条路线一并列为备选：ACT、Universal Transformer、PonderNet、PSCO。四者不是替代而是互补——**停机策略（借 ACT/PonderNet/UT）、收敛保证（PSCO）、$O(\log N)$ 深度（PSCO）可以合体**。但要诚实：目前所有结论都来自机制分析与 [`psco.py`](file:///home/simon-ma/JEPA/model/psco.py) 的线性骨架原型，**哪一个在真实多模态 JEPA 任务上更好，只能靠具体实验判定**，本小节不作先验取舍。

#### 3.7.4 选择性扫描（mamba_ssm）后端的谱夹层契约：连续 SSM → ZOH 离散化

**动机（换主干 SSM 实现前的门禁）。** 主干 [`SSMBlock`](file:///home/simon-ma/JEPA/model/encoder.py) 当前用**手写对角递推** $z=a\odot z+b$，收缩系数 $a\in(\delta,1-\gamma)$ 由 `make_contractive_a` 直接钳位（§3.7.3 防线 1），扫描走 `psco.associative_scan`（纯 torch Hillis-Steele）。这**不是真 Mamba**——没有输入依赖的选择性扫描。规模化档（0.3B–7B）应换成 `mamba_ssm.selective_scan`（GPU 融合核，硬件利用率显著更高），但只能**换内部实现**：层混合（attn + ssm）、对外接口 $x\to Z$、张量形状均不变。按 AGENTS 规则，换实现属于模型改进，必须先证明新离散化仍满足同一谱夹层契约，才允许落码。本节与 [Lean 形式化](file:///home/simon-ma/JEPA/lean-math/LeanMath/Reasoning/SelectiveScanSpectral.lean) 给出该证明。

> 与 §3.7.3 已落地的 `scan_backend="mamba"` 区分：那是 **Ψ 算子渐近段**的扫描后端（[`model/scan.py`](file:///home/simon-ma/JEPA/model/scan.py)），那里 $a$ 已被 `make_contractive_a` 预先钳进 $(\delta,1-\gamma)$，再用 $A=-1,\ \Delta=-\log a,\ u=b/\Delta$ **重编码**进 mamba 形式——因 $a<1\Rightarrow\Delta>0$，除法安全，是精确等价（§3.7.3 末「PyTorch 落地要点」）。本节则针对**主干 `SSMBlock`**：让 $A,\Delta$ 直接被学习 / 输入依赖（真 Mamba 语义），需证明由此产生的 $\bar A$ 仍被夹进谱夹层。二者数学同根（都是对角 ZOH），但前提强弱不同。

**连续→离散桥接（ZOH）。** 连续 SSM（Mamba2 约定）：

$$\frac{dx}{dt}=A\,x+B\,u,\qquad A=\mathrm{diag}(A_i),\ A_i<0\ \text{（参数化 } A=-\exp(A_{\log})\text{ 保证 }A<0\text{）},$$

零阶保持（ZOH）离散化，输入依赖步长 $\Delta_i>0$（`softplus` 后 clip 到 $[\Delta_{\min},\Delta_{\max}]$）：

$$\bar A_i=\exp(\Delta_i\,A_i),\qquad \bar B_i=\Delta_i\,B_i.$$

**命题 0（ZOH 自动落 $(0,1)$，连续→离散桥接）。** $A_i<0,\ \Delta_i>0\Rightarrow 0<\bar A_i=\exp(\Delta_i A_i)<1$。
- **上界** $\bar A_i<1$ 只说明单个系数严格小于 1；对时变选择性扫描，若没有一致的 $\bar A_i\le1-\gamma<1$，前缀积仍可能不趋于 0。因此“一致收敛契约自动满足”不成立；命题 2 的统一上界才是齐次前缀积收敛所需条件。
- **下界** $\bar A_i>0$：$\bar A$ 不一步到 $0$，**非单步塌缩**（对比谱夹层下界 $\delta$ 的语义）。

与 §3.16 `LiquidTransient` 同构：那里液态系数 $\alpha=\exp(-\Delta t/\tau)\in(0,1)$，这里 $\bar A=\exp(\Delta A)\in(0,1)$——都是「连续参数经 $\exp$ 离散化自动落 $(0,1)$」。Lean：`zohCoeff_in_unit_interval`（类比 `LiquidTransient.contractionCoeff_in_unit_interval`）。

**命题 1（有界区间内选界落谱夹层）。** 给定 $\Delta_i\in[\Delta_{\min},\Delta_{\max}]$（$\Delta_{\min}>0$）、$A_i\in[A_{\min},A_{\max}]$（$A_{\max}<0$），函数 $f(\Delta,A)=\Delta\,A$ 对 $\Delta$ 严格减（$A<0$）、对 $A$ 严格增（$\Delta>0$），故指数的极值在角点交换：

$$\Delta_i A_i\in[\,\Delta_{\max}A_{\min},\ \Delta_{\min}A_{\max}\,]\ \Rightarrow\ \bar A_i\in\big[\,\exp(\Delta_{\max}A_{\min}),\ \exp(\Delta_{\min}A_{\max})\,\big].$$

选 $\delta,\gamma$ 使下界留余量 $\delta<\exp(\Delta_{\max}A_{\min})$、上界留余量 $\exp(\Delta_{\min}A_{\max})<1-\gamma$，则 $\bar A$ 向量满足 `SpectralSandwich.sandwich`（$\forall i,\ \delta<\bar A_i<1$）——上界保收敛、下界 $\delta$ 封死「$\bar A\to0$ 一步把所有 $Z$ 拉到共享 $b$」（§3.7.3 防线 1 的同一根因）。Lean：`zohVec_exp_bounds` / `zohVec_sandwich`。

**命题 2（上界单独足够收敛）。** 若 $\bar A_i\le 1-\gamma$（$0<\gamma\le1$），则 `SpectralSandwich.contracting`（$\rho<1$，齐次前缀积 $\to0$，由 `contracting_implies_iterates_tendsto_zero`）。上界单独即足够收敛（与 §3.7.3 上界语义一致）；下界 $\delta$ 另责反单步塌缩，二者分工不变。Lean：`zohVec_upper_bound_implies_contracting`。

**命题 3（退化等价 + 满射：换实现不丢既有行为）。**
- 当 $\Delta,A$ **输入无关**（退化为常数 $\Delta_0,A_0$）时，$\bar A$ 逐维为同一常数 $c=\exp(\Delta_0 A_0)\in(0,1)$，与手写 `SSMBlock.make_contractive_a` 产生的逐维常数 $a\in(\delta,1-\gamma)$ **数值同构**（都是逐维常数对角递推 $z=c\odot z+b$）。
- 更强地：任意给定手写路径的目标系数 $a\in(0,1)$，都存在 $\Delta_0>0,\ A_0<0$ 使 ZOH 精确还原（取 $A_0=-1,\ \Delta_0=-\log a>0$，因 $a<1\Rightarrow\log a<0$）——**满射性**。

就**单个正标量系数**而言，任意 $a\in(0,1)$ 都可由 ZOH 精确还原，且常数 $(\Delta_0,A_0)$ 给出常数向量。这只证明系数层面的满射与常数退化，不覆盖逐维不同的 $a_i$、$\bar B$、输入依赖和完整 `SSMBlock`，因此不能据此声称“与现状逐字等价”或“不会丢失任何既有行为”。完整后端等价仍需接口、状态初始化、离散化公式和数值路径的逐项验证；层混合与对外接口不变是工程约束，不是这两个 Lean theorem 的结论。

**与手写 `SSMBlock` 的关键工程差异（契约核对与边界）。**

| 维度 | 手写 `SSMBlock`（现状） | mamba_ssm ZOH（拟换） | 契约影响 |
|---|---|---|---|
| 上界 $\bar A_i<1-\gamma$ | `make_contractive_a` **硬钳** $a<1-\gamma$ | $A<0,\Delta>0$ 自动 $\bar A<1$；留 $1-\gamma$ 余量靠 $\|A\|$ 有界 + 软正则 | 上界自动成立，但需防 $\bar A\to1$（算子塌缩为恒等），叠加 $L_{\mathrm{spec}}$ 软兜底 |
| 下界 $\bar A_i>\delta$ | `make_contractive_a` **硬钳** $a>\delta$ | 靠 $\Delta$ 硬 clip 下界 $\Delta_{\min}>0$ + $\|A\|$ 上界 | 若 $\Delta_{\min}$ 选失当或 $\|A\|$ 无界，$\bar A\to0$ 单步塌缩仍可能——**必须**显式设 $\Delta_{\min}$ 并叠加 $L_{\mathrm{spec}}$ |
| 谱正则兜底 | （硬钳已足够，软正则可选） | $L_{\mathrm{spec}}=\mathrm{relu}\big(\|\bar A\|_2-(1-\gamma)\big)^2$（与 §3.7.3 同式）软推上界 | 下界无软正则对应（$\bar A\to0$ 时梯度弱），故下界**只能靠硬 clip**，不能只靠软损失 |

- **$Z$ 连续**：$\bar A=\exp(\Delta A)$ 是 $\Delta,A$ 的连续函数，`selective_scan` 输出对输入连续 ⇒ 不引入语义量化瓶颈（§3.15 契约）。
- **接口不变**：只换 `SSMBlock` 内部扫描核，输入输出张量形状 $[B,L,d_{\text{hidden}}]$ 不变，attn+ssm 层混合、`build_backbone` 调用约定均不动。
- **小 batch 友善**：`selective_scan` 无 batch 维统计依赖，$B=1$ 仍稳定；$\Delta/A$ 参数化无 BatchNorm ⇒ 不依赖大批量统计量，满足小 batch 与增量训练约束。
- **GPU 友善 + 三档同构**：GPU 走 `mamba_ssm` 融合核（CUDA only，`pyproject.toml` 可选 `mamba` extra，懒加载 + `torch.cuda.is_available()` 守卫）；CPU 冒烟恒回退纯 torch 对角递推（与现状同路径，零新依赖），第 1 档纯 CPU 可跑。

**诚实边界。** 下界靠 $\Delta$ 硬 clip（而非直接钳 $\bar A$）是与手写路径的本质差异：若 $|A|$ 无上界（学到 $|A|\to\infty$）或 $\Delta_{\min}$ 设得过小，$\bar A=\exp(\Delta A)\to0$ 仍会触发单步塌缩，而软正则 $L_{\mathrm{spec}}$ 在 $\bar A\to0$ 处梯度弱（$\exp$ 平坦区），拉不回来。因此接入层**必须**：① 显式 clip $\Delta\ge\Delta_{\min}>0$；② 对 $|A|$ 施上界（$A=-\exp(A_{\log})$ 已保证 $A<0$，但 $|A|$ 无上界，需加 $L_{\mathrm{spec}}$ 软推 $\|\bar A\|_2$ 不逼近 0 的另一侧——实际是上界侧；下界侧建议对 $A_{\log}$ 做范围限制或加 $\bar A$ 下界 hinge）。这些是**工程接入时的硬约束**，本节约束已在数学上证明「若界选得对则契约成立」，但「界确实选对」需在接入代码里落实并用 tiny/CPU 冒烟验证 $\bar A$ 的统计分布（$\min_i\bar A_i$ 不逼近 0、$\max_i\bar A_i<1$）。

### 3.8 重建作为预测的特例：统一预测框架

把 §3.7 的"潜空间 vs 表征空间"进一步统一：**重建不是预测的对立面，而是预测的退化特例**——二者是同一预测框架的两端，而非两个范式。

**统一预测框架。** 表征空间的学习目标统一写成：

$$\hat z = P_\phi(c,\ h),\qquad \mathcal L = d\big(\hat z,\ z_y\big). \tag{27}$$

$c=E_\theta(x_c)$ 是上下文表示，$h$ 是自推断的隐含模式（描述/推理倾向），$z_y=E_\xi(x_y)$ 是目标表示，$d$ 是表征空间度量。**不同任务 = 不同的 $(x_c,h,x_y)$ 三元组**：

| 任务 | 上下文 $x_c$ | 隐含模式 $h$ | 目标 $x_y$ |
|---|---|---|---|
| **重建** | $x$（完整） | $h_{\text{desc}}$ | $x$ |
| 掩码补全 | $M(x)$ | $h_{\text{desc}}$ | $x$ |
| 未来预测 | $z_t$ | $h_{\text{desc}}$ | $z_{t+1}$ |
| 推理/变换 | $z_t$ | $h$ | $\Psi_h(z_t)$ |
| 反事实/假设 | 前提 | $h_{hyp}$ | 虚拟后果 |

重建是第一行：上下文 = 完整目标 = 当前状态，且 $h$ 落在描述端。两个退化条件**合起来**才退化为重建：(1) 目标 = 当前自身 $x_y=x$；(2) 描述端 $h=h_{\text{desc}}$。缺一不可——只给 $h=h_{\text{desc}}$ 但目标设 $z_{t+1}$ 是未来预测；目标设 $x$ 但 $h$ 落在改状态端是"按变换回到当前"。

**统一训练目标。** 令 $\mathcal D$ 为"上下文-隐含模式-目标"三元组的采样分布：

$$\mathcal L = \mathbb E_{(x_c,\ h,\ x_y)\sim \mathcal D}\Big[ d\big(P_\phi(c,h),\ z_y\big) \Big]. \tag{28}$$

训练 = **设计 $\mathcal D$ 采样哪些三元组**：只采第一行 → 退化回潜空间/重建路线；采全部五行 → 完整表征空间路线。

**含义。** ① 架构不需二选一——重建是预测框架里"目标=当前、描述端"的一种采样，表征空间**天然包含**重建，而非与之对立；② 潜空间路线的真正问题不是"另一种训练方式"，而是**把特例当全部**（只采第一行，困在"还原已有观测"）；③ 前文各节在统一框架下归位——掩码 JEPA（§2.2）= 第二行、推理/变换（§3.5）= 第四行、反事实（§3.7）= 第五行、防塌缩重建项（§2.2.4）= 把第一行混入训练 batch，它从来不是独立目标，而是同一预测目标的特例采样；④ 从重建走向表征空间，不是换架构，而是**扩大 $\mathcal D$ 的采样范围**——把"预测当前"扩成"预测未来/变化/反事实"，正接上 §3.7"反事实能否沉淀，取决于预测目标是否覆盖构造虚拟状态"。

**采样分布 $\mathcal D$ 的设计策略。** 式 28 把训练归结为设计 $\mathcal D$，具体策略如下：

**(1) 任务权重课程 $\alpha_k(t)$。** 五类任务各有采样权重，随步数按难度递进：

| 任务 $k$ | 难度 | 权重趋势 | 数据来源 |
|---|---|---|---|
| 重建 | 最低（特例） | $0.3\to 0.05$（保底锚） | 任意单模态 |
| 掩码补全 | 低 | $0.5\to 0.3$（主体） | 任意单模态 |
| 未来预测 | 中 | $0\to 0.2$（中期引入） | 时序/状态序列 |
| 推理/变换 | 中高 | $0\to 0.25$（中期引入） | 推理-变换对 |
| 反事实 | 最高 | $0\to 0.1$（后期引入） | 假设-后果对 |

约束 $\sum_k\alpha_k(t)=1$。重建权重**永不归零**——它是"预测的特例锚点"，保留小权重持续提供稳定梯度、防表征塌缩（承接 §2.2.4 的重建防塌缩与 §3.4 的锚定思想）。

**(2) 任务内参数采样。** 每类任务内部还有"难度旋钮"，随课程递增：

- 掩码比例 $m\sim\mathcal U(0.2,0.95)$（§2.2.1，已有）；
- 未来时距 $k$：从 $k=1$ 短程逐步增至 $K_{max}$（长程预测更难）；
- 指令复杂度：从生成元（模糊/变色/移动，§3.5）逐步到组合指令；
- 反事实偏离度：从轻微偏离（近似真实轨迹）逐步到强反事实（虚拟状态）。

**(3) 混合 batch + 锚定。** 每步按 $\alpha_k(t)$ 采样任务类型，再采该任务样本，同一 batch 混合多任务，让共享 $P_\phi,E_\theta$ 同时学到多种预测能力；重建的低权重持续存在 = 锚定，防止预测任务把表征带向塌缩。

**(4) 数据约束下的优先级。** $\mathcal D$ 受数据可得性限制：重建/掩码无监督任意可得，未来预测需时序，指令需变换对，反事实需假设-后果对（稀缺）。故**先做数据丰富的任务（重建+掩码）打底，再逐步引入数据稀缺的高难度任务**——与 §3.4 的课程投喂同构：先易后难、先多后少。

一句话：**$\mathcal D$ 的设计 = "重建保底锚 + 掩码主体 + 未来/指令/反事实按难度与数据可得性递进引入"，每步按课程权重 $\alpha_k(t)$ 混合采样，重建权重永不归零以锚定表征、防塌缩。**

### 3.9 算子谱系：重建到生成的统一

§3.5 引入算子 $\Psi_h$ 与算子空间 $\Omega$，§3.7.3 把它落地为 PSCO，§3.8 把重建归入预测。本节把三者收束成一条**算子谱系**，并把「重建 / 生成」的区分形式化为「算子是否恒等」。

**状态与算子统一在 $Z$ 内。** 算子 $\Psi$ 不是 $Z$ 之外的独立对象，而是 $Z\to Z$ 的自映射：描述文字是 $Z$ 里的**点**（单位元邻域），指令文字是 $Z$ 上的**变换**，二者同属算子空间 $\Omega$。解码器 $D\in\{R_I,g,R_V,R_A\}$ 只把 $Z$ 渲染回模态，不承载「生成与否」的语义——区分重建/生成的，是**解码前 $Z$ 是否被算子变换过**：

$$\text{重建}\ =\ D\big(\mathrm{id}(Z)\big),\qquad
\text{生成}\ =\ D\big(\Psi(Z,\omega)\big),\quad \Psi\neq\mathrm{id}. \tag{29}$$

$\mathrm{id}$ 是恒等算子（$Z$ 不动，$D(Z)\approx$ 输入）；$\Psi(\cdot,\omega)$ 是非恒等算子（$Z\mapsto Z'$ 是新状态，$D(Z')$ 是输入之外的新东西）。于是「解码器做不做生成」是伪问题——**生成是算子赋予的，不是解码器赋予的**。旧方案里生成 = 离散码上的 Flow（须用量化器把 $Z$ 打成离散 token）；本框架生成 = 连续 $Z$ 上的算子，§3.7 的 $\Psi^{(N)}(Z)$ 全程不离开 $Z$，量化器的码空间角色被算子替代。

**算子空间与半群。** 令表征空间 $Z\subset\mathbb R^{L\times d}$，算子空间是 $Z$ 上的一族自映射，在复合下封闭：

$$\Omega\ =\ \big\{\,\Psi:Z\to Z\,\big\},\qquad
\mathrm{id}\in\Omega,\qquad
\Psi_2\circ\Psi_1\in\Omega\ \ (\text{半群}). \tag{30}$$

$\mathrm{id}$ 是单位元；$\Psi_2\circ\Psi_1$ 是复合——复杂生成 = 生成元复合（§3.5 的 $\Psi(Z,\omega_2\circ\omega_1)=\Psi(\Psi(Z,\omega_1),\omega_2)$）。

**算子谱系。** 按「偏离恒等的幅度」给 $\Omega$ 分层，得到一条从重建到生成的退化链：

| 层级 | 算子 | 数学形式 | 源码 | 语义 |
|---|---|---|---|---|
| $L_0$ | 恒等 $\mathrm{id}$ | $\mathrm{id}(Z)=Z$ | 直通 $E\to D$（无算子层） | **重建** |
| $L_1$ | 预测 $P_\phi$ | $Z_{\text{ctx}}\mapsto P_\phi(Z_{\text{ctx}})$ | [LatentPredictor](file:///home/simon-ma/JEPA/model/representation.py) | 掩码补全 / 未来预测 |
| $L_2$ | 收缩 $\Psi_h$ | $\Psi_h(Z)=Z+\Delta_h(Z),\ \rho(J)<1$ | [psco.py](file:///home/simon-ma/JEPA/model/psco.py) | 迭代推理 → 不动点 |
| $L_3$ | 一般算子 $\Psi(\cdot,\omega)$ | $\Psi:Z\times\Omega\to Z,\ \omega\in\Omega$ | plan P5 的 $E^{\text{cmd}}$（暂缓） | 任意变换 / 生成 |

> **命题 11（重建是谱系的 $L_0$，生成是 $L_{\ge1}$）**：重建与生成落在同一算子谱系两端——$\Psi=\mathrm{id}$（$L_0$）即重建，$\Psi\neq\mathrm{id}$（$L_{\ge1}$）即生成。二者不是两个范式，而是同一 $\Omega$ 按变换幅度的退化链
>
> $$\mathrm{id}\ \subset\ P_\phi\ \subset\ \Psi_h\ \subset\ \Psi(\cdot,\omega).$$
>
> 每层是上层的特例：$L_0$ 是 $L_1$ 当「上下文 = 目标」时（§3.8 式 27 第一行）；$L_1$ 是 $L_2$ 当门控收缩到单步时（§3.7.3）；$L_2$ 是 $L_3$ 当 $\Omega$ 取「对角收缩仿射 + 残差」子族时（§3.7.3）。

> *(Lean 已验证：`Reasoning/Semigroup.lean` : `generation_iff_not_reconstruction`（重建 ⟺ 恒等）、`generation_iff_moves_some_point`（生成 ⟺ 非恒等 ⟺ 移动某点）；§3.7.3 仿射幺半群见 `Reasoning/Affine.lean`，见 §1.0 对照表。)*

**幅度度量 $g_{\text{change}}$。** 「重建 vs 生成」的二分由连续量 $g_{\text{change}}=\sigma(W_{\text{ch}}h)\in(0,1)^d$（§3.7.3）度量：

$$\Psi_h(Z)\ =\ Z + g_{\text{change}}\odot\big(A_h Z + b_h + r_h(Z)\big). \tag{31}$$

$g_{\text{change}}\to0$ 时 $\Psi_h\to\mathrm{id}$（$L_0$，描述/重建端，$T_d=g(Z)$）；$g_{\text{change}}\to1$ 时 $\Psi_h$ 非平凡（$L_{\ge1}$，推理/生成端，$Z'=\Psi_h(Z)$）。**算子性 = $g_{\text{change}}$ 偏离 0 的程度**，与 §3.7 的停止条件 $h_{\text{change}}\to0\iff$ 变换完成 $\iff$ 读出结论天然对齐。

**推论（量化器可省的算子学表述）。** 量化器的历史作用之一是把连续 $Z$ 打成离散 token 以支撑「离散码上的生成」。当生成被重定义为「连续 $Z$ 上的算子」后，这一作用被 $\Omega$ 的谱系结构整体替代——生成路径 $D\circ\Psi\circ E$ 全程不离开连续 $Z$，无需离散化；量化器剩余的唯一价值（commitment 防塌缩）由 §2.2.3 的 EMA、§2.2.4 的重建与方差、§3.7.3 的谱夹层接管。故在本框架下量化器非必要，AGENTS.md 的「$Z$ 保持连续、不引入语义量化瓶颈」两条硬约束在算子谱系下自然成立。

---

### 3.10 替代结构：Looped Z-Reasoner——把「Z 内 N 步算子复合 / 解码流」折叠为权重共享的不动点回环

> **动机**。§2.10 把 **Z 的生产者**（编码器主干 $E\to Z$）折叠成了权重共享的内部循环；现实中 Loop Transformer / DEQ / MR-Loop（§2.10 已列文献）走的是同一条路。本节处理**正交的另一端**：把 **Z 内的消费者**——推理算子 $\Psi_h$ 的 $N$ 步复合 $\Psi^{(N)}$（§3.5 / §3.7）与解码端流 $v_\psi$ 的 $N$ 步 Euler 积分（§4.1）——折叠为**单一权重共享算子迭代到不动点**，让计算在模型内部沿 $Z$ 产生回环。§3.7.1 已把 Loop Transformer / DEQ 标为 $\Psi_h$ 的参考锚点，§3.7.3 的 PSCO 是它的并行扫描实现，[`psco.py`](file:///home/simon-ma/JEPA/model/psco.py) 已落地线性骨架原型；但它们都停留在**机制描述**，没有像 §2.10 那样给出**收益 / 代价的数学推导 + Lean 机械化**。本节补上这块，并处理 $\Psi_h$ 的**状态依赖性**（$h$ 跨步自推断）这一让 Z 回环区别于编码器回环的核心难点。
>
> **与 §2.10 的关键区别（勿混）**：
> 1. **循环对象不同**：§2.10 循环「输入 $\to Z$」的编码器块 $B_\theta$（样本内权重固定、$h$ 不跨步）；本节循环「$Z\to Z$」的推理算子 $\Psi_h$（$h$ 由网络自推断、可跨步演化）。
> 2. **独有收益不同**：§2.10 权重共享**不减串行深度**（仍是 $T$ 步串行）；本节配合 PSCO 并行扫描可把前向串行深度从 $O(N)$ 压到 $O(\log N)$（§3.10.3 表）——这是 Z 内计算回环相对编码器回环的**独有算力收益**。
> 3. **独有代价不同**：§2.10 的代价是梯度衰减；本节额外付出两个代价：① **收缩约束**——不动点迭代只对收缩算子收敛，膨胀型算子被排除（`expanding_diverges`，§3.10.4）；② **状态依赖破坏不动点**——$h$ 未收敛时不存在 $Z^*=\Psi_h(Z^*)$，无法用 DEQ 隐式微分，$O(1)$ 显存收益丢失（§3.10.4 第 4 条）。
>
> 二者**正交可叠加**：先用 $E_{\text{loop}}$（§2.10）产出 $Z$，再用 $\Psi_{\text{loop}}$ 在 $Z$ 上推理 / 生成；解码端可把 $N$ 步 Euler 流也折进同一回环（§4.1.5 reflow 是其拉直版）。

#### 3.10.1 定义

记 $Z\in\mathbb R^{L\times d}$（$d:d_{\text{hidden}}=1:4$ 不变，§2.2.7）、单算子参数数 $p_\Psi$、隐含模式网 $H$ 参数数 $p_h$。

**展开基线**（§3.5 / §3.7 现状）：$Z$ 内推理是 $N$ 个可相异的算子实例复合（每步 $h^{(i)}$ 自推断，算子参数也可随步独立）；解码端 Euler 是 $N$ 次独立速度场求值：

$$
Z^{(0)}=Z_{\text{in}},\quad Z^{(k+1)}=\Psi_{\theta_k,\,h^{(k)}}\!\big(Z^{(k)}\big)\ (k=0,\dots,N-1),\qquad Z_{\text{out}}=r\big(Z^{(N)}\big). \tag{LZR-1}
$$

总参数 $P_{\text{ff}}=N\cdot p_\Psi+P_{\text{readout}}$（每步算子各一套参数；读出头不参与步间共享）。解码端同理：$N$ 次 $v_\psi(\cdot,k\Delta t,c)$ 求值，参数 $\psi$ 虽共享但**算子身份随 $t$ 变化**（时间条件化），跨 $t$ 不构成权重绑定意义上的回环。

**回环推理器（Looped Z-Reasoner）**：单一共享算子 $\Psi_\theta$，$h^{(k)}=H(Z^{(k)})$ 跨步自推断，迭代 $T$ 次（或到不动点）后读出：

$$
\boxed{\ Z^{(0)}=Z_{\text{in}},\quad Z^{(k+1)}=\Psi_\theta\!\big(Z^{(k)};\,h^{(k)}\big),\quad h^{(k)}=H\!\big(Z^{(k)}\big)\ (k=0,\dots,T-1),\quad Z_{\text{out}}=r\!\big(Z^{(T)}\big)\ } \tag{LZR-2}
$$

总参数 $P_{\text{loop}}=p_\Psi+p_h+P_{\text{readout}}$（算子只存一份；$h$ 网另算，通常 $p_h\ll p_\Psi$）。

**线性化骨架**（在稳定段、$h$ 收敛到 $h^*$ 处，取 $\Psi_\theta$ 的线性部分，§3.7.3 式 (30)）：

$$
Z^{(k+1)}=M_{h^*}Z^{(k)}+b_{h^*},\qquad M_{h^*}=I+\nabla v_{h^*}(Z^*), \tag{LZR-3}
$$

与 §3.7.3 PSCO、§2.9 CARO、§2.10 MR-Loop 是**同一个仿射不动点迭代**（`Reasoning/Affine.lean` 幺半群），收敛性直接复用 `Contractive` + `AssocMem`。

**两种模式必须分开**（这是 Z 回环与编码器回环的核心数学差异）：

- **(a) 固定模式**（$h^{(k)}\equiv h^*$，描述端 $g_{\text{change}}\to0$ 或推理到达结论段）：退化为单算子仿射迭代 $Z^{(k+1)}=M Z^{(k)}+b$，满足单算子不动点方程 $Z^*=MZ^*+b$，可用 DEQ 隐式微分（式 (25)），$O(1)$ 显存。
- **(b) 状态依赖模式**（$h^{(k)}=H(Z^{(k)})$ 跨步变化，推理进行中）：**非自治**迭代，$Z^{(k+1)}=\Psi_{h^{(k)}}(Z^{(k)})$ 中算子随步改变，**不满足任何单算子不动点方程**；只能保证「轨迹稳定 $\Rightarrow$ 稳定点是终算子的不动点」（`FixedPoint.stabilized_is_fixed_point`，已证）。这一段必须显式展开 $m$ 步（§3.7.3 两段式的瞬态段），$O(1)$ 显存收益**不成立**。

#### 3.10.2 线性化骨架与收敛（DEQ 极限）

**(a) 固定模式。** 当 $\rho(M_{h^*})<1$（§3.7.1 收缩条件，谱夹层 $\delta<\tilde a_{h,i}<1-\gamma$ 是其逐维加强，见 README 问题 6）时：

1. 存在唯一不动点 $Z^*=(I-M_{h^*})^{-1}b_{h^*}=\sum_{j\ge0}M_{h^*}^j b_{h^*}$（Neumann 级数，`Contractive.geom_sum_one_sub`）；
2. 误差几何衰减 $Z^{(k)}-Z^*=M_{h^*}^k(Z^{(0)}-Z^*)$，$\|Z^{(k)}-Z^*\|\le K^k\|Z^{(0)}-Z^*\|$，$K=\|M_{h^*}\|<1$（`reasoner_tendsTo_fixedPoint`，推广自 §2.10 的 `mrLoop_tendsTo_fixedPoint`，初值取任意 $Z_{\text{in}}$ 而非 $0$）；
3. $T$ 足够大时 $Z^{(T)}\approx Z^*$，读出 $r(Z^*)$ 与 $T$ 无关（收益递减，可早停）；反传用 DEQ 隐式微分（式 (25)），只需留存 $Z^*$。

**反算子塌缩（模式分离）**：对固定线性部分 $M$，偏移 $b$ 单射地决定不动点——$b_1\neq b_2\Rightarrow Z^*_1\neq Z^*_2$（`fixedPoint_diff_b_diff_fp`，对任意线性 $M$ 成立，无需收缩）。含义：不同推理指令（不同 $b_h$）给出不同结论不动点，$\Psi_h$ 不会把所有指令坍缩到同一答案。这与 `mrLoop_no_input_collapse`（§2.10，守住 $Z$ 对输入的依赖）形成一对：输入注入守住「$Z$ 依赖输入」，模式分离守住「结论依赖指令」。

**(b) 状态依赖模式。** $h^{(k)}$ 跨步变化时，单算子不动点方程无意义。已证（`FixedPoint.stabilized_is_fixed_point`）：若轨迹在第 $N$ 步稳定（$Z^{(N+1)}=Z^{(N)}$），则 $Z^{(N)}$ 是**终算子** $\Psi_{h^{(N)}}$ 的不动点。这正是 §3.7「结论 $=$ 变换链不动点」的精确成立条件：只有当 $h$ 收敛（改分量 $h_{\text{change}}\to0$、$\Psi_h\approx\mathrm{id}$）时，稳定点才是不动点；推理进行中（$h$ 仍在变）的中间态不是任何算子的不动点，不能用 DEQ 隐式微分。

#### 3.10.3 收益与代价：参数 / 算力 / 串行深度 / 显存 / 表达力 / 优化

下表对比展开基线（深度 $N$）与回环推理器（迭代 $T$、单层算子共享 + 状态依赖 $h$），形式化了的行标注对应 Lean 定理。

| 维度 | 展开基线（$N$ 步，算子可相异） | 回环 $\Psi_{\text{loop}}$（$T$ 迭代，算子共享 + $h$） | 说明 / Lean |
|---|---|---|---|
| **参数量**（容量代价） | $N\cdot p_\Psi+P_{\text{readout}}$ | $p_\Psi+p_h+P_{\text{readout}}$ | $p_h\le(N-1)p_\Psi$ 时省（`param_loop_le_free`）；$h$ 网通常远小于算子网，故显著省；若每步 $h$ 需高容量，$p_h$ 吃掉收益 |
| **算力 FLOPs** | $N\cdot C_\Psi$ | $T\cdot C_\Psi$ | 同深度 $T=N$ 时**渐进持平**（`eval_isBigO_T`，复用 §2.10）；省下的参数预算可加宽单层算子或加深 $T$ |
| **串行深度**（墙钟关键路径） | $O(N)$ | $O(\log T)$（配 PSCO 并行扫描） | **本节独有收益**：扫描深度 `scanDepth` 满足 `scanDepth(2T)=scanDepth(T)+1`（对数增长），而展开 `unrolledDepth(2T)=2·unrolledDepth(T)`（线性增长）；`scanDepth≤unrolledDepth`（`scanDepth_double` / `scanDepth_le_unrolled`）。编码器回环（§2.10）无此收益 |
| **训练显存（激活）** | $O(N\cdot L\cdot d)$ | 朴素 $O(T)$；检查点 / DEQ $O(1)$ | 复用 §2.10：朴素 $=O(T)$（`baseline_memory_isBigO_T`）且无界（`baseline_memory_unbounded`），检查点 / DEQ $=O(1)$（`checkpoint_memory_isBigO_one` / `deq_memory_isBigO_one`）；**仅固定模式 (a) 可用 DEQ**，状态依赖模式 (b) 必须展开 |
| **权重访存** | 每步读 $N$ 套不同权重 | 每 $T$ 步只读 $1$ 套算子（可驻留缓存） | 带宽受限加速器上降访能、提吞吐（同 §2.10） |
| **推理** | 固定 $N$ 步 | 可自适应停步（残差阈值，PSCO 早停免费） | 简单样本早停、难题跑满，GPU 深度都是 $O(\log T_{\max})$（§3.7.3） |
| **表达力（同深度）** | 各步算子独立（全函数空间） | 各步算子 $\in\operatorname{im}\Psi$（$\Psi$ 的值域） | 固定模式 = 全绑定对角子集（§2.10 LE-9）；状态依赖模式 = 各步在 $\operatorname{im}\Psi$ 内可相异，**介于全绑定与全独立之间**：$\text{tied}\subseteq\text{loop}(\Psi)\subseteq\text{free}$（`tied_is_sdl` / `sdl_realized_by_feedforward`） |
| **表达力（同参数预算）** | 深度受限 $N\approx P/p_\Psi$ | 可设 $T\gg N$（同参数下更深） | 「同参更深」潜在收益；但受梯度衰减 + 收缩约束双重限制 |
| **优化难度**（梯度代价） | 各步雅可比独立 | 共享权重 $\Rightarrow$ 回传 $\sum_t M^{T-t}$，几何衰减 | 复用 §2.10 `gradient_decay_with_K`；BPTT 截断 $\sum_{k<L}J^k$ 与 DEQ 完整逆 $(I-J)^{-1}$ 的关系由 Neumann 级数极限刻画（`geometric_series_limit`） |
| **收缩约束**（**新代价**①） | 无（每步可膨胀） | 必须 $\rho(M_h)<1$ 才收敛到唯一吸引不动点 | 膨胀型算子的不动点迭代**发散**：$x\mapsto Kx$（$K>1$）从 $x_0\neq0$ 迭代 $\|K^n x_0\|\to\infty$（`expanding_diverges`）——回环只能求吸引不动点，能表达的算法类受限 |
| **状态依赖代价**（**新代价**②） | 无 | $h$ 未收敛时无单算子不动点，DEQ 失效 | 瞬态段必须展开 $m$ 步（§3.7.3 两段式），$O(1)$ 显存收益在该段丢失；这是 $\Psi_h$ 状态依赖相对 Loop Transformer（固定算子）的额外代价 |
| **数值求解**（**新代价**③） | 无 | DEQ 每前向需 Picard / Anderson 迭代到收敛 | 额外算力 + 求解精度 / 重启策略是工程量（未形式化） |

> **诚实声明（2026-12-04 收紧）**：已形式化的是 `scanDepth` 的倍增递推和 `scanDepth≤n`，以及 §2.10 中**预先定义的计数函数**的 Big-O；`scanDepth=Θ(log n)`、实际检查点显存、真实 FLOPs/墙钟尚未完整形式化。表达力包含、不动点收敛、梯度衰减、Neumann 级数极限和膨胀发散有相应 Lean 定理。**仍为设计断言、未形式化**：常数因子、真实 GPU 墙钟 / 访存带宽 / kernel 融合、非线性 $\Psi_h$ 的表达力与「同参更深」泛化收益、DEQ 数值稳定性、状态依赖段 $m$ 的最优取值——需实测。三档取舍见 §3.10.6 第 7 条。

#### 3.10.4 主要代价：梯度衰减、收缩约束与状态依赖非自治性

**1. 梯度衰减（复用 §2.10.4）。** 权重共享回环的反传梯度是各步贡献之和。线性化后第 $t$ 步信号穿过 $T-t$ 层共享雅可比 $M^\top$：

$$
\frac{\partial\ell}{\partial\theta}\Big|_{\text{来自 }Z^{(t)}}\propto\big(M^\top\big)^{T-t}\nabla_{Z^{(T)}}\ell,\qquad \|M^n v\|\le\|M\|^n\|v\|\le K^n\|v\|,\ K=\|M\|<1. \tag{LZR-4}
$$

（`gradient_decay_with_K`，仅依赖 `le_opNorm`。）$K$ 越小不动点收敛越快（LZR-3 第 2 条），但早期迭代梯度被 $K^{T-t}$ 杀得越狠——二者此消彼长，故必须谱夹层 $\delta<K<1-\gamma$（§3.7.3）而非一味取小 $K$。

**BPTT vs DEQ 的 Neumann 级数刻画（式 (34) 的形式化）。** §4.1.5 式 (34) 把 $L$ 步 BPTT 梯度写成截断 Neumann 级数 $\sum_{k=0}^{L-1}J^k$，DEQ 写成完整逆 $(I-J)^{-1}$。其代数核心已在 `Contractive.geom_sum_one_sub` 机械化：$(1-a)\sum_{i<k}a^i=1-a^k$；本节补极限：当 $|a|<1$ 时部分和 $\to\frac{1}{1-a}$（`geometric_series_limit`），即

$$
\sum_{k=0}^{L-1}a^k\xrightarrow{L\to\infty}(1-a)^{-1}. \tag{LZR-5}
$$

这就把「有限步 CoT / BPTT = 截断级数（有偏）」与「结论 $=$ 不动点 + DEQ = 完整逆（无偏）」的关系落到了定理：$L\to\infty$ 且 $\rho(J)<1$ 时二者相等（标量版；矩阵版同构，见 §4.1.5 末段「只在 $h$ 固定时严格成立」）。

**2. 收缩约束（表达力 / 容量代价，本节新代价①）。** 回环求不动点要求 $\Psi$ 在不动点附近是收缩（$\rho(J)<1$）。这是展开基线没有的约束——展开 $N$ 步中某些步可以是膨胀的（先把状态推开、后续再拉回），只要整体复合把端点映射好。回环则要求**每一步的迭代映射**都朝向吸引不动点，膨胀算子的不动点**迭代不可达**：

> 取 $f(x)=Kx$（$K>1$），其不动点是 $0$，但从任意 $x_0\neq0$ 迭代 $f^n(x_0)=K^n x_0$，$\|K^n x_0\|\to\infty$（`expanding_diverges`）。

故**回环只能求吸引不动点，能表达的算法类被限制在「收缩复合」内**。谱夹层（§3.7.3 五道防线第 1 条）是缓解：它把算子限制在逐维对角 $(\delta,1-\gamma)$，既保收敛（上界）又封死一步塌缩（下界），但代价是进一步缩小了算子族（排除负特征值振荡与强膨胀，见 README 问题 6）。展开基线无此限制——这是回环为「同参更深 + $O(\log N)$ 深度 + $O(1)$ 显存」付出的**表达力代价**。

**3. 状态依赖非自治性（本节新代价②）。** Loop Transformer / 经典 DEQ 的算子固定（$F_\theta(Z;x)$，$x$ 样本内不变），故始终满足单算子不动点方程。本框架的 $\Psi_h$ 是**状态依赖**的（$h^{(k)}=H(Z^{(k)})$ 跨步演化），推理进行中 $h$ 不收敛 $\Rightarrow$ 无 $Z^*=\Psi_h(Z^*)$ $\Rightarrow$ DEQ 隐式微分（式 (25)）的前提不成立 $\Rightarrow$ 必须展开该段 rollout，$O(1)$ 显存收益丢失。§3.7.3 的两段式（瞬态段 $m$ 步显式 + 渐近段 DEQ）是应对：只有 $h$ 收敛后的渐近段能享受 $O(1)$ 显存。这是 $\Psi_h$ 比 Loop Transformer 多付的代价，也是「状态依赖算子」相对「固定算子迭代」的本质差异（§3.7.1 末段已点出）。

#### 3.10.5 表达力包含的精细版：回环 $=$ 各步取自 $\operatorname{im}\Psi$ 的前馈

§2.10 (LE-9) 证明回环 $f^{\circ T}$ 是同深度前馈的**全绑定对角子集**（所有层取同一个 $f$）。Z 回环因 $h$ 跨步自推断，表达力落在**全绑定**与**全独立**之间。精确表述（纯函数代数，已在 Lean 机械化）：

令前馈网为层列表复合 $\mathrm{feedforward}([f_1,\dots,f_N])=f_1\circ\cdots\circ f_N$；状态依赖回环为 `sdl Ψ h T`：从 $Z^{(0)}$ 起依次作用 $\Psi(h_0),\Psi(h_1),\dots,\Psi(h_{T-1})$；全绑定回环为 $f^{\circ T}$（$h$ 取常值）。则

$$
\underbrace{\{\,f^{\circ T}:f\,\}}_{\text{全绑定（§2.10）}}\ \subseteq\ \underbrace{\{\,\mathrm{sdl}\,\Psi\,h\,T:\Psi,h\,\}}_{\text{状态依赖回环}}\ \subseteq\ \underbrace{\{\,\mathrm{feedforward}([f_1,\dots,f_T]):f_i\,\}}_{\text{全独立前馈}}. \tag{LZR-6}
$$

- 左包含（`tied_is_sdl`）：取 $h$ 为常值函数，全绑定 $f^{\circ T}$ 实现为状态依赖回环；
- 右包含（`sdl_realized_by_feedforward`）：任意状态依赖回环都能被一个层列表实现——层 $i=\Psi(h_i)$，全部落在 $\operatorname{im}\Psi$ 内；
- **反向均不成立**：全独立前馈可让各层取到 $\operatorname{im}\Psi$ 之外的函数；状态依赖回环可让相邻层不同（$h$ 变），故真包含全绑定。

**容量代价的精确含义**：回环省下参数的代价，是把每一步算子限制在 $\operatorname{im}\Psi$ 这一个网络的值域内；$h$ 恢复了「步间可相异」的自由度，但不能突破 $\operatorname{im}\Psi$ 的表达上界。当 $h$ 恒定时退化到 §2.10 的全绑定（最弱表达力）；当 $h$ 跨步充分变化且 $\Psi$ 足够宽时逼近全独立——但逼近程度取决于 $\Psi$ 的宽度与 $h$ 的容量，是「同参数预算下如何分配 $p_\Psi$ 与 $p_h$」的设计问题（未形式化，依赖实测）。

#### 3.10.6 契约核对（对照 AGENTS 规则与 math.md 既有前提）

1. **$Z$ 保持连续、不引入语义量化瓶颈**：回环迭代全程在 $\mathbb R^{L\times d}$ 连续值上进行（LZR-2/3），不施加 FSQ/VQ/RVQ（同 §2.6 / §2.9.5 / §2.10.6 契约 1）。✅
2. **反塌缩**：① 输入侧由 $E$（§2.2.4）守住；② 算子侧由模式分离 `fixedPoint_diff_b_diff_fp`（不同指令 $\Rightarrow$ 不同结论不动点）+ 读出头锚定（$\mathcal L_{\text{readout}}$，§3.7.3 防线 2）+ 方差正则（防线 3）+ 谱夹层（防线 1，封死 $\tilde A_h\to0$ 一步塌缩）共同守住；③ `expanding_diverges` 反向说明收缩约束本身封死了「算子膨胀后失稳」这一塌缩路径。✅
3. **$d:d_{\text{hidden}}=1:4$**：回环只改 $Z$ 内计算的参数组织，不改维度比例；读出头 $r:Z\to$ 输出与算子隐藏维仍按 §2.2.7。✅
4. **通路 / 关系分离（§4.5）**：回环迭代是关系聚合（对 $Z$ 反复重组），读出 $r$ 是逐位置通路映射，二者仍分离；关系从「$N$ 个相异算子复合」变为「同算子族的 $T$ 次复合」，通路仍 $O(L)$ 独立。✅
5. **与 §3 对齐推理的衔接**：回环只替换 $Z$ 内**计算**的组织方式（$N$ 步展开 $\to$ $T$ 步共享迭代），产出的仍是连续 $Z$；§3.1 硬对齐、§3.2 交叉掩码、§3.4 PAC、§3.8 统一预测框架在 $Z$ 之上照常进行，契约不变。✅
6. **与 §2.10 / §3.7.3 的正交性**：§2.10 循环编码器（输入 $\to Z$），本节循环推理算子（$Z\to Z$），§3.7.3 PSCO 是本节的并行扫描实现——三者可叠加：$E_{\text{loop}}$ 产 $Z$，$\Psi_{\text{loop}}$（PSCO 加速）在 $Z$ 上推理，互不冲突。本节给 PSCO 补上 §2.10 级别的收益 / 代价形式化，不替代它。✅
7. **三档规模可扩展性（AGENTS 模型规模规则）**：
   - **小规模（CPU 冒烟，$\le10$M）**：现有 `tiny`/`small` 的 $N$ 很小，回环收益不明显，但可直接设 $T=N$ 验证算法正确性（损失下降、不动点收敛 `reasoner_tendsTo_fixedPoint`、模式分离 `fixedPoint_diff_b_diff_fp`、膨胀发散被谱夹层排除 `expanding_diverges`），纯 CPU 可跑（回环算子是纯 PyTorch，无 GPU-only 依赖，不进入 `pyproject.toml` 可选 extra）。
   - **中型（GPU + 真实数据，0.3B–7B）**：主要受益档。参数 $\div N$ 释放的预算可加宽算子或转给对齐 / 生成头；**$O(\log N)$ 串行深度**（PSCO）是长推理 / 长 CoT 的关键墙钟收益；长上下文下跨循环梯度检查点把激活显存从 $O(N\cdot L\cdot d)$ 降到 $O(L\cdot d)$ 乃至 $O(1)$（DEQ）。支持 bf16/AMP、`torch.compile`、梯度检查点（成熟库能力）。
   - **大规模（scaling 极限）**：权重共享是规模化刚需；DEQ 隐式微分使有效迭代深度 $T$ 可远超显存允许的展开深度，$O(1)$ 激活支撑极深有效推理深度，用于检验 scaling law 的收益 / 拐点与收缩约束下的表达力极限（`expanding_diverges` 划定的算法类边界）。若引入 GPU-only 隐式求解器，按 AGENTS 规则放入 `pyproject.toml` 可选 extra，保证第 1 档仍纯 CPU。

#### 3.10.7 Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理）

(LZR-1)–(LZR-6) 的可证核心已在 [`lean-math/LeanMath/Reasoning/LoopedZReasoner.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Reasoning/LoopedZReasoner.lean)（命名空间 `LoopedZReasoner`）机械化；收敛性复用既有 `Affine` / `Contractive` / `AssociativeMemory` / `FixedPoint` / `LoopedEncoder`：

| 断言 | 定理 | 对应公式 |
|---|---|---|
| (LZR-6) 表达力三层包含：全绑定 $\subseteq$ 状态依赖回环 $\subseteq$ 全独立前馈 | `tied_is_sdl` / `sdl_realized_by_feedforward` | §3.10.5 |
| 参数量：$p_\Psi+p_h\le N p_\Psi$（$p_h\le(N-1)p_\Psi$）⇒ 回环省参 | `param_loop_le_free` / `param_loop_lt_free` | §3.10.3 |
| 反算子塌缩（模式分离）：固定 $M$ 下 $b_1\neq b_2\Rightarrow$ 不动点不同 | `fixedPoint_diff_b_diff_fp` | §3.10.2 |
| (LZR-4) 梯度衰减 $\|M^n v\|\le K^n\|v\|$（优化代价，复用 §2.10） | `gradient_decay_with_K` | §3.10.4 |
| (LZR-5) Neumann 级数极限 $|a|<1\Rightarrow\sum_{i<k}a^i\to(1-a)^{-1}$（BPTT vs DEQ，式 34） | `geometric_series_limit` | §3.10.4 / §4.1.5 |
| 收缩约束代价：$K>1$ 时膨胀算子迭代 $\|K^n x_0\|\to\infty$（不动点不可达） | `expanding_diverges` | §3.10.4 |
| 串行深度：扫描 `scanDepth(2T)=scanDepth(T)+1`（对数）vs 展开 `unrolledDepth(2T)=2·unrolledDepth(T)`（线性）；`scanDepth≤unrolledDepth` | `scanDepth_double` / `scanDepth_le_unrolled` / `scanDepth_isBigO_unrolled` | §3.10.3 |
| DEQ 极限：$\|M\|<1$ 时从任意初值 $Z_{\text{in}}$ 迭代 $\to$ 不动点 $Z^*$（推广 §2.10 `mrLoop_tendsTo_fixedPoint`） | `reasoner_tendsTo_fixedPoint` | §3.10.2 |

> **形式化边界（诚实）**：Lean 证明的是**表达力包含（函数代数）、参数计数不等式、不动点对偏移的单射性、算子范数幂次界、Neumann 级数极限、膨胀发散、串行深度递推对比、big-O 与不动点收敛**——代数结论对任意域 $K$ / 任意模 $V$ 成立；分析结论（极限、big-O）对 $T\to\infty$ / $k\to\infty$ 的 `Filter.atTop` 成立。**未形式化**：常数因子与真实墙钟 / 访存 / kernel 融合、非线性 $\Psi_h$ 表达力与「同参更深」泛化、DEQ 数值稳定性与求解精度、状态依赖段 $m$ 的最优取值、$\operatorname{im}\Psi$ 逼近全独立的程度——均为设计分析，依赖实测，见 [lean-math/README.md](file:///home/simon-ma/JEPA/lean-math/README.md)「问题 12」。线性化骨架（LZR-3）是数学分析对象，真实块的非线性行为需实验验证（同 §2.9 / §2.10 / §3.7.3 的边界声明）。

### 3.11 时间分层与慢/快谱分离（借鉴 H-JEPA）

> **问题来源**。H-JEPA（LeCun 团队 2026，`arXiv:2610.06805`）用「L 层动作条件 JEPA 堆叠、每层在**自己的潜空间**里预测更远期未来」实现时间分层，并报告「高层丢弃快变不可预测细节、保留慢变任务相关状态」。本节把它放进本框架的数学语言，回答两个问题：**(Q1)** 「可预测性 → 保留/丢弃」作为补充判据是否数学有利；**(Q2)** 本框架是否已隐含时间分层、若没有该如何修正才能满足全部既有公式。

#### 3.11.1 Q1：可预测性判据的数学地位——收缩谱上的慢/快分离

§2.6 的 $\rho=\|v-Mk\|^2$ 是**单步**冗余（给定记忆后还剩多少），不区分「可预测时域」。但 §2.1/§3.7 已确立：目标 $I(Z;Y)$ 是**慢变、稳定、可预测**的语义因子，而「可预测」本身带**时域轴**——短时域可预测（快）≠ 长时域可预测（慢）。H-JEPA 的「留慢丢快」正是把这条时域轴显式化。

本框架**不需要引入新的时域参数**：收缩算子的谱本身就是时域轴。对角收缩 $M=\operatorname{diag}(\tilde a_h)$（§3.7.3 谱夹层 $\delta<\tilde a_{h,i}<1-\gamma$）的分量 $i$ 在 horizon $k$ 的持久性为 $\tilde a_{h,i}^k$，它随 $\tilde a_{h,i}$ 单调（`persistence_mono`）、快特征（小 $\tilde a$）以 $a^k\to0$ 衰减（`fast_decay`）、快分量相对慢分量以 $(a/b)^k\to0$ 趋于可忽略（`fast_slow_ratio`）。因此：

- **慢特征 ⟺ 大特征值**（$\tilde a\to1-\gamma$，长时域可预测，高层保留）；
- **快特征 ⟺ 小特征值**（$\tilde a\to\delta$，短时域可预测，低层/丢弃）。

于是「可预测性 → 保留/丢弃」判据的**代数核心是可判定的**：它是谱夹层下界 $\delta$ 的 horizon 化，而非启发式。这与 §2.6「测差值、别估熵」一致——把「差值」从单步 $\rho$ 推广到 horizon 参数化的显著性 $s^{(\tau)}=I(x;Y\mid \tilde x,\text{历史}\tau)$；其**互信息版本**：有限字母表下「条件集（历史）扩大 ⇒ 残余条件 MI 缩小」的单调性已由 [`lean-math/LeanMath/InfoTheory/ConditionalDPI.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/InfoTheory/ConditionalDPI.lean) : `conditional_data_processing_with_context` 形式化（直接前提是新增历史 $C$ 与当前 token $X$ 在 $(Y,Z)$ 下条件独立，即 $I(X;C\mid Y,Z)=0$；不能仅引用式 51 的 $W$ 条件独立作为充分条件）；连续实值潜变量的 MI 定义与率失真仍属测度论（同 §8.4 命题 12 的连续部分），但代数核心（谱单调 + 快衰减）已由 [`lean-math/LeanMath/Reasoning/TemporalHierarchy.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Reasoning/TemporalHierarchy.lean) 机械化。

#### 3.11.2 Q2：框架是否已隐含时间分层——关联扫描的跨步前缀

**结论：框架未以「独立潜空间堆叠」隐含时间分层，但同一收缩关联扫描的「跨步前缀」即是一层，无需新建任何算子。**

H-JEPA 的做法是堆叠 $L$ 个独立 JEPA（各自 $E^{(\ell)},A^{(\ell)},F^{(\ell)}$、独立潜空间 $Z^{(\ell)}$）。这**违反**本框架两条契约：单一共享 $Z$（§2.6）与「有损只发生在 token 层、$Z$ 全程连续、不量化」（§2.6）。强行照搬会引入 $L$ 个量化瓶颈与对齐边界。

但本框架已有更优的原语：§3.7.3 的关联扫描（Blelloch）**已经物化整条轨迹** $Z^{(0..N)}$。时间分层的第 $\ell$ 层（stride $s_\ell$）只需**读扫描在索引 $\{s_1\cdots s_\ell\cdot t\}$ 处的前缀**——这是 $O(1)$ 的索引选择、零额外前向。层次组合由仿射幺半群的结合性给出：$M^{a+b}=M^a\circ M^b$（`powL_add`），故「走 $a$ 步的层 + 走 $b$ 步的层 = 走 $a+b$ 步」，任意多层嵌套是其反复应用；跨步复合仍仿射、仍收缩（`iterate_still_contracting`：严格收缩 $f$ 的 $n$ 次迭代常数 $K^n<1$），因此**每一层的不动点收敛保证（Banach）由基层直接继承，无需为每层重证**。

#### 3.11.3 更优方案：谱时间分层（Spectral Timescale Hierarchy, STH）

把 3.11.1 与 3.11.2 合并，得到比 H-JEPA 更适合本框架的时间分层方案——**不新增潜空间，只用「收缩谱 + 跨步扫描」**：

1. **谱即层级**：收缩算子 $M$ 的对角谱 $\tilde a_i\in(\delta,1-\gamma)$ 天然把 $Z$ 的维度按「快慢」分层——大特征值维度 = 高层抽象态、小特征值维度 = 低层细节。这与 §3.7.3 谱夹层**同一对象**，反塌缩（下界 $\delta$ 防慢模式坍缩、上界 $1-\gamma$ 保收敛）不新增约束。
2. **跨步扫描即多分辨率**：关联扫描物化全轨迹，第 $\ell$ 层 = 读 stride $s_\ell$ 的前缀，$s_\ell$ 越大越「粗」；层次嵌套由 `powL_add` 保证，任意组合。
3. **GPU 特性**：与 §3.7.3 关联扫描的 $O(\log N)$、§3.10.3 串行深度判据一致——扫描 $O(\log N)$、跨步索引 $O(1)$、无新增 kernel；谱分解是逐元素乘加、`torch.compile` 自动融合。串行深度 $O(\log N)$，优于 H-JEPA 逐层 rollout 的 $O(\sum_\ell H_\ell)$。
4. **契约兼容**：$Z$ 单一、连续、不量化；有损仍只在 token 层（§2.6）；不新增模态边界。

**一句话**：H-JEPA 给本框架的价值不是「独立潜空间堆叠」，而是「时间分层 = 收缩谱的慢/快分离 + 关联扫描的跨步前缀」这一**零新增算子**的设计；本框架已有的收缩幺半群（§2.9/§3.7.3）恰好是它的最优载体，无需照搬 H-JEPA 的多潜空间。

**边界（诚实）**：「慢/快 = 大/小特征值」的对应依赖对角/低秩骨架（§3.7.3 的线性化假设）；真实非线性残差 $r_h(Z)$ 的时域分离是否同样干净需实验验证（同 §3.7.3/§2.9 的边界声明）。互信息版 horizon 显著性 $s^{(\tau)}$ 的有限字母表单调性核心已形式化（`InfoTheory/ConditionalDPI.lean`，式 51 条件独立下）；连续测度论版本未形式化（§8.4 命题 12 同款连续部分）。

#### 3.11.4 更深入的推导：不动点的跨步不变性（已 Lean 机械化）

3.11.2 断言「每层结论一致」——这需要一个更强的代数保证：**基层收缩映射的不动点（抽象结论）不随 stride 改变**。本小节给出机械化的证明链（[`Reasoning/TemporalHierarchy.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Reasoning/TemporalHierarchy.lean) 第 4 节）。

**几何级数伸缩恒等式**。对任意线性算子 $M$ 与 stride $s$，几何部分和 $\Sigma_{i<s}M^i$ 满足

$$(id-M)\circ\Big(\textstyle\sum_{i<s}M^i\Big)\;=\;id-M^s \qquad\text{(`geom_series_telescope`)}$$

这是粗、细不动点关系的代数根基：粗算子的方程为 $(id-M^s)z=\Sigma_{i<s}M^i b$，且 $(id-M^s)=(id-M)\circ S$，其中 $S=\Sigma_{i<s}M^i$。但要由粗不动点反推细不动点，**需要 $S$ 可逆**；仅 $I-M$ 可逆只保证细方程有唯一解，不能排除 $S$ 的核产生额外的粗不动点，因此不足以保证反向等价。

**不动点的跨步不变性（正向）**。设 $z$ 是基层不动点：$Mz+b=z$。则对任意 $k$ 迭代稳定 $z=\text{iterate}(M,b,k,z)$（`fixed_point_iterate`），结合闭式（§3.7.3 `iterate_eq_closedForm`）得

$$z \;=\; M^s z+\textstyle\sum_{i<s}M^i b \qquad\text{(`fixedPoint_stride_invariant`)}$$

即 $z$ 同时是任意 stride $s$ 粗算子 $(M^s,\Sigma M^i b)$ 的不动点。**抽象结论（不动点）不依赖时间分辨率**——这是谱时间分层「每层同一 $Z$、同一结论、只差分辨率」的数学保证，也是它与 H-JEPA「每层独立潜空间」的根本区别：H-JEPA 每层收敛到**不同**潜空间的**不同**不动点，本框架每层收敛到**同一** $Z$ 的**同一**不动点。

**速率-分辨率权衡**。对收缩常数 $K\in[0,1]$，$K^s\le K$（$s\ge1$，`rate_mono_stride`）。故 stride 越大（层越粗），Banach 迭代收敛**越快**（常数 $K^s$ 越小），但每步覆盖 horizon 越**长**、时间分辨率越**粗**——一个显式的速率/分辨率权衡，可为每层选最优 stride。

**未形式化的边界**：反向（粗算子不动点 ⟹ 基层不动点）需要 $\Sigma_{i<s}M^i$ 可逆，等价于 $M$ 无 $s$ 次单位根特征值；对严格收缩（谱半径 $\rho(M)<1$）恒成立，但「$\rho(M)<1\Rightarrow\Sigma M^i$ 可逆」的谱论未在此机械化（依赖 §3.7.1 收缩 / Neumann 级数，同 Reasoning/Contractive.lean 的边界声明）。

#### 3.11.5 最优 stride 的闭式与速率-分辨率权衡（已 Lean 机械化）

**问题设置**。给定收缩常数 $K\in(0,1)$、目标残余 $\varepsilon\in(0,1)$，一个 stride $s$ 的层每做一次粗迭代把残余乘以 $K^s$（§3.11.4 `lipschitz_iterate`）。问：达到残余 $\le\varepsilon$ 需要多少次粗迭代 $n$？

**闭式解（迭代次数）**。残余界是 $K^{s\cdot n}$（`pow_mul_stride`：$(K^s)^n=K^{s\cdot n}$，**只依赖总 horizon $s\cdot n$**）。要 $K^{s\cdot n}\le\varepsilon$，取对数（$K<1\Rightarrow\log K<0$）：

$$s\cdot n \;\ge\; \frac{\log(1/\varepsilon)}{\log(1/K)} \;=:\;\Lambda \qquad\Longrightarrow\qquad n_{\min}(s)=\left\lceil\frac{\Lambda}{s}\right\rceil$$

其中 $\Lambda=\log(1/\varepsilon)/\log(1/K)$ 是**总 horizon 预算**，与 stride $s$ 无关。

**关键结构：平权权衡（flat tradeoff）**。由 `pow_mul_stride`，残余界 $K^{s\cdot n}$ 只由乘积 $s\cdot n$ 决定；由 `residual_horizon_mono`，$H\le H'\Rightarrow K^{H'}\le K^H$（残余随总 horizon 单调递减）。故：

- **精度（残余）由总 horizon $\Lambda$ 决定，与 stride 分解无关**——这是 §3.11.4 不动点跨步不变性的定量形式：**无法靠「多分几层」买到精度**。
- **stride 只在「迭代次数 vs 分辨率」间做平权交换**：$n_{\min}(s)=\lceil\Lambda/s\rceil$ 随 $s$ 单调递减（`coarse_iterations_mono`），但总工作量 $s\cdot n_{\min}(s)\approx\Lambda$ 恒定。

**最优 stride 的判定**。既然精度与 stride 无关、总工作量也近似恒定，**最优 stride 不由精度决定，而由下游的时间分辨率需求与显存/带宽决定**：

1. **分辨率下界**：若需分辨时域尺度 $\tau$（以 base step 计），则 $s\le\tau$。
2. **慢特征保真上界**（连接 §3.11.1 谱夹层）：最慢特征 $\tilde a_{\max}=1-\gamma$ 在 stride $s$ 后的持久性为 $(1-\gamma)^s$；若要求它在读出头可见（$\ge$ 阈值 $\theta$），则 $(1-\gamma)^s\ge\theta\Rightarrow s\le\log\theta/\log(1-\gamma)$。
3. **综合最优**（取可行区间最大 stride，最小化迭代/显存）：

$$s^* \;=\; \min\Big(\tau,\ \big\lfloor \tfrac{\log\theta}{\log(1-\gamma)}\big\rfloor\Big)$$

**对本框架的借鉴意义**（承接 §3.11.1 谱时间分层）：

1. **精度与层级解耦**：不动点跨步不变 + 残余只依赖 $\Lambda$ ⟹ 「加层」不能提升抽象结论精度，层级设计只服务于**计算/带宽/分辨率**，不服务于精度。纠正「更深分层 = 更准世界模型」的误区。
2. **最优 stride 由谱夹层给出**：$s^*$ 的上界 $\log\theta/\log(1-\gamma)$ 直接来自谱夹层上界 $1-\gamma$（§3.7.3）——快/慢分离（§3.11.1）与最优 stride（本节）是**同一组谱参数的两种用法**：慢维度（$\tilde a\to1-\gamma$）可粗 stride，快维度（$\tilde a\to\delta$）必须细 stride。
3. **与 $\rho$ 压缩正交**：$\rho$ 压缩（§2.6）是 token 层「写后压」的**步内**冗余（单步内哪些 token 保留），stride 是**跨步**的时间分辨率（几步一读）——两者都是「慢/快」，但作用于不同粒度，不可混淆。
4. **GPU 特性**：`pow_mul_stride` + `coarse_iterations_mono` 说明在 $O(\log N)$ 关联扫描（§3.7.3）下，stride 只影响**物化状态数**（$N/s$）而非并行深度——最优 stride 本质是「在满足分辨率约束下最小化显存/带宽」，与 §3.10.3 串行深度 $O(\log N)$ 相互独立。
5. **落地方向（不在此落地）**：可把 $s^*=\min(\tau,\lfloor\log\theta/\log(1-\gamma)\rfloor)$ 写入 config 作为 `stride_schedule` 默认，由 $\gamma,\theta,\tau$ 三个超参决定，无需手工调 stride。

**未形式化的边界**：$\Lambda$ 与 $s^*$ 的对数/取整闭式依赖 $\log$ 的实数分析（未在此机械化）；Lean 已证的代数核心是 `pow_mul_stride`（残余只依赖总 horizon）、`residual_horizon_mono`（单调递减）、`coarse_iterations_mono`（stride 越大越快），闭式是它们的直接对数推论。

---

## 3.12 Z 空间的隐式时间轴（序列输入注入，非时间分层方案）

> **问题**：能否**不引入时间分层**（§3.11），直接在原方案的单一 $Z$ 中隐式承载视频时间轴，使（1）有时间的视频与（2）无时间的文字在 $Z$ 上对齐，（3）算子在隐式时间轴上运算？本节给出数学回答与机制。

#### 3.12.1 负结果：自治收缩只给「深度」，不给「时间」

原方案的核心算子是**自治仿射收缩** $Z^{(k+1)}=MZ^{(k)}+b$（§2.9/§3.7.3）。它的唯一不动点 $z^*=(I-M)^{-1}b$ 是**时间不变的**（§3.11.4 `fixedPoint_stride_invariant`），且轨道 $Z^{(k)}\to z^*$（`mrLoop_tendsTo_fixedPoint` / §3.7.1）。因此：**把视频「迭代到不动点」必然把时间序列坍缩成单个时间不变摘要**——自治收缩的 $Z$ 不保留时间。

§2.10 的 MR-Loop（输入注入 $h\mapsto Mh+Me$）修复了「输入坍缩」（`mrLoop_no_input_collapse`：不同输入 $e$ ⟹ 不同不动点），但它注入的是**固定**输入 $e$，收敛到的仍是一个**输入依赖但时间不变**的不动点 $\mathrm{fp}(e)$。所以 MR-Loop 给的是**深度**（单输入 $\to$ 摘要），不是**时间**（输入序列 $\to$ 状态序列）。

#### 3.12.2 机制：序列输入注入（把「固定输入」推广为「逐帧输入」）

要让单一 $Z$ 隐式承载时间，唯一缺失的机制是**把 MR-Loop 的固定输入 $e$ 换成逐步变化的输入 $x_t$**：

$$Z^{(t+1)} \;=\; M\,Z^{(t)} + x_t$$

其闭式（`iterateSeq_eq_closedForm`，已 Lean 机械化）为**升幂卷积**：

$$Z^{(t)} \;=\; M^t Z^{(0)} \;+\;\sum_{i<t} M^{\,t-1-i}\, x_i$$

**这是「隐式时间」的数学核心**：$Z^{(t)}$ 携带**完整输入历史** $(x_0,\dots,x_{t-1})$，时间轴被折叠进算子 $M$ 的幂与卷积，而非 $Z$ 的显式维度。故 $Z^{(t)}$ 与文字模态的 $Z$（单向量）**同维、可对齐**——这正是「隐式」的含义：时间不进维度，进递归。

**对齐**：文字（无时间）对齐到视频的**时间不变摘要** $z^*=(I-M)^{-1}\bar{x}$（$\bar{x}$ 为时间平均输入），即自治收缩的不动点；视频的**时间变分量** $\sum M^{t-1-i}(x_i-\bar{x})$ 承载运动/变化，不与文字对齐（文字无时间轴可表达之）。这与 §3.4 跨模态硬对齐一致：跨模态对齐发生在**时间不变内容**上，时间变内容只存在于有时轴的模态内部。

**算子运算**：算子 $M$ 沿 $t$ 逐帧作用（同一 $M$），即 §3.7.3 的关联扫描（PSCO）——时间轴 = 扫描下标，算子 = 扫描的幺半群元。

#### 3.12.3 机制性质（GPU 友善 + 反塌缩）

1. **GPU 友善**：序列注入是 §3.7.3 关联扫描的输入注入形式，$O(\log T)$ 并行深度、无新增 kernel；$x_t$ 的注入是逐元素加，`torch.compile` 自动融合。
2. **不引入量化/新维度**：$Z$ 仍单一、连续、不量化（§2.6），时间不进维度——与「有损只在 token 层」契约一致。
3. **反塌缩**：时间变分量 $\sum M^{t-1-i}x_i$ 使 $Z^{(t)}$ 对输入序列**可区分**（不同帧序列 ⟹ 不同状态轨迹），避免 MR-Loop 单输入时的「时间不变塌缩」；同时 $\|M\|<1$ 保证历史按 $K^{t-i}$ 衰减（`fast_decay`），旧帧影响力有限（因果、有限记忆）。

#### 3.12.4 对本框架的意义与边界

**意义**：原方案**无需时间分层即可隐式承载时间**——只需把 MR-Loop 的固定输入 $e$ 换成逐帧输入 $x_t$（一个薄改动）。这回答了「文字↔视频能否在单一 $Z$ 对齐」：**能**，对齐发生在时间不变摘要 $z^*$ 上。算子沿隐式时间轴的运算就是已有 PSCO 扫描。

**与 §3.11 时间分层的关系**：二者正交——§3.11 的跨步分层是**多时间尺度**（同一序列在不同 stride 下的摘要），本节是**单时间尺度的隐式时间承载**（把时间折进递归）。需要多尺度时叠加 §3.11，不需要时仅用本节机制。

**边界（诚实）**：$z^*=(I-M)^{-1}\bar{x}$ 的「时间平均 $\bar{x}$」是分析/设计量，未机械化；$x_t=E(o_t)$ 逐帧注入假设视频帧可独立编码（帧间依赖由 $M$ 沿时间传递），真实视觉编码器的帧间混合需实验验证（同 §2.7 边界）。闭式 `iterateSeq_eq_closedForm` 已对任意域 $K$、任意模 $V$、任意输入序列 $x:\mathbb{N}\to V$ 机械化。

---

## 3.13 融合方案：单 Z 骨架上的「慢特征保护 + 快特征自反馈」（§3.11 × §3.12 取舍）

> **问题**：§3.11（多时间尺度）提供谱定向「留慢丢快」，但有 `pow_mul_stride` 的平权权衡（不提升精度）+ 独立层参数陷阱；§3.12（单尺度隐式时间 + ρ压缩）简洁、跨模态对齐、GPU 友善，但记忆受收缩谱 $K^t$ 限制、无谱定向丢弃。能否**取二者之长**——在单 Z 隐式时间骨架上，用「慢特征保护」抬升长程记忆下界，用「快特征门控自反馈」修正短期误差且不扰动长期不变特征？本节给出数学形式，核心已在 Lean 机械化。

### 3.13.1 语义约定：慢 = 时间不变，快 = 时间相关

本框架把 §3.11 的「慢/快谱分离」按**语义**重标注（这是融合的关键取舍，不再是单纯的大/小特征值）：

- **慢特征**（时间无关 / 弱相关）：特征值 $a_s$ 接近 $1$，$M$ 作用近似保持 → 对应时间不变摘要 $z^*=(I-M)^{-1}\bar x$（§3.12.2 的文字对齐目标）。
- **快特征**（时间相关 / 短期状态）：特征值 $a_f$ 接近谱夹层下界 $\delta$，$M$ 作用快速衰减 → 对应瞬态运动 / 变化（§3.12.2 的时间变分量 $\sum M^{t-1-i}(x_i-\bar x)$）。

### 3.13.2 机制一：慢特征保护（谱正则，抬升长程记忆下界）

**数学形式**：把慢维特征值从 $a_s$ 抬升到 $a_s'\in[a_s,1)$，快维不变。即受保护转移 $\tilde M$ 的慢维特征值为 $a_s'$（仍 $<1$，保收缩）。这是**对角缩放**（保护算子 $P$ 在慢维 $\times(a_s'/a_s)\ge1$，快维 $\times1$），不引入新维度、不改算子结构。

- **`slow_retention_lifted`**：$0\le a_s\le a_s'\Rightarrow a_s^k\le a_s'^k$。逐 horizon $k$ 的留存下界由 $a_s^k$ **抬升**到 $a_s'^k$——这正是「长程记忆下界抬升」的逐点形式：慢特征不再被收缩以 $a_s^k\to0$ 湮灭，而是以更慢的 $a_s'^k$ 留存。
- **`protected_slow_still_contracting`**：$a_s'\in[0,1)$ 时 $a_s'^k<1$（$k>0$），只说明幂衰减和 $\rho(M)<1$；**不自动保持谱夹层上界**。若要求 $\delta<\tilde a_i<1-\gamma$，还必须分别验证 $a_s'<1-\gamma$ 和下界 $\delta<a_s'$（后者可由 $a_s\ge\delta$、$a_s'\ge a_s$ 继承）。
- **`slow_fast_gap_widened`**：$a_s^k-a_f^k\le a_s'^k-a_f^k$——慢（保留）与快（衰减）的留存**差距被拉大**，分离被强化（§3.11 `fast_slow_ratio` 的「保护强化」版本，用差值避开除法）。

**取舍**：$a_s'\to1^-$ 换取更长留存，但减慢收敛（§3.11 `rate_mono_stride` 的对偶）。$a_s'$ 是「留存 vs 收敛」的旋钮——这是把 §3.11 的「分层」降级为「单旋钮谱正则」的关键：不引入独立层，只调一个超参。

### 3.13.3 机制二：快特征门控自反馈（修正短期、放过长期）

**数学形式**：自反馈修正 $F=C\circ\Pi_f$（`gatedFeedback`）——修正算子 $C$ 先经快投影 $\Pi_f$ **门控**，只作用于快（时间相关）子空间。

- **`feedback_spares_slow`**：$\forall z,\ \Pi_f(\Pi_s z)=0\Rightarrow F(\Pi_s z)=0$——自反馈对慢（时间无关）特征**零扰动**，长程不变内容被保护。
- **`feedback_correction_decays`**：快特征值 $a_f\in[0,1)$ 的修正 $a_f^k\to0$——自反馈的修正**随 horizon 衰减**，只修正近期（短期）误差。

**自反馈模式（§5）下的行为**：短期误差（快子空间）被 $F$ 及时修正；长期不变特征（慢子空间）不受 $F$ 扰动——即「自反馈修正短期、对长程无关特征影响变小（此处为 0）」。这满足用户对自反馈的期望：短期闭环校正有效，长期不变内容不被误改。

### 3.13.4 融合的正确性（对照框架契约）

1. **Z 连续、单空间**：保护与门控都是线性算子，不引入量化 / 新维度，时间仍折进递归（§3.12），有损只在 token 层 ρ压缩——符合 §2.6「有损只在 token 层」契约。
2. **收缩契约**：保护后仍 $\rho<1$（`protected_slow_still_contracting`），不动点收敛（§3.7.1）与 PSCO 关联扫描（§3.7.3）全部继承。
3. **反塌缩**：快维自反馈修正衰减但不恒零（`feedback_correction_decays`），慢维保护防时间不变摘要被收缩湮灭（`slow_retention_lifted`）——双向反塌缩。
4. **GPU 友善**：保护 = 逐元素对角缩放，门控 = 投影复合，均为逐元素 / 线性算子，可并入 PSCO 扫描的幺半群元（§3.7.3），无新增 kernel，`torch.compile` 自动融合。

### 3.13.5 边界（诚实）

- 慢/快谱分裂阈值 $\theta$、保护强度 $a_s'$ 是超参（分析 / 设计量，未机械化）；Lean 已证的是其**代数核心**：留存抬升（`slow_retention_lifted`）、差距拉大（`slow_fast_gap_widened`）、修正衰减（`feedback_correction_decays`）、慢子空间零扰动（`feedback_spares_slow`）。
- 投影 $\Pi_s/\Pi_f$ 的「正交分解」只用假设 $\forall z,\ \Pi_f(\Pi_s z)=0$ 表达（`feedback_spares_slow`），未要求具体正交基——保持抽象、与任意实现解耦。
- 融合是**单 Z 骨架上的谱正则 + 门控**，**不是**引入显式多层（避开 §3.11 独立层参数陷阱），也**不是**丢弃快特征（快维仍存在并承载短期状态，只由自反馈修正、由 ρ压缩在 token 层有损）。

---

## 3.14 ZHierarchy：全 Z 逐维软门控（机制二的推广）

> **问题**：§3.13 的机制二用**二值**投影 $\Pi_f$ 门控（快维权重 1、慢维权重 0）。能否推广到**所有 Z 维度**——每一维独立拥有自己的门控权重 $p_i\in[0,1]$（软门控），即「全 Z 逐维分层」？其优缺点、GPU 友善性、以及与现行架构其它数学原理是否有冲突？本节给出数学形式，命名 **ZHierarchy**，并已 Lean 机械化（含谱夹层相容性检查，§3.14.6）。

### 3.14.1 数学形式：对角门控 diag(p)

把 §3.13 的二值门控 $F=C\circ\Pi_f$ 推广为**对角门控** $G=\operatorname{diag}(p)$：

$$(G z)_i \;=\; p_i\, z_i,\qquad p_i\in[0,1]$$

反馈算子 $F=C\circ G$。$p_i=0$ 表示维度 $i$ 被完全保护（慢特征，反馈零扰动）；$p_i=1$ 表示全修正（快特征）；$0<p_i<1$ 连续调节。二值门控是 $p_i\in\{0,1\}$ 的特例。

这同时把 §3.11 的「离散多时间尺度」与 §3.13 的「慢/快二分」统一为**逐维连续谱**：每个维度 $i$ 是独立的一层，拥有自己的 $($特征值 $a_i$, 门控权重 $p_i)$。

### 3.14.2 GPU 友善（已 Lean 机械化）

1. **逐点独立（embarrassingly parallel）**：`diagGate_pointwise` 证第 $i$ 维输出只依赖第 $i$ 维输入——各维度缩放无跨维数据依赖、无归约，可完全并行，逐元素 kernel 被 `torch.compile` 融合。
2. **门控可合并**：`diagGate_comp` 证 $\operatorname{diag}(p)\circ\operatorname{diag}(q)=\operatorname{diag}(p\cdot q)$——多个门控合并为单次逐元素缩放，并入 §3.7.3 PSCO 关联扫描的幺半群元时不破坏结合律（`comp_assoc`）、不新增扫描趟次，零额外开销。
3. **仍收缩**：`soft_gate_preserves_contraction` 证 $0\le a<1$、$0\le p\le1$ ⟹ $pa\in[0,1)$——全 Z 分层后仍 $\rho<1$，不动点收敛与 PSCO 扫描全部继承。

### 3.14.3 逐维性质（已 Lean 机械化）

- **逐维放过（推广 `feedback_spares_slow`）**：`diagGate_zero_dim` 证 $p_i=0\Rightarrow(Gz)_i=0$——慢维被完全保护。
- **逐维单调（反馈影响连续调节）**：`diagGate_mono` 证 $p_i\le q_i$、$0\le z_i$ ⟹ $(G_p z)_i\le(G_q z)_i$——门控权重越大反馈影响越大，$p_i$ 是「放过 $\leftrightarrow$ 全修正」的连续旋钮。

### 3.14.4 优缺点

**优点**：

1. **消除硬阈值**：§3.13 的慢/快二分依赖阈值 $\theta$，逐维软门控消除这一任意性，保留谱夹层全部信息。
2. **连续可微、可学习**：$p_i\in[0,1]$ 连续，可端到端学习 / 正则（二值 $\Pi_f$ 不可微）。
3. **全谱控制**：每个维度独立 $($留存 $a_i$, 反馈 $p_i)$，统一 §3.11 与 §3.13。
4. **GPU 友善**：见 §3.14.2。

**缺点**：

1. **$n$ 个超参**（每维 $p_i$），需学习门控或正则，优化 / 过拟合负担高于二值的单阈值 $\theta$。
2. **留存与反馈是两个旋钮**：软门控只控「反馈强度」，不直接抬升「留存」（留存由 $a_i$ 决定，需配 §3.13 机制一 `slow_retention_lifted`）。
3. **慢维反馈泄漏风险**：$p_i$ 未正确正则时，慢维 $p_i\not\to0$，长期不变特征会被反馈扰动——二值 $\Pi_f$ 的硬零更稳健。
4. **对角线假设**：$G=\operatorname{diag}(p)$ 要求 $M$ 可对角化（谱域理想化）；真实 $M$ 非对角时需先谱分解或子空间投影，增加实现复杂度。

### 3.14.5 边界（诚实）

- Lean 已证的是对角门控的**代数与有序核心**（逐点独立、可合并、逐维放过 / 单调、保收缩）；$p_i$ 的取值、阈值、学习方式为超参（未机械化）。
- $G=\operatorname{diag}(p)$ 在函数空间 $\iota\to K$ 上定义（逐维天然并行）；对抽象 $V$ 需先谱分解（§3.13.5 已注）。

### 3.14.6 与现行架构其它数学原理的冲突检查（已 Lean 机械化）

ZHierarchy 与 math.md 现行各契约逐条核对：

**无冲突**：

1. **$Z$ 连续、单一、不量化**（§2.6）：$G=\operatorname{diag}(p)$ 是线性缩放，连续、不量化——不违反「有损只在 token 层」契约。
2. **收缩 $\rho<1$**（§3.7.1）：`soft_gate_preserves_contraction` 证 $pa\in[0,1)$——全 Z 分层仍收缩，不动点收敛（Banach）继承。
3. **仿射幺半群结合律 / PSCO 并行扫描**（§3.7.3）：`diagGate_comp` 证门控可合并为单次逐元素缩放，`comp_assoc` 保持——扫描正确性不受影响。
4. **反塌缩**（§2.9/§2.10/§3.10）：快维 $p_i=1$ 保留反馈修正、慢维 $p_i=0$ 由 $M$ 驱动留存——门控只控制反馈、不删减 $M$ 的作用，故不塌缩任何维度的状态演化。
5. **隐式时间**（§3.12）：$p_i$ 时间无关（静态），$G$ 不干扰升幂卷积闭式 $M^t Z^{(0)}+\sum_{i<t}M^{t-1-i}x_i$。

**一个必须满足的条件（冲突点，已证充要条件）**：

- **谱夹层下界 $\delta<\tilde a_i$**（§3.7.3）：`gate_preserves_lower_bound` 证 $0<\delta\le a$ 时 $\delta<pa\iff\delta/a<p$。即**若把门控作用到转移 $M$ 上**（把特征值 $a$ 缩为 $pa$），要保持下界必须 $p>\delta/a$（因 $a\ge\delta$ 故 $\delta/a\le1$，是真实约束）。**ZHierarchy 的设计是门控只作用于反馈**（不缩放 $M$ 的特征值），故下界不受触碰；上界 `gate_preserves_upper_bound` 证 $0\le a<u$、$p\le1$ ⟹ $pa<u$（$u=1-\gamma$），始终成立。

**一个范围假设（非定理，诚实标注）**：

- **对角线假设**：$G=\operatorname{diag}(p)$ 的「逐维」只在 $M$ 可对角化时良定义。核心框架的 PSCO（§3.7.3）对抽象 $V$ 成立（不要求对角化）；ZHierarchy 引入「可对角化」这一更强假设，是唯一超出核心框架的前提，需在实现时先谱分解或子空间投影（§3.13.5 已注）。

---

## 3.15 离散算子：Z 空间的算子支持离散变换吗

**问题。** §2.6 与 AGENTS 硬约束规定 $Z$ 是**连续**空间，且「有损只在 token 层，$Z$ 内不引入语义量化瓶颈」。但世界中的抽象概念（范畴、规则、模式切换、离散决策）未必都是连续算子变换——有时需要「离散算子」。本节回答：在本框架下，$Z$ 上的算子族是否允许离散变换？结论是：**允许，但「离散」只能落在算子的控制 / 选择结构上，不能落在 $Z$ 的值空间上**。形式化见 [lean-math/LeanMath/Reasoning/DiscreteOperator.lean](file:///home/simon-ma/JEPA/lean-math/LeanMath/Reasoning/DiscreteOperator.lean)（`lake build` 通过，无 `sorry`/`axiom`）。

### 3.15.1 先消歧：「离散算子」是三种不同的东西

「离散算子」一词掩盖了三个数学对象，它们与框架两条硬约束（$Z$ 连续、不引入语义量化瓶颈）的兼容性完全不同：

| 种类 | 数学形式 | 像空间 | 是否瓶颈 | 是否连续 | 框架兼容性 |
|---|---|---|---|---|---|
| Kind 1：瓶颈离散 | $f:Z\to Z$，$\operatorname{im}f$ 有限（量化到有限码本） | 有限集 | **是** | 否（无限 $Z$ 上必非单射） | **禁止** |
| Kind 2：结构离散 / 模式开关 | $\psi(z)=\psi_{c(z)}(z)$，$c:Z\to\iota$（$\iota$ 有限）选分支 | 连续（各分支 $Z\to Z$） | 否（胞内单射） | 否（决策边界跳变） | **允许** |
| Kind 3：软离散松弛 | $z\mapsto\sum_{i\in s} w_i(z)\,\psi_i(z)$，$w_i\ge0,\ \sum w_i=1$ | 连续 | 否 | **是**（有限和保连续） | **允许**（可训练 / 收缩体制） |

### 3.15.2 Kind 1 = 量化，被硬约束精确禁止

把 $Z$ 打到有限码本的算子正是「$Z$ 内的语义量化瓶颈」。这是 [InfoTheory/Lossy.lean](file:///home/simon-ma/JEPA/lean-math/LeanMath/InfoTheory/Lossy.lean) 鸽笼（命题 1）在「算子作用于 $Z$ 自身」上的推广：

> **定理 A**（`Reasoning/DiscreteOperator.lean` : `finite_image_noninjective_of_infinite`）：若 $Z$ 无限，$f:Z\to Z$ 的像有限（`IsFiniteImage f`，即量化），则 $f$ 必非单射：
> $$\exists z_1\neq z_2,\quad f(z_1)=f(z_2),$$
> 丢失 $H(Z\mid f(Z))$——这正是 AGENTS 禁止的对象。无论写成 `argmax`、VQ 还是最近邻投影，**有限像的算子就是量化算子**。

注意 Kind 1 的「离散」是**值空间**离散（像坍到有限点集）——这是被禁的。下面两种的「离散」是**控制结构**离散（选哪个分支 / 哪条路径），值空间仍是连续的 $Z$。

### 3.15.3 Kind 2 = 模式开关：离散在控制，连续在值

定义**模式开关算子**：选择子 $c:Z\to\iota$ 决定走哪个连续分支 $\psi_i:Z\to Z$，

$$\psi(z)=\psi_{c(z)}(z). \tag{32}$$

$\iota$ 有限时即「有限离散模式」。它在决策边界 $\{z:c(z)\text{ 跳变}\}$ 处不连续，但满足三条关键性质，因此与框架契约兼容：

**(1) 不量化 $Z$（无瓶颈）。** 每个分支 $\psi_i:Z\to Z$ 单射时，同一选模式胞内不碰撞：

> **定理 C**（`Reasoning/DiscreteOperator.lean` : `injective_on_cells`）：若各分支单射，则
> $$c(z_1)=c(z_2)\ \wedge\ \psi(z_1)=\psi(z_2)\ \Longrightarrow\ z_1=z_2.$$
> 对比定理 A：瓶颈算子在全 $Z$ 上任意碰撞；开关算子只在不同胞之间可能碰撞（那是「不同模式被映射到同一状态」，是语义合并而非信息丢失），**胞内保持可逆** ⇒ 不引入量化瓶颈。

**(2) 构成 $\Omega$ 的子幺半群（复合封闭）。** 两个开关的复合仍是开关，索引取乘积类型 $\iota_1\times\iota_2$（胞被细分）：

> **定理 B**（`Reasoning/DiscreteOperator.lean` : `comp_apply` / `comp_finite` / `idOp_finite`）：有限模式开关在复合下封闭、含恒等元——它们构成 §3.9 式 (30) 算子幺半群 $\Omega$ 的一个**子幺半群**，与 `Reasoning/Semigroup.lean`（算子半群）、`Reasoning/Affine.lean`（PSCO 仿射幺半群）的封闭性结论一致。

**(3) 具体见证：`hardSwitch`。** 构造一个最简单的 Kind 2 算子（`hardSwitch : ℝ → ℝ`，$x\mapsto x+1$ 若 $x\ge0$ 否则 $x-1$），Lean 证明：
- 像为 $(-\infty,-1)\cup[1,\infty)$，**无限** ⇒ `¬ IsFiniteImage hardSwitch`（**不是** Kind 1 瓶颈）；
- 在 $0$ 处**不连续**（取负序列 $-1/(n+2)\to0^-$，像趋于 $-1\neq1=hardSwitch(0)$）。

它证明：**离散算子不必量化 $Z$**——不连续可以，只要像不坍到有限集。

### 3.15.4 Kind 3 = 软离散松弛：安全上匝道

把硬选择替换为软权重 $w_i(z)\ge0,\ \sum_i w_i(z)=1$（softmax / sigmoid 路由）：

$$z\ \longmapsto\ \sum_{i\in s} w_i(z)\cdot\psi_i(z). \tag{33}$$

> **定理 D**（`Reasoning/DiscreteOperator.lean` : `soft_mixture_continuous`）：有限个连续映射的加权和仍连续，故 Kind 3 是连续算子；是否可微还取决于权重和分支的可微性。**各分支收缩并不自动保证状态依赖权重的混合仍收缩**：$w_i(z)$ 随 $z$ 变化会额外产生路由差项。只有固定权重，或另给权重 Lipschitz 常数、分支输出有界等条件，才能估计混合算子的 Lipschitz 常数。温度 $T\to0$ 恢复硬开关也需“唯一最大 logit”等条件；并列时极限取决于具体路由规则。

这是工程上的「连续化上匝道」：可先利用连续路由训练，但“处于可收缩体制、具有唯一不动点”必须对具体路由另行证明，不能仅由 Kind 3 的连续性推出；推理硬化后也不再继承全局收缩保证。

### 3.15.5 边界（诚实）：硬开关破坏全局收缩

Kind 2 的硬开关不连续 ⇒ 不可能是 Lipschitz ⇒ 不可能是全局收缩映射 ⇒ **Banach 全局不动点定理不直接适用**：

> **定理 E**（`Reasoning/DiscreteOperator.lean` : `lipschitz_implies_continuous` / `discontinuous_not_lipschitz`）：Lipschitz（含收缩 $K<1$）映射必连续；其逆否——`hardSwitch` 不连续 ⇒ 对任意常数 $K$ 都不是 `LipschitzWith K` ⇒ 不是收缩映射。

因此 §3.7.1 / §3.10 依赖的「全局收缩 ⇒ 唯一全局不动点」对硬开关不成立。但在**胞前向不变、胞完备、分支在胞上收缩**的条件下，`cell_fixedPoint` / `cell_fixedPoint_of_continuous_sel` 已证明胞内**存在**不动点；收缩性通常还可给出唯一性，但当前 theorem 的返回类型只包含存在性，不能写成“Lean 已证唯一”。连续选择子版本要求选择子连续且指标空间 T1，并不直接适用于一般硬开关；开胞（如半开区间的负侧）还需先取闭包或另证完备。这与 §3.9 的算子谱系相容：硬开关扩展了 $\Omega$（$L_3$ 一般算子 $\Psi(\cdot,\omega)$ 的模式选择结构），但不进入 $L_2$ 收缩子族的全局收敛保证；Kind 3 软松弛只证明连续性；是否属于 $L_2$ 收缩子族需对具体权重另行证明。

### 3.15.6 契约核对（对照 AGENTS 规则与 math.md 既有前提）

逐条核对本框架硬约束：

1. **$Z$ 保持连续、不引入语义量化瓶颈**（§2.6 / AGENTS）：Kind 1 因有限像而违反（定理 A），被禁；Kind 2/3 的值空间仍是连续 $Z$。但“像不坍到有限集”只由具体 witness 或分支单射支持，并非所有软混合的一般定理；连续凸组合也可能把某些输入压到单点。故只能说在胞内单射/非有限像等已证情形下不引入有限码本瓶颈。
2. **有损只在 token 层**：token 离散损失 $g:Z\to\mathcal V^L$（命题 1）作用在**输出 token 层**；本节讨论的是 $Z$ 内部算子 $Z\to Z$。Kind 2/3 不触碰 token 层契约，Kind 1 则是把 token 层的有损性错误地搬回 $Z$ 内部——这正是它被禁的原因。
3. **反塌缩**（§2.9/§2.10/§3.10）：分支单射 ⇒ 胞内不碰撞（定理 C）；模式分离保证不同 $c$ 选择的状态演化不被强行等同。软松弛是逐点凸组合，但连续性和凸性本身不排除常数输出或分布塌缩；是否保持非塌缩需另证。
4. **算子幺半群 $\Omega$ 复合封闭**（§3.9 式 30）：开关复合仍是开关（定理 B），构成子幺半群；软混合是有限和，与连续仿射族相容。**不违反**。
5. **收缩 / 不动点收敛**（§3.7.1 $\rho<1$，§3.10）：Kind 3 保持连续，但连续性不蕴含收缩；状态依赖软路由需额外 Lipschitz 条件。Kind 2 硬开关破坏全局 Lipschitz（定理 E），只在胞不变、胞完备等条件下有胞内存在性定理。这是**已知边界**，非契约破坏——§3.9 的 $L_2$ 收缩子族本就只覆盖连续收缩算子，硬开关属于 $L_3$ 一般算子的扩展。

### 3.15.7 结论

$Z$ 空间的算子**支持离散变换**，前提是把「离散」理解为**算子的控制 / 路由结构**（选哪个连续分支、走哪条路径），而非**$Z$ 值空间的量化**：

- 量化 $Z$ 到有限码本（Kind 1）= 在 $Z$ 内引入语义量化瓶颈，被硬约束精确禁止（定理 A，命题 1 的算子内推广）；
- 模式开关（Kind 2）：不连续、但像连续、胞内单射、复合成子幺半群（定理 B/C），是合法扩展；
- 软松弛（Kind 3）：有限加权和保连续（定理 D），可训练；收缩性需对具体路由另证；
- 硬开关破坏全局收缩（定理 E），只在胞前向不变且胞完备等条件下继承胞内不动点存在性——这是诚实边界。

这与 §3.9 算子谱系一致：$\Omega$ 本就定义为 $Z\to Z$ 的自映射幺半群，模式开关是其（可能不连续的）子族，软松弛可能落在收缩子族内，但不是仅由“连续凸组合”自动成立。离散 token 损失仍只发生在 token 层（命题 1），不回溯进 $Z$。

---

## 3.16 液态时间常数：把 LNN 连续时间动力学注入 Z 隐式时间轴的瞬态段

> **【状态】** 仅数学推导 + Lean 形式化验证（[`lean-math/LeanMath/Reasoning/LiquidTransient.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Reasoning/LiquidTransient.lean)），**未落地到模型代码**。落地需先过本门禁再实现；本节只回答「是否可行」。

### 3.16.1 动机与问题

LNN / CfC 的连续时间动力学由 LTC ODE 描述：

$$\dot h = -\frac{1}{\tau}\big(h - g(h, x)\big), \qquad \tau > 0.$$

其离散化（指数欧拉 / 精确半离散）给出逐时变系数的仿射递推：

$$Z^{(t+1)} = Z^{(t)} + \lambda_t \odot \big(f(Z^{(t)}, x_t) - Z^{(t)}\big) = \alpha_t \cdot Z^{(t)} + \beta_t,$$

其中液态保留因子 $\lambda_t = 1 - e^{-\Delta t/\tau_t}$、收缩系数 $\alpha_t = 1 - \lambda_t = e^{-\Delta t/\tau_t}$，偏移 $\beta_t = \lambda_t f(Z^{(t)}, x_t)$。

§3.12 的 Z 隐式时间轴是「**恒定** $M$ + 变输入 $x_t$」：$Z^{(t)} = M^t Z^{(0)} + \sum_{i<t} M^{t-1-i} x_i$，依赖 $M$ 恒定才能用算子幂与几何级数闭式（`TemporalHierarchy.fast_decay` 等明确要求恒定 $a$）。液态时间常数把它推广为「**变算子** $M_t$ + 变输入 $b_t$」——每步收缩系数从恒定 $a_h$ 换成逐时 $\alpha_t$（而 $\lambda_t=1-\alpha_t$ 是新信息/残差分支的保留因子）。

**核心问题**（用户提出）：变系数下，谱夹层对**保留因子** $\lambda_t$ 或**收缩系数** $\alpha_t=1-\lambda_t$ 每步成立时，是否仍足以保证 (a) 收敛 + (b) 反塌缩？必须先统一这两个变量：Lean 的命题 2/3 对 $\alpha_t$ 给出上、下界，不能把同一区间同时套到 $\lambda_t$ 上。

### 3.16.2 连续 → 离散桥接：离散化自动落在 $(0,1)$

**命题 0（离散化界）**：$\Delta t > 0,\ \tau > 0 \Rightarrow \lambda = 1 - e^{-\Delta t/\tau} \in (0, 1)$，等价地 $\alpha = e^{-\Delta t/\tau} \in (0, 1)$。

即 LTC ODE 离散化后每步系数**天然**落在 $(0,1)$：下界 $\lambda > 0 \iff \alpha < 1$（保收敛）、上界 $\lambda < 1 \iff \alpha > 0$（防单步塌缩）。工程上再用 sigmoid 把 $\lambda$ 夹到 $[\gamma, 1-\delta]$ 取得**一致常数**（命题 2 / 3 所需）。这是「液态动力学不破坏谱夹层」的桥接，无需额外假设。

Lean：`liquidFactor_in_unit_interval` / `contractionCoeff_in_unit_interval`。

### 3.16.3 变系数递推闭式（推广 §3.12）

**命题 1（变系数闭式）**：对任意序列 $M_t : V \to V$（线性）、$b_t \in V$，递推 $Z^{(t+1)} = M_t Z^{(t)} + b_t$ 的闭式为

$$Z^{(t)} = \Big(\prod_{i<t} M_i\Big)\, Z^{(0)} + \sum_{i<t}\Big(\prod_{j=i+1}^{t-1} M_j\Big)\, b_i,$$

其中空积 $= \mathrm{id}$（前缀有序积，最新在左）。

这是 §3.12 `iterateSeq_eq_closedForm` 的**严格推广**：当 $M_t \equiv M$ 恒定时，前缀积退化为 $M^t$、卷积和退化为 $\sum_{i<t} M^{t-1-i} b_i$，即原定理（`varying_reduces_to_constant` 证明此退化，无重复证明）。

**推论（扫描合法性）**：当 $\lambda_t$ 只依赖输入 $x_t$（**状态独立**）时，$(M_t, b_t)$ 是已知序列 ⇒ §3.7.3 仿射幺半群 `Aff` 的前缀扫描仍适用，$O(\log T)$ 并行深度保持。**状态依赖**的 $\lambda_t(Z^{(t)})$ 使 $M_t$ 依赖前步输出，破坏此性质（见 §3.16.6 死胡同）。

Lean：`iterateVary_eq_closedForm` / `varying_reduces_to_constant`。

### 3.16.4 逐点上界 ⇒ 前缀积 → 0（收敛方向 ✅）

**命题 2（逐点上界保收敛）**：若每步 $0 \le \alpha_t \le c < 1$（谱夹层上界 $\alpha_t \le 1-\gamma$ 逐点成立，取一致常数 $c = 1-\gamma$），则齐次转移的前缀积

$$\prod_{i<t} \alpha_i \longrightarrow 0 \quad (t \to \infty).$$

关键：**无需 $\alpha_t$ 恒定**——一致上界 $\alpha_t\le c<1$ 足以使**齐次转移**的前缀积趋于 0。若用谱夹层参数表示，应写 $\alpha_t\in(\delta_a,1-\gamma_a)$（或直接 $\alpha_t\le1-\gamma_a$），不能写 $\lambda_t\in(\delta,1-\gamma)$ 后直接得到 $\alpha_t\le1-\gamma$。对含时变偏移 $\beta_t$ 的完整仿射轨迹，还需额外的有界性/求和条件才能讨论收敛；一般时变算子也没有单一不动点。

Lean：`product_tendsto_zero_of_pointwise_upper_bound`。

### 3.16.5 逐点下界 ⇒ 单步单射（反塌缩方向 ✅）

**命题 3（逐点下界保单步单射）**：对对角 / 逐元素液态单步映射 $(\mathrm{liquidStep}\,\alpha\,\beta\,z)_i = \alpha_i z_i + \beta_i$，若 $\forall i,\ \alpha_i \ge \delta > 0$（谱夹层下界逐点成立），则该步映射**单射**：不同输入 $z_1 \ne z_2$ 在一步内不会被映到同一点。

这是 `make_contractive_a` 下界 $\delta$（防 $a \to 0$ 一步把所有 $Z$ 拉到 $b$）的逐时版本。逐点 $\delta > 0$ 已足够，无需恒定 $\alpha$。正面回答反塌缩（防单步塌缩）方向。

Lean：`liquidStep_injective_of_nonzero` / `nonzero_of_lower_bound`。

### 3.16.6 诚实边界：状态依赖 $\lambda_t(Z)$ 破坏结合律扫描（死胡同标注）

**死胡同**：若 $\lambda_t$ 依赖当前状态 $Z^{(t)}$（液态网络的原始形态 $\tau(h, x)$ 即如此），则 $M_t$ 依赖前步输出。此时：

1. **前缀扫描的「元固定」假设破裂**：PSCO `associative_scan` 要求复合元 $(a, b)$ 与状态无关（仅依赖位置 / 输入），才能并行归约；$M_t = M(Z^{(t)})$ 使每步的算子取决于尚未算出的输出，扫描退化为串行（与朴素展开同深度 $O(T)$），无加速收益。
2. **闭式不再是前缀积形式**：命题 1 的归纳依赖 $M_t$ 对 $t$ 是已知序列；状态依赖时 $M_t$ 是 $Z^{(t)}$ 的函数，闭式坍塌为不可并行化的递推。
3. **收敛 / 反塌缩命题仍成立但不可并行**：命题 2（上界 → 前缀积 → 0）与命题 3（下界 → 单射）对状态依赖系数**逐点**仍成立（证明只用到每步 $\alpha_t$ 的界，不要求其来源），但失去了 PSCO 的 $O(\log T)$ 并行性。

**结论**：只有**输入依赖但状态独立**的 $\lambda_t(x_t)$ 是扫描兼容的安全形态。这与 `psco.py` 现有 `make_contractive_a`（位置 / 输入依赖、状态无关）完全同构，可直接复用。状态依赖液态动力学若要保留，必须局限在**串行瞬态段**（本来就是 $O(T)$ 串行），不能放进渐近段扫描——这正是「只改瞬态段」的代数根因。

### 3.16.7 非线性 Lipschitz 界（残差 MLP 情形）

瞬态段若带 `residual_mlp`，$f$ 是非线性的。用 Lipschitz 框架：

**命题 4（液态映射 Lipschitz 常数）**：设 $f$ 是 $\mathrm{LipschitzWith}\ L_f$、$\lambda \in [0, 1]$，则

$$F(z) = (1-\lambda)\,z + \lambda\,f(z)$$

是 $\mathrm{LipschitzWith}\big((1-\lambda) + \lambda L_f\big)$。

- 线性骨架（$f$ 为常值偏移，$L_f = 0$）：常数 $= 1-\lambda < 1$（$\lambda > 0$），与命题 2 上界一致；
- 残差 MLP 情形：需 $f$ 自身收缩（$L_f < 1$，如谱归一化）才严格收缩。

**命题 4b（严格收缩）**：$\lambda > 0$ 且 $L_f < 1 \Rightarrow (1-\lambda) + \lambda L_f < 1$。故 $m$ 步瞬态段复合仍严格收缩，可安全馈入恒定 $M$ 的渐近段扫描。

Lean：`liquid_map_lipschitz` / `liquid_map_strictly_contracting`。

### 3.16.8 混合架构良定：液态瞬态段 ∘ 恒定 $M$ 渐近段仍收缩

**命题 5（混合复合）**：液态瞬态段 $T$（Lipschitz $K_t < 1$）后接恒定 $M$ 渐近段 $A$（Lipschitz $K_a < 1$），复合 $A \circ T$ 仍是严格收缩（常数 $K_t K_a < 1$）⇒ 整个 `PsiLayer` 的不动点收敛由两段各自继承。

这直接实例化 `Contractive.contraction_comp_contracting`，说明把液态动力学**局限在瞬态段**不破坏 §3.7.3 渐近段的 PSCO 扫描与收敛契约。

Lean：`transient_asymptotic_composition`。

### 3.16.9 契约核对（对照 AGENTS 规则与 math.md 既有前提）

1. **$Z$ 保持连续、不引入语义量化瓶颈**（§2.6 / AGENTS）：液态递推是 $Z \to Z$ 的连续仿射 / Lipschitz 映射（命题 0 / 4），值域始终是连续 $Z$，无量化。✅ 不违反。
2. **反塌缩**（§2.9 / §2.10 / §3.10 / §3.15）：逐点下界 $\delta > 0$ ⇒ 单步单射（命题 3），不同输入不被一步映到同一点；谱夹层机制与 §3.14 `gate_preserves_lower_bound` 同构。✅ 不违反。
3. **算子幺半群 $\Omega$ 复合封闭**（§3.9 式 30）：输入依赖液态系数 $(M_t, b_t)$ 是 `Aff` 元素，前缀扫描复合封闭（§3.7.3）；状态依赖情形不属于可扫描子族（§3.16.6）。✅ 不违反（在合法子族内）。
4. **收缩 / 不动点收敛**（§3.7.1 $\rho < 1$，§3.7.3，§3.10）：逐点上界 $c < 1$ ⇒ 前缀积 → 0（命题 2）；液态瞬态段 + 渐近段复合仍收缩（命题 5）。✅ 不违反。
5. **GPU 友善 / 三档伸缩**：液态因子 $\lambda_t$ 是逐元素 sigmoid，与 `psco.make_contractive_a` 同路径（逐元素 op，无新 kernel）；输入依赖时仍走 PSCO Hillis-Steele 扫描（FlashAttention 级并行）；仅瞬态段（默认 2 步）串行，是常数开销。三档共用同一实现，无 GPU-only 依赖。✅ 满足。

### 3.16.10 结论与已排除方向（死胡同留档）

**结论（限定版）**：液态时间常数可作为 `PsiLayer` **瞬态段**的候选结构。对收缩系数 $\alpha_t$，一致上界 $\alpha_t\le c<1$ 保证齐次前缀积趋于 0，逐点下界 $\alpha_t\ge\delta_a>0$ 保证单步单射；若改用保留因子 $\lambda_t=1-\alpha_t$，对应条件应写成 $\gamma_a\le\lambda_t\le1-\delta_a$，不能混用同一区间。完整输入驱动仿射轨迹的收敛未由命题 2 证明；液态瞬态段与恒定 $M$ 渐近段的复合收缩则要求液态段本身满足 Lipschitz 常数 $K_t<1$。这是 §3.12 恒定-$M$ 闭式在**已知时变系数序列**下的推广（命题 1），不是任意状态依赖系统的并行扫描或收敛保证。落地形态：$\lambda_t$ 取**输入依赖但状态独立**（扫描兼容），局限在瞬态段。

**已排除的方向（死胡同，不再 pursue）**：

- **液态动力学放进渐近段 PSCO 扫描**：状态依赖 $\lambda_t(Z)$ 破坏扫描结合律与闭式（§3.16.6），退化为串行，无加速；输入依赖虽可扫描但与现有恒定 $a_h$ 渐近段相比无新收益（渐近段本就是 $O(\log T)$）。
- **用 CfC 替换编码器主干**：丧失现有 `transformers` 成熟主干的表达力与 kernel 成熟度，且 CfC 的连续时间求解器在 GPU 上无高效融合路径，违反「GPU 友善 / 三档伸缩」规则。
- **用连续时间优化 PSCO 速度**：PSCO 的 cumprod 路径已是最简并行形式（Hillis-Steele），连续时间 ODE 求解（如欧拉 / RK）反而是串行多步，无速度收益；唯一潜在收益是内容自适应 stride，但需新 Lean 证明 + A/B，当前不做。

---

## 4. 阶段三 · 解码：表征空间 → 多模态输出

> **【实现状态】** §4.1 的 Flow Matching（线性插值 OT 路径、速度场回归、时间嵌入、Euler 采样、软投影 retraction §4.1.7、条件流 §4.1.8）与 §4.2 的解码已在当前实现落地并接入默认训练/采样（`cfg.flow_enabled` / `flow_cond_enabled` / `psi_enabled` 默认 `True`，见 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) `forward_losses` 与 [inference/run.py](file:///home/simon-ma/JEPA/inference/run.py) `euler_sample + make_projection`）。**尚未落地的是 §3.9 式 29 的「生成 = D(Ψ(Z))」路径**：算子 Ψ 的不动点 $z^*=\Psi(Z)$ 目前只在潜空间损失（readout/var/stop/consist，§3.7）中使用，从不送入解码器——解码器只接收原始编码 $Z$（重建）与跨模态 $Z$（硬对齐），不接收 $\Psi(Z)$（生成）。故「算子 → 不动点 → 解码」的生成链路尚未接通；解码/生成路径的选型（自回归、MaskGIT、离散 diffusion 或 Flow）对「如何把 $z^*$ 渲染回 token」仍开放。

### 4.1 Flow Matching 潜空间生成

JEPA 阶段结束后冻结 $E_\theta$，潜空间被固定，Flow 只需拟合这个静止的数据分布。

#### 4.1.1 概率路径与线性（OT）插值

设 $p_0 = \mathcal{N}(0, I)$ 为噪声分布，$p_1$ 为目标编码器诱导的数据分布 $z_1 = E_\xi(x) \sim p_1$。Flow Matching 在两者之间构造一条概率路径 $p_t$（$t\in[0,1]$）。本模型采用**线性插值路径**：

$$z_t = (1-t)\,z_0 + t\,z_1, \qquad z_0 \sim p_0,\; z_1 \sim p_1,\; t \sim \mathcal{U}(0,1).$$

这是高斯与数据分布之间的直线插值路径，采用**独立耦合**（$z_0,z_1$ 各自独立采样，即 Rectified Flow 的默认设定），也是 Conditional Flow Matching 中最简单且稳定的选择。注意它**不是** OT 耦合——OT 是 reflow 迭代的极限（§4.1.5）。

#### 4.1.2 速度场与回归目标

对路径关于 $t$ 求导，得到该路径对应的**真实速度场**：

$$u_t(z_t) = \frac{d z_t}{d t} = z_1 - z_0.$$

源码中即 `velocity_target = target - noise`。模型学习一个条件速度场 $v_\psi(z_t, t, c)$ 去回归它，损失为均方误差：

$$\mathcal{L}_{\text{flow}} = \mathbb{E}_{t, z_0, z_1}\left[\left\| v_\psi(z_t, t, c) - (z_1 - z_0) \right\|^2\right].$$

条件 $c = E_\theta(x_c)$ 通过 `FlowBlock` 中的交叉注意力注入，使生成的潜变量与可见前缀一致。

#### 4.1.3 时间嵌入

连续时间 $t\in[0,1]$ 经正弦嵌入（标准 transformer 频率约定）后由 MLP 非线性化：

$$\mathrm{emb}(t) = \big[\sin(t\,f_j),\ \cos(t\,f_j)\big]_{j=0}^{d/2-1}, \qquad f_j = 10000^{-2j/d} = \exp\!\left(-\frac{2\ln 10000}{d}\,j\right),$$

频率按对数几何间隔从 $f_0=1$（最高频）降到 $f_{d/2-1}\approx 10000^{-1}$（最低频），覆盖多个数量级、同时捕捉时间的高频变化与低频趋势；再与 $z_t$ 相加后送入主干。

#### 4.1.4 Euler 采样：从噪声积分到潜变量

推理时求解由学习速度场定义的 ODE：

$$\frac{d z}{d t} = v_\psi(z, t, c), \qquad z(0) \sim \mathcal{N}(0, I),$$

用 Euler 法离散，步长 $\Delta t = 1/N$（$N$ = `inference_steps`）：

$$z_{k+1} = z_k + \Delta t \cdot v_\psi(z_k,\; k\Delta t,\; c), \qquad k = 0, 1, \dots, N-1.$$

终点 $z(1)$ 即为生成的连续潜变量 $\hat z$。随后经解码器量化为文本（见 §4.2）。

#### 4.1.5 曲率与直线性：CoT 潜流的最短路径

把 CoT 的潜态轨迹 $Z^{(0)}\to\cdots\to Z^{(N)}$ 看成一条潜流。**「曲线救国」说的是潜空间轨迹的弯曲，不是 token 数**：中间 $Z^{(i)}$ 全落在 $Z^{(0)}$ 到 $Z^{(N)}$ 的直线段上，token 再多潜流也是直的；绕出去再回来，token 再少也有曲率。

**数学刻画。** 轨迹 $z(t)$ 是测地线当且仅当零加速度：$\ddot z_t=0\iff z_t=(1-t)z_0+t z_1\iff v=\text{const}$。曲率 $\kappa$ 度量速度**方向**的改变；「曲线救国」即 $\ddot z_t\ne 0$、方向不断漂移。

**训练阶段：把速度场矫正成直线。** 三个手段：

1. **直线插值 + 独立耦合（§4.1.1 默认，Rectified Flow）**：训练目标本就取直线插值、回归恒定速度 $z_1-z_0$，从定义上把「直线」设为靶子；
2. **矫正流（Rectified Flow / ReFlow）**：迭代「拟合→沿拟合流重采样→再拟合」，每轮把路径拉直一点、运输成本单调降到 OT 下限——这是「把曲线救国的 CoT 逐轮拉直」的算法原型；
3. **直线性正则**：显式惩罚曲率 $\mathcal L_{\text{straight}}=\mathbb E_t\|\ddot z_t\|^2$，等价于惩罚偏离直线 $z_t-((1-t)z_0+t z_1)$。

绕路的中间步骤是「有曲率的训练信号」，训练目标是让 $\Psi_h$ 学会忽略绕路、直取答案；曲率是「冗余推理」的可微度量。

**推理阶段：少步/单步到位。** 直线流速度恒定 → 1 步 Euler 就落到答案（§4.1.4 的 $N$ 可蒸馏到 1–4 步）；弯曲流必须多步积分、每步沿弯走还可能离题。对 CoT 的推论：直线潜流意味着推理时可**不走完中间 token，直接 $\Psi^{(N)}$（或 $v_\psi$ 一步）跳到 $Z^{(N)}$**，中间 $g(Z^{(i)})$ 从「必要步骤」降级为「可选出口」（可解释性税）——与 §3.7 的「token 化是可选出口」一致。

**与不动点、$h$ 的统一。** 改分量方向沿轨迹恒定 = 测地线（最短流）；方向漂移 = 曲率（曲线救国）；改分量衰减到零 = 到达不动点（答案）。于是一句话：**训练 = 把 $h_{\text{change}}$ 的方向矫正到恒定（零曲率）；推理 = 沿这条恒向测地线一步走到 $h_{\text{change}}=0$ 的不动点。**

**把 Loop Transformer 的算子路径拉直：Rectified Flow 的 reflow。** §3.7.1 里 Loop Transformer 的循环 $Z^{(k+1)}=F_\theta(Z^{(k)};x)$ 定义了一条离散弯曲轨迹 $Z^{(0)}\to\cdots\to Z^{(L)}=Z^*$。把这条轨迹拉直正是 **Rectified Flow**（Liu et al., ICLR 2023）的 reflow 操作——取 (起点, 终点) 配对 $(Z^{(0)},Z^{(L)})$，训练速度场匹配 OT 直线的恒定速度：

$$\mathcal L_{\text{reflow}} = \mathbb E\left[\int_0^1\Big\|v_\theta(z_t,t) - \big(Z^{(L)} - Z^{(0)}\big)\Big\|^2\,dt\right],\qquad z_t = (1-t)Z^{(0)} + t\,Z^{(L)}. \tag{32}$$

沿 $v_\theta$ 积分得到的新轨迹 $z^{(1)}_t$ 比原循环轨迹更直；**reflow 可迭代**——用新轨迹端点再配对、再拟合，第 $k$ 轮的运输代价单调不增：

$$\mathbb E\int_0^1\big\|\dot z_t^{(k+1)}\big\|^2\,dt \;\le\; \mathbb E\int_0^1\big\|\dot z_t^{(k)}\big\|^2\,dt, \tag{33}$$

极限是 OT 直线（$\ddot z_t=0$、速度恒定），步数从 $L$ 折叠到 $O(1)$。这正是把 §3.7.1 的"循环 $L$ 步到不动点"折叠成"单步流到 $Z^*$"。但**代价**：直线把中间态推出文本纤维 $\mathcal{Z}_{\text{text}}$，$g(z_t)$ 是 argmax 硬凑出的无意义 token；曲线（CoT）贴着纤维走、每个 $g(Z^{(i)})$ 可表达。于是"拉直"是**曲率预算**旋钮——改分量主导 → 多轮 reflow → 零曲率、少步、不可解释（折叠）；读分量主导 → 保留曲率 + 纤维锚定正则 $\mathcal L_{\text{audit}}=\|Z^{(i)}-E(g(Z^{(i)}))\|^2$ 把中间态拉回纤维 → 多步、可解释（CoT）。reflow 次数是连续刻度，与本节的 $\mathcal L_{\text{straight}}$ 互补。

**Loop Transformer 与 DEQ 在隐式微分上的具体差异。** 二者都是"共享权重 / 不动点"架构，但反传不同，差异可精确写成一个 Neumann 级数。设 $J=\frac{\partial F_\theta}{\partial Z}\big|_{Z^*}$：

| 维度 | Loop Transformer（BPTT） | DEQ（隐式微分） |
|---|---|---|
| 前向 | 显式展开固定 $L$ 步（未必收敛） | 迭代到不动点 $Z^*$（收敛） |
| 反传 | BPTT 展开 $L$ 步，梯度沿共享权重求和 | 隐式函数定理，解伴随线性不动点 |
| 中间态 | 存 $O(L)$ 个激活 | 只存 $Z^*$，$O(1)$ 内存 |
| 关键量 | $\sum_{k=0}^{L-1}J^k$（截断） | $(I-J)^{-1}$（完整逆） |
| 收敛条件 | 防梯度消失 / 爆炸（深度 $L$） | $\rho(J)<1$（收缩） |

BPTT 走 $L$ 步的梯度是 Neumann 级数 $I+J+J^2+\cdots$ 的**截断**，DEQ 的 $(I-J)^{-1}$ 是它的**收敛极限**（忽略转置细节，转置形式见式 25）：

$$\nabla_\theta\mathcal L\Big|_{\text{BPTT},\,L} = \sum_{k=0}^{L-1} \frac{\partial\mathcal L}{\partial Z}\,J^k\,\frac{\partial F}{\partial\theta},\qquad
\nabla_\theta\mathcal L\Big|_{\text{DEQ}} = \frac{\partial\mathcal L}{\partial Z}\,(I-J)^{-1}\,\frac{\partial F}{\partial\theta}. \tag{34}$$

当 $\rho(J)<1$ 时后者是前者的 $L\to\infty$ 极限。对应到本框架：**有限步 CoT（$N$ 步）= Loop Transformer = 截断 Neumann 级数（有偏但可解释）；"结论 = 不动点" + DEQ = 完整逆（无偏但折叠）**。二者在 §3.7.1 的式 25 统一——式 25 的 $(I-\partial\Psi_h/\partial Z)^{-1}$ 正是把 §3.7 的 $N$ 步 rollout 求和推广到收敛极限。注意这层类比只在 $h$ 固定（$h_{\text{change}}\to0$）时严格成立，跨步演化的 $\Psi_{h^{(i)}}$ 不满足单算子 Neumann 级数。

**直线 → 测地线：非欧修正。** 本节"直线 / 零曲率"默认了 $\mathcal M$ 平坦且测地凸。按 §2.1.1，$\mathcal M$ 泛型弯曲，故"最短流"应重述为"$\mathcal M$ 上的测地流"，"零曲率"应指**零内在曲率**（沿切丛 $T\mathcal M$ 平行移动的方向恒定），而非零外在加速度 $\ddot z=0$；reflow 应重述为**测地整流**（geodesic rectification），极限是 OT 测地线而非欧氏直线。欧氏 reflow 只在局部（小测地球 / 低曲率）是一阶近似，全局会离开 $\mathcal M$。这条修正同时解释了 §3.7 的"曲线救国"：CoT 的中间步骤之所以"绕"，正是因为它贴着弯曲的 $\mathcal M$（可解码 / 可解释的流形）走，测地线在环境空间里看就是弯的。

#### 4.1.6 黎曼流匹配（Riemannian Flow Matching）备选：数学意义与 GPU 友好性

§4.1.2 的速度场回归目标 $z_1-z_0$ 是**欧氏直线速度**。但 §2.1.1 已证明 $\mathcal M$ 泛型弯曲，欧氏直线段 $[z_0,z_1]$ 会离开 $\mathcal M$（off-manifold，中途 $c(t)=\max_v p_\theta(v\mid z_t)$ 塌陷）。欧氏 FM 因此回归了一条**在可解码流形上不可行**的路径。

**数学意义。** 严谨推广是把 OT 直线换成流形测地线（§2.1.1 推论）：

$$z_t = \exp_{z_0}\!\big(t\cdot\log_{z_0}(z_1)\big),\qquad v_\psi \in T\mathcal M,$$

速度场活在切丛 $T\mathcal M$ 上，回归目标是测地速度（Chen & Lipman, ICLR 2024）。意义有三：

1. **生成路径始终在 $\mathcal M$ 上**：中间态 $z_t$ 全程可解码、$c(t)$ 平稳，生成质量高——欧氏直线则中途穿过 off-manifold 区；
2. **与 §4.1.5 自洽**：「最短流」应重述为测地流、「零曲率」指零内在曲率（切丛平行移动方向恒定），reflow 极限是 OT 测地线而非欧氏直线（§4.1.5 末段已点出此修正）；
3. **度量统一**：若 §2.2.6 的潜预测损失升级为拉回度量 $\mathbf G$，Flow 速度场回归也应同步用 $\mathbf G$——两处度量统一，避免「预测用黎曼、生成用欧氏」的新矛盾。

**GPU 友好性。** RFM 的代价集中在 $\exp_z$ / $\log_z$（指数/对数映射）的计算：

| 项 | 欧氏 FM（当前） | Riemannian FM |
|---|---|---|
| 回归目标 | $z_1-z_0$，$O(1)$ 逐元素 | 需解测地线 ODE $\ddot\gamma+\Gamma(\dot\gamma,\dot\gamma)=0$ |
| 采样 $z_t$ | 线性插值，$O(1)$ | $\exp_{z_0}(t\log_{z_0}z_1)$，数值积分 |
| 训练并行 | batch 全并行、零串行 | 每对 $(z_0,z_1)$ 独立解测地线，batch 内可并行向量化，但每条测地线是 $K$ 步串行积分 |
| 推理串行深度 | $O(N)$（Euler 步，与 $L$ 解耦） | $O(N\cdot K)$（每步 Euler 外再套测地积分） |

**关键瓶颈**：我们的 $\mathcal M$ 是**隐式定义**的（$\mathbf G=J_D^\top J_D$，无闭式 $\exp/\log$），每一步都要数值求解测地线方程，串行深度从 $O(N)$ 恶化到 $O(NK)$，且 $\mathbf G$ 随解码器漂移使测地线不稳定。因此 RFM **数学上更正确、GPU 上明显更贵**，仅在 $d$ 很小（如冒烟 $d=64$）或流形有闭式 $\exp/\log$（球面/双曲等）时才划算。当前建议：保持欧氏 FM，把 RFM 列为「当 off-manifold 生成退化（中途 $c(t)$ 塌陷）被实测观察到时」的备选，不强制切换。

#### 4.1.7 黎曼流匹配的 GPU 友好近似（retraction-based）

§4.1.6 指出 RFM 的瓶颈是 $\exp_z/\log_z$ 要数值解测地线 ODE，串行深度 $O(NK)$。但存在把「测地线」降级为「一阶 retraction」的近似族，代价从 $O(NK)$ 回到 $O(N)$、每步 $O(1)$，同时保留「路径始终在 $\mathcal M$ 上」的核心收益：

**retraction 定义。** $R_z:T_z\mathcal M\to\mathcal M$ 满足 $R_z(0)=z$ 且 $\frac{d}{dt}R_z(tv)\big|_{t=0}=v$，即与 $\exp_z$ 一阶一致。两条公理（仅 Fréchet 可微）只给出一阶 $R_z(v)=z+v+o(\|v\|)$；要升到二阶 $O(\|v\|^2)$ 需 $R_z$ 为 $C^2$（Taylor 余项被二次项控制）：
$$\exp_z(v) = R_z(v) + O(\|v\|^2)\quad(\text{当 }R_z\text{ 为 }C^2).$$

**GPU 友好的 retraction（软投影）定义。** $\mathcal M$ 隐式由量化器 $g$（argmax）定义。连续流每步用**软投影** retraction，把环境空间步进投影到 token 区分方向——即拉回度量 $\mathbf G=J_D^\top J_D$ 的像空间（$T_z\mathcal M=\operatorname{im}J_D^\top=\operatorname{im}\mathbf G$，§4.2(a)）：

$$R_z(v) = z + P_z v,\qquad P_z = J_D^+ J_D \in \mathbb R^{d\times d},$$

其中 $J_D\in\mathbb R^{|\mathcal V|\times d}$ 是读出层雅可比（第 $v$ 行为 $w_v^\top$，§4.2(a) 式 35），$J_D^+$ 为 Moore–Penrose 伪逆。$P_z$ 是 $\operatorname{im}J_D^\top$（token 区分方向）上的**正交投影**，四条性质：

1. $P_z^2=P_z$（幂等）、$P_z^\top=P_z$（对称）、$\operatorname{rank}P_z=\operatorname{rank}J_D=r\le\min(|\mathcal V|,d)$（§4.2(a)）；
2. 线性 $\Rightarrow C^\infty$；$R_z(0)=z$；$dR_z(0)=P_z$，且 $P_z|_{\operatorname{im}J_D^\top}=\mathrm{id}$（在切空间上恒等）；
3. 故对 $v\in T_z\mathcal M$ 有 $R_z(v)=z+v$——切空间上一阶**精确**（无 $o$ 项），是真正的 retraction；核方向（token 内自由度）被投影掉，不引入伪流；
4. GPU 成本：$P_z$ 为秩 $r$ 矩阵，每步一次 $O(rd)\le O(d\min(|\mathcal V|,d))$ 矩阵-向量乘，全 batch 并行、无 ODE 求解、无串行深度；$P_z$ 随 $z$ 慢变可摊销（缓存/低秩更新，见梯度 3）。

**硬 decode–reencode** $E(g(z+v))$ 是**离散读出/锚定**（snap-to-codebook，§4.2(f) 的 argmax/FSQ），保证最终落在可解码点上；但它是分段常值（Voronoi 胞内 $dR=0$、胞界跳变），**不是** retraction，只用于最终读出一步。

**误差分析（两类正交误差）。** 设每步速度已投影到切空间（$v_\psi(z_t,t)\in T_{z_t}\mathcal M$），则 $P_{z_t}v=v$、$R_{z_t}(v\Delta t)=z_t+v\Delta t$。精确流的一步为 $\exp_{z_t}(v\Delta t)=z_t+v\Delta t+O(\Delta t^2)$（$\exp$ 为 $C^\infty$、$d\exp_{z_t}(0)=\mathrm{id}$），故**局部截断误差**

$$\big\|R_{z_t}(v\Delta t)-\exp_{z_t}(v\Delta t)\big\|=O(\Delta t^2),$$

即软投影是一阶方法（与欧氏 Euler 同阶）；累计 $N=O(\Delta t^{-1})$ 步后**全局误差** $O(\Delta t)$，可经 reflow（§4.1.5）迭代拉直消除。与之**正交**的是最终硬读出的**量化误差**

$$\big\|E(g(z))-z\big\|\le\varepsilon_{\mathrm{quant}},\qquad \varepsilon_{\mathrm{quant}}\sim\text{Voronoi 胞半径}\sim f(|\mathcal V|,d),$$

它不随 $\Delta t\to0$ 消失，只能靠增大 $|\mathcal V|$ 或软量化（FSQ/温度退火，§4.2(f)）压小。两类误差来源独立、可分别控制：

| 误差 | 量级 | 来源 | 消除手段 |
|---|---|---|---|
| 截断（离散化） | 局部 $O(\Delta t^2)$ / 全局 $O(\Delta t)$ | 用 $R_z$ 替代 $\exp$ 的一阶积分器误差 | 减小 $\Delta t$、reflow、高阶积分器（截断测地线，梯度 2） |
| 量化（读出） | $O(1)$（码本分辨率地板） | 硬 argmax snap-to-codebook | 增大 $|\mathcal V|$、FSQ/温度退火软量化 |

GPU 视角：截断误差由 $\Delta t$ 与积分器阶数决定（**算力**换精度），量化误差由码本与软量化决定（**记忆/容量**换精度），二者在 $O(N)$ 串行深度下独立调优。

**retraction-based FM。** 把速度场回归与采样里的 $\exp$ 换成 $R$：
$$\mathcal L=\mathbb E\Big[\big\|v_\psi(z_t,t)-\dot R\big\|^2\Big],\qquad z_{t+\Delta t}=R_{z_t}\!\big(v_\psi(z_t,t)\,\Delta t\big).$$
（截断/量化两类误差的量级与消除手段见上面误差分析；式 33 运输代价单调不增在软投影下仍成立。）三条 GPU 友好的梯度：

1. **软投影 retraction**（上）：$R_z(v)=z+P_z v$，$O(1)$ 一步低秩投影（$r\le\min(|\mathcal V|,d)$），全程在 token 区分方向内；硬读出 $E(g(z))$ 只在最后一步做；
2. **截断测地线（少步 RK）**：$K=1\text{–}2$ 步廉价积分器替代 $K=20\text{–}50$，降常数、不降阶；
3. **低秩度量利用**：$\mathbf G=J_D^\top J_D$ 的秩 $\le\min(|\mathcal V|,d)$（§4.2(a)），只在 $\mathbf G$ 的像空间（token 区分方向）上做流、核空间走欧氏，配合投影 retraction。

**结论。** 欧氏 FM（§4.1.1–4.1.4）是 retraction 的 $R_z(v)=z+v$（$P_z=\mathrm{id}$）退化特例；「欧氏 FM + 软投影 retraction」是最小 GPU 友好的 RFM 近似——把 off-manifold 偏差从「全局漂出 $\mathcal M$」压到「每步 $O(\Delta t^2)$、可被 reflow 吸收」，同时保持 $O(N)$ 串行深度。升级路径：先欧氏 FM（已实现，§4.1.2）→ 软投影 retraction（每步加 $z\leftarrow z+P_z v$，$P_z=J_D^+J_D$，秩 $r\le\min(|\mathcal V|,d)$）→ 需要时再上真 RFM。硬 argmax 读出 $E(g(z))$ 是最终离散化（§4.2(f)），不是连续流的 retraction。

**Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理）。** 本节 retraction 公理、一阶一致、路径保流形、低秩度量与软投影的代数核心已在 [`lean-math/LeanMath/Decoder/Retraction.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Decoder/Retraction.lean) 机械化：

- **retraction 结构**：两字段 $R_z(0)=z$（`map_zero`）、$dR_z(0)=\mathrm{id}$（`fderiv_id`）⇒ `first_order_consistency`（$R(v)=z+v+o(\|v\|)$）；
- **投影不动点，而非真实流形保证**：任意幂等映射 $\pi$ 的 `projectionRetraction_lands_on_manifold` 只证明 $\pi(R_z v)=R_z v$，即一步后落在 $\pi$ 的不动点集。Lean 没有构造真实可解码流形、证明该不动点集等于可解码集，或归纳证明多步轨迹始终可解码；`projectionRetraction_map_zero` 要求 $z$ 是 $\pi$ 的不动点。因此不能把该定理直接写成“全程可解码”；
- **低秩度量**：`rank_pullbackMetric_eq_rank` + `rank_pullbackMetric_le_min` 给出 $\operatorname{rank}(J^\top J)=\operatorname{rank}(J)\le\min(|\mathcal V|,d)$；
- **软投影**：`linearProjectionRetraction_fderiv` / `linearProjection_idOnImage` 证明 $R_z(v)=z+P_zv$ 的导数为 $P_z$，且幂等线性 $P$ 在自身像空间上恒等。要称其为 $T_z\mathcal M=\operatorname{im}J_D^\top$ 上的一阶 retraction，还需证明 $P=J_D^+J_D$、该像空间确为切空间，并限制 $v$ 到该子空间；这些矩阵/几何桥接未在 Lean 中完成；
- **退化关系**：`euclideanRetraction`（$R_z(v)=z+v$）满足两条公理；`linearProjectionRetraction_eq_euclidean_of_id` 与 `projectionRetraction_id_eq_euclidean` 证明 $P=\mathrm{id}$ / $\pi=\mathrm{id}$ 时退化为欧氏 retraction（即 §4.1.1–4.1.4 欧氏 FM 是其退化特例）。

> **形式化边界（诚实）**：Lean 证明的是**代数与一阶分析核心**（公理 ⇒ 一阶一致、低秩秩界、软投影导数与幂等）。**未形式化**的部分：二阶界 $O(\|v\|^2)$ 需 $C^2$ 光滑性（超出两条公理，见 README 问题 8）；硬 argmax 读出 $E(g(z))$ 分段常值、不满足一阶一致，已在本节明确定位为「离散读出 / 锚定」而非 retraction（见 README 问题 9）；真流形的 $\exp$/$\log$ 与测地线 ODE 不在本文件展开。

#### 4.1.8 反向合成（自举）：用模型自身轨迹 + 硬反馈过滤生成训练数据

§4.1.5 的 reflow 需要「弯曲轨迹的 (起点, 终点) 配对」，而真实中间态（CoT）数据稀缺（见 §5 硬/软反馈：自然语言 CoT 是软反馈，无客观判据）。模型成型后可以**自己合成**这些轨迹，再经硬反馈过滤，构成自举回路：

**verify 接口（数学定义）。** 设输出空间 $\Omega$（解码产物 $T=g(Z)$ 的取值域）。硬反馈的客观判定器是一个与模型 $\theta$ 无关的**全函数决策过程**
$$\mathrm{verify}:\Omega\to\{0,1\},\qquad \mathrm{verify}(o)=1\iff o\in C,$$
其中 $C\subseteq\Omega$ 是客观定义的「正确集」：

- 形式语言：$\mathrm{verify}(\text{proof})=1$ 当且仅当证明项通过内核类型检查（Lean/mathlib）；
- 程序：$\mathrm{verify}(\text{prog})=1$ 当且仅当执行满足规格（全部测试通过）；
- 物理观测：$\mathrm{verify}(\text{state})=1$ 当且仅当状态与测量一致。

它区别于 §5 的软反馈 $e_{\text{soft}}=\hat Z-E(g(\hat Z))$：软反馈是「自洽性」（$E\circ g\approx\mathrm{id}$），verify 是「正确性」（$o\in C$），二者正交（§5 命题 10）。分级形式 $\mathrm{verify}:\Omega\to[0,1]$（如通过测试比例）作偏分奖励，二元是极限。

**四步自举回路。**

1. **轨迹自举**：用 $\Psi_h$ 迭代（或 §3.7.2 的 ToT/MCTS 搜索）从起点滚出中间态 $Z^{(0)}\to Z^{(1)}\to\cdots\to Z^{(N)}$，$Z^{(i+1)}=\Psi_{h^{(i)}}(Z^{(i)})$。
2. **硬反馈过滤（拒绝采样）**：只保留终点可验证正确的轨迹
   $$q\big(Z^{(1:N)}\mid Z^{(0)}\big) = \frac{p_\theta\big(Z^{(1:N)}\mid Z^{(0)}\big)\,\mathrm{verify}\!\big(g(Z^{(N)})\big)}{\mathcal Z(Z^{(0)})},\qquad \mathcal Z(Z^{(0)})=\mathbb E_{p_\theta}\big[\mathrm{verify}(g(Z^{(N)}))\big],$$
   其中 $\mathcal Z(Z^{(0)})$ 是「该起点可解率」（成功概率）。
3. **reflow 蒸馏**（§4.1.5 式 32）：用自生成配对 $(Z^{(0)},Z^{(N)})$ 拉直轨迹，$\mathcal L_{\text{reflow}}=\mathbb E\int_0^1\|v_\psi(z_t,t)-(Z^{(N)}-Z^{(0)})\|^2 dt$。
4. **迭代不动点**（式 33）：运输代价单调不增，极限为 OT 测地线。

**正确性 / 经济性二分量。** verify 是「正确性」分量的硬锚；reflow 的「最短流 / 码率」是「经济性」分量的锚。二者正交（§5 末的二维 reward）：仅正确性会导致模型学「绕远但正确」的路径，仅经济性会导致「直但错」——自举必须同时保留两个过滤条件。

**冷启动节奏。** 成型前无法自举：先真实自监督语料（§2.2）练出初版 → 少量硬反馈数据（LeanDojo 证明态、程序执行态等）冷启动推理轨迹 → 进入上述自举放大。这解决了「中间态数据稀缺」：模型自己造，verify 只当裁判。

### 4.2 与本模型实现的对齐

**(a) 解码器带位置混合，读出头仍是线性打分，不是欧氏最近邻。**
解码器是「位置混合 Transformer + 线性读出头」（`Decoder`，`decoder_layers` 层 self-attention）：先对量化潜变量做位置间交互，再逐位置线性输出

$$h = \mathrm{Norm}\bigl(\mathrm{Attn}(Q(Z) + \mathrm{pos})\bigr),\qquad
T_j = \arg\max_{v \in \mathcal{V}} \bigl( w_v^{\top} h_j + b_v \bigr), \tag{35}$$

其中 $w_v$ 是读出头的权重第 $v$ 行，$h_j$ 是位置混合后的特征（依赖全部位置的潜变量）。读出头仍是**由超平面划分的 Voronoi 型量化**，一般**不等于**最近邻量化 $\arg\min_v \|h_j - e(v)\|^2$；只有当 $w_v = 2e(v)$、$b_v = -\|e(v)\|^2 + \text{const}$ 时才退化为此形式，本模型没有绑定。因此：

- 不能把 $w_v$ 称为"token embedding"；
- 不能用 $\|Z - e(T)\|^2$ 作为式 (10) 中 $D_T$ 的估计。正确做法是用重编码失真 $\mathbb{E}\|Z - E_\theta(T)\|^2$（Flow 阶段已冻结），或直接用 (7) 的条件方差。

**超平面划分给出的「离散 token ↔ 连续概念区间」结构。** 式 (35) 的 argmax 把读出特征 $h$ 切成 $|\mathcal V|$ 个凸多面体区域

$$\mathcal R_v=\big\{h\ :\ w_v^\top h+b_v\ \ge\ w_u^\top h+b_u,\ \forall u\ne v\big\}.$$

这就是「离散 token ↔ 连续 $Z$ 区域」映射的精确几何形式：token $v$（如「红」）不是 $Z$ 空间里的一个点，而是一片**连续凸区域 $\mathcal R_v$**；区域内部的连续变异（深浅、明暗）被读出层判为同一 token，即「离散符号模糊对应连续概念」。区分度由 logits 差距度量

$$s_v(h)-s_u(h)=(w_v-w_u)^\top h+(b_v-b_u),$$

在 $\mathcal R_v$ 深处为正且大（强判 $v$），在 $\mathcal R_v$ 与 $\mathcal R_u$ 的边界处趋零——正是「红/橙」这类相邻概念的模糊区。

**拉回度量的「像 / 核」分解。** 承接 §2.2.6 的 $g=J_D^\top J_D$（$J_D$ 为读出层雅可比）：$g$ 的**像空间**由 $\{w_v-w_u\}$ 张成，是「token 间区分方向」，决定 $\mathcal R_v$ 的超平面边界；$g$ 的**核空间**是「token 内的连续自由度」，即 $\mathcal R_v$ 内部、读出层看不见的方向。因此 $\mathrm{rank}(g)\le\min(|\mathcal V|,d)$ 精确刻画「连续 $Z$ 被折叠成多少个可区分离散 token」——可区分维度至多 $\min(|\mathcal V|,d)$，其余维度都是 token 内的连续语义。

位置混合使解码器能借助其他位置纠正单个位置的采样误差，从而对 Flow 采样误差更鲁棒。

**(b) 率是架构硬约束，不是损失项。**
本模型没有任何 KL 项或码率惩罚。码率由 $|\mathcal{V}|^L$ 硬性封顶，对应 (14) 的约束集而不是 (13) 的 $\beta$。训练中只有失真项（重建交叉熵：JEPA 阶段 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `forward_losses`、Flow 阶段的教师强制重建；另加 Flow 端点采样重建一路）和防塌缩正则。

**(c) 确定性编码器下 ELBO 不成立。**
若 $q(z\mid x)$ 是点质量（确定性编码器），则 $\mathrm{KL}(q(z\mid x)\|p(z)) = +\infty$，VAE 型 ELBO 只是形式类比，不是本模型的目标。不能写成"训练目标已隐含率–失真结构"：真正的结构是"失真项 + 架构率约束"。

**(d) `variance_loss` 的方向与率惩罚相反。**

$$\mathcal{L}_{\text{var}} = \mathbb{E}_j\bigl[\mathrm{relu}(1 - \sigma_j)\bigr],\qquad
\sigma_j = \mathrm{std}\bigl(\mathrm{reshape}(z,\,[-1, d])_{:,j}\bigr), \tag{36}$$

即 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `variance_loss`（$\sigma_j$ 是 batch×位置维度上的边际标准差）。它在 $\sigma_j < 1$ 时受罚，作用是**抬高**潜空间各维的熵、防止维度塌缩，方向与"压低 $I(Z;T)$"的率惩罚相反。它与率无关，只是防塌缩正则。

**(e) 潜空间静止的前提。**
Flow 阶段没有再调用 `update_target`，$E_\xi$ 在 Flow 阶段完全冻结，$p_1$ 恒定。式 (7)–(15) 中的 $Z$ 正是这个静止分布的样本，论证因此成立。

**(f) 连续潜变量 → 离散 token 的解码器选型：两族方案。**

把连续 $Z$（或 Flow 采样出的 $\hat z(1)$）还原成离散 token 有两条路线，它们的差异在"离散化发生的位置"：

1. **连续 Flow + 软化取整（本框架推荐）**。保持 §4.1 的连续 OT 路径与速度场 $v_\psi$ 全程在 $\mathbb{R}^{L\times d}$ 上不变，只在**最后读出一步**做离散化。按"硬度"递增的可选离散化算子：

   - **argmax**（当前实现，式 35，最硬）：$T_j=\arg\max_v(w_v^\top h_j+b_v)$，确定性但不可微；
   - **FSQ（Finite Scalar Quantization）**：把连续向量按固定网格舍入到有限索引，梯度用直通估计（STE）回传，训练/推理一致；
   - **Gumbel-softmax / 温度退火**：训练时软化采样可微，温度从高到低退火逼近 argmax，可在早期提供梯度信号；
   - **RVQ（残差 VQ，仅作序列化层）**：多级残差量化把连续 $Z$ 压成短码传输，读入即反量化回连续，**不参与训练梯度**（承接 §2.6 的接口契约）。

   共同点：离散化是**事后读出**，不破坏 §4.1 的直线性与曲率结论。

2. **离散 Flow / 离散扩散（本框架不必要）**：DFM（Campbell 2024）、D3PM、MaskGIT 直接在离散 token 空间定义转移核或掩码流。它们天然处理离散态，但代价是：

   - 速度场换成离散转移率矩阵，放弃连续潜空间的 OT 直线路径，无法复用 §4.1 的最短路径/曲率论证；
   - 与"$Z$ 全程连续、不施加量化瓶颈"的接口契约（§2.6）冲突——离散 Flow 要求潜变量本身就是离散 token；
   - 采样步数、温度退火、去掩码顺序需单独调参，与现有 Flow 阶段不共享。

   结论：本框架 $Z$ 已确立为连续精华、离散化只在 token 读出层发生，故选**连续 Flow + FSQ / 温度退火 argmax**；离散 Flow 仅在要端到端替代自回归 token 生成时才考虑。

**(g) 编码器/解码器都用 Mamba 的对称性与训练优势。**

若 $E_\theta$ 与 $D_\eta$ 的主干都从位置混合 Transformer 换成 Mamba/SSM（把 self-attention 换成选择性扫描），训练与推理两端的变化如下：

- **复杂度对称**：注意力是 $O(L^2)$ 时间、$O(L)$ 缓存；Mamba 选择性扫描是 $O(L)$ 时间、$O(1)$ 隐藏状态。编码与解码两侧都从二次降到线性，序列越长收益越大。
- **训练并行**：Mamba 用关联扫描（associative scan）工作高效并行化——$O(L)$ 总工作量、$O(\log L)$ 串行深度（对应 §4.3 的判据），单层训练不退化；长序列下注意力反而受 KV 内存瓶颈。
- **推理解码加速**：逐 token 读出时 Mamba 每步只更新常数大小的隐藏状态（$O(1)$ per token），注意力则每步重算增长中的上下文（$O(L)$ per token）。
- **对称架构红利**：编码器与解码器同构，可共享扫描核、权重初始化、超参数与算子实现，甚至部分权重绑定。

但要诚实标注边界——"能否节省训练时间"取决于序列长度：

- 冒烟配置（`image_size=32`、`patch_size=8`、`dim=64/128`）序列极短（$L=16$），$L^2$ 项远未成瓶颈，Mamba 不会带来可测的训练加速，反而引入 SSM 的 $A,B,C$ 参数与 ZOH 离散化开销；
- Mamba 的训练优势在长序列（$L \gtrsim 10^3$）才兑现，短序列下 Transformer 常数因子更优、实现更成熟；
- 因此当前字符级短序列不必换 Mamba；若要扩到文档/视频帧级长上下文，Mamba 的线性复杂度与 $O(1)$ 缓存是直接收益。

具体选哪条离散化路线、是否切 Mamba，均需按目标序列长度与规模实测后才能定论。

命题 1–4 的信息论结论：

> $T$ 是 $Z$ 的严格有损描述（式 6），失真地板为正（式 10），且高码率下视觉通道可逼近无损而文本不能（式 12）；文本把有限的码率花在语义码率 $I(T;Y)$ 上（式 15），因而是一个**关于共享语义 $Y$ 的摘要**，而不是 $Z$ 的近似重建。

### 4.3 GPU 并行实现：离散瓶颈与条件后验

命题 1–4 说明"为什么"需要离散瓶颈与模糊后验；本节讨论"怎么算"。判据不是 FLOPs，而是**串行深度**——一次推理从输入到输出必须顺序执行的步数。它决定 GPU 的并行利用率。

两个算子：

- 前向压缩：$p_\theta(T\mid Z)$，把连续潜变量采样成离散 token；
- 反向回溯：$p_\phi(Z\mid T)$，由文本恢复潜变量的**分布**，其后验熵就是"文字背后事件的模糊性"。

训练端两者都无序列依赖（随机 $t$ / 随机 mask 均可并行）；差异在推理端。

**(a) 串行深度对比。**

| 方法 | 训练串行依赖 | 推理串行深度 | 大模型案例 | 方向 |
|---|---|---|---|---|
| 条件 Flow / 扩散 | 无（每样本独立采 $t$） | $O(N)$，与 $L$ 解耦，可蒸馏到 1–4 步 | SD3、Flux.1、Sora、π0、AlphaFold 3、Cosmos | 离散→连续分布 |
| 离散扩散 / MaskGIT | 无（随机 mask） | $O(T_{\text{refine}})$，位置维并行 | MaskGIT、Muse、LLaDA、Gemini Diffusion | 离散→离散 |
| VQ/RVQ + 自回归 | 无（teacher forcing） | $O(L)$，随序列线性增长 | DALL·E 1、Parti、MusicGen、VALL-E | 连续→离散 |
| VQ + MaskGIT | 无 | $O(T_{\text{refine}})$，位置并行 | Muse | 连续→离散 |
| MDN / CVAE | 无 | $O(1)$ | 多为中小规模 | 离散→连续分布 |
| Normalizing Flow | 无 | $O(1)$（层间串行） | Glow 等，非前沿 | 离散→连续分布 |

关键差异：自回归的串行深度随 $L$ 线性增长；flow 的串行深度是步数 $N$，**与序列长度无关**，且每步都是 $B\times L\times d$ 的稠密并行。$L$ 较大时这是数量级的差别。

**(b) 前向：三种可并行的量化。**

**FSQ**（无码本，最省显存）逐维取整并用直通估计梯度；$L_i$ 需为奇数，码字关于 0 对称：

$$\hat z_i=\frac{\mathrm{round}\!\big(\tfrac{L_i-1}{2}\tanh(z_i)\big)}{(L_i-1)/2},\qquad
\hat z_i\leftarrow \tanh(z_i)+\mathrm{sg}\big(\hat z_i-\tanh(z_i)\big). \tag{37}$$

码本大小为 $\prod_i L_i$，计算是纯逐元素，没有 $K$ 维距离矩阵。

**VQ / RVQ**（固定码本，码率可控；码本经 EMA 更新，而非梯度）：

$$k^{\star}=\arg\min_k\|z-e_k\|_2^2,\qquad
\mathcal L_{\mathrm{VQ}}=\gamma\,\big\|z-\mathrm{sg}[e_{k^{\star}}]\big\|^2, \tag{38}$$

其中距离矩阵可用 $d_{bk}=\|z_b\|^2+\|e_k\|^2-2z_be_k^\top$ 一次矩阵乘得到，码本向量用 EMA 追踪分配到该码字的编码器输出。RVQ 再把残差逐级量化：

$$\hat z=\sum_{m=1}^{M}e^{(m)}_{k_m},\qquad
r^{(m+1)}=r^{(m)}-e^{(m)}_{k_m},\qquad
k_m=\arg\min_k\|r^{(m)}-e^{(m)}_k\|^2, \tag{39}$$

$M$ 级之间少量串行、级内全并行。

**随机量化信道**（把"采样"写成概率）：

$$p_\theta(k\mid z)=\mathrm{softmax}_k\!\left(-\frac{\|z-e_k\|^2}{2\tau^2}\right). \tag{40}$$

$\tau$ 越小越接近确定性量化、率越高；$\tau$ 越大越模糊、率越低。它就是式 (10) 中"码率预算 ↔ 失真地板"的可调旋钮。

**(c) 反向：条件 Flow 作为摊销后验。**

把 §4.1 的 Flow Matching 条件从上下文 $c$ 换成文本 $T$，即得 $p_\phi(Z\mid T)$ 的摊销采样器：

$$\mathcal L_{\mathrm{CFM}}=\mathbb E_{t,Z_0,Z_1,T}\Big\|v_\phi\big((1-t)Z_0+tZ_1,\,t\mid T\big)-(Z_1-Z_0)\Big\|^2, \tag{41}$$

推理用 Euler 积分

$$Z^{(k+1)}=Z^{(k)}+\tfrac{1}{N}\,v_\phi\big(Z^{(k)},\tfrac{k}{N}\mid T\big),\qquad k=0,\dots,N-1. \tag{42}$$

训练时 $t$ 逐样本独立采样，没有时间步展开；推理串行深度是 $N$，与 $L$ 无关。蒸馏（一致性模型 / LCM / DMD）可把 $N$ 压到 1–4。

"模糊回溯"的度量：并行采 $M$ 条轨迹，用后验离散度作为 $H(Z\mid T)$ 的经验代理，

$$\widehat{\mathrm{Var}}(Z\mid T)=\frac{1}{M}\sum_{m=1}^{M}\big\|Z^{(m)}-\bar Z\big\|^2,\qquad
\bar Z=\frac{1}{M}\sum_{m=1}^{M}Z^{(m)}. \tag{43}$$

$M$ 个样本落在同一 batch，GPU 并行；$\widehat{\mathrm{Var}}$ 越大，说明该文本对应的潜变量越模糊。

**(d) 离散侧也要并行时。**

若不想让文本 token 本身自回归生成，用 MaskGIT / 离散扩散：每步对所有位置并行预测，按置信度保留前 $k$ 个，串行深度 $O(T_{\text{refine}})$，与 $L$ 解耦。它与 (34)–(37) 的离散码本配合，构成"压缩 + 并行解码"。

**(e) 大模型证据与取舍。**

- **条件 Flow / 扩散**：SD3、Flux.1（rectified flow，连续 VAE 潜变量 + 文本交叉注意力）；Sora、Wan、HunyuanVideo、Cosmos（视频 DiT）；π0（语言+视觉条件、flow matching 动作分布）；AlphaFold 3（连续坐标扩散）；Matcha-TTS（条件 flow matching）。这是"文本条件 → 连续模糊分布"最成熟的路线。
- **VQ/RVQ**：DALL·E 1（dVAE + 自回归）、Parti（ViT-VQGAN + 自回归）、EnCodec / MusicGen / VALL-E（RVQ 音频）。压缩端并行，但自回归解码端串行——并行性来自量化，不来自自回归。
- **MaskGIT / 离散扩散**：Muse、LLaDA、Gemini Diffusion。位置并行，但文本质量仍在追赶自回归。
- **MDN / Normalizing Flow**：串行深度最小，但前沿大模型案例少，多峰与质量不如 flow/扩散。

### 4.4 噪声作为熵源：为什么后验采样必须从噪声出发

式 (41)–(42) 的采样器把 $z_0\sim\mathcal N(0,I)$ "去噪"成潜变量，但噪声的真实角色不是"被去除的脏东西"，而是**熵源**——它为条件后验 $p(Z\mid T)$ 提供宽度。下面把这一点写成与源码对齐的数学事实。

**(a) 点回归的熵坍缩。** 命题 1 断言 $H(Z\mid T)>0$，即给定 $T$ 后 $Z$ 仍是连续分布。若把采样器退化为确定性点回归 $\hat Z=\mathbb E[Z\mid T]$（式 (7) 的 MMSE 最优），它诱导的是点质量 $q(Z\mid T)=\delta(Z-\mathbb E[Z\mid T])$，微分熵为

$$h(q)=-\infty .$$

点质量无法表达后验的宽度——它只报告"最可能的一个点"，把"文字背后有多种可能"整件事抹掉。而 $H(Z\mid T)$（连续版本 $h(Z\mid T)$）要度量的正是这个宽度。

**(b) 噪声是采样器随机性的唯一来源。** 推理起点是 `torch.randn`，即 $z_0\sim\mathcal N(0,I)$；训练端同样以 `torch.randn_like(target)` 注入噪声。采样器 $\Phi_1$ 是 Flow ODE 在 $t\in[0,1]$ 上的积分映射，给定 $T$ 后 $\hat Z=\Phi_1(z_0)$ 的全部随机性来自 $z_0$。连续流可逆，由微分熵的变量替换公式

$$h(\hat Z\mid T)=h(z_0)+\mathbb E_{z_0}\Big[\log\Big|\det\tfrac{\partial\Phi_1(z_0)}{\partial z_0}\Big|\Big]. \tag{44}$$

噪声熵 $h(z_0)$ 是底数，雅可比行列式是流对体积收缩/膨胀的修正。标准高斯每维微分熵 $\tfrac12\log_2(2\pi e)\approx 2.047$ bit，故

$$h(z_0)=\frac{Ld}{2}\log_2(2\pi e). \tag{45}$$

**(c) 噪声熵在收缩流下是输出熵的上界。** 严格成立的是式 (44)；"上界"成立与否完全取决于流 $\Phi_1$ 的雅可比行列式 $\det J$ 的符号。本节把它作为一个**假设（收缩流假设）**：$\Phi_1$ 在数据支撑上体积不膨胀，即 $\mathbb E[\log|\det J|]\le 0$。⚠️ 该假设**不能**由 variance_loss（式 (36)，[losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `variance_loss`）推出——后者约束的是**编码器输出分布各维的边际标准差** $\sigma_j\gtrsim 1$，而 $\det J$ 是**采样器** $\Phi_1$ 的体积变化率，二者是不同对象的性质、无蕴含关系。收缩流假设是「数据支撑上近似体积守恒」的经验性前提，需实测或另加正则保证，而非自动成立。在该假设下代入式 (44) 得

$$h(\hat Z\mid T)\;\le\; h(z_0)=\frac{Ld}{2}\log_2(2\pi e). \tag{46}$$

这就是"噪声作为熵源"的精确含义：**在收缩流（$\mathbb E[\log|\det J|]\le0$，典型情形）下，采样器输出分布的熵不会超过注入噪声的熵（体积守恒时取等号）**。要覆盖后验宽度，噪声必须供给足够熵：

$$h(z_0)\;\gtrsim\; h(Z\mid T). \tag{47}$$

以冒烟尺度 tiny（$L=16$、$d=64$）计，$h(z_0)\approx 16\times 64\times 2.047\approx 2096$ bit，比文本码率上界 $H(T)\le L\log_2|\mathcal V|$（式 (2)）高出约一个数量级以上——噪声端的熵预算远大于文本端，与"文字高压缩、潜空间高冗余"的直觉一致。该比例 $\approx d\cdot 2.047/\log_2|\mathcal V|$ 与 $L$ 无关，各规模下的完整演算见 §2.8。

**(d) 与离散熵的衔接。** 式 (4)–(6) 用网格量化 $Z_\delta$ 定义的是离散熵 $H(Z_\delta\mid T)$；本节 $h(Z\mid T)$ 是连续微分熵。二者由式 (4) 的条件版本联系：

$$H(Z_\delta\mid T)\approx h(Z\mid T)+Ld\,\log_2\tfrac{1}{\delta},$$

固定分辨率 $\delta$ 后只差一个与 $T$ 无关的常数。注意式 (43) 的经验离散度 $\widehat{\mathrm{Var}}(Z\mid T)=\tfrac1M\sum_m\|Z^{(m)}-\bar Z\|^2$ 度量的是**同一文本 $T$ 采样 $M$ 条生成轨迹的跨样本方差**，即连续条件宽度 $h(Z\mid T)$；它**不是** [losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `variance_loss`（后者是 `z.reshape(-1,d).std(dim=0)`，度量 batch×位置维度上各维的**边际**标准差、防维度塌缩，对应 $h(Z)$ 的各维宽度）。二者对象不同：式 (43) 测"这段文字背后潜变量有多散"（需对同一 $T$ 重复采样），`variance_loss` 测"不同样本的潜变量各维是否塌缩"，与"文字本身多少 bit"是两回事。

**(e) 熵源 ≠ 被去噪的噪声。** 式 (44)–(47) 表明 $\mathcal N(0,I)$ 的熵最终转化为后验 $\hat Z$ 的宽度，代表"文字说不清的那部分"（$h(Z\mid T)$）。它**不是**压缩时注入、等着被去噪还原的细节：压缩端 $g$ 是确定性的（$H(T\mid Z)=0$，式 A2，argmax 解码见 [decoder.py](file:///home/simon-ma/JEPA/model/decoder.py) 的 `TextDecoder`），随机性全部来自生成端 $z_0$。这与 §4.2(c) 的"确定性编码器下 ELBO 不成立"是同一类辨析——不能把采样器的随机性误读成编码端的噪声。

综合：

> 条件 Flow Matching 在本节判据下最优：训练无串行依赖，推理串行深度 $O(N)$ 与序列长度 $L$ 解耦，且有 SD3 / Flux / Sora / π0 等大规模背书。它正是命题 3 中 $p_\phi(Z\mid T)$ 的实现；其采样离散度 (40) 就是命题 1 中 $H(Z\mid T)$ 的可测代理。前向若要学习型离散瓶颈，配 FSQ / RVQ；若要文本侧也并行，配 MaskGIT。

### 4.5 关系 vs 通路的计算复杂度分离

把「通路映射」与「数据内部关系」分开是有意的：二者在复杂度与并行度上完全不同，混在一起会妨碍各自优化。

**通路映射是逐位置独立的 $O(L)$ 操作。** FSQ（式 37 逐维量化）、马赛克 $\phi$（§2.7 逐块平均）都只看单个位置/块，位置间无耦合，是 $L$ 个独立运算，串行深度 $O(1)$，天然 GPU 并行。注意解码器 $g$ 的读出头虽是逐位置线性打分，但其前有 self-attention 做位置混合，属于下面的关系类 $O(L^2)$，不再是纯通路投影。

**数据内部关系由 self-attention 承载，是 $O(L^2)$ 的成对交互。** 编码器 $E_\theta$ 用 attention 让 $z_i$ 聚合整条序列上下文，token $i$ 与 $j$ 的关系被折叠进 $z_i,z_j$ 的坐标值（分布式表征），而非一条显式边。$Z=(z_1,\dots,z_L)$ 的联合结构 $p(Z)$ 承载关系；JEPA 掩码预测 $\hat z=P_\phi(c)$ 显式学习 $p(z_{\text{masked}}\mid z_{\text{visible}})$，即位置间依赖。

**因此关系是 $O(L^2)$ 瓶颈，通路是 $O(L)$ 廉价投影。** 注意力矩阵是 $L\times L$ 成对计算（计算与显存的主开销），量化与解码读出头是 $L$ 个独立投影，而解码器的位置混合 self-attention 属于关系类。分离二者后各自可独立优化：通路可稀疏化/低精度，attention 可线性化（FlashAttention、线性注意力、Mamba 等）。这正是本节串行深度讨论的根源——关系建模的成本集中在 attention 层，而非通路层。

**有损性正是「关系被丢弃」。** $T=g(Z)$ 逐位置量化只保留符号，位置间关系信息进入纤维 $\mathcal F_t$（式 6），构成 $H(Z\mid T)>0$ 的一部分。生成时关系不是从数据直接搬来，而是 $v_\psi$ 的 attention 每步动态"注入"：起点 $z_0\sim\mathcal N(0,I)$ 各维独立（无关系），经 self-attention 逐步编织成有结构的 $z_1$。

### 4.6 一致性约束：后验采样不漂出纤维（plan P1）

§4.3(c) 式 41 的 $p_\phi(Z\mid T)$ 只做了 CFM 回归，未约束"采样出的 $\hat Z$ 重新量化回去等于 $T$"。数学上，$p_\phi(Z\mid T)$ 应支撑在纤维 $\mathcal F_T=g^{-1}(T)$ 上，否则回溯会漂出 $T$ 对应的潜空间区域。

**一致性项。** 给后验采样加约束

$$\mathcal L_{\text{consist}} = \mathbb E_{Z_0,T}\Big[\mathrm{CE}\big(g(\Phi_1(Z_0)),\, T\big)\Big], \tag{48}$$

其中 $\Phi_1$ 是 Flow ODE 的积分映射（式 42），$Z_0\sim\mathcal N(0,I)$。它强制 $\hat Z=\Phi_1(Z_0)$ 经 $g$ 量化回去等于 $T$，即 $\hat Z\in\mathcal F_T$；soft 版本可用 $-\log p_\theta(T\mid\hat Z)$ 替代 $\mathrm{CE}$。

**数学依据。** 这是超分/还原领域最成熟的经验——下采样再上采样必须回到观测（consistency）。在本框架里它把式 41 的边际 CFM 收紧为**纤维条件**的 CFM：不是学任意 $p(Z\mid T)$，而是学支撑在 $\mathcal F_T$ 上的 $p(Z\mid T)$。缺一致性时，模型可能学会"平均掉纤维内变异"的 $p(Z\mid T)$，其样本 $\hat Z$ 量化后不等于 $T$，违背 $p(T\mid Z)$ 的确定性（A2）。

---

## 5. 阶段四 · 自反馈修正：闭环校正

前三个阶段（编码 §2 → 对齐与推理 §3 → 解码 §4）是一条**开环前向**链路：输入进、输出出，中间没有把产物回灌验证的环节。但解码产物是否可信、算子 $\Psi$ 是否真的模拟了世界，只有把输出重新读回表征空间、与推理预测比对才能发现。这就是第四阶段——**自反馈修正**。

**观测与创新。** 生成端产出 $\hat Z = \Phi_1(Z_0)$（式 42）与 $T = g(\hat Z)$；自反馈把它重新压回表征空间得到观测

$$\tilde Z = E(T), \qquad e = \hat Z - \tilde Z . \tag{49}$$

$e$ 是**创新**——推理表征与可观测表征之间的失配。若 $H(Z\mid T)>0$，只能推出条件分布中仍有不确定性；在离散有限模型下可推出**存在**某个 $z$ 不能被解码器唯一还原（Lean 的碰撞/失配存在性定理）。它不保证当前这一个 $\hat Z$ 必为失配点，也不自动给出“几乎处处非零”；若要后者，需额外的概率测度、支撑集以及 $E\circ g$ 的不动点集零测等前提。故准确说法是：**文本有损提供了非零自洽性失配的可能性/存在性，具体样本上的创新仍可能为零**。

**硬反馈与软反馈。** 上式把解码产物 $T=g(\hat Z)$ 重编码当作「观测」，但须区分两种性质不同的创新：

- **软反馈（自洽性，文无第一）**：$\tilde Z=E(g(\hat Z))$ 是模型**自己解码再重编码**的镜像，不是独立观测。$e_{\text{soft}}=\hat Z-\tilde Z$ 只衡量编解码可逆性 $E\circ g\approx\mathrm{id}$，不衡量世界描述的正确性——一个完全错误但「自洽」的世界模型（$E,g$ 互相还原、却都错）也能让 $e_{\text{soft}}\to 0$。文字无客观对错，故该信号只能校正「可还原性」，不能校正「正确性」。
- **硬反馈（正确性，武无第二）**：§3.6 式 23 的 $e_{\text{hard}}=E(o_{t+1})-\hat Z^-$，观测 $o$ 来自**真实世界下一帧**（图像/视频/触觉/传感器），有客观物理规则不变量作评价体系。预测错 → 下一步观测打脸 → $e_{\text{hard}}$ 非零；命题 8 的「创新白噪声 ⟺ 模型充分」诊断也只在硬反馈下才有客观意义。

因此「创新驱动校正」须按通道区分：物理通道走硬反馈（$e_{\text{hard}}$，正确性），文字通道只能走软反馈（$e_{\text{soft}}$，自洽性）。正确性锚只能来自硬反馈；文字通道贡献的是语义结构与可还原性约束（§4.6 一致性），不贡献正确性判定。

**两类修正。** 同一创新驱动两个层次的校正：

- **状态修正（在线）**：$\hat Z^+ = \hat Z - K e$，$K$ 为增益。这是 §3.6 闭环观测器 $\hat Z_{t+1} = \Psi(\hat Z_t,\omega_t) + K e_t$ 从「推理内部」提升到「系统级」——把解码产物当作一次观测，对预测做卡尔曼式校正。
- **参数修正（训练）**：把 $\|e\|^2$ 与一致性项 $\mathcal L_{\text{consist}}$（式 48）回灌 $\Psi, E, D_\eta$。§4.6 的一致性约束由此从「解码阶段的训练损失」升级为「系统级自反馈信号」。

**与前后阶段的关系。** 编码（§2）定义 $Z$ 与 $E$，推理（§3）提供算子 $\Psi$ 与观测器 $K$，解码（§4）产出可回灌的观测 $T$；自反馈修正（本节）把这四者的误差闭环。它不新增模态通道、不引入新参数家族，只是复用 $E, \Psi, K$ 并把它们接成反馈回路。

> **命题 10（软反馈信号的离散存在性核心，2026-12-04 收紧）**：若有限源集到码本的映射存在碰撞，`non_injective_implies_feedback_nonzero` 证明**存在** $\hat Z=a$ 使 $e_{\text{soft}}\ne0$。它**不**证明几乎处处非零、每个输入非零或“当且仅当通道无损才可能枯竭”；当前样本仍可能落在 $E\circ g$ 的不动点上。$H(Z\mid T)>0$ 的连续版本也未形式化。概念上仍须区分：$e_{\text{soft}}\to0$ 只表示 $E\circ g$ 近似可逆/自洽，不保证 $Z$ 正确描述世界；正确性锚只能来自硬反馈。

---

## 6. 落到本模型的可检验推论与实验

由第 2、4、5 节可直接导出：

| 推论 | 实验 | 预期 |
|---|---|---|
| $H(T) \le L\log_2|\mathcal{V}|$（式 2） | 采样生成文本，用 held-out n-gram 或独立 LM 估计 $\hat H(T)$ | $\hat H(T) < L\log_2|\mathcal{V}|$（数值随规模，见 §2.8）；生成样本近确定性，经验熵会偏低，需交叉估计 |
| 失真地板 $D_T \ge D^{\star}$（式 10） | 把生成文本 $T$ 重新编码 $\hat Z = E_\theta(T)$，与真实 $Z$ 比较 | $\mathbb{E}\|Z-\hat Z\|^2$ 显著大于 0；须与随机 token 基线对比，不能只看余弦相似度 |
| 率失真曲线（式 11–12） | 改变词表粒度（字符 → 子词 → 词）重训，画 $(\hat H(T),\, \hat D_T)$ | 文本工作点落在"低码率、高失真"区域，$D$ 随 $|\mathcal{V}|$ 减小而上升 |
| 语义选择性（式 15） | 用跨模态 / 下游探针定义 $Y$，比较 $I(T;Y)$ 与 $H(Z\mid T)$ | 语义码率占比高；细节损失集中在低语义方向，需用探针方向而非裸 $d$ 维度 |

---

## 7. 参考文献

1. Lipman, Y. et al. *Flow Matching for Generative Modeling*, ICLR 2023.（§4.1 概率路径与速度场）
2. Assran, M. et al. *I-JEPA: Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*, 2023.（§2.2 JEPA）
3. Bardes, A. et al. *VICReg: Variance-Invariance-Covariance Regularization*, ICLR 2022.（§2.2.4 方差约束）
4. Tishby, N., Pereira, F. C., Bialek, W. *The Information Bottleneck Method*, 1999.（§2.5）
5. Shannon, C. E. *Coding theorems for a discrete source with a fidelity criterion*, 1959.（§2.4 率失真）
6. DeepMind. *Language Modeling Is Compression*, arXiv:2309.10668, 2023.（预测模型 ⟺ 压缩器的经验背书）
7. Li, J. et al. *JUICE: Unified Multimodal Modeling in Pretrained Representation Spaces*, arXiv:2610.28801, 2026.（"连续生成文本会丢措辞"的经验观察，对应 §2.5）
8. Strouse, D. J., Schwab, D. J. *The Deterministic Information Bottleneck*, Neural Computation, 2017.（§2.5 的 DIB 形式）
9. Esser, P. et al. *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*, ICML 2024.（SD3；§4.3 条件 Flow 的大规模案例）
10. Chang, H. et al. *Masked Generative Image Transformer*, CVPR 2022.（MaskGIT；§4.3 并行解码）
11. Mentzer, F. et al. *Finite Scalar Quantization: VQ-VAE Made Simple*, 2023.（FSQ；§4.3 前向量化）
12. Black, K. et al. *π0: A Vision-Language-Action Flow Model for General Robot Control*, 2024.（§4.3 flow matching 工业案例）
13. Défossez, A. et al. *High Fidelity Neural Audio Compression*, 2022.（EnCodec / RVQ；§4.3）
14. Nie, S. et al. *Large Language Diffusion Models*, 2025.（LLaDA；§4.3 离散扩散）
15. Williams, P. L., Beer, R. D. *Nonnegative Decomposition of Multivariate Information*, arXiv:1004.2515, 2010.（§8.3 冗余/协同的部分信息分解 PID）

---

## 8. 附录 · 跨模态 ρ 融合：从「模态内私有丢/留」到「跨模态联合选材」（可行性分析，规划级）

> **【实现状态 · 未实装 / 基础已移除】** 本附录为规划级可行性分析（本就不改代码）；其依赖的 §2.6 基础压缩子系统已从代码移除，故当前无任何实现可落地。分析保留为归档。

> 本节回应一个具体的扩展设想：在机器人等多模态冗余显著的任务里，§2.6 的 `ρ → 丢/留` 判据能否从「模态内私有」升级为「跨模态联合」，进而把 `ρ → 丢/留 → x̃ → E(共享主干)` 整条链跨模态合并、从多个模态里挑信息掉入 $Z$，从而缩减模型规模。本节只做**数学可行性分析，不改代码**；命题为**分析命题（未形式化）**，区别于 §1.0 的 Lean 已证结论。落地前须过 §8.8 的前提核对与 §8.9 的判据。

### 8.1 问题重述与 §2.6 的既有结论

§2.6 末尾给出当前多模态架构（原文图）：

```
触觉 x ─► M_触觉(私有) ─► ρ ─► 丢/留 ─► x̃ ─► E(共享主干) ─┐
视觉 x ─► M_视觉(私有) ─► ρ ─► 丢/留 ─► x̃ ─► E(共享主干) ─┼─► Z(跨模态共享潜空间)
文本 x ─► M_文本(私有) ─► ρ ─► 丢/留 ─► x̃ ─► E(共享主干) ─┘
```

并下了结论：**「$M$ 模态内私有，跨模态统一留给 $Z$」**——$\rho=\|v-Mk\|^2$ 只判「观测冗余」（同一模态内已被记忆吸收的信息），「语义冗余」（图像与文本说同一件事）应靠 §3.2 对齐损失在 $Z$ 层挤掉，不该提前到 token 层，理由是「不同模态的 token 语义空间不同、不可直接比，共享 $M$ 会容量争抢 + 灾难性遗忘」。

本附录讨论的正是这条结论的**反方向**：当跨模态冗余足够强（机器人场景），能否让 $\rho$ 也跨模态判定，从而在 $E$ 之前就把冗余信息跨模态裁掉。先把命题拆成两个可分别判定的子命题：

1. **(决策可跨模态)** $\rho$（及丢/留）能否以「其他模态 + 本模态记忆」为条件做判定？（§8.4 在额外 $(Y,\tilde x)$ 条件独立下只能证非严格条件 MI 不等式；实际裁剪长度/性能占优未证）
2. **(存储/前端可合并)** $M$ 与物理前端 $M_m$ 能否随之合并成一个共享模块？（§8.5 不可简单合并，token 空间不同）

### 8.2 信息论根基：共同原因 $W$ 与条件独立

跨模态冗余能被「识破」的前提是存在共同原因。设世界状态 $W$，各模态是其有噪观测：

$$X_m = f_m(W) + \eta_m,\qquad m=1,\dots,K, \tag{50}$$

其中 $\eta_m$ 为模态噪声。由 $W$ 为公共父节点，各模态**给定 $W$ 条件独立**：

$$X_m \perp\!\!\!\perp X_{m'} \mid W,\qquad \forall m\ne m'. \tag{51}$$

(51) 是本节一切结论的地基：它保证「跨模态冗余」有明确的信息论对象——凡是被 $W$ 决定、且被至少两个模态同时携带的那部分信息，就是冗余，可被安全识别并裁剪。

### 8.3 冗余 vs 互补：PID 分解与「机器人先验」

跨模态信息并非全是冗余，也非全是互补。用部分信息分解（PID, Williams & Beer 2010，参考文献 15）把总互信息三分：

$$I(X_{1:K}; W) = I_{\cap} + I_{\mathrm{uniq}} + I_{\mathrm{syn}}, \tag{52}$$

- $I_{\cap}$（冗余）：至少两个模态各自携带、可互相替代的公共信息——**跨模态 $\rho$ 可裁的对象**；
- $I_{\mathrm{uniq}}$（独占）：仅一个模态携带的信息——必须保留；
- $I_{\mathrm{syn}}$（协同）：只在「多模态联合」时才显现的信息——必须联合保留。

§3.3 互补压缩（式 19–20）强调的是 $I_{\mathrm{uniq}}+I_{\mathrm{syn}}$ 那部分（图像补文字丢的空间、文字补图像丢的时间语义）；本附录强调的是 $I_{\cap}$ 那部分。**二者不矛盾，是同一分解的两个分量**——互补性驱动「必须多模态」，冗余性驱动「可以跨模态裁剪」。

「机器人先验」的精确表述：设跨模态冗余占比

$$q = \frac{I_{\cap}}{I(X_{1:K}; W)} \in [0,1]. \tag{53}$$

机器人（视觉 / 本体感觉 / 触觉 / 控制指令常同时编码「末端位姿」）$q$ 大；图文 caption（文字补充图像没有的语义标签）$q$ 偏小。**跨模态 $\rho$ 的收益单调随 $q$ 增长**，$q\to1$ 时退化为「只需一个模态即可覆盖 $W$」的极限。

### 8.4 跨模态 $\rho$ 的单调占优（可行性定理）

把 §2.6 的「可约损失 / 显著性」判据从模态内推广到跨模态。模态 $m$ 位置 $t$ 的显著性：

$$s^{\mathrm{intra}}_{m,t} = I(x_{m,t}; Y \mid \tilde x_m),\qquad
s^{\mathrm{cross}}_{m,t} = I(x_{m,t}; Y \mid \tilde x_m,\ x_{-m}), \tag{54}$$

其中 $\tilde x_m$ 是本模态已留子集、$x_{-m}$ 是其余模态观测。二者都是 §2.5 式 (14) DIB 目标「在固定容量下最大化 $I(Z;Y)$」的单 token 代理；$s^{\mathrm{intra}}$ 对应 §2.6 的 $\rho=\|v-Mk\|^2$（以本模态记忆 $M$ 为条件），$s^{\mathrm{cross}}$ 以「本模态记忆 + 全部其他模态」为条件。

> **命题 12（跨模态显著性的条件 DPI，分析命题）**：若直接假设 $X=x_{m,t}$ 与 $C=x_{-m}$ 在给定 $(Y,Z=\tilde x_m)$ 后条件独立，则有限字母表条件 DPI 给出
> $$I(x_{m,t}; Y \mid \tilde x_m,\ x_{-m}) \;\le\; I(x_{m,t}; Y \mid \tilde x_m), \tag{55}$$
> 即 $s^{\mathrm{cross}}_{m,t}\le s^{\mathrm{intra}}_{m,t}$。**式 (51) 的 $X_m\perp X_{m'}\mid W$ 本身不蕴含这个 $(Y,\tilde x_m)$ 条件独立**；还需说明 $W,Y,\tilde x_m$ 的决定关系或把该条件独立显式加入命题。故式 (51) 只能作为动机，不能称为式 (55) 的充分已证前提。
> 此外，$I_\cap>0$ 不自动推出严格不等号，更不自动推出可删 token 数或 $L_{\mathrm{kept}}$ 严格下降；这些需要具体阈值、冗余度量和裁剪规则，目前均未形式化。
> *(Lean 状态：`conditional_data_processing_with_context` 直接假设 $I(X;C\mid Y,Z)=0$ 并证得上述不等式。XOR 反例在文件注释中说明条件独立不可省，但未形式化为 witness；连续 MI 未证。)*

**规模缩减的排序推论。** 定义三条管线（保留相同 $I(Z;Y)$）：

- $P_0$（现状，§2.6）：只按 $s^{\mathrm{intra}}$ 丢/留；
- $P_1$（跨模态门控，私有 $M$ 保留）：按 $\min(s^{\mathrm{intra}}, s^{\mathrm{cross}})$ 丢/留；
- $P_2$（全合并共享 $M$）：整链合并。

只有在三类管线采用**同一硬阈值、同一评分估计且每步独立按显著性丢弃**等额外规则下，才可能讨论保留长度的单调关系；“取 $\min(s^\mathrm{intra},s^\mathrm{cross})$”也不自动保证实际丢弃集合包含于 $P_0$，因为阈值、归一化和反馈变化都会影响后续评分。因此式 (56) 只能作为**特定裁剪规则下的设计目标**，不能由条件 DPI 推出。

命题 12 只给条件互信息的非严格不等式，不保证“数学上占优”或 $L_{\mathrm{kept}}$ 严格缩短；$P_1,P_2$ 还引入新的塌缩模式（§8.6），可达到的保留互信息未必不降。

### 8.5 关键难点 1：决策可跨模态，存储/前端不可简单合并

命题 12 只证明「$\rho$ 的**条件集**可以跨模态」，不等于「$M$ 和 $M_m$ 可以合并」。§2.6 的 token 空间不可比论据依然成立：不同模态 token 语义空间不同，直接共享 token 级记忆会容量争抢 + 灾难性遗忘。更致命的是一个**循环依赖**：

- 若 $M$ 要跨模态共享，它必须以「共同的语义空间」为 key/value；
- 而这个共同空间正是 $E$ 的产出 $Z$（或 $Z$ 的预览）；
- 于是「在 $E$ 之前用一个共享 $M$ 判冗余」就要求先有一个 mini-$E$ 把各模态投到公共空间——这与「缩减 $E$ 的规模」目标相悖。

因此「跨模态合并」的正确形态是**分而治之**，与 §2.8「薄接口 + 厚共享主干」一致：

- **跨模态门控（可共享、可小）**：一个共享的世界状态摘要 $\hat W$（如对 $Z$ 的浅层预览 / 共享注意力读出），在其上算跨模态冗余 $\rho^{\mathrm{cross}}_{m,t}=\|v_m-\hat W k_m\|^2$；
- **物理前端 $M_m$ 与私有记忆（保持私有、保持薄）**：只在各自 token 空间内做「先写后压」，负责 $\rho^{\mathrm{intra}}_m$。

这同时化解了 §2.6「语义冗余应在 $Z$ 层挤掉」与本附录「语义冗余可提前裁」的表面矛盾：**跨模态冗余确实提前裁了，但裁的判据落在共享语义空间（$\hat W$），而不是在不可比的 token 空间硬比。** §2.6 的「$M$ 私有」是保守基线，本附录的「跨模态门控」是激进扩展，二者在式 (14) 的 DIB 最优处收敛，差别只在把可压缩预算提前到 $E$ 之前兑现了多少。

### 8.6 关键难点 2：跨模态 $\rho$ 的「模态饥饿」——新的塌缩模式

§2.6 的 ε 强制采样防的是「token 级自我强化退化」；跨模态 $\rho$ 引入一个**更粗粒度**的新塌缩模式：

- 模态 $m$ 前端的梯度 $\propto \mathbb{E}[\mathrm{keep}_{m,t}]$（被保留 token 比例）；
- 若某模态的信息总被其他模态覆盖（$s^{\mathrm{cross}}_m$ 恒小），跨模态 $\rho$ 会把它整体裁掉 → 前端梯度 $\to0$ → 该模态编码器塌缩；
- 到推理时若覆盖模态被遮挡 / 高噪，已塌缩模态无法兜底 → 出现「单点失效」。

这与 §3.2 命题 6（交叉掩码防模态坍缩）方向**相反**：交叉掩码强迫每个模态去补其他模态的缺失（把坍缩模态拽回非平凡），跨模态 $\rho$ 却奖励裁掉冗余模态（把「暂时冗余」变成「永久塌缩」）。二者必须**并用**而非互替。

**数学判据与防御。** 保持每个模态的保留比例有正下界：

$$\mathbb{E}[\mathrm{keep}_{m,t}] \ge \epsilon_m > 0,\qquad m=1,\dots,K. \tag{57}$$

(57) 是 §2.6 ε 强制采样从「token 层」到「模态层」的推广（§2.6 是 2–5% 低 $\rho$ 保留，(57) 是每模态最低保留比例），并与 §3.4 PAC 的「分层 lr / 锚定 ≠ 冻结」同源：都是给「信息暂时冗余但结构上必需」的通道留一条梯度通路。

**历史落地注记（该实现已随 ρ 子系统移除）**：当时每模态一个 `RhoCompressor` 实例（image/text 各一），(57) 的 $\epsilon_m$ 即该实例的 `rho_eps_keep_modal`；`RhoCompressor._enforce_modal_keep` 在 `keep.mean()<\epsilon_m` 时从 drop 集合随机补足到 $\epsilon_m$。与 token 级 `eps_keep`（drop 内 ε 比例强制保留）的区别：后者是「被丢 token 的 ε 抽样」，前者是「全模态保留比例的硬下界」。默认 `rho_eps_keep_modal=0`（关闭，随 `rho_compress` 一并启用），因跨模态 $\rho$ 压缩（§8）本身尚未实装、当前无模态饥饿触发条件。

### 8.7 规模缩减到底省在哪

对照 §2.2.7 的参数量公式与三档规则，把「缩减模型规模」拆成可检验的三项：

| 缩减来源 | 量级 | 依据 | 备注 |
|---|---|---|---|
| 入 $E$ 序列长度 $L_{\mathrm{kept}}$ 下降 | 计算 | attention $O(L^2)$，$L_{\mathrm{kept}}<\sum_m L_m$ | 降低单步 FLOPs，**非参数量** |
| $E$ 可缩小而容量不减 | 参数 | $P_E\approx12\,n\,d_{\mathrm{hidden}}^2$（§2.2.7） | 输入去冗余后，同样 $I(Z;Y)$ 用更小 $d_{\mathrm{hidden}}$/n 即可达 |
| 共享跨模态门控 + 薄前端 | 参数 | §8.5 | 省 $K$ 个私有「冗余编码」的重复开销，**唯一真正合并的部件** |

结论：跨模态 $\rho$ 的**直接**收益是计算量（$L_{\mathrm{kept}}$ 下降）与「等容量下更小 $E$」；「合并 $K$ 个私有 $M$」只对**门控层**成立（§8.5），物理前端不能合并。规模三档的伸缩仍由 §2.2.7 的 $r=d_{\mathrm{hidden}}/d$ 与 $P_E$ 同构控制——跨模态 $\rho$ 不改调用约定，只在 $E$ 前多一道共享门控，纯增量、可配置开关（沿用 §2.6 `rho_compress` 的 warmup 开关思路）。

### 8.8 前提核对（对照 math.md 既有契约）

| 契约 | 是否仍满足 | 说明 |
|---|---|---|
| $Z$ 全程连续（§2.6 接口契约） | ✅ | 丢/留发生在 token 层、$E$ 之前，$E$ 输出仍连续 $Z$ |
| 不施加语义量化瓶颈（§2.6） | ✅ | 门控是 token 级布尔掩码，非 $Z$ 量化 |
| 有损只发生在 token 层（§2.6） | ⚠️ 部分修订 | 跨模态 $\rho$ 把「语义冗余」也提前到 token 层裁，§8.5 已论证这不违反 §2.6 本意（判据在共享语义空间） |
| 反塌缩（§2.2.4 / §2.6 ε / §3.2 命题 6） | ⚠️ 历史实现，现已移除 | 式 (57) 的模态饥饿下界曾由 `rho_eps_keep_modal` 实现；当前 ρ 压缩子系统已删除，不再是现存保证 |

### 8.9 结论与落地判据

**可行性结论**：在直接满足所需 $(Y,\tilde x_m)$ 条件独立时，条件 DPI 给出式 (55) 的非严格单调不等式；式 (51) 到该前提的桥接、严格收益和“$q$ 足够大即当且仅当缩减”均未证明。因此跨模态 $\rho$ 的规模/计算缩减仍是依赖具体裁剪规则与冗余比例的可行性假设，而非已证单调占优定理。但它引入两个新约束：**门控必须落在共享语义空间（§8.5），并须加每模态反饥饿下界（§8.6 式 57）**。这不是对 §2.6 的否定，而是把「$M$ 私有」的保守结论在冗余显著场景下放宽的**激进扩展**。

**落地判据（可检验）**：

| 判据 | 实验 | 阈值 |
|---|---|---|
| $q$ 是否够大 | 跨模态预测探针：用其余模态预测本模态 token 的互信息估计 $\hat I_{\cap}$ | $\hat q > 0.5$ 才值得上 $P_1$ |
| 冗余是否可被 $\hat W$ 捕捉 | 共享门控 $\hat W$ 下，$s^{\mathrm{cross}}$ 与 $s^{\mathrm{intra}}$ 的差 | 差显著 > 0（否则 $P_1$ 无增益） |
| 是否触发模态饥饿 | 训练中每模态 $\mathbb{E}[\mathrm{keep}_{m,t}]$ 曲线 | 任意模态跌破 $\epsilon_m$ 即回退 $P_0$ |

**落地顺序**：先 $P_1$（跨模态门控 + 私有 $M$）验证 $q$ 与增益，再评估 $P_2$（共享 $M$）——$P_2$ 的循环依赖（§8.5）未解前不要一步到位。三档伸缩：tiny/small 冒烟用 $P_0$ 验证正确性基线，中型 0.3B–7B 接真实多模态数据时评估 $P_1$ 的 $q$ 与计算收益。
