# 现行数学推导（按 § 局部阅读）

> 默认入口是 [现行数学契约](current-contract.md)。本文件保存当前代码仍在执行、或直接约束当前实现的详细推导与诊断；不要从头到尾通读。修改具体机制时，按 `§x.y` 检索对应章节，并同时阅读其前提、反例和证明边界。
>
> §0 是符号映射；§1.0 是**全量 Lean 对照索引**，其中也列有归档命题。未启用、默认关闭、已移除或纯规划理论在 [归档理论](archive.md)，不得直接作为现行实现依据。返回 [math.md 索引](../math.md)。

---

<a id="math-L7"></a>
<a id="sec-0"></a>
## 0. 符号表与源码映射

| 数学符号 | 含义 | 源码对应 |
|---|---|---|
| $x, x_c, x_y$ | 干净图文对、掩码上下文、干净目标 | `(img, txt)`；掩码见 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `mask_patches`/`mask_text` |
| $E_\theta$ | 在线编码器（接收梯度，图像/文本各一） | `model.image_online`/`model.text_online`，[jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) 的 `MultimodalJEPA` |
| $E_\xi$ | 目标编码器（仅 EMA 更新，图像/文本各一） | `model.image_target`/`model.text_target`，[jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) 的 `MultimodalJEPA` |
| $P_\phi$ | 共享的逐位置 JEPA 潜变量预测器 | `model.predictor`，[representation.py](file:///home/simon-ma/JEPA/model/representation.py) 的 `LatentPredictor`；图文训练损失共用此模块 |
| $G_\theta,G_\xi$ | 在线 / EMA 的 \(d\) 维共享关系核心 | `shared_online`/`shared_target`（`share_trunk=True`）或各编码器 `core`；输入输出均为 \(L_m\times d\) |
| $Q,K/V$ | target query 与 source token 的跨模态读取 | `img_from_txt`/`txt_from_img` 与 Flow `cond_reader`，[representation.py](file:///home/simon-ma/JEPA/model/representation.py) 的 `CrossModalReader` |
| $v_\psi$ | Flow Matching 速度场预测器（欧氏 OT 直线基线） | [flow.py](file:///home/simon-ma/JEPA/model/flow.py) 的 `VelocityField`（已实现；测地整流 / RFM 见 §4.1.6–4.1.8） |
| $D_\eta$ | 潜变量→各模态解码器 | `model.image_decoder`/`model.text_decoder`，[decoder.py](file:///home/simon-ma/JEPA/model/decoder.py) 的 `ImageDecoder`/`TextDecoder` |
| $D$ | 通用解码器记号（$R_I/g/R_V/R_A$ 的并称，§3.9），把 $Z$ 渲染回模态，对重建/生成无差别 | 概念量（§3.9） |
| $H(X)$、$h(X)$ | Shannon 熵 $H(X)=-\sum_x p_x\log_2 p_x$（离散）；微分熵 $h(X)=-\int p_X\log_2 p_X$（连续） | §2.3；此 $H$/$h$ 为熵，区别于 §3.9 的隐含模式编码 $H$、状态 $h$ |
| $I(X;Y)$ | 互信息 $=H(X)+H(Y)-H(X,Y)=H(X)-H(X\mid Y)$ | §2.3–2.5；写作 $I(\cdot;\cdot)$，区别于图像观测 $I$ |
| $D_{\mathrm{KL}}(p\,\|\,q)$ | KL 散度（相对熵）$=\sum_x p_x\log_2\frac{p_x}{q_x}$（离散），$\int p\log_2\frac p q$（连续） | §3.5/§4/§5；$p\ll q$ 时有限，否则 $+\infty$ |
| $\mu$ | EMA 衰减系数 | `ema_decay=0.99`，[config.py](file:///home/simon-ma/JEPA/model/config.py) 的 `MJEPAConfig` |
| $L_m$ | 模态 $m$ 的有效/物理 token 长度；图文独立 | 图像由 `n_patches` 决定，文本由 `text_max_len` 决定；不再要求 $L_T=L_I$。比较左右 pad 时只对齐第 $j$ 个有效内容槽 |
| $v_{b\ell},q_{b\ell}$ | 有效位与有效内容序号 | 文本 `valid` / `content_position_ids`；mask token 仍有效，pad 不参与注意、SSM 内容输入及约定的统计 |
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

<a id="math-L45"></a>
<a id="sec-1.0"></a>
## 1.0 Lean 形式化对照（成熟结论，后续思考可略过）

本节把文中核心命题 / 公式与 [`lean-math/LeanMath`](file:///home/simon-ma/JEPA/lean-math/LeanMath) 的形式化结果对照。标为 ✅ 的 Lean theorem 已随 `lake build`（Lean 4.36.0 + mathlib）编译验证，未发现实际 `sorry`/新增 `axiom`；标为 ⚠️ 的行只表示**部分结论、限定前提或代数核心**成立，不能整行当作完整命题已证。引用时必须同时阅读该行的限定条件。完整推导、历史状态与「发现的问题」见 [lean-math/README.md](file:///home/simon-ma/JEPA/lean-math/README.md)。

| 命题 / 公式 | Lean 证明（文件 : 定理） | 状态 |
|---|---|---|
| 式 (1)–(2) 最大熵 $H(T)\le L\log_2\|\mathcal V\|$ | `InfoTheory/Entropy.lean` : `entropy_le_log_card` | ✅ 已证 |
| 式 (3) 确定性信道 $I(Z;T)=H(T)$ | `InfoTheory/InfoTheory.lean` : `mutualInformation_eq_entropy_of_deterministic` | ✅ 已证 |
| 式 (15) 链式法则 $H(T)=I(T;Y)+H(T\|Y)$ | `InfoTheory/InfoTheory.lean` : `entropy_marginalX_eq_mutualInformation_add_condEntropyYX` | ✅ 已证 |
| 命题 1（有损性，离散核心） | `InfoTheory/Lossy.lean` : `exists_collision_of_card_lt` | ✅ 单向鸽笼；「任意分辨率」措辞已收紧（DEV §2.1 的单向鸽笼边界） |
| 命题 2（失真地板，离散核心） | `InfoTheory/Lossy.lean` : `decoder_cannot_invert` | ✅ 已证 |
| 命题 3（摘要性 / 信息瓶颈存在性） | 有限确定信道：`InfoTheory/DataProcessing.lean` : `data_processing_inequality` / `condEntropyYX_coarsening` / `mutualInformation_nonneg` / `mutualInformation_le_entropy` | ⚠️ 部分形式化：有限确定信道的 DPI（信息瓶颈的代数核心）已证；连续率失真 / 信息瓶颈最优解的**存在性**属测度论范畴（式 8–12），mathlib 暂缺、无离散核心可归约，见 §1.0 的证明边界 |
| 命题 4（模态不对称） | 离散地板：`InfoTheory/Lossy.lean` : `decoder_cannot_invert`（同命题 2） | ⚠️ 半形式化：文本侧失真地板（命题 2）已证；连续通道失真→0 为率失真渐近（式 8–12，未形式化），完整不对称命题未单独形式化，见 §1.0 的证明边界 |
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
| §2.14 动态关系场（DEV）：门控界、源/query 置换与空集、标量幅度/收缩、计数及非单射 witness | `Encoder/RelationField.lean` : `gate_lipschitz_quarter` / `message_perm` / `avgMessage_perm` / `query_perm_equivariant` / `avgMessage_empty` / `avgMessage_abs_le` / `damp_nonexpansive` / `pairScalars_le_LqLsD` / `avgMessage_not_injective` | ✅ 有限标量核心已证；完整向量范数、真实 kernel、梯度非零、语义对应和训练收益未证，不属于现行机制 |
| §2.2.16 C66 Q 支路适配器（DEV，默认 `none`）：spike 0/1、硬 reset 两支、零输入不发放、有限平均率 \([0,1]\)、零输出残差 | `Encoder/ReaderSpikingAdapter.lean` : `spike_mem_unit_interval` / `reset_of_lt` / `reset_of_le` / `zero_input_zero_state_no_spike` / `finite_mean_spike_rate_bounds` / `residual_zero_output` | ✅ 有限标量代数已证；不证 surrogate 真导数、膜电位全局有界、梯度非零、真实 kernel、训练收益或收敛 |
| 命题 11（重建 $L_0$ vs 生成 $L_{\ge1}$） | `Reasoning/Semigroup.lean` : `generation_iff_not_reconstruction` / `generation_iff_moves_some_point` | ✅ 已证 |
| 命题 7 / 8 / 9（设计 / 诊断断言） | — | ⚠️ 非可形式化定理，见 §1.0 的设计断言说明 |
| 命题 6（交叉掩码防坍缩，§3.2） | — | ⚠️ 设计断言：训练动力学断言（梯度拽回非平凡），非可形式化定理，同命题 7/8/9，见 §1.0 的设计断言说明 |
| §3.7.3 谱夹层 vs §3.7.1 $\rho<1$ | `Reasoning/SpectralSandwich.lean` : `sandwich_strictly_stronger_than_rho_lt_one` / `sandwich_implies_contracting` / `contracting_implies_iterates_tendsto_zero` / `exists_contracting_not_sandwich` | ✅ 已证（谱夹层严格强于 $\rho<1$，见 §3.7.3 的谱夹层边界） |
| §3.7.4 命题 0：ZOH 离散化 $\bar A_i=e^{\Delta_i A_i}$，$A_i<0\land\Delta_i>0\Rightarrow 0<\bar A_i<1$（仅逐点区间；时变扫描的一致收敛仍需统一 $\bar A_i\le1-\gamma<1$，下界 $>0$ 非单步归零） | `Reasoning/SelectiveScanSpectral.lean` : `zohCoeff_in_unit_interval` | ✅ 已证（换主干 SSM 实现为 mamba_ssm 前的门禁，无 sorry / 无新增公理） |
| §3.7.4 命题 1：$\Delta_i\in[\Delta_{\min},\Delta_{\max}]$（$\Delta_{\min}>0$）、$A_i\in[A_{\min},A_{\max}]$（$A_{\max}<0$）⇒ 指数 $\Delta_i A_i\in[\Delta_{\max}A_{\min},\Delta_{\min}A_{\max}]$；选 $\delta,\gamma$ 使 $e^{\Delta_{\max}A_{\min}}>\delta$、$e^{\Delta_{\min}A_{\max}}<1-\gamma$ ⇒ $\bar A$ 满足 `SpectralSandwich.sandwich`（谱夹层上下界同时夹） | `Reasoning/SelectiveScanSpectral.lean` : `zohVec_exp_bounds` / `zohVec_sandwich` | ✅ 已证 |
| §3.7.4 命题 2：上界 $\bar A_i\le 1-\gamma$（$0<\gamma\le1$）⇒ `SpectralSandwich.contracting`（$\rho<1$，齐次前缀积→0，收敛契约；上界单独足够收敛，下界 $\delta$ 另责反单步塌缩） | `Reasoning/SelectiveScanSpectral.lean` : `zohVec_upper_bound_implies_contracting` | ✅ 已证 |
| §3.7.4 命题 3：退化等价——$\Delta,A$ 输入无关（常数）⇒ $\bar A$ 逐维为同一常数 $c\in(0,1)$，匹配 `SSMBlock.make_contractive_a` 的逐维常数 $a\in(\delta,1-\gamma)$；且任意 $a\in(0,1)$ 都可由某组 $(\Delta_0>0,A_0<0)$ 经 ZOH 精确还原（满射性）⇒ 只证明单系数满射与常数退化，不证明完整 SSMBlock 逐字等价或全部行为包含 | `Reasoning/SelectiveScanSpectral.lean` : `zoh_constant_degeneration` / `exists_zoh_realizes` | ✅ 系数命题已证；完整后端等价未证 |
| §2.9 复杂度 $O(\cdot)$ 表 / 「超越 Mamba」经验断言 | — | ⚠️ 设计分析，非 Lean 可形式化（复杂度未机械化），见 §2.9.6 与 §2.9.6 的选型边界 |
| §3.4.2 引理 1 / 定理 1：在固定非零回归系数 $x$、目标逐步漂移 $\ge\delta>0$ 的条件下，仿射回归最优解追踪目标且非 Cauchy | `Reasoning/Curriculum.lean` : `minimizer_tracks_target` / `minimizer_drift_lower_bound` / `minimizer_not_cauchy_of_target_drifts` / `not_cauchy_of_step_ge_eps` | ✅ 已证（非一般随机梯度收敛定理） |
| §3.4.2 实例化：固定 $a,z,z_0,k\ne0$ 时，$\Psi$ 改端 / Flow / $\rho$ 记忆的标量回归目标追踪上游表征；$\Psi$ 有非 Cauchy 推论，Flow 有目标漂移传递定理 | `Reasoning/Curriculum.lean` : `psi_change_side_tracks_target` / `psi_change_not_cauchy_of_target_drifts` / `flow_target_tracks_encoder` / `flow_target_drifts_of_encoder_drifts` / `rho_memory_tracks_feature` | ⚠️ 代数追踪已证；$\rho$ 的“收敛要求平稳输入”原 `True` 占位已删除，完整移动目标收敛论未证 |
| §3.4.2 定理 5：`stage_chain_well_posedness` 只证一对相邻阶段在等距追踪下的非 Cauchy；`psi_change_noncauchy_under_target_drift`（旧名 `four_stage_chain...`）只证 Ψ 单阶段 | `Reasoning/Curriculum.lean` : `stage_chain_well_posedness` / `psi_change_noncauchy_under_target_drift` | ⚠️ 非完整 S1→S2→S3→S4 链；“任一上游非平稳⟹所有下游不适定”未证 |
| §3.4.2 指标动态门控安全性质：不误推进（非平稳 ⟹ 不进 S3）+ 前进性（到回退上界强制推进）+ 充要刻画 | `Reasoning/CurriculumDynamicGating.lean` : `no_advance_when_nonstationary` / `eventually_advances` / `not_advance_iff_nonstationary_and_before_max` | ✅ 已证 |
| §3.4.2 合成门控（质心漂移 ∧ M̄ Δ 阈值条件）：合取使调度更严（合成推进⟹基础推进，只延迟提前推进）+ 前进性 + Δ≡0 回退等价。**只证调度逻辑，不证 Δ 是真实尺度漂移/平稳的可靠指标**；矩阵 DS 对应命题未证 | `Reasoning/CurriculumDynamicGating.lean` : `combined_stricter_than_base` / `combined_no_advance_when_nonstationary` / `combined_eventually_advances` / `combined_reduces_to_base_when_delta_zero` | ✅ 调度规则已证；诊断有效性未证 |
| §3.4.2 $\varepsilon$ 阈值 / 滑窗 $w$ / $t_{\max}$ 回退上界 / 抗塌缩就绪阈值的**具体取值** | — | ⚠️ 设计断言：门控**规则**的安全性质已证（上一行），但阈值取值依赖表征尺度与 batch 噪声，由 tiny/CPU 冒烟标定，非可形式化定理，见 §3.4.2 与 §3.4.2 的调度边界 |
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
| §2.2.9 EBReg 速度-分数对偶：OT 直线路径下 (1-t)·s = t·u - z_t（两边 = -z₀）；u=(z_t+(1-t)s)/t、s=(t·u-z_t)/(1-t)（Flow 速度场 ⟺ **同一 OT 插值分布**的 score 场仿射等价）。该定理不覆盖独立高斯平滑 DSM 的原始 σ，不推出 t/σ 可共用条件嵌入；条件解耦见 §2.2.14.23 | `AntiCollapse/SecondOrder/EBReg.lean` : `velocity_score_duality` / `velocity_from_score` / `score_from_velocity` / `ot_condScore_ne_gaussSmoothScore_witness` | ✅ 已证；C1 给出 OT score 与高斯平滑 score 的有限反例 |
| §2.2.9 EBReg 高斯 score 锚：N(0,I) 的 score = -z，锚损失 (s+z)² 在高斯 score 处=0、塌缩 score（s=0）在非原点处>0 | `AntiCollapse/SecondOrder/EBReg.lean` : `gauss_score_anchor_zero` / `collapse_score_anchor_pos_of_ne_zero` | ✅ 已证 |
| §2.2.9 EBReg/IConE 均匀性塌缩惩罚：塌缩⟹两两距离=0；存在不同样本⟹两两距离平方和>0（多样性构造排除塌缩） | `AntiCollapse/SecondOrder/EBReg.lean` : `constant_implies_zero_dist` / `distinct_pair_implies_pos_dist` | ✅ 已证 |
| §2.2.9 IConE anchor 表塌缩排除：表塌缩⟹多样性距离=0；存在不同实例⟹>0；instance 表参数 n·d 严格大于无参数均匀性 | `AntiCollapse/SecondOrder/IConE.lean` : `collapsed_implies_zero_diversity` / `distinct_anchor_implies_pos_diversity` / `anchor_table_params_gt_uniformity` | ✅ 已证 |
| §2.2.9 全协方差升级：Bures-Wasserstein 协方差匹配 d_B(Σ,I)²=Σ(√λ_i-1)² 正定度量、等号⟺Σ=I、塌缩(λ_i=0)时惩罚**值**≥1（损失值有界；√λ 的导数在 λ→0⁺ 时无界，不能称“梯度有界”）；log-det 惩罚全1时=0、下界 d-tr(λ)（λ→0 无界防低秩），但**零集不唯一**：`(2,1/2)` 也为 0 | `AntiCollapse/SecondOrder/CovarianceReg.lean` : `bures_penalty_nonneg` / `bures_penalty_zero_iff_identity` / `bures_penalty_collapse` / `logdet_penalty_identity` / `logdet_zero_not_imply_all_one` / `logdet_penalty_ge_trace_gap` | ✅ 已证（含 log-det 零点唯一性的否定反例） |
| §2.2.9 Wang-Isola 均匀性框架：均匀性损失 L_unif=log(Σexp(-t‖z_i-z_j‖²)/n²) 塌缩时=0（最大值）、非塌缩时<0（严格分离）；对齐损失塌缩时=0（对齐单独无法检测塌缩，均匀性不可省） | `AntiCollapse/SecondOrder/Uniformity.lean` : `unifLoss_constant_zero` / `unifLoss_nonconstant_neg` / `align_loss_collapse_zero` | ✅ 已证 |
| §2.2.10 一般反塌缩机制（谱势族）：谱势 $\rho$ 满足非负 / 唯一零点在 $1$ / $\rho(0)>0$ / 连续 ⇒ 一般损失 $L_\rho=\sum_i\rho(\lambda_i)$ 非负、$L_\rho=0\iff$ 谱全 $1$（各向同性满秩）、塌缩（$\exists\lambda_i=0$）$\Rightarrow L_\rho\ge\rho(0)>0$；Bures $(\sqrt s-1)^2$ 与谱高斯 $(s-1)^2$ 是实例还原；`gaussSpectralρ_hasDerivAt_collapse` 只证 $\rho'(0)=-2$，`covMatrix_constant_path_hasDerivAt_zero` 另证精确常数批上 $dC/dt=0$，故不能推出 $dL/dX\ne0$；主桥接：**在 Lean 的总体协方差 $C=X_c^\top X_c/n$、$n\ne0,d\ne0$ 且给定可对角化谱的理想有限 batch 模型中**，$L_\rho=0\iff C=I\iff$ gauss$=0\land$cov$=0\Rightarrow$ var$=0$；当前谱实现已改为 $C/n$ 且不预加 $\varepsilon I$，均值版零集另见 `meanGaussSpectralPenalty_zero_iff_isotropic`；训练动力学不在该定理内 | `AntiCollapse/Spectral/SpectralAntiCollapse.lean` : `spectralPenalty_zero_iff_isotropic` / `spectralPenalty_collapse_strict_pos` / `spectralPenalty_full_collapse` / `bures_eq_spectralPenalty` / `gaussSpectralPenalty_zero_iff_isotropic` / `diagonalizable_matrix_eq_one_iff_spectrum_isotropic` / `spectralPenalty_zero_iff_gauss_cov_zero` / `spectralPenalty_zero_implies_all_second_order_zero` / `covMatrix_constant_add_smul_eq_sq` / `covMatrix_constant_path_hasDerivAt_zero` / `spectral_covariance_chain_has_zero_derivative_at_constant_batch` | ✅ 已证（零集限理想口径；编码器梯度未证） |
| §2.2.11 反塌缩分类、谱势族可替代性边界与广义谱势族 GSP：分类沿「作用对象/统计阶数/目标集/所防塌缩类型」四轴；在理想总体协方差口径下，谱高斯可替代 var/gauss/cov，Bures 可精确还原；**log-det 因零集不唯一不能称为等价**；谱势族不能替代全分布匹配 / 算子谱夹层 / 锚点 / 结构（有限 batch witness）；GSP 把谱势族（点目标 $\{1\}$）与算子夹层（区间目标 $[\delta,1-\gamma]$）统一为特例（`pointTarget` / `intervalPotential`），两实例零集互不蕴含 ⇒ GSP 为真推广；连续 $\varphi$ 保 $Z$ 连续、GPU 仅一次 eigvalsh | `AntiCollapse/Spectral/GeneralizedSpectralAntiCollapse.lean` : `gen_zero_iff_all_healthy` / `gen_collapse_strict_pos` / `pointTarget_eq_spectral` / `interval_zero_not_point_zero` / `point_zero_not_interval_zero` / `spectral_family_cannot_substitute_higher_moment` / `witness_isotropic` / `witness_kurtosis_pos` | ✅ 已证 |
| §2.2.12 从二阶谱到全分布（核技巧 / 核均值嵌入 / MMD）：线性核 Gram 与协方差非零谱相同（Sylvester；完整谱需处理零谱重数），其线性谱统计只到二阶；换非线性特征核（Gaussian RBF，特征核 ⇒ 均值嵌入单射 ⇒ 匹配核均值 = 匹配全分布，Bochner+Fourier 唯一性为 prose）；MMD² 为核 Gram 上纯二次型，GPU 友善（一次 matmul + 逐元素 exp，无需 SVD）、连续核保 $Z$ 连续。Lean 核心：线性核 MMD 只看均值（≤1 阶）；存在均值与方差都相同（=0/1）但 Gaussian 核 MMD²>0 的 witness——核机制严格强于二阶，闭式经 Bernoulli 有理界归约到 `norm_num` | `AntiCollapse/Kernel/KernelFullDistribution.lean` : `mmd2_lin_eq_mean_dist_sq` / `mmd2_self_zero` / `witness_equal_second_order` / `witnessX_variance_one` / `witnessY_variance_one` / `witness_mmd2_closed_form` / `equal_second_order_but_gaussian_mmd2_pos` | ✅ 已证 |
| §2.2.10.3 均值谱损失：`meanSpectralPenalty = spectralPenalty/d`（$d>0$）不改变零集，`meanGaussSpectralPenalty_zero_iff_isotropic` 对应当前 `pen.mean()`；当前实现使用总体 $C/n$、不预加 epsI | `SpectralAntiCollapse.meanSpectralPenalty_zero_iff_isotropic` / `meanGaussSpectralPenalty_zero_iff_isotropic` | ✅ 已证（2026-12-04） |
| §2.2.10.4 谱高斯 Frobenius 重写：对称可对角化 $C$ 下 $(1/d)\sum_i(\lambda_i-1)^2=(1/d)\|C-I\|_F^2$；仅工程等价，不是训练动力学等价 | `SpectralAntiCollapse.mean_gaussSpectral_eq_frobenius` / `trace_sq_similarity` / `trace_sq_eq_sum_entries_sq` / `trace_sq_diagonal` | ✅ 已证（2026-12-04） |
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
| §2.2.14 命题 M2（对当前聚合量的梯度局部性）：历史 `detach` 时，固定目标损失对当前 $M2_B$ 或 $\mu_B$ 的偏导只含历史常数与当前聚合量；任意阶另有聚合不变性。**不证明对 $X$/θ 非零，也不等价于完整窗口联合损失梯度**；先前 microbatch 在同 step 内已 detach | `AntiCollapse/SecondOrder/CumulativeMemory.lean` : `m2_grad_wrt_mB2` / `m2_grad_wrt_mB`；`AllOrdersMoment.lean` : `mk_aggregate_invariance` | ✅ 聚合量偏导/不变性已证；真实梯度非零与完整窗口梯度未由该命题覆盖 |
| §2.2.14 命题 M3（**标量**固定目标 EMA 可分性）：同一标量观测的普通 EMA 下，恒零序列损失 $>0$；$x_t\le c<\tau$ 且 $v_0\le c$ 时 EMA 不越过 $c$、每步损失严格正；观测最终为 $v$ 时 EMA 收敛到 $v$。**不覆盖矩阵 Chan-EMA 总协方差、均值差组间项或平均标准差诊断**，不能泛称 $\bar M$ 已证“无陈旧掩盖” | `AntiCollapse/SecondOrder/CumulativeMemory.lean` : `m3a_collapse_stays_collapsed` / `m3a_collapse_loss_pos` / `m3_stays_below` / `m3b_no_stale_masking` / `m3_tendsto_eventually_const` / `m3c_steady_loss_pos` | ✅ 标量定理已证；矩阵总矩推广未证 |
| §2.2.14 命题 M4（训练-推理分岔不变性）：推理旁路 $\bar M$ 不改变训练最优解、不破坏 $Z$ 连续——损失提升到 $X\times I$（$I$ = $\bar M$ 推理开关）只投影 $X$ 分量，故损失值 / 全局极小 / KKT 最优性均与开关无关（推广 `InferenceCompress.kkt_invariant_under_inference_switch` E1）；推理旁路 = 恒等 ⇒ 输出只依赖编码器输出、与批内 / 历史统计无关（推广 E2 对照 `identity_inference_batch_invariant`），batch-invariant 且保 $Z$ 连续 | `AntiCollapse/SecondOrder/CumulativeMemory.lean` : `m4_loss_indep_of_switch` / `m4_global_min_invariant` / `m4_kkt_invariant_under_mbar_switch` / `m4_inference_batch_invariant` | ✅ 已证（无 sorry / 无新增公理，lake build 通过） |
| §2.2.14 命题 M5（per-modality 正门控保持反塌缩）：$\lambda_m>0$ 缩放模态 $m$ 的逃逸项不改变联合零损失集（$\sum\lambda_m\mathrm{varPenalty}(\sigma_m)=0\iff\forall m,\sigma_m\ge1$）、任一模态塌缩 $\sigma_{m_0}=0$ ⇒ 联合损失 $>0$、逃逸方向不反转——把 `AsymmetricEscapeWeighting.joint_asymmetric_*`（两模态）推广到任意有限模态族 | `AntiCollapse/SecondOrder/CumulativeMemory.lean` : `m5_family_zero_iff` / `m5_family_excludes_collapse` / `m5_gating_preserves_escape_direction` | ✅ 已证（无 sorry / 无新增公理，lake build 通过） |
| §2.2.14 命题 M6（二阶记忆与高阶通道职责分离）：$\bar M$ 只提供二阶谱摘要，二阶满秩（$C=I$ 各向同性）不蕴含分布非退化——witness $d=2,n=4$ 的 $(\pm\sqrt2,0),(0,\pm\sqrt2)$ 使 $\bar M$ 二阶损失 $=0$ 但边际 4 阶矩残差 $>0$（与 §2.2.13.4 同构，复用 `GeneralizedSpectralAntiCollapse.witnessIsoNonGaussian`），故高阶塌缩由 `score_anchor` / 核谱势负责，$\bar M$ 不是完备反塌缩 | `AntiCollapse/SecondOrder/CumulativeMemory.lean` : `m6_isotropic_mbar_loss_zero` / `m6_second_order_full_rank_not_sufficient` | ✅ 已证（无 sorry / 无新增公理，lake build 通过） |
| §2.2.14 命题 DS（**标量**双时间常数响应与噪声权衡）：同一标量观测的普通 EMA 下，阶跃响应闭式、同初值快慢差、$b<a$ 时差值为负、最终常值时差值趋 0，以及检测速度/噪声增益对 $\alpha$ 的相反偏好和可分离 $\alpha$ 均已证。**不直接覆盖矩阵 Chan-EMA 后计算的 $\Delta_m=\operatorname{mean}\sigma_f-\operatorname{mean}\sigma_s$**；不能据此声称一般塌缩符号、无漂移精确趋零或 $|\Delta_m|$ 的平稳充分性 | `AntiCollapse/SecondOrder/DualTimeScale.lean` : `step_ema_closed_form` / `dual_scale_step_diff` / `dual_scale_collapse_diff_neg` / `dual_scale_no_drift_tendsto_zero` / `detection_decreasing_in_alpha` / `noise_gain_strictly_increasing` / `exists_separated_alphas` | ✅ 标量定理已证；当前矩阵诊断的对应命题未证 |
| §2.2.14.8 方向 A（边际高阶在线累积量，补 M6 缺口）：Pébay 在线递推把 Welford 等价推广到边际三阶 / 四阶中心矩并支持批组合（Chan），$\bar M$ 可携带边际偏度 / 峰度；M6 witness 上二阶损失 $=0$ 但边际四阶残差 $>0$ ⇒ 叠加高阶项后联合损失 $>0$，且非负项族保 M3/M5 的零集与严格正契约 | `AntiCollapse/SecondOrder/CumulativeMemory.lean` : `a1_m3_eq` / `a1_m4_eq` / `a2_m3_batch_welford` / `a2_m4_batch_welford` / `a3_higher_loss_closes_m6_gap` / `a3_joint_loss_pos_on_witness` / `a4_family_zero_iff` / `a4_family_pos_if_one_pos` | ✅ 已证（无 sorry / 无新增公理，lake build 通过） |
| §2.2.14.8 方向 C（多尺度时间常数记忆，$\bar M$ 增强）：C1 仅在**同一标量观测**、各尺度初值满足包络时实例化 M3；C2/C3 证明正权重尺度损失的零集与跨尺度不掩盖。**C1 不覆盖矩阵总矩 EMA**；C3 的“fast 塌缩不被 slow 掩盖”指 fast 正损失项仍在联合和中，不是总协方差诊断定理 | `AntiCollapse/SecondOrder/CumulativeMemory.lean` : `c1_multi_scale_no_stale_masking` / `c2_multiscale_loss_zero_iff` / `c2_multiscale_excludes_collapse` / `c3_cross_scale_no_masking` | ✅ 标量 C1 与 M5 实例已证；矩阵总矩推广未证 |
| §2.2.14.8 方向 D（条件化 / 混合记忆，$K$ 模式软路由）：softmax 软路由保 $Z$ 连续（凸组合 / softmax / 路由输出均连续，无量化瓶颈）；M5 推广到稀疏非负权重（被分配的塌缩模式仍检出，零权重模式不贡献）；$\sum w_k=1$ ⇒ 无全零退化分配 | `AntiCollapse/SecondOrder/CumulativeMemory.lean` : `d1_convex_combo_continuous` / `d1_softmax_weights_continuous` / `d1_soft_routing_preserves_z_continuity` / `d2_mixture_zero_iff` / `d2_mixture_detects_collapse` / `d2_mixture_excludes_assigned_collapse` / `d3_no_all_zero_assignment` | ✅ 已证（无 sorry / 无新增公理，lake build 通过） |
| §2.2.14.9 Direction-D（样本张成 / 矩阵算子；非真实梯度保证）：D2–D4 只刻画当前 Gram 及其乘积落入中心化样本张成空间，$n_B<d$ 时 D6 给出非零正交补；D7 仅为 $\langle u,Cu\rangle\neq1\Rightarrow(C-I)u\neq0$。**2026-12-04 明确撤回“历史 $C$ 恢复当前 $X$/θ 梯度”的解释**：gauss 当前行梯度正比于 $(x_i-\mu)^\top(C/n-I)$，存在历史失配但 $x_i=\mu$、直接梯度为 0 的反例；一般秩上界为 $\operatorname{rank}X_c+1$，参数 Jacobian 还可能进一步降秩 | `AntiCollapse/SecondOrder/DirectionGuidance.lean` : `directionD_centered_in_span` / `directionD_gram_col_in_span` / `directionD_mulVec_gram_in_span` / `directionD_gradient_direction_in_span` / `directionD_small_batch_has_blind_directions` / `directionD_offtarget_direction_has_gradient` | ✅ 代数命题已证；真实梯度非零/满秩未证，且“D7⇒当前梯度非零”为假 |
| §2.2.14.10 Forget-F（容量 / 遗忘 / 洪水界）：$0<\alpha<1$ 时 EMA 权重级数 $\sum_{k\ge0}(1-\alpha)^k=1/\alpha$ 可和 ⇒ 有效样本窗有界（不被淹没）；精确 Welford 新样本权重 $1/n\to0$ ⇒ 塑性丧失，故 EMA 遗忘是增量塑性的必要条件 | `AntiCollapse/SecondOrder/DirectionGuidance.lean` : `forgetF_ema_window_has_sum` / `forgetF_welford_new_sample_weight_tendsto_zero` | ✅ 已证（无 sorry / 无新增公理，整项目 lake build 通过） |
| §2.2.14.11 Adapt-M5（模态自适应门控保契约）：sigmoid 门控 $\lambda_m(t)\in[\lambda^{\min},\lambda^{\max}]$、下界正、连续 ⇒ M5 逐点成立（联合零集不变 / 单侧塌缩检出 / 逃逸方向不反转），且不引入量化瓶颈、保 $Z$ 连续 | `AntiCollapse/SecondOrder/DirectionGuidance.lean` : `continuous_sigmoid` / `sigmoid_nonneg` / `sigmoid_le_one` / `adaptGate_bounds` / `adaptGate_pos` / `adaptGate_continuous` / `adaptM5_family_zero_iff` / `adaptM5_family_excludes_collapse` / `adaptM5_gating_preserves_escape_direction` | ✅ 已证（无 sorry / 无新增公理，整项目 lake build 通过） |
| §2.2.14.17–.18 多空间统一与位置条件 M̄（**DEV 候选，未实施**）：U1 gauss Frobenius = 对角 gauss + 总体口径非对角 cov（逐点恒等式）；U2 var/escape 不与 gauss 等价；U3 有历史时当前常数块仍可经均值组间项获得聚合路径梯度；P1 全局 token Gram = 位置内 Gram + 位置均值项；P2 `B=1` 时位置内 Gram 恒零；P3 固定位置模板可使全局总体方差为 1 而位置内为 0；V1–V4 变 $n_l$ 逐位置 Chan、零计数退化、token 加权与位置等权合并精确；V5 逐位置 $n_l$ + 总 $W$ 不足以恢复位置等权；V6 DDP 多 rank 全局组间项；Q1 $q$ 等于有效位置的保序枚举下标，Q2/Q3 左右 pad 计数与 canonical 内容一致，Q4 packing 需保留 sequence id | `AntiCollapse/SecondOrder/MbarSpaceUnification.lean` : `gaussFrobenius_eq_diagGauss_add_offDiagCov` / `var_not_equivalent_to_gauss` / `mbar_constant_current_block_mean_path_has_nonzero_deriv` / `globalTokenGram_eq_within_add_between` / `withinPositionGram_batch_one_zero` / `fixedPositionWitness_global_variance_one` / `fixedPositionWitness_within_zero` / `vb_jointAtMean_eq_chan` / `vnl_total_joint_eq_mergedW` / `vnl_tokenWeighted_merge_exact` / `vnl_equalWeighted_merge_exact` / `vnl_aggregates_insufficient_for_equalWeight` / `rv_joint_eq_within_add_between` / `contentQ_contentIndex` / `rightPadded_contentCount` / `leftPadded_contentCount` / `rightPadded_contentIndex` / `leftPadded_contentIndex` / `left_right_padded_contentAt_eq` / `contentCount_eq_zero_iff` / `packing_q_needs_sequence_id` | ✅ 有限样本代数核心与 q/canonical 收集已证；真实 pad/DDP 代码、数值实现、训练梯度等价与收益未证。编码器表示的条件性 pad 不变另见 §2.2.14.22，见 [DEV](dev.md#sec-2.2.14.18) |
| §2.2.14.19–.20 序列/配对结构与更新响应指南针（**DEV 候选，未实施**）：S1 序列组全协方差分解；S2 完整序列不跨块时 \(W_{\mathrm{seq}}\) 直接相加；C2 跨模态双线性 Chan 合并；旧全局矩不可反推新分量；K2/K3 区分同探针更新前后差分与局部一阶响应 | 暂无独立 Lean 封装；双组标量/双线性核可引用 `m1_bilinear_law_total` / `m1_matrix_gram` | ⚠️ 解析候选；任意序列组、矩形矩阵、DDP/valid 协议及训练收益未证，见 [DEV §2.2.14.19](dev.md#sec-2.2.14.19)、[§2.2.14.20](dev.md#sec-2.2.14.20) |
| §2.2.14.25 分组离差合并与当前块方向导数（**核心代数已证；window/EMA 只读诊断已实现，训练目标未启用**）：`C=W+B` 双线性分解、完整序列不跨块时的 `W/B/C` 合并、自由度加权恒等式、`W/B` 一阶方向导数与组合损失链式法则、组内—组均值方向交叉和为零、常数点零导数、单序列 Gram 秩界，以及 `C/N=1` 而 `W=0`/`B=0` 的有限 witness | `AntiCollapse/SecondOrder/GroupedDispersion.lean` : `totalAt_global_eq_within_add_between` / `between_union` / `totalAt_union` / `normalized_total_eq_weighted` / `within_hasDerivAt` / `between_hasDerivAt` / `dispersionLoss_hasDerivAt` / `within_between_direction_cross_sum_zero` / `constant_within_deriv_zero` / `constant_between_deriv_zero` / `groupGram_rank_le_pred` / `constantWithinWitness_total_over_N_one` / `zeroBetweenWitness_between_zero` | ✅ 核心有限样本代数已证（`lake build LeanMath`，无 sorry/新增公理）；跨序列总矩阵秩求和、between 的 `G−1` 秩界、概率期望、真实参数梯度、响应控制与训练收益未证，见 [DEV §2.2.14.25](dev.md#sec-2.2.14.25) |
| §2.2.14.22 Encoder pad 不变与变长 reader（**文本编码路径已实施；跨模态结构已出现，完整下游仍为 DEV**）：N1 证明旧绝对物理位置路径在左右 pad 下可产生不同内容表示；E1/E1S/E2/E3/E4/E5、A1–A6 证明 canonical/内容位置、`ContentSafeOp`、SSM skip、masked attention、变长 cross-attention 内容安全、空 source 零输出与 pooled 的条件性不变。当前文本编码器已按这些前提实现 q/key mask/SSM skip；`CrossModalReader` 已使用 source valid，但训练接线和全下游验证未完成 | `Encoder/EncoderPaddingInvariance.lean` : `absolute_position_not_padding_invariant` / `fold_contentSafe` / `scanSkipPad_filter_invalid` / `maskedMean_content_invariant` / `left_right_canonicalEmbed_eq` / `left_right_encoder_z_eq` / `left_right_pooled_eq` / `maskedAttention_weights_masked_keys` / `maskedAttention_weights_sum_one` / `emptyValid_normalizer_zero` / `maskedCrossAttention_content_safe` / `maskedCrossAttention_empty_source_zero` / `maskedMean_all_invalid_zero` | ✅ 抽象代数与列表扫描已证；CPU 文本编码路径已有左右 pad/全 pad 回归，CUDA kernel、DDP、训练损失与完整下游未验证，见 [DEV](dev.md#sec-2.2.14.22) |
| 独立长度的共享 JEPA / 有效元素损失：`sharedJepaLossMulti` 显式允许两个模态有不同位置类型；任意计数的窗口 token 加权；无效位置同余；空集合为零；`maskedElementMean` 使用 \(N_{\mathrm{valid}}d\) 分母 | `Encoder/MaskedJepaLoss.lean` : `sharedJepaLossMulti_weighted_sum` / `globalTokenMean_eq_count_weighted_average` / `maskedElementMean_congr_on_valid` / `maskedElementMean_empty_zero` | ✅ 有限求和代数已证（2026-12-05，`lake env lean`）；不证明真实 DDP、kernel、梯度非零或训练收益 |
| §2.2.14.23 t/σ 条件解耦（**最小实现已落地**）：C1 witness 证明 OT 条件 score 与高斯平滑 DSM score 一般不同；共享主干/双头不等于共用条件 MLP。`time_embed` 只服务速度，`sigma_embed` 只服务 score；旧 ckpt 从 time 复制 sigma，迁移时重置优化器动量 | `AntiCollapse/SecondOrder/EBReg.lean` : `ot_condScore_ne_gaussSmoothScore_witness` | ✅ 有限反例已证；解耦收益与长程训练未验证，见 [DEV](dev.md#sec-2.2.14.23) |
| §3.4.2 loss U 型回升 = 课程门控（代数分解）：分量降 + 门控升 ⟹ 加权贡献可升；必要性（分量全降 + 总损升 ⟹ 必有门控升，排除分量发散）；两项实测量级见证 | `Reasoning/CurriculumGating.lean` : `single_term_gate_rise_beats_term_fall` / `gate_must_rise_when_contribution_rises_under_falling_term` / `two_term_falling_terms_rising_gates_yield_rising_sum` | ✅ 已证 |
| 式 (2)/(4)/(26) 位计数常量机器校验（24·32=768、77^24、24log₂77≈150.40、768log₂100≈5102、高斯差分熵每维≈2.047 等） | `InfoTheory/Numeric.lean` : `example`（`norm_num` 精确校验整数部分）+ `#eval`（`Float` 近似显示对数部分） | ✅ 已证（整数位计数用 `norm_num` 精确校验；对数为 `Float` 近似显示，见 Lean 对照表的 Numeric 行） |
| 命题 12（跨模态显著性的条件 DPI，附录 §8） | `InfoTheory/DataProcessing.lean` : `data_processing_inequality`（边际 DPI）；`InfoTheory/ConditionalDPI.lean` : `conditional_data_processing_with_context`（直接假设 $I(X;C\mid Y,Z)=0$，即 $X\!\perp\!\!\!\perp C\mid(Y,Z)$，才得 $I(X;Y\mid Z,C)\le I(X;Y\mid Z)$） | ⚠️ 有限字母表条件 DPI 已证；**式 (51) 的 $X_m\perp X_{m'}\mid W$ 不自动蕴含所需的 $(Y,Z)$ 条件独立**，桥接未证。$I_\cap>0\Rightarrow$ 严格不等式及 $L_{\mathrm{kept}}$ 严格更短也未证。XOR 仅为 README/注释中的 prose 反例，未形式化 witness；连续 MI 未证 |

**成熟要点（直接引用，不重证）**：

- 命题 1 / 2 / 10 的连续版本依赖微分熵与率失真测度论（mathlib 暂缺），其**离散存在性核心**是：确定性映射 $g$ 的码本严格小于有限源集 ⟹ 必存在碰撞 ⟹ 解码 / 重编码无法同时还原两个碰撞点 ⟹ **存在某个源点**创新非零（`card β < card α`，**单向**鸽笼，反向为假）。这不等于当前样本或几乎处处创新非零。
- §3.7 的「结论 = 变换链不动点」、§3.7.3 的 PSCO 仿射幺半群（结合律 + 表示同态 + 线性递推闭式）、§3.9 的「重建 = 恒等 / 生成 = 非恒等」二分均已形式化，是算子谱系 §3.9 与并行扫描正确性的根基。
- §3.7.3 的谱夹层（逐维 $\delta>0$ 下界）**严于** §3.7.1 的收缩条件 $\rho<1$（额外排除负特征值振荡收敛），二者不可等价混用。

---

<a id="math-L432"></a>
<a id="sec-2.2.1"></a>
#### 2.2.1 双编码器与上下文构造

设数据分布为 $x \sim p_{\text{data}}$。JEPA 维护**在线/目标**两个角色的编码器，图像与文本各有一对（§0 的 `image_online/text_online`、`image_target/text_target`）：

- 在线编码器 $E_\theta$（可训练），
- 目标编码器 $E_\xi$（参数冻结，仅靠 EMA 追随 $\theta$），

初始化时 $\xi \leftarrow \theta$，并对目标前端与共享目标核心关闭梯度；`update_target` 在 `share_trunk=True` 时分别更新一次共享核心和各模态薄前端，避免同一共享参数被重复 EMA。

**有效位置损失与共享预测器（2026-12-05 推广到独立长度）。** 令 $v^m_{b\ell}$ 为非 pad 有效位，$y^m_{b\ell}$ 为是否计入 JEPA 损失的目标位；二者必须与输入 mask 位区分。当前约定图像取 $y=1$，文本取 $y=v$，即从 masked context 预测全部有效目标位置，并非只计算被输入 mask 的位置。定义 $a^m_{b\ell}=v^m_{b\ell}y^m_{b\ell}$、$N_m=\sum a^m$、$S_m=\sum a^m\ell^m_{b\ell}$，则 $\bar\ell_m=S_m/N_m$（$N_m>0$），$N_m=0$ 时显式为零。图文的位置指标集 $\iota_I,\iota_T$ 可以不同，$|\iota_I|\ne|\iota_T|$ 不影响上述定义。共享预测器 $P_\theta$ 是同一函数/参数分别作用于两组 token，总损失为 $\mathcal L_{\mathrm{JEPA}}=\sum_m\alpha_m\bar\ell_m$；这不证明共享参数一定优于独立参数。**当前训练损失已对图文调用同一个 `model.predictor`；本次 tiny/CPU 单样本前反向实测通过，但不据此宣称共享正迁移或完整训练验收。**

[`MaskedJepaLoss.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Encoder/MaskedJepaLoss.lean) 已构建验证：无效位置损失不改变 $S_m$ 和均值、空集合为零、正计数分母为正；`sharedJepaLossMulti` 显式使用不同的 `ιI`、`ιT` 类型，不要求等长。任意逐块计数下 $\ell_{\mathrm{window}}=(\sum_kN_k\bar\ell_k)/\sum_kN_k$；等有效数时 microbatch/rank 等权平均才等于全窗口 token 均值，$N=1,100$ 的反例说明不等有效数时二者不同。`maskedElementMean` 另覆盖 Flow/逐元素损失的 $N_{\mathrm{valid}}d$ 分母与空集合零。证明仅限有限求和代数，不覆盖余弦零向量语义、梯度非零、DDP 通信实现或训练收益。梯度累积默认仍是各 microbatch 等权；DDP rank-local 均值默认是各 rank 等权，不等于全局有效 token 均值。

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

<a id="math-L476"></a>
<a id="sec-2.2.2"></a>
#### 2.2.2 预测目标与余弦损失

记上下文表示与目标表示：

$$c = E_\theta(x_c), \qquad z_y = E_\xi(x_y).$$

$z_y$ 在 `torch.no_grad()` 下计算（[losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `forward_losses`），梯度只回传到 $E_\theta$ 与 $P_\phi$。预测器从上下文预测目标潜变量：

$$\hat z = P_\phi(c),$$

对应 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `forward_losses`。损失采用余弦相似度（而非原 I-JEPA 的 $\ell_2$）：

$$\mathcal{L}_{\text{JEPA}} = \mathbb{E}_{x}\left[\, 1 - \cos\!\bigl(\hat z,\; z_y\bigr)\,\right],$$

即 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `cosine_loss`。最小化该式等价于把预测方向对齐到目标表示方向。

<a id="math-L492"></a>
<a id="sec-2.2.3"></a>
#### 2.2.3 EMA 目标更新

每次优化步之后执行（[representation.py](file:///home/simon-ma/JEPA/model/representation.py) 的 `update_target`、[representation.py](file:///home/simon-ma/JEPA/model/representation.py) 的 `update_target`）：

$$\xi \leftarrow \mu\,\xi + (1-\mu)\,\theta, \qquad \mu = 0.99.$$

**为什么 EMA + stop-gradient 是必需的**：若没有 stop-gradient，平凡解 $E_\theta(x) \equiv \text{const}$、$P_\phi(c) \equiv \text{const}$ 可使余弦损失直接为 0，出现**表征塌缩**。stop-gradient 切断了这条捷径：目标 $z_y$ 只能缓慢地经 EMA 移动，在线网络必须去预测一个"缓慢漂移但非平凡"的目标。

<a id="math-L500"></a>
<a id="sec-2.2.4"></a>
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

**W4 后的总损失口径（2026-12-05）。** 以上历史 (a)–(d) 保留迁移前的推导，不能直接当作当前损失清单。当前 [forward_losses](file:///home/simon-ma/JEPA/training/losses.py) 的主项为

$$\mathcal L_1=\mathcal L_{\mathrm{JEPA}}+\mathcal L_{\mathrm{recon}}
+w_{\mathrm{cross}}\mathcal L_{\mathrm{reader}}
+\mathcal L_{\mathrm{token\text{-}spectral}}
+w_{\mathrm{esc}}\mathcal L_{\mathrm{esc}}
+w_{\mathrm{higher}}\mathcal L_{\mathrm{token\text{-}higher}}
+w_{\mathrm{gram}}\mathcal L_{\mathrm{gram}}
+\mathcal L_{\Psi}+\mathcal L_{\mathrm{score}}
+\mathbf1_{\mathrm{flow\ gate}}\mathcal L_{\mathrm{flow/cond}}
+\text{可选实验项},$$

各项再按 PAC、课程、模态和 DDP 规则缩放。旧 `align`/`align-spectral`/`align-higher`/`uniformity`/`readout-unif`/`pair-readout`/`cls-readout`/pooled 项不再进入总损失，兼容日志键可为零；`cross_pred` 也保持零，因为旧等长交叉掩码预测器已移除。`spectral_weight` 与 `token_spectral_weight` 为正时合并计算一次 token 谱势；escape 和高阶矩同样观察有效 token Z，不再观察 align 投影。

图像自重建与跨模态图像输出仍使用像素 MSE；文本自重建保留全部非 pad 目标，图像→文本条件 CE 只监督原 token 实际被替换且有效的位置。dense Gram 按每个样本的有效位置分别计算 student/冻结锚矩阵，不要求图文等长。Flow 在主预训默认门控为零，独立阶段另行训练；score/DSM 尚无 valid mask。具体权重以 [config.py](file:///home/simon-ma/JEPA/model/config.py) 与实际组装为准。历史 gauss/cov、CLS 与池化推导分别见 §2.2.8、§2.2.10 和 [DEV §2.2.8.1](dev.md#sec-2.2.8.1.1)；\(\rho\) 压缩相关历史已归档。量化只发生在 token 读出端，$Z$ 保持连续。

<a id="math-L587"></a>
<a id="sec-2.2.7"></a>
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

当前 tiny/small/base 三者绑定（`hidden_dim=0`，故前端宽度与 \(d\) 相同，[config.py](file:///home/simon-ma/JEPA/model/config.py) 的 `PRESETS`），这是小规模的简化；**大规模下应解耦**——前端主干宽、潜空间窄。当前编码器层数还拆成 `frontend_depth` 与 `core_depth`，`depth` 另控制解码器；不能再用一个 `depth` 同时推断编码器、共享核心和解码器层数。

**比例约定：$d = d_{\text{hidden}} / r$，取 $r=4$（即 $d : d_{\text{hidden}} = 1:4$）**，可调范围 $r\in[4,16]$。冲生成（§4 解码/生成、不做 §5 自反馈）时潜空间 $d$ 需承载生成的中间表示，故从居中默认 $r=8$ 收紧到下限 $r=4$（$d$ 翻倍）；纯表征阶段可回到 $r=8$。模型放大后按此比例等比例缩放。依据：

1. **压缩定位**（§2.6）：潜空间是「已压缩精华」，$d$ 应明显小于主干；$r$ 太小（如 1:2）则潜空间冗余、压缩语义弱、信息率偏高；
2. **信息率充分**（§4.4）：$r$ 太大（如 1:32）则潜空间过窄、语义丢失、$\widehat{\mathrm{Var}}(Z\mid T)$ 抬升；
3. **业界 VAE 潜空间压缩比**（latent:hidden）集中在 $1:4$–$1:16$，$1:8$ 是居中、可等比例放大的安全默认；
4. **拉回度量秩约束**（§4.2(a)+§2.2.6）：$\mathrm{rank}(\mathbf G)\le\min(|V|,d)$，在现成多模态词表 $|V|\approx 15\text{万}$ 下 $d\ll |V|$，$\mathbf G$ 满秩、方案 (a)/(c) 不再受词表约束。

主干 $d_{\text{hidden}}$ 按业界成熟经验（GPT-3/LLaMA 同构）随参数量增长，潜空间 $d$ 按 $r=4$（冲生成，见 (b) 比例约定）等比例缩放：

| 规模 | 前端 $d_{\text{hidden}}$ | $d$ | 文本长度上限 | 层数口径 |
|---|---|---|---|---|
| tiny（CPU 冒烟） | 64（`hidden_dim=0`） | 64 | 16 | `frontend_depth=1`、`core_depth=1`、解码器 `depth=2` |
| small | 128（`hidden_dim=0`） | 128 | 16 | `frontend_depth=2`、`core_depth=2`、解码器 `depth=4` |
| base | 256（`hidden_dim=0`） | 256 | 64 | `frontend_depth=4`、`core_depth=2`、解码器 `depth=6` |
| 0.3b | 1024 | 256 | 1024 | `frontend_depth=8`、`core_depth=6`、解码器 `depth=24` |
| 1b | 2048 | 512 | 1024 | `frontend_depth=8`、`core_depth=6`、解码器 `depth=24` |
| 3b | 3072 | 768 | 4096 | `frontend_depth=10`、`core_depth=8`、解码器 `depth=32` |
| 7b | 4096 | 1024 | 4096 | `frontend_depth=14`、`core_depth=8`、解码器 `depth=32` |

上表只用于说明当前配置结构，不是重新核算的总参数量承诺。各前端 attention/SSM 层数由 `attn_layers` 控制，共享 core 由 `core_attn_layers` 控制；旧“18 attention + 其余 SSM”的规模结论属于重构前 preset，不能继续当作当前事实。精确值始终以 [config.py](file:///home/simon-ma/JEPA/model/config.py) 的 `PRESETS` 和实际 CLI 覆盖为准。

**词表（tokenizer）选型——用现成 mask 预测模型词表，不自建 BPE。** 自建 BPE 脱离主流研究生态，直接复用带 mask id 的现成 tokenizer：

- **首选 LLaDA tokenizer**（`GSAI-ML/LLaDA-8B-Instruct` 或 `GSAI-ML/LLaDA-8B-Base`）：LLaDA 本身即 masked diffusion 模型，词表含原生 `<|mdm_mask|>=126336`（词表约 12.6 万、基于 Qwen2 扩展）；但实测 `GSAI-ML/LLaDA-8B-Instruct` 的 HF tokenizer 未设置 `mask_token`，当前包装器为兼容历史 checkpoint 新增 `<|md|>`，实际 `mask_id=126349`，不是 126336；多模态方向已有 LLaDA-V（CVPR 2026）/ MMaDA 证明该 tokenizer 的 mask 机制可扩展到视觉；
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
        if self.tok.mask_token is None:
            self.tok.add_special_tokens({"mask_token": "<|md|>"})
        self.pad_id = self.tok.pad_token_id
        self.mask_id = self.tok.mask_token_id     # 当前实测 126349；原生 mdm_mask=126336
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

**LLaDA wte 低秩初始化（2026-12-06，默认关闭的实验）。** “复用 LLaDA tokenizer”不等于“使用 LLaDA 预训练权重”。当前文本 embedding 与 8 层 hybrid 前端均随机初始化；为在不增加参数量、不加载 8B transformer 的前提下检验词向量迁移，新增 `text_embedding_init="llada_pca"` 与一次性初始化产物。设原始 wte 为 \(E\in\mathbb R^{V\times4096}\)，其 top-\(F\) 精确 SVD（数值上由 \(E^\top E\) 的特征分解得到）为

\[
E\approx U_FS_FR_F^\top,\qquad
A=U_FS_F^{1/2}\in\mathbb R^{V\times F},\quad
B=S_F^{1/2}R_F^\top\Omega_H\in\mathbb R^{F\times H},
\]

其中 \(F=\) `embed_factor`，\(\Omega_H\in\mathbb R^{4096\times H}\) 是固定 seed 的正交列矩阵（默认 `random_orthogonal`），`embedding.weight=A`、`embed_proj.weight=B`。因此现有前向 \(x\mapsto \operatorname{Embed}(x)B^\top\) 的初始化乘积是 \(U_FS_FR_F^\top\Omega_H\)，即先秩 \(F\) 截断、再投影到 \(H\) 维前端坐标，而不是完整 \(E\)，也不是训练后的前端输出。另提供 `prefix` 模式 \(R_F^\top\Pi_H\) 仅用于对照；它只保留前 H 个原始坐标，不应默认采用。

已测 LLaDA-8B-Instruct wte：top-128 解释 **35.41%** 的 \(\|E\|_F^2\)，top-1024 解释 87.97%。所以 0.3B 的 F=128 只能称部分词向量迁移；主方向能量占比不是语义保留率，也不证明 token 最近邻、downstream 理解或跨模态对齐保持。有限代数见 `EmbeddingLowRankInit.lean`：精确 SVD 列关系 \(ER=US\) 下均衡因子乘积等于 \((ER)R^\top\)，复合等于 \(ERR^\top\)，且 \(R^\top R=I\) 时 \(RR^\top R=R\)。Lean **不**证明 SVD 算法/截断最优性、数值误差、随机正交矩阵的具体实现、\(\Omega_H\) 投影后的距离/语义保持或训练收益；\(R_F^\top\Omega_H\) 是 H×F 矩阵，不能把未投影的 \(R_F\) 正交恒等式直接当成它的恒等保证。固定 \(\Omega_H\) 只消除初始化 seed 的额外随机性，不表示对任意 token 配对距离无偏或严格保距。

初始化只在无 `--resume`、无 `--init-from` 的全新训练执行，并同步到 target/anchor；resume 时配置强制回 `random` 且不读取外部 PCA 文件，已有 checkpoint 权重不会被覆盖。初始化产物不写入模型 checkpoint，恢复只依赖已保存的 A/B。三档共用同一实现：F=0 的非分解路径当前明确拒绝 `llada_pca`，tiny/small 可用小型合成 SVD 做 CPU 公式测试；0.3B/1B 只改变初始权重，不改变形状、FLOPs、显存或优化器状态数量。2026-12-06 已完成 0.3B/B=1/g=4/100 步、F=128 的单 seed 实验：recon_txt@100 从随机基线 6.290 降至 5.256、JEPA=0.0129，但图像 std@100 从 0.174 降至 0.041、window dead(<0.02)=12.89%；32 候选 context 平均排名 16.75/17.72（seed123/456），pooled top-1=1/32，source ΔCE 仍近零。故保持默认 random；这只否定当前低秩 wte + 随机文本 hybrid 的短程配方，不否定完整预训练文本塔或其他 rank/投影。详见 [实验报告](../experiments/2026-12-06_llada-wte-init/README.md)。

<a id="math-L667"></a>
<a id="sec-2.2.8"></a>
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

<a id="math-L703"></a>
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
>     - **为何不实行（工程取舍，非 Lean 否定）**：D 会改变 img/txt 损失的对称性，从而改变跨模态对齐梯度的相对大小，需长程实验确认不破坏对齐；而方案 B（项目 12）用优化器调度达到同一目标——加速 image query 学习——且**不改变损失函数**。但“B 严格支配 D、无对齐平衡风险”是当时过强的判断：参数组 lr 变化同样会改变多目标相对更新与训练轨迹，并无未经验证的支配关系；实际收益与风险需由 A/B 检验。故当时选择 B，只能视为工程取舍，不是数学支配定理。
> 12. **读出头 attn_pool.query 独立高 lr（方案 B）——已实施**（对应 [config.py](file:///home/simon-ma/JEPA/model/config.py) `pac_readout_lr_scale` + [train.py](file:///home/simon-ma/JEPA/training/train.py) `build_param_groups` 新增 `readout` 组 + CLI `--pac-readout-lr-scale`）：把所有可训练的 `*.attn_pool.query` 参数（image/text online + psi_layer，共 3 个；target/anchor 的冻结 query 不剥离）从原 PAC 组剥离，单独建 `readout` 组，lr = `lr * pac_readout_lr_scale`。
>     - **针对实测根因**：image query 不动不是冻结/梯度 detach（梯度流探针确认三侧均收到梯度），而是 anchor 组低 lr + warmup 内逃逸项弱。B 直接提高 query 的有效 lr，让它在 warmup 内就开始学非平凡 token 加权（命题 A 的核心）。
>     - **数学安全性（无需新 Lean，沿用既有结论）**：
>       1. **损失函数本身不变**：B 只调优化器步长，不改变任何损失项或其零点；因此已 Lean 验证的单损失代数命题仍适用于原函数。但“不改变损失景观”不等于“不改变优化轨迹、跨模态相对更新或最终稳定性”，不得由零点不变推出训练无风险；
>       2. **正 lr 缩放的局部边界（2026-12-06 收窄）**：对单个损失 $L$，$c>0$ 时 $\partial(cL)/\partial\theta=c\,\partial L/\partial\theta$，其驻点集不变；但**多目标中只缩放某一参数组或某一模态的 lr，并不等价于把总损失乘同一个 $c$**，会改变各任务/正则的相对更新、Adam 状态与课程动力学，因此不能据此声称“不改变总驻点集”“不破坏对齐”或“不会制造新的塌缩轨迹”。它也不保证实际更新方向与当前负梯度一致；这些需由真实优化器与 A/B 验证；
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

<a id="math-L815"></a>
<a id="sec-2.2.8.3"></a>
##### 2.2.8.3 反塌缩逃逸损失：onset-gated hinge（G'(0)≠0 + 健康点零贡献）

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

**P_esc.1 — 塌缩点对标准差坐标的单侧导数非零（G'(0)≠0）。** 对任意 $\sigma_j<\tau$，$\partial\mathcal{L}_{\mathrm{esc}}/\partial\sigma_j=-w_{\mathrm{esc}}\,\lambda(t)/d$；在 $\sigma_j=0$ 的右侧导数仍为 $-w_{\mathrm{esc}}\,\lambda(t)/d$。当 $w_{\mathrm{esc}}>0\land\lambda(t)>0$ 时该导数 $<0\ne 0$，与 gauss 在 $\sigma=0$ 的导数 $0$ 形成对照。**这只是对 $\sigma_j$ 的导数，不是 $dL/dX$ 或编码器参数梯度非零的证明**：$\sigma_j$ 经 $C_{jj}$、当前均值与当前 $X$ 的链式映射仍可能使样本梯度为零，$\sigma=0$ 处 sqrt 的反向数值防护也需单独核对。因此只能说 escape 在统计量坐标中避开了 gauss 的零导数陷阱，不能宣称它在任何真实塌缩态都提供非零逃逸力。（$\tau=1$ 时对应 `varPenalty_deriv_at_collapse`；任意 $\tau>0$ 由 relu 平移得到。）

**P_esc.2 — 统计量达标时零贡献（绕开 1560× 陷阱的关键）。** 若 $\forall j,\ \sigma_j\ge\tau$，则 $\mathrm{relu}(\tau-\sigma_j)=0$ ⇒ $\mathcal{L}_{\mathrm{esc}}\equiv 0$ 且 $\partial\mathcal{L}_{\mathrm{esc}}/\partial\sigma_j=0$。因此在“当前用于计算的矩满足该条件”的点上，escape 对这些统计量的局部损失与导数为零，不直接扰动对齐目标。这里的“健康”只是**该估计窗口内逐维标准差达标**，不证明真实分布健康，也不保证 EMA/均值差变化后仍保持零贡献。权重过大是否在未达标区破坏对齐，仍需实验与总损失权衡，不能由局部零导数推出全局训练安全。（旧 `align_var` 即 τ=1.0、λ≡1 的特例，已统一为本项。）

**P_esc.3 — 门控关闭时严格旁路。** $\lambda(t)=0$ 或 $w_{\mathrm{esc}}=0$ ⇒ $\mathcal{L}_{\mathrm{esc}}\equiv 0$，与未启用逐字等价。早期设计中“$\lambda(t)$ 单调于塌缩 onset 信号 $\Delta_m$、无塌缩必取最小值”的说法**不再作为已证性质**：当前 Adapt-M5 是 $\mathrm{def}_m$ 与 $\Delta_m$ 的 sigmoid 组合，而 $\Delta_m$ 的矩阵 DS 符号前提未证；即使 $\mathrm{def}_m=0$，$-\gamma\Delta_m$ 仍可改变 $\lambda$。因此只能声称正权重门控保持 M5 零点契约，不能声称健康时必然不干扰训练或不会误触发。

**契约核对。**
- **Z 连续（§2.6）**：$\sigma_j$ 来自 M̄ 矩（连续）；relu、求和、数乘均连续 ⇒ $\mathcal{L}_{\mathrm{esc}}$ 连续，不引入量化或离散瓶颈。detach 只切断 M̄ EMA 历史的梯度回传（同 `adapt_gate` 的 M2），不切断前向信息流。
- **反塌缩（§2.2.4）**：取 $\tau\le 1$ 时，$\mathcal{L}_{\mathrm{esc}}$ 的零损失集 $\{\forall j,\sigma_j\ge\tau\}\supseteq\{\forall j,\sigma_j\ge 1\}$，蕴含 `align_var`/gauss 的健康目标，不削弱既有反塌缩契约；与 `Uniformity.combined_excludes_collapse`（正系数组合仍排除塌缩）一致。
- **B=1 边界**：$\sigma_j$ 由样本方差估计，$n\ge 2$ 才良定义；$B=1$ 时方差恒 $0$，$\mathcal{L}_{\mathrm{esc}}$ 对单样本无逃逸梯度（与 `align_var` 同一边界，`LowVarianceEquilibrium` 已刻画）。实现上 $n<2$ 时贡献 $0$（安全旁路）；$B\ge 2$ 或 AC buffer 合并后生效。
- **三档同构 / GPU 友善**：逐维 $O(d)$ elementwise 运算（relu + mean），无新参数、无串行瓶颈、bf16 友好；tiny/small/1b 同构，$\tau$/$w_{\mathrm{esc}}$ 仅配置。

**与已知等价 / 更优构造的取舍（AGENTS.md 规则 4）。**
- vs **VICReg var**（relu(1−σ)）：G'(0) 同为 $-1$，全局权重受限（1560× 陷阱）。旧 `align_var` 即 relu(1−σ) 的 τ=1.0 特例，**已统一为本项**；$\mathcal{L}_{\mathrm{esc}}$ 通过 τ 阈值 + onset 门控获得「健康点惰性」与可配阈值，是旧固定 hinge 的严格推广。
- vs **对数排斥 $-\log\sigma$ / log-barrier**：$\sigma\to 0$ 梯度无界，但奇异、无自然零点（需偏移才在 $\sigma=\tau$ 归零）、数值更差。relu hinge 有界、零点自然、更稳定且 GPU 友善 ⇒ 选 relu。
- vs **uniformity / `readout_unif`**（已实现，G' 处处非零）：作用在归一化方向（尺度不变），不拉幅度 $\sigma$；$\mathcal{L}_{\mathrm{esc}}$ 锚定逐维幅度。互补，不冲突。

<a id="math-L850"></a>
<a id="sec-2.2.8.1"></a>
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

<a id="math-L1066"></a>
<a id="sec-2.2.8.2"></a>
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

<a id="math-L1105"></a>
<a id="sec-2.2.9"></a>
#### 2.2.9 文献对比：JEPA 家族防塌缩机制与可吸收改进（2026-11 调研）

> 本节对照 2022–2026 年 JEPA 家族与相关自监督方法的防塌缩机制，逐项标注本架构（§2.2.4 / §3.4 / §3.7.3）**已覆盖**与**缺口**，并给出可吸收的改进建议。每条建议都先对照本框架契约：是否保持 $Z$ 全程连续（§2.6，不引入语义量化瓶颈）、是否加强而非削弱反塌缩、对应哪条既有公式/命题。**结论先行**：本架构已吸收经典配方的绝大部分（EMA/stop-grad、I-JEPA 块掩码、VICReg 方差+协方差、高斯正则、DINO centering、DINOv3 Gram-anchoring、冻结锚点、跨模态掩码、PSCO 算子五道防线、PAC 课程），最大的前沿缺口是**只用到二阶统计（方差+协方差），未做全分布匹配**，以及**对"该保留什么信息"无显式约束（静态塌缩风险）**。

<a id="math-L1109"></a>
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

<a id="math-L1139"></a>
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

<a id="math-L1189"></a>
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

<a id="math-L1202"></a>
<a id="sec-2.2.10"></a>
#### 2.2.10 一般化：谱势反塌缩族（Spectral Potential Family）—— 把现行反塌缩机制统一为特例

**（Lean 形式化：`AntiCollapse/Spectral/SpectralAntiCollapse.lean`，全部无 sorry / 无新增公理；与 §1.0 对照表一致。）**

<a id="math-L1206"></a>
<a id="sec-2.2.10.1"></a>
##### 2.2.10.1 统一视角：塌缩 = 经验协方差谱退化

§2.2.8 把所有塌缩归结为「模型找到零损失但不携带输入信息的平凡解」。代数上，这种退化**总可由居中 batch 的经验协方差矩阵 $C = \tfrac1n X_c^\top X_c$ 的谱**检测：

| 状态 | 协方差 $C$ | 谱 $\lambda(C)$ |
|---|---|---|
| 常数塌缩 | $C = 0$ | $\forall i,\ \lambda_i = 0$ |
| 低秩塌缩 | $\operatorname{rank}(C) < d$ | $\exists i,\ \lambda_i = 0$ |
| 各向异性 / 维度冗余 | 谱分布不均 | 部分 $\lambda_i \to 0$，部分过大 |
| 健康（满秩 + 全空间利用） | $C = I$ | $\forall i,\ \lambda_i = 1$（各向同性） |

现行全部反塌缩机制都是 $C$（或其 Gram 对偶 $G = X_c X_c^\top$，二者非零特征值相同）的函数，惩罚偏离 $C = I$。它们的区别只在**标量化方式**：方差 / 高斯约束 $C$ 的**对角** $\sigma_j^2 = C_{jj}$；协方差约束 $C$ 的**非对角** $C_{ij}\ (i\neq j)$；Bures / log-det 约束 $C$ 的**谱** $\lambda(C)$；score_anchor / EBReg 目标分布 $\mathcal N(0,I)$ 的协方差恰为 $C = I$；均匀性 / IConE 多样性的 pairwise 距离是 Gram 矩阵 $G$ 的函数，与 $C$ 共享非零谱。

<a id="math-L1219"></a>
<a id="sec-2.2.10.2"></a>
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

<a id="math-L1239"></a>
<a id="sec-2.2.10.3"></a>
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

<a id="math-L1257"></a>
<a id="sec-2.2.10.4"></a>
##### 2.2.10.4 GPU 友善性

$L_\rho$ 只依赖一个 $d\times d$ 经验协方差矩阵的特征值谱：每 batch 一次 `torch.linalg.eigvalsh`（$O(d^3)$，$d=768$ 时 GPU ~ms，per batch 一次可忽略）或 Newton–Schulz 迭代（纯 matmul、无 SVD、可微，详见 §2.2.9 全协方差升级的落地口径），完全 batch 并行、无跨样本串行依赖。与 `CovarianceReg` 的落地口径一致。

**2026-12-04 工程等价化简（仅谱高斯）**：当 $\rho(s)=(s-1)^2$ 且 $C$ 对称、可相似对角化为 $P\operatorname{diag}(\lambda)P^{-1}$ 时，特征值平方和可由相似不变性与 $\operatorname{tr}(C^2)=\sum_{j,k}C_{jk}^2$ 改写，无需 eigvalsh：

$$
\sum_i(\lambda_i-1)^2
=\operatorname{tr}(C^2)-2\operatorname{tr}(C)+d
=\|C-I\|_F^2,
\qquad
L_{\mathrm{gauss}}=\frac1d\|C-I\|_F^2 .
$$

这里的 $C$ 是当前实现已经除以 $n$ 的总体协方差，**不是**未缩放 Gram；$1/d$ 均值因子也必须保留。该等式是同一损失函数的逐点代数重写，不删除损失项、不改变目标零集或 M2 梯度局部性，也不构成训练动力学等价或编码器非零梯度的新证明。Lean 依据：`SpectralAntiCollapse.mean_gaussSpectral_eq_frobenius`（含 `trace_sq_similarity` / `trace_sq_eq_sum_entries_sq` / `trace_sq_diagonal`，已编译，无新增 sorry）。Bures 与 logdet 不能使用该二次恒等式，仍走谱计算；浮点求和顺序与 autograd 路径不同，数值上允许微小舍入差异。

<a id="math-L1273"></a>
<a id="sec-2.2.10.5"></a>
##### 2.2.10.5 与 §2.2.9 改进方向的关系

> **历史状态说明**：本节下段记录 2026-12-03 的过渡状态（“并行新增、不删 gauss/cov”）。随后 §2.2.10.7 已实施删除 align/token 的 gauss/cov/var；当前代码以 §2.2.10.7 和 §2.2.4 前的当前公式为准。以下保留用于追溯，不代表最新损失组装。

- **改进 1（全分布匹配 / MMD）** 是谱势族的**下一步超越**：谱势只约束二阶矩谱（$C=I$），而 MMD / 特征函数 / 切片 Wasserstein 约束**整个分布**，能排除「协方差为 $I$ 但高阶矩退化」的静态塌缩（改进 2 的静态信息保留）。谱势族是二阶闭合的最一般形式，全分布匹配是其向高阶的推广。
- 谱势族**不修改核心数学结构**（$Z$ 连续性、反塌缩契约不变），是训练目标侧的 config 开关，符合 AGENTS.md 三档可伸缩规则。

> **实装状态（2026-12-03）**：谱势族已落地到 align 投影空间，作为 `escape`/`align_gauss`/`align_cov` 的**并行项**（本次起默认开启 `spectral_reg='gauss'`/`spectral_weight=0.3`：1b/300 步 A/B 对照验证健康度不降反升，故由"默认关闭的单因子对照项"转正为默认；不删除 gauss/cov——零集等价但优化动力学互补，见下）。实现：[cumulative_memory.py](file:///home/simon-ma/JEPA/model/cumulative_memory.py) `spectral_from_moments(n, C, kind)` 从 M̄ `observe` 返回的完整协方差 `C` 做 `eigvalsh`，支持 `gauss`（谱高斯 $(s{-}1)^2$）/ `bures`（$(\sqrt s{-}1)^2$）/ `logdet`（$-\log s$，SACReg 无界防低秩）三种 ρ；config 开关 `spectral_reg` / `spectral_weight`（默认 `gauss` / `0.3`；设 `none`/`0.0` 退回旧行为）；[losses.py](file:///home/simon-ma/JEPA/training/losses.py) 在 align 分支复用已 observe 的 `C_i`/`C_t`（M2 梯度局部性自动成立，不额外 observe），经 `adapt_avg` 跨模态组合后加入总损失与 `scalars`。关键性质已由 tiny 冒烟验证：cov=I 时三种 ρ 均 ≈0（零集契约）；C=0 / rank-1 时 >0（塌缩严格正，logdet 无界 ≈13.8）；谱高斯在 λ→0 处逃逸梯度 ‖∇x‖≈4.4 非零（绕开 `gauss_penalty` 的梯度消失）；量级与 gauss 可比（塌缩侧均 ≈1.0）；开启 `--spectral-reg gauss --spectral-weight 0.1` 跑 30 步无 NaN、总 loss 正常下降；设 `none`/`0.0` 时 `align_spectral=0.000`、行为逐字等价旧版（向后兼容）。已据此精简：与 escape 在 τ=1.0 逐字等价的冗余 `align_var` 已统一并入 `escape_loss`（§2.2.8.3）；`align_gauss`/`align_cov` 保留——谱势在 λ→0 处逃逸梯度非零（绕开 gauss 的梯度消失），与之互补；谱势本身保留为默认开的并行项，不替代 gauss/cov。

<a id="math-L1282"></a>
<a id="sec-2.2.10.6"></a>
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

<a id="math-L1306"></a>
<a id="sec-2.2.10.7"></a>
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
| `score_anchor` $\|z+(1+\sigma^2)s_\psi(z,\sigma)\|^2$（2026-12-04 尺度修正；旧版 $z+s$ 仅 $\sigma=0$ 精确） | 全分布匹配目标，但收敛时蕴含全部二阶的结论以理想 $\mathcal N(0,I)$ score 为前提；可检测部分跨维联合高阶（盲区 2，§2.2.11.4）→ 正交 | 非原点且 score=0 时非零；不覆盖原点/共同均值 delta 塌缩 | **留**：补盲区 2，已默认开；噪声尺度边界见 §2.2.14.21 |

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
- **损失组装**（[losses.py](file:///home/simon-ma/JEPA/training/losses.py)）：`total` 移除被删 6 项（var/cov/align_cov/align_gauss/align_ema_var/token_rank），保留 `align_spectral`/`token_spectral`/`escape_loss`/`align_higher`/`ssm_spec` 及正交项。`var`/`cov`/`align_cov`/`align_gauss` 的原始矩诊断仍保留（不计入 loss，仅 TB 监控与 dev 探针）；`align_ema_var` 输出与 EMA 方差查询分支已在后续指标精简中删除，M̄ 的 fast/slow 矩仍供漂移诊断和 Adapt-M5 使用。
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

<a id="math-L1977"></a>
<a id="sec-2.2.14.0"></a>
#### 2.2.14.0 问题陈述：为什么小 batch 是增量学习的硬约束

增量式 / 累积式训练（在已有 checkpoint 上用新数据继续学，不重训）的本质特征是：**模型更新发生在小 batch 上**——显存或数据到达速率决定了每步只能见到 $B\in\{1,2,4\}$ 个样本，且不能靠堆大 batch 掩盖不稳定（AGENTS.md「小 batch 友善」硬约束）。

小 batch 的困难不是「梯度噪声大」这一条，而是**模型更新所需的若干量，根本无法从单个小 batch 上可靠估计**——它们的真值是对**数据分布**的期望，需要跨样本 / 跨 step 累积。当前架构把这些量全部建立在「当前 microbatch 的批内统计」上（$B=2$ / `grad_accum` 窗口），这是历次训练小 batch 表现差的统一根因：**估计量本身秩亏或高噪声，导致损失景观在小 batch 下被扭曲，逃逸梯度方向被淹没，模型被锁进塌缩盆地。**

本节先审计哪些结构对 batch 敏感（§2.2.14.1），再补全小 batch 无法独立估计的量清单（§2.2.14.2），最后给出累积记忆 $\bar M$ 的设计方向（§2.2.14.3–§2.2.14.5）与 Lean 门禁（§2.2.14.6）。

<a id="math-L1985"></a>
<a id="sec-2.2.14.1"></a>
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
| 诊断统计 | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) `stats`：`z_std` / `cross_cos_sim` / `readout_cos` 等 | 批级 | 不参与反传，仅观测噪声大；非塌缩根因。单 microbatch B=2 的 `token_ipr_*_raw_b2` 因恒为 1 已停止记录，只保留 grad-accum 窗口口径的 `token_ipr_*` |

**非 batch 敏感（对照）**：
- **DSM score 匹配** [flow.py](file:///home/simon-ma/JEPA/model/flow.py) `denoising_score_loss`：逐样本加噪回归 $-\varepsilon/\sigma$，目标是解析的（不依赖批统计），$B=1$ 也有效。这是「目标固定 = 解析」优于「目标 = 批统计」的活例子。
- **score_anchor** [flow.py](file:///home/simon-ma/JEPA/model/flow.py) `score_anchor_loss`：把 $Z$ 推向固定 $\mathcal N(0,I)$（score $=-z$ 是解析锚），不依赖批统计、塌缩处逃逸梯度非零（`collapse_score_anchor_pos_of_ne_zero`）。**这是当前最稳健的反塌缩通道**；现由独立参数 `score_anchor_start` 控制（默认 0.0=全程开启，与课程阶段解耦），仅 score 头冷启动最初几步梯度尚弱（小非零初始化 $\mathcal N(0,0.02^2)$ 后几步内学到非零值，被 var 抵消，见 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) `curriculum_stage` 注释）。
- **冻结锚 $f_0$** [jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) `anchor_image/anchor_text`：`cls_readout` / `gram_anchor` 对照冻结初始化锚，固定外部参考，$B=1$ 也有效。
- **谱夹层** [psco.py](file:///home/simon-ma/JEPA/model/psco.py) `make_contractive_a`：逐样本对角系数，无批统计。

> **审计结论**：当前对小 batch 的补救（AC buffer / EMA var / centering 动量）都是**局部、单统计量、跨 step 不持久或持久但失效**的补丁。缺一个统一的、跨 step 持久的、覆盖所有批级统计量的累积记忆 $\bar M$。（精确到代码行的接入清单与重构优先级见 §2.2.14.12；$\bar M$ 如何恢复更新方向见 §2.2.14.9；记忆容量 / 遗忘 / 洪水界见 §2.2.14.10；模态自适应门控反馈见 §2.2.14.11。）

<a id="math-L2010"></a>
<a id="sec-2.2.14.2"></a>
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
9. **模态收敛 pace 的趋势诊断**：单 batch 看不出收敛 / 塌缩趋势；需跨 step 的稳定滑动统计（TensorBoard 曲线平滑只负责观测，不进入损失层）。

> 其中 1（Adam 矩）、6（DINO 中心动量）已是**分散的记忆雏形**；$\bar M$ 的任务是把 2–8 统一到一个跨 step 持久、有损压缩、训练-推理分岔、per-modality 的记忆层。

<a id="math-L2026"></a>
<a id="sec-2.2.14.3"></a>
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

**C119–C121 数值实现边界（2026-12-09）。** Lean 的 M1d/M2 是实数精确代数，不证明浮点近似、PSD 数值误差或 CUDA kernel 行为。真实训练处于 bf16 autocast 时，仅把输入 `.float()` 不足以保证 fp32 Gram：旧实现的 `xc.t() @ xc` 与 δδᵀ 会被 autocast 重新降为 bf16，使保存的 $C$ 实际为 bf16。C119 已在 `aggregate`、Chan/EMA 合并和 W/B Gram 的矩阵乘法处禁用 autocast；`aggregate` 保持 fp32，W/B 显式 fp64 参照路径保留。C121 把同一执行边界扩展到逐样本 Gram 锚 $\Gamma=XX^\top$、位置内 $W_q$ 与 Chan 均值差交叉项、C103 pooled 均值 Gram、C80 固定投影协方差，以及 C8/C9/C10/C17 的可启用协方差路径；C93 联合矩的 DEV 聚合也使用同一 helper。普通 attention/reader/CE/InfoNCE logits 不属于二阶矩统计，未被一并改为 fp32。上述修改不改变相应实数公式、归一化分母、rank cap、detach、空集旁路或自定义固定特征基梯度。

真实 C66-LIF/Flickr eval 的 8 个 B=1 样本中，旧 Gram 锚相对 fp64 的输入梯度 L2 差中位数为图像约 $3.29\times10^{-3}$、文本约 $1.49\times10^{-2}$；修复后 autocast 与显式 fp32 参照的前向/梯度差为 0，相对 fp64 的中位数分别约 $1.36\times10^{-7}$、$5.48\times10^{-7}$。两个 4 样本位置窗口的旧 $W$ 相对 fp64 差约 $1.8\times10^{-3}$，并出现图像约 $-2.6\sim-2.8\times10^{-4}$、文本约 $-0.7\sim-1.5\times10^{-3}$ 的最小特征值；修复后 $W$ 相对 fp64 差约 $10^{-7}$，但文本仍有约 $-2.2\sim-3.7\times10^{-8}$ 的近零负特征值，fp64 也有约 $-10^{-16}$ 的舍入噪声。故只能宣称消除了已定位的 autocast 降精度，**不保证 $C/W$ 严格 PSD、不消除 fp32 舍入或秩亏造成的近零负特征值，也不把 EMA 的 $C_\alpha-W_\alpha$ 变成真实有限组间 Gram**。旧 ckpt 的 EMA 历史和已记录的历史诊断是在旧精度下形成的，resume 或重读日志不会追溯重算；只有新计算按修复后的路径执行。B 诊断若除以 $G$，表示按序列数归一化的观察量，而 $C-W$ 本身使用 token 数 $n_g$ 加权，两种迹/谱不可混称。C121 的小样本精度对照不证明训练收益、语义配对、收敛或反塌缩改善，也不把历史 PR/rank99 的微小变化重新解释为机制效应。

**梯度语义（关键）。** 与 BatchNorm / 现有 AC buffer 同语义：**统计量跨样本共享、梯度只回传当前样本的贡献**——$\bar M$ 的历史部分 `detach`，当前 microbatch 对 $\mu,C$ 的贡献带梯度。这保证 $\bar M$ 不破坏反传（命题 M2 已证：`m2_grad_wrt_mB2` / `m2_grad_wrt_mB`，推广 `AcBufferH.law_total_variance` 到跨 step）。

**长短期分层（双时间常数）。** 单一 $\bar M$ 会在「及时发现塌缩」（要快）与「抗单 batch 噪声」（要慢）之间矛盾。维护两份：

- $\bar M_{\mathrm{fast}}^{(m)}$：$\alpha_{\mathrm{fast}}$ 大（如 0.2），跟踪当前分布，用于及时检测塌缩触发逃逸；
- $\bar M_{\mathrm{slow}}^{(m)}$：$\alpha_{\mathrm{slow}}$ 小（如 0.01），稳定参考，抗噪声。

但二者都会**随模型塌缩而下降**（记忆跟踪当前分布），所以慢记忆不能单独充当健康锚——必须叠加**固定外部锚**（$f_0$ / $\mathcal N(0,I)$），目标 $\tau=1$ 固定，**绝不做自适应目标**（§2.2.8 项目 8 死路：$\sigma^*=\mathrm{EMA}(\sigma)$ 恒零）。$\bar M$ 只负责「降低估计噪声、补回满秩」，逃逸力来自固定目标 + 非消失梯度项（`align_var` relu hinge / `readout_unif` / `score_anchor` / 冻结锚）。

<a id="math-L2073"></a>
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

**与 M3 的关系（不替代）。** DS 解释「为何要两个时间常数」，M3 的标量定理保证「同一标量观测持续低于固定目标时不被陈旧高值掩盖」。二者叠加固定外部锚才构成完整反塌缩；DS 不替代 M3，也不把 $\bar M_{\mathrm{slow}}$ 误当健康锚。前提 $\alpha_s,\alpha_f\in(0,1]$ 不引入量化 / 离散瓶颈，保持 $Z$ 连续契约；GPU 上两个 EMA 并行 elementwise，无额外串行代价，三档同构。

> **【2026-12-04 收紧】DS 的适用对象只是同一标量观测序列 $x_t$ 的两个普通 EMA。** 当前实现的 $\Delta_m=\operatorname{mean}_j\sigma^{\mathrm{fast}}_j-\operatorname{mean}_j\sigma^{\mathrm{slow}}_j$ 至少还经过三层非线性/混合：矩阵 Chan 合并的均值差交叉项、$C/n$ 归一化和平方根。对加权计数 $n_A,n_B$，令 $\beta=\alpha n_B/((1-\alpha)n_A+\alpha n_B)$，有
> $$\Sigma'=(1-\beta)\Sigma_A+\beta\Sigma_B+\beta(1-\beta)(\mu_A-\mu_B)(\mu_A-\mu_B)^\top. \tag{EMA-mean-shift}$$
> 因此即使 $\Sigma_A,\Sigma_B$ 的块内方差都很小，均值迁移也可把总方差推高，快尺度可能比慢尺度上升更快；一般情况下 $\Delta_m<0$ 不是塌缩的必要推论，$|\Delta_m|<\delta$ 也不是“分布全面平稳”的充分证书。DS-1/DS-2 只能作为标量时间常数设计动机与特定平稳、均值对齐条件下的局部解释。**EMA-mean-shift 是直接的代数重写，尚未新增 Lean 定理。**若要对当前矩阵诊断宣称同样结论，需另证带均值漂移的矩阵 EMA、谱/逐维标准差映射及有限样本噪声下的命题。

**不重复已证死路（显式规避清单）。**

| 死路 | 根因 | $\bar M$ 如何规避 |
|---|---|---|
| 持久环形 AC buffer（项目 9） | detach 历史投影渐塌缩态，拼接后统计「看起来健康」，逃逸不触发（陈旧掩盖） | 不存历史原始张量，只存充分统计量 + **固定目标** $\tau=1$；塌缩时 $\bar M$ 下降但损失 $(\bar M-\tau)^2$ 上升触发逃逸（命题 M3 已证：`m3b_no_stale_masking` / `m3c_steady_loss_pos`——下降过程中损失不被掩盖为 0） |
| 自适应目标 $\sigma^*=\mathrm{EMA}(\sigma)$（项目 8） | 目标跟踪当前 ⇒ 损失恒 0、处处导数 0 | 目标固定 $\tau=1$，EMA 只作用于**估计量**（§2.2.8 项目 9 已做的区分） |
| EMA 方差 3B 失败（项目 9） | 深度塌缩处单样本梯度 $\partial\mathrm{var}/\partial x\to0$ | $\bar M$ 降噪声不解决零梯度盆地；**逃逸必须来自非消失项**（`readout_unif` 两点严格下降 / `score_anchor` / 冻结锚），$\bar M$ 只增强 `cov` / `gauss` 的估计可靠性，不替代逃逸（同 9.5 边界声明） |
| 冻结参考集 frozenref（项目 10） | 参考集取自 fresh-init 塌缩态，拉当前向塌缩 | 健康锚用**解析固定目标** $\mathcal N(0,I)$（`score_anchor`）或已验证有效的冻结锚 $f_0$（`cls_readout`/`gram_anchor`），不用未训练模型的输出 |
| 增大 batch 当唯一解 | AGENTS.md 小 batch 规则禁止 | $\bar M$ 是「小 batch 下的统计等价」，不是「换大 batch」 |

<a id="math-L2119"></a>
<a id="sec-2.2.14.4"></a>
#### 2.2.14.4 训练-推理分岔：$\bar M$ 只在训练路径激活

§2.6.1 命题 E1/E2 已证：推理路径关闭有损压缩可使推理 batch-invariant。同一原则推广到 $\bar M$：

- **训练前向**：`model.training` 时读 / 写 $\bar M$，反塌缩损失在 $\bar M$ 上估计；
- **推理前向**：`eval()` / `torch.no_grad()` 时 $\bar M$ 分支旁路（恒等），推理表征不依赖任何批内 / 历史统计 ⇒ batch-invariant，增量部署可靠。

这正是用户指出的「推理时记忆特性可能并不需要，架构在某些分支上天然分岔」。**分岔点是 $\bar M$ 分支**：编码器主干 / 解码器 / 对齐头共享，$\bar M$ 只挂在反塌缩统计估计这一条训练专属侧支上。命题 M4 已证（`m4_loss_indep_of_switch` / `m4_global_min_invariant` / `m4_kkt_invariant_under_mbar_switch` / `m4_inference_batch_invariant`：推广 `InferenceCompress.kkt_invariant_under_inference_switch`，$\bar M$ 推理开关不改变训练最优解与 $Z$ 连续契约，无 sorry / 无新增公理，lake build 通过）。

<a id="math-L2138"></a>
<a id="sec-2.2.14.6"></a>
#### 2.2.14.6 Lean 形式化门禁（落地前必须通过，缺一不可）

按 AGENTS.md「先数学推导 + Lean 验证，否定即停止」：

1. **命题 M1（Welford 等价性）**：在线递推得到的 $\mu_t,C_t$ 与全量 batch 拼接后直接计算的均值 / 协方差逐元素相等（有限步归纳，纯 $\mathbb R$ 代数）。**标量核** ✅ 已证（`m1_mean_eq` / `m1_m2_eq` / `m1_batch_welford`）；**$d\times d$ 矩阵 Gram（M1d / `m1_matrix_gram`）** ✅ 已证（推导见 §2.2.14.3，无 sorry / 无新增公理，lake build 通过）。
2. **命题 M2（对当前聚合量的梯度局部性）**：$\bar M$ 历史部分 `detach` 时，固定目标损失对当前块的 $M2_B$ 或 $\mu_B$ 的偏导只含历史常数与当前聚合量，旧原始样本不进入导数；任意阶的聚合不变性另由 `mk_aggregate_invariance` 覆盖。✅ 已证（`m2_grad_wrt_mB2` / `m2_grad_wrt_mB`，无 sorry / 无新增公理）。**这不等于已经证明对 $X$ 或编码器参数的梯度非零，也不等于完整窗口联合损失的梯度**：从聚合量到 $X$ 还需链式法则，同一 step 内先前 microbatch 已 detach，各次前向使用的是不断增长的部分窗口。
3. **命题 M3（固定目标下的标量 EMA 可分性）**：目标 $\tau$ 固定、$\tau\neq0$、观测为同一标量序列 $x_t$ 时，存在恒零塌缩序列使损失 $>0$；若 $0\le\alpha\le1$、$x_t\le c<\tau$ 且初值 $v_0\le c$，则普通 EMA 始终 $\le c$，故损失严格为正；若观测最终为 $v$ 且 $|1-\alpha|<1$，则 EMA 收敛到 $v$。✅ 这些标量命题已证（`m3a_collapse_stays_collapsed` / `m3a_collapse_loss_pos` / `m3_stays_below` / `m3b_no_stale_masking` / `m3_tendsto_eventually_const` / `m3c_steady_loss_pos`，无 sorry / 无新增公理）。**不得把它们直接表述为任意矩阵 $\bar M$、总协方差或 $\sigma$ 诊断的一般“无陈旧掩盖”定理**：矩阵 Chan/EMA 含均值差组间项，跨编码器混合还可能保留旧摘要。对当前总矩需另加均值差有界/为零等条件，或改对块内协方差陈述；固定目标只防止“目标随估计一起漂移”，不保证任何分布变化都被检出。
4. **命题 M4（训练-推理分岔不变性）**：推理旁路 $\bar M$ 不改变训练最优解、不破坏 $Z$ 连续（推广 `InferenceCompress.kkt_invariant_under_inference_switch` 与 E3）。✅ 已证（`m4_loss_indep_of_switch` / `m4_global_min_invariant` / `m4_kkt_invariant_under_mbar_switch` / `m4_inference_batch_invariant`，无 sorry / 无新增公理，lake build 通过）。
5. **命题 M5（per-modality 正门控保持反塌缩）**：$\lambda_m>0$ 缩放模态 $m$ 的逃逸项不破坏联合零损失集与单侧塌缩排除（推广 `AsymmetricEscapeWeighting.joint_asymmetric_*`）。✅ 已证（`m5_family_zero_iff` / `m5_family_excludes_collapse` / `m5_gating_preserves_escape_direction`，无 sorry / 无新增公理，lake build 通过）。
6. **命题 M6（二阶记忆与高阶通道的职责分离）**：$\bar M$ 只提供二阶谱摘要，高阶塌缩（二阶矩健康但高阶退化）由 `score_anchor` / 核谱势负责——形式化「二阶满秩不蕴含分布非退化」的 witness（`m6_isotropic_mbar_loss_zero` / `m6_second_order_full_rank_not_sufficient`，与 §2.2.13.4 的 witness 同构，复用 `GeneralizedSpectralAntiCollapse.witnessIsoNonGaussian`，无 sorry / 无新增公理，lake build 通过），确保不把 $\bar M$ 误当完备反塌缩。
7. **命题 DS（标量双时间常数的响应与噪声权衡）**：对同一标量观测的普通 EMA，已证阶跃响应闭式 $v_\alpha(t)=b+(1-\alpha)^{t-N}(a-b)$；在观测先恒为 $a$、后恒为 $b$、两 EMA 同初值 $a$ 的设定下，快慢差为 $\Delta(t)=(a-b)\bigl((1-\alpha_f)^{t-N}-(1-\alpha_s)^{t-N}\bigr)$，故 $b<a$ 时 $\Delta(t)<0$；观测最终常值时 $\Delta\to0$；检测速度与稳态噪声增益对 $\alpha$ 的偏好相反，且存在可分离的 $\alpha_f>\alpha_s$。✅ 已证（[`AntiCollapse/SecondOrder/DualTimeScale.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/DualTimeScale.lean)，无 sorry / 无新增公理，lake build 通过）。**这些定理不直接覆盖当前矩阵矩 EMA 后的平均标准差差 $\Delta_m$，也不证明“两时间常数对任意矩阵统计都必要”或“$|\Delta_m|$ 是充分平稳证书”**；后者需另证，见 §2.2.14.3 的 EMA-mean-shift 边界。

**诚实边界（写在门禁前）**：M3 的标量版本已通过，但矩阵总矩版本仍是开放缺口；即使补证矩阵包络，也不等于解决真实编码器的零梯度盆地。§2.2.8 项目 9 与 §2.2.14.9 的反例表明，当前残差/Jacobian 为零时，历史失配与统计量导数都不能保证 $X$/参数梯度非零。因此 $\bar M$ 的落地**必须与独立的非消失逃逸通道**（`readout_unif` / `score_anchor` / 冻结锚）捆绑验证，不能单独上 $\bar M$，也不能把 M3 标量证明当作 3B 真机保证。tiny 探针先验，3B 真机 A/B，任一档失败即按规则 3 停止。

<a id="math-L2152"></a>
<a id="sec-2.2.14.7"></a>
#### 2.2.14.7 GPU 友善与三档同构

- $\bar M$ 是 $[d]$ 均值 + $[d,d]$ 协方差 + 标量计数，每步一次 Welford elementwise 更新 + 一次 $X_c^\top X_c$ matmul（$B$ 小），无串行瓶颈、可向量化、bf16 友好。
- tiny / small / 3B 共用同一实现；$d$ 随 preset 伸缩，内存 $O(d^2)$ 可忽略（768 维 ~2.4MB）。
- CPU 冒烟路径：Welford 纯 PyTorch 逐元素，无 GPU-only 依赖；三档同构（AGENTS.md 规模规则）。
- 不引入量化 / 离散瓶颈（均值、协方差、平方损失均连续），满足 §2.6 的 $Z$ 连续契约（命题 M4 已核对：`m4_inference_batch_invariant`）。

<a id="math-L2159"></a>
<a id="sec-2.2.14.8"></a>
#### 2.2.14.8 替代训练记忆压缩方向的推理验证（A / C / D）

> **【实现状态 · 部分落地】** 本节是 M1–M6 之后对「训练记忆压缩是否有别的设计方向」的**推理验证**：先用数学推导 + Lean 形式化验证 A / C / D 三个方向是否成立、是否满足仓库契约（AGENTS.md「先数学推导 + Lean 验证，否定即停止」），再决定是否落地。**方向 A 已落地**（见下「实现状态」块：M̄ 扩展携带边际 M3/M4，align 空间接入 `higher_order` 损失；截至 2026-12-04，[config.py](../model/config.py) 默认 `higher_order_weight=0.1`，设为 0 才关闭该损失）；方向 C / D 仍为推理验证、未落地。方向 E（MoCo 式 target 表征队列）预期重蹈项目 9「陈旧掩盖」死路，已排除（见 §2.2.14.2 规避清单与下文 E 说明），不进入 Lean。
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

<a id="math-L2176"></a>
##### 方向 A：边际高阶在线累积量（补 M6 缺口）

把 Welford 在线等价从二阶矩推广到三阶 / 四阶**边际**中心矩（Pébay 2008 在线累积量公式），使 $\bar M$ 能携带边际偏度 / 峰度信息，直接闭合 M6 暴露的「$C=I$ 但高阶退化」缺口。

> **【实现状态 · 已落地；默认值已更新】** 方向 A 已接入代码。初始实现曾以 `higher_order_weight=0` 保持旧行为；截至 2026-12-04 默认值为 `0.1`，显式设为 `0` 才关闭高阶损失。M̄ 始终累积 M3/M4，weight 只控制是否取用。以下清单中的“默认 0 / 旧 ckpt 补零冷启动等价”是初始实现记录，其中默认值和高阶缺失语义已被后续修正或识别出限制，不能继续当作当前契约：
> - **`model/cumulative_memory.py`**：`aggregate` 返回五元组 $(n,\mu,C,M3,M4)$（M3/M4 为边际未缩放中心矩求和 $[D]$，$O(Nd)$，与 $C$ 的 matmul 比可忽略，始终计算）；新增 `chan_merge_higher`（A2 Pébay 批合并到四阶，调用方负责历史侧 detach）、`_ema_merge_higher`（两侧矩预缩放 $w_a/\alpha$ 后走精确 Pébay，与二阶 `_ema_merge` 同口径）、`higher_order_from_moments(n,M4)=\mathrm{mean}_j(M4_j/n-3)^2$；M̄ 四尺度（window/ema_fast/ema_slow/calib）各存 `{scale}_M3`/`{scale}_M4` $[D]$ 零张量（与二阶 `_ensure` 同结构，用独立 `_slot_higher`/`_set_slot_higher` 与旧三元组 `_slot` 分离，`query_ema`/`health_diagnostics` 零修改）；`observe`/`_commit_window`/`_commit_ema`/`set_calibration`（M3/M4 缺省置零，因无法由 $(n,\mu,C)$ 恢复，§2.2.13.5）/`reset_window`/`load_state_dict`（旧 ckpt 缺键补零，仅保证形状与加载兼容，**不保证高阶矩精确**）/`merge_current_for_ddp`（all-gather 各 rank 聚合后走同一 Chan/Pébay 公式，保留均值差交叉项；不能把 $C/M3/M4$ 直接求和）同步。
> - **`training/losses.py`**：align 空间在 `escape_loss` 分支后加 `if _higher_w > 0.0`，复用 observe 已返回的 `M4_i`/`M4_t` 计算 `higher_order_from_moments`，经 `adapt_avg` 跨模态组合（与 spectral 同口径），total 加 `_higher_w · align_higher`，parts 日志记 `align_higher`；其余 10 处 observe 三元组解包改五元组（丢弃 M3/M4）。
> - **配置 / CLI（初始记录）**：`model/config.py` 初始为 `higher_order_weight=0.0`，当前默认已改为 `0.1`；`training/train.py` 提供 `--higher-order-weight`（`build_config` fresh 路径 + resume allowlist 双路径覆盖）。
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

**诚实边界（A）**：边际高阶矩只约束每维边际形状，不约束跨维联合分布（copula）；仍可能存在「边际高阶健康、跨维高阶退化」的塌缩，由核谱势 / `score_anchor`（全分布匹配）负责——与 M6 的职责分离一致，A 只是把 $\bar M$ 的表达力从二阶提到边际高阶，不宣称完备。Pébay 公式只保证已知 $M3/M4$ 时的合并精确性；旧 checkpoint 或 calib 的高阶矩未知而补零时，非零均值差下交叉项一般错误，故“补零后仍精确”不成立。**2026-12-04 起** memory format v2 为每槽保存 `higher_valid` 和 `format_version=2`，并采用严格恢复：旧格式缺版本/valid、非空槽缺 M3/M4 或 valid=False 时直接抛出 `IncompleteHigherMomentsError`，不做补零迁移；当前早期阶段不要求旧记忆向前兼容。新 calib 必须显式提供完整 M3/M4。运行时 observe 对无效历史保留防御性 `valid=0` 旁路，使高阶损失及当前输入梯度为零，而二阶 $n,\mu,C$ 仍可参与原有损失；但无效非空状态不能通过 checkpoint 恢复。另需区分有限样本目标与无限总体高斯目标：独立高斯下 $\mathbb E[M_{4,j}/n]=3((n-1)/n)^2$，小 $n$ 时健康样本也有正残差；token 相关时有效样本量还小于 token 行数。

---

<a id="math-L2511"></a>
<a id="sec-2.2.14.16"></a>
#### 2.2.14.16 小 batch 鲁棒重构：psi_var 接 M̄ / DINO centering EMA / readout_unif 缓冲 / 默认配置（推导 + Lean 验证，部分已退出当前路径）

> **2026-12-05 状态勘误**：A（psi/h 等有效 token 统计接入 M̄）、默认 `grad_accum=4` 与 fast/slow EMA 仍在现行路径；B 的 DINO 对齐头、C 的 readout uniformity 缓冲及 D 的默认 attention pooled readout 已随 W4 去池化和旧对齐路径清除。下文保留当时的数学推导与实验依据，不表示 B/C 的代码仍可执行；可选 readout 若恢复需重新审核，不能直接沿用“默认已激活”的结论。

> **动机**：前几轮训练在小 batch（microbatch $B=2$、`grad_accum` 默认 1）下统一表现差。审计发现反塌缩统计量的估计口径不一致：token / align / h / pooled 四个空间已走 M̄（$B_{\text{eff}}=\text{grad\_accum}\cdot B$），但 **psi 输出 $Z^*$ 的方差正则（防线 3）仍在纯 per-microbatch 上算**；DINO centering 的每次更新用瞬时 $t.\text{mean}(0)$（仅 $B$ 样本）；`readout_unif` 无缓冲；且默认 `grad_accum=1` 使 M̄ 的 $B_{\text{eff}}$ 扩展完全未生效。本节给出四处改动的数学推导与 Lean 门禁，均不破坏 $Z$ 连续性、不引入语义量化瓶颈、保持 M5 塌缩排除。Lean 形式化文件：[`BatchRobustRefactor.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/BatchRobustRefactor.lean)（namespace `BatchRobustRefactor`），整项目 `lake build` 全绿。

<a id="math-L2515"></a>
<a id="sec-2.2.14.16.1"></a>
##### 2.2.14.16.1 改动 (A)：psi_var 接入 M̄（新增私有 space "psi"）

当前 `psi_losses` 中 `var_i = variance_loss(img_star)` 直接对当前 microbatch 做 `x.var(dim=0)`（[losses.py](file:///home/simon-ma/JEPA/training/losses.py) 原 L380），与 token / align / h / pooled 四道防线（均 `memory_bank.observe` + `var_from_moments`）口径不一致。$B=2$ 时跨样本方差估计噪声极大，$\mathrm{relu}(1-\sigma)$ 的逃逸梯度方向随机抖动，防线 3 失效。

**改动**：把 `img_star` / `txt_star` 也 `observe` 进 M̄（新增 space `"psi"`），用 `var_from_moments` 在 $B_{\text{eff}}$ 上估计。设历史窗口矩为 $(n_A,\mu_A,C_A)$（detach 常数）、当前 microbatch 为 $(n_B,\mu_B,C_B)$（承载梯度），Chan 合并给出并集矩。

- **命题 A1（M1 实例化，等价性）**：合并矩的中心化 Gram 精确还原「历史 ∪ 当前」的并集 Gram（`m1_matrix_gram`），故 `var_from_moments`（逐维 $\mathrm{relu}(1-\sqrt{C_{jj}/n})$）在合并矩上 $\equiv$ `variance_loss` 在并集上直接计算。psi 与其余四空间走同一合并公式，不是新估计量。
- **命题 A2（M2 实例化，梯度局部性）**：逃逸梯度只回传当前 microbatch（`m2_grad_wrt_mB2`，导数 $=2(\text{pooled\_var}-\tau)/(n_A+n_B)$，只含历史常数与当前聚合），历史原始样本不出现在导数中——不产生陈旧梯度回传。
- **命题 A3（标量 M3b 实例化，适用范围受限）**：Lean 的 `a3_psi_ema_no_stale_masking` 只是把 `m3b_no_stale_masking` 实例化为**同一个标量观测序列的普通 EMA**：观测始终不超过 $c<\tau$、初值也不超过 $c$ 时，固定目标损失严格为正。它不是对当前 psi 矩阵矩 Chan-EMA、总协方差或逐维标准差的完整定理；后者含均值差交叉项，需另加条件或改证块内统计。
- **命题 A4（M5 实例化，塌缩排除保持）**：psi 是第 5 个**私有**（per-modality / per-space）逃逸项，M5 的塌缩排除不变——任一空间 $\sigma=0\Rightarrow$ 联合逃逸损失 $>0$，正权重门控只改幅度不改零点（`m5_family_excludes_collapse`）。与 §2.2.14.15 否定结论不冲突：psi 是私有矩，不是共享矩。

**前提核对**：$Z$ 保持连续（矩是统计量，不参与变量替换）；不引入语义量化瓶颈；反塌缩约束（M5）保持。✅

<a id="math-L2528"></a>
<a id="sec-2.2.14.16.2"></a>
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

<a id="math-L2544"></a>
<a id="sec-2.2.14.16.3"></a>
##### 2.2.14.16.3 改动 (C)：readout_unif 接入跨 microbatch 缓冲

当前 `readout_unif` 直接对当前 microbatch 的 readout 做 `uniformity_loss`（无缓冲），$B=2$ 时仅一对、梯度方差极大；而 `align_unif` 已用 `_ac_buf_{i,t}$ 拼到 $B_{\text{eff}}$。

**改动**：新增 `_ac_buf_readout_{i,t}`，把历史 readout（detach）与当前拼接，在 $B_{\text{eff}}$ 上算均匀性（与 `align_unif` 同语义）。

- **命题 C1（缓冲保持逃逸）**：缓冲上 `unifLoss` 在「存在一对不同值」时严格 $<0$（逃逸）、全同时 $=0$（塌缩）（`unifLoss_nonconstant_neg`）。
- **命题 C2（超集单调）**：当前 batch 非恒定 ⇒ 缓冲（超集）非恒定（非恒定在单射下逆向保持）。⇒ 拼接历史不会把非塌缩当前 batch 误判为塌缩（不掩盖逃逸）；若缓冲全同（历史与当前都塌缩），由 (A) 的 M5 方差项兜底。

**前提核对**：均匀性是逐对距离的连续函数（保 $Z$ 连续，`unifLoss_continuous`），不引入量化；塌缩排除保持（`combined_excludes_collapse`）。✅

<a id="math-L2555"></a>
<a id="sec-2.2.14.16.4"></a>
##### 2.2.14.16.4 改动 (D)：默认配置切换（激活已验证机制，不新增命题）

- **默认 `readout_pool = "attn"`**：均值池化把跨样本读出方差按 $1/N$（最坏 $1/N^2$）稀释，是结构性塌缩倾向（fresh-init readout_cos≈0.94）；而对抗它的逃逸项全在 batch 维估计，batch 越小逃逸信噪比越低。AttnPool（可学习 query + SDPA）从根上恢复读出方差，命题 A 已证保 $Z$ 连续、$[B,d]$ 契约不变（`ReadoutCollapse/AttentionPooling.lean`）。mean 是 attn 均匀权重的特例，向后兼容。
- **默认 `grad_accum ≥ 4`**：M̄ 的 window 尺度每 optimizer step 重置（`_reset_ac_buffer`），$B_{\text{eff}}=\text{grad\_accum}\cdot B$。默认 1 时 window 恒只有当前 microbatch，M̄ 的 $B_{\text{eff}}$ 扩展完全未生效。提至 4 让 token / align / h / pooled / psi 全部反塌缩统计在 $B_{\text{eff}}$ 上估计。
- **默认非零 `mbar_ema_fast_alpha` / `mbar_ema_slow_alpha`**：两者 =0 时 fast==slow、$\Delta_m\equiv0$，DS 双时间常数诊断（§2.2.14.3，`DualTimeScale` 已验证）完全未工作。设 fast=0.1 / slow=0.01 激活分布漂移自参照信号。

<a id="math-L2561"></a>
<a id="sec-2.2.14.16.5"></a>
##### 2.2.14.16.5 Lean 门禁表

| 命题 | 内容 | 依赖 | Lean 定理 | 状态 |
|---|---|---|---|---|
| A1（§.1） | M̄ 合并矩还原并集 Gram（psi_var ≡ 并集方差） | `m1_matrix_gram` | `BatchRobustRefactor.a1_psi_mbar_recovers_union_gram` | ✅ 已证 |
| A2（§.1） | psi_var 梯度只回传当前 microbatch | `m2_grad_wrt_mB2` | `a2_psi_var_grad_local` | ✅ 已证 |
| A3（§.1） | 仅同一标量序列普通 EMA 的包络保持与固定目标严格正；不覆盖 psi 矩阵总矩 EMA | `m3b_no_stale_masking` | `a3_psi_ema_no_stale_masking` | ✅ 标量实例已证；矩阵总矩适用范围未证 |
| A4（§.1） | 加 psi 后 M5 塌缩排除保持 | `m5_family_excludes_collapse` | `a4_psi_additive_preserves_collapse_exclusion` | ✅ 已证 |
| B1（§.2） | centering EMA ≡ `ema(1-m)` | `EmaVarianceEstimator.ema` | `b1_eq_ema` | ✅ 已证 |
| B2（§.2） | 平稳偏差 $c_t-\bar\mu=m^t(c_0-\bar\mu)$ | 归纳 + ring | `b2_stationary_bias` | ✅ 已证 |
| B3（§.2） | $m\in[0,1)$ 时 $c_t\to\bar\mu$（渐近无偏） | `init_term_tendsto_zero` | `b3_asymptotically_unbiased` | ✅ 已证 |
| B4（§.2） | $\lvert c_t-\bar\mu\rvert=\lvert m\rvert^t\lvert c_0-\bar\mu\rvert$（信号期望保持内核） | `abs_pow` / `abs_mul` | `b4_bias_abs_decays` | ✅ 已证 |
| B5（§.2） | 权重平方和收敛 ⇒ 稳态方差降为 $\frac{1-m}{1+m}$ 倍 | `weight_sq_sum_tendsto` | `b5_weight_sq_sum_converges` | ✅ 已证 |
| C1（§.3） | 缓冲上非恒定 ⇒ unifLoss<0（逃逸） | `unifLoss_nonconstant_neg` | `c1_buffer_uniformity_escape` | ✅ 已证 |
| C2（§.3） | 超集嵌入保持非恒定（不掩盖逃逸） | 一阶逻辑 | `c2_superset_preserves_nonconst` | ✅ 已证 |

**结论**：(A)(B)(C) 经 Lean 验证不破坏 $Z$ 连续性、不引入语义量化瓶颈、保持 M5 塌缩排除；(D) 激活已验证机制。按 AGENTS.md 门禁准予落地。

<a id="sec-2.2.14.21"></a>
#### 2.2.14.21 有限样本可达子空间、证据有效性与 token 分解（2026-12-04，部分实施）

> **状态**：P0 几何/健康修复、高阶状态严格完整度、score 尺度修正与 token within/between 诊断已实施；秩自适应谱目标和四阶联合门控为显式配置，后者默认开启。核心秩界、`n=2` 峰度反例、score 代数、token 离差分解及秩自适应的**特征值列表版本**已由 [`FiniteSampleGeometry.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/FiniteSampleGeometry.lean) 验证。`n=3,4` 一般峰度上界、高斯期望公式、PSD 矩阵到特征值支撑的完整转换尚未形式化，不能写成“全部矩阵零集已 Lean 证明”。

**1. 中心化秩界与完整 \(C=I_d\) 的样本条件。** 对 \(n>0\) 个样本，令 \(X_c\in\mathbb R^{n\times d}\) 为减去样本均值后的矩阵，则 \(\mathbf1_n^\top X_c=0\)，故
\[
\operatorname{rank}C=\operatorname{rank}(X_c^\top X_c)
\le \min(n-1,d).
\tag{FS1}
\]
因此 \(0<n\le d\) 时 \(C=I_d\) 不可能；\(C=I_d\) 的必要条件是 \(n\ge d+1\)。当 \(n<d+1\) 时，至少 \(d-r\) 个特征值为 0，\(r=\min(n-1,d)\)，从而
\[
L_{\mathrm{gauss}}=\frac1d\|\Sigma-I\|_F^2\ge 1-\frac rd.
\tag{FS2}
\]
该下界是结构性的，不应直接解释为编码器训练失败。历史 calib/window 可增大合并 \(n\)，但那描述的是历史与当前块的混合总体，不代表当前编码器在当前样本数下满秩。

**2. 二阶—四阶联合目标。** 对逐维中心矩 \(m_k=M_k/n\)，iid 高斯样本有
\[
\mathbb E[m_2]=\frac{n-1}{n},\qquad
\mathbb E[m_4]=3\left(\frac{n-1}{n}\right)^2.
\tag{FS3}
\]
第二式是解析统计核算，不是本仓库的概率论 Lean 定理；token 相关、非高斯或历史混合样本不能直接套用。高斯 plug-in 校正目标 \(3((n-1)/n)^2\) 只校正该期望，不保证单批零残差，也不是通用无偏峰度。

在 \(m_2=1\) 条件下，样本峰度 \(m_4/m_2^2\) 在 \(n=2,3,4\) 的上界分别为 \(1,3/2,7/3\)，均小于 3；\(n=5\) 的单点离群构造可达到 \(13/4\)，所以 3 从该样本数起才可能达到。Lean 已严格证明 \(n=2\) 时 \(m_4=m_2^2\)，故 \(m_2=1\Rightarrow m_4=1\ne3\)；\(n=3,4\) 的一般上界目前只有解析/数值优化核验。当前 `higher_order_joint_gate=True` 在 \(n<5\) 时将四阶损失置零并记录 `JOINT_TARGET_UNREACHABLE_N_LT_5`；设为 `False` 可复现旧目标，但不改变其不可达性。

**3. 秩自适应实验目标。** 令 \(\Sigma=C/n\)、\(T=\operatorname{tr}\Sigma\)、\(S=\|\Sigma\|_F^2\)。对至多 \(r\) 个非零特征值的谱，定义
\[
\boxed{L_r=\frac{S-2T+r}{r}},\qquad r=\min(n-1,d).
\tag{FS4}
\]
当 \(r=d\) 时 \(L_r=d^{-1}\sum_i(\lambda_i-1)^2\)，与原 gauss 相同。Cauchy–Schwarz 给出 \(T^2\le rS\)，故
\[
L_r\ge\left(\frac Tr-1\right)^2\ge0.
\tag{FS5}
\]
若恰有 \(r\) 个非零特征值且都为 1，则 \(L_r=0\)；反之 \(L_r=0\) 的必要条件为 \(T=S=r\)。它不要求未观测的 \(d-r\) 个零方向等于 1，也不证明这些方向包含有用信息或已经安全。实现使用 Frobenius 恒等式，无需 eigvalsh；显式特征值支撑上的完整零集已由 [§2.2.14.26 R26.1](dev.md#sec-2.2.14.26) 的 `rankAdaptive_eq_zero_iff_ones_on` 补证，但“矩阵秩≤r ⇒ 可由至多 r 个特征值位置支撑”以及完整 PSD 矩阵接口的转换尚未在 Lean 中连接。`spectral_smallbatch_mode="rank_adaptive"` 默认关闭；零迹或 \(r=0\) 时不把零损失称为健康，而返回 `valid=False`。

**4. 高阶状态完整度。** Pébay 合并的 M4 项含 \(4\delta(n_bM3_h-n_hM3_b)/N\)，所以未知 M3 不能补零，未知 M4 也不能由 \((n,\mu,C)\) 反推。当前记忆格式为 v3，继续保存每槽 `higher_valid`，并为 token 槽增加可选 W/G 序列证据。非空 calib 必须显式提供同一批样本的 M3/M4；v1 及更早格式、缺版本/标志、非空槽缺 M3/M4 或 resume 缺少 `memory_bank` 仍严格拒绝；v2 总矩可迁移，但缺失 W/G 标为未知。完整恢复规则以 [现行契约](current-contract.md) 和源码为准。只恢复模型权重的评估/诊断入口不受训练续训限制；若确认要丢弃统计，应显式处理后作为新运行。空槽的 \(M3=M4=0\) 是已知精确值；内部无效槽只能返回 `higher_valid=0` 的占位零，不是合法的恢复路径。

**5. IPR、uniformity 与健康证据。** 样本 IPR \(=\operatorname{tr}(G^2)/\operatorname{tr}(G)^2\) 只在有效 token 行数 \(n_{\mathrm{tok}}\ge3\)、\(\operatorname{tr}G>0\) 且输入有限时有定义；这里的 \(n_{\mathrm{tok}}\) 不是独立图像/文本样本数，序列内位置变异可能掩盖跨样本均值塌缩。零迹时旧 `clamp_min` 会得到伪 IPR=0；现在这些情况为 INVALID。IPR 仅保留只读诊断，不再参与训练损失；uniformity/readout 训练实现已随旧 pooled/align 路径删除，相关非零向量与无效组定理只保留历史/候选意义。当前 `z_std` 在有效 token 行 \(n<2\) 时同样返回证据不足，不能把单样本零方差当成有效 PASS。

健康状态分为 `PASS/FAIL/INVALID/SKIP`。NaN/Inf、必需证据缺失、必需项 SKIP、空报告、样本不足和无效几何均不能通过；`expect_collapse` 只反转真实 PASS/FAIL。token 健康证据按图像、文本独立判断，不用跨模态均值掩盖单侧失败。健康采集逐 batch 保留证据，同一键在任一 batch 缺失或无效时聚合结果保持 INVALID；eval 不写训练 window/EMA，多次 batch 不会被虚报成一个更大的 \(B_{\mathrm{eff}}\)。文本 IPR 的输入只保留 valid token 行，pad 不参与 Gram；旧 uniformity 的安全清零与零梯度规则仅属于已删除的历史实现。

**6. token within/between 分解。** 对样本 \(g\) 的有效位置集 \(I_g\)，\(n_g=|I_g|\)、\(G\) 为非空序列数、\(N=\sum_gn_g\)，定义
\[
\mu_g=\frac1{n_g}\sum_{i\in I_g}z_i,\qquad
\mu=\frac1N\sum_gn_g\mu_g,
\]
\[
C_w=\sum_g\sum_{i\in I_g}(z_i-\mu_g)(z_i-\mu_g)^\top,\qquad
C_b=\sum_gn_g(\mu_g-\mu)(\mu_g-\mu)^\top.
\tag{FS6}
\]
交叉项因每组 \(\sum_{i\in I_g}(z_i-\mu_g)=0\) 而消失，故 \(C_{\mathrm{total}}=C_w+C_b\)。图像按完整样本分组，文本排除 pad；全 pad 序列剔除。相同样本序列可使 \(C_w\) 健康而 \(C_b=0\)，所以 total/wholem 不能证明跨样本分离。

**2026-12-05 起 between 不再是训练候选开关**：`token_between_weight` 与对应损失组装已删除，下面的 \(G\) 归一化/目标 \(I\) 仅作为 DEV 候选口径保留，不授权恢复为默认损失。当前前向的 \(C_w/C_b\) 用于局部只读诊断；`forward_losses` 在 M̄ 启用时把完整序列 \(W,G\) 传入 M̄ v3，window/DDP 全局并集由 \(B=C-W\) 得到精确组间 Gram，EMA 则只是 \(W/G\) 的指数混合摘要，\(B_\alpha=C_\alpha-W_\alpha\) 不是真实有限并集的精确分解。扁平行 observe 和 v2 迁移状态仍为 unknown。局部/window between 在 \(G<2\) 时标记证据不足；严格 \(B=1,g=1\) 的局部 \(C_b=0\)，不提供跨序列梯度。token 总矩的 window/DDP 全局合并不受此限制。

**7. score 锚尺度。** 对 \(Z\sim\mathcal N(0,cI)\) 加独立高斯噪声 \(\sigma\)，平滑 score 为 \(s^*=-z/(c+\sigma^2)\)。当前 anchor 保持干净 \(z\)，改为
\[
L_{\mathrm{score}}=\mathbb E\|z+(1+\sigma^2)s_\psi(z,\sigma)\|^2.
\tag{FS7}
\]
理想 score 下非零高斯样本的零点为 \(c=1\)，不再是 \(c+\sigma^2=1\)。它不证明近似 score 网络收敛，也不排除 \(z=0\) 或共同均值 delta 塌缩。

**8. 小 batch/GPU 与后续边界。** 矩阵量沿用 fp32、matmul 和现有 \(d\times d\) 矩，不做逐样本 Python 循环的默认损失；IPR/零向量检查主要位于诊断路径。`B=1,g=1` 时 pooled/序列均值跨样本项不可估计，token within 可有序列内信号，between 不可用。v3 已有 W/G schema 和完整度标记，但只有显式传入完整序列分组才能得到精确分解；不能从现有 total \(C\) 反推。实际训练收益、最优权重、远程 GPU 效率及是否用秩自适应替代 full，仍需小/中/大档实验，不在本节约束内宣称。2026-12-06 的 0.3B/B=1/g=4/30 步单 seed 实验以 `token_within_weight=0.3` 替换全局 gauss：大幅梯度尖峰未复现，JEPA/cross_pred 平滑降至约 0.011，但图像/文本 held-out PR≈1.35/1.75、32 候选 context top-1=0/32、source 与 pooled 无正确 own 优势；因此默认仍为 0，不能把稳定性改善写成有效秩或对齐成功。该实验只用当前 microbatch 的 \(C_w\)，不是完整 window，也不是 C5 最小 PR 铰链，详见 [实验报告](../experiments/2026-12-06_within-sequence/README.md)。

<a id="sec-2.2.17"></a>
#### 2.2.17 W3/W3b/W4 的共同 Z 接口：结构命题及其解释边界（主要路径已实施）

> **状态（2026-12-05）：结构命题已证，W3/W3b 与主要去池化路径已接通。** 单一 `predictor`、\(d\) 维共享 `core`、`CrossModalReader`、逐 token PSCO 和 Flow 条件 reader 已接入训练、推理与统计。当前 CPU 回归套件、B=1/g=1/g=4、新格式模型/memory 保存恢复及现有两进程 gloo DDP 测试已通过。GPU kernel、长序列、packing、真实数据、无泄漏的完整计算图审计、共享正迁移与生成质量仍需验证；集合级对齐/检索训练不包含在本次完成范围内。

**1. 共同 Z 是下游唯一内容接口，不是信息无损承诺。** 对模态 \(m\)，令前端及隐藏主干为 \(H_m=F_m(x)\)，Z 投影为 \(P_m\)（统称 \(P\)），共享关系核心为 \(G\)：

\[
Z=P(H_m)\in\mathbb R^{L_m\times d},\qquad \widetilde Z=G(Z),
\]

其中 \(G\) 的输入、输出均为共同 \(d\) 维连续状态。解码器、reader、JEPA/PSI 读取和 Flow 条件若遵守本接口，只能接收 \(Z\) 或其派生的 target/source/query 状态，以及位置、valid、时间 \(t\)、噪声、当前生成状态和随机路径所需 RNG 状态（若有）等非内容控制 \(\kappa\)。对确定性映射 \(D\)，输出写成 \(Y=D(\widetilde Z,\kappa)\)（target-query 形式则同时接收 target/source Z 状态）。因此相同 Z 与相同 \(\kappa\) 必得到相同的 \(\widetilde Z\) 和 \(Y\)；若 \(P(H_1)=P(H_2)\)，即使 \(H_1\ne H_2\)，遵守该接口的下游也不能区分二者。`SharedZBoundary.lean` 的 `same_z_same_decoded`、`frontend_hidden_invisible` 证明这一函数复合/同余结论。

这**不证明** \(P\) 单射、删除池化后信息无损、不同模态已经语义对齐、共享核心产生正迁移或新模态只需训练接口。有限 witness 取 \(H_1=(0,0)\)、\(H_2=(0,1)\)、\(P(h_1,h_2)=h_1\)，就有 \(H_1\ne H_2\) 而 \(P(H_1)=P(H_2)\)；`hidden_collision_witness` 防止把“对下游不可见”误写成“\(P\) 单射”。上述不可见性只适用于没有 \(H_m\) 旁路的下游分支；若辅助损失、skip connection、解码器或 Flow 仍直接读取 \(H_m\)，必须单独审计，不能被该定理覆盖。

**2. 逐位置共享 JEPA predictor 的长度边界。** 为避免与 Z 投影 \(P\) 混淆，将 JEPA predictor 记为 \(Q_\theta\)。若它对每个位置独立作用，则对任意 \(n\)，

\[
\widehat Z_{1:n}=Q_\theta(Z_{1:n}),\qquad
\widehat Z_\ell=q_\theta(Z_\ell,c_\ell),\quad \ell:\mathrm{Fin}\,n,
\]

其中同一 \(q_\theta\) 用于不同模态和不同 \(n\)，没有长度相关权重、reshape 成固定长度或隐式池化。`pointwise_predictor_length_independent` 证明：即使两个序列长度 \(n,m\) 不同，只要局部 \(Z_\ell\) 与控制相同，该位置的预测输出就相同。这**不覆盖**跨位置混合的 predictor，也不表示不同长度的整段输出相同、损失归一化相同或预测难度相同。

共享参数时，模态风险加权和的梯度按同一组参数相加；公式及 `sharedPredictor_gradient_sum` 见 [§2.2.16](dev.md#sec-2.2.16) 与 `SharedZAlgebra.lean`。该结论不证明梯度方向一致、不冲突、正迁移、更快收敛或任何训练收益；参数平均也不等于函数平均。

**3. target-query 长度、valid、空集合与无干净答案泄漏。** 去池化后的 reader 以 target query \(Z^q\in\mathbb R^{L_q\times d}\) 和 source token \(Z^s\in\mathbb R^{L_s\times d}\) 做交叉注意力，\(L_q\) 与 \(L_s\) 独立，不按物理下标建立图文位置对应。source valid 必须排除 pad；target/active valid 还须区分“非 pad”与“本次计入损失”，mask token 本身仍可有效。空 source 指没有有效 key：抽象 masked attention 的权重和 value 之和为零（A6）；真实 `CrossModalReader` 还在残差/MLP 后乘 `has_source`，使整个读取块对该 batch 行返回零。不能只把 SDPA 的 NaN 回退当作完整的空 source 语义，也不能读取非 Z 前端补洞。空 target 指没有有效 query/loss 位置，其损失贡献为零且不归一化除零；只有实现采用不依赖输入的显式零分支时，才能进一步断言当前输入梯度为零，\(L_q=0\) 时输出为空。全 pad 序列也不能被当成有效统计样本。

pad 隔离、内容序号、masked attention、SSM skip、空有效分母和跨模态读取的前提与定理见 [§2.2.14.22](dev.md#sec-2.2.14.22) 及 `EncoderPaddingInvariance.lean` 的 A1–A6；有效目标计数、不同位置类型、空集合为零、逐元素均值与 microbatch/DDP 口径见 `MaskedJepaLoss.lean`。这些定理是有限集合代数，不证明真实 SDPA kernel、完整 PyTorch 计算图或所有下游 valid 传播。无干净答案泄漏要求被预测的原始 target 标签不存在于该 query 的 source、mask 后输入、其他 Z 状态或控制旁路中；只改变已替换 target 标签时，确定性条件分支应保持相同。其标签替换与确定性编码核心见 [§2.2.16](dev.md#sec-2.2.16) 和 `SharedZAlgebra.lean` 的 `applyMask_independent_of_target_labels`、`deterministic_encoder_independent_of_masked_labels`。实际无泄漏仍需计算图审计和扰动测试；当前已有损失位置掩码、稀疏 CE、reader source pad/空集合回归，以及“固定 mask 后改变被替换位置原始标签不改变跨模态解码器输入 \(Z\)”的 CPU 测试。该测试只覆盖这一标签回灌旁路，不证明所有可能的干净答案路径均不存在；源模态置乱/移除的依赖性测试尚未完成，不能宣称跨模态条件分支确实依赖源模态。

<a id="sec-2.2.17-c49"></a>
**C49 路由表（2026-12-08 实现更正）。** reader 名称的第一个模态是 target/query，第二个是 source。图像目标的 cross-prediction 必须计算
\[
\widehat Z_I=Q_\theta\big(R_{I\leftarrow T}(Z_I^q,Z_T^s;\kappa_I)\big),\qquad
\mathcal L^X_I=\ell(\widehat Z_I,\operatorname{sg}(Z_I^t)),
\]
文本目标则为 \(\widehat Z_T=Q_\theta(R_{T\leftarrow I}(Z_T^q,Z_I^s;\kappa_T))\)。CE 与 cross-prediction 共用这一 target/source 方向，但 decoder/目标有效性集合可以不同。两个 reader 同构、 \(d\) 相同且 \(L_q\ne L_s\) 时形状检查不能发现互换；因此以 query/source 长度和模块身份回归固定路由，`CrossPredictionRouting.lean` 只证明该有限路由表及错误交换被拒绝。**2026-12-08 之前的 `cross_pred` 实现曾把两个 reader 互换**；其历史曲线、梯度归因和相关稳定性结论只代表旧路由，不代表修正后的条件预测。CE 候选矩阵、pooled 检索和 own/other/zero source 探针不经过这两行 cross-prediction 调用，不受该缺陷直接影响。路由正确不证明语义对应、梯度不冲突或训练收益。C49 的 100 步单臂中 CE/pooled 仍无跨窗口稳定改善；source16 的 shuffle−own cosine error 为图像≈−0.00004、文本≈+0.00018，而 zero−own≈+0.00380/+0.02419（15–16/16），只支持一般源存在性效应，不支持配对特异性。shuffle 同时改变样本、长度和 mask，不能把小差值解释为源信息为零。

**4. 逐 token PSCO：固定的是每位置跨扫描步的系数。** 对样本 \(i\) 的有效位置 \(\ell\)，令一次调用开始时 \(h_{i\ell}=H(z_{i\ell})\)，并由此得到该位置的 \(a_{i\ell},b_{i\ell}\)。在后续 \(k=0,\ldots,N-1\) 步中保持

\[
z_{i\ell}^{(0)}=z_{i\ell},\qquad
z_{i\ell}^{(k+1)}
=a_{i\ell}\odot z_{i\ell}^{(k)}+b_{i\ell},
\]

即 \(a_{i\ell},b_{i\ell}\) 可以随 token 位置变化，但**不随扫描步 \(k\) 变化**。`tokenwise_affine_coeff_fixed` 及辅助递推定理覆盖这一固定系数接口；它不要求所有位置共享同一组 \(a,b\)，也不证明任意状态依赖 \(h(z^{(k)})\) 仍可并行扫描。固定系数仿射复合可沿用 §3.7.3 的关联扫描；批量和 token 维可与扫描实现并行，但 token 行不是独立样本。

有效统计只收集非 pad 行，记其总数为 \(n_{\mathrm{tok}}\)。同一序列内的相邻 token、重复位置和相关帧通常不独立，所以 \(n_{\mathrm{tok}}\) 不是独立图像/文本样本数，也不能把展平后的行数直接当作跨样本离散度或负对数量。严格 \(B=1,g=1\) 时仍可有序列内 token 统计与前反向，但样本间方差、检索负对和集合级比较不可估计；梯度累积或窗口中的 token 行也不会自动变成独立样本。空有效位置不进入 PSCO 统计或均值。上述统计可计算不等于反塌缩健康，更不保证 W3/W3b 的训练稳定性。

**5. 成本口径。** 每样本 target-query 与 source 的 \(QK^\top\) 及注意力值组合的主项为 \(O(L_qL_sd)\)，另需计入 Q/K/V/输出投影、FFN、batch 因子和常数；若显式物化注意力矩阵，还有约 \(O(L_qL_s)\) 的每头存储，SDPA 等融合实现可能降低峰值显存。因此去池化的主要交互成本应由实际 \(L_q,L_s\) 与硬件测量，不能只引用节省的 pooled readout 参数，也不能把全部解码/Flow 成本概括为这一个主项。

<a id="sec-2.2.18"></a>
#### 2.2.18 样本级对比头与 B=1 队列反塌缩（P1 落地推导；新建配置默认启用 InfoNCE）

> **状态（2026-12-12）：新建配置按用户决定默认 `sample_contrast_weight=1.0`、`sample_contrast_loss="infonce"`、`sample_contrast_use_teacher_global=False`、FIFO 1024/min32；`sample_anticollapse_weight=0`、`sample_window_weight=0`，条件记忆仍关闭。** 旧 ckpt 缺少权重/路由字段时分别迁移为 `0.0`/`True`，保持历史行为；显式保存值不被覆盖。此前 300 步对照未证明内容 Z 对齐或反塌缩收益；**C208 的 100 步/B=1/g=4 验证确认损失与 FIFO 正常激活（退出 0、队列 400/1024、无 dead），但双窗口 pooled 直接检索、all-mask CE 与 source 均无稳定改善，final cross R² 仅小幅增加且 holdout 命中未增加，故不扩步、不扫参，默认化仍不是有效性结论。** 本节不证明语义对齐、检索泛化或收敛。

**1. 问题：token 行不是样本。** 当前 `token_spectral_weight` 的 gauss/escape/higher 作用在有效 token 行上。严格 \(B=1,g=4\) 时文本一个窗口约 47 行，而 \(d=256\)；完整 \(\Sigma=I\) 要求 \(n\ge d+1\)（`FiniteSampleGeometry.lean::isotropic_requires_dim_add_one`），不可达。gauss 因此停在 \(1-r/d\) 的地板，escape 对所有维同时推，rank-adaptive 只是 \(d/r\) 重标定。这不是权重问题，是统计单位问题。

本节把样本级统计定义为每条配对样本的 masked pooled Z：
\[
u_m(b)=\frac{1}{|V_m(b)|}\sum_{\ell\in V_m(b)} z_{m,\ell}(b),
\qquad m\in\{I,T\},
\]
全 pad 行不进入任何统计。\(u_m\) **只作为损失侧统计量**，不接回 decoder、reader 或生成路径，因此不恢复 §2.2.17 所禁止的 pooled 表征瓶颈。

**2. 样本级对比头。** 两个模态各有一个小投影头 \(g_m:\mathbb R^d\to\mathbb R^{d_p}\)，输出 L2 归一化：
\[
\hat q_m=\frac{g_m(u_m)}{\|g_m(u_m)\|},\qquad
\hat k_m=\operatorname{sg}\!\left(\frac{g_m(u'_m)}{\|g_m(u'_m)\|}\right),
\]
其中 \(u'\) 来自当前全局 batch 或 FIFO 队列，\(\operatorname{sg}\) 表示 stop-gradient。令 \(p(i)\) 为第 \(i\) 个 local query 在其全局 key 列表中的正确配对位置，\(s=1/\tau>0\)，\(K_T=|\mathcal B_T^{\rm cur}|+|\mathcal Q_T|\)。首版默认使用队列 InfoNCE：
\[
L_{\rm InfoNCE}=-\frac12\Bigg[
\frac{1}{n_I}\sum_{i=1}^{n_I}
\log\frac{\exp\!\left(s\,\hat q_{I,i}^\top \hat k_{T,p(i)}\right)}
{\sum_{j=1}^{K_T}\exp\!\left(s\,\hat q_{I,i}^\top \hat k_{T,j}\right)}
+
\frac{1}{n_T}\sum_{i=1}^{n_T}
\log\frac{\exp\!\left(s\,\hat q_{T,i}^\top \hat k_{I,p(i)}\right)}
{\sum_{j=1}^{K_I}\exp\!\left(s\,\hat q_{T,i}^\top \hat k_{I,j}\right)}
\Bigg].
\]
也可选 SigLIP 对称逐对形式
\[
L_{\rm SigLIP}=\frac12\Bigg[
\frac{1}{n_I K_T}\sum_{i,j}
\operatorname{softplus}\!\left(-y_{ij}\left(s\,\hat q_{I,i}^\top \hat k_{T,j}+b\right)\right)
+
\frac{1}{n_T K_I}\sum_{i,j}
\operatorname{softplus}\!\left(-y_{ij}\left(s\,\hat q_{T,i}^\top \hat k_{I,j}+b\right)\right)
\Bigg],
\]
其中 \(y_{ij}=+1\) 当且仅当二者配对。**默认选 InfoNCE 的关键原因**：softmax 对正 logit 的梯度量级为 \(O(1)\)；而 SigLIP 逐对平均后正样本梯度约为 \(O(1/K)\)，在 \(B=1\) 且队列 \(K=1024\) 时会被负样本稀释约 \(10^3\) 倍。SigLIP 的 pairwise sigmoid 不依赖全局 softmax、适合大 batch，但不解决单正样本 + 大队列的正梯度稀释；因此它只作为可选对照，不作为 B=1 默认。队列 \(\mathcal Q_m\) 是已提交 \(u_m\) 的 FIFO；当前全局 batch 与队列 key 全部 detach，只有当前 local query 带梯度。

**3. B=1 时队列如何工作。**
- 每个 optimizer step 结束时把该 step 的 \(g\) 个 microbatch 的 \(u_m\) 提交到队列；step 内队列冻结，损失用上一 step 末的队列。
- 严格 \(B=1,g=1\) 时每步只入队 1 行，队列仍可增长；\(K=1+M\)，只要 \(1+M\ge K_{\min}\) 对比损失就有负样本。
- DDP 下当前 key 用 `all_gather` 的 detached 行，local query 保留梯度；提交时所有 rank 按 rank-major 顺序入队同一组全局行，使各 rank 队列一致。当前实现不做跨 rank 的 query 梯度交换；DDP 只平均参数梯度。
- 队列是历史编码器输出的 replay，不是当前编码器分布的独立同分布样本。它解决“B=1 没有负样本/没有样本方差”，不提供无偏当前分布；与 M̄ 的 EMA 一样必须按 replay 统计解释。
- 队列 key 的投影每步用当前 \(g_m\) 重新计算，因此 head 与 key 空间一致；编码器特征仍是历史的。这个混合误差不做“当前分布精确”声明。

**4. 样本级反塌缩。** 设队列与当前全局 batch 合并为 \(U_m\in\mathbb R^{N_m\times d}\)，居中 \(\tilde U=U-\bar u\)，采用无偏样本统计
\[
v_j=\frac{1}{N-1}\sum_{i=1}^{N}\tilde U_{ij}^2,
\qquad
c_{jk}=\frac{1}{N-1}\sum_{i=1}^{N}\tilde U_{ij}\tilde U_{ik},
\]
\[
L_{\rm var}=\frac1d\sum_{j=1}^{d}
\left[\max\!\left(0,\gamma-\sqrt{v_j+\epsilon}\right)\right]^2,
\qquad
L_{\rm corr}=\frac1d\sum_{j\ne k}
\left(\frac{c_{jk}}{\sqrt{v_j+\epsilon}\sqrt{v_k+\epsilon}}\right)^2,
\]
\[
L_{\rm anti}=L_{\rm var}+\lambda_{\rm corr}L_{\rm corr}.
\]
零集是“每个坐标的样本标准差至少 \(\gamma\)（数值上 \(v_j+\epsilon\ge\gamma^2\)），且所有非对角样本相关为零”。常数 collapse（所有 \(u\) 相同）使 \(v_j=0\)，故 \(L_{\rm var}=\gamma^2>0\)，不是零损失解。完整零集要求样本协方差为满秩对角阵，因此只有 \(N\ge d+1\) 才可达（秩上界 \(N-1\)，复用 `FiniteSampleGeometry.lean`）；\(N<d+1\) 时是部分压力，不能写成反塌缩成功。**实现中 \(N<d+1\) 时相关项的有效权重置 0**，只保留 variance hinge：在不可达零集上强推非对角为零，可能把活跃子空间旋转/压到少数坐标，反而不利于后续扩展；\(N\ge d+1\) 后才启用相关项。

**为什么用相关而不是原始协方差。** 首次 300 步远程对照中，原始协方差惩罚在队列 replay 下被少数高方差/共模方向放大到 \(10^1\) 量级，`sample_anti` 中位约 \(5.96\times10^3\)，总损失被该项主导，JEPA loss 与 token std 反而塌缩。逐维尺度归一后 \(L_{\rm corr}\) 的每一项至多约为 1，零集在正方差下与协方差零集相同（`corr_eq_zero_iff`、`corrPenalty_eq_zero_iff`），不会因队列早期高尺度行产生数量级爆炸。该失败是首轮实现问题，不能作为“样本级反塌缩无效”的结论；修正后的 300 步对照另行报告。

**5. B=1 的梯度尺度。** 合并统计中当前行只占 \(1/N\)，若直接最小化 \(L_{\rm anti}\)，当前 batch 的梯度是 \(O(1/N)\)，在 \(N\gg n_{\rm cur}\) 时几乎不动。首版使用按当前行数归一化的目标
\[
\widetilde L_{\rm anti}=\frac{N}{n_{\rm cur}}L_{\rm anti},
\]
其中 \(n_{\rm cur}\) 是当前 local 有效配对数。该正因子不改变零集，只把当前行梯度放回与 local-batch 统计同量级；它不改变 \(O(1/N)\) 的统计估计噪声，也不证明收敛。\(n_{\rm cur}=0\) 时旁路。队列 \(N\ge2\) 才启用方差/协方差；\(N\ge d+1\) 时日志置 `sample_anti_full_rank=1`，否则为 0。

**5b. 当前 step 窗口：避免长队列掩盖即时塌缩。** 队列是历史 replay，若当前编码器突然把本 step 的样本都映到同一方向，旧队列行仍保有方差，单靠队列统计可能在若干 step 内看不出当前 collapse。因此同时维护同一 optimizer step 已执行 microbatch 的 pooled Z 前缀 \(W_m^{(t)}\)（历史行 detach、当前 microbatch 带梯度），复用同一个 \(L_{\rm anti}\)：
\[
L_{\rm win}=L_{\rm anti}(W_I^{(t)})+L_{\rm anti}(W_T^{(t)})\quad\text{（等权平均）}.
\]
\(g=4,B=1\) 时窗口只有 4 行，秩至多 3，不能作为 \(d\) 维满秩证书；它只检测当前窗口内的常数/方向塌缩，并阻止“所有当前样本一起换到一个新方向”的退化解。严格 \(g=1\) 时窗口恒为 1 行，`sample_window_weight` 应置 0，由队列承担；\(g\ge2\) 窗口才有定义。窗口是 rank-local，不跨 DDP rank 归并；队列负责长程分布，窗口负责即时检测。二者都按 \(N/n_{\rm cur}\) 正缩放，零集证明复用 `SampleQueueReg.lean`。

**6. 与 token 级机制的关系。** 样本级统计衡量“跨样本是否有差异”，token 级统计衡量“序列内 token 是否有差异”，二者不是替代关系。首版建议把 token gauss/escape/higher 降为弱辅助或关闭，把主反塌缩预算放到样本队列；若保留 token 级，应使用可达秩 \(r=\min(n_{\rm eff},d)\) 并明确其零集不可达，不能继续把 \(\Sigma=I\) 当作 token 级目标。对比头本身也提供 uniformity：队列负样本使错误配对 logit 下降，是 B=1 下最强的逐步反塌缩信号；`L_anti` 是慢速分布正则，不应被解释为逐步逃逸保证。

**首版配方（起始扫描点，不是已验证默认）**：0.3B/B=1/g=4 时，`sample_contrast_queue_size=1024`、`min_queue=32`、`proj_dim=128`、`temperature=0.07`、`bias=-10`；`sample_contrast_weight` 0.5–1.0，`sample_anticollapse_weight` 0.1–0.5，`sample_window_weight` 0.1–0.5，`var_gamma` 0.25–1.0，`cov_weight=1.0`，`sample_window_min_count=2`（`bias` 仅 SigLIP 使用）；`token_spectral_weight`、`escape_loss_weight`、`higher_order_weight` 先置 0 或弱辅助。\(d=256\) 时 \(N\ge257\) 约需 65 个 optimizer step（g=4），此前 queue/window anti 自动关闭协方差项、只保留 variance hinge，方向分离主要由 InfoNCE 队列负样本承担；\(d=768\) 时约需 193 步，100 步内 `sample_anti_full_rank` 仍为 0，必须按部分压力解释；\(d=1024\) 时默认 1024 队列不足以满秩，需把 `sample_contrast_queue_size` 提到至少 1025（建议 2048）。先跑 100–200 步，同时报告 CE32/source16 配对、pooled 检索、能量/PR/dead、`sample_anti_full_rank` 与队列长度；不因此翻转默认。样本级项首版不乘 PAC/课程门控；它们不属于 anchor/new 单模态损失，若要并入课程需另行推导门控语义。

**共享投影头对照（2026-12-10，未通过）。** P1 使用 image/text **独立**投影头；P0 冻结 SigLIP 基线使用**共享** MLP + InfoNCE，在同 1,200 样本当量（batch=4）达到 15.6%/18.75% 检索。共享头强制两模态经过同一映射，可能比独立头更利于把配对身份写入 Z；但共享头仍可能吸收对齐，不能只看头空间 cosine。首版对照：`sample_contrast_shared=1`、短 FIFO `queue_size=8`/`min_queue=2`、`sample_anticollapse_weight=sample_window_weight=0`、`sample_contrast_weight=1.0`；InfoNCE 代数、B=1 队列语义与零集沿用本节及 `PairedContrastive.lean`，共享头不改变损失代数，不新增 Lean 命题。100 步结果：`sample_contrast` 约 2.0（接近 8–12 键的均匀 floor），总 loss 末步 7.31；held-out cross \(R^2\) 0.0089/0.0052、direct G=4 own−other +0.0003，Z 探针不动。共享头也未把配对身份写入 Z；该对照不通过，默认 `sample_contrast_shared=False`。

**2026-12-10 远程 300 步对照（单 seed，默认不转）。** Flickr-only train/val、C66-LIF init、0.3B、B=1/g=4、300 optimizer steps：
- P0 冻结 SigLIP + MLP projection（同 1,200 样本当量，batch=4）held-out 32 样本检索 **15.6%/18.75%**；batch=64 为 65.6%/75.0%。数据/协议可学。
- JEPA control（无 sample 项）1/32、2/32，own−other +0.00167，image/text PR/d 32.5/6.29；init 为 1/32、1/32、37.17/7.38。
- `p1raw`（queue anti 原始协方差）1/32、1/32，PR 2.33/1.75；`sample_anti` 中位约 5.96e3，总损失被该项主导，JEPA/token std 塌缩。
- `p1corr`（相关归一）到 step194 `sample_anti` 仍约 1.4e4，总损失 4e3–5e3，停止，无最终 ckpt；相关项仍被队列历史/近死维数值放大。
- `p1win`（contrast + current-window anti，queue 只做负样本）2/32、1/32，own−other −0.00007，PR 9.13/2.01；CE32/source16 无跨窗口稳定正效应。
结论：300 步内 P1 未改善 JEPA 对齐，`p1win` 的 token PR 还低于 control；**sample pooled Z 的样本级统计不能自动保护 token 级几何**，queue anti 的 `N/n_cur` 尺度与历史 replay 数值不稳定。默认保持 0，不扫权重/不延长；详见 [实验报告](../experiments/2026-12-10_p1-sample-contrast/README.md)。该负结果只覆盖单 seed、300 步、该 init/数据/配方，不否定其他 sample 目标或更长训练。

**7. GPU/显存与三档。**
- 投影头每模态约 \(2dd_p+d_p^2\) 参数；\(d=256,d_p=128\) 时可忽略。
- 队列 \(2Md\) 个 fp32 标量；\(M=1024,d=256\) 约 2 MB，\(M=2048,d=768\) 约 12 MB。
- 反塌缩主项是 \(U^\top U\) 的 \(O(Nd^2)\) matmul 加逐元素操作，不做 `eigvalsh`；\(d=256,N=1024\) 约 67 MFLOP/step，\(d=768,N=2048\) 约 1.2 GFLOP/step，单卡 GPU 可接受，CPU tiny 也可跑。队列提交、投影和损失均 fp32；不新增逐样本 Python 循环。
- 小/中/大三档共用同一实现；队列容量、投影维和权重由 config 控制。

**8. Lean 核心命题（首版门禁）。**
- `Encoder/PairedContrastive.lean`（既有）覆盖 InfoNCE 的有限行损失非负、全 logit 相等时为 \(\log K\)、正确 logit 严格最大时更小及等点 ±1/2 导数；`Encoder/SampleSigLIP.lean` 覆盖可选 SigLIP 的 `pairLoss_nonneg`、`pairLoss_pos`、`hasDerivAt_pos/neg`、`deriv_pos_neg`、`deriv_neg_pos`、`equal_derivatives`。二者都只证明标量/有限行排序压力；不证明多负样本全局最优、编码器参数梯度非零或检索泛化。
- `AntiCollapse/SecondOrder/SampleQueueReg.lean`：`var_nonneg`、`var_eq_zero_iff_centered_zero`、`varHinge_nonneg`、`varHinge_eq_zero_iff`、`covPenalty_nonneg`、`covPenalty_eq_zero_iff`、`corr_eq_zero_iff`、`corrPenalty_nonneg`、`corrPenalty_eq_zero_iff`、`combined_zero_iff`、`combined_zero_cov_iff`、`constant_collapse_positive`、`var_two`、`cov_two`、`scaled_eq_zero_iff`。覆盖零集、\(N<d+1\) 的纯方差路径、尺度归一相关惩罚的零集、常数 collapse 正值、\(B=1\) + 一行历史（N=2）的闭式统计和正缩放不改变零集；不证明 \(N<d+1\) 的秩可达性、相关项上界、EMA/队列漂移、DDP autograd、优化器更新或训练收益。

**9. 明确不声称。**
- 不声称样本级对比头单独产生语义对齐；它只让“正确配对优于错误配对”成为可辨识目标。
- 不声称队列统计等于当前编码器分布；队列是 replay，可能含假负例与历史漂移。
- 不声称 \(L_{\rm anti}=0\) 可达到、训练会收敛到满秩、或该目标优于 JEPA/EMA 不对称性；JEPA/EMA 仍是主干，本节是补充的实例级信号。
- 不声称 token 级谱项应永久删除；在样本队列足够长之前，token 级仍可作弱辅助，但不能再把 \(n<d\) 的 gauss 地板当作健康证据。

**10. 源码映射。** `model/sample_contrast.py`（投影头、FIFO 队列、InfoNCE/SigLIP/VICReg 纯函数）、`training/losses.py`（`forward_losses` 接线与日志）、`training/train.py`（optimizer step 后 `commit_sample_queue`）、`model/config.py`（默认 0 字段）。

<a id="sec-2.2.19"></a>
#### 2.2.19 教师锚定的跨模态 Gram 对齐（TGA，默认关闭）

> **状态（2026-12-10）：本节是实现推导；代码接入后默认关闭，不改变现有训练配方。** `teacher_cross_gram_weight=0`；是否转为默认必须另有 B=1/g=4、真实数据、held-out 跨模态检索与 token 几何证据。本节不证明语义对齐、检索泛化或收敛。

**1. 诊断动机：同模态身份在，跨模态身份不在。** 只读探针 `dev/probe_teacher_ridge.py` 在 C66-LIF/0.3B 的 control s300 checkpoint 上取 Flickr eval 流 512 条配对样本（train/val/holdout=307/102/103），把 clean pooled Z 的 `frontend/head/final` 三层分别用岭回归映射到冻结 SigLIP2 pooler 教师，并做 held-out 检索。结果（单 checkpoint、单切分，只作诊断）：

- 同模态：image final 的 \(R^2=0.279\)、top-1 \(=87.4\%\)（103 个候选）；text final 的 \(R^2=0.309\)、top-1 \(=58.3\%\)。frontend/head 同量级。说明教师身份在 JEPA 共享 Z 中**线性可解码**。
- 跨模态：image Z \(\to\) teacher text 的 \(R^2\approx0.011\)、top-1 \(=1/103\)（随机水平）；text Z \(\to\) teacher image 同样约随机；JEPA 自身 image/text pooled Z 的 final 跨模态 top-1 也约 \(1/103\)。
- 教师自身：同一 holdout 的 SigLIP 原生跨模态 top-1 为 \(14.6\%/10.7\%\)；按连续窗口 \(G=4\) 计，教师 top-1 为 \(64\%/49\%\)（随机 \(25\%\)），而 JEPA final 的 \(G=4\) 为 \(28\%/29\%\)。

因此当前问题不是“共享 Z 没有身份”，而是**身份按模态分居**：同模态教师身份保留，配对的另一模态身份在 Z 中几乎不可线性解码，直接跨模态几何也接近随机。该探针不证明因果，也不证明 reader/decoder 完全未使用图像源；它只把“跨模态线性身份缺失”与“完全无表征”区分开。现有 §3.2 的“对齐是双向重建副产品”在这一预算下没有发生，故需要一个**只作用于损失侧、B=1 有定义、不新增 pooled 读出瓶颈**的锚定项。

**2. 定义。** 取同一 optimizer step 的当前窗口 \(W\)（\(g\) 个 microbatch，\(B=1\) 时最多 \(G=g\) 条配对样本；历史 microbatch 的行 detach，当前块保留梯度）。记
\[
u_i^I=\frac{1}{|V_i^I|}\sum_{\ell\in V_i^I}z_{i,\ell}^I,\qquad
u_i^T=\frac{1}{|V_i^T|}\sum_{\ell\in V_i^T}z_{i,\ell}^T,
\]
为 §2.2.18 同款 masked pooled Z；全 pad 序列不进入窗口。教师为冻结 SigLIP2 pooler
\[
t_i^I=\operatorname{Pooler}_I(I_i),\qquad t_i^T=\operatorname{Pooler}_T(T_i),
\]
始终 stop-gradient。记 \(\bar x=x/\max(\|x\|_2,\epsilon)\)，定义学生/教师跨模态 Gram
\[
S^U_{ij}=\bar u_i^{I\top}\bar u_j^T,\qquad
S^T_{ij}=\bar t_i^{I\top}\bar t_j^T,\qquad i,j\in W,
\]
以及
\[
L_{\rm TGA}=\frac{1}{G^2}\sum_{i,j}\left(S^U_{ij}-S^T_{ij}\right)^2. \tag{TGA1}
\]
教师 Gram 是固定目标，因此不存在 §2.2.18 中“队列是历史编码器 replay”的漂移问题；学生 Gram 仍在当前编码器上计算。历史学生行 detach，只有当前块的行/列得到梯度；窗口在每个 optimizer step 开始清空，不进入 M̄、EMA、optimizer 或 checkpoint。该损失只读 pooled Z，不把 pooled 向量接回 reader/decoder/生成路径，因此不恢复 §2.2.17 所禁止的 pooled 表征瓶颈。

**3. 有限代数性质（对应 Lean）。**
- **非负与零集。** \(L_{\rm TGA}\ge0\)，且 \(L_{\rm TGA}=0\) 当且仅当窗口内所有 \(S^U_{ij}=S^T_{ij}\)。这是矩阵层面的零集，不是“训练会到达”的结论。
- **常数塌缩不是零损失解。** 若学生窗口所有行归一化后相同，则 \(S^U_{ij}=1\) 对所有 \(i,j\) 成立，于是
\[
L_{\rm TGA}=\frac{1}{G^2}\sum_{i,j}\left(1-S^T_{ij}\right)^2.
\]
只要教师 Gram 不是全 1 矩阵（例如存在 \(i\ne j\) 使 \(\bar t_i^{I\top}\bar t_j^T\ne1\)），该值严格为正。故与 §2.2.18 的样本级 VICReg 不同，TGA 的零集本身排斥“所有样本映到同一方向”的退化解；但它是零集性质，不证明优化器一定离开常数点，也不证明 token 行不塌缩。
- **教师 margin 迁移。** 令
\[
\delta=\min_i\left(S^T_{ii}-\max_{j\ne i}S^T_{ij}\right).
\]
若 \(\max_{i,j}|S^U_{ij}-S^T_{ij}|\le\epsilon\) 且 \(2\epsilon<\delta\)，则对每个 \(i\) 与 \(j\ne i\) 有 \(S^U_{ij}<S^U_{ii}\)，即学生 i2t top-1 与教师 top-1 一致；t2i 同理。这是有限候选集上的**扰动检索界**：它只说明“学生 Gram 足够接近教师 Gram 且教师有 margin”时 top-1 不翻转，不说明训练能达到该 \(\epsilon\)，也不说明教师 top-1 在语义上正确。
- **B=1 边界。** \(B=1,g=1\) 时 \(G=1\)，TGA 退化为 \((S^U_{11}-S^T_{11})^2\)，没有 off-diagonal 排序压力，必须精确旁路；\(B=1,g=4\) 时 \(G\le4\)，最多 \(G^2=16\) 个条目、12 个非对角项，窗口是 rank-local 且相邻样本可能相关，不能把 \(G=4\) 当作独立同分布样本量或满秩证据。严格 \(g=1\) 不是该机制的目标场景，先由队列/更长窗口另行推导。
- **教师质量边界。** 上述 \(G=4\) 教师 top-1 只有 \(64\%/49\%\)，意味着约 \(36\%/51\%\) 的窗口教师自身 top-1 错误；TGA 会把这些错误排序也当作目标。margin 界只对 \(\delta>2\epsilon\) 的窗口成立，不能把“学生匹配教师”写成“学生语义正确”。首版必须同时记录教师窗口 top-1、学生窗口 top-1 与 held-out 检索；若教师窗口接近随机，应优先扩大教师候选/改进目标，而不是把平坦的 TGA 损失解释为机制失败。

**4. 与既有配对目标的区别。** §2.2.14.19 的 paired contrast 是行级 InfoNCE，paired HSIC 是核依赖统计；二者都不直接约束完整的跨模态相似度矩阵。TGA 直接回归 \(S^U\) 到 \(S^T\)，因此有上述逐条目 margin 界，且不需要独立投影头——投影头可能把对齐吸收到头部而不改变共享 Z。TGA 仍是**辅助锚定**，不是硬对齐证明；共享 Z 是否真正共用坐标系由 held-out 跨模态检索与 reader/decoder 的使用情况判定。

**5. 首版配方与实验门禁。** 默认 `teacher_cross_gram_weight=0`、`teacher_cross_gram_min_pairs=2`、`teacher_cross_gram_eps=1e-6`；开启时要求 `image_frontend=siglip2`、`text_frontend=siglip2_text` 且两个塔冻结，否则 fail-closed。首个 0.3B/B=1/g=4/Flickr-only/100 步单 seed 臂从 C66-LIF init 开始，保持 control 配方（`sample_*` 仍 0，`token_spectral/escape/higher_order/pooled_mean_pr=0`），只加 `teacher_cross_gram_weight`（先 0.1）。验收同时报告：
- 教师/学生 \(G=4\) 窗口 top-1 与 own−other；
- `dev/probe_teacher_ridge.py` 的 self/cross \(R^2\) 与 held-out top-1（至少 final，最好 frontend/head/final）；
- 32 样本 pooled 检索、CE32 skip0/skip32 valid/novalid、source16；
- token std/PR、dead、`loss` 各分项与 grad norm。
只有在跨模态 held-out top-1 与 direct JEPA cross 同时提高、且 token 几何不退化时，才延长到 200/300 步或扫描权重；否则不扫参、不扩大 B、不把教师错误排序当作对齐收益。该计划是单 seed 的机制筛查，不做显著性推断。

**6. Lean 核心命题。** `Encoder/TeacherGramAlign.lean` 计划验证：`gramLoss_nonneg`、`gramLoss_eq_zero_iff`、`gramLoss_one`（\(G=1\) 无负样本）、`collapsed_gram_loss_eq_zero_iff`、`collapsed_gram_loss_pos`、`top1_of_margin`。只覆盖有限实矩阵的代数、零集、常数塌缩正值与 margin 迁移；不证明向量归一化的全部实现、编码器 Jacobian、参数梯度非零、假负例语义、DDP、优化器更新、收敛或语义泛化。

**7. 2026-12-10 远程 100 步对照（未通过，默认仍 0）。** 同 C66-LIF init、Flickr-only、0.3B、B=1/g=4、seed42，control 与 `teacher_cross_gram_weight=0.1`/`10.0` 各 100 步；同一 512 样本教师岭回归探针（train/val/holdout=307/102/103）：
- TGA 训练窗口损失从 step1 约 0.013 降到 step100 约 0.001（w=0.1）或 0.000（w=10），总 loss 与 control 同量级（末步约 5.0）；说明训练窗口的 \(4\times4\) Gram 已被拟合。
- 但 held-out 跨模态 `image Z -> teacher text` 的 \(R^2\) 仍约 0.009–0.010、top-1 约 \(1/103\)；text \(\to\) image 约 0.008/0.006；JEPA direct final \(G=4\) top-1 为 26–29%（control 25–27%），own−other 没有提高，w=10 甚至更低。
- 同模态 self \(R^2\)/top-1 与 control 基本不变（image 0.277/87%、text 0.31–0.32/57–60%）。
解释：\(G=4\) 只有 16 个条目，学生可以用很低维的子空间/窗口内配置去拟合教师 Gram，而不必让共享 Z 获得可迁移的跨模态身份；训练窗口 Gram 匹配不等于 held-out 线性身份。该结果否定当前 G=4、100 步、w=0.1/10 的 TGA 配方，不否定更大候选集、per-sample 教师目标或更长训练。默认保持 0，不继续扫 TGA 权重或延长。下一步候选见 §2.2.20 的 per-sample 跨模态教师蒸馏。

**8. 明确不声称。**
- 不声称教师 pooler 是语义真值；它只是一个冻结的、可检索性尚可的软目标。
- 不声称匹配教师 Gram 会超过教师自身的 held-out 检索上限；教师错误会被学生继承。
- 不声称 \(G=4\) 的窗口统计是独立样本估计，也不声称 TGA 单独解决 token 级塌缩；token 级几何仍需现有谱/方差项或另行推导。
- 不声称 TGA 优于 §2.2.18 的样本队列或 paired contrast；它只是针对“跨模态线性身份缺失”诊断的最小损失侧候选。

<a id="sec-2.2.20"></a>
#### 2.2.20 逐样本跨模态教师蒸馏（CPD，默认关闭）

> **状态（2026-12-10）：推导 + 实现候选；默认关闭；100 步未通过。** TGA 的 G=4 窗口 Gram 失败说明“窗口内相似度矩阵”可以被低维捷径拟合；本节改为逐样本、另一模态教师 pooler 的稠密回归目标。`cross_pool_distill_weight=0`；未中心化主要学教师均值，中心化 100 步 loss 约 0.97–0.99 且岭回归探针 cross-target 不动；适配器路线暂停止，不转默认。

**1. 动机。** §2.2.19 的 TGA 在 100 步内把训练窗口 \(4\times4\) Gram 拟合到接近零，但 held-out 跨模态 \(R^2\)/top-1 没有提高。原因是 \(G=4\) 只有 16 个标量约束，学生用一个很低维的子空间就能在窗口内复现教师 Gram，而不必让共享 Z 获得可迁移的配对身份。CPD 改为**每条样本一个 \(D\) 维教师目标**：若 \(A u_i^I\) 要接近 \(t_i^T\)，则 \(u_i^I\) 必须实际携带该样本的教师文本身份；低维窗口捷径无法同时拟合大量不同目标。

**2. 定义。** 学生 pooled Z 与教师 pooler 同 §2.2.18/§2.2.19：
\[
u_i^I=\operatorname{Mean}_{V_i^I}z_i^I,\qquad
u_i^T=\operatorname{Mean}_{V_i^T}z_i^T,\qquad
t_i^I=\operatorname{Pooler}_I(I_i),\qquad
t_i^T=\operatorname{Pooler}_T(T_i),
\]
教师始终 stop-gradient；\(\bar x=x/\max(\|x\|_2,\epsilon)\)。两个无 bias 线性适配器
\[
A_{I\to T}\in\mathbb R^{D_T\times d},\qquad
A_{T\to I}\in\mathbb R^{D_I\times d},
\]
只用于损失侧，不接回 reader/decoder/生成路径。逐样本余弦损失
\[
L_{\rm CPD}=\frac12\Bigg[
\frac1n\sum_{i=1}^n\left(1-\cos(A_{I\to T}\bar u_i^I,\bar t_i^T)\right)
+
\frac1n\sum_{i=1}^n\left(1-\cos(A_{T\to I}\bar u_i^T,\bar t_i^I)\right)
\Bigg]. \tag{CPD1}
\]
全 pad 序列不进入 \(n\)；\(B=1\) 时 \(n=1\)，损失逐样本有定义，不依赖 batch/queue/负样本。适配器与教师目标都不改变 §2.2.17 的解码/读取路径。

**3. 性质与边界。**
- **非负与零集。** 每项 \(1-\cos\ge0\)；单项为零当且仅当适配器输出与教师目标正向共线（\(\cos=1\)）。因此 \(L_{\rm CPD}=0\) 当且仅当每条有效样本的适配输出都精确指向另一模态教师方向。这是一个**表示层面的零集**，不说明优化器能达到，也不说明教师方向语义正确。
- **常数塌缩不在零集。** 若所有 \(u_i^I\) 相同，则 \(A_{I\to T}u_i^I\) 相同；若教师文本目标不是全部同向，平均余弦不可能全为 1，故 \(L_{\rm CPD}>0\)。这排除了“所有样本映到同一方向”的零损失解，但不阻止适配器学习一个与 \(Z\) 无关的常数输出：该输出对多样目标仍有正损失，优化会推它使用 \(Z\)；这仍是零集/目标性质，不是训练动力学定理。
- **逐样本目标不可由 G=4 捷径满足。** 若存在线性 \(A\) 使 \(A\bar u_i=\bar t_i\) 对所有 \(i\) 成立，则教师目标的线性张成维数不超过 \(\operatorname{rank}(A|_{\operatorname{span}\{u_i\}})\le\dim\operatorname{span}\{u_i\}\)。当 \(n\gg d\) 且教师目标张成高维子空间时，低维窗口配置无法同时拟合所有样本。这是线性代数观察，不是“CPD 一定泛化”的定理；适配器容量、优化和教师噪声仍决定实际结果。
- **教师 margin 迁移。** 若适配学生向量 \(x_i=A\bar u_i^I\) 与 \(\bar t_i^T\) 的 L2 距离不超过 \(\epsilon\)，教师对候选 \(j\) 的相似度 margin 为 \(\delta=\min_i(S^T_{ii}-\max_{j\ne i}S^T_{ij})\)，且 \(2\epsilon<\delta\)，则学生 i2t top-1 与教师一致；t2i 对称。证明用单位向量下 \(|\langle x_i,\bar t_j\rangle-\langle \bar t_i,\bar t_j\rangle|\le\|x_i-\bar t_i\|\)。该界只覆盖教师候选集与教师 top-1，不证明教师语义正确、训练能达到 \(\epsilon\) 或 held-out 泛化。
- **不可约误差。** 图像不能决定 caption 的全部措辞，文本也不能决定图像的全部细节；\(\cos=1\) 通常不可达。CPD 是软目标，不是精确重建。必须同时记录 **paired-teacher cosine** 与 **batch-mean-teacher cosine**：若前者不高于后者，适配器只是学到了教师均值，不构成样本身份证据。
- **适配器可能吸收对齐。** CPD 的适配器是线性层，可能在训练集上记忆目标而不改变 \(Z\) 的线性身份。`dev/probe_teacher_ridge.py` 从 \(Z\) 重新拟合 ridge 到教师，不经过适配器；只有该探针的 cross-target \(R^2\)/top-1 提高，才能说明共享 Z 本身获得了可迁移身份。适配器 cosine 提高而探针不动的结果必须判为“适配器吸收”，不能写成 Z 对齐成功。

**3b. 2026-12-10 未中心化 100 步负结果与 CPD-C。** 首个 CPD 臂（w=0.1、100 步、同 control 配方）把 `cross_pool_distill` 从 1.010 降到 0.258（平均 cosine 约 0.74），总 loss 与 control 同量级；但同一教师岭回归探针的 cross-target \(R^2\) 仍约 0.009–0.010、top-1 约 \(1/103\)，direct JEPA final \(G=4\) 约 25–28%，与 control 无差异。检查发现探针的 **raw cosine** 即使在 control 也高达 0.93/0.76，但 \(R^2\) 只有约 0.01：教师 pooler 有很强的共模均值方向，未中心化的余弦损失主要被这个均值满足，适配器不需要学习样本 i 的身份。这是“适配器吸收均值”的负结果，不是 CPD 目标无效的结论。

**CPD-C（中心化）**：在归一化前减去冻结的运行均值
\[
\tilde u_i^m=u_i^m-\bar u^m,\qquad
\tilde t_i^m=t_i^m-\bar t^m,
\]
其中 \(\bar u^m,\bar t^m\) 是 detach 的 EMA 运行均值；损失仍为 CPD1，只把 \(\bar u_i^m,\bar t_i^m\) 替换为 \(\tilde u_i^m,\tilde t_i^m\)。实现复用 `native_pool_residual` 已有的 `np_z_mean_{image,text}` 与 `np_teacher_mean_{image,text}` 缓冲区（§2.2.16-c43），不新增 checkpoint schema；因此 CPD 中心化要求 `native_pool_residual_weight>0`，否则 fail-closed。\(B=1\) 无法用 batch 均值，运行均值是唯一可估计的共模估计；首步均值为零（未中心化），之后按 EMA 更新。零集变为“适配的中心化学生方向对齐中心化教师方向”；常数学生输出不再能靠均值降低损失。边界：EMA 均值有滞后，分布漂移时会留下残余均值；两个均值缓冲区与 native pool 残差共享，CPD 不是独立机制；运行均值只用于损失侧，不接回 reader/decoder。下一步先跑 CPD-C 100 步（w=0.1，`native_pool_residual_weight=0.05`），仍以不经过适配器的岭回归探针 cross-target \(R^2\)/top-1 为准；若仍不动，应停止损失侧适配器路线，转向“冻结/固定教师投影”或直接约束共享 Z 的配对几何，而不是继续加适配器容量或权重。

**C229 no-mask 教师协议扩展与 100 步结果（2026-12-12，未通过）。** 当 `native_pool_text_last_nomask=True` 且已捕获 `text_last_nomask` 时，CPD 的文本目标改用该固定强教师；图像目标、两个线性适配器、逐样本余弦和 B=1 定义不变。由于 CPD-C 的均值是教师坐标的一部分，此时不能复用旧 valid-mask 文本教师均值 `np_teacher_mean_text`：实现新增独立 `cpd_text_nomask_teacher_mean`，每个 optimizer step 按有效行数累计 detach 教师向量并提交一次 EMA，bf16 checkpoint 仍以 fp32 保存；旧 ckpt 缺省允许从零开始，普通 CPD 与未开启 no-mask 的路径不变。该改动只修正目标坐标和中心化一致性，不新增收敛、泛化、语义或小 batch 稳定性定理；C228 的强教师可读性是经验动机，不是 CPD 训练收益证据。p0h init-from、B=1/g=4、100 步、seed42 的 base/CPD=0.1 双臂均完成，但独立 ridge 的 image final/pre-Z→文本 top1 为 24.3%/25.2%（两臂相同），text→image 约 5.8–6.3%，full512 direct pooled 为 0/0.39%；CPD 诊断损失约 1.006→0.935–0.937，未转化为共享 Z 增益。故不转默认、不扫权、不延长；init-from 重置优化器/M̄/课程且只测第一窗口，不能外推到严格 resume、其他初始化或更长训练。

**CPD-C 100 步结果（2026-12-10，未通过）。** w=0.1、B=1/g=4、同 control 配方：`cross_pool_distill` 从 0.994 仅降到 0.986，总 loss 末步约 5.16；岭回归探针 cross-target \(R^2\) 为 0.0098/0.0068、top-1 1.9%/1.0%，direct JEPA final \(G=4\) 为 24%/25%、own−other 约 0.0013，与 control 无实质差异。说明在 100 步/当前 LR 下，逐样本高维中心化教师目标没有给共享 Z 足够强的可学习梯度；适配器路线暂停止，不扫权重/不延长。下一候选是固定教师记忆中检索蒸馏（TMRD）或 reader/decoder 侧强制使用共享 Z 的架构改动，需另行推导与审批。

**4. B=1 与成本。** CPD 是逐样本损失，严格 \(B=1,g=1\) 也有定义且不依赖负样本；这是它相对 TGA/队列的主要优势。每个 microbatch 只需两次线性映射与余弦，参数量 \(d(D_I+D_T)\)（\(d=256,D=768\) 约 0.39M），GPU 上是小 matmul；无队列、无历史 replay、无 `N/n_cur` 缩放。DDP 只按普通逐样本损失平均梯度，不做跨 rank 统计。适配器必须进入 checkpoint；旧 checkpoint 缺少 `cross_pool_distill.*` 时按“新模块缺失”处理，不允许静默用随机适配器恢复旧 run。

**5. 首版配方与实验门禁。** 默认 `cross_pool_distill_weight=0`、`cross_pool_distill_eps=1e-6`；开启时要求 `image_frontend=siglip2`、`text_frontend=siglip2_text` 且两塔冻结，否则 fail-closed。首个 0.3B/B=1/g=4/Flickr-only/100 步单 seed 臂从 C66-LIF init 开始，保持 control 配方（`sample_*`、TGA、token_spectral/escape/higher_order/pooled_mean_pr 均为 0），只加 `cross_pool_distill_weight=0.1`。验收：
- 教师岭回归探针的 cross-target \(R^2\)/top-1（关键）与 self \(R^2\)/top-1；
- JEPA direct final \(G=2/4/8/16\) 跨模态 top-1 与 own−other；
- 32 样本 pooled 检索、CE32 skip0/skip32 valid/novalid、source16；
- token std/PR/dead、总 loss 分项、grad norm、适配器 paired/mean teacher cosine。
只有在 **cross-target 探针与 direct JEPA cross 同时提高**、且 token 几何不退化时，才延长到 200/300 步或扫描权重；若只有适配器 cosine 提高而探针不动，停止并判定适配器吸收；若探针提高但 direct cross 不动，说明“可线性解码但未共用坐标系”，下一步应另推共享适配器/配对余弦，而不是直接加大权重。单 seed，不做显著性推断。

**6. Lean 核心命题。** `Encoder/CrossPoolDistill.lean` 计划验证：单位向量下 \(1-\langle x,y\rangle=\|x-y\|^2/2\)；余弦损失非负、为零 iff 正向共线；由 \(\|x-y\|\le\epsilon\) 与 \(\|z\|=1\) 得 \(|\langle x,z\rangle-\langle y,z\rangle|\le\epsilon\)；再复用 §2.2.19 的 margin 迁移得到 top-1 一致。只覆盖有限维实内积空间的代数与检索界；不证明适配器可达零损失、教师语义、优化收敛或 held-out 泛化。

**7. 明确不声称。**
- 不声称 CPD 单独产生硬对齐或 token 级对应；它只把“样本 i 的图像 Z 线性包含其配对文本教师方向”变成可优化目标。
- 不声称适配器 cosine 提高等于共享 Z 对齐；必须由不经过适配器的岭回归探针判定。
- 不声称教师 pooler 是语义真值或超过教师自身检索上限；教师噪声会被蒸馏。
- 不声称 B=1 下 100 步即可收敛或泛化；单 seed、短程、Flickr-only 只作机制筛查。

<a id="sec-2.2.21"></a>
#### 2.2.21 冻结教师记忆检索蒸馏（TMRD，默认关闭）

> **状态（2026-12-10）：推导 + 实现候选；默认关闭；100 步未通过。** §2.2.19 的 G=4 Gram 可被低维窗口捷径满足，§2.2.20 的可训练适配器又会吸收均值或在 100 步内学不动。本节改为**无适配器、冻结教师记忆、长候选集**：当前 student query 对记忆键的相似度 profile 匹配当前 teacher query 对同一记忆键的相似度 profile。教师特征固定，学生记忆键 detach 且带滞后；B=1 逐样本有定义。100 步 w=0.05 把 profile loss 从 6.05 降到 1.37，但 held-out cross 仍约 0.009/0.005、direct cross 仍随机；默认保持 0，不扫权重。

**1. 记忆。** 维护容量 \(M\)（首版 64）的 FIFO
\[
\mathcal M=\{(\bar u_j^I,\bar u_j^T,\bar t_j^I,\bar t_j^T)\}_{j=1}^{m},\qquad m\le M,
\]
其中 \(u\) 是 detached 的学生 pooled Z，\(t\) 是冻结 SigLIP2 pooler；每个 optimizer step 末入队该 step 的 \(g\) 条配对行。记忆中的学生键是历史编码器输出，教师键固定；这不是当前分布的无偏样本，也不跨 DDP rank 归并。当前 microbatch 的配对键不依赖记忆，直接带梯度加入 profile，保证当前 image/text Z 都能得到梯度。

**2. 损失。** 对当前样本 \(i\)，取键集
\[
\mathcal K_T=\{u_i^T\}\cup\{u_j^T:(u_j^T,\cdot)\in\mathcal M\},
\qquad
\mathcal K_T^{\rm teach}=\{t_i^T\}\cup\{t_j^T:(t_j^T,\cdot)\in\mathcal M\},
\]
图像 query 的 student/teacher 相似度 profile 为
\[
s^U_j=\cos(\bar u_i^I,\bar k_j),\qquad
s^T_j=\cos(\bar t_i^I,\bar t_j^{\rm teach}),\qquad j\in\mathcal K_T.
\]
文本 query 对图像键对称。对每个 profile 先减去自身均值
\[
\tilde s_j=s_j-\frac1K\sum_k s_k,
\]
再定义相对 profile 误差
\[
L_i^{I\to T}=
\frac{\frac1K\sum_j(\tilde s^U_j-\tilde s^T_j)^2}
{\frac1K\sum_j(\tilde s^T_j)^2+\epsilon},
\qquad
L_{\rm TMRD}=\frac12\left(L_i^{I\to T}+L_i^{T\to I}\right). \tag{TMRD1}
\]
分母是 detached 的教师 profile 结构能量；若它低于 `teacher_memory_min_energy` 或记忆小于 `teacher_memory_min_size`，该样本精确旁路并标记 invalid，避免在教师 profile 近似常数时放大噪声。当前 query 与当前配对键保留梯度；记忆键 detach。该损失只读 pooled Z，不接回 reader/decoder/生成路径。

**3. 性质与边界。**
- **非负与零集。** 每项平方和非负；在教师能量非零时，\(L_i=0\) 当且仅当 \(\tilde s^U=\tilde s^T\)，即学生 profile 与教师 profile 只差一个常数平移（检索排序不变）。它不是“学生向量等于教师向量”的零集，而是**成对相似度 profile 的零集**；后者正是检索所需的几何。
- **常数塌缩。** 若当前学生 query 与键都塌缩成同一方向，则 \(\tilde s^U_j=0\)；只要教师 profile 不是常数，\(L_i>0\)。当前配对键带梯度，因此模型不能只靠“冻结历史键”维持塌缩；但若历史学生键已全部塌缩，当前 query 无法单独恢复 profile，损失会推当前 query/键但仍受历史质量限制。这是滞后记忆的边界，不是收敛保证。
- **检索 margin 迁移。** 若 \(\max_j|\tilde s^U_j-\tilde s^T_j|\le\epsilon\)，教师 profile 在键集上的 top-1 margin 为 \(\delta=\min_i(\tilde s^T_{ii}-\max_{j\ne i}\tilde s^T_{ij})>2\epsilon\)，则学生 top-1 与教师一致。这里 \(i\) 是当前配对键在键集中的位置；教师 profile 的 top-1 未必是配对键（教师自身也不完美），所以该界只说明“学生跟随教师排序”，不说明教师排序语义正确。
- **教师质量随 M 下降。** 连续窗口 \(G=4\) 的教师 top-1 为 64%/49%，\(G=16\) 为 32%/29%，103 候选为 14.6%/10.7%；M=64 的教师 top-1 会更低。TMRD 使用的是**软 profile**而不是硬 top-1，低 top-1 不等于无信息；但教师噪声会被蒸馏，必须同时记录 teacher/student profile top-1 与 energy。
- **无适配器吸收。** 损失直接作用于 student query 与键，不经过可训练投影；因此不会出现 §2.2.20 的适配器均值吸收。学生记忆键仍是历史编码器输出，存在滞后/漂移；当前键带梯度提供即时信号。首版 M=64、g=4，约 16 步填满；`min_size=8` 前旁路。
- **B=1 与 DDP。** B=1 时每个 microbatch 一个 query，键集来自当前配对键 + 历史记忆；不需要 batch 内负样本。DDP 下记忆 rank-local，不跨 rank gather；普通逐样本损失按 DDP 平均梯度。记忆是模型 buffer，随 checkpoint 保存/恢复；旧 checkpoint 缺少记忆时按空记忆恢复，不从其他 rank 伪造。
- **与队列反塌缩的区别。** §2.2.18 的 FIFO 存学生 pooled Z 并做样本级方差/相关；TMRD 的记忆存**配对的学生键 + 冻结教师特征**，目标是教师相似度 profile，不计算样本协方差，也不乘 \(N/n_{\rm cur}\)。二者可同时关闭/开启，但首版不叠加。

**4. 首版配方与实验门禁。** 默认 `teacher_memory_distill_weight=0`、`teacher_memory_capacity=64`、`teacher_memory_min_size=8`、`teacher_memory_min_energy=1e-4`、`teacher_memory_eps=1e-6`；开启时要求 SigLIP2 双塔冻结（教师捕获）且 `native_pool_residual_weight>0`（复用教师捕获路径）。首个 0.3B/B=1/g=4/Flickr-only/100 步单 seed 臂保持 control 配方（TGA/CPD/sample 项均 0），只加 `teacher_memory_distill_weight=0.1`。验收：
- 不经过任何适配器的教师岭回归探针 cross-target \(R^2\)/top-1（关键）与 direct JEPA \(G=2/4/8/16\)；
- 32 样本 pooled 检索、CE32/source16；
- token std/PR/dead、总 loss 分项、grad norm；
- `teacher_memory_size`、teacher/student profile top-1、profile energy、`valid` 比例。
只有在 cross-target 与 direct cross 同时提高、且 token 几何不退化时，才延长到 200/300 步或扫权重；若 teacher profile 本身接近常数（energy 低/valid 比例低），先解决教师目标质量，不把平坦损失写成机制失败。

**5. Lean 核心命题。** `Encoder/TeacherMemoryDistill.lean` 计划验证：profile 相对误差的非负、零集（\(\tilde s^U=\tilde s^T\)）、常数学生 profile 在非常数教师 profile 下严格正、教师 profile margin 到学生 top-1 的迁移；复用 `TeacherGramAlign.gramLoss`/`top1_of_margin` 的有限和与 margin 代数。只覆盖有限 profile 的代数与检索界；不证明记忆漂移、教师语义、优化收敛、DDP 或 held-out 泛化。

**5b. 2026-12-10 远程 100 步结果（未通过）。** M=64、min_size=8、w=0.05、B=1/g=4、同 control 配方：`teacher_memory_distill` 从 6.05 降到 1.37，总 loss 末步 5.08；但岭回归探针 cross-target \(R^2\) 为 0.0089/0.0051、top-1 1.0%/1.0%，direct JEPA final \(G=4\) 为 30%/27%、own−other 仅 +0.0003；self image \(R^2=0.285\)/top1 91.3%、text 0.330/58.3% 略高于 control，但跨模态仍随机。profile 目标被部分拟合，没有转化为共享 Z 的可迁移跨模态身份。默认保持 0，不扫权重/不延长；结合 §2.2.18 的共享投影头对照，损失侧候选（TGA/CPD/TMRD/shared head）已连续未通过，下一步应转向 reader/decoder 侧强制使用共享 Z 或重新审视主损失/架构，而不是继续加 pooled 辅助项。

**6. 明确不声称。**
- 不声称 TMRD 能超过教师 profile 的检索上限；教师噪声会被蒸馏。
- 不声称历史学生键等于当前分布；记忆是滞后 replay，可能含旧编码器方向。
- 不声称 B=1 下 100 步即可收敛或泛化；单 seed/Flickr-only 只作机制筛查。
- 不声称 TMRD 优于 §2.2.18/§2.2.19/§2.2.20；它是“无适配器 + 长候选集”的最小对照，若仍不动应转向 reader/decoder 侧架构改动。

<a id="sec-2.2.22"></a>
#### 2.2.22 EMA target-key 队列对比（P1-EMA，默认关闭）

> **状态（2026-12-11）：推导 + 实现候选；默认 `online`，`target` 仅实验。** §2.2.18 的 P1 队列 key 来自**在线** pooled Z，历史行是旧编码器输出；§2.2.20/§2.2.21 又显示可训练适配器会吸收、教师记忆 profile 也未转化为 Z 身份。本节按“MoCo key 用 EMA target”的最小改动，把队列 key 换成 `image_target`/`text_target` 的 pooled Z，online query 仍由同一投影头映射，正 key 是当前样本的配对 target Z。

**1. 定义。** 对配对样本 \(i\)，online pooled 查询
\[
q_i^I=g(u_i^I),\qquad q_i^T=g(u_i^T),
\]
其中 \(g\) 是共享或分模态的小投影头（`sample_contrast_shared` 控制）。target key
\[
k_j^I=\operatorname{sg}\!\left(g(\bar t_j^I)\right),\qquad
k_j^T=\operatorname{sg}\!\left(g(\bar t_j^T)\right),
\]
其中 \(t\) 是 EMA target encoder 的 masked pooled Z，\(\operatorname{sg}\) 为 stop-gradient；当前全局 batch 的 target 行与 FIFO 队列中的历史 target 行共同构成 key 列表。损失仍是 §2.2.18 的对称 InfoNCE：
\[
L_{\rm EMA}=-\frac12\left[
\frac1{n_I}\sum_i\log\frac{\exp(s\,\hat q_i^{I\top}\hat k_{p(i)}^T)}
{\sum_j\exp(s\,\hat q_i^{I\top}\hat k_j^T)}
+
\frac1{n_T}\sum_i\log\frac{\exp(s\,\hat q_i^{T\top}\hat k_{p(i)}^I)}
{\sum_j\exp(s\,\hat q_i^{T\top}\hat k_j^I)}
\right], \tag{EMA1}
\]
\(s=1/\tau\)，\(p(i)\) 是当前样本在 key 列表中的配对位置。队列在 optimizer step 末提交 **target** pooled 行，不是 online 行；因此历史 key 是 EMA 编码器输出，不是旧在线编码器输出。

**2. 与 P1 的区别。**
- P1 的 key 是 online pooled Z 的 detach 历史；编码器每步更新后，旧 key 与当前 query 的编码器版本不一致，且 queue anti 的 \(N/n_{\rm cur}\) 尺度曾到 \(10^3\)–\(10^4\)。
- P1-EMA 的 key 来自 EMA target；target 更新慢、stop-gradient，key 与 query 的表示差距由 EMA 控制，而不是由在线编码器的步长直接决定。队列只提供负样本，不做样本级方差/相关，因此没有 \(N/n_{\rm cur}\) 乘子。
- target key 本身仍可能缺少跨模态身份；本节只测试“稳定 key + 队列负样本”是否足以让 online query 学到配对身份，不声称 target 是语义真值。

**3. 性质与边界。**
- InfoNCE 的有限行代数、非负、全相等时 \(\log K\)、正确 logit 最大时更小与 \(G=2\) 导数已由 `PairedContrastive.lean` 覆盖；本节不新增损失代数，因此不新增 Lean 命题。target/EMA 的语义、队列漂移和泛化不在 Lean 覆盖内。
- \(B=1,g=4\) 时当前 key 只有 \(g\) 行，队列补足负样本；`min_queue` 前精确旁路。队列是 target replay，不是当前 target 分布的无偏样本；EMA 滞后会让 key 落后于 online query，慢更新是特性也是偏差。
- **投影头仍可能吸收**：共享头强制同一映射，但头空间可分不等于 Z 可分；验收必须用不经过头的岭回归探针 cross-target \(R^2\)/top-1 与 direct JEPA cross，不能只看头空间 loss/cosine。
- **切换 key source 不能 resume 混用**：队列 buffer 不编码“online/target”来源；从 `online` 切到 `target`（或反向）必须新开 run 或清空队列，不得在旧队列上继续。当前实现不在 checkpoint 中写来源标志，属于已知恢复边界；首版实验从 init 新开，不 resume。
- DDP 下当前 target key 用 `all_gather` 的 detached 行，local query 保留梯度；队列 rank-local，不跨 rank 归并；普通 DDP 只平均参数梯度。

**4. 首版配方与实验门禁。** 默认 `sample_contrast_key_source="online"`；实验臂 `target` + `sample_contrast_shared=1`、`queue_size=256`、`min_queue=32`、`temperature=0.07`、`weight=1.0`、`sample_anticollapse_weight=sample_window_weight=0`。0.3B/B=1/g=4/Flickr-only/100 步单 seed，同 control 配方；验收：
- 不经过投影头的岭回归探针 cross-target \(R^2\)/top-1（关键）与 direct JEPA \(G=2/4/8/16\)；
- 32 样本 pooled 检索；
- `sample_contrast` loss、队列长度、pos/neg logit、token std/PR、总 loss 分项与 grad norm。
只有 cross-target 与 direct cross 同时提高、且 token 几何不退化，才延长到 200/300 步或扫温度/队列；若头空间 loss 下降而 Z 探针不动，判为头吸收，停止该路线。

**5. 明确不声称。**
- 不声称 EMA target key 一定比 online key 好；它只消除了“旧在线编码器 key”这一混杂因素。
- 不声称 target key 有跨模态身份或语义正确；target 与 online 共享同一架构缺陷。
- 不声称 100 步/B=1/g=4 足以训练 0.3B 图文对齐；单 seed/Flickr-only 只作机制筛查。
- 不声称 InfoNCE 单独保证反塌缩；queue 提供 uniformity，但 token 级几何仍需另行验收。

<a id="sec-2.2.23"></a>
#### 2.2.23 线性等距前端投影（诊断候选，默认 mlp）

> **状态（2026-12-11）：实现为 `frontend_proj_kind=linear_iso`，默认 `mlp`。** 只读探针在 C66-LIF init 上看到同模态教师身份保留（image \(R^2\approx0.28\)、text \(\approx0.32\)），但跨模态仅 \(R^2\approx0.006\)、top1 约 \(1/103\)，而教师原生跨模态 top1 为 \(14.6\%/10.7\%\)。这说明**进入共享 core 之前的随机前端投影**已经把教师原生跨模态 Gram 破坏；§2.2.22 的 EMA key 和 §2.2.20/§2.2.21 的适配器都在这个已破坏的表示上工作。

**1. 定义。** SigLIP image/text teacher 维度均为 \(D=768\)，前端投影到 \(H=1024\)。把原两层 GELU MLP 换成冻结线性映射
\[
W\in\mathbb R^{H\times D},\qquad W^\top W=I_D,
\]
并对 image/text 使用**同一个** \(W\)（`share_frontend_proj=1` + `frontend_proj_kind=linear_iso`）。\(W\) 由固定 seed 的 QR 生成，列正交，不参与训练（C18 冻结前端）。

**2. 保内积性质。** 对任意 \(x,y\in\mathbb R^D\)，
\[
\langle Wx,Wy\rangle=x^\top W^\top W y=\langle x,y\rangle,\qquad
\|Wx\|=\|x\|.
\]
因此教师跨模态 Gram
\[
G^T_{ij}=\langle t_i^I,t_j^T\rangle
\]
经过同一 \(W\) 后**逐条目精确保持**：\(\langle Wt_i^I,Wt_j^T\rangle=G^T_{ij}\)。同模态 Gram 也保持。与随机 MLP 或两个独立随机投影不同，这一步不再引入相对旋转/非线性扭曲；它只改变坐标，不改教师相似度。Lean `IsometricProjection.lean` 验证线性等距保内积/保范数。

**3. 边界。** 保内积只覆盖**前端投影**。共享 core、head、reader/decoder 都不是等距映射；它们仍可把已对齐的输入 Gram 扭曲回模态分离。因此即使 step1 的教师 Gram 在 core 输入处保持，final Z 的跨模态探针仍可能不动。该实验的作用是**隔离前端**：若 step1 的 final 跨模态 R²/top1 明显高于 control init，说明前端是主要破坏点；若仍约 0.006/1%，说明 core/目标/reader 才是瓶颈。教师原生跨模态 top1 只有 14.6%/10.7%，所以即使完美保持，上限也不高；不声称该投影能产生硬对齐或语义泛化。

**4. 实验门禁。** `isoproj` 臂：`--share-frontend-proj 1 --frontend-proj-kind linear_iso`，保持 control 配方，0.3B/B=1/g=4/Flickr-only/100 步单 seed。先跑 1 步并做岭回归探针，记录 frontend/head/final 的 self/cross R²/top1 与 direct JEPA cross；若 step1 没有提高，停止 100 步长跑并判定 core/目标/reader 是瓶颈；若 step1 提高，再跑 100 步看训练是否保持。验收仍以不经过任何适配器的探针为准，不以训练 loss 单独判断。

**5. 明确不声称。**
- 不声称线性等距前端足以实现对齐；它只消除前端随机投影这一混杂因素。
- 不声称 QR 的数值正交在 bf16 下逐位成立；实现用 fp64 生成、fp32 保存，正交误差需实测。
- 不声称教师 pooler 是语义真值；教师上限和噪声仍在。
- 不声称该改动应转默认；默认仍是 `mlp`，只有跨模态探针与 direct cross 同时改善才考虑。

<a id="sec-2.2.24"></a>
#### 2.2.24 JEPA 目标的 LN 后 L1/L2（V-JEPA 式，默认 cosine）

> **状态（2026-12-11）：实现为 `jepa_loss_kind=ln_l1|ln_l2`，默认 `cosine`。** 本节只改 JEPA 预测目标，不改 predictor/encoder 结构；用于检验“尺度自由方向”和 cosine 目标是否是 token 几何/对齐的混杂因素。

**1. 定义。** 对 predictor 输出 \(p\) 与 stop-gradient target \(t\)，逐 token 沿最后一维做无仿射 LayerNorm：
\[
\hat p=\operatorname{LN}(p),\qquad \hat t=\operatorname{LN}(t),
\]
\[
L_{\rm LN\text{-}L1}=\frac{1}{|V|}\sum_{\ell\in V}\frac1d\sum_{j=1}^d|\hat p_{\ell j}-\hat t_{\ell j}|,
\qquad
L_{\rm LN\text{-}L2}=\frac{1}{|V|}\sum_{\ell\in V}\frac1d\sum_{j=1}^d(\hat p_{\ell j}-\hat t_{\ell j})^2.
\]
LN 只沿特征维、逐 token，不使用 batch 统计；\(B=1\) 有定义。target 始终 detach。

**2. 性质与边界。**
- 非负；L1/L2 为零当且仅当该 token 的 \(\hat p=\hat t\)。LN 去掉了每个 token 的均值/尺度，保留了归一化后的方向与相对坐标；它让尺度不再是自由方向，但不直接约束跨模态对齐、token 秩或协方差。
- LN 的零集是“归一化后的 token 相等”，不是“原始 token 相等”；原始尺度/均值被显式忽略。若下游 reader/decoder 依赖尺度，LN 目标可能改变其使用方式，需要实验。
- L1 对异常坐标的梯度有界（符号），L2 对大误差更敏感；两者都不保证反塌缩。token 级谱/方差项仍需单独验收。
- 该改动不改变“对齐是重建副产品”的架构主张；它只是把 JEPA 目标的尺度自由度去掉，可能与 cosine 目标产生不同的 token 几何。若 cross 探针仍不动，不能把失败归因于 LN/L1。

**3. 实验门禁。** `lnl1` 臂：`--jepa-loss-kind ln_l1`，保持 control 配方，0.3B/B=1/g=4/Flickr-only/100 步单 seed。验收：岭回归 self/cross、direct JEPA cross、token std/PR/dead、总 loss 分项。只有 cross/direct 改善且 token 几何不退化，才考虑延长或转默认；否则保持 cosine。

**4. Lean。** `JepaTarget.lean` 计划验证有限维 L1/L2 的非负与零集（逐 token）；LN 的实现、cosine 对比、参数梯度和训练收益不在覆盖内。

**5. 明确不声称。**
- 不声称 LN+L1 能产生跨模态对齐或反塌缩。
- 不声称 V-JEPA 式目标在本架构/数据上更优；它只是清单中的一个对照。
- 不声称 LN 后的 token 仍保留原始语义尺度；尺度被显式移除。

<a id="sec-2.2.25"></a>
#### 2.2.25 线性源 reader：均值瓶颈诊断（`cross_txt_reader=linear`，默认 attention）

> **状态（2026-12-11）：实现为 opt-in 诊断，默认 `attention`；Lean 已过；100 步 B=1/g=4 未通过。** 此前的损失/目标/前端/去锚实验都保留 `txt_from_img` 的 query→source attention。本节把 `txt_from_img` 换成“source token 掩码均值 → 单层线性 → query 残差”的瓶颈，用来隔离 **reader 侧**是否是跨模态身份无法进入 Z 的原因。它不新增损失、不改变 `img_from_txt`、decoder、共享 core 或 JEPA 目标。

**1. 定义。** 文本 query \(q\in\mathbb R^{B\times L_q\times d}\)，图像 source \(s\in\mathbb R^{B\times N\times d}\)，有效掩码 \(m\in\{0,1\}^{B\times N}\)：
\[
\mu_b=\frac{\sum_{j=1}^{N}m_{bj}s_{bj}}{\max(1,\sum_{j=1}^{N}m_{bj})},\qquad
x_b=q_b+\mathrm{LN}\!\left(W\mu_b+{\bf 1}\right),
\]
其中 \(W\in\mathbb R^{d\times d}\) 为唯一可训练源投影，\(\mathrm{LN}\) 为无仿射 LayerNorm（实现中带默认仿射参数），整行无有效 source 时 \(x_b=0\)，`q_valid=False` 的位置也置零。`source_valid=False` 的位置不进入均值。\(B=1/g=1\) 有定义；没有 batch 统计、队列或跨 step 状态。

**2. 结构性质（Lean `LinearSourceReader.lean`）。**
- **置换不变**：\(\mu\) 对 source token 置换不变，因而 reader 输出对 source 顺序不变。
- **消息只经均值**：若两组 source 的掩码均值相等，则对任意线性 \(W\) 消息相同；存在两个**不同**的 `Fin 2` source（如 \([1,-1]\) 与 \([-1,1]\)）具有相同均值与相同消息。因此线性 reader 原则上无法恢复仅由 token 顺序/排列携带的信息，实验只能检验“均值级”跨模态身份是否足以驱动文本解码。
- **范数界**：\(\|\mu\|\le \frac1N\sum_j\|s_j\|\)；source 幅度只线性进入消息，随后由 LN 定标。该界只覆盖均值，不覆盖完整编码器或梯度稳定性。

**3. 功能类边界。** attention reader 的每条消息是 query 相关的 source 值凸组合，
\[
h(q,s)=\sum_j \alpha_j(q,s)\,v(s_j),
\]
其函数类严格包含“与 query 无关的 source 均值 + 固定线性映射”这一子类；线性 reader 不是 attention reader 的等价重参数化，而是一个**有意收窄的瓶颈**。因此：
- 若跨模态身份缺口来自 reader 可以用 token 级路由“绕开”均值/全局共享结构，线性瓶颈应迫使编码器把可解码身份放进均值 Z，cross 探针应改善；
- 若 cross 探针仍不动，则不能把缺口归因于 reader 路由；应转向共享 core/目标的模态分离或 decoder 侧。

**4. 与探针口径的关系。** `probe_teacher_ridge.py` 的 self/cross 岭回归只读 **pooled Z**，不经过 reader；因此探针是独立于 reader 选择的验收通道。`cross_txt` 训练 loss 通过 `txt_from_img` 重建文本，在线性 reader 下强制“图像均值 Z → 文本 token”通路；它下降本身不证明 Z 对齐，只有探针的 cross R²/top1 与 direct JEPA own−other 才算证据。

**5. 边界与不声称。**
- 只替换 `txt_from_img`，`img_from_txt` 仍是 attention，方向不对称；不能据此声称双向 reader 都受限或都不受限。
- 线性瓶颈会移除文本 decoder 可用的 token 级 source 结构，`cross_txt` loss 可能因表达能力下降而升高，这与 Z 对齐无关；不得用训练 loss 单独判断机制成败。
- 均值池化不区分“同一均值由不同 token 组成”，因此该诊断对依赖空间/词序的跨模态身份偏保守；阴性结果不能否定 token 级对齐方法，阳性结果也不能证明语义泛化。
- 不声称线性 reader 应转默认；默认仍是 `attention`，只有探针与 direct cross 同时改善才考虑后续。

**6. Lean。** `LinearSourceReader.lean` 验证：求和的置换不变、均值置换不变、均值相等 ⇒ 消息相等、均值范数界，以及存在两个不同 source 具有相同消息（非单射边界）。不验证：LayerNorm 仿射参数、\(W\) 的可学习性与优化可达性、attention 对照、梯度稳定性或检索收益。

**7. 实验门禁。** `linearreader` 臂：`--cross-txt-reader linear --cross-txt-q-adapter none`，其余保持 control 配方（0.3B/B=1/g=4/Flickr-only/100 步单 seed）。先跑 1 步确认可前向/反向与 ckpt 恢复，再做 100 步；记录 step1 与 step100 的 self/cross R²/top1、direct JEPA own−other、token 几何与训练 loss 分项。只有 cross 探针或 direct own−other 改善且 self 不退化，才考虑延长或转默认；否则停止该方向，不再叠加同类损失项。

**8. 100 步结果（负）。** 训练轨迹几乎与 control 重合：step100 total 5.00（control 5.04），`cross_txt` 5.41→4.40（control 5.11→4.50），`recon_txt` 5.09→4.83（4.84）。探针 image final self 0.278/90.3%、cross 0.0093/top1 1.9%–4.9%；text final self 0.312/56.3%、cross 0.0076/top1 1.0%–4.9%；direct final G=4 26%/27%、own−other +0.0013；与 control（cross 0.0096/0.0079、direct 25%/27%、own−other +0.0019）无实质差异。结论：当前 attention reader 在该配方下已近似均值读取，reader 函数类不是跨模态身份的逃逸口；`cross_txt` 可由语言先验/位置/均值外观拟合，缺少实例判别压力。该负结果只覆盖单 seed、100 步、该 init/数据/配方；不否定 instance-level 对比目标。

<a id="sec-2.2.26"></a>
#### 2.2.26 target-key 队列上的共模中心化 + VICReg 反塌缩（P1+P2 完成版，默认关闭）

> **状态（2026-12-11）：已接线、默认关闭；Lean 复用 `SampleQueueReg.lean`；100 步头空间成功、Z 探针未通过。** §2.2.22 的 EMA target-key 臂在 100 步后 `sample_contrast≈3.1`，接近 32 键均匀 floor \(\ln 32\approx3.47\)，说明共享投影头把 query/key 压成近似常数。§2.2.18 的在线 anti 在该臂被置 0，所以 P2 的反塌缩从未在 target-key 路径上验证。本节只补这一块，不改 key 来源、队列长度、温度或 InfoNCE 形式。

**1. 定义。** 设共享头 \(P:\mathbb R^d\to\mathbb R^m\)，当前配对 pooled Z 为 \(z_i,z_t\)，队列保存历史 **target** pooled Z \(\{z_q\}_{q=1}^{K}\)。对每个模态 \(m\in\{I,T\}\)：
\[
u=P(z),\qquad \bar u=\frac1K\sum_{q=1}^{K}P(z_q)\ \text{(detach)},\qquad
\tilde u=u-\bar u,\qquad v=\frac{\tilde u}{\max(\|\tilde u\|,\epsilon)}.
\]
InfoNCE 仍作用在 \(v\) 上（target-key 队列、温度 \(\tau\)、当前正 key）。反塌缩作用在**中心化后的未归一化投影** \(\tilde u\) 的队列行 + 当前行上：
\[
\hat\sigma_j^2=\frac{1}{N-1}\sum_{r=1}^{N}(\tilde u_{rj}-\bar{\tilde u}_j)^2,\qquad
L_v=\frac1m\sum_{j=1}^m\big[\gamma-\sqrt{\hat\sigma_j^2+\epsilon}\big]_+^2,
\]
\[
\hat\rho_{jk}=\frac{\hat C_{jk}}{\hat\sigma_j\hat\sigma_k+\epsilon},\qquad
L_c=\frac1m\sum_{j\ne k}\hat\rho_{jk}^2,\qquad
L_{\rm anti}=L_v+\beta L_c.
\]
队列行全部 detach，只有当前行带梯度；\(N=K+N_{\rm cur}\)，\(B=1\) 时 \(N_{\rm cur}=1\)。

**2. 性质（Lean `SampleQueueReg.lean`）。** \(L_v,L_c\ge0\)；\(L_v=0\iff\forall j,\ \gamma\le\hat\sigma_j\)；\(\beta>0\) 时 \(L_{\rm anti}=0\iff\) 所有维方差达标且所有非对角协方差为零。常数投影 \(\tilde u\equiv c\) 有 \(\hat\sigma_j=0\)，故 \(L_v=\gamma^2>0\)：head 常数塌缩被严格惩罚。`combined_zero_iff`、`constant_collapse_positive`、\(N=2\) 闭式与正缩放不改变零集均已形式化。Lean 不覆盖中心化、队列漂移、autograd、优化器更新或训练收益。

**3. 为什么必须在归一化之前、且必须中心化。**
- 对单位向量 \(v\)，逐维方差满足 \(\sum_j \operatorname{Var}(v_j)\le \mathbb E\|v\|^2=1\)，故平均每维方差 \(\le 1/m\)。若把 \(\gamma=1\) 的 variance hinge 直接加在归一化输出上，零集在数学上不可达；标准做法是把 VICReg 放在归一化前的投影上，InfoNCE 再消费归一化方向。
- VICReg 的方差/协方差对平移不变，**不能**去掉共模。若 \(u=\mu+r\) 且 \(\|\mu\|\gg\|r\|\)，则 \(v\approx\mu/\|\mu\|\)，即使逐维方差达标，所有样本方向仍几乎相同，InfoNCE 的 softmax 仍均匀、梯度消失。用队列均值 \(\bar u\) 先去共模，才使 \(v\) 反映样本特异残差；这也是 §2.2.18 P1 所说的“共模必须靠投影/中心化/队列去掉”。
- 中心化使用队列均值而非当前 batch 均值：\(B=1\) 时当前 batch 均值等于样本自身，会退化为 \(v=0\)；队列均值是跨 step 的共模估计，detach 后不引入自指。若某个样本恰好等于队列均值，\(\tilde u=0\) 归一化后无方向、对比梯度为零，这是中心化方案的已知边界，需由队列漂移/其他样本的对比梯度间接带动。

**4. 尺度边界。** `queue_vicreg` 的 `N/n_cur` 正缩放是为“当前窗口”设计的：窗口行都来自当前 step，只有局部块带梯度，缩放后局部梯度等于全窗口梯度。target-key 队列的行是**历史** target 投影，分布随 EMA/训练漂移，不能当作当前样本；因此本节固定 `use_scale=False`（scale=1）。代价是 \(B=1\) 时当前行只获得 \(1/N\) 量级的 anti 梯度，可能弱于 InfoNCE；这是保守选择，权重 \(\beta\) 是唯一放大旋钮，不恢复旧的 \(N/n_{\rm cur}\) 以避免 §2.2.18 记录的尺度不稳定。该选择不证明收敛或最优。

**5. 可估计边界。** \(K\ge2\) 时方差有定义；协方差零集只有在 \(N\ge m+1\) 时可达，否则 `queue_vicreg` 自动令 \(\beta_{\rm eff}=0\)，只保留 variance hinge。默认 \(K=256,m=128\) 满足 \(N\ge m+1\)。队列未达到 `min_queue` 时 contrast 与 anti 都旁路，零损失连接到当前 query，不产生伪反塌缩信号。DDP 下队列是 rank-local，不跨 rank 归并；本节的统计量不乘 `world_size`。

**6. 与 contrast 的交互。** contrast 提供实例判别（正样本靠近、负样本分离），anti 只保证投影不塌缩、维度不被少数方向支配；anti 不能替代对齐，可能会把方差推向与对比无关的方向。因此验收仍以不经过头的 pooled Z 探针为准，不以 `sample_contrast` 或头空间 cosine 单独判断。若 anti 让 contrast 降到 floor 以下但探针不动，只说明头空间可分、Z 未对齐。

**7. 明确不声称。**
- 不声称中心化 + VICReg 能产生跨模态对齐；它只修复头塌缩这一已观测失败模式。
- 不声称队列均值是当前分布均值；EMA 漂移下它是有偏估计。
- 不声称 \(\gamma=1,\beta=0.04\) 是最优超参；首轮只验证机制是否工作。
- 不声称该目标在 \(B>1\)、DDP 或长训练下等价；单 seed、100 步、0.3B 的结论只覆盖该配方。

**8. 实验门禁。** `emacenteranti` 臂：
`--sample-contrast-weight 1.0 --sample-contrast-loss infonce --sample-contrast-proj-dim 128 --sample-contrast-shared 1 --sample-contrast-key-source target --sample-contrast-queue-size 256 --sample-contrast-min-queue 32 --sample-contrast-temperature 0.07 --sample-contrast-center 1 --sample-contrast-anti-weight 1.0 --sample-contrast-anti-gamma 1.0 --sample-contrast-anti-cov-weight 0.04 --sample-contrast-anti-min-count 32`，其余 control 配方，0.3B/B=1/g=4/Flickr-only/100 步单 seed。先 1 步 smoke，再 100 步；记录 `sample_contrast` 是否低于 \(\ln 32\)、pos−neg logit 间隔、anti var/corr/scale、cross 探针与 direct own−other。只有 contrast 离开 floor 且探针改善，才考虑延长；否则停止该方向。

**9. 100 步结果（头空间成功、Z 探针未通过）。** 头空间：`sample_contrast` 在 step9（队列首次满 32）为 5.09，step25–100 在 2.41–3.01 间波动，低于 257 键 floor \(\ln257=5.55\)；step100 pos logit 8.12、neg −1.31，正负间隔约 9.4。中心化范数 image/text 从 2.23/1.83 升到 4.39/3.72，说明共模存在且被移除；anti var≈0.82、corr≈35（cov 权重 0.04 未压住相关）；step9 首次激活 grad_norm≈89.9（裁剪到 1.0），总 loss 10.48（control 5.04）。Z 探针：image final self 0.291/89.3%、cross 0.0105/top1 1.9%；text final self 0.326/58.3%、cross 0.0051/top1 1.9%–6.8%；direct final G=4 25%/26%、own−other +0.0007；与 control/EMA 同水平。结论：中心化+anti 修复了头空间塌缩，但 2 层 MLP 头可以非线性吸收配对匹配，pooled Z 的线性/余弦几何仍未被对齐。该结果只覆盖单 seed、100 步、MLP 头与 \(\gamma=1,\beta=0.04\)；不否定线性/恒等头或更长训练。

<a id="sec-2.2.27"></a>
#### 2.2.27 线性对比头（`sample_contrast_head_kind=linear`，默认 mlp）

> **状态（2026-12-11）：已接线、默认 `mlp`；Lean `LinearContrastHead.lean` 已过；100 步仅文本 cross 弱升、未通过。** §2.2.26 在头空间取得了明确的实例判别（contrast 2.82、pos−neg≈9.4），但 pooled Z 探针不动。MLP 头可以非线性地把配对样本映射到一起，同时让 Z 的预像保持模态分离；本节去掉这个容量，检验“实例分离能否只靠 Z 的线性几何完成”。

**1. 定义。** 把共享投影头 \(P\) 换成无 bias 线性映射
\[
W\in\mathbb R^{m\times d},\qquad u=Wz,
\]
其余不变：队列 target 投影均值 \(\bar u\) 中心化、L2 归一化后做 InfoNCE；VICReg anti 仍在中心化前的 \(u\) 上（§2.2.26）。\(W\) 与两个模态共享，\(B=1\) 有定义；参数量从 MLP 的 \(dm+m^2\)（另加 bias）降到 \(dm\)。

**2. 动机。** §2.2.26 的失败模式不是“头塌缩”，而是“头空间可分、Z 空间不可分”。2 层 GELU MLP 可以学习一个非线性匹配函数，使同一配对的 \((z_I,z_T)\) 在头空间靠近，而不要求 \(z_I,z_T\) 在 Z 中线性/余弦对齐；探针只读 Z，因此看不到头空间的学习。线性头把特征限制为 \(Wz\)，配对分离只能来自 Z 在 \(W\) 行空间上的线性投影。

**3. 核边界（Lean `LinearContrastHead.lean`）。** 线性头输出只依赖 \(Wz\)：若 \(Wz_1=Wz_2\)，则头特征相同，中心化不改变这一点；当 \(\ker W\neq\{0\}\) 时存在不同的 \(Z\) 给出相同头特征。因此线性头对齐的是**商空间** \(Z/\ker W\)，不保证整个 Z 对齐；\(\ker W\) 方向仍可携带模态特异信息。探针必须单独检验被对齐子空间是否承载教师身份：
- 若 probe cross/direct 改善，说明对比压力落在了教师相关方向；
- 若头空间仍可分而 probe 不动，说明实例判别只用了与教师身份正交的子空间，线性头也不是充分条件。

**4. 反塌缩与秩。** 线性头可退化为低秩映射（所有样本投影到同一方向）；§2.2.26 的 VICReg anti 仍在投影上，防止方差/协方差退化。零集要求逐维方差达标且非对角协方差为零；这使投影特征的协方差（\(N\ge m+1\) 时）为对角正定，是特征满秩的必要条件，但不证明 Z 的秩、教师可读性或对齐。\(K\ge m+1\) 才启用相关项；\(B=1\) 由队列提供样本。

**5. 明确不声称。**
- 不声称线性头能产生跨模态对齐或语义泛化；它只排除 MLP 的非线性吸收。
- 不声称 \(\ker W\) 方向不重要；教师身份可能部分位于核空间，探针会漏掉或低估。
- 不声称线性头优于 MLP 头；它是在“头空间成功、Z 未对齐”证据下的最小结构约束。
- 不声称当前温度、队列长度、anti 权重最优；首轮只验证机制是否把压力传回 Z。

**6. 实验门禁。** `linearhead` 臂 = §2.2.26 的 `emacenteranti` + `--sample-contrast-head-kind linear`，其余 control 配方，0.3B/B=1/g=4/Flickr-only/100 步单 seed。先 1 步 smoke，再 100 步；记录 contrast 是否低于 floor、pos−neg 间隔、anti var/corr、self/cross 探针与 direct own−other。只有 contrast 离开 floor 且 probe cross/direct 改善，才考虑延长；若 contrast 无法离开 floor（线性头容量不足）或 probe 仍不动，停止该方向并转 P0 单模态阶梯。

**7. 100 步结果（仅文本 cross 弱升，未通过）。** 线性头仍能实例可分：contrast 在 step9 为 5.21，step25–100 在 2.49–3.05 间波动；step100 pos/neg logit 7.88/−0.86；中心化范数 image/text 升到 9.13/10.11；anti 1.93（var 0.64、corr 27.4）；总 loss 9.88；step9 首次激活 grad_norm≈74.4（裁剪 1.0）。探针：image final self 0.294/88.3%、cross 0.0108/top1 1.9%–2.9%；text final self 0.324/58.3%、cross 0.0115/top1 4.9%–5.8%、own−other +0.0196；direct final G=4 30%/26%、own−other +0.0012。与 control（cross 0.0096/0.0079、direct 25%/27%、+0.0019）和 MLP 头（0.0105/0.0051、25%/26%、+0.0007）相比，文本 cross R²/top1 略高、direct i2t 30% 略高，但 image cross 与 direct own−other 未改善，仍远低于教师原生 14.6%/10.7%。结论：MLP 的非线性吸收不是唯一原因；线性头仍未把教师相关身份写入 Z。该结果单 seed/103 holdout，不构成稳定改善；下一步做只读 B=1 梯度归因，而不是继续换头或扫权重。

**8. 梯度归因（只读，2026-12-11）。** 在 `linearhead_s100` ckpt 上恢复 256 行 target 队列，用 `JEPA_GRAD_TRACE` 取 1 步、4 个 B=1 microbatch 的逐损失梯度范数：`sample_contrast` 对 shared core last MLP 为 0.601/0.602/0.559/0.463，`sample_contrast_anti` 为 0.0231/0.0231/0.0236/0.0233，而 `jepa` 为 0.0132/0.0080/0.0132/0.0147、`recon` 为 0.0074/0.0307/0.0137/0.0072、`cross` 为 0.0056/0.0082/0.0082/0.0045；对比头权重上 `sample_contrast` 为 4.60–6.46。对比项对 core 的梯度约为主损失的 20–130 倍，**“对比梯度太弱、传不回 Z”不成立**。因此失败不是权重不足，而是优化了任意可分的实例子空间而非教师身份；下一步应做教师锚定的实例目标或 P0 阶梯，不再加大对比权重。边界：单 ckpt、单 step（`schedule_steps=1` 的 step1）、4 个 microbatch；梯度范数不等于 Adam 更新、参数位移或长期效果，未测方向余弦。

<a id="sec-2.2.28"></a>
#### 2.2.28 样本级 attention-pooled 读出（候选，默认仍 masked mean）

> **状态（2026-12-11）：两轮 100 步 query 均未学；定位到读出未接稠密教师目标，已补推导/Lean 并接入 C42/C43。** 同一冻结 SigLIP2 特征、同一 32 样本检索：native attention pooler 为 6–8/32，patch/token masked mean 仅 1–2/32；JEPA 的 pooled Z 正是 token masked mean，其 1/32 与该零样本均值同量级。说明**池化在对比/蒸馏/core 之前就丢失了跨模态身份**；此前 mean-pooled 的阴性结果不能外推到 attention-pooled 读出。

**1. 定义。** 对有效 token \(z_1,\dots,z_N\in\mathbb R^d\)、掩码 \(m_j\in\{0,1\}\)、共享可训练 query \(q\in\mathbb R^d\)：
\[
s_j=\frac{q^\top z_j}{\sqrt d},\qquad
\alpha_j=\frac{m_j e^{s_j}}{\sum_{k:m_k=1}e^{s_k}},\qquad
p=\sum_{j=1}^{N}\alpha_j z_j,
\]
整行无有效 token 时 \(p=0\)。\(p\) 只用于样本级对比/探针，不接 decoder、reader 或生成路径；decoder 仍只读完整 Z token 序列。

**2. 性质。**
- 在非空有效集合上，\(\alpha\) 是单纯形上的凸组合：\(\alpha_j\ge0,\ \sum_j\alpha_j=1\)，故 \(p\) 位于有效 token 的凸包内，\(\|p\|\le\max_j\|z_j\|\)；不会像无界线性池化那样放大共模。
- \(p\) 对 token 置换不变（分数只依赖单个 token 与 \(q\)，求和与顺序无关）；空掩码时 \(p=0\)，与 §2.2.17 的空 source 语义一致。
- 与均值池化相比，attention 可以逼近 one-hot 选择，保留单个高信息 token；这是 native SigLIP pooler 能保留跨模态身份的必要结构条件（P0 证据），但不是充分条件。
- \(B=1\) 有定义：没有 batch 统计、没有跨样本 softmax；计算量是 \(O(Nd)\) 分数 + softmax，GPU 上是成熟的 `einsum + softmax` 路径，小/中/大三档同构。
- 梯度：\(\partial p/\partial z_j=\alpha_j I+\alpha_j(z_j-p)\,q^\top/\sqrt d\)，逐 token 有界（\(\alpha_j\le1\)，\(\|z_j-p\|\) 由凸包界住）；但 attention 权重本身也可能塌缩到单一 token/方向，需要由样本级 contrast/anti 或其他正则约束，不能假定自动学出语义选择。

**3. 边界与不声称。**
- attention pooling 只扩大读出函数类，不保证恢复教师身份；P0 证明 native pooler 有效，不证明学生学到的 attention pool 会匹配它。
- 当前实现候选为共享 query、无位置编码；图像 patch 与文本 token 的语义不同，共享 query 可能不足，需实验对照 per-modality query。
- 该读出不改变 decoder/reader 的 token 接口，也不把 \(p\) 接回生成路径；它只是对齐/反塌缩的辅助读出。
- 队列、中心化、anti 仍按 §2.2.26 工作；attention pool 的训练统计仍是 \(B=1\) 逐样本，无 batch 依赖。
- Lean 只证凸组合、范数界、空集与置换不变；不证注意力可学、教师匹配、优化或检索收益。

**4. 实验门禁。** 先实现 `sample_pool_kind=attn`（默认 `mean`），只作用于样本级 pooled Z；探针增加同一池化读出。100 步 B=1/g=4 对照 `mean` vs `attn`，其余配方相同；验收仍以 attention-pooled 探针的 cross R²/top1 与 direct own−other 为准。若 attn 仍停留在 token-mean 水平，说明池化不是唯一瓶颈；若明显提升，再考虑 per-modality query、与教师 pooler 蒸馏或更长训练。

**5. 首轮 100 步（query 未学，诊断性负结果）。** 在 `attnpool_s100` ckpt 上做只读 `JEPA_GRAD_TRACE`：`sample_pool.query` 在 `sample_contrast` 上的梯度仅 0.0011–0.0096、在 anti 上约 1e-4，而同一图里 `sample_contrast` 对 head 为 4.7–6.4、对 shared core 为 0.46–0.63。100 步后 query 范数 0.302（`std=0.02` 随机初始化的期望约 0.32），attention 近似均匀；attn 探针与同一 ckpt 的 mean 探针几乎逐项相同（image final cross 0.0108，text 0.0117 vs 0.0118，direct G=4 27%/26% vs 28%/25%）。因此首轮 attn 臂**没有真正测试池化**，只是把 mean 重参数化了一遍。第二轮用 `init_std=0.1` + query 独立参数组 `lr×10` 重新训练；这是优化配方修正，不改变池化定义、掩码语义或凸组合性质。该负结果不否定 attention pooling，只否定“在共享 lr 下单 query 能从二阶 softmax 梯度中学出来”。

**6. 第二轮 100 步仍近均匀，并定位到实现缺口（2026-12-11）。** `attnpool2_s100`（`init_std=0.1`、query 独立组 `lr×10`）：训练末 query 范数 1.5408（初始化期望约 1.6），contrast 2.776、pos/neg 7.677/−0.86、总 loss 9.924。只读探针在 512 条 eval 样本上测得 attention 归一化熵 image final 0.99985、text final 0.99991（1=均匀，逐样本最小 0.99961）；同一 ckpt 的 mean/model 两种读出探针逐项相同（image final self R² 0.2937/0.2928、cross 0.0105/0.0105，text final self 0.3241/0.3241、cross 0.0101/0.0102，direct final 均 i2t/t2i=1.0%）。读代码发现 C42/C43 教师蒸馏在 `training/losses.py` 内直接调用 `masked_token_mean`，绕过了 `sample_pooled`；因此 attention query 的唯一梯度来源是样本对比/anti，而对比对 pooled 向量的梯度在近均匀点很小。这不是“单 query 参数化不可学”，而是**读出没有接到稠密逐样本教师目标上**。修正：C42/C43 的 pooled 读出改用 `sample_pooled(model, …)`，`sample_pool_kind=mean` 时与旧行为逐位等价，`attn` 时 query 才接到教师方向。

**7. query 梯度是 PSD 加权协方差（新增推导）。** 记有效 token \(z_j\in\mathbb R^d\)、\(p=\sum_j\alpha_jz_j\)、\(s_j=q^\top z_j/\sqrt d\)、\(\alpha=\mathrm{softmax}(s)\)、残差 \(r_j=z_j-p\)。有
\[
\frac{\partial \alpha_j}{\partial q}=\frac{\alpha_j}{\sqrt d}(z_j-p),\qquad
J:=\frac{\partial p}{\partial q}=\frac{1}{\sqrt d}\sum_j\alpha_j\,(z_j-p)(z_j-p)^\top\succeq0 .
\]
对任意读出梯度 \(g=\partial L/\partial p\)：
\[
\frac{\partial L}{\partial q}=Jg,\qquad
g^\top Jg=\frac{1}{\sqrt d}\sum_j\alpha_j\langle r_j,g\rangle^2\ge0 .
\]
均匀 attention（\(\alpha_j=1/N\)）时 \(J=\mathrm{Cov}/\sqrt d\)，\(\mathrm{Cov}\) 是 token 的中心化二阶矩。因此：所有有效 token 相同（token 已塌缩）时 \(J=0\)，query 不可学；\(g\) 与所有残差正交时 \(Jg=0\)；只要 token 有变化且 \(g\) 有残差方向分量，\(Jg\neq0\)。稠密逐样本教师目标（teacher pooler 随样本变化）给出的 \(g\) 通常比对比 softmax 的类间差更大、更稳定，所以把同一读出接到 C42/C43 上是有依据的修正，而不是换参数化。Lean `MaskedAttentionPool.lean` 证 `query_grad_quadratic_form_nonneg`、`query_grad_quadratic_form_eq_zero_iff`（严格正权重下二次型为零 \(\Leftrightarrow\) 读出梯度与所有残差正交）与均匀权重恒等式；不证 softmax 的 Fréchet 导数、优化可达或教师匹配。

**8. 边界与不声称。** 该推导只描述读出函数在给定 \(g\) 下的局部梯度几何：不证明 \(Jg\) 的更新会降低教师损失、不保证收敛、不保证 query 会匹配教师 pooler 的 attention 分布；\(J\) 的最小特征值为 0，\(\mathrm{rank}(J)\le\min(d,N-1)\)，\(N<d\) 时奇异。C42/C43 的目标仍是同模态教师方向，不直接产生跨模态配对；修正只把“读出可学”这一必要条件接上。B=1 逐样本有定义，无 batch 统计。

**9. query 梯度实测与教师 attention 熵（只读，2026-12-11）。** 在 `attnpool4` 配方（中心化残差权重 1.0）的 step2 上用 `JEPA_GRAD_TRACE` 取 4 个 B=1 microbatch：`sample_pool.query` 的梯度在 `native_pool`（未中心化 cosine，权重 0.05）上为 \(1.7\times10^{-6}\)–\(5.0\times10^{-6}\)，在 `native_pool_residual`（中心化，权重 1.0）上为 \(2.0\times10^{-3}\)–\(3.0\times10^{-3}\)；jepa/recon/cross 对 query 无梯度。残差项大三个量级，但 100 步后 query 范数仅 1.5439（初始化 1.6），位移与随机游走同量级。另一侧，冻结图像 SigLIP pooler 的 attention 归一化熵在 128 条 eval 上均值 0.819（0.769–0.870），教师确实做 token 选择；学生 query 的 0.9999 不是“教师也均匀”。结论：在 B=1/g=4、400 样本预算下，共享 query 的逐样本梯度方向以噪声为主，调权重/接梯度不能学到教师式池化；需要更多有效样本（300/400 步）或一阶、输入相关的读出。边界：单 ckpt、单 step、4 microbatch；梯度范数不等于更新方向或长期效果；教师 attention 熵不证明学生可学、可匹配或能改善检索。

<a id="sec-2.2.29"></a>
#### 2.2.29 token 级教师锚定（固定共享投影；候选，默认关闭）

> **状态（2026-12-11）：已实现、默认 0；100 步实验待跑。** 证据链：300 步 + 教师 attention 读出对照显示（a）共享 query 在 B=1/g=4、1200 样本下仍停在均匀点（熵 0.9999），（b）把教师图像 pooler 的 attention 权重（熵 0.819）直接作用在学生 token 上，cross/top1 与 mean 读出逐项相同。结论：**缺的不是池化选择，而是学生 token 本身已丢失教师 token 几何**；因此需要 token 级教师锚定，而不是继续换读出。

**1. 定义。** 冻结教师 token 为 \(t_j\in\mathbb R^D\)（图像 patch / 文本 token 的 hidden，\(D=768\)），学生共同 \(Z\) token 为 \(z_j\in\mathbb R^d\)（\(d=256\)）。取**固定、共享、不可学习**的投影 \(R\in\mathbb R^{d\times D}\)，其行正交并乘 \(\sqrt{D/d}\)：
\[
R R^\top=\frac{D}{d}I_d,\qquad u_j:=R t_j\in\mathbb R^d .
\]
训练目标为逐有效 token 的余弦（\(m_j\in\{0,1\}\)，\(\mathcal L_T=\frac12(\mathcal L_T^{I}+\mathcal L_T^{T})\)）：
\[
\mathcal L_T^{m}=\frac{\sum_j m_j\left[1-\cos(z_j,u_j)\right]}{\max(\sum_j m_j,1)},\qquad
\cos(z,u)=\frac{\langle z,u\rangle}{\max(\|z\|\|u\|,\varepsilon)} .
\]
教师始终 stop-gradient，\(R\) 是 buffer；\(B=1\) 逐 token 有定义，不使用任何 batch 统计。与 C42/C43 的区别：目标不是 pooled 向量，而是每个 token；与 C46 的区别：投影固定、不可学习，避免适配器吸收样本特异信息。

**2. 命题（代数）。**
- **(P1) 完美 token 匹配 \(\Rightarrow\) pooled 匹配。** 若 \(z_j=R t_j\) 对全部有效 token 成立，则对任意凸权重 \(\alpha_j\ge0,\ \sum_j\alpha_j=1\)：
  \[
  \sum_j\alpha_j z_j=\sum_j\alpha_j R t_j=R\Big(\sum_j\alpha_j t_j\Big).
  \]
  即学生 pooled 读出恰是教师 pooled token 的同一个线性像，池化方式（mean/attention）不再改变结论。Lean：`TeacherTokenAnchor.map_convex_combination` / `pooled_of_token_match`。
- **(P2) 等距保余弦。** 若 \(R\) 在相关子空间上是线性等距（\(\langle Rx,Ry\rangle=\langle x,y\rangle\)），则 pooled 读出的余弦与教师侧完全相同：\(\cos(Rx,Ry)=\cos(x,y)\)。Lean：`cosine_isometry` / `pooled_cosine_isometry`。本实现用行正交 \(RR^\top=\frac{D}{d}I\)，在行空间内等价于缩放等距；对行空间外的分量是正交投影，随机 \(R\) 下由 Johnson–Lindenstrauss 给出近似保距（本仓库不形式化概率集中）。
- **(P3) 反塌缩是构造性的。** 若所有 \(u_j\) 互不相同，则常数学生 token \(z_j\equiv z\) 不可能让每项余弦都为 1；因此该目标天然惩罚 token 塌缩。反之，若教师 token 本身常数（不会在此设置发生），目标无信号。

**3. 边界与不声称。**
- 不证明学生 head 能实现 \(z=R t\)（容量/优化可达性），不证明 100–300 步内损失下降到足以保检索；只给出“若 token 匹配，则 pooled/检索几何继承教师”的充分条件。
- 行正交 \(R\) 只保证行空间内精确保内积；\(768\to256\) 的随机投影对 512 个候选的检索 top1 有可测损失（只读检查：教师原生 512 候选 i2t/t2i 3.7%/3.3%，随机投影 256 维后 1.8%/1.2%，own−other 几乎不变），所以 (P2) 是上界不是保证。
- 逐 token 余弦不约束范数，也不约束 token 顺序之外的位置对应；实现要求学生/教师 token 数严格一致，否则 fail-closed。
- 该目标与 JEPA/recon 存在张力：\(R t\) 是教师坐标，不保证可重建图像；权重过大可能损害重建，需按门禁验收。
- 不声称语义 grounding、教师身份等价或跨模态配对完成；它只把“token 几何”这一必要条件接上。

**4. 实现与门禁。** `teacher_token_anchor_weight`（默认 0）；开启时要求 SigLIP 双塔冻结，并要求 `cfg.dim <= D`。\(R\) 由固定种子 `teacher_token_anchor_seed=20261211` 的 QR 确定性生成并随 state_dict 保存；旧 ckpt 缺该 buffer 时允许缺失。单测覆盖：完美匹配零损失、常数 token 正损失、掩码/空模态、B=1 梯度、形状 fail-closed、buffer 行正交且不训练。首个 100 步臂：control 配方 + `teacher_token_anchor_weight=0.2`，mean 读出，B=1/g=4；验收看 direct cross own−other/top1、head-space holdout 检索与 self/cross R² 是否同时高于 300 步基线（direct own−other +0.0116、head holdout own−other +0.0230、top1 约 1–2%）。若损失下降但检索不动，说明 token 匹配不足以恢复身份，停止该方向并转架构决策。

**5. 100 步否定与 pre-MLP 定位（2026-12-11）。** `ttachor` 臂：token 锚定 loss 从 0.991 降到 0.526（逐 token cos≈0.47），NP 从 0.507 降到 0.285，`jepa` 从 0.124 升到 0.156，训练健康；但探针 mean/teacher 两种读出的 image cross R² 0.0089/0.0083、text 0.0071/0.0063，direct 1.0%、own−other +0.0001/+0.0003，与 control 同水平。只读检查冻结教师 **pre-MLP** 表示（图像 `attention(probe, tokens)` 输出、文本末位/末位有效 hidden）在 512 条 eval 上跨模态检索为 0.39%/0.20%（随机 0.2%）、own−other≈0；最终 pooler 为 3.7%/3.3%。因此 SigLIP2 的跨模态对齐完全在 pooler 的 MLP/线性 head 之后，token/hidden 空间在任何一层都不对齐。**(P1)(P2) 的“若 token 匹配则继承”在代数上成立，但前提“教师 token 已对齐”不成立**；C46/TTA 以及 mean/attention/教师 attention 三种读出在数学上都无法转移身份。该路线不延长、不扫权重。

**6. 变体 (b)：共享教师 pooler 适配器（`native_pool_shared_adapter`，默认关闭）。** 唯一可转移的对象是最终 pooler \(t^I,t^T\)（已跨模态对齐）。令共享线性映射 \(A:\mathbb R^d\to\mathbb R^D\)，目标
\[
\mathcal L_A=\tfrac12\left[(1-\cos(Ap_i,t^I))+(1-\cos(Ap_t,t^T))\right],
\]
其中 \(p_i,p_t\) 是样本读出。若 \(Ap_i=t^I\) 且 \(Ap_t=t^T\)，则 \(\cos(Ap_i,Ap_t)=\cos(t^I,t^T)\)，对齐在 \(A\) 空间精确继承；与 C42 的**分开**适配器不同，共享 \(A\) 不能各自吸收模态。边界：只保证 \(A\) 空间对齐，不保证原 Z 余弦对齐（\(A\) 的核方向不可见）；不保证 \(A\) 可学或 100 步内残差足够小；教师 pooler 自身在 512 候选的 3.7%/3.3% 是上限，103 候选约 14.6%/10.7%。实验 `sharednp`（weight 0.5、mean 读出、无 contrast），验收用探针新增的 `sample_adapter` 空间 holdout 检索，与同一 holdout 的教师 native 对照。

**7. 共享适配器 100 步结果与 margin–误差界（2026-12-11）。** `sharednp`：NP 0.641→0.178（cos≈0.82），jepa 0.124→0.126，拟合明显好于分开适配器；但 A 空间 holdout 检索 i2t/t2i = 0.0%/1.9%、own−other +0.0002（own/other≈0.021），窗口 G=2/4/8/16 全随机；同一 holdout 教师 native 为 14.6%/10.7%、own−other +0.0201。原因由扰动界给出（Lean `TeacherTokenAnchor.inner_perturbation`）：若单位读出与教师特征的误差不超过 \(\varepsilon\)，则跨模态内积逐条目误差 \(\le 2\varepsilon\)；教师 margin 仅约 0.02，保序需要 \(\varepsilon<0.01\)，而 cos 0.82 对应单位误差范数 \(\sqrt{2(1-0.82)}\approx0.6\)。因此“学习一个映射去复现教师对齐”的路线（C42/C43/CPD/TTA/共享 A/对比头）被同一不等式挡住：**误差尺度远大于教师信号尺度**。在冻结 token + 小样本预算下，跨模态对齐只能通过直接接入教师 pooler 输出或显著扩大配对数据实现；这是架构决策，不再增加同族蒸馏损失。

**8. 共享适配器 1600 步结果（6400 次采样，仍否定；2026-12-11）。** `sharednp` 1600 步：NP 0.641→0.137（cos≈0.86），jepa 0.145，能量 0.203/0.047，训练健康；A 空间 holdout 检索 i2t/t2i = **0.0%/0.97%**、own−other +0.0036（own/other cos 0.0346/0.0311），仍为随机。内容 cross R² holdout 0.0141/0.0157、**train 0.0484/0.0456**，self R² 0.314/0.316。即 6400 次采样后适配器只拟合了共模方向；训练集上的 cross R² 上限仍约 5%，说明瓶颈是 pooled 内容的跨模态样本身份，而不是映射容量、过拟合或预算不足。结合 §2.2.30 的 \(g\) 零样本 8.7%/3.9%，当前架构下可靠的样本级对齐只能来自确定性教师 pooler \(g\)，而不是任何从内容 Z 学到的投影。

<a id="sec-2.2.30"></a>
#### 2.2.30 教师 pooler 全局 token（固定 JL 投影；默认关闭，零样本对齐已验证）

> **状态（2026-12-11）：已实现、默认 0；零样本 holdout 直接检索 8.7%/3.9%（103 候选，随机 0.97%），own−other +0.0187；100 步训练后共享线性头 holdout 8.7%/12.6%、own−other +0.0709。** §2.2.29 的 margin–误差界表明：学习一个映射去复现教师对齐，需要误差 \(<0.01\)，而可学误差在 0.6 量级；因此改为**直接接入**教师最终 pooler 作为 Z 的全局 token，对齐由构造给出。

**1. 定义。** 冻结教师最终 pooler 为 \(t^I,t^T\in\mathbb R^D\)（\(D=768\)；图像为 attention pooler 输出，文本为末位 token 经线性 head 的输出）。取固定共享 JL 投影 \(R\in\mathbb R^{d\times D}\)，行正交并乘 \(\sqrt{D/d}\)，定义全局 token
\[
g^I=\mathrm{LN}(R t^I),\qquad g^T=\mathrm{LN}(R t^T),
\]
其中 LN 为无仿射 LayerNorm（逐样本单位 RMS、零均值），防止尺度塌缩。样本级 Z 接口定义为
\[
Z_{\text{sample}}=[\,g;\ z_{\text{content}}\,],
\]
\(g\) 服务样本级对比、反塌缩与检索探针；**不进入 JEPA 预测上下文、掩码重建与 cross reader 的 source**，因为 \(t\) 来自全图/全文，进入被掩位置的上下文会造成信息泄漏。token 级消费者仍只读 \(z_{\text{content}}\)。

**2. 命题。**
- **(P1) 行空间内余弦精确保持。** \(R R^\top=\frac{D}{d}I_d\)，故 \(R^\top R=\frac{D}{d}P\)，\(P\) 是到 \(R\) 行空间的正交投影。对 \(x,y\) 在行空间内，\(\langle Rx,Ry\rangle=\frac{D}{d}\langle x,y\rangle\)，余弦精确不变；行空间外分量被正交丢弃。
- **(P2) JL 近似。** 随机正交行 \(R\) 下，\(\mathbb E\langle Rx,Ry\rangle=\frac dD\langle x,y\rangle\)（缩放后无偏），且对 \(n\) 个点以高概率保距 \(1\pm\varepsilon\)，\(\varepsilon\sim\sqrt{\log n/d}\)。\(D/d=3\)、\(d=256\) 时失真有限，但 top1 会下降：只读实测教师 512 候选 3.7%/3.3% → 投影 256 维 1.8%/1.2%，own−other 几乎不变；103 候选实测 14.6%/10.7% → 8.7%/3.9%。
- **(P3) 无训练、无塌缩、B=1 精确。** \(g\) 是冻结教师与固定 \(R\) 的确定性函数，训练不改变它；LN 固定尺度，常数塌缩不可能（除非教师 pooler 本身常数）；逐样本计算，无 batch 统计。
- **(P4) 对齐上界。** \(g\) 的跨模态检索上界是教师 pooler 的检索（减去 JL 失真）；它不能超过教师，也不把内容 token 变成对齐。

**3. 边界与不声称。**
- 只保证**样本级 Z 接口**对齐；\(z_{\text{content}}\) 仍由 JEPA/recon/cross 塑造，未对齐。不声称 encoder 本身学会了对齐，也不声称 token grounding。
- \(g\) 不参与 JEPA 预测/掩码重建（防泄漏）；因此 JEPA 目标不会把 \(g\) 的信息压回内容 token。若未来要让 encoder 学习使用 \(g\)，必须使用*掩码输入*的教师 pooler 作为可见上下文（不做全图池化），这是另一个需要推导与 Lean 的机制。
- JL 失真、教师自身 3.7%/3.3%（512）与 14.6%/10.7%（103）都是上限；零样本实测 8.7%/3.9% 是当前事实，不外推到其他数据/模型。
- 文本教师是末位 token 的线性 head，依赖 right-pad 协议；换 padding/长度需重新验证。
- 不证明 \(g\) 与内容 token 的语义一致性，也不证明 decoder 使用 \(g\) 后的重建质量。

**4. 实现与门禁。** `teacher_global_token`（默认 False）；开启要求 SigLIP 双塔冻结、\(d\le D\)，创建 `teacher_global_proj` 固定 buffer（种子 `teacher_global_token_seed=20261211`，随 state_dict 保存，旧 ckpt 允许缺失）。样本级对比在开启时用 \((g^I,g^T)\) 取代 pooled Z；诊断输出 `teacher_global_norm_*` 与 `teacher_global_pair_cos`。单测覆盖 buffer 行正交/不训练、前向统计、B=1 与 ckpt 恢复。探针新增 `--sample-pooling global`，直接测零样本与训练后检索。验收：global 读出的 holdout 直接检索与 head-space 检索必须显著高于 1%；当前零样本已通过（8.7%/3.9%）。

**5. 100 步结果（2026-12-11）。** `globaltok` 臂（共享线性头、center、queue 256、infonce）：训练正常（末步 loss 10.7455、contrast 约 4.9、无 NaN）。global 读出 direct 与零样本逐项相同（8.7%/3.9%、+0.0187）；**训练后的线性头 holdout i2t/t2i = 8.7%/12.6%、own−other +0.0709**，t2i 超过 direct g（3.9%）与教师 native（10.7%），i2t 持平；holdout margin 高于同 ckpt 的 train 子集（+0.0575），无记忆迹象。mean 读出仍 1.9%/1.0%、+0.0001，增益来自全局 token。边界：\(g\) 本身不可训练（训练不改变 direct 指标），线性头只是在固定 \(g\) 上重加权；t2i 超过教师 native 不声称超过教师全量能力；内容 token 仍未对齐。

<a id="sec-2.2.31"></a>
#### 2.2.31 目标编码器 EMA 的 cosine 调度（候选，默认 constant）

> **状态（2026-12-11）：已实现、默认关闭；100 步 A/B 中性，不转默认。** 这是 P3 的调度项：EMA 从 \(\mu_0\) 平滑升到 \(\mu_1\)，末段目标更稳，减少目标漂移对 JEPA 预测的干扰。

**1. 定义。** 目标编码器每步 \(\theta_T\leftarrow\mu_t\theta_T+(1-\mu_t)\theta_O\)，其中
\[
w(t)=\frac{1-\cos(\pi t/T)}{2},\qquad \mu_t=\mu_0+(\mu_1-\mu_0)w(t),
\]
\(t\in[0,T]\)，默认 \(\mu_0=\texttt{ema\_decay}\)、\(\mu_1=1\)、`ema_decay_schedule=constant` 时逐字返回旧 \(\mu\)。

**2. 命题。** \(w(0)=0\)、\(w(T)=1\)、\(w(t)\in[0,1]\)、\(w\) 在 \([0,1]\) 单调不减；\(\mu_0\le\mu_1\) 时 \(\mu_t\in[\mu_0,\mu_1]\)。Lean `EmaCosineSchedule.lean` 证上述端点、界与单调性。等效平均窗口约 \(1/(1-\mu_t)\)，随训练单调变长；\(\mu_1=1\) 时末步目标完全冻结。

**3. 边界与不声称。**
- 只改变目标编码器的更新速率，不改变在线编码器的目标函数、损失权重或数据。
- 不保证反塌缩：\(\mu=1\) 的冻结目标仍可能塌缩；调度只降低目标漂移，不能替代 VICReg/SIGReg/结构约束。
- 不证明对齐收益、检索收益或收敛加速；不证明 \(\mu_1=1\) 优于 0.999。
- \(B=1\)/梯度累积语义不变；EMA 状态与 optimizer 无关，resume 时由 step 重新计算 \(\mu_t\)，不恢复历史 \(\mu\) 轨迹（若中途改 `T`，调度不连续）。

**4. 实现与门禁。** 配置 `ema_decay_schedule`（constant|cosine）、`ema_decay_start`、`ema_decay_end`；CLI 同名三参数；cosine 校验 \(0<\mu_0\le\mu_1\le1\)。`training.train.ema_decay_at(step, schedule_total, cfg)` 在 optimizer step 后调用。单测覆盖 constant 恒等、端点/中点/单调、越界截断与配置拒绝。

**5. 100 步 A/B 结果（2026-12-11，中性）。** `globaltok`（constant 0.99）vs `globaltok`+cosine(0.996→1.0)：jepa 末步 0.156 vs 0.141（25/50/75 为 0.176/0.152/0.167 vs 0.169/0.137/0.136），NP 0.364 vs 0.366，contrast 5.605 vs 5.604（keys 为确定性 \(g\)，与 EMA 无关）；内容探针 image self 0.2765/0.2780、cross 0.0080/0.0081，text self 0.3125/0.3152、cross 0.0069/0.0072，direct 1.9%/1.0% vs 1.0%/1.0%。差异在单 seed 噪声量级，内容几何无改变；**不转默认、不扫 \(\mu_1\)**。实现保留为 opt-in，供更长训练或目标漂移场景复测。

<a id="sec-2.2.32"></a>
#### 2.2.32 跨模态全局预测（掩码内容 → 配对教师 g；默认关闭）

> **状态（2026-12-11）：已实现、默认 0；100 步实验否定，停止该方向。** §2.2.30 的边界是 \(g\) 不能进入被掩上下文（全图泄漏）；本节让**内容 token 通过无泄漏的预测任务**去学习对齐：输入只用掩码后的内容，目标是配对模态的干净教师 \(g\)。100 步结果显示：predictor 的余弦几乎全部由逐模态共模方向贡献，逐样本可辨识变化只有教师 \(g\) 的约 5%，内容 token 的跨模态几何没有任何移动。

**1. 定义。** 设掩码输入的内容编码为 \(Z^{vis}_m\)（在线编码器，位置掩码 \(M_m\)），干净输入的教师全局 token 为 \(g^I,g^T\)（§2.2.30，stop-gradient）。共享 predictor \(P_\psi:\mathbb R^d\to\mathbb R^d\)（2 层 MLP），
\[
p_m=\mathrm{maskedmean}(Z^{vis}_m),\qquad q_I=P_\psi(p_I),\quad q_T=P_\psi(p_T),
\]
\[
\mathcal L_{GP}=\tfrac12\left[(1-\cos(q_I,g^T))+(1-\cos(q_T,g^I))\right],
\]
只在配对有效行上平均。\(B=1\) 逐样本有定义，无 batch 统计。

**2. 命题。**
- **(P1) 精确命中时继承对齐。** 若 \(q_I=g^T\) 且 \(q_T=g^I\)，则 \(\cos(q_I,q_T)=\cos(g^T,g^I)\)。Lean：`TeacherTokenAnchor.pred_cosine_of_exact`；近似误差由已有的 2ε 扰动界约束。
- **(P2) 无泄漏。** \(p_m\) 只依赖掩码后的输入与掩码位置；\(g\) 是 detach 的干净教师目标。图像侧不会看到被掩 patch 的教师信息，文本侧同理。
- **(P3) 反塌缩是构造性的。** 若内容池化塌缩为常数 \(c\)，则 \(q_m=P_\psi(c)\) 为常数，无法同时匹配逐样本变化的 \(g^T,g^I\)；因此该目标对内容塌缩给出正损失（除非教师 g 本身常数）。
- **(P4) 共享 predictor 的作用。** 同一个 \(P_\psi\) 必须同时把两个模态的可见内容映射到教师空间；若两个模态的 \(p\) 各自可分，共享映射迫使它们落在同一坐标系（与 §2.2.29(b) 相同的共享性论证），但精确性仍受 margin–误差界约束。

**3. 边界与不声称。**
- 训练输入是掩码内容、推理探针输入是干净内容，存在分布偏移；不证明干净池化也会命中 \(g\)。
- 仍受 §2.2.29 的 margin–误差界限制：教师 margin≈0.02，精确继承需要误差<0.01；本目标只提供**稠密、逐样本、无泄漏**的训练信号，不保证 400–1600 配对内达到该精度。
- 只通过均值 \(p_m\) 反传内容 token，不保证逐 token 对齐；不把 \(g\) 接回 core/decoder，不改生成路径。
- 不证明比对比头/蒸馏更好；若 pred 空间检索仍随机，应停止该方向而不是扫权重。

**4. 实现与门禁。** `teacher_global_pred_weight`（默认 0，要求 `teacher_global_token=True`）、`teacher_global_pred_hidden=512`；predictor 随 state_dict 保存，旧 ckpt 允许缺失。单测覆盖精确零损失、错配正损失、空配对旁路、B=1 梯度与模型级 predictor 统计。实验 `globalpred` = `globaltok` + weight 0.5，100 步；验收用探针新增的 `--sample-pooling pred`（干净内容池化 → ckpt predictor）看 holdout 检索是否高于 1%，以及内容 mean 的 cross R² 是否上升。

**5. 100 步结果（2026-12-11，否定）。**
- 训练轨迹：`teacher_global_pred` 0.989→0.210（25）→0.225（50）→0.184（75）→0.178（100），即平均 \(\cos\approx0.82\)；jepa 0.124→0.140，native_pool 0.507→0.386，`sample_contrast` 4.9→5.6（对比头未改善），无 NaN。
- **余弦的共模成分**：对 16 条 eval 样本直接测 predictor，掩码输入下 \(\cos(q_I,g^T)=0.887\)、\(\cos(q_T,g^I)=0.733\)，与训练一致；但 predictor 输出的逐样本标准差仅 0.030/0.043（干净输入 0.042/0.028），而教师 \(g\) 的标准差为 0.640/0.431。即 0.82 的余弦几乎全部来自共享常数方向，逐样本可辨识部分约为教师的 5%。
- **pred 空间检索（干净内容池化 → ckpt predictor）**：holdout 103 候选 direct i2t/t2i 均 1.0%（随机 1.0%），own−other \(+6.5\times10^{-5}\)；ckpt 自带对比头在 pred 输出上也退化到随机（own−other \(3.7\times10^{-5}\)）。predictor 输出不能当作表征使用。
- **内容 token（mean 探针）**：`globalpred` vs `globaltok` vs `control` 的 final cross R² 为 image 0.0077/0.0080/0.0096、text 0.0056/0.0069/0.0079；direct 1.0%/1.0% vs 1.9%/1.0% vs 1.0%/1.0%，own−other 均在 \(1\times10^{-4}\) 量级。三者在单 seed 噪声内一致，内容 token 的跨模态几何没有移动。

**6. 结论与边界。** 本目标确实提供了无泄漏、逐样本、B=1 可用的训练信号，且 P1–P4 的代数命题仍成立；但“余弦高”不等于“保留了样本可辨识信息”：当目标 \(g\) 与 predictor 输出都含强共模分量时，\(\mathcal L_{GP}\) 可以在几乎没有传递身份信息的情况下降到 0.18。因此不以 `teacher_global_pred` 训练损失或余弦作为对齐证据；该机制不转默认、不扫权重。后续任何“学习映射复现教师”的方案，验收必须先扣除共模（逐样本标准差或中心化余弦），再看 holdout 检索。

<a id="sec-2.2.33"></a>
#### 2.2.33 token 居中方差下限（VICReg 式；默认关闭）

> **状态（2026-12-11）：已实现、默认 0；Lean 与单测通过；100/800 步实验否定（weight 0.1 只能减速，不能阻止塌缩），不转默认、不扫权重。** 动机：§2.2.32 的 1600 步 P1 对比实验把序列内 token 的居中能量从 0.21 压到 0.004（JEPA 同时变得平凡），而 Gram 与 cosine 类项在共模主导时对尺度/能量塌缩几乎不敏感。逐维 VICReg hinge 的 100 步 sanity 能量为 0.054，与同配方 `emacenteranti_s100` 的 0.062 在噪声内；但逐维 hinge 有把强维方差搬到弱维、从而降低总能量的激励，因此本节对**总能量**取下限。

**1. 定义。** 对模态 \(m\)、序列 \(s\) 的有效 token \(X_s\in\mathbb R^{N_s\times d}\)（\(N_s\ge2\)），
\[
\bar x_s=\frac1{N_s}\sum_{i\in \mathrm{valid}}x_{s,i},\qquad
r_{s,i}=x_{s,i}-\bar x_s,\qquad
v_{s,j}=\frac1{N_s}\sum_{i\in \mathrm{valid}}r_{s,i,j}^2,\qquad
\bar v_s=\frac1d\sum_{j=1}^d v_{s,j}.
\]
下限损失
\[
\mathcal L_{\mathrm{var}}=\frac1{|\mathcal S|}\sum_{s\in\mathcal S}
\max\!\left(0,\ \gamma_m-\sqrt{\bar v_s+\epsilon}\right),
\]
\(\mathcal S=\{s:N_s\ge2\}\)；\(\mathcal S=\varnothing\) 时返回连接输入的精确零。图像与文本分别计算（默认 \(\gamma_{\text{img}}=0.2\)、\(\gamma_{\text{txt}}=0.1\)，即锚 RMS 的约 42%/40%），再按现有 `mscale` 的模态门控相加。

**2. 命题。**
- **(P1) 非负。** \(\mathcal L_{\mathrm{var}}\ge0\)。
- **(P2) 零集。** \(\epsilon=0\) 时 \(\mathcal L_{\mathrm{var}}=0\iff \forall s,\ \bar v_s\ge\gamma_m^2\)（Lean `hinge_eq_zero_iff` 作用于 \(\bar v_s\)）。
- **(P3) 居中平移不变。** 对每个序列加常数向量 \(c\) 不改变 \(v_{s,j}\)、\(\bar v_s\) 与损失（Lean `cvar_shift`、`cvarMean_shift`）。
- **(P4) 尺度敏感。** \(\bar v(cX)=c^2\bar v(X)\)；当 \(\bar v_s<\gamma_m^2\) 且 \(0<c<1\) 时损失严格增大（Lean `cvar_scale`、`cvarMean_scale`、`hinge_scale_lt`）。这是与 cosine/Gram 的互补点：后者对整体缩放不变，不能单独阻止能量塌缩。
- **(P5) 梯度。** \(\epsilon=0\) 且 \(\bar v_s<\gamma_m^2\) 时，
\[
\frac{\partial \mathcal L}{\partial r_{s,i,j}}
=-\frac{1}{|\mathcal S|\,d\,N_s\sqrt{\bar v_s}}\,r_{s,i,j},
\]
即所有维按同一比例被推离序列均值，不改变维间相对分布；\(\sum_i \partial \mathcal L/\partial r_{s,i,j}=0\)，不破坏居中。
- **(P6) B=1 可估计。** 统计量只用单序列的 \(N_s\) 个 token，不做 batch/DDP 归约；代价 \(O(BLd)\)，与 token 数线性。

**3. 边界与不声称。**
- 总能量下限不是秩/协方差约束：可以保持能量而把所有方差集中到少数维；不保证有效秩、各向同性或语义解耦。
- \(\gamma_m\) 是 Z 空间的 RMS 尺度，必须相对当前编码器输出量级设定；锚能量 image≈0.23、text≈0.06，对应 RMS≈0.48/0.25，默认 0.2/0.1 是保守下限，不是通用常数。
- 有偏方差在 \(N_s\) 小时噪声大（文本约 20 token）；\(N_s=2\) 时 \(\bar v\) 只由一对差值决定。\(N_s<2\) 精确旁路。
- 与 pooled 对比存在张力：对比头只需样本级可分，天然倾向“序列内共享一个常数”；本项只提供反向压力，不保证优化器采用它，也不保证对齐或检索收益。
- 不替代 JEPA 的 LN 目标、Gram 锚或居中锚；不证明收敛、不证明能修复 head-space margin 与 direct 检索的脱节。
- 与 §2.2.32 的教训一致：验收看 direct/holdout 检索与能量轨迹，不看单项损失下降。

**4. 实现与门禁。** 配置 `token_var_weight`（默认 0）、`token_var_gamma_img=0.2`、`token_var_gamma_txt=0.1`、`token_var_eps=1e-6`；CLI 同名四参数。`training.losses.token_variance_floor_loss` 在在线 `img_tokens/txt_tokens` 上逐序列计算；`base/parts/total`、`JEPA_GRAD_TRACE` 与 stats（`token_var_{energy,active_fraction,sequences,tokens}_{img,txt}`）已接入。单测覆盖常数 token 命中下限、能量达标零损失、pad 排除、空/单 token 旁路、平移不变、缩小增大、梯度有限非零且方向展开、参数拒绝、多序列平均。实验臂 `varfloor` = `control` + `--token-var-weight 0.1`；`emafloor` = `emacenteranti` + 同一权重，用于检验它能否阻止 §4y 的能量塌缩。

**5. 100/800 步结果（2026-12-11，weight 0.1 不足）。**
- 100 步：step50 图像能量 0.031 触发下限（`token_var=0.026`、active 0.75），step100 回到 0.059、jepa 0.108；探针 cross R² 0.0106/0.0080、direct 1.0%/1.0%，与 `emacenteranti_s100`（0.062、0.0105/0.0051）在噪声内一致——护栏只短暂介入，不改变端点。
- 800 步：图像能量 0.072→0.048→**0.015**，下限在 700 后持续 active（`token_var` 0.009→0.076），但能量仍跌破 \(\gamma^2=0.04\)；jepa 0.143→0.055→**0.036**（对照 `emacenteranti` 800 步为 0.014，略好但仍近平凡）；对比头 holdout 1.9%/5.8%、direct 1.0%/1.0%。
- 量级：`token_var` 贡献 0.076，而 contrast+anti 约 4.8，小两个量级。下限只能减速，不能阻止塌缩。该权重下不构成可用的反塌缩机制；**不转默认、不扫权重**。若继续 P1，必须先把反塌缩项的量级/形式与对比项匹配纳入推导，或改对比的取数方式（例如不对 pooled 均值施加对比压力），而不是继续调小项权重。

<a id="sec-2.2.34"></a>
#### 2.2.34 predictor 输出队列的 VICReg 反塌缩（默认关闭）

> **状态（2026-12-11）：已实现、默认 0；100 步否定（anti 活跃但 q 仍低方差，pred/direct 随机），不转默认、不扫权重。** 动机：§2.2.32 的 \(\mathcal L_{GP}\) 只有 cosine，q 可以退化为逐样本近似常数而仍与 \(g\) 的共模方向保持高余弦；§2.2.33 的 800 步结果又说明 token 侧弱 hinge 无法对抗强对比。本节把反塌缩放到 **q 的样本级队列**上，直接排除“q 常数”这一平凡解。

**1. 定义。** 取 §2.2.32 的当前输出 \(q_I,q_T\in\mathbb R^{B\times d}\)（配对有效行）。维护 FIFO 队列 \(\mathcal Q\)（容量 \(C\)，存 detached 历史 \(q\)），每一步令 \(R=[\mathcal Q;q_I;q_T]\)（\(N=|\mathcal Q|+2B\)），
\[
\mathcal L_{anti}=\frac1d\sum_{j=1}^d \max\!\left(0,\gamma-\sqrt{\hat v_j+\epsilon}\right)^2
+\lambda_{cov}\frac{1}{d}\sum_{i\ne j}\hat c_{ij}^2,
\]
其中 \(\hat v_j,\hat c_{ij}\) 是 \(R\) 去均值后的无偏方差/协方差（协方差项用逐维尺度归一的相关矩阵，至 \(N\ge d+1\) 才启用）。实现复用 `model.sample_contrast.queue_vicreg(use_scale=False)`；队列复用 `SampleQueue`。

**2. 命题。**
- **(P1) 常数 q 不是零集。** 若 \(q\equiv c\)，则 \(\hat v_j=0\)，方差 hinge 为 \((\gamma-\sqrt\epsilon)^2>0\)（Lean `SampleQueueReg.var_const_zero`、`const_hinge_pos`）。这正是 §2.2.32 缺失的排除项。
- **(P2) 精确解不被排除。** 若 \(q=g\) 且 \(g\) 的逐维样本 std \(\ge\gamma\)，则方差项为 0；\(\gamma=1\) 与 §2.2.30 的 \(\mathrm{LN}(R t_{\text{pooler}})\) 尺度匹配。该条件在有限队列上是近似的，不保证每一维都达标。
- **(P3) B=1 可估计。** 每步只入队 \(2B=2\) 行；\(N\ge\text{min\_count}=32\) 在 16 步后达到，协方差项在 \(N\ge d+1=257\) 行（约 129 步）后启用。统计量来自跨 step 队列，不依赖 batch。
- **(P4) 与 cos 目标的互补性。** cosine 只约束方向、对 q 的逐样本方差没有下界；本项给出方差下界，使“常数 q”不能通过 cos 项。

**3. 边界与不声称。**
- 队列行是历史 replay，分布随训练漂移；`use_scale=False` 避免把 stale 行当作当前 batch 放大。
- 方差/相关项只约束 q 的样本级分布，不保证 q 的每个样本特异方向与 \(g\) 的身份方向一致；也不保证内容 token 对齐。
- \(\gamma\) 必须与 g 的尺度匹配（LN 目标约 1）；\(\lambda_{cov}\) 在 \(N<d+1\) 时强制为 0。
- 队列是运行状态，随 checkpoint 保存；旧 ckpt 允许缺失并从空队列开始；DDP 下 rank-local，不做全局归约。
- 该机制可能把 q 的方差推高到噪声方向而不改善检索；验收仍看 pred/direct holdout 检索与 predictor 输出的逐样本 std，不看单项损失。

**4. 实现与门禁。** 配置 `teacher_global_pred_anti_weight`（默认 0）、`_gamma=1.0`、`_cov=0.04`、`_min_count=32`、`_queue=512`、`_eps=1e-6`；要求 `teacher_global_pred_weight>0`。`model/jepa.py` 创建 `teacher_global_pred_queue`（`SampleQueue`），`training/losses.py` 在 §2.2.32 之后计算并记录 `teacher_global_pred_anti_{n,var,cov,cov_eff}`，入队 detached q。单测覆盖 q 行暴露、常数队列正 hinge、扩散队列零 hinge、低于 min_count 旁路；`gpanti` = `globalpred` + anti 1.0，先 100 步看 predictor 输出 std 与 pred 检索，再按 400/800 步复测。

**5. 100 步结果（2026-12-11，否定）。**
- 训练：anti 在 step16（n≥32）启用，25/50/75/100 为 0.647/3.471/4.186/**4.577**；pred cos 损失 0.196（cos≈0.80），jepa 0.133，图像能量 0.149，无 NaN。
- pred 探针：direct **1.0%/1.0%**、own−other −0.0000；self R² 0.240/0.275、cross 0.0069/0.0058；mean 探针 direct 1.0%/1.0%。
- 直接测 q：干净 std 0.050/0.033、掩码 0.035/0.033（教师 \(g\) 为 0.640/0.431）；\(q_I\cdot q_T\) 为 −0.042/−0.056；q 对跨模态 \(g\) 的余弦仍 0.85/0.72。**anti 损失很大，但评估分布上的 q 仍低方差**；cos 的共模方向继续主导。
- 结论：队列 VICReg 在 weight 1.0 下没有修复 §2.2.32 的常数解，pred/direct 仍随机；不转默认、不扫权重。这否定“在 q 队列上加方差项即可去掉共模”的简单假设。更可能的原因是 pooled 内容本身缺少跨模态共享的逐样本身份，任何映射只能落到共模方向。后续应先验证 pooled 内容中的配对身份是否可线性解码（现有 ridge cross 9.7% 只是单向线索），再设计损失。

<a id="sec-2.2.35"></a>
#### 2.2.35 P0 最小 JEPA 阶梯（诊断用阶段门）

> **状态（2026-12-11）：已实现、默认 full；ladder1–5 与 share_trunk=0 复跑均完成。** 目的不是新机制，而是按 image → text → shared → cross → decoder 逐级打开损失，定位内容/跨模态身份在哪一步丢失。此前所有结论都来自完整配方；阶梯给出单模态与共享/跨模态阶段的干净对照。

**1. 定义。** 配置 `ladder_stage ∈ {full,image,text,shared,cross,decoder}`，阶段门 \(g_I,g_T,g_C,g_D\)：
- `image`: (1,0,0,0)，仅图像 self-JEPA；
- `text`/`shared`: (1,1,0,0)，图像+文本 self-JEPA，共享与否由 `share_trunk` 控制；
- `cross`: (1,1,1,0)，加 cross/cross_pred；
- `decoder`: (1,1,1,1)，加自重建 decoder；
- `full`: 现行完整配方，所有辅助损失保持原权重（不做任何重加权）。

非 full 时，`training.losses.forward` 只保留 `jepa/recon/cross/cross_pred` 四项并按阶段门加权，其余辅助损失（Gram、居中锚、NP、对比、anti、psi、flow、score 等）整体置零；`parts` 中对应项也置零，避免日志误读。`ladder_gates` 是纯函数并有单测。

**2. 边界与不声称。**
- 阶梯只改变损失组合，不改变模型结构；`shared` 与 `text` 的差别由 `share_trunk` 提供，不是新的共享机制。
- 阶段门不改变各损失本身的数学口径；被关闭项不参与梯度，但前向仍会执行（计算浪费，换取实现最小化）。
- 100 步、B=1/g=4 的阶梯只用于定位健康度与身份丢失位置，不作为收敛或对齐收益的证明。
- `image` 阶段的文本分支不接收梯度，其探针指标无意义；同理 `text` 阶段没有 cross/decoder，不能报告跨模态检索。

**3. 实现与验收。** `model/config.py` 的 `ladder_stage`、`training/train.py` 的 `--ladder-stage`、`training/losses.py` 的 `ladder_gates` 与 base/parts 门控；`tests/test_ladder_stage.py` 覆盖阶段门、非法值与配置。实验臂 `ladder1..5` 关闭 Gram/居中锚/NP/对比等辅助项，100 步；分析各臂的 jepa/energy/self R²，以及 cross 阶段的 direct 检索与 decoder 阶段的重建。

**4. 100 步结果（2026-12-11，B=1/g=4，每臂 400 次配对采样）。** 探针为 `--sample-pooling mean`，512 条 eval（train/val/holdout=307/102/103），下表为 final 深度；self/cross 为 holdout R²，括号为 cross 的 train R²，direct 为 103 候选 i2t/t2i：

| 臂 | 阶段 | share_trunk | img self | txt self | img cross ho (tr) | txt cross ho (tr) | direct |
|---|---|---|---|---|---|---|---|
| ladder1 | image | 1 | 0.264 | 0.315 | 0.009 (0.041) | 0.012 (0.053) | 1.9/0.0 |
| ladder2b | text | 0 | 0.257 | 0.317 | 0.009 (0.039) | 0.013 (0.143) | 1.9/0.0 |
| ladder3 | shared | 1 | 0.266 | 0.315 | 0.009 (0.041) | 0.011 (0.050) | 1.0/1.0 |
| ladder4 | cross | 1 | 0.281 | 0.317 | 0.009 (0.043) | 0.011 (0.050) | 1.0/1.0 |
| ladder5 | decoder | 1 | 0.275 | 0.321 | 0.007 (0.047) | 0.011 (0.051) | 0.0/1.0 |

训练轨迹（step 1→100）：各臂 image jepa cos 均从 0.917 起步；ladder1/2b/3 漂到 0.79–0.80，ladder4/5 因 cross 项稳定在 0.90。text jepa cos 从 0.144 升到 0.97/0.90/0.89/0.88（ladder2b/3/4/5）。ladder4 的 `cross_txt` CE 6.82→4.82、`cross_img` 0.072→0.052；ladder5 的 `recon_txt` CE 8.67→4.80、`recon_img` 0.071→0.052；全部臂无 NaN，`var` 诊断在 0.9–1.6 间波动。

**结论。** (a) 模态内身份在每一阶段都稳定（img self≈0.26–0.28、txt self≈0.32，与 `control_s1600` 的 0.299/0.316 同量级），说明 400 次采样足以保留单模态教师身份，瓶颈不在容量或预算。(b) 跨模态 pooled 身份在所有阶段都没有出现：cross R² holdout 0.007–0.013、train 0.039–0.143（ladder2b 的 text train 0.143 未迁移），direct 0–1.9%；cross 阶段（ladder4）与 decoder（ladder5）相对 image 阶段没有可辨改善，且 1600 步完整配方的 holdout 也只有 1.4%/1.8%。(c) 共享主干不是原因：ladder2b（separate）与 ladder3（shared）差异在噪声内。(d) cross_pred 的高 pooled cos（0.95/0.90）是共模，`cross_txt` CE 4.8 只说明拟合条件均值，与 §2.2.32/§2.2.34 一致。(e) cross 项减少的是 jepa 漂移，不是样本身份。

**边界。** 每臂 100 步只覆盖 400 次配对采样，单看阶梯不能否定更长训练；但 ladder4 与 `control_s1600`（6400 次采样）的 pooled 指标一致，故“cross 损失在 6400 次采样内不写入身份”有长程支持。probe 的 cross R² train 在 d=256、307 样本上可过拟合，holdout 与 direct 是主指标。`image` 臂的文本分支不接收梯度，其 text 指标无意义；阶梯只改变损失组合，不改变结构。

**5. `share_trunk=0` 初始化的 target/anchor 映射（实现修复，非机制）。** 从 `share_trunk=1` 的 ckpt 切到 `share_trunk=0` 做对照时，`state_dict_for_save` 只保存 `shared_target.*`（模态 target core 被省略），而 `restore_missing_targets_from_online` 仅检查 `image_target.` 前缀；由于 ckpt 仍含 `image_target.patch_embed.*`，target core 不会被重建，停在随机初始化。证据：修复前 ladder2 第 1 步 `jepa_cos_img=0.121`，target core 与 c66 `shared_target` 差 0.127，而 online 只差 0.0037。修复：`load_state_dict_for_restore` 在 `share_trunk=False` 时把 `shared_target.*` 复制到 `image_target.core.*` 与 `text_target.core.*`，并把 `anchor_image.core.*` 复制到 `anchor_text.core.*`（文本锚在 shared ckpt 中复用图像核心）。回归测试 `test_shared_checkpoint_init_separate_trunk_restores_target_and_anchor_core`；修复后 ladder2b 第 1 步 `jepa_cos_img=0.917`，target 与 c66 `shared_target` 逐位相等。该修复不改变数学口径，只保证跨结构初始化对照有效。

<a id="sec-2.2.36"></a>
#### 2.2.36 教师键控的样本级对比（P1 变体，默认关闭）

> **状态（2026-12-11）：数学与 Lean 门禁通过；实现为 opt-in、默认 0；100/400/800/B=4 步均否定（held-out head 检索 0–1%，内容 direct 1.9%，未达 3% 门禁），不转默认、不扫权重。** 这不是新主干结构，而是把 §2.2.30 的确定性教师 \(g\) 从“回归目标”改为“对比 key”，直接优化样本级排序 margin；诊断依据是 §2.2.32/§2.2.34 的共模常数解与 §2.2.35 的阶梯阴性。

**1. 动机。** 已有的样本级对比都用学生自己的 pooled Z 作 key：`sample_contrast`（在线键）、`target_key_contrast`（EMA 学生键）、§2.2.34 的 predictor 队列。它们共同的失败模式是 key 与 query 同源、共模占主导，头空间可分但教师身份检索仍随机；cos-only 目标（§2.2.32）更可以直接用共模把损失压低。冻结教师 \(g=\mathrm{LN}(R\,t_{\text{pooler}})\) 在 103 候选零样本 i2t/t2i = 8.7%/3.9%、own−other 0.0187（§2.2.30），是全项目唯一稳定的样本身份信号。把 \(g\) 用作 key 有三点结构优势：

1. key 固定且来自教师，不存在学生键队列的陈旧编码器或“key 与 query 一起塌缩”问题；
2. SigLIP pairwise / InfoNCE 直接优化正负排序，不要求逐维回归，也不要求 \(\|q\|\approx\|g\|\)；
3. 常数 query 在固定 key 上退化为 1D 打分器；它不能像 cos-only 目标那样靠共模取得低损失（softplus 严格正，见命题 C）。

**2. 定义。** 学生内容池化 \(z^I,z^T\)（默认取**干净输入**的 masked-mean 读出；掩码上下文池化在 §2.2.32 已证明逐样本 std 仅 0.03，不适合作为对比 query；该分支只作样本级读出、不进入 JEPA 目标/decoder，故不构成全图泄漏），共享投影头 \(P\)（无 bias 线性或 MLP），教师 key FIFO \(\mathcal K^T=\{g^T_{n-k}\}\)、\(\mathcal K^I=\{g^I_{n-k}\}\)，query FIFO \(\mathcal Q^I,\mathcal Q^T\) 只用于估计 query 均值。对每条配对样本：

\[
q^I=\mathrm{norm}\big(Pz^I-\mu_q^I\big),\quad q^T=\mathrm{norm}\big(Pz^T-\mu_q^T\big),
\]
\[
k^T=\mathrm{norm}\big(g^T-\mu_k^T\big),\quad k^I=\mathrm{norm}\big(g^I-\mu_k^I\big),
\]
\[
\mathcal L=\tfrac12\big[\mathcal L_{\text{SigLIP}}(q^I,\mathcal K^T\cup\{g^T\})+\mathcal L_{\text{SigLIP}}(q^T,\mathcal K^I\cup\{g^I\})\big],
\]
\[
\mathcal L_{\text{SigLIP}}(q,\mathcal K)=-\frac1N\sum_{i=1}^N\log\sigma\big(y_{ij}(s\,q_i\cdot k_j+b)\big),
\]

其中 \(y_{ij}=+1\) 当且仅当 \(k_j\) 是样本 \(i\) 的配对教师 key。\(\mu_k,\mu_q\) 取队列均值（detach，不含当前行，B=1 无自指）；当前 \(g\) 行与投影 query 行在 optimizer step 末入队。默认 `infonce`（`siglip` 因命题 D 的 1/N 正样本稀释不用于 B=1 + 队列）、\(s=1/0.07\)、\(b=-10\)、队列 256、`min_queue=32`。

**3. 命题与边界。**

- **命题 A（key 中心化是逐 query 偏置）**：对固定 \(q\)，\(\langle q,k-\mu\rangle=\langle q,k\rangle-\langle q,\mu\rangle\)。因此中心化不改变同一 query 下各 key 的排序，但会去掉“共模 key 均值 × query”的逐 query 饱和项；在 \(g_j=\mu+r_j\) 的精确分解下，中心化后的 logit 只依赖残差 \(r_j\)。Lean：`centered_inner`。
- **命题 B（条件性 margin 保持）**：若教师 key 满足 \(\|k_{\text{pos}}\|,\|k_{\text{neg}}\|\le1\)，真实 query 的配对 margin \(\langle u,k_{\text{pos}}\rangle-\langle u,k_{\text{neg}}\rangle\ge m\)，学生 query 满足 \(\|p-u\|\le\varepsilon\)，则 \(2\varepsilon<m\) 时 \(\langle p,k_{\text{pos}}\rangle>\langle p,k_{\text{neg}}\rangle\)。Lean：`margin_preserved`（Cauchy–Schwarz，逐侧误差 \(\varepsilon\)）。**边界**：这是条件性结论，不证明学生能学到该 query；教师 \(g\) 本身在 512 候选只有约 1.8%/1.2%，所以该目标的上限是教师级，不是任意高。
- **命题 C（softplus 严格正）**：任意有限 logit 下 \(\log(1+e^{x})>0\)，故有限参数不存在零损失平凡解；常数 query 只能得到 1D 打分器，不能把损失压到 0。Lean：`softplus_pos`。
- **命题 D（pairwise sigmoid 的 1/N 稀释，实现边界）**：单正样本、\(N-1\) 负样本时，pairwise sigmoid 对正样本的梯度是 \(\sigma(-\text{logit}_{\text{pos}})\)，平均到 \(N\) 个 key 后被 \(1/N\) 稀释；当 \(\text{logit}\approx b=-10\) 时 \(\sigma(10)\approx4.5\times10^{-5}\)，正样本梯度比 InfoNCE 小约 \(N\) 倍。因此 B=1 + 队列的默认应是 `infonce`；`siglip` 只在正负平衡或正样本重加权时使用。100 步 siglip 实测：loss 从约 10 降到 0.037 后不再下降，head 检索 i2t/t2i 0.0–1.9%（随机），正是该常数解。
- **命题 D 的实现边界（balanced siglip）**：把正负项分别取均值再 0.5 加权可去掉 1/N 稀释，但负样本的 `softplus(logit_neg)` 会惩罚“假阳性”，在 key 集拥挤（d 小、queue 大）时可能让常数 query 反而更优。d=16/64/256、128 keys 的合成检查：对齐 query 的损失 0.87/0.51/0.39，常数 query 0.69——只有 d=256 时对齐更优。因此 balanced siglip 只在 d 相对 queue 足够大时可用；B=1 队列建议 bias=0（b=−10 时初始 σ(−10)≈4.5e−5，正样本梯度消失）。
- **队列边界**：key 是冻结教师的输出，不是历史学生状态，因此没有陈旧编码器问题；但队列有限（默认 256）、来自同一数据分布，仍不是当前 batch 的无偏样本。\(\mu_k,\mu_q\) 是队列均值，队列太短（`min_queue`）时精确旁路；教师分布漂移会让中心化均值失配。
- **B=1 边界**：每 microbatch 只有 1 条正样本，负样本全部来自队列；梯度方差高，这是项目要求的最小 batch 路径，不声明稳定收敛。query 行与 key 行分开入队，队列状态随 checkpoint 保存/恢复。
- **池化边界（400 步实测）**：把 query 从 mean 换成可学习 attention pool（熵 0.998–0.9997，10× query lr）后，loss 轨迹与 mean 臂几乎重合，head 检索仍 0–1%、内容 direct 1.9%/1.0%。因此“mean pooling 丢身份”不是唯一瓶颈；可学习池化在该预算下同样学不到选择性。
- **不声称**：该损失不保证内容 Z 一定学到身份；若 pooled 内容本身没有可提取的配对信息，head 无法凭空恢复（§2.2.29 的 5% train/1% holdout 上限）。也不保证不损伤 JEPA/自重建；验收必须同时看 self R²、token 能量与 jepa 轨迹。

**4. 实现。** `teacher_key_contrast_weight/queue/min_queue/temperature/bias/loss/shared/kind/center/energy_weight/energy_gamma`；模型内 `teacher_key_head`、两组教师 key 队列（dim=d）与两组 query 均值队列（dim=proj）；`commit_teacher_key_queue` 在 optimizer step 末提交。`training/losses.py` 只在权重>0 且训练时计算；stats 记录 `valid/n_query/n_key/pos_logit/neg_logit/q_energy/center_norm`。单测覆盖：常数 query 的高损失、队列未满旁路、中心化平移不变、B=1 形状、梯度有限。

**4b. 实验结果（2026-12-11，否定）。** `siglip` 100 步：loss 10→0.037 后不再降，head 检索 all i2t 0.20%、t2i 0%、holdout own−other −0.0020；这是命题 D 的常数解。`infonce` 100 步（clean query、energy floor 0.1）：loss 在 5.32–5.95 间震荡（K≈100–257，log K 附近），q 残差 RMS 0.2–0.28，head 梯度范数 2.2–3.7；400 步（1600 次采样）：loss 5.06–6.12 无趋势；800 步（3200 次采样）：loss 4.58–6.12 仍无趋势，self R² holdout 0.270/0.313、cross 0.016/0.027、direct 1.9%/1.0%、head 检索 0–1%；B=4/g=4、400 步（6400 次采样）：loss 5.60→4.93（仅低于 log 257 0.6 nat），head 检索仍 0–1%、own−other −0.0055、内容 direct 1.9%/1.0%，0.6 nat 是共模不是身份，self R² holdout 0.273/0.316、cross 0.015/0.019、direct 1.9%/1.9%（own−other +0.0157）、head 检索 0–1%（own−other −0.0004），jepa 0.143、无 NaN。合成对照（query 直接含配对身份）300 步可把 loss 从 3.5 降到 1.1，排除实现 bug。结论：瓶颈是内容 pooled 表示缺少跨模态样本身份，而不是 key 质量、聚合口径或映射容量；下一步转 (a) ≥6400 次采样或 (b) 表示接口（教师 g 作为一等 Z 分量 / token 级对应）。

**4c. 内容 bank 对照（linear 100 步，否定）。** 为响应用户方向，另跑一条不使用教师 key 的臂：query/key 都是内容 pooled Z，FIFO 256 负样本，线性共享头 + 队列均值中心化 + InfoNCE。训练 contrast 2.80→1.76（对 400 个已见配对可分），但 head 空间 held-out 检索 0.97%/1.94%、own−other +0.0010，内容 direct 1.0%/1.0%；同时 jepa 0.33、native_pool 0.905，对比与自监督互相干扰。MLP 头 400 步同样失败：head 的 own/other cos 0.947/0.947（退化为近常数），holdout 检索 0.97%/0.97%，内容 direct 1.0%/1.0%、cross 0.010/0.008。说明 B=1 bank 本身不足以让内容 Z 获得可泛化的跨模态身份；该线停止，不再扫权重/头类型。

**4d. 样本级 Z 接口（hybrid，2026-12-11）。** 定义 \(Z_{\text{hy}}=[\mathrm{norm}(g);\,w\,\mathrm{norm}(z_{\text{content}})]\)。103 候选 holdout：\(w=0\) 8.7%/3.9%、\(w=0.5\) 8.7%/2.9%、\(w=1.0\) 6.8%/1.0%；own−other 0.0187/0.0152/0.0099。\(w=0.5\) 保留 g 信号并把内容纳入接口；`model.representation.hybrid_sample_z` 固化该定义。边界：只用于样本级读出/检索，g 与内容都不进入 JEPA 目标/decoder；不声称内容 encoder 对齐。

**4e. balanced siglip + EMA target queue（P1，100 步弱正向）。** 正负项分别平均、bias=0、linear shared 128、queue 256、center、无 anti；contrast 0.62→0.53（常数解 0.69），jepa 0.204、cos 0.896/0.900、var 1.48、无 NaN。head 空间 holdout i2t 2.91%/t2i 0.97%、own−other +0.0018、own/other cos 0.401/0.399（未塌缩）；内容 direct 1.0%/1.0%、cross 0.009/0.012。弱正向、未达 3% 门禁，按协议延长 200 步：contrast 0.508、jepa 0.148、cos 0.926/0.926、var 1.47，head holdout i2t 0.97%/t2i 1.94%、own−other +0.0063、cos 0.270/0.264，内容 direct 1.0%/1.0%；100 步的 2.91% 未复现，回落到随机。balanced siglip 修掉了稀释与塌缩，但检索不随步数增长，否定、不转默认。

> **2026-12-12 审计更正：** 4e 的“head 空间 2.91%/0.97%、0.97%/1.94%”由当时探针的**随机 `sample_contrast` 头**计算（`model/jepa.py` 投影头加载 bug），不能作为头学到/未学到对齐的证据；内容 direct 1.0%/1.0% 与 cross \(R^2\) 0.009/0.012 不受影响，否定仍以内容 direct/门禁为准。修复与影响范围见 [head-load 审计](../experiments/2026-12-12_head-load-audit/README.md)。

**4f. P0 冻结特征 bank（2026-12-13 最终）。** 冻结 SigLIP pooler 特征（768, detach）经 linear shared projection 到 d，queue 256 保存原始特征并按当前头重投影，中心化 + balanced siglip + bias 0；只训头、不回传 encoder。固定 eval 集（512 对，307/102/103）的步数曲线：100 步 holdout **10.68%/8.74%**、margin 0.0916；200 步 14.56%/12.62%、0.1095；300 步 15.53%/16.50%、0.1226；**400 步 20.39%/16.50%、margin 0.1275**（all 512 7.23%/7.23%）。旧 4.85%/0.0783 是探针随机头错误；旧 14.56%/7.77 是另一 eval draw。结论：强特征 + B=1 queue 可学，且随配对预算单调改善；内容 Z direct 仍 1.94%/0.97%，是表示瓶颈；该 projection 的 margin 是 g 的约 6 倍，可作为内容蒸馏目标与样本级接口。

**5. 验收。** 100 步 B=1/g=4、c66 init、`teacher_global_token=1`。主指标：教师 key 空间下新头的 held-out 检索、内容 direct 检索（103 候选）、self R² 与 token 能量。门禁：内容 direct 至少达到基线的 3 倍（约 3%）且 self R² 不下降超过 0.05、能量不塌缩，才允许扩到 400/800 步；否则否定、不扫权重、不转默认。

<a id="sec-2.2.37"></a>
#### 2.2.37 条件样本记忆：fresh / hard / stats 三层（默认关闭）

> **状态（2026-12-11）：实现为 opt-in，默认关闭；有限代数/反例已 Lean 化，B=1/g=4 训练收益未验证。2026-12-12 补充对称 image→text token 路由（3f），同样默认关闭、尚无训练实验。** 本节不声称语义对齐、无偏 replay 或收敛；启用前仍需短程实验。

**1. 动机。** §2.2.18 的单一 FIFO 同时承担“提供负样本”和“估计样本级反塌缩统计”。一旦按难度做条件更新，队列不再代表数据分布：hard 行会偏向难例，拿去估计方差/协方差会制造“看起来满秩、实际低秩”的假象。因此把职责拆开：

- `fresh`：无条件 FIFO，标准 InfoNCE 的近期负样本；
- `hard`：只插入“与现有另一模态记忆的余弦超过阈值”的行，按优先级保留、按年龄淘汰；
- `stats`：无条件 FIFO，只做 `queue_vicreg`/谱统计，不能与 `hard` 共用。

**2. 更新规则。** 设 optimizer step 末的配对行 \(u^I_i,u^T_i\)，已有 fresh/hard 记忆 \(\mathcal K^T,\mathcal K^I\)。hard 插入条件为

\[
m^I_i=\max_{k\in\mathcal K^T,\, \mathrm{id}(k)\ne \mathrm{id}(u^I_i)}
\cos(u^I_i,k)\ge \tau_h,
\]

文本方向对称；插入优先级为 \(m_i\)，并受每簇配额与最大年龄约束。`fresh/stats` 无条件入队。hard 选择当前使用原始 pooled \(Z\) 余弦，不是投影头空间；没有 image/caption ID 时只按 sample_id 排除同一行，不能证明选中的是语义负例。

**3. 有限命题（Lean：`ConditionalMemory.lean`）。**

- **假负例下界**：正 key 与一个完全相同的假负 key 并列时，正样本 softmax 概率为 \(1/2\)，InfoNCE 损失为 \(\log 2\)，不是零。`dupLoss_eq_log_two`。
- **优先级纠偏的有限代数**：非零概率 \(p_i\) 下，\(\sum_i p_i\,(1/p_i)x_i=\sum_i x_i\)。`weightedSum_eq_sum`。它只说明逆概率加权的代数恒等，不证明实际优化器更新或方差性质。
- **统计污染反例**：硬子集第二坐标方差为 0，而完整数据第二坐标方差为正；故 hard bank 不能替代 uniform stats ring。`hard_var_zero_full_var_pos`。
- **source margin 有限性质**：`softplus_pos` 证明有限 logit 下 margin 损失无零解；`hardest_negative_loss_ge` 证明在有限负样本集合中选最大（最难）负样本不会低于任取一个负样本。二者不证明训练收益或语义负例正确性。

**3b. 反事实源 bank 与 source margin。** `cf_image/cf_text` 与 hard bank 分开，使用独立阈值 \(\tau_{cf}\)、容量与年龄；更新条件与 hard 相同，但只服务 source margin。每条 cf 行可同时保存教师 key；对当前 query \(q\)、正确源 \(k^+\)、最错误源 \(k^-\)，损失为

\[
\mathcal L_{\text{src}}=\operatorname{softplus}\big(m+s(q,k^-)-s(q,k^+)\big),
\]

其中 \(k^-\) detach，只有 query/positive 与投影头接收梯度；`mode` 可选 `txt_from_img`、`img_from_txt` 或 `both`。若 bank 为空或不足 `cf_min_count`，精确旁路。启用 `source_margin_teacher_gate` 且 cf 行带教师 key 时，教师相似度 \(\ge\tau_{\text{fn}}\) 的负源视为疑似同语义并屏蔽；若某方向所有负源都被屏蔽，该方向精确旁路。教师 gate 只降低假负例风险，不保证剩余负例都是语义负例。

**3c. 教师审计 bank（首版只审计，不直接训练）。** 需要 `teacher_global_token=True` 的教师 \(g\)。对每条配对样本记录 teacher/student 双 key 与一致度

\[
a=\tfrac12\big(\cos(s^I,g^I)+\cos(s^T,g^T)\big),
\]

\(a\ge\tau_{\text{agree}}\) 进入 anchor，\(a\le\tau_{\text{disagree}}\) 进入 audit；若不同样本的教师图文 key 相似度超过 \(\tau_{\text{fn}}\)，标记为教师疑似假负例并进入 audit。首版只提供计数、均值与隔离记录，不把 teacher key 作为蒸馏目标，也不自动改写 source margin 的负样本；这是为了避免把教师偏差直接写入学生。后续可在 teacher audit 过滤通过后再用 cf 负样本。

**3d. hard-pair token-level 路由（默认关闭，仅 B=1）。** `HardPairTokenBank` 保存近期源图像 token \(Z^I\)、valid mask 与 pooled key；当前文本 query 用 pooled key 选 bank 中最难源（可选教师 gate），再调用 §2.2.16 的 `counterfactual_source_ranking_loss`，以该源作为反事实源计算 token-level CE：

\[
\mathcal L_{\text{hp}}=\operatorname{softplus}\big(m+\mathrm{CE}(q,Z^+_{\text{own}})-\mathrm{CE}(q,Z^-_{\text{bank}})\big).
\]

它把“记忆选难 pair”和“现有 reader/decoder 做细粒度 CE”接起来，但 bank 是有限 replay，不保证选中的源是语义负例；\(B>1\) 或没有有效源时精确旁路。该目标只作用于 `txt_from_img` 方向，不改变默认 token CE、自重建或 JEPA。

**3e. 学生/教师 query 路径（C197 实现边界）。** 旧配置在 `teacher_global_token=True` 时直接把教师 \(g^I,g^T\) 用作样本对比 query/key；这不会给学生 pooled \(Z\) 该损失的梯度，也会让 conditional bank 保存教师行。新增 `sample_contrast_use_teacher_global`，默认 `True` 保持旧行为；显式置 0 时改用学生 `sample_pooled`，教师 \(g\) 只进入 audit/source gate 与 hard-pair gate。C197 四臂统一置 0，故其结论只适用于学生 Z 对比，不能与旧教师 g 队列实验混为同一变量。

**3f. 对称 image→text token 路由（默认关闭，仅 B=1）。** 3d 只覆盖“文本 query 选历史图像源、做文本 CE”的方向；对称方向用图像 query \(q=E_I(\text{全 mask }x)\) 读取历史文本 token 源 \(s^-\in\mathcal B^T\)，并以连续图像重建误差作为反事实分数：

\[
M^+=\mathrm{MSE}\big(D_I(R_I(q,s^+)),x\big),\qquad
M^-=\mathrm{MSE}\big(D_I(R_I(\mathrm{sg}(q),s^-)),x\big),
\]
\[
\mathcal L_{\text{hp-sym}}=\operatorname{softplus}\big(m_I+M^+-\mathrm{sg}(M^-)\big).
\]

源选择与 3d 对称：当前图像 pooled key \(k=\mathrm{mean}(Z^I)\) 与 bank 中历史文本 key \(\mathrm{mean}(Z^T_j)\) 取最大余弦，教师 gate 用 \(\cos(g^I,g^T_j)\) 屏蔽疑似同语义源。bank 只存源文本 token、valid mask、文本 pooled key 与教师文本 key；\(B>1\)、bank 不足 `min_count` 或无有效源时精确旁路并返回连接 query 的零。反事实分支在 `no_grad` 下计算，源 token detach；own 分支保留 query/reader/decoder/文本源的梯度。

**有限命题（Lean：`ConditionalMemory.lean` 的 `SymmetricTokenRouting`）。**

- **共同平移不变**：对任意常数 \(c\)，\(\operatorname{softplus}(m+(M^++c)-(M^-+c))=\operatorname{softplus}(m+M^+-M^-)\)，故图像整体难度（同时抬高两侧 MSE）不改变损失，只有配对优势进入目标。`common_shift`。
- **严格单调**：固定 \(M^-\) 时损失随 \(M^+\) 严格递增；固定 \(M^+\) 时随 \(M^-\) 严格递减。`strict_mono_own`、`strict_antitone_other`。
- **无零损失解**：有限输入下损失严格正；在 \(M^++m_I=M^-\) 处等于 \(\log 2\)。`counterfactual_loss_pos`、`loss_at_equality`。
- **源盲退化**：若两个源经 reader/decoder 得到相同预测，则 \(M^+=M^-\)，反事实差恰为零，损失退化为常数 \(\operatorname{softplus}(m_I)\)；此时该损失不提供源选择信号。`source_blind_loss_eq`。因此“reader/decoder 实际使用文本源”是启用前必须用探针验证的前提，不由本损失保证。
- **最难源性质**：对任意有限反事实分数集合，取最大分数源的 margin 损失不小于任取一个源；该命题与分数是 CE 还是 MSE 无关。复用 `hardest_negative_loss_ge`。

**边界。** (i) `other_detach=True` 时 \(M^-\) 是常数，梯度为 \(\sigma(m_I+M^+-M^-)\partial M^+/\partial\theta\)，本质是“难例加权的 own 重建”，不会直接把错误源推远；这与 3d 的文本 CE 版本一致，不能在实验里宣称强负例排斥。(ii) MSE 与文本 CE 的单位不同：文本 margin 以 nats 计，图像 margin 以像素/位置均方计，同一个数值 \(m\) 不可跨模态复用；本实现默认 \(m_I=0\)，实验须按 own MSE 量级单独标定。(iii) 图像 decoder 输出连续像素，不引入 codebook/量化目标，保持 \(Z\) 连续与训练/推理解耦。(iv) 只支持 \(B=1\)；bank 是 rank-local 有限 replay，DDP 不跨 rank 合并，重复出现的同一配对样本可能被当成反事实源。(v) 未实现“源对（counterfactual tuple）持久化”；bank 只保存单侧源 token 与 key，不保存与当前 query 的 image/caption ID 对齐信息。

**代价。** 每个 optimizer step 只增加一次 `no_grad` 的 `img_from_txt` + `image_decoder` 前向（仅 \(B=1\)），bank 为 \(16\times L_T\times d\) 的 buffer；没有新增 kernel，GPU 走既有 SDPA reader/decoder 路径，CPU tiny 也可运行。与文本方向相同，它不改变默认配方，只在显式启用时付费。

**C202 源敏感性预检（2026-12-12，eval-only）。** 在 c66 初始化点、Flickr30k eval、all-mask 图像 query、decoder fp32、pixel-mean MSE 下，`skip=0/32` 各 64 条：zero-attention 相对 own 的 MSE 增量为 \(1.81\times10^{-4}/1.77\times10^{-4}\)，两窗口 CI 均不跨 0，repeat 重编码差为 0；说明一般文本源路径被使用，不是完全源盲。但 gap5 跨行 other−own 为 \(-5.75\times10^{-7}/-5.47\times10^{-6}\)，CI 均跨 0；按当前图像 pooled key 与候选文本 key 的最大余弦从 16 个跨行候选选源时，hard−own 为 \(+1.44\times10^{-5}/+5.82\times10^{-6}\)，仅第一窗口 CI 不跨 0，且余弦与损伤相关仅 \(-0.012/-0.204\)。因此“余弦选源能稳定挑出高重建损伤文本源”证据不足；不据此启动训练、不扫 margin/weight。该结果不否定一般源依赖，也不证明语义配对或训练收益；若继续，需要先提出并验证直接利用重建损伤/reader 响应的选源新规则。证据：`experiments/2026-12-12_c202-image-text-source-sensitivity/README.md`。

**4. 边界。** hard/cf 选择是有偏的、replay 的；它们降低“负样本太简单”的问题，但不能给出无偏对比估计。\(B=1\) 时插入依赖历史 fresh 行，队列未满时精确旁路；DDP 下各 rank 用同一组 all-gather 全局行更新，但浮点边界可能让阈值附近的插入不一致。当前 cf bank 没有与当前 query 做 image/caption ID 对齐，同一配对样本在窗口内重复出现时可能被误当错误源；teacher audit 的 teacher/student 行是 rank-local 采集，DDP 下不做跨 rank 合并；3d 的 hard-pair token bank 只存源图像 token，3f 的对称 bank 只存源文本 token，容量都很小且只在 B=1 有定义；counterfactual tuple 存储尚未实现。

**5. C197 短程实验裁决（2026-12-11）。** 四臂 control / conditional+source-margin / +teacher-gate / +hard-pair-token 均从 c66 初始化完成 100 optimizer steps、\(B=1,g=4\)。机制均实际激活：source margin 99 个记录步有效，gate 两方向分别在 47/31 步非零屏蔽，token 路由 99 步有效且使用 16 源；但双 eval 窗口没有跨窗口一致的检索或 CE 改善。memory/gate 的 source256 `other−own` 从 control 的正值转为负值，pooled 与 sample-contrast 投影头检索均接近随机，token 臂没有增量。故**不扩到 200/300 步、不转默认、不继续扫同一权重/阈值**；本组构造保留在 DEV，结论仅限单 seed、100 步和当前数据/探针，不证明长训或其他数据无效。原始证据与数值见本地 `experiments/2026-12-11_c197-conditional-memory-ab/README.md`。

**6. 实现。** `model/conditional_memory.py`（`FIFOBank`/`ReservoirBank`/`HardPairTokenBank`/`TeacherRecordBank`/`ConditionalSampleMemory`，含 `cf_image/cf_text` 教师 aux 与 teacher anchor/audit）；`model/sample_contrast.py` 的 `source_margin_loss`（可选 teacher gate）；`training/losses.py` 的 `hard_pair_token_routing_loss`（3d）与 `hard_pair_text_token_routing_loss`（3f，复用 `HardPairTokenBank` 存文本源 token）；`model/config.py` 的 `conditional_memory_*`、`source_margin_*`、`teacher_audit_*`、`hard_pair_token_*` 与 `hard_pair_text_token_*`（默认关闭）；`training/losses.py` 用 `contrast_queue` 拼接 fresh+hard、用 `stats_queue` 做 anti、用 `cf_*` 做 source margin、采集 teacher/student 审计行与两个方向的 token replay；`model/jepa.py` 的 `commit_sample_queue` 在 optimizer step 末提交 `hard_pair_token_bank` 与 `hard_pair_text_token_bank`。单测覆盖 fresh/hard/stats 分离、阈值、年龄、簇配额、状态恢复、B=1/g=4 前反向、source margin 排序/旁路/教师 gate、teacher anchor/audit、假负例计数、3d hard-pair token 路由与 3f 对称重建路由；两个 `min_count` 都在快照前生效。从不含新 bank 的旧 checkpoint 初始化时，`conditional_memory.*`、`hard_pair_token_bank.*` 与 `hard_pair_text_token_bank.*` 作为空运行状态允许缺失；其他权重仍按原规则校验。

<a id="sec-2.2.38"></a>
#### 2.2.38 冻结教师线性 key 映射（P0 frozen bank；默认关闭）

> **状态（2026-12-13）：P0 冻结 bank 头已训练；固定 eval 集 holdout 从 100 步的 10.68%/8.74%（margin 0.0916）单调升到 400 步的 **20.39%/16.50%**（margin 0.1275）；旧 4.85%/0.0783 是随机头加载错误，旧 14.56%/7.77 是另一个 eval draw。`fbkey_fix`（100 步、内容 query）key 空间 1.94%/2.91%、内容 direct 0.97%、contrast 围绕 \(\ln257\)，仍低于门禁；400 步 bank 头则作为 opt-in 样本级接口（§2.2.38 第 7 条）。默认关闭，不进入主路径。**

**1. 定义。** 冻结教师最终 pooler 为 \(t^I,t^T\in\mathbb R^D\)（\(D=768\)）。P0 bank 用共享无 bias 线性头 \(W\in\mathbb R^{d\times D}\) 在 detach 的冻结特征上训练 balanced SigLIP + 队列中心化（§2.2.36 4f）；训练后固定 \(W\)，定义教师 key
\[
k^I=\mathrm{norm}\big(Wt^I-\mu_k^I\big),\qquad
k^T=\mathrm{norm}\big(Wt^T-\mu_k^T\big),
\]
其中 \(\mu_k\) 是 key 队列均值（detach，不含当前行）。学生内容 pooled \(z^I,z^T\) 经可训练无 bias 线性头 \(P\in\mathbb R^{d\times d}\) 得 query
\[
q^I=\mathrm{norm}\big(Pz^I-\mu_q^I\big),\qquad
q^T=\mathrm{norm}\big(Pz^T-\mu_q^T\big),
\]
损失为 \(\mathcal L=\tfrac12[\mathrm{InfoNCE}(q^I,\mathcal K^T)+\mathrm{InfoNCE}(q^T,\mathcal K^I)]\)，正样本是同一配对样本的 key，负样本来自 FIFO。\(W\) 从已有 ckpt 恢复并冻结（buffer `teacher_global_proj`），只有 \(P\)（`teacher_key_head`）接收该损失梯度。

**2. 命题。**

- **(P1) 固定 key 的排序目标。** \(W\) 固定后 key 几何不随学生漂移，§2.2.36 命题 A（中心化是逐 query 偏置）、B（margin 保持）、C（有限 logit 下 softplus 无零解）逐条适用。Lean 对应 `centered_inner`/`margin_preserved`/`softplus_pos`。
- **(P2) margin 保持的定量门槛。** 400 步 P0 bank 头在固定 eval 集 holdout 的 own−other 为 \(m=0.1275\)（100 步为 0.0916）。若学生 query 与理想 query 的单位误差 \(\|q-u\|\le\varepsilon\)，Cauchy–Schwarz 给出每个内积的扰动 \(\le2\varepsilon\)，保序需
  \[
  2\varepsilon<m \quad\Longrightarrow\quad \varepsilon<0.0637 .
  \]
  `sharednp` 1600 步的 \(\cos\approx0.86\) 对应单位误差 \(\sqrt{2(1-0.86)}\approx0.53\)，比该门槛大一个量级。故本实验检验的不是“key 是否够强”，而是“内容表示能否把映射误差压到 \(0.064\) 以下”。
- **(P3) 信息上限。** \(W\) 是 \(t\) 的确定性函数，不增加关于配对身份的信息；若内容 pooled \(Z\) 在给定预算下不含可提取的配对身份（P0 阶梯与 1600 步 `control` 的 train cross \(R^2\approx5\%\)），任何线性 \(P\) 都不能凭空恢复。该结论是数据处理的直接推论；它不证明有限样本下不可学，只说明上限来源。

**3. 实验与门禁。** `fbkey`：c66 init、0.3B、B=1/g=4、Flickr-only、100 步；`teacher_global_token=1`，`teacher_global_proj` 从 `fb_s100.pt` 的 `frozen_bank_head.shared_proj.net.weight`（\(256\times768\)）复制并冻结；`teacher_key_contrast_weight=1.0`、`infonce`、shared linear、queue 256、min_queue 32、temperature 0.07、bias 0、center。对照 `fbkey0` 同 R、同配方、weight 0。主指标沿用 §2.2.36：**内容 direct（103 候选）≥3%** 且 self \(R^2\) 下降不超过 0.05、token 能量不塌缩；同时报告 key 空间 holdout 检索（g-key 臂为 0–1%）作为诊断。未过门禁则否定本族，不再扫 key 头/权重/队列。

**4. 边界与不声称。** \(W\) 只在 400 个配对样本上训练，0.0916 是固定 eval 集 holdout 估计（all 0.0969），不是语义真值；key 与 \(g\) 同源（教师最终 pooler），不是新信息源；\(P\) 空间对齐不等于原始 \(Z\) 余弦对齐，也不等于 encoder 核心学到身份；内容 direct 与 key 空间检索必须同时报告；不声称语义 grounding、跨数据域泛化或长训收益。

**5. `fbkey` 100 步结果（2026-12-12，否定）。** 两臂同一 c66 初始化、同一冻结 \(R\)（`fb_s100.pt` 的 `frozen_bank_head` 权重）、\(B=1,g=4\)、100 步：

| 臂 | 内容 direct holdout i2t/t2i | 内容 cross \(R^2\) holdout | 内容 self \(R^2\) | key 空间 holdout i2t/t2i | key own−other |
|---|---:|---:|---:|---:|---:|
| `fbkey0`（weight 0） | 1.94% / 0.97% | 0.0088 / 0.0120 | 0.278 / 0.319 | 不适用（无 query 头） | — |
| `fbkey`（weight 1.0） | 0.97% / 0.97% | 0.0130 / 0.0123 | 0.296 / 0.325 | 0.97% / 0.00% | +0.0003 |

- `fbkey_fix`（修复后重跑）的 `teacher_key_contrast` 在 step25/50/75/100 为 4.914/5.629/5.945/5.242，围绕 257 键均匀 floor \(\ln257=5.55\) 震荡，没有下降趋势；训练轨迹有效。
- **key 空间检索（修复后有效）**：holdout i2t（图 query→文 key）**1.94%**（2/103）、t2i（文 query→图 key）**2.91%**（3/103），own−other +0.0085/+0.0052；all 512 约 0.2–0.4%。头确实学到一点配对 margin，但低于 3% 门禁。
- 修复前记录的 0.97%/0.0003 来自随机 `teacher_key_head`（结构匹配 bug），已撤回；内容 direct 与训练轨迹不受影响。
- 训练健康：`jepa` 0.144、`native_pool` 0.676、`var` 1.67、无 NaN/OOM；内容 self \(R^2\) 没有退化。但内容 direct 从 1.94% 降到 0.97%，cross \(R^2\) 仅从 0.0088/0.0120 升到 0.0130/0.0123。
- 结论（内容侧）：**把 key margin 提高到 0.1275（400 步）仍没有把身份写进内容 \(Z\)**；误差门槛 \(\varepsilon<0.0637\) 没有被满足。该结果与 §2.2.36 的 400/800/6400 次采样阴性一致，说明瓶颈是内容表示而不是 key 质量/队列/头容量。key 空间头只学到很小的可迁移 margin，仍不足以检索。
- 诊断：固定 eval 集上 P0 头空间 400 步 holdout 为 20.39%/16.50%（own−other 0.1275），fb head + LN 的 `g_only` 为 9.71%/0.97%，说明 LayerNorm/中心化路径主要损失 t2i 实例方向；这不是内容 direct 的替代。

**6. 可训练 token 读出（§2.2.39 的前置结论）。** 上述否定把唯一未测的表示路径指向“冻结 token 上的可训练池化”：用掩码 attention pooling + 线性投影从冻结 SigLIP token 读出样本向量，key 仍用冻结 \(W\)。§2.2.28 的 `MaskedAttentionPool.lean` 已证权重非负、和为 1、范数界与空掩码零输出；C196 的只读 `token_readout_bound` 给出线性 flatten readout 在 307 train/103 holdout 上 2.91%/4.85%（i2t）的经验上界。该路线只服务样本级读出，不进 JEPA/decoder；若 100 步 key 空间 holdout 仍 <3%，则冻结 token 路线在本预算下也被否定，剩余可靠对齐只有确定性教师 pooler \(g\)。

**7. 样本级接口对照（2026-12-13，opt-in）。** 固定 eval 集 512 对，比较 JL+LN、P0 bank 头及 hybrid；P0 头按 100/200/300/400 步递增（400 次/800/1200/1600 次配对采样）：

| 表示 | 100 步 holdout | 200 步 | 300 步 | 400 步 | 400 步 i2t/t2i 语义 share |
|---|---:|---:|---:|---:|---:|
| `frozen_bank` / `bank_centered` | 10.68/8.74% | 14.56/12.62% | 15.53/16.50% | **20.39/16.50%** | 55.97/48.73% |
| `hybrid_bank_0.5` | 10.68/5.83% | 15.53/15.53% | 15.53/17.48% | **19.42/20.39%** | 55.58/48.14% |
| `g_jl_ln`（旧固定 JL+LN） | 8.74/3.88% | 同左 | 同左 | 同左 | 52.25/22.70% |
| 内容 direct | 0.97/0.97% | 1.94/2.91% | 1.94/3.88% | 1.94/0.97% | 21.14/28.77% |
| 随机 | 0.97/0.97% | — | — | — | 30.62/30.62% |

- `bank_centered = normalize(Wt-μ)`（P0 头 + bank 队列均值，无 LayerNorm）；`hybrid_bank = [bank; 0.5*normalize(content)]`。400 步时 `hybrid_bank` 达到 holdout **19.42%/20.39%**、语义 **55.58%/48.14%**，双向均明显高于随机，是当前最强样本级 Z 接口。
- 100→400 的 i2t 从 10.68% 升到 20.39%，t2i 从 8.74% 升到 16.50–20.39%；曲线在 400 步仍上升，但按预注册上限停止，不做 500 步长训。
- 内容 encoder direct 仍 1.94%/0.97%、语义 21.14%/28.77%（低于随机）：接口收益来自教师 bank 头的线性校准/中心化，不是内容 encoder 学会身份。
- 实现：`model/representation.py:teacher_bank_key`（opt-in）；默认 `hybrid_sample_z` 仍用 JL+LN。它只服务样本级读出/检索，不进入 JEPA/decoder；不声称组合/蕴含语义。
- 边界：bank 头依赖配对采样与 train split 队列均值；换域/长训需重新确认；`hybrid_bank` 的 t2i 20.39% 是 103 候选的小样本估计。

<a id="sec-2.2.39"></a>
#### 2.2.39 冻结 token 上的可训练读出（token readout；默认关闭）

> **状态（2026-12-12）：已实现、默认 `content`；`tokens` 100 步实验已跑并否定（见第 5 条）。** 动机是 §2.2.38 的 `fbkey` 内容侧否定：内容 pooled \(Z\) 无法把误差压到 \(0.0458\) 以下，而冻结 token 的只读线性界在 103 holdout 上仍有约 4.85%/13.59%（teacher token control，见本轮 `readout_fbkey.json`）。本机制不改变 JEPA/decoder，只把样本级 query 换成冻结 token 的可训练池化。

**1. 定义。** 对冻结 SigLIP token 序列 \(z_j\in\mathbb R^D\)（图像 patch / 文本 token，\(D=768\)）和有效掩码 \(m_j\in\{0,1\}\)，可训练读出为
\[
s_j=\frac{\langle q,\mathrm{LN}(z_j)\rangle}{\sqrt D},\qquad
w_j=\frac{m_j e^{s_j}}{\sum_{k}m_k e^{s_k}},\qquad
p=\sum_j w_j z_j,\qquad
u=Pp,
\]
其中 \(q\in\mathbb R^D\) 是每模态独立的可训练 query，\(P\in\mathbb R^{d\times D}\) 是无 bias 线性投影。\(u\) 作为 §2.2.36/§2.2.38 教师 key 的 query，key 仍是冻结 \(W t_{\text{pooler}}\)。全空掩码行输出零，损失按 paired 旁路；B=1 逐样本 softmax，不使用任何 batch 统计。

**2. 命题（核心已在 Lean 中）。**
- **(P1) 凸组合。** 非空掩码下 \(w_j\ge0\)、\(\sum_j w_j=1\)，故 \(p\) 位于有效 token 的凸包内；全空掩码时 \(p=0\)。Lean：`MaskedAttentionPool.alpha_nonneg` / `alpha_sum_one` / `pooled_of_mask_zero`。
- **(P2) 范数界。** \(\|p\|\le\sum_j\|w_j z_j\|\)，即读出的范数不超过逐 token 范数的加权平均。Lean：`MaskedAttentionPool.norm_pooled_le`。该界不证明检索收益或梯度有界。
- **(P3) 存在性，不保证可学。** 教师最终 pooler 本身就是“attention pooling + LN + MLP”的输出，因此存在一组 \((q,P)\)（以及更强的 MLP 形式）使 \(u\) 接近教师 key；这是存在性陈述，不证明 400/1600 次采样内优化可达，也不证明误差能压到 §2.2.38 的 \(0.045\) 门槛。
- **(P4) 信息边界。** 读出只使用冻结 token，不能增加 token 中不存在的信息；C196 的线性 flatten readout 2.91%/4.85%（i2t，307 train/103 holdout）是经验参照，不是定理上界。本轮 `readout_fbkey.json` 的 teacher token control 为 4.85%/13.59%（i2t/t2i），说明 token 中仍存有可线性提取的跨模态身份。

**3. 实验与门禁。** `tokenread`：c66 init、0.3B、Flickr-only、B=1/g=4、100 步；`teacher_global_token=1`，`teacher_global_proj` 复制 `fb_s100` 的冻结线性头；`teacher_key_contrast_weight=1.0`、`infonce`、queue 256、min_queue 32、temperature 0.07、bias 0、center、`--teacher-key-query-source tokens`。主指标：**key 空间 holdout i2t ≥3%** 且 own−other >0；同时报告内容 direct、self \(R^2\)、token 能量与训练健康。若 100 步达标，扩到 200/300/400；若仍 <3%，则冻结 token 路线在本预算下否定，停止该族，不再扫 pooling 结构/权重。

**4. 边界与不声称。** 读出读取的是冻结教师 token（与学生前端同源），不是共享 core 的输出；它只服务样本级读出/检索，不进入 JEPA 目标、掩码重建、reader 或 decoder，因此不构成全图泄漏。读出空间对齐不等于原始 \(Z\) 余弦对齐，也不等于 encoder 核心学到身份；不声称语义 grounding、跨域泛化或长训收益。单 seed、100 步、单一 Flickr 域。

**5. `tokenread` 100 步结果（2026-12-12，否定）。** c66 init、\(B=1,g=4\)、100 步：`teacher_key_contrast` 在 step25/50/75/100 为 5.566/5.570/6.070/5.031，围绕 \(\ln257=5.55\) 震荡，无下降趋势；key 空间 holdout i2t/t2i = 0.97%/0.97%（随机 0.97%），own−other 仅 +0.0040/+0.0053；内容 direct 0.97%/0.97%，cross \(R^2\) 0.0079/0.0116，self \(R^2\) 0.280/0.319；`jepa` 0.229、`native_pool` 0.407、`var` 1.35，训练健康。对照：只读 teacher token 线性 control 为 4.85%/13.59%，说明 token 中有可线性提取的身份；但 400 次采样下的单 query attention-pool + 线性投影没有学出来。**裁决：不扩步、不扫 pooling 结构/权重，冻结 token 路线在当前预算下否定；剩余可靠样本级对齐仍是确定性教师 pooler \(g\)。** 该否定不覆盖 6400 次采样、更强读出（多头/MLP）或从教师 pooler 初始化的变体。

<a id="sec-2.2.40"></a>
#### 2.2.40 样本条件 latent cross-attention 读出（新建样本级配置默认；工程选择，非对齐验证）

> **状态（2026-12-12）：C205 外部冻结 token 探针为阴性；用户明确决定仍将其设为新建运行的样本级读出默认。** 它只在样本级对比/教师蒸馏/teacher-key/source-margin 等分支实际创建，不进入 JEPA、reader、decoder、Flow 或生成主路径；没有样本级读出需求的纯 JEPA 运行不创建该模块。此默认**不得**被表述为“已证明改善对齐/检索/收敛”。

**1. 定义。** 对有效 token \(h_j=\mathrm{LN}(z_j)\) 与掩码 \(m_j\)，先计算逐样本 masked mean \(\bar h\)。每个 latent query \(q_k^{(0)}\) 接收低秩条件偏置
\[
\Delta q_k=W_{up,k}\,\mathrm{GELU}(W_{down}\bar h),\qquad
q_k=W_Q(q_k^{(0)}+\Delta q_k).
\]
第 \(a\) 个注意力头使用 \(K=W_Kh\)、\(V=W_Vh\)，对同一源序列做 masked softmax；各 query/head 的 context 拼接头后对 \(k\) 等权平均，得到 \(p\in\mathbb R^d\)。`q_up` 零初始化，因此训练第一步的条件偏置为零；全空有效行先以安全掩码避免 NaN，再由 `has` 将 \(p\) 显式置零。无 batch/队列统计，B=1 有定义。

**2. Lean 已验证的有限性质。** 固定样本后，无论条件 query 是常数还是 \(\bar h\) 的函数，每个 query/head 的分数都是有限实数；复用 `MaskedAttentionPool.alpha_nonneg` / `alpha_sum_one`，权重非负且和为 1。多个 query 的等权平均系数仍非负且总和为 1（要求 `num_queries>0`）。空掩码的底层 pooled 为零；生产实现另显式清零整行。对应 `ConditionalCrossAttentionPool.lean` 的 `weights_nonneg`、`weights_sum_one`、`averagedAlpha_nonneg`、`averagedAlpha_sum_one`、`empty_mask_output_zero`。

**3. 精确边界。** 凸组合作用于 **\(V\) 投影后的 value 向量**，不是未经变换的原始 token；多头拼接/平均和后续消费头不改变这一权重结论。Lean 不证明条件分支梯度非零、query 会学到区域选择、检索/教师匹配/收敛/GPU 性能，也不证明语义 grounding。条件只来自源模态自身；它不是以干净目标模态 token 为 query 的 target-query reader，后者会引入答案泄漏，不属于本节。

**4. C205 经验证据与默认 override。** 同一 C66 final-Z 缓存、307/102/103 切分、150 步外部读出拟合：mean/static/conditional 的 cross holdout mean top1 分别约 2.4–4.4% / 1.0–4.4% / 1.9–3.9%；conditional 未达预注册 ≥10% 成功线，也未稳定超过 mean/static。self 正对照中 text 三者约 91–94%，image conditional 仅 42%（mean 88%、static 67%）。因此默认化是用户在阴性结果后的明确工程选择，目的是让后续样本级实验统一使用该函数类；它不是新的对齐机制或成功证据。

**5. 配置、恢复与代价。** `sample_pool_kind=crossattn`，`sample_pool_num_queries=4`、`sample_pool_heads=4`、`sample_pool_cond_rank=32`；`attn`/`mean` 仍可显式选择。`config_from_checkpoint` 对缺少 `sample_pool_kind` 的旧 cfg 迁移为 `mean`，保持历史实际路径；类型或 query 数/rank/heads 导致键/形状不匹配时整块丢弃并从当前初始化重建。参数独立进入 `sample_pool` 优化器组，沿用 `sample_pool_lr_scale`（默认 10）。逐样本成本为 \(O(Nd^2+N K d)\) 的 QKV 投影与 \(O(NKd)\) 注意力，显存随 \(B N K h\) 注意力分数增长；不使用 batch 负样本或跨 step 状态。按当前 preset 的 \(d\) 计算，新增参数约为 tiny 0.023M（d=64）、small 0.071M（128）、0.3b 0.240M（256）、1b 0.874M（512）、3b 1.900M（768）、7b 3.320M（1024）；B=1、N=256、K=h=4 时单份注意力分数仅 4096 个元素，实际训练还需保存 softmax/上下文与 QKV 激活，不能把该数字当作总显存。CPU tiny/small 与 GPU 中大型共用同一实现，走成熟 `einsum + softmax + Linear` 路径；尚未做远程 GPU 吞吐基准，不宣称已验证加速或显存最优。

<a id="sec-2.2.41"></a>
#### 2.2.41 共享 caption 内容 token 袋辅助预测（C209；默认 0，100 步未通过）

> **状态（2026-12-12）：有限 Lean 核心、CPU B=1/g=4/恢复测试和远程两臂 100 步已完成；`w=1.0` 配方未通过外部泛化验收，不转默认、不扫权/延长。** 本节的词表是当前 tokenizer 的离散 id 集合，不是在共同连续 \(Z\) 内引入码本、量化或语义瓶颈。它只增加样本级辅助读出，不改变 JEPA、reader、decoder、Flow 或 M̄ 的输入。

**1. 目标与增量。** C207 的独立 Flickr test 显示，冻结图像 final pooled Z 经外部 ridge 对 caption 内容词袋有高于频率先验和目标置换 null 的可泛化预测力，但直接 Z 的实例检索仍接近随机。本机制检验能否通过一个**共享输出的多标签词义预测任务**把该可预测子空间直接训练进 pooled Z。它不是多正例 InfoNCE，不把其他 caption 当负例，也不要求两条序列的 token 一一对应。

**2. 定义。** 对 batch 第 \(b\) 条样本，干净文本 id 为 \(t_{b\ell}\)，有效位 \(m_{b\ell}\)。排除 `pad_id`、`mask_id` 与配置显式给出的 `text_special_token_ids`，定义

\[
\mathcal C_b=\{\ell:m_{b\ell}=1,\ t_{b\ell}\notin\mathcal S\},\qquad
y_{bv}=\mathbf 1[\exists \ell\in\mathcal C_b:t_{b\ell}=v],\quad v\in\mathcal V.
\]

目标由**未 mask 的原始文本**构造；不得使用 `txt_masked`。同一 token 重复出现只记 1，因此是集合/多热，不是词频或 TF-IDF。若 \(\mathcal C_b=\varnothing\)，该样本的文本行和图像行都不进入 BoW 损失；不能把空目标当作全零标签训练。其他基础损失仍按各自协议运行。

令 \(p_b^I=\operatorname{pool}(Z_b^I)\)、\(p_b^T=\operatorname{pool}(Z_b^T)\) 为现有样本级读出（mean 或显式 sample pool），共享头为

\[
u_b^m=W p_b^m+b,\qquad W\in\mathbb R^{|\mathcal V|\times d},
\]

并使用数值稳定的 binary cross-entropy：

\[
\ell_{bv}=\operatorname{softplus}(u_{bv})-y_{bv}u_{bv},\qquad
L_b^m=\frac1{|\mathcal V|}\sum_v\ell_{bv},\qquad
L_{\rm BoW}=\frac1{|B_I|}\sum_{b\in B_I}L_b^I+
\frac1{|B_T|}\sum_{b\in B_T}L_b^T .
\]

实现只在“图像有效且文本内容集合非空”的同一批行上分别求两个模态的均值，再将两项相加；空内容目标在两侧都跳过，不能把全零占位当成全负 caption。损失不按目标正标签数归一化，避免稀有词/长 caption 改变尺度。总损失权重 \(w_{\rm bow}\) 默认 0；只有 \(w_{\rm bow}>0\) 才创建头与前向。

**3. 有限命题与 Lean 证据。** `CaptionBagObjective.lean` 已实际编译通过，证明：

- `softplus x = log(1+e^x) ≥ 0`，且 `softplus x-x=log(1+e^{-x})`，所以 \(y\in\{0,1\}\) 时 \(\ell(y,x)\ge0\)；
- `HasDerivAt` 给出 \(\partial_x\ell(y,x)=\sigma(x)-y\)，负标签梯度严格为正、正标签严格为负；
- 空列表损失为 0，列表损失逐项非负；两个模态共享同一标量 logit 时导数相加。

对应定理为 `bce_nonneg`、`hasDerivAt_bce`、`bce_derivative_sign`、`listLoss_nil`、`listLoss_nonneg`、`shared_head_two_modalities_derivative`。这些只覆盖有限标量/列表代数与局部导数；不证明矩阵乘/池化的完整 autograd、参数梯度非零、共享头不会产生模态冲突、泛化、检索、语义、收敛或反塌缩。

**4. 小 batch、checkpoint 与代价。** \(B=1,g=1\) 时每个非空 caption 仍有完整 \(|\mathcal V|\) 个 BCE 坐标，因此损失有定义，不需要队列、跨 step 记忆、负样本或 DDP gather；梯度累积仍遵循训练循环的 microbatch 等权平均，而不是全窗口 token 加权。文本空集合必须返回与当前文本 pooled Z 相连的精确零并记录跳过计数，不能伪造全零目标。头参数与优化器状态正常保存/恢复；旧 ckpt 没有该头且新配置关闭时不得报缺失，开启时按显式初始化处理。词表大小由 tokenizer 元数据确定；更换 tokenizer 必须视为输出形状/语义变化，不能静默加载不兼容头。

新增参数为 \((d+1)|\mathcal V|\)。LLaDA 约 126k 词表、\(d=256\) 时约 32.3M；C200/C209 实际使用 SigLIP `V=256000`、\(d=256\)，因此约 65.79M，属于显著但仍小于 0.3B 主干的输出成本；可通过仅对有效目标/候选词计算或低秩因子降低，但首版不做这些改动，也不声称已优化。每 microbatch 需保存 \(B\times|\mathcal V|\) logits 与 BCE 激活；B=1 时约 126k 个 fp32 目标/logit，显存远小于主 decoder 的同词表 LM head，但不能忽略。GPU 路径使用现有线性层与 fused `binary_cross_entropy_with_logits`，CPU tiny 使用小词表测试。

**5. 严格边界与验收。** 词袋丢失词序、句法、实体关系、否定、组合与区域对应；高频词即可降低 BCE。干净文本侧的自预测不等于跨模态对齐，图像侧预测也只证明该 caption 的词元集合可从图像 pooled Z 解码。图像 pooled Z 不能恢复已被前端/core 丢弃的信息；共享头只能塑造保留下来的方向，不能凭空恢复信息。不得把 BCE 下降、训练 caption 拟合或高频词 top1 当作实例身份、人工语义或 grounding 证据。

C209 的预注册验收以独立 Flickr test 的外部概念 MAP、频率先验/置换 null、去高频词后的非自身 caption 重叠为主，并同时报告 exact-pair 与多 caption 画廊、self/cross 几何、token 能量/PR/dead 和 B=1 稳定性。只有外部泛化与健康边界同时改善才考虑保留为 DEV 工具；是否转默认另需独立 seed/数据域与长一些预算的证据。

**6. C209 百步 A/B 结果（无泛化收益，停止当前配方）。** 从 p0h_s400 初始化，0.3B、B=1/g=4、seed42、100 步，均为 `sample_pool_kind=mean`。先行 \(w=1\) 臂与 control 同码，BCE 从 1.450 降至 0.238（img/txt≈0.125/0.113）；预注册 \(w=0.05\) 臂使用空目标双侧跳过修复后的代码，BCE 降至约 0.480。每臂从自身 checkpoint 重新导出 val512+test512，并用同一英文内容词协议在 val 的 409 行拟合后测独立 test512：control/w1/w0.05 的图像 final MAP 为 **0.21567/0.21766/0.21615**，文本为 **0.30814/0.30938/0.30878**；相对 control 的图像增量仅 +0.00199/+0.00048，去 top50 词重叠为 27.34%/25.20%/26.56%，均未达到 +0.02 MAP 与 +5 pp 的预注册提升门。实例检索仍随机；w1 跨模态平均余弦升至约 0.93 而 own−other 仅约 0.0005，self 教师 \(R^2\) 基本不变，序列 PR 上升但 token std/残差能量下降且 dead=0。**裁决：当前全 token-id 词袋 + 共享线性头 + pooled mean + 100 步配方不转默认、不扫权、不延长。**

**7. 证据更正与边界。** 旧稿曾引用 control 0.210→w1 0.155、文本 0.263→0.094 和去高频词大幅下降；复核发现对应 `val1024_test512.npz` 的前 1024 行并非 C209 两臂特征，而是 C206/C200 初始化特征，故这些数字及“独立 test 显著恶化”的表述全部撤回。它们只保留为 INVALID 审计文件，不进入裁决。当前结论是**没有可测泛化收益**，不是“已证明跨测试集一致退化”。该否定不覆盖其他人工概念/短语目标、词频校准、区域对应、接口-only 训练或其他初始化/权重；这些都需要新假设与独立门禁。

<a id="math-L3710"></a>
<a id="sec-3.1"></a>
### 3.1 从共享性假设到硬对齐

(A1) 共享性至今是纸面假设：$Z = E(W)$ 里，图像、视频、文字都应该是同一世界状态的不同渲染。本节把它变成可检验的实现——不是 CLIP 式软对齐，而是"编译到同一 IR、可互相解释"的硬对齐。

<a id="math-L3714"></a>
<a id="sec-3.2"></a>
### 3.2 编译器/解释器与交叉掩码（plan P6）

> **2026-12-05 变长迁移说明：** 本节的“等长 $Z$ 直接双向解码”和“图文拼接进同一交叉掩码预测器”是旧实现/概念方案。当前 `cross_mask_predictor` 置空，跨模态重建与条件预测由独立长度的 target-query reader 承担；条件文本 CE 只监督实际被替换且有效的位置。新条件目标须遵守 §2.2.17 的 source valid、空集合和无干净答案泄漏契约。下面的硬对齐与命题 6 只保留为设计动机和训练动力学假设，不能作为质量或收敛保证。

**编译器/解释器框架。** 每个模态有前端编译器（encoder）与后端解释器（decoder），共享同一中间表示 $Z_m\in\mathbb R^{L_m\times d}$：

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
> *(Lean 状态：⚠️ 设计断言（训练动力学），非可形式化定理，同命题 7/8/9，见 §1.0 对照表与 §1.0 的设计断言说明。)*

**数据形态。** 图文对 → 状态空间 $Z$ 对齐（描述角色）；图-指令-图三元组 → 算子空间 $\Omega$ 对齐（指令角色）。纯文本语料无世界状态观测，无法提供对齐。

**课程投喂与锚定对齐。** 对齐本质是让各模态编码器在共享坐标系 $Z$ 上收敛到一致，投喂顺序决定"这个坐标系由谁先锚定、其余如何对齐"。这是一个分布式共识问题：$K$ 方无领导协商（混合随机同时训）一致化慢，先让一个锚模态选出 $Z$、其余 $K-1$ 方各自向固定锚对齐，则退化为 $K-1$ 个目标明确、彼此独立的收敛，更快。三个机制：

- **锚点效应**：先有成熟锚（数据最丰富、结构最清晰的模态，通常图文）再对齐，比同时从零抢坐标系快；
- **梯度干扰**：多模态同时训时各模态在共享 $Z$ 上的梯度互相冲突，顺序投喂降低同时干扰；
- **课程难度**：对齐难度随模态而变（命题 4 不对称）——连续通道（图像，近无损）易、离散通道（文字/语音 RVQ，有地板）中、稀疏高噪通道（触觉）难，先易后难符合课程学习。

但**锚定 ≠ 冻结**：过早硬冻结会让 $Z$ 过拟合到锚模态、后续模态挤不进去。最优是**锚定 + 软化**——$Z$ 不冻结，而是低学习率 / EMA 式缓慢漂移，既保留旧对齐又缓慢扩展容纳新模态（冻结是 EMA 在 $\mu=1$ 的硬极限，见 §2.2.3）。实践：锚模态选图文（或复用预训练视觉/语言模型）；课程顺序连续 → 离散 → 稀疏；用损失加权 + 学习率调度实现软锚定（锚模态低 lr、新模态高 lr）；避免极端分阶段（灾难性遗忘）与纯随机混合（无锚收敛慢）。

<a id="math-L3780"></a>
<a id="sec-3.4"></a>
### 3.4 多模态硬对齐的训练策略（PAC）

> **2026-12-05 迁移边界：** 本节关于 PAC 加权和共享核心的一般讨论仍可作为调度前提，但其中 DINO/CLS 全局对齐、pooled Gram 和“冻结 \(Z\)”的具体实现已不再是当前全部事实。模型与训练主路径已移除 `model.align` / `model.embed` / `cls_readout` 及其 pooled 损失；当前由 token 级 JEPA、条件 reader、有效 token 反塌缩和同模态 dense Gram 共同塑造 Z。新的跨模态 token/集合级软对齐与检索目标仍未形成完整契约，因此下面涉及 DINO/CLS 全局对齐的“默认已实现”措辞只表示迁移前历史。旧实现偏离审计已迁至 [archive §3.4.1](archive.md#sec-3.4.1)。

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

**分层 lr（软锚定）**：锚编码器低 lr、新编码器高 lr（默认 $3\times$，可由 `pac_new_lr_scale` 覆盖）、$Z$ 层 S2 起 ×0.1（`pac_z_lr_scale`；当前训练循环没有另实现 cosine decay，实际 lr 以参数组配置与调度代码为准）。这一比例是设计断言，不是收敛或对齐定理。**2026-12-12 C218 在从零 d256、B=1/g=4、恢复默认谱势/escape/高阶项的 100 步配方中，仅将 `pac_z_lr_scale` 从 0.1 改为 1.0；实测 step50–89 shared lr 保持 2e-4，但 step100 image top1/PR/std≈0.696/0.00686/0.160，与 C214 的 0.715/0.00681/0.166 基本汇合，文本 PR 略降、CE32 无正确源优势。故“未平稳时 shared-lr 提前下降是 C214 step75 反复主因”的具体解释未获支持；不扫 lr、不扩步。该单 seed 短训不证明 lr 无关或其他调度无效。** 2026-12-06 的 0.3B/B=1/g=4/seed42/30 步诊断中，默认 3× 与 `psi_h_var` 消融均在 step14 更新后出现文本 JEPA 固定探针从约 0.05 突增至 1.2–1.5、余弦由正转负；仅把新模态参数组倍率改为 1×（C6=0.05，其余不变）后，同一 step14/15 不再反转，step30 训练文本 JEPA≈0.0149、cos≈0.985、grad norm≈1.70。该结果只支持“3× 新模态更新在该短程配置下可触发文本表示突变”的单 seed 因果证据；无 C6 的 1× seed42 100 步后续在 step95 又出现文本 JEPA≈1.21 的尖峰，图像 JEPA 在 step100 升至≈0.099，held-out 谱与配对均未改善，因此默认仍为 3×，不能把 1× 称为稳定修复。它不证明其他 seed、1B 或更大模型上的行为，也不证明跨模态配对改善；详见 [更新响应报告](../experiments/2026-12-06_update-response/README.md)。

**锚预训练的蒸馏预热。** S0 可用成熟多模态模型（CLIP/SigLIP）加速，但**蒸馏只解决语义先验、替代不了可还原 $Z$**（CLIP 是软对齐、不可互相还原）：

1. **权重初始化**（最省）：CLIP 视觉/文本 encoder 初始化 $E^I,E^T$（加投影适配层）；
2. **关系蒸馏**（推荐）：匹配相似度矩阵而非锁死表示值，$$\mathcal L_{\text{distill}}=\mathrm{KL}\Big(\text{softmax}(\text{sim}_s/\tau)\,\big\|\,\text{softmax}(\text{sim}_t/\tau)\Big), \tag{22}$$ 维度/结构不必一致，只继承"谁跟谁配"；
3. **软标签混合**：$\mathcal L=\mathcal L_{\text{recon}}+\beta\,\mathcal L_{\text{distill}}$，$\beta$ 随训练衰减。

主损失始终是双向重建（§3.2 式 17）——蒸馏只做预热，双向重建压实成可还原 $Z$。

<a id="math-L3844"></a>
<a id="sec-3.4.2"></a>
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

**M̄ Δ 作为附加保守条件（合成门控；非平稳性证书）。** 上述 $\text{drift}_t$ 只衡量目标编码器输出**质心（一阶矩位置）**的跨步漂移。M̄（增量记忆）还维护双时间尺度 EMA 矩（`mbar_ema_fast_alpha` / `mbar_ema_slow_alpha`，见 §2.2.14 BatchRobustRefactor 与 DS-1/DS-2），其差
$$\Delta_m(t)=\bar\sigma_{\text{fast}}(t)-\bar\sigma_{\text{slow}}(t),\qquad \bar\sigma=\tfrac1d\sum_{j=1}^d\sigma_j$$
取自 [`CumulativeMemoryBank.health_diagnostics`](file:///home/simon-ma/JEPA/model/cumulative_memory.py)，尝试衡量**总标准差尺度**的变化。**这里的 DS 解释必须收窄**：DS-2 只证明同一标量观测最终恒定时两个普通 EMA 的差趋于 0；DS-1 只证明同初值、分段恒定标量阶跃下快慢差的方向。当前 $\Delta_m$ 还经过矩阵 Chan-EMA 的均值差交叉项、$C/n$ 与平方根，因此不能直接声称“无真实分布漂移时 $\Delta_m\to0$”（有限样本噪声也会使它不趋于精确 0），更不能声称“有漂移时方向必然一致”或“$|\Delta_m|<\delta$ 是方差尺度平稳的充分证书”。它只是一个可计算的启发式观测；$\text{drift}_t<\varepsilon\wedge|\Delta_m|<\delta$ 也不等于“$Z_{\text{tgt}}$ 分布全面平稳”。把它合取进 S3 推进判据：
$$\text{advance\_S3}(t)\iff \bigl(\text{drift}_t<\varepsilon\;\wedge\;|\Delta_m(t)|<\delta\bigr)\;\vee\;\bigl(t\ge t_{\max}\bigr),$$
仅在 `curriculum_dynamic_gating=True` 且 `curriculum_use_mbar_delta=True` 时启用（`curriculum_use_mbar_delta=False` 时 $|\Delta|$ 项不出现，逐字等价上一节的质心漂移门控）。

两条安全性质（与质心漂移门控同构，逻辑上是合取的单调性，已在 Task 2 形式化）：
- **不误推进（仅指调度逻辑）**：条件 $\text{drift}<\varepsilon\wedge|\Delta|<\delta$ 比单独 $\text{drift}<\varepsilon$ **更严**，故在同一时刻、同一基础门控下，合取只可能**延迟** S3；$|\Delta|\ge\delta$ 时即使质心判据满足也不提前推进。这里的“不误推进”是 `combined_stricter_than_base` 的逻辑结论，**不是对 $\Delta_m$ 诊断正确性的证明**：$|\Delta|<\delta$ 时仍可能存在未检出的均值漂移、样本内塌缩或高阶退化，$|\Delta|\ge\delta$ 也可能只是噪声或组间均值效应。“方差尺度漂移会直接导致 Ψ 改端最优解漂移”同样**未由 Lean 证明**：现有 Ψ 定理只接收标量目标序列 $z_{\text{tgt}}$ 的逐步漂移，并未把 $\Delta_m$ 或二阶矩连接到该序列。因此这里只能把门控视为保守调度启发式，不能声称其数学必要性、平稳充分性或抗塌缩有效性已证。
- **必前进**：$t\ge t_{\max}$ 回退强制推进不变，保证不因 $|\Delta|$ 数值噪声永不达标而卡死整个训练。

**回退安全。** 若用户置 `mbar_ema_fast_alpha=0` 或 `mbar_ema_slow_alpha=0` 关闭双时间尺度（回退单一 EMA），则 $\sigma_{\text{fast}}=\sigma_{\text{slow}}\Rightarrow\Delta_m\equiv 0<\delta$，门控退化为仅质心漂移——不误推进、不卡死。故 $\Delta$ 接入在任何配置下都是安全的保守加强，不会破坏旧 run 的 resume。

> **〔设计断言〕** $\delta$（`curriculum_mbar_delta_eps`）为方差尺度平稳阈值，未形式化；$\Delta_m$ 量级随 $d$ 与表征尺度变化，是否需按 $d$ 归一化由 tiny/1b 冒烟标定。$\varepsilon$（质心）与 $\delta$（尺度）的相对取值也是工程权衡。

**共享主干下的适配。** `share_trunk=True` 时锚/新模态共享产生 $Z$ 的主干，只有薄前端接口私有。因此 PAC「冻结已有 $Z$」退化为：新模态接入时只新增薄前端接口（高 lr），共享主干与已有薄接口保持低 lr（软锚定），$Z$ 不硬冻结——与「锚定 ≠ 冻结」（§3.2）一致。**〔设计断言〕** 此适配的最优 lr 比例需实验确定。

**模态门控的近似实现。** 真正的单模态前向（按 $p_{\text{anchor}}$ 跳模态）会破坏 `forward_losses` 的张量形状约定；实现上**以 $p_{\text{anchor}}$ 缩放锚/新模态的损失权重**（$w_{\text{anchor}}=p_{\text{anchor}}$、$w_{\text{new}}=(1-p_{\text{anchor}})/(K-1)$）达到「锚梯度主导」的同等效果，不跳前向。**〔设计断言〕** 损失权重缩放与真正跳前向在梯度上的等价性未形式化。当前两模态实现不取 $1/(K-1)$：$K=2$ 时直接使用 $g_A=p_{\text{anchor}}$、$g_N=1-p_{\text{anchor}}$，这是现有代码事实，不表示已证明该权重是最优采样概率。

<a id="sec-3.4.2-c50"></a>
**C50 损失归因与文本目标门控（2026-12-08 审计）。** 令 $a=\texttt{anchor\_modality}$，并定义实际模态门控
\[
(g_I,g_T)=
\begin{cases}
(p,1-p),&a=\texttt{image},\\
(1-p,p),&a=\texttt{text}.
\end{cases}
\]
对 JEPA、recon、cross、cross-pred 等使用 `mscale` 的项，若原始标量为 $c_I,c_T$、配置权重为 $w$，进入 total 的值是 $w(g_Ic_I+g_Tc_T)$，不是 $w(c_I+c_T)$。`parts` 主要保存损失核、原始模态和或已经过部分组合的观测值，**不承诺统一为“未加权且未门控”**；例如 `token_spectral` 已经过 `escale`，部分 PSI/flow/score 观测也已含阶段门。实际总损失贡献的唯一对账口径是 `loss_contrib_*`：它包含配置权重、PAC/Adapt 模态组合、课程门与 DDP `world_size`。

C1 other-source CF 与 C25 zero-utility 都是**文本 target**项，因此其 PAC 系数必须是 $g_T$，而不是固定的 $g_N$。CF 的 `base` 已保存 $w_{\rm CF}g_Tc_{\rm CF}$，total 直接加一次，故其归因因子必须为 1；若归因再乘 $g_T$，只会把 detached 报表写成 $w_{\rm CF}g_T^2c_{\rm CF}$，不改变 total 或梯度。zero-utility 的 `base` 保存 $w_{\rm ZU}c_{\rm ZU}$，total 与归因各通过同一个 $g_T$ 组装一次。对 $a=\texttt{image}$，$g_T=g_N=1-p$，所以默认图像锚定的历史训练 total 不因 C50 的模态映射修正而改变；对 $a=\texttt{text}$ 且开启 CF/ZU 的运行，旧实现错误使用 $1-p$ 而不是 $p$，会改变实际目标，需按新口径重读。该结论只覆盖组装与报表代数，不证明 PAC 本身改善收敛、配对或反塌缩，也不证明未逐一列入的实验项都应使用同一 PAC 门控；C15/C16/C17 等显式规定不经过完整 `mscale` 的项仍按各自契约记录。

`LossAttribution.lean` 只证明上述有限标量恒等式：两种 `anchor_modality` 下 $g_I,g_T$ 的映射、CF 只门控一次的贡献等式、重复门控产生 $g^2$ 的差值恒等式、固定使用 $1-p$ 在文本锚定且 $p\ne1-p$ 时与正确 $p$ 不同的具体 witness，以及原始 $c_I+c_T$ 一般不等于 PAC 加权和的 witness。它不证明完整损失表所有键、DDP 通信、PyTorch autograd、梯度累积、优化器更新或训练收益。Python 回归必须在 B=1 的第二微批、dense/all-mask 有效目标下激活 CF/ZU；首微批 CF 按契约旁路，不能用恒零损失证明门控正确。历史 C21/C27 报表重算见 [C50 报告](../experiments/2026-12-08_c50-loss-attribution/README.md)。

**与既有契约的兼容性。** 本课程只调整训练目标的**启用顺序与权重门控**，不改变模型结构：$Z$ 全程连续（$\rho$ 压缩作用于 token 层，不触及潜空间，§2.6）、不引入语义量化瓶颈、反塌缩约束（方差正则从 S1 即启用）保持不变。$\Psi$ 的收缩性（`Contractive.contraction_comp`）与读端锚定（$L_{\text{stop}}$）保证 S3 开启改端时不动点不漂移出界。**历史实现注记（ρ 子系统已删除）**：以下三道 ρ 门控及 `curriculum_rho_start`/`RhoCompressor` 调度只描述重构前的实现，当前不可作为配置或代码事实引用。当时「先写后压」在课程调度层落地为三道门控——(1) **forward 层** `rho_active`（S1 $t<\rho_{\text{start}}$ 时 ρ 压缩休眠：不丢 token、不产生码率信号，S2 起激活丢 token，[`model/encoder.py`](file:///home/simon-ma/JEPA/model/encoder.py) `RhoCompressor.forward(active=...)`）；(2) **参数层** `rho_memory` 独立分组（S1 冻结 `lr=0`、S2 解冻，[`training/train.py`](file:///home/simon-ma/JEPA/training/train.py) `build_param_groups`/`apply_rho_schedule`）；(3) **损失层** `rate` warmup（`curriculum_gates` 的 `rate` 门控，[`training/losses.py`](file:///home/simon-ma/JEPA/training/losses.py)）。`curriculum_enabled=False` 时三道门控全部旁路，等价旧行为（ρ 全程激活）。

> **形式化边界（诚实，2026-12-04 收紧）。** 已 Lean 形式化：固定系数的引理 1/定理 1、$\Psi$ 与 Flow 的目标漂移传递、$\rho$ 的代数追踪，以及一对相邻阶段在等距追踪下的非 Cauchy。**未形式化**：完整四阶段链、Flow 最优解非 Cauchy 的独立定理、$\rho$ 的移动目标收敛、$\varepsilon$-平稳的充分性、梯度方差收敛速率、平稳性代理统计误差、阶段比例最优值、门控/跳前向的梯度等价性和共享主干 lr 比例。详见 §1.0 与 §3.4.2 的调度边界。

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

<a id="math-L3992"></a>
<a id="sec-3.7"></a>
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

<a id="math-L4149"></a>
<a id="sec-3.7.3"></a>
#### 3.7.3 并行扫描收缩算子（PSCO）：算子迭代的 GPU 加速（备选）

> **2026-12-05 逐 token 推广：** 下文 $h\in\mathbb R^d$、$Z\in\mathbb R^d$ 的公式是单个 token 行或旧 pooled 实现的写法。当前 `PsiLayer` 对每个 $b\ell$ 独立推断 $h_{b\ell}$，不同位置的 $a_{b\ell},b_{b\ell}$ 可以不同，但同一位置在 $N$ 个扫描步内固定。因此仿射闭式、结合律和谱夹层逐行成立，再对 $B,L$ 并行；旧“在 batch 维对 $h$ 做跨样本 VICReg”的公式不能直接当成 $h_{b\ell}$ 的样本级统计，必须先定义有效 token/集合单位。自适早停、DEQ、滚动重规划和完整状态依赖反馈仍未实现。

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

1. **纯 PyTorch log-depth 扫描**（`backend="torch"`）：`psco.associative_scan` 手写 Hillis-Steele，零新依赖，CPU+GPU 通用参考；`dim` 小、短序列下完全够用。C150 将每轮“clone + 原地后缀赋值”改为 `cat(未改前缀, 新后缀)`，不改变下述仿射复合、轮数或因果语义；CPU float64 与 A800 多长度的新旧前向/输入梯度逐位一致，B=1/0.3B/fp32参数+autocast 单 microbatch 两轮 A/B 中位 fwd+bwd 约提速 4.0–6.3%（见 [C150 报告](../experiments/2026-12-10_c150-copy-profile/README.md)）。该实测不覆盖融合核、1B、完整 optimizer step、所有长度或 DDP，也不是新的收敛/反塌缩命题。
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

<a id="math-L4312"></a>
<a id="sec-3.7.4"></a>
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

<a id="math-L4361"></a>
<a id="sec-3.8"></a>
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

<a id="math-L4416"></a>
<a id="sec-3.9"></a>
### 3.9 算子谱系：重建到生成的统一

> **分类边界修正（2026-12-05）：** 下文式 (29) 的“重建 = 恒等、生成 = 非恒等”只应作为 **Z 上算子是否移动状态** 的分类，不能直接当作输出是否变化、是否跨模态或是否条件生成的分类。恒等 Z 轨迹可以经 target-query reader 做跨模态条件生成；非恒等变换也可能落入解码器核而不改变输出。见 [§2.2.16 第 5 节](dev.md#sec-2.2.16) 的三维正交分类与 `SharedZAlgebra.lean` 反例。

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

<a id="math-L5065"></a>
<a id="sec-4.1"></a>
### 4.1 Flow Matching 潜空间生成

JEPA 阶段结束后冻结 $E_\theta$，潜空间被固定，Flow 只需拟合这个静止的数据分布。

<a id="math-L5069"></a>
<a id="sec-4.1.1"></a>
#### 4.1.1 概率路径与线性（OT）插值

设 $p_0 = \mathcal{N}(0, I)$ 为噪声分布，$p_1$ 为目标编码器诱导的数据分布 $z_1 = E_\xi(x) \sim p_1$。Flow Matching 在两者之间构造一条概率路径 $p_t$（$t\in[0,1]$）。本模型采用**线性插值路径**：

$$z_t = (1-t)\,z_0 + t\,z_1, \qquad z_0 \sim p_0,\; z_1 \sim p_1,\; t \sim \mathcal{U}(0,1).$$

这是高斯与数据分布之间的直线插值路径，采用**独立耦合**（$z_0,z_1$ 各自独立采样，即 Rectified Flow 的默认设定），也是 Conditional Flow Matching 中最简单且稳定的选择。注意它**不是** OT 耦合——OT 是 reflow 迭代的极限（§4.1.5）。

<a id="math-L5077"></a>
<a id="sec-4.1.2"></a>
#### 4.1.2 速度场与回归目标

对路径关于 $t$ 求导，得到该路径对应的**真实速度场**：

$$u_t(z_t) = \frac{d z_t}{d t} = z_1 - z_0.$$

源码中即 `velocity_target = target - noise`。模型学习一个条件速度场 $v_\psi(z_t, t, c)$ 去回归它，损失为均方误差：

$$\mathcal{L}_{\text{flow}} = \mathbb{E}_{t, z_0, z_1}\left[\left\| v_\psi(z_t, t, c) - (z_1 - z_0) \right\|^2\right].$$

条件 $c=Z_s$ 是源模态共同 Z token，通过 `cond_reader` 的 target-query cross-attention 注入；query 长度由目标 $z_t$ 决定，源长度独立，`source_valid` 排除 pad。给定目标 valid 时，代码对有效 token 的 $d$ 个元素取均值，而非先把 $c$ 池化成一个向量。训练与推理的 online/EMA 条件来源必须一致；当前独立 Flow 阶段和 `conditional_generate` 都使用 online 条件。若采用 target 条件，则两个阶段必须同时改为 target，不能只改一侧。

<a id="math-L5089"></a>
<a id="sec-4.1.3"></a>
#### 4.1.3 时间嵌入

连续时间 $t\in[0,1]$ 经正弦嵌入（标准 transformer 频率约定）后由 MLP 非线性化：

$$\mathrm{emb}(t) = \big[\sin(t\,f_j),\ \cos(t\,f_j)\big]_{j=0}^{d/2-1}, \qquad f_j = 10000^{-2j/d} = \exp\!\left(-\frac{2\ln 10000}{d}\,j\right),$$

频率按对数几何间隔从 $f_0=1$（最高频）降到 $f_{d/2-1}\approx 10000^{-1}$（最低频），覆盖多个数量级、同时捕捉时间的高频变化与低频趋势；再与 $z_t$ 相加后送入主干。

<a id="math-L5097"></a>
<a id="sec-4.1.4"></a>
#### 4.1.4 Euler 采样：从噪声积分到潜变量

推理时求解由学习速度场定义的 ODE：

$$\frac{d z}{d t} = v_\psi(z, t, c), \qquad z(0) \sim \mathcal{N}(0, I),$$

用 Euler 法离散，步长 $\Delta t = 1/N$（$N$ = `inference_steps`）：

$$z_{k+1} = z_k + \Delta t \cdot v_\psi(z_k,\; k\Delta t,\; c), \qquad k = 0, 1, \dots, N-1.$$

终点 $z(1)$ 即为生成的连续潜变量 $\hat z$。随后经解码器量化为文本（见 §4.2）。

<a id="math-L5181"></a>
<a id="sec-4.1.7"></a>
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

<a id="sec-4.1.9"></a>
#### 4.1.9 图像 patch 条件 flow decoder（C161；DEV，默认关闭）

**目标与非目标。** 确定性图像 decoder 在 MSE 下倾向输出条件均值，不能表达同一 Z/query 下多种合理表面细节。候选方案在**图像输出空间**引入独立噪声和速度回归，而不是改变共同 Z 的连续接口、引入语义量化或把干净目标图/encoder hidden 接入条件分支。它不承诺恢复 Z 中不存在的当前图像事实，也不是反塌缩、跨模态对齐或 grounding 机制。

**有限坐标定义。** 对每张图，按与 `image_recon_reduction` 无关的固定 patch 展开得到 \(y\in\mathbb R^K\)，\(K=L_{\rm img}p^2C\)；目标坐标沿用 `rgb_normalization`，输入编码器仍使用原 RGB。有效位置由图像 `valid` 给出；当前图像路径通常全部有效，但公式保留一般掩码集合 \(\mathcal V\)，\(n_v=|\mathcal V|p^2C\)。取

\[
\xi\sim\mathcal N(0,I),\quad t\sim U(0,1),\quad
y_t=(1-t)\xi+ty,\quad u^\ast=y-\xi.
\tag{IFM-path}
\]

模型 \(v_\phi(Z,Q,y_t,t)\) 只接收允许的目标/源 Z、目标位置/valid、时间 embedding 和带噪图像状态；输出与 \(y\) 同形。训练损失为

\[
L_{\rm IFM}=\frac{1}{n_v}\sum_{\ell\in\mathcal V}\sum_{j=1}^{p^2C}
(\hat v_{\ell,j}-u^\ast_{\ell,j})^2.
\tag{IFM-loss}
\]

空有效集合返回与条件参数相连的精确零；非有限输入/目标显式失败，不用零冒充健康。B=1、g=1 时每个坐标和有效集合均有定义，不依赖跨样本均值、协方差、负样本或 DDP 统计；梯度累积仍是各 microbatch 损失按既有训练循环平均，DDP 只归并参数梯度，不额外乘 world size。

**核心命题（有限代数）。** (i) \(y_0=\xi\)、\(y_1=y\)，且 \(dy_t/dt=y-\xi\)；(ii) 对任意有限 outcome \(u_k\)、正权重 \(w_k\)，使 \(\sum_k w_k\|v-u_k\|^2\) 最小的常数预测是加权均值 \(\bar u=\sum_kw_ku_k/\sum_kw_k\)，且相对 \(\bar u\) 的额外误差为 \(\sum_kw_k\|u_k-\bar u\|^2\)；(iii) 空权重集的归一化损失按实现定义为零。命题 (ii) 只说明平方回归的条件均值最优性，**不证明**训练后的网络达到该均值、一般连续分布的 CFM 收敛、ODE 采样正确、样本质量或多样性。独立噪声不增加当前输入任务信息的概率论 DPI 命题**尚未在本轮 Lean 形式化**；这里只把它作为条件独立下的信息论边界，不能声称已有 Lean 凭据。

**采样。** 从 \(y_0=\xi\) 开始，以固定 \(N\) 步一阶更新 \(y_{k+1}=y_k+N^{-1}\hat v(y_k,t_k;Z,Q)\)，当前实现取每步中点 \(t_k=(k+1/2)/N\)（midpoint Euler 的一阶形式，不是高阶积分或精度保证），最后 fold 回图像并按需要 denormalize/clamp。多步采样只在推理/评价执行，不进入训练 step；不把 clamp 后的像素当作额外 Z 信息。固定 \(\xi\)、Z、Q 应可复现，改变 \(\xi\) 只应改变条件分布中的样本细节，不应被当作新的接地证据。

**替代构造。** 条件 VAE 也能提供随机性，但需要 posterior、KL、collapse 审计和额外状态；离散 token 扩散会引入量化/词表路径，不符合本轮“不新增语义量化瓶颈”的优先约束。故先选连续直线 flow，复用现有 decoder 主干、SDPA/bf16/梯度检查点，三档同一实现，仅宽度/深度配置不同。实现采用**逐 patch 共享的 \(p^2C\to d\) 输入投影和 \(d\to p^2C\) 输出头**，二者各约 \(p^2Cd\)（0.3B、p=16,C=3,d=256 时各约 0.197M），时间 MLP 为两层 \(d^2\)（约 0.131M）；均不随 patch 位置数 \(L\) 线性增长。若改为整图 \(K=Lp^2C\to d\) 输入投影，0.3B 才会产生约 16.8M 权重，故不采用。

**验证与否决条件。** Lean 只覆盖上述路径/加权平方误差/空集核心；Python 回归覆盖端点构造、速度目标、有效元素归一化、空集零、默认关闭时旧 ImageDecoder 逐位一致、噪声/时间形状与 checkpoint 恢复。GPU 验证 B=1/g=1 与默认 g=4 的前向、反向、有限梯度、optimizer step、保存恢复和固定噪声 Euler 形状。若噪声被忽略（多 \(\xi\) 输出无数值可测差异）、条件分支发生干净目标泄漏、训练不稳定或 B=1 无法更新，则不能称随机生成通路成立；短期样本质量、接地或反塌缩收益需另做只读/训练实验，不由单元测试推出。

<a id="math-L5265"></a>
<a id="sec-4.2"></a>
### 4.2 与本模型实现的对齐

> **变长与 Z 唯一内容接口（2026-12-05）：** 下文式 (35) 的 $h_j$ 应理解为**目标长度** $L_q$ 上的解码器状态，不能默认源、目标共用同一 $L$。图像到文本等长度不同的条件路径必须先经共同 Z 的 target-query reader；解码器不得直接 reshape/截断源 token，也不得读取 Z 前 hidden、词嵌入或视觉塔特征。文本 `valid`/位置序号只描述目标 Z 槽；源 pad 由 reader 的 `source_valid` 处理。旧“等长图像 Z 直接进文本解码器”的重建记录仅适用于等长 baseline。

**(a) 解码器带位置混合，读出头仍是线性打分，不是欧氏最近邻。**
解码器是「位置混合 Transformer/hybrid + 线性读出头」：先对目标长度的连续 Z 状态做位置间交互，再逐位置线性输出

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
本模型没有任何 KL 项或 $\rho$ 码率惩罚。文本码率由 $|\mathcal V|^{L_T}$ 硬性封顶，图像连续 token 的维数与分辨率由 $L_I,d$ 描述；二者不再共用同一个 $L$。训练中只有失真项（重建/条件预测交叉熵或图像 MSE，具体以恢复后的 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) 为准）和防塌缩正则。当前没有可核对的 Flow 端点采样重建分支，不能把它列为现行训练项。

**(c) 确定性编码器下 ELBO 不成立。**
若 $q(z\mid x)$ 是点质量（确定性编码器），则 $\mathrm{KL}(q(z\mid x)\|p(z)) = +\infty$，VAE 型 ELBO 只是形式类比，不是本模型的目标。不能写成"训练目标已隐含率–失真结构"：真正的结构是"失真项 + 架构率约束"。

**(d) `variance_loss` 的方向与率惩罚相反。**

$$\mathcal{L}_{\text{var}} = \mathbb{E}_j\bigl[\mathrm{relu}(1 - \sigma_j)\bigr],\qquad
\sigma_j = \mathrm{std}\bigl(\mathrm{reshape}(z,\,[-1, d])_{:,j}\bigr), \tag{36}$$

即 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `variance_loss`（$\sigma_j$ 是 batch×位置维度上的边际标准差）。它在 $\sigma_j < 1$ 时受罚，作用是**抬高**潜空间各维的熵、防止维度塌缩，方向与"压低 $I(Z;T)$"的率惩罚相反。它与率无关，只是防塌缩正则。

**(e) 潜空间静止的前提。**
Flow 阶段没有再调用 `update_target`，$E_\xi$ 在 Flow 阶段完全冻结，$p_1$ 恒定。式 (7)–(15) 中的 $Z$ 正是这个静止分布的样本，论证因此成立。

**(f) 连续潜变量 → 离散 token：读出边界。**

把连续 $Z$（或 Flow 采样出的 $\hat z(1)$）还原成离散 token 时，离散化只能发生在**解码器末端的 token 读出**，不能在 $Z$ 内增加 VQ/FSQ/RVQ 或其他语义码本瓶颈。

   - **argmax**（当前实现，式 35）：$T_j=\arg\max_v(w_v^\top h_j+b_v)$，确定性但不可微；
   - **温度采样**（当前推理可选）：从文本 logits 的 softmax 分布采样，随机性只在读出端，不改变连续 Z；
   - **Gumbel-softmax / 温度退火**只能作为读出端的训练近似另行论证，不得把离散索引或量化向量重新注入编码器/关系核心/Flow 作为内容状态。

   这些读出选择不改变 §4.1 的连续 OT 路径与速度场。历史上把 FSQ/RVQ 列为可选 Z 瓶颈的段落已被现行硬约束排除；若仅用于传输/存储后的反量化，也必须证明不改变模型内容接口，不能作为训练主路径的隐含量化。

2. **离散 Flow / 离散扩散（本框架不必要）**：DFM（Campbell 2024）、D3PM、MaskGIT 直接在离散 token 空间定义转移核或掩码流。它们天然处理离散态，但代价是：

   - 速度场换成离散转移率矩阵，放弃连续潜空间的 OT 直线路径，无法复用 §4.1 的最短路径/曲率论证；
   - 与 [current-contract §1](current-contract.md) 的“$Z$ 全程连续、不施加语义量化瓶颈”前提冲突——离散 Flow 要求潜变量本身就是离散 token；
   - 采样步数、温度退火、去掩码顺序需单独调参，与现有 Flow 阶段不共享。

   结论：本框架 $Z$ 保持连续，离散化只在 token 读出层发生；当前采用连续 Flow/直接解码与 argmax 或温度采样，不在 $Z$ 内引入 FSQ/VQ。离散 Flow 仅在要端到端替代自回归 token 生成时才作为另一套候选单独评估，不能与现有连续 Z 契约混写。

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

<a id="math-L5539"></a>
<a id="sec-7"></a>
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
