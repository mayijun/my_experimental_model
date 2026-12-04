# 数学文档索引

本文件只负责导航。默认先读 [现行数学契约](math/current-contract.md)；需要完整推导时再进入对应章节。

| 入口 | 用途 |
|---|---|
| [现行契约](math/current-contract.md) | 当前默认架构的公式、损失口径、实现边界与证明状态；修改模型前的默认阅读入口 |
| [现行完整推导](math/active.md) | 仍在执行路径上的详细推导、诊断与 Lean 限定；按 § 编号局部阅读 |
| [归档理论](math/archive.md) | 未启用、默认关闭、备选、规划、已移除、已否定或历史实验理论；不是当前实现依据 |
| [Lean 形式化总表](lean-math/README.md) | 定理、证明范围、构建方式与已知缺口 |

**引用约定：** 代码注释和讨论中的 `§x.y` 是稳定章节号，可在下表查到文件。`sec-x.y` 是稳定锚点，`math-Lnnn` 保留拆分前 `math.md` 第 nnn 行的定位。旧的 `math.md#L...` 链接已按章节迁移。

## 常用任务路由

| 任务 | 先读 |
|---|---|
| JEPA、EMA、编码器与读出 | [§2.2.1](math/active.md#sec-2.2.1) |
| 谱势、逃逸、高阶矩与小 batch 记忆 | [§2.2.10](math/active.md#sec-2.2.10) |
| M̄ 的 Chan 合并、梯度局部性与双时间常数 | [§2.2.14.3](math/active.md#sec-2.2.14.3) |
| PAC 与课程门控 | [§3.4.2](math/active.md#sec-3.4.2) |
| Ψ / PSCO 收缩扫描与谱夹层 | [§3.7.3](math/active.md#sec-3.7.3) |
| Flow、速度场与 Euler 采样 | [§4.1.1](math/active.md#sec-4.1.1) |
| 解码器实现对齐 | [§4.2](math/active.md#sec-4.2) |
| 自反馈闭环（未完整实现） | [§5](math/archive.md#sec-5) |

## 全量章节路由

“现行”表示章节保留在现行推导分册；“归档”表示属于未启用、备选、规划、历史或否定理论。具体默认权重和开关仍以 [config.py](model/config.py) 与 [现行契约](math/current-contract.md) 为准。

| 章节 | 主题 | 状态 |
|---|---|---|
| §0 | [符号表与源码映射](math/active.md#sec-0) | 现行 |
| §1.0 | [Lean 形式化对照（成熟结论，后续思考可略过）](math/active.md#sec-1.0) | 现行 |
| §1 | [架构总览：端到端四阶段流水线](math/archive.md#sec-1) | 归档 |
| §2 | [阶段一 · 编码：输入 → 表征空间 Z](math/active.md#sec-2) | 现行 |
| §2.1 | [世界状态与统一潜空间假设](math/archive.md#sec-2.1) | 归档 |
| §2.1.1 | [潜空间的非欧性质与路径存在性](math/archive.md#sec-2.1.1) | 归档 |
| §2.2 | [JEPA 表征学习（图像/文本双通道，共享 $Z$）](math/active.md#sec-2.2) | 现行 |
| §2.2.1 | [双编码器与上下文构造](math/active.md#sec-2.2.1) | 现行 |
| §2.2.2 | [预测目标与余弦损失](math/active.md#sec-2.2.2) | 现行 |
| §2.2.3 | [EMA 目标更新](math/active.md#sec-2.2.3) | 现行 |
| §2.2.4 | [防塌缩的两道附加约束（源码中的关键设计）](math/active.md#sec-2.2.4) | 现行 |
| §2.2.5 | [编码器主干的候选选型（测试不理想时的备选路径）](math/archive.md#sec-2.2.5) | 归档 |
| §2.2.6 | [潜预测损失的备选度量（含 GPU 友好性）](math/archive.md#sec-2.2.6) | 归档 |
| §2.2.7 | [前端翻译层设计与潜空间维度 $d$ 的跨规模选型](math/active.md#sec-2.2.7) | 现行 |
| §2.2.8 | [防塌缩机制整合（三层总表 + 缺口与改进方向）](math/active.md#sec-2.2.8) | 现行 |
| §2.2.8.1 | [编码器初始化退化的数学诊断（B″，Lean 验证）](math/archive.md#sec-2.2.8.1) | 归档 |
| §2.2.8.1.1 | [B″-2 落地：fix9 单因子证据 + 去 CLS + readout 范数有界化](math/archive.md#sec-2.2.8.1.1) | 归档 |
| §2.2.8.1.2 | [从 mean-pool 到注意力池化：读出方差保持（命题 A，Lean 验证）](math/archive.md#sec-2.2.8.1.2) | 归档 |
| §2.2.8.1.3 | [attn_pool 失效的对偶条件：共模低秩读出（命题 C，Lean 验证）](math/archive.md#sec-2.2.8.1.3) | 归档 |
| §2.2.8.1.4 | [修复可行性：逃逸损失前移 + token 有效秩正则（命题 D，Lean 验证）](math/archive.md#sec-2.2.8.1.4) | 归档 |
| §2.2.8.2 | [`align_gauss` 钉死在 0.9x 的代数根因：梯度量级失衡与低位均衡锁死（Lean 验证）](math/active.md#sec-2.2.8.2) | 现行 |
| §2.2.9 | [文献对比：JEPA 家族防塌缩机制与可吸收改进（2026-11 调研）](math/archive.md#sec-2.2.9) | 归档 |
| §2.2.10 | [一般化：谱势反塌缩族（Spectral Potential Family）—— 把现行反塌缩机制统一为特例](math/active.md#sec-2.2.10) | 现行 |
| §2.2.10.1 | [统一视角：塌缩 = 经验协方差谱退化](math/active.md#sec-2.2.10.1) | 现行 |
| §2.2.10.2 | [一般机制：谱势 $\rho$](math/active.md#sec-2.2.10.2) | 现行 |
| §2.2.10.3 | [现行机制是特例](math/active.md#sec-2.2.10.3) | 现行 |
| §2.2.10.4 | [GPU 友善性](math/active.md#sec-2.2.10.4) | 现行 |
| §2.2.10.5 | [与 §2.2.9 改进方向的关系](math/active.md#sec-2.2.10.5) | 现行 |
| §2.2.10.6 | [下放到 backbone token Z：小 batch / M̄ 兼容性与逃逸加速（2026-12-03）](math/active.md#sec-2.2.10.6) | 现行 |
| §2.2.10.7 | [精简：谱势族统一反塌缩能力——等价项删除与架构简化（已实施，2026-12-03）](math/active.md#sec-2.2.10.7) | 现行 |
| §2.2.11 | [反塌缩机制的分类、可替代性边界与更一般机制：广义谱势族（GSP）](math/archive.md#sec-2.2.11) | 归档 |
| §2.2.11.1 | [分类：沿四条正交轴](math/archive.md#sec-2.2.11.1) | 归档 |
| §2.2.11.2 | [谱势族 $L_\rho=\sum_i\rho(\lambda_i(C))$ 的可替代性边界](math/archive.md#sec-2.2.11.2) | 归档 |
| §2.2.11.3 | [更一般的机制：广义谱势族（Generalized Spectral Potential, GSP）](math/archive.md#sec-2.2.11.3) | 归档 |
| §2.2.11.4 | [GSP 的边界（诚实声明）](math/archive.md#sec-2.2.11.4) | 归档 |
| §2.2.11.5 | [GPU 友善性](math/archive.md#sec-2.2.11.5) | 归档 |
| §2.2.12 | [从二阶谱到全分布：核技巧、核均值嵌入与 MMD](math/archive.md#sec-2.2.12) | 归档 |
| §2.2.12.1 | [为什么协方差只到二阶：它是线性特征图的 Gram](math/archive.md#sec-2.2.12.1) | 归档 |
| §2.2.12.2 | [推广到全分布：核技巧与核均值嵌入](math/archive.md#sec-2.2.12.2) | 归档 |
| §2.2.12.3 | [可计算证人：MMD²](math/archive.md#sec-2.2.12.3) | 归档 |
| §2.2.12.4 | [Lean 形式化的核心：二阶不可区分 ⟹ 核可区分（witness）](math/archive.md#sec-2.2.12.4) | 归档 |
| §2.2.12.5 | [诚实边界与与 GSP 的关系](math/archive.md#sec-2.2.12.5) | 归档 |
| §2.2.13 | [从二阶谱到全分布谱：核 Gram 谱势族（Kernel Spectral Potential Family）](math/archive.md#sec-2.2.13) | 归档 |
| §2.2.13.1 | [恢复定理（机器验证）：线性核的非零谱与二阶协方差一致](math/archive.md#sec-2.2.13.1) | 归档 |
| §2.2.13.2 | [核迹区分 witness；“谱势严格更强”仍未证明](math/archive.md#sec-2.2.13.2) | 归档 |
| §2.2.13.3 | [GPU 友善性](math/archive.md#sec-2.2.13.3) | 归档 |
| §2.2.13.4 | [诚实边界与与 GSP / MMD 的关系](math/archive.md#sec-2.2.13.4) | 归档 |
| §2.2.13.5 | [核统计与 $\bar M$ 累积记忆的兼容性（S1 可用性推导）](math/archive.md#sec-2.2.13.5) | 归档 |
| §2.2.13.6 | [拉回度量加权的 score 锚（轴 3 推广）](math/archive.md#sec-2.2.13.6) | 归档 |
| §2.2.13.6.1 | [动机：当前欧氏 score 锚浪费了不可解码方向上的容量](math/archive.md#sec-2.2.13.6.1) | 归档 |
| §2.2.13.6.2 | [定义：拉回度量加权残差](math/archive.md#sec-2.2.13.6.2) | 归档 |
| §2.2.13.6.3 | [语义：只在可解码方向推熵（与 §4.1.7 软投影的关系）](math/archive.md#sec-2.2.13.6.3) | 归档 |
| §2.2.13.6.4 | [梯度与不动点保持（$\mathbf{G}$ 必须 stop-grad）](math/archive.md#sec-2.2.13.6.4) | 归档 |
| §2.2.13.6.5 | [塌缩排除（带条件：特性而非 bug）](math/archive.md#sec-2.2.13.6.5) | 归档 |
| §2.2.13.6.6 | [契约核对（AGENTS.md 门禁逐项）](math/archive.md#sec-2.2.13.6.6) | 归档 |
| §2.2.13.6.7 | [Lean 门禁（待证，落地前必须全部通过）](math/archive.md#sec-2.2.13.6.7) | 归档 |
| §2.2.13.6.8 | [诚实边界](math/archive.md#sec-2.2.13.6.8) | 归档 |
| §2.2.13.7 | [score_anchor 推广轴总览与待办（backlog 记录，未推导）](math/archive.md#sec-2.2.13.7) | 归档 |
| §2.2.13.8 | [核机制下放到 backbone token $Z$：绕过 $\bar M$ 的 S1 可用性（2026-12-03 推导，待 Lean 验证）](math/archive.md#sec-2.2.13.8) | 归档 |
| §2.2.13.8.1 | [问题重述](math/archive.md#sec-2.2.13.8.1) | 归档 |
| §2.2.13.8.2 | [关键事实：两个空间的样本数 $n$ 不在一个量级](math/archive.md#sec-2.2.13.8.2) | 归档 |
| §2.2.13.8.3 | [绕过路线：不经过 $\bar M$，直接对当前 batch token 算核 Gram](math/archive.md#sec-2.2.13.8.3) | 归档 |
| §2.2.13.8.4 | [两种损失形式（都直接复用现有 Lean 资产）](math/archive.md#sec-2.2.13.8.4) | 归档 |
| §2.2.13.8.5 | [小 batch / $B=1$ 行为（S1 可用性的核心）](math/archive.md#sec-2.2.13.8.5) | 归档 |
| §2.2.13.8.6 | [契约核对（AGENTS.md 门禁逐项）](math/archive.md#sec-2.2.13.8.6) | 归档 |
| §2.2.13.8.7 | [Lean 门禁（待证，落地前必须全部通过，缺一不可）](math/archive.md#sec-2.2.13.8.7) | 归档 |
| §2.2.13.8.8 | [诚实边界](math/archive.md#sec-2.2.13.8.8) | 归档 |
| §2.2.13.8.9 | [与现有机制的关系（避免重复计数）](math/archive.md#sec-2.2.13.8.9) | 归档 |
| §2.2.14 | [小 batch 与增量学习：累积记忆 $\bar M$ 架构审计与方向](math/active.md#sec-2.2.14) | 现行 |
| §2.2.14.0 | [问题陈述：为什么小 batch 是增量学习的硬约束](math/active.md#sec-2.2.14.0) | 现行 |
| §2.2.14.1 | [审计：当前架构中对 batch 大小敏感的结构](math/active.md#sec-2.2.14.1) | 现行 |
| §2.2.14.2 | [补充：小 batch 无法独立估计的量清单（模型更新所需的"方向"）](math/active.md#sec-2.2.14.2) | 现行 |
| §2.2.14.3 | [累积记忆 $\bar M$：设计方向](math/active.md#sec-2.2.14.3) | 现行 |
| §2.2.14.4 | [训练-推理分岔：$\bar M$ 只在训练路径激活](math/active.md#sec-2.2.14.4) | 现行 |
| §2.2.14.5 | [模态自适应：per-modality $\bar M_m$ + 门控](math/archive.md#sec-2.2.14.5) | 归档 |
| §2.2.14.6 | [Lean 形式化门禁（落地前必须通过，缺一不可）](math/active.md#sec-2.2.14.6) | 现行 |
| §2.2.14.7 | [GPU 友善与三档同构](math/active.md#sec-2.2.14.7) | 现行 |
| §2.2.14.8 | [替代训练记忆压缩方向的推理验证（A / C / D）](math/active.md#sec-2.2.14.8) | 现行 |
| §2.2.14.9 | [方向引导：把 $\bar M$ 从「损失目标」升级为「更新方向的参考分量」](math/archive.md#sec-2.2.14.9) | 归档 |
| §2.2.14.10 | [记忆容量、遗忘与洪水界（不被海量数据淹没）](math/archive.md#sec-2.2.14.10) | 归档 |
| §2.2.14.11 | [模态自适应门控的记忆反馈闭环（$\bar M\to$ 健康诊断 $\to\lambda_m$）](math/archive.md#sec-2.2.14.11) | 归档 |
| §2.2.14.12 | [落地接入清单（按重构优先级，回答「哪些结构需要重构」）](math/archive.md#sec-2.2.14.12) | 归档 |
| §2.2.14.13 | [新增命题的 Lean 门禁（方向引导 / 容量遗忘 / 自适应门控）](math/archive.md#sec-2.2.14.13) | 归档 |
| §2.2.14.14 | [校准集刷新（Calib-R）：永不陈旧的反塌缩参考](math/archive.md#sec-2.2.14.14) | 归档 |
| §2.2.14.15 | [双份 M̄ 可行性审计：私有矩 + 跨模态共享矩（推导 + Lean 验证，否定结论）](math/archive.md#sec-2.2.14.15) | 归档 |
| §2.2.14.15.1 | [形式化设定](math/archive.md#sec-2.2.14.15.1) | 归档 |
| §2.2.14.15.2 | [命题 S1：私有健康时共享必然健康 ⇒ 共享无增量检测信息](math/archive.md#sec-2.2.14.15.2) | 归档 |
| §2.2.14.15.3 | [命题 S2：共享能掩盖塌缩 ⇒ 不可作健康判据 / 损失驱动器（核心否定）](math/archive.md#sec-2.2.14.15.3) | 归档 |
| §2.2.14.15.4 | [对四条好处的逐条裁决](math/archive.md#sec-2.2.14.15.4) | 归档 |
| §2.2.14.15.5 | [与命题 M5 的交互 + 可行性结论](math/archive.md#sec-2.2.14.15.5) | 归档 |
| §2.2.14.15.6 | [Lean 门禁](math/archive.md#sec-2.2.14.15.6) | 归档 |
| §2.2.14.16 | [小 batch 鲁棒重构：psi_var 接 M̄ / DINO centering EMA / readout_unif 缓冲 / 默认配置（推导 + Lean 验证，已落地）](math/active.md#sec-2.2.14.16) | 现行 |
| §2.2.14.16.1 | [改动 (A)：psi_var 接入 M̄（新增私有 space "psi"）](math/active.md#sec-2.2.14.16.1) | 现行 |
| §2.2.14.16.2 | [改动 (B)：DINO centering 改为「窗口池化均值 → 跨 step EMA」](math/active.md#sec-2.2.14.16.2) | 现行 |
| §2.2.14.16.3 | [改动 (C)：readout_unif 接入跨 microbatch 缓冲](math/active.md#sec-2.2.14.16.3) | 现行 |
| §2.2.14.16.4 | [改动 (D)：默认配置切换（激活已验证机制，不新增命题）](math/active.md#sec-2.2.14.16.4) | 现行 |
| §2.2.14.16.5 | [Lean 门禁表](math/active.md#sec-2.2.14.16.5) | 现行 |
| §2.2.15 | [盲区审计：slow-feature collapse 与时间维条件信息塌缩（借鉴 H-JEPA 附录 L / Sobal 2022）](math/archive.md#sec-2.2.15) | 归档 |
| §2.2.15.1 | [问题来源：H-JEPA 揭示的 JEPA 固有归纳偏置](math/archive.md#sec-2.2.15.1) | 归档 |
| §2.2.15.2 | [盲区精确定位：现有体系全部作用在边缘统计](math/archive.md#sec-2.2.15.2) | 归档 |
| §2.2.15.3 | [可判定代理：时间退化（time degeneracy）](math/archive.md#sec-2.2.15.3) | 归档 |
| §2.2.15.4 | [定理 SFC-1：边缘正则无法区分时间退化（有限 witness，已 Lean 验证）](math/archive.md#sec-2.2.15.4) | 归档 |
| §2.2.15.5 | [定理 SFC-2：time repulsion 是正交于边缘的有效 barrier](math/archive.md#sec-2.2.15.5) | 归档 |
| §2.2.15.6 | [但：纯 time repulsion 不能作「健康 = 0」目标，须用 hinge 下界](math/archive.md#sec-2.2.15.6) | 归档 |
| §2.2.15.7 | [与慢特征保护（§3.13）的兼容性：正交的两个轴](math/archive.md#sec-2.2.15.7) | 归档 |
| §2.2.15.8 | [与跨模态对齐的关系：项目已有「广义逆动力学」barrier](math/archive.md#sec-2.2.15.8) | 归档 |
| §2.2.15.9 | [诚实边界](math/archive.md#sec-2.2.15.9) | 归档 |
| §2.2.15.10 | [落地门禁（按 AGENTS.md 规则 3，缺一不可）](math/archive.md#sec-2.2.15.10) | 归档 |
| §2.3 | [纤维几何与数据处理不等式（验证有损性）](math/archive.md#sec-2.3) | 归档 |
| §2.4 | [率失真地板与模态不对称](math/archive.md#sec-2.4) | 归档 |
| §2.5 | [确定性信息瓶颈——为什么是"摘要"而非随机丢弃](math/archive.md#sec-2.5) | 归档 |
| §2.6 | [不可压缩内容的生成元化压缩](math/archive.md#sec-2.6) | 归档 |
| §2.6.1 | [推理路径关闭 $\rho$ 压缩：训练—推理解耦与 batch 无关性](math/archive.md#sec-2.6.1) | 归档 |
| §2.7 | [视觉通道 $R_I$ 与马赛克同构（plan P2）](math/archive.md#sec-2.7) | 归档 |
| §2.8 | [规模不变性：信息论结论跨规模的统一性验证与数值取舍](math/archive.md#sec-2.8) | 归档 |
| §2.9 | [替代结构：CARO——把「按 ρ 丢/留 → 落入 Z → 在 Z 中对齐并推理」折叠为单一门控结合扫描态](math/archive.md#sec-2.9) | 归档 |
| §2.9.1 | [定义](math/archive.md#sec-2.9.1) | 归档 |
| §2.9.2 | [与既有流水线的对应（折叠了什么）](math/archive.md#sec-2.9.2) | 归档 |
| §2.9.3 | [复杂度对比（追平 / 超越 Transformer 与 Mamba）](math/archive.md#sec-2.9.3) | 归档 |
| §2.9.4 | [长程注意力：维持并超越](math/archive.md#sec-2.9.4) | 归档 |
| §2.9.5 | [契约核对（对照 AGENTS 规则与 math.md 既有前提）](math/archive.md#sec-2.9.5) | 归档 |
| §2.9.6 | [Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理）](math/archive.md#sec-2.9.6) | 归档 |
| §2.10 | [替代结构：Looped Encoder——把「$E$ 主干 $\to$ $Z$」的前馈链折叠为权重共享的内部循环](math/archive.md#sec-2.10) | 归档 |
| §2.10.1 | [定义](math/archive.md#sec-2.10.1) | 归档 |
| §2.10.2 | [线性化骨架与收敛（DEQ 极限）](math/archive.md#sec-2.10.2) | 归档 |
| §2.10.3 | [收益与代价：参数 / 算力 / 串行深度 / 显存](math/archive.md#sec-2.10.3) | 归档 |
| §2.10.4 | [主要代价：梯度衰减与有效信用分配深度](math/archive.md#sec-2.10.4) | 归档 |
| §2.10.5 | [表达力包含：回环 = 同深度前馈的权重绑定对角](math/archive.md#sec-2.10.5) | 归档 |
| §2.10.6 | [契约核对（对照 AGENTS 规则与 math.md 既有前提）](math/archive.md#sec-2.10.6) | 归档 |
| §2.10.7 | [Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理）](math/archive.md#sec-2.10.7) | 归档 |
| §2.11 | [跨模态训练速率对齐：编码器侧的统计同空间改造（方向 A / B / C 与统一方案 D）](math/archive.md#sec-2.11) | 归档 |
| §2.11.0 | [统一诊断：沿流水线的"统计空间错配"](math/archive.md#sec-2.11.0) | 归档 |
| §2.11.1 | [方向 A：模态前端可逆仿射标定 + 序列级方差谱匹配](math/archive.md#sec-2.11.1) | 归档 |
| §2.11.2 | [方向 B：$Z$ 序列级健康信号调制 ρ 阈值（澄清：ρ 只在 token 层有损，$Z$ 从不丢弃）](math/archive.md#sec-2.11.2) | 归档 |
| §2.11.3 | [方向 C：per-modality 自适应 $\lambda$（共享 $\lambda$ 的代数障碍）](math/archive.md#sec-2.11.3) | 归档 |
| §2.11.4 | [统一方案 D：以共享摘要 $\hat W$ 为中心的"统计同空间"编码器](math/archive.md#sec-2.11.4) | 归档 |
| §2.11.5 | [三档伸缩、GPU 友善与契约核对](math/archive.md#sec-2.11.5) | 归档 |
| §2.11.6 | [Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理）](math/archive.md#sec-2.11.6) | 归档 |
| §2.11.7 | [实现落地注记（历史归档；当前代码已移除）](math/archive.md#sec-2.11.7) | 归档 |
| §2.12 | [共享/私有架构分解的最优性审计：薄接口 + 厚共享主干的推导与边界（推导 + Lean 验证）](math/archive.md#sec-2.12) | 归档 |
| §2.12.1 | [设定：共享因子 $Y$ 与私有残差 $S_m$](math/archive.md#sec-2.12.1) | 归档 |
| §2.12.2 | [预测信息分解](math/archive.md#sec-2.12.2) | 归档 |
| §2.12.3 | [三种制度（regime）](math/archive.md#sec-2.12.3) | 归档 |
| §2.12.4 | [核心命题 D：分解严格支配两个极端（Lean 已证）](math/archive.md#sec-2.12.4) | 归档 |
| §2.12.5 | [与当前实现的对照 + 可行性结论](math/archive.md#sec-2.12.5) | 归档 |
| §2.12.6 | [Lean 门禁表](math/archive.md#sec-2.12.6) | 归档 |
| §2.13 | [主干家族与深度的条件最优性审计：transformer / mamba / hybrid + 层数 depth（推导 + Lean 验证）](math/archive.md#sec-2.13) | 归档 |
| §2.13.1 | [三类算子的数学刻画](math/archive.md#sec-2.13.1) | 归档 |
| §2.13.2 | [命题 C：复杂度交叉（Lean 已证）](math/archive.md#sec-2.13.2) | 归档 |
| §2.13.3 | [命题 N：无免费午餐——没有家族无条件最优（Lean 已证）](math/archive.md#sec-2.13.3) | 归档 |
| §2.13.4 | [命题 B 与深度：局部混合的 reach 展宽下界（Lean 已证）+ 对当前全局主干的诚实区分](math/archive.md#sec-2.13.4) | 归档 |
| §2.13.5 | [Hybrid 的条件最优性 + 可行性结论](math/archive.md#sec-2.13.5) | 归档 |
| §2.13.6 | [Lean 门禁表](math/archive.md#sec-2.13.6) | 归档 |
| §3 | [阶段二 · 对齐与推理：表征空间的统一与计算](math/active.md#sec-3) | 现行 |
| §3.1 | [从共享性假设到硬对齐](math/active.md#sec-3.1) | 现行 |
| §3.2 | [编译器/解释器与交叉掩码（plan P6）](math/active.md#sec-3.2) | 现行 |
| §3.3 | [互补压缩与多模态 codec（plan P7）](math/archive.md#sec-3.3) | 归档 |
| §3.4 | [多模态硬对齐的训练策略（PAC）](math/active.md#sec-3.4) | 现行 |
| §3.4.1 | [与当前实现的偏离（文档审计）](math/active.md#sec-3.4.1) | 现行 |
| §3.4.2 | [平稳性门控的多阶段课程（Stationarity-Gated Curriculum）](math/active.md#sec-3.4.2) | 现行 |
| §3.5 | [描述与推理：隐含模式 $h$（plan P5）](math/archive.md#sec-3.5) | 归档 |
| §3.6 | [预测-校正闭环观测器（plan P8）](math/archive.md#sec-3.6) | 归档 |
| §3.7 | [文字的时间性与情态：表征空间的可容纳边界](math/active.md#sec-3.7) | 现行 |
| §3.7.1 | [与 Loop Transformer / DEQ 的关系（参考）](math/archive.md#sec-3.7.1) | 归档 |
| §3.7.2 | [可解释最短流的算法族](math/archive.md#sec-3.7.2) | 归档 |
| §3.7.3 | [并行扫描收缩算子（PSCO）：算子迭代的 GPU 加速（备选）](math/active.md#sec-3.7.3) | 现行 |
| §3.7.4 | [选择性扫描（mamba_ssm）后端的谱夹层契约：连续 SSM → ZOH 离散化](math/active.md#sec-3.7.4) | 现行 |
| §3.8 | [重建作为预测的特例：统一预测框架](math/active.md#sec-3.8) | 现行 |
| §3.9 | [算子谱系：重建到生成的统一](math/active.md#sec-3.9) | 现行 |
| §3.10 | [替代结构：Looped Z-Reasoner——把「Z 内 N 步算子复合 / 解码流」折叠为权重共享的不动点回环](math/archive.md#sec-3.10) | 归档 |
| §3.10.1 | [定义](math/archive.md#sec-3.10.1) | 归档 |
| §3.10.2 | [线性化骨架与收敛（DEQ 极限）](math/archive.md#sec-3.10.2) | 归档 |
| §3.10.3 | [收益与代价：参数 / 算力 / 串行深度 / 显存 / 表达力 / 优化](math/archive.md#sec-3.10.3) | 归档 |
| §3.10.4 | [主要代价：梯度衰减、收缩约束与状态依赖非自治性](math/archive.md#sec-3.10.4) | 归档 |
| §3.10.5 | [表达力包含的精细版：回环 $=$ 各步取自 $\operatorname{im}\Psi$ 的前馈](math/archive.md#sec-3.10.5) | 归档 |
| §3.10.6 | [契约核对（对照 AGENTS 规则与 math.md 既有前提）](math/archive.md#sec-3.10.6) | 归档 |
| §3.10.7 | [Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理）](math/archive.md#sec-3.10.7) | 归档 |
| §3.11 | [时间分层与慢/快谱分离（借鉴 H-JEPA）](math/archive.md#sec-3.11) | 归档 |
| §3.11.1 | [Q1：可预测性判据的数学地位——收缩谱上的慢/快分离](math/archive.md#sec-3.11.1) | 归档 |
| §3.11.2 | [Q2：框架是否已隐含时间分层——关联扫描的跨步前缀](math/archive.md#sec-3.11.2) | 归档 |
| §3.11.3 | [更优方案：谱时间分层（Spectral Timescale Hierarchy, STH）](math/archive.md#sec-3.11.3) | 归档 |
| §3.11.4 | [更深入的推导：不动点的跨步不变性（已 Lean 机械化）](math/archive.md#sec-3.11.4) | 归档 |
| §3.11.5 | [最优 stride 的闭式与速率-分辨率权衡（已 Lean 机械化）](math/archive.md#sec-3.11.5) | 归档 |
| §3.12 | [Z 空间的隐式时间轴（序列输入注入，非时间分层方案）](math/archive.md#sec-3.12) | 归档 |
| §3.12.1 | [负结果：自治收缩只给「深度」，不给「时间」](math/archive.md#sec-3.12.1) | 归档 |
| §3.12.2 | [机制：序列输入注入（把「固定输入」推广为「逐帧输入」）](math/archive.md#sec-3.12.2) | 归档 |
| §3.12.3 | [机制性质（GPU 友善 + 反塌缩）](math/archive.md#sec-3.12.3) | 归档 |
| §3.12.4 | [对本框架的意义与边界](math/archive.md#sec-3.12.4) | 归档 |
| §3.13 | [融合方案：单 Z 骨架上的「慢特征保护 + 快特征自反馈」（§3.11 × §3.12 取舍）](math/archive.md#sec-3.13) | 归档 |
| §3.13.1 | [语义约定：慢 = 时间不变，快 = 时间相关](math/archive.md#sec-3.13.1) | 归档 |
| §3.13.2 | [机制一：慢特征保护（谱正则，抬升长程记忆下界）](math/archive.md#sec-3.13.2) | 归档 |
| §3.13.3 | [机制二：快特征门控自反馈（修正短期、放过长期）](math/archive.md#sec-3.13.3) | 归档 |
| §3.13.4 | [融合的正确性（对照框架契约）](math/archive.md#sec-3.13.4) | 归档 |
| §3.13.5 | [边界（诚实）](math/archive.md#sec-3.13.5) | 归档 |
| §3.14 | [ZHierarchy：全 Z 逐维软门控（机制二的推广）](math/archive.md#sec-3.14) | 归档 |
| §3.14.1 | [数学形式：对角门控 diag(p)](math/archive.md#sec-3.14.1) | 归档 |
| §3.14.2 | [GPU 友善（已 Lean 机械化）](math/archive.md#sec-3.14.2) | 归档 |
| §3.14.3 | [逐维性质（已 Lean 机械化）](math/archive.md#sec-3.14.3) | 归档 |
| §3.14.4 | [优缺点](math/archive.md#sec-3.14.4) | 归档 |
| §3.14.5 | [边界（诚实）](math/archive.md#sec-3.14.5) | 归档 |
| §3.14.6 | [与现行架构其它数学原理的冲突检查（已 Lean 机械化）](math/archive.md#sec-3.14.6) | 归档 |
| §3.15 | [离散算子：Z 空间的算子支持离散变换吗](math/archive.md#sec-3.15) | 归档 |
| §3.15.1 | [先消歧：「离散算子」是三种不同的东西](math/archive.md#sec-3.15.1) | 归档 |
| §3.15.2 | [Kind 1 = 量化，被硬约束精确禁止](math/archive.md#sec-3.15.2) | 归档 |
| §3.15.3 | [Kind 2 = 模式开关：离散在控制，连续在值](math/archive.md#sec-3.15.3) | 归档 |
| §3.15.4 | [Kind 3 = 软离散松弛：安全上匝道](math/archive.md#sec-3.15.4) | 归档 |
| §3.15.5 | [边界（诚实）：硬开关破坏全局收缩](math/archive.md#sec-3.15.5) | 归档 |
| §3.15.6 | [契约核对（对照 AGENTS 规则与 math.md 既有前提）](math/archive.md#sec-3.15.6) | 归档 |
| §3.15.7 | [结论](math/archive.md#sec-3.15.7) | 归档 |
| §3.16 | [液态时间常数：把 LNN 连续时间动力学注入 Z 隐式时间轴的瞬态段](math/archive.md#sec-3.16) | 归档 |
| §3.16.1 | [动机与问题](math/archive.md#sec-3.16.1) | 归档 |
| §3.16.2 | [连续 → 离散桥接：离散化自动落在 $(0,1)$](math/archive.md#sec-3.16.2) | 归档 |
| §3.16.3 | [变系数递推闭式（推广 §3.12）](math/archive.md#sec-3.16.3) | 归档 |
| §3.16.4 | [逐点上界 ⇒ 前缀积 → 0（收敛方向 ✅）](math/archive.md#sec-3.16.4) | 归档 |
| §3.16.5 | [逐点下界 ⇒ 单步单射（反塌缩方向 ✅）](math/archive.md#sec-3.16.5) | 归档 |
| §3.16.6 | [诚实边界：状态依赖 $\lambda_t(Z)$ 破坏结合律扫描（死胡同标注）](math/archive.md#sec-3.16.6) | 归档 |
| §3.16.7 | [非线性 Lipschitz 界（残差 MLP 情形）](math/archive.md#sec-3.16.7) | 归档 |
| §3.16.8 | [混合架构良定：液态瞬态段 ∘ 恒定 $M$ 渐近段仍收缩](math/archive.md#sec-3.16.8) | 归档 |
| §3.16.9 | [契约核对（对照 AGENTS 规则与 math.md 既有前提）](math/archive.md#sec-3.16.9) | 归档 |
| §3.16.10 | [结论与已排除方向（死胡同留档）](math/archive.md#sec-3.16.10) | 归档 |
| §4 | [阶段三 · 解码：表征空间 → 多模态输出](math/active.md#sec-4) | 现行 |
| §4.1 | [Flow Matching 潜空间生成](math/active.md#sec-4.1) | 现行 |
| §4.1.1 | [概率路径与线性（OT）插值](math/active.md#sec-4.1.1) | 现行 |
| §4.1.2 | [速度场与回归目标](math/active.md#sec-4.1.2) | 现行 |
| §4.1.3 | [时间嵌入](math/active.md#sec-4.1.3) | 现行 |
| §4.1.4 | [Euler 采样：从噪声积分到潜变量](math/active.md#sec-4.1.4) | 现行 |
| §4.1.5 | [曲率与直线性：CoT 潜流的最短路径](math/active.md#sec-4.1.5) | 现行 |
| §4.1.6 | [黎曼流匹配（Riemannian Flow Matching）备选：数学意义与 GPU 友好性](math/archive.md#sec-4.1.6) | 归档 |
| §4.1.7 | [黎曼流匹配的 GPU 友好近似（retraction-based）](math/active.md#sec-4.1.7) | 现行 |
| §4.1.8 | [反向合成（自举）：用模型自身轨迹 + 硬反馈过滤生成训练数据](math/archive.md#sec-4.1.8) | 归档 |
| §4.2 | [与本模型实现的对齐](math/active.md#sec-4.2) | 现行 |
| §4.3 | [GPU 并行实现：离散瓶颈与条件后验](math/archive.md#sec-4.3) | 归档 |
| §4.4 | [噪声作为熵源：为什么后验采样必须从噪声出发](math/archive.md#sec-4.4) | 归档 |
| §4.5 | [关系 vs 通路的计算复杂度分离](math/archive.md#sec-4.5) | 归档 |
| §4.6 | [一致性约束：后验采样不漂出纤维（plan P1）](math/archive.md#sec-4.6) | 归档 |
| §5 | [阶段四 · 自反馈修正：闭环校正](math/archive.md#sec-5) | 归档 |
| §6 | [落到本模型的可检验推论与实验](math/archive.md#sec-6) | 归档 |
| §7 | [参考文献](math/active.md#sec-7) | 现行 |
| §8 | [附录 · 跨模态 ρ 融合：从「模态内私有丢/留」到「跨模态联合选材」（可行性分析，规划级）](math/archive.md#sec-8) | 归档 |
| §8.1 | [问题重述与 §2.6 的既有结论](math/archive.md#sec-8.1) | 归档 |
| §8.2 | [信息论根基：共同原因 $W$ 与条件独立](math/archive.md#sec-8.2) | 归档 |
| §8.3 | [冗余 vs 互补：PID 分解与「机器人先验」](math/archive.md#sec-8.3) | 归档 |
| §8.4 | [跨模态 $\rho$ 的单调占优（可行性定理）](math/archive.md#sec-8.4) | 归档 |
| §8.5 | [关键难点 1：决策可跨模态，存储/前端不可简单合并](math/archive.md#sec-8.5) | 归档 |
| §8.6 | [关键难点 2：跨模态 $\rho$ 的「模态饥饿」——新的塌缩模式](math/archive.md#sec-8.6) | 归档 |
| §8.7 | [规模缩减到底省在哪](math/archive.md#sec-8.7) | 归档 |
| §8.8 | [前提核对（对照 math.md 既有契约）](math/archive.md#sec-8.8) | 归档 |
| §8.9 | [结论与落地判据](math/archive.md#sec-8.9) | 归档 |
