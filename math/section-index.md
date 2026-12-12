# 全量数学章节索引

> 返回 [math.md](../math.md)。状态“现行 / DEV / 归档”按章节正文归类；“混合”表示父节下同时有不同状态的子节。点击编号进入对应分册。`math-Lnnn` 是拆分前 `math.md` 第 nnn 行的兼容锚点。

“现行 / DEV / 归档”按章节自身正文归类；“混合”表示该父节下同时有不同状态的子节。点击编号进入对应分册。`math-Lnnn` 锚点保留拆分前的原行号，旧的 `math.md#Lnnn` 链接可定位到对应路由行。

| 章节 | 主题 | 状态 |
|---|---|---|
| <a id="math-L7"></a><a id="sec-0"></a>[§0](active.md#sec-0) | 符号表与源码映射 | 现行 |
| <a id="math-L45"></a><a id="sec-1.0"></a>[§1.0](active.md#sec-1.0) | Lean 形式化对照（成熟结论，后续思考可略过） | 现行 |
| <a id="math-L201"></a><a id="sec-1"></a>[§1](dev.md#sec-1) | 架构总览：端到端四阶段流水线 | 混合 |
| <a id="math-L353"></a><a id="sec-2"></a>[§2](dev.md#sec-2) | 阶段一 · 编码：输入 → 表征空间 Z | 混合 |
| <a id="math-L355"></a><a id="sec-2.1"></a>[§2.1](dev.md#sec-2.1) | 　世界状态与统一潜空间假设 | DEV |
| <a id="math-L402"></a><a id="sec-2.1.1"></a>[§2.1.1](dev.md#sec-2.1.1) | 　　潜空间的非欧性质与路径存在性 | DEV |
| <a id="math-L430"></a><a id="sec-2.2"></a>[§2.2](dev.md#sec-2.2) | 　JEPA 表征学习（图像/文本双通道，共享 $Z$） | 混合 |
| <a id="math-L432"></a><a id="sec-2.2.1"></a>[§2.2.1](active.md#sec-2.2.1) | 　　双编码器与上下文构造 | 现行 |
| <a id="math-L476"></a><a id="sec-2.2.2"></a>[§2.2.2](active.md#sec-2.2.2) | 　　预测目标与余弦损失 | 现行 |
| <a id="math-L492"></a><a id="sec-2.2.3"></a>[§2.2.3](active.md#sec-2.2.3) | 　　EMA 目标更新 | 现行 |
| <a id="math-L500"></a><a id="sec-2.2.4"></a>[§2.2.4](active.md#sec-2.2.4) | 　　防塌缩的两道附加约束（源码中的关键设计） | 现行 |
| <a id="math-L540"></a><a id="sec-2.2.5"></a>[§2.2.5](dev.md#sec-2.2.5) | 　　编码器主干的候选选型（测试不理想时的备选路径） | DEV |
| <a id="math-L555"></a><a id="sec-2.2.6"></a>[§2.2.6](dev.md#sec-2.2.6) | 　　潜预测损失的备选度量（含 GPU 友好性） | DEV |
| <a id="math-L587"></a><a id="sec-2.2.7"></a>[§2.2.7](active.md#sec-2.2.7) | 　　前端翻译层设计与潜空间维度 $d$ 的跨规模选型 | 现行 |
| <a id="math-L667"></a><a id="sec-2.2.8"></a>[§2.2.8](active.md#sec-2.2.8) | 　　防塌缩机制整合（三层总表 + 缺口与改进方向） | 混合 |
| <a id="math-L815"></a><a id="sec-2.2.8.3"></a>[§2.2.8.3](active.md#sec-2.2.8.3) | 　　　反塌缩逃逸损失：onset-gated hinge | 现行 |
| <a id="math-L850"></a><a id="sec-2.2.8.1"></a>[§2.2.8.1](active.md#sec-2.2.8.1) | 　　　编码器初始化退化的数学诊断（B″，Lean 验证） | 混合 |
| <a id="math-L909"></a><a id="sec-2.2.8.1.1"></a>[§2.2.8.1.1](dev.md#sec-2.2.8.1.1) | 　　　　B″-2 落地：fix9 单因子证据 + 去 CLS + readout 范数有界化 | DEV |
| <a id="math-L953"></a><a id="sec-2.2.8.1.2"></a>[§2.2.8.1.2](dev.md#sec-2.2.8.1.2) | 　　　　从 mean-pool 到注意力池化：读出方差保持（命题 A，Lean 验证） | DEV |
| <a id="math-L986"></a><a id="sec-2.2.8.1.3"></a>[§2.2.8.1.3](dev.md#sec-2.2.8.1.3) | 　　　　attn_pool 失效的对偶条件：共模低秩读出（命题 C，Lean 验证） | DEV |
| <a id="math-L1015"></a><a id="sec-2.2.8.1.4"></a>[§2.2.8.1.4](dev.md#sec-2.2.8.1.4) | 　　　　修复可行性：逃逸损失前移 + token 有效秩正则（命题 D，Lean 验证） | DEV |
| <a id="math-L1066"></a><a id="sec-2.2.8.2"></a>[§2.2.8.2](active.md#sec-2.2.8.2) | 　　　`align_gauss` 钉死在 0.9x 的代数根因：梯度量级失衡与低位均衡锁死（Lean 验证） | 现行 |
| <a id="math-L1105"></a><a id="sec-2.2.9"></a>[§2.2.9](active.md#sec-2.2.9) | 　　文献对比：JEPA 家族防塌缩机制与可吸收改进（2026-11 调研） | 现行 |
| <a id="math-L1202"></a><a id="sec-2.2.10"></a>[§2.2.10](active.md#sec-2.2.10) | 　　一般化：谱势反塌缩族（Spectral Potential Family）—— 把现行反塌缩机制统一为特例 | 现行 |
| <a id="math-L1206"></a><a id="sec-2.2.10.1"></a>[§2.2.10.1](active.md#sec-2.2.10.1) | 　　　统一视角：塌缩 = 经验协方差谱退化 | 现行 |
| <a id="math-L1219"></a><a id="sec-2.2.10.2"></a>[§2.2.10.2](active.md#sec-2.2.10.2) | 　　　一般机制：谱势 $\rho$ | 现行 |
| <a id="math-L1239"></a><a id="sec-2.2.10.3"></a>[§2.2.10.3](active.md#sec-2.2.10.3) | 　　　现行机制是特例 | 现行 |
| <a id="math-L1257"></a><a id="sec-2.2.10.4"></a>[§2.2.10.4](active.md#sec-2.2.10.4) | 　　　GPU 友善性 | 现行 |
| <a id="math-L1273"></a><a id="sec-2.2.10.5"></a>[§2.2.10.5](active.md#sec-2.2.10.5) | 　　　与 §2.2.9 改进方向的关系 | 现行 |
| <a id="math-L1282"></a><a id="sec-2.2.10.6"></a>[§2.2.10.6](active.md#sec-2.2.10.6) | 　　　下放到 backbone token Z：小 batch / M̄ 兼容性与逃逸加速（2026-12-03） | 现行 |
| <a id="math-L1306"></a><a id="sec-2.2.10.7"></a>[§2.2.10.7](active.md#sec-2.2.10.7) | 　　　精简：谱势族统一反塌缩能力——等价项删除与架构简化（已实施，2026-12-03） | 现行 |
| <a id="math-L1413"></a><a id="sec-2.2.11"></a>[§2.2.11](dev.md#sec-2.2.11) | 　　反塌缩机制的分类、可替代性边界与更一般机制：广义谱势族（GSP） | DEV |
| <a id="math-L1419"></a><a id="sec-2.2.11.1"></a>[§2.2.11.1](dev.md#sec-2.2.11.1) | 　　　分类：沿四条正交轴 | DEV |
| <a id="math-L1446"></a><a id="sec-2.2.11.2"></a>[§2.2.11.2](dev.md#sec-2.2.11.2) | 　　　谱势族 $L_\rho=\sum_i\rho(\lambda_i(C))$ 的可替代性边界 | DEV |
| <a id="math-L1472"></a><a id="sec-2.2.11.3"></a>[§2.2.11.3](dev.md#sec-2.2.11.3) | 　　　更一般的机制：广义谱势族（Generalized Spectral Potential, GSP） | DEV |
| <a id="math-L1506"></a><a id="sec-2.2.11.4"></a>[§2.2.11.4](dev.md#sec-2.2.11.4) | 　　　GSP 的边界（诚实声明） | DEV |
| <a id="math-L1514"></a><a id="sec-2.2.11.5"></a>[§2.2.11.5](dev.md#sec-2.2.11.5) | 　　　GPU 友善性 | DEV |
| <a id="sec-2.2.11.6"></a>[§2.2.11.6](dev.md#sec-2.2.11.6) | 　　　迹归一化谱势：相对能量集中、零迹旁路、梯度尺度与并行幅度约束（默认关闭实验；核心代数已证） | DEV / 混合 |
| <a id="sec-2.2.11.7"></a>[§2.2.11.7](dev.md#sec-2.2.11.7) | 　　　活跃维相关谱：逐维尺度不变、非对角零集、动态活跃集与小 batch 边界（默认关闭实验；CR1–CR4 已证） | DEV |
| <a id="sec-2.2.11.8"></a>[§2.2.11.8](dev.md#sec-2.2.11.8) | 　　　单边低谱势：零集为所有 λ≥1、不惩罚高能方向；L8 核心代数已证，30 步未改善尖峰/能量/配对，保持默认 gauss | DEV / 短程否定 |
| <a id="sec-2.2.11.9"></a>[§2.2.11.9](dev.md#sec-2.2.11.9) | 　　　分组残差谱形：within-W / 位置 q 的固定目标 PR 铰链、可选逐维能量与覆盖门、秩容量、Chan 当前块梯度、一般 rank1/均匀谱零收缩、小 batch/DDP/checkpoint 边界 | DEV / 默认 0 已接线；G9–G11、一般 rank1 左右零收缩、满维均匀 H=0、G13 已 Lean；G2 恒等式等待证；C134 百步无收益；C155固定集PR可优化但CE/排名未改善，C154/C157 GT-box在allmask与phrase-only-mask下均无特异CE优势；均不转默认/扫参 |
| <a id="math-L1518"></a><a id="sec-2.2.12"></a>[§2.2.12](dev.md#sec-2.2.12) | 　　从二阶谱到全分布：核技巧、核均值嵌入与 MMD | DEV |
| <a id="math-L1524"></a><a id="sec-2.2.12.1"></a>[§2.2.12.1](dev.md#sec-2.2.12.1) | 　　　为什么协方差只到二阶：它是线性特征图的 Gram | DEV |
| <a id="math-L1538"></a><a id="sec-2.2.12.2"></a>[§2.2.12.2](dev.md#sec-2.2.12.2) | 　　　推广到全分布：核技巧与核均值嵌入 | DEV |
| <a id="math-L1556"></a><a id="sec-2.2.12.3"></a>[§2.2.12.3](dev.md#sec-2.2.12.3) | 　　　可计算证人：MMD² | DEV |
| <a id="math-L1568"></a><a id="sec-2.2.12.4"></a>[§2.2.12.4](dev.md#sec-2.2.12.4) | 　　　Lean 形式化的核心：二阶不可区分 ⟹ 核可区分（witness） | DEV |
| <a id="math-L1587"></a><a id="sec-2.2.12.5"></a>[§2.2.12.5](dev.md#sec-2.2.12.5) | 　　　诚实边界与与 GSP 的关系 | DEV |
| <a id="math-L1604"></a><a id="sec-2.2.13"></a>[§2.2.13](dev.md#sec-2.2.13) | 　　从二阶谱到全分布谱：核 Gram 谱势族（Kernel Spectral Potential Family） | DEV |
| <a id="math-L1622"></a><a id="sec-2.2.13.1"></a>[§2.2.13.1](dev.md#sec-2.2.13.1) | 　　　恢复定理（机器验证）：线性核的非零谱与二阶协方差一致 | DEV |
| <a id="math-L1639"></a><a id="sec-2.2.13.2"></a>[§2.2.13.2](dev.md#sec-2.2.13.2) | 　　　核迹区分 witness；“谱势严格更强”仍未证明 | DEV |
| <a id="math-L1676"></a><a id="sec-2.2.13.3"></a>[§2.2.13.3](dev.md#sec-2.2.13.3) | 　　　GPU 友善性 | DEV |
| <a id="math-L1684"></a><a id="sec-2.2.13.4"></a>[§2.2.13.4](dev.md#sec-2.2.13.4) | 　　　诚实边界与与 GSP / MMD 的关系 | DEV |
| <a id="math-L1696"></a><a id="sec-2.2.13.5"></a>[§2.2.13.5](dev.md#sec-2.2.13.5) | 　　　核统计与 $\bar M$ 累积记忆的兼容性（S1 可用性推导） | DEV |
| <a id="math-L1722"></a><a id="sec-2.2.13.6"></a>[§2.2.13.6](dev.md#sec-2.2.13.6) | 　　　拉回度量加权的 score 锚（轴 3 推广） | DEV |
| <a id="math-L1726"></a><a id="sec-2.2.13.6.1"></a>[§2.2.13.6.1](dev.md#sec-2.2.13.6.1) | 　　　　动机：当前欧氏 score 锚浪费了不可解码方向上的容量 | DEV |
| <a id="math-L1738"></a><a id="sec-2.2.13.6.2"></a>[§2.2.13.6.2](dev.md#sec-2.2.13.6.2) | 　　　　定义：拉回度量加权残差 | DEV |
| <a id="math-L1757"></a><a id="sec-2.2.13.6.3"></a>[§2.2.13.6.3](dev.md#sec-2.2.13.6.3) | 　　　　语义：只在可解码方向推熵（与 §4.1.7 软投影的关系） | DEV |
| <a id="math-L1775"></a><a id="sec-2.2.13.6.4"></a>[§2.2.13.6.4](dev.md#sec-2.2.13.6.4) | 　　　　梯度与不动点保持（$\mathbf{G}$ 必须 stop-grad） | DEV |
| <a id="math-L1794"></a><a id="sec-2.2.13.6.5"></a>[§2.2.13.6.5](dev.md#sec-2.2.13.6.5) | 　　　　塌缩排除（带条件：特性而非 bug） | DEV |
| <a id="math-L1809"></a><a id="sec-2.2.13.6.6"></a>[§2.2.13.6.6](dev.md#sec-2.2.13.6.6) | 　　　　契约核对（AGENTS.md 门禁逐项） | DEV |
| <a id="math-L1819"></a><a id="sec-2.2.13.6.7"></a>[§2.2.13.6.7](dev.md#sec-2.2.13.6.7) | 　　　　Lean 门禁（待证，落地前必须全部通过） | DEV |
| <a id="math-L1834"></a><a id="sec-2.2.13.6.8"></a>[§2.2.13.6.8](dev.md#sec-2.2.13.6.8) | 　　　　诚实边界 | DEV |
| <a id="math-L1841"></a><a id="sec-2.2.13.7"></a>[§2.2.13.7](dev.md#sec-2.2.13.7) | 　　　score_anchor 推广轴总览与待办（backlog 记录，未推导） | DEV |
| <a id="math-L1860"></a><a id="sec-2.2.13.8"></a>[§2.2.13.8](dev.md#sec-2.2.13.8) | 　　　核机制下放到 backbone token $Z$：绕过 $\bar M$ 的 S1 可用性；C145 常数居中 Gram/全零谱 Lean 已过，MMD 非负与高斯目标正值未完成，未实现 | DEV / Lean 部分完成；撤回 n≥d 即满秩/全分布及 n<d 必然无信息的过强说法 |
| <a id="math-L1864"></a><a id="sec-2.2.13.8.1"></a>[§2.2.13.8.1](dev.md#sec-2.2.13.8.1) | 　　　　问题重述 | DEV |
| <a id="math-L1870"></a><a id="sec-2.2.13.8.2"></a>[§2.2.13.8.2](dev.md#sec-2.2.13.8.2) | 　　　　关键事实：两个空间的样本数 $n$ 不在一个量级 | DEV |
| <a id="math-L1886"></a><a id="sec-2.2.13.8.3"></a>[§2.2.13.8.3](dev.md#sec-2.2.13.8.3) | 　　　　绕过路线：不经过 $\bar M$，直接对当前 batch token 算核 Gram | DEV |
| <a id="math-L1899"></a><a id="sec-2.2.13.8.4"></a>[§2.2.13.8.4](dev.md#sec-2.2.13.8.4) | 　　　　两种损失形式（都直接复用现有 Lean 资产） | DEV |
| <a id="math-L1919"></a><a id="sec-2.2.13.8.5"></a>[§2.2.13.8.5](dev.md#sec-2.2.13.8.5) | 　　　　小 batch / $B=1$ 行为（S1 可用性的核心） | DEV |
| <a id="math-L1932"></a><a id="sec-2.2.13.8.6"></a>[§2.2.13.8.6](dev.md#sec-2.2.13.8.6) | 　　　　契约核对（AGENTS.md 门禁逐项） | DEV |
| <a id="math-L1945"></a><a id="sec-2.2.13.8.7"></a>[§2.2.13.8.7](dev.md#sec-2.2.13.8.7) | 　　　　Lean 门禁：C145 常数塌缩已证；C146 有限特征图/线性核 MMD 均值差平方与非负已证；高斯常数正值及 Gaussian/解析目标非负仍待证，未齐 | DEV / 不得据此实现 token MMD 或核谱损失 |
| <a id="math-L1960"></a><a id="sec-2.2.13.8.8"></a>[§2.2.13.8.8](dev.md#sec-2.2.13.8.8) | 　　　　诚实边界 | DEV |
| <a id="math-L1967"></a><a id="sec-2.2.13.8.9"></a>[§2.2.13.8.9](dev.md#sec-2.2.13.8.9) | 　　　　与现有机制的关系（避免重复计数） | DEV |
| <a id="math-L1973"></a><a id="sec-2.2.14"></a>[§2.2.14](dev.md#sec-2.2.14) | 　小 batch 与增量学习：累积记忆 $\bar M$ 架构审计与方向 | 混合 |
| <a id="math-L1977"></a><a id="sec-2.2.14.0"></a>[§2.2.14.0](active.md#sec-2.2.14.0) | 　　问题陈述：为什么小 batch 是增量学习的硬约束 | 现行 |
| <a id="math-L1985"></a><a id="sec-2.2.14.1"></a>[§2.2.14.1](active.md#sec-2.2.14.1) | 　　审计：当前架构中对 batch 大小敏感的结构 | 现行 |
| <a id="math-L2010"></a><a id="sec-2.2.14.2"></a>[§2.2.14.2](active.md#sec-2.2.14.2) | 　　补充：小 batch 无法独立估计的量清单（模型更新所需的"方向"） | 现行 |
| <a id="math-L2026"></a><a id="sec-2.2.14.3"></a>[§2.2.14.3](active.md#sec-2.2.14.3) | 　　累积记忆 $\bar M$：设计方向；C119–C121 二阶/Gram 的 autocast fp32 执行边界、历史不可追溯与 PSD/秩亏限制 | 现行（数值实现更正；公式与 Lean 实数代数不变） |
| <a id="math-L2119"></a><a id="sec-2.2.14.4"></a>[§2.2.14.4](active.md#sec-2.2.14.4) | 　　训练-推理分岔：$\bar M$ 只在训练路径激活 | 现行 |
| <a id="math-L2128"></a><a id="sec-2.2.14.5"></a>[§2.2.14.5](dev.md#sec-2.2.14.5) | 　　模态自适应：per-modality $\bar M_m$ + 门控 | DEV |
| <a id="math-L2138"></a><a id="sec-2.2.14.6"></a>[§2.2.14.6](active.md#sec-2.2.14.6) | 　　Lean 形式化门禁（落地前必须通过，缺一不可） | 现行 |
| <a id="math-L2152"></a><a id="sec-2.2.14.7"></a>[§2.2.14.7](active.md#sec-2.2.14.7) | 　　GPU 友善与三档同构 | 现行 |
| <a id="math-L2159"></a><a id="sec-2.2.14.8"></a>[§2.2.14.8](active.md#sec-2.2.14.8) | 　　替代训练记忆压缩方向的推理验证（A / C / D） | 现行 |
| <a id="math-L2301"></a><a id="sec-2.2.14.9"></a>[§2.2.14.9](dev.md#sec-2.2.14.9) | 　　方向引导：统计失配、样本张成限制、矩阵秩/逐行方向空间与参数可达性边界；C153 增 D8 仿射 Gram 归属、D9 历史 C 离空间反例及三窗实测 | DEV / 混合；D8/D9 已 Lean，实测仅单 ckpt eval 重放，不证明参数满秩、语义方向或训练收益 |
| <a id="math-L2331"></a><a id="sec-2.2.14.10"></a>[§2.2.14.10](dev.md#sec-2.2.14.10) | 　　记忆容量、遗忘与洪水界（不被海量数据淹没） | DEV |
| <a id="math-L2359"></a><a id="sec-2.2.14.11"></a>[§2.2.14.11](dev.md#sec-2.2.14.11) | 　　模态自适应门控的记忆反馈闭环（$\bar M\to$ 健康诊断 $\to\lambda_m$） | DEV |
| <a id="math-L2388"></a><a id="sec-2.2.14.12"></a>[§2.2.14.12](dev.md#sec-2.2.14.12) | 　　落地接入清单（按重构优先级，回答「哪些结构需要重构」） | DEV |
| <a id="math-L2413"></a><a id="sec-2.2.14.13"></a>[§2.2.14.13](dev.md#sec-2.2.14.13) | 　　新增命题的 Lean 门禁（方向引导 / 容量遗忘 / 自适应门控） | DEV |
| <a id="math-L2426"></a><a id="sec-2.2.14.14"></a>[§2.2.14.14](dev.md#sec-2.2.14.14) | 　　校准集刷新（Calib-R）：当前块重编码、同映射精确合并与有限 witness | DEV |
| <a id="math-L2446"></a><a id="sec-2.2.14.15"></a>[§2.2.14.15](archive.md#sec-2.2.14.15) | 　　双份 M̄ 可行性审计：私有矩 + 跨模态共享矩（推导 + Lean 验证，否定结论） | 归档 |
| <a id="math-L2450"></a><a id="sec-2.2.14.15.1"></a>[§2.2.14.15.1](archive.md#sec-2.2.14.15.1) | 　　　形式化设定 | 归档 |
| <a id="math-L2464"></a><a id="sec-2.2.14.15.2"></a>[§2.2.14.15.2](archive.md#sec-2.2.14.15.2) | 　　　命题 S1：私有健康时共享必然健康 ⇒ 共享无增量检测信息 | 归档 |
| <a id="math-L2473"></a><a id="sec-2.2.14.15.3"></a>[§2.2.14.15.3](archive.md#sec-2.2.14.15.3) | 　　　命题 S2：共享能掩盖塌缩 ⇒ 不可作健康判据 / 损失驱动器（核心否定） | 归档 |
| <a id="math-L2482"></a><a id="sec-2.2.14.15.4"></a>[§2.2.14.15.4](archive.md#sec-2.2.14.15.4) | 　　　对四条好处的逐条裁决 | 归档 |
| <a id="math-L2491"></a><a id="sec-2.2.14.15.5"></a>[§2.2.14.15.5](archive.md#sec-2.2.14.15.5) | 　　　与命题 M5 的交互 + 可行性结论 | 归档 |
| <a id="math-L2502"></a><a id="sec-2.2.14.15.6"></a>[§2.2.14.15.6](archive.md#sec-2.2.14.15.6) | 　　　Lean 门禁 | 归档 |
| <a id="math-L2511"></a><a id="sec-2.2.14.16"></a>[§2.2.14.16](active.md#sec-2.2.14.16) | 　　小 batch 鲁棒重构：psi_var 接 M̄ / DINO centering EMA / readout_unif 缓冲 / 默认配置（推导 + Lean 验证，已落地） | 现行 |
| <a id="math-L2515"></a><a id="sec-2.2.14.16.1"></a>[§2.2.14.16.1](active.md#sec-2.2.14.16.1) | 　　　改动 (A)：psi_var 接入 M̄（新增私有 space "psi"） | 现行 |
| <a id="math-L2528"></a><a id="sec-2.2.14.16.2"></a>[§2.2.14.16.2](active.md#sec-2.2.14.16.2) | 　　　改动 (B)：DINO centering 改为「窗口池化均值 → 跨 step EMA」 | 现行 |
| <a id="math-L2544"></a><a id="sec-2.2.14.16.3"></a>[§2.2.14.16.3](active.md#sec-2.2.14.16.3) | 　　　改动 (C)：readout_unif 接入跨 microbatch 缓冲 | 现行 |
| <a id="math-L2555"></a><a id="sec-2.2.14.16.4"></a>[§2.2.14.16.4](active.md#sec-2.2.14.16.4) | 　　　改动 (D)：默认配置切换（激活已验证机制，不新增命题） | 现行 |
| <a id="math-L2561"></a><a id="sec-2.2.14.16.5"></a>[§2.2.14.16.5](active.md#sec-2.2.14.16.5) | 　　　Lean 门禁表 | 现行 |
| <a id="sec-2.2.14.17"></a>[§2.2.14.17](dev.md#sec-2.2.14.17) | 　　多空间 M̄ 统一：执行接口、gauss 谱精确分解、var/escape 不可等价替代与 M̄ 均值梯度边界 | DEV |
| <a id="sec-2.2.14.18"></a>[§2.2.14.18](dev.md#sec-2.2.14.18) | 　　位置条件 token M̄ 与层级下放：位置方差分解、变 \(n_l\)/空块 Chan、token/位置等权、DDP、秩/B=1 边界、pooled \(W/\nu\) 实验谱与成本（q 诊断及默认关闭的实验项已接入；持久化/全局 DDP/层级探针未实施） | 混合（核心代数与 pooled 秩界已证；实验收益未知） |
| <a id="sec-2.2.14.19"></a>[§2.2.14.19](dev.md#sec-2.2.14.19) | 　　序列内 Gram、组间项、配对互协方差/HSIC、窗口对称对比、ESS 与不可反推性（W/G/B 只读；HSIC 与 paired-contrast 实验开关默认关，核心有限代数已证） | 混合 |
| <a id="sec-2.2.14.20"></a>[§2.2.14.20](dev.md#sec-2.2.14.20) | 　　持续训练指南针：多目标更新响应、同探针前后差分、局部梯度内积、支持量/版本与有界反馈 | DEV |
| <a id="sec-2.2.14.21"></a>[§2.2.14.21](active.md#sec-2.2.14.21) | 　　有限样本可达子空间、四阶联合门控、高阶完整度、健康证据与 token within/between | 混合（P0/分解已实施；秩自适应实验项默认关） |
| <a id="sec-2.2.14.22"></a>[§2.2.14.22](dev.md#sec-2.2.14.22) | 　　Encoder pad 不变、变长 cross-attention 与空 source：反例、条件性证明及文本/reader 接口；完整下游仍 DEV | 混合（文本编码与 reader 接口已实施） |
| <a id="sec-2.2.14.23"></a>[§2.2.14.23](dev.md#sec-2.2.14.23) | 　　OT 时间 t 与 DSM 噪声 σ：对偶边界、条件解耦、sigma_embed 与 checkpoint 迁移 | 混合（最小实现已落地；收益待实验） |
| <a id="sec-2.2.14.24"></a>[§2.2.14.24](dev.md#sec-2.2.14.24) | 　　严格 B=1：输入目标/参数雅可比、共享编码器时间梯度抵消、score mean 因子与对称噪声边界、变长归一化候选及验证实验方案；C151 增加默认关闭的全局有效元素均值+score主干target-valid，百步未通过；逐序列等权/DDP加权未实现 | DEV / 混合（含否定用途）；核心代数已 Lean，C151 仅复用有限元素均值命题 |
| <a id="sec-2.2.14.24-n"></a>[§2.2.14.24-N](archive.md#sec-2.2.14.24-n) | 　　否定：noisy score 的对称噪声平均不能保证原点确定逃逸；不作为主通道实施 | 归档 |
| <a id="sec-2.2.14.25"></a>[§2.2.14.25](dev.md#sec-2.2.14.25) | 　　分组离差与更新响应：跨块合并、自由度、当前块方向导数/正交性/常数点零梯度、单序列秩界与有限 witness（核心代数已 Lean；window/EMA 只读 W/G/B 诊断已实现；跨组秩求和已由 §2.2.14.26 补证，概率期望、响应控制及收益未证） | DEV / 部分已证 + 只读诊断 |
| <a id="sec-2.2.14.28"></a>[§2.2.14.28](dev.md#sec-2.2.14.28) | 　　C192 前缀谱→最终 calib⊕window 的一阶差分回放：detached 行系数、\(1/g\) 尺度、单卡 full gauss、不重复 observe、最后零差分跳过与额外编码器成本；Lean 只证线性 surrogate 方向和 Gram 系数 | DEV / 默认关闭；一阶命题已 Lean；100 步单 seed 图像 PR 略升/文本下降、CE/source/检索无稳定收益，不转默认或扫参 |
| <a id="sec-2.2.14.29"></a>[§2.2.14.29](dev.md#sec-2.2.14.29) | 　　C194 PEIRA 风格 raw ridge-SNR：未中心化配对矩、无 1/2 的 \(\Sigma_{UV}\)、精确窗口相加、n=1 可解但非 CCA 估计、\(\lambda<1\) 标量零解反例、joint/prefix 梯度区别、autograd-aware DDP 两种尺度、checkpoint/GPU 边界；最小 Lean 与独立参考算子/双 rank gloo 已过；E1 三 ckpt×256 对的 held-out ridge 真实/置换几乎相同且 mean-only 优于 ridge，当前 pooled Z 未显示样本特异增益，不接训练、不扫 λ；E2 按教师/embed/head/core、同模态 context→target、显式局部配对分层，先过 mean+置换+第二数据流信号门，再查梯度与训练；不证明矩阵稳定流形、收敛、语义或收益 | DEV / 最小代数已证 + 当前 pooled 经验前提未支持 + 分层验证计划 |
| <a id="sec-2.2.14.30"></a>[§2.2.14.30](dev.md#sec-2.2.14.30) | 　　C195 文本 head 宽度接口几何：linear/JL 固定/polar/whiten/JL 残差/grouped/identity 的 PR、行空间、对角标准化与初始化等价；Lean 覆盖投影幂等/对称/行空间固定/对角零模式，未证 SVD/polar、一般 PR 保持与检索收益；探针显示 256 维不是 PR 上限（slice/random≈32–34），whiten/polar 保住约 2× control PR 但检索仍随机，JL 残差被 W 抵消，jlfix 的 core 把 PR 压到 20.18；默认 linear，不加宽 Z、不转 head-only 对齐路线 | DEV / 探针 + 5 臂 100 步已完成，未通过对齐验收 |
| <a id="sec-2.2.14.31"></a>[§2.2.14.31](dev.md#sec-2.2.14.31) | 　　C195b JL + 低秩残差可训练 head：\(W=P+UV^\top\)、\(V=0,U\) 小随机保证初始化恒等并让 V 先获梯度；Lean 证初始化恒等与 rank≤r；Frobenius 界为 prose；不保证 PR/对齐；A JL-init dense 100 步 head PR 19.44/post-core 11.64，B rank16 head PR 31.34/post-core 14.32，direct 仍 0–2/256；B 的 core 逐层仍被 SSM 压到 12.25；B source CE 弱正但检索随机；基类 rank=0，0.3b+ preset 默认 16（工程默认，非对齐修复）；head 线停止 | DEV / 最小代数已证 + 100 步 A/B 未通过对齐验收 |
| <a id="sec-2.2.14.32"></a>[§2.2.14.32](dev.md#sec-2.2.14.32) | 　　C195c SSM 扫描分支残差缩放：\(x+\alpha\,scan+\mathrm{mlp}\)，α=1 旧行为、α=0 去扫描；Lean 证零分支、前缀线性、幅度界；谱夹层不变；C195b B head 100 步：α=1→0.5→0.1 的 post-core PR 14.32→25.16→33.10，core 逐层压缩 −54%→−5.5%，但 direct 仍 0–2/256、other−own≈0、zero−own +0.10/+0.19；几何可修、身份未现，默认仍 α=1 | DEV / 剂量响应已证 + 未通过对齐验收 |
| <a id="sec-2.2.14.33"></a>[§2.2.14.33](dev.md#sec-2.2.14.33) | 　　C196 polar 文本 head 冻结与逐步回拉：回拉保持 \(WW^\top=I\) 但不保能量/PR/行空间；Adam 矩不重置，非 Stiefel 优化；100 步 polarfree/post-core PR 13.78 高于 free-run 6.95，polarretract 9.12，检索/source 仍随机，flatten ≤2/103；不转默认、不扫频率，下一步转 core SSM | DEV / 行正交不变量已 Lean；两臂 100 步已完成，未通过对齐验收 |
| <a id="sec-2.2.14.27"></a>[§2.2.14.27](dev.md#sec-2.2.14.27) | 　　联合模态向量与跨模态二阶矩：已配对二维行的 \(C_{IT}\)、非对称 Chan 合并、加权 EMA、空集/单例、历史 detach 与状态往返；禁止 patch×token 笛卡尔积。C94 五窗口64对 pooled 置换仅 skip64 偏强、后两窗口不复现，长度残差/half-ridge 无一致身份收益；不接入训练，不最大化总能量（J1/J2 已 Lean；未接 M̄/DDP/checkpoint，不证明语义或收益） | DEV / 有限代数已证 + 独立工具 + 只读实证 |
| <a id="sec-2.2.14.26"></a>[§2.2.14.26](dev.md#sec-2.2.14.26) | 　　秩亏目标与新增记忆结构：**rank-adaptive 与 full gauss 的 \(d/r\) 重标定恒等式（已 Lean）**、完整零集、跨序列 W/B 秩界、序列等权 V=V₂、EMA 分数计数反例、RFF 均值与方向原型命题包（新记忆结构未实施；只覆盖有限代数与条件性梯度） | DEV / 最小代数已证 |
| <a id="sec-2.2.17-c49"></a>[§2.2.17 C49](active.md#sec-2.2.17-c49) | 　　cross-prediction 的 target query→source reader 路由更正：图像走 img_from_txt、文本走 txt_from_img；旧曲线不代表新路由 | ACTIVE / 实现更正；`CrossPredictionRouting.lean` 只证路由表；100 步配对未稳定改善，shuffle 近零/zero 变差只支持一般源存在性，不证明语义或收敛 |
| <a id="sec-2.2.17"></a>[§2.2.17](active.md#sec-2.2.17) | 　　W3/W3b/W4 共同 Z 接口：解码器非干涉、共享逐位置预测、target-query valid、逐 token PSCO、有效统计与成本边界（主要路径已实施；训练收益/GPU 未证） | 现行 / 混合 |
| <a id="sec-2.2.18"></a>[§2.2.18](active.md#sec-2.2.18) | 　　样本级对比头与 B=1 FIFO 队列反塌缩（P1）：InfoNCE 默认/SigLIP 可选、队列负样本、样本级无偏方差/相关、当前 step 窗口防历史掩盖、`N>=d+1` 前零集不可达、DDP 只 gather key；新建配置默认 weight=1/学生 Z/FIFO1024，旧 ckpt 缺字段仍迁移为关闭 | 现行 / 默认启用但效果未验证；Lean `PairedContrastive.lean` / `SampleSigLIP.lean` / `SampleQueueReg.lean` 已过；此前 300 步未通过；C208 100 步运行与 bank 正常，双窗口 direct/CE/source 无稳定改善，不扩步/不扫参；anti 仍关闭 |
| <a id="sec-2.2.19"></a>[§2.2.19](active.md#sec-2.2.19) | 　　教师 Gram 锚定跨模态对齐（TGA）：当前 rank-local 窗口的学生 pooled Z 跨模态 Gram 回归冻结 SigLIP2 teacher Gram；G=1 旁路、G=4 仅 12 个非对角项；常数塌缩不在零集、教师 margin 可迁移 | 实验默认关闭；Lean `TeacherGramAlign.lean` 已过；100 步 w=0.1/10 训练窗口 loss→0 但 held-out cross 不改善，低维窗口捷径；不转默认/不扫权重 |
| <a id="sec-2.2.20"></a>[§2.2.20](active.md#sec-2.2.20) | 　　逐样本跨模态教师蒸馏（CPD/CPD-C）：无 bias 线性适配器把 pooled Z 映射到配对 teacher pooler；B=1 逐样本；中心化复用 `native_pool_residual` EMA 均值 | 实验默认关闭；Lean `CrossPoolDistill.lean` 已过；未中心化主要学教师均值、中心化 100 步 loss 约 0.97–0.99 且探针不动；适配器吸收/优化不足，不转默认/不扫权重 |
| <a id="sec-2.2.21"></a>[§2.2.21](active.md#sec-2.2.21) | 　　冻结教师记忆检索蒸馏（TMRD）：FIFO M=64 保存历史配对学生 pooled Z + 冻结 SigLIP2 teacher；当前 query profile 匹配 teacher profile；当前配对键带梯度、记忆键 detach | 实验默认关闭；Lean `TeacherMemoryDistill.lean` 已过；100 步 profile loss 6.05→1.37 但 held-out cross 探针不动；不转默认/不扫权重，损失侧候选停止 |
| <a id="sec-2.2.22"></a>[§2.2.22](active.md#sec-2.2.22) | 　　EMA target-key 队列（P1-EMA）：队列 key 用 EMA target pooled Z，online query 经共享头，正 key 为当前配对 target；queue 256/min 32 | 实验默认 online；InfoNCE 复用 `PairedContrastive.lean`；100 步 contrast≈3.1 均匀 floor、cross 约 0.009/0.005、direct cross 仍随机；不转默认 |
| <a id="sec-2.2.23"></a>[§2.2.23](active.md#sec-2.2.23) | 　　线性等距前端投影（isoproj）：共享冻结 W（WᵀW=I）把 SigLIP teacher 特征等距映射到 hidden_dim，保教师内积/跨模态 Gram | 实验默认 mlp；Lean `IsometricProjection.lean` 已过；1 步 self/head cross 改善，100 步 direct final own−other 转负；不转默认 |
| <a id="sec-2.2.24"></a>[§2.2.24](active.md#sec-2.2.24) | 　　JEPA LN 后 L1/L2 目标：逐 token 无仿射 LayerNorm 后 L1/L2，target detach，B=1 有定义 | 实验默认 cosine；Lean `JepaTarget.lean` 已过；100 步 ln_l1 cross/direct 与 control 无实质差异；不转默认 |
| <a id="sec-2.2.25"></a>[§2.2.25](active.md#sec-2.2.25) | 　　线性源 reader：`txt_from_img` 改为 masked mean(source)→单层线性→query；源路径只能经均值，排列信息不可辨识 | 诊断候选，默认 attention；Lean `LinearSourceReader.lean` 已过；100 步轨迹与 control 重合、cross 探针不动；不转默认 |
| <a id="sec-2.2.26"></a>[§2.2.26](active.md#sec-2.2.26) | 　　P1+P2 完成版：target-key 队列投影均值去共模 + 中心化投影上的 VICReg variance/covariance；队列行 detach、scale=1 | 实验默认关闭；Lean `SampleQueueReg.lean` 已过；100 步头空间非塌缩（contrast 2.82、pos−neg 9.4），但 pooled Z 探针不动；MLP 头非线性吸收，下一步线性头 |
| <a id="sec-2.2.27"></a>[§2.2.27](active.md#sec-2.2.27) | 　　线性对比头：共享无 bias 线性投影替换 MLP，对比特征只能是 `Wz`；核方向不可见，对齐只发生在商空间 | 实验默认 mlp；Lean `LinearContrastHead.lean` 已过；100 步 contrast 2.77 仍可分，但仅文本 cross R² 0.0115/top1 4.9% 弱升、direct own−other +0.0012；梯度 trace 显示对比梯度是主损失 20–130×，但优化任意实例子空间；不转默认 |
| <a id="sec-2.2.28"></a>[§2.2.28](active.md#sec-2.2.28) | 　　样本级 attention pooling：共享 query 的 masked softmax 凸组合，替代 token mean；空集为零、无 batch 统计；query 梯度是 PSD 加权协方差 `J=(1/√d)Σα_j r_j r_jᵀ` | 实验默认 mean；Lean `MaskedAttentionPool.lean` 已过（含二次型非负/零条件）；两轮 100 步 + 读出耦合 + 残差权重 1.0 + 300 步均未使 query 离开均匀点（熵 0.9999、范数 1.54–1.61 vs 初始化 1.6）；实测残差梯度 2.8e-3 但方向以噪声为主；教师图像 pooler attention 熵 0.819；300 步后停止该线 |
| <a id="sec-2.2.29"></a>[§2.2.29](active.md#sec-2.2.29) | 　　token 级教师锚定：固定共享投影 R（行正交×√(D/d)）把教师 token 投到 Z 空间，逐有效 token 余弦；token 匹配 ⇒ pooled/检索几何继承教师；变体 (b) 共享教师 pooler 适配器 | 两条均 100 步否定：TTA loss 0.991→0.526 但检索不动；sharednp cos 0.82 但 A 空间 holdout 0–1.9%、own−other +0.0002。pre-MLP 教师表示跨模态 0.39%/0.20%（随机 0.2%），对齐只在 pooler MLP 之后；margin≈0.02 要求误差<0.01（Lean `inner_perturbation`）。不延长/不扫权重 |
| <a id="sec-2.2.30"></a>[§2.2.30](active.md#sec-2.2.30) | 　　教师 pooler 全局 token：g=LN(R·t_pooler)，R 固定 JL 投影；Z_sample=[g; z_content]，g 只服务样本级对比/探针，不进 JEPA 预测/重建（防泄漏） | 新实现、默认关闭；零样本 holdout 8.7%/3.9%（103 候选，随机 0.97%）、own−other +0.0187、G=4 42%；教师上界 14.6%/10.7%；100 步共享线性头 holdout 8.7%/12.6%、+0.0709（无记忆）；内容 token 仍 1–2% |
| <a id="sec-2.2.31"></a>[§2.2.31](active.md#sec-2.2.31) | 　　目标 EMA 的 cosine 调度：μ_t=μ0+(μ1−μ0)(1−cos(πt/T))/2，端点/界/单调 | 新实现、默认 constant；Lean `EmaCosineSchedule.lean` 已过；单测覆盖端点/中点/单调/截断/配置；100 步 A/B 中性（jepa 0.156 vs 0.141、内容几何无差异），不转默认 |
| <a id="sec-2.2.32"></a>[§2.2.32](active.md#sec-2.2.32) | 　　跨模态全局预测：掩码内容池化 → 共享 predictor → 配对模态干净教师 g；无泄漏、B=1；精确命中继承对齐 | 新实现、默认 0；Lean `pred_cosine_of_exact` 已过；单测 4 项 + 模型级统计；100 步否定：pred 空间 direct 1.0%/1.0%，predictor 输出逐样本 std 仅为 g 的约 5%（余弦 0.82 几乎全是共模），内容 mean cross R² 与 control/globaltok 无差异；不转默认、不扫权重 |
| <a id="sec-2.2.33"></a>[§2.2.33](active.md#sec-2.2.33) | 　　逐序列 token 居中总能量下限：`v̄=mean_j v_j`，`L=max(0,γ_m−sqrt(v̄+ε))`，只用序列内 token；非尺度不变，补 cosine/Gram 的能量盲区 | 新实现、默认 0；Lean `TokenVarianceFloor.lean` 已过（非负/零集/平移不变/尺度/缩小增大 + cvarMean）；9 项单测 + 损失回归；100 步只短暂介入；800 步权重 0.1 的贡献（0.076）比 contrast+anti（约 4.8）小两个量级，能量仍跌破下限（0.015）、jepa 0.036；不转默认、不扫权重 |
| <a id="sec-2.2.34"></a>[§2.2.34](active.md#sec-2.2.34) | 　　predictor 输出 q 的 FIFO 队列 VICReg：方差 hinge + 相关协方差，排除“q 常数”平凡解；B=1 每步 2 行，32 行后启用 | 新实现、默认 0；复用 §2.2.18 `queue_vicreg`/`SampleQueue`，新增 Lean `const_hinge_pos`；7 项单测 + 2 步 GPU 冒烟；100 步否定：anti 4.58 但评估 q std 仅 0.05/0.03（g 0.64/0.43），pred/direct 1%；不转默认、不扫权重 |
| <a id="sec-2.2.35"></a>[§2.2.35](active.md#sec-2.2.35) | 　　P0 最小 JEPA 阶梯：image→text→shared→cross→decoder 的阶段门；非 full 只保留对应损失 | 新实现、默认 full；`ladder_gates` + 4 项单测 + CPU 冒烟；ladder1–5 与 share_trunk=0 复跑完成：所有阶段 img/txt self R² 0.26–0.32，但 cross holdout 仅 0.007–0.013、direct 0–1.9%；修复 shared→separate 初始化 target/anchor core 丢失；阴性，不转默认 |
| <a id="sec-2.2.36"></a>[§2.2.36](active.md#sec-2.2.36) | 　　教师键控的样本级对比：冻结教师 \(g\) 作队列 key、掩码内容池化作 query，中心化 + SigLIP/InfoNCE；不改主干 | 新实现、默认 0；数学 + Lean `centered_inner`/`margin_preserved`/`softplus_pos`；100/400/800/B=4 步否定：head 检索 0–1%、内容 direct 1.9%，未达 3% 门禁；siglip 的 1/N 正样本稀释已记录；hybrid [g;0.5c] holdout 8.7%/2.9% 已固化为样本级接口；不转默认 |
| <a id="sec-2.2.37"></a>[§2.2.37](active.md#sec-2.2.37) | 　　条件样本记忆：fresh/hard/stats、cf 反事实源 + source margin + 教师 gate、teacher anchor/audit、hard-pair token 路由（含对称 image→text） | 新实现、默认关闭；Lean `dupLoss_eq_log_two`/`weightedSum_eq_sum`/`hard_var_zero_full_var_pos`/`softplus_pos`/`hardest_negative_loss_ge`/`common_shift`/`strict_mono_own`/`strict_antitone_other`/`loss_at_equality`/`source_blind_loss_eq`；单测 21 项；hard-pair 仅 B=1；无 image/caption 正确性门、无训练收益证据；C202 仅支持一般文本源依赖，余弦选源损伤跨窗口不稳 |
| <a id="sec-2.2.38"></a>[§2.2.38](active.md#sec-2.2.38) | 　　冻结教师线性 key 映射：P0 frozen bank 头作固定 key、内容 pooled Z 经线性头作 query；margin–误差门槛 | 新实现、默认关闭；P0 头固定集 holdout 100→400 步 10.68/8.74→20.39/16.50%、margin 0.1275；`fbkey_fix` key 空间 1.94/2.91、内容 direct 0.97、contrast 围绕 log257；`teacher_bank_key` opt-in 接口，默认不变 |
| <a id="sec-2.2.39"></a>[§2.2.39](active.md#sec-2.2.39) | 　　冻结 token 上的可训练读出：masked attention pooling + 线性投影作 teacher-key query | 新实现、默认 `content`；Lean 复用 `MaskedAttentionPool` 的凸组合/范数界/空掩码；`tokenread` 100 步否定：contrast 围绕 log257、key 空间 0.97%；不扩步、不转默认；剩余可靠对齐只有教师 g |
| <a id="sec-2.2.40"></a>[§2.2.40](active.md#sec-2.2.40) | 　　样本条件 latent cross-attention：masked mean 经零初始化低秩偏置生成 query；多 query/head 对同源 token 加权，输出仍为 d 维 | **新建样本级配置默认 `crossattn`（用户在 C205 阴性后明确 override）**；纯 JEPA 不创建，旧 ckpt 缺字段恢复 `mean`；Lean `ConditionalCrossAttentionPool.lean` 已过权重单纯形/多 query 平均/空集边界，不证对齐收益；C205 cross 约 1.9–3.9%、未达 10%，不声称检索/收敛改善 |
| <a id="sec-2.2.41"></a>[§2.2.41](active.md#sec-2.2.41) | 　　共享 caption 内容 token 袋辅助预测：干净文本多热目标、图文 pooled Z 共享线性头与全词表 BCE；B=1 可算 | DEV / 默认 0；Lean `CaptionBagObjective` 仅证 BCE 非负、导数、空集与共享头求和；C209 100 步 w1/w0.05 均无外部泛化增益：BCE 降但独立 test 概念 MAP 仅 +0.002/+0.0005、去高频词与实例无改善，不扫权/延长；旧“显著下降”数字因特征混入初始化行撤回 |
| <a id="sec-2.2.42"></a>[§2.2.42](archive.md#sec-2.2.42) | 　　教师可辨识性分层与 source-CE：固定候选集 margin、own/other/zero 条件码长差；不是 CMI 或语义负例证明 | 纯只读 / 无新 Lean / 无默认变更；C208 发现段高 margin 点估计依赖阈值且窗口 240/256 重叠，C197 未稳定复现；固定 eval 后段 200 条确认中 p0h/C66 高组均为负，高−低均负，停止 teacher-margin 选源/加权，不否定全部区域/审核负例协议 |
| <a id="sec-2.2.43"></a>[§2.2.43](dev.md#sec-2.2.43) | 　　低预算概念袋校准：软标签 BCE、正权重不改变零梯度条件、边际 logit 驻点、缺词持续正梯度、共享头权重坐标梯度、停梯度内容零导数 | DEV / 仅数学与 Lean 通过，未实现/未训练；`CaptionBagCalibration` 证 M1–M6 的有限标量/坐标/列表核心，不证低秩与 pooled→core 的完整链式法则、梯度冲突、数据偏差大小、收敛、泛化或反塌缩；“冻结 trunk 参数”不等于内容激活零梯度 |
| <a id="sec-2.2.44"></a>[§2.2.44](dev.md#sec-2.2.44) | 　　外部验证器与伪配对闭环：正例只降类内自由度、负例排除塌缩、坐标只能由绝对锚固定；V1/V2/V3 有限代数命题 | DEV / 数学与 Lean 通过（`ValidatorPairing`），未实现/未训练；eval-only 审计显示教师伪标签 90% 精度仅覆盖 0.2%，同图多 caption 上界 +3.2pp，均不达可用门槛 |
| <a id="math-L2579"></a><a id="sec-2.2.15"></a>[§2.2.15](dev.md#sec-2.2.15) | 　　盲区审计：slow-feature collapse 与时间维条件信息塌缩（借鉴 H-JEPA 附录 L / Sobal 2022） | DEV |
| <a id="math-L2583"></a><a id="sec-2.2.15.1"></a>[§2.2.15.1](dev.md#sec-2.2.15.1) | 　　　问题来源：H-JEPA 揭示的 JEPA 固有归纳偏置 | DEV |
| <a id="math-L2592"></a><a id="sec-2.2.15.2"></a>[§2.2.15.2](dev.md#sec-2.2.15.2) | 　　　盲区精确定位：现有体系全部作用在边缘统计 | DEV |
| <a id="math-L2609"></a><a id="sec-2.2.15.3"></a>[§2.2.15.3](dev.md#sec-2.2.15.3) | 　　　可判定代理：时间退化（time degeneracy） | DEV |
| <a id="math-L2619"></a><a id="sec-2.2.15.4"></a>[§2.2.15.4](dev.md#sec-2.2.15.4) | 　　　定理 SFC-1：边缘正则无法区分时间退化（有限 witness，已 Lean 验证） | DEV |
| <a id="math-L2640"></a><a id="sec-2.2.15.5"></a>[§2.2.15.5](dev.md#sec-2.2.15.5) | 　　　定理 SFC-2：time repulsion 是正交于边缘的有效 barrier | DEV |
| <a id="math-L2654"></a><a id="sec-2.2.15.6"></a>[§2.2.15.6](dev.md#sec-2.2.15.6) | 　　　但：纯 time repulsion 不能作「健康 = 0」目标，须用 hinge 下界 | DEV |
| <a id="math-L2668"></a><a id="sec-2.2.15.7"></a>[§2.2.15.7](dev.md#sec-2.2.15.7) | 　　　与慢特征保护（§3.13）的兼容性：正交的两个轴 | DEV |
| <a id="math-L2677"></a><a id="sec-2.2.15.8"></a>[§2.2.15.8](dev.md#sec-2.2.15.8) | 　　　与跨模态对齐的关系：项目已有「广义逆动力学」barrier | DEV |
| <a id="math-L2686"></a><a id="sec-2.2.15.9"></a>[§2.2.15.9](dev.md#sec-2.2.15.9) | 　　　诚实边界 | DEV |
| <a id="math-L2692"></a><a id="sec-2.2.15.10"></a>[§2.2.15.10](dev.md#sec-2.2.15.10) | 　　　落地门禁（按 AGENTS.md 规则 3，缺一不可） | DEV |
| <a id="sec-2.2.16"></a>[§2.2.16](dev.md#sec-2.2.16) | 　　非对称共享 Z：共享预测器梯度、跨模态无泄漏读取、dense CE 候选、Flow 条件一致性、端点可解码性、分类边界与预训练文本塔 C4 | DEV / 混合（dense CE、中心 cross-pred、SigLIP 文本前端默认关，核心集合/空集合/前端代数已证；原生 32/32 参照受未 mask 固定 pad/末尾 pooler 限制，不是 valid-only JEPA 的公平基线） |
| <a id="sec-2.2.16-c48"></a>[§2.2.16 C48](dev.md#sec-2.2.16-c48) | 　　固定外部教师 memory 的跨模态关系 KL 预检；区分于已排除的 EMA 塌缩队列；含 forward/backward profile 与 torch.compile 失败记录 | DEV / 未实现；线性 pooled 读出训练 KL 下降但 held-out top1=1/32，不做完整队列/不扫参；否定范围不含非线性/区域/端到端新构造；无新增 Lean；compile KeyError 不泛化到所有版本 |
| <a id="sec-2.2.16-c47"></a>[§2.2.16 C47](dev.md#sec-2.2.16-c47) | 　　跨模态文本 decoder 的目标 valid 协议：内容位置/pad 隔离与物理绝对位置/no-valid 的训练—探针一致性；own/C1/C25 同开关 | DEV / 默认 False；C43b 两协议矩阵差约 0.046–0.073、top1 均 0–3/32；右 pad q=j，不声称位置错位或 kernel 已证；Lean 只覆盖索引/active/空集合/content-safe 条件复合；100 步 main32 context top1=4/32 但 skip32/all-mask/pooled 未复现，不转默认/不扫参 |
| <a id="sec-2.2.16-c46"></a>[§2.2.16 C46](dev.md#sec-2.2.16-c46) | 　　同模态逐有效 token 原生 hidden 方向保持：复用 target 干净前向 hook、无 bias 线性读出、模态内有效行均值后两模态等权，B=1 有定义，教师 detach | DEV / 默认 0；有限加权余弦界已证；100 步 token loss≈1.010→0.524、训练 cos 图像≈0.249/文本≈0.675，但 pooled top1=1/32、1/32，main32 context Δ<0、all-mask 仅弱正；不转默认/不扫参/延长，不证明位置去捷径、区域对应、优化、反塌缩或泛化 |
| <a id="sec-2.2.16-c66"></a>[§2.2.16 C66](dev.md#sec-2.2.16-c66) | 　　`txt_from_img` 的逐位置 Q 支路 LIF/GELU 残差：LN/输入线性/有限步硬 reset 或 GELU/零初始化输出；原 QKV、SDPA、残差、MLP、mask 与其他 reader 不变 | DEV / 默认 `none`；Lean/CPU/B=1 通过；100 步 GELU/LIF 中 GELU 仅 main32 改善、skip32/source/pooled 未复现，LIF 更弱且持续稀疏，Q PR 升但 attention/message 仍同质；不转默认/不扫参，不证明收益、反塌缩、收敛或加速 |
| <a id="sec-2.2.16-c59"></a>[§2.2.16 C59–C60](dev.md#sec-2.2.16-c59) | 　　Flickr Entities region-phrase 映射、同图多正例 ridge/置换/bootstrap；C49 复现第二窗口；source-K/V 梯度、attention 熵、query 层多样性、温度/组件/oracle 诊断 | DEV / 只读；学生 region 身份信号未复现，native 弱信号；V 梯度主导、attention 近均匀、query 共模，但均为小样本描述性证据而非因果定理；不实现 region/温度/residual 新目标 |
| <a id="sec-2.2.16-c65"></a>[§2.2.16 C61–C62/C65](dev.md#sec-2.2.16-c65) | 　　Flickr Entities 双 phrase/box 3×3 干预、57 对多框 cap1/2/4、CE 不敏感预检；C65 对类型、词数、首词、框面积及 other 侧协变量做同图/CEM/跨图 NN 匹配与图像簇 bootstrap | DEV / 只读；C61 交互近零，C62 交互稳定为负；匹配削弱部分文本效应但首词与 other 侧无法充分平衡，不能宣称完全解释或身份选择性；不实现 mask/region 损失、不扫参/扩大 B；事后匹配非因果估计 |
| <a id="sec-2.2.16-c63"></a>[§2.2.16 C63–C64/C67](dev.md#sec-2.2.16-c63) | 　　完整解冻自建文本 frontend；初始分量 eval-only 恢复；C64 叠加 C46 token 方向保持；C67 将 new 组 lr 3×→1×（同时影响文本 decoder） | DEV / 默认仍冻结、C46=0、new=3×；C63/C64 最终 rank99=2，恢复前端/head 可至 61/81 但检索随机；C67 online/target rank99=4/2、query 小恢复但 pooled/CE/source/ridge 未通过且后期 loss/grad 更高；均不转默认/不扫参/延长；无新增 Lean |
| <a id="sec-2.2.16-c68"></a>[§2.2.16 C68](dev.md#sec-2.2.16-c68) | 　　eval-only 缩放 reader 加性 q 残差：x=gq+norm1(h)，Q/K/V attention 不变；C66-GELU 主/第二窗口与 source16，C66-LIF 交叉检查 | DEV / 只读；g=0 升高 own CE，GELU 排名/Δ恶化，LIF 仅 skip32 弱正而 main 不成立；不训练 q=0/不扫 g；不是纯 C49/C60 或从头 q=0 结论；无新增 Lean |
| <a id="sec-2.2.16-c69"></a>[§2.2.16 C69](dev.md#sec-2.2.16-c69) | 　　文本 decoder-only bf16→fp32 同候选审计：CE 微小变化导致候选对重排、单行 rank 变化和少量 top1 改变；1024 行精确并列与 top1–top2 间隔统计 | DEV / 只读测量边界；小候选 top1/rank/微小 Δ 不得单独作机制证据，组级大效应大多保留；不覆盖全模型 fp32/所有历史 ckpt，不重跑全部历史 |
| <a id="sec-2.2.16-c70"></a>[§2.2.16 C70](dev.md#sec-2.2.16-c70) | 　　目标内容 dropout 双视图 cross-pred：第二次文本掩码的实际 replaced 目标、ctx/drop 共用目标与 source、B=1/g=4 全局奇偶交替、空目标和等权窗口边界；开关 `cross_pred_query_mode=legacy\|ctx\|alternate` | DEV / 默认 `legacy`；`ctx/alternate` 100 步均未通过跨窗口验收、不转默认；`ModalDropoutViews.lean` 覆盖子集/空集/直接 mask 前提/调度计数/四项分组，不证 RNG、完整无泄漏、resume、梯度、配对或收益；checkpoint 新增 `global_micro_step`，禁止把跨样本两项写成同一样本逐视图平均 |
| <a id="sec-2.2.16-c71"></a>[§2.2.16 C71](dev.md#sec-2.2.16-c71) | 　　Flickr train-distribution CE32 与 native valid/no-mask 对照；gauss 一般秩亏下界及 T≥d 时 d/r−1 强下界 | DEV / 只读+有限 Lean；强教师信号存在但学生 train CE 仍随机，非逐样本记忆结论；T<d 不得套用强下界或宣称梯度冲突；无默认变更 |
| <a id="sec-2.2.16-c72"></a>[§2.2.16 C72](dev.md#sec-2.2.16-c72) | 　　B=1 I2T/T2I cross-pred+reconstruction 分步 autograd；shared-core 余弦/范数比、标量对账、M̄ 快照恢复 | DEV / 只读；4 样本 AGD_NOT_PRIORITIZED，2/4 负 cos、0/4 >10× 失衡；不排除其他 step/参数组/Adam 冲突，不证明收敛或配对 |
| <a id="sec-2.2.16-c73"></a>[§2.2.16 C73](dev.md#sec-2.2.16-c73) | 　　C66-GELU/4 个 B=1 eval 微批的加权 spectral/escape/higher/recon/cross/JEPA 分组梯度范数与 pairwise cos；参数 ID 去重、共享 trunk 边界 | DEV / 只读；谱梯度可达 text/shared，spectral↔recon 部分负但不稳定，escape/higher 多正；非 Adam 更新/调权/收敛证据，不扫权重 |
| <a id="sec-2.2.16-c74"></a>[§2.2.16 C74](dev.md#sec-2.2.16-c74) | 　　native/proj/frontend/head/Z × mean/last 的 train128→eval 教师 ridge；train 行置换、长度均值/残差、last-ID 与非 pad 位置打乱控制 | DEV / 只读；可拟合但 held-out R²多负、检索不对称且 Z 行方向弱；词袋/模板信号不等于短语/语义；不扫 λ、不新增 pooled 蒸馏；非线性/token 信息未排除 |
| <a id="sec-2.2.16-c75"></a>[§2.2.16 C75](dev.md#sec-2.2.16-c75) | 　　P1 cross-pred masked-L1：区分 `Y_all` 与第二次 cm 实际命中 `Y_hit`，token 等权/坐标平均、空集连通零、零点导数边界、平滑候选、g=4/DDP 与三档成本；J1a 距离单变量与 J1b 目标集合+L1 组合分开预注册 | DEV / 已接线、默认 `cosine`；J1a 100 步 L1 训练值下降且 rank99=161/62、dead=0，但 pooled≈1/32、CE top1≤2/32、第二窗口 Δ转负，不转默认/不扫参/不延长；`MaskedL1Prediction.lean` 覆盖有限代数/导数/平滑包络，不证 kernel、参数梯度、收敛、配对或反塌缩；J1b/C83 同 ctx/Y_hit 严格同 RNG 双臂 400/400 块、0 mismatch、cfg 仅距离不同；L1 的 8/8 CE own 升高、7/8 margin 下降，pooled≈1/32、rank99=160/60，未通过且不单独识别 Y_hit 集合效应；J2 统一同模态 mask/predictor 须另过门禁，不宣称复现 MJEPA |
| <a id="sec-2.2.16-c91"></a>[§2.2.16 C91](dev.md#sec-2.2.16-c91) | 　　C66 GELU/LIF 的 clean/all/own patch 空间置换；两窗口 context/allmask CE32、decoder-fp32、配对 CI、候选一致性与 clean 重跑 | DEV / 只读；all Δmargin CI 全跨0；LIF context-own 两窗口弱正而 GELU 不稳，仅有限特异观察；最终2048/2048 CE 重跑逐位相同，旧“GPU噪声”推断因 index bug 撤回；不证明完全无空间使用，不扫参/增强/损失 |
| <a id="sec-2.2.16-c90"></a>[§2.2.16 C90](dev.md#sec-2.2.16-c90) | 　　C86/C88 同107条 AB query、候选和 donor 的跨 seed/变体比较；identity 与 ΔMRR 相关、top1 一致、三 run top1 计数、64图留一和候选/role/首词分层 | DEV / 纯只读；lif42↔lif43 identity MRR Spearman≈0.413 而 ΔMRR≈−0.026，同 seed GELU/LIF Δ≈0.759；留一图合并仍正、候选规模贡献随 seed 反向；合并 CI 正不等于逐 query 身份效应稳定，不实现损失、不挑稳定子集 |
| <a id="sec-2.2.16-c88"></a>[§2.2.16 C88](dev.md#sec-2.2.16-c88) | 　　C66-LIF seed43/new-init 独立100步复核；复用 C86 occurrence、三窗口、AB 主层、跨图 donor 与七层敏感性；附 pooled/谱健康 | DEV / 只读评价+真实训练；AB 107条合并 top1/MRR CI 为正且3/3窗口同向，但全 phrase292条 target-exact CI 跨0、宽层不一；pooled≤2/32、rank99=161/59；仅单独立 seed/小池 AB 有限复现，不实现损失、不证明语义/pooled/训练收益 |
| <a id="sec-2.2.16-c92"></a>[§2.2.16 C92](dev.md#sec-2.2.16-c92) | 　　官方 train occurrence/chain 区域 patch 并集、翻转映射、phrase-only source、区域 mask 图像 query、reader+predictor、EMA 区域均值目标；group 等权、空集连通零、B=1/g=4/DDP 与 resume 边界；eval 强制二元样本契约 | DEV / 默认0；`RegionTargetJepa.lean` 已过有限区域均值/覆盖/空集/group 代数；首次预检在进程内 eval 三元组解包处失败（正式 manifest 显式关闭 eval region，未影响百步），后续兼容修复+20项专项测试通过。100步 B=1/g=4 完成，未加权 region 核0.064→0.043、grad 有限、dead=0；五窗口489条 target-exact 对 C66-LIF identity Δtop1=−3.27 pp、ΔMRR=−0.0189（CI跨0、五窗口均负），187条 AB Δtop1=0；锚损失/数据流/重置均混淆，非 region 单变量；pooled≤2/32、rank99=156/49；不转默认、不扫参/延长；C86 val 不参与训练 |
| <a id="sec-2.2.16-c96"></a>[§2.2.16 C96](dev.md#sec-2.2.16-c96) | 　　C95 梯度审计后，将文本 target cross-CE 权重从共享 `cross_weight` 拆出；`None` 回退旧值，图像 cross-MSE、文本自重建、cross-pred 与谱项不变；只改总 loss 标量系数，不新增状态/RNG/前向 | DEV / 100步完成、不转默认；`LossAttribution.lean` 证缺省恒等/ρ缩放/非负，4项回归+326项全量测试通过。wT=0.05 使实际 I2T/T2I shared-core 范数比中位10.5→2.64、≥10为0/16，但对 control0 target-exact/AB identity top1≈−0.41/−0.53 pp（CI跨0），pooled=1/32、rank99=156/50、dead=0；不证明 Adam 均衡、方向一致、收敛或语义收益；探针已修正按目标模态读权重 |
| <a id="sec-2.2.16-c97"></a>[§2.2.16 C97](dev.md#sec-2.2.16-c97) | 　　固定文本 query/目标/mask 的 own/other/zero 未加权 CE 梯度；参数组 \(D_{\rm rel}\)、\(R_{\rm gen}\)、余弦、交换差平方占比；eval/train detach、文本 oracle、保留图像源反传四组 | DEV / 纯只读；16例/臂，reader 相对交换差≈0.284而 all≈0.033、decoder≈0.019，full-source shared/image-head≈0.260/0.658；all 的 cos(d,c)≈0.017/−0.016，无反向抵消证据；不证明语义身份、信息缺失、Adam 更新比、配对或训练收益。other 非审核硬负例、zero 非完整无源、oracle 泄漏答案；无新 Lean/生产配置，后续新目标须另过门禁 |
| <a id="sec-2.2.16-c98"></a>[§2.2.16 C98](dev.md#sec-2.2.16-c98) | 　　同一参数点16个B=1样本组成4个g=4窗口；按micro_loss/g求平均梯度，报告窗口D_rel/R_gen及差/共同向量保留率κ_d/κ_c；detach与full-source两臂 | DEV / 纯只读；all D_rel中位0.0301(detach)/0.0545(full)，κ_d≈0.507/0.511、κ_c≈0.536，source差未近完全抵消；不证明方向正确、语义、Adam、稳定或新损失收益。κ=0.5仅4正交等范数几何参照，非零模型/目标；仅4窗、无训练更新，不覆盖其他损失/DDP/resume；无新Lean |
| <a id="sec-2.2.16-c99"></a>[§2.2.16 C99](dev.md#sec-2.2.16-c99) | 　　同一16例的 CE 与正确 token 平均 logit 梯度；\(L=A-S\) 拆分，\((-d_L)^\top d_S=(-d_A)^\top d_S+\|d_S\|^2\)；detach/full-source、样本/4窗方向点积与余弦 | DEV / 纯只读；all 的 CE−logit 余弦≈0.924但归一化项点积中位−0.0141、仅3/16正，full-source shared/image-head同；高余弦主要为机械项，不证明配对方向、候选检索、Adam或训练收益；A为全词表logsumexp非候选图分母；不授权反号/投影/新损失，无新Lean |
| <a id="sec-2.2.16-c106"></a>[§2.2.16 C106](dev.md#sec-2.2.16-c106) | 　　恢复 C66-LIF step100 的参数、M̄ 与 Adam 矩；两个 B=1/g=4 窗口使用相同裁剪梯度，比较原生 AdamW8bit 与同反量化矩的 fp32 AdamW；记录 \(m\)、\(m/\sqrt v\)、实际位移与当前梯度余弦及权重衰减分量 | DEV / 纯只读；两臂更新几乎一致，无需双百步；reader/text decoder 实际更新与负梯度近正交，历史动量冲突仅两窗口描述；不证明长期轨迹、因果、语义或优化器干预收益，无新 Lean/默认变更 |
| <a id="sec-2.2.16-c108"></a>[§2.2.16 C108](dev.md#sec-2.2.16-c108) | 　　C66-LIF/GELU step100 各4个固定 eval 窗口独立重放 update101；同梯度/反量化矩比较8bit/fp32 Adam，并记录 \(m\)、预条件诊断、实际位移与负梯度余弦；C76 step2 两窗探索 | DEV / 纯只读；LIF/GELU 同 step 多窗口重复历史反向与低更新对齐但强度不同，C76早期为正；8bit/fp32一步近似一致；不证明跨 step 轨迹、长期因果、清动量/调lr收益；C102固定集未充分拟合，无新Lean/默认变更 |
| <a id="sec-2.2.16-c109"></a>[§2.2.16 C109](dev.md#sec-2.2.16-c109) | 　　C66-LIF/GELU step100 各4 eval窗口，weighted 损失按 reader Q/K/V、out/norm/MLP/Q-adapter 与 shared core 分解；裁剪前范数、与总梯度/历史m余弦、rest及求和残差 | DEV / 纯只读；txt_from_img 主 cross、次 cross_pred 且 m 多反向，img_from_txt 几乎全 cross_pred 且同向，shared 多项混合；无强烈直接抵消；不证明历史m逐损失来源、更新因果、跨step/训练分布稳定或干预收益，无新Lean/默认变更 |
| <a id="sec-2.2.16-c107"></a>[§2.2.16 C107](dev.md#sec-2.2.16-c107) | 　　C66-LIF/GELU 的 train/eval 更新窗口、16连续微批 cross/cross-pred 与历史m方向；step100→200 control恢复Adam vs 仅删optimizer的同seed双臂；固定CE/source/pooled/谱/region对照 | DEV / 一次性清零未通过且不转默认；train/16块冲突持续但两损失不强烈直接抵消；reset无配对/谱/region收益、唯一不跨0 CE区间为恶化；单seed且数据游标不可精确恢复，不排除部分重置/其他step/更长训练；无新Lean/默认变更 |
| <a id="sec-2.2.16-c110"></a>[§2.2.16 C110](dev.md#sec-2.2.16-c110) | 　　C109同协议仅eval→train，LIF/GELU step100各4窗；reader cross/cross_pred、QKV/out/MLP/adapter、shared分量及train/eval中位数、负号窗口与残差对账 | DEV / 纯只读；LIF两项与GELU cross_pred四窗为负，GELU cross仅2–3/4、窗口敏感；img_from_txt cross_pred同向稳定；shared总m近0；非历史batch重放，不证跨step/独立seed/干预收益，无新Lean/默认变更 |
| <a id="sec-2.2.16-c112"></a>[§2.2.16 C112](dev.md#sec-2.2.16-c112) | 　　C109/C110之外补全text/image decoder backbone/out/position、heads、predictor、flow/other；4个train窗，weighted分量L2/RMS、m方向、状态覆盖与残差 | DEV / 纯只读；text decoder L2大但参数多、RMS不异常，recon/cross弱正；reader反向明显，predictor变体相关，image decoder头逆m/主干顺m；无单一主导，不证更新因果/跨step/干预收益，无新Lean/默认变更 |
| <a id="sec-2.2.16-c111"></a>[§2.2.16 C111](dev.md#sec-2.2.16-c111) | 　　同 step 先前 microbatch 的至多 K 个 detached 图像源；同一文本 query/target/CE mask 的块平均 CE，logsumexp(0,L_o−L_a)；own/other 权重、full-shared-other 反传、g=1/首块旁路、B>1 非逐样本 listwise 边界；固定 w=.05/K=3 百步 | DEV / Lean与7项专项、374项全量测试通过，默认0；百步未通过且不转默认/不扫参：cross_ms≈log4、8组CE32 CI跨0、source仍负、pooled1/32、rank99图/文163/54、region全负、步时+15.3%；不证语义、优化、反塌缩或收益。最终cfg纠正grad_checkpoint/frontend-anchor的resume覆盖误报 |
| <a id="sec-2.2.16-c129"></a>[§2.2.16 C129](dev.md#sec-2.2.16-c129) | 　　双曲 q≥1/q=1⇒相等、距离三角不等式、归一化中点严格平方距离下降；有限加权 Fréchet 至多一个最小点（不证存在）；Ganea h 正弦律核心、角度序→h非增、最大逐点 aperture 闭形式、epsilon阈值等价 | DEV / Lean单文件与全量build已过；未实现训练。全零权重无唯一性；Ganea任意半径边界点存在、完整角度综合、Thm4全局嵌套充分性、Poincaré隶属/hinge未Lean化；不证语义/收敛/收益。来源：Ganea2018 Thm3–5及补充附录E–H |
| <a id="sec-2.2.16-c128"></a>[§2.2.16 C128](dev.md#sec-2.2.16-c128) | 　　一般 \(c>0\) Lorentz 叶面的外角恒等式 \(X(q^2-1)-N^2=c(XY-Z_s^2)\)、切向弦/径向夹角；原点与 \(q=1\) 无定义；近原点半角饱和 \(\pi/2\) 与安全半径；平行传输等距、非切输入/未传输跨基点加法反例、\(q=-1,c=0\) 域外 | DEV / Lean单文件与全量build已过；未实现训练。外角分子无额外 \(\sqrt c\)，Lean全除的0不是几何角；Ganea最优性与Fréchet唯一性由C129分范围补证；跨参考点EMA迁移、语义蕴含/传递、损失梯度、B=1稳定或收益仍未证。C128避开C127 FIFO编号 |
| <a id="sec-2.2.16-c126"></a>[§2.2.16 C126](dev.md#sec-2.2.16-c126) | 　　固定 Lorentz 原点切空间 u=Log_O z 的 C=W+B、N-G/G-1 秩界、PR 缩放不变与低能量见证；H² 两点显式反例区分切空间算术均值与全局 Fréchet 均值；方向余弦正径向不变、entail hinge 零集 | DEV / Lean单文件已过并注册；未实现训练。不得把欧氏矩用于移动参考点/流形均值/EMA混合；一般Log/Fréchet、跨参考点EMA迁移、传递闭包、语义负例和收益未证；一般锥角与传输边界见C128。编号避开已用于子空间审计的C118及并行C119–C125 |
| <a id="sec-2.2.16-c124"></a>[§2.2.16 C124](dev.md#sec-2.2.16-c124) | 　　序列均值目标的DESCRIPTIVE_OK/TARGET_VALID与INVALID原因码；固定r需2≤r≤min(d,G−1)、r+1≤G；adaptive q；window本step前缀；跨step有限行/Chan/FIFO年龄/resume；EMA分数G禁止取整 | DEV / 契约+Lean阈值已过；固定r与完整Chan状态未实现；C127仅实现adaptive精确行FIFO/重算GμC/年龄/resume，不证明独立样本、统计充分性、Chan/autograd/收敛或收益；C103历史行为不追溯改变 |
| <a id="sec-2.2.16-c127"></a>[§2.2.16 C127](dev.md#sec-2.2.16-c127) | 　　C103 adaptive PR 的跨step精确序列行FIFO；按行容量C、当前块K≤C时G≤C、K>C不拆当前块并记overflow；逐行step年龄、eval只读、提交后落盘、resume；无Chan/EMA分数G/DDP；C130百步同配方A/B | DEV / Lean/437项CPU测试与GPU预检通过，默认0；C130 C16/A10无CE/source/pooled/region稳定收益，文本PR下降，不转默认/不扫参/不延长；只否定单seed配方，不证独立样本、统计充分性、收敛或语义 |
| <a id="sec-2.2.16-c139"></a>[§2.2.16 C139](dev.md#sec-2.2.16-c139) | 　　仅 `token_spectral` 的 PAC \(p/(1-p)\) 模态门控可替换为等权1/2；Adapt-M5 λ、PAC lr、其他损失、M̄/DDP/resume不变；文本/图像单路导数系数与共享梯度不可推断边界 | DEV / Lean/5项CPU测试/GPU预检已过，默认False；百步8组CE32与source CI全跨0、pooled1/32，文本PR/top1改善但配对未过，不转默认/不扫参/不延长；不证共享梯度增大、Adam、语义或整体反塌缩 |
| <a id="sec-2.2.16-c168"></a>[§2.2.16 C168](dev.md#sec-2.2.16-c168) | 　　给定g个微批目标数n_i与非空CE均值ℓ_i：固定1/g的L_F、活跃a个微批均值L_A、全目标token加权L_T；L_F=(a/g)L_A，活跃n_i=k时L_T=L_A；(1,3,0)/(2,4,0)见证2/3/3.5 | DEV / Lean三项通过，未改生产；只覆盖有限和与显式空集零约定，不证随机mask无偏、方差/梯度/收敛/配对优劣或裁剪Adam/DDP后更新等价；无新训练 |
| <a id="sec-2.2.16-c191"></a>[§2.2.16 C191](dev.md#sec-2.2.16-c191) | 　　adapter后q谱top8压缩+逐行能量回配，分别作用于attention-Q、q残差或both；等RMS随机旋转、trace与other-core对照；两窗32×32同权重C66 | 只读：Q-only own CE变化约1e−4、Δmargin CI跨0；residual own/other同升约.09–.10、无稳定margin/top1恢复，topflatten−random CI全跨0；不支持Q谱或残差去集中化为充分直接原因，不证rank无关；B1扩展B8的SDPA差异已审计，identity与C186逐位一致；6项新测试通过 |
| <a id="sec-2.2.16-c186"></a>[§2.2.16 C186](dev.md#sec-2.2.16-c186) | 　　独立skip64校准CE目标q的μ/U/Λ；weakboost、top8 flatten、跨核心目标谱、trace match、随机旋转/零空间噪声及逐行能量回配；两窗32 query×32候选，同权重C66 pre/post-core交叉 | 只读局部阴性：weakboost/target-spectrum Δmargin CI全跨0；topflatten-rowenergy仅Post合并CI不跨0但两窗CI均跨0、Pre不稳且own/other同升、不优于随机对照；不支持当前谱形为充分直接原因或单纯能量解释，不证rank无关，不排除训练后Pre100/Post100轨迹（ckpt已失）；9项测试通过 |
| <a id="sec-2.2.16-c179"></a>[§2.2.16 C179](dev.md#sec-2.2.16-c179) | 　　reader第一次融合分离αq/βh，Q/K/V不变；β匹配Pre norm1(h) RMS（约1.7–2.0），q-ratio α≈1；另测α=.25/.5/2/4与q/source=0 | 只读：Post100两窗source-match top1仅0→1、Δmargin CI跨0；q倍数非单调且跨窗反向、CI全跨0；不支持source/q尺度为top1=0充分原因，不证rank无关，不扫细网格/加增益；4项测试通过 |
| <a id="sec-2.2.16-c178"></a>[§2.2.16 C178](dev.md#sec-2.2.16-c178) | 　　固定q/source/目标/decoder，对reader输出做全局/目标/逐位置RMS匹配、完整Pre输出及q×reader交换；Post100用native Post q | 只读否定强尺度中介：Post100两窗RMS后top1仍0/1/0/1，margin CI全跨0；Pre100 own CE部分恢复但排序不稳；不证rank无关或方向/q无作用，不扫全局增益/不加损失；4项测试通过 |
| <a id="sec-2.2.16-c169"></a>[§2.2.16 C169](dev.md#sec-2.2.16-c169) | 　　仅 d 维关系核心 attention 与两个跨模态 reader 的 Pre/Post-LN 同权重重排；SSM/前端/decoder/Flow reader 不在范围；resume 禁切，relation_field 不支持 post | DEV / 默认pre；Lean仅退化常数/中心化边界，5项测试、550项全量与Lean build通过；C66/B1g4/100步单seed：Post图像rank99 162→181但文本59→53、8组CE32 top1全0、pooled仍1/32，不转默认/不扫lr或延长；不证独立seed、整体反塌缩或配对收益 |
| C170（无新 §编号；[报告](../experiments/2026-12-10_c170-source-protocol/README.md)） | 　　C166 own-only区域/先验替换与完整图other协议不同；零值但有效单token也约0.59 top1，z全图均值仅0.03–0.05；32候选统一source-mean两窗none/mean配对 | 只读：高top1非区域语义且不能只归因长度；mean无跨窗稳定margin/top1收益，skip32 context弱正增量未复现；不转默认/不扫池化/region损失，无新Lean或生产目标 |
| <a id="sec-2.2.16-c193"></a>[§2.2.16 C193](dev.md#sec-2.2.16-c193) | 混合配对 batch 不切换数据，backward 后按 text/image/joint 选择参数梯度；shared core 仅 joint；模态 encoder/decoder/reader/NP/stat/image-flow 显式归属，未分类 fail-closed；非活动 `grad=None` 跳过 AdamW weight decay；EMA 同步门控；phases=100/100/300 | 已实现实验开关，默认 all；13项测试、AdamW8bit检查、0.3B预检通过；Lean只证掩码/EMA/步骤边界。500+500步单seed：8组CE32 CI全跨0、7/8点估计为负、pooled均1/32、PR降伴top1升，未通过；不转默认/不扫参/不延长。首轮NP遗漏已修正重跑，旧臂不裁决；DDP仍拒绝 |
| C189（current-contract §2.3；[报告](../experiments/2026-12-10_c189-text-layer-oracle/README.md)） | 　　phrase-only mask 后在 text tower/proj/frontend/head/Z 输出恢复 clean 当前 span，继续原编码；同数量非目标移动控制、full clean/masked direct Z、首短语单列；两窗32图各63 phrase | 只读：full-clean−masked −.00104 CI跨0，各层 restore−masked 无稳定改善，首短语全跨0；z restore 全部短语+0.03007但相对非目标移动CI跨0。不提出逐层蒸馏/复制损失；分布外混合非信息论否定，3项测试通过，无新Lean/生产改动 |
| C188（无新 §编号；[报告](../experiments/2026-12-10_c188-vision-reuse-perf/README.md)） | 　　C66/0.3B/B1/GC0 单次 fwd+bwd；冻结 SigLIP 位置插值缓存6→0次bicubic；online/target/anchor干净 ViT 共享原型6→3次encode，各自proj/backbone与教师语义保留 | 性能阴性：loss均7.4958472，位置缓存中位无下降；共享无诊断/诊断约−0.89%/−0.01%，不宣称稳定加速，原型撤回并归档；未验证完整梯度等价/compile/DDP/1B/g4，不称普遍无效 |
| <a id="sec-19"></a>[§19 C190](dev.md#sec-19) | 　　官方test复现C187的query×region交互并核验对立hard negatives；主终点为all-mask代数抵消后的\(I_D=I(CE_{\rm shuffle}-CE_{\rm correct})\)，另测clean Q/K与有限视觉核验提名 | DEV / 只读；两窗120/196 pair，\(I_D\)合并−.000185且CI跨0、LOO未过；clean qk_cos≈+.000108 CI跨0、diagonal 0/34；重放误差0，不实现交互/context-gain损失或扫参，不证严格零/区域信息不存在；无新Lean |
| C187（无新 §编号；[报告](../experiments/2026-12-10_c187-query-region-g0c/README.md)） | 　　同图phrase p/q×最大非重叠框A/B的2×2交互；clean phrase-only Q/K/raw cos与train-only ridge；masked始终遮蔽原target，比较correct/all-content-mask/nontarget-shuffle的CE增益；加性主效应精确抵消 | 只读：train318对、val36/70；clean Q/K I≈−.0011 CI跨0、ridge≈+.000085 CI跨0；masked correct-gain+.000524 CI跨0且两窗反向，correct−shuffle+.000470 CI跨0但LOO正；不实现交互/context-gain损失，不扫参；4项测试，无新Lean/生产改动 |
| C190（[DEV §19](dev.md#sec-19)；[报告](../experiments/2026-12-10_c190-c188-hard-negative-replication/README.md)） | 　　官方test独立复现 \(I_D=I(CE_{\rm shuffle}-CE_{\rm correct})\)；另在未参与复现的test区间做词汇/几何提名、模型分数前agent视觉核验与clean hard-negative 2×2；图像簇CI/LOO和前后半门禁预注册 | 只读：316对复现合并−.000185 CI跨0、第二窗负，未复现C187；34对/30图hard qk_cos +.000108 CI跨0、LOO有负、diagonal 0/34；repeat误差0；不实现损失/不扫参，非人类金标准、不证严格零或信息不存在；14项相关测试，无新Lean/生产改动 |
| C185（无新 §编号；[报告](../experiments/2026-12-10_c185-region-utility-g0b/README.md)） | 　　区域CE效用repeat噪声、same/cross-image query依赖；train109图/205 phrase仅后段train选λ，拟合phrase内居中−CE的nuisance/full ridge；图像簇与phrase等权分开报告 | 只读G0b：repeat误差0、有效pair≈97%；same-donor因原目标可见而泄漏答案，其CE相关.947/.927不能证明query无关；full−nuisance图像簇Δconcordance−.0023 CI跨0、Spearman两窗负，correct−same≈0；停止当前listwise/InfoNCE/margin，不扫参；6项测试，无新Lean/生产改动 |
| C175（无新 §编号；[报告](../experiments/2026-12-10_c175-query-region-g0-v2/README.md)） | 　　同图非重叠框候选、精确多正例 chance、Q/K cos/dot、raw cos、面积/图像中心/patch 数；每框单 Z 均值 token 的 B=1 CE；clean 与 phrase-only-mask query；phrase 内 score−CE Spearman、协变量秩残差、GT−negative 配对与重复编码噪声 | 只读 G0：166条合格 phrase；Q/K excess MRR≈.031 CI跨0、score−CE≈−.02 CI跨0、GT−negative CE跨0且两窗反向；匹配6/22对不足；不进入G1/不实现选择损失，不否定全部scorer/hard-negative；9项测试通过，无新Lean/生产改动 |
| C166（无新 §编号；[报告](../experiments/2026-12-10_c166-native-student-region-info/README.md)） | 　　C66-LIF 五层 native/proj/frontend/head/Z 区域→phrase 文本Z ridge；GT/random/wrong 配对 SSE、同图 box 排名；phrase-only-mask reader 的 GT/random/wrong/donor/mean/prior/zero/clean-text 反事实，统一 B=1 | 只读分诊：128 train/571 phrase，两窗113/137；所有 held-out R²<0，head→Z无可靠额外损失，Z GT−random/wrong跨窗不稳；head/native-head 的高 top1 可由 random/donor/zero-valid 复现，不作区域语义或信息论否定；6项测试、545全量通过，无新Lean/生产改动 |
| C167（current-contract §2.3；[报告](../experiments/2026-12-10_c167-mask-empty-audit/README.md)） | 　　B=1随机文本mask空replaced目标：长度L概率(1−ρ)^L；Flickr 512×20实测5.45%，9–16 token为10.98%；新增诊断步整step tokens/active/empty计数 | 只量化mask频率与日志缺口，未测梯度因果；固定1/g未证明有误、未改活跃微批/token重归一化；新字段仅full_diagnostics step，原last字段不变；2项训练循环测试通过，无新Lean |
| C165-decoder-reach（附 §2.2.11.9；[报告](../experiments/2026-12-10_c165-decoder-reach/README.md)） | 　　C163同协议额外训练text_decoder 82.4M参数、lr6e-4，相对L2≈.137；fit own CE 5.605→5.239，但other降更多，margin−.00623、top1 0/8、shuffle−own−.00635；held-out own CE +.507 | CE可拟合不等于源配对；decoder主要改善语言/训练分布拟合，zero CE随decoder变化不可跨臂直接比较；不扫lr/延长/扩容量，不否定完整生产多损失下可能收益；编号与并行C165-flow以后缀区分 |
| C164（附 §2.2.11.9；[报告](../experiments/2026-12-10_c164-reader-reach/README.md)） | 　　C163同协议额外联合训练reader 823,360参数、lr2e-4；reader相对L2≈.019，确认更新；fit own CE仅额外降.0011、margin .00076 vs .00107、top1均2/8、shuffle−own≈−.00006 | 单一lr/20步/联合路径阴性，不证reader无能力或decoder无需适配；held-out4例无own-CE改善，不扫参/延长/解冻decoder/新增源对比损失；无新Lean或生产改动 |
| C163（附 §2.2.11.9；[报告](../experiments/2026-12-10_c163-crossce-reach/README.md)） | 　　固定8对/20步B1/g4，冻结reader/image/decoder，仅text-head/shared-core；fit CE有限下降但other同步，shuffle−own仅约.001–.002 nats，zero-valid源CE约17–20；4个空replaced微批走生产连接零 | 源存在被使用≠正确配对被使用；top1不改善，held-out仅4例且margin改善来自other上升；不据此加shuffle/zero对比或声称对齐；下一步若继续隔离解冻reader/decoder，无新Lean/生产改动 |
| C162（附 §2.2.11.9；[报告](../experiments/2026-12-10_c162-adam-update/README.md)） | 　　4个固定B=1样本的PR/CE独立fp32 Adam更新；恢复step100反量化历史与零矩fresh分开，比较更新余弦、投影和负梯度对齐 | 只读单微批/所选参数；restored更新余弦≈.99由共同历史主导而非目标一致，fresh≈−.10且投影≈1.4–1.8%，未放大冲突；非g4/裁剪/完整模型/更新后CE或C158轨迹，不授权清动量/PCGrad/扫参 |
| C160（附 §2.2.11.9；[报告](../experiments/2026-12-10_c160-gradient-conflict/README.md)） | 　　同8固定B=1样本的PR/recon/cross-CE原始梯度余弦与一维投影；text/shared负余弦多但弱，投影能量中位1.6–3.6%，单样本可达16–19% | 只读局部几何；不支持“PR大部分被CE抵消”或把C158全归因直接冲突；不覆盖Adam/动量/裁剪/多步非线性，不授权PCGrad/GRL/扫权；3项测试通过，无新Lean |
| C158（附 §2.2.11.9；[报告](../experiments/2026-12-10_c158-optimizer-dose-control/README.md)） | 　　C155 的 PR、CE与显式零梯度三臂同初始化/数据/步数对照；PR逐值复现，CE匹配初始梯度比剂量，参数位移量级相近；zero-decay在bf16无可测变化 | 固定8+4样本/20步：PR使fit own CE升高而CE下降，PR−CE own-CE差CI正、margin差CI跨0；CE不改善held-out排序，故非对齐收益；不等价等Adam轨迹，无独立seed，不扫参/不延长 |
| C156（无新 §；[报告](../experiments/2026-12-10_c156-phrase-crop-oracle/README.md)） | 　　C154 的 GT patch-subset 无特异收益后，改做原始图像 GT/同尺寸随机/错框 crop，各保留256视觉token；复用两窗32图的other CE，仅干预own源 | 只读oracle；113/137条的GT−random与GT−wrong图像簇paired margin CI均跨0，skip32点估计反向；不证局部信息不存在或reader全无响应，不做region训练/扫参/事后分层；4项测试与250条rank/margin审计通过 |
| C159（无新 §编号；[报告](../experiments/2026-12-10_c159-grounding-nuisance/README.md)） | 　　H_raw/Z/reader 三层反事实、弱类型属性 AUROC、own-only other/shuffle/donor/zero 源干预；外观/压缩改变 Z 但 CE 不稳，Z 有粗粒度内容可读性 | 只读分诊；正例2–6/窗、关键词适用性、单 ckpt 两固定窗，不证局部接地/配对/信息完备；无新 Lean、生产变更或随机 decoder |
| C153（dev §2.2.14.9；[报告](../experiments/2026-12-10_c153-gradient-row-space/README.md)） | 　　谱梯度的矩阵秩与逐行残差空间分离；D8 无历史仿射 Gram 留在 S，D9 历史 C 可离开 S；escape 对角权重同理；C66-LIF 三窗 B=1 投影实测与 PR-only 固定集优化 | DEV / 只读诊断；D8/D9 Lean 通过，非参数可达性/收敛/语义证明；PR 20步提高几何但 CE top1 下降，不转默认、不扫参、不延长 |
| C152（dev §2.2.11.2；[报告](../experiments/2026-12-10_c152-uncentered-spectral/README.md)） | 　　非中心化 \(Q=C/n+\mu\mu^\top\) 的零集与常数路径：raw Q=I 可伴非零均值和 centered 秩1；单位范数常数点一阶零；二维 Lean witness、一般式 float64 抽查 | 候选否定/未实现；一般 \(n,d\) Lean 未完成，不覆盖历史/EMA/Jacobian/部分低秩/训练；Lean build 与链接检查通过，无远程实验 |
| C150（active §3.7.3；[报告](../experiments/2026-12-10_c150-copy-profile/README.md)） | 　　torch `associative_scan` 每轮以 cat 替代 clone+原地切片；保留仿射复合/深度/N≤1 clone；CPU/A800 前向与输入梯度逐位回归，B1/0.3B 同数据两轮 A/B | 性能；无新数学命题/Lean；fp32+autocast 无诊断/诊断中位约−6.30%/−3.99%，loss不变、峰值 allocated 约+80KB；不覆盖融合核/1B/DDP/完整step/收敛，486项CPU测试通过 |
| C149（dev §2.2.11.2 生产 clamp 更正；[报告](../experiments/2026-12-10_c149-clamped-spectral-zero-sets/README.md)） | 　　clamp-logdet 精确零集 \(\prod\max(\lambda_i,\epsilon)=1\)、原 det=0 的二维零损失反例；clamp-bures/logsq 的 eps 分区零集；生产函数定点回归 | 数学契约修正；不改公式/默认/权重。零损失不排除零空间、不自动是驻点/极小值，也不证明训练收益；不证 eigh 反向/编码器梯度/收敛。Lean 全量 build、483项CPU测试、链接检查通过，无远程实验 |
| C148（无新 §编号；[报告](../experiments/2026-12-10_c148-w1-packing-audit/README.md)） | 　　数据/位置/self/cross attention/SSM/pooled/paired/W-G/FIFO/region/flow 的逐 row 前提审计；SigLIP 显式 position_ids 透传与形状校验；B=1、图像4/文本7完整前反向 | 接口修复与边界审计；当前无 packing，valid 不含段 id，不能宣称段间隔离或逐段统计；默认调用不传 position_ids，无新 Lean/损失/远程训练，480项CPU测试通过 |
| C147（无新 §编号；[报告](../experiments/2026-12-10_c147-step-profile/README.md)） | 　　GC=0单B=1 microbatch前反向、diagnostics开关、CUDA event与profiler、M̄快照恢复及峰值显存口径 | 性能测量；约707/786ms，6次eigh≈50ms；无可安全删除的重复计算，不改诊断/默认；非完整optimizer step，不与C137直接比，无新Lean |
| C144（无新 §编号；[报告](../experiments/2026-12-10_c144-reader-qk-vout/README.md)） | 　　固定16对仅训练reader Q/K(含Q adapter)或V/out，融合qkv行mask/冻结恢复、40步B1g4、完整候选矩阵与skip32 unseen、逐query bootstrap | 诊断；Q/K非零可训但margin CI跨0，V/out固定集top1/rank较好且margin CI正，两组unseen均无可靠迁移；不证唯一瓶颈、组间显著、泛化/收敛/反塌缩，不做专属lr/冻结/扫参，无新Lean或生产默认 |
| C143（无新 §编号；[报告](../experiments/2026-12-10_c143-attention-position/README.md)） | 　　仅CE目标位置的attention输出均值/物理顺序循环移位，同query/candidate配对CE、全矩阵L1、rank/top1与clean逐位一致性 | 只读；单ckpt两窗32候选/decoder-fp32，效应约1e−4 nats且跨窗反向、top1不变，无稳定位置利用/排序收益；不证明零信息、因果、均匀池化可替代reader或语义/泛化，不做位置训练/扫参 |
| C142（无新 §编号；[报告](../experiments/2026-12-10_c142-attention-conditions/README.md)） | 　　reader逐head有效query/source熵、caption内位置差异、跨caption同源/跨源图相似、同V均匀基线与own/non-own bootstrap | 只读；单ckpt两窗32×32，近均匀且跨caption同源cos≈.9992–.9995，own/non-own无稳定差异；不证明逐token零条件、CE/因果/grounding/泛化或均匀池化可替代reader，不做温度/池化/熵正则/新排序损失 |
| C141（无新 §编号；[报告](../experiments/2026-12-10_c141-reader-source-identity/README.md)） | 　　reader `_attend` pooled 消息的双向 source/query/residual 能量、跨 query LOO 全部源原型、paired 与 nonpaired 细胞 cosine/L2 分类 | 只读；单 ckpt 两窗32候选，source≈99.95–99.96%，paired32/32且nonpaired992/992，仅源身份保留而非配对选择；不证明逐 token 无 query 交互、语义/CE/检索/泛化/反塌缩，无新 Lean 或生产变更 |
| C140（无新 §编号；[报告](../experiments/2026-12-10_c140-spatial-permutation/README.md)） | 　　仅 own 图16×16 RGB patch 置换、非对角 CE 不变量、bf16/decoder-fp32 配对 rank/CE | 只读；未观察到正确全局布局降低 CE，效应小且部分 CI 跨0；不证明空间信息为零或无局部短语对应，不做空间/区域训练 |
| <a id="sec-2.2.16-c118"></a>[§2.2.16 C118](dev.md#sec-2.2.16-c118) | 　　固定随机QR子空间 \(r=4/8/16\)×3种子；C66两臂64 eval例、两窗、G=4；token_global/token_within/sequence_mean的PR/top1/rank99/PSD、长度分层、种子变异与CE32探索关联 | DEV / 纯只读；G=4序列均值秩帽3、rank99/r仅0.75/0.375/0.1875，PR/d仍受长度与投影种子影响，CE相关近0且不稳；暂不实现固定单P损失/不扫r，不否定所有子空间方法，无新Lean/默认变更 |
| <a id="sec-2.2.16-c120"></a>[§2.2.16 C120](dev.md#sec-2.2.16-c120) | 　　图像重建 `pixel_mean` 与 `patch_sum_mean` 的有限输出计数/梯度倍数；固定训练集 RGB 仿射只作用于 decoder 输出和重建目标，不改图像编码器输入；统计来源、checkpoint、推理反标准化、C14/PSI 边界；图像 MSE own/other/zero 源交换审计 | DEV / 默认关闭；Lean 已证 \(L_{\rm psm}=P L_{\rm pix}\) 与导数倍数、固定仿射导数，不证最佳尺度、Adam 均衡、源信息增加、语义或收敛。tiny \(P=192\)、SigLIP2 \(P=768\)；2048 张 Flickr train 前缀统计仅为抽样；训练收益待验证 |
| <a id="sec-2.2.16-c117"></a>[§2.2.16 C117](dev.md#sec-2.2.16-c117) | 　　主跨模态文本CE对text_decoder全部参数的梯度投影；δ=0旧路径、δ=1经保持requires_grad的临时detached叶子完全阻断，reader/query输入梯度和自重建保留；辅助CE不覆盖且禁止同开；B=1/g=4、PAC/DDP/checkpoint边界；固定δ=1百步 | DEV / Lean标量投影、5项专项、392项全量测试和GPU预检通过；百步未通过且不转默认：grad中位1.409但峰值9.322，唯一显著CE区间恶化，source/pooled无改善、region全负，rank99文47而PR降/top1升；不证泛化/语义/反塌缩，不扫δ/层/lr |
| <a id="sec-2.2.16-c116"></a>[§2.2.16 C116](dev.md#sec-2.2.16-c116) | 　　最终 window 在最后一次 observe 后查询；W/B 容量 \(N-G\)/\(G-1\) 截断到 d，EMA 分数计数只报 d；总 C/W/B 的 PR/top1/rank99、PSD 与漂移审计；合成突变/空块/恢复测试 | DEV / 纯只读；C66 step100 无 NaN，文本 N=79/G=4、W/B cap=75/3；EMA 快/慢滞后明显，精确窗有小幅未隔离负谱；无跨 step/长度分层，不授权 EMA 入损失或 within-PR 训练，无新 Lean/默认变更 |
| <a id="sec-2.2.16-c115"></a>[§2.2.16 C115](dev.md#sec-2.2.16-c115) | 　　C102固定16对矩阵的own/off/all-cell与训练配对分解；own、rotated_other；reader+decoder/reader-only/decoder-only/full；逐微批query/source日志、同query配对bootstrap、unseen skip32 | DEV / 只读优化诊断；own/off CE同降约3.65，错图训练也使正确对角线降3.64且top1=0；正确源小margin增量+0.00817、固定16例CI[+0.00357,+0.01294]，不能称图像无用；decoder主导CE下降，reader-only top1=9/16但unseen无收益；不证泛化/语义/收敛，不扫参/不转生产，无新Lean；修复resume显式grad checkpoint/C78覆盖 |
| <a id="sec-2.2.16-c114"></a>[§2.2.16 C114](dev.md#sec-2.2.16-c114) | 　　C66-LIF step100→200、B=1/g=4、单seed；on保留M̄ vs 仅`mbar_enabled=False`+合法空bank，其余初始化相同；训练健康、CE/source配对、pooled、heldout谱与五窗region | DEV / 未识别短训收益；loss≈6.798/6.800，pooled均1/32、rank99图163/164、文58/56、dead=0、region均负，CE/source CI跨0；不证明整套M̄/EMA/W-G无用，不分别识别EMA/W-G/calib，默认不变、无新Lean |
| <a id="sec-2.2.16-c103"></a>[§2.2.16 C103](dev.md#sec-2.2.16-c103) | 　　等权 masked sequence mean 的跨样本 PR 铰链；区别于 token 加权 \(C_B\)、全 token 行谱和按位置谱；B=1/g=4 使用第3/4个前缀，g=1恒旁路，rank-local、窗口清空、不入M̄/ckpt | DEV / Lean与8项专项、350项全量测试通过，默认0；百步稳定且项非零但配对/检索/region无跨窗口收益，不转默认/不扫参；只证有限行秩界/PR零集/尺度不变，不证onset逃逸、收敛或语义；held-out32 PR≠训练G=4前缀，不能混比 |
| <a id="sec-2.2.16-c100"></a>[§2.2.16 C100](dev.md#sec-2.2.16-c100) | 　　C99 后提出的正确 token 平均 logit 差 margin：\(L=\mathrm{softplus}(m-S_o+S_a)\)，去掉 logsumexp；复用 C1 other 源/门控/状态，独立权重，默认0 | DEV / Lean/CPU已过、100步未通过且不转默认；只证有限标量正性/导数，不证真实参数梯度/有界/检索/收敛。g=1因每step清源恒旁路，g=4首块无other；可经logit尺度降损而非改善CE，非InfoNCE/语义证明 |
| <a id="sec-2.2.16-c89"></a>[§2.2.16 C89](dev.md#sec-2.2.16-c89) | 　　新窗口 skip192/256；全部独立 other spans mask、同层跨图 donor、mask+donor、同链同词数异述与保守同义审核；固定候选池非劣界、图像簇 bootstrap、硬负例 K 支撑审计 | DEV / 只读；两 arm 上下文非劣均未通过，mask 后身份增量近零且窗口反向，C86 信号未在新总体复现；严格同义仅5 supported queries；不证明完全上下文依赖，不实现区域损失；硬负例需独立语义标签、优先 K=7/15 |
| <a id="sec-2.2.16-c86"></a>[§2.2.16 C86](dev.md#sec-2.2.16-c86) | 　　occurrence 修正；C66-GELU/LIF 同 seed 两变体 × skip0/64/128；target/other people、词数、首词及 target 面积联合层；跨图 donor、严格类型/other 面积与宽层敏感性、图像簇 bootstrap、残余连续协变量 | DEV / 只读；两 arm AB 合并 top1/MRR 均为正且3/3窗口方向一致，但仅107条/arm、小候选池，other 面积/exact 类型/宽层不完全稳定，连续首词与未选中 span 未平衡；有限复现而非独立 seed、完整 grounding 或训练收益；不实现区域损失 |
| <a id="sec-2.2.16-c84"></a>[§2.2.16 C84](dev.md#sec-2.2.16-c84) | 　　C66-LIF 两 val 窗口的同类型×词数×首词×面积平衡跨图 chain；层内 chain 去重、同层全排列、跨图 donor 敏感性、面积/中心/解析随机基线、合并图像簇 bootstrap 与连续协变量审计 | DEV / 历史只读；**chain-last 元数据覆盖已由 C86 勘误**，旧数值仅存档；当时报告有限小池信号，不能作为 occurrence-correct 最终依据，不实现损失 |
| <a id="sec-2.2.16-c82"></a>[§2.2.16 C82](dev.md#sec-2.2.16-c82) | 　　复用 C60 特征的跨图 chain 级 region-phrase 检索：同类型候选、chain 去重、5次 phrase 置换、面积/中心/随机基线与图像簇 bootstrap | DEV / 离线只读；学生 ridge 未超过置换，native 有有限身份优势但 top1≈8.8%；单窗口/人工候选/混杂边界，不接入训练、不证明定位或语义对应 |
| <a id="sec-2.2.16-c81"></a>[§2.2.16 C81](dev.md#sec-2.2.16-c81) | 　　LIF 文本 offdiag 的 skip64/96 新窗口、length/置换/paired bootstrap；reader-aligned \(C_{IT}=M_c^\top T_c/N\) 与 other-image 干预 | DEV / 只读；offdiag 相对均值稳定但长度外增量不确定；C_IT held-out 差于均值、最近邻随机且消息能量极低；不接入训练、不证明区域对应或信息上界 |
| <a id="sec-2.2.16-c78"></a>[§2.2.16 C78](dev.md#sec-2.2.16-c78) | 　　C8 式锚能量归一化平方残差作用于 frontend.norm；文本/图像独立开关、合格序列与 rank-local 口径；常数在线沿锚切方向导数为 −2，但不创造锚外方向 | DEV / 默认 0；百步未阻止早期骤降，最终文本 Z rank99=7、frontend 能量比≈0.634，但 pooled=1/32、valid CE/source 阴性、no-valid 仅弱正，不转默认/不扫参；复用 `CenteredAnchorEnergyGate.lean`，不新增谱势零集；不证明真实参数梯度、弱方向/秩恢复、配对或收益；不与 C16 余弦或最终 Z C8 混写 |
| <a id="sec-2.2.16-c80"></a>[§2.2.16 C80](dev.md#sec-2.2.16-c80) | 　　固定半正交投影 \(r=8\) 的 vech 协方差统计；context 坐标擦除+mask+均值→预测干净 EMA 统计；输入 token mask 与坐标 loss mask 分离；序列等权 MSE、空集连通零、B=1/g=4/DDP 边界 | DEV / 已接线、默认 0；预检文本两窗口 R²≈0.19/0.22、图像无正泛化，故首轮只考虑文本；`MaskedStatPrediction.lean` 只证有限 MSE/擦除代数，不证可达、无泄漏全图、优化、反塌缩或配对 |
| <a id="sec-2.2.16-c57"></a>[§2.2.16 C57](dev.md#sec-2.2.16-c57) | 　　仅取消 SigLIP 原生文本塔内部 key mask；下游 frontend/core 的 valid、SSM、位置与统计不变；C56 教师切换关闭 | DEV / 默认 False；C57a 师生同变、ridge 不能归因学生；C57b online-only 后 pooled/CE/source 仍未改善，ridge rank≈10.6/9.3、R²≈0.10–0.11；均不转默认/不扫参；C58 重复中止；不是 pad 不变或全编码器 no-mask |
| <a id="sec-2.2.16-c56"></a>[§2.2.16 C56](dev.md#sec-2.2.16-c56) | 　　C42 直接 pooler 文本教师改为固定长度、无 mask 的物理末位+head；JEPA/C43/C46 教师与学生塔 mask 不变，额外一次冻结前向 | DEV / 默认 False；100 步 NP cos 上升但 pooled/CE/source 无跨窗口配对改善，不转默认/不扫参/延长；Lean 只证均值与末位一般不同，不证明 HF 行为、可学习性、配对或收益 |
| <a id="sec-2.2.16-c55"></a>[§2.2.16 C55](dev.md#sec-2.2.16-c55) | 　　原生 SigLIP 文本 right-pad/attention mask/末位 EOS 前提审计；位置、左右 pad、截断、词序/随机内容控制；C49 学生位置读出与 ridge、学生塔 eval-only no-mask 反事实 | DEV / 只读；无 mask 固定末位两窗口 32/32，mask/EOS/截断显著下降，随机内容近随机、词序打乱仍强；不是 pad 不变句向量或学生配对证据 |
| <a id="sec-2.2.16-c54"></a>[§2.2.16 C54](dev.md#sec-2.2.16-c54) | 　　C49/C53 pooled Z train128→eval 双向 kernel ridge；明确 λ、训练拟合、1-based 行 rank 与 mapped 行列指标 | DEV / 只读；C49 λ=0.1 训练行 100% 拟合，held-out 最好 4/32；高 cos 不等于检索泛化，不扫 λ/不提新损失 |
| <a id="sec-2.2.16-c53"></a>[§2.2.16 C53](dev.md#sec-2.2.16-c53) | 　　C18/C20 冻结frontend时曾连带冻结随机SigLIP连接器；仅豁免patch_embed.proj，其余冻结与PAC分组不变 | DEV / 默认False；100步连接器确实更新、NP cos小升，但rank99降至115/10、pooled/CE/source无稳定改善且step+14%；不转默认/不扫参/延长；Lean只证标量导数与零梯度边界 |
| <a id="sec-2.2.16-c52"></a>[§2.2.16 C52](dev.md#sec-2.2.16-c52) | 　　dense 全 mask cross-CE 进一步排除 tokenizer special/句界 ID，只过滤跨模态目标，不改自重建/JEPA；ID 由入口写入 cfg | DEV / 默认 False；100 步稳定但 online/target/NP top1≤1/32、CE top1≤2/32、main Δ 全负、source other−own<0，内容词 CE≈6.366 未改善；不转默认/不扫参/延长；Lean 只证子集/分解/空集 |
| <a id="sec-2.2.16-c51"></a>[§2.2.16 C51](dev.md#sec-2.2.16-c51) | 　　高秩冻结前端、全 mask query 下把 cross-CE 从 replaced-active 扩为全部有效位置；与 C49 同配方单变量 100 步复验 | DEV / 默认 False；dense CE 下降且 rank99=161/58，但 pooled top1=1/32、CE top1≤2/32、跨窗口 Δ 不稳，zero-attn−own 转负；不转默认/不扫参/延长；DenseCrossModalCE Lean 不证明收益 |
| <a id="sec-2.2.16-c45"></a>[§2.2.16 C45](dev.md#sec-2.2.16-c45) | 　　CE 行/列难度分解与 leave-one-target-row-out source 校准、直接干净文本 decoder 对照、train128→eval 逐 token ridge | DEV / 只读；行均值 std≈1.1–1.4、source 列均值 std≈0.001–0.009；最好 LOO 单窗口 top1=4/32、rank≈12.72；直接文本 CE≈6.08/6.10；ridge R²≈0.28–0.32，均不证明配对或严格上界 |
| <a id="sec-2.2.16-c44"></a>[§2.2.16 C44](dev.md#sec-2.2.16-c44) | 　　reader pre-LN/post-LN 源增益与干净文本 oracle 反事实，区分消息幅度、LN 尺度和 reader/decoder 样本利用 | DEV / 只读；pre-LN 增益被 LayerNorm 抵消，post-LN 2/4 无稳定配对改善；文本 oracle other−own≈+0.00278/16 中 11 例，与图像相近；不证明信息缺失、decoder 无记忆或局部对应不可能 |
| <a id="sec-2.2.16-c43"></a>[§2.2.16 C43](dev.md#sec-2.2.16-c43) | 　　C42 后教师共同分量诊断与历史均值残差蒸馏：上一 step detach EMA 的 Z/投影/教师均值、B=1 非自身中心化、步末提交与 checkpoint 恢复；含 C43a 重复追加的 2× 实现更正与 C43b 等权复验 | DEV / 默认 0；平移抵消/均值零和已证；教师中心化 top1=12/10、7/11；C43b CE 四窗口弱正但 top1≤2/32、pooled 随机、原 Z 残差 Δ<0；不转默认/不扫参/延长，不证明配对或 grounding |
| <a id="sec-2.2.16-c42"></a>[§2.2.16 C42](dev.md#sec-2.2.16-c42) | 　　原生 SigLIP pooler 的逐样本方向保持：共同 Z masked mean→线性教师坐标、fp32 余弦、B=1 旁路、教师 detach；含 C41 双端原生 pooler/最后位置语义与 C40 ridge 边界 | DEV / 默认 0；有限抽象余弦界已证；100 步 NP 1.016→0.333、rank99=161/61，但原/投影 pooled top1≤2/32、CE top1≤2/32、source16 other−own<0；不转默认/不扫参/不延长，不证明可表示性、优化、语义、反塌缩或检索泛化 |
| <a id="sec-2.2.16-c36"></a>[§2.2.16 C36](dev.md#sec-2.2.16-c36) | 　　C27 完整 resume 至 step300 的单次预算对照：保留原 schedule 分母，区分流式游标不可精确恢复与一般 zero 源效用 | DEV / 300 步；rank99=164/55、pooled 随机、main32 负间隔；zero−own=+0.269/14/16 而 other−own≈0；不再延长/扫参，不排除更长或更多唯一数据 |
| <a id="sec-2.2.16-c34"></a>[§2.2.16 C29–C35](dev.md#sec-2.2.16-c34) | 　　reader 小集合记忆与隔离训练、候选重复审计、文本塔 mask 反事实、train 窗口 CE、原生教师 ridge 与 cross 梯度可达性的联合边界 | DEV / 仅诊断；4/4 可记忆但不迁移，zero utility≠配对，pooled 高 cos≠检索；不扫参/不延长/不转默认，不排除非线性或区域对应 |
| <a id="sec-2.2.16-c28"></a>[§2.2.16 C28](dev.md#sec-2.2.16-c28) | 　　只替换图像→文本 reader 的低秩多通道乘性门控关系场；λ=0 源值门控与 λ=1 完整乘积两臂，含空 source/MLP 边界、非等参数对照和成本口径 | DEV / 默认 attention；K=4/r=16；100 步两臂稳定且成本相近；λ=1 四窗口弱正但 top1≤3/32、pooled 随机、source16 8/16；不转默认/不扫参/不延长，不证明配对或 grounding |
| <a id="sec-2.2.16-c27"></a>[§2.2.16 C27](dev.md#sec-2.2.16-c27) | 　　全 mask query 下复用 detached other-source CE margin；other 分支补齐 q_valid/pad_id，区分 single-other 方向、候选 CE、pooled 检索与一般 zero-source 效用 | DEV / 默认 0；100 步；all-mask source16 other−own=+0.00190、10/16，但候选两窗口均负、top1≤2/32、pooled 随机、zero−own=−0.0435；不转默认/不扫参/不延长，不证明配对或 grounding |
| <a id="sec-2.2.16-c26"></a>[§2.2.16 C26](dev.md#sec-2.2.16-c26) | 　　全 mask query 两臂对照：C25 zero-utility 对 held-out zero−own、other−own、top1/rank99/pooled 的分别影响，区分一般源效用与样本特异性 | DEV / 默认 0；100 步；zero−own −0.0129→+0.0693、13/16 zero 更差，但 other−own=−0.00407、top1/pooled 随机；不转默认/不扫参/不延长，不证明正确配对或 grounding |
| <a id="sec-2.2.16-c25"></a>[§2.2.16 C25](dev.md#sec-2.2.16-c25) | 　　own-vs-zero-attention source utility margin：detached 无 attention 基线保留 query 残差/MLP/q_valid，B=1/g=1 无需负源，空 source 行旁路；复用 C1 排序代数与独立有限 Lean witness | DEV / 默认 0；Lean 与 B=1 回归通过；100 步 rank99=159/60，context Δ两窗口小正但 top1=3/32、1/32，source16 other−own=−0.00685、zero−own=+0.00117，pooled 随机；不转默认/不扫参/不延长，不证明普遍无效或 grounding |
| <a id="sec-2.2.16-c24"></a>[§2.2.16 C24](dev.md#sec-2.2.16-c24) | 　　高秩 Z 的只读 token 集合 top-k/Chamfer 检索：raw、序列内与全局去共模、pooled 零向量边界 | DEV / 无新损失或 Lean；32 样本最好仅 2/32，去共模无稳定改善，不实现/不扫参；不排除学习式或其他层对应 |
| <a id="sec-2.2.16-c22"></a>[§2.2.16 C22](dev.md#sec-2.2.16-c22) | 　　reader/decoder 与 head/core 短程交替优化：冻结参数不切断经模块回传、恢复 Adam 历史的选择性更新、同一 replay 窗口与未固定 mask RNG 的短窗噪声边界、共享 core 别名审计及固定探针门禁 | DEV / 诊断脚本与有限 Lean；25 步 A/B/joint 均未通过稳定配对门禁，重复 B 的 main32 context 异号；不延长/不扫参/不转默认；不证明交替收敛、普遍无效或配对收益 |
| <a id="sec-2.2.16-c21"></a>[§2.2.16 C21](dev.md#sec-2.2.16-c21) | 　　C20 高秩背景上的 detach own/other CE margin：首窗口弱正、skip32 未复现、单负源不一致与 eval seed/skip 边界 | DEV / 默认 0；100 步；不转默认/不扫参；不证明普遍有效或无效 |
| <a id="sec-2.2.16-c20"></a>[§2.2.16 C20](dev.md#sec-2.2.16-c20) | 　　冻结预训练 SigLIP 图像前端的高秩组合消融：复用既有前端与冻结边界，检验预训练视觉特征在高秩下是否改善 held-out 配对与 reader 源优势 | DEV / 实验候选；无新损失或 Lean 命题，不预判配对收益 |
| <a id="sec-2.2.16-c19"></a>[§2.2.16 C19](dev.md#sec-2.2.16-c19) | 　　高秩双臂冻结背景上复用既有对称 pooled PC：小 G 局部窗口、共同余弦上升、秩保持与配对泛化边界 | DEV / 默认 0；Lean 复用 PC2；100 步 rank99=49/50 但检索 1/32、0/32、CE 无稳定间隔，不扫权/温度/扩大 B；不排除 token 级对应 |
| <a id="sec-2.2.16-c18"></a>[§2.2.16 C18](dev.md#sec-2.2.16-c18) | 　　冻结在线模态前端的定位性消融：参数不更新≠前端对输入恒定，前端可分≠最终 Z 可分；冻结协议、优化器/EMA/checkpoint 边界、逐层几何与配对门禁 | DEV / 已实现、默认 0；Lean 与 B=1 回归通过；文本单冻 100 步 rank99=52、PR=6.60、dead=0；双臂 rank99=48/51、dead=0，但检索/CE/ridge 无配对优势，不转默认；冻结只作定位开关，高秩不等于对齐 |
| <a id="sec-2.2.16-c17"></a>[§2.2.16 C17](dev.md#sec-2.2.16-c17) | 　　anchor 特征方向上的白化完整残差：detach 协方差基、ρ 相对特征值门、r_cap、逐方向 nλ 归一化、严格 B=1 无方向旁路、谱梯度行空间限制与训练裁决 | DEV / 已实现、默认 0；Lean 有限二次型与 B=1 回归通过；100 步 raw 不降、文本 rank99=2、检索近随机，不转默认/不扫权/不追加图像臂；不证明特征基语义或跨模态收益 |
| <a id="sec-2.2.16-c16"></a>[§2.2.16 C16](dev.md#sec-2.2.16-c16) | 　　frontend 最终 norm 输出（head 前）的逐序列居中 anchor 余弦：全有效位 active、空集合/能量边界、非零梯度预检、低能量相对秩与下游再压缩 | DEV / 已实现、默认 0；复用居中代数 Lean 与 B=1 回归；100 步文本 raw loss 降但能量≈0.001、最终 rank99=2、检索/CE 失败，不转默认/不扫权；不证明样本身份或配对 |
| <a id="sec-2.2.16-c15"></a>[§2.2.16 C15](dev.md#sec-2.2.16-c15) | 　　文本 replaced 位置 context/frozen-anchor Z 的逐序列去均值余弦：共模消除、零居中向量 Torch 距离=1、active 空旁路、预检梯度与训练门禁 | DEV / 已实现、默认 0；复用居中代数 Lean，B=1 回归通过；文本 PR/rank99=2.111/4、bimodal 图像=1.207/4，两臂检索 1/32，不转默认；不证明配对、互信息、谱恢复或语义 |
| <a id="sec-2.2.16-c14"></a>[§2.2.16 C14](dev.md#sec-2.2.16-c14) | 　　被替换位置 masked-context 同模态像素/token 重建：干净自重建缺口、active 集合、空旁路、稀疏 CE、泄漏与代价边界 | DEV / 已实现、默认 0；有限 Lean 与 B=1 回归通过；100 步重建下降但 PR/rank99/检索失败，文本全 mask 消融近不变，不转默认；不证明跨模态配对、谱秩或零互信息 |
| <a id="sec-2.2.16-c13"></a>[§2.2.16 C13](dev.md#sec-2.2.16-c13) | 　　被替换位置 context→stopgrad target 直接余弦：active 集合、空旁路、绕过 predictor、mask 敏感性、梯度预检与 100 步裁决 | DEV / 已实现、默认 0；有限代数 Lean 与 B=1/g=1、g=4 回归通过；direct 0.550→0.047 但文本 mask 仍近不变、图像 PR/rank99=1.165/4、文本=1.268/2、检索 1/32，不转默认；语义/身份/互信息未证 |
| <a id="sec-2.2.16-c12"></a>[§2.2.16 C12](dev.md#sec-2.2.16-c12) | 　　SSM `norm1` 前逐序列 token 共模插值：差分不变、均值缩放、幂等、常数边界、只读谱反事实、JEPA 梯度预检与 λ0.25 训练裁决 | DEV / 已实现、默认 0；有限代数 Lean 与 B=1 回归通过；30 步图像 PR 升但 std/dead/rank99 失败、文本 rank99=2、检索 1/32，不转默认/不扫 λ；LN 后与语义收益未证 |
| <a id="sec-2.2.16-c11"></a>[§2.2.16 C11](dev.md#sec-2.2.16-c11) | 　　中间前端 block5 的逐 token 余弦锚：方向保持、mask 均值、空集合、零向量边界与 E1 梯度预检 | DEV / CPU/GPU 已实现、默认关闭；非零向量余弦与 masked 代数 Lean 已过；30 步训练稳定但 held-out 图像 PR=1.072/rank99=3、文本 PR=1.088/rank99=2、检索 1/32，不转默认；语义/配对未证 |
| <a id="sec-2.2.16-c10"></a>[§2.2.16 C10](dev.md#sec-2.2.16-c10) | 　　可达子空间单侧弱方向地板：top1 豁免、\(\lambda_{2:r}\ge\alpha\) 零集、零谱导数 −2、N≤2 不激活、固定基二次型梯度 | DEV / CPU 已实现、默认关闭；有限代数 Lean 已过；精确秩 1 表示梯度为零；E1 GPU 预检梯度仅约 PR 的 1/20，按门禁不启动训练；训练收益/eigh 旋转/语义未证 |
| <a id="sec-2.2.16-c9"></a>[§2.2.16 C9](dev.md#sec-2.2.16-c9) | 　　锚谱插值 top-r：β 能量保持、共同 1/d 归一化、锚点残差/PR 恒等式，以及空/单 token/r<2/低能量/r99=1 的正交标记 | DEV / CPU/GPU 已实现、默认关闭；有限代数与固定基 surrogate 方向导数 Lean 已过，B=1 回归通过；C9-E1 w=5 出现大损失/梯度瞬态且 PR/rank99 未达标，否定转默认；特征基旋转/完整 eigh 微分、DDP 未证 |
| <a id="sec-2.2.16-c8"></a>[§2.2.16 C8](dev.md#sec-2.2.16-c8) | 　　锚能量归一化 C7 + 绝对能量门控的序列内 PR：合格集合、常数在线 L=1、梯度缩放、当前 microbatch Cw、动态 r、detach 能量门与联合验收 | DEV / CPU 已实现、默认关闭；有限代数与 B=1 CPU 回归通过；E0/E1 均未通过联合验收；C7-N 提高图像能量但使 held-out PR 1.52→1.08、rank99 24→3；E2 暂缓，待梯度归因 |
| <a id="sec-2.2.16-c7"></a>[§2.2.16 C7](dev.md#sec-2.2.16-c7) | 　　居中冻结锚几何保持：序列内去均值、有效位均方、能量恒等式与界、坐标/方向导数、常数在线负方向 witness、锚恒定的常数零集及多序列 token 加权 | DEV / 未实现；核心有限代数已证，32 eval+32 train 样本的非恒定/长度覆盖通过，但逐维秩健康/参数梯度/DDP/训练收益未证 |
| <a id="sec-2.2.16-c6"></a>[§2.2.16 C6](dev.md#sec-2.2.16-c6) | 　　逐 token 冻结锚回归：不依赖批离散度的表示级逃逸、有效位均方、常数在线方向导数与参数 Jacobian 边界；anchor30 短程未恢复能量/配对 | DEV / 默认关闭；核心有限代数已证，30 步实验否定转默认，真实锚质量/训练收益未证 |
| <a id="sec-2.2.16-c5"></a>[§2.2.16 C5](dev.md#sec-2.2.16-c5) | 　　能量—秩解耦与教师稠密 grounding：逐维 escape、最小 PR 铰链、tokenizer 字符区间对齐、软蒸馏、零初始化上下文 reader 偏置及联合验收 | DEV / MPR 实验项默认关；有限谱代数已证，30 步 A1 因能量塌缩否决、不进入教师 A2；教师部分未实现 |
| <a id="math-L2703"></a><a id="sec-2.3"></a>[§2.3](dev.md#sec-2.3) | 　纤维几何与数据处理不等式（验证有损性） | DEV |
| <a id="math-L2750"></a><a id="sec-2.4"></a>[§2.4](dev.md#sec-2.4) | 　率失真地板与模态不对称 | DEV |
| <a id="math-L2785"></a><a id="sec-2.5"></a>[§2.5](dev.md#sec-2.5) | 　确定性信息瓶颈——为什么是"摘要"而非随机丢弃 | DEV |
| <a id="math-L2810"></a><a id="sec-2.6"></a>[§2.6](archive.md#sec-2.6) | 　不可压缩内容的生成元化压缩 | 归档 |
| <a id="math-L2954"></a><a id="sec-2.6.1"></a>[§2.6.1](archive.md#sec-2.6.1) | 　　推理路径关闭 $\rho$ 压缩：训练—推理解耦与 batch 无关性 | 归档 |
| <a id="math-L3006"></a><a id="sec-2.7"></a>[§2.7](dev.md#sec-2.7) | 　视觉通道 $R_I$ 与马赛克同构（plan P2） | DEV |
| <a id="math-L3035"></a><a id="sec-2.8"></a>[§2.8](dev.md#sec-2.8) | 　规模不变性：信息论结论跨规模的统一性验证与数值取舍 | DEV |
| <a id="math-L3082"></a><a id="sec-2.9"></a>[§2.9](dev.md#sec-2.9) | 　替代结构：CARO——把「按 ρ 丢/留 → 落入 Z → 在 Z 中对齐并推理」折叠为单一门控结合扫描态 | DEV |
| <a id="math-L3088"></a><a id="sec-2.9.1"></a>[§2.9.1](dev.md#sec-2.9.1) | 　　定义 | DEV |
| <a id="math-L3125"></a><a id="sec-2.9.2"></a>[§2.9.2](dev.md#sec-2.9.2) | 　　与既有流水线的对应（折叠了什么） | DEV |
| <a id="math-L3135"></a><a id="sec-2.9.3"></a>[§2.9.3](dev.md#sec-2.9.3) | 　　复杂度对比（追平 / 超越 Transformer 与 Mamba） | DEV |
| <a id="math-L3149"></a><a id="sec-2.9.4"></a>[§2.9.4](dev.md#sec-2.9.4) | 　　长程注意力：维持并超越 | DEV |
| <a id="math-L3155"></a><a id="sec-2.9.5"></a>[§2.9.5](dev.md#sec-2.9.5) | 　　契约核对（对照 AGENTS 规则与 math.md 既有前提） | DEV |
| <a id="math-L3163"></a><a id="sec-2.9.6"></a>[§2.9.6](dev.md#sec-2.9.6) | 　　Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理） | DEV |
| <a id="math-L3179"></a><a id="sec-2.10"></a>[§2.10](dev.md#sec-2.10) | 　替代结构：Looped Encoder——把「$E$ 主干 $\to$ $Z$」的前馈链折叠为权重共享的内部循环 | DEV |
| <a id="math-L3185"></a><a id="sec-2.10.1"></a>[§2.10.1](dev.md#sec-2.10.1) | 　　定义 | DEV |
| <a id="math-L3207"></a><a id="sec-2.10.2"></a>[§2.10.2](dev.md#sec-2.10.2) | 　　线性化骨架与收敛（DEQ 极限） | DEV |
| <a id="math-L3233"></a><a id="sec-2.10.3"></a>[§2.10.3](dev.md#sec-2.10.3) | 　　收益与代价：参数 / 算力 / 串行深度 / 显存 | DEV |
| <a id="math-L3251"></a><a id="sec-2.10.4"></a>[§2.10.4](dev.md#sec-2.10.4) | 　　主要代价：梯度衰减与有效信用分配深度 | DEV |
| <a id="math-L3267"></a><a id="sec-2.10.5"></a>[§2.10.5](dev.md#sec-2.10.5) | 　　表达力包含：回环 = 同深度前馈的权重绑定对角 | DEV |
| <a id="math-L3285"></a><a id="sec-2.10.6"></a>[§2.10.6](dev.md#sec-2.10.6) | 　　契约核对（对照 AGENTS 规则与 math.md 既有前提） | DEV |
| <a id="math-L3298"></a><a id="sec-2.10.7"></a>[§2.10.7](dev.md#sec-2.10.7) | 　　Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理） | DEV |
| <a id="math-L3320"></a><a id="sec-2.11"></a>[§2.11](archive.md#sec-2.11) | 　跨模态训练速率对齐：编码器侧的统计同空间改造（方向 A / B / C 与统一方案 D） | 归档 |
| <a id="math-L3330"></a><a id="sec-2.11.0"></a>[§2.11.0](archive.md#sec-2.11.0) | 　　统一诊断：沿流水线的"统计空间错配" | 归档 |
| <a id="math-L3355"></a><a id="sec-2.11.1"></a>[§2.11.1](archive.md#sec-2.11.1) | 　　方向 A：模态前端可逆仿射标定 + 序列级方差谱匹配 | 归档 |
| <a id="math-L3401"></a><a id="sec-2.11.2"></a>[§2.11.2](archive.md#sec-2.11.2) | 　　方向 B：$Z$ 序列级健康信号调制 ρ 阈值（澄清：ρ 只在 token 层有损，$Z$ 从不丢弃） | 归档 |
| <a id="math-L3431"></a><a id="sec-2.11.3"></a>[§2.11.3](archive.md#sec-2.11.3) | 　　方向 C：per-modality 自适应 $\lambda$（共享 $\lambda$ 的代数障碍） | 归档 |
| <a id="math-L3467"></a><a id="sec-2.11.4"></a>[§2.11.4](archive.md#sec-2.11.4) | 　　统一方案 D：以共享摘要 $\hat W$ 为中心的"统计同空间"编码器 | 归档 |
| <a id="math-L3501"></a><a id="sec-2.11.5"></a>[§2.11.5](archive.md#sec-2.11.5) | 　　三档伸缩、GPU 友善与契约核对 | 归档 |
| <a id="math-L3514"></a><a id="sec-2.11.6"></a>[§2.11.6](archive.md#sec-2.11.6) | 　　Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理） | 归档 |
| <a id="math-L3534"></a><a id="sec-2.11.7"></a>[§2.11.7](archive.md#sec-2.11.7) | 　　实现落地注记（历史归档；当前代码已移除） | 归档 |
| <a id="math-L3556"></a><a id="sec-2.12"></a>[§2.12](dev.md#sec-2.12) | 共享/私有架构分解的最优性审计：薄接口 + 厚共享主干的推导与边界（推导 + Lean 验证） | DEV |
| <a id="math-L3560"></a><a id="sec-2.12.1"></a>[§2.12.1](dev.md#sec-2.12.1) | 　设定：共享因子 $Y$ 与私有残差 $S_m$ | DEV |
| <a id="math-L3569"></a><a id="sec-2.12.2"></a>[§2.12.2](dev.md#sec-2.12.2) | 　预测信息分解 | DEV |
| <a id="math-L3577"></a><a id="sec-2.12.3"></a>[§2.12.3](dev.md#sec-2.12.3) | 　三种制度（regime） | DEV |
| <a id="math-L3583"></a><a id="sec-2.12.4"></a>[§2.12.4](dev.md#sec-2.12.4) | 　核心命题 D：分解严格支配两个极端（Lean 已证） | DEV |
| <a id="math-L3606"></a><a id="sec-2.12.5"></a>[§2.12.5](dev.md#sec-2.12.5) | 　与当前实现的对照 + 可行性结论 | DEV |
| <a id="math-L3613"></a><a id="sec-2.12.6"></a>[§2.12.6](dev.md#sec-2.12.6) | 　Lean 门禁表 | DEV |
| <a id="sec-2.12.7"></a>[§2.12.7](dev.md#sec-2.12.7) | 　候选：厚模态接口与统一 Z 上的共享关系核心；默认去池化、任务 / 统计迁移、接口契约与恢复条件 | DEV |
| <a id="sec-2.12.7-p0"></a>[§2.12.7 P0](dev.md#sec-2.12.7-p0) | 　M3/MJEPA 方向梯度审计、C72 GELU 交叉引用、LIF 复验、I2T cp/CE 局部分量与 MJEPA mask 集合核对 | DEV / 只读；shared-core 无稳定方向冲突，AGD/MoE 不优先；I2T 后期 cp/CE 弱负相关；masked L1 须先明确 mask 集合与 Lean 边界 |
| <a id="math-L3623"></a><a id="sec-2.13"></a>[§2.13](dev.md#sec-2.13) | 主干家族与深度的条件最优性审计：transformer / mamba / hybrid + 层数 depth（推导 + Lean 验证） | DEV |
| <a id="math-L3627"></a><a id="sec-2.13.1"></a>[§2.13.1](dev.md#sec-2.13.1) | 　三类算子的数学刻画 | DEV |
| <a id="math-L3637"></a><a id="sec-2.13.2"></a>[§2.13.2](dev.md#sec-2.13.2) | 　命题 C：复杂度交叉（Lean 已证） | DEV |
| <a id="math-L3660"></a><a id="sec-2.13.3"></a>[§2.13.3](dev.md#sec-2.13.3) | 　命题 N：无免费午餐——没有家族无条件最优（Lean 已证） | DEV |
| <a id="math-L3669"></a><a id="sec-2.13.4"></a>[§2.13.4](dev.md#sec-2.13.4) | 　命题 B 与深度：局部混合的 reach 展宽下界（Lean 已证）+ 对当前全局主干的诚实区分 | DEV |
| <a id="math-L3686"></a><a id="sec-2.13.5"></a>[§2.13.5](dev.md#sec-2.13.5) | 　Hybrid 的条件最优性 + 可行性结论 | DEV |
| <a id="math-L3695"></a><a id="sec-2.13.6"></a>[§2.13.6](dev.md#sec-2.13.6) | 　Lean 门禁表 | DEV |
| <a id="sec-2.14"></a>[§2.14](dev.md#sec-2.14) | 动态关系场：低秩乘性门控关系算子的置换 / mask、幅度与条件收缩、复杂度、Lean 边界和实验否决条件（未接入生产） | DEV |
| <a id="sec-2.14.1"></a>[§2.14.1](dev.md#sec-2.14.1) | 　问题、非目标与最小对象 | DEV |
| <a id="sec-2.14.2"></a>[§2.14.2](dev.md#sec-2.14.2) | 　置换、有效位与空集合契约 | DEV |
| <a id="sec-2.14.3"></a>[§2.14.3](dev.md#sec-2.14.3) | 　幅度界与源扰动界 | DEV |
| <a id="sec-2.14.4"></a>[§2.14.4](dev.md#sec-2.14.4) | 　阻尼迭代的收缩边界 | DEV |
| <a id="sec-2.14.5"></a>[§2.14.5](dev.md#sec-2.14.5) | 　非单射与梯度可达性边界 | DEV |
| <a id="sec-2.14.6"></a>[§2.14.6](dev.md#sec-2.14.6) | 　复杂度、参数与 GPU 路径 | DEV |
| <a id="sec-2.14.7"></a>[§2.14.7](dev.md#sec-2.14.7) | 　与更简单构造的比较 | DEV |
| <a id="sec-2.14.8"></a>[§2.14.8](dev.md#sec-2.14.8) | 　Lean 证据与未形式化部分 | DEV |
| <a id="sec-2.14.9"></a>[§2.14.9](dev.md#sec-2.14.9) | 　最小验证与否决条件 | DEV |
| <a id="sec-2.15"></a>[§2.15](dev.md#sec-2.15) | 任意模态通用 Z-Core：单一共享 set reader、类型/时间/版本记忆、空源与置换、条件值梯度、非单射、O(K) 模块数与冻结+路由隔离；核心 Lean 已过，未实现/未证语义或收益 | DEV / 数学与 Lean 已证，生产未接入 |
| <a id="sec-2.15.1"></a>[§2.15.1](dev.md#sec-2.15.1) | 　问题、对象与非目标：区分接口、条件代数和经验语义 | DEV |
| <a id="sec-2.15.2"></a>[§2.15.2](dev.md#sec-2.15.2) | 　共享 set reader、Z 唯一内容接口与记忆时间/版本/未来隔离 | DEV |
| <a id="sec-2.15.3"></a>[§2.15.3](dev.md#sec-2.15.3) | 　可学习值路径、空源零梯度与非单射边界 | DEV |
| <a id="sec-2.15.4"></a>[§2.15.4](dev.md#sec-2.15.4) | 　O(K) 模块增量、P/U 双轨、旧参数冻结与旧路由隔离 | DEV |
| <a id="sec-2.15.5"></a>[§2.15.5](dev.md#sec-2.15.5) | 　B=1、恢复、三档/GPU 成本与替代构造 | DEV |
| <a id="sec-2.15.6"></a>[§2.15.6](dev.md#sec-2.15.6) | 　Lean 证据、未形式化部分与后续实现/实验门禁 | DEV |
| <a id="sec-2.15.7"></a>[§2.15.7](dev.md#sec-2.15.7) | 　数学审查：共同坐标/度量非唯一、Z 信息上限、Bayes 单调性与 softmax 新源稀释、无配对对应不可辨识、单正例假负例、token 级监督；接口可行不等于语义对齐 | DEV / 信息论与条件方差推导 + 有限 Lean witness |
| <a id="sec-2.15.8"></a>[§2.15.8](dev.md#sec-2.15.8) | 　路由/Adapter：旧 query 白名单与路由隔离、模态内 softmax + 模态级门控、独立零门控残差、缺失模态协议、冻结/EMA/DDP 验收；含当前定长张量+文本 mask 的事实边界 | DEV / 部分门控与权重定理已 Lean 证，未实现 |
| <a id="sec-2.15.9"></a>[§2.15.9](dev.md#sec-2.15.9) | 　自适应变长槽位：保留完整 token、Mmax 候选 + 每样本 Kb/slot_valid、离散选择边界、Z 重构覆盖与 capacity_cap 回退、P/U 监督、成本与 B=1 边界 | DEV / 槽位权重/上限已 Lean 证，选择算法与重构未证 |
| <a id="math-L3708"></a><a id="sec-3"></a>[§3](dev.md#sec-3) | 阶段二 · 对齐与推理：表征空间的统一与计算 | 混合 |
| <a id="math-L3710"></a><a id="sec-3.1"></a>[§3.1](active.md#sec-3.1) | 　从共享性假设到硬对齐 | 现行 |
| <a id="math-L3714"></a><a id="sec-3.2"></a>[§3.2](active.md#sec-3.2) | 　编译器/解释器与交叉掩码（plan P6） | 现行 |
| <a id="math-L3758"></a><a id="sec-3.3"></a>[§3.3](archive.md#sec-3.3) | 　互补压缩与多模态 codec（plan P7） | 归档 |
| <a id="math-L3780"></a><a id="sec-3.4"></a>[§3.4](active.md#sec-3.4) | 　多模态硬对齐的训练策略（PAC） | 现行 |
| <a id="math-L3833"></a><a id="sec-3.4.1"></a>[§3.4.1](archive.md#sec-3.4.1) | 　　与当前实现的偏离（文档审计） | 归档 |
| <a id="sec-3.4.2-c50"></a>[§3.4.2 C50](active.md#sec-3.4.2-c50) | 　　损失观测 parts 与实际 loss_contrib 的口径、按目标模态的 PAC 门控、CF 单次门控归因及 ZU 组装 | ACTIVE / 实现更正；`LossAttribution.lean` 只证有限标量恒等式；默认图像锚定 total 不变，文本锚定 CF/ZU 旧目标需重读，不证明训练收益 |
| <a id="math-L3844"></a><a id="sec-3.4.2"></a>[§3.4.2](active.md#sec-3.4.2) | 　　平稳性门控的多阶段课程（Stationarity-Gated Curriculum） | 现行 |
| <a id="math-L3931"></a><a id="sec-3.5"></a>[§3.5](dev.md#sec-3.5) | 　描述与推理：隐含模式 $h$（plan P5） | DEV |
| <a id="math-L3955"></a><a id="sec-3.6"></a>[§3.6](dev.md#sec-3.6) | 　预测-校正闭环观测器（plan P8） | DEV |
| <a id="math-L3992"></a><a id="sec-3.7"></a>[§3.7](active.md#sec-3.7) | 　文字的时间性与情态：表征空间的可容纳边界 | 混合 |
| <a id="math-L4086"></a><a id="sec-3.7.1"></a>[§3.7.1](dev.md#sec-3.7.1) | 　　与 Loop Transformer / DEQ 的关系（参考） | DEV |
| <a id="math-L4135"></a><a id="sec-3.7.2"></a>[§3.7.2](dev.md#sec-3.7.2) | 　　可解释最短流的算法族 | DEV |
| <a id="math-L4149"></a><a id="sec-3.7.3"></a>[§3.7.3](active.md#sec-3.7.3) | 　　并行扫描收缩算子（PSCO）：算子迭代的 GPU 加速（备选） | 现行 |
| <a id="math-L4312"></a><a id="sec-3.7.4"></a>[§3.7.4](active.md#sec-3.7.4) | 　　选择性扫描（mamba_ssm）后端的谱夹层契约：连续 SSM → ZOH 离散化 | 现行 |
| <a id="math-L4361"></a><a id="sec-3.8"></a>[§3.8](active.md#sec-3.8) | 　重建作为预测的特例：统一预测框架 | 现行 |
| <a id="math-L4416"></a><a id="sec-3.9"></a>[§3.9](active.md#sec-3.9) | 　算子谱系：重建到生成的统一 | 现行 |
| <a id="math-L4462"></a><a id="sec-3.10"></a>[§3.10](dev.md#sec-3.10) | 　替代结构：Looped Z-Reasoner——把「Z 内 N 步算子复合 / 解码流」折叠为权重共享的不动点回环 | DEV |
| <a id="math-L4473"></a><a id="sec-3.10.1"></a>[§3.10.1](dev.md#sec-3.10.1) | 　　定义 | DEV |
| <a id="math-L4506"></a><a id="sec-3.10.2"></a>[§3.10.2](dev.md#sec-3.10.2) | 　　线性化骨架与收敛（DEQ 极限） | DEV |
| <a id="math-L4518"></a><a id="sec-3.10.3"></a>[§3.10.3](dev.md#sec-3.10.3) | 　　收益与代价：参数 / 算力 / 串行深度 / 显存 / 表达力 / 优化 | DEV |
| <a id="math-L4539"></a><a id="sec-3.10.4"></a>[§3.10.4](dev.md#sec-3.10.4) | 　　主要代价：梯度衰减、收缩约束与状态依赖非自治性 | DEV |
| <a id="math-L4565"></a><a id="sec-3.10.5"></a>[§3.10.5](dev.md#sec-3.10.5) | 　　表达力包含的精细版：回环 $=$ 各步取自 $\operatorname{im}\Psi$ 的前馈 | DEV |
| <a id="math-L4581"></a><a id="sec-3.10.6"></a>[§3.10.6](dev.md#sec-3.10.6) | 　　契约核对（对照 AGENTS 规则与 math.md 既有前提） | DEV |
| <a id="math-L4594"></a><a id="sec-3.10.7"></a>[§3.10.7](dev.md#sec-3.10.7) | 　　Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理） | DEV |
| <a id="math-L4611"></a><a id="sec-3.11"></a>[§3.11](dev.md#sec-3.11) | 　时间分层与慢/快谱分离（借鉴 H-JEPA） | DEV |
| <a id="math-L4615"></a><a id="sec-3.11.1"></a>[§3.11.1](dev.md#sec-3.11.1) | 　　Q1：可预测性判据的数学地位——收缩谱上的慢/快分离 | DEV |
| <a id="math-L4626"></a><a id="sec-3.11.2"></a>[§3.11.2](dev.md#sec-3.11.2) | 　　Q2：框架是否已隐含时间分层——关联扫描的跨步前缀 | DEV |
| <a id="math-L4634"></a><a id="sec-3.11.3"></a>[§3.11.3](dev.md#sec-3.11.3) | 　　更优方案：谱时间分层（Spectral Timescale Hierarchy, STH） | DEV |
| <a id="math-L4647"></a><a id="sec-3.11.4"></a>[§3.11.4](dev.md#sec-3.11.4) | 　　更深入的推导：不动点的跨步不变性（已 Lean 机械化） | DEV |
| <a id="math-L4667"></a><a id="sec-3.11.5"></a>[§3.11.5](dev.md#sec-3.11.5) | 　　最优 stride 的闭式与速率-分辨率权衡（已 Lean 机械化） | DEV |
| <a id="math-L4702"></a><a id="sec-3.12"></a>[§3.12](dev.md#sec-3.12) | Z 空间的隐式时间轴（序列输入注入，非时间分层方案） | DEV |
| <a id="math-L4706"></a><a id="sec-3.12.1"></a>[§3.12.1](dev.md#sec-3.12.1) | 　　负结果：自治收缩只给「深度」，不给「时间」 | DEV |
| <a id="math-L4712"></a><a id="sec-3.12.2"></a>[§3.12.2](dev.md#sec-3.12.2) | 　　机制：序列输入注入（把「固定输入」推广为「逐帧输入」） | DEV |
| <a id="math-L4728"></a><a id="sec-3.12.3"></a>[§3.12.3](dev.md#sec-3.12.3) | 　　机制性质（GPU 友善 + 反塌缩） | DEV |
| <a id="math-L4734"></a><a id="sec-3.12.4"></a>[§3.12.4](dev.md#sec-3.12.4) | 　　对本框架的意义与边界 | DEV |
| <a id="math-L4744"></a><a id="sec-3.13"></a>[§3.13](dev.md#sec-3.13) | 融合方案：单 Z 骨架上的「慢特征保护 + 快特征自反馈」（§3.11 × §3.12 取舍） | DEV |
| <a id="math-L4748"></a><a id="sec-3.13.1"></a>[§3.13.1](dev.md#sec-3.13.1) | 　语义约定：慢 = 时间不变，快 = 时间相关 | DEV |
| <a id="math-L4755"></a><a id="sec-3.13.2"></a>[§3.13.2](dev.md#sec-3.13.2) | 　机制一：慢特征保护（谱正则，抬升长程记忆下界） | DEV |
| <a id="math-L4765"></a><a id="sec-3.13.3"></a>[§3.13.3](dev.md#sec-3.13.3) | 　机制二：快特征门控自反馈（修正短期、放过长期） | DEV |
| <a id="math-L4774"></a><a id="sec-3.13.4"></a>[§3.13.4](dev.md#sec-3.13.4) | 　融合的正确性（对照框架契约） | DEV |
| <a id="math-L4781"></a><a id="sec-3.13.5"></a>[§3.13.5](dev.md#sec-3.13.5) | 　边界（诚实） | DEV |
| <a id="math-L4789"></a><a id="sec-3.14"></a>[§3.14](dev.md#sec-3.14) | ZHierarchy：全 Z 逐维软门控（机制二的推广） | DEV |
| <a id="math-L4793"></a><a id="sec-3.14.1"></a>[§3.14.1](dev.md#sec-3.14.1) | 　数学形式：对角门控 diag(p) | DEV |
| <a id="math-L4803"></a><a id="sec-3.14.2"></a>[§3.14.2](dev.md#sec-3.14.2) | 　GPU 友善（已 Lean 机械化） | DEV |
| <a id="math-L4809"></a><a id="sec-3.14.3"></a>[§3.14.3](dev.md#sec-3.14.3) | 　逐维性质（已 Lean 机械化） | DEV |
| <a id="math-L4814"></a><a id="sec-3.14.4"></a>[§3.14.4](dev.md#sec-3.14.4) | 　优缺点 | DEV |
| <a id="math-L4830"></a><a id="sec-3.14.5"></a>[§3.14.5](dev.md#sec-3.14.5) | 　边界（诚实） | DEV |
| <a id="math-L4835"></a><a id="sec-3.14.6"></a>[§3.14.6](dev.md#sec-3.14.6) | 　与现行架构其它数学原理的冲突检查（已 Lean 机械化） | DEV |
| <a id="math-L4857"></a><a id="sec-3.15"></a>[§3.15](dev.md#sec-3.15) | 离散算子：Z 空间的算子支持离散变换吗 | 混合 |
| <a id="math-L4861"></a><a id="sec-3.15.1"></a>[§3.15.1](dev.md#sec-3.15.1) | 　先消歧：「离散算子」是三种不同的东西 | DEV |
| <a id="math-L4871"></a><a id="sec-3.15.2"></a>[§3.15.2](archive.md#sec-3.15.2) | 　Kind 1 = 量化，被硬约束精确禁止 | 归档 |
| <a id="math-L4881"></a><a id="sec-3.15.3"></a>[§3.15.3](dev.md#sec-3.15.3) | 　Kind 2 = 模式开关：离散在控制，连续在值 | DEV |
| <a id="math-L4905"></a><a id="sec-3.15.4"></a>[§3.15.4](dev.md#sec-3.15.4) | 　Kind 3 = 软离散松弛：安全上匝道 | DEV |
| <a id="math-L4915"></a><a id="sec-3.15.5"></a>[§3.15.5](archive.md#sec-3.15.5) | 　边界（诚实）：硬开关破坏全局收缩 | 归档 |
| <a id="math-L4923"></a><a id="sec-3.15.6"></a>[§3.15.6](dev.md#sec-3.15.6) | 　契约核对（对照 AGENTS 规则与 math.md 既有前提） | DEV |
| <a id="math-L4933"></a><a id="sec-3.15.7"></a>[§3.15.7](dev.md#sec-3.15.7) | 　结论 | DEV |
| <a id="math-L4946"></a><a id="sec-3.16"></a>[§3.16](dev.md#sec-3.16) | 液态时间常数：把 LNN 连续时间动力学注入 Z 隐式时间轴的瞬态段 | 混合 |
| <a id="math-L4950"></a><a id="sec-3.16.1"></a>[§3.16.1](dev.md#sec-3.16.1) | 　动机与问题 | DEV |
| <a id="math-L4966"></a><a id="sec-3.16.2"></a>[§3.16.2](dev.md#sec-3.16.2) | 　连续 → 离散桥接：离散化自动落在 $(0,1)$ | DEV |
| <a id="math-L4974"></a><a id="sec-3.16.3"></a>[§3.16.3](dev.md#sec-3.16.3) | 　变系数递推闭式（推广 §3.12） | DEV |
| <a id="math-L4988"></a><a id="sec-3.16.4"></a>[§3.16.4](dev.md#sec-3.16.4) | 　逐点上界 ⇒ 前缀积 → 0（收敛方向 ✅） | DEV |
| <a id="math-L4998"></a><a id="sec-3.16.5"></a>[§3.16.5](dev.md#sec-3.16.5) | 　逐点下界 ⇒ 单步单射（反塌缩方向 ✅） | DEV |
| <a id="math-L5006"></a><a id="sec-3.16.6"></a>[§3.16.6](archive.md#sec-3.16.6) | 　诚实边界：状态依赖 $\lambda_t(Z)$ 破坏结合律扫描（死胡同标注） | 归档 |
| <a id="math-L5016"></a><a id="sec-3.16.7"></a>[§3.16.7](dev.md#sec-3.16.7) | 　非线性 Lipschitz 界（残差 MLP 情形） | DEV |
| <a id="math-L5033"></a><a id="sec-3.16.8"></a>[§3.16.8](dev.md#sec-3.16.8) | 　混合架构良定：液态瞬态段 ∘ 恒定 $M$ 渐近段仍收缩 | DEV |
| <a id="math-L5041"></a><a id="sec-3.16.9"></a>[§3.16.9](dev.md#sec-3.16.9) | 　契约核对（对照 AGENTS 规则与 math.md 既有前提） | DEV |
| <a id="math-L5049"></a><a id="sec-3.16.10"></a>[§3.16.10](dev.md#sec-3.16.10) | 　结论与可行边界 | DEV |
| <a id="math-L5049-excluded"></a><a id="sec-3.16.10-excluded"></a>[§3.16.10-X](archive.md#sec-3.16.10-excluded) | 　已排除方向：状态依赖扫描 / CfC 主干 / 连续时间提速 | 归档 |
| <a id="sec-3.17"></a>[§3.17](dev.md#sec-3.17) | 动作条件 Z-Core 与内外反馈：固定动作不动点/误差/敏感性、有限 horizon、动作复合、切换与扰动有界、外部校正、Lipschitz 解码和离散 margin；标量+向量仿射 Lean 已过，未实现动作接口或机器人闭环 | DEV / 数学与 Lean 已证，生产未接入 |
| <a id="sec-3.17.1"></a>[§3.17.1](dev.md#sec-3.17.1) | 　连续/离散动作接口、职责与固定条件前提 | DEV |
| <a id="sec-3.17.2"></a>[§3.17.2](dev.md#sec-3.17.2) | 　唯一不动点、几何误差、动作敏感性、dwell-time 与有限时域 witness | DEV |
| <a id="sec-3.17.3"></a>[§3.17.3](dev.md#sec-3.17.3) | 　动作序列复合、切换与有界外部扰动 | DEV |
| <a id="sec-3.17.4"></a>[§3.17.4](dev.md#sec-3.17.4) | 　内部重编码自反馈与真实观测/独立验证器硬反馈的分离 | DEV |
| <a id="sec-3.17.5"></a>[§3.17.5](dev.md#sec-3.17.5) | 　Lipschitz 解码误差与离散决策 margin | DEV |
| <a id="sec-3.17.6"></a>[§3.17.6](dev.md#sec-3.17.6) | 　小 batch、轨迹显存、恢复、三档与机器人验收边界 | DEV |
| <a id="sec-3.17.7"></a>[§3.17.7](dev.md#sec-3.17.7) | 　Lean 证据与未形式化的非线性/现实/安全边界 | DEV |
| <a id="math-L5061"></a><a id="sec-4"></a>[§4](dev.md#sec-4) | 阶段三 · 解码：表征空间 → 多模态输出 | 混合 |
| <a id="math-L5065"></a><a id="sec-4.1"></a>[§4.1](active.md#sec-4.1) | 　Flow Matching 潜空间生成 | 混合 |
| <a id="math-L5069"></a><a id="sec-4.1.1"></a>[§4.1.1](active.md#sec-4.1.1) | 　　概率路径与线性（OT）插值 | 现行 |
| <a id="math-L5077"></a><a id="sec-4.1.2"></a>[§4.1.2](active.md#sec-4.1.2) | 　　速度场与回归目标 | 现行 |
| <a id="math-L5089"></a><a id="sec-4.1.3"></a>[§4.1.3](active.md#sec-4.1.3) | 　　时间嵌入 | 现行 |
| <a id="math-L5097"></a><a id="sec-4.1.4"></a>[§4.1.4](active.md#sec-4.1.4) | 　　Euler 采样：从噪声积分到潜变量 | 现行 |
| <a id="math-L5109"></a><a id="sec-4.1.5"></a>[§4.1.5](dev.md#sec-4.1.5) | 　　曲率与直线性：CoT 潜流的最短路径 | DEV |
| <a id="math-L5156"></a><a id="sec-4.1.6"></a>[§4.1.6](dev.md#sec-4.1.6) | 　　黎曼流匹配（Riemannian Flow Matching）备选：数学意义与 GPU 友好性 | DEV |
| <a id="math-L5181"></a><a id="sec-4.1.7"></a>[§4.1.7](active.md#sec-4.1.7) | 　　黎曼流匹配的 GPU 友好近似（retraction-based） | 现行 |
| <a id="math-L5238"></a><a id="sec-4.1.8"></a>[§4.1.8](dev.md#sec-4.1.8) | 　　反向合成（自举）：用模型自身轨迹 + 硬反馈过滤生成训练数据 | DEV |
| C165（§4.1.9；[报告](../experiments/2026-12-10_c165-image-flow-validation/README.md)） | 　　图像 flow 256图 adapter-only 100步 B1/g4；固定 t 两窗评价、噪声/own-other/Euler 采样、Z 敏感度与 toy 机制 | 证据不足/当前配方停止：相对zero改善14–15%但相对mean仅0.6–0.7%，噪声主导、Z响应弱、62%越界；不扫参/延长/联合训练，不否定其他结构或训练方式 |
| <a id="sec-4.1.9"></a>[§4.1.9](active.md#sec-4.1.9) | 　　C161 图像输出空间 patch 条件 flow：直线路径、有效元素速度 MSE、共享 decoder 主干与独立 adapter、Euler 采样、B=1 边界 | DEV / 默认关闭；有限代数 Lean 已过，未证概率 DPI/CFM 收敛/生成质量；10项测试与0.3B短预检通过，无训练收益或跨模态接地结论 |
| <a id="math-L5265"></a><a id="sec-4.2"></a>[§4.2](active.md#sec-4.2) | 　与本模型实现的对齐 | 现行 |
| <a id="math-L5350"></a><a id="sec-4.3"></a>[§4.3](dev.md#sec-4.3) | 　GPU 并行实现：离散瓶颈与条件后验 | DEV |
| <a id="math-L5432"></a><a id="sec-4.4"></a>[§4.4](dev.md#sec-4.4) | 　噪声作为熵源：为什么后验采样必须从噪声出发 | DEV |
| <a id="math-L5472"></a><a id="sec-4.5"></a>[§4.5](dev.md#sec-4.5) | 　关系 vs 通路的计算复杂度分离 | DEV |
| <a id="math-L5484"></a><a id="sec-4.6"></a>[§4.6](dev.md#sec-4.6) | 　一致性约束：后验采样不漂出纤维（plan P1） | DEV |
| <a id="math-L5498"></a><a id="sec-5"></a>[§5](dev.md#sec-5) | 阶段四 · 自反馈修正：闭环校正 | DEV |
| <a id="math-L5526"></a><a id="sec-6"></a>[§6](dev.md#sec-6) | 落到本模型的可检验推论与实验 | DEV |
| <a id="math-L5539"></a><a id="sec-7"></a>[§7](active.md#sec-7) | 参考文献 | 现行 |
| <a id="math-L5559"></a><a id="sec-8"></a>[§8](archive.md#sec-8) | 附录 · 跨模态 ρ 融合：从「模态内私有丢/留」到「跨模态联合选材」（可行性分析，规划级） | 归档 |
| <a id="math-L5565"></a><a id="sec-8.1"></a>[§8.1](archive.md#sec-8.1) | 　问题重述与 §2.6 的既有结论 | 归档 |
| <a id="math-L5582"></a><a id="sec-8.2"></a>[§8.2](archive.md#sec-8.2) | 　信息论根基：共同原因 $W$ 与条件独立 | 归档 |
| <a id="math-L5594"></a><a id="sec-8.3"></a>[§8.3](archive.md#sec-8.3) | 　冗余 vs 互补：PID 分解与「机器人先验」 | 归档 |
| <a id="math-L5612"></a><a id="sec-8.4"></a>[§8.4](archive.md#sec-8.4) | 　跨模态 $\rho$ 的单调占优（可行性定理） | 归档 |
| <a id="math-L5637"></a><a id="sec-8.5"></a>[§8.5](archive.md#sec-8.5) | 　关键难点 1：决策可跨模态，存储/前端不可简单合并 | 归档 |
| <a id="math-L5652"></a><a id="sec-8.6"></a>[§8.6](archive.md#sec-8.6) | 　关键难点 2：跨模态 $\rho$ 的「模态饥饿」——新的塌缩模式 | 归档 |
| <a id="math-L5670"></a><a id="sec-8.7"></a>[§8.7](archive.md#sec-8.7) | 　规模缩减到底省在哪 | 归档 |
| <a id="math-L5682"></a><a id="sec-8.8"></a>[§8.8](archive.md#sec-8.8) | 　前提核对（对照 math.md 既有契约） | 归档 |
| <a id="math-L5691"></a><a id="sec-8.9"></a>[§8.9](archive.md#sec-8.9) | 　结论与落地判据 | 归档 |
