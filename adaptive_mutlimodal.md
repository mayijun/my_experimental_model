# Adaptive Multimodal：变长接入、路由与自适应槽位改进草案

> **状态：HOLD / 暂缓实施（2026-12-11）**
>
> 本文只保存当前设计和待验证问题，**不是现行架构承诺，也不授权修改模型、损失、默认配置或启动长训练**。
>
> 在找到并验证一种较一般的**图文对齐 + 反塌缩**方案之前，不再继续扩写或实现本文的路由、槽位和多模态融合细节。找到后，先更新数学推导、Lean 边界和实验证据，再修改本文；不能把“接口可运行”“训练 loss 下降”或“head 检索提升”当作对齐已经成立。

## 1. 为什么暂时冻结

当前系统已经具备逐 token 的连续 Z、图文独立前端、target-query → source-token reader，以及文本 pad mask；但近期实验反复出现以下分离：

- **同模态身份可读，跨模态配对身份弱**：pooled Z 对同模态教师/自身身份有较好的线性可读性，跨模态线性映射在训练集上也只有约 5% 的 \(R^2\)，held-out 更低。
- **学习目标可以被拟合，但不转化为共享 Z 的可检索身份**：TGA、CPD、TMRD、样本对比、线性/MLP 头、全局预测等都出现过训练指标改善而 held-out cross/top1 不改善。
- **教师 token 与最终 pooler 不是同一层几何**：冻结 SigLIP2 的 pre-MLP 跨模态检索接近随机，最终 pooler 才有较明显的跨模态信号；逐 token 复现教师的路线受 margin 扰动和表示误差限制。
- **池化可能先丢失身份**：token masked mean 的零样本检索接近随机，而 native attention pooler 明显更好；但把教师 pooler 权重直接作用到学生 Z 上也没有恢复身份，说明问题不只是 pool query 没学好。
- **反塌缩不能只看投影头或 pooled 方差**：强 pooled 对比压力可使序列内容趋于共享常数，head 上的 VICReg 仍可保持良好方差；弱 token 能量项又可能比对比项小约两个数量级，无法阻止塌缩。
- **几何健康不等于配对身份**：C195 显示低秩/白化/固定 JL 头可提高 PR，SSM 扫描分支缩放可显著保留 post-core 谱，但 direct 跨模态检索仍随机。
- **小数据预算不能轻易否定所有机制，也不能把短训阴性当最终结论**：冻结双塔实验中，400/1600/6400 次配对采样的 512 候选检索随预算提高；因此 100 步阴性只覆盖当前数据、初始化和配方。

完整实验事实以 [Architecture.md §9](Architecture.md#9-实验路线) 和各实验报告为准。本文不复制全部流水账，也不把单 seed 结果写成普遍定理。

## 2. 当前“变长”的准确边界

截至本文创建时：

| 能力 | 当前状态 |
|---|---|
| 文本有效长度 | `ids != pad_id` 生成 `[B,L]` valid；内容位置、self-attention key mask、SSM pad 隔离和损失分母已处理 |
| 图像 token 数 | 预处理通常统一 resize 到 `image_size`，不是每样本任意分辨率；JEPA mask token 仍为 valid |
| 图文长度解耦 | 文本长度与图像 patch 数可以不同，reader 的 query/source 长度也可以不同 |
| 每样本不同图像网格 | SigLIP2 `spatial_shapes` 目前由同一 `gh,gw` 扩展到 batch，尚未形成通用协议 |
| ragged / packing | 尚未完整支持；`position_ids` 不是 `segment_id`，缺少段间 attention 隔离、SSM 段首重置、逐段位置和逐段统计 |
| 样本级池化 | `SampleAttentionPool` 主要服务样本级读出/对比；完整 token Z 仍用于 JEPA、reader 和 decoder |
| 空 source | `CrossModalReader` 临时允许安全 key 以避免 softmax NaN，随后把整个 reader 输出置零；不是只清零消息并保留 query 残差 |

实现依据：

- [model/encoder.py](model/encoder.py)：`content_position_ids`、`_sdpa_key_mask`、SSM valid 处理、图像 resize 和文本编码。
- [model/representation.py](model/representation.py)：`CrossModalReader`、空 source 和 query/source 接口。
- [model/sample_pool.py](model/sample_pool.py)：单 query 样本 attention pooling。
- [training/update_scope.py](training/update_scope.py)：reader、decoder、共享 core 和新增模块的更新归属。

因此，“支持变长”目前应表述为 **定长张量 + 逐样本有效位 + 文本长度变化**，不能扩大成已支持任意分辨率、任意 packing 或全模态流式事件。

## 3. 恢复修改后的目标形态

目标仍是“厚模态接口 + 连续 Z + 共享关系/动力学核心 + 模态专用输出”，而不是让所有模态复用同一个原始编码器或文本词表。

```text
modality m input
    -> E_m / P_m
    -> token Z_m + valid + type/time/episode/version/segment controls
    -> authorized readers / optional adaptive slots
    -> shared Z core and action-conditioned dynamics
    -> modality-specific decoder / action output
```

架构只保证：

1. 任意模态可以通过自己的编码器和 Z 投影接入；
2. query 长度与 source 长度独立；
3. 缺失、无效、未来和错版记忆可以被显式隔离；
4. 新模态不必引入 \(O(K^2)\) 个两两 reader；
5. 对齐、反塌缩和局部对应可以由配对、同步、结果或任务数据训练。

架构**不自动保证**：

- Z 保留任务所需信息；
- 无配对数据中的跨模态实例对应可辨识；
- attention 会选择正确对象；
- 共享坐标具有一致语义；
- 新增源不会干扰旧模态；
- 槽位、重构或高 PR 等价于语义对齐；
- 任意模态之间都会发生正迁移。

数学审查见 [DEV §2.15.7](math/dev.md#sec-2.15.7)。

## 4. 暂缓的路由设计

详细推导与 Lean 名称见 [DEV §2.15.8](math/dev.md#sec-2.15.8)。

### R0：旧 query 默认不订阅新源

为每个 query \(q\) 配置 source 白名单 \(\mathcal A_q\)：

\[
\widetilde v_{q,j}
=v_j\,\mathbf 1[m_j\in\mathcal A_q]\,
\operatorname{admit}(p_q,k_j).
\]

新增模态时不自动加入旧 query；旧 token 的顺序、位置、时间和版本保持不变。若要求旧函数严格不变，还必须冻结旧 reader、共享 core、Norm、预测器和 EMA/优化器更新，不能只冻结 encoder。

这是未来实现时的第一项，但当前也不单独推进，因为它只解决接入隔离，不解决一般对齐与反塌缩。

### R1：多源 query 使用模态内归一化和模态级门控

每个模态先独立聚合：

\[
r_{q,m}=\sum_{j\in\mathcal S_{q,m}}\alpha_{q,m,j}W_{V,m}z_j^m,
\qquad \sum_j\alpha_{q,m,j}=1.
\]

再进行模态级组合：

\[
r_q=\sum_m\gamma_{q,m}W_{O,m}r_{q,m},
\qquad \gamma_{q,m}\ge0,\quad \sum_m\gamma_{q,m}=1.
\]

这避免新增模态的 token 指数质量直接稀释旧模态内部的 softmax 权重。模态级门控仍会改变融合结果，但它是显式选择，而不是隐式的 token 数效应。

### R2：旧 query 可选独立零门控 Adapter

仅在旧 query 确实需要读取新源时考虑：

\[
F_q=F_q^{(0)}+g_\beta A_\phi,\qquad
g_\beta=\gamma_{\max}\tanh\beta,\qquad \beta=0\text{ 初始化}.
\]

初始新残差为零，且 \(dg_\beta/d\beta|_0=\gamma_{\max}\ne0\)。但只有 \(A_\phi\ne0\) 且上游损失梯度非零时，门控才有实际学习信号；不能把“零初始化门控可导”写成整个 Adapter 必然可学习。

### R3：缺失模态协议

分别记录不存在、全 padding、时间未到、版本拒绝和检索为空。新 query 可采用 query-only 或旧模态回退，并保留 query 残差；旧 query 保持原有空源语义。DDP 冻结必须发生在梯度归约前，不能只在 backward 后逐 rank 清梯度。

## 5. 暂缓的自适应变长槽位设计

详细推导见 [DEV §2.15.9](math/dev.md#sec-2.15.9)。

### 5.1 完整 token 与槽位双轨保留

第一版若恢复，使用稠密表示：

```text
Z tokens : [B, Lmax, d] + token_valid
candidates: [B, Mmax, d]
slots     : [B, Mmax, d] + slot_valid
```

每个样本的有效槽位数 \(K_b\) 可以不同，但不立即引入动态 shape。完整 token Z 继续服务 JEPA、局部解码和覆盖回退；槽位只作为事件读出、检索和记忆接口，不成为唯一信息瓶颈。

### 5.2 可学习 query 生成候选槽位

\[
\alpha_{r,j}
=\frac{v_j\exp s_{r,j}}{\sum_\ell v_\ell\exp s_{r,\ell}},
\qquad
c_r=W_O\sum_j\alpha_{r,j}W_Vz_j.
\]

\(M_{\max}\) 个 query 可以学习汇总不同对象、区域、时间片段或事件。只有样本级配对时，不预设每个槽位必须对应某个词或区域。

### 5.3 离散保留与训练—推理一致

候选计算和 top-k/阈值选择分离：

- 用注意力质量、使用度、重复度或覆盖残差决定保留项；
- `slot_valid` 排除未保留槽位；
- 训练后期模拟推理时的 \(K_b\) 或 slot dropout；
- top-k/排序索引不可微，不能声称离散选择本身通过梯度学习。

B=1 时不依赖 batch 内槽位方差；可使用逐样本覆盖、注意力熵、重构误差或跨 step EMA，并在 resume 时恢复。

### 5.4 覆盖回退与任务充分性

若槽位承担通用 Z 记忆，可从保留槽位重建 token，并计算相对逐样本 masked-mean 基线的误差。达到 \(K_{\max}\) 仍不达标时标记 `capacity_cap`，回退到完整 token reader 或增大容量，不能静默丢弃。

同时区分：

- **重构覆盖**：原 Z 细节是否保留；
- **任务充分性**：从槽位预测目标 \(Y\) 的 held-out 风险是否接近完整 Z；
- **语义对齐**：同一事件/任务的跨模态信息是否形成可迁移、可检索或可预测的关系。

三者不能互相替代。

## 6. 一般性图文方案必须先回答的问题

在修改本文前，优先寻找并验证一种不依赖当前实验特例的机制。它至少要回答：

1. **信息位于哪里**：配对身份是否已经进入 token Z、pooled Z、core 的某一层，还是被前端/池化/SSM 压缩？
2. **以什么统计单位对齐**：样本、事件、token、区域、时间窗口、动作结果还是轨迹；有效样本数和假负例如何定义？
3. **如何在 B=1 下有定义**：不能把 n=1 的方差、协方差、谱或跨样本负例当成有效信号；跨 step 队列/记忆必须处理 detach、陈旧性、假负例和 resume。
4. **如何同时防止序列内塌缩**：只保护投影头、pooled 行或队列协方差不够，必须直接验收 token/序列内几何和预测目标。
5. **如何避免共模捷径**：训练/评估前明确是否去除训练集均值、使用 same/different-source 对照，并报告去共模后的逐样本指标。
6. **如何区分记忆与泛化**：固定小集合的 own CE 下降不等于身份学习；必须同时看 off-diagonal/all-cell、source-specific margin/rank/top1 和完全未见流。
7. **如何区分几何修复与对齐修复**：PR、rank、能量、白化、低秩头和 SSM 缩放可以改善健康度，但不能单独作为跨模态配对证据。
8. **需要多少配对预算**：所有短程阴性都要记录采样数、候选集大小和教师/数据上限；不得用 100 步结果无限外推。

## 7. 可迁移到全模态的候选筛选标准

一种机制值得称为“可迁移”，应尽量满足：

- **不依赖图文专属教师**：图像/文本教师 pooler、词表、区域框或 caption 只能作为可选监督，不能成为触觉、动作、本体、声音等模态的必要条件。
- **只要求统一接口**：连续 Z、valid、时间戳、 episode、坐标系、动作/结果类型和版本；允许各模态保留自己的 encoder/decoder。
- **P/U 轨边界清楚**：有配对、同步、动作—结果或共同任务时使用联合约束；无配对数据流只做模态内学习，不宣称实例对齐。
- **小 batch 友善**：B=1/g=1 可前向/反向；默认按 B=1/g=4 验证，不把扩大 B 或大 batch 负样本作为正确性前提。
- **反塌缩作用在共享内容表示，而非只作用于辅助头**：统计单位、跨 step 记忆、窗口重置和 resume 语义明确。
- **GPU 友善**：优先 SDPA、线性 attention/SSM、矩阵运算、bf16/AMP 和梯度检查点；避免逐样本 Python 循环、频繁 `eigvalsh`/同步和不可向量化检索。
- **失败可诊断**：能分别测量信息可读性、路由可达性、固定集拟合、held-out 泛化、token 几何和下游决策。
- **成本按实际 token 数报告**：O(K) 只表示不复制两两 reader，不表示注意力、记忆和检索成本与 K 无关。

### 不应直接重复的方向

除非出现新的数学前提、不同统计单位或新的证据，不再把以下方案换名重试：

- 扫描 Gram/CPD/TMRD/对比/锚点/谱/能量项权重；
- 继续延长已否定的 100 步同族配方或扩大 B；
- 把 pooled 对比头的 VICReg/方差改善当作 Z 反塌缩；
- 用随机/固定 JL、白化、低秩头或纯 PR 提升替代身份对齐；
- 重复无配对 k-means 关系签名、CCA/Procrustes 等已否定投影；
- 只清 Adam 动量、调 lr、换优化器或改损失符号来解释/修复对齐；
- 在没有 segment mask 和段首状态重置时直接启用 packing；
- 把教师 pooler 的确定性接入说成 encoder 已学会跨模态对齐。

## 8. 恢复修改的门禁

只有同时满足以下条件，才恢复本文的实现性修改：

### G1：数学与 Lean

- 明确输入、目标、统计单位、有效样本数和信息前提；
- 证明非空/空集、mask、梯度零点、反塌缩零集、跨 step 估计和冻结范围中的核心命题；
- 否定或前提不成立时停止，不以实验调参绕过。

### G2：固定表示上的信息门

- 冻结 checkpoint，从 token/pooled/中间层 Z 读取目标属性或配对身份；
- 比较完整 Z、槽位、均值和已有投影；
- 若任务信息在 Z 中不可读，先修信息保留，不叠加 reader 或对比头。

### G3：固定集优化与未见流泛化

- 在固定小集合上同时报告 own/all-cell CE、margin、rank、top1 和多正例规则；
- 在未参与拟合/选参的数据流上复测相同指标；
- 至少两个评估窗口，并报告 bootstrap/置信区间或明确的样本量限制；
- 达到预先登记的配对采样预算后再判断机制是否有效。

### G4：反塌缩与稳定性

- 直接检查 token/序列内能量、std、PR/rank、dead 位置、target/pred RMS 和梯度；
- 证明或实测常数、低秩、单模态主导和序列内共享常数等平凡解不能同时满足目标；
- B=1/g=1 与 B=1/g=4 均可前向、反向、裁剪、保存和恢复；
- 不允许反塌缩项被对比项压制数个数量级而仍宣称有效。

### G5：全模态迁移

至少选择一个非图文模态做接口级验证，优先考虑**动作—结果**或**时间同步的传感器事件**：

- 不使用图文教师 pooler；
- 新模态只增加自己的 encoder/adapter/decoder 和必要控制；
- 旧 query 默认路由隔离，旧参数/EMA/优化器状态按设计冻结；
- 报告 B=1/g=4 的显存、步时、缺失模态、保存恢复和下游预测；
- U 轨不使用跨模态 top1 作为“对齐”证据，P 轨使用真实同步/结果/任务指标。

## 9. 当前结论

自适应路由和变长槽位可以解决**接入、隔离、容量和按需读取**问题，但不能替代一般性的对齐与反塌缩机制。

在一般性图文方案尚未成立前：

- 不把本文方案接入默认训练；
- 不为了支持任意模态而提前扩大共享 softmax、pooled 瓶颈或两两 reader；
- 不把教师 \(g\) 的确定性检索、head 空间可分或 PR 改善写成 encoder 已对齐；
- 新的全模态候选必须先通过同一套信息、泛化、反塌缩和小 batch 门禁。

## 10. 后续研究记录

### 10.1 当前裁决

**截至 2026-12-11，尚未找到已经在本仓库通过固定集、held-out、token 反塌缩和 B=1/g=4 验证的一般性方案。** 因此本文保持 HOLD，不把下列候选写成现行能力或默认损失。

近期证据使以下假设值得优先检验：确定性跨模态 MSE/余弦在配对信息弱或一对多时倾向条件均值，而条件均值会丢失实例特异差异。这与 predictor 输出低 std、ridge 不如训练折均值、训练集跨模态 \(R^2\) 也很低等现象一致；但它仍不是已经证明的唯一根因。

### 10.2 候选 A：联合事件的部分视图预测 + 内容级非塌缩（优先研究，未验证）

**目标。** 不建立 \(K(K-1)\) 个两两目标，而以同一同步事件 \(e\) 的可用模态集合构造联合事件表示，再让每个非空部分视图预测该共同目标：

\[
H_e=\operatorname{sg}\!\left(E_{\rm target}(\{Z_m:e\in m\})\right),
\qquad
\mathcal L_{\rm event}
=\sum_{\emptyset\ne S\subseteq\mathcal M_e}w_S\,
D\!\left(P_S(\{Z_m:m\in S\}),H_e\right).
\]

- \(P_S\) 是共享关系核心/predictor；模态类型、时间、episode、valid 和版本作为控制。
- target 走 stop-gradient/EMA；在线部分视图接收梯度。
- 通过随机 modality dropout 覆盖单模态和多模态子集，缺失模态不是 pad 内容。
- 每个模态保留自己的私有重建/输出路径，避免把文本独有措辞、图像背景、触觉细节和动作细节全部压进共享事件向量。
- U 轨没有同步事件时，不构造跨模态 \(H_e\)，只保留模态内 JEPA/时序/私有目标。

**与现有 cross-pred 的区别。** 现有 cross-pred 通常是“源模态 → 另一目标模态的 token”，而候选 A 的目标是**联合事件/共同结果**，不是强迫图像复制文本的全部私有 token。它更适合任意 K 和缺失模态，但也引入“联合 target 是否被某一模态主导、是否包含不应共享的信息、是否泄漏答案”的新问题，必须单独审计。

**反塌缩。** 正则必须直接作用于在线共享内容 token/事件表示，而不是只作用于 pooled 对比头。可研究：

- 不依赖跨样本负例的 score/分布正则；
- 逐序列可定义的能量/覆盖目标与跨 step 固定健康锚；
- 对“同一状态、不同动作/结果/已知语义变化”的 innovation 保持项，防止只保留静态背景。

分布高斯/满秩只能排除部分常数和低秩塌缩，**不能保证保留控制相关或任务相关变化**。后者需要动作—结果、时序差异、配对替代或任务反馈；不存在完全不需要数据的“语义保真”正则。

**最小证伪实验（先小预算、冻结/半冻结）。**

1. 在固定 checkpoint 的 Z 上比较“正确联合/另一视图 target”“置换 target”“训练集 target 均值”三种条件；使用相同候选和统一指标。
2. 先只训练 predictor/reader，检查固定小集合能否学到 source-specific 预测，同时报告 all-cell/off-diagonal 和 held-out，而不是只看 own loss。
3. 若固定集只能拟合均值，或 held-out 不优于置换/均值基线，停止该方向，不通过扩大队列或扫权重掩盖。
4. 若预测有效，再把梯度接回在线 encoder，并直接验收 token 能量、PR/rank、序列内常数解、B=1/g=1 与 g=4、保存恢复。
5. 最后在非图文的同步传感器或动作—结果事件上复测；不得使用图文教师 pooler 作为必要组件。

### 10.3 候选 B：条件分布/Flow 预测，而非单点配对回归（与 A 互补，未验证）

对一对多 caption、多个合理动作结果和观测不确定性，研究

\[
p_\psi(Z_1\mid Z_0=t,Z_{\rm src}),
\]

用条件 Flow、扩散或其他连续分布目标替代“所有正确对必须回归同一向量”。噪声/潜变量用于表达多种可能目标，检索可比较条件似然、采样覆盖或正确/错误源条件下的预测残差，而不只是 cosine top1。

**当前实现边界。** 仓库已有 `conditional_flow_loss` 和 `VelocityField.cond_reader`，但源 c 与目标 z1 文档约定为冻结目标潜变量，且 `flow_in_pretrain=False`；它主要训练速度场，不是现成的在线 Z 对齐机制。若要让源 encoder/reader 接收对齐梯度，必须重新定义 detach、EMA、目标构造、损失权重和 resume，并完成数学/Lean 门禁。

**只读前置门。** 在相同 \(z_t,t,\epsilon\) 下比较正确源、置换源、均值/无源条件的 held-out flow 残差，按事件配对 bootstrap。若正确源没有稳定优势，就不把条件 Flow 接回 encoder。即使有优势，也只证明源条件对目标分布预测有用，不证明共享 Z 的欧氏检索或语义坐标已经对齐。

### 10.4 候选 C：事件级 + 局部 token 软对应（备选，不优先）

可借鉴 VICRegL 的 global/local 两层目标：事件级表示负责共同语义，局部 token 通过时间、区域、框、同步窗口或学习到的软最近邻匹配。匹配必须带 valid/类型/时间控制和多正例规则，不能假设第 i 个 token 对应第 i 个 token，也不能把最近邻索引当成人工真值。

当前 phrase-box/oracle 和区域 ridge 证据不稳，因此局部对应不作为第一优先级。只有在事件级目标显示可迁移信号，或获得可靠时间/区域/动作结果监督后再研究。

相关公开方法仅作为设计参考，不是本仓库有效性的证据：

- [LeAVJEPA：joint/partial views、modality dropout、SIGReg](https://arxiv.org/html/2610.06226v1)；其音视频设置、batch 和骨干与本仓库不同，不能直接外推到 B=1 或图文 Z。
- [VICRegL：global + local feature matching](https://arxiv.org/abs/2210.01571)；其最近邻局部匹配需要防止背景匹配和假负例。

### 10.5 停止与升级规则

- 任一候选若只降低 own CE/cos、只提高 head 方差或只拟合训练窗口，不升级为通用方案。
- 任一候选若依赖大 batch 负样本、图文专属教师、固定 token 下标或全量数据重排，不能称为全模态通用能力。
- 达到预先登记的配对采样预算后仍不优于均值/置换基线，停止该假设；不扫描权重、温度、队列长度或槽位阈值。
- 找到通过 G1–G5 的方案后，才修改本文的路由/槽位实现细节，并更新 [Architecture.md](Architecture.md)、[math/dev.md](math/dev.md)、章节索引和 Lean 证明地图。

## 11. 变更记录

| 日期 | 变更 |
|---|---|
| 2026-12-11 | 创建草案；依据近期图文实验将自适应路由与槽位方案置为 HOLD，等待一般性对齐和反塌缩方案；记录联合事件部分视图、条件分布 Flow 和局部软对应三个未验证研究方向；未修改生产代码或训练配置 |
