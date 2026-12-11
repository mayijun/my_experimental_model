# 共享 Z 多模态架构：现状、目标与演进

- 日期：2026-12-04；最近整理：2026-12-10
- 当前阶段：第一阶段——图像 + 文本的非对称共享 Z 改造
- 文档定位：集中维护架构目标、设计断言、模块职责、关键信息流、当前能力、主要取舍和演进路线；不替代源码、数学契约或 Lean 证明
- 事实优先级：实际默认值以 `model/config.py`、preset、训练入口和运行配置为准；公式与损失口径以 [现行数学契约](math/current-contract.md) 为准

## 1. 当前架构快照

系统已经具备以下主干能力，但若干第一阶段改造尚未完成：

| 能力 | 当前状态 | 关键边界 |
|---|---|---|
| 连续共享 Z、图文在线 / EMA 编码、JEPA、模态解码器 | 已有；文本长度已独立，图文共用 Z-JEPA 预测器；phrase→chain 区域均值的可选 JEPA 辅助项已通过 Lean、CPU/B=1 更新与真实数据百步验证，默认关闭 | 是否正迁移由实验回答，不是代数定理；C92 五窗口同 query 配对未显示超过 C66-LIF 初始化的稳定增量，全 phrase identity 点估计小幅为负，且锚损失/数据流/重置存在混淆，不构成已验证的默认对齐能力 |
| 共享关系主干与模态接口 | 已迁移为 `hidden_dim` 模态前端 → d 维共同 Z → d 维共享/独立关系核心，并有 CPU 回归 | GPU 规模化、冻结新模态接入和共享正迁移尚未验证；独立核心仅作对照 |
| 全局池化读出 | 训练主路径已移除编码器/对齐/CLS/pooled PSCO 与 pooled Flow 条件 | 检索仍可用独立 masked-mean 评测；是否恢复显式全局 readout 由后续证据决定 |
| 自重建、跨模态重建、交叉掩码预测 | 已改为共同 Z 内 target-query 读取，支持图文不等长；全 mask 目标 query 为默认关闭的实验分支 | 文本条件 CE 默认只监督实际替换位置，dense 全有效位置目标为默认关闭实验项；标签扰动、query/source 分离、非零 pad 保留、reader pad/空集合有 CPU 回归。短训显示 source attention 可承担共同条件，但换图 CE 差异仍近零；非零 pad 的全 mask 实现已修复；dense CE 与 other-source 反事实排序短程对照均未显示可迁移配对收益；Flickr-only 消融排除了 ImageNet 模板混合作为主要解释，固定 8 对可被 reader/decoder 记忆但 held-out 无改善；窗口 paired-contrast 只提高共同余弦，固定候选 top-1 仍随机；恢复可见非目标 query 上下文也未改善候选 CE 排序。迹归一化谱实验改变了训练窗相对谱集中并放大梯度，但伴随能量下降、无 held-out 配对收益，默认关闭；活跃维相关谱降低 checkpoint 相关矩阵集中度，但绝对谱与配对探针未改善，默认关闭；reader 专项更新与 shared core 同量级，未支持单独提高其 lr；冻结 SigLIP-2 视觉前端的候选排名弱改善未在第二 seed 复现，默认仍为随机 patch 前端，且文本主干默认随机初始化、仅复用 LLaDA 词表；冻结 SigLIP 文本塔 + 可训练投影已作为默认关闭的实验前端接入，支持独立词表消融、共享常量塔和 checkpoint 重建；100 步三臂对照未改善候选/检索/source 配对，文本谱更集中且存在间歇梯度尖峰，故不替换默认；同形状 top-128 wte PCA 初始化改善文本重建但未改善配对/图像能量，默认 random；序列内中心化 cross-pred 的单 seed 排名改善未在第二 seed 复现，默认关闭；预训练 SigLIP 的 32/32 参照经复核依赖未 mask 的固定 64 位 pad 上下文与末尾 pooler，不是 valid-only JEPA 的公平基线；数据逐样本一致，masked 内容均值检索仅 6/32、2/32，未 mask 内容均值为 27/32、24/32，不填充 EOS 近随机，故不得把该分数直接当作语义对齐目标或移除 pad mask 的依据；只读跨模态探针已关闭随机翻转以固定输入；recon 降权能提高图像能量并短暂改善候选 CE 排名，但 200 步优势消退，默认重建权重不变；实际 Adam 更新与当前负梯度仅弱对齐，shared lr 消融未改善 held-out 谱/配对，PAC 默认保持；C106/C108 显示 AdamW8bit 与同矩 fp32 AdamW 的一步位移几乎一致；C107 的 train/16微批复核仍见文本 reader 历史动量与当前梯度多反向，但 step100→200 的一次性清零双臂未改善配对、谱或 region，且后段 loss 略高，故不支持清动量、换优化器、周期重置或调 lr；C109 也未发现 cross 与 cross-pred 强烈直接抵消。源 Z/V 与 logits 有换图响应，但正确目标方向不一致，样本级对应仍未验证；单边低谱、单独关闭 gauss/higher 与当前 microbatch 序列内 rank-adaptive 谱的 30 步对照均未恢复有效秩或配对，within 仅提供更平滑的短程曲线；最小 PR 铰链提高相对 PR 但图像 dead≈99%，A1 因能量塌缩否决且不进入教师联合，默认配置不变 |
| 累积矩记忆 \(\bar M\)、序列/位置分解诊断与多层反塌缩损失 | 已有；序列 W/G 可进入 window/EMA，内容位置 q 诊断仅当前 step、rank-local；pooled 位置谱为默认关闭实验项；序列均值 PR 另可选接跨 optimizer step 的精确行 FIFO，已验证保存恢复与 B=1 短预检；C130 百步同配方 A/B 未显示 held-out 收益，保持默认关闭 | 提供有限样本统计与梯度信号；位置统计不持久化、不做 DDP 全局合并；100 步位置谱实验未改善秩或换图 CE；FIFO 只保存/重算有限等权均值，不是完整 Chan 矩或独立样本保证，DDP 未定义；均不等于语义对齐或收敛保证，当前跨 step 记忆配方无收益证据 |
| PSCO 算子、Flow、条件 Flow、score 头 | 已有 | 算子完整系统、Flow 条件一致性和端点可解码性仍有边界 |
| PAC、动态课程、小 batch 梯度累积、DDP、checkpoint 恢复 | 已有 | 课程不是收敛证明；恢复有严格的记忆格式要求 |
| 文本内容位置、pad mask、SSM 状态保持、有效位统计 | 编码、reader、解码、PSCO 与 token/h/psi 统计已接入并有 CPU 回归；C148 覆盖 B=1 图文异长完整前反向，并修复 SigLIP 显式 position_ids 被忽略 | 仅支持每行一条序列，不支持 packing；段 id、段间 attention、SSM 段首重置和逐段统计仍待实现，CUDA/mamba kernel、完整 DDP 长序列和全 pad 边界仍需实测 |
| 图文长度真正解耦、共同 Z 内 target-query / source-token cross-attention | 已实现 CPU 路径；`text_max_len` 独立于图像 patch 数；`txt_from_img` 的可选 LIF/GELU Q 残差支路已通过 Lean 与 CPU/B=1 回归，默认关闭 | 变长真实数据、长序列成本、生成质量和 GPU kernel 尚未验证；Q 支路 100 步对照未通过跨窗口配对验收，LIF 稀疏且弱于等参 GELU，保持默认关闭，不构成默认架构能力 |
| 共享 Z-JEPA 预测器 | 已合并为单一逐位置模块并完成 CPU 前反向/恢复回归 | 是否正迁移由实验回答，不是代数定理 |
| 新架构的完整旧 checkpoint 兼容 | 不作承诺 | 仅保留代码显式支持的旧键 / 旧配置迁移，不等于旧优化器、RNG、课程和输出全部可复现 |

第一阶段允许修改配置、位置表、预测器和参数命名；架构变化后可从明确可用的初始化重新开始。新格式自身的保存、加载和恢复仍须验证。

## 2. 核心设计判断

### 2.1 共享连续坐标系，而不是共享数组形状

各模态把信号写入同一个连续坐标系 \(\mathcal Z=\mathbb R^d\)：

\[
Z_m=E_m(x_m)=(z_{m,\ell})_{\ell=1}^{L_m},\qquad z_{m,\ell}\in\mathcal Z=\mathbb R^d,
\]
工程上仍表示为 \(Z_m\in\mathbb R^{L_m\times d}\)。

- \(Z_I,Z_T\) 的下标只表示写入来源；源表示、目标查询、上下文、预测、算子轨迹和 Flow 状态也都是同一 \(\mathcal Z\) 中的 token 或状态，不按模态、源 / 目标角色或计算位置另设 Z 空间；
- 共同的是维度、连续性质、有效位置协议和可学习几何，不是序列长度、物理位置编号或逐点语义对应；
- 不预先规定某些维度或 token 固定表示实体、属性、空间、时间、快信息或慢信息；
- 不预设固定模态表、机器人本体表或固定数量的语义槽；
- 不在 Z 内引入 VQ/FSQ、离散码本或其他语义量化瓶颈；离散 argmax / mask / unmask 只发生在 token 读出或输入侧。

### 2.2 所有跨模态信息经过 Z

编码器只把内容信息写入共同 Z。解码器及其 cross-attention 读取器只能从共同 Z、以及由共同 Z 经关系计算、预测、PSCO 或 Flow 产生的同维状态获取内容表示；源 K/V、目标 query 和生成中间状态都不例外。目标位置编号、target valid / mask、长度、时间、噪声尺度、采样随机性和方向控制可以作为非内容条件输入。

**解码器不得与编码器的任何非 Z 输出直接交互。** 编码器对解码路径只应暴露共同 Z token / 状态及有效位、位置等协议信息；Z 前 hidden 和其他中间激活、patch / 词嵌入、冻结视觉塔特征、编码器 attention K/V cache、模态私有 memory 均属于禁止直接进入解码器的非 Z 输出。不得以 skip、adapter、cross-attention 或条件拼接绕过该边界。关系核心在共同 Z 上的输出本身就是 Z，不属于被禁止的“非 Z 输出”。跨模态信息必须先由源编码器写入共同 Z，再由目标侧从共同 Z 读取。

目标侧 query 必须是共同 \(\mathcal Z\) 中的状态：可以来自已有目标侧 Z token、由 mask / 噪声状态经目标侧关系计算得到，或显式定义为该空间中的可学习 query。它可以携带目标位置和生成状态，但不能成为源编码器私有特征或干净答案的旁路；未经 Z 编码的目标 token ids、词嵌入和干净目标编码器 hidden 也不得直接交给解码器。

### 2.3 对齐只作用于跨通道可预测信息

配对样本不要求完整 Z 逐点相等。跨模态目标应优先约束能够从另一通道预测的信息；无法预测的细节可以由本模态目标保留，或由解码器结合先验与随机性补全。

文本与图像的信息并不对称：文本不必确定图像的全部视觉细节，图像也不必包含文本中的所有陈述。该判断是跨模态目标与生成评价的设计前提，不表示现有精确重建损失已经解决该矛盾。

没有配对、共现、时间关系或共同任务时，“应对齐到 Z 的何处”不可辨识；接口灵活本身不能提供对齐信号。

### 2.4 新模态通过接入与训练扩展

新模态需要自己的编码器、必要的共同维度投影、变长 Z 与有效位置协议，以及与已有 Z 或任务相连的训练目标。推荐先冻结已有共享核心训练新接口，再根据数据、遗忘和负迁移情况进行受限联合微调，并混合旧通道数据。

## 3. 模块职责与关键信息流

统一的架构目标是：**厚模态编码器产生逐 token 的连续 Z，进入包含目标查询读取的共享关系计算；多模态软对齐与任务损失共同塑造同一个学习到的 Z 空间，任务与 Z 轨迹直接在可变长 token 上展开，默认不经过样本级池化；\(\bar M\) 是可在不同计算位置接入的统计与反塌缩基础设施。** 下图是目标形态，不是当前实现。

```mermaid
flowchart TB
    subgraph ENC["模态编码与长度脱锚接口"]
        IMG["图像输入"] --> IENC["图像厚编码器<br/>patch / 局部结构 / 二维位置"]
        TXT["文本 token ids"] --> TENC["文本厚编码器<br/>token / 局部结构 / 内容位置 q"]
        IENC --> ZI["共同 Z · 图像写入 token [B,L_I,d] + valid_I"]
        TENC --> ZT["共同 Z · 文本写入 token [B,L_T,d] + valid_T"]
    end

    ZI --> CORE
    ZT --> CORE

    subgraph REL["共享关系计算（整体承担变长与跨模态读取）"]
        CORE["self / cross attention · SSM / hybrid<br/>在同一 d 维 Z 上执行关系计算<br/>目标 query 读取共同 Z token 的 K/V（CPU 路径已实现；集合目标待迁移）"]
    end

    ALIGN["多模态 token / 集合级软对齐目标<br/>对应关系 · dense Gram · 其他待验证目标<br/>从共同 Z 的编码 / 关系计算 / 任务观察点取数"]
    CORE -.->|"所选位置的 token 与有效位观察"| ALIGN
    ALIGN -.->|"训练损失与梯度塑造 Z 空间（非独立 Z 变换）"| CORE
    CORE -->|"Z + valid"| TRAJ["任务与 Z 轨迹（保持 L×d）<br/>JEPA 预测 · PSCO 变换 · Flow 积分 · 恒等读出"]
    TRAJ -->|"共同 Z 状态 + valid；无 encoder skip"| DEC["目标查询 / 模态解码器<br/>图像 patch / 文本 token"]
    DEC --> OUT["图像、文本或生成结果"]

    ZI -.->|"计算位置观察"| MB
    ZT -.->|"计算位置观察"| MB
    CORE -.->|"token / 算子状态观察"| MB
    TRAJ -.->|"预测 / 轨迹观察"| MB
    MB["M̄ 累积矩记忆（统计面，不是新的 Z 阶段）<br/>window · EMA fast/slow · 可选 calib"]
    MB --> REG["反塌缩损失 · 健康证据 · 可选课程 / 门控"]
```

**目标查询读取共同 Z 中的源角色 token，是整个共享关系计算的任务。** 长度脱锚接口负责提供可变 \(L_m\)、位置和 valid mask；self / cross attention、SSM 或混合块负责让目标 query 读取同一 \(\mathcal Z\) 中被指定为源上下文的 token。它不是某个独立“长度脱锚子层”的专属功能，也不是绕过共享关系计算直接接解码器的旁路。查询结果仍是同一 \(\mathcal Z\) 中的连续状态，只是位于关系计算模块的输出端，随后进入对齐损失、任务或解码路径。

**Z 的统一性是同一连续空间与共同几何的统一，不是预先划定的阶段、角色或层界。** 各模态把 \(Z_m\in\mathcal Z^{L_m}\) 写入同一 \(d\) 维空间；源 / 目标、在线 / EMA、干净 / 上下文、预测 / 轨迹只是数据来源和计算角色。编码器、关系块、投影头、预测器、PSCO、Flow 和解码器在计算图中处于不同位置，不因此构成不同种类的 Z。不把计算位置命名为不同的 Z 阶段，也不预先规定“私有 / 共同”“未对齐 / 已对齐”的明确分界：哪些信息、模态成分和对应关系被保留或共享，是学习到的潜在结构；对齐程度随数据量、配对质量、训练进度、目标函数和模态而变化，可以是渐进、局部和不均衡的，不能由层号或模块顺序保证。架构能够规定的是共同维度、连续性质、有效位置协议、跨模态读取和训练信号，而不是宣称到达某一层后 Z 就完全对齐。软对齐通过损失和梯度作用于所选计算位置及相关参数，不是额外的 Z 变换；工程上记录任务从哪里读取张量，不等于对 Z 作阶段分类。

**默认删除 Z 轨迹后的样本级池化。** 目标架构不再把 mean / attention pool 作为对齐、JEPA、PSCO、Flow 或解码的前置压缩步骤；Z 在任务与轨迹中始终保持 \([B,L,d]\) 和有效位信息。全局检索或样本级评价若仍需要单向量，应作为独立评测接口或后续实验分支，不反向规定训练主干必须先池化。删除的是结构依赖，不是把不同长度的 token 强行拼成等长数组；token / 集合级对齐的对应关系、负样本和归一化仍需单独定义。

**是否恢复池化由训练证据决定。** 初版先在无池化目标上验证；若出现 token 级目标无法提供足够的样本级判别、全局条件信息不足、PSCO 模式难以推断，或检索 / 生成质量持续退化，再把“按需全局 readout”作为显式对照加回，并重新审核统计口径、小 batch 可估计性和 checkpoint。不得仅凭“全局任务通常需要 \([B,d]\)”预先保留池化瓶颈，也不能预先承诺删除后效果更好。

**当前 token 级取数已接入主要训练路径，但尚不能证明逐 token 语义对齐。** 原 pooled 软对齐、CLS 锚、InfoNCE/BYOL/DINO 对齐头、readout/align 均匀性和 pooled 统计的代码与配置已清除，不再以零值日志键表示兼容；dense Gram 继续作为同模态冻结锚约束，跨模态监督主要由共享 JEPA、target-query 条件预测和交叉掩码承担。JEPA、PSCO、重建和 Flow 均从共同 Z 的不同计算位置取数，这些位置不是不同性质的 Z 阶段。直接解码器接口只接收 Z 后 token、reader 输出或 Z 轨迹；仍需在后续 GPU/真实数据迭代中持续审计新增分支，防止重新引入非 Z 编码器旁路。检索的 masked-mean 仅是独立评测接口，候选数至少为 2 才报告 top-1，不代表训练主干恢复 pooled 瓶颈。

**\(\bar M\) 不是主数据流的一级。** 图中的“多空间观察”是目标架构中可接入的统计面，包括编码器输出、关系计算输出、token / 集合级对齐投影、算子状态和预测 / 轨迹等不同**观察点**；这些是同一连续表示在计算图不同位置的张量，不是预先定义的 Z 分层。旧 pooled 样本级空间已删除；当前 h 是 PSCO 的逐 token 模式状态，与 token、psi 一样按有效 token 行统计。当前实际启用的空间与调用位置以 [现行数学契约](math/current-contract.md) 和源码为准，不表示每条虚线都已接线。它保存 \(n,\mu,C,M_3,M_4\) 等统计量，为反塌缩损失、健康诊断和可选课程门控提供依据；“样本统计”指这些矩与有效样本数，不是新的语义表征或跨模态 token。

**宽度与当前实现：** `hidden_dim` 现在只用于模态前端；前端输出投影到 d 维共同 Z 后，共享关系核心在 d 维运行。`depth` 控制解码器，`frontend_depth` 与 `core_depth` 分别控制前端和核心。新格式不承诺旧 encoder/predictor/pooled checkpoint 或旧 M̄ 状态恢复；数学边界见 [active §2.2.17](math/active.md#sec-2.2.17)，集合级对齐和进一步 W4 候选仍保留在 [DEV §2.12.7](math/dev.md#sec-2.12.7)。

### 3.1 编码器、共享主干与全局读出

- **厚模态接口与共享核心承担不同计算**：模态前端完成信号特有、局部的 tokenization、位置和必要的模态内关系建模，并把结果投影为共同 \(\mathcal Z\) 中的 token；共享核心只接收这些 \(d\) 维 Z token，处理其上的通用关系计算。解码器不能读取前端 hidden 或编码器的任何其他非 Z 输出。厚度如何分配是参数、显存和迁移收益的权衡，不意味着每个模态无限加深私有编码器。
- **共享核心是默认架构方向**：除非有明确证据表明共享导致持续负迁移、模态饥饿、优化冲突或不可接受的质量 / 资源代价，否则应最大程度复用通用关系计算，只保留必要的模态前端、方向 mask 和输出后端。独立主干用于对照或有证据支持的回退，不是与共享并列的默认路线。该决策不保证共享必然正迁移，也不证明“共享越晚越好”。
- **新模态接入的目标是少训练共享核心**：理想情况下先冻结共享核心，只训练新模态编码器 / 适配器、必要的位置与 valid 协议以及输出端；但新前端必须先把信号映射到共享核心可理解的连续几何。没有配对、时间同步、未来预测、动作结果或任务反馈时，不能保证少量训练就能对齐，也不能保证不扰动已有模态。
- **在线 / EMA 目标 / 冻结锚点承担不同角色**：在线编码器接收梯度；目标编码器提供 stop-gradient 目标并缓慢跟随；冻结初始化锚为目标 / Gram 约束提供不漂移参考，不是 EMA 教师。无池化方案需要重新定义原 `cls_readout` 的逐 token 或集合形式，不能继续把池化锚点当作必需目标。
- **全局 readout 退出默认主结构**：不再预先设置 mean / attention pool。若后续对照证明需要样本级向量，应把它作为独立、显式且可关闭的分支重新加入；恢复时必须排除 pad、约定空序列，并说明取数位置及其在计算图中的作用。历史上“attention pool 一定修复读出稀释”并不成立，共模表示下它可能只改变归一化前的尺度。
- **图像与文本的位置语义不同**：图像当前保留自己的二维 patch 网格；文本在有 valid / pad 信息时按有效内容序号编码，并隔离 pad 对 attention、SSM、统计及任何可选 readout 的影响。

### 3.2 长度脱锚、JEPA 与跨模态读取

**长度脱锚**由模态编码接口与共享注意力共同提供，而不是一个独立解码器：前端把各自的 \(L_m\) 与有效位置写入共同 Z；源角色 token 携带 valid mask；目标查询可以使用与源不同的长度和位置编号。它解决“同一 Z 中不同长度的 token 如何互相读取”，不规定读取结果执行哪一种任务。

JEPA 的基本角色是从上下文预测目标模态的潜在表示，目标侧 stop-gradient。当前图像、文本已共用同一逐位置 Z-JEPA 预测器；图像块掩码、文本位置 / span 掩码和有效目标统计仍可按模态不同。

共享预测器使两条路径的梯度在同一组参数上相加；这提供参数共享的机会，但不证明正迁移、梯度一致或收敛更快。

跨模态读取的目标形态是共同 Z 中的目标 query attending to 同源空间里的源角色 token，并携带源有效位：

- 源长度和目标查询长度独立；
- query 与 key/value 都是共同 \(\mathcal Z\) 的状态，不得换成 Z 前编码器 hidden 或视觉 / 词嵌入特征；
- 不通过相同数组下标建立图文位置对应；
- 源 pad 不得进入 key/value、任务损失或统计；若恢复可选 readout，也不得进入池化；
- 条件预测不得让目标位置的干净原 token 经干净文本 Z、上下文编码或 skip 间接泄漏到答案中；
- 文本自重建与图像到文本条件预测是不同任务，损失和日志应分开核算。

### 3.3 PSCO 算子

PSCO 是 Z 内的状态依赖变换，不是新的模态编码器：

1. 从每个目标 token 自身状态及其有效位推断模式条件；当前实现不沿 L 池化，也不读取目标查询之外的源上下文；
2. 产生受谱夹层约束的逐维收缩系数、偏移和可选门控；
3. 瞬态段执行少量串行更新，可选择非线性残差；
4. 渐近段在系数固定的条件下执行多步仿射递推，并用关联扫描并行计算。

谱夹层为固定系数线性骨架提供收缩与扫描稳定性，但不能直接推出任意状态依赖、带非线性残差或跨调用反馈的完整系统全局收缩。当前逐 token h 只在入口推断一次，渐近段不暴露可中断的中间状态，因此滚动重规划、DEQ 反向和完整自反馈闭环不属于已实现能力。模式条件是否应引入跨 token 关系上下文或随扫描步变化，仍需单独推导和验证，不能直接沿用原 pooled \(h\) 的定理或训练结论。

### 3.4 解码器、Flow 与 score

- **模态解码器只从共同 Z 及由其派生的目标侧状态读出**。它不得访问任何 Z 前编码器输出或 skip；目标 query、source K/V、条件向量和生成中间状态都必须满足 §2.2 的同一空间边界。图像解码器输出连续图像；文本解码器产生 token logits，离散采样或 argmax 不是 Z 内量化。
- **重建与生成可统一为“Z 轨迹 + 同一目标解码器”**：恒等轨迹可用于自重建或跨模态条件读出；JEPA / PSCO / 算子迭代是非恒等变换；Flow 从噪声或带噪 latent 积分到生成端点。
- **Z 是否移动、是否跨模态、解码输出是否变化是三个正交问题**。恒等 Z 轨迹也可以是跨模态条件生成；非恒等变换也可能落在解码器不敏感方向。
- **Flow 与 score 共享主干但条件变量不同**：Flow 的时间与 DSM 的噪声尺度使用独立条件编码，避免把 \(t\) 与 \(\sigma\) 混为一谈。
- 无池化目标下，条件 Flow / score 应通过共同 Z 的源 token K/V 与目标查询 cross-attention 注入条件，而不是先把源序列压成全局向量，更不能改用 Z 前编码器特征。当前条件 Flow 已接入逐 token 的 `cond_reader` 与 source/target valid；score/DSM 自 C151 起提供默认关闭的 target-valid 开关，开启时覆盖主干 self-attention key 与有效元素损失；百步 A/B 未显示稳定配对或反塌缩收益，不转默认。若增加跨模态条件输入也须满足同一边界。
- **C161 提供默认关闭的图像输出空间 patch flow 实验分支**：复用图像 decoder 主干，以独立噪声、时间和 velocity 头学习图像 patch 生成；旧确定性重建路径与默认配置不变。有限数学核心已 Lean 验证，tiny B=1 累积更新恢复和 0.3B 短预检通过，但尚无生成质量、跨模态接地、长期收敛或训练收益证据；首版只接收在线图像 Z，不是文本→图像生成能力。C165 的百步冻结主干 adapter 实验仅相对零速度有明显改善、相对训练均值很小，采样呈噪声主导且 Z 响应弱，故当前配方停止扩展，保持默认关闭。
- Flow 的条件均值回归、数值积分和读出子空间软投影，都不保证采样端点落在真实可解码流形上。当前没有已形成能力的采样端点联合解码训练；端点鲁棒性仍是待验证目标。若现行数学契约仍保留“端点采样重建分支已训练解码器”的表述，应在专门核对后修正，本页不将其列为已有能力。

## 4. 累积矩记忆 \(\bar M\)

### 4.1 它不是已移除的私有模态记忆 \(M\)

早期 token 层 \(\rho\) 压缩和模态私有记忆 \(M\) 已移除；当前 token 管线不按 \(\rho\) 丢 token。这里的 \(\bar M\) 是**反塌缩统计基础设施**：

- 不保存原始 token 样本队列；
- 不压缩、不丢弃或替换 Z token；
- 不参与编码器到解码器的信息旁路；
- 只保存和合并样本数、均值、未缩放居中 Gram，以及边际三阶 / 四阶中心矩等充分统计量。

### 4.2 统计范围与更新节奏

\(\bar M\) 按“模态 × 表示空间”分别维护，当前只允许 token、h、psi；旧 align/pooled 空间已删除并在恢复时拒绝。不同空间的样本数含义不同：token/h/psi 都按有效 token 行计数，不能解释为独立图像样本数；若未来加入集合级目标，必须说明按样本、有效 token、对应区域还是集合元素计数。

- **window**：在一个 optimizer step 内累积各 microbatch，提供当前窗口的合并统计；step 末清空，不是无限增长的样本池。
- **ema fast / slow**：在 optimizer step 边界提交，提供两个时间尺度的指数遗忘摘要。它们默认主要服务诊断、可选门控和离线分析，不自动证明漂移或平稳。
- **calib**：保留校准注入接口，但没有周期性刷新时不是默认运行机制。旧编码器摘要与当前编码器新块的合并，不等于当前编码器对同一校准集重新编码。
- **eval / 推理**：只使用当前 batch 统计，不读不写历史，也不依赖跨 step 状态。
- **DDP**：启用历史的当前 microbatch 矩可跨 rank 精确合并，并保留本 rank 当前样本的梯度；EMA 由各 rank 基于相同全局矩更新。token 的序列内 \(W\) 与非空序列数 \(G\) 随同一 all-gather 归并，只读 window/EMA 可由 \(B=C-W\) 诊断组间分量；完整序列不得跨 microbatch/rank，EMA 的分数 \(G\) 不是独立序列数。

### 4.3 梯度、恢复与解释边界

历史矩在反向时 detach，只有当前 microbatch 的统计量携带梯度；同一步内较早 microbatch 也已 detach。因此：

- 逐次局部梯度之和不等于对最终完整窗口损失整体求导；
- 合并矩可以改变当前梯度权重，但不保证当前残差、编码器 Jacobian 或参数梯度非零；
- Chan / Pébay 精确合并有限样本，不等于总体协方差、峰度或梯度的无偏估计；
- 矩阵 EMA 含均值差交叉项，不能直接套用普通标量 EMA 的漂移 / 噪声结论；
- 全局 \((n,\mu,C)\) 不能反推出序列内 / 序列间分解，也不能恢复跨模态配对互协方差；v3 的可选 W/G 只有在调用方提供完整序列分组时才是有效证据，扁平行观测和旧格式恢复必须标为未知，不能用 \(C-W\) 伪造组间项；
- 跨模态混合后的边际矩可能掩盖单侧塌缩，不能代替逐模态健康证据。

C192 提供默认关闭的**最终 window 谱一阶差分回放**实验：在原前缀谱损失反向后，对当前干净 online 行补最终矩与前缀矩的 detached 系数差，不再次写 M̄。它只覆盖当前块的一阶谱方向，不等价于最终联合损失值、跨块联合导数或 Adam 更新；仅支持单卡 full gauss。0.3B/B=1/g=4 百步对照中回放的墙钟成本约 +3.5%，图像 PR 略升而文本 PR 下降，CE/source/检索无稳定收益，故仍为默认关闭的 DEV 工具，不转默认或继续扫参。

当前 v3 恢复格式对非空槽的高阶矩完整度作严格校验，防止把缺失的 M3 / M4 当成真实零值；v2 总矩可迁移，但缺失 W/G 会标为未知，v1 及更早格式不能直接恢复。只加载模型权重的评估入口不受训练记忆恢复限制。序列 \(W/G\) 是可持久化的只读证据；按内容位置 \(q\) 的聚合 \(W_q\) 则是当前 optimizer step 的 rank-local 诊断，不进入 checkpoint/EMA，也不做 DDP 全局归并，不能与全局 \(C\) 直接拼成已验证的位置方差恒等式。

## 5. 反塌缩与健康证据

### 5.1 为什么需要多层机制

小 batch、高维 Z 和连续相关 token 会带来不同盲区：

- 样本数远小于维度时，完整各向同性协方差不可达；
- 精确常数批上的中心化协方差对输入平移的一阶导数为零；
- 只约束边际方差可能保留共同均值、低秩或序列内共模；
- 样本级池化可能丢失或稀释 token 级差异；删除池化后，集合统计仍可能掩盖局部、跨模态对应和单侧塌缩；
- 跨模态平均可能掩盖单侧塌缩；
- 历史统计可能让当前塌缩在混合摘要中看起来健康。

因此架构采用“结构与归一化优先、多种信号互补”的纵深防御，而不是依赖单一损失或单纯增大 batch。

### 5.2 机制分层

| 层 | 架构职责 | 当前边界 |
|---|---|---|
| token 谱势 | 约束有效 token Z 的经验协方差偏离目标谱；不再有 align 投影空间分支 | 默认 gauss 使用总体 \(C/n\)；小样本秩亏会产生结构性正损失，不能直接等同训练失败 |
| 方差 / escape hinge | 在标准差低于目标时提供 onset 更强的推开信号 | 样本不足时旁路；是放大器，不是单独的塌缩排除证明 |
| 边际高阶矩 | 补充二阶谱无法识别的部分边际四阶退化 | 只覆盖边际，不覆盖跨维 copula；小样本与联合目标不可达时须门控 |
| 均匀性 / 集合元素排斥 | 在明确的样本或 token / 集合元素单位上保持两两距离，补充逐维统计 | 零向量、非有限值或样本不足时训练贡献为零且证据 INVALID；零不是健康；旧 readout 排斥只在池化路径保留时适用 |
| 冻结锚与 Gram-anchoring | 防止在线和 EMA 目标共同漂移，为逐 token dense Gram 提供稳定参考 | 不证明当前语义正确，也不保证训练不塌缩；原 `cls_readout` 锚点已移除，恢复其他读出形式需另行验证 |
| score / DSM | 提供平滑高斯尺度下的额外熵 / 方向约束与 score 表示 | 理想高斯零点不保证近似 score 收敛，也不排除 delta 或共同均值塌缩 |
| PSCO 的读出、模式条件方差 / 协方差、stop、consist、nontriv | 防止算子退化为常值映射或完全不改变状态，并保留输入 / 目标信息 | 当前均在有效 token 上计算，各损失有不同课程门控和统计口径；谱夹层不等于语义正确，模式条件的跨位置 / 时间演化仍待验证 |
| 累积矩 \(\bar M\) | 为小 batch 提供可合并的二阶 / 高阶统计 | 不是全分布、时间联合律或跨模态联合语义的充分描述 |
| 样本级对比头 + FIFO 队列（P1，默认关闭） | 对每条配对样本的 masked pooled Z 做 InfoNCE（默认）/ SigLIP（可选）对齐；用队列+当前行及当前 step 窗口的样本级无偏方差/相关做反塌缩；B=1 时队列提供负样本与跨样本统计，窗口检测即时塌缩 | `N>=d+1` 前相关零集不可达且相关项自动关闭，只留 variance hinge；队列是历史 replay，不是当前分布；窗口 rank-local；DDP 只 gather detached key；**300 步单 seed 对照未改善检索、p1win token PR 更低、queue anti 尺度不稳定**，默认关闭；[§2.2.18](math/active.md#sec-2.2.18) |

### 5.3 健康判定原则

健康报告必须区分 **PASS、FAIL、INVALID、SKIP**：

- 必需证据缺失、样本不足、零迹、零向量、非有限值或未知高阶状态，不能作为 PASS；
- 非必需模块未启用可以 SKIP，但显式要求的证据不能被跳过；
- 图像与文本分别判定，不能用跨模态平均值掩盖单侧失败；
- 单 batch 或短窗口只能支持相应范围的结论，不能把 token 数当作独立样本数；
- 损失为零、embedding cosine 高或二阶矩健康，都不能单独证明语义对齐、信息完整或泛化改善。

完整公式、阈值和证明边界以 [现行数学契约 §2.3](math/current-contract.md) 为准。

## 6. 小 batch、训练组织与恢复

### 6.1 小 batch 是正式运行条件

机器人在线路径默认 microbatch \(B=1\)，允许梯度累积 \(g\) 个 microbatch 后更新；显存、延迟和样本独立性允许时也可显式使用 \(B>1\)。有效 batch 为 \(B\cdot g\cdot\text{world size}\)，但连续轨迹和相邻帧会降低有效独立样本量。

- 修改 B、g 或 world size 时，需要重新核对学习率、损失尺度、窗口统计和梯度噪声；
- 当前梯度累积主要是各 microbatch 等权，DDP 的 JEPA 等 rank-local 均值也通常是 rank 等权，不等于全局有效 token 均值；
- 不能把增大 batch 当作修复伪统计量、异常梯度、错误 mask 或课程调度的唯一手段；
- 严格 \(g=1\) 允许实验，但不因此宣称所有跨样本统计可估计或训练已稳定；
- 持续训练要求模型、优化器、归一化 / 矩状态、课程与随机状态按需要保存恢复，同时识别流式数据游标不能由 RNG 精确恢复的限制。

### 6.2 PAC 与课程是调度假设，不是收敛定理

- **PAC** 先提高锚模态损失权重，再逐步趋向模态均衡，并配合参数组学习率。它是损失加权与优化器调度，不等价于严格的单模态前向，也不保证跨模态梯度不冲突。
- **S1 / S2 / S3** 主要控制建 Z、读端接入和 PSCO 改端等目标的启动时机；压缩子系统移除后，S2 只是兼容标签，没有独立训练内容。
- **S4 / Flow** 通常在主训练后冻结编码器与解码器，单独训练速度场，不更新 EMA 目标。
- 目标质心漂移和可选的 \(\bar M\) 快慢差只提供启发式平稳信号。动态门控可以证明“不满足条件且未到回退点时不提前推进”和“到最大步数后强制前进”等调度安全，但不能证明漂移阈值足以识别真实平稳，也不能把完整阶段顺序当作已证明的收敛必要条件。

### 6.3 Checkpoint 与新旧格式边界

- 共享主干、重复目标分支和冻结视觉塔在保存时去重；冻结视觉权重由同一模型配置重新加载。
- 当前 checkpoint 保存 target / anchor 的唯一副本，使恢复不必重置 EMA 目标和冻结锚；旧 checkpoint 缺少这些键时才走显式重建。
- 优化器、RNG、Flow 优化器、tokenizer 元数据和 \(\bar M\) 按恢复协议保存；数据流式游标不在其中。
- 对旧速度条件嵌入、旧配置字段或 compile/DDP 别名的兼容属于白名单迁移，不代表任意旧架构可无缝加载。第一阶段的新位置表、预测器合并和长度解耦不承诺旧优化器矩、课程进度及输出逐字复现。

## 7. 主干、规模与 GPU 路线

同一套模型定义和训练入口通过配置覆盖三档规模，不为主干或模态分叉实现：

1. **CPU 冒烟档**：tiny / small 等小参数配置，验证前反向、有效位、损失、恢复和基本趋势，不追求生成质量。
2. **GPU 真实数据档**：0.3b–7b，优先使用成熟 attention、SDPA、bf16/AMP、梯度检查点、`torch.compile` 和可选融合扫描内核。
3. **更大规模验证**：同时扩大数据与模型，检查 throughput、显存、数据瓶颈和收益拐点，而不是只扩大参数表。

当前规模化预设采用模态前端宽度与共同 Z 维度解耦、宽度 / 维度比约为 4 的路线；前端与共享核心分别配置深度及 attention/SSM 分配。旧的“`depth=24/32` 即 18 个 attention 层加其余 SSM”描述已不适用于 W3b 后的结构，`depth` 现在控制解码器。精确层数、维度和默认 Flow 步数始终以 [model/config.py](model/config.py) 为准。

[主干选型文档](docs/backbone-selection.md) 中仍保留早期 \(r=8\) 和少量 attention 层的规模测算；那些数字是历史选型分析，**不是当前 preset 事实**。选择性 SSM 的数学门禁已完成，但融合 CUDA kernel、DDP 和真实 GPU 吞吐仍需按当前环境实测。

## 8. 第一阶段工作包

| 工作包 | 目标 | 当前状态 / 下一步条件 |
|---|---|---|
| W1 变长与有效位置基础 | 内容位置、mask、SSM pad 边界、有效位读取与损失统计 | 每行一条序列的图文异长路径已有 CPU 覆盖；packing 尚未实现，段身份、段间 mask、SSM 重置和逐段统计待做，PSCO/后端/DDP 边界待实测 |
| W2 有效目标与小 batch 口径 | 区分有效位、目标位和输入 mask，明确 microbatch / DDP 归一化 | 数学口径已明确；实现、恢复和多卡行为随改动核对 |
| W3 共享 Z-JEPA | 合并图文预测路径，统一目标形式，保留必要的模态 mask 与权重 | 已合并并通过 CPU 前反向、贡献与新格式恢复回归；正迁移和梯度冲突仍需真实数据实验 |
| W3b 统一 Z 上的共享关系核心 | 厚模态前端 + d 维共同 Z + d 维共享核心；解码器只接触共同 Z 及派生状态 | 已替换旧 Z 前 hidden 主干并有 CPU 回归；GPU 规模、冻结接入和负迁移待验证 |
| W4 跨模态目标查询读取与去池化 | 图文长度解耦、target-query reader、删除 pooled 训练瓶颈，迁移 PSCO/Flow/统计 | 主要路径已完成 CPU 实现与回归；集合级对齐/检索训练、长序列 GPU 和真实数据收益仍待验证，packing 尚未实现且需 W1 的段身份与逐段统计先行 |
| W5 条件 Flow 与端点边界 | 统一训练 / 推理条件来源，用源 token 条件替代全局池化，验证采样端点可解码性 | \(t/\sigma\) 已解耦；条件注入已改为共同 Z token cross-attention，独立 Flow 训练与推理统一为 online 条件并通过 CPU 测试；端点联合解码训练和 GPU 质量仍未验证 |
| W6 统一解码表述 | 区分 Z 轨迹、源 / 目标模态和输出变化 | 概念边界已明确；不作为单独性能工作包 |
| W7 新格式恢复与长度性质 | 保证新位置表、配置和优化器状态可保存恢复 | 随 W1–W4 落地；不包含任意旧格式迁移承诺 |
| W8 数据对照实验 | 判断长度解耦、目标变化、Flow 的收益，并检验共享主干是否出现需要回退的明确问题 | 接口与验证稳定后按固定 held-out 协议运行；独立主干只在有具体问题假设时作为对照 |
| W9 B=1 反塌缩与跨模态对应 | 在不扩大 microbatch 的前提下恢复 token 能量、弱方向和样本级配对 | 多种最终 Z 谱/锚候选均未通过联合验收，不转默认；C9 出现大梯度瞬态，C10 预检梯度不足。逐层证据显示主要集中在模态 frontend；文本 SSM 缩放/RMS/LayerNorm 反事实与 block5 余弦锚均未恢复最终 Z 弱方向，C11 30 步稳定但 PR/rank99/检索不达标。recon=0 及 recon/cross 双关闭仍出现图像 attention 与文本 block6 集中，说明解码 CE 不是唯一必要驱动。JEPA-only 下图像高 PR 伴随近零能量/dead≈94.5%，C7 恢复能量却重新集中；文本与共享 core 的首个 SSM 均出现 rank1 扫描增量；冻结 EMA target 后该突变仍存在。C12 的 SSM 预归一化共模插值已过有限 Lean/B=1 回归，λ0.25 的 30 步实验仅提高图像相对 PR，却伴随 std=0.040/dead=10.55%，文本 rank99=2、检索随机，故不转默认、不继续扫 λ。C13 的 replaced-position context→EMA target 直接余弦在 100 步中从 0.550 降至 0.047，但文本 clean–masked 余弦仍≈0.9998、图像 PR/rank99=1.165/4、文本=1.268/2、检索 1/32，未证明信息保持或配对恢复，不转默认。固定 4 对重复训练的 E1/PC/两个 PC-only 臂均未在训练集得到稳定 4/4，严格无 PSI 的 PC-only 仍有图像 std≈0.0056/dead≈97.7%，说明配对失败不能归因于残余 PSI 或仅负例数量。C14 的 replaced-only masked-context 重建将训练 img/txt raw loss 降至约 0.062/5.959，但 held-out 图像 PR/rank99=1.104/4、文本=1.226/2、检索 1/32；全 mask 文本 CE/logits 与正常 context 近乎相同，说明重建下降不等于 encoder 使用可见内容或恢复对应，且新增 decoder 前向使中位 step 约 +25%，不转默认。C15 的逐序列居中 anchor 余弦使文本 held-out PR/rank99 从 1.083/2 改善到约 2.1/4、mask 相对响应增强，但图像 rank99 仍为 4、检索 1/32；text/image 双臂扩展也未突破图像秩或配对，故不转默认。双侧冻结 SigLIP 100 步组合仍只有图像/文本 rank99=3/3、检索 1/32、CE top-1=1/0（context/all-mask），冻结 anchor rank99=162/81；eval-only 跳过 frontend 只把图像 rank99 提高到 43–85、文本到 4–5，跳 core 不恢复秩，所有变体检索随机，故不直接实现 bypass。rank-adaptive 已证明只是 full gauss 的 \(d/r\) 重标定，不是新的谱方向。gram=0（保留 C7）、PAC 包关闭和独立 core 的 100 步单臂均未改善检索/CE top-1；独立 core 末步另有文本 JEPA/谱/梯度瞬态，且不是等参数对照，故不更换 0.3B 等生产 preset 的共享 core 或 PAC（基础 config 的 `share_trunk=False`，生产 preset 为 `True`）。文本 decoder 对 other-caption Z 的 CE 增量远小于 zero/shuffle/mean Z，说明其使用序列内结构但几乎不依赖样本身份。追加只读定位显示：image pooled 与文本 native/anchor 关系几乎无关，不支持 pooled 关系蒸馏；token 位置均值可造成约 70% 的同位置检索，扣除 per-q 均值后内容残差信号弱且对 ridge/打乱控制敏感。恢复初始文本 patch+frontend 可使 rank99 2→74、图像相应恢复到 17–20，但检索仍随机；逐 block 恢复无单项突破，且部分权重插值不恢复文本秩，因此不能把“冻结/轻微正则前端”当作已证明修复。C16 进一步在 frontend norm 上施加逐序列居中 anchor 余弦：100 步文本 raw loss 降至 0.268，但居中能量降至约 0.001，held-out 最终 rank99=2、dead=5.47%、检索 1/32、CE context top-1=0；frontend norm 自身 rank99=72 但 std=0.032，说明低能量相对方向与最终 Z 低秩并存；C16 的 head/core 压缩点未逐层测量，而 E1 探针显示其 frontend 已低秩、core 未继续降低 rank99，故不能笼统归因于 head/core，故不转默认、不扫权。C17 进一步在 detach anchor 的 top-r 特征方向上计算逐方向白化完整残差，以绕过纯谱损失只能在当前表示行空间内改变能量的限制；100 步文本 w=0.05 下 raw C17 未持续下降、online 保留方向能量仅约 0.07–0.14，held-out 文本 std/PR 略改善但 rank99 仍为 2、图像为 4，pooled 检索近随机、CE 无稳定 own/other 间隔，故同样不转默认、不扫权、不追加图像臂。C18 改为冻结输入嵌入/位置/frontend（不冻结 head/core）：文本 100 步后 held-out rank99/PR/std 从 E1 的 2/1.08/0.106 改善到 52/6.60/0.288、dead=0，逐层显示 head/core 仍压缩但未回到 rank2；图像仍 rank99=4，pooled 检索约随机、CE own/other 不稳定，step50 仍有 grad≈13，故只作为定位性消融保留默认 0，不转默认或宣称对齐。双臂冻结使图像也恢复至 rank99=48、文本=51，但检索仍随机、CE 为负间隔，128 对 ridge 无泛化配对；C19 在该高秩背景启用既有 pooled PC 后 own/other 余弦共同升至≈0.91，而检索仍 1/32、0/32、CE 无稳定间隔，故停止 pooled PC 扫参。C20 的冻结 SigLIP 图像前端将 held-out rank99 提高到 159/60，但检索仍随机；C21 的 detach CE margin 只在首窗口为正、第二窗口未复现。C22 的 25 步 reader/decoder→head/core 交替、joint 对照及 B-full 复核均保持高秩（rank99 约 157–160/56–58），但 pooled 检索约 1/32、两个 CE 窗口与 query 模式方向不一致，阶段 A 也未增强正确图像源依赖，因此不延长、不扫阶段长度/lr、不转默认轮换。C24 在重建高秩 Z 上用无学习 token top-k/Chamfer 集合匹配，最好仅 2/32，去共模无稳定改善，未支持“pooled mean 掩盖已有局部对应”，故不实现该训练损失。C25 的 detached zero-attention utility margin 虽在两个 context 窗口获得 +0.00293/+0.00249 的平均 other−own，但 top1 仅 3/32、1/32，source16 other−own=−0.00685、zero−own=+0.00117，pooled 随机且 utility 未持续下降，故不转默认或扫参。C26 在全 mask query 下进一步显示，zero-utility 使 held-out zero−own 从 −0.0129 升至 +0.0693（13/16 zero 更差），但 other−own=−0.00407、top1/pooled 仍随机，说明一般图像源效用可以增强而样本特异性仍未建立，同样不转默认。C27 在全 mask 下启用 detached other-source margin，使 source16 all-mask other−own 从 C26 A 的 −0.00290（7/16）变为 +0.00190（10/16），但两个 32 候选窗口的 other−own 均为负、top1≤2/32、pooled 随机且 zero−own 仍为负，故只保留 single-other 方向有限改善的证据，不转默认或扫参。C28 只替换图像→文本 reader 为 K=4/r=16 的低秩乘性门控关系场，λ=0/1 两臂均保持 rank99≈159/58–59、dead=0，step 中位约 5.1–5.3 s、显存约 5.96 GB；λ=1 四个 CE 窗口 other−own 均弱正，但 top1≤3/32、pooled 随机、source16 仅 8/16，λ=0 首窗口排名优势未在 skip32 复现，故同样不转默认或扫参。C29–C34 的补充诊断表明：reader/decoder 能在固定 4 对上达到 4/4，但不迁移，reader-only 隔离训练可把 zero−own 提至 +0.139 却仍无候选 top1/pooled 改善；首个 32 候选未见明显重复图文，文本塔 unmasked eval-only 反事实与 pooled 原生教师 ridge 也未恢复检索（ridge 高 cos 不等于配对）。C35 显示 cross 全可训练参数梯度非零且与 total 方向不正交，不支持“零梯度/直接冲突”作为首要解释。C36 将 C27 完整 resume 至 step300（schedule 分母仍 100、数据流非精确续接），rank99=164/55 且 source16 zero−own 升至 +0.269（14/16），但 main32 两窗口均为负、top1=1/32、pooled 随机，故停止简单延长与局部 CE/reader/ridge 扫参。C37 的逐 token 分层、C38/C39 的数据域与同图多 caption 审计未找到可稳定迁移的对应信号，Flickr-only 训练也未改善 held-out 配对；C40/C41 显示原生 SigLIP 双端 pooler 同时使用时才有较强教师候选信号，token 均值或线性 ridge 不能完全恢复。C42 因此在共同 Z masked mean 上增加默认关闭的逐样本原生 pooler 方向保持，B=1 有定义且不使用 batch other；100 步后教师方向损失明显下降、rank99=161/61、dead=0，但原 Z/投影 Z 的 pooled top1≤2/32、CE top1≤2/32、source16 other−own 仍为负，故不转默认、不扫参或延长。C43 进一步显示教师 pooler 经 train128 均值中心化后两窗口 top1 达 12/10、7/11（/32），但历史 EMA 残差蒸馏的 C43a 仅提高有限 centered 教师 cos；修正重复追加后的 C43b 虽使 CE 四窗口均弱正、source16 11/16 other 更差，却仍 top1≤2/32、pooled 随机、原 Z 残差间隔为负，故两版均不转默认、不扫 α/延长。C44 的只读反事实进一步显示 pre-LN attention 增益被 LayerNorm 抵消，post-LN 放大也未稳定改善配对；干净文本 oracle 经同一图像 reader 仅有与图像源相近的弱间隔，因此不能把 CE 失败简单归因于 source 幅度过小或图像教师不足。C45 的 CE 行列分解与 LOO source 校准最好单窗口 top1=4/32、rank≈12.72，直接干净文本 decoder CE 也约 6.08–6.10，token ridge 仅有限可读性，未发现被加性难度掩盖的强配对。C46 进一步默认关闭地加入逐有效 token 原生 hidden 方向保持，100 步 token loss≈1.010→0.524、训练 cos 图像/文本≈0.249/0.675，但 pooled top1=1/32、1/32，CE top1≤1/32 且跨窗口符号不稳，source16 仅 10/16 other 更差，train128→eval ridge 与 C43b 基本相同，故不转默认、不扫参或延长。C47 进一步发现 direct-text 与历史 source16 own CE 的 decoder valid 协议不同，不能把其差值解释为同协议信息损失；位置+样本共同残差上仍有有限 ridge 可读性，但不证明区域对应。默认关闭的 decoder-valid 开关经 Lean 边界审查和 100 步单臂验证后，main32 context top1=4/32 未在 skip32/all-mask/pooled 复现，故同样不转默认或扫参。C49 审计发现并修正了 cross-prediction 中两个 reader 的 query/source 角色互换；旧 cross_pred 曲线不再作为正确路由证据。修正后 100 步仍无跨窗口 pooled/CE 配对改善，shuffle source 对 JEPA 误差近零而 zero source 明显变差，说明一般源存在性不等于配对特异性。C48 的固定教师 pooled 关系 KL 只改善训练读出，held-out 仍随机，故不实现完整队列。C51 在高秩冻结前端、全 mask query 下复验 dense cross-CE：训练 CE 下降且 rank99=161/58，但 pooled/候选配对未改善，zero-attention 依赖也未增强，故不转默认或扫参。C52 进一步排除 special/句界 CE 目标后仍未改善内容词可读性、候选排名或 source 方向，故不转默认或继续扫目标子集。C50 修正损失贡献报表的 CF 重复门控及文本锚定下 CF/ZU 的目标门控映射；默认图像锚定 total 不变，这只是归因/实验口径修复，不构成对齐或反塌缩收益。C53 的连接器解冻、C54 的跨模态线性 ridge、C56 的 no-mask 固定末位文本教师均未恢复 held-out 配对；C55 查明强原生检索参照依赖固定 right-pad、无 mask、物理末位路径，随机内容控制证明其并非仅长度/pad 泄漏，但也不是位置不变的句向量。C56 后停止继续更换 pooled 教师读出；C57a 因 target/anchor 与 online 同时 no-mask 而存在师生协议混淆，C58 作为重复组合中止；C57b 修正为 online-only 后仍只有有限 ridge 可读性，pooled/CE/source 直接配对未改善，故也不转默认或扫参。C59/C60 的 region-phrase 第二窗口与 reader/query 诊断未复现学生身份信号，也不支持以 QK 温度或 clean-Z residual 蒸馏作为简单修复。C63 在同一高秩配方完整解冻自建文本 frontend（原生塔仍冻结）后，文本 online/target rank99 均降至 2，query 在随机投影输出后已接近共模，pooled/CE/source 仍无跨窗口稳定配对，step 中位约增加 4%、显存约 6.83 GB，eval-only 恢复 proj+frontend/head 可使 rank99 回到 61/81，但检索仍随机，说明恢复秩不等于恢复配对。C64 叠加 C46 逐 token 方向保持未阻止早期能量骤降，最终 rank99 仍为 2；C67 将 new 组 lr 降为 1 只使 online/target rank99=4/2、query 小幅恢复，pooled/CE/source/ridge 仍未通过且后期 loss/grad 更高。故均不转默认、不扫解冻 lr/层/权重或延长；`pac_new_lr_scale` 同时影响文本 decoder，C67 不是 frontend-only 定位。C68 的 eval-only q 残差移除使 C66-GELU/LIF 的 own CE 均升高；GELU 两窗口候选排名/Δ恶化，LIF 仅第二窗口弱改善而主窗口不成立，source 也无稳定正确配对优势，故不实施 q=0 或扫描门控。C69 的 decoder-only fp32 审计进一步表明，32 候选的小幅 rank/top1 与 \(10^{-4}\)–\(10^{-3}\) nats 级 Δ对数值精度敏感，不能单独作为稳定配对证据；较大 own CE 效应与组级方向大多保留。C71 在同一 Flickr train 流确认 no-mask 原生教师 top1≈31–32/32，而学生 train-prefix all-mask CE top1=0/32，说明数据/教师可读性不是主要缺口，但该结果不是逐样本记忆证明；谱侧补充 T≥d 时 gauss 的条件性下界 d/r−1，T<d 时不得宣称 gauss/escape 梯度冲突。C72 对 4 个 B=1 microbatch 的 shared-core 双向梯度审计为 2/4 负余弦、0/4 超过 10× 范数失衡，按预注册规则不优先考虑 AGD 强抵消；这不排除其他 step、参数组或 Adam 更新冲突。C73 进一步显示 spectral/escape/higher 对 text head 的梯度均非零（均值≈0.099/0.063/0.035），spectral↔recon 仅在部分样本为负，escape/higher 与 recon 多数同向；因此不能把文本塌缩简单归因于谱项零梯度或三项一致对抗重建，也不据此直接调权。C74 的逐层 ridge 显示所有层均可拟合 train128，但 held-out \(R^2\) 多为负，教师余弦检索在 native/frontend/proj 保留部分不对称排序，经 head/core 到最终 Z 的行方向明显减弱；长度/last-ID 不是主要解释，打乱非 pad 位置后信号大多保留，更接近词袋/模板而非精确短语。因此不再重复普通 pooled 教师蒸馏，负 \(R^2\) 也不被解释为零信息或非线性信息上界。C75 将 cross-prediction 距离改为默认关闭的 masked L1（保持 legacy 全部有效目标，不改同模态 JEPA）；100 步 B=1/g=4 后训练 L1 下降、rank99=161/62、dead=0，但 pooled≈1/32、CE top1≤2/32 且第二窗口间隔转负，故不转默认、不扫参或延长，训练误差下降仍不等于样本级配对。C70 的 ctx/alternate 百步同样未通过跨窗口配对验收。C78 将 C8 锚能量归一化残差用于 frontend norm，未阻止早期能量骤降，但后期文本最终 Z rank99=7、dead=0，frontend 逐序列能量比≈0.634；pooled 仍 1/32，valid CE/source 阴性而 no-valid 仅弱正，故只保留为部分几何改善的默认关闭工具，不转默认、不扫参或延长。C59–C62 的区域—短语读出、框内/双交叉 mask 与多框干预未建立 phrase 选择性；C65 的协变量匹配只削弱部分文本效应，且受 A/B 句首顺序和 other-span 失衡限制，不能宣称混淆已完全排除，也不据此提出区域训练目标。C169 将关系核心 attention 与两个 reader 的 Pre/Post-LN 做成同参数、可从旧 checkpoint 初始化的实验开关（默认 Pre，resume 禁切）；B=1/g=4/100 步单 seed 中 Post 改善图像 token 谱但文本谱略降，CE top1、source 特异性和 pooled 检索未改善，故不转默认、不扫参或延长，且该结论不覆盖前端、SSM、decoder、Flow 或完整架构。默认配置不变；后续仍需同时满足能量、秩、任务与样本级配对验收；预先平衡的跨图区域评价、更早层/region-specific 信息、非线性教师读出或其他层信息仍待独立提出与验证，任何新结构/损失须先过数学、Lean 与小 batch 门禁 |

## 9. 实验路线

资源有限时至少保留以下对照：

| 组别 | 变量 | 要回答的问题 |
|---|---|---|
| A | 当前实现复现 | 建立损失、检索、重建与生成基线 |
| B | 关闭确定性交叉重建 | 原等长双向重建本身的贡献 |
| C | 变长 Z、有效位置修正与目标查询读取，默认无 pooled 主路径 | 解除等长、位置绑定和全局池化瓶颈的影响 |
| D | C + 无干净答案泄漏的条件预测，并与条件 Flow 对照 | 非对称生成目标是否改善条件生成 |
| E | 在 D 上检验共享主干，并仅在出现具体问题假设时增加独立主干对照 | 是否存在足以推翻默认共享路线的持续负迁移、模态饥饿或优化冲突 |
| F | 仅当 C / D 出现持续样本级判别、全局条件或模式信息不足时，加入显式可选全局 readout | 池化是否确有必要，以及收益是否超过信息损失、统计与依赖成本；不与多个结构变化同时混入 |

比较时尽量保持数据、参数量、训练步数和损失权重可比。评价至少覆盖：

- held-out 检索，以及一对多、错误配对和语义等价负样本的限制；
- 图像到文本的条件一致性、生成质量与答案泄漏；
- 文本到图像的条件一致性、多样性和图像质量；
- 模态内重建、JEPA、PSCO 与反塌缩证据是否退化；
- 左右 padding、单条 / 批量和不同真实文本长度下的行为；
- 各方向损失贡献、有效 token 数、梯度健康、显存和吞吐。

现有小规模评测主要用于冒烟，不足以单独支撑架构选型。

<a id="plan-2026-12-09"></a>
### 9.1 2026-12-09 方案调整：先区分更新失效与泛化失效，暂停新增同类对齐损失

C94–C106 后，所测数据配对、同图多 caption、文本 CE 相对尺度、other-source logit margin、等权序列均值 PR 和随机选句均未形成可迁移的配对收益；AdamW8bit 与 fp32 AdamW 的一步差异也不足以解释当前问题。因此资源顺序调整为：

1. **P0：只读更新轨迹，不先改优化器。** C106 在单 checkpoint、两个更新窗口发现 `txt_from_img` 的历史动量与当前梯度反向、实际更新与负梯度近正交；C108 将其扩到 LIF/GELU 各 4 个固定 eval 窗口：LIF 的 \(\cos(m,\bar g)\) 中位 −0.439、实际更新与负梯度余弦中位 +0.038，GELU 分别为 −0.262/+0.075，GELU 一窗 \(m\) 仅 −0.018、更新余弦 0.132；C76 step2 两窗则均约 +0.52/+0.40。AdamW8bit 与 fp32 AdamW 的一步差仍可忽略。**这只建立同 step 多窗口重复性，不建立跨 step 持续性或因果。** C109 已完成同窗口、统一裁剪口径的逐损失项/参数路径归因：`txt_from_img` 主要由 cross-CE、次要由 cross-pred 驱动且历史 \(m\) 多反向，`img_from_txt` 几乎全由 cross-pred 驱动且与 \(m\) 同向；shared core 为谱/高阶/escape/PSI/cross/recon 多项混合，未见强烈直接抵消。C110 的 train 窗口复核显示：LIF 的 cross/cross-pred 与 GELU 的 cross-pred 均4/4窗反向，GELU cross-CE 仅2–3/4窗为负、属窗口敏感，img_from_txt 的 cross-pred 主导且同向在 train/eval 均稳定。并行 C107 的 step100→200 control/一次性清空 Adam 双臂未显示配对、谱或 region 收益，故不重复该 reset 实验。C112 全路径补全显示：text decoder 输出头 L2 最大但参数量达65.8M、RMS 并不异常，recon/cross 并存且与 \(m\) 多为弱正；reader 反向最明显，predictor 方向随变体改变，image decoder 输出头逆 \(m\) 而主干顺 \(m\)，shared/image head 仍由谱与高阶项参与，不能归因于单一损失×路径。C113 曾确认历史产物没有同 run 不同 step 的完整 optimizer/M̄ checkpoint；C122 已在一条新 C121 后谱系的 100/110/120/130 上部分补上，并区分更新前 \(m_{t-1}\) 与实际使用的 \(m_t\)：shared 旧 \(m\) 虽在 8/8 固定 eval 窗与当前梯度反向，但 \(m_t\) 和实际更新与负梯度均 8/8 为正，txt reader 的旧 \(m\) 冲突也随 step 变号且实际更新仅 step100 两窗略负。因此当前不支持“持续实际 Adam 反向更新/动量损坏”，只保留弱对齐和窗口敏感描述；C123 的固定 \(v_t\) 逐损失分解进一步显示，txt cross 虽是主要当前梯度源，但与旧动量的抵消随 eval/train 窗口改变，img reader 则稳定由 cross_pred 主导，故没有跨窗一致的单一有害损失，不据此直接降权/反转 cross。C125 的零旧动量解析反事实进一步表明，删除旧 \(m\) 后与当前 \(g\) 同向是正对角预处理的构造性结果，不是 reset 收益证据，且预测方向范数降至约0.29–0.55；因此停止动量/GRL/投影干预线，不再把“旧动量—cross 失配”直接转成清动量或扫权重实验。这不是连续训练 batch 的历史重建，也不覆盖长期或其他 seed。负损失系数会把最小化变成最大化，分析翻号不产生新证据；GRL/参数路径反传是另一项需数学、Lean 和实验门禁的新机制，不得借“同向化”直接实施。只有低对齐在不同 step 上也持续且能定位到具体分量，才提出新的单变量优化器或调度对照。不得直接清动量、更换优化器、调 lr/weight decay、重放未经保存的“同梯度 \(m=0\)”结论，或启动 AdamW8bit 双百步。
2. **P1：固定小集合的“可优化性—泛化”分诊。** C102 只表明 reader+decoder 与全可训练编码器能部分降低固定 16 对 CE，40 步 top1 仍只有约 4–5/16 与 3–5/16，未见流也没有稳定改善；因此既不能称“完全不能优化”，也不能称“固定集合已拟合、只差泛化”。后续诊断必须同时报告固定集合的 own CE/margin/top1 和未参与选择的数据流：若固定集合不能充分拟合，先区分优化不足、目标/路由不匹配、reader/decoder 可达性与输入身份信息不足；若固定集合充分拟合而未见流不改善，才优先按泛化或身份信息可辨识性处理。C111 的同 step 三源 logistic CE 百步仍未显示跨窗口 CE/source/pooled/region 或谱收益，且增加约15%步时；这进一步说明不能靠叠加同类候选 CE 绕过可优化性/可辨识性分诊，但不否定其他候选级或区域目标。C115 的错图训练与参数范围分解进一步表明：固定16对的 own CE 大降主要伴随同等 other CE 下降，decoder-only 可复现该现象，reader-only 则 CE 几乎不降而候选 rank 明显改善；但两者 unseen 均无稳定收益。因此后续固定集验收必须同时看 off-diagonal/all-cell CE、source-specific margin/rank/top1 与未见流，不能把 own CE 下降当作身份记忆或“只差泛化”，也不据此直接转 reader-only 训练或调权。C117 进一步在完整生产损失中只阻断主 cross-CE 的 decoder 参数梯度、保留自重建与 reader 梯度，百步仍无配对/pooled/region 收益，且 grad 峰值更大、文本谱更集中；不转默认、不扫 δ/层/lr。任何新结构或新目标仍须先有独立假设、数学推导、Lean 核心命题及 B=1/g=4 验证。C141–C142 在 C66-LIF 上进一步区分了“源身份输入不可读”与“正确源未被条件选择”：pooled 消息对 paired/nonpaired 真实源列均高度可分类，但 attention 近均匀、跨 caption 同源图高度相似、加权 V 与同 V 均匀均值仅约2–2.4%相对 RMS 差，own/non-own 无稳定差异。因此不能把当前问题简单归为 reader 缺少源信息，也不能声称逐 token 无 query 条件或均匀池化可替代 reader；后续应先定位 Q/K 条件性或逐位置信息在目标/decoder 中的使用，不重复 QK 温度扫描或叠加同类排序损失。C143 进一步仅重排/平均 CE 目标位置的 attention 输出：候选 CE L1 约 \(2\!-\!3\times10^{-4}\) nats，own/margin 效应更小且跨窗反向，rank/top1 无稳定改善；这说明当前 decoder 对该位置排布的使用较弱/不稳，但不证明零信息、因果无效或均匀池化可替代 reader，也不授权位置池化训练。C144 的固定16对40步 Q/K 与 V/out 分组优化进一步显示：Q/K 并非不可训练，但 margin 增量 CI 跨0、top1 仅4/16；V/out 以更少元素达到7/16、rank2.69且 margin CI 为正；两组 skip32 unseen 仍仅0/16与1/16 top1。因此不能把瓶颈简单归为 Q/K 梯度不可达或只训 V/out 即可泛化，不设置专属 lr/冻结策略，后续仍需同时满足固定集 source-specific margin/rank 与未见流验收。
3. **评价协议先于新训练。** 图像级检索保留同图多正例 any-caption 口径和图像簇 bootstrap；CE32/source16 至少报告两个窗口并固定 valid/decoder 精度协议，不把 1–2 个 top1 或 \(10^{-4}\)–\(10^{-3}\) nats 级 margin 当作稳定机制证据。region 比较使用相同 query、候选和 donor 的配对差值，不事后挑选 AB、other-area 等敏感子集。C101 只排除所测 32 例的图文 ID 错配，C104 只说明多正例假负例不是学生随机检索的主要解释；二者都不等于全量数据无误或其他图 caption 已审核为负例。
4. **明确暂停清单。** 不扫描 C96 的文本权重、C100 的 margin/权重、C103 的 \(r/w\)、C105 的 caption 采样策略或 C111 的 \(K\)/权重/detach 模式，不重复 C114 的整包 M̄ on/off，不扫描 C115 的 rotated offset/lr/更新步数/seed 或 C117 的 δ/层/lr，不简单延长，也不扩大 B；不直接最大化 pooled \(C_{IT}\)/Frobenius/nuclear，不重启普通 pooled 或 no-mask 教师蒸馏，不依据小样本审计做全量数据重排/清洗。C93/C96/C100/C103 等已接线实验项保持默认关闭或旧行为，C105 的 `text_selection` 默认仍为 `first`。
5. **反塌缩与配对分开验收。** 继续记录能量、std、PR、rank99、dead 和梯度健康，但不把单一训练前缀的低 PR 直接解释为 held-out 泛化失败；C103 只否定其固定低权重、B=1/g=4 前缀配方。C119 进一步发现并修复了 autocast 将 fp32 M̄ Gram/Chan/W-B 矩阵降为 bf16 的实现问题；C121 又覆盖默认 Gram 锚、位置 Chan 统计及 C80/C103 等可启用二阶路径。这使统计更接近既有精确公式，但 C119 百步未显示配对或 held-out 谱收益，C121 仅完成精度对照和短程更新预检；不能把数值修复等同于反塌缩改善或严格 PSD。历史 checkpoint/日志不追溯重算，普通 attention/CE/对比 logits 也不在这一精度修复范围内。C116 已把最终 window 的总 C/W/B 谱与容量口径分开：W/B 上界使用 \(N-G\)/\(G-1\)，EMA 分数计数不冒充独立样本；EMA/W/B 仍只作只读诊断，尚未成为训练目标。单 step checkpoint 与合成漂移不足以授权 EMA 干预或 within-PR 训练，需先获得跨 step 或长度分层证据。只有新证据定位到具体失败分量时，才提出新的谱或记忆目标。C134 在 C130 control 上增加当前 microbatch 序列内 PR+energy（r=8、τ=0.12），100步虽稳定且文本项非零，但 CE/source/pooled 与整体谱均无跨窗口收益，单序列 W 集中度基本不变；因此同样不转默认、不扫权重/r/τ或合并 g=4 窗口延长。C153 进一步把谱梯度的矩阵秩上界、逐 token 行向量的残差空间归属与编码器参数可达性分开：历史矩和逐维权重可把输入梯度投到当前残差张成之外，但这不等于恢复参数方向或语义配对；固定集 PR-only 短程优化能提高 PR，却未改善 CE，故不据此新增或调整谱目标。C159 的只读反事实显示 Z 对车辆/动物等粗粒度图像属性仍有线性可读性，外观/压缩虽改变 Z，但 reader/CE 响应弱且不稳；因此既不能称 Z 已丢失全部内容，也不能仅凭扰动距离新增压缩或不变性目标，后续应先定位局部可读信息是否进入正确 query/reader 路径。C154–C156 的 phrase-box patch 与原图 crop oracle 均未显示正确区域相对随机/错框的跨窗特异 CE 收益，故不提出 query→region 训练目标；这不证明局部信息不存在或 reader 完全无响应。C158 的等步数 PR/CE/zero-decay 对照进一步排除了 C155 中 CE 恶化可仅由 AdamW/weight-decay 漂移解释：PR 损害固定集 own-CE 拟合而 CE-only 改善，但 CE 未改善 held-out 排序，因此既不继续单推 PR，也不把 CE-only 当作对齐方案。C118 的固定随机子空间审计显示，\(G=4\) 序列均值至多3个中心化方向，文本 PR/d 仍受长度与投影种子影响，且与 CE 排序无稳定关系；因此暂不把单个随机低维投影当成更可靠的反塌缩目标，也不扫 \(r\)，后续须先解决统计单位、长度基线与多投影聚合。性能优化作为独立低优先级线，在相同协议下测量，不与对齐变量混在同一训练臂；C87 的 `grad_checkpoint=0` 短程加速观察不自动改变 preset。

### 9.2 2026-12-10 P1 样本级对照：P0 基线可学，P1 300 步未改善

- 协议：Flickr-only train/val、C66-LIF init、0.3B、B=1/g=4、300 steps；control 关闭 sample 项，p1raw 为 queue anti 原始协方差，p1win 为 contrast + current-window anti；均为单 seed。
- P0：冻结 SigLIP2 + MLP projection + InfoNCE，300 steps；batch=64 检索 65.6%/75.0%，batch=4（1,200 样本，与 JEPA 同量级）15.6%/18.75%；native zero-shot 18.75%/21.9%。数据与 32 样本协议可学。
- JEPA：init 1/32、1/32；control 1/32、2/32（own−other +0.00167，image/text PR/d 32.5/6.29）；p1raw 1/32、1/32（PR 2.33/1.75，queue anti 中位 5.96e3，总损失被其主导）；p1win 2/32、1/32（PR 9.13/2.01，CE32/source16 无跨窗口稳定正效应）。
- 结论：300 步内 P1 未改善对齐；sample pooled Z 的样本级统计不能自动保护 token 级几何；queue anti 的 `N/n_cur` 尺度与历史 replay 数值不稳定，相关归一到 step194 仍到 1.4e4。默认保持 0，不扫权重/不延长；负结果只覆盖单 seed、300 步、该 init/数据/配方。详见 [P1 报告](experiments/2026-12-10_p1-sample-contrast/README.md)。

### 9.3 2026-12-10 跨模态身份诊断：同模态在、跨模态不在；损失侧候选短程未通过

- 只读 `dev/probe_teacher_ridge.py` 在 C66-LIF/control s300 上用 512 条 Flickr eval 样本（train/val/holdout=307/102/103）把 pooled Z 的 frontend/head/final 岭回归到冻结 SigLIP2 pooler：同模态 final 的 image \(R^2\approx0.28\)、top1 87–90%，text \(R^2\approx0.31\)、top1 53–60%；跨模态 \(R^2\approx0.006\)–0.011、top1 约 \(1/103\)，direct JEPA cross 也约随机。教师自身 103 候选 top1 14.6%/10.7%，连续窗口 G=4 为 64%/49%。结论：共享 Z 的同模态身份健康，但配对身份缺失；问题不是“完全没有表征”。
- TGA（§2.2.19，默认 0）：G=4 窗口跨模态 Gram 回归教师 Gram；100 步 w=0.1/10 把训练窗口 loss 拟合到约 0，但 held-out cross \(R^2\)/top1 与 direct cross 不改善。G=4 只有 16 个标量约束，低维窗口配置即可满足，训练窗口匹配不等于可迁移身份。
- CPD（§2.2.20，默认 0）：逐样本 image Z→teacher text / text Z→teacher image 的线性适配器余弦。未中心化 w=0.1 把 loss 从 1.01 降到 0.258，但探针不动，主要学教师共模均值；中心化（复用 `np_z_mean_*`/`np_teacher_mean_*` EMA）loss 保持约 0.97–0.99，100 步内没有学到样本特异方向，探针仍不动。适配器 cosine 提高不能当作共享 Z 对齐证据。
- TMRD（§2.2.21，默认 0）：FIFO M=64 保存历史配对学生 pooled Z + 冻结 teacher；100 步 w=0.05 把 profile loss 从 6.05 降到 1.37，但 held-out cross \(R^2\) 约 0.0089/0.0051、direct G=4 30%/27%、own−other 仅 +0.0003；profile 目标被拟合但没有转化为共享 Z 的可迁移身份。
- 共享投影头（§2.2.18 补充，默认 `sample_contrast_shared=False`）：短 FIFO M=8、weight 1.0、100 步；`sample_contrast` 约 2.0（接近均匀 floor），总 loss 末步 7.31，held-out cross 约 0.0089/0.0052、direct own−other +0.0003；换头也没有把跨模态身份写入 Z。
- EMA target-key 队列（§2.2.22，默认 `sample_contrast_key_source=online`）：queue 256/min 32、weight 1.0、100 步；contrast 约 3.1（32 键均匀 floor），cross 0.0092/0.0047、direct own−other +0.0013；EMA key 没有改变 Z 的跨模态身份。
- `share_trunk=False` 对照：text self top1 57.3%→82.5%，但 cross 仍 1%、direct own−other +0.0006；共享 core 不是跨模态缺失的主因。
- 线性等距前端（§2.2.23，默认 `frontend_proj_kind=mlp`）：共享冻结 W（WᵀW=I）在 1 步把 self image/text 提到 96.1%/73.8%、head cross own−other 提到 +0.0071；但 100 步后 self 保持 96.1%/74.8%，direct final own−other 转为 −0.0003、cross top1 仍 0%/4.9%。前端输入对齐不足以抵抗主训练目标/core。
- JEPA LN+L1 目标（§2.2.24，默认 `cosine`）：100 步总 loss 5.21、jepa 分项约 0.57；cross 0.0097/0.0084、direct G=4 28%/29%、own−other +0.0018，与 control 无实质差异；去掉尺度自由方向也没有改变跨模态身份。
- 去掉随机 f0 Gram/center 锚（100 步）：cross 0.0091/0.0072、direct G=4 25%/24%、own−other +0.0006；去掉锚没有改善对齐，direct own−other 反而低于 control；锚不是主因。
- 线性源 reader 诊断（§2.2.25，默认 `attention`）：`cross_txt_reader=linear` 把 `txt_from_img` 收窄为 masked mean(source)→单层线性→query；源路径对 token 置换不变且只经均值，存在不同 source 排列给出相同消息（`LinearSourceReader.lean` 已过）。100 步后训练轨迹与 control 几乎重合（`cross_txt` 5.41→4.40 vs 5.11→4.50），探针 cross 0.0093/0.0076、direct G=4 26%/27%、own−other +0.0013，与 control 无实质差异；reader 函数类不是跨模态身份的逃逸口。
- P1+P2 完成版（§2.2.26，默认关闭）：target-key 队列的投影均值中心化（去共模）+ 中心化投影上的 VICReg variance/covariance（队列行 detach、`scale=1`）。100 步后头空间不再塌缩：contrast 2.82（257 键 floor 5.55）、pos/neg logit 8.12/−1.31，中心化范数 2.23→4.39；但 pooled Z 探针仍不动（cross 0.0105/0.0051、direct G=4 25%/26%、own−other +0.0007），说明 2 层 MLP 头可非线性吸收配对匹配。step9 队列首次激活时 grad≈89.9（裁剪 1.0）、总 loss 10.48；下一步应把对比头限制为线性/恒等。
- 线性对比头（§2.2.27，默认 `mlp`）：共享无 bias 线性投影替换 MLP，使对比特征只能是 `Wz`；`LinearContrastHead.lean` 证明头只依赖投影、中心化不恢复核方向、存在不同 Z 给出相同头特征。100 步后线性头仍能实例可分（contrast 2.77、pos/neg 7.88/−0.86），但探针仅文本 cross R² 0.0115/top1 4.9%–5.8% 弱升，image cross 0.0108、direct G=4 30%/26%、own−other +0.0012；未过对齐门禁。MLP 的非线性吸收不是唯一原因，下一步只读梯度归因。
- 结论：当前 100 步/B=1/g=4 下，TGA、CPD/CPD-C、TMRD、共享头、EMA target-key、JEPA LN+L1、share_trunk=False、共享/等距前端、去掉随机 f0 锚、线性源 reader、中心化+anti 对比、线性对比头都没有把跨模态身份稳定写入共享 Z；默认均保持原行为，停止损失侧/目标/锚/前端/reader/头类型扫描、不扫权重/不延长。线性 reader 与 control 轨迹几乎重合，说明 reader 函数类不是逃逸口；中心化+anti 修复了头空间塌缩，线性头排除了“MLP 非线性吸收是唯一原因”，但 pooled Z 仍不对齐。只读梯度归因显示对比项对 shared core 的梯度是 jepa/recon/cross 的 20–130 倍，排除“权重太小/传不回 Z”；它优化的是任意可分的实例子空间，而非教师身份。下一步优先教师锚定的实例目标（教师特征作正/负 key）或 P0 单模态阶梯。详见 [实验报告](experiments/2026-12-10_tga-teacher-gram/README.md)。

### 9.4 2026-12-11 P0 冻结 SigLIP 基线：预算上限与池化瓶颈

- 同 manifest、冻结 SigLIP2 双塔 + 可训练投影头、100 步：b4/InfoNCE（400 样本、3 负样本）头为 3–6/32，低于 native zero-shot 6–8/32；b64/SigLIP（6400 样本、63 负样本）头为 9/32 i2t、8/32 t2i，仅比 native 高 1–3 个样本。该预算下冻结教师头能达到的上限约 9/32。
- 零样本池化对照（同一冻结特征、不训练）：native attention pooler 为 6–8/32，patch/token masked mean 只有 1–2/32，接近随机。
- 结论：JEPA 的 pooled Z 使用 token masked mean，其 1/32 与 token-mean 零样本同量级；**池化在对比/core 之前就丢掉了跨模态身份**。此前所有 mean-pooled 对比/蒸馏/reader 阴性结果不能否定 attention-pooled 或 token-level 方法。下一步实现 opt-in 样本级 attention-pooled 读出（P1 的 masked-mean / attention-pooled 选项），只用于样本级对比/探针，不接 decoder；需先补数学与 Lean。
- 2026-12-11 复核：两轮 attention-pooled 100 步（第二轮 init 0.1 + 独立组 lr×10）的 attention 归一化熵均约 0.9999，mean/model 探针逐项相同；新增的**头空间 holdout 检索**（直接用 ckpt 内的对比投影、不拟合）为 1/103，等于随机，说明训练中的 pos/neg 间隔只是对 400 个已见配对的记忆。代码定位到 C42/C43 教师蒸馏硬编码 mean 读出，attention query 从未收到稠密教师梯度；已把 C42/C43 改为复用 `sample_pooled`（mean 时逐位等价），并补 query 梯度 PSD 协方差推导与 Lean。100 步对照结果待记录；在读出可学被证实之前，不把"头空间可分"当作对齐证据。
- 2026-12-11 进一步：读出耦合 + 中心化残差权重 1.0 + 300 步（1200 样本）后 query 范数仍为 1.605（初始化 1.6），熵 0.9999；梯度 trace 显示中心化残差对 query 的梯度约 2.8e-3，但方向以逐样本噪声为主。把冻结教师图像 pooler 的 attention 权重（熵 0.819）直接作用在学生 Z token 上，cross/top1 与 mean 读出逐项相同——**缺的不是池化选择，而是学生 token 已丢失教师 token 几何**。因此新增 token 级教师锚定候选（§2.2.29）：固定共享投影把教师 token 投到共同 Z 空间，逐 token 余弦；数学上 token 匹配蕴含 pooled/检索几何继承教师，且构造性反塌缩。默认关闭，100 步验收中；它属于对齐机制而非主干结构改动。300 步的 direct own−other 从 +0.001 升到 +0.0116、头空间 margin +0.023，但 top1 仍 1–2%，说明对比训练在缓慢拉开边界却未形成可检索的配对身份。
- 2026-12-11 结论：token 锚定（loss 0.991→0.526）与共享教师 pooler 适配器（cos 0.82）都拟合成功，但跨模态检索仍随机。只读检查发现冻结教师的 **pre-MLP** 表示跨模态仅 0.39%/0.20%（512 候选，随机 0.2%），最终 pooler 为 3.7%/3.3%：**SigLIP2 的跨模态对齐完全在 pooler MLP/线性 head 之后，token/hidden 空间不对齐**。扰动界（Lean `inner_perturbation`）给出 \(\varepsilon<0.01\) 才能保住教师约 0.02 的 margin，而可学到的误差在 0.6 量级。因此当前冻结 token + 400–1200 配对预算下，所有“学习映射复现教师”的路线都不可行；唯一可行方向是直接接入教师 pooler 输出，或显著扩大配对数据。这是下一步架构决策点，不再增加同族蒸馏损失。
- 2026-12-11 架构决策：按用户选择接入**教师 pooler 全局 token**（§2.2.30）。\(g=\mathrm{LN}(R t_{\text{pooler}})\)，\(R\) 是固定共享 JL 投影；样本级 \(Z=[g;z_{\text{content}}]\)，\(g\) 只服务对比/探针，不进入 JEPA 预测、掩码重建或 reader source（防全图信息泄漏）。零样本 holdout 103 候选直接检索 **8.7%/3.9%**、own−other +0.0187、G=4 42%（随机 0.97%，教师上界 14.6%/10.7%），是首个不依赖训练的稳定对齐信号；512 候选 1.8%/1.2%，与 JL 失真一致。100 步共享线性头后 holdout **8.7%/12.6%、own−other +0.0709**；mean 内容 token 仍 1–2%。边界：对齐在样本级 Z 接口，内容 token 仍未对齐，encoder 本身未学会对齐。
- 2026-12-11 稳定性与 P3：`globaltok` 200 步训练健康（jepa 0.124→0.136、NP 0.507→0.309、contrast 在 257 键 floor 附近、无 NaN/OOM），global direct 与零样本相同，内容 token 仍 1–2%；训练后的线性头 top1 对步数敏感（100 步 8.7%/12.6%、200 步 3.9%/1.0%），因此可保证的指标是确定性 \(g\) 的 direct 检索。EMA cosine 调度（0.996→1.0，默认关闭，Lean `EmaCosineSchedule.lean`）100 步 A/B 中性（jepa 0.156 vs 0.141、内容几何无差异），不转默认。
- 2026-12-11 否定（§2.2.32）：跨模态全局预测（掩码内容池化 → 共享 predictor → 配对教师 \(g\)）100 步训练损失 0.989→0.178（cos≈0.82），但 predictor 输出的逐样本 std 只有 0.030/0.043，教师 \(g\) 为 0.640/0.431——余弦几乎全部是共模；pred 空间 holdout direct 1.0%/1.0%（随机），内容 token 的 cross R² 与 control/globaltok 无差异。该机制保持默认关闭且不扫权重；同时确定一条验收纪律：任何“学习映射复现教师”的方案必须先扣除共模再谈检索。
- 2026-12-11 P0 预算曲线：冻结 SigLIP 双塔 + 同一 768→256→256 头，在 400/1600/6400 次配对采样时 512 候选 holdout 检索为 0.59%/1.95%/4.30%（i2t）与 0.39%/1.17%/3.32%（t2i），native 零样本为 3.71%/3.32%。即 400 次采样的 JEPA 预算不足以让任何学习映射达到教师级检索，6400 次才追平；`control` 400 步（1600 次采样）内容 cross R² 0.0096→0.0111、检索仍 1%，训练健康但未对齐。后续对齐结论必须在 ≥6400 次采样处复测，不能再用 100 步阴性结果否定机制。

## 10. 后续范围

以下方向不属于第一阶段承诺：

- 音频、自然声、说话语音和动作的统一编码器；
- 任意通道集合、传感器缺失和通道热插拔；
- 多执行器、多实例动作 query；
- 跨回合长期记忆、情节记忆和学习式遗忘的具体结构；
- 显式多假设指代、分布 `q_T(S)` 与校准不确定性；
- 预定义实体 / 关系 / 事件图或快慢时间层级；
- 完整 LLaDA 文本解码、连续 Z Flow 文本生成及生成式重建目标的最终形态；
- 完整外部观测器、硬反馈和流式中途重规划闭环。

这些能力不应要求推翻共同的变长连续 Z 接口，但具体接入方式仍需单独设计、推导和验证。

## 11. 实施门禁与文档路由

修改模型结构、损失或采样过程前，仍须完成现行数学契约核对、必要推导、Lean 核心命题、小 batch / GPU / 恢复验证；否定结论不得绕过。Architecture 只在工作包或能力发生稳定变化时更新，不追加临时测试流水账。

| 需要的信息 | 去向 |
|---|---|
| 安装、快速开始、数据准备、预设与 checkpoint 操作 | [使用指南](docs/getting-started.md) |
| 当前公式、损失口径、默认开关、实现边界 | [现行数学契约](math/current-contract.md) |
| 现行机制的完整推导 | [math/active.md](math/active.md)，按 § 局部阅读 |
| 第一阶段的详细推导、Lean 清单与开放边界 | [DEV §2.2.16](math/dev.md#sec-2.2.16) |
| 其他候选理论与未启用方向 | [math/dev.md](math/dev.md) |
| 已否定或被替代的结论 | [math/archive.md](math/archive.md) |
| 原章节号与精确路由 | [全量章节索引](math/section-index.md) |
| Lean 定理、证明范围与构建方式 | [Lean 形式化说明](lean-math/README.md) |
| 主干选型的历史测算与条件性建议 | [主干选型](docs/backbone-selection.md) |
| 实际模型、训练、推理与测试实现 | `model/`、`training/`、`inference/`、`tests/` |
