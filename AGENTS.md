<!-- aoci:begin -->
## AOCI 仓库认知

AOCI 为本仓库维护一个稳定、可版本化、可增量更新的仓库级认知层，供模型跨任务复用对系统的理解。

`aoci.txt` 是面向模型的结构化认知索引。它以每个受管理文件、数据库表或其他受管理对象一条独立 Entry 的方式，用符号标签与 F/R/A/S 语义表达对象的核心职责、重要关系、对外契约，以及理解或修改系统时必须知道的非显然约束和设计决策。

Header、目录段和全部 Entry 共同组成完整仓库索引，可以覆盖前端、后端、配置、数据库结构及其他受管理内容。受管理内容发生变化时，通常只需维护受影响的认知条目，不需要重新生成整个索引。

AOCI 提供系统架构、对象职责、重要关系、对外契约和关键约束的高密度视图。

### 工作原理

AOCI 采用“模型生成、模型读取”的认知闭环。

Header、Entry 和 Curation 语义的创作只按当前机器签发的 Plan 与实时 Guide 执行；由 Host 模型基于当前绑定证据独立完成。

Entry 的语义必须来自模型对真实证据的理解。不得仅依据路径、文件名、扩展名、AST、符号列表、依赖扫描、正则、固定模板或规则引擎推导、预填、拼接或改写索引语义。

对 Fresh Bootstrap，只按当前机器签发的 Plan 和实时 Guide 执行。当它们要求创作时，Host 模型创作 Root、Meta、Tag 和 F/R/A/S，提供 authoring-run 声明，并把它绑定到 Plan、Evidence 与完整 Candidate。不得要求 AOCI 填写 `origin=host_model`、制造 Receipt 或把程序生成的 Framework 当作语义。本文件不自行重建 Onboarding 流程。内部批次不是用户决策；只有遇到既有批准边界或真实的安全、漂移、CAS、Recovery 条件才停止。

### 最小使用入口

- `aoci_rules`：取得当前AOCI版本的会话运行合同。
- `aoci_overview`：建立或恢复本仓库的完整认知。
- `aoci_maintain`：受管理对象达到最终稳定状态后检查认知是否需要维护。
- `aoci_update_entry`：提交与当前证据和源码摘要绑定的完整语义更新批次。
- `aoci_report`：仅当当前布局和工具状态支持时，在证据不足、无法可靠生成语义时登记待办，不猜写。

其他MCP工具、CLI命令、参数和专项流程，以当前工具说明、Guide和 `--help` 返回内容为准，不在本文件中重复完整手册。

本区块只规定仓库接入、认知使用和收尾原则。`aoci_rules` 承载当前会话合同，Guide实时输出承载当前Plan的执行顺序与停点，工具Schema、Spec和Validator承载机器结构与判据；Prompt、Description、README和静态文档不能覆盖这些机器事实。

### 建立、生成和恢复认知

1. 每个新的 Agent Run 开始时，应先判断：

   - 本仓库是否已经存在可用的完整AOCI索引；
   - 当前上下文中是否已有与本仓库根、当前索引版本和当前AOCI服务相匹配，并且模型仍可可靠使用的完整仓库认知。

2. 仓库已经存在可用的完整索引，但当前Run没有可靠完整认知时，先调用 `aoci_rules`，再调用 `aoci_overview`。

   完整认知仍可靠时直接复用。局部不确定本身不要求机械重读系统全貌。可靠认知建立后，默认以它作为仓库级系统上下文，只读取当前任务直接需要的源码、测试、配置与契约，只有某个缺失的具体事实可能改变回答或验证结论时才扩大证据范围；AOCI不能替代修改对象与验证行为所需的直接源码证据。

   本Run从已知Host上下文压缩恢复时（包括宿主注入的压缩摘要），必须把此前模型认知视为不可靠。压缩handoff不得保留或摘要正式Whole-Index，也不得保留或摘要任何Overview Header、Entry、Chunk、Challenge或Attestation正文；只能保留安全续接所需的receipt身份、未完成write或Recovery状态，以及立即重载指令。复制进handoff的Whole-Index语义或receipt不能证明恢复后模型的当前认知可靠。若当前上下文已无法可靠保留运行合同，先调用 `aoci_rules`。继续业务任务前，使用 `refresh_reasons=["context_compaction"]` 和新的 `refresh_event_id` 调用普通完整Whole-Index `aoci_overview`（不设置 `check_only` 或设为false）；不得使用 `check_only` 或认知probe。原样跟随每个 `next_cursor` 直到 `completed=true`，确认交付，并且只基于新交付正文提交一次Attestation。完成这次新的完整传输后，即使Attestation为partial或fail也消费该generation，并按既有合同继续source-bound任务，不再自动调用第二次Overview。若该请求返回 `delivery_mode=capacity_stop`，说明Whole-Index装不进本Host的上下文：不得重试或调小 `chunk_tokens`；该停止消费本generation，任务按source-bound继续，且不作无保留的完整系统认知声明。

   AOCI可以针对 `context_compaction`、项目 `cognition_refresh_threshold` 下的机器 `semantic_threshold` 或主要 `phase_transition` 提供checkpoint与认知状态事实。只需要这些紧凑事实时使用 `check_only=true`；这些事实只向Agent提供建议，不替模型决定是否需要系统全貌。

   Agent显式调用普通 `aoci_overview`（未设置 `check_only` 或为false）时，只要能形成一致的CognitionSet，AOCI必须完整交付请求scope。不得因为已有receipt、阈值未达到或没有待处理刷新原因而抑制正文；唯一例外是待处理压缩刷新的上述容量停止。正式认知Dirty或Stale时仍交付正文，但必须标记不可靠。存在未决恢复或无法形成一致snapshot时失败关闭，不返回混合正文。

   普通Overview返回 `continuation_required=true` 时，必须原样提交 `next_cursor` 并自动继续到 `completed=true`。不得询问用户、开始业务任务或给出阶段性系统结论。每块单独一次工具调用；不得在一个脚本里连取多块或合并其输出。缺块、重复、乱序、cursor失败、Index变化或`chunk_tokens`变化时停止本次认知链。Attestation完成前不得用Memory、源码、Spec、`aoci.txt`、历史会话、scope、search或Entry读取修补或补充Whole-Index认知。Challenge ordinal是正式Entry序列中的1-based位置；Header内容、注释、空行、Section/Overview/Chunk Marker、Receipt与Metadata均不计数，Chunk Receipt ordinal使用同一序列。Attestation必须原样回绑本次Challenge发布的当前`index_sha256`、`entry_sequence_sha256`与`entry_count`；旧Index、旧Entry序列、旧数量或旧Attestation均无效。完整链结束后只正式提交一次既有模型认知Attestation；同一响应只允许一次不改变语义答案的JSON Schema或字段格式修正。对象、Tag或F不匹配即失败且认知吸收不确定，不得语义重试或旁路补答。首次认知失败时还不得执行Root/Meta、Migration、全局布局或其他未重新绑定的系统级决策。上下文压缩刷新若传输完整、认知身份不变、治理对齐且没有Recovery或第三方冲突，即使Attestation为partial或fail也消耗该refresh generation，并继续原任务，不再自动重读Overview。`system_mastery_percent`只自评系统框架——架构、职责、强关系、稳定外部契约以及高熵安全和维护约束——不表示完整实现或运行实况知识；机器索引覆盖率必须分开。默认只向用户输出由本次真实覆盖率、Challenge、块数、Token和掌握度生成的规定成功或失败一句话。Host截断某一块时，用同一cursor重取一次并核对 `chunk_sha256`，服务端返回完全相同的字节。仍被截断才停止，提示用户把 `overview_delivery.chunk_tokens` 设置为更小的合法值后重新开始，不得自动修改。

   加法认知等级必须与严格证明字段分开解释。`delivery_verified`表示已加载Index且Host交付已确认，但完整认知验证仍未完成；应表达为“已加载且交付已验证”，不得描述为“没有认知”或“没有理解系统”。`cognition_verified`要求Attestation通过（Challenge至少80%的ordinal完全正确且对象身份至多失手一处），`cognition_governed`还要求治理对齐。通用完整读取失败句只用于真实交付故障。

   当Overview响应包含可选`cognition-state/v2`投影时，必须分别解释各维度。其Level止于`model_cognition_usable`；`strict_attestation_verified`、`governance_aligned`与`current_system_cognition_reliable`都是独立状态，绝不参与该Level。ordinal、对象身份、Tag或核心F不匹配可以导致严格Attestation失败，而模型认知仍然可用；不得仅凭这种不匹配就宣称模型没有理解系统。只有`current_system_cognition_reliable=true`允许无保留地声称当前完整系统认知可靠。投影缺失时继续使用上述Legacy解释。

   普通的只读审计、分析、检查、不修改代码或不提交、不push，不自动等于严格零写入，也不改变上述认知有效性判断。Codex Memory和历史Skill只能辅助恢复经验、用户偏好与调查方向，不能替代与当前仓库根、索引摘要、AOCI服务身份和认知范围匹配的当前认知收据；项目AGENTS和当前AOCI身份在AOCI状态上优先于历史Memory。

   只有用户明确禁止Ledger、元数据、`.aoci`运行资产及任何文件写入时，才按严格零写入处理。若必要的认知建立与该边界冲突，必须报告冲突并请求用户裁决或建议使用隔离副本，不得静默以Memory替代当前仓库认知。

3. 仓库没有可用的完整索引，或当前只有最小骨架、Header不完整、Entries未完成、必要Curation尚未裁决时，如果需要建立正式完整AOCI索引，先取得 `aoci_rules`，然后进入当前AOCI Guide。由Guide依据仓库真实状态决定下一阶段并完成必要安全步骤。

   `aoci_maintain` 不替代索引建立流程。

   不在本文件中自行重建或硬编码完整索引生成状态机。

4. 在长程任务中，模型负责保留当前认知收据并正确使用刷新门禁：

   - Host报告上下文压缩或模型已知系统全貌丢失时，执行上述强制 `context_compaction` 重载规则；AOCI不能自行推断Host事件；
   - 进入真正的主要阶段时声明 `phase_transition`，不得把函数、测试运行或小步骤当作阶段；
   - 在有用的稳定检查点通过 `check_only=true` 取得机器语义计数；
   - 除已知压缩的强制重载外，由Agent判断当前任务是否需要再次显式获取指定scope或完整Overview；
   - 在维护和对齐完成前，保留AOCI报告的Dirty或Stale可靠性状态。

### 任务收尾与认知维护

5. 纯只读问答、分析、版本核验，或没有产生受AOCI管理对象变化的任务，不需要调用维护工具。当前AOCI版本是任意`aoci_overview` check_only或`aoci_maintain`响应里的`cognition_receipt.mcp_service_version`；二进制路径是项目`.mcp.json`里的`command`，CLI不必在PATH上。

6. 发生受AOCI管理对象变化时，待其达到本次任务的最终稳定状态后，只调用一次 `aoci_maintain`。不要在每次中间修改后逐文件维护。

7. 若维护结果返回真实语义候选，Host 模型必须基于每个候选绑定的对象和必要证据，独立创作完整标签与F/R/A/S更新。通过 `aoci_update_entry` 一次提交当前机器签发批次的完整候选集合，同时原样保留每项 `source_sha256`、`candidate_id` 与对应domain批次身份。`max_entries`只限制单次请求和原子事务，不限制logical plan、Whole-Index或Managed Scope。`remaining`非零时，在当前批次成功Apply后重新调用Maintain并从新preimage继续；绝不能为满足transport上限缩减Index覆盖或自行截取返回批次。

   没有足够证据且当前布局支持 `aoci_report` 时，使用它而不猜测、套用模板或为消除待办而生成缺乏证据的认知。

8. 必须遵守工具返回的结构化状态和安全边界：

   - `repair_required`：只修复明确命中的候选，再重新提交当前机器签发的完整批次；
   - `stopped`：结束当前写入尝试并检查 `failed_step`、错误、正式写入证据与Recovery。auto模式下，已证明零写入则记录closure并重新Plan；完整Intent和可证明postimage则Resume；策略要求Rollback且preimage可证明则精确恢复后重新Plan。只有证据不足、第三方正式字节冲突、需要审批或外部动作，或命中其他真实安全边界时，才停止整个用户任务；
   - 冲突、审批、人工裁决、权限和安全信号不得忽略；
   - 已经对齐后不得重复维护或重复写入；`refresh_ready_for_overview` 是checkpoint事实，由Agent决定是否为下一阶段请求普通完整Overview。

   维护完成后如果又修改了任何受管理对象，之前的维护结果失效，应在新的最终稳定状态重新完成收尾。

9. 用户只限制业务文件范围，但没有明确禁止仓库托管资产时，AOCI托管资产可以在收尾阶段为保持认知一致而更新，并应在审计和提交中与业务文件区分。

   用户明确禁止修改 `aoci.txt`、`.aoci`、元数据或任何额外文件时，以用户限制为准，不得写入，并如实报告剩余不一致。

### 专项流程

初始化、完整索引生成、Header生成、Entries生成、数据库结构索引、Curation、人工评审和故障恢复，只按当前AOCI Guide或工具在对应阶段返回的指令、命令和安全停点执行。

不预加载、不猜测，也不自行重建这些专项流程。平台调用方式、请求格式、批次上限、审批规则、索引格式细节和恢复步骤由对应Guide、工具说明、模型Prompt和CLI帮助按需提供。
<!-- aoci:end -->

## 架构现状与前瞻以 Architecture.md 为锚点

[Architecture.md](Architecture.md) 是模型架构前瞻与当前实际实现的首要锚点，用于让 Agent 在进入任务时快速理解“现在是什么状态、未来要往哪里走”。

- 涉及模型整体架构、模块职责、模态接入、训练 / 推理流程或后续演进的任务，先读 `Architecture.md` 的现状与路线图部分，再按需读取直接相关源码和数学契约；不要只凭历史会话或旧文档判断当前架构。
- `Architecture.md` 只记录高层架构事实：设计目标与原则、模态 / 模块职责、关键信息流、当前阶段与工作包状态、主要取舍、实验路线和文档路由。**不要记录过细的具体实现**，例如字段名、函数 / 类名、张量形状、逐行接入点、逐项测试或命令、具体 bug 修复流水账、大段公式、Lean 定理清单和逐步推导。
- 上述细节按归属留在 `model/`、`training/`、`tests/`、`math/current-contract.md`、`math/active.md`、`math/dev.md` 或 `lean-math/`；`Architecture.md` 只提供稳定链接和必要的边界说明，不复制第二份实现手册或数学全稿。
- `Architecture.md` 必须明确区分“已经实现并验证”“部分实现”“设计中 / 待验证”和“未来方向”，不得把前瞻设计、计划或实验性分支描述成已落地能力。状态只维护到工作包 / 能力级别，不记录容易过期的测试数量、临时进度和一次性实验日志。
- 架构发生变化并达到本次任务的最终稳定状态后，同步更新 `Architecture.md` 中的当前实现状态、关键接口 / 约束、未完成工作和下一步目标；若同时改变数学公式、损失口径或模型契约，仍须按下文规则更新 `math/current-contract.md`、对应分册及索引。
- `Architecture.md` 不替代数学推导、Lean 证明和现行数学契约，也不覆盖源码与配置中的实际默认值。发现文档与实现不一致时，先核实并修正，不允许让文档或代码静默沿用错误描述。

## 数学文档分层与按需阅读

数学文档采用“现行契约 + 现行推导 + DEV/archive 分流”的结构，避免每次任务都加载完整历史推导：

1. [math.md](math.md)：**轻量导航页**，只维护文件入口和常用任务路由，不复制完整推导。
2. [math/current-contract.md](math/current-contract.md)：**修改模型前的默认数学入口**，记录当前仍在执行路径上的公式、损失口径、开关、小 batch 边界和证明限制。
3. [math/active.md](math/active.md)：现行机制的完整推导与诊断；[math/dev.md](math/dev.md)：**数学 DEV 分支**，收纳仍有使用可能、尚未证伪、待实现/待证/待实验的候选理论；[math/archive.md](math/archive.md)：只收纳已否定、违反硬约束、明确排除、被替代或纯历史实现记录；[math/section-index.md](math/section-index.md)：按原 § 编号定位具体章节的全量路由。

阅读与维护规则：

- 局部修改先读 `current-contract.md` 和直接相关源码；只有需要核对某条命题的前提、完整推导或 Lean 边界时，才按 § 编号局部读取 `active.md`，**不得默认通读全册**。
- `dev.md` 是候选理论与开放问题的工作分支，**不是已验证方案清单，也不得直接作为当前实现、默认配置或收敛保证的依据**。从 DEV 采纳任何机制前，必须核对当前源码与配置，完成前提审查、数学推导、核心 Lean 命题及必要的小 batch/GPU/实验验证；实际启用后迁入 `active.md`，更新 `current-contract.md` 和章节索引。
- `archive.md` 只保存无继续使用依据、已否定、硬约束禁止、明确排除、被替代或纯历史记录。暂时默认关闭、暂时移除或尚未实现本身不是进入 archive 的理由；只要仍有合理使用可能、开放前提或待验证构造，就应留在 `dev.md`。重新研究 archive 方向需要新的证据或新的数学提案。
- 原章节号 `§x.y` 保持不变，作为代码注释和历史讨论的稳定定位符。新增链接使用 `active.md`、`dev.md` 或 `archive.md` 的 `#sec-x.y` 锚点；不得再使用易漂移的 `math.md#L行号`。
- 机制移除、默认关闭或转为备选时，在最终稳定状态按其结论迁入 `dev.md` 或 `archive.md`；后续启用或否定时再次迁移。同一推导只在一个主分册维护，主索引不保留重复正文。父节与子节状态不同可标为“混合”，但不得复制整段正文到多个分册。
- 实际默认值以 `model/config.py`、preset、训练入口和运行配置为准。数学摘要与源码冲突时，先核实并修正文档，不允许让代码静默沿用错误公式。

## 模型修改必须以现行数学契约为准

任何对模型结构、损失函数、表征空间或推理 / 采样过程的修改，必须先对照 [math/current-contract.md](math/current-contract.md)，再按其中的 § 路由阅读 [math/active.md](math/active.md) 的对应推导（§0 符号表、§2 编码、§3 对齐与推理、§4 解码、§5 自反馈修正），说明改动对应哪条公式或命题、是否仍满足其前提（如 Z 保持连续、不引入语义量化瓶颈、反塌缩约束等）。若推导本身需要变更，应同步更新对应分册、`current-contract.md` 与 `math.md` 状态索引，不允许代码与数学文档脱节。

## 模型改进必须先数学推导并用 Lean 形式化验证

对模型的**任何改进**（结构、损失、表征、训练 / 推理 / 采样过程、正则项、优化目标等），在落地到代码之前，必须先通过下列门禁，缺一不可：

1. **先数学推导，再写代码**：在 [math/active.md](math/active.md) 中给出该改进对应的完整推导（未启用的备选探索可先放 `math/archive.md`，但不得据此落地）——它引入或修改了哪条命题、前提是否仍然成立（如 $Z$ 保持连续、不引入语义量化瓶颈、反塌缩约束等）、结论与边界条件是什么。推导若变更了既有命题，必须同步更新对应分册、`math/current-contract.md` 与 `math.md` 索引，不允许代码与数学文档脱节。
2. **用 Lean 形式化验证核心命题**：推导完成后，必须用 Lean 对关键命题（结论、核心引理、边界 / 极端情形）做形式化验证。**只有 Lean 证明通过，才允许进入实现阶段**；证明文件应随方案一起提交存档，作为该改进可被信任的凭据。
3. **否定结论即停止改进**：若 Lean 验证得出否定结果——命题不成立、反例存在、前提被破坏、或改进的收益为负 / 不显著——则**不得**实施该改进，应回到推导阶段重新寻找方案，严禁绕过证明或凭经验强行落地。
4. **推导中主动寻找更优方案**：推导过程中必须有意识地比较已知或文献中的等价 / 更优构造（更简洁、更稳定、显存与算力代价更低、更易横向扩展），不得只固守最初设想；若存在更优方案，应明确说明取舍理由后再做选择。
5. **最终方案必须 GPU 友善**：所有被采纳的最终方案，在小 / 中 / 大三档下都必须具备可实现的高效算子路径——优先走 `torch.nn.functional.scaled_dot_product_attention`（GPU 自动 FlashAttention / Memory-Efficient Attention）、`torch.compile`、bf16/AMP、梯度检查点等成熟 GPU 路径；存在无法在 GPU 上高效运行（无融合 kernel、串行瓶颈、不可向量化、过度同步等）的方案，**不得作为最终方案**，除非它仅用于第 1 档 CPU 冒烟并明确隔离在 dev 目录。

## 小 batch 优先：机器人在线持续训练与云端冷启动分工

训练参数与损失设计必须优先满足**机器人在线持续训练**，不能把云端大 batch 当作算法正确性或稳定性的前提。

1. **必须支持单样本前向，而非禁止更大的 microbatch**：机器人单路在线、显存或延迟受限时默认 microbatch `B=1`，并允许累积 `g` 个 microbatch 后执行一次 optimizer step；当前默认 `grad_accum=4`，该默认配置的显存峰值由 `B=1` 决定。若天然存在多路样本、短时轨迹或 replay 样本，且显存、更新延迟与样本独立性允许，可显式使用 `B>1`（如 2、4），也可相应调整 `g`，不必人为拆成单样本微批；数据逐个到达时不应为凑 batch 引入额外等待和数据陈旧度。连续轨迹或相邻帧的相关性会降低有效独立样本量，不能把 `B` 直接当作独立样本数。`g=1` 是允许实验的严格单样本更新，但不要求所有 batch 统计在该设置下可估计，也不得宣称它已经验证稳定。
2. **云端只负责冷启动**：可以增大 microbatch、梯度累积、数据规模与模型规模以加快预训练；云端配方必须通过同一模型定义、同一损失和同一配置字段与机器人配方衔接，不得形成只有大 batch 才能运行的独立实现。有效 batch 为 `B·g·world_size`；改变 `B` 或 `g` 时必须重新核对学习率、梯度噪声、更新延迟与窗口统计，当前学习率不自动按有效 batch 缩放。`B>1` 与 `B=1` 的等样本量累积不严格等价，因为窗口历史 detach，且各 microbatch 看到的是当时的部分窗口。
3. **统计量必须声明可估计边界**：依赖样本离散度的项（方差、协方差、谱势、峰度、样本间均匀性等）在有效样本数不足时必须有明确旁路、无偏 / 低偏差替代或跨 step 记忆；不得把 `n=1` 时人为计算出的常数或除零结果当作有效反塌缩信号。跨 microbatch 窗口的统计口径必须与 optimizer step、梯度累积和 resume 语义一致。
4. **小 batch 更新稳定性优先靠结构与优化器**：默认使用全局梯度裁剪（当前 `max_grad_norm=1.0`），并优先检查归一化、损失尺度、学习率、EMA 与梯度噪声。不得仅以“增大 batch / 梯度累积”作为修复失败的唯一手段；增大有效 batch 只能降低噪声，不能替代对伪统计量、异常梯度和课程 / 调度错误的修复。
5. **持续训练不得依赖全量数据**：必须支持从 checkpoint 增量更新；归一化统计、M̄、优化器状态、课程 / 调度进度与随机数状态应按需要保存和恢复。数据分布漂移下不得让长期记忆永久掩盖当前塌缩，也不得引入语义量化瓶颈或破坏 `Z` 的连续性。
6. **验收必须覆盖 `B=1`**：至少验证 `g=4` 的单样本微批累积训练可前向、反向、更新、保存 / 恢复且损失与梯度有限；涉及严格单样本更新的改动还必须单独验证 `g=1` 及其损失旁路。云端大 batch 冒烟不能替代这两项验证。

## 模型规模与可扩展性规则

构建或修改模型时必须显式考虑**参数可扩展性**：同一套模型定义与训练入口应能仅靠配置在下列三档之间伸缩，不得为某一档分叉实现。

1. **小规模（CPU 冒烟）**：≤10M 参数（现有 `tiny` ≈0.87M、`small` ≈5.7M），能在 CPU 上几分钟内跑完。目标是验证 `math/current-contract.md` 与 `math/active.md` 中算法的正确性（损失下降、潜空间不塌缩、收敛 / 不动点等性质成立），不追求效果。
2. **中型（GPU + 真实数据）**：0.3B–7B 参数，在 GPU 上接入真实数据，快速验证 scale 后的规模化收益。此档必须优先借鉴并接入行业已验证的成熟模块（HuggingFace transformers、Mamba、FlashAttention、LLaDA 等），并支持 bf16/AMP、梯度检查点、`torch.compile` 等扩展手段；新增组件若只能在 GPU 上运行，必须放进 `pyproject.toml` 的可选 extra，保证第 1 档仍可纯 CPU 运行。
3. **大规模（scaling 极限）**：同时扩大数据规模与模型规模，验证规模扩大后的收益与极限（是否仍符合 scaling law、是否出现收益拐点）。

要求：

- 新增或修改任何结构时，必须同时说明它在三档下的参数量、显存与算力代价，以及如何通过配置切换。
- 新增预设（如 `0.3b` / `1b` / `7b`）应与现有 `PRESETS` 同构，只调超参，不改调用约定。
- 优先选择「能横向加宽 / 加深」的成熟实现；一次性原型代码不得直接当作大规模方案。

## 模型架构设计的小批量与增量训练约束

GPU 算力有限是本仓库的硬约束。所有模型架构设计方案（结构、损失、训练 / 推理 / 采样流程、正则项、优化目标等）在落地前必须显式评估并满足**小 batch 友善**（small-batch friendly），不得假设可以通过堆大 batch 来掩盖训练不稳定或收敛问题。这同时也是未来支持**增量式累积训练**（incremental / cumulative training）的路径基础。

要求：

1. **小 batch 下必须可稳定收敛**：架构与损失在 batch size 较小时（至少覆盖机器人底线 microbatch `B=1`，并验证 `B=2/4` 等允许放宽的路径）不得出现明显的训练不稳定、梯度方差爆炸或收敛失败；梯度累积扩大有效 batch，`B>1` 时单步前向资源随实际 microbatch 核算，不得仍按 `B=1` 宣称显存峰值。若某设计依赖大批量统计量（如 BatchNorm 全局统计、跨样本对比学习的大批量负样本、大批量才能稳定的温度 / 归一化调度等），必须提供小 batch 下的等价或替代路径（如 GroupNorm / LayerNorm、跨 step 累积的负样本队列 / 动量编码器、梯度累积等），并在 [math/active.md](math/active.md) 中说明其数学等价性或近似边界。
2. **不得把「增大 batch」作为唯一解决方案**：当小 batch 下出现问题时，必须优先从结构 / 损失 / 归一化 / 优化器角度修正，而不是仅靠调大 batch size 绕过；调大 batch 只能作为额外收益，不能作为正确性前提。
3. **为增量累积训练预留路径**：设计应天然支持在已有 checkpoint 上用新数据继续增量训练，而不要求从头重训。这意味着：
   - 归一化统计、位置编码、词典 / 词表等状态应可随增量数据平滑扩展或保持向后兼容；
   - 损失与优化目标在数据分布漂移下不应灾难性遗忘（必要时显式考虑正则 / 回放机制，但不得引入与 [现行数学契约](math/current-contract.md) 冲突的语义量化瓶颈或破坏 $Z$ 连续性）；
   - 任何「全量一次性」假设（如必须在单次训练中见到全部数据才能正确估计的统计量）必须在方案中显式标注，并给出对应的增量替代方案。
4. **算力代价透明且以小 batch 为基准**：每个架构方案必须说明在目标小 batch size 下的单步显存与算力（FLOPs / step），以及梯度累积步数对有效 batch 的影响；不得只报告大批量下的数字。
5. **与既有门禁联动**：小 batch 友善性与增量训练路径属于上述「先数学推导 + Lean 形式化验证 + GPU 友善」门禁的一部分——推导中需论证小 batch 下的收敛 / 稳定性命题，Lean 验证其核心结论，GPU 友善性需覆盖小 batch 算子路径（避免只在大 batch 下才触发的融合 kernel 优势被误报为通用收益）。

## 模块选型与代码组织

- **优先使用现成模块**：能由行业已验证、维护良好的成熟库（HuggingFace `transformers`、`torch.nn.functional.scaled_dot_product_attention`（GPU 上自动走 FlashAttention / Memory-Efficient Attention）、Mamba、LLaDA、`torch.compile` 等）完成的功能，不自己重写一次性原型。仅当现成模块无法满足 [现行数学契约](math/current-contract.md)（$Z$ 保持连续、反塌缩、对角线 SSM 谱夹层等）时才自研，并在代码注释中标明与 `math/active.md` 公式或 `math.md` § 路由的对应关系。
- **dev 冒烟代码与 GPU production 代码分开存放**：CPU 冒烟、正确性验证等 dev 代码放到独立目录 `dev/`，不混入 `model/`、`training/`、`inference/` 等生产模块；生产路径只保留小 / 中 / 大三档共用的正式实现，GPU-only 组件按第 1 条规则放入 `pyproject.toml` 可选 extra。

## dev/ 目录通用化约束

`dev/` 的膨胀主要来自一次性分析脚本——特别是分析参数矩阵的脚本，模型结构 / cfg 一变化就失效，留下大量不可复用的残骸。为遏制这种漂移，`dev/` 只允许存放**通用分析 / 诊断 / 冒烟 / 启动工具**，它们必须能在模型变化后继续使用：通过命令行参数或环境变量接收分析对象（ckpt 路径、run 目录、events 文件、manifest 等），不把特定 run、特定模型版本或特定权重配方焊死在脚本里。每一次针对特定模型的具体分析，都通过**给通用脚本传参**完成，而不是为该次分析新建一个脚本。

具体要求：

1. **一次性分析不入 `dev/`，直接删除**：针对某个特定 run、某个特定模型版本（如 `v2_3000`、`fix2b`、`attn_pool`、`scratch_pairalign` 等）的一次性归因 / 对比 / 确认脚本，不得放入 `dev/`，也不另建 `archive/` 存根——直接删除（git 历史保留可追溯），或直接用现有通用脚本传参完成。判定标准：脚本里出现具体 run 名、具体 ckpt 文件名、具体远程路径作为**默认值或硬编码**，即视为一次性。
2. **分析对象必须参数化，不得写死默认 run**：ckpt 路径、events / logdir、manifest、目标 step 等必须通过 `argparse` / `sys.argv` / 环境变量传入，且**不得提供指向某个特定 run 的默认值**（无参数时应报错退出并打印 usage，而不是悄悄分析某个旧 run）。模型相关配置（preset、dim、各项 loss 权重）应从 ckpt 的 cfg 读取，或作为参数显式传入，不得在脚本内硬编码一套配方。
3. **优先复用 `dev/common/`，不得内联复制**：`dev/common/`（`ckpt.py` / `stats.py` / `probe.py` / `escape.py`）是通用原语库，新诊断脚本应 `import` 使用而非把函数抄一份进来。发现脚本内联了 `common` 已有的实现时，必须改为引用共享库，消除重复。
4. **模型一变就失效 = 坏味道**：若一个脚本在模型参数矩阵、cfg 字段或层命名变化后无法运行（例如写死 `dim=768`、写死某层 `state_dict` key、写死某个 run 的采样 step 边界、写死某套 loss 权重字典），说明它不是通用工具——要么改造为参数化后留在 `dev/`，要么直接删除。
5. **启动脚本模板化**：`dev/*.sh` 只保留通用启动模板（如 `launch_train.sh`），通过环境变量拼装训练命令；绑定特定实验名 / 特定配方的启动脚本（默认 LOGDIR/SAVE 指向某个具体 run）直接删除。
6. **直接删除，引用须同步**：一次性 / 特征绑定脚本直接从仓库删除，不保留 `archive/` 副本（git 历史仍可追溯）。删除前若 `math.md`、README 或其它文档把该脚本作为证据引用，必须同步移除或改写这些引用——**不得保留指向已删除脚本的失效链接**，保持文档与代码不脱节（与「模型修改必须以现行数学契约为准」同一条纪律）。

> 维护节奏：`dev/` 只增不减是反模式。每次模型结构或 cfg 发生变化后，应巡检 `dev/`，把因变化而失效的脚本按上述规则改造或删除，保持 `dev/` 始终是一套可对任意当前模型执行的通用工具箱。

## 远程 AutoDL 当前实例入口

- 当前实例的 SSH 主机、端口、用户、密钥路径、远程仓库和数据目录只维护在本地 `.env.autodl`；公开字段模板是 `.env.autodl.example`。该私密文件已被 `.gitignore` 忽略，不得提交或复制到 README、数学文档、测试、日志、提交信息及其他跟踪文件。
- Agent 需要 SSH / SCP / rsync / 远程训练或诊断时，先读取并在 shell 中 `source .env.autodl`（不要把真实值回显到对话或日志），再使用 `SSH_HOST`、`SSH_PORT`、`SSH_USER`、`SSH_KEY`、`REMOTE_REPO`、`REMOTE_PYTHON`、`TB_LOGS_DIR` 等变量。文件缺失时，从模板创建并请用户提供当前 AutoDL 控制台入口，不得直接沿用历史 spec、会话记录或记忆中的旧连接串。
- 更换租用实例后只更新 `.env.autodl`；历史记录里的主机和端口可能已经失效。具体 run 名、日志名和 checkpoint 名仍是任务参数，不固化为当前实例入口的默认值。远程 GPU 型号、磁盘容量、数据挂载和训练进程状态必须以当次实测为准，不能沿用旧机器事实。
