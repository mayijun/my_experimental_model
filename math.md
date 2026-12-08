# 数学文档索引

> 本页只负责导航，不保存推导。**修改模型前默认阅读 [现行数学契约](math/current-contract.md)**；只有需要完整公式、实验诊断或证明前提时，才按章节进入现行推导。DEV 候选理论与已否定的 archive 理论分开管理，二者都不是当前代码依据。

## 文档入口

| 文件 | 阅读时机 |
|---|---
| [Architecture.md](Architecture.md) | 先了解架构现状、目标形态、工作包状态与演进路线；不承载详细公式和实现手册 |
| [现行数学契约](math/current-contract.md) | **默认入口**：当前公式、损失口径、开关、小 batch 边界、证明限制和文档维护流程 |
| [现行完整推导](math/active.md) | 修改具体机制时按 § 局部检索；包含仍在执行路径上的详细推导和诊断，不必通读 |
| [DEV 数学分支](math/dev.md) | **仍有使用可能**：候选构造、未启用/暂时移除但未被证伪的方案、开放问题、待证或待实验理论；不是当前实现依据 |
| [archive 数学理论](math/archive.md) | **无继续使用依据或已明确否定**：反例、硬约束禁止、已排除方向、被替代结论及纯历史实现记录 |
| [全量章节路由](math/section-index.md) | 按原 § 编号查找章节及其现行 / DEV / archive 状态；需要精确定位时再读 |
| [Lean 形式化说明](lean-math/README.md) | 定理清单、构建方式、证明范围与已知缺口；全量对照见 [§1.0](math/active.md#sec-1.0) |

## 常用章节

| 任务 | 入口 |
|---|---
| 符号与源码映射 | [§0](math/active.md#sec-0) |
| JEPA / 掩码 / EMA / 独立长度与有效目标归一化 | [§2.2.1](math/active.md#sec-2.2.1)–[§2.2.4](math/active.md#sec-2.2.4)、[§2.2.17](math/active.md#sec-2.2.17) |
| 潜空间维度与规模选型 | [§2.2.7](math/active.md#sec-2.2.7) |
| 读出塌缩、逃逸与归一化 | [§2.2.8](math/active.md#sec-2.2.8) |
| 谱势反塌缩及精简 | [§2.2.10](math/active.md#sec-2.2.10) |
| M̄ 的 Chan 合并、聚合量梯度局部性与标量 DS 边界 | [§2.2.14.3](math/active.md#sec-2.2.14.3)、[§2.2.14.9](math/dev.md#sec-2.2.14.9) |
| 高阶矩与小 batch 记忆重构 | [§2.2.14.8](math/active.md#sec-2.2.14.8)、[§2.2.14.16](math/active.md#sec-2.2.14.16) |
| M̄ 多空间统一 / 位置条件与层级下放（DEV） | [§2.2.14.17](math/dev.md#sec-2.2.14.17)、[§2.2.14.18](math/dev.md#sec-2.2.14.18) |
| Encoder pad 不变、变长 target-query / 空 source：反例与条件性证明 | [§2.2.14.22](math/dev.md#sec-2.2.14.22) |
| Flow t / score σ 条件解耦与 checkpoint 迁移 | [§2.2.14.23](math/dev.md#sec-2.2.14.23)、[§2.2.9](math/active.md#sec-2.2.9) |
| 严格 B=1 输入锚 / 时间差分与 noisy score 否定边界 | [§2.2.14.24](math/dev.md#sec-2.2.14.24)、[§2.2.14.24-N](math/archive.md#sec-2.2.14.24-n) |
| 共享 / 私有分解、“厚模态接口 + 统一 Z 上的共享核心”与默认去池化候选（DEV） | [§2.12.5–§2.12.7](math/dev.md#sec-2.12.7) |
| 非对称共享 Z：无泄漏跨模态读取、Flow 条件与解码边界 | [§2.2.16](math/dev.md#sec-2.2.16)、[§2.2.17](math/active.md#sec-2.2.17) |
| 逐 token / 序列内居中冻结锚、能量门控 PR、锚谱插值、弱方向、中间层余弦、SSM 共模插值、context→target 直接余弦、masked-context 重建、图文居中 anchor 余弦、白化 anchor 残差、前端冻结、高秩 pooled PC、SigLIP 高秩组合、CE margin、短程交替、token-set、zero-utility、Flickr-only 数据域、CE 校准、原生 pooler、逐 token hidden 蒸馏与 decoder-valid、教师关系 memory、性能诊断、跨模态 ridge、文本读出协议与 cross-pred masked-L1（C6/C9–C22/C24–C48/C51–C56/C59–C69/C71–C74 均未转默认，C75 已接线但默认 `cosine`、J1a 100 步未通过跨窗口配对验收；C70 默认 `legacy`、`ctx/alternate` 百步未通过；C66 Q 支路 100 步未通过跨窗口验收、不扫参，C57a/b 未转默认（online-only 仅有有限 ridge 可读性，直接配对未改善）；C7/C8 DEV；C23 未启用；C49/C50 为 ACTIVE 实现/归因更正） | [§2.2.16 C6](math/dev.md#sec-2.2.16-c6)、[C7](math/dev.md#sec-2.2.16-c7)、[C8](math/dev.md#sec-2.2.16-c8)、[C9](math/dev.md#sec-2.2.16-c9)、[C10](math/dev.md#sec-2.2.16-c10)、[C11](math/dev.md#sec-2.2.16-c11)、[C12](math/dev.md#sec-2.2.16-c12)、[C13](math/dev.md#sec-2.2.16-c13)、[C14](math/dev.md#sec-2.2.16-c14)、[C15](math/dev.md#sec-2.2.16-c15)、[C16](math/dev.md#sec-2.2.16-c16)、[C17](math/dev.md#sec-2.2.16-c17)、[C18](math/dev.md#sec-2.2.16-c18)、[C19](math/dev.md#sec-2.2.16-c19)、[C20](math/dev.md#sec-2.2.16-c20)、[C21](math/dev.md#sec-2.2.16-c21)、[C22](math/dev.md#sec-2.2.16-c22)、[C24](math/dev.md#sec-2.2.16-c24)、[C25](math/dev.md#sec-2.2.16-c25)、[C26](math/dev.md#sec-2.2.16-c26)、[C27](math/dev.md#sec-2.2.16-c27)、[C28](math/dev.md#sec-2.2.16-c28)、[C29–C35](math/dev.md#sec-2.2.16-c34)、[C36](math/dev.md#sec-2.2.16-c36)、[C42](math/dev.md#sec-2.2.16-c42)、[C43](math/dev.md#sec-2.2.16-c43)、[C44](math/dev.md#sec-2.2.16-c44)、[C45](math/dev.md#sec-2.2.16-c45)、[C46](math/dev.md#sec-2.2.16-c46)、[C47](math/dev.md#sec-2.2.16-c47)、[C48](math/dev.md#sec-2.2.16-c48)、[C51](math/dev.md#sec-2.2.16-c51)、[C52](math/dev.md#sec-2.2.16-c52)、[C54](math/dev.md#sec-2.2.16-c54)、[C55](math/dev.md#sec-2.2.16-c55)、[C56](math/dev.md#sec-2.2.16-c56)、[C57](math/dev.md#sec-2.2.16-c57)、[C59–C60](math/dev.md#sec-2.2.16-c59)、[C63–C64/C67](math/dev.md#sec-2.2.16-c63)、[C68](math/dev.md#sec-2.2.16-c68)、[C69](math/dev.md#sec-2.2.16-c69)、[C70](math/dev.md#sec-2.2.16-c70)、[C71](math/dev.md#sec-2.2.16-c71)、[C72](math/dev.md#sec-2.2.16-c72)、[C73](math/dev.md#sec-2.2.16-c73)、[C74](math/dev.md#sec-2.2.16-c74)、[C75](math/dev.md#sec-2.2.16-c75)、[C83 J1b 严格配对](experiments/2026-12-08_c83-c75-j1b-rng-paired-final/README.md)、[C61–C62/C65](math/dev.md#sec-2.2.16-c65)、[C66](math/dev.md#sec-2.2.16-c66)；C37–C41 结论见 [实验记录](experiments/) 与 [C42 报告](experiments/2026-12-07_c42-native-pool/README.md) |
| frontend 居中锚能量归一化残差（C78 DEV，默认 0；百步部分几何改善、配对未通过） | [§2.2.16 C78](math/dev.md#sec-2.2.16-c78)：复用 C8 有限代数，作用于 `frontend.norm`；未阻止早期骤降，最终 Z rank99=7、pooled=1/32，不证明创造锚外方向、稳定高秩或对齐 |
| occurrence/chain 区域目标 JEPA + 图像区域 mask（C92，默认0） | [§2.2.16 C92](math/dev.md#sec-2.2.16-c92)：phrase-only source、区域 mask 图像 query、EMA chain 均值目标、group 等权与空集旁路；Lean 有限代数已过，真实数据2步预检过，100步训练/held-out 待验收；不证明语义对应或收益 |
| 全 other-span 上下文非劣与同义控制（C89） | [§2.2.16 C89](math/dev.md#sec-2.2.16-c89)：skip192/256 上两 arm 均未通过上下文非劣，mask 后 donor 身份增量近零且窗口反向；严格同义仅5个 supported queries，不能作稳定同义结论；不证明完全上下文依赖，硬负例需独立标签和固定 K=7/15 |
| 跨 seed 逐 query 稳定性与独立 seed43 region 复核（C90/C88/C86） | [§2.2.16 C90](math/dev.md#sec-2.2.16-c90)：同107条 AB query 的绝对 MRR 跨 seed Spearman≈0.413，但 identity−donor 效应≈−0.026；留一图合并仍正、候选规模贡献随 seed 反向，合并 CI 正不等于身份效应稳定。C88 仅 AB 小池有限复现、全 phrase CI 跨0、pooled≤2/32；不实现区域损失 |
| 独立 seed43 复核与 occurrence 修正的 region 评价（C88/C86） | [§2.2.16 C88](math/dev.md#sec-2.2.16-c88)：seed43/new-init 仅 AB 小池107条合并 top1/MRR 为正、3/3窗口同向，全 phrase292条 CI 跨0、pooled≤2/32；不是普遍语义/pooled 对齐或训练收益，不实现区域损失。C86 为同 seed 两变体；C84 chain-last 旧数字已勘误 |
| occurrence 修正、第二变体/第三窗口与 target/other 平衡（C86） | [§2.2.16 C86](math/dev.md#sec-2.2.16-c86)：同 seed GELU/LIF 两 arm 的 AB 小池合并 top1/MRR 均为正、3/3窗口方向一致；严格层与连续残余不稳，非独立 seed/完整 grounding；C84 chain-last 数字已勘误 |
| 平衡跨图区域—短语评价与第二窗口（C84，历史） | [§2.2.16 C84](math/dev.md#sec-2.2.16-c84)：旧 chain-last 元数据已由 C86 勘误，旧表仅存档，不作为最终 occurrence-correct 依据 |
| 跨图区域—短语 chain 级检索（C82） | [§2.2.16 C82](math/dev.md#sec-2.2.16-c82)：学生无 phrase 身份优势，native 仅有限弱信号；不实现区域训练目标 |
| LIF 文本 offdiag 稳定性与 reader-aligned \(C_{IT}\) 只读预测（C81） | [§2.2.16 C81](math/dev.md#sec-2.2.16-c81)：offdiag 相对均值稳定但长度外增量有限；C_IT 泛化/最近邻失败且消息能量弱；不接入训练 |
| 低维二阶统计的掩码预测（C80 DEV，默认 0） | [§2.2.16 C80](math/dev.md#sec-2.2.16-c80)：固定投影 vech 协方差、context 坐标擦除预测、空集/B=1 与泄漏边界；预检仅文本有有限线性可达性 |
| 可选 pooled/CLS readout 与共模修复（已退出默认主路径） | [§2.2.8.1.1–.4](math/dev.md#sec-2.2.8.1.2) |
| 分组 within-W / 内容位置 q 的 PR 谱形与可选能量覆盖门（DEV，默认 0 已接线，无训练收益证据） | [§2.2.11.9](math/dev.md#sec-2.2.11.9) |
| ρ 压缩、私有 M、统计调制、旧 codec 与跨模态 ρ 选材（已归档） | [§2.6](math/archive.md#sec-2.6)、[§2.11](math/archive.md#sec-2.11)、[§3.3](math/archive.md#sec-3.3)、[§8](math/archive.md#sec-8) |
| W3/W3b/W4 共同 Z 接口：解码非干涉、共享 predictor、target-query、逐 token PSCO（主要路径已接入并通过 CPU 回归） | [§2.2.17](math/active.md#sec-2.2.17)；[C49 reader 路由更正](math/active.md#sec-2.2.17-c49) |
| 序列内/间 Gram、跨模态配对互协方差与不可反推性（W/G/B 只读诊断已接入；互协方差仍 DEV） | [§2.2.14.19](math/dev.md#sec-2.2.14.19) |
| 持续训练“指南针”与更新响应记忆（DEV） | [§2.2.14.20](math/dev.md#sec-2.2.14.20) |
| \(W/B\) 分组合并、归一化相容性、当前块梯度与响应控制推导（DEV；window/EMA 只读诊断已接入） | [§2.2.14.25](math/dev.md#sec-2.2.14.25) |
| 秩自适应零集、跨序列 W/B 秩界、V 摘要、RFF 均值与方向原型记忆（DEV，未实施） | [§2.2.14.26](math/dev.md#sec-2.2.14.26) |
| 交叉掩码与 PAC / 课程门控；C50 损失归因与文本目标门控 | [§3.2](math/active.md#sec-3.2)、[§3.4.2](math/active.md#sec-3.4.2)、[C50](math/active.md#sec-3.4.2-c50) |
| Ψ / PSCO、并行扫描与谱夹层 | [§3.7.3](math/active.md#sec-3.7.3) |
| 选择性扫描 ZOH 契约（后端可选） | [§3.7.4](math/active.md#sec-3.7.4) |
| Flow Matching / Euler 采样 | [§4.1.1](math/active.md#sec-4.1.1)–[§4.1.4](math/active.md#sec-4.1.4) |
| 解码读出与采样鲁棒性 | [§4.2](math/active.md#sec-4.2) |
| 推理软投影及其流形边界 | [§4.1.7](math/active.md#sec-4.1.7) |
| 自反馈概念闭环（未完整实现） | [§5](math/dev.md#sec-5) |
| 核谱势 / GSP / MMD 等开放反塌缩方向 | [§2.2.11](math/dev.md#sec-2.2.11)–[§2.2.13](math/dev.md#sec-2.2.13) |
| CARO / Looped / 时间分层 / 液态等候选结构 | [§2.9](math/dev.md#sec-2.9)、[§2.10](math/dev.md#sec-2.10)、[§3.11](math/dev.md#sec-3.11)、[§3.16](math/dev.md#sec-3.16) |
| 动态关系场 / 乘性门控关系神经元：置换与 mask、条件收缩、复杂度及 Lean 边界（DEV，未接入） | [§2.14](math/dev.md#sec-2.14) |

## 细粒度定位

需要查找 `§2.2.10.6` 这类具体小节时，进入 [全量章节路由](math/section-index.md)；代码中的 `§x.y` 编号保持不变。

## 维护约定

- 已决定实现或仍在当前执行路径上的改进，完整推导写入 `math/active.md`，并同步更新 `math/current-contract.md` 中受影响的公式、默认值或边界。
- 尚未启用的新探索、仍有潜力的备选、待证或待实验方向先写入 `math/dev.md`；通过数学、Lean 与必要的实验门禁并实际启用后，再迁入 `math/active.md`。
- 只有被否定、违反硬约束、明确排除、被替代或仅保留历史价值的内容才迁入 `math/archive.md`。暂时默认关闭不等于无使用潜力，不得仅因此放入 archive。
- 保留原 § 编号，同一推导只在一个主分册维护；父节或子节状态不同可以标为“混合”，但不要重复复制正文。
- 新链接直接使用 `math/active.md`、`math/dev.md` 或 `math/archive.md` 的 `#sec-x.y` 锚点；不要再使用易漂移的 `math.md#L行号`。
- 新增或迁移章节后更新 [全量章节路由](math/section-index.md)；常用任务变化时同步更新本页。`math-L原行号` 只用于旧链接兼容，新章节使用稳定的 `sec-x.y`。
