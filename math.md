# 数学文档索引

> 本页只负责导航，不保存推导。**修改模型前默认阅读 [现行数学契约](math/current-contract.md)**；只有需要完整公式、实验诊断或证明前提时，才按章节进入现行推导。未启用与历史理论统一放在归档，不作为当前代码依据。

## 文档入口

| 文件 | 阅读时机 |
|---|---
| [现行数学契约](math/current-contract.md) | **默认入口**：当前公式、损失口径、开关、单样本边界、证明限制和文档维护流程 |
| [现行完整推导](math/active.md) | 修改具体机制时按 § 局部检索；包含仍在执行路径上的详细推导和诊断，不必通读 |
| [归档理论](math/archive.md) | 未启用、默认关闭、备选、规划、已移除、已否定或历史实验；重新启用前必须重新审核 |
| [全量章节路由](math/section-index.md) | 按原 § 编号查找 248 个章节及其现行/归档状态；需要精确定位时再读 |
| [Lean 形式化说明](lean-math/README.md) | 定理清单、构建方式、证明范围与已知缺口；全量对照见 [§1.0](math/active.md#sec-1.0) |

## 常用章节

| 任务 | 入口 |
|---|---
| 符号与源码映射 | [§0](math/active.md#sec-0) |
| JEPA / 掩码 / EMA / 基础损失 | [§2.2.1](math/active.md#sec-2.2.1)–[§2.2.4](math/active.md#sec-2.2.4) |
| 潜空间维度与规模选型 | [§2.2.7](math/active.md#sec-2.2.7) |
| 读出塌缩、逃逸与归一化 | [§2.2.8](math/active.md#sec-2.2.8) |
| 谱势反塌缩及精简 | [§2.2.10](math/active.md#sec-2.2.10) |
| M̄ 的 Chan 合并、梯度局部性与双时间常数 | [§2.2.14.3](math/active.md#sec-2.2.14.3) |
| 高阶矩与小 batch 记忆重构 | [§2.2.14.8](math/active.md#sec-2.2.14.8)、[§2.2.14.16](math/active.md#sec-2.2.14.16) |
| 交叉掩码与 PAC / 课程门控 | [§3.2](math/active.md#sec-3.2)、[§3.4.2](math/active.md#sec-3.4.2) |
| Ψ / PSCO、并行扫描与谱夹层 | [§3.7.3](math/active.md#sec-3.7.3) |
| 选择性扫描 ZOH 契约（后端可选） | [§3.7.4](math/active.md#sec-3.7.4) |
| Flow Matching / Euler 采样 | [§4.1.1](math/active.md#sec-4.1.1)–[§4.1.4](math/active.md#sec-4.1.4) |
| 解码读出与采样鲁棒性 | [§4.2](math/active.md#sec-4.2) |
| 推理软投影及其流形边界 | [§4.1.7](math/active.md#sec-4.1.7) |
| 自反馈概念闭环（未完整实现） | [§5](math/archive.md#sec-5) |

## 细粒度定位

需要查找 `§2.2.10.6` 这类具体小节时，进入 [全量章节路由](math/section-index.md)；代码中的 `§x.y` 编号保持不变。

## 维护约定

- 新改进的完整推导写入 `math/active.md`，并同步更新 `math/current-contract.md` 中受影响的公式、默认值或边界。
- 机制移除、默认关闭或转为备选后，在最终稳定状态迁入 `math/archive.md`；保留原 § 编号，不与现行分册重复维护同一推导。
- 新链接直接使用 `math/active.md#sec-x.y` 或 `math/archive.md#sec-x.y`；不要再使用易漂移的 `math.md#L行号`。
- 新增或迁移章节后更新 [全量章节路由](math/section-index.md)；常用任务变化时同步更新本页。`math-L原行号` 只用于旧链接兼容，新章节使用稳定的 `sec-x.y`。
