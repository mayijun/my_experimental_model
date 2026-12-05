# 多模态 JEPA：共享潜空间 Z

本项目研究图像与文本如何进入同一个**连续潜空间** \(Z\)，并在其中完成 JEPA 掩码预测、跨模态对齐、状态依赖推理、解码与 Flow 生成。Z 内不使用离散码本或语义量化瓶颈；离散 token 只出现在输入与读出端。

当前实现以图像 + 文本为第一阶段范围，包含在线 / EMA 目标编码器、可选共享主干、模态解码器、PSCO 算子、Flow / score、累积矩记忆 \(\bar M\) 和多层反塌缩机制。视频、语音、机器人多通道与完整自反馈闭环仍是后续方向。

> **命名区分**：已移除的私有模态记忆 \(M\) 与当前的累积矩记忆 \(\bar M\) 不是同一模块。后者只保存统计矩，用于小 batch 下的反塌缩估计，不压缩或丢弃 token。

## 项目关注的问题

- 不同模态如何在不强制等长、同位置和完整互相重建的前提下共享连续表示；
- 如何在小 batch、持续训练和有限 GPU 条件下维持非平凡表征与可靠的健康证据；
- 如何把 JEPA、Z 内算子、跨模态读取与生成式解码连接成可验证的架构；
- 哪些结论已由源码、实验或 Lean 支持，哪些仍只是设计假设、候选理论或开放问题。

## 快速开始

CPU 冒烟：

```bash
uv sync --extra cpu --extra data --extra hf --extra train
uv run python -m training.train --preset tiny --steps 150 --tokenizer char --backbone transformer
```

GPU 真实数据训练、推理、数据准备、AutoDL、预设规模与 checkpoint 说明见 [使用指南](docs/getting-started.md)。

## 文档入口

| 文档 | 内容 |
|---|---|
| [Architecture.md](Architecture.md) | **架构首要锚点**：现状与目标、设计断言、模块职责、\(\bar M\)、反塌缩、课程、规模和工作包路线 |
| [使用指南](docs/getting-started.md) | 环境安装、训练 / 推理、数据准备、预设、扫描后端与 checkpoint 操作 |
| [数学文档索引](math.md) | 现行契约、完整推导、DEV 候选、archive 否定理论及 § 路由 |
| [现行数学契约](math/current-contract.md) | 修改模型前的默认入口：当前公式、损失口径、开关、小 batch / DDP 边界与证明限制 |
| [Lean 形式化说明](lean-math/README.md) | 核心命题、证明范围、构建方式与已知缺口 |
| [主干选型](docs/backbone-selection.md) / [解码器选型](docs/decoder-selection.md) | 成熟模块、规模代价与条件性选型建议；旧预设数字以当前 config 为准 |

## 代码导航

- `model/`：编码器、共享关系核心、target-query reader、解码器、JEPA 预测器、PSCO、Flow、累积矩与模型组装；
- `training/`：损失、课程 / PAC、训练循环、DDP、Flow 阶段与 checkpoint；
- `data_prepare/`：语料、真实图文流、tokenizer、数据下载与台账；
- `inference/`、`evaluation/`：推理生成、检索 / 重建评测与健康证据；
- `dev/`：通过参数指定 ckpt、events 或 run 的通用诊断工具；
- `scripts/`：AutoDL 环境与数据流程；
- `lean-math/`：核心数学命题的 Lean 4 形式化。

实际默认值以 [`model/config.py`](model/config.py)、preset、训练入口和运行配置为准；架构状态以 [Architecture.md](Architecture.md) 为准。
