# 使用指南：环境、训练、数据与 Checkpoint

本页保留操作细节；架构设计、当前能力边界和演进路线见 [Architecture.md](../Architecture.md)，数学公式与默认损失口径见 [现行数学契约](../math/current-contract.md)。

## 1. 环境管理（uv）

依赖与版本锁在 [`pyproject.toml`](../pyproject.toml) + [`uv.lock`](../uv.lock)，环境是 `.venv`（Python 由 [`.python-version`](../.python-version) 固定）。torch 统一锁在 `2.14.1`，CPU / CUDA  wheel 的构建标签不同。

```bash
# CPU 机器
uv sync --extra cpu --extra data --extra hf --extra train
# GPU 机器（CUDA 12.6，驱动 >= 525.60）
uv sync --extra cu126 --extra data --extra hf --extra train
# GPU 机器（CUDA 13.0，驱动 >= 580，Blackwell 等新卡）+ 8-bit 优化器
uv sync --extra cu130 --extra data --extra hf --extra train --extra train-gpu
```

可选依赖分组：

| 分组 | 内容 | 用途 |
|---|---|---|
| `cpu` / `cu126` / `cu130` | torch | **三选一**，由 `[tool.uv] conflicts` 保证互斥 |
| `data` | requests、pyarrow | 语料下载整理 |
| `hf` | datasets、transformers、pillow | 真实图文对、SigLIP-2、LLaDA tokenizer |
| `train` | accelerate、tensorboard | 多卡 / bf16 / 事件记录 |
| `train-gpu` | bitsandbytes | CUDA-only，`--optim adamw8bit` 需要 |

三个 torch 分组互斥，因此**不能用 `uv sync --all-extras`**，必须显式列出所需分组。

## 2. 快速开始

```bash
# CPU 冒烟：合成图文对 + 字符级 tokenizer
uv run python -m training.train --preset tiny --steps 150 --tokenizer char --backbone transformer

# 真实图文对 + LLaDA 词表 + 混合主干（示例用 0.3b；默认 preset=1b，需要 GPU 与 hf extra）
uv run python -m training.train --preset 0.3b --data real --tokenizer llada --backbone hybrid

# 主训练后接独立 Flow 阶段（冻结 E，只训 v_ψ）
uv run python -m training.train --preset 0.3b --steps 2000 --flow-stage-steps 500 --save runs/mjepa.pt
```

推理（需要 checkpoint）：

```bash
uv run python -m inference.run --ckpt runs/mjepa.pt --text "redcircleleft" --out out.npy
uv run python -m inference.run --ckpt runs/mjepa.pt --image-npy out.npy
```

自检与实验：

```bash
uv run python -m model.psco
uv run python -c "from model.operator import smoke; smoke()"
uv run python -m evaluation.collapse_test
```

完整 CLI 参数以 `training/train.py --help`、`inference/run.py --help` 和实际配置为准。

## 3. 数据准备

重建中英混合字符级语料：

```bash
uv run python -m data_prepare.prepare --out-dir data --en-train-chars 4000000 --zh-train-chars 4000000
uv run python -m data_prepare.download  # 可选：先并行预下载全量分片
```

真实图文数据支持 HuggingFace 数据集、本地 parquet / ImageFolder 和图片目录；具体 spec 与字段见 [`data_prepare/hf_datasets.py`](../data_prepare/hf_datasets.py)。

AutoDL 单卡全流程（环境自举 + ImageNet-1K 定位 + 训练 + 评测）：

```bash
python scripts/train_on_AutoDL.py --steps 20000 --batch-size 2
```

AutoDL 专属路径、数据定位与 GPU 选择集中在 [`scripts/train_on_AutoDL.py`](../scripts/train_on_AutoDL.py)。该脚本的图像尺寸、batch、bf16 等选择是特定运行环境覆盖，不替代 `model/config.py` 的通用默认值。

### 当前实例连接

本地 SSH / SCP / rsync / 远程诊断入口放在 `.env.autodl`（已被 Git 忽略），公开字段模板是 [`.env.autodl.example`](../.env.autodl.example)：

```bash
cp .env.autodl.example .env.autodl
chmod 600 .env.autodl
# 编辑 .env.autodl 填入当前实例的主机、端口和密钥路径
source .env.autodl
```

不要把真实主机、用户、密钥或远程数据路径写入跟踪文件。更换实例后只更新本地 `.env.autodl`；历史文档和旧会话中的连接地址可能失效。

## 4. 预设与规模

同一套模型定义与训练入口通过配置伸缩。`build_config` 的训练默认 preset 为 `1b`，CPU 冒烟通常显式选择 `tiny` 或 `small`。

| 预设 | image/patch | \(d_{\text{hidden}}\) | \(d\) | depth | heads | 当前图像 token 数 | share_trunk | Flow |
|---|---|---:|---:|---:|---:|---:|---|---|
| `tiny` | 32/8 | 64 | 64 | 2 | 4 | 16 | ✗ | 加法注入 |
| `small` | 32/8 | 128 | 128 | 4 | 8 | 16 | ✗ | 加法注入 |
| `base` | 64/8 | 256 | 256 | 6 | 8 | 64 | ✗ | 加法注入 |
| `0.3b` | 256/8 | 1024 | 256 | 24 | 16 | 1024 | ✓ | AdaLN-Zero, 20 步 |
| `1b` | 256/8 | 2048 | 512 | 24 | 16 | 1024 | ✓ | AdaLN-Zero, 20 步 |
| `3b` | 512/8 | 3072 | 768 | 32 | 32 | 4096 | ✓ | AdaLN-Zero, 20 步 |
| `7b` | 512/8 | 4096 | 1024 | 32 | 32 | 4096 | ✓ | AdaLN-Zero, 20 步 |

注意：

- 表中的 token 数对应所列 patch 前端；使用 SigLIP-2、固定分辨率插值或其他图像尺寸时，token 数可能不同。
- 当前文本长度仍由图像 patch 数推导，因此上表的 \(L\) 也是现有等长基线的文本长度；这不是目标架构的长期约束。
- 规模化 preset 采用 \(d_{\text{hidden}}/d=4\)，0.3b–7b 当前为 18 个 attention 层；精确值以 [`model/config.py`](../model/config.py) 为准。
- 图像前端可用 `--image-frontend patch | siglip2`；读出可用 `--readout-pool mean | attn`。
- 规模手段包括 `--grad-checkpoint`、bf16/AMP、`--optim adamw8bit` 和多卡 DDP。

## 5. 扫描后端

`cfg.scan_backend` 默认 `auto`，不是 CLI flag，可经 `build_config(..., scan_backend=...)` 或配置覆盖：

- 无 CUDA 时使用纯 torch；
- 有 CUDA 时依次尝试 `fla → mamba`，各经过进程内数值自检；
- 首个通过者生效，否则回退 torch；
- `fla` / `mamba` 是可选 extra，CPU 冒烟无需安装。

可用 `uv run python dev/check_scan_backends.py` 核对实际后端。GPU 融合 kernel 与 DDP 行为仍需在目标环境验证。

## 6. Checkpoint 约定

- `state_dict_for_save()` 落盘去重：`share_trunk` 下只存一份共享主干和各模态薄接口；冻结视觉塔不写入实验 checkpoint，由同一模型配置重新加载。
- 当前 checkpoint 保留 target / anchor 的唯一副本，使 resume 不随意重置 EMA 目标和冻结锚；只有旧 checkpoint 缺少这些键时才从在线权重重建。
- `--save-dtype fp32|bf16`：`training.train` 默认 `fp32`；AutoDL 脚本等大规模入口可显式使用 `bf16`。bf16 时 optimizer 的整数 `step` 保持 fp32；\(\bar M\) 的矩始终以 fp32 单独保存。
- `--save-every N` 每 N 步原子落盘，最终步由调用方保存；`--resume` 恢复模型、优化器、RNG、\(\bar M\) 和 tokenizer 元数据。
- `memory_bank` 使用严格 v2 格式。旧格式、非空槽缺少高阶矩完整度，或 resume checkpoint 完全缺少 `memory_bank` 时，不能作为完整训练状态直接恢复；只加载模型权重的评估 / 诊断入口不受此限制。
- 流式数据集的 shuffle buffer 和精确数据游标不能由 RNG checkpoint 完整恢复；数据台账用于消费记录与去重溯源，不等于精确续训游标。
- 第一阶段的新位置表、预测器合并和长度解耦不承诺任意旧 checkpoint、optimizer moments、课程进度或旧输出逐字兼容。

## 7. 文档与验证入口

- [Architecture.md](../Architecture.md)：架构现状、设计断言、记忆 / 反塌缩、课程与路线图；
- [现行数学契约](../math/current-contract.md)：当前公式、默认开关、小 batch 与证明边界；
- [Lean 形式化说明](../lean-math/README.md)：定理清单、构建方式与覆盖范围；
- `tests/`：CPU / 小 batch、checkpoint、数据、Flow、评测与 DDP 相关回归。
