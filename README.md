# 多模态 JEPA：共享潜空间 Z

> 潜空间是对世界规律的统一描述。图像、视频是「连续对连续」的高保真描述；**文字是同一潜空间的有损压缩——一份关于语义的摘要，而不是逐点重建。**

当前实现：**图像 + 文本**两个模态，各自编码进同一个连续潜空间 $Z=\mathbb R^{L\times d}$，在 $Z$ 内做 JEPA 掩码潜预测、跨模态对齐、状态依赖算子推理与双向解码，并在 $Z$ 上用 Flow Matching 做生成。全程不量化 $Z$（仅在 token 层做离散 readout 与 Flow 采样）。

> **关于已移除的子系统**：token 层 $\rho$ 有损压缩与模态私有记忆 $M$（math.md §2.6 / §2.11）已从代码整体删除，当前为无损 token 管线；[`model/cumulative_memory.py`](model/cumulative_memory.py) 的**累积矩记忆 $\bar M$**（math.md §2.2.14）是独立的反塌缩统计基础设施，与已移除的 $\rho/M$ 不是同一回事——它不压缩、不丢 token，只跨 microbatch / 跨 step 累积 $(n,\mu,C)$ 矩，给小 batch 下的反塌缩正则提供 $B_{\text{eff}}$ 估计。

---

## 项目要回答的问题

1. **为什么文字天生有损？** 潜变量 $Z$ 连续、文本 $T$ 取值于有限词表 $\mathcal{V}^L$，由 $H(T) \le L\log_2|\mathcal{V}|$ 硬性封顶；而连续潜空间的量化熵随分辨率趋于无穷。于是 $H(Z \mid T) > 0$ 永远成立（命题 1）。
2. **为什么是「摘要」而不是随机丢弃？** 文本是在固定码率下最大化语义互信息 $I(T;Y)$ 的**确定性信息瓶颈（DIB）**变量：语义在、措辞丢（命题 3）。
3. **怎么实现和验证？** 用「JEPA 掩码潜预测 + 双向重建 + 跨模态对齐 + $Z$ 内算子推理」把两个模态焊进同一坐标系，以跨模态检索、双向重建与模态坍缩实验量化验证；核心命题由 [`lean-math/`](lean-math/README.md) 形式化验证。

---

## 当前实现状态

**已落地（代码默认开启或可配置）**：

- 图像 + 文本双模态：双在线 / 目标（EMA）编码器，图文共享主干可选（`--share-trunk`，0.3b+ 预设默认开启）；
- JEPA 掩码潜预测 $P_\phi$（图像块掩码 `block_mask` + 文本逐位置掩码）、硬对齐双向重建、交叉掩码预测器；
- 软对齐：默认 **DINOv3**（centering + Gram-anchoring 到冻结锚点），可选 BYOL / DINO / InfoNCE；
- **PSCO 状态依赖收缩算子 $\Psi_h$**（[`operator.py`](model/operator.py) 的 `PsiLayer`，§3.7.3）：$Z$ 上的自映射，谱夹层防塌缩 + 五道反塌缩防线，默认接入主训练；
- **Flow Matching** 速度场 $v_\psi$（[`flow.py`](model/flow.py)，欧氏 OT 直线基线），加法注入（冒烟）或 DiT AdaLN-Zero（规模化，0.3b+ 默认）；
- **EBReg score 场**：与速度场共享主干的双头（`velocity_score_duality`，§2.2.9），DSM 训 score 头 + `score_anchor` 把编码器推向 $\mathcal N(0,I)$；
- 完整**反塌缩正则武器库** + **累积矩记忆 $\bar M$**（见下节）；
- **四阶段课程门控**（§3.4.2，`curriculum_enabled`）+ PAC 锚模态课程（`pac_enabled`）+ 对齐权重 warmup；
- 主训练后独立的 **Flow 阶段**（`--flow-stage-steps`，冻结 $E_\xi/E_\theta$ 只训 $v_\psi$）。

**规划（math.md 已推导、代码未实现）**：测地整流 / RFM（§4.1.6–4.1.8）、自反馈修正闭环（§5）、算子回环 DEQ 反传路径 B（[`operator.py`](model/operator.py) 注释）、视频 / 语音 / 机器人通道（$E^V/E^A$）、马赛克观测 $\phi$（P2）。

---

## 代码结构

```
data_prepare/    数据：语料 / 合成图文对 / 真实图文对 / tokenizer
  prepare.py      中英混合字符级语料 → JSONL
  download.py     全量语料分片并行预下载（HTTP Range + 断点续传）
  synthetic.py    离线合成图文对 + CharTokenizer
  hf_datasets.py  HF datasets 流式图文对 + LLaDA / HF tokenizer
model/           模型：编码器 → 共享潜空间 Z → 算子/推理 → 解码器/生成
  config.py       MJEPAConfig / PRESETS / build_config（单一超参事实源）
  encoder.py      ImageEncoder / TextEncoder；transformer / mamba / hybrid 主干 build_backbone；
                  SigLIP-2 前端（LLaDA-V 对齐）；AttnPool 可学习注意力池化读出
  representation.py  LatentPredictor（P_φ）、CrossMaskPredictor、目标编码器 EMA update_target
  alignment.py    软对齐头 build_alignment_head：byol / dino / dinov3（默认）/ infonce
  decoder.py      ImageDecoder（R_I）/ TextDecoder（g），与编码器同构主干，共享 Z 形状
  operator.py     PsiLayer：PSCO 状态依赖收缩算子 Ψ_h（§3.7.3，生产实现）
  flow.py         VelocityField（v_ψ）：欧氏 OT 直线 FM + AdaLN-Zero 可选 + score 头；euler_sample
  psco.py         PSCO 并行扫描原语（make_contractive_a / associative_scan / fixed_point，可独立冒烟）
  cumulative_memory.py  CumulativeMemoryBank：跨 microbatch/step 的矩 (n,μ,C) 累积（§2.2.14）
  jepa.py         MultimodalJEPA 组装 + 去重落盘 state_dict_for_save
training/        训练：损失 + 训练循环 + checkpoint
  losses.py       forward_losses：编码→对齐/推理→解码全部分项损失 + 课程门控
  train.py        入口（数据装配、PAC/课程训练、Flow 阶段、原子 checkpoint、评测）
inference/       推理：加载 checkpoint，Z 内正向/反向映射
  run.py          文本→图像、图像→文本（含 Flow 采样入口）
evaluation/      评测
  metrics.py      跨模态检索 + 双向重建
  collapse_test.py  交叉掩码对模态坍缩的惩罚实验（§3.2 命题 6）
  health.py       训练健康度诊断
scripts/
  train_on_AutoDL.py  AutoDL 单卡全流程自举（环境/数据定位/训练/评测）；AutoDL 专属逻辑只集中在此
dev/             通用诊断 / 冒烟 / 分析工具（参数化，不绑定特定 run）
lean-math/       math.md 核心命题的 Lean 4 形式化验证（lake build 通过、无 sorry）
```

| 文档 | 内容 |
|---|---|
| [`math.md`](math.md) | **数学文档索引**：现行契约、现行推导、DEV 候选与 archive 否定理论的入口及 § 路由 |
| [`math/current-contract.md`](math/current-contract.md) | **修改模型前的默认数学入口**：当前公式、损失口径、开关、边界与证明限制 |
| [`math/active.md`](math/active.md) | 现行机制的完整推导，按 § 编号局部阅读 |
| [`math/dev.md`](math/dev.md) | **数学 DEV 分支**：仍有潜力的候选、未证方向、开放问题与待实验理论 |
| [`math/archive.md`](math/archive.md) | 已否定、禁止、排除、被替代或纯历史理论 |
| [`math/section-index.md`](math/section-index.md) | 全量 § 编号、现行 / DEV / archive 状态与原行号兼容锚点路由 |
| [`docs/backbone-selection.md`](docs/backbone-selection.md) | 编码主干选型（transformer / mamba / hybrid）与三档规模代价 |
| [`docs/decoder-selection.md`](docs/decoder-selection.md) | 解码器选型 |
| [`lean-math/`](lean-math/README.md) | 核心命题的 Lean 4 形式化验证（全量对照表见 [§1.0](math/active.md#sec-1.0)） |

---

## 架构总览

```
                         ┌─────────────────────────── 共享潜空间 Z = R^{L×d}（全程连续、不量化）───────────────────────────┐
                         │                                                                                                  │
图像 x ─► ImageEncoder ──┼──► img_tokens [B,L,d] ──┬──► LatentPredictor ──► cosine(img_pred, img_tgt)   [JEPA 潜预测]       │
                         │   (online / EMA target)  │                                                                      │
文本 x ─► TextEncoder  ──┼──► txt_tokens [B,L,d] ──┴──► LatentPredictor ──► cosine(txt_pred, txt_tgt)                      │
   (可选 share_trunk：    │                                                                                                  │
    图文复用同一主干)      │   ┌── ImageDecoder ──► 自重建 + 硬对齐双向重建（text→img / img→text，穿过同一 Z）                  │
                         ├───┤                                                                                              │
                         │   └── TextDecoder  ──► 自重建 + 硬对齐双向重建                                                    │
                         │                                                                                                  │
                         │   readout (mean/attn pool) ──► CLS ──► 软对齐 DINOv3/BYOL/DINO/InfoNCE + 反塌缩正则              │
                         │                                                                                                  │
                         │   PsiLayer Ψ_h (§3.7.3)：Z → Z* 不动点（瞬态段 + PSCO 渐近段并行扫描），L_stop / L_consist / L_gen│
                         │                                                                                                  │
                         │   VelocityField v_ψ (§4.1)：z_t=(1-t)z_0+t z_1，回归 z_1-z_0；+ score 头（EBReg）                │
                         └──────────────────────────────────────────────────────────────────────────────────────────────────┘
   反塌缩统计底座：CumulativeMemoryBank 𝓜̄ —— 跨 microbatch/step 累积 (n,μ,C) 矩，给 token/align/pooled/h 各空间的
                  VICReg / gauss / uniformity / IPR / score_anchor 等提供 B_eff 估计（小 batch 友好，梯度只回传当前 microbatch）。
```

在线编码器 $E_\theta$ 接收梯度；目标编码器 $E_\xi$ 由 EMA 跟踪、`no_grad` 前向，提供 stop-gradient 目标。冻结初始化锚点 $f_0$（`anchor_frozen`，在线编码器的永不 EMA 副本）为 `cls_readout` 与 Gram-anchoring 提供不漂移目标，切断「在线塌缩 → EMA 目标跟塌缩 → 锚点失守」。

---

## 反塌缩：本仓库的工程重心

机器人在线训练必须支持单样本前向（microbatch $B=1$），默认累积 4 个微批后更新（单卡有效 batch $B_{\text{eff}}=\text{grad\_accum}\cdot B$；DDP 下再乘 world size）；但 $B=1$ 不是强制上限：存在多路样本、短轨迹或 replay 样本，且显存、更新延迟与样本独立性允许时，可显式使用 $B>1$，云端冷启动也可由 AutoDL 入口放大 microbatch。经验协方差在 $B\ll d$ 时秩亏、gauss 惩罚在 $\sigma\to0$ 处梯度消失、mean-pool 读出的结构性共模塌缩——任何单一项都压不住，故当前实现是一套**纵深防御**，全部默认配置可在 `model/config.py` 切换、三档（tiny→7b）同构：

| 层 | 损失 / 机制 | 作用空间 | math.md | 默认 |
|---|---|---|---|---|
| token 序列 | `token_spectral` 谱势；旧 `var/cov` 仅作诊断，不再进入总损失 | $Z\in\mathbb R^{L\times d}$ | §2.2.10.6–7 | 开 |
| 对齐投影 | `align_spectral` + `escape_loss` + 边际高阶矩；旧 `align_var/align_cov/align_gauss` 仅作诊断 | CLS 投影 | §2.2.8.3 §2.2.10 | 开 |
| 样本级铺开 | Wang-Isola 均匀性 `uniformity`（投影后）+ `readout_unif`（归一化 readout 上，默认关）；跨 grad-accum 与 DDP rank 收集 | 超球面 | §2.2.9 | 开/关 |
| 冻结锚点 | `cls_readout` 锚定 $f_0$ + DINOv3 `gram_anchor`（dense Gram 锚到冻结 teacher） | CLS / dense | §2.2.4(d) §3.4 | 开 |
| 最大熵 | EBReg `score_anchor` $\|z+s_\psi(z)\|^2$（推向 $\mathcal N(0,I)$）+ DSM 训 score 头 | $Z$ | §2.2.9 | 开 |
| 算子层 | `PsiLayer` 五道：读出头 / 方差 / $h$ 信息量（var+cov）/ 轨迹非平凡性 + $L_{\text{stop}}$ | $Z,h$ | §3.7.3 | 开 |
| 共模修复 | 逃逸损失前移 `psi_pooled_var/cov`（归一化前 pooled，默认关）；`token_ipr_*` 保留为诊断，`token_rank` 不再进入损失或日志 | pooled / token | §2.2.8.1.4 命题 D | 关（向后兼容） |
| 统计底座 | `CumulativeMemoryBank` $\bar M$：window（per-step）+ ema（每 optimizer step 提交，跨-step）+ 双时间常数 + Adapt-M5 模态门控；DDP 用完整 Chan/Pébay 合并全局当前矩 | 全部矩型项 | §2.2.14 | 开 |

文本 JEPA 与交叉掩码的余弦损失对全部**有效非 pad 位置**求均值，pad 不贡献预测误差；这不是 masked-only 目标。

> **已验证的死路**（不再作为主修复方向，见 math.md / 项目记忆）：仅靠加大反塌缩权重、EMA 平滑（3b 真机负结果）、跨模态 InfoNCE、标量幅度锚、冻结参考集、持久环形 AC buffer（陈旧掩盖）、非对称逃逸加权（方案 D，破坏对齐对称性）、注意力池化单独使用（位置共模 regime 下归一化读出与 mean-pool 恒等，命题 C）。

---

## 训练阶段（PAC + 平稳性门控四阶段课程）

总损失在 [`training/losses.py`](training/losses.py) 的 `forward_losses` 组装，由两组调度共同门控（math.md §3.4.2，`Curriculum.lean` 定理 5 给出阶段偏序必要性）：

1. **PAC 锚模态课程**（`pac_enabled`，默认开）：锚概率 $p_{\text{anchor}}(t)$ 从 $p_0{=}1$  sigmoid 降到 $p_\infty{=}0.5$，先由锚模态定 $Z$ 再均衡；锚/新模态损失权重按 $p$ / $1{-}p$ 缩放（近似单模态投喂）。
2. **平稳性门控四阶段**（`curriculum_enabled`，默认开）：上游表征 $\varepsilon$-平稳前，把依赖它的下游目标门控为 0：

| 阶段 | 归一化步数 | 做什么 | 门控 |
|---|---|---|---|
| S1 写 / 建 $Z$ | $[0, 0.45)$ | 编码、重建、对齐、反塌缩纯正则、$\Psi$ 读端薄接口 | `psi_change=0`（改端关）、`flow=0`（主预训不计 flow） |
| S2 过渡 | $[0.45, 0.55)$ | 同 S1（$\rho$ 压缩已移除，S2 现为兼容标签） | 同上 |
| S3 推理 / $\Psi$ 改端 | $[0.55, 1.0]$ | 拉起 $L_{\text{consist}}$ / $L_{\text{gen}}$（算子把上下文变换到目标并解码生成） | `psi_change` 从 0 拉起 |
| S4 生成 / Flow | 主训练后独立阶段 | 冻结 $E_\xi/E_\theta$ 与解码器，只训 $v_\psi$，不 `update_target` | `--flow-stage-steps N` |

软对齐另带 `align_warmup_steps`（默认 500）：前 N 步把 `align_weight` 从 0 线性 ramp——实测 align 梯度是反塌缩逃逸项的 ~1000×，首步即把起步退化的 CLS 锁进塌缩盆地，warmup 让反塌缩先铺开表征。

---

## 主干与规模

- **`--backbone transformer | mamba | hybrid`**（默认 `hybrid`）：短序列用注意力（SDPA，GPU 自动分派 FlashAttention），长序列切 SSM 或混合；`mamba` / `hybrid` 用内置对角 SSM（CPU 可跑），GPU 版 `mamba-ssm` 接入方案见 [docs/backbone-selection.md](docs/backbone-selection.md)。`hybrid` 前 `attn_layers` 层为注意力、其余为 SSM。
- **`PRESETS`**：同一套模型定义与训练入口，只靠配置伸缩（`build_config` 默认 `1b`，CUDA 生产默认；`0.3b` 仍可显式指定）。潜空间 $d$ 与主干宽度 $d_{\text{hidden}}$ 解耦，规模化档取 $r = d_{\text{hidden}}/d = 4$（冲生成，math.md §2.2.7 允许 $r\in[4,16]$）；冒烟档 tiny/small 绑定 $d=d_{\text{hidden}}$（字符级词表硬约束）。

| 预设 | image/patch | $d_{\text{hidden}}$ | $d$ | depth | heads | $L$（=patch 数） | share_trunk | Flow |
|---|---|---|---|---|---|---|---|---|
| `tiny`（CPU 冒烟） | 32/8 | 64 | 64 | 2 | 4 | 16 | ✗ | 加法注入 |
| `small` | 32/8 | 128 | 128 | 4 | 8 | 16 | ✗ | 加法注入 |
| `base` | 64/8 | 256 | 256 | 6 | 8 | 64 | ✗ | 加法注入 |
| `0.3b` | 256/8 | 1024 | 256 | 24 | 16 | 1024 | ✓ | AdaLN-Zero, 20 步 |
| `1b` | 256/8 | 2048 | 512 | 24 | 16 | 1024 | ✓ | AdaLN-Zero, 20 步 |
| `3b` | 512/8 | 3072 | 768 | 32 | 32 | 4096 | ✓ | AdaLN-Zero, 20 步 |
| `7b` | 512/8 | 4096 | 1024 | 32 | 32 | 4096 | ✓ | AdaLN-Zero, 20 步 |

- **图像前端** `--image-frontend patch | siglip2`：冒烟用单层卷积 patch；真实数据用 SigLIP-2 + MLP 投影（`hf` extra，默认冻结视觉塔，LLaDA-V 对齐），保持潜空间全程连续。
- **读出** `--readout-pool mean | attn`：默认 `attn`（§2.2.14.16.4：可学习 query + SDPA 注意力池化，恢复被 $1/L$ 稀释的读出 / $h$ 信号方差，命题 A）；`mean` 是其均匀权重特例（向后兼容）。
- **规模手段**：`--grad-checkpoint`（0.3b+ 默认开）、bf16/AMP、`--optim adamw8bit`（`train-gpu` extra）、多卡 DDP。
- **Ψ 渐近段扫描内核** `cfg.scan_backend`（默认 `auto`，非 CLI flag，经 `build_config(..., scan_backend=...)` 或 `cfg` 覆盖）：无 CUDA 恒用纯 torch；有 CUDA 时依次尝试 `fla → mamba`（各过进程内自检，`atol=rtol=1e-4`），首个通过者生效，都不可用回退 torch。`fla` / `mamba` 为 `pyproject.toml` 可选 extra（`--extra fla` / `--extra mamba` / `--extra scan-gpu`），CPU 冒烟不装也能跑；`uv run python dev/check_scan_backends.py` 可核对实际生效后端。详见 [math.md §3.7.3](math.md)。

---

## 环境管理（uv）

依赖与版本锁在 [`pyproject.toml`](pyproject.toml) + [`uv.lock`](uv.lock)，环境是 `.venv`（Python 由 [`.python-version`](.python-version) 固定）。torch 统一锁在 `2.14.1`（CPU / CUDA 只差 wheel 构建标签，行为可比）。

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

---

## 快速开始

```bash
# 首次：按锁文件建环境（CPU；GPU 换成 --extra cu126 / --extra cu130）
uv sync --extra cpu --extra data --extra hf --extra train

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
uv run python -m model.psco                 # PSCO 并行扫描原语 / 收敛 / 反塌缩自检
uv run python -c "from model.operator import smoke; smoke()"   # PsiLayer 不动点 + 反塌缩冒烟
uv run python -m evaluation.collapse_test   # 模态坍缩判据：正常 vs 坍缩的交叉掩码损失
```

数据准备（如需重建语料）：

```bash
uv run python -m data_prepare.prepare --out-dir data --en-train-chars 4000000 --zh-train-chars 4000000
uv run python -m data_prepare.download      # 可选：先并行预下载全量分片
```

AutoDL 单卡全流程（环境自举 + ImageNet-1K 定位 + 训练 + 评测，AutoDL 专属逻辑只集中在该脚本）：

```bash
python scripts/train_on_AutoDL.py --steps 20000 --batch-size 2
```

本地 SSH / SCP / rsync / 远程诊断的当前实例入口放在 `.env.autodl`（已被 Git 忽略），字段模板见 `.env.autodl.example`：

```bash
cp .env.autodl.example .env.autodl
chmod 600 .env.autodl
# 编辑 .env.autodl 填入 AutoDL 控制台给出的当前主机、端口和密钥路径
source .env.autodl
```

该文件不随 Git 同步；更换租用实例后需要更新，历史文档或会话中的连接地址可能已失效。

---

## Checkpoint 约定

- `state_dict_for_save()` 落盘去重：`share_trunk` 下只存一份共享主干 + 各模态薄接口；冻结视觉塔不写入实验 checkpoint，由同一模型配置重新加载。当前 checkpoint 保留 target / anchor 的唯一副本，使 resume 不改变 EMA 目标、Flow 固定目标分布和冻结锚点；只有旧 checkpoint 省略这些键时，才从在线权重重建。
- `--save-dtype fp32|bf16`：`training.train` 默认 `fp32`；大规模 / AutoDL 训练用 `bf16`（[scripts/train_on_AutoDL.py](scripts/train_on_AutoDL.py) 默认传 `bf16`，3b 档约 13.7GB）。bf16 时仅 optimizer 的整数 `step` 保持 fp32；$\bar M$ 的矩始终以 fp32 单独落盘、与权重精度解耦。
- `--save-every N` 每 N 步原子落盘（写 `.tmp` 再 `os.replace`），防长跑中断丢进度；`--resume` 恢复模型 / 优化器 / RNG / $\bar M$ / tokenizer 词表。

---

## 与 math.md 的偏差核对

重写与同步过程中逐条核对了代码与 `math.md`。以下三处历史漂移**已在本次同步修正**（均为事实性描述过时，非数学推导错误）：

1. **§1 架构总览（L191 / L290）**：原写「本脚本只实现文本通道，$E^I,E^V$ 未实现」→ 已改为「已实现图像 + 文本两个模态通道，视频 / 语音 / 机器人为规划」，与代码（[jepa.py](model/jepa.py)、[losses.py](training/losses.py)）一致。
2. **§0 符号表（L23）与 §2.2.7（L600 / L649 / L651 结论）**：原断言大规模取 $r=8$（3B 的 $d=384$、7B 的 $d=512$）→ 已统一为 $r=4$（3B 的 $d=768$、7B 的 $d=1024$），与代码 `PRESETS` 及 §2.2.7 正文（L593「冲生成取 $r=4$」）一致；引用 §2.2.7 比例的规划节（§2.9 CARO / §2.10 / §3.10）也已同步更新。**有意保留**的 $r=8$ 仅两处：§2.2.7 把它作为「居中默认 / 纯表征阶段可选」，§2.8 用它作保守下界论证规模不变性（均已声明 $r\in[4,16]$ 可调）。
3. **§1(a) 总损失公式（L282）**：原为早期五项简化版 → 已标注为基础目标 $\mathcal L_1^{\text{base}}$，并补注完整训练损失还含反塌缩 / 交叉掩码 / 算子 $\Psi_h$ / Flow / score 等项（权重见 `model/config.py`，由四阶段课程门控调度）；软对齐默认从 InfoNCE 更正为 DINOv3 + Gram-anchoring。

**经核对、始终一致**：$\rho$ 压缩 / 私有 $M$ 移除（README、math.md §2.6 标注「实现已移除」、代码三者一致）；$\Psi_h$ / $v_\psi$ / $P_\phi$ / 双编码器等符号的源码映射（§0 符号表）与代码一致；四阶段课程偏序与 `Curriculum.lean` 定理 5 一致。

---

## 一句话总结

`math.md` 讲「为什么 + 推导」，`lean-math/` 把核心命题机器验证，`docs/backbone-selection.md` / `docs/decoder-selection.md` 讲选型；`model/` 是模型本体（编码器 / 表征层 $Z$ / 算子 $\Psi_h$ / 速度场 $v_\psi$ / 解码器 / 累积记忆 $\bar M$），`training/` + `inference/` + `evaluation/` 是训练、推理与评测，`data_prepare/` 负责语料，`scripts/train_on_AutoDL.py` 集中 AutoDL 环境适配。
