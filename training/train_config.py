"""训练编排默认值（单一事实源）。

设计原则（对应 math.md §2.2.14 / AGENTS.md「配置即事实」纪律）：

* 模型结构 / 损失权重的默认值在 `model/config.py` 的 `MJEPAConfig`（单一事实源），
  不在此重复——`training.train` 的 argparse 对这些项一律 `default=None`，None 交给
  `build_config` 落到 `MJEPAConfig` 默认。
* 本文件只承载「训练编排」默认值（步数 / batch / lr / 优化器 / 数据源 / 落盘等），
  它们原本散落在 `training/train.py` argparse 的非 None 默认里。现在全部 `default=None`，
  parse 后由本文件 `DEFAULTS` 回填，保证只有一个权威来源，避免「改了默认却没生效」的漂移。

数值依据：
* `preset`/`grad_accum`/`save_dtype`/`readout_pool`/`align_normalize` 等沿用 math.md 与
  `model/config.py` 已标定的默认（readout=attn 见 §2.2.14.16.4；align_normalize=False 见 §2.2.8.2
  落地状态，3B 验证前保守关闭）。
* `lr` 从旧的 2e-3 修正为 2e-4：2e-3 对 0.3b+ 预训偏高（典型 1e-4~3e-4），与 AutoDL 实测生产值一致；
  tiny/CPU 冒烟也安全（loss 正常下降）。CPU 上 `optim=adamw8bit` 会被 `build_optimizer` 自动回退 AdamW。
* AutoDL 与 dev 冒烟入口默认都「不传这些项」→ 自动取本文件默认；只有环境/规模特异的项才显式覆盖。
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainDefaults:
    # —— 规模 / 优化 ——
    preset: str = "0.3b"  # README/build_config 默认：最小全特性档（token 核 N>d 从 0.3b 起）
    steps: int = 200  # 冒烟步数；生产由入口覆盖（AutoDL 10000+）
    batch_size: int = 32  # 合成冒烟；真实小 batch 由入口覆盖（B=2 硬约束）
    grad_accum: int = 4  # §2.2.14.16.4：让 M̄ window / 向量缓冲的 B_eff 生效
    lr: float = 2e-4  # 旧默认 2e-3 偏高，按 AutoDL 实测修正（1e-4~3e-4 区间）
    optim: str = "adamw8bit"  # bitsandbytes 省显存；CPU/未装时 build_optimizer 自动回退 AdamW
    max_grad_norm: float = 0.0  # 0=不裁剪，仅记录 grad_norm 供诊断

    # —— 数据 / tokenizer ——
    data: str = "synthetic"  # synthetic=离线合成冒烟；real=HF 真实图文
    tokenizer: str = "llada"  # llada=现成词表；char=字符级离线冒烟
    llada_model: str = "GSAI-ML/LLaDA-8B-Instruct"
    dataset_name: str = "lambdalabs/pokemon-blip-captions"
    dataset_config: str = ""
    split: str = "train"
    tokenizer_name: str = "gpt2"
    image_key: str = "image"
    text_key: str = "text"
    data_dir: str = ""  # 本地 imagefolder，优先于 dataset-name
    data_config: str = ""  # 中档 manifest（data_prepare.medium 生成）
    shuffle_buffer: int = 10000  # 流式 buffer shuffle（0=关）
    hf_endpoint: str = "https://hf-mirror.com"
    dataset_size: int = 2048  # synthetic 每 epoch 样本数

    # —— 评估 / 落盘 / 日志 ——
    eval_samples: int = 16
    seed: int = 42
    save: str = ""  # 空=训练结束不落盘
    save_dtype: str = "fp32"  # README：training.train 默认 fp32；大规模用 bf16
    save_every: int = 0  # 每 N 步原子落盘（0=仅结束时）
    resume: str = ""  # 从 checkpoint 续训
    ledger: str = ""  # 数据台账 SQLite（空=关）
    logdir: str = "runs/tensorboard"  # 空字符串关闭 TensorBoard
    flow_stage_steps: int = 0  # >0 主训练后进入 Flow 阶段（§4.2(e)）
    health_samples: int = 4  # 健康断言平均的 batch 数


DEFAULTS = TrainDefaults()
