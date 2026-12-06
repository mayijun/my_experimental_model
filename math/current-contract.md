# 现行架构数学契约（默认入口）

> 本文件是修改模型、损失、训练调度或采样过程前的**最短数学入口**。它只概括当前仍在执行路径上的机制；详细推导按 § 编号读 [active.md](active.md)，仍有潜力的候选与开放问题读 [dev.md](dev.md)，已否定或纯历史理论读 [archive.md](archive.md)。
>
> **实现优先级与验证边界：** `model/config.py` 的字段与 preset、实际训练入口、`model/` 和 `training/` 源码决定运行事实。本文件记录截至 2026-12-05 的核对结果；若与源码冲突，先以源码为准并修正文档，不得为迁就旧公式而改代码。字段默认值还可能被 preset、CLI 或 checkpoint 配置覆盖。
>
> **W3/W3b/W4 迁移期特别声明：** 模型组装、编码器与训练损失已切换到 \(d\) 维共享核心、单一 `predictor`、`CrossModalReader`、有效 token 统计和逐 token PSCO/Flow 条件。tiny/CPU 单样本前向、反向及当前 CPU 回归套件已通过；这些结果不覆盖 GPU kernel、长序列/真实数据、完整生成质量或训练收益，也不替代云端实验。旧 pooled/align 模块及其零值日志键已清除，旧 checkpoint cfg 字段在恢复时过滤。
>
> **证明边界：** “Lean 已证”只限于相应命题及其前提，不等于完整架构、训练收敛或 GPU 实测有效。全量命题对照见 [§1.0](active.md#sec-1.0) 和 [lean-math/README.md](../lean-math/README.md)。

## 1. 不可破坏的框架前提

1. 主表征为连续的 \(Z_m\in\mathbb R^{L_m\times d}\)，其中 \(L_I\) 与 \(L_T\) 独立，有效位置由各自 mask 给出。不得在 \(Z\) 内引入 FSQ/VQ/RVQ、离散码本或硬语义量化瓶颈；离散 argmax 只允许出现在 token 读出端，文本输入的 tokenization 不属于 \(Z\) 内量化。
2. 原 token 层 \(\rho\) 压缩、私有模态记忆 \(M\)、自适应码率控制均已移除；其历史推导与实现注记已归档。当前 token 管线不按 \(\rho\) 丢 token；累积矩记忆 \(\bar M\) 只提供统计量，不压缩或丢弃 token。
3. 训练与推理解耦：推理不写入 `memory_bank`，不依赖 batch 内或历史统计。编码器、reader、解码器和 Flow 的内容输入只能来自共同 \(Z\) 及其派生状态；Z 前 hidden、词/ patch 嵌入、冻结视觉特征和编码器 K/V cache 不得作为 decoder/reader 的内容旁路。位置、valid、时间、噪声尺度与当前生成状态只作非内容控制。
4. 小 batch 是正式运行条件。必须支持并验证 microbatch \(B=1\)，但不要求机器人在线时严格 \(B=1\)：显存、更新延迟和样本独立性允许时，可显式使用 \(B>1\)。二阶统计使用跨 microbatch 的窗口矩或固定解析锚；不得把增大 batch 当作正确性的唯一前提。改变 \(B\)、`grad_accum` 或有效 batch 时，必须核对损失尺度、学习率及窗口梯度口径。
5. 最终结构必须有小 batch 与 GPU 友好路径，优先 SDPA、关联扫描、`torch.compile`、bf16/AMP 和梯度检查点。GPU-only 依赖应保持可选，CPU tiny/small 仍可运行。
6. 修改结构、损失、表征或采样前，必须先在 `active.md` 完成对应推导并通过所需 Lean 核心命题；否定结论不得绕过。流程见 [AGENTS.md](../AGENTS.md)。

## 2. 当前主链路

### 2.1 编码与 JEPA

- 图像/文本各有在线模态前端 \(E_{\theta,m}^{F}\) 与 EMA 目标前端 \(E_{\xi,m}^{F}\)，并有共享的 \(d\) 维关系核心 \(G_\theta\) / \(G_\xi\)；目标侧 `no_grad` 且不参与反向。图像前端在 `hidden_dim` 计算后投影到 \(d\)，文本同理；`share_trunk=True` 时图文调用同一个 `shared_online` / `shared_target`，不再是 Z 投影前的 hidden 共享主干。`share_trunk=False` 时各编码器保留自己的 \(d\) 维 `core`。这满足“Z 投影后的共享核心”的连接形状；各任务与统计的迁移仍以本节和源码为准，训练正迁移尚未由实验证明。
- 文本长度由 `text_max_len` 独立配置，不再由图像 patch 数推导；\(L_T\) 与 \(L_I\) 可以不同。每个模态返回 \(Z_m\in[B,L_m,d]\) 与 `valid_m`。
- 上下文 \(x_c\) 经在线前端、共享核心和**同一个**逐位置 `predictor` 得到 \(\hat z=P_\phi(Z_c)\)，目标为干净输入的 \(z_y=E_\xi(x)\)。基础位置损失为
  \[
  \ell_{b\ell}=1-\cos(\hat z_{b\ell},z_{y,b\ell}),\qquad
  \bar\ell_m=\frac{\sum_{b\ell}a^m_{b\ell}\ell_{b\ell}}
  {\sum_{b\ell}a^m_{b\ell}},\quad a^m=\mathrm{valid}_m\land\mathrm{target}_m,
  \]
  \(N_m=0\) 时 \(\bar\ell_m=0\)。当前约定图像全部位置、文本全部非 pad 位置参与 JEPA 目标损失，并非只计算输入 mask 位。不同模态的位置集合独立，共享 \(P_\phi\) 不要求等长。`training/losses.py` 已对图文调用同一个 `model.predictor`；本次 CPU `unittest` 套件全部通过，覆盖其包含的贡献对账和新格式恢复测试；未覆盖的场景仍以源码和专门验证为准。共享参数不证明正迁移或训练收敛。
- 梯度累积默认是各 microbatch 的 \(\bar\ell_m\) 等权平均，DDP rank-local 均值默认各 rank 等权。只有各块有效目标数相等时，它才等于全窗口/全局有效 token 均值；一般情况下全窗口 token 均值是
  \[
  \ell_{\mathrm{window}}=\frac{\sum_kN_k\bar\ell_k}{\sum_kN_k},
  \]
  与 \(g^{-1}\sum_k\bar\ell_k\) 不同。`MaskedJepaLoss.lean` 已用不同位置类型证明共享分解、空集合与计数加权恒等式，并保留 \(N=1,100\) 的不等价反例；不证明真实 DDP 通信、余弦零向量语义或训练收益。
- 图像默认使用块掩码，文本使用位置/span 掩码。旧“等长图文拼接 + 交叉掩码预测器”已由共同 Z 的 target-query/source-token reader 替代；跨模态重建与交叉掩码 JEPA 均支持 \(L_I\ne L_T\)。图像→文本条件 CE 默认只在原文本 token 确实被替换且仍有效的位置计算；`cross_text_dense_ce=True` 是默认关闭的实验分支，改为监督全部有效位置，并强制要求 `cross_text_all_mask_query=True`，防止未替换标签经可见 query 回灌。文本自重建 CE 单独核算。两种 CE 是不同目标集合上的均值，日志数值不可直接比较。当前 LLaDA wrapper 实测 `pad_id=126081`、`mask_id=126349`（新增 `<|md|>`）；原生 `<|mdm_mask|>=126336` 未被默认使用，旧 ckpt 不因此改变掩码协议。修复非零 `pad_id` 后，0.3B/B=1/g=4/100 步 sparse/dense 对照中，dense 未改善固定探针的换图 CE 或 reader 样本差异，详见 [实验报告](../experiments/2026-12-05_dense-cross-ce/README.md)。真实数据质量、条件一致性和更完整的答案泄漏审计仍需后续实验。
- `image_frontend="siglip2"` 时，图像掩码在 patchify 后、进入双向视觉塔前遮蔽原始 patch，而不是在完整图像特征上替换 mask token。固定分辨率 SigLIP-2 checkpoint（如 base-patch16-224）按 `model_type="siglip"` 使用 `SiglipVisionModel`，其 224→256 输入通过标准位置编码插值保持 256 个图像 token；NaFlex/变长 `siglip2` checkpoint 使用 patchified 输入。冻结视觉塔由在线、目标和锚点共享同一常量实例，不参与 EMA；各分支的可训练投影层独立并正常 EMA。固定视觉权重不写入 checkpoint，恢复时由同一 `siglip2_model` 重新加载。**当前默认仍是 `image_frontend="patch"` 的随机初始化 patch Conv + 可训练前端/核心，不是预训练视觉编码器；文本主干从随机初始化开始，默认词嵌入也为随机，仅复用 LLaDA 分词器词表。`text_embedding_init="llada_pca"` 是默认关闭的同形状低秩 wte 初始化：F=128 仅解释 35.41% 的 wte Frobenius 能量，再经固定随机正交矩阵投影到 H 维（不声称严格保距），不加载 LLaDA transformer、不证明语义保留；只在全新训练且无 init-from/resume 时执行，resume 不读取外部 PCA 文件。100 步单 seed 实验改善 recon_txt/JEPA，但图像 std 下降、候选排名与 pooled 检索无改善，故默认仍为 random；详见 [§2.2.7](active.md#sec-2.2.7)、`EmbeddingLowRankInit.lean` 与 [报告](../experiments/2026-12-06_llada-wte-init/README.md)。** 因此 100 步短训的样本级配对结果不能直接外推到预训练语言/视觉主干或长程训练。2026-12-06 的 SigLIP-2 配置对照仅在 context 候选 CE 排名上显示弱改善，top-1/all-mask/pooled 检索未建立稳定收益，尚不足以替换默认前端；详见 [前端与 reader 审计报告](../experiments/2026-12-06_frontend-reader-audit/README.md)。
- 文本编码器在传入 `pad_id` 或 `valid` 时，默认 `text_frontend="patch"` 使用内容序号 \(q\) 索引学习式 `pos_embed`，注意力屏蔽 pad key，SSM 在 pad 位采用 \(a=1,b=0\)（选择性扫描 \(\Delta=0\)）的状态保持 skip。CPU 上 transformer/mamba/hybrid 的左右 pad 有效 \(Z\) 一致性已有回归。该保证只覆盖满足相同 `ContentSafeOp` 前提的编码路径；图像解码器、所有训练分支、packing、CUDA/mamba kernel 和 DDP 尚未全部验证。条件性定理与变长 cross-attention 前提见 [§2.2.14.22](dev.md#sec-2.2.14.22)。
- **可选预训练文本塔（默认关闭）**：`text_frontend="siglip2_text"` 以匹配 tokenizer 的 SigLIP 文本塔替代随机词嵌入与旧内容位置表，再接可训练 MLP 投影和既有 front/core；塔自带绝对位置，下游仍使用同一 `valid`。`freeze_text_tower=True` 时塔参数 `requires_grad=False`、强制 eval、前向 `no_grad`，并由 online/target/anchor 共享同一常量对象；可训练投影各自保留并正常 EMA/anchor 冻结。冻结塔不进入 optimizer/EMA/checkpoint，恢复时由同一 `siglip2_text_model` 重建；未冻结时不能沿用该省略协议。该组合要求 `--tokenizer siglip_text`，当前适配器为 256000 词表、`pad_id=0`、`mask_id=4`，并保存 `tokenizer_meta`；反向允许 `siglip_text` 词表配随机 patch embedding，作为独立词表/decoder 消融。所选 base 文本塔 `max_position_embeddings=64`，超长配置在构造后显式报错；其他塔以实际 config 为准。`TextTowerFrontend.lean` 只证明 detached 塔参数常量、投影链式法则和 masked sum 对无效位取值无关，不证明真实 autograd/HF kernel、pad 隐藏态为零、语义保留、样本配对或训练收益；完整边界见 [§2.2.16 C4](dev.md#sec-2.2.16)。2026-12-06 的 0.3B/B=1/g=4/100 步三臂对照未显示候选/检索/source 配对改善，塔臂文本 PR 更低且存在间歇梯度尖峰，因此默认仍为随机 `patch` 前端与 LLaDA 词表；详见 [实验报告](../experiments/2026-12-06_siglip-text-frontend/README.md)。
- 跨模态 CE/cross_pred 的目标 query 默认沿用本模态随机上下文；`cross_text_all_mask_query=True` 是默认关闭的实验分支：CE 文本 query 与双向 cross_pred 的目标 query 在编码前将所有有效位置替换为 mask（文本 pad 不变；实现使用 `txt.masked_fill(valid_t, mask_id)`，因此非零 `pad_id` 不会被写成 0 后重新误判为有效内容。），但 sparse 模式下 CE 仍只监督原随机损坏中实际被替换的位置（dense 模式则监督全部有效位置，见上一条），cross_pred 的源上下文仍保留随机掩码，JEPA 上下文不变，且增加目标编码；同一次前向中 CE 与 cross_pred 的全 mask query 复用同一编码结果，不重复运行编码器。全 mask 只排除 query 原始标签回灌，不证明图像源梯度非零、源被使用或语义对齐；相关有限命题为 `SharedZAlgebra.applyMask_all_true_eq_const` / `allMask_encoder_independent_of_raw_labels`。100 步短训中 CE-only 未显示收益；CE+cross_pred 组出现 zero-attention CE 恶化和图像位置内谱改善，但换图 CE 差异仍近零、序列间 trace 很弱，不能据此宣称跨模态对齐或样本特异性已恢复。**2026-12-05 后续审计发现这些旧运行使用 `valid*mask_id`，在 LLaDA 非零 `pad_id` 下把 pad 写成 0 并误当有效内容；上述旧结果只能作为受污染的历史观察，不能作为修复后严格基线。** 修复与 dense CE 实验见 [实验报告](../experiments/2026-12-05_cross-text-allmask/README.md)。
- **序列内中心化 cross-prediction（默认关闭）**：`cross_pred_center_weight>0` 时，在已有 reader+predictor 输出和 stop-gradient target 上，按每条序列有效 token 去共同均值，再计算带目标残差范数门限的余弦；不使用跨 batch 均值，不替代原绝对方向项。`CenteredPrediction.lean` 只证明中心化求和/常数消除。w=0.1 的双 seed 100 步实验未稳定改善候选排名、source CE、检索或谱，故保持 0；详见 [§2.2.16 C3](dev.md#sec-2.2.16) 与 [报告](../experiments/2026-12-06_centered-cross-pred/README.md)。
- **other-source 反事实 CE 排序（默认关闭）**：`cross_cf_weight>0` 时，固定文本 query/target，以同批轮换或本 step 上一 microbatch 的 detached 图像 Z 为 other 源，计算 `softplus(m+CE_own−CE_other)`。首块 B=1、g=1 或空目标精确旁路，每步清空，不入 checkpoint，不做 DDP 负源归并。`cross_cf_other_detach=True` 默认只反传 own；False 时保留 other reader/decoder/query 的差分梯度，但 other 源 Z 始终 detach。它不是 InfoNCE，也不保证 other 是语义负样本。2026-12-05 的 0.3B/B=1/g=4/100 步 detach/full 两组均未改善固定探针的换图 CE，故权重保持 0；详见 [§2.2.16 C1](dev.md#sec-2.2.16) 与 [实验报告](../experiments/2026-12-05_counterfactual-source/README.md)。
- **recon 梯度平衡与实际更新边界（默认权重/lr 不变）**：真实 0.3B ckpt 的两个当前块中，shared 参数 recon 梯度范数约 0.80/0.24，高于反塌缩合计约 0.09/0.07；text-thin 同样由 recon 主导，而 image-thin 反塌缩梯度已占较大比例。但 step 25/50/75/100 的实际优化器记录显示 shared 当前负梯度与 Adam 更新的余弦仅约 0.06–0.15，更新 L2 还受参数数量、lr 与动量影响，故**不能由梯度范数直接推断实际更新被 recon 支配**。`recon_weight=0.1` 的 100 步实验提高图像 std 并短暂改善 32 候选 CE 平均排名，但 200 步排名优势消失、pooled 检索仍随机，故默认仍为 1.0。`pac_z_lr_scale=1.0` 的 100 步实验改善部分 JEPA/recon 指标，却未改善 held-out 谱或候选排序，默认仍为 0.1。`--recon-weight/--cross-weight/--jepa-weight/--pac-z-lr-scale` 仅作实验透传。缩放代数见 `LossWeightScaling.lean`，详见 [§2.2.16 C2](dev.md#sec-2.2.16)、[梯度平衡报告](../experiments/2026-12-06_gradient-balance/README.md)、[实际更新报告](../experiments/2026-12-06_optimizer-update/README.md) 与 [lr 消融报告](../experiments/2026-12-06_lr-schedule/README.md)。
- **PAC 参数组 lr 与短程稳定性边界**：`build_param_groups` 将锚模态薄前端归入 anchor（基准 lr）、新模态薄前端与其解码器归入 new/new_decoder（默认 \(3\times\)，可用 `pac_new_lr_scale` 覆盖），其余参数（含共享核心、predictor 等）归入 shared；`apply_pac_schedule` 只在 S2 起将 shared 乘 `pac_z_lr_scale`（默认 0.1），不改变 new 组 base_lr。倍率是设计断言，不是收敛/对齐定理。2026-12-06 的 0.3B/B=1/g=4/seed42/30 步单 seed 对照中，默认 3× 在 step14 更新后触发文本固定探针从 cos≈+0.95 转为≈−0.52；改为 1× 后该翻转消失、step30 文本 JEPA≈0.0149，但配对检索/CE/source 与图像有效秩没有改善。无 C6 的 1× 100 步后续在 step95 再现文本尖峰、step100 图像 JEPA≈0.099，且谱/配对恶化或无改善，故默认仍为 3.0；1× 只作为早期反转的诊断线索，不是已验证的稳定修复。详见 [§3.4](active.md#sec-3.4) 与 [实验报告](../experiments/2026-12-06_update-response/README.md)。
- **query 上下文边界**：`cross_text_all_mask_query=False` 时 sparse CE 的 query 可看到未替换文本，只有目标位及随机损坏位被 mask；它与全 mask 分支的 cross_pred query 分布/编码成本也不同。Flickr-only 100 步对照中，恢复可见非目标上下文后 32 对 other−own CE≈−0.00029、8 候选 CE top-1=0/8、pooled top-1=1/32，未支持“缺少可见上下文是弱对应唯一主因”。详见 [实验报告](../experiments/2026-12-06_query-context/README.md)。
- **源路径诊断边界（单 checkpoint、8/16 样本）**：图像 Z/V 的换图归一化差约 0.16/0.12，attention 接近均匀（有效 key≈1024/1024），但有效文本 query 上的 attention 预输出和最终 reader Z 差异仍约 0.069/0.036；logits 的换图平均绝对差约 0.0054，正确目标 logit 的 other−own 仅 7/16 为正。因此不能声称“源 Z 无样本变化”“reader 完全阻断信息”或“logits 对换图零敏感”。更准确的缺口是：**源差异没有稳定沿正确目标方向形成 own/other 间隔**。这些是描述性几何证据，不是互信息、检索或因果证明；pad query 必须从 hook 统计中排除，否则会与最终 `q_valid` 置零混淆。详见 [诊断报告](../experiments/2026-12-05_source-path-diagnosis/README.md)。
- `CrossModalReader` 已接入跨模态重建、交叉掩码和条件 Flow：\(Q\) 是目标侧 \(L_q\times d\) 状态，K/V 是源侧 \(L_s\times d\) 共同 Z，\(L_q\) 与 \(L_s\) 独立；`source_valid=False` 的 key 被屏蔽，整行无有效 source 时 attention 与残差/MLP 输出显式置零。`EncoderPaddingInvariance.lean` 的 A1–A6 覆盖归一化与空集合代数；本次 CPU `unittest` 套件通过，包含其中既有的不等长、pad 扰动和空 source 覆盖；具体覆盖范围以测试文件为准。定理不证明真实 CUDA kernel、完整计算图、无干净答案泄漏或生成质量。
- 旧 pooled/CLS readout、对齐投影头、InfoNCE/BYOL/DINO 软对齐、`cls_readout`、readout/align 均匀性、IPR 训练项和 pooled 统计的代码与配置已清除，不再保留零值日志兼容键。当前 token 谱势、escape 和高阶损失统一观察有效 token Z，原 gauss/bures/logdet 谱势权重由 `token_spectral_weight` 控制，可选迹归一化项与活跃维相关谱分别由独立的 `token_trace_norm_weight`、`token_corr_weight` 控制；旧 `spectral_weight` 等字段在 checkpoint cfg 恢复时过滤。dense Gram 继续作为同模态 student/冻结锚正则。检索中的 masked-mean 仅是独立评测接口，不是训练 pooled 头；候选数 \(k<2\) 时不报告 top-1。注意力池化及其方差命题转为 [DEV §2.2.8.1.2](dev.md#sec-2.2.8.1.2) 的可选 readout 对照，不再是现行默认。
- 冻结初始化锚 \(f_0\) 仍可作为 dense Gram-anchoring 的不漂移参考；旧 `cls_readout` 用途随该头移除而退出主路径。它不是 EMA 目标，也不随训练更新。无 pooled 后，原 CLS/样本级锚不能直接复用为逐 token 语义对齐证明。`token_anchor_weight>0` 是默认关闭的 [DEV C6](dev.md#sec-2.2.16-c6) 实验项：对有效位置的在线/冻结 anchor \(Z\) 做元素均方误差，不做逐 token 归一化或池化；要求 `anchor_frozen=True`，空有效集合为连接在线 Z 的零。`FrozenTokenAnchor.lean` 只证明有限平方损失的零集、方向导数与常数在线表示的非零直接梯度，不证明编码器参数梯度非零、语义正确或训练收益。**[DEV C7](dev.md#sec-2.2.16-c7) 的序列内居中锚变体尚未实现，也没有配置字段或运行时行为**；其有限代数、能量界、方向/坐标导数、常数在线负方向 witness 与 token 加权恒等式已由 `CenteredFrozenAnchor.lean` 验证，但真实锚逐维质量、参数梯度、DDP 全局归一化、训练稳定和跨模态收益均未验证，不属于当前默认能力。[DEV C8](dev.md#sec-2.2.16-c8) 的锚能量归一化 C7-N 与 detach 绝对能量门控当前 microbatch 序列内 PR 已实现为默认关闭的 `token_center_anchor_weight` / `token_center_pr_weight` 及相关阈值字段；不使用 M̄ 窗口，不乘 DDP world size。CPU 数值/mask/梯度、贡献对账、B=1/g=1、B=1/g=4 更新和配置恢复已有回归；C7-N 的 30 步 E1 虽恢复训练窗 std/局部能量，但全局与序列内 PR 均约 1.05–1.09，未通过秩联合验收；早期报告的“能量尖峰”已证实为无合格序列时的日志除零伪影。同开关 E0 已完成：E0/E1 held-out 图像 std=0.024/0.178、dead=40.6%/0%、PR=1.52/1.08、rank99=24/3，两臂均未通过联合验收；C7-N 提高能量但加剧集中。G1 显示 C7-N 全参数梯度范数约 0.1、与 recon/cross 在 shared core 近似正交，但与 psi_var/psi_h_var 代表层余弦约 −0.38～−0.50；逐损失 Adam 更新分解因量化状态不可安全移植而未完成。PR 的 E2 继续暂缓；G3 关闭 psi_var/h_var 后 held-out 图像 PR≈1.058、rank99=3，未解决集中，故不再沿该方向调权，转为 C10 直接弱方向谱形候选。`CenteredAnchorEnergyGate.lean` 只覆盖归一化零集/导数、能量门和复用的 PR 有限代数，不证明阈值、矩阵实际秩、参数梯度或训练收益。[DEV C9](dev.md#sec-2.2.16-c9) 的逐序列 top-\(r\) 锚谱插值已实现为默认关闭的 `token_c9_weight` 及 `token_c9_*` 阈值字段：\(r=\min(r_{99},r_{\max},16)\)、\(\eta=0.125\)、共同 \(1/d\) 平方误差与 token 加权，锚选择和在线能量门 detach；反向只注入所选固定特征基的一阶谱梯度，不是完整 eigh 导数，常数在线点没有谱一阶逃逸。原因码同时记录序列数与 token 数，并报告观测/合格 token、合格率及 \(r_{99}=1\) 的 top-1 能量占比。CPU B=1/g=4、严格 B=1/g=1 更新和配置恢复已有回归；Lean 只证明 β 能量保持、损失非负/零集、锚点残差/PR 恒等式及小 \(N\) 边界。C9-E1（0.3B/B=1/g=4/30 步，仅新增 `token_c9_weight=5`）已跑通，中位 step≈5.58 s、采样显存≈8 GB，但出现 grad norm≈1878 与 C9 贡献≈10.82 的 step17 瞬态；held-out 图像 PR=1.098/rank99=3、文本 PR=1.136/rank99=3，pooled 检索 1/32，未通过能量—秩联合验收，故不延长同一权重、不转默认。DDP 全局计数、完整重根次梯度、稳定重定权/有界化和跨模态对齐仍未验证，不替代 C7 的方向对应；当前 microbatch 内 token 加权，不乘 DDP world size，全局 token 计数仍需另行归约。

- **[DEV C10](dev.md#sec-2.2.16-c10) 弱方向地板（CPU 已实现，默认关闭；预检否决首轮训练）**：在当前序列可达秩 \(r=\min(16,N_g-1)\) 内，只对第 \(2,\dots,r\) 个在线特征值施加 \([\alpha-\lambda_i]_+^2/\alpha\)，不使用锚特征向量、不惩罚 top1，允许锚外新方向；默认 `token_c10_weight=0`、\(\alpha=0.02\)、`r_cap=16`，\(N_g\le2\) 不激活，零迹/非有限零旁路且不得记作健康。`WeakDirectionFloor.lean` 已证明非负/零集、\(h_\alpha(0)=\alpha\)、矩阵坐标导数 −2、达标区零导数、top1 独立与固定基二次型方向导数；**精确秩 1 时 \(Ru_i=0\)，经 \(\Sigma=R^\top R/N\) 到表示的梯度为零，因此不承诺零弱谱必然逃逸**。E1 GPU 预检中目标有活跃弱方向，但 `w=0.1` 全参数梯度范数仅约 0.00098/0.00093、shared 约 \(3.4\text{–}3.6\times10^{-5}\)，明显低于 PR 的约 0.02/0.0017，按预注册门禁未启动训练。eigh 旋转、DDP、训练收益与跨模态对齐仍未验证。[DEV C11](dev.md#sec-2.2.16-c11) 的 block5 中间层逐 token 余弦锚也已实现为默认关闭的 `token_mid_cos_weight`/`token_mid_cos_block`；Lean 只覆盖非零向量余弦与 masked 代数。30 步训练稳定且中间余弦下降，但 held-out 图像 PR=1.072/rank99=3、文本 PR=1.088/rank99=2、检索 1/32，故不转默认。默认 gauss/escape/higher 配方不变。
- **[DEV C12](dev.md#sec-2.2.16-c12) SSM 预归一化共模插值（已实现，默认 0；30 步未通过验收）**：`ssm_token_center=λ∈[0,1]` 时，每个 SSM 块在 `norm1` 前把有效 token 输入改为 \(x_i-\lambda c_b\)，其中 \(c_b\) 是该序列有效 token 的可微均值；残差主路、attention 块、M̄ 和损失均不变，λ=0 为旧路径，target/anchor/共享核心使用同一结构参数。`SSMTokenCentering.lean` 已证明非空有限集合上 \(T_0=\mathrm{id}\)、LN 前逐位置差分不变、均值乘 \(1-\lambda\)、λ=1 零和/幂等和常数输入为零；**这些性质不经过 LayerNorm、输入投影、递归扫描或完整编码器，不能推出最终秩、任务稳定、语义信息或配对恢复**。32 样本 eval-only 反事实中 λ=1 提高了图像/文本能量与部分 PR/rank99，但检索仍随机；固定 E1 batch 的 JEPA 预检显示 λ=1 明显增大任务损失和梯度，因此不得直接转默认。C12 的 λ=0.25、0.3B/B=1/g=4/30 步实验未通过联合验收：图像 PR=1.908/rank99=7 但 std=0.040/dead=10.55%，文本 PR=1.269/rank99=2，检索 1/32，故不转默认、不增大 λ；小 batch 只需当前序列至少两个有效 token，空序列/pad 由实现旁路。

详见 [§2.2.1](active.md#sec-2.2.1)–[§2.2.4](active.md#sec-2.2.4)、[§2.2.7](active.md#sec-2.2.7)、[§2.2.8.2](active.md#sec-2.2.8.2) 和 [§3.2](active.md#sec-3.2)。

### 2.2 累积矩 \(\bar M\)

对任一空间展平后的当前样本 \(X\in\mathbb R^{n\times d}\)，[aggregate](../model/cumulative_memory.py) 在 fp32 下计算

\[
\mu=\frac1n\sum_i x_i,\qquad
C=\sum_i(x_i-\mu)(x_i-\mu)^\top,
\]

其中 \(C\) 是**未缩放居中 Gram**，不是已经除以 \(n\) 的协方差；同时保存边际三阶、四阶中心矩之和 \(M_3,M_4\)。

两组矩 \((n_a,\mu_a,C_a)\)、\((n_b,\mu_b,C_b)\) 的 Chan 合并为

\[
n=n_a+n_b,\quad
\mu=\frac{n_a\mu_a+n_b\mu_b}{n},\quad
C=C_a+C_b+\frac{n_an_b}{n}(\mu_a-\mu_b)(\mu_a-\mu_b)^\top.
\]

- `window` 在每个 optimizer step 内累积 microbatch，提供该窗口的合并计数；它不是跨 step 无限增长的样本池。谱势、escape 与高阶损失读取 `observe` 返回的 `calib ⊕ window` 合并矩，而不是 EMA。token / psi / h 空间通过 `observe_valid_rows` 只收集 `valid=True` 行；空集合返回 \(n=0\) 的有限占位矩且不伪造单样本零向量，调用方必须按 \(n>0\) 和 `higher_valid` 门控。DDP 下空集合仍须进入同一 `observe`/`all_gather` 调用序列：一个 rank 全 pad 不能提前跳过通信，否则其他 rank 可能永久等待；各 rank 当前块先经精确 Chan 合并，再写入各自相同的全局 window/EMA。若某空间在本 step 至少进入一次 `observe` 且合并当前块 \(n=0\)，旧 EMA 非空，则 \(0<\alpha<1\) 时 fast/slow 仍按各自 \(\alpha\) 对旧矩做 step 级指数遗忘（\(n\leftarrow(1-\alpha)n\)，\(C,M3,M4\) 也乘 \(1-\alpha\)，均值不变），这不是新增伪样本；\(\alpha=1\) 按瞬时定义直接采用空块，旧 EMA 为空时保持 \(n=0\)。若该空间本 step 根本没有进入 `observe`（例如对应模块关闭），则没有 pending 更新，EMA 不变。每行是 token 位置，不是独立图像样本。旧 align/readout/pooled 空间已退出当前主路径，checkpoint 也拒绝这些旧空间；不能继续把其样本级 \(n\) 与 token 行数混写。历史侧 detach，只有当前 microbatch 的 \(C\) 等统计量带梯度（M2）；第 \(t\) 个 microbatch 看到的是当时的部分窗口，因此逐次局部梯度平均一般不等于对最终完整窗口损失整体求导。
- `ema_fast` / `ema_slow` 默认 \(\alpha_f=0.1,\alpha_s=0.01\)，供 Adapt-M5、可选 Δ 课程门控及离线诊断。默认 `adapt_gate_enabled=False`、`curriculum_use_mbar_delta=False`，所以它们不自动改变损失或课程推进，也不逐空间写 TensorBoard 曲线；需要时用 [diag_mbar.py](../dev/diag_mbar.py) 检查 checkpoint。EMA 槽中的 \(n\) 是加权合并的归一化计数，不是时间维度的独立有效样本量；矩阵 EMA 还含均值差交叉项，不能直接套用普通标量 EMA 的 M3/DS 结论。
- `eval`/推理只返回当前 batch 统计，不读不写历史（M4）。
- `calib` 与 `set_calibration` 接口仍保留，但训练入口没有周期性刷新校准时，不应当作默认已启用机制。Calib-R 的“合并 = 全量重算”以同一表示映射为前提；旧编码器历史矩与当前编码器新块合并，只是两个异构摘要的混合，不等于当前编码器对全集重编码。
- **M3/M4 完整度（memory format v3）**：每个 `window/ema_fast/ema_slow/calib` 槽保存 `higher_valid`，v3 token 槽还可保存 \(W,G,\mathrm{within\_valid}\)。新聚合与显式传入完整 \(M3/M4\) 的非空 calib 标记有效；空槽的零高阶矩已知，允许补零初始化。v3 严格拒绝缺少版本/valid 的 v1 及更早格式、非空槽缺少 M3/M4、非空槽 `higher_valid=False`，以及完全缺少 `memory_bank` 的 resume。v2 总矩 checkpoint 可迁移，但缺失的 W/G 被标记为未知，不能补零后声称序列分解完整。`mbar_enabled=False` 的合法空 bank 由全局 `enabled=False` 标记，可正常保存恢复。只加载模型权重的评估入口不受此限；丢弃统计后重新训练必须显式作为新运行。若显式移除 `memory_bank`，不得再以 `--resume` 续训；应作为新运行或仅走权重评估/诊断入口。运行时 observe 对未知高阶量保留防御性旁路：它们不进入 Pébay 合并，高阶损失及当前输入梯度为 0，二阶 \(n,\mu,C\) 照常参与谱、escape 和 EMA。
- **序列分解证据（只读，已接入）**：训练前向只要 M̄ 启用，就在每个 microbatch 按完整序列 mask 以 `no_grad` 计算 \(W=C_w\) 与非空序列数 \(G\)，经 `observe_valid_rows(..., sequence_decomp=...) → observe(..., within=(W,G))` 写入记忆；`token_within_weight>0` 时复用同一分解并保留其损失计算图。该只读状态不改变 total、梯度、PAC 或课程，TensorBoard 的重诊断展示仍受 `diag_every` 限制。window 对不相交完整序列精确累加 W/G，并由 \(B=C-W\) 重建含块均值差的组间 Gram；DDP 的 W/G 与总矩在同一次 all-gather 中归并。fast/slow EMA 分别对 \(W,G\) 做 \((1-\alpha)\) 旧值与 \(\alpha\) 当前 step 合并值的指数混合，\(B_\alpha=C_\alpha-W_\alpha\)；其中 \(N_\alpha,G_\alpha\) 是分数计数，不是独立序列数。`query_sequence_decomposition` 提供 window/EMA 的 detached 只读结果；TensorBoard 使用 `mbar_seq_{window,ema_fast,ema_slow}_{image,text}_*` 前缀，仅在训练前向的完整诊断步输出，首步 EMA 尚未 commit 属正常现象；eval 不查询或发布这些历史序列指标，避免把上一训练步的 window/EMA 当成当前评测批次。扁平行 observe、缺少完整序列分组或 v2 迁移的非空槽将 `within_valid=False`，不得用零 W 伪造 \(B=C\)；空槽返回 `None`。calib 只有总矩注入时同样未知。跨模态配对互协方差 \(C_{UV}\) 未实现，已知全局 \(C,\mu\) 不能反推它。详见 [§2.2.14.21](active.md#sec-2.2.14.21)、[§2.2.14.19](dev.md#sec-2.2.14.19)；合并、归一化相容性与当前块梯度的推导见 [§2.2.14.25](dev.md#sec-2.2.14.25)，其中 EMA 分解与控制反馈仍只作诊断，不是训练目标或收敛证明。

详见 [§2.2.14.3](active.md#sec-2.2.14.3)、[§2.2.14.4](active.md#sec-2.2.14.4) 和 [§2.2.14.16](active.md#sec-2.2.14.16)。

### 2.3 反塌缩损失的真实口径

| 项 | 当前数学形式 / 行为 | 注意事项 |
|---|---|---|
| 标准差 | \(\sigma_j=\sqrt{\max(C_{jj}/n,0)+\epsilon_{\mathrm{std}}}\)，`std_from_moments` 的 \(\epsilon_{\mathrm{std}}=10^{-6}\) | 总体二阶矩口径；先截断负数值误差，epsilon 用于避免零方差处 sqrt 反向无穷 |
| 方差/逃逸 hinge | \(\mathrm{mean}_j\operatorname{relu}(\tau-\sigma_j)\) | `escape_loss` 默认 \(w=0.5,\tau=1\)；\(n<2\) 时乘 0 旁路。它是 onset 放大器，不保证单独排除所有塌缩 |
| 协方差去相关 | \(\sum_{i\ne j}\widetilde C_{ij}^2/d\)，\(\widetilde C=C/(n-1)\)，分母下限为 1 | **仍是 \(n-1\) 口径**；默认 `psi_h_cov_weight=0.3` 会使用，align/token 的 `cov` 仅作诊断。不得与谱势的 \(C/n\) 直接混写 |
| gauss 诊断 | \(\mathrm{mean}_j(C_{jj}/n-1)^2\) | 只约束边际二阶矩，不等于完整分布健康 |
| 谱势输入 | \(\Sigma=C/n\) 并对称化；gauss 直接走 Frobenius 恒等式，bures/logdet 求特征值 \(\lambda_i\)，bf16/fp16 在 eigh 前转 fp32 | 不预加 \(\epsilon I\)，保持 \(\Sigma=I\) 的精确零点；\(d<2\) 或 \(n<2\) 时返回 0 |
| `spectral_reg="gauss"` | \(\frac1d\|\Sigma-I\|_F^2=\frac1d\sum_i(\lambda_i-1)^2\) | 代码直接计算 Frobenius 形式，不做 `eigvalsh`；零集为 \(\Sigma=I\)。Lean 均值版零集命题只覆盖这一代数结论 |
| `spectral_reg="lower"`（可选） | \(\frac1d\sum_i[\operatorname{relu}(1-\lambda_i)]^2\)，与 bures/logdet 共用 fp32 eigvalsh | 零集为所有 \(\lambda_i\ge1\)，**不是** \(\Sigma=I\)；高能方向零惩罚，不限制能量上界、不去相关、不保证语义对齐。L8 核心代数已证；30 步短训仍有尖峰且图像低能量/dead 升高，故默认仍为 gauss，详见 [§2.2.11.8](dev.md#sec-2.2.11.8) |
| `spectral_reg="bures"` | \(\frac1d\sum_i(\sqrt{\max(\lambda_i,\epsilon)}-1)^2\)，\(\epsilon=10^{-6}\) | 非负，未 clamp 的理想零集也是 \(\lambda_i=1\)；clamp 改变极小特征值区域 |
| `spectral_reg="logdet"` | \(-\frac1d\sum_i\log(\max(\lambda_i,\epsilon))\) | **不是** \(\lambda-\log\lambda-1\)；损失可负，零点只要求 \(\det\Sigma=1\)，不唯一，不能声称各向同性零集 |
| 边际高阶 | \(\mathbf1_{n\ge2}\mathbf1_{\mathrm{higher\_valid}}\mathbf1_{n\ge5}\frac1d\sum_j(M_{4,j}/n-\kappa_4(n))^2\)，默认权重 0.1、`joint_gate=True`、`target_mode="plug_in"` | 默认 \(\kappa_4=3\)；`gaussian_plug_in` 用 \(3((n-1)/n)^2\)。\(n=2,3,4\) 与 \(m_2=1\) 联合不可达，故默认门控为 0；显式 `joint_gate=False` 只用于复现旧实验。只覆盖边际，不覆盖 copula |
| 秩自适应谱（可选） | \(L_r=(\|\Sigma\|_F^2-2\operatorname{tr}\Sigma+r)/r\)，\(r=\min(n-1,d)\)，`spectral_smallbatch_mode="rank_adaptive"` | 默认 `"full"`。只约束至多 \(r\) 个非零方向，不用 `epsI` 伪造零空间；r=0 返回 loss=0/valid=False，零迹 r>0 返回 loss=1/valid=False，由诊断层决定是否生成 INVALID。矩阵完整零集尚未全部 Lean 连接 |
| 迹归一化谱（可选） | `token_trace_norm_weight>0` 时 \(L_{\rm tn}=(d\|\Sigma\|_F^2-T^2)/((d-1)T^2)\)，\(\Sigma=C/n,T=\operatorname{tr}\Sigma\)；`escale`、DDP world-size 与原谱项相同 | 默认 0。只约束相对集中，尺度不变；均匀正谱为 0，不要求 \(\Sigma=I\)。\(T\le10^{-12}\)/非有限或 n<2 时零旁路且 valid=False；不能替代 escape 的幅度约束。核心代数见 `TraceNormalizedSpectral.lean`，一般零集逆命题、矩阵接口与全部导数未形式化。w=0.05 的 100 步实验提高训练窗 PR、降低 top-1，但 std 同步下降，held-out 换图 CE/检索未改善，故保持默认 0；不得把 PR 上升单独称为反塌缩成功，详见 [§2.2.11.6](dev.md#sec-2.2.11.6) |
| 最小 PR 铰链（可选） | `token_mpr_weight>0` 时对与 gauss 相同的 `calib⊕window` 矩计算 \(\mathcal C=\|\Sigma\|_F^2/T^2\)、\(T=\operatorname{tr}\Sigma\)，\(L_R=[\operatorname{relu}(\mathcal C-1/r)]^2\)，\(r=\min(d,n-1,r_{\rm cap})\)，默认 `r_cap=32` | 默认 0。只约束 \(PR=T^2/\|\Sigma\|_F^2\ge r\)，达到后零惩罚，不要求 \(\Sigma=I\)、不约束绝对能量。`n<3/r<2/T<=eps/非有限` 时零旁路且 valid=False；`token_mpr_pr_*` 仅在有效时记录。C5.4–C5.6 有限谱代数已证，动态 r/autograd/收益未证。2026-12-06 的 w=0.3、r_cap=32、30 步实验中图像 held-out PR≈3.93 但 std≈0.0090、dead=99.22%，且后期 JEPA/cross_pred≈1.3，故否决 A1、不进入教师 A2、不转默认；详见 [§2.2.16 C5](dev.md#sec-2.2.16-c5) 与 [报告](../experiments/2026-12-06_min-pr-hinge/README.md) |
| 活跃维相关谱（可选） | `token_corr_weight>0` 时取 \(\mathcal A=\{i:\Sigma_{ii}>\epsilon_\sigma\}\)、\(m=|\mathcal A|\)，计算 \(R_{ij}=\Sigma_{ij}/\sqrt{\Sigma_{ii}\Sigma_{jj}}\) 与 \(L_{\rm corr}=\sum_{i\ne j\in\mathcal A}R_{ij}^2/[m(m-1)]\)；`escale`、DDP world-size 与原谱项相同 | 默认 0，\(\epsilon_\sigma=\) `token_corr_var_eps=1e-8`。逐维正尺度不变，只去相关活跃坐标；**不约束绝对方差、死维、非线性独立或跨模态配对**。n<2/d<2/m<2/非有限时零旁路，日志 `token_corr_m_*`、`token_corr_valid_*`；动态活跃集在阈值处不保证光滑，m 小时估计噪声大，精确常数点不能自行逃逸。CR1–CR4 已由 `CorrelationSpectral.lean` 验证，自动微分/参数梯度/收敛/收益未证。w=0.05 的 100 步实验降低 ckpt 相关矩阵集中度，但未改善绝对谱、source CE、候选排名或 pooled 检索，故保持 0；详见 [§2.2.11.7](dev.md#sec-2.2.11.7) 与 [报告](../experiments/2026-12-06_correlation-spectrum/README.md) |
| token within/between | \(C_w=\sum_gC_g\)，\(C_b=\sum_gn_g(\mu_g-\mu)(\mu_g-\mu)^\top\)，\(C=C_w+C_b\) | 局部及跨 microbatch/DDP 的 window、fast/slow EMA 均提供只读 \(W/B/N/G\) 诊断，不进入 total；`token_between_weight` 及 between 训练组装已删除。`token_within_weight>0` 时只启用当前 microbatch 的 \(C_w\) rank-adaptive 项（默认 0；2026-12-06 的 0.3B/B=1/g=4/30 步、w=0.3 替换全局 gauss 实验减少了大幅梯度尖峰并使 JEPA/cross_pred 平滑，但 held-out PR≈1.35/1.75、32 候选 context top-1=0/32、source/pooled 无正确 own 优势，故不转默认，详见 [实验报告](../experiments/2026-12-06_within-sequence/README.md)）；EMA 的 \(G\) 是分数计数，\(B_\alpha\) 不是真实样本并集的精确组间 Gram，也不得直接当作 \(B=1\) 下可估计的跨序列训练信号 |
| 均匀性 / readout 均匀性 | 旧 align/readout 向量两两距离排斥 | 已退出当前训练主路径，配置/日志零值不表示仍在计算。若未来恢复，零向量/非有限输入的训练贡献为 0 且诊断 INVALID，该 0 不是健康 |
| score 锚 | \(\operatorname{mean}_{B,L,d}\|z+(1+\sigma^2)s_\psi(z,\sigma)\|^2\)，在干净 \(z\) 上评估，\(s_\psi\) stop-gradient，无额外 \(\sigma^2\) 外层权重或 valid mask；另有 DSM 在 \(z+\sigma\epsilon\) 上训练 score 头 | 理想平滑高斯 score 下方差零点为 \(c=1\)，不再是 \(c+\sigma^2=1\)；对共同 \(\delta_\mu\) 的理想单坐标导数正比于 \((1+\sigma^2)\mu-z\)，实际 mean 的逐元素表示导数另除以 \(N=BLd\)，共享参数梯度还需 \(J_{z,\theta}^\top\)。\(\mu=z=0\) 时表示导数为零，非零 \(\mu\) 也只给共同平移、不给实例区分；\(z=(1+\sigma^2)\mu\) 不是稳定点。不证明近似 score 收敛或排除 delta/共同均值塌缩；见 [§2.2.14.24](dev.md#sec-2.2.14.24)。速度与 score 共享主干/输出头，但 \(t\) 走 `time_embed`、\(\sigma\) 走独立 `sigma_embed`，二者不共用条件 MLP；旧 checkpoint 的 sigma 从 time 复制迁移，旧优化器动量在迁移时重置，见 [§2.2.14.23](dev.md#sec-2.2.14.23) |

默认 `spectral_reg="gauss"`，`token_spectral_weight=0.3`，只在有效 token Z 上计算一次谱势，不再有 align 投影空间分支。escape 与高阶项也作用于该 token 空间；旧 `spectral_weight` 不再被读取，也不与 `token_spectral_weight` 合并。总损失中若干反塌缩项还乘 `ddp_world_size()`，修改分布式损失尺度时必须同步核对 [losses.py](../training/losses.py)。

`z_std_img/z_std_txt` 与 `token_std_*` 只把有效 token 行作为观测样本；有效行数 \(n<2\) 时返回 `INSUFFICIENT_N_LT_2`，空集合返回 `NO_VALID_*`，不得把单样本的零标准差写成有效健康数值。IPR 仅是只读诊断，要求 \(n\ge3\) 且非零居中迹；诊断 token 缓冲每 optimizer step 清空，只包含本 step 已执行的完整诊断前向所采集的 detach 有效行，不参与任何损失。

**不能推出的结论：**

- \(\rho'(0)\ne0\) 不等于 \(dL/dX\ne0\)，更不等于编码器参数梯度非零。
- 精确常数批上 \(X(t)=X+tV\) 的中心化协方差满足 \(C(X+tV)=t^2C(V)\)，故 \(dC/dt|_{t=0}=0\)。
- 对合并后的 gauss 谱损失，令 \(A=C/n-I\)、\(\mu\) 为合并均值，则当前块第 \(i\) 行的梯度正比于 \((x_i-\mu)^\top A\)。历史 \(C\) 能改变 \(A\)，但不能保证当前残差、编码器 Jacobian 或参数梯度非零；\((C-I)u\ne0\) 只是矩阵算子结论。
- Chan/Welford 精确还原有限并集，不等于总体协方差、峰度或梯度的无偏估计。独立高斯样本下可直接计算 \(\mathbb E[C_{jj}/n]=(n-1)/n\)、\(\mathbb E[M_{4,j}/n]=3((n-1)/n)^2\)（解析统计核算，未在本仓库做概率论 Lean 形式化）；token 相关和非高斯分布不能套用该公式。
- 总协方差混合序列内部变异与序列均值组间变异：\(C_{\mathrm{total}}=C_w+C_b\)。当前前向可独立计算局部 \(C_w/C_b\) 诊断，between 训练损失已移除，所以 total 或 within 健康仍不能推出跨样本信息保持；序列均值差也可能携带合法语义。严格 \(B=1,g=1\) 时 \(C_b=0\)，该分解不提供跨样本新信息或新梯度；按位置跨样本中心化是另一种统计，见 [§2.2.14.18](dev.md#sec-2.2.14.18)、[§2.2.14.19](dev.md#sec-2.2.14.19)。
- 完整 \(C=I_d\) 要求 \(n\ge d+1\)；\(n\ll d\) 时 gauss 的正损失含秩亏结构下界 \(1-r/d\)，不能直接当作训练失败。健康断言使用 `PASS/FAIL/INVALID/SKIP`：必需证据缺失、样本不足、零迹、零向量或 NaN/Inf 均不得通过；跨模态平均不能掩盖单侧失败。
- **配对 HSIC（默认关闭）**：`paired_hsic_weight>0` 时，把当前 optimizer window 内每条 paired sequence 的有效 token masked mean 作为 \([G,d]\) 集合摘要，计算 RBF 核的有偏 V-statistic \(\operatorname{tr}(K_cL_c)/(G-1)^2\)，total 加入 \(-w\widehat{\mathrm{HSIC}}\)。历史 microbatch detach、当前块带梯度；每步清空，不入 checkpoint/EMA，不做 DDP 配对归并或 world-size 缩放。`G<paired_hsic_min_pairs`（默认 3，至少 2）或任一侧核矩阵近常数时损失为 0；`paired_hsic` 日志是负值，`paired_hsic_value` 是原始统计。默认带宽为 detach 的窗口平方距离中位数。它不是无偏 HSIC、语义对齐或单独反塌缩证明，也不保证正确配对优于置换；Lean 只验证 \(G=2\) 闭式与零集。100 步高/低权重实验均未显示正确配对 HSIC 优于置换，高权重还出现主任务尖峰与图像谱集中，因此默认保持 0，详见 [§2.2.14.19](dev.md#sec-2.2.14.19)、`PairedHSIC.lean` 和 [实验报告](../experiments/2026-12-05_paired-hsic/README.md)。
- **按内容位置 pooled 的实验谱（默认关闭）**：`token_pos_spectral_weight>0` 时，按当前 rank-local optimizer window 的 \(n_q,\mu_q,W_q\) 计算 \(\nu=N-Q\)、\(r=\min(d,\nu)\)、\(\Sigma=W/\nu\)，使用与秩自适应谱相同的 \((\|\Sigma\|_F^2-2\operatorname{tr}\Sigma+r)/r\)；图像/文本等权平均，历史 detach、当前块带梯度，不乘 DDP world size，不入 EMA/calib/checkpoint。\(\nu=0\) 或空窗口精确零并标记 invalid；它与只读诊断的 \(W/N\) 不同，也不是逐位置等权或每个位置分别各向同性。2026-12-05 的 0.3B/B=1/g=4/100 步、w=0.005 实验未改善位置谱或换图 CE，主任务略差，故保持 0，不转为默认。秩上界与空窗口已有 Lean 证据，完整零集/矩阵谱支撑和全部导数未证，见 [§2.2.14.18](dev.md#sec-2.2.14.18) 与 [实验报告](../experiments/2026-12-05_position-spectral/README.md)。
- **配对窗口对称对比（默认关闭，短程无配对收益）**：`paired_contrast_weight>0` 时，把当前 rank-local optimizer window 内每条 paired sequence 的有效 token masked mean 做 L2 归一化，以 \(s_{ij}=u_i^\top v_j/\tau\) 计算双向 InfoNCE。G<2 或当前块无有效配对时精确零；历史 detach、仅当前块对应行/列反传，损失按 \(2G\) 归一化，因此 B=1/g>1 是部分窗口目标的逐步部分导数，不等价于最终完整窗口整体求导。不跨 rank/step 收集负源、不乘 world size、不入 checkpoint/EMA。可选线性 warmup 由 `paired_contrast_warmup_steps` 控制。该 masked-mean 只作辅助统计，不进入 JEPA/reader/decoder 主路径，不是独立 CLS 头或 token 对应目标。PC1–PC3 已由 `PairedContrastive.lean` 验证非负、全相等 \(\log G\)、正确 logit 最大时更小及 G=2 相等点 ±1/2 导数；不证明编码器参数梯度非零、假负例语义、检索泛化或收敛。Flickr-only 100 步 baseline 的 32 对检索 top-1=1/32、own−other cosine≈\(9\times10^{-5}\)。随后 w=0.05/τ=0.07/warmup=100 的同规模实验把训练窗口 own/other cosine 提高到约 0.95，但 held-out top-1 仍为 1/32、own−other≈\(-2.1\times10^{-5}\)，换图 ΔCE 未改善，故保持默认 0，不继续调权或扩大 B。详见 [§2.2.14.19](dev.md#sec-2.2.14.19)、[Flickr 消融报告](../experiments/2026-12-05_flickr-paired-data/README.md) 与 [paired-contrast 报告](../experiments/2026-12-06_paired-contrast/README.md)。
- 图像与文本各自的 \(C_{UU},C_{VV}\) 不能恢复配对互协方差 \(C_{UV}\)。\(C_{UV}\approx0\) 只表示线性不相关，不证明没有共享语义；最大化其 Frobenius 范数或直接令其趋于单位阵都不是已验证的对齐目标。
- **按内容位置 \(q\) 的诊断是另一种分组，不是序列内 \(W\)**：`token_pos_{img,txt}_*` 在完整诊断步按有效内容序号 \(q\) 对齐，跨本 step 的 microbatch 做 rank-local Chan 合并，得到 \(W_q=\sum_q\sum_i(z_{iq}-\mu_q)(z_{iq}-\mu_q)^\top\)。在只读模式下它 `detach`；若默认关闭的位置谱损失开启，则复用同一窗口并保留当前块梯度。两种模式都不进入 M̄ EMA/calib/checkpoint，也不做 DDP 全局归并；因此不能与 DDP 全局 \(C\) 直接组成已验证的恒等式或健康结论。日志采用 token 加权 \(W_q/N\)，不是逐位置等权谱；`token_pos_*_rank_r` 记录 \(r_q=\min(d,\sum_q\min(d,\max(n_q-1,0)))\) 这一秩上界，不是 PR/d 的归一化自由度，也不证明这些方向非零。严格 \(B=1,g=1\) 时各 \(n_q=1\)、\(W_q=0\)、\(L_2=0,r_q=0\)，证据为 INVALID；\(B=1,g>1\) 时只含跨 microbatch 的同位置变化，不是当前单序列内部多样性。详见 [§2.2.14.18](dev.md#sec-2.2.14.18)。
- bures/logdet 在简并/重复特征值处的特征向量选择不唯一，其次梯度和编码器梯度需单独分析；gauss 的 Frobenius 实现不经过特征向量分解。
- 零集等价、Lean 代数命题和训练动力学等价是三件不同的事；谱势是否加速逃逸必须由真实编码器实验验证。
- 严格 \(B=1,g=1\) 仅使**本 rank 当前 microbatch 的样本级 singleton 协方差**恒为零；该结论适用于旧 align/pooled 向量或任何每序列仅一行的空间，不适用于通常仍有多个有效位置的 token/psi/h。window/calib、梯度累积、DDP 合并后的矩不必为零，无偏样本协方差在 \(n=1\) 时无定义。输入特定目标回归只有在目标同空间且不匹配、读出/编码器雅可比非零时才有指定方向的梯度；常数编码器即使误差很大也没有参数梯度。纯距离/时间 hinge 在完全重合点的一阶导数为零；时间差分目标需要真实的外部目标差分，且共享编码器的两帧梯度可能因 \(J_0=J_1\) 或相同输入而抵消。noisy score 的单次噪声非零不推出对称平均非零，也不推出真实参数梯度非零。上述均不是训练收敛或语义恢复保证，详见 [§2.2.14.24](dev.md#sec-2.2.14.24)。

详见 [§2.2.8](active.md#sec-2.2.8)、[§2.2.10](active.md#sec-2.2.10) 和 [§2.2.14.8](active.md#sec-2.2.14.8)。核谱势、GSP、MMD 等仍有开放问题的候选理论在 [dev.md](dev.md)；共享 M̄ 掩盖塌缩等明确否定结论在 [archive.md](archive.md#sec-2.2.14.15)。

### 2.4 PAC 与课程门控

- PAC 默认开启，按归一化训练步调整锚模态概率 \(p(t)\)，并用 \(p\) 与 \(1-p\) 缩放锚/新模态损失；这不是逐样本严格跳前向，损失加权与真正单模态前向的梯度等价性未形式化。旧“只记录 p、不参与损失缩放”的审计只对应当时实现，已归档，不能用于当前判断。
- 主课程标签为 S1 → S2 → S3；S2 在 \(\rho\) 移除后**没有独立训练内容**，只是兼容标签。S4/Flow 通常是冻结编码器后的独立训练阶段。
- 默认动态门控用目标表征的质心漂移 `drift` 判断平稳：当前实现先对每条序列的有效 token 求 masked mean，再对 batch 求均值，得到 \(d\) 维质心；全 pad 序列贡献零向量，因此仍需结合 valid/空序列比例解释，不能把零质心直接当真实平稳。`drift < curriculum_eps` 可提前进入 S3；`drift=None` 只表示不满足提前条件，到 `curriculum_max_s1_frac` 仍强制推进。该门控是调度启发式，不是平稳证书。
- `curriculum_use_mbar_delta=False` 时，快慢记忆差不参与推进；开启后它与质心漂移条件合取，只可能更保守地延迟提前推进。这只证明调度逻辑更严，不证明 \(\Delta\) 能可靠识别真实平稳。
- `psi_change`（consist/nontriv/gen）在进入 S3 前为 0；`psi_read` 与 `psi_reg` 使用各自的 early scale。`flow_in_pretrain=False` 时主预训不计 Flow。
- 已证的是门控规则的不误提前、有界回退等安全性质，以及固定系数/漂移下界下的部分课程结论；完整四阶段必要性、\(\varepsilon\)-平稳充分性、随机梯度收敛和最优解非 Cauchy 并未全部证明。
- “更新响应指南针”仍是 [§2.2.14.20](dev.md#sec-2.2.14.20) 的候选框架：当前没有保存更新前后探针损失、逐目标 \(g_k^\top u\) 或响应 EMA，也没有用它们调整损失/PAC/课程。旧梯度不是当前梯度，不能直接累积后作为当前更新方向；任何响应反馈都需先只读验证，再有界、一步滞后并支持故障回退。

详见 [§3.4](active.md#sec-3.4) 和 [§3.4.2](active.md#sec-3.4.2)。

## 3. 算子、SSM 与推理

### 3.1 \(\Psi_{h_{b\ell}}\) 的当前结构与损失迁移

[PsiLayer](../model/operator.py) 已改为**逐 token** 推断 \(h_{b\ell}=H(z_{b\ell})\)，不再沿 \(L\) 池化；\(a_{b\ell},b_{b\ell},g_{b\ell}\) 也各自为 \([B,L,d]\)。有效位由 `valid` 给出，pad 的 \(h\) 置零，算子输出在无效位置恢复为调用前 \(z_0\)。未传 valid 时全部位置视为有效；当前 `psi_losses` 的训练调用把图像/文本 valid 贯穿到算子、observe、stop/readout、consist 和 nontriv。

\[
a_{b\ell}=\delta+(1-\gamma-\delta)\operatorname{sigmoid}(a_{\mathrm{raw},b\ell}),
\qquad g_{b\ell}=\operatorname{sigmoid}(g_{\mathrm{raw},b\ell}),
\]

默认 \(\delta=0.05,\gamma=0.10\)，故 \(a_{b\ell}\in(\delta,1-\gamma)\)。

1. **瞬态段**：默认 \(m=2\)，执行含门控的非线性更新；`psi_residual="none"` 时增量为 \((a-1)\odot z+b\)，`"mlp"` 时增加连续残差网络。
2. **渐近段**：默认 \(N=16\)，每个 token 的 \(a_{b\ell},b_{b\ell}\) 在一次调用内固定，但不同 token 可以不同：
   \[
   z_{b\ell}^{(k+1)}=a_{b\ell}\odot z_{b\ell}^{(k)}+b_{b\ell},\qquad
   z_{b\ell}^{(N)}=a_{b\ell}^N\odot z_{b\ell}^{(0)}
   +\sum_{j=0}^{N-1}a_{b\ell}^j\odot b_{b\ell}.
   \]
   实现把 \(B,L\) 展平为扫描行，每行有自己的固定系数，再用关联扫描/融合后端并行计算。\(N\) 是扫描步数，不是输入序列长度；\(B\cdot L\) 个扫描行不是独立样本数。`SharedZBoundary.lean` 的 `tokenwise_affine_coeff_fixed` 只证明“每位置系数跨扫描步固定”，不允许在第 \(k\) 步重新计算 \(h(z^{(k)})\)。
3. 当前 `psi_losses` 已把 readout/stop/consist 改为有效 token 的逐元素 MSE，psi 输出与 \(h\) 的 M̄ 只观察有效行，nontriv 使用同一 valid；空集合返回有限零并由 \(n>0\) 门控矩项。这里的 \(n\) 是有效 token 行数，所以 \(h\) 的“方差/协方差”是 token 级边际统计，不是旧 \(h\in[B,d]\) 的样本级统计。`psi_gen` 也向图像/文本解码器传递相应 valid。上述只说明公式与接线口径，不证明训练稳定或语义健康。
4. 谱夹层保证每个固定系数线性骨架的逐维收缩与扫描稳定；不能直接据此宣称任意状态依赖、带 MLP 残差或跨调用反馈的完整系统自动全局收缩。逐 token 化改变了 \(h\) 的统计单位与条件信息，但不改变固定 \(a,b\) 的仿射递推代数。

详见 [§3.7.3](active.md#sec-3.7.3)、[§3.8](active.md#sec-3.8) 和 [§3.9](active.md#sec-3.9)。

### 3.2 编码器 SSM 与可选选择性扫描

手写 `SSMBlock` 对输入序列使用 \(a_t\in(\delta,1-\gamma)\) 的对角递推和关联扫描，块外还有残差与 MLP。这里的 \(a_t\) 可随位置输入变化，不能与 \(\Psi\) 渐近段“一次调用内固定 \(a_h\)”混为同一个定理。可选 `ssm_token_center=λ`（默认 0）在 `norm1` 前按有效 token 去除 \(λc_b\)，只改变扫描分支输入；其有限代数与边界见 [C12](dev.md#sec-2.2.16-c12)，不属于谱夹层或收敛定理的一部分。

`ssm_selective=False` 是默认路径；为 `True` 时使用 ZOH 选择性扫描后端，其连续参数 \(A<0,\Delta>0\) 给出 \(\bar A=\exp(\Delta A)\in(0,1)\)。\(\Delta\) 的上下界与谱正则用于接近目标夹层；融合 CUDA kernel 不可用时回退到同一递推的 torch 实现。详见 [§3.7.4](active.md#sec-3.7.4)。

## 4. Flow、score 与解码

### 4.1 连续流匹配

对目标潜变量 \(z_1\) 和独立噪声 \(z_0\sim\mathcal N(0,I)\)，当前使用线性插值

\[
z_t=(1-t)z_0+t z_1,\qquad u_t=z_1-z_0,
\]

并回归

\[
\mathcal L_{\mathrm{flow}}
=\mathbb E\|v_\psi(z_t,t,c)-(z_1-z_0)\|^2.
\]

给定 `target_valid` 时，实际实现采用有效 token 的全部 \(d\) 个元素之和除以 \(N_{\mathrm{valid}}d\)；空有效集合返回与预测相连的精确零。它与 JEPA 的“先逐位置余弦、再除以 \(N_{\mathrm{valid}}\)”不是同一归一化。若跨 microbatch 汇总，仍需区分有效元素加权与 microbatch 等权。`MaskedJepaLoss.lean` 的 `maskedElementMean` 只证明该有限集合归一化与空集合代数。

这是独立耦合的直线概率路径，**不是**已经完成 minibatch OT 配对的 OT 耦合。条件流的 \(c=Z_s\) 是源模态 token，`source_valid` 标记有效 K/V；速度场以当前目标查询 token 读取源 token，不再先把源序列压成全局向量，\(L_q\) 与 \(L_s\) 独立。无条件生成时不需要 \(c\)。训练 Flow 阶段使用 EMA 目标 \(z_1\)、online 条件 \(c\)，而推理条件也走 online 编码器；旧文档所述“训练 online / 推理 target 不一致”已不符合当前 `_forward_flow` 与 `conditional_generate`，pretrain 内的无条件/条件 Flow 也已分别传入 target/source valid。score/DSM 路径目前仍未接收 valid，不能把 Flow 的有效元素归一化套用到 score。

推理求解 \(dz/dt=v_\psi(z,t,c)\)，默认 Euler：

\[
z_{k+1}=z_k+\Delta t\,v_\psi(z_k,k\Delta t,c).
\]

`flow_enabled=True`、`flow_cond_enabled=True` 是字段默认；`flow_in_pretrain=False` 时主预训不计算 Flow，独立 Flow 阶段冻结编码器并拟合静止的目标潜分布。详见 [§4.1.1](active.md#sec-4.1.1)–[§4.1.4](active.md#sec-4.1.4)。

### 4.2 推理软投影不是流形保证

当前图像、文本和条件生成都会用解码器读出权重 \(W\) 构造软投影。对 \(W\) 做 SVD，取数值秩内右奇异向量 \(V_r\)，令

\[
P_z=V_rV_r^\top,\qquad v\leftarrow P_zv.
\]

它把速度/状态投到读出权重的行空间，计算为 \(vV_r\) 后再乘 \(V_r^\top\)，无需显式保存大矩阵。\(P_z\) 对称幂等，但：

- 任意幂等投影的不动点集不等于真实可解码流形；
- 尚未证明多步 Euler 轨迹始终可解码；
- 一阶 retraction 的几何桥接和二阶误差界仍有缺口。

因此只能称“读出子空间软投影”，不能宣称“全程严格落在真实文本/图像流形上”。详见 [§4.1.7](active.md#sec-4.1.7)。

### 4.3 解码与离散读出

- 图像/文本解码器先做位置混合，再由线性读出头产生输出；文本用交叉熵，推理 argmax 或温度采样，图像由连续解码器输出。解码器只能消费共同 Z 及由 reader/轨迹派生的同维状态；当前文本解码器的 `valid` 只应用于与目标查询等长的 Z，不能误传给长度不同的图像源。跨模态变长读取应由 `CrossModalReader` 完成，而不是直接把 \(L_I\) 的图像 Z 当 \(L_T\) 文本 Z 解码。
- 线性超平面读出一般**不是**欧氏最近邻码本，不能用 \(\|Z-E(T)\|^2\) 代替真实重编码失真。
- 没有 VAE/KL 项；确定性编码器下不能把 ELBO 当作当前目标。离散 token 率由词表和各模态长度形成架构约束，不是显式码率损失；\(L_I\ne L_T\) 后也不能再共用同一个 \(L\) 或 \(\mathcal V^L\) 描述全部模态。
- 当前 `training/losses.py` 中已没有可核对的 Flow 端点采样重建分支，不能继续声称“端点采样重建已训练解码器”。端点鲁棒性与联合解码训练仍是 [§2.2.16](dev.md#sec-2.2.16) 的开放问题。

详见 [§4.2](active.md#sec-4.2)。

## 5. 未形成当前闭环的部分

§5 的“解码 → 重编码 → 创新 \(e\) → 状态/参数修正”仍是概念性闭环，训练入口没有完整实现外部观测器 \(K\) 和硬反馈。软自洽误差 \(e_{\mathrm{soft}}=\hat Z-E(g(\hat Z))\) 即使为 0，也只说明近似可逆/自洽，不证明世界描述正确；硬反馈的正确性锚需要真实外部观测或客观验证器。

命题 10 仅证明：有限源集到码本的映射存在碰撞时，**存在**某个点使重编码反馈非零；不保证当前样本、几乎处处或每个输入都非零。完整内容在 [§5](dev.md#sec-5)。

## 6. 默认状态速查

下表只用于快速判断机制是否进入默认路径；实际数值以 [config.py](../model/config.py) 和所用 preset/CLI 为准。

| 机制 | 字段默认或实际状态 |
|---|---|
| 单一共享 JEPA predictor、\(d\) 维共享 core、target-query reader | 已接入训练前向；tiny/CPU 单样本前反向本次实测通过，完整变长/DDP/恢复仍需验证 |
| JEPA / 自重建 / 条件 reader / PAC / 课程 | 配置开启；条件文本 CE 只监督实际替换且有效的位置，图像 MSE 仍按全图像素归约 |
| 旧等长交叉掩码、DINOv3 全局 align、CLS/readout 锚 | 模型、训练 total 与配置字段已移除；旧 checkpoint cfg 字段恢复时过滤，旧权重仍按不兼容规则拒绝 |
| gauss 谱势、escape、边际四阶 | 配置开启；统一观察有效 token Z，只由 `token_spectral_weight` 控制谱势权重 |
| \(\bar M\) window、fast/slow 矩 | 开启；快慢差按需供门控或离线诊断，默认不写逐空间 TB 曲线 |
| adapt gate、M̄ Δ 阈值参与课程 | 关闭；Δ 仅为启发式尺度差，非平稳证书 |
| 逐 token \(\Psi\)、固定逐位置系数扫描 | 已接入有效 token 损失与统计；MLP 残差关闭，token 行数不是独立样本数 |
| 手写对角 SSM | 默认；`ssm_selective=False` |
| 逐 token 条件 Flow reader / score 头 | Flow 已传 source/target valid；主预训 Flow 默认门控为 0；score/DSM 尚无 valid mask |
| 课程动态推进与最大步强制回退 | 开启 |
| 核谱势、GSP、CARO、Looped、STH、液态、ZHierarchy、可选 pooled readout | 未启用但仍有开放问题或候选价值，见 DEV |
| \(\rho\) 压缩、私有 M、统计调制、旧跨模态 codec、跨模态 \(\rho\) 联合选材 | 实现删除且历史推导/注记已归档；重新研究需新提案 |
| RFM、reflow、外部 verify 自举、完整自反馈观测器 | 未作为当前默认训练路径，见 DEV |
| 共享 M̄ 作为健康判据、状态依赖液态渐近扫描、硬量化 | 明确否定 / 禁止，见 archive |

## 7. 修改数学文档时的最小流程

1. 先读本文件，再按任务读取 `active.md` 的对应 § 和直接相关源码；不要默认通读 `active.md`、`dev.md` 或 `archive.md`。
2. 已决定实现的改进，完整推导写入 `active.md`，标明公式、前提、小 batch 行为、三档代价和 GPU 路径；核心命题先通过 Lean。探索性候选先写入 `dev.md`。
3. 若改变实际损失口径、零集、训练/推理解耦、默认开关或证明结论，同步更新本文件与 `math.md` 的状态索引。
4. 机制移除、默认关闭或转为备选后，按最终证据分类：仍有潜力或开放问题则移入 `dev.md`；明确否定、违反硬约束、已排除或仅余历史价值才移入 `archive.md`。保留原 § 编号与迁移原因，不要在多个文件重复维护同一推导。
5. 代码注释可继续写 `math.md §x.y`；由 `math.md` 的路由表定位分册。新增可点击链接时直接指向 `active.md`、`dev.md` 或 `archive.md` 的 `#sec-x.y`，不要再使用易漂移的 `math.md#L行号`。
