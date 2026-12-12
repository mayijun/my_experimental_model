"""全仓配置单一事实源：模型结构 + 损失权重 + 训练编排默认值。

历史上模型超参在本文件、训练编排默认值在 `training/train_config.py`，两处易漂移。
现合并到本文件：
* `MJEPAConfig` + `PRESETS` + `build_config`：模型结构 / 损失权重（math.md 契约）。
* `TrainDefaults` + `DEFAULTS`：训练编排默认值（步数 / batch / lr / 优化器 / 数据源 / 落盘）。

`training/train_config.py` 仅保留向后兼容的 re-export，不再定义默认值。
入口脚本（AutoDL / dev 冒烟）一律只覆盖「环境 / 规模特异」项，其余不传 → 自动取本文件默认。

修改任意字段即可在「冒烟验证」与「大规模训练」间伸缩；PRESETS 只是常用起点。
"""

import math
from dataclasses import dataclass


@dataclass
class MJEPAConfig:
    """多模态 JEPA 的超参。"""

    image_size: int = 32       # 输入图像边长（H == W）。
    patch_size: int = 8        # 每个 patch 的边长。
    image_channels: int = 3    # RGB。
    dim: int = 128             # 共同 Z、关系核心、预测器与解码器宽度 d。
    depth: int = 4             # 两个模态解码器的层数。
    heads: int = 8             # 注意力头数（必须同时整除 hidden_dim 与 dim）。
    mlp_ratio: float = 4.0     # 前馈隐层宽度 = 所在模块宽度 * mlp_ratio。
    hidden_dim: int = 0        # 模态前端宽度 d_hidden；0 表示与 d 绑定。
    frontend_depth: int = 2    # 每个模态在 Z 投影前的前端层数。
    core_depth: int = 2        # d 维共同 Z 关系核心层数；0=仅保留 Z 投影。
    core_attn_layers: int = 1  # 核心 hybrid 中前若干层 attention。
    # C169：仅 d 维关系核心 attention 与两个跨模态 attention reader 的 Norm 位置。
    # pre=旧行为；post=残差相加后 Norm。SSM/前端/decoder/Flow reader 不在此开关范围。
    relation_norm_position: str = "pre"
    # C193：同一配对 batch 照常前向，只按 optimizer step 限制参数/EMA 更新。
    # all=旧行为；text/image=固定单一侧；cycle=按全局 step 循环 pattern；
    # phases=按 text:100,image:100,joint:300 的持续步数顺序切换。
    # 不改损失、前向、M̄ 观测或 requires_grad；非活动梯度置 None 以跳过 AdamW weight decay。
    modality_update_mode: str = "all"
    modality_update_pattern: str = "text,image,joint,joint"
    modality_update_schedule: str = "text:100,image:100,joint:300"
    backbone: str = "hybrid"   # 前端 / 核心 / 解码器主干：transformer / mamba / hybrid。
    attn_layers: int = 2       # 前端 hybrid 下前 attn_layers 层为注意力，其余为 SSM。
    share_trunk: bool = False   # 图文共享同一个 d 维 Z 关系核心；前端仍按模态独立。
    embed_factor: int = 0       # 文本词嵌入低秩分解维 F（0=关闭）。
    text_embedding_init: str = "random"  # random|llada_pca；只初始化，不加载 LLaDA 主干。
    text_embedding_init_path: str = ""   # llada_pca 的 .pt（含 right/left_vectors/eigenvalues）。
    text_embedding_projection: str = "random_orthogonal"  # random_orthogonal|prefix；仅初始化坐标。
    text_max_len: int = 16      # 文本独立最大长度，不再由图像 patch 数推导。
    text_frontend: str = "patch"  # patch|siglip2_text；后者需 SigLIP tokenizer 与独立 vocab。
    siglip2_text_model: str = "google/siglip2-base-patch16-224"
    freeze_text_tower: bool = True  # text_frontend=siglip2_text 时冻结预训练文本塔。
    # 图像前端：patch（单层卷积，冒烟）/ siglip2（LLaDA-V 前端：SigLIP-2 + MLP 投影 → 连续 Z）
    # 共享 SigLIP 前端投影（默认 False）：image/text 使用同一个冻结
    # patch_embed.proj。独立随机投影可各自旋转教师空间，破坏原生跨模态
    # 对齐；共享投影是归纳偏置，不是保距/保序定理，效果由探针判定。
    share_frontend_proj: bool = False
    # 前端投影类型：mlp=原两层 GELU（默认）；linear_iso=冻结线性等距
    # WᵀW=I，保留 SigLIP teacher 内积/跨模态 Gram（§2.2.23）。
    frontend_proj_kind: str = "mlp"  # mlp | linear_iso
    frontend_proj_seed: int = 20261211
    # C195：文本 head 几何（默认 linear，等价旧行为）。
    # input_norm=running_std 时在 head 前做逐维 running 标准化；
    # residual_scale>0 时加入固定行正交 JL 残差分支 W H + s P H；
    # freeze_text_head 仅用于固定 JL 头对照。
    text_head_input_norm: str = "none"  # none | running_std
    text_head_norm_momentum: float = 0.01
    text_head_residual_scale: float = 0.0
    text_head_lowrank_rank: int = 0  # >0：P + U Vᵀ 可训练低秩残差（C195b）
    text_head_jl_seed: int = 20261211
    freeze_text_head: bool = False
    # C196：每个 optimizer step 后把在线文本 head 回拉到行正交 polar 因子；
    # 默认关闭。只约束 W 的 Gram，不保持能量/PR/语义，也不重置 Adam 状态。
    text_head_polar_retract: bool = False
    image_frontend: str = "patch"
    siglip2_model: str = "google/siglip2-base-patch16-224"
    freeze_vision: bool = True  # 冻结 SigLIP-2 视觉编码器（LLaDA-V 默认冻结，只训 MLP 投影 + 主干）。
    # C18：消融性冻结在线模态输入嵌入/位置/frontend（到 head 前），默认关闭。
    freeze_frontend_txt: bool = False
    freeze_frontend_img: bool = False
    # C53：在 freeze_frontend_*=1 时仅豁免 SigLIP patch_embed.proj 连接器，
    # 其余 frontend/嵌入/位置仍冻结；默认 False 保持 C18/C20 行为。
    train_native_connector_txt: bool = False
    train_native_connector_img: bool = False
    # C57/DEV §2.2.16-c57：只取消 SigLIP 原生文本塔内部的 key mask；
    # 下游 frontend/core 仍使用 valid。固定长度协议消融，默认 False。
    native_text_no_mask: bool = False
    ema_decay: float = 0.99    # 目标编码器的 EMA 系数 μ。
    # P3（§2.2.31）：目标 EMA 的 cosine 调度 μ_t=μ0+(μ1-μ0)(1-cos(πt/T))/2。
    # 默认 constant（旧行为）；cosine 要求 0<μ0≤μ1≤1，μ1=1 时末步目标完全冻结。
    ema_decay_schedule: str = "constant"  # constant | cosine
    ema_decay_start: float | None = None  # None → ema_decay
    ema_decay_end: float = 1.0
    mask_ratio: float = 0.5    # JEPA 掩码比例。
    # 损失权重
    jepa_weight: float = 1.0
    # JEPA 逐 token 目标：cosine=旧行为；ln_l1/ln_l2=V-JEPA 式先 LayerNorm
    # 再 L1/L2，去掉尺度自由方向。默认 cosine。
    jepa_loss_kind: str = "cosine"  # cosine | ln_l1 | ln_l2
    # P0 最小 JEPA 阶梯（默认 full=现行完整配方）：
    #   image → text → shared → cross → decoder。
    # 非 full 时只保留对应阶段的自监督/重建项，其余辅助损失整体关闭。
    ladder_stage: str = "full"
    recon_weight: float = 1.0
    cross_weight: float = 0.5   # 硬对齐（双向重建）权重。
    # C120：图像重建失真归约。pixel_mean=旧 F.mse_loss（对 B*C*H*W 平均）；
    # patch_sum_mean=每个图像 token 的 p^2*C 个通道求和，再对 B*L 平均。
    image_recon_reduction: str = "pixel_mean"
    # C120：none=decoder 输出原始 [0,1] 像素；fixed=decoder 输出固定训练集
    # 仿射标准化坐标。只影响图像重建目标/输出解释，不在线归一化编码器输入。
    rgb_normalization: str = "none"
    rgb_mean: tuple[float, ...] = ()
    rgb_scale: tuple[float, ...] = ()
    rgb_stats_n_images: int = 0
    rgb_stats_source: str = ""
    rgb_stats_sha256: str = ""
    # C96：文本 target 的跨模态 CE 独立权重；None=沿用 cross_weight（旧行为）。
    # 图像 target 的 cross-MSE 始终使用 cross_weight。仅用于尺度/稳定性实验。
    cross_txt_weight: float | None = None
    # 跨模态读取的目标 query 语义：False=沿用本模态随机掩码上下文；
    # True=目标侧所有有效位置替换为 mask，去除可见本模态答案捷径。
    # 当前作用于文本→图像 CE；cross_mask=True 时也作用于双向 cross_pred。
    # 这不是源依赖性或对齐收敛保证；额外目标编码前向，默认关闭作对照。
    cross_text_all_mask_query: bool = False
    # True=跨模态文本 CE 监督全部有效位置，而非仅随机替换位置。
    # 必须与 cross_text_all_mask_query=True 同时使用，否则未替换标签会经 query 回灌。
    cross_text_dense_ce: bool = False
    # C52：dense CE 进一步排除 text_special_token_ids（BOS/EOS/句界等）。
    # 默认 False；True 时要求 dense+all-mask，并由训练入口写入非空显式 ID 集合。
    cross_text_content_only_ce: bool = False
    text_special_token_ids: tuple[int, ...] = ()
    # C47：跨模态文本 decoder 是否接收目标 valid（内容位置/pad 隔离）。
    # 默认 False 保持历史训练路径；不改变 CE 目标集合，只改变 decoder 表示。
    cross_text_decoder_valid: bool = False
    # C117：仅投影跨模态文本 CE 对 text_decoder 参数的梯度；0=旧行为，1=完全阻断。
    # 不 detach reader 输入，也不影响自重建或其他损失的 decoder 梯度。
    cross_text_decoder_grad_block: float = 0.0
    # other-source 反事实 CE 排序；other 分支 stop-gradient，B=1/g=1 无历史时旁路。
    cross_cf_weight: float = 0.0
    cross_cf_margin: float = 0.1
    cross_cf_other_detach: bool = True
    # C100：只约束正确 token 的 own-other 平均 logit 差，不含 logsumexp；默认 0。
    # 复用 cross_cf_margin / cross_cf_other_detach 与上一 microbatch 源。
    cross_target_logit_weight: float = 0.0
    # C111：同 step 多源 logistic CE ranking；只使用先前 microbatch 的图像 Z。
    # 源 Z 始终 detach；False 保留 other 分支的共享 query/reader/decoder 梯度。
    cross_ms_weight: float = 0.0
    cross_ms_max_sources: int = 3
    cross_ms_other_detach: bool = False
    # C25：own CE 相对 detached zero-attention 基线的 source utility margin。
    # 不需要跨 batch 负源，B=1/g=1 有定义；不证明样本特异性或 grounding。
    cross_zero_util_weight: float = 0.0
    cross_zero_util_margin: float = 0.1
    # C28/DEV §2.14：文本 query 读取图像 source 的 reader 基元。
    # attention=原 SDPA reader；relation_field=低秩多通道乘性门控消息；
    # linear=masked mean(source)+单线性映射的诊断瓶颈（§2.2.25）。
    # 仅替换 txt_from_img，不改 img_from_txt；默认保持旧路径与 checkpoint 行为。
    cross_txt_reader: str = "attention"
    relation_field_k: int = 4
    relation_field_rank: int = 16
    relation_field_lambda: float = 1.0
    relation_field_eta: float = 1.0
    # C66/DEV §2.2.16-c66：仅 txt_from_img 的 Q 支路逐位置残差适配器。
    # none 不创建参数；lif/gelu 等参，out 零初始化。只支持 attention reader。
    cross_txt_q_adapter: str = "none"
    cross_txt_q_adapter_ratio: float = 0.25
    cross_txt_q_adapter_beta: float = 0.9
    cross_txt_q_adapter_threshold: float = 0.5
    cross_txt_q_adapter_steps: int = 4
    cross_txt_q_adapter_gamma: float = 1.0
    # C42/DEV §2.2.16-c42：原生 SigLIP pooler 的逐样本方向保持；默认关闭。
    native_pool_distill_weight: float = 0.0
    native_pool_distill_eps: float = 1e-12
    # C56/DEV §2.2.16-c56：直接 pooler 项的文本教师改用固定长度、无 attention
    # mask 的末位原生读出；不改变 JEPA target、C43 残差教师或 C46 token 教师。
    native_pool_text_last_nomask: bool = False
    # C43/DEV §2.2.16-c43：用上一 optimizer step 的 detach EMA 均值残差化
    # 学生 Z/投影与教师 pooler；不是当前 batch 中心化，B=1 有定义。
    native_pool_residual_weight: float = 0.0
    native_pool_residual_alpha: float = 0.1
    # C46/DEV §2.2.16-c46：同模态逐有效 token 的原生 hidden 方向保持。
    native_token_distill_weight: float = 0.0
    # §2.2.29(b)：C42 的 image/text 教师适配器共享同一映射。分开的适配器可以各自
    # 吸收模态；共享映射迫使两个模态落在同一教师坐标系（A(p_i)≈t_i、A(p_t)≈t_t，
    # t_i/t_t 已跨模态对齐），是“硬对齐=共享坐标系”的最小实现。
    native_pool_shared_adapter: bool = False
    # §2.2.29 token 级教师锚定：固定共享随机投影 R（教师 hidden D -> 共同 d，
    # 行正交并乘 sqrt(D/d)）把冻结教师 token 投到 Z 空间，逐有效 token 余弦。
    # 与 C46 的区别是 R 固定、不可学习，避免适配器吸收；默认 0。
    teacher_token_anchor_weight: float = 0.0
    teacher_token_anchor_seed: int = 20261211
    teacher_token_anchor_eps: float = 1e-6
    # §2.2.30 教师 pooler 全局 token：g = LN(R t_pooler)，R 为固定共享 JL 投影。
    # g 作为 Z 的样本级对齐锚点，只服务对比/探针；不进入 JEPA 预测或掩码重建，
    # 避免全图教师信息泄漏到被掩位置。默认关闭。
    teacher_global_token: bool = False
    teacher_global_token_seed: int = 20261211
    # §2.2.32 跨模态全局预测：共享 predictor 把“掩码输入的内容池化”映射到
    # 配对模态的干净教师 g；无泄漏（输入只看掩码内容）、B=1 逐样本。
    # 依赖 teacher_global_token=True。
    teacher_global_pred_weight: float = 0.0
    teacher_global_pred_hidden: int = 512
    # §2.2.34：predictor 输出队列上的 VICReg 反塌缩（防止 q 退化为常数）。
    teacher_global_pred_anti_weight: float = 0.0
    teacher_global_pred_anti_gamma: float = 1.0
    teacher_global_pred_anti_cov: float = 0.04
    teacher_global_pred_anti_min_count: int = 32
    teacher_global_pred_anti_queue: int = 512
    teacher_global_pred_anti_eps: float = 1e-6
    # 配对集合 HSIC：在当前 optimizer window 的 paired masked-mean 上估计
    # 跨模态统计依赖；总损失为 -w*HSIC（最大化依赖）。G<min_pairs 或任一侧
    # 无变异时为 0；不是单独反塌缩或语义证明。
    # 默认 0；sigma>0 固定带宽平方，sigma=0 使用合并窗口距离中位数（detach）。
    paired_hsic_weight: float = 0.0
    paired_hsic_sigma: float = 0.0
    paired_hsic_min_pairs: int = 3
    # 当前 step 配对 masked-mean 的对称 InfoNCE 辅助对照；G<2 精确旁路。
    # 历史 detach、当前块可微；不跨 rank/step 收集负源，不是 token 对应目标。
    paired_contrast_weight: float = 0.0
    paired_contrast_temperature: float = 0.07
    paired_contrast_warmup_steps: int = 100
    # §2.2.41 C209：共享 pooled Z -> caption 内容 token 多热 BCE 辅助头。
    # 默认 0；只有 >0 时创建 [vocab,dim] 线性头。不使用队列/负样本，不接 decoder。
    caption_bow_weight: float = 0.0
    caption_bow_vocab_size: int = 0
    # 教师 Gram 锚定跨模态对齐（math/active.md §2.2.19；默认关闭）。
    # 当前 optimizer window 的学生 pooled Z 跨模态 Gram 回归冻结 SigLIP2
    # teacher Gram；教师 stop-gradient，G=1 旁路，G=4 只有 12 个非对角项。
    # 窗口 rank-local、每 step 清空，不入 M̄/EMA/checkpoint；不接 reader/decoder。
    teacher_cross_gram_weight: float = 0.0
    teacher_cross_gram_min_pairs: int = 2
    teacher_cross_gram_eps: float = 1e-6
    # 逐样本跨模态教师蒸馏（math/active.md §2.2.20；默认关闭）。
    # image pooled Z -> 配对 teacher text、text pooled Z -> 配对 teacher image，
    # 两个无 bias 线性适配器 + 余弦损失；B=1 逐样本有定义，无队列/负样本。
    cross_pool_distill_weight: float = 0.0
    cross_pool_distill_eps: float = 1e-6
    # 冻结教师记忆检索蒸馏（math/active.md §2.2.21；默认关闭）。
    # FIFO 保存历史配对学生 pooled Z + 冻结 SigLIP2 teacher pooler；当前
    # query 的 student profile 匹配 teacher profile。M=64、min_size=8 前旁路。
    teacher_memory_distill_weight: float = 0.0
    teacher_memory_capacity: int = 64
    teacher_memory_min_size: int = 8
    teacher_memory_min_energy: float = 1e-4
    teacher_memory_eps: float = 1e-6
    # —— 样本级对比头 + B=1 FIFO 队列（math/active.md §2.2.18）——
    # 新建配置默认启用学生内容 pooled Z 的 InfoNCE；旧 ckpt 缺少权重字段时由
    # config_from_checkpoint 迁移为 0，避免恢复实验时意外改变损失。
    # 队列保存每条配对样本的 masked pooled Z；对比 key 为 detach 的当前全局
    # batch + 历史队列。B=1 用 InfoNCE（正梯度 O(1)）；SigLIP 仅作可选对照。
    # 反塌缩在样本级无偏方差/相关上计算；N>=d+1 前只是部分压力，不称成功。
    sample_contrast_weight: float = 1.0
    sample_contrast_loss: str = "infonce"  # infonce | siglip；B=1 大队列默认 infonce
    # key 来源：online=当前 online pooled Z（P1 原行为）；target=EMA target pooled Z
    # （P1-EMA §2.2.22）。切换来源不得在旧队列上 resume；首版 target 不与 anti 混用。
    sample_contrast_key_source: str = "online"
    sample_contrast_proj_dim: int = 128
    # True 时 image/text 共用同一投影 MLP（P0 基线结构）；默认 False 保持 P1 行为。
    sample_contrast_shared: bool = False
    # §2.2.27：投影头类型。linear=无 bias 单线性，限制对比特征只能来自 Z 的
    # 线性几何；mlp=旧两层 GELU MLP。
    sample_contrast_head_kind: str = "mlp"
    # §2.2.28 / §2.2.40：样本级池化读出。mean=旧 masked token mean；
    # attn=共享 query 的单 query attention；crossattn=样本条件 latent query
    # 多头 cross-attention（C205；用户明确选择的工程默认，非对齐有效性结论）。
    # 只用于样本级对比/教师蒸馏/探针，不接 decoder/reader/JEPA 主路径。
    # 旧 ckpt cfg 缺少此字段时由 config_from_checkpoint 迁移为 mean。
    sample_pool_kind: str = "crossattn"
    sample_pool_lr_scale: float = 10.0
    sample_pool_num_queries: int = 4
    sample_pool_heads: int = 4
    sample_pool_cond_rank: int = 32
    # False（新建默认）：学生 pooled Z 成为 query/key 和条件记忆行；教师只做
    # 审计/门控。旧 ckpt 缺少此字段时迁移为 True，保留历史教师 g 对比路由。
    sample_contrast_use_teacher_global: bool = False
    sample_contrast_queue_size: int = 1024
    sample_contrast_min_queue: int = 32
    sample_contrast_temperature: float = 0.07
    sample_contrast_bias: float = -10.0
    sample_anticollapse_weight: float = 0.0
    # P1+P2 完成版（§2.2.26，默认关闭）：target-key 队列路径的共模中心化与
    # 投影后 VICReg。center 用 target 队列的投影均值去共模再归一化；anti 在
    # 中心化后的**未归一化**投影上做 variance hinge + 相关惩罚，与 contrast 独立加权。
    sample_contrast_center: bool = False
    sample_contrast_anti_weight: float = 0.0
    sample_contrast_anti_gamma: float = 1.0
    sample_contrast_anti_cov_weight: float = 0.0
    sample_contrast_anti_min_count: int = 32
    sample_contrast_anti_eps: float = 1e-6
    # 同一 optimizer step 的 g 个 microbatch 当前窗口；检测即时塌缩，避免长队列
    # 历史行掩盖当前 collapse。rank-local，前缀 detach；g=4 时 N=4，不是满秩证书。
    sample_window_weight: float = 0.0
    sample_anticollapse_var_gamma: float = 1.0
    sample_anticollapse_cov_weight: float = 1.0
    sample_anticollapse_min_count: int = 16
    sample_window_min_count: int = 2
    sample_anticollapse_eps: float = 1e-6
    # 条件样本记忆（默认关闭）：fresh 无条件 FIFO、hard 按跨模态相似度条件插入、
    # stats 独立 FIFO 只做反塌缩。hard 有偏且当前只用 pooled Z 余弦，不证明语义负例；
    # 启用前仍需数学/Lean 门禁与 B=1/g=4 短程实验。仅支持 online key source。
    conditional_memory_enable: bool = False
    conditional_memory_fresh_size: int = 256
    conditional_memory_hard_size: int = 128
    conditional_memory_stats_size: int = 256
    conditional_memory_hard_tau: float = 0.9
    conditional_memory_hard_max_age: int = 512
    conditional_memory_hard_max_per_cluster: int = 32
    conditional_memory_min_count: int = 2
    # 反事实源 bank：存“与另一模态记忆混淆”的源行，供 source margin 选最难错误源。
    # 只服务负样本采样，不等于已验证的语义负例；默认关闭。
    conditional_memory_cf_size: int = 128
    conditional_memory_cf_tau: float = 0.8
    conditional_memory_cf_max_age: int = 512
    conditional_memory_cf_max_per_cluster: int = 32
    conditional_memory_cf_min_count: int = 2
    # source margin：同一 query 下正确源应比反事实错误源高 margin。
    # 只训练 query/positive 侧与投影头；错误源 detach。默认 0。
    source_margin_weight: float = 0.0
    source_margin_margin: float = 0.1
    source_margin_mode: str = "both"  # txt_from_img | img_from_txt | both
    # True 时若 cf bank 带教师 key，屏蔽教师相似度 >= teacher_audit_fn_tau 的负源。
    source_margin_teacher_gate: bool = True
    # 教师审计 bank（默认关闭）：存 teacher/student 双 key，记录师生一致度；
    # 一致度高进 anchor，分歧或教师疑似假负例进 audit。只做审计，不直接蒸馏。
    teacher_audit_enable: bool = False
    teacher_audit_anchor_size: int = 128
    teacher_audit_audit_size: int = 128
    teacher_audit_tau_agree: float = 0.9
    teacher_audit_tau_disagree: float = 0.5
    teacher_audit_fn_tau: float = 0.9
    teacher_audit_max_age: int = 512
    teacher_audit_max_per_cluster: int = 32
    # hard-pair token-level 路由（默认关闭）：token 级 replay 选最难源图像，复用
    # txt_from_img reader/decoder 做反事实 CE。仅 B=1 有定义；不改变默认 CE。
    hard_pair_token_enable: bool = False
    hard_pair_token_weight: float = 0.0
    hard_pair_token_margin: float = 0.1
    hard_pair_token_capacity: int = 16
    hard_pair_token_min_count: int = 1
    hard_pair_token_teacher_gate: bool = True
    # 对称 image→text token 路由（默认关闭）：bank 存源文本 token，当前图像 query
    # 选最难文本源，复用 img_from_txt reader/image_decoder 做反事实重建 MSE。
    # margin 以像素/位置均方计，不能沿用文本 CE 的 nats margin；仅 B=1 有定义。
    hard_pair_text_token_enable: bool = False
    hard_pair_text_token_weight: float = 0.0
    hard_pair_text_token_margin: float = 0.0
    hard_pair_text_token_capacity: int = 16
    hard_pair_text_token_min_count: int = 1
    hard_pair_text_token_teacher_gate: bool = True
    # §2.2.36：教师键控样本级对比（默认关闭）。query 是干净内容池化（掩码上下文
    # 池化在 §2.2.32 已证明信息不足），key 是冻结教师 g；key 队列存 g（dim），
    # query 队列只用于估计中心化均值（dim）。
    teacher_key_contrast_weight: float = 0.0
    teacher_key_contrast_loss: str = "infonce"
    teacher_key_contrast_shared: bool = True
    teacher_key_contrast_kind: str = "linear"
    teacher_key_contrast_queue: int = 256
    teacher_key_contrast_min_queue: int = 32
    teacher_key_contrast_temperature: float = 0.07
    teacher_key_contrast_bias: float = -10.0
    teacher_key_contrast_center: bool = True
    teacher_key_contrast_energy_weight: float = 0.0
    teacher_key_contrast_energy_gamma: float = 0.2
    # §2.2.39：teacher-key 的 query 来源；content=内容池化经投影头，tokens=冻结
    # token 上的可训练 attention-pool 读出（只服务样本级读出，不进 JEPA/decoder）。
    teacher_key_query_source: str = "content"
    # §2.2.36 4f / §2.2.38：P0 冻结教师 pooled 特征 + 可学习 projection + B=1 memory bank。
    # 只训 projection 头，不回传 encoder；用于隔离“强特征”与“JEPA 内容特征”的差距。
    frozen_bank_weight: float = 0.0
    frozen_bank_loss: str = "siglip"
    frozen_bank_bias: float = 0.0
    frozen_bank_queue: int = 256
    frozen_bank_min_queue: int = 32
    frozen_bank_temperature: float = 0.07
    frozen_bank_center: bool = True
    frozen_bank_head_kind: str = "linear"
    frozen_bank_shared: bool = True
    # —— 二阶反塌缩统一为谱势（math.md §2.2.10.7，2026-12-03 架构精简）——
    # 原 token 空间 var/cov、align 空间 gauss/cov、align_ema_var、token_rank 均为谱势族可等价替代项
    # （零集 {C=I} 被谱势覆盖，Lean spectralPenalty_zero_iff_gauss_cov_zero /
    # spectralPenalty_zero_implies_all_second_order_zero；且谱势塌缩点逃逸梯度非消失），已从总损失
    # 删除，由 token_spectral 统一承担 token 空间二阶反塌缩；escape_loss 保留作 onset 放大器。
    # 已移除字段：var_weight / cov_weight / align_cov_weight / align_gauss_weight / align_ema_weight /
    # align_ema_alpha / token_rank_weight。原 align_var_weight 更早已并入 escape_loss（τ=1.0 逐字等价）。
    # —— 冻结初始化锚点（Human-JEPA / SALT，§2.2.4(d) + DINOv3 Gram teacher）——
    # f₀ = 在线编码器的冻结副本，永不 EMA 更新；逐 token Gram-anchoring 锚到它，
    # 切断「在线塌缩 → EMA 目标跟塌缩 → 锚点失守」的连锁（Lean: Anchor.frozen_anchor_stationary）。
    anchor_frozen: bool = True
    # —— 图像 block masking（I-JEPA，§2.2.1）：连续多块掩码阻断「抄相邻可见 patch」捷径 ——
    block_mask: bool = True          # 图像侧用块掩码替代逐位置 Bernoulli（文本侧仍逐位置/span）
    block_mask_num: int = 4          # I-JEPA 式多块掩码的块数
    # —— 分布正则（LeWorldModel/LeJEPA/UniJEPA，§2.2.4(b) 补强）：对齐空间高斯 χ² 正则 ——
    # —— 谱势反塌缩（math.md §2.2.10/§2.2.11/§2.2.10.7，Lean: SpectralAntiCollapse.* 无 sorry/axiom）——
    # L_ρ = (1/d) Σ_i ρ(λ_i)，λ_i 为 M̄ 未缩放居中 Gram 按总体 n 归一化后的特征值。
    # 【架构统一 · 2026-12-03；口径修正 2026-12-04】谱势当前只作用于 token 空间。
    # 当前统一使用总体协方差 C/n；均值版零集见 meanGaussSpectralPenalty_zero_iff_isotropic。
    # 理想模型下零集可统一 gauss/cov，但这不证明训练动力学等价；标量 ρ'(0) 也不是
    # X/编码器梯度非零的证明，逃逸仍需实测。
    # token_spectral（token_spectral_weight）作用有效 token Z；经 M̄ observe 复用 C
    # （M2 梯度局部性）。n 是有效 token 行数，不是独立图像样本数。
    # escape_loss 保留作 onset 放大器（用户决策）；spectral_reg="none" 关闭谱势（退回仅 escape+higher+score）。
    spectral_reg: str = "gauss"      # none | gauss | bures | lower | logdet | logsq；lower=单边低谱候选（DEV §2.2.11.8，非默认）
    joint_window_spectral_correction: bool = False  # C192 DEV：步末把各块前缀 gauss 行梯度差补到最终 window；仅单卡/token总矩/full gauss，不改旧loss日志
    spectral_eps: float = 1e-6       # bures/logdet/logsq 的特征值 clamp_min；不影响 gauss/lower/rank_adaptive
    token_spectral_weight: float = 0.3  # 有效 token Z 的谱势权重；不再观察 align/pooled 空间。
    # C139: only this term replaces PAC p/(1-p) modality gates with 1/2 each;
    # PAC LR/curriculum and all other loss terms are unchanged.
    token_spectral_pac_ungated: bool = False
    token_trace_norm_weight: float = 0.0  # 迹归一化相对谱集中惩罚；默认关闭，与幅度项并行。
    token_mpr_weight: float = 0.0         # 最小参与比铰链；PR>=r_cap 后零惩罚，DEV C5.3。
    token_mpr_r_cap: int = 32             # r=min(d,n-1,r_cap)；r<2 或零迹时 valid=0 且零旁路。
    token_mpr_eps: float = 1e-12
    token_corr_weight: float = 0.0       # 活跃维相关矩阵非对角均方；不处理死维/绝对方差。
    token_corr_var_eps: float = 1e-8      # 仅排除数值不可靠的零方差维，不是健康 std 阈值。
    token_trace_weight: float = 0.0     # 平均谱能量 >1 时的 hinge²；候选防膨胀项，默认关闭。
    token_within_weight: float = 0.0    # 序列内 Cw 的 rank-adaptive 谱势；0=关闭。
    # C103/DEV §2.2.16-c103：等权 masked sequence mean 的前缀窗口 PR 铰链。
    # 每 microbatch 立即反向，故只用此前 detach 行+当前块；G<3 或零迹旁路。
    # 100步 w=.1 未显示配对/检索/区域收益，保持0，不据此转默认或扫参。
    pooled_mean_pr_weight: float = 0.0
    pooled_mean_pr_eps: float = 1e-12
    # C127：跨 optimizer step 的 detached 序列均值精确行 FIFO。0=旧的step内前缀。
    # 仅rank-local/world_size=1；max_age=0表示不按step年龄额外淘汰。
    pooled_mean_pr_memory_capacity: int = 0
    pooled_mean_pr_memory_max_age: int = 0
    # 按内容位置 q 跨 microbatch 中心化的 pooled 谱（dev §2.2.14.18 P8–P11）。
    # 使用 W/ν、ν=N-Q 与 r=min(d,ν)；rank-local、不入 M̄ checkpoint，默认 0。
    token_pos_spectral_weight: float = 0.0
    # DEV §2.2.11.9：统一 W/N 的固定目标 PR 铰链与可选逐维能量。
    # 两个分组可独立做单变量实验；nu<2 时 PR/能量均无当前组内梯度，精确旁路。
    token_within_pr_weight: float = 0.0
    token_pos_pr_weight: float = 0.0
    token_group_pr_r_goal: int = 4
    token_group_pr_eps: float = 1e-12
    token_within_energy_weight: float = 0.0
    token_pos_energy_weight: float = 0.0
    token_group_energy_tau: float = 1.0
    token_group_energy_std_eps: float = 1e-6
    # False：固定 g_sigma=1；True：以 detach 的 q_sigma 在 q0,q1 间线性软门控 PR。
    token_group_energy_gate: bool = False
    token_group_energy_q0: float = 0.1
    token_group_energy_q1: float = 0.5
    # full：保留完整 d×d gauss（n<d+1 时零集不可达，结构性正损失不是纯训练失败）。
    # rank_adaptive：实验性 L_r=(||Σ||_F²-2trΣ+r)/r，r=min(n-1,d)。
    # 注意 R26.0：它是 full gauss 的仿射重标定，不是只作用于 r 个特征方向。
    spectral_smallbatch_mode: str = "full"
    # —— EMA 方差估计量反塌缩（math.md §2.2.8 命题 9 / P3）——已移除（2026-12-03 架构精简）——
    # align_ema_weight / align_ema_alpha：3B 实测死路（§2.2.8 项目 9），且为谱势族可等价替代项
    # （gauss 的零集子集），由谱势统一承担二阶反塌缩。M̄ 双时间常数 ema_fast/slow 仍保留作漂移
    # 诊断（Δ=σ_fast−σ_slow），由 mbar_ema_alpha / mbar_ema_fast_alpha / mbar_ema_slow_alpha 控制。
    # —— 反塌缩逃逸损失 L_esc（math.md §2.2.8.3，Lean: AntiCollapse/SecondOrder/EscapeLoss.*）——
    # onset-gated hinge：L_esc = w·λ·mean_j relu(τ−σ_j)，σ_j 取自有效 token Z 的 M̄ B_eff 矩（与 gauss 同口径）。
    # G'(0)=−1≠0 绕开 gauss 在塌缩点导数为 0 的 1560× 陷阱；健康点 σ≥τ ⇒ 恒 0 不扰动对齐（P_esc.2）；
    # 放进 adapt_avg 集合复用 Adapt-M5 λ_m onset 门控（adapt 关 ⇒ λ≡1）。
    # 【默认开启】已取代被删除的 align_var：二者在 τ=1.0 时逐字等价（同一 var_from_moments 实现，
    # 实测曲线完全重合），escape 是 τ 可配的严格推广。默认 0.5 / τ=1.0 = 旧 align_var 默认行为（B≥2 逐字等价）。
    escape_loss_weight: float = 0.5  # w_esc；默认 0.5（顶替已删除的 align_var）。0=关闭（无方差逃逸，非旧行为）
    escape_loss_tau: float = 1.0     # τ 阈值：σ_j≥τ 判健康；1.0 = 旧 align_var 的 relu(1−σ) 口径
    # —— 方向 A：边际高阶矩（峰度）反塌缩（math.md §2.2.14.8，Lean a1–a4 已证无 sorry）——
    # M̄ 扩展存边际 M3/M4（未缩放求和 [D]），Pébay 在线递推 / Chan 合并与二阶同架构，小 batch 友好。
    # L_higher = w·mean_j (M4_j/n − 3)²：目标 m4=3（标准正态 E[z⁴]，与 gauss/cov 的 σ²→1 同目标族），
    # 闭合 M6 缺口——二阶损失=0 但边际四阶残差>0 的退化（witness (±√2,0),(0,±√2)）。作用于有效 token Z，
    # 经 adapt_avg 跨模态组合，与 spectral 同口径。矩始终累积（开销可忽略），仅损失是否计入由 w 门控。
    # 诚实边界：A 只补**边际**高阶，不替代 score_anchor / 核（跨维联合），二者须叠加（math.md §2.2.14.8）。
    # 默认 0.1 开启（早期 1b/18attn+6ssm 实验：0.5 过大——loss 贡献 ~4.5 且 pooled_std/z_std 反而低于 ctrl，
    # 故降到 0.1 保留四阶反塌缩信号而不主导优化；该层数是历史配方，0=关闭退回旧行为）。
    higher_order_weight: float = 0.1   # w_higher；默认 0.1（实验 0.5 的 1/5）。0=关闭（逐字等价旧行为）
    # plug_in 保留 m4=3；gaussian_plug_in 使用 3((n-1)/n)^2 校正高斯 plug-in 期望偏差。
    higher_order_target_mode: str = "plug_in"
    # True 时 n=2,3,4 跳过四阶项，因为边际方差=1 与 m4=3 的联合目标不可达。
    # 默认开启以避免冲突目标；显式 False 仅用于复现旧实验。
    higher_order_joint_gate: bool = True
    # —— 增量记忆 M̄（math.md §2.2.14）：跨 microbatch/step 的矩 (n,μ,C) 累积，提供 B_eff 反塌缩估计 ——
    # window 尺度每 step 由 _reset_ac_buffer 重置（替代旧 _ac_buf_* 拼接对矩的估计）；
    # ema 尺度跨 step 持久（替代旧 _ema_var_buf_*）。mbar_enabled=False 退回 per-microbatch 矩（单因子对照）。
    # 三档同构、纯配置切换；矩以 fp32 存储、与权重精度解耦，由 train.py 单独落盘/恢复。
    mbar_enabled: bool = True
    mbar_ema_alpha: float = 1.0   # ema 尺度指数遗忘系数 α∈(0,1]；1=瞬时（M̄ 双时间常数的 base）
    # —— 双时间常数（math.md §2.2.14.3；DS 仅证明同一标量序列的响应/噪声权衡）——
    # fast（α_f 大）与 slow（α_s 小）提供两种时间尺度的诊断；Δ = σ_fast − σ_slow 只是
    # 启发式尺度差。矩阵 Chan-EMA 含均值差交叉项，再经 C/n 与 sqrt，故一般塌缩不保证
    # Δ<0，无漂移加噪声也不保证 Δ 精确趋零；|Δ| 不是已证明的平稳充分证书。
    # 两者都 =0 → 回退 mbar_ema_alpha（=1 瞬时），fast==slow，Δ≡0，等价旧单一 ema。
    # 默认非零（§2.2.14.16.4）：维护 DS 双时间常数矩（Δ=σ_fast−σ_slow），α_f=0.1 跟当前、α_s=0.01 锚长期；
    # 逐空间 TB 诊断只在 Adapt-M5 或 Δ 课程门控启用时记录，完整状态可用 dev/diag_mbar.py 离线查看。
    mbar_ema_fast_alpha: float = 0.1   # α_f∈(0,1]；0=回退 mbar_ema_alpha
    mbar_ema_slow_alpha: float = 0.01  # α_s∈(0,1]；0=回退 mbar_ema_alpha
    # —— Adapt-M5 自适应模态门控（math.md §2.2.14.11，Lean adaptM5_* 已证）——
    # λ_m(t)=λ_min+(λ_max−λ_min)·sigmoid(β·def_m − γ·Δ_m)，调制该模态反塌缩项强度：
    # def 高会提高 λ；Δ 对 λ 的影响取决于启发式权重与实际符号，不能假定塌缩必 Δ<0。
    # λ_min>0 只保 M5 的正权重零点契约，不保证真实梯度非零或反馈环稳定。
    # 默认关闭（False）⇒ 所有 λ≡1，完全旧行为，向后兼容；GPU 友善（仅几个标量 sigmoid，无额外前向）。
    adapt_gate_enabled: bool = False
    adapt_gate_lambda_min: float = 0.5
    adapt_gate_lambda_max: float = 2.0
    adapt_gate_beta: float = 1.0
    adapt_gate_gamma: float = 1.0
    adapt_gate_space: str = "token"   # 诊断信号取自哪个 M̄ 空间：token / h / psi
    # —— DINOv3 Gram-anchoring（§3.4）：冻结 Gram teacher 锚定 dense 特征 Gram 矩阵 ——
    gram_anchor_weight: float = 0.1  # ‖X_S·X_Sᵀ − X_G·X_Gᵀ‖²_F，X_G 来自冻结锚点
    token_anchor_weight: float = 0.0  # 逐 token 有效位 MSE 到冻结初始锚；默认关（DEV C6）
    # C8：锚能量归一化居中几何 + detach 能量门控的当前 microbatch 序列内 PR。
    token_center_anchor_weight: float = 0.0
    token_center_anchor_min_energy: float = 0.01
    # §2.2.33：逐序列 token 居中总能量下限（RMS 口径；B=1 只用序列内 token）。
    token_var_weight: float = 0.0
    token_var_gamma_img: float = 0.2
    token_var_gamma_txt: float = 0.1
    token_var_eps: float = 1e-6
    token_center_pr_weight: float = 0.0
    token_center_pr_r_cap: int = 4
    token_center_pr_energy_low: float = 0.01
    token_center_pr_energy_high: float = 0.03
    token_center_pr_eps: float = 1e-12
    # C9：锚谱插值 top-r 匹配，共同 1/d 归一化；默认关闭，w=5 的 30 步 GPU 实验未通过验收。
    token_c9_weight: float = 0.0
    token_c9_r_cap: int = 16
    token_c9_eta: float = 0.125
    token_c9_r99_fraction: float = 0.99
    token_c9_min_anchor_energy: float = 0.01
    token_c9_energy_low: float = 0.01
    token_c9_energy_high: float = 0.03
    token_c9_eps: float = 1e-12
    # C10：可达子空间第 2..r 个弱方向的单侧地板；top1 豁免，默认关闭。
    token_c10_weight: float = 0.0
    token_c10_alpha: float = 0.02
    token_c10_r_cap: int = 16
    token_c10_eps: float = 1e-12
    # C11：指定 frontend block 输出到冻结初始锚的逐 token 余弦，默认关闭。
    token_mid_cos_weight: float = 0.0
    token_mid_cos_block: int = 5
    # C13：被替换位置的 context Z 直接对齐 stopgrad clean target（绕过 predictor）。
    token_direct_ctx_weight: float = 0.0
    # C14： masked context 经现有 decoder 重建被替换原始像素/token，默认关闭。
    token_ctx_recon_weight: float = 0.0
    # C15：context Z 与冻结 anchor Z 逐序列去均值后的 replaced 余弦。
    token_center_cos_weight: float = 0.0
    token_center_cos_img_weight: float = 0.0
    # C16：frontend 最终 norm 输出（head 前）的逐序列居中 anchor 余弦，默认关闭。
    token_frontend_center_cos_weight: float = 0.0
    token_frontend_center_cos_img_weight: float = 0.0
    # C78：frontend norm 输出的 C8 式锚能量归一化平方残差，默认关闭。
    # 复用 token_center_anchor_min_energy；与 C16 的尺度不变余弦相互独立。
    token_frontend_center_anchor_weight: float = 0.0
    token_frontend_center_anchor_img_weight: float = 0.0
    # C79：固定低维投影上的掩码二阶统计预测；默认两者关闭。
    stat_pred_weight: float = 0.0
    stat_pred_img_weight: float = 0.0
    stat_pred_rank: int = 8
    stat_pred_hidden_ratio: float = 0.5
    stat_pred_seed: int = 7901
    stat_pred_hidden_dim: int = 0  # 0 => max(64, 2*K)
    # C17：detach anchor 特征基上的白化完整残差；默认关闭。
    token_c17_weight: float = 0.0
    token_c17_img_weight: float = 0.0
    token_c17_rho: float = 0.01
    token_c17_r_cap: int = 16
    token_c17_eps: float = 1e-12
    # Gram 矩阵为 O(N²)（N=token 数）。3B/7B 档 N=4096，峰值显存 = 4·B·N²·2B（gs+gg+diff+grad，bf16）。
    # 按 A800 80GB 等比例（Gram 项占 1% ≈ 819MB）：batch≤8 时完整 Gram ≤1GB，覆盖最大 N=4096 无需采样；
    # 仅 batch≥16 才需下调（K=⌊√(819MB/(8·B))⌋：B=16→2590、B=32→1831）。默认 4096 覆盖全部档。
    # 采样对 N 维无放回随机取 K 个 token，student/teacher 共用同一组索引（完整 Gram 的随机子采样近似，不改 §3.4 的 L_Gram）。
    gram_max_tokens: int = 4096       # 0=不采样（完整 Gram）；N>K 时采样到 K。tiny/small N=16 不受影响

    # —— 交叉掩码（§3.2 式 18）：本模态剩余 + 其他模态联合预测被掩部分，防模态坍缩 ——
    cross_mask: bool = True          # 启用跨模态交叉掩码
    cross_mask_weight: float = 1.0   # 交叉掩码损失权重
    # C70：legacy=旧 query/全部 valid 目标；ctx=第二次掩码上下文+实际 replaced 目标；
    # alternate=ctx 与全内容 mask query 按全局 microbatch 奇偶互补交替。
    cross_pred_query_mode: str = "legacy"
    # C75/DEV §2.2.16-c75：只改变 cross-prediction 距离，不改变 query/source、
    # 第二次 cm mask 或目标集合。cosine 为历史逐位路径；l1 为 token 等权、
    # 坐标平均的 masked L1。不作用于同模态 JEPA。
    cross_pred_loss: str = "cosine"
    cross_pred_center_weight: float = 0.0  # 序列内中心化辅助预测；默认关闭
    cross_pred_center_eps: float = 1e-6   # 目标残差范数门限，不是健康 std 阈值
    # C92/DEV：occurrence/chain phrase->masked-region JEPA；默认关闭。
    region_jepa_weight: float = 0.0
    region_jepa_max_groups: int = 8
    cross_mask_ratio_start: float = 0.2  # ρ_mask(t) 起始掩码比
    cross_mask_ratio_end: float = 0.8    # ρ_mask(t) 终点掩码比

    # —— 渐进锚定课程 PAC（§3.4 式 21）：锚模态先定 Z，其余向锚对齐 ——
    pac_enabled: bool = True         # 启用 PAC（默认开启；`--pac 0` 可关闭，退回普通参数分组）
    anchor_modality: str = "image"   # 锚模态：image / text
    pac_anchor_p0: float = 1.0       # 锚概率初值
    pac_anchor_pinf: float = 0.5     # 锚概率终值（1/K，K=2）
    pac_tau: float = 0.1             # sigmoid 温度（归一化步数后）
    pac_t0: float = 0.2              # 锚概率开始下降的归一化时刻
    pac_new_lr_scale: float = 3.0    # 新模态 lr 倍数（锚低 lr、新高 lr）
    pac_z_lr_scale: float = 0.1      # S2 起 Z/共享层 lr 缩放

    # —— PSCO 状态依赖收缩算子（§3.7.3）：Z 空间自映射 Ψ_h，谱夹层防塌缩 ——
    psi_enabled: bool = True         # 启用 PsiLayer（§3.7.3 算子层，防塌缩第三层，已接入默认训练）
    psi_transient_steps: int = 2     # 瞬态段串行步数 m（含门控 + 残差）
    psi_scan_steps: int = 16         # 渐近段并行扫描步数 N
    psi_delta: float = 0.05          # 谱夹层下界 δ
    psi_gamma: float = 0.10          # 谱夹层上界 (1-γ)
    psi_residual: str = "none"       # 非线性残差 r_h：none（线性骨架）/ mlp
    scan_backend: str = "auto"       # Ψ 渐近段扫描内核：auto（有 CUDA 则 fla>mamba，否则 torch）/ fla / mamba / torch（model/scan.py；fla/mamba 为 pyproject 可选 extra，CPU 冒烟恒回退 torch）
    psi_readout_weight: float = 0.1  # 读出头锚定损失权重（防线 2）
    psi_var_weight: float = 0.1      # 方差正则权重（防线 3）
    psi_stop_weight: float = 0.1     # §3.7 L_stop 不动点/停止正则：Ψ_h(Z_clean)≈Z_clean（读端退化为恒等）
    psi_consist_weight: float = 0.1  # §3.7 L_consist 路径无关一致性：Ψ_h(Z_ctx)≈Z_tgt（改端变换到目标）
    psi_gen_weight: float = 0.1      # §3.9 生成 = D(Ψ(Z))：解码算子不动点 Z*=Ψ(Z_ctx) 重建目标（接通「算子→不动点→解码→生成」）
    # —— §3.7.3 防线 4：h 信息量约束（VICReg 方差 + 协方差，防 h 塌缩为常数 → 算子退化为常值映射）——
    psi_h_var_weight: float = 0.8    # h 的方差下界 relu(1−σ_j)：σ=0（常数塌缩）处取严格正值 1（Lean 已证 AntiCollapse.lean）。实测 h 塌缩最严重，0.1→0.5→0.8。
    psi_h_cov_weight: float = 0.3    # h 的协方差去相关：防 h 各维度冗余、退化为低秩子空间
    psi_h_ac_buffer: bool = True     # §2.2.8 实现补强第 5 条（命题 B）：h 的反塌缩统计跨 grad_accum microbatch 合并（与对齐投影 AC buffer 同语义），把 h 方差/协方差的有效样本从 B 扩到 grad_accum·B，降低估计噪声、补回组间信号；False 退回 per-microbatch（单因子对照用）
    psi_var_ac_buffer: bool = True   # §2.2.14.16.1：psi 输出 Z* 的方差正则（防线 3）接入 M̄，在 B_eff 上估；False 退回 per-microbatch 矩（单因子对照）
    # 修复 2 token_rank（IPR）已移除（2026-12-03 精简）：IPR 是协方差谱熵，零集被 token_spectral 蕴含
    # （{C=I}⇒满秩⇒IPR→最大），由谱势统一承担；token_ipr 诊断标量仍保留作监测。
    # —— §3.7.3 防线 5：轨迹非平凡性（瞬态段首步位移下界，防算子首步跳不动点/瞬态段被跳过）——
    psi_nontriv_weight: float = 0.1  # 首步位移下界惩罚权重
    psi_nontriv_eps: float = 0.1     # 首步位移下界阈值（设计断言，须实测标定）

    # —— Flow Matching（§4.1）：潜空间速度场 v_ψ，欧氏 OT 直线基线（测地整流/RFM 后续阶段）——
    flow_enabled: bool = True        # 启用速度场（§4.1.2 无条件生成，z_0=噪声 → z_1=冻结目标 Z）
    flow_depth: int = 2              # v_ψ 主干层数（位置混合）
    flow_heads: int = 4              # v_ψ 注意力头数（需整除 d）
    flow_steps: int = 8              # Euler 采样步数（§4.1.4）
    flow_weight: float = 0.1         # 流匹配损失权重（§4.1.2）
    flow_cond_enabled: bool = True   # 条件流（§4.1.8）：text→image / image→text 跨模态，z_0=噪声、c=源模态 Z
    flow_cond_weight: float = 0.1    # 条件流损失权重
    flow_adaln: bool = False         # 速度场主干：True=DiT AdaLN-Zero 条件（规模化档），False=加法注入（冒烟档）
    # C161：图像输出空间的可选随机 patch flow；默认0=不创建分支、不改变旧 ImageDecoder。
    image_flow_weight: float = 0.0
    image_flow_sample_steps: int = 8
    grad_checkpoint: bool = False    # 梯度检查点（显存优化）：重计算各层激活，省激活显存（规模档开）
    compile: bool = True             # torch.compile 训练热路径（CUDA 融合主干/预测器/解码器算子；config 默认开，CPU 由 train.py 设备守卫 + dev/launch_train.sh --compile 0 保护）

    # —— 主干 SSM 选择性扫描后端（math.md §3.7.4，Lean SelectiveScanSpectral 已证）——
    # 把 SSMBlock 内部手写对角扫描换成真 mamba_ssm.selective_scan：学到的 A=-exp(A_log)<0，
    # 输入依赖 Δ=clip(softplus(·),Δ_min,Δ_max)，Ā=exp(Δ⊙A)∈(0,1)（命题0 自动满足谱夹层上界）。
    # ssm_selective=False 时逐字等价旧行为（手写 SSMBlock + psco associative_scan），零破坏。
    # True 时 CUDA+mamba 可用走融合核，否则回退同一递推的 torch 实现（CPU 冒烟可跑，数值与 GPU 等价）。
    ssm_selective: bool = False      # 启用选择性扫描后端（auto：CUDA 且 backbone∈{mamba,hybrid} 时开）
    ssm_delta_min: float = 0.001     # Δ clip 下界 >0：保证 Ā=exp(ΔA)<1 且不瞬间塌缩（§3.7.4 诚实边界）
    ssm_delta_max: float = 1.0       # Δ clip 上界：与 A∈[A_lo,A_hi] 一起把 Ā 夹进谱夹层（命题1）
    ssm_spec_gamma: float = 0.05     # L_spec 上界余量 γ：软惩罚 Ā>1-γ（§3.7.4，默认 0 权重=关闭）
    ssm_spec_weight: float = 0.0     # L_spec 权重（>0 时兜底上界远离 1；默认 0 逐字等价旧行为）
    # C195c：SSM 扫描分支残差缩放。1.0=旧行为；<1 减弱因果低通 token mixing。
    ssm_scan_residual_scale: float = 1.0
    # C12：SSM norm1 前逐序列有效 token 共模插值 x-λ·mean(x)；0=旧路径，1=完整去共模。
    # 只改变扫描分支输入，不改残差主路；不是跨样本统计或新的反塌缩损失（DEV §2.2.16-c12）。
    ssm_token_center: float = 0.0

    # —— EBReg 反塌缩 score 场（§2.2.9 速度-分数对偶）：复用 Flow 速度场主干 + score 头 ——
    # Lean `velocity_score_duality` 证明 OT 直线路径下速度 u 与 score s 仿射等价，可共享主干只换一个头。
    # score 头由 DSM（去噪 score matching）训练、entropy_max 把 encoder 推向最大熵目标 N(0,I)。
    score_enabled: bool = True         # 启用 score 头（VelocityField 共享主干双头）
    score_dsm_weight: float = 0.1      # DSM score 训练权重（训 score 头拟合 Z 的 score）
    score_anchor_weight: float = 0.1   # score 锚权重（encoder 反塌缩：‖z+s_ψ(z)‖² 最小化 = 推向 N(0,I)）
    score_valid_mask: bool = False     # C151：开启后 score/DSM 主干屏蔽 pad key，损失只按有效 B·L·d 元素归一化
    score_sigma_min: float = 0.01      # DSM 噪声尺度下界
    score_sigma_max: float = 1.0       # DSM 噪声尺度上界
    score_anchor_sigma: float = 0.1    # score 锚的平滑评估尺度
    score_anchor_start: float = 0.0    # score_anchor 激活起点（归一化步数），与课程阶段解耦；
                                       # 默认 0.0=全程开启（实测无 ρ 下最优；原与 curriculum_s1_end 耦合）

    # —— 平稳性门控的多阶段课程（§3.4.2：上游 ε-平稳是下游适定的必要条件）——
    # 阶段偏序 S1 写/建 Z → S2 过渡 → S3 推理/Ψ 改端 → S4 生成/Flow，
    # 由 Curriculum.lean 定理 5（stage_chain_well_posedness）给出必要性排序。
    # 注：S2 原为「压/ρ」阶段，压缩子系统已移除（math.md §2.6），score_anchor 激活
    # 已解耦到 score_anchor_start（默认 0.0），故 S2 当前无独立训练内容，仅为向后兼容标签。
    # 全部带默认值，tiny/CPU 冒烟可直接跑；curriculum_enabled=False 时旁路，等价旧行为。
    curriculum_enabled: bool = True        # 总开关；False ⇒ 所有门控旁路（向后兼容）
    curriculum_s1_end: float = 0.45        # S1→S2 边界（归一化步数）：S1 只写/建 Z
    curriculum_s3_start: float = 0.55      # S3 起始（归一化步数）：Ψ 改端 L_consist/L_gen 从 0 拉起
    flow_in_pretrain: bool = False         # 主预训是否计算 flow 损失；False ⇒ Flow 仅在冻结 E 的 train_flow_stage
    curriculum_psi_read_scale: float = 0.3 # S1/S2 期间 Ψ 读端「薄接口」（readout/stop）权重缩放（学拟合 Z 的头，先薄接入）
    curriculum_psi_reg_scale: float = 1.0  # S1/S2 期间 Ψ 纯正则（var/h_var/h_cov）权重缩放：固定阈值、目标不漂移、无需薄接入，给全权重
    curriculum_psi_change_scale: float = 1.0  # S3 起 Ψ 改端（consist/gen）权重缩放（Z_tgt 已 ε-平稳后拉起）
    curriculum_eps: float = 0.02           # 动态门控 drift_t 平稳阈值 ε（设计断言，见 §3.4.2 的调度边界）：
                                           # drift_t=‖EMA(Z_tgt,t)-EMA(Z_tgt,t-w)‖<ε 判定 Z_tgt 已平稳；由 tiny/CPU 冒烟标定
    curriculum_stationary_window: int = 200  # 动态门控滑窗步数 w（设计断言）：drift_t 比较当前与 w 步前的 EMA 质心
    curriculum_dynamic_gating: bool = True   # S1→S3 指标动态门控总开关；True=用 drift_t/回退上界推进（见 math.md §3.4.2 / Lean CurriculumDynamicGating），
                                           # False=退回固定步数比例 curriculum_s3_start（向后兼容，逐字等价旧行为）
    curriculum_max_s1_frac: float = 0.6      # 动态门控有界回退上界 t_max：S3 最迟在归一化步数 t≥此时强制开启（前进性，设计断言）
    curriculum_use_mbar_delta: bool = False   # 合成门控：是否把 M̄ 方差尺度漂移 Δ=σ_fast−σ_slow 合取进 S3 推进判据（math.md §3.4.2）；
                                           # 默认 False=仅用质心 drift（逐字等价旧路径）；True 时需 drift<ε 且 |Δ|<δ 才推进
                                           # （Lean combined_stricter_than_base 已证合成更严=只延迟、不误推进；Δ≡0 回退等价旧路径）。
    curriculum_mbar_delta_eps: float = 0.1   # 合成门控 Δ 平稳阈值 δ（设计断言，tiny 冒烟标定）：|mean(σ_fast)−mean(σ_slow)|<δ 判定尺度平稳；
                                           # token 空间 Δ 从 M̄ EMA 读出（cumulative_memory.health_diagnostics），与 §2.2.14.11 Adapt-M5 同口径。

    @property
    def vision_patch(self) -> int:
        """图像前端的 patch 边长：siglip2 用 16（SigLIP-2），patch 前端用 patch_size。"""
        return 16 if self.image_frontend == "siglip2" else self.patch_size

    @property
    def n_patches(self) -> int:
        return (self.image_size // self.vision_patch) ** 2

    @property
    def width(self) -> int:
        """模态前端宽度 d_hidden；0 时与 d 绑定。"""
        return self.hidden_dim or self.dim

    @property
    def text_len(self) -> int:
        """兼容数据入口的只读别名；文本长度不再等于图像 token 数。"""
        return self.text_max_len


PRESETS = {
    # 冒烟档：前端与核心均可在 CPU 上快速验证；depth 仍控制解码器。
    "tiny": dict(image_size=32, patch_size=8, dim=64, depth=2, heads=4,
                 text_max_len=16, frontend_depth=1, core_depth=1,
                 core_attn_layers=1, attn_layers=1),
    "small": dict(image_size=32, patch_size=8, dim=128, depth=4, heads=8,
                  text_max_len=16, frontend_depth=2, core_depth=2,
                  core_attn_layers=1, attn_layers=1),
    "base": dict(image_size=64, patch_size=8, dim=256, depth=6, heads=8,
                 text_max_len=64, frontend_depth=4, core_depth=2,
                 core_attn_layers=2, attn_layers=2),
    # 中型：主干宽、潜空间窄，d = d_hidden / 4（冲生成，§2.2.7 允许 r∈[4,16]，d 翻倍给生成中间表示更多容量）。
    # Flow 速度场加深 + DiT AdaLN-Zero 冲生成质量（§4.1：flow_depth=12、flow_adaln=True、flow_steps=20）。
    # embed_factor=128：LLaDA 大词表（~126k）的 ALBERT 式低秩分解（V×F + F×H），单卡显存必需；
    #   tiny/small 用 char 词表且 hidden_dim 小，保持 0（关闭）。§2.2.7。
    # 生产档的前端与共享核心分别配置深度和 attention/SSM 层数；depth 只控制解码器，
    # 不能再用旧的 depth=24/32 推断主干层数。--attn-layers 只覆盖前端，核心由 core_attn_layers 控制。
    # 基类 attn_layers 默认 2 留给 tiny/small/base 冒烟档（保留 SSM 路径覆盖）；build_backbone 会钳位到前端深度。
    "0.3b": dict(image_size=256, patch_size=8, hidden_dim=1024, dim=256, depth=24, heads=16, share_trunk=True,
                text_head_lowrank_rank=16,
                text_max_len=1024, frontend_depth=8, core_depth=6, core_attn_layers=2, attn_layers=6,
                embed_factor=128, flow_depth=12, flow_adaln=True, flow_steps=20, grad_checkpoint=True),
    "1b": dict(image_size=256, patch_size=8, hidden_dim=2048, dim=512, depth=24, heads=16, share_trunk=True,
               text_head_lowrank_rank=16,
               text_max_len=1024, frontend_depth=8, core_depth=6, core_attn_layers=2, attn_layers=6,
               embed_factor=128, flow_depth=12, flow_adaln=True, flow_steps=20, grad_checkpoint=True),
    "3b": dict(image_size=512, patch_size=8, hidden_dim=3072, dim=768, depth=32, heads=32, share_trunk=True,
               text_head_lowrank_rank=16,
               text_max_len=4096, frontend_depth=10, core_depth=8, core_attn_layers=2, attn_layers=8,
               embed_factor=128, flow_depth=12, flow_adaln=True, flow_steps=20, grad_checkpoint=True),
    "7b": dict(image_size=512, patch_size=8, hidden_dim=4096, dim=1024, depth=32, heads=32, share_trunk=True,
               text_head_lowrank_rank=16,
               text_max_len=4096, frontend_depth=14, core_depth=8, core_attn_layers=2, attn_layers=10,
               embed_factor=128, flow_depth=12, flow_adaln=True, flow_steps=20, grad_checkpoint=True),
}


def validate_sequence_mean_memory_config(cfg, *, distributed=False):
    """Validate the opt-in C127 exact-row FIFO without changing C103 defaults."""
    capacity = int(getattr(cfg, "pooled_mean_pr_memory_capacity", 0) or 0)
    max_age = int(getattr(cfg, "pooled_mean_pr_memory_max_age", 0) or 0)
    if capacity < 0 or max_age < 0:
        raise ValueError("pooled_mean_pr_memory_capacity/max_age 必须非负")
    if capacity == 0:
        return
    weight = float(getattr(cfg, "pooled_mean_pr_weight", 0.0) or 0.0)
    eps = float(getattr(cfg, "pooled_mean_pr_eps", 1e-12) or 0.0)
    if not math.isfinite(weight) or weight <= 0.0:
        raise ValueError("启用 pooled_mean_pr_memory 时 pooled_mean_pr_weight 必须为有限正数")
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError("pooled_mean_pr_eps 必须为有限非负数")
    if capacity < 3:
        raise ValueError("pooled_mean_pr_memory_capacity 必须为 0 或 >=3（保证 r>=2）")
    if distributed:
        raise ValueError("C127 sequence-mean FIFO 首版仅支持 world_size=1；"
                         "DDP 的跨 rank 行合并尚未定义")


def validate_cross_modal_config(cfg, require_content_ids=True):
    """阻止已知会造成标签泄漏、前端 id 协议错位或无效结构参数的组合。

    fresh build_config 阶段尚未读取 tokenizer，可暂时为空；tokenizer 装配后
    必须以 require_content_ids=True 复核，ckpt 恢复也走严格检查。
    """
    center = float(getattr(cfg, "ssm_token_center", 0.0))
    if not math.isfinite(center) or not 0.0 <= center <= 1.0:
        raise ValueError("ssm_token_center 必须是 [0,1] 内的有限数")
    if (getattr(cfg, "cross_text_dense_ce", False)
            and not getattr(cfg, "cross_text_all_mask_query", False)):
        raise ValueError("cross_text_dense_ce=True 要求 cross_text_all_mask_query=True")
    update_mode = str(getattr(cfg, "modality_update_mode", "all"))
    if update_mode not in ("all", "text", "image", "cycle", "phases"):
        raise ValueError("modality_update_mode 只支持 all|text|image|cycle|phases")
    pattern = str(getattr(cfg, "modality_update_pattern", ""))
    parsed_pattern = [x.strip() for x in pattern.split(",") if x.strip()]
    if not parsed_pattern or any(x not in ("text", "image", "joint")
                                 for x in parsed_pattern):
        raise ValueError("modality_update_pattern 只能包含 text,image,joint")
    schedule = str(getattr(cfg, "modality_update_schedule", ""))
    phases = []
    for item in schedule.split(","):
        item = item.strip()
        if not item:
            continue
        scope, sep, count = item.partition(":")
        if scope not in ("text", "image", "joint") or not sep:
            raise ValueError("modality_update_schedule 形如 text:100,image:100,joint:300")
        try:
            duration = int(count)
        except ValueError as exc:
            raise ValueError(f"非法阶段步数: {item}") from exc
        if duration <= 0:
            raise ValueError("阶段步数必须为正整数")
        phases.append((scope, duration))
    if not phases:
        raise ValueError("modality_update_schedule 不能为空")
    if str(getattr(cfg, "relation_norm_position", "pre")) not in ("pre", "post"):
        raise ValueError("relation_norm_position 只支持 pre|post")
    if (str(getattr(cfg, "relation_norm_position", "pre")) == "post"
            and str(getattr(cfg, "cross_txt_reader", "attention")) == "relation_field"):
        raise ValueError("C169 post relation_norm_position 当前只支持 attention txt_from_img")
    if getattr(cfg, "cross_pred_query_mode", "legacy") not in ("legacy", "ctx", "alternate"):
        raise ValueError("cross_pred_query_mode 只支持 legacy|ctx|alternate")
    if getattr(cfg, "cross_pred_loss", "cosine") not in ("cosine", "l1"):
        raise ValueError("cross_pred_loss 只支持 cosine|l1")
    if getattr(cfg, "spectral_reg", "gauss") not in (
            "none", "gauss", "bures", "lower", "logdet", "logsq"):
        raise ValueError("spectral_reg 只支持 none|gauss|bures|lower|logdet|logsq")
    spectral_eps = float(getattr(cfg, "spectral_eps", 1e-6))
    if not math.isfinite(spectral_eps) or spectral_eps <= 0.0:
        raise ValueError("spectral_eps 必须为有限正数")
    _sp_enabled = any(float(getattr(cfg, name, 0.0) or 0.0) > 0.0
                      for name in ("stat_pred_weight", "stat_pred_img_weight"))
    for name in ("stat_pred_weight", "stat_pred_img_weight"):
        if float(getattr(cfg, name, 0.0) or 0.0) < 0.0:
            raise ValueError(f"{name} 必须非负")
    if _sp_enabled:
        stat_rank = int(getattr(cfg, "stat_pred_rank", 8))
        if not 1 <= stat_rank <= int(cfg.dim):
            raise ValueError("启用 C79 时 stat_pred_rank 必须位于 [1,dim]")
    if not 0.0 <= float(getattr(cfg, "stat_pred_hidden_ratio", 0.5)) < 1.0:
        raise ValueError("stat_pred_hidden_ratio 必须位于 [0,1)")
    if int(getattr(cfg, "stat_pred_hidden_dim", 0)) < 0:
        raise ValueError("stat_pred_hidden_dim 必须非负（0=自动）")
    for mod, freeze_name in (("txt", "freeze_frontend_txt"), ("img", "freeze_frontend_img")):
        if getattr(cfg, f"train_native_connector_{mod}", False) and not getattr(cfg, freeze_name, False):
            raise ValueError(f"train_native_connector_{mod}=1 要求 {freeze_name}=1")
    if (getattr(cfg, "native_pool_text_last_nomask", False)
            and float(getattr(cfg, "native_pool_distill_weight", 0.0) or 0.0) <= 0.0):
        raise ValueError("native_pool_text_last_nomask=1 要求 native_pool_distill_weight>0")
    reader = str(getattr(cfg, "cross_txt_reader", "attention"))
    if reader not in ("attention", "relation_field", "linear"):
        raise ValueError("cross_txt_reader 只支持 attention|relation_field|linear")
    q_adapter = str(getattr(cfg, "cross_txt_q_adapter", "none"))
    if q_adapter not in ("none", "lif", "gelu"):
        raise ValueError("cross_txt_q_adapter 只支持 none|lif|gelu")
    if q_adapter != "none":
        if reader != "attention":
            raise ValueError("cross_txt_q_adapter 目前只支持 cross_txt_reader=attention")
        ratio = float(cfg.cross_txt_q_adapter_ratio)
        beta = float(cfg.cross_txt_q_adapter_beta)
        threshold = float(cfg.cross_txt_q_adapter_threshold)
        gamma = float(cfg.cross_txt_q_adapter_gamma)
        if not math.isfinite(ratio) or ratio <= 0.0:
            raise ValueError("cross_txt_q_adapter_ratio 必须为正有限数")
        if not math.isfinite(beta) or not 0.0 <= beta <= 1.0:
            raise ValueError("cross_txt_q_adapter_beta 必须是 [0,1] 内的有限数")
        if not math.isfinite(threshold) or threshold <= 0.0:
            raise ValueError("cross_txt_q_adapter_threshold 必须为正有限数")
        if int(cfg.cross_txt_q_adapter_steps) < 1:
            raise ValueError("cross_txt_q_adapter_steps 必须 >= 1")
        if not math.isfinite(gamma) or gamma <= 0.0:
            raise ValueError("cross_txt_q_adapter_gamma 必须为正有限数")
    if not math.isfinite(float(getattr(cfg, "image_flow_weight", 0.0))):
        raise ValueError("image_flow_weight 必须为有限数")
    if int(getattr(cfg, "image_flow_sample_steps", 8)) <= 0:
        raise ValueError("image_flow_sample_steps 必须为正数")
    from model.image_recon import validate_image_recon_config
    validate_image_recon_config(cfg)
    validate_sequence_mean_memory_config(cfg)
    if str(getattr(cfg, "ema_decay_schedule", "constant")) not in (
            "constant", "cosine"):
        raise ValueError("ema_decay_schedule 只支持 constant|cosine")
    if str(getattr(cfg, "ema_decay_schedule", "constant")) == "cosine":
        _mu0 = getattr(cfg, "ema_decay_start", None)
        _mu0 = float(cfg.ema_decay if _mu0 is None else _mu0)
        _mu1 = float(getattr(cfg, "ema_decay_end", 1.0))
        if not (0.0 < _mu0 <= _mu1 <= 1.0):
            raise ValueError("cosine EMA 需要 0 < μ0 <= μ1 <= 1")
    sc_w = float(getattr(cfg, "sample_contrast_weight", 0.0) or 0.0)
    sa_w = float(getattr(cfg, "sample_anticollapse_weight", 0.0) or 0.0)
    sw_w = float(getattr(cfg, "sample_window_weight", 0.0) or 0.0)
    sca_w = float(getattr(cfg, "sample_contrast_anti_weight", 0.0) or 0.0)
    sc_center = bool(getattr(cfg, "sample_contrast_center", False))
    if not math.isfinite(sc_w) or sc_w < 0.0:
        raise ValueError("sample_contrast_weight 必须为有限非负数")
    if not math.isfinite(sa_w) or sa_w < 0.0:
        raise ValueError("sample_anticollapse_weight 必须为有限非负数")
    if not math.isfinite(sw_w) or sw_w < 0.0:
        raise ValueError("sample_window_weight 必须为有限非负数")
    if not math.isfinite(sca_w) or sca_w < 0.0:
        raise ValueError("sample_contrast_anti_weight 必须为有限非负数")
    _key_source = str(getattr(cfg, "sample_contrast_key_source", "online"))
    if (sc_center or sca_w > 0.0):
        if sc_w <= 0.0:
            raise ValueError("sample_contrast_center/anti 需要 sample_contrast_weight>0")
        if _key_source != "target" and sca_w > 0.0:
            raise ValueError(
                "sample_contrast_anti_weight 当前只支持 sample_contrast_key_source=target；"
                "online 内容队列的反塌缩请用 sample_anticollapse_weight")
        if sca_w > 0.0:
            _ag = float(getattr(cfg, "sample_contrast_anti_gamma", 1.0))
            _ac = float(getattr(cfg, "sample_contrast_anti_cov_weight", 0.0))
            _am = int(getattr(cfg, "sample_contrast_anti_min_count", 32))
            _ae = float(getattr(cfg, "sample_contrast_anti_eps", 1e-6))
            if not math.isfinite(_ag) or _ag <= 0.0:
                raise ValueError("sample_contrast_anti_gamma 必须为正有限数")
            if not math.isfinite(_ac) or _ac < 0.0:
                raise ValueError("sample_contrast_anti_cov_weight 必须为有限非负数")
            if _am < 2:
                raise ValueError("sample_contrast_anti_min_count 必须 >=2")
            if not math.isfinite(_ae) or _ae < 0.0:
                raise ValueError("sample_contrast_anti_eps 必须为有限非负数")
    if sc_w > 0.0 or sa_w > 0.0:
        qsize = int(getattr(cfg, "sample_contrast_queue_size", 1024))
        if qsize < 2:
            raise ValueError("sample_contrast_queue_size 必须 >=2")
        if int(getattr(cfg, "sample_contrast_proj_dim", 128)) < 1:
            raise ValueError("sample_contrast_proj_dim 必须 >=1")
        if str(getattr(cfg, "sample_contrast_loss", "infonce")) not in ("infonce", "siglip"):
            raise ValueError("sample_contrast_loss 只支持 infonce|siglip")
        if str(getattr(cfg, "sample_contrast_head_kind", "mlp")) not in ("mlp", "linear"):
            raise ValueError("sample_contrast_head_kind 只支持 mlp|linear")
        _pool_kind = str(getattr(cfg, "sample_pool_kind", "crossattn"))
        if _pool_kind not in ("mean", "attn", "crossattn"):
            raise ValueError("sample_pool_kind 只支持 mean|attn|crossattn")
        _pool_scale = float(getattr(cfg, "sample_pool_lr_scale", 10.0))
        if not math.isfinite(_pool_scale) or _pool_scale <= 0.0:
            raise ValueError("sample_pool_lr_scale 必须为正有限数")
        _nq = int(getattr(cfg, "sample_pool_num_queries", 4))
        _nh = int(getattr(cfg, "sample_pool_heads", 4))
        _rank = int(getattr(cfg, "sample_pool_cond_rank", 32))
        if _nq < 1 or _nh < 1 or _rank < 1:
            raise ValueError("sample_pool_num_queries/heads/cond_rank 必须为正整数")
        if _pool_kind == "crossattn" and int(cfg.dim) % _nh:
            raise ValueError("crossattn 的 sample_pool_heads 必须整除 dim")
        temp = float(getattr(cfg, "sample_contrast_temperature", 0.07))
        if not math.isfinite(temp) or temp <= 0.0:
            raise ValueError("sample_contrast_temperature 必须为正有限数")
        if not math.isfinite(float(getattr(cfg, "sample_contrast_bias", -10.0))):
            raise ValueError("sample_contrast_bias 必须为有限数")
        if sc_w > 0.0:
            min_q = int(getattr(cfg, "sample_contrast_min_queue", 32))
            if min_q < 2 or min_q > qsize:
                raise ValueError("sample_contrast_min_queue 必须位于 [2,queue_size]")
    if sa_w > 0.0 or sw_w > 0.0:
        gamma = float(getattr(cfg, "sample_anticollapse_var_gamma", 1.0))
        if not math.isfinite(gamma) or gamma <= 0.0:
            raise ValueError("sample_anticollapse_var_gamma 必须为正有限数")
        cov_w = float(getattr(cfg, "sample_anticollapse_cov_weight", 1.0))
        if not math.isfinite(cov_w) or cov_w < 0.0:
            raise ValueError("sample_anticollapse_cov_weight 必须为有限非负数")
        eps = float(getattr(cfg, "sample_anticollapse_eps", 1e-6))
        if not math.isfinite(eps) or eps < 0.0:
            raise ValueError("sample_anticollapse_eps 必须为有限非负数")
        if sa_w > 0.0:
            min_n = int(getattr(cfg, "sample_anticollapse_min_count", 16))
            if min_n < 2:
                raise ValueError("sample_anticollapse_min_count 必须 >=2")
            if min_n > int(getattr(cfg, "sample_contrast_queue_size", 1024)) + 1:
                raise ValueError("sample_anticollapse_min_count 不能超过 queue_size+1")
        if sw_w > 0.0:
            min_win = int(getattr(cfg, "sample_window_min_count", 2))
            if min_win < 2:
                raise ValueError("sample_window_min_count 必须 >=2")
    if bool(getattr(cfg, "conditional_memory_enable", False)):
        if sc_w <= 0.0:
            raise ValueError("conditional_memory_enable 需要 sample_contrast_weight>0")
        if _key_source != "online":
            raise ValueError("conditional_memory_enable 当前只支持 online key source")
        if bool(getattr(cfg, "sample_contrast_center", False)):
            raise ValueError("conditional_memory_enable 暂不与 sample_contrast_center 混用")
        _fresh = int(getattr(cfg, "conditional_memory_fresh_size", 256))
        _hard = int(getattr(cfg, "conditional_memory_hard_size", 128))
        _stats = int(getattr(cfg, "conditional_memory_stats_size", 256))
        if _fresh < 2 or _hard < 1 or _stats < 2:
            raise ValueError("条件记忆 fresh/stats 容量必须 >=2，hard 容量必须 >=1")
        _tau = float(getattr(cfg, "conditional_memory_hard_tau", 0.9))
        if not math.isfinite(_tau) or not (0.0 <= _tau <= 1.0):
            raise ValueError("conditional_memory_hard_tau 必须位于 [0,1]")
        _age = int(getattr(cfg, "conditional_memory_hard_max_age", 512))
        if _age < 1:
            raise ValueError("conditional_memory_hard_max_age 必须 >=1")
        _cluster = int(getattr(cfg, "conditional_memory_hard_max_per_cluster", 32))
        if _cluster < 1:
            raise ValueError("conditional_memory_hard_max_per_cluster 必须 >=1")
        _min = int(getattr(cfg, "conditional_memory_min_count", 2))
        if _min < 2:
            raise ValueError("conditional_memory_min_count 必须 >=2")
        if _min > _fresh + _hard:
            raise ValueError("conditional_memory_min_count 不能超过 fresh+hard 容量")
        _cf_size = int(getattr(cfg, "conditional_memory_cf_size", 128))
        if _cf_size < 1:
            raise ValueError("conditional_memory_cf_size 必须 >=1")
        _cf_tau = float(getattr(cfg, "conditional_memory_cf_tau", 0.8))
        if not math.isfinite(_cf_tau) or not (-1.0 <= _cf_tau <= 1.0):
            raise ValueError("conditional_memory_cf_tau 必须位于 [-1,1]")
        _cf_age = int(getattr(cfg, "conditional_memory_cf_max_age", 512))
        if _cf_age < 1:
            raise ValueError("conditional_memory_cf_max_age 必须 >=1")
        _cf_cluster = int(getattr(cfg, "conditional_memory_cf_max_per_cluster", 32))
        if _cf_cluster < 1:
            raise ValueError("conditional_memory_cf_max_per_cluster 必须 >=1")
        _cf_min = int(getattr(cfg, "conditional_memory_cf_min_count", 2))
        if _cf_min < 1:
            raise ValueError("conditional_memory_cf_min_count 必须 >=1")
        if _cf_min > _cf_size:
            raise ValueError("conditional_memory_cf_min_count 不能超过 cf_size")
    _sm_w = float(getattr(cfg, "source_margin_weight", 0.0) or 0.0)
    if not math.isfinite(_sm_w) or _sm_w < 0.0:
        raise ValueError("source_margin_weight 必须为有限非负数")
    if _sm_w > 0.0:
        if not bool(getattr(cfg, "conditional_memory_enable", False)):
            raise ValueError("source_margin_weight>0 需要 conditional_memory_enable=True")
        if str(getattr(cfg, "source_margin_mode", "both")) not in (
                "txt_from_img", "img_from_txt", "both"):
            raise ValueError("source_margin_mode 只支持 txt_from_img|img_from_txt|both")
        _sm_margin = float(getattr(cfg, "source_margin_margin", 0.1))
        if not math.isfinite(_sm_margin) or _sm_margin < 0.0:
            raise ValueError("source_margin_margin 必须为有限非负数")
    if bool(getattr(cfg, "teacher_audit_enable", False)):
        if not bool(getattr(cfg, "conditional_memory_enable", False)):
            raise ValueError("teacher_audit_enable 需要 conditional_memory_enable=True")
        if not bool(getattr(cfg, "teacher_global_token", False)):
            raise ValueError("teacher_audit_enable 需要 teacher_global_token=True")
        _ta_anchor = int(getattr(cfg, "teacher_audit_anchor_size", 128))
        _ta_audit = int(getattr(cfg, "teacher_audit_audit_size", 128))
        if _ta_anchor < 1 or _ta_audit < 1:
            raise ValueError("teacher_audit anchor/audit 容量必须 >=1")
        _ta_agree = float(getattr(cfg, "teacher_audit_tau_agree", 0.9))
        _ta_disagree = float(getattr(cfg, "teacher_audit_tau_disagree", 0.5))
        if not math.isfinite(_ta_agree) or not (0.0 <= _ta_agree <= 1.0):
            raise ValueError("teacher_audit_tau_agree 必须位于 [0,1]")
        if not math.isfinite(_ta_disagree) or not (0.0 <= _ta_disagree <= 1.0):
            raise ValueError("teacher_audit_tau_disagree 必须位于 [0,1]")
        if _ta_disagree >= _ta_agree:
            raise ValueError("teacher_audit_tau_disagree 必须小于 tau_agree")
        _ta_fn = float(getattr(cfg, "teacher_audit_fn_tau", 0.9))
        if not math.isfinite(_ta_fn) or not (0.0 <= _ta_fn <= 1.0):
            raise ValueError("teacher_audit_fn_tau 必须位于 [0,1]")
        _ta_age = int(getattr(cfg, "teacher_audit_max_age", 512))
        if _ta_age < 1:
            raise ValueError("teacher_audit_max_age 必须 >=1")
        _ta_cluster = int(getattr(cfg, "teacher_audit_max_per_cluster", 32))
        if _ta_cluster < 1:
            raise ValueError("teacher_audit_max_per_cluster 必须 >=1")
    _hp_w = float(getattr(cfg, "hard_pair_token_weight", 0.0) or 0.0)
    if not math.isfinite(_hp_w) or _hp_w < 0.0:
        raise ValueError("hard_pair_token_weight 必须为有限非负数")
    if _hp_w > 0.0 and not bool(getattr(cfg, "hard_pair_token_enable", False)):
        raise ValueError("hard_pair_token_weight>0 需要 hard_pair_token_enable=True")
    if bool(getattr(cfg, "hard_pair_token_enable", False)):
        if not bool(getattr(cfg, "conditional_memory_enable", False)):
            raise ValueError("hard_pair_token_enable 需要 conditional_memory_enable=True")
        _hp_cap = int(getattr(cfg, "hard_pair_token_capacity", 16))
        if _hp_cap < 1:
            raise ValueError("hard_pair_token_capacity 必须 >=1")
        _hp_min = int(getattr(cfg, "hard_pair_token_min_count", 1))
        if _hp_min < 1 or _hp_min > _hp_cap:
            raise ValueError("hard_pair_token_min_count 必须位于 [1,capacity]")
        _hp_margin = float(getattr(cfg, "hard_pair_token_margin", 0.1))
        if not math.isfinite(_hp_margin) or _hp_margin < 0.0:
            raise ValueError("hard_pair_token_margin 必须为有限非负数")
    _hpt_w = float(getattr(cfg, "hard_pair_text_token_weight", 0.0) or 0.0)
    if not math.isfinite(_hpt_w) or _hpt_w < 0.0:
        raise ValueError("hard_pair_text_token_weight 必须为有限非负数")
    if _hpt_w > 0.0 and not bool(getattr(
            cfg, "hard_pair_text_token_enable", False)):
        raise ValueError(
            "hard_pair_text_token_weight>0 需要 hard_pair_text_token_enable=True")
    if bool(getattr(cfg, "hard_pair_text_token_enable", False)):
        if not bool(getattr(cfg, "conditional_memory_enable", False)):
            raise ValueError(
                "hard_pair_text_token_enable 需要 conditional_memory_enable=True")
        _hpt_cap = int(getattr(cfg, "hard_pair_text_token_capacity", 16))
        if _hpt_cap < 1:
            raise ValueError("hard_pair_text_token_capacity 必须 >=1")
        _hpt_min = int(getattr(cfg, "hard_pair_text_token_min_count", 1))
        if _hpt_min < 1 or _hpt_min > _hpt_cap:
            raise ValueError("hard_pair_text_token_min_count 必须位于 [1,capacity]")
        _hpt_margin = float(getattr(cfg, "hard_pair_text_token_margin", 0.0))
        if not math.isfinite(_hpt_margin) or _hpt_margin < 0.0:
            raise ValueError("hard_pair_text_token_margin 必须为有限非负数")
    fb_w = float(getattr(cfg, "frozen_bank_weight", 0.0) or 0.0)
    if not math.isfinite(fb_w) or fb_w < 0.0:
        raise ValueError("frozen_bank_weight 必须为有限非负数")
    if fb_w > 0.0:
        if getattr(cfg, "image_frontend", None) != "siglip2" or getattr(cfg, "text_frontend", None) != "siglip2_text":
            raise ValueError("frozen_bank_weight>0 需要 siglip2 图像/文本前端")
        if str(getattr(cfg, "frozen_bank_loss", "siglip")) not in ("siglip", "infonce"):
            raise ValueError("frozen_bank_loss 只支持 siglip|infonce")
        if str(getattr(cfg, "frozen_bank_head_kind", "linear")) not in ("linear", "mlp"):
            raise ValueError("frozen_bank_head_kind 只支持 linear|mlp")
        _fb_q = int(getattr(cfg, "frozen_bank_queue", 256))
        if _fb_q < 2:
            raise ValueError("frozen_bank_queue 必须 >=2")
        _fb_m = int(getattr(cfg, "frozen_bank_min_queue", 32))
        if _fb_m < 2 or _fb_m > _fb_q:
            raise ValueError("frozen_bank_min_queue 必须位于 [2,queue]")
        _fb_t = float(getattr(cfg, "frozen_bank_temperature", 0.07))
        if not math.isfinite(_fb_t) or _fb_t <= 0.0:
            raise ValueError("frozen_bank_temperature 必须为正有限数")
        if not math.isfinite(float(getattr(cfg, "frozen_bank_bias", 0.0))):
            raise ValueError("frozen_bank_bias 必须为有限数")
    tk_w = float(getattr(cfg, "teacher_key_contrast_weight", 0.0) or 0.0)
    _tk_src = str(getattr(cfg, "teacher_key_query_source", "content"))
    if _tk_src not in ("content", "tokens"):
        raise ValueError("teacher_key_query_source 只支持 content|tokens")
    if not math.isfinite(tk_w) or tk_w < 0.0:
        raise ValueError("teacher_key_contrast_weight 必须为有限非负数")
    if _tk_src == "tokens" and tk_w <= 0.0:
        raise ValueError("teacher_key_query_source=tokens 需要 teacher_key_contrast_weight>0")
    if tk_w > 0.0:
        if not bool(getattr(cfg, "teacher_global_token", False)):
            raise ValueError("teacher_key_contrast_weight>0 需要 teacher_global_token=True")
        if str(getattr(cfg, "teacher_key_contrast_loss", "siglip")) not in ("siglip", "infonce"):
            raise ValueError("teacher_key_contrast_loss 只支持 siglip|infonce")
        if str(getattr(cfg, "teacher_key_contrast_kind", "linear")) not in ("linear", "mlp"):
            raise ValueError("teacher_key_contrast_kind 只支持 linear|mlp")
        _tk_qsize = int(getattr(cfg, "teacher_key_contrast_queue", 256))
        if _tk_qsize < 2:
            raise ValueError("teacher_key_contrast_queue 必须 >=2")
        _tk_min = int(getattr(cfg, "teacher_key_contrast_min_queue", 32))
        if _tk_min < 2 or _tk_min > _tk_qsize:
            raise ValueError("teacher_key_contrast_min_queue 必须位于 [2,queue]")
        _tk_temp = float(getattr(cfg, "teacher_key_contrast_temperature", 0.07))
        if not math.isfinite(_tk_temp) or _tk_temp <= 0.0:
            raise ValueError("teacher_key_contrast_temperature 必须为正有限数")
        if not math.isfinite(float(getattr(cfg, "teacher_key_contrast_bias", -10.0))):
            raise ValueError("teacher_key_contrast_bias 必须为有限数")
        _tk_eg = float(getattr(cfg, "teacher_key_contrast_energy_gamma", 0.2))
        if not math.isfinite(_tk_eg) or _tk_eg <= 0.0:
            raise ValueError("teacher_key_contrast_energy_gamma 必须为正有限数")
    grad_block = float(getattr(cfg, "cross_text_decoder_grad_block", 0.0) or 0.0)
    if not math.isfinite(grad_block) or grad_block not in (0.0, 1.0):
        raise ValueError("cross_text_decoder_grad_block 仅支持 0（旧行为）或 1（完全阻断）")
    if grad_block == 1.0:
        auxiliary = ("cross_cf_weight", "cross_target_logit_weight",
                     "cross_ms_weight", "cross_zero_util_weight")
        if any(float(getattr(cfg, name, 0.0) or 0.0) > 0.0 for name in auxiliary):
            raise ValueError(
                "C117 仅投影主 cross_txt CE；暂不与 C1/C25/C100/C111 辅助 CE 同开")
    ms_w = float(getattr(cfg, "cross_ms_weight", 0.0) or 0.0)
    if not math.isfinite(ms_w) or ms_w < 0.0:
        raise ValueError("cross_ms_weight 必须为有限非负数")
    if int(getattr(cfg, "cross_ms_max_sources", 3)) < 1:
        raise ValueError("cross_ms_max_sources 必须 >=1")
    bow_w = float(getattr(cfg, "caption_bow_weight", 0.0) or 0.0)
    if not math.isfinite(bow_w) or bow_w < 0.0:
        raise ValueError("caption_bow_weight 必须为有限非负数")
    _bow_vocab = int(getattr(cfg, "caption_bow_vocab_size", 0))
    if _bow_vocab < 0 or (_bow_vocab > 0 and _bow_vocab < 2):
        raise ValueError("caption_bow_vocab_size 必须为 0（加载 tokenizer 前占位）或 >=2")
    if bow_w > 0.0 and require_content_ids and _bow_vocab < 2:
        raise ValueError("caption_bow_weight>0 在模型/训练校验时需要 caption_bow_vocab_size>=2")
    # vocab=0 只允许出现在 tokenizer 加载前的 build_config 占位期；训练入口在
    # 模型创建前写入实际词表并再次 validate，MultimodalJEPA 也会拒绝 0。
    if getattr(cfg, "cross_text_content_only_ce", False):
        if not getattr(cfg, "cross_text_dense_ce", False):
            raise ValueError("cross_text_content_only_ce=True 要求 cross_text_dense_ce=True")
        if require_content_ids and not getattr(cfg, "text_special_token_ids", ()):
            raise ValueError("cross_text_content_only_ce=True 需要非空 text_special_token_ids")
    return cfg


def validate_tokenizer_frontend(cfg, tokenizer):
    """运行时核对词表/id 协议；cfg 本身不持久化 tokenizer 的全部身份。

    只在训练/诊断已经构造 tokenizer 后调用，避免 config 层 import transformers。
    不验证文本语义或 checkpoint 中旧 id 映射是否一致；那些由 tokenizer_meta 和
    同一模型名负责。
    """
    frontend = getattr(cfg, "text_frontend", "patch")
    meta_type = getattr(tokenizer, "tokenizer_type", None)
    if frontend == "siglip2_text" and meta_type != "siglip_text":
        raise ValueError("text_frontend=siglip2_text 必须配套 --tokenizer siglip_text")
    # 反向组合（siglip_text 词表 + patch 随机 embedding）是合法消融：
    # 词表可独立于预训练文本塔使用，不能禁止。
    return cfg


def build_config(preset="1b", **overrides):
    cfg = MJEPAConfig(**PRESETS.get(preset, {}))
    for key, value in overrides.items():
        if value is not None and hasattr(cfg, key):
            setattr(cfg, key, value)
    return validate_cross_modal_config(cfg, require_content_ids=False)


def config_from_checkpoint(raw_cfg):
    """从 checkpoint 的原始 cfg 字典恢复配置，统一处理旧字段迁移。

    训练 resume、推理和诊断工具必须共用此入口：已删除字段直接忽略；历史
    ``align_var_weight`` 在 escape 未显式设置时迁移到 ``escape_loss_weight``。
    只做与权重结构无关的损失字段迁移，不根据当前 CLI 覆盖 checkpoint。
    """
    known = set(MJEPAConfig.__dataclass_fields__)
    values = dict(raw_cfg or {})
    if "sample_pool_kind" not in values:
        # 2026-12-12 起新建配置默认 crossattn；旧 ckpt 没有该字段时其实际
        # 历史路径是 masked mean，必须保留，不能加载时随机启用新模块。
        values["sample_pool_kind"] = "mean"
    if "sample_contrast_weight" not in values:
        # 2026-12-12 前该字段默认 0。旧 ckpt 缺省意味着未启用，而不是采用
        # 新建配置的 InfoNCE=1；显式保存的 0/1 均原样保留。
        values["sample_contrast_weight"] = 0.0
    if "sample_contrast_use_teacher_global" not in values:
        # 历史行为：teacher_global_token 存在时优先用教师 g 做样本对比。
        values["sample_contrast_use_teacher_global"] = True
    if values.get("escape_loss_weight") in (None, 0.0, 0):
        old_var = values.get("align_var_weight")
        if old_var not in (None, 0.0, 0):
            values["escape_loss_weight"] = old_var
    return validate_cross_modal_config(
        MJEPAConfig(**{k: v for k, v in values.items() if k in known}))


@dataclass(frozen=True)
class TrainDefaults:
    """训练编排默认值（单一事实源，与模型超参同驻本文件）。

    模型结构 / 损失权重的默认值在上方 `MJEPAConfig`；本类只承载「训练编排」默认值
    （步数 / batch / lr / 优化器 / 数据源 / 落盘等）。`training.train` 的 argparse 对
    这些项一律 `default=None`，parse 后由本类回填，保证只有一个权威来源，避免「改了默认却没生效」的漂移。

    数值依据：
    * `preset`/`grad_accum`/`save_dtype` 等沿用 math.md 与 `MJEPAConfig` 已标定的默认；
      `preset` 默认 1b（CUDA 生产默认；前端、核心与解码器层数由 PRESETS 分别配置）。
    * `lr` 从旧的 2e-3 修正为 2e-4：2e-3 对 0.3b+ 预训偏高（典型 1e-4~3e-4），与 AutoDL 实测生产值一致；
      tiny/CPU 冒烟也安全（loss 正常下降）。CPU 上 `optim=adamw8bit` 会被 `build_optimizer` 自动回退 AdamW。
    * 入口默认都「不传这些项」→ 自动取本文件默认；只有环境 / 规模特异的项才显式覆盖（AutoDL / dev 冒烟）。
    """

    # —— 规模 / 优化（机器人默认 B=1；满足资源、延迟与样本独立性时可放宽，云端冷启动显式放大）——
    preset: str = "1b"  # 默认训练 1B（CUDA 生产默认）；0.3b 仍可显式指定（N>d 从 0.3b 起）
    steps: int = 200  # 冒烟步数；生产由入口覆盖（AutoDL 10000+）
    batch_size: int = 1  # 默认单样本前向，保证机器人显存/延迟底线；多路样本、短轨迹或 replay 可显式设为 2/4
    grad_accum: int = 4  # 默认累积 4 个 microbatch 后更新，B>1 时可同步调整；设 1 为严格单样本更新实验，不保证所有统计可估计
    lr: float = 2e-4  # 旧默认 2e-3 偏高，按 AutoDL 实测修正（1e-4~3e-4 区间）；尚未按有效 batch 自动缩放
    optim: str = "adamw8bit"  # bitsandbytes 省显存；CPU/未装时 build_optimizer 自动回退 AdamW
    max_grad_norm: float = 1.0  # 小样本更新的全局梯度裁剪；0=不裁剪，仅记录 grad_norm 供诊断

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
    save_dtype: str = "fp32"  # docs/getting-started.md：training.train 默认 fp32；大规模用 bf16
    save_every: int = 0  # 每 N 步原子落盘（0=仅结束时）
    resume: str = ""  # 从 checkpoint 续训
    ledger: str = ""  # 数据台账 SQLite（空=关）
    logdir: str = "runs/tensorboard"  # 空字符串关闭 TensorBoard
    diag_every: int = 25  # 重诊断/IPR/M̄ 健康统计间隔；首尾步始终采集
    prefetch: int = 2  # 真实数据后台预取样本数（0=关；仅独立评估流启用）
    flow_stage_steps: int = 0  # >0 主训练后进入 Flow 阶段（§4.2(e)）
    health_samples: int = 4  # 健康断言平均的 batch 数


DEFAULTS = TrainDefaults()
