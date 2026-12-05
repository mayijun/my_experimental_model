"""全仓配置单一事实源：模型结构 + 损失权重 + 训练编排默认值。

历史上模型超参在本文件、训练编排默认值在 `training/train_config.py`，两处易漂移。
现合并到本文件：
* `MJEPAConfig` + `PRESETS` + `build_config`：模型结构 / 损失权重（math.md 契约）。
* `TrainDefaults` + `DEFAULTS`：训练编排默认值（步数 / batch / lr / 优化器 / 数据源 / 落盘）。

`training/train_config.py` 仅保留向后兼容的 re-export，不再定义默认值。
入口脚本（AutoDL / dev 冒烟）一律只覆盖「环境 / 规模特异」项，其余不传 → 自动取本文件默认。

修改任意字段即可在「冒烟验证」与「大规模训练」间伸缩；PRESETS 只是常用起点。
"""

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
    backbone: str = "hybrid"   # 前端 / 核心 / 解码器主干：transformer / mamba / hybrid。
    attn_layers: int = 2       # 前端 hybrid 下前 attn_layers 层为注意力，其余为 SSM。
    share_trunk: bool = False   # 图文共享同一个 d 维 Z 关系核心；前端仍按模态独立。
    embed_factor: int = 0       # 文本词嵌入低秩分解维 F（0=关闭）。
    text_max_len: int = 16      # 文本独立最大长度，不再由图像 patch 数推导。
    readout_pool: str = ""      # 已废弃：W4 去池化；仅保留旧 cfg/CLI 字段兼容性。
    # 图像前端：patch（单层卷积，冒烟）/ siglip2（LLaDA-V 前端：SigLIP-2 + MLP 投影 → 连续 Z）
    image_frontend: str = "patch"
    siglip2_model: str = "google/siglip2-base-patch16-224"
    freeze_vision: bool = True  # 冻结 SigLIP-2 视觉编码器（LLaDA-V 默认冻结，只训 MLP 投影 + 主干）。
    ema_decay: float = 0.99    # 目标编码器的 EMA 系数 μ。
    mask_ratio: float = 0.5    # JEPA 掩码比例。
    temperature: float = 0.07  # InfoNCE 温度。
    # 损失权重
    jepa_weight: float = 1.0
    recon_weight: float = 1.0
    cross_weight: float = 0.5   # 硬对齐（双向重建）权重。
    align_weight: float = 0.1   # InfoNCE 软对齐权重。
    align_warmup_steps: int = 500  # 软对齐权重 warmup：前 N 步把 align_weight 从 0 线性 ramp 到 0.1。动机见 math.md §2.2.8（实测 align 梯度是反塌缩逃逸项 align_var/align_gauss 的 ~1000×，训练首步即把起步退化的 CLS——不同输入 cos≈0.93——锁死在塌缩盆地；warmup 让反塌缩先把表征铺开，再逐步介入对齐）。=0 关闭（恒为 align_weight，旧行为，向后兼容）。
    # —— 二阶反塌缩统一为谱势（math.md §2.2.10.7，2026-12-03 架构精简）——
    # 原 token 空间 var/cov、align 空间 gauss/cov、align_ema_var、token_rank 均为谱势族可等价替代项
    # （零集 {C=I} 被谱势覆盖，Lean spectralPenalty_zero_iff_gauss_cov_zero /
    # spectralPenalty_zero_implies_all_second_order_zero；且谱势塌缩点逃逸梯度非消失），已从总损失
    # 删除，由 align_spectral + token_spectral 统一承担二阶反塌缩；escape_loss 保留作 onset 放大器。
    # 已移除字段：var_weight / cov_weight / align_cov_weight / align_gauss_weight / align_ema_weight /
    # align_ema_alpha / token_rank_weight。原 align_var_weight 更早已并入 escape_loss（τ=1.0 逐字等价）。
    cls_readout_weight: float = 0.0  # 已废弃：W4 去池化后无 cls_readout 模块；字段仅用于旧 cfg 解析。
    # Wang-Isola 均匀性损失（§2.2.9 EBReg/IConE 退化方案）：作用于 [CLS] 对齐嵌入，
    # log Σ_{i≠j} exp(-t·‖z_i-z_j‖²) 最小化 = 超球面铺开，构造排除塌缩（无参数、O(B²)）。
    # Lean: EBReg.distinct_pair_implies_pos_dist（非塌缩严格 > 塌缩的 0）。
    uniformity_weight: float = 0.1    # 均匀性损失权重（0=关闭）
    uniformity_temp: float = 2.0      # 均匀性温度 t（越大越强调远距离排斥）
    # —— readout 均匀性（§2.2.8 修复：塌缩精确发生点=归一化 readout 方向）——
    # 直接把 uniformity_loss 作用在 L2 归一化的 readout img_cls/txt_cls（投影前）上，
    # 命中可观测坐标 readout_cos_img（fresh-init 已 0.94、训练后 0.98 的结构性均值池化塌缩）。
    # 与 align_unif（投影后）互补；无门控从 step 1 生效（同 align_var/align_gauss）。
    # Lean: Uniformity.unifLoss_continuous（保 Z 连续，不引入量化）+
    # Uniformity.twoPointUnif_strictly_decreasing_in_spread（塌缩点非零逃逸梯度，
    # 对比 DistributionReg.gaussPenalty_hasDerivAt_collapse 的梯度消失）。
    # 默认 0 = 关闭，向后兼容；开启推荐 0.2~0.3。
    readout_unif_weight: float = 0.0
    readout_unif_ac_buffer: bool = True  # §2.2.14.16.3：readout_unif 跨 grad_accum microbatch 拼接（与 align_unif 同语义），在 B_eff 上估均匀性；False 退回 per-microbatch（单因子对照）

    # —— readout 空间配对跨模态对齐（命题 C，§2.2.8 实现补强第 7 项）——
    # L_pair_readout = mean_k (1 - cos(img_cls_k, txt_cls_k))，在归一化 readout 空间拉近
    # 配对跨模态对，治 cross_cos_sim 塌向 0；与 readout_unif 作用在不相交的对上。
    # 保 Z 连续 + 不破坏塌缩排除（Lean Uniformity.pairAlign_continuous /
    # combined_excludes_collapse）。默认 0 = 关闭，向后兼容。
    pair_readout_align_weight: float = 0.0

    # —— 冻结初始化锚点（Human-JEPA / SALT，§2.2.4(d) + DINOv3 Gram teacher）——
    # f₀ = 在线编码器的冻结副本，永不 EMA 更新；cls_readout 与 Gram-anchoring 都锚到它，
    # 切断「在线塌缩 → EMA 目标跟塌缩 → 锚点失守」的连锁（Lean: Anchor.frozen_anchor_stationary）。
    anchor_frozen: bool = True
    # —— 图像 block masking（I-JEPA，§2.2.1）：连续多块掩码阻断「抄相邻可见 patch」捷径 ——
    block_mask: bool = True          # 图像侧用块掩码替代逐位置 Bernoulli（文本侧仍逐位置/span）
    block_mask_num: int = 4          # I-JEPA 式多块掩码的块数
    # —— 分布正则（LeWorldModel/LeJEPA/UniJEPA，§2.2.4(b) 补强）：对齐空间高斯 χ² 正则 ——
    # —— 谱势反塌缩（math.md §2.2.10/§2.2.11/§2.2.10.7，Lean: SpectralAntiCollapse.* 无 sorry/axiom）——
    # L_ρ = (1/d) Σ_i ρ(λ_i)，λ_i 为 M̄ 未缩放居中 Gram 按总体 n 归一化后的特征值。
    # 【架构统一 · 2026-12-03；口径修正 2026-12-04】谱势是 align/token 的二阶项。
    # 当前统一使用总体协方差 C/n；均值版零集见 meanGaussSpectralPenalty_zero_iff_isotropic。
    # 理想模型下零集可统一 gauss/cov，但这不证明训练动力学等价；标量 ρ'(0) 也不是
    # X/编码器梯度非零的证明，逃逸仍需实测。
    # align_spectral（spectral_weight）作用投影空间；token_spectral（token_spectral_weight）作用
    # backbone token Z（n=B×N 大→协方差可满秩，零集可达）。经 M̄ observe 复用 C（M2 梯度局部性）。
    # escape_loss 保留作 onset 放大器（用户决策）；spectral_reg="none" 关闭谱势（退回仅 escape+higher+score）。
    spectral_reg: str = "gauss"      # none | gauss | bures | logdet | logsq（候选实验）
    spectral_weight: float = 0.0    # 已废弃的 align 空间权重；新实现统一使用 token_spectral_weight。
    token_spectral_weight: float = 0.3  # 有效 token Z 的谱势权重；不再观察 align/pooled 空间。
    token_trace_weight: float = 0.0     # 平均谱能量 >1 时的 hinge²；候选防膨胀项，默认关闭。
    token_within_weight: float = 0.0    # 序列内 Cw 的 rank-adaptive 谱势；0=关闭。
    # 序列均值 between 项的独立实验权重；默认 0。启用时以每序列有效 token 数的
    # 等长近似 L 缩放样本均值协方差，不把 Cov(mean) 直接钉到 I。
    token_between_weight: float = 0.0
    # full：保留完整 d×d gauss（n<d+1 时零集不可达，结构性正损失不是纯训练失败）。
    # rank_adaptive：实验性 L_r=(||Σ||_F²-2trΣ+r)/r，r=min(n-1,d)，只约束可估计方向。
    spectral_smallbatch_mode: str = "full"
    # —— EMA 方差估计量反塌缩（math.md §2.2.8 命题 9 / P3）——已移除（2026-12-03 架构精简）——
    # align_ema_weight / align_ema_alpha：3B 实测死路（§2.2.8 项目 9），且为谱势族可等价替代项
    # （gauss 的零集子集），由谱势统一承担二阶反塌缩。M̄ 双时间常数 ema_fast/slow 仍保留作漂移
    # 诊断（Δ=σ_fast−σ_slow），由 mbar_ema_alpha / mbar_ema_fast_alpha / mbar_ema_slow_alpha 控制。
    # —— 反塌缩逃逸损失 L_esc（math.md §2.2.8.3，Lean: AntiCollapse/SecondOrder/EscapeLoss.*）——
    # onset-gated hinge：L_esc = w·λ·mean_j relu(τ−σ_j)，σ_j 取自 align 空间 M̄ B_eff 矩（与 gauss 同口径）。
    # G'(0)=−1≠0 绕开 gauss 在塌缩点导数为 0 的 1560× 陷阱；健康点 σ≥τ ⇒ 恒 0 不扰动对齐（P_esc.2）；
    # 放进 adapt_avg 集合复用 Adapt-M5 λ_m onset 门控（adapt 关 ⇒ λ≡1）。
    # 【默认开启】已取代被删除的 align_var：二者在 τ=1.0 时逐字等价（同一 var_from_moments 实现，
    # 实测曲线完全重合），escape 是 τ 可配的严格推广。默认 0.5 / τ=1.0 = 旧 align_var 默认行为（B≥2 逐字等价）。
    escape_loss_weight: float = 0.5  # w_esc；默认 0.5（顶替已删除的 align_var）。0=关闭（无方差逃逸，非旧行为）
    escape_loss_tau: float = 1.0     # τ 阈值：σ_j≥τ 判健康；1.0 = 旧 align_var 的 relu(1−σ) 口径
    # —— 方向 A：边际高阶矩（峰度）反塌缩（math.md §2.2.14.8，Lean a1–a4 已证无 sorry）——
    # M̄ 扩展存边际 M3/M4（未缩放求和 [D]），Pébay 在线递推 / Chan 合并与二阶同架构，小 batch 友好。
    # L_higher = w·mean_j (M4_j/n − 3)²：目标 m4=3（标准正态 E[z⁴]，与 gauss/cov 的 σ²→1 同目标族），
    # 闭合 M6 缺口——二阶损失=0 但边际四阶残差>0 的退化（witness (±√2,0),(0,±√2)）。作用于 align 空间，
    # 经 adapt_avg 跨模态组合，与 spectral 同口径。矩始终累积（开销可忽略），仅损失是否计入由 w 门控。
    # 诚实边界：A 只补**边际**高阶，不替代 score_anchor / 核（跨维联合），二者须叠加（math.md §2.2.14.8）。
    # 默认 0.1 开启（1b/18attn+6ssm 300 步对照：0.5 过大——loss 贡献 ~4.5 且 pooled_std/z_std 反而低于 ctrl，
    # 故降到 0.1 保留四阶反塌缩信号而不主导优化；0=关闭退回旧行为）。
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
    adapt_gate_space: str = "token"   # 诊断信号取自哪个 space（token 主表征 / align 对齐投影）
    # —— DINOv3 Gram-anchoring（§3.4）：冻结 Gram teacher 锚定 dense 特征 Gram 矩阵 ——
    gram_anchor_weight: float = 0.1  # ‖X_S·X_Sᵀ − X_G·X_Gᵀ‖²_F，X_G 来自冻结锚点
    # Gram 矩阵为 O(N²)（N=token 数）。3B/7B 档 N=4096，峰值显存 = 4·B·N²·2B（gs+gg+diff+grad，bf16）。
    # 按 A800 80GB 等比例（Gram 项占 1% ≈ 819MB）：batch≤8 时完整 Gram ≤1GB，覆盖最大 N=4096 无需采样；
    # 仅 batch≥16 才需下调（K=⌊√(819MB/(8·B))⌋：B=16→2590、B=32→1831）。默认 4096 覆盖全部档。
    # 采样对 N 维无放回随机取 K 个 token，student/teacher 共用同一组索引（完整 Gram 的随机子采样近似，不改 §3.4 的 L_Gram）。
    gram_max_tokens: int = 4096       # 0=不采样（完整 Gram）；N>K 时采样到 K。tiny/small N=16 不受影响

    # —— 对齐方法（§3.4）：跨模态软对齐信号源，默认 BYOL（无负样本、无 batch 依赖）——
    alignment_method: str = "dinov3" # infonce（软对齐兜底）/ byol / dino / dinov3（DINO centering + Gram-anchoring，默认）
    byol_proj_dim: int = 0           # BYOL/DINO 投影输出维；0 表示 = dim
    byol_hidden_dim: int = 0         # 投影/预测头隐层维；0 表示 = 4*dim
    byol_ema_decay: float = 0.99     # BYOL 目标投影头 EMA
    dino_teacher_temp: float = 0.04  # DINO 教师温度（锐化，越低越尖）
    dino_student_temp: float = 0.1   # DINO 学生温度
    dino_center_momentum: float = 0.9  # DINO centering 动量
    # —— 对齐归一化解耦（§2.2.8.2 路径 b / Lean 定理 cosineAlignLoss_scale_invariant）——
    # 对齐损失前对四个张量（online img/txt + target img/txt）做 L2 归一化，使软对齐 A 只依赖
    # 表征方向、不依赖整体幅度 ⇒ align 无法通过压缩跨样本幅度获利，A'(0) 的幅度分量消失，
    # 打破低位锁死（定理 local_min_right_of_collapse）。反塌缩 align_gauss/align_var 仍作用在
    # 未归一化的 model.embed 原始输出上（需测原始 std 才有逃逸梯度），二者彻底解耦。
    # byol/infonce 的 cosine 内部已归一化（定理 4 已天然满足），此项主要补齐 dino/dinov3
    # （softmax 对正缩放不不变 + student 无 final LayerNorm ⇒ 幅度自由）的缺口。
    # 默认 True：.trae 1b 对照证明有益（loss 更低、pooled_std 更高，findings.md §4.2a，置信度中-高）；
    # math.md §2.2.8.2 推导 + Lean cosineAlignLoss_scale_invariant 已就位，属激活已验证机制。
    # 开启不破坏 Z 连续（L2 归一化连续，eps 兜底）。
    align_normalize: bool = True

    # —— 交叉掩码（§3.2 式 18）：本模态剩余 + 其他模态联合预测被掩部分，防模态坍缩 ——
    cross_mask: bool = True          # 启用跨模态交叉掩码
    cross_mask_weight: float = 1.0   # 交叉掩码损失权重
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
    pac_readout_lr_scale: float = 1.0  # 读出头 attn_pool.query 独立 lr 倍数（方案 B，§3.4；1.0=不剥离=向后兼容）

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
    psi_var_ac_buffer: bool = True   # §2.2.14.16.1：psi 输出 Z* 的方差正则（防线 3）接入 M̄，在 B_eff 上估（与 token/align/h/pooled 同口径）；False 退回 per-microbatch variance_loss（单因子对照，等价旧行为）
    # —— §2.2.8.1.4 命题 D：打破共模读出塌缩 ——
    psi_pooled_var_weight: float = 0.0   # 已废弃：pooled PSCO 路径已移除。
    psi_pooled_cov_weight: float = 0.0   # 已废弃：pooled PSCO 路径已移除。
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

    # —— EBReg 反塌缩 score 场（§2.2.9 速度-分数对偶）：复用 Flow 速度场主干 + score 头 ——
    # Lean `velocity_score_duality` 证明 OT 直线路径下速度 u 与 score s 仿射等价，可共享主干只换一个头。
    # score 头由 DSM（去噪 score matching）训练、entropy_max 把 encoder 推向最大熵目标 N(0,I)。
    score_enabled: bool = True         # 启用 score 头（VelocityField 共享主干双头）
    score_dsm_weight: float = 0.1      # DSM score 训练权重（训 score 头拟合 Z 的 score）
    score_anchor_weight: float = 0.1   # score 锚权重（encoder 反塌缩：‖z+s_ψ(z)‖² 最小化 = 推向 N(0,I)）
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
    curriculum_require_anticollapse: bool = False  # 是否叠加抗塌缩就绪条件才推进 S3；默认 False（LowVarianceEquilibrium 证明 align_gauss 逃逸困难，
                                           # 硬门槛可能永不推进），仅记录 pooled_std/align_gauss 供观测
    curriculum_use_mbar_delta: bool = False   # 合成门控：是否把 M̄ 方差尺度漂移 Δ=σ_fast−σ_slow 合取进 S3 推进判据（math.md §3.4.2）；
                                           # 默认 False=仅用质心 drift（逐字等价旧路径）；True 时需 drift<ε 且 |Δ|<δ 才推进
                                           # （Lean combined_stricter_than_base 已证合成更严=只延迟、不误推进；Δ≡0 回退等价旧路径）。
    curriculum_mbar_delta_eps: float = 0.1   # 合成门控 Δ 平稳阈值 δ（设计断言，tiny 冒烟标定）：|mean(σ_fast)−mean(σ_slow)|<δ 判定尺度平稳；
                                           # align 空间 Δ 从 M̄ EMA 读出（cumulative_memory.health_diagnostics），与 §2.2.14.11 Adapt-M5 同口径。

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
    # 生产档统一 18 层注意力前端（18 attn + 其余 SSM）：0.3b/1b depth=24 → 18+6；3b/7b depth=32 → 18+14。
    # 基类 attn_layers 默认 2 留给 tiny/small/base 冒烟档（保留 SSM 路径覆盖）；encoder.py 会钳位到 depth。
    "0.3b": dict(image_size=256, patch_size=8, hidden_dim=1024, dim=256, depth=24, heads=16, share_trunk=True,
                text_max_len=1024, frontend_depth=8, core_depth=6, core_attn_layers=2, attn_layers=6,
                embed_factor=128, flow_depth=12, flow_adaln=True, flow_steps=20, grad_checkpoint=True),
    "1b": dict(image_size=256, patch_size=8, hidden_dim=2048, dim=512, depth=24, heads=16, share_trunk=True,
               text_max_len=1024, frontend_depth=8, core_depth=6, core_attn_layers=2, attn_layers=6,
               embed_factor=128, flow_depth=12, flow_adaln=True, flow_steps=20, grad_checkpoint=True),
    "3b": dict(image_size=512, patch_size=8, hidden_dim=3072, dim=768, depth=32, heads=32, share_trunk=True,
               text_max_len=4096, frontend_depth=10, core_depth=8, core_attn_layers=2, attn_layers=8,
               embed_factor=128, flow_depth=12, flow_adaln=True, flow_steps=20, grad_checkpoint=True),
    "7b": dict(image_size=512, patch_size=8, hidden_dim=4096, dim=1024, depth=32, heads=32, share_trunk=True,
               text_max_len=4096, frontend_depth=14, core_depth=8, core_attn_layers=2, attn_layers=10,
               embed_factor=128, flow_depth=12, flow_adaln=True, flow_steps=20, grad_checkpoint=True),
}


def build_config(preset="1b", **overrides):
    cfg = MJEPAConfig(**PRESETS.get(preset, {}))
    for key, value in overrides.items():
        if value is not None and hasattr(cfg, key):
            setattr(cfg, key, value)
    return cfg


def config_from_checkpoint(raw_cfg):
    """从 checkpoint 的原始 cfg 字典恢复配置，统一处理旧字段迁移。

    训练 resume、推理和诊断工具必须共用此入口：已删除字段直接忽略；历史
    ``align_var_weight`` 在 escape 未显式设置时迁移到 ``escape_loss_weight``。
    只做与权重结构无关的损失字段迁移，不根据当前 CLI 覆盖 checkpoint。
    """
    known = set(MJEPAConfig.__dataclass_fields__)
    values = dict(raw_cfg or {})
    if values.get("escape_loss_weight") in (None, 0.0, 0):
        old_var = values.get("align_var_weight")
        if old_var not in (None, 0.0, 0):
            values["escape_loss_weight"] = old_var
    return MJEPAConfig(**{k: v for k, v in values.items() if k in known})


@dataclass(frozen=True)
class TrainDefaults:
    """训练编排默认值（单一事实源，与模型超参同驻本文件）。

    模型结构 / 损失权重的默认值在上方 `MJEPAConfig`；本类只承载「训练编排」默认值
    （步数 / batch / lr / 优化器 / 数据源 / 落盘等）。`training.train` 的 argparse 对
    这些项一律 `default=None`，parse 后由本类回填，保证只有一个权威来源，避免「改了默认却没生效」的漂移。

    数值依据：
    * `preset`/`grad_accum`/`save_dtype`/`readout_pool`/`align_normalize` 等沿用 math.md 与
      `MJEPAConfig` 已标定的默认（readout=attn 见 §2.2.14.16.4；align_normalize=True 见 §2.2.8.2
      落地状态，1b 对照证明有益）；`preset` 默认 1b（18 attn + 6 ssm，CUDA 生产默认）。
    * `lr` 从旧的 2e-3 修正为 2e-4：2e-3 对 0.3b+ 预训偏高（典型 1e-4~3e-4），与 AutoDL 实测生产值一致；
      tiny/CPU 冒烟也安全（loss 正常下降）。CPU 上 `optim=adamw8bit` 会被 `build_optimizer` 自动回退 AdamW。
    * 入口默认都「不传这些项」→ 自动取本文件默认；只有环境 / 规模特异的项才显式覆盖（AutoDL / dev 冒烟）。
    """

    # —— 规模 / 优化（机器人默认 B=1；满足资源、延迟与样本独立性时可放宽，云端冷启动显式放大）——
    preset: str = "1b"  # 默认训练 1B（18 attn + 6 ssm，CUDA 生产默认）；0.3b 仍可显式指定（N>d 从 0.3b 起）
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
