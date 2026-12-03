"""模型超参：规模可调控、可扩展。

修改任意字段即可在「冒烟验证」与「大规模训练」间伸缩；PRESETS 只是常用起点。
"""

from dataclasses import dataclass


@dataclass
class MJEPAConfig:
    """多模态 JEPA 的超参。"""

    image_size: int = 32       # 输入图像边长（H == W）。
    patch_size: int = 8        # 每个 patch 的边长。
    image_channels: int = 3    # RGB。
    dim: int = 128             # 潜空间维度 d（§2.2.7 的语义瓶颈，编码器输出 Z∈R^{L×d}）。
    depth: int = 4             # 编码器 & 解码器的层数。
    heads: int = 8             # 注意力头数（需整除主干宽度 hidden_dim）。
    mlp_ratio: float = 4.0     # 前馈隐层宽度 = 主干宽度 * mlp_ratio。
    hidden_dim: int = 0        # 主干宽度 d_hidden；0 表示与 d 绑定（冒烟档，§2.2.7）。
    backbone: str = "hybrid"   # 主干选型：transformer / mamba / hybrid（§2.2.5）。
    attn_layers: int = 2       # hybrid 下前 attn_layers 层为注意力，其余为 SSM。
    share_trunk: bool = False   # 图文编码器共享同一条主干（§2.8 共享 E；省 ~44% 静态显存）
    embed_factor: int = 0       # 文本词嵌入低秩分解维 F（ALBERT 式 V×H → V×F + F×H；0=关闭，§2.2.7）
    readout_pool: str = "attn"  # 全局读出池化：attn（默认，§2.2.14.16.4：可学习 query + SDPA 恢复读出方差，破均值池化结构性塌缩；保 Z 连续 §2.6、[B,d] 契约不变）/ mean（attn 均匀权重特例，向后兼容）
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
    var_weight: float = 0.1     # VICReg 方差正则（防塌缩，作用在 token 序列上）。
    cov_weight: float = 0.1     # VICReg 协方差正则（作用在 token 序列 Z 上，防维度冗余/低秩塌缩；§2.2.4(c) 补足：原协方差只作用在对齐投影空间）。
    align_var_weight: float = 0.5  # 对齐投影空间方差正则（§2.2.4(b)），逃逸项：gauss (σ²-1)² 在 σ≈0 处逃逸梯度 ∝4σ(σ²-1)→0 拉不回塌缩投影，而 var=relu(1-σ) 在 σ<1 处梯度恒为 -1（强逃逸）。Lean 已证 gauss=0 ⟹ var=0，故最优处冗余、但逃逸动力学互补——默认并用。fix6 取 0.2 时 3B 真机仍塌缩（align_std 卡 ~0.02 不动），fix7 提至 0.5 验证是否纯逃逸强度不足（见 math.md §2.2.8 梯度动力学 caveat）。
    align_cov_weight: float = 0.3  # VICReg 协方差正则（惩罚对齐投影维度间协方差，防维度冗余塌缩）。
    cls_readout_weight: float = 0.3  # CLS 读出头锚定（§3.7.3 防线 2）：CLS 预测池化目标 token，给 CLS 非退化锚点。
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
    align_gauss_weight: float = 0.3  # (σ²-1)² 双端正则，严格强于 relu(1-σ)（Lean: DistributionReg.gauss_strictly_stronger）
    # —— 谱势反塌缩（math.md §2.2.10/§2.2.11，Lean: SpectralAntiCollapse.* 无 sorry/axiom）——
    # L_ρ = (1/d) Σ_i ρ(λ_i)，λ_i 为 M̄ 提供的 align 空间经验协方差 C/(n−1) 的特征值。
    # 单一损失统一「对角 gauss + 非对角 cov」分工：零集 = gauss∧cov 联合零集（严格加强）；
    # 谱高斯 (λ−1)² 在 λ→0 处梯度 −2≠0（非消失逃逸），绕开 gauss_penalty 在 σ→0 的梯度消失。
    # 经 M̄ observe 复用 C_i/C_t（M2：梯度只回传当前 microbatch），与 align_var/gauss 同口径。
    # 默认 none/0 = 关闭，向后兼容；开启时与 align_var/align_gauss/align_cov 并用（单因子 A/B 对照），
    # 验证逃逸非零与收敛正常后再讨论精简重复项。
    spectral_reg: str = "none"       # none | gauss | bures | logdet
    spectral_weight: float = 0.0     # 谱势损失权重（作用于 align 空间，经 adapt_avg 跨模态组合）
    # —— EMA 方差估计量反塌缩（math.md §2.2.8 命题 9 / P3，Lean: EmaVarianceEstimator.*）——
    # 小 batch(B=2)时逐维二阶统计量秩亏(经验协方差秩≤2≪d)+ gauss 在 σ→0 逃逸梯度消失,
    # 双重锁死 align_std~0.10(3B 实测)。本项把 σ² 的估计量用 EMA 跨 step 平滑(目标仍固定=1,
    # 与 gauss 一致),把瞬时估计方差降到 α/(2−α) 倍,给逃逸梯度一个低噪声的「σ 是否真塌缩」判据。
    # 与 P2(被否定)的本质区别:目标固定=1 而非「目标=当前 σ 的 EMA」(后者恒为 0,Lean 已证
    # adaptive_target_vanishes)。α=1 退化为瞬时估计(等价再加一份 gauss),w=0 关闭——
    # 默认 w=0 即旧行为,向后兼容。GPU 友善(逐维 var + 向量 EMA,O(d)),三档同构。
    align_ema_alpha: float = 1.0   # EMA 平滑系数 α∈(0,1];1=瞬时(现状),越小越平滑(稳态噪声 ∝α/(2−α))
    align_ema_weight: float = 0.0  # L_ema_var = w·0.5·[mean_j(v_ema_i,j−1)² + mean_j(v_ema_t,j−1)²];0=关闭
    # —— 反塌缩逃逸损失 L_esc（math.md §2.2.8.3，Lean: AntiCollapse/SecondOrder/EscapeLoss.*）——
    # onset-gated hinge：L_esc = w·λ·mean_j relu(τ−σ_j)，σ_j 取自 align 空间 M̄ B_eff 矩（与 align_var/gauss 同口径）。
    # G'(0)=−1≠0 绕开 gauss 在塌缩点导数为 0 的 1560× 陷阱；健康点 σ≥τ ⇒ 恒 0 不扰动对齐（P_esc.2）；
    # 放进 adapt_avg 集合复用 Adapt-M5 λ_m onset 门控（adapt 关 ⇒ λ≡1）。w=0 关闭 = 旧行为（TR-7.1）。
    escape_loss_weight: float = 0.0  # w_esc；0=关闭（默认，逐字等价旧行为）
    escape_loss_tau: float = 1.0     # τ 阈值（设计断言）：σ_j≥τ 判健康，与 gauss/var 目标 σ=1 一致
    # —— 方向 A：边际高阶矩（峰度）反塌缩（math.md §2.2.14.8，Lean a1–a4 已证无 sorry）——
    # M̄ 扩展存边际 M3/M4（未缩放求和 [D]），Pébay 在线递推 / Chan 合并与二阶同架构，小 batch 友好。
    # L_higher = w·mean_j (M4_j/n − 3)²：目标 m4=3（标准正态 E[z⁴]，与 gauss/cov 的 σ²→1 同目标族），
    # 闭合 M6 缺口——二阶损失=0 但边际四阶残差>0 的退化（witness (±√2,0),(0,±√2)）。作用于 align 空间，
    # 经 adapt_avg 跨模态组合，与 spectral 同口径。w=0 关闭 = 旧行为（矩仍累积但不计损失，开销可忽略）。
    # 诚实边界：A 只补**边际**高阶，不替代 score_anchor / 核（跨维联合），二者须叠加（math.md §2.2.14.8）。
    higher_order_weight: float = 0.0   # w_higher；0=关闭（默认，逐字等价旧行为）
    # —— 增量记忆 M̄（math.md §2.2.14）：跨 microbatch/step 的矩 (n,μ,C) 累积，提供 B_eff 反塌缩估计 ——
    # window 尺度每 step 由 _reset_ac_buffer 重置（替代旧 _ac_buf_* 拼接对矩的估计）；
    # ema 尺度跨 step 持久（替代旧 _ema_var_buf_*）。mbar_enabled=False 退回 per-microbatch 矩（单因子对照）。
    # 三档同构、纯配置切换；矩以 fp32 存储、与权重精度解耦，由 train.py 单独落盘/恢复。
    mbar_enabled: bool = True
    mbar_ema_alpha: float = 1.0   # ema 尺度指数遗忘系数 α∈(0,1]；缺省回退 align_ema_alpha（=1 瞬时）
    # —— 双时间常数（math.md §2.2.14.3 / DS 命题：单一 α 不可能同时最优检测速度与平滑性）——
    # fast（α_f 大）跟当前分布、及时触发逃逸；slow（α_s 小）锚长期、抗单 batch 噪声；
    # Δ = σ_fast − σ_slow 是分布漂移的自参照信号（DS-1），无漂移时趋零（DS-2）。
    # 两者都 =0 → 回退 mbar_ema_alpha（=1 瞬时），fast==slow，Δ≡0，等价旧单一 ema。
    # 默认非零（§2.2.14.16.4）：激活 DS 双时间常数诊断（Δ=σ_fast−σ_slow），α_f=0.1 跟当前、α_s=0.01 锚长期。
    mbar_ema_fast_alpha: float = 0.1   # α_f∈(0,1]；0=回退 mbar_ema_alpha
    mbar_ema_slow_alpha: float = 0.01  # α_s∈(0,1]；0=回退 mbar_ema_alpha
    # —— Adapt-M5 自适应模态门控（math.md §2.2.14.11，Lean adaptM5_* 已证）——
    # λ_m(t)=λ_min+(λ_max−λ_min)·sigmoid(β·def_m − γ·Δ_m)，调制该模态反塌缩逃逸项强度：
    # 塌缩模态（def 高 / Δ<0）→λ↑→逃逸力倾斜；健康模态→λ≈λ_min 保持基线。λ_min>0 保 M5 逐点成立。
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
    # 默认 False = 旧行为，向后兼容；开启不破坏 Z 连续（L2 归一化连续，eps 兜底）。
    align_normalize: bool = False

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
    # —— §2.2.8.1.4 命题 D：打破共模读出塌缩的两个修复（默认 0=关闭，向后兼容）——
    psi_pooled_var_weight: float = 0.0   # 修复 1：逃逸方差损失从归一化后 readout 前移到归一化前 pooled（readout 上 Var=0 逃逸已死，pooled 上方差>0 复活）
    psi_pooled_cov_weight: float = 0.0   # 修复 1：归一化前 pooled 的协方差去相关权重
    token_rank_weight: float = 0.0       # 修复 2：居中 token 样本 Gram 的 IPR（有效秩倒数）正则——共模下 IPR=1（吸引子=全局最大），最小化即推离共模秩-1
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
    curriculum_eps: float = 0.02           # 动态门控 drift_t 平稳阈值 ε（设计断言，见 README 问题 14）：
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
        """主干宽度 d_hidden；冒烟档（hidden_dim=0）与潜空间 d 绑定。"""
        return self.hidden_dim or self.dim

    @property
    def text_len(self) -> int:
        # 硬对齐要求两个模态共享同一个 Z 形状 [B, L, d]，故文本长度 == patch 数。
        return self.n_patches


PRESETS = {
    # 冒烟三档：d 与主干宽度绑定（hidden_dim=0），CPU 可跑（§2.2.7）。
    "tiny": dict(image_size=32, patch_size=8, dim=64, depth=2, heads=4),
    "small": dict(image_size=32, patch_size=8, dim=128, depth=4, heads=8),
    "base": dict(image_size=64, patch_size=8, dim=256, depth=6, heads=8),
    # 中型：主干宽、潜空间窄，d = d_hidden / 4（冲生成，§2.2.7 允许 r∈[4,16]，d 翻倍给生成中间表示更多容量）。
    # Flow 速度场加深 + DiT AdaLN-Zero 冲生成质量（§4.1：flow_depth=12、flow_adaln=True、flow_steps=20）。
    "0.3b": dict(image_size=256, patch_size=8, hidden_dim=1024, dim=256, depth=24, heads=16, share_trunk=True,
                flow_depth=12, flow_adaln=True, flow_steps=20, grad_checkpoint=True),
    "1b": dict(image_size=256, patch_size=8, hidden_dim=2048, dim=512, depth=24, heads=16, share_trunk=True,
               flow_depth=12, flow_adaln=True, flow_steps=20, grad_checkpoint=True),
    "3b": dict(image_size=512, patch_size=8, hidden_dim=3072, dim=768, depth=32, heads=32, share_trunk=True,
               flow_depth=12, flow_adaln=True, flow_steps=20, grad_checkpoint=True),
    "7b": dict(image_size=512, patch_size=8, hidden_dim=4096, dim=1024, depth=32, heads=32, share_trunk=True,
               flow_depth=12, flow_adaln=True, flow_steps=20, grad_checkpoint=True),
}


def build_config(preset="0.3b", **overrides):
    cfg = MJEPAConfig(**PRESETS.get(preset, {}))
    for key, value in overrides.items():
        if value is not None and hasattr(cfg, key):
            setattr(cfg, key, value)
    return cfg
