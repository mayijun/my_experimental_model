# Lean 形式化：math.md 信息论论证的推导与检查

本目录用 Lean 4 + mathlib 形式化了 [数学文档](../math.md) 中 §2.2.1（块掩码）、§2.2.4–§2.2.9（防塌缩，含冗余性分析、EBReg / IConE / 全协方差 / 均匀性）、§2.6、§2.9–§2.10、§3.2–§3.4、
§3.7、§3.9–§3.15、§4.1.7 的核心命题（信息论、率失真、算子不动点、时间分层与隐式时间轴、离散算子与替代结构），
并据此检查文档中的数值与表述。所有定理均通过 `lake build` 编译验证（无 `sorry`/`axiom`）。

§ 编号是跨分册稳定定位符：当前机制从 [现行契约](../math/current-contract.md) 和 [现行 §1.0 对照表](../math/active.md#sec-1.0) 查起；§2.6、§2.9–§2.10、§3.10–§3.15 等未启用但仍有候选价值的完整推导主要在 [DEV 数学分支](../math/dev.md)，其证明不能直接当作当前默认架构的收敛保证；共享 M̄ 否定结论、硬量化禁止和明确排除方向在 [archive](../math/archive.md)。

## 文件结构

证明按**功能 / 组件**分文件夹组织（与 math.md 的阶段结构对齐）；命名空间与定理名保持不变，仅移动文件位置。根模块 [`LeanMath.lean`](./LeanMath.lean) 分组导入全部证明，`lake build` 一键编译。

- [`LeanMath/InfoTheory/`](./LeanMath/InfoTheory) · 信息论与率失真根基
- [`LeanMath/AntiCollapse/`](./LeanMath/AntiCollapse) · 反塌缩机制全集，下分 `SecondOrder/`、`Spectral/`、`Kernel/`、`ReadoutCollapse/`、`Temporal/`
- [`LeanMath/Encoder/`](./LeanMath/Encoder) · 阶段一·编码结构
- [`LeanMath/Reasoning/`](./LeanMath/Reasoning) · 阶段二·对齐与推理 / 算子谱系
- [`LeanMath/Decoder/`](./LeanMath/Decoder) · 阶段三·解码 / 生成
- [`LeanMath/scratch/`](./LeanMath/scratch) · 临时实验（`Basic.lean` 冒烟、`_exp_test.lean` Bernoulli 界实验），不导入、不进对照表

### `LeanMath/InfoTheory/` — 信息论与率失真根基

| 文件 | 内容 |
|------|------|
| `LeanMath/InfoTheory/Entropy.lean` | Shannon 熵定义、非负性、**最大熵定理**（式 (1)） |
| `LeanMath/InfoTheory/InfoTheory.lean` | 互信息/条件熵定义、链式法则（式 (15)）、确定性信道 **I(Z;T)=H(T)**（式 (3)） |
| `LeanMath/InfoTheory/Numeric.lean` | 位计数常量的 `norm_num` 精确校验与 `Float` 近似 |
| `LeanMath/InfoTheory/Lossy.lean` | 命题 1/2/10 的**离散核心**：鸽笼原理下的有损性（`card β < card α ⟹ 非单射`）、碰撞 ⟹ 解码器不可逆、非单射 ⟹ 反馈创新非零 |
| `LeanMath/InfoTheory/DataProcessing.lean` | 式 (5) / 命题 12 边际版：**数据处理不等式** `I(X;f(Y))\le I(X;Y)$（有限确定信道，`data_processing_inequality`）；互信息非负 `I(X;Y)\ge0`、`I(X;Y)\le H(X)/H(Y)`、条件熵粗化 `H(X|Y)\le H(X|f(Y))`（$-x\log x$ 凹性 + Jensen）；纯代数，无测度论 |
| `LeanMath/InfoTheory/ConditionalDPI.lean` | 命题 12 的有限字母表条件 DPI：直接假设 $I(X;C\mid Y,Z)=0$，即 $X\!\perp\!\!\!\perp C\mid(Y,Z)$，才得 $I(X;Y\mid Z,C)\le I(X;Y\mid Z)$（`conditional_data_processing_with_context` / `conditional_data_processing`）。**式 (51) 的 $X_m\perp X_{m'}\mid W$ 不自动桥接到这个前提**；XOR 仅为文件/README 注释中的反例，未形式化。严格收益、$L_{\mathrm{kept}}$ 缩短和连续 MI 均未证 |

### `LeanMath/AntiCollapse/SecondOrder/` — 二阶反塌缩族（§2.2.4 / §2.2.8 / §2.2.9）

| 文件 | 内容 |
|------|------|
| `LeanMath/AntiCollapse/SecondOrder/AntiCollapse.lean` | 防塌缩基础：`varPenalty`（VICReg hinge）非负 / 零集 $\{\sigma\ge 1\}$ / 塌缩 $\sigma=0$ 惩罚 $=1$；常数样本标准差为 $0$、塌缩损失非零 |
| `LeanMath/AntiCollapse/SecondOrder/JEPAAntiCollapse.lean` | §2.2.4 / §3.4 防塌缩实装：EMA 唯一不动点 + 冻结锚点静止（切断「在线塌缩→目标跟塌缩」）、`gaussPenalty` 零集 $\{\sigma^2=1\}$ 严格强于 var 且连续、块掩码内部无抄捷径 / 孤立掩码有抄捷径、DINO centering 保差异且映常数为 $0$、DINOv3 Gram-anchoring 塌缩 Gram $=$ 全 $1$ $\Rightarrow$ 损失 $>0$ 推开塌缩 |
| `LeanMath/AntiCollapse/SecondOrder/AntiCollapseRedundancy.lean` | §2.2.4/§2.2.8 防塌缩机制**冗余性分析**：gauss=0 ⟹ var=0（严格，witness 证伪反向）、gauss=0 ∧ cov=0 ⟺ C=I、score_anchor 收敛 ⟹ 同空间 var/gauss/cov 全归零；给出唯一安全删减（`align_var` 默认置零） |
| `LeanMath/AntiCollapse/SecondOrder/InitCollapse.lean` | §2.2.8.1 编码器初始化退化（B″）诊断：余弦主引理 统一三条根因——patch_embed 非零 bias 给所有 patch 加输入无关常数 ⇒ 余弦→1、深层残差激活范数爆炸 ⇒ 余弦→1、CLS 结构饥饿；证伪 warmup 假说，评估去 CLS + token 池化读出方向 |
| `LeanMath/AntiCollapse/SecondOrder/LowVarianceEquilibrium.lean` | §2.2.8.2 `align_gauss` 钉死 0.9x 的代数根因：gauss 反塌缩在塌缩点 $\sigma=0$ 导数为 $0$ ⇒ 总损失 $L=\alpha A+\beta G$ 在 $0$ 处导数 $=\alpha A'(0)$，与反塌缩权重 $\beta$ 无关（解释 fix7 权重 $\times2.5$ 无效）；$A'(0)<0$ ⇒ $\sigma=0$ 是右侧严格局部极小（低位锁死）；var 在 $0$ 处导数 $=-1\neq0$ 但需 $\beta\approx1560\alpha$ 追平不现实；余弦对齐对正缩放不变（归一化解耦使 $A$ 对幅度分量不敏感，为更根本修复路径） |
| `LeanMath/AntiCollapse/SecondOrder/EscapeLoss.lean` | §2.2.8.3 反塌缩逃逸损失（onset-gated hinge）：绕开 `LowVarianceEquilibrium` 的 1560× 陷阱——$\sigma=0$ 处导数 $=-w\lambda\neq0$（P_esc.1，gauss 在此导数为 0）、健康点 $\sigma\ge\tau$ 损失与导数恒 0（P_esc.2，不干扰已收敛流形）、$\lambda=0$ 或 $w=0$ 旁路（P_esc.3）；聚合零集 $\Leftrightarrow$ 所有维度 $\sigma_j\ge\tau$，全塌缩严格为正 |
| `LeanMath/AntiCollapse/SecondOrder/EBReg.lean` | §2.2.9 EBReg：OT 直线路径速度–分数对偶 $(1-t)\,s=t\,u-z_t$（同一 OT 插值分布的 Flow 速度/score 仿射等价）、C1 OT-t 与高斯平滑 DSM-σ 的有限反例、高斯 score 锚、均匀性两两距离。**对偶不推出 t/σ 共用条件嵌入；最小解耦见 §2.2.14.23** |
| `LeanMath/AntiCollapse/SecondOrder/IConE.lean` | §2.2.9 IConE：instance anchor 表塌缩 $\Rightarrow$ 多样性距离 $=0$、存在不同实例 $\Rightarrow >0$、anchor 表参数 $n\cdot d$ 严格大于无参数均匀性 |
| `LeanMath/AntiCollapse/SecondOrder/CovarianceReg.lean` | §2.2.9 全协方差升级：理想 Bures 非负 / 零 $\Leftrightarrow\Sigma=I$ / 塌缩值 $\ge1$；理想 log-det 全 $1$ 为 0、零集不唯一且正谱下界 $d-\mathrm{tr}(\lambda)$。C149 另证生产 clamp-logdet 零集为 $\prod\max(\lambda_i,\epsilon)=1$（含原 det=0 的二维反例），以及 $0<\epsilon<1$ 时 clamp-bures 零集仍为全 1；不覆盖 eigh 反向、编码器梯度或训练稳定性 |
| `LeanMath/AntiCollapse/SecondOrder/Uniformity.lean` | §2.2.9 Wang–Isola 均匀性：均匀性损失塌缩时 $=0$（最大值）、非塌缩时 $<0$；对齐损失塌缩时 $=0$（对齐单独无法检测塌缩，均匀性不可省） |
| `AllOrdersMoment.lean` / `CumulativeMemory.lean` | §2.2.14 M1–M6、方向 A/C：Welford/Chan 均值、二阶 Gram、三阶/四阶及任意 $k$ 阶中心矩的在线等价、对当前聚合量的梯度局部性、**标量** EMA 包络与收敛、训练–推理解耦、模态正门控、高阶职责分离和多尺度记忆；均为有限批代数，不是随机梯度收敛证明。M3/C1 不覆盖矩阵 Chan-EMA 总协方差或平均标准差 |
| `PeiraRidgeSnr.lean` | §2.2.14.29 / C194：未中心化配对交叉矩的窗口有限和可加性、\(0<\lambda<1\) 时一维对角方向目标低于零点的显式 witness、标准 SUM all-reduce 反向 \(W G\) 与 DDP \(1/W\) 平均的标量尺度恒等式。只覆盖有限实数代数；不证明一般矩阵严格鞍点/全局最小、非线性 CCA 收敛、ridge 无偏性、编码器参数梯度、真实 NCCL、语义或训练收益 |
| `JointCrossMoments.lean` | §2.2.14.27 / C93：非对称 \(d_I\times d_T\) 配对交叉中心矩的 Chan 均值漂移恒等式 `cross_chan_merge`（复用 `m1_bilinear_law_total`，不要求两模态同维或 \(u=v\)）与单配对行零块内矩 `crossOn_singleton`。只覆盖有限实数代数；不证明 EMA 全集等价、PSD/SVD、真实配对/mask、autograd、DDP、checkpoint、语义对齐或训练收益 |
| `PooledSequenceSpectral.lean` | §2.2.16 C103：把每条有效序列的 masked mean 视为等权观测，复用 `positionGram_rank_le_min` 得 `rank C_P≤min d(G−1)`，并实例化 \(G=4\Rightarrow rank≤3\)、g=1 时 \(r=0\)；PR 零集/尺度不变直接复用 `MinimumParticipationRatio`。不覆盖按 token 数加权的 \(C_B\)、真实 mask、前缀 autograd、零迹浮点旁路、DDP、优化、语义或收益 |
| `DirectionGuidance.lean` / `DualTimeScale.lean` | §2.2.14.9–.11、DS-1–DS-3：当前 Gram 的作用向量落样本张成子空间与小 batch 正交补、矩阵 $(C-I)u$ 非零、EMA 容量/塑性、sigmoid 正门控；**同一标量序列**的快慢 EMA 阶跃差、最终常值趋同、检测/噪声权衡及可分离 α。D7 不等于当前 $X$/θ 梯度非零；C153 D8 补无历史仿射 Gram 行归属，D9 证明历史合并可让 $Ar_i$ 离开当前合并均值残差空间，故 D4 不得外推到任意历史/逐维谱权重或参数梯度；DS 不直接覆盖矩阵矩 EMA 后的 $\Delta_m$ |
| `EmaVarianceEstimator.lean` / `AsymmetricEscapeWeighting.lean` | §2.2.8 项目 9/11：EMA 方差估计的代数性质与真机死路边界；正标量非对称 escape 不改变零集、不反转方向。原 `..._safe_remark : True` 占位已删除，不作为组合定理 |
| `BatchRobustRefactor.lean` / `SharedMemoryMasking.lean` | §2.2.14.15–.16：小 batch 重构的实例化；共享私有+跨模态矩的 S1/S2，其中 S2 给出“合并矩掩盖单侧塌缩”的否定反例 |
| `FiniteSampleGeometry.lean` | §2.2.14.21 与 §2.2.14.26：中心化秩 ≤n−1 与 `C=I_d` 的必要条件；n=2 时 `m4=m2²`、`m2=1⇒m4=1`；score 噪声尺度代数；变长 token 离差分解；显式特征值支撑上的秩自适应下界/零集必要条件；**任意谱上 \(L_r=(d/r)L_{\rm full}+1-d/r\) 的重标定恒等式**。**未覆盖** n=3,4 一般峰度上界、高斯期望、PSD 矩阵到特征值支撑的完整转换、自动微分或训练收益 |
| `CalibrationRefresh.lean` | §2.2.14 Calib-R：**同一表示映射下** Chan 合并等于全量直接 Gram；旧样本仅经聚合量中介；“当前常数块降低合并方差、健康缓存块掩盖”的限定标量 witness。跨编码器历史不满足同映射前提，部分刷新不等于当前全集精确重编码 |
| `MbarSpaceUnification.lean` | §2.2.14.17–.18（DEV 候选）：gauss 谱 = 对角 gauss + 总体口径非对角 cov 的逐点恒等式；var/escape 不可与 gauss 逐项等价替代；M̄ 历史均值组间项的聚合路径反例；全局 token Gram = 位置内 Gram + 位置均值项；`B=1` 位置内 Gram 恒零；变 `n_l`/空块的逐位置 Chan、token 加权与位置等权合并；总 `W` 不足以恢复位置等权的反例；DDP 多 rank 组间项；`q` 与保序枚举、左右 pad canonical 收集及 packing 身份边界。不证明训练动力学、编码器 pad 不变性、真实 pad/DDP 代码或层级收益 |
| `SingleSampleAnchors.lean` | §2.2.14.24（DEV / 否定边界）：singleton 居中向量与协方差恒零；输入目标平方误差的一维导数、有限维朝目标路径的严格下降方向；编码器链式法则非零条件与常数编码器零参数梯度反例；纯距离/时间 hinge 在重合点零导数；时间差分目标在 Δ=0、外部目标差分非零时的偏导，以及相同输入/相同参数导数下共享编码器总梯度抵消；理想 delta score 的 stop-gradient 干净锚/加噪锚公式、非零共同均值下的缩放零点，以及 \(e=\pm1\) 有限对称噪声“单次非零、平均抵消”反例。**不证明**真实读出/编码器 Jacobian 非零、学习式 score 收敛、高斯测度期望、PyTorch 梯度、训练稳定性或语义收益；noisy score 不作为原点确定逃逸主通道 |
| `GroupedDispersion.lean` | §2.2.14.25（DEV / 部分已证）：变长序列的 `C=W+B` 双线性分解；不相交完整序列的 `W/B/C` Chan 合并；自由度求和与无偏口径加权恒等式；`W/B` 对线性 token 路径的一阶方向导数、固定矩阵组合损失链式法则、组内—组均值方向交叉和为零及常数点零导数；单序列 Gram 秩 ≤n−1 与非零 `qI` 的 `d≤n−1` 必要条件；两个 `C/N=1` 而 `W=0` / `B=0` 的有限 witness。跨序列总矩阵秩求和与 between 的 `G−1` 秩界已由下一行 `RankDeficiencyMemory.lean` 补证；仍未覆盖概率期望与相关 token 公式、完整参数梯度、更新响应控制器、训练收敛或收益 |
| `UncenteredSpectral.lean` | C152 非中心化 \(Q=C/n+\mu\mu^\top\)：二维 raw \(Q=I\) 但均值非零/centered 秩1；单位秩1常数点损失 \(1/2\) 却对任意扰动一阶导数为 0。**一般 \(n,d\) 公式未形式化**；不覆盖历史/EMA/编码器 Jacobian/训练收益，未实现生产损失 |
| `SampleQueueReg.lean` | [ACTIVE §2.2.18](../math/active.md#sec-2.2.18)：样本级队列反塌缩的无偏方差/相关核心——非负、`var=0 ↔ 居中样本全零`、方差 hinge 零集 `γ≤sqrt(v)`、非对角协方差/尺度归一相关惩罚零集（`corr_eq_zero_iff`、`corrPenalty_eq_zero_iff`）、组合零集、`covWeight=0` 的纯方差零集、常数 collapse 正值、`N=2`（B=1 加一行历史）闭式、正缩放不改变零集。不证明 `N<d+1` 秩可达、相关项上界、队列漂移、DDP autograd、优化器更新或训练收益 |
| `JepaTarget.lean` | [ACTIVE §2.2.24](../math/active.md#sec-2.2.24)：有限维逐 token L1/L2 非负、零集（逐坐标相等）。只证代数；LayerNorm 实现、cosine 对比、参数梯度、训练收益和跨模态对齐不在覆盖内 |
| `IsometricProjection.lean` | [ACTIVE §2.2.23](../math/active.md#sec-2.2.23) 线性等距前端：`LinearIsometry` 保持实内积与范数，因此同一等距作用于 image/text 教师特征时，跨模态 Gram 在前端输出处逐条目不变。只证等距代数；不证 QR 构造、bf16 数值正交、core/reader 非等距扭曲、训练收益或语义泛化 |
| `TeacherMemoryDistill.lean` | [ACTIVE §2.2.21](../math/active.md#sec-2.2.21) TMRD1：有限 profile 平方误差非负、零集（逐条目相等）、常数学生 profile 在教师 profile 有非零条目时严格正、教师 profile margin `δ>2ε` ⇒ 学生 top-1 与教师一致。实现中的 `1/K` 与教师能量分母是正缩放/旁路，不改变零集；不证明记忆漂移、教师语义、优化收敛、DDP 或 held-out 泛化 |
| `CrossPoolDistill.lean` | [ACTIVE §2.2.20](../math/active.md#sec-2.2.20) CPD1：标量余弦损失 `cosLoss=1-c` 在 `c≤1` 时非负、为零 iff `c=1`；单位向量 `1-⟪x,y⟫=‖x-y‖²/2`；`|⟪x,z⟫-⟪y,z⟫|≤‖x-y‖`（`‖z‖=1`）；逐样本 L2 误差 `ε` 与教师 margin `δ>2ε` ⇒ 学生 top-1 与教师一致（复用 `TeacherGramAlign.top1_of_margin`）。不证明适配器可达零损失、教师语义、优化收敛、适配器吸收或 held-out 泛化 |
| `TeacherGramAlign.lean` | [ACTIVE §2.2.19](../math/active.md#sec-2.2.19) TGA1：跨模态 Gram 逐条目平方误差和非负、零集（`gramLoss=0 ↔ 全条目相等`）、`G=1` 退化为单个条目、学生 Gram 全 1 时常数塌缩零集等价于教师 Gram 全 1、教师 Gram 非全 1 时塌缩严格正损失，以及教师逐行 margin `δ` + 学生逐条目误差 `ε<δ/2` ⇒ 学生 top-1 与教师一致。实现中的 `1/G²` 是正缩放，不改变零集；不证明向量 L2 归一化实现、编码器 Jacobian/参数梯度非零、教师语义正确、假负例、DDP、优化器更新或 held-out 检索泛化 |
| `RankDeficiencyMemory.lean` | [DEV §2.2.14.26 R26.0–R26.5](../math/dev.md#sec-2.2.14.26)：显式特征值支撑上的秩自适应完整零集；跨序列 \(W\) 的 \(\sum_g\min(d,n_g-1)\) 与 \(N-G\) 秩界；变长加权 \(B\) 的 \(G-1\) 秩界；\(V=V_2\) 与完整序列块可加；分数 EMA 计数不能套用有限并集秩界的抽象反例。未连接 PSD 矩阵谱支撑、概率期望、当前参数梯度、实际 EMA Chan 递推或训练收益 |
| `RFFMeanMemory.lean` | [DEV §2.2.14.26 R26.6–R26.10](../math/dev.md#sec-2.2.14.26)：固定特征映射下不相交子集的非中心均值合并；给定特征导数的单特征平方损失方向导数；具体余弦投影路径导数；余弦特征对不同常数点的碰撞 witness。未形式化高斯相位期望、RFF 近似误差、完整 \(m\) 维梯度、参数 Jacobian、完整分布零集或训练收益 |
| `DirectionPrototypeMemory.lean` | [DEV §2.2.14.26 R26.11–R26.14](../math/dev.md#sec-2.2.14.26)：固定历史键的相似度路径、单键/多键平方损失方向导数、零残差/零键的零导数，以及 \(x=0,n=1\) 的非零导数 witness。未证明参数梯度非零、满秩更新、历史版本安全、路由学习或语义收益 |
| `PositionPooledSpectral.lean` | [DEV §2.2.14.18 P8–P11](../math/dev.md#sec-2.2.14.18)：\(N=Q+\nu\)、\(\nu=0\iff n_q\le1\)、逐位置及聚合 Gram 的 \(\operatorname{rank}W\le\sum_q\min(d,n_q-1)\le\min(d,\nu)\)、单观测/空位置 Gram 为零；P10 仅是 V1/V2 的待连接实例。未证明 pooled 期望无偏、逐位置各向同性、矩阵秩到特征值支撑的完整转换、P10 新接口连接、P11 全部导数、参数梯度非零或训练收益 |
| `ChanCurrentGradient.lean` | [DEV §2.2.11.9 G12–G13](../math/dev.md#sec-2.2.11.9)：任意 `nA nB d`、`nB>0`、固定历史 `WA/μA` 与对称矩阵 `D`，当前块沿任意表示方向的 Chan 合并损失导数为 \(2\sum_{ijk}(X_{ik}-\mu_{q,k})D_{kj}V_{ij}\)，其中 \(\mu_q\) 随当前块变化。未覆盖历史块联合导数、非对称 D、autograd、DDP、真实 q 状态、参数梯度或训练收益 |
| `JointWindowSurrogate.lean` | [DEV §2.2.14.28 C192](../math/dev.md#sec-2.2.14.28)：固定系数 \(G\) 的线性行 surrogate 沿 \(X+tV\) 的方向导数为 \(\sum_{ij}V_{ij}G_{ij}\)，并把合并 Gram 行方向系数 \(2\sum_k(X_{ik}-\mu_k)D_{kj}\) 整理为同一 \(G_{ij}\)。复用 `ChanCurrentGradient` 的真实路径导数；不证明校正损失值相等、二阶/Hessian/Adam/裁剪等价、随机重编码一致、DDP、收敛或训练收益 |

### `LeanMath/AntiCollapse/Spectral/` — 谱势族推广（§2.2.10 / §2.2.11）

| 文件 | 内容 |
|------|------|
| `LeanMath/AntiCollapse/Spectral/SpectralAntiCollapse.lean` | §2.2.10 **一般反塌缩机制（谱势族）**：把现行全部二阶 / 谱反塌缩正则统一为特例——谱势 $\rho$（非负 / 唯一零点在 $1$ / $\rho(0)>0$ / 连续）⇒ 一般损失 $L_\rho=\sum_i\rho(\lambda_i)$ 非负、$L_\rho=0\Leftrightarrow$ 谱全 $1$（各向同性满秩）、塌缩 $\Rightarrow L_\rho\ge\rho(0)>0$；Bures $(\sqrt s-1)^2$ 与谱高斯 $(s-1)^2$ 是实例还原；主桥接：可对角化协方差 $\Rightarrow L_\rho=0\Leftrightarrow C=I\Leftrightarrow$ gauss$=0\land$cov$=0\Rightarrow$ var$=0$（统一并严格加强二阶族） |
| `LeanMath/AntiCollapse/Spectral/GeneralizedSpectralAntiCollapse.lean` | §2.2.11 **反塌缩分类、可替代性边界与更一般机制（广义谱势族 GSP）**：沿「作用对象 / 统计阶数 / 目标集 / 所防塌缩类型」四轴分类；谱势族可替代 var/gauss/cov/Bures/log-det（零集等价或蕴含）、不能替代全分布匹配 / 算子谱夹层 / 锚点 / 结构（有限 batch witness）；GSP $(\varphi,\mathrm{healthy})$ 把谱势族（点目标 $\{1\}$）与算子夹层（区间目标 $[\delta,1-\gamma]$）统一为特例，两实例零集互不蕴含 ⇒ GSP 为真推广；连续 $\varphi$ 保 $Z$ 连续、GPU 仅一次 eigvalsh |

### `LeanMath/AntiCollapse/Kernel/` — 核 / 全分布推广（§2.2.12 / §2.2.13）

| 文件 | 内容 |
|------|------|
| `LeanMath/AntiCollapse/Kernel/KernelFullDistribution.lean` | §2.2.12 **从二阶谱到全分布（核技巧 / 核均值嵌入 / MMD）**：线性核 Gram 与协方差非零谱相同（Sylvester；完整谱需处理零谱重数），故其线性谱统计只到二阶；换非线性特征核（Gaussian RBF 为特征核 ⇒ 均值嵌入单射 ⇒ 匹配核均值 = 匹配全分布，Bochner + Fourier 唯一性为 prose）；MMD² 为核 Gram 上纯二次型，GPU 友善（一次 matmul + 逐元素 exp，无需 SVD）、连续核保 $Z$ 连续。Lean 核心：线性核 MMD 只看均值；存在均值与方差都相同（=0/1）但 Gaussian 核 MMD²>0 的 witness——核机制严格强于二阶，闭式经 Bernoulli 有理界归约到 `norm_num` |
| `LeanMath/AntiCollapse/Kernel/KernelSpectralPotential.lean` | §2.2.13 **从二阶谱到全分布谱（核 Gram 谱势族）**：把**同一个**谱势 $\rho$（`SpectralAntiCollapse.SpectralPotential`）从协方差谱搬到中心化核 Gram $K_c=(I-J)K(I-J)$ 的谱上，得 $L_\rho^k=\sum_i\rho(\lambda_i(K_c^k/n))$。机器验证两层恢复：迹层面 $\operatorname{tr}(K_c^{\text{lin}})=n\cdot\operatorname{Var}$（一般 $n$，`linear_kernel_trace_eq_n_variance`），特征多项式层面 Sylvester `charpoly_mul_comm'` 给出 $A_cA_c^\top$ 与 $A_c^\top A_c$ 非零谱相同（一般 $d$，`linear_gram_covariance_charpoly_same_nonzero`）⇒ 线性核恢复二阶非零谱信息；完整谱势相等仍需处理零谱重数与归一化。witness：二阶归一化线性核迹相同，Gaussian **未归一化**迹不同；同 n=6 的 `witnessX6_Y_same_mean_variance` / `witness_normalized_gauss_trace_Y_lt_X6` 进一步检查归一化迹，但均未计算具体合法 ρ 的谱损失，故“核谱势严格强于二阶”未证；谱势只依赖谱多重集（`kernelSpectralPenalty_permutation_invariant`）；GPU 与 GSP 同路径（一次 matmul + 逐元素 op + 一次 eigvalsh），连续核保 $Z$ 连续 |

### `LeanMath/AntiCollapse/ReadoutCollapse/` — 读出塌缩与修复 命题 A/B/C/D（§2.2.8.1.x）

| 文件 | 内容 |
|------|------|
| `LeanMath/AntiCollapse/ReadoutCollapse/AttentionPooling.lean` | §2.2.8.1.2 **命题 A：注意力池化读出方差保持**：池化方差分解 $\sum_l\sum_m\alpha_l\alpha_m\mathrm{Cov}$、位置不相关 $\Rightarrow\sum_l\alpha_l^2\cdot\mathrm{Var}$、mean-pool 仅达 $\frac1L\max$（最坏 $\frac1{L^2}$）、注意力可达 $\max$；证明 attn-pool 相对 mean-pool 保持 $L\times$（最坏 $L^2\times$）跨样本方差，修复读出塌缩；softmax 光滑保 $Z$ 连续（§2.6）；GPU 走 SDPA/FlashAttention |
| `LeanMath/AntiCollapse/ReadoutCollapse/AcBufferH.lean` | §2.2.8 实现补强第 5 条 / §3.7.3 防线 4 **命题 B：AC buffer 扩展到 $h$ 的统计效率**：有限全方差公式（合并补回组间项 $\ge0$，per-microbatch 漏掉的信号）、样本方差有界差分（每样本杠杆 $2\delta/n=O(1/n)$）$\Rightarrow$ 有效 batch 越大逃逸梯度越稳；必要不充分，须与命题 A 配对；GPU 用 Welford 在线矩 |
| `LeanMath/AntiCollapse/ReadoutCollapse/ReadoutRankCollapse.lean` | §2.2.8.1.3 **命题 C：共模低秩读出 / attn_pool 失效的对偶条件**：命题 A 的 $L\times/L^2\times$ 上界依赖位置不相关；图像实测落在对偶共模 regime $x_{b,l}=c_l y_b$ ⇒ 任意池化 = 公共信号标量缩放（方向与 $\alpha$ 无关）、$\mathrm{Cov}=c_l c_m\mathrm{Var}(y)\ne0$ 违反不相关前提、attn 增益由位置增益离散度决定而非 $L^2$（解释实测 fit 上界仅 1.83×）、纯幅度共模下 L2 归一化读出与 $\alpha$ 无关 ⇒ **mean 与 attn 产生完全相同的归一化读出**——瓶颈在编码器输出秩 1，不在池化选择 |
| `LeanMath/AntiCollapse/ReadoutCollapse/EscapeLossFeasibility.lean` | §2.2.8.1.4 **命题 D：两个修复方案的可行性**：命题 C 定位根因（共模/秩 1）后，证明两条修复在共模吸引子处能产生非零逃逸梯度且保 $Z$ 连续——修复 1 把逃逸损失前移到归一化前（`poolVar>0` vs 归一化后 `=0`，`escape_loss_pre_norm_feasible`）；修复 2 对居中 token 施加样本有效秩 IPR 正则（谱 $\sum p_i^2=1\iff$ 秩$\le1$，共模 ⟹ Gram 外积 ⟹ `ipr=1`，`commonMode_gram_ipr_one`），最小化 IPR 直接打破「$c_l$ 均匀」根因 |

### `LeanMath/AntiCollapse/Temporal/` — 时间维联合律反塌缩：time repulsion / slow-feature collapse barrier（§2.2.15）

| 文件 | 内容 |
|------|------|
| `LeanMath/AntiCollapse/Temporal/TimeRepulsion.lean` | §2.2.15 **盲区审计**：现有反塌缩（var / gauss / cov / Bures / 谱势 / GSP / 核 MMD / 核谱势 / 累积记忆 $\bar M$）全部作用在**边缘** $p(Z)$ 或由边缘多重集决定的谱，无法排除 slow-feature collapse（$Z_{t+1}=Z_t$ 但边缘健康）。形式化帧间差分能量 $\mathcal L_{\mathrm{repel}}=\sum_t\|z_{t+1}-z_t\|^2$ 作为**时间维联合律** barrier（对应 H-JEPA 附录 L.6，无动作标签）：非负（`roughness_nonneg`）、零集 = 时间退化（`roughness_eq_zero_iff_const`）、含时变即严格正（`roughness_pos_of_variation`）、$\lambda<0$ 时含时变严格优于塌缩（`barrier_prefers_variation`）；**SFC-1** 有限 witness：边缘多重集相同但 $\mathcal L_{\mathrm{repel}}$ 不同（`witness_same_marginal_diff_roughness` / `witness_d1_diff_roughness`，witA/witB 闭式经 `norm_num`），以及批量盲区分离（每条样本时间恒定但交叉样本方差 >0 ⇒ 交叉样本有变异；不等于 gauss/cov 已判健康，`cross_sample_blind_spot`）——证「边缘（含核）不可区分但时间维可区分」；hinge 下界 $\sum\max(0,\tau-\|\Delta\|^2)$：退化 $\Rightarrow T\tau>0$ 检出（`hingeRoughness_pos_when_const`）、健康慢变 $\ge\tau\Rightarrow 0$ 不惩罚（`hingeRoughness_zero_above_threshold`，与 §3.13 慢特征保护兼容）、非负连续保 $Z$ 连续无量化瓶颈（`hingeRoughness_nonneg` / `hingeRoughnessFinD_continuous`）；小 batch 友善（`batchRoughness_zero_iff`，塌缩 floor 不随 batch 缩小）。纯 $\mathbb R$ 代数 / 有限 witness，无测度论 |

### `LeanMath/Encoder/` — 阶段一·编码结构（§2.6 / §2.9 / §2.10）

| 文件 | 内容 |
|------|------|
| `LeanMath/Encoder/ConditionalCrossAttentionPool.lean` | [ACTIVE §2.2.40](../math/active.md#sec-2.2.40)：任意样本条件 query 下 masked softmax 权重非负/和为 1，多 query 等权平均系数非负且总和为 1，空掩码底层 pooled 为零；复用 `MaskedAttentionPool`。只覆盖有限加权代数，凸组合针对 V 投影值；不证条件分支梯度、学习、检索/对齐、收敛或 GPU 收益。C205 经验阴性，默认化是用户明确工程 override |
| `LeanMath/Encoder/AssociativeMemory.lean` | §2.9 CARO 替代结构（门控结合扫描态）的代数核心：更新是仿射（复用 `PSCO.Aff` 幺半群 ⇒ 并行扫描）、内容可寻址读出恒等式、残差⇔被历史重建、不动点/误差/收敛、反塌缩 |
| `LeanMath/Encoder/LoopedEncoder.lean` | §2.10 Looped Encoder 替代结构：把 $E$ 主干→$Z$ 的前馈链折叠为权重共享循环；形式化表达力包含（回环=同深度前馈的权重绑定对角）、参数计数、仿射误差恒等式、反输入塌缩、梯度衰减界 |
| `LeanMath/Encoder/RhoCompress.lean` | §2.6 token 层 ρ 残差压缩与自适应码率控制：ρ 的几何（非负/零⇔重建/正交能量分解）、keep 与码率 R 关于 z/ρ 的单调性、率失真约束 min{D:R≤R*} 的拉格朗日 KKT 充分性、对偶超梯度方向、投影更新 λ←max(0,λ+η(R−R*)) 的不动点 ⟹ 互补松弛 |
| `LeanMath/Encoder/ModalityAlignment.lean` | §2.11（实现已移除，证明归档）：方向 A 可逆仿射标定、B 健康调制、C per-modality λ 的有限代数核心；“共享 λ 一般不可行”只有具体 witness，不证明 genericity；A3 的 Lean 界不含 math.md 中额外的 $\sqrt H$ 因子 |
| `LeanMath/Encoder/InferenceCompress.lean` | §2.6.1（实现已移除，证明归档）：训练–推理开关在决策空间投影下的 KKT 不变性，以及有损推理 keep 对批内统计依赖的 witness；恒等推理的 batch 不变性 |
| `LeanMath/Encoder/SharedPrivateSplit.lean` | §2.12：理想精确恢复 S、等权联合 MSE 下，分解的联合误差为 0，严格小于全共享 $v_S$ 与全混合 LMMSE 残差；另证私有混入增加跨模态残差。不是一般最优编码器定理 |
| `LeanMath/Encoder/EncoderPaddingInvariance.lean` | §2.2.14.22（文本编码路径已实施，跨模态结构已出现、完整下游仍 DEV）：N1 反例；`ContentSafeOp` 层链、SSM skip、masked mean、canonical 内容位置及左右 pad 条件性不变；A1–A6 覆盖 mask key 零权重、权重和为 1、空有效归一化、不同 `nq/ns` 的 cross-attention 内容安全、空 source 零输出与全 pad mean；S1–S2 证明 pad 位 `a=1,b=0` 时状态保持，而仅将零输入送入 `a=1/2` 递推会改变状态；Q2R-q/Q2L-q 证明左右 pad 的第 j 个有效内容均有 `contentQ=j`；C57 增加 `unmasked_pad_attention_changes_content_output` 有限 witness，说明取消原生塔 key mask 一般让 pad value 进入内容输出。**不证明 CUDA kernel、packing、DDP、训练损失或完整 reader 已满足契约，也不证明 C57 真实注意力权重、收益或泛化** |
| `LeanMath/Encoder/PairedHSIC.lean` | [DEV §2.2.14.19](../math/dev.md#sec-2.2.14.19)：\(G=2\) 配对 HSIC 闭式、非负、单侧常数零集与置换反例；不覆盖一般 \(G\)、无偏估计、RBF 正定性、语义配对最优性、参数梯度或收敛 |
| `LeanMath/Encoder/DenseCrossModalCE.lean` | [DEV §2.2.16](../math/dev.md#sec-2.2.16) D1：稀疏替换目标集是有效位置子集；非负逐位置损失的部分和不超过 dense 总和，全部替换时相等；空有效位置均值为零；全 mask 标签无关性复用 `SharedZAlgebra`；C52 补内容/特殊目标子集、不交、目标和分解与全 special 空集；C168 补固定1/g、活跃微批等权与目标token加权的有限样本恒等式 \(L_F=(a/g)L_A\)、等目标数 \(L_T=L_A\) 及三值反例，不证随机mask无偏、方差/收敛/配对优劣或优化器/DDP后等价。不证明 CE/均值单调、梯度非零、源被使用、语义对应或训练收益 |
| `LeanMath/Encoder/CounterfactualSourceRanking.lean` | [DEV §2.2.16](../math/dev.md#sec-2.2.16) C1：softplus 正值、正违反大于 \(\log2\)、own/other 标量导数及等 CE 零边际时 ±1/2。当前实现只使用 other stop-gradient 后的 own 导数；不证明 other 是语义负样本、参数梯度非零、样本特异性改善或训练收敛 |
| `LeanMath/Encoder/TargetLogitMargin.lean` | [DEV §2.2.16 C100](../math/dev.md#sec-2.2.16-c100)：目标 logit margin 的 softplus 正性、正违反大于 \(\log2\)、own/other 导数符号、等 logit 零边际 ∓1/2 与有限间隔条件。只覆盖有限标量代数，不证真实 token 均值实现、参数梯度非零、logit 有界、优化、检索、语义或收益 |
| `LeanMath/Encoder/HyperbolicMeanAndConeOptimality.lean` | [DEV §2.2.16 C129](../math/dev.md#sec-2.2.16-c129)：\(c=1\) Lorentz 上叶面的 \(q≥1\)、\(q=1\Rightarrow x=y\)、距离三角不等式、归一化中点 \(d(a,m)=L/2\)、\(q(m,z)=(q(a,z)+q(b,z))/s\) 与逐样本严格平方距离下降；有限非负加权能量的全局最小点唯一（至少一个正权重；不证存在性、收敛或全零权重）。Ganea 方面证 \(2r/(1-r²)=\sinh(2\operatorname{artanh}r)\)、共同行列式正弦律、给定角度序下 \(\sinψ_b\sinh R_b≤\sinψ_a\sinh R_a\)、\(h\) 非增时逐点最大 aperture 闭形式、可达性及 epsilon 阈值等价。**未证**任意 \(r<r'\) 的锥边界点存在、完整角度综合、Theorem 4 全局嵌套充分性、Theorem 5 Poincaré 隶属公式/hinge、一般 Hadamard/连续分布均值、语义/优化/训练收益 |
| `LeanMath/Encoder/LorentzConeTransport.lean` | [DEV §2.2.16 C128](../math/dev.md#sec-2.2.16-c128)：一般 \(c>0\) Lorentz 叶面的 \(X(q^2-1)-N^2=c(XY-Z_s^2)\)、外角余弦有界及径向—弦切空间恒等式；\(r_x=0\)、\(q=1\) 的退化与 Lean 全除边界；近原点半角 \(\pi/2\)、值域和安全半径；\(q>1\) 时传输切向性与 Lorentz 等距；未传输跨基点加法、非切输入不保范数及 \(c=0,q=-1\) 域外 witness。Ganea 最优性与 Fréchet 唯一性由 C129 分范围补证；跨参考点 Chan/EMA 迁移、语义蕴含/传递、真实数值稳定性、损失梯度、训练收敛或收益仍未证。C128 编号避开 C127 FIFO |
| `LeanMath/Encoder/TangentSpectralFrechet.lean` | [DEV §2.2.16 C126](../math/dev.md#sec-2.2.16-c126)：固定原点切空间的 C=W+B、W/B 秩界（复用 GroupedDispersion/RankDeficiencyMemory）、PR 缩放不变与低能量见证、H² 显式 Log 坐标及“切空间算术均值 t 非全局 Fréchet 均值”反例、方向余弦正径向不变、entail hinge 非负与零集。不证一般 Log/Fréchet 存在唯一性、跨参考点 Chan/EMA 状态迁移、传递性、语义负例、训练收益；锥角与传输边界由 C128 单独覆盖 |
| `LeanMath/AntiCollapse/SecondOrder/SequenceMeanFifo.lean` | [DEV §2.2.16 C127](../math/dev.md#sec-2.2.16-c127)：抽象有序历史的 FIFO 容量不超过 \(c\)、非空容量增长、多行 `appendMany_eq_min`、满队连续 step 时最老年龄为 \(c-1\)、maxAge≥c−1 时新鲜、step gap 可使实际首行过期，以及 \(K≤C\) 时窗口不超容量、\(K>C\) 时不用历史且 \(G=K\)。只证自然数容量/年龄簿记；不证行独立、encoder 漂移、真实时间戳恢复、Gram/PR 统计、autograd、DDP、收敛、语义配对或训练收益 |
| `LeanMath/Encoder/CrossDecoderGradProjection.lean` | [DEV §2.2.16 C117](../math/dev.md#sec-2.2.16-c117)：有限标量梯度投影的 δ=0 恒等、δ=1 零、加法/数乘线性、全阻断时只保留另一损失梯度及缩放导数。只覆盖标量代数；不证真实 `functional_call`/autograd、checkpoint 重算、输入梯度保持、DDP、优化、收敛、语义或训练收益 |
| `LeanMath/Encoder/MultiSourceRanking.lean` | [DEV §2.2.16 C111](../math/dev.md#sec-2.2.16-c111)：正 \(K\) 下多源 logistic 损失严格正、K=1 softplus 退化、own/other 标量导数、own 权重 \(S/Z\in(0,1)\)、\(w_o=\sum_a w_a\) 及等 CE 时 \(K/(K+1)\)。空历史旁路、真实 token/有效行 mean CE（尤其 B>1 的块平均而非逐 query listwise）、reader/decoder 共享参数梯度、other detach、DDP、显存、优化、语义负例、检索与训练收益均不在定理内 |
| `LeanMath/Encoder/CrossPredictionRouting.lean` | [ACTIVE §2.2.17 C49](../math/active.md#sec-2.2.17-c49)：图像/文本 target-query→source 的两条正确 reader 路由及交换 reader 的反例；只证有限路由表，不证语义、梯度、优化、检索或训练收益 |
| `LeanMath/Encoder/LossAttribution.lean` | [ACTIVE §3.4.2 C50](../math/active.md#sec-3.4.2-c50)：两种 anchor_modality 的图像/文本门控映射、CF 单次门控与重复门控的 \(g^2\) 差值、ZU 组装等式及原始模态和≠PAC 加权和的有限 witness；不证明完整损失表、DDP/autograd/累积、优化或训练收益 |
| `LeanMath/Encoder/ReaderSpikingAdapter.lean` | [DEV §2.2.16 C66](../math/dev.md#sec-2.2.16-c66)：硬阈值 spike 的 0/1 区间、两种 reset 分支、零输入零状态不发放、非空有限集合平均发放率在 \([0,1]\)、零输出投影时残差等于原 query；不证明 surrogate 是真导数、任意输入/β 下膜电位有界、参数梯度非零、query 多样性、配对/CE/检索、反塌缩、收敛或 GPU 收益 |
| `LeanMath/Encoder/DecoderValidProtocol.lean` | [DEV §2.2.16 C47](../math/dev.md#sec-2.2.16-c47)：右 pad 第 j 个内容槽物理下标与 q 一致、左 pad 且 p>0 时二者不同、CE active 集合不随 decoder-valid 开关改变、空目标零均值及既有 content-safe 层复合；不证明真实 SDPA/SSM kernel、pad 有害、训练收益、配对或收敛 |
| `LeanMath/Encoder/NativeTokenDistill.lean` | [DEV §2.2.16 C46](../math/dev.md#sec-2.2.16-c46)：非负行权重、正总权重且 \(\ell_i\in[0,2]\) 时加权均值的界，以及零加权和的逐非负项条件；不证明真实 cosine/eps、可表示性、位置去捷径、优化、跨模态对应、检索或反塌缩 |
| `LeanMath/Encoder/NativePoolerResidual.lean` | [DEV §2.2.16 C43](../math/dev.md#sec-2.2.16-c43)：共同平移抵消、残差 pairwise 差、有限算术均值零和与 EMA 凸组合界；不证明 EMA 等于当前均值、中心化保持余弦/排序、残差非零、优化、配对或泛化 |
| `LeanMath/Encoder/NativePoolerDistill.lean` | [DEV §2.2.16 C42](../math/dev.md#sec-2.2.16-c42) / [C56](../math/dev.md#sec-2.2.16-c56)：在抽象余弦 \(c\in[-1,1]\) 前提下证明 \(1-c\in[0,2]\)、\(c=1\) 时零损失、零损失蕴含 \(c=1\) 及有限 \(N>0\) 均值界；C56 另证两行均值等于末位当且仅当另一行也等于末位及有限差异 witness。不证明欧氏 Cauchy–Schwarz、完整向量极小化、真实零向量/eps、HF mask/pad、可表示性、优化可达、检索泛化或反塌缩 |
| `LeanMath/Encoder/ZeroAttentionUtility.lean` | [DEV §2.2.16 C25](../math/dev.md#sec-2.2.16-c25)：复用 C1 排序代数，证明零 attention 保留 query 残差的标量模型、与全空 source 抑制整个 reader 的区别 witness、margin 前提及等 CE 时 own 导数；不证明真实 reader/decoder、参数梯度非零、样本特异性、收敛或检索收益 |
| `LeanMath/Encoder/LossWeightScaling.lean` | [DEV §2.2.16](../math/dev.md#sec-2.2.16) C2：损失乘标量后的一维导数缩放、总导数线性分解与非负标量的欧氏范数齐次性；不覆盖 Adam/裁剪/更新方向、多步收敛或训练收益 |
| `LeanMath/Encoder/PacSpectralGate.lean` | [DEV C139](../math/dev.md#sec-2.2.16-c139)：PAC \(p/(1-p)\) 与等权1/2谱组合在 \(p=1/2\) 恒等、两路差分、文本/图像单路 HasDerivAt 系数及 \(p=1\) 边界；不证明共享参数总梯度、真实 autograd、Adam/裁剪、DDP、收敛、反塌缩或配对收益 |
| `LeanMath/Encoder/CenteredPrediction.lean` | [DEV §2.2.16 C3](../math/dev.md#sec-2.2.16)：非空有限有效集合上中心化求和为零、常数输入中心化为零；不证明余弦门控、空集合协议、参数梯度非零、语义对应或训练收益 |
| `LeanMath/Encoder/TextTowerFrontend.lean` | [DEV §2.2.16 C4](../math/dev.md#sec-2.2.16)：detached 塔输出对塔参数为常量、标量投影的链式法则，以及 masked sum 对无效位置取值的无关性；不证明真实 autograd/HF kernel、所有参数梯度非零、pad 隐藏态为零、语义保留、checkpoint 或训练收益 |
| `LeanMath/Encoder/EmbeddingLowRankInit.lean` | [active §2.2.7](../math/active.md#sec-2.2.7)：`A=U√S,B=√S Rᵀ` 与精确 SVD 列关系下的因子乘积一致、复合等于 `ERRᵀ`，以及 `RᵀR=I` 时对保留列的投影恒等；不证明 SVD 算法/最优性、随机正交坐标投影 `RᵀΩ` 的保距性、语义保留或训练收益 |
| `LeanMath/Encoder/FrozenTokenAnchor.lean` | [DEV §2.2.16 C6](../math/dev.md#sec-2.2.16-c6)：逐 token 平方锚损失非负/零集、二次方向导数、常数在线序列对变化锚点的负方向导数及参数链式法则条件；不证明真实锚非退化、编码器 Jacobian 非零、梯度不抵消、训练稳定或语义对齐 |
| `LeanMath/Encoder/CenteredCosineAnchor.lean` | [DEV §2.2.16 C15–C16](../math/dev.md#sec-2.2.16-c15)：复用非空集合居中求和/常数/平移不变性，证明 replaced-active 子集、全 active 恒等与空集合和为零；不覆盖 Torch 零向量 eps、完整余弦、真实 mask/anchor、参数梯度、DDP、收敛、谱恢复或配对收益 |
| `LeanMath/Encoder/AlternatingFreeze.lean` | [DEV §2.2.16 C22](../math/dev.md#sec-2.2.16-c22)：标量双参数二次损失的 θ/φ 展开、φ=1 时上游交叉项非零 witness 与 φ=0 时 θ 损失恒定；不证明真实 reader/decoder Jacobian、Adam 历史状态、交替收敛、rank99、配对或泛化 |
| `LeanMath/Encoder/FrozenFrontendAblation.lean` | [DEV §2.2.16 C18/C53](../math/dev.md#sec-2.2.16-c53)：C18 冻结参数零导数、仍依赖输入及下游 collapse witness；C53 连接器标量损失导数、路径/残差非零时梯度非零及下游闭合时零梯度。不证明真实编码器 Jacobian、参数分组/优化、EMA、rank99、样本身份、配对或训练收益 |
| `LeanMath/Encoder/WhitenedAnchorProjection.lean` | [DEV §2.2.16 C17](../math/dev.md#sec-2.2.16-c17)：固定单位方向与正 λ 的有限白化残差非负/零集、等值零、任意行扰动二次展开及从零行走向 A/2 的严格下降 witness；不证明经验特征基准确/稳定、阈值与 r_cap 最优、eigh 浮点行为、参数梯度、DDP、收敛、rank99、检索或跨模态收益 |
| `LeanMath/Encoder/CenteredFrozenAnchor.lean` | [DEV §2.2.16 C7](../math/dev.md#sec-2.2.16-c7)：序列内居中的平移不变/常数与单 token 边界、非负/零集、能量恒等式、上下界与反向三角不等式、坐标及任意方向导数、常数在线序列的负方向 witness、锚恒定时的常数零集和多序列 token 加权；不证明真实锚逐维健康、编码器参数 Jacobian/梯度不抵消、DDP 全局计数、Adam 收敛、训练稳定或语义对齐 |
| `LeanMath/Encoder/CenteredAnchorEnergyGate.lean` | [DEV §2.2.16 C8](../math/dev.md#sec-2.2.16-c8)、[C78](../math/dev.md#sec-2.2.16-c78)（同一归一化代数用于 frontend）：锚 raw-energy 归一化的非负/零集/空旁路、常数在线损失为 1、方向导数按锚能量缩放、常数在线锚切向导数为 −2；detach 能量门的截断/三段线性/上下界、门控 PR 零值解释及动态秩 cap 算术；复用 MPR 的 PR≥r 零集。不证明阈值最优、矩阵实际秩、动态 r 的完整矩阵接口/autograd、参数梯度、DDP、收敛或训练收益 |
| `LeanMath/Encoder/AnchorSpectralInterpolation.lean` | [DEV §2.2.16 C9](../math/dev.md#sec-2.2.16-c9)：β=(1−η)λ_a+ηmean(λ_a) 的端点/凸性/迹保持、\(S_\beta\) 展开、\(D_a=S_a-T_a^2/r\)、锚点残差、\(1/r\) 与共同 \(1/d\) 归一化及能量比、目标 PR 倒数与 η=1 时 PR=r、token 加权零集、单 token/N≤2 的 rmax 算术，以及固定特征基投影坐标/代理平方损失的方向导数；不证明 r99 稳定性、矩阵到 top-r 有序特征值接口、特征基旋转、重根处完整次微分、完整 eigh autograd、参数梯度、DDP、收敛或语义收益 |
| `LeanMath/Encoder/IntermediateCosineAnchor.lean` | [DEV §2.2.16 C11](../math/dev.md#sec-2.2.16-c11)：非零向量同向余弦为 1/loss=0、反向为 −1/loss=2、有效位置 masked mean 同值、空集合零与计数边界；不证明 Cauchy–Schwarz 全区间、Torch 零向量 eps 协议、真实 hook/Jacobian、参数梯度、DDP、训练稳定或语义收益 |
| `LeanMath/Encoder/DirectContextTarget.lean` | [DEV §2.2.16 C13](../math/dev.md#sec-2.2.16-c13)：active=targetValid∧replaced 的子集关系、空集合零、非零相同向量余弦/loss；不覆盖 Torch eps、真实 mask/EMA、autograd、参数梯度、跨模态对应或训练收益 |
| `LeanMath/Encoder/ContextReconstruction.lean` | [DEV §2.2.16 C14](../math/dev.md#sec-2.2.16-c14)：replaced-active 的有效位子集、空集合均值零、全替换时集合相等及非负损失子集和上界；不覆盖稀疏 CE/softmax、图像 patch 分母、真实 decoder Jacobian、DDP、收敛或配对收益 |
| `LeanMath/Encoder/ResidualNormalization.lean` | [DEV §2.2.16 C169](../math/dev.md#sec-2.2.16-c169)：零子层退化时 Pre-LN 恒等、Post-LN 中心化后常数输入为零及二维 witness；不覆盖完整 LayerNorm、所有非恒定输入、真实 autograd/梯度、B=1 稳定、反塌缩或配对收益 |
| `LeanMath/Encoder/ModalityUpdateScope.lean` | [DEV §2.2.16 C193](../math/dev.md#sec-2.2.16-c193)：参数更新掩码幂等/非活动零、text/image 集合可分离、EMA 门控不变式及 text:100/image:100/joint:300 的步骤边界；不证明 AdamW 跳过 None/weight decay、真实 autograd、DDP、收敛、谱恢复或语义配对，优化器行为由 CPU/A800 回归另验 |
| `LeanMath/Encoder/SSMTokenCentering.lean` | [DEV §2.2.16 C12](../math/dev.md#sec-2.2.16-c12)：有限有效 token 集合上 \(T_0=\mathrm{id}\)、任意两位置差分不变、均值乘 \(1-\lambda\)、λ=1 零和/幂等及常数输入零；不覆盖空集合/pad 的 Torch 实现、LayerNorm 后差分、扫描与完整编码器、真实 Jacobian、参数梯度、训练稳定、谱恢复或跨模态配对 |
| `LeanMath/Encoder/PairedContrastive.lean` | [DEV §2.2.14.19](../math/dev.md#sec-2.2.14.19) PC1–PC3：一般有限 G 行损失非负、全 logit 相等时为 \(\log G\)、正确 logit 严格最大时小于 \(\log G\)、G=2 相等点 ±1/2 导数。也作为 [ACTIVE §2.2.18](../math/active.md#sec-2.2.18) 队列 InfoNCE 默认项的有限行核心。不证明归一化 pooled 编码器参数梯度、假负例语义、检索泛化或收敛 |
| `LeanMath/Encoder/SampleSigLIP.lean` | [ACTIVE §2.2.18](../math/active.md#sec-2.2.18)：样本级 SigLIP 标量对损失非负/严格正、正 logit 方向导数 `<0`、负 logit 方向导数 `>0`、等 logit 处 ±1/2 排序压力。不证明多负样本全局最优、队列统计无偏、参数梯度非零、检索泛化或收敛 |
| `LeanMath/Encoder/ModalDropoutViews.lean` | [DEV §2.2.16 C70](../math/dev.md#sec-2.2.16-c70)：目标集合是 valid 子集、空目标计数/均值为零；在实际改变位必写 mask id 的前提下证明 ctx 目标位与全内容 drop 位均为 mask；全局奇偶调度在任意相邻两步换向，标准 `4j` 起始的四步窗口中图像/文本各两次 ctx/fullMask；g=4 等权窗口和的分组恒等式。不证明 RNG/真实 mask kernel、两次掩码独立、完整编码器无泄漏、DDP/resume、梯度、配对、反塌缩或训练收益；已接入训练代码，默认 `legacy`；`ctx/alternate` 100 步未通过跨窗口配对验收 |
| `LeanMath/Encoder/MaskedL1Prediction.lean` | [DEV §2.2.16 C75](../math/dev.md#sec-2.2.16-c75)：复用有效位置/空集均值，证明坐标平均 L1 非负、非空 active 集合零集、非目标位置无关、数乘与三角不等式、有限向量 C-S/RMS 界、非零坐标导数 `sgn(r)/d`、`abs` 零点不可微、`sqrt(r²+ε²)` 的导数及 `|r|≤hε≤|r|+ε`、g=4 等权窗口线性；不证明真实 PyTorch 零点/次梯度、bf16/kernel、完整编码器 Jacobian、DDP/resume、优化、配对、反塌缩或训练收益；已接入默认关闭的 `cross_pred_loss=l1`（默认 cosine），J1a 100 步未通过跨窗口配对验收 |
| `LeanMath/Encoder/MaskedStatPrediction.lean` | [DEV §2.2.16 C80](../math/dev.md#sec-2.2.16-c80)：统计坐标选中 MSE 的非负/零集/空集/非目标坐标无关，以及 hidden 输入擦除与隐藏值无关；不证明真实协方差/半正交投影、完整计算图无 target 泄漏、编码器/Jacobian、预测可达、优化、DDP、反塌缩、配对或训练收益 |
| `LeanMath/Encoder/RegionTargetJepa.lean` | [DEV §2.2.16 C92](../math/dev.md#sec-2.2.16-c92)：非空/空区域均值、区域 mask 对非空区域的覆盖、区域内取值一致时均值同余、group 空损失与有效行同余，以及 microbatch/g4 等权代数；不证明 Flickr 标注/offset/flip、真实编码器无泄漏、cosine eps、reader/predictor 可达、参数梯度、DDP/resume、B=1 稳定、反塌缩、语义身份或训练收益。100步五窗口同 query 配对未显示超过 C66-LIF 的稳定增量且存在锚/数据/重置混淆，默认 `region_jepa_weight=0` |
| `LeanMath/Encoder/MaskedJepaLoss.lean` | 原 Architecture M2；现行口径见 [current-contract.md §2.1](../math/current-contract.md#21-编码与-jepa)：区分 `valid`、`target` 与输入 mask；有效位置损失的分子/均值只依赖有效目标位，空集合显式为零，正计数分母为正；`sharedJepaLossMulti` 允许两个模态使用不同位置类型/长度；共享 Z-JEPA 的模态加权分解；任意计数的全窗口 token 加权恒等式，等有效数时 microbatch/rank 等权平均等于全窗口 token 均值，并用 `N=1,100` 的有限反例说明不等有效数时二者一般不同；`maskedElementMean` 覆盖 Flow 等逐元素损失的 `N_valid*d` 分母和空集合零。2026-12-05 新增定理已分别通过 `lake env lean`。仅为有限求和代数，不证明零向量余弦语义、梯度非零、DDP 通信实现、真实 kernel 或训练收益 |
| `LeanMath/AntiCollapse/SecondOrder/TraceEnergy.lean` | 候选平均能量 hinge \(\max(0,t-1)^2\)：非负、\(t\le1\) 零集、高低区导数；不证明协方差估计、编码器梯度或训练收益。默认关闭 |
| `LeanMath/AntiCollapse/SecondOrder/TraceNormalizedSpectral.lean` | [DEV §2.2.11.6](../math/dev.md#sec-2.2.11.6)：非负谱、正迹、d>1 时迹归一化谱的尺度不变、非负、均匀谱零值、秩 1 为 1 与 d=2 闭式；一般上界/完整零集逆命题、矩阵特征值接口、导数和训练收益未证。默认关闭 |
| `LeanMath/AntiCollapse/SecondOrder/CorrelationSpectral.lean` | [DEV §2.2.11.7](../math/dev.md#sec-2.2.11.7)：正方差坐标上相关系数的对角为 1、逐维正尺度不变、非对角平方和非负/零集，以及对称 C 的 m=2 闭式；动态活跃集、浮点协议、导数和训练收益未证。默认关闭 |
| `LeanMath/AntiCollapse/Spectral/SpectralLogBarrier.lean` | 候选 log-square 谱势：正谱非负/单位谱零点/导数符号与近零导数比较；clamp 内部零导数。C149 补 clamp 后完整零集：$0<\epsilon<1$ 时全 1，$\epsilon=1$ 时所有 $\lambda_i\le1$，$\epsilon>1$ 无零点（全和定理要求 $d>0$）。不覆盖 eigh 反向、重根、编码器梯度、训练逃逸或语义对齐；GPU 短训未显示稳定收益 |
| `LeanMath/AntiCollapse/Spectral/LowerSpectralPotential.lean` | [DEV §2.2.11.8](../math/dev.md#sec-2.2.11.8)：单边低谱势非负、零集为所有 λ≥1、ρ(0)=1、λ≤1 与 gauss 相同、高能侧零惩罚；不证明矩阵/eigh 接口、参数梯度、小 batch 可达性、能量上界、训练稳定或语义收益 |
| `LeanMath/AntiCollapse/Spectral/WeakDirectionFloor.lean` | [DEV §2.2.16 C10](../math/dev.md#sec-2.2.16-c10)：单侧弱方向 h≥0/零集 λ≥α、h(0)=α、零谱导数 −2、达标区零导数、top1 不进入求和、N≤2 的 rmax 边界及固定基二次型方向导数；另证精确零弱坐标沿零切向的诱导表示路径导数为 0；不证明矩阵到有序特征值接口、特征向量旋转/重根次微分、真实 eigh/autograd、编码器 Jacobian 非零、参数梯度、DDP、收敛、训练或语义收益 |
| `LeanMath/AntiCollapse/Spectral/MinimumParticipationRatio.lean` | [DEV §2.2.16 C5](../math/dev.md#sec-2.2.16-c5)：非负谱的 T²≤dS、S≤T²、整体正尺度不变、最小 PR 铰链零集 PR≥r、秩 1 在 r>1 时正值、r=1 不施压；不证明动态 r/零迹旁路、矩阵特征值转换、autograd、能量保持、训练收益或 grounding |
| `LeanMath/AntiCollapse/Spectral/GroupedSpectralShape.lean` | [DEV §2.2.11.9 G6–G11](../math/dev.md#sec-2.2.11.9)：固定 `N>0,r>0` 下活跃/非活跃 PR 平方铰链沿任意 `W+tD` 的一维导数；`Hpr:(D/N)` 收缩公式；`r_goal≤min(d,ν)` 的容量算术与 `ν<2` 不可达推论；一般 `W=u uᵀ`（`N>0,u≠0`）的 `H u=uᵀH=0` 及任意 `a•u` 收缩，不要求铰链活跃；满维均匀非零谱 `W=wI`（`d>0,w≠0`）的 `H=0`，以及 `W=wP` 的均匀投影支撑收缩：一般接口要求 `frobW P=trW P`、`trW P≠0`、`P u=u`，对称幂等矩阵另由 `frobW_eq_trW_of_symm_idem` 自动满足迹关系，`Hpr_mulVec/vecMul_orthogonalProjection_eq_zero` 在 `Pᵀ=P,P²=P,Pu=u,u≠0` 下给出左右零收缩；`d=3` 显式秩 1 witness；正对角、sqrt+eps、未平方能量 hinge 的坐标导数。未证 `c=1/r` 折点、G2 整数恒等式、完整 Fréchet/PSD/eigh 接口、一般谱分解到投影的转换、真实 token/编码器参数 Jacobian、autograd、DDP、收敛或训练收益 |
| `LeanMath/Encoder/SharedZBoundary.lean` | [active §2.2.17](../math/active.md#sec-2.2.17)：相同共同 Z 与控制输入下解码不依赖 Z 前前端 hidden；逐位置 predictor 长度无关；逐 token PSCO 系数在 N 步扫描中固定；有限碰撞 witness 说明 Z 投影不要求单射。不证明信息无损、语义对齐、共享正迁移、PyTorch 计算图或训练收敛 |
| `LeanMath/Encoder/BackboneArchitecture.lean` | §2.13：$L^2d$ 与 $Ld^2$ 的交叉/preset 代数、固定线性映射不能实现指定内容交换、局部层 reach 复合与深度下界；完整主干成本、attention 唯一性和深度经验最优未证 |
| `LeanMath/Encoder/RelationField.lean` | [DEV §2.14](../math/dev.md#sec-2.14)：sigmoid 的 \([0,1]\) 与 \(1/4\)-Lipschitz、有限有效源集合的同步置换不变/query 等变/空集零消息、标量平均幅度界、阻尼非扩张与收缩因子、pair/参数计数及平均消息非单射 witness；不证明完整向量算子范数、真实 mask kernel、参数梯度非零、训练收敛、语义对应或 GPU 收益 |
| `LeanMath/Encoder/UniversalZCore.lean` | [DEV §2.15](../math/dev.md#sec-2.15)：任意模态有限源读取的非负/归一权重、无效值无关、全空零消息、命名空间/版本/未来拒绝、置换不变、单源读取、值路径条件导数与空源零导数、非单射/同一 Z 不能恢复不同目标 witness、新源 softmax 权重稀释、联合权重≤模态内权重、模态门控幅度界、零初始化 tanh 门控的零值/非零导数、槽位权重和/数量上限、两两 reader 计数、冻结参数及旧路由隔离。未实现通用模态接口；不证离散槽位选择、覆盖重构、真实 SDPA/Jacobian/Adam、检索语义、泛化、收敛、checkpoint 或 GPU 收益 |

### `LeanMath/Reasoning/` — 阶段二·对齐与推理 / 算子谱系（§3.4 / §3.7 / §3.9–§3.17）

| 文件 | 内容 |
|------|------|
| `LeanMath/Reasoning/CaptionBagObjective.lean` | [ACTIVE §2.2.41](../math/active.md#sec-2.2.41)：caption 多标签 BCE 的有限标量非负性、softplus 恒等式、`σ(x)-y` 导数与符号、空列表零/非负、共享头两模态导数相加。不证词袋语义、实例检索、矩阵/池化 autograd、泛化、收敛或反塌缩；C209 百步 A/B 未通过：BCE 下降但外部概念 MAP 无泛化提升、实例/多 caption 无改善，不转默认；旧稿“大幅损伤”系跨 checkpoint 特征拼接伪影，已撤回 |
| `LeanMath/Reasoning/CaptionBagCalibration.lean` | [DEV §2.2.43](../math/dev.md#sec-2.2.43)：低预算概念袋 M1 软标签非负/导数、M6 正权重不改变零梯度集、M2 边际 logit 常数读出驻点（非反塌缩）、M4 缺词严格正梯度、M3 逐权重坐标的外积项与两模态/有限样本求和、M5 零接口 fderiv/常量接口的内容零导数及非 detach 非零见证。不证完整矩阵/低秩/编码器链式法则、梯度冲突、数据偏差大小、收敛、泛化或语义；不验证 PyTorch detach 是否接对，尚未接入生产代码 |
| `LeanMath/Reasoning/ValidatorPairing.lean` | [DEV §2.2.44](../math/dev.md#sec-2.2.44)：外部验证器/伪配对的有限代数边界——V1 常数嵌入使正例距离损失为 0 且损失非负（正例不排除塌缩）、V2 非空负例 hinge 在常数嵌入上为 `|N|·max 0 m`、`m>0` 时严格为正（负例排除塌缩）、V3 正例零集对任意映射复合封闭（正例不固定 Z 坐标）。不证优化收敛、验证器噪声泛化、hinge 可行解存在性、谱项与负例组合或训练收益；配套 eval-only 审计未通过伪标签精度/覆盖门槛，未接入生产代码 |
| `LeanMath/Reasoning/Affine.lean` | §3.7.3 PSCO 仿射幺半群：复合律 (31) 的**表示同态**、结合律 + 单位元、线性递推闭式（式 1129 的升幂形式） |
| `LeanMath/Reasoning/Contractive.lean` | §3.7.1 收缩算子：复合仍是收缩（Banach 根基）、Neumann 级数代数身份 `(1-a)Σaⁱ = 1-aᵏ` |
| `LeanMath/Reasoning/FixedPoint.lean` | （纯 Lean，无 mathlib）§3.7「结论状态 = 变换链不动点」：轨迹稳定 ⟹ 不动点、读模式退化为恒等、pred 迭代收敛到 0 |
| `LeanMath/Reasoning/SharedZAlgebra.lean` | [DEV §2.2.16](../math/dev.md#sec-2.2.16) / M3–M6：共享预测器的加权 Fréchet 梯度相加、参数平均不等于函数平均的反例；目标位统一 mask 后确定性编码器输出与这些位置的原标签无关；全位置 mask 输入恒为同一 mask 序列（M4-A/M4-AE）；有限权重组的平方风险条件均值分解、Lipschitz 解码器端点误差界；非恒等 Z 变换落在解码器核内的反例。不覆盖 PyTorch 计算图、随机 dropout、一般测度条件期望、离散 token 边界、训练收敛或 checkpoint 迁移 |
| `LeanMath/Reasoning/Semigroup.lean` | （纯 Lean，无 mathlib）§3.9 式 (29)–(30) 算子幺半群 + 命题 11 二分：`Ψ=id ⟺ 重建`、`Ψ≠id ⟺ 生成 ⟺ 移动了某点` |
| `LeanMath/Reasoning/LoopedZReasoner.lean` | §3.10 Looped Z-Reasoner 替代结构：把 Z 内 N 步算子复合折叠为单一权重共享算子迭代到不动点；形式化表达力三层包含、参数计数、反算子塌缩、Neumann 级数极限、收缩约束代价、串行深度 big-O、DEQ 极限 |
| `LeanMath/Reasoning/DiscreteOperator.lean` | §3.15 离散算子：$Z$ 空间算子是否支持离散变换——消歧三种「离散」（瓶颈 / 模式开关 / 软松弛）；形式化 Kind 1 有限像必非单射（量化=瓶颈，命题 1 算子内推广）、Kind 2 开关复合成 $\Omega$ 子幺半群且胞内单射（无瓶颈）、Kind 3 有限软混合保连续、Lipschitz⇒连续的逆否给硬开关非收缩边界 |
| `LeanMath/Reasoning/TemporalHierarchy.lean` | §3.11–§3.14 时间分层与隐式时间轴：慢 / 快谱分离单调性、跨步幂加法性、跨步保收缩、不动点跨步不变性、序列输入注入递推闭式（$Z$ 隐式时间轴）、慢特征保护 / 快特征自反馈、ZHierarchy 逐维软门控（GPU 并行 + 保收缩 + 保谱夹层） |
| `LeanMath/Reasoning/Curriculum.lean` | §3.4.2：固定非零系数下仿射最优解追踪与非 Cauchy（定理 1）、Ψ/Flow/ρ 的代数目标追踪；定理 5 仅为相邻阶段在等距追踪下的抽象，Ψ 单阶段推论为 `psi_change_noncauchy_under_target_drift`。完整 S1→S2→S3→S4 链未证；原 ρ 收敛 `True` 占位已删除 |
| `LeanMath/Reasoning/CurriculumGating.lean` | §3.4.2 loss U 型回升：单项/两项门控加权的代数分解，以及“分量非增、贡献上升 ⇒ 门控必上升”的限定条件；不是对真实训练因果的完整识别 |
| `LeanMath/Reasoning/CurriculumDynamicGating.lean` | §3.4.2 指标动态门控的安全性质：把 S1→S3 推进判据 `advance_S3 ⟺ drift_t<ε ∨ t≥t_max` 形式化——不误推进（非平稳 ⟹ 不进 S3，`no_advance_when_nonstationary`）、前进性（到回退上界强制推进，`eventually_advances`）、充要刻画（`not_advance_iff_nonstationary_and_before_max`）；门控**规则**的安全性质已证，阈值 ε / 滑窗 w / t_max **取值**仍为设计断言。同文件新增**合成门控**：把 M̄ 方差尺度漂移 Δ=σ_fast−σ_slow 的平稳性（|Δ|<δ，依据 DS-2）合取进判据，证明合成更严（`combined_stricter_than_base`：合成推进⟹基础推进，只延迟不误推进）、不误推进（`combined_no_advance_when_nonstationary`）、前进性（`combined_eventually_advances`）、Δ≡0 回退等价（`combined_reduces_to_base_when_delta_zero`）——兑现 M̄ 重构价值；δ 取值仍为设计断言 |
| `LeanMath/Reasoning/StreamingFeedback.lean` | §3.6 / §5 流式反馈：标量仿射骨架中 $0\le a_n\le\rho<1$、$|b_n|\le B$ 时切换轨迹有界；状态与不动点均在 $M$ 球内且 $a\le\rho$ 时 dwell 残差 $\le\rho^N2M$；`exists_dwell` 要求 $0<\varepsilon<2M$，未组合成完整追踪定理，非线性/多维未证 |
| `LeanMath/Reasoning/ActionFeedbackCore.lean` | [DEV §3.17](../math/dev.md#sec-3.17)：动作条件仿射 Z-Core 的两步复合、标量/向量不动点唯一性与几何误差、标量/向量动作敏感性和 dwell-time、有限时域/决策 witness、标量/向量切换与扰动有界、内部零创新 vs 外部比例校正、Lipschitz 解码与二元 margin。未实现动作接口；不证一般矩阵/非线性 PSCO、现实动力学、多分类 margin、策略优化、安全或任务成功 |
| `LeanMath/Reasoning/LiquidTransient.lean` | §3.16 液态时间常数：连续→离散系数区间、已知时变仿射递推闭式、$\alpha_t\le c<1$ 时齐次前缀积→0、$\alpha_t\ge\delta>0$ 时单步单射、液态映射 Lipschitz/严格收缩及复合收缩；不证明时变输入下完整轨迹收敛，λ/α 区间需换算；状态依赖系数不可并行扫描 |
| `LeanMath/Reasoning/SpectralSandwich.lean` | §3.7.3：**谱夹层严格强于谱半径收缩** $\rho<1$（`sandwich_strictly_stronger_than_rho_lt_one`，需 `[Nonempty ι]`）：夹层 $\delta\le a_i\le1-\gamma$（$\delta>0$）⟹ 迭代 $\to0$（`contracting_implies_iterates_tendsto_zero`），但存在 $\rho(A)<1$ 却不满足夹层的有限 witness（`exists_contracting_not_sandwich`，负特征值 / 过小收缩被夹层排除）；澄清 §3.7.1 与 §3.7.3 条件不可混用 |
| `LeanMath/Reasoning/CellBanach.lean` | §3.15.5：**胞内 Banach 不动点存在性**——胞前向不变、胞完备且分支收缩 ⟹ 胞内存在不动点（`cell_fixedPoint_of_continuous_sel` / `cell_fixedPoint`）；当前 theorem 未返回唯一性。连续选择子版本不直接适用于一般硬开关，开胞需另证完备 |
| `LeanMath/Reasoning/SelectiveScanSpectral.lean` | §3.7.4：ZOH 系数逐点 $(0,1)$、有界 Δ/A 的指数区间与谱夹层、统一上界下的齐次收缩、常数退化和单系数满射；不证明完整 SSMBlock 等价或时变输入轨迹收敛 |

### `LeanMath/Decoder/` — 阶段三·解码 / 生成（§4.1.7）

| 文件 | 内容 |
|------|------|
| `LeanMath/Decoder/ImageConditionalFlow.lean` | [§4.1.9](../math/active.md#sec-4.1.9) / C161：图像 patch 直线路径端点与逐坐标导数、有限正权重平方损失的加权均值最优/方差分解、空有效集合零均值约定；不覆盖概率条件期望、一般 DPI、CFM 收敛、ODE 误差、生成质量或接地 |
| `LeanMath/Decoder/ImageReconReduction.lean` | [DEV §2.2.16 C120](../math/dev.md#sec-2.2.16-c120)：有限标量平方误差的 `pixelMse`/`patchSumMean` 归约、\(N=LP\) 时的 \(P\) 倍值与导数关系、固定非零仿射归一化导数。只覆盖有限代数；不证真实张量布局、训练集统计代表性、最佳尺度、Adam 均衡、源信息、语义、收敛或训练收益 |
| `LeanMath/Decoder/Retraction.lean` | §4.1.7 黎曼流匹配 GPU 友好近似：retraction 公理与一阶一致、欧氏 retraction 退化特例、投影 retraction 幂等核心、低秩度量 `rank(JᵀJ) ≤ min(\|𝒱\|, d)` |

## 形式化结果 ↔ math.md 命题对照

### 1. 最大熵定理（式 (1)）

```lean
lemma entropy_le_log_card [Nonempty α] (p : α → ℝ) (hp₀ : ∀ a, 0 ≤ p a)
    (hsum : ∑ a, p a = 1) :
    entropy p ≤ Real.log (Fintype.card α)
```

即 $H(T) \le \log|\mathcal{V}^L| = L\log|\mathcal{V}|$。证明用 Jensen 不等式
（`Real.concaveOn_negMulLog` 是 `-x\log x$ 的凹性），把分布与均匀分布比较。这是 math.md
论证的**根基**：文本码率有一个与潜变量 $Z$ 无关的有限上界。

### 2. 确定性信道下 I(Z;T) = H(T)（式 (3)）

```lean
lemma condEntropy_zero_of_deterministic (g : α → β) (p : α → ℝ) :
    condEntropy (diag g p) = 0

lemma mutualInformation_eq_entropy_of_deterministic (g : α → β) (p : α → ℝ) :
    mutualInformation (diag g p) = entropy (map g p)
```

核心引理是**确定性标记不增加熵**：

```lean
lemma entropy_diag (g : α → β) (p : α → ℝ) : entropy (diag g p) = entropy p
```

即 $H(Z, g(Z)) = H(Z)$，从而 $H(T\mid Z)=0$、$I(Z;T)=H(T)$。这直接支撑"压缩来自码本
基数而非随机噪声"（式 (14) 的 DIB 论点）。

### 3. 语义/措辞码率分解（式 (15)）

```lean
lemma entropy_marginalX_eq_mutualInformation_add_condEntropyYX (p : α × β → ℝ) :
    entropy (marginalX p) = mutualInformation p + condEntropyYX p
```

即 $H(T) = I(T;Y) + H(T\mid Y)$，其中 $I(T;Y)$ 是语义码率、$H(T\mid Y)$ 是措辞码率。

### 4. 有损性的离散核心（命题 1 / 2 / 10）

命题 1（有损性）、命题 2（失真地板）、命题 10（软反馈创新存在性）的**连续版本**依赖微分熵
与率失真测度论（mathlib 暂缺），但其共同核心是同一个**离散鸽笼事实**，已在
`LeanMath/InfoTheory/Lossy.lean` 机械化：

```lean
theorem exists_collision_of_card_lt (g : α → β) (h : Fintype.card β < Fintype.card α) :
    ∃ a₁ a₂ : α, a₁ ≠ a₂ ∧ g a₁ = g a₂

theorem decoder_cannot_invert (g : α → β) (d : β → α)
    (hcol : ∃ a₁ a₂, a₁ ≠ a₂ ∧ g a₁ = g a₂) :
    ∃ a, d (g a) ≠ a

theorem non_injective_implies_feedback_nonzero (g : α → β) (E : β → α)
    (hcol : ∃ a₁ a₂, a₁ ≠ a₂ ∧ g a₁ = g a₂) :
    ∃ a, E (g a) ≠ a
```

即：码本严格小于源集 ⟹ 必有碰撞 ⟹ 任意解码/重编码 `d`/`E` 都无法同时还原碰撞点 ⟹ **存在某个源点**使软反馈创新非零。它不保证当前样本、所有样本或几乎处处非零；“恒非零/不竭/当且仅当”需要额外概率与不动点集前提。**正确方向是单向鸽笼**；反方向（非单射 ⟹ 码本更小）为假（`Bool` 上 `const false` 是反例，见「问题 5」）。

### 5. PSCO 仿射幺半群与线性递推闭式（§3.7.3）

`LeanMath/Reasoning/Affine.lean` 把 §3.7.3 的「算子可以横向量化并行扫描」落到数学根基：仿射对
$(M,u)$ 的复合律 $(\mathrm{lin}, \mathrm{trans})$ 满足

```lean
theorem comp_apply (a b : Aff K V) (x : V) : (a.comp b) x = a (b x)   -- 表示同态
theorem comp_assoc (a b c : Aff K V) : a.comp (b.comp c) = (a.comp b).comp c
theorem comp_id / id_comp : 单位元 (id, 0)
theorem iterate_eq_closedForm (M) (b) (k) (z) :
    iterate M b k z = (powL M k) z + ∑ i ∈ range k, (powL M i) b
```

`comp_apply`（复合律 = 函数复合）与 `comp_assoc`（结合律）正是 Blelloch 上下两趟扫描
能以**任意括号顺序**算出同一前缀的保证；`iterate_eq_closedForm` 是文档式 (1129)
降幂闭式的升幂等价形式。`LeanMath/Reasoning/Contractive.lean` 进一步补上「收缩映射的复合仍是收缩」与
Neumann 级数代数身份，作为 §3.7.1 DEQ 式 (34) 的代数核心。

### 6. 算子幺半群与命题 11 二分（§3.9）

纯 Lean（不依赖 mathlib）的 `LeanMath/Reasoning/Semigroup.lean` 把命题 11 的「重建 vs 生成」二分
写成可判定式：

```lean
def isReconstruction (f : Op Z) : Prop := f = idOp
def isGeneration    (f : Op Z) : Prop := f ≠ idOp

theorem generation_iff_not_reconstruction (f) : isGeneration f ↔ ¬ isReconstruction f
theorem generation_iff_moves_some_point (f) : isGeneration f ↔ ∃ z, f z ≠ z
```

即「生成 ⟺ 非恒等 ⟺ 移动了某个点」，与 §3.9 式 (29)「重建 = D(id(Z))、生成 = D(Ψ(Z,ω))、
Ψ≠id」严格对应；`LeanMath/Reasoning/FixedPoint.lean` 则证明「结论状态 = 变换链的不动点」及
读模式（改分量为零）退化为恒等的两个基本断言。

### 7. §4.1.7 黎曼流匹配的 GPU 友好近似（retraction-based）

`LeanMath/Decoder/Retraction.lean` 把 §4.1.7 的数学核心机械化（把切空间/环境空间统一抽象为同一赋范向量
空间 `E`，即环境坐标下的展开）：

```lean
structure Retraction (E) where
  base : E
  toFun : E → E
  map_zero : toFun 0 = base                       -- R_z(0) = z
  fderiv_id : HasFDerivAt toFun (.id ℝ E) 0        -- dR_z(0) = id

theorem Retraction.first_order_consistency (R : Retraction E) :
    (fun v => R v - R.base - v) =o[𝓝 0] fun v => v   -- R(v) = z + v + o(‖v‖)

theorem rank_pullbackMetric_le_min (J : Matrix m n ℝ) :
    (Jᵀ * J).rank ≤ min (Fintype.card m) (Fintype.card n)  -- rank(G) ≤ min(|𝒱|, d)
```

四条结论：

1. **retraction 公理**：`R_z(0)=z` 与 `dR_z(0)=id` 作为 `Retraction` 结构的两字段，与 §4.1.7
   的 `R_z(0)=z`、`(d/dt)R_z(tv)|_{t=0}=v` 对应；
2. **一阶一致**（`first_order_consistency`）：Fréchet 可微 + `dR(0)=id` 直接给出
   `R(v)=z+v+o(‖v‖)`——这是 §4.1.7 `exp_z(v)=R_z(v)+O(‖v‖²)` 去掉二阶余项的一阶部分；
3. **欧氏 FM 是退化特例**（`euclideanRetraction`）：`R_z(v)=z+v` 满足两条公理；且
   `projectionRetraction_id_eq_euclidean` 证明投影 retraction 在 `π=id` 时退化为它；
4. **低秩度量**（`rank_pullbackMetric_*`）：`rank(JᵀJ)=rank(J)≤min(|𝒱|,d)`（引用 mathlib
   `Matrix.rank_transpose_mul_self` 与 `rank_le_card_height/width`），是 §4.1.7 梯度 3 与
   §4.2(a)「可区分维度至多 min(|𝒱|,d)」的精确线性代数形式；
5. **线性投影的代数性质**（`linearProjectionRetraction_fderiv` / `linearProjection_idOnImage`
   / `linearProjectionRetraction_eq_euclidean_of_id`）：任意连续线性 `P` 下，`R_z(v)=z+P_zv`
   的导数为 `P`，幂等 `P` 在自身像上恒等，`P=id` 时退化为欧氏映射。只有进一步证明
   `P=J_D^+J_D`、`im P=T_zM=im J_Dᵀ` 并把速度限制到该子空间，才能称为真实切空间上的
   一阶 retraction；这些桥接未形式化。

任意幂等 π 的 `projectionRetraction_lands_on_manifold` 只证明 `π(R_zv)=R_zv`，即落在 π 的
不动点集；并未证明该集合等于真实可解码流形，也未归纳证明多步轨迹或“全程可解码”。
真流形、exp/log、测地线 ODE 与光滑投影的 `fderiv_id` 公理仍未展开。

### 8. CARO 替代结构：门控结合扫描（§2.9）

`LeanMath/Encoder/AssociativeMemory.lean`（命名空间 `AssocMem`）形式化了 §2.9 提出的 CARO
（Context-addressed Associative-scan Reasoning Operator）——把「按 ρ 丢/留 → 落入 Z → 在 Z
中对齐并推理」折叠为**单一仿射结合扫描态**。在任意域 `K`、任意 `K`-模 `V`、任意双线性型
`B : V →ₗ (V →ₗ K)` 下机械化以下断言（全部无 `sorry` / 无新增公理，`lake build` 通过）：

| 断言 | 定理 | math.md |
|------|------|---------|
| 状态更新 `S ↦ a•S + g•outer(k,v)` 是 `PSCO.Aff` 仿射映射 ⇒ 复用 `LeanMath/Reasoning/Affine.lean` 结合幺半群 ⇒ 前缀扫描合法 | `update_is_affine` | §2.9.1 / §3.7.3 |
| 读出恒等式 `S_T·q = Σ_{i<T} (Π_{j=i+1}^{T-1} a_j)·g_i·B(k_i,q)·v_i`（内容可寻址长程检索，线性状态实现） | `stateFrom_readout` | (CARO-1) |
| 推论：预测值 `S_t·k_t` = 历史按 `B(k_i,k_t)` 加权和 | `prediction_is_content_sum` | (CARO-1) |
| 残差 `ρ = ‖v − S_{t-1}·k_t‖`；`ρ=0 ⟺ v_t 被历史精确重建 ⟺ 冗余` | `residual_zero_iff_reconstructed` | (CARO-2) |
| 不动点 `S*=(1−a)⁻¹·b` 验证 + 误差恒等式 `S⁽ⁿ⁾−S* = aⁿ·(S⁰−S*)` + `aⁿ→0`（`a∈[0,1)`） | `fixedPoint_is_fixed` / `iterAff_error` / `real_pow_tendsto_zero` | (CARO-3)(CARO-4) |
| 反塌缩：`b₁≠b₂ ⇒ 不动点不同`（输入依赖，不坍缩到单一状态） | `no_collapse` | §2.9.5 契约 2 |

关键：`stateFrom_readout` 的归纳证明显示，**常数大小的线性状态 `S`** 即可实现对整个历史的
**精确**内容寻址聚合——这是 CARO 在 `O(n)` 时间内维持 Transformer 内容可寻址性、同时
超越 Mamba（递推无查询内容选择）的代数根基。详见 math.md §2.9。未形式化的部分（复杂度、
softmax 核近似、「超越 Mamba」经验断言）见「问题 10」。

### 9. Looped Encoder 替代结构：把 $E$ 主干→$Z$ 折叠为权重共享循环（§2.10）

`LeanMath/Encoder/LoopedEncoder.lean`（命名空间 `LoopedEncoder`）形式化了 §2.10 提出的回环编码器——把
§2.2 的 $N$ 层前馈主干 $B_N\circ\cdots\circ B_1$ 折叠为单层 $B_\theta$ 迭代 $T$ 次的内部循环
（MR-Loop 输入注入形式 $h^{(t)}=B_\theta(h^{(t-1)}+e)$）。在任意域 `K`、任意 `K`-模 `V`、任意
赋范空间上机械化以下断言（全部无 `sorry` / 无新增公理，`lake build` 通过）：

| 断言 | 定理 | math.md |
|------|------|---------|
| 回环 $f^{\circ T}$ = 同深度前馈（所有层绑定为 $f$）⇒ 函数族包含（容量代价的精确表述） | `looped_eq_feedforward_tied` / `looped_realized_by_feedforward` | (LE-8)(LE-9) |
| 参数计数：同有效深度下回环 $\le$ 前馈；$N\ge2,p>0$ 时严格省（$\div N$） | `loop_uses_no_more_params` / `loop_uses_fewer_params` | §2.10.3 |
| 仿射迭代误差恒等式（线性推广 `AssocMem.iterAff_error`）：$h^{(t)}-h^*=M^t(h^{(0)}-h^*)$ | `affine_iter_error` / `mrLoop_error` | (LE-5) |
| 反输入塌缩：$M$ 单射 $\Rightarrow e_1\neq e_2\Rightarrow$ 不动点不同（输入注入守住反塌缩契约） | `mrLoop_no_input_collapse` | §2.10.2 / 契约 2 |
| 梯度衰减：$\|M^n v\|\le\|M\|^n\|v\|\le K^n\|v\|$（权重共享的优化代价，仅依赖 `le_opNorm`） | `gradient_decay` / `gradient_decay_with_K` | (LE-7) |
| 留存轨迹长度 $=T+1$；朴素激活显存 $=O(T)$ 且无界（故非 $O(1)$，线性 vs 常数对比严格） | `length_trajectory` / `baseline_memory_isBigO_T` / `baseline_memory_unbounded` | §2.10.3 |
| 检查点 / DEQ 计数直接定义为 1，故 $O(1)$；不是实际显存算法验证 | `checkpoint_memory_isBigO_one` / `deq_memory_isBigO_one` | §2.10.3 |
| 求值计数定义为 $T$ / $2T$，故 $O(T)$；不是真实 FLOPs | `eval_isBigO_T` / `checkpoint_eval_isBigO_T` | §2.10.3 |
| 相同 $(f,h_0,T)$ 给出相同轨迹；未形式化检查点重建算法 | `trajectory_determined` | §2.10.3 |
| $\|M\|<1$ 时迭代态按范数 $\to$ 不动点 $fp$（DEQ 极限只需留存 $fp$，$O(1)$ 激活的根因） | `mrLoop_tendsTo_fixedPoint` | §2.10.2 / §2.10.3 |

关键：MR-Loop 的线性骨架 $h\mapsto Mh+Me$ 与 §3.7.3 PSCO / §2.9 CARO 是**同一个仿射不动点迭代**
（`LeanMath/Reasoning/Affine.lean` 幺半群），故收敛性（$\rho(M)<1$ 时 $h^{(t)}\to h^*=(I-M)^{-1}Me$）直接复用
`Contractive.contraction_comp`（复合仍收缩）与 `AssocMem.real_pow_tendsto_zero`（对角/标量
$a^n\to0$）。本文件补的是**表达力包含**（LE-8）、**参数计数**、**反输入塌缩**、**梯度衰减**，
以及抽象计数函数的渐近阶——用 `IsBigO` 证明朴素计数 $=O(T)$、直接定义为 1 的检查点/DEQ 计数
$=O(1)$、求值计数 $=O(T)$，并证明朴素计数无界；这些不是实际显存/FLOPs 或检查点重建算法的验证。
`trajectory_determined` 只证相同 $(f,h_0,T)$ 给出相同轨迹。DEQ 极限态按范数收敛到不动点（`mrLoop_tendsTo_fixedPoint`
拼 `mrLoop_error` + `gradient_decay` + `AssocMem.real_pow_tendsto_zero`，`squeeze_zero`）。
详见 math.md §2.10。仍未形式化的部分（常数因子 / 墙钟 / 访存 / 非线性表达力等）见「问题 11」。

### 10. Looped Z-Reasoner 替代结构：把 Z 内计算折叠为内部回环（§3.10）

`LeanMath/Reasoning/LoopedZReasoner.lean`（命名空间 `LoopedZReasoner`）形式化了 §3.10 提出的 Looped
Z-Reasoner——把 §3.5 / §3.7 中 Z 内的 N 步算子复合 $\Psi^{(N)}$ 与解码端 N 步 Euler 流折叠为
**单一权重共享算子 $\Psi_\theta$ 在 Z 上迭代到不动点** 的内部回环，$h$ 跨步自推断（状态依赖）。
与 §2.10 Looped Encoder 的关键区别：§2.10 循环「输入 → Z」的编码器块，本节循环「Z → Z」的
推理算子 $\Psi_h$，故多出两个独有代价——收缩约束（`expanding_diverges`）与状态依赖破坏
不动点（DEQ 失效）。在任意域 `K`、任意 `K`-模 `V`、任意赋范空间上机械化以下断言（全部无
`sorry` / 无新增公理，`lake build` 通过）：

| 断言 | 定理 | math.md |
|------|------|---------|
| 表达力三层包含：全绑定 $f^{\circ T}\subseteq$ 状态依赖回环 $\subseteq$ 全独立前馈 | `tied_is_sdl` / `sdl_realized_by_feedforward` | (LZR-6) / §3.10.5 |
| 参数计数：回环 $p_\Psi+p_h\le Np_\Psi$（$p_h\le(N-1)p_\Psi$）；$N\ge2$ 时严格省 | `param_loop_le_free` / `param_loop_lt_free` | §3.10.3 |
| 反算子塌缩（模式分离）：固定 $M$ 下 $b_1\neq b_2\Rightarrow$ 不动点不同（任意线性 $M$，无需收缩） | `fixedPoint_diff_b_diff_fp` | §3.10.2 |
| Neumann 级数极限 $|a|<1\Rightarrow\sum_{i<k}a^i\to(1-a)^{-1}$（BPTT 截断 vs DEQ 完整逆，式 34） | `geometric_series_limit` | (LZR-5) / §3.10.4 / §4.1.5 |
| 收缩约束代价：$K>1$ 时膨胀算子 $x\mapsto Kx$ 从 $x_0\neq0$ 迭代 $\|K^n x_0\|\to\infty$（不动点不可达） | `expanding_diverges` | §3.10.4 |
| 串行深度：扫描 `scanDepth(2T)=scanDepth(T)+1`（对数）vs 展开 `unrolledDepth(2T)=2·unrolledDepth(T)`（线性）；`scanDepth\le unrolledDepth` 且 $=O(\cdot)$ | `scanDepth_double` / `scanDepth_le_unrolled` / `scanDepth_isBigO_unrolled` | §3.10.3 |
| DEQ 极限：$\|M\|<1$ 时从任意初值 $Z_{\text{in}}$ 迭代 $\to$ 不动点（推广 §2.10，初值任意） | `reasoner_tendsTo_fixedPoint` | §3.10.2 |

关键：线性化骨架（固定模式 $h$ 收敛处）$z\mapsto Mz+b$ 与 §3.7.3 PSCO / §2.9 CARO / §2.10 MR-Loop
是**同一个仿射不动点迭代**（`LeanMath/Reasoning/Affine.lean` 幺半群），故收敛性直接复用 `Contractive` /
`AssociativeMemory` / `LoopedEncoder` 既有结论；本节新增的机械化核心是**表达力三层包含**
（状态依赖介于全绑定与全独立之间）、**参数计数**、**反算子塌缩（模式分离）**、**Neumann 级数
极限**（BPTT vs DEQ）、**收缩约束代价**（膨胀发散划定算法类边界）、以及本节独有的**串行深度
big-O 对比**（并行扫描把关键路径从 $O(N)$ 降到 $O(\log T)$，编码器回环无此收益）。详见
math.md §3.10。仍未形式化的部分见「问题 12」。

### 11. §2.6 token 层 ρ 残差压缩与自适应码率控制（率失真的拉格朗日对偶上升）

`LeanMath/Encoder/RhoCompress.lean`（命名空间 `RhoCompress`）形式化了 §2.6 式 (665) 的数学核心——
token 层按冗余度 $\rho=\|v-Mk\|^2$ 丢/留、比特门控 $b_t$、平均码率 $R=\frac1{BL}\sum_t b_t$，
以及「把 $\lambda$（`rho_rate_weight`）当作拉格朗日对偶乘子、在线自调到命中目标码率 $R^*$」
的合法性根基。在实内积空间 $F$ 与任意决策集 $X$ 上机械化以下断言（全部无 `sorry` / 无新增公理，
`lake build` 通过，纯代数/实内积，不依赖测度论）：

| 断言 | 定理 | math.md |
|------|------|---------|
| $\rho=\|v-p\|^2\ge 0$（冗余度恒非负） | `rho_nonneg` | §2.6 残差几何 |
| $\rho=0\Leftrightarrow v=p$（残差为零 ⇔ token 被精确重建 ⇔ 可压） | `rho_zero_iff` | 式 (665) keep 判据 |
| 预测与残差正交时 $\|v\|^2=\|p\|^2+\rho$（能量分解：被吸收能量 + 新奇能量） | `rho_pythagorean` | §2.6 正交性原理 |
| $z\uparrow\Rightarrow$ keep 更难满足（$z$ 是有效压缩强度旋钮） | `keep_antitone_in_z` | 式 (665) keep / 标定 $z$ |
| $b_t$ 关于 $\rho$ 单调不减（记忆吸收冗余 ⇒ $\rho\downarrow\Rightarrow b\downarrow$） | `b_monotone_in_rho` | 式 (665) $b_t$ |
| 平均码率 $R=\mathrm{mean}\,b$ 关于每个 $\rho_t$ 单调不减（梯度方向指向省比特） | `meanRate_monotone_in_rho` | 码率正则 $R+\lambda D$ |
| **KKT 充分性**：$x^*$ 极小化 $L(\cdot,\lambda^*)\wedge\lambda^*\ge0\wedge$ 可行 $\wedge$ 互补松弛 $\Rightarrow$ $x^*$ 是 $\min\{D:R\le R^*\}$ 最优解 | `kkt_sufficient` | 自适应 $\lambda$ 根基 |
| **对偶超梯度**：$(R(x_\lambda)-R^*)$ 是凹对偶 $q(\lambda)=\min_x L(x,\lambda)$ 的超梯度 | `dual_supergradient` | 投影超梯度上升方向 |
| 鞍点 $\Rightarrow$ KKT $\Rightarrow$ 原始最优（$L$ 的鞍点恰是约束问题的解） | `saddle_implies_kkt` / `saddle_implies_primal_optimal` | 鞍点刻画 |
| 投影更新 $\lambda\leftarrow\max(0,\lambda+\eta(R-R^*))$ 的不动点 $\Rightarrow$ 互补松弛（约束紧或 $\lambda=0$） | `update_fixedpoint_implies_cs` | 自适应 $\lambda$ 不动点 = KKT |

关键：`kkt_sufficient` 与 `update_fixedpoint_implies_cs` 合起来给出「让 $\lambda$ 按投影超梯度上升
自调、其稳定点恰好命中 KKT 条件 ⇒ 率失真最优」的完整代数闭环；`b_monotone_in_rho` /
`meanRate_monotone_in_rho` 保证码率正则的梯度方向确实指向「记忆吸收冗余则省比特」（$\rho\downarrow
\Rightarrow R\downarrow$），是「梯度信号正确」的根基。与 `LeanMath/Encoder/AssociativeMemory.lean` 的关系：后者在
任意域/模上已证 $\rho=0\Leftrightarrow$ 被历史重建（`residual_zero_iff_reconstructed`），本文件在
$\mathbb R$ 内积空间补充 $\rho$ 的**几何**与**率失真优化 / 自适应 $\lambda$** 的代数核心，二者不重叠。
详见 math.md §2.6 新增小节「自适应码率控制：$\lambda$ 的拉格朗日对偶上升」。仍未形式化的部分
（投影超梯度上升的收敛速率、$\eta$ 的选择、批内滑动均值的稳定性）见「问题 13」。

### 12. §3.4.2 平稳性门控的多阶段课程：目标漂移 ⟹ 最优解不收敛 ⟹ 阶段适定性链

`LeanMath/Reasoning/Curriculum.lean`（命名空间 `Curriculum`）形式化了 math.md §3.4.2 重写后的多阶段训练课程的数学根基——一条统一的初等引理「回归目标漂移 ⟹ 最优解漂移 ⟹ 不收敛」，并实例化到当前架构里三个依赖上游表征平稳的目标（$\Psi$ 改端、Flow、$\rho$ 记忆），给出阶段排序的适定性链。在实数域上机械化（`lake build` 通过、无 `sorry` / 无新增公理；import Mathlib 用 abs / Cauchy，不依赖测度论）：

| 断言 | 定理 | math.md |
|------|------|---------|
| 引理 1：仿射回归最优解 $\theta^*(y)=y/x$ 追踪目标，$\|\theta^*(y_2)-\theta^*(y_1)\|=\|y_2-y_1\|/\|x\|$ | `minimizer_tracks_target` / `minimizer_tracks_target_abs` | §3.4.2 引理 1 |
| 漂移下界：$\|y_2-y_1\|\ge\delta\Rightarrow\|\theta^*(y_2)-\theta^*(y_1)\|\ge\delta/\|x\|$ | `minimizer_drift_lower_bound` | §3.4.2 |
| 步间差恒 $\ge\varepsilon>0$ 的序列非 Cauchy | `not_cauchy_of_step_ge_eps` | §3.4.2 |
| 定理 1：目标持续漂移 ⟹ 最优解序列非 Cauchy（不收敛） | `minimizer_not_cauchy_of_target_drifts` | §3.4.2 定理 1 |
| $\Psi$ 改端最优偏移 $b^*=z_{\text{tgt}}-az$ 漂移 $=z_{\text{tgt}}$ 漂移 | `psi_change_side_tracks_target` / `psi_change_not_cauchy_of_target_drifts` | §3.4.2 $\Psi$ 实例化 |
| Flow 目标 $z_1-z_0$ 漂移 $=z_1$ 漂移 | `flow_target_tracks_encoder` / `flow_target_drifts_of_encoder_drifts` | §3.4.2 Flow 实例化 |
| $\rho$ 记忆 $M^*=v/k$ 追踪特征 $v$（仅代数追踪；原 `..._requires_stationary_input` 为 `True` 占位，已删除，不能证明收敛） | `rho_memory_tracks_feature` | §3.4.2 $\rho$ 历史实例（实现已移除） |
| 定理 5（仅相邻阶段）：上游漂移 ≥δ 且下游等距追踪 ⟹ 下游最优解非 Cauchy；四阶段链和“所有下游”未证 | `stage_chain_well_posedness` / `psi_change_noncauchy_under_target_drift`（旧名 `four_stage_chain...` 仅为 Ψ 单阶段兼容别名） | §3.4.2 定理 5 |

关键：定理 1 给出「固定系数的回归目标持续逐步漂移时，确定性最优解序列非 Cauchy」的统一判据；$\Psi$/Flow/$\rho$ 的代数追踪分别成立，但 Flow 与 $\rho$ 的完整收敛/非 Cauchy 结论并未全部证明；定理 5 只是一对相邻阶段在等距追踪下的抽象，不是完整 S1→S2→S3→S4 链，也不足以单独推出课程顺序的普遍必要性。仍未形式化的部分（完整四阶段链、移动目标收敛、$\varepsilon$ 阈值与滑窗、梯度方差、统计估计误差、阶段比例、门控等价性、共享主干 lr 比例）见「问题 14」。

### 13. 防塌缩机制的冗余性分析（§2.2.4 / §2.2.8）

`LeanMath/AntiCollapse/SecondOrder/AntiCollapseRedundancy.lean`（命名空间 `AntiCollapseRedundancy`）形式化验证当前实装的若干**二阶**防塌缩损失（方差 `varianceLoss`、高斯 `gaussLoss`、协方差 `covarianceLoss`）之间的**蕴含（冗余）关系**，回答「某个机制是否可由另一个推导/隐含，从而可以简略」。在有限 batch、纯 $\mathbb R$ 代数下证明（不依赖测度论，与 `LeanMath/AntiCollapse/SecondOrder/EBReg.lean` 风格一致；`lake build` 通过、无 `sorry`/`axiom`）：

| 断言 | 定理 | math.md |
|------|------|---------|
| 链 1：gauss=0 ⟹ var=0（同空间，聚合损失版）；gauss 严格强于 var | `gaussLoss_zero_implies_varianceLoss_zero` | §2.2.8 冗余性分析 |
| 单维零集：var=0 ⟺ σ≥1；gauss=0 ⟺ σ=1（σ≥0） | `varPenalty_sqrt_zero_iff` / `gaussPenalty_sqrt_zero_iff` | §2.2.4(b)(b′) |
| 等价：gauss=0 ∧ cov=0 ⟺ C=I（各向同性协方差），且 ⟹ var=0 | `gauss_cov_zero_iff_isotropic` / `isotropic_implies_all_zero` / `isotropic_implies_var_zero` | §2.2.4(b)(b′)(c) |
| 链 2：score_anchor 目标 $\mathcal N(0,I)$ 协方差为 I ⟹ 同空间 var/gauss/cov 全归零（score_anchor 收敛后蕴含全部二阶正则） | `score_anchor_target_subsumes_second_order` | §2.2.8 / §2.2.9 |
| 不可过度简化：var ⇏ gauss（witness σ=2：var=0、gauss≠0） | `var_not_imply_gauss_witness` | §2.2.8 |
| 不可过度简化：gauss ⇏ cov（witness C=[[1,1],[1,1]]）；cov ⇏ gauss/var（witness 常数塌缩 C=0） | `gauss_not_imply_cov_witness` / `cov_not_imply_gauss_witness` | §2.2.8 |

关键：两条蕴含链只给出**理想总体协方差模型下的零集关系**——`align_var` 被 gauss 的零集包含，gauss（管对角）与 cov（管非对角）不能由单独一方的零集替代。它们不是当前 $n/(n-1)+\varepsilon I$ 实现的完整等价证明，也不证明优化冗余。后续谱势可在**联合零集**上统一 gauss+cov，但 $\rho'(0)\ne0$ 不等于 $dL/dX\ne0$：精确常数批上 $dC/dt=0$ 已由 `covMatrix_constant_path_hasDerivAt_zero` 证明。深度塌缩恢复仍需真实 $X$/编码器梯度分析和训练验证；math.md §2.2.10.7 已撤回“逃逸能力等价”的过强表述。

### 14. 离散算子：Z 空间的算子是否支持离散变换（§3.15）

`LeanMath/Reasoning/DiscreteOperator.lean`（命名空间 `DiscreteOperator`，`import Mathlib`）形式化回答「连续 $Z$ 上的算子是否允许离散变换」。核心是先**消歧**：「离散算子」掩盖三种对象，只有量化 $Z$ **值空间**的那一种被框架硬约束禁止；离散落在控制 / 路由结构上则完全兼容。`lake build` 通过、无 `sorry`/`axiom`：

| 断言 | 定理 | math.md |
|------|------|---------|
| 定理 A：无限 $Z$ 上有限像算子必非单射（Kind 1 瓶颈 = 量化，命题 1 的算子内推广） | `finite_image_noninjective_of_infinite` | §3.15.2 |
| 定理 B：有限模式开关复合封闭 + 含恒等 ⇒ 构成 $\Omega$ 子幺半群 | `comp_apply` / `comp_finite` / `idOp_finite` | §3.15.3 |
| 定理 C：分支单射 ⇒ 开关胞内不碰撞（不引入量化瓶颈） | `injective_on_cells` | §3.15.3 |
| 定理 D：有限个连续映射的软加权和仍连续（Kind 3 留在连续 / 收缩体制） | `soft_mixture_continuous` | §3.15.4 |
| 定理 E：Lipschitz（含收缩）必连续 ⇒ 硬开关不连续 ⇒ 非 Lipschitz ⇒ 非全局收缩 | `lipschitz_implies_continuous` / `discontinuous_not_lipschitz` | §3.15.5 |
| 见证：`hardSwitch` 像无限（非瓶颈）但在 0 处不连续（Kind 2 活例子） | `hardSwitch_not_finite_image` / `hardSwitch_not_continuous` | §3.15.3 |

关键结论（见 math.md §3.15）：$Z$ 空间算子**支持**离散变换，前提是「离散」落在算子的控制 / 选择结构（选哪个连续分支）而非 $Z$ 值空间。量化 $Z$ 到有限码本（Kind 1）正是被 AGENTS「$Z$ 不引入语义量化瓶颈」禁止的对象（定理 A，命题 1 的算子内推广）；模式开关（Kind 2）不连续但像连续、胞内单射、复合成子幺半群（定理 B/C）；软松弛（Kind 3）保连续、可训练、保持收缩（定理 D）。硬开关破坏全局 Lipschitz ⇒ 全局 Banach 不动点不直接适用（定理 E），只在胞内成立收缩不动点（prose 声明，未形式化，见问题 15）。

### 15. 时间分层与隐式时间轴（§3.11–§3.14）

`LeanMath/Reasoning/TemporalHierarchy.lean`（命名空间 `TemporalHierarchy`，`import LeanMath.Reasoning.Affine`）形式化了 math.md §3.11–§3.14 的时间分层、隐式时间轴、Z-Slow-Fast 保护与 ZHierarchy 逐维软门控的代数核心。纯代数 / 实数，不依赖测度论（`lake build` 通过、无 `sorry` / 无新增公理）：

| 断言 | 定理 | math.md |
|------|------|---------|
| 慢/快谱分离：持久性 $a^k$ 随 $a$ 单调；快特征 $a\in[0,1)$ 衰减到 $0$；快慢比 $(a/b)^k\to0$（长 horizon 下慢分量主导，「留慢丢快」非启发式） | `persistence_mono` / `fast_decay` / `fast_slow_ratio` | §3.11 Q1 |
| 跨步 = 算子幂（加法性）：$M^{a+b}=M^a\circ M^b$；跨步复合仍仿射 | `powL_add` / `pow_mul_stride` | §3.11 Q2 |
| 跨步保收缩：Lipschitz $K<1$ 的 $n$ 次迭代仍严格收缩（常数 $K^n<1$），每层不动点收敛由基层继承 | `lipschitz_iterate` / `iterate_still_contracting` | §3.11 Q2 |
| 不动点跨步不变性：基层不动点是任意跨步层的不动点 | `fixedPoint_stride_invariant` | §3.11.4 |
| 最优 stride：残差随 horizon 单调、粗化迭代数单调 | `residual_horizon_mono` / `coarse_iterations_mono` / `rate_mono_stride` | §3.11.5 |
| 序列输入注入递推闭式：$Z^{(t+1)}=MZ^{(t)}+x_t$ 的降幂闭式（时间轴折进算子幂，不新增维度，与 $Z$ 同维可直接对齐） | `iterateSeq_eq_closedForm` | §3.12 |
| 慢特征保护 / 快特征自反馈：慢分量跨层保留、快慢差距随层扩大、反馈修正随层衰减、反馈不破坏慢特征 | `slow_retention_lifted` / `slow_fast_gap_widened` / `feedback_correction_decays` / `feedback_spares_slow` | §3.13 |
| ZHierarchy 逐维软门控：门控的逐点/复合/零维/单调性 + 保收缩 + 保谱夹层（上 / 下界） | `diagGate_pointwise` / `diagGate_comp` / `diagGate_mono` / `soft_gate_preserves_contraction` / `gate_preserves_upper_bound` / `gate_preserves_lower_bound` | §3.14 |

关键：时间分层 = 同一收缩关联扫描的**跨步前缀选择**（零额外算子）；隐式时间轴 = **序列输入注入递推**，时间折进算子幂与卷积、不新增维度，与现有 $Z$ 空间同维可直接对齐，算子运算通过 PSCO 关联扫描实现（$O(\log T)$ 并行深度）；ZHierarchy 逐维软门控在 GPU 并行下同时保持收缩与谱夹层。详见 math.md §3.11–§3.14。

### 16. JEPA 防塌缩策略与架构兼容性（§2.2.1 / §2.2.4 / §2.2.6 / §2.2.7）

`LeanMath/AntiCollapse/SecondOrder/JEPAAntiCollapse.lean`（命名空间分 `Anchor` / `Distribution` / `BlockMask` / `DINO`，`import LeanMath.AntiCollapse.SecondOrder.AntiCollapse`）形式化验证四条来自 JEPA 论文的防塌缩策略与本架构的兼容性，每条给出一条核心数学命题（`lake build` 通过、无 `sorry` / 无新增公理）：

| 断言 | 定理 | math.md |
|------|------|---------|
| EMA 唯一不动点 = 目标值：目标塌缩为常数 $c$ ⟹ 教师唯一不动点是 $c$（$\mu\neq1$） | `ema_fixedPoint_unique` | §2.2.4 / §3.4 |
| 冻结锚点（$\mu=1$）不漂移：$f_t=f_0$，切断「在线塌缩→目标跟塌缩→锚点失守」连锁 | `frozen_step_is_identity` / `frozen_anchor_stationary` | §2.2.4(d) |
| EMA 迭代闭式 | `ema_iterate_closedForm` | §2.2.4 |
| 高斯正则 $(\sigma^2-1)^2$ 零集 $=\{\sigma=1\}$，严格强于 VICReg 方差 hinge（零集 $\{\sigma\ge1\}$），且连续（不引入量化） | `gaussPenalty_eq_zero_iff` / `gauss_strictly_stronger` / `gaussPenalty_continuous` | §2.2.4(b′) |
| 块掩码：连续块内部两侧皆掩、无抄捷径；孤立掩码有抄捷径 | `block_interior_no_shortcut` / `singleton_has_shortcut` | §2.2.1 |
| DINO centering：居中是平移，保留所有相对差异、映常数为 $0$ | `centered_preserves_differences` / `centered_constant_is_zero` | §2.2.6 |
| DINOv3 Gram-anchoring：塌缩 Gram = 全 $1$ ⟹ 损失 $>0$ 推开塌缩 | `collapsed_gram_is_ones` / `gram_anchor_excludes_collapse` | §2.2.7 |

### 17. 反塌缩方差正则基础（§2.2.4(a)）

`LeanMath/AntiCollapse/SecondOrder/AntiCollapse.lean`（命名空间 `AntiCollapse`）形式化 math.md §2.2.4(b) 式 (36) 的 VICReg 方差项，验证其排除 BYOL 余弦塌缩退化解（`lake build` 通过、无 `sorry` / 无新增公理）：

| 断言 | 定理 | math.md |
|------|------|---------|
| 方差惩罚 $\mathrm{relu}(1-\sigma)$ 非负 | `varPenalty_nonneg` | §2.2.4(b) |
| 零损失集 $\iff \sigma\ge1$（「$\sigma_j\ge1$ 即达标」契约） | `varPenalty_eq_zero_iff` | §2.2.4(b) |
| 常数塌缩（$\sigma=0$）惩罚 $=1>0$ ⟹ 塌缩不是零损失极小点 | `varPenalty_collapse` / `collapse_not_zero_loss` | §2.2.4 塌缩 bug |
| 常数样本的标准差 $=0$ | `constant_std_zero` | §2.2.4 |

关键：BYOL 余弦对齐损失在常数塌缩解处为 $0$，VICReg 方差正则在该处严格为正，故 $\lambda_{\mathrm{var}}>0$ 时常数塌缩不可能是零损失极小点——这是 §2.2 防塌缩契约的代数根基。

### 18. EBReg 速度–分数对偶（§2.2.9 / §4.1）

`LeanMath/AntiCollapse/SecondOrder/EBReg.lean`（命名空间 `EBReg`）形式化 EBReg 反塌缩与本架构 Flow 速度场统一的数学根基——**速度–分数对偶**（`lake build` 通过、无 `sorry` / 无新增公理）：

| 断言 | 定理 | math.md |
|------|------|---------|
| OT 直线路径下速度–分数对偶：$(1-t)\,s=t\,u-z_t$（两边 $=-z_0$） | `velocity_score_duality` / `velocity_score_duality_lhs` / `velocity_score_duality_rhs` | §2.2.9 改进 1 |
| 训练好的 Flow 速度场可仿射解析出 score（零额外参数）；score 也可从速度恢复 | `velocity_from_score` / `score_from_velocity` | §4.1 Flow |
| 高斯 score 锚 $\mathcal N(0,I)$：$s=-z$ 处归零；塌缩 score（$s=0$）非原点处 $>0$（天然有界：塌缩时 $-s$ 推开样本、膨胀时 $z(1-1/c)$ 拉回） | `gauss_score_anchor_zero` / `collapse_score_anchor_pos_of_ne_zero` | §2.2.9 EBReg |
| 均匀性两两距离：常数 ⟹ 距离 $=0$；存在不同样本 ⟹ 距离 $>0$ | `constant_implies_zero_dist` / `distinct_pair_implies_pos_dist` | §2.2.9 |

关键：速度–分数对偶意味着同一 OT 插值分布的 Flow 速度场与 score 场仿射等价，可共享 `VelocityField` 主干 + 双头（速度头 + score 头）。但该结论不覆盖独立高斯平滑 DSM 的原始 \(\sigma\)；C1 `ot_condScore_ne_gaussSmoothScore_witness` 给出二者不等的有限反例，因此 `time_embed` 与 `sigma_embed` 已最小解耦，主干仍共享，详见 [DEV §2.2.14.23](../math/dev.md#sec-2.2.14.23)。

### 19. IConE instance anchor 多样性（§2.2.9）

`LeanMath/AntiCollapse/SecondOrder/IConE.lean`（命名空间 `IConE`）形式化 IConE 的 anchor 多样性与「退化为无参数均匀性」的显存论据（`lake build` 通过、无 `sorry` / 无新增公理）：

| 断言 | 定理 | math.md |
|------|------|---------|
| anchor 表塌缩 ⟹ 多样性距离平方和 $=0$ | `collapsed_implies_zero_diversity` | §2.2.9 |
| 存在一对不同实例 ⟹ 多样性距离平方和 $>0$（多样性惩罚排除塌缩） | `distinct_anchor_implies_pos_diversity` | §2.2.9 |
| instance anchor 表参数 $n\cdot d$ 严格大于无参数均匀性的 $O(1)$（退化的显存论据） | `anchor_table_params_gt_uniformity` | §2.2.9 |

关键：本架构取 IConE 的数学本质（超球面均匀性排斥）退化为无参数均匀性损失，复用已有冻结锚点作锚，不引入 $O(N\times d)$ 的新参数表（ImageNet 级约 10 亿参数，3B 档显存不现实）。

### 20. 全协方差度量升级（§2.2.9）

`LeanMath/AntiCollapse/SecondOrder/CovarianceReg.lean`（命名空间 `CovarianceReg`）形式化两种全协方差度量的核心代数性质——把「非对角元约束」升级为「谱约束」，直接推动 batch 统计的 $d\times d$ 协方差矩阵 $\Sigma\to I$（`lake build` 通过、无 `sorry` / 无新增公理）：

| 断言 | 定理 | math.md |
|------|------|---------|
| Bures–Wasserstein 惩罚 $d_B(\Sigma,I)^2=\sum_i(\sqrt{\lambda_i}-1)^2$ 非负 / 零 $\iff\Sigma=I$ / 塌缩 $(\lambda_i=0)$ 时惩罚值 $\ge1$；**不声称梯度有界**，$\sqrt\lambda$ 在 0 处不可微且 $\lambda\to0^+$ 时导数无界 | `bures_penalty_nonneg` / `bures_penalty_zero_iff_identity` / `bures_penalty_collapse` | §2.2.9 |
| 理想 log-det 惩罚 $-\log\det\Sigma=-\sum_i\log\lambda_i$：全 $1$ 时 $=0$；**零点不唯一**，$(2,1/2)$ 也为 $0$；正谱下界 $d-\mathrm{tr}(\lambda)$（$\lambda_i\to0^+$ 无界） | `logdet_penalty_identity` / `logdet_zero_not_imply_all_one` / `logdet_penalty_ge_trace_gap` | §2.2.9 |
| **C149 生产 clamp-logdet**：$-\sum_i\log\max(\lambda_i,\epsilon)$ 的零集是 $\prod_i\max(\lambda_i,\epsilon)=1$；$0<\epsilon\le1$ 时 $(0,\epsilon^{-1})$ 的原 det=0 但损失为 0；不自动是驻点/极小值，也不是防低秩保证 | `clampedLogDetPenalty_zero_iff_prod_max_eq_one` / `clampedLogDet_zero_with_original_det_zero` | §2.2.11.2 |
| **C149 clamp-bures**：$0<\epsilon<1$ 时零集仍为所有 $\lambda_i=1$；$\epsilon=1$ 扩大为所有 $\lambda_i\le1$，$\epsilon>1$ 无零点（全和定理要求 $d>0$） | `clampedBuresPenalty_sum_zero_iff` / `clampedBuresTerm_eq_zero_iff` / `clampedBuresPenalty_zero_iff_all_one_of_lt_one` | §2.2.11.2 |

关键：VICReg 的方差 + 协方差不能保证 $\Sigma\to I$（可能对角元 $=1$ 但特征值退化低秩）；理想 Bures 是正定度量且塌缩时损失值有界（首选），理想未 clamp 的 log-det 在 $\lambda_i\to0^+$ 时无界，但零集包含所有 $\det\Sigma=1$ 的正谱，并非只有 $I$。**生产 clamp-logdet 不继承该无界性或 $\det\Sigma=1$ 零集表述，见 C149 新行。** 两者都 per batch 作用于单个 $d\times d$ 矩阵（$O(d^3)$，$d=768$ GPU ~ms），可用 Newton-Schulz 迭代替代 SVD。

### 21. Wang–Isola 均匀性（§2.2.9）

`LeanMath/AntiCollapse/SecondOrder/Uniformity.lean`（命名空间 `Uniformity`，`import LeanMath.AntiCollapse.SecondOrder.EBReg`）形式化 Wang–Isola 均匀性损失的塌缩分离性质，以及「对齐单独不足以检测塌缩」这一根本命题（`lake build` 通过、无 `sorry` / 无新增公理）：

| 断言 | 定理 | math.md |
|------|------|---------|
| 均匀性损失 $L_{\mathrm{unif}}=\log\!\bigl(\tfrac1{n^2}\sum_{i,j}\exp(-t\|z_i-z_j\|^2)\bigr)$：塌缩时 $=0$（最大值）；非塌缩时 $<0$ | `unifLoss_constant_zero` / `unifLoss_nonconstant_neg` | §2.2.9 |
| 对齐损失塌缩时 $=0$（对齐单独无法检测塌缩，均匀性不可省） | `align_loss_collapse_zero` | §2.2.9 |

关键：塌缩 $\iff$ 表征分布熵退化 $\iff I(X;Z)=0$；所有防塌缩正则（方差 / 协方差 / Bures / 均匀性 / score）都是「最大化表征熵」在不同几何与约束下的代理，均匀性（超球面）是防塌缩的根本——最小化它强制特征在超球面上铺开。

### 22. 一般反塌缩机制：谱势族（§2.2.10）

`LeanMath/AntiCollapse/Spectral/SpectralAntiCollapse.lean`（命名空间 `SpectralAntiCollapse`，`import LeanMath.AntiCollapse.SecondOrder.CovarianceReg` / `LeanMath.AntiCollapse.SecondOrder.AntiCollapseRedundancy`）形式化一个**一般反塌缩机制**——谱势族，把现行全部二阶 / 谱反塌缩正则统一为特例（`lake build` 通过、无 `sorry` / 无新增公理）：

| 断言 | 定理 | math.md |
|------|------|---------|
| 谱势 $\rho$（非负 / 唯一零点在 $1$ / $\rho(0)>0$ / 连续）⇒ 一般损失 $L_\rho=\sum_i\rho(\lambda_i)$ 非负 | `spectralPenalty_nonneg` | §2.2.10.2 |
| $L_\rho=0 \iff \forall i,\lambda_i=1$（零损失 $\iff$ 各向同性满秩，构造上排除塌缩） | `spectralPenalty_zero_iff_isotropic` | §2.2.10.2 |
| 低秩 / 常数塌缩（$\exists i,\lambda_i=0$）$\Rightarrow L_\rho\ge\rho(0)>0$ | `spectralPenalty_collapse_lower_bound` / `spectralPenalty_collapse_strict_pos` | §2.2.10.2 |
| 全部塌缩（$\forall i,\lambda_i=0$，常数表征 $C=0$）$\Rightarrow L_\rho=d\cdot\rho(0)>0$ | `spectralPenalty_full_collapse` | §2.2.10.2 |
| **Bures 是特例**：取 $\rho(s)=(\sqrt s-1)^2$，$L_\rho=$ `CovarianceReg.buresPenalty` | `bures_eq_spectralPenalty` | §2.2.10.3 |
| **谱高斯是特例**：取 $\rho(s)=(s-1)^2$，零集 $\{\forall i,\lambda_i=1\}$ | `gaussSpectralPenalty_zero_iff_isotropic` | §2.2.10.3 |
| **log-det 同族，但非唯一零点**：$\rho(s)=-\log s$ 在全 $1$ 谱处 $=0$，$\lambda\to0^+$ 时无界防低秩；$(2,\tfrac12)$ 也使总和为 0，故不满足 `zero_iff_one` | `logdet_zero_at_isotropic` / `logdet_zero_not_imply_all_one` | §2.2.10.3 |
| **主桥接**：可对角化矩阵 $M=I \iff$ 全部特征值 $=1$（协方差对称半正定恒可对角化） | `diagonalizable_matrix_eq_one_iff_spectrum_isotropic` | §2.2.10.3 |
| **统一二阶族（总体协方差 $1/n$）**：$L_\rho=0 \iff$ gauss$=0\land$cov$=0$ $\Rightarrow$ var$=0$；当前谱实现已改为 $C/n$ 且不预加 $\varepsilon I$，均值版另证零集不变。诊断 cov 仍用 $n-1$，训练动力学不等价 | `spectralPenalty_zero_iff_gauss_cov_zero` / `spectralPenalty_zero_implies_all_second_order_zero` / `meanGaussSpectralPenalty_zero_iff_isotropic` / `sampleCovMatrix_eq_ratio_mul_population` | §2.2.10.3 |

关键：上述统一结论针对总体协方差 $1/n$ 模型；当前谱项已按此修正，均值化不改变零集。但“零集一致”不等于训练动力学等价，也不证明精确塌缩处的编码器梯度非零。谱势族是二阶闭合下标量惩罚的一般模板；Bures 可精确还原，log-det 的零点不唯一；全分布匹配（MMD，§2.2.9 改进 1）是其向高阶矩的下一步超越。GPU 落地：每 batch 一次 `eigvalsh` 或 Newton–Schulz 迭代（$O(d^3)$，per batch 可忽略），完全 batch 并行、无跨样本串行依赖。

### 23. 反塌缩分类、可替代性边界与更一般机制：广义谱势族 GSP（§2.2.11）

`LeanMath/AntiCollapse/Spectral/GeneralizedSpectralAntiCollapse.lean`（命名空间 `GeneralizedSpectralAntiCollapse`，`import LeanMath.AntiCollapse.Spectral.SpectralAntiCollapse` / `LeanMath.AntiCollapse.SecondOrder.AntiCollapseRedundancy`）形式化**反塌缩机制的四轴分类**、**谱势族的可替代性边界**，以及一个**更一般**的反塌缩机制——广义谱势族 GSP，使谱势族与它无法替代的算子谱夹层都成为特例（`lake build` 通过、无 `sorry` / 无新增公理）：

| 断言 | 定理 | math.md |
|------|------|---------|
| GSP 定义：$(\varphi,\mathrm{healthy})$ 满足非负 / $\varphi(s)=0\iff\mathrm{healthy}(s)$ / 连续 / $\neg\mathrm{healthy}(0)$ / $0<\varphi(0)$ | `GeneralizedSpectralPotential` 结构 | §2.2.11.3 |
| $L_\varphi=0\iff\forall i,\mathrm{healthy}(\lambda_i)$（零损失 $\iff$ 谱全落入健康集 $S$，构造上排除塌缩） | `gen_zero_iff_all_healthy` | §2.2.11.3 |
| 塌缩（$\exists i,\lambda_i=0$）$\Rightarrow L_\varphi\ge\varphi(0)>0$ | `gen_collapse_lower_bound` / `gen_collapse_strict_pos` | §2.2.11.3 |
| **特例 1**：点目标 `pointTarget` 还原谱势族，$L_\varphi=L_\rho$ | `pointTarget_eq_spectral` | §2.2.11.3 |
| **特例 2**：区间目标 `intervalPotential`（$0<\delta<1-\gamma$）还原算子谱夹层两侧 | `intervalPotential` | §2.2.11.3 |
| **GSP 真推广**：点目标与区间目标零集互不蕴含（$\lambda=0.475$ / $\lambda=1$ 两个 witness） | `interval_zero_not_point_zero` / `point_zero_not_interval_zero` | §2.2.11.3 |
| **不可替代 witness**：$C=I$ 但 4 阶矩残差 $>0$，故谱势族（及任何单矩阵谱机制）不能替代全分布 / 高阶矩匹配 | `spectral_family_cannot_substitute_higher_moment` / `witness_isotropic` / `witness_kurtosis_pos` | §2.2.11.2 |

关键：反塌缩机制沿**作用对象 / 统计阶数 / 健康目标集 / 所防塌缩类型**四轴分类；谱势族只占「对象 = 表征协方差谱、目标 = 点 $\{1\}$」一格；在理想总体协方差口径下可替代 var/gauss/cov/Bures，但不能声称与 log-det 零集等价，也不能替代全分布匹配 / 算子谱夹层 / 锚点 / 结构。GSP 同时推广**对象轴**（任意对称 PSD 健康矩阵 $M$）与**目标轴**（任意健康集 $S$），把谱势族（点目标）与算子夹层（区间目标）统一为特例，且两实例零集互不蕴含 ⇒ GSP 是不可塌缩回谱势族的真推广。GPU 落地与谱势族完全一致：每 batch 一次 `eigvalsh` / Newton–Schulz（$O(d^3)$），连续 $\varphi$ 保持 $Z$ 连续性契约；GSP 之外的全分布 / 锚点 / 结构机制需各自框架（诚实边界见 §2.2.11.4）。

### 24. 从二阶谱到全分布：核技巧、核均值嵌入与 MMD（§2.2.12）

`LeanMath/AntiCollapse/Kernel/KernelFullDistribution.lean`（命名空间 `KernelFullDistribution`，`import Mathlib`）回答「为什么协方差只到二阶？能否推导到全分布？」——**可以**：把协方差背后的**线性特征图**换成**非线性特征核**，用 **MMD** 作可计算证人，全程 GPU 友善（`lake build` 通过、无 `sorry` / 无新增公理）：

| 断言 | 定理 | math.md |
|------|------|---------|
| **线性核** MMD² 只依赖均值：$=(\mu_X-\mu_Y)^2$（线性特征只到一阶，解释为何协方差停在二阶） | `mmd2_lin_eq_mean_dist_sq` | §2.2.12.1 / §2.2.12.4 |
| $\mathrm{MMD}^2(X,X)=0$（恒等） | `mmd2_self_zero` | §2.2.12.3 |
| witness $X=\{-1,1\}$ 均值 $0$、方差 $1$ | `witnessX_mean_zero` / `witnessX_variance_one` | §2.2.12.4 |
| witness $Y=\{-2,1,1,0,0,0\}$ 均值 $0$、方差 $1$ | `witnessY_mean_zero` / `witnessY_variance_one` | §2.2.12.4 |
| $X$ 与 $Y$ **二阶统计完全一致**（均值 $=0$、方差 $=1$，故任何二阶 / 谱势族 / GSP 损失相同） | `witness_equal_second_order` | §2.2.12.4 |
| witness 的 Gaussian 核 MMD² 闭式 $=\tfrac59+\tfrac13 e^{-2}-\tfrac56 e^{-1/2}-\tfrac1{18}e^{-9/2}$ | `witness_mmd2_closed_form` | §2.2.12.4 |
| **主结论**：二阶相同但 Gaussian 核 $\mathrm{MMD}^2>0$ ⇒ 核机制严格强于二阶统计（可推导到全分布的可检验证据） | `equal_second_order_but_gaussian_mmd2_pos` | §2.2.12.4 |
| 证明工具：Bernoulli 有理界（把 `Real.exp` 比较化为有理比较，交给 `norm_num`） | `exp_ge_bernoulli` / `exp_le_bernoulli` / `pow_mono` | §2.2.12.4（证明技巧） |

关键：**协方差只到二阶，因为它是线性特征图 $\phi(x)=x$ 的 Gram**——由 Sylvester 恒等式（`Matrix.charpoly_mul_comm'`），线性核 Gram 与协方差的**非零谱**相同；尺寸不同时零特征值重数不同，故完整谱势损失相等还需处理结构零与归一化。把线性核换成**非线性特征核**（Gaussian RBF 为特征核 ⇒ 核均值嵌入 $\mu_{\mathbb P}=\mathbb E[\phi(X)]$ 单射 ⇒ 匹配核均值 = 匹配全分布），就迈出了从二阶到全分布的一步；可计算证人是 $\mathrm{MMD}^2=\|\mu_{\mathbb P}-\mu_{\mathbb Q}\|_{\mathcal H}^2$，在经验分布上退化为核 Gram 上的纯二次型。Lean 证明的核心是**区分方向**（二阶不可区分的两 batch 被 Gaussian 核 MMD 区分）；**完备方向**（特征核 ⇒ 均值嵌入单射 ⇒ 全分布）依赖 Bochner 定理与 Fourier 唯一性，以 prose 记录（§2.2.12.5，与本 README「问题 4」同口径，不夸大为 Lean 已证）。与 GSP 的关系：GSP 是「单矩阵谱 → 固定目标集」，线性核的非零谱恢复二阶信息，但完整谱损失相等需另处理零谱重数与归一化；Gaussian 核 MMD 是**向外的下一步**（轴 A3），与 GSP 互补而非包含。GPU 友善性：Gram = 一次 matmul + 逐元素 exp，MMD 为独立张量收缩，batch 全并行、无需 SVD，连续核保持 $Z$ 连续性契约、不引入量化瓶颈；切换核 / 目标只是 config，三档（tiny / small / large）共用同一实现。

### 25. 从二阶谱到全分布谱：核 Gram 谱势族（§2.2.13）

`LeanMath/AntiCollapse/Kernel/KernelSpectralPotential.lean`（命名空间 `KernelSpectralPotential`，`import Mathlib` / `LeanMath.AntiCollapse.Spectral.SpectralAntiCollapse` / `LeanMath.AntiCollapse.Kernel.KernelFullDistribution`）把 §2.2.10 的**谱势族模板本身**从协方差谱推广到**中心化核 Gram 谱**——用**同一个**谱势 $\rho$，只换被作用谱的矩阵（`lake build` 通过、无 `sorry` / 无新增公理）：

| 断言 | 定理 | math.md |
|------|------|---------|
| 中心化核 Gram $K_c=(I-J)K(I-J)$ 与核谱迹 $\operatorname{tr}(K_c)=\sum_i(K_c)_{ii}$（谱的一阶幂和，只依赖谱） | `kernelGram` / `centeredKernelGram` / `kernelGramTrace` | §2.2.13 |
| 一般恒等式 $\operatorname{tr}(K_c)=\sum_i k(x_i,x_i)-\tfrac1n\sum_{i,j}k(x_i,x_j)$ | `kernelGramTrace_eq` | §2.2.13.1 |
| **恢复（迹层面，一般 $n$）**：$\operatorname{tr}(K_c^{\text{lin}})=n\cdot\operatorname{Var}$ ⇒ 线性核谱迹是二阶量 | `linear_kernel_trace_eq_n_variance` | §2.2.13.1 |
| **恢复（特征多项式层面，一般 $d$）**：Sylvester `charpoly_mul_comm'` ⇒ $A_cA_c^\top$ 与 $A_c^\top A_c$ 特征多项式只差 $X$ 的幂 ⇒ 非零谱相同 | `linear_gram_covariance_charpoly_same_nonzero` | §2.2.13.1 |
| 核谱势族定义：复用 `SpectralAntiCollapse.SpectralPotential` 的 $\rho$ 与 `spectralPenalty`，作用在 $K_c^k$ 的谱上 | `kernelSpectralPenalty` | §2.2.13 |
| 谱势只依赖谱多重集（置换特征值不变，坐标无关） | `kernelSpectralPenalty_permutation_invariant` | §2.2.13 |
| witness 二阶谱迹（/n）相同：$\operatorname{tr}(K_c^{\text{lin}})(X)/2=\operatorname{tr}(K_c^{\text{lin}})(Y)/6=1$ | `witness_second_order_trace_equal` | §2.2.13.2 |
| witness Gaussian 核谱迹闭式：$\operatorname{tr}(K_c^{\text{gauss}})(X)=1-e^{-2}$，$\operatorname{tr}(K_c^{\text{gauss}})(Y)=\tfrac{11}{3}-\tfrac23 e^{-9/2}-e^{-2}-2e^{-1/2}$ | `witness_gauss_trace_X` / `witness_gauss_trace_Y` | §2.2.13.2 |
| 关键严格不等式：$e^{-9/2}+3e^{-1/2}<4$（仅需 `Real.exp_lt_one_iff`，**无需** Bernoulli 界） | `exp_bound_for_trace` | §2.2.13.2 |
| **迹区分（非谱势严格强弱）**：二阶归一化线性核迹相同，但 Gaussian **未归一化**迹不同；不能取“迹”作满足唯一零点公理的 ρ，也不能直接比较不同 n 的 `K_c/n` 损失 | `witness_gauss_trace_X_lt_Y` / `witness_kernel_spectral_trace_distinction` | §2.2.13.2 |
| **同 n=6 检查**：X6 为二点各重复三次；X6/Y 的均值、方差相同，线性核归一化迹相同；Gaussian 归一化迹为 `Y < X6`，方向与原 X2/Y6 未归一化比较不同 | `witnessX6_Y_same_mean_variance` / `witness_second_order_trace_X6_Y_equal` / `witness_gauss_trace_Y_lt_X6` / `witness_normalized_gauss_trace_Y_lt_X6` | §2.2.13.2 |
| **C145 常数塌缩居中**：$n>0$、$X_i=z_0$、任意一维核时 $(K_c)_{ij}=0$，不要求对称/正定 | `kernel_collapse_centered_zero` | §2.2.13.8.7 |
| **C145 全零谱惩罚**：给定 `lam=0`，`kernelSpectralPenalty sp 0=n·ρ(0)`；不代替矩阵零→谱零的谱定理桥梁 | `kernel_collapse_spectral_penalty` | §2.2.13.8.7 |
| **C146 有限特征图 MMD**：$n,m>0$ 时经验 MMD² 等于逐坐标特征均值差平方和，因而非负；线性核为一维恒等特征图特例 | `kernelMMD2_feature_eq_norm_sq` / `kernelMMD2_feature_nonneg` / `kernelMMD2_lin_nonneg`（位于 `KernelFullDistribution.lean`） | §2.2.13.8.7 |
| **未证边界**：尚未对具体合法 ρ 计算 `K_c/n` 的实际谱损失，故“核谱势族严格强于二阶 / GSP”不能标记为已证；§2.2.13.8 的高斯目标 MMD 常数正值及 Gaussian/无限维/解析目标非负性也未完成，整个 token 核机制尚不能进入实现 | — | §2.2.13.2、§2.2.13.8.7 |

与 §2.2.12 的分工：§2.2.12 用 **MMD**（核 Gram 的二次型 = 核均值嵌入距离）证明核机制强于二阶；本节定义**核 Gram 的谱势模板**并证明线性核恢复二阶谱统计，但“具体核谱势严格强于二阶”仍缺同 n、同归一化、具体合法 ρ 的损失 witness，不能沿用旧的 `strictly_stronger` 名称作为结论。两层恢复（迹 + 特征多项式）把「线性核 ⇒ 退化为 GSP」从 prose 落到了 Lean 里。原 X2/Y6 迹不等式只需 `Real.exp_lt_one_iff` + `linarith`；新增 X6/Y6 的反向比较使用了 Bernoulli 下界与 $\exp2>5$ 的有理界。诚实边界：特征核 ⇒ 谱携带全分布信息仍为 prose（Bochner，同问题 4 口径）；核谱势与核 MMD 是全分布的两种不同摘要，互补不互推，都保 $Z$ 连续；GPU 与 GSP 同路径（一次 matmul + 逐元素 op + 一次 eigvalsh），切换核 / $\rho$ 只是 config，三档共用实现。

### 26. 共模低秩读出 / attn_pool 失效的对偶条件（§2.2.8.1.3，命题 C）

`LeanMath/AntiCollapse/ReadoutCollapse/ReadoutRankCollapse.lean`（命名空间 `ReadoutRankCollapse`，`import Mathlib` / `LeanMath.AntiCollapse.SecondOrder.AntiCollapse`）给出 `jepa_attn_ab` 负结果（换 attn-pool 未修复读出塌缩）的精确数学根因。它与 `LeanMath/AntiCollapse/ReadoutCollapse/AttentionPooling.lean`（命题 A）互为**对偶 regime**：命题 A 假设位置不相关（$\forall l\ne m,\mathrm{Cov}=0$），本节证明当编码器输出是**共模 / 秩 1**（$x_{b,l}=c_l y_b$，沿任意单位方向投影）时，命题 A 的前提被违反且换池化不可能逃逸归一化塌缩（`lake build` 通过、无 `sorry` / 无新增公理）：

| 断言 | 定理 | math.md |
|------|------|---------|
| 方差二次齐次：$\mathrm{Var}(k\cdot x)=k^2\mathrm{Var}(x)$ | `variance_const_mul` | §2.2.8.1.3 |
| **定理 1**：共模下池化 = 公共信号的标量缩放 $\mathrm{pool}_b=(\sum_l\alpha_l c_l)y_b$，方向与 $\alpha$ 无关 | `pool_commonMode` / `poolVar_commonMode` | §2.2.8.1.3 定理 1 |
| **定理 2**：共模下位置协方差 $=c_l c_m\,\mathrm{Var}(y)$；非零增益 + 非退化样本 $\Rightarrow$ 协方差 $\ne0$ $\Rightarrow$ 命题 A 不相关前提为假 | `posCov_commonMode` / `commonMode_not_uncorrelated` | §2.2.8.1.3 定理 2 |
| **定理 3**：共模下任意单纯形 $\alpha$ 的池化方差 $\le(\max_l c_l)^2\mathrm{Var}(y)$ $\Rightarrow$ attn 相对 mean 增益由位置增益离散度决定（非 $L^2$），解释图像实测 fit 仅 1.83× | `poolVar_le_maxgain` | §2.2.8.1.3 定理 3 |
| **定理 4**：$c_l>0\land y_b>0$（纯幅度变异）时归一化池化值 $\equiv1$、跨样本方差 $=0$，与 $\alpha$ 无关 | `normalized_pool_constant` / `normalizedPool_variance_zero` | §2.2.8.1.3 定理 4 |
| **定理 5（核心）**：定理 4 条件下 mean-pool 与任意 attn-pool 产生**完全相同**的归一化读出 | `mean_and_attn_normalized_equal` | §2.2.8.1.3 定理 5 |

**结论**：读出塌缩的瓶颈在编码器输出的跨样本变异是秩 1 / 共模，不在池化算子选择；换 mean→attn 不能改变归一化读出（定理 5）。修复必须在上游（让编码器产生位置特异的样本变异）或在读出归一化 / 投影层，而不是池化层。结论是对诊断的数学刻画，不改变结构；任何据此的修改须保持 $Z$ 连续（§2.6）、下游 $[B,d]$ 契约不变、三档可扩展（tiny CPU 冒烟）。

### 27. 两个修复方案的可行性（§2.2.8.1.4，命题 D）

`LeanMath/AntiCollapse/ReadoutCollapse/EscapeLossFeasibility.lean`（命名空间 `EscapeLossFeasibility`，`import Mathlib` / `LeanMath.AntiCollapse.SecondOrder.AntiCollapse` / `LeanMath.AntiCollapse.ReadoutCollapse.ReadoutRankCollapse`）在命题 C（§26）定位根因之后，形式化两条修复在共模吸引子处能产生**非零、非退化**逃逸梯度，且不破坏 $Z$ 连续性（`lake build` 通过、无 `sorry` / 无新增公理）：

| 断言 | 定理 | math.md |
|------|------|---------|
| **修复 1**：共模 + $\mathrm{Var}(y)>0$ + $s=\sum\alpha_l c_l\ne0$ $\Rightarrow$ 归一化前 pooled 方差 $s^2\mathrm{Var}(y)>0$（逃逸活） | `poolVar_pos_of_commonMode` | §2.2.8.1.4 修复 1 |
| 桥接：$\mathrm{Var}=0 \iff \sigma=0$ | `variance_zero_iff_std_zero` | §2.2.8.1.4 修复 1 |
| **修复 1 主定理**：归一化前 pooled 方差 $>0$ $\wedge$ 归一化后 readout 方差 $=0$（纯幅度共模）⇒ 前移是恢复逃逸梯度的必要操作 | `escape_loss_pre_norm_feasible` | §2.2.8.1.4 修复 1 |
| 推论：归一化后方差惩罚 $\mathrm{varPenalty}(\sigma)$ 钉在塌缩值 $1$（逃逸通道饱和死亡） | `post_norm_escape_penalty_degenerate` | §2.2.8.1.4 修复 1 |
| **修复 2 谱刻画**：$p_i\ge0,\sum p_i=1$ $\Rightarrow$ $\sum p_i^2=1 \iff \forall i, p_i\in\{0,1\}$（$\mathrm{IPR}=1\iff$ 秩$\le1$） | `ipr_one_iff_at_most_one_nonzero` | §2.2.8.1.4 修复 2 |
| 谱下界（Cauchy-Schwarz）：$\sum p_i^2\ge 1/n$，等号 $\iff$ 满秩均匀 ⇒ $\mathrm{IPR}\in[1/n,1]$ | `ipr_lower_bound` | §2.2.8.1.4 修复 2 |
| 居中共模 token $\Rightarrow$ 样本 Gram 为外积 $W_{ij}=\|c\|^2(y_i-\bar y)(y_j-\bar y)$ | `commonMode_gram_factor` | §2.2.8.1.4 修复 2 |
| **修复 2 主定理**：居中共模 + 非退化 batch $\Rightarrow$ $\mathrm{IPR}=1$（共模吸引子 = IPR 损失全局最大，最小化即推离共模） | `commonMode_gram_ipr_one` | §2.2.8.1.4 修复 2 |
| **修正（B=2 退化根因）**：两点 batch 居中恒反对称 $z_c=[v;-v]$（秩 $\le1$） | `batchCentered_two_antisymm` | §2.2.8.1.4 有效 batch caveat |
| **修正主定理**：任意不重合两点 $\Rightarrow$ 居中样本 Gram $\mathrm{IPR}\equiv1$（常数、$\nabla\mathrm{IPR}=0$，与真实秩无关）⇒ per-microbatch $B=2$ 时 Fix 2 失效 | `centered_two_gram_ipr_one` | §2.2.8.1.4 有效 batch caveat |
| **修正对照**：存在居中 $B=3$ 数据使 $\mathrm{IPR}=5/8<1$ ⇒ $B_{\mathrm{eff}}\ge3$ 时 IPR 非退化、能反映真实秩 | `ipr_three_centered_lt_one` | §2.2.8.1.4 有效 batch caveat |

**结论**：修复 1 恢复逃逸梯度的存在性（escape 通道在吸引子处不死），修复 2 提供逃逸的方向性（token 推离秩 1 共模），前者是后者生效的前提。**实测失效根因**：修复 2 原以 per-microbatch $B=2$ 估计 IPR，但 `centered_two_gram_ipr_one` 证 $B=2$ 时 $\mathrm{IPR}\equiv1$（零梯度），故需 $B_{\mathrm{eff}}\ge3$——给 `token_rank` 加 AC buffer（$B_{\mathrm{eff}}=\mathrm{grad\_accum}\cdot B$，与 align 路径同语义）即恢复逃逸信号。两者均为 $Z$ 的连续函数（不引入量化瓶颈）、无新参数、tiny CPU 可跑、配置默认关闭（向后兼容）。验证顺序见 math.md §2.2.8.1.4。

### 28. 流式反馈：滚动不动点重规划（§3.6 / §5）

`LeanMath/Reasoning/StreamingFeedback.lean`（命名空间 `StreamingFeedback`，`import Mathlib` / `LeanMath.Reasoning.TemporalHierarchy`）形式化 §3.6 闭环观测器与 §5 自反馈的「反馈注入点提前到算子迭代中途」的数学根基（`lake build` 通过、无 `sorry` / 无新增公理）：算子迭代 $Z^{(k+1)}=\Psi_h(Z^{(k)})$ 收缩到不动点 $Z^*$，迭代半路收到新指令/反馈 → 创新 $e=E(o)-Z^{(k)}$ → 状态修正 → 以修正态为新初值重新迭代到新不动点 $Z^{*'}$；每来一次反馈就重规划一次目标不动点 + 到达它的流 = 流式计算。

| 断言 | 定理 | math.md |
|------|------|---------|
| 不动点方程：$a\cdot z^*+b=z^*$（$a<1$） | `fixedPoint_is_fixed` | §3.6 / §5 |
| 残差公式：$|z_N-z^*|=a^N|z_{\text{start}}-z^*|$（标量版，独立自洽） | `iterAff_residual` | §3.6 / §5 |
| **命题 A · 切换序列一致有界**：每个激活算子 $0\le a_n\le\rho<1$ 且 $|b_n|\le B$ ⇒ 任意切换序列、任意初值下 $|z_n|\le|z_0|+B/(1-\rho)$（反馈疯狂打断也不发散） | `switched_bounded` | §3.6 / §5 |
| **命题 B · dwell-time 精度界**：$z_{\text{start}},z^*\in$ 半径 $M$ 球 ⇒ 切换后迭代 $N$ 步残差 $\le\rho^N\!\cdot 2M$ | `dwell_precision` | §3.6 / §5 |
| **驻留步数存在性**：任意容差 $0<\varepsilon<2M$，$\exists N$ 使 $\rho^N\!\cdot 2M<\varepsilon$（由 $\rho^N\to0$，`TemporalHierarchy.fast_decay`）⇒ 切换间隔 $\ge N$ 时追踪精度 $\le\varepsilon$ | `exists_dwell` | §3.6 / §5 |

**边界（诚实标注）**：仅覆盖标量仿射骨架，命题 A 要求 $0\le a_n\le\rho<1$、$|b_n|\le B$；命题 B 还要求 $a\le\rho$ 和两个状态均在半径 $M$ 的球内，`exists_dwell` 要求 $0<\varepsilon<2M$。`exists_dwell` 未与 `dwell_precision` 组合成任意反馈序列的完整追踪定理，状态修正有界性也须另设。非线性/多维一致收缩切换的有界性尚未形式化。全程在连续 $\mathbb{R}$ 上推导，$Z$ 连续性（命题 1 / §3.15）保持，无量化。

### 29. 编码器初始化退化诊断（§2.2.8.1，B″）

`LeanMath/AntiCollapse/SecondOrder/InitCollapse.lean`（命名空间 `InitCollapse`，`import Mathlib`）形式化 fix8（`align_weight` warmup）被真机证伪后定位的**编码器初始化即退化**根因：两个不同随机输入在未训练时 CLS / patch 余弦已高达 0.83–0.94。全部命题机器证明（`lake build` 通过、无 `sorry` / 无新增公理），三条根因统一服从余弦主引理：

| 断言 | 定理 | math.md |
|------|------|---------|
| 余弦主引理：$\cos(u,v)\ge 1-\|u-v\|^2/(2\|u\|\|v\|)$（任何使范数变大、差分保持有界的机制都把余弦推向 1） | `cosine_lower_bound` / `cosine_law` | §2.2.8.1 |
| 根因 ①：配对差分与加性常数 $c$ 无关（居中类正则不感知 $c$） | `bias_preserves_differences` | §2.2.8.1 |
| 根因 ①：范数被 $c$ 主导 ⇒ $\cos\to 1$（定量下界，$c=0$ 退化为信号真实余弦） | `bias_inflates_cosine` / `norm_add_lower_bound` | §2.2.8.1 |
| 根因 ②：深层残差 $h^{(l+1)}=h^{(l)}+\Delta_l$ 激活范数逐层增长 | `residual_norm_growth` | §2.2.8.1 |
| 根因 ②：差分有界而范数大 ⇒ 余弦→1（塌缩） | `bounded_diff_large_norm_collapse` | §2.2.8.1 |

**结论**：B″-1（`patch_embed` `bias=False`，零成本单因子）必要且合理；B″-2（激活范数有界化）必要但朴素残差缩放会冻死 CLS/文本（已实测证伪），须保留 readout 对输入扰动的访问；**去 CLS、改用 token 池化读出**可同时消除根因③（CLS 结构饥饿）并简化 $Z$ 前结构，GPU 友善（少一参数、无新算子、$Z$ 仍连续 §2.6）。完整推导见 math.md §2.2.8.1。

### 30. `align_gauss` 钉死 0.9x 的代数根因：梯度量级失衡与低位均衡锁死（§2.2.8.2）

`LeanMath/AntiCollapse/SecondOrder/LowVarianceEquilibrium.lean`（命名空间 `AntiCollapse`，`import Mathlib` / `LeanMath.AntiCollapse.SecondOrder.AntiCollapse` / `LeanMath.AntiCollapse.SecondOrder.JEPAAntiCollapse`）形式化 3B 真机观测到的 `align_gauss` 长期钉在 $0.9$–$0.99$、调大反塌缩权重（fix7：$\times2.5$）零改善的现象，把它从经验归因提升为标量化梯度动力学的严格定理。全部命题机器证明（`lake build` 通过、无 `sorry` / 无新增公理）：

| 断言 | 定理 | math.md |
|------|------|---------|
| gauss 反塌缩 $G=(\sigma^2-1)^2$ 在塌缩点 $\sigma=0$ 导数为 $0$（依赖 `gaussPenalty_hasDerivAt_collapse`） | `totalLoss_deriv_at_collapse`：$L'(0)=\alpha A'(0)$，与 $\beta$ 无关 | §2.2.8.2 定理 1 |
| $\alpha>0\land A'(0)<0\Rightarrow L'(0)<0$：塌缩方向是下降方向，逃逸方向是上升方向，与反塌缩权重无关 | `collapse_is_descent_direction` | §2.2.8.2 推论 1 |
| $f'(0)<0\Rightarrow\exists\delta>0,\forall\sigma\in(0,\delta),f(\sigma)<f(0)$：$\sigma=0$ 是右侧严格局部极小 ⇒ 低位锁死 | `local_min_right_of_collapse` | §2.2.8.2 定理 2 |
| 对比：var（relu）在 $\sigma=0$ 处导数 $=-1\neq0$（非零逃逸梯度）；但总损失导数 $=\alpha A'(0)-\beta$，追平需 $\beta\approx\alpha\cdot\lvert A'(0)\rvert\approx1560\alpha$，不现实 | `varPenalty_deriv_at_collapse` / `var_needs_huge_weight` | §2.2.8.2 定理 3 / 推论 2 |
| 修复路径 (b)：余弦对齐损失对任意正缩放 $r>0$ 不变 ⇒ $A$ 不依赖整体幅度 ⇒ align 无法通过压缩幅度获利，削弱 $A'(0)$ 的幅度分量 | `cosineAlignLoss_scale_invariant` | §2.2.8.2 定理 4 |

**结论**：调大 `align_gauss_weight` / `align_var_weight` 不能打破低位锁死——gauss 在塌缩点梯度精确为 $0$（被 $\beta\cdot0$ 消去），var 则需 $\sim1560\times$ 权重才追平 align 拉力，会毁掉对齐。更根本的修复是**归一化解耦**（让对齐损失对幅度分量不敏感，定理 4），配合上游 readout 逃逸（命题 D）。诚实边界：标量化 $\sigma$ 模型是近似，定理 4 只排除「共同幅度」塌缩捷径，不排除跨样本方向塌缩；完整修复需上游 + 下游联合并经远程训练验证。完整推导见 math.md §2.2.8.2。

### 31. 跨模态训练速率对齐：模态前端统计标定 / ρ 阈值调制 / per-modality λ（§2.11）

`LeanMath/Encoder/ModalityAlignment.lean`（三个命名空间 `ModalityCalibration` / `RhoThresholdModulation` / `MultiModalRateControl`，`import Mathlib` / `LeanMath.Encoder.RhoCompress`）形式化多模态 JEPA 训练中两类顽疾——**统计特征传不到后面**与**跨模态训练速率不一致**——的三个修复方向的代数根基。方向 B 先澄清一个关键概念混淆：$\rho$ 的有损压缩只发生在 **token 输入层**（把低残差 token 替换为 `mask_token`），$Z$ 潜空间**从不丢弃**；调制的是 $\rho$ 的判定阈值 $\epsilon$，而非对 $Z$ 做有损丢弃。全部命题机器证明（`lake build` 通过、无 `sorry` / 无新增公理），方向 B2 / C2 / C3 直接复用 `RhoCompress` 的通用 KKT / 对偶定理：

| 断言 | 定理 | math.md |
|------|------|---------|
| (A1) 可逆线性左乘保持子空间有限秩：标定层 $u\mapsto Au+b$（$A$ 可逆）不降低 batch 特征矩阵有效秩，本身不可能是塌缩因 | `rank_preserved_by_invertible_left` | §2.11.1 命题 A1 |
| (A2) 仿射映射 $x\mapsto Ax+b$（$A$ 连续线性）处处 $C^\infty$ ⇒ 标定层不引入量化瓶颈，保 $Z$ 连续性契约 | `calibration_smooth` | §2.11.1 命题 A2 |
| (A3) 方差谱失配 ⇒ Bures 距离上界：对角协方差下 $d_B=\|\sigma_I-\sigma_T\|_2\le\|\sigma_I-\bar\sigma\|_2+\|\sigma_T-\bar\sigma\|_2$，对齐到共享目标 $\bar\sigma$ 压缩二阶分布距离 | `var_mismatch_bures_bound` | §2.11.1 命题 A3 |
| (B1) $\rho$ 判据作用于 token 输入 $u$ 而非 $Z$：前向 `keep = ρ(u) > ε` ⇒ $Z$ 从不被丢弃；有损只在输入层 | `rho_acts_on_input_not_z` | §2.11.2 命题 B1 |
| (B2) 阈值调制 $\epsilon(s)=\epsilon_0-\kappa\max(0,s_0-s)$ 不改变率失真优化代数结构，KKT 充分性原样适用 | `modulation_preserves_kkt_structure` | §2.11.2 命题 B2 |
| (B3) 反馈符号一致：$s_1\le s_2$（更塌缩）⇒ 健康态保留的 token 在塌缩态一定也保留（塌缩触发保留更多，指向逃逸） | `feedback_sign_consistent` | §2.11.2 命题 B3 |
| (C1) 共享单 $\lambda$ 一般无法同时命中两模态紧约束：有限 witness 下两模态约束方程联立矛盾 | `shared_lambda_generically_infeasible` | §2.11.3 命题 C1 |
| (C2) 可分问题的块对角 KKT：两模态独立决策 ⇒ 联合 KKT 系统分块对角、可并行求解 | `block_diagonal_kkt` | §2.11.3 命题 C2 |
| (C3) per-modality 投影更新不动点 ⇒ 各模态互补松弛（复用 `RhoCompress.update_fixedpoint_implies_cs`） | `per_modality_update_fixedpoint_implies_cs` | §2.11.3 命题 C3 |

**结论**：统一诊断是沿流水线四个决策活在不同统计空间（$\rho$ 在 64 维记忆投影、主干在 $H$ 维、反塌缩在 $d$ 维 token、对齐在 $B$ 行 readout，彼此无梯度通路）。方向 A 给模态前端可逆仿射标定（保秩不给丢弃自由度），方向 B 用 $Z$ 序列级健康标量 $s_m$ 调制 $\epsilon$ 形成塌缩→少压缩的自限负反馈，方向 C 让两模态各自持 $\lambda_m$ 超梯度上升。三者合拢为统一方案 D（共享低维序列级摘要 $\hat W$ 作公共坐标，$\rho$ keep / 反塌缩 / 分布匹配 / 码率预算统一从 $\hat W$ 读取）。诚实边界：B 的闭环动力学收敛性、$\hat W$ 充分性、$\kappa$ 与 $\lambda$ 步长选择均为设计断言，未形式化（见问题 16）；实现须 tiny CPU 冒烟后再上中型 GPU。完整推导见 math.md §2.11。

### 32. 液态时间常数：把 LNN 连续时间动力学注入 Z 隐式时间轴瞬态段（§3.16）

`LeanMath/Reasoning/LiquidTransient.lean`（命名空间 `LiquidTransient`，`import Mathlib` / `LeanMath.Reasoning.Affine` / `LeanMath.Reasoning.Contractive` / `LeanMath.Reasoning.TemporalHierarchy`）形式化「把 LNN / CfC 的连续时间 LTC ODE 离散化后叠加到 `PsiLayer` 瞬态段」的数学根基。核心问题（用户提出）：变系数递推 $Z^{(t+1)} = \alpha_t Z^{(t)} + \beta_t$（$\alpha_t = 1-\lambda_t = e^{-\Delta t/\tau_t}$）下，谱夹层「$\lambda_t \in (\delta, 1-\gamma)$ 每步成立」是否仍足以保收敛 + 反塌缩？纯代数 / 实数 / 范数，不依赖测度论（`lake build` 通过、无 `sorry` / 无新增公理）：

| 断言 | 定理 | math.md |
|------|------|---------|
| 连续→离散桥接：$\Delta t>0,\tau>0 \Rightarrow \lambda\in(0,1)$、$\alpha\in(0,1)$（仅逐点区间；完整谱夹层的 δ 与一致 $1-\gamma$ 界需另设） | `liquidFactor_in_unit_interval` / `contractionCoeff_in_unit_interval` | §3.16.2 命题 0 |
| 变系数仿射递推闭式 $Z^{(t)}=(\prod_{i<t}M_i)Z^{(0)}+\sum_{i<t}(\prod_{j=i+1}^{t-1}M_j)b_i$（推广 §3.12；输入依赖但状态独立 ⇒ PSCO 前缀扫描仍 $O(\log T)$） | `iterateVary_eq_closedForm` | §3.16.3 命题 1 |
| 恒定 $M$ 是变系数特例 ⇒ 新定理严格推广 `iterateSeq_eq_closedForm`（无重复证明） | `varying_reduces_to_constant` | §3.16.3 |
| 逐点上界 $0\le\alpha_t\le c<1$ ⇒ 前缀积 $\to 0$（无需 $\alpha$ 恒定，对比 §3.11 `fast_decay` 需恒定 $a$） | `product_tendsto_zero_of_pointwise_upper_bound` | §3.16.4 命题 2 |
| 逐点下界 $\alpha_i\ge\delta>0$ ⇒ 单步映射单射（反单步塌缩，`make_contractive_a` 下界的逐时版） | `liquidStep_injective_of_nonzero` / `nonzero_of_lower_bound` | §3.16.5 命题 3 |
| 液态映射 $F(z)=(1-\lambda)z+\lambda f(z)$ Lipschitz 常数 $=(1-\lambda)+\lambda L_f$；$\lambda>0\land L_f<1$ ⇒ 严格收缩 | `liquid_map_lipschitz` / `liquid_map_strictly_contracting` | §3.16.7 命题 4 / 4b |
| 液态瞬态段（收缩）∘ 恒定 $M$ 渐近段（收缩）仍收缩（复合常数 $K_tK_a<1$） | `transient_asymptotic_composition` | §3.16.8 命题 5 |

**结论（限定）**：对 $\alpha_t=1-\lambda_t$，一致上界 $\alpha_t\le c<1$ 保证齐次前缀积→0，下界 $\alpha_t\ge\delta>0$ 保证单步单射；不能把同一区间直接套到 $\lambda_t$。时变输入下完整仿射轨迹收敛未证；液态段与恒定 $M$ 段的复合收缩要求液态段本身 Lipschitz $K_t<1$。**落地形态**：$\lambda_t$ 取输入依赖但状态独立（扫描兼容），局限在瞬态段。**诚实边界（死胡同留档）**：状态依赖 $\lambda_t(Z)$ 破坏 PSCO `associative_scan` 的「元固定」假设与命题 1 的前缀积闭式，退化为串行、无加速（§3.16.6），故不能放进渐近段；CfC 替换编码器主干、连续时间优化 PSCO 速度均已排除（§3.16.10）。仅数学推导 + Lean 验证，未落地模型代码。完整推导见 math.md §3.16。

### 33. slow-feature collapse 盲区与时间维 barrier：time repulsion（§2.2.15）

`LeanMath/AntiCollapse/Temporal/TimeRepulsion.lean`（命名空间 `TimeRepulsion`，`import Mathlib`）形式化「现有边缘反塌缩体系的盲区：slow-feature collapse」，并给出**时间维联合律** barrier（H-JEPA 附录 L.6，无动作标签）。核心问题：var / gauss / cov / Bures / 谱势 / GSP / 核 MMD / 核谱势 / 累积记忆 $\bar M$ 全部只约束边缘 $p(Z)$ 或由边缘多重集决定的谱，无法排除 $Z_{t+1}=Z_t$（时间退化）但边缘健康的 slow-feature collapse。纯 $\mathbb R$ 代数 / 有限 witness，不依赖测度论（`lake build` 通过、无 `sorry` / 无新增公理）：

| 断言 | 定理 | math.md |
|------|------|---------|
| $\mathcal L_{\mathrm{repel}}=\sum_t\|z_{t+1}-z_t\|^2$ 非负 | `roughness_nonneg` | §2.2.15.5 |
| 零集刻画：$\mathcal L_{\mathrm{repel}}=0\iff \forall t,\ z_{t+1}=z_t$（时间退化） | `roughness_eq_zero_iff_const`（$d$ 维）；标量版 `roughness_d1_eq_scRoughness` | §2.2.15.3 / §2.2.15.5 |
| 含时变（$\exists t,\ z_{t+1}\ne z_t$）⇒ $\mathcal L_{\mathrm{repel}}>0$ | `roughness_pos_of_variation` | §2.2.15.5 |
| 屏障方向：$\lambda<0$ 时含时变表征严格优于时间常数（塌缩）表征 | `barrier_prefers_variation` | §2.2.15.5 |
| **SFC-1**：边缘多重集相同但 $\mathcal L_{\mathrm{repel}}$ 不同（witA=[0,1,0]、witB=[0,0,1] ⇒ 边缘多重集相等、$\Delta$ 分别 =2 / =1）⇒ 仅依赖边缘多重集的损失（含核）无法区分时间退化 | `witA_roughness` / `witB_roughness` / `witA_marginal` / `witB_marginal` / `multiset_perm_eq` / `witness_same_marginal_diff_roughness` / `witness_d1_diff_roughness` | §2.2.15.4 |
| **SFC-1 批量版**：每条样本时间恒定（分别取常数 0 / 1）⇒ 样本内 `scRoughness` =0 但交叉样本方差 =0.25>0 ⇒ 边缘正则判健康、时间维漏检（直接对应项目实测 regime） | `colSamples_each_roughness_zero` / `colSamples_cross_var_pos` / `cross_sample_blind_spot` | §2.2.15.4 |
| hinge 下界 $\sum\max(0,\tau-\|\Delta\|^2)$：时间退化（$\|\Delta\|^2=0<\tau$）⇒ $T\tau>0$ 检出 | `hingeRoughness_pos_when_const` | §2.2.15.6 |
| hinge：健康慢变 $\forall t,\ \|\Delta z_t\|^2\ge\tau$ ⇒ =0 不惩罚（与 §3.13 慢特征保护兼容，不 strip episode identity） | `hingeRoughness_zero_above_threshold` | §2.2.15.6 / §2.2.15.7 |
| hinge 非负 + 关于 $z$ 连续（$\max(0,\cdot)$ 连续，无量化瓶颈）⇒ 保 §2.6 $Z$ 连续契约 | `hingeRoughness_nonneg` / `hingeRoughnessFinD_continuous` | §2.2.15.6 |
| 小 batch 友善：批量 $\mathcal L_{\mathrm{repel}}$ 按序列分解，塌缩 floor 不随 batch 缩小（区别于 gauss / cov 的批协方差秩亏） | `batchRoughness_zero_iff` | §2.2.15.5 |

**结论**：SFC-1 的有限 witness 精确刻画现有体系在**条件轴**上的盲区——与 §2.2.12（阶数轴：二阶不可区分但核 MMD 可区分）、§2.2.13（谱轴：二阶谱不可区分但核谱可区分）形成互补三联，本节补全第三轴（边缘含核不可区分但时间维可区分）。SFC-2 证明 time repulsion 是作用在**时间维联合律**上的有效 barrier，正交于全部边缘正则，必须与边缘正则叠加（单独使用任一方都有盲区）。hinge 变体把纯 $\mathcal L_{\mathrm{repel}}$（会惩罚健康慢变、与 §3.13 冲突）改造成只惩罚帧间差分**过小**的下界，与慢特征保护兼容且保 $Z$ 连续。**诚实边界**：只形式化了「区分方向」的代数核心，「时间退化 ⇒ $I(Z;Y)=0$」的信息论完备方向需测度论（同 §1.0 的证明边界，以 prose 记录，不夸大为已形式化）；hinge 最优 $\tau$、权重平衡、是否引入训练不稳定需实验验证（落地门禁 §2.2.15.10 步骤 3 / 4，未做 ⏳）；不替代跨模态对齐（§2.2.15.8）。仅数学推导 + Lean 验证，**未落地模型代码**。完整推导见 math.md §2.2.15。

### 34. 多空间 M̄ 统一与位置条件 token 统计（§2.2.14.17–.20，DEV 候选）

`MbarSpaceUnification.lean` 只验证有限样本代数，不构成损失删除或层级下放的训练安全性证明：

| 断言 | 定理 | 边界 |
|------|------|------|
| gauss Frobenius = 对角 gauss + 总体口径非对角 cov | `gaussFrobenius_eq_diagGauss_add_offDiagCov` | 逐点恒等式；要求同一 `1/n`、`1/d` 与权重；当前 `cov_from_moments` 的 `n−1` 口径需换算 |
| var/escape 不与 gauss 等价 | `var_not_equivalent_to_gauss` | 引用 σ=2 时 var=0、gauss≠0 的 witness；不是训练动力学比较 |
| M̄ 历史使“当前常数块均值路径零导数”失效 | `mbar_constant_current_block_mean_path_has_nonzero_deriv` | 仅对聚合均值路径求导，不是完整 `dL/dX` 或编码器参数梯度 |
| 全局 token Gram = 位置内 Gram + 位置均值组间项 | `globalTokenGram_eq_within_add_between` | 等样本数 `b`；变 `n_l` 的跨块合并由 V1 另证 |
| `B=1` 时位置内 Gram 恒零 | `withinPositionGram_batch_one_zero` | 严格单样本 window 无位置内离散度信号；`g>1` 需另有 window 历史 |
| 固定位置模板可让全局总体方差为 1、位置内为 0 | `fixedPositionWitness_global_variance_one` / `fixedPositionWitness_within_zero` | 仅说明全局协方差健康不等于样本特异变化；不证明位置内目标足够或必要 |
| V1–V2：变 `n_l` 两块 Chan 合并，允许任一侧空块；逐位置求和得总 W | `vb_jointAtMean_eq_chan` / `vnl_total_joint_eq_mergedW` | 独立 `Fin nA`/`Fin nB` 索引；零计数分母 `max(nA+nB,1)`；不是 pad 内核实现 |
| V3：token 加权总 W 精确合并 | `vnl_tokenWeighted_merge_exact` | 分母为 `max(Σ_l n_l,1)`；只需聚合 W，不代表位置等权 |
| V4：位置等权精确合并 | `vnl_equalWeighted_merge_exact` | 必须先更新每个 `W_l,n_l`，再按 `n_l≥2` 的活动位置重新归一化 |
| V5：逐位置 `n_l` + 总 W 不足以恢复位置等权 | `vnl_aggregates_insufficient_for_equalWeight` | 相同 `n=(2,3)`、相同 `ΣW=5`，不同逐位置 W 给出 1 与 7/6；需 `O(Ld²)` 逐位置矩阵或等价状态 |
| V6：DDP 多 rank 全局组间项 | `rv_joint_eq_within_add_between` | 各 rank `n_r` 可不同/为 0；不验证 all-gather 通信、detach 或梯度代码 |
| Q1：`q` 等于有效位置的保序枚举下标 | `contentQ_contentIndex` | 排他 cumsum → canonical 槽号；不验证具体 GPU kernel |
| Q2/Q3：左右 pad 计数、物理位置和 canonical 内容一致 | `rightPadded_contentCount` / `leftPadded_contentCount` / `rightPadded_contentIndex` / `leftPadded_contentIndex` / `left_right_padded_contentAt_eq` | 只保证索引与收集一致，不保证编码器 `Z` 对 pad 不变 |
| 全 pad / 空内容无内容槽 | `contentCount_eq_zero_iff` | 实现需走零计数旁路 |
| Q4：packing 不能只用 `q` 作全局序列身份 | `packing_q_needs_sequence_id` | per-sequence 用 `(sequence_id,q)`；跨序列相对位置桶需另行明确 |

完整设计、秩上界、真实 pad/DDP 接入待办和逐层显存估算见 [DEV §2.2.14.17](../math/dev.md#sec-2.2.14.17) 与 [§2.2.14.18](../math/dev.md#sec-2.2.14.18)。[§2.2.14.19](../math/dev.md#sec-2.2.14.19) 的任意序列组分解/矩形互协方差合并仅引用上述双线性核作为代数依据，尚无独立 Lean 封装；[§2.2.14.20](../math/dev.md#sec-2.2.14.20) 的更新响应框架没有动力学或收益定理。二者均未修改模型或训练代码。

### 35. Encoder Z 的 pad 不变：当前反例与条件性证明（§2.2.14.22）

`Encoder/EncoderPaddingInvariance.lean` 不把“pad 不变”强加给当前模型，而是区分：

| 断言 | 定理 | 边界 |
|------|------|------|
| 当前绝对物理位置编码可使同一内容在左右 pad 下得到不同表示 | `absolute_position_not_padding_invariant` | 长度 2、内容 0、位置向量 `(0,1)` 的有限反例；不是完整主干唯一反例 |
| 内容安全层的有限复合保持有效槽一致 | `compContentSafe` / `fold_contentSafe` | 每层必须满足 `ContentSafeOp`；不自动证明注意力/SSM 实现安全 |
| SSM 无效项跳过且保持状态时，过滤无效项不改变有效扫描输出 | `scanSkipPad_filter_invalid` | “置零但仍更新状态”不满足前提 |
| masked mean 只依赖有效内容；全 pad 走零计数分支 | `maskedMean_content_invariant` | 注意力池化另需 `ContentSafePool` |
| 左右 pad 的 canonical 嵌入与内容位置一致 | `left_right_canonicalEmbed_eq` | 复用 Q3；不保证原物理布局或编码器已完成 canonical 化 |
| 条件性有效 Encoder \(Z\) 与 pooled 不变 | `left_right_encoder_z_eq` / `left_right_pooled_eq` | 同一内容、同一位置函数、同一安全层链/池化；不覆盖 pad 槽、下游 logits、训练收益或 kernel 实现 |
| A1/A2：pad key 权重为 0；有效 key 权重和为 1 | `maskedAttention_weights_masked_keys` / `maskedAttention_weights_sum_one` | 显式 softmax；实际 SDPA bool mask 与数值实现需运行时验证 |
| A3/A5：空有效集合零权重、全 pad mean 为零 | `emptyValid_normalizer_zero` / `maskedMean_all_invalid_zero` | 实现中的全 pad attention 有限回退只用于避免 NaN，pool/readout 随后归零 |
| A4：变长 source/query cross-attention 内容安全 | `maskedCrossAttention_content_safe` | \(n_q,n_s\) 独立；score/value 只在有效 source 上相同；不是 M4 代码已实现 |

完整实现门禁见 [DEV §2.2.14.22](../math/dev.md#sec-2.2.14.22)。本节只记录数学证明；文本编码实现状态见 `math/current-contract.md` 与 `Architecture.md`。

## 数值校验结果

`lake build` 的 `#eval` 输出与 `norm_num` 精确结果：

| 量 | math.md 值 | Lean 计算结果 | 判定 |
|----|-----------|--------------|------|
| $24\log_2 77$ | 150.40 bit（式 (2)） | `150.402877` | ✅ |
| $Ld = 24\cdot 32$ | 768 | `norm_num` | ✅ |
| $\|\mathcal{V}\|^L = 77^{24}$ | — | `1887023914800623499934622000276222741687622241` | ✅ |
| $768\log_2 100$ | ≈ 5102 bit（式 (4)） | `5102.481554` | ✅ |
| $\frac12\log_2(2\pi e)$ | ≈ 2.047 bit（式 (26)） | `2.047096` | ✅ |
| $768\cdot 2.047$ | ≈ 1572 bit（式 (26)） | `1572.169409` | ✅ |

## 发现的问题

### 问题 1（数值笔误）：`150.85` 应为 `150.40` — ✅ 已于 2026-12-04 核实解决

当前 math.md 已统一为 `150.40`，下引旧段落仅保留为历史记录，行号也已随文档变化：

> 例如 $\delta = 10^{-2}$ 时 $Ld\log_2 100 \approx 5102$ bit，远超 (2) 的 **150.85** bit。

但式 (2)（第 244 行）与式 (3)（第 251 行）均为 **150.40** bit，且
$24\log_2 77 = 150.402877\ldots$。`150.85` 是笔误，应改为 `150.40`。

### 问题 2（量化表述不够严格）：命题 3.1 的"任意精细分辨率"

命题 3.1 与式 (6) 写 $H(Z_\delta \mid T) > 0$，其严格成立依赖 $\delta$ 足够小：

- 对**固定**的 $\delta$，若 $\delta$ 较粗（量化网格很粗），$T$ 可能完全确定 $Z_\delta$，
  此时 $H(Z_\delta\mid T)=0$，式 (6) 的最后一步 $>0$ 不成立。
- 正确表述应为「存在 $\delta_0$，使所有 $\delta<\delta_0$ 有 $H(Z_\delta\mid T)>0$」，
  或写成极限 $\lim_{\delta\to 0}H(Z_\delta\mid T)=+\infty$。论证依据是式 (4)：
  $H(Z_\delta)\to\infty$ 而 $I(Z_\delta;T)\le L\log_2|\mathcal{V}|$ 有界。

### 问题 3（离散/连续熵混用）：式 (4) 是渐近式

式 (4) 的 $H(Z_\delta) \approx h(Z) + Ld\log_2(1/\delta)$ 把离散量化熵 $H$ 与微分熵 $h$
并列，只有高分辨率极限下成立。严格写应是

$$H(Z_\delta) - Ld\log_2\frac{1}{\delta} \;\xrightarrow{\delta\to 0}\; h(Z).$$

对连续 $Z$，$h(Z\mid T)$ 可为负，所以"正条件熵"的直觉必须落在**量化后**的
$H(Z_\delta\mid T)$ 上，而非 $h(Z\mid T)$。这是文档中 $H$ 与 $h$ 的记号切换点，建议显式标注。

### 问题 4（未形式化的部分：连续测度论；有限离散核心已补全）

以下**连续 / 测度论**内容在本形式化中未机械化（mathlib 暂无相关库），作为已知标准结果标注；**有限离散核心已补全**：

- ✅ **式 (5) 数据处理不等式** $I(Z_\delta;T)\le I(Z;T)$（有限确定信道）：已由 `LeanMath/InfoTheory/DataProcessing.lean` 的 `data_processing_inequality` 形式化（经条件熵粗化 $H(X\mid Y)\le H(X\mid f(Y))$，由 $-x\log x$ 凹性 + Jensen）；弱式 $I(Z_\delta;T)\le H(T)$ 同文件已证（互信息非负 / 不超过边际熵）。
- ✅ **命题 12 的条件数据处理不等式**（§8.4 式 55，$s^{\mathrm{cross}}\le s^{\mathrm{intra}}$）：已由 `LeanMath/InfoTheory/ConditionalDPI.lean` 的 `conditional_data_processing_with_context` 形式化——在条件独立 $X_m\!\perp\!\!\!\perp X_{m'}\mid W$（式 51，目标 $Y$ 决定共同原因 $W$）下 $I(X;Y\mid Z,C)\le I(X;Y\mid Z)$。**该条件独立前提不可省**：XOR 反例（$X,Y$ 独立、$C=X\oplus Y$）中 $I(X;Y)=0$ 但 $I(X;Y\mid C)=1$，即一般情形下条件集扩大反而增大互信息；同文件给出此反例。math.md §1.0 对照表命题 12 行、§8.4 状态注记、§3.11 horizon 显著性互信息版均已同步。
- ⚠️ **式 (8)–(12) 率失真理论、式 (7) MMSE 下界、连续实值潜变量的互信息**：连续源 / 测度论与微分熵的范畴，mathlib 暂无相关库，未展开；命题 3 / 命题 12 的连续推广仍属此列。

### 问题 5（命题 1 的「任意精细分辨率」过强，且双向措辞需收紧）

math.md 第 219 行命题 1 断言「对**任意**有限字母表的确定性 $g$，在**任意**精细分辨率
$\delta$ 下 $H(Z_\delta\mid T)>0$」。形式化显示这个断言**过强**，需要两处收紧：

1. **「任意精细分辨率」不成立**：有损性本质是**计数条件**（码本 $|\mathcal V|^L$ 不足以区分
   源集 $|\operatorname{supp}Z_\delta|$），而非对任意 $\delta$ 的无条件结论。当 $\delta$ 尚不
   精细（$|\operatorname{supp}Z_\delta|\le|\mathcal V|^L$）时，$g$ 可以是单射，此时
   $H(Z_\delta\mid T)=0$。正确的量化说法是「存在 $\delta_0$，使所有 $\delta<\delta_0$ 有
   $H(Z_\delta\mid T)>0$」（即本文「问题 2」的同一结论，此处从计数侧独立给出）。
2. **「有损性 ⟺ 码本更小」的双向措辞需收紧为单向**：形式化证明的非平凡方向只有
   `card β < card α ⟹ g 非单射`（鸽笼原理）。反方向**不成立**——`LeanMath/InfoTheory/Lossy.lean` 给出反例
   `Function.const false : Bool → Bool`：非单射但 $\operatorname{card}\beta=
   \operatorname{card}\alpha$。故文档若把命题 1 写成「有损当且仅当码本更小」，需改为
   「码本严格更小 ⟹ 有损」这一单向结论，或补充「源集有限且码本更小」这一前提。

### 问题 6（§3.7.3 谱夹层强于 §3.7.1 收缩条件，二者不可混用）

§3.7.1 的收敛条件是**谱半径** $\rho(J)<1$；§3.7.3 的谱夹层是**逐维**
$\delta<\tilde a_{h,i}<1-\gamma$（$\delta>0$）。二者在**一般矩阵**下不等价：

- $\rho(A)<1$ 允许特征值落在 $(-1,0)$（负特征值），这对应**振荡收敛**（轨迹来回摆动而非
  单调收缩）；谱夹层 $\delta>0$ 的下界把这类负特征值**排除**了。
- 谱夹层只对**对角矩阵** $\tilde A_h=\operatorname{diag}(a_h)$ 成立（此时特征值 = 对角元），
  且它蕴含 $\rho(\tilde A_h)<1-\gamma$；但 $\rho<1$ 本身**不蕴含**逐维下界 $\delta>0$。

math.md 第 1210 行「逐维 $\delta<\tilde a_{h,i}<1-\gamma$（等价于 $\rho(\tilde A_h)<1-\gamma$
且 $\min_i\tilde a_{h,i}>\delta$）」的「等价于」**在对角情形下成立**（因为对角时
$\rho=\max_i|\tilde a_{h,i}|$ 且全部为正 ⟹ $\rho=\max_i\tilde a_{h,i}$），但应显式标注
「对角矩阵」前提：对非对角/非对称 $\tilde A_h$，$\rho<1$ 与逐维夹层是两个**不同强度**的
条件，谱夹层更严（额外排除负特征值与过小收缩）。建议在 §3.7.3 明确：谱夹层是「收缩条件 +
禁止一步塌缩（$\delta$ 下界）」的**并集约束**，而非 $\rho<1$ 的等价重写。

（已由 `LeanMath/Reasoning/SpectralSandwich.lean` 的 `sandwich_strictly_stronger_than_rho_lt_one` 形式化验证：谱夹层严格强于 $\rho<1$——夹层 ⟹ 迭代趋于 0（`contracting_implies_iterates_tendsto_zero`），且存在 $\rho(A)<1$ 但不满足夹层的有限 witness（`exists_contracting_not_sandwich`）。math.md §1.0 对照表 §3.7.3 行已标 ✅。）

### 问题 7（命题 7 / 8 / 9 是设计/诊断断言，非可形式化定理）

命题 7（描述/推理角色由网络自推断）、命题 8（创新序列白噪声 ⟺ 模型充分）、命题 9（推理的
表征空间内禀性）属于**架构设计约束 / 经验诊断判据**，而非可由纯数学推导证明的定理：

- 命题 7 断言 $h$ 落在「读/改」两端决定角色，依赖**网络实际学到的表征**，无法脱离训练
  分布与优化动力学作纯符号证明；
- 命题 8 的「创新白噪声 ⟺ 充分模型」是统计诊断（需对 $e_t$ 的自相关/偏置作假设检验），
  其「⟹」方向成立（充分模型 ⟹ 白噪声）可证，但「⟸」方向是经验启发；
- 命题 9 是**可解释性立场**（token 化是接口而非推理环节），不是数学命题。

本目录对这些命题**未机械化**（区别于命题 1/2/10/11 的离散核心），如实标注为设计断言。
若文档需要，可把命题 8 的「⟹」方向（充分模型 ⟹ 创新白噪声）作为一条可证命题补进
`LeanMath/InfoTheory/Lossy.lean` 的统计扩展，但这已超出当前 mathlib 的信息论能力范围。

### 问题 8（§4.1.7 的「O(‖v‖²)」需 C² 光滑性，两条公理只给出一阶 o(‖v‖)）

math.md §4.1.7 写 `exp_z(v) = R_z(v) + O(‖v‖²)` 与「每步偏差 O(‖Δt·v‖²)」。但
`LeanMath/Decoder/Retraction.lean` 形式化的两条公理（`R(0)=z`、`dR(0)=id`，仅要求 Fréchet 可微）**只蕴含**
一阶一致 `R(v)=z+v+o(‖v‖)`（`first_order_consistency`），不蕴含二阶界。要从
`o(‖v‖)` 升级到 `O(‖v‖²)`，需要 retraction 至少 `C²`（或 `C¹` 且导数 Lipschitz），使
Taylor 余项被二次项控制——这是标准事实，但**不在两条公理之内**。

**修正建议（面向 GPU 友好近似）：把「每步偏差 O(‖Δt·v‖²)」拆成两类正交误差、分两档
retraction 表述，而不是合并成一句：**

1. **截断误差（随 Δt→0 消失）**：对**光滑** retraction（含线性投影 `R_z(v)=z+P_z v`），
   Taylor 余项给出 `R_z(v)=z+v+O(‖v‖²)`，故每步 off-manifold 偏差 `O(Δt²)`、可被 reflow
   吸收。前提是 retraction 为 `C²`——两条公理只给 `o(‖v‖)`。
2. **量化误差（不随 Δt→0 消失）**：**硬 argmax** 投影 `E(g(z+v))` 在 Voronoi 胞内是常数
   （`dR=0`）、跨胞界是 O(1) 跳变，既非 C² 也不一阶一致，其「每步偏差」是 **O(1) 量化跳变**，
   只能靠增大 `|𝒱|`/`d` 或软量化（FSQ/温度退火，§4.2(f)）压小，**不能**靠减小 Δt 或 reflow 消除。

建议 §4.1.7 结论句改为：「光滑 retraction（线性投影）把 off-manifold 偏差压到每步 O(Δt²)、
可被 reflow 吸收；硬 argmax 读出引入的是 O(1) 量化地板（码本分辨率），二者是正交的两类
误差，不应合并成同一句『每步 O(Δt²)』」。

### 问题 9（§4.1.7「投影 retraction」是 retraction 需光滑子流形前提，本目录只机械化代数核心）

§4.1.7 断言 `R_z(v)=E(g(z+v))` 是 retraction。`LeanMath/Decoder/Retraction.lean` 已机械化其**代数核心**：
幂等 `π∘π=π`（`IsProjection`）、基点 `R_z(0)=z`（当 `π z = z`）、像落在不动点集
`π(R_z v)=R_z v`（`projectionRetraction_lands_on_manifold`）。但「`dR_z(0)=id`」这条
`fderiv_id` 公理要求 `π=E∘g` 是**光滑**投影到子流形 `M=Fix(π)`、且 `dπ(z)` 在切空间
`T_zM` 上为恒等——这属于子流形/横截性范畴，本目录**未机械化**，且对离散 argmax 量化器
`g`（分段常值、不可微）该光滑前提天然不成立。更严重的是：硬 argmax 的 `E(g(z+v))` 是
**分段常值**（胞内 `dR=0`、胞界跳变），连一阶一致都不满足（导数在胞内恒为 0，不是 id）。

**修正建议（面向 GPU 友好近似）：把「自然 retraction = 投影（decode–reencode）」改为两层，**
并已用 `linearProjectionRetraction_fderiv` / `linearProjection_idOnImage` /
`linearProjectionRetraction_eq_euclidean_of_id` 三条定理机械化：

1. **连续流的候选软投影（代数核心已证，真实 retraction 桥接未证）**：Lean 的
   `R_z(v)=z+P_zv` 只假设任意连续线性幂等 `P`，证明导数为 `P` 且在 `P` 自身像上恒等。
   若进一步设定并证明 `P_z=J_D^+J_D`、`T_zM=im J_Dᵀ`，并把 `v` 限制到该像空间，才能称为
   token 区分切空间上的一阶 retraction；这些矩阵伪逆、秩/切空间和真实流形前提未在 Lean 中完成。
   秩界 `rank(JᵀJ)≤min(|𝒱|,d)` 另由 `rank_pullbackMetric_le_min` 证明。
2. **硬 decode–reencode 的职责**：`E(g(z+v))` 是**离散读出/锚定**（snap-to-codebook），保证
   落在可解码点上，但它是分段常值（胞内 `dR=0`、胞界跳变），**不是** retraction；应定位为
   「最终生成 token 的离散化」（§4.2(f) 的 argmax/FSQ），而非连续流的每步映射。

建议 §4.1.7 把「投影 retraction」明确为「**切空间正交投影（软）** `R_z(v)=z+P_z v`」，并把
`E(g(z+v))` 改述为「离散读出/锚定」，避免把分段常值的硬量化当作一阶一致的 retraction。
这样「欧氏 FM + 软投影」才是最小 GPU 友好的 RFM 近似：连续流每步用 `z←z+P_z v`（O(1)、
秩 r≤min(|𝒱|,d)），只在最后读出一步做硬 argmax。

形式化确立的两条不变式——(a) 码率上界 $H(T)\le L\log_2|\mathcal{V}|$；(b) 分解
$H(T)=I(T;Y)+H(T\mid Y)$——指向以下效率方向：

1. **直线路径 + 一步/少步蒸馏（降低串行深度）**
   OT/直线路径下速度场 $u_t = z_1-z_0$ 与 $t$ 无关；若训练 $v_\psi$ 逼近常数速度，
   Euler 离散**一步即精确**。N 步残差来自 $\partial_t v_\psi\ne 0$。因此「reflow →
   consistency/LCM/DMD」的方向可把串行步数从 ~50 压到 1–4，是式 (3) 之外的纯计算收益。

2. **压缩语义瓶颈 $Y$、缩小潜空间维度 $d$（降低率失真成本）**
   式 (11) 的视觉码率 $\frac{Ld}{2}\log_2\frac{\sigma^2}{D}$ 与维度 $d$ 成正比。若先学一个
   低维语义因子 $Y$（即式 (15) 中的 $Y$），只在 $Y$ 上做流匹配，$d$ 从 768 降到语义流形
   本征维，代价按比例下降；措辞部分交给离散头，不再走连续流。

3. **并行离散读出（MaskGIT 式），串行深度 $L\to O(\log L)$**
   $T=g(Z)$ 逐 token argmax 需要 $L=24$ 个串行步。信道只需 $\le|\mathcal{V}|^L$ 个码字，
   与生成顺序无关；改用掩码并行预测可把串行步数降为 $O(\log L)$，而码率上界不变。

4. **按语义重要度分配码率（降低有效 $L$）**
   式 (10) 的失真地板 $D^\star$ 由 $L\log_2|\mathcal{V}|$ 决定。对无语义贡献的 token
   （标点、语气、冗余指代）用更短目标或共享码本，把码率集中到 $I(T;Y)$，可在不损语义
   的前提下压低 $D^\star$。

5. **单一连续-离散联合流（消除两阶段量化间隙）**
   当前「流 → argmax」两阶段在式 (16) 的线性打分处引入量化失配。改为在 logits 空间上做
   单条流、把离散瓶颈并入流的末端，可减少一次重建失真、并进一步减少串行步。

6. **线性注意力 / Mamba 替代 $O(L^2)$ 自注意力**（§3.6(g) 已提及，纯计算效率，不改变信息论结论）。

### 问题 10（§2.9 CARO：复杂度 / GPU / softmax 近似 / 「超越 Mamba」均为设计断言，未形式化）

`LeanMath/Encoder/AssociativeMemory.lean` 机械化的是 CARO 的**代数恒等式与收敛性**（任意域 `K`、模 `V`、
双线性型 `B`），但以下断言**未在 Lean 中形式化**，属设计分析，需实测或额外理论：

1. **复杂度 `O(·)`**：§2.9.3 的五维复杂度表（训练计算/显存、推理单步/总耗/显存）是渐进
   分析；复杂度不是 mathlib 已机械化的对象，常数因子、kernel 融合、真实墙钟时间需实测。
2. **「超越 Mamba」的经验断言**：Mamba 长程 needle 检索弱、CARO 内容寻址更强，是基于机制
   的判断，未做基准实测；在特定数据/超参下可能不成立。
3. **softmax 匹配质量（kernel caveat）**：(CARO-1) 对任意双线性 `B` 精确成立，但 `B` 等价于
   线性注意力核；要达到 softmax-attention 质量需正核近似（`exp(k·q)` 等），这是工程近似，
   近似误差未形式化。
4. **GPU 落地**：CARO 的并行扫描复用 §2.6/§3.7.3 的同原语，但实际 kernel 实现（Triton/pscan）、
   bf16/AMP、`torch.compile` 融合均未在本目录验证。

形式化与未形式化的边界在 math.md §2.9.6 与 §1.0 对照表中如实标注，不把设计断言伪装成定理。

### 问题 11（§2.10 Looped Encoder：非线性表达力 / 「同参更深」泛化 / DEQ 数值稳定 / 常数因子仍为设计断言，未形式化）

`LeanMath/Encoder/LoopedEncoder.lean` 机械化的是回环编码器的**代数恒等式、参数计数、线性仿射误差、输入依赖性、
算子范数幂次界，以及抽象计数函数的 $O(\cdot)$**（`IsBigO`：朴素计数 $=O(T)$、定义为 1 的检查点/DEQ 计数 $=O(1)$、求值计数 $=O(T)$；
`trajectory_determined` 仅为轨迹确定性，不是检查点可重建性证明；DEQ 极限态收敛另证，见 §2.10.7 与 LoopedEncoder 第 6 节）。但以下断言**仍未在 Lean 中形式化**，属设计分析，需实测或额外理论：

1. **常数因子、墙钟与访存带宽**：抽象计数函数的 $O(\cdot)$ 已形式化，但真实显存、FLOPs 的常数因子、内存带宽、kernel 融合和 GPU 墙钟仍未验证，需实测。
2. **非线性表达力与「同参更深」泛化收益**：(LE-9) 只证明同深度下回环函数族 $\subseteq$ 前馈
   （容量代价）；「同参数预算下回环可加宽/加深并取得泛化收益」依赖宽度/迭代的渐近通用逼近
   论证与实测，未形式化。
3. **DEQ 隐式微分的数值稳定性**：§2.10.2 引用 §3.7.1 式 (25) 的隐式反传；不动点迭代的收敛
   速度、数值精度与重启策略是工程问题，未形式化。
4. **残差连接对梯度衰减的改善**：§2.10.4 提到残差把衰减从 $K^n$ 改善为 $(1+\|A\|)^n$ 可控范围，
   这是工程启发，未形式化；(LE-7) 只证了朴素线性雅可比的幂次界。
5. **真实 transformer 块的非线性**：本文件取块的线性骨架 $M$ 作分析对象（与 §2.9 / §3.7.3 一致）；
   非线性（softmax 注意力、MLP）的表达力与收缩性需额外论证或实测。

形式化与未形式化的边界在 math.md §2.10.7 与 §1.0 对照表中如实标注，不把设计断言伪装成定理。

### 问题 12（§3.10 Looped Z-Reasoner：常数因子 / 非线性表达力 / DEQ 数值稳定 / 状态依赖段 m 最优仍为设计断言，未形式化）

`LeanMath/Reasoning/LoopedZReasoner.lean` 机械化的是 Z 回环的**表达力包含（函数代数）、参数计数不等式、不动点对
偏移的单射性、算子范数幂次界、Neumann 级数极限、膨胀发散、串行深度递推与 big-O、不动点收敛**
（代数结论对任意域 `K` / 模 `V` 成立；分析结论对 `Filter.atTop` 成立，见 §3.10.7 对照表）。
但以下断言**仍未在 Lean 中形式化**，属设计分析，需实测或额外理论：

1. **常数因子、真实墙钟与访存**：`scanDepth = O(unrolledDepth)`（`scanDepth_isBigO_unrolled`，
   常数 1）只刻画渐进关键路径；真实墙钟还依赖 kernel 融合、PSCO 扫描原语的常数、batch 维度
   并行度与内存带宽，需实测。
2. **非线性 $\Psi_h$ 的表达力与「同参更深」泛化**：(LZR-6) 只证明状态依赖回环函数族介于全绑定
   与全独立之间（同深度的容量代价）；「同参数预算下回环迭代更深取得泛化收益」依赖宽度/迭代的
   渐近通用逼近论证与实测，未形式化。
3. **DEQ 隐式微分的数值稳定性与求解精度**：`reasoner_tendsTo_fixedPoint` 证明 $\|M\|<1$ 时
   迭代收敛到不动点，但收敛速度、隐式求解器（Anderson 加速 / 不动点方程残差）的数值精度与
   重启策略是工程问题，未形式化。
4. **状态依赖破坏不动点**：$h$ 未收敛时不存在 $Z^*=\Psi_h(Z^*)$，无法用 DEQ 隐式微分、$O(1)$ 显存
   收益丢失；状态依赖段 $m$（先展开 $m$ 步让 $h$ 收敛、再切 DEQ）的最优取值依赖训练动态，未形式化。
5. **$\operatorname{im}\Psi$ 逼近全独立的程度**：(LZR-6) 右包含只证「各步算子
   $\in\operatorname{im}\Psi$」可被前馈实现，未量化 $\Psi$ 的值域与全函数空间的差距；$\Psi$ 需多
   宽才能在 $N$ 步内表达任意算子序列，是容量/宽度的额外理论问题。
6. **真实块的非线性**：本文件取固定模式处的线性骨架 $M$（LZR-3）作分析对象（与 §2.9 / §2.10 /
   §3.7.3 一致）；非线性（softmax 注意力、MLP）的收缩性与表达力需额外论证或实测。

形式化与未形式化的边界在 math.md §3.10.7 与 §1.0 对照表中如实标注，不把设计断言伪装成定理。

### 问题 13（§2.6 自适应 λ：投影超梯度上升的收敛速率 / 步长 / 批内稳定性为设计断言，未形式化）

`LeanMath/Encoder/RhoCompress.lean` 机械化的是自适应码率控制的**代数不动点根基**——KKT 充分性、对偶超梯度方向、
投影更新不动点 ⟹ 互补松弛（纯实内积/代数，对任意决策集 $X$ 成立）。但以下断言**未在 Lean 中形式化**，
属优化动力学 / 工程实现，需实测或额外理论：

1. **投影超梯度上升的收敛速率**：$\lambda_t\leftarrow\max(0,\lambda_t+\eta(R(x_{\lambda_t})-R^*))$
   收敛到不动点的速率依赖凹对偶 $q(\lambda)$ 的 Lipschitz 常数与强凹性，是投影梯度法的标准结论，
   但 mathlib 暂无凸优化收敛库，未形式化（`update_fixedpoint_implies_cs` 只证「不动点满足 KKT」，
   不证「迭代到达不动点」）。
2. **步长 $\eta$ 与初值 $\lambda_0$ 的选择**：$\eta$ 过大震荡、过小收敛慢；$\lambda_0$ 影响暂态，
   均为超参，需在线标定。
3. **批内滑动均值的稳定性**：$R$ 用批内 $b_t$ 均值估计，小 batch 下方差大，需 EMA 平滑；平滑窗口
   与 $\eta$ 的耦合影响闭环稳定性，属工程问题。
4. **$\lambda$ 在线更新与 SGD 梯度的耦合**：内循环（极小化 $L(\cdot,\lambda)$）用 SGD 而非精确极小化，
   `IsMinimizer` 假设的是精确极小元；近似极小元下 KKT 充分性仍近似成立，但误差界未形式化。

形式化与未形式化的边界在 math.md §2.6 新增小节中如实标注（固定 $\lambda$ 是已实现的退化情形，
自适应 $\lambda$ 是本轮仅固化数学契约、后续可选实现），不把设计断言伪装成定理。

### 问题 14（§3.4.2 平稳性门控课程：$\varepsilon$ 阈值 / 阶段比例 / 梯度方差 / 门控等价性为设计断言，未形式化）

`LeanMath/Reasoning/Curriculum.lean` 机械化的是多阶段课程的**代数适定性根基**——目标漂移 ⟹ 最优解漂移 ⟹ 非 Cauchy（定理 1），及其对 $\Psi$ 改端 / Flow / $\rho$ 记忆的实例化和阶段链（定理 5），纯实代数，对任意漂移量 $\delta>0$ 成立。此外，`LeanMath/Reasoning/CurriculumDynamicGating.lean` 已把动态门控**规则**的安全性质（不误推进 / 前进性，见 math.md §3.4.2「指标动态门控（落地实现）」）形式化；下面未形式化的是门控的**阈值取值**与其它工程断言，而非规则本身。但以下断言**未在 Lean 中形式化**，属统计估计 / 优化动力学 / 工程实现，需实测：

1. **$\varepsilon$ 平稳阈值与滑窗**：用 EMA 漂移量 $\|\text{EMA}(Z_{\text{tgt}},t)-\text{EMA}(Z_{\text{tgt}},t-w)\|<\varepsilon$ 判定「$Z_{\text{tgt}}$ 已平稳」，$\varepsilon$ 与 $w$ 是超参；统计估计误差与有限样本下方差未形式化。
2. **阶段比例 / 回退上界最优值**：固定比例课程的 S1/S2/S3 步数比例是经验设定；动态门控下 S3 起点由 `drift_t<ε` 触发、最迟由回退上界 `t_max`（`curriculum_max_s1_frac`，默认 0.6）兜底，最优 `t_max` 依赖数据规模与收敛速度，未形式化。
3. **梯度方差与收敛速率**：定理 1 只证「非平稳 ⟹ 不适定（不收敛）」的必要性，不给出平稳后门控目标的收敛速率或梯度方差界；同时训练 vs 分阶段训练的 sample complexity 对比未形式化。
4. **损失权重门控与跳前向的梯度等价性**：实现上用 $p_{\text{anchor}}$ 缩放损失权重近似「单模态投喂」，与真正跳过某模态前向在梯度上的等价性未形式化（张量形状约束下的工程妥协）。
5. **共享主干下的 lr 比例**：`share_trunk=True` 时「锚低 lr / 新薄接口高 lr」的最优比例依赖实验，未形式化。

形式化与未形式化的边界在 math.md §3.4.2 与 §1.0 对照表中如实标注（定理 1–5、三实例化、以及动态门控规则的安全性质 `CurriculumDynamicGating` 是已证结论；阈值 / 比例 / 方差 / 等价性均标为〔设计断言〕），不把设计断言伪装成定理。

### 问题 15（§3.15 离散算子：算子族此前隐含「全连续」；胞内 Banach 已形式化补全）

`LeanMath/Reasoning/DiscreteOperator.lean` 把「离散算子」消歧为三种并机械化了核心分界（定理 A–E），但暴露 / 保留两处文档与形式化边界：

1. **此前算子族隐含「全连续」**：§3.9 把 $\Omega$ 定义为 $Z\to Z$ 的自映射幺半群（式 30，本身允许不连续映射），但 §3.7.1 / §3.10 围绕「收缩 $\rho<1$ ⇒ 全局 Banach 不动点」的论述实际只覆盖**连续**算子（`LipschitzWith.continuous` 的前提）。Kind 2 模式开关在决策边界不连续 ⇒ 不是 Lipschitz ⇒ 不进入该收敛保证（定理 E 的逆否）。math.md §3.15.5 已把这点作为**已知边界**显式标注：硬开关属于 $\Omega$ 的 $L_3$ 扩展，不享有 $L_2$ 收缩子族的全局不动点；胞内收缩 + 胞不变时才存在胞内不动点。
2. ~~**胞内 Banach 未形式化**~~ **已形式化**：「胞不变 + 各分支各自收缩 ⇒ 每个收缩分支在其胞内有唯一不动点」原在 math.md §3.15.5 以 prose 声明，现由 `LeanMath/Reasoning/CellBanach.lean` 的 `cell_fixedPoint_of_continuous_sel`（及纯度量版 `cell_fixedPoint`）给出胞内版本 Lean 证明（定义「胞」与「胞不变迭代」，连续选择 + 各分支胞内严格收缩 ⟹ 胞内唯一不动点）。§1.0 对照表中该行已标 ✅。

### 问题 16（§2.11 跨模态对齐：B 的闭环动力学收敛 / $\hat W$ 充分性 / 步长选择为设计断言，未形式化）

`LeanMath/Encoder/ModalityAlignment.lean` 机械化的是三个方向的**代数根基**——保秩、光滑、Bures 界（A）；$\rho$ 作用域与 KKT 结构保持、反馈符号（B）；共享 $\lambda$ 不可行 witness、块对角 KKT、不动点⇒互补松弛（C）。但以下断言**未在 Lean 中形式化**，属优化动力学 / 表征理论 / 工程实现，需实测或额外理论：

1. **方向 B 闭环动力学的收敛性**：`feedback_sign_consistent` 只证「塌缩→保留更多」的符号方向（单调比较），不证序列 $s_m^{(t)}$ 收敛到健康区间、也不证无振荡。$\epsilon(s)$ 调制构成带延迟的反馈环（$s$ 由上一步 $Z$ 统计估计，$\epsilon$ 影响当前 keep，keep 又影响 $Z$），其稳定性依赖 $\kappa$ 与估计平滑窗口，是控制论标准问题但未机械化。
2. **统一方案 D 的 $\hat W$ 充分性**：共享低维序列级摘要 $\hat W$ 作为 $\rho$ keep / 反塌缩 / 分布匹配 / 码率预算的公共坐标——「$\hat W$ 保留了足够统计量使四类决策不丢信息」是信息论 / 充分统计量断言，依赖 $\hat W$ 的维度与构造，未形式化（math.md §2.11.4 标为设计断言）。
3. **步长 / 速率选择**：$\kappa_m$（B 调制增益）、$\eta_m$（C 对偶步长）、A 的方差谱匹配学习率，以及三者与 SGD 主梯度的耦合比例，均为超参，需在线标定；小 batch 下 $s_m$ 估计方差与闭环稳定性的耦合未形式化。
4. **方向 A 的目标谱 $\bar\sigma$ 选取**：$\bar\sigma$ 取共享几何均值 / 中位数 / 健康模态锚点各有 trade-off，未形式化；A 只证「对齐到任意固定 $\bar\sigma$ 压缩两模态 Bures 距离」，不证哪个 $\bar\sigma$ 最优。

形式化与未形式化的边界在 math.md §2.11.5 / §2.11.6 与 §1.0 对照表中如实标注（9 条定理为已证结论；收敛性 / 充分性 / 步长均标为设计断言），不把设计断言伪装成定理。

## 复现

```bash
cd lean-math && lake build
```

（Lean 4.36.0 + mathlib，见 `lean-toolchain`。全部模块——含纯 Lean 的
`FixedPoint` / `Semigroup`——均由 `lake build` 一次编译验证，无 `sorry`/`axiom`。）
