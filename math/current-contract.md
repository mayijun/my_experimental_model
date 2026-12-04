# 现行架构数学契约（默认入口）

> 本文件是修改模型、损失、训练调度或采样过程前的**最短数学入口**。它只概括当前仍在执行路径上的机制；详细推导按 § 编号读 [active.md](active.md)，仍有潜力的候选与开放问题读 [dev.md](dev.md)，已否定或纯历史理论读 [archive.md](archive.md)。
>
> **实现优先级：** `model/config.py` 的字段与 preset、实际训练入口、`model/` 和 `training/` 源码决定运行事实。本文件记录截至 2026-12-04 的核对结果；若与源码冲突，先以源码为准并修正文档，不得为迁就旧公式而改代码。字段默认值还可能被 preset、CLI 或 checkpoint 配置覆盖。
>
> **证明边界：** “Lean 已证”只限于相应命题及其前提，不等于完整架构、训练收敛或 GPU 实测有效。全量命题对照见 [§1.0](active.md#sec-1.0) 和 [lean-math/README.md](../lean-math/README.md)。

## 1. 不可破坏的框架前提

1. 主表征为连续的 \(Z\in\mathbb R^{L\times d}\)。不得在 \(Z\) 内引入 FSQ/VQ/RVQ、离散码本或硬语义量化瓶颈；离散 argmax 只允许出现在 token 读出端，文本输入的 tokenization 不属于 \(Z\) 内量化。
2. 原 token 层 \(\rho\) 压缩、私有模态记忆 \(M\)、自适应码率控制均已移除。当前 token 管线不按 \(\rho\) 丢 token；累积矩记忆 \(\bar M\) 只提供统计量，不压缩或丢弃 token。
3. 训练与推理解耦：推理不写入 `memory_bank`，不依赖 batch 内或历史统计。
4. 小 batch 是正式运行条件。二阶统计使用跨 microbatch 的窗口矩或固定解析锚；不得把增大 batch 当作正确性的唯一前提。
5. 最终结构必须有小 batch 与 GPU 友好路径，优先 SDPA、关联扫描、`torch.compile`、bf16/AMP 和梯度检查点。GPU-only 依赖应保持可选，CPU tiny/small 仍可运行。
6. 修改结构、损失、表征或采样前，必须先在 `active.md` 完成对应推导并通过所需 Lean 核心命题；否定结论不得绕过。流程见 [AGENTS.md](../AGENTS.md)。

## 2. 当前主链路

### 2.1 编码与 JEPA

- 图像/文本各有在线编码器 \(E_\theta\) 与 EMA 目标编码器 \(E_\xi\)；目标侧 `no_grad` 且不参与反向。
- 上下文 \(x_c\) 经在线编码器和预测器得到 \(\hat z=P_\phi(E_\theta(x_c))\)，目标为干净输入的 \(z_y=E_\xi(x)\)，基础损失为
  \[
  \mathcal L_{\mathrm{JEPA}}=1-\cos(\hat z,z_y).
  \]
- 图像默认使用块掩码，文本使用位置/span 掩码；另有本模态重建、跨模态双向重建和交叉掩码预测。
- 默认读出为可学习 query 的 attention pooling（`readout_pool="attn"`），不是均值池化；文本 padding 不参与有效注意力。
- 默认软对齐为 DINOv3 路径，可选 InfoNCE/BYOL/DINO；`align_normalize=True` 时对齐损失使用归一化表征，使软对齐主要约束方向。具体公式以 [alignment.py](../model/alignment.py) 与 [§3.4](active.md#sec-3.4) 为准。
- 冻结初始化锚 \(f_0\) 用于 `cls_readout` 与 Gram-anchoring；它不是 EMA 目标，也不随训练更新。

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

- `window` 在每个 optimizer step 内累积 microbatch，提供有效样本数 \(B_{\mathrm{eff}}\)；历史侧 detach，只有当前 microbatch 的 \(C\) 等统计量带梯度（M2）。
- `ema_fast` / `ema_slow` 默认 \(\alpha_f=0.1,\alpha_s=0.01\)，供 Adapt-M5、可选 Δ 课程门控及离线诊断。默认 `adapt_gate_enabled=False`、`curriculum_use_mbar_delta=False`，所以它们不自动改变损失或课程推进，也不逐空间写 TensorBoard 曲线；需要时用 [diag_mbar.py](../dev/diag_mbar.py) 检查 checkpoint。
- `eval`/推理只返回当前 batch 统计，不读不写历史（M4）。
- `calib` 与 `set_calibration` 接口仍保留，但训练入口没有周期性刷新校准时，不应当作默认已启用机制。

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
| `spectral_reg="bures"` | \(\frac1d\sum_i(\sqrt{\max(\lambda_i,\epsilon)}-1)^2\)，\(\epsilon=10^{-6}\) | 非负，未 clamp 的理想零集也是 \(\lambda_i=1\)；clamp 改变极小特征值区域 |
| `spectral_reg="logdet"` | \(-\frac1d\sum_i\log(\max(\lambda_i,\epsilon))\) | **不是** \(\lambda-\log\lambda-1\)；损失可负，零点只要求 \(\det\Sigma=1\)，不唯一，不能声称各向同性零集 |
| 边际高阶 | \(\mathbf1_{n\ge2}\frac1d\sum_j(M_{4,j}/n-3)^2\)，默认权重 0.1 | 目标为标准正态边际四阶矩；只覆盖边际，不覆盖 copula。\(n<2\) 时前向与 \(M_4\) 梯度均为 0；乘性门控避免 GPU→CPU 同步 |
| 均匀性 / readout 均匀性 | 对归一化样本向量的两两距离作排斥 | 需逐样本向量，不能由 \((n,\mu,C)\) 还原；默认仅 align uniformity 权重 0.1，readout/pair 项默认 0 |
| score 锚 | \(\|z+s_\psi(z)\|^2\)，\(s_\psi\) stop-gradient；另有 DSM 训练 score 头 | 解析目标为 \(\mathcal N(0,I)\)，不依赖 batch 统计；score 头冷启动和近似误差仍需实测 |

默认 `spectral_reg="gauss"`，`spectral_weight=token_spectral_weight=0.3`，分别作用于 align 投影空间和 backbone token 空间。总损失中若干反塌缩项还乘 `ddp_world_size()`，修改分布式损失尺度时必须同步核对 [losses.py](../training/losses.py)。

**不能推出的结论：**

- \(\rho'(0)\ne0\) 不等于 \(dL/dX\ne0\)，更不等于编码器参数梯度非零。
- 精确常数批上 \(X(t)=X+tV\) 的中心化协方差满足 \(C(X+tV)=t^2C(V)\)，故 \(dC/dt|_{t=0}=0\)。
- bures/logdet 在简并/重复特征值处的特征向量选择不唯一，其次梯度和编码器梯度需单独分析；gauss 的 Frobenius 实现不经过特征向量分解。
- 零集等价、Lean 代数命题和训练动力学等价是三件不同的事；谱势是否加速逃逸必须由真实编码器实验验证。

详见 [§2.2.8](active.md#sec-2.2.8)、[§2.2.10](active.md#sec-2.2.10) 和 [§2.2.14.8](active.md#sec-2.2.14.8)。核谱势、GSP、MMD 等仍有开放问题的候选理论在 [dev.md](dev.md)；共享 M̄ 掩盖塌缩等明确否定结论在 [archive.md](archive.md#sec-2.2.14.15)。

### 2.4 PAC 与课程门控

- PAC 默认开启，按归一化训练步调整锚模态概率 \(p(t)\)，并用 \(p\) 与 \(1-p\) 缩放锚/新模态损失；这不是逐样本严格跳前向，损失加权与真正单模态前向的梯度等价性未形式化。
- 主课程标签为 S1 → S2 → S3；S2 在 \(\rho\) 移除后**没有独立训练内容**，只是兼容标签。S4/Flow 通常是冻结编码器后的独立训练阶段。
- 默认动态门控用目标表征质心的跨步漂移 `drift` 判断平稳：`drift < curriculum_eps` 可提前进入 S3；`drift=None` 只表示不满足提前条件，到 `curriculum_max_s1_frac` 仍强制推进。
- `curriculum_use_mbar_delta=False` 时，快慢记忆差不参与推进；开启后它与平稳条件合取，只可能更保守地延迟提前推进。
- `psi_change`（consist/nontriv/gen）在进入 S3 前为 0；`psi_read` 与 `psi_reg` 使用各自的 early scale。`flow_in_pretrain=False` 时主预训不计 Flow。
- 已证的是门控规则的不误提前、有界回退等安全性质，以及固定系数/漂移下界下的部分课程结论；完整四阶段必要性、\(\varepsilon\)-平稳充分性、随机梯度收敛和最优解非 Cauchy 并未全部证明。

详见 [§3.4](active.md#sec-3.4) 和 [§3.4.2](active.md#sec-3.4.2)。

## 3. 算子、SSM 与推理

### 3.1 \(\Psi_h\) 的当前实现

[PsiLayer](../model/operator.py) 从输入池化并推断 \(h\)，再产生逐维系数：

\[
a_h=\delta+(1-\gamma-\delta)\operatorname{sigmoid}(a_{\mathrm{raw}}),
\qquad g=\operatorname{sigmoid}(g_{\mathrm{raw}}),
\]

默认 \(\delta=0.05,\gamma=0.10\)，故 \(a_h\in(\delta,1-\gamma)\)。

1. **瞬态段**：默认 \(m=2\)，执行含门控的非线性更新；`psi_residual="none"` 时增量为 \((a_h-1)\odot z+b_h\)，`"mlp"` 时增加连续残差网络。
2. **渐近段**：默认 \(N=16\)，在一次调用内固定 \(a_h,b_h\)，执行
   \[
   z_{k+1}=a_h\odot z_k+b_h,\qquad
   z_N=a_h^N\odot z_0+\sum_{j=0}^{N-1}a_h^j\odot b_h,
   \]
   并用关联扫描并行计算前缀。这里的 \(N\) 是扫描步数，不是输入序列长度。
3. 默认损失包括：干净输入的 stop/恒等锚、上下文到目标的 consist、readout 重建、\(h\) 的方差与协方差、首步位移 nontriv，以及把上下文算子输出送入解码器的 `psi_gen`。`psi_gen` 已接入默认课程，不能再用旧文“\(\Psi(Z)\) 从不送解码器”描述当前代码。
4. 谱夹层保证固定系数线性骨架的逐维收缩与扫描稳定；不能直接据此宣称任意状态依赖、带 MLP 残差或跨调用反馈的完整系统自动全局收缩。

详见 [§3.7.3](active.md#sec-3.7.3)、[§3.8](active.md#sec-3.8) 和 [§3.9](active.md#sec-3.9)。

### 3.2 编码器 SSM 与可选选择性扫描

手写 `SSMBlock` 对输入序列使用 \(a_t\in(\delta,1-\gamma)\) 的对角递推和关联扫描，块外还有残差与 MLP。这里的 \(a_t\) 可随位置输入变化，不能与 \(\Psi\) 渐近段“一次调用内固定 \(a_h\)”混为同一个定理。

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

这是独立耦合的直线概率路径，**不是**已经完成 minibatch OT 配对的 OT 耦合。条件流的 \(c\) 来自源模态编码；无条件生成时不需要 \(c\)。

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

- 解码器先做位置混合，再由线性读出头产生 logits；文本用交叉熵训练，推理 argmax 或温度采样，图像由连续解码器输出。
- 线性超平面读出一般**不是**欧氏最近邻码本，不能用 \(\|Z-E(T)\|^2\) 代替真实重编码失真。
- 没有 VAE/KL 项；确定性编码器下不能把 ELBO 当作当前目标。离散 token 率由词表和长度形成架构约束，不是显式码率损失。
- Flow 的端点采样重建分支对速度预测 stop-gradient，只训练解码器对采样误差的鲁棒性；具体实现以 [losses.py](../training/losses.py) 为准。

详见 [§4.2](active.md#sec-4.2)。

## 5. 未形成当前闭环的部分

§5 的“解码 → 重编码 → 创新 \(e\) → 状态/参数修正”仍是概念性闭环，训练入口没有完整实现外部观测器 \(K\) 和硬反馈。软自洽误差 \(e_{\mathrm{soft}}=\hat Z-E(g(\hat Z))\) 即使为 0，也只说明近似可逆/自洽，不证明世界描述正确；硬反馈的正确性锚需要真实外部观测或客观验证器。

命题 10 仅证明：有限源集到码本的映射存在碰撞时，**存在**某个点使重编码反馈非零；不保证当前样本、几乎处处或每个输入都非零。完整内容在 [§5](dev.md#sec-5)。

## 6. 默认状态速查

下表只用于快速判断机制是否进入默认路径；实际数值以 [config.py](../model/config.py) 和所用 preset/CLI 为准。

| 机制 | 字段默认或实际状态 |
|---|---|
| JEPA / 重建 / 交叉掩码 / PAC | 开启 |
| 在线—目标 EMA、冻结锚、align normalization | 开启 |
| DINOv3 软对齐、attention readout | 开启 |
| gauss 谱势（align + token）、escape、边际四阶 | 开启 |
| \(\bar M\) window、fast/slow 矩 | 开启；快慢差按需供门控或离线诊断，默认不写逐空间 TB 曲线 |
| adapt gate、M̄ 漂移参与课程 | 关闭 |
| \(\Psi\)、线性瞬态骨架、关联扫描、readout/stop/consist/gen | 开启；MLP 残差关闭 |
| 手写对角 SSM | 默认；`ssm_selective=False` |
| Flow / 条件 Flow / score 头与 score 锚 | 开启；主预训 Flow 默认门控为 0 |
| 课程动态推进与最大步强制回退 | 开启 |
| 核谱势、GSP、CARO、Looped、STH、液态、ZHierarchy、跨模态 ρ 联合选材 | 未启用但仍有开放问题或候选价值，见 DEV |
| RFM、reflow、外部 verify 自举、完整自反馈观测器 | 未作为当前默认训练路径，见 DEV |
| 共享 M̄ 作为健康判据、状态依赖液态渐近扫描、硬量化 | 明确否定 / 禁止，见 archive |

## 7. 修改数学文档时的最小流程

1. 先读本文件，再按任务读取 `active.md` 的对应 § 和直接相关源码；不要默认通读 `active.md`、`dev.md` 或 `archive.md`。
2. 已决定实现的改进，完整推导写入 `active.md`，标明公式、前提、小 batch 行为、三档代价和 GPU 路径；核心命题先通过 Lean。探索性候选先写入 `dev.md`。
3. 若改变实际损失口径、零集、训练/推理解耦、默认开关或证明结论，同步更新本文件与 `math.md` 的状态索引。
4. 机制移除、默认关闭或转为备选后，按最终证据分类：仍有潜力或开放问题则移入 `dev.md`；明确否定、违反硬约束、已排除或仅余历史价值才移入 `archive.md`。保留原 § 编号与迁移原因，不要在多个文件重复维护同一推导。
5. 代码注释可继续写 `math.md §x.y`；由 `math.md` 的路由表定位分册。新增可点击链接时直接指向 `active.md`、`dev.md` 或 `archive.md` 的 `#sec-x.y`，不要再使用易漂移的 `math.md#L行号`。
