# DEV 数学分支：候选构造、开放问题与未证方向

> 本文件是数学开发分支，**不是当前架构契约**。这里收纳仍有使用可能、仅暂时移除、尚未实现、证明不完整、等待实验验证或存在开放前提的理论。已明确否定、硬约束禁止或纯历史实现记录在 [archive.md](archive.md)；当前机制在 [active.md](active.md)，默认公式以 [current-contract.md](current-contract.md) 为准。
>
> DEV 章节内可能保留“死胡同 / 反例 / 禁止事项”等子结论，它们是继续研究时必须满足的边界，不表示整个方向已被否定。任何候选进入实现前，必须重新核对当前源码与配置，完成数学推导、前提审查和核心 Lean 命题；启用后迁入 `active.md` 并更新契约与索引。若后续证据表明无使用潜力或命题被否定，则迁入 `archive.md`。
>
> 返回 [math.md 索引](../math.md)。

---


<a id="math-L201"></a>
<a id="sec-1"></a>
## 1. 架构总览：端到端四阶段流水线

先明确整篇文档论证的是什么：一个把「多模态输入 → 共享世界表征 → 表征内对齐与推理 → 多模态输出 → 自反馈修正」串成闭环的世界模型，本文当前已实现并验证其中的**图像 + 文本**两个模态通道（视频 / 语音 / 机器人等通道为规划，见 plan P6/P7）。

四个阶段：

1. **编码（§2）**：把各模态输入压进一个共享表征空间 $Z = E(W)$——$Z$ 代表世界状态/世界规则的抽象。文本通道用 JEPA 学连续潜表征；$T = g(Z)$ 是这一通道的有损投影。
2. **对齐与推理（§3）**：让不同模态的表征落在同一坐标系 $Z$，并在这个表征空间内做转换与计算。**这两件事合并进同一阶段**——对文字而言，对齐（$T=g(Z)$，描述状态）与推理（$T_{cot}\approx[g(Z^{(0)}),\dots]$，描述算子轨迹）句法上不可分、常混在同一段文字里，由网络自推断的隐含模式 $h$ 分辨。
3. **解码（§4）**：把表征空间里的 $Z$ 转回对应多模态通道的输出。文本通道用条件 Flow Matching 采样 + 位置混合 Transformer 解码器确定性映射回 token。
4. **自反馈修正（§5）**：把解码产物 $T$ 重新压回表征空间 $\tilde Z=E(T)$，与推理预测 $\hat Z$ 比对得到创新 $e=\hat Z-\tilde Z$，据此校正状态（$\hat Z^+=\hat Z-Ke$）与参数。这一步把前三个阶段的开环前向接成闭环——而「文字有损」（命题 1/10）只保证存在无法唯一还原的源点，并不保证当前样本的 $e$ 非零或永不枯竭；具体样本可能自洽地有 $e=0$。

**为什么对齐与推理不可分。** 文字有两副面孔，且二者混写：

- **描述性文本** $T=g(Z)$：对应世界当前状态的表征，是 $Z$ 的有损投影（命题 1–4）；
- **推理性文本** $T_{cot}\approx[g(Z^{(0)}),g(Z^{(1)}),\dots]$：对应表征空间的**预测 / 算子轨迹**（CoT），是 $\Psi$ 逐步执行的投影（命题 7、命题 9）。

句法上无法把它们分开——"因为地面湿了，所以刚才下过雨"里同时含状态描述与因果推理，同一个 $Z$ 既是被描述的对象又是被变换的对象。其他模态不同：

- **图像**描述的基本是当前世界状态；**视频**把每个时间点的状态排开，预测 / 推理隐含在帧间演化里，不单独成文字；
- **语音**混杂：既可以是文字对应的语言潜空间（$g$ 的投影），也可以是自然界物理现象的声音（当前状态与世界推演的观测）；
- **机器人控制通道 / 触觉通道**同理——既是状态的读取，又隐含下一步的动作 / 预测。

因此对齐与推理本就不该切成两个阶段：它们共享同一个 $Z$、同一套算子 $\Psi$，只是文字把「描述」与「运算」用同一种符号混写，使对齐目标与推理目标在文本上交织。§3 因而把硬对齐（§3.1–3.4）与算子推理（§3.5–3.8）并置，用统一的「预测框架」（§3.8）把它们归为同一目标的不同采样。

一句话：**编码把世界压进 $Z$，对齐与推理在 $Z$ 内交织闭环，解码把 $Z$ 渲回各模态，自反馈再把产物读回 $Z$ 校正前向——文字既描述状态、又描述状态的变换，而它的有损恰是这闭环永不停转的能量源。**

**关键设计取舍：串行深度是 GPU 并行的判据。** 自回归解码是 $O(L)$（随序列长度线性增长），而 Flow 是 $O(N)$（积分步数，与序列长度解耦）；每一步都是 $B\times L\times d$ 的稠密并行，$L$ 较大时与自回归有数量级差别。这就是选条件 Flow Matching 而非自回归解码的核心原因，SD3 / Flux / Sora / π0 是其大规模背书。生成可并行：Flow 一步到位（可蒸馏到 1–4 步），或 MaskGIT 式迭代并行填充。串行深度的完整对比见 §4.3(a)。

```mermaid
flowchart TB
    subgraph S1["阶段一 · 编码：输入 → 表征空间 Z（多模态通道）"]
        direction TB
        X["干净序列 x"] --> MASK["掩码 M(x)"]
        MASK --> XC["上下文 x_c"]
        XC --> EON["在线编码器 E_θ"]
        X --> ETG["目标编码器 E_ξ<br/>(EMA·无梯度)"]
        EON --> C["上下文表示 c"]
        ETG --> ZY["目标表示 z_y"]
        C --> PRED["预测器 P_φ"]
        PRED --> ZHAT["预测 ẑ"]
        ZHAT -. "1 - cos(ẑ, z_y)" .-> ZY
        EON --> Q1["量化瓶颈 Q<br/>(FSQ / VQ / RVQ)"]
        Q1 --> DEC1["解码器 D_η<br/>(位置混合 Transformer)"]
        DEC1 --> REC["重建 x<br/>(交叉熵 + 方差正则)"]
        IV["图像 I / 视频 V"] -.-> EIV["E^I / E^V<br/>(概念，P6)"]
        EIV -.-> ZENC["共享表征 Z = E(W)"]
        ETG -.-> ZENC
    end

    subgraph S23["阶段二 · 对齐与推理：统一坐标系 + 算子复合（概念，P5–P8）"]
        direction TB
        ZENC --> ALIGN["硬对齐 · 交叉掩码<br/>各模态共用同一 Z"]
        ALIGN --> Z2["统一世界逻辑 Z"]
        Z2 --> PSI["状态依赖算子 Ψ_h(Z) / 闭环 K"]
        PSI --> Z3["变换后表征 Z'"]
        Z2 -. "描述 g(Z) 与<br/>推理 g(Z^(i)) 混写" .-> PSI
    end

    subgraph S4["阶段三 · 解码：Z → 多模态输出"]
        direction TB
        Z3 --> N0["噪声 z_0 ~ N(0, I)"]
        N0 --> ZT["插值 z_t = (1-t)z_0 + t·z_1"]
        Z1["目标潜变量 z_1"] --> ZT
        COND["条件 c（E_θ 冻结）"] --> VEL["速度场 v_ψ(z_t, t, c)"]
        ZT --> VEL
        VEL -. "回归 z_1 - z_0" .-> Z1
        N0 -. "推理 Euler N 步" .-> ZHAT2["采样潜变量 ẑ(1)"]
        ZHAT2 --> Q2["量化 Q"]
        Q2 --> DEC2["解码器 D_η"]
        DEC2 --> TEXT["生成文本 T"]
    end

    subgraph S5["阶段四 · 自反馈修正：重编码 + 创新校正"]
        direction TB
        TEXT --> ENC2["重编码 ẑ̃ = E(T)"]
        Z3 --> ENC2
        ENC2 --> INNOV["创新 e = ẑ - ẑ̃"]
        INNOV --> CORR["状态修正 ẑ⁺ = ẑ - K·e"]
        INNOV -. "‖e‖² / L_consist" .-> PARAM["参数修正 Ψ, E, D_η"]
        CORR --> ZFB["校正后表征（回灌 §3）"]
    end

    S1 --> S23 --> S4 --> S5
```

**(a) 前向流程。**

阶段一 · 编码（表征学习，[losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `forward_losses`）：

1. 对图像/文本施加掩码得到上下文（图像换 `mask_token`、文本换 `mask_id`），在线编码器给出上下文表示 $c$，目标编码器（`no_grad`）给出干净目标表示 $z_y$；
2. 模态各自的预测器 $\hat z=P_\phi(c)$，用 $1-\cos(\hat z,z_y)$ 训练；
3. 解码器重建本模态输入（图像 MSE、文本交叉熵），并做跨模态硬对齐双向重建（文本 token 重建图像、图像 token 重建文本）；
4. 软对齐图像/文本 `[CLS]`（默认 DINOv3 + Gram-anchoring，可选 BYOL/DINO/InfoNCE，见 §3.4），方差正则防维度塌缩。基础目标为
$$\mathcal L_1^{\text{base}}=\mathcal L_{\text{JEPA}}+\mathcal L_{\text{recon}}+0.5\,\mathcal L_{\text{cross}}+0.1\,\mathcal L_{\text{align}}+0.1\,\mathcal L_{\text{var}}.$$

其中 $\mathcal L_{\text{cross}}$ 是硬对齐双向重建（图像与文本穿过同一 $Z$）；完整训练损失在此基础上叠加反塌缩（gauss / uniformity / gram-anchor / cls-readout / score-anchor 等，§2.2.8）、交叉掩码（§3.2）、算子 $\Psi_h$（§3.7.3）、Flow 与 score（§4.1 / §2.2.9）等项，全部权重见 [config.py](file:///home/simon-ma/JEPA/model/config.py) 的 `MJEPAConfig`，并由四阶段课程门控（§3.4.2）调度。

阶段二 · 对齐与推理（跨模态统一 + 表征空间内计算，概念，见 §3）：

1. 各模态编码器 $E^I, E^V, E_\theta$ 把输入压进同一 $Z$；
2. 硬对齐要求 $\hat T=g(E^I(I))\approx T$、$\hat I=R_I(p_\phi(Z\mid T))\approx I$（两条路径穿过同一 $Z$）；
3. 跨模态交叉掩码防止某模态坍缩（§3.2，已实现 `CrossMaskPredictor`）；图像与文本通道已落地，视频 $E^V$ / 语音 $E^A$ / 机器人通道为规划（plan P6/P7）；
4. 主干 $H$ 从输入 $x$ 自推断隐含模式状态 $h=H(x)\in\mathcal H$，同时承载描述/推理倾向与变换内容；
5. 状态变换 $Z'=\Psi_h(Z)$ 全程在 $Z$ 内闭环；闭环观测器再加 $K e_t$ 修正；
6. token 化 $g$ 降级为可选的可解释性出口，非推理必经环节。

阶段三 · 解码：

1. 冻结 $E_\theta$ 与 $E_\xi$，潜分布静止；
2. $z_1=E_\xi(x)$，$z_0\sim\mathcal N(0,I)$，$z_t=(1-t)z_0+t z_1$；
3. 速度场 $v_\psi(z_t,t,c)$ 回归 $z_1-z_0$，条件 $c$ 经交叉注意力注入；
4. 解码器 $D_\eta$ 用教师强制的 $Q(z_1)$ 重建训练；训练另加 Flow 预测端点 $Q\bigl(z_t+(1-t)v_\psi\bigr)$（对 $v_\psi$ detach，只训解码器）作采样重建，使解码器对采样误差鲁棒；
5. 推理用 Euler 积分 $N$ 步得 $\hat z(1)$，再取 $T=\arg\max D_\eta(\hat z)$。

阶段四 · 自反馈修正（闭环校正，概念，见 §5）：

1. 把生成文本 $T=g(\hat Z)$ 重新编码 $\tilde Z=E(T)$，得到可观测表征；
2. 创新 $e=\hat Z-\tilde Z$；有损文本只保证存在无法被解码器/重编码同时还原的源点，当前样本上的 $e$ 仍可能为 0（命题 10 的存在性核心）；
3. 状态修正 $\hat Z^+=\hat Z-Ke$（承接 §3.6 观测器），参数修正把 $\|e\|^2$ 与一致性项 $\mathcal L_{\text{consist}}$（式 48）回灌 $\Psi,E,D_\eta$；
4. 本脚本未实现这一闭环；$e$ 的统计量可由重编码失真（推论 2）的通用评测/探针工具间接观测。

注意：$P_\phi$ 只在 JEPA 阶段使用；生成时由 $v_\psi$ 接替"条件 $\to$ 潜变量"的映射。$E_\theta$ 提供条件，$E_\xi$ 定义目标分布。

**(b) 公式–模块对照。**

| 数学对象 | 模块 | 作用 |
|---|---|---|
| $c=E_\theta(x_c)$，$z_y=E_\xi(x)$ | 双编码器 | 上下文表示 / 目标表示 |
| $\hat z=P_\phi(c)$，$1-\cos(\hat z,z_y)$ | JEPA 预测器 | 潜空间预测（仅 JEPA 阶段） |
| $\mathrm{CE}(D_\eta(E_\theta(x)),x)$ | 位置混合 Transformer 解码器 | 保留 token 信息、防塌缩 |
| $\mathcal L_{\text{var}}$ | 方差正则 | 防止维度塌缩 |
| $z_t=(1-t)z_0+t z_1$ | 线性概率路径 | OT 插值 |
| $v_\psi(z_t,t,c)$ | Flow Transformer | 学速度场 |
| $z_{k+1}=z_k+\Delta t\,v_\psi$ | Euler 采样 | 潜变量生成 |
| $T=\arg\max D_\eta(Z)$ | 解码 | 离散 readout |

**(c) 概率视角。**

当前模型是一个带离散观测的潜变量模型：

$$p(T\mid x_c)\approx\int p_\theta(T\mid Z)\,p_\psi(Z\mid c)\,dZ,\qquad c=E_\theta(x_c),$$

其中 $p_\psi$ 由 Flow 定义，$p_\theta$ 在当前实现中是 $\arg\max$ 的确定性点质量。

**(d) 与后文的关系。**

- §2.3–2.6 把 $T=g(Z)$ 抽象成统一潜空间 $Z$ 的离散有损通道（纤维几何、率失真地板、DIB 摘要性、视觉马赛克同构）；
- §3.1–3.4 讨论多模态如何对齐到同一 $Z$（硬对齐、互补压缩、PAC 训练策略），§3.5–3.8 讨论 $Z$ 内的转换与计算（算子空间、闭环观测器、文字时间性、统一预测框架），二者共享同一预测框架、不可切分；
- §4.2 对齐当前解码实现、§4.3 给出显式离散瓶颈与并行解码、§4.4–4.5 讨论噪声熵源与复杂度分离、§4.6 给出一致性约束。

---


<a id="math-L353"></a>
<a id="sec-2"></a>
## 2. 阶段一 · 编码：输入 → 表征空间 Z


<a id="math-L355"></a>
<a id="sec-2.1"></a>
### 2.1 世界状态与统一潜空间假设

前文总览只处理单一模态（字符）。要陈述"图像、视频、文字都是同一潜空间的不同描述"，必须显式引入世界状态。令世界状态 $W \sim p_W$，共享潜变量

$$Z = E(W) \in \mathbb{R}^{L \times d},$$

并设各模态都是同一 $Z$ 的渲染：

$$
I = R_I(Z) + \varepsilon,\qquad
V = R_V(Z) + \varepsilon,\qquad
T = g(Z) \in \mathcal{V}^L .
$$

其中 $I, V$ 是连续观测（图像、视频），$T$ 是离散 token 序列，$g$ 是文本量化器。本模型只实现最后一条通道：$g$ 为位置混合 Transformer 解码器的 $\arg\max$（[decoder.py](file:///home/simon-ma/JEPA/model/decoder.py) 的 `TextDecoder`）；$R_I, R_V$ 是概念量。

为使命题有意义，需要三条假设：

- **(A1) 共享性**：存在跨模态共享的潜空间，使不同模态的编码落在同一（或可对齐的）子空间。这是"统一潜空间"的经验前提，需通过跨模态检索 / InfoNCE 检验，而不是由本脚本保证。它的实现是阶段二（§3）的主题。
- **(A2) 文本通道是确定性量化器**：$g$ 逐位置确定，故 $H(T \mid Z) = 0$。
- **(A3) 连续通道近可逆**：在足够高精度 / 码率下 $H(Z \mid I) \to 0$。这是图像、视频与文本的关键不对称来源。

记 $Y$ 为**跨模态共享语义因子**（低维、模态无关的量，可用线性探针或跨模态对齐目标估计）。命题如下。

> **命题 1（有损性）**：对任意有限字母表的确定性 $g$，存在分辨率阈值 $\delta_0$，使对所有 $\delta<\delta_0$ 有 $H(Z_\delta \mid T) > 0$（即文本无法唯一确定充分精细的连续潜变量）。
>
> **命题 2（失真地板）**：$T$ 能达到的失真存在正下界 $D_T \ge D^{\star} > 0$，且该下界只由码率预算 $L\log_2|\mathcal{V}|$ 与潜空间分布决定。
>
> **命题 3（摘要性）**：存在 $Y$ 使语义码率 $I(T;Y)$ 接近 $I(Z;Y)$，同时细节损失 $H(Z\mid T)$ 仍然很大。即文本是**关于 $Y$ 的摘要**，而非随机丢弃。
>
> **命题 4（模态不对称）**：连续通道的失真可随精度趋于 $0$，而文本通道在固定 $L, |\mathcal{V}|$ 下永远高于地板 $D^{\star}$。

> *(Lean 已验证离散核心：命题 1/2/10 见 `InfoTheory/Lossy.lean`，其连续版依赖率失真测度论未形式化；上述「存在 $\delta_0$」是计数条件的严格推论（码本严格小于源集 $\Rightarrow$ $g$ 非单射），反向「非单射 $\Rightarrow$ 码本更小」不成立，见 DEV §2.1 的单向鸽笼边界。)*
> *命题 3（摘要性，有限确定信道 DPI 已形式化、连续存在性仍属测度论）、命题 4（模态不对称）、命题 5（通道中间地带）部分未形式化；命题 12 的有限字母表条件 DPI 已形式化，但直接前提是 $X\perp C\mid(Y,Z)$，式 51 的 $W$ 条件独立并不自动蕴含它；严格收益和裁剪长度未证。状态见 §1.0 对照表，理由见 §1.0 的证明边界 与问题 7。*

**选择性有损压缩：编码器压缩与解码器解压缩的对称对。** 上述命题把"有损"当作观测结果；这里把它升格为**设计目标**。编码器与解码器是一对对称的压缩/解压缩对：

$$X \xrightarrow{\ E\ } Z \xrightarrow{\ D\ } \hat X = D(E(X))\neq X.$$

编码器 $E$ 把输入压进低维 $Z$（丢信息），解码器 $D$ 从 $Z$ 恢复能恢复的那部分；二者共享同一 $Z$、互为逆过程的不完全实现，$E$ 的"压缩"与 $D$ 的"解压缩"正是同一有损通道的两端。**关键在丢什么**：理想不是均匀丢，而是只丢 $Y$ 无关的细节。把 $Z$ 的信息拆成"主要脉络" $I(Z;Y)$（与语义因子 $Y$ 的互信息）与"无关细节" $H(Z\mid Y)$（给定 $Y$ 后残余的熵），理想编码器即信息瓶颈：

$$\max_{E}\ I(Z;Y)\quad\text{s.t.}\quad I(X;Z)\le R,$$

或 Lagrangian 形式 $\mathcal L_{IB}=I(X;Z)-\beta I(Z;Y)$。码率预算 $R$ 有限 → 把有限处理能力全花在 $I(Z;Y)$、挤掉 $H(Z\mid Y)$——正是"算力有限、集中在关键点"。于是解码器只能恢复 $Y$ 相关的**骨架**：$\hat X$ 忠实于 $Y$ 相关方向，重建误差 $\|X-D(E(X))\|$ 主要落在 $Y$ 无关方向。**有损不是缺陷而是设计**：人类抽象出主要脉络、忽略无关细节（文字、图像皆然）。对应到本模型——量化瓶颈 $Q$（FSQ/VQ/RVQ，§2.2）是码率约束的落地，JEPA 预测目标 $1-\cos(\hat z,z_y)$ 把 $Z$ 朝"可预测的结构"偏置，而"可预测"正是 $I(Z;Y)$ 在自监督下的代理（§3.7 的"规律、动力学、不变量"即无标签场景的 $Y$）。命题 3 的"摘要性"由此从被动观测升格为主动设计目标。

下面 §2.3–2.5 依次验证命题 1–3（命题 3 同时给出命题 4），§2.7 补上视觉通道，§4.2 说明如何落到本模型实现。


<a id="math-L402"></a>
<a id="sec-2.1.1"></a>
#### 2.1.1 潜空间的非欧性质与路径存在性

前文默认 $Z\in\mathbb{R}^{L\times d}$、flow 的 OT 路径是欧氏直线。这一默认过强：**实际潜空间不是整个 $\mathbb{R}^{L\times d}$，而是世界分布经编码器推前后的支撑集**

$$\mathcal M = \mathrm{supp}(E_\# p_W) \subseteq \mathbb{R}^{L\times d}.$$

由 Sard 定理 / 正则值定理，光滑映射 $E$ 的像的维数 $\le \dim(\text{世界状态流形})\ll L\times d$，故 $\mathcal M$ 泛型地是一个**低维、可能弯曲、可能不连通、可能有洞**的子流形，而非填满环境空间。

**路径不存在的三类来源。**

1. **不连通（$\pi_0(\mathcal M)>1$）**：$z_0,z_1$ 落在不同连通分支时，$\mathcal M$ 内不存在连续路径连接它们——欧氏直线穿过的是 $p(Z)$ 的零密度"真空"。
2. **有洞（$\pi_1(\mathcal M)\ne 0$）**：即使连通，环面/球面等非平凡拓扑使某些"本应直连"的段必须在 $\mathcal M$ 内绕行。
3. **曲率**：即使连通且单连通，弯曲的 $\mathcal M$ 使欧氏直线段 $[z_0,z_1]$ 离开 $\mathcal M$——直线在环境空间"存在"，但不在"可解码的 $Z$ 空间"里。

**引理（最短路径不一定是直线）。** 设 $\mathcal M\subset\mathbb{R}^{L\times d}$ 是弯曲黎曼子流形，$z_0,z_1\in\mathcal M$。则 $\mathcal M$ 上连接二者最短的路径（测地线）一般**不等于**欧氏直线。

*证。* 测地线 $\gamma$ 最小化内在长度 $\ell[\gamma]=\int_0^1\sqrt{\dot\gamma^\top \mathbf G(\gamma)\,\dot\gamma}\,dt$（$\mathbf G=J_D^\top J_D$ 是解码器诱导的拉回度量，记粗体 $\mathbf G$ 以区别于文本量化器 $g$），并满足测地线方程

$$\ddot\gamma + \Gamma(\dot\gamma,\dot\gamma)=0,$$

其中 $\Gamma$ 是 Christoffel 符号（内在曲率）。欧氏直线 $\sigma(t)=(1-t)z_0+t z_1$ 满足 $\ddot\sigma=0$（零外在加速度），但它作为 $\mathcal M$ 上路径成立当且仅当 $\sigma([0,1])\subseteq\mathcal M$——这要求 $\mathcal M$ 关于欧氏结构测地凸，对弯曲子流形泛型不成立。二者重合当且仅当 $\Gamma\equiv 0$（$\mathcal M$ 平坦）。$\blacksquare$

*反例（圆）。* $\mathcal M=S^1$（单位圆），$z_0=(1,0)$、$z_1=(-1,0)$。欧氏直线是过原点的直径（长度 $2$），但原点不在 $S^1$ 上，故这条"直线"在 $\mathcal M$ 中**不存在**；$\mathcal M$ 上最短路径是半圆弧（长度 $\pi$）。直线更短、却不可行——**最短的可行路径是测地线，而非直线**。

**推论（Riemannian Flow Matching）。** 严谨推广是把 OT 直线换成流形测地线：$z_t=\exp_{z_0}\!\big(t\cdot\log_{z_0}(z_1)\big)$，速度场 $v_\psi$ 活在切丛 $T\mathcal M$ 上（Chen & Lipman, ICLR 2024）。

**可测判据。** 路径是否存在于 $\mathcal M$ 可由解码置信度沿路径判定：$c(t)=\max_v p_\theta(v\mid z_t)$。直线穿过 off-manifold 区时中途 $c(t)$ 塌陷；测地线则 $c(t)$ 全程平稳。


<a id="math-L430"></a>
<a id="sec-2.2"></a>
### 2.2 JEPA 表征学习（图像/文本双通道，共享 $Z$）


<a id="math-L540"></a>
<a id="sec-2.2.5"></a>
#### 2.2.5 编码器主干的候选选型（测试不理想时的备选路径）

§2.2.1–2.2.4 定义的是 JEPA 的**训练目标与结构**（双编码器 + 预测器 + EMA + 防塌缩），与 $E_\theta, E_\xi$ 内部用哪种**序列主干**正交：任何能读入 token 序列、输出连续潜向量 $Z\in\mathbb{R}^{L\times d}$ 的骨干都可替换当前的位置混合 Transformer，训练目标与损失不变。

当前主干是位置混合 Transformer（self-attention）。若实测不理想（内存、单步耗时、长序列扩展性），可按需切换到以下候选：

1. **Mamba-2 / Mamba-3（SSM 选择性扫描）**：输出连续（§2.6 接口契约已确认），"discretization" 是 ZOH 数值积分而非输出离散化。训练 $O(L)$ 时间、$O(1)$ 状态，长序列（$L\gtrsim10^3$）下比注意力省时省内存；短序列（冒烟 $L=16$）无明显收益、常数因子略亏。
2. **混合骨干（注意力 + SSM 交错）**：前几层注意力抓局部/位置敏感模式、后几层 SSM 做长程压缩，兼顾表达力与线性复杂度，工程上常见的折中。
3. **其他线性复杂度序列模型**：RWKV、RetNet、线性注意力（Performer / 线性核）、xLSTM、Hyena 等，同属"把二次注意力换成线性/卷积/递归"一族，选型判据与 Mamba 相同。
4. **纯卷积 / 局部注意力 + 全局池化**：对字符级短序列局部感受野已够，全局信息经池化注入，训练最快但长程依赖最弱。

**切换判据**（什么信号提示该换）：训练显存随 $L$ 二次增长、单步耗时随 $L$ 超线性、或目标序列长度要扩到文档/视频帧级。这些信号出现前，默认维持 Transformer（实现成熟、常数因子优、短序列最快）。

关键：换主干不改变本框架的两条既有契约——(i) $Z$ 全程连续、不施加量化瓶颈（§2.6）；(ii) 有损压缩只发生在 token 层（§2.6）。因此任何候选都只是 $E$ 的内部实现细节，对外接口 $x \mapsto Z$ 不变。


<a id="math-L555"></a>
<a id="sec-2.2.6"></a>
#### 2.2.6 潜预测损失的备选度量（含 GPU 友好性）

§2.2.2 的 cosine 损失 $1-\cos(\hat z,z_y)$ 是**欧氏度量**：它在环境空间 $\mathbb{R}^{L\times d}$ 上算内积，隐含假设 $\mathcal M$ 平坦。但 §2.1.1 已证明 $\mathcal M$ 是弯曲黎曼子流形、正确度量是解码器诱导的拉回度量 $\mathbf G=J_D^\top J_D$，§2.3 进一步说明同一纤维 $\mathcal F_t$ 内的点语义等价（解码到同一 token）。据此给出三个在框架内自洽的备选，均属「备选路径」，实际取舍须实测（同 §2.2.5 与 §3.7.3 的判据原则）。

**(a) 拉回度量距离（黎曼 ℓ2）。**

$$\mathcal{L}_{\text{JEPA}}^{(\mathbf G)} = \mathbb{E}\Big[\big(\hat z - z_y\big)^\top \mathbf G(z_y)\big(\hat z - z_y\big)\Big] = \mathbb{E}\Big[\big\|J_D(z_y)\,(\hat z - z_y)\big\|^2\Big],\qquad \mathbf G(z)=J_D(z)^\top J_D(z).$$

依据：§2.1.1 的度量定义。它是方案 (b) 的一阶线性化——泰勒展开 $\|D(\hat z)-D(z_y)\|^2\approx\|J_D(z_y)(\hat z-z_y)\|^2$。纤维切方向上 $J_D$ 特征值趋 0，误差被自动压 0，同一纤维内判定为「预测正确」，这是 cosine/ℓ2 做不到的。

**(b) 经解码器的 token 分布对齐。**

$$\mathcal{L}_{\text{JEPA}}^{(\text{dec})} = \mathbb{E}\Big[\mathrm{KL}\big(p_\theta(\cdot\mid z_y)\,\big\|\,p_\theta(\cdot\mid\hat z)\big)\Big]\quad\text{或}\quad\mathrm{CE}\big(D(\hat z),\,g(z_y)\big).$$

依据：§2.3 纤维几何 + §2.2.4(a) recon 损失。直接在可观测的 token 分布层对齐，同纤维 $\Rightarrow$ KL=0。

**(c) 拉回度量内积（黎曼 cosine）。**

$$\mathcal{L}_{\text{JEPA}}^{(\cos,\mathbf G)} = \mathbb{E}\left[1 - \frac{\hat z^\top \mathbf G\, z_y}{\sqrt{(\hat z^\top \mathbf G\,\hat z)\,(z_y^\top \mathbf G\, z_y)}}\right].$$

保留 cosine 的尺度无关性，把欧氏内积换成 $\mathbf G$ 内积。

**GPU 友好性对比。** 三者都无跨样本串行依赖，全是 batch 并行逐元素/矩阵乘运算，与 §2.6 的 token 层压缩、§4.3 的串行深度判据一致——没有变长循环。差异只在额外算子的形态：

| 方案 | 额外算子 | 内存 | 额外串行深度 |
|---|---|---|---|
| (a) 拉回距离 | JVP $\|J_D(z_y)\delta\|^2$，$\delta=\hat z-z_y$ | $O(Ld)$（无需显式 $\mathbf G$） | $O(1)$ |
| (b) 解码对齐 | 一次解码器前向 | $O(Ld)$ | $O(1)$ |
| (c) 拉回 cosine | 同 (a) 的 $\mathbf G$ 内积 | $O(Ld)$ | $O(1)$ |

细节：冒烟尺度 $d=64$ 时显式构造 $\mathbf G$（$64\times64$）比 JVP 更省（$d^2$ 标量、一次矩阵乘）；JVP 用 `torch.autograd.grad` / `torch.func.jvp` 批量并行，代价约一次反向。方案 (b) 多一次解码前向，但解码器是 §4.5 的 $O(L)$ 通路 + 位置混合，成本低于 attention 主干。**三者对 GPU 均友好、无串行瓶颈；差别是 (a)(c) 付一次 JVP 代价、(b) 付一次解码前向代价。** 关键工程注意：$\mathbf G$ 随解码器 $D$ 训练漂移，损失的地面度量（ground metric）不稳定，宜在 $D$ 相对冻结（如 Flow 阶段 $E_\xi$ 冻结后）启用，或对 $\mathbf G$ 做 stop-gradient。


<a id="math-L986"></a>
<a id="sec-2.2.8.1.3"></a>
###### 2.2.8.1.3 attn_pool 失效的对偶条件：共模低秩读出（命题 C，Lean 验证）

**问题**：§2.2.8.1.2 命题 A 预测「attn-pool 相对 mean-pool 恢复 $L\times$（最坏 $L^2\times$）读出方差」，但 `jepa_attn_ab` 实测（3B，step-300 checkpoint，B=32 真实数据前向）不支持：
- 图像 attn query 训练后 $\|q\|$ 与初始化期望范数（$0.02\sqrt{768}\approx0.5543$）之比 $\approx1.009$（基本未动），注意力熵 $=\ln 1024$ 精确均匀 → 训练 attn 读出 $\equiv$ mean 读出；
- 但从零「拟合」query 的读出方差上界仅 $1.83\times$（远非 $L$ 或 $L^2$）；
- 图像 mean-pool 读出 std $0.107\approx$ token 平均位置 std $0.134$ → mean-pool 几乎没稀释信号（命题 A 预测的 $1/L$ 稀释不存在）；
- 读出跨样本成对余弦 $=0.9815$ → 方向近常数，`F.normalize` 后 std 从 $0.107$ 塌到 $0.006$；
- 梯度探针：align 项对 query 的梯度是 escape 项的 $50$–$56\times$（text query $50\times$、`align_proj` $56\times$）→ query 被对齐项钉住。

**根因**：命题 A 的全部 $L\times/L^2\times$ 上界都建立在**位置不相关**前提（$\forall l\ne m,\ \mathrm{Cov}(x_{\cdot,l},x_{\cdot,m})=0$，见 `AntiCollapse/ReadoutCollapse/AttentionPooling.lean` A2–A6）上。图像编码器的实测输出违反该前提，落在**对偶的共模 / 秩 1 regime**：位置 $l$ 的跨样本变异可分解为「位置增益 $c_l$」×「样本分 $y_b$」，即 $x_{b,l}=c_l\,y_b$（沿任意单位方向 $u$ 投影后成立；实测 mean-pool 读出 $\approx$ 平均位置 std 正是这一分解的证据——变异是跨位置共享的公共模式，而非位置特异）。形式化见 [`lean-math/LeanMath/AntiCollapse/ReadoutCollapse/ReadoutRankCollapse.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/ReadoutCollapse/ReadoutRankCollapse.lean)（命名空间 `ReadoutRankCollapse`，有限 batch、纯 $\mathbb R$ 代数，`lake build` 通过、无 `sorry`/`axiom`）。核心命题：

**定理 1（共模下池化 = 公共信号的标量缩放，`pool_commonMode` / `poolVar_commonMode`）**：若 $x_{b,l}=c_l y_b$，则对任意权重 $\alpha$，$\mathrm{pool}_b=\bigl(\sum_l\alpha_l c_l\bigr)y_b$，故 $\mathrm{Var}_b(\mathrm{pool})=\bigl(\sum_l\alpha_l c_l\bigr)^2\mathrm{Var}(y)$。**池化只改变公共信号 $y$ 的标量幅度，不改变其方向**——mean-pool 与 attn-pool 的差异仅为标量 $\frac1L\sum_l c_l$ 与 $\sum_l\alpha_l c_l$ 之比。

**定理 2（共模违反命题 A 的前提，`posCov_commonMode` / `commonMode_not_uncorrelated`）**：共模下 $\mathrm{Cov}(x_{\cdot,l},x_{\cdot,m})=c_l c_m\,\mathrm{Var}(y)$。当 $c_l,c_m\ne0$ 且 $\mathrm{Var}(y)>0$ 时协方差非零 ⇒ A2–A6 的不相关前提为假，$L\times/L^2\times$ 上界不适用。

**定理 3（attn 增益由位置增益离散度决定，非 $L^2$，`poolVar_le_maxgain`）**：共模下任意单纯形 $\alpha$ 有 $\mathrm{Var}_b(\mathrm{pool})\le\max_l c_l^2\,\mathrm{Var}(y)$，故 attn 相对 mean 的增益上界为 $\bigl(\max_l|c_l|\cdot L/\sum_l c_l\bigr)^2$。当 $c_l$ 近似相等（图像），attn $\approx$ mean——这精确解释了实测 fit 上界仅 $1.83\times$（对应 $\max|c|/|\bar c|\approx\sqrt{1.83}\approx1.35$，位置增益高度均匀）。

**定理 4（纯幅度共模下归一化读出与 $\alpha$ 无关，`normalized_pool_constant` / `normalizedPool_variance_zero`）**：若 $c_l>0$ 且 $y_b>0$（纯幅度变异、方向固定），则对任意单纯形 $\alpha$，归一化池化值 $\mathrm{pool}_b/|\mathrm{pool}_b|\equiv1$，跨样本方差 $=0$，与 $\alpha$ 完全无关。

**定理 5（核心结论，`mean_and_attn_normalized_equal`）**：在定理 4 条件下，**mean-pool 与任意 attn-pool 产生完全相同的归一化读出**。因此把读出从 mean-pool 换成 attn-pool **不可能**改变归一化读出，也就不可能修复读出塌缩——实测「训练 attn 读出 $\equiv$ mean 读出」正是本命题的实例。

**为什么这解释了负结果**：瓶颈不在池化算子的选择，而在编码器输出的跨样本变异是秩 1 / 共模的。此时（a）池化无法改变读出方向（定理 1），（b）L2 归一化把仅剩的幅度变异也抹平（定理 4），所以换任何池化都无效；attn query 收不到能区分样本的梯度信号（方向已塌缩），再叠加 align:escape 梯度 $50$–$56\times$ 的压倒性对齐压力，query 自然停在初始化的均匀对称点（熵 $=\ln L$）。

**与命题 A 的关系（对偶而非矛盾）**：命题 A 处理「位置不相关、判别信号集中在少数位置」regime（文本更接近：text query 学到了数据无关的 pad-避让掩码，fit 上界 $0.369$ vs 训练 $0.263$，仍有提升空间）；命题 C 处理「位置完全共模、变异是公共模式」regime（图像）。两者覆盖互补的协方差结构，A 的 $L^2\times$ 保证在 C 中被违反（定理 2）。

**契约一致性核对（AGENTS.md）**：本结论是对**诊断**的数学刻画，不改变模型结构或损失；若据此修改，改动必须对应 §2.2.8 防线并保持 $Z$ 连续（§2.6，不引入语义量化瓶颈）、下游 $[B,d]$ 契约不变、三档可扩展（tiny CPU 冒烟仍可运行）。

**验证顺序**：① tiny/CPU 复现图像 token 的共模结构（验证 $x_{b,l}\approx c_l y_b$ 的拟合优度 / 有效秩）→ ② 在 tiny 上验证修复方向（见下）→ ③ 3B 对比。


<a id="math-L1413"></a>
<a id="sec-2.2.11"></a>
#### 2.2.11 反塌缩机制的分类、可替代性边界与更一般机制：广义谱势族（GSP）

**（Lean 形式化：`AntiCollapse/Spectral/GeneralizedSpectralAntiCollapse.lean`，全部无 sorry / 无新增公理；与 §1.0 对照表一致。）**

本节回答三个问题：(1) math.md 中所有反塌缩机制如何分类；(2) §2.2.10 的谱势族能替代哪些、不能替代哪些（给出 Lean 可检验的蕴含 / 反例）；(3) 找到一个**更一般**的反塌缩机制，使谱势族与谱势族**无法替代**的算子谱夹层都成为它的特例，且保持 GPU 友好。


<a id="math-L1419"></a>
<a id="sec-2.2.11.1"></a>
##### 2.2.11.1 分类：沿四条正交轴

所有反塌缩机制（汇总 §2.2.4 / §2.2.8 / §2.2.9 / §3.7.3 / §3.11–§3.14）可沿四条正交轴分类：

| 轴 | 类别 | 代表机制（math.md 出处） |
|---|---|---|
| **A. 作用对象** | A1 表征协方差谱 $\lambda(C)$ | var / gauss / cov（§2.2.4）；Bures / log-det（§2.2.9）；谱势族（§2.2.10） |
| | A2 算子骨架谱 $\lambda(\tilde A_h)$ | 谱夹层 $L_{\text{spec}}$（§3.7.3）；慢特征保护谱正则（§3.13.2） |
| | A3 全分布 / 高阶矩 | MMD / SIGReg / 切片 Wasserstein VISReg（§2.2.9 改进 1）；均匀性（§2.2.9 Wang–Isola）；score 匹配 EBReg（§2.2.9） |
| | A4 锚点对比（冻结参考） | CLS 读出头锚定 / dense Gram 锚定（§2.2.8）；不动点读出头锚定（§3.7.3） |
| | A5 动力学轨迹 | 轨迹非平凡性 / first-step displacement（§3.7.3）；ponder 正则（§2.2.9） |
| | A6 结构 / 数据 / 训练 | EMA + stop-grad（§2.2.4）；交叉掩码 / PAC 课程（§3.4）；centering（§2.2.9）；$\rho$ 反饥饿（§2.2.8） |
| **B. 统计阶数** | 一阶（均值） | centering；SACReg 均值项 $\|\mu\|^2$（§2.2.9） |
| | 二阶（协方差 / 谱） | var / gauss / cov / Bures / log-det / 谱势族 / 谱夹层 |
| | 全阶 / 分布形状 | MMD / SWD / 均匀性 / score 匹配 |
| | 非统计 | 锚点 / 动力学 / 结构 |
| **C. 健康目标集 $S$** | 点 $\{1\}$（各向同性） | 谱势族点目标；gauss+cov 合取 |
| | 区间 $(\delta,1-\gamma)$ | 算子谱夹层 |
| | 分布 $\mathcal N(0,I)$ | MMD / score 匹配 |
| | 冻结参考 $R$ | 锚点对比 |
| | 均匀分配 | centering / KoLeo |
| **D. 所防塌缩类型** | 常数 / 维度塌缩 | var / gauss / centering |
| | 低秩 / 冗余塌缩 | cov / Bures / log-det / 谱势族 |
| | 模态塌缩 | 均匀性 / 交叉掩码 / centering |
| | 算子塌缩（$\to0$ 或 $\to I$） | 谱夹层 / $h$ 信息量 / 轨迹非平凡性 |
| | 静态 / 语义塌缩 | 锚点 / 读出头 / MMD |


<a id="math-L1446"></a>
<a id="sec-2.2.11.2"></a>
##### 2.2.11.2 谱势族 $L_\rho=\sum_i\rho(\lambda_i(C))$ 的可替代性边界

**「可替代」的精确含义**：在同一对象（居中 batch 协方差 $C$）上，机制 $A$ 与谱势族（取某个 $\rho$）具有**相同的零损失集**（等价），或谱势族的零集**蕴含** $A$ 的零集（更强）。

**✅ 可以替代（零集等价或被蕴含，已在 `AntiCollapse/Spectral/SpectralAntiCollapse.lean` 证明）：**

| 机制 | 替代关系 | Lean 依据 |
|---|---|---|
| 方差 $L_{\text{var}}$ | 谱势 $=0 \Rightarrow L_{\text{var}}=0$ | `spectralPenalty_zero_implies_all_second_order_zero` |
| 高斯 $L_{\text{gauss}}$ ∧ 协方差 $L_{\text{cov}}$ | 谱势 $=0 \iff L_{\text{gauss}}=0\land L_{\text{cov}}=0$（零集相等） | `spectralPenalty_zero_iff_gauss_cov_zero` |
| Bures $d_B(C,I)^2$ | 取 $\rho=(\sqrt s-1)^2$ 即还原，零集 $\{C=I\}$ 相同 | `bures_eq_spectralPenalty` |
| log-det $-\log\det C$ | **不是零集等价**：全 $1$ 是零点，但 $\det C=1$ 的其它谱也为零（反例 $(2,\tfrac12)$）；其价值是低秩处无界惩罚，而非唯一零点。若另加 $\operatorname{tr}C=d$，才可在正谱上讨论全 $1$ 零点 | `logdet_zero_at_isotropic` / `logdet_zero_not_imply_all_one` |

即：在上述理想总体协方差口径下，谱高斯可用**单一损失**统一并严格加强「对角 gauss + 非对角 cov」的二阶分工；Bures 可精确还原，log-det 只能作为“全 1 为零点、低秩无界”的同族正则，不能声称零集相同。

**❌ 不能替代（有限 batch 反例在 Lean 中构造）：**

| 机制 | 不能替代的原因 | Lean 反例 / 依据 |
|---|---|---|
| **全分布 / 高阶矩匹配**（MMD / 均匀性形状 / score 高阶） | 谱势只约束二阶（$C=I$），不约束高阶矩；存在 $C=I$ 但边际 4 阶矩 $\neq 3$ 的 batch | `spectral_family_cannot_substitute_higher_moment`：witness $d=2,n=4$ 的 $(\pm\sqrt2,0),(0,\pm\sqrt2)$，$C=I$（`witness_isotropic`）但 4 阶矩残差 $>0$（`witness_kurtosis_pos`） |
| **算子谱夹层** $L_{\text{spec}}$（§3.7.3） | 作用对象是算子骨架 $\tilde A_h$ 的谱（不是 $C$），目标集是区间 $(\delta,1-\gamma)$（不是点 $\{1\}$）；两者零集互不蕴含 | `interval_zero_not_point_zero` / `point_zero_not_interval_zero`（取 $\delta=0.05,\gamma=0.10$） |
| **锚点对比**（cls-readout / Gram-anchor） | 与冻结参考 $R$ 比较，不是单个矩阵的谱到固定目标集的偏离 | 不同对象（轴 A4），见 §2.2.8 |
| **结构 / 动力学**（EMA、交叉掩码、轨迹非平凡性） | 不是对某矩阵谱的损失 | 不同轴（A5/A6） |

> **关键结论**：谱势族是「**对象 = 表征协方差谱、目标 = 点 $\{1\}$**」这一格内的最一般形式；超出这一格（换对象、换目标集、换阶数）的机制，它无法替代。


<a id="math-L1472"></a>
<a id="sec-2.2.11.3"></a>
##### 2.2.11.3 更一般的机制：广义谱势族（Generalized Spectral Potential, GSP）

为了把谱势族与它**无法替代**的算子谱夹层统一进来，把谱势族沿两个正交方向同时推广：

- **(O) 对象轴**：从协方差 $C$ 的谱 → 任意对称 PSD「健康矩阵」$M(X)$ 的谱（协方差 $C$ / 算子骨架 $\tilde A_h$ / 时延协方差 $C(\tau)$ / 慢特征协方差 ……）。
- **(S) 目标轴**：从点目标 $\{1\}$ → 任意健康集 $S\subseteq\mathbb R$（点 $\{1\}$ / 区间 $[\delta,1-\gamma]$ / 下界 $[\delta,\infty)$ ……）。

**定义**（`GeneralizedSpectralAntiCollapse.GeneralizedSpectralPotential`）：一个广义谱势是 $(\varphi,\mathrm{healthy})$，满足
$$ \varphi:\mathbb R\to\mathbb R,\qquad \mathrm{healthy}:\mathbb R\to\mathrm{Prop}, $$
$$ \text{(φ1)}\ 0\le\varphi(s),\qquad \text{(φ2)}\ \varphi(s)=0\iff \mathrm{healthy}(s),\qquad \text{(φ3)}\ \varphi\ \text{连续}, $$
$$ \text{(φ4)}\ \neg\,\mathrm{healthy}(0),\qquad \text{(φ5)}\ 0<\varphi(0). $$
广义损失 $L_\varphi(M)=\sum_i \varphi(\lambda_i(M))$。

**一般定理**（纯 $\mathbb R$ 有限和代数，无需谱定理 / 测度论，故可在本仓库 Lean 中证明）：

- `gen_nonneg`：$L_\varphi\ge 0$。
- `gen_zero_iff_all_healthy`：$L_\varphi=0\iff \forall i,\ \mathrm{healthy}(\lambda_i)$ —— 零损失 $\iff$ 谱全部落入健康集 $S$，构造上排除塌缩。
- `gen_collapse_lower_bound` / `gen_collapse_strict_pos`：$\exists i,\lambda_i=0\Rightarrow L_\varphi\ge\varphi(0)>0$ —— 塌缩值 $0\notin S \Rightarrow$ 塌缩不可能是零损失点。
- `gen_full_collapse`：$\forall i,\lambda_i=0\Rightarrow L_\varphi=d\cdot\varphi(0)>0$。

**特例（即「其他机制是 GSP 的特例」）：**

| 实例 | healthy 集 $S$ | $\varphi(s)$ | 还原的机制 |
|---|---|---|---|
| 点目标 `pointTarget` | $\{1\}$ | $\rho(s)$（任意谱势） | **谱势族**（§2.2.10）—— `pointTarget_eq_spectral` 证明 $L_\varphi=L_\rho$ |
| 区间目标 `intervalPotential`（需 $0<\delta<1-\gamma$） | $[\delta,1-\gamma]$ | $\mathrm{relu}(\delta-s)^2+\mathrm{relu}(s-(1-\gamma))^2$ | **算子谱夹层** $L_{\text{spec}}$（§3.7.3）的两侧推广（下界封死 $\tilde A_h\to0$） |

**GSP 是真推广（不能塌缩回谱势族）**：点目标与区间目标的零集互不蕴含（`interval_zero_not_point_zero` / `point_zero_not_interval_zero`，取 `sandwich0510` 即 $\delta=0.05,\gamma=0.10$，健康区间 $(0.05,0.90)$）：

- $\lambda=0.475\in(0.05,0.90)$：区间损失 $=0$，但点目标（谱高斯）损失 $=(0.475-1)^2\neq0$；
- $\lambda=1\notin(0.05,0.90)$：点目标损失 $=0$，但区间损失 $=\mathrm{relu}(1-0.90)^2=0.01\neq0$。

因此 GSP 不能塌缩回点目标谱势族，而算子夹层（谱势族无法替代的机制）被它包含 —— 这正是「更一般机制」的含义：GSP 同时统一了**可替代的**（谱势族）和**不可替代的**（算子夹层）二阶谱机制。


<a id="math-L1506"></a>
<a id="sec-2.2.11.4"></a>
##### 2.2.11.4 GSP 的边界（诚实声明）

GSP 仍只覆盖「**单个对称矩阵的谱 → 固定目标集**」这一轴。以下机制在 GSP 之外，需要各自的数学框架：

- **全分布 / 高阶矩匹配**（A3）：GSP 取协方差谱 + 点目标时退化为二阶约束；`spectral_family_cannot_substitute_higher_moment` 的 witness 同样证明 **任何单矩阵谱机制** 无法排除「$C=I$ 但高阶矩退化」。其向 A3 的推广是**核谱**：用非线性核 $k$ 的 Gram 矩阵 $K_k$ 的谱替换线性核（$k=\langle\cdot,\cdot\rangle$，即协方差），高斯核谱即携带全分布信息。这是 GSP 向 A3 的下一步——其可机器检验核心（二阶统计完全相同的两 batch 被 Gaussian 核 MMD 区分）已在 `AntiCollapse/Kernel/KernelFullDistribution.lean` 中证明，见 **§2.2.12**；Gaussian 核的特征性 / 均值嵌入单射依赖 Bochner 定理 + Fourier 唯一性，仍以 prose 记录（见 §2.2.12.4 的诚实边界）。
- **锚点对比**（A4）：比较学生矩阵与冻结参考 $R$，不是单矩阵谱到固定目标集的偏离。
- **结构 / 动力学 / 数据**（A5/A6）：不是损失项，无法纳入谱框架。


<a id="math-L1514"></a>
<a id="sec-2.2.11.5"></a>
##### 2.2.11.5 GPU 友善性

GSP 与谱势族 / `CovarianceReg` 落地口径完全一致：只需对一个 $d\times d$ 对称矩阵求特征值（每 batch 一次 `eigvalsh` 或 Newton–Schulz 纯 matmul 迭代，$O(d^3)$，$d=768$ ~ms），batch 完全并行、无跨样本串行依赖；连续 $\varphi$ 保持 §2.6 的 $Z$ 连续性契约（不引入量化瓶颈）。切换实例（点目标 / 区间目标 / 不同对象矩阵 $M$）只是 config，三档（tiny / small / large）共用同一实现，符合 AGENTS.md 可伸缩规则。


<a id="math-L1518"></a>
<a id="sec-2.2.12"></a>
#### 2.2.12 从二阶谱到全分布：核技巧、核均值嵌入与 MMD

**（Lean 形式化：`AntiCollapse/Kernel/KernelFullDistribution.lean`，全部无 sorry / 无新增公理；与 §1.0 对照表一致。）**

本节直接回答问题：**为什么常见协方差只到二阶？可以从它推导到全分布吗？** —— **可以**。方案是把协方差背后的**线性特征图**换成**非线性特征核**（核技巧），并用 **MMD** 作为可计算证人；推导全程 GPU 友善（纯张量运算，不引入量化瓶颈，不破坏 $Z$ 连续性）。


<a id="math-L1524"></a>
<a id="sec-2.2.12.1"></a>
##### 2.2.12.1 为什么协方差只到二阶：它是线性特征图的 Gram

batch 协方差

$$C=\frac1n\sum_{i=1}^n (x_i-\bar x)(x_i-\bar x)^T.$$

把中心化后的样本排成 $X_c=[x_1-\bar x,\dots,x_n-\bar x]\in\mathbb R^{d\times n}$，则 $C=\frac1n X_cX_c^T$。而 $n\times n$ 的**线性 Gram 矩阵** $G_{\mathrm{lin}}=X_c^TX_c$ 的元素正是 $G_{ij}=(x_i-\bar x)\cdot(x_j-\bar x)$——即线性特征图 $\phi(x)=x$ 的 Gram。

由 Sylvester 行列式恒等式（$\chi_{AB}(s)=s^{m-n}\chi_{BA}(s)$，`Matrix.charpoly_mul_comm'`），$X_cX_c^T$ 与 $X_c^TX_c$ 有**相同的非零特征值**。因此：

> **线性核 Gram 的谱 = 协方差的谱。**

这就是「协方差 / 谱势族 / GSP（作用于 $C$）只到二阶」的根因：线性特征图 $\phi(x)=x$ 只能配对坐标，产生的统计量至多是**二次型**（二阶矩）；它的谱不携带任何高于二阶的分布信息。换句话说，**线性核是核族中退化为二阶的那个成员**——GSP 作用在线性核 Gram 上，恰好就是 GSP 作用在协方差上。


<a id="math-L1538"></a>
<a id="sec-2.2.12.2"></a>
##### 2.2.12.2 推广到全分布：核技巧与核均值嵌入

把线性特征图换成（可能无穷维的）非线性特征图 $\phi:\mathbb R^d\to\mathcal H$，$\mathcal H$ 是再生核 Hilbert 空间（RKHS），再生核 $k(x,x')=\langle\phi(x),\phi(x')\rangle_{\mathcal H}$。对应的**核 Gram 矩阵** $K_{ij}=k(x_i,x_j)$ 取代线性 Gram。

分布 $\mathbb P$ 的**核均值嵌入**定义为

$$\mu_{\mathbb P}:=\mathbb E_{X\sim\mathbb P}[\phi(X)]\in\mathcal H.$$

核 $k$ 称为**特征核（characteristic）**，当且仅当映射 $\mathbb P\mapsto\mu_{\mathbb P}$ 是单射：

$$\mu_{\mathbb P}=\mu_{\mathbb Q}\iff \mathbb P=\mathbb Q.$$

Gaussian RBF 核 $k(x,x')=\exp(-\|x-x'\|^2/2\sigma^2)$ 在 $\mathbb R^d$ 上是特征核（其 Fourier 变换严格正 ⇒ Bochner 定理 ⇒ 均值嵌入单射）。于是：

> **匹配核均值 ⟺ 匹配整个分布。**

这就是从二阶（协方差 = 线性核谱）到**全分布**的那一步：换一个非线性特征核，核均值就携带了分布的全部信息，而不只是前两阶矩。


<a id="math-L1556"></a>
<a id="sec-2.2.12.3"></a>
##### 2.2.12.3 可计算证人：MMD²

$\mu_{\mathbb P}\neq\mu_{\mathbb Q}$ 的可计算证人是**最大均值差异（Maximum Mean Discrepancy）**

$$\mathrm{MMD}^2(\mathbb P,\mathbb Q)=\|\mu_{\mathbb P}-\mu_{\mathbb Q}\|_{\mathcal H}^2.$$

对经验测度 $\hat{\mathbb P}=\frac1n\sum_i\delta_{x_i}$、$\hat{\mathbb Q}=\frac1m\sum_j\delta_{y_j}$，MMD² 退化为核 Gram 上的纯二次型：

$$\mathrm{MMD}^2=\underbrace{\frac1{n^2}\sum_{i,j}k(x_i,x_j)}_{E_{XX}}+\underbrace{\frac1{m^2}\sum_{i,j}k(y_i,y_j)}_{E_{YY}}-\underbrace{\frac2{nm}\sum_{i,j}k(x_i,y_j)}_{2E_{XY}}.\tag{MMD²}$$

**GPU 友善性**：三块各自是一张 Gram 矩阵。对 Gaussian 核，$K=\exp(-D/2\sigma^2)$，其中 $D_{ij}=\|x_i\|^2+\|x_j\|^2-2x_i\cdot x_j$ 由一次 matmul 得到；后续求和是独立的张量收缩，batch 完全并行、**无跨样本串行依赖、无需 SVD / 特征分解**（谱变体才需一次 `eigvalsh`，与 GSP §2.2.11.5 同路径）。核 $k$ 连续 ⇒ 损失连续 ⇒ 保持 §2.6 的 $Z$ 连续性契约，不引入量化瓶颈。切换核 / 目标分布只是 config，三档（tiny / small / large）共用同一实现。


<a id="math-L1568"></a>
<a id="sec-2.2.12.4"></a>
##### 2.2.12.4 Lean 形式化的核心：二阶不可区分 ⟹ 核可区分（witness）

本仓库的 Lean 只覆盖纯 $\mathbb R$ 代数，不证 Bochner / Fourier 唯一性（那部分以 prose 记录在 2.2.12.5）。但「核机制严格强于二阶统计」这一**可机器检验核心**已被证明：

**主定理** `equal_second_order_but_gaussian_mmd2_pos`：存在两个 batch

$$X=\{-1,1\}\ (n=2),\qquad Y=\{-2,1,1,0,0,0\}\ (m=6),$$

满足**均值都为 0、方差都为 1**（`witness_equal_second_order`，即 `witnessX_variance_one` / `witnessY_variance_one`）——故二者的均值、方差 / 协方差、以及任何作用于协方差的谱势族 / GSP 损失**完全相同**（二阶族无法区分它们）；但 Gaussian 核（$\sigma=1$）的 $\mathrm{MMD}^2(X,Y)>0$，**核机制可以区分**。

- 闭式由 `witness_mmd2_closed_form` 给出：
  $$\mathrm{MMD}^2=\tfrac59+\tfrac13 e^{-2}-\tfrac56 e^{-1/2}-\tfrac1{18}e^{-9/2}\quad(\approx 0.0947>0).$$
- 由于 `norm_num` 不能计算 `Real.exp`，正性用 **Bernoulli 有理界**（`exp_ge_bernoulli` / `exp_le_bernoulli`）归约为有理比较：
  $$e^{-2}\ge(15/16)^{32},\quad e^{-1/2}\le(8/9)^4,\quad e^{-9/2}\le(2/3)^9,$$
  得 $\mathrm{MMD}^2\ge \frac59+\frac13(15/16)^{32}-\frac56(8/9)^4-\frac1{18}(2/3)^9>0$，由 `norm_num` 闭合（约 $0.077>0$）。
- 互补定理 `mmd2_lin_eq_mean_dist_sq` 证明：**线性核**的 MMD² $=(\mu_X-\mu_Y)^2$——即便在 MMD 框架下，线性核也只看到一阶矩；要超越二阶必须用非线性特征核。这正是「协方差停在二阶」的精确原因。

> 这个 witness 与 §2.2.11 的 `witnessIsoNonGaussian`（$C=I$ 但四阶矩残差 $>0$）互补：后者证明**单矩阵谱机制**无法排除高阶矩退化，本节证明**核机制**可以检测这种退化——二者合起来精确刻画了二阶族的边界与核推广的外延。


<a id="math-L1587"></a>
<a id="sec-2.2.12.5"></a>
##### 2.2.12.5 诚实边界与与 GSP 的关系

**Lean 已证（纯 $\mathbb R$ 代数，无测度论）：**

1. `mmd2_lin_eq_mean_dist_sq`：线性核 MMD 只依赖均值（≤ 一阶）——线性特征的局限。
2. `equal_second_order_but_gaussian_mmd2_pos`：存在均值、方差完全相同但 Gaussian 核 MMD² $>0$ 的两 batch——核机制严格强于二阶。

**仍为 prose（标准结论，需测度论，不在本仓库 Lean 中证明，与 §1.0 的证明边界 同口径）：**

- Gaussian RBF 核是特征核 ⇒ 均值嵌入 $\mathbb P\mapsto\mu_{\mathbb P}$ 单射 ⇒ 匹配核均值 = 匹配全分布。这依赖 Bochner 定理与特征函数的 Fourier 唯一性。
- 因此本节 Lean 证明的是**区分方向**（核 ≠ 二阶）；**完备方向**（特征 ⇒ 全分布单射）是引用的标准定理。不夸大为「已在 Lean 中证明全分布单射」。

**与 GSP 的关系（精确，不混淆）：**

- GSP 是「**单个对称矩阵的谱 → 固定目标集**」（§2.2.11.4）。线性核 Gram 的谱 = 协方差谱，故 GSP 在线性核上 = 在协方差上 = 二阶约束。
- Gaussian 核均值嵌入 / MMD 是**向外的下一步**（§2.2.11 分类的轴 A3「全分布 / 高阶矩」）：它不是 GSP 的特例，也不取代 GSP——GSP 管矩阵谱到目标集的偏离，核 MMD 管分布形状。二者是**互补的反塌缩机制族**，可通过 config 切换或叠加，且都保持 $Z$ 连续。


<a id="math-L1604"></a>
<a id="sec-2.2.13"></a>
#### 2.2.13 从二阶谱到全分布谱：核 Gram 谱势族（Kernel Spectral Potential Family）

§2.2.12 用 **MMD**（核 Gram 上的二次型，本质是核均值嵌入的距离）证明了核机制严格强于二阶；但 §2.2.10/§2.2.11 的谱势族 / GSP 本身是「**对称矩阵的谱 → 标量损失**」的模板。本节把**同一个**谱势 $\rho$（`SpectralAntiCollapse.SpectralPotential`，满足非负 / 唯一零点在 $1$ / $\rho(0)>0$ / 连续）从协方差 $C$ 的谱搬到**中心化核 Gram** $K_c^k$ 的谱上：

$$
L_\rho^{\,k}(X) \;=\; \sum_{i=1}^{n} \rho\!\left(\lambda_i\!\left(\tfrac{1}{n}K_c^{k}(X)\right)\right),
\qquad K_c^{k} = (I-J)\,K^{k}\,(I-J),
$$

其中 $K^{k}_{ij}=k(x_i,x_j)$，$J=\tfrac1n\mathbf 1\mathbf 1^\top$ 是中心化矩阵；展开后

$$
(K_c^{k})_{ij} \;=\; k(x_i,x_j) \;-\; m_i \;-\; m_j \;+\; \bar m,\quad
m_i=\tfrac1n\!\sum_l k(x_i,x_l),\ \bar m=\tfrac1{n^2}\!\sum_{i,l}k(x_i,x_l).
$$

中心化的目的是去掉核均值的常数平移，使迹 / 谱反映分布的**散布**而非位置；$L_\rho^{\,k}$ 与 GSP 共用同一个 `spectralPenalty`，只是被作用谱的矩阵从 $C$ 换成了 $K_c^k$（`kernelSpectralPenalty`），并证明它只依赖谱的多重集（置换特征值不变，`kernelSpectralPenalty_permutation_invariant`）——坐标无关，是真正的「谱函数」。


<a id="math-L1622"></a>
<a id="sec-2.2.13.1"></a>
##### 2.2.13.1 恢复定理（机器验证）：线性核的非零谱与二阶协方差一致

当 $k$ 取线性核时，$K_c^{\text{lin}}=A_cA_c^\top$ 与 $A_c^\top A_c$ 的**非零特征值相同**；但 $n\times n$ Gram 和 $d\times d$ 协方差在 $n\ne d$ 时零特征值的重数不同。因此只有在丢弃结构零特征值、或把两边补到相同维度后，才能说谱多重集相同；若 $\rho(0)\ne0$（谱势公理恰要求 $\rho(0)>0$），直接对完整矩阵求和还会因零特征值个数不同而产生额外项。故不能不加限定地说“$L_\rho^{\text{lin}}$ 与协方差谱势损失逐字相等”。已验证的是以下迹恒等式和特征多项式关系：

1. **迹层面（一般 $n$）**：$\operatorname{tr}(K_c^{\text{lin}})=n\cdot\operatorname{Var}$，故 $\operatorname{tr}(K_c^{\text{lin}})/n=\operatorname{Var}$——线性核谱迹恰好是二阶量。先证一般恒等式 $\operatorname{tr}(K_c)=\sum_i k(x_i,x_i)-\tfrac1n\sum_{i,j}k(x_i,x_j)$（`kernelGramTrace_eq`），代入线性核并用平行轴恒等式得 `linear_kernel_trace_eq_n_variance`。
2. **特征多项式层面（一般维数 $d$）**：对任意中心化 batch 矩阵 $A_c$（$n\times d$，行 = 去均值后的样本），中心化线性 Gram $A_cA_c^\top$（$n\times n$）与协方差阵 $A_c^\top A_c$（$d\times d$）的特征多项式只差 $X$ 的幂：

$$
X^{\,d}\cdot\chi_{\!A_cA_c^\top}(X) \;=\; X^{\,n}\cdot\chi_{\!A_c^\top A_c}(X),
$$

由 Sylvester 恒等式 `Matrix.charpoly_mul_comm'` 直接机器验证（`linear_gram_covariance_charpoly_same_nonzero`）。结论：**非零特征值完全相同**（谱定理的标准解释，见下）。取 $d=1$ 即一维：唯一非零特征值 $=A_c^\top A_c=\sum_i(x_i-\mu)^2=n\cdot\operatorname{Var}$，与迹层面一致。

两层合起来支持“线性核的非零谱/迹恢复二阶统计”，但不支持不同尺寸完整谱上的未归一化谱势损失直接相等。要得到后者，需固定 $n=d$ 且无额外零谱，或显式扣除结构零/补齐零并统一归一化；这些条件应写入后续实现与命题。

> 说明：Lean 只验证特征多项式的代数恒等式；「特征多项式相同 ⇒ 非零谱相同」是谱定理的标准推论，沿用本仓库把「可对角化 / 谱」作为前提的风格（`SpectralAntiCollapse` 的 `Diagonalizable`），不在这里重证谱定理。


<a id="math-L1639"></a>
<a id="sec-2.2.13.2"></a>
##### 2.2.13.2 核迹区分 witness；“谱势严格更强”仍未证明

存在两 batch，**均值和一维方差相同**（均值 $0$、方差 $1$，故线性核谱迹 $/n$ 相同），且中心化 **Gaussian** 核 Gram 的**未归一化迹**不同。这只能说明核 Gram 的某个谱统计量可区分它们，**不能直接证明一个满足唯一零点公理的谱势在 $K_c/n$ 上严格强于二阶**。沿用 §2.2.12 的 witness：

$$
X=\{-1,1\},\qquad Y=\{-2,1,1,0,0,0\}.
$$

- `witness_second_order_trace_equal`：$\operatorname{tr}(K_c^{\text{lin}})(X)/2=\operatorname{tr}(K_c^{\text{lin}})(Y)/6=1$（由恢复定理 + `witnessX/Y_variance_one`），即二阶谱迹完全一致。
- 闭式展开（`witness_gauss_trace_X` / `witness_gauss_trace_Y`）：

$$
\operatorname{tr}(K_c^{\text{gauss}})(X)=1-e^{-2},\qquad
\operatorname{tr}(K_c^{\text{gauss}})(Y)=\tfrac{11}{3}-\tfrac23 e^{-9/2}-e^{-2}-2e^{-1/2}.
$$

- 关键严格不等式（`exp_bound_for_trace`）：因 $-\tfrac92<0$、$-\tfrac12<0$，由 `Real.exp_lt_one_iff` 得 $e^{-9/2}<1$、$e^{-1/2}<1$，故 $e^{-9/2}+3e^{-1/2}<4$，于是

$$
\operatorname{tr}(K_c^{\text{gauss}})(Y)-\operatorname{tr}(K_c^{\text{gauss}})(X)
=\tfrac23\bigl(4-e^{-9/2}-3e^{-1/2}\bigr)>0.
$$

- `witness_gauss_trace_X_lt_Y`：未归一化的 $\operatorname{tr}(K_c^{\text{gauss}})(X)<\operatorname{tr}(K_c^{\text{gauss}})(Y)$。由于迹 $=\sum_i\lambda_i$，这确实说明两个 Gram 的谱不同；但“取迹”不是满足 $\rho(s)=0\iff s=1$ 的谱势，且两批 $n$ 不同、式 (2.2.13) 的损失还先除以 $n$，所以不能由此推出 $L_\rho^k(X)\ne L_\rho^k(Y)$，更不能推出整个核谱势族严格强于二阶。`witness_kernel_spectral_trace_distinction` 只综合上述迹事实（旧名 `witness_kernel_spectral_strictly_stronger` 仅作兼容保留，不再表达已证的严格强弱）。

**同 $n$ 归一化检查（2026-12-04 新增）。** 令 $X_6$ 为 $X$ 中两点各重复三次，则 $n=6$，且 `witnessX6_Y_same_mean_variance` 证明 $X_6,Y$ 的均值和方差都为 $(0,1)$，`witness_second_order_trace_X6_Y_equal` 证明线性核 $\operatorname{tr}(K_c)/6$ 相同。另一方面，`witness_gauss_trace_Y_lt_X6` 与 `witness_normalized_gauss_trace_Y_lt_X6` 给出

$$
\frac{\operatorname{tr}(K_c^{\mathrm{gauss}})(Y)}6
<
\frac{\operatorname{tr}(K_c^{\mathrm{gauss}})(X_6)}6,
$$

方向与原先不同 $n$ 的未归一化比较 $X<Y$ 相反。这不是核方法无效，而是说明：**要证明式 (2.2.13) 的严格强弱，必须固定 $n$、固定合法 $\rho$，计算 $K_c/n$ 的实际谱和**。在完成该 witness 前，§2.2.13 的“严格强于二阶”应视为待证；§2.2.12 的 Gaussian MMD witness 是另一条独立且已通过的结论。

> 原 X2/Y6 迹不等式只需 `Real.exp_lt_one_iff` 与 `linarith`；新增 X6/Y6 的反向比较使用 Bernoulli 下界及 $\exp2>5$ 的有理估计。两者都没有计算矩阵特征值或具体谱势 $\rho$ 的和，因此不能替代实际谱损失 witness。


<a id="math-L1676"></a>
<a id="sec-2.2.13.3"></a>
##### 2.2.13.3 GPU 友善性

与 GSP（§2.2.11.5）**同一条计算路径**：

- $K_c^k=(I-J)K^k(I-J)$ 由一次 matmul + 逐元素 op 得到；Gaussian 核的 $K^k=\exp(-D/2\sigma^2)$，其中 $D_{ij}=\|x_i\|^2+\|x_j\|^2-2x_i\cdot x_j$ 由一次 matmul 得到。
- 谱势只需一次 `eigvalsh`（与 GSP 完全相同的开销）；核 $k$ 连续 ⇒ $K_c^k$ 连续 ⇒ $L_\rho^{\,k}$ 连续 ⇒ 保持 §2.6 的 $Z$ 连续性契约，不引入量化瓶颈。
- 切换核 $k$（线性 ↔ Gaussian ↔ 其它）与谱势 $\rho$ 都只是 config，同一实现可在 tiny / small / large 三档间伸缩（§模型规模规则）：CPU 冒烟用线性核 + 小 $n$ 验证恢复定理，GPU 上换 Gaussian 核 + 真实数据验证全分布区分。


<a id="math-L1684"></a>
<a id="sec-2.2.13.4"></a>
##### 2.2.13.4 诚实边界与与 GSP / MMD 的关系

**Lean 已证（纯 $\mathbb R$ 代数）：** 线性核 Gram 与协方差 Gram 的特征多项式恒等式及迹公式；均值、方差相同的特定 batch 上 Gaussian 未归一化核迹不同，以及同 $n=6$ 的归一化迹 witness。**未证**：具体合法 $\rho$ 作用于 $K_c/n$ 时的损失严格强于二阶。

**仍为 prose（与 §2.2.12.5 同口径）：** Gaussian RBF 是特征核 ⇒ 核均值嵌入单射，依赖 Bochner 定理 + Fourier 唯一性；本节不证。

**不夸大的精确关系：**

- **与 GSP**：是**同一模板换作用矩阵**。线性核时有非零谱/迹恢复关系；非线性核提供了不同的谱统计对象，但是否对所有合法 $\rho$ 或某个具体 $\rho$ 严格超出二阶，当前尚无实际谱损失 witness。它落在 §2.2.11 分类表的 **A1（作用对象：中心化核 Gram 谱）× A3（潜在的全分布摘要）**。
- **与核 MMD（§2.2.12）**：互补，不互推。MMD 是核 Gram 上的二次型，看核均值嵌入的距离（分布的**均值**摘要）；核谱势看中心化核 Gram 的**谱**（分布形状的**谱**摘要）。谱匹配 ≠ 均值匹配：存在均值相同但谱不同的分布，也可能反之——二者是全分布的两种不同摘要，可 config 切换或叠加，都保 $Z$ 连续。
- **谱是摘要，不是全分布本身**：即使核为特征核，$K_c^k$ 的谱也只是分布的一个谱摘要（中心化 Gram 的谱），不等价于分布本身；现有 witness 只说明某些核迹不同；它既未证明具体谱势损失严格强于二阶，也未回答谱是否完备区分所有分布。


<a id="math-L1696"></a>
<a id="sec-2.2.13.5"></a>
##### 2.2.13.5 核统计与 $\bar M$ 累积记忆的兼容性（S1 可用性推导）

**问题**：§2.2.12 / §2.2.13 的核 MMD 与核谱势都基于**当前 batch 的核 Gram** $K^k$，在小 batch（$B\le 3$，S1 典型）下 $K^k$ 秩亏、高阶信息几乎为零（与二阶协方差 $B=2$ 秩亏同病，§2.2.8 项目 9）。能否像二阶矩那样，把核统计量交给累积记忆 $\bar M$ 跨 step 累积，使核机制在 S1 可用？

**结论（推导）：不能从 $\bar M$ 的现有矩存储恢复，除非新增存储结构。**

$\bar M$ 存二阶充分统计量 $(n,\mu,C)$（[`cumulative_memory.py`](file:///home/simon-ma/JEPA/model/cumulative_memory.py) `_FIELDS`）；方向 A/A+（§2.2.14.8）把它扩展到**边际**高阶矩 $M^k_j=\mathbb E[z_j^k]$（每维）。核机制需要的量是核均值嵌入 $\mu_{\mathbb P}(z')=\mathbb E_{z\sim\mathbb P}[k(z,z')]$ 或 MMD² 自项 $\mathbb E_{z,z'\sim\mathbb P}k(z,z')$。对独立同分布 $z,z'$，多项式核 $k(z,z')=(z^\top z'+c)^p$ 展开为 $\sum_{r=0}^p\binom{p}{r}c^{p-r}(z^\top z')^r$，而

$$\mathbb E_{z,z'}[(z^\top z')^r]=\sum_{j_1,\dots,j_r}\bigl(\mathbb E[z_{j_1}\cdots z_{j_r}]\bigr)^2,$$

即由 $r$ 阶**联合**矩张量决定。据此分档：

- **$r\le 2$（$p\le 2$ 多项式核 / 线性核）**：$\mathbb E[z_j z_l]=C_{jl}+\mu_j\mu_l$ 完全由 $(\mu,C)$ 恢复；但线性核 MMD 只看均值（`mmd2_lin_eq_mean_dist_sq`，≤1 阶），$p=2$ 核 MMD 等价于二阶约束（中心化后 $\|C\|_F^2\to d$，与 $\lambda(C)\to 1$ 等价），**不超出谱势族 / GSP 已覆盖的二阶范围**，不提供新信息。
- **$r\ge 3$（$p\ge 3$ 多项式核）**：需 $r$ 阶**联合**矩（如 $\mathbb E[z_j z_l z_m]$，含不同指标）。方向 A 只存**边际** $M^r_j=\mathbb E[z_j^r]$，不含交叉高阶矩；存 $r$ 阶联合矩张量需 $[d^r]$ 存储（$d=768,\ r=4$ 时 $\sim 3.5\times 10^{11}$，不可行）。故 $\bar M$（含 A+ 边际扩展）**不能**恢复 $p\ge 3$ 多项式核 MMD。
- **Gaussian RBF 核**：$k=\exp(-\|z-z'\|^2/2\sigma^2)=\sum_{r\ge 0}\frac{(-1)^r}{r!(2\sigma^2)^r}\|z-z'\|^{2r}$ 含**任意阶**项，有限阶矩无法精确恢复。
- **核谱势**（中心化核 Gram $K_c^k$ 的谱）：是样本级算子谱，依赖 $\{z_i\}$ 的两两结构，不是分布矩的函数——即使全阶矩也不能从矩恢复（非线性映射）。

已有 Lean witness 直接佐证二阶矩不足以决定核量：`witness_equal_second_order`（§2.2.12）构造了均值 $=0$、方差 $=1$ 但 Gaussian 核 MMD² $>0$ 的两个分布（`equal_second_order_but_gaussian_mmd2_pos`）。

**推论：S1 的全分布 / 高阶约束路径。**

- **已可用**：`score_anchor`（EBReg，§2.2.9）把 $Z$ 推向解析固定目标 $\mathcal N(0,I)$（score $=-z$），不依赖批统计、也不依赖累积核统计，$B=1$ 有效、塌缩处逃逸梯度非零（`collapse_score_anchor_pos_of_ne_zero`），且现已全程开启（`score_anchor_start` 默认 0.0，与课程阶段解耦，见 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) `curriculum_stage`）。这是当前 S1 最稳健的全分布兜底。
- **若要核机制进 S1**：需扩展 $\bar M$ 存**随机傅里叶特征（RFF）均值** $\bar\phi=\frac{1}{n}\sum_i\phi(z_i)$（$\phi$ 为 $k$ 的 RFF 映射，固定维 $m$），目标 $\mathbb E_{z\sim\mathcal N(0,I)}[\phi(z)]$ 解析可算；$\bar\phi$ 跨 step 可累积、小 batch 友好。但这是**新存储结构**（既非 $(n,\mu,C)$ 也非边际高阶矩），需新推导（RFF 近似误差界、与 §2.6 $Z$ 连续性契约、小 batch 累积稳定性）+ Lean 验证，目前未做——按 AGENTS.md 门禁，落地前必须先补推导与证明，否定即停止。

> **空间相对性补注（2026-12-03）**：本节「核机制在 S1 不可用」的结论是**空间相关**的——它针对 align 投影空间（$n=B_{\text{eff}}\ll d$，核 Gram 恒秩亏）。在 backbone token $Z$ 空间，$n=B_{\text{eff}}\times N$（$N$ = 每图 token 数），0.3b 及以上单图即有 $N>d$，当前 microbatch 的核 Gram 可**绕过 $\bar M$ 直接计算**，S1 可用、无需 RFF 新存储。完整推导见 **§2.2.13.8**；§2.2.13.7 轴 4 的状态据此更新。


<a id="math-L1722"></a>
<a id="sec-2.2.13.6"></a>
##### 2.2.13.6 拉回度量加权的 score 锚（轴 3 推广）

> **【实现状态 · 未实现，仅推导；Lean 待证】** 本节把上一条「`score_anchor` 可作 S1 全分布兜底」的结论沿**度量轴**推广：用解码器拉回度量 $\mathbf{G}=J_D^\top J_D$ 给 score 锚的残差 $z+s_\psi(z)$ 加权，使其只在「解码器可读出的方向」推熵。默认关闭 = 逐字等价当前欧氏行为（向后兼容）。按 AGENTS.md 门禁，本节**只完成推导**；落地前须先完成 §2.2.13.6.7 所列 Lean 证明，否定即停止。本节不含任何代码改动。


<a id="math-L1726"></a>
<a id="sec-2.2.13.6.1"></a>
###### 2.2.13.6.1 动机：当前欧氏 score 锚浪费了不可解码方向上的容量

当前实现（[flow.py](file:///home/simon-ma/JEPA/model/flow.py) `score_anchor_loss`，§2.2.9 / §2.2.8 L707）：

$$
\mathcal{L}_{\text{anchor}}(z,s_\psi)=\bigl\|z+s_\psi(z)\bigr\|_2^2,\qquad s^*(z)=-z\ \text{（目标 }\mathcal N(0,I)\text{ 的 score）}.
$$

Lean 已证（[EBReg.lean](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/EBReg.lean)）：`gauss_score_anchor_zero`（$s=-z\Rightarrow$ 损失 $=0$）、`collapse_score_anchor_pos_of_ne_zero`（$s=0\land z\ne0\Rightarrow$ 损失 $>0$，塌缩处逃逸梯度非零）。

问题：$\|\cdot\|_2^2$ 对 $d$ 个潜方向**一视同仁**。但由 §2.1.1 / §4.1.7，潜空间 $Z$ 中只有 $\mathrm{im}\,J_D^\top=T_z\mathcal M$ 这 $r=\mathrm{rank}(J_D)\le\min(|\mathcal V|,d)$ 维子空间是**解码器可读出**的；正交补 $\ker J_D=(\mathrm{im}\,J_D^\top)^\perp$ 内的任何变化都不影响解码输出 $D(z)$。在 $\ker J_D$ 里推熵是**纯浪费容量**——既不改善下游解码，还可能让该方向无约束漂移。轴 3 的想法：让 score 锚的残差只在可解码方向上被度量。


<a id="math-L1738"></a>
<a id="sec-2.2.13.6.2"></a>
###### 2.2.13.6.2 定义：拉回度量加权残差

令 $\mathbf{G}(z)=J_D(z)^\top J_D(z)\in\mathbb R^{d\times d}$ 为解码器拉回度量（§2.1.1、§2.2.6 方案 (a)），定义

$$
\mathcal{L}_{\text{anchor}}^G(z,s_\psi)
=\bigl\|z+s_\psi(z)\bigr\|_{\mathbf{G}(z)}^2
=\bigl(z+s_\psi\bigr)^\top\mathbf{G}(z)\,\bigl(z+s_\psi\bigr)
=\bigl\|J_D(z)\,\bigl(z+s_\psi(z)\bigr)\bigr\|_2^2.
$$

最后一个等号是 **GPU 友善的 JVP 形式**：只需一次 Jacobian-vector product $J_D(z)\,v$（$v=z+s_\psi$），不必显式构造 $d\times d$ 的 $\mathbf{G}$——与 §2.2.6 L574、§2.2.10.4 同一路径，$O(1)$ 串行深度。

基本性质（复用 [Retraction.lean](file:///home/simon-ma/JEPA/lean-math/LeanMath/Decoder/Retraction.lean)）：

- $\mathbf{G}\succeq0$（半正定，构造即得）；
- $\mathrm{rank}(\mathbf{G})=\mathrm{rank}(J_D)=r\le\min(|\mathcal V|,d)$（`rank_pullbackMetric_eq_rank`、`rank_pullbackMetric_le_min`、`rank_pullbackMetric_le_vocab`、`rank_pullbackMetric_le_latent`）；
- 本架构恒有 $|\mathcal V|\gg d$（词表远大于潜维度），故 **generic 下 $r=d$，$\mathbf{G}\succ0$ 满秩**。


<a id="math-L1757"></a>
<a id="sec-2.2.13.6.3"></a>
###### 2.2.13.6.3 语义：只在可解码方向推熵（与 §4.1.7 软投影的关系）

$\|v\|_{\mathbf{G}}^2=\|J_D v\|^2=0\iff v\in\ker J_D$。于是：

- $v\in\mathrm{im}\,J_D^\top$（可解码方向 = 切空间 $T_z\mathcal M$，§4.1.7）：$\|v\|_{\mathbf{G}}^2>0$，残差被惩罚，逃逸梯度流入此方向；
- $v\in\ker J_D$（不可解码方向）：权重 $=0$，梯度不流入——不浪费容量在解码器看不见的方向。

与 §4.1.7 软投影 $P_z=J_D^+J_D$ 的**区别**（二者不等价，勿混淆）：

| | $P_z$（§4.1.7 retraction） | $\mathbf{G}$（轴 3） |
|---|---|---|
| 性质 | $\mathrm{im}\,J_D^\top$ 上的正交投影，二值权重 $\{0,1\}$ | 按 $J_D$ 奇异值平方 $\sigma_i^2$ 软加权， graded |
| 几何 | 把向量硬投到可解码子空间，保留像上的欧氏范数 | 在可解码子空间内**再**按奇异值大小分级惩罚弱可解码方向 |
| 光滑性 | 投影在 $\ker$ 边界有 kink | 关于 $z$ 处处光滑的二次型 |
| 退化 | $J_D=I\Rightarrow P_z=I$（欧氏） | $J_D=I\Rightarrow \mathbf{G}=I$（欧氏）——**逐字恢复旧行为** |

轴 3 选 $\mathbf{G}$ 而非 $P_z$ 的理由：(i) 光滑二次型，损失无投影扭结；(ii) 自然表达「解码置信度」（$\sigma_i$ 小的方向少推）；(iii) $\mathbf{G}=I$ 时精确退化为欧氏锚，是默认关闭 = 旧行为的数学保证（§2.2.13.6.7 `pullback_metric_recovers_euclidean`）。


<a id="math-L1775"></a>
<a id="sec-2.2.13.6.4"></a>
###### 2.2.13.6.4 梯度与不动点保持（$\mathbf{G}$ 必须 stop-grad）

按 §2.2.6 L574 工程注记：$\mathbf{G}$ 随解码器 $D$ 训练漂移，若对 $D$ 反传会让损失追逐移动的地面度量、导致不稳定。因此**对 $\mathbf{G}$ 做 stop-gradient**（与 $s_\psi$ 本就 stop-grad 一致），每步把 $\mathbf{G}$ 视为固定度量。此时 $\mathcal{L}^G$ 对 $z$ 的唯一可训练依赖是残差里的显式 $z$：

$$
\nabla_z\mathcal{L}^G=2\,\mathbf{G}(z)\,\bigl(z+s_\psi(z)\bigr).
$$

这正是残差 $f(z)=\|z+s_\psi\|^2$ 关于度量 $\mathbf{G}$ 的**黎曼梯度**（自然梯度形式 $\mathrm{grad}_{\mathbf G}f=\mathbf G^{-1}\nabla f$ 的「前向」版本：损失本身是 $v^\top\mathbf G v$，其梯度即 $2\mathbf G v$）。

**不动点保持**（核心：不破坏目标）。驻点 $\nabla_z\mathcal{L}^G=0$：

$$
\mathbf{G}(z)\,(z+s_\psi(z))=0\iff z+s_\psi(z)\in\ker\mathbf{G}=\ker J_D.
$$

- **满秩情形**（generic，$|\mathcal V|\gg d$）：$\ker\mathbf{G}=\{0\}$，故 $z+s_\psi(z)=0\iff s_\psi(z)=-z=s^*(z)$。**唯一全局极小元仍是高斯 score，目标 $\mathcal N(0,I)$ 未被移动**——轴 3 只重塑收敛盆地与梯度方向，不改不动点。
- **秩亏情形**（$r<d$，理论边界）：驻点容许 $z+s_\psi\in\ker J_D$。但这些方向解码器不可见，故**解码可见的残差投影仍被压到零**；$\ker J_D$ 内的残余自由度对下游无影响，与 §4.1.7 retraction「潜变量只约束到可解码投影」的哲学一致。


<a id="math-L1794"></a>
<a id="sec-2.2.13.6.5"></a>
###### 2.2.13.6.5 塌缩排除（带条件：特性而非 bug）

塌缩区 $s_\psi\approx0$（score 头退化 / 死掉）时：

$$
\mathcal{L}^G\approx z^\top\mathbf{G}(z)\,z=\|J_D z\|^2.
$$

- 欧氏锚：$\|z\|^2>0\iff z\ne0$（`collapse_score_anchor_pos_of_ne_zero`，**无条件**），在**所有**方向提供逃逸梯度。
- 度量加权锚：$\|J_D z\|^2>0\iff z\notin\ker J_D$（**有条件**），只在**可解码方向**提供非零逃逸梯度。

这是**特性不是 bug**：$\ker J_D$ 内的塌缩对解码器不可见、不消耗下游信号，锚无需在那里费力；逃逸力被集中到见效的方向。但代价是 Lean 见证必须携带侧条件 $z\notin\ker J_D$（或满秩假设），不能像欧氏版那样无条件成立——见 §2.2.13.6.7。

**失效边界（诚实）**：若解码器自身塌缩（$J_D\to0$，$\mathbf{G}\to0$），则 $\mathcal{L}^G\to0$ 处处成立，锚失去全部信号。这正是 §2.2.14 Calib-R 校准集与**欧氏锚（默认保留）**必须兜底的 regime——轴 3 是 $\mathbf{G}$ 健康时的**增强 / 补充**，不是替代。


<a id="math-L1809"></a>
<a id="sec-2.2.13.6.6"></a>
###### 2.2.13.6.6 契约核对（AGENTS.md 门禁逐项）

- **$Z$ 连续性（§2.6）**：$\mathbf{G}(z)=J_D(z)^\top J_D(z)$ 是 $z$ 的光滑函数（解码器为光滑神经网络），损失关于 $z$ 连续。**无量化、无潜空间离散化**——$Z$ 连续契约保持。（对比 §2.2.13.5 RFF 提案需单独论证连续性，本项自动满足。）
- **反塌缩目标不变**：满秩时唯一极小元仍是 $s=-z$，$\mathcal N(0,I)$ 不动（§2.2.13.6.4）。
- **不引入语义量化瓶颈**：$\mathbf{G}$ 是连续实值矩阵，无聚类 / 离散化，不破坏 $Z$ 的连续信息流。
- **小 batch 友善**：score_anchor 本就逐 token 逐样本，不依赖批统计（§2.2.13.5 已述 $B=1$ 有效）；$\mathbf{G}$ 也是逐样本 $J_D$，无批聚合。$B\in\{1,2,4\}$ 下行为不变，不引入大批量统计依赖。
- **GPU 友善**：JVP 形式 $\|J_D(z)v\|^2$ 一次反向-mode autograd 即得（与 §2.2.10.4 同路径，$O(1)$ 串行深度）；$d$ 小时也可显式构造 $\mathbf{G}$ 后一次 matmul。bf16/AMP、`torch.compile` 友好，无融合 kernel 依赖。三档通用：tiny/small 的 $d$ 小到显式矩阵更省，0.3B–7B 走 JVP。
- **默认关闭 = 逐字旧行为**：引入开关 `score_anchor_metric` ∈ {`euclidean`(默认), `pullback`}（或混合权重 $w_G$，默认 $0$）。默认时 $\mathcal{L}^G$ 不参与，[flow.py](file:///home/simon-ma/JEPA/model/flow.py) `score_anchor_loss` 路径完全不变，向后兼容。
- **与既有机制正交、不冗余**：$\mathbf{G}$ 加权是「在 score_anchor 内部给方向加权」，**不是**新增独立正则项；与 var/cov/gauss/spectral（§2.2.8）正交（那些是边缘统计约束，本项是 score 场的度量几何）。收敛后仍由 `score_anchor_target_subsumes_second_order`（§1.0 表）蕴含同空间全部二阶，结论不变。


<a id="math-L1819"></a>
<a id="sec-2.2.13.6.7"></a>
###### 2.2.13.6.7 Lean 门禁（待证，落地前必须全部通过）

下列命题须在 [EBReg.lean](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/EBReg.lean) 现有标量框架内扩展，或新增 `AntiCollapse/PullbackMetric.lean`（后者可先把 $J_D$、$\mathbf{G}$ 作为抽象引入，复用 [Retraction.lean](file:///home/simon-ma/JEPA/lean-math/LeanMath/Decoder/Retraction.lean) 的 `rank_pullbackMetric_*`）。**任一命题被 Lean 否定，即按 AGENTS.md 规则 3 停止，不得落地代码。**

| 命题 | 陈述 | 作用 | 依赖 |
|---|---|---|---|
| `pullback_metric_nonneg` | $\forall v,\ v^\top\mathbf{G}v\ge0$ | $\mathbf{G}$ 半正定，损失良定 | 构造 |
| `pullback_metric_zero_iff_kernel` | $v^\top\mathbf{G}v=0\iff v\in\ker J_D$ | 可解码方向判据 | `rank_pullbackMetric_eq_rank` |
| `pullback_metric_anchor_target_zero` | $\mathbf{G}$ 满秩 $\Rightarrow(\mathcal{L}^G=0\iff s=-z)$ | 满秩时不动点唯一 = 目标 | `pullback_metric_zero_iff_kernel` |
| `pullback_metric_collapse_pos_decodable` | $z\notin\ker J_D\land s=0\Rightarrow\mathcal{L}^G>0$ | 可解码方向塌缩排除（`collapse_score_anchor_pos_of_ne_zero` 的条件化版本） | `pullback_metric_zero_iff_kernel` |
| `pullback_metric_gradient_formula` | $\mathbf{G}$ 常量（stop-grad）$\Rightarrow\nabla_z\mathcal{L}^G=2\mathbf{G}(z)(z+s)$ | 黎曼梯度形式，训练有效性 | 多元微分 |
| `pullback_metric_recovers_euclidean` | $\mathbf{G}=I\Rightarrow\mathcal{L}^G=\mathcal{L}_{\text{anchor}}$（欧氏） | 默认关闭 = 旧行为（向后兼容证明） | 定义 |

另需 1D 标量 sanity witness（镜像 EBReg.lean）：取 $J_D=[1]$（$1\times1$），则 $\mathbf{G}=[1]$，$\mathcal{L}^G$ 退化为 `scoreAnchorLoss s z = (s+z)^2`——验证轴 3 是现有已证机制的保守推广而非另起炉灶。


<a id="math-L1834"></a>
<a id="sec-2.2.13.6.8"></a>
###### 2.2.13.6.8 诚实边界

- **满秩是 generic 而非 guaranteed**：若 $|\mathcal V|\le d$ 或解码器退化，$\ker J_D$ 非平凡，$\mathcal{L}^G$ 只约束可见投影（§2.2.13.6.4 秩亏分支）。本架构 $|\mathcal V|\gg d$ 恒成立，此为理论完备性而非实际风险。
- **$\mathbf{G}$ stop-grad 是近似**：严格说 $\mathbf{G}$ 随 $D$ 演化，stop-grad 忽略了「度量改善应降低残差代价」的二阶反馈。与 §2.2.6 L574 工程注记一致，是**稳定性换取的近似**；若将来要去掉 stop-grad，须新证「带度量自适应的不动点仍收敛」（新命题，走同一门禁）。
- **不解决解码器自身塌缩**（$\mathbf{G}\to0$）：需 Calib-R / 欧氏锚兜底（§2.2.13.6.5）。
- **未证即未实现**：本节为纯推导文档；在 §2.2.13.6.7 全部 Lean 命题通过前，不得修改 `score_anchor_loss`、`losses.py` 或任何 config。


<a id="math-L1841"></a>
<a id="sec-2.2.13.7"></a>
##### 2.2.13.7 score_anchor 推广轴总览与待办（backlog 记录，未推导）

> **【实现状态 · backlog 记录，未推导】** 本节只把 score_anchor 的四条正交推广轴**登记在案**，作为后续工作的索引，**不含任何新推导、不含代码改动**。轴 3 已完成推导（§2.2.13.6）；轴 1 / 轴 2 / 轴 4 均为待办，落地前必须先在 math.md 完成推导 + Lean 核心命题验证（AGENTS.md 门禁），否定即停止。

四条推广轴（来自对当前 $\mathcal{L}_{\text{anchor}}=\|z+s_\psi(z)\|^2$ 形式的逐项泛化分析）：

| 轴 | 推广形式 | 解决 / 作用 | 风险 | 优先级 / 状态 |
|---|---|---|---|---|
| **轴 1** | 一般目标分布 → 条件目标 $p^*(z\mid c)$ | 静态塌缩修复的关键 | 中（需先确定 $c$ 的获取） | 高，但应等 §5 自反馈落地时一起做 · 未推导 |
| **轴 2** | 一般 score-matching 目标形式 → 多尺度 / 切片 score matching | 数值稳定性 | 低 | 中：作为 score_anchor 的数值改进 · 未推导 |
| **轴 3** | 拉回度量加权（$\mathbf{G}=J_D^\top J_D$ 加权残差） | 只在可解码方向推熵，避免 $\ker J_D$ 方向浪费容量 | 解码器自塌缩（$\mathbf{G}\to0$）时失效，需欧氏锚 / Calib-R 兜底（§2.2.13.6.5） | ✅ 已推导（§2.2.13.6）· Lean 待证（§2.2.13.6.7）· 未实现 |
| **轴 4** | 核化 MMD / 核谱势下放到 backbone token $Z$（score-free 全分布匹配，绕过 $\bar M$） | 全分布匹配的 score-free 替代，补跨维联合高阶盲区（盲区 2） | align 空间依赖批统计、S1 不友好（§2.2.13.5）；**token 空间 $n=B\times N\gg d$ 可绕过 $\bar M$，S1 可用**（§2.2.13.8） | ✅ 已推导（§2.2.13.8）· Lean 待证（§2.2.13.8.7）· 未实现 |

说明：

- **轴 1 / 轴 2** 的各行措辞逐字录自原始推广分析；**轴 3** 行由 §2.2.13.6 推导结论回填；**轴 4** 行由 §2.2.13.8 推导结论回填（2026-12-03 新增：核机制在 token 空间绕过 $\bar M$、S1 可用）。
- 四轴地位不同：轴 3 与轴 4 均已进入「推导完成、待 Lean」阶段（轴 3 §2.2.13.6、轴 4 §2.2.13.8）；轴 1 依赖 §5 自反馈的条件信号 $c$，不宜提前；轴 2 是数值稳定性改进，风险低但收益中等。轴 4 在 align 空间仍受小 batch 约束（§2.2.14），但在 token 空间已绕过该约束（§2.2.13.8），故是补盲区 2（跨维联合高阶）的候选主路径，待 Lean 验证后评估。
- 任一新轴启动时，须在本节把对应行的「状态」从「未推导」更新为「推导中 → 已推导 / 已 Lean / 已落地」，并在 math.md 新增该轴的推导节（参照 §2.2.13.6 的结构：动机 / 定义 / 语义 / 梯度与不动点 / 塌缩排除 / 契约核对 / Lean 门禁 / 诚实边界），保持代码与数学不脱节。


<a id="math-L1860"></a>
<a id="sec-2.2.13.8"></a>
##### 2.2.13.8 核机制下放到 backbone token $Z$：绕过 $\bar M$ 的 S1 可用性（2026-12-03 推导，待 Lean 验证）

> **【实现状态 · 未实现，仅推导；Lean 待证】** 本节证明 §2.2.13.5「核机制在 S1 不可用」的障碍在 backbone token $Z$ 空间**不成立**：token 样本数 $n=B\times N$ 在真实预设（0.3b+）下单图即超过 $d$，可直接对当前 microbatch 的 token 张量构造核 Gram $K^k$，**无需 $\bar M$ 累积、无需 RFF 新存储**，从而在小 batch（$B=1$）下原生支撑核机制（核 MMD / 核谱势），补二阶谱势族覆盖不了的**盲区 2（跨维联合高阶退化 / copula）**。按 AGENTS.md 门禁，本节**只完成推导**；落地前须先补 §2.2.13.8.7 所列 Lean 命题，否定即停止。本节不含任何代码改动。


<a id="math-L1864"></a>
<a id="sec-2.2.13.8.1"></a>
###### 2.2.13.8.1 问题重述

§2.2.13.5 证明：核机制（核 MMD / 核谱势）需要的统计量**无法从 $\bar M$ 现有矩存储 $(n,\mu,C)$ + 边际 M3/M4 恢复**——$p\ge3$ 多项式核需 $r$ 阶**联合**矩张量 $[d^r]$（$d=768,r=4$ 时 $\sim3.5\times10^{11}$，不可行），Gaussian 核含任意阶项，核谱势是样本级算子谱（非线性映射，非矩函数）。该节推论的出路是扩展 $\bar M$ 存 RFF 均值——新存储结构，未推导未证明。

但该结论隐含一个前提：**样本数 $n$ 太小，必须靠 $\bar M$ 跨 step 累积才能得到有意义的核统计**。这个前提在 align 空间成立（$n=B_{\text{eff}}\le 6\ll d$，核 Gram 恒秩亏、高阶信息几乎为零），在 token 空间**不成立**。


<a id="math-L1870"></a>
<a id="sec-2.2.13.8.2"></a>
###### 2.2.13.8.2 关键事实：两个空间的样本数 $n$ 不在一个量级

token 空间的样本是**摊平后的 token 向量**：$n=B_{\text{eff}}\times N$（$N$ = 每图 token 数，文本硬对齐长度 = $N$，pad 位排除）。逐档核对 $N$ 与 $d$（[config.py](file:///home/simon-ma/JEPA/model/config.py) `PRESETS`，$N=\lceil\text{image}/\text{patch}\rceil^2$）：

| preset | $N$ | $d$ | $B_{\text{eff}}=1$ 时 $n=N$ | $n\ge d$？ |
|---|---|---|---|---|
| tiny | 16 | 64 | 16 | ❌（守卫旁路） |
| small | 16 | 128 | 16 | ❌ |
| base | 64 | 256 | 64 | ❌ |
| **0.3b** | **1024** | 256 | 1024 | ✅ |
| **1b** | 1024 | 512 | 1024 | ✅ |
| **3b** | 4096 | 768 | 4096 | ✅ |
| **7b** | 4096 | 1024 | 4096 | ✅ |

> **结论**：0.3b 及以上，**单张图像的 token 数 $N$ 就超过 $d$**。即便 microbatch $B=1$，token 空间 $n=N>d$，线性核 Gram（= 协方差）可满秩、非线性核 Gram 可携带全分布高阶信息——这正是 align 空间 $n=B\ll d$ 做不到的事。


<a id="math-L1886"></a>
<a id="sec-2.2.13.8.3"></a>
###### 2.2.13.8.3 绕过路线：不经过 $\bar M$，直接对当前 batch token 算核 Gram

§2.2.13.5 的障碍是「**从矩恢复**核量」。token 空间根本**不需要恢复**——$n$ 个 token 向量就在当前 microbatch 里，直接构造：

$$K^k_{ij}=k(z_i,z_j),\qquad K_c^k=(I-J)K^k(I-J),\quad J=\tfrac1n\mathbf 1\mathbf 1^\top.$$

这条路径：
- 不需要联合矩张量 $[d^r]$（那是「从矩恢复」才需要的）；
- 不需要 RFF 新存储（RFF 是为了把核量压缩成可跨 step 累积的有限维均值；现在直接用原始样本算，无需压缩）；
- 与现有 `token_spectral` / `var` / `cov` 作用在**同一批摊平 token** 上（[losses.py](file:///home/simon-ma/JEPA/training/losses.py#L596-L608)），语义一致（都是 token 经验分布的度量，只是从二阶升到全分布），不引入新的"这是什么分布"问题。

> **§2.2.13.5 障碍的精确范围**：该障碍仅对「align 投影空间（$n\ll d$）+ 想从 $\bar M$ 矩恢复核量」成立。token 空间走「当前 batch 直接算核 Gram」的不同路线，障碍被**绕过**，非在 $\bar M$ 内解决。


<a id="math-L1899"></a>
<a id="sec-2.2.13.8.4"></a>
###### 2.2.13.8.4 两种损失形式（都直接复用现有 Lean 资产）

**形式 (a)：token 核谱势**（强零集契约，复用 `kernelSpectralPenalty`）

$$L_{\rho}^{k,\text{tok}}=\sum_{i=1}^{K}\rho\big(\lambda_i(\tfrac1K K_c^k)\big),$$

直接复用 [`KernelSpectralPotential.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/Kernel/KernelSpectralPotential.lean) 的 `kernelSpectralPenalty`（只是把作用对象从 $C$ 换成 $K_c^k$ 的谱）。因此非负 / 零集 = {谱全部健康} / 塌缩（$K_c^k=0$）⇒ 损失 $\ge K\rho(0)>0$ 全部继承 `gen_nonneg` / `gen_zero_iff_all_healthy` / `gen_collapse_lower_bound`（§2.2.11.3）。“严格强于二阶”目前**未由** `witness_kernel_spectral_strictly_stronger` 保证：该旧名只表示未归一化迹区分，具体 $K_c/K$ 上合法 $\rho$ 的严格强弱仍待证。代价：一次 `eigvalsh`（$O(K^3)$）。

**形式 (b)：token 核 MMD vs $\mathcal N(0,I)$**（GPU 更友善，$O(K^2)$ 无特征分解，推荐默认）

$$L_{\text{mmd}}^{\text{tok}}=\tfrac1{K^2}\!\!\sum_{i,j}k(z_i,z_j)+\mathbb E_{y,y'\sim\mathcal N(0,I)}k(y,y')-\tfrac2K\!\sum_i\mathbb E_{y\sim\mathcal N(0,I)}k(z_i,y).$$

RBF 核 $k(z,z')=\exp(-\|z-z'\|^2/2\sigma^2)$ 下，目标期望**解析闭式**（不依赖 $d$ 维积分）：

$$\mathbb E_{y\sim\mathcal N(0,I)}k(z,y)=\Big(\tfrac{\sigma^2}{\sigma^2+1}\Big)^{d/2}\exp\!\Big(-\tfrac{\|z\|^2}{2(\sigma^2+1)}\Big),\qquad \mathbb E_{y,y'}k(y,y')=\Big(\tfrac{\sigma^2}{2\sigma^2+1}\Big)^{d/2}.$$

纯张量运算、无 SVD，GPU 最友善；检测力继承 `equal_second_order_but_gaussian_mmd2_pos`；目标分布与 `score_anchor` 完全一致（$\mathcal N(0,I)$），可直接 A/B。

> $K$ 为 token 下采样数（见 §2.2.13.8.6 GPU 代价）。


<a id="math-L1919"></a>
<a id="sec-2.2.13.8.5"></a>
###### 2.2.13.8.5 小 batch / $B=1$ 行为（S1 可用性的核心）

- **$B=1$ 时** $n=N$，真实预设 $N>d$ → 核 Gram 秩可到 $d$ → 高阶信息存在 → **机制在 $B=1$ 有效**。这是 headline：align 空间核机制在 S1 不可用的根因（$n=B\ll d$ 秩亏）在 token 空间不存在。
- **三个 regime 诚实标注**：

| regime | 条件 | 行为 |
|---|---|---|
| 健康（图像，真实预设） | $n=B\times N\ge d$ | 核机制生效，当前 microbatch 直接算 |
| 短文本 / pad 重 | 有效 token $n_t<d$ | 秩亏 → 与 align 同病 → **守卫旁路返回 0**（同 `token_spectral` 的 $n<2$ 守卫口径，§2.2.10.6） |
| tiny / small / base | $N<d$ | 始终秩亏 → 默认关闭，不参与 CPU 冒烟（冒烟用线性核对恢复定理做正确性验证） |

- **单图内 token 的空间相关性**：同一图像的 $N$ 个 token 非 i.i.d.（空间相关），单图核 Gram 是 $p(z\mid\text{image})$ 的经验估计，非数据集边缘 $p(z)$。但这与现有 `token_spectral`/`var`/`cov` 语义**完全一致**（它们也对同一批摊平 token 算 $C$）；token 核只是把度量从二阶升到全分布，不引入新语义问题。若要更接近边缘 $p(z)$，可跨 microbatch 拼接 detached token（像 AC buffer）——方差优化，非机制成立前提。


<a id="math-L1932"></a>
<a id="sec-2.2.13.8.6"></a>
###### 2.2.13.8.6 契约核对（AGENTS.md 门禁逐项）

| 契约 | 结论 | 依据 |
|---|---|---|
| $Z$ 连续（§2.6，不引入量化瓶颈） | ✅ | $k$ 连续（RBF = exp 复合、多项式）⇒ $K^k,K_c^k$ 连续 ⇒ 谱 / MMD 连续，与 `spectral_from_moments` 同口径；`eigvalsh` 谱合并处 backward 给合法次梯度 |
| 反塌缩可证（塌缩→损失>0） | ✅（待 Lean 形式化，见 §2.2.13.8.7） | 常数 token batch ⇒ $K^k=\mathbf{1}\mathbf{1}^\top$ ⇒ $K_c^k=0$ ⇒ 核谱势 $=K\rho(0)>0$；MMD²(常数, $\mathcal N(0,I)$)$>0$ |
| 严格补盲区 2（二阶替代不了） | ⚠️ MMD 已证；核谱势未证 | `equal_second_order_but_gaussian_mmd2_pos` 证明 Gaussian MMD 可区分；核谱势只有迹 witness，尚无具体合法 ρ 的严格强弱证明 |
| 小 batch 友善（$B=1$） | ✅（真实预设） | $n=N>d$；秩亏 regime 守卫旁路 |
| 增量训练友好 | ⚠️ 部分 | 不依赖 $\bar M$ ⇒ 无「陈旧掩盖」风险（方向 E 死路，§2.2.14.8）；但也不跨 step 累积核统计 → 每步独立估计。真实预设 $n$ 大，方差可接受；进一步降方差需 RFF（新结构，另行门禁） |
| GPU 友善 / 三档同构 | ⚠️ 需 token 下采样 | $n=B\times N$ 可达 $24576$，$[n\times n]$ 核 Gram ~2.4GB 不可行 → 必须下采样 token 到 $K$（复用 `gram_anchor` 的 `gram_max_tokens` 机制，[config.py](file:///home/simon-ma/JEPA/model/config.py) L145）。核 MMD $O(K^2)$、核谱势 $O(K^3)$；取 $K=1024$（$>d$ 保满秩） |

> **下采样的统计影响**：从 $n$ 个 token 无放回抽 $K$ 个，估计量方差乘 $n/K$ 因子，但 $n$ 大时仍可控；不影响「塌缩→损失>0」检测契约（常数 batch 下采样后仍常数）。


<a id="math-L1945"></a>
<a id="sec-2.2.13.8.7"></a>
###### 2.2.13.8.7 Lean 门禁（待证，落地前必须全部通过，缺一不可）

**现有 Lean 资产直接可复用**：Gaussian MMD 严格强于二阶已有 `equal_second_order_but_gaussian_mmd2_pos`；`kernelSpectralPenalty` 可复用谱势族的一般零集 / 非负结论；线性核恢复 GSP 有 `linear_gram_covariance_charpoly_same_nonzero`。但 `witness_kernel_spectral_strictly_stronger` **不能**作为核谱势严格强弱的证据，该项仍需新证。

**需要新证**（纯 $\mathbb R$ 代数，本仓库 Lean 可做，无测度论）：

1. **`kernel_collapse_centered_zero`**：若 $\forall i,\ z_i=z_0$（常数塌缩），则 $K_c^k=0$ 矩阵（双重中心化消去常数核矩阵）→ 核谱势 $=K\rho(0)>0$。短代数证明，复用 `sum_double_centering`（`KernelSpectralPotential.lean` L64）。
2. **`mmd2_const_vs_gaussian_pos`**：常数样本的 MMD²(·, $\mathcal N(0,I)$) $>0$（实例化 `equal_second_order_but_gaussian_mmd2_pos` 或直接闭式比较）。
3. **核 MMD 闭式目标非负组合**：$\mathrm{MMD}^2\ge0$（若 lean 中已有 `mmd2_nonneg` 则复用，否则补证自项 − 2 交叉项 + 目标项的非负性）。

**保持 prose（与 §2.2.12.5 / §2.2.13.5 同口径，不在本仓库 Lean 证）**：
- Gaussian RBF 是特征核 ⇒ 均值嵌入单射 ⇒ 匹配核均值 = 匹配全分布（Bochner + Fourier 唯一性）。
- $n\ge d$ ⇒ 核 Gram 满秩 ⇒ 携带全分布信息（统计采样质量陈述，非纯代数；与「特征核单射」同类）。
- $Z$ 连续性（`eigvalsh` 次梯度）——`spectral_from_moments` 已在生产代码用同口径，未单独 Lean 证，保持一致。


<a id="math-L1960"></a>
<a id="sec-2.2.13.8.8"></a>
###### 2.2.13.8.8 诚实边界

- **不是全分布完备匹配**：即使核为特征核，$K_c^k$ 的谱 / 核均值只是分布的摘要（谱摘要 / 均值摘要），不等价于分布本身；witness 只证明「比二阶强」，不证明「完备区分所有不同分布」（与 §2.2.13.4 同口径）。
- **token 内空间相关**：单图 token 非 i.i.d.，核估计是条件分布 $p(z\mid\text{image})$ 的经验量，跨图像混合才逼近边缘；这限制了"匹配数据集边缘 $\mathcal N(0,I)$"的精度，但不破坏塌缩检测契约。
- **与 score_anchor 共享目标但不冗余**：见 §2.2.13.8.9。
- **tiny/small/base 不可用**：$N<d$ 恒秩亏，机制默认关闭；这些档只能用线性核对恢复定理做正确性验证，不能验证全分布区分力（需上 0.3b+ 真机）。


<a id="math-L1967"></a>
<a id="sec-2.2.13.8.9"></a>
###### 2.2.13.8.9 与现有机制的关系（避免重复计数）

- **vs `score_anchor`（已在 token 默认开）**：目标分布**相同**（$\mathcal N(0,I)$），路径正交——`score_anchor` 需已训好的 score 头 $s_\psi$，冷启动梯度 $O(0.02)$ 极弱（§2.2.8 caveat）；核 MMD **无需 score 头**，从 step 0 给直接分布距离梯度。故核 MMD 是 `score_anchor` 的**早期 / 直接兜底**，非冗余；收敛后 `score_anchor` 达 $\mathcal N(0,I)$ ⇒ 核 MMD → 0，二者自动解耦。
- **vs `token_spectral`（二阶）**：线性核时二者在非零谱意义上相关（恢复定理）；非线性核是否在检测力上严格更强，当前只有 MMD witness，**核谱势本身尚未证明**。二者零集 / 优化几何不同（核谱势零集是 $K_c^k$ 谱健康，不是 $C=I$），不能据现有迹 witness 删除 `token_spectral`；是否保留需独立证明与 A/B。
- **vs `align_higher`（边际 4 阶）**：正交。边际高阶只补每维形状；核补**跨维联合**（copula）。M6 witness 是边际退化，核 witness 是二阶相同但分布不同——两个不同盲区，缺一不可（§2.2.14.8 文档决策 2）。


<a id="math-L1973"></a>
<a id="sec-2.2.14"></a>
### 2.2.14 小 batch 与增量学习：累积记忆 $\bar M$ 架构审计与方向

> **【实现状态 · 未实现，方向文档】** 本节是审计 + 推导 + 设计门禁，**不含任何代码改动**。落地前每条命题必须先 Lean 形式化验证（见 §2.2.14.6 门禁清单），否定即按 AGENTS.md 规则 3 停止。§2.6.1 已把「学习路径的累积记忆 $\bar M$」标注为后续大改动；本节把那个 forward reference 落成具体方向。


<a id="math-L2128"></a>
<a id="sec-2.2.14.5"></a>
#### 2.2.14.5 模态自适应：per-modality $\bar M_m$ + 门控

历次训练已观察到 text 与 image 的收敛 / 反塌缩特性完全不同（§2.4 率失真地板不对称：文本 $D^\star>0$、图像可近无损；§2.11 前端信噪比差几个数量级；§2.2.8 项目 11 实测 image query 不动而 text 已转完）。因此 $\bar M$ 必须 **per-modality**：

$$\bar M_t=\{\bar M_t^{(I)},\ \bar M_t^{(T)}\},$$

各自独立维护 $\mu_m,C_m$，但**共享固定目标 $\tau=1$**（各向同性单位方差，构造上满秩）。允许 per-modality 反塌缩门控 $\lambda_m(t)$ 调整逃逸力度（image 是 PAC 锚模态时需更强逃逸，§2.2.8 项目 11/12 的实测），但正门控不破坏联合反塌缩（命题 M5 已证：`m5_family_zero_iff` / `m5_family_excludes_collapse` / `m5_gating_preserves_escape_direction`，把 `AsymmetricEscapeWeighting.joint_asymmetric_*` 从两模态推广到任意有限模态族，无 sorry / 无新增公理，lake build 通过）。

更彻底的模态自适应（共享低维统计摘要 $\hat W$，§2.11 方向 D）已归档且代码移除；$\bar M_m$ 是更保守的第一步——只把统计估计从「批级」搬到「跨 step 记忆」，不改动编码器主干结构，风险低于 $\hat W$。若 $\bar M_m$ 验证后模态 pace 仍不对齐，再评估是否复活 §2.11 的序列级摘要方案（其「序列级而非批级，$B=1$ 稳定」的洞察与 $\bar M$ 一致、可叠加）。


<a id="math-L2215"></a>
##### 方向 A+：全阶推广（任意阶 $k$）与 M2 高阶凭据

> **【实现状态 · 已验证，未落地】** A 只把在线递推证到三阶 / 四阶，且上一轮审计指出 **M2 的高阶推广（高阶损失梯度局部性）是唯一未形式化的缺口**（M1/M3/M4/M5/M6/DS 在高阶外推下自动成立）。A+ 用一条「任意阶」的统一证明把 A 的全部结论推广到 $k\in\mathbb N$，并用**聚合不变性**补上 M2 高阶缺口。Lean 见 [`AntiCollapse/SecondOrder/AllOrdersMoment.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/AllOrdersMoment.lean)（namespace 顶层，在 M1–M6 / A–D 之后）。✅ 已证（无 sorry / 无新增公理）。

**核心思想**：不再逐阶（$k=2,3,4$）重复二项式展开与归纳，而是对**任意** $k$ 一次性证明。这比「再加几阶」更干净——它说明 Pébay 在线矩的正确性是**阶无关**的，任意阶边际矩都能精确在线累积与精确批组合。

设标量核序列 $x:\mathbb N\to\mathbb R$，记直接（全量）$k$ 阶中心矩 $M_k^{\mathrm{dir}}(n)=\sum_{i<n}(x_i-\bar x_n)^k$，在线递推矩 $M_k^{\mathrm{w}}(n)$（Pébay 单样本公式，推广 (A-M3)/(A-M4) 到任意 $k$）。

**命题 A+1（全阶中心平移）**：对任意 $k$、任意旧中心 $m$ 与新中心 $m'$，
$$\sum_{i<n}(x_i-m')^k=\sum_{j=0}^{k}\binom{k}{j}(m-m')^{k-j}\sum_{i<n}(x_i-m)^j.$$
这是二项式定理对求和的分配，是 `sum_sq_shift_center` / `sum_cube_shift_center` / `sum_fourth_shift_center` 的统一推广。Lean：`sum_pow_shift_center`。**前提**：纯 $\mathbb R$ 代数，$k=0$ 时两端均为 $n$（零次幂），无除零；保 $Z$ 连续。

**命题 A+2（全阶在线等价，任意 $k,n$）**：Pébay 在线递推对任意阶都等于全量直接计算——$M_k^{\mathrm{w}}(n)=M_k^{\mathrm{dir}}(n)$，$\forall k,n\in\mathbb N$。归纳 $n$，每步把「新样本加入、均值移动」对所有低阶矩的影响用 A+1 的中心平移一次性吸收，是 `m1_m2_eq` / `a1_m3_eq` / `a1_m4_eq` 的统一推广。Lean：`mk_eq`（$k=2,3,4$ 实例 `mk_eq_inst2/3/4` 链接回已有定理）。**前提**：仅 $n\ge 0$，$n=0$ 时 $0/0=0$ 与初值一致（同 M1/A1）；不量化、保 $Z$ 连续；$B=1$ 每步 $O(k\cdot d)$，GPU 逐元素。

**命题 A+3（全阶批组合 / Chan 公式，任意 $k$）**：把全集分成旧块 $s_1$（运行记忆）与新块 $s_2$（当前 microbatch，$B=2$ 也精确），合并 $k$ 阶中心矩
$$M_k(s_1\cup s_2)=\sum_{j=0}^{k}\binom{k}{j}\!\left[\sum_{i\in s_1}(x_i-\mu)^{k-j}\!\!\sum_{i\in s_1}(x_i-\mu_1)^j+\sum_{i\in s_2}(x_i-\mu)^{k-j}\!\!\sum_{i\in s_2}(x_i-\mu_2)^j\right]$$
（$\mu$ 为合并均值，$\mu_{1,2}$ 为块均值），**右端只含块聚合量**（块基数、块均值、块各阶中心矩），不含原始样本——即增量训练时「用旧块聚合量 + 当前 microbatch 聚合量精确重建合并矩」对任意阶成立。这是 `a2_m3_batch_welford` / `a2_m4_batch_welford` 的统一推广，$k=3,4$ 展开即得 A2 的显式 Pébay 并行公式。Lean：`mk_batch_decompose`（定义在有限集上的 `mkOn`，$k=2,3,4$ 实例 `mkOn_eq_m2On/m3On/m4On`）。

**命题 A+4（M2 高阶推广：聚合不变性，任意阶）——补上 M2 缺口**：M2 在 $k=2$ 已证梯度局部性（`m2_grad_wrt_mB2`：新样本只经聚合量进入旧块二阶损失的梯度）。高阶推广此前未形式化。A+4 用更干净的**聚合不变性**刻画（避免逐阶重复冗长导数推导）：对任意阶 $k$，若扰动旧块 $s_1$ 内的样本但**保持旧块的所有阶聚合量不变**（均值 $\mu_1$ 与各阶中心矩 $M_j(s_1)$，$j\le k$ 均不变），则合并矩 $M_k(s_1\cup s_2)$ 不变——即旧样本对合并矩的影响**完全经由**旧块聚合量中介，新块样本无法通过旧样本的个体取值绕过聚合量。这正是「增量训练中旧样本不再逐样本回传、只通过累积聚合量影响损失梯度」的代数本质，对任意阶成立。Lean：`mk_aggregate_invariance`。

**前提（A+ 全部核对）**：$Z$ 连续（矩与损失关于 $z$ 连续，无量化）✅；小 batch（A+2/A+3 对 $B=1/2$ 精确成立，不依赖大 batch 统计量）✅；反塌缩可证（A+4 是 M2 的高阶推广，不改变 A3/A4 的零集与检出）✅；GPU 友善（逐元素 / 向量化，$k$ 固定时是有限维逐元素运算）✅；三档同构（同一套定义靠 config 伸缩，$k$ 是配置参数）✅。

**两处文档决策（锁定，不与代码脱节）**：

1. **偏度（三阶）只做递推备用、不进损失**：A 已证三阶在线递推（`a1_m3_eq`）与批组合（`a2_m3_batch_welford`），A+ 更把它推广到任意阶；但 `higherOrderLoss` $=\sum_j(m4_j-3)^2$（= `GeneralizedSpectralAntiCollapse.kurtosisResidual`）**只含四阶**，三阶不进入。原因与 M6 witness 的对称性直接绑定：M6 的 witness 为 $(\pm\sqrt2,0),(0,\pm\sqrt2)$，每维边际分布关于均值**对称** ⇒ 边际偏度（三阶中心矩 / 标准差³）恒为 $0$，对该退化**无检测力**；而四阶峰度残差 $>0$（A3，`witness_kurtosis_pos`）有检测力。故三阶递推仅作为数学与 Lean 中的备用 / 未来扩展保留，不进入当前损失。这不是遗漏，是与 M6 witness 对称性绑定的诚实决策。
2. **边际 vs 联合职责边界（A 上线后不能关闭 B）**：A / A+ 只检测**边际**退化（每维形状）。跨维度联合退化（copula 高阶结构）由**已实现的 `score_anchor` 与已形式化待落地的核谱势**（全分布匹配，方向 B）兜底。A+ 上线后**不得关闭方向 B**——两者职责正交：A 补边际高阶缺口（M6），B 保跨维联合；缺一不可。这与 M6 的职责分离一致，A+ 只是把 $\bar M$ 边际表达力提到任意阶，不宣称完备、不替代 B。

---


<a id="math-L2244"></a>
##### 方向 C：多尺度时间常数记忆（$\bar M$ 的自然增强）

$\bar M$ 已有 fast / slow 双 EMA（§2.2.14.3）。C 把它推广成**尺度空间**：一组 $\alpha_k\in[0,1]$（如 $\{0.5,0.1,0.01,0.001\}$），每尺度独立维护 $(\mu_k,C_k)$，跨尺度一致性作塌缩检测器。C **不替代** $\bar M$，是其增强；每尺度仍是二阶，故不解决 M6（A 才解决）。

**命题 C1（逐尺度标量包络保持）**：对任意尺度 $\alpha_k\in[0,1]$，若各尺度接收**同一个标量观测序列** $x_t\le c<\tau$ 且初值 $v_{0,k}\le c$，则普通 EMA 始终不超过 $c$，固定目标损失严格为正。直接实例化 `m3b_no_stale_masking`。Lean：`c1_multi_scale_no_stale_masking`。该定理不覆盖矩阵 Chan-EMA 的总协方差或平均标准差，因为后者不是同一标量序列的普通 EMA；多尺度总矩的无陈旧掩盖仍需另证。

**命题 C2（多尺度联合损失保契约）**：多尺度损失 $\sum_{k\in s}w_k\cdot\mathrm{varPenalty}(\sigma_k)$，$w_k>0$，其联合零集 $=\{\forall k,\sigma_k\ge 1\}$，任一尺度塌缩 $\sigma_{k_0}=0$ ⇒ 联合损失 $>0$。即 `m5_family_zero_iff` / `m5_family_excludes_collapse` 把索引类型从「模态」换成「尺度」——零新增代数。Lean：`c2_multiscale_loss_zero_iff` / `c2_multiscale_excludes_collapse`。

**命题 C3（跨尺度不互相掩盖）**：若 fast 尺度塌缩（$\sigma_f=0$）而 slow 尺度健康（$\sigma_s\ge 1$），则 fast 项 $w_f\cdot\mathrm{varPenalty}(0)>0$ ⇒ 联合损失 $>0$（`c2_multiscale_excludes_collapse` 实例化）。即 slow 尺度健康**不能**把 fast 尺度的塌缩掩盖为联合零损失——多尺度不会互相掩盖。Lean：`c3_cross_scale_no_masking`。

**前提**：全是 M3 / M5 的实例化，新代数极少；每尺度独立在线（$B=1$ 可跑），多份统计线性开销，GPU 向量化；无量化，保 $Z$ 连续。**新增参数 0**（只多存几份 $(\mu,C)$），是四个方向里置信度最高、代价最小的。

---


<a id="math-L2258"></a>
##### 方向 D：条件化 / 混合记忆（$K$ 模式，软路由）

单一全局 $\mu_m$ 对非平稳 / 多域数据会糊。D 维护 $K$ 个记忆「模式」$\{\mu_k,C_k\}_{k=1}^K$，每样本经**软路由**（注意力权重，保连续）分配到模式，记忆输出为模式统计的凸组合。

**关键约束**：必须**软**路由（权重 $\in[0,1]$、和为 1），保 $Z$ 连续；**硬**路由（argmax 离散选择）会破坏连续性 ⇒ 违反命题 1 / §2.6 ⇒ 禁止。

**命题 D1（软路由保 $Z$ 连续）**：路由权重由 softmax 给出（关于输入连续、取值在概率单纯形），记忆输出 $\mathrm{memOut}(z)=\sum_k w_k(z)\cdot\mu_k$ 是连续函数的有限凸组合 ⇒ 连续，不引入量化 / 离散瓶颈，保 §2.6 的 $Z$ 连续契约（推广 M4 的「旁路 = 恒等连续」到「凸组合连续」）。Lean：`d1_convex_combo_continuous`（有限凸组合保连续）、`d1_softmax_weights_continuous`（softmax 连续）、`d1_soft_routing_preserves_z_continuity`（复合）。

**命题 D2（混合损失检出塌缩，稀疏分配下不失效）**：混合损失 $\sum_{k\in s}w_k\cdot\ell_k$，$w_k\ge 0$（允许零权重，即某模式本步未被分配）。若塌缩模式 $k_0$ 获正权重 $w_{k_0}>0$ 且 $\ell_{k_0}>0$，则混合损失 $>0$；联合零集 $=\{\forall k\in s,\,w_k\ell_k=0\}$（零权重模式的塌缩不贡献，正确反映「未使用」）。这是 M5 的**温和推广**：M5 要求所有 $w_k>0$，D2 只要求非负（允许稀疏），检出条件是「被分配的塌缩模式」。Lean：`d2_mixture_zero_iff` / `d2_mixture_excludes_assigned_collapse`（实例化到 $\ell_k=\mathrm{varPenalty}(\sigma_k)$）。

**命题 D3（无全零退化分配）**：$\sum_k w_k=1$ ⇒ 至少一个模式获正权重（若全 $\le 0$ 则和 $\le 0\neq 1$，矛盾），混合物始终有有效记忆，不出现「所有模式权重为 0」的退化。Lean：`d3_no_all_zero_assignment`。

**前提**：$Z$ 连续（软路由）✅；小 batch（每模式可能稀疏，D2 处理零权重）✅；GPU（softmax + 凸组合，融合进 attention）✅。

**诚实边界（D）**：模式稀疏性 / 负迁移（某模式长期不被更新而陈旧）是经验问题；Lean 只覆盖代数契约（保连续、检出被分配的塌缩、无退化分配），与 §2.11 D 的诚实边界同构。模式数 $K$、路由温度为超参，靠 tiny 冒烟 + 真机 A/B 选定。

---


<a id="math-L2280"></a>
##### 门禁汇总（落地前必须全绿）

| 方向 | 命题 | Lean 定理 | 状态 |
|---|---|---|---|
| A | A1 在线高阶矩等价 | `a1_m3_eq` / `a1_m4_eq` | ✅ 已证 |
| A | A2 批组合（Chan→高阶） | `a2_m3_batch_welford` / `a2_m4_batch_welford` | ✅ 已证 |
| A | A3 闭合 M6 缺口 | `a3_higher_loss_closes_m6_gap` / `a3_joint_loss_pos_on_witness` | ✅ 已证 |
| A | A4 保 M3/M5 契约 | `a4_family_zero_iff` / `a4_family_pos_if_one_pos` | ✅ 已证 |
| A+ | A+1 全阶中心平移（任意 $k$） | `sum_pow_shift_center` | ✅ 已证 |
| A+ | A+2 全阶在线等价（任意 $k,n$） | `mk_eq`（+ `mk_eq_inst2/3/4`） | ✅ 已证 |
| A+ | A+3 全阶批组合 / Chan（任意 $k$） | `mk_batch_decompose`（+ `mkOn`） | ✅ 已证 |
| A+ | A+4 M2 高阶推广：聚合不变性（任意 $k$） | `mk_aggregate_invariance` | ✅ 已证（补上 M2 高阶缺口） |
| C | C1 同一标量序列、各尺度初值受包络约束时的逐尺度包络保持；不覆盖矩阵总矩 EMA | `c1_multi_scale_no_stale_masking` | ✅ 标量实例已证；矩阵推广未证 |
| C | C2 多尺度联合损失保契约 | `c2_multiscale_loss_zero_iff` / `c2_multiscale_excludes_collapse` | ✅ 已证 |
| C | C3 跨尺度不掩盖 | `c3_cross_scale_no_masking` | ✅ 已证 |
| D | D1 软路由保 Z 连续 | `d1_convex_combo_continuous` / `d1_softmax_weights_continuous` / `d1_soft_routing_preserves_z_continuity` | ✅ 已证 |
| D | D2 稀疏权重检出塌缩 | `d2_mixture_zero_iff` / `d2_mixture_excludes_assigned_collapse` | ✅ 已证 |
| D | D3 无退化分配 | `d3_no_all_zero_assignment` | ✅ 已证 |

任一行 Lean 否定 ⇒ 该方向按规则 3 停止，不进入实现。


<a id="math-L2301"></a>
<a id="sec-2.2.14.9"></a>
#### 2.2.14.9 方向引导：$\bar M$ 统计失配与当前梯度可达性边界

> 用户指出：小 batch 无法独立评估梯度方向与反塌缩方向，这些「学习向量方向」需由历史数据的累积记忆指引，且各方向可能是同一累积向量的分量。§2.2.14.2 已补全「无法从单 batch 估计的量」清单（标量统计）；本节把它推进到**方向层**：$\bar M$ 不仅提供损失的标量目标，还提供更新向量的**参考方向与分量分解**。这是 §2.2.14 现有内容未覆盖的一层。

**问题：$B=2$ 时反塌缩损失不仅标量失真，方向也秩亏。** `token_rank_loss` 的注释（[losses.py](file:///home/simon-ma/JEPA/training/losses.py) L85–99）已记录：$B=2$ 居中 Gram 恒秩 1 ⇒ IPR≡1、零梯度。但这只是标量层面的失效；更深一层是**方向层面**：对某些只依赖当前 microbatch 中心化 Gram 的候选统计梯度，其作用向量被当前 batch 样本张成的子空间限制——$B=2$ 时至多有 2 个样本方向，正交补中的矩阵方向不会被这条候选梯度直接推动。但这**不是对任意批统计损失、任意编码器参数的普遍零梯度证明**：均值差、非中心矩、逐维统计、编码器 Jacobian 和参数共享都可能改变可达方向。它也不能单独解释真实训练中的全部塌缩。

**$\bar M$ 改变损失矩阵 $A$，但不自动恢复当前样本或参数梯度。** 以当前实现的均值版 gauss 谱损失为例：

$$\mathcal L_{\bar M}=\frac1d\|\Sigma-I\|_F^2,\qquad \Sigma=\frac{C}{N},\qquad A=\Sigma-I,$$

其中 $C$ 是历史 detach 矩与当前块的 Chan 合并，$\mu$ 是合并均值。历史部分视为常数时，当前块第 $i$ 行 $x_i$ 的直接梯度为

$$\frac{\partial\mathcal L_{\bar M}}{\partial x_i}
=\frac{4}{dN}(x_i-\mu)^\top A
\tag{D-grad-current}$$

（行向量写法；等价地，列向量为 $\frac{4}{dN}A(x_i-\mu)$）。对一般可微谱/矩阵损失，只需把 $A$ 换成相应的 $\partial\ell/\partial\Sigma$。对比最初稿的 (D-grad)：正确中心是**合并均值 $\mu$**，不是当前块均值 $\mu_B$；二者只差一个常数向量，但该均值差通道可能显著改变梯度。

令 $R$ 为以 $x_i-\mu$ 为行的矩阵、$X_c$ 为相对当前块均值 $\mu_B$ 中心化的矩阵，则 $R=X_c+\mathbf1(\mu_B-\mu)^\top$，故

$$\operatorname{rank}G\le\operatorname{rank}R
\le\operatorname{rank}X_c+1\le\min(n_B,d).
\tag{D-rank-bound}$$

历史 $C$ 可以改变 $A$ 的秩、方向和强度，但不能使 $G$ 的秩超过当前块残差所允许的上界；经过逐样本编码器 Jacobian 与共享参数链路后，参数梯度还可能进一步降秩。因此，“$n\gg d$ 使历史 $C$ 满秩”不等于“当前 microbatch 在所有方向上都有梯度”，更不等于“$\bar M$ 已恢复参数更新方向的满秩”。**(D-grad-current) 与 (D-rank-bound) 是 2026-12-04 的解析推导，尚未新增对应的 Lean 定理；已有 Lean D6/D7 不自动覆盖这两个新结论。**

**命题 Direction-D 的正确分层。** (D6) 对**仅由当前块中心化 Gram 驱动的候选梯度**，其作用向量落在当前中心化样本张成的子空间 $S$ 内；当 $n_B<d$ 时，$S$ 的正交补非零，存在与所有 $x_i-\mu_B$ 正交的方向（`directionD_centered_in_span` / `directionD_gram_col_in_span` / `directionD_mulVec_gram_in_span` / `directionD_small_batch_has_blind_directions`）。这证明的是特定矩阵/样本空间的秩限制，不是“任何只依赖批统计的损失对任意编码器参数都必然在这些方向恒零”的普遍定理。

(D7) `directionD_offtarget_direction_has_gradient` 的准确内容是：对任意矩阵 $C$ 与单位向量 $u$，若 $u^\top Cu\neq1$，则 $(C-I)u\neq0$。它只是**矩阵映射 $C-I$ 的代数非零性**，不是 $\partial\mathcal L/\partial X$ 或 $\partial\mathcal L/\partial\theta$ 非零的定理；其 Lean 名称中的 `has_gradient` 应按这一狭义理解，不能外推。

> **【2026-12-04 新增反例：D7 不能推出当前样本梯度非零】** 取 $d=2$、历史 $n_A=2,\mu_A=(1,0),C_A=\operatorname{diag}(0,12)$，当前单样本 $x=(1,0)$。合并后 $N=3,\mu=(1,0),C=C_A$，故 $\Sigma=\operatorname{diag}(0,4)$、$A=\operatorname{diag}(-1,3)$，损失值为 $5>0$，且 $e_2^\top\Sigma e_2=4\neq1$。但当前 $x=\mu$，由 (D-grad-current) 得 $\partial\mathcal L/\partial x=(0,0)$。因此“每个未达标方向都获得当前样本恢复力”是假命题。
>
> **此前的满秩猜想也早已被否决**：$C$ 满秩且 $C\neq I$ 不蕴含 $C-I$ 满秩；反例 $C=\operatorname{diag}(2,1,\dots,1)$ 的 $C-I$ 秩为 1。两次纠正后的结论是：$\bar M$ 能提供历史失配信息并重塑当前梯度，但**不能保证梯度存在、满秩、有正确符号或足够大**。

**更新向量的分量分解（用户的「累积向量的分量」）。** 把每步总梯度按任务语义分解为方向分量之和：

$$\nabla_\theta\mathcal L_{\text{total}}=\underbrace{w_p\,\hat d_{\text{pred}}}_{\text{预测/重建}}+\underbrace{w_a\,\hat d_{\text{ac}}(\bar M)}_{\text{反塌缩（方向由 }\bar M\text{ 给定）}}+\underbrace{w_l\,\hat d_{\text{align}}}_{\text{跨模态对齐}}+\underbrace{w_s\,\hat d_{\text{spec}}}_{\text{谱夹层}}. \tag{D-decomp}$$

其中 $\hat d_{\text{ac}}(\bar M)$ 的统计权重可由 $\bar M$ 的累积协方差谱塑造：低方差方向（$\lambda_j<1$）与高方差方向（$\lambda_j>1$）在 $A$ 中获得相反符号的权重，再经当前残差与编码器 Jacobian 形成实际梯度。于是可以把反塌缩项理解为沿历史主成分加权的一组候选分量，而不是单一标量。但 $\bar M$ **不保证**这些分量全部进入当前样本或参数更新：(D-grad-current) 的残差因子、秩上界和 Jacobian 都可能使某些分量为零。$\hat d_{\text{pred}}$ 等其他分量不依赖 $\bar M$，并与 $\hat d_{\text{ac}}$ 在参数空间叠加。

**前提核对**：$\|\Sigma-I\|_F^2$ 是 $C$ 各元的连续函数，$C$ 由 (M1d) Chan 公式从 $\bar M$ 与当前 microbatch 聚合而来（连续），故 $\mathcal L_{\bar M}$ 关于 $z$ 连续 ⇒ 保 §2.6 的 $Z$ 连续契约（无 eigendecomposition，避开谱在重根处的不连续）；$B=1$ 时公式仍良定义，但“良定义”不等于“梯度非零”；GPU 路径为一次 $X_c^\top X_c$ matmul + elementwise，三档同构。

**诚实边界**：Direction-D 的已证部分是样本张成子空间、Gram 像空间和 $C-I$ 的代数性质，**不保证当前 $X$ 或 $\theta$ 的梯度存在、非零、满秩或有足够逃逸强度**。深度塌缩处当前残差可能为零，单样本 $\partial\mathrm{var}/\partial x\to0$ 也仍会压低某些分量。非消失逃逸仍须由 `readout_unif` / `score_anchor` / 冻结锚提供（§2.2.14.3 规避清单）。$\bar M$ 可改善历史统计信息与候选梯度的权重，不替代这些独立通道，也不解决完整训练动力学。


<a id="math-L2331"></a>
<a id="sec-2.2.14.10"></a>
#### 2.2.14.10 记忆容量、遗忘与洪水界（不被海量数据淹没）

> 用户指出增量更新的记忆很可能需要有损压缩，否则被海量数据淹没。§2.2.14.3 已说明存充分统计量而非原始张量是有损压缩；本节给出**显式容量界**与**遗忘 / 可塑性权衡**，回答「会不会被淹没」与「会不会遗忘」。

**容量界（不被淹没）。** $\bar M$ 单份存 $(n,\mu\in\mathbb R^d,C\in\mathbb R^{d\times d})$，footprint

$$\operatorname{mem}(\bar M)=1+d+d^2\quad\text{(标量计数)},$$

与数据量 $t$、累积样本数 $n$ **无关**——数据再大，记忆也不增长。这是「不被海量数据淹没」的根本：原始表征 $O(n\!\cdot\!d)$ 被压缩到 $O(d^2)$ 的二阶摘要。多模态 $M$、多尺度 $S$、多模式 $K$（方向 C / D）后，

$$\operatorname{mem}_{\text{total}}=M\!\cdot\!S\!\cdot\!K\!\cdot\!(1+d+d^2), \tag{cap}$$

仍与 $t,n$ 无关。3B 档 $d=768$，单模态单尺度单模式的 $C$ ≈ 2.4MB；$M=2,S=4,K=4$ ⇒ ≈ 77MB，可忽略。这是有限计数，无需 Lean 形式化，但实现中必须把 $M,S,K$ 用 config 硬编码上界（三档同构），不得让 $K$ 随数据增长。

**遗忘 / 可塑性权衡（增量学习的核心张力）。** Welford 精确累积的问题：$n\to\infty$ 时新样本权重 $1/n\to0$ ⇒ 记忆对新分布**完全不响应**（塑性丧失），老数据永久主导。对平稳预训练这是优点（无偏），但对**增量 / 非平稳**数据是灾难：新域到来时 $\bar M$ 不更新，反塌缩目标锚在旧分布，新域的塌缩检测失效。

解决：把精确累积换成**指数遗忘 EMA**（§2.2.14.3 已采用 $\alpha_{\text{fast}}>\alpha_{\text{slow}}$）。矩阵 EMA 须保留 Chan 的组间项 $\delta\delta^\top$ 以保精确性（M1d 的 EMA 推广；标量核已由 `EmaVarianceEstimator.closed_form` 覆盖）。EMA 的有效样本窗 $\sim 1/\alpha$ 步——记忆是**有界容量 + 有界时效**，既不被淹没也不死板。多尺度（方向 C）同时保留多个时效：fast 跟当前、slow 锚长期。

**命题 Forget-F（已 Lean 验证，标量核，见 §2.2.14.13）：EMA 有效窗有界。** $\alpha>0$ 时 EMA 权重 $(1-\alpha)^k$ 可和，有效样本数 $\sum_{k\ge0}(1-\alpha)^k=1/\alpha<\infty$；精确 Welford 的有效样本数 $=n\to\infty$。即 EMA 把无限记忆压缩到有限窗，是增量塑性的必要条件。纯级数求和，无测度论。

**遗忘的代价与缓释（灾难性遗忘）。** EMA 遗忘旧分布 = 增量学习的标准灾难性遗忘风险：旧域统计从 $\bar M$ 淡出后，若模型在旧域上塌缩，不再被检出。缓释路径（不破坏契约）：

1. **回放（replay）**：保留旧域少量样本的**固定锚表征**（取自冻结锚 $f_0$ 或健康快照），定期喂给 $\bar M$ 刷新——等价于把旧域统计以低频率重新注入；因目标 $\tau$ 固定（M3），回放不会把塌缩伪装为健康（规避项目 9 陈旧掩盖）。
2. **多模态独立**：$\bar M_m$ 各模态独立遗忘，一域漂移不污染他域（§2.2.14.5）。
3. 不试图让 $\bar M$ 成为永久档案——那会回到 $O(n)$ 原始存储并重新引入淹没；$\bar M$ 的定位是「近期分布的低噪声估计」，长期记忆靠 checkpoint + 回放。

**诚实边界**：EMA 引入偏差（跟踪近期而非真实边缘），在分布切换瞬态 $\bar M$ 是旧分布与新分布的混合，反塌缩损失的解释需结合 DS 漂移信号（$\Delta=v_f-v_s$，§2.2.14.3）判读，不可把瞬态误读为真实塌缩或真实健康。


<a id="math-L2359"></a>
<a id="sec-2.2.14.11"></a>
#### 2.2.14.11 模态自适应门控的记忆反馈闭环（$\bar M\to$ 健康诊断 $\to\lambda_m$）

> 用户指出 text 与 image 的收敛 / 反塌缩特性完全不同，架构需自适应。§2.2.14.5（M5）已给 per-modality $\bar M_m$ + **静态**正门控 $\lambda_m$。本节把它推进为**自适应**：$\lambda_m(t)$ 由 $\bar M_m$ 诊断的健康度闭环调制。这是 M5 的连续保序推广，代数代价极低。

**健康诊断信号（从 $\bar M_m$ 读出，不新增统计）。** 对每个模态 $m$、每个主方向 $j$，定义方差赤字

$$\text{def}_m(t)=\frac1d\sum_j\operatorname{relu}\!\bigl(1-\sigma_{m,j}^{\text{slow}}(t)\bigr),$$

取 slow 尺度（抗噪声）；另定义 $\Delta_m(t)=\sigma_m^{\text{fast}}-\sigma_m^{\text{slow}}$ 作为启发式漂移输入。**不能把“塌缩时 $\Delta_m<0$”当作一般定理**：DS-1 只适用于同一标量观测的普通 EMA，矩阵 Chan 合并的均值差交叉项和标准差非线性均不在其前提内；均值迁移可能使符号反转。

**自适应门控（连续反馈，保 $Z$ 连续）。**

$$\lambda_m(t)=\lambda_m^{\min}+(\lambda_m^{\max}-\lambda_m^{\min})\cdot\sigma_{\mathrm{gate}}\!\bigl(\beta_m\,\text{def}_m(t)-\gamma_m\,\Delta_m(t)\bigr),\qquad \lambda_m^{\min}>0. \tag{adapt}$$

- 若 text 的 slow 方差赤字升高，$\text{def}_T$ 会增大；在 $-\gamma\Delta_T$ 项为负或足够小时，$\lambda_T$ 倾向升高。但 $\Delta_T$ 的符号没有一般保证，因此“text 塌缩必然导致 $\Delta_T<0$ 并进一步升高 $\lambda_T$”只能作为特定均值平稳场景下的预期，不是定理。
- image 健康且两个尺度接近时，$\text{def}_I\approx0$、$\Delta_I\approx0$，门控可接近 $\lambda_I^{\min}$；但“接近 0”本身也需要矩阵估计误差和有限样本噪声的前提。

**契约保持（M5 的逐点推论，核心命题 Adapt-M5，已 Lean 验证，见 §2.2.14.13）。** (adapt) 中 $\lambda_m(t)\ge\lambda_m^{\min}>0$ 对所有 $t$ 成立（sigmoid 值域 $[0,1]$、下界正）。M5（`m5_family_zero_iff` / `m5_family_excludes_collapse` / `m5_family_gating_preserves_escape_direction`）的前提只要求**每个** $\lambda_m>0$，与 $t$ 无关 ⇒ **M5 对每个 $t$ 逐点成立**：

- 联合零损失集不变（$\sum\lambda_m\ell_m=0\iff\forall m,\ell_m=0$）；
- 任一模态塌缩（$\ell_{m_0}>0$）⇒ 联合损失 $>0$（检出不失效）；
- 对已经存在的非零梯度，正标量 $\lambda_m$ 只作正缩放、不反转方向；若原梯度为零，门控不会把它变成非零。

故自适应**只增加逃逸力的模态间选择性**，不改变反塌缩的代数契约。sigmoid 连续 ⇒ $\lambda_m(t)$ 关于 $\bar M_m$ 连续 ⇒ 损失关于 $z$ 连续 ⇒ 保 §2.6 的 $Z$ 连续契约（同 D1 `d1_softmax_weights_continuous` 的连续性论证，不引入量化 / 硬路由）。

**与方向 D（混合记忆软路由）的取舍。** 方向 D（§2.2.14.8）维护 $K$ 个记忆模式 + 软路由，表达力更强但参数与路由设计成本高、有负迁移风险（D 诚实边界）。本节的自适应门控是**更轻的第一步**：不增加记忆模式，只把已有的 per-modality $\bar M_m$ 健康信号反馈到 $\lambda_m$。若自适应门控上线后模态 pace 仍不对齐，再升级到方向 D 的条件化记忆。二者兼容（D 的每个模式内仍可用自适应门控），可叠加。

**诚实边界**：反馈环可能振荡（塌缩模态逃逸力升高 → 过膨胀 → def 变负 → 门控回落），需 $\beta_m$ 小、$\lambda^{\max}$ 有界；固定目标 $\tau$ 防止逃逸力把表征推向无穷（损失在 $\sigma>1$ 侧仍有 $\|C-I\|_F^2$ 惩罚）。tiny 冒烟 + 3B 真机 A/B 必做，同 M3 诚实边界。


<a id="math-L2388"></a>
<a id="sec-2.2.14.12"></a>
#### 2.2.14.12 落地接入清单（按重构优先级，回答「哪些结构需要重构」）

> §2.2.14.1 的审计表列出了批级敏感结构；本表给**精确到代码行**的接入清单与当前 buffer 覆盖状态，标注重构优先级。**P0** = 纯 per-microbatch、无任何缓冲，小 batch 下完全裸奔；**P1** = 已有窗口内拼接但每 step 重置（非持久），需升级为跨 step $\bar M$；**P2** = 已有跨 step 雏形但需纳入统一 $\bar M$。

| 优先级 | 结构 | 代码位置 | 当前状态 | $\bar M$ 接入 |
|---|---|---|---|---|
| **P0** | token Z 方差 $\mathcal L_{\mathrm{var}}$ | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) L458–459 `var_i/var_t`（`var_weight`） | 纯 per-microbatch，`img_tokens/txt_tokens` 直接进 `variance_loss`，**无 buffer** | 接 $\bar M^{\text{token}}_{I/T}$（Welford 跨 step），$B_{\text{eff}}=n$ |
| **P0** | token Z 协方差 $\mathcal L_{\mathrm{cov}}$ | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) L463–464 `cov_i/cov_t`（`cov_weight`） | 纯 per-microbatch，$B=2$ 居中协方差秩 $\le2$，余 $d-2$ 维无约束 | 同上，$C$ 累积满秩 |
| **P0** | pooled 读出 var / cov | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) L613–619 `pooled_var/cov`（`psi_pooled_*`） | 纯 per-microbatch，**无 buffer** | 接 $\bar M^{\text{pool}}_{I/T}$ |
| **P1** | 对齐投影 var / cov / gauss | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) L488–490（`align_var/cov/gauss`） | 已有 `_ac_buf_{i,t}` 窗口拼接，但 train.py 每 optimizer step `_reset_ac_buffer` 清空 ⇒ 跨 step 信息丢弃 | 把 `_ac_buf` 升级为 $\bar M$ Welford（跨 step 持久），保留历史部分 `detach`（M2 梯度局部性） |
| **P1** | 算子层 $h$ 的 var / cov | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) L353–356（`h_var/h_cov`） | 已有 `_ac_buf_h_{i,t}`（命题 B），每 step 重置 | 升级为 $\bar M^{(h)}_{I/T}$ |
| **P1** | token 有效秩 IPR | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) L637–638（`token_rank`） | 已有 `_ac_buf_tok_*` 拼接靠 grad_accum 凑 $B_{\text{eff}}\ge3$；grad_accum=1 时 $B=2$ 恒失效（命题 D 修正） | 升级为 $\bar M$ 累积 Gram，$n\ge3$ 恒成立，不依赖 grad_accum |
| **P2** | 均匀性 $\mathcal L_{\mathrm{unif}}$ | [losses.py](file:///home/simon-ma/JEPA/training/losses.py) L507（`align_unif`）/ L521（`readout_unif`） | `align_unif` 拼窗口；`readout_unif` 故意不拼（B=2 两点非退化，命题 A） | 不改：$O(B^2)$ 批内两两是其本质；靠 `score_anchor`（全分布匹配，batch-invariant）兜底样本级铺开（M6 职责分离） |
| **P2** | DINO centering | [alignment.py](file:///home/simon-ma/JEPA/model/alignment.py) L94 `center` 动量均值 | 跨 step 动量一阶矩（半记忆），但只存一阶、与 $\bar M$ 的 $\mu$ 重复 | 纳入统一 $\bar M$ 的 $\mu$（一阶矩），去重复；centering 改用 $\bar M.\mu$ |
| **P2** | EMA 方差估计量 | [jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) L173–174 `_ema_var_buf_*`；[losses.py](file:///home/simon-ma/JEPA/training/losses.py) L491–505（`align_ema_var`，`align_ema_weight` 默认 0） | 跨 step 持久但仅逐维方差（$[d]$），3B 真机失败（项目 9：深度塌缩零梯度） | 并入 $\bar M$ 的 $C$ 对角（$\sigma_j^2=C_{jj}$），不单独保留；项目 9 死路不复活，靠非消失逃逸项兜底 |
| **不动** | DSM score 匹配 / score_anchor | [flow.py](file:///home/simon-ma/JEPA/model/flow.py) `denoising_score_loss` / `score_anchor_loss` | 已 batch-invariant（解析固定目标 $\mathcal N(0,I)$） | 保持，作为非消失逃逸主通道（M3 / Direction-D 诚实边界要求与 $\bar M$ 捆绑） |
| **不动** | 谱夹层 / 冻结锚 $f_0$ | [psco.py](file:///home/simon-ma/JEPA/model/psco.py) / [jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) `anchor_*` | 逐样本 / 固定外部参考，已 batch-invariant | 保持 |

**接入所需的工程改动（不写代码，仅列契约）**：

1. 新增 `model/cumulative_memory.py`：`CumulativeMemoryBank` 按 `(modality, space{token,align,h,pool}, scale)` 索引，存 $(n,\mu,C)$，提供 Welford update（M1d）与 EMA 衰减；CPU / GPU 同构、bf16 友善。
2. `train.py`：$\bar M$ **不在** `_reset_ac_buffer` 清空（跨 step 持久），但必须随 checkpoint 保存 / 加载（训练状态，与优化器动量同级）；`model.eval()` 时旁路（M4）。
3. 每个 P0 / P1 损失项把「当前 microbatch 统计」替换为「$\bar M$ 聚合统计（历史 detach + 当前带梯度）」，梯度语义同 M2。
4. DDP：$\bar M$ 是训练状态，需跨 rank 归并——Welford/Pébay 可精确合并（M1d 的 Chan 公式天然支持并行归并：各 rank 算本组聚合量，all-gather 后用 `chan_merge_higher` 合并，必须保留均值差产生的组间项，不能直接相加 $C/M3/M4$）。当前实现对启用历史的空间在每次 observe 时合并当前 microbatch；本 rank 保留梯度、其他 rank detach。EMA 每个 optimizer step 提交一次相同的全局合并矩，不能跨 rank 再直接相加，以免 $n$ 随 world size 膨胀。uniformity/readout 向量池也跨 rank 收集；使用全局统计的损失项乘 world size，补偿 DDP 对梯度的平均。显式 `use_history=False` 的单因子对照仍保持 rank-local。


<a id="math-L2413"></a>
<a id="sec-2.2.14.13"></a>
#### 2.2.14.13 新增命题的 Lean 门禁（方向引导 / 容量遗忘 / 自适应门控）

> 按 AGENTS.md「先数学推导 + Lean 验证，否定即停止」。§2.2.14.9–11 在既有 M1–M6 / DS / D1 之上引入 3 条新命题 + 校准集刷新（Calib-R，§2.2.14.14），**全部为纯线性代数 / 级数 / 连续性论证，无测度论**。✅ 已全绿（见下表），落地代码门禁通过。

| 命题 | 内容 | 依赖 | Lean 定理 | 状态 |
|---|---|---|---|---|
| **Direction-D**（§2.2.14.9） | 已证：当前中心化 Gram 的作用向量落在样本张成子空间，$n_B<d$ 时存在非零正交补；若 $u^\top Cu\neq1$，则矩阵 $(C-I)u\neq0$。**未证且一般为假**：上述矩阵非零推出当前 $X$/参数梯度非零或满秩。2026-12-04 已加入“历史失配但当前 $x=\mu$ ⇒ 直接梯度为 0”的反例与当前梯度公式、秩上界 | 线性代数 / 链式法则 | `directionD_centered_in_span` / `directionD_gram_col_in_span` / `directionD_mulVec_gram_in_span` / `directionD_gradient_direction_in_span` / `directionD_small_batch_has_blind_directions` / `directionD_offtarget_direction_has_gradient` | ✅ 代数命题已证；“恢复当前梯度”解释已撤回 |
| **Forget-F**（§2.2.14.10） | EMA（$\alpha>0$）有效样本窗 $=1/\alpha<\infty$；精确 Welford 新样本权重 $1/(n+1)\to0$（塑性丧失）⇒ EMA 遗忘是增量塑性的必要条件 | `EmaVarianceEstimator.weight_sum_one` | `forgetF_ema_window_has_sum` / `forgetF_welford_new_sample_weight_tendsto_zero` | ✅ 已证 |
| **Adapt-M5**（§2.2.14.11） | $\lambda_m(t)\ge\lambda^{\min}>0$（sigmoid 下界）⇒ M5 的正权重零集与严格正损失逐点成立；对已有非零梯度只作正缩放，不保证零梯度变非零。sigmoid 连续 ⇒ 无量化瓶颈；反馈环稳定性与 $\Delta$ 的诊断有效性未证 | M5 / D1 | `adaptM5_family_zero_iff` / `adaptM5_family_excludes_collapse` / `adaptM5_gating_preserves_escape_direction`（+ 门控 `adaptGate_bounds` / `adaptGate_pos` / `adaptGate_continuous` / `continuous_sigmoid`） | ✅ 代数与连续性已证；动力学/诊断有效性未证 |
| **Calib-R**（§2.2.14.14） | CR1 只证同一表示映射 $x$ 下两块 Chan 合并等于该映射的全量直接 Gram；CR1' 只证旧样本经聚合量中介。CR2 是固定标量矩的缓存/重编码对比 witness，不是任意当前编码器的检出保证。**跨编码器时“当前全集精确重算/永不陈旧”不成立**；只有新校准块确定来自当前映射 | M1d / M2 / `loss_var` | `calibR_refresh_exactness` / `calibR_old_samples_only_through_aggregates` / `calibR_stale_masks_collapse` / `calibR_fresh_detects_collapse` / `calibR_refresh_strictly_better_than_cache` | ✅ 限定条件下已证；过强解释已撤回 |

任一行 Lean 否定 ⇒ 该方向按规则 3 停止，不进入实现（同 §2.2.14.6 / §2.2.14.8 门禁纪律）。上述 Lean 定理本身均已通过 ✅，但“定理通过”只表示其陈述的前提与结论成立，不表示标题中的工程解释自动成立。Direction-D 在 $C=I$ 处 $(C-I)u=0$ 是期望的代数零点；在 $C\neq I$ 时当前样本梯度也可能因残差为零而为零，这一情形不否定 D7，却否定“当前梯度必然非零”的外推。实现见 [`model/cumulative_memory.py`](file:///home/simon-ma/JEPA/model/cumulative_memory.py)。


<a id="math-L2426"></a>
<a id="sec-2.2.14.14"></a>
#### 2.2.14.14 校准集刷新（Calib-R）：当前块重编码与有限 witness

> 用户在评审 §2.2.14 时提出「校准集用当前编码器重编码、减少陈旧投影」的想法。本节给出数学命题并 Lean 验证其有限代数核心。**明确排除方向 E（MoCo 式缓存 target 表征队列）**：CR2 的限定 witness 表明，在旧聚合健康、新块塌缩且均值对齐时，继续使用健康的缓存块会把总矩拉回目标，而使用当前塌缩块会降低合并方差。该对比不是任意编码器、任意均值漂移下的普遍检出定理。

**设定**：$\bar M_A=(n_A,\mu_A,C_A)$ 为已存聚合，当前校准块 $B$ 有 $n_B$ 个样本，并用当前编码器 $f_\theta^{\text{cur}}$ 重编码，得 $(\mu_B^{\text{cur}},C_B^{\text{cur}})$；随后用 Chan 公式（M1d）合并 $\bar M_A\oplus\bar M_B^{\text{cur}}$。若 $A$ 与 $B$ 来自不同编码器，则二者是不同映射下的投影摘要。

**命题 CR1（同一表示映射下的合并精确性）**：`calibR_refresh_exactness` 的输入是同一个函数 $x$ 在全集及两块上的取值，因此它证明：**在 $A,B$ 都由同一表示映射 $x$ 产生时**，Chan 合并等于该映射下 $A\cup B$ 的直接 Gram 计算，无额外近似。若 $A$ 是旧编码器 $f_{\theta_{\mathrm{old}}}$ 的摘要、$B$ 来自 $f_\theta^{\mathrm{cur}}$，则不存在这个共同的 $x$，不能把结论写成“等于用当前编码器重算 $A\cup B$”。此时合并只是旧摘要与当前块的加权混合，旧投影仍会保留；要得到当前编码器下的全集精确矩，必须重编码全部校准输入，或逐块替换旧摘要直至全部更新。

**命题 CR1'（旧样本只经聚合量传递）**：在同一有限标量数据集与给定阶数下，保持旧块均值及 $j\le k$ 的各阶矩不变时，合并矩不随旧块内部重排而改变；新块也须保持相同。这是聚合不变性，不是跨编码器一致性，也不表示历史摘要仍代表当前编码器。Lean：`calibR_old_samples_only_through_aggregates`。

**命题 CR2（限定标量 witness：重编码块降低合并方差 vs 健康缓存块掩盖）**：以下结论要求 $n_A,n_B>0,\tau>0$、$M_{2,A}=n_A\tau$，且新旧块均值相同。CR2b 还要求当前块确实为常数、$M_{2,B}^{\mathrm{cur}}=0$ 且 $\mu_B^{\mathrm{cur}}=\mu_A$；Lean 证明使用标量 $M2$ 与平方损失，不直接是矩阵谱损失或任意维编码器定理。
- **CR2a（缓存掩盖）**：若校准块使用缓存的历史健康标量矩（$M_{2,B}=n_B\tau$）且 $\mu_B=\mu_A$，合并方差仍 $=\tau$，平方损失 $=0$——塌缩被掩盖（项目 9 / 方向 E 死路的代数根因）。
- **CR2b（重编码检出）**：若当前块为常数（$M_{2,B}^{\mathrm{cur}}=0$、$\mu_B^{\mathrm{cur}}=\mu_A$），合并标量方差 $=n_A\tau/(n_A+n_B)<\tau$，平方损失 $>0$——该 witness 中塌缩被检出。

在上述 witness 中，当前块重编码严格优于继续使用健康缓存块；这支持“新校准块应走当前编码器”的设计选择，但不意味着只要重编码一个块，整个 $\bar M$ 就必然检出所有当前塌缩。Lean：`calibR_stale_masks_collapse` / `calibR_fresh_detects_collapse` / `calibR_refresh_strictly_better_than_cache`。

**实现含义与限制**：可缓存小规模校准**输入**并定期重编码当前块；旧投影只存聚合量，不存原始张量。若只刷新部分块，记忆仍是“尚未替换的旧摘要 + 已刷新的当前块”的混合，可能保留陈旧健康信息。要让整个校准参考严格反映当前编码器，需要对全部校准输入周期性重编码，或维护可追踪的块版本并逐块替换；这两种完整刷新策略及其成本尚未由当前训练入口实现或验证。

**Lean 门禁**：[`AntiCollapse/SecondOrder/CalibrationRefresh.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/CalibrationRefresh.lean)（namespace `CalibrationRefresh`，CR1 / CR1' / CR2a / CR2b / CR2），无 sorry / 无新增公理，lake build 全绿。


<a id="sec-2.2.14.17"></a>
#### 2.2.14.17 多空间 M̄ 的统一：执行接口、精确分解与不可等价替代（候选推导，未实施）

> **状态（2026-12-04）**：本节回答“M̄ 已覆盖投影和主干后，能否继续下放、推广并简化架构”。只做推导，**没有修改生产实现**。U1–U3 的有限样本代数核心已在 `AntiCollapse/SecondOrder/MbarSpaceUnification.lean` 通过 Lean；训练梯度等价、收敛与收益均未证。任何实际损失替换仍须另行满足 AGENTS.md 的数学、Lean、小 batch/GPU 和 A/B 门禁。

**1. 当前五个空间不是同一个损失对象。** 截至本次核对：

| space | 观测单位 | 当前总损失消费 | 课程 / 模态口径 |
|---|---|---|---|
| `token` | 每个有效 token 向量，\(n\approx B_{\mathrm{eff}}N_{\mathrm{valid}}\) | `token_spectral` | 在 `psi_reg` 外，经 `escale` / PAC 与 DDP 缩放 |
| `align` | 每个样本的在线投影，\(n=B_{\mathrm{eff}}\) | `align_spectral`、`escape_loss`、边际四阶 `align_higher` | `adapt_avg`，无 `psi_reg` 因子 |
| `h` | \(\Psi_h\) 的模式向量，\(n=B_{\mathrm{eff}}\) | `psi_h_var`、`psi_h_cov` | `psi_reg` + `escale` |
| `psi` | \(\Psi(Z)\) 的 token 展平，\(n=B_{\mathrm{eff}}N\) | `psi_var`（逐维 hinge） | `psi_reg` + `escale` |
| `pooled` | 归一化前编码器读出，\(n=B_{\mathrm{eff}}\) | 默认两个权重均为 0；非零时为 var/cov | `psi_reg` + `escale` |

此外，window 在每个 optimizer step 重置；EMA fast/slow 只用于健康诊断和可选门控，并不参与默认谱损失。因此“统一 M̄”不能默认理解成“所有空间共享跨 step 协方差”，更不能把五份私有矩合并成跨模态共享矩；后者已在 [§2.2.14.15](archive.md#sec-2.2.14.15) 被反例否定。

**2. 可以统一的是执行接口，而不是直接统一目标。** 可设计一个按 `(modality, space)` 描述的求值层，统一声明：输入变换与 pad 过滤、需要的矩阶数、window/EMA/calib 生命周期、损失族、PAC/adapt/DDP 包装和课程门控。其第一阶段应只是消除 `observe → 解包 → var/cov/spectral/higher → 模态加权` 的重复样板，并保持各空间现有公式与门控不变。

以下“统一”均属于**目标变更**，不能由接口统一自动获得正当性：

- 把 `h/psi/pooled` 的单边 `var` 与样本协方差 `cov` 换成谱势；
- 把 `token/align` 的谱势改成其他 \(\rho\)；
- 把某一空间的权重、归一化或课程因子直接搬到另一空间；
- 把中间层探针加入总损失。

**3. U1：gauss 谱与“对角 gauss + 总体口径非对角 cov”是逐点恒等式。** 令 \(S=C/n\)，\(d>0\)，则

\[
\frac1d\|S-I\|_F^2
=
\frac1d\sum_j(S_{jj}-1)^2
+
\frac1d\sum_{i\ne j}S_{ij}^2. \tag{U1}
\]

Lean `gaussFrobenius_eq_diagGauss_add_offDiagCov` 直接逐元素展开，甚至不要求 \(S\) 对称或可对角化；结合既有 `mean_gaussSpectral_eq_frobenius`，它给出 gauss 谱损失的精确分解。若对角项和非对角项使用**同一个权重**，且都采用 \(1/n\)、同一个 \(1/d\)，则二者之和就是 gauss 谱，不是仅零集相同。

当前 `cov_from_moments` 对非对角使用 \(C/(n-1)\)（分母下限为 1）。当 \(n>1\) 时，

\[
L_{\mathrm{cov}}^{(n-1)}
=\left(\frac{n}{n-1}\right)^2\frac1d\sum_{i\ne j}S_{ij}^2.
\]

所以现有 `h_cov` 与总体口径 cov 不能在不考虑 \(n\) 的情况下直接拼成 U1。\(n=1\) 时当前实现将分母夹到 1，也不满足上式。

**4. U2：var/escape 不是 gauss 谱的等价替代。** 对 \(\sigma_j\ge0\)，单边 hinge 的零集是 \(\sigma_j\ge\tau\)，而 gauss 要求 \(S_{jj}=1\)。已有 witness：\(\sigma=2\) 时 var 为 0、gauss 非零；Lean `var_not_equivalent_to_gauss` 只是再次引用该反例。因此：

- \(C=I\) 在理想模型下蕴含 var/escape 为 0；
- 反向不成立，删除 var/escape 会改变健康目标集；
- “onset 放大”还是调度/梯度量级问题，不是 U1 的恒等分解；
- `bures/logdet` 也没有 U1 这样的对角 + 非对角二次分解，`logdet` 零集更不唯一。

**5. U3：不能把“无历史常数批的一阶零梯度”直接套到 M̄。** 对当前块 \(B\) 与 detach 历史 \(A\)，令 \(c=n_An_B/N\)、\(\delta=\mu_A-\mu_B\)，合并 Gram 为

\[
C=C_A+C_B+c\delta\delta^\top.
\]

Frobenius/gauss 型损失对 \(C\) 的导数含 \(2(C/N-I)/(dN)\)，对当前均值的导数还经 \(c\delta\) 路径回传。没有历史时 \(c=0\)，精确常数当前块上的 \(C_B\) 对输入扰动又无二阶线性项，因此既有 `covMatrix_constant_path_hasDerivAt_zero` 适用；**有历史时 \(c>0\)，即使当前块内部精确常数，\(\mu_B\) 变化仍可通过组间项产生一阶梯度**。

Lean `mbar_constant_current_block_mean_path_has_nonzero_deriv` 给出标量反例：历史 \((n_A,\mu_A,C_A)=(1,1,0)\)，当前 \(n_B=1,C_B=0\)，合并方差平方损失在 \(\mu_B=0\) 的均值路径导数为 \(3/4\)。这只是聚合均值路径的导数，**仍不是完整 \(dL/dX\)、\(dL/d\theta\) 或训练逃逸证明**。它只说明后续梯度审计必须显式区分“无历史 window”“window 内已有 detach 微批”和“跨 step EMA”三种状态。

**6. 小 batch 与课程边界。** `align/h/psi/pooled` 的样本数是 \(B_{\mathrm{eff}}\)，不是 token 数；当 \(B_{\mathrm{eff}}<d\) 时经验协方差秩亏，\(C/n=I\) 通常不可达。`token/psi` 虽有 \(B_{\mathrm{eff}}N\) 个 token，但也不能只凭总数声称每个位置或每个样本都有充分覆盖。统一目标前必须逐空间声明：

1. \(n\) 与有效样本单位；
2. 总体 \(n\) 还是样本 \(n-1\) 口径；
3. \(n<2\)、全 pad、零维 / 低维时的旁路；
4. 是否在 `psi_reg` 内、是否乘 PAC/adapt/DDP；
5. 权重对应的实际梯度量级，而不只是损失标量。

**7. 裁决与后续门禁。** 推荐先做“执行接口统一”的独立等价重构；损失核统一按以下顺序评估：

- 若目标本来就是“对角 gauss + 总体 cov”，U1 允许把两项精确合并为 gauss Frobenius；
- 若目标包含 `var/escape` 的单边区间，则不能声称等价删除，应保留独立 hinge 或明确把它改成新目标；
- 若要把 `h/psi/pooled` 全部改为谱势，必须先比较当前 hinge + \(n-1\) cov 与谱势在初始化、部分塌缩、健康膨胀三种状态下的 \(dL/dX\) 和参数梯度，再做长程 A/B；
- 课程门控和 PAC 不变性应作为独立验收项，不能被“同一个统计核”掩盖。

本节没有为上述训练动力学充分性给出新定理；未通过梯度分析、Lean 核心命题或 A/B 的部分继续留作 DEV，不得直接作为删除现有损失的依据。


<a id="sec-2.2.14.18"></a>
#### 2.2.14.18 位置条件 token M̄ 与层级下放：可合并性、秩边界和成本（候选推导，未实施）

> **状态（2026-12-04）**：本节研究“M̄ 继续下放”的两个方向：按位置中心化 token 统计，以及在中间 backbone 层设置探针。P1–P3 的等样本数分解、V1–V5 的变 \(n_l\) 合并/零计数/token 加权/位置等权、V6 的 DDP 多 rank 组间项均已 Lean 通过；**训练收益、数值实现、梯度行为和真实 pad/DDP 接入尚未验证**。不是当前实现，也不替代 §2.2.15 对时间/条件联合分布盲区的结论。

**1. 全局 token 协方差会把位置均值差算作多样性。** 设一个 window 有 \(b\) 个样本、\(L\) 个位置、维度 \(d\)，先假设每个位置在所有样本中都有效。定义

\[
\mu_l=\frac1b\sum_i z_{i,l},\qquad
\mu=\frac1{bL}\sum_{i,l}z_{i,l}.
\]

全局未缩放 Gram \(C_{\mathrm{global}}\) 与位置内 Gram

\[
W_{\mathrm{within}}
=\sum_{l,i}(z_{i,l}-\mu_l)(z_{i,l}-\mu_l)^\top
\]

满足

\[
C_{\mathrm{global}}
=W_{\mathrm{within}}
+b\sum_l(\mu_l-\mu)(\mu_l-\mu)^\top. \tag{P1}
\]

Lean `globalTokenGram_eq_within_add_between` 证明了这一点。它就是全方差公式在“位置组”上的矩阵版本：当前默认的全局 \(C\) 同时包含样本内变化和位置模板/位置均值差。

**P3 反例（`fixedPositionWitness_global_variance_one` / `_within_zero`）**：取 \(b=2,L=2,d=1\)，两个样本完全相同，位置值恒为 \(-1,+1\)。全局四个展平值为 \(-1,+1,-1,+1\)，总体方差为 1；但每个位置跨样本中心化为 0，故 \(W_{\mathrm{within}}=0\)。所以全局 \(C/n=I\) **不能证明样本特异信息存在**。这与 §2.2.8 的位置共模、均值池化稀释及 §2.2.15 的条件盲区相呼应，但不声称位置内协方差就能完整解决它们。

**2. 变 \(n_l\) 的跨 microbatch Chan 合并已证明，允许单侧空位置。** 对每个位置维护 \(n_l,\mu_l\)，并定义

\[
W=\sum_l W_l,\qquad
W_l=\sum_i(z_{i,l}-\mu_l)(z_{i,l}-\mu_l)^\top.
\]

合并两个 window / microbatch 块 \(A,B\) 时，对每个 \(l\) 令 \(N_l=n_{A,l}+n_{B,l}\)，分母采用 \(\max(N_l,1)\) 的零计数安全约定，则

\[
\mu_l=\frac{n_{A,l}\mu_{A,l}+n_{B,l}\mu_{B,l}}{\max(N_l,1)},
\]

\[
W_l=W_{A,l}+W_{B,l}
+c_l(\mu_{A,l}-\mu_{B,l})(\mu_{A,l}-\mu_{B,l})^\top,
\qquad c_l=\frac{n_{A,l}n_{B,l}}{\max(N_l,1)}. \tag{V1}
\]

\(n_{A,l}=0\) 或 \(n_{B,l}=0\) 时，空块的均值与 \(W\) 为 0，公式退化为另一侧；两块同时为空时结果为 0。Lean `vb_jointAtMean_eq_chan` 用独立 `Fin nA` / `Fin nB` 索引证明了该式，不要求两块非空，也不要求 \(n_{A,l}=n_{B,l}\)。`vnl_total_joint_eq_mergedW` 再对 \(l\) 求和，得到总 \(W\) 的精确合并。

若选择 **token 加权**，只需逐位置 \(n_l,\mu_l\) 和一份聚合 \(W\)，状态为 \(O(Ld)+O(d^2)\)。计算上，当前块仍需一次 token Gram \(O(BLd^2)\)，组间项为

\[
\Delta^\top\operatorname{diag}(c_l)\Delta,\qquad \Delta\in\mathbb R^{L\times d},
\]

成本 \(O(Ld^2)\)，可走 matmul；不像逐位置 eigendecomposition 那样产生 \(L\) 次小特征分解。

**3. 文本 pad 的两种归一化：合并都可做，但状态要求不同。** 图像等长时 \(n_l=b\)，可用 \(S_{\mathrm{within}}=W/(bL)\)。文本 pad 后 \(n_l\) 随位置和 microbatch 改变，至少有两种不同目标：

- **token 加权（V3 已证）**：\(S=W/\max(\sum_l n_l,1)\)。只存聚合 \(W\) 即可按 V1 更新，但 \(n_l=1\) 的位置也进入分母，会稀释目标；其含义是“每个有效 token 等权”，不是“每个位置等权”。Lean `vnl_tokenWeighted_merge_exact` 证明合并后的直接并集矩与 Chan 合并精确一致。
- **位置等权（V4 已证，但需逐位置 \(W_l\)）**：定义活动集 \(\mathcal L_2=\{l:n_l\ge2\}\)、\(L_2=|\mathcal L_2|\)，则
  \[
  S=\frac1{L_2}\sum_{l\in\mathcal L_2}\frac{W_l}{n_l},
  \]
  \(L_2=0\) 时返回 0。只要保存每个位置的 \(W_l,n_l\)，V1 可先算出合并后的 \(W_l\)，再按新的 \(n_l\) 重新归一化；Lean `vnl_equalWeighted_merge_exact` 证明该过程等于直接对合并块计算位置等权统计。

**V5 否定“只存逐位置 \(n_l\) + 总 \(W\) 就能位置等权”**：`vnl_aggregates_insufficient_for_equalWeight` 使用相同的 \(n=(2,3)\) 和相同的 \(\sum_lW_l=5\)，但 \(W=(2,3)\) 与 \(W=(4,1)\) 给出的位置等权结果分别为 \(1\) 与 \(7/6\)。所以位置等权若要在合并后精确恢复，必须保存逐位置 \(W_l\)（\(O(Ld^2)\)），或保存等价的逐位置归一化矩阵/累积量；不能把 token 加权的 \(O(d^2)\) 状态直接套到完整位置等权谱。若只保留逐维方差，则可降为 \(O(Ld)\)，但那不再是完整协方差谱。

**DDP 多 rank（V6 已证）**：同一位置上，令 rank \(r\) 的计数、均值、块内 Gram 为 \(n_r,\mu_r,W_r\)，全局 \(N=\sum_r n_r\)、\(\mu=\sum_r n_r\mu_r/\max(N,1)\)，则

\[
W_{\mathrm{global}}
=\sum_r W_r+\sum_r n_r(\mu_r-\mu)(\mu_r-\mu)^\top. \tag{V6}
\]

Lean `rv_joint_eq_within_add_between` 允许各 rank 的 \(n_r\) 不同或为 0。两两 Chan/all-gather 的归并只要最终对应同一原始并集，就与该全局式一致；实现仍需确定是“all-gather 原始 \(n_r,\mu_r,W_r\) 后一次合并”还是按固定顺序两两合并，并保持本 rank 可微、其他 rank detach 的 M2 语义。

**4. 小 batch 的硬边界：\(B=1,g=1\) 时位置内 Gram 恒为零。** 若每个 optimizer step 只有一个样本且 window 随即重置，则每个位置 \(n_l=1\)，无论 \(L\) 多大，

\[
W_l=0\quad\forall l
\quad\Longrightarrow\quad W=0. \tag{P2}
\]

Lean `withinPositionGram_batch_one_zero` 证明了 \(b=1\) 的情形。此时它对任意 \(z\) 都是常数零，因而不提供位置内逃逸梯度；不能用 \(BL\gg d\) 声称它满秩。

一般地，若每个位置有 \(n_l\ge1\) 个跨样本观测（\(n_l=0\) 的位置不进入），单个 \(W_l\) 的秩至多 \(\min(d,n_l-1)\)，求和后

\[
\operatorname{rank}W\le\sum_l\min(d,n_l-1)
\le L\bigl(\max_l n_l-1\bigr).
\]

全局展平 Gram 的秩上界是 \(\min(d,bL-1)\)，不能在 \(d\) 较小时只写成 \(bL-1\)。只有在 \(d\) 不先成为瓶颈、各位置等样本数 \(n_l=b\) 时，才可比较 \(L(b-1)\) 与 \(bL-1\)：\(b=2\) 时位置内上界约为全局的一半，\(b=1\) 时直接归零。若 \(d\) 已先限制两者，则实际秩差需逐张量测量，不能由该计数推断。位置中心化还会主动舍弃位置均值方向。

若 \(g>1\) 且同一 window 已累积历史微批，则 \(n_l>1\)，当前微批还可通过 \(\mu_{B,l}\) 与 detach 历史 \(\mu_{A,l}\) 的组间项获得梯度；这与 U3 同理。但该信号依赖微批间位置均值差，不能夸大为“当前单样本内部的多样性”，也不能代替严格单样本更新所需的 score 锚、冻结锚或其他不依赖批内离散度的机制。

**5. 层级下放：默认只做选定层的轻量探针，不复制全套协方差。** 同一位置统计可作用于任意 `[B,L,d_h]` 中间表示，但 hidden width 与潜空间 \(d\) 不同，不能直接复用 \(C=I\) 的目标。完整 \(d_h\times d_h\) 矩阵的 fp32 存储为 \(4d_h^2\) 字节：1B 档 \(d_h=2048\) 约 16 MiB/矩阵，3B 档 \(3072\) 约 36 MiB，7B 档 \(4096\) 约 64 MiB；还未计 window、pending、DDP gather、autograd 临时矩阵和多个模态/层。逐层复制会迅速达到数百 MiB 至 GiB 级，并使每层多一次 \(O(BLd_h^2)\) 统计与 \(O(Ld_h^2)\) 合并。

因此层级路线应分级：

1. **选定 1–2 层、只存对角方差/均值**：用于定位“塌缩最早出现在哪一层”，成本 \(O(d_h)\) 存储、\(O(BLd_h)\) 归约；这是低成本诊断，不是新的训练损失。
2. **选定层的完整位置内谱**：仅在确有证据表明最终 token 统计不足以定位问题时开启，并单独标定该层目标、权重、课程和显存。
3. **所有层完整 \(C\)**：不作为默认方案；在小/中/大三档都需重新核算，尤其不能把 tiny 的可忽略开销外推到 1B/3B/7B。
4. **低秩/随机投影探针**可降低成本，但投影后的各向同性目标不再自动是 \(I\)，必须重新推导零集和尺度，不能只把 \(d\) 换成投影维数。

**6. 推荐的验证顺序与停止条件。** 先在不改变训练目标的前提下，对同一批前向同时记录全局与位置内诊断，确认“全局健康但位置内持续为零”是否真实存在，以及它是否比现有 `token_ipr`、pooled/readout 指标更早预测后续塌缩。随后才考虑把位置内谱作为**并行补充项**，而不是直接替换全局谱，因为位置均值也可能携带合法的位置/模态信息。

**7. valid mask → 内容序号 \(q\)：左右 pad 的统一坐标（Q1–Q4 已 Lean 验证）。** 当前训练数据为右 pad，但推理、外部 tokenizer 和未来 packing 可能采用不同布局，因此不能把物理下标 \(l\) 直接当成语义位置。对每个有效 token 定义

\[
q_{b,l}=\sum_{k<l}v_{b,k},
\qquad v_{b,l}=\mathbf 1[\mathrm{ids}_{b,l}\ne\mathrm{pad\_id}],
\]

即物理位置之前（不含自身）的有效 token 数。`mask_id` 仍是有效内容；全 pad 行不产生内容槽。

Lean `ContentSlots` 用 `Option α` 表示槽位，`validPositions` 收集有效物理位置，`contentIndex` 用 `orderEmbOfFin` 按位置递增枚举。已证明：

- **Q1（`contentQ_contentIndex`）**：若 \(l=\mathrm{contentIndex}(x,j)\)，则 \(q(x,l)=j\)。因此排他 cumsum 的输出就是 canonical 内容槽编号，可直接用于 `scatter_add`，不会错位或重复覆盖。
- **Q2R/Q2L**：相同内容 \(c:\mathrm{Fin}\,n\to\alpha\)、任意 pad 数 \(p\) 下，右 pad 的第 \(j\) 个内容物理位置是 \(j\)，左 pad 是 \(p+j\)；两种布局的有效计数都为 \(n\)。
- **Q3（`left_right_padded_contentAt_eq`）**：两种布局在共同内容序号 \(j\) 下的 canonical token 都等于 \(c_j\)。这是“先按 \(q\) 收集，再计算 \(\mu_q,W_q\)”的索引正确性依据；它对左、右、混合 pad 都使用同一保序枚举模型，不依赖只在一端补 pad 的假设。
- **空内容（`contentCount_eq_zero_iff`）**：有效计数为 0 当且仅当所有槽为 `None`；此时不存在 `Fin 0` 内容槽，实现必须走零计数旁路。
- **Q4（`packing_q_needs_sequence_id`）**：不同序列可以有相同 \(q=0\)，所以 packing 后不能把 \(q\) 单独当作跨序列身份。per-sequence 状态需用 `(sequence_id,q)`；若目标是跨序列共享的“相对位置桶”，则应明确只按 \(q\) 合并。

这些定理只覆盖**索引、计数与 canonical 收集**，不直接证明编码器表示的 pad 不变性。当前文本编码器仍使用绝对 `pos_embed`，主干没有 key padding mask，SSM 还会传递 pad 前缀状态；因此同一内容在左右 pad 下即使 canonical token 相同，其 \(Z\) 仍可能不同。RoPE 可提供内容相对位置编码，但不能替代 key mask 与 SSM 边界策略，也不自动解决 packing 的序列隔离。满足显式条件后的有效内容 \(Z\) 与池化不变性见 [§2.2.14.22](dev.md#sec-2.2.14.22)。

实施前仍需要：把 valid mask 转成每个位置的 \(n_l\) 与紧凑序列；\(B=1,g=1\) 零梯度旁路；\(B=1,g=4\) 的梯度有限性和数值测试；按选定口径实现 DDP all-gather（V6 只给代数恒等式，不验证通信/梯度代码）；三档显存/通信核算；长程 A/B。若位置内指标与现有指标高度重复、不能提前预警，或剔除位置均值后损害位置/语义信息，则应停止该方向并记录为 DEV 否定结果，而不是为“统一”强行增加每层 M̄。


<a id="sec-2.2.14.19"></a>
#### 2.2.14.19 序列内 Gram 与跨模态互协方差：分组充分统计、合并规则与不可恢复性（候选推导，未实施）

> **状态（2026-12-04）**：本节保留序列内/组间分解的候选记忆与跨模态互协方差推导。**当前前向的 `C_w/C_b` 诊断与可选 `token_between_weight` 已按 [§2.2.14.21](active.md#sec-2.2.14.21) 实施，但尚未持久化进跨 step M̄，也没有训练收益证据**；本节关于“新增持久分量、任意组合并、DDP 和完整矩阵接口”的内容仍是 DEV，不授权直接扩大损失。跨模态双线性合并同样未实现。

**1. 序列组分解：全局 Gram = 序列内 Gram + 序列均值组间 Gram。** 对某个模态，把当前 window 中互不重叠的有效 token 按所属样本/序列 \(g\in\mathcal G\) 分组。令 \(I_g\) 为第 \(g\) 组有效位置集合（文本排除 pad，全 pad 序列为空并剔除），并记

\[
n_g=|I_g|,\qquad N=\sum_g n_g,\qquad G=|\mathcal G|,
\]

\[
\mu_g=\frac1{n_g}\sum_{i\in I_g}z_i,\qquad
\mu=\frac1N\sum_g n_g\mu_g.
\]

定义各序列自己的未缩放居中 Gram 及其求和

\[
C_g=\sum_{i\in I_g}(z_i-\mu_g)(z_i-\mu_g)^\top,\qquad
W_{\mathrm{seq}}=\sum_g C_g,
\]

以及序列均值之间的组间 Gram

\[
B_{\mathrm{seq}}=\sum_g n_g(\mu_g-\mu)(\mu_g-\mu)^\top.
\]

由 \(z_i-\mu=(z_i-\mu_g)+(\mu_g-\mu)\) 及 \(\sum_{i\in I_g}(z_i-\mu_g)=0\)，交叉项逐组消失，故

\[
\boxed{C_{\mathrm{global}}=W_{\mathrm{seq}}+B_{\mathrm{seq}}.}
\tag{S1}
\]

这就是全协方差公式的“序列组”版本，不同于 §2.2.14.18 的“位置组”分解：前者回答同一条序列内部的 token 变化，后者回答同一位置跨样本的变化。对每个 \((p,q)\)，双组情形的标量核已由 `m1_bilinear_law_total` 覆盖；任意 \(G\) 组求和是重复分组的代数推论，但尚未单独提交 Lean 定理。

由于 \(C_g\succeq0\)、\(B_{\mathrm{seq}}\succeq0\)，有 \(C_{\mathrm{global}}\succeq W_{\mathrm{seq}}\succeq0\)，且对角元满足

\[
\frac{C_{jj}}N=\frac{W_{\mathrm{seq},jj}}N+\frac{B_{\mathrm{seq},jj}}N.
\]

因此 \(C_{\mathrm{global}}/N\approx I\) **不能推出**每条序列内部富有变化。有限反例：\(d=1\)，两条序列的全部 token 分别恒为 \(-1\) 和 \(+1\)，且 \(n_1=n_2=L\)。此时全局均值为 0、\(C_{\mathrm{global}}/N=1\)，但 \(W_{\mathrm{seq}}=0\)、\(B_{\mathrm{seq}}=C_{\mathrm{global}}\)。该反例只证明“序列内常数”可以被序列间均值差掩盖，不证明所有序列间均值差都是虚假信息；不同样本的均值本身可能携带合法语义。

**2. 可合并性以“完整序列不跨块拆分”为前提。** 若块 \(A,B\) 中的序列互不重叠，且每条序列完整属于一个块，则

\[
W_{\mathrm{seq}}^{A+B}=W_{\mathrm{seq}}^A+W_{\mathrm{seq}}^B,
\qquad
C_{\mathrm{global}}^{A+B}
=C_{\mathrm{global}}^A+C_{\mathrm{global}}^B
+\frac{n_A n_B}{n_A+n_B}(\mu_A-\mu_B)(\mu_A-\mu_B)^\top,
\]

\[
B_{\mathrm{seq}}^{A+B}=C_{\mathrm{global}}^{A+B}-W_{\mathrm{seq}}^{A+B}.
\tag{S2}
\]

注意 \(W_{\mathrm{seq}}\) 的跨块求和**没有**全局 Chan 的均值差交叉项，因为每个序列仍以自身均值为中心。若同一序列被截断到两个 microbatch、两个 DDP 分片或两个流式块中，则不能把两块的 \(W_{\mathrm{seq}}\) 直接相加；必须额外保存该不完整序列的 \(n_g,\mu_g\)（必要时还有二阶交叉量）并先做组内合并。当前按完整图像/文本样本组成 microbatch、DDP rank 持有不同样本的路径可满足“序列原子”假设，但实现时仍须显式断言或处理重复/拆分样本。

**3. 归一化有 token 加权与序列等权之分。** 两个候选估计量是

\[
S_{\mathrm{tok}}=\frac{W_{\mathrm{seq}}}{N},
\qquad
S_{\mathrm{seq}}=\frac1G\sum_g\frac{C_g}{n_g}.
\tag{S3}
\]

当所有 \(n_g\) 相等（例如图像 token 数固定）时，二者都等于 \(W_{\mathrm{seq}}/N\)。文本有效长度不同时，仅凭聚合 \(W_{\mathrm{seq}}\) 和 \(N\) **不能恢复** \(S_{\mathrm{seq}}\)；需另存 \(V_{\mathrm{seq}}=\sum_g C_g/n_g\) 或逐序列归一化摘要。位置等权统计（§2.2.14.18）又是第三种口径，不得与序列等权混写。空序列不进入 \(G\)，全 pad 时必须走显式零/无效旁路；\(n_g=1\) 的非空序列仍进入 \(G\)，但其 \(C_g=0\)，会稀释序列等权平均。若目标改为“仅 \(n_g\ge2\) 的活动序列等权”，须另记 \(G_2=|\{g:n_g\ge2\}|\) 及相应 \(V_{\mathrm{seq},2}\)，不能继续使用同一个 \(G\)。

**4. 小 batch、秩与梯度边界。** 每条序列有 \(n_g\) 个 token 时，

\[
\operatorname{rank}C_g\le\min(d,n_g-1),\qquad
\operatorname{rank}W_{\mathrm{seq}}
\le\sum_g\min(d,n_g-1).
\tag{S4}
\]

因此：

- \(B=1\) 但一条序列有 \(L>1\) 个有效 token 时，\(C_g\) 不必为零；这与“按位置跨样本中心化”后 \(B=1\) 恒为零不同。
- 严格 \(B=1,g=1\) 且 window 立即重置时，只有一条序列，\(\mu=\mu_g\)，所以 \(B_{\mathrm{seq}}=0\)、\(W_{\mathrm{seq}}=C_{\mathrm{global}}\)。新增分解此时只是恒等重写，**不提供新的信息或梯度**。
- \(B=1,g>1\) 时，历史块与当前块含不同序列，\(W_{\mathrm{seq}}\) 可跨 microbatch 累积；但历史侧仍须 detach，当前块梯度只经当前序列的 \(C_g\) 回传。

若未来直接把总体口径的 \(\mathcal L_W=d^{-1}\|W_{\mathrm{seq}}/N-I\|_F^2\) 用作训练损失，令 \(A_W=W_{\mathrm{seq}}/N-I\)，当前 token \(x_i\) 属于序列 \(g\)，并要求该序列完整位于当前可微块、\(n_g\) 固定且其余历史 detach，则

\[
\frac{\partial\mathcal L_W}{\partial x_i}
=\frac4{dN}(x_i-\mu_g)^\top A_W.
\tag{S5}
\]

当当前序列精确常数、即所有 \(x_i=\mu_g\) 时，该直接梯度为零；\(W_{\mathrm{seq}}\) 也没有全局 Chan 的跨序列均值差通道。故它**不能直接替代全局 \(C\) 作为逃逸损失**，否则可能失去 U3 中的均值路径。推荐先只把 \(W_{\mathrm{seq}},B_{\mathrm{seq}}\) 作为 window 诊断，验证增量信息后再决定是否增加独立、正权重的辅助项；目标矩阵是否仍应为 \(I\)、采用 \(S_{\mathrm{tok}}\) 还是 \(S_{\mathrm{seq}}\)，都需重新推导和标定。

**5. 成本与三档缩放。** 该结构不增加可训练参数。持久状态若只加入 window，每个模态增加一个 fp32 \(d\times d\) 矩阵；若 fast/slow/calib 也各存一份，则每份额外消耗 \(4d^2\) 字节（\(d=1024/2048/4096\) 时约为 4/16/64 MiB），还未计 DDP gather 与 autograd 临时量。当前块需要按序列 mask 求均值并做一次同量级 token Gram，计算仍为 \(O(Nd^2)\)，可由 mask 归约、matmul 和 bf16/fp32 累加实现；不应为每条序列保存完整 \(d\times d\) 矩阵。tiny/small 可验证代数与梯度，中/大档必须按真实 \(d\)、模态数、EMA 槽和通信量重新核算，不能把 tiny 的开销直接外推。

**6. 跨模态配对互协方差：必须保留“哪一对”的关系。** 对同一批配对样本 \(i=1,\dots,N\)，设图像向量 \(u_i\in\mathbb R^{d_u}\)、文本向量 \(v_i\in\mathbb R^{d_v}\)，定义

\[
\mu_u=\frac1N\sum_i u_i,\quad \mu_v=\frac1N\sum_i v_i,
\]

\[
C_{UV}=\sum_i(u_i-\mu_u)(v_i-\mu_v)^\top
\in\mathbb R^{d_u\times d_v}.
\tag{C1}
\]

现有两份独立的 \(C_{UU},C_{VV}\) 不含 \(C_{UV}\)，所以无法从图像/文本各自的 M̄ 恢复它。两个块 \(A,B\) 在同一固定表示映射下满足双线性 Chan 合并

\[
C_{UV}^{A+B}=C_{UV}^A+C_{UV}^B+
\frac{n_A n_B}{n_A+n_B}
(\mu_u^A-\mu_u^B)(\mu_v^A-\mu_v^B)^\top.
\tag{C2}
\]

其逐元素标量核已由 `m1_bilinear_law_total` 覆盖；完整矩形矩阵、DDP 和 checkpoint 协议尚未单独形式化。合并要求每个 \((u_i,v_i)\) 的配对关系明确，且每对恰好出现一次。align/pooled 的 CLS 样本通常有自然配对；任意 flatten 的图像 token 与文本 token **没有**天然一一对应，不能仅因总数相同就构造 token 级 \(C_{UV}\)，必须另有显式对齐/位置映射。DDP all-gather 必须同时保留各 rank 内的配对，不得分别拼接两个模态后按全局行号重新配对。

若 \(d_u=d_v=d\) 且坐标语义一致，配对差 \(r_i=u_i-v_i\) 的**中心化**协方差为

\[
C_{RR}=C_{UU}+C_{VV}-C_{UV}-C_{UV}^\top.
\tag{C3}
\]

它可用于分析共同变化与残差变化，但不是 \(\frac1N\sum_i\|u_i-v_i\|^2\) 的配对重建/对齐误差：后者还包含 \(\mu_u-\mu_v\) 及非中心化的逐对误差，不能由 \(C_{RR}\) 单独替代。\(C_{UV}=0\) 只表示线性不相关，不表示独立或没有共享语义；原始 \(\|C_{UV}\|_F\) 还依赖坐标尺度，不能直接声称“越大越好”或设置 \(I\) 为目标。CCA/白化互谱需要额外的正则、维度和数值前提。\(N=1\) 时中心化 \(C_{UV}=0\)；跨编码器更新后，历史 \(C_{UV}\) 也与旧 \(C_{UU}\) 一样会陈旧，(C2) 的精确性只适用于各块来自同一固定表示映射。

**7. n、G 与有效样本量必须分开。** \(N\) 是有效 token 数或配对数，\(G\) 是非空序列数；二者都不是跨图像独立样本量的普遍有效值。若同一序列内 token 相关，token 级 \(N\gg2\) 不能作为“跨样本置信充分”的依据。只有在等规模、可交换相关等额外假设下，才可使用

\[
n_{\mathrm{eff}}\approx\frac{N}{1+(L-1)\rho}
\tag{E1}
\]

这类设计效应公式；\(\rho\) 未知且可能随层、维度和训练阶段变化，不能从现有 \(C\) 唯一恢复，也不存在适用于所有模态的单一 \(\rho\)。在“不同序列相互独立”的额外假设下，可把 \(G\) 作为序列级聚类数或保守的重采样单位，但这不是通用 ESS 定理。token 级谱损失仍可使用其定义中的 \(N\)；跨序列/跨图像结论应同时报告 \(G\)，必要时按序列做 bootstrap 或使用簇级置信区间。

**8. 旧状态不可反推，新增分量必须带完整度。** 已知全局 \(C,\mu\) 并不能恢复 \(W_{\mathrm{seq}}\)，因为 \(B_{\mathrm{seq}}\) 未知；已知 \(C_{UU},C_{VV}\) 也不能恢复 \(C_{UV}\)。所以旧 checkpoint、旧 EMA 或旧 calib 缺少这些分量时，正确状态是“未知/无效”，**不是零**。window 可在每个 optimizer step 重置后从新观测重新累积；持久 EMA/calib 若要支持这些分量，必须有 schema 版本和逐分量 valid 标志，在重建前不得参与合并或损失。既有 M3/M4 已在 memory format v2 中通过 `higher_valid` 和格式版本处理：当前早期阶段严格拒绝旧格式或非空无效槽恢复，不做补零兼容；运行时无效状态则旁路高阶损失。本节的 $W_{\mathrm{seq}}$/$C_{UV}$ 仍需各自的完整度与版本协议，不能复用一个标志宣称所有新增分量均有效。任何新状态还需明确 resume、DDP、空序列、变长度和表示映射版本；这些条件未满足前，只能作为诊断候选留在 DEV。


<a id="sec-2.2.14.20"></a>
#### 2.2.14.20 持续训练的“指南针”：多目标更新响应记忆，而非旧梯度银行（候选框架，未实施）

> **状态（2026-12-04）**：本节把“M̄ 还应记什么才能在有限 batch 下持续改进”收敛为可证伪的工程候选。以下响应分解是局部一阶解析核算，**没有 Lean 动力学定理、没有实现、没有持续学习收益证据**。现有 M̄ 是表征分布记忆；Adam/Adafactor 状态是当前参数更新的一阶/二阶预条件；课程 drift 与 M̄ \(\Delta\) 是平稳性代理。三者都没有直接记录“一次参数更新对各目标产生了什么效果”。

**1. 指南针应记录响应，而不是只累计训练损失或旧梯度。** 对目标 \(k\)（至少区分 jepa/重建、对齐、token 谱、align 谱/escape、高阶、score、psi 等）和模态/空间 \(m\)，建议的最小状态为

\[
\mathcal K_{k,m}=
\{\bar r^{\,f}_{k,m},\bar r^{\,s}_{k,m},
\widehat{\mathrm{se}}(r_{k,m}),
G,N,t_{\mathrm{last}},v_\theta,\mathrm{valid}\}.
\tag{K1}
\]

其中 \(r\) 是更新响应，\(f/s\) 是不同时间尺度的 EMA，\(G\) 是非空序列/配对数，\(N\) 是 token 或样本行数，\(v_\theta\) 是表示映射/模型结构版本。它通常只是每个目标一个标量及少量计数，不应复制全参数梯度或完整样本。\(\widehat{\mathrm{se}}\) 只有在足够多近似独立的序列/配对、并处理时间自相关后才有意义；小样本或强相关时应记为未知，不能把 token 数直接代入独立同分布标准误公式。

三种响应口径必须分开：

1. **流式响应**：比较相邻 optimizer step 的滑动平均损失。成本最低，但 batch、数据分布、课程权重和 PAC 都在变，不能把变化归因于本次更新。
2. **同探针配对响应**：固定一小批输入、mask 种子和目标口径，在更新前后以 `no_grad` 计算
   \[
   r_{k,t}^{\mathrm{probe}}
   =\ell_k(\theta_{t+1};\mathcal P)
    -\ell_k(\theta_t;\mathcal P).
   \tag{K2}
   \]
   \(r<0\) 表示该固定探针上的目标下降，\(r>0\) 表示上升。它比流式差分更接近“更新效果”，但需要额外前向，且仍不等于泛化改善。比较时必须固定原始目标定义、预处理、mask、在线/目标/教师模式及非课程权重；若同时记录实际加权贡献，应另存当时的 PAC、课程、adapt 和 DDP 因子，否则门控缩放本身会被误判为模型更新效果。目标编码器若随训练 EMA 改变，也须把目标漂移单独记录。
3. **一阶局部响应**：令实际参数更新为 \(u_t=\theta_{t+1}-\theta_t\)，则可微目标在 \(\theta_t\) 处满足
   \[
   \ell_k(\theta_t+u_t)-\ell_k(\theta_t)
   =g_{k,t}^{\top}u_t+o(\|u_t\|),\qquad
   g_{k,t}=\nabla_\theta\ell_k(\theta_t).
   \tag{K3}
   \]
   对小更新，\(g_{k,t}^{\top}u_t<0\) 表示局部一阶下降；有限步长下不保证实际下降。若 \(u_t=-\eta g_{k,t}\)，则 \(g_k^\top u_t=-\eta\|g_k\|^2\le0\)，等号只在 \(g_k=0\) 时成立；但 Adam/Adafactor 的实际 \(u_t\) 不满足这个简单形式。多目标时不同 \(g_{k,t}^{\top}u_t\) 可以异号，这才是“梯度/目标冲突”的直接局部证据。

旧梯度 \(\tilde g_{t-1}\) 不能替代 (K3) 中的 \(g_{k,t}\)：参数、编码器和数据分布改变后，旧方向不再是当前目标的导数。把旧梯度 EMA 直接加到当前更新上，可能放大陈旧方向、加剧冲突，并使 resume 后的行为依赖早已离开的数据。若只在低维探针头或参数组上估计 \(g_k^\top u_t\)，必须标明它是局部/投影响应，不是完整共享参数的梯度冲突证书。(K2) 只需周期性 `no_grad` 前向；(K3) 若对每个目标分别求完整参数梯度，需要多次反向或额外的向量—雅可比计算，不能默认每步开启。实现选型应优先低成本的 (K2)，仅在少数参数组或低维头上试验 (K3)。

**2. 指南针需要“方位 + 可信度 + 时效”，单个标量不够。** 推荐把诊断向量分成四组：

- **健康赤字**：现有谱/方差、序列内 \(W_{\mathrm{seq}}\)、跨模态 \(C_{UV}\) 等，回答“当前表征缺什么”；
- **更新响应**：(K2) 或 (K3) 的快/慢 EMA，回答“刚才的更新是否改善了它”；
- **支持量**：\(G,N\)、有效配对数、是否全 pad、是否 \(n<2\)、是否仅单样本，回答“该信号是否可估计”；
- **时效与版本**：最后观测 step、距上次完整探针的时间、编码器/投影层 schema、calib 块版本，回答“它是否仍属于当前模型”。

没有支持量的“历史平均很健康”可能掩盖当前塌缩；没有版本的跨 checkpoint 累积可能把不同表示空间的统计混在一起。当前 `StationarityTracker` 只保存目标质心滑窗，未作为 `memory_bank` 状态持久化；resume、数据分布突变和长期增量训练时，响应记忆若要承担调度职责，必须明确保存/重置策略。

**3. 固定小探针是校准罗盘，不是无限 replay 样本池。** 可持续维护一个小规模、确定性的探针集合，只保存输入标识/必要张量及 mask 配置，按固定间隔测量：

- 当前训练探针上的更新前后响应；
- 一组早期/其他分布探针上的绝对目标值与表征漂移，用于发现遗忘；
- 一个不参与任何反馈控制的 held-out 审计探针，用于判断“指南针是否真的预测泛化改善”。

若同一探针反复用于调权重，它已间接参与训练，不能再作为独立泛化证据。探针规模应按**序列/配对数 \(G\)** 而不是 token 总数申报；token 相关时，不能用 \(N=BL\) 夸大置信度。存储和前向成本应限制在每 \(R\) 个 optimizer step 一次，并允许完全关闭。

**4. 反馈必须有界、一步滞后且可回退。** 第一阶段只记录，不改变训练。只有当响应指标在多个时间窗内稳定预测 held-out 改善后，才考虑用它调整**已有**损失权重、PAC 模态比例或课程节奏。控制器应满足：

- 使用上一 step 已完成的响应，避免用本步更新后的同一统计给本步决策造成自指；
- 设置死区、变化率限制和 \([\lambda_{\min},\lambda_{\max}]\)，保留现有反塌缩项的正权重下限；
- 支持量不足、探针过期、版本不匹配或响应出现 NaN/Inf 时回退到固定权重/固定课程；
- 不用响应 EMA 直接替代当前梯度，不根据单次 \(r_k>0\) 立即反转更新方向；
- 将“规则安全”与“收敛/持续改善”分开：可以证明权重有界、故障时回退、课程有界前进，但不能据此宣称非平稳数据下必然收敛或不遗忘。

一种可检验的最小控制律是“某目标在固定探针上持续恶化且支持充分时，在预设范围内缓慢增加其权重；连续改善进入死区后停止加码”。它只是待验证设计，不是当前默认策略；若出现权重振荡、目标间来回挤压或 held-out 退化，应停止该反馈并保留响应账本作为诊断。

**5. 三种方案的取舍与优先级。**

| 方案 | 记忆内容 | 主要价值 | 主要风险 |
|---|---|---|---|
| 分布结构记忆 | \(W_{\mathrm{seq}},B_{\mathrm{seq}},C_{UV}\) | 定位序列内塌缩、跨模态共同变化 | 不直接知道更新是否有效；严格 \(B=1,g=1\) 时无新增信息 |
| **响应指南针（推荐先做）** | 各目标的更新前后响应、冲突/支持量/版本 | 直接区分“损失高但更新有效”和“持续恶化/目标冲突”，适合小 batch 反馈 | 同探针前向成本；流式差分受数据漂移影响；局部响应不预测泛化 |
| 旧梯度/全量样本记忆 | 参数梯度 EMA、token 队列或 replay 样本 | 可能提供低方差方向或旧分布回放 | 陈旧梯度与当前参数不一致；显存/隐私/分布漂移；容易把长期平均置于当前塌缩之上 |

建议顺序：先补齐 M3/M4 与任何新增分量的 valid/schema；再实现**只读的多目标响应账本 + 小型固定探针**，保持默认损失不变；随后检验响应与后续 held-out 改善的相关性；最后才决定是否启用有界控制或选择性 replay。若响应不能比现有 loss、grad norm、drift 和 M̄ 指标更早预警，或其控制收益不覆盖额外前向与调参成本，则应停止“指南针反馈”，只保留通用诊断。


<a id="sec-2.2.14.22"></a>
#### 2.2.14.22 Encoder Z 的 pad 不变性：反例、条件性证明与文本编码路径实施

> **状态（2026-12-04）**：N1 保留旧绝对位置/无 mask 路径的否定边界；E1/E1S/E2/E3/E4/E5、A1–A5 已 Lean 通过。文本编码器随后已实现 \(q\) 内容位置、key mask、SSM 状态保持 skip、有效位 pool 与全 pad 零读出，CPU 三种主干左右 pad 回归通过；文本自重建 decoder 可选使用同一 `valid`。**RoPE、跨模态 source-valid cross-attention、PSCO 内部、CUDA kernel 等价性和完整下游不变性仍未完成**，所以本节不能解释为整个模型已 pad 不变。现行行为以 [current-contract.md](current-contract.md) 为准。

**1. 比较口径。** pad 不变只能定义为：对相同内容序列 \(c=(c_0,\dots,c_{n-1})\) 的两种 pad 布局，在共同的内容序号 \(j\) 上，

\[
Z^{\mathrm{right}}_{j}=Z^{\mathrm{left}}_{j},
\qquad
P^{\mathrm{right}}=P^{\mathrm{left}},
\]

其中 \(Z_j\) 是第 \(j\) 个**有效内容槽**，\(P\) 是 pad-aware pooled 读出。pad 物理槽没有共同的内容语义，不要求它们的 \(Z_l\) 相等；不同总长度的物理位置集合也不能逐坐标比较。全 pad 是特殊空序列，应由池化的零计数分支定义，不能声称存在内容不变量。

**2. N1：当前绝对位置编码使不变性为假。** 当前输入为 \(x_l=\mathrm{embed}(\mathrm{id}_l)+p_l^{\mathrm{abs}}\)，其中 \(p_l^{\mathrm{abs}}\) 只依赖物理下标。取长度 2、内容 \(c=0\)、嵌入恒等、\(p_0=0,p_1=1\)：

- 右 pad `[c,pad]` 的内容在 \(l=0\)，输入位置值为 0；
- 左 pad `[pad,c]` 的内容在 \(l=1\)，输入位置值为 1。

Lean `absolute_position_not_padding_invariant` 直接证明二者不等。即使去掉位置编码，无 key mask 的注意力仍让内容注意 pad key/value，SSM 也会把 pad 输入和状态传入后续位置；这些路径同样不能默认满足不变性。因此“只改 M̄ 的 \(q\) 分组”不会改变 \(Z\)，也不会修复该反例。

**3. 条件性定理的算子契约。** 先把两种布局经 §2.2.14.18-Q3 的 canonical 收集变成同一内容函数 \(x,y:\mathrm{Fin}\,n\to V\)，并令所有有效位 `valid=true`。一个 `ContentSafeOp` 满足：若两组有效位相同且所有有效槽输入逐点相同，则对任意有效槽 \(j\)，

\[
\mathrm{run}(x,v_x,j)=\mathrm{run}(y,v_y,j).
\]

该契约只约束有效槽，不要求 pad 槽本身相等。以下实现可满足它，但必须逐个核验：

- **嵌入、MLP、输出 head、逐点归一化/残差**：只作用当前槽，天然满足；
- **内容位置编码 / RoPE**：坐标必须是 \(q\)，同一 \(q\) 的旋转或加性偏置相同。RoPE 在 Q/K 内作用时，也由注意力算子的这一前提承担；不能继续使用物理绝对位置；
- **注意力**：key/value mask 必须排除 pad，且查询只来自有效内容；softmax 的有效集合和权重只能由共同内容决定。仅在 pool 阶段使用 `pad_mask` 不够；
- **SSM**：pad 位必须跳过并保持扫描状态，或在每条序列边界重置；只把 pad 输入置零并不够，因为已有状态仍会传播；
- **packing**：还需要 sequence boundary / sequence id，不能让一条序列注意或扫描到另一条。

Lean `pointwiseContentSafe`、`identityContentSafe` 和 `compContentSafe` 给出逐点层与复合构造；`fold_contentSafe` 证明任意有限个内容安全层顺序复合后，所有有效槽仍一致。`scanSkipPad_filter_invalid` 另证：若扫描步在无效项上保持状态且不输出，则过滤无效项不改变有效输出序列。

**4. E3–E5：左右 pad 的直接结论。** `canonicalEmbed` 将 Q3 的 `contentAt`、嵌入和内容位置变换组合起来；`left_right_canonicalEmbed_eq` 证明左右 pad 的规范输入相同。随后：

- **E4 `left_right_encoder_z_eq`**：同一内容、同一 `positionEncode`、同一串 `ContentSafeOp` 下，左右 pad 的第 \(j\) 个有效 Encoder 输出相同；
- **E5 `left_right_pooled_eq`**：再接满足 `ContentSafePool` 的读出后，pooled 表示相同；
- **E2 `maskedMean_content_invariant`**：有效位集合相同且有效槽状态相同时，masked mean 相同；计数为 0 时两边都返回零向量。注意力池化需单独满足 `ContentSafePool`，现有 `AttnPool` 的 pad query/key mask 还需与 canonical 坐标和全 pad 行为一起核验。

**5. 从条件定理到真实实现的门禁。** 若采用“编码前 right-compaction”，可保证同一内容的左右 pad id 序列一致，从而消除绝对位置差异；但 suffix pad 对注意力/SSM 的影响仍需 mask/边界处理。若直接在原物理布局上使用 q/RoPE，则必须同时实现 key mask 与 SSM skip/reset，并统一干净、masked、target、anchor、推理和评测入口。

验收至少应包含：同一内容的左/右/混合 pad 在有效位置的 \(Z\) 逐点一致；pooled/readout 一致；全 pad 不产生 NaN 且按约定旁路；mask token 不被误判为 pad；packing 不跨序列泄漏；DDP 与 target/EMA 使用同一有效位协议。旧 checkpoint 的绝对 `pos_embed` 与 RoPE 不等价，切换属于模型结构变更，需要独立训练/验证，不能称为无损兼容。

**边界：**上述定理是有限序列的组合代数与列表扫描结论，不证明 SDPA/FlashAttention、mamba kernel、`associative_scan` 或 DDP 代码已经满足契约，也不证明训练收敛、语义质量或 pad 数变化时所有下游重建 logits 不变。解码器、JEPA 预测器和跨模态 token 网格若仍读取物理位置，也需单独审计。


<a id="sec-2.2.14.23"></a>
#### 2.2.14.23 OT 时间 t 与 DSM 噪声 σ：对偶边界、条件解耦与最小实现

> **状态（2026-12-04）**：C1 已由 `EBReg.ot_condScore_ne_gaussSmoothScore_witness` 验证；`VelocityField` 已按最小方案拆分 `time_embed` 与 `sigma_embed`，共享 block/norm/速度头/score 头不变。旧 checkpoint 的 sigma 权重从 time 复制迁移，旧优化器动量在该迁移分支重置。**这是条件语义修复，不是训练收益定理；尚未做云端长程 A/B。**

**1. 对偶的适用范围。** §2.2.9 的 `velocity_score_duality` 针对 OT 直线路径

\[
z_t=(1-t)z_0+t z_1,\qquad u=z_1-z_0,
\]

其条件 score 是 \(N(t z_1,(1-t)^2I)\) 的 score：

\[
s_{\mathrm{OT}}(z_t,t\mid z_1)=-\frac{z_t-t z_1}{(1-t)^2}.
\]

它与同一插值路径上的速度满足 \((1-t)s_{\mathrm{OT}}=t u-z_t\)。该定理没有把 \(t\) 等同于独立高斯平滑 DSM 中的原始噪声尺度 \(\sigma\)。

DSM 使用

\[
\tilde z=z+\sigma\epsilon,\qquad
s_{\mathrm{DSM}}(\tilde z,\sigma)\approx-\epsilon/\sigma,
\]

对应平滑分布 \(p_\sigma(z+\sigma\epsilon)\)，其条件均值与方差分别是数据点/分布均值和 \(\sigma^2\)。即使令 \(\sigma=1-t\)，OT 分布的均值仍是 \(t z_1\)，不是原数据均值 \(z_1\)；因此不能直接把两个标量当成同一坐标。

**2. C1 反例。** 取 \(t=1/2,z_0=0,z_1=2\)，则 \(z_t=1\)、OT 均值 \(t z_1=1\)，所以 \(s_{\mathrm{OT}}=0\)。另取 \(\sigma=1-t=1/2\)、高斯均值 \(z_1=2\)，在同一点 \(z=1\) 有

\[
s_{\mathrm{DSM}}=-\frac{1-2}{(1/2)^2}=4\ne0.
\]

Lean `ot_condScore_ne_gaussSmoothScore_witness` 固定了该反例。它否定“未经证明即可共用同一时间/噪声条件嵌入”的推断，但不否定共享主干、双头或未来学习显式坐标变换的可能性。

**3. 最小实现。** 保留同一 `VelocityField` 的 blocks、norm、`head` 和 `score_head`，仅在 `score_enabled=True` 时新增一个与 `time_embed` 同构的 `sigma_embed`：

\[
v_\theta(z_t,t,c)=H_\theta(z_t,E_t(t),c),\qquad
s_\phi(\tilde z,\sigma,c)=H_\theta(\tilde z,E_\sigma(\sigma),c).
\]

`forward` 只调用 `time_embed`，`score` 只调用 `sigma_embed`；`cond_embed` 仍共享。`score_enabled=False` 时不创建 `sigma_embed`，不增加参数。该改动不复制主干、不增加层数、不改变输出形状或损失公式。

**4. checkpoint / resume 边界。** 新 checkpoint 正常保存并恢复两组条件参数。旧 checkpoint 完全缺少 `velocity.sigma_embed.*` 时，恢复器把已加载的 `time_embed.*` 复制为 sigma 的初始值，使加载瞬间的 score 条件映射保持旧值；之后二者独立更新。只缺部分 sigma 键仍视为结构不匹配，不做静默补全。

由于参数列表中插入了新模块，旧 optimizer 的按位置状态不能保证与新参数对齐。检测到上述迁移时，主优化器与 Flow 优化器均重新初始化动量，并打印警告；模型权重、训练步数、RNG 和其他状态仍按原恢复流程处理。因此旧 resume **不是逐字连续优化轨迹**。若实验要求严格复现，应保留旧代码/checkpoint 或显式开启新训练阶段。

**5. 验证边界。** CPU 测试覆盖：score/velocity 分别只使用自己的条件嵌入、sigma 梯度进入 sigma_embed 与共享 blocks、time_embed 不接收 score 梯度、旧/新 checkpoint 恢复，以及 `use_adaln=False/True` 的 `B=1` 前后向。上述检查不证明解耦一定优于共享嵌入，也不证明 score 已收敛；收益需由固定数据、步数和损失权重的 A/B 判断。


<a id="sec-2.2.14.24"></a>
#### 2.2.14.24 严格 B=1 的输入特定通道：目标回归、参数雅可比与 score 对称噪声边界

> **状态（2026-12-05）**：DEV 候选与边界审计，**未新增或修改训练损失**。核心有限维代数、方向导数、链式法则反例、时间 hinge/差分目标及理想 delta score 的有限对称噪声结论已由 `AntiCollapse/SecondOrder/SingleSampleAnchors.lean` 验证并通过 `lake env lean`。高斯测度期望、真实多维 score 收敛、编码器/解码器非退化 Jacobian、PyTorch 梯度、训练稳定性和下游收益均未形式化或实验验证。noisy score 作为“原点确定逃逸”的用途已被否定，见 [archive §2.2.14.24-N](#sec-2.2.14.24-n)。

**1. 问题定义：可计算不等于有梯度。** 严格 \(B=1,g=1\) 时，pooled 对齐表示只有一个观测。Lean `singleton_center_eq_zero` / `singleton_covMatrix_eq_zero` 验证其居中向量与协方差恒为零；这不是“方差估计为 0 所以训练失败”的经验判断，而是 singleton 中心化的代数恒等式。token 行仍可描述同一序列内部变异，但不能冒充独立跨样本观测。

对任意逐样本损失 \(\ell(q(z),a)\)，表示梯度为

\[
\frac{\partial \ell}{\partial z}
=J_q(z)^\top\nabla_q\ell,
\qquad
\frac{\partial \ell}{\partial\theta}
=J_{z,\theta}^\top J_q(z)^\top\nabla_q\ell.
\]

因此必须分别检查：损失值是否非零、表示导数是否非零、编码器参数导数是否非零。下面的“非零”均指指定路径/坐标方向，不自动推出完整参数向量非零或更新方向正确。

**2. A1：直接输入特定目标回归的条件性下降方向。** 令 \(a_i=T(x_i)\) 为 stop-gradient 的输入特定目标，\(T\) 可以是原始输入重建目标、经验证的冻结教师，或具有稳定身份的实例原型。恒等读出的最简单形式为

\[
L_i(z)=\|z-a_i\|_2^2,\qquad
\gamma_i(t)=z+t(a_i-z).
\]

沿该路径，

\[
L_i(\gamma_i(t))=(1-t)^2\|z-a_i\|_2^2,
\qquad
\left.\frac{dL_i}{dt}\right|_{t=0}
=-2\|z-a_i\|_2^2.
\]

Lean `squaredErrorVec_towardTarget_eq`、`..._hasDerivAt` 与 `..._deriv_neg_of_ne` 验证：只要 \(z\ne a_i\)，该方向导数严格为负；`squaredError1_gradient_nonzero_of_target_ne` 给出一维坐标版非零导数。这只是**表示空间中朝 \(a_i\) 的局部下降方向**，不是实际 Adam 更新、参数空间可行方向或一步到达保证。

若使用可学习读出 \(q_\phi\)，上式中的目标误差应改为 \(q_\phi(z)-a_i\)，并需要单独的 \(J_q\) 条件；\(q_\phi\) 可能在常数 \(z\) 上拟合多个目标，不能把恒等读出的结论直接套用。`encoderSquaredError_param_gradient_nonzero` 证明一维链式法则 \(2(e(\theta)-a)e'(\theta)\)，而 `constantEncoder_param_gradient_zero` 明确给出反例：即使 \(e(\theta)=c\ne a\)，只要 \(e'(\theta)=0\)，参数梯度仍为零。

**3. A2：时间差分目标优于纯 hinge 的位置。** 对真实连续轨迹的两帧，令外部目标差分 \(A=a_1-a_0\)，定义

\[
L_{\Delta}=(z_1-z_0-A)^2.
\]

在 \(z_0=z_1=c\) 时，

\[
\partial_{z_0}L_\Delta=2A,\qquad
\partial_{z_1}L_\Delta=-2A.
\]

Lean `temporalError1_partial_derivs_at_equal` 与 `..._nonzero_of_target_change` 验证 \(A\ne0\) 时方向导数非零。相反，纯 hinge

\[
H_\tau(\Delta)=\max(0,\tau-\Delta^2),\qquad \tau>0
\]

在 \(\Delta=0\) 的邻域等于 \(\tau-\Delta^2\)，故 \(H'_\tau(0)=0\)。`timeHinge1_hasDerivAt_zero_of_pos` / `timeHinge1_deriv_at_zero` 形式化了这一点；`squaredDistance1_hasDerivAt_collapse` 给出纯平方距离的同类零导数。因此时间 hinge 可用于近塌缩区的下界保护，却不能作为精确时间常数点的唯一逃逸外力。时间差分目标只适用于真实对应帧/动作条件；无关样本不能伪造 \(A\)。

**4. S0：现行干净 score 锚的理想 delta 边界。** 现行实现实际计算的是干净 \(z\) 上的

\[
L_{\mathrm{SA}}=\|z+(1+\sigma^2)\operatorname{sg}s_\psi(z,\sigma)\|^2,
\]

且没有额外的 \(\sigma^2\) 外层权重。对均值为 \(\mu\) 的 delta 分布，理想平滑 score 为 \(s^*=- (z-\mu)/\sigma^2\)。固定评估时的 score，有

\[
\partial_z L_{\mathrm{SA}}
=\frac{2[(1+\sigma^2)\mu-z]}{\sigma^2}
\]

（一维版本由 `currentCleanMeanDeltaAnchor_hasDerivAt` 验证）。所以：

- \(\mu=0,z=0\) 时导数为零，`currentCleanScoreAnchor_at_origin_hasDerivAt_zero` 已验证；
- \(\mu\ne0\) 时可能产生共同平移，但不提供实例间区分方向，也不保证学到的 score 等于理想值；
- 外层是否乘 \(\sigma^2\) 只缩放上述非零梯度，不改变括号的零点。

**5. S1：noisy score 的有限对称噪声反例。** 对 \(\delta_\mu\) 在 \(y=z+\sigma e\) 处评估同一 stop-gradient 锚，理想 score 给出

\[
z+\sigma e+(1+\sigma^2)s^*(y,\sigma)
=\frac{(1+\sigma^2)\mu-z-\sigma e}{\sigma^2}.
\]

一维、外层 \(\sigma^2\) 版本的实际编码器导数为

\[
2[(1+\sigma^2)\mu-z-\sigma e].
\]

Lean `noisyMeanDeltaAnchor1_hasDerivAt` 验证该式。取有限噪声 \(e=\pm1\) 等权平均，平均导数为 \(2[(1+\sigma^2)\mu-z]\)，零点为 \(z=(1+\sigma^2)\mu\)，不是 \(z=\mu\)。特别在 \(\mu=z=0\) 时，单次 \(e\ne0\) 的导数为 \(-2\sigma e\ne0\)，但 \(e=\pm1\) 的平均导数严格为 0；`noisyDeltaAnchor1_gradient_nonzero_of_eps`、`..._symmetric_mean_deriv_at_zero` 与 `noisyMeanDeltaAnchor1_symmetric_mean_zero_at_scaled_mean` 固定了这些结论。

因此，noisy score 只能在**单次随机扰动**意义下打破完全对称，不能声称在期望/平均意义下保证逃离原点。也不能把重新计算 \(s^*(z+\sigma e)\) 后的总导数当成 stop-gradient 训练梯度。连续高斯期望未在 Lean 中形式化；上述有限 \(\pm1\) 反例已足以否定“任意对称噪声下平均非零”的一般主张。

**6. 候选优先级与实验门禁。**

1. 先审计现有重建、`cls_readout`、Gram/JEPA 和 score 路径在 \(B=1,g=1\)、\(z=0\) 与常数 \(z=c\) 下的**表示梯度和真实编码器参数梯度**；不要先新增复杂损失。
2. 若使用直接 \(z-a_i\) 残差，必须确认 \(a_i\) 与在线空间坐标一致、目标外部且不随当前塌缩同步变化；否则只能使用带显式 Jacobian 条件的学习式 \(q\) 版本。
3. 时间差分目标仅在真实轨迹或可靠对应关系上验证；不能以“序列内 token 很多”替代跨样本语义。
4. noisy score 不作为确定逃逸主通道；若保留实验，应明确其随机扰动职责、score 近似误差和均值抵消边界，并与输入特定锚分开归因。
5. 任何候选进入实现前，还需完成多维/实际读出的必要命题、GPU 开销评估，以及 \(B=1,g=1\)、\(g=4\)、\(B=2/4\)、变长 pad、DDP、resume、分布突变和 held-out 语义指标验证。Lean 的局部方向结论不替代这些门禁。


<a id="sec-2.2.14.25"></a>
#### 2.2.14.25 分组离差与更新响应如何进入小 batch 训练：合并、估计、梯度与目标相容性

> **状态（2026-12-05）**：本节把前述“优先增加 \(W_{\mathrm{seq}}/B_{\mathrm{seq}}\) 与更新响应账本”的建议展开为候选数学。**未修改生产损失、记忆格式或训练控制器，也未新增 Lean 证明。** 总离差分解已有 `token_within_between_decomposition` 等 Lean 资产；跨块合并、一般矩阵梯度、梯度正交性、目标可行性和响应控制边界仍是本节的解析推导，不能写成已验证定理。训练收益、语义正确性、最优权重和收敛性均未证明。与 §2.2.14.19 的关系是：那里给出信息分解与不可反推性，本节进一步回答“怎样合并、怎样归一化、梯度如何到达当前 token、何时目标互相冲突”；响应账本的基础定义见 §2.2.14.20，本节只补充更新解释与控制边界。

**1. 记号与状态：先区分 \(N,G\) 和 \(n_g\)。** 对某个模态/表示空间，令第 \(g\) 条非空序列的有效 token 为
\[
x_{gi}\in\mathbb R^d,\qquad i=1,\ldots,n_g,\qquad
G>0,\quad N=\sum_{g=1}^G n_g.
\]
空序列已剔除；\(N\) 是 token/行数，\(G\) 是非空序列数，二者都不是跨图像独立样本数的普遍有效样本量。定义
\[
\mu_g=\frac1{n_g}\sum_{i=1}^{n_g}x_{gi},\qquad
\mu=\frac1N\sum_g n_g\mu_g,
\]
以及未缩放矩阵
\[
C_g=\sum_i(x_{gi}-\mu_g)(x_{gi}-\mu_g)^\top,
\]
\[
W=\sum_g C_g,\qquad
B=\sum_g n_g(\mu_g-\mu)(\mu_g-\mu)^\top,\qquad
C=\sum_{g,i}(x_{gi}-\mu)(x_{gi}-\mu)^\top.
\]
由 \(x_{gi}-\mu=(x_{gi}-\mu_g)+(\mu_g-\mu)\) 及每组 \(\sum_i(x_{gi}-\mu_g)=0\)，交叉项逐组消失，故
\[
\boxed{C=W+B.} \tag{M25.1}
\]
这里 \(W\) 是序列内离差，\(B\) 是按 \(n_g\) 加权的序列均值组间离差。若只有 \(C,\mu,N\)，一般不能反推出 \(W,B\)。

秩界为
\[
\operatorname{rank}W\le\min(d,N-G),\qquad
\operatorname{rank}B\le\min(d,G-1),\qquad
\operatorname{rank}C\le\min(d,N-1). \tag{M25.2}
\]
其中 \(N-G=\sum_g(n_g-1)\)。因此 \(N=G\)（全部为 singleton 序列）时 \(W=0\)；\(G=1\) 时 \(B=0\)。相应归一化分母 \(q_W=N-G\)、\(q_B=G-1\) 为零时，不能计算“平均自由度”，只能返回无效/旁路，不能用 clamp 后的值伪造健康。

**2. 跨 microbatch / DDP 的精确合并以“完整序列不跨块”为前提。** 设块 \(H,K\) 含有互不重叠的序列集合，每条序列完整属于其中一块，并记 \(n_H,n_K\) 为两块 token 总数，\(\mu_H,\mu_K\) 为两块的全局 token 均值。则
\[
G=G_H+G_K,\qquad N=N_H+N_K,\qquad W=W_H+W_K, \tag{M25.3}
\]
因为每个 \(C_g\) 只属于一块，序列内中心不因加入其他序列而改变。总矩阵沿用 Chan 公式
\[
C=C_H+C_K+c_{HK}(\mu_H-\mu_K)(\mu_H-\mu_K)^\top,
\qquad c_{HK}=\frac{n_Hn_K}{n_H+n_K}. \tag{M25.4}
\]
由 \(B=C-W\) 得
\[
\boxed{B=B_H+B_K+c_{HK}(\mu_H-\mu_K)(\mu_H-\mu_K)^\top.} \tag{M25.5}
\]
注意 (M25.5) 的额外项是**块全局均值差**，不是任意两条序列的均值差；它同时包含两块内部已有多少序列均值差异的信息。\(\mu\) 按 \(n_H\mu_H+n_K\mu_K\) 加权。多块合并可递推进行，复杂度与序列数、样本数无关，始终只保存 \(d\times d\) 矩阵和标量计数。

若同一序列被截断到两个 microbatch、DDP 分片或流式块，\(W_H+W_K\) 不再等于完整 \(W\)。此时至少要为每条未完成序列保存 \((n_g,\mu_g,C_g)\)，先做组内 Chan/Pébay 合并；不能直接套用 (M25.3)。DDP 中不同 rank 持有不同完整序列时满足序列原子条件，但当前代码的 between 诊断仍是 rank-local；若未来使用全局 \(B\)，必须按 (M25.4) 合并 \(C\)，并显式 all-reduce \(W,N,G\) 或等价的组均值充分统计，不能把各 rank 的中心化 \(C\) 直接相加；同时保留本 rank 当前可微块的梯度路径。

**3. 变长文本的两种统计口径不能混用。** 上述 \(W/N\) 是 token 加权。若希望每条序列等权，需要额外状态
\[
V=\sum_g\frac{C_g}{n_g},\qquad G_2=\#\{g:n_g\ge2\}. \tag{M25.6}
\]
\(V/G\) 是序列等权的平均序列内离差；若只统计至少有两个有效 token 的序列，则使用 \(V_2/G_2\)，并只累加 \(n_g\ge2\) 的组。\(V\) 在完整序列不跨块时同样可加：\(V=V_H+V_K\)。仅凭 \(W,N,G\) 不能恢复 \(V\)，因为各 \(C_g\) 的缩放因子 \(1/n_g\) 不同。空序列不进入 \(G\)；singleton 序列是否进入分母必须由配置明确，不能有时按 \(G\)、有时按 \(G_2\)。

GPU 实现不需要逐序列 Python 循环：由 mask 得到 \(\mu_g\) 后，可构造 \(\tilde x_{gi}=(x_{gi}-\mu_g)/\sqrt{n_g}\)，则 \(V=\sum_{g,i}\tilde x_{gi}\tilde x_{gi}^\top\)，与 \(W\) 一样可归约为一次 \(O(Nd^2)\) 的矩阵乘法；\(B\) 可直接由 \(C-W\) 得到。额外的 \(\mu_g\) 为 \(O(Gd)\)，矩阵状态仍为 \(O(d^2)\)。

**4. 统计解释：\(q_W,q_B,q_C\) 的自由度分解只在独立同分布零假设下成立。** 先假设不同 token 行相互独立、同均值 \(m\)、同协方差 \(\Sigma\)，且各组的 \(n_g\) 固定。由 \(\mathbb E[C_g]=(n_g-1)\Sigma\)，立即得到
\[
\mathbb E[W]=(N-G)\Sigma. \tag{M25.7}
\]
对组均值 \(\mu_g\)，有 \(\mathbb E\mu_g=m\)、\(\operatorname{Cov}(\mu_g)=\Sigma/n_g\)。利用
\[
B=\sum_g n_g\mu_g\mu_g^\top-N\mu\mu^\top
\]
以及 \(\operatorname{Cov}(\mu)=\Sigma/N\)，可得
\[
\mathbb E[B]=(G-1)\Sigma,\qquad
\mathbb E[C]=(N-1)\Sigma. \tag{M25.8}
\]
所以在该零假设下，\(W,B,C\) 的自由度满足
\[
\boxed{N-1=(N-G)+(G-1),} \tag{M25.9}
\]
且当 \(q_W=N-G>0,q_B=G-1>0\) 时，
\[
\widehat\Sigma_W=\frac{W}{q_W},\qquad
\widehat\Sigma_B=\frac{B}{q_B},\qquad
\widehat\Sigma_C=\frac{C}{q_C},\qquad q_C=N-1
\]
都估计同一个 \(\Sigma\)，并有精确加权恒等式
\[
\widehat\Sigma_C
=\frac{q_W\widehat\Sigma_W+q_B\widehat\Sigma_B}{q_C}. \tag{M25.10}
\]
这不是说三个矩阵在有限样本中相等，也不是说 \(W,B\) 相互独立；此处只使用一阶矩，不声称 Gaussian 下的独立性或完整分布结论。

真实序列内 token 通常相关。若不同位置的联合协方差为 \(K_{g,ij}=\operatorname{Cov}(x_{gi},x_{gj})\)，则即使各位置的边际协方差都是 \(\Sigma\)，也有
\[
\mathbb E[C_g]
=n_g\Sigma-\frac1{n_g}\sum_{i,j}K_{g,ij}
=n_g(\Sigma-V_g),
\qquad
V_g=\operatorname{Cov}(\mu_g)=\frac1{n_g^2}\sum_{i,j}K_{g,ij}. \tag{M25.11}
\]
若不同序列相互独立且共享均值 \(m\)，则
\[
\mathbb E[B]=\sum_g n_gV_g-N\operatorname{Cov}(\mu). \tag{M25.12}
\]
若各序列均值 \(m_g\) 本身不同，还要加入均值差异项，\(B\) 不再只是噪声协方差估计。因此 \(W/(N-G)\) 与 \(B/(G-1)\) 的“无偏 \(\Sigma\)”解释不能用于相关 token、不同模态混合或真实语义均值差异；训练损失可以选择这些归一化，但必须把它们当作人为目标尺度，而不是普遍统计保证。

**5. 目标相容性：总体口径、无偏口径和单边下界不能混写。** 现行 token/align 谱损失主要使用总体口径 \(\breve\Sigma_C=C/N\)。对应地可定义
\[
\breve\Sigma_W=\frac WN,\qquad
\breve\Sigma_B=\frac BN,
\]
并保持 \(\breve\Sigma_C=\breve\Sigma_W+\breve\Sigma_B\)。在 iid 零假设下，
\[
\mathbb E\breve\Sigma_W=\frac{N-G}{N}\Sigma,\quad
\mathbb E\breve\Sigma_B=\frac{G-1}{N}\Sigma,\quad
\mathbb E\breve\Sigma_C=\frac{N-1}{N}\Sigma. \tag{M25.13}
\]
所以若同时要求 \(\breve\Sigma_W=I\)、\(\breve\Sigma_B=I\)、\(\breve\Sigma_C=I\)，三者一般不相容：前两者意味着 \(\breve\Sigma_C=2I\)。也不能把 \(B/G\)、\(B/(G-1)\) 与 \(B/N\) 当成同一个目标。现行 `token_between` 使用 \(B/G\) 并在等长 \(n_g=L=N/G\) 时把目标 \(I\) 解释为 \(\operatorname{Cov}(\mu_g)=I/L\)；这与 \(\widehat\Sigma_B=B/(G-1)\) 估计共同 token 协方差不是同一个目标。

若采用无偏口径，则 \(q_W\widehat\Sigma_W=W\)、\(q_B\widehat\Sigma_B=B\)，所以 \(\widehat\Sigma_W=\widehat\Sigma_B=I\) 会推出 \(\widehat\Sigma_C=I\)；第三个等式目标在零集上冗余，但三项远离零点时的梯度权重仍可不同。即便如此，\(\widehat\Sigma_W=I_d\) 要求 \(q_W\ge d\)，\(\widehat\Sigma_B=I_d\) 要求 \(q_B\ge d\)。当 \(q_W<d\) 或 \(q_B<d\) 时，完整各向同性目标不可达，应使用显式无效状态、秩自适应目标或单边下界，而不是把结构性正损失全部解释为训练失败。

若只施加“不低于”的单边谱下界
\[
W\succeq q_W\tau_W^2I,\qquad B\succeq q_B\tau_B^2I,
\]
并同时要求总体总谱损失的零点 \(C=NI\)，则一个必要的相容条件是
\[
q_W\tau_W^2+q_B\tau_B^2\le N, \tag{M25.14}
\]
且两个矩阵下界若要求满秩，仍分别需要 \(q_W,q_B\ge d\)。当 \(\tau_W=\tau_B=1\) 时，(M25.14) 左侧为 \(N-1\)，标量尺度上尚有余量，但 \(W=q_WI,B=q_BI\) 的精确组合只给 \(C=(N-1)I\)，并不是 \(C=NI\)。因此单边 hinge 可以作为“最低保护”，不能声称它与总 gauss 的逐点零集完全相同。

**6. 当前块梯度：\(W/B\) 解耦的是两种离差的权重，不是扩展当前样本张成空间。** 设可微标量损失为 \(\ell(W,B)\)，取对称矩阵
\[
A_W=\frac{\partial\ell}{\partial W},\qquad
A_B=\frac{\partial\ell}{\partial B},
\]
并用 \(d\ell=\operatorname{tr}(A_W\,dW)+\operatorname{tr}(A_B\,dB)\) 表示微分。历史块 detach，\(A_W,A_B\) 仍可依赖完整合并矩阵，但对当前输入视为经由当前 \(W/B\) 的完整导数矩阵。对属于当前可微序列 \(g\) 的 \(x_{gi}\)，有
\[
\boxed{
\frac{\partial\ell}{\partial x_{gi}}
=2A_W(x_{gi}-\mu_g)+2A_B(\mu_g-\mu).
} \tag{M25.15}
\]
推导如下：对 \(W\)，
\[
d\,\operatorname{tr}(A_WC_g)
=2\sum_i(x_{gi}-\mu_g)^\top A_W(dx_{gi}-d\mu_g),
\]
而 \(\sum_i(x_{gi}-\mu_g)=0\)，故含 \(d\mu_g\) 的项消失。对 \(B\)，令 \(y_g=\mu_g-\mu\)，则
\[
d\,\operatorname{tr}(A_BB)
=2\sum_g n_gy_g^\top A_B(d\mu_g-d\mu).
\]
又因 \(\sum_g n_gy_g=0\)，含全局 \(d\mu\) 的项消失；对当前组代入 \(d\mu_g=n_g^{-1}\sum_{i\in g}dx_{gi}\)，得到 (M25.15) 的第二项。

记两个表示梯度分量为
\[
u_{gi}=2A_W(x_{gi}-\mu_g),\qquad
v_{gi}=2A_B(\mu_g-\mu).
\]
则对每个 \(g\)，\(\sum_i u_{gi}=0\)，而 \(v_{gi}\) 对组内所有 token 相同，因此
\[
\sum_{g,i}u_{gi}^\top v_{gi}=0. \tag{M25.16}
\]
这是当前 token 欧氏空间中的**组内—组均值梯度正交性**，不是编码器参数空间中的正交性。经过共享 Jacobian 后，
\[
\nabla_\theta\ell
=\sum_{g,i}J_{x_{gi},\theta}^\top(u_{gi}+v_{gi}), \tag{M25.17}
\]
不同 token 的参数梯度可能同向、反向或抵消，不能由 (M25.16) 推出参数更新无冲突。

若只有总矩阵损失 \(\ell=f(C)\)，则 \(A_W=A_B=A_C=f'(C)\)，且
\[
\frac{\partial\ell}{\partial x_{gi}}
=2A_C(x_{gi}-\mu)
=2A_C(x_{gi}-\mu_g)+2A_C(\mu_g-\mu). \tag{M25.18}
\]
所以总 \(C\) 梯度本来就同时含组内与组均值两部分；新增 \(W/B\) 的真正价值是允许不同的 \(A_W,A_B\)、阈值和支持量，**不是恢复当前块之外的方向，也不保证新的参数梯度非零**。当前残差为零时，历史矩阵再满秩也无法绕过该因子。

由此可直接得到四个边界：

- 全体 \(x_{gi}=c\) 时，\(x_{gi}-\mu_g=0\) 且 \(\mu_g-\mu=0\)，两类梯度都为零；精确常数塌缩点不能只靠二阶 \(W/B\) 损失逃逸。
- 若各组内部恒定但 \(\mu_g\) 不同，则 \(u=0\)，只剩组均值项；若所有 \(\mu_g=\mu\) 但组内有变化，则 \(v=0\)，只剩组内项。
- 当前序列 singleton 时 \(x_{gi}-\mu_g=0\)，仍可能有组均值项；\(G=1\) 时 \(\mu_g=\mu\)，组均值项为零。
- 严格 \(B=1,g=1\) 且只有一条序列时，\(B=0\)、\(\mu_g=\mu\)，故只剩序列内项；align/pooled 空间若也只有一个样本，则 \(N=G=1\)，连 \(W\) 的平均自由度都为零。

对 gauss 型具体损失，若 \(q>0\)、\(\Sigma=W/q\) 或 \(B/q\)，且
\[
\ell=\frac1d\|\Sigma-I\|_F^2,
\]
则相应
\[
A_W=\frac{2}{dq_W}(\Sigma_W-I),\qquad
A_B=\frac{2}{dq_B}(\Sigma_B-I), \tag{M25.19}
\]
代入 (M25.15) 即可得到显式梯度。秩自适应或 hinge 只需替换 \(A_W,A_B\)，但在不可达零空间、零迹或阈值折点处必须单独检查次梯度和数值 epsilon。

**7. EMA 与 resume 不能沿用“精确有限样本无偏”解释。** window 可按 (M25.3)–(M25.5) 精确合并；EMA 若对旧块和新块分别施加 \(w_H=1-\alpha,w_K=\alpha\)，可定义
\[
W_\alpha=w_HW_H+\alpha W_K,\qquad
C_\alpha=\operatorname{EMAChan}(C_H,C_K;\alpha),\qquad
B_\alpha=C_\alpha-W_\alpha. \tag{M25.20}
\]
这是指数遗忘摘要，不是某个真实有限样本集的未缩放 Gram。即使同时维护 \(G_\alpha=w_HG_H+\alpha G_K\)、\(N_\alpha=w_HN_H+\alpha N_K\)，\(N_\alpha-G_\alpha\) 也只是分数有效计数，不能直接代入 (M25.7)–(M25.10) 宣称无偏。第一阶段建议只把跨 step EMA 的 \(W/B\) 用于诊断；若以后参与损失，必须另给目标尺度、陈旧表示混合和恢复语义。

旧 checkpoint 只有 \(C\)，不能恢复 \(W,B,V,G_2\)。实现时需要新的 schema/version、每个非空槽的完整度和严格恢复校验；不能把缺失的 \(W\) 补零后称为“序列内已确认塌缩”。模型结构或表示映射变化后，旧 EMA 与当前块也不是同一分布。

**8. 更新响应记忆：记录的是实际更新效果，不是另一份表征矩。** 固定小型探针 \(\mathcal P\)、mask 种子、目标网络/教师口径和非课程权重，在 optimizer step 前后以 `no_grad` 计算
\[
r_{k,t}=\ell_k(\theta_{t+1};\mathcal P)-\ell_k(\theta_t;\mathcal P). \tag{M25.21}
\]
\(r_{k,t}<0\) 表示该目标在探针上实际下降。若目标编码器也随 EMA 改变，必须固定比较时的目标快照，或把目标漂移单独记录；否则 \(r\) 同时包含在线参数更新和目标网络变化。

对可微目标，令实际参数更新 \(u_t=\theta_{t+1}-\theta_t\)，则局部一阶关系为
\[
r_{k,t}=g_{k,t}^\top u_t+o(\|u_t\|),\qquad
g_{k,t}=\nabla_\theta\ell_k(\theta_t). \tag{M25.22}
\]
若仅为分析而假设 \(u_t=-\eta\sum_jw_jg_{j,t}\)，则
\[
g_{k,t}^\top u_t
=-\eta w_k\|g_{k,t}\|^2
-\eta\sum_{j\ne k}w_jg_{k,t}^\top g_{j,t}. \tag{M25.23}
\]
第一项非正，第二项是目标间梯度冲突/协同的来源；Adam/Adafactor 的实际更新不满足这个简单形式，因此不能由 \(r_{k,t}>0\) 或 loss 上升反推出 \(g_k^\top u>0\)，也不能由 \(r<0\) 推出泛化改善。旧梯度 EMA 不是 (M25.22) 中当前 \(g_{k,t}\)，不应直接当作当前更新方向。

若探针由 \(G\) 条近似独立序列组成，可保存每条序列的更新前后差值并计算配对标准误 \(s_\Delta/\sqrt G\)；若只有聚合标量或序列在时间上强相关，则跨 step 的重复 \(r_t\) 不是独立样本，不能用 token 数 \(N\) 代替 \(G\) 构造置信区间。响应 EMA \(\bar r_{k,t}=(1-\beta)\bar r_{k,t-1}+\beta r_{k,t}\) 的有效时间窗约为 \(1/\beta\) 个 optimizer step，也不是独立序列数。

若以后使用控制器，可允许的形式只是有界、一步滞后的反馈，例如
\[
w_{k,t+1}=\operatorname{clip}(w_{k,t}+\Delta_{k,t},w_{k,\min},w_{k,\max}),
\qquad |\Delta_{k,t}|\le\delta_w, \tag{M25.24}
\]
其中 \(\Delta_{k,t}\) 只能使用上一 step 或更早、支持量充分且版本匹配的响应。反塌缩项若需保持 M5 的正权重前提，应令 \(w_{k,\min}>0\)。还需死区、连续多窗确认、探针过期/NaN/版本不匹配时回退固定权重。(M25.24) 只保证权重有界和变化率受限，**不保证损失下降、目标冲突消解或持续学习收敛**。

**9. 可证伪的最小实验与 Lean 门禁。** 两个有限 witness 足以说明 \(W/B\) 的信息增益，但不足以说明它们应当成为语义目标：

1. \(G=2\)、每条序列有 \(L\) 个 token，序列内全部恒定，取值分别为 \(-1,+1\)。则 \(N=2L,W=0,B=C=2L\)，故 \(C/N=1\) 而 \(W=0\)。这是“全局/组间有变化、序列内无变化”的代数 witness。
2. 两条序列均值都为 0，但每条内部有 \(\pm1\) 变化。则 \(B=0,W=C=N\)，故 \(C/N=1\) 而 \(B=0\)。这是“组内有变化、序列均值无分离”的 witness。

它们只证明 \(C\) 不能区分这些结构，不证明所有序列都应具有相同均值、各向同性谱或最大组间分离。进入实现前的必要命题应包括：(i) 不相交完整序列的 \(W/B\) 合并；(ii) (M25.2) 的秩界；(iii) (M25.15)–(M25.18) 的矩阵微分、组内—组均值正交及常数点零梯度；(iv) 不同归一化下的目标相容/不可达条件。(M25.7)–(M25.12) 若需要概率论严格形式化，应另按实际独立性假设处理，不能冒充现有 Lean 已覆盖。响应部分可先对二次目标精确验证 \(r=g^\top u+\tfrac12u^\top Hu\)，一般光滑目标只保留 (M25.22) 的局部解析边界。

推荐顺序是：**先只读保存 \(W,B,V,G,G_2,N\) 和当前块/历史块分离的证据，同时记录更新响应；确认失败确实位于哪个分量后，再选择一个有界的 \(W\) 或 \(B\) 辅助目标。** 若新项只是 \(C\) 的线性函数，或在目标失败状态下 \(A_Wx_c\)、\(A_By_g\) 与现有梯度相比没有可测的有效增益，就不增加记忆/损失。验收必须覆盖 \(B=1,g=1\)、\(B=1,g=4\)、\(B=2/4\)、变长 pad、DDP、resume、分布突变和 held-out 语义指标；不能只以 \(W/B\) 上升或总 loss 下降判定成功。三档实现应复用同一矩阵算子和配置，CPU tiny 走相同数学，GPU 保持 fp32 累加、一次 matmul 和可选 SDPA/编译路径，不引入 \(N\times N\) 核矩阵或逐序列串行循环作为默认路径。


<a id="math-L2579"></a>
<a id="sec-2.2.15"></a>
#### 2.2.15 盲区审计：slow-feature collapse 与时间维条件信息塌缩（借鉴 H-JEPA 附录 L / Sobal 2022）

**（Lean 形式化：`AntiCollapse/Temporal/TimeRepulsion.lean`，全部无 sorry / 无新增公理；与 §1.0 对照表一致。本节是**审计 + 推导 + 候选方向**，不含任何代码改动；落地前须通过本节门禁，否定即按 AGENTS.md 规则 3 停止。）**


<a id="math-L2583"></a>
<a id="sec-2.2.15.1"></a>
##### 2.2.15.1 问题来源：H-JEPA 揭示的 JEPA 固有归纳偏置

H-JEPA（[arXiv:2610.06805](https://arxiv.org/abs/2610.06805)，LeCun 团队 2026）附录 L 与 Sobal et al.（[arXiv:2211.10831](https://arxiv.org/abs/2211.10831)，2022）指出一个 JEPA 预测目标的**固有归纳偏置**：预测损失 $\|f(z_t,a_t)-z_{t+1}\|^2$ 天然奖励「最可预测」的特征，而「可预测」等价于「跨时间最慢变」。当数据中最慢的特征是**固定背景噪声**（跨时间不变、跨 episode 独立重采样）时，存在一个使预测损失与所有边缘正则**同时归零**的平凡解：

- 编码器直接复制固定噪声：$g_\phi(o_t)=s\sim\mathcal N(0,\sigma^2 I)$，故 $z_t=z_{t+1}=s$；
- 前向模型收敛到恒等：$f_\theta(s,a)=s$。

此时预测损失 $=\|s-s\|^2=0$，方差损失 $=0$（$\sigma$ 足够大时 $\mathrm{Var}=\sigma^2>\gamma$），协方差损失 $=0$（噪声跨 episode 独立），总损失 $=0$——**但 $Z$ 完全不携带任务信息**（只编码了背景噪声，移动目标的位置已丢失）。这就是 **slow-feature collapse**：表征塌缩到最慢（最易预测）的固定特征。


<a id="math-L2592"></a>
<a id="sec-2.2.15.2"></a>
##### 2.2.15.2 盲区精确定位：现有体系全部作用在边缘统计

把 §2.2.10–§2.2.14 的全部反塌缩机制按「约束什么」审计：

| 机制（出处） | 约束对象 | 是否约束时间维条件 $p(Z_{t+1}\mid Z_t,a_t)$ |
|---|---|---|
| var / gauss / cov / Bures / log-det（§2.2.4 / §2.2.9） | 边缘协方差 $C$ 的谱 | ❌ 否 |
| 谱势族 / GSP（§2.2.10 / §2.2.11） | 单对称矩阵谱 → 目标集 | ❌ 否 |
| 核 MMD / 均匀性 / score 匹配（§2.2.9 / §2.2.12） | 边缘分布形状 $p(Z)$ | ❌ 否（边缘核均值由边缘多重集决定） |
| 核谱势族（§2.2.13） | 中心化核 Gram $K_c^k$ 的谱 | ❌ 否（$K_c$ 由边缘多重集决定） |
| 跨样本锚点 / Gram-anchor（§2.2.8） | 学生 vs 冻结参考的**跨样本**距离 | ❌ 否（跨样本，非单样本时间维） |
| 累积记忆 $\bar M$（§2.2.14） | 跨 step 的**边缘**统计估计（$\mu,C$） | ❌ 否（估计的仍是边缘量） |

**结论**：现有体系的每一条机制都只约束**边缘** $p(Z)$ 或某个由边缘样本决定的矩阵的谱，**没有一条直接约束单样本沿时间的条件依赖 $Z_{t+1}\mid Z_t$**。slow-feature collapse 恰是条件层面的退化——$Z_{t+1}$ 与动作/历史无关（$Z_{t+1}=Z_t$），但边缘 $p(Z)$ 完全健康。因此**仅靠现有边缘正则，无论怎么调权、升级到全分布（核），都无法排除它**。这不是调参问题，是体系覆盖的盲区。

> 与项目实测现象的关联：项目记忆记录的「$h$ 空间读出塌缩：编码器学到位置共模、$z.\mathrm{mean}$ 抹平跨样本差异」「align 投影 $\sigma$ 被 align 拉力锁死在低位」，部分符合 slow-feature collapse 的画像——模型选了最易预测的慢方向（位置共模 / 固定背景），丢失跨样本与动态信息；而 gauss 在 $\sigma\to0$ 处梯度消失（`totalLoss_deriv_at_collapse`，已 Lean 验证）使边缘逃逸推不动。现有修复（readout 前移、token IPR、score_anchor、累积记忆）缓解了**边缘**塌缩，但未显式防御**时间维条件**退化。


<a id="math-L2609"></a>
<a id="sec-2.2.15.3"></a>
##### 2.2.15.3 可判定代理：时间退化（time degeneracy）

直接证明「时间退化 ⇒ $I(Z;Y)=0$」需测度论（互信息定义，同 §1.0 的证明边界 口径），本仓库 Lean 不覆盖。采用**纯代数可机器检验的代理**：

**定义**。一个时序表征 batch $Z=\{z^{(i)}_t\}$（$n$ 样本、$T$ 帧）是**时间退化**（time-degenerate）当且仅当

$$\Delta(Z):=\sum_{i=1}^n\sum_{t=1}^{T-1}\|z^{(i)}_{t+1}-z^{(i)}_t\|^2=0\quad\iff\quad\forall i,t,\ z^{(i)}_{t+1}=z^{(i)}_t.$$

若 $Z$ 时间退化，则每个样本的表征沿时间恒定 ⇒ 不可能编码任何随时间 / 动作变化的信息 ⇒ 是 slow-feature collapse 的代数核心。这把「条件信息丢失」归约为「帧间差分平方和为零」，纯 $\mathbb R$ 代数可判定（`TimeRepulsion.roughness_eq_zero_iff_const`，$d$ 维向量版；标量版见 `roughness_d1_eq_scRoughness`）。


<a id="math-L2619"></a>
<a id="sec-2.2.15.4"></a>
##### 2.2.15.4 定理 SFC-1：边缘正则无法区分时间退化（有限 witness，已 Lean 验证）

下面两个等价 witness 都已在 `TimeRepulsion` 中形式化（纯 $\mathbb R$ 代数，无测度论）：

**Witness A（单序列时间重排，`witness_same_marginal_diff_roughness`）**。取标量序列（$d=1$）、$T=3$：

- $\mathrm{witA}=[0,1,0]$，$\mathrm{witB}=[0,0,1]$；
- 边缘多重集 $\{0,1,0\}=\{0,0,1\}$（顺序无关，`multiset_perm_eq`）⇒ **任何仅依赖边缘多重集的损失**（均值、任意阶矩、协方差谱、GSP、核 MMD、核谱势）在二者上取值相同；
- 但时间差分能量（`scRoughness`）不同：$\Delta(\mathrm{witA})=2$，$\Delta(\mathrm{witB})=1$（`witA_roughness` / `witB_roughness`）。

**Witness B（批量盲区分离，`cross_sample_blind_spot`，更强、直接对应项目实测 regime）**。取 $B=2$ 样本、每条样本时间上恒定（分别取常数 $0$ 与 $1$）：

- 交叉样本边际方差 $=0.25>0$（`colSamples_cross_var_pos`）⇒ 说明交叉样本维度有变异，**可能避免“所有输出完全相同”的常数检测，但并不意味着目标为 1 的 gauss/cov 已零损失或健康**；
- 但每条样本的 `scRoughness` $=0$（`colSamples_each_roughness_zero`）⇒ **样本内时间维完全塌缩**，边缘正则未检出。

> 直观的等价构造（不改变结论）：$n=2$ 样本、$T=2$ 帧，退化 batch $X_c=\{(a,a),(b,b)\}$ 与健康 batch $X_h=\{(a,b),(b,a)\}$ 的边缘多重集均为 $\{a,a,b,b\}$，但 $\Delta(X_c)=0$、$\Delta(X_h)=2(a-b)^2>0$。这是 Witness A 的批量改写，代数等价。

**推论**：仅靠边缘正则的反塌缩体系，在「时间退化」与「时间非退化」的 batch 上可给出完全相同的边缘损失 ⇒ 无法排除时间退化 ⇒ **无法防御 slow-feature collapse**。这是现有体系的真实盲区，升级到全分布（核）也不闭合——因为核机制作用在**边缘**多重集上，而退化/非退化 batch 的边缘多重集可以相同（Witness A）。

> 这个 witness 与 §2.2.12/§2.2.13 的 witness 形成**互补三联**：§2.2.12 证「二阶不可区分但核 MMD 可区分」（阶数轴），§2.2.13 证「二阶谱不可区分但核谱可区分」（谱轴），本节证「**边缘（含核）不可区分但时间维可区分**」（条件轴）——三者分别精确刻画现有体系在阶数、谱、条件三个正交轴上的边界。


<a id="math-L2640"></a>
<a id="sec-2.2.15.5"></a>
##### 2.2.15.5 定理 SFC-2：time repulsion 是正交于边缘的有效 barrier

**定义**（帧间差分能量，对 $d$ 维向量取范数平方，标量即平方）：

$$\mathcal L_{\text{repel}}(Z):=\frac{1}{n(T-1)}\sum_{i=1}^n\sum_{t=1}^{T-1}\|z^{(i)}_{t+1}-z^{(i)}_t\|^2.$$

**性质**（纯 $\mathbb R$ 代数，已 Lean 验证）：

1. **非负**：$\mathcal L_{\text{repel}}(Z)\ge 0$（`TimeRepulsion.roughness_nonneg`）。
2. **零集刻画**：$\mathcal L_{\text{repel}}(Z)=0\iff Z$ 时间退化（$\forall t,\ z_{t+1}=z_t$）——非负项和为零 ⟹ 每项为零（`TimeRepulsion.roughness_eq_zero_iff_const`）。
3. **区分边缘不可区分的 witness**：Witness A/B 上 $\mathcal L_{\text{repel}}$ 取不同值 ⇒ **time repulsion 能检出边缘体系漏掉的退化**（`TimeRepulsion.witness_same_marginal_diff_roughness` / `cross_sample_blind_spot`）。
4. **屏障方向**：作为损失项加入总损失、权重 $\lambda<0$ 时，含时变的表征严格优于时间常数（塌缩）表征（`TimeRepulsion.barrier_prefers_variation`）。
5. **小 batch 友善**：批量 $\mathcal L_{\text{repel}}$ 按序列分解，塌缩 floor 不随 batch 缩小（区别于 gauss/cov 的批协方差秩亏），`TimeRepulsion.batchRoughness_zero_iff`。


<a id="math-L2654"></a>
<a id="sec-2.2.15.6"></a>
##### 2.2.15.6 但：纯 time repulsion 不能作「健康 = 0」目标，须用 hinge 下界

健康解 $X_h$ 的 $\mathcal L_{\text{repel}}>0$。若把它当作要最小化到 0 的损失，会与 §3.13 的**慢特征保护**冲突：慢特征（大特征值 $a_s\to1$）跨时间变化缓慢 ⇒ 帧间差分小 ⇒ 被惩罚。

正确形式是 **hinge 下界**（只惩罚帧间差分**过小**，不惩罚正常慢变）：

$$\mathcal L_{\text{repel}}^{\text{hinge}}(Z):=\frac{1}{n(T-1)}\sum_{i,t}\max\!\big(0,\ \tau-\|z^{(i)}_{t+1}-z^{(i)}_t\|^2\big),\qquad \tau>0.$$

**性质**（已 Lean 验证）：

- 时间退化（$\|\Delta z\|^2=0<\tau$）⇒ 未归一化的 $\sum_{t=1}^{T}\max(0,\tau-\|\Delta z_t\|^2)=T\tau>0$（`hingeRoughness_pos_when_const`，Lean 的 `T` 是差分步数）；若采用式 (2.2.15) 的 $1/[n(T-1)]$ 批量平均且 $n=1$，则值为 $\tau$，不是 $T\tau$；一般再除以 $n$。两种归一化都保持严格正，但数值 floor 不可混用；
- 健康慢变（$\forall t,\ \|\Delta z_t\|^2\ge\tau$）⇒ 每帧贡献 $0$ ⇒ $\mathcal L_{\text{repel}}^{\text{hinge}}=0$（**不惩罚**，与慢特征保护兼容，`TimeRepulsion.hingeRoughness_zero_above_threshold`）；
- 非负、连续（$\max(0,\cdot)$ 连续）⇒ 保持 §2.6 的 $Z$ 连续性契约，不引入量化瓶颈（`TimeRepulsion.hingeRoughness_nonneg` / `hingeRoughnessFinD_continuous`）。


<a id="math-L2668"></a>
<a id="sec-2.2.15.7"></a>
##### 2.2.15.7 与慢特征保护（§3.13）的兼容性：正交的两个轴

这是落地前必须厘清的关键张力，结论是**兼容**：

- §3.13 慢特征保护作用在**谱维度**：抬升大特征值 $a_s$ 的留存（`slow_retention_lifted`），让慢特征不被收缩湮灭；
- time repulsion hinge 作用在**时间维**：给帧间差分设下界 $\tau$，只排除完全退化 $\Delta z=0$。

二者不冲突：慢特征跨时间变化缓慢但**非退化**（$\|\Delta z\|^2\ge\tau$）时 hinge 不激活；只有 $Z_{t+1}=Z_t$（信息完全不随时间流动）才触发。谱夹层下界 $\delta$（§3.7.3，`sandwich_strictly_stronger_than_rho_lt_one`）保证单步收缩不湮灭信息（$a\ge\delta>0$），与时间维下界 $\tau$ 是**不同轴**的约束：$\delta$ 管「单步映射不把信息打没」，$\tau$ 管「表征沿时间不冻结」。


<a id="math-L2677"></a>
<a id="sec-2.2.15.8"></a>
##### 2.2.15.8 与跨模态对齐的关系：项目已有「广义逆动力学」barrier

项目是无监督多模态，没有显式动作标签。但**跨模态对齐损失本身已部分扮演逆动力学 barrier**：从图像 $z$ 预测文本 token（或反之）强制 $z$ 携带与另一模态相关的信息——固定背景噪声预测不出文本，故对齐信号强时已部分防御 slow-feature collapse。但它的局限：

1. 对齐是**跨样本**约束，不直接约束**单样本的时间维变异**——若所有样本都塌缩到同一固定噪声，对齐损失仍可能低（样本间对齐但信息丢失）；
2. 当某模态的动态信号弱（短文本、静态图像），对齐 barrier 不足——与项目观察到的「文本模态塌缩远重于图像」吻合。

因此 time repulsion hinge 是与对齐**正交的补充**，不替代对齐；二者叠加覆盖「跨样本信息」与「单样本时间信息」两个方向。


<a id="math-L2686"></a>
<a id="sec-2.2.15.9"></a>
##### 2.2.15.9 诚实边界

1. **Lean 覆盖**：只证了**区分方向**的代数核心——「边缘多重集相同 ⇒ 边缘损失不可区分；时间差分不同 ⇒ time repulsion 可区分」。「时间退化 ⇒ $I(Z;Y)=0$」的信息论完备方向需测度论（互信息 / 条件互信息的连续定义），与 §1.0 的证明边界 同口径，**以 prose 记录，不夸大为已形式化**。
2. **落地风险未验证**：hinge 的最优 $\tau$、与预测损失 / 对齐损失的权重平衡、是否引入新的训练不稳定（如把帧间噪声放大），需实验验证（同 §2.2.11/§2.2.12 的边界声明）。本节只确立「它是现有体系盲区的有效数学 barrier」，不宣称「落地必改善」。
3. **不替代边缘正则**：time repulsion 防御的是**正交盲区**（时间维条件退化），边缘正则继续防御边缘塌缩（常数 / 低秩 / 模态）。二者必须叠加，单独使用任一方都有盲区。


<a id="math-L2692"></a>
<a id="sec-2.2.15.10"></a>
##### 2.2.15.10 落地门禁（按 AGENTS.md 规则 3，缺一不可）

在任何代码实现前，必须：

| 步骤 | 内容 | 状态 |
|---|---|---|
| 1 | math.md 推导完成（本节） | ✅ |
| 2 | Lean 形式化验证 SFC-1（边缘不可区分）/ SFC-2（repel 区分）/ hinge 性质，无 sorry，`lake build` 通过 | ✅（`AntiCollapse/Temporal/TimeRepulsion.lean`，hinge 部分为本次新增） |
| 3 | 实验验证：hinge 在小 batch 下不引入不稳定、表征信息含量（探针 / 下游任务）改善 | ⏳ 未做；否定即停止，不得落地 |
| 4 | 与现有课程门控（§3.4.2 四阶段）的兼容性：S1（先写 / 建 Z）阶段是否应关闭 repel hinge（避免在建 Z 期惩罚必要的慢启动） | ⏳ 待设计，参照 score_anchor 的「全程开启 + 冷启动小非零初始化」策略（score 头 $\mathcal N(0,0.02^2)$ 初始化 + `score_anchor_start` 默认 0.0 与课程解耦） |


<a id="sec-2.2.16"></a>
#### 2.2.16 非对称多模态共享 Z：跨模态读取、条件一致性与解码边界

> **状态（2026-12-04）**：本节收纳 Architecture 第一阶段中尚未在其他数学章节集中记录的工作包推导与可证明边界，属于混合 / DEV 内容，不是当前实现契约。文本编码的位置、mask、SSM 与池化见 [§2.2.14.22](#sec-2.2.14.22)；有效目标损失与 microbatch/DDP 口径见 [current-contract.md](current-contract.md) 和 `MaskedJepaLoss.lean`；当前预测器模块状态以 [current-contract.md](current-contract.md) 与源码为准。

**1. 共享 Z-JEPA 的梯度边界。** 若图文共用逐位置预测器 \(P_\theta\)，两模态风险为 \(\bar\ell_I(\theta)\)、\(\bar\ell_T(\theta)\)，则

\[
\mathcal L_{\mathrm{JEPA}}=\alpha_I\bar\ell_I+\alpha_T\bar\ell_T,
\qquad
\nabla_\theta\mathcal L
=\alpha_I\nabla_\theta\bar\ell_I+\alpha_T\nabla_\theta\bar\ell_T.
\]

这只证明两条路径的梯度在同一组参数上相加，不证明梯度方向一致、正迁移或更快收敛；负迁移是实验问题。参数平均一般也不等于函数平均，因此不能用“对两个旧预测器参数取平均”声称保持任一旧路径。第一阶段是否迁移旧参数属于 checkpoint 策略，不是上述代数结论。

**2. 目标查询读取与无干净答案泄漏。** 对目标查询 \(Q\)、源表示 \(Z_s\) 和源有效位 \(v^Z\)，跨模态读取定义为

\[
H=\operatorname{CrossAttn}(Q,K=W_KZ_s,V=W_VZ_s;v^Z),
\qquad \hat X_t=D_t(H).
\]

目标长度 \(L_q\) 与源长度 \(L_s\) 独立，source mask 必须排除 pad；不通过数组下标建立图文位置对应。

对图像到文本条件 CE 的目标位置集合 \(Y\)，无干净答案泄漏要求：

\[
t_j\notin\operatorname{Dep}(q_j),\qquad j\in Y,
\]

且不存在 \(E_T(T)\to Z_T^{\mathrm{clean}}\to q_j\) 或解码器其他输入的干净全文旁路。允许的依赖包括图像 \(Z_I\)、已替换为 mask 的目标位置、其他可见文本、位置和当前生成状态。

一个更强的运行时不变量是：若两个 batch 只改变标签 \(t_j\)，而 mask 后的模型输入、图像和其他上下文完全相同，则条件分支在 \(j\) 处的 logits 不变。随机损坏方案只应在原 token 确实被替换的位置计算这种条件 CE；未替换位置不能冒充无泄漏目标。该性质主要通过计算图审计与扰动测试验证，不需要把完整 PyTorch 图形式化为 Lean 定理。

**3. 条件 Flow 的目标与条件映射。** 沿用直线概率路径：

\[
z_t=(1-t)z_0+tz_1,\qquad u_t=z_1-z_0,
\]

并回归 \(v_\theta(z_t,t,c)\)。给定 \(z_t,t,c\)，平方速度损失满足

\[
\mathbb E\|v_\theta-u_t\|^2
=\mathbb E\|v_\theta-m\|^2+\mathbb E\|m-u_t\|^2,
\qquad m=\mathbb E[u_t\mid z_t,t,c].
\]

因此总体最优速度是条件均值；这不是有限模型收敛或图像质量定理。

若 \(c\) 或 \(z_1\) 来自编码器，必须明确 stop-gradient、冻结与 EMA 状态。训练和推理还必须使用同一条件映射：若使用 online 条件，Flow 阶段应冻结同一 online 编码器并在推理保留该路径；若使用 EMA target，则推理必须保留 target 编码器。相同权重但预处理、tokenization、valid mask 或 eval/train 行为不同，也不构成一致条件。

**4. 端点可解码性不是 Flow 损失的推论。** 即使速度回归和数值积分完全符合设计，采样端点 \(\hat z_1\) 仍可能偏离编码目标 \(z_1\)。若解码器对连续 latent 为 \(L_D\)-Lipschitz，则

\[
\|D_m(\hat z_1)-D_m(z_1)\|
\le L_D\|\hat z_1-z_1\|.
\]

该界不覆盖离散 token 的 logits 决策边界，也不证明采样端点位于解码器训练见过的编码分布内。若新增采样端点解码损失，必须单独定义目标分布、是否对速度场 stop-gradient，以及它是合理生成还是原样本重建；不能无条件对任意采样端点继续使用原配对样本的精确 MSE/CE。

**5. Z 轨迹、跨模态与输出变化是三个正交分类轴。** 对固定 \(z\)，必须区分 \(\mathcal T(z)\ne z\) 与 \(D_m(\mathcal T(z))\ne D_m(z)\)。取线性解码器 \(D(z_1,z_2)=z_1\)、\(z=(0,0)\)、\(\delta=(0,1)\)、\(\mathcal T(z)=z+\delta\)，则 Z 已移动但解码结果不变。反之，\(\mathcal T=\mathrm{id}\) 时，\(D_T(Z_I)\) 仍可以是跨模态条件生成。

因此，“重建 = 恒等、生成 = 非恒等”只能作为 Z 上的算子分类，不能直接当成解码输出是否变化的分类。相关有限代数 witness 见 `SharedZAlgebra.lean`；它不证明真实解码器的全部不敏感方向或训练收益。

**6. 长度与恢复边界。** 内容位置只依赖有效 token 的顺序，不依赖 pad 总数或左右布局；相同内容的第 \(j\) 个有效 token 应取得相同位置序号。定理与前提见 [§2.2.14.22](#sec-2.2.14.22)。新位置表、配置和优化器 schema 的保存恢复是工程验证；旧 checkpoint、旧 optimizer moments、RNG/课程状态和旧输出逐字复现不属于第一阶段承诺。

<a id="math-L2703"></a>
<a id="sec-2.3"></a>
### 2.3 纤维几何与数据处理不等式（验证有损性）

**(a) 离散码率的硬上界。**
$T$ 取值于有限集 $\mathcal{V}^L$，故

$$H(T) \le L \log_2 |\mathcal{V}|. \tag{1}$$

输出词表大小 $|\mathcal{V}|$ 与序列长度 $L$ 都是**规模相关的超参数**、不是固定常数：冒烟用字符级 `CharTokenizer`（[synthetic.py](file:///home/simon-ma/JEPA/data_prepare/synthetic.py)，$|\mathcal{V}|$ 为合成语料字符集大小、$L=\text{text\_len}=16$）；大模型接现成 tokenizer（LLaDA 等，$|\mathcal{V}|\sim10^5$，见 §2.2.7）。`[MASK]` 只出现在输入上下文、从不进入输出文本，故输出词表为 $|\mathcal{V}|$。于是

$$H(T) \le L \log_2 |\mathcal{V}|. \tag{2}$$

这是一个**与 $Z$ 无关、仅由 $(L,|\mathcal{V}|)$ 决定的有限上界**；它随规模伸缩（冒烟 $L=16,|\mathcal{V}|\approx20$ 时约 $69$ bit；$L=1024,|\mathcal{V}|=10^5$ 时约 $17$ kbit，完整演算见 §2.8）。

**(b) $T$ 是 $Z$ 的确定函数。**
因 $T = g(Z)$，给定 $Z$ 时 $T$ 完全确定，$H(T\mid Z)=0$，故

$$I(Z;T) = H(T) - H(T\mid Z) = H(T) \le L\log_2|\mathcal{V}|. \tag{3}$$

**(c) 连续潜变量的量化熵无界。**
设 $Z$ 有密度。将 $Z$ 量化到分辨率为 $\delta$ 的网格，得离散变量 $Z_\delta$。$Z$ 有 $Ld$ 个实数维度，高分辨率极限下（单位统一为 bit）

$$H(Z_\delta) \approx h(Z) + Ld \log_2 \frac{1}{\delta} \;\xrightarrow{\delta \to 0}\; +\infty. \tag{4}$$

例如 $\delta = 10^{-2}$ 时量化熵增量项 $Ld\log_2 100 \approx 6.64\,Ld$ bit；只要 $d \log_2(1/\delta) > \log_2|\mathcal{V}| - h(Z)/L$（右端随 $\delta\to0$ 趋于 $\log_2|\mathcal{V}|$，几乎总成立，见 §2.8），(4) 就远超 (2)，$\delta\to0$ 时 $H(Z_\delta)\gg H(T)$。这里不能丢掉 $h(Z)/L$ 项：$h(Z)/L=O(d)$，在中等 $\delta$ 下与 $d\log_2(1/\delta)$ 同阶，仅在 $\delta\to0$ 极限下才可忽略。

**(d) 数据处理不等式。**
$Z_\delta$ 与 $T$ 都是 $Z$ 的函数，构成 Markov 链 $Z_\delta \leftarrow Z \to T$（$Z$ 为公共父节点）。由**数据处理不等式**，

$$I(Z_\delta;T) \le I(Z;T) \le L\log_2|\mathcal{V}|. \tag{5}$$

当 $\delta$ 足够小时 $H(Z_\delta) > I(Z_\delta;T)$，于是

$$H(Z_\delta \mid T) = H(Z_\delta) - I(Z_\delta;T) \ge H(Z_\delta) - L\log_2|\mathcal{V}| > 0. \tag{6}$$

> **结论**：给定文本 $T$，$Z$ 在精细分辨率下仍有正的条件熵——存在 $T$ 无法确定的 $Z$ 的细节。$T$ 对 $Z$ 的描述是**严格有损**的，这是不依赖任何训练假设的信息论事实。

**(e) 纤维（fiber）视角。**
$g$ 把潜空间划分成 $|\mathcal{V}|^L$ 个格子

$$\mathcal{F}_t = g^{-1}(t) = \{ z : g(z) = t \},\qquad t \in \mathcal{V}^L .$$

文本只报告 $T$ 落在哪个格子，格子内部的变异不可见。任何由 $T$ 重建 $Z$ 的估计器 $\hat Z(T)$ 都满足 MMSE 下界

$$\mathbb{E}\big\| Z - \hat Z(T) \big\|^2 \;\ge\; \mathbb{E}\big\| Z - \mathbb{E}[Z\mid T] \big\|^2 \;=\; \sum_{j=1}^{Ld} \mathbb{E}\,\mathrm{Var}(Z_j \mid T). \tag{7}$$

> **结论**：失真来自**纤维内变异**，纤维粗细由码本大小 $|\mathcal{V}|^L$ 与潜空间几何共同决定。词表越小、序列越短，纤维越粗。


<a id="math-L2750"></a>
<a id="sec-2.4"></a>
### 2.4 率失真地板与模态不对称

> **【实现状态 · 已移除】** 本节率失真分析所对应的压缩实现（token 层 $\rho$ 压缩与率失真训练项）已从代码中移除；推导保留为归档，供未来压缩设计参考。

率失真函数

$$R(D) = \min_{p(\hat z \mid z):\ \mathbb{E}[d(Z,\hat Z)] \le D} I(Z;\hat Z) \tag{8}$$

关于 $D$ 单调不增；对连续 $Z$（有密度、$d$ 取平方误差）有 $R(0) = +\infty$。全文固定 $d$ 为平方误差；若各维尺度差异大，可先按维度方差归一化（马氏距离）。

**文本通道。** 以 $T$ 为描述，任何重建 $\hat Z(T)$ 满足

$$I(Z;\hat Z) \le I(Z;T) = H(T) \le L\log_2|\mathcal{V}|. \tag{9}$$

因此

$$R(D_T) \le L\log_2|\mathcal{V}|
\quad\Longrightarrow\quad
D_T \ \ge\ D^{\star} := \inf\{\, D : R(D) \le L\log_2|\mathcal{V}| \,\}. \tag{10}$$

由 $R(0)=+\infty$ 得 $D^{\star}>0$。注意 $R^{-1}$ 是多值的，故必须用上述"下确界失真"定义，而不能写成简单的反函数（严格说 $R$ 定义域上的极值应取 $\inf$；对连续源 $R$ 连续、下确界可达，故 $\inf$ 即 $\min$）。这把"有损"从定性变成了可计算的量：词表越小、序列越短，$D^{\star}$ 越高。

**视觉通道对比。** 对 $Ld$ 维、每维方差 $\sigma^2$ 的连续源，高斯情形下

$$R_{\text{vis}}(D) = \frac{Ld}{2}\log_2\frac{\sigma^2}{D}, \qquad 0 < D \le \sigma^2, \tag{11}$$

即失真可随码率任意趋近 $0$。文本通道的码率上限 $L\log_2|\mathcal{V}|$ 与 $D$ 无关，因此

$$D_{\text{vis}}(B) \xrightarrow{B\to\infty} 0,
\qquad
D_{\text{text}}(B) \ge D^{\star} > 0
\quad(\text{固定 } L,\ |\mathcal{V}|). \tag{12}$$

> **结论**：图像、视频是"连续对连续"的通道，可以在高码率下逼近无损；文本是"离散有限码本"的通道，存在与码率预算绑定的正失真地板。这就是命题 4 的严格版本。


<a id="math-L2785"></a>
<a id="sec-2.5"></a>
### 2.5 确定性信息瓶颈——为什么是"摘要"而非随机丢弃

仅有损不足以称为"摘要"。经典信息瓶颈（Tishby 等，1999）为

$$\min_{p(t\mid z)}\ I(Z;T) - \beta\, I(T;Y), \qquad \beta > 0. \tag{13}$$

但本模型的 $g$ 是确定性映射，$H(T\mid Z)=0$，$I(Z;T)=H(T)$，压缩只来自码本基数、**不来自随机噪声**。因此正确的对象不是 (13)，而是**确定性信息瓶颈（DIB，Strouse & Schwab 2017）**的基数约束形式：

$$\max_{g:\ \mathcal{Z}\to\mathcal{C},\ |g(Z)| \le |\mathcal{V}|^L}\ I(g(Z);Y). \tag{14}$$

这里**不能写"$\beta\to\infty$ 的极限"**：在 (13) 中 $\beta\to\infty$ 会丢掉压缩项，最优解退化为 $T$ 是 $Z$ 的**无损编码**（任意可逆 $T$，含 $T=Z$；无限码率、零压缩），与目标恰好相反。(14) 把"码本基数不超过 $|\mathcal{V}|^L$"作为硬约束——注意约束的是 $g$ 的**像集** $|g(Z)|$ 而非陪域 $|\mathcal{C}|$；由 (1) 它蕴含 $H(g(Z))\le \log_2|g(Z)|\le L\log_2|\mathcal{V}|$，这才对应"固定词表 + 固定长度"的架构。

在 (14) 下，$T$ 是把 $Z$ 投影到离散码本、使语义互信息最大的量化器。要区分"语义"与"措辞"，需用 $Y$ 对**码率**做分解。注意式 (15) 是互信息定义式 $I(T;Y)=H(T)-H(T\mid Y)$ 的重排，对**任意**两个离散变量 $(T,Y)$ 恒成立、**不要求**它们同为 $Z$ 的函数；

$$H(T) \;=\; \underbrace{I(T;Y)}_{\text{语义码率}} \;+\; \underbrace{H(T\mid Y)}_{\text{措辞码率}}. \tag{15}$$

两个不同的量必须分清：

- **保留了什么**：$I(T;Y)$ 是文本携带的语义比特；$H(T\mid Y)$ 是与语义无关的表面形式（措辞）比特。
- **丢掉了什么**：$H(Z\mid T)$ 是潜空间中未被文本确定的细节，对应 (7) 的纤维内变异。

"摘要"的精确含义是：$I(T;Y)/H(T)$ 高（码率主要花在语义上），同时 $H(Z\mid T)$ 大（细节大量丢失）。注意 $I(Z;T)$ 是**保留**的量，丢弃量是 $H(Z\mid T)$，二者不可混淆。

> **结论**：文本不是任意量化，而是在固定码率约束下最大化语义互信息 $I(T;Y)$ 的瓶颈变量。这解释了"语义在、措辞丢"的两种读法：若指生成文本的表面形式与真实文本不同，那是 $H(T\mid Y)$ 的差异；若指潜空间中的精细信息无法恢复，那是 $H(Z\mid T)$。


<a id="math-L2810"></a>
<a id="sec-2.6"></a>
### 2.6 不可压缩内容的生成元化压缩

> **【实现状态 · 已移除】** 本节描述的压缩子系统（`RhoCompressor` / `LinearMemory` / `CalibrationLayer`、方向 A–D 训练项、率失真正则、课程 $\rho$ 调度及全部 `rho_*`/`calib_*` 配置）已在重构前从 `model/` 与 `training/` 整体删除，以防与未来新压缩结构交叉。下文推导与 Lean 命题（含 §2.6.1）**保留为归档**，供未来设计参考；当前代码无对应实现。

§2.5 的 DIB 预设"存在 $H(Z\mid Y)$ 可丢"。但当样本是已被人类压到极致的**定理/公理**时，$H(Z\mid Y)\approx 0$——没有无关细节可挤，再套信息瓶颈 $I(X;Z)\le R$ 会把 $I(Z;Y)$ 一起切掉。此时必须换思路：**不可压缩的只是"陈述文本"，不是"内容"**。一个公理的可预测性不在它自身句子里，而在它作为**生成元**产生的轨道里（它推出整个理论）。于是"压缩不可压缩内容"的正确对象不是那个句子，而是"把它识别成生成元"。

**信息论判断。** 把内容拆成"种子" $S$ 与"轨道" $O$（推论）：$H(\text{内容})\approx H(S)+H(O\mid S)$，且轨道可预测 $H(O\mid S)\to 0$（给定种子，推论被决定）。于是压缩 = **存储 $S$、按需生成 $O$**，码率从 $H(\text{内容})$ 降到 $H(S)$。这正是"规律折叠成转移算子"（§3.5）的压缩版：定理 = 算子空间 $\Omega$ 的一个生成元，其轨道由 $\Psi_h$ 重新生成、从不存储。

**两条途径与成熟方案。**

1. **自适应压缩率（成熟）**：按样本熵分配码率，高熵样本不硬压。神经压缩的**熵模型**天然内容自适应——码率 $-\log p(\hat z)$，不可压缩内容熵高、自动获得更多比特。落地件：Ballé et al. 2018（scale hyperprior）、Minnen et al. 2018（autoregressive priors）、Choi et al. 2019（conditional autoencoder 的 per-sample rate $\lambda$）。本框架对应：把码率分配做在 **token 层的丢/留与比特门控**上（见下文「创新编码」），而**不是**对潜空间 $Z$ 追加量化瓶颈——$Z$ 是浓缩后的精华，不再二次有损（见下文「接口契约」）。
2. **填充再压缩 = 生成元识别（半成熟）**：把种子展开成可预测轨道（"填充"），再压缩回种子（"再压缩"）。原型是 **DreamCoder**（Ellis et al. 2021，wake-sleep 库学习：学可复用原语库即生成元）；理论地基是 **MDL / Kolmogorov 复杂度**（最短描述 = 最短生成程序）。本框架对应：§3.7 的显式 CoT（展开）与折叠（压缩）。

**离散 token 场景：变速率压缩的两种形态。** 上文的"变速率压缩"（Ballé 式）原为连续信号设计，搬到 token 数据要区分两种形态：

1. **无损 token 压缩 = 语言模型 + 算术编码**。离散数据的熵模型就是语言模型 $p(x_i\mid x_{<i})$（categorical/softmax），码率 $R=-\sum_i\log p(x_i\mid x_{<i})$ 即每 token 的 NLL；"变速率"自动发生——可预测 token 花少比特、意外 token 花多比特，无需显式 $\lambda$。这是香农"预测=压缩"的离散域原生形态，LLM 训练已在隐式地做；依赖建模从"超先验捕空间依赖"退化为"自回归上下文捕序列依赖"。
2. **有损 token 压缩 = token 层的 $\rho$ 残差压缩，$Z$ 不量化**。token 已是离散、无连续潜变量可量化，故 Ballé 式管线不直接作用于原始 token；有损发生在**输入 token 层**，而非其后的潜空间：

$$x \xrightarrow{\ \text{按 }\rho\text{ 丢/留}\ } \tilde x \xrightarrow{\ E\ } Z\ (\text{精华，连续}) \xrightarrow{\ g\ } \hat x.$$

丢/留与比特由冗余度 $\rho=\|v-Mk\|^2$ 决定（见下文「创新编码」）；token 通道走无损（LM 熵模型），token 层走有损，$Z$ 完整保留。

**接口契约：$Z$ 保持连续，不施加量化瓶颈 $Q$。**（注：本节讨论的语义量化器 FSQ/VQ/RVQ 仅为备选参考，**非强制约束**；主表征路径以连续 $Z$ 为准。）三条理由：

1. **$Z$ 是精华，量化即二次有损**：本节的目标是让 $Z$ 完整承载 $I(Z;Y)$；若再对 $Z$ 施加 FSQ/VQ/RVQ，等于在已压好的精华上再砍一刀，与"有损只发生在 token 层"的定位直接矛盾。
2. **§4 的 Flow 阶段要求连续潜变量**：线性路径 $z_t=(1-t)z_0+tz_1$ 与速度场 $v_\psi$ 的连续回归都要求 $z_1\in\mathbb R^{L\times d}$；$Z$ 一旦离散化，生成退化为离散序列建模，串行深度从 $O(N)$ 恶化到 $O(L)$（§4.3(a)）。
3. **§3 的推理要求连续可微**：状态依赖算子 $\Psi_h$（§3.5）与 CoT 轨迹复合（§3.7）都在连续表征上做；离散瓶颈切断梯度，破坏不动点收敛性质。

编码器 $E$ 取 Transformer 或 Mamba（SSM）均可，**输出都是连续 $Z$**——SSM 里的 "discretization"（ZOH 数值离散化）是微分方程的积分步长处理，不是把输出变成离散符号。若确有存储/传输需求，要区分两类**性质不同的量化**：

1. **语义量化（FSQ / VQ / RVQ）**：把连续 $Z$ 映射到**有限码本索引**，改变表征语义、破坏连续可微，故不作主表征路径上的常设瓶颈，但**保留为备选测试方案**——是否在某处启用、对 loss 与下游的影响如何，需实测观察后再定。两种用法：(i) 作**序列化格式层**（仅落盘/传输时启用，读入后立即反量化回连续 $Z$，要求 $\|\hat Z-Z\|$ 低于阈值）；(ii) 作**实验性瓶颈**（在 §3/§4 某处插入，观察不动点/生成质量的退化幅度，若性价比可接受则保留）。
2. **数值精度量化（FP16 / FP8 / FP4，按需选择）**：只降浮点位宽、**保留 $Z$ 仍是连续实数**，是"运算/传输/存储层面的位宽压缩"而非"语义瓶颈"。位宽越低，$Z$ 的实际比特消耗越小，代价是数值精度与可微稳定性越弱。**可分层混合精度**——编码器层、表征层（$Z$ 与 $\Psi_h$）、解码器层不必统一精度，各自独立选择；判据是"哪层参数容量大、哪层降精度对 loss 的边际影响小（性价比高）"：对容量大且对精度不敏感的层优先降位宽（FP8/FP4），对承载关键语义/长程依赖的层保留高精度（FP16/BF16）。

两者都不改变主契约"$Z$ 全程连续、语义不量化"：语义量化是可测试的**备选方案**（实测证明某处瓶颈的 loss 代价可接受才保留），数值精度量化只降位宽、不改语义、且可按层差异化精度。量化瓶颈 $Q$ 属于实现现状，按本契约应降级为可选的 I/O 组件，主表征路径以连续 $Z$ 为准。

**熵是码率信号，可约损失才是取舍信号。** 前面用 $H(Z\mid Y)$ 表述"丢什么"，但没给出"如何测什么该留"。操作性判据要区分两个角色，**熵≠显著性**：

1. **熵 → 码率分配（rate）**：$H[p]$ 决定给每个 token/潜变量多少比特（变速率压缩），这是 Shannon 的原始用途——低熵少给比特、高熵多给比特；
2. **可约损失 → 取舍/写入判据（salience）**：决定"这块信息值不值得占容量"，用 $\Delta(z)=\mathrm{KL}(p^*\Vert p_{\theta,M})-\mathrm{KL}(p^*\Vert p_{\theta,M\oplus z})$（写入前后、同一验证集上的 loss 差）。

**"测差值、别估熵"是可约损失的操作核心**：$\ell_t=\ell^*_t+r_t$，不可约 $\ell^*_t$ 即条件熵 $H(x_t\mid c)$，可约 $r_t$ 即 KL 散度。但"不可约"是**相对的**——$H(x_t\mid c)=H(x_t\mid c,M)+I(x_t;M\mid c)$，第二项正是表征/记忆能吃掉的部分。这把 §2.1 命题 1 的"有损"从绝对损失修正为"相对当前表征容量的损失"，也把 $I(Z;Y)$ 精确化：**"该留的信息"不是绝对熵，而是"当前表征容量能消掉的那部分可约损失"**。

**可约损失的五种可计算估计。** 核心要求：验证集必须是"未来/他处"的，不能是刚写进去的内容本身：

| 方法 | 公式/做法 | 成本 | 适用 |
|---|---|---|---|
| (1) 重放集差分（金标准） | 维护 buffer $B$，写前后各算一次 loss 差 | $2|B|$ 前向 | 离线/批量 |
| (2) 前视窗口（最便宜） | 写完后在接下来 $W$ 个 token 上算 loss 差 | 无需 buffer | 在线 |
| (3) 双模型差分 | 带/不带记忆两次前向的 loss 差 | (1) 的特例 | 无 buffer 对照 |
| (4) 熵分解上界 | $H_{\text{tot}}-H_{\text{alea}}=\mathrm{MI}$（dropout 采样） | 单前向 | 粗筛 |
| (5) 经验条件熵查表 | 后缀数组统计下一 token 经验分布熵 | 高 | 离线校准 |

其中 (4) 的 $\mathrm{MI}=H[\frac1K\sum_k p_k]-\frac1K\sum_k H[p_k]$ 是"更多数据能消掉多少"的上界，不完全等于"更多容量能消掉多少"。

**比特预算。** 统一单位：$\Delta$ 用 nat，除以 $\ln 2$ 得 bit；理想校准下 $\Delta(\text{bits})\approx I(M;x_{\text{future}}\mid c)$，与目标对齐；每比特收益 = $\Delta/\text{bits}(z)$，按此贪心/背包分配。判据：$\Delta(z)-\lambda\cdot\text{bits}(z)>0$ 才写。

**与本框架的两处对齐**：(1) "测差值"就是 §5 的创新 $e=\hat Z-\tilde Z$ 与 §3.7 的一致性损失 $\mathcal L_{\text{consist}}$ 的同一原理——不可约项抵消后，剩下的差值正是可约/可改进部分；(2) attention sink 反例（低熵但关键）印证"生成元识别"——种子可能低熵，但绝不可因低熵而丢弃；熵只能决定码率、不能决定去留。现成机制（DeltaNet 的 $v-Mk$、Titans 的 surprisal 门控 + momentum/decay）都是"可约损失单步估计 + 预算 + 衰减"的组合，与本节三步方法论同构。

**本文概念与本框架的映射。**

| 本文概念 | 框架已有件 | 对应 |
|---|---|---|
| token 残差 $\rho=\|v-Mk\|^2$ | delta rule 中间量 | 冗余度/可约损失的单步代理 |
| token 层丢/留掩码 | 记忆 $M$ + 掩码 gather | 按 $\rho$ 决定丢留与比特 |
| "测差值" | §5 自反馈、§3.7 $\mathcal L_{\text{consist}}$ | 不可约项抵消的同一原理 |
| 下游 loss 增量 | §5 自反馈闭环 | 失真度量 |
| 生成元/轨道 | 算子空间 $\Omega$、$\Psi_h$ | 存算子、按需生成轨道 |

**创新编码（修正）：token 层残差压缩，$Z$ 是完整精华。** 有损压缩发生在 **token 层**，不是潜空间——$Z$ 是编码器已压好的精华 $I(Z;Y)$，不该再损失；该丢的是 token 层的冗余：

```
token x ──► [写进记忆 M] ──► 残差 ρ = ‖v − Mk‖² ──► 按 ρ 决定丢/留 ──► x̃ ──► E ──► Z(精华，完整)
```

判据是**冗余度 $\rho=\|v-Mk\|^2$**（给定记忆后还重建不了多少），不是注意力——注意力与重要性**反相关**（attention sink、高频虚词注意力高却无内容，实体词注意力低却是关键）。$\rho\approx0$ 说明已被记忆吸收、可丢；$\rho$ 大说明不可预测、必须留。

**先写后压。** token 先写进记忆，再算 $\rho$ 当失真，按 $\rho$ 决定留不留、留几比特：

$$b_t=\mathrm{clamp}\big(a\log\tfrac{1}{p(\rho_t)}+c\,H(x_t\mid\text{rest}),\ b_{\min},b_{\max}\big),\qquad \mathrm{keep}_t=(\rho_t>\epsilon_\rho)\lor\mathrm{is\_sink}(t).$$

（$H_{\text{cond},t}>\epsilon_H$ 不单列：实现取 $H(x_t\mid\text{rest})\approx\rho_t/\mu$（见下文「标定」），与 $\rho_t>\epsilon_\rho$ 单调冗余；真要估计条件熵需逐 token 语言模型的 NLL，与「测差值、别估熵」相冲突，故仅在未来接入逐 token LM 时作为独立判据预留。）

$\rho$ 是 delta rule 的中间量，零额外前向。**压缩率内生自平衡**：$M$ 有空位 → 全吸收 → $\rho\approx0$ → 激进压缩；$M$ 满 → 旧信息被 decay 挤出 → 新 token $\rho$ 上升 → 自动保留更多——压缩器和记忆互为溢出区，稳态自动收敛。

**两个补丁**：(1) sink 保护——位置 0 和开头几个 token 硬编码不丢（softmax 泄洪口）；(2) ε 强制采样——每批保留 2–5% 低 $\rho$ 低熵 token，防"丢弃→学不到→loss 降不下→继续丢"的自我强化退化。**失真度量**用下游 loss 增量 $\Delta L_{\text{downstream}}=\mathbb E[\ell(x|\text{压缩后},M)-\ell(x|\text{原始},M)]$，不用重建 MSE。被丢 token 由解码器从骨架 $Z$ 随机填充——被丢的本来就是冗余，填充不改变大意。

**GPU 并行。** 判据 $\rho_t$ 是逐 token 标量，决策全是逐元素运算、无变长循环：

1. 并行写记忆 + 并行算 $\rho_t=\|v_t-M_{t-1}k_t\|^2$（记忆更新用线性注意力的**并行扫描**，串行深度 $O(\log L)$）；
2. 并行算 $b_t$（逐元素 `clamp`）与 `keep_t`（逐元素布尔掩码）；
3. 并行用 `keep_t` 掩码 gather 得到保留 token $\tilde x$；
4. $\tilde x$ 进编码器 $E$（Transformer 或 Mamba，均可并行）得连续 $Z$。

串行深度 = 记忆扫描 $O(\log L)$ + 决策 $O(1)$ + 编码器 $O(1)$，优于 Flow 的 $O(N)$、远好于自回归 $O(L)$（§4.3(a)）；$\rho$、$b$、`keep` 全 $O(1)$ 逐元素。唯一串行件仍是"编成比特流"的算术编码，本框架训练用可微代理、推理留掩码索引，两者都不碰。

**$b_t$ 与 $\epsilon_\rho$ 的标定（实现）。** 式 665 的两个量在无 next-token LM 的框架里如何取值：

1. **$p(\rho_t)$ 分布 → surprisal 用批内 z-score 代理**。$\log\frac1{p(\rho_t)}$ 需要 $\rho$ 的经验分布，但 $\rho=\|v-Mk\|^2$ 无闭式先验、且绝对量级随初始化 / `head_dim` / `beta` 漂移。操作上用**批内标准化**代理：$\log\frac1{p(\rho)}\approx(\rho-\mu)/\sigma$（$\mu,\sigma$ 为当前 batch 的 $\rho$ 均值/标准差）。它捕获的是"该 token 的 $\rho$ 偏离批内典型值多少"，即相对罕见度；未来可换滑动统计 / 软分位数得到更平稳的分布估计，但初始用批内 z-score 已够（冒烟验证：$b_t$ 落在 clamp 区间内）。
2. **$H(x_t\mid\text{rest})$ → 用 $\rho$ 自身代理**。§2.6 主张"测差值、别估熵"：条件熵 $H(x_t\mid c)$ 等价于 LM 的 NLL，本框架没有逐 token 语言模型，故不直接估计。但 $\rho$ 是单步可约损失代理，且预测误差是条件熵的上界（$\rho\ge H(x_t\mid\text{rest})$ 的代理意义），故取 $H\approx\rho/\mu$（$\rho$ 相对批内背景的倍数），与 surprisal 互补：surprisal 看"离群程度"、$H$ 代理看"绝对预测难度"。
3. **$\epsilon_\rho$ → 相对阈值，绝对阈值不可先验**。$\rho$ 的绝对量级依赖未标定的尺度，直接设固定绝对阈值会在不同 `head_dim`/初始化下失效。改用 $\epsilon_\rho=\mu+z\,\sigma$（$z$ 为相对 z-score）：$z=0$ 即批内均值，约保留半数高 $\rho$ token（冒烟测得 keep≈0.59，含 sink 与 ε 强制采样）。绝对阈值 `rho_eps>0` 仅作为下限兜底。

**中型规模 $z$ 的标定建议**：$z$ 越大越激进（保留越少），越小越保守。初始取 $z=0$（不预判分布偏斜），随后按 `keep` 比例与下游 loss 扫描 $z\in\{-0.5,0,0.5,1.0\}$；目标 keep 落在 30%–70%（配合 sink 保护与 $\epsilon$ 强制采样 2–5% 防自我强化退化）。压缩率内生自平衡（§2.6）：$M$ 满 → $\rho$ 升 → keep 自动升，稳态由 `rho_eps_keep` 与 $\epsilon_H$ 共同锚定。

**码率正则闭环（$R+\lambda D$）。** $b_t$ 不只是诊断量——把它作为码率正则项加进总损失：$\mathcal L_{\text{total}}\leftarrow\mathcal L_{\text{total}}+\lambda_\rho\,\frac1{BL}\sum_t b_t$（`rho_rate_weight`，默认 0 关闭，取在线编码器干净输入的 $b_t$ 均值）。最小化平均码率 $R$ 与重建失真 $D$ 构成经典率失真权衡，梯度经 $b_t\to\rho\to$ 记忆投影 $(k_q,k_v)$ 回传，使记忆学得更会吸收冗余（$\rho\downarrow\Rightarrow b_t\downarrow\Rightarrow$ 更省比特）。与「压缩率内生自平衡」互补：`keep` 门控决定**丢哪些**（salience），码率正则决定**留多少比特**（rate），二者合起来兑现式 665 的完整「可变码率」语义。

**自适应码率控制：$\lambda$ 的拉格朗日对偶上升（让 $\lambda$ 自调到命中 $R^*$）。** 上文把 $\lambda_\rho$ 当作固定超参（默认 0 关闭），这是「手动选一个码率权重」的特例。更原则的做法是把 $\lambda$ 视为率失真约束的拉格朗日对偶乘子，让它在线自收敛到命中目标码率 $R^*$：

$$\min_{x}\ D(x)\quad \text{s.t.}\quad R(x)\le R^*,\qquad \mathcal L(x,\lambda)=D(x)+\lambda\,(R(x)-R^*),\ \lambda\ge 0.$$

这里 $x$ 泛指编码器参数与记忆状态，$D$ 是下游失真、$R=\frac1{BL}\sum_t b_t$ 是平均码率。四条被 Lean 机械化的代数事实（[`lean-math/LeanMath/Encoder/RhoCompress.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Encoder/RhoCompress.lean)，`RhoCompress` 命名空间，全部无 `sorry`、无新增公理、纯实内积/代数）保证这条路线自洽：

1. **KKT 充分性**（`kkt_sufficient`）：若 $(x^*,\lambda^*)$ 满足「$x^*$ 极小化 $\mathcal L(\cdot,\lambda^*)$」$\wedge\,\lambda^*\ge0\,\wedge\,R(x^*)\le R^*\,\wedge\,$互补松弛 $\lambda^*(R(x^*)-R^*)=0$，则 $x^*$ 是 $\min\{D:R\le R^*\}$ 的最优解。这是「让 $\lambda$ 自调到命中 $R^*$」合法性的根基——只要内循环在当前 $\lambda$ 下把 $\mathcal L$ 压到最小，外循环把 $\lambda$ 调到让约束取等，最终解就是率失真最优。
2. **对偶超梯度方向正确**（`dual_supergradient`）：若 $x_\lambda$ 极小化 $\mathcal L(\cdot,\lambda)$，则 $(R(x_\lambda)-R^*)$ 是凹对偶 $q(\lambda)=\min_x\mathcal L(x,\lambda)$ 的超梯度：$q(\lambda')\le q(\lambda)+(\lambda'-\lambda)(R(x_\lambda)-R^*)$。因此「$R>R^*\Rightarrow$ 增大 $\lambda$、$R<R^*\Rightarrow$ 减小 $\lambda$」是正确的上升方向。
3. **投影更新的不动点 $=$ KKT 互补松弛**（`update_fixedpoint_implies_cs`）：用投影超梯度上升
   $$\lambda\leftarrow \max\!\big(0,\ \lambda+\eta\,(R(x_\lambda)-R^*)\big),\qquad \eta>0,$$
   则任何不动点 $\lambda^*$ 自动满足 $R(x^*)\le R^*$ 且 $\lambda^*(R(x^*)-R^*)=0$；再由 `kkt_sufficient` 即得最优。迭代收敛到不动点是投影超梯度上升的标准结论（凹对偶 $+$ Lipschitz 超梯度，列为已知标准结果，未在 Lean 中形式化收敛速率）。
4. **鞍点刻画**（`saddle_implies_kkt`、`saddle_implies_primal_optimal`）：$\mathcal L$ 的鞍点恰是约束问题的解——原极小 / 对偶极大同时成立。

单调性根基（梯度方向确实指向「省比特」）由同文件的实现侧定理保证：`keep_antitone_in_z`（$z\uparrow\Rightarrow$ keep 更难满足，$z$ 是有效压缩旋钮）、`b_monotone_in_rho` 与 `meanRate_monotone_in_rho`（$\rho\downarrow\Rightarrow b\downarrow\Rightarrow R\downarrow$，记忆吸收冗余则码率下降）。残差几何侧 `rho_nonneg` / `rho_zero_iff` / `rho_pythagorean`（$\rho=0\Leftrightarrow v$ 被精确重建；预测与残差正交时 $\|v\|^2=\|p\|^2+\rho$）给出 $\rho$ 作为冗余度的语义正当性。

**与本契约的兼容性**：自适应 $\lambda$ 只调整码率正则项的权重（标量 $\lambda_\rho$ 从常数变成在线更新量），**不改动 token 层的丢/留机制（式 665）、不改动 $b_t$ 的标定、不对潜空间 $Z$ 施加任何量化瓶颈**。因此 $Z$ 全程连续、反塌缩约束（§2.1）与 §3/§4 的连续可微要求均不受影响——$\lambda$ 是损失函数上的一维旋钮，不是表征路径上的结构改动。固定 $\lambda$（当前实现，`rho_rate_weight` 默认 0）是该方案 $\lambda$ 取常数的退化情形；将其升级为在线更新只需在 `training/losses.py` 的码率正则处用批内 $R$ 的滑动均值驱动上式，属后续可选实现，本轮仅固化数学契约与形式化验证。

**记忆维度 $D$ 的扩展策略。** 记忆矩阵 $M$ 的 k/v 维度 $D$（=`rho_head_dim`，默认 64）类比 Transformer 的 head_dim：它是**冻结的单头宽度**，不随主干宽度 $d_{\text{hidden}}$ 缩放（中型 0.3b–7b 全程 $D=64$）。$M$ 是 $D\times D$ 方阵、秩 $\le D$，故 $D$ 决定「单头容量」。$D$ 太小只降低压缩率（$M$ 易满 → $\rho$ 上升 → 多保留），不损害正确性；需要扩展的是「总容量」，靠**加 head**（多份独立 $M$，各 $D=64$）而非放大 $D$——放大 $D$ 是 $O(D^2)$ 显存平方增长，加 head 是线性。

**并行路径选择。** 因 $D=64$ 冻结，精度优先路径（矩阵仿射并行扫描，直接矩阵连乘、无求逆，显存 $O(BLD^2)$）在 $D=64$ 下可接受，故为默认实现（`psco.associative_scan_mat`）。显存优先路径（DeltaNet chunked / WY 低秩，$O(BLD)$）仅在 $D$ 需放大时才有必要，现仅记录不实现。

**自推方法论（三步，复用本框架已有件）。**

1. **不可压缩性检测**：读 token 层的条件熵 $H(x_t\mid c)$（等价于 LM 的 NLL）与残差 $\rho_t$，超阈值判为"种子"（定理）而非"描述"，决定走 IB 还是走生成元路线；
2. **存储生成元而非轨道**：种子存入 $\Omega$ 作为生成元，轨道由 $\Psi_h$ 按需生成，码率封顶在 $H(S)$；
3. **自适应码率兜底**：半压缩内容（有冗余但不多）回落到变速率熵模型，纯种子则不再尝试压下去。

一句话：**可压缩内容丢 $H(Z\mid Y)$、留 $I(Z;Y)$（IB）；不可压缩内容本身就是 $I(Z;Y)$ 的种子、丢无可丢，正确操作是识别成生成元、存算子按需生成轨道。有损只发生在 token 层（按 $\rho$ 丢冗余），潜空间 $Z$ 全程连续、不设量化瓶颈。**

**多模态下的私有记忆 M：模态内有损、跨模态统一在 Z。** 当通道多于一个（图像、文本、触觉、控制…）时，记忆 $M$ 的归属决定扩展性。结论是 **$M$ 模态内私有，跨模态统一留给 $Z$**：$\rho=\|v-Mk\|^2$ 判的是「观测冗余」（同一模态内已被记忆吸收的信息），而「语义冗余」（图像和文本说同一件事）应靠 §3.2 的对齐损失在 $Z$ 层挤掉，不该提前到 token 层——不同模态的 token 语义空间不同、不可直接比，共享 $M$ 会容量争抢 + 灾难性遗忘：

```
触觉 x ─► M_触觉(私有) ─► ρ ─► 丢/留 ─► x̃ ─► E(共享主干) ─┐
视觉 x ─► M_视觉(私有) ─► ρ ─► 丢/留 ─► x̃ ─► E(共享主干) ─┼─► Z(跨模态共享潜空间)
文本 x ─► M_文本(私有) ─► ρ ─► 丢/留 ─► x̃ ─► E(共享主干) ─┘
```

这正是 §2.8「薄接口 + 厚共享主干」的实例：物理翻译层与私有 $M$ 是「薄」的（模态特化），主干 $E$ 与潜空间 $Z$ 是「厚」的（全模态共享）。新模态接入 = 薄前端 + 私有 $M$ + 头，纯增量，共享主干与潜空间不动；接入顺序与锚定策略见 §3.4 的 PAC。


<a id="math-L2954"></a>
<a id="sec-2.6.1"></a>
#### 2.6.1 推理路径关闭 $\rho$ 压缩：训练—推理解耦与 batch 无关性

**改动**。把编码器前向的 `rho_active` 默认值从 `True` 改为 `False`（[`model/encoder.py`](file:///home/simon-ma/JEPA/model/encoder.py) `VisionEncoder.forward` L491、`TextEncoder.forward` L571）。效果：
- **推理 / 评估入口**（不显式传 `rho_active`）→ 默认 `False` → `RhoCompressor` 走恒等分支（[L326–330](file:///home/simon-ma/JEPA/model/encoder.py#L326-L330)：返回原始 `x`、`keep` 全 `True`、`rho=b_t=0`），不丢 token、不产生码率信号、不用批内统计。
- **训练路径不受影响**：训练由 curriculum 显式传值（[`training/train.py` L153](file:///home/simon-ma/JEPA/training/train.py#L153) `rho_active = t >= curriculum_rho_start`、[`training/losses.py` L404](file:///home/simon-ma/JEPA/training/losses.py#L404) `gates["rate"] > 0`），S1 关闭、S2+ 开启，行为完全不变。
- 现有 `dev/` 诊断脚本已全部显式传 `rho_active=False`（评估时关），说明实践中推理本就该关；默认 `True` 是历史遗留，导致**任何不显式传参的生产推理入口都会走批内统计压缩**。

这是把前文讨论的「有损压缩路径（推理）与增量记忆 / 学习路径解耦」落到最小第一步：先让推理路径不再做有损压缩。学习路径的累积记忆（M̄）是后续更大改动，本节只固化「推理默认关」的数学契约。


<a id="math-L2963"></a>
##### 命题 E1（训练—推理路径解耦：推理开关不改变训练率失真最优性）

训练损失 $\mathcal{L}$ 的计算图只经过**训练前向**（显式传 `rho_active`，由 curriculum 决定开/关）；推理前向（默认 `rho_active=False`）不参与 $\mathcal{L}$、不反传梯度。把决策空间从训练参数空间 $X$ 扩大为 $X\times I$（$I$ 为推理开关，取 `{off, on}` 或更一般的推理映射参数），失真 $D$ 与码率 $R$ 只投影到 $X$ 分量、不依赖 $I$：

$$D(x,i)=D(x),\qquad R(x,i)=R(x).$$

**结论**：率失真 KKT 充分性（`RhoCompress.kkt_sufficient`）与推理开关 $i$ 无关——若 $(x^*,i_1)$ 满足 KKT，则对任意 $i_2$，$(x^*,i_2)$ 也满足且同为原始最优。因此推理默认关闭不改变训练最优解 $x^*$、不改变命题 B2（阈值调制保 KKT 结构）与 B3（反馈符号一致）在学习路径的适用性。

**证明**（Lean：`InferenceCompress.kkt_invariant_under_inference_switch`，无 `sorry`）。`IsMinimizer` 展开为 $\forall p\in X\times I,\ L(x^*,i_1)\le L(p)$，而 $L(x^*,i_1)=D(x^*)+\lambda(R(x^*)-R^*)=L(x^*,i_2)$，故该条件等价于以 $(x^*,i_2)$ 为极小元；可行性 $R(x^*,i_2)=R(x^*)\le R^*$ 与互补松弛 $\lambda(R(x^*)-R^*)=0$ 同样不依赖 $i_2$；由 `kkt_sufficient` 得 `PrimalOptimal` 在 $(x^*,i_2)$ 成立。$\square$

> 计算图层面的论证（prose，非 Lean）：推理前向在 `torch.no_grad()` / `eval()` 下执行，不构建反传图，$\nabla_\theta\mathcal{L}$ 中不存在经推理映射的项；故梯度、参数更新、收敛性均与推理默认值无关。E1 是这一事实在率失真 KKT 代数上的精确化。


<a id="math-L2993"></a>
##### 命题 E3（关闭推理压缩不破坏 $Z$ 连续契约）

`active=False` 时 `RhoCompressor` 返回恒等 `x`（[L326–330](file:///home/simon-ma/JEPA/model/encoder.py#L326-L330)）。恒等映射连续、非量化 ⟹：
- $Z$ 全程连续（§2.6 接口契约）不受影响，反而比有损路径更简单（无 `torch.where` 分支）。
- 不引入命题 1 的量化瓶颈（无有限码本）。
- 反塌缩约束（命题 9 / P3，§2.2）作用于训练路径的表征，推理路径不参与其计算图（E1）⟹ 不受影响。

> E3 为契约核对（prose），恒等映射的连续性是 mathlib 基本事实，未单独列为 Lean 定理（其代数内容已被 E1 的解耦覆盖）。


<a id="math-L3002"></a>
##### 与增量学习的关系

本节是「小 batch 支持」的必要第一步：推理表征 batch-invariant 是增量式评估与部署的前提。但它**不解决**训练侧的小 batch 统计噪声（VICReg var/cov、IPR、DINO centering 等仍依赖批内统计）——那是学习路径累积记忆 $\bar M$ 的职责（审计、设计方向与 Lean 门禁见 **§2.2.14**）。本节只确保：即使训练侧还在用批内统计，**推理输出不再被批内统计污染**。


<a id="math-L3006"></a>
<a id="sec-2.7"></a>
### 2.7 视觉通道 $R_I$ 与马赛克同构（plan P2）

§2.3–2.5 只落地了文本通道 $T=g(Z)$。本节把视觉通道 $R_I$ 的最小实例——**马赛克**——补进来，说明它与文本通道在数学上同构，但损失机制不同。

**马赛克通道。** 令马赛克算子 $\phi$ 为「下采样 + 分块平均」：把高清图 $I\in\mathbb R^{H\times W\times C}$ 分成 $B\times B$ 块、每块取均值，得到

$$M = \phi(I) \in \mathbb{R}^{\frac{H}{B}\times\frac{W}{B}\times C}.$$

$\phi$ 与文本量化器 $g$ 同属**多对一映射**：多张不同高清图共享同一张马赛克，故

$$H(I \mid M) > 0. \tag{16}$$

纤维 $\phi^{-1}(M)=\{I:\phi(I)=M\}$ 内的变异不可见——马赛克只报告分块均值（低频），块内高频细节丢失。这与文本纤维 $\mathcal F_t=g^{-1}(t)$ 是同一结构（式 6–7）。

**三层次同构**（对齐式 6–7、式 15、式 41）：

| 层次 | 文本通道 | 马赛克通道 | 数学对象 |
|---|---|---|---|
| 映射 | $T=g(Z)$，$H(Z\mid T)>0$ | $M=\phi(I)$，$H(I\mid M)>0$ | 纤维 $\mathcal F_t$ / $\phi^{-1}(M)$ |
| 逆问题 | $p_\phi(Z\mid T)$ | $p(I\mid M)$ | 后验 $\propto$ 先验 × 一致性（式 41） |
| 信息 | 语义 $I(T;Y)$ vs 措辞 $H(T\mid Y)$ | 结构 vs 高频细节 | 式 15；还原恢复 $Y$，细节是幻觉 |

**关键区别（不可混同）。**

> **命题 5（通道不对称的中间地带）**：马赛克是连续→连续降采样，失真随块大小 $B\to 1$（码率上升）而趋于 $0$（式 11 的 $R_{\text{vis}}(D)$ 情形）；文本是连续→离散有限码本，固定 $L,|\mathcal V|$ 下失真永远高于地板 $D^\star>0$（式 10）。马赛克是 $R_I$ 的低码率切片，补上"近无损 ↔ 离散码本"之间的整段过渡。
> *(Lean 状态：⚠️ prose 分析断言，未形式化，见 §1.0 对照表。)*

含义：视觉通道 $R_I$ 无需离散码本即可有损——连续降采样本身就产生正条件熵 $H(I\mid M)>0$；文本的损失机制是**离散码本基数**。一个靠分辨率（连续尺度），一个靠基数（离散计数）。这正是命题 4 中两类通道不对称的根源。


<a id="math-L3035"></a>
<a id="sec-2.8"></a>
### 2.8 规模不变性：信息论结论跨规模的统一性验证与数值取舍

§2.3–2.5 的结论（有损性 $H(Z\mid T)>0$、失真地板 $D^\star>0$、噪声熵源）是**结构性的**，不依赖任何具体数字；但其中的上界 $\le L\log_2|\mathcal V|$、量化熵增量 $Ld\log_2(1/\delta)$、噪声熵 $h(z_0)=\frac{Ld}{2}\log_2(2\pi e)$ 都显式含 $(L,d,|\mathcal V|)$。本节把这三个超参数在 §2.2.7 的规模表上扫一遍，验证结论**是否跨规模统一**，并给出**数值取舍**。

**规模表**（$L,d$ 取自 §2.2.7；$|\mathcal V|$ 冒烟为合成语料字符级、大模型为 LLaDA 约 12.6 万）：

| 规模 | $L$ | $d$ | $|\mathcal V|$ | $\log_2|\mathcal V|$ |
|---|---|---|---|---|---|
| tiny | 16 | 64 | ~20 | 4.32 |
| small | 16 | 128 | ~20 | 4.32 |
| base | 64 | 256 | ~20 | 4.32 |
| 0.3B | 1024 | 128 | $1.26\times10^5$ | 16.94 |
| 1B | 1024 | 256 | $1.26\times10^5$ | 16.94 |
| 3B | 4096 | 384 | $1.26\times10^5$ | 16.94 |
| 7B | 4096 | 512 | $1.26\times10^5$ | 16.94 |

**结论只依赖两个无量纲比值**（都与 $L$ 无关，因为 $L$ 在分子分母中抵消）：

**比值 A：有损裕度 $m = \dfrac{d\,\log_2(1/\delta)}{\log_2|\mathcal V|}$**（$\delta$ 取 $10^{-2}$，$\log_2(1/\delta)\approx 6.64$）。它度量式 (6) 中「潜空间量化熵 vs 文本码率」的差：$m>1$ 时 $H(Z_\delta\mid T)>0$。

**比值 B：噪声熵预算 $r = \dfrac{h(z_0)/L}{H(T)/L}\approx\dfrac{d\cdot 2.047}{\log_2|\mathcal V|}$**。它度量 §4.4 中「噪声端熵源 vs 文本端码率」的比。⚠️ 注意 $h(z_0)$ 是**微分熵**（相对量、可为负），不是绝对 bit 数，与离散熵 $H(T)$ 不可直接同单位相除；本比值是**启发式**，其严格版本是走式 (4) 的量化桥：固定与文本分辨率匹配的 $\delta$ 后 $H(Z_{\delta,0})\approx h(z_0)+Ld\log_2(1/\delta)\gg H(T)$，结论不变且更强。

| 规模 | 有损裕度 $m$ | 噪声/文本 $r$ | $H(T)\le L\log_2|\mathcal V|$ | $h(z_0)=Ld\cdot2.047$ |
|---|---|---|---|---|
| tiny | 98× | 30× | 69 bit | 2096 bit |
| small | 197× | 61× | 69 bit | 4192 bit |
| base | 394× | 121× | 277 bit | 33.5 kbit |
| 0.3B | 50× | 15× | 17.3 kbit | 268 kbit |
| 1B | 100× | 31× | 17.3 kbit | 536 kbit |
| 3B | 151× | 46× | 69.4 kbit | 3.22 Mbit |
| 7B | 201× | 62× | 69.4 kbit | 4.29 Mbit |

**结论统一性验证。** 两个比值在所有规模下都 $\gg 1$（$m\in[50,394]$、$r\in[15,121]$），且 $\delta$ 即使放宽到 $10^{-1}$（$\log_2(1/\delta)=3.32$）仍满足 $m\gg1$。因此：

- 命题 1/4（$H(Z\mid T)>0$、$D^\star>0$）：在**所有规模**成立，且裕度随 $d/\log_2|\mathcal V|$ 单调增长；
- §4.4 的「噪声熵预算 ≫ 文本码率」：在所有规模成立，比值 $r\in[15,121]$，即 **1～2 个数量级**（原文「约一个数量级」是冒烟低端值 $r\approx10$ 的低估）；
- 词表从字符级 → 12.6 万时 $\log_2|\mathcal V|$ 只从 $4.3\to16.9$（约 4×），而 $d$ 同步从 $64\to512$（8×），故换大词表**不会破坏**结论，反而在 7B 档把 $m$ 拉回 $\sim200×$。

**数值取舍（设计判据）。**

1. **唯一关键不等式是 $d \gg \log_2|\mathcal V|$**（更精确地 $d \gg \log_2|\mathcal V|/\min\{2.047,\ \log_2(1/\delta)\}$，约 $d\gtrsim 2\log_2|\mathcal V|$）。它同时保证有损性与噪声熵源两条结论。$\log_2|\mathcal V|\in[4,17]$，而 $d\in[64,512]$，富余 $15$～$400×$，无任何规模触碰红线。
2. **$r=d_{\text{hidden}}/d=8$ 是安全的**：$r$ 的下限由「$d$ 不能逼近 $\log_2|\mathcal V|$」决定（7B 档安全下限 $d_{\min}\approx 2\log_2|\mathcal V|\approx 34$，$r=8$ 给的 $d=512$ 富余 15×），故 $r$ 可在 $[4,16]$ 内自由调而结论不变。
3. **$\delta$ 只是分析参数**：$Z$ 全程连续（§2.6），$\delta$ 不进入训练；更细的 $\delta$ 只增大 $m$，结论不依赖 $\delta$ 的精确取值。
4. **$L$ 只定总量、不定方向**：$L$ 同时缩放 $H(T)$ 与 $h(z_0)$，在比值中抵消，不改变定性结论；它决定绝对预算（7B 档 $h(z_0)\approx4.3$ Mbit），对应「文字高压缩、潜空间高冗余」的直觉。

> **结论**：§2.3–2.5 的信息论结论是**规模不变的**——有损性、失真地板、噪声熵源在 tiny 到 7B 全部成立，且安全裕度只随 $d/\log_2|\mathcal V|$ 增长。唯一需要遵守的数值判据是 $d\gg\log_2|\mathcal V|$（几乎自动满足），故跨规模缩放时无需为维持这些结论而引入额外约束。


<a id="math-L3082"></a>
<a id="sec-2.9"></a>
### 2.9 替代结构：CARO——把「按 ρ 丢/留 → 落入 Z → 在 Z 中对齐并推理」折叠为单一门控结合扫描态

> **【实现状态 · 未实装 / 基础已移除】** CARO 为规划级替代结构，从未在代码中实装；且其要替代的 §2.6 压缩子系统已从代码移除。本节推导保留为归档。

> **动机**。§2.6 的压缩器（记忆 $M$，线性注意力 / DeltaNet 的矩阵仿射扫描）、编码器 $E$（Transformer / Mamba）、§3.7.3 的推理算子 PSCO，**三者底层是同一个仿射结合扫描幺半群**（$x\mapsto a x+b$，见 `Reasoning/Affine.lean` `comp_assoc`）：压缩器把 token 写进一个仿射态、$E$ 又对上下文重新聚合一遍、PSCO 再在 $Z$ 上迭代仿射不动点。三次走过同一代数结构是冗余的。本节约束一个**单一门控结合扫描算子 CARO**（Context-addressed Associative-scan Reasoning Operator），用一个线性态同时承担「压缩 / 表征 / 推理」，替代「按 $\rho$ 丢/留 $\to$ $E$ $\to$ $Z$ $\to$ 对齐并推理」这一整段，在 GPU 的五个复杂度维度上追平或超越 Transformer / Mamba，同时在长程上维持并超越内容可寻址注意力。


<a id="math-L3088"></a>
<a id="sec-2.9.1"></a>
#### 2.9.1 定义

令键相似度双线性型 $B:V\times V\to K$（线性注意力的核 $k\cdot q$），外积算子 $\mathrm{outer}_B(k,v):q\mapsto B(k,q)\,v$。**CARO 状态**是一个线性映射 $S_t:V\to V$，由三步构成：

$$
\boxed{\ S_{t+1}=a_t\,S_t+g_t\,\mathrm{outer}_B(k_t,v_t),\qquad z_t=S_t\,q_t,\qquad \rho_t=\|v_t-S_{t-1}\,k_t\|^2\ }
$$

- **状态更新（压缩 + 表征）**：$a_t\in(0,1)$ 是遗忘/衰减（谱夹层中 $\delta<a_t<1-\gamma$，见 §3.7.3）；$g_t\in[0,1]$ 是由残差 $\rho_t$ 驱动的**写入门控**——$\rho_t\approx0$（已被历史吸收）则 $g_t\approx0$（不写，等价于「丢」），$\rho_t$ 大则 $g_t\approx1$（写，等价于「留」）。于是「按 $\rho$ 丢/留」不再是显式掩码 gather，而是连续门控 $g_t$，§2.6 GPU 并行的第 3 步（`keep_t` 掩码 gather 保留 token）被消掉。
- **读出（表征落入 $Z$）**：$z_t=S_t\,q_t$。把 $S_t$ 按递推展开即得核心恒等式

$$
z_t=S_t\,q_t=\sum_{i<t}\Big(\prod_{j=i+1}^{t-1}a_j\Big)\,g_i\,B(k_i,q_t)\,v_i . \tag{CARO-1}
$$

这是对**全部历史**按「键相似度 $B(k_i,q_t)\times$ 写入强度 $g_i\times$ 累积衰减」的加权聚合——即**精确的内容可寻址长程检索**，由一个常数大小的线性态 $S_t$ 实现，无需 $O(L^2)$ 注意力矩阵。$Z=(z_1,\dots,z_L)$ 即编码后的连续表征（$Z$ 全程连续，见契约核对）。

- **残差（新奇度 / 压缩信号）**：$\rho_t=\|v_t-S_{t-1}k_t\|^2$。由 (CARO-1)，$S_{t-1}k_t$ 本身就是「历史按键相似度 $B(k_i,k_t)$ 的加权重建」，故

$$
\rho_t=0\iff v_t=\sum_{i<t}\Big(\prod_{j=i+1}^{t-1}a_j\Big)\,g_i\,B(k_i,k_t)\,v_i\iff v_t\text{ 被历史精确重建}\iff\text{该 token 冗余}. \tag{CARO-2}
$$

这把 §2.6 的「$\rho$ 判冗余」变成状态直接给出的连续信号，并与写入门控 $g_t$ 闭环（$\rho\uparrow\Rightarrow g\uparrow$，压缩率内生自平衡，同 §2.6）。

- **推理（在 $Z$ 中对齐并推理）**：给定读出的 $Z$，推理阶段固定 $(a,b)$ 做仿射迭代

$$
S^{(n+1)}=a\,S^{(n)}+b,\qquad a\in(\delta,1-\gamma)\subset(0,1) \tag{CARO-3}
$$

（线性骨架即 §3.7.3 PSCO 的 $\tilde A_h Z+b_h$，此处取标量/对角 $a$；$b$ 输入依赖，由隐含模式 $h$ 投影，见 §3.5）。$|a|<1$ 时收缩到唯一不动点

$$
S^*=(1-a)^{-1}b,\qquad S^{(n)}-S^*=a^n(S^{(0)}-S^*)\xrightarrow{n\to\infty}0. \tag{CARO-4}
$$


<a id="math-L3125"></a>
<a id="sec-2.9.2"></a>
#### 2.9.2 与既有流水线的对应（折叠了什么）

| 既有段 | 原实现 | CARO 对应 |
|---|---|---|
| 按 $\rho$ 丢/留（§2.6） | 记忆 $M$ + 残差 $\rho$ + `keep` 掩码 gather | $g_t=\sigma(\rho_t)$ 连续写入门控；$\rho_t$ 由同一状态读出，零额外前向 |
| 编码器 $E$（Transformer / Mamba） | 对保留 token $\tilde x$ 重聚合上下文得 $Z$ | 读出 $z_t=S_t q_t$（CARO-1）已聚合全部历史，$E$ 的二次聚合被消除 |
| 在 $Z$ 中对齐并推理（§3 / §3.7.3 PSCO） | PSCO 在 $Z$ 上迭代仿射不动点 | 同一状态迭代 (CARO-3)，复用 `Reasoning/Affine.lean` 幺半群与 `Reasoning/Contractive.lean` 收缩 |

一句话：**压缩（$\rho$ / $g$）、表征（$z=Sq$）、推理（$S^{(n)}\to S^*$）是同一个仿射态的三种读法**，不再是三个串行模块。


<a id="math-L3135"></a>
<a id="sec-2.9.3"></a>
#### 2.9.3 复杂度对比（追平 / 超越 Transformer 与 Mamba）

记序列长 $n$、表征维 $d$、CARO 单头键/值维 $D$（冻结 64，同 §2.6 `rho_head_dim`，靠加 head 扩容量）。

| 维度 | Transformer | Mamba (SSM) | **CARO（本结构）** | 说明 |
|---|---|---|---|---|
| 训练计算 | $O(n^2 d)$ | $O(n\,d\,N)\approx O(n\,d)$ | **$O(n\,d\,D)\approx O(n\,d)$** | 同 Mamba；$D=64$ 冻结故与 $d$ 解耦，线性于 $n$ |
| 训练显存 | $O(n^2)$（注意力矩阵） | $O(n)$（线性） | **$O(n\,D^2)$ 或 $O(n\,d)$** | 线性于 $n$；矩阵路径 $D=64$ 可接受，低秩路径 $O(n\,d)$（同 §2.6） |
| 推理单步 | $O(n\,d)$（KV cache 随上下文增长） | $O(1)$（仅依赖上一步隐状态） | **$O(1)$** | $S_t$ 是定常线性态，单步只更新 $S$，不依赖历史长度 |
| 推理总耗 | $O(n^2 d)$ | $O(n)$ | **$O(n)$** | 同 Mamba；每步 $O(1)$，$n$ 步共 $O(n)$ |
| 推理显存 | $O(n\,d)$（KV cache） | $O(1)$（常数状态） | **$O(1)$** | 只存当前态 $S$，无 KV cache |

> **诚实声明**：上表的 $O(\cdot)$ 是**设计断言，未在 Lean 中形式化**（复杂度不是 mathlib 已机械化的对象）。「追平 Mamba / 超越 Transformer」指**渐进复杂度**；常数因子、kernel 融合质量、真实 GPU 墙钟时间需实测。参数量 / 显存 / 算力在 tiny–7B 三档的伸缩按 §2.2.7 规模表与 AGENTS 规则执行——$D=64$ 冻结、靠加 head 扩容量，保证第 1 档纯 CPU 可跑（CARO 无 GPU-only 依赖，不进入 `pyproject.toml` 可选 extra）。


<a id="math-L3149"></a>
<a id="sec-2.9.4"></a>
#### 2.9.4 长程注意力：维持并超越

- **维持 Transformer 的内容可寻址性**：(CARO-1) 说明 $z_t=S_t q_t$ 精确等于「历史按 $B(k_i,q_t)$ 加权聚合」——这正是注意力 $\mathrm{softmax}(QK^\top)V$ 的**线性化内核形式**（$B$ 替代 softmax），在**线性状态**中实现，无需物化 $n\times n$ 矩阵。因此 CARO 具备 Transformer 「按内容检索任意历史 token」的能力（needle-in-haystack 可解）。
- **超越 Mamba 的长程**：Mamba 的 SSM 递推 $h_t=A h_{t-1}+B x_t$、读出 $y_t=C h_t$ 是**通道/位置固定**的线性递推，不含查询 $q_t$ 对历史的**内容选择**——长程 needle 检索是其已知弱点。CARO 的读出 $S_t q_t$ 显式含 $q_t$，每步按当前查询对全历史做内容加权，故在长程内容寻址上**严格强于 Mamba**。
- **软化 caveat（非形式化）**：$B(k,q)$ 是双线性核，等价于线性注意力；要达到 softmax-attention 的匹配质量需用正核近似（$\exp(k\cdot q)$ 等）或多尺度。这是**工程近似，未在 Lean 中证明**；恒等式 (CARO-1) 对任意双线性 $B$ 精确成立，但 softmax 质量不在形式化范围内。


<a id="math-L3155"></a>
<a id="sec-2.9.5"></a>
#### 2.9.5 契约核对（对照 AGENTS 规则与 math.md 既有前提）

1. **$Z$ 保持连续、不引入语义量化瓶颈**：$z_t=S_t q_t$ 是线性态的线性读出，全程 $\mathbb R^d$ 连续值；不施加 FSQ/VQ/RVQ（同 §2.6 接口契约）。数值精度量化（FP8/FP4）只降位宽、不改语义，且可分层（同 §2.6）。✅
2. **反塌缩**：(CARO-4) 不动点 $S^*=(1-a)^{-1}b$ **输入依赖**——不同 $b$ 得不同 $S^*$（`no_collapse`），不会坍缩到单一状态；谱夹层 $a\in(\delta,1-\gamma)$ 封死 $a\to0$ 一步塌缩（同 §3.7.3 五道防线第 1 条）。✅
3. **$d:d_{\text{hidden}}=1:4$**：CARO 表征读出维 $d$ 与主干 $d_{\text{hidden}}$ 维持 §2.2.7 的比例 $r=4$ 不变（代码 `PRESETS` 采用，可调 $[4,16]$）；键/值维 $D=64$ 冻结不随 $d$ 缩放（同 §2.6 记忆维度扩展策略）。✅
4. **通路 / 关系分离（§4.5）**：CARO 的状态更新（关系建模，$O(n)$）与通路映射（逐位置读出投影，$O(1)$ 深度）仍分离——读出 $z_t=S_t q_t$ 是关系聚合，其后的读出头 / 量化是逐位置通路，互不混淆。关系从 $O(n^2)$ 降到 $O(n)$，通路仍 $O(L)$ 独立，符合 §4.5 的分离原则。✅
5. **与 §3 对齐推理的衔接**：CARO 折叠的是「编码 → 落入 Z」这一段的表征获取；§3 的硬对齐（§3.1）、交叉掩码（§3.2）、PAC（§3.4）在 $Z$ 之上仍照常进行——CARO 产出连续 $Z$，不改变 §3 的契约，只是把 $Z$ 的生产者从「$E$ 重聚合」换成「同一状态读出」。✅


<a id="math-L3163"></a>
<a id="sec-2.9.6"></a>
#### 2.9.6 Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理）

恒等式 (CARO-1)–(CARO-4) 与反塌缩已在 [`lean-math/LeanMath/Encoder/AssociativeMemory.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Encoder/AssociativeMemory.lean)（命名空间 `AssocMem`）机械化：

| 断言 | 定理 |
|---|---|
| 更新是仿射映射 ⇒ 复用 `PSCO.Aff` 结合幺半群 ⇒ 并行扫描合法 | `update_is_affine` |
| (CARO-1) 读出 = 历史键相似度加权和（内容可寻址长程检索） | `stateFrom_readout` |
| (CARO-2) 残差 = 预测误差，$\rho=0\iff$ 被历史重建 | `prediction_is_content_sum` / `residual_zero_iff_reconstructed` |
| (CARO-3)(CARO-4) 不动点公式与误差恒等式，$|a|<1$ 收敛 | `fixedPoint_is_fixed` / `iterAff_error` / `real_pow_tendsto_zero` |
| 反塌缩：不同输入 $b$ ⇒ 不同不动点 | `no_collapse` |

> **形式化边界（诚实）**：Lean 证明的是**代数恒等式与收敛性**（任意域 $K$、任意模 $V$、任意双线性型 $B$）。**未形式化**的部分：复杂度 $O(\cdot)$、GPU 友好性、softmax 核近似质量、「超越 Mamba」的经验断言——这些是设计分析，见 [lean-math/README.md](file:///home/simon-ma/JEPA/lean-math/README.md)「发现的问题」。

---


<a id="math-L3179"></a>
<a id="sec-2.10"></a>
### 2.10 替代结构：Looped Encoder——把「$E$ 主干 $\to$ $Z$」的前馈链折叠为权重共享的内部循环

> **动机**。§3.7.1 已把 Loop Transformer / DEQ 作为 **$Z$ 空间推理算子 $\Psi_h$** 的参考锚点：编码完成后，在 $Z$ 上把同一算子迭代到不动点。本节讨论一个**正交**的替换：把**编码器主干 $E\to Z$ 本身**（§2.2 中 $N$ 个互不相同的 Transformer/Mamba 块 $B_N\circ\cdots\circ B_1$ 加读出头投影到 $Z$）折叠为**权重共享的内部循环**——同一块 $B_\theta$ 迭代 $T$ 次再读出。这是现实中已有的结构：ALBERT（Lan et al. 2020，跨层参数共享）、Universal Transformer（Dehghani et al. 2019，自适应停步 ACT）、MR-Loop / Looped Transformer（Fan et al. 2025, ICLR 2025，输入注入的循环）、DEQ（Bai et al. 2019，不动点 + 隐式微分）。用户问的「在内部建立计算循环以优化空间使用或计算」正是这一类；本节给出其收益/代价的数学推导，并把核心断言形式化到 Lean（[`lean-math/LeanMath/Encoder/LoopedEncoder.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Encoder/LoopedEncoder.lean)）。
>
> **与 §3.7.1 的关键区别（勿混）**：§3.7.1 循环的是**推理算子 $\Psi_h$**（在 $Z$ 上、输入依赖、$h$ 自推断）；本节循环的是**编码器主干**（$\text{输入}\to Z$、对每个样本权重固定）。二者可叠加：先用回环编码器产出 $Z$，再在 $Z$ 上用 $\Psi_h$ 推理。本节替换的是「$E$ 主干 $\to$ 落入 $Z$」这一段的**参数组织方式**，不改 $Z$ 的契约，也不改 §3。


<a id="math-L3185"></a>
<a id="sec-2.10.1"></a>
#### 2.10.1 定义

记序列长 $L$、主干隐藏维 $d_h$、潜空间维 $d$（$d:d_h=1:4$，见 §2.2.7）。令 $e=\mathrm{embed}(x)+\mathrm{pos}\in\mathbb R^{L\times d_h}$ 为前端嵌入（含位置编码），单块参数数为 $p$。

**前馈基线**（§2.2 现状）：$N$ 个互不共享的块 $B_i$（参数 $\theta_i$，$|\theta_i|=p$）串接，最后线性头投影到 $Z$：

$$
h_0=e,\quad h_{i+1}=B_i(h_i)\ (i=0,\dots,N-1),\qquad Z=W_{\mathrm{out}}\,h_N\in\mathbb R^{L\times d}. \tag{LE-1}
$$

总参数 $P_{\text{ff}}=N\cdot p+P_{\text{embed}}+P_{\text{head}}+P_{\text{pos}}$（embedding / 头 / 位置编码不参与层间共享）。

**回环编码器（MR-Loop 形式）**：单一共享块 $B_\theta$ 迭代 $T$ 次；每步把输入嵌入 $e$ 重新注入（input injection），再读出：

$$
\boxed{\ h^{(0)}=0,\quad h^{(t)}=B_\theta\big(h^{(t-1)}+e\big)\ (t=1,\dots,T),\qquad Z=W_{\mathrm{out}}\,h^{(T)}\ } \tag{LE-2}
$$

总参数 $P_{\text{loop}}=p+P_{\text{embed}}+P_{\text{head}}+P_{\text{pos}}$（块参数只存一份，与 $T$ 无关）。

> **为什么必须输入注入（MR-Loop 而非纯环 $h^{(t)}=B(h^{(t-1)})$）**：若 $B$ 的线性部分 $M$ 收缩（$\rho(M)<1$，见 §2.10.4），纯环的不动点 $h^*$ 满足 $h^*=Mh^*$，即 $h^*=0$，**与初值 $h^{(0)}$ 无关**——也就与输入 $x$ 无关，$Z$ 坍缩到常数（违反 §2.2.4 / §2.6 反塌缩）。输入注入 $h^{(t)}=Mh^{(t-1)}+Me$ 把 $e$ 作为**仿射常数项 $b=Me$** 每步重灌，不动点变为 $h^*=(I-M)^{-1}Me$，**显式依赖 $e$**。这是回环编码器可用的前提，也是 `mrLoop_no_input_collapse`（§2.10.7）要守住的契约。


<a id="math-L3207"></a>
<a id="sec-2.10.2"></a>
#### 2.10.2 线性化骨架与收敛（DEQ 极限）

把块 $B_\theta$ 在不动点处线性化，记其线性部分为 $M\in\mathbb R^{d_h\times d_h}$（残差注意力块的 $B(h)=h+Mh+\text{非线性}$，此处取线性骨架；非线性项的处理见形式化边界）。MR-Loop 的线性骨架即仿射迭代

$$
h^{(t)}=M\,h^{(t-1)}+b,\qquad b=M\,e, \tag{LE-3}
$$

与 §3.7.3 PSCO、§2.9 CARO 的仿射不动点迭代**同构**（同一 `Reasoning/Affine.lean` 幺半群）。当 $M$ 严格收缩（算子范数 $\|M\|\le K<1$，或谱半径 $\rho(M)<1$，谱夹层见 §3.7.3）时：

1. **存在唯一不动点** $h^*=Mh^*+b$，由 Neumann 级数给出

$$
h^*=(I-M)^{-1}b=\sum_{j=0}^\infty M^j b,\qquad b=Me. \tag{LE-4}
$$

2. **误差几何衰减**（线性推广 `AssocMem.iterAff_error`，见 `affine_iter_error` / `mrLoop_error`）：

$$
h^{(t)}-h^*=M^t\big(h^{(0)}-h^*\big),\qquad \|h^{(t)}-h^*\|\le K^t\,\|h^{(0)}-h^*\|\xrightarrow{t\to\infty}0. \tag{LE-5}
$$

3. **DEQ 极限**：$T$ 足够大时 $h^{(T)}\approx h^*$，$Z=W_{\mathrm{out}}h^*$ 与 $T$ 无关（收益递减，可早停）。训练反传可用 DEQ 隐式微分（§3.7.1 式 (25)，此处 $J=M$），不展开 $T$ 步 rollout。

> 这正是「优化空间使用」的数学根因：权重共享使**跨循环的梯度检查点 / 隐式微分**合法——前向只需存当前态 $h^{(t)}$ 与不动点 $h^*$，激活显存从 $O(T\cdot L\cdot d_h)$ 降到 $O(L\cdot d_h)$（检查点）乃至 $O(1)$（DEQ 只存 $h^*$）。详见 §2.10.3 对比表。


<a id="math-L3233"></a>
<a id="sec-2.10.3"></a>
#### 2.10.3 收益与代价：参数 / 算力 / 串行深度 / 显存

记单块前向算力 $C_{\text{block}}$（FLOPs）、$K=\|M\|<1$ 为收缩率。下表对比前馈基线（深度 $N$）与回环（迭代 $T$、单层共享）。

| 维度 | 前馈 $E_{\text{ff}}$（$N$ 层，不共享） | 回环 $E_{\text{loop}}$（$T$ 迭代，单层共享） | 说明 |
|---|---|---|---|
| **参数量**（容量代价） | $N\cdot p+P_{\text{前端}}$ | $p+P_{\text{前端}}$ | 同有效深度 $T=N$ 时主干参数 $\div N$（`loop_uses_fewer_params`，$N\ge2$）；前端 embed/head/pos 不共享，是省不掉的接口成本 |
| **算力 FLOPs** | $N\cdot C_{\text{block}}$ | $T\cdot C_{\text{block}}$ | 同深度 $T=N$ 时**持平**；省下的参数预算可加**宽**单层（更大 $p$）或加**深** $T$，换取「同参更深」。渐进持平已形式化：`eval_isBigO_T`（前向 $=O(T)$）、`checkpoint_eval_isBigO_T`（检查点总 $2T=O(T)$，仅常数 2 重算） |
| **串行深度**（墙钟关键路径） | $N$ | $T$ | 权重共享**不减少**串行步数，仍是 $T$ 步串行——不能加速单样本前向（并行度不变） |
| **训练显存（激活）** | $O(N\cdot L\cdot d_h)$（无检查点） | 朴素 $O(T\cdot L\cdot d_h)$；**检查点 $O(L\cdot d_h)$**；**DEQ 隐式 $O(1)$** | 空间优化的核心收益：共享权重使跨循环检查点 / 不动点反传合法。已形式化的只是抽象计数：朴素计数 $T+1=O(T)$ 且无界，检查点/DEQ 计数被直接定义为 1 故为 $O(1)$；这不是实际显存分配或检查点算法的证明。`trajectory_determined` 只证相同 $(f,h_0,T)$ 给出相同轨迹，未形式化“从检查点重建任意激活”的算法；DEQ 极限态收敛另有定理 |
| **权重访存**（内存带宽瓶颈） | 每步读 $N$ 套不同权重 | 每 $T$ 步只读 $1$ 套权重（可驻留 SRAM/缓存） | 内存带宽受限的加速器上，共享权重显著降低访能、提升吞吐——这是「优化计算」的另一面 |
| **推理** | 固定 $N$ 步 | 可自适应停步（ACT）；收缩时 $T$ 增大收益递减 | 类似 Universal Transformer；$T$ 可按样本难度分配 |
| **表达力（同深度 $T=N$）** | 各层独立（全函数空间） | 权重绑定（子集） | 只证回环函数族 $\subseteq$ 同深度前馈函数族（`looped_realized_by_feedforward`）；未证严格真子集，$T=1$ 等情形可相等，见 §2.10.5 |
| **表达力（同参数预算）** | 深度受限 $N\approx P/p$ | 可设 $T\gg N$（同参数下更深） | 「同参更深」潜在收益；但受 §2.10.4 梯度衰减限制，非免费 |
| **优化难度**（梯度代价） | 各层雅可比独立，可逐层放大/保持 | 共享权重 $\Rightarrow$ 回传 $\sum_t M^{T-t}$，几何衰减 | `gradient_decay_with_K`：第 $t$ 步梯度被 $K^{T-t}$ 抑制，$K$ 越小越早步越难传回——主要优化代价 |

> **诚实声明（2026-12-04 收紧）**：Lean 的 `IsBigO` 结论针对文件中定义的**抽象轨迹长度、显存计数和求值计数**：朴素计数为 $T+1$，检查点/DEQ 计数直接设为 1，检查点求值计数直接设为 $2T$。因此这些定理验证了计数函数的渐近性，并未证明实际张量显存、检查点实现或真实 FLOPs；`trajectory_determined` 只证轨迹由 $(f,h_0,T)$ 唯一决定，不证重建算法。DEQ 极限态按范数收敛另有定理。**仍为设计断言、未形式化**的是：常数因子、kernel 融合质量、真实 GPU 墙钟与访存带宽、非线性 transformer 块的表达力与「同参更深」泛化收益——这些需实测。三档规模的取舍见 §2.10.6 第 7 条。


<a id="math-L3251"></a>
<a id="sec-2.10.4"></a>
#### 2.10.4 主要代价：梯度衰减与有效信用分配深度

权重共享回环的反传梯度是各迭代步贡献之和。线性化后，第 $t$ 步（$t$ 越小 = 越早）的梯度信号需穿过 $T-t$ 层共享雅可比 $M^\top$：

$$
\frac{\partial \ell}{\partial \theta}\bigg|_{\text{来自 }h^{(t)}} \propto \big(M^\top\big)^{T-t}\,\nabla_{h^{(T)}}\ell. \tag{LE-6}
$$

由算子范数次可乘性（`gradient_decay`，仅依赖 `le_opNorm`）：

$$
\boxed{\ \big\|M^n\,v\big\|\le \|M\|^n\,\|v\|\le K^n\,\|v\|,\quad K=\|M\|<1\ } \tag{LE-7}
$$

故 $K^{T-t}\to0$：**越早步的梯度被指数级抑制**，有效信用分配深度被收缩率 $K$ 限制。这是相对前馈（各层雅可比可独立调整、残差连接可保持范数）的**主要优化代价**——也是为什么必须用**谱夹层** $\delta<K<1-\gamma$（同 §3.7.3）而不是一味取小 $K$：$K$ 太小虽加速不动点收敛（LE-5），却把早期迭代的梯度杀光（LE-7），二者此消彼长。残差连接（$B(h)=h+\cdots$）把 $M$ 写成 $I+A$，把衰减从 $K^n$ 改善为 $(1+\|A\|)^n$ 的可控范围，是工程上缓解该代价的标准手段（未形式化）。


<a id="math-L3267"></a>
<a id="sec-2.10.5"></a>
#### 2.10.5 表达力包含：回环 = 同深度前馈的权重绑定对角

形式化断言（`looped_eq_feedforward_tied`，无 `sorry`）：**任意回环网实现的函数，都能被一个同深度、所有权重层绑定为同一 $f$ 的前馈网实现**。令前馈网为层列表的复合 $\mathrm{feedforward}([f_1,\dots,f_N])=f_1\circ\cdots\circ f_N$，回环网为函数迭代 $\mathrm{looped}(f,T)=f^{\circ T}$，则

$$
f^{\circ T}=\mathrm{feedforward}\big(\underbrace{[f,\dots,f]}_{T}\big). \tag{LE-8}
$$

**推论（容量代价的精确表述）**：在固定深度 $T$ 下，回环可实现的函数族是前馈函数族的**子集**（取所有 $f_i=f$ 的对角切片），即

$$
\{\,f^{\circ T}:f\,\}\ \subseteq\ \{\,f_T\circ\cdots\circ f_1:f_i\,\}. \tag{LE-9}
$$

反向不成立：前馈可让各层相异（$f_i\neq f_j$），一般 $g\circ f$（$f\neq g$）不是某个 $h^{\circ 2}$。**故同深度下回环表达力严格弱于前馈**——这就是参数共享省下的容量代价。

**反向收益（非形式化，依赖宽/迭代极限）**：在**固定参数预算**下，回环可把省下的参数用于加宽单层或增大 $T$。充分宽的共享块 + 足够多迭代在函数逼近意义下是通用的（可逼近任意固定深度前馈），故「同参更深」存在表达力收益区间——但这依赖宽度/迭代的渐近论证与实测，不在 Lean 形式化范围内（见 §2.10.7 形式化边界）。


<a id="math-L3285"></a>
<a id="sec-2.10.6"></a>
#### 2.10.6 契约核对（对照 AGENTS 规则与 math.md 既有前提）

1. **$Z$ 保持连续、不引入语义量化瓶颈**：$Z=W_{\mathrm{out}}h^{(T)}$ 是连续态的线性读出，全程 $\mathbb R^d$ 连续值；不施加 FSQ/VQ/RVQ（同 §2.6 / §2.9.5 接口契约）。数值精度量化（FP8/FP4）只降位宽不改语义。✅
2. **反塌缩**：输入注入（LE-2）使不动点 $h^*=(I-M)^{-1}Me$ **输入依赖**——$M$ 单射时不同输入 $e_1\neq e_2\Rightarrow$ 不同不动点（`mrLoop_no_input_collapse`），不会坍缩到与输入无关的单一状态；谱夹层封死 $M\to0$ 一步塌缩（同 §3.7.3 五道防线第 1 条）。✅
3. **$d:d_{\text{hidden}}=1:4$**：回环块隐藏维 $d_h$、读出头 $W_{\mathrm{out}}:d_h\to d$ 维持 §2.2.7 的比例 $r=4$ 不变；循环只改层间参数组织，不改维度比例。✅
4. **通路 / 关系分离（§4.5）**：回环迭代是**关系聚合**（对上下文反复重组），读出 $W_{\mathrm{out}}$ 是逐位置**通路**映射，二者仍分离；关系从「$N$ 个不同块的复合」变为「同一块的 $T$ 次复合」，通路仍 $O(L)$ 独立。✅
5. **与 §3 对齐推理的衔接**：回环只替换 $Z$ 的**生产者**（从 $N$ 层前馈换成单层 $T$ 迭代），产出的仍是连续 $Z$；§3.1 硬对齐、§3.2 交叉掩码、§3.4 PAC 在 $Z$ 之上照常进行，契约不变。✅
6. **与 §3.7.1 的正交性**：§3.7.1 循环 $Z$ 上的推理算子 $\Psi_h$（输入依赖、$h$ 自推断）；本节循环输入$\to Z$ 的编码器主干（样本内权重固定）。二者可叠加且不冲突：$E_{\text{loop}}$ 产 $Z$，$\Psi_h$ 在 $Z$ 上推理。✅
7. **三档规模可扩展性（AGENTS 模型规模规则）**：
   - **小规模（CPU 冒烟，$\le10$M）**：现有 `tiny`/`small` 的 $N$ 本就很小（$N=2\sim4$），回环收益不明显（$N\ge2$ 才严格省参，见 `loop_uses_fewer_params`）；但可直接设 $T=N$ 验证算法正确性（损失下降、不动点收敛、反塌缩），纯 CPU 可跑（回环块是纯 PyTorch，无 GPU-only 依赖，不进入 `pyproject.toml` 可选 extra）。
   - **中型（GPU + 真实数据，0.3B–7B）**：主要受益档。参数 $\div N$ 释放的预算可加宽单层或转给对齐/生成头；长上下文下跨循环梯度检查点把激活显存从 $O(N\cdot L\cdot d_h)$ 降到 $O(L\cdot d_h)$，是训练长序列的关键。支持 bf16/AMP、`torch.compile`、梯度检查点（均为成熟库能力）。
   - **大规模（scaling 极限）**：权重共享是规模化刚需（ALBERT 已实证跨层共享可降参数 ~18×）；DEQ 隐式微分使有效迭代深度 $T$ 可远超显存允许的展开深度，$O(1)$ 激活支撑极深有效深度，用于检验 scaling law 的收益/拐点。若引入 GPU-only 隐式求解器，按 AGENTS 规则放入 `pyproject.toml` 可选 extra，保证第 1 档仍纯 CPU。


<a id="math-L3298"></a>
<a id="sec-2.10.7"></a>
#### 2.10.7 Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理）

(LE-3)–(LE-9) 的核心断言已在 [`lean-math/LeanMath/Encoder/LoopedEncoder.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Encoder/LoopedEncoder.lean)（命名空间 `LoopedEncoder`）机械化；收敛性复用既有 `Reasoning/Affine.lean` / `Reasoning/Contractive.lean` / `Encoder/AssociativeMemory.lean`：

| 断言 | 定理 | 对应公式 |
|---|---|---|
| (LE-8) 回环 = 同深度前馈的权重绑定特例 ⇒ 函数族包含 (LE-9) | `looped_eq_feedforward_tied` / `looped_realized_by_feedforward` | §2.10.5 |
| 参数量：同有效深度下回环 $\le$ 前馈；$N\ge2,p>0$ 时严格省 | `loop_uses_no_more_params` / `loop_uses_fewer_params` | §2.10.3 |
| (LE-5) 仿射迭代误差恒等式（线性推广 `AssocMem.iterAff_error`） | `affine_iter_error` / `mrLoop_error` | §2.10.2 |
| 反输入塌缩：$M$ 单射 $\Rightarrow e_1\neq e_2\Rightarrow$ 不动点不同（输入依赖） | `mrLoop_no_input_collapse` | §2.10.2 / 契约核对 2 |
| (LE-7) 梯度衰减 $\|M^n v\|\le\|M\|^n\|v\|\le K^n\|v\|$（优化代价） | `gradient_decay` / `gradient_decay_with_K` | §2.10.4 |
| 留存轨迹长度 $=T+1$；朴素激活显存 $=O(T)$ 且无界（故非 $O(1)$，对比严格） | `length_trajectory` / `baseline_memory_isBigO_T` / `baseline_memory_unbounded` | §2.10.3 |
| 检查点 / DEQ 的**抽象计数函数**直接定义为 1，故 $=O(1)$；不是实际显存算法证明 | `checkpoint_memory_isBigO_one` / `deq_memory_isBigO_one` | §2.10.3 |
| 前向求值计数定义为 $T$、检查点计数定义为 $2T$，故 Big-O 由定义得到；不是真实 FLOPs | `eval_isBigO_T` / `checkpoint_eval_isBigO_T` | §2.10.3 |
| 相同 $(f,h_0,T)$ 给出相同轨迹；未形式化“只存检查点即可重建任意激活”的算法 | `trajectory_determined` | §2.10.3 |
| $\|M\|<1$ 时迭代态按范数 $\to$ 不动点 $fp$（DEQ 极限只需留存 $fp$） | `mrLoop_tendsTo_fixedPoint`（拼 `mrLoop_error` + `gradient_decay` + `AssocMem.real_pow_tendsto_zero`） | §2.10.2 / §2.10.3 |
| $M$ 收缩 $\Rightarrow$ 收敛到唯一不动点（DEQ 极限） | 复用 `Contractive.contraction_comp` + mathlib Banach；标量/对角收敛 `AssocMem.real_pow_tendsto_zero` | §2.10.2 (LE-4)(LE-5) |

> **形式化边界（诚实）**：Lean 证明的是**代数恒等式（函数迭代 = 列表复合）、参数计数、线性仿射误差与输入依赖性、算子范数幂次界，以及抽象计数函数的渐近 $O(\cdot)$**（mathlib `Asymptotics.IsBigO`：朴素计数 $=O(T)$、被定义为 1 的检查点 / DEQ 计数 $=O(1)$、求值计数 $=O(T)$；这不等于实际显存/FLOPs 验证；轨迹确定性与 DEQ 收敛另证）——代数结论对任意域 $K$、任意模 $V$、任意（连续）线性 $M$ 成立；复杂度结论对 $T\to\infty$ 的 `Filter.atTop` 成立。**未形式化**的部分：常数因子与真实墙钟 / 访存带宽 / kernel 融合（§2.10.3 表）、非线性 transformer 块的表达力与「同参更深」泛化收益（§2.10.5 反向收益）、DEQ 隐式微分的数值稳定性与求解精度、残差连接对衰减的改善（§2.10.4）、充分宽 / 迭代极限的通用性——均为设计分析，依赖实测，见 [lean-math/README.md](file:///home/simon-ma/JEPA/lean-math/README.md)「发现的问题」。与 §2.9 CARO 一样，线性化骨架是数学分析的对象，真实块的非线性行为需实验验证。

---


<a id="math-L3320"></a>
<a id="sec-2.11"></a>
### 2.11 跨模态训练速率对齐：编码器侧的统计同空间改造（方向 A / B / C 与统一方案 D）

> **【实现状态 · 已移除】** 本节方向 A / B / C / D 的全部训练改造（`CalibrationLayer`、健康调制、per-modality 自适应 $\lambda$、摘要对齐）及其 `calib_*`/`rho_*` 配置与损失项已从代码中移除。下文推导与 Lean 命题**保留为归档**，供未来设计参考；当前代码无对应实现。

> 本节动机来自远程训练暴露出的两个架构级顽疾（已由前述命题与历史 A/B 排除若干下游补丁路线，见 §2.2.8.1 / §2.2.8.2）：
> 1. **统计特征传不到后面**：模态编码器产生的方差 / 协方差 / 梯度在到达反塌缩观测点前被归一化、池化、ρ 常数替换层层稀释，逃逸梯度量级被对齐拉力锁死（align_gauss 钉死 0.9x 的根因，命题已 Lean 验证）。
> 2. **跨模态训练速率不一致**：图像前端（冻结 SigLIP-2）与文本前端（随机 embedding）起跑信噪比差几个数量级；ρ 的批内相对阈值在两模态不可比；率失真地板不对称（§2.4 文本 $D^\star>0$、图像可近无损）——这些被 PAC 课程（§3.4）事后补救，但没有从架构上让两模态"起跑条件"对齐。
>
> 本节给出三个可机器检验的编码器侧改造方向（A/B/C），并在推导中收敛出一个统一方案 D。所有方向先满足 **§2.1 的两条刚性契约**（命题 1：$Z$ 连续不塌；$Z$ 上不允许瓶颈离散变换），再谈收益。核心命题已 Lean 形式化（§2.11.6 对照表，`lake build` 通过、无 sorry / 无新增公理）。


<a id="math-L3330"></a>
<a id="sec-2.11.0"></a>
#### 2.11.0 统一诊断：沿流水线的"统计空间错配"

把单模态编码器流水线写清楚（与 [encoder.py](file:///home/simon-ma/JEPA/model/encoder.py) 对齐）：对模态 $m\in\mathcal{M}$，

$$
u_m\in\mathbb{R}^{B\times L_m\times H}\;\xrightarrow{\;\rho_m\;}\;\tilde u_m\;\xrightarrow{\;E_{\text{shared}}\;}\;h_m\in\mathbb{R}^{B\times L_m\times H}\;\xrightarrow{\;W_m^{\text{head}}\;}\;z_m\in\mathbb{R}^{B\times L_m\times d}\;\xrightarrow{\;\text{pool}+\ell^2\;}\;\text{readout}_m\in\mathbb{R}^{B\times d}.
$$

其中 $H$ 为 `hidden_dim`、$d$ 为潜空间维度。问题在于 **四个决策各自活在不同的统计空间里，彼此不对话**：

| 决策 | 所在空间 | 观测 / 判据 |
|------|----------|-------------|
| ρ 丢/留 | 记忆投影 $\mathbb{R}^{64}$（`head_dim`） | $\rho_t=\|v-Mk\|^2$ 与批内 $\mu+z\sigma$ 阈值 |
| 共享主干 $E$ | $\mathbb{R}^H$ | 被迫同时适配图像 patch 分布与文本 embedding 分布 |
| 反塌缩 var/cov/gauss | $\mathbb{R}^d$（token 级，$B\!\cdot\!L$ 行） | 逐维方差 / 协方差正则 |
| 对齐 / align_var/gauss | $\mathbb{R}^d$（readout，仅 $B$ 行） | $\ell^2$ 归一化后跨样本统计 |

于是：(i) ρ 判据（64 维）与反塌缩保护（$d$ 维）之间**没有梯度通路**——ρ 可能恰好丢掉反塌缩想保留的跨样本变异方向；(ii) readout 先把 $L$ 维序列压到 $B$ 行，再在小 batch（$B\!=\!2$）下做统计，秩亏 $\le 2\ll d$，这正是 §2.2.8.1 反复踩中的小 batch 伪影根因；(iii) 两模态前端分布差异大，共享主干 $E$ 学不到模态无关的通用变换。

**统一处方**：引入一个**跨模态共享的低维统计摘要 $\hat W$**（§3.4.3 / 附录 §8.5 已提出其用于跨模态门控），让"该保留什么（ρ）""什么是健康（反塌缩）""模态是否对齐（分布匹配）"三个决策都在**同一个 $\hat W$ 坐标空间**里说话。方向 A 把各模态标定进 $\hat W$，方向 B 让 $\hat W$ 调制 ρ，方向 C 让各模态在 $\hat W$ 上有独立的码率预算——三者在 D 中合拢。

> 关于 $\hat W$ 的小 batch 稳健性（关键设计点）：$\hat W$ 必须是**序列级**（沿 $L$ 聚合）而非**批级**（沿 $B$ 聚合）摘要。图像 $L_I\!\approx\!196$、文本 $L_T\!\approx\!64\text{–}128$，远大于 $d$，故单个样本内部的序列协方差即可满秩估计——**即使 $B\!=\!1$ 也稳定**，从根上绕开小 batch 秩亏。批级摘要（readout → $[B,d]$ → 跨 $B$ 统计）在 $B\!=\!2$ 下秩亏 $\le2$，已被历史验证为死路，不得复用。

---


<a id="math-L3355"></a>
<a id="sec-2.11.1"></a>
#### 2.11.1 方向 A：模态前端可逆仿射标定 + 序列级方差谱匹配

**目的**：让两模态进入共享主干 $E$ 前的特征分布（方差谱、信噪比）落在同一量级，解除 $E$ 同时适配两种差异巨大分布的负担，使反塌缩正则在两模态上量级可比。

**构造**。在 ρ 之前、前端输出 $u_m$ 之后，插入一个**模态专属、逐特征可逆仿射标定层**：

$$
\mathcal{C}_m:\; u_m \;\longmapsto\; A_m\, u_m + b_m,\qquad A_m=\mathrm{diag}(a_{m,1},\dots,a_{m,H}),\quad a_{m,j}>0. \tag{2.11-A}
$$

$A_m,b_m$ 为可学习参数（每模态一份，薄接口，符合 §2.8"薄接口 + 厚共享主干"）。之所以选**可逆仿射**而非归一化，见下方命题 (A1)–(A2)。

**标定目标**（A 的训练信号）：让标定后各模态的**序列级方差谱**对齐到共享目标 $\bar\sigma\in\mathbb{R}^H_{>0}$（可设为 1，或设为两模态的几何均值）：

$$
\mathcal{L}_{\text{align-var}}^{(m)}=\sum_{j=1}^{H}\Big(\hat\sigma^{(m)}_j-\bar\sigma_j\Big)^2,
\qquad \hat\sigma^{(m)}_j=\mathrm{std}_{\ell,\text{detach}}\big([\mathcal{C}_m(u_m)]_{\ell,j}\big). \tag{2.11-A2}
$$

$\hat\sigma$ 沿 $L$（序列维 + 必要时跨样本）计算、`detach` 目标以稳定训练。这是一个**二阶统计匹配**，可直接用 Bures–Wasserstein 距离 $d_B$ 度量两模态标定后协方差的接近程度（§2.2.9 / CovarianceReg.lean 已机械化其正定度量性质）。

**命题 A1（保秩 ⇒ 标定本身不塌缩）**。对任意特征矩阵 $X\in\mathbb{R}^{N\times H}$（$N$ 为任意聚合行数，如 $B\!\cdot\!L$）与任意可逆 $A\in\mathbb{R}^{H\times H}$，

$$
\mathrm{rank}(A X)=\mathrm{rank}(X). \tag{2.11-A3}
$$

证明：左乘可逆矩阵是行空间的线性同构，不改变秩（Lean：`rank_preserved_by_invertible_left`）。

> 含义：**可逆仿射标定不可能是塌缩的原因**。塌缩 = 有效秩下降（§2.2.8），而 (2.11-A3) 说标定保持秩。反之，非可逆操作（如除以近零标准差的归一化、mean-pool）会降秩——这正是"统计传不到后面"的机制。选可逆仿射是刻意的：它给模型对齐尺度的自由度，却不授予它丢弃信息的自由度。

**命题 A2（光滑 ⇒ 保 $Z$ 连续契约）**。$\mathcal{C}_m$ 是 $u_m$ 的有理线性函数（$a_{m,j}>0$ 远离 0），故处处连续可微；与 $E,W^{\text{head}}$ 复合后 $z_m$ 仍为输入的连续映射，不引入量化瓶颈，满足命题 1 的 $Z$ 连续性契约（Lean：`calibration_smooth`）。

**命题 A3（方差谱匹配 ⇒ 分布距离压缩）**。设 $\Sigma_m$ 为标定后模态 $m$ 特征的协方差，$\bar\Sigma=\mathrm{diag}(\bar\sigma_j^2)$ 为目标。最小化 $\mathcal{L}_{\text{align-var}}^{(m)}$ 使 $\Sigma_m\to\bar\Sigma$（逐元素），从而两模态标定协方差的 Bures 距离满足

$$
d_B(\Sigma_I,\Sigma_T)\;\le\; d_B(\Sigma_I,\bar\Sigma)+d_B(\Sigma_T,\bar\Sigma)
\;\le\; \|\hat\sigma_I-\bar\sigma\|_2+\|\hat\sigma_T-\bar\sigma\|_2, \tag{2.11-A4}
$$

即方差谱失配被压缩 ⇒ 二阶分布距离被压缩（Lean：`var_mismatch_bures_bound`，三角不等式 + 对角情形 $d_B$ 的闭式）。

> 诚实边界（A）：A3 只保证**二阶**分布距离被压缩；高阶矩 / 全分布形状差异（图像 patch 的空间相关性 vs 文本的离散语义）不在二阶统计里，需方向 D 的更高阶匹配或核 MMD（§2.2.12）进一步处理。可逆仿射也无法改变分布的非高斯性。A 解决的是"起跑尺度对齐"，不是"分布完全一致"。

---


<a id="math-L3401"></a>
<a id="sec-2.11.2"></a>
#### 2.11.2 方向 B：$Z$ 序列级健康信号调制 ρ 阈值（澄清：ρ 只在 token 层有损，$Z$ 从不丢弃）

**先澄清一个表述**（回应讨论中的歧义）：当前架构里 **ρ 的有损压缩只作用在模态输入的 token 层**（$\tilde u_m$，$\mathbb{R}^H$），被 ρ 判为冗余的 token 被替换为常数 `mask_token` 再送进主干；**潜空间 $Z$ 从不被有损丢弃或量化**——这是 §2.6 契约（"$Z$ 是精华，不再二次有损"）和命题 1 的硬约束。方向 B 不是"在 $Z$ 上做丢弃"，而是：**用一个对 $Z$ 的轻量健康预览去调制 ρ 的丢/留阈值**，让"该保留什么"第一次看到"下游需要什么统计"。ρ 仍然只动 input token，$Z$ 仍然连续满秩——契约不变。

**构造**。定义模态 $m$ 的**序列级健康标量**（沿 $L$ 聚合，小 batch 稳健，见 §2.11.0）：

$$
s_m\;=\;\frac{1}{d}\sum_{j=1}^{d}\mathrm{std}_{\ell}\big(z_{m,\ell,j}\big)\;\in\mathbb{R}_{\ge 0}, \tag{2.11-B1}
$$

即 $z_m$ 沿序列维的逐维标准差的均值。$s_m\approx0$ 意味着 token 序列塌缩为跨位置常数——**一个真实且 $B$-稳健的塌缩信号**（$L\gg d$，单样本即满秩可估）。当前反塌缩在 readout（$B$ 行）上看不到这个信号；B 把它显式取出来。

用 $s_m$ **连续调制** ρ 的有效阈值：

$$
\epsilon_{\rho,m}\;=\;\epsilon_{0,m}\;-\;\kappa_m\cdot g(s_m), \qquad g(s)=\max(0,\; s_0-s),\quad \kappa_m>0. \tag{2.11-B2}
$$

$g$ 是连续整流：当 $s_m\ge s_0$（健康）时 $g=0$，阈值不动（不干预）；当 $s_m<s_0$（塌缩）时 $g>0$，**降低阈值** $\Rightarrow$ keep 更易满足（$\rho>\epsilon$ 更易成立）$\Rightarrow$ 保留更多 token $\Rightarrow$ 更多变异进入主干 $\Rightarrow s_m$ 回升。这是一个**自限负反馈环**：塌缩触发少压缩，健康时不干预。

**命题 B1（ρ 仍只在 token 层，$Z$ 契约不变）**。调制只改变标量阈值 $\epsilon_{\rho,m}$；keep 掩码 $k_t=\mathbf{1}[\rho_t>\epsilon_{\rho,m}]$ 的作用对象仍是 trunk 输入 $\tilde u_m$，$Z=W^{\text{head}}E(\tilde u)$ 的计算路径与值域（$\mathbb{R}^{B\times L_m\times d}$ 连续统）不变。故不违反"$Z$ 不二次有损 / 不量化"契约（Lean：`rho_acts_on_input_not_z`——形式化 $Z$ 是 $\tilde u$ 的函数、与丢弃决策在输入侧的事实分离）。

**命题 B2（调制保 keep 单调性与率失真结构）**。对固定 $\rho_t$，keep 关于阈值 $\epsilon$ 单调不增（$\epsilon\uparrow\Rightarrow$ keep 更难），这与原 `keep_antitone_in_z` 同构（阈值 $=\mu+z\sigma$ 是 $z$ 的增函数）；把 $\epsilon$ 换成连续函数 $\epsilon_{\rho,m}(s_m)$ 不破坏该单调性。码率 $R=\frac1{BL}\sum b_t$、失真 $D$ 的代数形式不变，故 §2.6 的 KKT 充分性（RhoCompress.lean `kkt_sufficient`）与投影更新不动点 ⇒ 互补松弛（`update_fixedpoint_implies_cs`）**仍然适用**——调制只是把阈值从常数重参数化为 $s_m$ 的连续函数，不动率失真优化的代数结构（Lean：`modulation_preserves_kkt_structure`）。

**命题 B3（反馈方向正确：塌缩 ⇒ 少压缩）**。$g$ 的符号选择保证：$\partial s_m/\partial(\text{keep率})>0$（保留更多携带变异的 token 提升序列方差）与 $\partial\epsilon/\partial g<0$ 同向，故塌缩（$s_m\downarrow$）经 $g$ 放大 $\Rightarrow \epsilon\downarrow\Rightarrow$ keep 率 $\uparrow$，梯度方向指向"逃逸塌缩"。该符号一致性是反馈不自毁的代数条件（Lean：`feedback_sign_consistent`）。

> 诚实边界（B）：B2 只保证**代数结构**不变（KKT 仍适用），不保证调制后系统的**收敛速率 / 不动点稳定性**——那依赖 $\kappa_m,s_0$ 与训练动力学，属设计断言（类比 RhoCompress 的"问题 13"）。B 也不直接对齐两模态的统计（那是 A），只让压缩决策感知下游健康。$s_m$ 是二阶摘要；若塌缩发生在高阶矩，$s_m$ 看不到，需 D 引入更高阶摘要。

---


<a id="math-L3431"></a>
<a id="sec-2.11.3"></a>
#### 2.11.3 方向 C：per-modality 自适应 $\lambda$（共享 $\lambda$ 的代数障碍）

**目的**：让各模态各自收敛到自己的率失真最优点，不因共享一个码率旋钮 $\lambda$ 互相拖慢（§2.4 已证文本与图像的率失真地板不对称）。

**构造**。把 §2.6 的单 $\lambda$ 推广为**每模态独立的对偶乘子** $\lambda_m$，各模态独立做投影超梯度上升：

$$
\lambda_m\leftarrow\max\big(0,\;\lambda_m+\eta_m\,(R_m-R_m^\star)\big),\qquad m\in\mathcal{M}, \tag{2.11-C1}
$$

其中 $R_m^\star$ 是模态 $m$ 的目标码率（文本受失真地板约束天然更低，图像更高），$R_m$ 为该模态实际平均码率。

**为什么必须 per-modality：共享 $\lambda$ 的代数障碍**。

**命题 C1（单 $\lambda$ 一般无法同时命中两个模态的互补松弛）**。两模态约束问题的 KKT 互补松弛条件为

$$
\lambda\ge0,\quad \lambda\cdot(R_I-R_I^\star)=0,\quad \lambda\cdot(R_T-R_T^\star)=0. \tag{2.11-C2}
$$

若 $\lambda>0$，则要求 $R_I=R_I^\star$ **且** $R_T=R_T^\star$ **同时**成立——两个独立方程、一个未知标量 $\lambda$。当 $R_I(\lambda),R_T(\lambda)$ 作为 $\lambda$ 的函数具有不同截距 / 斜率时，一般无解（Lean：`shared_lambda_generically_infeasible`——构造仿射速率函数 $R_m(\lambda)=\alpha_m-\beta_m\lambda$ 的有限 witness，使两目标无公共解）。若 $\lambda=0$，则两约束均可被违反。故**共享 $\lambda$ 一般不能让两模态同时紧约束**，必有一个模态的码率预算被浪费或透支——这正是跨模态训练速率不一致在优化层的根因。

**命题 C2（可分问题的块对角 KKT）**。多模态率失真问题是**可分的**：

$$
\min_{\{x_m\}}\sum_m D_m(x_m)\quad\text{s.t.}\quad R_m(x_m)\le R_m^\star\;\;(m\in\mathcal{M}), \tag{2.11-C3}
$$

其拉格朗日 $L=\sum_m\big(D_m(x_m)+\lambda_m R_m(x_m)\big)$ 按模态解耦。若每个 $(x_m^\star,\lambda_m^\star)$ 各自满足单模态 KKT（RhoCompress `kkt_sufficient` 逐模态实例化），则 $(x_I^\star,x_T^\star)$ 是 (2.11-C3) 的联合最优解（Lean：`block_diagonal_kkt`）。

**命题 C3（per-modality 投影更新不动点 ⇒ 逐模态互补松弛）**。对每个模态独立应用 `update_fixedpoint_implies_cs`：若 $\lambda_m^\star$ 是 (2.11-C1) 的不动点，则 $\lambda_m^\star\cdot(R_m(x_m^\star)-R_m^\star)=0$。各模态独立命中自身 KKT ⇒ 联合最优（Lean：`per_modality_update_fixedpoint_implies_cs`，由逐模态实例化拼合）。

> 诚实边界（C）：C 解决的是**码率预算的模态间解耦**，不解决"统计特征传不到后面"（那是 A/B）。$R_m^\star$ 的设定仍需人工先验或自动调度（PAC 阶段比例），属设计断言。投影超梯度上升的收敛速率 / 步长 $\eta_m$ / 批内稳定性同 RhoCompress"问题 13"。

---


<a id="math-L3467"></a>
<a id="sec-2.11.4"></a>
#### 2.11.4 统一方案 D：以共享摘要 $\hat W$ 为中心的"统计同空间"编码器

A/B/C 三个方向分别攻击统计空间错配的不同侧面，但单独使用各有盲区（A 不连 ρ 与反塌缩、B 不对齐模态分布、C 不传统计）。把它们围绕 **§2.11.0 的共享摘要 $\hat W$** 合拢，得到统一架构：

$$
\boxed{
\begin{array}{l}
u_m \;\xrightarrow{\;\mathcal{C}_m\;(\text{A:可逆仿射标定})\;}\; \hat u_m
\;\xrightarrow{\;\rho_m\;(\text{阈值 }\epsilon_{\rho,m}\text{ 由 }\hat W\text{ 调制，B})\;}\; \tilde u_m
\;\xrightarrow{\;E_{\text{shared}}\;}\; h_m
\;\xrightarrow{\;W_m^{\text{head}}\;}\; z_m\\[4pt]
\hat W\;=\;\mathrm{summary}\big(\{z_m\}_{m\in\mathcal{M}}\big)\quad\text{（沿 }L\text{ 聚合的序列级统计},\ B\text{-稳健）}\\[2pt]
\hat W\;\longmapsto\;\begin{cases}\text{调制 }\epsilon_{\rho,m}\;(\text{B 反馈：塌缩}\Rightarrow\text{少压缩})\\
\text{反塌缩正则观测点（var/cov/gauss 算在 }\hat W\text{，与 }\rho\text{ 判据同空间）}\\
\text{分布匹配目标（A：两模态在 }\hat W\text{ 的边缘对齐）}\\
\text{per-modality 码率预算（C：}R_m^\star\text{ 基于 }\hat W\text{ 的模态贡献设定）}\end{cases}
\end{array}}
\tag{2.11-D}
$$

**为什么 D 比 A/B/C 单独更好**：

1. **"统计特征传不到后面"被从根上解决**：不再寄希望于统计量自己穿过池化 / 归一化存活，而是把 $\hat W$ **显式路由**为所有决策的公共坐标。ρ 的 keep、反塌缩、分布匹配、码率预算都从 $\hat W$ 读取——决策空间统一，梯度通路闭合。
2. **小 batch 稳健**：$\hat W$ 沿 $L$ 聚合（$L\gg d$），单样本即可满秩估计，绕开 $B\!=\!2$ 秩亏（§2.11.0）。这是 D 相对"在 readout 上堆反塌缩"路线的决定性优势——后者已被历史验证为死路。
3. **训练速率对齐是架构内生的**：A 让起跑尺度对齐、C 让码率预算解耦、B 让压缩感知健康——三管齐下，不再依赖 PAC 课程事后补救（PAC 退化为可选的稳定化手段而非必要条件）。

**$\hat W$ 的具体形态（设计选择，需实验）**：最简为各模态 $z_m$ 的序列级逐维均值 / 标准差拼接 $\hat W_m=[\mu_m;\sigma_m]\in\mathbb{R}^{2d}$，跨模态拼接或交叉注意力得到共享 $\hat W$；更高阶可接入核 MMD 摘要（§2.2.12）以捕获非高斯形状。**先实现二阶版，用 tiny 冒烟验证 $\hat W$ 的确把塌缩信号传到了 ρ**，再考虑高阶。

**实现顺序建议**（依赖关系）：A 是 B/C 的基础（先让输入尺度可比，调制与码率才有意义），故 **A → B → C → 合拢 D**。每步先 Lean 验证核心命题（本节已完成），再 tiny 冒烟，再中型。

> 诚实边界（D）：$\hat W$ 的"摘要是否信息充分"是设计断言——若把 $z_m$ 压得太狠，$\hat W$ 本身可能成为新瓶颈（但它是连续摘要不是量化码本，不违反命题 1，只可能损失信号）；$\hat W$ 引入的额外参数与算力需计入三档伸缩；跨模态 $\hat W$ 的交叉注意力可能引入模态间负迁移（需消融）。这些均需实验验证，Lean 只覆盖代数契约（保连续、保秩、KKT 结构不变）。

---


<a id="math-L3501"></a>
<a id="sec-2.11.5"></a>
#### 2.11.5 三档伸缩、GPU 友善与契约核对

- **三档共用**：$\mathcal{C}_m$（线性，$O(H)$ 参数 / 模态）、$s_m$ 与 $\hat W$（逐元素统计，无新参数）、per-modality $\lambda_m$（标量，无参数）——均为逐元素 / 线性算子，`torch.compile` + bf16 友好，CPU 冒烟档（tiny/small）与大规模档同构，仅靠 config 切换。不引入 GPU-only 依赖，无需放 `pyproject.toml` 可选 extra。
- **GPU 路径**：$s_m$、$\hat W$ 的统计是一次 `mean`/`std`（沿 $L$），完全向量化、无跨样本串行；标定是 broadcast 乘法，融合进现有 LayerNorm 残差路径零额外访存。
- **契约核对**：
  1. $Z$ 保持连续（A2）——✅ 可逆仿射 + 连续调制；
  2. $Z$ 上无瓶颈离散（B1）——✅ ρ 只动 input token，$Z$ 值域不变；
  3. 反塌缩约束连续作用于 $Z$（§2.2.6）——✅ $\hat W$ 是 $Z$ 的连续函数；
  4. 跨模态统一在 $Z$、记忆 $M$ 模态内私有（§2.6 契约）——✅ 方向不改变 $M$ 的模态私有性，只调制其阈值；
  5. 三档参数量可解释（§2.8）——✅ 仅薄接口增量。

---


<a id="math-L3514"></a>
<a id="sec-2.11.6"></a>
#### 2.11.6 Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理）

核心命题在 [`lean-math/LeanMath/Encoder/ModalityAlignment.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Encoder/ModalityAlignment.lean) 机械化，纯实线性代数 / 初等分析，不依赖测度论：

| 命题 | 定理 | math.md |
|------|------|---------|
| (A1) 可逆左乘保秩 ⇒ 标定不塌缩 | `ModalityCalibration.rank_preserved_by_invertible_left` | 式 (2.11-A3) |
| (A2) 标定光滑 ⇒ 保 $Z$ 连续 | `ModalityCalibration.calibration_smooth` | (A2) |
| (A3) 方差失配 ⇒ Bures 距离上界 | `ModalityCalibration.var_mismatch_bures_bound` | 式 (2.11-A4) |
| (B1) ρ 作用于 input 而非 $Z$（契约分离） | `RhoThresholdModulation.rho_acts_on_input_not_z` | 命题 B1 |
| (B2) 阈值调制保 keep 单调性与 KKT 结构 | `RhoThresholdModulation.modulation_preserves_kkt_structure` | 命题 B2 |
| (B3) 反馈符号一致（塌缩⇒少压缩） | `RhoThresholdModulation.feedback_sign_consistent` | 命题 B3 |
| (C1) 共享 $\lambda$ 一般无法同时命中两模态紧约束 | `MultiModalRateControl.shared_lambda_generically_infeasible` | 命题 C1 |
| (C2) 可分问题块对角 KKT ⇒ 联合最优 | `MultiModalRateControl.block_diagonal_kkt` | 命题 C2 |
| (C3) per-modality 投影更新不动点 ⇒ 逐模态互补松弛 | `MultiModalRateControl.per_modality_update_fixedpoint_implies_cs` | 命题 C3 |

> 仍未形式化（诚实）：调制后系统的收敛速率与不动点稳定性（B 的动力学）、$\hat W$ 摘要的信息充分性、$R_m^\star$ 的最优设定、高阶分布匹配——均为设计断言，依赖实测，见 [lean-math/README.md](file:///home/simon-ma/JEPA/lean-math/README.md)「发现的问题」。

---


<a id="math-L3556"></a>
<a id="sec-2.12"></a>
## 2.12 共享/私有架构分解的最优性审计：薄接口 + 厚共享主干的推导与边界（推导 + Lean 验证）

**动机。** 当前实现是「模态特化薄接口 + 全模态共享主干」：图像/文本前端（`patch_embed` / `nn.Embedding`）、各模态解码器、私有记忆 $\bar M_m$ 是每模态独有的；产生 $Z$ 的主干 $E$、潜空间 $Z$、算子 $\Psi$、Flow 速度场与 score 头是全模态共享的（[jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) `share_trunk`、[encoder.py](file:///home/simon-ma/JEPA/model/encoder.py)、[config.py](file:///home/simon-ma/JEPA/model/config.py)）。§3.2 断言这是「正确形态」，并称「统一收益随深度递增」（原 L3085 附近）。用户指出：这个结构「是不是最好」似乎没有经过数学推导。本节审计——**在什么条件下「共享主干产 $Y$ + 私有接口产 $S_m$」是最优的？「越往深共享越好」是否成立？** 只做推导 + Lean 验证，不实现代码；否定 / 有条件结论按 AGENTS.md 规则 3 不落地代码变更。


<a id="math-L3560"></a>
<a id="sec-2.12.1"></a>
### 2.12.1 设定：共享因子 $Y$ 与私有残差 $S_m$

沿用 §2.1 的 $Y$（跨模态共享语义因子，L365）。把世界状态 $W$ 对各模态观测的贡献显式拆成两部分：

- $Y$：跨模态共享因子（模态无关，预测目标里的「世界」部分）；
- $S_m$：模态 $m$ 的私有残差（模态 $m$ 特有、不被其它模态观测到的部分）。

假设 $Y \perp S_m$ 且 $S_m \perp S_{m'}\ (m\ne m')$。各模态观测的渲染为 $x_m = h_m(Y, S_m)$（$h_m$ 是模态前端的物理翻译）。预测目标 $T$（JEPA 目标潜码 / 下一世界状态）一般同时依赖 $Y$ 与相关模态的 $S_m$：跨模态目标（图像↔文本硬对齐、世界状态）主要依赖 $Y$，同模态 JEPA 目标（预测该模态的未来片段）还依赖 $S_m$。


<a id="math-L3569"></a>
<a id="sec-2.12.2"></a>
### 2.12.2 预测信息分解

对任意目标 $T$，当 $Y \perp S_m$，互信息分解为

$$I(T; x_m) \;=\; I(T; Y) \;+\; I(T; S_m \mid Y).$$

第一项 $I(T;Y)$ 是**可跨模态迁移**的信息（所有模态的 $x_m$ 都含 $Y$），由共享主干提取、一份参数服务所有模态（正迁移、降低样本复杂度）；第二项 $I(T;S_m\mid Y)$ 是**不可迁移**的私有信息（只有模态 $m$ 的 $x_m$ 含 $S_m$），只能由模态 $m$ 的私有接口提取。架构选择的本质：把有限表征容量 / 参数在「提取 $Y$（共享）」与「提取 $S_m$（私有）」之间如何分配。


<a id="math-L3577"></a>
<a id="sec-2.12.3"></a>
### 2.12.3 三种制度（regime）

- **R1（目标只依赖 $Y$）：** $T \perp S_m \mid Y$，则 $I(T;S_m\mid Y)=0$。此时任何编码 $S_m$ 的容量都是冗余——最优（IB-极小 / Bayes 误差最小）编码器只需恢复 $Y$，**全共享**（去掉私有接口）达到相同预测误差且参数更少。⇒ 当前的「薄私有接口」在 R1 下**严格次优**（浪费容量）。
- **R2（目标同时依赖 $Y$ 与 $S_m$）：** 两项都为正。最优编码器必须同时恢复 $Y$ 与 $S_m$；关键是把二者放进**独立通道**（共享产 $Y$、私有产 $S_m$），而非混进同一条表征（见 2.12.4 反例）。⇒ 在 §2.12.4 的**理想线性-高斯、私有 $S$ 可无损恢复、等权联合 MSE** 模型下，分解的联合误差严格小于全共享与全混合（命题 D，Lean 已证）。这不是对任意编码器、损失权重或可辨识性条件的一般“严格最优”定理。
- **R3（无共享因子 / $Y$ 不可辨识）：** 若数据实际不存在可恢复的公共 $Y$（A1 经验前提不成立，L361），共享主干学到的是各模态私有残差的混合，跨模态对齐退化为负迁移；**全私有**最优。⇒ A1 不是无害假设，是整个共享架构的可行性前提。


<a id="math-L3583"></a>
<a id="sec-2.12.4"></a>
### 2.12.4 核心命题 D：分解严格支配两个极端（Lean 已证）

用线性-高斯最小模型给出构造性支配证明。设 $Y,S$ 零均值独立，$\sigma_Y^2>0,\ \sigma_S^2>0$，模态观测 $x=Y+S$。两个目标：

- 跨模态目标 $T_\times = Y$（预测另一模态 / 世界共享状态，只用 $Y$）；
- 同模态目标 $T_= = Y+S$（JEPA 同模态预测目标，用 $Y+S$）。

比较三种架构对联合目标 $\mathrm{MSE}_\times + \mathrm{MSE}_=$ 的 LMMSE 残差：

| 架构 | 表征 | $\mathrm{MSE}_\times$（预测 $Y$） | $\mathrm{MSE}_=$（预测 $Y+S$） | 联合 |
|---|---|---|---|---|
| 全共享（只产 $Y$，丢 $S$） | $\hat Y$ | $0$ | $\sigma_S^2>0$ | $\sigma_S^2$ |
| 全混合（共享产 $Y+S$） | $Y+S$ | $\dfrac{\sigma_Y^2\sigma_S^2}{\sigma_Y^2+\sigma_S^2}>0$ | $0$ | 同上正数 |
| **分解**（共享产 $Y$、私有产 $S$） | $(\hat Y,\hat S)$ | $0$ | $0$ | $\mathbf{0}$ |

⇒ 在上述理想化误差赋值下，分解架构的联合误差 $0$ 严格小于全共享的 $v_S>0$ 与全混合的 $r_{\mathrm{mix}}>0$（命题 D，`SharedPrivateSplit.split_joint_mse_strictly_dominates_both_extremes` / `split_dominates_both_extremes`，Lean 已证无 sorry）。这里的“联合 MSE”定义为两个误差项等权相加，全共享/分解的同模态 $v_S$/$0$ 是“丢弃 $S$/私有通道精确恢复 $S$”的模型原语，并未由一般高斯后验估计器重新推导；LMMSE 公式只解释全混合的跨模态残差：从表征 $r=\alpha Y+\beta S$ 预测 $Y$ 的残差为

$$\mathrm{Var}\!\big(Y-\hat Y\big) \;=\; \frac{\sigma_Y^2\,\sigma_S^2\,\beta^2}{\alpha^2\sigma_Y^2+\beta^2\sigma_S^2},$$

仅当 $\beta=0$（$S$ 不混入共享通道）时为 $0$，否则严格为正——私有残差一旦混进共享表征，就成为跨模态预测 $Y$ 的噪声。

**推论（否定「统一收益随深度递增」）：** 命题 D 同时给出「深度共享单调更优」的反例——把私有残差 $S$ 推进共享通道（= 共享更深、私有更薄），$\mathrm{MSE}_\times$ 从 $0$ 升到正数（$S$ 污染 $Y$ 的跨模态使用）。**存在 witness 使「更深共享」严格更差**（`SharedPrivateSplit.deeper_sharing_can_hurt`，取 $\sigma_Y^2=\sigma_S^2=1$ 时混合残差 $=1/2>0$）。故 §3.2 的「统一收益随深度递增」不是普遍成立，应改为：**存在最优分解深度，把 $Y$ 留在共享、$S_m$ 留在私有；越过该点继续共享会损害跨模态迁移。**


<a id="math-L3606"></a>
<a id="sec-2.12.5"></a>
### 2.12.5 与当前实现的对照 + 可行性结论

- 当前实现的 $Z$ 是共享主干对各模态 $x_m$ 的输出，**实际上混合了 $Y$ 与 $S_m$**（$z_{\text{img}}$ 含该图像的私有内容 $S_{\text{img}}$，不只是 $Y$）；跨模态硬对齐把 $z_{\text{img}}/z_{\text{txt}}$ 拉向共同 $Y$，但未在结构上把 $S_m$ 隔离出共享通道。按命题 D，若能干净辨识 $Y$，把 $Z$ 显式拆成（$Y$ 共享、$S_m$ 私有）两条通道**可严格降低跨模态预测误差**——这是一个候选改进。
- **但**该改进严格依赖 A1（$Y$ 可辨识）。A1 至今是经验前提（L361），未被跨模态检索 / InfoNCE 检验证实；若 $Y$ 不可干净辨识，硬拆通道会失败甚至更差。按 AGENTS.md 规则 3，**在 A1 被实证检验之前不落地该结构改动**；本节只确立「若 A1 成立且满足理想精确恢复/等权 MSE 模型，则分解严格优于这两个极端」的数学凭据，候选改进留待 A1 检验通过后的独立门禁周期（届时须另起推导 + Lean + 三档伸缩 / 小 batch 评估）。
- 当前「薄接口 + 厚共享主干」的**定性选择是有依据的**：本仓库目标同时含跨模态 $Y$ 与同模态 $S_m$（落在 R2），命题 D 只在上述理想模型与等权联合误差下证分解严格优于两个极端，并非一般最优性定理。但 §3.2 把它表述为无条件「正确形态」+「随深度递增收益」是**过强断言**，已由命题 D 修正为有条件最优。
- 与既有契约无冲突：不改 §2.6（$Z$ 连续）、不改损失 / M5 反塌缩、不引入语义量化瓶颈；候选改进仅是编码器表征通道的组织优化，三档同构、GPU 友善（只是拆分 readout / 投影，无新算子）。


<a id="math-L3613"></a>
<a id="sec-2.12.6"></a>
### 2.12.6 Lean 门禁表

| 命题 | 内容 | Lean 定理 | 状态 |
|---|---|---|---|
| **D**（§2.12.4） | 在私有通道可无损恢复 $S$、等权联合 MSE 与 LMMSE 残差原语的理想模型下，分解联合误差为 0，严格小于全共享的 $v_S>0$ 和全混合的 $r_{\mathrm{mix}}>0$ | `SharedPrivateSplit.split_joint_mse_strictly_dominates_both_extremes` / `split_dominates_both_extremes` | ✅ 已证（理想模型；非一般最优编码器或任意权重下的最优性） |
| **¬深度单调**（§2.12.4） | $\exists$ witness 使更深共享（$S$ 混入共享通道）的跨模态误差严格更大 | `SharedPrivateSplit.deeper_sharing_can_hurt` | ✅ 已证 |
| **R1 冗余**（§2.12.3） | 跨模态目标 $\perp S\mid Y$ 时，私有残差混入共享表征只会增大预测残差（$\beta\ne0\Rightarrow$ 残差 $>0$） | `SharedPrivateSplit.private_residual_increases_cross_modal_mse` | ✅ 已证 |

Lean 形式化文件：[`Encoder/SharedPrivateSplit.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Encoder/SharedPrivateSplit.lean)（namespace `SharedPrivateSplit`），无 sorry / 无新增公理，纯 ℝ 代数，`lake build LeanMath.Encoder.SharedPrivateSplit` 构建通过。


<a id="sec-2.12.7"></a>
### 2.12.7 候选：厚模态接口与 Z 后共享关系核心

> **状态（2026-12-04；2026-12-05 补充去池化决策）**：架构候选，未实现、未完成专项数学推导或 Lean 验证。当前 `share_trunk=true` 仍在 \(Z\) 前、以 `hidden_dim` 宽度运行，编码器和多个损失仍使用 pooled/readout；本节只定义待验证问题，不是当前实现契约，也不构成“新模态只需训练接口即可对齐”或“删除池化不影响训练”的保证。

**1. 结构定义与两个不同的“Z 后”位置。** 候选把编码拆为

\[
Z_m^{0}=E_m^{\mathrm{thick}}(x_m)\in\mathbb R^{L_m\times d},
\qquad
Z_m^{1}=G_\theta(Z_m^{0},v_m,p_m),
\]

其中 \(E_m^{\mathrm{thick}}\) 是加厚的模态编码器，\(G_\theta\) 是共享关系核心，\(v_m,p_m\) 分别是有效位置与位置 / 方向条件。解码器、JEPA 预测器、PSI 和跨模态查询应明确消费 \(Z^0\)、\(Z^1\) 还是二者的特定组合。

必须区分：

- **逐 token \(Z\) 后、池化前**：保留 \(L_m\)，可承载 JEPA、重建、cross-attention 和 PSCO，是本候选讨论的共享核心位置；
- **pooled / readout \([B,d]\) 后**：长度和位置已被聚合，只适合全局对齐、样本统计和条件向量，不能替代 token 级关系主干。

**2. 可能的收益与不可由此推出的结论。** 若不同模态在进入 \(G_\theta\) 前已被映射到可比较的连续几何，共享核心可复用更多关系计算；新模态理想情况下只需训练自己的 \(E_m^{\mathrm{thick}}\)、位置 / valid 协议和必要输出端，再冻结 \(G_\theta\) 做受限接入。这可能降低新模态的训练需求与共享参数扰动。

但“前端加厚”也可能把模态私有计算从共享主干移到 \(K\) 份接口，增加总参数、显存和新模态训练量。共享更深或更晚都不单调更优；§2.12.4 的“私有残差混入共享通道会损害跨模态预测”反例仍成立。若公共因子 \(Y\) 不可辨识，冻结 \(G_\theta\) 可能无法容纳新模态，强制少量训练反而造成负迁移。

**3. 实施前必须固定的接口契约。**

1. \(G_\theta\) 的输入宽度是 \(d\) 还是另设投影 / `hidden_dim`；若沿用现有主干宽度，需要显式 \(d\to d_h\) 与 \(d_h\to d\) 映射并核算成本。
2. 位置编码应在 \(E_m^{\mathrm{thick}}\)、\(G_\theta\) 还是两层分别使用；共享核心不能把图像二维网格、文本内容序号和未来时间轴强行视为同一种位置语义。
3. key/value mask、SSM pad skip、packing 边界和全 pad 零 / 不可用约定必须贯穿 \(Z^0\to Z^1\) 及所有下游分支。
4. EMA 目标核心是否与在线核心共享结构、目标在 \(Z^0\) 还是 \(Z^1\) 取值、stop-gradient 位于何处，必须与 JEPA 目标定义一起确定。
5. \(\bar M\) 的 align / token / psi 等统计究竟观察 \(Z^0\)、\(Z^1\) 或预测 / 解码后的表示，需要逐项重新映射；同一空间名称不代表同一分布。旧 pooled / h 统计只在对应路径仍存在时保留，删除后不能继续把有效 token 数写成原样本数。
6. 精确自重建、跨模态重建、JEPA、PSI、Flow / score 与读出的取数点不能在未声明的情况下从 \(Z^0\) 改到 \(Z^1\)，也不能把 pooled 输入机械替换为 token 输入而不改变损失形状，否则损失口径和 checkpoint 行为都会变化。
7. 新格式 checkpoint 的参数命名、共享核心去重、旧权重白名单迁移与优化器状态需单独设计；不承诺旧架构逐字恢复。
8. **共同空间的对齐粒度与任务顺序必须显式定义**：当前软对齐主要约束 pooled 全局表示，DINOv3 另有 dense Gram；目标架构要求共享 JEPA、PSCO、跨模态读取和 Z 轨迹在共同坐标系中展开，但“全局向量对齐”不能自动推出逐 token \(Z^1\) 对齐。需明确 \(Z^a\) 是由损失塑造的同一表示、额外投影 / 归一化，还是独立对齐算子，并核对各任务实际读取 \(Z^0,Z^1,Z^a\) 的位置；在这些事实固定前，不得把目标先后顺序描述为当前实现。
9. **默认不设置 Z 轨迹后的样本级池化**：mean / attention pool 不再是对齐、PSCO、Flow、锚点或解码的必经步骤。若未来恢复，必须作为独立可关闭的 readout 对照，而非隐式默认模块。

**4. 验证顺序。** 先在固定数据与参数 / 算力预算下比较当前 Z 前共享与 Z 后共享，而不是只比较参数量：

- 数学上说明 \(E_m^{\mathrm{thick}}\) 与 \(G_\theta\) 的信息分工、私有残差保留位置、冻结接入的可辨识条件和小 batch 统计边界；核心新命题通过 Lean。
- 评估三档下每个模态新增的参数、激活与显存，以及 \(G_\theta\) 在变长 \(L_m\) 上的 FLOPs；优先 SDPA / 关联扫描 / 梯度检查点。
- 至少验证 \(B=1,g=4\)，并对严格 \(g=1\)、全 pad、空目标、DDP 和新格式 resume 做必要回归。
- 新模态接入实验比较“冻结 \(G_\theta\) 只训接口”“接口 + 轻量 adapter”“联合微调”三种路径，报告已有模态遗忘、目标域效果、所需样本 / 步数和共享核心梯度冲突。
- 只有在数据、配对 / 时间 / 任务反馈足以锚定新模态，且已有能力不发生不可接受退化时，才把该候选转为默认架构；否则保留为 DEV 或按证据回退。

**5. 去池化是任务与统计口径变更，不是恒等改写。** 对第 \(i\) 个样本，令有效 token 集合为 \(\mathcal V_i\)，旧 readout 为

\[
p_i=R_\theta\bigl(\{z_{i\ell}:\ell\in\mathcal V_i\}\bigr)\in\mathbb R^d.
\]

通常 \(R_\theta\) 对不同 token 集合不是单射，因此 \(p_i\) 会丢失位置、局部对应和集合内部差异。删除这一压缩瓶颈可以保留更完整的 token 路径，但注意力、SSM 和有限维状态本身仍可能混合或丢失信息，不能把“不再池化”写成“信息无损”或“跨模态对齐已成立”。同时，原先定义在 \(p_i\) 上的损失也不能不加说明地继续使用：

| 旧依赖 | 去池化后的必要迁移 |
|---|---|
| pooled InfoNCE / BYOL / DINO 与样本级检索嵌入 | 改为显式的 token 对应、目标查询评分、集合 / 区域匹配或 dense Gram；必须说明配对、负样本、无效位和样本权重。把 \([B,L,d]\) 直接展平后套用原样本损失会改变 \(n\) 的含义 |
| `cls_readout`、readout uniformity、pooled var / cov | 这些项以样本级向量为前提；无输入时应停用或改成经推导的 token / 集合形式，不能暗中再求一次均值来维持原名 |
| PSCO 的 \(h=H(p)\) | 需改为 \(h_{i\ell}=H(z_{i\ell},q_i,\mathcal V_i)\) 或目标查询条件；若系数随 token / 时间变化，固定 \(h\) 的仿射扫描、谱夹层和不动点结论不能直接套用，须重新推导并验证核心命题 |
| 条件 Flow / score 的全局 \(c_i\) | 改为源 token K/V 与目标查询的 cross-attention，携带源 valid mask；训练 / 推理的 online、EMA target 或其他条件来源仍需统一，不能借去池化掩盖既有不一致 |
| \(\bar M^{pooled}\)、\(\bar M^h\) | 随旧空间删除或仅在对照分支保留；token 矩按有效 token 行计数，集合级矩按新定义的元素单位计数，不能把 token 数当独立图像样本数 |
| 检索 / 评价 | 可使用 token / 集合相似度或显式 cross-encoder 评分；若另留独立单向量评测头，应标明它是评测接口或恢复后的实验分支，不是训练主路径的隐含瓶颈 |

**6. 小 batch、算力与恢复边界。** 删除 pooled 不会自动解决小 batch 问题：样本间对比和样本级方差在 \(B=1,g=1\) 时仍缺少跨样本负对或离散度；\(\bar M\) 的矩汇总不能制造真正的负样本对或语义对应。若把所有有效 token 展平成一个大集合，长文本、相邻帧和重复位置会获得更大权重，因此必须先定义按序列、区域还是 token 归一化，以及 DDP 合并和空集合旁路。目标查询 cross-attention 的典型计算量为 \(O(L_Q L_S d)\)，还要核算长源序列的 K/V 激活；去池化节省的 readout 参数和 pooled 统计通常不是主要成本。

初版实验除上表不可避免的目标形状 / 统计迁移外，应避免同时更换主干、数据配方或无关损失权重，以便把退化与去池化关联起来。先在 \(B=1,g=4\) 验证前反向、有效位、损失有限、DDP、checkpoint 保存恢复，再对严格 \(g=1\)、全 pad / 空目标和不同源长度做必要回归。若 held-out 检索、条件生成、JEPA / PSCO 或健康指标在足够长的对照中持续退化，并且能归因于样本级判别、全局条件或模式摘要不足，再恢复一个显式、可关闭的全局 readout；恢复时重新审查其统计单位、pad 不变性、小 batch 行为和 checkpoint。单次 loss 波动不足以证明池化必要，删除后可运行也不足以证明其等价或更优。

本节尚未给出上述新 token / 集合目标、token 条件 PSCO 或 cross-attention Flow 的完整新命题与 Lean 证明；任何实际实现仍须按 AGENTS.md 先完成对应数学推导、核心 Lean 验证和 GPU / 小 batch 验收。


<a id="math-L3623"></a>
<a id="sec-2.13"></a>
## 2.13 主干家族与深度的条件最优性审计：transformer / mamba / hybrid + 层数 depth（推导 + Lean 验证）

**动机。** 当前主干由配置切换：[config.py](file:///home/simon-ma/JEPA/model/config.py) `backbone ∈ {transformer, mamba, hybrid}`（默认 `hybrid`），`hybrid` 下前 `attn_layers` 层为注意力、其余为对角 SSM 扫描（基类默认 2，供 tiny/small/base 冒烟档保留 SSM 路径覆盖；生产 preset 0.3b/1b/3b/7b 覆盖为 18，默认 1b 即 18 attn + 6 ssm）（[encoder.py](file:///home/simon-ma/JEPA/model/encoder.py) `build_backbone` / `HybridEncoder`）；深度 `depth` 从 tiny=2 递增到 3b/7b=32（[PRESETS](file:///home/simon-ma/JEPA/model/config.py#L235-L250)）。[§2.2.5](#sec-2.2.5) 只给了启发式选型判据（"显存随 $L$ 二次增长就换"），明确写"实际取舍须实测"；`depth` 在 [§2.2.7](active.md#sec-2.2.7) 只讨论了宽度比 $d:d_{\text{hidden}}=1:4$，**没讨论深度该取多少**。仓库唯一与深度相关的已证命题是 [§2.10.5](#sec-2.10.5) 的 `looped_eq_feedforward_tied`（同深度回环 ⊂ 前馈），但它不回答"选哪个家族"或"多少层最优"。本节审计：在什么条件下哪个家族 / 哪个深度是最优的。只做推导 + Lean 验证，不实现代码；否定 / 条件结论按 AGENTS.md 规则 3 不落地配置变更。


<a id="math-L3627"></a>
<a id="sec-2.13.1"></a>
### 2.13.1 三类算子的数学刻画

锚定 [encoder.py](file:///home/simon-ma/JEPA/model/encoder.py) 实现：

- **Transformer（注意力）**：输出 $o_t = \sum_s A(x)_{t,s} v_s$，混合矩阵 $A(x)=\mathrm{softmax}(QK^\top/\sqrt d)$ **依赖输入内容**、非因果、全局（单层 reach 即整个序列 $L$）。前向主导项 $O(L^2 d_h)$（$QK^\top$ 与 $PV$）。
- **Mamba / 对角 SSM 扫描**：本仓库实现为因果对角扫描 $z_{t+1}=a_t\odot z_t+b_t$（`SSMBlock`，$a\in(\delta,1-\gamma)$ 谱夹层，[§3.7.3](file:///home/simon-ma/JEPA/math.md)），并行前缀扫描 `associative_scan`。其线性混合核是**输入弱依赖**的因果 Toeplitz 型，**单层即达全部因果位置**（扫描全局），主导项 $O(L d_h^2)$（状态维 $\sim d_h$）。
- **Hybrid**：前 $k$ 层内容依赖全局注意力 + 后 $T-k$ 层因果扫描。默认 $k=2$。

注意本仓库的 SSM **不是**局部卷积：单层扫描就覆盖整个因果序列，故"深度展宽 reach"对它不构成瓶颈（见 2.13.4 的诚实区分）。


<a id="math-L3637"></a>
<a id="sec-2.13.2"></a>
### 2.13.2 命题 C：复杂度交叉（Lean 已证）

取 leading-order 主导项（常数因子属硬件 / 实现，标注为设计断言）：

$$C_{\text{attn}}(L,d)=L^2 d,\qquad C_{\text{ssm}}(L,d)=L d^2.$$

交叉长度 $L^\star$ 满足 $C_{\text{attn}}=C_{\text{ssm}}$，对 $L,d>0$：

$$L^2 d = L d^2 \iff L = d.$$

⇒ $L < d \Rightarrow$ attention 更省；$L > d \Rightarrow$ SSM 更省；$L=d$ 持平。代入仓库预设（$L=n_{\text{patches}}$，$d=d_{\text{hidden}}$）：

| preset | $L$ | $d_{\text{hidden}}$ | $L \lessgtr d$ | 主导项更省者 |
|---|---|---|---|---|
| tiny | 16 | 64 | $<$ | attention |
| small | 16 | 128 | $<$ | attention |
| 0.3b | 1024 | 1024 | $=$ | 持平 |
| 1b | 1024 | 2048 | $<$ | attention |
| 3b | 4096 | 3072 | $>$ | ssm |
| 7b | 4096 | 4096 | $=$ | 持平 |

**结论**：纯算力上不存在"长序列一律选 SSM"——1b 因宽度大仍是 attention 更省，3b 才轮到 SSM。当前默认 `hybrid` 在各档的算力上是两族的折中，**不被复杂度命题排除也不被其强制**（`BackboneArch.crossover_attn_eq_ssm_iff` / `crossover_presets`，Lean 已证纯代数部分）。


<a id="math-L3660"></a>
<a id="sec-2.13.3"></a>
### 2.13.3 命题 N：无免费午餐——没有家族无条件最优（Lean 已证）

选型不能只看成本，还要看表达力是否匹配目标。两个 witness 证明两族各有不可替代的 regime：

- **N1（attention 不可省）：内容依赖路由。** 设目标映射 $R(x)$ 在输入满足某内容条件时把 $x_1,x_2$ 交换、否则保持。一个**固定线性**混合图（SSM 的线性扫描核，参数不随输入变）对任意输入是同一个线性变换 $f(x)=Kx$，故 $f(x+y)=f(x)+f(y)$。取三点检验：$R(e_1)=e_1$、$R(e_2)=e_2$（条件不触发），但 $R(e_1+e_2)=(e_2,e_1)$（条件触发，交换）。线性性强制 $f(e_1+e_2)=f(e_1)+f(e_2)=e_1+e_2\ne(e_2,e_1)$，矛盾。⇒ **固定线性混合无法实现内容依赖路由，attention（内容依赖 softmax）对这类目标是必要的**（`BackboneArch.no_linear_map_matches_content_swap`）。
- **N2（SSM 不可省）：线性扫描目标上的成本。** 若目标本身是固定因果线性卷积 / 累积扫描，SSM 用 $O(L d^2)$ 精确实现；attention 需 $O(L^2 d)$ 且内容依赖机制是多余的。由命题 C，$L>d$ 时 SSM 严格更省。⇒ 这类目标 SSM 更优。

**合取（命题 N）**：$\exists$ 目标族 attention 必需、$\exists$ 目标族 SSM 更优 ⇒ **不存在无条件最优的家族**，选型必须条件依赖于目标的内容依赖结构与序列/宽度比。把 `hybrid` 或 `transformer` 当成默认真理没有数学依据——只是落在"目标同时含内容路由 + 长程压缩"的常见 regime 时的合理折中（2.13.5）。


<a id="math-L3669"></a>
<a id="sec-2.13.4"></a>
### 2.13.4 命题 B 与深度：局部混合的 reach 展宽下界（Lean 已证）+ 对当前全局主干的诚实区分

**深度能从第一性原理推出什么？** 只有对**局部混合层**（conv 核半径 $r$ / 窗口注意力窗口 $r$，即 [§2.2.5](#sec-2.2.5) 候选 4）才能给出 reach 驱动的深度下界：

- 定义层的 **reach $r$**：输出在位置 $i$ 只依赖输入在 $|j-i|\le r$ 的位置。
- **复合展宽**（`BackboneArch.reach_comp`）：reach $r$ 的层与 reach $s$ 的层复合，reach $\le r+s$。
- **$T$ 层复合**（`BackboneArch.reach_pow`）：reach $\le T\cdot r$。
- **深度下界**（`BackboneArch.local_depth_lower_bound`）：若目标要求位置 $i$ 受距离 $|i-j|=D$ 处输入的影响，则局部混合网必须满足 $T\cdot r \ge D$，即 $T \ge \lceil D/r\rceil$；否则输出在 $i$ 与该输入无关（零影响），无法拟合任何耦合该对的目标。

这给出**局部变体的深度下界**：序列越长、每层感受野越小，需要越深。

**对当前主干的诚实区分（关键，非 Lean）**：本仓库的 attention 是**全局**的（单层 reach $=L$）、SSM 是**全局因果扫描**（单层 reach $=L$），因此 **reach 不构成它们的深度瓶颈**——单层就够覆盖全序列。对它们而言，深度 $T$ 只提供：
1. **非线性复合表达力**：$T$ 个（线性混合 + 逐位置非线性 MLP）阶段的复合。深度分离定理（Telgarsky 型：深层能表达浅层宽网多项式内表达不了的函数）是**渐近 / 测度论断言，不在本仓库 Lean 形式化范围内**（参见 [lean-math/README.md](file:///home/simon-ma/JEPA/lean-math/README.md) 「问题」）——标注为设计断言。
2. **优化代价**：反传路径长度 $\propto T$，梯度方差随 $T$ 增大；在小 batch（必须覆盖 $B=1$，实测可比较 $B=1/2/4$）下，有效梯度信噪比大致 $\propto 1/\sqrt{T\cdot B}$，越深越难稳。这是深度的真实成本，但精确常数依赖优化器与数据，属实测标定。

⇒ **对当前全局主干，"最优 depth"不能从第一性原理推导出来**——只能给出（a）局部变体的 reach 下界（命题 B），（b）全局主干下深度是表达力收益与优化代价之间的**经验 Pareto** 选择。声称存在一个可推导的最优 $T$ 是过强断言，本仓库不予支持；当前 `depth` 取值（2→32）是经验 scaling 配置，**有成本约束依据但无双侧最优性证明**。


<a id="math-L3686"></a>
<a id="sec-2.13.5"></a>
### 2.13.5 Hybrid 的条件最优性 + 可行性结论

`hybrid`（前 $k$ 层 attention + 后 $T-k$ 层 SSM）**严格最优**的条件：目标同时包含（i）需要内容依赖混合的部分（命题 N1，attention 必需）与（ii）长程平滑压缩部分（SSM 足够且更省，命题 C/N2）。此时 hybrid 用 $k$ 层 attention 覆盖内容路由、用 $T-k$ 层 SSM 廉价完成长程压缩，成本低于纯 attention（省下 $T-k$ 层的 $O(L^2 d)$）且表达力不弱于纯 SSM（保留了 $k$ 层内容依赖）。$k=2$（默认）是经验值，**不是推导值**——最优 $k$ 取决于内容路由在目标中的占比，需实测。

**最终结论**：
- 当前 `backbone="hybrid"` + 各档 `depth` 的选择**有条件依据**（落在"内容路由 + 长程压缩"的常见 regime，符合命题 N/C 的折中），但**不是无条件最优**：若目标无内容路由（纯线性压缩任务），纯 SSM 更省（N2）；若目标全是局部短程，局部 conv 更省；若目标无长程依赖，纯 attention 够用。
- 按 AGENTS.md 规则 3，本节只确立条件最优性凭据，**不落地配置变更**；要切换 `backbone` 或改 `depth`/`attn_layers`，须先证明目标落在对应 regime（实测：内容路由探针、长程依赖探针、复杂度 profiling），再走独立门禁周期。
- 与既有契约无冲突：不改 §2.6（$Z$ 连续）、不改反塌缩 / M5、不引入量化瓶颈；三档同构（`backbone`/`depth` 纯配置）、GPU 友善（attention 走 SDPA、SSM 走 `associative_scan`，均成熟路径）、小 batch 约束已纳入深度成本讨论。


<a id="math-L3695"></a>
<a id="sec-2.13.6"></a>
### 2.13.6 Lean 门禁表

| 命题 | 内容 | Lean 定理 | 状态 |
|---|---|---|---|
| **C**（§2.13.2） | $L^2 d = L d^2 \iff L=d$（复杂度交叉）；代入各 preset 得主导项更省者 | `BackboneArch.crossover_attn_eq_ssm_iff` / `crossover_presets` | ✅ 已证 |
| **N**（§2.13.3） | 固定线性混合无法实现内容依赖交换（线性性矛盾）⇒ attention 对某些目标必需 | `BackboneArch.no_linear_map_matches_content_swap` | ✅ 已证 |
| **B-comp**（§2.13.4） | 局部混合层复合：reach $r$ + reach $s$ → reach $\le r+s$；$T$ 层 → reach $\le T\cdot r$ | `BackboneArch.reach_comp` / `reach_pow` | ✅ 已证 |
| **B-depth**（§2.13.4） | $T\cdot r<D \Rightarrow$ 输出在 $i$ 与距离 $D$ 处输入无关（无法拟合耦合目标）⇒ 局部变体深度下界 $T\ge D/r$ | `BackboneArch.local_depth_lower_bound` | ✅ 已证 |

Lean 形式化文件：[`Encoder/BackboneArchitecture.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Encoder/BackboneArchitecture.lean)（namespace `BackboneArch`），无 sorry / 无新增公理，纯 ℕ/ℤ/ℝ 代数，`lake build LeanMath.Encoder.BackboneArchitecture` 构建通过。**未形式化（设计断言）**：深度的渐近表达力分离（Telgarsky 型）、深度的优化方差常数、复杂度的硬件常数因子——均见 [lean-math/README.md](file:///home/simon-ma/JEPA/lean-math/README.md) 问题栏，不影响上述代数核心结论。

---


<a id="math-L3708"></a>
<a id="sec-3"></a>
## 3. 阶段二 · 对齐与推理：表征空间的统一与计算


<a id="math-L3758"></a>
<a id="sec-3.3"></a>
### 3.3 互补压缩与多模态 codec（plan P7）

> **【实现状态 · 未实装 / 基础已移除】** 互补压缩与多模态 codec（plan P7）为规划级方案，未实装；其依赖的 token 层 $\rho$ 压缩（§2.6）已从代码移除。本节推导保留为归档。

视频 $V$、图片 $I$、文字 $T$ 都是同一世界状态 $W$ 的观测，各自有损，但**互补**：

$$I(V;I,T) > \max\big(I(V;I),\, I(V;T)\big). \tag{19}$$

图片补文字丢的空间，文字补图片丢的时间语义。落到失真上：

$$D(V\mid I,T) < \min\big(D(V\mid I),\, D(V\mid T)\big). \tag{20}$$

**两阶段训练。** 阶段① 模态内学 codec（视频 VAE / MAGVIT，语音 EnCodec / SoundStream 的 RVQ）；阶段② 对齐到 $Z$（复用 §3.2 的交叉掩码 + 双向重建）。关键：语音 RVQ 产出**离散码**，与文字 $g$ 完全同构，同有失真地板 $D^\star$（A2）；视频/图像 VAE 是连续潜空间，与文字不对称（命题 4）。

**对应 §2.7 的通道谱系**：

| 通道 | 类型 | 损失机制 | 失真地板 |
|---|---|---|---|
| 图像/视频（连续 VAE） | 连续→连续 | 分辨率 | 无（可逼近 0） |
| 马赛克 $\phi$ | 连续→连续降采样 | 分辨率 | 无 |
| 语音 RVQ / 文字 $g$ | 连续→离散码本 | 基数 | $D^\star>0$ |


<a id="math-L3931"></a>
<a id="sec-3.5"></a>
### 3.5 描述与推理：隐含模式 $h$（plan P5）

§2.1–2.5 把文字统一视为状态的有损投影 $T=g(Z)$。但同一 $\mathcal V^L$ 里还有另一类文字——它不是单纯描述状态，而是**作用于**状态（推理/变换）。现实中无法在句法层把「描述」与「推理」切开，二者常混写在同一段文字里，故不设外部二值开关，而是让网络自推断一个隐含模式状态 $h$。

**动机：为什么推理要在 $Z$ 内做，而不是在 token 空间做。** 文字（及任何离散模态）是 $Z$ 的**低码率有损离散化**，而非「低维线性投影」：$g:Z\to\mathcal V^L$ 量化到有限离散点集，作为流形其维数为 $0$，但每个纤维 $\mathcal F_t=g^{-1}(t)$ 是 $Z$ 里的高维区域——瓶颈在**码率** $H(T)\le L\log_2|\mathcal V|$（式 (1)–(2)），不在维度。

在 token 空间推理 = 让算子迭代的每一步都「压缩 → 还原」一次（式 (6) 的 $H(Z^{(i)}\mid T^{(i)})>0$ 每步都亏，细节见 §3.7），且单步信息吞吐被 token 码率卡死（$\le L\log_2|\mathcal V|$）：表达一个 $Ld$ 维连续状态被迫拆成远多于 $N$ 步。这正是普通 LLM 的 CoT 浪费算力的机制，其长串行深度与 §1 解码端的自回归 $O(L)$ 同源，只是瓶颈从「解码」换到「算子迭代」。

三条路径按长度递增：**环境欧氏直线**（离开可解码流形 $\mathcal M$ 的折叠捷径，最短但不可解释）< **$\mathcal M$ 上的测地线 / 收缩流**（$Z$ 内连续迭代，保持可解释的最短路径）< **token 阶梯**（每步量化重投影，最长）。本节与 §3.7 要落到的正是中间那条：推理 = $Z$ 上的算子复合 $\Psi^{(N)}(Z)$。注意「短」来自**去量化瓶颈 + 算子收缩结构**，而非「高维」本身——单纯加维有维度灾难，并不必然更好找路径。

**数学区分。** 令隐含模式空间 $\mathcal H$（连续状态流形）、主干 $H:\mathcal V^L\to\mathcal H$、状态依赖变换 $\Psi:Z\times\mathcal H\to Z$，其中 $h=H(x_{\le t})$ 由网络从输入自推断，同时承载「描述/推理倾向」与「变换内容」：

- 描述 $T_d = g(Z)$：状态的有损投影（命题 1–4），读状态——$h$ 落在「读状态」端，$\Psi_h\approx\mathrm{id}$；
- 推理 $T_{cot}$：$h$ 落在「改状态」端，$Z'=\Psi_h(Z)$，非平凡地把 $Z$ 投影成另一时序/条件下的状态。

> **命题 7（描述/推理的角色由网络自推断）**：$T$ 是描述还是推理不是文本的固有属性，而是**网络自推断的隐含状态 $h$ 决定的角色**——$h$ 落在「读状态」端时 $T_d\approx g(Z)$；$h$ 落在「改状态」端时 $Z'=\Psi_h(Z)$。同一句话的 $h$ 投影出不同分量、走不同路径，无需在文本层预分类，也无需外部标签。

**两条实现路线**（对应 $P_\phi$ 的确定性 vs Flow 的随机性）：

- **路线 1 · $P_\phi$ 泛化（确定性）**：$Z'=P_\phi(Z,h)$，用"隐含模式–变换对"监督。$P_\phi$ 是 $\Psi$ 的无监督先验——掩码自监督已学出潜空间动力学，推理变换学习只是给这动力学贴语义标签。
- **路线 2 · Flow 条件生成（随机）**：$h$ 作交叉注意力条件注入 $v_\psi(z_t,t,h)$，随机性来自噪声熵源（式 44–47）。等价于把式 41 的条件从 $T$ 换成 $h$。

**关键结构。** 变换算子需**可组合结构**：模糊/变色/移动为生成元，复杂推理是它们的组合，对应变换半群 $\Psi(Z,\omega_2\circ\omega_1)=\Psi(\Psi(Z,\omega_1),\omega_2)$。这里 $\omega_1,\omega_2$ 是 $h$ 的变换分量；$h$ 另含控制/指令分量，§3.6 的时序控制 $\omega_t$ 即其表现。该算子与 §3.6 的状态转移 $\Psi(\hat Z_t,\omega_t)$ 共用。


<a id="math-L3955"></a>
<a id="sec-3.6"></a>
### 3.6 预测-校正闭环观测器（plan P8）

§3.5 的 $\Psi$ 与 §3.2 的编码器合起来仍是**开环**链路：$\hat Z_{t+1}=\Psi(\hat Z_t,\omega_t)$ 预测完不看真实结果。JEPA 已做"误差驱动的参数学习"（离线系统辨识），缺"在线状态修正"闭环。这是卡尔曼滤波视角。

**组件映射。** $\Psi$ = 状态转移 $F$；$R_I/R_V$ = 观测 $H$；$E^I/E^V/E_\theta$ = 观测逆映射；指令 $\omega$ = 控制输入 $u$；新增增益 $K$。

**预测-校正两步。**

$$\hat Z_{t+1}^{-} = \Psi(\hat Z_t,\ \omega_t), \qquad
\hat Z_{t+1} = \hat Z_{t+1}^{-} + K\, e_{t+1}, \qquad
e_{t+1} = E(o_{t+1}) - \hat Z_{t+1}^{-}. \tag{23}$$

$e_{t+1}$ 是**创新**（innovation）。增益 $K$ 决定"信预测 vs 信观测"：大 $K$ 跟随真实、小 $K$ 平滑抗噪，最优为卡尔曼增益。

> **命题 8（创新序列的诊断价值）**：若 $\Psi$ 是世界的充分模型，创新 $e_t$ 应近似白噪声；若 $e_t$ 有自相关或偏置，则 $\Psi$ 存在系统性偏差，可据此定位补数据 / 修 $\Psi$ 的方向。

**多模态统一。** 语音/图片/视频/文字都是同一 $Z$ 的观测，$e$ 在潜空间统一计算，与 §3.2/§3.3 共用编码器，不新增模态通道。

**观测编码与误差反投影的区分。** 现实信号 $o$ 进入 $Z$ 的唯一途径是经编码器 $E$（各模态前端 + 共享主干）：式 (23) 的 $E(o_{t+1})$ 就是对齐信号。对齐不是反馈回路现做的，而是 $E$ 在训练阶段已学成（§3.2 硬对齐 + §3.3 互补压缩 + §2.2.4 recon 防塌缩）；反馈回路只是**复用** $E$ 把观测读回 $Z$ 比对。修正量 $Ke$ 直接加在 $Z$ 上（$\hat Z^+=\hat Z^-+Ke$），**不**反投影回像素/传感器空间重建观测——那是生成式路线（VAE/扩散），本框架不做。故「反馈落在 $Z$ 空间」不等于「信号不经编码器」：准确表述是**观测必经 $E$ 编码进 $Z$，修正量直接作用在 $Z$、不重建观测**。若 $E$ 尚未对齐充分，$E(o)$ 的偏差由硬反馈创新统计（命题 8）反向诊断并驱动 $E$ 继续训练（§5 参数修正），闭环自身校准对齐信号。

**静态知识与动态状态的分层。** 式 (23) 隐含两类量的分离：$\Psi,E,D$ 是**静态知识**（训练学到的世界规律/算子，参数化、慢变），$\hat Z$ 是**动态状态**（当前世界状态的估计，激活、快变）。误差 $e$ 因此有两条注入路径、两个时间尺度：① **状态修正（在线、快）**——$e$ 经增益 $K$ 注入 $\hat Z$，只改状态估计、不动模型；② **参数修正（离线、慢）**——$e$ 的统计量（命题 8：自相关/偏置 ⟹ 模型系统性偏差）驱动训练，修 $\Psi,E,D$。「修正后续所有经 $Z$ 的计算」须区分二者：只求当前状态准走状态修正；若 $\Psi$ 对世界规律的描述本身有偏，仅改状态不够，须走参数修正。

**增量表示与误差注入的设计空间（备选，待决策）。** 把动态状态写成增量形式 $\hat Z = Z_{\text{base}} + \delta$，其中 $\delta$ 是叠加在基准 $Z_{\text{base}}$ 上的小状态分量，实时更新、描述当前世界状态。$\delta$ 通常更低秩、更稀疏，显式追踪「状态相对模型预测的偏移」，对应成熟的残差范式；且 $\delta$ 天然是创新 $e$ 的累积，不引入新参数家族。「小的状态分量」按误差注入的层级，可选成熟方案如下（均属备选、非强制）：

| 层级 | 方案 | 与本框架的关系 |
|---|---|---|
| 状态层（改激活不动模型） | Luenberger 观测器（固定 $K$） | 式 (23) 即其形态 |
| | 卡尔曼滤波（最优 $K$ + 协方差） | §3.6 已用此视角 |
| | 预测编码（Predictive Coding） | 顶层慢先验 + 底层快误差单元，与「静态知识 + 动态增量」同构 |
| | 粒子滤波 / 信念状态 | 维护状态分布而非点估计，多模态动作（抓取多解）时优于单点 $\hat Z$ |
| 参数层（改模型） | fast weights（Schmidhuber） | 慢权重存规律 + 快权重存上下文，状态分量在参数空间的对应物 |
| | LoRA / 低秩增量 $W=W_0+BA$ | 「叠加小分量」的标准实现 |
| | delta rule 增量更新 | 项目 `LinearMemory` 已有 |
| 记忆层（外部存储） | 记忆槽 / KV cache | 动态状态写外部记忆，项目私有 $M$ + $\rho$ 压缩器 |

**待拍板的岔口。** 「小的状态分量」是**激活**还是**参数**？若为**激活**（状态估计 $\hat Z$）→ 走状态层（观测器/KF/预测编码），即 $\hat Z$ 增量表示，简单、在线、实时；若为**参数**（$\Delta\Psi$）→ 走参数层（fast weights / LoRA），即 $\Psi = \Psi_0 + \Delta\Psi$、$\Delta\Psi$ 在线更新，能把「慢参数修正」部分快化——但引入「谁学得快、谁学得慢」的学习率分离问题。此岔口留待后续按实际场景（实时性需求 vs 模型偏差程度）再决策。


<a id="math-L4086"></a>
<a id="sec-3.7.1"></a>
#### 3.7.1 与 Loop Transformer / DEQ 的关系（参考）

本节"结论 = 变换链不动点、CoT = 算子轨迹"与近年**循环 Transformer（Loop Transformer）**与**深度平衡模型（DEQ）**高度同构，可作形式化参考锚点。

**Loop Transformer 的近亲关系。** Loop Transformer 把同一段层反复循环 $Z^{(k+1)}=F_\theta(Z^{(k)};x)$，其关键结果（Yang et al., ICLR 2024 "Loop Transformers are Universal In-Context Learners"）：当 $F_\theta$ 为「线性自注意力 + ReLU」时，循环逐次逼近一个不动点，且每一步等价于一步迭代算法（如线性回归的牛顿法/梯度下降），故**循环次数 $L$ 是算法迭代步数、不是层数**。与本框架的对应：

| 本框架（§3.5 / §3.7） | Loop Transformer |
|---|---|
| 状态依赖算子 $\Psi_h(Z)$，$Z'=\Psi_h(Z)$ | 循环层 $F_\theta(Z;x)$ |
| CoT 轨迹 $Z^{(0)}\to\cdots\to Z^{(N)}$ | 循环 $Z^{(0)}\to\cdots\to Z^{(L)}$ |
| 结论 = 不动点（$h_{\text{change}}\to0$ 时 $\Psi_h\approx id$） | 循环收敛到 $Z^*$，从 $Z^*$ 读出 |
| CoT 步数 $N$（串行深度） | 循环次数 $L$（= 算法迭代步数） |

共同主张：**推理/计算不是一次性前向映射，而是在表征空间里把同一算子迭代到不动点**。Lean 里证的 `stabilized_is_fixed_point` 正是 Loop Transformer 已用定理证出的"循环 = 迭代算法"的弱化版。

**DEQ 隐式微分：把表达力与串行深度解耦。** Deep Equilibrium Model（Bai et al., NeurIPS 2019）给出不动点反传的隐式公式。设不动点 $Z^*=\Psi_h(Z^*)$（$h$ 已收敛），标量损失 $\ell$ 依赖 $Z^*$，则

$$\nabla_\theta \ell = \left(\frac{\partial \Psi_h}{\partial \theta}\right)^{\top}\left(I - \frac{\partial \Psi_h}{\partial Z}\Big|_{Z^*}\right)^{-T}\nabla_{Z^*}\ell. \tag{25}$$

其中伴随量 $g^*=\left(I-\frac{\partial \Psi_h}{\partial Z}\big|_{Z^*}\right)^{-T}\nabla_{Z^*}\ell$ 由线性不动点迭代求出，而非展开 $N$ 步：

$$g^{(k+1)} = \left(\frac{\partial \Psi_h}{\partial Z}\Big|_{Z^*}\right)^{\top} g^{(k)} + \nabla_{Z^*}\ell, \tag{26}$$

当谱半径 $\rho\!\left(\frac{\partial \Psi_h}{\partial Z}\big|_{Z^*}\right)<1$（即前向收缩条件，同一条件保证不动点存在且唯一）时收敛。

**意义**：反传不必展开 $O(N)$ 步串行 rollout，只需求一个伴随线性不动点——把"表达力（$N$ 步迭代）"与"反传串行深度"解耦。§3.7 的停止正则 $\mathcal L_{\text{stop}}=\|\Psi_{h_N}(\tilde Z^{(N)})-\tilde Z^{(N)}\|^2$ 正是这个不动点残差；DEQ 视角提示：显式 $N$ 步 rollout 可替换为直接解 $Z^*=\Psi_h(Z^*)$，训练与推理都能绕开逐步反传。

**基于测地整流的重推导。** 式 25 假设 $\mathcal M$ 平坦（$J$ 是环境空间雅可比、$\cdot^\top$ 是欧氏内积的伴随）。按 §2.1.1，$\mathcal M$ 泛型弯曲，隐式微分应在切丛 $T\mathcal M$ 上重述。把算子写成测地流：设 $v_h(Z)=\log_Z(\Psi_h(Z))$ 是 $\Psi_h$ 的测地速度场（从 $Z$ 到 $\Psi_h(Z)$ 的对数映射），则 $\Psi_h(Z)=\exp_Z(v_h(Z))$，且不动点 $Z^*=\Psi_h(Z^*)$ 等价于 $v_h(Z^*)=0$（速度为零 = 不再移动）。

在 $Z^*$ 处线性化：$D\exp_{Z^*}(0)=\mathrm{id}$（切空间上的恒等），故

$$J \;=\; D\Psi_h(Z^*) \;=\; I + \nabla v_h(Z^*),$$

其中 $I$ 是 $T_{Z^*}\mathcal M$ 上的恒等，$\nabla v_h$ 是速度场的协变导数（因 $v_h(Z^*)=0$，Christoffel 项消失，$\nabla v_h=D v_h$）。于是 $I-J=-\nabla v_h(Z^*)$，式 25 的隐式微分重述为

$$\nabla_\theta\ell \;=\; -\big(D_\theta\Psi_h(Z^*)\big)^{\dagger}\;\big((\nabla v_h(Z^*))^{\dagger}\big)^{-1}\;\nabla_{Z^*}^{\mathbf G}\ell,$$

其中 $\nabla_{Z^*}^{\mathbf G}\ell=\mathbf G(Z^*)^{-1}\frac{\partial\ell}{\partial Z}\big|_{Z^*}$ 是**黎曼梯度**（用解码器拉回度量 $\mathbf G=J_D^\top J_D$ 把环境梯度提升到切空间），$\dagger$ 是**度量伴随**（对自同态 $T\to T$：$A^\dagger=\mathbf G^{-1}A^\top \mathbf G$；对 $D_\theta\Psi_h:\mathbb R^p\to T$：$B^\dagger=B^\top \mathbf G$；均非欧氏转置）。收缩条件 $\rho(J)<1$ 要求 $\nabla v_h(Z^*)$ 的特征值落在 $(-2,0)$：负定（收缩）且大于 $-2$（不过冲、不振荡）。

**含义**：测地整流下，隐式微分的关键量从"算子雅可比的逆 $(I-J)^{-1}$"变成"速度场协变导数的伴随逆 $\big((\nabla v_h)^{\dagger}\big)^{-1}$"——后者正是 flow matching 所学的 $v_\theta$ 在不动点处的切线性化。这把 Loop Transformer 的算子不动点与 §4.1.5 的整流流统一到同一对象：$v_\theta$ 的稳定零点。欧氏情形是 $\mathcal M$ 平坦（$\mathbf G=I$、$\nabla=\partial$、$\dagger=\top$）时的退化，式 25 是其特例。⚠️ 关键：$(\nabla v_h)^{-1}$ 必须取**度量伴随**后再作逆，不可省略 $\dagger$。仅当 $v_h$ 是（局部）梯度场（$dv_h^\flat=0$，即 $\nabla v_h$ 自伴）时 $(\nabla v_h)^{\dagger}=\nabla v_h$，二者才相等；一般测地速度场非梯度，伴随不可省。欧氏退化时上式退化为式 25 的 $(\partial_\theta\Psi_h)^\top(I-J)^{-\top}\nabla_Z\ell$。

**可借用的三点结论。**

1. **循环次数 = 算法迭代步数**（Yang et al. 2024）升级 §4.3(a) 的串行深度判据：$N$ 不是该压缩的延迟，而是**表达力资源**——每多一步 ≈ 多一步迭代求解器，能解的算法类别更大；故 CoT 步数应自适应分配（对应 Universal Transformer 的 adaptive halting，Dehghani et al. 2019）。
2. **in-context learning = 迭代求解器**（Giannou et al. 2023; Akyürek et al. 2022）为"$\Psi_h$ 反复复合可实现数值/符号运算"提供可表达性下界。
3. **普适 in-context learner 的证明模板**（Yang et al. 2024）可迁移到"状态依赖算子迭代"的一般情形。

**一处关键差异（勿过度类比）**：Loop Transformer 权重固定、算子固定，程序写在权重里、只朝静态不动点走；本框架的 $\Psi_h$ 是输入依赖、可跨步演化（$h^{(i)}$ 自推断），不动点是"以算子 $h$ 为条件的"，更接近 Universal Transformer + 状态依赖算子。即 **Loop Transformer 是"固定算子迭代到不动点"的特例，本框架是"状态依赖算子迭代到不动点"的一般化**。


<a id="math-L4135"></a>
<a id="sec-3.7.2"></a>
#### 3.7.2 可解释最短流的算法族

§3.7 末的"可解释 = 保持在可解码流形 $\mathcal M$ 上"给出一个可操作的问题：**给定端点 $z_0,z_1$，找一条路径，使其上的点尽量可解码（$c(z_t)=\max_v p_\theta(v\mid z_t)$ 高），且总流长尽量短**。这是带纤维约束的最短路径，不是自由测地线（自由测地线即 $\lambda=0$ 的解，落在纤维外、不可解释）。三族现成算法：

1. **离散化 → 图最短路径（Dijkstra / A\* / beam search）**。把"可解释点"离散成 token 序列：节点 $=$ 文本 $t$（代表点 $z_t=E(t)$），边权 $=$ 相邻锚点间流长 $d(z_{t_i},z_{t_{i+1}})$。最短可解释路径 $=$ 该图最短路径。现成实现即 ToT / GoT / MCTS（AlphaProof 式）——C 类显式 CoT 的搜索视角，也是 §2.6 MDL（"最短描述 $=$ 最短路径"）的落地。
2. **投影 / 锚定流（交替投影 + decode-reencode）**。流走一步、再投影回纤维 $z\leftarrow E(g(z))$，反复。即 §3.7 的 $\mathcal L_{\text{audit}}$ 在推理时落地，本质是 retraction（收缩到约束子流形）。现成工具：交替投影（Dykstra）、projected flow、confidence guidance（对低 $c(z_t)$ 施斥力）。
3. **加权测地线 → Eikonal / Fast Marching Method**。把"不可解释区"编码进度量 $\tilde g(z)=w(z)\,g(z)$，$w(z)$ 在低置信区取大。$\tilde g$ 下的测地线自动贴可解释区走。现成算法即 Fast Marching（Sethian）：解 Eikonal 方程 $|\nabla u|_{\tilde g}=1$、沿 $\nabla u$ 回溯。

**三者合一的推荐配方（两段式）**：先离散搜骨架（A\*/beam 得锚点序列 $t_0,\ldots,t_N$），再连续填流（相邻锚点间 Riemannian flow 或 decode-reencode 锚定流），目标

$$\min_{\{t_i\},\gamma} \sum_i d(z_{t_i}, z_{t_{i+1}}) \;+\; \lambda\sum_i \big(\text{off-fiber penalty}\big).$$

其中 $\lambda$ 即 $h$ 的**读/改分量旋钮**：$\lambda\to\infty$ 强制每步贴纤维（可解释、绕路），$\lambda\to0$ 退化为自由测地线（短、出流形）。"最短测地流不一定可解释"在形式上即 $\lambda=0$ 的解落在纤维外，故必须 $\lambda>0$。现成单族算法都只覆盖一段：① 有离散骨架无连续流、② 简单但投影破坏流结构、③ 连续但需可微 $w$；合一封装暂无，最接近的是 Riemannian Flow Matching + confidence guidance。


<a id="math-L4462"></a>
<a id="sec-3.10"></a>
### 3.10 替代结构：Looped Z-Reasoner——把「Z 内 N 步算子复合 / 解码流」折叠为权重共享的不动点回环

> **动机**。§2.10 把 **Z 的生产者**（编码器主干 $E\to Z$）折叠成了权重共享的内部循环；现实中 Loop Transformer / DEQ / MR-Loop（§2.10 已列文献）走的是同一条路。本节处理**正交的另一端**：把 **Z 内的消费者**——推理算子 $\Psi_h$ 的 $N$ 步复合 $\Psi^{(N)}$（§3.5 / §3.7）与解码端流 $v_\psi$ 的 $N$ 步 Euler 积分（§4.1）——折叠为**单一权重共享算子迭代到不动点**，让计算在模型内部沿 $Z$ 产生回环。§3.7.1 已把 Loop Transformer / DEQ 标为 $\Psi_h$ 的参考锚点，§3.7.3 的 PSCO 是它的并行扫描实现，[`psco.py`](file:///home/simon-ma/JEPA/model/psco.py) 已落地线性骨架原型；但它们都停留在**机制描述**，没有像 §2.10 那样给出**收益 / 代价的数学推导 + Lean 机械化**。本节补上这块，并处理 $\Psi_h$ 的**状态依赖性**（$h$ 跨步自推断）这一让 Z 回环区别于编码器回环的核心难点。
>
> **与 §2.10 的关键区别（勿混）**：
> 1. **循环对象不同**：§2.10 循环「输入 $\to Z$」的编码器块 $B_\theta$（样本内权重固定、$h$ 不跨步）；本节循环「$Z\to Z$」的推理算子 $\Psi_h$（$h$ 由网络自推断、可跨步演化）。
> 2. **独有收益不同**：§2.10 权重共享**不减串行深度**（仍是 $T$ 步串行）；本节配合 PSCO 并行扫描可把前向串行深度从 $O(N)$ 压到 $O(\log N)$（§3.10.3 表）——这是 Z 内计算回环相对编码器回环的**独有算力收益**。
> 3. **独有代价不同**：§2.10 的代价是梯度衰减；本节额外付出两个代价：① **收缩约束**——不动点迭代只对收缩算子收敛，膨胀型算子被排除（`expanding_diverges`，§3.10.4）；② **状态依赖破坏不动点**——$h$ 未收敛时不存在 $Z^*=\Psi_h(Z^*)$，无法用 DEQ 隐式微分，$O(1)$ 显存收益丢失（§3.10.4 第 4 条）。
>
> 二者**正交可叠加**：先用 $E_{\text{loop}}$（§2.10）产出 $Z$，再用 $\Psi_{\text{loop}}$ 在 $Z$ 上推理 / 生成；解码端可把 $N$ 步 Euler 流也折进同一回环（§4.1.5 reflow 是其拉直版）。


<a id="math-L4473"></a>
<a id="sec-3.10.1"></a>
#### 3.10.1 定义

记 $Z\in\mathbb R^{L\times d}$（$d:d_{\text{hidden}}=1:4$ 不变，§2.2.7）、单算子参数数 $p_\Psi$、隐含模式网 $H$ 参数数 $p_h$。

**展开基线**（§3.5 / §3.7 现状）：$Z$ 内推理是 $N$ 个可相异的算子实例复合（每步 $h^{(i)}$ 自推断，算子参数也可随步独立）；解码端 Euler 是 $N$ 次独立速度场求值：

$$
Z^{(0)}=Z_{\text{in}},\quad Z^{(k+1)}=\Psi_{\theta_k,\,h^{(k)}}\!\big(Z^{(k)}\big)\ (k=0,\dots,N-1),\qquad Z_{\text{out}}=r\big(Z^{(N)}\big). \tag{LZR-1}
$$

总参数 $P_{\text{ff}}=N\cdot p_\Psi+P_{\text{readout}}$（每步算子各一套参数；读出头不参与步间共享）。解码端同理：$N$ 次 $v_\psi(\cdot,k\Delta t,c)$ 求值，参数 $\psi$ 虽共享但**算子身份随 $t$ 变化**（时间条件化），跨 $t$ 不构成权重绑定意义上的回环。

**回环推理器（Looped Z-Reasoner）**：单一共享算子 $\Psi_\theta$，$h^{(k)}=H(Z^{(k)})$ 跨步自推断，迭代 $T$ 次（或到不动点）后读出：

$$
\boxed{\ Z^{(0)}=Z_{\text{in}},\quad Z^{(k+1)}=\Psi_\theta\!\big(Z^{(k)};\,h^{(k)}\big),\quad h^{(k)}=H\!\big(Z^{(k)}\big)\ (k=0,\dots,T-1),\quad Z_{\text{out}}=r\!\big(Z^{(T)}\big)\ } \tag{LZR-2}
$$

总参数 $P_{\text{loop}}=p_\Psi+p_h+P_{\text{readout}}$（算子只存一份；$h$ 网另算，通常 $p_h\ll p_\Psi$）。

**线性化骨架**（在稳定段、$h$ 收敛到 $h^*$ 处，取 $\Psi_\theta$ 的线性部分，§3.7.3 式 (30)）：

$$
Z^{(k+1)}=M_{h^*}Z^{(k)}+b_{h^*},\qquad M_{h^*}=I+\nabla v_{h^*}(Z^*), \tag{LZR-3}
$$

与 §3.7.3 PSCO、§2.9 CARO、§2.10 MR-Loop 是**同一个仿射不动点迭代**（`Reasoning/Affine.lean` 幺半群），收敛性直接复用 `Contractive` + `AssocMem`。

**两种模式必须分开**（这是 Z 回环与编码器回环的核心数学差异）：

- **(a) 固定模式**（$h^{(k)}\equiv h^*$，描述端 $g_{\text{change}}\to0$ 或推理到达结论段）：退化为单算子仿射迭代 $Z^{(k+1)}=M Z^{(k)}+b$，满足单算子不动点方程 $Z^*=MZ^*+b$，可用 DEQ 隐式微分（式 (25)），$O(1)$ 显存。
- **(b) 状态依赖模式**（$h^{(k)}=H(Z^{(k)})$ 跨步变化，推理进行中）：**非自治**迭代，$Z^{(k+1)}=\Psi_{h^{(k)}}(Z^{(k)})$ 中算子随步改变，**不满足任何单算子不动点方程**；只能保证「轨迹稳定 $\Rightarrow$ 稳定点是终算子的不动点」（`FixedPoint.stabilized_is_fixed_point`，已证）。这一段必须显式展开 $m$ 步（§3.7.3 两段式的瞬态段），$O(1)$ 显存收益**不成立**。


<a id="math-L4506"></a>
<a id="sec-3.10.2"></a>
#### 3.10.2 线性化骨架与收敛（DEQ 极限）

**(a) 固定模式。** 当 $\rho(M_{h^*})<1$（§3.7.1 收缩条件，谱夹层 $\delta<\tilde a_{h,i}<1-\gamma$ 是其逐维加强，见 §3.7.3 的谱夹层边界）时：

1. 存在唯一不动点 $Z^*=(I-M_{h^*})^{-1}b_{h^*}=\sum_{j\ge0}M_{h^*}^j b_{h^*}$（Neumann 级数，`Contractive.geom_sum_one_sub`）；
2. 误差几何衰减 $Z^{(k)}-Z^*=M_{h^*}^k(Z^{(0)}-Z^*)$，$\|Z^{(k)}-Z^*\|\le K^k\|Z^{(0)}-Z^*\|$，$K=\|M_{h^*}\|<1$（`reasoner_tendsTo_fixedPoint`，推广自 §2.10 的 `mrLoop_tendsTo_fixedPoint`，初值取任意 $Z_{\text{in}}$ 而非 $0$）；
3. $T$ 足够大时 $Z^{(T)}\approx Z^*$，读出 $r(Z^*)$ 与 $T$ 无关（收益递减，可早停）；反传用 DEQ 隐式微分（式 (25)），只需留存 $Z^*$。

**反算子塌缩（模式分离）**：对固定线性部分 $M$，偏移 $b$ 单射地决定不动点——$b_1\neq b_2\Rightarrow Z^*_1\neq Z^*_2$（`fixedPoint_diff_b_diff_fp`，对任意线性 $M$ 成立，无需收缩）。含义：不同推理指令（不同 $b_h$）给出不同结论不动点，$\Psi_h$ 不会把所有指令坍缩到同一答案。这与 `mrLoop_no_input_collapse`（§2.10，守住 $Z$ 对输入的依赖）形成一对：输入注入守住「$Z$ 依赖输入」，模式分离守住「结论依赖指令」。

**(b) 状态依赖模式。** $h^{(k)}$ 跨步变化时，单算子不动点方程无意义。已证（`FixedPoint.stabilized_is_fixed_point`）：若轨迹在第 $N$ 步稳定（$Z^{(N+1)}=Z^{(N)}$），则 $Z^{(N)}$ 是**终算子** $\Psi_{h^{(N)}}$ 的不动点。这正是 §3.7「结论 $=$ 变换链不动点」的精确成立条件：只有当 $h$ 收敛（改分量 $h_{\text{change}}\to0$、$\Psi_h\approx\mathrm{id}$）时，稳定点才是不动点；推理进行中（$h$ 仍在变）的中间态不是任何算子的不动点，不能用 DEQ 隐式微分。


<a id="math-L4518"></a>
<a id="sec-3.10.3"></a>
#### 3.10.3 收益与代价：参数 / 算力 / 串行深度 / 显存 / 表达力 / 优化

下表对比展开基线（深度 $N$）与回环推理器（迭代 $T$、单层算子共享 + 状态依赖 $h$），形式化了的行标注对应 Lean 定理。

| 维度 | 展开基线（$N$ 步，算子可相异） | 回环 $\Psi_{\text{loop}}$（$T$ 迭代，算子共享 + $h$） | 说明 / Lean |
|---|---|---|---|
| **参数量**（容量代价） | $N\cdot p_\Psi+P_{\text{readout}}$ | $p_\Psi+p_h+P_{\text{readout}}$ | $p_h\le(N-1)p_\Psi$ 时省（`param_loop_le_free`）；$h$ 网通常远小于算子网，故显著省；若每步 $h$ 需高容量，$p_h$ 吃掉收益 |
| **算力 FLOPs** | $N\cdot C_\Psi$ | $T\cdot C_\Psi$ | 同深度 $T=N$ 时**渐进持平**（`eval_isBigO_T`，复用 §2.10）；省下的参数预算可加宽单层算子或加深 $T$ |
| **串行深度**（墙钟关键路径） | $O(N)$ | $O(\log T)$（配 PSCO 并行扫描） | **本节独有收益**：扫描深度 `scanDepth` 满足 `scanDepth(2T)=scanDepth(T)+1`（对数增长），而展开 `unrolledDepth(2T)=2·unrolledDepth(T)`（线性增长）；`scanDepth≤unrolledDepth`（`scanDepth_double` / `scanDepth_le_unrolled`）。编码器回环（§2.10）无此收益 |
| **训练显存（激活）** | $O(N\cdot L\cdot d)$ | 朴素 $O(T)$；检查点 / DEQ $O(1)$ | 复用 §2.10：朴素 $=O(T)$（`baseline_memory_isBigO_T`）且无界（`baseline_memory_unbounded`），检查点 / DEQ $=O(1)$（`checkpoint_memory_isBigO_one` / `deq_memory_isBigO_one`）；**仅固定模式 (a) 可用 DEQ**，状态依赖模式 (b) 必须展开 |
| **权重访存** | 每步读 $N$ 套不同权重 | 每 $T$ 步只读 $1$ 套算子（可驻留缓存） | 带宽受限加速器上降访能、提吞吐（同 §2.10） |
| **推理** | 固定 $N$ 步 | 可自适应停步（残差阈值，PSCO 早停免费） | 简单样本早停、难题跑满，GPU 深度都是 $O(\log T_{\max})$（§3.7.3） |
| **表达力（同深度）** | 各步算子独立（全函数空间） | 各步算子 $\in\operatorname{im}\Psi$（$\Psi$ 的值域） | 固定模式 = 全绑定对角子集（§2.10 LE-9）；状态依赖模式 = 各步在 $\operatorname{im}\Psi$ 内可相异，**介于全绑定与全独立之间**：$\text{tied}\subseteq\text{loop}(\Psi)\subseteq\text{free}$（`tied_is_sdl` / `sdl_realized_by_feedforward`） |
| **表达力（同参数预算）** | 深度受限 $N\approx P/p_\Psi$ | 可设 $T\gg N$（同参数下更深） | 「同参更深」潜在收益；但受梯度衰减 + 收缩约束双重限制 |
| **优化难度**（梯度代价） | 各步雅可比独立 | 共享权重 $\Rightarrow$ 回传 $\sum_t M^{T-t}$，几何衰减 | 复用 §2.10 `gradient_decay_with_K`；BPTT 截断 $\sum_{k<L}J^k$ 与 DEQ 完整逆 $(I-J)^{-1}$ 的关系由 Neumann 级数极限刻画（`geometric_series_limit`） |
| **收缩约束**（**新代价**①） | 无（每步可膨胀） | 必须 $\rho(M_h)<1$ 才收敛到唯一吸引不动点 | 膨胀型算子的不动点迭代**发散**：$x\mapsto Kx$（$K>1$）从 $x_0\neq0$ 迭代 $\|K^n x_0\|\to\infty$（`expanding_diverges`）——回环只能求吸引不动点，能表达的算法类受限 |
| **状态依赖代价**（**新代价**②） | 无 | $h$ 未收敛时无单算子不动点，DEQ 失效 | 瞬态段必须展开 $m$ 步（§3.7.3 两段式），$O(1)$ 显存收益在该段丢失；这是 $\Psi_h$ 状态依赖相对 Loop Transformer（固定算子）的额外代价 |
| **数值求解**（**新代价**③） | 无 | DEQ 每前向需 Picard / Anderson 迭代到收敛 | 额外算力 + 求解精度 / 重启策略是工程量（未形式化） |

> **诚实声明（2026-12-04 收紧）**：已形式化的是 `scanDepth` 的倍增递推和 `scanDepth≤n`，以及 §2.10 中**预先定义的计数函数**的 Big-O；`scanDepth=Θ(log n)`、实际检查点显存、真实 FLOPs/墙钟尚未完整形式化。表达力包含、不动点收敛、梯度衰减、Neumann 级数极限和膨胀发散有相应 Lean 定理。**仍为设计断言、未形式化**：常数因子、真实 GPU 墙钟 / 访存带宽 / kernel 融合、非线性 $\Psi_h$ 的表达力与「同参更深」泛化收益、DEQ 数值稳定性、状态依赖段 $m$ 的最优取值——需实测。三档取舍见 §3.10.6 第 7 条。


<a id="math-L4539"></a>
<a id="sec-3.10.4"></a>
#### 3.10.4 主要代价：梯度衰减、收缩约束与状态依赖非自治性

**1. 梯度衰减（复用 §2.10.4）。** 权重共享回环的反传梯度是各步贡献之和。线性化后第 $t$ 步信号穿过 $T-t$ 层共享雅可比 $M^\top$：

$$
\frac{\partial\ell}{\partial\theta}\Big|_{\text{来自 }Z^{(t)}}\propto\big(M^\top\big)^{T-t}\nabla_{Z^{(T)}}\ell,\qquad \|M^n v\|\le\|M\|^n\|v\|\le K^n\|v\|,\ K=\|M\|<1. \tag{LZR-4}
$$

（`gradient_decay_with_K`，仅依赖 `le_opNorm`。）$K$ 越小不动点收敛越快（LZR-3 第 2 条），但早期迭代梯度被 $K^{T-t}$ 杀得越狠——二者此消彼长，故必须谱夹层 $\delta<K<1-\gamma$（§3.7.3）而非一味取小 $K$。

**BPTT vs DEQ 的 Neumann 级数刻画（式 (34) 的形式化）。** §4.1.5 式 (34) 把 $L$ 步 BPTT 梯度写成截断 Neumann 级数 $\sum_{k=0}^{L-1}J^k$，DEQ 写成完整逆 $(I-J)^{-1}$。其代数核心已在 `Contractive.geom_sum_one_sub` 机械化：$(1-a)\sum_{i<k}a^i=1-a^k$；本节补极限：当 $|a|<1$ 时部分和 $\to\frac{1}{1-a}$（`geometric_series_limit`），即

$$
\sum_{k=0}^{L-1}a^k\xrightarrow{L\to\infty}(1-a)^{-1}. \tag{LZR-5}
$$

这就把「有限步 CoT / BPTT = 截断级数（有偏）」与「结论 $=$ 不动点 + DEQ = 完整逆（无偏）」的关系落到了定理：$L\to\infty$ 且 $\rho(J)<1$ 时二者相等（标量版；矩阵版同构，见 §4.1.5 末段「只在 $h$ 固定时严格成立」）。

**2. 收缩约束（表达力 / 容量代价，本节新代价①）。** 回环求不动点要求 $\Psi$ 在不动点附近是收缩（$\rho(J)<1$）。这是展开基线没有的约束——展开 $N$ 步中某些步可以是膨胀的（先把状态推开、后续再拉回），只要整体复合把端点映射好。回环则要求**每一步的迭代映射**都朝向吸引不动点，膨胀算子的不动点**迭代不可达**：

> 取 $f(x)=Kx$（$K>1$），其不动点是 $0$，但从任意 $x_0\neq0$ 迭代 $f^n(x_0)=K^n x_0$，$\|K^n x_0\|\to\infty$（`expanding_diverges`）。

故**回环只能求吸引不动点，能表达的算法类被限制在「收缩复合」内**。谱夹层（§3.7.3 五道防线第 1 条）是缓解：它把算子限制在逐维对角 $(\delta,1-\gamma)$，既保收敛（上界）又封死一步塌缩（下界），但代价是进一步缩小了算子族（排除负特征值振荡与强膨胀，见 §3.7.3 的谱夹层边界）。展开基线无此限制——这是回环为「同参更深 + $O(\log N)$ 深度 + $O(1)$ 显存」付出的**表达力代价**。

**3. 状态依赖非自治性（本节新代价②）。** Loop Transformer / 经典 DEQ 的算子固定（$F_\theta(Z;x)$，$x$ 样本内不变），故始终满足单算子不动点方程。本框架的 $\Psi_h$ 是**状态依赖**的（$h^{(k)}=H(Z^{(k)})$ 跨步演化），推理进行中 $h$ 不收敛 $\Rightarrow$ 无 $Z^*=\Psi_h(Z^*)$ $\Rightarrow$ DEQ 隐式微分（式 (25)）的前提不成立 $\Rightarrow$ 必须展开该段 rollout，$O(1)$ 显存收益丢失。§3.7.3 的两段式（瞬态段 $m$ 步显式 + 渐近段 DEQ）是应对：只有 $h$ 收敛后的渐近段能享受 $O(1)$ 显存。这是 $\Psi_h$ 比 Loop Transformer 多付的代价，也是「状态依赖算子」相对「固定算子迭代」的本质差异（§3.7.1 末段已点出）。


<a id="math-L4565"></a>
<a id="sec-3.10.5"></a>
#### 3.10.5 表达力包含的精细版：回环 $=$ 各步取自 $\operatorname{im}\Psi$ 的前馈

§2.10 (LE-9) 证明回环 $f^{\circ T}$ 是同深度前馈的**全绑定对角子集**（所有层取同一个 $f$）。Z 回环因 $h$ 跨步自推断，表达力落在**全绑定**与**全独立**之间。精确表述（纯函数代数，已在 Lean 机械化）：

令前馈网为层列表复合 $\mathrm{feedforward}([f_1,\dots,f_N])=f_1\circ\cdots\circ f_N$；状态依赖回环为 `sdl Ψ h T`：从 $Z^{(0)}$ 起依次作用 $\Psi(h_0),\Psi(h_1),\dots,\Psi(h_{T-1})$；全绑定回环为 $f^{\circ T}$（$h$ 取常值）。则

$$
\underbrace{\{\,f^{\circ T}:f\,\}}_{\text{全绑定（§2.10）}}\ \subseteq\ \underbrace{\{\,\mathrm{sdl}\,\Psi\,h\,T:\Psi,h\,\}}_{\text{状态依赖回环}}\ \subseteq\ \underbrace{\{\,\mathrm{feedforward}([f_1,\dots,f_T]):f_i\,\}}_{\text{全独立前馈}}. \tag{LZR-6}
$$

- 左包含（`tied_is_sdl`）：取 $h$ 为常值函数，全绑定 $f^{\circ T}$ 实现为状态依赖回环；
- 右包含（`sdl_realized_by_feedforward`）：任意状态依赖回环都能被一个层列表实现——层 $i=\Psi(h_i)$，全部落在 $\operatorname{im}\Psi$ 内；
- **反向均不成立**：全独立前馈可让各层取到 $\operatorname{im}\Psi$ 之外的函数；状态依赖回环可让相邻层不同（$h$ 变），故真包含全绑定。

**容量代价的精确含义**：回环省下参数的代价，是把每一步算子限制在 $\operatorname{im}\Psi$ 这一个网络的值域内；$h$ 恢复了「步间可相异」的自由度，但不能突破 $\operatorname{im}\Psi$ 的表达上界。当 $h$ 恒定时退化到 §2.10 的全绑定（最弱表达力）；当 $h$ 跨步充分变化且 $\Psi$ 足够宽时逼近全独立——但逼近程度取决于 $\Psi$ 的宽度与 $h$ 的容量，是「同参数预算下如何分配 $p_\Psi$ 与 $p_h$」的设计问题（未形式化，依赖实测）。


<a id="math-L4581"></a>
<a id="sec-3.10.6"></a>
#### 3.10.6 契约核对（对照 AGENTS 规则与 math.md 既有前提）

1. **$Z$ 保持连续、不引入语义量化瓶颈**：回环迭代全程在 $\mathbb R^{L\times d}$ 连续值上进行（LZR-2/3），不施加 FSQ/VQ/RVQ（同 §2.6 / §2.9.5 / §2.10.6 契约 1）。✅
2. **反塌缩**：① 输入侧由 $E$（§2.2.4）守住；② 算子侧由模式分离 `fixedPoint_diff_b_diff_fp`（不同指令 $\Rightarrow$ 不同结论不动点）+ 读出头锚定（$\mathcal L_{\text{readout}}$，§3.7.3 防线 2）+ 方差正则（防线 3）+ 谱夹层（防线 1，封死 $\tilde A_h\to0$ 一步塌缩）共同守住；③ `expanding_diverges` 反向说明收缩约束本身封死了「算子膨胀后失稳」这一塌缩路径。✅
3. **$d:d_{\text{hidden}}=1:4$**：回环只改 $Z$ 内计算的参数组织，不改维度比例；读出头 $r:Z\to$ 输出与算子隐藏维仍按 §2.2.7。✅
4. **通路 / 关系分离（§4.5）**：回环迭代是关系聚合（对 $Z$ 反复重组），读出 $r$ 是逐位置通路映射，二者仍分离；关系从「$N$ 个相异算子复合」变为「同算子族的 $T$ 次复合」，通路仍 $O(L)$ 独立。✅
5. **与 §3 对齐推理的衔接**：回环只替换 $Z$ 内**计算**的组织方式（$N$ 步展开 $\to$ $T$ 步共享迭代），产出的仍是连续 $Z$；§3.1 硬对齐、§3.2 交叉掩码、§3.4 PAC、§3.8 统一预测框架在 $Z$ 之上照常进行，契约不变。✅
6. **与 §2.10 / §3.7.3 的正交性**：§2.10 循环编码器（输入 $\to Z$），本节循环推理算子（$Z\to Z$），§3.7.3 PSCO 是本节的并行扫描实现——三者可叠加：$E_{\text{loop}}$ 产 $Z$，$\Psi_{\text{loop}}$（PSCO 加速）在 $Z$ 上推理，互不冲突。本节给 PSCO 补上 §2.10 级别的收益 / 代价形式化，不替代它。✅
7. **三档规模可扩展性（AGENTS 模型规模规则）**：
   - **小规模（CPU 冒烟，$\le10$M）**：现有 `tiny`/`small` 的 $N$ 很小，回环收益不明显，但可直接设 $T=N$ 验证算法正确性（损失下降、不动点收敛 `reasoner_tendsTo_fixedPoint`、模式分离 `fixedPoint_diff_b_diff_fp`、膨胀发散被谱夹层排除 `expanding_diverges`），纯 CPU 可跑（回环算子是纯 PyTorch，无 GPU-only 依赖，不进入 `pyproject.toml` 可选 extra）。
   - **中型（GPU + 真实数据，0.3B–7B）**：主要受益档。参数 $\div N$ 释放的预算可加宽算子或转给对齐 / 生成头；**$O(\log N)$ 串行深度**（PSCO）是长推理 / 长 CoT 的关键墙钟收益；长上下文下跨循环梯度检查点把激活显存从 $O(N\cdot L\cdot d)$ 降到 $O(L\cdot d)$ 乃至 $O(1)$（DEQ）。支持 bf16/AMP、`torch.compile`、梯度检查点（成熟库能力）。
   - **大规模（scaling 极限）**：权重共享是规模化刚需；DEQ 隐式微分使有效迭代深度 $T$ 可远超显存允许的展开深度，$O(1)$ 激活支撑极深有效推理深度，用于检验 scaling law 的收益 / 拐点与收缩约束下的表达力极限（`expanding_diverges` 划定的算法类边界）。若引入 GPU-only 隐式求解器，按 AGENTS 规则放入 `pyproject.toml` 可选 extra，保证第 1 档仍纯 CPU。


<a id="math-L4594"></a>
<a id="sec-3.10.7"></a>
#### 3.10.7 Lean 形式化（见 §1.0 对照表，全部无 sorry / 无新增公理）

(LZR-1)–(LZR-6) 的可证核心已在 [`lean-math/LeanMath/Reasoning/LoopedZReasoner.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Reasoning/LoopedZReasoner.lean)（命名空间 `LoopedZReasoner`）机械化；收敛性复用既有 `Affine` / `Contractive` / `AssociativeMemory` / `FixedPoint` / `LoopedEncoder`：

| 断言 | 定理 | 对应公式 |
|---|---|---|
| (LZR-6) 表达力三层包含：全绑定 $\subseteq$ 状态依赖回环 $\subseteq$ 全独立前馈 | `tied_is_sdl` / `sdl_realized_by_feedforward` | §3.10.5 |
| 参数量：$p_\Psi+p_h\le N p_\Psi$（$p_h\le(N-1)p_\Psi$）⇒ 回环省参 | `param_loop_le_free` / `param_loop_lt_free` | §3.10.3 |
| 反算子塌缩（模式分离）：固定 $M$ 下 $b_1\neq b_2\Rightarrow$ 不动点不同 | `fixedPoint_diff_b_diff_fp` | §3.10.2 |
| (LZR-4) 梯度衰减 $\|M^n v\|\le K^n\|v\|$（优化代价，复用 §2.10） | `gradient_decay_with_K` | §3.10.4 |
| (LZR-5) Neumann 级数极限 $|a|<1\Rightarrow\sum_{i<k}a^i\to(1-a)^{-1}$（BPTT vs DEQ，式 34） | `geometric_series_limit` | §3.10.4 / §4.1.5 |
| 收缩约束代价：$K>1$ 时膨胀算子迭代 $\|K^n x_0\|\to\infty$（不动点不可达） | `expanding_diverges` | §3.10.4 |
| 串行深度：扫描 `scanDepth(2T)=scanDepth(T)+1`（对数）vs 展开 `unrolledDepth(2T)=2·unrolledDepth(T)`（线性）；`scanDepth≤unrolledDepth` | `scanDepth_double` / `scanDepth_le_unrolled` / `scanDepth_isBigO_unrolled` | §3.10.3 |
| DEQ 极限：$\|M\|<1$ 时从任意初值 $Z_{\text{in}}$ 迭代 $\to$ 不动点 $Z^*$（推广 §2.10 `mrLoop_tendsTo_fixedPoint`） | `reasoner_tendsTo_fixedPoint` | §3.10.2 |

> **形式化边界（诚实）**：Lean 证明的是**表达力包含（函数代数）、参数计数不等式、不动点对偏移的单射性、算子范数幂次界、Neumann 级数极限、膨胀发散、串行深度递推对比、big-O 与不动点收敛**——代数结论对任意域 $K$ / 任意模 $V$ 成立；分析结论（极限、big-O）对 $T\to\infty$ / $k\to\infty$ 的 `Filter.atTop` 成立。**未形式化**：常数因子与真实墙钟 / 访存 / kernel 融合、非线性 $\Psi_h$ 表达力与「同参更深」泛化、DEQ 数值稳定性与求解精度、状态依赖段 $m$ 的最优取值、$\operatorname{im}\Psi$ 逼近全独立的程度——均为设计分析，依赖实测，见 [lean-math/README.md](file:///home/simon-ma/JEPA/lean-math/README.md)「问题 12」。线性化骨架（LZR-3）是数学分析对象，真实块的非线性行为需实验验证（同 §2.9 / §2.10 / §3.7.3 的边界声明）。


<a id="math-L4611"></a>
<a id="sec-3.11"></a>
### 3.11 时间分层与慢/快谱分离（借鉴 H-JEPA）

> **问题来源**。H-JEPA（LeCun 团队 2026，`arXiv:2610.06805`）用「L 层动作条件 JEPA 堆叠、每层在**自己的潜空间**里预测更远期未来」实现时间分层，并报告「高层丢弃快变不可预测细节、保留慢变任务相关状态」。本节把它放进本框架的数学语言，回答两个问题：**(Q1)** 「可预测性 → 保留/丢弃」作为补充判据是否数学有利；**(Q2)** 本框架是否已隐含时间分层、若没有该如何修正才能满足全部既有公式。


<a id="math-L4615"></a>
<a id="sec-3.11.1"></a>
#### 3.11.1 Q1：可预测性判据的数学地位——收缩谱上的慢/快分离

§2.6 的 $\rho=\|v-Mk\|^2$ 是**单步**冗余（给定记忆后还剩多少），不区分「可预测时域」。但 §2.1/§3.7 已确立：目标 $I(Z;Y)$ 是**慢变、稳定、可预测**的语义因子，而「可预测」本身带**时域轴**——短时域可预测（快）≠ 长时域可预测（慢）。H-JEPA 的「留慢丢快」正是把这条时域轴显式化。

本框架**不需要引入新的时域参数**：收缩算子的谱本身就是时域轴。对角收缩 $M=\operatorname{diag}(\tilde a_h)$（§3.7.3 谱夹层 $\delta<\tilde a_{h,i}<1-\gamma$）的分量 $i$ 在 horizon $k$ 的持久性为 $\tilde a_{h,i}^k$，它随 $\tilde a_{h,i}$ 单调（`persistence_mono`）、快特征（小 $\tilde a$）以 $a^k\to0$ 衰减（`fast_decay`）、快分量相对慢分量以 $(a/b)^k\to0$ 趋于可忽略（`fast_slow_ratio`）。因此：

- **慢特征 ⟺ 大特征值**（$\tilde a\to1-\gamma$，长时域可预测，高层保留）；
- **快特征 ⟺ 小特征值**（$\tilde a\to\delta$，短时域可预测，低层/丢弃）。

于是「可预测性 → 保留/丢弃」判据的**代数核心是可判定的**：它是谱夹层下界 $\delta$ 的 horizon 化，而非启发式。这与 §2.6「测差值、别估熵」一致——把「差值」从单步 $\rho$ 推广到 horizon 参数化的显著性 $s^{(\tau)}=I(x;Y\mid \tilde x,\text{历史}\tau)$；其**互信息版本**：有限字母表下「条件集（历史）扩大 ⇒ 残余条件 MI 缩小」的单调性已由 [`lean-math/LeanMath/InfoTheory/ConditionalDPI.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/InfoTheory/ConditionalDPI.lean) : `conditional_data_processing_with_context` 形式化（直接前提是新增历史 $C$ 与当前 token $X$ 在 $(Y,Z)$ 下条件独立，即 $I(X;C\mid Y,Z)=0$；不能仅引用式 51 的 $W$ 条件独立作为充分条件）；连续实值潜变量的 MI 定义与率失真仍属测度论（同 §8.4 命题 12 的连续部分），但代数核心（谱单调 + 快衰减）已由 [`lean-math/LeanMath/Reasoning/TemporalHierarchy.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Reasoning/TemporalHierarchy.lean) 机械化。


<a id="math-L4626"></a>
<a id="sec-3.11.2"></a>
#### 3.11.2 Q2：框架是否已隐含时间分层——关联扫描的跨步前缀

**结论：框架未以「独立潜空间堆叠」隐含时间分层，但同一收缩关联扫描的「跨步前缀」即是一层，无需新建任何算子。**

H-JEPA 的做法是堆叠 $L$ 个独立 JEPA（各自 $E^{(\ell)},A^{(\ell)},F^{(\ell)}$、独立潜空间 $Z^{(\ell)}$）。这**违反**本框架两条契约：单一共享 $Z$（§2.6）与「有损只发生在 token 层、$Z$ 全程连续、不量化」（§2.6）。强行照搬会引入 $L$ 个量化瓶颈与对齐边界。

但本框架已有更优的原语：§3.7.3 的关联扫描（Blelloch）**已经物化整条轨迹** $Z^{(0..N)}$。时间分层的第 $\ell$ 层（stride $s_\ell$）只需**读扫描在索引 $\{s_1\cdots s_\ell\cdot t\}$ 处的前缀**——这是 $O(1)$ 的索引选择、零额外前向。层次组合由仿射幺半群的结合性给出：$M^{a+b}=M^a\circ M^b$（`powL_add`），故「走 $a$ 步的层 + 走 $b$ 步的层 = 走 $a+b$ 步」，任意多层嵌套是其反复应用；跨步复合仍仿射、仍收缩（`iterate_still_contracting`：严格收缩 $f$ 的 $n$ 次迭代常数 $K^n<1$），因此**每一层的不动点收敛保证（Banach）由基层直接继承，无需为每层重证**。


<a id="math-L4634"></a>
<a id="sec-3.11.3"></a>
#### 3.11.3 更优方案：谱时间分层（Spectral Timescale Hierarchy, STH）

把 3.11.1 与 3.11.2 合并，得到比 H-JEPA 更适合本框架的时间分层方案——**不新增潜空间，只用「收缩谱 + 跨步扫描」**：

1. **谱即层级**：收缩算子 $M$ 的对角谱 $\tilde a_i\in(\delta,1-\gamma)$ 天然把 $Z$ 的维度按「快慢」分层——大特征值维度 = 高层抽象态、小特征值维度 = 低层细节。这与 §3.7.3 谱夹层**同一对象**，反塌缩（下界 $\delta$ 防慢模式坍缩、上界 $1-\gamma$ 保收敛）不新增约束。
2. **跨步扫描即多分辨率**：关联扫描物化全轨迹，第 $\ell$ 层 = 读 stride $s_\ell$ 的前缀，$s_\ell$ 越大越「粗」；层次嵌套由 `powL_add` 保证，任意组合。
3. **GPU 特性**：与 §3.7.3 关联扫描的 $O(\log N)$、§3.10.3 串行深度判据一致——扫描 $O(\log N)$、跨步索引 $O(1)$、无新增 kernel；谱分解是逐元素乘加、`torch.compile` 自动融合。串行深度 $O(\log N)$，优于 H-JEPA 逐层 rollout 的 $O(\sum_\ell H_\ell)$。
4. **契约兼容**：$Z$ 单一、连续、不量化；有损仍只在 token 层（§2.6）；不新增模态边界。

**一句话**：H-JEPA 给本框架的价值不是「独立潜空间堆叠」，而是「时间分层 = 收缩谱的慢/快分离 + 关联扫描的跨步前缀」这一**零新增算子**的设计；本框架已有的收缩幺半群（§2.9/§3.7.3）恰好是它的最优载体，无需照搬 H-JEPA 的多潜空间。

**边界（诚实）**：「慢/快 = 大/小特征值」的对应依赖对角/低秩骨架（§3.7.3 的线性化假设）；真实非线性残差 $r_h(Z)$ 的时域分离是否同样干净需实验验证（同 §3.7.3/§2.9 的边界声明）。互信息版 horizon 显著性 $s^{(\tau)}$ 的有限字母表单调性核心已形式化（`InfoTheory/ConditionalDPI.lean`，式 51 条件独立下）；连续测度论版本未形式化（§8.4 命题 12 同款连续部分）。


<a id="math-L4647"></a>
<a id="sec-3.11.4"></a>
#### 3.11.4 更深入的推导：不动点的跨步不变性（已 Lean 机械化）

3.11.2 断言「每层结论一致」——这需要一个更强的代数保证：**基层收缩映射的不动点（抽象结论）不随 stride 改变**。本小节给出机械化的证明链（[`Reasoning/TemporalHierarchy.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Reasoning/TemporalHierarchy.lean) 第 4 节）。

**几何级数伸缩恒等式**。对任意线性算子 $M$ 与 stride $s$，几何部分和 $\Sigma_{i<s}M^i$ 满足

$$(id-M)\circ\Big(\textstyle\sum_{i<s}M^i\Big)\;=\;id-M^s \qquad\text{(`geom_series_telescope`)}$$

这是粗、细不动点关系的代数根基：粗算子的方程为 $(id-M^s)z=\Sigma_{i<s}M^i b$，且 $(id-M^s)=(id-M)\circ S$，其中 $S=\Sigma_{i<s}M^i$。但要由粗不动点反推细不动点，**需要 $S$ 可逆**；仅 $I-M$ 可逆只保证细方程有唯一解，不能排除 $S$ 的核产生额外的粗不动点，因此不足以保证反向等价。

**不动点的跨步不变性（正向）**。设 $z$ 是基层不动点：$Mz+b=z$。则对任意 $k$ 迭代稳定 $z=\text{iterate}(M,b,k,z)$（`fixed_point_iterate`），结合闭式（§3.7.3 `iterate_eq_closedForm`）得

$$z \;=\; M^s z+\textstyle\sum_{i<s}M^i b \qquad\text{(`fixedPoint_stride_invariant`)}$$

即 $z$ 同时是任意 stride $s$ 粗算子 $(M^s,\Sigma M^i b)$ 的不动点。**抽象结论（不动点）不依赖时间分辨率**——这是谱时间分层「每层同一 $Z$、同一结论、只差分辨率」的数学保证，也是它与 H-JEPA「每层独立潜空间」的根本区别：H-JEPA 每层收敛到**不同**潜空间的**不同**不动点，本框架每层收敛到**同一** $Z$ 的**同一**不动点。

**速率-分辨率权衡**。对收缩常数 $K\in[0,1]$，$K^s\le K$（$s\ge1$，`rate_mono_stride`）。故 stride 越大（层越粗），Banach 迭代收敛**越快**（常数 $K^s$ 越小），但每步覆盖 horizon 越**长**、时间分辨率越**粗**——一个显式的速率/分辨率权衡，可为每层选最优 stride。

**未形式化的边界**：反向（粗算子不动点 ⟹ 基层不动点）需要 $\Sigma_{i<s}M^i$ 可逆，等价于 $M$ 无 $s$ 次单位根特征值；对严格收缩（谱半径 $\rho(M)<1$）恒成立，但「$\rho(M)<1\Rightarrow\Sigma M^i$ 可逆」的谱论未在此机械化（依赖 §3.7.1 收缩 / Neumann 级数，同 Reasoning/Contractive.lean 的边界声明）。


<a id="math-L4667"></a>
<a id="sec-3.11.5"></a>
#### 3.11.5 最优 stride 的闭式与速率-分辨率权衡（已 Lean 机械化）

**问题设置**。给定收缩常数 $K\in(0,1)$、目标残余 $\varepsilon\in(0,1)$，一个 stride $s$ 的层每做一次粗迭代把残余乘以 $K^s$（§3.11.4 `lipschitz_iterate`）。问：达到残余 $\le\varepsilon$ 需要多少次粗迭代 $n$？

**闭式解（迭代次数）**。残余界是 $K^{s\cdot n}$（`pow_mul_stride`：$(K^s)^n=K^{s\cdot n}$，**只依赖总 horizon $s\cdot n$**）。要 $K^{s\cdot n}\le\varepsilon$，取对数（$K<1\Rightarrow\log K<0$）：

$$s\cdot n \;\ge\; \frac{\log(1/\varepsilon)}{\log(1/K)} \;=:\;\Lambda \qquad\Longrightarrow\qquad n_{\min}(s)=\left\lceil\frac{\Lambda}{s}\right\rceil$$

其中 $\Lambda=\log(1/\varepsilon)/\log(1/K)$ 是**总 horizon 预算**，与 stride $s$ 无关。

**关键结构：平权权衡（flat tradeoff）**。由 `pow_mul_stride`，残余界 $K^{s\cdot n}$ 只由乘积 $s\cdot n$ 决定；由 `residual_horizon_mono`，$H\le H'\Rightarrow K^{H'}\le K^H$（残余随总 horizon 单调递减）。故：

- **精度（残余）由总 horizon $\Lambda$ 决定，与 stride 分解无关**——这是 §3.11.4 不动点跨步不变性的定量形式：**无法靠「多分几层」买到精度**。
- **stride 只在「迭代次数 vs 分辨率」间做平权交换**：$n_{\min}(s)=\lceil\Lambda/s\rceil$ 随 $s$ 单调递减（`coarse_iterations_mono`），但总工作量 $s\cdot n_{\min}(s)\approx\Lambda$ 恒定。

**最优 stride 的判定**。既然精度与 stride 无关、总工作量也近似恒定，**最优 stride 不由精度决定，而由下游的时间分辨率需求与显存/带宽决定**：

1. **分辨率下界**：若需分辨时域尺度 $\tau$（以 base step 计），则 $s\le\tau$。
2. **慢特征保真上界**（连接 §3.11.1 谱夹层）：最慢特征 $\tilde a_{\max}=1-\gamma$ 在 stride $s$ 后的持久性为 $(1-\gamma)^s$；若要求它在读出头可见（$\ge$ 阈值 $\theta$），则 $(1-\gamma)^s\ge\theta\Rightarrow s\le\log\theta/\log(1-\gamma)$。
3. **综合最优**（取可行区间最大 stride，最小化迭代/显存）：

$$s^* \;=\; \min\Big(\tau,\ \big\lfloor \tfrac{\log\theta}{\log(1-\gamma)}\big\rfloor\Big)$$

**对本框架的借鉴意义**（承接 §3.11.1 谱时间分层）：

1. **精度与层级解耦**：不动点跨步不变 + 残余只依赖 $\Lambda$ ⟹ 「加层」不能提升抽象结论精度，层级设计只服务于**计算/带宽/分辨率**，不服务于精度。纠正「更深分层 = 更准世界模型」的误区。
2. **最优 stride 由谱夹层给出**：$s^*$ 的上界 $\log\theta/\log(1-\gamma)$ 直接来自谱夹层上界 $1-\gamma$（§3.7.3）——快/慢分离（§3.11.1）与最优 stride（本节）是**同一组谱参数的两种用法**：慢维度（$\tilde a\to1-\gamma$）可粗 stride，快维度（$\tilde a\to\delta$）必须细 stride。
3. **与 $\rho$ 压缩正交**：$\rho$ 压缩（§2.6）是 token 层「写后压」的**步内**冗余（单步内哪些 token 保留），stride 是**跨步**的时间分辨率（几步一读）——两者都是「慢/快」，但作用于不同粒度，不可混淆。
4. **GPU 特性**：`pow_mul_stride` + `coarse_iterations_mono` 说明在 $O(\log N)$ 关联扫描（§3.7.3）下，stride 只影响**物化状态数**（$N/s$）而非并行深度——最优 stride 本质是「在满足分辨率约束下最小化显存/带宽」，与 §3.10.3 串行深度 $O(\log N)$ 相互独立。
5. **落地方向（不在此落地）**：可把 $s^*=\min(\tau,\lfloor\log\theta/\log(1-\gamma)\rfloor)$ 写入 config 作为 `stride_schedule` 默认，由 $\gamma,\theta,\tau$ 三个超参决定，无需手工调 stride。

**未形式化的边界**：$\Lambda$ 与 $s^*$ 的对数/取整闭式依赖 $\log$ 的实数分析（未在此机械化）；Lean 已证的代数核心是 `pow_mul_stride`（残余只依赖总 horizon）、`residual_horizon_mono`（单调递减）、`coarse_iterations_mono`（stride 越大越快），闭式是它们的直接对数推论。

---


<a id="math-L4702"></a>
<a id="sec-3.12"></a>
## 3.12 Z 空间的隐式时间轴（序列输入注入，非时间分层方案）

> **问题**：能否**不引入时间分层**（§3.11），直接在原方案的单一 $Z$ 中隐式承载视频时间轴，使（1）有时间的视频与（2）无时间的文字在 $Z$ 上对齐，（3）算子在隐式时间轴上运算？本节给出数学回答与机制。


<a id="math-L4706"></a>
<a id="sec-3.12.1"></a>
#### 3.12.1 负结果：自治收缩只给「深度」，不给「时间」

原方案的核心算子是**自治仿射收缩** $Z^{(k+1)}=MZ^{(k)}+b$（§2.9/§3.7.3）。它的唯一不动点 $z^*=(I-M)^{-1}b$ 是**时间不变的**（§3.11.4 `fixedPoint_stride_invariant`），且轨道 $Z^{(k)}\to z^*$（`mrLoop_tendsTo_fixedPoint` / §3.7.1）。因此：**把视频「迭代到不动点」必然把时间序列坍缩成单个时间不变摘要**——自治收缩的 $Z$ 不保留时间。

§2.10 的 MR-Loop（输入注入 $h\mapsto Mh+Me$）修复了「输入坍缩」（`mrLoop_no_input_collapse`：不同输入 $e$ ⟹ 不同不动点），但它注入的是**固定**输入 $e$，收敛到的仍是一个**输入依赖但时间不变**的不动点 $\mathrm{fp}(e)$。所以 MR-Loop 给的是**深度**（单输入 $\to$ 摘要），不是**时间**（输入序列 $\to$ 状态序列）。


<a id="math-L4712"></a>
<a id="sec-3.12.2"></a>
#### 3.12.2 机制：序列输入注入（把「固定输入」推广为「逐帧输入」）

要让单一 $Z$ 隐式承载时间，唯一缺失的机制是**把 MR-Loop 的固定输入 $e$ 换成逐步变化的输入 $x_t$**：

$$Z^{(t+1)} \;=\; M\,Z^{(t)} + x_t$$

其闭式（`iterateSeq_eq_closedForm`，已 Lean 机械化）为**升幂卷积**：

$$Z^{(t)} \;=\; M^t Z^{(0)} \;+\;\sum_{i<t} M^{\,t-1-i}\, x_i$$

**这是「隐式时间」的数学核心**：$Z^{(t)}$ 携带**完整输入历史** $(x_0,\dots,x_{t-1})$，时间轴被折叠进算子 $M$ 的幂与卷积，而非 $Z$ 的显式维度。故 $Z^{(t)}$ 与文字模态的 $Z$（单向量）**同维、可对齐**——这正是「隐式」的含义：时间不进维度，进递归。

**对齐**：文字（无时间）对齐到视频的**时间不变摘要** $z^*=(I-M)^{-1}\bar{x}$（$\bar{x}$ 为时间平均输入），即自治收缩的不动点；视频的**时间变分量** $\sum M^{t-1-i}(x_i-\bar{x})$ 承载运动/变化，不与文字对齐（文字无时间轴可表达之）。这与 §3.4 跨模态硬对齐一致：跨模态对齐发生在**时间不变内容**上，时间变内容只存在于有时轴的模态内部。

**算子运算**：算子 $M$ 沿 $t$ 逐帧作用（同一 $M$），即 §3.7.3 的关联扫描（PSCO）——时间轴 = 扫描下标，算子 = 扫描的幺半群元。


<a id="math-L4728"></a>
<a id="sec-3.12.3"></a>
#### 3.12.3 机制性质（GPU 友善 + 反塌缩）

1. **GPU 友善**：序列注入是 §3.7.3 关联扫描的输入注入形式，$O(\log T)$ 并行深度、无新增 kernel；$x_t$ 的注入是逐元素加，`torch.compile` 自动融合。
2. **不引入量化/新维度**：$Z$ 仍单一、连续、不量化（§2.6），时间不进维度——与「有损只在 token 层」契约一致。
3. **反塌缩**：时间变分量 $\sum M^{t-1-i}x_i$ 使 $Z^{(t)}$ 对输入序列**可区分**（不同帧序列 ⟹ 不同状态轨迹），避免 MR-Loop 单输入时的「时间不变塌缩」；同时 $\|M\|<1$ 保证历史按 $K^{t-i}$ 衰减（`fast_decay`），旧帧影响力有限（因果、有限记忆）。


<a id="math-L4734"></a>
<a id="sec-3.12.4"></a>
#### 3.12.4 对本框架的意义与边界

**意义**：原方案**无需时间分层即可隐式承载时间**——只需把 MR-Loop 的固定输入 $e$ 换成逐帧输入 $x_t$（一个薄改动）。这回答了「文字↔视频能否在单一 $Z$ 对齐」：**能**，对齐发生在时间不变摘要 $z^*$ 上。算子沿隐式时间轴的运算就是已有 PSCO 扫描。

**与 §3.11 时间分层的关系**：二者正交——§3.11 的跨步分层是**多时间尺度**（同一序列在不同 stride 下的摘要），本节是**单时间尺度的隐式时间承载**（把时间折进递归）。需要多尺度时叠加 §3.11，不需要时仅用本节机制。

**边界（诚实）**：$z^*=(I-M)^{-1}\bar{x}$ 的「时间平均 $\bar{x}$」是分析/设计量，未机械化；$x_t=E(o_t)$ 逐帧注入假设视频帧可独立编码（帧间依赖由 $M$ 沿时间传递），真实视觉编码器的帧间混合需实验验证（同 §2.7 边界）。闭式 `iterateSeq_eq_closedForm` 已对任意域 $K$、任意模 $V$、任意输入序列 $x:\mathbb{N}\to V$ 机械化。

---


<a id="math-L4744"></a>
<a id="sec-3.13"></a>
## 3.13 融合方案：单 Z 骨架上的「慢特征保护 + 快特征自反馈」（§3.11 × §3.12 取舍）

> **问题**：§3.11（多时间尺度）提供谱定向「留慢丢快」，但有 `pow_mul_stride` 的平权权衡（不提升精度）+ 独立层参数陷阱；§3.12（单尺度隐式时间 + ρ压缩）简洁、跨模态对齐、GPU 友善，但记忆受收缩谱 $K^t$ 限制、无谱定向丢弃。能否**取二者之长**——在单 Z 隐式时间骨架上，用「慢特征保护」抬升长程记忆下界，用「快特征门控自反馈」修正短期误差且不扰动长期不变特征？本节给出数学形式，核心已在 Lean 机械化。


<a id="math-L4748"></a>
<a id="sec-3.13.1"></a>
### 3.13.1 语义约定：慢 = 时间不变，快 = 时间相关

本框架把 §3.11 的「慢/快谱分离」按**语义**重标注（这是融合的关键取舍，不再是单纯的大/小特征值）：

- **慢特征**（时间无关 / 弱相关）：特征值 $a_s$ 接近 $1$，$M$ 作用近似保持 → 对应时间不变摘要 $z^*=(I-M)^{-1}\bar x$（§3.12.2 的文字对齐目标）。
- **快特征**（时间相关 / 短期状态）：特征值 $a_f$ 接近谱夹层下界 $\delta$，$M$ 作用快速衰减 → 对应瞬态运动 / 变化（§3.12.2 的时间变分量 $\sum M^{t-1-i}(x_i-\bar x)$）。


<a id="math-L4755"></a>
<a id="sec-3.13.2"></a>
### 3.13.2 机制一：慢特征保护（谱正则，抬升长程记忆下界）

**数学形式**：把慢维特征值从 $a_s$ 抬升到 $a_s'\in[a_s,1)$，快维不变。即受保护转移 $\tilde M$ 的慢维特征值为 $a_s'$（仍 $<1$，保收缩）。这是**对角缩放**（保护算子 $P$ 在慢维 $\times(a_s'/a_s)\ge1$，快维 $\times1$），不引入新维度、不改算子结构。

- **`slow_retention_lifted`**：$0\le a_s\le a_s'\Rightarrow a_s^k\le a_s'^k$。逐 horizon $k$ 的留存下界由 $a_s^k$ **抬升**到 $a_s'^k$——这正是「长程记忆下界抬升」的逐点形式：慢特征不再被收缩以 $a_s^k\to0$ 湮灭，而是以更慢的 $a_s'^k$ 留存。
- **`protected_slow_still_contracting`**：$a_s'\in[0,1)$ 时 $a_s'^k<1$（$k>0$），只说明幂衰减和 $\rho(M)<1$；**不自动保持谱夹层上界**。若要求 $\delta<\tilde a_i<1-\gamma$，还必须分别验证 $a_s'<1-\gamma$ 和下界 $\delta<a_s'$（后者可由 $a_s\ge\delta$、$a_s'\ge a_s$ 继承）。
- **`slow_fast_gap_widened`**：$a_s^k-a_f^k\le a_s'^k-a_f^k$——慢（保留）与快（衰减）的留存**差距被拉大**，分离被强化（§3.11 `fast_slow_ratio` 的「保护强化」版本，用差值避开除法）。

**取舍**：$a_s'\to1^-$ 换取更长留存，但减慢收敛（§3.11 `rate_mono_stride` 的对偶）。$a_s'$ 是「留存 vs 收敛」的旋钮——这是把 §3.11 的「分层」降级为「单旋钮谱正则」的关键：不引入独立层，只调一个超参。


<a id="math-L4765"></a>
<a id="sec-3.13.3"></a>
### 3.13.3 机制二：快特征门控自反馈（修正短期、放过长期）

**数学形式**：自反馈修正 $F=C\circ\Pi_f$（`gatedFeedback`）——修正算子 $C$ 先经快投影 $\Pi_f$ **门控**，只作用于快（时间相关）子空间。

- **`feedback_spares_slow`**：$\forall z,\ \Pi_f(\Pi_s z)=0\Rightarrow F(\Pi_s z)=0$——自反馈对慢（时间无关）特征**零扰动**，长程不变内容被保护。
- **`feedback_correction_decays`**：快特征值 $a_f\in[0,1)$ 的修正 $a_f^k\to0$——自反馈的修正**随 horizon 衰减**，只修正近期（短期）误差。

**自反馈模式（§5）下的行为**：短期误差（快子空间）被 $F$ 及时修正；长期不变特征（慢子空间）不受 $F$ 扰动——即「自反馈修正短期、对长程无关特征影响变小（此处为 0）」。这满足用户对自反馈的期望：短期闭环校正有效，长期不变内容不被误改。


<a id="math-L4774"></a>
<a id="sec-3.13.4"></a>
### 3.13.4 融合的正确性（对照框架契约）

1. **Z 连续、单空间**：保护与门控都是线性算子，不引入量化 / 新维度，时间仍折进递归（§3.12），有损只在 token 层 ρ压缩——符合 §2.6「有损只在 token 层」契约。
2. **收缩契约**：保护后仍 $\rho<1$（`protected_slow_still_contracting`），不动点收敛（§3.7.1）与 PSCO 关联扫描（§3.7.3）全部继承。
3. **反塌缩**：快维自反馈修正衰减但不恒零（`feedback_correction_decays`），慢维保护防时间不变摘要被收缩湮灭（`slow_retention_lifted`）——双向反塌缩。
4. **GPU 友善**：保护 = 逐元素对角缩放，门控 = 投影复合，均为逐元素 / 线性算子，可并入 PSCO 扫描的幺半群元（§3.7.3），无新增 kernel，`torch.compile` 自动融合。


<a id="math-L4781"></a>
<a id="sec-3.13.5"></a>
### 3.13.5 边界（诚实）

- 慢/快谱分裂阈值 $\theta$、保护强度 $a_s'$ 是超参（分析 / 设计量，未机械化）；Lean 已证的是其**代数核心**：留存抬升（`slow_retention_lifted`）、差距拉大（`slow_fast_gap_widened`）、修正衰减（`feedback_correction_decays`）、慢子空间零扰动（`feedback_spares_slow`）。
- 投影 $\Pi_s/\Pi_f$ 的「正交分解」只用假设 $\forall z,\ \Pi_f(\Pi_s z)=0$ 表达（`feedback_spares_slow`），未要求具体正交基——保持抽象、与任意实现解耦。
- 融合是**单 Z 骨架上的谱正则 + 门控**，**不是**引入显式多层（避开 §3.11 独立层参数陷阱），也**不是**丢弃快特征（快维仍存在并承载短期状态，只由自反馈修正、由 ρ压缩在 token 层有损）。

---


<a id="math-L4789"></a>
<a id="sec-3.14"></a>
## 3.14 ZHierarchy：全 Z 逐维软门控（机制二的推广）

> **问题**：§3.13 的机制二用**二值**投影 $\Pi_f$ 门控（快维权重 1、慢维权重 0）。能否推广到**所有 Z 维度**——每一维独立拥有自己的门控权重 $p_i\in[0,1]$（软门控），即「全 Z 逐维分层」？其优缺点、GPU 友善性、以及与现行架构其它数学原理是否有冲突？本节给出数学形式，命名 **ZHierarchy**，并已 Lean 机械化（含谱夹层相容性检查，§3.14.6）。


<a id="math-L4793"></a>
<a id="sec-3.14.1"></a>
### 3.14.1 数学形式：对角门控 diag(p)

把 §3.13 的二值门控 $F=C\circ\Pi_f$ 推广为**对角门控** $G=\operatorname{diag}(p)$：

$$(G z)_i \;=\; p_i\, z_i,\qquad p_i\in[0,1]$$

反馈算子 $F=C\circ G$。$p_i=0$ 表示维度 $i$ 被完全保护（慢特征，反馈零扰动）；$p_i=1$ 表示全修正（快特征）；$0<p_i<1$ 连续调节。二值门控是 $p_i\in\{0,1\}$ 的特例。

这同时把 §3.11 的「离散多时间尺度」与 §3.13 的「慢/快二分」统一为**逐维连续谱**：每个维度 $i$ 是独立的一层，拥有自己的 $($特征值 $a_i$, 门控权重 $p_i)$。


<a id="math-L4803"></a>
<a id="sec-3.14.2"></a>
### 3.14.2 GPU 友善（已 Lean 机械化）

1. **逐点独立（embarrassingly parallel）**：`diagGate_pointwise` 证第 $i$ 维输出只依赖第 $i$ 维输入——各维度缩放无跨维数据依赖、无归约，可完全并行，逐元素 kernel 被 `torch.compile` 融合。
2. **门控可合并**：`diagGate_comp` 证 $\operatorname{diag}(p)\circ\operatorname{diag}(q)=\operatorname{diag}(p\cdot q)$——多个门控合并为单次逐元素缩放，并入 §3.7.3 PSCO 关联扫描的幺半群元时不破坏结合律（`comp_assoc`）、不新增扫描趟次，零额外开销。
3. **仍收缩**：`soft_gate_preserves_contraction` 证 $0\le a<1$、$0\le p\le1$ ⟹ $pa\in[0,1)$——全 Z 分层后仍 $\rho<1$，不动点收敛与 PSCO 扫描全部继承。


<a id="math-L4809"></a>
<a id="sec-3.14.3"></a>
### 3.14.3 逐维性质（已 Lean 机械化）

- **逐维放过（推广 `feedback_spares_slow`）**：`diagGate_zero_dim` 证 $p_i=0\Rightarrow(Gz)_i=0$——慢维被完全保护。
- **逐维单调（反馈影响连续调节）**：`diagGate_mono` 证 $p_i\le q_i$、$0\le z_i$ ⟹ $(G_p z)_i\le(G_q z)_i$——门控权重越大反馈影响越大，$p_i$ 是「放过 $\leftrightarrow$ 全修正」的连续旋钮。


<a id="math-L4814"></a>
<a id="sec-3.14.4"></a>
### 3.14.4 优缺点

**优点**：

1. **消除硬阈值**：§3.13 的慢/快二分依赖阈值 $\theta$，逐维软门控消除这一任意性，保留谱夹层全部信息。
2. **连续可微、可学习**：$p_i\in[0,1]$ 连续，可端到端学习 / 正则（二值 $\Pi_f$ 不可微）。
3. **全谱控制**：每个维度独立 $($留存 $a_i$, 反馈 $p_i)$，统一 §3.11 与 §3.13。
4. **GPU 友善**：见 §3.14.2。

**缺点**：

1. **$n$ 个超参**（每维 $p_i$），需学习门控或正则，优化 / 过拟合负担高于二值的单阈值 $\theta$。
2. **留存与反馈是两个旋钮**：软门控只控「反馈强度」，不直接抬升「留存」（留存由 $a_i$ 决定，需配 §3.13 机制一 `slow_retention_lifted`）。
3. **慢维反馈泄漏风险**：$p_i$ 未正确正则时，慢维 $p_i\not\to0$，长期不变特征会被反馈扰动——二值 $\Pi_f$ 的硬零更稳健。
4. **对角线假设**：$G=\operatorname{diag}(p)$ 要求 $M$ 可对角化（谱域理想化）；真实 $M$ 非对角时需先谱分解或子空间投影，增加实现复杂度。


<a id="math-L4830"></a>
<a id="sec-3.14.5"></a>
### 3.14.5 边界（诚实）

- Lean 已证的是对角门控的**代数与有序核心**（逐点独立、可合并、逐维放过 / 单调、保收缩）；$p_i$ 的取值、阈值、学习方式为超参（未机械化）。
- $G=\operatorname{diag}(p)$ 在函数空间 $\iota\to K$ 上定义（逐维天然并行）；对抽象 $V$ 需先谱分解（§3.13.5 已注）。


<a id="math-L4835"></a>
<a id="sec-3.14.6"></a>
### 3.14.6 与现行架构其它数学原理的冲突检查（已 Lean 机械化）

ZHierarchy 与 math.md 现行各契约逐条核对：

**无冲突**：

1. **$Z$ 连续、单一、不量化**（§2.6）：$G=\operatorname{diag}(p)$ 是线性缩放，连续、不量化——不违反「有损只在 token 层」契约。
2. **收缩 $\rho<1$**（§3.7.1）：`soft_gate_preserves_contraction` 证 $pa\in[0,1)$——全 Z 分层仍收缩，不动点收敛（Banach）继承。
3. **仿射幺半群结合律 / PSCO 并行扫描**（§3.7.3）：`diagGate_comp` 证门控可合并为单次逐元素缩放，`comp_assoc` 保持——扫描正确性不受影响。
4. **反塌缩**（§2.9/§2.10/§3.10）：快维 $p_i=1$ 保留反馈修正、慢维 $p_i=0$ 由 $M$ 驱动留存——门控只控制反馈、不删减 $M$ 的作用，故不塌缩任何维度的状态演化。
5. **隐式时间**（§3.12）：$p_i$ 时间无关（静态），$G$ 不干扰升幂卷积闭式 $M^t Z^{(0)}+\sum_{i<t}M^{t-1-i}x_i$。

**一个必须满足的条件（冲突点，已证充要条件）**：

- **谱夹层下界 $\delta<\tilde a_i$**（§3.7.3）：`gate_preserves_lower_bound` 证 $0<\delta\le a$ 时 $\delta<pa\iff\delta/a<p$。即**若把门控作用到转移 $M$ 上**（把特征值 $a$ 缩为 $pa$），要保持下界必须 $p>\delta/a$（因 $a\ge\delta$ 故 $\delta/a\le1$，是真实约束）。**ZHierarchy 的设计是门控只作用于反馈**（不缩放 $M$ 的特征值），故下界不受触碰；上界 `gate_preserves_upper_bound` 证 $0\le a<u$、$p\le1$ ⟹ $pa<u$（$u=1-\gamma$），始终成立。

**一个范围假设（非定理，诚实标注）**：

- **对角线假设**：$G=\operatorname{diag}(p)$ 的「逐维」只在 $M$ 可对角化时良定义。核心框架的 PSCO（§3.7.3）对抽象 $V$ 成立（不要求对角化）；ZHierarchy 引入「可对角化」这一更强假设，是唯一超出核心框架的前提，需在实现时先谱分解或子空间投影（§3.13.5 已注）。

---


<a id="math-L4857"></a>
<a id="sec-3.15"></a>
## 3.15 离散算子：Z 空间的算子支持离散变换吗

**问题。** §2.6 与 AGENTS 硬约束规定 $Z$ 是**连续**空间，且「有损只在 token 层，$Z$ 内不引入语义量化瓶颈」。但世界中的抽象概念（范畴、规则、模式切换、离散决策）未必都是连续算子变换——有时需要「离散算子」。本节回答：在本框架下，$Z$ 上的算子族是否允许离散变换？结论是：**允许，但「离散」只能落在算子的控制 / 选择结构上，不能落在 $Z$ 的值空间上**。形式化见 [lean-math/LeanMath/Reasoning/DiscreteOperator.lean](file:///home/simon-ma/JEPA/lean-math/LeanMath/Reasoning/DiscreteOperator.lean)（`lake build` 通过，无 `sorry`/`axiom`）。


<a id="math-L4861"></a>
<a id="sec-3.15.1"></a>
### 3.15.1 先消歧：「离散算子」是三种不同的东西

「离散算子」一词掩盖了三个数学对象，它们与框架两条硬约束（$Z$ 连续、不引入语义量化瓶颈）的兼容性完全不同：

| 种类 | 数学形式 | 像空间 | 是否瓶颈 | 是否连续 | 框架兼容性 |
|---|---|---|---|---|---|
| Kind 1：瓶颈离散 | $f:Z\to Z$，$\operatorname{im}f$ 有限（量化到有限码本） | 有限集 | **是** | 否（无限 $Z$ 上必非单射） | **禁止** |
| Kind 2：结构离散 / 模式开关 | $\psi(z)=\psi_{c(z)}(z)$，$c:Z\to\iota$（$\iota$ 有限）选分支 | 连续（各分支 $Z\to Z$） | 否（胞内单射） | 否（决策边界跳变） | **允许** |
| Kind 3：软离散松弛 | $z\mapsto\sum_{i\in s} w_i(z)\,\psi_i(z)$，$w_i\ge0,\ \sum w_i=1$ | 连续 | 否 | **是**（有限和保连续） | **允许**（可训练 / 收缩体制） |


<a id="math-L4881"></a>
<a id="sec-3.15.3"></a>
### 3.15.3 Kind 2 = 模式开关：离散在控制，连续在值

定义**模式开关算子**：选择子 $c:Z\to\iota$ 决定走哪个连续分支 $\psi_i:Z\to Z$，

$$\psi(z)=\psi_{c(z)}(z). \tag{32}$$

$\iota$ 有限时即「有限离散模式」。它在决策边界 $\{z:c(z)\text{ 跳变}\}$ 处不连续，但满足三条关键性质，因此与框架契约兼容：

**(1) 不量化 $Z$（无瓶颈）。** 每个分支 $\psi_i:Z\to Z$ 单射时，同一选模式胞内不碰撞：

> **定理 C**（`Reasoning/DiscreteOperator.lean` : `injective_on_cells`）：若各分支单射，则
> $$c(z_1)=c(z_2)\ \wedge\ \psi(z_1)=\psi(z_2)\ \Longrightarrow\ z_1=z_2.$$
> 对比定理 A：瓶颈算子在全 $Z$ 上任意碰撞；开关算子只在不同胞之间可能碰撞（那是「不同模式被映射到同一状态」，是语义合并而非信息丢失），**胞内保持可逆** ⇒ 不引入量化瓶颈。

**(2) 构成 $\Omega$ 的子幺半群（复合封闭）。** 两个开关的复合仍是开关，索引取乘积类型 $\iota_1\times\iota_2$（胞被细分）：

> **定理 B**（`Reasoning/DiscreteOperator.lean` : `comp_apply` / `comp_finite` / `idOp_finite`）：有限模式开关在复合下封闭、含恒等元——它们构成 §3.9 式 (30) 算子幺半群 $\Omega$ 的一个**子幺半群**，与 `Reasoning/Semigroup.lean`（算子半群）、`Reasoning/Affine.lean`（PSCO 仿射幺半群）的封闭性结论一致。

**(3) 具体见证：`hardSwitch`。** 构造一个最简单的 Kind 2 算子（`hardSwitch : ℝ → ℝ`，$x\mapsto x+1$ 若 $x\ge0$ 否则 $x-1$），Lean 证明：
- 像为 $(-\infty,-1)\cup[1,\infty)$，**无限** ⇒ `¬ IsFiniteImage hardSwitch`（**不是** Kind 1 瓶颈）；
- 在 $0$ 处**不连续**（取负序列 $-1/(n+2)\to0^-$，像趋于 $-1\neq1=hardSwitch(0)$）。

它证明：**离散算子不必量化 $Z$**——不连续可以，只要像不坍到有限集。


<a id="math-L4905"></a>
<a id="sec-3.15.4"></a>
### 3.15.4 Kind 3 = 软离散松弛：安全上匝道

把硬选择替换为软权重 $w_i(z)\ge0,\ \sum_i w_i(z)=1$（softmax / sigmoid 路由）：

$$z\ \longmapsto\ \sum_{i\in s} w_i(z)\cdot\psi_i(z). \tag{33}$$

> **定理 D**（`Reasoning/DiscreteOperator.lean` : `soft_mixture_continuous`）：有限个连续映射的加权和仍连续，故 Kind 3 是连续算子；是否可微还取决于权重和分支的可微性。**各分支收缩并不自动保证状态依赖权重的混合仍收缩**：$w_i(z)$ 随 $z$ 变化会额外产生路由差项。只有固定权重，或另给权重 Lipschitz 常数、分支输出有界等条件，才能估计混合算子的 Lipschitz 常数。温度 $T\to0$ 恢复硬开关也需“唯一最大 logit”等条件；并列时极限取决于具体路由规则。

这是工程上的「连续化上匝道」：可先利用连续路由训练，但“处于可收缩体制、具有唯一不动点”必须对具体路由另行证明，不能仅由 Kind 3 的连续性推出；推理硬化后也不再继承全局收缩保证。


<a id="math-L4923"></a>
<a id="sec-3.15.6"></a>
### 3.15.6 契约核对（对照 AGENTS 规则与 math.md 既有前提）

逐条核对本框架硬约束：

1. **$Z$ 保持连续、不引入语义量化瓶颈**（§2.6 / AGENTS）：Kind 1 因有限像而违反（定理 A），被禁；Kind 2/3 的值空间仍是连续 $Z$。但“像不坍到有限集”只由具体 witness 或分支单射支持，并非所有软混合的一般定理；连续凸组合也可能把某些输入压到单点。故只能说在胞内单射/非有限像等已证情形下不引入有限码本瓶颈。
2. **有损只在 token 层**：token 离散损失 $g:Z\to\mathcal V^L$（命题 1）作用在**输出 token 层**；本节讨论的是 $Z$ 内部算子 $Z\to Z$。Kind 2/3 不触碰 token 层契约，Kind 1 则是把 token 层的有损性错误地搬回 $Z$ 内部——这正是它被禁的原因。
3. **反塌缩**（§2.9/§2.10/§3.10）：分支单射 ⇒ 胞内不碰撞（定理 C）；模式分离保证不同 $c$ 选择的状态演化不被强行等同。软松弛是逐点凸组合，但连续性和凸性本身不排除常数输出或分布塌缩；是否保持非塌缩需另证。
4. **算子幺半群 $\Omega$ 复合封闭**（§3.9 式 30）：开关复合仍是开关（定理 B），构成子幺半群；软混合是有限和，与连续仿射族相容。**不违反**。
5. **收缩 / 不动点收敛**（§3.7.1 $\rho<1$，§3.10）：Kind 3 保持连续，但连续性不蕴含收缩；状态依赖软路由需额外 Lipschitz 条件。Kind 2 硬开关破坏全局 Lipschitz（定理 E），只在胞不变、胞完备等条件下有胞内存在性定理。这是**已知边界**，非契约破坏——§3.9 的 $L_2$ 收缩子族本就只覆盖连续收缩算子，硬开关属于 $L_3$ 一般算子的扩展。


<a id="math-L4933"></a>
<a id="sec-3.15.7"></a>
### 3.15.7 结论

$Z$ 空间的算子**支持离散变换**，前提是把「离散」理解为**算子的控制 / 路由结构**（选哪个连续分支、走哪条路径），而非**$Z$ 值空间的量化**：

- 量化 $Z$ 到有限码本（Kind 1）= 在 $Z$ 内引入语义量化瓶颈，被硬约束精确禁止（定理 A，命题 1 的算子内推广）；
- 模式开关（Kind 2）：不连续、但像连续、胞内单射、复合成子幺半群（定理 B/C），是合法扩展；
- 软松弛（Kind 3）：有限加权和保连续（定理 D），可训练；收缩性需对具体路由另证；
- 硬开关破坏全局收缩（定理 E），只在胞前向不变且胞完备等条件下继承胞内不动点存在性——这是诚实边界。

这与 §3.9 算子谱系一致：$\Omega$ 本就定义为 $Z\to Z$ 的自映射幺半群，模式开关是其（可能不连续的）子族，软松弛可能落在收缩子族内，但不是仅由“连续凸组合”自动成立。离散 token 损失仍只发生在 token 层（命题 1），不回溯进 $Z$。

---


<a id="math-L4946"></a>
<a id="sec-3.16"></a>
## 3.16 液态时间常数：把 LNN 连续时间动力学注入 Z 隐式时间轴的瞬态段

> **【状态】** 仅数学推导 + Lean 形式化验证（[`lean-math/LeanMath/Reasoning/LiquidTransient.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/Reasoning/LiquidTransient.lean)），**未落地到模型代码**。落地需先过本门禁再实现；本节只回答「是否可行」。


<a id="math-L4950"></a>
<a id="sec-3.16.1"></a>
### 3.16.1 动机与问题

LNN / CfC 的连续时间动力学由 LTC ODE 描述：

$$\dot h = -\frac{1}{\tau}\big(h - g(h, x)\big), \qquad \tau > 0.$$

其离散化（指数欧拉 / 精确半离散）给出逐时变系数的仿射递推：

$$Z^{(t+1)} = Z^{(t)} + \lambda_t \odot \big(f(Z^{(t)}, x_t) - Z^{(t)}\big) = \alpha_t \cdot Z^{(t)} + \beta_t,$$

其中液态保留因子 $\lambda_t = 1 - e^{-\Delta t/\tau_t}$、收缩系数 $\alpha_t = 1 - \lambda_t = e^{-\Delta t/\tau_t}$，偏移 $\beta_t = \lambda_t f(Z^{(t)}, x_t)$。

§3.12 的 Z 隐式时间轴是「**恒定** $M$ + 变输入 $x_t$」：$Z^{(t)} = M^t Z^{(0)} + \sum_{i<t} M^{t-1-i} x_i$，依赖 $M$ 恒定才能用算子幂与几何级数闭式（`TemporalHierarchy.fast_decay` 等明确要求恒定 $a$）。液态时间常数把它推广为「**变算子** $M_t$ + 变输入 $b_t$」——每步收缩系数从恒定 $a_h$ 换成逐时 $\alpha_t$（而 $\lambda_t=1-\alpha_t$ 是新信息/残差分支的保留因子）。

**核心问题**（用户提出）：变系数下，谱夹层对**保留因子** $\lambda_t$ 或**收缩系数** $\alpha_t=1-\lambda_t$ 每步成立时，是否仍足以保证 (a) 收敛 + (b) 反塌缩？必须先统一这两个变量：Lean 的命题 2/3 对 $\alpha_t$ 给出上、下界，不能把同一区间同时套到 $\lambda_t$ 上。


<a id="math-L4966"></a>
<a id="sec-3.16.2"></a>
### 3.16.2 连续 → 离散桥接：离散化自动落在 $(0,1)$

**命题 0（离散化界）**：$\Delta t > 0,\ \tau > 0 \Rightarrow \lambda = 1 - e^{-\Delta t/\tau} \in (0, 1)$，等价地 $\alpha = e^{-\Delta t/\tau} \in (0, 1)$。

即 LTC ODE 离散化后每步系数**天然**落在 $(0,1)$：下界 $\lambda > 0 \iff \alpha < 1$（保收敛）、上界 $\lambda < 1 \iff \alpha > 0$（防单步塌缩）。工程上再用 sigmoid 把 $\lambda$ 夹到 $[\gamma, 1-\delta]$ 取得**一致常数**（命题 2 / 3 所需）。这是「液态动力学不破坏谱夹层」的桥接，无需额外假设。

Lean：`liquidFactor_in_unit_interval` / `contractionCoeff_in_unit_interval`。


<a id="math-L4974"></a>
<a id="sec-3.16.3"></a>
### 3.16.3 变系数递推闭式（推广 §3.12）

**命题 1（变系数闭式）**：对任意序列 $M_t : V \to V$（线性）、$b_t \in V$，递推 $Z^{(t+1)} = M_t Z^{(t)} + b_t$ 的闭式为

$$Z^{(t)} = \Big(\prod_{i<t} M_i\Big)\, Z^{(0)} + \sum_{i<t}\Big(\prod_{j=i+1}^{t-1} M_j\Big)\, b_i,$$

其中空积 $= \mathrm{id}$（前缀有序积，最新在左）。

这是 §3.12 `iterateSeq_eq_closedForm` 的**严格推广**：当 $M_t \equiv M$ 恒定时，前缀积退化为 $M^t$、卷积和退化为 $\sum_{i<t} M^{t-1-i} b_i$，即原定理（`varying_reduces_to_constant` 证明此退化，无重复证明）。

**推论（扫描合法性）**：当 $\lambda_t$ 只依赖输入 $x_t$（**状态独立**）时，$(M_t, b_t)$ 是已知序列 ⇒ §3.7.3 仿射幺半群 `Aff` 的前缀扫描仍适用，$O(\log T)$ 并行深度保持。**状态依赖**的 $\lambda_t(Z^{(t)})$ 使 $M_t$ 依赖前步输出，破坏此性质（见 §3.16.6 死胡同）。

Lean：`iterateVary_eq_closedForm` / `varying_reduces_to_constant`。


<a id="math-L4988"></a>
<a id="sec-3.16.4"></a>
### 3.16.4 逐点上界 ⇒ 前缀积 → 0（收敛方向 ✅）

**命题 2（逐点上界保收敛）**：若每步 $0 \le \alpha_t \le c < 1$（谱夹层上界 $\alpha_t \le 1-\gamma$ 逐点成立，取一致常数 $c = 1-\gamma$），则齐次转移的前缀积

$$\prod_{i<t} \alpha_i \longrightarrow 0 \quad (t \to \infty).$$

关键：**无需 $\alpha_t$ 恒定**——一致上界 $\alpha_t\le c<1$ 足以使**齐次转移**的前缀积趋于 0。若用谱夹层参数表示，应写 $\alpha_t\in(\delta_a,1-\gamma_a)$（或直接 $\alpha_t\le1-\gamma_a$），不能写 $\lambda_t\in(\delta,1-\gamma)$ 后直接得到 $\alpha_t\le1-\gamma$。对含时变偏移 $\beta_t$ 的完整仿射轨迹，还需额外的有界性/求和条件才能讨论收敛；一般时变算子也没有单一不动点。

Lean：`product_tendsto_zero_of_pointwise_upper_bound`。


<a id="math-L4998"></a>
<a id="sec-3.16.5"></a>
### 3.16.5 逐点下界 ⇒ 单步单射（反塌缩方向 ✅）

**命题 3（逐点下界保单步单射）**：对对角 / 逐元素液态单步映射 $(\mathrm{liquidStep}\,\alpha\,\beta\,z)_i = \alpha_i z_i + \beta_i$，若 $\forall i,\ \alpha_i \ge \delta > 0$（谱夹层下界逐点成立），则该步映射**单射**：不同输入 $z_1 \ne z_2$ 在一步内不会被映到同一点。

这是 `make_contractive_a` 下界 $\delta$（防 $a \to 0$ 一步把所有 $Z$ 拉到 $b$）的逐时版本。逐点 $\delta > 0$ 已足够，无需恒定 $\alpha$。正面回答反塌缩（防单步塌缩）方向。

Lean：`liquidStep_injective_of_nonzero` / `nonzero_of_lower_bound`。


<a id="math-L5016"></a>
<a id="sec-3.16.7"></a>
### 3.16.7 非线性 Lipschitz 界（残差 MLP 情形）

瞬态段若带 `residual_mlp`，$f$ 是非线性的。用 Lipschitz 框架：

**命题 4（液态映射 Lipschitz 常数）**：设 $f$ 是 $\mathrm{LipschitzWith}\ L_f$、$\lambda \in [0, 1]$，则

$$F(z) = (1-\lambda)\,z + \lambda\,f(z)$$

是 $\mathrm{LipschitzWith}\big((1-\lambda) + \lambda L_f\big)$。

- 线性骨架（$f$ 为常值偏移，$L_f = 0$）：常数 $= 1-\lambda < 1$（$\lambda > 0$），与命题 2 上界一致；
- 残差 MLP 情形：需 $f$ 自身收缩（$L_f < 1$，如谱归一化）才严格收缩。

**命题 4b（严格收缩）**：$\lambda > 0$ 且 $L_f < 1 \Rightarrow (1-\lambda) + \lambda L_f < 1$。故 $m$ 步瞬态段复合仍严格收缩，可安全馈入恒定 $M$ 的渐近段扫描。

Lean：`liquid_map_lipschitz` / `liquid_map_strictly_contracting`。


<a id="math-L5033"></a>
<a id="sec-3.16.8"></a>
### 3.16.8 混合架构良定：液态瞬态段 ∘ 恒定 $M$ 渐近段仍收缩

**命题 5（混合复合）**：液态瞬态段 $T$（Lipschitz $K_t < 1$）后接恒定 $M$ 渐近段 $A$（Lipschitz $K_a < 1$），复合 $A \circ T$ 仍是严格收缩（常数 $K_t K_a < 1$）⇒ 整个 `PsiLayer` 的不动点收敛由两段各自继承。

这直接实例化 `Contractive.contraction_comp_contracting`，说明把液态动力学**局限在瞬态段**不破坏 §3.7.3 渐近段的 PSCO 扫描与收敛契约。

Lean：`transient_asymptotic_composition`。


<a id="math-L5041"></a>
<a id="sec-3.16.9"></a>
### 3.16.9 契约核对（对照 AGENTS 规则与 math.md 既有前提）

1. **$Z$ 保持连续、不引入语义量化瓶颈**（§2.6 / AGENTS）：液态递推是 $Z \to Z$ 的连续仿射 / Lipschitz 映射（命题 0 / 4），值域始终是连续 $Z$，无量化。✅ 不违反。
2. **反塌缩**（§2.9 / §2.10 / §3.10 / §3.15）：逐点下界 $\delta > 0$ ⇒ 单步单射（命题 3），不同输入不被一步映到同一点；谱夹层机制与 §3.14 `gate_preserves_lower_bound` 同构。✅ 不违反。
3. **算子幺半群 $\Omega$ 复合封闭**（§3.9 式 30）：输入依赖液态系数 $(M_t, b_t)$ 是 `Aff` 元素，前缀扫描复合封闭（§3.7.3）；状态依赖情形不属于可扫描子族（§3.16.6）。✅ 不违反（在合法子族内）。
4. **收缩 / 不动点收敛**（§3.7.1 $\rho < 1$，§3.7.3，§3.10）：逐点上界 $c < 1$ ⇒ 前缀积 → 0（命题 2）；液态瞬态段 + 渐近段复合仍收缩（命题 5）。✅ 不违反。
5. **GPU 友善 / 三档伸缩**：液态因子 $\lambda_t$ 是逐元素 sigmoid，与 `psco.make_contractive_a` 同路径（逐元素 op，无新 kernel）；输入依赖时仍走 PSCO Hillis-Steele 扫描（FlashAttention 级并行）；仅瞬态段（默认 2 步）串行，是常数开销。三档共用同一实现，无 GPU-only 依赖。✅ 满足。


<a id="math-L5049"></a>
<a id="sec-3.16.10"></a>
### 3.16.10 结论与可行边界

**结论（限定版）**：液态时间常数可作为 `PsiLayer` **瞬态段**的候选结构。对收缩系数 $\alpha_t$，一致上界 $\alpha_t\le c<1$ 保证齐次前缀积趋于 0，逐点下界 $\alpha_t\ge\delta_a>0$ 保证单步单射；若改用保留因子 $\lambda_t=1-\alpha_t$，对应条件应写成 $\gamma_a\le\lambda_t\le1-\delta_a$，不能混用同一区间。完整输入驱动仿射轨迹的收敛未由命题 2 证明；液态瞬态段与恒定 $M$ 渐近段的复合收缩则要求液态段本身满足 Lipschitz 常数 $K_t<1$。这是 §3.12 恒定-$M$ 闭式在**已知时变系数序列**下的推广（命题 1），不是任意状态依赖系统的并行扫描或收敛保证。落地形态：$\lambda_t$ 取**输入依赖但状态独立**（扫描兼容），局限在瞬态段。

<a id="math-L5061"></a>
<a id="sec-4"></a>
## 4. 阶段三 · 解码：表征空间 → 多模态输出

> **【实现状态】** §4.1 的 Flow Matching（线性插值 OT 路径、速度场回归、时间嵌入、Euler 采样、软投影 retraction §4.1.7、条件流 §4.1.8）与 §4.2 的解码已在当前实现落地并接入默认训练/采样（`cfg.flow_enabled` / `flow_cond_enabled` / `psi_enabled` 默认 `True`，见 [losses.py](file:///home/simon-ma/JEPA/training/losses.py) `forward_losses` 与 [inference/run.py](file:///home/simon-ma/JEPA/inference/run.py) `euler_sample + make_projection`）。**尚未落地的是 §3.9 式 29 的「生成 = D(Ψ(Z))」路径**：算子 Ψ 的不动点 $z^*=\Psi(Z)$ 目前只在潜空间损失（readout/var/stop/consist，§3.7）中使用，从不送入解码器——解码器只接收原始编码 $Z$（重建）与跨模态 $Z$（硬对齐），不接收 $\Psi(Z)$（生成）。故「算子 → 不动点 → 解码」的生成链路尚未接通；解码/生成路径的选型（自回归、MaskGIT、离散 diffusion 或 Flow）对「如何把 $z^*$ 渲染回 token」仍开放。


<a id="math-L5109"></a>
<a id="sec-4.1.5"></a>
#### 4.1.5 曲率与直线性：CoT 潜流的最短路径

把 CoT 的潜态轨迹 $Z^{(0)}\to\cdots\to Z^{(N)}$ 看成一条潜流。**「曲线救国」说的是潜空间轨迹的弯曲，不是 token 数**：中间 $Z^{(i)}$ 全落在 $Z^{(0)}$ 到 $Z^{(N)}$ 的直线段上，token 再多潜流也是直的；绕出去再回来，token 再少也有曲率。

**数学刻画。** 轨迹 $z(t)$ 是测地线当且仅当零加速度：$\ddot z_t=0\iff z_t=(1-t)z_0+t z_1\iff v=\text{const}$。曲率 $\kappa$ 度量速度**方向**的改变；「曲线救国」即 $\ddot z_t\ne 0$、方向不断漂移。

**训练阶段：把速度场矫正成直线。** 三个手段：

1. **直线插值 + 独立耦合（§4.1.1 默认，Rectified Flow）**：训练目标本就取直线插值、回归恒定速度 $z_1-z_0$，从定义上把「直线」设为靶子；
2. **矫正流（Rectified Flow / ReFlow）**：迭代「拟合→沿拟合流重采样→再拟合」，每轮把路径拉直一点、运输成本单调降到 OT 下限——这是「把曲线救国的 CoT 逐轮拉直」的算法原型；
3. **直线性正则**：显式惩罚曲率 $\mathcal L_{\text{straight}}=\mathbb E_t\|\ddot z_t\|^2$，等价于惩罚偏离直线 $z_t-((1-t)z_0+t z_1)$。

绕路的中间步骤是「有曲率的训练信号」，训练目标是让 $\Psi_h$ 学会忽略绕路、直取答案；曲率是「冗余推理」的可微度量。

**推理阶段：少步/单步到位。** 直线流速度恒定 → 1 步 Euler 就落到答案（§4.1.4 的 $N$ 可蒸馏到 1–4 步）；弯曲流必须多步积分、每步沿弯走还可能离题。对 CoT 的推论：直线潜流意味着推理时可**不走完中间 token，直接 $\Psi^{(N)}$（或 $v_\psi$ 一步）跳到 $Z^{(N)}$**，中间 $g(Z^{(i)})$ 从「必要步骤」降级为「可选出口」（可解释性税）——与 §3.7 的「token 化是可选出口」一致。

**与不动点、$h$ 的统一。** 改分量方向沿轨迹恒定 = 测地线（最短流）；方向漂移 = 曲率（曲线救国）；改分量衰减到零 = 到达不动点（答案）。于是一句话：**训练 = 把 $h_{\text{change}}$ 的方向矫正到恒定（零曲率）；推理 = 沿这条恒向测地线一步走到 $h_{\text{change}}=0$ 的不动点。**

**把 Loop Transformer 的算子路径拉直：Rectified Flow 的 reflow。** §3.7.1 里 Loop Transformer 的循环 $Z^{(k+1)}=F_\theta(Z^{(k)};x)$ 定义了一条离散弯曲轨迹 $Z^{(0)}\to\cdots\to Z^{(L)}=Z^*$。把这条轨迹拉直正是 **Rectified Flow**（Liu et al., ICLR 2023）的 reflow 操作——取 (起点, 终点) 配对 $(Z^{(0)},Z^{(L)})$，训练速度场匹配 OT 直线的恒定速度：

$$\mathcal L_{\text{reflow}} = \mathbb E\left[\int_0^1\Big\|v_\theta(z_t,t) - \big(Z^{(L)} - Z^{(0)}\big)\Big\|^2\,dt\right],\qquad z_t = (1-t)Z^{(0)} + t\,Z^{(L)}. \tag{32}$$

沿 $v_\theta$ 积分得到的新轨迹 $z^{(1)}_t$ 比原循环轨迹更直；**reflow 可迭代**——用新轨迹端点再配对、再拟合，第 $k$ 轮的运输代价单调不增：

$$\mathbb E\int_0^1\big\|\dot z_t^{(k+1)}\big\|^2\,dt \;\le\; \mathbb E\int_0^1\big\|\dot z_t^{(k)}\big\|^2\,dt, \tag{33}$$

极限是 OT 直线（$\ddot z_t=0$、速度恒定），步数从 $L$ 折叠到 $O(1)$。这正是把 §3.7.1 的"循环 $L$ 步到不动点"折叠成"单步流到 $Z^*$"。但**代价**：直线把中间态推出文本纤维 $\mathcal{Z}_{\text{text}}$，$g(z_t)$ 是 argmax 硬凑出的无意义 token；曲线（CoT）贴着纤维走、每个 $g(Z^{(i)})$ 可表达。于是"拉直"是**曲率预算**旋钮——改分量主导 → 多轮 reflow → 零曲率、少步、不可解释（折叠）；读分量主导 → 保留曲率 + 纤维锚定正则 $\mathcal L_{\text{audit}}=\|Z^{(i)}-E(g(Z^{(i)}))\|^2$ 把中间态拉回纤维 → 多步、可解释（CoT）。reflow 次数是连续刻度，与本节的 $\mathcal L_{\text{straight}}$ 互补。

**Loop Transformer 与 DEQ 在隐式微分上的具体差异。** 二者都是"共享权重 / 不动点"架构，但反传不同，差异可精确写成一个 Neumann 级数。设 $J=\frac{\partial F_\theta}{\partial Z}\big|_{Z^*}$：

| 维度 | Loop Transformer（BPTT） | DEQ（隐式微分） |
|---|---|---|
| 前向 | 显式展开固定 $L$ 步（未必收敛） | 迭代到不动点 $Z^*$（收敛） |
| 反传 | BPTT 展开 $L$ 步，梯度沿共享权重求和 | 隐式函数定理，解伴随线性不动点 |
| 中间态 | 存 $O(L)$ 个激活 | 只存 $Z^*$，$O(1)$ 内存 |
| 关键量 | $\sum_{k=0}^{L-1}J^k$（截断） | $(I-J)^{-1}$（完整逆） |
| 收敛条件 | 防梯度消失 / 爆炸（深度 $L$） | $\rho(J)<1$（收缩） |

BPTT 走 $L$ 步的梯度是 Neumann 级数 $I+J+J^2+\cdots$ 的**截断**，DEQ 的 $(I-J)^{-1}$ 是它的**收敛极限**（忽略转置细节，转置形式见式 25）：

$$\nabla_\theta\mathcal L\Big|_{\text{BPTT},\,L} = \sum_{k=0}^{L-1} \frac{\partial\mathcal L}{\partial Z}\,J^k\,\frac{\partial F}{\partial\theta},\qquad
\nabla_\theta\mathcal L\Big|_{\text{DEQ}} = \frac{\partial\mathcal L}{\partial Z}\,(I-J)^{-1}\,\frac{\partial F}{\partial\theta}. \tag{34}$$

当 $\rho(J)<1$ 时后者是前者的 $L\to\infty$ 极限。对应到本框架：**有限步 CoT（$N$ 步）= Loop Transformer = 截断 Neumann 级数（有偏但可解释）；"结论 = 不动点" + DEQ = 完整逆（无偏但折叠）**。二者在 §3.7.1 的式 25 统一——式 25 的 $(I-\partial\Psi_h/\partial Z)^{-1}$ 正是把 §3.7 的 $N$ 步 rollout 求和推广到收敛极限。注意这层类比只在 $h$ 固定（$h_{\text{change}}\to0$）时严格成立，跨步演化的 $\Psi_{h^{(i)}}$ 不满足单算子 Neumann 级数。

**直线 → 测地线：非欧修正。** 本节"直线 / 零曲率"默认了 $\mathcal M$ 平坦且测地凸。按 §2.1.1，$\mathcal M$ 泛型弯曲，故"最短流"应重述为"$\mathcal M$ 上的测地流"，"零曲率"应指**零内在曲率**（沿切丛 $T\mathcal M$ 平行移动的方向恒定），而非零外在加速度 $\ddot z=0$；reflow 应重述为**测地整流**（geodesic rectification），极限是 OT 测地线而非欧氏直线。欧氏 reflow 只在局部（小测地球 / 低曲率）是一阶近似，全局会离开 $\mathcal M$。这条修正同时解释了 §3.7 的"曲线救国"：CoT 的中间步骤之所以"绕"，正是因为它贴着弯曲的 $\mathcal M$（可解码 / 可解释的流形）走，测地线在环境空间里看就是弯的。


<a id="math-L5156"></a>
<a id="sec-4.1.6"></a>
#### 4.1.6 黎曼流匹配（Riemannian Flow Matching）备选：数学意义与 GPU 友好性

§4.1.2 的速度场回归目标 $z_1-z_0$ 是**欧氏直线速度**。但 §2.1.1 已证明 $\mathcal M$ 泛型弯曲，欧氏直线段 $[z_0,z_1]$ 会离开 $\mathcal M$（off-manifold，中途 $c(t)=\max_v p_\theta(v\mid z_t)$ 塌陷）。欧氏 FM 因此回归了一条**在可解码流形上不可行**的路径。

**数学意义。** 严谨推广是把 OT 直线换成流形测地线（§2.1.1 推论）：

$$z_t = \exp_{z_0}\!\big(t\cdot\log_{z_0}(z_1)\big),\qquad v_\psi \in T\mathcal M,$$

速度场活在切丛 $T\mathcal M$ 上，回归目标是测地速度（Chen & Lipman, ICLR 2024）。意义有三：

1. **生成路径始终在 $\mathcal M$ 上**：中间态 $z_t$ 全程可解码、$c(t)$ 平稳，生成质量高——欧氏直线则中途穿过 off-manifold 区；
2. **与 §4.1.5 自洽**：「最短流」应重述为测地流、「零曲率」指零内在曲率（切丛平行移动方向恒定），reflow 极限是 OT 测地线而非欧氏直线（§4.1.5 末段已点出此修正）；
3. **度量统一**：若 §2.2.6 的潜预测损失升级为拉回度量 $\mathbf G$，Flow 速度场回归也应同步用 $\mathbf G$——两处度量统一，避免「预测用黎曼、生成用欧氏」的新矛盾。

**GPU 友好性。** RFM 的代价集中在 $\exp_z$ / $\log_z$（指数/对数映射）的计算：

| 项 | 欧氏 FM（当前） | Riemannian FM |
|---|---|---|
| 回归目标 | $z_1-z_0$，$O(1)$ 逐元素 | 需解测地线 ODE $\ddot\gamma+\Gamma(\dot\gamma,\dot\gamma)=0$ |
| 采样 $z_t$ | 线性插值，$O(1)$ | $\exp_{z_0}(t\log_{z_0}z_1)$，数值积分 |
| 训练并行 | batch 全并行、零串行 | 每对 $(z_0,z_1)$ 独立解测地线，batch 内可并行向量化，但每条测地线是 $K$ 步串行积分 |
| 推理串行深度 | $O(N)$（Euler 步，与 $L$ 解耦） | $O(N\cdot K)$（每步 Euler 外再套测地积分） |

**关键瓶颈**：我们的 $\mathcal M$ 是**隐式定义**的（$\mathbf G=J_D^\top J_D$，无闭式 $\exp/\log$），每一步都要数值求解测地线方程，串行深度从 $O(N)$ 恶化到 $O(NK)$，且 $\mathbf G$ 随解码器漂移使测地线不稳定。因此 RFM **数学上更正确、GPU 上明显更贵**，仅在 $d$ 很小（如冒烟 $d=64$）或流形有闭式 $\exp/\log$（球面/双曲等）时才划算。当前建议：保持欧氏 FM，把 RFM 列为「当 off-manifold 生成退化（中途 $c(t)$ 塌陷）被实测观察到时」的备选，不强制切换。


<a id="math-L5238"></a>
<a id="sec-4.1.8"></a>
#### 4.1.8 反向合成（自举）：用模型自身轨迹 + 硬反馈过滤生成训练数据

§4.1.5 的 reflow 需要「弯曲轨迹的 (起点, 终点) 配对」，而真实中间态（CoT）数据稀缺（见 §5 硬/软反馈：自然语言 CoT 是软反馈，无客观判据）。模型成型后可以**自己合成**这些轨迹，再经硬反馈过滤，构成自举回路：

**verify 接口（数学定义）。** 设输出空间 $\Omega$（解码产物 $T=g(Z)$ 的取值域）。硬反馈的客观判定器是一个与模型 $\theta$ 无关的**全函数决策过程**
$$\mathrm{verify}:\Omega\to\{0,1\},\qquad \mathrm{verify}(o)=1\iff o\in C,$$
其中 $C\subseteq\Omega$ 是客观定义的「正确集」：

- 形式语言：$\mathrm{verify}(\text{proof})=1$ 当且仅当证明项通过内核类型检查（Lean/mathlib）；
- 程序：$\mathrm{verify}(\text{prog})=1$ 当且仅当执行满足规格（全部测试通过）；
- 物理观测：$\mathrm{verify}(\text{state})=1$ 当且仅当状态与测量一致。

它区别于 §5 的软反馈 $e_{\text{soft}}=\hat Z-E(g(\hat Z))$：软反馈是「自洽性」（$E\circ g\approx\mathrm{id}$），verify 是「正确性」（$o\in C$），二者正交（§5 命题 10）。分级形式 $\mathrm{verify}:\Omega\to[0,1]$（如通过测试比例）作偏分奖励，二元是极限。

**四步自举回路。**

1. **轨迹自举**：用 $\Psi_h$ 迭代（或 §3.7.2 的 ToT/MCTS 搜索）从起点滚出中间态 $Z^{(0)}\to Z^{(1)}\to\cdots\to Z^{(N)}$，$Z^{(i+1)}=\Psi_{h^{(i)}}(Z^{(i)})$。
2. **硬反馈过滤（拒绝采样）**：只保留终点可验证正确的轨迹
   $$q\big(Z^{(1:N)}\mid Z^{(0)}\big) = \frac{p_\theta\big(Z^{(1:N)}\mid Z^{(0)}\big)\,\mathrm{verify}\!\big(g(Z^{(N)})\big)}{\mathcal Z(Z^{(0)})},\qquad \mathcal Z(Z^{(0)})=\mathbb E_{p_\theta}\big[\mathrm{verify}(g(Z^{(N)}))\big],$$
   其中 $\mathcal Z(Z^{(0)})$ 是「该起点可解率」（成功概率）。
3. **reflow 蒸馏**（§4.1.5 式 32）：用自生成配对 $(Z^{(0)},Z^{(N)})$ 拉直轨迹，$\mathcal L_{\text{reflow}}=\mathbb E\int_0^1\|v_\psi(z_t,t)-(Z^{(N)}-Z^{(0)})\|^2 dt$。
4. **迭代不动点**（式 33）：运输代价单调不增，极限为 OT 测地线。

**正确性 / 经济性二分量。** verify 是「正确性」分量的硬锚；reflow 的「最短流 / 码率」是「经济性」分量的锚。二者正交（§5 末的二维 reward）：仅正确性会导致模型学「绕远但正确」的路径，仅经济性会导致「直但错」——自举必须同时保留两个过滤条件。

**冷启动节奏。** 成型前无法自举：先真实自监督语料（§2.2）练出初版 → 少量硬反馈数据（LeanDojo 证明态、程序执行态等）冷启动推理轨迹 → 进入上述自举放大。这解决了「中间态数据稀缺」：模型自己造，verify 只当裁判。


<a id="math-L5350"></a>
<a id="sec-4.3"></a>
### 4.3 GPU 并行实现：离散瓶颈与条件后验

命题 1–4 说明"为什么"需要离散瓶颈与模糊后验；本节讨论"怎么算"。判据不是 FLOPs，而是**串行深度**——一次推理从输入到输出必须顺序执行的步数。它决定 GPU 的并行利用率。

两个算子：

- 前向压缩：$p_\theta(T\mid Z)$，把连续潜变量采样成离散 token；
- 反向回溯：$p_\phi(Z\mid T)$，由文本恢复潜变量的**分布**，其后验熵就是"文字背后事件的模糊性"。

训练端两者都无序列依赖（随机 $t$ / 随机 mask 均可并行）；差异在推理端。

**(a) 串行深度对比。**

| 方法 | 训练串行依赖 | 推理串行深度 | 大模型案例 | 方向 |
|---|---|---|---|---|
| 条件 Flow / 扩散 | 无（每样本独立采 $t$） | $O(N)$，与 $L$ 解耦，可蒸馏到 1–4 步 | SD3、Flux.1、Sora、π0、AlphaFold 3、Cosmos | 离散→连续分布 |
| 离散扩散 / MaskGIT | 无（随机 mask） | $O(T_{\text{refine}})$，位置维并行 | MaskGIT、Muse、LLaDA、Gemini Diffusion | 离散→离散 |
| VQ/RVQ + 自回归 | 无（teacher forcing） | $O(L)$，随序列线性增长 | DALL·E 1、Parti、MusicGen、VALL-E | 连续→离散 |
| VQ + MaskGIT | 无 | $O(T_{\text{refine}})$，位置并行 | Muse | 连续→离散 |
| MDN / CVAE | 无 | $O(1)$ | 多为中小规模 | 离散→连续分布 |
| Normalizing Flow | 无 | $O(1)$（层间串行） | Glow 等，非前沿 | 离散→连续分布 |

关键差异：自回归的串行深度随 $L$ 线性增长；flow 的串行深度是步数 $N$，**与序列长度无关**，且每步都是 $B\times L\times d$ 的稠密并行。$L$ 较大时这是数量级的差别。

**(b) 前向：三种可并行的量化。**

**FSQ**（无码本，最省显存）逐维取整并用直通估计梯度；$L_i$ 需为奇数，码字关于 0 对称：

$$\hat z_i=\frac{\mathrm{round}\!\big(\tfrac{L_i-1}{2}\tanh(z_i)\big)}{(L_i-1)/2},\qquad
\hat z_i\leftarrow \tanh(z_i)+\mathrm{sg}\big(\hat z_i-\tanh(z_i)\big). \tag{37}$$

码本大小为 $\prod_i L_i$，计算是纯逐元素，没有 $K$ 维距离矩阵。

**VQ / RVQ**（固定码本，码率可控；码本经 EMA 更新，而非梯度）：

$$k^{\star}=\arg\min_k\|z-e_k\|_2^2,\qquad
\mathcal L_{\mathrm{VQ}}=\gamma\,\big\|z-\mathrm{sg}[e_{k^{\star}}]\big\|^2, \tag{38}$$

其中距离矩阵可用 $d_{bk}=\|z_b\|^2+\|e_k\|^2-2z_be_k^\top$ 一次矩阵乘得到，码本向量用 EMA 追踪分配到该码字的编码器输出。RVQ 再把残差逐级量化：

$$\hat z=\sum_{m=1}^{M}e^{(m)}_{k_m},\qquad
r^{(m+1)}=r^{(m)}-e^{(m)}_{k_m},\qquad
k_m=\arg\min_k\|r^{(m)}-e^{(m)}_k\|^2, \tag{39}$$

$M$ 级之间少量串行、级内全并行。

**随机量化信道**（把"采样"写成概率）：

$$p_\theta(k\mid z)=\mathrm{softmax}_k\!\left(-\frac{\|z-e_k\|^2}{2\tau^2}\right). \tag{40}$$

$\tau$ 越小越接近确定性量化、率越高；$\tau$ 越大越模糊、率越低。它就是式 (10) 中"码率预算 ↔ 失真地板"的可调旋钮。

**(c) 反向：条件 Flow 作为摊销后验。**

把 §4.1 的 Flow Matching 条件从上下文 $c$ 换成文本 $T$，即得 $p_\phi(Z\mid T)$ 的摊销采样器：

$$\mathcal L_{\mathrm{CFM}}=\mathbb E_{t,Z_0,Z_1,T}\Big\|v_\phi\big((1-t)Z_0+tZ_1,\,t\mid T\big)-(Z_1-Z_0)\Big\|^2, \tag{41}$$

推理用 Euler 积分

$$Z^{(k+1)}=Z^{(k)}+\tfrac{1}{N}\,v_\phi\big(Z^{(k)},\tfrac{k}{N}\mid T\big),\qquad k=0,\dots,N-1. \tag{42}$$

训练时 $t$ 逐样本独立采样，没有时间步展开；推理串行深度是 $N$，与 $L$ 无关。蒸馏（一致性模型 / LCM / DMD）可把 $N$ 压到 1–4。

"模糊回溯"的度量：并行采 $M$ 条轨迹，用后验离散度作为 $H(Z\mid T)$ 的经验代理，

$$\widehat{\mathrm{Var}}(Z\mid T)=\frac{1}{M}\sum_{m=1}^{M}\big\|Z^{(m)}-\bar Z\big\|^2,\qquad
\bar Z=\frac{1}{M}\sum_{m=1}^{M}Z^{(m)}. \tag{43}$$

$M$ 个样本落在同一 batch，GPU 并行；$\widehat{\mathrm{Var}}$ 越大，说明该文本对应的潜变量越模糊。

**(d) 离散侧也要并行时。**

若不想让文本 token 本身自回归生成，用 MaskGIT / 离散扩散：每步对所有位置并行预测，按置信度保留前 $k$ 个，串行深度 $O(T_{\text{refine}})$，与 $L$ 解耦。它与 (34)–(37) 的离散码本配合，构成"压缩 + 并行解码"。

**(e) 大模型证据与取舍。**

- **条件 Flow / 扩散**：SD3、Flux.1（rectified flow，连续 VAE 潜变量 + 文本交叉注意力）；Sora、Wan、HunyuanVideo、Cosmos（视频 DiT）；π0（语言+视觉条件、flow matching 动作分布）；AlphaFold 3（连续坐标扩散）；Matcha-TTS（条件 flow matching）。这是"文本条件 → 连续模糊分布"最成熟的路线。
- **VQ/RVQ**：DALL·E 1（dVAE + 自回归）、Parti（ViT-VQGAN + 自回归）、EnCodec / MusicGen / VALL-E（RVQ 音频）。压缩端并行，但自回归解码端串行——并行性来自量化，不来自自回归。
- **MaskGIT / 离散扩散**：Muse、LLaDA、Gemini Diffusion。位置并行，但文本质量仍在追赶自回归。
- **MDN / Normalizing Flow**：串行深度最小，但前沿大模型案例少，多峰与质量不如 flow/扩散。


<a id="math-L5432"></a>
<a id="sec-4.4"></a>
### 4.4 噪声作为熵源：为什么后验采样必须从噪声出发

式 (41)–(42) 的采样器把 $z_0\sim\mathcal N(0,I)$ "去噪"成潜变量，但噪声的真实角色不是"被去除的脏东西"，而是**熵源**——它为条件后验 $p(Z\mid T)$ 提供宽度。下面把这一点写成与源码对齐的数学事实。

**(a) 点回归的熵坍缩。** 命题 1 断言 $H(Z\mid T)>0$，即给定 $T$ 后 $Z$ 仍是连续分布。若把采样器退化为确定性点回归 $\hat Z=\mathbb E[Z\mid T]$（式 (7) 的 MMSE 最优），它诱导的是点质量 $q(Z\mid T)=\delta(Z-\mathbb E[Z\mid T])$，微分熵为

$$h(q)=-\infty .$$

点质量无法表达后验的宽度——它只报告"最可能的一个点"，把"文字背后有多种可能"整件事抹掉。而 $H(Z\mid T)$（连续版本 $h(Z\mid T)$）要度量的正是这个宽度。

**(b) 噪声是采样器随机性的唯一来源。** 推理起点是 `torch.randn`，即 $z_0\sim\mathcal N(0,I)$；训练端同样以 `torch.randn_like(target)` 注入噪声。采样器 $\Phi_1$ 是 Flow ODE 在 $t\in[0,1]$ 上的积分映射，给定 $T$ 后 $\hat Z=\Phi_1(z_0)$ 的全部随机性来自 $z_0$。连续流可逆，由微分熵的变量替换公式

$$h(\hat Z\mid T)=h(z_0)+\mathbb E_{z_0}\Big[\log\Big|\det\tfrac{\partial\Phi_1(z_0)}{\partial z_0}\Big|\Big]. \tag{44}$$

噪声熵 $h(z_0)$ 是底数，雅可比行列式是流对体积收缩/膨胀的修正。标准高斯每维微分熵 $\tfrac12\log_2(2\pi e)\approx 2.047$ bit，故

$$h(z_0)=\frac{Ld}{2}\log_2(2\pi e). \tag{45}$$

**(c) 噪声熵在收缩流下是输出熵的上界。** 严格成立的是式 (44)；"上界"成立与否完全取决于流 $\Phi_1$ 的雅可比行列式 $\det J$ 的符号。本节把它作为一个**假设（收缩流假设）**：$\Phi_1$ 在数据支撑上体积不膨胀，即 $\mathbb E[\log|\det J|]\le 0$。⚠️ 该假设**不能**由 variance_loss（式 (36)，[losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `variance_loss`）推出——后者约束的是**编码器输出分布各维的边际标准差** $\sigma_j\gtrsim 1$，而 $\det J$ 是**采样器** $\Phi_1$ 的体积变化率，二者是不同对象的性质、无蕴含关系。收缩流假设是「数据支撑上近似体积守恒」的经验性前提，需实测或另加正则保证，而非自动成立。在该假设下代入式 (44) 得

$$h(\hat Z\mid T)\;\le\; h(z_0)=\frac{Ld}{2}\log_2(2\pi e). \tag{46}$$

这就是"噪声作为熵源"的精确含义：**在收缩流（$\mathbb E[\log|\det J|]\le0$，典型情形）下，采样器输出分布的熵不会超过注入噪声的熵（体积守恒时取等号）**。要覆盖后验宽度，噪声必须供给足够熵：

$$h(z_0)\;\gtrsim\; h(Z\mid T). \tag{47}$$

以冒烟尺度 tiny（$L=16$、$d=64$）计，$h(z_0)\approx 16\times 64\times 2.047\approx 2096$ bit，比文本码率上界 $H(T)\le L\log_2|\mathcal V|$（式 (2)）高出约一个数量级以上——噪声端的熵预算远大于文本端，与"文字高压缩、潜空间高冗余"的直觉一致。该比例 $\approx d\cdot 2.047/\log_2|\mathcal V|$ 与 $L$ 无关，各规模下的完整演算见 §2.8。

**(d) 与离散熵的衔接。** 式 (4)–(6) 用网格量化 $Z_\delta$ 定义的是离散熵 $H(Z_\delta\mid T)$；本节 $h(Z\mid T)$ 是连续微分熵。二者由式 (4) 的条件版本联系：

$$H(Z_\delta\mid T)\approx h(Z\mid T)+Ld\,\log_2\tfrac{1}{\delta},$$

固定分辨率 $\delta$ 后只差一个与 $T$ 无关的常数。注意式 (43) 的经验离散度 $\widehat{\mathrm{Var}}(Z\mid T)=\tfrac1M\sum_m\|Z^{(m)}-\bar Z\|^2$ 度量的是**同一文本 $T$ 采样 $M$ 条生成轨迹的跨样本方差**，即连续条件宽度 $h(Z\mid T)$；它**不是** [losses.py](file:///home/simon-ma/JEPA/training/losses.py) 的 `variance_loss`（后者是 `z.reshape(-1,d).std(dim=0)`，度量 batch×位置维度上各维的**边际**标准差、防维度塌缩，对应 $h(Z)$ 的各维宽度）。二者对象不同：式 (43) 测"这段文字背后潜变量有多散"（需对同一 $T$ 重复采样），`variance_loss` 测"不同样本的潜变量各维是否塌缩"，与"文字本身多少 bit"是两回事。

**(e) 熵源 ≠ 被去噪的噪声。** 式 (44)–(47) 表明 $\mathcal N(0,I)$ 的熵最终转化为后验 $\hat Z$ 的宽度，代表"文字说不清的那部分"（$h(Z\mid T)$）。它**不是**压缩时注入、等着被去噪还原的细节：压缩端 $g$ 是确定性的（$H(T\mid Z)=0$，式 A2，argmax 解码见 [decoder.py](file:///home/simon-ma/JEPA/model/decoder.py) 的 `TextDecoder`），随机性全部来自生成端 $z_0$。这与 §4.2(c) 的"确定性编码器下 ELBO 不成立"是同一类辨析——不能把采样器的随机性误读成编码端的噪声。

综合：

> 条件 Flow Matching 在本节判据下最优：训练无串行依赖，推理串行深度 $O(N)$ 与序列长度 $L$ 解耦，且有 SD3 / Flux / Sora / π0 等大规模背书。它正是命题 3 中 $p_\phi(Z\mid T)$ 的实现；其采样离散度 (40) 就是命题 1 中 $H(Z\mid T)$ 的可测代理。前向若要学习型离散瓶颈，配 FSQ / RVQ；若要文本侧也并行，配 MaskGIT。


<a id="math-L5472"></a>
<a id="sec-4.5"></a>
### 4.5 关系 vs 通路的计算复杂度分离

把「通路映射」与「数据内部关系」分开是有意的：二者在复杂度与并行度上完全不同，混在一起会妨碍各自优化。

**通路映射是逐位置独立的 $O(L)$ 操作。** FSQ（式 37 逐维量化）、马赛克 $\phi$（§2.7 逐块平均）都只看单个位置/块，位置间无耦合，是 $L$ 个独立运算，串行深度 $O(1)$，天然 GPU 并行。注意解码器 $g$ 的读出头虽是逐位置线性打分，但其前有 self-attention 做位置混合，属于下面的关系类 $O(L^2)$，不再是纯通路投影。

**数据内部关系由 self-attention 承载，是 $O(L^2)$ 的成对交互。** 编码器 $E_\theta$ 用 attention 让 $z_i$ 聚合整条序列上下文，token $i$ 与 $j$ 的关系被折叠进 $z_i,z_j$ 的坐标值（分布式表征），而非一条显式边。$Z=(z_1,\dots,z_L)$ 的联合结构 $p(Z)$ 承载关系；JEPA 掩码预测 $\hat z=P_\phi(c)$ 显式学习 $p(z_{\text{masked}}\mid z_{\text{visible}})$，即位置间依赖。

**因此关系是 $O(L^2)$ 瓶颈，通路是 $O(L)$ 廉价投影。** 注意力矩阵是 $L\times L$ 成对计算（计算与显存的主开销），量化与解码读出头是 $L$ 个独立投影，而解码器的位置混合 self-attention 属于关系类。分离二者后各自可独立优化：通路可稀疏化/低精度，attention 可线性化（FlashAttention、线性注意力、Mamba 等）。这正是本节串行深度讨论的根源——关系建模的成本集中在 attention 层，而非通路层。

**有损性正是「关系被丢弃」。** $T=g(Z)$ 逐位置量化只保留符号，位置间关系信息进入纤维 $\mathcal F_t$（式 6），构成 $H(Z\mid T)>0$ 的一部分。生成时关系不是从数据直接搬来，而是 $v_\psi$ 的 attention 每步动态"注入"：起点 $z_0\sim\mathcal N(0,I)$ 各维独立（无关系），经 self-attention 逐步编织成有结构的 $z_1$。


<a id="math-L5484"></a>
<a id="sec-4.6"></a>
### 4.6 一致性约束：后验采样不漂出纤维（plan P1）

§4.3(c) 式 41 的 $p_\phi(Z\mid T)$ 只做了 CFM 回归，未约束"采样出的 $\hat Z$ 重新量化回去等于 $T$"。数学上，$p_\phi(Z\mid T)$ 应支撑在纤维 $\mathcal F_T=g^{-1}(T)$ 上，否则回溯会漂出 $T$ 对应的潜空间区域。

**一致性项。** 给后验采样加约束

$$\mathcal L_{\text{consist}} = \mathbb E_{Z_0,T}\Big[\mathrm{CE}\big(g(\Phi_1(Z_0)),\, T\big)\Big], \tag{48}$$

其中 $\Phi_1$ 是 Flow ODE 的积分映射（式 42），$Z_0\sim\mathcal N(0,I)$。它强制 $\hat Z=\Phi_1(Z_0)$ 经 $g$ 量化回去等于 $T$，即 $\hat Z\in\mathcal F_T$；soft 版本可用 $-\log p_\theta(T\mid\hat Z)$ 替代 $\mathrm{CE}$。

**数学依据。** 这是超分/还原领域最成熟的经验——下采样再上采样必须回到观测（consistency）。在本框架里它把式 41 的边际 CFM 收紧为**纤维条件**的 CFM：不是学任意 $p(Z\mid T)$，而是学支撑在 $\mathcal F_T$ 上的 $p(Z\mid T)$。缺一致性时，模型可能学会"平均掉纤维内变异"的 $p(Z\mid T)$，其样本 $\hat Z$ 量化后不等于 $T$，违背 $p(T\mid Z)$ 的确定性（A2）。

---


<a id="math-L5498"></a>
<a id="sec-5"></a>
## 5. 阶段四 · 自反馈修正：闭环校正

前三个阶段（编码 §2 → 对齐与推理 §3 → 解码 §4）是一条**开环前向**链路：输入进、输出出，中间没有把产物回灌验证的环节。但解码产物是否可信、算子 $\Psi$ 是否真的模拟了世界，只有把输出重新读回表征空间、与推理预测比对才能发现。这就是第四阶段——**自反馈修正**。

**观测与创新。** 生成端产出 $\hat Z = \Phi_1(Z_0)$（式 42）与 $T = g(\hat Z)$；自反馈把它重新压回表征空间得到观测

$$\tilde Z = E(T), \qquad e = \hat Z - \tilde Z . \tag{49}$$

$e$ 是**创新**——推理表征与可观测表征之间的失配。若 $H(Z\mid T)>0$，只能推出条件分布中仍有不确定性；在离散有限模型下可推出**存在**某个 $z$ 不能被解码器唯一还原（Lean 的碰撞/失配存在性定理）。它不保证当前这一个 $\hat Z$ 必为失配点，也不自动给出“几乎处处非零”；若要后者，需额外的概率测度、支撑集以及 $E\circ g$ 的不动点集零测等前提。故准确说法是：**文本有损提供了非零自洽性失配的可能性/存在性，具体样本上的创新仍可能为零**。

**硬反馈与软反馈。** 上式把解码产物 $T=g(\hat Z)$ 重编码当作「观测」，但须区分两种性质不同的创新：

- **软反馈（自洽性，文无第一）**：$\tilde Z=E(g(\hat Z))$ 是模型**自己解码再重编码**的镜像，不是独立观测。$e_{\text{soft}}=\hat Z-\tilde Z$ 只衡量编解码可逆性 $E\circ g\approx\mathrm{id}$，不衡量世界描述的正确性——一个完全错误但「自洽」的世界模型（$E,g$ 互相还原、却都错）也能让 $e_{\text{soft}}\to 0$。文字无客观对错，故该信号只能校正「可还原性」，不能校正「正确性」。
- **硬反馈（正确性，武无第二）**：§3.6 式 23 的 $e_{\text{hard}}=E(o_{t+1})-\hat Z^-$，观测 $o$ 来自**真实世界下一帧**（图像/视频/触觉/传感器），有客观物理规则不变量作评价体系。预测错 → 下一步观测打脸 → $e_{\text{hard}}$ 非零；命题 8 的「创新白噪声 ⟺ 模型充分」诊断也只在硬反馈下才有客观意义。

因此「创新驱动校正」须按通道区分：物理通道走硬反馈（$e_{\text{hard}}$，正确性），文字通道只能走软反馈（$e_{\text{soft}}$，自洽性）。正确性锚只能来自硬反馈；文字通道贡献的是语义结构与可还原性约束（§4.6 一致性），不贡献正确性判定。

**两类修正。** 同一创新驱动两个层次的校正：

- **状态修正（在线）**：$\hat Z^+ = \hat Z - K e$，$K$ 为增益。这是 §3.6 闭环观测器 $\hat Z_{t+1} = \Psi(\hat Z_t,\omega_t) + K e_t$ 从「推理内部」提升到「系统级」——把解码产物当作一次观测，对预测做卡尔曼式校正。
- **参数修正（训练）**：把 $\|e\|^2$ 与一致性项 $\mathcal L_{\text{consist}}$（式 48）回灌 $\Psi, E, D_\eta$。§4.6 的一致性约束由此从「解码阶段的训练损失」升级为「系统级自反馈信号」。

**与前后阶段的关系。** 编码（§2）定义 $Z$ 与 $E$，推理（§3）提供算子 $\Psi$ 与观测器 $K$，解码（§4）产出可回灌的观测 $T$；自反馈修正（本节）把这四者的误差闭环。它不新增模态通道、不引入新参数家族，只是复用 $E, \Psi, K$ 并把它们接成反馈回路。

> **命题 10（软反馈信号的离散存在性核心，2026-12-04 收紧）**：若有限源集到码本的映射存在碰撞，`non_injective_implies_feedback_nonzero` 证明**存在** $\hat Z=a$ 使 $e_{\text{soft}}\ne0$。它**不**证明几乎处处非零、每个输入非零或“当且仅当通道无损才可能枯竭”；当前样本仍可能落在 $E\circ g$ 的不动点上。$H(Z\mid T)>0$ 的连续版本也未形式化。概念上仍须区分：$e_{\text{soft}}\to0$ 只表示 $E\circ g$ 近似可逆/自洽，不保证 $Z$ 正确描述世界；正确性锚只能来自硬反馈。

---


<a id="math-L5526"></a>
<a id="sec-6"></a>
## 6. 落到本模型的可检验推论与实验

由第 2、4、5 节可直接导出：

| 推论 | 实验 | 预期 |
|---|---|---|
| $H(T) \le L\log_2|\mathcal{V}|$（式 2） | 采样生成文本，用 held-out n-gram 或独立 LM 估计 $\hat H(T)$ | $\hat H(T) < L\log_2|\mathcal{V}|$（数值随规模，见 §2.8）；生成样本近确定性，经验熵会偏低，需交叉估计 |
| 失真地板 $D_T \ge D^{\star}$（式 10） | 把生成文本 $T$ 重新编码 $\hat Z = E_\theta(T)$，与真实 $Z$ 比较 | $\mathbb{E}\|Z-\hat Z\|^2$ 显著大于 0；须与随机 token 基线对比，不能只看余弦相似度 |
| 率失真曲线（式 11–12） | 改变词表粒度（字符 → 子词 → 词）重训，画 $(\hat H(T),\, \hat D_T)$ | 文本工作点落在"低码率、高失真"区域，$D$ 随 $|\mathcal{V}|$ 减小而上升 |
| 语义选择性（式 15） | 用跨模态 / 下游探针定义 $Y$，比较 $I(T;Y)$ 与 $H(Z\mid T)$ | 语义码率占比高；细节损失集中在低语义方向，需用探针方向而非裸 $d$ 维度 |

---


<a id="math-L5559"></a>
<a id="sec-8"></a>
## 8. 附录 · 跨模态 ρ 融合：从「模态内私有丢/留」到「跨模态联合选材」（可行性分析，规划级）

> **【实现状态 · 未实装 / 基础已移除】** 本附录为规划级可行性分析（本就不改代码）；其依赖的 §2.6 基础压缩子系统已从代码移除，故当前无任何实现可落地。分析保留为归档。

> 本节回应一个具体的扩展设想：在机器人等多模态冗余显著的任务里，§2.6 的 `ρ → 丢/留` 判据能否从「模态内私有」升级为「跨模态联合」，进而把 `ρ → 丢/留 → x̃ → E(共享主干)` 整条链跨模态合并、从多个模态里挑信息掉入 $Z$，从而缩减模型规模。本节只做**数学可行性分析，不改代码**；命题为**分析命题（未形式化）**，区别于 §1.0 的 Lean 已证结论。落地前须过 §8.8 的前提核对与 §8.9 的判据。


<a id="math-L5565"></a>
<a id="sec-8.1"></a>
### 8.1 问题重述与 §2.6 的既有结论

§2.6 末尾给出当前多模态架构（原文图）：

```
触觉 x ─► M_触觉(私有) ─► ρ ─► 丢/留 ─► x̃ ─► E(共享主干) ─┐
视觉 x ─► M_视觉(私有) ─► ρ ─► 丢/留 ─► x̃ ─► E(共享主干) ─┼─► Z(跨模态共享潜空间)
文本 x ─► M_文本(私有) ─► ρ ─► 丢/留 ─► x̃ ─► E(共享主干) ─┘
```

并下了结论：**「$M$ 模态内私有，跨模态统一留给 $Z$」**——$\rho=\|v-Mk\|^2$ 只判「观测冗余」（同一模态内已被记忆吸收的信息），「语义冗余」（图像与文本说同一件事）应靠 §3.2 对齐损失在 $Z$ 层挤掉，不该提前到 token 层，理由是「不同模态的 token 语义空间不同、不可直接比，共享 $M$ 会容量争抢 + 灾难性遗忘」。

本附录讨论的正是这条结论的**反方向**：当跨模态冗余足够强（机器人场景），能否让 $\rho$ 也跨模态判定，从而在 $E$ 之前就把冗余信息跨模态裁掉。先把命题拆成两个可分别判定的子命题：

1. **(决策可跨模态)** $\rho$（及丢/留）能否以「其他模态 + 本模态记忆」为条件做判定？（§8.4 在额外 $(Y,\tilde x)$ 条件独立下只能证非严格条件 MI 不等式；实际裁剪长度/性能占优未证）
2. **(存储/前端可合并)** $M$ 与物理前端 $M_m$ 能否随之合并成一个共享模块？（§8.5 不可简单合并，token 空间不同）


<a id="math-L5582"></a>
<a id="sec-8.2"></a>
### 8.2 信息论根基：共同原因 $W$ 与条件独立

跨模态冗余能被「识破」的前提是存在共同原因。设世界状态 $W$，各模态是其有噪观测：

$$X_m = f_m(W) + \eta_m,\qquad m=1,\dots,K, \tag{50}$$

其中 $\eta_m$ 为模态噪声。由 $W$ 为公共父节点，各模态**给定 $W$ 条件独立**：

$$X_m \perp\!\!\!\perp X_{m'} \mid W,\qquad \forall m\ne m'. \tag{51}$$

(51) 是本节一切结论的地基：它保证「跨模态冗余」有明确的信息论对象——凡是被 $W$ 决定、且被至少两个模态同时携带的那部分信息，就是冗余，可被安全识别并裁剪。


<a id="math-L5594"></a>
<a id="sec-8.3"></a>
### 8.3 冗余 vs 互补：PID 分解与「机器人先验」

跨模态信息并非全是冗余，也非全是互补。用部分信息分解（PID, Williams & Beer 2010，参考文献 15）把总互信息三分：

$$I(X_{1:K}; W) = I_{\cap} + I_{\mathrm{uniq}} + I_{\mathrm{syn}}, \tag{52}$$

- $I_{\cap}$（冗余）：至少两个模态各自携带、可互相替代的公共信息——**跨模态 $\rho$ 可裁的对象**；
- $I_{\mathrm{uniq}}$（独占）：仅一个模态携带的信息——必须保留；
- $I_{\mathrm{syn}}$（协同）：只在「多模态联合」时才显现的信息——必须联合保留。

§3.3 互补压缩（式 19–20）强调的是 $I_{\mathrm{uniq}}+I_{\mathrm{syn}}$ 那部分（图像补文字丢的空间、文字补图像丢的时间语义）；本附录强调的是 $I_{\cap}$ 那部分。**二者不矛盾，是同一分解的两个分量**——互补性驱动「必须多模态」，冗余性驱动「可以跨模态裁剪」。

「机器人先验」的精确表述：设跨模态冗余占比

$$q = \frac{I_{\cap}}{I(X_{1:K}; W)} \in [0,1]. \tag{53}$$

机器人（视觉 / 本体感觉 / 触觉 / 控制指令常同时编码「末端位姿」）$q$ 大；图文 caption（文字补充图像没有的语义标签）$q$ 偏小。**跨模态 $\rho$ 的收益单调随 $q$ 增长**，$q\to1$ 时退化为「只需一个模态即可覆盖 $W$」的极限。


<a id="math-L5612"></a>
<a id="sec-8.4"></a>
### 8.4 跨模态 $\rho$ 的单调占优（可行性定理）

把 §2.6 的「可约损失 / 显著性」判据从模态内推广到跨模态。模态 $m$ 位置 $t$ 的显著性：

$$s^{\mathrm{intra}}_{m,t} = I(x_{m,t}; Y \mid \tilde x_m),\qquad
s^{\mathrm{cross}}_{m,t} = I(x_{m,t}; Y \mid \tilde x_m,\ x_{-m}), \tag{54}$$

其中 $\tilde x_m$ 是本模态已留子集、$x_{-m}$ 是其余模态观测。二者都是 §2.5 式 (14) DIB 目标「在固定容量下最大化 $I(Z;Y)$」的单 token 代理；$s^{\mathrm{intra}}$ 对应 §2.6 的 $\rho=\|v-Mk\|^2$（以本模态记忆 $M$ 为条件），$s^{\mathrm{cross}}$ 以「本模态记忆 + 全部其他模态」为条件。

> **命题 12（跨模态显著性的条件 DPI，分析命题）**：若直接假设 $X=x_{m,t}$ 与 $C=x_{-m}$ 在给定 $(Y,Z=\tilde x_m)$ 后条件独立，则有限字母表条件 DPI 给出
> $$I(x_{m,t}; Y \mid \tilde x_m,\ x_{-m}) \;\le\; I(x_{m,t}; Y \mid \tilde x_m), \tag{55}$$
> 即 $s^{\mathrm{cross}}_{m,t}\le s^{\mathrm{intra}}_{m,t}$。**式 (51) 的 $X_m\perp X_{m'}\mid W$ 本身不蕴含这个 $(Y,\tilde x_m)$ 条件独立**；还需说明 $W,Y,\tilde x_m$ 的决定关系或把该条件独立显式加入命题。故式 (51) 只能作为动机，不能称为式 (55) 的充分已证前提。
> 此外，$I_\cap>0$ 不自动推出严格不等号，更不自动推出可删 token 数或 $L_{\mathrm{kept}}$ 严格下降；这些需要具体阈值、冗余度量和裁剪规则，目前均未形式化。
> *(Lean 状态：`conditional_data_processing_with_context` 直接假设 $I(X;C\mid Y,Z)=0$ 并证得上述不等式。XOR 反例在文件注释中说明条件独立不可省，但未形式化为 witness；连续 MI 未证。)*

**规模缩减的排序推论。** 定义三条管线（保留相同 $I(Z;Y)$）：

- $P_0$（现状，§2.6）：只按 $s^{\mathrm{intra}}$ 丢/留；
- $P_1$（跨模态门控，私有 $M$ 保留）：按 $\min(s^{\mathrm{intra}}, s^{\mathrm{cross}})$ 丢/留；
- $P_2$（全合并共享 $M$）：整链合并。

只有在三类管线采用**同一硬阈值、同一评分估计且每步独立按显著性丢弃**等额外规则下，才可能讨论保留长度的单调关系；“取 $\min(s^\mathrm{intra},s^\mathrm{cross})$”也不自动保证实际丢弃集合包含于 $P_0$，因为阈值、归一化和反馈变化都会影响后续评分。因此式 (56) 只能作为**特定裁剪规则下的设计目标**，不能由条件 DPI 推出。

命题 12 只给条件互信息的非严格不等式，不保证“数学上占优”或 $L_{\mathrm{kept}}$ 严格缩短；$P_1,P_2$ 还引入新的塌缩模式（§8.6），可达到的保留互信息未必不降。


<a id="math-L5637"></a>
<a id="sec-8.5"></a>
### 8.5 关键难点 1：决策可跨模态，存储/前端不可简单合并

命题 12 只证明「$\rho$ 的**条件集**可以跨模态」，不等于「$M$ 和 $M_m$ 可以合并」。§2.6 的 token 空间不可比论据依然成立：不同模态 token 语义空间不同，直接共享 token 级记忆会容量争抢 + 灾难性遗忘。更致命的是一个**循环依赖**：

- 若 $M$ 要跨模态共享，它必须以「共同的语义空间」为 key/value；
- 而这个共同空间正是 $E$ 的产出 $Z$（或 $Z$ 的预览）；
- 于是「在 $E$ 之前用一个共享 $M$ 判冗余」就要求先有一个 mini-$E$ 把各模态投到公共空间——这与「缩减 $E$ 的规模」目标相悖。

因此「跨模态合并」的正确形态是**分而治之**，与 §2.8「薄接口 + 厚共享主干」一致：

- **跨模态门控（可共享、可小）**：一个共享的世界状态摘要 $\hat W$（如对 $Z$ 的浅层预览 / 共享注意力读出），在其上算跨模态冗余 $\rho^{\mathrm{cross}}_{m,t}=\|v_m-\hat W k_m\|^2$；
- **物理前端 $M_m$ 与私有记忆（保持私有、保持薄）**：只在各自 token 空间内做「先写后压」，负责 $\rho^{\mathrm{intra}}_m$。

这同时化解了 §2.6「语义冗余应在 $Z$ 层挤掉」与本附录「语义冗余可提前裁」的表面矛盾：**跨模态冗余确实提前裁了，但裁的判据落在共享语义空间（$\hat W$），而不是在不可比的 token 空间硬比。** §2.6 的「$M$ 私有」是保守基线，本附录的「跨模态门控」是激进扩展，二者在式 (14) 的 DIB 最优处收敛，差别只在把可压缩预算提前到 $E$ 之前兑现了多少。


<a id="math-L5652"></a>
<a id="sec-8.6"></a>
### 8.6 关键难点 2：跨模态 $\rho$ 的「模态饥饿」——新的塌缩模式

§2.6 的 ε 强制采样防的是「token 级自我强化退化」；跨模态 $\rho$ 引入一个**更粗粒度**的新塌缩模式：

- 模态 $m$ 前端的梯度 $\propto \mathbb{E}[\mathrm{keep}_{m,t}]$（被保留 token 比例）；
- 若某模态的信息总被其他模态覆盖（$s^{\mathrm{cross}}_m$ 恒小），跨模态 $\rho$ 会把它整体裁掉 → 前端梯度 $\to0$ → 该模态编码器塌缩；
- 到推理时若覆盖模态被遮挡 / 高噪，已塌缩模态无法兜底 → 出现「单点失效」。

这与 §3.2 命题 6（交叉掩码防模态坍缩）方向**相反**：交叉掩码强迫每个模态去补其他模态的缺失（把坍缩模态拽回非平凡），跨模态 $\rho$ 却奖励裁掉冗余模态（把「暂时冗余」变成「永久塌缩」）。二者必须**并用**而非互替。

**数学判据与防御。** 保持每个模态的保留比例有正下界：

$$\mathbb{E}[\mathrm{keep}_{m,t}] \ge \epsilon_m > 0,\qquad m=1,\dots,K. \tag{57}$$

(57) 是 §2.6 ε 强制采样从「token 层」到「模态层」的推广（§2.6 是 2–5% 低 $\rho$ 保留，(57) 是每模态最低保留比例），并与 §3.4 PAC 的「分层 lr / 锚定 ≠ 冻结」同源：都是给「信息暂时冗余但结构上必需」的通道留一条梯度通路。

**历史落地注记（该实现已随 ρ 子系统移除）**：当时每模态一个 `RhoCompressor` 实例（image/text 各一），(57) 的 $\epsilon_m$ 即该实例的 `rho_eps_keep_modal`；`RhoCompressor._enforce_modal_keep` 在 `keep.mean()<\epsilon_m` 时从 drop 集合随机补足到 $\epsilon_m$。与 token 级 `eps_keep`（drop 内 ε 比例强制保留）的区别：后者是「被丢 token 的 ε 抽样」，前者是「全模态保留比例的硬下界」。默认 `rho_eps_keep_modal=0`（关闭，随 `rho_compress` 一并启用），因跨模态 $\rho$ 压缩（§8）本身尚未实装、当前无模态饥饿触发条件。


<a id="math-L5670"></a>
<a id="sec-8.7"></a>
### 8.7 规模缩减到底省在哪

对照 §2.2.7 的参数量公式与三档规则，把「缩减模型规模」拆成可检验的三项：

| 缩减来源 | 量级 | 依据 | 备注 |
|---|---|---|---|
| 入 $E$ 序列长度 $L_{\mathrm{kept}}$ 下降 | 计算 | attention $O(L^2)$，$L_{\mathrm{kept}}<\sum_m L_m$ | 降低单步 FLOPs，**非参数量** |
| $E$ 可缩小而容量不减 | 参数 | $P_E\approx12\,n\,d_{\mathrm{hidden}}^2$（§2.2.7） | 输入去冗余后，同样 $I(Z;Y)$ 用更小 $d_{\mathrm{hidden}}$/n 即可达 |
| 共享跨模态门控 + 薄前端 | 参数 | §8.5 | 省 $K$ 个私有「冗余编码」的重复开销，**唯一真正合并的部件** |

结论：跨模态 $\rho$ 的**直接**收益是计算量（$L_{\mathrm{kept}}$ 下降）与「等容量下更小 $E$」；「合并 $K$ 个私有 $M$」只对**门控层**成立（§8.5），物理前端不能合并。规模三档的伸缩仍由 §2.2.7 的 $r=d_{\mathrm{hidden}}/d$ 与 $P_E$ 同构控制——跨模态 $\rho$ 不改调用约定，只在 $E$ 前多一道共享门控，纯增量、可配置开关（沿用 §2.6 `rho_compress` 的 warmup 开关思路）。


<a id="math-L5682"></a>
<a id="sec-8.8"></a>
### 8.8 前提核对（对照 math.md 既有契约）

| 契约 | 是否仍满足 | 说明 |
|---|---|---|
| $Z$ 全程连续（§2.6 接口契约） | ✅ | 丢/留发生在 token 层、$E$ 之前，$E$ 输出仍连续 $Z$ |
| 不施加语义量化瓶颈（§2.6） | ✅ | 门控是 token 级布尔掩码，非 $Z$ 量化 |
| 有损只发生在 token 层（§2.6） | ⚠️ 部分修订 | 跨模态 $\rho$ 把「语义冗余」也提前到 token 层裁，§8.5 已论证这不违反 §2.6 本意（判据在共享语义空间） |
| 反塌缩（§2.2.4 / §2.6 ε / §3.2 命题 6） | ⚠️ 历史实现，现已移除 | 式 (57) 的模态饥饿下界曾由 `rho_eps_keep_modal` 实现；当前 ρ 压缩子系统已删除，不再是现存保证 |


<a id="math-L5691"></a>
<a id="sec-8.9"></a>
### 8.9 结论与落地判据

**可行性结论**：在直接满足所需 $(Y,\tilde x_m)$ 条件独立时，条件 DPI 给出式 (55) 的非严格单调不等式；式 (51) 到该前提的桥接、严格收益和“$q$ 足够大即当且仅当缩减”均未证明。因此跨模态 $\rho$ 的规模/计算缩减仍是依赖具体裁剪规则与冗余比例的可行性假设，而非已证单调占优定理。但它引入两个新约束：**门控必须落在共享语义空间（§8.5），并须加每模态反饥饿下界（§8.6 式 57）**。这不是对 §2.6 的否定，而是把「$M$ 私有」的保守结论在冗余显著场景下放宽的**激进扩展**。

**落地判据（可检验）**：

| 判据 | 实验 | 阈值 |
|---|---|---|
| $q$ 是否够大 | 跨模态预测探针：用其余模态预测本模态 token 的互信息估计 $\hat I_{\cap}$ | $\hat q > 0.5$ 才值得上 $P_1$ |
| 冗余是否可被 $\hat W$ 捕捉 | 共享门控 $\hat W$ 下，$s^{\mathrm{cross}}$ 与 $s^{\mathrm{intra}}$ 的差 | 差显著 > 0（否则 $P_1$ 无增益） |
| 是否触发模态饥饿 | 训练中每模态 $\mathbb{E}[\mathrm{keep}_{m,t}]$ 曲线 | 任意模态跌破 $\epsilon_m$ 即回退 $P_0$ |

**落地顺序**：先 $P_1$（跨模态门控 + 私有 $M$）验证 $q$ 与增益，再评估 $P_2$（共享 $M$）——$P_2$ 的循环依赖（§8.5）未解前不要一步到位。三档伸缩：tiny/small 冒烟用 $P_0$ 验证正确性基线，中型 0.3B–7B 接真实多模态数据时评估 $P_1$ 的 $q$ 与计算收益。
