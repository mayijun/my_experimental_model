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

> **历史总览（2026-12-05 核对）：** 本节保留早期四阶段叙述，其中量化 \(Q\)、`[CLS]`、等长双向重建、独立 predictor、`CrossMaskPredictor`、pooled 软对齐和“文本经条件 Flow 解码”等内容已不是当前结构。当前事实以 [current-contract.md](current-contract.md)、[§2.2.17](active.md#sec-2.2.17) 和源码为准；阅读下文时只把四阶段划分当作概念导航，不把模块名或损失公式当作现状。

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

其中 $p_\psi$ 由 Flow 定义，$p_\theta$ 在当前实现中是 $\arg\max$ 或温度采样的读出分布；该式是概念模型，不表示条件 Flow 文本生成已经完成训练验证。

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

$$Z_m = E_m(X_m) \in \mathbb{R}^{L_m \times d},$$

并设各模态都从同一连续坐标系中的 Z 读出：

$$
I = R_I(Z_I) + \varepsilon,\qquad
V = R_V(Z_V) + \varepsilon,\qquad
T = g_T(Z_T) \in \mathcal{V}^{L_T}.
$$

其中 $I, V$ 是连续观测（图像、视频），$T$ 是离散 token 序列，$g_T$ 是文本读出头；$L_I,L_V,L_T$ 独立，跨模态条件读取由 target query 与 source token reader 完成，不要求各 $Z_m$ 等长。图像解码器 `ImageDecoder` 与文本解码器 `TextDecoder` 均已有实现，$R_V$ 等仍是概念量。§2.3–2.5 中以单一 $L$ 写出的词表上界、纤维大小和率失真公式，应对文本取 $L=L_T$；不能把图像 patch 数代入文本长度。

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


<a id="math-L909"></a>
<a id="sec-2.2.8.1.1"></a>
###### 2.2.8.1.1 B″-2 落地：fix9 单因子证据 + 去 CLS + readout 范数有界化

> **DEV / 历史实验状态**：本节的 pooled/CLS 主路径已被当前去 pooled 目标替代；其中 fix8/fix9/fix10、`jepa_attn_ab` 等实验数字只属于旧 run，不能作为当前实现或收益证据。命题仍只在各自前提下成立；若未来恢复显式 readout，必须重新接入当前损失与模块，并重新完成数学、Lean、小 batch/GPU 与实验验证。

**fix9（B″-1 单因子）在 3B 真机被证伪：根因 ① 被 ②③ 主导。** fix9 与 fix8 同 seed=42（同 batch 顺序）、其余超参完全一致，仅 `patch_embed` 去掉 bias（参数量 9926.02M vs fix8 9926.03M，差 −3072）。matched-step 对比至 step 130，所有塌缩指标在 batch 噪声内不可区分：

| 步 | 指标 | fix8 | fix9 |
|---|---|---|---|
| 20 | align_gauss / align_std / z_std | 0.9978 / 0.0098 / 0.0859 | 0.999 / 0.0098 / 0.0859 |
| 85 | align_gauss / align_std | 0.9863 / 0.0486 | 0.9871 / 0.0449 |
| 110–130 窗 | align_std / align_gauss / z_std / align_var | 0.0398 / 0.9930 / 0.0861 / 0.9624 | 0.0387 / 0.9931 / 0.0839 / 0.9632 |

monitor 在 step 48/60/83/95/107/119 持续报 `WARN_INIT_DEGENERATE`（std<0.05 且 gauss>0.99）。**结论**：B″-1 已在本地（patch mean-pool cos 0.83→−0.08）与 Lean（`bias_inflates_cosine`）层面消除根因 ①，但 3B 下根因 ②（32 层残差范数爆炸，末层 $\|h\|\approx188$）与 ③（CLS 信息饥饿）占主导，起步表征仍塌缩——与本节预测完全一致。故推进 B″-2。

**B″-2 设计（已落地 [encoder.py](file:///home/simon-ma/JEPA/model/encoder.py)，三档同构）：**

1. **去 CLS，token 均值池化读出**（消根因 ③，并使 ② 的缩放安全）：`ImageEncoder`/`TextEncoder` 移除 `cls_token` 参数；`pos_embed` 形状从 `(1, n_patches+1, hidden)`→`(1, n_patches, hidden)`（文本 `(1, max_len+1, hidden)`→`(1, max_len, hidden)`）；前向 $h=\mathrm{head}(\mathrm{encoder}(tokens+pos\_embed))$，$\mathrm{readout}=\mathrm{F.normalize}(h.\mathrm{mean}(1),\mathrm{dim}=-1)$。文本侧 `pad_id` 给定时做 pad 感知池化（排除 pad token），未给时退化为全序列均值。同一 pad 感知原则延伸到 $\bar M$ 观察：文本 token 空间（`observe("text","token")`）与 h 空间（`PsiLayer.infer_h` 的池化）均排除 pad 位、仅内容 token 进入矩估计，避免短文本大量 pad 用同一 `pad_id` 的同质表征稀释方差/协方差、制造虚假健康信号掩盖真实塌缩（与 mask_token 噪声同构）；`align`/`pooled` 空间本就由 pad 感知的 readout/pooled 提供，图像无 pad 不适用。`RhoCompressor` 的 `keep[:,0]=True` 不再是「CLS sink」而是「首 token 保底」，语义弱化但不破坏（仍防全丢退化）。
2. **残差增益缩放**（治根因 ②）：新增 `_rescale_residual(linear, scale)`（`nn.init.normal_(weight, std=scale)` + 置零 bias），作用于 `TransformerBlock` 的 `attn.out` 与 MLP 末层；`SSMBlock` 只缩放 MLP 末层（扫描分支增益已由谱夹层 $a\in(\delta,1-\gamma)$ 控制，§3.7.3）。`build_backbone` 由 depth 自动算 $\sigma=0.02/\sqrt{2\max(L,1)}$：tiny（L=2）→0.01，3b（L=32）→0.0025，越深缩得越狠，零额外算子、CPU/GPU 通用。
3. **readout L2 归一化**（两模态都做）：把进入对齐投影头 `embed` 的向量范数钉在 1，直接控制主余弦下界中的 $M$ 项（本节主引理）；`align_var`/`align_gauss`/`align_std` 统计作用于未归一化的 `model.embed(readout)$，readout 范数有界即投影输入有界。

**契约一致性核对（AGENTS.md）：**
- **$Z$ 全程连续（§2.6）**：mean-pool 是线性连续映射，`F.normalize` 在非零处光滑（初始化下 $h$ 均值非零），不引入量化瓶颈 ✅；
- **损失公式不变**：§2.2.4(d) 锚点 $\mathcal{L}_{\text{cls-readout}}$ 本就锚到冻结 $f_0$ 的**池化** token（`pool_img_anchor = img_anchor.mean(1)`，[losses.py L380](file:///home/simon-ma/JEPA/training/losses.py)），readout 改池化后两侧同构，公式不动；§3.4 软对齐对齐两个 $[B,d]$ 向量、不关心其来源，公式不动；
- **下游 $[B,d]$ 契约不变**：[jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) `embed`/`cls_readout`、[losses.py](file:///home/simon-ma/JEPA/training/losses.py) 对齐与反塌缩统计、[metrics.py](file:///home/simon-ma/JEPA/evaluation/metrics.py) 检索均只消费一个 $[B,d]$ 全局向量，形状不变（仅语义从「CLS 向量」改为「池化读出向量」，变量名暂留 `img_cls`/`cls_readout` 以最小化改动，注释已更新）；
- **三档可扩展**：tiny/small/3b 走同一 `build_backbone` + 同一前向，$\sigma$ 由 depth 自动伸缩，无仅 GPU 可用组件，CPU 冒烟路径不变 ✅。

**fix10 实测结果（B″-2 生效，warmup 逃逸达成）。** fix10 镜像 fix9 超参（3B，batch=2，grad-accum=3，seed=42），仅叠加 B″-2；参数量 9925.99M（fix9 9926.02M，仅少 CLS 参数，单因子对照）。matched-step 读取 TB 事件（`/root/tf-logs/jepa_fix{9,10}`）：

| 步 | align_std (fix9/fix10) | align_gauss (fix9/fix10) | z_std (fix9/fix10) | align_unif (fix9/fix10) |
|---|---|---|---|---|
| 20 | 0.0098 / **0.0530** | 0.9990 / **0.9876** | 0.0859 / 0.1108 | −0.02 / **−0.28** |
| 40 | 0.0104 / 0.0359 | 0.9972 / 0.9904 | 0.0623 / 0.0786 | −0.08 / **−0.36** |
| 60 | 0.0200 / **0.0693** | 0.9961 / **0.9860** | 0.0859 / 0.1118 | −0.13 / **−0.76** |
| 80 | 0.0255 / 0.0547 | 0.9975 / 0.9884 | 0.0649 / 0.0776 | −0.11 / **−1.25** |
| 100 | 0.0388 / **0.0737** | 0.9911 / **0.9848** | 0.0933 / 0.0952 | −0.30 / **−1.67** |
| 120 | 0.0476 / 0.0396 | 0.9943 / 0.9917 | 0.0957 / **0.1289** | −0.39 / **−1.16** |

（`align_unif` 为 Wang-Isola 均匀性，越负越好；**粗体** = fix10 更健康。）

**判读**：
- fix10 在 warmup 全程（`align_w`<0.05，step≤125）的 `align_std` 持续高于 fix9（多数步 1.5–5×），`align_gauss` 持续更低（更靠近 $\mathcal N(0,I)$），`z_std` 更大；monitor 连续在 step 52/64/88/100/124 触发 `GOOD_WARMUP_SPREAD`（std>0.06），而 fix9 全程只触发 `WARN_INIT_DEGENERATE`、从未 GOOD。
- fix10 呈**振荡逃逸**：在 step 40 与 112 短暂回落到 fix9 的塌缩水平（std≈0.036, gauss≈0.99），但每次都被反塌缩梯度拉回并创新高（step 124 std=0.0869，全程最高）；fix9 落入该水平后永久钉死、无法回升。这正是 B″-2 设计预期：去 CLS 使 readout 输入依赖 + readout L2 范数有界 + 残差增益缩放，让反塌缩正则（var/cov/gauss/uniformity）终于获得有效逃逸梯度，不再被「起步即塌缩、无信号可铺」锁死。
- `align_unif` 单调趋负（−0.28→−1.77），证明表征在持续铺开而非塌缩，是比单步 std 更稳健的逃逸证据。

**结论**：B″-1（`bias=False`）消除根因 ① 但在 3B 被 ②③ 主导（fix9≡fix8）；叠加 B″-2（去 CLS + mean-pool L2 readout + 残差增益缩放 $\sigma=0.02/\sqrt{2L}$）后，warmup 逃逸达成。**B″-2 验证通过。** 下一步观察 align_warmup（step→500，`align_w` 0→0.1）介入后逃逸是否维持；若维持则表征塌缩问题解决，可推进规模化训练。fix8/fix9/fix10 TB 事件均保留在 `/root/tf-logs/jepa_fix{8,9,10}`。

<a id="math-L953"></a>
<a id="sec-2.2.8.1.2"></a>
###### 2.2.8.1.2 从 mean-pool 到注意力池化：读出方差保持（命题 A，Lean 验证）

> **DEV / 历史实验状态**：本节的 pooled/CLS 主路径已被当前去 pooled 目标替代；其中 fix8/fix9/fix10、`jepa_attn_ab` 等实验数字只属于旧 run，不能作为当前实现或收益证据。命题仍只在各自前提下成立；若未来恢复显式 readout，必须重新接入当前损失与模块，并重新完成数学、Lean、小 batch/GPU 与实验验证。

**问题**：fix10（3B，B=32 实测前向）中 token 表征 $z$ 仍有跨样本方差（$\sigma_{z,\text{img}}\approx0.125$、$\sigma_{z,\text{txt}}\approx0.087$），但 `F.normalize(z.mean(dim=1))` 读出后塌缩到 $\sigma\approx0.005$；算子层 `infer_h(z)=h_{\text{proj}}(z.\mathrm{mean}(1))$ 继承了这个塌缩（$\sigma_{h,\text{txt}}\approx0.0012$，$h$ 已接近常数 → 防线 4 的 $\mathcal L_{\psi\text{-}h\text{-}\mathrm{var}}$ 几乎没有可逃逸的信号）。所有权重矩阵均满秩、条件数良好（排除「投影瓶颈」），故根因是 **mean-pooling 在位置维上的信息稀释**：把「少数位置上的跨样本差异」平均掉了。

**数学设定**：固定单位方向 $u\in\mathbb R^d$，令标量 $x_{b,l}=u^\top z_{b,l}$（$b\in[B]$ 为样本、$l\in[L]$ 为位置）。单纯形权重 $\alpha_l\ge0$、$\sum_l\alpha_l=1$ 下池化值 $\mathrm{pool}_b=\sum_l\alpha_l x_{b,l}$；记位置 $l$ 的跨样本方差 $v_l=\mathrm{Var}_b(x_{\cdot,l})$、位置间协方差 $C_{lm}=\mathrm{Cov}_b(x_{\cdot,l},x_{\cdot,m})$。全部命题已在 [`lean-math/LeanMath/AntiCollapse/ReadoutCollapse/AttentionPooling.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/ReadoutCollapse/AttentionPooling.lean) 形式化（有限 batch、纯 $\mathbb R$ 代数，不依赖测度论，与 `AntiCollapse/SecondOrder/AntiCollapse.lean` 风格一致；整项目 `lake build` 通过、无 `sorry`/`axiom`）。

**定理 A1（方差分解，`poolVar_decomposition`）**：
$$\mathrm{Var}_b(\mathrm{pool})=\sum_{l,m}\alpha_l\alpha_m\,C_{lm}.$$

**定理 A2（位置不相关 → 仅对角，`poolVar_uncorrelated`）**：若 $C_{lm}=0\ (l\ne m)$，则 $\mathrm{Var}_b(\mathrm{pool})=\sum_l\alpha_l^2\,v_l$。

**定理 A3（mean-pool 的值，`poolVar_mean`）**：$\alpha_l=1/L$ 时 $\mathrm{Var}_b(\mathrm{pool})=L^{-2}\sum_l v_l$。

**定理 A4（注意力可达上界，`poolVar_le_max`）**：位置不相关时，任意单纯形 $\alpha$ 有 $\mathrm{Var}_b(\mathrm{pool})\le\max_l v_l$，且该上界可由把权重集中到最大方差位置达到（softmax 温度 $\tau\to0$ 的极限）。

**定理 A5（mean-pool 仅达 $1/L$，`meanPool_le_over_L`）**：$\mathrm{Var}_b(\text{mean-pool})\le\tfrac1L\max_l v_l$。

**定理 A6（单位置携带全部方差时稀释 $L^2$ 倍，`singlePos_dilution`）**：若仅位置 $k$ 有方差 $v>0$、其余位置方差为 0 且位置不相关，则 mean-pool 方差 $=v/L^2$，而注意力池化可达 $v$。

**推论（方差稀释界）**：在位置不相关 regime 下，注意力池化相对 mean-pooling 至少保持 $\dfrac{\max_l v_l}{\frac1L\max_l v_l}=L$ 倍跨样本方差；当判别信号集中在少数位置时（A6 的最坏情形），差距扩大到 $L^2$ 倍。$L$ 越大（图像 patch 越多 / 文本越长），mean-pooling 的稀释越严重，注意力池化的收益越大。

**为什么这直接修复读出塌缩**：mean-pool 读出的跨样本方差被 $1/L$（最坏 $1/L^2$）压制，即便 token $z$ 健康（$\sigma_z\approx0.1$），读出也只剩 $\sigma\approx\sigma_z/\sqrt L\approx0.005$（与实测吻合）。注意力池化把权重集中到「跨样本差异大」的位置，读出方差恢复到 $O(\sigma_z^2)$，`infer_h` 继承后 $h$ 不再是常数，防线 4 才获得非零逃逸信号。

**契约一致性核对（AGENTS.md）**：
- **$Z$ 全程连续（§2.6）**：注意力权重 $\alpha=\mathrm{softmax}(q^\top K/\sqrt d)$ 是输入的光滑（$C^\infty$）函数，池化是权重的线性组合，故读出映射光滑连续，不引入量化瓶颈 ✅；
- **下游 $[B,d]$ 契约不变**：读出仍是一个 $[B,d]$ 全局向量，[jepa.py](file:///home/simon-ma/JEPA/model/jepa.py) `embed`/`infer_h`、[losses.py](file:///home/simon-ma/JEPA/training/losses.py) 对齐/反塌缩统计、[metrics.py](file:///home/simon-ma/JEPA/evaluation/metrics.py) 检索的形状契约不动，仅「池化权重从均匀 $1/L$ 改为学习到的 softmax 权重」；
- **§2.2.4(d) 锚定 / §3.4 软对齐**：锚点 $\mathcal L_{\text{cls-readout}}$ 锚到冻结 $f_0$ 的池化 token，改 attn-pool 后锚点侧用相同池化（冻结权重取初始化）即可，损失公式不变；
- **三档可扩展**：tiny/small/3B 走同一前向；实现上一个可学习 query（$1\times d$）+ `F.scaled_dot_product_attention`（SDPA），GPU 上自动走 FlashAttention / Memory-Efficient Attention（已被 [encoder.py](file:///home/simon-ma/JEPA/model/encoder.py) `SelfAttention` 使用），CPU 上 SDPA 有 math 回退，纯 CPU 冒烟路径不变 ✅，不引入仅 GPU 可用组件。

**GPU 优化（验证过程中发现）**：注意力池化无需新写 attention 核——复用 `torch.nn.functional.scaled_dot_product_attention`：query 为可学习向量 $q\in\mathbb R^{1\times d}$（广播到 $[B,1,d]$），key/value 为 token 序列 $[B,L,d]$，输出 $[B,1,d]\to[B,d]$。SDPA 在 GPU 上自动选择 FlashAttention（cuDNN）或 memory-efficient kernel，长序列 $L$ 下显存/算力显著优于手写 $\mathrm{softmax}(QK^\top)V$；CPU 上退化为数学实现，tiny 冒烟可用。新增参数量仅 $d$（query），可忽略。

> **与 B″-2 的关系**：B″-2 已把读出从 CLS 改为 mean-pool（消根因 ③），但 mean-pool 本身制造了本小节的位置维稀释。命题 A 是对 B″-2 读出方式的**升级**：mean-pool 是 attn-pool 在均匀权重下的特例，故 B″-2 的全部契约结论（$Z$ 连续、形状不变、锚点同构）继续成立；attn-pool 只是把权重从「固定均匀」放松为「数据依赖 softmax」，在保持契约的前提下恢复读出方差。

<a id="math-L1015"></a>
<a id="sec-2.2.8.1.4"></a>
###### 2.2.8.1.4 修复可行性：逃逸损失前移 + token 有效秩正则（命题 D，Lean 验证）

> **DEV / 历史实验状态**：本节的 pooled/CLS 主路径已被当前去 pooled 目标替代；其中 fix8/fix9/fix10、`jepa_attn_ab` 等实验数字只属于旧 run，不能作为当前实现或收益证据。命题仍只在各自前提下成立；若未来恢复显式 readout，必须重新接入当前损失与模块，并重新完成数学、Lean、小 batch/GPU 与实验验证。

**（Lean 形式化：`AntiCollapse/ReadoutCollapse/EscapeLossFeasibility.lean`，命名空间 `EscapeLossFeasibility`，`import Mathlib` / `LeanMath.AntiCollapse` / `LeanMath.ReadoutRankCollapse`；`lake build` 通过、无 `sorry` / 无新增公理；与 §1.0 对照表一致。）**

命题 C（§2.2.8.1.3）定位了根因：编码器输出跨样本变异为共模 / 秩 1 ⇒ 读出方向塌缩 + L2 归一化抹平幅度。据此有两条互补的修复路线，本小节证明它们在数学上**可行**——即在共模吸引子处能产生**非零、非退化**的逃逸梯度，且不破坏 $Z$ 连续性契约。

**修复 1（首选，低风险）：把逃逸方差/协方差损失从归一化后的 readout 前移到归一化前的 pooled。**

现行 `psi_h_var` / `align_var` 等逃逸项作用在归一化读出（`img_cls = F.normalize(pooled)`）上。命题 C 定理 4 已证：纯幅度共模下归一化读出跨样本方差 $=0$。本小节补一个严格正对照：

- 记 $s = \sum_l \alpha_l c_l$，$p_b = \mathrm{pool}_b = s\, y_b$（命题 C 定理 1）。则 $\mathrm{Var}_b(p) = s^2 \mathrm{Var}(y)$（`poolVar_commonMode`）。
- 若 $\mathrm{Var}(y) > 0$ 且 $s \ne 0$，则 $\mathrm{Var}(p) > 0$（定理 `poolVar_pos_of_commonMode`）——**归一化前** pooled 携带非零跨样本变异。
- 同时 $\mathrm{Var}(\mathrm{normalize}(p)) = 0$（命题 C 定理 4，`normalizedPool_variance_zero`）——**归一化后** readout 变异为零。
- 桥接引理 `variance_zero_iff_std_zero`（$\mathrm{Var}=0 \iff \sigma=0$）给出：归一化后方差惩罚 $\mathrm{varPenalty}(\sigma)$ 钉在塌缩值 $1$（`post_norm_escape_penalty_degenerate`），损失饱和、不携带方向信息；而归一化前 $\sigma > 0$，惩罚 $<1$ 且有非零梯度。

主定理 `escape_loss_pre_norm_feasible` 把两侧并置：

$$\big(\mathrm{Var}(p) > 0\big) \ \wedge\ \big(\mathrm{Var}(\mathrm{normalize}(p)) = 0\big).$$

故把逃逸损失从 readout 前移到 pooled 是**恢复逃逸梯度的必要操作**。注意它只恢复**幅度**信号（$s^2\mathrm{Var}(y)$ 项），不恢复**方向秩**——须配合修复 2。梯度动力学 caveat 同 §2.2.8：gauss 惩罚 $(\sigma^2-1)^2$ 在 $\sigma\to0$ 时梯度 $\propto 4\sigma(\sigma^2-1)\to0$，故 pooled 上的主逃逸项应选方差 hinge（$\nabla=-1$，$\sigma<1$ 时恒活），gauss/cov 为辅，与现行 `align_var`+`align_gauss` 配对一致。

**修复 2（治本，直接打根因）：对编码器输出的居中 token 施加样本有效秩正则（IPR）。**

命题 C 定理 3 指出 attn 增益由位置增益离散度决定；根因是 $c_l$ 均匀 ⇒ token 跨样本为共模 ⇒ 样本 Gram 秩 1。显式惩罚样本 Gram 的谱集中度可直接打破该吸引子。

设 $Z \in \mathbb{R}^{B\times Nd}$ 为 batch 居中的摊平编码器 token（$\sum_b Z_{b,:}=0$），样本 Gram $G = \tfrac1B Z Z^\top \succeq 0$，归一化谱 $p_i = \lambda_i / \mathrm{tr}(G)$（$\lambda_i\ge0$，$\sum_i p_i = 1$）。逆参与比

$$\mathrm{IPR}(G) = \frac{\mathrm{tr}(G^2)}{\mathrm{tr}(G)^2} = \sum_i p_i^2.$$

两条已证事实：

1. **谱刻画（`ipr_one_iff_at_most_one_nonzero`）**：$p_i\ge0,\ \sum p_i=1 \Rightarrow \big(\sum p_i^2 = 1 \iff \forall i,\ p_i\in\{0,1\}\big)$。即 $\mathrm{IPR}=1 \iff$ 至多一个特征值非零 $\iff \mathrm{rank}(G)\le1$。下界（`ipr_lower_bound`，Cauchy-Schwarz）：$\sum p_i^2 \ge 1/B$，等号 $\iff$ 谱均匀（满秩 $B$）。故 $\mathrm{IPR}\in[1/B,1]$：$1$ = 秩 1 塌缩，$1/B$ = 各向同性满秩——最小化 IPR 严格推离秩 1。
2. **共模 ⟹ IPR=1（`commonMode_gram_ipr_one`）**：居中共模 $v_{b,k}=(y_b-\bar y)c_k$（`centeredCommonMode`）⟹ Gram 分解为外积 $W_{ij}=\|c\|^2(y_i-\bar y)(y_j-\bar y)$（`commonMode_gram_factor`）⟹ $\mathrm{tr}(W^2)=\mathrm{tr}(W)^2$ ⟹ $\mathrm{IPR}=1$（非退化 batch $\|y-\bar y\|^2>0$、非平凡增益 $\|c\|^2>0$）。

即**共模吸引子恰是 IPR 损失的全局最大值**，$\nabla\mathrm{IPR}$ 严格把编码器推离共模——直接打破命题 C 定理 3 的「$c_l$ 均匀」根因。IPR 是 $Z$ 的光滑有理函数（一次 $B\times B$ Gram + 两个迹，`sampleGram` / `ipr`），保 $Z$ 连续；GPU 代价 $O(B_{\mathrm{eff}}^2 Nd)$（$B_{\mathrm{eff}}$ 见下），比现行 $N^2$ Gram-anchor 项在大 $N$ 时更省；无新参数；tiny CPU 可跑（matmul + trace）。

> **⚠️ 有效 batch 必要条件（Fix 2 实测失效根因，已 Lean 形式化）**：原实现以 per-microbatch $B$ 估计 IPR，显存受限下 $B=2$。但**两点 batch 居中恒为秩 1**：记居中 $z_c=[v;-v]$（`batchCentered_two_antisymm`），则样本 Gram 为外积 ⇒ $\mathrm{IPR}\equiv 1$（`centered_two_gram_ipr_one`），与数据真实秩无关——是常数、$\nabla\mathrm{IPR}=0$，故 Fix 2 在 $B=2$ 不提供任何逃逸信号。实测 TF `token_ipr_img` 钉在 $0.9996$ 正是此测量假象（$B=32$ 真值 $\mathrm{IPR}\approx0.20$，子采样曲线：$B{=}2\to1.00\pm0.00$、$B{=}3\to0.62$、$B{=}6\to0.37$、$B{=}32\to0.20$）。反之 $B_{\mathrm{eff}}\ge3$ 时 IPR 非退化（`ipr_three_centered_lt_one`：存在居中三点 $\mathrm{IPR}=5/8<1$）。
> **修正（GPU 友善、无新参数、保 $Z$ 连续）**：与 align 路径 `_ac_buf_{i,t}` 同语义，给 `token_rank` 加 AC buffer —— 同一 grad_accum 窗口内先前 microbatch 的**摊平 token**（`detach`，不回传梯度）与当前 microbatch（带梯度）拼接，在 $B_{\mathrm{eff}}=\mathrm{grad\_accum}\cdot B$ 上估计 IPR；统计量跨样本共享、梯度只回传当前样本（与 BatchNorm 同语义）。缓冲由 `train.py` 每个 optimizer step `_reset_ac_buffer()` 清空；`grad_accum=1` 时缓冲恒空，退化为原行为（向后兼容）。显存仅存 $(\mathrm{grad\_accum}-1)$ 份 detach 摊平 token（3B 档 $N{=}4096,d{=}768,B{=}2,gs{=}3\Rightarrow\sim50\mathrm{MB}$，可忽略）。当前配置 $B{=}2,\mathrm{grad\_accum}{=}3\Rightarrow B_{\mathrm{eff}}{=}6$，IPR 从此可测、逃逸梯度存活。

**两修复的协同**：修复 1 恢复逃逸梯度的"存在性"（让 escape 通道在吸引子处不死），修复 2 提供逃逸的"方向性"（把 token 推离秩 1 共模）。前者是后者生效的前提——若 escape 总梯度为零，任何方向正则都被 align 的 $50\times$ 压力淹没。

**契约一致性核对（AGENTS.md）**：

- $Z$ 连续（§2.6）：IPR 是连续有理函数，pooled 方差/协方差是连续函数 ⇒ 不引入语义量化瓶颈。✓
- 下游 $[B,d]$ 读出契约不变：仅改损失，不改 `forward` 输出形状。✓
- 三档可扩展：tiny CPU 冒烟可运行（无新模块、无 GPU-only 依赖）；mid/large 走 `torch.compile`/SDPA，IPR 的 $B\times B$ Gram 可熔入现有 fused 路径。✓
- 配置驱动：新增权重默认 $0.0$（关闭）⇒ 旧 run 行为完全不变（向后兼容）。✓
- dev 冒烟代码放 `dev/`，不混入生产模块。✓

**验证顺序**：① tiny/CPU 冒烟确认新损失项进计算图、`total` 下降、无崩溃 → ② 3B 从 `jepa_attn_ab`（step-300，已塌缩）resume 施加修复，监控 readout 余弦相似度（目标：从 $\approx0.98$ 下降）、`pooled` 方差（目标：上升）、token IPR（目标：从 $\approx1$ 下降），对比 fix10 基线（`align_gauss`≈0.99、`align_std`≈0.05、`psi_h_var`≈1.94）且不撑爆 align。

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

**C149 对生产 clamp 版本的更正（2026-12-10）。** 代码并非直接计算理想的 \(-\sum_i\log\lambda_i\)，而是 \(-\frac1d\sum_i\log\max(\lambda_i,\epsilon)\)。`CovarianceReg.clampedLogDetPenalty_zero_iff_prod_max_eq_one` 证明（\(\epsilon>0\)，无需原谱非负）零损失 iff \(\prod_i\max(\lambda_i,\epsilon)=1\)，不是 \(\prod_i\lambda_i=1\)。`clampedLogDet_zero_with_original_det_zero` 进一步给出 \(0<\epsilon\le1\) 的二维谱 \((0,\epsilon^{-1})\)：原行列式为 0，clamp-logdet 却为 0；生产函数测试也确认该点大特征值方向仍有非零梯度、零特征值方向位于常数 clamp 区。因此不能把“零损失”写成“排除零空间 / \(\det\Sigma=1\) / 驻点 / 极小值”，也不能把理想式的 \(\lambda\to0^+\) 无界性归给生产 clamp 版。对 bures，`clampedBuresPenalty_sum_zero_iff` 给出完整有限维分类（\(d>0\)）：\(0<\epsilon<1\) 时零集仍为全 1；\(\epsilon=1\) 时所有 \(\lambda_i\le1\) 均为零，\(\epsilon>1\) 时无零点；`clampedBuresPenalty_zero_iff_all_one_of_lt_one` 是 \(0<\epsilon<1\) 的专用形式。上述只是有限标量谱恒等式，不证明矩阵特征值桥梁、eigh 次梯度、编码器参数梯度、优化稳定性或训练收益。

**C152. 非中心化二阶矩谱不能普遍提供常数点一阶逃逸（DEV；二维 Lean witness 已过，不实现训练项）。** 动机是 centered \(C\) 在精确常数 token 上的一阶扰动为零。对 \(n>0\) 的单个有限 token 块 \(X=(x_i)\)，令 \(\mu=n^{-1}\sum_i x_i\)、\(C=\sum_i(x_i-\mu)(x_i-\mu)^\top\)，定义原始二阶矩阵与候选损失
\[
Q=\frac Cn+\mu\mu^\top=\frac1n\sum_i x_ix_i^\top,\qquad
L_Q=\frac1d\|Q-I\|_F^2\quad(d>0).
\]
它复用现有 \((n,\mu,C)\)，无需新 M̄ 槽位，Frobenius 路径 GPU 友善；但目标是 **raw second moment \(I\)**，不是“ centered \(C=I\) 且 \(\mu=0\)”。例如 \(n=d=2\)，两行 \(x_1=(1,1),x_2=(1,-1)\) 给出 \(\mu=(1,0)\)、\(C/n=e_2e_2^\top\)、\(Q=I\)。所以 \(L_Q=0\) 时仍可有非零均值和秩 1 centered 协方差，不能沿用 centered gauss 的零集解释。

考虑常数表示 \(x_i(0)=c\) 和任意一阶方向 \(V_i\)，令 \(x_i(t)=c+tV_i\)、\(\bar V=n^{-1}\sum_iV_i\)。由 centered 协方差的二次扰动公式，
\[
\mu(t)=c+t\bar V,\qquad C(t)=t^2C(V),
\]
故 \(C'(0)=0\)，且
\[
Q'(0)=\bar V c^\top+c\bar V^\top.
\]
直接展开 Frobenius 内积得到
\[
\boxed{\left.\frac{dL_Q}{dt}\right|_{t=0}
=\frac4d(\|c\|_2^2-1)\,c^\top\bar V.}
\]
因此（一般公式为代数推导，并经 \(n=3,d=4\) float64 自动微分抽查，**尚未完成一般 \(n,d\) Lean 证明**）：(i) \(c=0\) 或 \(\|c\|=1\) 时，对**任意** \(V_i\) 的一阶导数都为零，即使 \(d>1\) 的单位秩 1 常数矩阵 \(cc^\top\neq I\)、\(L_Q>0\)；(ii) 其他 \(c\) 也只有公共均值路径，不能在精确常数块内直接制造样本间差异；(iii) \(c^\top\bar V=0\) 时同样为零。这里的 \(V_i\) 是任意表示扰动，不是已证明的编码器参数方向；公式本身是 \(dL_Q/dt\)，在单位范数点对任意 \(V_i\) 为零，故不是“矩阵算子非零但参数梯度未知”的同一弱结论。它**不覆盖**含 detach 历史的 Chan 合并、EMA、其他 \(Q\) 目标、非精确常数的部分低秩、高阶 / score / 冻结锚，也不证明训练收敛或一般参数梯度为零。

替代比较：直接维护 \(\sum_i x_ix_i^\top\) 与使用 \(C/n+\mu\mu^\top\) 在同一公式下等价，无需额外存储；另加均值范数锚只会保留公共均值通道，且同样不能创造样本内变化；继续使用 centered 谱则已有明确的常数点一阶盲区。`UncenteredSpectral.lean` 已形式化两个二维事实：`rawQ_identity_with_nonzero_mean` / `rawQ_identity_but_centered_cov_not_identity`，以及 `rawGauss_unit_rank_one_constant_path_deriv_zero`（\(n=1,d=2,c=(1,0)\)、任意 \(a,b\)，损失值 \(1/2\) 的一阶导数为 0）；它**没有**形式化上述一般 \(n,d\) 公式或 \(c=0\) 的一般命题。基于这些 witness 与一般推导，**不把 \(L_Q\) 作为“常数塌缩逃逸”机制接入训练，不扫权重 / 目标，也不跑远程百步实验**。这不是否定 raw second moment 在其他目标或非精确塌缩状态下的一切可能用途；若重新提出，必须给出不同于上述单位范数常数点的新前提、零集和梯度命题。

**❌ 不能替代（有限 batch 反例在 Lean 中构造）：**

| 机制 | 不能替代的原因 | Lean 反例 / 依据 |
|---|---|---|
| **全分布 / 高阶矩匹配**（MMD / 均匀性形状 / score 高阶） | 谱势只约束二阶（$C=I$），不约束高阶矩；存在 $C=I$ 但边际 4 阶矩 $\neq 3$ 的 batch | `spectral_family_cannot_substitute_higher_moment`：witness $d=2,n=4$ 的 $(\pm\sqrt2,0),(0,\pm\sqrt2)$，$C=I$（`witness_isotropic`）但 4 阶矩残差 $>0$（`witness_kurtosis_pos`） |
| **算子谱夹层** $L_{\text{spec}}$（§3.7.3） | 作用对象是算子骨架 $\tilde A_h$ 的谱（不是 $C$），目标集是区间 $(\delta,1-\gamma)$（不是点 $\{1\}$）；两者零集互不蕴含 | `interval_zero_not_point_zero` / `point_zero_not_interval_zero`（取 $\delta=0.05,\gamma=0.10$） |
| **锚点对比**（cls-readout / Gram-anchor） | 与冻结参考 $R$ 比较，不是单个矩阵的谱到固定目标集的偏离 | 不同对象（轴 A4），见 §2.2.8 |
| **结构 / 动力学**（EMA、交叉掩码、轨迹非平凡性） | 不是对某矩阵谱的损失 | 不同轴（A5/A6） |

> **关键结论**：谱势族是「**对象 = 表征协方差谱、目标 = 点 $\{1\}$**」这一格内的最一般形式；超出这一格（换对象、换目标集、换阶数）的机制，它无法替代。

**候选 2.2.11.2-L：log-square 近零谱势（已接线但默认关闭；曾做短训）。** 2026-12-05 的 0.3B GPU 短训中，图像 token 中心化协方差出现单一主方向与大量近零特征值；同一 checkpoint 上的只读探针显示 gauss 对 Z 的梯度范数约 $10^{-4}$，而 log-square 在 $\epsilon=10^{-4}$ 时约 $10^{-1}$。这只是当前 batch 的数值证据，不是一般梯度下界或训练效果证明。候选定义为

\[
\rho_\epsilon(\lambda)=\bigl(\log\max(\lambda,\epsilon)\bigr)^2,\qquad
L_{\log^2}=\frac1d\sum_i\rho_\epsilon(\lambda_i),\quad \epsilon>0.
\]

对 $\lambda>\epsilon>0$，$\rho\ge0$，且 $\rho=0\iff\lambda=1$；导数为 $2\log\lambda/\lambda$，在 $0<\lambda<1$ 时为负、$\lambda>1$ 时为正。因此它对 $0<\lambda\ll1$ 的谱扰动比 $(\lambda-1)^2$ 更敏感。$\lambda\le\epsilon$ 时采用 clamp 常数，**该区域对 $\lambda$ 的梯度为零**；实现不得把 clamp 区描述成持续推开零空间的保证。重根处特征向量不唯一，eigvalsh 次梯度、历史 M̄ detach、当前块梯度局部性及编码器 Jacobian 仍需分别核对。当 $0<\epsilon<1$ 时，即使 $L=0$ 也只说明经验二阶谱为 $I$，不证明样本独立、语义对齐、高阶健康或泛化改善；$\epsilon=1$ 的零集更大，见下条 C149 分类。

Lean `SpectralLogBarrier` 已证明上述非负、理想正谱零点、导数符号、正谱导数比较和 clamp 内部零导数；C149 另证 clamp 后的完整零点分类（`clampLogSquareρ_eq_zero_iff`、`clampedLogSquareSum_eq_zero_iff`，后者要求 \(d>0\)）：\(0<\epsilon<1\) 时全和为零 iff 所有 \(\lambda_i=1\)，\(\epsilon=1\) 时 iff 所有 \(\lambda_i\le1\)，\(\epsilon>1\) 时无零点。未形式化 eigh 反向、重根或编码器参数梯度。2026-12-05 的 0.3B/100 步 GPU 短训曾报告图像 top-1 能量约 0.95 降至 0.30、IPR 约 0.90 降至 0.18，但 JEPA/cross-pred 上升、协方差向少数大方向集中，检索仍接近随机；降权并继续训练未恢复预测表现。**C149 复核协议后撤回其中“训练使用 eps=1e-4”的标记**：该提交的训练调用没有传 eps，`spectral_from_moments` 默认一直为 \(10^{-6}\)，当时也没有 cfg/CLI 字段；\(10^{-4}\) 只在只读梯度探针中使用。远程 `/root/tf-logs` 的现存脚本/日志也未检出可复核的 `logsq` eps 命令，故不能把该百步结果归为 \(10^{-4}\) 配方，也不能在没有原始命令/产物时进一步断言每次远程运行的实际取值。现在新增 `spectral_eps`（默认 \(10^{-6}\)）并贯通训练/恢复/启动器，未来实验必须在 cfg 与报告中记录实际值。该结果**不把 logsq 转为默认或已验证的稳定对齐机制**，只保留实验开关。该结果不证明一般训练无效，也不证明导数或零集命题错误；只说明本次短程配置没有建立稳定对齐。

**候选 2.2.14.21-W：序列内 rank-adaptive 谱势。** 全局 \(C\) 混合了 \(C_w\) 与 \(C_b\)。2026-12-05 的 0.3B 探针显示，基线图像序列内平均能量仅约 \(4\times10^{-4}\)，而未中心化序列均值贡献了几乎全部总能量；因此全局 \(C/n=I\) 可能主要约束共同均值，而非位置变化。对第 \(g\) 条长度为 \(n_g\) 的有效序列，令 \(C_g=\sum_\ell(z_{g\ell}-\bar z_g)(z_{g\ell}-\bar z_g)^\top\)，\(C_w=\sum_gC_g\)。各 \(C_g\) 的秩至多 \(\min(d,n_g-1)\)，故 \(C_w\) 的秩至多
\[
r_w=\min\!\left(d,\sum_g\max(n_g-1,0)\right).
\]
实验目标是把已有 rank-adaptive 谱势用于 \(C_w/n_w\)（\(n_w=\sum_g n_g\)）和 \(r_w\)，而不是把未观测的 \(d-r_w\) 个方向钉到 1，也不把不同序列当成独立样本。多条序列的秩次可加是线性代数上界，不表示各序列的非零方向正交，更不保证 \(r_w\) 个方向都非零或目标可达。空序列不进入 \(g,n_w\)；\(r_w=0\) 时损失为零且证据 UNAVAILABLE。等长时该口径与逐序列平均并不完全相同：它按 token 数加权并合并 Gram，需在实现和日志中说明。2026-12-05 的 0.3B/100 步、`within=0.1` 实验中，JEPA 保持约 0.01，但图像序列内平均能量仍仅约 0.0013、top-1 约 0.88，检索仍接近随机，未显示持续收益。因此该项只保留为 `token_within_weight` 实验开关，默认 0；不得把“序列内能量上升”直接解释为语义对齐。

**候选 trace hinge（已验证代数，未显示用途）。** `token_trace_weight` 使用 \(\operatorname{relu}(\operatorname{tr}\Sigma/d-1)^2\)，Lean `TraceEnergy` 证明其非负、\(t\le1\) 时为零及高/低区导数边界。第三轮 logsq 后总迹约 191（d=256），实际低于单位总能量，故 hinge 始终为 0；它没有解决谱向少数大方向集中的问题。默认关闭，不能声称改善秩或跨模态对齐。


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


<a id="sec-2.2.11.6"></a>
##### 2.2.11.6 迹归一化谱势：移除整体能量尺度，只约束相对集中（2026-12-06，默认关闭实验）

**问题与非目标。** 现行 gauss 谱为 $\|\Sigma-I\|_F^2/d$，$\Sigma=C/n$。它同时要求谱形状与绝对尺度 $\lambda_i\approx1$。在真实 0.3B checkpoint 的单图像窗口（$n=1024,d=256$）上，未加权 gauss 的当前块输入梯度范数为 $2.45\times10^{-4}$，escape 为 $1.95\times10^{-3}$；shared/image-thin 参数梯度分别约为 escape 的 0.134/0.103。乘配置权重 0.3 与 0.5 后，谱项相对 escape 更弱。该测量只覆盖一个 checkpoint/图像，不是普遍常数或更新方向证明，但提示在低能量、强低秩状态下，绝对单位目标的谱梯度可能不足。

**定义。** 对对称 PSD $\Sigma$，令

\[
T=\operatorname{tr}\Sigma=\sum_i\lambda_i,\qquad
S=\|\Sigma\|_F^2=\sum_i\lambda_i^2,\qquad
p_i=\frac{\lambda_i}{T}\quad(T>0).
\]

当 $d>1,T>0$ 时定义

\[
L_{\mathrm{tn}}
=\frac{dS-T^2}{(d-1)T^2}
=\frac{d\sum_i p_i^2-1}{d-1}. \tag{TN-def}
\]

等价地，它是参与比 $PR=1/\sum_i p_i^2$ 的单调变换：$L_{\mathrm{tn}}=(d/PR-1)/(d-1)$。实现直接用 $\Sigma$ 的 Frobenius 与迹，不做特征分解；分子在精确实数算术下是 Cauchy–Schwarz 非负形式。

**已证有限代数（`TraceNormalizedSpectral.lean`，TN1–TN5）。** 对非负谱、$T>0,d>1$：

1. $0\le L_{\mathrm{tn}}\le1$。非负由 $\sum p_i^2\ge1/d$ 得到；上界可由 $p_i\ge0,\sum p_i=1$ 时 $\sum p_i^2\le(\sum p_i)^2=1$ 得到。当前 Lean 文件已形式化非负、均匀谱零值与秩 1 为 1；一般上界与完整零集逆命题尚未单独提交 Lean。
2. $L_{\mathrm{tn}}(c\lambda)=L_{\mathrm{tn}}(\lambda)$，$c>0$。因此它**不要求** $\lambda_i=1$，也不约束整体方差大小。
3. 所有 $\lambda_i=c>0$ 时 $L_{\mathrm{tn}}=0$，即使 $c\ne1$；只有一个非零特征值时 $L_{\mathrm{tn}}=1$。$d=2$ 时 $L_{\mathrm{tn}}=(\lambda_1-\lambda_0)^2/(\lambda_0+\lambda_1)^2$。
4. 因而 $L_{\mathrm{tn}}=0$ 的谱条件是所有特征值相等且为正，而不是 $\Sigma=I$。若矩阵为零迹，则本式无定义；实现必须在 $T\le\epsilon_T$ 时返回连接输入的零并标记 `valid=False`，不能用 clamp 后的分母制造“健康零谱”或巨大梯度。零迹/低能量 onset 仍由 escape、高阶项和其他既有机制负责。

**梯度与小 batch 边界。** 令 $A=\partial L_{\mathrm{tn}}/\partial\Sigma$。在 $T>0$ 处，直接由 $L=(dS-T^2)/((d-1)T^2)$ 以及 $\partial S/\partial\Sigma=2\Sigma$、$\partial T/\partial\Sigma=I$ 求导可得

\[
A=\frac{2d}{(d-1)T^2}\Sigma
-\frac{2(dS-T^2)}{(d-1)T^3}I
-\frac{2}{(d-1)T}I. \tag{TN-grad}
\]

实现可用 autograd 验证该矩阵公式；Lean 尚未形式化 TN2 的导数。当前块梯度仍经 M̄ 的 Chan 合并回传，历史块 detach；因此 B=1/g=4 时每个 microbatch 只得到当时部分窗口的当前块梯度，不等价于最终完整窗口整体求导。与 gauss 相同，精确常数输入处 $d\Sigma/dt$ 的一阶项为零；迹归一化**不改变**这一事实，不能声称能从精确常数点独立逃逸。它的目标是在 $T>0$ 但能量高度集中时提供比绝对 gauss 更直接的形状压力。

**尺度与风险。** 真实 ckpt 的同一探针上，$L_{\mathrm{tn}}$ 的输入/shared/image-thin 梯度范数分别约为 $2.85\times10^{-2}$、$0.733$、$0.827$，约为 gauss 的 116/75/44 倍。该数值说明归一化会显著放大低能量谱的梯度，但也可能在早期或小 $T$ 时造成梯度爆炸、主任务退化或只提高总能量而不增加有效秩。故首个实验权重取 0.05，保留全局梯度裁剪，与原 gauss/escape 并行，不替换默认谱势；若梯度/主任务不稳定则停止，不继续放大。

**成本与三档。** 不增加参数、状态、特征分解或跨 step 统计；只需 $O(d^2)$ 的 Frobenius/迹和一次除法，GPU 友好。tiny/small 可验证公式、零迹旁路与梯度；0.3B/1B 需记录 $T,S,L_{\mathrm{tn}}$、参数梯度和 step time；7B 的 $d$ 更大，但该路径与现有 gauss 同为 $d^2$，不引入 $L$ 次小矩阵分解。窗口仍每 step 重置，不入 checkpoint、EMA 或 DDP 新通信；DDP 下沿用现有全局 token 矩与 world-size 口径。

**验证、短程结果与停止条件。** Python 的尺度不变、均匀/秩 1/零迹、float64 矩阵梯度公式、B=1,g=4 前反向和贡献对账已通过。2026-12-06 完成 0.3B/B=1/g=4/100 步、w=0.05 单 seed 实验：训练窗图像 top-1 从 ctx 对照的 82.8% 降至 58.0%，PR/d 从 0.00554 升至 0.00879，但 std 从 0.0867 降至 0.0326，\(L_{\rm tn}\) 在 0.41–0.59 波动而非持续收敛。held-out image online/target PR 约 2.10/2.88、rank99=24/77，同时 std median 仅 0.023/0.018；32 对换图 ΔCE 仍约 −0.0002，pooled top-1=1/32。8 候选 context CE top-1/top-3 为 1/8、3/8（ctx 为 0/8、0/8），但 own−other 均值仅 \(+7.4\times10^{-5}\)，不足以证明配对改善。

因此 `token_trace_norm_weight` 保持默认 0，不继续上调权重或重复同配置短训。该构造只取得“增强谱形状梯度、改变相对谱”的部分机械效果，伴随整体能量收缩且没有可迁移配对收益；这不否定所有尺度归一化谱目标，但说明 **PR 上升或 \(L_{\rm tn}\) 下降不能单独作为反塌缩/对齐成功证据**。若未来重新研究，必须联合报告 \(T\)、逐维 std、held-out PR、主任务、源 CE 与候选排序，并先解决总能量下降问题。详见 [实验报告](../experiments/2026-12-06_trace-norm-spectrum/README.md)。


<a id="sec-2.2.11.7"></a>
##### 2.2.11.7 活跃维相关谱：逐维去尺度后的非对角约束（2026-12-06，默认关闭实验）

**动机与非目标。** 迹归一化只去掉一个全局尺度 \(T\)，仍允许少数高方差方向主导 \(S\)。真实 ckpt 的只读诊断中，逐维除以 \(\sqrt{\Sigma_{ii}\Sigma_{jj}}\) 后，`corrTop1` 仍约 92%、`corrPR` 约 1.2；这提示“低有效秩”不只是各方差尺度悬殊。相关谱直接惩罚活跃坐标之间的线性相关，是与 VICReg 协方差项同族、但逐维尺度归一化的有限二阶目标。它**不是**跨模态配对协方差/HSIC，不知道图像与文本是否对应，也不直接约束样本级语义。

**定义与实现协议。** 令 \(\Sigma=C/n\)，并对称化 \(\Sigma\leftarrow(\Sigma+\Sigma^\top)/2\)。给定 \(\epsilon_\sigma>0\)，定义活跃集

\[
\mathcal A=\{i:\Sigma_{ii}>\epsilon_\sigma\},\qquad m=|\mathcal A|.
\]

只在 \(\mathcal A\) 上定义

\[
R_{ij}=\frac{\Sigma_{ij}}{\sqrt{\Sigma_{ii}\Sigma_{jj}}},\qquad
L_{\rm corr}=\frac{\|R_{\mathcal A}-I_m\|_F^2}{m(m-1)}
=\frac{1}{m(m-1)}\sum_{i\in\mathcal A}\sum_{j\in\mathcal A,\,j\ne i}R_{ij}^2. \tag{CR-def}
\]

因此 \(m=2\) 且 \(\Sigma_{01}=\Sigma_{10}\) 时 \(L_{\rm corr}=R_{01}^2\)；一般 \(m\) 下它是所有有序非对角相关平方的均值，也等于无序对 \(\binom m2\) 个 \(R_{ij}^2\) 的均值。实现使用 `token_corr_var_eps=1e-8`，仅排除数值上不能可靠形成相关系数的零/极小方差坐标；它**不是**“健康标准差”阈值。\(n<2\)、\(d<2\)、\(m<2\)、非有限方差或非有限损失时返回连接 \(C\) 的零与 `valid=False`/相应 `m`，不把单样本或死维窗口称为健康。

**已证有限代数（`CorrelationSpectral.lean`，CR1–CR4）。** 在正方差坐标上：

1. \(R_{ii}=1\)。
2. 对任意 \(a_i>0\)，令 \(\Sigma'_{ij}=a_ia_j\Sigma_{ij}\)，则 \(R'_{ij}=R_{ij}\)。所以 \(L_{\rm corr}\) 对活跃维的逐维正尺度不变，而不只对全局 \(c>0\) 不变。
3. \(L_{\rm corr}\ge0\)；其非对角平方和为零当且仅当所有 \(i\ne j\) 的 \(R_{ij}=0\)。对角 \(R_{ii}=1\) 不进入分子，零集不是 \(R=0\) 矩阵。
4. \(m=2\) 的闭式如上；该闭式在 Lean 中显式要求 \(C_{01}=C_{10}\)。实现先对称化，故满足该前提；不能把未对称任意矩阵的等式当作已证。

以上只覆盖实数有限代数。Lean 未形式化动态活跃集、浮点 epsilon、矩阵 PSD、自动微分公式、编码器参数梯度、DDP 通信、训练收敛或语义收益。

**与 gauss、迹归一化和 VICReg 协方差的区别。** gauss 的零集是 \(\Sigma=I\)，同时约束绝对方差与相关；迹归一化只约束 \(\lambda_i/T\) 的相对集中；\(L_{\rm corr}\) 只约束活跃维的相关系数，不约束 \(\Sigma_{ii}\) 的大小，也不要求不同坐标方差相等。普通 VICReg 协方差项 \(\sum_{i\ne j}\widetilde C_{ij}^2/d\) 保留绝对尺度且分母固定为 \(d\)，两者梯度尺度和死维行为不同。因此 \(L_{\rm corr}=0\) 只说明活跃坐标两两线性不相关，**不说明** \(\Sigma=I\)、各向同性、非线性独立、分布健康或跨模态对齐。

**动态活跃集、梯度与小 batch 边界。** 活跃集由当前合并矩决定，会随 microbatch、历史窗口和训练变化；所以损失不是固定坐标子集上的单一光滑函数。阈值处存在成员切换，不能声称全局连续或在固定 \(m\) 下具有统一梯度界。被排除坐标的 \(R_{ij}\) 不计算，\(L_{\rm corr}\) 对它们的直接梯度为零；死维本身不会被该目标激活，仍由 escape、gauss/高阶项及其他既有机制负责。反之，若一个维从死维变为活跃维，它会突然进入分母 \(m(m-1)\)，损失尺度可能跳变，必须同时记录 `token_corr_m_img/txt` 与 valid 位，不能只看损失值。

当前块梯度经 \(C\) 的 Chan 合并回传，历史块 detach；B=1/g=4 时第 \(k\) 个 microbatch 使用当时的部分窗口，不等价于对最终完整窗口的 \(L_{\rm corr}\) 整体求导。\(n\) 是有效 token 行数，不是独立图像数；相邻 token 相关不提供独立样本量。与 gauss/迹归一化相同，精确常数表示在该点的一阶变化为零，相关谱不能从精确常数点独立逃逸，也不证明小 batch 下方差估计稳定。\(m\) 接近 2 时，单个相关系数即可决定损失，估计噪声和梯度可能很大；因此保留全局梯度裁剪，并把 \(m\) 作为可解释性/门控候选而非忽略。

**成本、尺度与实验裁决。** 活跃子集构造和相关矩阵为 \(O(m^2)\)，不做特征分解、不增加参数或跨 step 状态；tiny/small 已验证尺度不变、闭式、零集、非有限旁路、贡献对账和 B=1/g=4、g=1 前反向，0.3B/1B 需记录 \(m\)、valid、参数梯度、主任务和 step time。首个实验权重取 0.05，与默认 gauss/escape 并行，不替换绝对幅度约束；DDP 下沿用 `escale` 与 `world_size` 口径。短训只有在 held-out 谱、std/死维、主任务和固定跨模态探针同时改善时才考虑提高默认权重；单纯 \(R\) 对角化、PR 上升或训练损失下降不构成对齐成功。

2026-12-06 的 0.3B/B=1/g=4/100 步、w=0.05 单 seed 实验中，训练日志的 \(L_{\rm corr}\) 从约 0.23 升至 0.39；训练后 checkpoint 窗口图像 `corrTop1/corrPR` 为 62.8%/2.3（历史同结构参照约 92%/1.2），但绝对 λtop1/PR 仍为 82.3%/1.4，held-out image online PR=1.54、std median=0.095、target std=0.018。32 候选 context 平均排名为 19.13/17.31（seed 123/456），`other−own` 均为负；pooled top-1=1/32，source 扰动没有稳定正确源优势。训练后当前块的相关谱 shared/image-thin 梯度约 0.037–0.070/0.026–0.044，与 gauss/escape 同量级，未显示迹归一化式放大。故 `token_corr_weight` 保持默认 0；这只是否定该单一短程配方的明显配对/整体健康收益，不证明所有相关谱、其他权重、活跃集门控或更长训练无效。本次训练的 `m/valid` TB 曲线因记录顺序错误恒为 0，不能用于分析；代码已修正并有非零断言。详见 [实验报告](../experiments/2026-12-06_correlation-spectrum/README.md)。本项保留在 DEV。


<a id="sec-2.2.11.8"></a>
##### 2.2.11.8 单边低谱势：只抬升低特征值，不惩罚高能方向（2026-12-06，候选实验）

**动机与非目标。** B=1/g=4 的逐损失梯度探针显示，在线表示出现中心化能量瞬态时，gauss 谱势和高阶项会产生远大于 recon/JEPA 的梯度；但同一时刻图像也可能从极低块内能量突然出现少数主导方向。双边 gauss 同时惩罚 λ<1 与 λ>1，可能把“从塌缩中分化出的大方向”再次压回。单边低谱势只保留对低谱的压力，不惩罚高能方向，用来检验“低谱反塌缩是否必须依赖向 λ=1 的双侧回拉”。它**不**以限制能量膨胀、降低协方差非对角、改善跨模态配对或训练稳定为已证目标。

**定义与零集。** 对 \(\Sigma=C/n\) 的非负特征值 \(\lambda_i\)，取

\[
\rho_-(\lambda)=\bigl[\operatorname{relu}(1-\lambda)\bigr]^2,\qquad
L_-=\frac1d\sum_{i=1}^d\rho_-(\lambda_i). \tag{L8.1}
\]

因此 \(\lambda\le1\) 时 \(\rho_-=(\lambda-1)^2\)，\(\lambda\ge1\) 时 \(\rho_-=0\)。在 \(d>0\)、有限非负谱上：

\[
L_-\ge0,\qquad L_-=0\iff \forall i,\ \lambda_i\ge1. \tag{L8.2}
\]

特别地，\(\lambda=0\) 时 \(\rho_-(0)=1\)，所以任何低谱/零谱方向仍产生正损失；但零集包含 \(\lambda_i>1\) 的高能谱，**不是** \(\Sigma=I\)，也不是各向同性。它不替代去相关、能量上限、高阶分布、score/escape 或语义对齐机制。

**导数与梯度边界。** 对 \(0\le\lambda<1\)，\(\rho_-'(\lambda)=2(\lambda-1)<0\)；对 \(\lambda>1\)，导数为 0；在 \(\lambda=1\) 处左右导数均为 0，故该平方 hinge 在 1 处可微且导数为 0。该结论只是**标量谱导数**，不等于 \(dL/d\Sigma\)、\(dL/dX\) 或编码器参数梯度非零。eigh 在重根处的次梯度、fp32 转换、M̄ 历史 detach、当前块梯度局部性及编码器 Jacobian 仍需分别核对。精确常数表示在 \(X(t)=X+tV\) 下 \(C(t)=t^2C(V)\)，所以 \(dC/dt|_{t=0}=0\)，单边谱势同样不能从精确常数点独立提供一阶逃逸。

**小 batch 与实现边界。** 沿用 \(n\ge2,d\ge2\) 才计算的现有协议；\(n\) 是有效 token 行数而非独立样本数，B=1/g=4 的部分窗口梯度不等于最终完整窗口联合梯度。\(n<d+1\) 时完整 \(\Sigma\succeq I\) 一般不可达，结构性正损失不能直接解释为训练失败；本候选不使用 epsI 伪造满秩。实现复用 `eigvalsh` 与 fp32 路径，不新增可学习参数、M̄ 槽位或 checkpoint 状态，成本与 Bures/logsq 同族；GPU 友善性需记录实际 step time，不能仅凭算子名称宣称无开销。

**Lean 证据。** `LowerSpectralPotential.lean` 已证明非负、零集 \(\forall i,1\le\lambda_i\)、\(\rho_-(0)=1\)、\(\lambda\le1\) 时与 gauss 相等以及高能侧为零。未形式化矩阵谱接口、eigh 反向、完整参数梯度、小 batch 可达性、DDP、训练收敛或任何实验收益。

**实验门禁与短程裁决。** 该项先作为 `spectral_reg="lower"` 的可选 kind，默认仍为 `gauss`。与默认 escape/higher/recon 并行时，必须同时报告总梯度、逐模态谱梯度、W/B 能量、std/dead、JEPA/cross_pred、主任务、step time 和固定 held-out 候选/source/pooled 探针。若只有谱损失下降或梯度峰值下降，而能量、预测或配对恶化，不能判为成功；若高能瞬态仍由其他损失放大，也不能声称该目标根治了尖峰。

2026-12-06 的 0.3B/B=1/g=4/30 步单 seed 实验未通过该门禁：step14 仍出现 `grad_norm≈86.6` 与图像中心能量≈0.53，JEPA/cross_pred 另有大幅波动；step30 图像 window `std_med=0.0184`、dead(<0.02)=55.08%，PR≈2.0 但绝对能量很低，文本 window PR≈1.2。32 候选 context top-1=1/32、pooled top-1=1/32，source 无正确源优势。因此不延长到 100 步、不转默认；这只是否定当前配方的短程收益，不证明所有单边下界或其他权重无效。详见 [单边低谱实验报告](../experiments/2026-12-06_lower-spectral/README.md)。

同日的单因子消融进一步显示：只关 higher 后最大 `grad_norm≈94.7`，只关 gauss 后仍≈59.6；前者图像 window PR≈1.2，后者虽把图像 std median 抬到≈0.429，但 PR≈1.1。故不能把尖峰或低秩单独归因于 higher/gauss 任一项，也不能把绝对能量恢复等同于有效秩恢复。详见 [放大器消融报告](../experiments/2026-12-06_amplifier-ablation/README.md)。


<a id="sec-2.2.11.9"></a>
##### 2.2.11.9 分组残差谱形：within-W / 位置 q 的 PR 铰链与能量覆盖门（2026-12-06 推导，2026-12-07 默认关闭接入）

> **状态：DEV / 候选实验已接线，默认全部关闭；尚无 GPU 训练收益证据。** 当前默认 `gauss=0.3`、`escape=0.5`、`higher=0.1` 不变。`token_within_pr_weight`、`token_pos_pr_weight`、`token_within_energy_weight`、`token_pos_energy_weight` 默认均为 0；共享 `r_goal=4`、`eps=1e-12`、`tau_W=1`、`std_eps=1e-6`、`gate=False`。已有证据：`MinimumParticipationRatio.lean` 的非负、尺度不变与零集定理；`RankDeficiencyMemory.lean` 的序列 \(W\) 秩界；`PositionPooledSpectral.lean` 的位置 \(q\) 自由度与 pooled 秩界；`MbarSpaceUnification.lean` 的 Chan/V6 合并恒等式。新增 `GroupedSpectralShape.lean` 已证活跃/非活跃 PR 方向导数、矩阵收缩、容量算术、一般 \(W=uu^\top\) 在 \(N>0,u\ne0\) 下的 \(H_{\rm PR}u=u^\top H_{\rm PR}=0\)（任意目标、不要求铰链活跃）、满维均匀非零谱 \(W=wI\) 在 \(d>0,w\ne0\) 下的 \(H_{\rm PR}=0\)、对称幂等投影在 \(Pu=u\) 下的 \(H_{\rm PR}u=u^\top H_{\rm PR}=0\)（含 \(F(P)=\operatorname{tr}P\) 的独立引理）、三维秩 1 witness 与能量坐标导数；`ChanCurrentGradient.lean` 已证任意 `nA,nB,d`、固定历史与对称 D 的当前块 Chan 方向导数。**仍未形式化**：\(c=1/r\) 折点、G2 整数恒等式、完整 Fréchet/PSD/eigh 接口、一般谱分解到投影表示的转换、autograd、真实 token/编码器参数 Jacobian、DDP 通信或训练收敛。当时远程 Torch 已通过 12 个聚焦测试及既有 129 个 `test_memory_and_losses`（该文件后来已精简为核心冒烟，上述历史专项用例的完整版本见 Git）；这不是 GPU 短训或效果验证。

**1. 问题与非目标。** 全局 \(C\) 混合了序列内变化、序列均值差和内容位置模板。即使全局谱的 PR 很高，也可能主要由共同位置均值或少数序列均值贡献；反之，序列内 \(W\) 的集中更直接描述“单条序列内部的位置状态是否只沿少数方向变化”，位置 \(q\) 的残差则描述“同一内容序号跨样本是否变化”。对图像 patch，q 是有效内容的排列序号，不自动等于跨图语义部位；对文本，q 也只是有效 token 序号，不是句法/语义角色。图像与文本分别统计 q，不建立跨模态 q 对应。

本候选的 **PR 主项只约束已有分组残差能量的相对集中程度**；可选 \(L_{E,W}\) 另提供逐坐标绝对能量下限，但两者都不保证：

- 从精确常数中创造变化，或恢复已经消失的全部绝对能量；
- 让精确秩 1 的 PR 项自行产生新方向；
- 证明语义对应、跨模态配对、样本独立性或泛化；
- 替代全局 escape、冻结锚、score/非居中参考或任务损失。

先前全局 MPR 与迹归一化实验已出现“PR 上升但 std/dead 恶化”，所以不能把 \(W\) 或 \(P_q\) 的 PR 上升单独判为反塌缩成功。

**2. 统一分组定义。** 对任一grouping \(a\in\mathcal A\)，\(a\) 是序列 \(g\) 或内容位置 \(q\)。组 \(a\) 有 \(n_a>0\) 个有效 token 行 \(z_{ai}\in\mathbb R^d\)，定义

\[
\mu_a=\frac1{n_a}\sum_{i=1}^{n_a}z_{ai},\qquad
C_a=\sum_{i=1}^{n_a}(z_{ai}-\mu_a)(z_{ai}-\mu_a)^\top .
\]

令 \(\mathcal A_+=\{a:n_a>0\}\)、\(A=|\mathcal A_+|\)、

\[
N=\sum_{a\in\mathcal A_+} n_a,\qquad
\nu=\sum_{a\in\mathcal A_+}\max(n_a-1,0)=N-A,\qquad
W_{\mathcal A}=\sum_{a\in\mathcal A_+} C_a .
\tag{G1}
\]

空组不进入 \(A,N\)，其 \(C_a=0\)。这里 \(\nu\) 是中心化的代数自由度上界，不是独立 token 数，也不是 PR 的无偏样本量分母。序列分组与位置 \(q\) 分组都是对同一批有效 token 行的划分，因此各自都有 \(C_{\rm global}=W_{\mathcal A}+B_{\mathcal A}\)，但两个 \(B_{\mathcal A}\) 的含义不同，不能混写；对跨 microbatch 合并的 \(q\)，恒等式属于同一 rank-local 样本并集，不能直接套到 DDP 全局 \(C\) 上。

由逐组秩界与矩阵高度 \(d\)，有

\[
\operatorname{rank}W_{\mathcal A}
\le \sum_a\min(d,n_a-1),\qquad
\operatorname{rank}W_{\mathcal A}\le d,
\]

从而得到可由 \(N,A\) 直接计算的统一容量上界

\[
\boxed{\;
\operatorname{rank}W_{\mathcal A}\le r_{\max}:=\min(d,\nu).
\;}
\tag{G2}
\]

这里有计数恒等式
\[
\min\!\left(d,\sum_a\min(d,n_a-1)\right)=\min(d,\nu).
\]
若 \(\nu<d\)，所有 \(n_a-1<d\)，逐组截断之和就是 \(\nu\)；若 \(\nu\ge d\)，要么某组 \(n_a-1\ge d\) 使截断项至少为 \(d\)，要么所有组都未截断而总和为 \(\nu\ge d\)。因此 pooled 秩上界只需 \(N,A,d\)，但它仍只是**上界**。不同组的特征方向可以重叠，实际秩可能远小于它；它不是必须达到的秩，也不是 PR 的归一化分母。现有 q 代码的 `r_q`（先逐组截断再求和、最后再与 \(d\) 取 min）与 `r_pooled=min(d,ν)` 在精确整数计数下应相等；PR 实现统一显式使用 `r_pooled`，避免浮点计数或未来改口径造成歧义。对序列分组，\(A=G\) 为非空序列数；对位置分组，\(A=Q\) 为至少一个观测的非空内容位置数，\(\nu=N-Q\)，且 q 是有效内容序号而非 pad 后的物理下标。至少两个观测的位置数 \(L_2=|\{q:n_q\ge2\}|\) 也不等于 Q，不能用 \(L_2\) 替代 Q 计算 \(\nu\)。

**3. 能量与谱形分开。** 为保持与现有 token 能量口径一致，取

\[
\Sigma_W=\frac{W_{\mathcal A}}N,\qquad
T=\operatorname{tr}\Sigma_W,\qquad
S=\|\Sigma_W\|_F^2=\sum_i\lambda_i^2,\qquad
\mathrm{PR}_W=\frac{T^2}{S}.
\tag{G3}
\]

\(N\) 是同一分组样本并集的 token 行数，不是独立序列数；\(\nu\) 只用于证据和秩门槛。改用 \(W/\nu\) 会整体缩放 \(\Sigma_W\)，不改变 PR/TN，但会改变绝对能量、\(\tau_W\) 的含义和矩阵梯度尺度，二者不得混写。现有 `_position_spectral_term` 的 rank-adaptive 损失采用 \(W/\nu\)，本节 PR 与能量覆盖采用 \(W/N\)；复用其 \(W,n_q,\mu_q\) 聚合不等于复用其归一化。

序列 window 还有独立的计数口径：若 \(W,G\) 取自 `query_sequence_decomposition(scale="window")`，\(N\) 必须取同一 window 槽的 \(n\)，不能取 `calib⊕window` 的 \(n_{\rm tot}\)，也不能取 EMA 的分数 \(n_\alpha\)。window 是不相交完整序列的精确并集；EMA 的 \(W_\alpha,G_\alpha,N_\alpha\) 是指数混合摘要，本节不把它当作真实有限分组样本，也不据此计算 \(\nu=N-G\) 或当前块导数。

逐坐标 within 标准差与能量覆盖量定义为

\[
\sigma_{W,j}
=\sqrt{\max\!\left(\frac{W_{jj}}N,0\right)+\epsilon_{\rm std}},
\qquad
q_\sigma=\frac1d\sum_{j=1}^d
\min\!\left(\frac{\sigma_{W,j}}{\tau_W},1\right),
\qquad \tau_W>0.
\tag{G4}
\]

其中 \(\epsilon_{\rm std}>0\) 是数值保护，不是真实方差。令 \(\sigma_\epsilon=\sqrt{\epsilon_{\rm std}}\)，则所有坐标都有 \(\sigma_{W,j}\ge\sigma_\epsilon\)，且 \(q_\sigma\ge\min(\sigma_\epsilon/\tau_W,1)\)。所以 \(q_\sigma\) 是**带数值底噪的平均覆盖率**，不是严格的活跃坐标比例；当 \(\sigma_\epsilon\) 接近或高于 \(q_0\tau_W\) 时，门可能在 \(W=0\) 时仍开启。标定时必须满足 \(q_0>\sigma_\epsilon/\tau_W\)，或者另用不含 epsilon 的 \(W_{jj}/N\) 计算门控；实现还须防止 \(\tau_W\le0\)、\(q_1\le q_0\)。\(q_\sigma\) 只能识别坐标边际能量覆盖，不能识别这些能量是否落在少数相关方向上，也不能替代 PR。

可选的 within 逐维能量铰链为

\[
L_{E,W}=\frac1d\sum_j\operatorname{relu}(\tau_W-\sigma_{W,j}),
\tag{G5}
\]

它与全局 escape 同形，但只观察分组内 \(W\)，不包含 \(B_{\mathcal A}\)。\(\tau_W\) 是独立的 within 能量阈值；中心化去掉了位置/序列均值，不能未经标定就把全局 \(\tau=1\) 当作 within 健康标准。首轮若为了复用尺度而暂取 \(\tau_W=1\)，必须同时记录 \(g_\sigma\) 的实际开启率，因为门控可能长期为 0。是否启用 \(\eta_E\)、\(\tau_W\) 与门控参数必须在实验前固定；若 \(\eta_E=0\)，不能声称该实验臂有独立的 within 能量安全保证。若 \(\eta_E>0\)，能量项本身不乘 \(g_\sigma\)，因此零迹/空分组时不能靠 \(q_\sigma\) 门控把它静默成“健康”；其 \(n<2\)、\(\nu=0\)、非有限与 sqrt 边界必须单独定义。最小实验若只启用 PR 项，可令 \(\eta_E=0\) 并完全不计算能量损失，但仍可记录 \(T,q_\sigma\) 作为诊断。

**4. 首选谱形：固定目标的单侧 PR 铰链。** 预先选定 \(r_{\rm goal}\ge2\) 与可选上限 `r_cap`，令 \(2\le r_{\rm goal}\le\min(d,r_{\rm cap})\)。这里的“可达”仅指容量上界允许，不表示该目标在当前数据上可优化。训练门按以下**优先级**判定，避免同一状态被重复归类：

1. 任一所需计数、矩或 \(T,S\) 非有限：`NON_FINITE`，返回连接输入的精确零（若输入本身非有限，不能用 `x.sum()*0` 制造第二个 NaN；应使用独立零常量并向上游报告）。
2. \(N=0\)、\(A=0\) 或 \(\nu<2\)：`INSUFFICIENT_DF`，精确零；\(N>0\) 但 \(T\le\epsilon_T\)：`INVALID_ZERO_TRACE`，精确零。
3. \(\nu\ge2\) 但 \(r_{\max}=\min(d,\nu)<r_{\rm goal}\)：`TARGET_UNREACHABLE`，精确零，不降低目标。
4. 其余为 `ACTIVE_CAPACITY`，计算 \(c,h,L_{\rm PR,W}\)；这只表示公式有定义且容量门通过，不表示 \(h>0\) 或当前梯度非零。

\(T\le\epsilon_T\) 与 \(T>0\) 的数学零集要分开：数学推导可对任意 \(T>0\) 写公式，实现中的 \(\epsilon_T>0\) 是数值旁路。非有限检查不能只看 \(T\)，还要看 \(W,S\)；对称化只用于数值误差，不得把明显非对称或非 PSD 的输入静默当作合法协方差。在有效点定义

\[
c=\frac{S}{T^2}=\frac1{\mathrm{PR}_W},\qquad
h=\left[c-\frac1{r_{\rm goal}}\right]_+,
\qquad
L_{\rm PR,W}=h^2.
\tag{G6}
\]

若使用能量覆盖门，则

\[
g_\sigma=\operatorname{sg}\!\left(
\operatorname{clip}\frac{q_\sigma-q_0}{q_1-q_0},0,1
\right),\qquad 0\le q_0<q_1\le1,
\]

\[
\boxed{\;
L_{\mathcal A}=\eta_E L_{E,W}
+\beta\,g_\sigma L_{\rm PR,W}.
\;}
\tag{G7}
\]

`sg` 表示 stop-gradient；门控值不参与反传，也不改变 (G9)–(G10) 中已有的 PR 导数。固定 \(g_\sigma\) 时，它只把 PR 损失及其梯度整体乘以该标量。\(q_0,q_1,\beta,\eta_E,r_{\rm goal}\) 尚未标定，不应从一次训练曲线中事后选择。最小对照可保持全局 gauss/escape/higher 不变，只新增 \(\beta\)，并令 \(\eta_E=0\)、显式设置 \(g_\sigma\equiv1\) 来关闭能量覆盖门；\(q_0=0,q_1=1\) 只是另一种随 \(q_\sigma\) 变化的软门，不等于关闭。若同时设 \(\eta_E>0\)，归因时必须承认存在两个新项。这里的能量门是**可选的弱能量保护**，不是理论保证：当 \(\sigma_W\) 普遍很小时它会压低 PR 项，但“门关闭”不等于谱形已恢复，也不保证后续不会发生能量坍塌。

**零集与尺度。** 对正谱 \(T>0\)，复用 `MinimumParticipationRatio.loss_eq_zero_iff_pr_ge`：

\[
L_{\rm PR,W}=0
\iff \mathrm{PR}_W\ge r_{\rm goal}
\iff c\le1/r_{\rm goal}.
\tag{G8}
\]

整体缩放 \(W\mapsto cW\)（\(c>0\)）不改变 \(c\) 或 \(L_{\rm PR,W}\)。因此 \(L_{\rm PR,W}=0\) **不要求** \(W/N=I\)，也不要求绝对能量为 1；它只表示相对集中度达到预设下限。\(r_{\rm goal}=1\) 时任意非零 PSD 谱都满足 PR≥1，故不提供形状压力；\(r_{\rm goal}>d\) 对任意 \(d\) 维谱不可达。

不建议使用 \(r_*=\min(r_{\rm goal},r_{\max})\) 在样本不足时自动降低目标：那会在一个 optimizer window 内移动目标，并可能把“达到宽松的秩上界”误当成恢复。样本不足时应旁路，而不是宣称成功。还需区分容量上界与实际秩：\(r_{\max}\ge r_{\rm goal}\) 只表示目标没有被样本计数直接排除；若实际达到 \(\mathrm{PR}_W\ge r_{\rm goal}\)，则由非负谱上的 Cauchy–Schwarz 不等式 \(\mathrm{PR}_W\le\operatorname{rank}\Sigma_W\)，必有 \(\operatorname{rank}\Sigma_W\ge r_{\rm goal}\)（\(r_{\rm goal}\) 非整数时，整数秩至少为 \(\lceil r_{\rm goal}\rceil\)），但实际秩足够大并不蕴含 PR 达标。该结论只说明线性二阶秩，不说明非线性信息、语义覆盖或跨模态对应。

**5. 与其他谱形构造的取舍。**

- 迹归一化 \(L_{\rm tn}=(dS-T^2)/((d-1)T^2)\) 等价于要求 PR 接近 \(d\)，没有“达到有限目标即停止”的区间；本候选的 \(r_{\rm goal}<d\) 更适合允许自然各向异性。
- top-1 铰链 \([\lambda_1/T-1/r_{\rm goal}]_+^2\) 只惩罚单一尖峰，可能漏掉第二、第三方向垄断，且需要 eigvalsh 及其重根次梯度；PR 只用 \(T,S\)，无需特征分解，故作为首选。
- rank-adaptive 单位谱 \((S-2T+r)/r\) 不是纯谱形项：它要求所选支撑上的特征值接近 1，并受绝对能量影响。除非明确要恢复单位谱，否则不把它与 PR 混写。
- 位置等权 \(\frac1Q\sum_qC_q/n_q\) 或序列等权 \(\frac1G\sum_gC_g/n_g\) 是不同统计量。当前 pooled \(W=\sum C_a\) 是按组内 token 数加权；变长文本不能把它称为“每序列/每位置等权”。

**6. 矩阵与当前 token 梯度。** 在 \(T>0\)、铰链活跃 \(h>0\) 时，

\[
\frac{\partial c}{\partial\Sigma_W}
=\frac{2}{T^2}\left(\Sigma_W-\frac ST I\right),
\]

\[
\boxed{\;
H_{\rm PR}:=\frac{\partial L_{\rm PR,W}}{\partial\Sigma_W}
=\frac{4h}{T^2}
\left(\Sigma_W-\frac ST I\right).
\;}
\tag{G9}
\]

当 \(h=0\) 时铰链的一阶导数为 0；在 \(c=1/r_{\rm goal}\) 处平方 hinge 可微且导数为 0。由于 \(\Sigma_W=W/N\)，有 \(\partial L/\partial W=H_{\rm PR}/N\)。若再乘模态权重 \(\beta\)、门控 \(g_\sigma\)、PAC/Adapt-M5 缩放或 DDP `world_size`，它们只按既定组装顺序乘到最终标量及其梯度上，不改变 (G9) 的矩阵方向。

可选能量项采用与全局 escape 相同的**未平方** relu hinge。对 \(W_{jj}/N>0\)、\(\sigma_\epsilon<\sigma_{W,j}<\tau_W\) 的活跃内部坐标，有

\[
\frac{\partial L_{E,W}}{\partial W_{jj}}
=-\frac{1}{2dN\sigma_{W,j}},
\qquad
\frac{\partial L_{E,W}}{\partial W_{jk}}=0\ (j\ne k),
\tag{G11}
\]

而 \(\sigma_{W,j}>\tau_W\) 时该坐标导数为 0；\(\sigma_{W,j}=\tau_W\) 是线性 hinge 的折点，左右导数不同，不能套用活跃段公式。\(W_{jj}=0\) 位于 `max(...,0)` 的边界，(G11) **不声称该点存在唯一经典导数**；对精确 PSD 的 \(W\)，第 \(j\) 行/列为零，该坐标的组内残差也为零，因此无论采用哪一个有限的对角次梯度，经下式得到的该坐标 token 方向仍为零。数值负对角走 `max=0` 分支，不能把它解释成健康能量。还要注意 \(W_{jj}/N\to0^+\) 时 (G11) 的绝对值按 \(1/\sigma_{W,j}\) 增长，\(\epsilon_{\rm std}\) 同时决定有限底噪和最大斜率，必须纳入梯度裁剪与测试。

令 \(D_E\) 为非边界活跃坐标上的 \(\partial L_{E,W}/\partial W\)，则 \(D_E\) 为对角矩阵，当前完整组内行的直接梯度为 \(2(x_{ai}-\mu_a)^\top D_E\)；其第 \(j\) 个坐标为 \(-r_{ai,j}/(dN\sigma_{W,j})\)。若总目标为 \(\eta_E L_{E,W}+\beta g_\sigma L_{\rm PR,W}\)，在相同 \(N,\mu_a\) 下把 \(A/N\) 替换为 \(\eta_ED_E+\beta g_\sigma A/N\) 即可；能量项与 PR 项必须使用同一分组、同一 \(N\)，否则不能直接合并这个梯度表达式。若改用平方 hinge \([\tau_W-\sigma_{W,j}]_+^2\)，(G11) 才会额外出现 \(2(\tau_W-\sigma_{W,j})\) 因子，不能与本式混用。

若当前块中的组均值为 \(\mu_a\)，历史块 detach，且该组完整属于当前可微块，则当前行 \(x_{ai}\) 的直接梯度为

\[
\boxed{\;
\frac{\partial L_{\rm PR,W}}{\partial x_{ai}}
=\frac{2}{N}(x_{ai}-\mu_a)^\top A.
\;}
\tag{G10}
\]

对序列 \(W\)，\(\mu_a=\mu_g\)，不同序列之间没有全局 Chan 均值交叉项；若同一序列被拆到两个 microbatch，不能直接相加其 \(C_g\)，必须先保存并合并未完成序列的 \(n_g,\mu_g\)。

对位置 \(q\)，设历史块 \(A\) 与当前块 \(B\) 在该 q 的计数、均值分别为 \(n_A,\mu_A\) 与 \(n_B,\mu_B\)，合并均值为 \(\mu_q\)。令

\[
n=n_A+n_B,\qquad
\delta=\mu_A-\mu_B,\qquad
W_q=W_A+W_B+\frac{n_An_B}{n}\delta\delta^\top .
\tag{G12}
\]

历史 \(W_A,\mu_A\) detach，\(n_A,n_B\) 与有效 mask 不随表示变化。对任意对称矩阵 \(D=\partial L/\partial W_q\)（PR 时 \(D=H_{\rm PR}/N\)，能量时 \(D=D_E\)），当前块第 \(i\) 行的导数仍可统一写为

\[
\frac{\partial L}{\partial x_i}
=2(x_i-\mu_q)^\top D
=2\left[(x_i-\mu_B)-\frac{n_A}{n}\delta\right]^\top D .
\tag{G13}
\]

因此 (G10) 中的 \(\mu_a\) 是**Chan 合并后的 \(\mu_q\)**，不只是当前块均值。历史 \(\mu_A\ne\mu_B\) 时，即使当前 q 内 token 完全相同，也可能经均值差项获得梯度；但若合并后的 \(W_q\) 已精确秩 1，所有 \(x_i-\mu_q\) 仍落在主方向，PR 梯度依旧为零。若 \(\mu_A=\mu_B\) 且当前 q 内常数，则 (G13) 为零。上述公式也是 float64 数值梯度测试的直接依据；多 microbatch 累积时，每次调用的历史侧是此前 detach 的部分窗口，故各次梯度一般不等价于对最终完整窗口一次性求导。

**零梯度 witness。** 若当前所有残差 \(r_{ai}=x_{ai}-\mu_a\) 都满足

\[
\left(\Sigma_W-\frac ST I\right)r_{ai}=0,
\]

则 (G10) 为零。特别地，若 \(W\) 的非零特征值在其 \(k\) 维支撑上全部相等，且当前残差都落在该支撑内，则 \(S/T=\lambda\)，而 \(\Sigma_W-\lambda I\) 在支撑上为零。精确秩 1 是其特例：此时 \(h=(1-1/r_{\rm goal})_+>0\)，但当前残差沿唯一主方向，故一阶 \(Z\) 梯度为零。

所以“\(\rho'(0)\ne0\)”“\(L>0\)”“\(H_{\rm PR}\ne0\)”都不能推出当前 token/编码器参数会被推向新方向。PR 项只能在已有非均匀弱谱或新的均值差通道上重新分配压力；精确常数点仍需非居中锚、score 或其他独立逃逸机制。

**能量项不是 PR 的秩 1 零梯度项。** 若 \(\Sigma_W=\lambda uu^\top\) 且 \(\|u\|=1\)，则 \(S/T=\lambda\)，从而 \(H_{\rm PR}u=0\)；\(H_{\rm PR}\) 本身通常并不为零，它在正交方向可以非零，但当前残差 \(r_i=a_i u\) 收缩不到这些方向。逐坐标 \(D_E\) 一般不是 \(I\) 的倍数，且 \(r_i=au\) 时 \(r_i^\top D_E=a\,u^\top D_E\) 通常不平行于 \(u\)。因此 \(L_{E,W}\) 在秩 1 点可能给出离开现有主方向的坐标梯度。不过所有当前残差仍满足 \(\sum_i r_i=0\)，单步线性化只能改变它们的坐标/方向；它不保证一步增加矩阵秩，也不保证优化后 PR 提高。若所有组内残差精确为零，任何基于 \(W\) 的中心化损失仍没有当前表示梯度。

**7. 小 batch、复用边界与状态。**

- **序列 \(W\) 首阶段（当前 microbatch）**：直接复用 `token_within_between(z,valid)` 返回的可微 `Cw,n,g,counts`，令 \(W=Cw,N=n,A=g,\nu=\sum_g\max(n_g-1,0)\)。现有 `token_within_weight>0` 已走这条可微路径，但其 rank-adaptive 公式和 \(r_w\) 不等于本节 PR。严格 \(B=1,g=1\) 时，只要该序列有多个有效 token，\(W=C\) 仍可非零，\(G=1\) 只使 \(B_{\rm seq}=0\)；若每条序列只有一个有效 token，则 \(\nu=0,W=0\)，必须旁路。此处的 \(g\) 是非空序列数，不是梯度累积次数；为避免混淆，代码/日志应使用 `A_seq` 或 `G_seq`。
- **序列 \(W\) 后续阶段（optimizer window）**：v3 M̄ 已保存 `window_W/window_G/within_valid`，但 `query_sequence_decomposition` 返回 **detach** 矩阵，不能直接作为训练损失。若需要跨 microbatch 的可微 W 目标，必须在每次 `observe` 内保留当前 `Wb` 的计算图，只 detach 历史 `Ws`，或在 `forward_losses` 中单独维护“历史 detach + 当前可微”的 W 状态；不能把现有只读 all-gather 的 `Wb.detach()` 直接反传。window 的 \(N\) 取同一 window 总矩计数，\(G\) 仅在 `within_valid=True` 时使用；旧 checkpoint 或扁平行观察导致 unknown 时必须精确旁路。完整序列不得跨 microbatch/rank 被截断后再声称 W 可直接相加。
- **位置 \(q\)**：复用 `position_centered_diagnostics(..., differentiable=True)` 的 rank-local step window、\(n_q,\mu_q,W\) 和 Chan 合并；其 q 由 `content_position_ids(valid)` 生成，mask token 仍 valid，pad 不进入。严格 \(B=1,g=1\) 时每个内容位置至多一个观测，\(Q=N,\nu=0,W=0\)，无谱形或位置内能量梯度。\(B=1,g>1\) 后才逐步出现跨样本位置残差；历史 detach、当前块保留梯度，逐次部分窗口优化不等价于最终完整窗口联合梯度。现有状态由 `_reset_ac_buffer()` 每 optimizer step 清空，不进入 M̄ checkpoint。
- **DDP 首选协议（已按此接线）**：首阶段序列 W 使用各 rank 当前 microbatch 的完整序列统计，经现有 `escale` 做图像/文本 PAC/Adapt-M5 缩放，但作为 rank-local 项**不乘 `world_size`**；q 保持现有 **rank-local** 窗口，不做 all-gather、图像/文本等权平均、不乘 `world_size`，也不把该 q 的 W/N 与全局 \(C\) 拼成恒等式。这与旧 `token_within` 仍乘 `world` 的既定协议不同，二者不得混用。DDP 的参数梯度仍由后端同步，但各 rank 的新损失是各自样本/序列窗口的函数。空 rank 不得伪造 q 观测；当前实现的空序列/空 q 走精确零，但**尚未做真实多 rank 空 rank 通信测试**。若未来改为全局 q，必须在同一通信序列 all-gather 各 rank 的 \(n_q,\mu_q,W_q\)，按 (G12) 合并，本 rank 当前块可微、其他 rank detach，并重新推导权重、计数和空 rank 语义。
- **checkpoint**：首阶段两者都可只存在于当前 microbatch 或每 step 重置的 window/diagnostic 状态，不修改 `MEMORY_FORMAT_VERSION`。若要把位置 q 纳入跨 step 恢复，则需新增 \(n_q,\mu_q,W_{\rm total},Q,\nu,\)known 与格式迁移；旧 checkpoint 缺少这些字段时必须标 unknown，不能补零后声称精确 \(P_q\)。不建议一开始把 q 纳入 fast/slow EMA，也不对 EMA 的分数 \(N,G\) 使用 (G1) 的整数自由度公式。

位置 q 的存储为每模态 \(O(Q_{\max}d+d^2)\)，不是 \(O(Qd^2)\)：只需逐位置均值 \(n_q,\mu_q\) 和一个聚合 \(W\)。若改为位置等权，则 V5 已证明仅靠这些聚合量不够，必须保存逐位置 \(W_q\)，存储升为 \(O(Qd^2)\)，不作为首选。

**8. GPU 成本与三档。** 不新增可学习参数，也不改变编码器宽度。当前块按组求均值可用 mask/index_add/分段归约，再将所有有效行减去所属组均值，做一次 \(O(Nd^2)\) Gram；反向需保留中心化输入或等价的 \(X_c\) 与对称矩阵，额外激活/临时量为 \(O(Nd+d^2)\)，而不是只保存一个标量。q 合并的均值差项为 \(\Delta^\top\operatorname{diag}(n_An_B/N)\Delta\)，成本 \(O(Qd^2)\) 而非 \(Q\) 次特征分解。PR、\(T,S,q_\sigma\) 均为 \(O(d^2)\) 或 \(O(d)\)，无需 `eigvalsh`，也没有重根处 eigh 反向问题。

以 token 空间实际维度计，tiny \(d=64\)、small \(d=128\) 的单个 fp32 \(W\) 分别约 16 KiB、64 KiB；0.3B/1B/7B 预设的 \(d=256/512/1024\) 对应单个 fp32 \(W\) 约 256 KiB/1 MiB/4 MiB（均不含 autograd 多份临时矩阵、q 均值与 DDP 缓冲区）。这里的 0.3B–7B 是模型总参数档位，不表示 token 维度等于 hidden 宽度。序列首阶段复用当前 \(C_w\)，不增加跨 step 矩阵；q 窗口另有一份聚合 \(W\) 和 \(O(Qd)\) 均值。若序列后续同时保留全局/窗口/EMA 多份 W，必须按实际槽位重复计算，不能只报一份。

tiny/small 用 float64 验证合并和梯度，并以 CPU 几分钟内的冒烟为正确性目标；0.3B–7B 共用同一配置字段与算子路径，但需按实际 \(d,Q,N\)、DDP gather 和 autograd 临时张量报告峰值显存与 step time。不能把 tiny 的开销直接外推到更大 \(d\) 或逐层 q 统计；不默认对所有中间层复制 \(d^2\) 状态。若 `index_add`/scatter 在目标 GPU 上成为串行瓶颈，应改用已有 masked 矩阵乘或分段归约并实测；不能仅因公式是矩阵乘就宣称达到 FlashAttention 级效率。该候选不改变 attention，也不要求新的 GPU-only 扩展。

**9. 最小实验与预注册裁决。** 首个实验臂建议只选择一种分组（先序列 W 或先 q，不要同时叠加），保持全局 gauss/escape/higher 与 recon/JEPA/cross 不变，令 \(\eta_E=0\) 并显式固定 \(g_\sigma\equiv1\)（关闭能量覆盖门），固定 \(r_{\rm goal}\)（可从 4 或 8 中按预检谱选定，但选定后不得随 step/batch 调整）、\(\beta=0.05\) 作为**待校准起点而非推荐默认值**。注意 \(q_0=0,q_1=1\) 并不等于关闭门控，因为 \(q_\sigma\) 本身会随能量变化。若预检显示 PR 的 \(Z/\theta\) 梯度相对主任务小到不可达，应先停止并比较 \(\beta\) 尺度与梯度方向，而不是直接连加 TN/MPR/top1。第二臂才单独加入 \(\eta_E>0\) 或能量门，以分离“能量保护”和“谱形”贡献；\(\tau_W,q_0,q_1\) 必须由训练前的 checkpoint within 能量分布标定并冻结，不能在看到训练坍塌后逐次下调。

GPU 短程实验至少覆盖固定数据顺序与相同全局 batch 的对照，并联合报告：

- 分组内 \(T=\operatorname{tr}(W/N)\)、未归一化总迹 \(\operatorname{tr}W\)、\(q_\sigma\)、有效坐标 std/dead、实际 PR/top1/rank99、\(r_{\max}\) 与各状态 bypass 计数；
- 全局 C/W/B 能量及 held-out 图像/文本谱，不能只报告训练窗口 PR；
- PR 与能量项的 \(dL/dW,dL/dZ\)、代表性 \(\theta\) 梯度范数及其与 recon/JEPA/cross/gauss/escape 的余弦；
- JEPA/recon/cross、总 grad norm、非有限次数、峰值显存、step time；
- 固定 held-out 换图/文本任务、候选 source/own–other 或相应主任务指标。

若出现以下任一情况，按该配方的失败处理：within 或全局绝对能量持续下降、dead 上升；held-out 谱/主任务恶化；当前 \(Z/\theta\) 梯度实际为零或与主任务持续强冲突；只有训练窗 PR 上升而 held-out 无改善；开销不可接受。不得通过继续加权、堆 PR/TN/top1、动态降低 \(r_{\rm goal}\) 或增大 batch 来绕过这些否定证据。该裁决只覆盖所测分组、权重与短程配方，不证明所有 \(W/q\) 目标无效。

**10. 门禁完成度与未决项（2026-12-07）。**

1. **已证**：`GroupedSpectralShape.lean` 覆盖固定 \(N>0,r>0\) 的活跃/非活跃 PR 方向导数、\(H_{\rm PR}:(D/N)\) 收缩、容量算术与能量坐标导数；一般 \(W=uu^\top\) 的 \(H_{\rm PR}u=u^\top H_{\rm PR}=0\)（\(N>0,u\ne0\)）、任意 \(a u\) 零收缩、满维 \(W=wI\) 的 \(H=0\)（\(d>0,w\ne0\)）及均匀投影的支撑方向零收缩；三维秩 1 witness 给出 \(L=1/4\)、\(H e_0=0\) 与 token 零梯度。`ChanCurrentGradient.lean` 覆盖 (G13) 的任意 `nA,nB,d`、固定历史和对称 D；(G12) 另有 V6/`vnl_jointW_eq_mergedW` 可复用。
2. **仍待证**：\(c=1/r\) 折点、G2 整数恒等式，以及目标门优先级/零迹旁路的完整定理。正交投影定理直接使用 \(P^\top=P,P^2=P,Pu=u,u\ne0\)，并另证 \(F(P)=\operatorname{tr}P\)；它不声称 \(H\) 在正交补方向为零，也未形式化一般协方差谱到这些投影的谱分解。已有 Python 整数计数检查和 float64 数值 witness 不冒充 Lean。
3. **已测 Torch**：尺度不变、均匀谱零集、固定目标不降级、零迹/非有限/样本不足/不可达状态、rank-1 token 梯度、PR 有限差分、能量活跃段导数、q Chan 当前块有限差分、变长/缺失 q 与空 pad；真实 tiny 模型的 B=1 反向、严格 g=1、q 窗口累积/reset、旧位置谱共享同一次 Chan 合并、贡献对账、配置覆盖及 q 窗口不入 `state_dict`。远程 GPU 环境运行，非 CPU 本机。
4. **已测小 batch 更新/恢复**：tiny 模型 B=1、g=4 四次微批反向后执行梯度裁剪和一次 AdamW 更新，参数实际变化，梯度有限；q 窗口在 step 边界清空。临时 checkpoint 的模型权重、优化器状态与四个新权重配置已保存并恢复；严格 g=1 也执行了实际 SGD 更新。首阶段没有新增跨 step 持久状态，q 窗口不入 `state_dict`，因此这里验证的是现有模型/优化器恢复路径，不是“从断点继续 q 窗口”。
5. **未测**：多 rank 空 rank、真实 DDP 梯度同步、bf16 数值稳定性，以及训练入口的端到端 resume/优化器步序/RNG 恢复。这些应在首个多卡/长程实验前补齐；未完成前不得宣称 DDP、bf16 或端到端恢复协议已验证。
6. **训练前只读预检**：仍应先用现有参数化探针在保留 checkpoint 上比较全局/W/q 的 \(T,q_\sigma,\mathrm{PR},r_{\max}\) 与实际 \(Z/\theta\) 梯度，优先选择“有非均匀弱谱且当前残差非零”的对象。本轮没有运行新的 GPU 训练，也没有 checkpoint 效果结论。


**11. C134 百步训练结果（2026-12-09；默认仍 0，未通过）。** 只读预检先在 C66-LIF 的64个 eval 序列上确认文本单序列 \(W\) 的 PR/d≈0.0108、rank99≈8–9、top1≈0.52，\(\sigma_{W,q25}\approx0.116\)；图像 PR/d≈0.047、rank99≈76、\(\sigma_{W,q25}\approx0.323\)。因此选择 \(r_{\rm goal}=8\)、\(\tau_W=0.12\)，并固定 \(g_\sigma=1\)。正式臂在 C130 control（C103 pooled PR \(w=0.1\)、FIFO capacity=0）上只增加 `token_within_pr_weight=0.01`、`token_within_energy_weight=0.01`，其余主要参数不变；C66-LIF step100→新训练100步、0.3B、B=1/g=4、seed42。早期 pooled=0 的错误前缀在 step1 后中止并保留审计，未进入结果。

100步均完成，最终 `global_micro_step=400`，cfg 已回读；文本最小 \(\nu=10\)，故所有 step 容量允许 r=8，但64/64 eval 单序列由 top1>1/√8 可知 PR<8，目标并非“已有部分样本达标”。后50步 PR/energy raw 中位≈0.02054/0.00179，实际贡献≈0.000205/0.0000179；图像 PR 中位数约13.2、多数批次已高于 r_goal=8（故 h=0），且 energy 为0，文本是主要作用侧。within 项经 `escale`，早期文本系数另乘 \(1-p\)：step1/5≈0.065/0.091，名义 w=.01 的有效系数仅≈.00065/.00091；后50步 \(1-p\) 中位≈.498。最终 ckpt 的4个固定样本中，PR text-head/shared-core 梯度 L2 中位≈0.00142/0.00189，约为 recon 同路径的0.9%/1.0%，energy≈0.000241/0.000361；image-head=0，PR 与 total 方向弱且不稳。这是共享权重、PR+energy 联合臂，不是文本专属、两项分离或严格剂量扫描消融。

相对 C130 control，8组 CE32（skip0/32×valid/no-valid×context/allmask）的 paired margin 变化95% bootstrap CI 全部跨0；source16 两协议也跨0，pooled online top1 为 i2t=1/32、t2i=1/32。文本序列均值 PR 6.726→6.508、top1 0.314→0.344，全局 token PR 7.716→7.107；没有整体反塌缩改善。同64例训练前后的单序列 W：文本 PR/d 0.01084→0.01089、rank99 9→8、top1 0.5254→0.5242，trW/N 8.43→10.01、\(\sigma_{W,q25}\) 0.1158→0.1274；能量提高但谱形基本未改善。G=4/32 事后并集的文本 rank99 25→21、68→56，不能当作当前逐 microbatch 损失或跨 step 记忆的效果。

裁决：不转默认、不扫 \(w_{\rm PR}/w_E/r_{\rm goal}/\tau_W\)、不合并 g=4 W 后延长，也不据单 seed 结果否定所有序列内方法。C130 对照不是严格同 RNG 训练复放，C66→C134 前后比较包含全部损失的共同变化；小候选、decoder bf16 精度、相邻 eval 窗口和 token 相关性仍限制推断。完整数据见 [C134 报告](../experiments/2026-12-09_c134-token-within-spectrum/README.md)。

**13c. C165-decoder-reach 额外训练 decoder（2026-12-10；CE 可拟合≠源配对）。** C163同协议额外训练 text_decoder 82,385,408参数（lr6e-4，reader/image冻结），最终全局相对L2≈0.137。fit own CE 5.6048→5.2392（降.3657，大于C163/C164的约.122），但 other CE 5.6062→5.2330下降更多，margin +.00140→−.00623、top1 2/8→0/8、mean rank变差；同置换shuffle−own由+.00123变为−.00635。held-out 4例 own CE 6.7415→7.2483、margin−.00269、top1仍2/4。故decoder是此前固定集CE拟合的重要限制，但快速适应主要降低整体语言/训练分布CE而非正确源选择；zero-valid CE随decoder改变，不能与冻结decoder直接比较。不继续扫decoder lr/延长/扩容量，不把CE下降当对齐，也不否定完整生产多损失/更多数据下的可能收益。编号与并行c165-image-flow-validation以目录后缀区分。详见 [C165 decoder 报告](../experiments/2026-12-10_c165-decoder-reach/README.md)。

**13b. C164 额外训练 reader 的增量对照（2026-12-10；短程联合路径仍无配对收益）。** 在 C163 同8 train/4 held-out、20步 B=1/g=4、同 text-head/shared-core lr 与评价上，额外训练 `txt_from_img` 823,360参数（lr=2e-4，联合而非reader-only）。reader 最终全局相对 L2≈0.0190，确认梯度接通；fit own CE 5.60484→5.48169，而 C163→5.48279，额外仅约−0.00110 nats；margin 最终+.000762 vs C163+.001071，top1均2/8；shuffle−own 从初始+.00123变为−.00006，未建立正确源偏好。held-out own CE上升、top1 2/4，无泛化证据；6个空replaced微批按生产连接零。只否定该单一lr/20步/联合协议的显著改善，不证明reader无学习能力或decoder无需适配，不授权扫lr/延长/解冻decoder或新增源对比损失。详见 [C164 报告](../experiments/2026-12-10_c164-reader-reach/README.md)。

**13a. C163 固定对跨模态 CE 可达性与源特异性（2026-12-10；源存在≠配对）。** C66-LIF 同8个固定 train/4 held-out、20次 B=1/g=4，仅训练 text-head/shared-core，reader/image encoder/decoder 冻结；训练目标为生产 replaced_txt，评价为固定 odd-content 源矩阵。fit own CE 5.6048→5.4828，other 5.6062→5.4839，margin +.00140→+.00107，top1 2/8→2/8；同置换 shuffle−own 初始/最终仅+.00123/+.00168 nats，而全 invalid source 的 reader 零输出使 CE 约17–20且前后不变。故“非零源存在”显著影响 CE，但正确图像相对其他图像的特异性很弱；zero 大效应不是语义配对证据。held-out 仅4例，margin 表面转正来自 other CE 上升而 own CE 上升，不作泛化结论。20步×4中有4个空 replaced microbatch；生产 `text_reconstruction_loss` 已返回连接 logits/h 的精确零，探针初次直接 F.cross_entropy(empty) 失败后按同一零路径修正，不重抽、不跳过。无新损失/Lean，不据此增加 shuffle/zero 对比项；下一步若继续应隔离解冻 reader 或 decoder，而非把源存在检测当对齐。详见 [C163 报告](../experiments/2026-12-10_c163-crossce-reach/README.md)。

**12c. C162 PR/CE 的 Adam 预处理反事实（2026-12-10；历史状态决定更新几何）。** 对 C66-LIF 同4个固定 B=1 样本、text-head/shared-core 参数，使用独立 fp32 参数克隆和 AdamW，比较 PR（w=.09725）与 recon CE（w=.1）的单微批更新。恢复 step100 反量化 AdamW8bit 矩时，PR/CE 更新余弦中位 text-head +0.992、shared core +0.995，PR 更新在 CE 更新方向的平方能量中位约98.4%/99.0%；这主要说明共同历史动量/二阶矩主导，**不说明当前目标一致**。零矩 step=0 时更新余弦中位−0.116/−0.128、投影能量仅1.36%/1.77%，没有显著放大 C160 的弱负分量；更新与各自负梯度余弦 text-head≈0.73/0.70、shared≈0.41/0.41。未做 g=4 累积、裁剪、完整模型更新或更新后 CE，故不是 C158 的20步复现；restored 与 fresh 不可互相替代，也不支持 PCGrad/GRL、清动量或扫参。错误按 state_dict 数字键推断参数映射曾产生 NaN，已弃用并改为真实 optimizer load_state_dict 映射与有限性守卫。详见 [C162 报告](../experiments/2026-12-10_c162-adam-update/README.md)。

**12b. C160 PR 与文本/跨模态 CE 的同批梯度几何（2026-12-10；弱负分量而非大部分抵消）。** 在 C66-LIF 的 C155/C158 同8个固定 B=1 样本、初始 checkpoint 上，未加权原始损失梯度的 text-head PR−recon 余弦均值/中位为−0.227/−0.189（7/8为负），PR−cross-CE 为−0.101/−0.127（7/8）；shared core 分别约−0.107/−0.151（6/8）与−0.132/−0.166（7/8）。recon−cross-CE 多为弱正。但 PR 在单个 CE 方向上的投影能量 \(\cos^2\) 中位仅：text-head recon 3.61%、cross-CE 1.61%，shared core 2.32%/2.75%；单样本可升至约16–19%，也可不足1%。故不能声称 PR 大部分被 CE 抵消或直接梯度冲突解释全部 C158 恶化；余弦/投影不覆盖 Adam、动量、裁剪、多步非线性或参数因果，不授权 PCGrad/GRL/扫权。下一步若需要，应绑定真实优化器状态做 Adam 更新反事实。详见 [C160 报告](../experiments/2026-12-10_c160-gradient-conflict/README.md)。

**12a. C158 PR/CE/zero-decay 等步数对照（2026-12-10；非单纯优化器漂移）。** 为分离 C155 的 PR 方向与一般 AdamW 漂移，三臂从同一 C66-LIF 独立加载，使用相同 8 个 train/4 个 held-out、20 次 B=1/g=4 更新与评价。PR 臂逐值复现 C155；CE 臂以 \(w=0.1\) 匹配初始 text-head PR/recon 梯度比目标；zero-decay 显式写零梯度但仍 step。PR/CE 的 text-head 全局相对 L2 约0.173/0.161、shared core约0.0237/0.0231。PR 使 fit own CE +0.105、margin −0.00215，CE 则 own CE −0.104、margin 仅 +0.00003；PR−CE own-CE 变化差 +0.209，固定8项 CI [+0.097,+0.333]，但 margin 差 CI 跨0。held-out仅4例，CE margin/top1未改善；zero-decay 在 bf16 参数上无可测位移。故不能把 C155 恶化仅归因 weight decay/AdamW，也不能把 CE-only 当配对对齐；等初始梯度剂量不等价于等 Adam 更新或等轨迹，无独立 seed/总体推断。详见 [C158 报告](../experiments/2026-12-10_c158-optimizer-dose-control/README.md)。

**12. C155 固定集可达性正对照（2026-12-10；PR 可优化，但任务指标未改善）。** 在 C66-LIF 的8条固定训练序列上，仅训练文本 head 与共享 core 的可训练参数，直接反传当前单序列 \(W/N\) 的 PR 项（r=8，energy=0，不经过完整 total）。初始 text-head PR/recon 梯度比中位约1.03，按目标0.10一次性标定 \(w≈0.09725\)，未扫权重；B=1/g=4、20次 AdamW 更新后，PR 中位2.731→6.143、top1 0.535→0.234、rank99 8→11，20步后仍未达 PR≥8。故“PR 完全推不动”不是 C134 失败的充分解释。与此同时，固定8候选 own CE 5.605→5.710、other−own +0.00140→−0.00074、top1 2/8→0/8；I0Q1 端点约5.711/−0.00043，而 I1Q0≈5.603/+0.00180，负面变化主要随文本 query 编码更新出现。4个 held-out 样本 own CE 6.742→6.903、top1 2/4→0/4。没有零 PR/CE-only 同等优化器步数对照，不能把全部漂移严格归因于 PR 方向；但不支持继续简单加大 W 权重或合并 g=4 延长。详见 [C155 报告](../experiments/2026-12-10_c155-within-pr-reachability-final/README.md)。

**13. C154 phrase–box oracle（2026-12-10；只读，不提出 region 选择损失）。** 在官方 Flickr30k Entities val 的 skip0/32 各32图上，对 all-mask 文本 query 的 phrase span 计算 CE；仅把 own 图像 source 替换为 GT positive boxes 的 patch 并集、等数量随机 patches、最近尺寸的非 positive 错误框或干净文本 Z，其他31候选保持完整。共113/137条 phrase，decoder-fp32，rank 为固定 other CE 下的 own-only 反事实排名。GT 相对 full 的 Δmargin 中位均值为−0.000382/+0.000199 nats，两窗95%图像簇 CI 均跨0；GT−随机、GT−错误框 paired CI 也全跨0。错误框新增 top1 为9/13，高于 GT 的7/11，故少量 GT top1 增加不是正确区域特异性。文本答案源新增 top1 64/75，但含答案且平均 CE 高度异质，不能作为可训练教师或普遍改善证据。该结果不证明学生区域 Z 无信息，也不否定所有 region 监督；它只表明当前 GT-box 替换不足以改善 CE，故不实现 query→region 选择损失、不扫区域权重。下一步若继续，应先用 native 区域特征/已知答案正对照区分“区域表示缺信息”与“reader/decoder 不使用”。详见 [C154 报告](../experiments/2026-12-10_c154-phrase-box-oracle/README.md)。

**14. C157 phrase-only-mask 协议复核（2026-12-10；仍无 GT 区域特异收益）。** 对同一 C154 数据和模型，每个 phrase 独立只 mask 当前 span、保留其他正文与特殊位置可见，再计算相同的 own-source 反事实。两窗仍为113/137条 phrase；GT Δmargin vs full 为−0.000556/+0.000278，95%图像簇 CI 分别[−0.001345,+0.001082]、[−0.000460,+0.000998]，GT−随机/错误框 paired CI 全跨0。错误框 top1=5/14、GT=4/12。与 C154 逐 phrase 配对，full own CE 平均升高+0.04054/+0.04012 nats（CI不跨0），但新旧 GT 效应差 CI 跨0、逐 phrase 相关约0.82/0.89；故“all-mask 使 query 不知道目标 phrase”不足以解释 C154 的阴性。mask span/rank 审计0错误，allmask 旧路径40条件复现差0。仍不直接实现 phrase-to-box 注意力/InfoNCE；若继续，先用 native 区域特征 vs 学生区域 Z 区分信息损失与 reader/decoder 不使用。详见 [C157 报告](../experiments/2026-12-10_c157-phrase-masked-box-oracle/README.md)。

**15. C166 native/学生区域信息通路分诊（2026-12-10；只读，不提出 region 损失）。** 在 C66-LIF step100 上，用官方 Entities 128 train 图的571个 phrase 拟合固定 \(\lambda=10\) kernel ridge，将各视觉层 GT positive-chain patch 并集均值映射到当前 phrase 的干净文本 Z 均值，并在 val skip0/32 的113/137 phrase 上评价。native/proj/frontend/head/Z 的 held-out \(R^2\) 全部为负，相对训练目标均值的 SSE 比值约1.11–2.58，去训练均值余弦约0.047–0.168；没有证据显示 native/proj 明显优于 head/Z。层间 SSE 差不是单调信息损失，head−Z 为−0.062/−0.697且CI跨0，故不能把主要瓶颈简单定位到共享 core。reader 采用 phrase-only-mask、clean CE labels、decoder-fp32，所有候选/干预统一 B=1：Z GT−random own-CE 差为+0.000616/−0.000241 nats，图像簇CI均跨0，GT−wrong也跨0；head GT 相对full降CE约0.019/0.014，但head random、other-image donor及zero-valid有同量级或更大效应，GT−random两窗反向，native-head与固定训练目标均值也产生很高top1。逐phrase的head-GT与head-random/head-donor ΔCE相关约0.95–0.99，ridge先验与clean-text oracle约0.996–0.997，进一步支持共同source响应（非因果分解）。故“source合法且分布不同”的通用响应与正确区域/配对使用必须分开；head/native-head并非reader训练匹配的最终Z分布，其效应不能反推core语义损失。线性ridge不是信息论上界，同图框不是已验证负例，own-only排名不是联合检索。暂不实现phrase→box选择、区域蒸馏或连接器/reader改造，不扫参、不延长；无新Lean或生产公式变更。详见 [C166 报告](../experiments/2026-12-10_c166-native-student-region-info/README.md)。

**16. C175 query→region G0 选择与 CE 耦合门禁（2026-12-10；只读，停止新 region 损失）。** 在 C66-LIF step100 的官方 Entities val skip0/32 上，将同图标注框作为候选、同 chain 全为正例，排除与正例重叠的其他 chain 框；每框取最终 Z patch 均值为一个 token，B=1、decoder-fp32，比较 clean-phrase 与 phrase-only-mask query。共166条合格 phrase（74/92），84条因无非重叠负例、54条因无 box chain 被排除。现有 reader qk_cos 的 best-positive excess MRR 合并为+0.0305/+0.0311，95%图像簇CI均跨0；phrase内 Spearman(qk_cos,−CE) 为−0.0173/−0.0267，CI跨0；reference-positive−negative CE 为−0.000244/−0.000169 nats，CI跨0且两窗方向相反。面积/图像中心启发式与Q/K excess MRR同量级；面积/到GT距离匹配仅6/22对，低于预注册50/窗，不能判通过。候选数≥6且满秩子集的协变量调整后相关合并约+0.17/+0.16、CI跨0，skip32局部正值不构成跨窗复现。故不进入G1、不实现InfoNCE/margin选择损失、不扫温度/权重/层；只否定当前ckpt/Q/K/区域均值/CE协议的前置可达性，不证明所有非线性scorer、人工hard negative或region监督无效。无新Lean或生产公式变更。详见 [C175 报告](../experiments/2026-12-10_c175-query-region-g0-v2/README.md)。

**17. C185 区域 CE 效用 G0b（2026-12-10；只读，停止当前 listwise 蒸馏路径）。** 对 C66-LIF 的同图非重叠框候选，进一步审计拟议 \(u_{pb}=\mathrm{CE}(q_p,r_{pb})\) 教师：eval 全候选重复编码的 pair 误差为0，超过 \(10^{-4}\) nats 阈值的正负 pair 占96.8%/97.6%，故重放噪声不是主要解释。correct query 与同图另一 phrase query 的候选 CE 排名相关均值虽为0.947/0.927、有效 pair 翻转仅2.7%/3.8%，但该 same-image donor 只遮蔽 donor span、原目标短语仍可见，存在答案泄漏，故这些数值不能证明效用 query-independent；query 条件性仍待无泄漏对照。用 train109图/205 phrase、仅后段train选λ并拟合 phrase 内居中 \(-CE\) 的 ridge：full(Q/K+area/center/patch)−nuisance 的图像簇等权 concordance 增量−0.0023、CI[−0.0563,+0.0456]，两窗−0.0104/+0.0053；phrase等权点估计+0.0227但图像簇等权消失，不能据此通过。correct−same-donor 图像簇等权+0.00014、CI跨0；Spearman full−nuisance 两窗均负。故不实现 CE-utility listwise/InfoNCE/margin，不扫温度/权重/λ或换更大scorer；只否定当前ckpt/区域均值/线性scorer/CE协议的教师前提，不证明所有非线性、人工hard-negative或region监督无效。无新Lean或生产公式变更。详见 [C185 报告](../experiments/2026-12-10_c185-region-utility-g0b/README.md)。

**18. C187 query×region 2×2 交互 G0c（2026-12-10；只读，双track未通过）。** 修正C185 donor答案泄漏：所有masked条件始终遮蔽原target span，clean query只含当前phrase+BOS/EOS。同图两个不同phrase p/q及其最大非重叠GT框A/B构成2×2，\(I=s(p,A)-s(p,B)+s(q,B)-s(q,A)\) 对加性query/区域主效应精确抵消。train318 pair/77图、val skip0=36/16图、skip32=70/15图；mask断言全部通过。clean qk_cos合并I=−0.00110、CI[−0.00287,+0.00055]，两窗负；train-only ridge（仅Q/K+area，center/patch旧记录缺失）合并I≈+0.000085、CI[−0.000059,+0.000248]。masked context gain \(G=CE_{\rm allmask}-CE_{\rm correct}\) 的correct-gain I合并+0.000524、CI[−0.001029,+0.002485]且两窗反向；correct−shuffle I=+0.000470、CI[−0.000132,+0.001087]，留一图稳定但量级小且CI跨0；repeat CE误差0。故不实现softplus(−I)或context-gain蒸馏、不扫参/延长；clean与masked不得互相外推，不否定人工核验hard-negative或其他区域任务。无新Lean或生产公式变更。详见 [C187 报告](../experiments/2026-12-10_c187-query-region-g0c/README.md)。

<a id="sec-19"></a>
**19. C190 独立 test 复现与核验对立 hard negatives（2026-12-10；只读，两项未通过）。** 为避免在旧val上继续挑窗口，C190改用官方test：orders[0,64)与[64,128)复现C187，[128,1000)另做对立短语提名。主复现终点为 \(I_D=I(G_c-G_s)=I(CE_{\rm shuffle}-CE_{\rm correct})\)，all-mask项在代数上抵消。两窗分别120/32、196/36 pair/图，\(I_D\) 为+0.000027/−0.000374；合并−0.000185、图像簇95%CI[−0.001142,+0.000754]、LOO最小−0.000461，未过方向/CI/LOO门禁。correct/all-mask/shuffle各1264个重复CE单元及逐pair \(I_D\) 重放误差均0，故失败不是当前eval重放噪声；但未复现不等于证明严格零。hard-negative仅使用词汇/几何提名和模型分数读取前的agent视觉核验（不是独立人类标注），44对中接受34对/30图（24 gender、9 color、1 spatial），拒绝复数群体与largest box不一致、同一人part/whole、极小框和严重遮挡。clean qk_cos主终点合并I=+0.000108、CI[−0.000638,+0.000854]、LOO最小−0.000043；前后半均约+0.0001但CI跨0，diagonal两方向同时正确0/34。qk_dot LOO全正但CI跨0且非主终点，不得改选。仍不实现交互/context-gain损失、不扫类型/窗口/权重；只否定当前ckpt、largest-box均值、现有Q/K与有限审核集，不证明区域信息不存在或所有非线性scorer无效。无新Lean或生产公式变更。详见 [C190 报告](../experiments/2026-12-10_c190-c188-hard-negative-replication/README.md)。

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

> **【实现状态 · 未实现，仅推导；Lean 部分完成，Gaussian MMD 门禁未齐】** 本节证明 §2.2.13.5「核机制在 S1 不可用」的障碍在 backbone token $Z$ 空间**不成立**：token 样本数 $n=B\times N$ 在真实预设（0.3b+）下单图即超过 $d$，可直接对当前 microbatch 的 token 张量构造核 Gram $K^k$，**无需 $\bar M$ 累积、无需 RFF 新存储**，从而在小 batch（$B=1$）下原生支撑核机制（核 MMD / 核谱势），补二阶谱势族覆盖不了的**盲区 2（跨维联合高阶退化 / copula）**。2026-12-10 C145 已补常数 batch 双重居中 Gram 为零及全零谱惩罚两条 Lean；C146 又补有限特征图/线性核 MMD 的均值差平方范数与非负性。§2.2.13.8.7 的高斯目标 MMD 常数正值及 Gaussian/解析目标非负性仍未完成，故**整个机制尚不能进入生产实现**。本节不含生产损失/config 改动。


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

> **结论**：0.3b 及以上，**单张图像的 token 数 $N$ 就超过 $d$**。即便 microbatch $B=1$，token 空间 $n=N>d$，线性核 Gram 的秩**可以**达到 $d$，非线性核经验 Gram 也**有足够行槽承载**高阶分布差异；这提供了优于 align 空间 $n=B\ll d$ 的采样规模条件。$n\ge d$ **不保证**实际 Gram 满秩、token 独立同分布或所有分布差异均可识别；这些仍取决于数据、核、有效位与数值条件。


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
| 短文本 / pad 重 | 有效 token $n_t<d$ | 协方差秩至多 $n_t-1$，但 $n_t\times n_t$ 核 Gram/MMD 不因此必然无信息；不得仅因 $n_t<d$ 宣布“与 align 同病”或强制零损失。若实现，需按所选核目标另行定义小样本估计偏差、空/单样本守卫与有效性边界 |
| tiny / small / base | $N<d$ | 协方差秩受 $N$ 限制，但仍可在 CPU 小规模验证核 Gram/MMD 的代数与梯度；不能用这些档验证“$n>d$ 时可能满秩”的规模论断或真实分布收益 |

- **单图内 token 的空间相关性**：同一图像的 $N$ 个 token 非 i.i.d.（空间相关），单图核 Gram 是 $p(z\mid\text{image})$ 的经验估计，非数据集边缘 $p(z)$。它与现有 `token_spectral`/`var`/`cov` **共享“当前有效 token 行的经验分布”这一统计单位**，但不意味着核估计与二阶矩有相同收敛速度、有效样本量或总体目标；“全分布”也仅指使用非线性核的分布摘要，不是完备恢复数据分布。若要更接近边缘 $p(z)$，可跨 microbatch 拼接 detached token（像 AC buffer）——方差优化，非机制成立前提。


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

**需要新证**（第1项与有限样本特征图非负为纯 $\mathbb R$/有限和代数；第2项的解析高斯期望一般需要积分、测度论或已形式化的高斯积分/Fourier 引理，不能预设“无测度论”）：

1. **`kernel_collapse_centered_zero`（C145 已证）**：对任意一维核、$n>0$ 与常数 $X_i=z_0$，`kernel_collapse_centered_zero` 证明每个双重居中元素为0，不要求核对称/正定；`kernel_collapse_spectral_penalty` 另证全零输入谱的 $\sum_i\rho(0)=n\rho(0)$。后者以 `lam=0` 为显式前提，**没有**证明“零矩阵的特征值自动全为0”的谱定理桥梁，也没有证明真实 `eigvalsh`/梯度/训练收益。
2. **`mmd2_const_vs_gaussian_pos`（未完成）**：常数样本的 MMD²(·, $\mathcal N(0,I)$) $>0$。若使用 §2.2.13.8.4 的任意维 RBF 对标准高斯闭式，必须另证相应高斯积分/Fourier 事实；现有一维有限样本 witness 不能替代任意维标准高斯目标。C146 已确认 Mathlib 有一维高斯积分与实 Gaussian MGF，但 RBF 的 \(\exp(-\|z-y\|^2/(2\sigma^2))\) 不是线性指数 MGF；任意维乘积积分/Fourier 推导仍未完成。
3. **核 MMD 非负（C146 完成有限特征图情形；Gaussian/解析目标未覆盖）**：`kernelMMD2_feature_eq_norm_sq` 证明对任意显式有限维 \(\phi\)，有限样本有偏经验 MMD² 等于 \(\sum_a(\bar\phi_X^a-\bar\phi_Y^a)^2\)，从而 `kernelMMD2_feature_nonneg` 与 `kernelMMD2_lin_nonneg` 成立，要求 \(n,m>0\)。这**不**证明任意核、Gaussian RBF、无限维特征图或“有限 X + 解析高斯目标”的非负组合；通用 `kernelMMD2` 自零也仍不等于一般非负。

**门禁状态（C145/C146）**：第1项与第3项的有限特征图/线性核部分已完成；第2项及 Gaussian/解析目标的非负性未完成，因此不实现 token MMD 或核谱损失、不新增配置。

**保持 prose（与 §2.2.12.5 / §2.2.13.5 同口径，不在本仓库 Lean 证）**：
- Gaussian RBF 是特征核 ⇒ 均值嵌入单射 ⇒ 匹配核均值 = 匹配全分布（Bochner + Fourier 唯一性）。
- $n\ge d$ ⇒ 核 Gram 满秩 ⇒ 携带全分布信息（**该蕴含过强，已由 C145 撤回**：\(n\ge d\) 只是秩可达的必要规模条件；实际满秩、谱健康、估计充分性与可区分性须另证。特征核均值嵌入单射是总体分布层面的定理，不推出有限经验 Gram 满秩或有限样本 MMD 可检出任意差异）。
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

> **【C153，2026-12-10：区分矩阵秩、逐行方向空间与参数可达性】** 上述 D4 的 Lean 名称和旧说明只覆盖其明确表达式 $Cr_i-r_i$（以及同类 $\alpha Cr_i+\beta r_i$，D8），不能推广为“任意含 detach 历史的合并谱梯度，其每个 token 行向量都在当前残差张成 $S=\operatorname{span}\{x_i-\mu\}$ 内”。令 $A=\partial L/\partial\Sigma$（对称矩阵），一般当前行梯度正比于 $Ar_i$。若 $A$ 仅为当前 $C$ 的固定仿射组合，$Ar_i\in S$；若 $A$ 还依赖历史 $C_{\rm hist}$ 或包含逐维非线性导数，$Ar_i$ 可把 $r_i$ 投影到 $S^\perp$。
>
> Lean D9 给出精确二维反例：历史两点 $(-1/2,-1),(1/2,1)$，当前单点 $(3/2,0)$，合并 $\mu=(1/2,0)$、$C=[[2,1],[1,2]]$、$\Sigma=C/3$、$r=(1,0)$，而 $A=\Sigma-I$ 使 $(Ar)_2=1/3$。故 $Ar\notin\operatorname{span}\{r\}$。同时 (D-rank-bound) 的 $\operatorname{rank}G\le\operatorname{rank}R\le n_B$ 仍成立：它约束整个 $N\times d$ 梯度矩阵的列/行秩，不要求每个 $Ar_i$ 都属于同一个 $S$。二者不是同一个命题。
>
> `escape` 使用 $\sigma_j=\sqrt{\Sigma_{jj}+\epsilon}$ 与逐维 hinge，$A$ 为对角阵；即使没有历史，只要不同坐标的 active hinge 系数不同，$Ar_i$ 一般也不在 $S$。迹归一化与最小 PR 的 $A$ 含有 $\Sigma$、$I$ 与 $\operatorname{tr}\Sigma I$ 的组合，不能只凭“谱损失”名称统一归类。所有 $Ar_i$ 仍是 $r_i$ 经线性映射后的结果，但“可离开 $S$”不等于可以任意指定 $S^\perp$ 中的目标方向，更不等于编码器参数梯度恢复了这些输入坐标方向：实际参数梯度还乘逐 token/共享 Jacobian，并有跨样本、跨 token 与共享参数求和。
>
> C66-LIF step100、Flickr eval、B=1、每窗4个连续微批、`skip=0/32/64` 的只读重放（每窗首块无历史，后3块与 detach 前缀做 Chan 合并）中，数值 SVD 阈值 $10^{-5}$ 下：无历史首块的 gauss/tn/mpr32 空间外能量比例图像约 $5.5\times10^{-9}$–$9.5\times10^{-9}$、文本约 $2.9\times10^{-13}$–$9.7\times10^{-11}$；有历史后文本 gauss 约1.01%–9.74%、tn/mpr32 约2.95%–17.06%。escape 首块已有空间外分量：图像约0.017%–0.025%、文本约12.46%–15.81%。图像残差数值秩已为254–255（$d=256$），其补空间很小，不能与文本直接比较。合并均值梯度公式的相对误差最大约 $8.9\times10^{-7}$。这些是单 checkpoint 的 eval 重放，不是历史训练步归因、独立 seed 复现、精确秩判定或参数空间测量；`seed=123` 与 `456` 在 `shuffle_buffer=0` 下记录逐值相同，不能算独立窗口。
>
> 同一轮固定8个 train 序列、单次校准权重 $w\approx0.09725$、20次 B=1/g=4 的 **PR-only** 优化中，训练集 PR 中位数2.731→6.143、rank99中位数8→11、top1能量中位数0.535→0.234；但8对 own CE +0.105、other−own margin 增量 −0.00215、top1 2→0，4个 held-out 候选 top1 也2→0。故“当前参数能提高 PR”与“谱方向能恢复配对/语义”必须分开；该负结果不否定其他权重、联合损失、数据或目标，也不授权扫参/延长。未改生产公式、默认或 checkpoint schema。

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
#### 2.2.14.18 位置条件 token M̄ 与层级下放：可合并性、秩边界和成本（聚合位置诊断已实施；持久化/损失与层级探针仍 DEV）

> **状态（2026-12-05）**：P1–P3 的等样本数分解、V1–V5 的变 \(n_l\) 合并/零计数/token 加权/位置等权、V6 的 DDP 多 rank 组间项均已 Lean 通过。**按内容序号 \(q\) 的聚合 \(W_q=\sum_lW_l\) 已作为只读、rank-local、当前 optimizer-step window 诊断接入**：`position_centered_diagnostics` 对当前 microbatch `detach`，跨 microbatch 做 Chan 合并，训练步开始由 `_reset_ac_buffer` 清空，不进入 M̄ EMA/calib/checkpoint、不做 DDP 全局归并、不参与损失。日志前缀为 `token_pos_{img,txt}_*`；\(L_2>0\) 且 \(W_q\) 非零迹才输出谱几何，严格 \(B=1,g=1\) 时 \(L_2=0,W_q=0\)，证据 INVALID。它使用 token 加权的 \(W_q/N\)，不是位置等权 \(L_2^{-1}\sum_{l:n_l\ge2}W_l/n_l\)，也不保存逐位置 \(W_l\)。中间 backbone 层探针、持久化、DDP 全局位置统计和任何位置谱损失仍未实施；训练收益、真实 GPU 开销和梯度行为（若未来作为损失）尚未验证。本节不替代 §2.2.15 对时间/条件联合分布盲区的结论。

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
\operatorname{rank}W\le r_q:=\min\!\left(d,\sum_l\min(d,\max(n_l-1,0))\right)
\le L\bigl(\max_l n_l-1\bigr).
\]

当前诊断把该上界记录为 `token_pos_*_rank_r`；它只是可估计方向数的上界，不表示这些方向均非零，也不是 PR/d 的归一化自由度。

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

**8. 实验训练目标：合并位置残差 Gram 的 pooled 秩自适应谱（2026-12-05，默认关闭；收益待实验）。** 为避免把 token 加权诊断的 \(W/N\) 直接套入要求“至多 \(r\) 个单位方向”的秩自适应公式，定义非空内容位置集合 \(\mathcal Q=\{q:n_q>0\}\)、\(Q=|\mathcal Q|\)、总观测数 \(N=\sum_q n_q\) 与残差自由度

\[
\nu:=N-Q=\sum_{q:n_q>0}(n_q-1)=\sum_q\max(n_q-1,0). \tag{P8}
\]

这里 \(q\) 是每条序列内部的内容序号；不同序列的相同 \(q\) 进入同一组，packing 后也不把 \(q\) 当作全局序列身份。令 \(W_q\) 为该组跨序列观测的未缩放居中 Gram，\(W=\sum_qW_q\)。取

\[
r=\min(d,\nu),\qquad S_{\mathrm{pos}}=\frac{W}{\max(\nu,1)},\qquad
\mathcal L_{\mathrm{pos},r}=\frac{\|S_{\mathrm{pos}}\|_F^2-2\operatorname{tr}S_{\mathrm{pos}}+r}{r}
\quad(r>0). \tag{P9}
\]

\(r=0\) 时损失与有效性均为 0/false；\(\nu>0\) 但 \(\operatorname{tr}W=0\) 时公式给出 1，并由诊断标为零迹/无效。该归一化与诊断中的 \(W/N\) 不同：若各位置的残差协方差同为 \(\Sigma\)，则在“组内观测可视为来自同一分布”的额外统计假设下，\(\mathbb E[W_q]=(n_q-1)\Sigma\)，从而 \(\mathbb E[W]=\nu\Sigma\)，所以 \(W/\nu\) 是 pooled 矩估计；这不是跨位置同分布、独立 token 或无偏编码器梯度的证明。若各位置协方差不同，它只估计按 \(n_q-1\) 加权的平均，\(S_{\mathrm{pos}}=I\) 不蕴含每个 \(W_q/n_q\) 或每个位置分别各向同性。

每个 \(W_q\) 的秩至多 \(\min(d,n_q-1)\)，故 \(W\) 的秩至多 \(\sum_q\min(d,n_q-1)\le\nu\)，同时不超过 \(d\)，因此至多 \(r=\min(d,\nu)\)。这为 P9 的低秩支撑前提提供矩阵层依据；它只给出上界，不保证实际有 \(r\) 个非零方向。已有 `rankAdaptiveSpectralLoss_nonneg` 等谱量命题可在取得对称 PSD 矩阵的特征值支撑后应用，但“矩阵秩上界 → 特征值支撑基数”的转换仍需单独形式化，不能把计数直接当成全部零集证明。

**当前块梯度必须保留历史均值的组间通道。** 设当前 microbatch 在位置 \(q\) 有 \(n_{B,q}>0\) 个观测，历史计数/均值为 \(n_{A,q},\mu_{A,q}\)（detach），当前块均值为 \(\mu_{B,q}\)，\(c_q=n_{A,q}n_{B,q}/(n_{A,q}+n_{B,q})\)。则

\[
W=W_A^{\mathrm{detach}}+W_B+
\sum_q c_q(\mu_{A,q}-\mu_{B,q})(\mu_{A,q}-\mu_{B,q})^\top. \tag{P10}
\]

令 \(A=\partial\mathcal L_{\mathrm{pos},r}/\partial W\)（对称矩阵）。对当前块中属于 \(q\) 的第 \(i\) 行 \(z_{iq}\)，在 \(n_{B,q}>0\) 处有

\[
\frac{\partial\mathcal L}{\partial z_{iq}}
=2(z_{iq}-\mu_{B,q})^\top A
-\frac{2c_q}{n_{B,q}}(\mu_{A,q}-\mu_{B,q})^\top A. \tag{P11}
\]

因此：(i) 无历史且当前块在每个 \(q\) 内为常数时，第一项为零、第二项因 \(c_q=0\) 为零；(ii) 有 detach 历史且 \(\mu_{A,q}\ne\mu_{B,q}\) 时，即使当前块 \(B=1\)、\(z_{iq}=\mu_{B,q}\)，第二项仍可能非零，但还要求 \(A(\mu_{A,q}-\mu_{B,q})\ne0\) 且编码器 Jacobian 不抵消；(iii) 全部历史与当前位置均值相同且残差为零时，一阶梯度为零。故它与全局谱一样不能从精确常数表示独立逃逸，必须与全局谱/escape/其他 onset 机制并行，不能替代它们。严格 \(B=1,g=1\) 时 \(N=Q\)、\(\nu=0\)，必须精确旁路；\(B=1,g=4\) 时 \(\nu\) 只统计跨 microbatch 的同内容位置重复观测，不是单条序列内部的 token 多样性。

**实现边界与替代比较。** 若只使用 pooled \(W/\nu\)，状态只需逐位置 \(n_q,\mu_q\) 与一个聚合 \(W\)，为 \(O(Ld+d^2)\)；不需要 V4 的逐位置 \(W_q\)（\(O(Ld^2)\)），也不需要 \(L\) 次特征分解。当前块仍需一次 mask 聚合和 \(O(BLd^2)\) 的 fp32 Gram，跨块组间项为 \(O(Ld^2)\)，GPU 路径是 scatter/index-add、matmul 与一次 \(d\times d\) Frobenius 运算。它比逐位置等权谱便宜，也比直接保存 token 队列更适合持续训练；代价是丢弃位置均值方向、混合不同位置协方差，并对文本长度分布敏感。这里不做 DDP 全局合并：各 rank 的配对/内容位置集合可能不同，直接求平均 \(W\) 不等于全局并集，故实验项应按 rank-local 统计且不乘 `ddp_world_size()`；若未来做 V6 全局归并，必须同时归并 \(n_q,\mu_q,W_q\) 并重新核对当前 rank 可微、其他 rank detach 的梯度口径。window 每 optimizer step 重置，不入 EMA/calib/checkpoint，因此没有跨 step 恢复义务；eval 不读历史。三档均不增加可训练参数，额外显存主要是一份 \(d^2\) 矩阵、\(Ld\) 均值和当前块 autograd 临时量；0.3B/1B/7B 需分别按真实 \(L,d\) 实测，不能把 tiny 的开销外推。

**Lean 门禁与实现状态（2026-12-05）。** `PositionPooledSpectral.lean` 已通过单文件与全量构建，证明 `totalObservations_eq_active_add_residualDF`、`totalObservations_sub_active_eq_residualDF`、`residualDF_eq_zero_iff`、`pooledGram_rank_le_min_dim_residualDF` 与 `pooledGram_eq_zero_of_each_le_one`；P10 的逐位置/总 Chan 合并在代数上是 `MbarSpaceUnification.vnl_total_joint_eq_mergedW` 的实例，但尚未把新 `pooledGram` 定义与该定理的矩阵接口逐项连接，因此不声称新文件已重新证明 P10。矩阵秩到特征值支撑的转换与 P11 的完整矩阵导数尚未单独形式化，因此不把 `rankAdaptiveSpectralLoss` 的全部零集结论直接声称为本矩阵已证。Python 侧已接入默认 0 的 `token_pos_spectral_weight`，使用当前 rank-local step window、历史 detach、当前块梯度，不乘 DDP world size、不入 EMA/calib/checkpoint；`B=1,g=1`/空窗口精确零，`B=1,g=4`、部分 pad、贡献对账与重置已有 CPU 回归。短程实验必须同时报告 \(\nu,Q,r\)、位置内 PR/d/top-1、全局与序列间谱、主任务与跨模态配对探针；若只压低位置内谱损失而换图/配对证据不改善，或损害主任务，则停止该方向。P9 不是跨模态对齐目标，也不证明样本级语义对应。

数值上还需注意：当 \(\nu<d\) 时，P9 的目标是 \(r\) 个单位方向而不是 \(d\) 个，故初始化高能量与很小的 \(r\) 会产生较大的 \(L\)；这不是除零或索引重复。实验权重必须结合该尺度与实际梯度裁剪选择，不能把原始 loss 与全局 gauss 的 \(O(1)\) 数值直接比较。

**2026-12-05 短程实验负面结果。** 0.3B/B=1/g=4/100 步、`token_pos_spectral_weight=0.005`：step 100 图像位置内 PR/d≈0.00425、top-1≈0.959，baseline 为≈0.00445/0.936，未改善；cross_txt≈6.904 vs 6.811、JEPA≈0.026 vs 0.023，早期 drift/cross_pred 较高。16 样本换图 ΔCE≈+0.00080，仍接近零。跨模态 CE 的参数梯度可达 image encoder/reader，且 reader 注意力接近均匀（有效 key 约 1000/1024），所以不能把本次失败简单归因于“没有梯度”或“位置方差不足”。该开关保持默认 0，不继续调权；这不构成“所有位置中心化目标永久无效”的一般否定，但当前 pooled \(W/\nu\) 构造没有获得继续放大的依据。详见 [实验报告](../experiments/2026-12-05_position-spectral/README.md)。


<a id="sec-2.2.14.19"></a>
#### 2.2.14.19 序列内 Gram 与跨模态互协方差：分组充分统计、合并规则与不可恢复性（序列分解只读已实施；互协方差与新损失仍 DEV）

> **状态（2026-12-05 更新）**：本节保留序列内/组间分解的候选记忆与跨模态互协方差推导。当前前向的 `C_w/C_b` 用于局部只读诊断，`token_between_weight` 训练组装已删除；`forward_losses` 已把完整序列的 W/G 传入 M̄ v3，window/DDP 精确并集与 EMA 混合摘要均可只读查询，但没有把 \(C_b\) 接入损失或取得训练收益证据。本节关于“利用持久分量构造新损失、任意组合并和完整矩阵接口”的内容仍是 DEV，不授权直接扩大损失。跨模态双线性合并同样未实现。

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

> **2026-12-05 新增：配对集合 HSIC 实验分支（默认关闭；核心 \(G=2\) 已 Lean 验证）。** 为避免直接令矩形 \(C_{UV}=I\) 或恢复 pooled InfoNCE，当前实现把每条 paired sequence 的有效 token masked mean 作为一个集合摘要 \(u_g,v_g\)，在**当前 optimizer step 的 rank-local window** 内计算 RBF 核 \(K,L\) 和有偏 V-statistic
> \[
> \widehat{\mathrm{HSIC}}_G=\frac{\operatorname{tr}(K_cL_c)}{(G-1)^2},\qquad K_c=HKH,\ L_c=HLH,\quad H=I-\frac1G\mathbf1\mathbf1^\top .
> \]
> 训练 total 加入 \(-w\widehat{\mathrm{HSIC}}_G\)，即最大化依赖；日志 `paired_hsic` 是该负损失，`paired_hsic_value` 是原始非负统计。历史 microbatch detach，仅当前块带梯度；每 step 清空，不进入 checkpoint/EMA，也不做 DDP 配对拼接或 world-size 缩放。\(G<\text{min\_pairs}\)（默认 3，且至少 2）、空配对或任一侧 \(K_c/L_c\) 近似零时返回精确零并标记 invalid。带宽默认取合并窗口非零平方距离中位数（detach），也可用 `paired_hsic_sigma` 固定。
>
> Lean `PairedHSIC.hsic2_eq_trace` 证明 \(G=2\)、对角核均为 1 时的闭式 \(\widehat{\mathrm{HSIC}}_2=(1-k_{12})(1-\ell_{12})\)；`hsic2_nonneg`、`hsic2_zero_if_left/right_eq_one`、`hsic2_pos_of_both_lt_one` 覆盖非负与单侧常数零集；`permuted_can_have_larger_hsic` 只给出反例，**不证明正确配对的 HSIC 必然大于错误配对**。未形式化一般 \(G\) 的矩阵迹恒等式、RBF 正定性、无偏性、特征核完备性、中位数带宽动力学、当前编码器参数梯度或收敛。有限窗口 HSIC 可由共同均值/位置模板或退化表示增大，不是语义对齐、检索准确率或单独反塌缩的证明；必须与现有谱势/escape 等同用。集合 masked mean 是明确的实验性统计瓶颈，不表示恢复 pooled 训练主干。GPU 成本为每 step \(O(G^2d)\) 与两个 \(G\times G\) 矩阵，不是 \(O(L^2d)\) 的 token 注意力；DDP 全局配对、跨 step 队列和无偏估计仍未实现。**2026-12-05 短程实验负面结果**：0.3B/B=1/g=4/100 步，w=0.05 在 step 75 出现 JEPA/cross_pred 尖峰，w=0.005 未复现；但两者在同一组 G=4 eval、全部 24 种置换中，正确配对 HSIC 分别排名 5/24、6/24，且低于平均置换。高权重还伴随 masked-mean 余弦升高与图像 window 谱进一步集中。因此该开关保持默认关闭，不宣称学会正确配对；小 G/单组样本不构成“HSIC 永远无效”的一般否定，但也不支持继续调权放大。详见 [实验报告](../experiments/2026-12-05_paired-hsic/README.md)。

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

**配对窗口对称对比目标（2026-12-05，默认关闭；先作短程判别实验）。** 动机是已有 token/位置谱与 HSIC 都没有直接建立“正确配对优于其他配对”的几何：Flickr-only 100 步 baseline 的 32 对 masked-mean 检索 top-1 为 1/32，平均 own−other cosine 约 \(9.0\times10^{-5}\)（EMA target 约 \(1.6\times10^{-6}\)），13/32 的 other−own CE 差不大于 0。该观察只说明需要检验直接配对梯度，不证明 pooled 对比必然泛化，也不证明应恢复独立 CLS/投影头。

对当前 rank-local optimizer window 中 \(G\) 个有效配对，取每条序列的有效 token masked mean 并 L2 归一化：

\[
u_i=\frac{\bar z_{I,i}}{\max(\|\bar z_{I,i}\|_2,\epsilon)},\qquad
v_j=\frac{\bar z_{T,j}}{\max(\|\bar z_{T,j}\|_2,\epsilon)},\qquad
s_{ij}=\frac{u_i^\top v_j}{\tau}. \tag{PC1}
\]

这里 masked mean **只用于该辅助统计和独立检索评测**，不替代任何 JEPA、reader、解码器或 Flow 的 token 主路径；空有效序列不进入 \(G\)，不用零向量伪造配对。定义行交叉熵及其对称平均

\[
\ell^I_i=-\log\frac{e^{s_{ii}}}{\sum_{j=1}^G e^{s_{ij}}},\qquad
\ell^T_j=-\log\frac{e^{s_{jj}}}{\sum_{i=1}^G e^{s_{ij}}},
\]

\[
\mathcal L_{\mathrm{pc}}=\frac1{2G}\left(\sum_i\ell^I_i+\sum_j\ell^T_j\right). \tag{PC2}
\]

实现用 fp32 logits 与稳定 `cross_entropy`；total 加入 \(w_{\mathrm{pc}}\mathcal L_{\mathrm{pc}}\)，可选线性 warmup 乘子 \(\min(1,\mathrm{step}/T_{\mathrm{pc}})\)。它不乘 DDP world size，不跨 rank 拼负样本，也不使用跨 step 队列；每 step 清空，不入 EMA/calib/checkpoint。历史 microbatch 的 \(u_i,v_j\) detach，只有当前块行保留梯度；若当前块没有有效配对，则不反向传播历史常数损失。实现仍按 \(2G\) 归一化，但只计算当前块对应的行/列，因此 B=1 时每次反传的是**当时部分窗口目标对当前块的部分导数**，不是对全部历史行重新求导，也不等价于对最终完整窗口损失整体求导；B>1 且当前块包含全部 G 对时才与 PC2 的完整对称均值一致。B=1,g=1、窗口尚无历史且当前仅一对时 \(G=1\)，没有负样本，必须精确旁路；B=1,g=4 可在后续 microbatch 形成至多 4 对，但这些样本可能相邻、重复或语义近似，不能宣称独立同分布。B>1 时 \(G\) 是当前窗口有效序列对数，不是 token 数 \(BL\)。resume 后窗口为空，首块同样按当时 \(G\) 处理。

**有限代数与梯度边界。** 对任意有限 \(G\ge1\) 和有限 logits，\(\sum_j e^{s_{ij}}\ge e^{s_{ii}}>0\)，故 \(\ell_i^I\ge0\)；当 \(G\ge2\) 且正确 logit 严格大于所有错误 logit 时，\(\ell_i^I<\log G\)，但一般并不会精确为零，只有正确 logit 相对其他 logit 趋于 \(+\infty\) 时才趋近零。所有 \(s_{ij}=c\) 时 \(\ell_i^I=\log G\)。以 \(G=2\) 的单行损失 \(\ell(a,b)=\log(1+e^{b-a})\) 为例，在 \(a=b\) 处

\[
\partial_a\ell=-\frac12,\qquad \partial_b\ell=+\frac12. \tag{PC3}
\]

因此在 pooled 表示完全相同、所有 cosine logits 相等的精确退化点，只要 \(G\ge2\)，对比项仍有把正确对与错误对分开的一阶压力；这与全局/位置中心 Gram 在精确常数点的一阶梯度消失不同。可是该导数只针对归一化后的 pooled cosine 标量：masked mean、归一化、编码器 Jacobian、共享参数、PAC 与梯度裁剪都可能改变或抵消最终参数更新。若 \(\bar z=0\) 或范数极小，归一化梯度需按实现的 epsilon 单独审查；不能把 PC3 写成整个编码器的非零参数梯度定理。它也不约束 token 内部的秩、局部对应或解码器是否利用源信息，不能替代 token 谱势、escape、JEPA 与重建。

**与替代构造比较。** 配对 HSIC 只要求统计依赖，不要求正确配对在相似度排序中胜出，已完成的 G=4 置换检验也未显示正确配对优势；other-source CE margin 直接作用于 reader/decoder，但短程固定探针没有迁移收益，full 差分还增加约 17% step time。PC2 直接约束编码端配对几何，只需一次 \(G\times G\) 矩阵乘和两行交叉熵，不重跑 reader/decoder，计算/显存为 \(O(G^2+Gd)\)（另有当前块编码器激活，不属于本项新增），比保存 token 队列、逐对解码或全互协方差 \(d_I\times d_T\) 更便宜。代价是引入显式集合摘要和批次内错误配对：语义相近的其他 caption/image 可能是“假负例”，小 G 的梯度噪声大，且对称损失可能只学到数据集捷径。故它只是受限的辅助对照，不是恢复 CLS 头或宣称 pooled 对齐优于 token 对应的依据。

**验证、短程负面结果与停止条件。** Lean `PairedContrastive.lean` 验证一般 \(G\) 的非负性、全相等时 \(\log G\)、正确 logit 严格最大时小于 \(\log G\)，以及 \(G=2\) 相等点的两侧导数；不证明 softmax 数值稳定实现、假负例语义、参数梯度、检索泛化或收敛。Python 已覆盖 G=1/g=1 零旁路、G=2 数值与梯度、仅当前块反传、B=1,g=4 更新/清零和贡献对账；该状态不入 checkpoint，故没有新增恢复字段。

2026-12-06 完成 0.3B/B=1/g=4/100 步、w=0.05、τ=0.07、warmup=100 的单 seed 对照。训练窗口 own/other cosine 从约 0 升至 0.953/0.951，但固定 32 个 Flickr val 候选的 online/EMA target top-1 均为 1/32，clean own−other 约 \(-2.1\times10^{-5}\)，2048 个随机置换中 1531 个得分高于恒等配对；all-mask own−other 约 \(+1.2\times10^{-5}\)。sparse/dense 换图 ΔCE 约 +0.00022/+0.00024，未形成正确源优势；JEPA/cross_pred 保持同量级，cross_txt/recon_txt@100 略差，grad_norm@100=4.36。故 `paired_contrast_weight` 保持默认 0，不继续调权/温度、扩大 B 或恢复独立投影头。该结果只否定当前 G=4、小权重、100 步构造的短程收益，不证明所有更大 G、更长训练或 token 对应目标无效。详见 [实验报告](../experiments/2026-12-06_paired-contrast/README.md)。后续若研究 token/query 条件对应，必须重新明确配对、无效位、假负例、梯度通道与 Lean 边界，并用未参与训练的候选集验收。

**固定 4 对重复训练追加判别（2026-12-06）。** 为区分“负例/泛化不足”与“编码器连少量固定样本都无法拟合”，另缓存 4 个真实 train 对并循环 100 步、每 microbatch 重复相同 4 对而 mask 仍随机。E1 背景与 w=0.5/warmup=1 的 PC 臂在训练 4 对仅 2/4、1/4，PC-only 为 0/4、1/4；三臂 held-out32 检索均为 1/32 量级。PC0.5 ckpt 的完整 4 行对称 InfoNCE 为 1.38623≈ln4，而日志 `paired_contrast≈0.265` 仅是 B=1/g=4 当前块部分窗口、按 2G 归一化的值，不能当作完整窗口损失。PC-only image std≈0.0061、dead≈97.3%，因此失败不能只归因于 JEPA/recon/cross 等多任务冲突。4 个 pooled 向量仍有 3 个非零 SVD 方向，但强弱差约两个数量级；独立可学习 embedding 的 CPU 对照可拟合 4 对，64 维 MLP 头也可记忆 4 对，但 128 对训练后 MLP train top-1 仅 3.1%、held-out 无改善。上述证据不证明不存在可解码的小幅身份信号，也不证明更长训练/更大模型无法记忆；它只否定当前短程配方已稳定拟合 4 对并形成可迁移对应。详见 [固定配对报告](../experiments/2026-12-06_fixed-pair-memorization/README.md)。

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

> **状态（2026-12-05）**：N1 保留旧绝对位置/无 mask 路径的否定边界；E1/E1S/E2/E3/E4/E5、A1–A6 已 Lean 通过。文本编码器已实现 \(q\) 内容位置、key mask、SSM 状态保持 skip 与有效位读取，CPU 三种主干左右 pad 回归通过；`CrossModalReader` 与 Flow `cond_reader` 已使用 source valid，并对无有效 source 的整行显式置零。**训练损失、PSI 全部统计、图像解码器、packing、CUDA kernel 等价性和完整下游不变性仍未完成**，所以本节不能解释为整个模型已 pad 不变。现行行为以 [current-contract.md](current-contract.md) 为准。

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

**6. 变长 target-query 的直接推论与空 source。** 对 query 长度 \(n_q\)、source 长度 \(n_s\)，A4 的两个指标集相互独立：只要有效 query 位置的状态、source valid 和有效 key 的 score/value 相同，输出就相同；并不要求 \(n_q=n_s\) 或图文逐下标对应。A6 进一步证明所有 source 均无效时，显式零权重 masked attention 的逐 query 输出为零。真实 reader 还必须在残差和 MLP 后按 `has_source` 清零，并分别处理 `q_valid`；仅把全 False 的 SDPA 行临时允许全部 key，再清除 attention 分支，并不自动使整个 reader 为零。

这些结论不要求目标文本长度等于图像 patch 数，也不证明不同物理 pad 总数下 query 的位置编码一致：目标侧仍须使用内容序号或其他已声明的位置控制。Flow 的噪声目标 \(z_t\) 与 target valid 等长，source valid 只描述 \(c\)，二者不能互换。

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

> **状态（2026-12-05）**：DEV 候选与边界审计。核心有限维代数、方向导数、链式法则反例、时间 hinge/差分目标及理想 delta score 的有限对称噪声结论已由 `AntiCollapse/SecondOrder/SingleSampleAnchors.lean` 验证并通过 `lake env lean`。高斯测度期望、真实多维 score 收敛、编码器/解码器非退化 Jacobian、训练稳定性和下游收益均未形式化或实验验证。当时的 `tests/test_score_anchor.py`（现已从精简后的 tests 移除，历史版本见 Git）已覆盖真实 score 头的有限 \(z\) 梯度与 score 参数 detach，但未覆盖 delta 原点、常数/共享编码器的参数梯度或 \(B=1\) 训练效果；无 PyTorch 环境下的标量固定 score 有限差分只核验了本文一维公式，不是真实模型数值验证。noisy score 作为“原点确定/期望逃逸”的用途已被否定，见 [archive §2.2.14.24-N](archive.md#sec-2.2.14.24-n)。

**1. 问题定义：可计算不等于有梯度。** 严格 \(B=1,g=1\) 时，**本 rank 当前 microbatch 的 pooled 对齐块**只有一个观测。Lean `singleton_center_eq_zero` / `singleton_covMatrix_eq_zero` 验证其居中向量与按 \(1/n\) 总体口径计算的协方差（以及未缩放 Gram）恒为零；无偏样本协方差的分母 \(n-1=0\)，本就不应作为有效估计，源码 clamp 分母得到的有限 0 不是有效样本协方差证据。已有 window/calib、\(g>1\) 的跨 microbatch 合并或 DDP all-gather 后，合并 \(n\) 可以大于 1，故不能声称整个 \(\bar M\) 在严格 \(B=1\) 时恒为零；历史块 detach 也意味着扩大的统计窗口不恢复历史样本对当前步的完整梯度。token/PSI 空间通常仍有 \(L\) 行，只有有效行不足时才旁路，不能把 pooled singleton 结论套到全部空间。

对任意逐样本损失 \(\ell(q(z),a)\)，表示梯度为

\[
\frac{\partial \ell}{\partial z}
=J_q(z)^\top\nabla_q\ell,
\qquad
\frac{\partial \ell}{\partial\theta}
=J_{z,\theta}^\top J_q(z)^\top\nabla_q\ell.
\]

因此必须分别检查：损失值是否非零、表示导数是否非零、编码器参数导数是否非零。下面的“非零”均指指定路径/坐标方向，不自动推出完整参数向量非零或更新方向正确。

**2. A1：直接输入特定目标回归的条件性下降方向。** 令 \(a_i=T_z(x_i)\) 为与 \(z\) 同空间、stop-gradient 的输入特定目标，\(T_z\) 可以是经验证的冻结教师或具有稳定身份的实例原型。原始图像 patch/文本 token 是解码器输出目标 \(y_i\)，与 \(z\) 通常不同空间，只能用于 MSE/CE 重建，不能直接充当 \(a_i\)。恒等读出的最简单形式为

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

Lean `squaredErrorVec_towardTarget_eq`、`..._hasDerivAt` 与 `..._deriv_neg_of_ne` 验证：只要 \(z\ne a_i\)，该方向导数严格为负；`squaredError1_gradient_nonzero_of_target_ne` 给出一维坐标版非零导数。路径恒等式实际对所有 \(t\) 成立；\(0<t<2\) 时初始损失严格下降，\(t=1\) 到达目标，\(t<0\) 或 \(t>2\) 则增大。这只是**表示空间中朝 \(a_i\) 的路径**，不是实际 Adam 更新、参数空间可行方向、总损失下降或一步到达保证；\(d=0\) 时 \(z\ne a\) 不可能，非零命题空洞成立。

若使用只读取 \(z\) 的可学习读出 \(q_\phi\)，目标误差应改为 \(q_\phi(z)-a_i\)，并需要单独的 \(J_q\) 条件。当所有输入的 \(z=c\) 时，\(q(c)\) 只有一个输出，**不能同时拟合互异的 \(a_i\)**；但 \(q\) 可独立调节其输出/偏置以降低共同目标误差。若 \(J_q=0\) 或 \(J_q^\top\nabla_q\ell=0\)，即使 \(q(z)\ne a_i\)，\(z\) 的梯度仍为零；只有 \(q\) 额外读取输入、token 或实例条件时，才可能在共同 \(z\) 上产生输入特定输出。`encoderSquaredError_param_gradient_nonzero` 证明一维链式法则 \(2(e(\theta)-a)e'(\theta)\)，而 `constantEncoder_param_gradient_zero` 明确给出反例：即使 \(e(\theta)=c\ne a\)，只要 \(e'(\theta)=0\)，参数梯度仍为零。stop-gradient 只切断当前步的目标导数；EMA 目标仍可跨 step 跟随学生，冻结 \(f_0\) 也需单独验证其输入敏感性和坐标一致性。

现有 `cls_readout` 不能直接视为上述 \(z-a_i\) 残差：在线 pooled 先经 L2 归一化，再进入 LayerNorm+MLP；目标是冻结 \(f_0\) 的原始 token 均值（文本为有效位均值、全 pad 为零）。因此它是“归一化/readout 输出到教师 pooled 目标”的回归，不是同坐标恒等残差。L2 归一化还会消除纯径向一阶变化；\(u=v\ne0\) 时余弦损失及其对 \(u,v\) 的梯度均为 0，精确零处则需按具体 eps 实现审计，不能把原始 \(z\) 的结论直接搬过去。

**3. A2：时间差分目标的表示梯度与共享编码器抵消。** 对真实连续轨迹的两帧，令外部目标差分 \(A=a_1-a_0\)，定义

\[
L_{\Delta}=(z_1-z_0-A)^2.
\]

在 \(z_0=z_1=c\) 时，

\[
\partial_{z_0}L_\Delta=2A,\qquad
\partial_{z_1}L_\Delta=-2A.
\]

Lean `temporalError1_partial_derivs_at_equal` 与 `..._nonzero_of_target_change` 验证 \(A\ne0\) 时，对 \(z_0,z_1\) 两个独立坐标的偏导非零。若两帧由同一编码器 \(E_\theta\) 产生，则总参数梯度为

\[
\nabla_\theta L_\Delta
=2(J_0^\top-J_1^\top)A,
\qquad J_t=\frac{\partial E_\theta(x_t)}{\partial\theta}.
\]

因此 \(A\ne0\) **不保证共享编码器的总参数梯度非零**：\(J_0=J_1\) 时两项完全抵消；若 \(x_0=x_1\) 且编码器确定性、无帧间状态，则 \(z_1(\theta)-z_0(\theta)\equiv0\)，损失对 \(\theta\) 恒等无梯度。Lean `sharedEncoder_temporal_param_gradient_cancel` 验证相同输入的恒等情形，`sharedEncoder_temporal_deriv_eq_zero` 进一步验证一维两帧参数导数同为 \(e'\) 时总导数为 0，且不要求两帧输出相等。只有两帧使用独立参数/独立路径，或 \(J_0^\top A\ne J_1^\top A\) 时，才可能保留非零共享参数梯度；这仍不保证方向有益。一般多目标也会在参数空间抵消，例如 \((z-1)^2+(z+1)^2\) 在 \(z=0\) 的总导数为 0。

相反，纯 hinge

\[
H_\tau(\Delta)=\max(0,\tau-\Delta^2),\qquad \tau>0
\]

在 \(\Delta=0\) 的邻域等于 \(\tau-\Delta^2\)，故 \(H'_\tau(0)=0\)。`timeHinge1_hasDerivAt_zero_of_pos` / `timeHinge1_deriv_at_zero` 形式化了这一点；`squaredDistance1_hasDerivAt_collapse` 给出纯平方距离的同类零导数。因此时间 hinge 可用于近塌缩区的下界保护，却不能作为精确时间常数点的唯一逃逸外力。时间差分目标只适用于真实对应帧/动作条件；无关样本不能伪造 \(A\)。上述时间结论都是一维/单坐标代数，尚未形式化共享编码器的一般矩阵 Jacobian，也不证明真实视频或机器人数据上的收益。

**4. S0：现行干净 score 锚的理想 delta 边界。** 现行实现实际计算的是干净 \(z\) 上的逐元素均方：

\[
A_r=z_r+(1+\sigma^2)\operatorname{sg}s_\psi(z,\sigma)_r,
\qquad
\mathcal L_{\mathrm{SA}}=\operatorname{mean}_{r\in\Omega}(A_r^2),
\]

其中默认（`score_valid_mask=False`）的 \(\Omega\) 是该模态本次输出的全部 \(B,L,d\) 元素，\(|\Omega|=BLd=N\)；图像、文本随后在总损失中分别加权，并非合并成一个 \(N\)。默认函数没有额外的 \(\sigma^2\) 外层权重；C151 起可显式开启 valid，此时 \(\Omega_v=\{(b,\ell,j):v_{b\ell}=1\}\)、\(N_v=d\sum_{b\ell}v_{b\ell}\)，见 §7。

对**同一理想 delta/token 分布**，在 \(\sigma>0\) 时平滑 score 为 \(s^*=-(z-\mu)/\sigma^2\)；一维时均值记为 \(\mu\)，多维时第 \(r\) 个坐标的均值记为 \(\mu_r\)。固定评估时的 score，未归一化单坐标损失 \(\ell_r=A_r^2\) 的表示导数为

\[
\frac{\partial\ell_r}{\partial z_r}
=\frac{2[(1+\sigma^2)\mu_r-z_r]}{\sigma^2},
\]

而实际 mean 损失的逐坐标表示导数为

\[
\boxed{
\frac{\partial\mathcal L_{\mathrm{SA}}}{\partial z_r}
=\frac{2[(1+\sigma^2)\mu_r-z_r]}{N\sigma^2}
}
\]

（未归一化一维版本由 `currentCleanMeanDeltaAnchor_hasDerivAt` 验证；\(1/N\) 只是有限和求导。若 \(\sigma\) 逐样本变化，分母按该元素所属样本的 \(\sigma_b^2\) 计算。）所以：

- \(\mu=0,z=0\) 时表示导数为零，`currentCleanScoreAnchor_at_origin_hasDerivAt_zero` 已验证；Lean 为代数方便只假设 \(\sigma\ne0\)，实际噪声尺度应取 \(\sigma>0\)，\(\sigma=0\) 不能代入 delta score 公式；
- \(\mu\ne0\) 时可能产生共同平移，但不提供实例间区分方向，也不保证学到的 score 等于理想值；
- \(\mu\) 不是自动从 pooled 统计借来的均值，也不保证不同位置、 pad、模态共享同一 delta；
- 外层是否乘 \(\sigma^2\) 或 \(1/N\) 只缩放上述非零梯度，不改变括号零点，但会改变与其他损失的相对权重；
- \(z=(1+\sigma^2)\mu\) 只是瞬时表示梯度零点。对该理想 delta 模型，令 \(\delta=z-(1+\sigma^2)\mu\)，梯度下降使 \(|\delta|\) 增大，因此它**不是稳定平衡点、吸引目标或健康证书**。

**5. S1：noisy score 的有限对称噪声反例。** 对 \(\delta_\mu\) 在 \(y=z+\sigma e\) 处评估同一 stop-gradient 锚，理想 score 给出

\[
z+\sigma e+(1+\sigma^2)s^*(y,\sigma)
=\frac{(1+\sigma^2)\mu-z-\sigma e}{\sigma^2}.
\]

一维、外层 \(\sigma^2\) 版本对编码器输出 \(z\) 的表示导数为

\[
2[(1+\sigma^2)\mu-z-\sigma e].
\]

Lean `noisyMeanDeltaAnchor1_hasDerivAt` 验证该式。取有限噪声 \(e=\pm1\) 等权平均，平均表示导数为 \(2[(1+\sigma^2)\mu-z]\)，瞬时零点为 \(z=(1+\sigma^2)\mu\)，不是 \(z=\mu\)，也不是稳定点。特别在 \(\mu=z=0\) 时，单次 \(e\ne0\) 的表示导数为 \(-2\sigma e\ne0\)，但 \(e=\pm1\) 的平均导数严格为 0；`noisyDeltaAnchor1_gradient_nonzero_of_eps`、`..._symmetric_mean_deriv_at_zero` 与 `noisyMeanDeltaAnchor1_symmetric_mean_zero_at_scaled_mean` 固定了这些结论。若噪声 \(e\) 与 \(z\) 独立、\(\mathbb E e=0\) 且可交换期望与求导，则连续高斯情形也有 \(\mathbb E_e g=2[(1+\sigma^2)\mu-z]\)；该概率论推导未在 Lean 中形式化。

因此，noisy score 只能在**单次随机扰动**意义下打破完全对称，不能声称在期望/平均意义下提供非零确定性方向。参数梯度还需 \(J_{z,\theta}^\top g_z\ne0\)，并非上述表示导数非零的自动推论。零均值也不表示随机 SGD 完全无用：在直接更新 \(z\) 的理想化情形，\(\mu=z=0\) 时一步 \(z^+=2\eta\sigma e\)，故 \(\mathbb E z^+=0\) 而 \(\mathbb E\|z^+\|^2=4\eta^2\sigma^2d>0\)；真实编码器仍受雅可比、裁剪、Adam 和其他损失影响。不能把重新计算 \(s^*(z+\sigma e)\) 后的总导数当成 stop-gradient 训练梯度。有限 \(\pm1\) 反例已足以否定“任意对称噪声下平均非零”的一般主张。

**6. 候选优先级与实验门禁。**

1. 先审计现有重建、`cls_readout`、Gram/JEPA 和 score 路径在 \(B=1,g=1\)、\(z=0\) 与常数 \(z=c\) 下的**表示梯度和真实编码器参数梯度**；不要先新增复杂损失。
2. 若使用直接 \(z-a_i\) 残差，必须确认 \(a_i\) 与在线空间坐标一致、目标外部且不随当前塌缩同步变化；否则只能使用带显式 Jacobian 条件的学习式 \(q\) 版本。
3. 时间差分目标仅在真实轨迹或可靠对应关系上验证；不能以“序列内 token 很多”替代跨样本语义。
4. noisy score 不作为确定逃逸主通道；若保留实验，应明确其随机扰动职责、score 近似误差和均值抵消边界，并与输入特定锚分开归因。
5. 任何候选进入实现前，还需完成多维/实际读出的必要命题、GPU 开销评估，以及 \(B=1,g=1\)、\(g=4\)、\(B=2/4\)、变长 pad、DDP、resume、分布突变和 held-out 语义指标验证。Lean 的局部方向结论不替代这些门禁。

**7. 变长多模态的归一化候选：C151 已实现全局有效元素均值的可选臂；逐序列等权仍未实现。** 默认逐元素 mean 为 \(\sum_{b\ell j}A_{b\ell j}^2/(BLd)\)，等价于固定 \(L\) 时各序列先对 \(Ld\) 求均值再对 \(B\) 平均；它不是“漏除 \(B=1\) 因子”，但会让 pad 参与，并使长序列在总和中仍有更大权重。直接改成对 \(L\) 求和、对 \(Bd\) 求均值会把损失放大 \(L\) 倍，属于长度权重与损失尺度变更，不是纯 bug 修复。

对变长输入，更合理的长期候选是**按模态分别归一化的逐序列有效 token 均值**：

\[
n_b=\sum_\ell v_{b\ell}>0,\qquad
\mathcal L_{\mathrm{seq}}
=\frac1B\sum_{b:n_b>0}\frac1{n_bd}
\sum_{\ell,j}v_{b\ell}A_{b\ell j}^2,
\]

空序列不进入 \(B_{\mathrm{valid}}\)，必须显式旁路并报告 INVALID/SKIP，不能除以 0，也不能把全文本无有效位时保留全部 pad 的回退当作有效内容。该口径使每条有效序列等权、排除 pad，并避免文本长度直接放大单序列损失；图像与文本仍分别计算、分别应用 PAC/模态权重。另一种全局有效元素均值 \(\sum_{b\ell j}vA^2/(d\sum_bn_b)\) 则让每个有效 token 等权、长序列总贡献更大，二者不能混用。

在 DDP 下，rank-local 的“逐序列均值再对本地 \(B\) 平均”经 DDP 梯度平均后通常是 **rank 等权**；若要求全局序列等权，需按各 rank 有效序列数加权，若要求全局有效 token 等权，则需 all-reduce \(n_b\) 和平方和。梯度累积还会对各 microbatch 再除以 \(g\)，不同长度/序列数的 microbatch 权重也需明确。

**C151 实际实施的是另一种全局有效元素口径，而不是上述逐序列等权：**

\[
\mathcal L_{\mathrm{valid}}
=\frac{\sum_{b\ell j}v_{b\ell}A_{b\ell j}^2}
{d\sum_{b\ell}v_{b\ell}},
\qquad \sum_{b\ell}v_{b\ell}>0,
\]

空集返回连接预测的零；DSM 与 anchor 共用该归约。开启时还把 target valid 传给 score 主干 self-attention，因此同时改变 pad key 的信息混合，不能把实验差异只归因于分母。默认 `score_valid_mask=False`，旧 checkpoint 同样关闭。`MaskedJepaLoss` 的有效元素均值 / 空集命题支持有限代数边界；真实 attention、autograd 与训练收益由 CPU/GPU 回归和实验检验。

C151 的 C66-LIF/0.3B/B=1/g=4/100 步同初始化对照已完成：两臂稳定，最终 cfg 确认开关分别为 False/True。8 组 CE32 中仅 skip0/novalid/allmask 的 m1−m0 margin 区间为正（约 +0.00296，CI [+0.00060,+0.00581]），其余 7 组跨 0；source16 valid/novalid 的区间也均跨 0。held-out pooled i2t 为 0→1/32、t2i 均 1/32；图像全局 rank99=160 不变，文本 57→55、PR 7.70→6.76、top1 0.256→0.292。故不转默认、不扫权重 / 长度 / 归一化、不延长，也不把单个 CE 窗口或文本 std 变化称为配对 / 反塌缩成功。逐序列等权、DDP 全局 token / 序列加权与 resume 窗口语义仍未实现。详见 [C151 报告](../experiments/2026-12-10_c151-score-valid-mask/README.md)。

**8. 共享编码器时间梯度抵消的验证实验方案（E0–E3 设计；E0 的 C1–C3 标量 sanity 已运行）。** 目的不是只看 `grad_norm`，而是区分“表示梯度为零”“两帧各自有梯度但在共享参数处抵消”“不同参数层行为不同”和“其他损失掩盖了时间项”。理论对照采用帧级独立分支 \(z_0=E_\theta(x_0),z_1=E_\theta(x_1)\)，无跨帧注意力、循环状态或隐式时间依赖；若编码器联合读取整段 clip，应把 \(z_0,z_1\) 看成联合函数的两个输出，不能直接套用 \(J_0,J_1\) 两支公式，需对完整联合 Jacobian 重新推导。

2026-12-05 已在 CPU PyTorch 2.14.1 上用 float64 标量仿射编码器实际检查：C1 相同输入时 loss \(=0.81\)、权重与 bias 梯度均为 0；C2 不同输入但只训练共享 bias 时 \(z_0=0.71,z_1=-0.48\)、bias 梯度为 0；C3 改训练共享权重时梯度约为 \(7.106\)。这只验证最小计算图与符号，不代表真实网络、E1 或训练效果。完整 C0/C4/C5、E1–E3 尚未运行。

**E0：CPU 解析/合成单元测试。** 固定标量或一维小线性网络，目标 \(A\) 由 stop-gradient 外部张量给出，禁止用随 \(\theta\) 变化的在线 \(z_1-z_0\) 冒充固定目标。至少覆盖：

| 用例 | 构造 | 预期 |
|---|---|---|
| C0 零误差 | \(A=0,\Delta z=0\) | 两个表示偏导均为 0，作为平凡对照 |
| C1 相同输入 | \(x_0=x_1\)，共享确定性 \(E_\theta\)，\(A\ne0\) | \(\Delta z\equiv0\)、总参数梯度为 0；冻结除共享 bias 外的参数时，bias 两支贡献严格相反 |
| C2 不同输出、相同 bias Jacobian | \(x_0\ne x_1\)，冻结除共享 bias 外的参数，\(A\ne0\) | \(z_0\ne z_1\)，但 bias 的总梯度仍为 0；更早层可有非零梯度 |
| C3 不同权重 Jacobian | 只训练共享最后一层权重，\(x_0\ne x_1\) | 一般 \(J_0^\top A\ne J_1^\top A\)，总梯度非零；用解析公式或有限差分核对 |
| C4 独立参数对照 | 两帧使用 \(\theta_0,\theta_1\) 或两个独立头 | 拼接参数上的两个分支各自非零，不存在同一参数的直接抵消 |
| C5 多损失叠加 | 在 C1/C2 上加入已知 JEPA/重建平方项 | 时间项本身仍抵消，但总损失梯度可非零；用于区分“时间项无效”和“总训练仍有信号” |

用 `float64` 做解析与中心有限差分，合成精确零可要求 `allclose(atol=1e-10, rtol=1e-8)`；网络浮点误差下记录实际残差，不把阈值当成数学定理。优化器隔离测试使用 SGD、`weight_decay=0`、零历史动量；Adam 有旧动量或 weight decay 时，当前零梯度不保证参数不更新，不能混入结论。

**E1：固定真实批次的梯度解剖（不训练）。** 从固定验证集选 32 对真实对应帧/轨迹，保存输入、valid mask、教师目标 \(a_0,a_1\) 与 checkpoint 身份；另选 32 对非对应样本只作诊断负对照，不得据此训练伪造时间对应。分别在 tiny/small 或一个 GPU checkpoint 上以 \(B=1\) 逐对前向，保持 train/eval 模式、mask 和归一化一致。

对每个共享参数张量 \(p\)，令

\[
L_\Delta=\frac1d\|z_1-z_0-A\|_2^2,\qquad
r=z_1-z_0,
\]

（若使用 mean over \(B,L,d\)，记录相应 \(1/N\) 因子；这里固定一种归一化，不与未归一化公式混用。）在同一前向结果上构造只保留单条路径的 \(L_0,L_1\)：计算 \(L_0\) 时 detach \(z_1\)，计算 \(L_1\) 时 detach \(z_0\)。二者对当前参数的一阶贡献之和等于完整 \(L_\Delta\) 的梯度。逐参数记录

\[
g_0^p=\nabla_pL_0,\quad g_1^p=\nabla_pL_1,\quad g_\Delta^p=g_0^p+g_1^p,
\]

以及

\[
\kappa_p=\frac{\|g_\Delta^p\|}{\|g_0^p\|+\|g_1^p\|+\varepsilon},
\qquad
\cos_p=\frac{\langle g_0^p,g_1^p\rangle}
{\|g_0^p\|\|g_1^p\|+\varepsilon}.
\]

同时记录 \(\|A\|,\|r\|,\|\nabla_{z_0}L\|,\|\nabla_{z_1}L\|\)、各层 \(g_0,g_1,g_\Delta\) 范数、共享主干/模态接口/读出层的分层聚合，以及 JEPA、重建、score、align 各自梯度与 \(g_\Delta\) 的余弦。\(\kappa_p\approx0,\cos_p\approx-1\) 表示强抵消；\(\|g_0\|+\|g_1\|\approx0\) 则是两支本身无信号，二者必须分开。阈值应在 E0 校准后预先固定；可把 \(\kappa_p\le0.05\) 且 \(\cos_p\le-0.9\) 仅作为首轮“强抵消”筛查线，不作为普遍收敛判据。

**E2：短训练与损失响应。** 固定数据顺序、教师目标、初始化和种子，至少 3 个种子，比较：（i）无时间项 baseline；（ii）\(L_\Delta\)；（iii）已有时间 hinge；（iv）\(L_\Delta\) 与 hinge。先做 \(B=1,g=1\) 的严格单样本更新，再做 \(B=1,g=4\)；不得只报告 \(B>1\)。每 10–20 step 记录上述梯度分解、裁剪前后总范数、Adam 一阶/二阶矩、实际参数更新、各损失贡献和更新前后固定探针响应。训练前后各跑一次 E1，观察 \(J_0-J_1\) 是否随训练改变；不能只测初始化。

短时筛查可用 100–300 step，但它只用于决定是否值得长训，不证明收敛或泛化。若时间项损失下降而 \(g_\Delta\) 长期接近零，应检查是否只是教师目标/读数头在变化或差分恒等；若总梯度主要由其他损失维持，也不能把表征变化归功于时间项。

**E3：累积、DDP 与恢复。** 在 E2 发现强抵消时，再检查 \(g=4\) 的每个 microbatch 与累积后梯度：抵消可能发生在单对内部，也可能是不同 microbatch 求和后的结果。两 rank 测试分别记录 all-reduce 前后的 \(g_0,g_1,g_\Delta\)，确认 DDP 平均和 `ddp_world_size()` 损失缩放没有把统计因子与梯度抵消混为一谈；resume 后重复同一固定批次的 E1，核对 RNG、编码器模式、教师目标和优化器状态。

**裁决标准。** C1/C2 必须精确复现零总参数梯度，否则先查计算图、共享参数识别或实验实现。若真实数据上主要是 \(\|g_0\|+\|g_1\|\approx0\)，优先解决编码器/读出雅可比与目标可达性；若主要是 \(\cos\approx-1\) 的共享参数抵消，则说明“再加一个逐帧差分损失”不是充分方案，需重新审查帧间条件、动作/状态依赖、目标差分及两支共享方式。任何非对称 stop-gradient、单向预测、独立适配器或动作条件改造都会改变目标与梯度语义，必须另立数学推导和 Lean 门禁，不能作为本实验的默认修补。只有在固定 held-out 对应/预测、重建、检索或机器人物理指标上优于 baseline，且没有明显放大噪声/遗忘时，才考虑进入默认训练。


<a id="sec-2.2.14.25"></a>
#### 2.2.14.25 分组离差与更新响应如何进入小 batch 训练：合并、估计、梯度与目标相容性

> **状态（2026-12-05）**：DEV 候选；核心有限样本代数与方向导数已由 [`GroupedDispersion.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/GroupedDispersion.lean) 验证，且 `lake build LeanMath` 通过、无 `sorry`/新增公理：`C=W+B` 的双线性矩阵元版本、不相交完整序列的 `W/B/C` 合并、自由度加权恒等式、`W/B` 一阶方向导数、组合损失链式法则、组内—组均值方向交叉和为零、常数点零方向导数、单序列 Gram 秩界及两个有限 witness。**只读诊断已实现**：训练前向把完整序列的 \(W,G\) 传入 M̄ v3，window 精确累加，DDP 同次归并，EMA 作指数混合，\(B=C-W\) 仅用于 TensorBoard/checkpoint 查询；未据此新增或修改生产损失、归一化目标或训练控制器。实现回归覆盖直接拼接恒等、\(B=1,g=4\)、空 microbatch、v2 未知迁移与双/三 rank DDP。**尚未形式化**：跨序列求和后的总矩阵秩界与 between 的 \(G-1\) 秩界、(M25.7)–(M25.12) 的概率期望/相关 token 公式、完整多维坐标梯度的矩阵形式、真实编码器参数梯度、响应二次目标与控制器收敛。EMA 的 \(W/G\) 混合是工程摘要，不是有限样本精确并集；训练收益、语义正确性、最优权重和收敛性均未证明。与 §2.2.14.19 的关系是：那里给出信息分解与不可反推性，本节进一步回答“怎样合并、怎样归一化、梯度如何到达当前 token、何时目标互相冲突”；响应账本的基础定义见 §2.2.14.20，本节只补充更新解释与控制边界。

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
注意 (M25.5) 的额外项是**块全局均值差**，不是任意两条序列的均值差；它同时包含两块内部已有多少序列均值差异的信息。\(\mu\) 按 \(n_H\mu_H+n_K\mu_K\) 加权。摘要完成后，多块递推合并的只是 \(d\times d\) 矩阵、\(d\) 维均值和标量计数，不再依赖原样本数或序列数；基础 window 状态可只保存 \(C,W,\mu,N,G\)，其中 \(B=C-W\)。

若同一序列被截断到两个 microbatch、DDP 分片或流式块，\(W_H+W_K\) 不再等于完整 \(W\)。此时至少要为每条未完成序列保存 \((n_g,\mu_g,C_g)\)，先做组内 Chan/Pébay 合并；不能直接套用 (M25.3)。DDP 中不同 rank 持有不同完整序列时满足序列原子条件，但当前代码的 between 诊断仍是 rank-local；若未来使用全局 \(B\)，必须按 (M25.4) 合并 \(C\)，并显式 all-reduce \(W,N,G\) 或等价的组均值充分统计，不能把各 rank 的中心化 \(C\) 直接相加；同时保留本 rank 当前可微块的梯度路径。

**3. 变长文本的两种统计口径不能混用。** 上述 \(W/N\) 是 token 加权。若希望每条序列等权，需要额外状态
\[
V=\sum_g\frac{C_g}{n_g},\qquad
V_2=\sum_{g:n_g\ge2}\frac{C_g}{n_g},\qquad
G_2=\#\{g:n_g\ge2\}. \tag{M25.6}
\]
\(V/G\) 是序列等权的平均序列内离差；若只统计至少有两个有效 token 的序列，则使用 \(V_2/G_2\)。\(V\) 在完整序列不跨块时同样可加：\(V=V_H+V_K\)。仅凭 \(W,N,G\) 不能恢复 \(V\)，因为各 \(C_g\) 的缩放因子 \(1/n_g\) 不同。空序列不进入 \(G\)；singleton 序列是否进入分母必须由配置明确，不能有时按 \(G\)、有时按 \(G_2\)。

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

若**额外**假设一维 \(d=1\)、iid Gaussian、\(n_g\) 固定，则上述平方和分解给出
\[
\frac W{\sigma^2}\sim\chi^2_{N-G},\qquad
\frac B{\sigma^2}\sim\chi^2_{G-1},\qquad
\frac C{\sigma^2}\sim\chi^2_{N-1},
\]
且 \(W,B\) 独立，因而
\[
\operatorname{Var}(\widehat\Sigma_W)=\frac{2\sigma^4}{N-G},\qquad
\operatorname{Var}(\widehat\Sigma_B)=\frac{2\sigma^4}{G-1}. \tag{M25.10a}
\]
这解释了为什么长序列可以增加组内自由度，却**不会因为 \(L\) 很大而让组间均值估计的自由度超过 \(G-1\)**。这些是标准概率论核算，未在本仓库做概率论 Lean 形式化；token 相关或均值不同后，卡方分布、独立性和方差公式均不能直接沿用。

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
所以若同时要求 \(\breve\Sigma_W=I\)、\(\breve\Sigma_B=I\)、\(\breve\Sigma_C=I\)，三者一般不相容：前两者意味着 \(\breve\Sigma_C=2I\)。也不能把 \(B/G\)、\(B/(G-1)\) 与 \(B/N\) 当成同一个目标。历史 `token_between` 实验曾使用 \(B/G\) 并在等长 \(n_g=L=N/G\) 时把目标 \(I\) 解释为 \(\operatorname{Cov}(\mu_g)=I/L\)；该训练项已于 2026-12-05 删除，此口径仅保留作候选推导。它与 \(\widehat\Sigma_B=B/(G-1)\) 估计共同 token 协方差不是同一个目标。

若采用无偏口径且 \(q_W,q_B>0\)，则 \(q_W\widehat\Sigma_W=W\)、\(q_B\widehat\Sigma_B=B\)，所以 \(\widehat\Sigma_W=\widehat\Sigma_B=I\) 会推出 \(\widehat\Sigma_C=I\)；第三个等式目标在零集上冗余，但三项远离零点时的梯度权重仍可不同。即便如此，\(\widehat\Sigma_W=I_d\) 要求 \(q_W\ge d\)，\(\widehat\Sigma_B=I_d\) 要求 \(q_B\ge d\)。当 \(q_W<d\) 或 \(q_B<d\) 时，完整各向同性目标不可达，应使用显式无效状态、秩自适应目标或单边下界，而不是把结构性正损失全部解释为训练失败。

若只施加“不低于”的单边谱下界
\[
W\succeq q_W\tau_W^2I,\qquad B\succeq q_B\tau_B^2I,
\]
并同时要求总体总谱损失的零点 \(C=NI\)，则一个必要的相容条件是
\[
q_W\tau_W^2+q_B\tau_B^2\le N, \tag{M25.14}
\]
且两个矩阵下界若要求满秩，仍分别需要 \(q_W,q_B\ge d\)。当 \(\tau_W=\tau_B=1\) 时，(M25.14) 左侧为 \(N-1\)，标量尺度上尚有余量，但 \(W=q_WI,B=q_BI\) 的精确组合只给 \(C=(N-1)I\)，并不是 \(C=NI\)。因此单边 hinge 可以作为“最低保护”，不能声称它与总 gauss 的逐点零集完全相同。

**6. 当前块梯度：\(W/B\) 解耦的是两种离差的权重，不是扩展当前样本张成空间。** 以下 (M25.15)–(M25.18) 针对精确 Chan 合并的 window/calib⊕window：mask 与 \(n_g\) 固定，历史块 detach，只对当前可微块求导；不直接适用于 (M25.20) 的分数计数 EMA。设可微标量损失为 \(\ell(W,B)\)，取对称矩阵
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

分离目标的潜在收益可用矩阵级消去说明：若 \(C/N=I\)，总 gauss 的 \(A_C=0\)，但可能同时有 \(W/q_W\ne I\)、\(B/q_B\ne I\)，从而 \(A_W\ne0\) 或 \(A_B\ne0\)。例如 \(W=0,B=C=NI\) 时，总谱损失为零而组内目标仍显示赤字。可是由 (M25.15)，精确组内常数时 \(x_{gi}-\mu_g=0\)，所以 \(A_W\ne0\) 仍不产生当前组内梯度；同理，所有 \(\mu_g=\mu\) 时 \(A_B\ne0\) 也不产生组均值项。**分离 \(W/B\) 可以消除损失值和矩阵导数的相互抵消，却不能消除当前残差为零导致的梯度消失。**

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

它们只证明 \(C\) 不能区分这些结构，不证明所有序列都应具有相同均值、各向同性谱或最大组间分离。Lean 已覆盖：(i) 不相交完整序列的 \(W/B/C\) 合并；(ii) 单序列秩界与非零 \(qI\) 的 \(d\le n_g-1\) 必要条件；(iii) (M25.15)–(M25.18) 的双线性方向导数、组合损失链式法则、组内—组均值方向交叉和为零及常数点零导数；(iv) 自由度求和及归一化加权恒等式。跨序列矩阵秩求和、between 的 \(G-1\) 秩界及 \(V=V_2\) 已由 [§2.2.14.26](#sec-2.2.14.26) 的 `RankDeficiencyMemory.lean` 补证；完整坐标梯度的矩阵/向量整理，以及不同归一化下全部目标相容条件仍待形式化。(M25.7)–(M25.12) 若需要概率论严格形式化，应另按实际独立性假设处理，不能冒充现有 Lean 已覆盖。响应部分可先对二次目标精确验证 \(r=g^\top u+\tfrac12u^\top Hu\)，一般光滑目标只保留 (M25.22) 的局部解析边界；该响应命题本轮也未写入 Lean。

推荐顺序是：**先只读保存 \(W,B,V,G,G_2,N\) 和当前块/历史块分离的证据，同时记录更新响应；确认失败确实位于哪个分量后，再选择一个有界的 \(W\) 或 \(B\) 辅助目标。** 2026-12-06 的 B=1/g=4 短训诊断已在真实尖峰中观察到 W 与 B 均可显著升高；但关闭 token 谱势和高阶项后，online 图像仍出现中心能量瞬态与 recon/cross 上升，说明二者是放大器而非已确认的唯一触发因素。因此本轮不新增 W/B 损失、不启用谱势加帽，也不把 Chan 均值差 witness 当作完整根因；详见 [尖峰归因报告](../experiments/2026-12-06_b1-spectral-spikes/README.md)。

若新项只是 \(C\) 的线性函数，或在目标失败状态下 \(A_Wx_c\)、\(A_By_g\) 与现有梯度相比没有可测的有效增益，就不增加记忆/损失。验收必须覆盖 \(B=1,g=1\)、\(B=1,g=4\)、\(B=2/4\)、变长 pad、DDP、resume、分布突变和 held-out 语义指标；不能只以 \(W/B\) 上升或总 loss 下降判定成功。三档实现应复用同一矩阵算子和配置，不新增可学习参数：当前块计算 \(W\) 与 \(C\) 同为 \(O(Nd^2)\)，每次摘要合并为 \(O(d^2)\)，基础状态为 \(O(d^2)\)，逐序列均值的临时状态为 \(O(Gd)\)。以 \(d=768\) 为例，单个 fp32 \(W\) 矩阵约 \(2.25\) MiB；若再保存 \(V\) 或多份 EMA，应按实际槽数另计。更新响应账本的主要成本是周期性固定探针的 `no_grad` 前向，而不是 \(d\times d\) 状态。CPU tiny 走相同数学，GPU 保持 fp32 累加、一次 matmul 和可选 SDPA/编译路径，不引入 \(N\times N\) 核矩阵或逐序列串行循环作为默认路径。


<a id="sec-2.2.14.28"></a>
#### 2.2.14.28 C192：逐块前缀谱到最终 window 的一阶差分回放（默认关闭的实验开关）

**问题与定义。** 生产中第 \(k\) 个 microbatch 的 gauss token 谱使用“calib \(\oplus\) 截至当前块的 window”矩 \(P_k=(n_k,\mu_k,C_k)\)，而一个 optimizer step 有 \(g\) 块。C176/C177/C180 已表明逐块前缀目标与最终联合矩目标的表示/参数梯度并不相同。C192 不改变原损失值、不替换 M̄，只在所有主 microbatch backward 后补一次一阶方向差分。令 \(F=P_g\) 为最终 calib\(\oplus\)window 矩，\(X_k\) 为第 \(k\) 块干净 online 有效行，且
\[
L(P)=\frac1d\left\|\frac{C}{n}-I\right\|_F^2,\qquad
A(P)=\frac{2}{dn}\left(\frac{C}{n}-I\right),\qquad
G^P_{ij}=2\big[(X_k-\mu_P)A(P)\big]_{ij}.
\]
这里 \(n\) 在对当前行求导时作为该次聚合的常数计数；\(A\) 对称，且中心化行和为零，所以 \(\mu_P\) 随当前块变化不增加额外行梯度项。对模态 \(m\)，设原始 `token_spectral_weight=w`、PAC/Adapt/等权模态系数为 \(s_{m,k}\)，训练代码另有固定的 \(1/g\) 平均尺度。补入的 detached 行系数为
\[
\boxed{\Delta G_{m,k}=\frac{w\,s_{m,k}}{g}\big(G^F_{m,k}-G^{P_k}_{m,k}\big),}
\qquad
\widehat g_{m,k}=\frac{\partial}{\partial X_k}\sum_{ij}X_{k,ij}\Delta G_{m,k,ij}=\Delta G_{m,k}.
\]
因此旧前缀梯度加差分后的行方向为 \(w s_{m,k}G^F_{m,k}/g\)。三块独立叶子的 Python fp64 测试将“旧前缀 autograd + 校正”与直接最终联合目标梯度逐块比较并通过；这不是仅比较损失标量。最后一块在无额外 observe 时通常已有 \(P_g=F\)，校正严格为零；实现只有在 \(n,\mu,C\) 逐位相等时才跳过其回放，非空 calib 的不同 Chan 结合顺序若产生舍入差异则保留回放。

**实现与状态边界。** 开关为 `joint_window_spectral_correction` / `--joint-window-spectral-correction 1`，默认 `False`。每次 `forward_losses` 在实际谱门控确定后保存输入的 detached 图像/文本、valid、前缀矩、\(w,s_{m,k}\) 与 active 位；步末重新执行该侧**干净 online encoder**，不经过 mask/reader/decoder/target/anchor，也不调用 `memory_bank.observe`、不写 window/EMA/checkpoint。系数和 \(\mu\) detach，只保留一个显式 \(X_k\) 因子；若把 \(X_k-\mu\) 也作为可微因子，会错误得到两倍方向。统计以 `joint_window_*` 写入 TensorBoard，旧 `loss`、各 `loss_contrib_*`、前缀谱诊断和 M̄ 状态不变。校正与其他梯度一样在 optimizer 前累计，并受同一全局裁剪。

当前只允许单 rank、`spectral_reg="gauss"`、`spectral_smallbatch_mode="full"`、M̄ 已启用；DDP、rank-adaptive 和其他谱势显式拒绝，而不是静默使用错误尺度。`world_size=1` 时无需额外 DDP world 因子；若以后支持 DDP，必须重新推导全局矩与梯度同步。resume 禁止切换该开关，新课程用 `--init-from`。严格 \(g=1\) 在实数代数上只有一个前缀且 \(P_1=F\)，校正为零；实现仅在 \(n,\mu,C\) 逐位相等时跳过，因此空 calib 的已测路径零 replay，而非空 calib 的不同 Chan 结合顺序若产生 fp32 舍入差，仍可能有极小回放，不能宣称所有恢复状态下都逐位零。\(n<2\) 或 \(d<2\) 沿用零旁路，空 valid 行不回放。

**算力、显存与随机性。** 以 \(B=1\) 为基准，最多新增 \(2(g-1)\) 次单模态干净 encoder 前向及相应反向；最后零差分校正、active=0 或模态尺度为 0 的侧不执行。每次只保留一个回放图并立即 backward，不跨 microbatch 保存主计算图，因此峰值由单块回放决定，而不是 \(g\) 块联合图。系数计算为 fp32/fp64 的 \(X_cA\) 矩阵乘，成本 \(O(Nd^2)\)，无 \(N\times N\) 核矩阵；不声称已在 0.3B/1B 上测得净加速或固定显存数字。回放假设同一参数版本、同一输入和确定性 inference-mode 干净编码可重现原 \(X_k\)；当前主路径无 dropout，且 optimizer 在全部 microbatch 后才 step。若未来引入随机深度/dropout 或 encoder 内部随机缓存，必须固定 RNG、保存原激活或重新审查梯度一致性，不能默认两次编码相同。

**Lean 与结论边界。** `JointWindowSurrogate.lean` 证明固定 \(G\) 的线性行 surrogate 沿 \(X+tV\) 的方向导数为 \(\sum_{ij}V_{ij}G_{ij}\)，并把合并 Gram 的行方向系数 \(2\sum_k(X_{ik}-\mu_k)D_{kj}\) 整理为同一 \(G_{ij}\)；`ChanCurrentGradient.lean` 提供合并 Gram 的真实路径导数。\(dL/dC\) 公式及完整编码器 autograd 由 Python 数值测试锁定。上述结论只覆盖构造点的**一阶表示方向**：不证明校正后的标量损失值等于最终联合损失，不覆盖历史块对彼此的联合导数、二阶/Hessian、裁剪后方向、Adam/8-bit 状态、EMA、数据顺序或收敛；也不保证参数梯度非零、语义配对、反塌缩或 held-out 收益。

**C192 百步单 seed 结果：未通过稳定收益门禁，保持默认关闭。** C66-LIF 初始化、0.3B、B=1/g=4、100 步、同配置顺序 A/B 均无 NaN/OOM；joint 每步图/文各 3 次非零 replay，step10–100 中位墙钟约 +3.5%，`gpu_mem_gb` 基本不变。两臂后期几乎全部被全局裁剪（step≥10 均为 87/91），所以不能把裁剪前的方向修正当成等比例实际更新。joint 的图像 final-window PR/d 中位数约 0.0874→0.0936，但文本约 0.0200→0.0185、rank99 中位数 19→17；held-out 聚合谱也是图像 PR 39.59→42.23、文本 7.88→6.71。8 格 CE32 中仅 valid/skip0/all-mask 的 Δmargin CI 未跨 0（+0.00256，[+0.00027,+0.00509]），skip32/no-valid 不复制且未做多重比较校正；source16 两协议配对 CI 均跨 0。pooled own−other 余弦 +0.000355→+0.000166、平均 rank 15.41→15.72，i2t/t2i=1/32/1/32→1/32/2/32。故不转默认、不扫权重、不延长或扩大 B；详见 [C192 报告](../experiments/2026-12-10_c192-joint-window/README.md)。该结果只覆盖单 seed、100 步、单卡 full gauss 和当前配方，不否定其他窗口长度、裁剪策略或支持量下的一阶构造本身。

<a id="sec-2.2.14.27"></a>
#### 2.2.14.27 联合模态向量与跨模态二阶矩：配对单位、Chan/EMA 与实现边界（DEV；独立工具，未接训练）

**定义。** 对每个观测序号 \(b\)，必须先有已验证的配对 \((I_b,T_b)\)，再定义
\[
u_b=\begin{bmatrix}u_{I,b}\\u_{T,b}\end{bmatrix},\qquad
u_{I,b}\in\mathbb R^{d_I},\quad u_{T,b}\in\mathbb R^{d_T}.
\]
允许的单位包括：(i) 同一图文样本的 pooled/序列表示；(ii) 显式对齐的 patch–词元/region–phrase 行；(iii) 保留 query/source 角色与 mask 的 reader 状态对。**不得把同一文本的全部 token 与全部图像 patch 的笛卡尔积当作真实配对。** 仅把两个独立 token 集合拼接也不产生跨模态对应。

对 \(n\) 个有效配对行，定义
\[
\mu_I=\frac1n\sum_b u_{I,b},\quad \mu_T=\frac1n\sum_b u_{T,b},
\]
\[
C_{II}=\sum_b(u_{I,b}-\mu_I)(u_{I,b}-\mu_I)^\top,\quad
C_{TT}=\sum_b(u_{T,b}-\mu_T)(u_{T,b}-\mu_T)^\top,
\]
\[
\boxed{C_{IT}=\sum_b(u_{I,b}-\mu_I)(u_{T,b}-\mu_T)^\top\in\mathbb R^{d_I\times d_T}.}
\]
\(C_{TI}=C_{IT}^\top\)，联合 \(C\) 的四个子块为 \(C_{II},C_{IT},C_{TI},C_{TT}\)；总体协方差分母为 \(n\)，不是 \(n-1\)。空集返回 n=0、零均值/矩阵，不计算 NaN；任一侧缺失有效行的配对不能进入。

**J1（精确 Chan 合并；已 Lean）。** 对非空 disjoint \(A,B\)，\(N=n_A+n_B\)，\(\delta_I=\mu_{IA}-\mu_{IB}\)、\(\delta_T=\mu_{TA}-\mu_{TB}\)，
\[
\boxed{C_{IT}=C_{IT,A}+C_{IT,B}+\frac{n_An_B}{N}\delta_I\delta_T^\top.}
\]
证明直接复用 `CumulativeMemory.m1_bilinear_law_total`，但实例化的是两个不同的标量坐标序列 \(u_{i,p},v_{i,q}\)，不要求 \(d_I=d_T\) 或 \(u=v\)。Lean：`JointCrossMoments.cross_chan_merge`。这是有限实数代数；不证明真实数据配对、掩码、kernel 或语义。

**J2（单例；已 Lean）。** 单个配对行的块内 \(C_{IT}=0\)，Lean：`crossOn_singleton`。因此 pooled B=1 的当前块不能估计非零跨模态协方差；跨 step 合并必须依赖不同样本及其均值漂移项。图像仍有256 patch、文本有多个 token 时，token 行 n 不等于 B=1，但只有显式一一配对后才能使用本联合统计。

**EMA。** 与当前 `_ema_merge` 同口径，令 \(w_A=1-\alpha,w_B=\alpha\)、\(\widetilde n=w_An_A+w_Bn_B\)，则
\[
\widetilde\mu_I=\frac{w_An_A\mu_{IA}+w_Bn_B\mu_{IB}}{\widetilde n},
\]
\[
\boxed{\widetilde C_{IT}=w_AC_{IT,A}+w_BC_{IT,B}
+\frac{w_Aw_Bn_An_B}{\widetilde n}\delta_I\delta_T^\top.}
\]
\(\alpha=1\) 或旧记忆为空时取新块。该形式是**加权矩递推**；当 \(0<\alpha<1\) 时，\(\widetilde n\) 是指数加权计数，不满足普通有限并集的 \(n-1\) 秩界，也不自动是当前真实总体协方差。若 \(w_A=0\)，不访问旧均值。均值漂移项不能省略；只衰减旧 \(C_{IT}\) 与当前 \(C_{IT,B}\) 不是混合分布的完整交叉中心矩。

**梯度与状态。** 独立工具的精确 `merge` 默认保留输入梯度，由调用方决定是否 detach 历史；`ema_merge` 默认 detach 旧状态，只让当前块及必要的新均值进入梯度。空块与 n=1 不伪造相关系数；如需归一化 \(R_{IT}=C_{IT}/\sqrt{\operatorname{diag}C_{II}\operatorname{diag}C_{TT}}\)，必须另给方差 epsilon、有效维、支持量和零/空集规则。当前实现不包含 SVD、CCA、白化、InfoNCE 或任何跨模态训练损失，也不证明联合 \(C\) 的 PSD/SVD 反向性质。

**用途边界。** 该工具只提供可合并的二阶分布摘要。全局 \(C_{IT}\) 可由长度、场景、模板、共有均值或非配对混合产生；它不提供样本级身份、phrase–region grounding、独立样本数、非平稳当前真值、语义泛化或训练收益。联合二阶满秩也不蕴含语义对齐。未接入 `CumulativeMemoryBank`、`forward_losses`、optimizer、DDP 或 checkpoint 主格式，因此旧 ckpt 不新增必需字段，恢复语义不变。

**C94 首次只读实证（2026-12-08；C66-LIF step100，不据此接入损失）。** 对 5 个 Flickr val 窗口各 64 个 B=1 配对的有效 token masked-mean 行，逐单例做精确 Chan 合并并计算 \(C_{IT}\)。以固定两侧行、打乱文本行的 2000 次置换为零分布，归一化 Frobenius 能量的经验单侧 \(p\) 在 skip0/64/128/192/256 约为 0.0435/**0.0030**/0.0950/0.4568/0.2889；仅 skip64 在 Frobenius/nuclear/top1-SV 上一致偏强，skip128 只有 nuclear 较弱，后补 skip192/256 不复现。文本 log-length 的单变量线性 \(R^2\) 约0.20–0.27；同窗口长度线性残差后，Frobenius \(p\) 为0.137/0.002/0.004/0.204/0.451，仍无跨位置一致性。原始64候选 pooled top1 基本为1/64；前32→后32、λ=10 的 \(I\to T\) ridge 在后半的 top1 为0–2/32，只有 skip0 的 margin 置换 \(p≈0.002\)，其余≈0.10–0.20。

因此这些结果**不支持把 pooled \(C_{IT}\) 的 Frobenius/nuclear/top1-SV 直接最大化**：窗口级共变、有限样本能量和正确样本排序的跨半窗泛化是三件不同的事。置换只固定两侧行分布，不是图像簇感知或语义硬负例零分布；同窗口长度回归不控制词频、句首、场景、模板或非线性长度，64行也不是64个独立图像簇。skip192/256 是观察前三窗后补的位置检查，不是预注册独立复现，且未做多重比较校正。本项没有新损失或新 Lean 命题；J1/J2 的范围不变。详见 [C94 报告](../experiments/2026-12-08_c94-pooled-cross-moment/README.md)。

<a id="sec-2.2.14.26"></a>
#### 2.2.14.26 秩亏目标、序列等权摘要与新记忆命题包（DEV，未实施）

> **状态（2026-12-05）**：本节承接上一轮“先做优先级 1/2，再为 RFF 均值和方向原型各建独立命题包”的数学审查，不改变当前模型、损失、配置、checkpoint 或训练入口。优先级 1/2 的最小代数由 [`RankDeficiencyMemory.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/RankDeficiencyMemory.lean) 覆盖；三个新文件均已通过 `lake env lean` 单文件编译和全量 `lake build LeanMath`。RFF 与方向原型分别由独立文件覆盖。证明只处理有限样本实数代数、合并和条件性一阶方向，不证明训练收敛、语义恢复、真实 GPU 效率或收益。当前运行事实仍以 [现行契约](current-contract.md) 与源码为准。

**1. 优先级 1：秩自适应的完整零集与支持量。** 沿用 [§2.2.14.21](#sec-2.2.14.21) 的 \(\Sigma=C/n\)、\(T=\operatorname{tr}\Sigma\)、\(S=\|\Sigma\|_F^2\) 和
\[
L_r=\frac{S-2T+r}{r},\qquad r=\min(n-1,d),\quad r>0.
\]
此前已知 \(L_r\ge(T/r-1)^2\ge0\)，且 \(L_r=0\) 推出 \(T=S=r\)。另有一个不需要 PSD、低秩支撑或矩阵—特征值接口的恒等式：
\[
L_r=\frac{d}{r}L_{\rm full}+1-\frac{d}{r},\qquad
L_{\rm full}=\frac{S-2T+d}{d}.
\tag{R26.0}
\]
因此 \(r<d\) 时，rank-adaptive 并不提供新的谱梯度方向；在同一 \(\Sigma\) 与同一可微点，它把 full gauss 的损失值按上式重标定，且对 \(\Sigma\) 的导数为 \((d/r)\nabla_\Sigma L_{\rm full}\)。经同一编码映射反传后，表示与参数梯度也按该常数比例缩放（忽略数值误差）；动态 \(r(n)\) 只在固定 n 的当前块内视为常数，跨 microbatch 改变 r 不等同于单一固定权重。把它称为“只约束可估计子空间”只描述其零点/正值结构，不能推断它会恢复缺失方向、改善小 batch 稳定性或等价于一种新的反塌缩机制。`rankAdaptiveSpectralLoss_eq_scaled_full_gauss` 已由 `FiniteSampleGeometry.lean` 证明；自动微分、动态 \(r(n)\)、优化动力学与收益仍不在该代数命题内。

在显式特征值支撑 \(s\) 上，若 `SupportedOn λ s` 且 \(|s|\le r\)，现在可进一步得到
\[
\boxed{L_r=0\iff |s|=r\ \land\ \forall i\in s,\ \lambda_i=1.}
\tag{R26.1}
\]
证明不要求额外假设 \(\lambda_i\ge0\)：由 \(T=S=r\) 得 \(\sum_{i\in s}(\lambda_i-1)^2=|s|-r\)，左侧非负且 \(|s|\le r\)，故 \(|s|=r\) 且各项为零。对应 Lean：`rankAdaptive_eq_zero_iff_ones_on`。

这里的 \(s\) 是**显式给出的至多 \(r\) 个可能非零特征值位置**。从“矩阵秩 \(\le r\)”经谱定理得到这样的 \(s\)，以及对称矩阵 Frobenius 范数与 \(\sum_i\lambda_i^2\) 的完整接口，仍未在本命题包中连接。因此不得把 R26.1 直接表述成“任意 PSD 矩阵的全部零集已 Lean 证明”。\(r=0\)、\(n<2\)、空集合、零迹和非有限输入仍必须是 INVALID/SKIP，而不是“零损失即健康”。

\(r\) 只能由预先声明的样本支持量和 \(d\) 决定，不能随实测有效秩下调；后者会使目标跟随塌缩。对精确 window/calib 并集，\(n\) 是实际观测计数。EMA 槽的分数 \(n_\alpha\) 不满足这一前提，见第 4 小节。

**2. 优先级 2A：跨序列 \(W\) 的秩求和。** 使用 [§2.2.14.25](#sec-2.2.14.25) 的完整序列组 \(g\)、\(n_g>0\)、\(N=\sum_gn_g\)，有
\[
\boxed{\operatorname{rank}W
\le\min\left(d,\sum_g\min(d,n_g-1)\right)
\le\min\left(d,\sum_g(n_g-1)\right)
=\min(d,N-G).}
\tag{R26.2}
\]
第一步是矩阵和的秩不超过各矩阵秩之和，第二步复用每条序列的 Gram 秩界。对应 Lean：`groupGram_eq_positionGram`、`withinFullMatrix_eq_pooledGram`、`within_rank_le_sum_min`、`within_rank_le_min_dim_N_sub_G`。这里允许不同序列的像空间重叠；不等式不声称这些方向互不相同，也不声称实测秩达到上界。

**3. 优先级 2B：变长 \(B\) 的 \(G-1\) 秩界与 \(V=V_2\)。** 对序列均值 \(\mu_g\)、全局 token 加权均值 \(\mu\) 和
\[
B=\sum_gn_g(\mu_g-\mu)(\mu_g-\mu)^\top,
\]
有
\[
\boxed{\operatorname{rank}B\le\min(d,G-1).}
\tag{R26.3}
\]
证明把 \(B\) 的像纳入中心化组均值的张成空间，再利用 \(\sum_gn_g(\mu_g-\mu)=0\) 删去一个非空组，故至多需要 \(G-1\) 个生成元。对应 Lean：`between_mulVec_in_meanSpan`、`between_mulVec_mem_centeredMeanSpan`、`centeredMeanSpan_eq_erase`、`between_rank_le_pred_G`、`between_rank_le_min_dim_pred_G`。前提是 \(G>0\) 且每组 \(n_g>0\)；\(G=1\) 时 \(B=0\)，空序列不进入 \(G\)。该界不要求等长序列。

若要序列等权的组内摘要，定义
\[
V=\sum_g\frac{C_g}{n_g},\qquad
V_2=\sum_{g:n_g\ge2}\frac{C_g}{n_g}.
\]
因为 \(n_g=1\Rightarrow C_g=0\)，所以
\[
\boxed{V=V_2.}
\tag{R26.4}
\]
因此不需要保存两份矩阵；真正需要分别保存的是全部非空序列数 \(G\) 与 \(n_g\ge2\) 的序列数 \(G_2\)。序列等权平均分别是 \(V/G\) 或 \(V_2/G_2\)，二者分母不同。对应 Lean：`seqWeighted_eq_seqWeighted2`、`groupGram_zero_of_le_one`。完整序列不跨块时，\(V\) 与 \(W\) 一样对序列集合可加：`seqWeighted_union`。仅凭 \(W,N,G\) 仍不能恢复 \(V\)；若未来采用该口径，必须新增 \(d\times d\) 状态及相应完整度，不能在旧 checkpoint 上把缺失 \(V\) 补零。

R26.2–R26.4 仍是统计结构与支持量命题，不证明“所有序列均值应当各向同性”，也不改变 [§2.2.14.25](#sec-2.2.14.25) 已给出的当前块梯度公式和常数点零梯度边界。当前持久化 \(W/G\) 仍主要是只读诊断；\(V/V_2\)、新损失和控制器均未实施。

**C135 首次离线 W/V 对照（2026-12-09；不授权实现 V 损失）。** 在 C66-LIF/GELU step100 的64个真实 eval 序列上，对连续 G=1/4/32 分组分别计算 \(W/N\) 与 \(V/G\)。G=4 的16个 chunk 中，文本 PR/d 的 \(V-W\) 中位约 −0.00029（LIF）/−0.00015（GELU），top1 能量中位反而约 +0.011/+0.009，且个别 chunk top1 下降约0.12；图像各序列等长256，故 W=V。G=32 每臂只有2个并集，文本 W rank99 约64–68，但 rank99/\((N-G)\) 仅约0.25–0.27。故没有证据把“长序列 token 加权主导 W”当作当前文本谱集中的主要原因，不新增 V 状态或训练目标。该审计只覆盖保存的 eval 行，不覆盖训练分布、跨 step 漂移、梯度或语义；PR/top1/rank99 不证明配对或反塌缩收益。详见 [C135 报告](../experiments/2026-12-09_c135-sequence-within-v/README.md)。同报告的4例 C66-LIF B=1 梯度预检中，\(w=0.05,r_{\rm goal}=4\) 的 within-PR 只有文本活跃，全可训练梯度 L2 约0.0045–0.0129，但这只是固定权重/样本的当前梯度，不是 Adam 更新、最终窗口或百步效果证据；C134 的独立训练需另行评价。

**4. EMA 不能套用有限并集的 \(n-1\) 秩界。** 一个抽象凸混合 witness 取
\[
C_A=\operatorname{diag}(2,0),\quad C_B=\operatorname{diag}(0,2),\quad
C_\alpha=\tfrac12C_A+\tfrac12C_B=I_2,
\]
同时令 \(n_\alpha=5/2\)。则
\[
\operatorname{rank}C_\alpha=2>n_\alpha-1=\tfrac32.
\tag{R26.5}
\]
对应 Lean：`ema_fractional_count_rank_counterexample`。这不是当前 `_ema_merge` 的完整 Chan 公式，只否定“把分数 \(n_\alpha\) 当成真实样本数后直接使用 R26.2/R26.3”的一般推理。EMA 的 \(W_\alpha,G_\alpha,B_\alpha\) 仍是指数混合摘要；若以后用于损失，必须另证其归一化、秩/支持量、陈旧表示混合和 resume 语义。

**5. 小 batch、成本与下一道门禁。** 严格 \(B=1,g=1\) 且只有一条序列时，\(G=1,B=0\)，\(W=C\)；若该序列再完全恒定，则 \(W=0\)。\(V\) 不增加新的样本间信息。\(B=1,g>1\) 或 DDP 可增加完整序列组，但当前块梯度仍受当前残差与 Jacobian 限制。基础 \(W/V\) 各为 \(O(d^2)\)，逐序列均值临时状态为 \(O(Gd)\)，当前块计算可沿用一次 mask 聚合与 \(O(Nd^2)\) matmul；多 EMA 槽、DDP gather 和 autograd 临时量必须另计。

若继续向实现推进，顺序应是：先只增加 \(G_2\) 与必要的 \(V\) 只读统计，核对直接并集恒等、空/singleton、变长 pad、跨 microbatch/DDP 和旧 checkpoint 未知状态；再决定是否使用序列等权目标。任何新训练项仍需单独推导目标尺度、零集和当前块梯度，并验证 \(B=1,g=1/g=4\)、DDP、resume 与 held-out 语义指标。本节不授权直接开启新损失。

**6. 独立命题包索引。**

- RFF 均值：见本节第 7 小节与 `RFFMeanMemory.lean`；它处理非中心有限特征均值的合并和单样本方向导数，不声称恢复完整分布。
- 方向原型记忆：见本节第 8 小节与 `DirectionPrototypeMemory.lean`；它处理固定历史键直接进入表示梯度的代数，不声称满秩参数更新或陈旧目标安全。

**7. RFF 均值命题包。** 固定连续特征映射 \(\phi:\mathbb R^d\to\mathbb R^m\)，保存非中心特征均值，而不是完整联合矩：
\[
\bar\phi(X)=\frac1n\sum_{i=1}^n\phi(x_i),\qquad n>0.
\tag{R26.6}
\]
同一固定映射下，两个不相交块的精确合并为
\[
n=n_A+n_B,\qquad
\bar\phi=\frac{n_A\bar\phi_A+n_B\bar\phi_B}{n}.
\tag{R26.7}
\]
它不需要 Pébay 高阶交叉项，因为保存的是非中心一阶特征均值。历史块 detach、当前块带梯度时，梯度局部性仍来自“合并均值只含历史常数与当前特征均值”。

若目标为固定 \(\phi_*\)，损失取
\[
\mathcal L_\phi=\|\bar\phi-\phi_*\|_2^2,
\]
固定 \(n\)、仅扰动一个当前输入 \(x_i(t)=x_i+tv\)，则
\[
\left.\frac{d\mathcal L_\phi}{dt}\right|_{t=0}
=\frac2n\sum_{j=1}^m(\bar\phi_j-\phi_{*,j})\,
D\phi_j(x_i)[v].
\tag{R26.8}
\]
特别地，\(n=1\) 时无需任何跨样本中心化：
\[
\nabla_x\mathcal L_\phi
=2J_\phi(x)^\top(\phi(x)-\phi_*).
\tag{R26.9}
\]
所以 \(\phi(x)\ne\phi_*\) 只是损失非零；表示梯度非零还要求 \(J_\phi(x)^\top(\phi(x)-\phi_*)\ne0\)。这与协方差在当前 \(x_i=\mu\) 时的零因子不同，但仍不推出编码器参数梯度非零。

对标准随机余弦特征
\[
\phi_j(x)=\sqrt{\frac2m}\cos(w_j^\top x+b_j),
\]
固定 \(w_j,b_j\)，在 \(X\sim\mathcal N(0,I_d)\) 下有
\[
\mathbb E\cos(w_j^\top X+b_j)
=e^{-\|w_j\|^2/2}\cos b_j,
\qquad
\phi_{*,j}=\sqrt{\frac2m}e^{-\|w_j\|^2/2}\cos b_j.
\tag{R26.10}
\]
因此有限特征的目标一般不是零；只有对随机相位或特征分布另取平均时，才能说某些期望为零。\(w_j,b_j\)、核带宽、特征版本和 \(\phi_*\) 必须固定并随 checkpoint 保存，否则历史均值不能与当前特征直接合并。

**零集边界。** \(\mathcal L_\phi=0\) 只表示有限特征均值等于 \(\phi_*\)，不表示真实分布等于高斯，也不表示协方差满秩。一个最简单的有限反例是 \(d=m=1,\phi(x)=\cos(wx)\)、\(b=0,w\ne0\)：两个不同的常数分布 \(\delta_0\) 与 \(\delta_{2\pi/w}\) 都有 \(\phi=1\)，因而特征均值和损失完全相同。即使使用多个随机频率，也只能声称近似指定核均值，不能把有限 \(\phi\) 的零点当成完整分布健康证书。

**成本与恢复。** 状态为 \(O(m)\)，特征计算为每个当前 token 一次 \(O(md)\) 投影及逐元素余弦，无需 \(N\times N\) Gram 或 \(d^3/d^4\) 联合矩。多模态/空间是否共享特征映射需明确；不同空间的 \(\bar\phi\) 不能直接合并。EMA 后的 \(\bar\phi_\alpha\) 是指数混合向量，不再是有限样本均值，不能沿用 R26.7 的精确样本并集解释。

**Lean 最小命题包（已通过 `lake env lean` 单文件编译）。** [`RFFMeanMemory.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/RFFMeanMemory.lean) 已证明：`featureMean_union_merge`（同一 \(\phi\) 下两个不相交子集的加权合并）、`featureSquared_path_hasDerivAt` / `singleton_feature_loss_deriv`（给定特征坐标导数 \(D\) 的平方损失方向导数）、`cosineFeature_path_hasDerivAt`（具体余弦投影的链式导数）以及 `cosine_feature_constant_distributions_collide`（\(\delta_0\) 与周期点的特征碰撞）。文件没有形式化 RFF 的高斯相位期望 R26.10、特征近似误差、完整 \(m\) 维均值损失的有限和梯度、参数 Jacobian 或分布零集；这些仍需后续命题，不得把上述定理扩大解释。

**8. 方向原型记忆命题包。** 设有 \(K\) 个 stop-gradient 历史键 \(a_j\in\mathbb R^d\)，当前表示为 \(x\)，相似度 \(s_j=a_j^\top x\)。采用带固定目标 \(c_j\) 的二次型
\[
\mathcal L_A(x)=\sum_{j=1}^K\omega_j(a_j^\top x-c_j)^2,
\qquad \omega_j\ge0.
\tag{R26.11}
\]
记 \(r_j=a_j^\top x-c_j\)，则
\[
\boxed{\nabla_x\mathcal L_A=2\sum_j\omega_jr_j a_j.}
\tag{R26.12}
\]
沿固定方向 \(v\) 的路径导数为
\[
\left.\frac{d}{dt}\mathcal L_A(x+tv)\right|_{t=0}
=2\sum_j\omega_jr_j(a_j^\top v).
\tag{R26.13}
\]
这里没有 \(x-\mu\) 或 \(x-\mu_g\) 因子，所以历史键 \(a_j\) **直接出现在梯度方向中**。即使 \(n=1\) 或当前批完全恒定，只要某个 \(\omega_jr_j\ne0\) 且 \(a_j\ne0\)，表示梯度就可能非零。若取 \(K=d\) 且历史键构成基，所有可能的 \(\nabla_x\mathcal L_A\) 都落在整个 \(\mathbb R^d\) 中；但单次梯度仍是这些键的一个加权和向量，不等于一次更新同时覆盖 \(d\) 个独立方向。这只说明键空间的维数，不说明当前数据协方差满秩或参数更新满秩。

零梯度也有明确条件：若所有 \(r_j=0\)，或者所有有效权重为零/所有 \(a_j=0\)，则该损失对 \(x\) 的梯度为零。若只使用一个键，梯度始终沿该键及其正交补中的零分量；多个键的求和还可能在编码器参数空间相互抵消。

若 \(x=E_\theta(z)\)，真实参数梯度为
\[
\nabla_\theta\mathcal L_A
=J_{x,\theta}^\top\nabla_x\mathcal L_A.
\tag{R26.14}
\]
因此 \(\nabla_x\mathcal L_A\ne0\) 不推出 \(\nabla_\theta\mathcal L_A\ne0\)；常数编码器 \(E_\theta\equiv c\) 就是反例。历史键还必须有编码器版本、坐标变换和年龄/支持量标记；旧表示空间中的 \(a_j\) 不能无条件作为当前目标。原型数量 \(K\) 必须固定上限，不能随数据增长，也不能把原型计数当作当前样本数 \(n\)。

与持久 AC buffer 的区别必须保留：本提案若继续，应是**版本化、独立评价的方向/目标记忆**，不是把 detach 旧样本混入当前 \(C\) 后宣称“统计恢复满秩”。它仍可能因陈旧或错误负样本把表示拉向错误方向；数学上的非零梯度不是语义正确性或训练收益证据。

**Lean 最小命题包（已通过 `lake env lean` 单文件编译）。** [`DirectionPrototypeMemory.lean`](file:///home/simon-ma/JEPA/lean-math/LeanMath/AntiCollapse/SecondOrder/DirectionPrototypeMemory.lean) 已证明：`dot_path`（固定键的相似度沿输入路径为仿射函数）、`keyedLoss_path_hasDerivAt` / `keyedLoss_path_deriv`（单键显式方向导数）、`weightedSum_path_hasDerivAt`（多键固定权重求和）、`keyedLoss_zero_deriv_of_residual_zero` / `keyedLoss_zero_deriv_of_key_zero` / `weightedSum_zero_deriv_of_all_residual_zero`（零残差或零键时方向导数为零），以及 `singleton_zero_input_nonzero_deriv`（\(d=1,x=0,a=v=c=1\) 时导数为 \(-2\)）。这些是表示空间中的有限维方向结论；未证明 \(\nabla_\theta\) 非零、历史键版本安全、路由器可微性、满秩参数更新或训练收益。

<a id="sec-2.2.14.29"></a>
#### 2.2.14.29 C194：PEIRA 风格跨视图 ridge-SNR 的有限窗口、DDP 与 ridge 边界（DEV；E1 未支持当前 pooled Z，不接训练）

**问题与非目标。** 2026-12-11 的只读逐层审计显示，冻结 SigLIP 教师到 pooled \(Z\) 的跨模态留出线性关联沿 `embed→head→core` 减弱，同时文本 `frontend→head` 的序列能量与参与率明显下降。该观察只支持研究“跨视图共享方向是否在训练目标中被保留”，不证明语义缺失、参数雅可比断裂或 PEIRA 能改善检索。本候选把 PEIRA 的 ridge 可预测性目标限制在**已配对的序列/视图行**，不把图像 patch 与文本 token 做笛卡尔配对，也不替代现有 token 内部谱势、escape、高阶项、reader 或 decoder。

**P194.1（原始二阶矩与经验目标）。** 设第 \(b\) 个有效配对给出 \(u_b,v_b\in\mathbb R^d\)，\(d\) 两侧相同；允许的来源包括同一图文样本的 masked pooled online \(Z^I,Z^T\)，或同一样本 clean context/target 的 pooled 表示。不同维度需要先固定两侧投影并重新推导，不能直接把非对称矩阵代入下式。令 \(n>0\)，定义未中心化求和与逐样本平均
\[
S_{UU}=\sum_{b=1}^n u_bu_b^\top,\quad S_{VV}=\sum_{b=1}^n v_bv_b^\top,\quad
S_{UV}=\sum_{b=1}^n u_bv_b^\top,
\]
\[
Q_U=S_{UU}/n,\quad Q_V=S_{VV}/n,\quad
C_{UV}=(S_{UV}+S_{UV}^\top)/n\quad(\text{无 }1/2),\quad
N=Q_U+Q_V,\quad A=N+\lambda I,\ \lambda>0.
\]
有限经验 PEIRA 目标为
\[
\boxed{
L_\lambda(U,V)=-\frac12\operatorname{tr}\!\big(C_{UV}A^{-1}\big)
+\frac{\lambda}{2}\big(\operatorname{tr}Q_U+\operatorname{tr}Q_V\big).
}
\tag{P194.1}
\]
当 \(U,V\) 为同一批行且矩阵对称时，这对应论文的 \(\Sigma_{UV}/n\)、\(N_{UV}/n\) 与二次正则；\(\operatorname{tr}(C_{UV}A^{-1})\) 可用 \(\langle C_{UV},A^{-1}\rangle_F\) 计算。所有矩阵在 fp32/fp64 中累计和分解，并禁用 autocast；不得在 bf16 中求逆。本文不把 \(C_{UV}\) 改成中心化交叉协方差后仍称为原式：中心化版本在常数表示处的一阶逃逸不同，需另立命题。

**P194.2（精确窗口合并；无 Chan 均值项）。** 对不相交窗口 \(A,B\)，未中心化矩直接相加：
\[
n=n_A+n_B,\quad S_{UV}=S_{UV,A}+S_{UV,B},\quad
S_{UU}=S_{UU,A}+S_{UU,B},
\]
其余同理；随后统一除以 \(n\)。因此 step 内精确窗口只需保存整数 \(n\) 与三个 \(d\times d\) 求和矩阵（实际为 \(S_{UU},S_{VV},S_{UV}\)，加两侧可选一阶均值仅用于诊断），不需要 Chan 均值漂移项。跨 optimizer step 的 FIFO/EMA 不属于本最小候选：若引入持久历史，必须另存逐行或精确窗口、年龄/容量、编码器版本、DDP 归并和 resume 状态；不得把旧 checkpoint 缺失的历史当零后宣称精确恢复。

**P194.3（严格 B=1、秩与 ridge 偏差）。** \(\lambda>0\) 时 \(A\succeq\lambda I\)，所以即使 \(n=1\)、\(N\) 秩亏，\(L_\lambda\) 仍有定义；这与要求 \(G\ge2\) 的中心化序列 PR/HSIC 不同。但“数值可计算”不等于“跨样本 CCA 可估计”：\(n\) 个 pooled 行的 \(Q_U,Q_V\) 秩至多 \(n\)，\(S_{UV}\) 秩至多 \(n\)，且 token 数不能增加独立序列数。\(n=1\) 时只有当前配对的即时 ridge 回归，没有跨样本泛化证据；\(g=4\) 单卡也只有 4 个序列摘要。

\(1/n\) 是总体经验二阶矩口径，不是 \(1/(n-1)\) 的无偏协方差估计；\(A=N+\lambda I\) 进一步收缩小特征值，故 \(\operatorname{tr}(C_{UV}A^{-1})\) 不是未正则 CCA 的典范相关之和，也不是无偏 SNR。高维、小 \(n\) 时经验互协方差和典范相关会虚高，\(\lambda\) 的论文数值不能直接照搬；必须按当前 \(Z\) 的均方尺度校准并做置换/held-out 对照。\(\lambda\) 过小会导致病态放大，过大则把所有共享方向压没；不得由当前实测秩自适应下调 \(\lambda\) 来“制造”方向。

**P194.4（标量零解的局部反例；只排除“零总是局部最小”）。** 取 \(d=1\)，则
\[
\ell_\lambda(u,v)=-\frac{uv}{u^2+v^2+\lambda}
+\frac{\lambda}{2}(u^2+v^2),\qquad \ell_\lambda(0,0)=0.
\]
沿 \(u=v=t\neq0\)，
\[
\ell_\lambda(t,t)=t^2\frac{\lambda^2+2\lambda t^2-1}{\lambda+2t^2}.
\]
当 \(0<\lambda<1\) 时，取 \(0<t^2<(1-\lambda^2)/(2\lambda)\) 即有 \(\ell_\lambda(t,t)<0\)；沿 \(u=-v=t\) 则
\[
\ell_\lambda(t,-t)=\frac{t^2}{\lambda+2t^2}+\lambda t^2>0.
\]
所以零既不是局部最小也不是局部最大。该 witness 只说明“\(\lambda<1\) 时零不是局部最小”，**不证明一般矩阵情形的严格鞍点、非参数 CCA 稳定流形、全局收敛、当前编码器参数梯度非零或训练收益**。\(\lambda\ge1\) 时不得引用此反例，也不得声称零仍会逃逸。

**P194.5（两种窗口梯度语义，禁止混称）。**

1. **精确联合窗口（joint）**：保留窗口内每个当前块的配对行及其计算图，最后以完整 \(S,n\) 计算一次 \(L_\lambda\) 并反向。此时每块收到的系数都来自完整窗口，才是 P194.1 的真实有限样本梯度。代价是保留 \(g\) 份编码器激活或额外重算；在 B=1/g=4、GC=1 和 0.3B 下必须实测显存/步时，不能预设可接受。
2. **前缀 detached 代理（prefix）**：第 \(k\) 块只保留当前行的图，先前所有行/矩 detach，使用 \(n_k,S_k\) 计算 \(L_{\lambda,k}\)，再按预定 \(1/g\) 反传。历史不需要保留激活，但不同 \(k\) 的目标和归一化 \(n_k\) 不同；其梯度之和一般不等于最终联合目标梯度，也不是最终目标的无偏梯度。必须分别记录 `joint` 或 `prefix_detached`，不得用 C192 的一阶修正公式冒充二者等价。

**P194.6（DDP 顺序与尺度）。** 设 world size 为 \(W\)，各 rank 提供 \(n_r\) 个配对行。先通信 \(\sum_r n_r\) 与 \(\sum_r S_{UU,r}\) 等全局和，再由所有 rank 用同一 \(n=\sum_r n_r\) 计算 \(L_\lambda(S/n)\)。不能在各 rank 上先算非线性 \(L_\lambda(S_r/n_r)\) 再平均，因为一般
\[
L_\lambda\!\left(\frac{\sum_rS_r}{\sum_rn_r}\right)
\neq \frac1W\sum_rL_\lambda(S_r/n_r).
\]
通信有两种必须区分的实现尺度。**(a) 标准 autograd-aware SUM all-reduce**（例如 `torch.distributed.nn.functional.all_reduce`）：前向得到 \(S_g=\sum_rS_r\)，其反向还会对上游梯度做 SUM；若各 rank 从相同的 \(L_\lambda(S_g/n)\) 反向，则每个局部 \(S_r\) 收到 \(W G\)，其中 \(G=\partial L_\lambda/\partial S_g\)。随后 DDP 对参数梯度取 \(1/W\) 平均，得到
\[
\frac1W\sum_r J_r^\top(W G)=\sum_rJ_r^\top G
=\nabla_\theta L_\lambda(S_g/n).
\]
此时**不得再乘 \(W\)**。**(b) 自定义“前向 SUM、反向恒等”all-reduce**：每个局部 \(S_r\) 只收到 \(G\)，则必须把各 rank 的局部标量损失写成 \(W L_\lambda\)，DDP 平均后才得到同一个 \(\sum_rJ_r^\top G\)。普通 `dist.all_reduce` 只改前向张量、不提供 autograd；直接在它上面手工解包梯度不属于 (a) 或 (b)，必须单独验证。两种方式任选其一并在配置/报告中明确，重复乘 \(W\) 会把梯度放大 \(W\) 倍。

若使用梯度累积，还须另乘训练循环既定的 \(1/g\)；这里的 \(W\) 只修正 DDP 平均，不代替 \(1/g\)。`min_pairs` 必须比较全局 \(n\)，空 rank 以零矩阵参与，不得用局部 n 决定旁路。实际 NCCL 反向、变长批次和 DDP 未在本 DEV 中自动获证；CPU gloo 数值测试只能证明选定的集合通信与尺度约定。

**P194.7（checkpoint、训练/推理解耦与成本）。** 最小 step-window 模式每步开始清空，optimizer step 后不保留；checkpoint 不需要新字段，resume 从新 step 的空窗口开始。若未来支持 step 中途保存/恢复，必须保存未提交窗口的完整行或矩、图不可序列化的事实以及 RNG/数据游标，不能声称当前 optimizer-step 边界保存已覆盖中断恢复。推理、评估和 reader/decoder 不依赖窗口统计。最小状态 \(O(d^2)\)，当前 pooled 行 \(O(Bd)\)；主要计算为 \(O(nd^2)\) 矩阵累加与一次 \(O(d^3)\) Cholesky/solve，适合较小投影维 \(d\)，但不等于在高维 hidden \(H\) 上逐层做同样便宜。三档共用定义，tiny 先 CPU 验证；0.3B/7B 的实际激活、显存和吞吐另测。

**验证顺序与停止条件。** 先完成 P194.2/P194.4/P194.6 的最小 Lean 命题和独立参考算子的数值测试：秩亏可解、合并恒等、前缀与联合区别、DDP 尺度、梯度有限、置换/held-out 基线。随后才可在真实 checkpoint 上做只读 ridge-SNR 诊断。任何训练接线还需单独验证 \(B=1,g=1\) 的明确弱统计、\(g=4\)、DDP、fp32 梯度、保存恢复和 GPU 成本。若核心代数被证伪、只能得到零/爆炸梯度、置换基线无法区分、或短程实验只提高窗口指标而不改善 held-out 配对/检索，则停止该配方；不得通过增大 B、调多个 λ、把历史 EMA 当独立样本或改用中心化常数点零梯度绕过否定结果。PEIRA 原论文的总体非线性 CCA 稳定平衡点与全局最小结论**不属于** P194.1–P194.7 的已证范围。

**C194-E1 首次真实 pooled Z 只读检验（2026-12-11；不进入训练接线）。** 在 control100/control400/C66-LIF step100 三个 checkpoint 上，各取同一 Flickr eval 流的 256 个不重复图文对，使用 clean online masked-mean pooled \(Z^I,Z^T\in\mathbb R^{256}\)、fp64 参考算子与固定 seed。最小 Lean 文件 `PeiraRidgeSnr.lean`、完整 `lake build LeanMath`、参考算子 7 项测试（含双 rank gloo 梯度对照）通过；这些只验证代数与尺度。

样本内 \(n=1,4,16,64,256\)、\(\lambda=0.001\)–\(1\) 的扫描显示：损失是对 \(d=256\) 个坐标求和，不能把 \(\lambda=0.1\) 时约 20 的总损失误读为逐维约 0.1；\(n\le64\) 的配对—置换差随 n/λ 变号。在 \(n=256\)、小 λ 下，control100/C66 的配对目标可低于置换均值，而 control400 反向，故不存在跨 checkpoint 一致的样本内优势。

固定前 128 行训练 ridge、后 128 行测试的单向 raw \(U\to V\) 预测给出更强的边界：相对零预测 MSE 随 λ 增大而下降，但真实配对与测试折内置换几乎相同。λ=0.1 时：

| run | I→T real / perm relative MSE | T→I real / perm relative MSE |
|---|---:|---:|
| control100 | 0.05227 / 0.05575 | 0.08101 / 0.08461 |
| control400 | 0.09309 / 0.10045 | 0.11797 / 0.12742 |
| C66-LIF | 0.03460 / 0.03628 | 0.06238 / 0.06364 |

因此低 MSE 主要可由共模、均值和边缘分布解释，未显示稳定的**样本特异**跨视图线性可预测性。补充复核中，仅用训练折目标均值预测的 I→T/T→I relative MSE 分别为 control100 0.04648/0.07664、control400 0.08175/0.11258、C66 0.03085/0.05866，均低于相应 λ=0.03/0.1 的 ridge；raw 与中心化 ridge 几乎相同，真实−置换改善仅约 0.001–0.013。故不能把“低于零预测”当作配对对齐证据，后续 held-out 必须同时报告 **mean-only、permuted-pair 和 ridge 三者**。

按预注册停止条件，**不把当前 pooled Z 的直接跨模态 PEIRA 目标接入训练、不扫 λ 或启动百步实验**。该结果不排除中心化/非线性/局部 token 对应、其他层、同模态 context→target 或更强数据配对下存在信号，也不否定 PEIRA 原式在其论文设置下的价值；它只是否定“仅凭当前 pooled Z 的 ridge-SNR 就值得直接新增跨模态训练损失”的经验动机。原始行、JSON 与命令保存在本机 Git 忽略的 `experiments/2026-12-11-peira-ridge-audit/`。

**位置边界（回答“是否仅针对文本 head”）。** 原论文的 \(U:X\to\mathbb R^k\)、\(V:Y\to\mathbb R^k\) 是任意两个非线性编码器，实验作用于三视图增强输入后的 3 层 MLP projector 输出；定理不依赖某个叫 `head` 的层，也不是文本专用。把 \(U\) 固定为图像编码器、只让文本 \(W_{\rm head}\) 可训练，或对一侧 stop-gradient/EMA，都改变了 P194.1 所对应的联合优化前提，不能引用命题 4.4 作为该单模块的保证。文本 head 的低 PR 只是本项目选择审计位置的经验理由，不是 PEIRA 的数学适用范围。

**C194-E2 分层验证顺序（先诊断，后决定是否推导新目标）。**

1. **视图与单位预注册。** 分开评估：(a) 图文 pooled \(Z^I,Z^T\)；(b) 图文 `head` 与冻结教师/`embed`；(c) 同模态 clean target↔masked context 的 pooled/position 表示；(d) 有显式 region–phrase 对应时的局部行。不得把 patch×token 笛卡尔积、同一序列的多 caption 或 token 行数当作独立配对样本。
2. **同一数据契约。** 固定同一批 256 或更多不重复 eval 对、固定前后半窗和第二数据流；每个位置同时报告 mean-only、真实 ridge、置换 ridge、raw/中心化（后者只作诊断）及折间波动。主要判据是相对 mean-only 与置换的配对增量，而不是相对零预测 MSE、样本内 trace 或绝对损失。
3. **先查信号存在，再谈训练。** 若教师/embed 有稳定配对增量而 head/core 消失，才支持“下游传递/保持”问题；若教师也没有，则当前数据、pooled 读出或线性估计不足以支持跨模态 PEIRA，不应把责任归于文本 head。若只有同模态 context→target 有信号，只能走该视图的独立候选，不得宣称图文对齐收益。
4. **梯度可达性单独验证。** 只有在某位置通过信号门槛后，才计算 PEIRA/辅助梯度对文本 head、图像 head、共享 core 和前端的 preclip 范数与方向；非零矩阵算子不推出 \(dL/dW\ne0\)，更不推出 Adam 更新或语义改善。联合/前缀、g=1/g=4、DDP 尺度沿用 P194.5–P194.6，不重复推导已证部分。
5. **训练接线是最后门禁。** 若未来某视图通过，需先明确双侧是否联合训练、是否 stop-gradient/EMA、预测器是否最优以及 λ 的尺度；这些变化需要新的前提审查/Lean 范围。随后才允许 tiny CPU、B=1/g=1/4、保存恢复和 GPU 成本测试，再做一个预注册短程 A/B。窗口 trace 改善但 held-out 配对增量、检索/source/CE 不改善即停止，不扫 λ、不扩大 B。

**C194-E2.1 全局跨模态层筛查结果（2026-12-11；未进入训练或独立 test 训练）。** 对 C66-LIF step100、control100、control400 使用同一 Flickr eval 流 256 个不重复配对，采集 `teacher_raw/embed/frontend_norm/head/core` 的有效 token masked mean，并在 C66 补查原生 `teacher_pooler`。固定 λ=0.1 为主、0.03/0.3 为敏感性；raw 与训练折去均值/加回目标均值的 centered 诊断分别报告。每个排列为 128 训练/128 测试，共 4 个确定性排列；测试折内置换用于零基线。另对高维教师层做固定 256 维 Gaussian 投影敏感性。原始行、报告和逐折统计保存在本机 Git 忽略的 `experiments/2026-12-11-e21-crossview-layers/`。

- **没有任何层在 16 个“方向×raw/centered×折”组合中稳定通过“优于 mean-only 且优于置换”的双门槛。** C66/control100/control400 的通过数分别为 teacher 0/16、embed 6/16、frontend 0/16、head 0/16、core 0/16（control400 core/head 仍为 0/16；embed 的相同 6/16 来自同一冻结映射）。λ=0.3 时 control head 的个别方向过线未在 C66 与多折中形成稳定候选。
- **教师与前端存在相对置换的弱配对结构，但 ridge 预测仍显著不如 mean-only。** 例如 C66 λ=0.1：teacher T→I 配对增量中位约 +0.038，但 ridge−mean-only 约 +0.073；frontend T→I 约 +0.023，而 ridge−mean-only 约 +0.102。原生 pooler T→I 的 pair gain 约 +0.058，ridge relative MSE≈0.494，mean-only≈0.433。故“有配对信号”与“当前 ridge 是好的预测器”必须分开。
- **下游 `head/core` 的配对增量更小。** C66 core pair gain 中位约 +0.0017，control100 约 +0.0044，control400 约 +0.0091；三者均未超过 mean-only。文本 head 的低 PR 与这些弱跨模态增量同时存在，但本实验没有建立两者的因果关系，也不支持只对文本 head 加 PEIRA。
- **独立性限制。** teacher/embed/frontend 在三个 checkpoint 中冻结相同，三份相同数值不是三次独立模型复现；只有 head/core 随训练变化。四折仅检验同一 256 对内部的划分敏感性，不是官方 test、独立图像簇或第二数据流。因此本轮不把任何层送入独立 test 上的训练/调参，也不据此宣称跨模态信息为零。

**下一步优先级修正。** 全局 pooled 线性 PEIRA 不再继续扫 λ 或直接接损失。若继续 E2，应先在相同冻结教师/embed 上检验 (i) 显式 region–phrase 配对行是否比 pooled 行有更强且超过 mean/置换的增量，(ii) 小规模非线性 held-out 基线能否发现线性 ridge 遗漏的依赖；同模态 clean context↔target 作为独立视图另行评估。任何一项通过后才讨论梯度可达性和训练接线，不以全局 pooled 结果代替局部或同模态结论。


<a id="sec-2.2.14.30"></a>
#### 2.2.14.30 C195：文本 head 宽度接口的几何候选（DEV；默认 linear，未转默认）

**问题与非目标。** 文本路径 \(H\in\mathbb R^{n\times D}\to Z=WH+b\in\mathbb R^{n\times d}\)，0.3B 的 \(D=1024\)、\(d=256\)。只读审计显示文本 \(H\) 的 token PR≈34，而 head 输出 PR≈5；text frontend PR 34→head 5→core 3–4。\(W\) 自身并未秩亏（\(r_{s^2}=57\)–163、\(\sigma_{\min}\approx0.30\)），所以损失主要来自 \(W\) 与 \(C_H\) 的交互，而不是 \(d=256\) 的维数上限。本节只比较 head 的几何参数化，不声称语义对齐、检索收益或训练收敛；JEPA/cross/recon 目标不变。

**空间与对象。** \(H\) 的 token 行（有效 token，\(n\) 行）与逐序列 masked mean（\(G\) 行）；\(C_H=H_c^\top H_c/n\)；\(Z=WH+b\)；\(\mathrm{PR}(C)=(\operatorname{tr}C)^2/\|C\|_F^2\)；rank99 为累计谱能量 99% 的方向数。\(W\in\mathbb R^{d\times D}\)，\(d\le D\)。

**候选映射与命题。**

1. `linear`（对照）：\(Z=WH+b\)。
2. `jl_fixed`：\(P\in\mathbb R^{d\times D}\)，行正交 \(PP^\top=I_d\)，缩放 \(\sqrt{D/d}\)；\(Z=PH\)（无 bias）。命题 J1：\(P^\top P\) 是幂等对称投影（Lean `projection_idempotent`、`projection_transpose`）；J2：行空间向量被固定，\(P(P^\top P)=P\)（Lean `mul_projection_eq_self`）；J3：在行空间内 \(P\) 保内积（`IsometricProjection.inner_map_map` 的矩阵实例；本文件未构造该实例，故只作为前提）。边界：行空间外分量被正交丢弃；top1 仍可下降（JL 失真）。
3. `polar`：\(W_p=UV^\top\)（\(W=USV^\top\)），行正交、与 \(W\) 同行空间；\(Z=W_pH+b\)。命题 P1：\(W_pW_p^\top=I\)（SVD 构造，Python 单测；Lean 只覆盖行正交假设下的 J1–J2）。边界：polar 去掉 \(W\) 的各向异性，但不保持 \(W\) 的输出方向/尺度；不保证 PR。
4. `whiten`：\(D_s=\operatorname{diag}(1/\sigma)\)（训练流逐维标准差，\(\sigma\) 下限 \(10^{-3}\)），\(Z=WD_s(H-\mu)+b\)。命题 W1：对角标准化保持对角方差的零模式（Lean `diagonal_conj_eq_zero_iff`）；W2：它不保持 rank/PR/非对角结构（各向异性缩放可改变 PR）。边界：\(\sigma\) 必须来自训练流并随 ckpt 保存；评测不得用 eval 统计。
5. `jl_residual`：\(Z=WH+\alpha PH+b\)，\(\alpha\in\{0.5,1.0\}\)。命题 R1：\(\alpha=0\) 退化为对照；R2：三角不等式给出 \(\|Z\|\ge\alpha\|PH\|-\|WH\|\)，只保证下界，不排除抵消。边界：固定 JL 分支无 \(W\) 梯度，学习仍只发生在 \(W\)/core。
6. `grouped`：把 \(D\) 分成 4 个输入块，每块 \(W_g\in\mathbb R^{d\times D/4}\)，\(Z=\sum_g W_gH_g+b\)。命题 G1：初始化取 \(W\) 的对应块时 \(\sum_gW_gH_g=WH\)（Python 单测精确相等）；G2：训练后各块可分化，但求和仍可抵消，不保证 rank/PR。GPU：4 次 \(d\times D/4\) matmul，与一次 \(d\times D\) 同量级。
7. `identity`：\(d=D\)，\(Z=H\)；协方差谱精确保持（平凡）。仅作为上界诊断；生产 \(d=D\) 会把 core/统计代价放大 \((D/d)^2=16\times\)。

**小 batch 与梯度。** 所有映射逐 token 计算，不做 batch 统计；`whiten` 的 running 统计只在训练更新、eval 冻结，\(B=1,g=1\) 有定义；历史统计 detach，当前 token 带梯度。`jl_fixed` 的 \(W\) 无梯度，若文本 frontend 也冻结，则文本侧只剩 shared core 可训练——这是有意隔离的臂，不得解释为“head 可训练但无效”。`grouped`/`residual` 的梯度非零当且仅当对应 \(H\) 块非零；不改变 \(Z\) 连续性，不引入量化瓶颈。

**替代构造比较。** 加宽 \(Z\)（\(d=512/1024\)）保真但 core/统计 \(4\times/16\times\)；收窄前端（`hidden_dim=d`）使 head 变 Identity，但改变 \(H\) 与前端容量；固定 JL 最便宜但不可学习；polar/whiten 只改条件数，不增加参数；grouped 保持初始化函数、只改优化几何。按“先诊断、后训练”排序：JL/polar/whiten/slice 先做只读几何探针，只有几何保持且 direct 检索不降的臂才进入 100 步训练。

**验证计划与否决条件。** C195 先跑 `dev/probe_head_geometry.py`（同一 ckpt、同一 \(H\)、同一 eval 流）比较 PR/rank99/std/dead/direct 检索；随后对 control、polar+whiten、jl_residual、grouped 做 \(B=1,g=4\)、100 步单变量对照，验收 direct 检索、post-core PR、CE32/source16 两窗口；任一臂若只提高 PR 而 direct 检索/CE 不改善，判为“几何改善但未对齐”，不转默认。Lean 已过：`HeadGeometry.lean`（投影幂等/对称/行空间固定/对角零模式）；未形式化：SVD/polar 构造、一般 PR 保持、grouped 初始化恒等式、检索收益。

**C195 结果（2026-12-11，单 seed、100 步、Flickr eval、256 候选）。** 只读探针在同一 C66 \(H\) 上：control 序列 PR 10.21、polar 20.95、jl256 31.82、whiten_control 11.41、jl_residual 0.5/1.0 18.08/25.01、slice256 32.51、random256 34.02；所有映射的 direct text→image top1 均为 1–2/256（随机≈1/256）。`slice256`/`random256`≈32–34 直接否定“256 维上限是主因”；control_s100 上 control 进一步降到 PR 5.70，polar 17.14，whiten_control 6.38。训练 100 步后（control/whiten/res05/polar/jlfix）：PR 5.16/11.66/4.83/10.40/31.82，post-core PR 3.85/10.07/3.24/6.95/20.18，direct top1 1/256、0/256、0/256、2/256、1/256；末步 loss 5.0011/5.4134/5.0996/4.9841/5.1188。关键结论：(i) 逐维 running 标准化与 polar init 能在训练后保住约 2× control 的 PR，但都不建立配对；(ii) 固定 JL 残差会被可训练 W 抵消，res05 的 PR 反而低于 control——固定旁路不构成几何保护；(iii) 固定 JL 头（jlfix）保住 head PR 31.82，但共享 core 又压到 20.18，检索仍随机——固定高 PR 头不是对齐逃逸口；(iv) 逐层定位（`dev/probe_core_layers.py`，C66，128 序列）显示 attention block0/1 近似恒等（control token PR 13.58→13.44、JL 32.53→33.05，残差被 `0.02/√(2·depth)≈0.0058` 缩小），压缩集中在 SSM block2–5（control token PR 13.44→8.41、JL 33.05→24.07；`SSMBlock.forward` 的扫描分支不乘 residual_scale，是因果低通前缀和），final LayerNorm 不压缩（control seq 7.98→7.97、JL 21.72→21.82）；训练进一步放大 SSM 压缩（jlfix head 31.82→core 20.18），所以 core 再压缩的主因是 SSM token mixing，不是 LN 或 attention；(v) polar 的 source CE 换图差从 +0.005 降到 −0.0002、zero-attention 惩罚从 −0.145 降到 −0.007，说明几何恢复没有恢复 source 使用。source CE 的 16 样本对照进一步分开两个轴：other−own 在 control/whiten/polar/jlfix 为 +0.0051/−0.0017/−0.0002/−0.0003（都没有身份特异性），而 zero−own 为 −0.1446/+0.1051/−0.0065/+0.5133——whiten/jlfix 让 reader 开始依赖 source 的**存在/注意力通路**，但换图仍几乎无影响，属于“source 存在性 ≠ 配对特异性”，不能当作对齐收益。因此默认保持 `linear`，停止“只改 head 宽度/几何”的对齐路线；若未来需要几何稳定，`whiten` 是便宜的工程手段，但必须与教师 pooler \(g\)、更大配对预算或 token/区域对应联合验收。边界：单 seed、100 步、256 候选、只对 polar 做了 source CE；不证明长训、全量检索或语义对齐。

<a id="sec-2.2.14.31"></a>
#### 2.2.14.31 C195b：JL + 低秩残差的可训练文本 head（DEV；默认 rank=0）

**问题与非目标。** C195 的 `jlfix` 是冻结 JL head；本节回答“能否在保留 JL 几何的同时允许有限训练”。候选为
\[
W=P+UV^\top,\qquad U\in\mathbb R^{d\times r},\ V\in\mathbb R^{D\times r},
\]
\(P\) 为 C195 的固定行正交 JL 矩阵，\(r\ll d\)。目标不是保证 PR 或对齐，而是把可训练自由度限制在 JL 的 \(r\) 维修正内，避免 dense \(W\) 把 JL 子空间整体抵消。

**初始化与鞍点逃逸。** 取 \(V(0)=0\)、\(U(0)\) 为小随机矩阵，则 \(W(0)=P\) 精确成立（Lean `lowRank_residual_init`）。对损失 \(L\)，忽略 bias：
\[
\frac{\partial L}{\partial V}=H^\top G^\top U,\qquad
\frac{\partial L}{\partial U}=H V G^\top,
\]
其中 \(G=\partial L/\partial Z\)。在 \(V=0\) 时 \(\partial L/\partial V=H^\top G^\top U\) 一般非零，而 \(\partial L/\partial U=0\)；因此 V 先获得梯度，U 随后通过 \(V\neq0\) 获得梯度。若 U、V 同时零初始化，两者梯度都为零，低秩分支永远不会启动——这是实现中必须避免的退化。

**命题。**

1. **初始化恒等。** \(V=0\Rightarrow W=P\)（Lean `lowRank_residual_init`）。
2. **秩上界。** \(\operatorname{rank}(W-P)=\operatorname{rank}(UV^\top)\le r\)（Lean `rank_lowRank_residual_le`：`rank_mul_le_left` + `rank_le_width`）。
3. **Frobenius 界。** \(\|W-P\|_F\le\|U\|_F\|V\|_F\)（矩阵范数次乘性；prose，未单独 Lean）。
4. **不保证 PR/对齐。** \(P\) 的行空间固定；\(UV^\top\) 只能在 \(r\) 维内修正。若 \(P\) 本身选中了 H 的低方差子空间，PR 仍可低；若 \(P\) 的跨模态身份不足，低秩修正也不自动补上。C195 已显示固定 JL 的 head PR 31.82 仍只有 1/256 direct 检索。
5. **对照臂 A：JL-init dense。** 不冻结、\(W(0)=P\)、全矩阵可训练。它没有秩约束，预期向 control 漂移；用于回答“冻结 JL 是否必要”，不需要新 Lean。

**小 batch 与 GPU。** 前向为 \(H P^\top+(H V)U^\top\)，逐 token、无 batch 统计；\(B=1,g=1/4\) 有定义。参数 \(dr+Dr\)，\(r=16\) 时约 20k；matmul 为 \(O(LDr+Lrd)\)，远小于 core。bias 可复用旧 ckpt；base 非持久化、由 seed 重建；U/V 需随 ckpt 保存，旧 ckpt 缺失时允许用当前初始化。DDP 下 U/V 是普通参数，梯度按 DDP 平均；没有跨 rank 统计。

**验证计划与否决条件。** 100 步、B=1/g=4、C66-LIF init，A（JL-init dense）与 B（rank 8/16/32）各自单变量；验收 direct 检索、post-core PR、CE32/source16 两窗口、image JEPA/recon 健康度。若只有 PR 上升而 direct 检索/CE 不改善，判为“head 几何保持但未对齐”，停止 head 线，转 core SSM（扫描分支 residual scale、text outer residual）或教师 \(g\)/数据预算。Lean 已过：`HeadGeometry.lean` 的 `lowRank_residual_init`、`rank_lowRank_residual_le`；未形式化：Frobenius 次乘性、梯度非零的一般条件、PR/检索收益。

**C195b 结果（2026-12-11，单 seed、100 步、rank16）。** A `jltrain`（JL-init dense）：head PR 19.44、post-core 11.64、direct 2/256(pre)/1/256(post)、末步 loss 5.030；B `jllr16`：head PR 31.34（几乎保持 JL）、post-core 14.32、direct 2/256/0/256、loss 5.081。B 的逐层 core：head seq PR 26.44 → block2 22.00 → block4 13.97 → core.norm 12.25（−54%），压缩仍集中在 SSM block2–5，attention 只降约 5%。source CE：A other−own +0.0026、zero−own −0.1517；B other−own +0.0111、zero−own +0.0371（C195 系列首次同时为正，但仅 5/16 other 更差、检索仍随机）。结论：low-rank 残差是“可训练但不塌缩”的合理工程形态（初始化精确 JL、秩≤16、参数/算力小），但保 head PR 不足以保 post-core PR/对齐；方向比标量 PR 重要。基类默认 `text_head_lowrank_rank=0`，**0.3b/1b/3b/7b preset 默认 16**（tiny/small/base 仍 0）；这是工程默认，不是对齐修复。head 线停止；下一步转 core SSM 或教师 \(g\)/数据预算。

<a id="sec-2.2.14.32"></a>
#### 2.2.14.32 C195c：SSM 扫描分支残差缩放（DEV；默认 α=1）

**问题。** C195 的逐层定位显示 core 压缩集中在 SSM block2–5：`SSMBlock.forward` 的扫描分支没有乘 `residual_scale`，而 attention/MLP 残差被 `0.02/√(2·depth)` 缩小；因果前缀和 `b_pref,t=a_t b_pref,t−1+b_t` 对短文本是强低通。最小干预是给扫描分支加一个标量：
\[
x\leftarrow x+\alpha\,\mathrm{scan}(\mathrm{norm}_1(x))+\mathrm{mlp}(\mathrm{norm}_2(x)),\qquad \alpha\in[0,1].
\]
\(\alpha=1\) 为旧行为，\(\alpha=0\) 等价于去掉扫描分支（只保留 MLP 残差）。

**命题。**

1. **零分支。** \(\alpha=0\Rightarrow x+0\cdot\mathrm{scan}=x\)（Lean `scan_zero`）。
2. **前缀线性。** 对标量前缀递推 \(s_{n+1}=a_{n+1}s_n+b_{n+1}\)，有
   \(\mathrm{pref}(a,\alpha b)=\alpha\,\mathrm{pref}(a,b)\)（Lean `pref_scale`）：缩放扫描分支等价于缩放其输入序列，衰减系数 \(a\) 不变。
3. **幅度界。** \(0\le\alpha\le1\Rightarrow|\alpha s|\le|s|\)（Lean `scan_scale_abs_le`）。
4. **谱夹层不变。** \(a_t\in(\delta,1-\gamma)\) 的收缩/谱夹层结构不因 \(\alpha\) 改变；\(\alpha\) 只缩放贡献幅度，不改变衰减方向。
5. **不保证 PR/对齐。** \(\alpha<1\) 减弱低通，但不保证 post-core PR 上升，也不保证 direct 检索/CE 改善；\(\alpha\) 过小可能损失图像长程混合。

**小 batch 与 GPU。** 一次标量乘，无新参数、无 batch 统计；\(B=1,g=1/4\) 有定义；不改变 checkpoint 结构。α 应写入 cfg 并随 ckpt 保存；旧 ckpt 缺失时默认 1.0。

**验证计划。** 以 C195b 的 B（rank16）为 head，控制 α=1（C195b `jllr16`），实验 α=0.5/0.1，各 100 步、B=1/g=4、C66-LIF init；验收 post-core PR、direct 检索、source CE、image JEPA/recon。若只有 PR 上升而检索/CE 不改善，判为“几何改善但未对齐”，停止扫 α；若 α=0.5/0.1 同时改善 PR 与检索，再考虑 α=0 与 rank 8/32 的二维对照。Lean 已过：`SSMScanScale.lean`（`scan_zero`、`pref_scale`、`scan_scale_abs_le`）；未形式化：完整 block、学习到的 gate、图像质量、PR/检索收益。

**C195c 结果（2026-12-11，B head，100 步）。** α=1（B `jllr16`）head PR 31.34、post-core 14.32、direct 2/0/256；α=0.5 head 31.43、post-core **25.16**、direct 1/2/256、loss 5.121；α=0.1 head 34.78、post-core **33.10**、direct 0/2/256、loss 5.200。逐层 α=0.1：head seq 30.67 → block5 28.24 → core.norm 28.98（−5.5%），而 α=1 从 26.44 → 12.25（−54%）。source CE：α=0.5 other−own −0.0006、zero−own +0.100；α=0.1 other−own −0.0014、zero−own +0.193（other 更差 9/16），即 source 存在性增强、身份仍缺失。结论：**SSM 扫描分支是 core 压缩的因果来源，缩放它可剂量依赖地恢复 post-core PR；但 PR 恢复不带来配对身份/direct 检索。** 默认仍 α=1.0（不把 α<1 设为默认）；下一步不是继续扫 α，而是教师 \(g\)/≥6400 配对或 text-only outer residual（若要保护几何）。纯 transformer core 从 C66 init 会因 block 类型变化出现 missing attention/unexpected in_proj，无法直接 A/B；需从零训练 hybrid vs all-attention，成本更高，且按现有证据预期只改善 PR、不改善身份，故不作为默认方向。

<a id="sec-2.2.14.33"></a>
#### 2.2.14.33 C196：polar 文本 head 的冻结与逐步回拉（DEV；默认关闭）

**对象与增量。** C195 的 `polar` 只在初始化时取 \(W_p=UV^\top\)，随后自由训练，100 步后序列 PR 从 20.95 降到 10.40。C196 区分两种尚未回答的机制：(A) **冻结 polar head**，只训练 core/reader/decoder（`freeze_text_head=1`）；(B) **每步回拉**，在 `optimizer.step()` 后、target EMA 前执行 \(W\leftarrow UV^\top\)（`text_head_polar_retract=1`），不重置 Adam 矩。两者都保持 \(WW^\top=I_d\) 的精确代数目标（Lean `retracted_gram_is_identity`、`frozen_head_algebra`；SVD 数值误差与 bf16 约 \(5\times10^{-4}\)），但**不保持能量、PR、行空间方向或语义**。

**小 batch / 梯度 / checkpoint。** 回拉是逐矩阵 fp32 SVD，无 batch 统计，\(B=1,g=1/4\) 有定义；只在 online 优化器 step 后执行，target/anchor 仍由 EMA/冻结管理。Adam 的 \(m,v\) 对应回拉前梯度，回拉后的 \(W\) 不在 Adam 的更新坐标上，因此它是投影式启发优化，不是 Riemannian/Stiefel Adam，也没有收敛保证。旧 ckpt 缺省 `text_head_polar_retract=False`；cfg 随 ckpt 保存。`freeze_text_head` 与回拉互斥（实现显式报错）。

**结果（2026-12-11，单 seed、0.3B、B=1/g=4、100 步、C66 polar init、Flickr eval）。** 两个臂均正常完成，无 NaN/OOM；polarfree/polarretract 末步 loss 5.0194/5.0775、grad_norm 1.86/2.42，step10–100 墙钟约 3.61/3.65 s/step（回拉开销 <2%）；最终 Gram 误差 \(4.9\times10^{-4}/6.5\times10^{-4}\)。

| 指标 | polarfree（冻结） | polarretract（每步回拉） |
|---|---:|---:|
| token PR / e/d / gauss | 25.26 / 0.400 / 1.82 | 21.92 / 0.406 / 2.12 |
| 序列 PR | 20.95 | 17.24 |
| post-core PR / e/d | 13.78 / 0.058 | 9.12 / 0.060 |
| source other−own CE | −0.0015（7/16 other 更差） | −0.0059（5/16） |
| source zero−own CE | −0.0275 | −0.0407 |
| final mean / flatten top1（103 候选） | 0.97% / 1.94% | 0.97% / 1.94% |
| head flatten top1 | 1.94% | 1.94% |

polarretract 最终 \(W_1\) 与初始 \(W_0\) 的行空间重叠 \(\operatorname{tr}(W_1W_0^\top W_0W_1^\top)/d\approx0.991\)，说明 100 步内只发生很小旋转；PR 差异主要来自 SVD 后 remaining singular directions 与 core/数据的相互作用，不能解释为“回拉保持了初始 PR”。

**裁决。** (i) 冻结 polar 的 post-core PR 13.78 高于 C195 polar-free-run 6.95，说明 **head 持续可训练是后期压缩的来源之一**；但冻结头的 core 仍把 PR 从 20.95 压到 13.78，且检索/source 仍随机。(ii) 每步回拉没有优于冻结：序列/post-core PR 17.24/9.12，且 source other−own 更负，未显示身份收益；不转默认、不扫回拉频率。(iii) 两臂 flatten 上界均 ≤2/103，与 C195 一致：**保留 head 几何不能恢复跨模态身份**。(iv) 生产默认仍 `linear`；若只需几何稳定，冻结/回拉都是 DEV 诊断工具，不是对齐方案。下一步若继续几何线，应转向 C195c 的 core SSM 扫描分支，而不是继续约束 W。边界：单 seed、100 步、103/256 候选、只覆盖文本 head；未证明长训、DDP、Stiefel 优化或语义收益。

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

> **状态（2026-12-05）**：本节收纳 Architecture 第一阶段中尚未在其他数学章节集中记录的工作包推导与可证明边界，属于混合 / DEV 内容，不是完整当前实现契约。单一共享 predictor、target-query reader、逐 token 条件 Flow 与有效 token 损失已接通；本次只独立实测 tiny/CPU 单样本前反向，其他测试结果以实际命令记录为准。因此“已接通”仍不等于变长、DDP、恢复、无泄漏或训练收益全部验证。文本编码的位置、mask、SSM 与池化见 [§2.2.14.22](#sec-2.2.14.22)；有效目标损失、独立位置类型与 microbatch/DDP 口径见 [current-contract.md](current-contract.md) 和 `MaskedJepaLoss.lean`；当前模块状态以 [current-contract.md](current-contract.md) 与源码为准。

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

且不存在 \(E_T(T)\to Z_T^{\mathrm{clean}}\to q_j\) 或解码器其他输入的干净全文旁路。允许的依赖包括图像 \(Z_I\)、已替换为 mask 的目标位置、其他可见文本、位置和当前生成状态。若启用 `cross_text_all_mask_query=True`，则所有有效文本位置在**跨模态 CE query 与 cross_pred 目标 query 编码前**统一替换为 `mask_id`（图像 query 同理全 mask），pad 保持不变；2026-12-05 修复后使用 `txt.masked_fill(valid_t, mask_id)`，非零 `pad_id` 不再被写成 0 并误判为有效内容。这会去除本模态可见位置的答案捷径，但不改变 CE 只在原随机替换位置计算的目标集合，也不改变 JEPA 自身的随机上下文。cross_pred 的**源上下文**仍保留随机掩码，query/source 不可共用同一个全 mask 张量。该模式额外执行目标编码，默认关闭。100 步旧实验见 [报告](../experiments/2026-12-05_cross-text-allmask/README.md)：CE-only 无明显收益；CE+cross_pred 组的图像位置内谱与 zero-attention 条件贡献改善，但换图差异和序列间 trace 仍很弱。**这些旧 run 的 pad 保留实现有误，LLaDA 非零 pad 被写成 0 并误当有效位置，因此旧数值不能作为修复后严格对照。**

**全 mask 的有限结论与非结论。** 令 \(Y=\mathcal L\) 为全部有效位置，`applyMask` 与确定性编码器满足 `applyMask_all_true_eq_const`、`allMask_encoder_independent_of_raw_labels`（`SharedZAlgebra.lean`）：任意原始文本在全位置 mask 后给出相同输入，故 query 不回灌原始标签。此结论**不**蕴含 \(\partial\mathcal L/\partial Z_I\ne0\)、源注意力权重非零、不同图像产生不同 reader 输出、跨模态配对可辨识或 CE 下降；这些需要单独的梯度、扰动与实验证据。特别地，当 attention/`out`/MLP/编码器 Jacobian 或相关参数路径近零时，即使源 \(Z_I\) 不同，条件输出仍可能几乎不变。全 mask 也不会把短文本的语言先验或解码器先验自动变成图像证据。小 batch 方面，该分支不引入跨样本统计，\(B=1,g=1\) 仍可前向/反向；其代价是一次额外文本编码与激活，不能宣称 GPU 开销可忽略。

一个更强的运行时不变量是：若两个 batch 只改变标签 \(t_j\)，而 mask 后的模型输入、图像和其他上下文完全相同，则条件分支在 \(j\) 处的 logits 不变。随机损坏方案只应在原 token 确实被替换的位置计算这种条件 CE；未替换位置不能冒充无泄漏目标。当前实现已按 `valid_t & (txt != txt_masked)` 选择条件 CE 位置，并有文本稀疏 CE、reader source pad/空集合回归，以及固定 mask 下被替换标签扰动不改变跨模态解码器输入 \(Z\) 的 CPU 测试。另有临时 checkpoint 的 16 对源扰动：换图与仅移除 source attention 对 fp32 条件 CE 的平均影响约为 \(-3.6\times10^{-4}\) 与 \(-1.2\times10^{-3}\) nats/token，reader 输出差异很小；这只是该短训点的负面经验证据，不是普遍定理。后续全 mask 对照结果见上段与实验报告，仍不足以证明样本级对齐。标签扰动测试不覆盖所有可能的干净答案旁路，不能把损失掩码审查称为完整无泄漏证明。该性质主要通过计算图审计与扰动测试验证，不需要把完整 PyTorch 图形式化为 Lean 定理。

**2B. 实验：全 mask query 上的 dense 条件 CE（2026-12-05，默认关闭；短程无收益证据）。** 既有条件 CE 的目标集合是随机损坏中实际被替换的位置 \(Y_{\rm rep}=\{j\in V:t_j\ne\tilde t_j\}\)。在通常 mask ratio 下，这只是有效文本位置的一部分；短文本每个 microbatch 可能只有 1–4 个目标。新增候选把目标集合改为全部有效位置 \(Y_{\rm all}=V\)，但**必须同时**启用 `cross_text_all_mask_query`，即 query 编码器只接收统一 mask token、pad 与位置协议；否则未替换位置的原始标签会经 query 回灌，直接成为答案捷径。图像源 \(Z_I\)、reader、目标 token ids 与 decoder 权重不变，CE 仍只在非 pad 位置计算。

对每个有效位置的逐 token 交叉熵 \(\ell_j\ge0\)，定义

\[
N=|V|,\qquad
\mathcal L_{\rm rep}=\frac1{|Y_{\rm rep}|}\sum_{j\in Y_{\rm rep}}\ell_j
\quad(Y_{\rm rep}\ne\varnothing),\qquad
\mathcal L_{\rm dense}=\frac1N\sum_{j\in V}\ell_j
\quad(N>0). \tag{D1}
\]

空集合时二者均为连接解码器/query 的精确零；实现沿用 `text_reconstruction_loss` 的 `target_valid & loss_valid`，所以 \(Y_{\rm rep}\subseteq V\)，dense 目标只是把额外位置加入分子，并不改变 logits 或注意力。若各 \(\ell_j\) 有界为 \(B_\ell\)，则

\[
0\le\sum_{j\in Y_{\rm rep}}\ell_j\le\sum_{j\in V}\ell_j\le NB_\ell,
\]

但两个**均值**之间没有固定的大小或单调性：未替换位置可能更容易或更难，且分母不同。不能把 `cross_txt` 从稀疏均值切到 dense 均值后的数值下降解释为同一指标改善，也不能声称监督 token 数增加 \(1/\rho\) 就等价于梯度范数增加同样倍数；梯度还取决于各位置雅可比、相关性、PAC 缩放、梯度累积等权平均与裁剪。

**小 batch 与成本。** 该目标不引入跨样本统计，\(B=1,g=1\) 仍有定义；没有配对数、负样本或秩估计要求。梯度累积仍对各 microbatch 的平均 CE 等权平均，而不是按有效 token 数合并；长短文本的 microbatch 权重不同。dense 只增加 LM head/CE 的位置数，不增加图像/文本编码次数；全 mask query 本身已有一次额外文本编码。对 \(L_T\) 个文本位置和词表 \(V_{\rm vocab}\)，logits/CE 成本约为 \(O(L_TdV_{\rm vocab})\)，与文本自重建同一量级；在 0.3B 的大词表下这不是可忽略项，需记录 step time 和显存。它不改变 \(Z\) 的连续性，也不引入离散潜变量瓶颈。

**证明边界与实验结果。** `SharedZAlgebra.applyMask_all_true_eq_const` 与 `allMask_encoder_independent_of_raw_labels` 已覆盖全 mask 输入与原始标签无关；`DenseCrossModalCE.lean` 验证 \(Y_{\rm rep}\subseteq V\)、非负逐项损失的部分和不超过 dense 总和、全部替换时相等以及空集合零分支。**不证明** dense CE 必然降低、图像源梯度非零、注意力不再均匀、样本配对可辨识、检索改善或训练收敛。它与既有稀疏 CE 是不同目标；实验必须同时记录 dense/sparse 两种固定探针 CE、有效目标数、源扰动与注意力，不能只比较训练日志中的 `cross_txt`。

修复非零 pad 后，0.3B/B=1/g=4/100 步 sparse/dense 单 seed 对照已完成。dense 组在 16 样本固定探针上的 other−own ΔCE 为 −0.00195（sparse 目标）和 −0.00205（dense 目标），sparse 组为 −0.00165/−0.00112；两组 reader 的 other−own Z 平均绝对差均约 \(6\times10^{-4}\)。8 样本的免训练 QK 温度扫描（1/4/8/16 倍）也没有稳定改善换图 CE。故 `cross_text_dense_ce` 保持默认 0，不继续通过提高 CE 权重或温度放大该方向；这只是否定当前短程设置下的收益，不是所有 dense 监督或局部对应目标的一般否定。完整数值与边界见 [实验报告](../experiments/2026-12-05_dense-cross-ce/README.md)。

<a id="sec-2.2.16-c168"></a>
**C168. 空目标微批的三种 CE 归一化：有限样本恒等式（2026-12-10；只证口径，不改生产）。** C167 测得 B=1 随机 mask 下空 replaced 目标并不罕见，但“改为只在活跃微批或按 token 归一化”会改变估计量，而不只是修复数值零除。固定同一 optimizer step 的 \(g\) 个微批，令 \(n_i\) 为第 \(i\) 个微批实际参与 CE 的目标数，\(\ell_i\) 为该微批非空目标集上的逐 token 平均 CE；生产空集分支给出连接零，因此当 \(n_i=0\) 时 \(\ell_i=0\)。定义

\[
A=\{i:n_i>0\},\quad a=|A|,\quad
L_F=\frac1g\sum_{i=1}^g\ell_i,\quad
L_A=\begin{cases}\frac1a\sum_{i\in A}\ell_i,&a>0\\0,&a=0\end{cases},\quad
L_T=\begin{cases}\frac{\sum_i n_i\ell_i}{\sum_i n_i},&\sum_i n_i>0\\0,&\sum_i n_i=0.\end{cases}
\]

则无需假设各微批独立、同分布、等长或 mask 概率相同，就有

\[
\boxed{L_F=\frac{a}{g}L_A.}
\]

因此，“固定 \(1/g\)”与“活跃微批等权平均”一般不是同一个目标：前者把空目标微批作为零损失计入固定分母，后者只在 \(A\) 上平均；二者只差由实际 mask 决定的活跃比例 \(a/g\)。若所有活跃微批都有相同目标数 \(k>0\)，则

\[
\boxed{L_T=L_A,}
\]

因为 \(n_i=0\) 的非活跃项在 token 总和与总数中均为零。目标数不同时三者可同时不同；Lean 显式见证 \(g=3,(n_1,n_2,n_3)=(1,3,0),(\ell_1,\ell_2,\ell_3)=(2,4,0)\) 时 \(L_F=2,L_A=3,L_T=7/2\)。

**Lean 与边界。** `DenseCrossModalCE.lean` 已证明 `fixedG_eq_activeFraction_mul_activeMean`、`tokenTargetMean_eq_activeMean_of_equal_counts` 和 `normalization_values_witness`。形式化使用有限类型 `Fin g`、自然数目标数和实数损失；`a=0` 与 `N=0` 的零值是显式约定，不是 Python/框架自动处理 0/0 的证明。定理只覆盖**给定已实现 mask 后**的有限和、商与等目标数退化；不证明随机 mask 下任一估计量是总体 token CE 或逐样本风险的无偏估计，不比较方差、梯度噪声、收敛速度、小 batch 稳定性、语义配对或泛化。\(L_T\) 是随机分母的比值估计，不能仅因分子写成 \(\sum_i n_i\ell_i\) 就宣称无偏。恒等式在梯度裁剪前可逐项线性扩展到对应标量目标的梯度；裁剪、Adam、动量、学习率、PAC/Adapt 跨 step 门控、DDP 全局归并与恢复之后，不等价于相同更新。当前生产仍固定 \(1/g\)，没有新增活跃/token 重归一化开关；若未来要采用，必须先明确估计目标（微批等权、活跃微批条件等权或全目标 token 加权），另证随机 mask 下的统计边界、DDP 口径与空集行为，并做 B=1/g=4 及严格 g=1 测试和短程对照。详见 [C168 报告](../experiments/2026-12-10_c168-ce-normalization/README.md)。

<a id="sec-2.2.16-c169"></a>
**C169. 关系核心与 reader 的 Pre-LN/Post-LN 单变量对照（2026-12-10；实验候选，默认 Pre-LN）。** C44 只测过 reader 的 pre-LN attention 标量增益与 \(q+g\,\mathrm{Norm}(h)\)，不是完整 Post-LN 结构消融。本轮把范围限定为 d 维共享关系核心中的注意力块和 `img_from_txt`/`txt_from_img` 两个 reader；冻结或独立前端、文本/图像 decoder、Flow 条件 reader 不同时改变，避免把前端分布漂移或语言解码变化混入。两种块分别为

\[
\mathrm{PreLN}: \quad x\leftarrow x+g\,\mathrm{Attn}(\mathrm{Norm}_1(x)),\qquad
x\leftarrow x+\mathrm{MLP}(\mathrm{Norm}_2(x)),
\]

\[
\mathrm{PostLN}: \quad x\leftarrow \mathrm{Norm}_1(x+g\,\mathrm{Attn}(x)),\qquad
x\leftarrow \mathrm{Norm}_2(x+\mathrm{MLP}(x)).
\]

两者使用同名同形 Norm/QKV/MLP 参数，故旧 checkpoint 可直接加载；但同一组权重对应不同函数，加载成功不等于训练动态等价。SSM 层不在本轮切换范围内，因此“核心 Post-LN”只指其中的 attention 层，不能声称整个 hybrid 核心的所有归一化都后移。reader 仍保留全无效 source 的显式零输出、q/source valid 掩码及原有残差/MLP 结构；RelationField 分支不属于默认 attention reader 对照。

**100 步单 seed 对照结果（2026-12-10；未通过配对验收）。** 两臂从同一 C66-LIF step100 权重以 `--init-from` 重新开始，使用 Flickr-only、0.3B、B=1/g=4、100 optimizer steps、seed42、GC=0、冻结前端、LIF query adapter 与 C139 系其余损失设置；除 `relation_norm_position` 外同配方。两臂均完成 400 个 microbatch，checkpoint 的 step/global_micro_step 一致，`txt_nonpad_frac` 在 100 个共同记录步逐项相同，诊断步 CE tokens/active 也相同，支持同数据流与 mask 计数（不是所有 RNG 状态或逐位 mask 相同的证明）。Pre/Post 末步 total loss 为 6.488/6.482，后25步中位 7.267/7.240，grad_norm 中位后25步约 1.81/1.75，均有限；中位 step time 约 2.94/2.97 s，未见明显吞吐收益。

held-out32 的聚合 token 谱出现模态分离：图像 online rank99 162→181、PR 42.89→50.64、top1 0.0726→0.0661、std_med 0.457→0.492；文本 online rank99 59→53、PR 8.28→8.15。序列均值谱图像 rank99 29→30、文本仍27。pooled online i2t/t2i 两臂均为1/32，Pre 的 own−other=+0.000224，Post 为−0.000463。8组 CE32（skip0/32 × valid/no-valid × context/all-mask）中，Post top1 全部为0，Pre 各组为0–3/32；Post−Pre 的 margin 配对增量只有 skip0/valid/allmask 的按32条 query 记录配对 bootstrap CI 完全为负（均值−0.00464，[−0.00990,−0.00016]），两个 context/valid 组弱正但 CI 跨0，其余多为负且跨0。source16 valid/no-valid 的 margin 增量均值 +0.00011/−0.00230，CI 均跨0。

**裁决：不转默认、不扫 lr/warmup/增益、不延长、不扩大 B。** 该结果只说明此 checkpoint、此短程配方和单一 seed 下，Post-LN 改善了图像 token 能量/谱覆盖并伴随文本谱略降，但没有转化为正确源排序或检索收益；不能据此声称 Post-LN 普遍更差，也不能把图像 rank99 上升称为整体反塌缩或对齐成功。它不覆盖前端、decoder、SSM、Flow、完整 Pre/Post 架构、1B、其他 seed 或长训练。详见 [C169 报告](../experiments/2026-12-10_c169-pre-post-ln/README.md)。

**补充归因（32 个固定 eval 样本的同权重逐层反事实）。** C66 初始权重进入核心前，文本 `head_out` 的均值平方/d≈1.96、中心化迹/d≈0.254，图像仅≈0.221/0.151；pre/post 两者在该层完全相同。第一个 Post attention 块把图像 RMS 从约0.62提到1.00、文本从约1.60降到1.00，同时提高/降低各自中心化迹，但首块 rank99 基本不变。rank 分化从后续 SSM 层开始扩大：C66 block5 图像160→172、文本57→47，final-Z 为161→172/63→54；逐序列分别去均值后方向仍一致（169→181/68→54），故不是单纯文本长度或跨序列均值造成。同一 Pre100 权重仅切公式就得到图像162→173、文本59→51，说明主要是前向几何而非100步训练异常；两臂 shared/text-head 参数漂移接近且 Post text-head 更小。末尾 `core.norm` 恢复 RMS 但不恢复原谱。**未证明**具体 SSM 门控的逐项因果或“文本 rank 下降导致 CE top1 下降”；reader 条件尺度也改变，但 CE 仍需单独反事实。详见报告 §9 与 `layerwise_cause.csv`。

**已证的有限边界。** 新 `ResidualNormalization.lean` 只将 LayerNorm 抽象为非空有限特征维中心化，证明退化零子层时 Pre-LN 为恒等、非零常数输入经 Post-LN 中心化后为零，并给出 \(x=(1,0)\) 时 Post-LN 得到 \((1/2,-1/2)\) 的二维见证。它**不证明**所有非恒定输入在两种结构下都不同：均值为零的输入在该简化模型下可能已满足中心化不变性；也不覆盖方差除法、仿射 \(\gamma/\beta\)、eps、真实 CUDA kernel、autograd、梯度尺度、B=1 稳定性、反塌缩或跨模态收益。Pre-LN 的恒等通路是否有利于小 batch 梯度、Post-LN 的最终归一化是否抑制共模或造成梯度问题，均须由同初始化、同数据顺序、同损失与优化器的实验检验。若短程结果恶化，不通过扫 lr/warmup/增益挽救后宣称结构结论；那些会成为新的多变量实验。

<a id="sec-2.2.16-c178"></a>
**C178. 固定 query 的 reader 输出尺度反事实（2026-12-10；否定“尺度直接中介 top1=0”的强解释）。** 在 C169 同 checkpoint、同32候选图像 Z、同 all-mask query、目标位置、clean labels 与 decoder 协议下，对 reader 输出做全局/目标位置/逐位置 RMS 匹配，保持方向不变；另做完整 Pre 输出及 q×reader 2×2。Pre100 前两 query 的 Pre CE 与 C169 原探针逐位一致。Post100 使用 native Post-core q：skip0/32 原生 top1=0；三种 RMS 恢复后 skip0 仍全为0，skip32 分别为1/0/1，margin 配对增量 CI 全跨0；完整 Pre reader 输出为0/1，CI 跨0。Pre100 上 Post reader 提高 own CE，RMS 恢复约一半 own-CE 增量，但 skip0 top1 仍0且 margin 未稳定恢复，skip32 也无一致排序改善。故尺度可影响 CE 数值，却不是“文本 rank 下降→top1=0”的充分、稳定中介；rank99 不是可直接置换的因果变量。整体输出缩放同时作用于 q 残差、source 与 MLP，不等于纯 source-message 尺度；尚未分离 attention 消息、q 残差、方向、decoder 与参数轨迹，也不证明 rank 与 CE 完全无关。详见 [C178 报告](../experiments/2026-12-10_c178-reader-scale/README.md)。

<a id="sec-2.2.16-c179"></a>
**C179. reader source message 与 q 残差分离缩放（2026-12-10；弱尺度效应，无稳定排序恢复）。** 在 C178 固定 q/source/目标/decoder 基础上，只改第一次融合的 \(x=\alpha q+\beta\mathrm{Norm}_1(h)\)（Pre）或 \(\mathrm{Norm}_1(\alpha q+\beta h)\)（Post），Q/K/V 仍用原始 q。source-match 逐候选令 \(\beta h\) RMS 等于同 q/source 的 Pre \(\mathrm{Norm}_1(h)\) RMS；Pre100/Post100 的 β 均值约1.70/1.99，q-ratio 标定 α≈1。Post100 两窗 source-match top1 均0→1，margin 点估计由负转正，但 paired Δmargin≈+0.00085/+0.00120，95% CI 均跨0；Pre100 同样未稳定恢复 top1。固定 α=0.25/0.5/2/4 且 β=source-match 时，top1 非单调且跨窗反向，所有 margin CI 跨0；q=0 显著升高 own CE，source=0 消除 other 差异但不建立正确排序。故 source 分支尺度有局部影响，q 相对强度不是统一修复手段；两者都不是 top1=0 的充分稳定解释。RMS 不恢复完整 LN 分布/方向/谱/decoder轨迹，不证明 rank 与 CE 无关，不据此加 reader 增益或扫更细网格。详见 [C179 报告](../experiments/2026-12-10_c179-reader-components/README.md)。

<a id="sec-2.2.16-c186"></a>
**C186. 文本 q 谱形的因果隔离：弱增强、目标谱置换与去集中化（2026-12-10；C66 同权重局部阴性，不排除训练后轨迹）。** C178/C179 只缩放 reader 输出、source message 或 q 残差，不能直接回答“文本协方差的哪些特征值/方向影响 CE”。本轮在独立 skip64 校准窗口估计 CE 目标行的均值、特征向量与谱，对 skip0/32 两窗各32 query、32候选的 all-mask q 在进入 `txt_from_img` 前做固定变换；图像 Z、source valid、clean labels、decoder 和候选顺序不变。变换为 \(q'=\mu+U\operatorname{diag}(s_i)U^\top(q-\mu)\)，近零特征值不做除法放大；另设 trace-match、正特征值低半区 weakboost、top8 压缩、另一核心目标谱、等逐行扰动 RMS 的随机旋转/零空间噪声，以及逐行中心化能量回配。每窗294/301个目标行、校准339行，均小于 d=256；这里的 rank99 是 CE-target 行统计，不能与 C169 全文本 token 的59→53直接比较，all-mask q 也不携带原始文本内容。

**结果。** 行能量回配组把逐行能量比控制在1.0000±0.0002；topflatten-rowenergy 将两窗 rank99 从14–17提高到35–37、top1能量从约0.35/0.48降至0.17–0.19，但 weakboost 仅使 rank99 增加约1–2，target-spectrum 的谱变化也约±1，属于较弱操纵。C66-LIF 同权重 pre/post-core 两臂的 identity top1 合计分别为1/0（Pre reader/core）和0/0（Post），与该 checkpoint 历史1/0同量级。weakboost 的合并配对 Δmargin≈+0.000035/+0.000201，95% CI均跨0；weakboost-rowenergy≈+0.000289/+0.000110，均跨0；target-eigenvalues≈+0.000271/+0.000485，均跨0。topflatten-rowenergy 的 Post 合并 Δmargin≈+0.000952，CI [+0.000114,+0.001847]，但两个分窗 CI 均跨0、Pre合并CI跨0，且 own/other CE 同升约0.044–0.060，相对等强度随机旋转的直接对比 CI 跨0，不是正确答案的选择性恢复。trace-match 无稳定效应，Post两窗反向；same-weight-other-core 的 Pre/Post 合并 CI 均跨0。固定 shuffle-source 在两臂各得3/64 top1、zero-source各2/64，说明零星 top1 并非谱修复或正确源独有。

**裁决与边界。** 当前 C66 局部证据不支持“提高弱方向能量、替换目标谱或单纯去集中化足以跨窗稳定恢复 CE margin/top1”，也不支持一般总能量解释；不据此提出谱恢复损失、扫描更强增强、扩大B、延长训练或改变默认。它不证明 rank 与 CE 无关，不否定更强/不同层/不同方向干预，也未识别方向内容、q-adapter、decoder 或训练参数轨迹的作用。原计划的 Pre100/Post100 checkpoint 已在远程被清理，故本轮不是 C169 训练后双臂的直接正反向验证；同权重 `full_other_q` 与 `same_weight_other_core` 相同，不是独立跨 checkpoint oracle。未做新 Lean：这是只读评价，不提出或落地新训练机制。详见 [C186 报告](../experiments/2026-12-10_c186-rank-causal/README.md)。

<a id="sec-2.2.16-c191"></a>
**C191. 谱干预的 attention-Q 与 q 残差通路隔离（2026-12-10；C66 同权重，无稳定排序恢复）。** C186 在 q-adapter 前同时改变 Q 与残差，不能判断谱效应来自哪条 reader 路径。本轮在 adapter 后拟合 μ/U/Λ，对 all-mask 目标 q 做 top8 压缩并逐行能量回配，分别只改变 attention-Q、只改变 q 残差/MLP 输入或同时改变；另设等逐行扰动 RMS 的随机平面旋转、trace 与同权重 other-core 控制。两窗各32 query×32候选，校准339行，topflatten 将评价 rank99 从14–17提高到35–37、top1能量从约0.35/0.48降到0.17–0.19。Q-only 的 own CE 变化仅约−0.000106/+0.000322 nats，合并 Δmargin≈+0.000215/+0.000084，CI均跨0；residual-only 使 own/other CE 同升约0.091/0.099，Δmargin≈+0.000093/+0.000650，CI跨0。topflatten−random 的直接对比在 Q/residual/both 均跨0；Post both 的 skip0 弱正 margin 未在 skip32 复现，random both 也得到相同 top1 总数。故不支持 attention-Q 谱形是充分直接原因，也不支持去集中化残差可稳定恢复排序；不证 rank 无关，不排除更强/其他层/训练后轨迹。**协议边界：** B=1 adapter 输出扩展到 B=8 与原生 SDPA 不等价，早期 pilot 已排除；最终每批重跑 adapter，两窗4096个 identity CE 与 C186 逐位相同，v2仅修正谱统计且每窗18432个CE逐值不变。Pre100/Post100 checkpoint 仍缺失，本实验不直接检验训练后双臂。无新 Lean 或生产机制。详见 [C191 报告](../experiments/2026-12-10_c191-rank-qpath/README.md)。

<a id="sec-2.2.16-c51"></a>
**C51 高秩背景复验（2026-12-08，仍未通过）。** 在 C49 的冻结 SigLIP 双前端、正确 cross-pred 路由、NP/residual=0.05、all-mask query、decoder-valid=0 配方上，仅令 `cross_text_dense_ce=1`，从同初始化新训 100 步（B=1/g=4、seed42）。训练 dense cross_txt≈12.694→4.915，中位≈4.79 s/step、峰值≈5.99 GB，rank99=161/58、dead=0；但 pooled top1=1/32、1/32，CE32 top1≤2/32 且 main context/no-valid all-mask 的 other−own 为负。source16 sparse valid/no-valid other−own≈+0.00103/−0.00240，all-valid≈+0.00115（10/9/11 of 16 other 更差）；zero-attn−own 分别≈−0.0568/−0.1348/−0.0223，no-valid 0/16 zero 更差，未复现 C49 的正一般源效用。故仍不转默认、不扫目标子集/权重/延长。run1 因远程数据盘满未保存 ckpt，run2 改存系统盘完成；探针只对 run2。详见 [C51 报告](../experiments/2026-12-08_c51-dense-ce/README.md)。

<a id="sec-2.2.16-c53"></a>
**C53. 冻结 frontend 时仅训练 SigLIP 原生连接器（DEV；默认 False；100 步单臂待裁决）。** C49/C52 ckpt 逐位比较证实：`freeze_frontend_img/txt=1` 不仅冻结原生塔与 frontend 块，也冻结了 `patch_embed.proj` 的两个随机初始化 Linear；两个 ckpt 的四个投影张量 bit-equal，PAC anchor/new 组因此各只剩 3/2 个带状态参数。C53 不改变原生塔、frontend 块、head/core、reader、损失或 PAC 学习率，只在对应 `freeze_frontend_*=1` 时将 `patch_embed.proj` 从 C18 冻结集合豁免并恢复 `requires_grad`；它进入既有 anchor/new 参数组，EMA target/anchor 协议不变。默认 False 保持 C18/C20/C49 行为。

数学上这只是参数冻结集合的改变，不是“恢复全部 frontend 训练”：连接器 \(\phi_m\) 可沿其输出路径接受梯度，而其余 \(\theta_m\) 对损失的导数为零。`FrozenFrontendAblation.lean` 的 C53 标量命题证明 \(\partial_\phi(\psi\phi x-y)^2=2(\psi x)(\psi\phi x-y)\)，并给出 \(\psi,x\) 与残差均非零时梯度非零、下游闭合 \(\psi=0\) 时为零的条件；它**不证明真实 Linear/LayerNorm/Transformer Jacobian 非零、优化有效、表示秩保持或恢复、教师可映射、跨模态配对、反塌缩或收敛**。C18 已证明参数冻结不等于表示冻结，反之只放开连接器也不等于此前“整个 frontend 可训练”的实验。

实验仅在 C49 配方上增加两个连接器开关，不混入 C51/C52 的 dense/content-only CE；B=1/g=4、seed42、100 步、NP/residual=0.05。验收须同时看连接器位移/梯度、held-out rank99/std/dead、NP/教师方向、pooled 与 CE32 两窗口/source16；若只有教师 cos 或连接器变化而无跨窗口配对改善，不转默认、不扫 lr/层/权重、不延长。

**C53 结果（2026-12-08，未通过）。** 四个 online 连接器均更新，text proj.0/2 权重 update-L2≈10.06/9.18，image≈3.23/3.07；冻结 frontend 块逐位不变，anchor 保持初始值，target 按 EMA 更新。step100 NP image/text cos≈0.381/0.699，仅比 C49 的≈0.365/0.682 小幅提高。但 rank99 从 161/58 降至 **115/10**，std≈0.403/0.179、dead=0；online/target/NP pooled top1≤1/32，CE32 最高 3/32 且第二窗口≤1/32、排名近随机，source16 other−own 在 valid/no-valid 为 +0.000616/−0.000706。中位 step≈5.50 s vs C49≈4.84 s（+13.7%），峰值显存约 6.14 GB。故不转默认、不扫 lr/层/权重、不延长；文本位移与秩下降只是同run相关，不能宣称因果。详见 [C53 报告](../experiments/2026-12-08_c53-native-connector/README.md)。

<a id="sec-2.2.16-c54"></a>
**C54. 跨模态 pooled Z 线性 ridge（只读；未提出新目标）。** 对 C49/C53 的干净未 mask online pooled Z，在 Flickr train 前 128 对上仅用训练均值中心化，拟合 \(X\to Y\) 的 float64 kernel ridge；λ=0.1/1/10/100，eval skip0/skip32 各 32 对。λ 的 primal 为 \((X_c^\top X_c+\lambda I)^{-1}X_c^\top Y_c\)，不是除以 \(n+\lambda\) 的另一种缩放。C49 λ=0.1 时 I→T/T→I 的 train-fit row top1 均为 128/128、rank=1，但 held-out 各自最好仅 1/32 与 4/32；λ=1 时 T→I 在 skip0 达 4/32、rank≈15.84，其他方向/窗口仍弱。C53 所有 λ 的 train-fit 与 held-out 均更差。λ=100 时 held-out paired cos 仍约 0.97–0.98，却只有 1–3/32 top1，说明收缩到均值可产生高余弦而无样本判别。

train split 可能包含编码器训练已消费的样本，train-fit 不是独立泛化；该实验只覆盖 pooled 线性读出，不排除非线性/token/区域映射、互信息、语义等价、端到端训练或反塌缩。原始 JSON 的 `i2t/t2i` 在 mapped 矩阵中只是行/列指标，只有 row→column 对应当次拟合方向；column 不是独立反向 ridge。故不扫 λ、不据此新增对齐损失。详见 [C54 报告](../experiments/2026-12-08_c54-crossmodal-ridge/README.md)。

<a id="sec-2.2.16-c55"></a>
**C55. 原生文本 pooler 的 right-pad/无 mask 末位协议与内容控制（只读）。** 当前 SigLIP tokenizer 实测为 right-pad、pad=0、eos=1、add_bos=False/add_eos=True；固定 64 位输入的 EOS 通常不在物理末位。HF `SiglipTextTransformer` 却按 “sticky EOS, last token always EOS” 直接取 `last_hidden_state[:,-1]` 过 head。该 checkpoint 没有 `visual_projection/text_projection`，因此旧探针的 projected/pooler 相同是回退逻辑，不是两个不同投影等价。

同一批 32 个 Flickr eval 样本上，固定长度 right-pad、`attention_mask=None`、物理末位+head 在 skip0/skip32 均为 32/32，own−other≈+0.191/+0.181；mask=valid 后降为 6/7、8/6，真实 EOS 读出为 1/2、4/5，截断到 EOS 无 mask 也仅 1/2、4/5。left-pad 无 mask 为 17/20、23/22，说明位置/pad 交互很强。随机替换内部词后为 1/0、3/1，仅保留 BOS/EOS 也近随机，故 32/32 不能只用长度或 pad 身份解释；内部词序打乱后仍为 29/31、32/32，说明主要是词袋内容而非顺序/句法。它不是 pad/长度不变的通用句向量，也不是语义证明。

C49 学生 mean/last/valid-last 原始检索均近随机；固定 λ=10 的 train128→eval ridge 中，文本教师 \(R^2\) 约 0.37–0.41 train、≤0.002/负 held-out，联合检索最好 4/32。仅在 eval 把学生文本塔 attention mask 改为 None 后，重拟合 ridge 的 joint top1 提高到约 3–7/32、row rank≈8–10，但这不是原 Z 直接检索或端到端训练结果，且忽略 pad mask 会破坏当前 valid-only 隔离边界。详见 [C55 报告](../experiments/2026-12-08_c55-native-text-readout/README.md)。

<a id="sec-2.2.16-c56"></a>
**C56. 直接 pooler 文本教师切换为 no-mask 固定末位读出（DEV；默认 False；100 步未通过配对验收）。** 令学生图像/文本 pooled 仍为有效 token masked mean \(\bar z^I,\bar z^T\)，投影仍为 \(P_I,P_T\)。C42 直接项的文本目标由 masked-valid teacher \(t_T^{\rm valid}\) 改为
\[
t_T^{\rm last}=H_T\big(E_T^{\rm native}(T;\,\text{attention\_mask}=\mathrm{none})_{L}\big),
\]
这里的实验协议恰恰是 **不传 attention mask**（所有 64 个位置参与），取物理 \(L=63\) 的 hidden，再过同一个冻结 text head；图像教师不变。损失仍为 \(0.5[(1-\cos(P_I\bar z^I,t_I))+(1-\cos(P_T\bar z^T,t_T^{\rm last}))]\)，权重 0.05，空有效行仍按原 paired-active 规则处理。该开关要求 `native_pool_distill_weight>0`，默认 False，旧 ckpt 缺省恢复 False。

**单变量边界：** JEPA 的干净 target/context 编码、C43 残差项及其 EMA 均值、C46 token hidden 教师、学生文本塔 mask 全部不变；C43 pending 仍累计 masked-valid 文本教师。开启后只在直接项需要额外一次冻结文本塔前向，位于既有 `no_grad` target 区，不增加可训练参数、不改变 \(Z\) 连续性或推理路径。B=1/g=1 有定义，无跨样本统计；梯度累积仍是各 microbatch 等权平均，DDP/world 与 checkpoint 规则不变。

**证明范围：** `NativePoolerDistill.lean` 新增 `meanTwo_eq_last_iff`、`meanTwo_zero_last_two_diff` 与 `meanTwo_constant`：有限两行均值通常不等于末位，只有另一行也等于末位时才相同。这证明“masked mean 与 last readout 不是一般等价重写”，**不证明** HF 双向注意力/pad 行为、32/32 的可泛化性、学生可表示性、参数梯度非零、优化收敛、跨模态对应、检索提升或反塌缩；也不授权把 no-mask 学生塔或 pad 位 pooled 直接转为默认。

**验证与结果（2026-12-08，未通过）。** 配置 roundtrip、旧默认、教师路由、C43 教师不被替换、B=1/g=4 更新/提交/恢复与真实 GPU 2 步预检均通过，随后完成 C49 同配方 100 步。step100 NP raw≈0.556、图像/文本 cos≈0.364/0.465，residual≈0.967，grad≈2.10；中位≈4.90 s/step、峰值≈5.99 GB。held-out rank99=161/62、dead=0，但 online/target/NP/ckpt-mean-residual pooled top1≤1/32，NP/残差 own−other 分别约 −0.00008/−0.00431。CE32 top1≤3/32：main no-valid context 的 +0.00264/3/32 未在 skip32 context、all-mask 或 valid 协议复现，skip32 no-valid all-mask Δ≈−0.00010。source16 other−own 在 valid/no-valid 仅 +0.000418/+0.000707，other worse=9/16、7/16。λ=10 强教师 ridge 文本 held-out \(R^2<0\)，joint 最好 3/32；token ridge 与 C43b/C46 基本相同。故不转默认、不扫权重/λ/位置、不延长，并停止继续更换 pooled 教师读出；不排除非线性、区域—短语/token 级或其他数据/reader 缺口。详见 [C56 报告](../experiments/2026-12-08_c56-native-last-teacher/README.md)。

<a id="sec-2.2.16-c57"></a>
**C57. 原生文本塔内部 key mask 协议（DEV；默认 False；C57a/b 均未通过直接配对验收）。** C55 的 eval-only 反事实显示：对 C49 学生文本塔忽略 `attention_mask` 后，固定 λ=10 的 pooled→强教师 ridge 联合 row rank 从约 12.7 降至 8–10；但原 Z 直接检索仍近随机，且该数字来自重新拟合的线性读出，不是训练收益。C57 把这一协议作为独立训练变量，不与 C56 的教师切换混合。

令原生文本塔为 \(E_T^{\rm nat}\)，C57 仅把其调用从 \(E_T^{\rm nat}(T;A=v)\) 改为 \(E_T^{\rm nat}(T;A=\mathrm{none})\)。其后的 `TextEncoder.frontend`、`head`、共享/独立 core 仍接收原 `valid`，所以自建 backbone 的 pad key mask、SSM pad 隔离、内容位置、损失有效行、pooled 评测和 decoder valid 协议均不变；online/target/anchor 共享同一冻结塔对象，但 mask 开关属于各编码器包装器。**修正后的 C57b 只让 online 使用 no-mask；target/anchor 显式保持 masked-valid**，所以 JEPA target、Gram 锚及 C42/C43/C46 教师不随开关改变。它**不是**“整个编码器完全忽略 pad”，也不是 pad 不变修复。C57a 的旧实现把三个包装器都设为 no-mask，因此是学生、目标和教师联合协议实验；C58 再叠加 C56 显式强教师只是重复计算同一个 no-mask 教师，已中止，不构成独立交互证据。

**数学边界。** 对 query 内容位置 \(q\)，无 mask softmax 的分母包含 pad key：
\[
o_q=\frac{\sum_{k\in V}e^{s_{qk}}v_k+\sum_{k\notin V}e^{s_{qk}}v_k}
{\sum_{k\in V}e^{s_{qk}}+\sum_{k\notin V}e^{s_{qk}}},
\]
而 masked 路径的第二组权重为 0。`EncoderPaddingInvariance.lean` 的 `unmasked_pad_attention_changes_content_output` 用一个内容值 1、pad 值 100、等权的两行 witness 证明二者一般不同；既有 `maskedAttention_weights_masked_keys` 证明 masked key 权重为 0。这些命题不证明真实 Q/K/V 下 pad 权重非零、参数梯度非零、表示更有语义、检索提高或训练稳定。相反，取消 mask 后内容输出一般依赖 pad id、pad 总数、左右布局和绝对位置；任何收益只能先限定在固定长度/固定 tokenizer 协议内，不能据此宣称满足 valid-only 或左右 pad 不变契约。

**小 batch、成本与结果。** 开关无跨样本统计，\(B=1,g=1\) 有定义；不增加参数或塔前向次数，只改变注意力 mask。旧 ckpt 缺省 `native_text_no_mask=False`，开启仅支持 `text_frontend=siglip2_text`。配置/路由/B=1/g=4 更新恢复与真实 GPU 预检通过；正式 100 步沿用 C49 的 NP direct/residual=0.05、关闭 C56 教师切换，中位≈4.78 s/step、峰值≈5.99 GB。step100 NP 图像/文本 cos≈0.356/0.428，rank99=161/56、dead=0；online/target/NP/residual pooled top1≤1/32。CE32 top1≤3/32，main no-valid context 虽有 +0.00172、22/32 other 更差，但 skip32 context Δ≈−0.00022、top1=0；source16 other−own≈−0.00745/−0.00191，other worse=6/16、9/16。因此直接配对未通过，不转默认。

**C57a 的有限信号与归因限制。** 固定 λ=10 强教师 ridge 下，C57a mean 文本的 joint row top1 在 skip0/skip32 为 6/32、5/32，rank≈9.84/9.13，文本 held-out \(R^2≈0.118/0.131\)、cos≈0.705/0.709；C49/C56 同协议 rank≈12.7、\(R^2≈0\) 或为负。该改善跨两个 eval 窗口，但仍是 train128 拟合的线性读出，不是原 Z 检索、CE 排名或语义泛化；更重要的是，C57a 的 target/anchor 教师也同步变为 no-mask，因此**不能把它单独归因于 online 学生 mask**。**C57b online-only 结果（仍未通过直接配对）。** 修正 target/anchor 为 masked 后，NP 文本 cos 恢复到≈0.680；rank99=161/50、dead=0，但 pooled top1≤1/32，skip32 四个 CE Δ 全负且 valid all-mask own-better 仅 6/32，source16 other−own≈−0.000018/−0.000733、other worse=6/16、5/16。强教师 ridge joint mean row top1=4/32、1/32，rank≈10.63/9.25，文本 \(R^2≈0.099/0.113\)，比 C49/C56 的 rank≈12.7、\(R^2≈0\) 或为负要好，但弱于 C57a 的 top1=6/5。因此 online 协议可能贡献部分线性可读性，却没有恢复直接样本配对；不能定量拆分 C57a 中目标/教师共同变化的贡献。C57a/b 均不转默认、不扫参或延长，本轮停止新增 pooled 教师/学生 mask 组合。详见 [C57a 报告](../experiments/2026-12-08_c57-native-text-nomask/README.md) 与 [C57b 报告](../experiments/2026-12-08_c57b-online-only/README.md)。

<a id="sec-2.2.16-c66"></a>
**C66. CrossModalReader 的 Q 支路 LIF/GELU 残差适配器（DEV；默认 `none`；Lean/CPU 与 100 步两臂对照完成，未通过跨窗口验收，不转默认、不扫参）。**

**问题与非目标。** C60 的小样本诊断显示 masked query 在进入 reader 前已高度相似、不同 query 的 attention/message 近乎相同，而 V/out 梯度占主导；QK 温度和 clean-Z oracle 没有证明简单放大 attention 或恢复 token 差异即可改善 CE。C66 只检验一个结构假设：在 Q 进入原 QKV 前增加一个**逐位置、有限时间步、无 batch/跨 step 状态**的非线性残差支路，是否能提高 query 条件化及样本特异读取。它不声称脉冲具有生物合理性、节能性或天然正则化，不替换主 Z，不改变 M̄、谱势、target/anchor、decoder、图像→文本以外的 reader 或任何损失公式。

**定义。** 对 `txt_from_img` 的输入 \(q\in\mathbb R^{B\times L_q\times d}\)，先 \(u=\mathrm{LN}(q)\)，再由 \(W_{\rm in}:d\to r\) 得 \(x=W_{\rm in}u+b_{\rm in}\)，其中 \(r=\max(1,\lceil d/4\rceil)\)。输出 \(W_{\rm out}:r\to d\) **零初始化**，残差缩放为 \(\gamma>0\)：
\[
\tilde q=q+\gamma W_{\rm out}a(q),\qquad
Q=\tilde qW_Q^\top,
\]
其中 \(a(q)\) 为适配器输出。`gelu` 对照取 \(a=\mathrm{GELU}(x)\)；`lif` 模式在每个前向、每个 query 位置独立初始化 \(v^{(0)}=0\)，对 \(t=1,\ldots,T\) 计算
\[
v^{(t)}=\beta v^{(t-1)}+(1-\beta)x,\qquad
s^{(t)}=\mathbf 1[v^{(t)}\ge\vartheta],\qquad
v^{(t)}\leftarrow v^{(t)}-s^{(t)}\vartheta,
\qquad a=\frac1T\sum_{t=1}^T s^{(t)}.
\]
默认 \(T=4,\beta=0.9,\vartheta=0.5,\gamma=1\)。这里采用**硬阈值、减去阈值的硬 reset**；前向阶跃使用 surrogate derivative \(1[|v-\vartheta|\le 0.5]\)（实现可采用等价的三角形/盒形导数，具体以代码为准），它不是阶跃函数的真实导数。\(a\in[0,1]^r\) 是有限时间平均发放率，最后经连续 \(W_{\rm out}\) 回到 \(d\)；因此 \(\tilde q\)、attention、reader 输出和共同 Z 都保持连续，脉冲只是内部激活，不形成 VQ/FSQ、码本或离散 Z 瓶颈。

**初始等价与参数对照。** \(W_{\rm out}=0\) 时 \(\gamma W_{\rm out}a=0\)，所以无论 LIF 的阈值/发放率或 GELU 激活如何，初始 \(\tilde q=q\)，原 reader 的全部计算、mask 和输出严格不变。LIF 与 GELU 使用相同 LN、\(W_{\rm in},W_{\rm out}\)、\(r\) 和零初始化，故可训练参数量完全相同；二者只在非线性时间动态上不同。`none` 不创建适配器参数，旧 checkpoint 的 state_dict 键和 PAC 参数组顺序不变。

**Lean 命题与边界。** `ReaderSpikingAdapter.lean` 只验证：硬 reset 在 \(v<\vartheta\) 与 \(\vartheta\le v\) 两支的代数恒等式、零输入/零初值且 \(\vartheta>0\) 时不发放、非空有限集合上平均发放率在 \([0,1]\)，以及零输出投影时残差为零。reset 分支不依赖 \(\beta\)，零输入定理也不需要额外的 \(\beta\) 前提。这些命题**不证明**真实 surrogate 梯度正确、膜电位有界（未额外限制 \(x\) 或 \(\beta\) 时不应声称全局有界）、参数梯度非零、query 多样性提高、配对/CE/检索改善、反塌缩、收敛、GPU 加速或神经形态能效。阈值比较的 Decidable、浮点 kernel、bf16/AMP、DDP 与 autograd 由 Python 回归和真实 GPU 预检覆盖，不由实数 Lean 定理替代。

**CPU 实现状态（2026-12-08）。** 配置字段为 `cross_txt_q_adapter{,_ratio,_beta,_threshold,_steps,_gamma}`，训练与 AutoDL 入口均已透传；只允许 `attention` reader，`relation_field` 与适配器同时开启会显式报错。`ReaderSpikingAdapter` 使用盒形 surrogate \(1[|v-\vartheta|\le0.5]\)，每次前向从 \(v=0\) 开始；LIF/GELU 共用 LN/线性形状并零初始化 `out.weight/bias`。适配器初始化在临时 RNG 分支中执行，同 seed 的 `none/lif/gelu` 不改变其后 decoder 的随机初始化。专项测试覆盖旧默认恢复、非适配器参数一致、零初始化逐位等价、重复前向/逐位置独立、q mask、空 source 整行置零、surrogate 边界、参数梯度、等参数量以及完整训练的 B=1 `g=1/g=4` 更新保存恢复；全量 266 个 Python 测试通过。**默认随机小权重在早期真实 tiny 前向中可能零发放：此时 `out.weight/inp` 梯度可为零而 `out.bias` 仍有梯度；测试通过显式偏置覆盖发放路径。因此“模块已接线”不等于“默认真实数据上所有参数持续学习”，预检必须记录实际发放率与各参数梯度。** 真实数据 2 步 GPU 预检已完成：step1/2 total≈7.048535/5.850974、grad≈13.84/5.89、step≈4.97/4.75 s、TensorBoard 显存≈5.53/5.77 GB，step1 与 C60 的 7.04854 一致；但 16 次 reader 调用的平均发放率仅≈0.000435，后 8 次全为 0，`inp/norm` 单次梯度范数最大仅约 \(10^{-6}\)–\(10^{-8}\)，`out.weight` 仅 3 次调用非零梯度，`out.bias` 每次非零，两步 `out.weight` 增量 L2≈0.00711。该预检只证明可运行和初始等价，不证明持续学习或收益。100 步 GELU/LIF 对照随后已完成，见下段与 [C66 报告](../experiments/2026-12-08_c66-q-spiking-adapter/README.md)。

**100 步结果与否决（2026-12-08，单 seed）。** 两臂沿用 C49 配方，B=1/g=4、seed42、100 步，step1 total 均为 7.048535；step100 total GELU/LIF≈6.7855/6.7842、grad≈2.15/2.15、显存≈5.99 GB。GELU/LIF 中位 step≈5.67/4.84 s，但 GELU 后段与其他 GPU 任务短暂重叠，不能据此声称 LIF 加速。801 次前向调用中，LIF 平均发放率≈0.000289、248 次非零；GELU 激活均值≈0.05854。`out.weight` 非零梯度调用分别为 400/400（GELU）与 118/400（LIF），`out.weight` 更新 L2≈0.259/0.0474。C60 checkpoint 已被并行清理，无法重跑同协议基线，故使用本地完整归档的 **C49** CE32/source16/pooled JSON；C60 仅作训练/query 参照。GELU 在 main32 四个 context/all-mask × valid/no-valid 组合的 ΔCE 均为正（+0.00128～+0.00186），main valid/all-mask rank≈12.62/13.12；但 skip32 context ΔCE≈−0.00024/−0.00057，no-valid all-mask≈−0.000188，source16 valid other−own≈−0.000037，pooled online top1=1/32、0/32，未跨窗口/协议复现。LIF 在 skip32 全部 ΔCE 为负且 top1=0，source16 valid other−own≈−0.00168、other worse=4/16，zero−own 在 valid/no-valid≈−0.00728/−0.01423，整体弱于等参 GELU。两臂 image/text rank99≈161/62–63、dead=0；query 诊断中 adapted-Q PR 从 C60 原 Q 的参照提高到≈2.01/2.13、Q cos≈0.906/0.940，但 attention cos≈0.9975/0.9985、message cos≈0.99997/0.99998、message PR≈1.60/1.57，仍近均匀/同质。故不转默认、不扫 T/β/θ/r、不延长；这只否定当前默认构造与单 seed/100 步配方，不否定所有可能的脉冲初始化或 reader 结构。

**小 batch、状态与 checkpoint。** 适配器没有跨样本 token 混合、BatchNorm、负样本队列或 M̄ 依赖，因此 \(B=1,g=1\) 有定义；每个 microbatch、每次前向都重新初始化 \(v\)，梯度累积不共享膜状态，DDP 不需要额外归约，resume 只需保存 LN/线性参数。对 q pad 位置仍在 reader 末尾统一置零；适配器内部逐位置独立，不读取 `q_valid`，所以 pad 位置的中间状态不影响有效 query。空 source 仍沿用原 reader：SDPA 先以安全全 key 避免 NaN，再由 `has_source` 将 attend、残差/MLP 整行置零；C66 不改变这一契约。只用于 `txt_from_img`，不改变 `img_from_txt`，避免同时引入两个模态变量。

**三档代价与替代方案。** 新增参数为 \(2dr+3d+r\)（LN 的 weight/bias 共 \(2d\)，`inp` 为 \(dr+r\)，`out` 为 \(rd+d\)）；d=256、r=64 时为 33,600，相对 0.3B reader 很小。每个 query 位置增加 \(O(TL_qdr)\) 的串行 Linear/阈值操作；T=4 时这部分约为单次 d→r→d MLP 计算的 4 倍，但相对完整前端/注意力仍需实测，不能宣称加速。CPU tiny 必须可运行；0.3B–7B 使用同一模块，GPU 走 bf16/AMP 和现有 SDPA，时间步内是并行张量操作、时间步间串行，不依赖专用 SNN kernel。若等参 GELU 与 LIF 都无效，应优先保留更简单的 GELU 结论并停止该支路，而不是扫 T/β/θ/r。

**实验计划与否决条件。** 先做配置/旧默认、零初始化等价、逐位置 reset、q pad 无交叉影响、空 source、surrogate 梯度、LIF/GELU 等参、B=1/g=1 与 g=4 更新保存恢复测试，再做真实数据 2 步预检。若启动 100 步，只比较 C49 同配方基线、等参 GELU 与 LIF 三臂，B=1/g=4、seed42；不扩大 B。验收必须同时看 CE32 两窗口 context/all-mask、source16、query/attention 多样性、grad/step/显存，以及完整训练后的 pooled/rank99/std/dead。若只有 adapter 内部发放率或 query PR 改变而 CE/source/配对无跨窗口改善，不转默认；若 LIF 不优于等参 GELU，也不宣称脉冲本身有优势。

<a id="sec-2.2.16-c59"></a>
**C59–C60. 区域—短语读出、region 第二窗口与 reader/query 诊断（只读；不新增训练目标）。** C59 在 Flickr30k Entities 上建立官方 ID、box/phrase chain、subword span 与 patch region 的真实映射；同图少量人工标注框和 multi-positive chain 使随机 top5 很高，未标注框不能当确定负例。C49 学生 pooled phrase/region ridge 在第一窗口未超过同图 phrase 置换，native 仅有较弱身份信号。C60 以同配方 100 步有效复现 C49（主要 loss/grad 标量一致，不声称逐位相同），在 `skip32` 的 137 phrase 新窗口中，学生 ridge top1=0.182、置换范围 0.168–0.182，图像 cluster bootstrap 的 top1/rank 身份差区间跨 0；C59 的事后 `area_frac 0.2–0.4` 子集只有 17 个 phrase 且置换退化，不能声称复现。native 总体仍有弱身份优势（top1 差≈+0.072，95% CI≈[0.008,0.147]，rank 改善≈0.63），但 positive−negative max 仍为负，不能直接作为蒸馏目标。详见 [C59 报告](../experiments/2026-12-08_c59-region-phrase/README.md) 与 [C60 报告](../experiments/2026-12-08_c60-region-repro-reader/README.md)。

reader 诊断进一步显示：8 个 held-out 样本上 own/other source-Z 梯度余弦≈0.93，own/flip 的 V 梯度余弦≈0.995–0.997 且范数远大于 K/Q；attention 归一化熵≈0.996–0.997，不同 query 的 attention 余弦≈0.998、message 余弦≈0.99997、query PR≈1.6。own/flip 的 value 变化经近均匀聚合后 message RMS 差仅约 0.02–0.04。masked query 的 PR 从 native/proj≈7 降到 frozen frontend≈4、head≈2.5–2.8、core≈2；但 QK 温度×4/×16、reader 组件消融和 clean-Z residual oracle 均未显示简单恢复多样性即可显著改善 CE（α=0.5 仅 5.863→5.840，α=1 含答案且不更好）。这些是单 seed、小样本的描述性梯度/几何证据，**不证明 attention 均匀或低 PR 是配对失败的唯一原因，也不证明 K 永远无信息、V 梯度等价于优化器更新或 query 多样性与因果无关**。不实施 QK 温度、residual 蒸馏、region-pooled 对比或新的无对应标签正则；后续需要更多候选/跨图 region 评价、可靠 phrase 类型或真正的多正例监督，并先过数学、Lean、空集合/多正例权重与 B=1 门禁。

<a id="sec-2.2.16-c63"></a>
**C63. 完整解冻文本 frontend（已有冻结开关的单变量实验；默认仍冻结；100 步未通过）。** C53 只恢复 SigLIP 随机连接器，C63 则在 C49/C60 高秩配方上令 `freeze_frontend_txt=0`，同时保持 `freeze_frontend_img=1`、原生文本/视觉塔冻结、target/anchor、NP direct/residual=0.05 与其余损失不变。可训练参数由约 123.29M 增至 225.37M；它不是“解冻原生 SigLIP 塔”或“解冻整个文本编码器”。本实验没有新增目标或结构，因此没有新增数学命题；既有 `FrozenFrontendAblation.lean` 的参数冻结/链式法则边界不覆盖真实优化、表示秩或语义收益。

B=1/g=4、seed42、Flickr-only 100 步后，step100 total≈6.979、NP raw≈0.491、NP img/txt cos≈0.334/0.614、grad≈1.98；中位 step≈5.20 s、峰值记录≈6.83 GB（C60≈4.98 s、5.99 GB）。held-out online image/text rank99=160/**2**，text PR≈1.10、dead≈2.34%，target text rank99 也为 2；pooled 各表示 top1≤1/32。CE32 最好为 skip32 valid all-mask 的 3/32，但 main valid top1=0，另一窗口/decoder/query 协议的符号与排名不稳定；source16 other−own≈−0.000005/−0.000359（valid/no-valid，均 9/16 other 更差），zero−own 仅≈+0.0044/+0.0115。8 样本 masked query 的 proj 输出由 C60 的 cos≈0.755、PR≈7.45、RMS≈0.173 变为 **cos≈0.9996、PR≈1.13、RMS≈9.15**，native hidden 完全相同；最终 Z PR≈1.09。attention 分布 cos≈0.9988、message cos≈0.9995、message PR≈1.01。固定 λ=10 强教师 ridge 的文本 held-out \(R^2<0\)，joint top1=2/32、1/32。

故不转默认、不扫学习率/层/权重、不延长。该结果只否定当前单 seed/100 步/Flickr-only 配方下的完整解冻，不证明所有部分解冻、lr 或长训无效；proj 低多样性与最终 rank99=2 是同 run 的逐层定位证据，不是唯一因果证明。详见 [C63 报告](../experiments/2026-12-08_c63-textfront-unfreeze/README.md)（远程产物沿用 `c61_textfront` 前缀；C61/C62 编号已由并行 region/reader 工作使用）。

**C63 的初始分量恢复（eval-only）。** 把 online 文本分量分别替换为冻结 anchor 的初始值、每个 mode 从完整训练权重独立开始：仅恢复 proj 时 rank99 2→4，恢复 proj+frontend 时→61（head/core 仍训练），再恢复 head 时→81、PR≈12.3；但 pooled top1 始终 1/32，恢复 proj+frontend+head 后 own−other≈−0.00136。故输入前端漂移是低秩的重要可干预来源，而恢复秩不恢复配对；这不是重训方案、各层独立因果分解或默认恢复建议。8-bit Adam 的量化 state 不能按普通 `exp_avg_sq` 解读；`new` 组梯度 step1≈8.89、step10 后≈0.03–0.07，只作优化过程描述。

**C64. C63 + C46 逐 token native hidden 保持（单组合 100 步，未通过）。** 在 C63 上启用已经 Lean 审查、默认 0 的 `native_token_distill_weight=0.05`，其余不变。step1–10 文本序列中心化能量与 C63 几乎相同（step3≈0.0065），说明该项没有阻止最初的能量骤降；step25 能量≈0.0246（C63≈0.0036）只代表训练窗轨迹分化。step100 token raw≈0.696、NP raw≈0.527、grad≈1.96，中位≈5.23 s、峰值≈6.83 GB。held-out text online/target rank99 仍均为 **2**，online PR≈1.21、std≈0.130、dead≈0.39%；pooled top1≤1/32，CE32 最好 1/32 且 skip32 valid all-mask=0/32、other−own≈−0.000935，source16 other-worse=6/16（valid），query proj PR≈1.45，强教师 ridge 文本 \(R^2<0\)。因此不扫权重、不延长；它只否定该交互配方，不否定其他 lr/部分解冻/权重。详见 [C64 报告](../experiments/2026-12-08_c64-token-frontend-distill/README.md)。

**C67. C63 + `pac_new_lr_scale=1`（100 步；有限几何变化，配对未通过）。** 该开关把 new 组默认 3× 改为 1×，但 new 组同时含文本编码器未冻结部分与文本 decoder，故不是 frontend-only lr 实验；C64 token 项恢复 0。step3/10 文本中心能量≈0.0095/0.0240，略高于 C63 的 0.0065/0.0145；step100 NP raw≈0.465，但 total≈7.325、grad≈2.62、new grad≈1.53，不能称为全面稳定化。held-out online/target text rank99=**4/2**、online PR≈1.92、dead=0，image rank99≈160；pooled top1=1/32。query proj/frontend/head/Z PR≈1.55/1.48/1.33/1.81，仅较 C63 小幅恢复。CE32 main valid context top1=0、Δ≈−0.000561；skip32 valid context/all-mask top1=3/2、Δ≈+0.00030/+0.00049，但 no-valid/all-mask 与 source 方向不一致。source16 other-worse 均 7/16，valid other−own≈−0.000128；ridge 文本 \(R^2<0\)。故不转默认、不扫 lr、不追加拆组长训；单 seed 短训不排除其他分组/lr/部分解冻。详见 [C67 报告](../experiments/2026-12-08_c67-lr1-textfront/README.md)（远程前缀 `c65_lr1_unfrozen`）。

<a id="sec-2.2.16-c68"></a>
**C68. Reader 加性 q 残差移除的 eval-only 反事实（只读；不实施 q=0）。** 对 \(x=q+\mathrm{norm1}(h)\)，诊断在 `norm1` 输出上加 \((g-1)q\)，精确得到 \(x_g=gq+\mathrm{norm1}(h)\)；Q/K/V、SDPA、source mask、MLP 与 q_valid 均不变。因此 \(g=0\) 只移除 q 残差，**不**把注意力中的 Q 置零，也不是纯图像 decoder。该 hook 仅在探针中存在，不进入配置、训练或 checkpoint；`g=1` 无 hook，C66 适配器存在时捕获适配器后的 q。

在 C66-GELU step100 上，32 候选/all-mask/decoder-no-valid 的 main 窗口中，g=1→0 的 own CE≈6.440→7.420、平均排名 13.06→16.59（1-based）、top1 3→1，other−own 均值 +0.00178→−0.00373；skip32 own CE≈6.364→7.401、排名 17.69→18.66、Δ≈−0.00019→−0.00687。main g=0 的 Δ中位数仍为正而均值为负，源于少数大负差样本，不能只凭计数宣称一致方向；skip32 均值/中位数均负。source16 valid/no-valid 下 g=0 的 other−own 仅约 +0.0102/+0.00066且 9/8 of 16 other 更差，zero-attention−own 却达约 +6.49/+12.30、均 16/16 zero 更差，多个样本 CE≈20；这是 decoder 对一般源依赖和输出失稳，不是正确配对特异性。

C66-LIF 相邻 checkpoint 交叉检查中，g=0 同样使 own CE 升高（main 6.479→6.729、skip32 6.406→6.749）；skip32 排名 18.44→15.75、Δ≈+0.00085 有弱改善，但 main top1=0、Δ mean≈−0.00223，未形成跨窗口/跨 checkpoint 的稳定配对收益。故不训练 q=0、不扫 g、不新增 q 门控；只否定“移除 q 捷径会立即释放正确配对”的直接解释。两个 checkpoint 都已在 C66 适配器存在时训练，不能外推为纯 C49/C60 基线或从头 q=0 的结论；小候选、单 seed 和 other 非硬负例边界不变。无新增生产公式或 Lean 命题，CPU 测试只验证干预恒等式、mask、适配器后 q 捕获和 hook 清理。详见 [C68 报告](../experiments/2026-12-08_c68-reader-q-skip/README.md)。

<a id="sec-2.2.16-c69"></a>
**C69. 候选 CE 的 decoder bf16/fp32 精度审计（只读；测量边界）。** `--decoder-fp32` 只把文本 decoder 权重/输入转 fp32，编码器/reader 仍为 bf16。C66-GELU/LIF、g=1/0、两窗口的同候选比较中，候选 CE 平均绝对变化约 \(0.002\)–\(0.007\) nats；all-mask 每行 own rank 平均绝对变化约 \(1.1\)–\(6.1\) 名，约 \(4\%\)–\(25\%\) 的非并列候选对改变次序，16 个 arm/g/window/query 组中 5 组 top1 总数变化（通常 1 个样本）。组级 own CE 与较大效应大多保留，但小候选 top1、平均 rank 和 \(10^{-4}\)–\(10^{-3}\) nats 的 other−own 不是数值稳健的机制证据。此前 1024 个 row–mode 观察只有 29 个精确相邻并列，top1–top2 间隔中位数≈0.00132，故问题不是普遍精确平局，而是微小间隔下的重排敏感。该审计不覆盖全模型 fp32、SDPA/batch kernel、数据顺序或训练随机性，也不宣布所有历史排名无效；依赖小幅 rank/top1 的历史正向结论应降级并要求跨窗口/协议或更大效应复核。详见 [C69 报告](../experiments/2026-12-08_c69-decoder-fp32/README.md)。

<a id="sec-2.2.16-c70"></a>
**C70. 目标内容 dropout 双视图 cross-prediction（DEV；已接入，默认 `legacy`；`ctx/alternate` 100 步均未通过配对验收）。**

**问题与非目标。** C68 表明直接删除 reader 的加性 q 残差会损害 CE，不能把“query 捷径太强”简单等同于“应清空 query”。C70 检验一个更窄的训练视图问题：在跨模态 target-query prediction 中，目标模态的**可见上下文**是否让模型只完成本模态内的补全，而另一模态 source 没有被用于相同目标位置。方案保留 reader 的 q 残差、位置和 QK/V 通路，只在目标侧随机上下文 `ctx` 与“全部有效内容为 mask”的 `drop` 之间确定性选择；不删除 source、不使用 other sample 负例、不构造 pooled joint center，也不引入 SIGReg 或新的谱权重。它不承诺正确配对、样本可辨识、反塌缩、收敛或推理收益。

**1. 符号与两次独立文本掩码。** 对 microbatch \(b\)，图像有效位置 \(V_I\) 为全部 patch（当前实现不裁剪图像有效位），文本有效位置为 \(V_T=\{j:t_j\ne pad\}\)。自重建/普通 CE 使用第一次掩码 \(\tilde T^{(1)}=\operatorname{maskText}(T;\rho_1)\)，cross-prediction 使用另一次掩码 \(\tilde T^{(2)}=\operatorname{maskText}(T;\rho_2)\)。C70 必须定义

\[
Y_I=M^{cm},\qquad
Y_T=V_T\cap\{j:t_j\ne \tilde T^{(2)}_j\}.
\tag{C70.1}
\]

\(Y_T\) 不是第一次掩码产生的 `replaced_txt`，也不是全部 \(V_T\)。当前源码中两次 `mask_text` 独立抽样，实现时必须新增 `cm_replaced_txt`；误用第一次掩码会使分母与“本 query 已遮蔽位置”不一致。随机替换恰好选中但新 token 等于原 id 的概率在当前 mask_id≠原 token 时才计为 replaced；实现以实际 `txt != cm_txt_masked` 为准，而不是以 RNG 的选中布尔为准。

**2. 两种 query 与固定目标。** 图像目标方向的 source 是独立掩码后的文本 \(S_T=E_T^{ctx}(\tilde T^{(2)})\)，文本目标方向的 source 是独立掩码后的图像 \(S_I=E_I^{ctx}(I;M^{cm})\)。对 \(m\in\{I,T\}\)，令 \(q_m^{ctx}\) 为目标模态自身的上下文编码，\(q_m^{drop}\) 为同一输入在所有 \(V_m\) 位置替换为 `mask_id` 后的编码；pad 不替换，位置表/原生塔位置协议不变。两个视图都经 C49 正确 reader 路由和同一 predictor：

\[
R_m^{(v)}=\operatorname{Reader}_{m\leftarrow\neg m}
(q_m^{(v)},S_{\neg m};V_m,V_{\neg m}),\qquad
\hat Z_m^{(v)}=P(R_m^{(v)}),
\tag{C70.2}
\]

\[
\ell_m^{(v)}=
\begin{cases}
|Y_m|^{-1}\sum_{j\in Y_m}
[1-\cos(\hat z_{m,j}^{(v)},\operatorname{sg}(\bar z_{m,j}))],
& |Y_m|>0,\\
0,&|Y_m|=0.
\end{cases}
\tag{C70.3}
\]

同一方向的 ctx/drop 必须共用同一个 \(Y_m\)、同一 target \(\bar Z_m\)、同一 source 和同一 PAC/课程权重，只改变 query。空集合的零必须连接 reader/predictor 的输出（实现可用零乘求和），并单独记录 `valid=False/count=0`；不能把该零解释为预测完美或反塌缩健康。这里不使用全 batch 或跨 step 的均值。

**3. B=1/g=4 确定性调度。** 令 \(r\in\mathbb N_0\) 为跨 optimizer step 单调递增的全局 microbatch 序号，DDP 各 rank 使用同一 \(r\)：

\[
a_I(r)=\begin{cases}\mathrm{ctx},&r\bmod2=0\\\mathrm{drop},&r\bmod2=1\end{cases},
\qquad a_T(r)=\begin{cases}\mathrm{drop},&r\bmod2=0\\\mathrm{ctx},&r\bmod2=1.\end{cases}
\tag{C70.4}
\]

每个 microbatch 两个方向都计算，不跳过任一模态。连续四个 \(r\) 中，每个方向各两次 ctx、两次 drop；严格 \(B=1,g=1\) 时，单个 optimizer step 只有一个模式，连续两个 step 才各一次。resume 必须恢复全局 `global_micro_step`；若只保存 `step` 与 `grad_accum`，必须证明 \(r=(step-1)g+k\) 的旧假设在可变累积、跳步和 DDP 下仍成立，否则新增显式状态。窗口清空的是 M̄，不是该调度计数。

**4. 梯度累积的准确口径。** 当前训练对 \(g\) 个 microbatch 的损失等权平均：

\[
L_{\rm window}=\frac1g\sum_{k=0}^{g-1}
\left(w_I\ell_{I,k}^{a_I(r_k)}+w_T\ell_{T,k}^{a_T(r_k)}\right),
\tag{C70.5}
\]

再乘既有课程/PAC 因子与配置权重；这里为聚焦视图，把逐块权重记为 \(w_{m,k}\) 也可，但实现不得在 C70 中悄悄改变它。对 \(g=4\)，若同一方向两次 ctx/drop 的块权重相同，则该方向的四项和可写成

\[
\frac{w_m}{4}\left[
\sum_{k\in\mathcal C_m}\ell_{m,k}^{ctx}
+\sum_{k\in\mathcal D_m}\ell_{m,k}^{drop}
\right],\qquad |\mathcal C_m|=|\mathcal D_m|=2.
\tag{C70.6}
\]

**不能**把它写成“同一样本的 \(\frac12(\ell^{ctx}(b)+\ell^{drop}(b))\) 再跨两块平均”：不同 \(k\) 的图像、文本、随机 mask、source 和目标通常不同。C70 的平衡是**调度次数与 microbatch 等权贡献**的平衡，不是逐样本两种视图的配对恒等式，也不保证两种模式的有效目标 token 数、梯度范数或优化器更新量相同。若未来改为按 \(|Y_{m,k}|\) 全局 token 加权，必须另行推导并修改梯度累积/DDP 口径。

**5. 无直接答案泄漏的有限前提。** 对文本 ctx，若 \(j\in Y_T\)，则 \(t_j\ne\tilde T^{(2)}_j\)，且 `mask_text` 只把选中位置写成 `mask_id`，故 \(\tilde T^{(2)}_j=mask\_id\)。因此该位置的原始 token id 不作为 query 输入。对文本 drop，构造上所有 \(j\in V_T\) 都为 mask，故同一结论成立。对图像，\(j\in Y_I=M^{cm}\) 时该 patch 被替换为图像 mask token，drop 则全部 patch 被替换。上述只覆盖**目标位置的直接输入答案**；不排除其他可见文本、位置、同句相关性、原生塔 pad 信息、source 或 decoder 先验间接泄露答案，也不是完整计算图无泄漏证明。target/teacher 干净前向与 query 分支必须保持分离。

**6. 小 batch、M̄、成本与三档。** C70 不改变干净 `img_tokens/txt_tokens` 的 M̄ 观测，不引入样本离散度统计；因此 B=1/g=1 时谱项仍按现有 \(n<2\) 契约旁路，不能把 C70 的空目标零或 cross-pred 下降当成反塌缩证据。它也不要求负样本或增大 B。drop query 在现有 CE 全 mask 分支已经计算，可复用；控制/处理若同时计算两种 query 以隔离“选择”变量，则会增加 reader/predictor 与激活成本，必须在实验记录中明确。图像全 mask query 与文本全 mask query 的复用不得误把 source 一并 mask。tiny/small 用 CPU 验证布尔集合、调度、空调用和 B=1 更新/恢复；0.3B–7B 沿用同一 reader/predictor 与 SDPA、bf16/AMP、梯度检查点，不新增参数或 GPU-only kernel。真实 step time/显存以远程单卡实测为准，不宣称零开销。

**7. 替代构造与否决条件。** 直接 source-modality dropout 会在 `source_valid` 全空时触发当前 reader 的整行零输出，需要回退到模态自身 JEPA 并重新定义 active 方向归一化，故不混入 C70。AV-JEPA 式 pooled joint center 另涉及集合瓶颈，也不在本项。第一轮只比较 **p=0 全 ctx 控制**与式 (C70.4) 的 alt；两者使用相同 \(Y_m\) 定义和相同两次独立 mask。若 alt 只降低 drop 模式训练 loss/own CE，而 CE32 两窗口、source16 与 pooled 没有一致的配对改善，不转默认；若目标集合实现错误、resume 调度不一致或 B=1/g=1 空目标被记为健康，则停止实现并修复。任何 SIGReg/新谱势是独立后续项，不得借 C70 夹带。

**8. Lean 门禁范围。** 新增 `ModalDropoutViews.lean` 只证明：目标位是 valid 子集；实际 replaced 位在 `mask_text` 写入 `mask_id` 的前提下 query 原 id 不可见；全内容视图覆盖任意 valid 目标；空集合计数/均值为零；全局奇偶调度在连续 2/4 个序号中的计数；`g=4` 两视图各两次以及窗口等权求和的分组恒等式。**不**形式化真实 RNG、PyTorch/HF kernel、完整编码器、两次掩码的独立性、DDP 通信、优化器 resume、参数梯度非零、跨模态对应、反塌缩或训练收益。

**9. 实现状态与恢复口径。** `cross_pred_query_mode` 默认 `legacy`；`ctx/alternate` 使用式 (C70.1) 的目标集合，`alternate` 另按式 (C70.4) 选择 query。训练循环从 `r=0` 开始，在第 \(s\) 个 optimizer step 的第 \(k\) 个 microbatch 传入 `next_micro_step+k`，step 完成后增加实际 `grad_accum`；周期、最终及 flow 阶段保存都写入 `global_micro_step`。新 checkpoint 的该字段为实际计数；旧 `legacy` checkpoint 缺字段时仍允许由 `start_step*grad_accum` 初始化，旧 `ctx/alternate` checkpoint 缺字段则拒绝恢复。resume 默认沿用 checkpoint 的 query mode，显式 CLI `--cross-pred-query-mode` 可覆盖该无权重形状的实验开关；从旧 `legacy` checkpoint 切到 `ctx/alternate` 时，因为没有实际历史计数，当前入口会拒绝恢复；这类对照必须从新运行开始，不能把 `step*g` 当作已验证的旧调度相位，当前也不提供任意相位覆盖参数。`cross_pred_target_tokens_{i,t}` 记录目标位数，`cross_pred_target_valid_{i,t}` 在单 microbatch 内记录是否非空（梯度累积日志平均后为非空块比例）；它们不是跨模态配对或健康证据。已通过 CPU 前向/反向、B=1/g=1、g=4 更新与保存恢复回归；C76 已完成远程 0.3B、B=1/g=4 的 ctx/alternate 各 100 步及固定探针，跨窗口 CE/source/pooled 未通过预注册验收，故不转默认、不扫调度或延长，详见 [C76 报告](../experiments/2026-12-08_c76-c70-modality-dropout/README.md)。

<a id="sec-2.2.16-c71"></a>
**C71. Flickr train-fit、原生教师协议与谱秩亏边界（只读诊断 + 有限 Lean；不改默认）。** C66-GELU step100 在 Flickr-only train 流（seed42、shuffle10000、augment=False）的 32 候选 all-mask/decoder-fp32 CE：main/skip32 top1 均 0/32、rank≈16.34、other−own≈+0.00039/+0.00015、own CE≈5.66；eval own CE≈6.36–6.44。该流上 no-mask 固定末位原生教师 train top1=31–32/32、own−other≈+0.18~0.19，masked-valid 仅 4–6/32、Δ≈+0.016~0.021；eval no-mask=32/32。故同一数据流存在强原生读出信号，学生 train-distribution CE 仍未建立正确源排序；但 train 探针未复现训练翻转/mask，不是逐样本记忆测试，no-mask 教师也不是 pad 不变或可直接蒸馏的保证。详见 [C71 报告](../experiments/2026-12-08_c71-train-fit/README.md)（远程产物前缀 `c70_*`；C70 已由并行 dropout 候选使用）。

谱边界：对至多 \(r\) 个支撑方向的非负谱，\(T=\sum_i\lambda_i\)、\(S=\sum_i\lambda_i^2\)，Cauchy 给 \(T^2\le rS\)。一般有 \(L_{\rm gauss}\ge1-r/d\)；若 additionally \(T\ge d\)，则 \(L_{\rm gauss}\ge d/r-1\)。`FiniteSampleGeometry.lean` 的两个新定理覆盖有限实数和与支撑集；不覆盖真实特征值计数、eigh 反向、当前参数梯度或训练收敛。当前文本日志的前缀均值 \(e=T/d\ll1\)，不满足 \(T\ge d\)，所以不能把该静态不相容零集下界误写成“当前 gauss 与 escape 梯度方向冲突”或“必须 rank-adaptive”。最终窗口 N/T/PR 仍需最后一块后单独查询，不能由前缀均值精确重算。

<a id="sec-2.2.16-c72"></a>
**C72. B=1 双向跨模态梯度分诊（只读；AGD_NOT_PRIORITIZED）。** C66-GELU step100 的 4 个 held-out B=1 microbatch，对 I2T=`cross_pred_t+cross_txt` 与 T2I=`cross_pred_i+cross_img` 分别 autograd 求导，按 C49 路由、C50 门控和 cp/cross 权重合成；四项标量与 `parts` 对账差为 0，M̄ window 快照在 finally 逐项恢复且 4/4 bit-equal，不提交 EMA、不更新参数或写 ckpt。共享 core direction cos≈−0.0264/−0.0053/+0.0095/+0.0791，负余弦 2/4；I2T/T2I 范数比≈9.45/9.41/6.54/3.41，>10× 失衡 0/4。按至少 3/4 负余弦或失衡的预注册规则为 `AGD_NOT_PRIORITIZED`。这**不证明**无优化冲突、Adam 更新协同、收敛或语义对齐：只测 step100 的 4 个 eval 样本和脚本定义的参数组，I2T 文本 CE 与 T2I 图像 MSE 量纲不同，范数比不是调权依据；其他 step、train 域、局部组和实际更新仍未覆盖。详见 [C72 报告](../experiments/2026-12-08_c72-direction-grad/README.md)。

<a id="sec-2.2.16-c73"></a>
**C73. 谱势/escape/higher 的 B=1 分组梯度审计（只读；非 Adam 归因）。** C66-GELU step100、4 个 held-out B=1 微批，对已加权 `token_spectral/escape_loss/align_higher` 与 recon/cross/jepa/cross_pred 分别 autograd。`adapt_gate_enabled=False`，PAC gate≈0.5；全可训练平均梯度范数≈0.865/0.462/0.589，低于 recon≈1.909、cross≈1.477，但高于或接近 jepa/cross_pred≈0.28–0.29。去重参数组的 text head 均值≈0.099/0.063/0.035，与 recon≈0.148、cross≈0.137、jepa≈0.049 同量级；image head≈0.701/0.371/0.475，shared core≈0.496/0.269/0.346。故不能说谱项零梯度或被门控关闭。

方向上，text head 的 spectral↔recon cos 在 3/4 样本为负（−0.421/−0.571/+0.057/−0.321），spectral↔cross 为 −0.183/−0.099/+0.249/−0.168；escape↔recon 为 +0.330/+0.501/+0.073/+0.351，higher↔recon 为 +0.352/+0.529/−0.127/+0.292；shared-core 上 spectral↔recon 仅 −0.132/−0.090/+0.025/−0.079。因此“谱势一致对抗重建”或“三项反塌缩损失方向相同”均过强；准确说法是 spectral 与文本重建在部分 text-head 上有中等负分量，跨样本不稳定，shared-core 较弱。图像/文本 head 范数差不能直接作为文本调权依据：有效行数、Jacobian、共享 trunk、decoder 和参数结构均不同。只测 step100/4 个 eval 微批，不含 AdamW 8-bit、裁剪、累积、早期训练或更新后几何；不推出调权、归一化、收敛、反塌缩或配对收益。任何按模态/行数重归一化或权重改动仍须先给数学增量与 Lean 边界。详见 [C73 报告](../experiments/2026-12-08_c73-spectral-gradient/README.md)。

<a id="sec-2.2.16-c74"></a>
**C74. 学生逐层→强 native no-mask 教师的线性可读性（只读；λ=10 固定；不新增蒸馏目标）。** C66-GELU step100，Flickr train128 拟合、eval skip0/32 各 32，比较 native hidden/proj/frontend/head/final Z 的 mean/valid-last/physical-last。教师为固定长度、`attention_mask=None` 的原生 pooler；学生为正常 masked-valid clean 前向。所有层均可拟合 train128（native/frontend \(R^2≈0.97\)），但 held-out \(R^2\) 多为负：proj/Z mean 约 +0.04/+0.01 至 −0.04，native/frontend/head 约 −0.12～−0.47。教师余弦检索却保留部分样本排序：native mean row/column top1≈0.281/0.469、rank≈7.2–7.7；proj≈0.09–0.19/0.44–0.53；frontend 两窗口 row≈0.16–0.28、column≈0.28；Z 仅 row≈0.03–0.06、column≈0.16–0.28、rank≈12。置换 train 特征行使 native row top1 降至 0–0.06，说明并非只有均值；但 \(R^2\)、cos、top1 是不同量，负 \(R^2\) 不等于零信息，高 cos/train-fit 也不等于泛化或配对。

长度条件均值仅 3–9% top1、own−other≈0.020–0.026；长度残差化后 native/Z 排序大体保留。last-token one-hot 接近随机。打乱全部非 pad 位置后 native/frontend/proj 主要排序基本保留，提示词袋/共同模板而非句法/精确短语；该控制也破坏 special/位置布局，不能区分词频、模板和内容集合。仅一个 ckpt、小样本、线性 ridge，不排除非线性/token 级信息，不证明互信息、可训练性、双向对齐或语义 grounding。不再重复普通 pooled 教师 ridge/蒸馏；任何新接口/损失须先明确样本特异内容、双向评价、B=1 统计与 Lean 边界。详见 [C74 报告](../experiments/2026-12-08_c74-native-layer-readout/README.md)。

<a id="sec-2.2.16-c75"></a>
**C75. 跨模态 prediction 的 masked-L1（DEV；已实现、默认 `cosine`；J1a/J1b 100 步均未通过配对验收，不转默认）。**

**问题与非目标。** P0/C72 在 step100 的 4 个 B=1 eval 微批上没有达到方向级 AGD 门槛，但 I2T 内部 `cp_t` 与文本 CE 在部分文本头/窗口呈弱负余弦。C75 只检验一个较小的目标函数假设：把 cross-prediction 的逐位置 cosine 距离换成有明确有效目标集合和坐标归一化的 L1，是否能在不损害谱/能量健康的前提下改善跨模态配对。它不引入 negative pair、pooled 头、码本、量化、队列、新谱项或 MoE，不证明样本级语义对应、跨模态互信息、优化收敛、反塌缩或检索泛化，也不宣称已经复现 MJEPA。MJEPA 的单编码器、同模态+跨模态统一目标和 mask/predictor 接口与本仓库当前双前端、reader、 decoder 及独立 mask 并不等价；J2 必须另过数学与 Lean 门禁。

**1. 空间、对象与两份不能混用的目标集合。** 对 rank-local microbatch \(b\)（首选 \(B=1\)），把图像 patch 与文本位置分别展平为有限位置集 \(P_I,P_T\)，坐标维为 \(d\)。\(V_I\) 是图像有效位置（当前通常为全部 patch），\(V_T=\{j:t_j\ne pad\}\)。第二次 cross-prediction mask 产生 \(\tilde I^{cm}\)、\(\tilde T^{cm}\)；source 与目标 query 的上下文仍按 C49/C70 分开，干净 target 为 stop-gradient 的 \(\bar Z_m=\operatorname{sg}(E_{\xi_m}(x_m))\)，预测为 \(\hat Z_m=P_\phi(R_m)\)，其中图像目标走 `img_from_txt`，文本目标走 `txt_from_img`。

必须显式区分：

\[
Y_m^{\rm all}=V_m,
\qquad
Y_I^{\rm hit}=V_I\cap M_I^{cm},
\qquad
Y_T^{\rm hit}=V_T\cap\{j:t_j\ne\tilde T_j^{cm}\}.
\tag{C75.1}
\]

`Y_T^hit` 以实际 `txt != cm_txt_masked` 为准，不是第一次主 mask 的 `replaced_txt`，也不是全部 \(V_T\)。当前默认 `cross_pred_query_mode=legacy` 使用 \(Y^{\rm all}\)；C70 的 `ctx/alternate` 使用 \(Y^{\rm hit}\)。query 是否全 mask 是另一个正交变量，不得借 L1 开关悄悄改变。

由此有两个不同实验问题：

- **J1a（距离单变量）**：固定 legacy query/source、第二次独立 cm mask 和 \(Y^{\rm all}\)，只把 cosine 换成 L1。它检验“L1 距离”本身；名称中的 masked 仅指既有 valid 目标 mask。
- **J1b（literal masked-target 组合包）**：固定 C70-ctx query/source 与 \(Y^{\rm hit}\)，使用 L1。它检验“实际 cm mask 位 + L1”的组合；相对 C49 的差异同时包含目标集合从 \(Y^{\rm all}\) 缩到 \(Y^{\rm hit}\)，不能把全部变化归因于距离函数。

若第一轮预算只允许一个新训练臂，必须预先声明检验的是 J1a 还是 J1b，并用同集合 cosine 基线解释结果；若要识别 L1 的单独因果效应，至少需要同 \(Y\)、同 query/source 的 cosine 对照。不得在一个布尔开关中同时切换距离和 \(Y\) 后仍声称只改距离。

**2. 坐标归一化与空集合。** 对 \(p=(b,\ell)\in P_m\)、坐标 \(j\in\{1,\dots,d\}\)，令 \(r_{p,j}=\hat z_{p,j}-\bar z_{p,j}\)。定义每个目标 token 的平均绝对误差与 microbatch 目标均值：

\[
\ell_p^{L1}=\frac1d\sum_{j=1}^d|r_{p,j}|,
\qquad
n_m=|Y_m|,
\qquad
\mathcal L_{m}^{L1}=
\begin{cases}
\displaystyle\frac1{n_m}\sum_{p\in Y_m}\ell_p^{L1}
=\displaystyle\frac1{n_md}\sum_{p\in Y_m}\sum_{j=1}^d|r_{p,j}|,
&n_m>0,\\[1.2ex]
0,&n_m=0.
\end{cases}
\tag{C75.2}
\]

这是 **token 等权、坐标平均**，不是逐坐标总和，也不是按序列先平均后再对 batch 等权。\(B>1\) 时同一 microbatch 内所有目标 token 合并计数；B=1 时无歧义。选择除以 \(d\) 是为了避免把隐藏维扩大误当成损失/权重增强；若改用 \(\sum_j|r_{p,j}|\) 或均方 L2，必须重新标定并单独推导，不能沿用本式的尺度说明。空集合的零必须连接预测计算图（例如通过 `pred.sum()*0` 与安全分母的 `where`），并记录 `target_count=0/valid=False`；该零只表示本 microbatch 无监督目标，不表示预测完美、配对正确或反塌缩健康。

**3. 基本几何与尺度边界。** L1 非负，且在非空 \(Y\) 上为零当且仅当每个被计入的残差坐标均为零。非零向量上的 cosine 距离为零只要求两向量同向，允许正的模长差异；因此 L1 增加逐坐标幅度约束，二者不是等价重写，也不存在固定的大小或单调关系。对任意有限残差向量，Cauchy–Schwarz 给出

\[
\left(\sum_{j=1}^d|r_j|\right)^2
\le d\sum_{j=1}^dr_j^2,
\qquad
\frac1d\|r\|_1\le \frac1{\sqrt d}\|r\|_2.
\tag{C75.3}
\]

这只是同一向量不同范数的有限比较，不给出 L1 与 `1-cos` 之间的常数换算，也不说明哪个更适合语义对应。特别地，L1 可能压低共同模长/能量；它对谱能量和 dead 的影响必须实测，不能因为“不是谱损失”就假定反塌缩中性。

**4. 梯度可达性与零点。** 当 \(n_m>0\) 且 \(r_{p,j}\ne0\) 时，在目标 stop-gradient、其他位置/坐标不参与分子的前提下，

\[
\frac{\partial\mathcal L_m^{L1}}{\partial\hat z_{p,j}}
=\frac{\operatorname{sgn}(r_{p,j})}{n_md},
\qquad
\frac{\partial|\,r\,|}{\partial r}=\operatorname{sgn}(r)\quad(r\ne0).
\tag{C75.4}
\]

因此只要至少一个 active 残差坐标非零，预测张量上就有非零直接梯度；但这不等于 reader、predictor、encoder 或 shared-core 的参数梯度非零，也不排除跨位置/模态/参数组的抵消、全局裁剪与 Adam 状态改变最终更新。所有 active 残差均为零时，经典导数不存在；不能声称式 (C75.4) 在 \(r=0\) 仍成立。PyTorch 对 `abs` 零点实际返回的次梯度/零梯度行为由实现版本决定，必须用固定输入测试记录，不把该行为写成 Lean 可微定理。精确拟合点的零直接梯度是损失到达零点的正常性质，不是“表示坍塌已被证明”。

若后续为避开零点而启用平滑候选

\[
h_\epsilon(r)=\sqrt{r^2+\epsilon^2},\qquad \epsilon>0,
\tag{C75.5}
\]

则 \(h_\epsilon\) 处处可微且 \(h'_\epsilon(r)=r/\sqrt{r^2+\epsilon^2}\)，并有

\[
|r|\le h_\epsilon(r)\le |r|+\epsilon.
\tag{C75.6}
\]

式 (C75.6) 给出统一加性误差界，且 \(\epsilon\to0\) 时收敛到 \(|r|\)；但它是另一个损失，会改变零点附近梯度和损失数值，不能与精确 L1 混称，也不应在同一轮无预注册地扫描 \(\epsilon\)。Huber/smooth-L1 在大残差区为线性、零点附近为二次，同样引入额外阈值 \(\beta\)；MSE 则对大残差施加平方权重。首轮优先保持无额外阈值的精确 L1，不同时改权重、mask ratio、PAC、CE 或谱项。

**5. 小 batch、累积、DDP 与 resume。** 式 (C75.2) 不依赖 \(n\ge2\)、协方差、负样本或跨 step 队列，因此严格 \(B=1,g=1\) 也有定义；这只说明目标可计算，不证明训练稳定。默认 \(g=4\) 时，训练仍对各 microbatch 的方向损失等权平均：

\[
\mathcal L_{\rm window}
=\frac1g\sum_{k=0}^{g-1}
\left(w_{I,k}\mathcal L_{I,k}^{L1}
+w_{T,k}\mathcal L_{T,k}^{L1}\right),
\tag{C75.7}
\]

其中 \(w_{m,k}\) 是既有 `cross_mask_weight`、PAC/课程门控，不由 C75 改变。每个 microbatch 内按 \(n_{m,k}\) 归一化，**跨 microbatch 不再按 token 数加权**；只有各块 \(n_{m,k}\) 相等时，式 (C75.7) 才等于全窗口 token 加权均值，否则应使用 `MaskedJepaLoss` 的 count-weighted 恒等式解释差异。DDP 沿用 rank-local microbatch 均值和既有梯度归约，不跨 rank 合并 \(n_m\)，也不乘 `world_size` 伪造全局 token 均值。L1 本身没有新持久状态，resume 不需要保存统计量；若同时使用 C70 alternate，则 `global_micro_step` 的保存/恢复仍是 C70 的独立前提。M̄ 的干净目标观测、window reset、EMA/calib 和 checkpoint schema 均不因距离改变。

**6. 连续性、三档代价与 GPU 路径。** L1 只作用于连续 \(\hat Z\) 与 stop-gradient 连续 target，不引入码本、argmax、量化或离散潜变量，不改变训练/推理解耦。相对 cosine，同为 \(O(BL_md)\) 的逐坐标计算和目标归约，不新增 \(d\times d\)、\(L^2\) 或跨样本矩阵，也不增加编码器/reader 调用与可训练参数。反向需保留残差/符号或等价中间量，损失部分的激活与计算仍为 \(O(BL_md)\)；相对完整前端、reader 和大词表 decoder 的实际增量必须由 step time/峰值显存实测，不能宣称严格零开销。tiny/small 在 CPU 覆盖 mask、空集、数值梯度和 B=1 更新；0.3B–7B 与大规模档共用同一实现和配置，GPU 继续走现有 SDPA、bf16/AMP、梯度裁剪与 checkpoint 路径。B=1/g=4 的峰值仍由单个样本 microbatch 决定；显式 B>1 时按实际 \(BL_md\) 核算，不得仍引用 B=1 显存。

**7. 实现前测试与实验否决条件。** Lean 通过后才允许修改生产损失。实现须默认关闭并保持旧 cosine 路径逐位不变；配置/CLI/ckpt 缺省恢复、\(Y^{\rm all}\) 与 \(Y^{\rm hit}\) 的选择、非目标位置不影响分子、空集合精确零且连通、坐标分母 \(d\) 与 token 分母 \(n\)、target detach、贡献对账、日志 target count、B=1/g=1 空目标旁路以及 B=1/g=4 前向/反向/更新/保存恢复均需回归。真实数据先做短预检，再决定是否启动 100 步单卡实验；不扩大 B，不以增大累积掩盖不稳定。

验收必须使用固定 held-out 探针并同时报告：CE32 两窗口的 context/all-mask 与 valid/no-valid 结果、source16 的 own/other/zero 反事实、pooled 检索，以及图像/文本的 rank99/PR/std/dead；C69 已表明微小 top1/rank/ΔCE 会受 decoder fp32 影响，不能把一两个候选或 \(10^{-4}\)–\(10^{-3}\) nats 的变化当作机制证据。只有跨窗口/协议出现一致的配对改善，且没有新的持续低秩、死亡或能量恶化，才可考虑转默认。若仅训练 L1/cross_pred 数值下降，而 held-out 配对无稳定改善或反塌缩共同验收失败，则不转默认、不扫损失权重/mask ratio/\(\epsilon\)、不延长训练；平滑 L1、Huber、MSE 或 J2 都是需要重新推导和 Lean 的独立提案。

**8. J2 的前置设计，不在 C75 内自动授权。** J2 若把同一 L1 扩展到同模态 JEPA，必须先决定：同模态与跨模态是否共用第一次/第二次 mask、\(Y^{\rm all}\) 还是 \(Y^{\rm hit}\)、target-query 可见上下文、source 角色、predictor 是否共享以及 MJEPA 式 mask-token/位置信息如何注入。当前同模态 JEPA 使用第一份主 mask 上下文但在全部 valid 位置计算，cross-pred 使用独立第二次 cm mask 和另一模态 source；直接把两者的 `1-cos` 都替换为 L1 只能称“统一损失形式”，不能称“统一 masked prediction”。J2 还需重新核对总损失权重、空集、梯度累积和两模态 PAC 门控，不得借“统一”同时改变这些口径。

**9. Lean 门禁范围与结果。** `MaskedL1Prediction.lean` 复用 `MaskedJepaLoss` 的 active/count/maskedMean；`maskedL1_nonneg`、`maskedL1_zero_iff`、`maskedL1_congr_on_active`、`maskedL1_empty_zero`、`maskedL1_scale`、`maskedL1_triangle` 覆盖非负、零集、非目标位置无关、空集、数乘与三角不等式；`tokenL1_le_sqrt_mean_sq` 对应式 (C75.3)；`abs_hasDerivAt_of_ne_zero`、`abs_zero_not_differentiable`、`tokenL1_hasDerivAt_coord` 对应式 (C75.4) 的坐标部分（位置均值的 \(1/n\) 由 `maskedMean` 保持）；`smoothAbs_hasDerivAt`、`smoothAbs_ge_abs`、`smoothAbs_le_abs_add_eps` 对应式 (C75.5)–(C75.6)；`microbatchAverage_linear`、`g4_window_eq_sum_four` 覆盖式 (C75.7) 的等权线性。单文件 `lake env lean` 与全量 `lake build` 均已通过（2026-12-08，18470 jobs），无 `sorry/admit/axiom` 占位。它不形式化真实 PyTorch 零点行为、bf16/fp32 kernel、完整编码器/Jacobian、DDP 通信、优化器/resume、语义对应、反塌缩或训练收益；通过 Lean 只表示可以进入实现回归，不表示实验已经有效。

**J1a 实现与 100 步结果（2026-12-08，未通过）。** `cross_pred_loss=cosine|l1` 默认 cosine；`masked_l1_loss` 与既有 `cosine_loss` 共用同一 `cm_target_valid_*`，同模态 JEPA 不切换。旧 ckpt 缺字段恢复 cosine；CPU 数值/空集/非零梯度/当前 PyTorch 零点行为、仅 cross-pred 分派、B=1/g=1、g=4 实际更新和 ckpt 恢复均通过。真实数据采用 C49 同配方的独立新 run（Flickr-only、0.3B、B=1/g=4、seed42、NP/residual=0.05），不是同初始化/同 RNG 的严格单变量对照。step100 total≈6.880，L1 image/text≈0.378/0.240、grad≈2.18；中位≈4.844 s/step、峰值≈5.99 GB，与 C49 基本相同。held-out online image/text rank99=161/62、PR≈37.31/7.29、dead=0；pooled i2t/t2i=1/32、1/32。CE32 top1≤2/32：main valid context/all-mask Δ≈+0.000177/+0.000257，但 skip32 valid≈−0.000500/−0.000428；main no-valid context≈−0.001056，skip32 no-valid context/all-mask≈−0.000493/−0.000762。source16 valid other−own≈+0.001303（12/16）、no-valid≈+0.000502（10/16），但没有跨窗口候选或 pooled 支持。cross-pred source shuffle−own image/text≈−0.000186/+0.000072，zero−own≈+0.00207/+0.01336，仍只支持一般源存在性。故不转默认、不扫权重/mask ratio/ε、不延长；J1b、平滑 L1/Huber/MSE、严格同 RNG 对照与 J2 都需要独立预注册和相应数学/Lean 边界。详见 [C77 实验报告（机制编号 C75，远程前缀 `c75_l1`）](../experiments/2026-12-08_c77-c75-j1a-cross-pred-l1/README.md)。

**J1b 严格同 RNG 双臂结果（C83，2026-12-08，未通过）。** 为分离目标集合与距离效应，C83 在同一 `ctx/Y_hit` 上比较 cosine 与 L1，B=1/g=4、100 步、seed42。两臂完整 state hash、400/400 microbatch 输入、全部 mask 与每块 RNG 状态共 2003 条记录逐事件一致，cfg 唯一差异为 `cross_pred_loss`。L1 不改变目标计数，step1/100 文本目标均值约 4.5/15.75；最终 online rank99 同为 160/60、dead=0、pooled top1≈1/32。但相同样本的 8/8 组 CE own 均值升高（paired Δ≈+0.055～+0.312 nats），7/8 组 other−own 均值下降，top1≤2/32；source16 valid paired Δmargin≈−0.00344、4/16 改善，no-valid≈−0.00083、5/16。故 J1b 不转默认、不扫参/延长。它不单独证明 `Y_hit` 本身有害，也不排除其他权重/平滑构造/J2；C83 与 J1a/C49 的历史差仍含目标集合变化。详见 [C79 报告](../experiments/2026-12-08_c83-c75-j1b-rng-paired-final/README.md)。

<a id="sec-2.2.16-c89"></a>
**C89. 全 other-span 遮蔽、同指异述/严格同义与新窗口身份复验（DEV；只读；上下文非劣未通过，身份增量未稳定复现）。** 为检验区域—短语信号是否独立于其他 span 的上下文角色，固定 C66-GELU/LIF step100、train64 ridge λ=10、val skip192/256（各32图，不与 C86 窗口重叠）。按 occurrence 保留 target，将首句中与其词区间不重叠的全部 other phrase spans 替换为 `[MASK]`；240个 target 均有独立 other，共924个。候选仍为同 broad/词数/首词/面积层的跨图人工 chain，支持107/109 query 每窗口。预注册非劣边界为 clean−mask 的 MRR≤0.02、top1≤3 pp，且合并 bootstrap CI 上界不超过边界、mask 后 identity−donor 为正且 MRR CI 下界>0。

结果：GELU/LIF 合并 clean−mask top1 为 +4.17/+2.31 pp，95% CI 上界 +9.36/+7.56 pp；MRR 为 +0.0345/+0.0278，上界 +0.0772/+0.0715，均未落入非劣边界。mask 后 MRR 仍约0.30–0.38，不能称信号完全消失，但也不能称上下文无关。mask 状态 identity−跨图 donor 的合并 top1/MRR：GELU −0.46 pp/−0.0038，LIF +0.46 pp/−0.0005，区间均跨0；skip192 点估计略正、skip256 为负，故身份保持条件未满足，C86 的小池身份增量未在这些新窗口/候选总体中复现。该干预不能分离句法语义、位置统计和 mask 分布偏移，因此也不能反向证明全部效应由 other-span 造成。

同义方面，同 chain、同词数的官方异述有73个 target/104个去重 pair，但保守严格同义仅10 pair，落入当前支持池的只有5 query；形式变化仅6+3 query/窗口，不能作稳定同义结论。跨图 donor 未独立标注非等价，不是确认性硬负例。元数据支撑显示 broad+词数+首词+面积层中152/240 target 有≥8候选、84有≥16、0有≥31；去面积后141有≥31。下一轮硬负例应在模型评分前冻结候选与 independent equivalent/non-equivalent/unknown 标签，优先 K=7/15，unknown 不作硬负例，并将 clean/mask 与同一硬负例池交叉；K=31 或去面积必须另经独立校准预注册。当前不实现区域—短语损失、不扫参、不扩大 B。详见 [C89 报告](../experiments/2026-12-08_c89-c87-context-invariance-synonym/README.md)；无新 Lean 或默认开关。

<a id="sec-2.2.16-c86"></a>
**C86. occurrence 修正、第二变体、第三窗口与 target/other 联合平衡（DEV；只读；小候选池 AB 信号在两 arm 有限复现，严格层与混杂边界仍在）。** C84 的 `chain_id→first/type` 元数据会被同句重复 chain 的后一 occurrence 覆盖；C86 改用 `(image,sentence,occurrence)`，探针保存 occurrence 字段，并以 C66-GELU/LIF step100、train64/294 phrase、λ=10、val skip0/64/128 重新采集。共有 LIF skip0/64 的113/133条 student/native 向量与 C84 逐位一致，故只修正分层和评价，不改变前向。两 arm 同 seed/配方、仅 Q 适配器不同，**不是独立 seed**；冻结 native 教师在两 arm 相同。

每图第一句前两个不同 chain 的成功 phrase 互为 target/other。主 AB 层为 target people/词数/首词/面积 + other people/词数/首词；候选限同层跨图 chain，主 null 从 query 自己的同层跨图池有放回抽 donor 并重算 ridge。AB 支持33/37/37条（GELU skip0/64/128）与33/37/37条（LIF，skip128另有23条无支持），合并107条/arm，平均约1.7–4.0候选。学生 identity−cross-donor 合并图像簇 bootstrap：GELU top1 **+18.69 pp [+7.21,+30.48]**、MRR **+0.1051 [+0.0477,+0.1651]**；LIF **+20.56 pp [+11.43,+30.19]**、**+0.1075 [+0.0616,+0.1558]**；两 arm 均3/3窗口 top1/MRR 点估计为正，达到预注册有限复现门槛，但 skip0 单窗口 CI 跨0。native 两 arm 均为 +29.91 pp/+0.1819，且教师相同，不能算作两次独立复现。

全 phrase target-exact 修正后支持89/113/90（skip0/64/128），合并292条；GELU top1/MRR +9.59 pp/+0.0708，LIF +7.19 pp/+0.0526，区间均为正。严格敏感性并非全部稳定：加入 other 面积后每 arm 仅62条，GELU/LIF top1 均+6.45 pp且 CI 跨0，MRR +0.0444/+0.0390也跨0；exact target+other 类型下 LIF top1 CI 跨0；仅 people×首词宽层 LIF 也跨0。主层同层 target/other 连续首词平均绝对差仍约0.18–0.95与0.54–1.24词，other log-area 差约1.45–1.60；未选中的后续 phrase、同义词、人数/姿态、未标注区域和硬负例均未控制。

故 C86 只支持“**同 seed 两变体、三窗口、小人工 chain 候选池、离散 target/other 平衡下的有限排序复现**”，不证明独立 seed、完整 localization、所有混杂消除、学生可学习性或训练收益。不实现区域—短语损失、不扫参/扩大 B/延长；下一步需真正独立 checkpoint、更大连续匹配支持集、更多硬负例。任何训练目标仍须先过数学、Lean、多正例/空集合和 B=1/g=4 门禁。详见 [C86 报告](../experiments/2026-12-08_c86-c85-balanced-region-rep/README.md)。本项无新 Lean 或生产损失。

<a id="sec-2.2.16-c88"></a>
**C88. 独立 seed43/new-init 复核（DEV；真实100步训练+三窗口只读评价；仅 AB 子总体有限复现，全 phrase 未一致通过）。** 除将 C66-LIF 的 seed42 改为43并重新初始化外，保持 0.3B、Flickr-only、B=1/g=4、100 步、schedule100、LIF T=4、NP=0.05 等配方；训练核心文件与 C66 提交 `4d79158` 哈希一致，region 探针使用 occurrence-correct 版本。未记录逐事件 RNG 配对，因此 seed、数据顺序、mask、初始化和轨迹变化是一个整体，不能作单变量归因。训练 loss/grad 全部有限，grad 中位/最大≈1.69/28.06，峰值 allocated 显存≈5.98 GB；step100 `global_micro_step=400`，M̄ window image/text `n=1024/81`。

沿用 C86 的 ridge、三窗口、AB 主层、跨图 donor、5个种子与图像簇 bootstrap。107条支持 AB query 上，identity−first donor 的合并 top1 **+11.21 pp [+4.00,+18.18]**、MRR **+0.0776 [+0.0370,+0.1198]**，且3/3窗口 top1/MRR 点估计为正，达到预注册单 arm 有限复现门槛；但 skip64/128 的 top1 单窗口 CI 下界为0。**全 phrase target-exact 的292条合并结果为 top1 +1.03 pp [−3.73,+5.45]、MRR +0.0234 [−0.0086,+0.0546]，target-people 宽层也跨0**，故不能称所有 phrase 身份信号或跨 seed 普遍复现。AB+other-area 小子集62条为强正，但该层在 C86 不稳且非独立确认；position-broad 不支持。

同一 ckpt 的 held-out pooled top1 仅1–2/32，image/text rank99≈161/59、dead=0。故 region-ridge AB 信号没有转化为 pooled 图文检索改善，也不证明反塌缩已带来语义对齐或训练收益。仍不实现区域损失、不扫参/扩大 B/延长；下一步优先更多独立 seed、扩大连续匹配支持与候选/硬负例。任何训练目标仍须先过数学、Lean、多正例/空集合与 B=1/g=4 门禁。详见 [C88 报告](../experiments/2026-12-08_c88-seed43-region/README.md)；本项无新 Lean 或生产损失。

<a id="sec-2.2.16-c92"></a>
**C92. occurrence/chain 区域目标 JEPA 与图像区域 mask（DEV；Lean 核心代数已过，默认0；100步未显示训练增量或跨窗口稳定收益）。** C86–C90 的评价只提供有限且跨 seed 不稳的排序证据，不把“完整身份对应已成立”作为前提。本项研究一个可证伪的最小训练构造：对 Flickr Entities 官方 train 首句的 phrase occurrence \(g=(b,o)\)，由 offset mapping 得文本位置 \(T_g\)，由 chain 得原图框并集映射的 patch 集合 \(R_g\)。同 chain 重复 occurrence 不覆盖 first/type；水平翻转时 \(g_x\mapsto G-1-g_x\)。每图最多8个有效 group，截断计数；无框、offset 不完整或截断的 phrase 跳过。

对每个 group，将本图所有参与 \(R_g\) 的 patch 取并集并强制 mask，得区域图像上下文 \(C^R_b\)；文本 source 只编码当前 phrase token（保留必要 special/pad 处理），不喂整句或其他 phrase。按 C49 路由，图像 query 来自 \(C^R_b\)，经 `img_from_txt` 读取短语 source，再由共享 predictor 得 \(P_g\)。目标为 stop-grad EMA 图像 \(Z^{tgt}_b\) 的区域均值：
\[
\bar z^t_{b,g}=\frac1{|R_g|}\sum_{i\in R_g}Z^{tgt}_{b,i},\qquad
\bar p_g=\frac1{|R_g|}\sum_{i\in R_g}P_{g,i},
\]
\[
\ell_g=1-\frac{\langle\bar p_g,\bar z^t_{b,g}\rangle}
{\max(\|\bar p_g\|_2\|\bar z^t_{b,g}\|_2,\epsilon)},\qquad
L_{C92}=\frac1{|Q|}\sum_{g\in Q}\ell_g.
\tag{C92.1}
\]
\(Q\) 是当前 microbatch 有效 group；每个 occurrence 等权，不按 phrase token、patch、chain 框数或图像数加权。空 \(R_g\) 不进入 Q；Q 为空时返回连接区域参数的精确零并记录 `valid=False`，不能把零解释为区域预测准确。不同 microbatch 的 group 数可不同，grad accumulation 仍按既有 microbatch 等权，不声称等于全 window phrase 数加权。DDP 保持 rank-local，不跨 rank 合并 group 或乘 world size；无新增 M̄、EMA、优化器或 resume 状态。

该构造不是多正例对比损失：不要求不同 chain 语义互斥，也不把未标注 patch 当负例。区域均值丢失 patch 内空间细节，且同一 chain 的多框/共指、嵌套 span、遮挡和错误标注仍会影响目标。强制 mask 只保证自身 region 不在图像 source 的可见 patch 中，不排除文本短语泄漏答案；这正是设计意图（文本给定 phrase），但也意味着损失衡量的是“短语→被遮区域预测”，不是从整句发现 phrase 对应。

**Lean 范围。** `RegionTargetJepa.lean` 已通过 `lake env lean`：`regionMean_empty_zero`、`regionMask_covers_nonempty_region`、`regionMean_congr_on_region`、`groupLoss_empty_zero`、`groupLoss_congr_on_valid`、microbatch/g4 等权代数。它不证明 Flickr 标注/offset/flip 正确、真实编码器无其他泄漏、cosine 零向量行为、reader/predictor 可达、参数梯度非零、DDP/resume、B=1 稳定、反塌缩、语义身份或训练收益。实现必须先用真实数据预检覆盖这些工程边界，再以 B=1/g=4、100步、固定权重0.1验证；C86 val 窗口不参与训练。若自身 region 未被 mask、source 错接整句、空 Q 产生 NaN/假健康、区域梯度为零或 held-out 无一致改善，则停止而不扫权重/扩大 B。详见 [C92 协议](../experiments/2026-12-08_c92-region-target-jepa/protocol.md)。

**实验结果（2026-12-08；不转默认；非严格 region 单变量）。** 真实 train 前32图审计为153 occurrences/129 groups/24 no-boxes。首次2步预检完成训练与保存后，在进程内评测处因 eval 复用三元组 region 流而 `ValueError: too many values to unpack`；正式百步 manifest 显式设置 `eval.include_region=false`，未触发该异常。收尾补充 `without_region_metadata()` 并在 manifest eval 装配处强制关闭 region，C92/probe 20项测试通过；该修复不改变百步训练数据。随后完成 C66-LIF step100 仅模型权重初始化的100步 B=1/g=4、seed42、w=0.1 单 run，optimizer/step/M̄ 重置，`global_micro_step=400`；未加权 region 核0.0640→0.0427（weight=0.1 的贡献约0.00641→0.00427），grad norm 中位1.589/最大2.502，无 NaN/OOM，峰值日志显存6.03 GB。

C86 skip0/64/128 的292条 target-exact 单臂 identity−cross-donor 合并 Δtop1=+4.79 pp [+0.66,+9.00]、ΔMRR=+0.0434 [+0.0156,+0.0710]；107条 AB 为 +20.56 pp [+11.00,+30.28]、+0.1002 [+0.0509,+0.1557]。C89 skip192/256 标准 clean 检索的197条 target-exact 为 +2.03 pp [−3.23,+6.70]/+0.0214 [−0.0085,+0.0493]，80条 AB 为 +3.75 pp [−5.00,+12.66]/+0.0255 [−0.0236,+0.0730]，均跨0；未运行也未声称 C89 的 all-other-mask 干预。

新增 C66-LIF skip192/256 同协议特征后，五窗口按相同 query UID、候选数和首次 donor 配对：489条 target-exact 的 C92−LIF identity Δtop1=−3.27 pp [−7.07,+0.21]、ΔMRR=−0.0189 [−0.0447,+0.0043]，且五个窗口 top1 点估计均为负；187条 AB broad 的 identity Δtop1=0 [−6.84,+6.42]、ΔMRR=+0.0023 [−0.0379,+0.0404]，identity−donor 变化 top1=−0.0160、MRR=−0.0043，均跨0。116条 other-area 小子集点估计多为正但 CI 跨0，且是历史敏感层，不能事后提升为确证。因此相对 C66-LIF 没有一致训练增量；单臂强正不能直接归给 region。

同时存在三组混淆：C92 将 C66 的文本 `token_center_anchor=0.1` 改为 `token_frontend_center_anchor=0.1`（img=0）；训练流从 C66 Flickr-only 改为 Flickr Entities 首句流；只加载权重并重置 optimizer/step/M̄。最终冻结前端/anchor 580个 tensor 逐位不变，但 text decoder/shared core/两个 reader/predictor 均更新，不能把 C92−LIF 全差异归因于 region。held-out pooled top1≤2/32，online image/text rank99=156/49、dead=0（LIF≈161/63）；CE32 top1=0–2/32、other−own 跨窗口/协议变号，source16 other−own 随 valid 改号而 zero-attn−own 两协议均正（13/16），后者只说明一般零源分布差异。裁决为“工程可训练、无 dead，但无明确一致的配对训练增量”；不否定其他数据/seed/权重，不扫 λ/层/phrase 数、不延长、不扩大 B。

**追加同配方 region=0 对照（非严格同 RNG）。** 同 Entities 流、同锚配置、同 C66-LIF 权重初始化与 optimizer/step/M̄ 重置、seed42、100步后，control0 五窗口单臂 donor 效应为正：489条 target-exact 合并 top1 +5.11 pp [+2.01,+8.23]、MRR +0.0394 [+0.0193,+0.0597]；187条 AB 为 +10.16 pp [+4.28,+15.98]、+0.0567 [+0.0216,+0.0907]。故初版“正效应主要来自初始化”并不完整，无 region 的继续训练也保留/增强了 donor 对比。直接同 query 配对 C92−control：target-exact identity top1 −1.02 pp、MRR −0.0031（CI跨0）；AB identity top1 +2.14 pp、contrast top1 +3.21 pp，但 MRR +0.0090/+0.0115 的 CI 跨0且逐窗口方向不一。control−LIF 的 target-exact/AB identity top1 也约−2.25/−2.14 pp、CI跨0。两臂 rank99≈156/49、dead=0；control 中位 step≈5.23 s，region=0.1≈6.17 s（约+18%，主机墙钟，非严格 kernel 消融）。因此只保留“AB小池 top1 有限正向、MRR不稳”，不转默认；该对照仍可能因数据顺序、mask、适配器与课程节奏分叉，不能宣称严格 region 单变量因果。详见 [C92 报告](../experiments/2026-12-08_c92-region-target-jepa/README.md)。

<a id="sec-2.2.16-c96"></a>
**C96. 文本 cross-CE 独立权重与 I2T/T2I 尺度审计（DEV；Lean/回归已过；100步尺度下降但配对未改善，不转默认）。** C95 对 C66-LIF step100 的16个 B=1 eval microbatch 做四分量 autograd：shared-core 的 `rec_t`（文本 cross-CE，未乘0.5/gate）梯度范数中位约1.015，`rec_i`（图像 cross-MSE，同样未乘0.5/gate）约0.0101，`cp_t/cp_i`（未乘 `cross_mask_weight`/gate，本次该权重为1）约0.109/0.0539；按旧 `cross_weight=0.5`，文本 CE 权重后范数量级约0.51而非1.015，不能直接把1.015与cp_t相除。合成后8/16的 I2T/T2I 范数比≥10、中位约10.5，方向余弦均值约−0.0014。文本 decoder 的 `rec_t` 全组范数更大（中位约5.36），但不能据此推断 Adam 实际更新被支配，也不能把 CE 与像素 MSE 的数值差直接解释为模态压迫。该观察只支持检验“降低文本 CE 相对尺度是否改善共享更新与配对”，不是调权最优解或收敛定理。

当前总组装为
\[
L_{\rm cross}=w_c\left(g_I R_I+g_T R_T\right),
\]
其中 \(R_I\) 是图像 target 的像素 MSE，\(R_T\) 是文本 target 的 CE，\(g_I,g_T\) 是只按目标模态施加一次的 PAC 门，`parts` 保存未加权的 \(R_I,R_T\)，实际贡献以 `loss_contrib_cross` 为准。C96 增加可空配置 \(w_T\)（`cross_txt_weight`），定义
\[
\boxed{L_{\rm C96}=w_c g_I R_I+w_T g_T R_T.}
\]
当 \(w_T=\varnothing\) 时取 \(w_T=w_c\)，逐字恢复旧公式；实验取 \(w_c=0.5,w_T=0.05\)，即文本项相对旧值乘 \(\rho=0.1\)，图像项不变。等价地 \(w_T=\rho w_c\) 时文本贡献为旧文本项的 \(\rho\) 倍。不能用只改 `parts["cross_txt"]` 的方式实现，因为日志核不是 total 权重；也不能同时降低 `recon_weight`，否则会改变文本自重建而非仅跨模态 CE。

**有限命题与边界。** `LossAttribution.crossPairSeparate_default` 证明缺省回退恒等，`crossPairSeparate_text_scaled` 证明 \(\rho\) 缩放只作用于文本标量项，`crossPairSeparate_nonneg` 只在权重、门和两项损失均非负时给出总项非负。它们不证明参数梯度按同一比例缩小：共享参数上的梯度是多项向量和，存在方向抵消、不同参数可达性与非线性编码器 Jacobian；Adam/Adafactor 的二阶矩、裁剪、参数组 lr、PAC/课程门和梯度累积会改变实际更新。也不证明 I2T/T2I 应相等、0.05 是最优权重、配对/检索/反塌缩或收敛改善。

**小 batch、状态与成本。** 不新增统计、前向、参数、RNG 或 checkpoint 状态；B=1/g=1、B=1/g=4、DDP 的 world-size 与 PAC 语义保持现状，仍按 microbatch 等权累积，resume 只恢复标量 cfg。空目标/空有效位的 CE 由既有精确零处理，不借缩放制造非零梯度。三档共用同一配置；额外成本仅为一次标量乘法，不改变显存/FLOPs 主项。

**替代构造与停止条件。** 同时降低图像权重会进一步削弱已经较小的 `rec_i`；提高图像权重到 CE 量级会放大像素 decoder 路径，并非更简单的对齐修复；直接调 shared lr 会同时影响 JEPA、谱、 reader 和 decoder，故不优先。首轮沿用 C92-control 的 Entities/前端锚/初始化/重置配方做100步 B=1/g=4、seed42、\(w_T=0.05\)，与已有 control0 对照，不扫 \(\rho\)、不扩大 B、不延长。

**百步结果（2026-12-09；尺度假设未转化为配对收益）。** 100步完成，grad 中位/最大约1.10/1.98，无 >10 尖峰或 NaN/OOM，中位 step≈5.40 s、峰值日志显存≈6.03 GB；step100 total≈6.356 低于 control≈8.172，主要是文本 CE 系数减小的算术结果，不是收敛改善。同 query/候选/首次 donor 对 control0：489条 target-exact identity Δtop1=−0.41 pp、ΔMRR=−0.0037（CI跨0），AB 187条 identity Δtop1=−0.53 pp、ΔMRR=−0.0053、contrast top1=−0.53 pp，均无正收益；C96−LIF 也偏负。单臂 donor 仍为 target-exact +5.11 pp、AB +9.63 pp，与 control 接近，但不是 C96 增量。CE32 top1=0–2/32、margin 变号；source16 other−own 小且不稳；pooled online=1/32、1/32，rank99=156/50、dead=0，无谱/pooled 改善。

相同16个 eval 样本和 mask seed 的最终加权探针显示，shared-core 合成 I2T/T2I 范数比中位由 LIF≈10.5 降至 **2.64**，≥10 样本由8/16降至0/16；方向余弦均值反而约−0.018、10/16为负。这支持“权重改变了梯度尺度”，不支持“范数均衡=方向一致/语义对齐”。**探针修正：** 初版组合对 `rec_t` 误用旧 `cross_weight=0.5`，未读 `cross_txt_weight`；最终按目标模态取权重并记录 cfg，原始四分量范数不受影响。`cp_*` 原始范数也未乘 `cross_mask_weight`/PAC gate，不能直接与已加权 rec 范数相除。control0 训练后 ckpt 已删，无法补做同口径梯度审计，且 LIF→C96 轨迹不同，故不能把全部梯度变化作单变量归因；仍不证明 Adam/裁剪后更新均衡。裁决：不转默认、不扫 \(\rho\)/lr/CE 子集、不延长；只保留默认 `None` 兼容接线和有限否定证据。详见 [C96 报告](../experiments/2026-12-09_c96-cross-txt-weight/README.md)。

<a id="sec-2.2.16-c97"></a>
**C97. own/other/zero 源交换的 CE 参数梯度敏感性（DEV；纯只读；未提出新目标，无新增 Lean 命题）。** C95/C96 的 I2T/T2I 审计把不同损失分量按模态合成，但没有直接回答“同一文本目标在正确图像与另一图像下的梯度差有多大”。C97 固定文本 query、context、目标位置、mask 与参数点，对同一未加权平均 CE 分别使用 own 图像 \(Z_o\)、顺序 other 样本 \(Z_a\) 和仅把 `txt_from_img` 的 attention 消息置零的条件，得到 \(g_o,g_a,g_0\in\mathbb R^P\)。默认 \(Z_o,Z_a\) detach，另保留一组源编码器梯度；文本 oracle 臂把源换成含答案的干净文本 \(Z\)，仅作诊断参照。

对任一参数组 \(G\)，按参数坐标拼接 fp32 梯度；`allow_unused=True` 产生的 `None` 以同形状零张量补齐。定义
\[
c_G=\frac{g_{o,G}+g_{a,G}}2,\qquad d_G=g_{o,G}-g_{a,G},
\]
\[
\boxed{D_{{\rm rel},G}=\frac{\|d_G\|_2}{(\|g_{o,G}\|_2+\|g_{a,G}\|_2)/2}},\qquad
\boxed{R_{{\rm gen},G}=\frac{\|d_G\|_2}{\|g_{o,G}-g_{0,G}\|_2}},\qquad
C_G=\cos(g_{o,G},g_{a,G}).
\]
\(D_{\rm rel}\) 的分母是梯度范数的均值，不是 \(\|c_G\|\)；\(d_G/2\) 是两梯度围绕 \(c_G\) 的半差。\(R_{\rm gen}\) 是两种干预造成的梯度差范数之比，不是互信息或信噪比。实现的分母使用 \(\max(10^{-12},\cdot)\)，零向量余弦记为缺失；若 \(\|g_o-g_0\|\approx0\)，大 \(R_{\rm gen}\) 只有数值意义，不能解释为真实有限比值。

**观察范围与结果。** C66-LIF step100、Flickr 顺序流、16 个 B=1 样本/臂、all-mask query、decoder valid、固定奇数内容目标位置。源 detach 的 eval/train 臂中，all-trainable 的 \(D_{\rm rel}\) 中位约0.0330/0.0277、\(R_{\rm gen}\)≈0.0902/0.1081、\(C\)≈1；reader 的 \(D_{\rm rel}\)≈0.284/0.287、\(R_{\rm gen}\)≈0.267/0.267、\(C\)≈0.960；decoder 的 \(D_{\rm rel}\)≈0.0189/0.0141，而 own 范数中位约5.40/5.75，远大于 reader 的0.455/0.453。逐样本 \(\|d_G\|^2/\|d_{\rm all}\|^2\) 的中位占比在 eval reader/decoder 约0.608/0.324；这不是可加总的中位数分解，也不是参数更新占比。这里的“相对尺度被压低”**不等于共同梯度与 \(d\) 方向抵消**：令 \(c=(g_o+g_a)/2\)，则 \(\langle d,c\rangle=(\|g_o\|^2-\|g_a\|^2)/2\)，由归档范数复核的 all-trainable \(\cos(d,c)\) 中位在 eval/train 仅约+0.017/−0.016、绝对值中位约0.047/0.044；没有证据把小 \(D_{\rm rel}\) 归因于反向抵消。

文本 oracle 的 all-trainable \(D_{\rm rel}\)≈0.0564、\(R_{\rm gen}\)≈0.1835、交换差范数中位约0.286，约为图像 eval 的1.65倍；text-head/shared 的相对差也增大。保留图像源反传时，reader/decoder/text-head 的上述数值不变，而 all/shared/image-head 的 \(D_{\rm rel}\)≈0.0584/0.2604/0.6578、\(R_{\rm gen}\)≈0.1753/0.2717/0.6693，image-head own 范数中位仅约0.310。故“图像编码器侧还存在源交换梯度”与“reader 的条件输出存在源差异”都成立，不能因 detach 臂 image-head 为零而称图像路径无梯度。

**不得越过的解释边界。**

1. \(d_G\) 同时包含源值变化、reader/decoder/query 的非线性雅可比以及不同源对应的 CE 标量变化；它不是纯语义方向、正确配对梯度、负样本 InfoNCE 梯度或因果信息效应。other 只是顺序下一条样本，未做图像身份/语义硬负例审核。
2. \(g_o\approx g_a\) 不等于源信息为零：小的单步差分可能经梯度累积、Adam 二阶矩、参数分组和长期非线性放大；反之，较大的 \(\|d\|\) 也不保证方向有利于正确配对。这里没有计算裁剪、Adafactor/Adam 更新、PAC/课程加权或四个 microbatch 的累积，不能把范数比称为实际更新比。
3. zero 干预只把 `txt_from_img._attend` 的消息置零，Q 残差、norm/MLP、文本 context 与其他损失路径仍存在，且是分布外条件；\(g_o-g_0\) 不是“总源信息量”或“完整无源模型”的梯度。
4. 文本 oracle 含答案且与图像源分布不同，不是信息上界、可训练教师或应达到的目标。train 顺序流也不是该 checkpoint 的逐样本记忆集，不能据此推断 train–val 记忆差距。
5. 仅一个 ckpt、16 例和固定 mask，未做独立 seed、置信区间或多 checkpoint 复现；CE 的 \(10^{-3}\) nats 级差异还受 C69 的 bf16 精度敏感性限制。余弦略大于1是浮点误差，不作精确几何解释。

**工程核验与后续门禁。** 初版跳过 `None` 梯度导致坐标数不一致，已改为按参数形状补零；oracle 的 `other_ids` 已修正为张量；`other_trainable` 曾被 `all_trainable` 聚合名误吸收，该无效兜底组不进入结论，share-trunk 下 `image_online_core` 为空则是正常参数去重。重构后同 ckpt 重跑16例，三次 CE 与旧记录逐位相同，组指标最大绝对差约 \(4.5\times10^{-5}\)。本项没有改变模型、损失、状态或默认配置，也没有提出需 Lean 证明的新目标，因此不新增形式化命题；若后续提出“去除共同梯度分量”“源条件梯度投影”或对比/硬负例目标，必须先写出确切向量空间、保留/删除的信息、小 batch 与累积/DDP 口径，并通过核心 Lean 命题、B=1/g=4 及必要的 g=1 回归，不得由本诊断直接授权实施。详见 [C97 报告](../experiments/2026-12-09_c97-source-gradient/README.md)。

<a id="sec-2.2.16-c98"></a>
**C98. B=1/g=4 累积后的源交换梯度（DEV；纯只读；无新目标或 Lean 命题）。** C97 的单样本差不能直接代表 optimizer step 前的累积梯度。C98 在同一 C66-LIF step100 参数点复用相同16个 eval 样本、other、mask 与未加权 CE，每4个有效 B=1 样本闭窗；不更新参数，故不是四步训练轨迹。按训练循环的 `micro_loss/g.backward()` 口径定义
\[
\bar g_s=\frac1g\sum_{i=1}^g g_{s,i},\qquad s\in\{o,a,0\},\quad g=4,
\]
并在各组 \(G\) 上计算 C97 的 \(D_{\rm rel},R_{\rm gen}\) 与余弦。这里只保持训练的1/g线性口径；独立反传输出转fp32 CPU后求和，不逐位复现bf16参数梯度累加顺序，也不含其他损失。新增差/共同向量保留率
\[
\kappa_d=\frac{\|\sum_i d_i\|}{\sum_i\|d_i\|},\quad d_i=g_{o,i}-g_{a,i};\qquad
\kappa_c=\frac{\|\sum_i c_i\|}{\sum_i\|c_i\|},\quad c_i=(g_{o,i}+g_{a,i})/2.
\]
1/g 同时缩放分子分母，所以相对指标与是否除 g 无关；\(\kappa_d,\kappa_c\) 也不受统一缩放影响。\(\kappa=1\) 是完全同向的三角不等式上界，0 是窗口和精确抵消；中间值依赖方向和各样本范数权重，不是平均余弦、语义保留率或显著性。等范数两两正交的4个向量给 \(\kappa=1/2\)，只作几何参照，不是随机梯度零模型或验收阈值。

**有限结果。** detach 源的4窗 all-trainable \(D_{\rm rel}\)≈0.0288/0.0333/0.0293/0.0309，中位≈0.0301，\(\kappa_d\) 中位≈0.507、\(\kappa_c\)≈0.536、\(R_{\rm gen}\)≈0.0739；reader \(D_{\rm rel}\) 中位≈0.312，shared≈0.0837，decoder≈0.0171。保留图像源反传时 all \(D_{\rm rel}\) 四窗≈0.0530–0.0565、中位≈0.0545，\(\kappa_d\)≈0.511、\(\kappa_c\)≈0.536；shared/image-head \(D_{\rm rel}\)≈0.296/0.709，\(\kappa_d\)≈0.508/0.516。故只可否定“这4窗中源交换差在累积后完全或近完全消失”的狭窄说法，不能称其方向正确或已建立配对。

reader 后两窗 \(D_{\rm rel}\) 升至≈0.332/0.434，但 \(\kappa_c\) 同期降至≈0.413/0.331，因此相对差上升可能来自共同梯度累积尺度变化，不能单独解释为源身份信息增强。窗口 own 范数中位约2.94，约为单样本5.48的一半；这与 \(\kappa_c\approx0.536\) 的较弱方向一致性相符：若等范数且两两正交，和范数按 \(\sqrt4\) 增长，再除以4恰为单样本的1/2。它不是完全同向累积，也不是训练后梯度下降。两臂 CE 与 C97 逐位一致，逐样本相对指标仅有约 \(1.1\times10^{-5}\) 的浮点差。

**边界与门禁。** 仅一个参数点、16例、4窗、固定 mask；没有独立 step/seed、置信区间或随机方向零分布，不覆盖训练中参数变化、其他损失、PAC/课程门、裁剪、Adam、DDP、resume 或真实 M̄ 窗口。other 未审核身份，zero 不是完整无源，图像 head 的高相对差仍有较小绝对范数；\(\kappa\) 不检验正确目标方向。空 `image_online_core` 曾导致首窗缺少 `own` 键，已修为固定 `own/other/zero=None` 并补测试。未实现去共模、投影、对比/硬负例或调权；任何这类新目标必须先定义方向正确性、保留信息、小 batch/累积/DDP 口径，完成数学与 Lean 门禁后再实验。详见 [C98 报告](../experiments/2026-12-09_c98-accumulated-gradient/README.md)。

<a id="sec-2.2.16-c99"></a>
**C99. CE 差梯度与正确目标 logit 方向：机械项和归一化项分离（DEV；纯只读；无新训练目标/Lean）。** C97/C98 的范数与累积保留率不回答方向正确性。C99 在同一 C66-LIF step100、16个 eval 样本和固定 mask 上，对 own/other 未加权平均 CE \(L_s\) 及相同目标位置的正确 token 平均 logit \(S_s\) 分别求梯度；源 detach 为主臂，保留图像编码器反传为补充。记 \(d_L=g_{L,o}-g_{L,a}\)、\(d_S=g_{S,o}-g_{S,a}\)，检验 \(-d_L\)、\(-g_{L,o}\) 等方向对 \(M_S=S_o-S_a\) 的一阶导数。\(-d_L\) 只是降低 \(M_L=L_o-L_a\) 的合成方向，不是实际 total/Adam 更新；正内积不保证有限步、候选 margin、top1 或泛化。

**必须保留 softmax 分解。** 对目标集合 \(Y\)，逐位置 CE 为 \(A_{s,j}-z^{(s)}_{jy_j}\)，其中 \(A_{s,j}=\operatorname{logsumexp}_v z^{(s)}_{jv}\)。在相同 \(Y\) 上平均得 \(L_s=A_s-S_s\)，故 \(d_L=d_A-d_S\)，且
\[
\boxed{(-d_L)^\top d_S=(-d_A)^\top d_S+\|d_S\|_2^2.}
\]
\(\|d_S\|^2\) 是 CE 对正确 logit 的直接机械项，不是源配对证据；\(A\) 是当前位置的全词表 logsumexp，不是候选图 InfoNCE 的分母。有限平均和求导线性给出该恒等式；本次未新增 Lean，因为它只是既有线性求导与外积展开的诊断恒等式，不构成新损失或优化命题。若把它用于新目标，则须另过完整推导与 Lean 门禁。

**观察。** detach 臂 all-trainable 的 \(\cos(-d_L,d_S)\) 中位≈0.924、\((-d_L)^\top d_S>0\) 为15/16，但 \((-d_A)^\top d_S\) 中位≈−0.0141、仅3/16为正，\(\cos(-d_A,d_S)\)≈−0.654；reader/decoder/shared 的归一化项正例分别3/16、1/16、1/16，点积中位≈−0.00791/−0.00422/−0.00134。四个 g=4 窗口的 all 归一化项点积均负（约−0.00266至−0.00624）。full-source 的 all/shared/image-head 点积中位≈−0.04497/−0.01384/−0.01694，均仅3/16为正。按 \(\|d_S\|^2\) 归一的 \((-d_A)^\top d_S/\|d_S\|^2\) 中位≈−0.247，只是描述性比值，不是方差分解或百分比。恒等式的最大相对数值残差约 \(2.4\times10^{-4}\)。

同一批目标 logit 的 other−own 均值≈+0.00192、11/16为正，而 C97 CE other−own 均值≈−0.00168；故正确 logit 升高不保证 CE 降低，logsumexp 变化可抵消。**边界：**仅一个参数点、16例、固定 mask、一阶无穷小方向，不覆盖其他词表/候选图、区域对应、完整 softmax 对比、实际优化器或训练动态；不证明所有对比目标无效，也不授权把 \(-d_A\) 反号、去除机械项或做投影/调权。任何这类新目标都需先说明与完整 CE/候选配对的关系，完成 Lean、B=1/g=4 与必要 g=1 验证。详见 [C99 报告](../experiments/2026-12-09_c99-logit-direction/README.md)。

<a id="sec-2.2.16-c103"></a>
**C103. 等权序列均值的前缀窗口 PR 谱势（DEV；先推导/Lean，默认关闭）。** C102 的固定16对诊断显示：reader+decoder 与全可训练编码器都能降低固定窗口 CE，但未见流 top1 仍约0–1/16；全可训练臂40步后，拟合16对的序列均值 \(PR\) 从初始约11.1/4.1（图/文）降到约2.7/3.0。这只是一个小固定窗口、两次运行的描述性观察，不证明默认100步训练也发生同样变化，更不证明 PR 降低导致泛化失败。它触发一个可独立证伪的几何候选：直接约束 pooled/sequence-mean 的跨样本集中，而不是继续混合全部 token 行或增加图文负例。

**定义必须区别于 token 加权 \(C_B\)。** 对第 \(b\) 条有效序列，\(N_b=\sum_\ell v_{b\ell}>0\)，定义 masked mean
\[
m_b=\frac{\sum_\ell v_{b\ell}z_{b\ell}}{N_b}\in\mathbb R^d.
\]
一个窗口有 \(G\) 条这样的**等权**观测，令
\[
\mu_P=\frac1G\sum_{b=1}^Gm_b,\qquad
C_P=\sum_b(m_b-\mu_P)(m_b-\mu_P)^\top,\qquad
\Sigma_P=C_P/G.
\]
这与 [§2.2.14.26](#sec-2.2.14.26) 中按 \(N_b\) 加权的 between \(C_B\) **不同**；变长文本下 \(m_b\) 已先除以 \(N_b\)，不能把 \(C_B\) 的加权均值、Chan 项或自由度直接套到 \(C_P\)。相同点仅是非空 \(m_b\) 为任意 \(G\) 个向量，故中心化秩至多 \(\min(d,G-1)\)。

令 \(T=\operatorname{tr}\Sigma_P\ge0\)、\(S=\|\Sigma_P\|_F^2\ge0\)。实现复用已有 PR 代数：
\[
r=\min(d,G-1),\qquad
L_P=\begin{cases}
[\,S/T^2-1/r\,]_+^2,&r\ge2,\ T>0,\\
0,&r<2\ \text{或}\ T\le\epsilon\ \text{或数值无效}.
\end{cases}
\]
日志另记 \(G,r,PR,T,S\) 与 `valid`；零迹时 `valid=False`，不能把零损失称为健康。对 \(T>0\) 的非负谱，已有 `MinimumParticipationRatio.loss_eq_zero_iff_pr_ge` 给出 \(L_P=0\iff PR\ge r\)，且 \(PR\) 对整体正缩放不变；对 \(m_b\mapsto cm_b+a\)（\(c>0\)）的平移/正缩放，\(\Sigma_P\mapsto c^2\Sigma_P\)，故损失不变。**它不要求特征值等于1，也不防止所有方向一起膨胀。** 若实际非零谱支撑不超过 \(r\)，Cauchy 给 \(PR\le r\)，因此零损失进一步意味着在全部 \(r\) 个可达方向上 \(PR=r\)、非零谱等高等正；但这不是 \(d\) 维满秩，也不是语义、配对或收敛保证。精确常数 \(m_b\) 的 \(T=0\) 分支显式旁路，故该二阶目标在精确塌缩点没有 onset 逃逸梯度，不能替代现有 escape/结构措施。

**B=1/g=4 的真实梯度口径：前缀而非完整窗口。** 训练循环每个 microbatch 立即 `loss/4` 并 backward，不能在4块结束后才对完整 \(G=4\) 图求导。因此第 \(k\) 个 microbatch 只读取此前 detach 的均值行 \(H\)，保留当前块 \(K\) 的均值梯度，并在 \(H\cup K\) 上重新计算等权 \(\mu_P,C_P\)。B=1 时 \(G_k=k\)、\(r_k=k-1\)：第1块 \(G=1,r=0\) 旁路，第2块 \(r=1<2\) 旁路，第3块 \(r=2\) 可施压，第4块 \(r=3\) 可施压；每 step 开始清空 \(H\)。所以一个 g=4 step 不是“4个等权完整窗口损失”，而是后两个前缀项分别除以4后的累积；不能在报告中把它称为完整4样本协方差的单次目标。严格 B=1/g=1 时每步 \(G=1\)，恒旁路；B>1 时当前块内多个均值都可微，首块即可有 \(G=B\)，不人为拆 batch。窗口只存 \(G\) 个 \(d\) 维均值和有效标记，不进 M̄、EMA、DDP 归并或 checkpoint；resume 从空前缀开始，不恢复上一 optimizer step 的临时行。DDP 下为 rank-local，不把不同 rank 的行拼成负样本或全局统计，也不乘 `world_size`。

**替代构造与代价。** 更简单的是直接对 \(m_b\) 用现有逐维 std hinge，但它不约束维间相关/谱集中，且零迹处依赖 epsilon；full gauss 在 \(G\ll d\) 时把不可达的 \(d\) 维单位谱当目标，容易持续施压并放大能量。rank-adaptive gauss 虽把秩上界改为 \(r\)，仍要求 \(r\) 个特征值为1，可能靠共同放大满足；PR 铰链只要求可达支撑不塌缩、允许共同尺度任意，更贴合 C102 的“集中而非单纯低能量”观察。代价是每块对至多 \(B g\) 个均值做一次 \(G\times d\) 中心化与 \(d\times d\) Gram，约 \(O(Gd^2)\)，与现有 token \(O(Nd^2)\) 相比不增加同量级主成本；不需要 eigvalsh、SVD、队列或跨 step 状态，GPU 路径为 fp32 matmul/sum。三档共用实现，tiny 可通过构造 \(G=3/4\) 直接测函数，真实 B=1 测试需覆盖第3/4块。

**验证、百步结果与否定边界。** Lean 复用 PR 非负/零集/尺度不变与 `positionGram_rank_le_min`，新增薄实例化只明确等权均值的任意行 Gram、\(G=4\Rightarrow r\le3\) 与 g=1 的 \(r=0\)；不证明真实 masked mean、autograd、DDP、收敛或收益。CPU 已覆盖空/单例/零迹/秩1、\(G=3/4\) 数值与尺度不变、历史 detach 而当前均值有梯度、空当前块/非有限输入的连通零、B=1/g=4 第1/2块零且3/4块可非零、更新/保存恢复及旧 cfg 默认0、g=1 恒旁路、total/归因只计一次权重；最终350项全量测试通过。实现另对非有限当前行返回有限零，但这不是全训练 NaN 恢复，其他损失仍会看到原始异常激活。

2026-12-09 完成唯一固定权重 \(w=0.1\) 的100步 B=1/g=4 单臂：loss/grad有限，raw \(L_P\) 中位0.002813、贡献中位0.000281，图/文前缀 PR 中位2.76/2.29，梯度中位1.55/最大4.81，未出现失控。held-out32 pooled=0/32、1/32，token rank99=156/50、dead=0；CE32 仅局部窗口/协议改善，skip32 context 与 source16 不稳；五窗 region positive−negative 均负。与 C100 的固定样本配对 bootstrap 中，唯一不跨0的 margin 变化是 skip0 valid all-mask −0.00223（恶化）；但 C100 还含 target-logit=0.5，故不是严格单变量对照。held-out32 **32个序列均值**的 PR 为图18.35/文6.12，与训练 \(G=4\) 前缀不可直接比较，也未显示同样的严重集中。

裁决：**不转默认、不扫权重/r/eps、不延长、不扩大 B**。该固定低权重短训未建立可迁移配对或整体反塌缩收益；它没有证明“所有 pooled 几何目标无效”，也没有排除更大权重、严格同 RNG 对照或不同窗口定义，但这些都需要新的数学提案与证据，不在本轮自动扫描。实现保留为默认0的 DEV 工具，不进入 M̄/checkpoint。详见 [C103 报告](../experiments/2026-12-09_c103-pooled-mean-pr/README.md) 与 [C102 固定窗口诊断](../experiments/2026-12-09_c102-fixed-pair-fit/README.md)。

<a id="sec-2.2.16-c106"></a>
**C106. 实际 Adam 更新的 8-bit/fp32 同梯度反事实（DEV；纯只读；无新目标/Lean/默认变更）。** C95–C99 的梯度方向不能代替 optimizer step 后的参数位移，且默认 `adamw8bit` 从未与同历史矩的 fp32 AdamW 在同一恢复点对照。C106 在 C66-LIF step100 后取两个 Flickr-val 窗口（各4个 B=1 样本、`loss/4`、全局裁剪1.0），恢复完整 M̄ 与优化器状态，按真实 fp32 参数 + bf16 autocast 前向；不提交 EMA/M̄、不保存 checkpoint。update101 使用 step100 已设置的 LR：shared/anchor \(2\times10^{-4}\)、new/new_decoder \(6\times10^{-4}\)。两窗口裁剪前总范数≈1.950/1.521，裁剪后≈1.0。

对参数类别 \(G\) 的拼接坐标，令 \(u_8=w^+-w\)、\(u_{32}\) 为同一裁剪梯度和同一反量化 \(m,v\) 下的 torch AdamW 位移，记录 \(\cos(u_8,u_{32})\)、\(\|u_8-u_{32}\|/\|u_{32}\|\)、\(\cos(u_8,-\bar g)\)，以及更新前 \(\cos(m,\bar g)\) 与诊断量 \(\cos(m/(\sqrt v+\epsilon),\bar g)\)。后者省略 bias correction 和实际 Adam 步长，**不是精确更新公式**；权重衰减分解为 \(-\lambda_{\rm wd}\eta w\)，自适应余量为 \(u_8-u_{\rm wd}\)。类别余弦是全部坐标拼接后的点积/范数比，不是逐张量平均。

两个窗口的8类参数均有 \(\cos(u_8,u_{32})\approx0.999999945\)–1.000000118、相对 L2 差≈\(3.32\times10^{-5}\)–\(9.78\times10^{-5}\)，故没有证据把本点的主要更新方向问题归因于 AdamW8bit 与 fp32 kernel 的一步差异；不需要为此跑双百步。`txt_from_img` 的 \(\cos(m,\bar g)\)≈−0.502/−0.400、\(\cos(m/\sqrt v,\bar g)\)≈−0.197/−0.187、\(\cos(u_8,-\bar g)\)≈+0.008/−0.044；text decoder 最后者≈0.033/0.023。权重衰减范数占比仅约0.08%–1.14%，不是低对齐的主要全局来源。

**边界：**仅1个 ckpt、2个更新窗口、8个 eval 样本和固定 mask；post-step100 参数不能精确重建历史第100步，旧 ckpt 也无 `global_micro_step`（legacy 不读它）。这不是长期优化轨迹、独立 seed、DDP/resume、其他 step 或语义配对证明，不证明历史动量是唯一原因，也不授权清动量、换优化器、调 lr/weight decay 或扫参。fp32 臂只比较同一反量化历史的一步，不证明长期轨迹等价。初版因 backward 前以 `grad is None` 跳过状态复制而得到 `states_loaded=0` 的假差异，已作废并加非空/数量校验与5项回归；全量360项 CPU 测试通过。未改生产模型/损失，故无新 Lean 命题。详见 [C106 报告](../experiments/2026-12-09_c106-optimizer-update/README.md)。

<a id="sec-2.2.16-c108"></a>
**C108. 同 step 多窗口实际 Adam 更新复核（DEV；纯只读；无新目标/Lean/默认变更）。** C106 的两个 LIF 窗口不足以区分稳定现象与单批偶然。C108 对 C66-LIF/GELU step100 各取 skip=0/32/64/96 四个 Flickr eval 窗口，每窗4个 B=1 样本，从同一 checkpoint 独立重放 update101；完整 total、M̄、优化器状态、PAC LR 与裁剪口径不变，窗口间不继承参数或矩。C76 step2 预检另作 skip0/32 的早期独立探索，不与 C66 组成时间序列。

`txt_from_img` 的结果为：LIF 四窗 \(\cos(m,\bar g)\) 中位−0.4395、范围−0.5019～−0.4003，\(\cos(u_8,-\bar g)\) 中位+0.0381、范围−0.0437～+0.0701，四窗 \(|c|<0.1\)；GELU 的 \(m\) 中位−0.2618、范围−0.3879～−0.0181，更新中位+0.0755、范围+0.0333～+0.1319，3/4窗 \(|c|<0.1\)。C76 step2 两窗的 \(m\) 余弦为+0.545/+0.493、更新余弦为+0.400/+0.396。8bit/fp32 Adam 在同梯度同历史下仍近似一致，最小更新余弦≈0.99999991、最大相对 L2≈3.98e−5；权重衰减占 C66 更新范数约0.2%，不是主要全局来源。其他类别中 shared 更新余弦中位≈+0.177、`img_from_txt`≈+0.272、text decoder≈+0.027；类别拼接余弦不是逐张量平均或因果分解。

**裁决与边界。** 这支持“C66 step100 的多个 eval 窗口中重复出现历史反向和低更新对齐”，不支持跨 step 持续、Adam 损坏、历史动量唯一因果、长期轨迹或清动量/调 lr 收益。只有同一 step 的可用 ckpt，多窗口不是跨 step 轨迹；C76 是不同 run 的早期点。JSON 未保存完整梯度向量，不能严格离线重放同梯度 \(m=0\)；任何重置/消融都必须重新前向并另立协议。并行 C107 旧分量分解的裁剪系数混用，不用于本结论。C102 四个原始 JSON 显示固定16对40步 reader/full top1仍只有4–5/3–5（/16），未见流 top1≤1，故也不能称“已充分拟合、只差泛化”。下一步先统一裁剪口径定位活跃损失项/参数并寻找不同 step 证据，不直接改优化器。详见 [C108 报告](../experiments/2026-12-09_c108-optimizer-update-windows/README.md)。

<a id="sec-2.2.16-c109"></a>
**C109. 活跃损失项 × 参数路径归因（DEV；纯只读；无新目标/Lean/默认变更）。** C108 只定位到 `txt_from_img` 总梯度与历史 \(m\) 的方向问题。C109 在 C66-LIF/GELU step100 的 skip0/32/64/96 四个 eval 窗口中，按 `weighted` 的实际标量（已含权重、PAC/课程/DDP gate）分别求梯度，覆盖两 reader 的 Q/K/V、attention-out/norm、MLP、Q-adapter 与 shared core。每窗 B=1/g=4、独立恢复、全局裁剪1.0；总梯度与余弦为裁剪前口径。QKV weight/bias 分段偏移和同路径多参数分别累计，避免把不同形状或参数对象混加。

**有限结果。** `txt_from_img` 的活跃项只有 `cross` 与 `cross_pred`：attention-out 四窗中位 raw norm，LIF 为0.0882/0.0317、GELU为0.0463/0.0230；`cross` 的范数/总范数中位约0.97/0.95，`cross_pred`约0.35/0.47。LIF 两项在 QKV-V/out/MLP/adapter 的 \(\cos(m,g)\) 均4/4为负；GELU `cross_pred` 均4/4为负，`cross` 在 out 为3/4负、adapter 仅1/4负。`img_from_txt` 几乎全由 `cross_pred` 驱动：out 中位 norm≈0.0095、share≈0.99、\(\cos(m,g)\)≈+0.30/+0.29，`cross` share仅0.06/0.08。shared core 则由 token_spectral、align_higher、cross、escape、psi_h_var、recon 等共同贡献；token_spectral 范数中位约0.306/0.307，但与 \(m\) 余弦约+0.020/+0.004。

**边界与裁决。** attention-out 上 \(\cos(g_{\rm cross},g_{\rm total}-g_{\rm cross})\) 中位仅−0.104（LIF）/−0.149（GELU），QKV-V/MLP 更近0且变号，不支持“cross 与 cross-pred 强烈直接抵消”。历史 \(m\) 不能拆成当前各损失的历史贡献；`||g_k||/||g_total||` 可因抵消超过1，不是更新贡献百分比。C109 与 C108 总范数在2%内对账，reader 分量相对残差≤0.23%、shared≤1.5%，weighted_sum−total 最大标量差0.00195，不把这些数值误差命名为新损失。仅同 step、eval、两 checkpoint，未覆盖 text decoder、全部 encoder、train 分布、不同 step、DDP 或长期 Adam。下一步先检验 train 窗口和不同 step，不据此删损失、调权、清动量或跑新百步。详见 [C109 报告](../experiments/2026-12-09_c109-loss-path-attribution/README.md)。

<a id="sec-2.2.16-c107"></a>
**C107. Adam 历史动量冲突定位与一次性清零反事实（DEV；只读诊断+100步双臂；不转默认）。** 承接 C106：在 C66-LIF step100 的多个 train/eval 反事实窗口中，`txt_from_img` 更新前 \(m\) 与当前裁剪总梯度余弦约 −0.38 至 −0.52；16 个连续 train 微批的累积值约 −0.468，cross-CE/cross-pred 分别有15/16、16/16 个逐块余弦为负。GELU 与主 qkv/out/mlp/norm 也有类似现象，不是 Q-LIF 适配器独有。但直接 \(\cos(g_{\rm cross},g_{\rm cp})\) 修正口径后仅约 −0.16/−0.19，**不支持两目标强烈互相抵消**；早期 −0.83 至 −0.98 来自重复乘裁剪系数，已撤回。旧组件映射还曾耗尽生成器使 img reader 为空，故 img 组件/reader-only 反事实不采用。

**干预与边界。** 从同一 step100 续训到200，B=1/g=4、seed42、schedule100、Flickr-only，control 恢复 AdamW8bit，reset 仅删除 optimizer；model/M̄/target/anchor/RNG 初始化逐张量相同。数据流 shuffle 游标不能由 RNG 精确恢复，所以不是100步逐样本配对。两臂 step101 loss/grad 相同（优化器不影响当次前向），首次更新后分叉。reset 的111–200 loss 中位≈7.015，control≈6.803；cross_txt≈5.177/5.017，grad 中位≈1.718/1.772，均无 NaN/OOM。固定 held-out：pooled i2t/t2i 两臂均1/32；online rank99 图163→161、文56→56、dead=0；五窗 region positive−negative 均负。8组 CE32 中唯一配对 bootstrap 区间不跨0的是 skip0/no-valid/allmask，reset−control margin≈−0.00249、95%CI约[−0.00502,−0.00011]（恶化），其余与 source16 区间跨0。reset 的 zero-attention−own CE 增至约+0.057/+0.124且14/16为正，但 other−own 仍负，只说明一般源响应改变，不是正确身份或配对改善。

裁决：**不清动量、不设周期性重置、不扫 lr/重置频率，也不据此实施去共模、投影或动态降权**。仅否定此 checkpoint 的一次性全状态清零短训配方，不排除部分重置、其他 step/seed/数据顺序或更长训练；不区分 \(m,v\)、bias correction 与 step 的作用。未改生产模型/损失，无新 Lean 命题；探针新增数据/组件参数化、状态校验与6项专项测试。详见 [C107 报告](../experiments/2026-12-09_c107-moment-reset/README.md)。

<a id="sec-2.2.16-c110"></a>
**C110. train 窗口损失路径稳定性（DEV；纯只读；无新目标/Lean/默认变更）。** C109 仅在 eval 四窗定位路径。C110 保持 checkpoint、探针、mask、skip、B=1/g=4、PAC/课程步号和裁剪口径不变，只把数据流改为 Flickr-only train（`shuffle_buffer=0,augment=False`）；这不是历史训练 batch、增强、游标或 RNG 的精确重放。

LIF 的 `txt_from_img` cross/cross_pred 在 QKV-V、attention-out、MLP、Q-adapter 均 **4/4** 窗 \(\cos(m,g)<0\)；attention-out 的中位分别为−0.375/−0.225（eval −0.415/−0.219），QKV-V 为−0.321/−0.268，MLP为−0.389/−0.275，adapter为−0.531/−0.301。GELU cross_pred 也在四路径4/4为负，但 cross 在 attention-out/QKV-V 仅2/4、MLP/adapter 3/4为负；skip32 在 out/QKV-V 约+0.36，故 cross-CE 必须标为窗口敏感。`img_from_txt` cross_pred 在 train/eval 均占约0.98–0.99且4/4与 \(m\) 同向（LIF/GELU train 中位+0.294/+0.290）。shared core 总 \(m\) 余弦中位约+0.007/−0.006；token_spectral 范数中位约0.420/0.404但只与 \(m\) 弱同向，其他项共同决定总梯度。

train 全模型 preclip≈1.63–1.86、clip≈0.529–0.612，报告分量范数均为裁剪前；scalar gap≤0.00146、分量相对残差≤1.85%，无显著漏项。`cos(cross,total-cross)` 的 attention-out 中位为−0.228（LIF）/−0.139（GELU），仍不支持强烈直接抵消。结论只覆盖同 step100、两变体、4个train窗，不证明跨 step、独立 seed、DDP、长期 Adam 或干预收益；不授权删项、调权、清动量。C107 的一次性 Adam reset 百步对照也未显示配对/谱/region收益，不重复该配方。详见 [C110 报告](../experiments/2026-12-09_c110-train-loss-path-stability/README.md)。

<a id="sec-2.2.16-c111"></a>
**C111. 同 step 多源 cross-encoder logistic ranking（DEV；Lean/CPU 已过，默认关闭，100步未通过，不转默认/不扫参）。** C21/CF 只比较一个 other；C107 的完整候选矩阵显示，失败样本常有多个 other CE 低于 own，平均 other−own 会掩盖这一结构。C111 检验的窄假设是：把同 optimizer step 已见的至多 \(K\) 个 detached 图像源都纳入 ranking，是否比单 other 更直接地约束“多个错误源优于 own”的违反量。它不是 InfoNCE：每个分数仍是同一文本 query、同一目标 token 集合上的完整 cross-encoder CE，而不是 pooled 点积；也不把 other 审核为语义负例。

**定义。** 对当前 microbatch 的一条/一批文本，令 \(L_o\) 为 own 图像源的加权平均目标 CE，\(L_a\) 为第 \(a\) 个历史图像源在**同一 query/target/mask** 下的 CE，\(a=1,\dots,K\)，\(K\ge1\)。定义
\[
x_a=L_o-L_a,\qquad
\boxed{\mathcal L_{\rm MS}(L_o;\{L_a\})=\log\!\left(1+\sum_{a=1}^K e^{x_a}\right).}
\]
可选非负 margin 时 \(x_a=m+L_o-L_a\)；首轮固定 \(m=0\)，避免同时扫 margin。\(K=1\) 时 \(\mathcal L_{\rm MS}=\operatorname{softplus}(L_o-L_a)\)，与 C21 的 \(m=0\) 标量形式一致（C21 默认 \(m=0.1\)，不能混称数值相同）。对有限 \(x_a\)，\(1+\sum e^{x_a}>1\)，故损失严格正；每个 \(e^{x_a}>0\)。它不是“至少一个 other 更好”的概率，也不是 top1 可微替代；\(L_o<\min_a L_a\) 只表示 own 优于所有已采样 other，损失仍大于0。

**导数与 detach 边界。** 令 \(Z=1+\sum_b e^{x_b}\)，则
\[
\frac{\partial\mathcal L_{\rm MS}}{\partial L_o}
=\frac{\sum_a e^{x_a}}{Z}\in(0,1),\qquad
\frac{\partial\mathcal L_{\rm MS}}{\partial L_a}
=-\frac{e^{x_a}}{Z}.
\]
若 other 分支与源 Z 均 detach，则 \(L_a\) 是常数，实际只对 own 反传，且
\[
\nabla_\theta\mathcal L_{\rm MS}
=\frac{\sum_a e^{x_a}}{Z}\nabla_\theta L_o.
\]
此时它**不是**直接对 wrong-source 参数做排序更新，也不保证不同候选产生独立梯度方向；多源只改变 own-CE 梯度相对于其他损失的标量权重。权重随 \(\sum_a e^{L_o-L_a}\) 增大，且单个大违反会主导，但不证明最优 \(K\)、温度、泛化或 top1 改善。若 `other_detach=False`，共享 query/reader/decoder 还会收到各 other 分支梯度；由于 \(\partial\mathcal L/\partial L_a<0\)，梯度下降对共享参数的更新含 \(+\eta(e^{x_a}/Z)\nabla_\theta L_a\)，即**提高错误源 CE**，与降低 own CE 共同形成排序。这也可能干扰共享 query/decoder，故必须作为独立实验变量记录，不能把两种模式的梯度混称。首个完整 listwise 实验采用 `other_detach=False`、源 Z detach；detach 模式只用于测试“仅 own 加权”的退化边界，不拿它冒充完整多源排序。

**小 batch、状态与代价及 B>1 实现边界。** B=1、g=1 时首块没有历史 other，必须返回连接 own query/reader 的精确零，且不调用 other reader/decoder；g=4 时只使用本 step 先前 microbatch 的图像 Z/valid，窗口开始清空、step 结束不保留，故 resume 不恢复临时源。每块最多保留 \(K\) 个历史源。**当前实现对每个历史源块只返回该块所有有效 query 行/目标位置的一个平均 CE**，\(L_o\) 也是当前块的平均 CE；它没有把 B>1 的批次行展开成逐样本候选和逐行 listwise 损失。因此上面的标量导数精确描述“块平均 CE 的 \(K\) 源 logistic 组合”，不能称为 B>1 时每个 query 独立排序，也不能把 patch/token 当作额外独立图像。B=1 时块平均才等同于单 query 的目标-token 平均 CE。DDP 首轮保持 rank-local，不跨 rank 收集源、不乘 world size。计算代价为每个实际 other 源一次 reader+decoder 目标前向，约 \(K\) 份额外条件解码；只计算 CE 目标位置，不保存大 logits。0.3B/d=256、K≤3、B=1 时峰值激活主要来自 K 次串行 other 前向；实现复用已有 query 与 target，不增加图像/文本塔前向，不引入队列、量化或推理依赖。三档共用同一实现；1B+ 与更大 B 必须重新测显存和吞吐，不能把 K=3 的开销称为可忽略。

**替代构造、百步结果与停止条件。** 单 other/平均 other 成本低但会掩盖多个违反；max-hard-negative 只关注最大违反且对噪声/近似重复敏感；完整 32 候选矩阵训练成本过高且当前没有审核负例；pooled InfoNCE 又回到已验证较弱的全局相似度路径。故只检验固定 K=3、\(w=0.05\)、无 margin、`other_detach=False` 的一臂，不扫 K、margin、温度或权重。CPU 7项专项与全量374项测试通过，Lean 单文件及全量 build 通过；B=1/g=4 更新、保存恢复和 g=1 旁路已覆盖。

**百步结果（2026-12-09；未通过，不转默认）。** C66-LIF step100→200、Flickr-only、B=1/g=4、seed42，与 C107 control 同初始化和续训协议。训练无 NaN/OOM，step111–200 loss/grad/cross_txt 中位≈6.815/1.763/5.043，control≈6.802/1.773/5.017。`cross_ms` 中位≈0.7945，接近 \(\log4\)，own weight≈0.7499、每个 other weight≈0.2500，`max_violation` 中位仅+0.00209 nats；这只是不同 step 样本的窗口描述，不是同一批样本的收敛曲线。固定 held-out CE32 八组 C111−control margin 配对 bootstrap 区间全部跨0，top1 有增有减；source16 other−own 仍负（valid −0.000982、6/16 other worse），两协议 margin 增量 CI 跨0；pooled i2t/t2i 均1/32，rank99 图/文163/54（control163/56）、dead=0，五窗 region positive−negative 全负。后段中位步时≈6.746 s，control≈5.849 s（+15.3%），峰值 allocated 显存≈6.11 GB（control≈5.99 GB）。最终 ckpt cfg 证明两臂实际均为 `grad_checkpoint=True`、frontend-anchor=0；启动 CLI 的0/0.1被 resume cfg 覆盖，不能误报为性能或结构消融。

裁决：不转默认、不扫参、不延长。该结果只否定此单 seed/初始化、K=3、固定权重、full-shared-other 反传的100步短训配方，不证明所有多源/候选级目标、detach 模式、其他 K、B>1 逐样本展开、更长训练或1B无效，也不证明语义对应、反塌缩或检索泛化。即使训练损失下降，也只说明已采样 source 的块平均 CE 组合变化。详见 [C111 报告](../experiments/2026-12-09_c111-multisource-ranking/README.md)。

<a id="sec-2.2.16-c120"></a>
**C120. 图像重建归约与固定 RGB 输出标准化（DEV；有限恒等式已 Lean 通过，默认关闭；不预设训练收益）。** C118 观察到 C66 step101 的实际加权 I2T/T2I shared-core 范数比约57–265，且 CE 余弦接近0。文本 CE 对 \(N_T\) 个目标位置取平均而不除词表大小；当前图像 MSE 对 \(BHW C\) 个像素输出取平均。二者不是同一种失真单位，但该事实本身不证明梯度失衡的唯一原因、最佳比例或语义失败根因。

**有限归约定义。** 对 \(B=1\)，令图像有 \(L=(H/p)^2\) 个 patch 位置、每位置 \(P=p^2C\) 个输出，总标量输出数 \(N=LP\)。当前
\[
L_{\rm pix}=\frac1N\sum_{b,\ell,c}(\hat x-x)^2,\qquad
L_{\rm psm}=\frac1L\sum_{b,\ell}\sum_{c=1}^{P}(\hat x_{\ell,c}-x_{\ell,c})^2.
\]
在 \(L,P>0\)、同一预测与目标且 \(N=LP\) 时，\(L_{\rm psm}=P L_{\rm pix}\)，且对每个预测标量的导数也精确相差 \(P\)。因此 tiny 的 \(p=8,C=3\) 给出 \(P=192\)，SigLIP2 的 \(p=16,C=3\) 给出 \(P=768\)；不得把192用于0.3B SigLIP2。该恒等式不意味着乘 \(P\) 后 I2T/T2I 梯度比会等于1：上游 decoder/reader Jacobian、\(N_T\)、序列长度和源条件路径仍会改变参数梯度。

**固定 RGB 仿射协议。** 对通道 \(c\) 使用训练集固定的 \(\mu_c>0\) 与 \(\sigma_c>0\)：
\[
x'_c=(x_c-\mu_c)/\sigma_c,\qquad
L_{\rm std}=\operatorname{reduction}\big((\hat x' - x')^2\big).
\]
若网络直接输出标准化坐标，则 \(\hat x'=(\hat x-\mu)/\sigma\) 与目标使用同一仿射；若只缩放原像素空间的误差，则是 \(L_{\rm pix}/\sigma_c^2\) 的另一种加权，不能与前者混称。实现选择前者作为 decoder 输出空间协议：在线图像编码器仍接收原始 \([0,1]\) 图像，只有图像 decoder 的目标/输出、图像重建损失、图像生成解释和像素空间评估受影响；自重建、跨模态重建、C14 context 重建与 PSI 图像生成必须使用同一协议。推理返回像素图时显式 \(x_c=\mu_c+\sigma_c x'_c\)，旧 checkpoint `rgb_normalization=none` 的输出语义不变。

**统计与小 batch 边界。** \(\mu,\sigma\) 只能来自预先声明的训练 split、图像尺寸/缩放/颜色协议与有限样本集合，并保存每通道 sum/sumsq/n、图像数、样本哈希或流式跳过说明。不得用当前 B=1 batch 估计，也不把抽样估计称为完整训练集精确均值/方差；用于平方目标的 scale 定义为所记录的总体均方根或总体标准差，必须在元数据中明确。统计量是 checkpoint cfg 的固定常量，恢复后不随数据流漂移，DDP 不跨 rank 重新估计。`none` 与 `pixel_mean` 必须逐值/逐梯度兼容旧路径；`patch_sum_mean` 只改变归约常数，不改变前向、目标或 Z。B=1/g=4 与 B>1 都按实际输出数归约，梯度累积仍是各 microbatch 等权，不是跨 microbatch 的像素/token 全局加权。

**Lean 与非结论。** `Decoder/ImageReconReduction.lean` 证明有限标量平方误差的 `patchSumMean_eq_P_mul_pixelMse`、两种导数的 \(P\) 倍关系，以及固定非零仿射归一化的导数因子；不证明真实 `F.unfold`/内存布局、训练集统计代表性、最佳 \(\mu,\sigma\) 或 \(P\)、Adam 更新均衡、源特异信息增加、语义配对、反塌缩、收敛或百步收益。替代方案包括固定 \(1/\sigma^2\) 损失加权（不改输出语义）、逐 step 动态梯度归一化（噪声与目标漂移大，不采用）、直接扫 `cross_weight`（C96 已降低文本权重且无 held-out 收益）以及只阻断 decoder 参数（C117 未通过，且不切断 decoder 输入到 core 的梯度）。

<a id="sec-2.2.16-c129"></a>
**C129. 双曲 Fréchet 唯一性与 Ganea 锥最优性核心（DEV；Lean 有限命题已过；未实现训练）。** 本节回应 C128 明确未覆盖的两项：一般双曲 Fréchet 均值唯一性，以及 Ganea 锥的“最优 aperture”。结论仍限于精确 Lorentz 模型与明确列出的代数/角度前提，不修改生产 \(Z\)、M̄、损失或配置。Ganea 的“最优”特指其论文四性质（轴向对称、旋转不变、连续 aperture、嵌套传递）所允许的**最大逐点 aperture**，不是所有锥族中体积、语义或下游任务最优。

**1. 双曲距离与三角不等式。** 在 \(c=1\) 上叶面，定义 \(q(x,y)=x_ty_t-x_s\cdot y_s≥1\)、\(d(x,y)=\operatorname{arcosh}q(x,y)\)。C129 由空间 Cauchy–Schwarz 证明 \(q≥1\)，由 \(q=1\) 证明 \(x=y\)；再把 \(b-q(a,b)a\)、\(c-q(a,c)a\) 投影到 \(T_a\)，利用切空间 Lorentz 正定性与 Cauchy–Schwarz 得
\[
q(b,c)≤q(a,b)q(a,c)+\sqrt{q(a,b)^2-1}\sqrt{q(a,c)^2-1},
\]
从而 \(d(b,c)≤d(a,b)+d(a,c)\) 和 \(|d(a,z)-d(b,z)|≤d(a,b)\)。这里没有调用 Mathlib 中不存在的 CAT(0) 均值定理，也没有证明一般 Hadamard 空间、一般流形或存在性。

**2. 严格中点下降与 Fréchet 唯一性。** 对 \(a\ne b\)，令 \(L=d(a,b)\)、\(s=\sqrt{2(q(a,b)+1)}=2\cosh(L/2)\)、\(m=(a+b)/s\)。则 \(m\) 位于上叶面、\(d(a,m)=L/2\)，且对任意样本点 \(z\) 有
\[
q(m,z)=\frac{q(a,z)+q(b,z)}{s}.
\]
令 \(A=d(a,z),B=d(b,z),M=(A+B)/2,\delta=(A-B)/2\)。由和差化积、\(|\delta|≤L/2\) 与 \(\cosh\delta≤\cosh(L/2)\) 得 \(d(m,z)≤M\)。当 \(A\ne B\) 时，\(M^2<(A^2+B^2)/2\)；当 \(A=B\) 时，\(\delta=0\) 且 \(L>0\) 给出 \(q(m,z)<\cosh A\)，故 \(d(m,z)<A\)。因此对每个 \(z\) 都有严格不等式
\[
\boxed{d(m,z)^2<\frac{d(a,z)^2+d(b,z)^2}{2}.}
\]
对有限索引集、\(w_i≥0\) 且至少一个 \(w_{i0}>0\)，加权能量 \(E_w(m)=\sum_iw_id(m,z_i)^2\) 满足 \(E_w(m)<(E_w(a)+E_w(b))/2\)。若 \(a,b\) 都是全局最小点，则 \(E_w(a)≤E_w(m)\)、\(E_w(b)≤E_w(m)\)，与上式矛盾，故 \(a=b\)。`frechet_unique` 另给非空有限样本、全权重 1 的直接形式。**只证至多一个全局最小点，不证最小值存在、迭代收敛、闭式均值或任意连续分布；全零权重时所有点能量均为 0，唯一性为假。** C126 的两点反例仍成立且不矛盾：它比较的是固定原点切空间算术均值与另一可行点，不是这里的流形中点。

**3. Ganea 模型与最优性的准确含义。** Ganea 使用 Poincaré 球的**欧氏半径** \(r=\|x\|\in(0,1)\)，不是 C128 的 Lorentz 空间半径。令 \(R=d_{\mathbb D}(0,x)\)、\(\sinh R=2r/(1-r^2)\)，并定义
\[
h(r)=\frac{r}{1-r^2}\sin\widetilde\psi(r).
\]
论文 Theorem 3 的结论是嵌套传递推出 \(h\) 非增；Theorem 3/4 的“最优”是在固定 \(\epsilon= r_{\min}\) 与 \(K=h(\epsilon)\) 下令 \(h(r)\equiv K\)，得到
\[
\boxed{\psi_K(r)=\arcsin\!\left(\frac{K(1-r^2)}{r}\right),\qquad r≥\epsilon,}
\]
并要求 \(K≤\epsilon/(1-\epsilon^2)\)。等价地，最小允许半径为
\[
\epsilon_{\min}(K)=\frac{2K}{1+\sqrt{1+4K^2}},\qquad 0<\epsilon_{\min}<1.
\]
C129 已证该阈值等价、闭形式在定义域内可达且 \(h(r)=K\)，并在 \(h(r)≤K\)、\(0≤ψ≤π/2\) 下证明 \(\psi≤\psi_K(r)\)，所以它确是逐点最大 aperture。固定 \(K,\epsilon\) 时，若要求 \(h(r)=K\)，等号形式唯一。

**4. 已形式化的正弦律核心。** 对 \(O,a,b\)，记 \(r_a=\|a_s\|=\sinh R_a\)、\(Q=q(a,b)^2-1\)、\(D^2=r_a^2r_b^2-(a_s\cdot b_s)^2\)。C128 的共同恒等式给出
\[
\sin^2 e_a=\frac{D^2}{r_a^2Q},\qquad
\sin^2 e_b=\frac{D^2}{r_b^2Q},
\]
其中 \(e_a,e_b\) 是 C128 的径向—弦外角。因此
\[
\frac{\sin e_a}{r_b}=\frac{\sin e_b}{r_a}.
\]
在 Ganea 证明所用的角度序关系 \(\psi_b≤\angle yx'b≤π/2\)、\(\angle Oxx'=π-\psi_a\) 下，\(\sin\psi_b≤\sin\angle yx'b\)、\(\sin(π-\psi_a)=\sin\psi_a\)，于是
\[
\sin\psi_b\,\sinh R_b≤\sin\psi_a\,\sinh R_a,
\]
再由 \(\sinh R=2r/(1-r^2)\) 得 \(h(r_b)≤h(r_a)\)。`poincareSinhRadius_eq_sinh` 另证 \(2r/(1-r^2)=\sinh(2\operatorname{artanh}r)\)。

**5. 尚未形式化的 Ganea 部分。** 上述角度序关系目前是 `ganea_transitivity_step` 的显式前提，不是从完整锥定义自动推出的定理。仍未证明：(i) 对任意 \(r<r'\)，存在半径 \(r\) 的点 \(x\) 和半径 \(r'\) 的锥边界点 \(x'\)（论文用单位速度边界测地线连续性和边界极限，Eq. 53/57）；(ii) Lemma 2 的 \(\psi≤π/2\) 及 Appendix E/F 中角度等式/不等式的完整综合；(iii) Theorem 4 的充分性，即闭形式锥满足全局嵌套包含；(iv) Theorem 5 的 Poincaré 角公式、锥隶属判定与训练 hinge。故本轮**不能宣称 Ganea 完整最优锥定理已全部 Lean 验证**。论文附录确实给出了 Theorem 3 的正弦律证明概要，但 Theorem 4 正文只说证明类似 Theorem 3；C129 没有把“类似”当作机器证明。

**6. 边界与后续门禁。** 所有结论均为精确实数几何，不涉及 token \(n\)、W/B、EMA、DDP、checkpoint、梯度或 B=1 统计；没有生产代码或默认值变化。未来若实现锥损失，仍需单独证明隶属/ hinge 零集、近原点与 \(q=1\) 旁路、数值稳定性、真实 autograd、小 batch 与 GPU 开销，并先通过几何分诊，不能由唯一性或 aperture 最优推出语义蕴含、传递学习、反塌缩、检索改善或训练收敛。Lean 证据：`Encoder/HyperbolicMeanAndConeOptimality.lean`；C128 的 `exterior_identity` 仅由私有改为同项目可复用公开定理，公式未变。

<a id="sec-2.2.16-c128"></a>
**C128. 一般 Lorentz 锥角、近原点边界与移动参考点/传输前提（DEV；Lean 有限命题已过；未实现训练）。** 本节承接 C126 的双曲几何分诊，只定义有限维实数 Lorentz 模型并证明几何恒等式、定义域和反例；不修改当前欧氏 \(Z\)、M̄、损失、配置或默认值。编号 C128 用于避开已由序列均值 FIFO 使用的 C127。

**1. 曲率约定与外角。** 取 \(c>0\)、\(x=(x_s,x_t)\in\mathbb R^d\times\mathbb R\)，叶面为
\[
c(x_t^2-X)=1,\qquad X=\|x_s\|_2^2,\qquad x_t>0,
\]
并定义
\[
\langle p,q\rangle_L=p_s\cdot q_s-p_tq_t,\qquad
q(x,y)=-c\langle x,y\rangle_L=c(x_ty_t-x_s\cdot y_s).
\]
记 \(r_x=\sqrt X\)、\(Y=\|y_s\|^2\)、\(Z_s=x_s\cdot y_s\)、\(N=y_t-qx_t\)。候选外角余弦为
\[
\boxed{\cos e=\frac{N}{r_x\sqrt{q^2-1}}.}
\]
这里分子**不含**额外 \(\sqrt c\)；\(\sqrt c\,r_x\) 只出现在下文独立的半角尺度公式中。核心恒等式为
\[
\boxed{X(q^2-1)-N^2=c(XY-Z_s^2).}
\]
由空间 Cauchy–Schwarz \(Z_s^2≤XY\) 得 \(N^2≤X(q^2-1)\)。因此在 \(c>0\)、两点位于上叶面、\(X>0\)、\(q>1\) 时，\(|\cos e|≤1\)，且 `arccos` 构造的角满足 \(\cos e=\mathrm{extCos}\)。

**2. 这确实是切空间夹角，不只是代数比值。** 令 \(u=y-qx\) 为 \(x\) 处的弦切向量，\(R_x=(\sqrt c\,x_t x_s/r_x,\sqrt c\,r_x)\) 为径向单位切向量。Lean 证明
\[
\langle x,u\rangle_L=0,\qquad
\langle u,u\rangle_L=\frac{q^2-1}{c},\qquad
\langle R_x,R_x\rangle_L=1,
\]
以及
\[
\langle R_x,u\rangle_L=\frac{N}{\sqrt c\,r_x}.
\]
所以在 \(q>1,r_x>0\) 时
\[
\frac{\langle R_x,u\rangle_L}
{\sqrt{\langle u,u\rangle_L}}
=\frac{N}{r_x\sqrt{q^2-1}}=\cos e.
\]
这证明了“径向方向—弦方向”的切空间余弦解释；**没有**证明 Ganea 最优锥定理、锥的最优性、一般流形上的测地线/Fréchet 唯一性、语义蕴含或传递闭包。

**3. 原点与重合边界。** 当 \(r_x=0\) 时，\(x_s=0\)、\(x_t=1/\sqrt c\)，径向方向不存在；由 Cauchy–Schwarz 得 \(Z_s=0\)，并由叶面关系得 \(N=0\)，同时外角分母为 0。Lean 的实数除法是全量化的，故 `extCos` 会算出 0；这**不是**“原点外角为 \(\pi/2\)”的几何定理，而是必须显式拦截的 `UNDEFINED_ORIGIN`。同理 \(q=1\) 时 \(q^2-1=0\)， Lean 证得 \(N=0\)、分母为 0、\(\langle u,u\rangle_L=0\)；包括 \(x=y\) 的重合情形（`qdist_self_of_onSheet` 证明 \(q(x,x)=1\)），但此处不反推证明 \(q=1\Rightarrow x=y\)。实现若使用这些量，必须在 \(r_x≤\epsilon_r\) 或 \(q≤1+\epsilon_q\) 时返回未定义/无效，而不能依赖 `0/0=0`。

**4. 近原点半角与安全半径。** 对候选尺度参数 \(K>0\)，对半空间半径 \(r>0\) 定义
\[
A(r)=\arcsin\!\left(\min\left\{1,\frac{2K}{\sqrt c\,r}\right\}\right),
\]
并显式补充 \(A(0)=\pi/2\) 作为钳制后的连续延拓。Lean 证明 \(r≥0\) 时 \(0≤A(r)≤\pi/2\)，且 \(r_1≤r_2\) 时 \(A(r_2)≤A(r_1)\)（原点为最大端点）；当 \(0<r≤2K/\sqrt c\) 时 \(A(r)=\pi/2\)，而原点由单独定理得到同一值。因此近原点不是“锥变窄”，而是**锥退化为半空间/角度饱和**，角度无法再提供区分。若 \(0<a_{\max}<\pi/2\)，定义
\[
r_{\rm safe}=\frac{2K}{\sqrt c\,\sin a_{\max}},\qquad r≥r_{\rm safe}\ \Longrightarrow\ A(r)≤a_{\max}.
\]
\(a_{\max}=0\) 不在定理内，且 \(\sin a_{\max}\to0^+\) 时所需半径发散。这里只证给定 \(K\) 的函数阈值，不证明 \(K\) 的语义、最优值、数值估计或训练收益。

**5. 平行传输：公式等距与失效前提。** 这里只把下式称为“代数平行传输公式”；Lean 证明其切向性和 Lorentz 等距，不证明联络、测地线或全局平行传输的存在唯一性。对 \(q>1\)，使用
\[
T_{x\to y}(u)=u+\frac{c\langle y,u\rangle_L}{q+1}(x+y),\qquad q=-c\langle x,y\rangle_L.
\]
在 \(c\neq0\)、\(\langle y,y\rangle_L=-1/c\) 等已列前提下，任意输入的结果满足 \(\langle y,T(u)\rangle_L=0\)；若另有 \(x,y\) 的叶面恒等式且 \(u,v\in T_x\)，则
\[
\langle T(u),T(v)\rangle_L=\langle u,v\rangle_L.
\]
所以**平行传输本身不是失效点**。失效的是：(i) 未把不同基点的向量统一到同一坐标系便直接相加、平均或构造协方差；(ii) 丢掉 \(u\in T_x\) 前提却仍声称保范数；(iii) 把公式用于 \(c=0\) 或 \(q=-1\) 等域外情形。\(c=0\) 与 \(c(x_t^2-X)=1\) 矛盾，\(q+1=0\) 则使该公式分母为零；\(q>1\) 明确排除它。

**6. 移动参考点与非切输入的显式反例。** 取 \(c=1,d=2\)，\(x=(\sinh a,0,\cosh a)\)、\(y=(0,\sinh b,\cosh b)\)，径向切向量为 \(u=(\cosh a,0,\sinh a)\)、\(v=(0,\cosh b,\sinh b)\)。Lean 证明 \(u\in T_x\)、\(v\in T_y\)，但 \(b>0\) 时 \(v\notin T_x\)，且 \(\langle x,v\rangle_L=-\cosh a\sinh b\neq0\)。进一步，对任意 \(u\in T_x\)，未传输的 \(u+v\notin T_x\)。在 \(a=b=\log2\) 时，空间坐标点积为 0，而 Lorentz 内积为 \(-9/16\)。故不能把不同基点的 ambient/切坐标直接拼接为同一个均值或 Gram 矩阵。另取 \(x=O,y\) 的 \(q=5/4\)、非切输入 \(u=x\)，传输前后 \(\langle u,u\rangle_L=-1\)，而 \(\langle T(u),T(u)\rangle_L=1/9\)；这不与切输入等距定理矛盾，只说明前提不可省略。

**7. Lean、统计与 GPU 边界。** `Encoder/LorentzConeTransport.lean` 已注册到 `LeanMath.lean`，单文件无警告通过，`lake build LeanMath` 全量成功；关键定理包括 `radial_chord_angle_cos_eq_extCos`、`extNum_sq_le_den_sq`、`extCos_abs_le_one`、`extNum/extDen` 的原点与 \(q=1\) 退化、`halfAperture_*`、`safeRadius`、`transport_tangent`、`transport_preserves_lorentz`、`untransported_add_not_tangent_at_pointX` 与 `transport_non_tangent_norm_counterexample`。没有 `sorry`/`admit`/新增 `axiom`。本节不涉及 token 行、\(n\)、W/B、EMA、DDP、checkpoint 或梯度累积，也没有 B=1 训练稳定性、resume 或 GPU 性能结论。未来若实现逐点几何，单点对为 \(O(d)\)、全部点对朴素为 \(O(B^2d)\)，近原点/近 \(q=1\) 的 fp32/bf16 稳定性、epsilon、clamp、可微性和三档显存吞吐均须单独测试；不得把本节实数等式当作已可训练的锥损失或语义蕴含证明。

<a id="sec-2.2.16-c126"></a>
**C126. 固定原点切空间谱矩与 Fréchet 均值区别（DEV；Lean 有限命题已过；未实现训练）。** 本节承接双曲几何分诊，不修改当前欧氏 \(Z\)、M̄、损失或默认配置。取曲率 \(-1\) 的 Lorentz 平面 \(\mathbb H^2\) 仅用于反例；一般 \(d,c>0\) 的固定原点切空间定义见前一轮方案。关键纪律是：**先把所有点映射到同一个 \(T_O\mathbb H\)，再使用欧氏矩代数；不能把这些公式直接用于流形均值、移动参考点、平行传输坐标、EMA 混合矩阵或 Lorentz ambient 坐标。**

**固定坐标的谱与秩。** 令 \(u_{gj}=\Log_O z_{gj}\in\mathbb R^d\)，\(N_g>0\)、\(N=\sum_gN_g\)，\(\mu_g\) 与 \(\mu\) 为算术均值。复用既有 \(W=\sum_{g,j}(u_{gj}-\mu_g)(u_{gj}-\mu_g)^\top\)、\(B=\sum_gN_g(\mu_g-\mu)(\mu_g-\mu)^\top\) 和 \(C=\sum_{g,j}(u_{gj}-\mu)(u_{gj}-\mu)^\top\)，则 \(C=W+B\)，且 \(\operatorname{rank}W≤\min(d,N-G)\)、\(\operatorname{rank}B≤G-1\)（非空组）。这些结论来自 `GroupedDispersion` 与 `RankDeficiencyMemory`，C126 只作 `u=Log_O z` 的实例化，不声称 Log 映射保持欧氏距离或协方差。固定 \(O\) 时 Chan 合并与 EMA 仍是同一向量空间中的代数；更换 \(O\) 后不得直接拼接旧矩。

**PR 边界。** 若 \(T=\operatorname{tr}\Sigma\)、\(S=\|\Sigma\|_F^2\)，则 \(\operatorname{PR}=T^2/S\)。对 \(a>0\)，\(T(a\Sigma)=aT\)、\(S(a\Sigma)=a^2S\)，故 PR 不变。Lean 另证四维 \(\Sigma=\epsilon I\) 时 PR=4 而 \(T=4\epsilon\)。所以 PR 不能替代迹/std/escape 能量约束，也不能把高 PR 解释为已排除低能量塌缩。

**切空间算术均值不是 Fréchet 均值：显式反例。** 在 \(\mathbb H^2\) 中用 \(q(p,x)=-\langle p,x\rangle_L=\cosh d(p,x)\)。令 \(L_2=\log2\)，\(x,y\) 的径向参数均为 \(10L_2\)、方向分别为 \((3/5,4/5)\) 与 \((3/5,-4/5)\)，\(t\) 的径向参数为 \(6L_2\)、方向 \((1,0)\)，\(m\) 的径向参数为 \(L_2\)、方向 \((1,0)\)。由 \(\Log_O(\hyper(k,v))=kv\)，\(x,y\) 的第一坐标均为 \(6L_2\)、第二坐标互为相反数，所以其固定原点切空间算术均值正是 \(t\)。但精确有理双曲函数值给出 \(q(m,x)<q(t,x)\)，并由对称性得到 \(d(m,x)=d(m,y)\)、\(d(t,x)=d(t,y)\)，从而
\[
E(m)=\frac{d(m,x)^2+d(m,y)^2}{2}<E(t).
\]
因此 \(t\) 不满足全局两样本 Fréchet 最小化条件。这里没有证明一般 Fréchet 均值的存在性、唯一性、迭代算法或闭式；也没有证明所有切空间均值在所有数据上都不同。结论仅是：**在这个合法两点配置上，二者确实不同**，故不能把 \(\Log_O\) 后的算术均值称为流形 Fréchet 均值。

**Lean 证据与未覆盖项。** `Encoder/TangentSpectralFrechet.lean` 已通过 `lake env lean` 单文件检查，并注册到 `LeanMath.lean`；定理包括 `tangent_total_eq_within_add_between`、`tangent_within_rank_le`、`tangent_between_rank_le`、`pr_scale_invariant`、`pr_does_not_control_trace`、`log_hyper`、`qdist_hyper`、`q_m_lt_q_t`、`tangent_mean_not_frechet_mean`、`directionCos_scale_pos`、`entailHinge_nonneg`、`entailHinge_zero_iff` 与 `entailHingeSq_zero_iff`。没有 `sorry`/`axiom` 占位。尚未形式化：一般维数/曲率的 Log 公式与近原点数值稳定性、任意流形 Fréchet 均值定理、Chan/EMA 的跨参考点状态迁移、传递闭包或非蕴含负例语义。C128 已补一般 \(c,d\) 的外角/切向恒等式、近原点半角、平行传输等距及“未传输坐标不能直接相加”的反例，但没有补 Log 公式或跨参考点 EMA 的精确迁移算子。**因此蕴含损失目前仍只是数学提案，不能声称 Lean 已验证。** 下一步若实现锥目标，需单独完成损失零集/梯度与 CPU 数值边界测试；几何分诊仍按预注册的欧氏/距离/角度/锥对照，不直接改生产 \(Z\) 或 M̄。

<a id="sec-2.2.16-c124"></a>
**C124. 序列均值子空间目标的 INVALID 与记忆规则（DEV 契约；Lean 阈值已过；固定秩/完整 Chan 记忆尚未实现；adaptive 精确行 FIFO 见 C127）。** 承接 C118。这里的 \(G\) 只表示**非空、完整、等权序列均值 \(m_g\) 的个数**，不是有效 token 行数 \(N\)、图像 patch 数或 microbatch 数；\(r\) 是固定目标秩/投影维数，\(d\) 是共同 Z 维数。规则适用于 sequence-mean/between 协方差及其随机投影 \(P^\top\Sigma_PP\)，不适用于 `token_global`（秩帽 \(N-1\)）或 `token_within`（秩帽 \(N-G\)）。若使用序列加权 between \(C_B\)，还必须另行保留 \(n_g\)、全局均值和 Chan 项，不能直接套用等权 \(C_P\)。

**1. 两层有效性，禁止混同。** 对 \(G>0\)，等权均值的中心化未缩放 Gram 满足
\[
\operatorname{rank}C_P\le q_{\rm alg}:=\min(d,G-1).
\]
因此“矩阵数值可计算”与“固定 \(r\) 维目标有效”分开：

- `DESCRIPTIVE_OK`：\(G\ge1\)、均值/协方差有限、\(T=\operatorname{tr}\Sigma>0\)。此时可记录 \(G,q_{\rm alg},r_{\rm report}=\min(r,q_{\rm alg})\)、PR/top1/rank99 与负谱；即使 \(G≤r\) 也可描述低秩谱，但必须同时报告 `rank99/r`、`rank99/q_alg` 和 `rank_cap_reached=true`，不得称为 \(r\) 维满秩健康。
- `TARGET_VALID`：固定秩目标要求
  \[
  \boxed{2≤r≤\min(d,G-1)\quad\Longleftrightarrow\quad 2≤r≤d,\ r+1≤G.}
  \]
  \(r≥2\) 是现有 PR 铰链至少需要两个方向的额外条件；\(r≤G-1\) 是代数可达条件，不是独立样本充分性或统计显著性。
- `INVALID_RANK_CAP`：\(r>q_{\rm alg}\)。损失必须精确旁路为连接当前输入/参数的零，不得把 \(r\) 静默改成更小值后仍按固定 \(r\) 记录；`loss_active=0`、`reason=INVALID_RANK_CAP`、`G,r,q_alg` 必须写入 info/stats。
- `INVALID_G_LT_2`：\(G<2\)（包括严格 B=1/g=1 的每步窗口）；`q_alg=0`。`INVALID_TARGET_RANK`：配置 \(r<2\) 或 \(r>d\)，应在配置校验阶段拒绝，而不是训练中悄悄截断。
- `INVALID_ZERO_TRACE`：\(G≥2\)、秩帽足够但 \(T≤\epsilon\) 或非有限；不得 clamp \(T\) 后制造健康 PR，也不得把零损失称为健康。`INVALID_NONFINITE`：任一参与行非有限；返回连通零只限于该诊断/损失项，不是全训练 NaN 恢复。

当多个条件同时不满足时，reason 优先级固定为：`INVALID_TARGET_RANK`（配置）→ `INVALID_MEMORY_ABSENT/INCOMPLETE/PROJECTION_MISMATCH/STALE/WARMUP`（记忆）→ `INVALID_NONFINITE` → `INVALID_G_LT_2` → `INVALID_RANK_CAP` → `INVALID_ZERO_TRACE`；全部通过才是 `TARGET_VALID`。`DESCRIPTIVE_OK` 是独立的观测状态，可与任一 target 跳过原因并存；`q_alg=0` 时不计算 `rank99/q_alg` 等比值。

**2. 自适应秩是显式不同模式。** 若配置 `rank_mode="adaptive"`，可令
\[
q=\min(r_{\max},d,G-1),
\]
并将目标中的 \(r\) 替换为 \(q\)；只有 \(q≥2\) 且 \(T>0\) 时激活。此时 \(G≤r_{\max}\) 不再必然无效，但必须记录 `rank_mode=adaptive`、`r_max`、`q` 和 `q+1≤G`，不能宣称仍是固定 \(r_{\max}\) 维目标。C103 的现有实现使用 \(r=\min(d,G-1)\)，实质上是 adaptive 模式并额外要求 \(r≥2\)；本契约不追溯改变其数值、默认关闭状态或历史报告，只要求未来日志补齐 reason code 与两种 rank 的区别。

**3. window 记忆：只用于本 optimizer step，不跨 step。** 对 B=1/g=4，第 \(k\) 个 microbatch 只可读取本 step 先前块 detach 的序列均值 \(H_k\)，当前块 \(K_k\) 保留梯度；\(G_k=|H_k|+|K_k|\)，逐块重新计算等权均值/协方差。每 step 开始清空，optimizer step 后不保留，resume 从空 window 开始，不恢复上一 step 的临时行。当前块为空、全 pad 或无完整序列时不得增加 \(G\)；完整序列不得跨 microbatch/rank 拼接。DDP 首轮保持 rank-local，不跨 rank 收集均值或乘 world size。前缀统计不是完整 \(G=gB\) 窗口的统计，报告必须记录每个 active prefix 的 \(G,q\)，不能只看 step 末最后一块。

**4. 跨 step 记忆：只能使用独立的有限行/精确 Chan 状态。** 若未来要在严格 B=1/g=1 或 \(G<r+1\) 时提供更多序列，必须显式启用新的 `sequence_mean_bank`，不能默认延长 C103 的 window。其最小状态按模态和投影/空间身份保存：
\[
(G,\ \mu_P,\ C_P,\ \mathcal Q,\ \text{step},\ \text{last_update_step},\ \text{oldest_update_step},\ \text{complete}),
\]
其中 \(G\) 为整数序列数，\(\mu_P,C_P=\sum_g(m_g-\mu)(m_g-\mu)^\top\) 为等权未缩放均值和 Gram；\(\mathcal Q\) 的每项为 `(detach(m_g), update_step)`，并据此维护 `oldest_update_step`，`step`/`last_update_step` 用于 resume 一致性。所有 step 均指 optimizer step，不是 microbatch 序号。新行在 backward 后 detach 入库；当前步参与损失的历史行全部 detach，只有当前块可微。

- **容量与陈旧度先于目标有效性。** 设 `G_min=r+1`、`G_max` 为预先声明的容量，`max_age_steps` 为最大允许年龄。只有 \(G≥G_min\)、所有必需状态 `complete=True`、投影身份/维度匹配，且 `current_step−oldest_update_step≤max_age_steps` 时才允许固定 \(r\) 目标。超龄行必须先从 FIFO 精确淘汰并重算 \(G,\mu,C\)；淘汰后 \(G<G_min\) 则返回 `INVALID_MEMORY_WARMUP`。无法精确淘汰/重建且继续保留旧行时返回 `STALE_MEMORY`，不得只看 `last_update_step` 掩盖最旧行。其他失败返回 `INCOMPLETE_MEMORY` 或 `PROJECTION_MISMATCH`。不能用旧 step 数伪装成当前独立样本，也不能因历史 \(G\) 足够而忽略分布漂移。
- **精确合并。** 两个不相交有限行集合用 Chan 合并：\(G=G_1+G_2\)，\(\mu=(G_1\mu_1+G_2\mu_2)/G\)，\(C=C_1+C_2+\frac{G_1G_2}{G}(\mu_1-\mu_2)(\mu_1-\mu_2)^\top\)。丢弃 FIFO 最旧行时也必须用精确减法/重建，不得直接把 EMA 衰减后的 \(C\) 当成剩余行 Gram；若无法证明精确移除，就在每次丢弃后从保留行重算，或将整个 bank 标记为 `APPROXIMATE_HISTORY` 并禁止固定秩/无偏解释。
- **resume。** 若启用并保存该 bank，必须持久化整数 \(G,\mu,C\)、FIFO、step/age、投影身份、容量和 `complete`；加载时校验 schema、维度、有限性、\(0≤G≤G_max\)、FIFO 长度与 \(G\) 一致。旧 checkpoint 没有该字段时状态为 `ABSENT`，从空开始并返回 `INVALID_MEMORY_ABSENT`，不得用现有 token 总矩 \(C\)、W/G 或 EMA 状态反推等权序列均值。若不保存，则 resume 后只能冷启动，且本 step 不得沿用旧 \(G\) 解锁目标。
- **不跨 rank 隐式合并。** 若未来支持 DDP，必须在同一时刻 gather 完整序列均值并明确 \(G\) 是 global 还是 rank-local；不能先各 rank 计数再假定行独立，也不能重复计入 FIFO。

**5. EMA 不是有限 \(G\) 记忆。** `ema_fast/slow` 的 \(N_\alpha,G_\alpha\) 是指数加权的分数计数，\(C_\alpha,W_\alpha,B_\alpha\) 是历史混合矩阵，不是某个有限序列集合的精确等权 Gram。禁止 `int(G_alpha)`、`ceil` 或 `round` 后套用 \(r+1≤G\)，也禁止从 EMA-B 的秩或负谱反推当前 \(q_{\rm alg}\)。EMA 只能用于漂移/健康诊断；若要作为训练输入，需另立数学提案，明确加权目标的有效秩、尺度、陈旧度、梯度和恢复语义，并重新过 Lean/实验门禁。

**6. 梯度、尺度与验收边界。** 即使 `TARGET_VALID`，也只说明存在足够的代数方向，不保证当前编码器参数梯度非零、token 独立、估计低方差、跨模态对应或反塌缩。历史行 detach 使当前块梯度只经当前均值和当前中心化项回传；\(G\) 很小、长度相关或均值漂移大时，协方差仍是高方差描述。任何实现都必须记录逐模态 `G,q_alg,r,mode,reason,T`、有效/跳过 microbatch 数和 memory age，并验证 B=1/g=1（window 必旁路；只有显式启用且预热的跨 step bank 可激活）、B=1/g=4 前缀、空/全 pad、零迹、非有限、FIFO 丢弃/恢复、旧 ckpt 缺字段、DDP 未支持时显式失败。Lean `SequenceMeanMemoryContract.lean` 已证 \(2≤r≤\min(d,G-1)\) 的等价阈值、\(G≤r\) 无效、\(r<G\) 及 \(G=4,r=16\) 反例、\(G=17,r=16\) 与 \(G=4,q=3\) 可满足；不证明 Chan/FIFO/autograd/EMA/统计独立性/收敛或收益。

<a id="sec-2.2.16-c127"></a>
**C127. adaptive C103 的精确序列均值行 FIFO（DEV；Lean/CPU 已过，默认关闭；只做短预检，未证明收益）。** 这是 C124 第2–4节的一个**有限范围实现**，不是完整固定秩契约，也不是 C103 百步失败配方的延长或调权。离线可行性审计先读取 C118 的固定 checkpoint eval 特征，在容量 \(C\in\{4,8,16,32\}\)、stride4 的伪 FIFO 中得到：\(G=32\) 时 rank99 中位约27–29、仍接近 \(G-1\) 秩帽，文本 top1 energy 约0.31–0.38；不同容量/窗口的谱可计算，但该数据流不是 optimizer step，不能推断训练陈旧性、 encoder drift、独立样本充分性或配对收益。

**1. 目标窗口与梯度。** 对模态 \(m\)，每条有效序列产生一个 masked mean \(u_{m,b}\in\mathbb R^d\)。在第 \(t\) 个 optimizer step 的第 \(k\) 个 microbatch，令 \(K\) 为当前块有效行数、\(H\) 为允许读取的已提交历史与本 step 更早 detach 前缀行数，实际窗口 \(G=K+H\)。仍使用 C103 的等权
\[
\mu_P=\frac1G\sum_{j=1}^G u_j,\qquad
C_P=\sum_j(u_j-\mu_P)(u_j-\mu_P)^\top,\qquad \Sigma_P=C_P/G,
\]
以及 adaptive 秩 \(q_{\rm alg}=\min(d,\max(G-1,0))\)、\(r=q_{\rm alg}\)（测试外部 `r_cap` 只可额外缩小 \(r\)，不改变 \(q_{\rm alg}\) 的记录）和
\[
L_P=\begin{cases}
[S/T^2-1/r]_+^2,&r\ge2,\ T>\epsilon,\ \text{所有行有限},\\
0,&\text{其他已声明的无效条件}.
\end{cases}
\]
当前块 \(u_{j}\) 保留梯度；所有已提交行与本 step 更早行 detach。由于 \(\mu_P\) 与 \(C_P\) 对整个 \(H\cup K\) 重新计算，当前块的梯度包含其对均值和所有中心化行的影响；历史行只是常数。它不是“只对当前行各自去均值”的损失，也不是完整 \(G=gB\) 窗口在 step 末的一次反向。

**2. 行级容量与当前块不可分割。** `pooled_mean_pr_memory_capacity=C` 按**序列行**计数，而非按 microbatch 块数计数。若 \(K\le C\)，只保留最新的 \(H_{\rm use}\le C-K\) 行历史，故 \(G\le C\)；历史顺序为“已提交 FIFO 的旧→新，再本 step 前缀的旧→新”，尾部截断保留最新行。若 \(K>C\)，不拆分、不丢弃可微当前块，而令 \(H_{\rm use}=0\)、\(G=K>C\)，并记录 `capacity_overflow=K-C`。因此“容量是硬上限”只在 \(K\le C\) 时成立；B>1 或单个有效块超过 C 时必须读 overflow，不能仍声称 \(G\le C\)。optimizer step 完成后，pending 的所有当前行一次性合并并传到 CPU；任一坐标非有限的行不进入持久 FIFO，并由 `invalid_committed` 计数，本 step 临时前缀与 C103 的本项连通零/原因码行为不变。有限行随后按行裁剪到最新 C 行；未成功执行到提交点的 microbatch 不入库。这里“成功”指训练循环已执行 `optimizer.step()`；实现没有检查所有 optimizer 的内部跳过/溢出状态，若未来加入会跳过更新的 optimizer，必须把提交绑定到真实更新成功标志。

**3. 年龄、eval 与 resume。** 每行保存自己的整数 update step \(s_j\)。若 `max_age_steps=A>0`，在当前 step \(t\) 仅保留 \(t-s_j\le A\) 的行；\(A=0\) 表示不额外按年龄淘汰，但容量仍生效。年龄淘汰只在训练前向发生；eval/forward-only 读取同一份已提交历史的临时副本，不淘汰、不写 pending、不读取本 step 临时前缀，也不把描述性谱加入 total。恢复时校验 schema、维度、行数与 step 单调/不晚于 resume step；非空状态的 max-age 必须一致，显式容量覆盖允许保留最新行并缩容，扩容则等待新行。旧 checkpoint 缺字段且旧容量为0时允许显式开启并从空 FIFO 冷启动；旧容量>0却缺状态则拒绝恢复。空的关闭状态允许首次启用。**当前实现不保存 \(\mu_P,C_P,\mathcal Q,complete\)，也不做 Chan 合并或精确减法**；它在每次损失中从保留的精确行重算 \(G,\mu,C\)，所以没有 EMA 分数计数、近似删除或 Chan 漂移，但代价是 \(O(Gd^2)\) 的 Gram 重算与 \(O(Cd)\) CPU 状态。

**4. Lean 与明确不证明的内容。** `SequenceMeanFifo.lean` 证明抽象自然数序列的：逐行 append 后大小不超过 C、非空容量增长、满队连续 step 的年龄上界、`maxAge≥C−1` 时新鲜、step gap 可使实际首行更旧；新增 `appendMany` 的 `appendMany_eq_min`/容量界，以及 `K≤C` 时 `windowSize≤C`、`K>C` 时不使用历史且 `G=K`。这些只是容量/年龄簿记，不证明真实时间戳恢复、行独立、同分布、encoder 漂移有界、Gram/PR 统计充分、autograd 正确、DDP 合并、优化稳定、语义配对或训练收益。DDP 首版显式拒绝；未定义跨 rank 去重、全局 \(G\) 或同步时刻。三档共用实现，无新增可训练参数或 GPU 算子；0.3B/d=256、C=16 时每模态持久状态至多16×256个 fp32 数（约16 KiB），但 checkpoint 以逐行 `[1,d]` block 保存，Python 对象和序列化开销另计；每 microbatch 的主要计算仍是 \(G\times d\) 中心化与 \(d\times d\) Gram，不能把“小状态”误解为零额外算力。1B/更大 C/B 需重新测显存、步时与磁盘。

**5. 验证范围与百步 A/B 裁决。** CPU 覆盖行级容量、B>1 多行时间戳、尾部截断设备一致、K>C overflow、eval 不淘汰、g=1 预热后跨 step 激活、g=4 前缀、年龄淘汰、空/非空恢复、缩容、旧 ckpt 冷启动、缺失非空状态拒绝、维度/配置校验、非有限行过滤和保存只含已提交行。最终437项 CPU 测试与 Lean 全量 build 通过；0.3B/B=1/g=4 的短预检及 checkpoint 恢复确认 G=16、满窗淘汰和跨进程恢复。

2026-12-09 随后在**当前代码**完成同 C66-LIF 初始化、seed42、C92 Entities 训练流的 C103 window-only 与 C127 C=16/A=10 两臂100步对照（B=1/g=4，w=0.1）。两臂 loss/grad 有限；后50步 loss 中位7.258→7.236、grad1.795→1.732、步时≈5.88→5.91 s，但 PR 贡献中位0.000220→0.000780。该增加同时来自更多微批激活与更大窗口，不是纯协方差窗口消融。held-out 8组 CE32 margin 的配对 bootstrap 区间全部跨0，source16 两协议也跨0；pooled i2t 0/32→1/32、t2i 1/32不变，五窗 region 无稳定改善且 positive−negative 仍全负；文本序列均值 PR6.726→5.896、top1 0.314→0.366，图像 PR/rank99 基本不变。故**不转默认、不扫 C/A/w、不延长、不扩大 B**；只否定此单初始化/seed 的百步配方，不否定所有跨 step 记忆、长度校正、固定秩或其他谱目标。A=10 未在本实验形成约束（oldest age=4），未检验长程 drift；训练数据流也不是逐样本严格复放。详见 [C130 报告](../experiments/2026-12-09_c130-sequence-fifo-ab/README.md)。

<a id="sec-2.2.16-c118"></a>
**C118. 固定随机子空间谱势的可估计性审计（DEV；纯只读；暂不实现训练目标）。** Sub-JEPA 建议把高斯约束从高维 ambient space 移到多个随机低维子空间。为检验它是否适合当前 B=1/g=4、文本短且强相关的 token 流，C118 在 C66-LIF/GELU step100、Flickr eval seed123 的连续64对上，固定 skip0/32、每窗32对、chunk G=4、\(r=4/8/16\) 和三个 QR 投影种子，分别计算 token_global、token_within 与 sequence_mean 的 PR/top1/rank99/PSD 审计；没有训练、改 M̄ 或按指标选择投影。

**有限样本口径。** 令 \(N\) 为有效 token 行、\(G\) 为序列数。三种中心化的代数秩帽分别为 \(N-1\)、\(N-G\)、\(G-1\)，再截断到 \(d\) 或投影维数 \(r\)；它们不是独立样本数或统计置信度。\(G=4\) 的序列均值至多3个中心化方向，故 \(r=4/8/16\) 的 rank99/r 中位仅0.75/0.375/0.1875；rank99/cap=1 只表示少数可用方向被使用，不是满 \(r\) 维健康。文本长度12–47，逐序列 PR/d 与长度的 Spearman 中位在 \(r=4/8/16\) 为+0.58/+0.60/+0.49，且 \(r=8/16\) 全部12个臂/窗/种子组为正；rank99 与长度的相关更强（\(r=16\) 中位+0.87），主要是秩帽机械效应。短/中/长分层的 PR/d 并非简单单调，\(r=16\) 长组不再继续升高，故不能用固定长度除法宣称消除偏差。同一窗口不同投影种子的 PR/d 极差中位约0.07–0.12、最大0.31–0.33，固定单投影有明显方向方差。

**与对齐指标的关系。** 288组逐序列几何—同 query CE32 的探索性 Spearman 中，PR/d 对 other−own margin 的中位约−0.03、对0-based rank0 约+0.06，方向随臂/窗/种子变化；rank99、top1 energy 与长度也无稳定关系。不能据此声称子空间谱能衡量或预测正确图文对应。由保存的 pooled 特征复算的余弦与历史 C66 在浮点误差内一致，排除了主要编码协议漂移；历史 rank 为1-based，报告严格计数为0-based，不能混用。

**裁决与边界。** 暂不实现“固定一个随机 \(P\) 的谱势百步训练”，不扫描 \(r\)/种子，也不据此否定所有子空间方法。只覆盖两个同构 ckpt、64个 eval 样本和预定三个 \(r\)，不覆盖训练分布、其他 step/seed、多投影平均、长度校正或跨 step 记忆。若继续，必须先区分三种统计单位，规定 \(G\le r\) 时序列均值 INVALID 或合法跨 step 记忆，建立长度/秩帽基线及多 \(P\) 聚合，并在第二数据流复现；任何新损失仍须先推导投影协方差的零集/尺度/梯度边界、Lean 核心命题、B=1/g=4 与固定 held-out 验收。详见 [C118 报告](../experiments/2026-12-09_c118-subspace-audit/README.md)。后续 C132 用同批真实特征做跨窗口只读反事实：文本长度线性模型仅解释均值能量约17–23%，前两主方向占42–51%；长度/top1/top2 去除提高 PR 但所有 pooled retrieval margin 区间跨0、长度相关跨窗变号，故不提出简单长度残差化或去主方向训练目标，也不把 PR 上升当配对收益；不否定独立 train 参考、非线性/位置/内容校正或 token 级方案，详见 [C132 报告](../experiments/2026-12-09_c132-pooled-confounds/README.md)。

<a id="sec-2.2.16-c139"></a>
**C139. `token_spectral` 的 PAC 模态门控解耦（DEV；先 Lean，再默认关闭接线；不预设收益）。** C134 日志显示早期文本谱核可高于图像（step5 \(L_T\approx2.19,L_I\approx1.14\)），但默认图像锚定 \(g_T=1-p\approx0.091\)，而 \(g_I=p\approx0.909\)。因此总谱标量仍主要由图像项决定。PAC-off 历史对照同时改变损失门控、new 组 \(3\times\) lr 与 shared 在 S2 的 \(0.1\times\) lr，不能识别这一耦合的独立作用；C139 只检验 `token_spectral` 的组合方式，不重复 PAC 全关实验。

**定义。** 令 \(L_I,L_T\) 为同一 `observe` 返回的 `calib⊕window` 谱核，\(w_s\) 为既有 `token_spectral_weight`，\(\lambda_I,\lambda_T>0\) 为 Adapt-M5 系数（关闭时均为1），\(p\in[0,1]\) 为 `pac_anchor_prob`。旧路径为
\[
S_{\rm PAC}=p\lambda_I L_I+(1-p)\lambda_T L_T,\qquad
L_{\rm tok}=w_s S_{\rm PAC}.
\]
新增布尔 `token_spectral_pac_ungated=False`；开启后仅改为
\[
\boxed{S_{\rm eq}=\tfrac12(\lambda_I L_I+\lambda_T L_T)},\qquad
L_{\rm tok}=w_s S_{\rm eq}.
\]
其他 `recon/cross/jepa/cross_pred/escape/align_higher/PSI`、PAC 学习率、课程阶段、DDP `world_size`、梯度裁剪、M̄ window/calib 和 resume 均不变；`token_trace*`、`token_mpr`、`token_corr`、within/position/pooled 不隐式跟随此开关。若未来要推广到这些项，必须逐项审查其既有 `escale/mscale/adapt_avg` 契约。

**有限标量命题。** 固定 \(p,\lambda\) 与同一前向，导数对参数是线性的：
\[
dS_{\rm PAC}=p\lambda_I dL_I+(1-p)\lambda_T dL_T,\qquad
dS_{\rm eq}=\tfrac12(\lambda_I dL_I+\lambda_T dL_T).
\]
当 \(p=1/2\) 时二者逐值、逐导数相同。对**仅文本侧可训练**且 \(\lambda_T=1\) 的参数（例如文本 head 的特定参数），\(dL_I=0\)，所以
\[
dS_{\rm PAC}=(1-p)dL_T,\qquad dS_{\rm eq}=\tfrac12dL_T.
\]
\(p<1\) 时新导数等于旧导数的 \(1/[2(1-p)]\) 倍；\(p=1\) 时旧文本导数为0而新导数为 \(dL_T/2\)。对仅图像侧参数，相应系数由 \(p\) 变为 \(1/2\)，在 \(p>1/2\) 时会减小。**对同时接收两路梯度的 shared/core 参数，\(dL_I,dL_T\) 可抵消，不能由标量系数推断其范数、余弦或 Adam 更新必增大。** 梯度裁剪与优化器状态也在后续改变实际更新。

**小 batch、状态与代价。** 开关不新增统计、队列、RNG、前向或 checkpoint 张量；B=1/g=1、B=1/g=4、B>1、空/非有限谱旁路与 DDP 通信顺序不变。历史仍 detach，只有当前块带梯度；各 microbatch 看到的 window 前缀和梯度累积归一化不变。resume 只保存该布尔标量。GPU 代价仅为两个标量的组合，无可测的额外 kernel 需求；三档模型共用同一实现。

**替代构造与停止条件。** 更直接的做法是提高 `token_spectral_weight`，但它同时放大图像与文本；C96 式独立文本权重又引入新的扫描变量。本开关保持总权重 \(w_s\) 不变，只改变模态间相对系数，因此是更窄的单变量检验。也可只给文本谱单独权重，但那会混合“解耦 PAC”和“调总尺度”，留到本假设被独立证据支持后再讨论。若固定 batch 文本参数梯度没有按上述方向变化、B=1 更新不稳定，或百步 held-out CE/source/pooled/谱没有跨窗口改善，则不转默认、不扫 \(p\) 的替代曲线/权重、不延长。即使文本谱或梯度上升，也不能据此声称跨模态配对、语义或整体反塌缩改善。

**Lean 范围。** `PacSpectralGate.lean` 证明 \(p=1/2\) 的恒等、两路导数差分、文本/图像单路 HasDerivAt 与 \(p=1\) 边界；不证明真实 autograd、共享参数梯度、Adam/裁剪、PAC 采样等价性、收敛、DDP、语义或训练收益。

**实现与百步结果（2026-12-10；默认仍 False，不转默认/不扫参）。** 开关已接线并通过5项 CPU 回归、Lean 全量 build 与2步真实 GPU 预检。C66-LIF step5 的4个固定真实 batch 上，ungated/PAC 的文本 head 谱梯度约5.48–5.49×、图像 head≈0.55×，与标量系数一致；但 shared core 和全参数范数降至约0.55–0.57×，验证了“共享两路不可由单路推断”的边界。随后 C130 control 配方、B=1/g=4、seed42、100步、GC=0 的两臂仅该布尔不同：8组 CE32 paired margin 与 source16 两协议的 bootstrap CI 全跨0，pooled 均1/32；held-out 文本序列均值 PR 6.02→8.30、top1 0.362→0.271，全局 token PR 7.75→8.04、rank99 56→59，图像基本不变。故只称局部文本几何改善，不称配对/整体反塌缩成功；不扫 p/权重、不文本专属化、不延长。两臂非严格同 RNG，单 seed/初始化，未做 fp32 完整复评、region、1B/DDP；详见 [C139 报告](../experiments/2026-12-09_c139-spectral-pac-ungate/README.md)。
<a id="sec-2.2.16-c117"></a>
**C117. 跨模态文本 CE 的 decoder 参数梯度投影（DEV；Lean/CPU/GPU预检已过，百步未通过，不转默认/不扫参）。** C115 显示固定16对中 decoder-only 可使 own/other CE 同降约3.64 nats，而 reader-only 的 CE 降幅很小却明显改变候选排序；C112 又显示 text decoder output-head 的 recon/cross 梯度并存。一个可证伪的窄假设是：跨模态 CE 对共享文本 decoder 的参数更新主要学习该文本目标的共同先验，可能与自重建/reader 的源排序目标相互干扰；若保留 reader/query 的完整 CE 梯度而只阻断该 loss 对 decoder 参数的更新，是否能让训练更集中于源条件排序。它不是“冻结整个 decoder”：自重建 CE、图像→文本以外的路径、其他损失和优化器状态不受这一投影影响。C32 曾冻结编码器和 decoder、只训练 reader，且没有完整生产 total/M̄/EMA；C117 仍训练其余模型并保留 decoder 自重建，因此不是同一实验，但 C32 未恢复候选排序的历史结果构成明确的先验反证，不承诺收益。

**定义。** 令 \(\theta_D\) 为文本 decoder 的全部参数，\(z=R_\phi(q,Z_I)\) 为 reader 输出，\(h=D_{\theta_D}(z)\)，\(L_{\rm XT}=\ell(h;Y)\) 为与旧路径完全相同的目标位置平均 CE。对跨模态 CE 这一损失项，在反传时把 decoder 参数梯度替换为
\[
g_D^{\rm XT}\longmapsto P_\delta g_D^{\rm XT}=(1-\delta)g_D^{\rm XT},\qquad \delta\in\{0,1\}\ \text{（首轮仅实现两端）};
\]
等价的函数计算是 \(h=D_{\operatorname{sg}(\theta_D)}(z)\)，其中 \(\operatorname{sg}\) 只停止 decoder **参数**梯度，不停止 \(z\)、位置、valid 或其他输入的梯度。于是
\[
\frac{\partial L_{\rm XT}}{\partial\theta_D}\text{ 被投影},\qquad
\frac{\partial L_{\rm XT}}{\partial z}
=\frac{\partial\ell}{\partial h}\frac{\partial D}{\partial z}
\]
保持不变，reader/query/图像 online 之外的共享参数仍按原计算图接收梯度。\(\delta=0\) 是旧路径，\(\delta=1\) 时 decoder 参数从 \(L_{\rm XT}\) 接收精确零梯度（包括 pos_embed、decoder backbone 和 LM head）；不是把 \(L_{\rm XT}\) 数值置零，也不是对 decoder 前向或 logits detach。

**小 batch、累积与实现边界。** 投影作用于每个 microbatch 的同一个 weighted `base["cross"]` 文本分量；随后仍按 `micro_loss/grad_accum` 反传，所以累积后的跨模态 decoder 梯度为 \((1-\delta)g_D^{\rm XT}\)，而自重建 \(L_{\rm RT}\) 的 \(g_D^{\rm RT}\) 不缩放。PAC 文本门 \(g_T\)、`cross_txt_weight`、DDP 和全局裁剪在投影之后按既有 total 规则作用；不得再二次乘门或把投影误写成整个 total 的系数。**当前投影只接入主 `cross_txt` CE，不覆盖 C1/C25/C100/C111 的辅助 other/zero CE；为避免范围误读，δ=1 与这些辅助项正权重同时开启会在配置校验中拒绝。** B=1/g=1、g=4、B>1、空 CE 目标和 resume 均无新增统计量、队列、RNG 或 checkpoint 状态；CLI 只保存标量 \(\delta\)。空目标的零 CE 仍走同一 decoder/head 前向，投影不改变其精确零连接。DDP 的梯度同步发生在 backward 后，故各 rank 本地投影后再归约；不声称验证了多卡数值。

**代价与替代。** `torch.func.functional_call` 以 detached parameter 字典执行同一模块，不复制模型、不增加塔/reader 前向，也不改变 SDPA/bf16/梯度检查点路径；相对旧路径主要是参数字典映射和函数调用开销，需 CPU 测试与远程短预检确认兼容。替代方案包括直接冻结 decoder（同时切断自重建，混淆更大）、只降低 `cross_txt_weight`（同时缩小 reader/query 梯度，C96 已未通过）、梯度反转/GRL（把方向变成最大化，数学目标不同且 C113 未授权）、按层投影（新增多个扫描变量）。因此先只检验 \(\delta=1\)，不扫 \(\delta\)、层、lr 或权重。

**Lean 与验收。** `CrossDecoderGradProjection.lean` 只证线性投影的 \(\delta=0\) 恒等、\(\delta=1\) 零、标量乘法与梯度线性，以及“只投影指定损失、不投影另一损失”的参数隔离；不证真实 `functional_call`/autograd、参数梯度非零、reader 可达性、优化、Adam、泛化、语义、反塌缩或收益。实现后须验证默认 \(\delta=0\) 与旧路径数值/梯度一致、\(\delta=1\) 时跨模态 decoder 梯度为零而 reader/query 梯度存在、自重建 decoder 梯度保留、空目标与非零 pad 正确、B=1/g=4 更新保存恢复和 resume 覆盖。百步若没有跨窗口 CE/source/pooled/region/谱改善，或训练/自重建退化，则不转默认；即使固定集 rank 改善，也不能直接声称生产泛化。

**实现预检与百步结果（2026-12-09；未通过）。** δ=0 已验证与普通 decoder 调用 logits/梯度一致，δ=1 时 pos/backbone/LM head 均无该交叉图参数梯度而输入梯度保留，独立自重建仍有非零 head 梯度；全量392项测试与Lean全量build通过。GPU首次预检因临时叶子 `requires_grad=False` 改变激活checkpoint重算边界而报元数据不一致，改为保持原参数 `requires_grad` 后通过，未关闭checkpoint；第二次因远程漏同步C116的 `model/cumulative_memory.py` 报 `mu` KeyError，补齐依赖后通过。最终0.3B/B=1/g=4两步预检成功。

C66-LIF step100→200、Flickr-only、seed42、schedule100，与C107 control同协议，唯一 intended 变量 δ=1。训练无NaN/OOM，step111–200 loss/grad/cross_txt/recon_txt中位≈6.889/1.409/5.224/5.163，control≈6.802/1.773/5.017/约5.0；但 grad 最大9.322（step172），control最大4.899，不能称稳定性改善。中位步时≈5.930 s、峰值显存≈6.364 GB，control≈5.849 s/5.993 GB，未做严格性能消融。固定held-out：8组CE32中唯一不跨0的配对区间为skip32/no-valid/context且方向恶化，Δmargin≈−0.00221、CI[−0.00387,−0.00056]；source16两协议margin增量CI跨0；pooled均1/32；五窗region全负且多数略差；rank99图/文161/47（control163/56），但文本PR 5.77（control6.99）、top1 energy升高，是更集中而非已证明的反塌缩改善。最终decoder head/pos相对C66明显漂移，符合自重建仍训练，不是全冻结。

裁决：**不转默认、不扫δ/层/lr/权重、不延长。** 只否定该单seed/初始化/100步完整生产配方，不证明所有decoder/reader解耦、部分层投影、其他step/seed、1B或DDP无效；不证明语义身份、泛化、反塌缩或收敛。详见 [C117 报告](../experiments/2026-12-09_c117-decoder-grad-block/README.md)。

<a id="sec-2.2.16-c116"></a>
**C116. M̄ 最终窗口口径、EMA 滞后与 W/G/B 只读审计（DEV；无新目标/Lean/默认变更）。** C114 的 on/off 训练日志暴露了统计口径混用：`token_std_*` 来自 `observe` 当时返回矩，`token_rank_r` 仅是 \(r=\min(d,n-1)\) 的容量上界，TensorBoard 每 step 又只保留最后 microbatch 的覆盖值；on 与 off 的 \(n\) 还分别是 window 前缀和当前块，不能据此比较最终窗口或 held-out 秩。C116 只修正观测：在最后一次 observe 后查询精确 window，记录 \(N,G,\nu=N-G\)、均值/std/迹以及总 C、W、B 的 PR/top1/rank99/容量；通用 ckpt 工具 `dev/diag_mbar.py` 同步支持 JSON、PSD 数值检查和均值漂移。

**必须保持的边界。** 对不相交完整序列的精确 window，\(\operatorname{rank}W\le\min(d,N-G)\)、\(\operatorname{rank}B\le\min(d,G-1)\)，既有 `RankDeficiencyMemory.lean` 已覆盖；容量再截断到 \(d\)。EMA 的 \(N_\alpha,G_\alpha\) 是分数加权计数，\(W_\alpha/B_\alpha\) 是历史混合摘要，因此只报 \(d\) 上界，不把浮点计数截断成真实样本数、不套用 `n>=2` 独立样本门槛。`rank99` 是达到99%非负谱能量的方向数，PR 仍为 \(T^2/\|\Sigma\|_F^2\)，二者都不是秩容量或语义健康证明；\(B=C-W\) 的零残差是定义恒等，不是独立数值验证。

**只读观察。** C66-LIF/GELU step100 的六个空间均无 NaN/Inf。文本精确窗为 \(N=79,G=4\)，故 W/B 容量为75/3，而旧的全局 \(N-1=78\) 不适用于 W；图像 \(N=1024,G=4\)，W/B 容量为256/3。LIF 图/文 window 总 PR/d≈0.0772/0.0201、rank99≈120/20，fast≈0.1445/0.0330、rank99≈164/88，slow≈0.0551/0.0154、rank99≈153/71；fast/slow 的高 rank99 不代表更多独立样本，也不证明历史估计更适合训练。window 文本 trW/trC≈0.615，slow≈0.136，但没有长度分层、跨 step 或第二 checkpoint 序列，不能把组间能量比例解释成语义价值。

**数值 PSD 与合成滞后。** 精确文本 window 观察到相对小但非零的负谱：LIF 最小特征值约 \(-7.07\times10^{-4}\)，约为最大特征值尺度的 \(1.74\times10^{-4}\)，负谱质量约0.108%；W 同量级，GELU 相似。来源尚未隔离，不能直接归因于 TF32 或断言实现破坏精确 PSD，也未对生产矩阵 clamp。EMA 的 \(B_\alpha\) 只是 \(C_\alpha-W_\alpha\)，其负谱不对应真实有限组间样本 Gram。合成稳定流→均值/尺度突变实验中，12步后 fast/slow 均值误差≈2.41/7.57；无 observe 的 step EMA 不变，空块使 fast \(N:4\to3.6\) 且均值不变、\(C\leftarrow0.9C\)。这只验证代数滞后/遗忘/恢复语义，不证明降方差、防塌缩或训练收益。

**裁决。** 停在 D0/E0 只读阶段，不启动 EMA 入损失或 within-PR 百步训练。E 线需要同 run 多 step 或受控漂移重放中的“当前恶化而 EMA 仍健康”证据；D 线需要先排除长度/样本数地板并在另一 step/seed 复现。任何后续干预仍是独立新机制，须先数学推导、Lean 核心命题、默认关闭实现和 B=1/g=4 验证。详见 [C116 报告](../experiments/2026-12-09_c116-mbar-diagnostics/README.md)。

<a id="sec-2.2.16-c115"></a>
**C115. 固定集 CE 下降的源身份与参数路径分解（DEV；纯只读优化诊断；无新生产目标/Lean/默认变更）。** C102 显示固定16对40步后 own CE 大降而 top1 仅3–5/16，不能区分正确源排序、共享 query/decoder 拟合与优化不足。C115 保持 C66-LIF step100、同一16个 C92 train query、全 mask 文本 query、奇数 content 目标、B=1/g=4、40 updates 和完整16×16 counterfactual 评价，只改变训练源配对或可训练参数范围；评价从不作为训练 batch。

**观察。** reader+decoder 正确源训练40步 own/off CE≈4.069/4.076，相对 update0 分别下降约3.655/3.648 nats，margin 仅+0.00688、top1=4/16、rank=3.312。`rotated_other` 将 query \(i\) 的训练图像固定换成 \((i+1)\bmod16\)，40步后 own/off≈4.084/4.083，仍分别下降约3.640/3.641，top1=0、rank=7.375。故正确对角线 CE 的大降不要求训练时使用正确配对，主要是共享 query/decoder/任意源条件下的共同目标拟合。正确源相对错图源仍有小的固定集增量：同16 query 的 margin 差≈+0.00817、描述性95%配对 bootstrap CI [+0.00357,+0.01294]、13/16改善、rank 差−4.06；不能说图像完全无用，也不能把该 CI 当独立 seed/总体语义推断。

**参数路径。** decoder-only 的 own CE 降约3.645、top1=4/16；reader-only 仅降0.123，但 top1=9/16、rank=0.625。故“CE 数值下降”和“候选正确排序”不是同一优化结果，reader 更直接影响源条件排序；这不证明 reader 是唯一瓶颈、最优 lr 或生产 total 中的实际贡献。C102 full 两臂 own/off 下降约1.93/1.87、margin≈0.058–0.066，也只有很小部分 own CE 降幅转化为相对 other 的优势。所有 reader/decoder 臂 unseen top1 仅0–3/16、margin≈−0.0014至+0.0008；unseen 是同 train manifest skip32，不是独立 split/seed。

**边界与裁决。** 仅1 ckpt、16对、40步、固定数据顺序；off-diagonal 图像未审核为语义负例，rotated 只是训练配对干预。没有保存训练后 ckpt，不覆盖生产 total/PAC/M̄/EMA，不证明长期训练、泛化、语义身份、反塌缩、收敛或任何新损失收益。不能宣称“完全不能优化”“固定集已记住只差泛化”“图像信息不存在”或“reader-only 应转生产”。停止扩展 offset/lr/步数/seed；后续若提出候选级目标，应先在固定矩阵上报告 off-diagonal/all-cell CE、source-specific margin、rank/top1 与 unseen，而不能只看 own CE，并仍须数学/Lean/B=1/g=4/held-out 门禁。探针新增 `reader`/`decoder` scope、显式 `--train-source-mode` 和逐微批配对日志；另修复 resume 时 `grad_checkpoint` 与 C78 frontend-anchor 权重被 ckpt cfg 静默覆盖的问题，`None` 保留、显式0/False覆盖，2项新增断言所在专项通过。详见 [C115 报告](../experiments/2026-12-09_c115-source-identity/README.md)。

<a id="sec-2.2.16-c112"></a>
**C112. 全可训练参数路径的活跃损失归因（DEV；纯只读；无新目标/Lean/默认变更）。** C109/C110 只覆盖 reader/shared。C112 在 C66-LIF/GELU step100 的 train skip0/32 四窗中补全 text/image decoder backbone/output-head/position、text/image head、predictor、flow velocity 与 other；保持 B=1/g=4、weighted 标量、1/g 累加和裁剪前余弦。无主 optimizer 状态的参数不参与历史 \(m\) 几何，predictor 与 velocity 分桶。

text decoder output-head 的 L2 中位为1.4925（LIF）/1.4604（GELU），其中 recon≈0.872/0.872、cross≈0.656/0.618；但该路径有65,792,000个参数，RMS仅≈1.84e−4/1.80e−4，低于 image/text head（约5.7e−4–8.7e−4）及 `txt_from_img` attention-out（约4.3e−4/2.8e−4）。output-head 总梯度与 \(m\) 余弦中位为+0.122/+0.070，recon/cross多为弱正；backbone总余弦≈+0.107/+0.130。故“text decoder L2大”不能直接写成异常强梯度或历史动量对抗。

其他路径呈分化：`txt_from_img` attention-out L2≈0.110/0.072、总 \(m\) 余弦≈−0.467/−0.033，仍是最明显的反向位置；`img_from_txt`≈0.010且cross_pred同向。predictor LIF≈−0.084而GELU≈+0.213。image decoder output-head≈−0.340/−0.272，backbone却≈+0.234/+0.480。image head L2≈0.446/0.429，token_spectral范数≈0.643/0.595并与align_higher/escape/psi_h_var共同存在；shared core总 \(m\) 近0。

**边界。** 仅每arm两个train窗口；L2/RMS不是Adam更新范数，`||g_k||/||g_total||`不是贡献百分比，历史 \(m\) 不能按当前损失拆分。weighted-total标量差≤9.77e−4、分量相对残差≤1.78%。结果不支持单一“损失×路径”解释，也不授权调权、删项、负系数/GRL、清动量或跨step推断。下一步若继续，只能提出更具体的decoder层或image头/主干假设，否则停止扩展归因。详见 [C112 报告](../experiments/2026-12-09_c112-full-path-loss-attribution/README.md)。

<a id="sec-2.2.16-c114"></a>
**C114. \(\bar M\) window 历史合并 on/off 百步 A/B（DEV；单 seed；未识别短训收益，不转默认变更）。** 此前只有矩合并/梯度/恢复正确性，没有严格 on/off 训练对照。C114 从 C66-LIF step100 续训到200，B=1/g=4、seed42、schedule100、Flickr-only；control 保留完整 M̄，off 仅把 `mbar_enabled=False` 并换成合法空 bank，模型/优化器/RNG/target/anchor 不变。resume 以 ckpt cfg 为准，未改生产代码。off 的 observe 返回当前 microbatch 矩，不合并 window/calib，也不积累 EMA；故本实验不单独识别 EMA、W/G/B、calib 或 window 内某一块的贡献。

两臂均稳定完成，step111–200 loss 中位≈6.798/6.800（on/off）、grad≈1.759/1.808、cross_txt≈4.992/4.996。固定 held-out：pooled i2t/t2i 均1/32；online rank99 图163/164、文58/56，dead=0；五窗 region 均负。CE32 八组 on−off margin 六组为负，但所有配对 bootstrap CI 跨0，top1 有增有减；source16 on−off margin 点估计为正而两协议 CI 跨0，other-worse仅8–9/16。on 的训练 `token_rank_r`/std 因合并更多 token 行而与 off 不同口径，不能当作 held-out 秩优势。

**边界。** 未检测到收益不等于证明无用或应删除；只覆盖该初始化、100步、单 seed、g=4 与固定小样本探针，不排除更长训练、其他 step/seed、DDP、持续漂移或单独 EMA/W-G 干预。数据流 shuffle 游标不能精确恢复，因此不是逐样本配对训练；无新损失/Lean/默认开关变化。详见 [C114 报告](../experiments/2026-12-09_c114-mbar-ab/README.md)。

<a id="sec-2.2.16-c100"></a>
**C100. 目标 logit 差的 other-source margin（DEV；Lean/CPU 已过，100步未通过，不转默认/不扫参）。** C99 显示 CE 差可分解为 \(d_L=d_A-d_S\)，且当前样本中归一化项方向与 \(d_S\) 多相反。一个可证伪的直接推论是：若目的只是提高正确 token 的 own−other logit 差，可在现有 C1 other-source 反事实框架中去掉 logsumexp 项，只约束 \(S_o-S_a\)。这不是从 C99 证明出的“最优修复”，只是由该观察触发的候选；不得声称它会改善候选图检索、语义对应、反塌缩或收敛。

对同一文本 query、目标集合 \(Y\) 和 mask，定义 \(S_s=|Y|^{-1}\sum_{j\in Y}z^{(s)}_{jy_j}\)，\(s=o,a\)，\(M_S=S_o-S_a\)。令 \(m\ge0\)，使用与 C1 相同的 softplus 而非 hinge：
\[
x=m-M_S=m-S_o+S_a,\qquad
\boxed{L_{\rm TL}(m,S_o,S_a)=\log(1+e^x).}
\]
期望间隔是 \(M_S>m\)；有限 \(x\) 下损失严格为正，只有 \(x\to-\infty\) 才趋于0。\(\sigma(x)=e^x/(1+e^x)\in(0,1)\)，且
\[
\frac{\partial L_{\rm TL}}{\partial S_o}=-\sigma(x),\qquad
\frac{\partial L_{\rm TL}}{\partial S_a}=+\sigma(x).
\]
因此梯度下降在标量层提高 \(S_o\)、降低 \(S_a\)。\(m=0,S_o=S_a\) 时损失为 \(\log2\)，两侧导数为 \(\mp1/2\)。这只证明标量方向，不证明编码器参数梯度非零、更新后 logit 上升或候选 margin 改善。

**小 batch、源 detach 与状态。** 复用 C1 的上一 microbatch 图像 \(Z_a\) 与 valid，other 源始终 stop-gradient；每 optimizer step 开始清空，B=1/g=1 首块无历史时返回连接 own query 的精确零。`other_detach=True`（首轮默认）时 \(S_a\) 在 no_grad 下计算，只有 own reader/decoder/query 接收 \(-\sigma(x)\partial S_o\)；`other_detach=False` 时 other 分支的共享 reader/decoder/query 还接收 \(+\sigma(x)\partial S_a\)，但 other 图像编码器不回传。B=1/g=4 每块至多一个 other，各 microbatch 等权；B>1 仅使用上一块整体源，不构造批内全配对。无队列、无跨 rank negative、无 M̄ 新状态、无新增前向塔；相对 C1 需要从已有 logits 计算目标分数，不增加模型参数。resume 不保存上一 microbatch，与 C1 相同，窗口从空历史开始。

**风险与替代比较。** 只约束正确 logit 可通过放大 own logit、压低 other logit 或改变整体 logit 尺度降低损失，而不改善归一化 CE；这正是去掉 \(A\) 的代价。它也可能把顺序 other 的具体文本目标分数压低，而 other 使用同一目标 token，不是候选图分类，更不是语义硬负例。C1 的 CE margin 同时约束 \(A-S\)，不会直接丢弃归一化竞争；因此 C100 不是严格优于 C1 的替代。另一个更简单的候选是只提高 \(S_o\)（target logit 最大化），但它没有 other 对照，更容易退化为 logit 尺度膨胀，故首轮保留差分项。不得同时开启 C1 与 C100 后把效果单独归因于其中一个；首轮固定 `cross_cf_weight=0`，只改变新开关。

**Lean 与验收门槛。** `TargetLogitMargin.lean` 已通过单文件与全量 `lake build`（18478 jobs），只覆盖 softplus 正性、正违反大于 \(\log2\)、own/other 导数、等 logit 零边际 ±1/2 和有限间隔条件；不证明真实 mean-logit 实现、参数梯度、logit 有界、优化、检索或收敛。实现后必须验证旧 cfg 缺省 0、空历史/空目标精确零、other detach、B=1/g=1/g=4 更新与保存恢复、total/归因只乘一次文本门和配置权重。首轮若做训练，只在 C66-LIF 同初始化/数据/锚配方上100步 B=1/g=4、固定一个小权重与 \(m=0.1\)，不扫 \(m\)/权重/seed、不扩大 B；必须同时报告 target logit、logsumexp、CE、logit 范数/最大值、梯度/显存、pooled/CE32/source16/五窗口 region 与谱健康。若出现 logit 膨胀、CE/检索退化或间隔只由尺度造成，则不转默认并停止该方向；若只有训练 \(M_S\) 上升而 held-out 无改善，也不宣称对齐。

**百步结果（2026-12-09；未通过）。** 按上述唯一固定值 \(w=0.5,m=0.1\) 完成100步 B=1/g=4，loss/grad有限、无OOM，step2–100主机步时中位约5.3 s。raw \(L_{\rm TL}\) 从0.5587到0.5595，step25/50/75为0.5562/0.5581/0.5570，没有持续下降；violation≈0.091–0.102。不同step的score来自不同样本，不能把50/75的整体上移当同一批logit膨胀；max-abs约9.5–12.2，未见失控。held-out source16 \(S_o-S_a\) 仅+0.00021(valid,8/16)/+0.00090(no-valid,10/16)，other−own CE随协议变号；CE32 top1=0–4/32，skip32两协议margin均负；pooled online=1/32、1/32，rank99=156/51、dead=0。五窗口同图 phrase→box ridge top1≈18.0–23.9%、positive−negative max均负；该评价不是跨图donor配对，C96同query分析脚本缺失，故未伪造C100−control差值或CI。裁决：不转默认、不扫权重/m、不延长；该特定“去掉A、只约束S差”的配方未建立可迁移配对或反塌缩收益，不排除候选级InfoNCE、区域监督或其他新构造。详见 [C100 报告](../experiments/2026-12-09_c100-target-logit-margin/README.md)。

<a id="sec-2.2.16-c90"></a>
**C90. 同 query 跨 seed/变体稳定性（DEV；纯只读；绝对排名相关，identity−donor 效应跨 seed 不稳）。** 不直接迁移不同 seed 的 ridge \(W\)（\(Z\) 坐标基不同），而是让各 run 保留自身 train64 ridge，比较 C86 GELU/LIF seed42 与 C88 LIF seed43 的相同107条 AB query、候选和第一次 donor。lif42↔lif43 的 identity MRR Pearson/Spearman≈+0.391/+0.413、top1 一致率66.4%，但逐 query \(\Delta MRR=MRR_{\rm identity}-MRR_{\rm donor}\) 的 Pearson/Spearman≈−0.044/−0.026；三个窗口的效应 Spearman≈+0.110/−0.228/+0.002。donor 自身 MRR 的跨 seed Spearman≈+0.521，提示绝对排名稳定性至少部分来自共同 query/候选难度与协变量。同 seed GELU↔LIF 的 identity/effect Spearman≈0.951/0.759，作为同谱系对照。

lif43 的64图像簇留一不重训 ridge/不重建池：删除任一图后合并 ΔMRR 约+0.068～+0.083、Δtop1约+0.095～+0.123，故合并不由单张图像独家决定；但图像均值效应正/零/负=22/35/7。候选1–2的65条在 lif42/lif43 的 ΔMRR≈0.131/0.028，候选≥3的42条≈0.072/0.154，说明 C88 阳性并非主要来自极小1–2候选池，但候选规模/位置子层跨 run 不稳。三 run 均 top1 的 query 为27条（donor 12条），其中两个 run 属同 seed，不能视为三独立谱系或纯语义子集。

因此 C86/C88 的合并正 CI 不能升级为“逐 query phrase 身份效应已跨 seed 稳定复现”；也不能反过来说全部信号虚假或由单图/小池/句首造成。结论仅限：同 seed 内评价高度可重复，跨 seed 的绝对排序有中等相关而身份增量不稳；不实现区域损失、不事后挑选稳定子集训练、不扫 seed/层/λ。任何后续区域目标仍需独立预注册、数学/Lean、多正例/空集合与 B=1/g=4 门禁。详见 [C90 报告](../experiments/2026-12-08_c90-cross-seed-stability/README.md)；无新 Lean 或生产代码。

<a id="sec-2.2.16-c91"></a>
**C91. 图像 patch 空间置换（DEV；只读；最终 v4）。** 对 C66-GELU/LIF step100，在 Flickr val main/skip32、32候选、context/allmask、decoder-fp32 下比较 clean、所有候选16×16完整 RGB patch 置换（seed=9100+index、patch 内不变）与仅正确图置换。评价使用 C66 独立源码快照，只替换修复后的探针。

all-permuted 的8个 arm/window/mode Δmargin 配对 query bootstrap CI **全部跨0**，点估计约 −0.00062～+0.00098 nats，方向不一，故未建立跨变体/窗口的一致空间布局效应。own 条件下其他候选 CE 与 clean 逐位相同，所以 Δmargin=−Δown CE；LIF context main/skip32 的 Δmargin≈+0.00109/+0.00099，CI 分别约 [+0.00036,+0.00183]、[+0.00021,+0.00194]，平均 rank 前移，但 LIF allmask 不稳，GELU main 为负、skip32 CI 跨0。该阳性仅限 LIF context 与“只改正确候选”的相对分布干预，不能升级为跨 seed 空间/语义机制或“破坏布局有益”。

**实现与重复性。** 初版 patch 轴顺序、own 局部索引及随后 clean/all 的全局/局部 index 回归导致候选错配；初版“GPU 重跑噪声很大”的推断**已撤回**，旧 JSON/log 全部隔离作废。最终 `select_source_bank` 统一全局切片与 `i-start` 替换，12项探针测试覆盖实际函数；聚合断言 all/own 的 correct own-CE 相同且 own 其他候选与 clean 逐位相同。同快照 clean 独立重跑在 context/allmask 共 **2048/2048 CE 逐位相同**，rank/top1 不变。该确定性只限于本协议/快照，不否定 C69 的 decoder bf16/fp32 精度差异，也不证明其他 kernel/batch/GPU 路径确定。

不能称模型完全不用空间信息：整 patch 置换同时改变位置/邻接/自然统计，且只有两个同 seed 变体、32候选。不扫 patch grid/seed、不做空间增强、不新增损失。无新 Lean 或生产训练路径。详见 [C91 报告](../experiments/2026-12-08_c91-spatial-source/README.md)。

<a id="sec-2.2.16-c84"></a>
**C84. 平衡跨图区域—短语评价与第二窗口（DEV；离线只读；历史数字受 chain-last occurrence 覆盖影响，最终由 C86 取代）。** 针对 C65 的类型、长度、句首和面积混杂，固定 C66-LIF step100 与 train 前64图/294条 phrase、λ=10，在 val skip0/64 各32图、每图第一句上，将候选限制在“官方首个 phrase 类型 × 词数1/2–3/≥4 × 首词0/1–3/≥4 × chain 平均面积<10k/10–40k/≥40k px²”的同层跨图 chain；另做 people/nonpeople 粗层。候选在层内按 `(image,chain)` 去重，查询保留 phrase 记录，`NO_SUPPORT` 不放宽层。exact 支持90/113条，另有23/20条无支持；每 query 平均4.64/4.85个其他候选，随机 top1≈23.3/23.7%，故不能与 C82 的约28.6候选绝对 top1 直接比较。

主对照为同层全部 query（含无支持 query）的5次随机 phrase 排列，再重算 ridge 向量。学生 direct/ridge top1 为26.7/28.9%与27.4/30.1%，MRR 为0.489/0.509与0.497/0.523；两窗口 ridge 点估计均高于5次置换范围。合并图像簇 bootstrap（每窗口2000次、窗口内独立重采样后合并）的 identity−first-perm：exact top1 **+6.90 pp、95% CI [+1.56,+11.88]**，MRR **+0.0406 [+0.0095,+0.0728]**；people top1 +5.73 pp [+0.92,+10.67]、MRR +0.0528 [+0.0221,+0.0848]。但 exact 分窗口 top1 CI 为 [−1.25,+12.36]、[0,+15.38]，MRR CI 为 [−0.0031,+0.0822]、[−0.0026,+0.0830]，均跨0。native exact 合并 top1/MRR +8.87 pp/+0.0883，people +17.62 pp/+0.1421，教师信号更强，但不等于学生可学习。

看到主排列含同图/自身 donor 后，**事后新增**从 query 的同层跨图候选池有放回抽 donor 的敏感性，不替代预注册主对照。学生 exact 合并 top1 +6.90 pp [+0.47,+13.89]、MRR +0.0480 [+0.0070,+0.0908] 仍为正，但两窗口分区间均跨0；people top1 降至 +3.52 pp [−1.90,+9.09]，MRR +0.0399 [+0.0063,+0.0760]。native 在跨图 donor 下 exact/people 仍较稳定。离散平衡后，exact 候选的连续首词平均绝对差仍约4.38/5.15词（全部候选约7.40/8.23），other-span 未采样或平衡；面积/中心 top1≈22–26%，只排除两个简单先验。

因此 C84 只支持“**单 checkpoint、两小窗口、小候选池、对 donor 与粗层口径敏感的有限排序信号**”，不满足“完全排除长度/位置/other-span”的强身份结论，不证明完整 localization、跨 seed 泛化、语义对应或端到端训练收益。不实现区域—短语损失、不扫 λ/层/子集、不扩大 B 或延长训练；若继续，应增加第二 checkpoint/seed 与第三窗口，在采样前同时平衡 target/other-span，并用 detector proposals 或更大跨图硬负例检验。实现修正与逐 query donor/排名见 [C84 报告](../experiments/2026-12-08_c84-balanced-region/README.md)；本项是只读评价，不新增 Lean 或默认开关。

<a id="sec-2.2.16-c82"></a>
**C82. 跨图区域—短语 chain 级检索（DEV；离线只读；学生无身份优势，native 弱信号）。** 为降低 C59/C60 同图少量标注框与多正例导致的高随机 top5，C82 复用 C60 skip32 的137个 phrase 特征，排除 query 图像全部 chain、同 chain 多框均值并去重，在约28.6个同类型跨图 chain 中评价。λ=10 ridge 下学生 top1/MRR≈6.57%/0.174，落在5次 phrase 置换 top1 5.11–8.76%、MRR 0.169–0.205 内；图像簇 bootstrap 的 identity−perm top1/MRR 区间跨0且点估计偏负。native top1/MRR≈8.76%/0.229，高于置换范围3.65–5.84%/0.155–0.186，top1/MRR 差值的图像簇95% CI分别约[+0.72,+10.45]pp、[+0.021,+0.120]，但绝对定位仍弱。面积/中心 top1≈5.1%，与随机同档；train \(R^2\) 学生≈0.450、native≈0.953 不等于泛化。该分析只有一个 C60 checkpoint/eval 窗口，候选是人工 chain、未标注框非确定负例，类型/句首/other-span 混杂未完全排除，也不排除非线性或更早层信息；不实现区域—短语损失、不把 native 弱信号当学生可学习性或语义对应证明。详见 [C82 报告](../experiments/2026-12-08_c82-cross-image-region/README.md)。

<a id="sec-2.2.16-c81"></a>
**C81. reader-aligned 跨模态协方差与 LIF 文本 offdiag 稳定性（DEV；只读，未接入训练）。** 对图像/文本 token 数不等的问题，不直接计算 \(R_I^\top R_T\)，而以 `txt_from_img.out` 的 attention 消息 \(M\) 对齐文本 query，定义 \(C_{IT}=M_c^\top T_c/N_T\in\mathbb R^{r\times r}\)。它是 reader 对齐后的二阶共变，不是 patch—词元或区域—短语 ground truth 对应。固定 \(r=8\)、train64、λ=10 的 ridge 预检中，C66-LIF 的文本 offdiag 在 skip32/64/96 的 MSE ratio≈0.666/0.677/0.701，相对 train mean 的 bootstrap 区间均低于1；但相对 length-only 的增量在 skip64/96 的 paired bootstrap 差值区间跨0，skip0 不优于长度基线。因此只保留“有限窗口、相对均值的可预测性”，不声称长度外增量、跨模态对应或训练收益。同一 checkpoint 的 \(C_{IT}\) 在 skip0/32 ratio≈1.38/1.48，差于均值；最近邻 top1=1/32、2/32，消息居中能量仅为文本的约 \(5\times10^{-5}\)。other-image 替换有小的数值影响，故不能称 source 完全为零，但没有可泛化的正确 \(C_{IT}\) 预测。任何后续 \(C_{IT}\) 训练损失都需另定义真实对齐、B=1/DDP/累积/resume 口径，并先过推导与 Lean；不得把本只读 ridge 当作可达性上界、语义证明或新损失授权。详见 [C81 报告](../experiments/2026-12-08_c81-offdiag-crosscov/README.md)。

<a id="sec-2.2.16-c78"></a>
**C78. frontend 居中锚能量归一化残差（DEV；默认 0；100 步仅部分几何改善，配对未通过）。** C16 的 frontend 居中余弦可把方向损失降低，却允许在线居中能量从约 0.075 降到约 0.001；C63 的 query/frontend 又出现近共模。C8 的最终 Z 归一化残差与 C16 的尺度不变余弦都没有直接检验“把 C8 的非尺度不变锚残差用于 frontend”这一组合。C78 只研究这个作用点变化，不声称它是新谱势或新的反塌缩零集。

对干净在线输入，令 \(H^m\) 为 `encoder.frontend.norm` 的输出（`head` 与 shared core 之前），\(A^m=E_{\theta_0,m}^{F}(x)\) 为冻结初始 anchor 的同层输出；二者使用同一完整有效集合 \(V_b\)。记 **frontend 宽度为 \(d_f\)**（0.3B 为 1024），它不同于共同 Z 宽度 \(d=256\)；实现由 `H.size(-1)` 取得 \(d_f\)，不复用 `cfg.dim`。令
\[
R^h_{b\ell}=H_{b\ell}-\frac1{N_b}\sum_{k\in V_b}H_{bk},\qquad
R^a_{b\ell}=A_{b\ell}-\frac1{N_b}\sum_{k\in V_b}A_{bk}.
\]
沿用 C8.1 的合格集合 \(Q=\{b:N_b\ge2,\ E_a\ge e_{\min}\}\)，其中 \(E_a=\sum_{\ell\in V_b}\|R^a_{b\ell}\|_2^2/(N_bd_f)\)，首轮 \(e_{\min}=0.01\)。定义
\[
L_{C78,m}=
\frac{\sum_{b\in Q}\sum_{\ell\in V_b}\|R^h_{b\ell}-R^a_{b\ell}\|_2^2}
{\sum_{b\in Q}\sum_{\ell\in V_b}\|R^a_{b\ell}\|_2^2}.
\tag{C78.1}
\]
分母完全 detach，不对在线或 anchor 参数求二阶导；式 (C78.1) 的分子分母都含 \(d_f\) 归一化时该因子约去，因此损失是无量纲比值，但 \(E_a\) 的合格判断仍按 \(d_f\) 逐坐标平均，不能与最终 Z 的 \(d\) 维能量数值直接比较。空 \(Q\)、空有效集合、\(N_b=1\) 或零锚总能量时返回连接在线 \(H\) 的精确零并标记 `valid=False`；该零只表示无合格监督，不表示 frontend 健康。B=1/g=1 在至少一个合格序列上有定义，不依赖跨样本协方差、负样本、队列或 M̄ 新空间；\(N_b=1\) 被排除。DDP 与梯度累积均保持 rank-local microbatch 等权，不跨 rank 合并 token 数、不乘 world size；各块按训练循环既有规则等权平均。

首轮分别提供文本与图像开关，文本实验只启用文本项；与 C16 一样直接加入对应模态项，**不再乘 C8 最终 Z 的 `mscale`/PAC 系数**，也不改变其他损失权重。因此它不是“C8 最终 Z 项换名”，也不与同时开启的 C8 自动合并。复用 `token_center_anchor_min_energy` 作为 \(e_{\min}\)，但 C78 与 C8 分别记录 raw loss、在线/锚能量和合格信息。

**Lean 与梯度边界。** 式 (C78.1) 就是 C8.1 的 `normalizedLoss`，只是把 \(z,a\) 解释为 frontend 输出；`CenteredAnchorEnergyGate.lean` 已证明非负、给定正锚能量时零集为各 active 居中向量相等、空/零锚能量旁路，以及一般方向导数。特别地，常数在线 \(R^h=0\) 且沿 \(v=R^a\) 的锚切路径上，`normalized_constant_online_anchor_tangent_deriv` 给出导数 \(-2\)。这说明**精确序列常数并不消除指向冻结锚居中模式的一阶修复信号**，与纯能量下限在 \(R^h=0\) 时梯度为零不同。

但该定理只覆盖上述有限代数和指定方向，不证明真实 LayerNorm 后该方向可由编码器参数实现，也不保证全参数梯度非零、Adam 更新有效、弱方向/秩恢复或下游配对改善。在 \(R^h=R^a\) 时损失为零；若 anchor 本身低能量或不合格，则没有该项。它主要保持冻结锚的居中几何与能量尺度，**不能凭空创造 anchor 之外的新方向**，也不是谱势族的新零集。真实 bf16/fp32、padding、mask、LayerNorm Jacobian、DDP、resume、优化与泛化均不在 Lean 范围。

**替代构造与否决条件。** 纯相对能量地板 \(\max(0,\rho E_a-E_h)^2\) 更简单，但在 \(E_h=0\) 时对 \(R^h\) 的梯度为零，故首轮不选它；C16 余弦已有阴性结果，不重复；C17 白化残差作用于最终 Z 且已有独立开关，不能混入本项。首轮在 C63 的“文本 frontend 解冻、其余同 C49”配方上只增加文本 C78，固定权重 0.1，不扫权重/\(e_{\min}\)/层。先做短预检确认梯度与显存，再决定 100 步；验收必须同时看 early energy、held-out frontend/final-Z rank99/std/dead、CE32 两窗口 × context/all-mask × valid/no-valid、source16、pooled 和 step time。若只有 raw loss 下降而能量/秩或跨窗口配对不改善，或出现与 C9 同量级梯度/损失瞬态，则不转默认、不扫参、不延长；若 C76 仍占用单卡，则等待，不并行启动训练。

**C78 结果（2026-12-08）。** 按上述单变量配方完成 100 步 B=1/g=4，step1 在线=anchor 故 C78=0；step2/10 在线 frontend 居中能量已降至约 0.0119/0.0106（anchor≈0.063/0.076），所以**没有阻止早期骤降**。step25/100 回升至约 0.0325/0.0444，raw C78≈0.664/0.492；step100 total≈6.865、grad≈1.77，中位≈5.29 s、峰值≈6.83 GB，与 C63 成本相近。held-out 最终文本 online rank99/PR/std/dead=**7/2.85/0.198/0%**，target=6/1.69/0.128/0%；优于 C63 的 2/1.10/0.109/2.34%，但远低于 C49 的 rank99≈58，不能称稳定高秩恢复。frontend 逐序列 token-weighted energy online/anchor≈0.05187/0.08180（比值 0.634），rank99 median/mean≈16.5/17.03、PR mean≈5.41、dead=0；其 rank cap 为 \(N_b-1\)，不得与最终 Z 跨样本 rank99=7 直接比较。pooled i2t/t2i=1/32、1/32。

CE32 出现 decoder 协议分歧：valid 的 main/skip32 context/all-mask Δ≈−0.000767/−0.000185 与 −0.000207/−0.000380，全为负；no-valid 对应为 +0.000382/+0.000169 与 +0.000117/+0.000065，均为弱正，但幅度处于 C69 的精度敏感区间且第二窗口很小。source16 valid/no-valid other−own≈−0.000775/−0.000460、other worse=5/16，zero−own≈−0.0141/−0.0177、zero worse=3/16 与 4/16。故 no-valid 的弱正不能被挑选为一致配对改善，valid/source/pooled 也不支持样本特异性。**不转默认、不扫权重/\(e_{\min}\)/层、不延长**；该臂只提供“frontend 非尺度不变锚残差可部分改善后期几何”的有限证据，不证明早期稳定、anchor 外新方向、跨模态对应或收敛。详见 [C78 报告](../experiments/2026-12-08_c78-frontend-anchor/README.md)。

<a id="sec-2.2.16-c80"></a>
**C80. 低维二阶统计的掩码预测（DEV；Lean 已过，生产实现待接入；默认 0）。** 本项把“遮盖后预测”从 token 扩展到低维协方差坐标，而不是直接预测离散秩或 rank99。它是辅助结构目标，不是跨模态配对损失，也不要求图像与文本协方差相同。

**1. 统计对象与单位。** 对模态 \(m\) 的一条序列，干净 target 为 EMA 编码器输出 \(\bar z_{b\ell}\)，context 为在线遮挡输出 \(z^c_{b\ell}\)。固定半正交 \(Q_m\in\mathbb R^{d\times r}\)（\(Q_m^\top Q_m=I_r\)，首轮 \(r=8\)），投影 \(u_{b\ell}=Q_m^\top z_{b\ell}\)。在原有效位置 \(V_b\) 上令 \(N_b=|V_b|\)、\(\bar u_b=N_b^{-1}\sum_{\ell\in V_b}u_{b\ell}\)、\(R_{b\ell}=u_{b\ell}-\bar u_b\)，则
\[
C^Q_b=\frac1{N_b}\sum_{\ell\in V_b}R_{b\ell}R_{b\ell}^\top,\qquad
y_b=\operatorname{vech}(C^Q_b)\in\mathbb R^K,\quad K=r(r+1)/2.
\tag{C80.1}
\]
采用总体协方差 \(C/N\)，不是 \(C/(N-1)\)；mask token 仍是有效位置，只有 pad 排除。\(N_b<2\) 的序列没有可信序列内离差，标记 invalid，不把零向量当成健康统计。目标来自 no_grad EMA 前向并 detach；context 统计来自在线遮挡前向。\(Q_m\) 固定、不随在线特征向量旋转，也不通过训练更新。

**2. 输入擦除与坐标目标。** 另采样坐标掩码 \(h_{bk}\in\{0,1\}\)。predictor 只接收
\[
x_b=[(1-h_b)\odot y^c_b,\;1-h_b,\;\mu^c_b],
\tag{C80.2}
\]
其中 \(y^c_b\) 是 context 统计，\(\mu^c_b=Q_m^\top\bar z^c_b\) 是 context 投影均值，实现另附 \(\log(1+N^c_b)\)；被隐藏坐标在输入中精确置零，mask 位显式区分“被擦除”与“观测为 0”。它**不接收**干净 target \(y_b\)、干净 \(Z\)、完整 M̄ 或当前 target 协方差。首轮令损失目标集合等于 \(h_b=1\)，但 Lean 将 hidden 与 target 分开，避免把输入擦除与损失集合混同。

**3. 损失、空集与累积。** 对合格序列集合 \(Q_m=\{b:N^c_b\ge2,N^t_b\ge2\}\)，定义逐序列选中坐标均方与等权序列平均：
\[
\ell_b=\frac{\sum_k h_{bk}(\hat y_{bk}-y_{bk})^2}{\sum_k h_{bk}},\qquad
L_{C80,m}=\frac{\sum_{b\in Q_m,\sum_k h_{bk}>0}\ell_b}
{|\{b\in Q_m:\sum_k h_{bk}>0\}|}.
\tag{C80.3}
\]
无合格序列或无隐藏坐标时返回连接 predictor 参数的精确零并记录 `valid=False`；该零不表示预测准确。B=1/g=1 在 \(N_b\ge2\) 且至少一个隐藏坐标时有定义；g=4 与 DDP 均保持 rank-local microbatch 等权，不按坐标数、token 数或 rank 重新归一化，不乘 world size。无新增跨 step 统计，M̄ 的 window/EMA/calib 与 checkpoint schema 不因此改变；\(Q\) 和小型 predictor 随模型 buffer/state 保存。

**4. 信息与梯度边界。** 若只给出 \(\mu,M3,M4\)，一般不能唯一恢复 \(C\)：一维对称三点分布可为 \(\pm a\) 与 0，固定 \(M4=pa^4\) 后 \(C=pa^2=M4/a^2\) 仍随 \(a\) 改变。C80 的 predictor 还能看到未隐藏的 context 坐标和投影均值，因此是从可见上下文做条件预测，不是声称其他矩可唯一反演完整协方差。detach 只阻断梯度，不防止信息泄漏；实现审计必须确保 target 统计没有进入 predictor 输入。

有限代数由 `MaskedStatPrediction.lean` 覆盖：选中坐标 MSE 非负、零集、空集零、非目标坐标无关，以及 hidden 输入擦除语义。它不证明真实 \(Q^\top z\) 协方差估计、\(N<d\) 可估计性、网络可达、完整编码器无泄漏、参数梯度非零、优化、反塌缩、跨模态配对或泛化。固定 \(Q\) 只覆盖一个低维投影，不能恢复未投影的零空间方向；协方差预测准确也不等于样本身份或语义对应。

**5. 只读预检与首轮决策。** `dev/probe_stat_block_prediction.py` 在 C66-GELU/LIF step100、Flickr eval、rank=8、64 train/32+32 eval、mask ratio=0.5、固定 λ=10 下，用训练 split 标准化 kernel ridge 从完整 context 统计预测干净 EMA 统计。第一次 GELU 采集的文本两窗口 MSE ratio 为 0.811/0.777，但第二次独立 mask 采集为 0.997/0.916；LIF 为 0.861/0.686，跨采集/适配器并不稳定。图像各次 ratio 多为 1.12–1.21，未稳定优于均值。更关键的是，仅用有效长度 \(N\) 的 ridge 在 GELU 两窗口达到约 0.813/0.759，优于或接近 context；LIF skip0 长度也略优，只有 LIF skip32 context 明显更好。因此不能把第一次文本改善解释为稳定的样本特异结构预测，长度/尺度先验是必须保留的强基线；两次采集的干净 target 相同而 context 不同，差异来自随机 mask，不是 ridge 公式不一致。

生产实现已通过 CPU 数值/擦除/空集/B=1/g=1/g=4 更新恢复，但**不因该预检自动启动 100 步训练**。默认文本/图像权重均为 0；若后续继续，应先提出超过长度基线的稳定统计子集或非线性条件预测，并独立预注册，不扫 \(r\)、隐藏比例、权重或投影种子。即使训练统计 MSE 下降，也仍需 held-out 能量/秩/CE/source/pooled 共同验收；图像只有在独立可达性证据出现后才考虑启用。

<a id="sec-2.2.16-c65"></a>
**C61–C62 区域双交叉/多框干预与 C65 协变量匹配（只读；未新增训练目标）。** C61 在 35 个不同图像对上枚举图像 clean/mask A/mask B × 文本 clean/mask span A/mask span B；phrase×box cos 交互合并均值≈+0.00097，95% CI≈[−0.0154,+0.0178]，未复现稳定选择性。C62 扩大到同一批 57 个图像对并使用每链最多 1/2/4 框，交互分别≈−0.02988/−0.01844/−0.01728，bootstrap CI 均不含 0；文本 A/B target−other≈+0.0049，但与 A 多句首 people、B 多晚位置/other 对照不对称混淆。CE 探针在 allmask/targetmask/visible query 下对图像干预不敏感，bf16 目标位置 logits 差为 0、fp32 也很小，因此未把批量 CE 当作零选择性证据或训练目标。

C65 对这 57 对的离线记录做类型、词数、首词位置、实际选中框平均面积及 other-span 协变量匹配。匹配前 A/B 的首词均值为 1.93/12.46，句首比例为 66.7%/0%，首词 SMD≈−1.91，people 比例为 70.2%/35.1%；由于 A/B 按出现顺序选择，other 侧协变量恰好互换。精确类型+精确词数+精确首词+面积 bin 的同图匹配为 0 对；粗 bin 后仅 3 对，去面积 bin 后 4 对。cap4 精确类型 CEM（保留 12/26 个角色，加权各 11）pooled text cos≈+0.00523、CI≈[+0.00111,+0.01043]，宽类型/无类型 CEM≈+0.00249/+0.00321且 CI 跨 0；但连续首词及 other_first 仍明显失衡。target-only 最近邻卡钳 1 的 pooled≈+0.00117–0.00479且 CI 跨 0；±1/±2 首词容差多跨 0，target+other 首词同时精确或 ±1 匹配均为 0 链接。宽松 joint NN 可保留正 pooled 区间，但首词 SMD 仍约 −1.5、other 侧反向失衡，不能排除位置解释。图像 target−other 未转为正向，rank 无稳定改善；同图 interaction 不因 3 对子集而获得可泛化解释。

因此结论是：**协变量不平衡真实存在，类型/长度/面积的共同支撑匹配会削弱部分文本效应；但现有有序同图 A/B 设计无法同时平衡 target/other 的句首位置，故既不能宣称弱正效应已被完全解释，也不能把残余正值当作 phrase 身份选择性。** 这些是事后观察性匹配，不是因果估计；贪心匹配、样本选择、多重设计和同图未标注框均限制外推。不实现 mask 一致性或 region-pooled 损失，不扫匹配卡钳/权重、不扩大 B、不启动 seed 长训。若继续该方向，应在采样前构造跨图跨句、target/other 协变量预先平衡的评价集，再测更早层/region head、detector proposals 与跨图负例；任何新目标仍须先解释负 interaction 和 decoder 不敏感并通过数学、Lean、B=1/g=4 门禁。详见 [C61](../experiments/2026-12-08_c61-cross-mask/README.md)、[C62](../experiments/2026-12-08_c62-multibox-subgroups/README.md)、[C65](../experiments/2026-12-08_c65-region-matched-pairs/README.md) 报告与 `dev/analyze_region_matched_pairs.py`。

<a id="sec-2.2.16-c52"></a>
**C52. dense CE 的非特殊内容目标子集（DEV；默认 False；由 C51 token 分解触发，单臂复验）。** C51 的逐位置分解显示：16 个 special/句界 token 的 own CE 从 C49 的≈1.463 降到≈0.219，而 303 个非特殊内容词从≈6.242 略升至≈6.254；按这 319 个位置的 token 加权，special 项对整体变化的贡献约 −0.0624，内容词约 +0.0121。该分解是 16 个 eval 样本的描述性证据，不是训练梯度占比、统计显著性或因果证明；overall 报告若按序列等权平均，也不能与这里的逐 token 合并均值直接比较。

为检验 dense CE 的收益是否主要来自句界模板，C52 在 C51 的全 mask+dense 基础上把目标集合改为
\[
Y_{\rm content}=V\setminus S,\qquad
\mathcal L_{\rm content}=\frac1{|Y_{\rm content}|}\sum_{j\in Y_{\rm content}}\ell_j
\quad(|Y_{\rm content}|>0),
\]
其中 \(S\) 是实际 tokenizer 的 `all_special_ids` 加 pad/mask；query 仍保留原序列位置和 mask/valid 协议，**不删除输入中的 BOS/EOS/pad**。自重建、JEPA、cross_pred 的目标集合不变，只有图像→文本 cross CE 使用 \(Y_{\rm content}\)。空集合沿用 `text_reconstruction_loss` 的连接 decoder/query 精确零，不按 0 伪造有效内容健康证据。特殊 ID 由训练入口写入 cfg 并随 ckpt 保存，通用损失不硬编码 SigLIP 词表；启用时要求 dense+all-mask 且 ID 非空，旧 ckpt 缺省为空且开关 False。

`DenseCrossModalCE.lean` 的 C52 补充只证明 \(Y_{\rm content}\subseteq V\)、与 special 集合不交、目标和的 content+special 分解，以及全 special 时内容集合为空。**不证明两个均值之间的单调关系、内容词梯度更大、special 可安全删除、query 位置不受影响、配对/检索改善或训练收敛。** 由于分母从 \(|V|\) 变为 \(|Y_{\rm content}|\)，C52 与 C51 的 raw `cross_txt` 不可直接比较；必须同时报告固定内容探针、all-valid 分组 CE、source/zero 反事实和候选/pooled 指标。实验只做这一个预设子集单臂，不继续扫描 special 列表、目标比例或权重；若内容词指标仍无跨窗口改善，不转默认。

**C52 结果（2026-12-08，未通过）。** 真实 SigLIP special IDs=(0,1,2,3,4,106,107) 已写入 ckpt；100 步 B=1/g=4 稳定，raw content-CE≈12.667→5.296（分母不同于 C51，不能直接比较），中位≈4.82 s/step、峰值≈5.99 GB，rank99=160/64、dead=0。但 online/target/NP pooled top1≤1/32，CE32 top1≤2/32；main 四设置 rank≈17.5–19.3 且 other−own 全负，skip32 只有弱正/近零。source16 sparse valid/no-valid other−own≈−0.00188/−0.00105（6/7 of 16 other 更差），zero−own≈−0.101/−0.043。all-valid 内容词 own CE≈6.366，高于 C49/C51 的≈6.242/6.254，未显示 held-out 内容可读性改善。故不转默认、不扫 special 列表/比例/权重、不延长；这只否定当前单 seed/100 步/小候选配方，不排除区域—短语、非线性教师或更长唯一数据等独立方向。详见 [C52 报告](../experiments/2026-12-08_c52-content-only-ce/README.md)。

**C1. 实验：other-source 反事实 CE 排序（2026-12-05，默认关闭；短程未显示可迁移配对收益）。** 固定文本 query 与目标 token，令 \(Z_I^{\rm own}\) 为配对图像源、\(Z_I^{\rm other}\) 为另一条样本的 detached 源，\(\ell_{\rm own},\ell_{\rm other}\) 为同一 reader/decoder 下的平均条件 CE。实验目标为

\[
x=m+\ell_{\rm own}-\ell_{\rm other}^{\rm sg},\qquad
\mathcal L_{\rm cf}=\operatorname{softplus}(x)=\log(1+e^x), \tag{C1.1}
\]

其中 \(m>0\) 是边际；默认 `sg` 表示 other 分支在 `no_grad` 下计算且不回传。实验开关 `cross_cf_other_detach=False` 可保留 other reader/decoder/query 的梯度（other 源 Z 仍 detach），此时使用完整差分 \(\nabla\ell_{\rm own}-\nabla\ell_{\rm other}\)，与 stop-grad 版不是同一目标梯度。实际 total 再乘独立配置权重与文本目标 PAC gate \(g_T\)，不乘 DDP world size。C50 起 `base` 已含一次 \(g_T\)，归因表不得再次相乘；默认图像锚定 \(g_T=1-p\)，文本锚定 \(g_T=p\)。详见 [§3.4.2 C50](active.md#sec-3.4.2-c50)。它只要求正确源的 CE 比错误源低 \(m\)，不是 InfoNCE、不是全局图文相似度，也不使用大 batch 负样本分母。

**小 batch 负源。** \(B>1\) 时在当前 microbatch 内循环轮换图像源；\(B=1\) 时使用同一 optimizer window 内**上一个 microbatch** 的 detached \(Z_I\) 与 valid；严格 \(B=1,g=1\)、窗口尚无历史或当前文本无有效目标时精确旁路。每步清空，不使用跨 step 队列、不入 checkpoint。故默认额外状态只有上一块图像 Z/valid，约一份 \(B L_I d\) 激活的 detached 存储；不保存全量历史。负源不要求独立同分布，连续轨迹或相邻样本可能近似重复；other 也可能与 own 语义相近，因此“other 一定是错误配对”只是实验构造，不是数据定理。

**梯度边界。** 因 \(\ell_{\rm other}\) stop-gradient，实际使用的导数为

\[
\frac{\partial\mathcal L_{\rm cf}}{\partial\theta}
=\sigma(x)\frac{\partial\ell_{\rm own}}{\partial\theta},\qquad
\sigma(x)=\frac{e^x}{1+e^x}. \tag{C1.2}
\]

`CounterfactualSourceRanking.lean` 证明 softplus 正值、正违反时大于 \(\log2\)、own 导数及 \(m=0,\ell_{\rm own}=\ell_{\rm other}\) 时 \(\sigma(0)=1/2\)。文件也保留 other 导数 \(-\sigma(x)\) 作为一般双分支代数；只有显式 `cross_cf_other_detach=False` 的实验分支使用它，默认 detach 模式不使用。任何模式下 other 源 Z 都 detach，因此不直接训练 other 图像编码器。由于 softplus 对有限 \(x\) 严格为正，它不是“满足边际即精确零”的 hinge；当 \(x\to-\infty\) 才趋近零。

该梯度只说明标量 CE 对 own 路径的导数，不保证图像编码器参数梯度非零、源注意力改变、own/other 差异扩大或检索改善。若 own CE 可由文本先验而非图像降低，C1 也可能只训练语言先验；other 基线不能自动保证梯度具有样本特异性。other 与 own 共享 reader/query 时，把 other 也反向会产生 \(\nabla\ell_{\rm own}-\nabla\ell_{\rm other}\) 的共享参数冲突，因此默认版本显式选择 other stop-gradient；full 对照保留该差分，但二者都不保证语义上正确的分离方向。

**成本、验证与实验结果。** other 源已 detached，且不需再次运行图像编码器；detach 版只需一次 reader + 文本 decoder 前向，不保存 other 激活。full 版保留 other reader/decoder/query 计算图，有额外反向成本。两者都不改变 \(Z\) 连续性，不引入离散瓶颈，B=1/g=1 可安全旁路。实验须报告 own/other CE、\(x\)、有效负源数、梯度范数、换图/zero-attention 固定探针、主任务与 step time；若只降低 own CE 而 other−own 差异不扩大，不能宣称配对对应改善。

2026-12-05 的 0.3B/B=1/g=4/100 步单 seed 对照（w=0.05,m=0.1）：detach 与 full 的固定 16 样本 other−own ΔCE 分别约 −0.00068/−0.00101（sparse 目标）和 −0.00060/−0.00003（dense 目标），reader 换图 Z 差约 0.0005–0.0006，均未建立正确源优势。full 组最后训练 batch 的 own−other 约 −0.056，但固定探针没有对应改善；不能把窗口内 `cross_cf` 下降当成可迁移配对。full 组中位 step time 约 7.10 s，detach 组约 6.04 s。`cross_cf_weight` 保持 0，不继续调权；负源可能语义近似、当前 reader 的样本特异选择很弱，因此这不是所有 pairing 目标的一般否定。详见 [实验报告](../experiments/2026-12-05_counterfactual-source/README.md)。

**C2. 损失量级失衡与 recon 降权诊断（2026-12-06，实验性；默认权重仍为 1）。** 在 grad100 checkpoint 的两个真实 eval microbatch 上，按 `return_contrib` 的同一 PAC/world 口径重建各项加权损失并分别求梯度。shared 参数上，recon 梯度范数为 0.796/0.237，cross 为 0.042/0.058，JEPA 为 0.017/0.031；token 谱、escape、higher、psi_var/h_var/h_cov 的合计约 0.090/0.069。text-thin 上 recon 同样占主导（0.606/0.288），而 image-thin 的反塌缩合计约 0.129/0.068，高于任务梯度。任务合计与反塌缩合计在 shared 上的余弦约 0.09，未显示强烈直接反向；更明显的是**量级失衡与参数位置差异**。这只是两批当前块梯度，不覆盖全 optimizer window、Adam/Adafactor、裁剪、参数分组和多步更新，不能据此宣称 recon 是所有塌缩的原因。

对非负 recon 权重 \(c\)，若 \(g_{\rm rec}=\nabla_\theta\mathcal L_{\rm rec}\)、\(g_{\rm rest}=\nabla_\theta\mathcal L_{\rm rest}\)，则

\[
g(c)=c g_{\rm rec}+g_{\rm rest},\qquad
\|c g_{\rm rec}\|_2=c\|g_{\rm rec}\|_2\quad(c\ge0). \tag{C2.1}
\]

`LossWeightScaling.lean` 已验证一维导数缩放、总导数线性性与范数齐次性。它**不**证明 \(\|g(c)\|\) 单调下降、实际 Adam 更新按同比例缩小、能量必然恢复或跨模态对应改善；若 \(g_{\rm rec}\) 与 \(g_{\rm rest}\) 不正交，缩小 \(c\) 还可能改变方向与冲突。

实验保持其他配置不变，只把 `recon_weight` 从 1.0 降到 0.1（新增 CLI 透传，默认仍 None→1.0）。100 步时图像训练窗 std 从 grad100 的约 0.087 升至 0.160，PR/d=0.00737；recon_txt/cross_txt 为 5.70/6.38，未显示明显崩溃。32 个 held-out 样本的 image online/target std median 为 0.135/0.052，高于此前低能量实验；8 候选 context CE top-1=4/8。扩展到 32 候选、seed 123/456 后，recon01 的 top-1 均为 2/32，平均排名 12.75/11.50，而 grad100 为 17.03/16.97；top-5 分别为 7/32、7/32 对 5/32、4/32。该信号方向一致但幅度有限，pooled top-1 仍为 1/32，且只有单训练 run。故不能把 8 候选结果外推为 32 候选 top-1 改善，也不能宣布对齐成功。200 步延长实验（`steps=200,schedule_steps=100`）中，图像 std/PR 仍约 0.165/0.00856，但 32 候选 context CE 平均排名回落到 16.25/18.13，own−other 约 \(-1.3\times10^{-5}\)/\(-3.0\times10^{-4}\)，100 步的排序优势未持续。因此 `recon_weight` 保持默认 1.0，不把 0.1 转为默认或继续延长；能量维持不等于 reader 配对改善。完整数据见 [梯度平衡报告](../experiments/2026-12-06_gradient-balance/README.md)。

**C3. 序列内中心化 cross-prediction：去掉共同均值，约束相对 token 变化（2026-12-06，默认关闭实验）。** 现有 `cross_pred` 是 reader+predictor 输出与 stop-gradient target Z 的逐位置余弦。真实 token 间余弦约 0.98，提示共同均值/共同方向可能主导该损失；但低余弦数值本身不能证明模型只预测均值，也不能证明中心化一定改善样本对应。

对每条序列 \(b\)，令有效位置集合为 \(S_b\)、\(N_b=|S_b|\)，定义

\[
\mu_b(x)=\frac1{N_b}\sum_{j\in S_b}x_{bj},\qquad
\bar x_{bi}=x_{bi}-\mu_b(x)\quad(i\in S_b). \tag{C3.1}
\]

实验损失只作用于交叉掩码分支已经算出的 \(p_i=P(R(q_i,s))\) 与 \(t_i=\operatorname{sg}(Z^{tgt}_i)\)：

\[
L_{\rm cpc}=\frac{\sum_{b,i\in S_b}m_{bi}\left[1-\cos(\bar p_{bi},\bar t_{bi})\right]}
{\sum_{b,i\in S_b}m_{bi}}. \tag{C3.2}
\]

其中 \(m_{bi}=1\) 仅当原位置有效且 \(\|\bar t_{bi}\|_2>\epsilon_{\rm center}\)；其余位置不进入分子或分母。没有有效目标残差时返回精确零并记录 `valid=False/count=0`，**不把零目标残差上的零向量余弦当作健康预测**。\(\epsilon_{\rm center}\) 是数值门限，不是健康方差阈值。

`CenteredPrediction.lean` 已证明非空有限集合上 \(\sum_{i\in S}\bar x_i=0\) 与常数输入的中心化为零。它不证明余弦门控、浮点实现、参数梯度非零、跨模态语义、收敛或训练收益。中心化只移除**每条序列自己的共同均值向量**，不等于去除前几个主成分、样本级对比或跨模态互协方差；它也不能保证 source 被使用。若 target 只剩很少非零残差位置，有效 token 数会下降，必须同时报告 `cross_pred_center_n_{img,txt}`；小 batch 下不使用跨样本均值，因此 B=1/g=1 有定义（但每条序列的 token 数仍不是独立样本数）。

该项目不新增编码器前向、参数或跨 step 状态，只在已有 `cm_read_*`/target 上做 \(O(BLd)\) 中心化与余弦；与原 `cross_pred` 并行，权重默认 0，并沿用 `cross_mask_weight`、PAC `mscale` 与现有课程/前向开关。原目标仍是绝对方向契约，中心化项只是辅助相对结构压力；不能用它替代 token 反塌缩的绝对幅度约束。实验需同时看原/中心 cross_pred、有效残差数、图像 std/PR、source CE、候选排名与 step time。

2026-12-06 完成 0.3B/B=1/g=4/100 步、w=0.1 的 seed42/43 实验：中心损失均从约 2.0 降至 0.4–0.6 后波动；seed42 的 32 候选 context 平均排名为 12.19/13.59（seed123/456），优于随机基线 16.00/16.84，但 top-1 仅 1/32，seed43 回到 17.91/17.84；all-mask、source CE 与 pooled top-1 均无稳定改善，seed43 的 recon/cross/PR 还明显变差。故 `cross_pred_center_weight` 保持默认 0，不能把单 seed 的排名波动解释为对齐收益。详见 [实验报告](../experiments/2026-12-06_centered-cross-pred/README.md)。

同一报告中的预训练 SigLIP-2 参照曾记录相同 Flickr val 前 32 对 32/32 top-1、own−other cosine=+0.1886，而 JEPA pooled top-1=1/32。**2026-12-07 复核发现该数字使用 `text_max_len=64`、右侧 pad 且未向原生文本塔传 `attention_mask`；当前 HF 加载的 tokenizer 不返回 mask，pooler 又固定取最后位置（pad）。显式 mask 后，L=64 的最后位/EOS/有效内容均值 i2t-top1 仅 4/32、1/32、6/32；未 mask 内容均值为 27/32，不填充真实 EOS 为 1/32。故 32/32 只能视为特定 pad/长度/读出协议下的参考，不是 valid-only JEPA 的公平同空间基线，也不能单独证明成熟表示的语义优势。详见 [原生配对数据与 pad-mask 审计](../experiments/2026-12-07_native-pair-data-audit/README.md)。

**C4. 预训练文本塔前端：固定语义先验与可训练 Z 投影（2026-12-06，已实现但默认关闭实验）。** 随机词嵌入与随机文本主干在 100 步短训中起跑信噪比很弱，而同一批候选上的预训练 SigLIP-2 文本/图像参照曾记录 32/32 top-1；该分数的未 mask 固定 pad 读出限制见上一段与 2026-12-07 审计。即便如此，它也不证明把文本塔接入 JEPA 就能把这些信息 preserve 到共同 \(Z\)，更不证明 reader 会使用图像源。C4 要检验的是：**在不改变现有共同 Z、预测器、reader、谱势和损失主体的前提下，只提高文本输入端的初始表示质量，是否能改善小 batch 对齐与反塌缩。** 非目标包括：不把 SigLIP 的对比 pooled 空间当作 JEPA 的 Z，不增加 pooled 对齐头，不引入离散视觉/文本潜变量，也不宣称预训练塔解决跨样本对应。

对文本 id 序列 \(T\in\{0,\ldots,V_T-1\}^{L_T}\) 与有效位 \(v\in\{0,1\}^{L_T}\)，实验前端定义为

\[
H^0=T_{\theta_0}(T,M_v),\qquad
H^1=P_{\phi}(H^0),\qquad
Z_T=E_{\psi}^{\rm core}(E_{\psi}^{\rm front}(H^1;v)), \tag{C4.1}
\]

其中 \(M_v\) 是 HF 文本塔的 attention mask，\(P_\phi\) 是两层 GELU MLP，\(\theta_0\) 默认冻结，\(\phi\) 与后续前端/核心可训练。文本塔自带绝对位置，故该分支不再叠加旧的学习式内容位置表；但仍把 \(v\) 传给后续 front/core、JEPA、reader 和损失。**不能假设塔输出的 pad 行等于 0**：实测 pad 行可有非零范数；下游有效位屏蔽不可省略。词表、`pad_id`、`mask_id` 必须与文本塔一致。当前适配器使用 SigLIP/Gemma tokenizer 的 \(V_T=256000\)、`pad_id=0`，并显式选择词表中存在但并非 HF 特殊 mask token 的 `mask_id=4`；这是新的输入协议，不能与 LLaDA/字符级 checkpoint 的 decoder 词表或 mask 约定混用。所选固定分辨率文本塔只有 64 个位置，因此实现必须拒绝 \(L_T>64\)，而不是让位置嵌入越界；不同模型的上限以其 `text.config.max_position_embeddings` 为准。

**梯度与 EMA 边界。** 冻结分支在前向中使用 `no_grad`，优化器只更新 \(\phi\) 及后续可训练参数。对固定塔输出 \(h=T_{\theta_0}(T,M_v)\)，标量玩具模型 \(L(\theta_0,\phi)=\ell(P_\phi h)\) 的 **detached 版本**把 \(h\) 当作与 \(\theta_0\) 无关的常数，故 \(\partial L/\partial\theta_0=0\)；同一损失对 \(\phi\) 的导数一般为 \(\ell'(P_\phi h)\,\partial P_\phi h/\partial\phi\)，并不因塔冻结而消失。`TextTowerFrontend.lean` 用 \(L=\ell(pt)\) 的一维实例证明这一“塔常量、投影可导”的对照；它**不**证明真实 PyTorch 图已 detach、所有投影/编码器参数梯度非零、文本语义被保留或样本配对可辨识。未冻结实验分支会保留塔的反向图，与默认分支不是同一显存/计算合同。

在线、target、anchor 共享同一个冻结塔对象；target/anchor 的可训练投影仍各自存在，target 投影照常 EMA，anchor 投影保持冻结。冻结塔不进入 optimizer、EMA 或实验 checkpoint，恢复时由同一模型名/本地路径重新加载；其余投影、前端、核心、decoder 与 tokenizer 元数据必须正常保存恢复。这里的“不写 checkpoint”只适用于固定且可由配置精确重建的塔，不适用于 `freeze_text_tower=False`。恢复时还必须核对 \(V_T\)、\(L_T\) 与 tokenizer 类型，否则可能出现形状匹配但语义 id 错位的静默错误。

**小 batch、连续性与代价。** C4 不新增任何跨样本统计或负样本要求，\(B=1,g=1\) 与梯度累积路径均可运行；文本有效 token 数仍不是独立图像样本数，既有谱势/M̄ 的估计边界完全不变。塔输出与 MLP 都是连续映射，不引入量化瓶颈；文本 decoder 仍使用同一离散交叉熵目标。冻结减少了塔参数梯度与优化器状态，但不免除文本塔前向和激活/权重驻留；额外成本约为 \(O(BL_T^2d_T)\) 的塔注意力及 \(O(BL_Td_Td_h)\) 的投影。0.3B/1B 可训练投影分别约数百万参数，而非把整个预训练文本塔计入可训练参数；确切总数以运行日志为准。GPU 路径沿用 HF/SDPA、bf16、梯度检查点与现有前端编译，不能因“冻结”宣称开销可忽略。为与旧随机文本前端做单因子对照，两组应使用相同的 \(L_T=64\)、图像前端、数据顺序和其余损失开关；与旧 \(L_T=1024\) 运行的曲线差异同时包含长度、padding 与计算量变化，只能作历史参考。

**验证与实验裁决。** 单元测试已覆盖 tokenizer 的 pad/mask/vocab、长度门禁、前向形状、冻结塔训练模式、共享对象、EMA 不更新、checkpoint 省略与恢复，以及 \(B=1,g=4\) 的更新/保存恢复。远程 0.3B/B=1/g=4/100 步三臂对照（LLaDA 随机词表、SigLIP 词表随机 embedding、SigLIP 冻结塔）已完成：两窗口 32 候选 context top-1 为 2/1、0/0、1/1（顺序同上述三臂），SigLIP 塔臂平均排名 15.03/17.22，pooled top-1 均 1/32；塔臂 source own−other CE 为 −0.00601/−0.000018，未形成稳定正确源优势。塔臂文本 EMA-slow/window PR=2.4/1.4，低于 LLaDA 臂 6.6/2.1 和同词表随机臂 4.8/1.9；三臂均有间歇梯度/谱尖峰，塔臂最大 grad norm≈234；事件贡献主要来自 `token_spectral` 并伴随高阶项上升，但历史记录未拆分模态，不能据此归因于 SigLIP、近零特征值或某一数据 batch。故默认仍为 `patch`，不把预训练塔或 256k 词表转为默认，也不宣称小 batch 稳定性改善。完整数值见 [实验报告](../experiments/2026-12-06_siglip-text-frontend/README.md)。

若只有 recon/cross CE 下降而候选 own−other、source 扰动或检索不改善，只能说明语言建模/平均条件先验改善，不能宣称跨模态对齐成功；若文本谱或图像谱恶化，也不能以预训练先验为由忽略反塌缩目标。当前结果支持“更强语言先验并未自动建立样本级对应，且文本谱更集中”这一限定结论；它不是对所有预训练语言前端、解冻、长训练或其他接入方式的一般否定。尖峰来源尚未归因，不能直接归咎于 SigLIP 或某一损失项。

<a id="sec-2.2.16-c5"></a>
**C5. 能量—秩解耦与教师稠密 grounding 的联合优化（方案 A，仅 DEV 设计，尚未实现）。** 现有实验中，recon 降权最明显地恢复了图像能量，但候选排名优势在 200 步消失；迹归一化谱提高了相对 PR，却伴随 std 下降；相关谱降低 corrTop1，却没有改善绝对 PR；SigLIP 文本塔没有改善配对，且文本谱更集中。因此 C5 的假设不是“再叠加一个更强正则”，而是：**用独立的幅度下限防止零能量，用尺度不变的有界谱铰链改善相对秩，再用 token—region 软对应和 reader 偏置提供样本特异的跨模态路径。** 这仍是待验证的联合假设；下列恒等式不保证能量、秩、reader 使用率、真实 grounding 或训练收敛同时改善。

**C5.1 对象、单位与非目标。** 首轮只使用 LLaDA 词表、随机 patch 图像前端和 \(L_T=64\)，避免同时改变文本 id 协议。令在线干净编码为 \(Z^I\in\mathbb R^{B\times N_I\times d}\)、\(Z^T\in\mathbb R^{B\times L_T\times d}\)，有效位为 \(v^I,v^T\)；reader 的文本 query 必须来自既有**掩码上下文** \(\widetilde Q\)，不能为了 CE 捷径改用干净文本。图像 token 数 \(N_I\) 与教师 patch 数 \(N_J\) 可以不同，用确定性区域映射 \(j(k)\) 把学生 patch \(k\) 池化/对应到教师网格；例如学生 patch16 网格上的一个教师 cell 可对应 \(2\times2\) 个学生 patch。所有统计分别报告图像与文本，\(n_m\) 是有效 token 行数而非独立图像数。M̄ 历史按现有规则 detach，只有当前块保留梯度；严格 \(B=1,g=1\) 时 token 行统计通常仍非零，但这不等于有足够多的独立语义样本。

**C5.2 能量项与秩项分离。** 能量继续使用现有 escape，而不是新造一个只约束总迹的标量：

\[
\sigma_{m,j}=\sqrt{(C_m)_{jj}/n_m+\epsilon_{\rm std}},\qquad
L_E^m=\frac1d\sum_{j=1}^d\operatorname{relu}(\tau_E-\sigma_{m,j}),
\quad \tau_E=1. \tag{C5.1}
\]

\(n_m<2\) 或无有效行时沿用现有零/INVALID 协议。它逐维约束绝对幅度，防止“少数方向贡献很大迹、其余维度死亡”被平均迹掩盖；但不保证每个样本或每个语义方向都不塌缩。

对 \(m\in\{I,T\}\)，令 \(\Sigma_m=C_m/n_m\)、\(T_m=\operatorname{tr}\Sigma_m\)、\(S_m=\operatorname{tr}\Sigma_m^2=\|\Sigma_m\|_F^2\)，定义

\[
\mathcal C_m=\frac{S_m}{T_m^2},\qquad
\operatorname{PR}_m=\frac{T_m^2}{S_m}=\frac1{\mathcal C_m},
\qquad
r_m=\min\{d,\,n_m-1,\,r_{\rm cap}\}, \tag{C5.2}
\]

其中 \(2\le r_m\le r_{\rm cap}\le d\) 才启用；首轮可预注册 \(r_{\rm cap}=32\)，避免要求短文本在 \(d=256\) 上强制满秩。**C5.3 只使用每 optimizer step 重置的精确 window 矩**：不相交 microbatch/有效 token 行的 Chan 合并满足中心化秩至多 \(n-1\)。EMA 的 \(n_\alpha\) 是分数计数且混合不同编码器版本，不能据此声称同样的有限并集秩界；若以后对 EMA 谱使用 \(r=n_\alpha-1\)，只能作为启发式并单独验证。候选秩损失为

\[
h_m=\operatorname{relu}(\mathcal C_m-1/r_m),\qquad
L_R^m=h_m^2. \tag{C5.3}
\]

当 \(n_m<3\)、\(r_m<2\)、\(T_m\le\epsilon_T\) 或矩非有限时，返回连接当前 \(C_m\) 的精确零并标记 invalid，不伪造满秩。总秩项按现有 token 模态缩放接口组合为 \(L_R=\omega_I L_R^I+\omega_T L_R^T\)；首轮单卡、adapt 关闭，\(\omega_m\) 明确取实际 PAC 静态权重，DDP world-size 倍率另行核对，不能直接沿用“位置谱不乘 world size”的口径。

对 PSD \(\Sigma_m\)，特征值 \(\lambda_j\ge0\)、\(T=\sum_j\lambda_j\)，有

\[
T^2\le dS,\qquad S\le T^2
\quad\Longrightarrow\quad
1/d\le\mathcal C\le1,\quad 1\le\operatorname{PR}\le d. \tag{C5.4}
\]

对 \(c>0\)，\(\Sigma\mapsto c\Sigma\) 给出 \(T\mapsto cT\)、\(S\mapsto c^2S\)，故

\[
\mathcal C(c\Sigma)=\mathcal C(\Sigma),\qquad
\operatorname{PR}(c\Sigma)=\operatorname{PR}(\Sigma). \tag{C5.5}
\]

在 \(T>0\)、\(2\le r\le d\) 时，

\[
L_R=0\iff \mathcal C\le1/r\iff \operatorname{PR}\ge r. \tag{C5.6}
\]

秩 1 时 \(\mathcal C=1\)，若 \(r>1\) 则 \(L_R=(1-1/r)^2>0\)。因此 C5.3 是**最小参与比铰链**：达到 \(r\) 后不再施压，不要求所有特征值等于 1。\(r=d\) 时零点退化为 \(\mathcal C=1/d\)，由 Cauchy 等号条件对应均匀谱；\(r<d\) 时零点只要求 PR 至少为 \(r\)，并不唯一指定谱形。\(r=1\) 时任何非零谱都满足 PR≥1，故不能作为有效秩目标。

C5.5 只说明前向值对整体缩放不变，**不说明训练动态中能量与秩不再冲突**：二者共享编码器和优化器，梯度、Adam、裁剪与数据窗口仍可相互作用。\(L_R\le(1-1/r)^2<1\) 也只给出前向值有界；当 \(T\to0^+\) 时导数仍含 \(1/T\) 因子，不保证梯度有界。\(T=0\) 的精确常数谱使 C5.2/C5.3 无定义并旁路，不能承担逃逸；必须由 C5.1 或其他机制提供幅度信号。实现时须用 fp32 特征/矩阵计算、明确的 \(T\) 门限、全局梯度裁剪和峰值记录，不能把“有界 loss”写成“不会出现 step 15/18 式尖峰”。其矩阵微分为

\[
\frac{\partial\mathcal C}{\partial\Sigma}
=\frac{2\Sigma}{T^2}-\frac{2S}{T^3}I,\qquad
\frac{\partial L_R}{\partial\Sigma}
=4h\left(\frac{\Sigma}{T^2}-\frac{S}{T^3}I\right)
\quad(h>0), \tag{C5.7}
\]

其中第二项正是尺度不变目标避免“单纯缩小全部特征值”的关键；但合并历史、当前块残差和编码器 Jacobian 后是否产生非零参数梯度，仍需单独测量，不能由 C5.7 推出。

**C5.3 教师 token—region 软分布。** 教师只提供 detached 软目标，不进入学生 Z，也不替代 decoder。候选教师可以是 SigLIP-2，但其 pooled 对比投影并不自动保证逐 token/逐 patch 的 hidden 处于同一稠密语义空间；若使用 `text_projection`/`visual_projection` 处理每个 token/region，必须把这一点当作**待验证前提**，不能由 get_text_features/get_image_features 的 pooled 检索成功推出。实现前先做无训练教师体检：检查短语 top region 是否过度集中于固定网格位置，以及遮挡/打乱 top region 是否显著降低对应分数；体检失败则更换教师或放弃该伪标签，不强行蒸馏。

对 caption 原文中的学生内容 token \(\ell\)，先通过教师与学生 tokenizer 的 offset 或确定性的字符区间重叠得到教师位置集合 \(A_\ell\)；无法对齐、\(A_\ell\) 为空、任一侧被截断、BOS/EOS/pad/mask 与无有效图像区域的 token 不进入蒸馏。若 \(|A_\ell|>1\)，先分别计算教师分布，再做确定性平均 \(\bar p^T_{\ell j}=|A_\ell|^{-1}\sum_{u\in A_\ell}p^T_{uj}\)，其和仍为 1；不能只取同序号子词。数据契约必须保留原始 caption 与字符区间，不能只在 id 序列上猜测。**禁止用“第 \(\ell\) 个 token 对第 \(\ell\) 个 patch”或不同 tokenizer 的同序号直接监督。** 教师在图像网格 \(j=1,\ldots,N_J\) 上产生相似度 \(s^T_{uj}\)，经温度 \(\tau_T\) 的 softmax 得

\[
p^T_{uj}=\frac{\exp(s^T_{uj}/\tau_T)}
{\sum_{k\in\mathcal J}\exp(s^T_{uk}/\tau_T)},\qquad
\Delta^T_\ell=\bar p^T_{(\ell,1)}-\bar p^T_{(\ell,2)}. \tag{C5.8}
\]

首轮只保留 \(\Delta^T_\ell\ge\delta_0\) 的高 margin token，\(\delta_0\) 必须仅由训练集上的教师分布预先标定，并同时报告覆盖率 \(n_G/L_T\)。该门控排除部分平坦/歧义教师分布，但**高 margin 不等于定位正确**；教师也可能自信地给出错误区域。教师看到的图像必须与学生经过相同增强和几何变换；若使用离线缓存，水平翻转、resize 和 patch 网格变化必须同步映射，否则标签位置错位。无法保证这一点时，应在线对同一增强图像计算教师，或首轮对所有对照臂关闭随机翻转，而不是静默使用未同步的旧区域标签。

**C5.4 轻量学生对应头与稠密蒸馏。** 设 \(P^I_{bj}\) 是 \(Z^I\) 在教师网格上的确定性区域池化，\(H^T_{b\ell}\) 是干净文本 \(Z^T\) 的内容位置。新增仅用于该目标的低维投影

\[
u_{b\ell}=W_QH^T_{b\ell},\qquad
v_{bj}=W_KP^I_{bj},\qquad
s^S_{b\ell j}=\frac{\langle u_{b\ell},v_{bj}\rangle}{\tau_S}, \tag{C5.9}
\]

宽度 \(d_g\ll d\)（例如 64），不引入 codebook、离散 argmax 或新的 Transformer 主干。\(H^T\) 直接复用现有文本自重建已经算出的**干净** `txt_tokens`，\(P^I\) 复用干净 `img_tokens`，因此 C5.10 本身不增加编码器前向；教师前向和新增投影仍有成本。学生分布 \(p^S_{\ell\cdot}=\operatorname{softmax}_j(s^S_{\ell j})\)。对通过对齐与置信门控的集合 \(\mathcal G\)，定义交叉熵蒸馏

\[
L_G=
\frac{\sum_{b,\ell\in\mathcal G_b}w_{b\ell}
\left[-\sum_jp^T_{b\ell j}\log p^S_{b\ell j}\right]}
{\sum_{b,\ell\in\mathcal G_b}w_{b\ell}}, \tag{C5.10}
\]

其中 \(w_{b\ell}\in\{0,1\}\) 是上述门控；\(\mathcal G\) 为空时返回连接对应头/编码器的精确零并记录 `ground_valid=False, n_G=0`，不能用均匀分布伪装有监督。\(p^T\) 恒 stop-gradient。该损失沿干净文本与图像区域路径回传，训练对应头和两侧编码器；它不是条件 CE 的答案泄漏路径，因为它不把干净文本送入跨模态 decoder query。

**C5.5 零初始化 reader 软偏置与无答案旁路。** 仅有辅助对应头不能保证现有 reader 使用它。CE reader 的偏置只能由**掩码上下文 query** \(\widetilde Q\) 和图像源计算：为与 C5.4 的干净文本蒸馏头区分，记上下文投影为 \(\widetilde u_{b\ell}=W_Q^R\widetilde H^T_{b\ell}\)、\(\widetilde s^S_{b\ell j}=\langle\widetilde u_{b\ell},v_{bj}\rangle/\tau_R\)，并令 \(b_{b\ell k}=\widetilde s^S_{b\ell j(k)}\)。不得把 C5.4 的干净文本分数直接加到 CE attention；即使 stop-gradient，它也会把被预测 token 的干净身份经偏置传入 decoder，构成前向答案泄漏。干净文本 \(Z^T\) 只用于 C5.10 的辅助蒸馏，不进入 CE query、reader value 或 decoder 的其他输入。

在 attention logits 的 softmax 前加入

\[
a_{\ell kj}=\operatorname{softmax}_j\left(
\frac{q_{\ell}^{\top}k_j}{\sqrt{d_h}}
+g_h\,\operatorname{sg}(b_{\ell j})+M_{\ell j}\right), \tag{C5.11}
\]

其中 \(M\) 是 source/pad mask，\(g_h\) 是零初始化可学习标量（或每头一个标量），`sg` 表示首轮把对应分数对 CE 路径 detach。这样初始 \(g_h=0\) 时 reader 与原路径严格相同；训练后 reader/CE 梯度可以更新 \(g_h\)、q/k 和主干，但不必通过偏置反向干扰对应头。上下文投影是否与蒸馏头共享参数需要显式选择：若共享 \(W_Q\)，必须核对其输入是 \(\widetilde H\) 而非干净 \(H\)；首轮建议使用独立的 \(W_Q^R\)，避免同一投影在两种文本分布上的语义混淆。蒸馏损失仍独立训练 C5.4 头。`sg` 是工程解耦选择，不是唯一方案；不 detach 的联合反传属于另一个未验证变体。偏置是连续、稠密的，不强制 top-1 区域，也不阻断其他 patch。推理保留同一上下文对应头与偏置；教师在推理时不需要。若以后删除该头，必须单独验证 reader 行为变化，不能声称可无损移除。

可选的 other-source 间隔只作为后续消融：对同一文本和教师区域分布，比较 own 与 detached other 图像的期望对应分数，定义 \(\operatorname{softplus}(m+r_{\rm other}-r_{\rm own})\)。严格 \(B=1,g=1\) 无历史时精确旁路；other 可能是近似重复或语义负样本，因此不能保证它是真正负例。首轮建议 \(\lambda_M=0\)，先单独检验 C5.10/C5.11 是否改善 own-source token CE；若只提高教师拟合而没有正确源间隔，再单独研究该项，不把它当作隐藏的充分条件。

**C5.6 总目标与实验顺序。** 首轮起点为 `recon_weight=0.1`，这是利用 C2 能量恢复信号的实验选择，**不是新默认**。总目标抽象为

\[
\mathcal L=\mathcal L_{\rm task}(c_{\rm rec}=0.1)
+\lambda_E\mathcal L_E+\lambda_R\mathcal L_R+\lambda_G\mathcal L_G, \tag{C5.12}
\]

其中 \(\mathcal L_{\rm task}\) 仍含 JEPA、cross、higher、PSI、score 等既有项；C5 不声称这些项已被解决。建议顺序为：

1. **A0 能量对照**：recon=0.1，保留现有 full gauss、escape、higher；
2. **A1 秩替换**：关闭 full gauss（`token_spectral_weight=0`），启用 C5.3 的 \(L_R\)，其余与 A0 相同。这样比较的是“无界 full gauss → 有界相对秩铰链”，不是叠加两个谱项；建议从 \(\lambda_R=0.3\) 开始，但该数值只是实验起点，不与旧 gauss 等效应；
3. **A2 稠密联合**：在 A1 上加入 C5.10/C5.11，先保持 \(\lambda_M=0\)。若 A1 已压低能量或制造尖峰，不进入 A2，也不靠增大 batch 绕过。

三臂均为 0.3B、B=1/g=4、100 步、同数据原始流与相同 \(L_T\)；首轮 seed42，只有出现正向且跨两个 eval 窗口一致的信号才追加 seed43 和必要的 200 步验证。默认配置不变；任何启用字段、头、门控和 checkpoint 新键都必须经过独立配置/恢复测试。对应头与 \(g_h\) 是在线可训练状态，必须进入 optimizer、state_dict 和 resume；教师模型由配置重建且不保存。M̄ 仍按现有 window/EMA 规则保存，C5 的 \(r_m,n_m,T_m\) 是当前统计量，不新增未持久化的跨 step 队列。

**C5.7 小 batch、算力与三档边界。** C5.2 不要求跨样本 pooled 负样本，图像 token 行使 B=1 时通常仍可计算；文本 \(n_T\) 很小时由 \(r_T\) 降低目标或旁路，不能把 \(r<d\) 的秩目标与 \(d=256\) 的 full PR 直接比较。梯度累积仍对各 microbatch 损失等权平均，不等于按全部有效 token 数加权；窗口历史 detach、当前块梯度和 resume 语义与现有 M̄ 相同。C5.10 需要至少一个有效图像区域和一个通过门控的文本 token，空集合精确零。

学生对应头成本为 \(O(BL_TN_Jd_g)\)，相对现有 decoder 大词表 CE 较小；C5.11 在已有 reader attention 上增加 \(O(BH L_qN_I)\) 的偏置项，不增加序列长度或 Transformer 层。但完整加性 \([B,L_q,N_I]\) bias 可能使 SDPA 无法走最快 FlashAttention 路径，必须记录中位 step time、峰值显存和实际 kernel；不能宣称“几乎零成本”。若性能不可接受，可只在一个 grounding head 使用显式分数、保留其他头的原 SDPA，或把偏置限制到低秩/区域级；这些是新的实现变体，需重新核对数学与验证。CPU tiny/small 用小 \(d_g,r_{\rm cap}\) 验证代数、空集合、梯度和保存恢复；0.3B/1B 使用同一配置字段和 SDPA/bf16；7B 不改变公式，只按 token 数核算 attention bias 显存。教师在线前向是额外成本，离线缓存则增加数据一致性约束，二者必须在报告中明确区分。

**C5.8 Lean 证据状态。** `MinimumParticipationRatio.lean` 已证明：在 \(d>0\) 上 \(T^2\le dS\)；非负谱上 \(S\le T^2\)；\(c>0\) 时 concentration/loss 整体尺度不变；\(r>0,T>0\) 时 \(L_R=0\iff r\le\mathrm{PR}\)；秩 1、\(r>1\) 时 \(L_R>0\)；以及 \(r=1\) 时任意正迹非负谱零损失。未形式化动态 \(r=\min(d,n-1,r_{\rm cap})\)、零迹/非有限旁路、PSD 矩阵到特征值的转换、浮点协议、矩阵或编码器参数梯度、DDP、训练收敛、能量保持、教师定位或任何实验收益。证明通过不授权直接启用 C5；实现前仍需明确 window-only \(n\)、有效序列计数、实际 PAC/world 缩放和 CPU B=1/g=4 回归。

**C5.9 替代构造与不可推出的结论。** 只使用 recon 降权（方案 B）改动更小，但没有直接稠密对应目标；无教师 Sinkhorn/区域对比（方案 C）不需要伪标签，却在 B=1、近均匀 attention 下更易退化为均匀匹配或少数 patch 垄断。C5 选择教师软标签是为了先降低搜索难度，不是证明教师对应为真。相对秩铰链也不是唯一选择：相关谱只处理非对角相关，迹归一化谱已显示压能量风险；C5.3 的区别是最小秩目标与 \(r_{\rm cap}\)，但仍需实验检验。

C5.4–C5.6 的有限非负谱代数现已由 C5.8 覆盖；其余空有效集合的零归一化、masked softmax 的非负/归一性，以及 \(g_h=0\) 时 reader 零门控偏置退化为原 attention **尚未形式化**。即使全部通过，也只覆盖有限代数、归一化和零门控，不证明 PSD 矩阵到特征值的全部数值协议、真实 autograd、教师定位正确性、当前编码器梯度非零、own/other 间隔、跨模态语义、收敛或训练收益。字符区间对齐、增强同步、kernel、checkpoint 与 B=1 更新由 Python/真机测试覆盖，不能由 Lean 替代。

**C5.10 A1 短程实验裁决（2026-12-06）。** 已按上述定义接入默认关闭的 `token_mpr_weight`、`token_mpr_r_cap=32` 与 `token_mpr_eps`，使用 `calib⊕window` 联合矩；CPU 新增零集/尺度不变/旁路、贡献对账和 B=1/g=4 测试。0.3B/B=1/g=4/30 步、w=0.3、关闭 full gauss、recon 保持 1.0 的单 seed 实验未通过：32 个 held-out 样本的图像 online 聚合谱为 `n=32768, std_med=0.00902, dead<0.02=99.22%, PR=3.93, rank99=156`，文本 PR≈1.26；checkpoint window 图像 std=0.0091、dead=98.44%、PR≈3.4。后期 step30 JEPA/cross_pred≈1.30/1.35。context 候选平均排名 13.375、other−own≈+0.000279，source other−own≈+0.000502，但 all-mask 为负、top-1=1/32、pooled top-1=1/32，不能据此宣称配对改善。因此 **A1 否决，不进入 A2 教师联合，不转默认，不继续调同一权重**。这只否定当前 30 步配方，不证明所有 r_cap/权重/能量门控或更长训练无效；但“PR 上升而绝对能量近零”已足以否定把该相对秩改善称为反塌缩成功。详见 [实验报告](../experiments/2026-12-06_min-pr-hinge/README.md)。

**C5.10b 教师体检否决稠密伪标签（2026-12-06）。** 在 32 个 held-out 样本上，对 SigLIP-2 文本内容 token 的 last hidden 施加 pooled text head，再与 196 个视觉 patch hidden 归一化并 softmax：平均 top1 概率≈0.00546（均匀 1/196≈0.00510）、margin≈3.6e−5、熵≈5.278（均匀 ln196≈5.278）。256 次 token 对应遮挡中，top1/top4 区域对全局 pooled 图文分数的平均变化为 +0.00091/+0.00354，随机4/bottom4 为 +0.00349/+0.00443；没有 top 区域更重要的特异下降。故 **C5.10/C5.11 的教师区域蒸馏与 reader 偏置不进入实现**。这只否决“last hidden + pooled text head”的低成本 dense-similarity 伪标签及当前全局遮挡体检，不排除其他层、attention、prompt 或教师；pooled 检索成功不能作为稠密定位前提。详见 [教师体检报告](../experiments/2026-12-06_teacher-grounding-health/README.md)。

**C5.11 预注册验收与否决条件。** 为避免再次只挑有利指标，能量、秩和对应必须同时报告：

- **能量**：固定 32 个 held-out 样本的聚合有效 token \(\sigma\) 中位数、`dead<0.02` 比例、online/target 分开；不能只看训练窗最后一块。相对 A0，A1/A2 的 std 中位数下降超过 10% 或 dead 比例上升，不称为能量改善；
- **秩**：在相同样本集合、相近 \(n_m\) 下报告 PR、top1、rank99 与实际 \(r_m\)，并使用聚合协方差而非最后一对 token。PR 上升同时 std 明显下降，只能记为“相对谱重分配”，不算成功；
- **稠密对应**：报告被门控 token 的教师覆盖率、学生对教师分布的 KL/top1、reader 在教师 top-k 区域的注意力质量，以及**逐目标 token 的 own−other 图像 CE 间隔**和 own 更优比例。注意力质量不是因果证据，必须配合换图/去偏置消融；pooled 32 候选与检索作为次级指标，不再代替 token 级主验收；
- **稳定性**：全程 NaN/Inf、最大 grad norm、谱损失峰值、step time 与显存。单次尖峰后恢复不能写成“稳定”；
- **裁决**：若 A1 在能量不下降时仍无 held-out PR/rank99 改善，则停止 C5.3 的调权；若 A2 降低教师 KL 却没有改善 own−other token CE，则只能声称拟合了教师伪标签，不能声称建立了真实跨模态对应。若两个 eval 窗口方向不一致或仅单 seed 有效，不转默认、不扩大 B。若没有独立人工/框标注，最终结论必须限定为“教师一致性与源条件使用改善”，不是人类意义上的 grounding 已验证。

<a id="sec-2.2.16-c6"></a>
**C6. 逐 token 冻结锚回归：不依赖批离散度的表示级逃逸候选（仅 DEV，默认关闭）。** MPR/within 实验后，图像 online 出现 std median≈0.009、dead≈99%，而 escape 原始损失仍约 0.89。这不能简单解释为“escape 没开”：\(\partial L_{\rm esc}/\partial\sigma_j\) 在零附近非零，但中心化 token 离差趋零时，\(\partial\sigma_j/\partial z_{b\ell}\) 与残差成正比，当前块表示梯度仍会消失；历史均值差也只提供均值方向，不保证每个位置恢复差异。现有 Gram anchor 先逐 token L2 归一化，只约束两两余弦，不约束绝对幅度；其贡献在近期 run 中仅约 \(10^{-4}\)–\(10^{-3}\)。因此检验一个更直接的外部参考：

\[
L_A^m=\frac{\sum_{b,\ell}v^m_{b\ell}\|Z^m_{b\ell}-A^m_{b\ell}\|_2^2}
{d\sum_{b,\ell}v^m_{b\ell}},\qquad m\in\{I,T\}, \tag{C6.1}
\]

其中 \(Z^m\) 是**未掩码干净在线分支**（不是 JEPA 的 masked context），\(A^m\) 是同一未掩码输入在冻结初始编码器上的对应 token，stop-gradient，位置/有效位与在线一致；不做 L2 归一化、不池化、不经过 predictor 或 decoder。总项按现有 `mscale` 组合两模态，与 Gram 项一样不额外乘 DDP world size；首轮独立权重 `token_anchor_weight`，不复用 Gram 的 0.1，也不改变 Gram。空有效集合返回连接在线 Z 的精确零；`anchor_frozen=False` 时开启该损失是配置错误，必须显式报错而不是静默零损失。

**命题与边界。** `FrozenTokenAnchor.lean` 已证明：有限平方和非负；\(L_A=0\) 当且仅当每个被比较坐标 \(Z_{b\ell j}=A_{b\ell j}\)；标量二次函数导数为 \(2(z-a)v\)；若在线序列在位置 \(i\) 为常数 \(c\)，而 \(a_i\ne c\)，沿仅作用于该位置的 \(v_i=a_i-c\) 的方向导数严格为负。它还给出参数链式法则的标量条件：残差 \(z-a\ne0\) 与局部 Jacobian \(z'\ne0\) 同时成立才保证参数导数非零。**未证明**真实冻结锚非退化、含语义、与后续共享核心坐标相容、一般编码器 Jacobian 非零、跨位置/模态梯度不抵消、Adam 更新有效、训练稳定或跨模态配对改善。冻结随机锚只是输入特异的初始几何参考，不是正确语义目标；过强拟合它可能阻碍学习，故权重必须从短程对照而非“越大越好”选择。

**小 batch、成本与实验门禁。** C6.1 不使用跨样本协方差或负样本，严格 \(B=1,g=1\) 也有逐位置路径；梯度累积仍按 microbatch 等权平均，不能称为全窗口 token 加权。复用现有 anchor 前向，不增加可训练参数、M̄ 槽位或 checkpoint 状态；代价是已有冻结编码器前向（在 Gram 或本项任一开启时执行）和逐元素平方，显存随 \(BLd\)，不产生 \(L^2\) Gram。三档共用同一实现，GPU 走现有 bf16 编码器与逐元素运算；需记录 step time/峰值显存，不能宣称零开销。

首轮 0.3B/B=1/g=4/30 步只检验 `token_anchor_weight∈{0.05,0.2}` 中的一个预注册值（建议 0.05），保留 gauss=0.3、higher=0.1、escape=0.5、recon=1.0，不同时改 recon/MPR/within。必须同时报告 escape/anchor/score 的实际加权贡献、逐模态参数梯度、图像/文本聚合 std/dead/PR、JEPA/cross_pred、候选/source/pooled 与 step time。若只有 anchor loss 下降而 held-out 能量、PR、任务或配对恶化，不转默认；若能量恢复但配对无改善，只能称为表示保持；若仍出现近零离差或后期任务瞬态，停止调同一权重并重新审查 anchor 坐标与共享核心。

<a id="sec-2.2.16-c7"></a>
**C7. 居中冻结锚几何保持：只约束序列内变化（仅 DEV，数学候选，未实现）。** C6 的逐 token 锚回归同时约束共同均值和局部几何，可能与共享 Z 的整体漂移/模态尺度学习冲突。C7 只保持未掩码干净在线分支与同一未掩码冻结锚的**序列内去均值差**。对非空有效位置集合 \(s_g\)、\(N_g=|s_g|\)、坐标 \(j\)，定义

\[
\mu^x_{gj}=\frac1{N_g}\sum_{i\in s_g}x_{gij},\qquad
r^x_{gij}=x_{gij}-\mu^x_{gj},
\]

\[
\delta_{gij}=r^z_{gij}-r^a_{gij},\qquad
E_g(x)=\frac1{dN_g}\sum_{i\in s_g}\sum_{j=1}^d(r^x_{gij})^2,
\]

\[
L_g=\frac1{dN_g}\sum_{i\in s_g}\sum_j\delta_{gij}^2,\qquad
L_C=\frac{\sum_gN_gL_g}{\sum_gN_g}
=\frac{\sum_{g,i\in s_g,j}\delta_{gij}^2}{d\sum_gN_g}. \tag{C7.1}
\]

锚 \(a\) stop-gradient，在线 \(z\) 保留梯度；空序列剔除，\(N=\sum_gN_g=0\) 时返回连接在线 Z 的精确零，不能伪造健康。\(N_g=1\) 时 \(r^z=r^a=0\)，故该序列 \(L_g=0\)；这不等于序列语义健康，只是没有可比较的内部位置几何。实现时应报告有效序列数、\(N_g=1\) 比例和锚 \(E_g(a)\)，不能把单 token 序列计入“锚几何已验证”的证据。

**能量恒等式与零集。** 令 \(\langle u,v\rangle_g=(dN_g)^{-1}\sum_{i,j}u_{ij}v_{ij}\)，则

\[
L_g=E_g(z)+E_g(a)-2\langle r^z,r^a\rangle_g. \tag{C7.2}
\]

由平方和非负，\(L_g\ge0\)；在 \(d>0,N_g>0\) 时 \(L_g=0\iff\forall i\in s_g,j,\ r^z_{gij}=r^a_{gij}\)，从而 \(E_g(z)=E_g(a)\)。反向三角不等式给出 \(\sqrt{L_g}\ge|\sqrt{E_g(z)}-\sqrt{E_g(a)}|\)，且 \(L_g\le2(E_g(z)+E_g(a))\)。这些关系只说明居中能量和几何距离，不说明协方差秩、逐维方差、跨模态对应或语义。

**一阶梯度与“常数在线”witness。** 对任意切方向 \(v\)，中心化是线性的：沿 \(z^{(t)}=z+tv\)，有 \(r^{z^{(t)}}=r^z+t r^v\)。又因 \(\sum_{i\in s_g}\delta_{gij}=0\)，均值项在求和后抵消：

\[
\left.\frac{dL_g(z^{(t)})}{dt}\right|_{0}
=\frac{2}{dN_g}\sum_{i,j}\delta_{gij}r^v_{gij}
=\frac{2}{dN_g}\sum_{i,j}\delta_{gij}v_{gij}. \tag{C7.3}
\]

因此对实际坐标 \(z_{gij}\) 的偏导为 \(2\delta_{gij}/(dN_g)\)。若在线序列为常数 \(z_{gi}=c\)，则 \(r^z=0\)、\(\delta=-r^a\)，取 \(v=r^a\) 得

\[
\left.\frac{dL_g}{dt}\right|_{0}
=-\frac{2}{dN_g}\sum_{i,j}(r^a_{gij})^2=-2E_g(a)<0
\quad\text{当 }E_g(a)>0. \tag{C7.4}
\]

这与全局/序列内方差 hinge 在精确常数处的一阶消失不同：C7 仍有指向锚内部几何的表示级下降方向。但它**不保证**编码器参数梯度非零：参数导数还乘编码器 Jacobian，共享 trunk、所有有效位置、模态和其他损失的梯度可能抵消；也不保证 Adam 更新后 \(E_w\) 上升、训练稳定或跨模态配对改善。

**反向风险与适用前提。** 若锚在序列内本身恒定，即 \(r^a=0\)，则 \(L_g=E_g(z)\)，其零集是**任意常数在线序列**。此时 C7 会主动压制 token 间变化，必须禁止把它当作反塌缩项。即使锚非恒定，它也只是初始输入特异几何，不是语义正确目标；过强约束可能阻碍共享 Z 学习新几何。实施前必须按序列检查锚 \(E_g(a)>0\)、逐维 std/PR 和 \(N_g\) 覆盖；anchor30 的现有诊断显示 B=1 下图像/文本锚的局部中心能量在多个 step 约为 0.06/0.057。2026-12-06 的只读逐序列审计进一步在 `anchordiag30.pt` 的 32 held-out + 32 train 样本（128 个模态序列）中未发现单 token、空序列或 \(E_g(a)\le0.01\)，支持本次样本的非恒定覆盖；但逐序列 PR 中位数仅约 2.05–2.50，且短文本受 \(N_g-1\) 秩上界限制，故仍不证明逐维秩健康或语义正确，详见 [审计报告](../experiments/2026-12-06_centered-anchor-audit/README.md)。

**小 batch、DDP、恢复与成本。** C7 不依赖跨样本协方差、负样本或 M̄，严格 B=1,g=1 只要 \(N_g\ge2\) 就有非零几何项；g>1 时训练循环对各 microbatch 的损失平均，不等于跨全部 g 的 token 全局加权。DDP 梯度归约也不自动实现全局 token 加权，除非另做计数 all-reduce；首轮应明确为 rank-local microbatch 归一化。它不增加可训练参数、优化器状态或 checkpoint 字段，resume 无需新统计。计算为每序列均值和逐元素平方，\(O(BLd)\) 时间/额外激活，无 \(d\times d\) Gram、eigh 或 \(L^2\) 注意力矩阵；若 Gram/C6 已开启则复用 anchor 前向，否则需要一次额外冻结编码器前向。GPU 可走向量化 mean/平方，均值累计建议 fp32；真实 kernel、 bf16 数值误差、峰值显存和 step time 仍需实测。

**替代构造与实验门禁。** 相比 C6，C7 不约束共同均值；相比 within 方差，它在在线常数且锚有变化时仍有直接表示梯度；相比 MPR，它不是尺度不变的，不会把近零噪声上的相对 PR 上升误当成功。但它也不直接优化有效秩或跨模态对应。截至 2026-12-06，`CenteredFrozenAnchor.lean` 已通过 `lake env lean LeanMath/Encoder/CenteredFrozenAnchor.lean`，覆盖非负、零集、零集能量相等、平移不变、单 token/空集合、能量展开与上下界、反向三角不等式、一般方向导数与单坐标偏导、常数在线负方向 witness、锚恒定时的常数零集，以及多序列 token 加权恒等式；不覆盖真实 anchor 逐维质量、参数 Jacobian、DDP 通信、浮点协议、收敛或语义。现有 `token_local_center_energy_*anchor` 诊断在 B=1 时就是单序列居中能量，在 B>1 时若先把整个 microbatch 的有效行合并则不是 C7 的逐序列量；实现时必须新增按序列计数的诊断，不能把二者混用。

实现必须等上述证明通过，并新增有效位/空集合/单 token/梯度公式/anchor detach/平移不变 CPU 测试及 B=1/g=1、B=1/g=4 更新回归。C7 原始单因子方案保留为对照；其首轮实验尚未实施。后续 C8 采用不同的锚能量归一化与联合验收，不能把两者的权重数值直接比较。

<a id="sec-2.2.16-c8"></a>
**C8. 锚能量归一化 C7 + 绝对能量门控的序列内 PR（DEV；CPU 已实现，默认关闭；E1 30 步未通过，E2 未运行）。** C7 审计显示锚在 32 eval + 32 train 样本中均非恒定，但原始 \(E_a\) 仅约 0.05–0.06、online 图像 \(E_z\) 约 0.005；若直接取 \(w_C=0.05\)，原始 C7 的数值和实际加权贡献偏小。与此同时，MPR 实验证明尺度不变 PR 可在 std≈0.009、dead≈99% 时上升，故 C8 不把 PR 当作独立的健康替代，而将其放在绝对能量门之后。

**C8.1 合格集合与锚能量归一化。** 对模态 \(m\) 的当前 microbatch，令 \(s_g\) 为有效位置，\(N_g=|s_g|\)，\(E_g(x)\)、\(L_g\)、\(r^x\) 沿用 C7.1。首轮合格集合为

\[
Q_C=\{g:N_g\ge2,\ E_g(a)\ge E_{\min}^a\},\qquad E_{\min}^a=0.01.
\]

阈值是本次审计后的预注册实验起点，不是普适常数；必须同时报告 \(|Q_C|\)、被排除 token 数和排除原因。锚 \(a\) stop-gradient，\(E_g(a)\) 只作资格筛选和归一化常数。定义

\[
N_Q=\sum_{g\in Q_C}N_g,\quad
A_Q=\frac{\sum_{g\in Q_C}N_gE_g(a)}{N_Q},\quad
\bar L_C=\frac{\sum_{g\in Q_C}N_gL_g}{N_Q},\quad
L_{CN}=\frac{\bar L_C}{A_Q}
=\frac{\sum_{g\in Q_C}dN_gL_g}{\sum_{g\in Q_C}dN_gE_g(a)}
=\frac{\sum_{g\in Q_C}R^L_g}{\sum_{g\in Q_C}R^A_g}, \tag{C8.1}
\]

其中 \(R^L_g=\sum_{i\in s_g,j}\delta_{gij}^2\)、\(R^A_g=\sum_{i\in s_g,j}(r^a_{gij})^2\)。最后一个等号使实现无需先除 \(dN_Q\) 再除 \(A_Q\)，但仅在 \(A_Q>0\) 时使用。\(Q_C\) 为空或 \(A_Q\le0\) 时返回连接在线 Z 的精确零并标记 `INVALID`，不得把零损失解释为健康。逐模态分别归一化，再沿用现有 `mscale` 组合；不把图像和文本拼接成一个大集合，避免 \(N_I\gg N_T\) 淹没文本。

**C8.2 零集、常数 witness 与梯度缩放。** 在 \(A_Q>0\) 下，\(L_{CN}\ge0\)，且

\[
L_{CN}=0\iff\forall g\in Q_C,\ i\in s_g,\ j,\quad r^z_{gij}=r^a_{gij}. \tag{C8.2}
\]

若所有合格在线序列在各自序列内为常数，则 \(r^z=0\)、\(R^L_g=R^A_g\)，故 \(L_{CN}=1\)。沿 \(z^{(t)}=z+tv\)，记 \(D_R=2\sum_{g\in Q_C,i,j}\delta_{gij}v_{gij}\)，则

\[
\left.\frac{dL_{CN}}{dt}\right|_0=\frac{D_R}{\sum_{g\in Q_C}R^A_g}
=\frac{1}{A_Q}\left.\frac{d\bar L_C}{dt}\right|_0. \tag{C8.3}
\]

这只是表示空间导数的缩放；不保证编码器参数 Jacobian、跨位置/模态求和或 Adam 更新非零。由于分母 detach，归一化不产生锚能量的二阶项；不得把 \(A_Q\) 对在线或锚参数求导。

**C8.3 当前 microbatch 的组内 PR。** 另对 \(N_g\ge2\) 的序列集合 \(Q_R\) 计算 \(r^z\) 与组内未缩放离差 Gram

\[
C_w=\sum_{g\in Q_R}\sum_{i\in s_g}(z_{gi}-\mu^z_g)(z_{gi}-\mu^z_g)^\top,
\qquad N_R=\sum_{g\in Q_R}N_g,\qquad \Sigma_w=C_w/N_R.
\]

令 \(T=\operatorname{tr}\Sigma_w>0\)、\(S=\|\Sigma_w\|_F^2\)、\(\mathrm{PR}=T^2/S\)，并定义

\[
r=\min\left\{d,\ r_{\rm cap},\ \sum_{g\in Q_R}\min(d,N_g-1)\right\},
\quad r_{\rm cap}=4, \tag{C8.4}
\]

\[
L_{PR}=\left[\operatorname{relu}\left(\frac{S}{T^2}-\frac1r\right)\right]^2.
\]

首轮取 \(r_{\rm cap}=4\) 是工程起点，不宣称它足以恢复 \(d=256\) 的语义秩。\(r<2\)、\(T\le\epsilon_T\)、非有限值或 \(Q_R\) 为空时精确零旁路且 `valid=False`；不能用伪特征值或 epsI 填满短文本的零空间。对 PSD \(\Sigma_w\)，C5/MPR 的有限谱代数给出 \(L_{PR}=0\iff\mathrm{PR}\ge r\)（\(r>0,T>0\)），但不证明矩阵到特征值接口、动态 \(r\) 的 autograd、实际非零方向数或参数梯度。组内秩上界沿用 `RankDeficiencyMemory.lean` 的 \(W\) 秩结论；达到 \(r\) 只是相对集中达标，不是满秩或语义正确。

**C8.4 detach 的绝对能量门。** 在与 PR 相同的 \(Q_R\) 上计算 token 加权的 \(E_z=\sum_gN_gE_g(z)/N_R\)（没有合格序列时 \(E_z=0\)），定义

\[
\gamma=\operatorname{clip}_{[0,1]}
\frac{E_z-E_{\rm low}}{E_{\rm high}-E_{\rm low}},
\qquad E_{\rm low}=0.01,\quad E_{\rm high}=0.03, \tag{C8.5}
\]

并令 \(L_{PRG}=\gamma L_{PR}\)。\(E_{\rm high}>E_{\rm low}>0\)；\(E_z\le E_{\rm low}\) 时 \(\gamma=0\)，\(E_z\ge E_{\rm high}\) 时 \(\gamma=1\)，中间线性。\(E_z\) 和 \(\gamma\) 均 detach，只作为 PR 的乘性门，不让门控本身对在线表示反传。因此低能量阶段 PR 不施压，C8 的直接逃逸来自 C8.2；能量恢复后 PR 才逐步加入。\(E_z\) 是平均居中平方能量，不等于 std 中位数或 dead 比例，验收仍须分别报告后两者。若 \(\gamma=0\)，\(L_{PRG}=0\) 不表示 PR 健康；只有 \(\gamma>0\) 且 \(L_{PR}=0\) 才能按 C8.3 解释为相对秩达标。截至 2026-12-06，`CenteredAnchorEnergyGate.lean` 已通过 `lake env lean LeanMath/Encoder/CenteredAnchorEnergyGate.lean` 及全根 `lake build LeanMath`：覆盖归一化非负/零集/空旁路、常数在线 \(L_{CN}=1\)、方向导数与常数在线锚切向 \(-2\)、能量门三段性质、门控 PR 的零值解释、动态秩 cap 算术，并复用 MPR 的 \(PR\ge r\) 零集；未覆盖真实矩阵秩、动态 r 的完整 autograd、参数梯度、DDP、收敛或实验收益。

**C8.5 小 batch、DDP、恢复和成本。** C8 不使用跨 step 的 M̄ window/EMA 或跨样本负样本。严格 B=1,g=1 时，只要当前序列 \(N_g\ge2\)，C7-N 与 PR 都可计算；\(N_g=1\) 时二者均无局部几何。g>1 时各 microbatch 独立计算并由训练循环平均，不等于全 g 的 token 全局加权。DDP 的 rank 等权归约也不自动实现全局 token 加权；首轮单卡验证，若启用 DDP 必须显式记录是否沿用现有 `world`/`escale` 约定，不能宣称已完成全局归一化。无新增可训练参数、优化器状态或 checkpoint 统计；新配置字段仍需旧 cfg 过滤与恢复测试。C7-N 为 \(O(BLd)\)，PR 的 \(C_w\) 与 Frobenius 项为 \(O(BLd^2)\)，不需要 eigvalsh；若只记录 PR 而不反传，可在诊断步用 fp32 特征分解。必须实测 step time/显存，不能沿用“无 eigh 所以零成本”的说法。

**C8.6 实验拆分与联合验收。** 为避免单位协方差/高阶目标与 \(E_a≈0.05\) 的尺度互相冲突，E1/E2 显式关闭 `token_spectral`、`escape`、`higher_order`、C6、MPR、within、corr、pos、paired contrast/HSIC；保持 `recon=1.0`、`cross=0.5`、`jepa=1.0`、Gram=0.1、PAC、共享 lr 和其他默认项。该开关组合与 anchor30 不同，故历史 anchor30 不是严格单因子对照；若资源允许，应增加同开关组合但 C8 两项均关的 E0，或至少把 E1 仅视为与预注册阈值比较的筛选实验。

- **E1：C7-N 单因子**，建议 `w_C=0.1`，PR 关，0.3B/B=1/g=4/30 步/seed42。先检查 \(E_z\)、std、dead、任务瞬态和实际梯度；若能量继续恶化或后期 JEPA/cross_pred 异常加剧，停止，不进入 E2。
- **E2：C7-N + 门控 PR**，`w_PR=0.1`、`r_cap=4`，其余与 E1 相同。只有 E1 未出现能量或稳定性否决时才运行；E2−E1 才估计 PR 的增量效果。

固定 32 个 held-out 样本，能量与秩必须同时报告：图像 std 中位数目标 ≥0.06、dead≤5%，文本 std≥0.10、dead≤2%，且相对 anchor30 对应 std 降幅不超过 10%、dead 不得增加超过 5 个百分点；图像聚合 PR≥2.0、rank99≥16，文本 PR≥1.5、rank99≥8。PR 阈值不是理论最优值，必须同时报告逐序列 PR/rank99、实际 \(r\)、\(Q_C/Q_R\) 覆盖率、\(\gamma\)、PR 有效率与 \(E_z\)，不能用聚合 PR 掩盖单序列低能量或短文本秩上界。稳定性要求无 NaN/Inf、无持续后期 JEPA/cross_pred 异常，并记录最大 grad norm 和 step time。配对/候选/source/pooled 仅作次级验收；若几何改善而配对无改善，只能称为表示健康改善。

单 seed/30 步达到阈值只允许进入 seed43 与必要的 100 步复核，不直接转默认。若 PR 在 \(\gamma>0\) 后引发能量下降或任务瞬态，应停止该 PR 权重/阈值组合，不以增大 batch、关闭能量验收或继续调权绕过。

**C8.6b 实现口径修正（2026-12-06）。** CPU 审查发现归一化实现曾写成 `raw_l / clamp_min(raw_a,1)`，与 C8.1 的 \(R^L/R^A\) 不一致：当 \(0<R^A<1\) 时会额外缩小损失。已改为仅在非正/非有限分母时走精确零旁路，正分母直接相除；`online_energy` 诊断也已限定为同一 \(Q_C\) 的在线能量，不再混入被排除序列。新增 \(R^A=0.16<1\) 的常数在线回归和不合格高能量序列排除测试。E1 的 step30 原始损失≈1.18 表明该点未触发 clamp，但不能据此保证所有 step/microbatch 均未受影响；旧 E1 的逐点数值不自动等于修复后公式，后续复现必须使用修正版并保留此边界。

**C8.6c E0 同开关对照（2026-12-06）。** 为区分 C7-N 与关闭 gauss/escape/higher 的共同漂移，E0 使用与 E1 相同代码、数据、seed 和其余开关，仅令 C7-N=0。step30 E0/E1 图像 std=0.0345/0.2268、within-PR≈1.62/1.09、within-top1=0.763/0.958；32 样本 held-out 聚合 std=0.0243/0.1776、dead=40.6%/0%、PR=1.52/1.08、rank99=24/3。E0 同样未通过联合验收，E1 则表现为“能量提高但方向更集中”，故 C7-N 并非完全无效，也不是只缺少权重。E0 step27 另有 grad norm≈33.8、图像 std≈0.789 的单步瞬态，不能把稳定性简单归因于 C7-N。两臂检索 top-1 均为 1/32。E2 继续暂停，下一步为 G1 逐参数梯度/更新归因与弱方向谱形目标，详见 [E0 报告](../experiments/2026-12-06_c8-e0-control/README.md)。

**C8.6d G1 梯度归因（2026-12-06）。** 在 E1 step30 checkpoint 的两个真实 held-out batch 上，C7-N 的全可训练参数梯度范数约 0.112/0.092，与 JEPA≈0.11 同量级、小于 recon≈1.4；image frontend/shared core 代表层梯度均值约 0.0031/0.0081，均非零。C7-N 与 recon/cross/JEPA 在 shared core 上近似正交（逐 batch 余弦约 −0.08～+0.05），不支持“recon 直接反向压制”；它与 psi_var/psi_h_var 的代表层余弦均值约 −0.38～−0.50，存在较稳定反向。历史组范数也显示 E1 anchor 梯度高于 E0。故“C7-N 无梯度/权重太小”不是主要解释，优先处理与 psi 方差/高阶目标的冲突，并评估直接弱方向谱形。**逐损失 Adam 更新分解未完成**：bitsandbytes 量化状态移植到克隆优化器产生 NaN，已弃用；上述结论只是 2 个 batch、代表参数的梯度几何，不是历史更新因果证明。详见 [G1 报告](../experiments/2026-12-06_c8-g1-gradient/README.md)。

**C8.7 E1 结果与归因更正（2026-12-06）。** C7-N w=0.1 的 0.3B/B=1/g=4/30 步实验已完成，PR 未开。step30 图像/文本 std≈0.227/0.137、局部 \(E_z≈0.0535/0.0282\)，但全局 top1≈0.974/0.961、PR≈1.05/1.08；当前块序列内 PR 也仅约 1.09/1.07、top1≈0.958/0.964，远未达到联合秩门槛。C7-N 原始损失 step30≈1.177、实际贡献≈0.057，未明显趋近零。后期 JEPA/cross_pred≈0.0186/0.0192 较平稳。

初版“step3/17/25 图像能量尖峰 28.8/127.6/80.0”经复核是**无合格序列时的诊断除零/跨 microbatch 平均伪影**；同期独立局部居中能量仅约 0.0013/0.0176/0.0089，不支持真实能量爆炸。诊断已修为无定义时缺席、只对有效观测平均，损失公式不变。当前证据支持“序列内弱方向未保持、锚回归被高能量方向主导”，但不证明“权重过小”或 C7-N 的单独因果效应，因为缺少同开关 E0 与逐参数梯度/更新余弦。因此 **E2 暂缓，不转默认，不直接调大同一权重**。下一步先做 E0 对照与 G1 梯度归因；若继续锚回归，应另立 C9 的方向/坐标能量均衡归一化并重新过 Lean。本次没有 held-out GPU 探针，dead/rank99/配对结论仍空缺；训练窗 PR 不能与 held-out 聚合谱混写。详见 [E1 报告](../experiments/2026-12-06_c8-e1-c7n/README.md)。

<a id="sec-2.2.16-c9"></a>
**C9. 锚谱插值的 top-\(r\) 目标与低能量/低秩标记（DEV；CPU/GPU 已跑通，w=5 的 C9-E1 未通过联合验收并否定转默认）。** C8 的 PR 是尺度不变的集中hinge，不直接保持锚的能量尺度；C7 又只约束逐位置几何。C9 的目标是把锚前 \(r\) 个特征值向其均值轻微拉平，同时保持这 \(r\) 个方向的总能量。它不替代 C7 的方向对应，也不把 PR 上升当作语义对齐。

**C9.1 序列秩与标记是正交状态。** 对当前 microbatch 的每条序列 \(g\)，仍令 \(N_g=|s_g|\)、\(d>0\)、\(\Sigma_a=R_a^\top R_a/N_g\)、\(T_a=\operatorname{tr}\Sigma_a\)、\(E_a=T_a/d\)，并定义

\[
r_{\max}=\min(d,N_g-1).
\]

若 \(T_a>0\)，令 \(r_{99}\) 为满足“前 \(k\) 个特征值之和至少为 \(0.99T_a\)”的最小 \(k\)；若 \(T_a=0\)，则 \(r_{99}\) 无定义，不能记成 \(r_{99}=0\) 后冒充一个已测量的秩。候选目标秩为

\[
r_g=\min(16,r_{99},r_{\max}),\qquad r_g\ge2.
\]

**首轮不强行把 \(r=1\) 提到 2**：当 \(r_{99}=1\) 时，只说明 top-1 已覆盖至少 99% 的锚迹，并不证明精确矩阵秩为 1，也不能据此虚构第二个非零方向。此时 C9 谱形项不激活，但 C7 仍可在锚能量合格时保留。

每条序列必须分别记录以下原因码及计数，不能用一个 `valid=False` 合并：

| 原因码 | 判定 | C7 | C9 谱形 |
|---|---|---|---|
| `EMPTY_VALID` | \(N_g=0\) | 无序列几何，剔除并计数 | 不激活 |
| `SINGLETON` | \(N_g=1\) | 居中量精确为零，但不能称为健康；从 \(N_g\ge2\) 的归一化集合剔除 | 不激活，\(r_{\max}=0\) |
| `RANK_CAP_LT_2` | \(N_g\ge2\) 但 \(r_{\max}<2\)（\(N_g=2\) 或 \(d=1\)；当前 \(d=256\) 时仅前者） | 可计算 | 不激活，不能估计有意义的 PR 目标 |
| `ANCHOR_ZERO_TRACE` | \(T_a\le\epsilon_T\) 或 \(E_a=0\) | 不安全：C7 退化为 \(E_z\)，应剔除而非当作零损失合格 | 不激活 |
| `ANCHOR_LOW_ENERGY` | \(0<E_a<E_{\min}^a\)，首轮沿用 0.01 | 按预注册阈值剔除并报告 | 不激活 |
| `ANCHOR_R99_LT_2` | 锚能量合格且 \(r_{99}=1\) | 保留 | 不激活；另记 `anchor_top1_fraction≥0.99`，不是精确秩结论 |
| `ONLINE_ZERO_TRACE` | \(T_z\le\epsilon_T\) | C7 仍可提供锚方向 | PR/谱形 `INVALID`，不得用 epsI 填满零空间 |
| `ONLINE_ENERGY_GATE_OFF/PARTIAL/READY` | 由 detach 的 \(E_z\) 与 \(E_{\rm low},E_{\rm high}\) 决定 \(\gamma=0,(0,1),1\) | 不受该门控影响 | \(\gamma=0\) 时不施加点谱压力；`PARTIAL` 时乘 \(\gamma\)；只有 `READY` 才能把零谱损失解释为谱目标达标 |
| `NONFINITE` | 输入、矩或特征值非有限 | 不得静默伪零；训练应失败或健康证据为 `INVALID` | 同左，不能记为普通低能量 |

`LOW_ENERGY`、`RANK_LT_2`、`R99_LT_2` 可以同时出现，但必须分别计数。空集合、单 token 和低能量被剔除后，要同时报告剩余序列数、被排除 token 数及其占比；若 \(Q_C\) 为空，C7-N 返回连接在线 Z 的精确零并标记 `INVALID`，若 \(Q_R=\{g:r_g\ge2\}\) 为空，C9 返回精确零且 `spectral_valid=False`。这两个零都不表示“反塌缩已通过”。

**C9.2 β 插值与能量保持。** 固定合格序列与前 \(r\) 个特征值下标，记锚特征值为 \(\lambda^a_i\)，\(i=1,\dots,r\)，并令

\[
T_{a,r}=\sum_{i=1}^r\lambda^a_i,\qquad
\bar\lambda_{a,r}=\frac{T_{a,r}}r,\qquad
PR_a=\frac{T_{a,r}^2}{S_{a,r}},\quad S_{a,r}=\sum_i(\lambda^a_i)^2.
\]

对 \(\eta\in\mathbb R\) 定义

\[
\boxed{\beta_i(\eta)=(1-\eta)\lambda^a_i+\eta\bar\lambda_{a,r}.} \tag{C9.1}
\]

对任意 \(\eta\)（不限于 \([0,1]\)）都有

\[
\sum_i\beta_i=T_{a,r}, \tag{C9.2}
\]

\[
S_\beta=\sum_i\beta_i^2
=(1-\eta)^2S_{a,r}+(2\eta-\eta^2)\frac{T_{a,r}^2}{r}. \tag{C9.3}
\]

因此 \(\eta=0\) 时 \(\beta=\lambda^a\)，\(\eta=1\) 时 \(\beta=\bar\lambda_{a,r}\)；当 \(0\le\eta\le1\) 时，\(\beta_i\) 是锚特征值与其均值的凸组合，且 \(2\eta-\eta^2=1-(1-\eta)^2\in[0,1]\)。该保持的是**前 \(r\) 方向的迹**，不是全部 \(T_a\)；若使用 \(\alpha_{\rm full}=T_a/r\)，则一般不保持 \(T_{a,r}\)，而是把尾部能量也移入前 \(r\) 方向。

**C9.3 共同 \(1/d\) 归一化与锚点残差。** 令 \(\lambda^z_i\) 为在线协方差的前 \(r\) 个特征值，定义

\[
\ell_{g,r}=\frac1r\sum_{i=1}^r(\lambda^z_i-\beta_i)^2,
\qquad
\ell^d_{g,r}=\frac rd\ell_{g,r}
=\frac1d\sum_{i=1}^r(\lambda^z_i-\beta_i)^2. \tag{C9.4}
\]

只有 \(r>0,d>0\) 时才使用该归一化。非负性与零集为

\[
\ell_{g,r}\ge0,\qquad
\ell_{g,r}=0\iff\forall i\le r,\ \lambda^z_i=\beta_i. \tag{C9.5}
\]

当 \(z=a\) 时，\(\lambda^z_i=\lambda^a_i\)，所以 C7 为零并不使 C9 自动为零。令

\[
D_{a,r}=\sum_i(\lambda^a_i-\bar\lambda_{a,r})^2
=S_{a,r}-\frac{T_{a,r}^2}{r}\ge0.
\]

则锚点处

\[
\ell_{g,r}(a)=\frac{\eta^2D_{a,r}}r,
\qquad
\ell^d_{g,r}(a)=\frac{\eta^2D_{a,r}}d, \tag{C9.6}
\]

并且若 \(T_a>0\)、\(E_a=T_a/d\)，

\[
\boxed{\frac{\ell^d_{g,r}(a)}{E_a}
=\frac{\eta^2D_{a,r}}{T_a}.} \tag{C9.7}
\]

若分母改用 \(E_{a,r}=T_{a,r}/d\)，则把右端 \(T_a\) 换成 \(T_{a,r}\)。实现和报告必须明确使用哪一个总能量；不能把 \(\ell_{g,r}/E_a\) 与 \(\ell^d_{g,r}/E_a\) 混用。

多序列首轮采用 token 加权：对 \(Q_R=\{g:r_g\ge2\}\)、\(N_R=\sum_{g\in Q_R}N_g\)，

\[
\bar\ell^d=\frac{\sum_{g\in Q_R}N_g\ell^d_{g,r_g}}{N_R}. \tag{C9.8}
\]

若使用 detach 的全局在线能量门 \(\gamma_{Q_R}\)，总项为 \(\gamma_{Q_R}\bar\ell^d\)，且 \(\gamma\) 不参与在线反向。该归一化不是跨全部 microbatch/DDP rank 的全局 token 加权；g>1 的 microbatch 平均与 DDP 归约需另行计数。

**C9.4 PR 恒等式与解释边界。** 若 \(T_{a,r}\ne0,S_{a,r}>0\)，由 C9.3，目标谱的 PR 满足

\[
\boxed{\frac1{PR_\eta}
=\frac{S_\beta}{T_{a,r}^2}
=\frac{(1-\eta)^2}{PR_a}+\frac{2\eta-\eta^2}{r}.} \tag{C9.9}
\]

这只是目标谱自身的 PR，不是在线 \(\lambda^z\) 已达到的 PR，也不证明 top-r 特征向量方向与锚一致。C9 只比较排序后的特征值，可能在特征向量完全不同的时候为零；逐位置方向对应仍由 C7 负责。重特征值处 top-r 选择不唯一，矩阵到有序特征值的接口、特征向量旋转项与动态 \(r_g\) 的 autograd 尚未证明；首轮应在 fp32 中计算并把选择/门控视为 detach 常量。精确常数在线点仍有 \(\lambda^z=0\)，故谱项对 \(z\) 的一阶导数为零，不能替代 C7 的锚方向 witness。

**C9.5 实现口径（2026-12-06）。** `token_c9_weight` 默认 0；`token_c9_r_cap=16`、`token_c9_eta=0.125`、`r99_fraction=0.99`、`min_anchor_energy=0.01`、在线能量门 0.01/0.03。锚的 r99、β 和在线 γ 均在 no_grad/detach 下计算；只有选中且 \(r_g\ge2\) 的序列进入 token 加权的共同 \(1/d\) 损失。原因码分别以 `token_c9_reason_*`（序列数）和 `token_c9_reason_tokens_*`（该原因覆盖的有效 token 数）记录；`observed_tokens` 是该 microbatch 全部有效 token，`tokens` 是进入 \(Q_R\) 的 token，`excluded_tokens=observed_tokens-tokens`（不含在线数值失败后的进一步剔除）；step 末合格/排除比例由各 microbatch 的选中/观测 token 总数相除，而不是平均各块比例。各原因码可重叠，尤其 `RANK_CAP_LT_2`、`ANCHOR_LOW_ENERGY` 与 `ANCHOR_R99_LT_2` 不是互斥分区，不能把它们的 token 数相加核对排除总数。`anchor_r99_lt_2_top1_fraction_mean` 只在至少一条 \(r_{99}=1\) 序列出现时存在，并只对这些序列求均值。其余均值类诊断只对有定义的 microbatch 取平均；计数/原因码沿用每块等权平均，不是全局序列率。总损失通过 `mscale` 与 PAC 组合，rank-local、不乘 DDP world size，也不自动获得全局 token 计数。

在线谱的反向**不直接调用可微 `eigvalsh`**：实现对 detach 的 fp32 协方差做 `eigh`，前向使用真实 top-r 特征值，反向注入固定特征基表达式

\[
G_\Sigma=\frac2dU_r\operatorname{diag}(\lambda^z_{1:r}-\beta)U_r^\top.
\]

这对应 C9.4 的**固定基 surrogate 一阶近似**，不是有序特征值完整函数的必然次梯度：实现把 detach 的 \(U_r\) 视为常量，只对 \(U_k^\top\Sigma U_k\) 的二次型求导，不包含特征向量旋转项；重特征值处 \(U_r\) 不唯一，也不能据此声称覆盖全部 eigh 次微分。`AnchorSpectralInterpolation.lean` 的 `fixedQuadratic_hasDerivAt` / `fixedBasisLoss_hasDerivAt` 已证明该固定坐标及其共同 \(1/d\) 平方损失沿 \(\Sigma+tV\) 的方向导数。在线总能量低于 `energy_low` 时直接返回连接 \(z\) 的零并跳过在线 eigh，避免精确常数/重零谱处的 NaN；这也意味着谱项在该点没有一阶逃逸方向，仍需 C7/C6 提供直接锚方向。选中序列的**完整**协方差迹非正或全部特征值非有限时整项 `valid=False` 并走零旁路；判定不使用较小的 top-\(r\) 迹，日志分别记录完整迹与 top-\(r\) 迹的最小值。不能把该零解释为谱目标已满足。原因码按序列计数，并另记对应 token 数；低能量与 r99=1 等正交原因不互相吞掉。CPU 已覆盖 η=0 前向、有限梯度、常数在线无 NaN、空/单 token/r<2/r99=1/零迹原因码、B=1/g=4 与严格 B=1/g=1 更新及 cfg roundtrip；C9-E1 已在 A800 上跑通 30 步，中位 step time≈5.58 s、采样显存≈8.0 GB，未见 OOM；尚未做数值 bf16 对照。该运行使用本轮诊断完善前的代码，不能据此声称新增的逐原因 token 计数已在远程逐块核对。

**C9.5b C9-E1 30 步结果（2026-12-06，否定转默认）。** 在 C8-E1 同开关背景上仅新增 `token_c9_weight=5` 的单变量实验已完成。step17 出现 grad norm≈1878、C9 实际贡献≈10.82；step24/25/30 仍有 C9 大贡献与 grad≈38.7/201.6/9.57。step30 C9 贡献≈1.61，远高于 C7-N≈0.077，说明基于 E0 两个 batch 的“同量级”权重估计没有覆盖训练后大谱偏差。held-out 32 样本图像 std=0.187、dead=0，但 PR=1.098、rank99=3；文本 std=0.072、dead=3.91%、PR=1.136、rank99=3；pooled 检索仍为 1/32。故 C9 未通过能量—秩联合验收，不延长同一权重、不转默认，也不能声称恢复弱方向或跨模态对应。固定基导数命题不受训练结果影响；后续任何 Huber/有界化/重定权均是新候选，需重新推导和 Lean。详见 [C9-E1 报告](../experiments/2026-12-06_c9-e1-spectral/README.md)。

**C9.6 选点、证明范围与后续门禁。** 2026-12-06 的 32 eval + 32 train 锚测量支持首轮研究值 \(r_{\rm cap}=16\)、\(\eta=0.125\)：图像 top-16 覆盖约 94%–95% 的 \(T_a\)，文本约 99% 以上；文本再用 \(r_{99}\) 截去弱尾部后，eval/train 的平均实际 \(r\) 约 11.1/8.9。该 \(\eta\) 下锚点 \(\ell^d/E_a\) 的均值约 0.08–0.10，但逐序列最大值更高。上述是描述性选点，不是最优性或训练稳定性证明。

`AnchorSpectralInterpolation.lean` 覆盖 β 的端点、凸组合、迹保持、平方和展开、非负与零集、共同 \(1/d\) 缩放、锚点残差及能量比、PR 倒数恒等式与 \(\eta=1\) 时目标 PR=\(r\)、token 加权零集，以及 \(N\le1\Rightarrow r_{\max}=0\)、\(N\le2\Rightarrow r_{\max}<2\) 的有限算术；新增固定基投影坐标与代理平方损失的方向导数。仍不覆盖真实锚质量、top-r 有序矩阵谱接口、特征基旋转、重根处完整次微分、eigh 自动微分、DDP、Adam、训练收敛或跨模态收益。Lean 通过后才允许实现默认关闭字段和 CPU 测试；实验必须先固定 lr 混淆因素，并与 C8 的 PR 方案分开做单变量对照。

<a id="sec-2.2.16-c10"></a>
**C10. 可达子空间上的单侧弱特征值地板（DEV；CPU 已实现、默认关闭；E1 预检未过，不训练）。** C8/C9 的复盘表明：尺度不变 PR 的梯度太弱，C7-N 保持锚主方向且不恢复弱方向，关闭 psi_var/h_var 后 held-out 图像 PR 仍约 1.06、rank99=3。C10 不再拟合锚特征向量，也不主动压低 top1；它直接在当前序列可估计的前 \(r\) 个在线方向中提升第 \(2,\dots,r\) 个弱方向，允许产生锚外新方向。

**C10.1 作用集合与秩上界。** 对当前 microbatch 的每条序列 \(g\)，沿用 C7.1 的有效位置 \(s_g\)、\(N_g\) 与去均值 \(R_g\)，令

\[
\Sigma_g=\frac{R_g^\top R_g}{N_g},\qquad
r_{\max,g}=\min(d,N_g-1),\qquad
r_g=\min(r_{\rm cap},r_{\max,g}),\qquad r_{\rm cap}=16. \tag{C10.1}
\]

仅当 \(N_g\ge2\)、\(r_g\ge2\)、\(T_g=\operatorname{tr}\Sigma_g>0\) 且有限时激活。弱方向集合固定为 \(W_g=\{2,\dots,r_g\}\)，共 \(r_g-1\) 个方向；top1 永不进入 C10 惩罚。\(N_g=1\) 无居中几何，\(N_g=2\) 时 \(r_{\max}=1\) 不激活，\(N_g=3\) 时只约束第 2 方向。不能用 epsI、伪特征值或跨样本行拼接填满 \(N_g-1\) 之外的零空间。

**C10.2 单侧地板。** 取弱方差目标 \(\alpha=0.02>0\)（对应标准差约 \(0.141\)；它不是 `dead=0.02` 的 std 阈值），令 \(\lambda_{g,1}\ge\cdots\ge\lambda_{g,d}\ge0\) 为 \(\Sigma_g\) 的有序特征值，并定义

\[
h_\alpha(\lambda)=\frac{[\alpha-\lambda]_+^2}{\alpha},\qquad
L_{W,g}=\frac1{r_g-1}\sum_{i=2}^{r_g}h_\alpha(\lambda_{g,i}). \tag{C10.2}
\]

多序列采用 token 加权 \(\bar L_W=\sum_gN_gL_{W,g}/\sum_gN_g\)，逐模态经 `mscale` 组合；首轮不使用 M̄ window/EMA，不乘 DDP world size，也不宣称跨 rank 全局 token 加权。\(\alpha\) 与 \(r_{\rm cap}\) 是预注册实验值，不是最优性定理。

**C10.3 零集、top1 豁免与零谱梯度。** 对 \(r_g\ge2\) 的合格序列，

\[
L_{W,g}\ge0,\qquad
L_{W,g}=0\iff\forall i\in\{2,\dots,r_g\},\ \lambda_{g,i}\ge\alpha. \tag{C10.3}
\]

因此 top1 可以任意大而不增加 C10；已经达标的弱方向也为零。对 \(0\le\lambda<\alpha\)，

\[
h_\alpha'(\lambda)=-\frac{2(\alpha-\lambda)}{\alpha},
\qquad h_\alpha'(0)=-2. \tag{C10.4}
\]

特别地，把 \(\lambda\) 当作**可自由变化的矩阵特征坐标**时，\(\lambda=0\) 有 \(h_\alpha(0)=\alpha\)，沿 \(\lambda(t)=\lambda+tv\) 的导数为 \(-2v\)。**但该结论不能直接推广为“同一居中表示 \(R\) 在精确秩 1 处有非零一阶逃逸”**：若 \(R\) 的行只在 top1 方向，弱特征向量 \(u_{2:r}\) 与 \(R\) 的行空间正交，则固定基矩阵梯度虽为 \(-2u_iu_i^\top/\alpha\) 缩放，经 \(\Sigma=R^\top R/N\) 反传到 \(R\) 时 \(Ru_i=0\)，所以 \(dL/dR=0\)。只有偏离精确秩 1、弱方向已有行投影，或编码器 Jacobian 诱导出非零切向时，参数梯度才可能非零。整个 \(\Sigma=0\) 时实现走 `INVALID` 零旁路，由 C7-N 提供直接锚方向；C10 的标量零谱导数不等于真实表示/eigh/参数梯度保证。

**C10.4 固定基代理梯度与证明边界。** 对选中序列，在 detach 的 fp32 协方差上计算 eigh；把第 \(i\) 个方向视为固定单位向量 \(u_i\)，令 \(q_i=u_i^\top\Sigma u_i\)。当 \(q_i<\alpha\) 时，固定基二次型的导数为

\[
\frac{\partial h_\alpha(q_i)}{\partial\Sigma}
=-\frac{2(\alpha-q_i)}{\alpha}u_iu_i^\top. \tag{C10.5}
\]

沿 \(\Sigma(t)=\Sigma+tV\) 的方向导数为

\[
\left.\frac{dL_{W,g}(\Sigma(t))}{dt}\right|_0
=-\frac{2}{\alpha(r_g-1)}
\sum_{i=2}^{r_g}[\alpha-\lambda_i]_+\,u_i^\top Vu_i. \tag{C10.6}
\]

前向使用真实特征值，反向只注入上述固定基 surrogate，不包含特征向量旋转项；重根处 \(u_i\) 不唯一，不声称覆盖完整有序特征值函数的所有次微分。若 \(T_g\le\epsilon_T\)、非有限或无合格序列，整项零旁路且 `valid=False`，不能把该零解释为弱方向已达标。

**C10.5 与 C7/C9/PR 的分工及小 batch 边界。** C7-N 保持输入特异的位置几何并在常数在线点提供锚方向；C10 只提升在线弱方向，允许锚外新方向；C9 拟合锚的 \(\beta\) 谱形且包含 top1；C8 PR 只降低相对集中度且梯度较弱。首轮 C10 与 C7-N 组合，不同时开启 C9/PR。严格 B=1,g=1 时，只要 \(N_g\ge3\) 就有一个可约束的弱方向；\(N_g=2\) 必须零旁路。g>1 的各 microbatch 独立归一化后由训练循环平均，不等于全 g token 全局加权。无新增可训练参数、优化器状态或 checkpoint 统计；新配置仍需 cfg roundtrip 与旧 ckpt 默认关闭测试。计算为 \(O(BLd^2)\) 与一次 fp32 eigh，不需要 \(d\times d\) 反向 eigh，但仍须记录 GPU step time、显存和 bf16/fp32 数值差。

**C10.6 Lean、实现与实验门禁。** `WeakDirectionFloor.lean` 已证明：\(h_\alpha\) 非负；\(h_\alpha(\lambda)=0\iff\lambda\ge\alpha\)；\(h_\alpha(0)=\alpha\)；\(h_\alpha'(0)=-2\)；\(\lambda\ge\alpha\) 时导数为 0；top1 不进入求和；\(N\le2\Rightarrow r_{\max}<2\)；固定基二次型与加权和的方向导数。矩阵到有序特征值、eigh 旋转、真实 autograd、参数 Jacobian、DDP、Adam、收敛与语义不在证明范围。

Lean 通过后才允许实现默认关闭字段。CPU 已覆盖：精确秩 1 的表示梯度为零（不是非零逃逸）、近秩 1 非零梯度、达标方向零梯度、top1 幅度不影响损失、N=2/3 边界、空集合、零迹、B=1/g=1 更新及 cfg roundtrip。GPU 前先在 E1 checkpoint 上做 G2 式梯度预检：若 C10 全参数/shared 梯度仍明显弱于原 PR（全参数约 0.02、shared 代表层约 0.0017），或与 C7-N/recon 强烈反向，则不启动训练。

建议 30 步单因子实验保持 E1 的 C7-N=0.1、PR/C9=0，只增加 C10 `weight=0.1`、\(\alpha=0.02\)、`r_cap=16`，psi 保持 E1 默认，避免同时改变多个因素。固定 32 held-out 样本联合验收：图像 std≥0.06、dead≤5%、PR≥2、rank99≥16；文本 std≥0.10、dead≤2%、PR≥1.5、rank99≥8；同时报告逐序列 \(\lambda_{2:r}\) 能量、实际 r、有效率、JEPA/cross_pred、grad norm 与 step time。若仅弱方向能量增加而 PR/rank99 不升，只能称为“弱方向能量提升”，不能称为有效秩恢复；若任务瞬态或配对恶化，不转默认、不继续调同一权重。

**C10.7 E1 GPU 预检结果：不启动训练（2026-12-06）。** 两个 seed123 held-out B=1 batch 上，C10 原始损失 img/txt≈0.012/0.014 与 0.012/0.013，top-16 中约 12 个弱方向低于 α，说明目标并非无活跃方向；但 `weight=0.1` 的全可训练参数梯度范数仅约 0.00098/0.00093，shared 代表层约 3.4e−5/3.6e−5。作为对照，G2 PR 全参数约 0.020–0.021、shared 约 0.0017–0.0018，C7-N 全参数约 0.09–0.11。C10 明显弱于预定门槛，故按 C10.6 不启动 30 步训练、不转默认。该结果与精确/近秩 1 表示经 \(R\) 反传后的弱投影一致，但两个 batch 不能证明所有 checkpoint 均如此。详见 [C10 预检报告](../experiments/2026-12-06_c10-preflight/README.md)。

<a id="sec-2.2.16-c11"></a>
**C11. 中间前端块的逐 token 余弦锚（DEV；数学已证，默认关闭；实验候选）。** C8–C10 都在最终 \(Z\) 上施力，但逐层测量显示 E1 图像在 attention block1–5 已集中，文本在首个 SSM block6 突变；最终 \(Z\) 的 C10 梯度约 \(10^{-3}\)，中间层 Gram 对文本早期块也只有 \(10^{-5}\) 量级。相比之下，E1 两个真实 batch 上的 block5 逐元素 MSE 虽有大梯度，但原始值达数十至数百，主要受尺度漂移支配；余弦锚在 `w=0.1` 时给出图像/文本全参数梯度约 0.043–0.049/0.021–0.022，故先检验方向保持而非幅度回归。

**C11.1 定义与作用点。** 对模态 \(m\) 的干净在线前向，在前端第 \(k\) 块输出 \(H^m_k\) 上取同一位置的冻结初始锚 \(A^m_k\)，首轮固定 \(k=5\)（当前 `frontend_depth=8`，即最后一个 attention 块）。令
\[
\ell_{m,i}=1-\frac{\langle H^m_{k,i},\operatorname{sg}(A^m_{k,i})\rangle}
{\max(\|H^m_{k,i}\|_2,\epsilon_c)\max(\|A^m_{k,i}\|_2,\epsilon_c)},\qquad
L_{M,m}=\frac{\sum_i v_{m,i}\ell_{m,i}}{\sum_i v_{m,i}},
\]
空有效集合返回连接在线 \(H\) 的精确零。实现复用 `cosine_loss` 的 `F.cosine_similarity` 零向量协议，不另造数值定义；零向量不满足下述非零前提，必须由实现测试确认有限。总项为 \(w[mscale(L_{M,I},L_{M,T})]\)，`w=0.1`，rank-local、不乘 DDP world size、不使用 M̄。它不是最终 \(Z\) 的 C6，也不是 Gram，不约束跨样本谱或跨模态配对。

**C11.2 已证代数与边界。** `IntermediateCosineAnchor.lean` 对非零 \(x,y\) 证明 \(x=y\Rightarrow\cos=1,L=0\)，\(y=-x\Rightarrow\cos=-1,L=2\)，以及有效位置同值则 masked mean 相同、无有效位置时代数均值按零定义、计数为零等价于所有位置无效。尚未形式化 Cauchy–Schwarz 给出的完整 \([-1,1]\) 界、Torch `F.cosine_similarity` 的 eps 行为、零向量梯度、真实 hook 只捕获干净分支、编码器参数 Jacobian 非零、DDP、Adam、训练稳定或语义收益。冻结锚方向相同不证明其含有正确区域/语义信息。

**C11.3 预注册实验与否决条件。** C11-E1 使用 C8-E1 同一 0.3B/B=1/g=4/30 步/seed42 背景：C7-N=0.1、PR/C9/C10=0、psi 与其他权重不变，仅新增 `token_mid_cos_weight=0.1`、`token_mid_cos_block=5`。这样与 E1 只差一个变量。固定 32 个 seed123 held-out 样本，仍按图像 std≥0.06、dead≤5%、PR≥2、rank99≥16，文本 std≥0.10、dead≤2%、PR≥1.5、rank99≥8 的联合门槛验收，并报告 block1/5/7/head/core 的逐层谱、JEPA/cross_pred、grad norm、step time 与检索。若只有中间层余弦下降而最终 \(Z\) 谱/配对无改善，不转默认、不继续调权；若出现大梯度或任务瞬态，同样停止。

**C11.4 30 步结果（2026-12-06）。** 实验已完成：step30 中间余弦 image/txt≈0.098/0.180、实际贡献≈0.0128，JEPA txt≈0.0064、grad norm≈1.48，未见 C9 式大尖峰或 step21/22 文本反转。但 held-out 32 样本图像 PR=1.072/rank99=3、std=0.125/dead=1.17%，文本 PR=1.088/rank99=2、std=0.115/dead=1.95%，pooled 检索仍 1/32。故 **C11 不转默认、不延长同一权重**：稳定降低中间层锚距离不等于最终 Z 弱方向或样本配对恢复。详见 [C11 报告](../experiments/2026-12-06_c11-mid-cos/README.md)。

**C11.5 解码目标必要性消融（2026-12-06）。** C8-E1 同背景的 recon=0 与 recon=0/cross=0 两个 30 步机制实验中，图像 block5 PR 仍约 1.027/1.014、top1≈0.987/0.993，文本 block6 PR 仍约 1.023/1.032、top1≈0.989/0.984；held-out 最终 Z 的 PR/rank99 与检索也均未改善。因此不能把前端集中简单归因于 recon/cross CE，也不支持继续扫描其权重。该结论只限单 seed/30 步；JEPA、psi、优化器、数据共模与前端动力学尚未分离。详见 [recon0 报告](../experiments/2026-12-06_recon0-frontend-mechanism/README.md) 与 [双关闭报告](../experiments/2026-12-06_nocrossrec-frontend-mechanism/README.md)。

<a id="sec-2.2.16-c12"></a>
**C12. SSM 归一化前的逐序列共模插值（DEV；候选结构修正，尚未转默认）。** JEPA-only 机制消融把问题进一步定位到 SSM 扫描：在 Gram0 的 30 步 ckpt 上，文本前端 block6/7 的扫描增量 PR≈1.019/1.018、top1≈0.991、rank99≈1；共享 core 的首个 SSM block2 也使文本 rank99 从 7 降到 2。图像则在 attention/MLP/残差累积中逐步集中，不能套用同一因果叙述。直接缩放扫描输出、输出端 RMS/LayerNorm 或整段绕过 block6/7 均未恢复最终 Z；绕过 core 后段虽提高 rank99，绝对能量仍可很低。因此 C12 只检验一个更窄的假设：**进入 SSM `norm1` 的 token 共模偏移是否使递归输入和后续 LayerNorm 过度由公共方向支配。**

**C12.1 定义与作用点。** 对每条序列 \(b\)，令有效位置集合为 \(I_b\)、\(N_b=|I_b|\)。当 \(N_b>0\) 时定义有效 token 的共同偏移
\[
c_b=\frac1{N_b}\sum_{i\in I_b}x_{b,i},\qquad
T_\lambda(x_{b,i})=x_{b,i}-\lambda c_b,\quad 0\le\lambda\le1. \tag{C12.1}
\]
\(N_b=0\) 时取 \(c_b=0\)，实现必须避免除零并保留 pad/无效行原值。该变换只作用于 SSM 块的 `norm1` 输入；原残差 \(x\) 不变，即
\[
h_b=\operatorname{LN}_1(T_\lambda(x_b)),\qquad
x'_b=x_b+S_\theta(h_b)+M_\theta(\operatorname{LN}_2(x_b)). \tag{C12.2}
\]
attention 块不变。λ=0 必须逐字回到旧路径；λ=1 为完整逐序列均值消除，\(0<λ<1\) 为插值。均值默认是当前输入的可微函数，不 stop-gradient；这不是跨 batch 统计、M̄、pooled 读出或新的样本级损失。

**C12.2 已证有限代数与不可推出的结论。** 对任意有效 \(i,j\)，
\[
T_\lambda(x_i)-T_\lambda(x_j)=x_i-x_j, \tag{C12.3}
\]
且
\[
\frac1N\sum_iT_\lambda(x_i)=(1-\lambda)c,\qquad
\frac1N\sum_iT_1(x_i)=0,\qquad T_1(T_1(x_i))=T_1(x_i). \tag{C12.4}
\]
若所有 \(x_i=u\)，则 \(c=u\)、\(T_1(x_i)=0\)。因此 C12 只移除相对当前序列均值的公共分量，**不能从完全相同的 token 中创造差异，也不保证增加秩、恢复语义或改善跨模态配对**。它不使用跨样本负样本，B=1 且序列有多个有效 token 时仍有定义；单 token/空序列没有可恢复的位置间差异。

式 (C12.3) 只成立于进入逐维 LayerNorm 之前。LayerNorm 还会减去每个 token 自己的特征维均值并除以特征维标准差，随后还有输入投影、门控、递归扫描和 MLP；故**不能把差分不变性写成“经过整个 SSM/编码器后不变”**，也不能由 (C12.3) 推出最终谱、JEPA、梯度、训练稳定或检索改善。对 λ 的反向经 \(c_b\) 分配到所有有效 token，精确 Jacobian 是 \(I-\lambda P_{I_b}\)（沿 token 维），不是逐 token 独立缩放。

**C12.3 只读反事实（不是训练证据）。** 在在线编码器的 SSM `norm1` 前临时应用变换、不修改 target/anchor，32 个 seed123 held-out 样本的聚合 token 谱为：

| checkpoint / 设置 | image std / PR / rank99 | text std / PR / rank99 |
|---|---:|---:|
| Gram0 λ=0 | 0.0081 / 1.568 / 125 | 0.0360 / 1.163 / 3 |
| Gram0 λ=1，全部 SSM | 0.6118 / 1.263 / 31 | 0.3835 / 2.393 / 87 |
| C8-E1 λ=0 | 0.1776 / 1.077 / 3 | 0.1055 / 1.083 / 2 |
| C8-E1 λ=1，全部 SSM | 0.6794 / 1.278 / 7 | 0.5092 / 1.610 / 19 |

仅 core 或仅前端也有部分作用，说明不是单一 block 的孤立开关。E1 的 λ 扫描中，λ=0.1/0.25/0.5/0.75/1.0 的文本 rank99 分别为 2/2/2/3/19，图像为 3/3/3/5/7；谱改善在大 λ 才明显，且所有这些反事实的 pooled 检索仍为 1/32。固定 E1 batch、只保留 JEPA 的带梯度预检中，λ=0 的 JEPA≈0.0137（img 0.0061/txt 0.0076），λ=1 时 JEPA≈0.1836（img 0.1631/txt 0.0200），image/text/shared/ predictor 梯度范数从约 0.026/0.028/0.023/0.102 增至约 1.65/1.20/1.20/1.06。故 full λ=1 有明显任务扰动，不能直接声称是安全默认；需先做小 λ/短训或有界化的单变量实验。

**C12.4 实现与实验门禁。** λ 默认 0，已同时覆盖手写 SSM 与选择性 SSM；online/target/anchor/共享核心使用同一结构参数。CPU 已验证 masked 均值、pad/空序列、幂等、常数、有限梯度、两种后端及 B=1/g=1 更新；旧 ckpt 缺省字段为 0，非法 λ>1 拒绝。无新增参数、优化器状态、M̄ 统计或 \(d\times d\) eigh；额外开销仅为 \(O(BLd)\) 归约与逐元素运算。全量 Python 175 tests、Lean 18432 jobs 与数学检查均通过。

首轮训练固定其余配方、只改变 λ，并预先登记：若 JEPA/任务损失或梯度出现与 C9 同量级瞬态，立即停止；在 32 held-out 上同时报告 std/dead、PR/rank99、逐序列与聚合谱、JEPA/cross_pred、检索和 step time。只有能量与秩同时改善且任务/配对不恶化，才允许讨论下一 λ；检索仍随机时只能称“几何改善”，不能称跨模态对齐成功。

**C12.5 λ0.25 的 30 步裁决（2026-12-06）。** 按上述门禁仅运行 λ=0.25，未扫描更多训练 λ。step30 loss≈7.041、JEPA img/txt≈0.012/0.015、grad≈1.50；但 C7 online center energy img/txt≈0.0023/0.0317。held-out 图像 std=0.040、dead=10.55%、PR=1.908、rank99=7、top1=0.672；文本 std=0.143、dead=0.39%、PR=1.269、rank99=2；检索仍 1/32。图像 PR 上升伴随能量下降与 dead 增加，文本 rank99 未改善，故 **C12 不转默认、不增大 λ、不延长同一配方**。pooled 去 top2 PC 的 own−other≈0.020、平均排名≈12.4 仅是使用全部候选的 transductive 信号；128 对 train→32 eval 的 pooled ridge 未获得稳定对应，own−other 近零。整段残差 RMS/LayerNorm 反事实也未恢复文本 rank99。详见 [C12 报告](../experiments/2026-12-06_c12-token-center/README.md)。

<a id="sec-2.2.16-c13"></a>
**C13. 被替换位置的 context→target 直接余弦（DEV；默认关闭，实验候选）。** 固定配对与 mask 敏感性实验显示：E1 文本被替换 token 的 clean/masked 输出余弦仍约 0.99997，图像约 0.961；初始 anchor 文本约 0.86–0.92。现有 predictor JEPA 在 step30 已约 0.01，但直接比较 context 编码器输出与 clean target 的 replaced-position 损失仍约 0.18（图）/0.11（文）。这支持“predictor 可在共同方向上低损失，而 context 表征对被替输入不敏感”的具体假设；它不是信息丢失的互信息证明。

**C13.1 定义。** 令 \(M^I_{b\ell}=1\) 表示图像 patch 被 mask，\(M^T_{b\ell}=1\) 表示文本内容在本次随机损坏中确实被替换；\(v^m_{b\ell}\) 是 target 有效位。定义 \(\mathcal R_m=\{(b,\ell):M^m_{b\ell}=1,\ v^m_{b\ell}=1\}\)，并在已有的 masked context \(C^m=E_\theta^m(x_m)\) 与 stop-gradient EMA clean target \(Y^m=E_\xi^m(x)\) 上计算
\[
L_{D,m}=\frac1{|\mathcal R_m|}\sum_{(b,\ell)\in\mathcal R_m}
\left[1-\cos(C^m_{b\ell},Y^m_{b\ell})\right], \tag{C13.1}
\]
\(\mathcal R_m=\varnothing\) 时返回连接 \(C^m\) 的精确零并记录 active count=0。它不使用 predictor、不增加编码器前向、不改变 mask 生成；文本掩码位置与 cross CE 的 `replaced_txt` 使用同一判定，pad 不进入。总项为 \(w[mscale(L_{D,I},L_{D,T})]\)，rank-local、不乘 DDP world size、不使用 M̄ 或跨 step 配对状态。

**C13.2 代数与证明边界。** `DirectContextTarget.lean` 已证明 active 集合的两个子集关系、空集合的 if-masked 均值为零、非零相同向量余弦为 1 及对应 loss=0。尚未形式化完整余弦值域、Torch `F.cosine_similarity` 的 eps/零向量协议、真实 mask/EMA、autograd、编码器 Jacobian、DDP、Adam 或训练收益。

即使 \(L_D=0\)，也只表示 context 与 target 在这些位置同向，**不证明恢复了原 token、区域语义、跨模态对应或样本身份**；共同方向完全一致时也可为 0。该损失不是 InfoNCE、不使用其他样本作负例，也不直接约束图像—文本互协方差。B=1 且单条序列有至少一个被替换有效位置即可计算；若某 microbatch 没有替换位置则精确旁路，不能把该 0 解释为目标已满足。

**C13.3 预检与实验门禁。** 两个 E1 held-out B=1 batch 上，\(w=0.1\) 对应的未乘权直接项梯度（按原始 loss 范数同尺度报告）约为：image front/shared 0.031–0.034/0.069–0.073，text front/shared 0.014/0.059–0.060；predictor JEPA 对 image/text front 约 0.0004–0.0008/0.0017。直接项与 JEPA 的代表参数梯度余弦在 image front 约 0.34–0.75、text front 约 0.51、shared 约 0.03–0.33，不是固定强冲突，但也不能由余弦推断更新收益。

首轮仅在 E1 背景新增 `token_direct_ctx_weight=0.1`，标准数据流 100 步、B=1/g=4、seed42；不与 C12、warmup、paired contrast 或学习率改动混合。验收除原有能量—秩—检索门槛外，必须报告 replaced-position 直接损失/active 数、clean–masked 同位置余弦、JEPA/cross_pred、grad norm 与 step time。若直接损失下降但 clean–masked 仍近 1、最终谱/检索不改善，只能称“拟合了新辅助方向”，不能称信息保留或对齐恢复；若出现 C9 级梯度瞬态则停止该权重。

**C13.4 100 步裁决：辅助损失下降，但未通过信息保持/能量—秩—配对验收（2026-12-06）。** step1/50/100 的未加权 direct img/txt 约为 0.353/0.197、0.017/0.027、0.014/0.033；step100 总 `token_direct_ctx≈0.0473`，实际加权贡献≈0.00236，JEPA img/txt≈0.0075/0.0084、cross_pred≈0.0186、grad≈1.70、中位 step≈6.47 s，未见 C9 级瞬态。保存 ckpt 的同协议 postcheck 直接损失约 0.0115–0.0126（图）/0.0322–0.0325（文），与训练末尾同量级。

held-out 32 对 online image std/dead/PR/rank99=0.1202/0.39%/1.165/4，text=0.1041/0.39%/1.268/2；i2t/t2i 仍为 1/32、1/32，own−other≈\(1.1\times10^{-6}\)。8 样本 mask 探针的 replaced-position clean–masked 余弦在 50%/75% 为 image 0.9917/0.9891、text 0.999893/0.999803；pooled 余弦也仍接近 1。因此 **C13 不转默认、不扫更大权重、不延长同一配方**。直接项下降只证明该辅助同向目标在有限训练中被拟合；不能据此声称恢复了输入特异性、原 token、跨模态语义或样本身份。余弦接近 1 也不是互信息为零的证明。单 seed/100 步不排除其他权重、更长训练或不同前端/mask 协议，详见 [C13 实验报告](../experiments/2026-12-06_c13-direct-context/README.md)。

固定 4 对重复训练的判别为这一结论提供了旁证：E1、PC0.5、原 PC-only 与追加的严格无 PSI PC-only 在 100 步后训练 4 对 top-1 分别仅 2/4、1/4、0–1/4、1/4，held-out 均随机；两个 PC-only 图像 std≈0.006、dead≈97–98%。完整 4 行 PC 损失≈\(\ln4\)，日志 0.265 只是当前块部分窗口归一化值。原 PC-only 实际仍有课程后期 `psi_consist/psi_gen` 贡献，不能称严格单任务；追加 `--psi 0 --psi-nontriv-weight 0` 后塌缩与未拟合仍复现，故该失败不能归因于残余 PSI，但也不能排除全部多任务、优化或数据因素，更不能声称当前 pooled Z 已稳定携带可优化的样本身份。详见 [固定配对报告](../experiments/2026-12-06_fixed-pair-memorization/README.md)。

<a id="sec-2.2.16-c14"></a>
**C14. 被替换位置的 masked-context 同模态重建（DEV；已实现，默认 0，实验待裁决）。** 现有 `recon_img_self/recon_txt_self` 使用的是**干净** `img_tokens/txt_tokens`；`img_ctx/txt_ctx` 只进入 JEPA predictor、cross_pred/reader 或 C13。因此，即使干净 token 自重建很好，也不直接要求 masked context 保留被替换内容。C14 检验补上这一直接信息瓶颈是否比 C13 的同向余弦更有效。

**C14.1 定义与代码路径。** 复用同一次 `img_ctx/txt_ctx`，不增加编码器前向；将其送入**现有** `image_decoder/text_decoder`，分别得到 \(\hat X^I_C=D_I(C^I)\) 与文本 logits。图像仅在 `img_mask & valid_i` 位置与原图像 patch 计算 MSE；文本仅在 `replaced_txt=valid_t & (txt != txt_masked)` 位置与原 token 计算 CE，pad/可见位置不进入。记 active 集合为 \(\mathcal R_m\)，则
\[
L_{R,I}=\frac{\sum_{(b,\ell)\in\mathcal R_I}\|\hat P^I_{b\ell}-P^I_{b\ell}\|_2^2}{|\mathcal R_I|D_p},\qquad
L_{R,T}=-\frac1{|\mathcal R_T|}\sum_{(b,\ell)\in\mathcal R_T}\log p_\theta(x^T_{b\ell}\mid C^T) . \tag{C14.1}
\]
实现须沿用 `masked_mse` 的逐元素分母与 `text_reconstruction_loss` 的稀疏 CE 口径；空集合返回连接 decoder/context 的精确零，并分别记录 active count。总项若启用为 \(w_R[mscale(L_{R,I},L_{R,T})]\)，与原 `recon` 并列而不是替换它，rank-local、不乘 DDP world size、不引入 M̄ 或跨样本负例。

**C14.2 为什么不是泄漏，以及它能证明什么。** 文本目标位置的输入已被替换为 `mask_id`，图像被掩 patch 在进入 frontend 前替换为 mask token（SigLIP 路径在 patchify 前屏蔽）；decoder 看到的是整组 context Z，仍可通过未掩位置和位置表示推断答案。监督原 token 是标准 masked reconstruction，不是把被掩位置的干净 token 直接送入该分支。但“目标位被掩”只排除该位置的直接复制，不排除其他可见 token、数据捷径或 teacher 先验；也不证明跨模态正确配对。

在 \(\mathcal R_m=\varnothing\) 时零损失只表示无监督位置，不表示重建正确。图像 MSE/文本 CE 下降只说明训练集上的条件预测/拟合改善；它不自动证明 \(Z\) 连续、跨模态坐标一致、样本身份可检索、谱秩恢复或持续训练稳定。文本 CE 的非零下界还受 token 不确定性、相似 caption 与词表分布影响，不能要求训练 CE 趋近 0。图像 patch MSE 也不是感知质量或区域语义证明。

**C14.3 与 C13、跨模态 CE 的比较及代价。** C13 只要求 context 与 EMA target 同向，共同方向即可满足，且不直接解码原 token；C14 要求 decoder 从 context 预测原始像素/token，监督更具体，但可能把容量推向模态私有细节或高频像素，而不是共享语义。它与现有 `cross` 也不同：C14 的信息来自**同模态可见上下文**，`cross` 的目标 query 读取另一模态源 Z；二者不能混称“跨模态对齐”。

C14 复用一次 decoder 前向。0.3B 档 decoder depth=24、文本词表约 126k，新增文本 logits/CE 的显存与计算不可忽略；但它只对 replaced 行计算大词表 head，避免为全部 L 物化 logits。图像 decoder 仍需产生完整图像以复用现有输出形状，随后只取 masked patch；若显存成为瓶颈，可另做“仅 masked 行 decoder”的通用改造，但不能在首个实验同时改变 decoder 结构。小/中/大三档共用同一开关；B=1 可计算，文本 active=0 时必须精确旁路。

**C14.4 Lean、回归与实验门禁。** `ContextReconstruction.lean` 已证明：\(\mathcal R_m\subseteq\) 有效位置、空集合 masked 和/均值为零、所有位置均被替换时 active 等于全部有效位置、非负逐位置损失的子集和不超过全集和。CPU 回归覆盖图像 `unfold` patch 对齐与逐元素分母、active 计数、贡献对账、encoder/decoder 非零梯度、关闭/空集合精确零、B=1/g=1 与 g=4 更新及配置恢复。交叉熵完整 softmax/log-sum-exp 导数、有限词表数值稳定、真实 decoder Jacobian、掩码生成、DDP、Adam 与收敛不在这些有限证明内。

首个实验只在 E1 背景新增 `token_ctx_recon_weight=0.1`，标准真实数据 100 步、B=1/g=4、seed42；不与 C13、PC、C12、lr 或 warmup 混合。记录 raw/masked recon、active 数、CE、JEPA/cross_pred、grad norm、显存和 step time，并在 held-out32 上重复能量—秩—检索及 clean–masked 敏感性探针。若任务 CE/MSE 不降或出现梯度/显存异常，停止；若重建改善但谱/检索不改善，只能称“同模态条件预测改善”，不能称对齐或反塌缩成功。只有在该单变量结果支持时才讨论更小/更大权重，不先扫参或扩大 B。

**C14.5 100 步裁决：训练重建改善，但文本几乎不使用可见上下文，不转默认（2026-12-07）。** raw ctx recon img/txt 从 step1 的 0.604/12.822 降至 step75 的 0.051/5.189、step100 的 0.062/5.959；step100 实际加权贡献≈0.301，JEPA img/txt≈0.0091/0.0096、cross_pred≈0.0236、grad≈1.85。未见持续梯度瞬态；但中位 step time≈6.81 s（C13≈5.45 s），新增 decoder 前向约 +25%。

held-out32 image std/dead/PR/rank99=0.1284/0.39%/1.104/4，text=0.0968/0.78%/1.226/2，检索仍 1/32、own−other≈\(-2.2\times10^{-6}\)。文本 replaced clean–masked 余弦仍≈0.99998。同一目标/mask 下，正常 context 与全 mask 文本 query 的 replaced CE 均值约 6.2137 与 6.2127，差≈−0.0010；8 个样本的 logits 最大绝对差均为 0.0625（bf16 输出量化量级）。图像全 mask 使 masked MSE 从≈0.0657 升至≈0.0709（+0.00525），说明图像有有限可见上下文利用，而文本该指标几乎不可辨。

故 **C14 不转默认、不扫权、不延长同一配方**。训练 CE/MSE 下降不能单独证明 encoder 保留了被掩内容；当前文本更接近位置/词表先验或共模预测。全 mask 消融不是互信息为零的证明，也不排除更小尺度的可解码差异；但它与谱、检索及 mask 余弦共同否定“C14 已恢复文本信息通路或跨模态对齐”的强 claim。详见 [C14 实验报告](../experiments/2026-12-06_c14-context-reconstruction/README.md)。

<a id="sec-2.2.16-c15"></a>
**C15. replaced 位置的逐序列居中 anchor 余弦（DEV；已实现，默认 0；两臂均未达联合验收）。** 分阶段探针表明：frozen SigLIP tower 对 50% mask 仍有响应（E1 8 样本 tower cos≈0.90、centered relative L2≈0.79），online patch projection 后 cos≈0.9976、centered relative L2≈1.34，最终 z cos≈0.99998、centered relative L2≈0.066。这里的 centered relative L2 是逐位置 \(\|(m-\mu_m)-(c-\mu_c)\|_2/\|c-\mu_c\|_2\)，不是互信息。block6/7 扫描增益 α=1/0.5/0.25/0 的 eval 反事实均未使 rank99 超过 2；恢复初始 projection 而保留下游也未恢复最终秩。故不能宣称“只需调扫描增益”或“只需恢复 projection”。

**C15.1 定义。** 对文本 context \(C=E_\theta^T(x_m)\) 与冻结初始 anchor \(A=E_0^T(x)\)，先在每个序列的有效位置集合 \(V_b\) 内分别去均值：
\[
\bar C_b=\frac1{|V_b|}\sum_{\ell\in V_b}C_{b\ell},\qquad
\widetilde C_{b\ell}=C_{b\ell}-\bar C_b,
\]
同理得 \(\widetilde A\)。仅在本次实际替换集合 \(\mathcal R_T=\{(b,\ell):\ell\in V_b,\ x_{b\ell}\ne x_{m,b\ell}\}\) 上计算
\[
L_{C15,T}=\frac1{|\mathcal R_T|}\sum_{(b,\ell)\in\mathcal R_T}
[1-\cos(\widetilde C_{b\ell},\widetilde A_{b\ell})]. \tag{C15.1}
\]
\(\mathcal R_T=\varnothing\) 时返回连接 context 的精确零；记录 active count。anchor 在 no_grad 下前向并 detach；不使用 EMA target、图像项、pooled 对比或跨 batch 负例。总项若启用为 \(w_T L_{C15,T}\)，不乘 PAC mscale 的图像部分，也不乘 DDP world size。

**C15.2 能证明与不能证明的边界。** 去均值消去序列级加性共模：若所有有效位置共同加同一向量 \(c\)，则 \(\widetilde C\) 不变；常数序列的居中向量为零。`CenteredFrozenAnchor.lean` 已证明非空集合的 `sum_center`、`center_const` 与 `center_translation`。C15 复用这些有限代数，但**不把逐位置余弦零集误写成整个序列恢复**：每个被比较的居中向量非零且同向时单项为零；零居中向量没有有效方向。当前 Torch `F.cosine_similarity` 对零向量返回 0，故距离为 **1**，不是 0；测试锁定该协议并同时记录 context/anchor 居中能量。不能用损失=1 单独判断坍缩，也不能把它解释成方向相反。完整 cosine 值域、其他 eps 实现、真实 mask、编码器 Jacobian、参数梯度、DDP、Adam、收敛和语义正确性均未形式化。

该目标只约束文本相对冻结初始 anchor 的局部方向，不是图像—文本配对损失，不证明样本身份、跨模态检索、互信息、token 重建或谱满秩。anchor 自身的 PR/rank99 有限，不能把“逼近 anchor”写成恢复全部语义；若最终 shared core/head 仍压缩，损失下降也可不伴随最终 z 秩或检索改善。

**C15.3 预检与实验门禁。** 在 E1 两个 held-out B=1 batch 上，最终 z 的 replaced 居中余弦原始损失约 0.384/0.464；未乘权梯度约为 head 0.386/0.431、shared 0.098/0.085、front0 0.019/0.019。它比 projection-only 候选更直接覆盖后续压缩路径，因此先实现**文本最终 z**版本，不同时增加 projection/head 多层损失，也不与 C13/C14/PC/C12 混合。

文本臂 w=0.1、E1 背景、100 步、B=1/g=4、seed42 已完成。raw center cos 从 step1 0.320 到 step100 0.299，但 context 居中能量 0.065→0.027。held-out 文本 std/dead/PR/rank99/top1=0.1427/0%/2.111/4/0.629（E1 参照 0.1055/3.91%/1.083/2/0.960），图像 PR/rank99=1.152/4，检索仍 1/32；最终 z replaced mask cos≈0.99947、centered rel L2≈0.179（E1≈0.066）。因此 **文本局部几何有部分改善，但未达 rank99≥8 与配对门槛，不转默认**。详见 [C15 文本报告](../experiments/2026-12-07_c15-centered-anchor/README.md)。

图像同构项使用独立 `token_center_cos_img_weight`，active=`img_mask & valid_i`，不与文本权重混为一个 PAC mscale 项。C15 文本 ckpt 上图像预检 raw loss≈0.778/0.511、head/front 梯度约 0.13–0.52；随后完成 text=0.1、image=0.1 的同背景 100 步扩展。bimodal 步 100 text/image raw≈0.306/0.809，image context 居中能量≈0.0038；held-out 图像 PR/rank99=1.207/4、文本=2.104/4，检索仍 1/32、own−other≈\(-1.05\times10^{-4}\)。因此 **bimodal 同样不转默认、不扫权**。两臂只支持“居中 anchor 目标可部分改善文本相对谱/响应”，不支持图像秩突破、跨模态配对或稳定对齐已完成。

<a id="sec-2.2.16-c16"></a>
**C16. frontend 最终归一化输出的居中 anchor 保持（已实现，默认 0；100 步未通过）。** E1 eval-only 权重恢复显示：恢复文本 `patch_embed+frontend` 并保留训练后的 shared core，可使 held-out 文本 rank99 从 2 升到 74；恢复图像对应部分使 rank99 从 3 到 17。该结果定位到分布式前端漂移，而不是单一 block6/7。C11 的 block5 普通余弦与 C15 的最终 Z 居中余弦均未恢复最终秩，因此 C16 把作用点改为 **frontend 最终 LayerNorm 的输出 \(H^m\)，即 `head` 之前**，并采用逐序列去均值余弦，而不是重复 block5 或最终 Z。

**C16.1 定义。** 对干净输入的在线 frontend 输出 \(H^m=E_{\theta,m}^{F}(x)\)（包含最终 `frontend.norm`，不包含 `head` 与 shared core）和冻结初始 anchor \(A^m=E_{0,m}^{F}(x)\)，在完整有效位置集合 \(V_b\) 内定义
\[
\widetilde H_{b\ell}=H_{b\ell}-\frac1{|V_b|}\sum_{k\in V_b}H_{bk},\qquad
\widetilde A_{b\ell}=A_{b\ell}-\frac1{|V_b|}\sum_{k\in V_b}A_{bk}.
\]
首轮只对文本或图文分别计算
\[
L_{C16,m}=\frac{\sum_{b,\ell\in V_b}[1-\cos(\widetilde H_{b\ell},\widetilde A_{b\ell})]}
{\sum_b|V_b|},
\]
空有效集合返回连接在线 \(H\) 的精确零并记录 count；anchor no_grad/detach。若两个模态共同启用，分别使用独立权重，不通过一个模态的平均值掩盖另一侧。它是同模态前端几何保持，不是图像—文本配对损失、pooled 关系蒸馏或 token 级语义对应证明；不使用 M̄、跨样本负例、队列或 DDP world-size 缩放。

**C16.2 证明边界。** 居中求和、加性共模平移不变、常数序列居中为零和空 active 求和为零直接复用 `CenteredFrozenAnchor.lean` / `CenteredCosineAnchor.lean`。这些命题不依赖作用点是 block5、frontend norm 还是最终 Z；但**它们不证明 frontend 输出余弦下降会提高 head/core 后的 rank99、恢复样本身份或改善跨模态检索**。当前 Torch 对零居中向量的 cos=0、距离=1，必须同时记录在线/anchor 居中能量，不能把零方向当完美对齐。完整 cosine 值域、eps、真实 LayerNorm、编码器 Jacobian、参数梯度、DDP、Adam、收敛与训练收益均未形式化。

**C16.3 预检与单变量门禁。** 在 E1 的两个 held-out B=1 batch 上，frontend 居中 cosine raw loss：文本≈0.940/0.935，图像≈0.752/0.765；未乘权的全可训练参数梯度范数：文本≈0.181/0.180，图像≈0.363/0.478。作为同次参照，最终 Z cosine 的全参数梯度约 1.08–1.37，普通 frontend cosine 约 0.22（文本）/0.57–0.68（图像）。因此 C16 有非零梯度通道，但这不保证实际更新方向或收益。

实现使用默认关闭的 `token_frontend_center_cos_weight` 与 `token_frontend_center_cos_img_weight`，复用干净在线编码的 hook，不增加 encoder/decoder 前向；与 C11 同开时共享一次 capture，anchor 前向可与 Gram/C7 共享。CPU 回归覆盖贡献对账、关闭时不 capture、B=1/g=1、g=4 更新和 cfg 恢复；全量 190 tests 通过。

**C16.4 100 步裁决：不转默认、不扫权、不追加 bimodal。** 文本 w=0.1、C7-N=0.1、Gram=0.1、其余默认，B=1/g=4/100 步、seed42。step25/50/75/100 raw C16≈0.385/0.369/0.262/0.268，但 online frontend 居中能量从初始 0.075 降至 0.004/0.001/0.001/0.001，anchor 同期约 0.071–0.095；step25–75 文本 JEPA≈0.395/0.253/0.280，末期回到 0.020。held-out32 文本 std/dead/PR/rank99=0.0848/5.47%/1.071/2，图像=0.1428/0.39%/1.150/4，pooled 检索均 1/32；CE context top-1=0、平均排名 18.81、other−own≈−7.6e−4，all-mask top-1=0。

直接测 frontend norm 得 online std=0.0322、dead=8.59%、PR=3.79、rank99=72，而 anchor std=0.5419、PR=20.08、rank99=225。故不能称 frontend 相对方向完全消失；失败在于**低绝对能量与最终 Z 低秩并存**。C16 的 head/core 逐层压缩点尚未测量，不能直接断言“下游再次压缩”；E1 逐层证据只表明 E1 frontend 已低秩且 core 未继续降低 rank99，不能替代 C16 逐层证据。C16 的方向余弦不约束范数，低能量非零向量仍可获得较低损失；它也不保证下游保留。详见 [C16 实验报告](../experiments/2026-12-07_c16-frontend-center/README.md)。该结论只覆盖单 seed、100 步、w=0.1 和当前背景，不排除能量归一化或其他作用点，但没有证据支持继续扫权或直接冻结前端。

<a id="sec-2.2.16-c17"></a>
**C17. anchor 特征方向上的白化残差（DEV；Lean 有限二次型已验证，默认 0）。** 谱损失的共同限制是：若 \(L=f(\Sigma)\)、\(\Sigma=X_c^\top X_c/n\)，则
\[
\frac{\partial L}{\partial X_c}=\frac2nX_c\frac{\partial f}{\partial\Sigma},
\]
所以该梯度始终位于当前 \(X_c\) 的行空间内；它可改变已有方向的能量，却不能在严格零空间凭空创建新坐标。C9 只匹配特征值，也不规定在线表示在 anchor 各特征方向上的投影。C7-N 虽有完整残差，但使用各向同性的原始坐标均方误差，强 top1 方向会主导损失。C17 因此直接在 **detached anchor 特征基**上比较完整残差，并逐方向用 anchor 特征值白化。它仍是同模态锚几何目标，不是跨模态样本对应目标。

**C17.1 定义。** 对每个序列 \(b\)，在完整有效位置 \(V_b\) 上令 \(n_b=|V_b|\)，分别计算在线与冻结 anchor 的居中行
\[
R^z_{b\ell}=Z_{b\ell}-\frac1{n_b}\sum_{k\in V_b}Z_{bk},\qquad
R^a_{b\ell}=A_{b\ell}-\frac1{n_b}\sum_{k\in V_b}A_{bk},\quad \ell\in V_b.
\]
anchor 协方差及其有序特征分解为
\[
\Sigma^a_b=\frac{(R^a_b)^\top R^a_b}{n_b},\qquad
\Sigma^a_b=U_b\operatorname{diag}(\lambda_{b1},\dots,\lambda_{bd})U_b^\top,
\quad \lambda_{b1}\ge\cdots\ge\lambda_{bd}\ge0.
\]
取 \(r_b^{\max}=\min(r_{\rm cap},d,n_b-1)\)，只在前 \(r_b^{\max}\) 个方向中保留
\[
\mathcal R_b=\{i\le r_b^{\max}:\lambda_{bi}\ge\max(\rho\lambda_{b1},\epsilon)\},
\qquad r_b=|\mathcal R_b|.
\]
要求 \(0<\rho\le1\)、\(r_{\rm cap}\ge1\)、\(\lambda_{b1}>\epsilon\) 且特征值有限；否则该序列不合格。对合格序列定义
\[
L_{C17,b}=\frac1{r_b}\sum_{i\in\mathcal R_b}
\frac{\sum_{\ell\in V_b}\big((R^z_{b\ell}-R^a_{b\ell})^\top u_{bi}\big)^2}
{n_b\lambda_{bi}}. \tag{C17.1}
\]
\(U_b\) 与 \(\lambda_b\) 全部 detach，不计算 eigh 旋转项，也不把 \(\lambda_{bi}\) 当作在线估计。跨序列按 \(n_b\) 加权平均；无合格序列时返回连接在线 \(Z\) 的精确零，不能把该零解释为“已对齐”。首轮只启用文本项，图像权重保持 0；不使用 EMA target、M̄、跨 batch 负例或 DDP world-size 缩放。实现默认 `token_c17_weight=0`、`token_c17_img_weight=0`、`token_c17_rho=0.01`、`token_c17_r_cap=16`、`token_c17_eps=1e-12`。

**C17.2 能证明与不能证明的边界。** 对固定 \(u,\lambda>0\)，`WhitenedAnchorProjection.lean` 已证明：有限二次型非负；零集恰为所有行的该方向残差投影为零；在线行等于 anchor 时为零；任意行扰动的二次展开为
\[
L(R+tV)=L(R)+\frac{2t}{n\lambda}\sum_i q_i v_i+t^2L(V,0),
\]
以及非零 anchor 投影下，从在线零行走向 \(A/2\) 严格降低该有限损失。这些结论**不依赖特征向量的准确性，但也不证明经验特征向量稳定、唯一或具有语义**；重根时单个方向的数值与诊断可以随正交基改变，但同一重根组的 \(\lambda\) 相同，且完整残差在该组子空间内的总投影平方及组内平均不变；跨不同特征值组的阈值/截断仍可能随重根边界改变。证明只覆盖固定基、正 \(\lambda\)、\(n>0\) 的有限代数，不覆盖阈值选择、\(n_b-1\) 秩界、浮点 eigh、非有限输入、真实掩码、编码器 Jacobian、参数梯度不抵消、Adam、DDP、收敛、rank99、检索或跨模态收益。

特别地，C17 只在所选 anchor 子空间内提供直接残差梯度；**仍不能保证在 anchor 也近似为零的方向或截断之外创造新方向**。它与 C9 的区别是：C9 匹配所选特征值，C17 匹配这些方向上的完整在线—anchor 残差；与 C7-N 的区别是：C7-N 在原始 \(d\) 维坐标中按 anchor 总能量归一化，C17 逐方向除以 \(\lambda_{bi}\)，因此弱方向相对权重更大，也更容易放大噪声。\(\rho\) 与 \(r_{\rm cap}\) 是偏差—方差/稳定性折中，不是经证明的最优秩或总体特征值估计。

**C17.3 小 batch、代价与替代比较。** \(n_b=0\) 无有效行，\(n_b=1\) 时 \(r_b^{\max}=0\)，均精确旁路；因此严格 B=1/g=1 可以前向和反向，但该 microbatch 本身没有可估计的居中协方差方向，不能宣称每个单样本都有有效 C17 监督。B=1/g=4 时每个 microbatch 独立选基，梯度累积只平均各块损失，不等价于把四块合并后求一次协方差；window/EMA 不参与。B>1 时逐序列选基并按有效 token 数加权，不混合不同序列的方向；DDP 只归并参数梯度，不做全局协方差或方向同步。checkpoint 无需保存 U/λ，因为它们由当前输入的冻结 anchor 现场重算；恢复不依赖额外历史状态。

C17 不增加编码器或 decoder 前向；anchor 可与 C7/Gram 共享。每序列需一次 fp32 \(d\times d\) 协方差与对称 eigh，投影成本为 \(O(n_bdr_b)\)。0.3B 档 \(d=256\)，相对 8 层前端与 6 层核心很小；tiny/small 的 \(d\) 同构可运行。7B 等大 \(d\) 档尚未测量完整 eigh 成本，不得宣称已验证其吞吐优势；若未来启用，应先测量并考虑只计算 top-r 的 GPU 算子，而不是默认认为可扩展。相较继续更换谱势，C17 的优势是直接提供 anchor 方向的一阶残差通道；风险是弱方向噪声、eigh 边界和与任务梯度抵消。首轮不同时加入图像项、能量门、C9 或新的谱权重。

**C17.4 预检、实验结果与否决后续扫权（2026-12-07）。** 在 E1 的两个 held-out B=1 batch 上，\(\rho=0.01\) 时文本保留 6–7 个方向、图像 7–11 个；逐方向归一化 raw loss 文本≈0.844/0.868、图像≈1.037/1.295，未乘权全编码器梯度范数文本≈1.29/0.88、图像≈2.91/6.87；作为参照，C7 raw≈0.027/0.034（文本）与 0.025/0.064（图像），梯度约 0.05–0.12。因此预注册首轮为**文本 w=0.05、ρ=0.01、r_cap=16，图像 w=0**，使预计 C17 梯度与现有任务/锚项同量级；该估计不是实际更新或稳定性证明。

实验只在 E1/C7-N=0.1/Gram=0.1 背景上改变 `token_c17_weight`，100 步、B=1/g=4、seed42；记录 raw loss、r、λ、在线/anchor 投影能量、grad norm、JEPA/cross_pred、step time 和显存。若出现非有限值、持续梯度瞬态或任务损失明显恶化，停止并记录；否则完成 held-out32 的能量—秩—检索及候选 CE 探针。只有最终文本 rank99≥8、能量未塌到近零且检索/样本特异性有实质改善，才讨论转默认或图像臂；若仅 C17 投影误差下降而最终 Z 秩/检索不改善，不扫权、不追加图像臂，也不把投影拟合称为对齐成功。

实际 100 步中 raw C17 在 step25/50/75/100≈0.812/0.853/0.869/0.813，没有持续下降；online 保留方向的白化投影能量≈0.074/0.077/0.111/0.136，anchor≈1。step100 grad norm≈1.80、加权贡献≈0.041，未见持续梯度瞬态；中位 step≈5.61 s、峰值显存≈7.48 GB。held-out32 文本 std/dead/PR/rank99=0.1175/1.17%/1.231/2，图像=0.1291/0.78%/1.118/4；pooled online i2t/t2i=1/32、0/32，CE context top-1=2/32、平均排名 15.41、other−own≈\(+5.1\times10^{-5}\)，all-mask top-1=0，最终 Z mask centered rel L2≈0.072。故 **C17 未通过预注册的能量—秩—配对联合门槛，不转默认、不扫权、不追加图像臂**。文本能量/PR 的部分改善不能替代 rank99 或样本特异性；raw 不降也不能归因于“没有梯度”，预检与 CPU 反向均有非零梯度，但真实参数更新、任务梯度与表示漂移可能抵消。该实验只覆盖单 seed、100 步、w=0.05 和当前背景，不证明其他权重或更长训练必然无效，也不证明 anchor 特征方向具有语义。详见 [C17 实验报告](../experiments/2026-12-07_c17-whitened-anchor/README.md)。

后续 E1 归因进一步收窄边界：两个 held-out batch 的文本 \(dL/dZ\) 范数约 0.33–0.37，与 C7 raw 的余弦约 0.41–0.48；shared/core 上 C17 与总梯度余弦约 +0.39～+0.58，不能称为直接方向抵消。固定两对的 C17-only AdamW 30 步可将 raw 降至约 0.11–0.12、rank99=6、dead=0，说明该目标在少量固定输入上可优化；但完整多任务 20 步仅降至约 0.77–0.80。全局 clip 系数约 0.52–0.65 不能直接解释 AdamW 编码器更新被同步缩小，因为 Adam 对统一梯度缩放近似不变；只有 ε、量化状态和历史矩可能破坏该性质。pooled 16 样本全局 anchor 基在随后两个样本上的 raw≈0.008–0.014、\(dL/dZ\)≈0.002–0.003，不支持以跨样本 M̄ 方向库增强梯度。上述均是特定 checkpoint 的局部/短程证据，不是 Adam 历史更新分解、收敛证明或其他权重的不可能性证明。

<a id="sec-2.2.16-c18"></a>
**C18. 冻结在线模态前端的定位性消融（DEV；Lean 有限边界已验证，默认 0）。** C16/C17 后仍不能区分两种解释：其一是可训练前端在短训中发生分布式漂移，使后续共同 Z 丢失弱方向；其二是 head/shared core、任务目标或数据本身把表示压向少数方向。E1 参数检查显示，文本/图像前端相对初始 anchor 的全局参数 L2 漂移约 17.4%/5.9%，head 约 20.5%/6.7%，共享 core 约 3.3%；该数值只描述参数距离，不测量函数变化或信息损失。C18 直接冻结 `frontend` 参数，检验“允许前端继续漂移是否为最终 Z 集中的必要条件”。它是机制消融，不是新的对齐损失。

**C18.1 定义与训练协议。** 对模态 \(m\)，配置 `freeze_frontend_txt` / `freeze_frontend_img` 开启后，在模型构造完成时将该模态输入 embedding/`patch_embed`（含 SigLIP 可训练投影）、`embed_proj`、`pos_embed` 与 `encoder.frontend` 的全部参数设为 `requires_grad=False`；PAC 参数组只排除 C18 显式冻结的参数，既有冻结塔的参数顺序保持不变，避免旧 optimizer state 恢复错位。`mask_token`（图像掩码内容替换）、`head`、shared/独立 core、predictor、reader、decoder 与 PSI 保持原训练协议；冻结 SigLIP 塔的既有规则不变。target/anchor 不因此改变：target 仍按 EMA 更新其可训练部分，anchor 始终冻结；由于在线前端不更新，其 target/EMA 与 anchor 在该子模块上保持初始一致（在初始状态相同的前提下）。checkpoint 仍保存前端参数，恢复不依赖外部初始模型；旧 ckpt 缺少新字段时默认关闭。

严格 B=1/g=1 与 g=4 均可运行，不新增统计量、跨 batch 状态、负例、M̄ 字段、DDP 通信或推理依赖。冻结只减少参数梯度与优化器状态，不免除前端前向/激活成本；B=1 显存和 step time 需实测。三档使用同一开关；0.3B/1B 只改变哪些参数可训练，不改变层形状。

**C18.2 数学与证明边界。** `FrozenFrontendAblation.lean` 证明：标量冻结映射与 θ 无关且对 θ 的导数为 0；同一映射仍可依赖输入 \(x\)；零下游映射和常数下游映射可把不同前端输出压成相同 Z。因此必须区分三件事：
\[
\theta_F\ \text{不更新}\ \not\Rightarrow\ H(x)\ \text{对输入恒定},\qquad
H(x_1)\ne H(x_2)\ \not\Rightarrow\ G(H(x_1))\ne G(H(x_2)).
\]
本命题不覆盖真实编码器、LayerNorm、SSM、注意力、共享 core、EMA、优化器、量化、DDP 或数据分布，也不证明冻结能保持 rank99、样本身份、跨模态对应、稳定梯度或收敛。若冻结臂恢复最终秩，只能说明“在当前 100 步背景下前端可训练性是重要条件”，还不能推出冻结是长期最优或语义无损；若仍低秩，则排除“前端参数继续漂移是唯一必要解释”，但不排除前端初始表示本身、head/core 或任务目标的限制。

**C18.3 预检与单因子门禁。** 首轮只冻结文本前端，`freeze_frontend_img=0`；使用 E1/C7-N=0.1/Gram=0.1 背景、其余 C15/C16/C17=0、100 步、B=1/g=4、seed42，不调整 lr、PAC、谱权重或 decoder。启动时核对文本前端参数无梯度、优化器参数计数下降，并记录实际 cfg。训练观察 recon/cross/JEPA、grad norm、分组梯度、step time 与显存；完成 held-out32 能量—秩—检索、候选 CE 和 mask response。只有文本 rank99≥8、能量未塌缩且检索/样本特异性有实质改善，才讨论图像臂或长期冻结；若仅前端输出保持而最终 Z 仍 rank99≤2、检索随机，不扫 lr、不延长、不追加图像臂。该实验不把“冻结”预设为改进方案，也不与 C17-only 固定小集诊断混为一谈。

**C18.4 文本臂结果：秩显著恢复，但配对未恢复（2026-12-07）。** 文本冻结、图像不冻结，其余不变，100 步后可训练参数约 220.76M（原约 322.84M），中位 step≈5.26 s、峰值显存≈6.65 GB。step25/50/75/100 loss≈6.558/8.382/7.024/7.203，step50 grad norm≈13.06，仍有单次梯度瞬态；C7-N 文本 online 居中能量≈0.051/0.061/0.045/0.035，而 anchor≈0.053/0.077/0.064/0.056。held-out32 文本 std/dead/PR/rank99=0.2876/0%/6.601/52，target=0.3091/0%/8.798/67；8 样本逐层 frontend/head/core0/core2/core4/core5/final z rank99=89/51/51/36/27/24/27。图像仍 std=0.1314、PR=1.227、rank99=4。pooled online i2t/t2i=1/32、1/32，own−other≈\(+7.6\times10^{-5}\)；CE context/all-mask top-1=2/32、3/32，other−own 均值≈\(+6.7\times10^{-4}\)/\(+1.0\times10^{-3}\)，但只有 14/32、16/32 为正且中位数接近零，不能称稳定源优势。文本 frontend 参数与 anchor 无变化，head/core 相对 L2 漂移约 30.8%/3.6%。

故 C18 文本臂支持“可训练前端漂移是最终文本极端集中的重要可干预来源”，但**不证明它是唯一来源，也不证明跨模态对齐、样本身份、长期冻结最优或梯度稳定**。head/core 仍逐步降低有效秩，图像仍低秩。下一步只追加图像前端也冻结的同背景 100 步双臂定位；不扫 lr、不延长、不把 rank99 单独当作对齐成功。双臂冻结后图像/文本 held-out rank99=48/51、PR=5.554/5.966、std=0.214/0.282、dead=0；图像 8 样本 frontend/head/final z rank99=178/81/39。故图像前端漂移也被同一证据支持为低秩的重要来源。双臂 pooled 检索仍 1/32、0/32，CE context/all-mask other−own≈\(-9.9\times10^{-4}\)/\(-8.0\times10^{-4}\)，top-1=1/0；train128 pooled ridge 最好平均排名≈13.94、top-1≤2/32。该线性探针不排除非线性或 token 级对应，但不支持“简单全局线性 pooled 读出已经存在”。

详见 [C18 报告](../experiments/2026-12-07_c18-frozen-frontend/README.md)。

<a id="sec-2.2.16-c19"></a>
**C19. 高秩双臂冻结背景上的 PC 复验（DEV；复用 PC2，100 步未通过配对验收）。** C18 后图像/文本均有较高秩，改变了此前 PC 实验的低秩前提。本臂只在 C18 双臂冻结背景上启用既有 `paired_contrast_weight=0.05`、`warmup=100`，其余不变；没有新增损失或 Lean 命题。step25/50/75/100 的窗口 own/other cos≈0.459/0.457、0.844/0.842、0.922/0.922、0.914/0.909，绝对相似度显著共同升高，但间隔很小。held-out32 图像/文本 rank99=49/50、PR=5.813/6.264、dead=0，说明秩基本保持；pooled i2t/t2i=1/32、0/32，own−other≈\(+5.6\times10^{-4}\)，CE context/all-mask top-1=2/32、0/32，other−own≈\(+5.7\times10^{-4}\)/\(-5.0\times10^{-4}\)。故 **PC 未形成可迁移的正确配对优势，不转默认、不扫权/温度、不扩大 B**。这只覆盖当前 G≤4、100 步、w=0.05 与高秩冻结背景，不排除更大 G 或 token 级对应目标，但 pooled 路径没有继续调参依据。详见 [C19 报告](../experiments/2026-12-07_c19-pc-frozen-both/README.md)。

<a id="sec-2.2.16-c20"></a>
**C20. 冻结预训练 SigLIP 图像前端的高秩组合消融（DEV；既有前端，100 步已完成）。** C18 证明冻结随机图像前端可恢复图像秩，但不提供配对；C19 证明高秩上的 pooled PC 仍不产生可迁移间隔。C20 把 C18 双臂冻结中的随机图像 patch Conv 前端替换为既有 `image_frontend=siglip2`、`freeze_vision=1`，同时保持 `freeze_frontend_img=1`（因此可训练图像投影/后续 frontend 也冻结）、文本塔与文本 frontend 冻结、C7-N=0.1/Gram=0.1、PC=0、其余损失和 lr 不变。它要检验的是：**在前端不漂移且 Z 保持较高秩时，预训练视觉语义是否比随机 patch 初始化提供更好的 held-out 配对与 reader 源优势**。

这不是新结构或新损失，不新增 Lean 命题；复用 C4/既有 SigLIP 前端的 detach 边界与 C18 的冻结有限命题。预训练 SigLIP 的 pooled 对比能力不等于其 token 特征适合当前 JEPA 共同 Z，也不证明样本身份、区域对应或 decoder 会使用图像源。既有双侧 SigLIP 100 步实验中可训练投影/frontend 仍会漂移且最终 rank99=3/3，不能替代本组合；本臂也不是“预训练视觉前端一般无效/有效”的证明。验收仍为 held-out32 能量—秩—检索、32×32 CE、mask response 与训练稳定性；只有秩和配对同时实质改善才讨论默认或后续 token 级目标，若仅秩高而检索/CE 无稳定优势，则不扫权重、不延长、不扩大 B。

<a id="sec-2.2.16-c21"></a>
**C21. 高秩预训练图像前端上的 own/other CE margin 复验（DEV；复用 C1，100 步未形成稳健间隔）。** C20 的图像/文本 held-out rank99=159/60、PR=32.01/7.04，pooled 检索仍 1/32、1/32；source ablation 中 zero-attention 使 CE 平均增加≈0.094、reader 换图 Z 平均绝对差≈0.0666，但 other−own ΔCE≈+0.00060、仅 7/16 other 更差。这说明源通路存在且比旧低秩基线更敏感，却没有稳定沿正确目标方向。C21 只在 C20 背景上启用既有 detach 版 C1：`cross_cf_weight=0.05`、`margin=0.1`、`cross_cf_other_detach=1`，其余不变；数学公式、小 batch 上一 microbatch 负源、softplus 非 hinge、other 语义近似和梯度边界全部沿用 [C1](#sec-2.2.16)，不新增 Lean 命题。

首轮不调 margin/权重、不扩大 B。训练窗口 `cross_cf` 下降只表示当前 own CE 相对 detached other 基线改善，不证明图像特异性或泛化。主验收为固定 held-out32 的 other−own CE、正值样本数、候选 CE top-1/排名、pooled 检索与能量—秩；若固定探针仍无稳定正间隔，不延长、不转默认、不追加 full-detach 扫参。若间隔改善但 pooled 检索不改善，只能宣称 reader 的源条件间隔改善，不能宣称完整跨模态检索或语义对齐。

<a id="sec-2.2.16-c48"></a>
**C48. 固定外部教师 memory 的跨模态关系 KL 预检与性能诊断（DEV；未实现、未训练 JEPA）。** 为避开随 online 塌缩的 EMA 队列，本候选只考虑冻结原生 SigLIP 教师 key：对当前学生投影 \(p_q\) 与另一模态教师 memory \(t_k\)，计算 \(s^S_{qk}=\cos(p_q,t_k)/\tau\)，并匹配教师分布 \(p^T_{qk}=\mathrm{softmax}_k(\cos(t_q,t_k)/\tau)\) 的 KL。它与 C19 的 batch 内 PC、C42/C43/C46 的逐样本方向回归不同，B=1 可使用历史固定 key；但不把 other 当硬负例，也不证明 memory 中没有假负例、陈旧度或域漂移问题。

C43 已保存特征的预检显示：原始教师余弦≈0.025，\(\tau=0.07\) 时 train128 分布有效候选约 123–125/128；train128 均值中心化后有效候选约 96–101，但教师自身 top1 仅 27/128、25/128，不能当作可靠身份真值。固定 C43a online pooled Z、只训练同一线性读出的对照中，relation 训练 KL/row-cos 明显改善，但 held-out 两窗口 top1 均 1/32；image 最好 Δ≈+0.00263、rank≈15.31，text 最好 Δ≈+0.00305、rank≈15.25，整体不如同容量 direct 读出的 image top1=2/32、rank≈12.3–13.2。故**不实现完整队列、不跑端到端 100 步、不扫 τ/队列长度/权重**。该否定只覆盖当前 pooled Z、线性读出、train128 固定教师 key 与所测温度；不排除非线性关系头、其他教师层、区域—短语对应或端到端新构造。本轮没有新增生产损失或 Lean 命题，也不把 KL 的有限代数性质冒充对齐证明。

性能侧：完整 target/anchor 的 B=1 forward/backward profile 未发现可安全删除的重复前向；target 每步 EMA、anchor 永不更新，且图像有随机水平翻转，不能复用或按输入缓存。`torch.compile=1` 在远程 torch 2.8.0+cu128 的首个训练步分别因 `_scaled_dot_product_flash_attention_12` / `_scaled_dot_product_efficient_attention_12` 的 Inductor partitioner KeyError 失败；未获得加速数据，不改默认后端。详见 [C48 报告](../experiments/2026-12-08_c48-relation-readout-perf/README.md)。

<a id="sec-2.2.16-c47"></a>
**C47. 跨模态文本 decoder 的目标 valid 协议审计与可选统一（DEV；默认关闭）。** C45 的“直接文本 Z vs 跨模态 own CE”对照最初忽略了 decoder 调用差异：直接文本自重建调用 `text_reconstruction_loss(..., valid=valid_t)`，而训练 own/cross、C1/C25 辅助分支与 source16 探针使用 `source_is_text=False` 且不传 `valid`；32 候选矩阵探针则一直显式传 `valid`。`TextDecoder` 在有 `valid` 时使用 `content_position_ids(valid)`、把 `valid` 传入主干注意力/SSM；无 `valid` 时使用物理绝对位置且不做 pad 隔离。CE 的 `target_valid=(ids!=pad)` 与 `loss_valid` 在调用 decoder 前确定，因此该开关不改变监督目标集合，只改变 decoder 表示。

对 C43b 的同一 16 样本、全 mask query、固定奇数内容目标，content-position+valid 协议下 direct/own CE≈6.078/6.184，absolute/no-valid 下≈6.330/6.126；两种协议的 direct−own 方向不同。故 C45 旧稿“direct 仅比 own 低约 0.02–0.05”只在各自原调用协议下成立，**不能解释成同协议的图像信息损失或严格 decoder 上限**。32×32 矩阵在 no-valid 对照下元素平均绝对变化约 0.046–0.073，C43b main/skip32 的弱正间隔缩小或转负，但 top1 仍为 0–3/32；没有任何协议显示强配对。

令 \(v_{b,l}\) 为目标文本有效位，\(q_{b,l}=\#\{k<l:v_{b,k}=1\}\)。开启统一协议时，decoder 使用 \(q\) 与同一 \(v\)；关闭时保留旧路径。对右 pad 的第 \(j\) 个内容槽，物理下标 \(l=j\)，既有 `rightPadded_contentQ_eq` 给出 \(q_{b,l}=j\)，所以**当前右 pad 数据上两种位置编号在有效位相同**，本候选不能宣称“修正了右 pad 的位置错位”。对左 pad，\(l=p+j\) 而 \(q=j\)，二者不同；统一协议只在 content-safe 主干、真实 key mask 与 SSM skip 满足既有前提时提供 pad 布局不变性。这里的 Lean 命题只覆盖有限索引恒等式、CE active 集合/空集合代数，以及既有 `fold_contentSafe` 的条件性复合；**不证明真实 SDPA/SSM kernel 安全、pad 信息一定有害、开启后 CE/配对/收敛改善，也不证明 decoder 对所有 pad 槽的输出有语义**。

实现采用独立开关 `cross_text_decoder_valid`（默认 False），同时作用于 own cross CE、C1 other 与 C25 zero 基线，避免只改 own 而改变排序基线的比较口径。实验从 C43b 同初始化配方（NP=0.05、residual=0.05、native token=0）新训 100 步，只改变 decoder valid 开关。实际训练稳定，step100 cross txt≈4.509、NP/residual≈0.457/0.953、grad≈1.84，中位≈4.86 s、显存≈5.99 GB；rank99=161/60、dead=0，online pooled top1=2/32、0/32。valid 协议 CE：main32 context top1=4/32、Δ≈+0.001356，all-mask=0/32、Δ≈+0.000192；skip32 context=2/32、Δ≈+0.000304，all-mask=0/32、Δ≈−0.000459。no-valid 重评 top1≤1/32，main32 context 均值受单个 Δ≈−0.439 样本主导（其余 31 行均值≈+0.00006），不能称普遍恶化。source16 valid other−own≈+0.00395（9/16）、zero−own≈+0.166（13/16）；no-valid other−own≈+0.00205（11/16）。因此 main32 context 的 top1 提升未在第二窗口/all-mask/pooled 复现，**不转默认、不扫参、不延长**；开关只作为后续显式统一训练/评测协议的工具。详见 [C47 报告](../experiments/2026-12-07_c47-decoder-valid/README.md)。

<a id="sec-2.2.16-c46"></a>
**C46. 同模态逐 token 原生 hidden 方向保持（DEV；已实现、默认 0；100 步未改善 held-out 可读性或配对）。** C45 的 train128→eval32 线性 ridge 显示，C43b 学生 Z 对冻结原生 hidden 仍有跨窗口可读性：图像 \(R^2\approx0.28\)、文本约 0.28–0.32，centered cos≈0.54–0.58。该结果可能由位置、共有 token 或局部内容共同贡献，**不证明已有图文区域对应**。C46 只检验一个更窄的问题：直接在有效 token 行上约束同模态教师方向，是否比 pooled 目标更能保留局部信息并改善后续配对。

令 \(z^m_{b,l}\in\mathbb R^d\) 为干净 online 共同 Z，\(v^m_{b,l}\in\{0,1\}\) 为有效位，\(h^m_{b,l}\) 为同一干净输入的冻结原生塔 `last_hidden_state`（detach，位于随机 `proj` 之前），\(P_m:\mathbb R^d\to\mathbb R^{768}\) 复用 C42 的无 bias 线性读出。对每个 microbatch：

\[
\ell^m_{b,l}=1-\cos(P_mz^m_{b,l},h^m_{b,l}),\qquad
L_m=\frac{\sum_{b,l}v^m_{b,l}\ell^m_{b,l}}{\sum_{b,l}v^m_{b,l}},
\qquad L_{\mathrm{NT}}=\frac{L_I+L_T}{2}.
\]

若某模态无有效行，该模态项为连接投影参数的精确零；另一模态仍计算，总项固定为两项的 \(1/2\)，不按当前有效模态数重新归一化。这样 B=1/g=1 有定义，图像 256 行与文本约 20 行在各自模态内先平均，文本不会因行数少而被图像淹没。梯度累积的每个 microbatch 等权相加，**不是**跨整个 optimizer window 的全局 token 加权平均；DDP 下各 rank 也先算本地 microbatch，不做跨 rank 行数归一化。教师来自现有 no_grad target 干净前向的 hook，不增加第三次塔前向；不使用 batch other、跨模态负例、协方差或历史状态。默认权重 0 时不创建投影、不注册 hook；C42/C43 与 C46 可共用 \(P_m\)，但各项独立记录和加权。

Lean 只证明：若 \(w_i\ge0\)、\(W=\sum_iw_i>0\)、\(0\le\ell_i\le2\)，则 \(0\le(\sum_iw_i\ell_i)/W\le2\)；若加权均值为零且 \(\ell_i\ge0\)，则 \(\sum_iw_i\ell_i=0\)。这里 \(w_i=v^m_{b,l}\) 或任何非负行权重。**不证明**欧氏 Cauchy–Schwarz、真实零向量/eps、每个有效行的教师方向可表示、优化可达、位置捷径可消除、跨模态对应、CE/检索改善、反塌缩或泛化。原生文本 hidden 受右侧 pad、固定长度与 attention mask 影响；图像/文本的位置对齐只按各自序列索引，不假定图文 token 语义一一对应。

实验从 C43b 同初始化配方新训 100 步，`native_token_distill_weight=0.05`，不 resume、不扫权重/层/λ。主验收为逐 token 训练/held-out cos、token ridge、pooled/ckpt-mean 检索、CE32 两窗口、source16、rank99/dead、B=1/g=4 成本与稳定性。若只有 token cos/ridge 上升而 CE/配对无跨窗口改善，不转默认、不延长、不扫参；若局部可读性提高但检索仍随机，也不能据此直接推出区域对应损失有效。

实际 100 步中未加权 `L_NT` 约 1.010→0.524，step100 训练 image/text cos≈0.249/0.675，grad norm≈1.80，中位 step≈5.01 s、峰值显存≈5.99 GB；held-out image/text rank99=161/61、dead=0。online pooled i2t/t2i=1/32、1/32，投影 pooled=1/32、1/32；CE top1≤1/32，main32 context Δ≈−0.000233、all-mask≈+0.000492，skip32 context≈+0.000725、all-mask≈−0.000294；source16 other−own≈+0.00306（10/16）、zero−own≈+0.08625（11/16）。同一 train128→eval ridge 与 C43b 几乎相同（图像 \(R^2\approx0.283/0.278\)，文本≈0.283/0.318），所以训练窗口方向拟合没有转化为更好的跨窗口线性可读性或候选配对。裁决为不转默认、不扫参、不延长；详见 [C46 报告](../experiments/2026-12-07_c46-native-token/README.md)。

<a id="sec-2.2.16-c45"></a>
**C45. CE 校准、直接文本 decoder 与 token ridge 只读审计（DEV；诊断）。** 对 C27/C42/C43a/C43b 的已保存 32×32 CE 矩阵，按“目标 caption 固定、图像 source 变化”的行做分解：目标行平均 CE 的标准差约 1.1–1.4，而 source 列均值标准差仅约 0.001–0.009；因此不同 caption 的整体语言难度不会直接改变同一图像行内的 argmin。进一步使用 leave-one-target-row-out 的 source 列均值校准，最好单窗口 top1=4/32、top5=8/32、rank≈12.72（C43b skip32 context），没有发现被加性 caption 难度掩盖的强配对。该校准不是训练好的语义校准器，也不排除非线性或逐样本偏置。

C43b 上，干净 online 文本 Z 绕过 reader/query 直接送入 text decoder，固定奇数目标 CE 在 held-out16 约 6.080、train16（train manifest 前 16 对，不等于已记住样本）约 6.104；对应 source16 原协议跨模态 own CE≈6.126/6.118。**C47 复核发现 direct 使用 content-position+valid，而 source16 own 使用 absolute/no-valid，故这些 direct−own 差值不是同协议比较**；同协议 C47 数值见 [C47](#sec-2.2.16-c47)。直接文本路径含答案，本身也不是严格信息上界。

同一 checkpoint 的逐 token ridge 使用 train128 有效行拟合 256→768 线性映射，并在 eval skip0/skip32 上评估：图像 \(R^2=0.2829/0.2792\)（λ=10）、centered cos≈0.539/0.536；文本最好 λ=10 时 \(R^2=0.2792/0.3170\)、centered cos≈0.560/0.576。train128 不是实际训练消费窗口，ridge 也不是端到端改善；位置/共有结构与内容贡献尚未分离。该结果只支持 C46 的可读性假设，不支持“token 对应已存在”。

<a id="sec-2.2.16-c44"></a>
**C44. reader 源通路增益与文本 oracle（DEV；只读反事实，未改结构/默认）。** C42/C43 后仍不能区分“源消息幅度过小”与“reader/decoder 不使用样本特异 source”。对 C43b step100 的 16 个 held-out 样本、全 mask query、固定奇数内容 CE，在同一 own/other/zero 协议下扫描两类增益：其一缩放 `_attend` 的原始输出，再经 `norm1`；其二缩放 `norm1` 输出，即改变 \(q+g\,\mathrm{norm1}(h)\) 中源残差强度。前者 g=0.25/0.5/2/4 时 reader Z 的 other−own L1 均约 0.0655，验证正标量被 LayerNorm 基本抵消；后者 g=2 时 own CE≈6.123、other−own≈+0.00181（9/16），g=4 时 own CE≈6.462、other−own 均值≈+0.00497 但中位≈−0.00638、仅 7/16 other 更差。故不实施增益或门控扫参，不把均值当普遍改善。

同一 `txt_from_img` 改喂同 caption 的干净在线文本 Z（含答案 token）作为分布不匹配的 oracle，other−own≈+0.00278、11/16，zero−own 均值/中位≈+0.051/+0.014；图像源为 +0.00297、11/16，zero−own≈+0.036/+0.039。C27 文本 oracle 为 −0.00064、6/16。该 oracle 不是严格信息上界，也不是可训练图像路径：文本 Z 的长度、分布与训练时图像 source 不同，且 query 全 mask。它只否定“干净文本 source 会在当前 held-out reader/decoder 上自动形成强正确间隔”的直接预期，不证明 Z 无样本信息、decoder 无记忆或局部对应不可能。C29 的固定 4 对可记忆与此并不矛盾。详见 [C44 报告](../experiments/2026-12-07_c44-source-path-gain/README.md)。

<a id="sec-2.2.16-c43"></a>
**C43. 历史均值残差化的原生 pooler 方向保持（DEV；已实现、默认 0；100 步仅有限残余拟合，未恢复配对）。** C42 后新增的只读诊断显示：在 C42 checkpoint 上，held-out 教师原始 cos 约 0.49/0.81，但用 train128 均值分别中心化后仅约 0.016/0.039；因此原始余弦的大部分来自共同分量。与此同时，原生教师自身用 train128 均值中心化后，Flickr eval 两窗口 top1 提升至 12/10 与 7/11（i2t/t2i，/32），own−other≈+0.063/+0.074、平均 rank≈6.28/4.25；这说明教师残差含更强的候选区分信号，而不是证明学生已经学到该残差。固定 C42 Z/投影的 train128 中心化 ridge 在 λ=0.1–100 下仍只有 top1≤2/4（/32）、rank≈12.9–15.2，只否定该固定表示上的线性读出，不否定端到端编码器训练。

令 \(z^m_n\) 为共同 Z 的有效 token masked mean，\(P_m\) 为 C42 的线性教师投影，\(p^m_n=P_mz^m_n\)，\(t^m_n\) 为 detach 原生 pooler。第 \(k\) 个 optimizer step 使用**上一 step 已提交**的 fp32 EMA 均值 \(\bar p^m_{k-1},\bar t^m_{k-1}\)，定义：

\[
r^P_{m,n}=p^m_n-\operatorname{sg}(\bar p^m_{k-1}),\qquad
r^T_{m,n}=t^m_n-\operatorname{sg}(\bar t^m_{k-1}),
\]
\[
L_{\mathrm{RP}}=\frac1{2N}\sum_{n,m}\left[1-\cos(r^P_{m,n},r^T_{m,n})\right].
\]

代码同时保存 \(\bar z^m\) 供原 Z 诊断，但损失直接使用 \(p^m-\bar p^m\)；由于 \(P_m\) 无 bias，\(P_m(z^m-\bar z^m)=p^m-P_m\bar z^m\)，而 \(\bar p^m\) 是历史 pooled 投影的 EMA，二者在同一批历史均值下对应，但不同时刻的 EMA 不保证严格相等，不能把 \(\bar z^m\) 代入后声称逐位等价。

首步或任一对应均值尚未建立时，该模态项旁路；图像和文本分别判断，不用当前 microbatch 或当前 optimizer window 的均值，因此 B=1/g=1 不会出现“当前样本减自身均值恒为零”。每 step 把各 microbatch 的 detach 当前 \(p,t\) 按样本数汇总，在 optimizer 更新后做一次 EMA：\(\bar x_k=(1-\alpha)\bar x_{k-1}+\alpha x_k\)，首个非空 step 直接赋值；\(\alpha\) 预定为 0.1，不扫参。该均值状态是** mean-only 记忆**，不是现有 token 行/二阶 M̄：pooled 样本均值与 token 行加权均值一般不同，不能复用 `memory_bank` 的 `token_mu` 冒充。它随模型 state_dict 保存/恢复，DDP 在提交前对 detach 的 sum/count 做全局归约；不保存 pending 半 step 累计，因此 resume 不承诺恢复步内未提交的临时量。

有限代数仅证明：共同平移 \(c\) 在 \((x+c)-(m+c)=x-m\) 中抵消；两样本残差差满足 \((x-m_x)-(y-m_y)=(x-y)-(m_x-m_y)\)；有限非空集合的算术均值满足 \(\sum_i(x_i-\bar x)=0\)。余弦界与零损失条件复用 C42 的抽象 \(c\in[-1,1]\) 命题。**不证明** EMA 均值等于当前数据均值、分布平稳、去均值保持余弦相似度或最近邻排序、残差非零、优化可达、跨模态配对、反塌缩或泛化。特别地，分别减去两个模态的历史均值不是 rigid translation，一般不保持 \(\cos(p_i,t_i)\)，也不保证改善检索；零残差向量在 eps 下没有定义良好的方向，实现不把它当作正确配对。

实验只在 C42 同初始化、同数据和其余损失背景上新增 `native_pool_residual_weight=0.05`，从初始化新训 100 步，不与 C42 resume；不扫 \(\alpha/\lambda/\mathrm{eps}\)。主验收为：train/held-out 原始与历史均值残差 cos、**使用 ckpt 内训练均值**的原 Z/投影检索、CE32 两窗口、source16、rank99/dead 和稳定性。若只有训练残差 cos 上升而 held-out 检索/CE 无实质跨窗口改善，不转默认、不延长、不扫参。离线 train128 中心化仅作诊断，不能替代 ckpt 历史均值的独立评测，也不能把 eval 自身均值用于主指标。

**C43a 100 步结果与实现更正（2026-12-07）。** 首次实现把每个模态项重复 append，实际 residual 为 \(L_I+L_T\)，而非上述 \((L_I+L_T)/2\)，故 C43a 是名义权重的 2× 尺度，不是预注册等权平均单臂。最终 diff 审查发现后已修复，并增加逐模态 raw 对账与 bf16 恢复测试；C43b 同配方重跑，结果另补。以下 C43a 数值只代表该 2× 实现：residual raw 从 step2≈1.986 到 step100≈1.893，训练 image/text residual cos 末步≈0.045/0.122；NP raw 末步≈0.572（raw cos≈0.269/0.528）。step2–100 中位≈4.87 s、峰值日志显存≈5.99 GB，无 NaN/OOM。held-out rank99=160/62、dead=0；原 Z/投影 raw pooled top1=1/1 与 2/1（/32），使用 ckpt EMA 均值残差后均为 1/1、Δ≈+0.00586/+0.00448、rank≈15.09/13.94。CE main32 context/all-mask Δ≈+0.000498/+0.001051（top1=1/2），skip32≈−0.000151/−0.000230（top1=0/1）。source16 other−own≈+0.00433（10/16，中位 +0.00243），zero−own 均值 +0.988 但中位 +0.322，且由少数 1.7–2.7 大值主导。按独立 train128 参考均值，C43 held-out 教师 centered cos≈0.054/0.164（skip0）与 0.054/0.158（skip32），高于 C42 的约 0.016/0.039，但仍不足以恢复配对。C43b 修正版（等权平均、名义 w=0.05）100 步的 residual raw≈0.993→0.948、step100 NP raw≈0.462；rank99=161/58、dead=0，原 Z/投影 pooled top1=1/1 与 1/1（/32），ckpt-mean 原 Z 残差 Δ≈−0.00517、投影 Δ≈+0.00180。CE 四窗口均为弱正：main32 context/all-mask≈+0.000350/+0.001376，skip32≈+0.001181/+0.000434，但 top1≤2/32；source16 other−own≈+0.00297（11/16），zero−own≈+0.0359（中位 +0.0388）。held-out train128-centered 教师 cos≈0.037/0.126（skip0）与 0.036/0.117（skip32），低于 C43a。两版均 **不转默认、不扫 α/权重、不延长、不扩大 B**；C43b 只支持“CE/single-other 平均方向可维持弱正”，不支持正确选择、检索恢复、学生残差拟合改善或 token 级 grounding。教师残差几何较强不等于学生可学习或可泛化。详见 [C43 报告](../experiments/2026-12-07_c43-mean-residual/README.md)。

**C43c 读出耦合修正（2026-12-11，实现修正，结果待补）。** §2.2.28 item 6 定位到 C42/C43 的 `pool_i` 在 `training/losses.py` 内硬编码 `masked_token_mean`，因此 `sample_pool_kind=attn` 时 attention query 收不到任何教师梯度（两轮 100 步 attention 归一化熵均约 0.9999，mean/model 探针逐项相同）。C43c 把 C42/C43 的 pooled 读出改为 `sample_pooled(model, …)`：`mean` 时与旧行为逐位等价，`attn` 时同一 query 同时服务对比与稠密教师方向。query 梯度是 PSD 加权协方差 \(J=(1/\sqrt d)\sum_j\alpha_j r_jr_j^\top\)（§2.2.28 item 7；Lean `MaskedAttentionPool.query_grad_quadratic_form_nonneg` / `query_grad_quadratic_form_eq_zero_iff`）。同时 attention pool 的创建条件从“仅 sample_contrast”放宽到“sample_contrast 或 C42/C43 任一开启”，使纯蒸馏臂也能测试读出。这是实现修正，不改变 C42/C43 的目标函数、教师、权重或 B=1 语义；100 步对照臂（`attnpool3`，其余同 `attnpool2`）结果另行记录，不预先声称收益。

<a id="sec-2.2.16-c42"></a>
**C42. 原生 SigLIP pooler 的逐对余弦保持（DEV；已实现、默认 0；100 步未通过配对验收）。** C40/C41 的只读证据是：冻结塔 token 均值经 train128→eval 的线性 ridge 后，skip32 joint Δ≈+0.00520、rank11.34，优于最终 Z ridge 的 +0.00119、rank14.38；而原生视觉 attention-pooler 与文本最后位置/head-pooler 同时使用时两窗口 top1=6–8/32、Δ≈+0.018、rank6.97–9.62，任一换成 token 均值即基本消失。这里的文本 pooler 是固定序列最后位置经原生 head，右侧 pad 协议下通常不是有效 EOS；C41 的 `teos` 存档键实际也是同一最后位置的 head 前 hidden，不是真实 EOS。上述现象与“随机 768→3072→1024 前端投影、后续 core/head 和 masked-mean 没有保留原生 pooler 坐标”相容，但不证明信息论丢失，也不证明 pooled 目标足以建立 token 级对应。

令 \(p^I_n,p^T_n\in\mathbb R^{768}\) 为同一冻结塔在干净图像/文本前向中的原生 pooler（文本为固定序列最后位置经原生 head，右侧 pad 协议下通常不是有效 EOS；图像为原生 attention pooling head），\(T^I=\mathrm{sg}(p^I)\)、\(T^T=\mathrm{sg}(p^T)\)。学生侧仍取共同 Z 的有效 token masked mean \(z^I_n,z^T_n\in\mathbb R^{256}\)，仅为教师读出增加可训练线性 \(P_m:\mathbb R^{256}\to\mathbb R^{768}\)（m∈{I,T}）。实际实现把学生 pooled 和教师输出转为 fp32 后计算余弦；同一 microbatch 两侧都有有效位置时才启用，否则旁路。候选损失为

\[
L_{\mathrm{NP}}=\frac1{2N}\sum_{n,m}\left[1-\cos(P_m z^m_n,T^m_n)\right],
\qquad \cos(u,v)=\frac{\langle u,v\rangle}{\max(\|u\|_2\|v\|_2,\varepsilon)} .
\]

它是**逐样本、逐模态**的方向保持，不使用 batch 内 other，故 B=1、g=1 与梯度累积下均有定义；不估计互信息、协方差、负样本数或跨样本均匀性。教师只来自当前样本，COCO 同图多 caption 不构成“other 推远”的假负例；但同一图像的多个 caption 各自作为自己的文本目标，不要求跨 caption 唯一性。\(P_m\) 是辅助教师坐标，不是共同 Z 的语义证明；共同 Z 仍连续，不引入量化或新 pooled 瓶颈，且诊断必须同时报告原 Z 检索和 \(P_mZ\) 检索。

有限命题仅限：在抽象余弦值 \(c\in[-1,1]\) 的前提下，每项 \(1-c\in[0,2]\)，\(c=1\) 时为 0，且零损失蕴含 \(c=1\)；有限 \(N>0\) 的均值保持同一上下界。该 Lean 文件没有证明欧氏 Cauchy–Schwarz、非零向量同向等价于 \(c=1\) 或固定教师下的完整向量极小化，也没有证明范数不受该项约束之外的优化性质。实现只检查两侧有效 token 集合非空，**不检查 pooled 学生或教师向量是否非零**；fp32 与 eps 只避免除零/数值溢出，不把零向量或近零方向标记为无效，也不保证其方向稳定。**不证明**教师方向可由当前 Z 线性表示、优化在非凸 core 中可达、保持教师余弦会改善原 Z 检索/CE/区域对应、泛化或反塌缩。教师自身在 Flickr eval 仅约 6–8/32 top1，不是完美语义真值；原生文本 pooler 依赖固定长度、最后位置和 pad/mask 协议，也不能据此宣称 pad、长度或 EOS 不变量。

实现时在现有 no_grad target 干净前向中捕获 pooler，避免第三次塔前向；hook 只读取 tower 输出，教师随后显式 detach，损失不穿过冻结塔。默认权重 0 时不创建 P、不注册 hook、不改变旧 checkpoint/PAC 参数组。启用时从 C20 同初始化新训 100 步（不 resume 旧 optimizer，以免新增参数组状态漂移），B=1/g=4。实际 C42 同时使用 all-mask query、CF=0、zero=0，因此不是相对 C20 的严格单因子对照，也不是 C27 的完全同背景复验；weight=0.05 单臂，不扫 λ/lr。

**100 步结果（2026-12-07）。** 总参数 1121.21M、可训练 123.29M；step1/25/50/75/100 total loss≈6.9998/6.5459/8.0134/7.4531/6.6192，未加权 NP≈1.016/0.633/0.491/0.416/0.333，训练 image/text cos 末步≈0.509/0.755。step2–100 中位 step≈4.80 s、峰值日志显存≈5.99 GB，未见 NaN/OOM。held-out image/text rank99=161/61、PR=37.10/6.99、dead=0；原 Z pooled i2t/t2i=1/32、1/32，own−other≈+0.000202、rank15.75，投影后=2/32、1/32，own−other≈+0.000135、rank15.59。main32 context/all-mask other−own≈+0.003515/+0.002734（17/18 of 32 为正，top1=1/1），skip32 context/all-mask≈−0.000917/+0.001567（15/17 为正，top1=0/2）；这里的 allmask 与 uniform_allmask 是同一输出，不是独立窗口。source16 all-mask other−own≈−0.001910（9/16），zero−own≈+0.01363（10/16）。故 **不转默认、不扫 λ/eps、不延长、不扩大 B**。NP 下降只证明训练窗口内的教师方向拟合，不是 held-out 教师 cos、原生检索或语义保持；CE 平均间隔 3/4 窗口为正但 top1≤2/32，且 single-other 方向仍负，不能称配对、grounding 或检索恢复。该结果不排除非线性读出、区域—短语/局部对应、其他教师层、更多唯一数据或更长训练。详见 [C42 报告](../experiments/2026-12-07_c42-native-pool/README.md) 与 [C41 报告](../experiments/2026-12-07_c41-native-pooling/README.md)。

恢复边界：同配置 NP>0 checkpoint 可普通 resume；普通 resume 以 ckpt cfg 为准且当前不允许 CLI 覆盖 NP 权重。旧权重经 `--init-from` 加载到 NP>0 新结构时，两个新投影前缀不在通用 allowed-missing 中，会显式报错；本实验从初始化新训，不触发该路径。默认 NP=0 不创建模块，旧 ckpt 行为不变。

<a id="sec-2.2.16-c36"></a>
**C36. C27 简单续训至 step300（DEV；一次预算对照，未通过配对验收）。** 为检验 C33/C35 留下的“100 步/数据暴露不足”假设，从 C27 完整 checkpoint 恢复模型、优化器、RNG、M̄，以 `steps=300,schedule_steps=100` 续训 200 步；B=1/g=4、数据配方不变。流式 shuffle 游标不能精确恢复，故不是逐样本连续续流。step300 loss≈6.86、`cross_cf` 仍≈0.560、grad≈1.72，rank99=164/55、dead=0；pooled 仍 1/32、1/32。main32 context/all-mask other−own≈−0.000537/−0.000792、top1=1/32，skip32≈−0.000252/+0.000607、top1=0/2（/32）。source16 all-mask other−own≈+0.000117（7/16），zero−own 却从 C27 的 −0.0435 经 C32 reader-only +0.1386 进一步升至 **+0.2691（14/16）**。故不再简单延长或扫参；该预算只增强一般源必要性，未建立正确样本方向。结论不排除更长/更多唯一数据/其他课程，但不支持“当前配方到 300 步即恢复”的预期。详见 [C36 报告](../experiments/2026-12-07_c36-resume300/README.md)。

<a id="sec-2.2.16-c34"></a>
**C29–C35. reader 记忆、负例、前端上下文、教师 ridge 与梯度可达性的联合边界（DEV；只读/短程诊断，未转默认）。** C29 从 C27 冻结编码器并缓存固定 4 对：reader-only 与 reader+decoder 均在 30 步达到训练 4/4；reader-only held-out other−own 从基线 −0.000656 变为 −0.00412，reader+decoder 50 步 held-out own CE 升至 9.69，故只证明小集合可记忆而不迁移。C32 在连续 train 流上只训练 reader、优化 own CE+0.05 CF 100 步，source16 all-mask zero−own 从 C27 的 −0.0435 升至 +0.1386（10/16），但 main32/skip32 all-mask other−own≈−0.000025/−0.000551、top1=0/32，pooled 不变；一般源效用仍不等于配对。C33 的 train-split 32 候选 all-mask other−own≈+0.00164、22/32、rank11.28，但 top1=2/32，且未记录实际训练消费，不能称记忆。

C30 在首个 32 eval 行未发现精确/高相似 caption 或重复/近重复图像，不能把该窗口的弱间隔简单归因于明显重复负例；语义/裁剪重复与更大窗口未排除。C31 仅把冻结 SigLIP 文本塔的 attention mask 改为 None、下游 valid 不变，CE16 top1 0→2/16、rank8.25→7.75，但 other−own 仍负、pooled 随机；这不是完整 C23 训练或 pad 不变量证明。C34 用 128 个 train-split pooled Z 拟合 masked-valid 原生 SigLIP pooler 的 ridge，文本/图像 eval cos 约 0.93–0.94/0.77–0.78，但 joint top1≤2/32、rank12.75–15.19、间隔小且 λ/窗口不稳；高读出 cos 不等于样本配对信息可恢复。C35 在两个固定 B=1 样本上测得 cross 全可训练梯度范数≈1.42/1.90（recon≈2.43/2.57），shared/core 代表梯度与 total 余弦为正（≈0.39/0.09），故不支持 cross 精确零梯度或直接反向是首要解释；这不是 Adam 更新因果或 CF 单独分解。故不继续 pooled ridge/CE margin/reader 局部扫参。若提出区域/短语或训练式教师对应，必须先明确教师口径、正样本与假负例、B=1 可用统计及 Lean 边界，不得把教师高 cos、训练 4/4 或 zero utility 当作泛化对齐。详见各报告：[C29](../experiments/2026-12-07_c29-reader-fixed4/README.md)、[C30](../experiments/2026-12-07_c30-negative-audit/README.md)、[C31](../experiments/2026-12-07_c31-text-tower-mask/README.md)、[C32](../experiments/2026-12-07_c32-reader-isolation/README.md)、[C33](../experiments/2026-12-07_c33-train-window-ce/README.md)、[C34](../experiments/2026-12-07_c34-native-ridge/README.md)。

<a id="sec-2.2.16-c28"></a>
**C28. 高秩冻结前端背景上的低秩乘性关系 reader（DEV；100 步两臂完成，弱正间隔未转化为正确选择）。** C20–C27 反复表明高秩、zero utility 或 single-other 小间隔都没有转化为候选选择/检索；oracle 文本源也未自动产生样本特异排序。C28 不再调谱损失、PC 或 CE margin，而是检验 [§2.14](#sec-2.14) 的最小关系交互构造：只把 `txt_from_img` 从 SDPA reader 换成 \(K=4,r=16\) 的关系场，`img_from_txt`、前端、JEPA、M̄、解码器、损失与数据配方不变。\(\lambda=0\) 臂是带源值通路的 sigmoid 多通道门控聚合，\(\lambda=1\) 臂加入 \(c_i\odot d_j\)；两臂各训练 100 步，不扫 K/r/η/lr。

实现中 \(U_i\) 除以该样本有效图像 token 数 \(N_i\)，pad gate 为零；\(N_i=0\) 时消息为零并保留 q，随后仍执行 `q+MLP(norm2(q))`，最后按 q_valid 置零。它不采用旧 attention reader 的 `norm1(h)`，也不把“消息为零”误写成“最终输出等于 q”。新增关系投影参数为 \(6Krd=98{,}304\)（d=256，不含 beta 与共享 MLP/norm），同时移除旧 qkv/out 的约 \(4d^2=262{,}144\) 个权重；因此 reader **净减少约 \(163{,}840\) 个投影权重**，0.3B 实际可训练总量约 122.73M（旧配方约 122.90M）。这不是等参数或等计算对照，报告必须同时给出实际可训练参数、step time 与显存。关系投影属于原 reader 所在的 shared 参数组，不改变 PAC 分组顺序或学习率倍率。

数学与 Lean 边界沿用 §2.14：已有 `RelationField.lean` 只证明标量 gate、有限置换/空集/幅度、阻尼和非单射等核心，不证明完整向量算子、真实 GPU kernel、参数梯度非零、训练收敛或语义对应。C28 另做 CPU 形状/置换/空 source、source 变化、q=0 源梯度、λ=0 乘积项无梯度、合成 query 选择/多源均值、B=1/g=1/g=4 更新和 checkpoint 恢复；这些只排除实现错误，不构成真实语义证据。

两臂均从 C20 相同初始化配方开始，B=1/g=4、seed42、全 mask query、dense CE=0、C1/C25=0。固定验收为 held-out pooled/谱、main32+skip32 context/all-mask CE、source16 own/other/zero 和训练稳定性/成本。只有 other−own、top1/排名或 pooled 在两个窗口出现一致实质改善且不损失能量/秩，才讨论后续；若仅训练 CE、一般 zero utility、rank99 或单窗口小间隔改善，不转默认、不扫参、不延长。若合成路径通过但真实配对仍不拟合，按 §2.14.9 停止该读取构造的扫参。

实际结果：λ=0/1 均稳定，step2–100 中位耗时约 5.13/5.31 s、峰值日志显存约 5.96 GB，rank99=159/58 与 159/59、dead=0，pooled top1 分别为 1/32、1/32 与 1/32、2/32。λ=0 main32 context 虽有 other−own≈+0.000840、top1=3/32、平均排名 11.94，但 skip32 context 转为 −0.000293、排名 16.69，all-mask 排名 16.59，source16 other−own≈−0.00088/−0.00103。λ=1 的 main32 context/all-mask 与 skip32 context/all-mask Δ≈+0.000042/+0.000467/+0.000535/+0.000736，方向均为弱正，但 top1=2/3/1/2（/32）、平均排名 15.50/14.19/13.59/12.94；source16 context/all-mask Δ≈+0.000169/+0.000346，均仅 8/16 other 更差，zero−own≈−0.00266/+0.00125。故 **不转默认、不扫 K/r/η/lr、不延长**；只保留“λ=1 平均方向较一致、运行成本与 attention 相近”的有限证据，不称正确配对、grounding 或检索恢复。该替换非等参数，且单 seed/100 步/固定窗口不排除其他配置。追加只读层源对照中，C28 block4/5 的 other−own≈+0.00395/+0.00424，但仅 9/16，head/final Z≈+0.00127/+0.00122；C27 多数层为负、final Z≈−0.00052，故无直接 bypass 证据，也不证明中间层无信息。详见 [C28 报告](../experiments/2026-12-07_c28-relation-field/README.md)。

<a id="sec-2.2.16-c27"></a>
**C27. 全 mask query + other-source CE margin（DEV；100 步完成，single-other 方向有限改善但未通过候选/检索验收）。** C26 表明全 mask 下 zero utility 可增强一般源必要性但不改善 other−own；C21 的 other-source margin 只在可见上下文训练且未稳定迁移。C27 复用既有 C1：`cross_text_all_mask_query=1`、`cross_text_dense_ce=0`、`cross_cf_weight=0.05`、`cross_cf_margin=0.1`、`cross_cf_other_detach=1`、`cross_zero_util_weight=0`，其余与 C26 A 臂相同，训练 100 步。它不是新损失或新负例构造，沿用 C1 的 softplus、detach other、B=1/g=4 上一 microbatch 负源与小 batch 边界，不需要新的 Lean 命题。

实现审查发现旧 C1 other 分支传 `q_valid=None` 且 `pad_id=0`；C27 起显式传入与 own 相同的 `valid_t` 和真实 `pad_id`，并保留 reader 后的 q mask。该修正不改变排序公式，但意味着 C27 与历史 C1/C21 不是逐位相同实现；已增加 q_valid/pad_id 回归。主比较是 C26 all-mask base，固定 context/main32+skip32、uniform all-mask CE、context/all-mask source16、pooled 与谱。只有 other−own、top-1/排名或 pooled 跨窗口改善且不损失能量/秩，才支持继续；若仅 zero−own 或训练 `cross_cf` 改善而 other−own/检索不改善，不扫权重/margin、不延长、不转默认。

实际结果：训练 `cross_cf` 从 step1≈0.583 到 step100≈0.565，未持续下降；image/text rank99=159/63、PR=32.56/6.82、dead=0，pooled i2t/t2i=0/32、1/32。source16 context other−own≈+0.000533（8/16，SEM≈0.002401）、zero−own≈−0.06061（1/16 zero 更差）；all-mask other−own≈**+0.001901**（10/16，SEM≈0.002062）、zero−own≈−0.04354（6/16）。all-mask single-other 方向相对 C26 A 的 −0.00290/7/16 有有限改善，但 main32 context/all-mask other−own≈−0.000308/−0.000360，skip32≈−0.000501/−0.000099，top1 分别为 0/2 与 1/0（均 /32），平均排名 14.72–16.66；main32 专门 uniform all-mask 与该次 allmask 汇总相同，不是独立窗口。故 **不转默认、不扫 w/m、不延长**，只保留“固定 source16 的 single-other 方向改善”，不得称候选选择、pooled 检索、正确配对或 grounding 已恢复。该结果只覆盖单 seed、100 步、一个固定 other 源与 16/32 样本窗口；other 分支的 q_valid/pad 修正也意味着不能与 C21 作逐位实现比较。详见 [C27 报告](../experiments/2026-12-07_c27-allmask-cf/README.md)。

<a id="sec-2.2.16-c26"></a>
**C26. 全 mask query 下的 zero-attention utility 复验（DEV；100 步完成，增强一般源效用但未建立正确配对）。** C25 主实验沿用 `cross_text_all_mask_query=0`，文本 query 可看到未替换上下文，因此语言/上下文先验可独立降低 CE，zero−own 接近零不能直接证明图像源无用。C26 只修正这一实验前提：两臂均设 `cross_text_all_mask_query=1`、`cross_text_dense_ce=0`，从相同 C20 初始化配方各训练 100 步；A 臂 `cross_zero_util_weight=0`，B 臂 `w=0.05,m=0.1`，其余完全相同。它不是新损失、不需要新 Lean 命题，C25 的 zero 基线/q_valid/空 source/贡献边界全部沿用。

两臂串行、同卡、B=1/g=4、seed42。固定探针除普通 context CE 外，必须同时报告 all-mask query 的 CE 与 source16（探针的 `--all-mask-query`），以及 pooled/谱、main32+skip32 和训练开销。只有 B 相对 A 在 all-mask zero−own、other−own、top-1/排名或 pooled 上出现跨窗口一致改善且不损失能量/秩，才讨论 utility 候选；若 B 仅降低 own 训练 CE 而没有 source/配对收益，仍不转默认、不扫权重/margin、不延长。若 A/B 都没有图像源依赖，则结论应收窄为“全 mask query 下当前 reader/decoder 仍未稳定利用正确图像源”，而不是所有上下文条件下的普遍无效。

实际结果：A/B 的 image/text rank99=159/55 与 159/58，pooled top-1 均为 1/32；all-mask source16 的 zero−own 由 A≈−0.01290（4/16 zero 更差）变为 B≈**+0.06928**（13/16），证明该目标在固定 held-out 窗口显著增强了一般图像 attention 的 CE 必要性。但 B 的 other−own≈−0.00407（9/16），未优于 A 的 −0.00290（7/16）；main32 uniform all-mask CE other−own≈+0.00143、top1=1/32、平均排名 13.03（A 为 +0.00005、1/32、12.59），skip32 历史 allmask 模式 B≈+0.00166、top1=0/32，仍无正确选择或 pooled 改善。训练 utility 原始值在 0.70–0.80 波动、未持续下降，与 held-out 结果不是同一分布/掩码口径。故 **不转默认、不扫 w/m、不延长**；保留“一般源效用可增强”的正面机制证据，但不得把它称为样本特异性、正确配对或 grounding。该结果只覆盖单 seed、100 步与固定 16/32 窗口，不排除其他权重、更长训练或直接 other-source/区域对应目标。详见 [C26 报告](../experiments/2026-12-07_c26-allmask-zero-util/README.md)。

<a id="sec-2.2.16-c25"></a>
**C25. own-vs-zero-attention source utility margin（DEV；默认 0，有限 Lean 与 100 步可见上下文实验已完成；全 mask 复验见 C26）。** C22 中 A 阶段的 zero-attention−own 平均 CE 差由重建 base≈+0.0567 变为≈−0.0039，B/joint 也明显小于 base；other−own 仍不稳定。这提示“图像 attention 对当前 CE 的相对效用”可能比“另一张图是否更差”更直接，但单次 source16 只是描述性证据。C25 检验一个最小目标：对同一文本 query、同一目标 token 与 decoder，要求 own CE 比**关闭图像 attention**的基线低至少 \(m\)。它不是 other-source 配对损失，不要求 batch 内存在另一张图，也不保证图像样本特异性。

**C25.1 定义与真实计算图。** 令 \(\ell_{\rm own}\) 为现有图像 Z→reader→文本 decoder 在 `cross_ce_valid` 上的平均 CE，\(\ell_0\) 为仅把 `reader._attend` 的输出替换为零后的 CE；query 残差、`norm1(0)`、后续 MLP、q_valid 与 decoder 均保留。基线在 `no_grad` 下计算并 detach，训练损失为
\[
x=m+\ell_{\rm own}-\ell_0,\qquad L_{\rm zu}=\operatorname{softplus}(x),
\]
total 加入 \(w_{\rm zu}g_TL_{\rm zu}\)，其中 \(g_T\) 是**文本目标**的 PAC 门控：默认 `anchor_modality=image` 时 \(g_T=1-p=g_{\rm new}\)，文本锚定时 \(g_T=p=g_{\rm anchor}\)；不乘 DDP world size。C50 前的实现硬编码 \(g_{\rm new}\)，只在默认图像锚定下等价；详见 [§3.4.2 C50](active.md#sec-3.4.2-c50)。`cross_zero_util_weight=0` 时不执行额外 reader/decoder 前向；>0 时每 microbatch 增加一次 detached reader+decoder 前向，但不保存基线激活，也不重跑图像/文本 encoder。`pad_id` 由 `forward_losses` 显式传入，不能沿用 C1 辅助函数中 pad=0 的历史默认。

**C25.2 数学与 Lean 边界。** `ZeroAttentionUtility.lean` 复用 `CounterfactualSourceRanking` 的 violation/softplus/own 导数，证明 \(a+m\le z\Rightarrow x\le0\)、softplus 严格为正、等 CE 且 m=0 时 own 标量导数为 \(1/2\)；另用标量 witness 区分“零 attention 保留 q”与“全空 source 抑制整个 reader 状态”。它不证明真实 attention/MLP/Jacobian 非零、own 参数梯度非零、基线与诊断探针在所有 mask 下完全一致、Adam 更新、收敛、样本配对、检索或 grounding。满足 margin 时 softplus 仍为正，不是精确零 hinge；\(\ell_0\) detach 后只反传 own，不存在“把 zero 基线推高”的梯度。

**C25.3 小 batch、空集与代价。** B=1/g=1 不需要历史负源；只要存在有效 CE 目标且该 batch 的每个 query 行都有至少一个有效 source，就有定义。无有效目标、任一 query 行的 source_valid 全空或 CE mask 为空时，整个 microbatch 的该辅助项旁路并记录 valid=0，不把空 source 行误当作“保留残差的零 attention”；非有限 CE/输入没有单独分支，沿用训练主路径的非有限损失处理，不声称该辅助项已独立修复 NaN；首版只接图像→文本方向，不同时改图像生成。每步不入 M̄/optimizer checkpoint，不做跨 rank 负例归并；checkpoint cfg 只新增两个普通标量字段。CPU tiny/small 需验证默认零路径、zero 基线的残差保留与 detach、空目标/空 source、非零 pad、B=1/g=1、g=4 更新、贡献对账和配置恢复。0.3B 主要新增一次 reader+文本 decoder 前向，预计小于完整编码器/大词表训练的一倍 step 成本，但实际 step time/显存须实测；7B 只随 decoder 成本增长，不声称已测。

**C25.4 预注册实验与否决条件。** 主实验从与 C20 相同的初始化/配方出发，只新增 \(w=0.05,m=0.1\)，训练 step1→100、`schedule_steps=100`、B=1/g=4、seed42；它与 C20 报告是同训练步数的单因子对照，不是从 C20 100 步权重续训，也不使用 C22 的 replay 协议。首次启动因 zero 基线漏传 `q_valid` 被主动中止，日志/部分权重隔离为无效运行，不参与任何指标比较；修正后基线与 own 使用同一 `q_valid`，并增加精确残差/MLP/q mask 回归，正式结果只采用修正版。记录 own/zero CE、x、valid、grad_norm、任务损失、step time/显存。固定 held-out32 比较 pooled/谱、main32+skip32 CE 与 source16 的 own/other/zero 三组差分；只有 zero−own 稳定为正、other−own/top-1/排名或 pooled 至少一项实质改善且不损失能量/秩，才支持继续。若只降低训练 own CE 或 zero−own，而 other−own、候选排名/检索仍无跨窗口改善，不扫权重/margin、不延长、不转默认；那只能说明语言先验或一般源注意力更有用，不能证明正确图文配对。

**C25.5 100 步结果：不转默认（2026-12-07）。** 正式修正版 step1/25/50/75/100 total loss≈7.015/6.717/7.809/7.509/7.094，`cross_zero_util` 原始项≈0.712/0.744/0.764/0.708/0.754，没有持续下降；step100 grad≈2.11、step≈5.58 s、显存≈5.96 GB，未见 NaN/OOM。held-out image/text rank99=159/60、PR=32.70/6.30、dead=0，pooled i2t/t2i=1/32、0/32、own−other≈−7.1e−4。skip0/skip32 context other−own≈+0.00293/+0.00249，但 top1=3/32、1/32，all-mask=+0.00102/−0.00029；source16 other−own≈−0.00685（7/16）、zero−own≈+0.00117（7/16），reader 换图 Z 差≈0.0733。故按门禁 **不扫 w/m、不延长、不转默认**：两个 context 窗口的小正均值没有转化为正确候选、single-other、zero utility 或 pooled 优势，不能宣称样本级对应改善。该结论只覆盖 w=0.05/m=0.1、单 seed、100 步与当前高秩背景，不排除其他权重/更长训练或学习式区域对应。详见 [C25 报告](../experiments/2026-12-07_c25-zero-util/README.md)。

<a id="sec-2.2.16-c24"></a>
**C24. 高秩 Z 的 token 集合最近邻检索（DEV；只读诊断，未支持 pooled 瓶颈解释）。** C18–C22 后仍需区分“pooled mean 丢失已有局部对应”与“最终 Z 本身缺少可迁移样本信息”。本诊断在重建的 C20 高秩 100 步 checkpoint 上，对 32 个 held-out 样本的有效 token 行做 L2 归一化，并计算无学习的双向 top-k/Chamfer 集合分数；比较 raw、序列内去均值和候选全集去共模，k=1,4。它不是训练损失，不假设图文位置一一对应，也不引入新的配对、负例、M̄ 状态或 Lean 命题。序列中心化后的真正 pooled 向量严格为零，故 pooled 项必须标记 undefined；全局中心化只作 transductive 共模诊断，不能作为训练预处理。

raw pooled top-1=i2t/t2i=1/32、1/32；raw sym-top1/sym-top4=1/32、1/32 与 1/32、2/32，own−other≈\(+2.0\times10^{-4}\)/\(+6.8\times10^{-4}\)，平均排名≈15.56/15.34。raw 单方向最好为 t2i-top4 的 2/32、0/32 与 Δ≈+0.00189，但其他方向/top-k 不一致。序列内去共模后 sym-top1/top4 的 own−other≈−0.00233/−0.00209，全局去共模≈−0.00434/−0.00445，未释放稳定配对。因此 **不实现 Chamfer/top-k 训练损失、不扫 k/温度/中心方式、不扩大 B**。该结果只覆盖单一高秩 checkpoint、最终 online Z、无参数余弦集合匹配和一个 32 样本窗口，不排除学习式 cross-attention、区域—短语对应、其他层/教师或非线性 token matcher；也不证明 token 中完全不存在样本身份信息。详见 [C24 报告](../experiments/2026-12-07_c24-token-set/README.md)。

<a id="sec-2.2.16-c22"></a>
**C22. reader/decoder 与 head/core 的短程交替优化（DEV；诊断脚本与有限 Lean 已完成，25 步三臂未通过配对门禁）。** C20/C21 后仍不能区分“reader/decoder 训练不足或被编码器变化干扰”与“编码器缺少可迁移配对信息”。C22 采用 block-coordinate 式短程对照：阶段 A 只更新两个 cross-modal reader 与两个 decoder，阶段 B 只更新 encoder head/core 与 predictor；前端、target、anchor 始终冻结，损失、数据、B=1/g=4 与 M̄/EMA 协议不变。它不是新损失或新默认训练 schedule，也不宣称交替优化必然优于联合训练。

**C22.1 真实梯度与优化器边界。** `requires_grad=False` 只阻止被冻结参数自身更新，**不切断损失经这些模块向其输入和上游 encoder 的反向传播**。因此阶段 B 冻结 reader/decoder 后，CE 仍可把梯度送到 head/core；阶段 A 冻结 head/core 后，reader/decoder 得到梯度，但上游参数不更新。阶段 B 的 predictor/JEPA 路径同理。脚本恢复完整 PAC 参数组和历史 optimizer moments，而不是重建只含当前可训练参数的新优化器；因此它是“带历史状态的选择性更新”，不是从零动量的严格 block-coordinate 或坐标下降证明。被排除参数的历史状态保留，重新进入下一阶段时仍可能影响首步。checkpoint 保存完整模型/优化器与 step，M̄ 从输入 ckpt 恢复后继续按既有 step/window 规则运行，不能宣称窗口统计与重放数据完全一致。

**C22.2 Lean 能证明与不能证明的内容。** `AlternatingFreeze.lean` 对标量二次损失 \((\theta\phi-y)^2\) 证明 θ/φ 的一阶展开、φ=1 且残差非零时 θ 的交叉项非零，以及 φ=0 时 θ 损失恒定。这对应两个有限事实：冻结一个参数块不等于消除另一块的梯度；下游映射恰为零时上游一阶项才消失。它**不**证明真实 reader/decoder 是线性标量 φ、非零 Jacobian、参数梯度不抵消、Adam 状态正确、交替收敛、秩保持、样本配对或泛化。也不证明恢复 optimizer state 与 `requires_grad` 选择在 bitsandbytes 8bit 下完全等价于数学上的投影坐标步骤。

**C22.3 数据与实验门禁。** 为与 C20 的 100 步起点可比，需要先用相同 seed42、`shuffle_buffer`、增强与数据顺序重建 C20 100 步 checkpoint；原权重已按清理规则删除，不能把新跑的 C20 称为原 ckpt 的逐位复现。阶段 A/B 各 25 步、`start_step=100`、`schedule_steps=100`，保持 PAC 后期相位；另设从同一起点继续联合训练 25 步的 `joint` 对照，避免把“多训练 25 步”误认为交替收益；若远程资源或时间不足，应明确标为未完成门禁，不能用 A/B 单臂结果替代该对照。优化器保留完整参数组与历史，冻结参数 `grad=None`，AdamW 跳过更新；不得按阶段过滤组后再 load 旧 state。记录每阶段可训练参数、实际更新、梯度、任务损失、step time 与 checkpoint。固定 held-out32 的检索/谱/CE、skip32 第二窗口 CE 和 source16 为主要比较；只有 reader/decoder 阶段改善 CE/source 指标且不损失能量/秩，才支持“reader 训练不足”，只有 head/core 阶段进一步改善配对才支持“接口/核心映射可在固定 reader 下对齐”。若仅训练 loss 下降而 held-out 间隔/top-1/检索无改善，不延长、不扫 lr、不转默认。

实际执行后还必须补充两条协议事实：各次 invocation 都从 seed42 重建数据流并读取前 100 个样本，因此 A→B 是**同一 replay 窗口上的顺序选择性更新**，不是从 A 已消费的第 100 个样本之后继续；原运行也没有用 `torch.manual_seed` 固定训练掩码 RNG，故不同阶段及重复 B 的随机 mask 不相同。后续脚本已增加 `--data-skip` 与 CPU/CUDA RNG 固定，但没有据此追加新训练。`share_trunk=True` 时两个 encoder core 本就指向 `shared_online`，显式将后者加入模块列表只是去重与审计，不是新增参数范围。

**C22.4 25 步结果：未通过配对门禁。** 重建 C20 高秩起点后，base/image/text rank99=159/58；A 冻结 encoder，因此 Z、谱与检索严格不变；B/joint 后 image/text rank99=158/58 与 160/56，未发生短期再塌缩。pooled 检索四臂均约 1/32。main32 上 A/B/joint 的 context other−own≈\(-4.3\times10^{-5}\)/\(-4.2\times10^{-4}\)/\(-1.18\times10^{-3}\)，base 为 \(+1.59\times10^{-3}\)；skip32 上 A/B/joint≈\(+2.6\times10^{-4}\)/\(+9.2\times10^{-4}\)/\(+2.10\times10^{-3}\)，方向不一致。source16 的 other 更差数 A/B/joint=6/7/7（base=8）；A 的 zero-attention−own 平均 CE 差由 base≈+0.0567 变为≈−0.0039，说明其更依赖一般文本/先验而非正确图像源。补充的 B-full 重放仅显式列出 `shared_online`，执行时仍未固定训练掩码 RNG；share-trunk 下它本就是两个 core 的同一对象，可训练参数仍为 6,310,656，不是漏训修复或新实验臂。其 image/text rank99=157/56、检索 1/32；main32 context/all-mask 的 Δ≈\(+6.7\times10^{-4}\)/\(+1.5\times10^{-4}\)，skip32≈\(+9.2\times10^{-4}\)/\(-3.6\times10^{-4}\)，仍未同时通过两个窗口和两种 query 模式。两次 B 的 main32 context 符号相反，说明短窗结果受未固定 mask RNG 影响；B-full 差异不能归因于显式别名，也不能当作第二次交替的收益。故 **不延长、不扫阶段长度/lr、不转默认轮换 schedule**。该结论只覆盖单 seed、25 步、保留历史 optimizer 状态和当前数据流，不否定更长或不同划分的交替优化，也不证明 Z 中完全不存在非线性/token 级样本信息。详见 [C22 报告](../experiments/2026-12-07_c22-alternating/README.md)。

<a id="sec-2.2.16-c193"></a>
**C193. 混合配对 batch 的按模态更新掩码与 EMA 冻结（已实现实验开关，默认 `all`；推导留 DEV，训练收益待验）。** 与 C22 的“不同阶段切换数据/参数组”不同，本轮不划分独立 T/I 数据集：每个 optimizer step 仍处理同一批图文对，完整 total、M̄ 观测、reader 前向和梯度图不变，只在 backward 后限制哪些参数允许 optimizer 与 EMA 更新。目的为检验“单模态内部优化是否被另一模态/共享核心的同步更新干扰”，不是宣称模态间存在明确数据边界。

**定义与参数归属。** 令 \(P_s\) 为参数坐标掩码，\(g^{(s)}=P_sg\)，\(s\in\{\mathrm{text},\mathrm{image},\mathrm{joint}\}\)。`text` 包含 `text_online` 的非共享 thin 参数、`text_decoder`、`txt_from_img`（按 query 模态归属，即使 K/V 来自图像）、`native_pool_text` 与 `stat_predictors["text"]`；`image` 对称，并包含 `native_pool_image`、`stat_predictors["image"]` 与 image-flow adapter 的新增参数；`joint` 为所有原本可训练参数。`share_trunk=True` 时先按对象 ID 排除 `shared_online`，所以 text/image 均不更新共享 core/predictor；`share_trunk=False` 时各自 core 自然归入对应侧。`shared_online`、predictor、PSI 与 velocity 显式归 shared/joint；选择性模式启动时校验所有可训练参数恰有一个归属，未分类或重叠直接报错，防止新辅助头被静默冻结到 joint 阶段。非活动参数设 `grad=None` 而非零梯度，使普通 AdamW 与实测 AdamW8bit 跳过该参数及其 decoupled weight decay；裁剪只在活动参数上计算。优化器 param-group 顺序、PAC lr、历史 moments 与 checkpoint 格式不变，resume 按全局 step 决定 scope。

**EMA 逻辑。** `update_target(raw, decay, scope)` 在 `joint` 时保持旧行为；`text`/`image` 只对相应 thin encoder 调 `_ema_thin_params`，共享 `shared_online→shared_target` 仅在 `joint` 执行。因此 text step 中 image online/target 与 shared target 均不漂移；image step 对称。M̄ window/EMA 仍记录真实配对 batch 的 detached 统计，不属于“参数冻结”范畴。

**预算。** `modality_update_mode=phases`、`modality_update_schedule="text:100,image:100,joint:300"` 表示全局 step 1–100 text、101–200 image、201–500 joint；超过 500 后保持最后阶段 joint，不循环重启。`cycle` 另支持 `text,image,joint,joint` 等循环 pattern。默认 `all` 与旧行为一致。resume 不允许改变 mode/pattern/schedule；新课程须用 `--init-from`。这使 phases 与 all-joint 对照可使用相同 500 optimizer steps、B=1/g=4、数据顺序、PAC schedule 与初始化。

**Lean 与验证边界。** `ModalityUpdateScope.lean` 已证 \(P_s^2=P_s\)、非活动坐标为 0、text/image 有限集合可分离、EMA 门控 0/1 不变式及 1–100/101–200/201–500 的调度边界。它**不**证明 AdamW/8bit 实现必然跳过 `None`、weight decay 被跳过、真实 autograd/DDP、EMA 数值 kernel、收敛、反塌缩、泛化或跨模态语义配对；这些由 13 项 Python 测试（含 DDP 拒绝、辅助头归属与 fail-closed）、A800 AdamW8bit 检查、0.3B 两步预检及正式实验分别验证。当前 DDP 在 backward 归约后才清梯度，故 world_size>1 的非 `all` 模式由 `validate_distributed_scope` 显式拒绝；尚未实现归约前 mask，不得声称多卡语义等价。完整前向仍计算另一模态损失，因此“冻结参数”不等于“不计算该侧损失”，也不等于切断到上游的梯度；总 loss 曲线不能直接解释为活动参数的损失。

**实验状态：500+500 步已完成，课程未通过配对门禁，保持默认 `all`。** 0.3B/B=1/g=4 两步预检通过：text step 后 text head/reader 与 text target 更新，image head/reader 不变；shared online/target 各 62 个张量相对 C66 逐位不变，checkpoint 保存 phases 配置。首轮正式 phases 后发现 `native_pool_image/text` 两个可训练投影未列入单模态归属，前 200 步被意外冻结；已补齐 NP/stat predictor/image-flow 归属并增加未分类参数 fail-closed，旧 phases 仅留作协议审计，修正版从同初始化重跑，`all` 对照不变。最终 text/image/joint 活动张量为 83,667,776/18,089,728/123,325,504，500 步 scope 0 mismatch，两臂 checkpoint 非有限张量均为 0。

固定评价中，8 组 CE32 margin 的 phases−all 配对 bootstrap CI 全部跨 0，7/8 点估计为负，phases own CE 在 7/8 组更高；source16 other−own 两协议方向相反且 CI 跨 0。valid zero-attention−own 的 Δ=+0.069239，CI `[+0.030015,+0.108005]`，但 novalid Δ=−0.032920、CI 跨 0，不能称为稳定正确源或配对改善。pooled i2t/t2i top-1 两臂均为 1/32；held-out image token PR 41.51 vs 52.58、text 9.16 vs 10.40，但 phases top1 能量更高、std 更低，不能把 PR 下降解释为反塌缩改善。故不转默认、不扫阶段比例/lr、不延长；该结论只覆盖单初始化/seed、固定 C66 与冻结前端、500 步和固定 16/32 样本窗口。详见 [C193 报告](../experiments/2026-12-10_c193-modality-scope/README.md)。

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

若 \(c\) 或 \(z_1\) 来自编码器，必须明确 stop-gradient、冻结与 EMA 状态。训练和推理还必须使用同一条件映射：若使用 online 条件，Flow 阶段应冻结同一 online 编码器并在推理保留该路径；若使用 EMA target，则推理必须保留 target 编码器。当前独立 Flow 阶段与推理均使用 online 条件，旧“训练 target、推理 online”的不一致记录已不适用于这条路径；但主预训 Flow、不同推理入口及 valid mask 仍需逐一审计。相同权重但预处理、tokenization、valid mask 或 eval/train 行为不同，也不构成一致条件。

**4. 端点可解码性不是 Flow 损失的推论。** 即使速度回归和数值积分完全符合设计，采样端点 \(\hat z_1\) 仍可能偏离编码目标 \(z_1\)。若解码器对连续 latent 为 \(L_D\)-Lipschitz，则

\[
\|D_m(\hat z_1)-D_m(z_1)\|
\le L_D\|\hat z_1-z_1\|.
\]

该界不覆盖离散 token 的 logits 决策边界，也不证明采样端点位于解码器训练见过的编码分布内。若新增采样端点解码损失，必须单独定义目标分布、是否对速度场 stop-gradient，以及它是合理生成还是原样本重建；不能无条件对任意采样端点继续使用原配对样本的精确 MSE/CE。

**5. Z 轨迹、跨模态与输出变化是三个正交分类轴。** 对固定 \(z\)，必须区分 \(\mathcal T(z)\ne z\) 与 \(D_m(\mathcal T(z))\ne D_m(z)\)。取线性解码器 \(D(z_1,z_2)=z_1\)、\(z=(0,0)\)、\(\delta=(0,1)\)、\(\mathcal T(z)=z+\delta\)，则 Z 已移动但解码结果不变。反之，\(\mathcal T=\mathrm{id}\) 时，\(D_T(Z_I)\) 仍可以是跨模态条件生成。

因此，“重建 = 恒等、生成 = 非恒等”只能作为 Z 上的算子分类，不能直接当成解码输出是否变化的分类。相关有限代数 witness 见 `SharedZAlgebra.lean`；它不证明真实解码器的全部不敏感方向或训练收益。

**6. 长度与恢复边界。** 内容位置只依赖有效 token 的顺序，不依赖 pad 总数或左右布局；相同内容的第 \(j\) 个有效 token 应取得相同位置序号。定理与前提见 [§2.2.14.22](#sec-2.2.14.22)。新位置表、配置和优化器 schema 的保存恢复是工程验证；旧 checkpoint、旧 optimizer moments、RNG/课程状态和旧输出逐字复现不属于第一阶段承诺。

<a id="sec-2.15"></a>
### 2.15 任意模态的通用 Z-Core：可学习 set reader、版本记忆与 O(K) 扩展（DEV，未实现）

> **状态（2026-12-11）：候选架构与有限核心命题已形式化，未接入生产模型或训练。** 本节针对 Phase 0 的“无标签 k-means 余弦签名”失败，研究保留 token/完整向量信息的可学习读取，而不是恢复 M 维关系签名。Lean 只证明访问控制、集合代数、置换、条件梯度、参数冻结和模块计数；**不证明跨模态语义、检索 top-1、优化收敛、反塌缩或训练收益**。现行图文路径仍以 [§2.2.17](active.md#sec-2.2.17) 和源码为准。

<a id="sec-2.15.1"></a>
#### 2.15.1 问题、对象与非目标

Phase 0 表明：锚点覆盖良好不等于跨模态公共坐标成立；无标签聚类使 98–99% 的锚点由单一模态主导，M=16–512 的签名检索显著低于完整 768 维中心化教师向量。由此不能推出“任何 reader 都无用”，也不能推出“可学习 attention 必能解决问题”。需要把结论拆成三层：

1. **接口层**：任意数量的模态如何以统一 Z token、valid 和控制元数据接入；缺失、空源、错版和未来记忆如何处理。
2. **条件代数层**：reader 的值路径何时非零，冻结旧参数和隔离旧路由何时使旧输出不变，新增模态需要多少专属模块。
3. **经验语义层**：配对数据是否提供可学习且能泛化的跨模态身份，Z 是否保留相应信息，reader/decoder 是否实际使用。这一层只能由后续训练与 held-out 实验裁决。

设模态索引 \(m\in\mathcal M\) 为有限类型，不把 \(\mathcal M\) 固定为 \(\{I,T\}\)。模态 \(m\) 的输入为 \(x_m\)，其编码器与 Z 投影为 \(E_m,P_m\)：

\[
Z_m=P_m(E_m(x_m))\in\mathbb R^{L_m\times d},\qquad
v_m\in\{0,1\}^{L_m}.
\]

连续 Z、独立长度和 valid 规则不变；不得引入码本、FSQ/VQ 或把样本级 pooled 向量重新变成唯一瓶颈。动作、触觉、本体、声音等只需提供自己的 \(E_m,P_m,D_m\)，不需要伪装成图像或文本。

<a id="sec-2.15.2"></a>
#### 2.15.2 单一共享 set reader 与类型化控制

每个 source \(j\) 由值 \(z_j\in\mathbb R^d\) 和控制 \(c_j\) 组成。控制只允许模态类型、内容位置、时间戳、valid、episode、命名空间、记忆版本和坐标系等**非内容信息**。对 query \(q\)，抽象读取为

\[
\widetilde Z_q=R_\theta(q,S;\kappa_q),\qquad
\alpha_j=\frac{\widetilde v_j\exp s_\theta(q,z_j,c_j)}
{\sum_{\ell}\widetilde v_\ell\exp s_\theta(q,z_\ell,c_\ell)},\qquad
r(q,S)=W_O\sum_j\alpha_j W_Vz_j.
\]

\(\widetilde v_j=1\) 当且仅当物理 token 有效，且记忆的时间、命名空间、版本、episode 与当前策略匹配。真实实现可沿用现有 Q/K/V、多头 SDPA、query 残差、Norm 和 MLP，但所有 Q/K/V 内容输入必须是 Z 或其同维派生状态。原始教师 pooler、编码器 hidden、词/patch 嵌入和 K/V cache 不得直接进入 decoder；若使用完整 768 维教师记忆，必须经固定版本的 \(P_{\rm mem}\) 映射为 \(d\) 维 Z 记忆，并保存教师模型、中心化统计、PCA/投影和坐标版本。

**时间与版本隔离。** 最小接纳条件为

\[
\operatorname{admit}(p,k)=
(k.ns=p.ns)\land(k.ver=p.ver)\land
\operatorname{notFuture}(p.now,k.time),
\]

实际还可加入 episode、坐标系和权限检查。改变这些控制会改变可见集合，因此“无效内容不影响输出”只在 score 不读取被排除内容时成立；若检索器先用干净答案或未来信息选择候选，再把选中项交给 reader，仍构成答案/未来泄漏。top-k/ANN 选择若不可微，必须作为离散访问控制单独审计，不能借用连续 attention 的定理为其无泄漏或正确性背书。

<a id="sec-2.15.3"></a>
#### 2.15.3 可学习性与不可辨识边界

对非空有限源集合，权重非负且和为 1；无效位置权重为 0，改变其值不改变消息。全部有效值同为 \(v\) 时，无 \(W_O\) 的抽象消息等于 \(v\)。若只有一个有效 source \(i\)，则 \(\alpha_i=1\)，消息严格为 \(z_i\)。这说明 reader 至少保留了单源值通路，但不说明 q/k 能选中正确 source，也不说明 \(W_V,W_O\)、LayerNorm、query 残差或 decoder 的组合梯度非零。

标量值路径取 \(L=(cv-y)^2\)，则

\[
\left.\frac{dL}{dt}\right|_{t=0}
=2c(cv-y),
\]

故 \(c\ne0\) 且 \(cv\ne y\) 时方向导数非零。这里 \(c\) 是注意力、V/O 和后续映射的抽象乘积，不是独立可训练参数；向量/Jacobian、共享参数跨模态抵消、Adam 和裁剪均未由该式证明。全空 source 时读取恒为 0，值方向导数为 0；真实 SDPA 还必须先临时屏蔽全空行以避免 NaN，再在整个读取块后清零，并传播 q_valid。

reader 仍不是单射编码器。等权二元集合中，\([1,-1]\) 与 \([-1,1]\) 的均值消息都为 0；一般地，值映射核、注意力对称化和有限输出维数都可造成碰撞。因此“可学习 reader”只能读取 Z 中已有且路由可见的信息，不能恢复被 \(P_m\) 丢弃的 hidden 信息，也不能保证实例级身份可辨识。

<a id="sec-2.15.4"></a>
#### 2.15.4 O(K) 是模块数，不是免除读取算力

若为 \(K\) 个有向模态对各建一个 reader，则模块数为 \(K(K-1)\)；共享 set reader 方案只有一个 reader，新增模态 \(K\to K+1\) 时不复制共享 reader/core，只增加自己的 \(E_{K+1},P_{K+1},D_{K+1}\)、必要的模态/坐标控制及可能的输出 adapter。P 轨只训练这些新接口和显式批准的 reader 分支，旧 \(E_{<K},P_{<K},G,R,D_{<K}\) 冻结；U 轨只做模态内校准、Z 时序预测和本模态 decoder，标记 `uncalibrated`，不得宣称跨模态语义对齐。

“旧模态输出不变”需要两个独立前提：

1. 旧参数和旧 target/EMA 状态冻结，优化器与 weight decay 不更新它们；
2. 旧 query 的可见 source、路由、控制和记忆版本不变，即不把新模态自动加入旧 query。

只满足 1 而允许旧 query 读取新 source，输出通常仍会改变。共享 reader 若允许新模态更新，也不能声称旧函数严格不变；需要按 query/source 路由使用独立 adapter，或把共享 reader 一并冻结。新增模态不会自动保证正迁移，共享 core 受限联合微调仍是单独实验。

若所有 query 读取所有 source，总注意力成本仍随总 query/source token 数增长，主项为 \(O(L_qL_sd)\)（含投影和 FFN 常数），显式注意力矩阵约 \(O(L_qL_s)\)/头。**O(K) 指专属接口和两两模块数，不指端到端注意力 FLOPs 与 K 无关。**

<a id="sec-2.15.5"></a>
#### 2.15.5 小 batch、恢复、三档代价与替代构造

- **B=1/g=1**：上述读取不依赖跨样本统计、负样本或队列，单样本即可前向/反向；没有配对或源为空时必须走显式零/旁路，不能伪造跨模态检索指标。
- **B=1/g=4**：各 microbatch 的损失权重、有效 token 归一化和历史 detach 沿用当前训练契约；不能把累积的 token 行当独立样本，也不能用窗口统计冒充 batch 估计。
- **恢复**：reader/adapter、模态类型嵌入、记忆投影和任何可学习版本键若参与训练，必须进入 optimizer、state_dict 和 resume；只读外部记忆必须持久化其内容身份、时间/版本、教师与投影来源。缺失旧字段按 schema 标 `ABSENT`，不能静默用新记忆补成旧实验。
- **三档**：CPU tiny/small 用小 \(d,L_q,L_s\) 验证空源、mask、版本隔离、梯度和保存恢复；0.3B–7B 使用同一模块定义与 SDPA/bf16/梯度检查点，按真实 \(L_q,L_s\) 测显存和步时；大规模只扩展 token/记忆规模，不增加两两模态头。ANN/检索若引入，需另报召回率、版本一致性和未来泄漏，不在本节默认路径。
- **替代方案**：两两专用 reader 最直接但有 \(O(K^2)\) 模块与路由维护成本；完整教师向量直接接 decoder 可绕开 d 维 Z，但违反唯一 Z 内容接口并可能形成答案旁路；先聚类成 M 维签名已被 Phase 0 否定。共享 set reader 保留 token 级信息和 query 条件路由，是本节选择的折中，但它本身不提供跨模态监督。

<a id="sec-2.15.6"></a>
#### 2.15.6 Lean 证据与下一步门禁

`lean-math/LeanMath/Encoder/UniversalZCore.lean` 已通过 `lake env lean`：

| 命题 | 覆盖范围 |
|---|---|
| `weight_nonneg`、`weight_invalid`、`weight_sum_one` | 非空有限源集合的原始权重、mask 和归一化 |
| `empty_read_zero`、`all_invalid_weight_zero` | 全空源；Lean 除零为 0，不替代真实 SDPA 安全分支 |
| `invalid_content_irrelevant` | score/valid 不变时，无效位置的值不影响读取 |
| `memoryAdmit_false_namespace/version/future` | 命名空间、版本和时间不匹配时拒绝 |
| `readMessage_perm` | source、分数和值同时置换的集合不变性 |
| `single_valid_read`、`readMessage_constant_value` | 单有效源/同值源的精确读取 |
| `valueSqLoss_hasDerivAt`、`value_deriv_nonzero`、`empty_source_value_deriv_zero` | 标量值路径的非零导数条件与空源零方向导数 |
| `pair_collision`、`pairValue_ne` | 等权相反序列的消息碰撞，非单射边界 |
| `pairwiseReaders_succ`、`adding_modality_adds_one_shared_reader` | 有向两两 reader 计数与共享 reader 不随 K 复制 |
| `old_parameters_frozen`、`old_route_unchanged_if_frozen_and_isolated`、`frozen_parameters_do_not_imply_route_invariant` | 冻结参数、旧路由隔离及二者区别 |

未形式化：真实 Q/K/V/SDPA、softmax 数值稳定、多头与 LayerNorm、完整参数 Jacobian、DDP/EMA/AdamW、checkpoint、检索器召回与泄漏、ANN、教师语义、跨模态对齐、泛化、收敛和 GPU 性能。

**后续门禁**：Lean 通过只允许进入实现审查，不授权直接改默认训练。若实现该构造，先在冻结特征/固定 checkpoint 上区分“Z 中已有信息的可读性”“reader 的固定集拟合”“held-out 配对泛化”，再决定是否进行 B=1/g=4 短程训练。主指标使用 own/other、top1/MRR/G=4 与 decoder 下游，不再以平均 margin 单独裁决；不扫描锚点 M、签名维度或损失权重。若固定集可拟合而 held-out 不改善，只能报告记忆/优化或泛化边界，不能宣称任意模态语义层已经成立。

<a id="sec-2.15.7"></a>
#### 2.15.7 数学审查：接口可行不等于语义对齐

本节审查“统一 Z + 变长 set reader + 任意模态接入”是否足以推出多模态对齐。结论是：**没有变长接口上的数学矛盾，但有四个不能由架构本身消除的条件——任务信息必须到达 Z、联合对应必须由数据/目标提供、评价度量必须固定且正确、有限 reader 必须能隔离或忽略不需要的源。** 下列命题区分必然成立的信息/代数结论与需要经验验证的优化和泛化前提。

**A1. 共同维度不是共同坐标；对齐必须相对于任务等价关系和读出度量。** 对任意可逆映射 \(T\)，若把所有编码器改为 \(Z'_m=T Z_m\)，并把 decoder 改为 \(D'=D\circ T^{-1}\)，则 \(D'(T Z_m)=D(Z_m)\)。因此“同一 \(d\) 维空间”本身不能确定神经元坐标、距离或语义；坐标由训练目标、锚点和读出共同固定。若检索使用固定欧氏距离，只有正交变换天然保持全部距离；一般 \(T\) 需要把度量改为 \(G=(T^{-1})^\top T^{-1}\) 才保持内积。任意 K 个独立配对头还可能产生互不一致的两两坐标：即使理想映射 \(h_{mn}\) 能把 m 送到 n，也一般不满足 \(h_{mk}=h_{nk}\circ h_{mn}\)。共同枢纽要求存在 \(u\) 和 \(g_m\)，使同一事件的 \(g_m(z_m)=u\)，从而在精确成立时自动具有 \(g_m(z_m)=g_n(z_n)\) 的传递一致性；共享 Z 提供这种共同参照的可能性，但不提供唯一的语义标定，也不保证 \(g_m\) 已被学出。

对有限候选集，设参考得分 \(S^\star_{ij}\) 的正确项 margin 为
\[
\delta_i=S^\star_{ii}-\max_{j\ne i}S^\star_{ij}>0,
\]
学习得分 \(S^\theta\) 满足 \(\max_{ij}|S^\theta_{ij}-S^\star_{ij}|\le\varepsilon\)，且 \(2\varepsilon<\delta_i\)，则学习得分的 top-1 与参考一致。该结论复用 `TeacherGramAlign.top1_of_margin`；它只迁移**参考排序**，不证明参考排序在语义上正确，也不证明训练能达到 \(\varepsilon\)。任意模态、每个 query 方向和候选集合都要分别验证 margin。

**A2. Z 的信息上限：reader 只能读取已进入可见 Z 的信息。** 设模态原始输入为 \(X_m\)，目标为 \(Y\)，编码器和共享核心的复合为 \(Z_m=f_m(X_m)\)。因为 \(Z_m\) 是 \(X_m\) 的函数，在离散有限熵条件下有
\[
H(Y\mid Z_m)=H(Y\mid X_m)+I(Y;X_m\mid Z_m)\ge H(Y\mid X_m).
\]
平方损失且 \(Y\in L^2\) 时（标量情形如下；向量按坐标或协方差解释），给定 \(Z\) 的最优预测为 \(\mathbb E[Y\mid Z]\)，Bayes 风险为 \(\mathbb E[\operatorname{Var}(Y\mid Z)]\)；若 \(f_m\) 丢弃了与 \(Y\) 有关的信息，风险可以严格大于直接观察 \(X_m\)。任何后续 reader、decoder、PSCO 或反馈都不能在没有额外观测/旁路时恢复该信息。

有限 witness：令 \(X=(U,V)\)，\(U,V\) 为独立公平比特，\(Z=U\)，目标 \(Y=V\)。两个不同输入 \((0,0),(0,1)\) 产生相同 \(Z=0\) 而 \(Y\) 不同；任意确定性 decoder \(D(0)\) 至少在其中一个样本上出错。Lean 的 `discarded_hidden_target_unrecoverable` 证明这一“两个目标不可能同时被同一读出正确恢复”的边界。它不表示现有编码器一定丢弃了所有配对信息，只说明**必须先测 Z 的信息可读性，不能把 reader 拟合失败都归因于路由**。

对 token 级对齐，还要把 \(Y\) 明确为区域—短语、帧—触觉事件或动作—结果对应变量。样本级配对损失只约束样本/池化表示；token 集合置换、注意力混合和有限维状态仍可能使局部对应不可辨识。因此样本级 top1 与 token/区域级 grounding 必须分开验收。

**A3. 更多信息的 Bayes 单调性不适用于固定 softmax reader。** 若可见信息从 \(\mathcal S\) 增至 \(\mathcal T\)，且 \(\mathcal S\subseteq\sigma(\mathcal T)\)，则对平方风险有
\[
\mathbb E[\operatorname{Var}(Y\mid\mathcal T)]
\le \mathbb E[\operatorname{Var}(Y\mid\mathcal S)],
\]
因为
\[
\operatorname{Var}(Y\mid\mathcal S)
=\mathbb E[\operatorname{Var}(Y\mid\mathcal T)\mid\mathcal S]
+\operatorname{Var}(\mathbb E[Y\mid\mathcal T]\mid\mathcal S).
\]
这描述**知道真实联合分布、可在全部可测函数中选择且能忽略额外信息的 Bayes 最优读出**，不是有限训练模型的单调收益保证。

固定有限分数的 softmax 对每个有效源给出正权重。设旧源总指数质量为 \(Z_s>0\)（此处仅为局部归一化记号，不是 Z 状态），新源总指数质量为 \(E>0\)，旧分数对应权重为 \(e_i/Z_s\)；加入新源后
\[
\alpha'_i=\frac{e_i}{Z_s+E}
=\left(1-\frac{E}{Z_s+E}\right)\alpha_i.
\]
因此即使旧参数和旧 Z 完全冻结，旧源总权重也会乘以 \(Z_s/(Z_s+E)<1\)。若新源值为 0，旧消息会按同一比例缩小；若新源非零，还会加入新的方向。只有把新源显式 mask 掉，或在旧 reader/旧共享参数冻结时不让新源进入旧 query 的 source 集合，才能在不重训的情况下保持旧读取；若允许新源进入或更新共享 reader，则需重新训练并校准，不能先宣称旧输出不变或必有收益。`new_source_weight_scale` 将该缩放写成有限实数恒等式。

所以“多一个模态总不会更差”只在 Bayes 最优可忽略模型的意义下成立；对当前 softmax、有限数据和训练后的 reader，新源可能稀释旧源、引入分布偏移并造成负迁移。

**A4. 无配对边际数据不能识别跨模态实例对应。** 设两个模态的无配对数据集分别为 \(\{x_i^m\}_{i=1}^N\) 与 \(\{x_j^n\}_{j=1}^N\)。任意双射 \(\sigma\) 都可构造联合配对 \((x_i^m,x_{\sigma(i)}^n)\)，而两个经验边际分布完全不变。因此只使用各模态边际、模态内时序重构、谱正则或独立 JEPA 的目标，不能区分正确配对与任意置换；共享 d 维空间也不能补上该联合信息。时间同步、动作—下一状态、共同结果、语言描述、人工标注或已知跨模态先验，都是在提供额外的联合/结构假设。

故 U 轨可以学习模态内结构、公共分布形状或在额外先验下的软对应，但必须标记 `uncalibrated`，不能声称实例级跨模态语义对齐。P 轨的“配对”也不必是一一配对；多描述、多模态同步窗口和动作多结果应显式记录其对应关系。

**A5. 单正例对比目标与多对多语义等价可能冲突。** 设任务等价关系为 \(i\sim_{\rm task}k\)：同图多 caption、同一事件的多个传感器窗口、同一状态的多个动作结果都可能互为有效正例。若 InfoNCE 只把数据索引 \(i\) 当正例，而把所有 \(k\ne i\) 当负例，则最小化该目标会压低其他候选相对正确项的得分，与“同类应对齐”的目标矛盾。此时 exact-pair top1 低可能部分来自评价/目标定义错误，而不是 encoder 完全没有信息。

正确做法是先定义任务等价类 \(\mathcal P(i)\)，使用多正例监督/评价，或明确声明只做“唯一实例配对”这一更窄任务。对任意 K 模态，还需区分：

- 同一样本/事件的多模态对应；
- 同一语义类别的多个实例；
- 动作导致的多个可能未来；
- 时间上相邻但非同一状态的窗口。

这四者不能共用一个“非我即负”的关系。B=1/g=1 没有候选负例，对比项不能提供跨实例排序压力；梯度累积不会自动产生配对联合信息，队列还会引入陈旧样本和假负例。此时逐样本 decoder/结果目标仍可训练，但不能把损失下降写成检索对齐。

**A6. 变长 token 对齐需要对应监督，不是长度归一化。** masked mean、attention pooling 和 set reader 都必须处理长度差异，但“能处理长度”只解决形状与分母。若希望词—区域、事件—触觉或动作—结果的局部对应，需要相应粒度的监督或可验证时序/结果信号；仅对整段样本使用一个配对 CE/InfoNCE，不能推出每个 token 的对应正确。源 token 数增加还会改变 attention 归一化和平均消息尺度（A3），所以长度相关的基线、有效 token 数和候选集大小必须单独报告。

**审查裁决。** 方案可行的部分是：统一连续 Z、独立长度/valid、target-query 读取、类型/时间/版本控制，以及显式路由隔离。不能由它自动成立的部分是：Z 的任务信息充分、跨模态实例对应可辨识、共享坐标语义一致、新增源不损害旧任务、注意力学会正确局部对应、检索 top1 或下游闭环改善。

因此实施前应增加四道数学/经验门禁：

1. **信息门**：绕过 reader，直接从各层 Z 预测目标属性/配对教师；若 held-out 信息不可读，先改 encoder/信息保留，而不是叠加 reader。
2. **联合门**：明确每个数据源属于 P 还是 U，记录配对/同步/结果依据和任务等价类；U 不做实例对齐宣称。
3. **路由门**：旧 query 默认不订阅新源；缺失/禁用源精确 mask，单独验证新增源对旧权重的稀释和旧输出变化。
4. **度量/泛化门**：在固定候选集、多正例规则和统一度量下报告 margin、top1/MRR/G=4、token 级对应与 held-out 结果；参考排序 margin 只作扰动界，不作语义真值。

这些条件不否定方案，但把它从“任意模态自动对齐架构”收窄为“**可扩展的条件读取接口；语义对齐由信息、联合监督、任务等价关系和度量共同决定**”。

<a id="sec-2.15.8"></a>
#### 2.15.8 新源不稀释旧通路：路由与零初始化 Adapter 建议（DEV，未实现）

**先核对当前变长事实。** 文本由 `ids != pad_id` 得到 `[B,L]` valid，内容位置由 `content_position_ids` 计算；self-attention 使用 key mask，SSM 在 pad 位令 \(a=1,b=0\)，pool/损失按 valid 排除。图像在当前预处理中统一 resize 到 `image_size`，token 数通常固定；JEPA 的 mask token 仍是 valid。SigLIP2 的 `spatial_shapes` 由同一个 \(gh,gw\) 扩展到 batch，并非每样本不同网格。`position_ids` 不是 packing 的 segment id，当前没有跨段 attention 隔离和 SSM 段首重置。因此现有能力是“**定长张量 + 逐样本有效位/文本变长**”，不是完整 ragged、多分辨率或 packing。`SampleAttentionPool` 只用于样本级读出/对比，完整 token Z 仍保留给 JEPA 和 decoder；`CrossModalReader` 整行无有效 source 时会把整个输出置零，而不是只清零消息并保留 query 残差。

**R0：默认路由白名单。** 每个 query 模态 \(q\) 有允许的源集合 \(\mathcal A_q\)，由配置和数据权限共同决定：

\[
\mathcal A_q\subseteq\mathcal M\cup\mathcal K_{\rm memory},\qquad
\widetilde v_{q,j}=v_j\cdot\mathbf 1[m_j\in\mathcal A_q]\cdot
\operatorname{admit}(p_q,k_j).
\]

新增模态 \(k\) 时，只把 \(k\) 加入显式授权的新 query，**不自动加入旧 \(\mathcal A_q\)**。对旧 query 严格保持旧 source 顺序、类型、位置、时间和版本；不能因为拼接实现把旧 token 的位置 id 或 packing 段改变。若旧 reader/core/EMA 同时冻结，且旧数据与随机性不受新分支影响，则旧前向与旧更新范围保持一致。当前 `update_scope.py` 按 query 归属 reader，新增参数必须显式登记；P 轨不能只冻结 encoder 而让共享 reader、预测器、归一化或 target EMA 被联合更新。

**R1：模态内归一化 + 模态级门控。** 对确需读取多个源模态的新 query，不建议先把所有 token 放进同一个 softmax。第 \(m\) 个模态独立聚合：

\[
r_{q,m}=\sum_{j\in\mathcal S_{q,m}}\alpha_{q,m,j}W_{V,m}z_j^m,
\qquad
\sum_j\alpha_{q,m,j}=1.
\]

再由有效性掩码和门控产生

\[
\gamma_{q,m}=\frac{\widetilde v_{q,m}\exp g_\theta(q,m,c)}
{\sum_n\widetilde v_{q,n}\exp g_\theta(q,n,c)},
\qquad
r_q=\sum_m\gamma_{q,m}W_{O,m}r_{q,m}.
\]

没有有效 token 的模态不进入分母，其消息为 0；全空时整个新消息为 0。这样其他模态的 token 数或指数质量 \(E\) 不会缩放本模态内部的 \(\alpha_{q,m,j}=e_j/Z_s\)：联合 softmax 的 \(e_j/(Z_s+E)\le e_j/Z_s\)（\(e_j\ge0,Z_s>0,E>0\)），而模态内权重保持不变。模态级 \(\gamma\) 仍会随可用模态变化，这是显式的跨模态选择，不是隐式 token 稀释。

若每个 \(\|r_{q,m}\|\le M\) 且 \(\gamma_m\ge0,\sum_m\gamma_m=1\)，则标量/向量凸组合满足 \(\|r_q\|\le M\)（向量证明可由三角不等式直接推广；Lean 已证标量绝对值版本）。实际 LayerNorm、输出投影和残差会改变这个界，不能把 \(M\) 直接当作整个 decoder 的 Lipschitz 常数。

**R2：旧 query 确需新增源时，使用独立残差 Adapter，而不是改写旧 qkv。** 冻结旧通路 \(F_q^{(0)}\)，在其后增加：

\[
F_q(z;\phi,\beta)=F_q^{(0)}(z)+g_\beta\,A_\phi(z,\mathcal S_k),
\qquad
g_\beta=\gamma_{\max}\tanh\beta.
\]

其中 \(A_\phi\) 是新模态专用 K/V + 低秩 O 的 set reader，使用自己的模态/时间/版本控制，不修改旧 `qkv/out`。\(\beta=0\) 时 \(g_\beta=0\)，所以即使 \(A_\phi\) 随机初始化，初始输出仍严格等于旧通路；同时 \(dg_\beta/d\beta|_0=\gamma_{\max}\ne0\)，门控标量可先获得梯度。不要把 \(A_\phi\) 的最后一层也零初始化后仍期望所有新参数在第一步学习：若 \(A_\phi=0\)，其内部参数在该点的梯度也为 0，只有门控/偏置等直接路径可学。可采用非零小尺度输出投影 + 零门控，或零输出投影 + 可学习输出偏置，并分别记录梯度。

\(g_\beta\) 建议限幅（例如 \(\gamma_{\max}\le1\)，具体值作为待验证配置而非数学最优），并监控 \(|g_\beta|\)、各模态 \(\gamma_{q,m}\)、源有效数、消息/旧输出 RMS 比和旧任务回归。门控只限制新残差尺度，**不保证语义正确、旧任务不退化或梯度不干扰共享 trunk**；若共享 core 仍训练，旧函数本来就会改变，必须另做冻结与联合微调对照。

**R3：不可用/缺失模态的协议。** 区分“该模态不存在”“存在但全 padding”“时间未到”“版本不允许”“检索 top-k 为空”。这些状态都使相应源无效，但统计原因必须分开。旧 query 默认不订阅即完全不受影响；新 query 可回退到仅旧模态或 query-only，但应保留 query 残差和 q_valid，而不是沿用旧 `CrossModalReader` 的整行置零。训练时按真实缺失分布做 modality dropout；不能在只有完整配对的数据上假定模型见过缺失模态。

**实施顺序与验收。** 先 R0（只加白名单和 mask，不加参数），再 R1（新 query 的多源 reader），最后 R2（旧 query 的可选零门控扩展）。每一步都做：

1. 旧 query 不订阅新源时，相同输入/关闭随机分支下与旧输出逐元素一致；
2. 新源任意打乱/填 pad/换内容但被 mask 时，旧消息不变；
3. 单模态有效时，模态内权重和为 1，门控退化为该模态；
4. 空源无 NaN，q_valid 与损失分母一致；
5. B=1/g=1 前反向、optimizer 跳过冻结参数、EMA/weight decay 不更新旧权重；B=1/g=4 累积、保存/恢复和 resume 后门控/白名单版本一致；
6. 旧任务 held-out 不退化、新模态下游有收益，再允许联合微调。DDP 下不能用 backward 后的逐 rank 梯度清零冒充归约前冻结；需要 `requires_grad=False` 或经验证的归约前 mask。

<a id="sec-2.15.9"></a>
#### 2.15.9 自适应变长槽位投影：保留 token、可变有效槽位与覆盖回退（DEV，未实现）

用户选择优先探索自适应槽位，而不是固定 M 个全局 query。这里的“自适应”首先指**每个样本的有效槽位数可变**；第一版仍使用 `[B,Mmax,d] + slot_valid` 的稠密张量，避免动态 shape、ragged kernel 和编译图断裂。完整 token Z 不删除，槽位是额外的事件/语义读出和候选记忆，不是 JEPA/decoder 的唯一瓶颈。

**P1：模态内 token→槽位。** 对模态 \(m\) 的 \(L_m\) 个有效 token \(z_j\)，设置最多 \(M_{\max}\) 个可学习内容 query \(u_r\)（或由 pooled context 条件化的 query）：

\[
s_{r,j}=\frac{(u_r+q_{\rm ctx})^\top W_Q^\top W_Kz_j}{\sqrt{d_h}}
+b_{\rm type}(m)+b_{\rm time}(t_j),
\]

\[
\alpha_{r,j}=\frac{v_j e^{s_{r,j}}}{\sum_\ell v_\ell e^{s_{r,\ell}}},
\qquad
c_r=W_O\sum_j\alpha_{r,j}W_Vz_j.
\]

这与现有 attention pooling 的区别是：有 \(M_{\max}\) 个 query，而不是 1 个；每个槽位保留自己的内容、类型、时间覆盖和使用统计。对 token 集合置换，\(\alpha\) 与 \(c_r\) 等变/不变关系由 query 编号固定：同时置换 source 不改变每个 \(c_r\)，但置换槽位编号会同步置换输出。不同长度不需要补成相同 \(L_m\)，mask 后分母只含有效 token。

**P2：槽位数如何自适应。** 建议把“候选槽位生成”和“离散保留”分开：

1. 总是计算 \(M_{\max}\) 个候选槽位，训练时用软使用度，推理时再 top-k/阈值保留；
2. 槽位 \(r\) 对源 token 的总质量/最大注意力为 \(a_{b,r}\)，或用最近分配距离、重构残差和重复度形成使用度 \(u_{b,r}\)；
3. 按 \(u_{b,r}\) 排序，保留满足阈值的前 \(K_b\le K_{\max}\) 个，且 \(K_b\le M_{\max}\)；`slot_valid` 标记保留项，其余槽位在读取、对比和损失中排除；
4. 离散 top-k/阈值不进入梯度路径：反向使用 soft 权重、straight-through 或直接对候选 query 的连续损失训练，并明确所选索引不可微。不能声称阈值选择本身有梯度；训练后期应按采样的 \(K_b\) 或模拟阈值做 slot dropout/mask 微调，避免“训练始终使用全部候选、推理突然硬裁剪”的 train–inference mismatch；
5. 为避免所有槽位坍缩到同一区域，训练时加入槽位使用熵/覆盖或重构目标，但权重默认 0，只有小 batch 可定义时才启用。跨样本“槽位使用率”在 B=1 时不可估计，应使用逐样本的源覆盖率、注意力熵或跨 optimizer step 的 EMA，并在 resume 时恢复；不能把 batch 内槽位方差当作必需反塌缩信号。

**P3：用覆盖/重构误差决定是否回退，而不是只凭门控。** 对需要保留原 token 信息的任务，可从槽位重建/读取原 Z：

\[
\widehat z_j=\sum_{r\in\mathcal K_b}\beta_{j,r}W_Rc_r.
\]

其中 \(\beta_{j,r}\) 是目标 token \(j\) 对已保留槽位的归一化读取权重，\(\bar z_b=\sum_jv_jz_j/\sum_jv_j\) 为逐样本 masked mean。定义

\[
\mathcal E_b=\frac{\sum_jv_j\|\widehat z_j-z_j\|^2}
{\sum_jv_j\|z_j-\bar z_b\|^2+\epsilon}.
\]

当 \(K_b\le K_{\max}\) 且 \(\mathcal E_b\le\varepsilon_{\rm cover}\) 时接受该槽位集合；达到 \(K_{\max}\) 仍超过阈值时标记 `capacity_cap`，对该样本回退到完整 token reader 或增大 \(M_{\max}\)，而不是静默丢弃。该阈值是**当前 Z 的重构覆盖判据**，不是语义正确性证明：重构得好只说明 Z 信息可由槽位保留，不说明 Z 本身包含正确跨模态信息。

还需区分“覆盖 Z”与“覆盖任务”。若下游目标只有 \(Y\)，平方损失的最优读出是 \(\mathbb E[Y\mid Z]\)，槽位 \(C\) 只需保留该条件预测即可，不必重建所有 token。因此应同时报告：

- **重构覆盖**：原 token/细节信息是否保留，适合记忆与通用 Z 接入；
- **任务充分性**：从 \(C\) 预测 \(Y\) 的 held-out 风险是否接近从完整 \(Z\) 预测；若 \(Y\) 是配对身份，则用同一候选集的检索/条件预测指标，而不是只看 MSE。

重构误差高但任务指标不变，可能只是丢弃了无关细节；重构误差低但跨模态检索差，说明信息虽在 Z 中却未被配对目标组织成可用度量。

若使用覆盖项，\(\bar z_b\) 必须是逐样本 masked mean，空集和分母过小时按无效处理；B=1 可以计算，但 \(n=1\) 或分母接近 0 时比值没有可靠意义，应只记录绝对误差/无效标志，不能伪造归一化覆盖信号。

**P4：槽位如何形成跨模态对齐。** 槽位只提供可学习的信息瓶颈和候选对应地址。对同一事件 \(e\)，模态 m 产生 \(\{c_{b,r}^m\}\) 及时间/类型/覆盖控制。P 轨可用的监督包括：

- 事件级：配对事件的 pooled slot 集合做对称的多正例对比/蒸馏；
- 槽位级：只有存在区域—短语、帧—事件或同步结果标注时，才定义槽位—目标正例；
- 预测级：目标 query 从源槽位读取并预测目标 Z/token/动作结果；
- 时序级：用真实时间戳和动作—结果窗口约束槽位对应的事件区间。

若只有样本级配对，损失可以训练事件检索和条件预测，但**不能识别每个槽位对应哪个局部对象**；槽位可能学成时间片段、对象、背景或多个语义的混合。多对多事件必须使用任务等价类 \(\mathcal P(e)\) 的多正例损失，不能把同事件其他窗口/描述一律当负例。U 轨的槽位只能做模态内压缩、时序预测和记忆，不能宣称跨模态语义对应。

**P5：长度、容量、置换与小 batch 的数学边界。** 对固定 \(M_{\max}\)，槽位 cross-attention 的主成本为 \(O(L_mM_{\max}d)\)，远小于把所有模态 token 两两拼接后的 \(O((\sum_mL_m)^2d)\)（若不做额外自注意力）；但候选槽位生成后若再做槽位自注意力，仍有 \(O(M_{\max}^2d)\)。显存还取决于是否保存 \(L_m\times M_{\max}\) 注意力矩阵，SDPA 可避免显式物化。总读取成本仍随源 token 总数增长，与 K 并非无关。

槽位数量上界为 \(M_{\max}\)，激活数满足 \(K_b\le M_{\max}\)；被 mask 的槽位值不参与 softmax，非空时读取权重和为 1（Lean `slot_message_convex`、`active_slot_count_le_cap`）。但有限 \(K_b\) 的槽位集合不是原序列的单射：多个 token 可被同一注意力混合，重复/对称内容也可能不可区分。故必须保留完整 token 通路和覆盖回退，不能把“槽位数自适应”夸大为无损压缩。

B=1/g=1 下，每个样本可独立生成槽位、计算覆盖和读取，不依赖跨样本负例；若使用跨样本对比，仍需队列/累积并处理假负例。不同 \(L_m\) 在同一 batch 内仍需 pad 到该 batch 最大长度或预设上限；只有真正 ragged/packing 才能进一步减少 padding，但那需要 segment mask、段首 SSM reset、逐段位置和 loss 分母，不能由 `slot_valid` 自动解决。

**P6：建议的最小实验顺序。** 先不做跨模态检索，只验证“自适应槽位能否保留 Z 中已有信息”：

1. 固定 checkpoint 和 Z，训练 slot projector + 轻量 decoder 重建/预测原 token，比较 masked mean、固定 M 槽位和自适应 K；
2. 在相同 \(M_{\max}\) 下报告 K 分布、覆盖率、`capacity_cap`、原 token 重建误差和 held-out 事件检索；
3. 冻结 encoder，只训练槽位与 reader，再做 P 轨配对事件/结果目标；U 轨不加入跨模态实例损失；
4. 最后才把槽位接入 JEPA/decoder 并进行 B=1/g=4 短程训练。若固定集都不能重建/预测，先增大信息容量或修 encoder；若固定集可拟合而 held-out 失败，是泛化/数据问题，不能靠继续增加槽位或扫描阈值掩盖。

**Lean 证据边界。** `UniversalZCore.lean` 新增 `joint_weight_le_within_modality_weight`、`gatedModalityMessage_abs_le`、`tanhGate_zero`、`tanhGate_hasDerivAt_zero`、`tanhGate_deriv_zero`、`zero_gate_residual_eq`、`zero_gate_residual_hasDerivAt/deriv_nonzero`、`slot_message_convex` 和 `active_slot_count_le_cap`，已通过单文件编译。它们不证明门控网络会学到有用路由、上游损失梯度非零、离散选择可微、覆盖率阈值最优、槽位无语义坍缩、重构无损或跨模态对齐/泛化。

<a id="sec-2.2.43"></a>
#### 2.2.43 低预算概念袋校准的有限代数边界（实验编号待 reservation；DEV，尚未实现/训练）

> **状态（2026-12-12）：仅数学推导与 Lean 核心命题通过；没有生产代码、配置字段或实验。** 本节服务于“小概念集 + 低秩头 + 频率权重 + 极小 ramp 权重”的低预算候选。它**不**证明该配方会带来语义收益，也不允许据此直接修改训练默认值。C209 的正确结论是“没有可测泛化收益”，不是“已证明跨测试集退化”；旧稿中 0.155/0.094 等恶化数字已由 §2.2.41 第 7 条撤回，不得作为本节动机。

**1. 问题与非目标。** C209 的全 token-id 袋目标在 100 步内把训练 BCE 降低，但独立 test 概念 MAP 相对 control 仅 +0.0020（w=1）/+0.0005（w=0.05），未达预注册提升门。一个尚未检验的假设是：全词表、等权、密集高容量头使早期梯度被高频/缺词坐标主导，换成小概念集、正的坐标权重 \(w_v\) 与低秩头可能改善早期优化。本节只形式化三件与该假设直接相关的标量事实：**软标签损失、加权不改变零梯度集、缺词持续给正梯度**；另外记录袋目标的**边际驻点**，防止把它误当反塌缩机制。它不处理低秩矩阵的表达力、池化、共享 core 的 Jacobian、数据词表构造或泛化。

**2. 定义。** 对概念 \(v\) 与样本 \(b\)，目标 \(y_{bv}\in[0,1]\)（硬多热或经批准的软标签），logit \(x_{bv}\in\mathbb R\)，坐标权重 \(w_v\ge0\)。令

\[
\operatorname{softplus}(x)=\log(1+e^x),\qquad
\sigma(x)=\frac1{1+e^{-x}},\qquad
\ell(y,x)=\operatorname{softplus}(x)-yx .
\]

总损失是有限样本/概念上的非负加权和；具体分母（按概念、按有效行或两者）由实现固定，**分母只改变整体尺度，不改变下面逐坐标的零梯度条件**。空内容行仍按 §2.2.41 跳过，不得伪造全零目标。

**3. 命题 M1（软标签非负与导数）。** 若 \(0\le y\le1\)，则 \(\ell(y,x)\ge0\)，且 \(\partial_x\ell(y,x)=\sigma(x)-y\)。非负性由凸组合恒等式

\[
\ell(y,x)=y\bigl(\operatorname{softplus}(x)-x\bigr)+(1-y)\operatorname{softplus}(x)
\]

与两项均非负得到；\(\operatorname{softplus}(x)-x=\log(1+e^{-x})\ge0\)。对应 Lean：`softBce_nonneg`、`hasDerivAt_softBce`、`softBce_zero_label`、`softBce_one_label`。这是逐坐标结论，不保证有限精度 fp32 求和不出现微小负值，也不保证 \(y\notin[0,1]\) 时仍非负。

**4. 命题 M6（正权重不改变最优条件）。** 若 \(w>0\)，则

\[
w(\sigma(x)-y)=0\iff \sigma(x)=y .
\]

因此频率/IDF 权重只改变**梯度尺度、收敛速度和有限步内的相对注意力**，不改变逐坐标驻点，也不把“高频主导的最优解”变成另一个最优解。若希望改变最优目标，必须改变标签 \(y\)、采样分布、归一化分母、约束或函数类，而不能只乘正权重。对应 Lean：`weighted_derivative_zero_iff`、`weighted_bce_derivative_zero_iff`、`hasDerivAt_weighted_softBce`、`weighted_softBce_nonneg`（后者允许 \(w=0\)）。

**5. 命题 M2（边际驻点；袋目标不是反塌缩）。** 对 \(0<p<1\)，定义 \(\operatorname{logit}(p)=\log(p/(1-p))\)，则 \(\sigma(\operatorname{logit}(p))=p\)。若所有样本的 pooled 读出相同、头权重为 0、偏置取 \(b_v=\operatorname{logit}(\bar y_v)\)，则第 \(v\) 个坐标对 logit 的导数为 \(\sigma(b_v)-\bar y_v=0\)。对应 Lean：`sigmoid_logit`、`marginal_logit_stationary`、`constant_readout_stationary`。

边界：这是**存在一个常数/边际驻点**，不是“训练必收敛到它”，也不是“任意常数 pooled Z 都是驻点”（偏置必须匹配边际率；\(p=0\) 或 \(1\) 时有限 logit 不存在）。它足以否定“袋目标本身排除常数读出/可充当反塌缩项”的说法；反塌缩仍须依靠 JEPA、谱/能量/escape 等独立机制与逐模态健康证据。

**6. 命题 M4（缺词不是零梯度）。** 对 \(y=0\)，任意有限 \(x\) 都有 \(\partial_x\ell(0,x)=\sigma(x)>0\)；若 \(w>0\)，加权导数也严格为正；非空有限坐标列表的 sigmoid 和严格为正。对应 Lean：`absent_label_deriv_pos`、`weighted_absent_label_deriv_pos`、`sigmoid_list_sum_pos_of_nonempty`（以及 `sigmoid_list_sum_nonneg`）。

含义与边界：小概念集把“该样本未出现的概念”标为 0 时，这些坐标会持续把 logit 向负方向推；词表越小、缺词比例越高，负坐标数量相对越多。这是**覆盖/先验偏移的代数来源**，不是对具体数据集偏移量的估计，也不证明它必然导致 C209 的任何训练轨迹。实现上若用最小 document-frequency 过滤或 IDF 权重，仍须报告每个概念的正/负样本数；过滤只改变词表与样本分布，不能把合法负标签变成“未知”。若标签语义是“未标注”而不是“确认不存在”，则不能直接当 \(y=0\)，需要 mask/未知标签协议（本节约束不覆盖该扩展）。

**7. 命题 M3（共享头权重坐标梯度与两模态/样本求和）。** 固定一个输出概念 \(v\)，令 pooled 向量为 \(p\in\mathbb R^d\)、偏置为 \(b\)、权重为 \(w\in\mathbb R^d\)，logit 为 \(u=\sum_j w_jp_j+b\)。对任意坐标 \(j\)，把 \(w_j\) 单独视为变量，有

\[
\frac{\partial \ell(y,u)}{\partial w_j}=(\sigma(u)-y)p_j .
\]

图像、文本与有限样本集共享同一个 \(w_j\) 时，导数分别相加：

\[
\frac{\partial L}{\partial w_j}
=\sum_{k\in B_I}(\sigma(u_k^I)-y_k)p_{k,j}^I
+\sum_{k\in B_T}(\sigma(u_k^T)-y_k)p_{k,j}^T
\]

（具体均值分母只缩放该和）。对应 Lean：`weightLogit`、`weightLogit_update`、`hasDerivAt_weightLogit_update`、`hasDerivAt_bce_weight_coord`、`shared_head_two_modalities_weight_coord_deriv`、`shared_head_batch_weight_coord_deriv`。证明采用 `Function.update` 逐坐标扰动，因此是外积 \((\sigma(u)-y)p^\top\) 的第 \(j\) 个权重分量，不是完整矩阵微积分形式化。

**边界：** M3 只给出**权重坐标**的一阶导分解；它不证明两模态梯度方向冲突、不证明共享头更新有益，也不给出 \(\partial L/\partial p\)。后者对坐标 \(j\) 为 \((\sigma(u)-y)w_j\)，还会经过 pool 与编码器 Jacobian；低秩 \(W=UV^\top\) 时对 \(U,V\) 的梯度是另一层链式法则，本节未形式化。共享权重“相加”不等于优化目标一致，更不等于收敛。

**8. 命题 M5（接口停止梯度 ⟹ 内容变量零梯度；但“冻结参数”本身不够）。** 设接口读出为 \(I(z)\)，袋损失为 \(L(I(z))\)，\(z\) 是内容激活（pooled 或 token）。若在当前点 \(z_0\) 有 \(D I(z_0)=0\)，且 \(L\) 在 \(I(z_0)\) 可微，则链式法则给出

\[
D(L\circ I)(z_0)=L'(I(z_0))\circ 0=0 .
\]

若 \(I(z)=i_0\) 对所有 \(z\) 成立，则不需要 \(L\) 可微，复合函数本身就是常数。对应 Lean：`content_grad_zero_of_interface_fderiv_zero`（局部零 Fréchet 导数）与 `stopgrad_content_zero`（全局常量接口）。另有 `non_detached_content_deriv_witness`：不切断依赖时，恒等读出与 \(z=0,y=0\) 的导数为 \(\sigma(0)=1/2\ne0\)，说明零内容梯度确实来自停止梯度前提，而不是 BCE 对 z 天然无梯度。

**关键实现边界：** “冻结 trunk 参数”只表示 \(\partial\theta_{\rm trunk}=0\)，**不表示** \(\partial z\) 为零；只要 \(z\) 仍带 autograd 历史，损失仍会计算到内容激活并继续向编码器参数回传（即使这些参数 `requires_grad=False`，对上游输入/其他可训练模块的路径仍可能存在）。因此档 B 必须在袋分支显式 `detach` 内容 pooled 特征，或在 `no_grad` 下计算/使用独立冻结特征；并应通过“袋损失对内容张量的 grad 为 None/0”和“control 与候选的 content Z 逐位相同”两项回归验证。M5 的定理以前提 \(DI=0\) 为条件，**不验证** PyTorch `detach`/`no_grad`/特征缓存是否接对，也不证明优化器不会更新共享参数之外的状态（如 M̄ observe、EMA）。

**9. 小 batch、梯度与代价边界。** 上述命题全部是逐坐标/有限列表恒等式，\(B=1,g=1\) 仍成立；不需要负样本、队列或跨 batch 统计。梯度累积与多模态求和只改变线性组合的系数，不改变零梯度条件的适用前提。低秩参数化 \(W=UV^\top\) 时，M1/M6 的结论适用于**头输出 logit**，M3 适用于**直接权重坐标**；对 \(U,V\) 与 pooled Z 的参数梯度还需矩阵链式法则与编码器 Jacobian，本节**未形式化**“共享 core 不会被损害”“梯度不冲突”或“低秩不丢失可学方向”。频率统计若来自 train-only document frequency，必须随 checkpoint/数据版本记录；它不是跨 step EMA，不需要 M̄ 恢复，但更换词表或 df 统计等于改变目标分布，不能静默加载旧头。

**10. GPU 与三档代价（仅估算，未实现）。** \(d=256\)、\(|V_c|=1024\) 时密集头约 0.263M 参数；秩 \(r=16\) 的两因子约 \(r(d+|V_c|)\approx20.5\)k。每 microbatch 的 logits/BCE 激活为 \(B|V_c|\)，显著小于 C209 的约 256k 全词表；可复用 `F.linear` 与 fused `binary_cross_entropy_with_logits`，并在 autocast 下强制 fp32。CPU tiny/small 用小词表验证目标过滤、空行、加权与梯度即可；0.3B–7B 的实际吞吐/显存仍需实测，不把参数量估算当成加速结论。

**11. 验证计划与停止条件。** 若进入实现，先补 CPU 回归：软标签端点、\(w=0\) 精确零、\(w>0\) 零梯度等价、全缺词行不被误跳过（行是否有效由内容集合决定，不由目标正负决定）、**袋分支 detach 后内容张量无梯度而头权重梯度非零**、B=1/g=4 更新与保存恢复。远程只允许一次预注册、单 control + 单候选的 100 步 B=1/g=4 短跑；决策用 val，独立 test 只最终读一次，并沿用本地多模态读出方案 §10 的健康刹车线。若 val 概念/健康指标越线、test 无达到门槛的增益，或实现需要扩大 batch/扫描权重才能继续，即停止该低预算线。**在 Lean 已通过的现在，仍不自动授权生产代码**：还需确认实验编号、预注册门槛与当前 worktree 无冲突改动。

<a id="math-L2702b"></a>
<a id="sec-2.2.44"></a>
#### 2.2.44 外部验证器与伪配对闭环：正例/负例/绝对锚的有限代数边界（DEV）

> **状态（2026-12-12）：数学边界与两条有限 Lean 命题通过；配套 eval-only 审计见 [验证器混淆矩阵报告](../experiments/2026-12-12_validator-confusion/README.md)。没有生产代码、配置字段或训练实验。** 本节回答一个具体问题：能否用“生成/教师/检索产生的配对”作为正例，让模型自动找到 $Z$ 中的对应关系。结论是：**正例只降类内自由度，不排除塌缩；负例才排除塌缩；坐标只能由绝对锚固定。** 三者不可互相替代。

**1. 对象。** 设样本集 $\mathcal S$，嵌入 $e:\mathcal S\to\mathcal Z=\mathbb R^d$，正例关系 $P\subseteq\mathcal S\times\mathcal S$，负例 $N\subseteq\mathcal S\times\mathcal S$，间隔 $m>0$。定义

$$
\mathcal L_{\text{pos}}(e)=\sum_{(i,j)\in P}\lVert e_i-e_j\rVert,\qquad
\mathcal L_{\text{neg}}(e)=\sum_{(i,j)\in N}\max\bigl(0,\;m-\lVert e_i-e_j\rVert\bigr). \tag{VP-1}
$$

自产配对闭环（生成物重编码、教师 top-1 伪标签、同图多 caption）都落在 $\mathcal L_{\text{pos}}$ 这一族；随机/难负例、真实不匹配对落在 $\mathcal L_{\text{neg}}$。

**2. 命题 V1（正例零集包含塌缩）。** 对任意常数 $c\in\mathcal Z$，取 $e_i\equiv c$，则 $\mathcal L_{\text{pos}}(e)=0$；且 $\mathcal L_{\text{pos}}\ge0$。因此**只含正例的目标不能排除常数嵌入**，也不能区分“真实对应”与“全部样本塌缩到一点”。对应 Lean：`positive_only_const_zero`、`positive_only_nonneg`。

**3. 命题 V2（负例排除塌缩）。** 若 $N\neq\varnothing$ 且 $m>0$，常数嵌入给出 $\mathcal L_{\text{neg}}(e)=|N|\,m>0$。因此非空负例集使塌缩点**不是**负例 hinge 的最小点；但要得到 $\mathcal L_{\text{neg}}=0$，还需存在把全部负例对推到 $\lVert e_i-e_j\rVert\ge m$ 的非塌缩嵌入——这要求 $d$ 与样本数允许，B=1 小 batch 下仍须单独核验。对应 Lean：`negative_hinge_const_pos`。

**4. 命题 V3（正例的规范自由度）。** 若 $e$ 满足全部正例对距离为 0，则对任意 $\pi:\mathcal Z\to\mathcal Z$，$e'=\pi\circ e$ 也满足；$\mathcal L_{\text{pos}}$ 的值不变（每项仍为 0）。因此正例约束把 $|\mathcal S|$ 个点压到 $K$ 个等价类代表点，但**不固定这些点在 $\mathcal Z$ 中的位置**；要定坐标必须有绝对锚（教师输出、真实观测或显式坐标监督）。对应 Lean：`positive_zero_set_equivariant`（逐项恒等，不涉及度量）。

**5. 三类信号的职责（不可替代）。**

| 信号 | 固定什么 | 单独能否排除塌缩 | 单独能否定坐标 | 当前可用性 |
|---|---|---|---|---|
| 正例 $\mathcal L_{\text{pos}}$ | 类内等价，$|\mathcal S|\to K$ | 否（V1） | 否（V3） | 同图多 caption、生成+验证 |
| 负例 $\mathcal L_{\text{neg}}$ | 类间分离与间隔 | 是（V2） | 否 | 随机负例弱；难负例见 §2.2.37 |
| 绝对锚 | 代表点坐标 | 是（构造性） | 是 | teacher bank；但有噪声 |

**6. eval-only 证据（不训练）。** 在 C207 的 Flickr val 1014 图 × 5 caption 上，真值取同 `image_row` 分组；主窗口为后 502 张新图，候选 5070 条：

| 验证器 | i2t top1 | t2i top1 | 双向一致 precision | prec≥0.9 覆盖 | 多正例上界 |
|---|---:|---:|---:|---:|---:|
| SigLIP2 native | 7.17% | 1.44% | 29.0% | 0.60% | 7.77% |
| 去 fit 均值 | **11.55%** | 4.04% | 21.4% | 0.20% | **14.74%** |
| p0h bank | 6.37% | 3.00% | 8.8% | 0% | 9.56% |
| 学生 content Z | 0% | 0.08% | 0% | 0% | 0.20% |

三点结论：(a) 最好的验证器要求 90% 伪标签精度时只能覆盖 0.2% 的 query；(b) 双向一致性只有约 1.8 倍弱筛选，bank 的高 margin 段 precision 反为 0，与 C212 一致；(c) 把同图 caption 取均值模拟“文本侧完全不变”，teacher 只从 11.55% 升到 14.74%（+3.2pp），学生从 0% 升到 0.2%——**同图多 caption 正例不足以建立跨模态对应**。

**7. 生成的位置。** 设生成器 $D\circ\Phi$、编码器 $E$。若用生成物构造正例，则约束为 $V\bigl(x,D(\Phi(E(x),\xi))\bigr)=1$。它对 $E$ 是间接的：$D\circ\Phi$ 能保留 $z$ 语义时约束自动满足；不能时梯度主要训练 $D\circ\Phi$。因此**生成在带验证器的闭环里只应作提议分布**（扩大候选池、挖掘难例），不能作评价器；评价器必须与 $\theta$ 在参数、输入端和坐标系三方面独立。自产闭环等价于 $T=E\circ D\circ\Phi$ 的不动点方程，其零集含常数解，与 V1 同构。

**8. 边界与未形式化部分。** V1–V3 是有限集合上的代数恒等式，对任意 $d$、任意 $B$、$g=1$ 成立；**未形式化**：验证器噪声下的泛化界、hinge 可行解的存在性条件、$\bar M$/谱项与负例的组合、低秩头表达力，以及“验证器不可用”对更强教师/跨域/人工验证器是否成立。第 6 条只覆盖 SigLIP2、p0h bank、Flickr30k val 与单一 checkpoint，不得外推为“所有外部验证器无效”。本节也**不**否定：教师作负例挖掘、软排序蒸馏、真实配对、时序或机器人硬反馈。

**9. 验证计划与停止条件。** 任何后续验证器方案先过三项检查：验证器与 student 的参数/输入/坐标独立；正例目标必须配独立反塌缩或非空负例；必须同时报告伪标签 precision、coverage 与 held-out 真实配对 top1，不能只报训练损失。若验证器在目标精度下 coverage 低于 5%，或负例/锚无法提供可迁移的 held-out 提升，即停止该线，不再扫阈值或权重。时序与硬反馈形态另立条目，不借用本节结论。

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
### 2.12.7 候选：厚模态接口与统一 Z 上的共享关系核心

> **状态（2026-12-05）**：连接形态已部分落入模型代码：`share_trunk=true` 时共享 core 位于 Z 头之后、宽度为 \(d\)，不再是 Z 前的 hidden 主干；单一 JEPA predictor、target-query reader 与逐 token PSCO/Flow 条件也已出现。训练损失也已完成基础接线，有效 token 统计已取代旧 align/pooled 主路径；本次独立实测仅覆盖 tiny/CPU 单样本前反向。token/集合对齐、完整 checkpoint/DDP/GPU 验收与训练收益仍未完成，因此本节仍是迁移与验证方案，不是“W3b/W4 全部完成”的声明，也不构成“新模态只需训练接口即可对齐”或“删除池化不影响训练”的保证。

**1. 结构定义与两个不同的共享计算位置。** 候选把连接方式改为：加厚的模态编码器 \(E_m^{\mathrm{thick}}\) 先产生 \(L_m\times d\) 的连续 token，再送入共享关系核心 \(G_\theta\)；\(v_m,p_m\) 分别是有效位置与位置 / 方向条件。核心输出仍是同维连续 token，并供解码器、JEPA 预测器、PSI 和跨模态查询按任务需要读取。这里的先后只描述网络连接与计算图，不把编码器输出和关系核心输出定义成不同种类或不同对齐程度的 Z，也不预设“私有 / 共同”“未对齐 / 已对齐”的分界；这些潜在结构应由数据、训练目标和实际表现回答。

必须区分：

- **统一 d 维 Z 上、样本级池化前的 token 级共享计算**：保留 \(L_m\)，可承载 JEPA、重建、cross-attention 和 PSCO，是本候选讨论的共享核心位置；
- **pooled / readout \([B,d]\) 之后**：长度和位置已被聚合，只适合全局对齐、样本统计和条件向量，不能替代 token 级关系主干。

**2. 可能的收益与不可由此推出的结论。** 若不同模态在进入 \(G_\theta\) 前已被映射到可比较的连续几何，共享核心可复用更多关系计算；新模态理想情况下只需训练自己的 \(E_m^{\mathrm{thick}}\)、位置 / valid 协议和必要输出端，再冻结 \(G_\theta\) 做受限接入。这可能降低新模态的训练需求与共享参数扰动。

但“前端加厚”也可能把模态私有计算从共享主干移到 \(K\) 份接口，增加总参数、显存和新模态训练量。共享更深或更晚都不单调更优；§2.12.4 的“私有残差混入共享通道会损害跨模态预测”反例仍成立。若公共因子 \(Y\) 不可辨识，冻结 \(G_\theta\) 可能无法容纳新模态，强制少量训练反而造成负迁移。

**3. 实施前必须固定的接口契约。**

1. 当前 `core` 已直接使用 \(d\)，模态前端在 `hidden_dim` 计算后经 `head` 投影到 \(d\)，不再需要额外的 \(d\to d_h\) 才能进入共享 core。仍需核对 `heads` 同时整除 `hidden_dim` 与 \(d\) 的配置约束、各 preset 的实际层数/参数量和三档成本。
2. 位置编码当前在模态前端加入，core 不再另加位置表；共享核心不能把图像二维网格、文本内容序号和未来时间轴强行视为同一种位置语义。若后续把位置注入移到 core 或两层重复注入，需重新做 pad/长度与 checkpoint 验证。
3. key/value mask、SSM pad skip、packing 边界和全 pad 零 / 不可用约定必须贯穿编码、关系计算及所有下游分支。
4. EMA 目标核心是否与在线核心共享结构、目标张量在哪个计算位置取得、stop-gradient 位于何处，必须与 JEPA 目标定义一起确定。
5. \(\bar M\) 的 align / token / psi 等统计究竟观察哪个计算位置的张量，或是否观察预测 / 解码后的表示，需要逐项重新映射；同一空间名称不代表同一分布。旧 pooled / h 统计只在对应路径仍存在时保留，删除后不能继续把有效 token 数写成原样本数。
6. 精确自重建、跨模态重建、JEPA、PSI、Flow / score 与读出的取数位置不能在未声明的情况下改变，也不能把 pooled 输入机械替换为 token 输入而不改变损失形状，否则损失口径和 checkpoint 行为都会变化。
7. 新格式 checkpoint 的参数命名、共享核心去重、旧权重白名单迁移与优化器状态需单独设计；不承诺旧架构逐字恢复。
8. **共同空间的对齐目标与实际取数位置必须显式定义**：当前软对齐主要约束 pooled 全局表示，DINOv3 另有 dense Gram；目标架构希望共享 JEPA、PSCO、跨模态读取和 Z 轨迹在可比较的连续几何中展开，但“全局向量对齐”不能自动推出逐 token 对齐，也不能假定到达某一模块后就自然形成共同空间。需明确对齐损失作用于哪个计算位置、是否使用额外投影 / 归一化，以及各任务实际读取哪个张量；这些只是目标与计算图定义，不是对 Z 的阶段分类。对齐程度随数据量、配对质量、训练进度和目标变化，不能预先划定明确分界；在这些事实固定前，不得把目标描述为当前实现。
9. **目标架构拟默认不设置 Z 轨迹后的样本级池化**：mean / attention pool 不再是对齐、PSCO、Flow、锚点或解码的必经步骤。这是待实施的去池化方向，不是当前源码现状；若未来恢复，必须作为独立可关闭的 readout 对照，而非隐式默认模块。

**4. 验证顺序。** 先在固定数据与参数 / 算力预算下比较当前 Z 投影前共享与统一 d 维 Z 上的 token 级共享，而不是只比较参数量：

- 数学上说明 \(E_m^{\mathrm{thick}}\) 与 \(G_\theta\) 的信息分工、私有残差保留位置、冻结接入的可辨识条件和小 batch 统计边界；核心新命题通过 Lean。
- 评估三档下每个模态新增的参数、激活与显存，以及 \(G_\theta\) 在变长 \(L_m\) 上的 FLOPs；优先 SDPA / 关联扫描 / 梯度检查点。
- 至少验证 \(B=1,g=4\)，并对严格 \(g=1\)、全 pad、空目标、DDP 和新格式 resume 做必要回归。
- 新模态接入实验比较“冻结 \(G_\theta\) 只训接口”“接口 + 轻量 adapter”“联合微调”三种路径，报告已有模态遗忘、目标域效果、所需样本 / 步数和共享核心梯度冲突。
- 只有在数据、配对 / 时间 / 任务反馈足以锚定新模态，且已有能力不发生不可接受退化时，才把该候选转为默认架构；否则保留为 DEV 或按证据回退。

<a id="sec-2.12.7-p0"></a>
**4b. M3/MJEPA 改进计划的 P0 方向梯度审计（2026-12-08，只读；GELU 同时编号 C72）。** 针对 M3-JEPA 的方向 AGD 与共享/私有专家设想，C66-GELU 见 [C72](dev.md#sec-2.2.16-c72)；本段补充 C66-LIF 的 4 个相同 B=1 eval microbatch 复验与 mask 核对。两臂分别对 `cp_i/cp_t/rec_i/rec_t` 求完整参数梯度。I2T=文本 target from image source（`cp_t` + 文本 CE），T2I=图像 target from text source（`cp_i` + 图像 MSE）；按 `cross_mask_weight=1`、`cross_weight=0.5` 和实际 PAC gate 合成，四项与真实 `parts` 对账。预注册分流为 ≥3/4 shared-core 窗口负余弦或 ≥10×/≤0.1× 范数比才优先 AGD。两臂均未达到：GELU/LIF 负余弦为 2/4、1/4，范数失衡为 0/4、1/4，shared-core 方向余弦均值约 +0.014/+0.019。故不启动方向 AGD 或 MoE；这不排除训练早期或更多窗口存在冲突。

更具体的信号是 **I2T 内部 `cp_t` 与文本 CE 的后期弱负余弦**：GELU/LIF 的文本 head 均值约 −0.19/−0.21、shared core 约 −0.10/−0.15，但窗口 0/1 有正有负、窗口 2/3 才较稳定。文本 CE 全参数梯度范数约 5.2–6.0，显著大于其他分量，却不能由此推断 Adam 实际更新被支配。该证据支持先做 P1 的目标/尺度审计，而不是直接降权或 AGD。

**MJEPA 映射边界：** 当前同模态 `jepa_i/t` 在全部有效位置计算 cosine；cross-pred 另用独立 cm mask，也在全部 cm-valid 位置计算 cosine；文本 cross-CE 使用第一份主文本 mask 的 replaced/content 位置，图像 cross-recon 是像素 MSE。step100 主 mask ratio=0.5、cm ratio≈0.8。因此 J1 只把 cross-pred 改为其自身 cm-mask 位置 L1 是较小变量；J2 若称“统一 masked prediction”，还必须明确是否共用同一 context/target mask、目标集合与 mask-token/位置接口。仅统一 L1 形式而保留独立 mask，只能称“统一 masked latent 损失形式”，不能宣称复现 MJEPA。任何后续实现仍需先完成 masked L1 集合/空集/梯度累积推导与 Lean 核心命题，不证明收敛、语义对应或反塌缩。详见 [P0 报告](../experiments/2026-12-08_p0-direction-conflict/README.md)。

**5. 去池化是任务与统计口径变更，不是恒等改写。** 对第 \(i\) 个样本，令有效 token 集合为 \(\mathcal V_i\)，旧 readout 为

\[
p_i=R_\theta\bigl(\{z_{i\ell}:\ell\in\mathcal V_i\}\bigr)\in\mathbb R^d.
\]

通常 \(R_\theta\) 对不同 token 集合不是单射，因此 \(p_i\) 会丢失位置、局部对应和集合内部差异。删除这一压缩瓶颈可以保留更完整的 token 路径，但注意力、SSM 和有限维状态本身仍可能混合或丢失信息，不能把“不再池化”写成“信息无损”或“跨模态对齐已成立”。同时，原先定义在 \(p_i\) 上的损失也不能不加说明地继续使用：

| 旧依赖 | 去池化后的必要迁移 |
|---|---|
| pooled InfoNCE / BYOL / DINO 与样本级检索嵌入 | 改为显式的 token 对应、目标查询评分、集合 / 区域匹配或 dense Gram；必须说明配对、负样本、无效位和样本权重。把 \([B,L,d]\) 直接展平后套用原样本损失会改变 \(n\) 的含义 |
| `cls_readout`、readout uniformity、pooled var / cov | 这些项以样本级向量为前提；无输入时应停用或改成经推导的 token / 集合形式，不能暗中再求一次均值来维持原名 |
| PSCO 的 \(h=H(p)\) | 当前结构已改为 \(h_{i\ell}=H(z_{i\ell})\)，系数逐位置且跨扫描步固定；仍需把 valid、统计单位和损失归一化接通。若未来让 \(h\) 依赖 \(q_i,\mathcal V_i\) 或在扫描步间重算，固定系数仿射扫描、谱夹层和不动点结论不能直接套用，须重新推导并验证核心命题 |
| 条件 Flow 的全局 \(c_i\)；现行 score 训练未传条件 \(c\) | `VelocityField.cond_reader` 已改为源 token K/V 与目标查询 cross-attention，并接受 `source_valid`；训练损失与推理的完整接线仍需回归。若未来给 score 增加条件输入也须同样处理。独立 Flow 阶段与推理当前均用 online 条件；主预训和其他入口的 online/EMA target 映射仍需统一审计 |
| \(\bar M^{pooled}\)、\(\bar M^h\) | 随旧空间删除或仅在对照分支保留；token 矩按有效 token 行计数，集合级矩按新定义的元素单位计数，不能把 token 数当独立图像样本数 |
| 检索 / 评价 | 可使用 token / 集合相似度或显式 cross-encoder 评分；若另留独立单向量评测头，应标明它是评测接口或恢复后的实验分支，不是训练主路径的隐含瓶颈 |

**6. 小 batch、算力与恢复边界。** 删除 pooled 不会自动解决小 batch 问题：样本间对比和样本级方差在 \(B=1,g=1\) 时仍缺少跨样本负对或离散度；\(\bar M\) 的矩汇总不能制造真正的负样本对或语义对应。若把所有有效 token 展平成一个大集合，长文本、相邻帧和重复位置会获得更大权重，因此必须先定义按序列、区域还是 token 归一化，以及 DDP 合并和空集合旁路。目标查询 cross-attention 的典型计算量为 \(O(L_Q L_S d)\)，还要核算长源序列的 K/V 激活；去池化节省的 readout 参数和 pooled 统计通常不是主要成本。

初版实验除上表不可避免的目标形状 / 统计迁移外，应避免同时更换主干、数据配方或无关损失权重，以便把退化与去池化关联起来。先在 \(B=1,g=4\) 验证前反向、有效位、损失有限、DDP、checkpoint 保存恢复，再对严格 \(g=1\)、全 pad / 空目标和不同源长度做必要回归。若 held-out 检索、条件生成、JEPA / PSCO 或健康指标在足够长的对照中持续退化，并且能归因于样本级判别、全局条件或模式摘要不足，再恢复一个显式、可关闭的全局 readout；恢复时重新审查其统计单位、pad 不变性、小 batch 行为和 checkpoint。单次 loss 波动不足以证明池化必要，删除后可运行也不足以证明其等价或更优。

`SharedZBoundary.lean` 已证明共同 Z 下游依赖、逐位置 predictor 的长度局部性、每 token PSCO 系数跨扫描步固定；`MaskedJepaLoss.lean` 与 `EncoderPaddingInvariance.lean` 另覆盖独立位置类型、有效计数、逐元素归一化、变长 source mask 与空集合。它们不是 token/集合对齐、训练正迁移、完整无泄漏或 GPU 性能的证明。新 token/集合目标、完整 PSCO 损失与 Flow 训练口径仍需按 AGENTS.md 完成对应推导、核心 Lean 验证和 GPU / 小 batch 验收。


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


<a id="sec-2.14"></a>
## 2.14 动态关系场：低秩乘性门控关系算子（DEV，未接入生产）

> **状态（2026-12-07）**：本节是用户提出“从计算基元重写非传统并行网络”后的候选方案。只完成数学定义、有限核心 Lean 验证、成本与实验门禁；**没有修改 `model/`、训练入口、默认配置或 checkpoint 格式，也没有 GPU/真实数据收益证据**。它不是现行架构或默认推荐实现。当前执行路径仍以 [current-contract.md](current-contract.md) 为准。
>
> 本节的“新基元”指 query–source 共同生成的乘性门控消息，而不是再增加一个逐点 MLP。它不声称建立新的注意力变种、保证跨模态对应或解决反塌缩。

<a id="sec-2.14.1"></a>
### 2.14.1 问题、非目标与最小对象

近期实验显示：高秩表示可以与随机配对同时存在，解码器也可主要利用序列内结构而几乎不依赖样本身份（[Architecture W9](../Architecture.md#w9-b1-反塌缩与跨模态对应)、[current-contract §2.1](current-contract.md)）。因此本算子要增加的是**样本特异的 query–source 关系交互能力**，不是单纯抬高协方差谱。

固定一个样本，令：

- target query：\(q_i\in\mathbb R^d\)，\(i\in[L_q]\)，有效位 \(u_i\in\{0,1\}\)，可选目标位置 / 方向控制 \(p_i\)；
- source token：\(s_j\in\mathbb R^d\)，\(j\in[L_s]\)，有效位 \(v_j\in\{0,1\}\)；
- \(K\) 个关系通道，每通道秩 \(r\)；所有投影仍在共同连续 \(\mathcal Z\) 接口内；
- \(A_k,B_k,C_k,D_k,V_k:\mathbb R^d\to\mathbb R^r\)，\(O_k:\mathbb R^r\to\mathbb R^d\)。

定义

\[
a_{ik}=A_kq_i,\quad b_{jk}=B_ks_j,\quad
c_{ik}=C_kq_i,\quad d_{jk}=D_ks_j,\quad e_{jk}=V_ks_j,
\]

\[
z_{ijk}=\frac{a_{ik}^{\top}b_{jk}}{\sqrt r}+h_k(p_i)+\beta_k,\qquad
g_{ijk}=\sigma(z_{ijk})\in(0,1),
\]

\[
w_{ijk}=e_{jk}+\lambda\,c_{ik}\odot d_{jk}\in\mathbb R^r,
\]

\[
N_i=\sum_{j=1}^{L_s}v_j,\qquad
U_i(q,s,p)=\frac1{\max(N_i,1)}
\sum_{j=1}^{L_s}v_j\sum_{k=1}^{K}g_{ijk}O_kw_{ijk}.
\]

当 \(N_i=0\) 时约定 \(U_i=0\)，不执行除法。单次读取采用

\[
q_i^{+}=q_i+\eta U_i,\qquad 0<\eta\le1.
\]

\(\lambda=0\) 是**保留源值通路的门控读取臂**；\(\lambda>0\) 才加入完整的 query–source 乘性乘积。保留 \(e_{jk}\) 是为了避免 \(q=0\) 时纯双线性消息对源的直接通路也消失。

第一版只替换跨模态 reader 的关系聚合，不动模态前端、JEPA 目标、解码器、\(\bar M\)、Flow 和损失权重。实际 C28 实现为 \(x=q+\eta U(q,s)\)，再执行 `x + MLP(norm2(x))`；不沿用旧 attention reader 的 `norm1(h)`，因为 \(U\) 与 attention 输出的尺度及投影语义不同。该选择是实现契约，不是稳定性或最优性定理。\(B\) 个样本之间不混合，故以下公式均可逐样本阅读。

**非目标：**

1. 不用新的池化替代所有 token 计算；\(L_q,L_s\) 仍独立，输出仍是逐 query 的 \(d\) 维状态。
2. 不引入 VQ/FSQ、离散关系码本、硬匹配或跨 step 依赖。
3. 不把消息有界、算子收缩、协方差健康或置换等变解释为语义对齐。
4. 第一版不叠加可逆耦合、相位振荡、新的配对损失或复杂课程；那些会混淆归因。

<a id="sec-2.14.2"></a>
### 2.14.2 置换、有效位与空集合契约

**P1（源置换不变）。** 设 \(\tau\) 是 \([L_s]\) 的排列，并同时重排 source 状态与有效位：\(s'_j=s_{\tau(j)}\)、\(v'_j=v_{\tau(j)}\)。若位置/模态等非内容控制也随 token 一起重排，或当前 source 不含绝对位置控制，则

\[
N'_i=N_i,\qquad U_i(q,s',v')=U_i(q,s,v).
\]

证明只是有限和重新编号；gate、value 和 mask 必须一起搬运。若只置换物理槽上的 \(s_j\)，却保留原位置编码或原 mask，命题不适用。对真实图像/文本输入做“像素/token 置换”还会改变前端位置编码与局部结构，不属于本命题的抽象源集合置换。

**P2（query 置换等变）。** 设 \(\pi\) 是 \([L_q]\) 的排列，并同时重排 query 状态、query 有效位及目标位置/方向控制 \(p_i\)，则

\[
q'=q\circ\pi,\ p'=p\circ\pi\quad\Longrightarrow\quad
U_i(q\circ\pi,s,v,p\circ\pi)=U_{\pi(i)}(q,s,v,p).
\]

若只重排 \(q_i\) 而保留原目标位置编号，一般不等变，因为位置控制是额外输入。

**P3（mask 与空 source）。** \(v_j=0\) 的源项精确为零，不进入 \(N_i\)、消息、计数或统计。\(N_i=0\) 时 \(U_i=0\)，因此**进入后续 MLP 前的关系残差状态**为 \(q_i\)；实现随后仍执行既有 `norm2+MLP`，所以最终 reader 输出一般不等于 \(q_i\)。query 无效位 \(u_i=0\) 时，最终输出和下游损失/统计按既有协议置零或排除。

这与当前 [`CrossModalReader`](../model/representation.py) 的“整行无有效 source 时把残差和 MLP 后的整个 \(x\) 置零”不同：候选默认**只置零关系消息并保留有效 query**。若实验要求兼容旧行为，应显式配置 `empty_source=zero_query` 作为对照，不能把两种语义混称为同一个空集协议。

**P4（batch 独立与推理无历史）。** 对任意 \(B\ge1\)，不同样本的 \(U_i\) 互不读取；不使用 batch 内负样本、token 协方差、历史 EMA 或 DDP 全局计数。因此 \(B=1,g=1\) 有定义， eval 与训练的 source 读取一致，checkpoint 不需要额外关系统计状态。

<a id="sec-2.14.3"></a>
### 2.14.3 幅度界与源扰动界

以下使用欧氏向量范数和矩阵谱范数，并固定所有投影。设所讨论的有界区域内

\[
\|q_i\|\le Q,\qquad \|s_j\|\le S,\qquad
\|A_k\|_2\le a_k,\ \|B_k\|_2\le b_k,
\|C_k\|_2\le c_k,\ \|D_k\|_2\le d_k,
\|V_k\|_2\le v_k,\ \|O_k\|_2\le o_k.
\]

由 \(\|x\odot y\|_2\le\|x\|_2\|y\|_\infty\le\|x\|_2\|y\|_2\)，有

\[
\|w_{ijk}\|_2\le W_k:=v_kS+\lambda c_kd_kQS,
\]

又 \(0<g_{ijk}<1\)、有效位非负且平均除以 \(N_i\)，所以

\[
\boxed{\ \|U_i(q,s)\|_2\le M_U:=\sum_{k=1}^K o_kW_k.\ }
\]

该上界**不随 \(L_s\) 增长**。若改用求和而不是有效源平均，上界须乘以 \(N_i\)；若按 gate 和归一化，则分母、空集与 Lipschitz 都要重新证明。单次残差因此满足

\[
\|q_i^+\|\le\|q_i\|+\eta M_U.
\]

这只是幅度控制，不表示多层复合、LayerNorm、MLP 或整个编码器仍有同样界，也不表示表示不会低秩。

**固定 source 时对 query 的 Lipschitz。** sigmoid 为 \(1/4\)-Lipschitz，且

\[
|z_{ijk}(q)-z_{ijk}(q')|
\le \frac{a_kb_kS}{\sqrt{r_k}}\|q-q'\|.
\]

同时

\[
\|w_{ijk}(q)-w_{ijk}(q')\|
\le \lambda c_kd_kS\|q-q'\|.
\]

对同一有效源集合平均不增加常数，故在 \(\|q\|,\|q'\|\le Q\) 上可取

\[
\ell_U(Q):=\sum_{k=1}^K o_k\left[
\frac{a_kb_kS}{4\sqrt{r_k}}W_k+
\lambda c_kd_kS
\right],
\]

使得

\[
\|U(q,s)-U(q',s)\|\le\ell_U(Q)\|q-q'\|.
\]

这里 \(W_k\) 含 \(Q\)，所以这是**有界区域上的局部 Lipschitz 界**。因为 \(z\) 与 \(c\odot d\) 含双线性项，未归一化的完整关系场一般没有与 \(Q\) 无关的全局 Lipschitz 常数；不能只用 sigmoid 的 \(1/4\) 导数宣称全局收缩。

**固定 query、有效位集合 \(v\) 与 \(p\) 时对 source 的扰动。** 对 \(\|s_j\|,\|s'_j\|\le S\)、\(\|q_i\|\le Q\)，令

\[
H_k(Q):=v_k+\lambda c_kd_kQ,
\]

则当每个有效源满足 \(\|s_j-s'_j\|\le\delta_s\) 时，可取

\[
\boxed{
L_s(Q):=\sum_{k=1}^K o_k\left[
\frac{a_kb_kQ}{4\sqrt{r_k}}W_k+H_k(Q)
\right],\qquad
\|U_i(q,s,p)-U_i(q,s',p)\|\le L_s(Q)\delta_s.
}
\]

其中第一项来自 gate 随 source 变化，第二项来自 \(V_ks\) 与 \(c(q)\odot D_ks\)。若两个 source 的有效位集合或 \(N_i\) 不同，这个使用同一平均分母的界不直接适用；空/非空切换按 P3 单独处理。

因此 other-source 替换造成的消息差有上界，但**没有非零下界，也不保证沿正确目标 logit 方向**。若 gate 饱和、投影权重小或不同 source 落在同一读取等价类，\(L_s(Q)\) 可以很小；即使上界很大，也不等于语义对应。

<a id="sec-2.14.4"></a>
### 2.14.4 阻尼迭代的收缩边界

若只做一次跨模态读取，不需要收缩条件。若把同一关系块反复作用于 query，固定 source，令候选更新为

\[
F(q,s)=\alpha q+U(q,s),\qquad 0\le\alpha\le1,
\]

并使用阻尼

\[
q_{t+1}=(1-\eta)q_t+\eta F(q_t,s)
      =a_\eta q_t+\eta U(q_t,s),
\qquad a_\eta=1-\eta(1-\alpha).
\]

在 \(U\) 的共同 Lipschitz 常数为 \(\ell_U\) 的凸有界闭集 \(D\) 上，并要求上述更新将 \(D\) 映入自身，

\[
\|q_{t+1}-q'_{t+1}\|
\le \rho\|q_t-q'_t\|,
\qquad
\boxed{\rho=a_\eta+\eta\ell_U.}
\]

于是：

- \(\rho\le1\)：非扩张；
- \(\rho<1\)：在 \(D\) 上收缩；结合 \(D\) 闭、更新自映射 \(D\to D\)，可得 \(D\) 内唯一不动点与迭代收敛；
- \(\alpha=0\) 时 \(a_\eta=1-\eta\)，充分条件为 \(\ell_U<1\)；
- 一般 \(0\le\alpha<1\) 时，严格收缩要求

\[
\boxed{\ell_U<1-\alpha.}
\]

\(\alpha=1\) 对应“空 source 保留 query”的恒等主路，此时 \(a_\eta=1\)、\(\rho=1+\eta\ell_U\)，**不能据此声称严格收缩**。若需要全局 Banach 不动点，还必须给出全局、与 \(Q\) 无关的 \(\ell_U\) 以及不变集；否则只能声称上述局部/条件结论。第一版默认单次前向，不启用迭代求解或 DEQ。

<a id="sec-2.14.5"></a>
### 2.14.5 非单射与梯度可达性边界

**N1（平均消息不保证源身份保持）。** 固定 \(K=1\)、常数 gate 和恒等输出投影，两个源值集合 \((1,3)\) 与 \((2,2)\) 的平均消息完全相同。Lean 已给出该有限 witness。query 相关 gate 可能打破这个具体反例，但不能消除所有碰撞；多层、不同 query 和位置控制也不自动保证对整个 source 集合单射。

**G1（零 query 的源值通路）。** 对单一有效源，\(q=0\) 时 \(c_{ik}=0\)，所以 \(\lambda c\odot d=0\)；但 \(e=Vs\) 与 \(g(0)=\sigma(\beta)\) 通常非零。因此 \(V,B,D\) 等源路径不必然因 \(q=0\) 而梯度精确为零。这只是局部代数事实，不保证所有参数、编码器 Jacobian 或最终任务损失的梯度非零，也不排除不同 source 的梯度在批内/参数组更新中抵消。

**G2（空集合与饱和）。** \(N=0\) 时没有源项，对源的消息梯度精确为零；这是正确的 mask 语义，不应伪造负例或统计量。gate 饱和时 \(g'\approx0\)，\(A/B\) 的分数梯度会变小，但 \(V/O\) 的值通路仍可能有梯度。是否发生饱和及其对实际更新的影响必须实测。

**G3（无新的小 batch 伪统计）。** 本算子的 \(N_i\) 是有效源 token 数，不是独立样本数；只用于该 query 的消息平均，不参与协方差、PR、峰度或跨模态负样本估计。它不需要因 \(B=1\) 而旁路，但也不能凭 \(N_i\) 很大就宣称跨样本统计充分。

<a id="sec-2.14.6"></a>
### 2.14.6 复杂度、参数与 GPU 路径

令 \(P=Krd\)。五个输入投影 \(A,B,C,D,V\) 和输出 \(O\) 的权重总数（不含 bias、可选 \(h(p_i)\)、LayerNorm、MLP）为

\[
\boxed{\#\theta_{\rm rf}=6Krd=6P.}
\]

先计算 \(a,c\) 与 \(b,d,e\)，再形成 query–source 关系。由于 \(O_k\) 线性且与源求和可交换，可先在 \(r\) 维对每个 \((i,k)\) 完成门控源聚合 \(\sum_j v_jg_{ijk}w_{ijk}/N_i\)，再对聚合向量应用 \(O_k\)，避免对每个 pair 都乘 \(O_k\)；但 gate 依赖 \(i,j,k\)，所以不能在计算 gate 前把 source 预先跨 \(j\) 合并。前向主导运算为

\[
\boxed{
C_{\rm rf}=\Theta\big((L_q+L_s)Krd+L_qL_sKr\big).
}
\]

其中第一项是投影与输出，第二项是 gate 分数、逐维乘积、门控和聚合。训练反向通常约为前向矩阵乘 FLOPs 的数倍，精确比例取决于实现与 kernel；这里不把常数伪装成测量值。

当 \(Kr\le d\) 时，pair 标量数满足 \(L_qL_sKr\le L_qL_sd\)。若 \(Kr=\Theta(d)\)，则

\[
C_{\rm rf}=\Theta((L_q+L_s)d^2+L_qL_sd),
\]

与标准 cross-attention **同阶**，并没有消除 \(L_qL_s\) 成对交互；若 \(Kr\) 固定且远小于 \(d\)，pair 项降为 \(\Theta(L_qL_s)\)，但每对的关系容量也相应降低。它相对普通 attention 的潜在收益是更低的 pair 维数与显式乘性关系，代价是更多投影、逐元素乘法和尚未融合的 kernel。

**显存必须分实现报告。** 朴素保存全部 pair 中间量时，激活为

\[
O(BL_qL_sKr),
\]

而不是只有参数 \(O(Krd)\)。可按 query 块 \(M_q\) 分块并重算，将 pair 工作集降为

\[
O(BM_qL_sKr),
\]

同时保留 \(O(B(L_q+L_s)Kr)\) 的预计算投影；计算量不因此消失。训练显存还包括反向保存的 gate、乘积和展开的编码器状态，需以实测为准。

取第一版研究配置 \(K=4,r=16\)（\(Kr=64\)，不是最优值），单个 reader 的投影权重为：

| 共同 \(d\) | 档位示例 | \(6Krd\) |
|---:|---|---:|
| 64 | tiny | 24,576 |
| 256 | 0.3b | 98,304 |
| 512 | 1b | 196,608 |
| 768 | 3b | 294,912 |
| 1024 | 7b | 393,216 |

这些只是新增关系投影，不是全模型参数量。若 \(L_q=L_s=1024\)，每样本约有 \(67.1\)M 个 \(Kr\) 维 pair 标量；bf16 下单个这样的张量约 \(128\)MiB，多个中间张量与反向保存会显著增加显存。若 \(L_q=L_s=4096\)，对应约 \(1.07\)B 个标量、单个 bf16 pair 张量约 \(2\)GiB，因此 3b/7b 必须默认考虑 query/source 分块、梯度检查点或更稀疏的关系候选，不能把“低秩”误读为显存自动可接受。

CPU tiny/small 可直接用 `einsum`/小矩阵乘法做参考实现；GPU 先走 bf16 矩阵乘、分块和 SDPA 之外的普通 batched contraction，并测量吞吐。当前没有证据表明它能直接复用 FlashAttention。大规模只有在真实 profiling 证明显存/吞吐可接受后才考虑自定义融合 kernel；GPU-only 依赖不得进入 CPU 必需路径。

<a id="sec-2.14.7"></a>
### 2.14.7 与更简单构造的比较

1. **标准 cross-attention + MLP/FiLM**：更成熟、有 SDPA/FlashAttention，成本同阶。它是任何新关系场必须首先比较的强基线；若等参数/等算力下无差异，不应替换。
2. **加性低秩注意力 / 乘性注意力**：已有大量相近构造。若 \(\lambda=0\)，本方案主要是 sigmoid 多通道门控值聚合，并不天然优于它们。只有 \(\lambda>0\) 的显式 \(c(q)\odot d(s)\) 与多通道算子差异值得单独检验。
3. **显式集合匹配 / 最优传输**：更直接表达多对多对应，但引入匹配求解、温度、空匹配和小 batch 问题；可作为关系场之后的独立方向，不应与第一版同时加入。
4. **可逆耦合关系块**：可进一步防止精确信息销毁，但不保证语义对应或摆脱低秩；适合在关系场证明能利用 source 后作为第二变量。
5. **振荡/相位场**：当前缺乏“同步即正确对应”的监督与稳定 kernel 证据，不优先于上述可微代数构造。

<a id="sec-2.14.8"></a>
### 2.14.8 Lean 证据与未形式化部分

文件：[`Encoder/RelationField.lean`](../lean-math/LeanMath/Encoder/RelationField.lean)，namespace `RelationField`；已通过 `lake env lean LeanMath/Encoder/RelationField.lean` 与 `lake build LeanMath.Encoder.RelationField`（2026-12-07），无 sorry / 新增 axiom。

| 命题 | Lean 定理 | 范围 |
|---|---|---|
| sigmoid 位于 \([0,1]\)、\(1/4\)-Lipschitz | `gate_nonneg` / `gate_le_one` / `gate_lipschitz_quarter` | 标量实数 |
| 源和、平均在 valid/gate/value 同步置换下不变 | `message_perm` / `avgMessage_perm` | 有限 `Fin L` 求和 |
| query 重排等变 | `query_perm_equivariant` | 固定源与逐 query 映射 |
| 空 source 零消息 | `message_empty` / `avgMessage_empty` | 全 false；尚未实现真实张量 mask kernel |
| 消息与平均幅度界 | `message_abs_le` / `avgMessage_abs_le` | 标量值、给定 \(G,V\ge0\)；不是完整矩阵谱范数证明 |
| 阻尼非扩张与严格收缩因子 | `damp_nonexpansive` / `contraction_factor_lt_one` / `contraction_factor_le_one` | 标量差分模型；向量版需另证范数与矩阵界 |
| 低秩不消除 pair 计数 | `projectionParams` / `pairScalars` / `pairScalars_le_LqLsD` | 纯自然数计数，不是实测 FLOPs/显存 |
| 单源值通路与非单射 | `single_source_value_positive` / `avgMessage_not_injective` | 有限标量 witness；不覆盖完整网络或任意 gate |

**尚未形式化：** 矩阵谱范数与 Hadamard 不等式的机器证明、完整向量关系场的 Lipschitz 常数、真实 valid mask 的 broadcasting、bf16 数值误差、完整编码器/解码器的复合稳定性、参数梯度非零、DDP、训练收敛和语义对应。上述解析界是设计推导，不应列入“Lean 已证完整算子”。

<a id="sec-2.14.9"></a>
### 2.14.9 最小验证与否决条件

在任何生产实现前，先完成向量参考实现的形状/掩码测试；这仍不构成启用训练的许可，需遵守现有模型改动门禁。

1. **代数与边界**：左右 pad、源/query 置换、不同 \(L_q\ne L_s\)、全空 source、全 pad query、单源与 \(N=1\)、\(q=0\) 源梯度、\(B=1,g=1\) 与 \(B=1,g=4\) 前反向/更新/恢复。空 source 的 query 语义必须固定并测试。
2. **合成关系任务**：至少包含 source 交换、特定 query 选择、多源聚合和长度变化；验证算子确实能依赖指定 pair，而不是只输出共同均值。合成任务通过只排除实现错误，不证明真实语义。
3. **固定少量配对**：沿用当前“少量固定配对也未稳定拟合”的诊断，与参数/计算匹配的普通 cross-attention 比较。先跑 \(\lambda=0\) 与完整 \(\lambda>0\) 两臂，不扫一堆 gate/归一化参数。
4. **真实 held-out 对照**：只替换 reader，固定数据、前端、损失和训练预算；在两个独立数据窗口或 seed 上检查 own/other \(\Delta\mathrm{CE}\) 的方向一致性、候选 top-1、检索、能量/dead/rank，以及显存和吞吐。单次 loss 下降、单纯 rank 上升或单窗口正间隔都不算配对恢复。
5. **否决/停止条件**：若零 source、own-source 与 other-source 的输出/CE 无稳定差异，或固定配对在合成路径通过后仍不能在相同预算下拟合，应判定该读取构造没有达到当前目标，停止扫参并记录否定结果；若只有谱指标改善而配对不改善，同样不能转默认。若收缩条件迫使权重/学习率小到任务无有效学习，或全局稳定所需假设在真实表示上不成立，不得宣称稳定训练保证。

只有在真实配对证据、小 batch、GPU 成本和恢复均通过后，才讨论接入与迁移到 active；在此之前，本节保留为 DEV。


<a id="math-L3708"></a>
<a id="sec-3"></a>
## 3. 阶段二 · 对齐与推理：表征空间的统一与计算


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

<a id="sec-3.17"></a>
### 3.17 动作条件 Z-Core 与内外反馈：有限时域、误差、切换有界性和决策边界（DEV，未实现）

> **状态（2026-12-11）：候选动作接口与有限核心命题已形式化，未实现连续/离散动作 encoder/decoder，也未接入训练或机器人闭环。** 本节把 Architecture §2.5 的职责分层落实为可证明的抽象动力学：未来演化和动作条件转移属于 Z 内算子，decoder 只读取指定 Z 轨迹状态。定理不证明现实世界模型正确、闭环任务成功、安全或完整非线性系统收敛。

<a id="sec-3.17.1"></a>
#### 3.17.1 动作接口与职责

对连续动作 \(u_t\in\mathbb R^{d_u}\)，由独立 \(E_a\) 和必要的坐标/频率/本体控制映射为同维条件 \(b_t=B_\theta(h,g,a_t)\)；离散动作使用独立动作词表和 token decoder，不把动作 id 当作语义文本混入图像/文字词表。动作维度、频率、坐标系、归一化和执行器限制必须显式版本化，新增机器人只替换自己的动作 adapter 与 \(D_a\)。

固定隐含模式 \(h\)、目标 \(g\) 和动作条件 \(b\) 时，先研究仿射骨架

\[
z^{(0)}=z_0,\qquad z^{(k+1)}=a\,z^{(k)}+b,
\]

其中标量 \(a\) 的结论对应单个坐标或同一标量衰减，向量结论允许 \(z\in Z\) 为实赋范空间、\(a\in\mathbb R\) 作用于整个向量。生产中的逐 token、状态依赖 \(h(z)\)、非线性残差、注意力和多动作序列不能自动套用固定系数结论。

规划器请求的是轨迹 \([z^{(0)},\ldots,z^{(N)}]\) 中由时间 query 指定的状态；只有明确只需要渐近结果时才只读 \(z^*\)。decoder 可读取中间状态或指定时间 query，不自行模拟未来。

<a id="sec-3.17.2"></a>
#### 3.17.2 固定条件：唯一不动点、误差与动作敏感性

当 \(a\ne1\) 时，\(z^*=(1-a)^{-1}b\) 满足不动点方程，且任意其他解相等。当 \(0\le a<1\) 时，

\[
z^{(N)}-z^*=a^N(z_0-z^*),\qquad
\|z^{(N)}-z^*\|=a^N\|z_0-z^*\|.
\]

故 \(z^{(N)}\to z^*\)。若起始状态和 \(z^*\) 都在半径 \(M\) 的球内，且 \(a\le\rho<1\)，则误差不超过 \(\rho^N(2M)\)；对 \(\varepsilon>0\) 存在足够长的固定条件驻留时间，使误差小于 \(\varepsilon\)。这是给定 **固定 \(a,b\)** 的结论；动作改变后目标不动点也改变，不能把不同动作的 \(z^*\) 当成同一个未来。

两个动作条件 \(b_1,b_2\) 的不动点满足

\[
z^*(b_1)-z^*(b_2)=\frac{b_1-b_2}{1-a},\qquad
\|z^*(b_1)-z^*(b_2)\|\le\frac{L\delta}{1-a}
\]

其中第二式要求 \(\|b_1-b_2\|\le L\delta\) 且 \(a<1\)（标量证明使用 \(1-a>0\)）。它给出动作/控制扰动的敏感性，不证明动作编码器能从机器人数据估计正确的 \(b\)，也不证明 \(L\) 很小。

**有限时域不是不动点。** 数值 witness \(a=1/2,b=u=1,z_0=0\) 给出 \(z^{(1)}=1,z^*=2\)，二者在阈值 \(3/2\) 两侧。因此只输出 \(z^*\) 会丢失必要的中间决策；同一规划必须保留有限 horizon 和时间 query。

<a id="sec-3.17.3"></a>
#### 3.17.3 动作序列、切换与外部扰动

两步仿射动作复合为

\[
z_2=a_2a_1z_0+a_2b_1u_1+b_2u_2,
\]

所以固定系数动作序列可按结合律组织扫描。一般时变序列的闭式是历史动作的加权和；本文件只形式化两步复合和相同初始状态/动作序列的轨迹同余，不把该式误写成任意非线性策略的收敛证明。

若每步满足 \(0\le a_n\le\rho<1\)、\(\|b_n\|\le B\)，外部观测/扰动 \(e_n\) 满足 \(\|e_n\|\le E\)，则任意切换序列下

\[
\|z_n\|\le \|z_0\|+\frac{B+E}{1-\rho}.
\]

该界同时有标量与向量版本。它只说明有界输入和一致收缩下不发散；**不说明跟踪误差随时间消失、切换后快速到目标、外部扰动估计正确或满足安全约束**。频繁切换且无 dwell time 时，轨迹可以一直在不同不动点之间运动。非线性残差需另设全局 Lipschitz 常数 \(<1\)，状态依赖系数还会破坏固定系数结合扫描前提。

<a id="sec-3.17.4"></a>
#### 3.17.4 内部重编码与外部硬反馈必须分开

内部闭环为

\[
z^+=z+\kappa\big(E_a(D(z))-z\big),
\]

其中 \(D\) 是预测动作/输出 decoder，\(E_a\) 把执行后的预测产物重新编码。它只检验模型内部自洽；若 \(E_a(D(z))=z\)，修正为零，但现实仍可能错误。

外部反馈使用真实新观测 \(y=E_{\rm obs}(x_{t+1}^{\rm real})\) 或独立验证器给出的目标：

\[
z^+=z+\kappa(y-z),\qquad
z^+-y=(1-\kappa)(z-y).
\]

因此 \(\|z^+-y\|=|1-\kappa|\|z-y\|\)，且 \(0\le\kappa\le1\) 时相对 \(y\) 的误差不增大；\(\kappa=0\) 不修正，\(\kappa=1\) 精确替换为 \(y\)。这只是相对观测编码 \(y\) 的误差，不是相对真实世界状态、任务成功或安全集合的距离。观测噪声、延迟、部分可观测、错误验证器和坐标系偏差均未建模。

<a id="sec-3.17.5"></a>
#### 3.17.5 解码误差与离散决策

若 decoder \(D\) 为 \(L_D\)-Lipschitz，则

\[
\|D(z)-D(y)\|\le L_D\|z-y\|.
\]

连续输出的误差由此被 Z 误差界定。离散动作/token 还需决策 margin：二元阈值情形，若 \(\text{threshold}+m\le z\) 且 \(|z'-z|<m\)，则 \(z,z'\) 都在阈值上方。多分类动作必须逐个 logit 建立“正确 logit 与最强竞争 logit 的间隔大于扰动”的条件；一般 Lipschitz 界本身不保证 argmax 不变，也不保证动作安全。

<a id="sec-3.17.6"></a>
#### 3.17.6 小 batch、GPU、恢复与验证边界

这些算子不依赖跨样本方差或负样本，B=1/g=1 可执行；梯度累积、有效 batch 和学习率仍按现行训练契约处理。实际实现应优先复用逐 token 仿射扫描、SDPA、bf16/AMP 和梯度检查点；有限 horizon 若保存全部中间状态，显存随 \(N\) 增长，长时间规划需检查点或可逆重算，不能声称不动点只读与完整轨迹等价。动作归一化、频率、坐标系、episode、观测时间戳、规划 horizon、反馈增益和验证器版本必须进入配置/恢复；外部记忆与真实观测队列不能在 resume 后被静默当成同一时间线。

三档共用同一接口：CPU tiny/small 验证动作维度、空/缺失模态、有限 horizon、反馈和保存恢复；0.3B–7B 接入真实轨迹/动作数据后测 B=1/g=4 的前反向、梯度、显存和恢复；大规模只扩展轨迹/记忆长度与数据规模。机器人验收必须另做闭环多步误差、恢复、安全和迁移成本，不能用离线不动点误差代替。

<a id="sec-3.17.7"></a>
#### 3.17.7 Lean 证据

`lean-math/LeanMath/Reasoning/ActionFeedbackCore.lean` 已通过 `lake env lean`：

| 命题 | 覆盖范围 |
|---|---|
| `action_compose`、`controlledTraj_congr`、`controlledTraj_const_eq_iterAff` | 两步仿射复合、轨迹同余和常量动作与既有迭代的等价 |
| `actionFixedPoint_is_fixed`、`actionFixedPoint_unique`、`action_iter_error` | 标量固定动作不动点、唯一性和几何误差 |
| `action_fixedPoint_distance`、`action_fixedPoint_sensitivity` | 动作条件扰动的精确差与 \(L\delta/(1-a)\) 界 |
| `action_dwell_precision`、`action_exists_dwell` | 固定条件驻留精度与步数存在性，复用 `StreamingFeedback` |
| `finite_horizon_differs_from_fixedPoint`、`finite_horizon_can_change_decision` | 中间状态不等于不动点及离散决策可改变的数值 witness |
| `vectorFixedPoint_fixed/unique`、`vector_iter_error(_norm)`、`vector_tendsto_fixed` | 实赋范 Z 上同一标量仿射骨架，不是一般矩阵/非线性 PSCO |
| `vector_fixedPoint_distance_norm/sensitivity`、`vector_action_dwell_precision`、`vector_exists_dwell` | 向量 Z 的动作敏感性、驻留误差界与任意 ε>0 下的驻留步数存在性 |
| `disturbed_switched_bounded`、`vector_disturbed_switched_bounded` | 标量/向量动作切换和有界外部扰动下的一致有界性 |
| `internalCorrection_zero_innovation`、`externalCorrection_error(_norm)`、`externalCorrection_nonexpansive/full/zero` | 内部零创新边界与外部反馈误差恒等式 |
| `decoder_error_bound`、`binary_decision_stable` | Lipschitz 连续解码误差和二元阈值 margin |

未形式化：一般矩阵/状态依赖/非线性 PSCO、Banach 定理的完整适用验证、动作策略优化、多步观测估计、真实机器人动力学、安全约束、多分类 logit margin、采样随机性、DDP/AdamW/checkpoint、训练收敛和 GPU 性能。既有 `StreamingFeedback` 的切换有界性与 dwell-time 结论只覆盖其明确的仿射标量骨架；本节没有把它们扩大成任意神经网络闭环的稳定证明。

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
