# 数学文档索引

> 本页只负责导航，不保存推导。**修改模型前默认阅读 [现行数学契约](math/current-contract.md)**；只有需要完整公式、实验诊断或证明前提时，才按章节进入现行推导。DEV 候选理论与已否定的 archive 理论分开管理，二者都不是当前代码依据。

## 文档入口

| 文件 | 阅读时机 |
|---|---
| [Architecture.md](Architecture.md) | 先了解架构现状、目标形态、工作包状态与演进路线；不承载详细公式和实现手册 |
| [现行数学契约](math/current-contract.md) | **默认入口**：当前公式、损失口径、开关、小 batch 边界、证明限制和文档维护流程 |
| [现行完整推导](math/active.md) | 修改具体机制时按 § 局部检索；包含仍在执行路径上的详细推导和诊断，不必通读 |
| [DEV 数学分支](math/dev.md) | **仍有使用可能**：候选构造、未启用/暂时移除但未被证伪的方案、开放问题、待证或待实验理论；不是当前实现依据 |
| [archive 数学理论](math/archive.md) | **无继续使用依据或已明确否定**：反例、硬约束禁止、已排除方向、被替代结论及纯历史实现记录 |
| [全量章节路由](math/section-index.md) | 按原 § 编号查找章节及其现行 / DEV / archive 状态；需要精确定位时再读 |
| [Lean 形式化说明](lean-math/README.md) | 定理清单、构建方式、证明范围与已知缺口；全量对照见 [§1.0](math/active.md#sec-1.0) |

## 常用章节

| 任务 | 入口 |
|---|---
| **当前实验方案与停止清单（2026-12-09）** | [Architecture §9.1](Architecture.md#plan-2026-12-09)：先只读复核跨 step 的实际更新，再区分固定集合可优化性与未见流泛化；暂停扫描 C96/C100/C103/C105、直接最大化 \(C_{IT}\) 和重启 pooled 教师蒸馏，不延长、不扩大 B |
| 符号与源码映射 | [§0](math/active.md#sec-0) |
| JEPA / 掩码 / EMA / 独立长度与有效目标归一化 | [§2.2.1](math/active.md#sec-2.2.1)–[§2.2.4](math/active.md#sec-2.2.4)、[§2.2.17](math/active.md#sec-2.2.17) |
| 潜空间维度与规模选型 | [§2.2.7](math/active.md#sec-2.2.7) |
| 读出塌缩、逃逸与归一化 | [§2.2.8](math/active.md#sec-2.2.8) |
| 谱势反塌缩及精简 | [§2.2.10](math/active.md#sec-2.2.10) |
| M̄ 的 Chan 合并、聚合量梯度局部性与标量 DS 边界 | [§2.2.14.3](math/active.md#sec-2.2.14.3)、[§2.2.14.9](math/dev.md#sec-2.2.14.9) |
| 高阶矩与小 batch 记忆重构 | [§2.2.14.8](math/active.md#sec-2.2.14.8)、[§2.2.14.16](math/active.md#sec-2.2.14.16) |
| M̄ 多空间统一 / 位置条件与层级下放（DEV） | [§2.2.14.17](math/dev.md#sec-2.2.14.17)、[§2.2.14.18](math/dev.md#sec-2.2.14.18) |
| 联合模态向量与 \(C_{IT}\) 独立矩工具（C93 DEV，未接训练；C94 只读检验） | [§2.2.14.27](math/dev.md#sec-2.2.14.27)：只接受已配对二维行，保存两侧均值与 \(C_{II}/C_{IT}/C_{TT}\)，支持 Chan/EMA；J1/J2 已 Lean，B=1/g=4、空集、梯度和状态往返已测。C94 五窗口 pooled 置换仅 skip64 偏强、后两窗口不复现，长度残差与 half-ridge 无一致身份收益；不把总 \(C_{IT}\) 能量接入训练。全局共变不提供样本身份或 grounding；[C93 测试报告](experiments/2026-12-08_c93-joint-moments/README.md)、[C94 实证报告](experiments/2026-12-08_c94-pooled-cross-moment/README.md) |
| Encoder pad 不变、变长 target-query / 空 source：反例与条件性证明 | [§2.2.14.22](math/dev.md#sec-2.2.14.22) |
| Flow t / score σ 条件解耦与 checkpoint 迁移 | [§2.2.14.23](math/dev.md#sec-2.2.14.23)、[§2.2.9](math/active.md#sec-2.2.9) |
| 严格 B=1 输入锚 / 时间差分与 noisy score 否定边界 | [§2.2.14.24](math/dev.md#sec-2.2.14.24)、[§2.2.14.24-N](math/archive.md#sec-2.2.14.24-n) |
| 共享 / 私有分解、“厚模态接口 + 统一 Z 上的共享核心”与默认去池化候选（DEV） | [§2.12.5–§2.12.7](math/dev.md#sec-2.12.7) |
| 非对称共享 Z：无泄漏跨模态读取、Flow 条件与解码边界 | [§2.2.16](math/dev.md#sec-2.2.16)、[§2.2.17](math/active.md#sec-2.2.17) |
| 逐 token / 序列内居中冻结锚、能量门控 PR、锚谱插值、弱方向、中间层余弦、SSM 共模插值、context→target 直接余弦、masked-context 重建、图文居中 anchor 余弦、白化 anchor 残差、前端冻结、高秩 pooled PC、SigLIP 高秩组合、CE margin、短程交替、token-set、zero-utility、Flickr-only 数据域、CE 校准、原生 pooler、逐 token hidden 蒸馏与 decoder-valid、教师关系 memory、性能诊断、跨模态 ridge、文本读出协议与 cross-pred masked-L1（C6/C9–C22/C24–C48/C51–C56/C59–C69/C71–C74 均未转默认，C75 已接线但默认 `cosine`、J1a 100 步未通过跨窗口配对验收；C70 默认 `legacy`、`ctx/alternate` 百步未通过；C66 Q 支路 100 步未通过跨窗口验收、不扫参，C57a/b 未转默认（online-only 仅有有限 ridge 可读性，直接配对未改善）；C7/C8 DEV；C23 未启用；C49/C50 为 ACTIVE 实现/归因更正） | [§2.2.16 C6](math/dev.md#sec-2.2.16-c6)、[C7](math/dev.md#sec-2.2.16-c7)、[C8](math/dev.md#sec-2.2.16-c8)、[C9](math/dev.md#sec-2.2.16-c9)、[C10](math/dev.md#sec-2.2.16-c10)、[C11](math/dev.md#sec-2.2.16-c11)、[C12](math/dev.md#sec-2.2.16-c12)、[C13](math/dev.md#sec-2.2.16-c13)、[C14](math/dev.md#sec-2.2.16-c14)、[C15](math/dev.md#sec-2.2.16-c15)、[C16](math/dev.md#sec-2.2.16-c16)、[C17](math/dev.md#sec-2.2.16-c17)、[C18](math/dev.md#sec-2.2.16-c18)、[C19](math/dev.md#sec-2.2.16-c19)、[C20](math/dev.md#sec-2.2.16-c20)、[C21](math/dev.md#sec-2.2.16-c21)、[C22](math/dev.md#sec-2.2.16-c22)、[C24](math/dev.md#sec-2.2.16-c24)、[C25](math/dev.md#sec-2.2.16-c25)、[C26](math/dev.md#sec-2.2.16-c26)、[C27](math/dev.md#sec-2.2.16-c27)、[C28](math/dev.md#sec-2.2.16-c28)、[C29–C35](math/dev.md#sec-2.2.16-c34)、[C36](math/dev.md#sec-2.2.16-c36)、[C42](math/dev.md#sec-2.2.16-c42)、[C43](math/dev.md#sec-2.2.16-c43)、[C44](math/dev.md#sec-2.2.16-c44)、[C45](math/dev.md#sec-2.2.16-c45)、[C46](math/dev.md#sec-2.2.16-c46)、[C47](math/dev.md#sec-2.2.16-c47)、[C48](math/dev.md#sec-2.2.16-c48)、[C51](math/dev.md#sec-2.2.16-c51)、[C52](math/dev.md#sec-2.2.16-c52)、[C54](math/dev.md#sec-2.2.16-c54)、[C55](math/dev.md#sec-2.2.16-c55)、[C56](math/dev.md#sec-2.2.16-c56)、[C57](math/dev.md#sec-2.2.16-c57)、[C59–C60](math/dev.md#sec-2.2.16-c59)、[C63–C64/C67](math/dev.md#sec-2.2.16-c63)、[C68](math/dev.md#sec-2.2.16-c68)、[C69](math/dev.md#sec-2.2.16-c69)、[C70](math/dev.md#sec-2.2.16-c70)、[C71](math/dev.md#sec-2.2.16-c71)、[C72](math/dev.md#sec-2.2.16-c72)、[C73](math/dev.md#sec-2.2.16-c73)、[C74](math/dev.md#sec-2.2.16-c74)、[C75](math/dev.md#sec-2.2.16-c75)、[C83 J1b 严格配对](experiments/2026-12-08_c83-c75-j1b-rng-paired-final/README.md)、[C61–C62/C65](math/dev.md#sec-2.2.16-c65)、[C66](math/dev.md#sec-2.2.16-c66)；C37–C41 结论见 [实验记录](experiments/) 与 [C42 报告](experiments/2026-12-07_c42-native-pool/README.md) |
| frontend 居中锚能量归一化残差（C78 DEV，默认 0；百步部分几何改善、配对未通过） | [§2.2.16 C78](math/dev.md#sec-2.2.16-c78)：复用 C8 有限代数，作用于 `frontend.norm`；未阻止早期骤降，最终 Z rank99=7、pooled=1/32，不证明创造锚外方向、稳定高秩或对齐 |
| 文本 cross-CE 独立权重（C96 DEV；默认 `None` 回退旧值；百步未通过） | [§2.2.16 C96](math/dev.md#sec-2.2.16-c96)：C95 16个 B=1 样本显示未加权 shared-core `rec_t` 范数中位约1.02、`rec_i`≈0.010、`cp_t`≈0.109，但方向余弦近零且 Adam 实际更新未被证明失衡。只把文本 target CE 权重拆为 `cross_txt_weight`，图像 cross-MSE/自重建/cross-pred 不变；Lean 证缺省恒等、ρ 缩放和非负。wT=0.05 的100步 B=1/g=4 稳定，实际 I2T/T2I 范数比中位10.5→2.64，但对 control0 的 target-exact/AB identity top1≈−0.41/−0.53 pp（CI跨0），pooled=1/32、rank99=156/50；不转默认、不扫参，不证 Adam 均衡、方向一致或语义收益 |
| own/other/zero 源交换 CE 梯度敏感性（C97 DEV，纯只读） | [§2.2.16 C97](math/dev.md#sec-2.2.16-c97)：16个 B=1 样本/臂，detach 时 all-trainable \(D_{\rm rel}\)≈0.033、reader≈0.284、decoder≈0.019，full-source shared/image-head≈0.260/0.658；源交换差非零，全参数相对尺度被 decoder 大范数压低但无方向抵消证据。不证明语义身份、信息不存在、Adam 更新失衡或新损失收益；other 非审核硬负例、zero 非完整无源、oracle 泄漏答案，无新增 Lean/默认变更 |
| B=1/g=4 累积后的源交换梯度（C98 DEV，纯只读） | [§2.2.16 C98](math/dev.md#sec-2.2.16-c98)：同C97样本的4个g=4窗口，all \(D_{\rm rel}\) 中位0.0301(detach)/0.0545(full-source)，\(\kappa_d\)≈0.51、\(\kappa_c\)≈0.54；源交换差在累积后仍存在、无近完全抵消，但不证明方向正确、语义、Adam更新或训练收益。\(\kappa=0.5\) 仅4正交等范数参照，不是零模型/目标；无新Lean或默认变更 |
| CE 差梯度与正确 logit 方向（C99 DEV，纯只读） | [§2.2.16 C99](math/dev.md#sec-2.2.16-c99)：\(L=A-S\)，高 \(\cos(-d_L,d_S)\) 含 \(+\|d_S\|^2\) 机械项；扣除后 all 的 \((-d_A)^\top d_S\) 中位−0.0141、仅3/16正，full-source shared/image-head也仅3/16正。不支持归一化竞争沿正确 logit 方向，不证明所有对比目标无效或新损失收益；无新Lean/默认变更 |
| 同图多 caption 检索与训练选句（C104/C105；均未建立收益） | [C104 报告](experiments/2026-12-09_c104-multicaption/README.md)：32图×160句，C66-LIF/GELU any-caption top1仍1/32，原生6/32→8/32；多正例假负例不是学生主因。其他图 caption 未审核为负例，不能外推CE/region。manifest新增`text_selection=random`，默认first、独立数据RNG、eval保持first。[C105](experiments/2026-12-09_c105-random-caption/README.md) Flickr-only百步稳定且25/32离线回放选非首句，但pooled/CE/source/region无跨窗口改善，不转默认/不扫参；与C92 run非严格单变量对照，不涉及新模型/Lean |
| 全参数路径活跃损失归因（C112 DEV，纯只读） | [§2.2.16 C112](math/dev.md#sec-2.2.16-c112)：text decoder 输出头 L2 最大但 RMS 经65.8M参数校正后不异常，recon/cross 并存且 \(m\) 弱正；reader 反向最明显，predictor 随变体，image decoder 头逆 \(m\)/主干顺 \(m\)，shared/image head 多项混合；不授权调权、删项、负号/GRL。[报告](experiments/2026-12-09_c112-full-path-loss-attribution/README.md) |
| 零旧动量反事实与构造性同向（C125，只读；停止干预线） | [报告](experiments/2026-12-09_c125-zero-old-m/README.md)：四窗中删除旧m后 \(\cos(u_0,g)\) 均升，但 \(u_0=(1-\beta_1)Dg,D>0\)，正点积是构造性恒等式，不是reset/训练收益；预测范数降至0.286–0.545，且非完整Adam reset。停止动量/GRL/投影干预，不以余弦提高作为清动量依据；10项探针测试通过 |
| reader 的 Adam 方向逐损失分解（C123，只读；不调权） | [报告](experiments/2026-12-09_c123-adam-component/README.md)：固定 \(v_t\) 下分解旧 \(m\) 与各 weighted 梯度，预测下降方向与实际8-bit \(\Delta\) 余弦≈0.99999；txt cross 是主要当前梯度源，但与旧动量抵消随 eval/train skip 改变，img 四窗稳定由 cross_pred 主导。无跨窗一致有害项，不支持直接降/反转 cross、GRL、清动量或扫权；有符号投影份额在净投影近零时可巨大，须与绝对占比/余弦区分。仅1 ckpt/4窗/2 reader，非独立Adam或因果贡献；417项测试通过 |
| 同谱系跨 step Adam 方向复核（C122，只读重放；不做优化器干预） | [报告](experiments/2026-12-09_c122-cross-step-adam/README.md)：C66-LIF 100/110/120/130、两固定 eval 窗 B1/g4；旧 \(m_{t-1}\) 与更新所用 \(m_t\) 分开后，shared 旧m虽8/8负，但 \(m_t\) 与实际更新−g余弦8/8正（0.142–0.206），txt 仅100两窗实际略负、110–130转正。故无持续实际反向更新证据，只有弱对齐/窗口变化；不是连续训练batch或长期/语义结论，不授权GRL、负系数、清动量或调权。探针新增 \(m_t\) 字段与7项测试 |
| 跨 step checkpoint 审计与负系数边界（C113，只读） | [报告](experiments/2026-12-09_c113-checkpoint-step-audit/README.md)：当前无已证实的同 run 多 step 完整 optimizer/M̄ ckpt，跨 step 持续性未验证；负损失系数会变成最大化，分析翻号无新信息，GRL/路径反传须另过数学与实验门禁 |
| train 窗口损失路径稳定性（C110 DEV，纯只读） | [§2.2.16 C110](math/dev.md#sec-2.2.16-c110)：LIF cross/cross-pred 与 GELU cross-pred 在 train 四窗均反向；GELU cross-CE 仅2–3/4窗为负、窗口敏感；img_from_txt cross-pred 主导且同向稳定。仅同 step、非历史 batch 重放，不授权删项/调权/清动量；[报告](experiments/2026-12-09_c110-train-loss-path-stability/README.md) |
| 同 step 多源 logistic CE ranking（C111 DEV，默认0；百步未通过） | [§2.2.16 C111](math/dev.md#sec-2.2.16-c111)：\(\log(1+\sum_a e^{L_o-L_a})\)，至多 K 个同 step 历史 detached 图像源；Lean 证有限标量导数与 \(w_o=\sum_a w_a\)，7项专项+374项全量测试通过。B>1 当前是块平均 CE，不是逐 query listwise；g=1/首块旁路。固定 w=.05/K=3 百步 cross_ms≈log4，8组CE32 CI跨0、pooled1/32、region全负、rank99图/文163/54、步时+15.3%；不转默认/不扫参，不证语义、优化、反塌缩或收益。[报告](experiments/2026-12-09_c111-multisource-ranking/README.md) |
| 固定集 CE 下降的源身份/参数路径分解（C115 DEV，纯只读） | [§2.2.16 C115](math/dev.md#sec-2.2.16-c115)：reader+decoder 40步 own/off CE 同降约3.65，轮换错图训练也使正确对角线降3.64且top1=0；正确源仍有小 margin 增量+0.00817（固定16例CI [+0.00357,+0.01294]，13/16改善），不能称图像无用。decoder-only主导CE大降，reader-only own仅降0.123但top1=9/16；unseen均0–3/16。故own CE≠身份记忆，reader排序≠泛化；不扫参/不转生产。修复resume对grad checkpoint/C78 anchor的显式覆盖。[报告](experiments/2026-12-09_c115-source-identity/README.md) |
| 跨模态 CE 的 decoder 梯度投影（C117 DEV，默认0；百步未通过） | [§2.2.16 C117](math/dev.md#sec-2.2.16-c117)：只阻断主文本 cross-CE 对 decoder pos/backbone/LM head 的参数梯度，reader/query 输入梯度和自重建保留；辅助CE未接入且禁止同开。Lean/392项测试/GPU预检通过；百步唯一不跨0 CE区间为恶化，pooled=1/32、region全负，rank99文47但PR下降/top1升高，不称反塌缩改善；不转默认/不扫参。[报告](experiments/2026-12-09_c117-decoder-grad-block/README.md) |
| 双曲 Fréchet 唯一性与 Ganea 锥最优性核心（C129 DEV，Lean） | [§2.2.16 C129](math/dev.md#sec-2.2.16-c129)：距离三角不等式与严格中点下降推出有限加权 Fréchet 至多一个最小点（不证存在/全零权重）；Ganea 最大逐点 aperture \(\arcsin(K(1-r^2)/r)\)、epsilon 阈值和正弦律核心已证。任意半径边界点、完整角度综合、Thm4 全局嵌套充分性、Poincaré 隶属/hinge 未 Lean 化；不证语义/训练收益。来源 [Ganea2018](https://proceedings.mlr.press/v80/ganea18a.html) 与[附录](https://proceedings.mlr.press/v80/ganea18a/ganea18a-supp.pdf) |
| 一般 Lorentz 锥角、近原点边界与移动参考点/传输（C128 DEV，Lean） | [§2.2.16 C128](math/dev.md#sec-2.2.16-c128)：锁定 \(c(t^2-\|x_s\|^2)=1\) 与 \(q=c(x_ty_t-x_s\cdot y_s)\)，证得外角恒等式、径向—弦切空间余弦、\(r_x=0/q=1\) 无定义、\(r≤2K/\sqrt c\) 时半角饱和 \(\pi/2\) 及安全半径；\(q>1\) 且输入切于 \(T_x\) 时传输等距。未传输跨基点加法与非切输入均有显式反例；Ganea最优性/Fréchet唯一性由C129分范围补证；跨参考点EMA迁移、语义蕴含、损失梯度、B=1稳定或收益仍未证，未改生产代码 |
| 双曲固定切空间谱矩与 Fréchet 均值区别（C126 DEV，Lean） | [§2.2.16 C126](math/dev.md#sec-2.2.16-c126)：仅同一固定 O 的 Log 坐标可复用 C=W+B、N-G/G-1 秩和 Chan/EMA 代数；PR 不控能量。H² 精确两点反例证明切空间算术均值候选可非全局 Fréchet 均值；方向径向不变与 hinge 零集已证，一般锥角/传输见 C128，跨参考点 EMA 迁移/传递性/语义和收益未证，未改生产代码 |
| 序列均值目标的 INVALID/记忆规则（C124 DEV，契约+Lean） | [§2.2.16 C124](math/dev.md#sec-2.2.16-c124)：固定 r 需 \(2≤r≤\min(d,G-1)\)、r+1≤G；G≤r 可描述但固定秩目标连通零，adaptive q 单独标识；window 不跨 step，跨 step bank 需整数 G/精确 Chan/FIFO 年龄/resume，EMA 分数 G 禁止取整。Lean只证阈值；固定秩/完整Chan未实现，C127仅实现adaptive精确行FIFO，不证统计充分性或收益 |
| 跨 step 序列均值精确行 FIFO（C127 DEV，默认0；C130百步A/B未通过） | [§2.2.16 C127](math/dev.md#sec-2.2.16-c127)、[C127预检](experiments/2026-12-09_c127-sequence-fifo/README.md)、[C130对照](experiments/2026-12-09_c130-sequence-fifo-ab/README.md)：按行保存已提交均值，K≤C时G≤C、K>C记overflow，eval只读/可恢复/单rank。当前代码C103-window vs C127-C16/A10百步B1/g4：8组CE32与source16 CI全跨0、pooled/region无稳定收益、文本PR6.73→5.90；不转默认/不扫参/不延长，不否定所有跨step记忆。437项测试与Lean build通过 |
| 随机低维子空间谱势审计（C118 DEV，纯只读） | [§2.2.16 C118](math/dev.md#sec-2.2.16-c118)：固定 \(r=4/8/16\)、3个QR种子与C66两臂64 eval例；区分 token_global/token_within/sequence_mean，秩帽 \(N-1\)/\(N-G\)/\(G-1\)。G=4序列均值至多3方向，PR/d仍受长度和投影种子影响，与CE margin/rank无稳定关系；暂不实现固定单P损失、不扫r，需先做长度/秩帽基线与多投影聚合。[报告](experiments/2026-12-09_c118-subspace-audit/README.md) |
| M̄ 二阶矩 autocast 精度修复（C119；公式不变，百步无配对收益） | [报告](experiments/2026-12-09_c119-mbar-psd/README.md)：真实bf16 autocast曾把fp32 Gram/Chan/W-B矩阵降为bf16；`moment_matmul`禁用autocast并保留fp64参照，真实Z负谱从~0.4/~0.03回到fp32舍入量级。Lean不证kernel/严格PSD，旧EMA不追溯；B=1/g=4稳定但CE32 CI全跨0、region全负、pooled1/2，不称语义/反塌缩收益。详见 [ACTIVE §2.2.14.3](math/active.md#sec-2.2.14.3) |
| 其他 Gram/二阶统计 autocast 精度修复（C121；公式不变，未做百步效果 A/B） | [报告](experiments/2026-12-09_c121-autocast-stat-audit/README.md)：真实 C66 上旧 Gram 锚梯度相对 fp64 差中位图≈3.3e−3/文≈1.5e−2，位置 W 相对差≈1.8e−3并有伪负谱；修复覆盖 Gram 锚、位置 Chan、C103/C80 与可启用 C8/C9/C10/C17，autocast 与显式 fp32 参照一致、W 误差≈1e−7。不保证严格 PSD，文本近零负特征值仍在；历史 ckpt/日志不追溯，未重评配对或反塌缩收益。414项测试、Lean build、4-step B=1/g=4 更新通过。详见 [ACTIVE §2.2.14.3](math/active.md#sec-2.2.14.3) |
| M̄ 最终窗口、EMA 与 W/G/B 审计（C116 DEV，纯只读） | [§2.2.16 C116](math/dev.md#sec-2.2.16-c116)：新增最后 observe 后的总 C/W/B 最终窗 PR/top1/rank99 与容量诊断；W/B 上界用 \(N-G\)/\(G-1\)，EMA 分数计数只报 d。C66 step100 无 NaN，文本 N=79/G=4、W/B cap=75/3；合成漂移验证快/慢滞后、空块遗忘和恢复。单 step/无长度分层，不授权 EMA 入损失或 within-PR 训练；无新 Lean/默认变更。[报告](experiments/2026-12-09_c116-mbar-diagnostics/README.md) |
| \(\bar M\) 历史合并 on/off 百步 A/B（C114；未识别短训收益） | [§2.2.16 C114](math/dev.md#sec-2.2.16-c114)：C66-LIF step100→200、B=1/g=4、单seed，on保留M̄、off仅禁用历史合并；两臂loss≈6.798/6.800，pooled均1/32、rank99图163/164、文58/56、dead=0、region均负，CE/source配对CI跨0。只说明该短训未检出收益，不证明整套M̄/EMA/W-G无用或应删除；默认不变，无新Lean |
| 活跃损失项×参数路径归因（C109 DEV，纯只读） | [§2.2.16 C109](math/dev.md#sec-2.2.16-c109)：`txt_from_img` 主要 cross-CE、次要 cross-pred，历史 \(m\) 多反向；`img_from_txt` 几乎全由 cross-pred 驱动且同向；shared core 多项混合。无强烈直接抵消证据，不授权删项/调权/清动量；仅同 step eval。[报告](experiments/2026-12-09_c109-loss-path-attribution/README.md) |
| 同 step 多窗口 Adam 更新复核与固定集拟合边界（C108 DEV，纯只读） | [§2.2.16 C108](math/dev.md#sec-2.2.16-c108)：LIF/GELU step100 各4窗重复历史 \(m\) 与当前梯度反向、实际更新近正交，但 GELU 强度不一，C76 step2 为正；不证明跨 step 持续或清动量/调 lr 收益。C102 固定16对40步 top1仅3–5/16，仍不能称“已记住只差泛化”；[报告](experiments/2026-12-09_c108-optimizer-update-windows/README.md) |
| Adam 动量冲突与一次性清零双臂（C107 DEV；未通过，不转默认） | [§2.2.16 C107](math/dev.md#sec-2.2.16-c107)：train/16微批复现文本 reader 历史 \(m\) 与当前梯度多反向，但 cross↔cross-pred 直接余弦仅约−0.16/−0.19；step100→200 control/reset 双臂的 reset 后段 loss 略高，pooled均1/32、谱/region/CE/source无稳定收益，唯一显著CE区间为恶化。不清动量、不扫重置/lr；仅单seed、该ckpt一次性全状态清零，非长期或所有重置策略结论；无新Lean/生产目标 |
| 实际 Adam 更新与 8-bit/fp32 对照（C106 DEV，纯只读） | [§2.2.16 C106](math/dev.md#sec-2.2.16-c106)：C66-LIF step100 后两窗口各 B=1/g=4，同梯度/反量化历史下 AdamW8bit 与 fp32 AdamW 更新余弦≈1、相对 L2 差≤9.8e-5；`txt_from_img` 的历史 \(m\) 与当前梯度余弦≈−0.50/−0.40，实际更新与负梯度≈0.008/−0.044。单 ckpt/8样本/update101，不证明长期等价、动量唯一因果或清动量/调lr收益；无新 Lean/默认变更 |
| 等权序列均值 PR 谱势（C103 DEV，默认0；百步未通过） | [§2.2.16 C103](math/dev.md#sec-2.2.16-c103)：每条序列一个 masked mean，区别于 token 加权 \(C_B\)；\(r=\min(d,G-1)\)、\(L=[S/T^2-1/r]_+^2\)，零迹/低支持量旁路。B=1/g=4仅第3/4前缀可激活，g=1恒旁路；历史 detach、窗口重置、rank-local、不入M̄/ckpt。Lean/350项测试通过；百步稳定且项非零，但 pooled/CE/source/region 无跨窗口收益，不转默认/不扫参。held-out32 序列均值 PR≈18.35/6.12，不能与 \(G=4\) 前缀混比；只否定此低权重短训配方 |
| 训练图文配对与原生 SigLIP 读出审计（C101，只读） | [C101 报告](experiments/2026-12-09_c101-data-pairing/README.md)：C92 train 32个权威 image_id 全部唯一且与同 ID 句子/boxes 同源，未测出错配；masked 原生 i2t=25.0%/18.75%，no-mask 两 split 均32/32。学生随机检索不能归因于已证实的数据错配，no-mask 强读出也不是 pad-invariant 语义；不重启教师蒸馏，不新增模型/Lean |
| 正确目标 logit 差 other-source margin（C100 DEV，默认0；百步未通过） | [§2.2.16 C100](math/dev.md#sec-2.2.16-c100)：\(L=\mathrm{softplus}(m-S_o+S_a)\)，去掉 logsumexp，复用 C1 上一 microbatch 源；Lean有限代数、5项专项+339项全量测试通过。g=1恒旁路、g=4首块无other；可能靠logit尺度降损，不证明CE/检索/语义/反塌缩收益 |
| occurrence/chain 区域目标 JEPA + 图像区域 mask（C92，默认0；百步无明确配对增量） | [§2.2.16 C92](math/dev.md#sec-2.2.16-c92)：phrase-only source、区域 mask 图像 query、EMA chain 均值目标、group 等权与空集旁路；Lean 有限代数、100步 B=1/g=4 已完成，首次预检的 eval 三元组兼容问题已补修复与专项测试。五窗口489条 target-exact 对 C66-LIF identity Δtop1≈−3.27 pp、ΔMRR≈−0.0189（CI跨0、五窗口均负），187条 AB Δtop1=0；单臂 C86 强正主要是初始化已有信号。锚损失、数据流和 optimizer/step/M̄ 重置均构成混淆，非 region 单变量；pooled≤2/32、rank99=156/49。不转默认、不扫参/延长，不证明语义对应、反塌缩或训练收益 |
| 图像空间布局干预与 CE 重复性（C91） | [§2.2.16 C91](math/dev.md#sec-2.2.16-c91)：全候选 patch 置换的8个 margin CI 全跨0；LIF context-own 两窗口弱正而 GELU 不稳，只是有限特异观察。最终同快照 clean 重跑2048/2048 CE 逐位相同；初版“GPU 噪声”由 index bug 导致并已撤回。不证明完全无空间使用，不据此新增损失 |
| 全 other-span 上下文非劣与同义控制（C89） | [§2.2.16 C89](math/dev.md#sec-2.2.16-c89)：skip192/256 上两 arm 均未通过上下文非劣，mask 后 donor 身份增量近零且窗口反向；严格同义仅5个 supported queries，不能作稳定同义结论；不证明完全上下文依赖，硬负例需独立标签和固定 K=7/15 |
| 跨 seed 逐 query 稳定性与独立 seed43 region 复核（C90/C88/C86） | [§2.2.16 C90](math/dev.md#sec-2.2.16-c90)：同107条 AB query 的绝对 MRR 跨 seed Spearman≈0.413，但 identity−donor 效应≈−0.026；留一图合并仍正、候选规模贡献随 seed 反向，合并 CI 正不等于身份效应稳定。C88 仅 AB 小池有限复现、全 phrase CI 跨0、pooled≤2/32；不实现区域损失 |
| 独立 seed43 复核与 occurrence 修正的 region 评价（C88/C86） | [§2.2.16 C88](math/dev.md#sec-2.2.16-c88)：seed43/new-init 仅 AB 小池107条合并 top1/MRR 为正、3/3窗口同向，全 phrase292条 CI 跨0、pooled≤2/32；不是普遍语义/pooled 对齐或训练收益，不实现区域损失。C86 为同 seed 两变体；C84 chain-last 旧数字已勘误 |
| occurrence 修正、第二变体/第三窗口与 target/other 平衡（C86） | [§2.2.16 C86](math/dev.md#sec-2.2.16-c86)：同 seed GELU/LIF 两 arm 的 AB 小池合并 top1/MRR 均为正、3/3窗口方向一致；严格层与连续残余不稳，非独立 seed/完整 grounding；C84 chain-last 数字已勘误 |
| 平衡跨图区域—短语评价与第二窗口（C84，历史） | [§2.2.16 C84](math/dev.md#sec-2.2.16-c84)：旧 chain-last 元数据已由 C86 勘误，旧表仅存档，不作为最终 occurrence-correct 依据 |
| 跨图区域—短语 chain 级检索（C82） | [§2.2.16 C82](math/dev.md#sec-2.2.16-c82)：学生无 phrase 身份优势，native 仅有限弱信号；不实现区域训练目标 |
| LIF 文本 offdiag 稳定性与 reader-aligned \(C_{IT}\) 只读预测（C81） | [§2.2.16 C81](math/dev.md#sec-2.2.16-c81)：offdiag 相对均值稳定但长度外增量有限；C_IT 泛化/最近邻失败且消息能量弱；不接入训练 |
| 低维二阶统计的掩码预测（C80 DEV，默认 0） | [§2.2.16 C80](math/dev.md#sec-2.2.16-c80)：固定投影 vech 协方差、context 坐标擦除预测、空集/B=1 与泄漏边界；预检仅文本有有限线性可达性 |
| 可选 pooled/CLS readout 与共模修复（已退出默认主路径） | [§2.2.8.1.1–.4](math/dev.md#sec-2.2.8.1.2) |
| 分组 within-W / 内容位置 q 的 PR 谱形与可选能量覆盖门（DEV，默认 0 已接线，无训练收益证据） | [§2.2.11.9](math/dev.md#sec-2.2.11.9) |
| ρ 压缩、私有 M、统计调制、旧 codec 与跨模态 ρ 选材（已归档） | [§2.6](math/archive.md#sec-2.6)、[§2.11](math/archive.md#sec-2.11)、[§3.3](math/archive.md#sec-3.3)、[§8](math/archive.md#sec-8) |
| W3/W3b/W4 共同 Z 接口：解码非干涉、共享 predictor、target-query、逐 token PSCO（主要路径已接入并通过 CPU 回归） | [§2.2.17](math/active.md#sec-2.2.17)；[C49 reader 路由更正](math/active.md#sec-2.2.17-c49) |
| 序列内/间 Gram、跨模态配对互协方差与不可反推性（W/G/B 只读诊断已接入；互协方差仍 DEV） | [§2.2.14.19](math/dev.md#sec-2.2.14.19) |
| 持续训练“指南针”与更新响应记忆（DEV） | [§2.2.14.20](math/dev.md#sec-2.2.14.20) |
| \(W/B\) 分组合并、归一化相容性、当前块梯度与响应控制推导（DEV；window/EMA 只读诊断已接入） | [§2.2.14.25](math/dev.md#sec-2.2.14.25) |
| 秩自适应零集、跨序列 W/B 秩界、V 摘要、RFF 均值与方向原型记忆（DEV，未实施） | [§2.2.14.26](math/dev.md#sec-2.2.14.26) |
| 交叉掩码与 PAC / 课程门控；C50 损失归因与文本目标门控 | [§3.2](math/active.md#sec-3.2)、[§3.4.2](math/active.md#sec-3.4.2)、[C50](math/active.md#sec-3.4.2-c50) |
| Ψ / PSCO、并行扫描与谱夹层 | [§3.7.3](math/active.md#sec-3.7.3) |
| 选择性扫描 ZOH 契约（后端可选） | [§3.7.4](math/active.md#sec-3.7.4) |
| Flow Matching / Euler 采样 | [§4.1.1](math/active.md#sec-4.1.1)–[§4.1.4](math/active.md#sec-4.1.4) |
| 解码读出与采样鲁棒性 | [§4.2](math/active.md#sec-4.2) |
| 推理软投影及其流形边界 | [§4.1.7](math/active.md#sec-4.1.7) |
| 自反馈概念闭环（未完整实现） | [§5](math/dev.md#sec-5) |
| 核谱势 / GSP / MMD 等开放反塌缩方向 | [§2.2.11](math/dev.md#sec-2.2.11)–[§2.2.13](math/dev.md#sec-2.2.13) |
| CARO / Looped / 时间分层 / 液态等候选结构 | [§2.9](math/dev.md#sec-2.9)、[§2.10](math/dev.md#sec-2.10)、[§3.11](math/dev.md#sec-3.11)、[§3.16](math/dev.md#sec-3.16) |
| 动态关系场 / 乘性门控关系神经元：置换与 mask、条件收缩、复杂度及 Lean 边界（DEV，未接入） | [§2.14](math/dev.md#sec-2.14) |

## 细粒度定位

需要查找 `§2.2.10.6` 这类具体小节时，进入 [全量章节路由](math/section-index.md)；代码中的 `§x.y` 编号保持不变。

## 维护约定

- 已决定实现或仍在当前执行路径上的改进，完整推导写入 `math/active.md`，并同步更新 `math/current-contract.md` 中受影响的公式、默认值或边界。
- 尚未启用的新探索、仍有潜力的备选、待证或待实验方向先写入 `math/dev.md`；通过数学、Lean 与必要的实验门禁并实际启用后，再迁入 `math/active.md`。
- 只有被否定、违反硬约束、明确排除、被替代或仅保留历史价值的内容才迁入 `math/archive.md`。暂时默认关闭不等于无使用潜力，不得仅因此放入 archive。
- 保留原 § 编号，同一推导只在一个主分册维护；父节或子节状态不同可以标为“混合”，但不要重复复制正文。
- 新链接直接使用 `math/active.md`、`math/dev.md` 或 `math/archive.md` 的 `#sec-x.y` 锚点；不要再使用易漂移的 `math.md#L行号`。
- 新增或迁移章节后更新 [全量章节路由](math/section-index.md)；常用任务变化时同步更新本页。`math-L原行号` 只用于旧链接兼容，新章节使用稳定的 `sec-x.y`。
