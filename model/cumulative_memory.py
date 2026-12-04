"""增量记忆 M̄：跨 microbatch / 跨 step 的矩 (n, μ, C) 累积与查询。math.md §2.2.14。

设计要点（与 math.md 命题一一对应）：

- **M1（Chan 精确合并）**：window 尺度把 detach 后的历史矩与当前 microbatch 矩合并，等价于
  把历史样本与当前样本拼接后重算二阶矩，但只存 (n, μ, C) 而非全量样本 → 显存 O(d²)、与
  microbatch 数无关。Lean 验证见 ``CumulativeMemory.m1_matrix_gram``（M1d）。
- **M2（聚合量偏导局部性）**：:meth:`observe` 返回的合并矩中，历史 C/μ 恒 ``detach``，
  当前 microbatch 带梯度，故损失对当前聚合量的偏导不含历史原始样本，实际 X/参数梯度只
  回传当前块。这不保证梯度非零或满秩；同 step 内先前块已 detach，逐次部分窗口的梯度和
  也不等于最终完整窗口联合损失的梯度。Lean 验证见 ``CumulativeMemory.m2_grad_wrt_mB``。
- **M3（小 batch 不退化）**：B=1 下 window 累积到 B_eff 后才估二阶矩；协方差的 (n−1) 分母
  在 n≥2 才非平凡，单样本时 C≡0 → 协方差损失=0（不误导）、方差损失取 relu(1−0)=1（推动铺开）。
- **M4（eval 旁路）**：非训练时 observe 只返回当前 microbatch 矩、不读不写历史。
- **§2.2.14.3 矩阵 EMA**：ema 尺度用带 Chan 交叉项 δδᵀ 的指数遗忘合并（α=1 退化为瞬时），
  替代旧的逐维方差 EMA 缓冲 ``_ema_var_buf_*``。
- **Calib-R（§2.2.14.14）**：可选校准矩注入——外部可把新编码块的聚合矩经
  :meth:`set_calibration` 注入，observe 时与 window 历史一同（detach）合并。CR1 的
  “全量重算”只适用于同一表示映射下的两块；旧编码器 calib 与当前 window 合并只是异构
  摘要混合，不保证整个 calib 反映当前编码器，也不保证“永不陈旧”。CR2 是限定标量
  witness。Lean 验证见 ``CalibrationRefresh``。

本类是纯对象（非 ``nn.Module``）：矩是统计量、不参与梯度，不入模型 ``state_dict``，
由 train.py 显式在 checkpoint 的 ``memory_bank`` 键下以 fp32 落盘 / 恢复。
"""

import torch


# v2：每个 space 保存格式版本，每个非空槽保存 M3/M4 完整度。
# v1 及更早状态没有这些信息，不能通过补零伪装成精确高阶矩。
MEMORY_FORMAT_VERSION = 2


class IncompleteHigherMomentsError(ValueError):
    """非空记忆块缺少可信 M3/M4，继续 Pébay 合并会产生伪精确结果。"""


__all__ = ["CumulativeMemoryBank", "IncompleteHigherMomentsError", "aggregate",
           "chan_merge", "chan_merge_higher", "var_from_moments", "cov_from_moments",
           "gauss_from_moments", "spectral_from_moments", "higher_order_from_moments"]


def aggregate(x):
    """x: [N, D] → (n, μ, C, M3, M4)，内部统一使用 fp32。

    C 为未缩放居中 Gram (x−μ)ᵀ(x−μ)；M3/M4 为**边际**未缩放中心矩的求和
    （math.md §2.2.14.8，Lean `m3On`/`m4On`）：M3_j = Σ_i (x_ij−μ_j)³，
    M4_j = Σ_i (x_ij−μ_j)⁴，均为 [D]。M2 边际即 C.diagonal()，不单独存。

    x 带梯度时，fp32 转换仍可把梯度回传到原 dtype 的 x；n 是常量张量。
    bf16 下直接求 mean/gram 会出现 n 与中心矩显著量化误差，因此不能沿用输入 dtype。
    """
    x = x.reshape(-1, x.size(-1))
    xf = x.float()
    n = torch.tensor(float(xf.size(0)), device=x.device, dtype=torch.float32)
    mu = xf.mean(dim=0)
    xc = xf - mu
    C = xc.t() @ xc
    M3 = (xc * xc * xc).sum(dim=0)
    M4 = (xc * xc * xc * xc).sum(dim=0)
    return n, mu, C, M3, M4


def chan_merge(ns, mus, Cs, nb, mub, Cb):
    """Chan 精确合并两组矩 (ns, μs, Cs) 与 (nb, μb, Cb) → (n, μ, C)。

    对应 math.md §2.2.14.1 (M1d)：C = Cs + Cb + (ns·nb/n)·δδᵀ，δ = μs − μb。
    不做 detach，梯度按输入透传——调用方负责把历史侧 detach。
    """
    n = ns + nb
    denom = n.clamp_min(torch.tensor(1.0, device=n.device, dtype=n.dtype))
    mu = (ns * mus + nb * mub) / denom
    delta = mus - mub                              # [D]
    cross = (ns * nb / denom) * (delta.unsqueeze(1) * delta.unsqueeze(0))  # δδᵀ [D,D]
    C = Cs + Cb + cross
    return n, mu, C


def chan_merge_higher(ns, mus, Cs, M3s, M4s, nb, mub, Cb, M3b, M4b):
    """Chan 精确合并两组矩到三阶 / 四阶边际中心矩（math.md §2.2.14.8 A2，
    Lean `a2_m3_batch_welford` / `a2_m4_batch_welford`，无 sorry）。

    输入 (ns, μs, Cs, M3s, M4s) 与 (nb, μb, Cb, M3b, M4b) → (n, μ, C, M3, M4)。
    M2 边际由各自 C 的对角元给出（不单独传）。δ = μs − μb，N = ns + nb：

      M3 = M3s+M3b + (3δ/N)(nb·M2s − ns·M2b) + δ³·ns·nb·(nb−ns)/N²
      M4 = M4s+M4b + (4δ/N)(nb·M3s − ns·M3b) + (6δ²/N²)(nb²·M2s + ns²·M2b)
                                                 + δ⁴·ns·nb·(ns²−ns·nb+nb²)/N³

    不做 detach，梯度按输入透传——调用方负责把历史侧 detach（M2 高阶：梯度只
    回传当前 microbatch，Lean AllOrdersMoment `mk_aggregate_invariance`）。
    任一侧 n=0 时该侧 M2/M3/M4=0，公式逐字退化为另一侧（安全）。
    """
    n, mu, C = chan_merge(ns, mus, Cs, nb, mub, Cb)
    denom = n.clamp_min(torch.tensor(1.0, device=n.device, dtype=n.dtype))
    delta = mus - mub                              # [D]
    M2s = Cs.diagonal()                            # [D] 边际二阶求和
    M2b = Cb.diagonal()
    d2 = delta * delta
    M3 = (M3s + M3b
          + (3.0 * delta / denom) * (nb * M2s - ns * M2b)
          + d2 * delta * ns * nb * (nb - ns) / (denom * denom))
    ns2, nb2 = ns * ns, nb * nb
    M4 = (M4s + M4b
          + (4.0 * delta / denom) * (nb * M3s - ns * M3b)
          + (6.0 * d2 / (denom * denom)) * (nb2 * M2s + ns2 * M2b)
          + d2 * d2 * ns * nb * (ns2 - ns * nb + nb2) / (denom * denom * denom))
    return n, mu, C, M3, M4


def _ema_merge(ne, mue, Ce, nb, mub, Cb, alpha):
    """§2.2.14.3 指数遗忘矩合并：把旧矩 (ne,μe,Ce) 权重 (1−α)、新矩 (nb,μb,Cb) 权重 α
    用 Chan 交叉项合并。α=1 → 直接取新矩（瞬时估计）。"""
    alpha = float(alpha)
    if alpha >= 1.0 or ne.item() == 0:
        return nb.clone(), mub.clone(), Cb.clone()
    wa = 1.0 - alpha
    n = wa * ne + alpha * nb
    denom = n.clamp_min(torch.tensor(1.0, device=n.device, dtype=n.dtype))
    mu = (wa * ne * mue + alpha * nb * mub) / denom
    delta = mue - mub
    cross = (wa * alpha * ne * nb / denom) * (delta.unsqueeze(1) * delta.unsqueeze(0))
    C = wa * Ce + alpha * Cb + cross
    return n, mu, C


def _ema_merge_higher(ne, mue, Ce, M3e, M4e, nb, mub, Cb, M3b, M4b, alpha):
    """高阶版 EMA 合并（与 :func:`_ema_merge` 同口径）：把旧矩权重 (1−α)、新矩 α，
    两侧矩先缩放到有效计数（旧 C/M3/M4 ×wa、新 ×α），再走精确 Pébay 合并。α=1 或旧为空
    → 直接取新矩。"""
    alpha = float(alpha)
    if alpha >= 1.0 or ne.item() == 0:
        return nb.clone(), mub.clone(), Cb.clone(), M3b.clone(), M4b.clone()
    wa = 1.0 - alpha
    return chan_merge_higher(wa * ne, mue, wa * Ce, wa * M3e, wa * M4e,
                             alpha * nb, mub, alpha * Cb, alpha * M3b, alpha * M4b)


# —— 从矩还原反塌缩损失（A 类：矩型，可由 M̄ 精确还原；与旧批级估计数值一致）——

def var_from_moments(n, C, tau=1.0):
    """逐维方差下界 hinge：mean_j relu(τ − σ_j)，σ_j = sqrt(C_jj / n)（population）。

    τ=1（默认）即 VICReg 方差约束（§2.2.4(b)）；τ 可配时复用为 L_esc 逃逸损失（§2.2.8.3），
    与 align_var 同口径——二者是同一个 hinge，仅阈值不同，故共享 σ 计算（std_from_moments）与
    relu(τ−σ) 逻辑，避免重复实现 / 重复求 σ。σ=0 时 sqrt 反向导数 → inf 的防护由
    std_from_moments 的 eps=1e-6 统一承担（var≥1 无影响；var≈0 时 relu(τ−√ε)≈τ，仅截断导数到 1/(2√ε)）。
    """
    std = std_from_moments(n, C)
    return torch.nn.functional.relu(tau - std).mean()


def cov_from_moments(n, C):
    """VICReg 协方差约束：sum_{i≠j} cov_ij² / d，cov = C / (n−1)（匹配旧 covariance_loss 的 /(N−1)）。"""
    d = C.size(0)
    cov = C / (n - 1.0).clamp_min(torch.tensor(1.0, device=n.device, dtype=n.dtype))
    off = cov - torch.diag(cov.diagonal())
    return (off * off).sum() / d


def gauss_from_moments(n, C):
    """分布正则：mean_j (σ_j² − 1)²，σ_j² = C_jj / n（匹配旧 gauss_penalty）。"""
    var = C.diagonal() / n.clamp_min(torch.tensor(1.0, device=n.device, dtype=n.dtype))
    return ((var - 1.0) * (var - 1.0)).mean()


def std_from_moments(n, C, eps=1e-6):
    """逐维标准差 σ_j = sqrt(C_jj / n)（population，与 var_from_moments 同口径）。

    加 eps 防止 σ=0（塌缩）时 sqrt 反向导数 → inf（与 var_from_moments 一致）；
    供反塌缩逃逸损失 L_esc（math.md §2.2.8.3）取 σ，返回 (d,) 张量，带 C 的梯度。
    """
    var = C.diagonal() / n.clamp_min(torch.tensor(1.0, device=n.device, dtype=n.dtype))
    return (var.clamp_min(0.0) + eps).sqrt()


def spectral_from_moments(n, C, kind="gauss", eps=1e-6):
    """谱势损失 ``mean_i rho(lambda_i(C/n))``（math.md §2.2.10）。

    2026-12-04 修正为总体协方差 ``C/n``，与 var/gauss 一致；均值版零集见 Lean
    ``meanGaussSpectralPenalty_zero_iff_isotropic``。logdet 零点不唯一；
    标量谱导数不等于 X/编码器梯度，训练逃逸仍需单独验证。

    三种 kind：gauss/square 与 bures 对应已验证的谱势；logdet 的零点不唯一。
    M2 梯度局部性保持：历史矩 detach，当前 block 的梯度按各自路径回传。
    gauss 走 Frobenius 恒等式，不经 eigvalsh；bures/logdet 仍走特征分解。
    d<2 或 n<2 时返回 0，与小 batch 旁路一致。
    """
    d = C.size(0)
    zero = C.sum() * 0.0  # 保持 device/dtype 的零损失
    if d < 2:
        return zero
    denom = n.clamp_min(torch.tensor(1.0, device=n.device, dtype=n.dtype))
    if n.item() < 2.0:
        # 与 escape/cov 的小 batch 旁路一致；不把单样本 C=0 当作有效协方差估计。
        return zero
    cov = C / denom
    cov = 0.5 * (cov + cov.t())                       # 对称化，消除数值误差
    if kind == "gauss":
        # math.md §2.2.10.4 / Lean mean_gaussSpectral_eq_frobenius：
        # (1/d) Σ(λ_i−1)² = (1/d)‖C/n−I‖_F²。同一函数的代数重写，
        # 保留总体协方差口径、1/d 均值和 M2 梯度局部性，不做 eigvalsh。
        eye = torch.eye(d, device=cov.device, dtype=cov.dtype)
        return (cov - eye).square().sum() / d
    in_dtype = cov.dtype
    # CUDA 未实现 bf16/fp16 的 linalg_eigh kernel（NotImplementedError: linalg_eigh_cuda）：
    # eigh 前强制 fp32（align 维 d≤1024，单次 eigh 开销可忽略），结果转回原 dtype。
    # 数学契约不变（仅数值精度提升），M2 梯度局部性仍成立：梯度经 to(in_dtype) 回传 cov_f→cov。
    cov_f = cov.float() if cov.dtype in (torch.bfloat16, torch.float16) else cov
    eigs = torch.linalg.eigvalsh(cov_f).to(in_dtype)  # 不预加 epsI，保持 C/n=I 的精确零点
    if kind == "bures":
        pen = (eigs.clamp_min(eps).sqrt() - 1.0) ** 2
    elif kind == "logdet":
        pen = -eigs.clamp_min(eps).log()
    else:
        raise ValueError(f"unknown spectral kind: {kind} (expected gauss|bures|logdet)")
    return pen.mean()


def higher_order_from_moments(n, M4, eps=1e-8):
    """边际四阶矩（峰度）残差：mean_j (M4_j/n − 3)²，n<2 时旁路为 0。

    M4 为边际未缩放四阶中心矩求和 [D]（math.md §2.2.14.8 A3/A5，Lean
    `kurtosisResidual`：Σ_j (m4_j − 3)²，其中 m4_j = M4_j/n）。目标 3 = 标准正态
    𝔼[z⁴]，与 gauss/cov 的 σ²→1 目标一致，同属各向同性 𝒩(0,I) 目标族。

    n=1 时中心矩恒为 0，未门控公式会产生与数据无关的固定 9/d 伪惩罚；因此仅在
    n≥2 时计算。该门控不改变 n≥2 的 A3/A4 零集与非负性（Lean
    `gatedHigherOrderResidual_small_sample_zero` / `_eq_ungated` / `_nonneg`）。
    n=0 时同样旁路，避免无观测窗口除零；eps 仅保护 n≥2 分支的数值除法。

    用 mean（除以 d）而非 Lean 的 sum，仅差正因子 1/d：A4 的非负 / 零集 / 单侧
    严格正性在正缩放下逐字保持；mean 口径与 gauss/cov/spectral 一致，便于权重
    调参。M2 边际（C.diagonal()）已由 gauss/cov 覆盖 σ²→1，本项专门闭合 M6 的
    边际四阶缺口，二者叠加而非互替（math.md §2.2.14.8 诚实边界）。
    """
    n_safe = n.clamp_min(eps)
    m4 = M4 / n_safe                     # [D] 边际均值四阶中心矩
    # 乘性门控而非 n.item() 分支：避免每个 microbatch 的 GPU→CPU 同步，并保持
    # torch.compile 图结构稳定。n<2 时前向严格为 0，M4 梯度也为 0。
    valid = (n >= 2.0).to(dtype=M4.dtype)
    return valid * ((m4 - 3.0) ** 2).mean()


class CumulativeMemoryBank:
    """M̄：按 (modality, space) 索引的增量矩记忆。

    每个条目维护四套尺度的 (n, μ, C, M3, M4)（float32，与权重精度解耦）：
    M3/M4 为**边际**未缩放中心矩求和 [D]（math.md §2.2.14.8 方向 A，Lean a1–a4 已证，
    无 sorry）；M2 边际由 C.diagonal() 给出，不单独存。
      - ``window``：精确 Chan 累积，每个 optimizer step 由 :meth:`reset_window` 清空
        （替换旧 ``_ac_buf_*`` 拼接对 var/cov/gauss 的矩估计）。
      - ``ema_fast`` / ``ema_slow``：跨 step 持久的双时间常数矩 EMA（math.md §2.2.14.3 / DS；
        替换旧 ``_ema_var_buf_*``）。α_f 大→跟当前、α_s 小→锚长期；Δ=σ_fast−σ_slow 是漂移信号。
        两者都回退到 mbar_ema_alpha（=1 瞬时）时 fast==slow、Δ≡0，等价旧单一 ema，向后兼容。
      - ``calib``：可选校准集新鲜聚合矩（Calib-R；为空时不参与）。
    """

    _FIELDS = ("n", "mu", "C", "M3", "M4")

    def __init__(self, cfg):
        self.cfg = cfg
        self.enabled = bool(getattr(cfg, "mbar_enabled", True))
        base = float(getattr(cfg, "mbar_ema_alpha", 1.0))
        # 双时间常数（DS）：fast/slow 各自 α；=0 回退 base（默认 =1 瞬时 → 两者相等 → 旧行为）。
        fa = float(getattr(cfg, "mbar_ema_fast_alpha", 0.0))
        sa = float(getattr(cfg, "mbar_ema_slow_alpha", 0.0))
        self.ema_alpha = base                 # 保留字段供外部/旧代码读取
        self.ema_fast_alpha = fa if fa > 0.0 else base
        self.ema_slow_alpha = sa if sa > 0.0 else base
        self._entries = {}        # (modality, space) -> {scale_field: Tensor}
        self._pending_ema = {}    # (modality, space) -> 本 step 待提交五元组（不序列化）
        self._device = None

    # ---------- 内部：条目管理 ----------

    def _key(self, modality, space):
        return (str(modality), str(space))

    def _ensure(self, key, D, device):
        ent = self._entries.get(key)
        if ent is None:
            ent = {}
            ent["format_version"] = torch.tensor(
                MEMORY_FORMAT_VERSION, device=device, dtype=torch.int64)
            for scale in ("window", "ema_fast", "ema_slow", "calib"):
                ent[f"{scale}_n"] = torch.zeros((), device=device, dtype=torch.float32)
                ent[f"{scale}_mu"] = torch.zeros(D, device=device, dtype=torch.float32)
                ent[f"{scale}_C"] = torch.zeros(D, D, device=device, dtype=torch.float32)
                ent[f"{scale}_M3"] = torch.zeros(D, device=device, dtype=torch.float32)
                ent[f"{scale}_M4"] = torch.zeros(D, device=device, dtype=torch.float32)
                # 空槽的 M3/M4=0 是已知精确值；只有非空槽需要外部提供完整高阶状态。
                ent[f"{scale}_higher_valid"] = torch.tensor(
                    True, device=device, dtype=torch.bool)
            self._entries[key] = ent
            self._device = device
        return ent

    def _slot(self, ent, scale):
        return ent[f"{scale}_n"], ent[f"{scale}_mu"], ent[f"{scale}_C"]

    def _set_slot(self, ent, scale, n, mu, C):
        ent[f"{scale}_n"] = n.to(torch.float32)
        ent[f"{scale}_mu"] = mu.to(torch.float32)
        ent[f"{scale}_C"] = C.to(torch.float32)

    # 边际高阶矩（方向 A）：与三元组 slot 分离存取，避免扰动 query_ema / health_diagnostics 的旧解包。
    def _slot_higher(self, ent, scale):
        return ent[f"{scale}_M3"], ent[f"{scale}_M4"]

    def _set_slot_higher(self, ent, scale, M3, M4, valid=True):
        ent[f"{scale}_M3"] = M3.to(torch.float32)
        ent[f"{scale}_M4"] = M4.to(torch.float32)
        ent[f"{scale}_higher_valid"] = torch.tensor(
            bool(valid), device=M3.device, dtype=torch.bool)

    def _require_higher_valid(self, ent, scale, modality, space):
        """非空槽的高阶状态必须可信；空槽的零矩是定义上精确的。"""
        n = ent[f"{scale}_n"]
        valid = bool(ent[f"{scale}_higher_valid"].item())
        if float(n.detach()) != 0.0 and not valid:
            raise IncompleteHigherMomentsError(
                f"memory_bank[{modality}::{space}::{scale}] n={float(n):g}>0 "
                "但 M3/M4 不完整；拒绝以零或旧值继续 Pébay 合并。"
                "请重新聚合/注入完整 M3/M4，或清空该非空槽。")

    # ---------- 对外：观测与查询 ----------

    def observe(self, modality, space, x, training=True, use_history=True):
        """合并历史矩（window + calib，全部 detach）与当前 microbatch x（带梯度）。

        返回 (n, μ, C, M3, M4) 供矩型反塌缩损失计算；梯度只回传 x（M2 高阶：
        历史侧全 detach，当前 microbatch 带梯度，Lean `mk_aggregate_invariance`）。
        M3/M4 为历史⊕当前合并矩的边际高阶（math.md §2.2.14.8）。
        同时把 detach(x) 提交给 window（Chan/Pébay）与 ema（指数遗忘）尺度。

        - ``training=False``（M4 eval 旁路）：只返回 x 自身矩，不读不写历史。
        - ``use_history=False``：退回 per-microbatch 矩（单因子对照用，等价旧 ``psi_h_ac_buffer=False``），
          但仍提交 ema（保持跨 step 估计连续）。
        """
        nb, mub, Cb, M3b, M4b = aggregate(x)
        key = self._key(modality, space)

        # resume 载入的矩可能在 CPU 上：首次 observe 时整体迁到 x.device
        if self._device is None or str(self._device) != str(x.device):
            self.to(x.device)

        # DDP 下启用历史的空间使用全局当前 microbatch 矩；显式关闭 history
        # 的单因子对照保持 rank-local，不改变实验语义。
        if self.enabled and training and use_history:
            nb, mub, Cb, M3b, M4b = self.merge_current_for_ddp(
                nb, mub, Cb, M3b, M4b)

        if (not self.enabled) or (not training) or (not use_history):
            # 旁路：损失用当前 microbatch 矩；仍把 detach 矩喂给 ema（若训练中），保持估计连续。
            if training and self.enabled:
                self._ensure(key, Cb.size(0), x.device)
                self._accumulate_pending_ema(key, nb.detach(), mub.detach(), Cb.detach(),
                                             M3b.detach(), M4b.detach())
            return nb, mub, Cb, M3b, M4b

        ent = self._ensure(key, Cb.size(0), x.device)

        # 历史 = calib ⊕ window（都 detach）。calib 优先（CR：新鲜历史），window 补充同 step 累积。
        hn, hmu, hC, hM3, hM4 = self._merged_history(ent, modality, space)

        if hn.item() == 0:
            n, mu, C, M3, M4 = nb, mub, Cb, M3b, M4b
        else:
            n, mu, C, M3, M4 = chan_merge_higher(
                hn, hmu, hC, hM3, hM4, nb, mub, Cb, M3b, M4b)

        # window 供同一 optimizer step 的后续 microbatch 使用；EMA 在 step 末
        # 由 commit_step_ema 统一提交一次，使 α 的时间单位是 optimizer step。
        self._commit_window(key, nb.detach(), mub.detach(), Cb.detach(),
                            M3b.detach(), M4b.detach())
        self._accumulate_pending_ema(key, nb.detach(), mub.detach(), Cb.detach(),
                                     M3b.detach(), M4b.detach())
        return n, mu, C, M3, M4

    def _merged_history(self, ent, modality="?", space="?"):
        """把 calib 与 window 两个 detach 聚合矩（含边际高阶）合并为单一历史矩。"""
        self._require_higher_valid(ent, "calib", modality, space)
        self._require_higher_valid(ent, "window", modality, space)
        cn, cmu, cC = self._slot(ent, "calib")
        cM3, cM4 = self._slot_higher(ent, "calib")
        wn, wmu, wC = self._slot(ent, "window")
        wM3, wM4 = self._slot_higher(ent, "window")
        cn0, wn0 = cn.item() == 0, wn.item() == 0
        if cn0 and wn0:
            return cn, cmu, cC, cM3, cM4  # 全零
        if cn0:
            return wn.detach(), wmu.detach(), wC.detach(), wM3.detach(), wM4.detach()
        if wn0:
            return cn.detach(), cmu.detach(), cC.detach(), cM3.detach(), cM4.detach()
        return chan_merge_higher(cn.detach(), cmu.detach(), cC.detach(),
                                 cM3.detach(), cM4.detach(),
                                 wn.detach(), wmu.detach(), wC.detach(),
                                 wM3.detach(), wM4.detach())

    def query_ema(self, modality, space, scale="slow"):
        """返回指定 EMA 尺度的 (n, μ, C)（detach）；scale ∈ {fast, slow}，默认 slow（旧行为兼容）。

        供需要 EMA 矩的诊断或后续损失使用；Adapt-M5 健康诊断走 health_diagnostics。无则 None。
        """
        ent = self._entries.get(self._key(modality, space))
        if ent is None:
            return None
        field = "ema_slow" if scale == "slow" else "ema_fast"
        n, mu, C = self._slot(ent, field)
        if n.item() == 0:
            return None
        return n.detach(), mu.detach(), C.detach()

    @staticmethod
    def _per_dim_std(n, C):
        """从 (n, C) 算每维标准差 σ_j = sqrt(C_jj / n)（population，与 var_from_moments 同口径）。"""
        v = (C.diagonal() / n.clamp_min(torch.tensor(1.0, device=n.device, dtype=C.dtype))).clamp_min(0.0)
        return v.sqrt()

    def health_diagnostics(self, modality, space):
        """Adapt-M5 健康诊断（math.md §2.2.14.11）：返回 (def_m, Δ_m) 两个 python float。

        - ``def_m`` = mean_j relu(1 − σ_j^slow)：slow 尺度的方差赤字，只是诊断量。
        - ``Δ_m`` = mean(σ^fast) − mean(σ^slow)：启发式尺度差，不是已证明的漂移方向证书。
          DS-1/DS-2 只覆盖同一标量观测的普通 EMA；这里还含矩阵 Chan 合并的均值差项、
          C/n 与平方根，故一般塌缩不保证 Δ<0，无漂移加噪声也不保证 Δ 精确趋 0。
        两者均从 detach 的 EMA 读出，故由此算出的 λ_m 不带梯度，只缩放损失幅度。
        slow 尚未累积（n==0）时返回 None（调用方应退化为 λ_min 保 M5）。
        """
        ent = self._entries.get(self._key(modality, space))
        if ent is None:
            return None
        sn, _, sC = self._slot(ent, "ema_slow")
        if sn.item() == 0:
            return None
        std_s = self._per_dim_std(sn.detach(), sC.detach())
        def_m = torch.nn.functional.relu(1.0 - std_s).mean().item()
        fn, _, fC = self._slot(ent, "ema_fast")
        if fn.item() == 0:
            delta_m = 0.0
        else:
            std_f = self._per_dim_std(fn.detach(), fC.detach())
            delta_m = (std_f.mean() - std_s.mean()).item()
        return def_m, delta_m

    # ---------- 提交 ----------

    def _commit_window(self, key, nb, mub, Cb, M3b, M4b):
        ent = self._entries[key]
        ns, mus, Cs = self._slot(ent, "window")
        M3s, M4s = self._slot_higher(ent, "window")
        if ns.item() == 0:
            n, mu, C = nb.clone(), mub.clone(), Cb.clone()
            M3, M4 = M3b.clone(), M4b.clone()
        else:
            self._require_higher_valid(ent, "window", "?", "?")
            n, mu, C, M3, M4 = chan_merge_higher(ns, mus, Cs, M3s, M4s,
                                                 nb, mub, Cb, M3b, M4b)
        self._set_slot(ent, "window", n, mu, C)
        self._set_slot_higher(ent, "window", M3, M4, valid=True)

    def _accumulate_pending_ema(self, key, nb, mub, Cb, M3b, M4b):
        """累积同一 optimizer step 内各 microbatch 的当前矩（不更新 EMA）。"""
        pending = self._pending_ema.get(key)
        if pending is None:
            self._pending_ema[key] = (nb.clone(), mub.clone(), Cb.clone(),
                                      M3b.clone(), M4b.clone())
        else:
            self._pending_ema[key] = chan_merge_higher(*pending, nb, mub, Cb, M3b, M4b)

    def commit_step_ema(self):
        """每个 optimizer step 末把本 step 的合并矩提交 fast/slow EMA 一次。"""
        if not self.enabled:
            self._pending_ema = {}
            return
        for key, values in list(self._pending_ema.items()):
            nb, mub, Cb, M3b, M4b = values
            ent = self._ensure(key, Cb.size(0), Cb.device)
            for scale, alpha in (("ema_fast", self.ema_fast_alpha),
                                 ("ema_slow", self.ema_slow_alpha)):
                self._require_higher_valid(ent, scale, key[0], key[1])
                ne, mue, Ce = self._slot(ent, scale)
                M3e, M4e = self._slot_higher(ent, scale)
                n, mu, C, M3, M4 = _ema_merge_higher(
                    ne, mue, Ce, M3e, M4e, nb, mub, Cb, M3b, M4b, alpha)
                self._set_slot(ent, scale, n, mu, C)
                self._set_slot_higher(ent, scale, M3, M4, valid=True)
        self._pending_ema = {}

    def _commit_ema(self, key, nb, mub, Cb, M3b, M4b):
        """兼容旧调用：立即提交一次 EMA；训练循环应使用 step 级 commit。"""
        self._pending_ema.pop(key, None)
        self._accumulate_pending_ema(key, nb, mub, Cb, M3b, M4b)
        self.commit_step_ema()

    # ---------- Calib-R：校准集刷新 ----------

    def set_calibration(self, modality, space, n, mu, C, M3=None, M4=None):
        """注入完整校准集聚合矩（Calib-R），不接受非空高阶状态缺省。

        ``n>0`` 时必须同时提供由同一批样本、同一表示映射聚合出的 M3/M4；它们无法由
        (n, μ, C) 恢复。只有 ``n=0`` 的空槽允许省略并写入已知的零高阶矩。
        """
        key = self._key(modality, space)
        ent = self._ensure(key, C.size(0), C.device)
        D = C.size(0)
        n_value = float(n.detach().cpu())
        if n_value < 0 or not torch.isfinite(n.detach()).all():
            raise ValueError(f"calib[{modality}::{space}] n 必须是非负有限值，得到 {n}")
        if n_value > 0 and (M3 is None or M4 is None):
            missing = [name for name, value in (("M3", M3), ("M4", M4)) if value is None]
            raise IncompleteHigherMomentsError(
                f"calib[{modality}::{space}] n={n_value:g}>0，缺少 {', '.join(missing)}；"
                "禁止以零代替未知高阶矩。请先 aggregate 同一批样本并显式传入完整 M3/M4。")
        if M3 is None:
            M3 = torch.zeros(D, device=C.device, dtype=torch.float32)
        if M4 is None:
            M4 = torch.zeros(D, device=C.device, dtype=torch.float32)
        for name, value in (("mu", mu), ("C", C), ("M3", M3), ("M4", M4)):
            if value.numel() and not torch.isfinite(value.detach()).all():
                raise ValueError(f"calib[{modality}::{space}] {name} 含 NaN/Inf")
        if M3.shape != (D,) or M4.shape != (D,):
            raise ValueError(
                f"calib[{modality}::{space}] M3/M4 必须为 [{D}]，"
                f"得到 {tuple(M3.shape)} / {tuple(M4.shape)}")
        self._set_slot(ent, "calib", n.detach(), mu.detach(), C.detach())
        self._set_slot_higher(ent, "calib", M3.detach(), M4.detach(), valid=True)

    def clear_calibration(self, modality=None, space=None):
        for k, ent in self._entries.items():
            if (modality is None or k[0] == modality) and (space is None or k[1] == space):
                D = ent["calib_mu"].numel()
                dev = ent["calib_mu"].device
                ent["calib_n"] = torch.zeros((), device=dev, dtype=torch.float32)
                ent["calib_mu"] = torch.zeros(D, device=dev, dtype=torch.float32)
                ent["calib_C"] = torch.zeros(D, D, device=dev, dtype=torch.float32)
                ent["calib_M3"] = torch.zeros(D, device=dev, dtype=torch.float32)
                ent["calib_M4"] = torch.zeros(D, device=dev, dtype=torch.float32)
                ent["calib_higher_valid"] = torch.tensor(True, device=dev, dtype=torch.bool)

    # ---------- step / device / checkpoint ----------

    def reset_window(self, modality=None, space=None):
        """清空指定（或全部）window 尺度矩。每个 optimizer step 开始调用。"""
        for k, ent in self._entries.items():
            if (modality is None or k[0] == modality) and (space is None or k[1] == space):
                D = ent["window_mu"].numel()
                dev = ent["window_mu"].device
                ent["window_n"] = torch.zeros((), device=dev, dtype=torch.float32)
                ent["window_mu"] = torch.zeros(D, device=dev, dtype=torch.float32)
                ent["window_C"] = torch.zeros(D, D, device=dev, dtype=torch.float32)
                ent["window_M3"] = torch.zeros(D, device=dev, dtype=torch.float32)
                ent["window_M4"] = torch.zeros(D, device=dev, dtype=torch.float32)
                ent["window_higher_valid"] = torch.tensor(True, device=dev, dtype=torch.bool)

    def to(self, device):
        for ent in self._entries.values():
            for k in list(ent.keys()):
                ent[k] = ent[k].to(device)
        self._device = device
        return self

    def state_dict(self):
        out = {}
        for (mod, sp), ent in self._entries.items():
            prefix = f"{mod}::{sp}::"
            for field in ent:
                out[prefix + field] = ent[field].detach().cpu().clone()
        return out

    def load_state_dict(self, sd):
        """严格恢复 v2 记忆；不兼容缺少高阶完整度的 v1/旧 checkpoint。"""
        self._entries = {}
        self._pending_ema = {}
        if not sd:
            self._device = None
            return
        for full, val in sd.items():
            mod, sp, field = full.split("::", 2)
            self._entries.setdefault((mod, sp), {})[field] = val
        scales = ("window", "ema_fast", "ema_slow", "calib")
        for key, ent in self._entries.items():
            mod, sp = key
            version = ent.get("format_version")
            if version is None:
                raise IncompleteHigherMomentsError(
                    f"memory_bank[{mod}::{sp}] 缺少 format_version；"
                    f"当前仅支持 v{MEMORY_FORMAT_VERSION}，拒绝静默迁移旧高阶状态。")
            if int(version.item()) != MEMORY_FORMAT_VERSION:
                raise IncompleteHigherMomentsError(
                    f"memory_bank[{mod}::{sp}] format_version={int(version.item())}，"
                    f"需要 v{MEMORY_FORMAT_VERSION}；请重新生成记忆，不做补零兼容。")
            dims = [ent[f"{scale}_mu"].numel() for scale in scales
                    if f"{scale}_mu" in ent]
            if not dims:
                raise IncompleteHigherMomentsError(
                    f"memory_bank[{mod}::{sp}] 没有任何可用的 μ 状态")
            if len(set(dims)) != 1:
                raise RuntimeError(f"memory_bank {key} 的各尺度维度不一致: {dims}")
            D = dims[0]
            dev = next(v.device for v in ent.values() if torch.is_tensor(v))
            for scale in scales:
                required = [f"{scale}_n", f"{scale}_mu", f"{scale}_C",
                            f"{scale}_M3", f"{scale}_M4", f"{scale}_higher_valid"]
                missing = [name for name in required if name not in ent]
                n = ent.get(f"{scale}_n")
                is_empty = n is not None and float(n.detach()) == 0.0
                # n=0 时缺失的高阶零矩可由定义初始化；一旦槽非空，任何字段缺失都拒绝。
                if missing and not is_empty:
                    raise IncompleteHigherMomentsError(
                        f"memory_bank[{mod}::{sp}::{scale}] 缺少 {missing}；"
                        "非空旧状态不能以零或默认值补全。")
                ent.setdefault(f"{scale}_n", torch.zeros((), device=dev, dtype=torch.float32))
                ent.setdefault(f"{scale}_mu", torch.zeros(D, device=dev, dtype=torch.float32))
                ent.setdefault(f"{scale}_C", torch.zeros(D, D, device=dev, dtype=torch.float32))
                ent.setdefault(f"{scale}_M3", torch.zeros(D, device=dev, dtype=torch.float32))
                ent.setdefault(f"{scale}_M4", torch.zeros(D, device=dev, dtype=torch.float32))
                ent.setdefault(f"{scale}_higher_valid",
                               torch.tensor(True, device=dev, dtype=torch.bool))
                self._require_higher_valid(ent, scale, mod, sp)
                for suffix in ("n", "mu", "C", "M3", "M4"):
                    value = ent[f"{scale}_{suffix}"]
                    if not torch.isfinite(value).all():
                        raise ValueError(
                            f"memory_bank[{mod}::{sp}::{scale}_{suffix}] 含 NaN/Inf")
        if self._entries:
            self._device = next(iter(next(iter(self._entries.values())).values())).device

    def merge_current_for_ddp(self, n, mu, C, M3, M4, process_group=None):
        """把各 rank 的当前 microbatch 矩精确合并为全局矩。

        五个张量 flatten 后用一次 all_gather 收集，再用完整
        :func:`chan_merge_higher` 补均值差的组间项。本 rank 使用原始（可微）
        输入，其他 rank 使用 detach 副本，因此梯度只回传当前 rank 的当前样本。
        """
        dist = torch.distributed
        if not dist.is_available() or not dist.is_initialized():
            return n, mu, C, M3, M4
        world = dist.get_world_size(group=process_group)
        rank = dist.get_rank(group=process_group)
        # 各 rank 的有效 token 数可能不同（文本 pad），但 C/M3/M4 维度一致；
        # 标量 n 在 flatten 后也必须等长，因此统一 reshape 为 [1]。
        n = n.reshape(1)
        shapes = [n.shape, mu.shape, C.shape, M3.shape, M4.shape]
        nums = [t.numel() for t in (n, mu, C, M3, M4)]
        flat = torch.cat([t.detach().reshape(-1) for t in (n, mu, C, M3, M4)])
        chunks = [torch.empty_like(flat) for _ in range(world)]
        dist.all_gather(chunks, flat, group=process_group)

        def unpack(tensor, index):
            start = sum(nums[:index])
            value = tensor[start:start + nums[index]]
            return value.reshape(shapes[index])

        total = None
        for r in range(world):
            if r == rank:
                rn, rmu, rC, rM3, rM4 = n, mu, C, M3, M4
            else:
                rn = unpack(chunks[r], 0)
                rmu = unpack(chunks[r], 1)
                rC = unpack(chunks[r], 2)
                rM3 = unpack(chunks[r], 3)
                rM4 = unpack(chunks[r], 4)
            if total is None:
                total = (rn, rmu, rC, rM3, rM4)
            else:
                total = chan_merge_higher(*total, rn, rmu, rC, rM3, rM4)
        return total

    def merge_for_ddp(self, process_group=None):
        """兼容旧调用：合并已有 window 矩。

        注意：训练路径已在每次 observe 时合并当前 microbatch，并把同一全局矩
        累积进 window，通常**不需要**再调用本方法，否则会重复计入组间项。
        EMA/calib 不在此合并：各 rank 已提交相同的全局 EMA 更新。
        """
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return
        for ent in self._entries.values():
            n, mu, C = self._slot(ent, "window")
            M3, M4 = self._slot_higher(ent, "window")
            gn, gmu, gC, gM3, gM4 = self.merge_current_for_ddp(
                n, mu, C, M3, M4, process_group=process_group)
            self._set_slot(ent, "window", gn, gmu, gC)
            self._set_slot_higher(ent, "window", gM3, gM4)
