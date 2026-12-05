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
# v3：token 槽额外持久化序列内 Gram W 与非空序列数 G，供只读 W/B 诊断；
#     旧状态无法从总 C 反推 W/G，不能补零后称为精确序列分解。
MEMORY_FORMAT_VERSION = 3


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
    if xf.size(0) == 0:
        # 空当前块仍需参与 DDP all_gather/Chan 合并；返回连接 x 的精确零矩，
        # 不计算 mean（NaN），也不伪造 n=1 的零向量。
        zero = xf.sum() * 0.0
        d = xf.size(-1)
        return (n, zero.expand(d), zero.expand(d, d),
                zero.expand(d), zero.expand(d))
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
    elif kind == "logsq":
        # DEV §2.2.11.2-L：ρ=(log max(λ,eps))²。λ≤eps 时为常数，
        # 拼接点不可微、clamp 内部梯度为零；不声称排除精确零空间。
        log_eps = float(eps)
        if not log_eps > 0.0:
            raise ValueError("logsq requires eps > 0")
        pen = eigs.clamp_min(log_eps).log().square()
    else:
        raise ValueError(f"unknown spectral kind: {kind} (expected gauss|bures|logdet|logsq)")
    return pen.mean()


def rank_adaptive_spectral_from_moments(n, C, r=None, eps=1e-12):
    """在至多 ``r`` 个可估计方向上比较协方差与单位谱（默认关闭的实验目标）。

    令 Σ=C/n、T=tr Σ、S=||Σ||_F²、r=min(max(n-1,0),d)，返回
    ``(S - 2T + r)/r``。当 r=d 时与 gauss 完全相同；当 r<d 时，它只要求
    r 个非零特征值为 1，不要求未观测的 d-r 个零特征值变成 1。

    对任意至多 r 个非零特征值的对称 PSD Σ，有
    ``L_r ≥ (T/r-1)² ≥ 0``；等号要求 S=T=r，即非零谱全为 1。
    r=0（n<2）时返回零损失、r=0、valid=False；r>0 但零迹时按公式
    返回 L_r=1、valid=False。调用方必须同时读取 r/valid，不能把损失值
    或零值解释为“满秩健康”。
    """
    d = C.size(0)
    zero = C.sum() * 0.0
    n_value = float(n.detach().cpu())
    r_value = min(max(int(n_value) - 1, 0), d) if r is None else int(r)
    if r_value <= 0 or d < 1:
        return zero, torch.tensor(0, device=C.device), False
    denom = n.clamp_min(torch.tensor(1.0, device=n.device, dtype=n.dtype))
    cov = 0.5 * (C / denom + (C / denom).t())
    trace = cov.diagonal().sum()
    frob_sq = cov.square().sum()
    loss = (frob_sq - 2.0 * trace + float(r_value)) / float(r_value)
    valid = bool(torch.isfinite(loss.detach()) and trace.detach() > eps)
    return loss, torch.tensor(r_value, device=C.device), valid


def excess_trace_energy_from_moments(n, C):
    """平均每维能量超过 1 的 hinge 平方；低于 1 时为零。

    输入 C 为未缩放居中 Gram，总体协方差为 C/n。只约束总能量膨胀，
    不要求各向同性，也不证明样本独立或编码器参数梯度非零。
    """
    d = C.size(0)
    if d < 1:
        return C.sum() * 0.0
    denom = n.clamp_min(torch.tensor(1.0, device=n.device, dtype=n.dtype))
    mean_energy = C.diagonal().sum() / denom / float(d)
    return (mean_energy - 1.0).clamp_min(0.0).square()


def higher_order_target(n, mode="plug_in"):
    """四阶目标及联合二阶—四阶优化是否可辨识。

    ``gaussian_plug_in`` 使用 3((n-1)/n)² 校正高斯 plug-in 的期望偏差；
    它不是通用无偏峰度，也不适用于相关 token 的 iid 高斯假设。
    n=2,3,4 时，在每维二阶中心矩为 1 的条件下不存在 m4=3，故返回
    ``joint_valid=False``；调用方必须门控默认四阶损失并记录原因。
    """
    n_value = float(n.detach().cpu()) if torch.is_tensor(n) else float(n)
    if n_value < 2:
        return 3.0, False, "INSUFFICIENT_N"
    target = (3.0 * ((n_value - 1.0) / n_value) ** 2
              if mode == "gaussian_plug_in" else 3.0)
    if n_value < 5:
        return target, False, "JOINT_TARGET_UNREACHABLE_N_LT_5"
    return target, True, "OK"


def higher_order_from_moments(n, M4, eps=1e-8, valid=None, target=3.0,
                              joint_gate=False):
    """边际四阶矩残差；``joint_gate=True`` 时 n<5 不施加冲突目标。

    默认 ``joint_gate=False`` 保留既有实验行为，但调用方应同时记录
    :func:`higher_order_target` 的不可达原因。新实验建议开启 joint gate，
    或使用 ``target='gaussian_plug_in'`` 对应的数值（由调用方传入）。
    ``valid`` 是高阶状态完整度的 0/1 张量；未知时必须为 0，不能把补零当真实矩。
    """
    n_safe = n.clamp_min(eps)
    m4 = M4 / n_safe
    gate = (n >= 2.0).to(dtype=M4.dtype)
    if joint_gate:
        gate = gate * (n >= 5.0).to(dtype=M4.dtype)
    if valid is not None:
        if not torch.is_tensor(valid):
            valid = torch.tensor(valid, device=M4.device)
        gate = gate * valid.to(device=M4.device, dtype=M4.dtype)
    return gate * ((m4 - float(target)) ** 2).mean()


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

    _FIELDS = ("n", "mu", "C", "M3", "M4", "higher_valid", "W", "G")
    _SCALES = ("window", "ema_fast", "ema_slow", "calib")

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
            for scale in self._SCALES:
                ent[f"{scale}_n"] = torch.zeros((), device=device, dtype=torch.float32)
                ent[f"{scale}_mu"] = torch.zeros(D, device=device, dtype=torch.float32)
                ent[f"{scale}_C"] = torch.zeros(D, D, device=device, dtype=torch.float32)
                ent[f"{scale}_M3"] = torch.zeros(D, device=device, dtype=torch.float32)
                ent[f"{scale}_M4"] = torch.zeros(D, device=device, dtype=torch.float32)
                # 只有 token 空间有“完整序列”组定义。W 是各序列以自身均值
                # 中心化后的组内 Gram 之和，G 是非空序列数；其他空间不分配它。
                if key[1] == "token":
                    ent[f"{scale}_W"] = torch.zeros(D, D, device=device, dtype=torch.float32)
                    ent[f"{scale}_G"] = torch.zeros((), device=device, dtype=torch.float32)
                    ent[f"{scale}_within_valid"] = torch.tensor(
                        True, device=device, dtype=torch.bool)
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

    def _higher_known(self, ent, scale):
        """空槽的零高阶矩已知；非空槽只有显式 valid 才能参与合并/损失。"""
        n = ent[f"{scale}_n"]
        valid = bool(ent[f"{scale}_higher_valid"].detach().item())
        return valid or float(n.detach()) == 0.0

    def _within_known(self, ent, scale):
        """token 非空槽必须有序列内 W/G 证据；空槽的零 W/G 是已知值。"""
        n = ent[f"{scale}_n"]
        valid = bool(ent[f"{scale}_within_valid"].detach().item())
        return valid or float(n.detach()) == 0.0

    # ---------- 对外：观测与查询 ----------

    def observe(self, modality, space, x, training=True, use_history=True,
                return_higher_valid=False, within=None):
        """合并历史矩（window + calib，全部 detach）与当前 microbatch x（带梯度）。

        默认返回 (n, μ, C, M3, M4)；``return_higher_valid=True`` 时额外返回标量
        0/1 张量。只有该标志为 1，M3/M4 才是已知的合并高阶矩；为 0 时返回的
        M3/M4 只是占位零，调用方必须停用高阶损失，不能直接使用。
        梯度只回传 x（M2 高阶：历史侧全 detach，当前 microbatch 带梯度）。
        同时把 detach(x) 提交给 window（Chan/Pébay）与 ema（指数遗忘）尺度。

        - ``training=False``（M4 eval 旁路）：只返回 x 自身矩，不读不写历史。
        - ``use_history=False``：退回 per-microbatch 矩（单因子对照），但仍提交 ema。
        - 只有内部显式标记无效的高阶槽才会返回 valid=False；正常加载/calib 注入
          会在入口拒绝未知非空状态，不会走到伪零合并。
        - ``within`` 仅用于 token 只读序列分解，为 ``(W_local, G_local)``。
          完整序列不得跨 microbatch/rank；W 跨块相加、G 相加。它不影响 C、M3/M4
          或任何损失返回值。
        """
        nb, mub, Cb, M3b, M4b = aggregate(x)
        key = self._key(modality, space)
        is_token = space == "token"
        if within is not None and not is_token:
            raise ValueError("within=(W,G) 只支持 token 空间")
        if within is None and is_token:
            # 直接传入扁平行或旧调用没有序列边界，不能伪造 W=0/G=0。
            Wb = Cb * 0.0
            Gb = torch.zeros((), device=x.device, dtype=torch.float32)
            within_known = nb.new_tensor(0.0 if nb.item() > 0 else 1.0)
        elif within is not None:
            Wb, Gb = within
            Wb = Wb.detach().float()
            Gb = torch.as_tensor(Gb, device=x.device, dtype=torch.float32).reshape(())
            if Wb.shape != Cb.shape or not torch.isfinite(Wb).all():
                raise ValueError("within W 必须是有限且与 C 同形的 [d,d] 矩阵")
            within_known = nb.new_tensor(1.0)
        else:
            Wb = Cb * 0.0
            Gb = nb.new_zeros(())
            within_known = nb.new_tensor(1.0)
        if is_token and float(Gb) < 0:
            raise ValueError("within G 不能为负")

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
            result = (nb, mub, Cb, M3b, M4b)
            if return_higher_valid:
                return result + (nb.new_tensor(1.0),)
            return result

        ent = self._ensure(key, Cb.size(0), x.device)

        # 历史 = calib ⊕ window（都 detach）。calib 优先（CR：新鲜历史），window 补充同 step 累积。
        hn, hmu, hC, hM3, hM4, hvalid = self._merged_history(ent)

        if hn.item() == 0:
            n, mu, C = nb, mub, Cb
            M3, M4 = M3b, M4b
            valid = nb.new_tensor(1.0)
        elif hvalid:
            n, mu, C, M3, M4 = chan_merge_higher(
                hn, hmu, hC, hM3, hM4, nb, mub, Cb, M3b, M4b)
            valid = nb.new_tensor(1.0)
        else:
            # 二阶历史仍精确参与；未知高阶量不进入 Pébay 交叉项，也不返回伪高阶矩。
            n, mu, C = chan_merge(hn, hmu, hC, nb, mub, Cb)
            # 乘 0 而非 detach 后 zeros_like：保留到当前 x 的零梯度路径。
            M3 = M3b * 0
            M4 = M4b * 0
            valid = nb.new_tensor(0.0)

        # window 供同一 optimizer step 的后续 microbatch 使用；EMA 在 step 末
        # 由 commit_step_ema 统一提交一次，使 α 的时间单位是 optimizer step。
        self._commit_window(key, nb.detach(), mub.detach(), Cb.detach(),
                            M3b.detach(), M4b.detach())
        self._accumulate_pending_ema(key, nb.detach(), mub.detach(), Cb.detach(),
                                     M3b.detach(), M4b.detach())
        if return_higher_valid:
            return n, mu, C, M3, M4, valid
        return n, mu, C, M3, M4

    def _merged_history(self, ent):
        """合并 calib/window 的二阶矩，并返回可信的高阶状态。

        如果任一非空来源的高阶状态未知，二阶 Chan 合并仍继续，但返回的
        M3/M4 为占位零、valid=False；绝不把未知零代入高阶 Pébay 公式。
        """
        cn, cmu, cC = self._slot(ent, "calib")
        cM3, cM4 = self._slot_higher(ent, "calib")
        wn, wmu, wC = self._slot(ent, "window")
        wM3, wM4 = self._slot_higher(ent, "window")
        cok = self._higher_known(ent, "calib")
        wok = self._higher_known(ent, "window")
        cn0, wn0 = cn.item() == 0, wn.item() == 0
        valid = cok and wok
        if cn0 and wn0:
            return cn, cmu, cC, cM3, cM4, True
        if cn0:
            return (wn.detach(), wmu.detach(), wC.detach(),
                    wM3.detach(), wM4.detach(), wok)
        if wn0:
            return (cn.detach(), cmu.detach(), cC.detach(),
                    cM3.detach(), cM4.detach(), cok)
        n, mu, C = chan_merge(cn.detach(), cmu.detach(), cC.detach(),
                              wn.detach(), wmu.detach(), wC.detach())
        if valid:
            M3, M4 = chan_merge_higher(
                cn.detach(), cmu.detach(), cC.detach(), cM3.detach(), cM4.detach(),
                wn.detach(), wmu.detach(), wC.detach(), wM3.detach(), wM4.detach())[3:]
        else:
            M3 = torch.zeros_like(cM3)
            M4 = torch.zeros_like(cM4)
        return n, mu, C, M3, M4, valid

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
            hvalid = True
        elif self._higher_known(ent, "window"):
            n, mu, C, M3, M4 = chan_merge_higher(ns, mus, Cs, M3s, M4s,
                                                 nb, mub, Cb, M3b, M4b)
            hvalid = True
        else:
            n, mu, C = chan_merge(ns, mus, Cs, nb, mub, Cb)
            M3 = torch.zeros_like(M3b)
            M4 = torch.zeros_like(M4b)
            hvalid = False
        self._set_slot(ent, "window", n, mu, C)
        self._set_slot_higher(ent, "window", M3, M4, valid=hvalid)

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
                hvalid = self._higher_known(ent, scale) or alpha >= 1.0
                ne, mue, Ce = self._slot(ent, scale)
                M3e, M4e = self._slot_higher(ent, scale)
                if hvalid:
                    n, mu, C, M3, M4 = _ema_merge_higher(
                        ne, mue, Ce, M3e, M4e, nb, mub, Cb, M3b, M4b, alpha)
                else:
                    # 矩阵 EMA 的二阶 Chan 合并保持原口径；未知旧高阶量不参与合并。
                    n, mu, C = _ema_merge(ne, mue, Ce, nb, mub, Cb, alpha)
                    M3 = torch.zeros_like(M3b)
                    M4 = torch.zeros_like(M4b)
                self._set_slot(ent, scale, n, mu, C)
                self._set_slot_higher(ent, scale, M3, M4, valid=hvalid)
        self._pending_ema = {}

    def _commit_ema(self, key, nb, mub, Cb, M3b, M4b):
        """兼容旧调用：立即提交一次 EMA；训练循环应使用 step 级 commit。"""
        self._pending_ema.pop(key, None)
        self._accumulate_pending_ema(key, nb, mub, Cb, M3b, M4b)
        self.commit_step_ema()

    # ---------- Calib-R：校准集刷新 ----------

    def set_calibration(self, modality, space, n, mu, C, M3=None, M4=None):
        """注入（或覆盖）校准集聚合矩（Calib-R）。

        ``n>0`` 时必须同时提供同一批样本的 M3/M4，否则抛出
        IncompleteHigherMomentsError；空槽省略时写入已知精确零矩。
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
                "禁止以零代替未知高阶矩。")
        higher_known = True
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
        self._set_slot_higher(ent, "calib", M3.detach(), M4.detach(), valid=higher_known)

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
        # 全局头使“显式禁用记忆且 entries 为空”与旧 ckpt 的缺失键可区分。
        out = {
            "__bank__::format_version": torch.tensor(MEMORY_FORMAT_VERSION, dtype=torch.int64),
            "__bank__::enabled": torch.tensor(bool(self.enabled), dtype=torch.bool),
        }
        for (mod, sp), ent in self._entries.items():
            prefix = f"{mod}::{sp}::"
            for field in ent:
                out[prefix + field] = ent[field].detach().cpu().clone()
        return out

    def load_state_dict(self, sd):
        """严格恢复 v2；旧格式或非空槽高阶证据缺失时直接报错，不做补零迁移。"""
        self._entries = {}
        self._pending_ema = {}
        if not sd:
            raise IncompleteHigherMomentsError(
                "memory_bank 为空；v2 resume 必须包含全局 format_version/enabled，"
                "或显式使用 mbar_enabled=False 保存的合法空状态。")
        bank_version = sd.get("__bank__::format_version")
        bank_enabled = sd.get("__bank__::enabled")
        if bank_version is None or int(bank_version.item()) != MEMORY_FORMAT_VERSION:
            raise IncompleteHigherMomentsError(
                f"memory_bank 全局 format_version={None if bank_version is None else int(bank_version.item())}，"
                f"严格要求 v{MEMORY_FORMAT_VERSION}；旧 checkpoint 不做补零迁移。")
        if bank_enabled is not None and not bool(bank_enabled.item()) and not any(
                "::" in key and not key.startswith("__bank__::") for key in sd):
            self.enabled = False
            self._device = None
            return
        for full, val in sd.items():
            if full.startswith("__bank__::"):
                continue
            mod, sp, field = full.split("::", 2)
            self._entries.setdefault((mod, sp), {})[field] = val
        scales = ("window", "ema_fast", "ema_slow", "calib")
        allowed_spaces = {"token", "h", "psi"}
        unknown_spaces = sorted({sp for _, sp in self._entries if sp not in allowed_spaces})
        if unknown_spaces:
            raise IncompleteHigherMomentsError(
                f"memory_bank 含已移除的 align/pooled 或其他旧空间 {unknown_spaces}；"
                "W4 去池化后不能补零恢复，请作为新运行重建 token/h/psi 统计。")
        for key, ent in self._entries.items():
            mod, sp = key
            version = ent.get("format_version")
            version_value = None if version is None else int(version.item())
            if version_value != MEMORY_FORMAT_VERSION:
                raise IncompleteHigherMomentsError(
                    f"memory_bank[{mod}::{sp}] format_version={version_value}，"
                    f"严格要求 v{MEMORY_FORMAT_VERSION}；旧 checkpoint 不做补零迁移。")
            dims = [ent[f"{scale}_mu"].numel() for scale in scales
                    if f"{scale}_mu" in ent]
            if not dims:
                raise ValueError(f"memory_bank[{mod}::{sp}] 没有任何可用的 μ 状态")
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
                if missing and not is_empty:
                    raise IncompleteHigherMomentsError(
                        f"memory_bank[{mod}::{sp}::{scale}] 缺少 {missing}；"
                        "非空状态禁止以零或默认值补全。")
                ent.setdefault(f"{scale}_n", torch.zeros((), device=dev, dtype=torch.float32))
                ent.setdefault(f"{scale}_mu", torch.zeros(D, device=dev, dtype=torch.float32))
                ent.setdefault(f"{scale}_C", torch.zeros(D, D, device=dev, dtype=torch.float32))
                ent.setdefault(f"{scale}_M3", torch.zeros(D, device=dev, dtype=torch.float32))
                ent.setdefault(f"{scale}_M4", torch.zeros(D, device=dev, dtype=torch.float32))
                ent.setdefault(f"{scale}_higher_valid",
                               torch.tensor(True, device=dev, dtype=torch.bool))
                hvalid = bool(ent[f"{scale}_higher_valid"].detach().item()) or is_empty
                if not hvalid and not is_empty:
                    raise IncompleteHigherMomentsError(
                        f"memory_bank[{mod}::{sp}::{scale}] higher_valid=False "
                        "且 n>0；不能恢复未知高阶矩。")
                ent[f"{scale}_higher_valid"] = torch.tensor(
                    True, device=dev, dtype=torch.bool)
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
            # 兼容入口只能合并本 rank 已知的高阶量；未知状态不得因 all-gather
            # 后写回而被重新标记为精确。当前训练 observe 路径不调用此方法。
            self._set_slot_higher(
                ent, "window", gM3, gM4,
                valid=self._higher_known(ent, "window"))
