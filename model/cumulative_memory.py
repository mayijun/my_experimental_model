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

from contextlib import nullcontext

import torch


# v2：每个 space 保存格式版本，每个非空槽保存 M3/M4 完整度。
# v3：token 槽额外持久化序列内 Gram W 与非空序列数 G，供只读 W/B 诊断；
#     旧状态无法从总 C 反推 W/G，不能补零后称为精确序列分解。
MEMORY_FORMAT_VERSION = 3


class IncompleteHigherMomentsError(ValueError):
    """非空记忆块缺少可信 M3/M4，继续 Pébay 合并会产生伪精确结果。"""


__all__ = ["CumulativeMemoryBank", "IncompleteHigherMomentsError", "aggregate",
           "chan_merge", "chan_merge_higher", "var_from_moments", "cov_from_moments",
           "gauss_from_moments", "spectral_from_moments", "higher_order_from_moments",
           "moment_autocast_disabled", "moment_matmul"]


def moment_autocast_disabled(device):
    """Disable CUDA/CPU low-precision autocast for moment formulas.

    CPU autocast also casts fp32 matmul/einsum to bf16 in supported builds.
    Explicit fp64 arithmetic remains under the same disabled context.
    """
    if device.type in ("cuda", "cpu"):
        return torch.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def moment_matmul(a, b):
    """Matmul for moment statistics; disable autocast and preserve fp64."""
    dtype = torch.float64 if a.dtype == torch.float64 or b.dtype == torch.float64 else torch.float32
    with moment_autocast_disabled(a.device):
        return a.to(dtype) @ b.to(dtype)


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
    # C119: CUDA autocast also casts fp32 matmul inputs to bf16.  The previous
    # xc.t() @ xc therefore returned bf16 C during real training, despite xf.
    # Disable autocast for the moment/Gram section while preserving autograd
    # to the original x.  The separate W/B helper preserves its explicit
    # fp64 reference path; aggregate itself remains fp32 by contract.
    with moment_autocast_disabled(x.device):
        if xf.size(0) == 0:
            # 空当前块仍需参与 DDP all_gather/Chan 合并；返回连接 x 的精确零矩，
            # 不计算 mean（NaN），也不伪造 n=1 的零向量。
            zero = xf.sum() * 0.0
            d = xf.size(-1)
            return (n, zero.expand(d), zero.expand(d, d),
                    zero.expand(d), zero.expand(d))
        mu = xf.mean(dim=0)
        xc = xf - mu
        C = moment_matmul(xc.t(), xc)
        M3 = (xc * xc * xc).sum(dim=0).float()
        M4 = (xc * xc * xc * xc).sum(dim=0).float()
    return n, mu.float(), C, M3, M4


def chan_merge(ns, mus, Cs, nb, mub, Cb):
    """Chan 精确合并两组矩 (ns, μs, Cs) 与 (nb, μb, Cb) → (n, μ, C)。

    对应 math.md §2.2.14.1 (M1d)：C = Cs + Cb + (ns·nb/n)·δδᵀ，δ = μs − μb。
    不做 detach，梯度按输入透传——调用方负责把历史侧 detach。
    """
    ctx = moment_autocast_disabled(ns.device)
    dtype = torch.float64 if any(t.dtype == torch.float64 for t in (ns, mus, Cs, nb, mub, Cb)) else torch.float32
    with ctx:
        ns, nb = ns.to(dtype), nb.to(dtype)
        n = ns + nb
        denom = n.clamp_min(torch.tensor(1.0, device=n.device, dtype=n.dtype))
        mus, mub = mus.to(dtype), mub.to(dtype)
        Cs, Cb = Cs.to(dtype), Cb.to(dtype)
        mu = (ns * mus + nb * mub) / denom
        delta = mus - mub                          # [D]
        cross = (ns * nb / denom) * moment_matmul(
            delta.unsqueeze(1), delta.unsqueeze(0))  # δδᵀ [D,D]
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
    with moment_autocast_disabled(n.device):
        dtype = n.dtype
        denom = n.clamp_min(torch.tensor(1.0, device=n.device, dtype=dtype))
        delta = mus.to(dtype) - mub.to(dtype)      # [D]
        M2s = Cs.to(dtype).diagonal()             # [D] 边际二阶求和
        M2b = Cb.to(dtype).diagonal()
        M3s, M3b = M3s.to(dtype), M3b.to(dtype)
        M4s, M4b = M4s.to(dtype), M4b.to(dtype)
        ns, nb = ns.to(dtype), nb.to(dtype)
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
    dtype = torch.float64 if any(t.dtype == torch.float64 for t in (ne, mue, Ce, nb, mub, Cb)) else torch.float32
    ctx = moment_autocast_disabled(ne.device)
    with ctx:
        ne, nb = ne.to(dtype), nb.to(dtype)
        mue, mub = mue.to(dtype), mub.to(dtype)
        Ce, Cb = Ce.to(dtype), Cb.to(dtype)
        n = wa * ne + alpha * nb
        denom = n.clamp_min(torch.tensor(1.0, device=n.device, dtype=dtype))
        mu = (wa * ne * mue + alpha * nb * mub) / denom
        delta = mue - mub
        cross = (wa * alpha * ne * nb / denom) * moment_matmul(
            delta.unsqueeze(1), delta.unsqueeze(0))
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
    ``meanGaussSpectralPenalty_zero_iff_isotropic``。生产 logdet 含 clamp，
    零点是 prod(max(lambda,eps))=1，不是原谱 det=1；详见 C149 与
    ``clampedLogDetPenalty_zero_iff_prod_max_eq_one``。
    标量谱导数不等于 X/编码器梯度，训练逃逸仍需单独验证。

    gauss/square 与理想 bures 对应已验证的谱势；logdet/logsq 的 clamp 区
    会改变零集或梯度。M2 梯度局部性保持：历史矩 detach，当前 block 的梯度按各自路径回传。
    gauss 走 Frobenius 恒等式，不经 eigvalsh；bures/logdet/logsq 仍走特征分解。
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
    elif kind == "lower":
        # DEV §2.2.11.8：零集为所有 λ≥1；高能方向零惩罚，不限制能量上界。
        # 与 bures/logdet 共用 fp32 eigvalsh；负的数值误差直接进入 relu(1-λ)，
        # 不额外 clamp 成 eps，避免改变低谱区梯度协议。
        pen = torch.relu(1.0 - eigs) ** 2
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
        raise ValueError(f"unknown spectral kind: {kind} (expected gauss|bures|lower|logdet|logsq)")
    return pen.mean()


def correlation_spectral_from_moments(n, C, var_eps=1e-8):
    """活跃维相关矩阵的非对角均方（默认关闭的实验目标）。

    Σ=C/n；仅保留 Σ_ii>var_eps 的坐标。R_ij=Σ_ij/sqrt(Σ_iiΣ_jj)，
    L=||R-I||_F²/[m(m-1)]（m=活跃维数），即非对角项除以 m(m-1)。
    m<2、n<2 或非有限方差时返回零与有效信息；不约束绝对方差/死维，
    也不把动态活跃子集声称为固定坐标连续目标。数学见 dev §2.2.11.7。
    """
    d = C.size(0)
    # 非有限 C 上不能用 C.sum()*0 构造零（inf*0=nan）；这种旁路没有有效梯度。
    finite_c = bool(torch.isfinite(C).all())
    zero = C.sum() * 0.0 if finite_c else C.new_zeros(())
    info = {"m": 0, "valid": False}
    if d < 2 or float(n.detach().cpu()) < 2.0:
        return zero, info
    denom = n.clamp_min(torch.tensor(1.0, device=n.device, dtype=n.dtype))
    cov = 0.5 * (C / denom + (C / denom).t())
    var = cov.diagonal()
    if not bool(torch.isfinite(var).all()):
        return C.new_zeros(()), info
    active = var > float(var_eps)
    m = int(active.sum().item())
    info["m"] = m
    if m < 2:
        return zero, info
    sub = cov[active][:, active]
    std = sub.diagonal().clamp_min(float(var_eps)).sqrt()
    corr = sub / (std.unsqueeze(1) * std.unsqueeze(0))
    corr = 0.5 * (corr + corr.t())
    off = corr - torch.eye(m, device=C.device, dtype=corr.dtype)
    loss = off.square().sum() / float(m * (m - 1))
    valid = bool(torch.isfinite(loss.detach()))
    info["valid"] = valid
    if not valid:
        return zero, {"m": m, "valid": False}
    return loss, info


def trace_normalized_spectral_from_moments(n, C, eps=1e-12):
    """迹归一化谱势：``(d||Σ||_F²-T²)/((d-1)T²)``，Σ=C/n、T=trΣ。

    只约束相对能量集中，不要求 T=d 或 Σ=I；必须与 escape 的幅度约束并行。
    d<2、n<2、非有限迹或 T<=eps 时返回连接 C 的精确零与 valid=False，
    不用 clamp 分母制造巨大梯度或把零迹称为健康。数学边界见
    math/dev.md §2.2.11.6 与 TraceNormalizedSpectral.lean。
    """
    d = C.size(0)
    zero = C.sum() * 0.0
    if d < 2:
        return zero, False
    n_value = float(n.detach().cpu())
    if n_value < 2.0:
        return zero, False
    denom = n.clamp_min(torch.tensor(1.0, device=n.device, dtype=n.dtype))
    cov = 0.5 * (C / denom + (C / denom).t())
    trace = cov.diagonal().sum()
    if not bool(torch.isfinite(trace.detach()) and trace.detach() > eps):
        return zero, False
    trace_sq = trace.square()
    frob_sq = cov.square().sum()
    loss = (d * frob_sq - trace_sq) / ((d - 1) * trace_sq)
    valid = bool(torch.isfinite(loss.detach()))
    if not valid:
        return zero, False
    return loss, True


def minimum_pr_spectral_from_moments(n, C, r_cap=32, eps=1e-12):
    """最小参与比铰链（DEV C5.3），不是单位谱 rank-adaptive 目标。

    Σ=C/n, T=trΣ>0, S=||Σ||_F², C_ratio=S/T², PR=T²/S。
    r=min(d, max(floor(n)-1,0), r_cap)；r>=2 时
    h=relu(C_ratio-1/r), L=h²，否则精确零且 valid=False。
    零/非有限迹、非有限损失同样零旁路。历史 detach、当前块梯度和
    calib⊕window 口径由调用方传入的 C/n 决定；本函数不读取 EMA。
    """
    d = C.size(0)
    zero = C.sum() * 0.0 if bool(torch.isfinite(C).all()) else C.new_zeros(())
    n_value = float(n.detach().cpu())
    r_value = min(d, max(int(n_value) - 1, 0), int(r_cap))
    info = {"r": r_value, "pr": None, "valid": False,
            "trace": None, "frob_sq": None}
    if d < 1 or r_value < 2 or n_value < 3.0:
        return zero, info
    denom = n.clamp_min(torch.tensor(1.0, device=n.device, dtype=n.dtype))
    cov = 0.5 * (C / denom + (C / denom).t())
    trace = cov.diagonal().sum()
    info["trace"] = float(trace.detach().cpu())
    if not bool(torch.isfinite(trace.detach()) and trace.detach() > eps):
        return zero, info
    frob_sq = cov.square().sum()
    info["frob_sq"] = float(frob_sq.detach().cpu())
    trace_sq = trace.square()
    concentration = frob_sq / trace_sq.clamp_min(torch.finfo(trace.dtype).tiny)
    pr = trace_sq / frob_sq.clamp_min(torch.finfo(trace.dtype).tiny)
    info["pr"] = float(pr.detach())
    hinge = torch.relu(concentration - 1.0 / float(r_value))
    loss = hinge.square()
    valid = bool(torch.isfinite(loss.detach()))
    info["valid"] = valid
    if not valid:
        return zero, info
    return loss, info


def rank_adaptive_spectral_from_moments(n, C, r=None, eps=1e-12):
    """full gauss 的 r 重标定实验目标，不是特征子空间选择。

    令 Σ=C/n、T=tr Σ、S=||Σ||_F²、r=min(max(n-1,0),d)，返回
    ``(S - 2T + r)/r``。当 r=d 时与 gauss 完全相同；当 r<d 时，
    ``L_r=(d/r)L_full+1-d/r``（DEV R26.0，Lean
    rankAdaptiveSpectralLoss_eq_scaled_full_gauss），对 Σ 的梯度也按 d/r
    缩放。其显式低秩支撑零集可要求 r 个 1，但不表示实现只约束这些方向，
    也不表示 r=n-1 等于实际可估计秩或独立样本数。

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
        self._pending_ema = {}    # (modality, space) -> 本 step 待提交矩与可选 W/G（不序列化）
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
        - ``within`` 为 ``(W_local, G_local)``，仅用于 token 只读诊断，
          不影响 C、M3/M4 或损失返回值。跨块 W/G 直接相加，B 由 ``C-W``
          重建（含块均值差 Chan 项）。完整序列不得跨 microbatch/rank。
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
        # 的单因子对照保持 rank-local，不改变实验语义。默认路径中 W/G 与总矩
        # 共用同一次 all_gather；它们是纯观测，不增加当前输入的梯度路径。
        if self.enabled and training and use_history:
            if is_token:
                merged = self.merge_current_for_ddp(
                    nb, mub, Cb, M3b, M4b,
                    within=(Wb, Gb, within_known))
                nb, mub, Cb, M3b, M4b, Wb, Gb, within_known = merged
            else:
                nb, mub, Cb, M3b, M4b = self.merge_current_for_ddp(
                    nb, mub, Cb, M3b, M4b)

        if (not self.enabled) or (not training) or (not use_history):
            # 旁路：损失用当前 microbatch 矩；仍把 detach 矩喂给 ema（若训练中），保持估计连续。
            if training and self.enabled:
                self._ensure(key, Cb.size(0), x.device)
                self._accumulate_pending_ema(
                    key, nb.detach(), mub.detach(), Cb.detach(),
                    M3b.detach(), M4b.detach(),
                    Wb=Wb.detach(), Gb=Gb.detach(), within_known=within_known)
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
        self._commit_window(
            key, nb.detach(), mub.detach(), Cb.detach(),
            M3b.detach(), M4b.detach(),
            Wb=Wb.detach(), Gb=Gb.detach(), within_known=within_known)
        self._accumulate_pending_ema(
            key, nb.detach(), mub.detach(), Cb.detach(),
            M3b.detach(), M4b.detach(),
            Wb=Wb.detach(), Gb=Gb.detach(), within_known=within_known)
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

    @staticmethod
    def _merge_within_sum(ns, Ws, Gs, known_s, nb, Wb, Gb, known_b):
        """不相交完整序列的 W/G 相加；空块不污染已知状态。

        任一侧非空且证据未知时，结果标记 unknown 并清零 W/G。此时调用方不得
        用 B=C-W 伪造组间分解，但总 C 与其他损失不受影响。
        """
        ns_empty = float(ns.detach()) == 0.0
        nb_empty = float(nb.detach()) == 0.0
        if ns_empty:
            return Wb.clone(), Gb.clone(), known_b
        if nb_empty:
            return Ws.clone(), Gs.clone(), known_s
        if bool(known_s.detach()) and bool(known_b.detach()):
            return Ws + Wb, Gs + Gb, known_s.new_tensor(1.0)
        return Ws * 0.0, Gs * 0.0, known_s.new_tensor(0.0)

    def _commit_window(self, key, nb, mub, Cb, M3b, M4b,
                       Wb=None, Gb=None, within_known=None):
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
        if key[1] == "token":
            Ws, Gs = ent["window_W"], ent["window_G"]
            known_s = ent["window_within_valid"]
            W, G, known = self._merge_within_sum(
                ns, Ws, Gs, known_s, nb, Wb, Gb, within_known)
            ent["window_W"] = W.to(torch.float32)
            ent["window_G"] = G.to(torch.float32)
            ent["window_within_valid"] = known.to(device=W.device, dtype=torch.bool)

    def _accumulate_pending_ema(self, key, nb, mub, Cb, M3b, M4b,
                                Wb=None, Gb=None, within_known=None):
        """累积同一 optimizer step 内各 microbatch 的当前矩（不更新 EMA）。"""
        pending = self._pending_ema.get(key)
        if pending is None:
            self._pending_ema[key] = (
                (nb.clone(), mub.clone(), Cb.clone(), M3b.clone(), M4b.clone()),
                None if Wb is None else Wb.clone(),
                None if Gb is None else Gb.clone(),
                None if within_known is None else within_known.clone(),
            )
            return
        old_moments, old_W, old_G, old_known = pending
        moments = chan_merge_higher(*old_moments, nb, mub, Cb, M3b, M4b)
        if key[1] == "token":
            if Wb is None:
                Wb, Gb = Cb * 0.0, nb * 0.0
                within_known = nb.new_tensor(1.0 if float(nb.detach()) == 0.0 else 0.0)
            if old_W is None:
                old_W, old_G = old_moments[2] * 0.0, old_moments[0] * 0.0
                old_known = old_moments[0].new_tensor(
                    1.0 if float(old_moments[0].detach()) == 0.0 else 0.0)
            old_n = old_moments[0]
            W, G, known = self._merge_within_sum(
                old_n, old_W, old_G, old_known, nb, Wb, Gb, within_known)
        else:
            W = G = known = None
        self._pending_ema[key] = (moments, W, G, known)

    def commit_step_ema(self):
        """每个 optimizer step 末把本 step 的合并矩提交 fast/slow EMA 一次。"""
        if not self.enabled:
            self._pending_ema = {}
            return
        for key, values in list(self._pending_ema.items()):
            (nb, mub, Cb, M3b, M4b), Wb, Gb, bknown = values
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
                if key[1] == "token":
                    We, Ge = ent[f"{scale}_W"], ent[f"{scale}_G"]
                    eknown = ent[f"{scale}_within_valid"]
                    if Wb is None:
                        Wb, Gb = Cb * 0.0, nb * 0.0
                        bknown = nb.new_tensor(1.0 if float(nb.detach()) == 0.0 else 0.0)
                    if float(ne.detach()) == 0.0 or alpha >= 1.0:
                        W, G, known = Wb.clone(), Gb.clone(), bknown
                    elif float(nb.detach()) == 0.0:
                        wa = 1.0 - alpha
                        W, G = wa * We, wa * Ge
                        known = eknown
                    elif bool(eknown.detach()) and bool(bknown.detach()):
                        wa = 1.0 - alpha
                        W = wa * We + alpha * Wb
                        G = wa * Ge + alpha * Gb
                        known = bknown.new_tensor(1.0)
                    else:
                        W, G = We * 0.0, Ge * 0.0
                        known = bknown.new_tensor(0.0)
                    ent[f"{scale}_W"] = W.to(torch.float32)
                    ent[f"{scale}_G"] = G.to(torch.float32)
                    ent[f"{scale}_within_valid"] = known.to(
                        device=W.device, dtype=torch.bool)
        self._pending_ema = {}

    def query_sequence_decomposition(self, modality, space="token", scale="window"):
        """只读返回 W/B/N/G；未知序列证据或空槽返回 None，绝不补零冒充 B。

        ``B=C-W``。window 是精确不相交序列并集；EMA 中 N/G 是指数加权的
        分数计数，W/B 是历史混合摘要，不是某个真实有限样本集的精确分解。
        """
        if scale not in self._SCALES:
            raise ValueError(f"unknown memory scale: {scale}")
        ent = self._entries.get(self._key(modality, space))
        if ent is None or space != "token" or f"{scale}_W" not in ent:
            return None
        n, mu, C = self._slot(ent, scale)
        if float(n.detach()) == 0.0:
            return None
        if not self._within_known(ent, scale):
            return {"n": n.detach(), "mu": ent[f"{scale}_mu"].detach(),
                    "g": None, "W": None, "B": None,
                    "C": C.detach(), "within_valid": False}
        W = ent[f"{scale}_W"].detach()
        G = ent[f"{scale}_G"].detach()
        return {"n": n.detach(), "mu": ent[f"{scale}_mu"].detach(),
                "g": G, "W": W, "B": C.detach() - W,
                "C": C.detach(), "within_valid": True}

    # ---------- Calib-R：校准集刷新 ----------

    def set_calibration(self, modality, space, n, mu, C, M3=None, M4=None,
                        within=None):
        """注入（或覆盖）校准集聚合矩（Calib-R）。

        ``n>0`` 时必须同时提供同一批样本的 M3/M4，否则抛出
        IncompleteHigherMomentsError；空槽省略时写入已知精确零矩。
        token 非空槽的 ``within=(W,G)`` 可显式提供完整序列证据；省略时
        W/G 标记未知，不能用 ``B=C-W`` 伪造组间分解。空槽省略则是已知零状态。
        """
        key = self._key(modality, space)
        ent = self._ensure(key, C.size(0), C.device)
        D = C.size(0)
        n_value = float(n.detach().cpu())
        if n_value < 0 or not torch.isfinite(n.detach()).all():
            raise ValueError(f"calib[{modality}::{space}] n 必须是非负有限值，得到 {n}")
        if within is not None and space != "token":
            raise ValueError("within=(W,G) 只支持 token 空间")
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
        if space == "token":
            # 只有总矩的 calib 注入没有序列边界，不能把 W 初始化成 0 后
            # 用 B=C-W 声称“全部离差都在组间”。空槽的 W/G=0 则已知。
            if within is None:
                W = torch.zeros(D, D, device=C.device, dtype=torch.float32)
                G = torch.zeros((), device=C.device, dtype=torch.float32)
                within_known = n_value == 0.0
            else:
                W, G = within
                W = W.detach().to(device=C.device, dtype=torch.float32)
                G = torch.as_tensor(G, device=C.device, dtype=torch.float32).reshape(())
                if W.shape != (D, D) or not torch.isfinite(W).all():
                    raise ValueError("calib within W 必须是有限且与 C 同形的 [d,d] 矩阵")
                if not torch.isfinite(G).all() or float(G) < 0:
                    raise ValueError("calib within G 必须是非负有限标量")
                if n_value == 0.0 and (float(W.abs().sum()) != 0.0 or float(G) != 0.0):
                    raise ValueError("空 calib 的 within W/G 必须为 0")
                within_known = True
            ent["calib_W"] = W
            ent["calib_G"] = G
            ent["calib_within_valid"] = torch.tensor(
                within_known, device=C.device, dtype=torch.bool)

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
                if k[1] == "token":
                    ent["calib_W"] = torch.zeros(D, D, device=dev, dtype=torch.float32)
                    ent["calib_G"] = torch.zeros((), device=dev, dtype=torch.float32)
                    ent["calib_within_valid"] = torch.tensor(True, device=dev, dtype=torch.bool)

    # ---------- step / device / checkpoint ----------

    def reset_window(self, modality=None, space=None):
        """清空指定（或全部）window 尺度矩及序列证据；每步开始调用。"""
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
                if k[1] == "token":
                    ent["window_W"] = torch.zeros(D, D, device=dev, dtype=torch.float32)
                    ent["window_G"] = torch.zeros((), device=dev, dtype=torch.float32)
                    ent["window_within_valid"] = torch.tensor(True, device=dev, dtype=torch.bool)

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
        """恢复 v3 总矩；v2 总矩可保留，但缺失的 W/G 标记为未知。

        v1 及更早、非空槽缺失 M3/M4、以及显式 higher_valid=False 仍严格拒绝。
        未知 W/G 不会补零成“序列内无变化”，也不会用于 B=C-W 诊断。
        """
        self._entries = {}
        self._pending_ema = {}
        if not sd:
            raise IncompleteHigherMomentsError(
                "memory_bank 为空；resume 必须包含全局 format_version/enabled，"
                "或显式使用 mbar_enabled=False 保存的合法空状态。")
        bank_version = sd.get("__bank__::format_version")
        bank_enabled = sd.get("__bank__::enabled")
        bank_version_value = None if bank_version is None else int(bank_version.item())
        if bank_version_value not in (2, MEMORY_FORMAT_VERSION):
            raise IncompleteHigherMomentsError(
                f"memory_bank 全局 format_version={bank_version_value}，"
                f"要求 v2 总矩迁移或 v{MEMORY_FORMAT_VERSION}；更早 checkpoint 不做补零迁移。")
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
            version_value = (bank_version_value if version is None
                             else int(version.item()))
            if version_value not in (2, MEMORY_FORMAT_VERSION):
                raise IncompleteHigherMomentsError(
                    f"memory_bank[{mod}::{sp}] format_version={version_value}，"
                    f"要求 v2 总矩迁移或 v{MEMORY_FORMAT_VERSION}；"
                    "更早 checkpoint 不做补零迁移。")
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
                if sp == "token":
                    W_key, G_key = f"{scale}_W", f"{scale}_G"
                    has_W, has_G = W_key in ent, G_key in ent
                    if has_W != has_G:
                        raise IncompleteHigherMomentsError(
                            f"memory_bank[{mod}::{sp}::{scale}] W/G 必须同时存在；"
                            "不能只恢复其中一个。")
                    known = bool(ent.get(f"{scale}_within_valid",
                                         torch.tensor(has_W)).detach().item())
                    if has_W and known:
                        if ent[W_key].shape != (D, D) or ent[G_key].numel() != 1:
                            raise ValueError(f"memory_bank {W_key}/G 形状不匹配")
                        if not torch.isfinite(ent[W_key]).all():
                            raise ValueError(f"memory_bank {W_key} 含 NaN/Inf")
                        if not torch.isfinite(ent[G_key]).all() or float(ent[G_key]) < 0:
                            raise ValueError(f"memory_bank {G_key} 非有限或为负")
                    elif not is_empty:
                        # v2 或显式未知：保留 C 与高阶总矩，只禁用 W/B 分解。
                        known = False
                    ent.setdefault(W_key, torch.zeros(D, D, device=dev, dtype=torch.float32))
                    ent.setdefault(G_key, torch.zeros((), device=dev, dtype=torch.float32))
                    ent[f"{scale}_within_valid"] = torch.tensor(
                        bool(known or is_empty), device=dev, dtype=torch.bool)
            ent["format_version"] = torch.tensor(
                MEMORY_FORMAT_VERSION, device=dev, dtype=torch.int64)
        if self._entries:
            self._device = next(iter(next(iter(self._entries.values())).values())).device

    def merge_current_for_ddp(self, n, mu, C, M3, M4, process_group=None,
                              within=None):
        """把各 rank 的当前 microbatch 矩精确合并为全局矩。

        张量 flatten 后用一次 all_gather 收集，再用完整
        :func:`chan_merge_higher` 补均值差的组间项。本 rank 使用原始（可微）
        输入，其他 rank 使用 detach 副本，因此梯度只回传当前 rank 的当前样本。
        ``within=(W,G,known)`` 时额外归并只读序列内状态并返回八项；W/G 均已
        detach，不增加梯度路径。
        """
        dist = torch.distributed
        if not dist.is_available() or not dist.is_initialized():
            if within is None:
                return n, mu, C, M3, M4
            return n, mu, C, M3, M4, within[0], within[1], within[2]
        world = dist.get_world_size(group=process_group)
        rank = dist.get_rank(group=process_group)
        tensors = [n.reshape(1), mu, C, M3, M4]
        if within is not None:
            W, G, known = within
            tensors.extend([W, G.reshape(1), known.reshape(1).to(torch.float32)])
        shapes = [t.shape for t in tensors]
        nums = [t.numel() for t in tensors]
        flat = torch.cat([t.detach().reshape(-1) for t in tensors])
        chunks = [torch.empty_like(flat) for _ in range(world)]
        dist.all_gather(chunks, flat, group=process_group)

        def unpack(tensor, index):
            start = sum(nums[:index])
            value = tensor[start:start + nums[index]]
            return value.reshape(shapes[index])

        total = None
        within_total = None
        for r in range(world):
            if r == rank:
                rn, rmu, rC, rM3, rM4 = tensors[:5]
            else:
                rn, rmu, rC, rM3, rM4 = [unpack(chunks[r], i) for i in range(5)]
            previous_total_n = None if total is None else total[0]
            if total is None:
                total = (rn, rmu, rC, rM3, rM4)
            else:
                total = chan_merge_higher(*total, rn, rmu, rC, rM3, rM4)
            if within is not None:
                if r == rank:
                    rW, rG, rknown = within
                else:
                    rW, rG, rknown = unpack(chunks[r], 5), unpack(chunks[r], 6), unpack(chunks[r], 7)
                rknown = rknown.to(torch.bool)
                if within_total is None:
                    within_total = (rW, rG, rknown)
                else:
                    within_total = self._merge_within_sum(
                        previous_total_n, within_total[0], within_total[1], within_total[2],
                        rn, rW, rG, rknown)
        if within is None:
            return total
        W, G, known = within_total
        return (*total, W, G, known)
