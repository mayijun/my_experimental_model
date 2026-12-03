"""增量记忆 M̄：跨 microbatch / 跨 step 的矩 (n, μ, C) 累积与查询。math.md §2.2.14。

设计要点（与 math.md 命题一一对应）：

- **M1（Chan 精确合并）**：window 尺度把 detach 后的历史矩与当前 microbatch 矩合并，等价于
  把历史样本与当前样本拼接后重算二阶矩，但只存 (n, μ, C) 而非全量样本 → 显存 O(d²)、与
  microbatch 数无关。Lean 验证见 ``CumulativeMemory.m1_matrix_gram``（M1d）。
- **M2（梯度局部性）**：:meth:`observe` 返回的合并矩中，历史 C/μ 恒 ``detach``，当前
  microbatch 带梯度，故由该矩算出的损失的梯度只回传当前 microbatch（与 BatchNorm 同语义：
  统计量跨样本共享、梯度只回传当前样本）。Lean 验证见 ``CumulativeMemory.m2_grad_wrt_mB``。
- **M3（小 batch 不退化）**：B=1 下 window 累积到 B_eff 后才估二阶矩；协方差的 (n−1) 分母
  在 n≥2 才非平凡，单样本时 C≡0 → 协方差损失=0（不误导）、方差损失取 relu(1−0)=1（推动铺开）。
- **M4（eval 旁路）**：非训练时 observe 只返回当前 microbatch 矩、不读不写历史。
- **§2.2.14.3 矩阵 EMA**：ema 尺度用带 Chan 交叉项 δδᵀ 的指数遗忘合并（α=1 退化为瞬时），
  替代旧的逐维方差 EMA 缓冲 ``_ema_var_buf_*``。
- **Calib-R（§2.2.14.14）**：可选校准集刷新——外部把少量原始输入用当前编码器重编码得到
  新鲜聚合矩，经 :meth:`set_calibration` 注入；observe 时与 window 历史一同（detach）并入。
  旧样本只通过其聚合矩参与（CR1'），重编码保证历史永不陈旧（CR2）。Lean 验证见
  ``CalibrationRefresh``。

本类是纯对象（非 ``nn.Module``）：矩是统计量、不参与梯度，不入模型 ``state_dict``，
由 train.py 显式在 checkpoint 的 ``memory_bank`` 键下以 fp32 落盘 / 恢复。
"""

import torch

__all__ = ["CumulativeMemoryBank", "aggregate", "chan_merge", "var_from_moments",
           "cov_from_moments", "gauss_from_moments", "spectral_from_moments"]


def aggregate(x):
    """x: [N, D] → (n, μ, C)，C 为未缩放居中 Gram (x−μ)ᵀ(x−μ)。

    x 带梯度则 n/μ/C 都带梯度（n 是常量张量）。D 由 x.size(-1) 决定。
    """
    x = x.reshape(-1, x.size(-1))
    n = torch.tensor(float(x.size(0)), device=x.device, dtype=x.dtype)
    mu = x.mean(dim=0)
    xc = x - mu
    C = xc.t() @ xc
    return n, mu, C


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


# —— 从矩还原反塌缩损失（A 类：矩型，可由 M̄ 精确还原；与旧批级估计数值一致）——

def var_from_moments(n, C):
    """VICReg 方差约束：mean_j relu(1 − σ_j)，σ_j² = C_jj / n（population，匹配旧 .std(unbiased=False)）。"""
    var = C.diagonal() / n.clamp_min(torch.tensor(1.0, device=n.device, dtype=n.dtype))
    # eps 防止某维度跨 batch 恰好零方差时 sqrt(0) 反向导数 +inf → 梯度爆炸/NaN（h 空间塌缩初始化时常见）。
    # 不改变前向语义：var≥1 时无影响；var≈0 时 std≈√ε→0，relu(1−std)≈1，与原值一致，仅把反向导数截断到 1/(2√ε)。
    std = (var.clamp_min(0.0) + 1e-6).sqrt()
    return torch.nn.functional.relu(1.0 - std).mean()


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
    """谱势反塌缩损失（math.md §2.2.10 / §2.2.11）：L_ρ = (1/d) Σ_i ρ(λ_i)，λ_i 为经验协方差
    C/(n−1) 的特征值。单一损失统一「对角 gauss + 非对角 cov」分工，零集 = 两者联合零集
    （Lean: SpectralAntiCollapse.spectralPenalty_zero_iff_gauss_cov_zero，无 sorry/axiom）。

    谱势 ρ 满足：ρ≥0、ρ(s)=0 ⟺ s=1（唯一各向同性零点，构造排除塌缩）、ρ(0)>0（塌缩严格正）、
    连续（保 Z 全程连续 §2.6，不引入量化瓶颈）。三种 ρ 对应 Lean 已验证的特例：
      - "gauss"  谱高斯 (s−1)²   ：零集 ⟺ C=I；在 λ→0 处梯度 −2≠0（非消失逃逸，绕开 gauss_penalty
                                  的 σ→0 梯度消失 DistributionReg.gaussPenalty_hasDerivAt_collapse）。
      - "bures"  (√s − 1)²       ：Bures 协方差匹配（bures_eq_spectralPenalty）。
      - "logdet" −log(s)         ：SACReg 全协方差 log-det，λ→0⁺ 时 → +∞（无界防低秩，比 (3) 更强）。

    归一化用 sample 协方差 C/(n−1)（与 cov_from_moments 同口径），目标 Σ=I。对 cov 对称化并加 εI：
    分离简并谱（稳定 eigvalsh backward 的次微分）、保证 logdet 定义域（λ≥ε>0）。

    M2 梯度局部性自动成立：C 中历史侧恒 detach、当前 microbatch 带梯度，eigvalsh 连续可微，
    故梯度只回传当前 microbatch——与 var/cov/gauss 走同一条梯度路径，仅把 C.diagonal() 换成
    eigvalsh(C)。返回标量 mean over d（量级与 var/cov/gauss 可比）。d<2 或 n<2 时返回 0（无谱信号，
    安全旁路；B=1 单样本 C≡0 → 退化为对零特征值的惩罚，但 n<2 时 sample cov 无定义，与
    cov_from_moments 的 n<2 旁路一致）。
    """
    d = C.size(0)
    zero = C.sum() * 0.0  # 保持 device/dtype 的零损失
    if d < 2:
        return zero
    denom = (n - 1.0).clamp_min(torch.tensor(1.0, device=n.device, dtype=n.dtype))
    if (denom <= 1.0).all() and n.item() < 2.0:
        # n<2：sample 协方差无定义（与 cov_from_moments 旁路一致），不产生误导梯度
        return zero
    cov = C / denom
    cov = 0.5 * (cov + cov.t())                       # 对称化，消除数值误差
    eye = torch.eye(d, device=cov.device, dtype=cov.dtype)
    eigs = torch.linalg.eigvalsh(cov + eps * eye)     # [d]，升序；λ≥ε>0
    if kind == "gauss":
        pen = (eigs - 1.0) ** 2
    elif kind == "bures":
        pen = (eigs.clamp_min(0.0).sqrt() - 1.0) ** 2
    elif kind == "logdet":
        pen = -eigs.clamp_min(eps).log()
    else:
        raise ValueError(f"unknown spectral kind: {kind} (expected gauss|bures|logdet)")
    return pen.mean()


class CumulativeMemoryBank:
    """M̄：按 (modality, space) 索引的增量矩记忆。

    每个条目维护四套尺度的 (n, μ, C)（float32，与权重精度解耦）：
      - ``window``：精确 Chan 累积，每个 optimizer step 由 :meth:`reset_window` 清空
        （替换旧 ``_ac_buf_*`` 拼接对 var/cov/gauss 的矩估计）。
      - ``ema_fast`` / ``ema_slow``：跨 step 持久的双时间常数矩 EMA（math.md §2.2.14.3 / DS；
        替换旧 ``_ema_var_buf_*``）。α_f 大→跟当前、α_s 小→锚长期；Δ=σ_fast−σ_slow 是漂移信号。
        两者都回退到 mbar_ema_alpha（=1 瞬时）时 fast==slow、Δ≡0，等价旧单一 ema，向后兼容。
      - ``calib``：可选校准集新鲜聚合矩（Calib-R；为空时不参与）。
    """

    _FIELDS = ("n", "mu", "C")

    def __init__(self, cfg):
        self.cfg = cfg
        self.enabled = bool(getattr(cfg, "mbar_enabled", True))
        base = float(getattr(cfg, "mbar_ema_alpha",
                             getattr(cfg, "align_ema_alpha", 1.0)))
        # 双时间常数（DS）：fast/slow 各自 α；=0 回退 base（默认 =1 瞬时 → 两者相等 → 旧行为）。
        fa = float(getattr(cfg, "mbar_ema_fast_alpha", 0.0))
        sa = float(getattr(cfg, "mbar_ema_slow_alpha", 0.0))
        self.ema_alpha = base                 # 保留字段供外部/旧代码读取
        self.ema_fast_alpha = fa if fa > 0.0 else base
        self.ema_slow_alpha = sa if sa > 0.0 else base
        self._entries = {}        # (modality, space) -> {scale_field: Tensor}
        self._device = None

    # ---------- 内部：条目管理 ----------

    def _key(self, modality, space):
        return (str(modality), str(space))

    def _ensure(self, key, D, device):
        ent = self._entries.get(key)
        if ent is None:
            ent = {}
            for scale in ("window", "ema_fast", "ema_slow", "calib"):
                ent[f"{scale}_n"] = torch.zeros((), device=device, dtype=torch.float32)
                ent[f"{scale}_mu"] = torch.zeros(D, device=device, dtype=torch.float32)
                ent[f"{scale}_C"] = torch.zeros(D, D, device=device, dtype=torch.float32)
            self._entries[key] = ent
            self._device = device
        return ent

    def _slot(self, ent, scale):
        return ent[f"{scale}_n"], ent[f"{scale}_mu"], ent[f"{scale}_C"]

    def _set_slot(self, ent, scale, n, mu, C):
        ent[f"{scale}_n"] = n.to(torch.float32)
        ent[f"{scale}_mu"] = mu.to(torch.float32)
        ent[f"{scale}_C"] = C.to(torch.float32)

    # ---------- 对外：观测与查询 ----------

    def observe(self, modality, space, x, training=True, use_history=True):
        """合并历史矩（window + calib，全部 detach）与当前 microbatch x（带梯度）。

        返回 (n, μ, C) 供矩型反塌缩损失计算；梯度只回传 x（M2）。
        同时把 detach(x) 提交给 window（Chan）与 ema（指数遗忘）尺度。

        - ``training=False``（M4 eval 旁路）：只返回 x 自身矩，不读不写历史。
        - ``use_history=False``：退回 per-microbatch 矩（单因子对照用，等价旧 ``psi_h_ac_buffer=False``），
          但仍提交 ema（保持跨 step 估计连续）。
        """
        nb, mub, Cb = aggregate(x)
        key = self._key(modality, space)

        # resume 载入的矩可能在 CPU 上：首次 observe 时整体迁到 x.device
        if self._device is None or str(self._device) != str(x.device):
            self.to(x.device)

        if (not self.enabled) or (not training) or (not use_history):
            # 旁路：损失用当前 microbatch 矩；仍把 detach 矩喂给 ema（若训练中），保持估计连续。
            if training and self.enabled:
                self._commit_ema(key, nb.detach(), mub.detach(), Cb.detach())
            return nb, mub, Cb

        ent = self._ensure(key, Cb.size(0), x.device)

        # 历史 = calib ⊕ window（都 detach）。calib 优先（CR：新鲜历史），window 补充同 step 累积。
        hist_n, hist_mu, hist_C = self._merged_history(ent)

        if hist_n.item() == 0:
            n, mu, C = nb, mub, Cb
        else:
            n, mu, C = chan_merge(hist_n, hist_mu, hist_C, nb, mub, Cb)

        # 提交 detach 后的当前矩到 window 与 ema
        self._commit_window(key, nb.detach(), mub.detach(), Cb.detach())
        self._commit_ema(key, nb.detach(), mub.detach(), Cb.detach())
        return n, mu, C

    def _merged_history(self, ent):
        """把 calib 与 window 两个 detach 聚合矩 Chan 合并为单一历史矩。"""
        cn, cmu, cC = self._slot(ent, "calib")
        wn, wmu, wC = self._slot(ent, "window")
        cn0, wn0 = cn.item() == 0, wn.item() == 0
        if cn0 and wn0:
            return cn, cmu, cC  # 全零
        if cn0:
            return wn.detach(), wmu.detach(), wC.detach()
        if wn0:
            return cn.detach(), cmu.detach(), cC.detach()
        return chan_merge(cn.detach(), cmu.detach(), cC.detach(),
                          wn.detach(), wmu.detach(), wC.detach())

    def query_ema(self, modality, space, scale="slow"):
        """返回指定 EMA 尺度的 (n, μ, C)（detach）；scale ∈ {fast, slow}，默认 slow（旧行为兼容）。

        供跨 step 平滑的反塌缩损失（如 align_ema_var）与 Adapt-M5 健康诊断。无则 None。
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

        - ``def_m`` = mean_j relu(1 − σ_j^slow)：slow 尺度的方差赤字（塌缩→大）。
        - ``Δ_m`` = mean(σ^fast) − mean(σ^slow)：DS 漂移信号（塌缩 onset→负；无漂移→0，DS-2）。
        两者均从 detach 的 EMA 读出，故由此算出的 λ_m 不带梯度——只缩放逃逸力、不改梯度方向（M2）。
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

    def _commit_window(self, key, nb, mub, Cb):
        ent = self._entries[key]
        ns, mus, Cs = self._slot(ent, "window")
        if ns.item() == 0:
            n, mu, C = nb.clone(), mub.clone(), Cb.clone()
        else:
            n, mu, C = chan_merge(ns, mus, Cs, nb, mub, Cb)
        self._set_slot(ent, "window", n, mu, C)

    def _commit_ema(self, key, nb, mub, Cb):
        """提交当前矩到 fast 与 slow 两个 EMA 尺度（DS 双时间常数，math.md §2.2.14.3）。"""
        ent = self._ensure(key, Cb.size(0), Cb.device)
        for scale, alpha in (("ema_fast", self.ema_fast_alpha),
                             ("ema_slow", self.ema_slow_alpha)):
            ne, mue, Ce = self._slot(ent, scale)
            n, mu, C = _ema_merge(ne, mue, Ce, nb, mub, Cb, alpha)
            self._set_slot(ent, scale, n, mu, C)

    # ---------- Calib-R：校准集刷新 ----------

    def set_calibration(self, modality, space, n, mu, C):
        """注入（或覆盖）校准集新鲜聚合矩（Calib-R）。矩应已 detach。"""
        key = self._key(modality, space)
        ent = self._ensure(key, C.size(0), C.device)
        self._set_slot(ent, "calib", n.detach(), mu.detach(), C.detach())

    def clear_calibration(self, modality=None, space=None):
        for k, ent in self._entries.items():
            if (modality is None or k[0] == modality) and (space is None or k[1] == space):
                D = ent["calib_mu"].numel()
                dev = ent["calib_mu"].device
                ent["calib_n"] = torch.zeros((), device=dev, dtype=torch.float32)
                ent["calib_mu"] = torch.zeros(D, device=dev, dtype=torch.float32)
                ent["calib_C"] = torch.zeros(D, D, device=dev, dtype=torch.float32)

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
        self._entries = {}
        for full, val in sd.items():
            mod, sp, field = full.split("::", 2)
            key = (mod, sp)
            ent = self._entries.setdefault(key, {})
            # 旧 ckpt 兼容：单一 ema_*（无前缀）→ 同时写入 ema_fast_* 与 ema_slow_*（冷启动等价，Δ=0）。
            if field in ("ema_n", "ema_mu", "ema_C"):
                suffix = field[len("ema"):]          # "_n" / "_mu" / "_C"
                ent["ema_fast" + suffix] = val
                ent["ema_slow" + suffix] = val
            else:
                ent[field] = val
        if self._entries:
            self._device = next(iter(next(iter(self._entries.values())).values())).device

    def merge_for_ddp(self, process_group=None):
        """DDP：跨 rank 合并 window 矩（先 all-reduce 各 rank 聚合量，再本地 Chan）。

        各 rank 把自己的 window (n, n·μ, C) all-reduce 求和，再由 μ = Σ(n·μ)/Σn 还原——
        等价于全局样本拼接后的矩（M1）。ema/calib 同理。**调用方负责只在训练 step 边界调用**。
        """
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return
        for ent in self._entries.values():
            for scale in ("window", "ema_fast", "ema_slow", "calib"):
                n = ent[f"{scale}_n"].clone()
                mu = ent[f"{scale}_mu"].clone()
                C = ent[f"{scale}_C"].clone()
                # all-reduce n 和 n·μ（先乘 n 再求和，避免均值的加权错误）和 C
                torch.distributed.all_reduce(n, group=process_group)
                nmu = mu * ent[f"{scale}_n"]  # 用旧 n 加权
                torch.distributed.all_reduce(nmu, group=process_group)
                torch.distributed.all_reduce(C, group=process_group)
                ent[f"{scale}_n"] = n
                ent[f"{scale}_mu"] = nmu / n.clamp_min(torch.tensor(1.0, device=n.device))
                ent[f"{scale}_C"] = C
