"""Flow Matching（§4.1）最小实现：潜空间速度场 v_ψ + 欧氏 OT 直线基线 + Euler 采样。

§4.1.5/§4.1.6 已论证潜空间流形 M 泛型弯曲，真「最短流」是 M 上的测地线（RFM），
欧氏直线 z_t=(1-t)z_0+t z_1 只是局部一阶近似、全局会离开 M（off-manifold）。
本文件按 §4.1.6 末的务实结论先落地欧氏 FM 基线（回归恒定速度 z_1-z_0）；
测地整流 / RFM（需 exp/log 测地映射与拉回度量 G）留作后续阶段。VelocityField
的时间条件主干不随度量切换改变，升级时仅替换损失与采样入口。
"""

import math

import torch
import torch.nn as nn

from .encoder import SelfAttention, TransformerBlock, _ckpt
from .representation import CrossModalReader


class SinusoidalTimeEmbedding(nn.Module):
    """时间 t∈[0,1] 的正弦嵌入 → R^{dim}（扩散/流匹配标准做法）。"""

    def __init__(self, dim):
        super().__init__()
        half = dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(1, half)
        )
        self.register_buffer("freqs", freqs)
        self.dim = dim

    def forward(self, t):
        if not torch.is_tensor(t):
            t = torch.tensor(t, dtype=torch.float32, device=self.freqs.device)
        t = t.float()
        if t.dim() == 0:
            t = t.unsqueeze(0)
        emb = t.unsqueeze(1) * self.freqs.unsqueeze(0)  # [B, half]
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)  # [B, 2*half]
        if emb.size(-1) < self.dim:
            emb = nn.functional.pad(emb, (0, self.dim - emb.size(-1)))
        return emb


class AdaLNZero(nn.Module):
    """AdaLN-Zero 调制（DiT）：条件向量 c → 6 组 (scale, shift, gate)，末层零初始化。

    零初始化使 DiT 块初始退化为恒等残差，深网也能稳训（对比加法注入）。
    """

    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.constant_(self.net[-1].weight, 0.0)
        nn.init.constant_(self.net[-1].bias, 0.0)

    def forward(self, c):
        return self.net(c).chunk(6, dim=-1)  # 6×[B, d]


class DiTBlock(nn.Module):
    """DiT 块（AdaLN-Zero）：时间/条件逐 block 逐维度调制 scale/shift，门控残差。

    与加法注入不同，条件信号能精细控制每一层、每一维的语义；残差门控零初始化。
    """

    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = SelfAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.adaln = AdaLNZero(dim)

    def forward(self, x, c, valid=None):
        s1, b1, g1, s2, b2, g2 = (m.unsqueeze(1) for m in self.adaln(c))  # 各 [B, 1, d]
        h = self.attn(self.norm1(x) * (1.0 + s1) + b1, valid=valid)
        x = x + g1 * h
        h = self.mlp(self.norm2(x) * (1.0 + s2) + b2)
        x = x + g2 * h
        return x


class VelocityField(nn.Module):
    """速度场 v_ψ(z_t, t)（§4.1）：潜空间点 z_t 与时间 t → 速度 [B, L, d]。

    欧氏 OT 直线基线回归恒定速度 z_1-z_0（§4.1.2）。主干可选两种时间条件：
      - use_adaln=False：加法注入（最小实现，冒烟档）；
      - use_adaln=True：DiT 的 AdaLN-Zero 条件（规模化档，逐 block 调制）。

    可选源模态 c [B,Ls,d] 不再全局池化，而由 ``cond_reader`` 以当前 z token
    为 query 做 cross-attention，输出与 z_t 等长的逐 token 条件。
    """

    def __init__(self, dim, depth, heads, mlp_ratio=4.0, use_adaln=False, grad_checkpoint=False,
                 score_enabled=False, cond_heads=None):
        super().__init__()
        self.dim = dim
        self.use_adaln = use_adaln
        self.grad_checkpoint = grad_checkpoint
        self.score_enabled = score_enabled
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        if score_enabled:
            # OT 插值时间 t 与 DSM 高斯噪声尺度 σ 是不同条件变量；只拆条件 MLP，
            # block/norm/速度头/score 头仍共享，不复制主干。
            self.sigma_embed = nn.Sequential(
                SinusoidalTimeEmbedding(dim),
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Linear(dim, dim),
            )
        # 共同 Z token cross-attention：query=当前 z_t/score 主干 token，source=c。
        # cond_heads 可独立于主干 heads；未指定时沿用 heads。
        self.cond_reader = CrossModalReader(
            dim, heads if cond_heads is None else cond_heads,
            mlp_ratio=mlp_ratio, grad_checkpoint=grad_checkpoint,
        )
        block = DiTBlock if use_adaln else TransformerBlock
        self.blocks = nn.ModuleList([block(dim, heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, dim)  # 速度头（§4.1 Flow 生成）
        if score_enabled:
            # EBReg 反塌缩 score 头（§2.2.9 速度-分数对偶：与速度头共享主干）。
            # 小非零初始化（std=0.02）：零初始化时 score_head.weight=0，共享主干通过 score_head
            # 拿到的梯度 = weightᵀ·upstream = 0 → 主干拿不到梯度；主预训 flow_in_pretrain 关闭时
            # 主干唯一梯度来源就是 score_dsm，故零初始化下主干永远学不起来、score_dsm 钉在 init
            # 地板（实测 112 步不降）。小非零从 step 0 给主干非零梯度，打破冷启动；score_anchor
            # 在 S1 门控为 0，故初始 s≈O(0.02) 的小偏置不影响早期，S2 启用前 DSM 已能训出非零 score。
            self.score_head = nn.Linear(dim, dim)
            nn.init.normal_(self.score_head.weight, std=0.02)
            nn.init.zeros_(self.score_head.bias)

    def _trunk(self, z_t, condition_embedding, c=None, source_valid=None,
               target_valid=None):
        """共享主干；``condition_embedding`` 由调用方按 t 或 σ 独立编码。

        ``c`` 为 [B,Ls,d] 的源 token，``source_valid`` 为其可选 bool mask
        （True=有效）。cross-attention 以 z_t 的 Lq 个 token 为 query，因此
        Lq 与 Ls 可以不同；不使用 c 的全局池化。``target_valid`` 只屏蔽主干
        self-attention 的 pad key，不改变 query 形状或条件嵌入。
        """
        cond = None
        if c is not None:
            cond = self.cond_reader(z_t, c, source_valid=source_valid)
        if self.use_adaln:
            # AdaLN 的时间向量仍逐 block 调制；源模态逐 token 条件加到初始 h。
            h = z_t if cond is None else z_t + cond
            for blk in self.blocks:
                h = _ckpt(blk, h, condition_embedding, target_valid,
                          enabled=self.grad_checkpoint, training=self.training)
            return self.norm(h)
        h = z_t + condition_embedding.unsqueeze(1)  # 时间加法注入 [B, 1, d]
        if cond is not None:
            h = h + cond
        for blk in self.blocks:
            h = _ckpt(blk, h, target_valid,
                      enabled=self.grad_checkpoint, training=self.training)
        return self.norm(h)

    def forward(self, z_t, t, c=None, source_valid=None, target_valid=None):
        time_emb = self.time_embed(t)
        if source_valid is None and target_valid is None:
            h = self._trunk(z_t, time_emb, c)
        else:
            h = self._trunk(
                z_t, time_emb, c, source_valid=source_valid, target_valid=target_valid)
        return self.head(h)

    def score(self, z_tilde, sigma, c=None, source_valid=None, target_valid=None):
        """EBReg 反塌缩 score 场（§2.2.9）：s_ψ(z̃, σ)，与速度头共享主干。

        数学根基（Lean `velocity_score_duality`）：OT 直线路径下速度 u 与 score s 满足
        (1-t)·s = t·u - z_t，故 score 与速度是同一向量场的仿射变换，可共享主干只换一个头。
        sigma 为高斯噪声尺度，经独立 sigma_embed 编码；z_tilde = z + σ·ε。
        它与 Flow 的 OT 插值时间 t 不再共用条件 MLP，但共享主干。
        """
        if not self.score_enabled:
            raise RuntimeError("score 头未启用（构造 VelocityField 时需 score_enabled=True）")
        sigma_emb = self.sigma_embed(sigma)
        if source_valid is None and target_valid is None:
            # 保留旧调用签名，兼容只接受三个位置参数的模块/测试替身。
            h = self._trunk(z_tilde, sigma_emb, c)
        else:
            h = self._trunk(z_tilde, sigma_emb, c, source_valid=source_valid,
                            target_valid=target_valid)
        return self.score_head(h)


def _flow_mse(v_pred, target, target_valid=None):
    """速度 MSE；给定 target_valid 时只归一化有效目标 token/元素。

    ``target_valid`` 可为 [B,L]（True=有效目标 token）或可广播到 [B,L,d]
    的元素 mask。None 时严格保持原跨 B,L,d 的全元素 mean；有效集合为空时
    返回与 ``v_pred`` 相连的精确零，避免除零并保留零梯度路径。
    """
    error2 = (v_pred - target).pow(2)
    if target_valid is None:
        return error2.mean()
    valid = target_valid.to(device=v_pred.device)
    if valid.ndim == error2.ndim - 1:
        valid = valid.unsqueeze(-1)
    valid = valid.to(dtype=error2.dtype).expand_as(error2)
    denom = valid.sum()
    # denom>0 时是「有效元素平方误差和 / 有效元素数」；空集合不做 0/0。
    masked_mean = (error2 * valid).sum() / denom.clamp_min(1.0)
    empty_zero = v_pred.sum() * 0.0
    return torch.where(denom > 0, masked_mean, empty_zero)


def flow_loss(velocity, z_1, target_valid=None):
    """无条件 Flow Matching 损失（§4.1.2，欧氏 OT 直线基线）。

    z_0~N(0,I)，t~U[0,1]，z_t=(1-t)z_0+t z_1，回归 v_ψ(z_t,t)→z_1-z_0。
    z_1 应为冻结目标潜变量（§4.2(e)：Flow 阶段 E_ξ 冻结，只训 v_ψ）。
    ``target_valid`` 可选地排除 padding 目标 token；默认仍为全元素 mean。
    """
    b, _, _ = z_1.shape
    device = z_1.device
    z_0 = torch.randn_like(z_1)
    t = torch.rand(b, device=device)
    t_exp = t.view(b, 1, 1)
    z_t = (1.0 - t_exp) * z_0 + t_exp * z_1
    v_pred = velocity(z_t, t)
    target = z_1 - z_0
    return _flow_mse(v_pred, target, target_valid)


def conditional_flow_loss(velocity, c, z_1, source_valid=None, target_valid=None):
    """条件 Flow Matching 损失（§4.1.2 条件变体，§4.1.8）。

    c = 条件潜变量（源模态，冻结），z_1 = 目标潜变量（冻结），z_0~N(0,I)（§4.4 熵源）。
    z_t=(1-t)z_0+t z_1，回归 v_ψ(z_t,t,c)→z_1-z_0。c 由逐 query token 的
    cross-attention 读取；``source_valid`` 标记 c 的有效源 token，
    ``target_valid`` 可选地排除 padding 目标 token 并按有效元素归一化。
    """
    b, _, _ = z_1.shape
    device = z_1.device
    z_0 = torch.randn_like(z_1)
    t = torch.rand(b, device=device)
    t_exp = t.view(b, 1, 1)
    z_t = (1.0 - t_exp) * z_0 + t_exp * z_1
    if source_valid is None:
        # 兼容只接受 (z,t,c) 的旧 velocity / 测试替身；真实字段默认行为不变。
        v_pred = velocity(z_t, t, c=c)
    else:
        v_pred = velocity(z_t, t, c=c, source_valid=source_valid)
    target = z_1 - z_0
    return _flow_mse(v_pred, target, target_valid)


def _valid_element_mean(value, valid, zero_connected):
    """Mean over valid [B,L] tokens × d; empty set returns a connected zero."""
    if valid is None:
        return value.mean()
    mask = valid.to(device=value.device, dtype=torch.bool)
    if mask.shape != value.shape[:2]:
        raise ValueError(f"valid 形状 {tuple(mask.shape)} 必须匹配 {tuple(value.shape[:2])}")
    weights = mask.unsqueeze(-1).to(value.dtype)
    denom = weights.sum() * value.size(-1)
    masked = (value * weights).sum() / denom.clamp_min(1.0)
    return torch.where(denom > 0, masked, zero_connected)


def denoising_score_loss(velocity, z, sigma_min=0.01, sigma_max=1.0, valid=None):
    """EBReg 去噪 score matching（§2.2.9）：训练 score 头 s_ψ 拟合当前潜分布 Z 的 score。

    z̃ = z + σ·ε, ε~N(0,I)，回归 s_ψ(z̃,σ) → -ε/σ（去噪方向），λ(σ)=σ² 加权
    （DSM 标准权重，σ 小时 target=-ε/σ 发散，乘 σ² 后等价于噪声预测 ‖σ·s+ε‖² 数值稳定）。
    z 用 detach：score 网络只学 score 场，encoder 的更新由 score_anchor_loss 单独驱动。
    给定 valid 时，主干 self-attention 屏蔽无效 key，损失按有效 B·L·d 元素均值；
    None 保留旧的全元素均值和无 mask 主干调用。
    """
    b, _, _ = z.shape
    device = z.device
    sigma = torch.rand(b, device=device) * (sigma_max - sigma_min) + sigma_min
    eps = torch.randn_like(z)
    z_tilde = z.detach() + sigma.view(b, 1, 1) * eps
    if valid is None:
        s_pred = velocity.score(z_tilde, sigma)
    else:
        s_pred = velocity.score(z_tilde, sigma, target_valid=valid)
    target = -eps / sigma.view(b, 1, 1)
    weight = (sigma ** 2).view(b, 1, 1)
    per_element = (s_pred - target).pow(2) * weight
    return _valid_element_mean(per_element, valid, s_pred.sum() * 0.0)


def score_anchor_loss(z, score_fn, sigma=0.1, valid=None):
    """EBReg 尺度修正锚：mean(z + (1+σ²) s_ψ(z,σ))²，score 网络 stop-gradient。

    默认对当前模态的全部 ``B*L*d`` 个元素取 mean，而不是逐序列均值、
    逐 token 求和或只除以 d。因此 B=1 且 valid=None 时 N=L*d，
    每个元素的梯度带 1/(L*d) 因子（共享编码器的总参数梯度仍由各元素累加）。
    显式传入 valid 时改为只对有效 token 的 ``N_valid*d`` 个元素取均值，并把
    target valid 传给 score 主干；这是可选的新口径，默认值不改变旧训练权重。

    对 Z~N(0,cI) 加独立高斯噪声 σ，平滑分布为 N(0,(c+σ²)I)，最优 score 为
    s*=-z/(c+σ²)。原公式 z+s* 的高斯零点是 c+σ²=1；乘 (1+σ²) 后，理想锚为
    z(1-(1+σ²)/(c+σ²))，其非零高斯样本零点回到 c=1。σ=0 时退化为 z+s。

    这只是理想高斯 score 的尺度结论，不保证近似 score 已收敛，也不排除
    z=0 或共同均值 delta 塌缩：这些点上锚仍可能为 0 或只提供均值方向梯度。
    """
    sigma_t = torch.as_tensor(sigma, dtype=z.dtype, device=z.device)
    sigma_time = sigma_t
    if sigma_t.ndim == 1 and z.ndim >= 2 and sigma_t.numel() == z.size(0):
        # 真实 score 网络的时间嵌入需要 [B]，而逐元素缩放需要 [B,1,1]。
        sigma_scale = sigma_t.view(z.size(0), *([1] * (z.ndim - 1)))
    else:
        sigma_scale = sigma_t
    with torch.no_grad():
        if valid is None:
            s = score_fn(z, sigma_time)
        else:
            s = score_fn(z, sigma_time, target_valid=valid)
    anchor = z + (1.0 + sigma_scale.square()) * s
    return _valid_element_mean(anchor.pow(2), valid, z.sum() * 0.0)


def projection_components(readout_weight, eps=1e-6):
    """读出层权重 W=J_D [V,d] → 右奇异向量 V_r [d,r]，正交投影 P_z=V_r V_r^T（§4.1.7 软投影）。

    P_z 投影到 im J_D^T（token 区分方向），核方向（token 内自由度）被投影掉。
    当 V>=d 满列秩时 r=d、P_z=I（退化为欧氏）。返回 V_r [d,r]；
    应用 P_z v = V_r(V_r^T v)，O(L·d·r)。冻结解码器时可预计算一次、摊销到每步。
    """
    W = readout_weight.detach().float()
    _, S, Vh = torch.linalg.svd(W, full_matrices=False)  # Vh [min(V,d), d]
    r = int((S > eps * S.max()).sum().item())
    return Vh[:r].T.contiguous()  # [d, r]


def _projection_apply(P):
    """构造投影函数，并按输入 dtype/device 缓存转换后的 P。

    P 由 fp32 SVD 得到；CUDA 推理常为 bf16，若直接相乘会 dtype 报错。
    不在每个 solver stage 重复 ``P.to(v.dtype)``，每种 dtype/device 只转换一次。
    """
    casts = {}

    def project(v):
        key = (v.device, v.dtype)
        p = casts.get(key)
        if p is None:
            p = P.to(device=v.device, dtype=v.dtype)
            casts[key] = p
        return v @ p

    return project


def make_projection(readout_weight, eps=1e-6):
    """把读出层权重转成软投影算子 v ↦ P_z v（[B,L,d] → [B,L,d]）。"""
    V_r = projection_components(readout_weight, eps)
    P = V_r @ V_r.t()  # [d,d] 对称幂等
    return _projection_apply(P)


def cached_projection(cache, key, readout_weight, eps=1e-6):
    """按 key 缓存投影；满列秩时返回 None，让采样循环跳过恒等 P 的乘法。

    与直接调用 make_projection 不同，这里保留“P=I 无需应用”的优化；
    None 也会缓存，避免每次生成重复 SVD。
    """
    if key not in cache:
        W = readout_weight.detach().float()
        _, S, Vh = torch.linalg.svd(W, full_matrices=False)
        r = int((S > eps * S.max()).sum().item())
        if r == W.size(1):
            cache[key] = None
        else:
            V_r = Vh[:r].T.contiguous()
            P = V_r @ V_r.t()
            cache[key] = _projection_apply(P)
    return cache[key]


@torch.no_grad()
def euler_sample(velocity, z_0, n_steps, projection=None, solver="euler", c=None,
                 source_valid=None):
    """潜空间采样（§4.1.4）：欧氏 OT 直线基线的 ODE 积分，可选软投影 retraction（§4.1.7）。

    solver 控制数值积分器：
      - "euler"：一阶显式 Euler，z_{t+dt} = z_t + v(z_t, t) dt（默认，§4.1.4）；
      - "midpoint"：二阶中点法，z_{t+dt} = z_t + v(z_t + v·dt/2, t+dt/2) dt；
      - "heun"：二阶 Heun（改进 Euler），z_{t+dt} = z_t + (k1 + k2)/2 · dt。
    高阶求解器同一步数下截断误差更小，等价于间接减少所需步数；但每步要评估速度场两次，
    单步成本约 ×2，仅在步数敏感（低步数）时更划算。

    ``c`` 为可选条件 latent ``[B,Ls,d]``，``source_valid`` 为其可选源 token
    mask；Euler/midpoint/Heun 的每一次速度求值（含中间阶段）都使用同一条件，
    不能只在第一步或无条件分支传入。``c`` 的位置参数顺序保持不变。
    """
    device = z_0.device
    b = z_0.size(0)
    z = z_0
    dt = 1.0 / max(1, n_steps)

    def _eval(z_t, t):
        # source_valid=None 时不新增关键字，兼容旧的三参数 velocity / 测试替身。
        if source_valid is None:
            return velocity(z_t, t, c=c)
        return velocity(z_t, t, c=c, source_valid=source_valid)

    for i in range(n_steps):
        t = torch.full((b,), i * dt, device=device)
        if solver == "euler":
            v = _eval(z, t)
            if projection is not None:
                v = projection(v)
            z = z + v * dt
        elif solver == "midpoint":
            k1 = _eval(z, t)
            if projection is not None:
                k1 = projection(k1)
            k2 = _eval(z + 0.5 * k1 * dt, t + 0.5 * dt)
            if projection is not None:
                k2 = projection(k2)
            z = z + k2 * dt
        elif solver == "heun":
            k1 = _eval(z, t)
            if projection is not None:
                k1 = projection(k1)
            k2 = _eval(z + k1 * dt, t + dt)
            if projection is not None:
                k2 = projection(k2)
            z = z + 0.5 * (k1 + k2) * dt
        else:
            raise ValueError(f"未知 solver: {solver}（可选 euler / midpoint / heun）")
    return z


def smoke():
    """VelocityField 冒烟：验证前向有限、flow_loss 下降、Euler 采样有限。"""
    torch.manual_seed(0)
    dim, depth, heads, L = 64, 2, 4, 16
    vel = VelocityField(dim, depth, heads)
    z_1 = torch.randn(4, L, dim)
    print(f"参数: {sum(p.numel() for p in vel.parameters())/1e3:.2f}K")
    losses = []
    opt = torch.optim.AdamW(vel.parameters(), lr=1e-3)
    for _ in range(20):
        opt.zero_grad()
        loss = flow_loss(vel, z_1)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    print(f"flow_loss: {losses[0]:.3f} -> {losses[-1]:.3f}")
    z_0 = torch.randn(4, L, dim)
    z_1_hat = euler_sample(vel, z_0, n_steps=8)
    print(f"采样有限: {torch.isfinite(z_1_hat).all().item()} | z 范数 {z_1_hat.norm():.2f}")

    # 软投影 retraction（§4.1.7）：验证 P_z 幂等/对称/秩，及投影后采样有限。
    W = torch.randn(30, dim) * 0.1  # 模拟 V<d 的 char 读出层（V=30 < d=64）
    V_r = projection_components(W)
    P = V_r @ V_r.t()
    print(f"软投影: r={V_r.size(1)} | 幂等 {(P @ P - P).abs().max():.2e} | 对称 {(P - P.t()).abs().max():.2e}")
    z_1_hat_p = euler_sample(vel, z_0, n_steps=8, projection=make_projection(W))
    print(f"投影采样有限: {torch.isfinite(z_1_hat_p).all().item()} | z 范数 {z_1_hat_p.norm():.2f}")

    # 条件流（§4.1.8）：c 条件注入，验证损失下降。
    c = torch.randn(4, L, dim)
    cond = []
    opt2 = torch.optim.AdamW(vel.parameters(), lr=1e-3)
    for _ in range(20):
        opt2.zero_grad()
        loss = conditional_flow_loss(vel, c, z_1)
        loss.backward()
        opt2.step()
        cond.append(loss.item())
    print(f"条件 flow_loss: {cond[0]:.3f} -> {cond[-1]:.3f}")

    # DiT 主干（AdaLN-Zero）：验证前向/损失下降/采样有限。
    vel_adaln = VelocityField(dim, depth, heads, use_adaln=True)
    print(f"DiT(AdaLN-Zero) 参数: {sum(p.numel() for p in vel_adaln.parameters())/1e3:.2f}K")
    opt3 = torch.optim.AdamW(vel_adaln.parameters(), lr=1e-3)
    a = [flow_loss(vel_adaln, z_1)]
    for _ in range(19):
        opt3.zero_grad()
        loss = flow_loss(vel_adaln, z_1)
        loss.backward()
        opt3.step()
        a.append(loss.item())
    z_1_hat_d = euler_sample(vel_adaln, z_0, n_steps=8)
    print(f"DiT flow_loss: {a[0]:.3f} -> {a[-1]:.3f} | 采样有限 {torch.isfinite(z_1_hat_d).all().item()}")


if __name__ == "__main__":
    smoke()
