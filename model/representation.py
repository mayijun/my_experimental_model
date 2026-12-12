"""表征层 Z：JEPA 潜预测器与目标编码器 EMA 更新（math.md §2.2、§3.5）。

- LatentPredictor（P_φ）：在 Z 内把掩码上下文的潜变量预测成干净目标潜变量；
- update_target：目标编码器 EMA 跟踪在线编码器，提供 stop-gradient 目标。

PSCO（§3.7.3）的算子迭代层也挂在表征层，见 model/psco.py。
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import _ckpt


class LatentPredictor(nn.Module):
    """P_φ：在 Z 内把掩码上下文的潜变量预测成干净目标潜变量（逐位置共享 MLP）。"""

    def __init__(self, dim, mlp_ratio=4.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, context):
        return self.net(context)  # [B,L,d] -> [B,L,d]


class RelationFieldReader(nn.Module):
    """DEV §2.14：低秩多通道 query–source 门控关系读取。

    每个 query 对有效 source 做平均聚合；``lambda=0`` 只保留源值通路，
    ``lambda>0`` 加入 ``c(q) * d(s)`` 乘性项。消息为空时为零并保留 query
    残差，这与旧 CrossModalReader 的整行置零语义不同。
    """

    def __init__(self, dim, heads, mlp_ratio=4.0, grad_checkpoint=False,
                 depth=1, relation_k=4, relation_rank=16,
                 relation_lambda=1.0, relation_eta=1.0):
        super().__init__()
        if relation_k <= 0 or relation_rank <= 0:
            raise ValueError("relation_field_k/rank 必须为正")
        self.dim = dim
        self.relation_k = int(relation_k)
        self.rank = int(relation_rank)
        self.relation_lambda = float(relation_lambda)
        self.relation_eta = float(relation_eta)
        self.a = nn.ModuleList(nn.Linear(dim, self.rank, bias=False)
                               for _ in range(self.relation_k))
        self.b = nn.ModuleList(nn.Linear(dim, self.rank, bias=False)
                               for _ in range(self.relation_k))
        self.c = nn.ModuleList(nn.Linear(dim, self.rank, bias=False)
                               for _ in range(self.relation_k))
        self.d = nn.ModuleList(nn.Linear(dim, self.rank, bias=False)
                               for _ in range(self.relation_k))
        self.v = nn.ModuleList(nn.Linear(dim, self.rank, bias=False)
                               for _ in range(self.relation_k))
        self.o = nn.ModuleList(nn.Linear(self.rank, dim, bias=False)
                               for _ in range(self.relation_k))
        self.beta = nn.Parameter(torch.zeros(self.relation_k))
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.grad_checkpoint = grad_checkpoint

    def _attend(self, q, source, source_valid):
        B, Lq, _ = q.shape
        Ls = source.size(1)
        if source_valid is None:
            valid = torch.ones(B, Ls, dtype=torch.bool, device=q.device)
        else:
            valid = source_valid.to(device=q.device, dtype=torch.bool)
        valid_f = valid.to(q.dtype)
        count = valid_f.sum(dim=1).clamp_min(1.0)
        msg = q.new_zeros(B, Lq, self.dim)
        scale = self.rank ** -0.5
        for k in range(self.relation_k):
            aq = self.a[k](q)
            bs = self.b[k](source)
            cq = self.c[k](q)
            ds = self.d[k](source)
            vs = self.v[k](source)
            score = torch.einsum("bqr,bsr->bqs", aq, bs) * scale + self.beta[k]
            gate = torch.sigmoid(score) * valid_f.unsqueeze(1)
            # w = v(s) + lambda*c(q)*d(s)); gate 对 j 求和后按有效 N 平均。
            value = vs.unsqueeze(1) + self.relation_lambda * cq.unsqueeze(2) * ds.unsqueeze(1)
            weighted = gate.unsqueeze(-1) * value
            aggregated = weighted.sum(dim=2) / count.view(B, 1, 1)
            msg = msg + self.o[k](aggregated)
        has_source = valid.any(dim=1).view(B, 1, 1).to(msg.dtype)
        return msg * has_source

    def forward(self, q, source, q_valid=None, source_valid=None):
        msg = _ckpt(self._attend, q, source, source_valid,
                    enabled=self.grad_checkpoint, training=self.training)
        x = q + self.relation_eta * msg
        x = x + self.mlp(self.norm2(x))
        if q_valid is not None:
            x = x * q_valid.to(device=q.device, dtype=x.dtype).unsqueeze(-1)
        return x


class _SurrogateSpike(torch.autograd.Function):
    """前向硬阈值，反向使用 C66 约定的盒形 surrogate derivative。"""

    @staticmethod
    def forward(ctx, v, theta):
        ctx.save_for_backward(v)
        ctx.theta = float(theta)
        return (v >= theta).to(v.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (v,) = ctx.saved_tensors
        grad_v = ((v - ctx.theta).abs() <= 0.5).to(grad_output.dtype)
        return grad_output * grad_v, None


class ReaderSpikingAdapter(nn.Module):
    """DEV C66/§2.2.16-c66：逐位置 Q 支路非线性残差。

    ``lif`` 每个前向、每个 query 位置从 v=0 开始，执行带硬 reset 的有限
    时间步；``gelu`` 是等参连续对照。输出投影零初始化，因此初始时严格等价
    于没有适配器。没有跨样本或跨 optimizer step 的膜状态。
    """

    def __init__(self, dim, mode="lif", ratio=0.25, beta=0.9,
                 threshold=0.5, steps=4, gamma=1.0):
        super().__init__()
        if mode not in ("lif", "gelu"):
            raise ValueError("q_adapter mode 只支持 lif|gelu")
        if not math.isfinite(float(ratio)) or ratio <= 0.0:
            raise ValueError("q_adapter_ratio 必须为正有限数")
        if not math.isfinite(float(beta)) or not 0.0 <= beta <= 1.0:
            raise ValueError("q_adapter_beta 必须是 [0,1] 内的有限数")
        if not math.isfinite(float(threshold)) or threshold <= 0.0:
            raise ValueError("q_adapter_threshold 必须为正有限数")
        if int(steps) < 1:
            raise ValueError("q_adapter_steps 必须 >= 1")
        if not math.isfinite(float(gamma)) or gamma <= 0.0:
            raise ValueError("q_adapter_gamma 必须为正有限数")
        hidden = max(1, int(math.ceil(dim * float(ratio))))
        self.mode = mode
        self.beta = float(beta)
        self.threshold = float(threshold)
        self.steps = int(steps)
        self.gamma = float(gamma)
        self.norm = nn.LayerNorm(dim)
        self.inp = nn.Linear(dim, hidden)
        self.out = nn.Linear(hidden, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _activation(self, q):
        x = self.inp(self.norm(q))
        if self.mode == "gelu":
            return F.gelu(x)
        # v 不跨 batch、位置、microbatch 或 optimizer step 保存。
        v = torch.zeros_like(x)
        spikes = torch.zeros_like(x)
        for _ in range(self.steps):
            v = self.beta * v + (1.0 - self.beta) * x
            s = _SurrogateSpike.apply(v, self.threshold)
            v = v - s * self.threshold
            spikes = spikes + s
        return spikes / float(self.steps)

    def forward(self, q):
        return q + self.gamma * self.out(self._activation(q))


class CrossModalReader(nn.Module):
    """共同 Z 内的 target-query → source-token cross-attention。

    Q 与 K/V 都必须是 d 维 Z 状态；不接受前端 hidden 或编码器 K/V cache。
    source_valid=False 的位置不参与 softmax；整行无有效 source 时输出零。
    """

    def __init__(self, dim, heads, mlp_ratio=4.0, grad_checkpoint=False, depth=1,
                 q_adapter="none", q_adapter_ratio=0.25, q_adapter_beta=0.9,
                 q_adapter_threshold=0.5, q_adapter_steps=4, q_adapter_gamma=1.0,
                 norm_position="pre"):
        super().__init__()
        if norm_position not in ("pre", "post"):
            raise ValueError("norm_position 只支持 pre|post")
        self.norm_position = norm_position
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        if self.head_dim * heads != dim:
            raise ValueError(f"dim({dim}) 必须能被 heads({heads}) 整除")
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        if q_adapter == "none":
            self.q_adapter = None
        else:
            # 不让新支路的随机初始化改变其后 decoder 的随机流；同 seed 的
            # none/gelu/lif 对照因此只增加适配器参数，而非重新初始化下游。
            with torch.random.fork_rng():
                self.q_adapter = ReaderSpikingAdapter(
                    dim, mode=q_adapter, ratio=q_adapter_ratio, beta=q_adapter_beta,
                    threshold=q_adapter_threshold, steps=q_adapter_steps,
                    gamma=q_adapter_gamma)
        self.grad_checkpoint = grad_checkpoint

    def _attend(self, q, source, source_valid):
        B, Lq, d = q.shape
        Ls = source.size(1)
        # Q 来自目标 query，K/V 来自源共同 Z；三者宽度均为 d。
        q_proj = nn.functional.linear(q, self.qkv.weight[:self.dim], self.qkv.bias[:self.dim])
        k_proj = nn.functional.linear(source, self.qkv.weight[self.dim:2*self.dim],
                                      self.qkv.bias[self.dim:2*self.dim])
        v_proj = nn.functional.linear(source, self.qkv.weight[2*self.dim:],
                                      self.qkv.bias[2*self.dim:])
        qv = q_proj.view(B, Lq, self.heads, self.head_dim).transpose(1, 2)
        kv = k_proj.view(B, Ls, self.heads, self.head_dim).transpose(1, 2)
        vv = v_proj.view(B, Ls, self.heads, self.head_dim).transpose(1, 2)
        if source_valid is None:
            key_mask = None
            has_source = torch.ones(B, dtype=torch.bool, device=q.device)
        else:
            source_valid = source_valid.to(device=q.device, dtype=torch.bool)
            has_source = source_valid.any(dim=1)
            # 全空行临时允许全部 key 以避免 NaN；随后用 has_source 将输出显式置零。
            safe = torch.where(has_source.unsqueeze(1), source_valid,
                               torch.ones_like(source_valid))
            key_mask = safe.unsqueeze(1).unsqueeze(1)
        h = F.scaled_dot_product_attention(qv, kv, vv, attn_mask=key_mask)
        h = h.transpose(1, 2).contiguous().view(B, Lq, d)
        h = self.out(h)
        if source_valid is not None:
            h = h * has_source.view(B, 1, 1).to(h.dtype)
        return h

    def forward(self, q, source, q_valid=None, source_valid=None):
        if self.q_adapter is not None:
            q = self.q_adapter(q)
        h = _ckpt(self._attend, q, source, source_valid,
                  enabled=self.grad_checkpoint, training=self.training)
        if self.norm_position == "post":
            x = self.norm1(q + h)
            x = self.norm2(x + self.mlp(x))
        else:
            x = q + self.norm1(h)
            x = x + self.mlp(self.norm2(x))
        if source_valid is not None:
            has_source = source_valid.to(device=q.device, dtype=torch.bool).any(dim=1)
            x = x * has_source.view(-1, 1, 1).to(x.dtype)
        if q_valid is not None:
            x = x * q_valid.to(device=q.device, dtype=x.dtype).unsqueeze(-1)
        return x


class LinearSourceReader(nn.Module):
    """线性源 reader（诊断，默认不启用）：masked mean(source) → Linear → query。

    与 `CrossModalReader` 的 attention 路径不同，源信息只经过一次线性映射和
    masked 均值；若 decoder 仍能重建目标，源 Z 必须以线性方式携带对应身份。
    这是有意的瓶颈/诊断，不是默认架构；空 source 行输出零，q_valid 置零。
    """

    def __init__(self, dim, heads=1, mlp_ratio=4.0, grad_checkpoint=False,
                 **kwargs):
        super().__init__()
        self.dim = int(dim)
        self.source_proj = nn.Linear(self.dim, self.dim)
        self.norm = nn.LayerNorm(self.dim)
        self.grad_checkpoint = bool(grad_checkpoint)

    def forward(self, q, source, q_valid=None, source_valid=None):
        if q.ndim != 3 or source.ndim != 3:
            raise ValueError("LinearSourceReader 需要 [B,L,d]/[B,N,d]")
        if source_valid is None:
            mean = source.mean(dim=1)
            has = torch.ones(q.size(0), dtype=torch.bool, device=q.device)
        else:
            valid = source_valid.to(device=q.device, dtype=source.dtype)
            denom = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
            mean = (source * valid.unsqueeze(-1)).sum(dim=1) / denom
            has = source_valid.to(device=q.device, dtype=torch.bool).any(dim=1)
            mean = mean * has.unsqueeze(-1).to(mean.dtype)
        h = self.source_proj(mean).unsqueeze(1)
        x = q + self.norm(h)
        if source_valid is not None:
            x = x * has.view(-1, 1, 1).to(x.dtype)
        if q_valid is not None:
            x = x * q_valid.to(device=q.device, dtype=x.dtype).unsqueeze(-1)
        return x


def teacher_bank_key(t, weight, queue_rows=None, center=True, eps=1e-6):
    """§2.2.38 P0 bank 头的样本级 key：``normalize(W t - μ)``（opt-in 读出）。

    ``t`` 是冻结教师最终 pooler ``[B,D]``；``weight`` 是已训练的线性头
    ``[d,D]``；``queue_rows`` 是历史原始教师特征 ``[M,D]``，用于估计中心
    ``μ = mean(W queue_rows)``。返回 L2 归一化的 ``[B,d]``。

    该函数只服务样本级读出/检索，不进入 JEPA 预测、掩码重建、reader 或
    decoder；它沿用 §2.2.38 的固定 key 几何，不训练、不改变教师。队列为空时
    不中心化；这与 P0 bank 训练时的队列中心化在同一坐标系内。
    """
    import torch.nn.functional as F
    if t.ndim != 2 or weight.ndim != 2:
        raise ValueError("teacher_bank_key 需要 t [B,D] 与 weight [d,D]")
    if int(t.size(1)) != int(weight.size(1)):
        raise ValueError("教师特征维度与 bank 头输入维度不一致")
    k = t.float() @ weight.float().t()
    if center and queue_rows is not None and int(queue_rows.numel()) > 0:
        if int(queue_rows.size(1)) != int(weight.size(1)):
            raise ValueError("queue_rows 维度与 bank 头输入维度不一致")
        mu = (queue_rows.float() @ weight.float().t()).mean(dim=0, keepdim=True)
        k = k - mu
    return F.normalize(k, dim=-1, eps=eps)


def hybrid_sample_z(g_i, g_t, content_i, content_t, content_weight=0.5, eps=1e-6):
    """§2.2.30/§2.2.36 样本级 Z 接口：``[normalize(g); w*normalize(content)]``。

    g 是冻结教师 pooler 经固定 JL 投影的确定性全局 token（对齐由构造保证）；
    content 是学生内容池化。两者都只做样本级读出/检索，不进入 JEPA 预测、
    掩码重建或 reader source，因此不构成全图泄漏。w=0 时逐位等于 g-only；
    w=0.5 在 103 候选 holdout 上保留 g-only 的 8.7%/3.9%（hybrid 8.7%/2.9%）。
    """
    import torch.nn.functional as F
    w = float(content_weight)
    hi = torch.cat([F.normalize(g_i, dim=-1, eps=eps),
                    w * F.normalize(content_i, dim=-1, eps=eps)], dim=-1)
    ht = torch.cat([F.normalize(g_t, dim=-1, eps=eps),
                    w * F.normalize(content_t, dim=-1, eps=eps)], dim=-1)
    return hi, ht


def _ema_params(online, target, decay):
    """对两个同构模块逐参数 EMA：target ← μ·target + (1−μ)·online。

    在线冻结参数（如共享的 SigLIP 视觉塔）不是学生，不参与 EMA；其 target 可能
    与 online 是同一对象，若不跳过会每步被 μ 缩小。可训练投影层不在此列。
    """
    for o, t in zip(online.parameters(), target.parameters()):
        if not o.requires_grad:
            continue
        t.mul_(decay).add_(o, alpha=1.0 - decay)


def _clean_param_name(name):
    """去掉 torch.compile 的 _orig_mod 包装，保留模块内相对名称。"""
    return name.replace("._orig_mod.", ".").replace("_orig_mod.", "")


def _ema_thin_params(online, target, decay):
    """EMA 模态前端参数；共享 ``core.*`` 由顶层 shared core 单独更新一次。"""
    online_params = {_clean_param_name(n): p for n, p in online.named_parameters()}
    for nt, t in target.named_parameters():
        if nt.startswith("core."):
            continue
        o = online_params.get(nt)
        if o is None:
            raise RuntimeError(f"EMA 薄接口参数 {nt} 在在线编码器中不存在")
        if not o.requires_grad:
            continue
        t.mul_(decay).add_(o, alpha=1.0 - decay)


@torch.no_grad()
def update_target(model, decay, scope="joint"):
    """ξ ← μξ + (1−μ)θ，让 JEPA 目标缓慢移动（stop-gradient 防表征塌缩）。

    ``scope`` 与 optimizer 更新掩码一致：joint 更新全部 EMA；text/image 只更新
    对应模态的 thin encoder。共享主干仅在 joint 时更新，避免 text/image 轮值时
    共享 target 朝未更新的 online 持续漂移。

    share_trunk=True 时：共享主干只 EMA 一次（shared_online→shared_target），
    避免因图文都引用同一 trunk 而被 EMA 两次（decay 会变成 μ²）；薄接口各自 EMA。
    """
    if scope not in ("joint", "text", "image"):
        raise ValueError(f"unknown EMA update scope: {scope}")
    if model.shared_online is not None:
        if scope == "joint":
            _ema_params(model.shared_online, model.shared_target, decay)
        for modality, online, target in (
                ("image", model.image_online, model.image_target),
                ("text", model.text_online, model.text_target)):
            if scope == "joint" or scope == modality:
                _ema_thin_params(online, target, decay)
    else:
        for modality, online, target in (
                ("image", model.image_online, model.image_target),
                ("text", model.text_online, model.text_target)):
            if scope == "joint" or scope == modality:
                _ema_params(online, target, decay)
