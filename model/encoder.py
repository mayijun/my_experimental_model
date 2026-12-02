"""编码器：图像 / 文本 → 共享潜空间 Z（math.md §2）。

E^I 与 E^T 各自把模态编译进同一个连续潜空间 Z = [B, L, d]，并支持掩码输入
（图像换 mask_token、文本换 mask_id），供 JEPA 潜预测使用。
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .psco import associative_scan


def _ckpt(fn, *args, enabled, training):
    """梯度检查点（显存优化）：训练且开启时重计算该层，省激活显存；否则直接前向。

    仅在线（grad enabled）路径做检查点；target 编码器在 no_grad 下（stop-gradient），
    输入不 requires_grad，use_reentrant=False 会报错，故用 is_grad_enabled 跳过。
    """
    if enabled and training and torch.is_grad_enabled():
        return checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)


def _rescale_residual(linear, scale):
    """B″-2（math.md §2.2.8.1）：残差分支输出投影初始化缩放到 std=scale 且 bias 置零。

    抑制根因②（深层残差范数爆炸，InitCollapse.residual_norm_growth →
    bounded_diff_large_norm_collapse）：每块残差扰动 Δ_l 的输出范数随缩放下降，
    逐层累加的 ‖h^(L)‖ 不再线性膨胀；bias 置零同步消除残差分支的输入无关共模偏移。
    去 CLS 后 readout 自始输入依赖，缩放不会把读出冻死在输入无关初值（math.md §2.2.8.1）。
    """
    nn.init.normal_(linear.weight, mean=0.0, std=scale)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)


class SelfAttention(nn.Module):
    """多头自注意力（§2.2.5 成熟模块）：QKV 一次投影 + F.scaled_dot_product_attention。

    数学上与 nn.MultiheadAttention 等价（同为 softmax(QKᵀ/√d_h)V），仅换内核：
    GPU 上自动分派 FlashAttention / Memory-Efficient Attention，CPU 回退到原生实现，
    不改变注意力公式、输出形状或参数量级。满足 §2.2.5「中型优先接入 FlashAttention」。
    """

    def __init__(self, dim, heads):
        super().__init__()
        assert dim % heads == 0, f"dim({dim}) 必须能被 heads({heads}) 整除"
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.out = nn.Linear(dim, dim, bias=True)

    def forward(self, x):
        B, L, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v)  # [B, heads, L, head_dim]
        y = y.transpose(1, 2).contiguous().view(B, L, self.dim)
        return self.out(y)


class AttnPool(nn.Module):
    """可学习 query 的注意力池化（math.md §2.2.8.1.2 命题 A）：替代 token 均值池化读出。

    单头、无额外投影（k=v=输入 token，仅 1 个可学习 query，新增参数 d 个）：
        α_l = softmax(qᵀ k_l / √d)，  pool = Σ_l α_l v_l
    数学上是均值池化（α≡1/L）向「数据依赖 softmax 权重」的放松：把权重集中到跨样本
    差异大的位置，恢复被 1/L（最坏 1/L²）稀释的读出方差（命题 A）。softmax 光滑 ⇒
    读出映射 C^∞，保持 Z 全程连续（§2.6）、不引入量化瓶颈；输出 [B,d] 契约不变。

    GPU 上走 F.scaled_dot_product_attention ⇒ 自动分派 FlashAttention / Memory-Efficient
    Attention（与 SelfAttention 同一内核），CPU 有 math 回退，tiny 冒烟可用 ✅。
    pad_mask: [B, L] bool，True=该位置允许被注意（文本 pad 感知池化用）。
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        # 小 std 初始化：起步 softmax 近均匀（≈mean-pool 的平滑推广），训练中锐化。
        self.query = nn.Parameter(torch.randn(dim) * 0.02)
        self.scale = dim ** -0.5

    def forward(self, x, pad_mask=None):
        B, L, _ = x.shape
        q = self.query.reshape(1, 1, 1, self.dim).expand(B, 1, 1, self.dim)  # [B,1,1,d]
        k = x.unsqueeze(1)   # [B,1,L,d]
        v = x.unsqueeze(1)   # [B,1,L,d]
        attn_mask = None
        if pad_mask is not None:
            # SDPA bool mask：True=允许注意；形状 [B,1,1,L]，broadcast 到单头。
            attn_mask = pad_mask.unsqueeze(1).unsqueeze(1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.scale)
        return y.squeeze(1).squeeze(1)  # [B, d]


class TransformerBlock(nn.Module):
    """Pre-LN 自注意力块：残差 + 多头注意力 + 残差 + MLP。"""

    def __init__(self, dim, heads, mlp_ratio=4.0, residual_scale=1.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SelfAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        # B″-2：两个残差分支（attn.out 与 MLP 末层）输出投影都做增益缩放。
        _rescale_residual(self.attn.out, residual_scale)
        _rescale_residual(self.mlp[-1], residual_scale)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerEncoder(nn.Module):
    """堆叠若干 TransformerBlock，末尾 LayerNorm。"""

    def __init__(self, dim, heads, depth, mlp_ratio=4.0, grad_checkpoint=False, residual_scale=1.0):
        super().__init__()
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, heads, mlp_ratio, residual_scale) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        self.grad_checkpoint = grad_checkpoint

    def forward(self, x):
        for block in self.blocks:
            x = _ckpt(block, x, enabled=self.grad_checkpoint, training=self.training)
        return self.norm(x)


class SSMBlock(nn.Module):
    """对角 SSM 块：z_{t+1} = a_t ⊙ z_t + b_t，输出连续（§2.6 契约）。

    用 psco.associative_scan 做并行前缀扫描（O(log L) 深度）；
    a_t 经谱夹层钳在 (δ, 1-γ)：上界 <1 保证收敛、下界 >δ 防瞬间塌缩（§3.7.3）。
    这是 Mamba/S4 对角状态空间（ZOH 离散化）的简化实现，满足「Z 全程连续、不量化」。
    """

    def __init__(self, dim, mlp_ratio=4.0, delta=0.05, gamma=0.10, residual_scale=1.0):
        super().__init__()
        self.delta = delta
        self.gamma = gamma
        self.norm1 = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, dim * 2, bias=False)  # -> (a_raw, b)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        # B″-2：SSM 扫描分支的增益已由谱夹层 a∈(δ,1-γ) 控制（§3.7.3），只缩放 MLP 残差分支。
        _rescale_residual(self.mlp[-1], residual_scale)

    def forward(self, x):
        x = x + self._scan(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

    def _scan(self, h):
        ab = self.in_proj(h)  # [B, L, 2d]
        a_raw, b = ab.chunk(2, dim=-1)
        a = self.delta + (1.0 - self.gamma - self.delta) * torch.sigmoid(a_raw)
        # 并行前缀扫描：psco.associative_scan 沿第 0 维（序列）扫描 [L, B, d]。
        a_seq = a.transpose(0, 1).contiguous()
        b_seq = b.transpose(0, 1).contiguous()
        _, b_pref, _ = associative_scan(a_seq, b_seq)
        return b_pref.transpose(0, 1)  # 零初始状态：输出即累计状态轨迹


class MambaEncoder(nn.Module):
    """全 SSM 主干：堆叠若干 SSMBlock。"""

    def __init__(self, dim, depth, mlp_ratio=4.0, grad_checkpoint=False, residual_scale=1.0):
        super().__init__()
        self.blocks = nn.ModuleList([SSMBlock(dim, mlp_ratio, residual_scale=residual_scale) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.grad_checkpoint = grad_checkpoint

    def forward(self, x):
        for block in self.blocks:
            x = _ckpt(block, x, enabled=self.grad_checkpoint, training=self.training)
        return self.norm(x)


class HybridEncoder(nn.Module):
    """混合主干（§2.2.5 候选 2）：前 attn_layers 层注意力 + 其余 SSM。

    前段注意力抓局部/位置敏感模式，后段 SSM 做长程压缩，兼顾表达力与线性复杂度。
    """

    def __init__(self, dim, heads, depth, mlp_ratio=4.0, attn_layers=2, grad_checkpoint=False,
                 residual_scale=1.0):
        super().__init__()
        attn_layers = max(0, min(attn_layers, depth))
        blocks = [TransformerBlock(dim, heads, mlp_ratio, residual_scale) for _ in range(attn_layers)]
        blocks += [SSMBlock(dim, mlp_ratio, residual_scale=residual_scale) for _ in range(attn_layers, depth)]
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.LayerNorm(dim)
        self.grad_checkpoint = grad_checkpoint

    def forward(self, x):
        for block in self.blocks:
            x = _ckpt(block, x, enabled=self.grad_checkpoint, training=self.training)
        return self.norm(x)


def build_backbone(backbone, dim, heads, depth, mlp_ratio=4.0, attn_layers=2, grad_checkpoint=False):
    """按 §2.2.5 的主干选型返回序列编码器（transformer / mamba / hybrid）。"""
    # B″-2（math.md §2.2.8.1）：残差增益缩放 σ=0.02/√(2L)，由 depth 自动算出——
    # tiny(L=2)/small/3b(L=32) 同构生效，越深缩放越强，不引入仅 GPU 可用组件（三档规则）。
    residual_scale = 0.02 / math.sqrt(2.0 * max(depth, 1))
    if backbone == "mamba":
        return MambaEncoder(dim, depth, mlp_ratio, grad_checkpoint, residual_scale)
    if backbone == "hybrid":
        return HybridEncoder(dim, heads, depth, mlp_ratio, attn_layers, grad_checkpoint, residual_scale)
    return TransformerEncoder(dim, heads, depth, mlp_ratio, grad_checkpoint, residual_scale)


class SigLIP2Frontend(nn.Module):
    """LLaDA-V 视觉前端：冻结的 SigLIP-2 视觉编码器 + 可训练 MLP 投影（§2.2.7）。

    LLaDA-V 用 SigLIP-2 提取连续 patch 特征（不量化），MLP 连接器投影到语言嵌入空间。
    这里把投影目标设为本框架的主干宽度 d_hidden，输出 [B, n_patches, d_hidden]，
    满足 §2.6「Z 全程连续、有损只在 token 层」的契约。

    运行依赖（仅 siglip2 前端需要，放 hf extra）：transformers（已有）+ 首次加载需
    联网下载 SigLIP-2 权重；图像预处理用 F.interpolate + SigLIP 归一化，无需 pillow。
    """

    def __init__(self, model_name, hidden_dim, image_size, freeze=True):
        super().__init__()
        from transformers import Siglip2VisionModel

        self.vision = Siglip2VisionModel.from_pretrained(model_name)
        self.freeze = freeze
        if freeze:
            self.vision.eval()
            for p in self.vision.parameters():
                p.requires_grad_(False)
        vision_dim = self.vision.config.hidden_size
        self.image_size = image_size
        self.proj = nn.Sequential(
            nn.Linear(vision_dim, vision_dim * 4),
            nn.GELU(),
            nn.Linear(vision_dim * 4, hidden_dim),
        )

    def forward(self, x):
        # x: [B, C, H, W]，值域 [0,1]；resize 到 image_size 并按 SigLIP 归一化 ((x-0.5)/0.5)。
        x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        x = (x - 0.5) / 0.5
        if self.freeze:
            with torch.no_grad():
                feat = self.vision(pixel_values=x).last_hidden_state  # [B, n_patches, vision_dim]
        else:
            feat = self.vision(pixel_values=x).last_hidden_state
        return self.proj(feat)  # [B, n_patches, hidden_dim]


class ImageEncoder(nn.Module):
    """E^I：把图像 [B,C,H,W] 编译成 patch token 序列，全局读出为 token 均值池化（B″-2）。

    掩码时把被掩 patch 替换为可学习 mask_token，供 JEPA 推理使用。
    主干在 hidden_dim（d_hidden）内混合，再经 head 投影到潜空间 d（§2.2.7 解耦）。
    B″-2（math.md §2.2.8.1）：移除输入无关的 CLS，readout = L2 归一化的 token 均值池化，
    与下游 [B,d] 契约兼容（§2.2.4(d) 锚点本就定义为池化 token，公式不变）。
    """

    def __init__(self, image_size, patch_size, channels, dim, heads, depth,
                 mlp_ratio=4.0, hidden_dim=0, backbone="hybrid", attn_layers=2,
                 image_frontend="patch", siglip2_model="google/siglip2-base-patch16-224",
                 freeze_vision=True, grad_checkpoint=False, shared_encoder=None,
                 readout_pool="mean"):
        super().__init__()
        hidden_dim = hidden_dim or dim
        self.frontend = image_frontend
        if image_frontend == "siglip2":
            # LLaDA-V 前端：冻结 SigLIP-2 + MLP 投影 → [B, n_patches, d_hidden]。
            self.patch_embed = SigLIP2Frontend(siglip2_model, hidden_dim, image_size, freeze_vision)
            self.n_patches = (image_size // 16) ** 2
        else:
            # B″-1（math.md §2.2.8.1）：patch_embed 不加 bias。Conv2d 默认非零 bias 是
            # 输入无关常数，被广播到每个 patch → 配对差分不变（bias 抵消）但范数被共模主导
            # → 余弦被压向 1（InitCollapse.bias_inflates_cosine），而 var/cov/gauss 居中后
            # 看不见该共模，导致起步塌缩时反塌缩正则无逃逸梯度。置零零成本、GPU 友善。
            self.patch_embed = nn.Conv2d(channels, hidden_dim, kernel_size=patch_size,
                                         stride=patch_size, bias=False)
            self.n_patches = (image_size // patch_size) ** 2
        # B″-2（math.md §2.2.8.1）：移除输入无关的 CLS，主干输入即纯 token 序列；
        # 全局读出改用 token 均值池化（见 forward），消除根因③并使残差增益缩放安全。
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, hidden_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.encoder = (
            shared_encoder if shared_encoder is not None
            else build_backbone(backbone, hidden_dim, heads, depth, mlp_ratio, attn_layers, grad_checkpoint)
        )
        self.head = nn.Linear(hidden_dim, dim) if hidden_dim != dim else nn.Identity()
        # 读出池化（§2.2.8.1.2 命题 A）：attn 用可学习 query + SDPA 替代均值池化，恢复读出方差。
        self.attn_pool = AttnPool(dim) if readout_pool == "attn" else None
        self.last_pooled = None  # 命题 D（§2.2.8.1.4）：最近一次归一化前 pooled [B,d]，供逃逸损失前移
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def forward(self, x, mask=None):
        if self.frontend == "siglip2":
            tokens = self.patch_embed(x)  # [B,N,d_hidden]
        else:
            tokens = self.patch_embed(x).flatten(2).transpose(1, 2)  # [B,N,d_hidden]
        if mask is not None:  # mask: [B,N] bool，True 处替换为 mask_token。
            tokens = torch.where(mask.unsqueeze(-1), self.mask_token, tokens)
        # B″-2：无 CLS，主干输入即纯 token + 位置编码；readout = L2 归一化的池化读出。
        # 命题 A（§2.2.8.1.2）：默认 mean-pool；readout_pool="attn" 时换可学习 query 注意力池化，
        # 恢复被 1/L 稀释的读出方差（softmax 光滑保 Z 连续，[B,d] 契约不变）。
        h = self.head(self.encoder(tokens + self.pos_embed))  # [B, N, d]
        pooled = self.attn_pool(h) if self.attn_pool is not None else h.mean(dim=1)
        # 命题 D（§2.2.8.1.4 修复 1）：暴露归一化前 pooled（保留计算图，不 detach），
        # 供 losses 把逃逸方差/协方差损失前移到此处——readout 上 Var=0 使逃逸梯度死亡。
        self.last_pooled = pooled
        readout = F.normalize(pooled, dim=-1)           # [B, d]，范数有界化（控制 M 项）
        return readout, h  # (readout [B,d], tokens [B,N,d])


class TextEncoder(nn.Module):
    """E^T：把 token id 序列 [B,L] 编译成 token 序列，全局读出为 pad 感知的均值池化（B″-2）。

    掩码由「把部分 token 替换为 mask_id」实现，与 BERT 一致。
    主干在 hidden_dim 内混合，再投影到潜空间 d。
    B″-2（math.md §2.2.8.1）：移除输入无关的 CLS，readout = L2 归一化的均值池化；
    pad_id 给定时排除 pad token（pad 感知池化），未给时退化为全序列均值。
    """

    def __init__(self, vocab_size, max_len, dim, heads, depth,
                 mlp_ratio=4.0, hidden_dim=0, backbone="hybrid", attn_layers=2,
                 embed_factor=0, grad_checkpoint=False, shared_encoder=None,
                 readout_pool="mean"):
        super().__init__()
        hidden_dim = hidden_dim or dim
        # 词嵌入低秩分解（§2.2.7，ALBERT factorized embedding）：V×H → V×F + F×H。
        # 中型档 hidden_dim 大（1024–4096）× 词表大（~126k）时，embedding 可占 ~500M 参数，
        # 低秩分解到 F（如 128）可省一个量级，且不动主干、成熟低风险。
        if 0 < embed_factor < hidden_dim:
            self.embedding = nn.Embedding(vocab_size, embed_factor)
            self.embed_proj = nn.Linear(embed_factor, hidden_dim, bias=False)
        else:
            self.embedding = nn.Embedding(vocab_size, hidden_dim)
            self.embed_proj = None
        # B″-2（math.md §2.2.8.1）：移除 CLS，位置编码覆盖纯 token 序列（max_len）。
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, hidden_dim))
        self.encoder = (
            shared_encoder if shared_encoder is not None
            else build_backbone(backbone, hidden_dim, heads, depth, mlp_ratio, attn_layers, grad_checkpoint)
        )
        self.head = nn.Linear(hidden_dim, dim) if hidden_dim != dim else nn.Identity()
        # 读出池化（§2.2.8.1.2 命题 A）：attn 用可学习 query + SDPA 替代均值池化；pad 感知。
        self.attn_pool = AttnPool(dim) if readout_pool == "attn" else None
        self.last_pooled = None  # 命题 D（§2.2.8.1.4）：最近一次归一化前 pooled [B,d]，供逃逸损失前移
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, ids, pad_id=None):
        x = self.embedding(ids)
        if self.embed_proj is not None:
            x = self.embed_proj(x)  # 低秩分解：F → H
        # B″-2：无 CLS，主干输入即纯 token + 位置编码；readout = L2 归一化的（pad 感知）池化读出。
        # 命题 A（§2.2.8.1.2）：默认 mean-pool；readout_pool="attn" 时换可学习 query 注意力池化
        # （pad 感知：pad 位置经 attn_mask 屏蔽），恢复被 1/L 稀释的读出方差。
        h = self.head(self.encoder(x + self.pos_embed[:, : x.size(1)]))  # [B, L, d]
        if pad_id is not None:
            valid = (ids != pad_id)  # [B, L] bool，True=有效 token
            if self.attn_pool is not None:
                pooled = self.attn_pool(h, pad_mask=valid)
            else:
                v = valid.unsqueeze(-1).to(h.dtype)  # [B, L, 1]
                pooled = (h * v).sum(dim=1) / v.sum(dim=1).clamp_min(1.0)
        else:
            pooled = self.attn_pool(h) if self.attn_pool is not None else h.mean(dim=1)
        # 命题 D（§2.2.8.1.4 修复 1）：暴露归一化前 pooled（保留计算图，不 detach），
        # 供 losses 把逃逸方差/协方差损失前移到此处——readout 上 Var=0 使逃逸梯度死亡。
        self.last_pooled = pooled
        readout = F.normalize(pooled, dim=-1)  # [B, d]，范数有界化
        return readout, h
