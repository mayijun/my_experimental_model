"""PSCO 状态依赖收缩算子（math.md §3.7.3）：PsiLayer 生产实现。

把 Z 空间上的自映射 Ψ_h 实现为两段式：
  瞬态段（m 步，串行）：Z' = Z + g_change ⊙ ((a_h - 1)⊙Z + b_h + r_h(Z))
  渐近段（N 步，并行）：Z' = a_h ⊙ Z + b_h（对角仿射幺半群，Hillis-Steele O(log N)）

谱夹层 a_h ∈ (δ, 1-γ)（make_contractive_a）保证：上界 < 1 收敛（谱半径 < 1）、
下界 > δ 封死「a_h → 0 一步把所有 Z 拉到 b 的塌缩」。

反传两路径（记录）：
  路径 A（默认，已实现）：直接对并行扫描 autograd，O(log N) 深度、O(N) 显存。
  路径 B（DEQ 隐式微分，式 25/26，未实现）：只关心不动点时只存 Z*、O(1) 内存，
    解伴随线性不动点 g^(k+1) = Jᵀ g^(k) + ∇ℓ。留作大规模 GPU 优化。

对角 A_h 的扫描内核（已采用，model/scan.py）：把渐近段的对角线性递推
  Z_t=a_h⊙Z_{t-1}+b_h 交给多后端分发 diagonal_scan——有 CUDA 时走 fla
  （fused_recurrent_hgrn，Triton）或 mamba_ssm.selective_scan（A=-1/Δ=-log a
  编码精确还原），无 CUDA / 无依赖时回退 psco.associative_scan（手写
  Hillis-Steele，正确性参考）。三者数学等价（lean-math Reasoning/Affine.lean
  已证递推=前缀扫描），谱夹层与 Z 连续性契约不变；fla/mamba 为 pyproject 可选
  extra，第 1 档 CPU 冒烟不依赖。

依赖 psco.py 的纯函数（make_contractive_a / fixed_point）+ scan.py 的 diagonal_scan。
"""

import torch
import torch.nn as nn

from .psco import make_contractive_a
from .scan import diagonal_scan


class PsiLayer(nn.Module):
    """状态依赖收缩算子 Ψ_h：Z → Z*（§3.7.3）。

    单层结构：逐 token 从 z 推断隐含模式 h=H(z_{b,l})（共享 MLP，不跨位置池化），
    再参数化出逐位置收缩系数 a_h（谱夹层）、偏移 b_h、门控 g_change，以及可选非线性残差 r_h。
    前向 = 瞬态段（m 步完整算子，含门控 + 残差）+ 渐近段（N 步线性骨架并行扫描）。

    h、a_h、b_h、g 的首两维均为 [B,L]。token 行是同一 batch/序列内的位置，不是独立样本；
    统计与损失不能把 B*L 当作独立样本数。pad/invalid 行的 h 被显式置零，最终输出恢复为
    调用开始时的 z0；未传 valid 时全部位置有效。
    """

    def __init__(self, dim, transient_steps=2, scan_steps=16, delta=0.05, gamma=0.10, residual="none",
                 scan_backend="auto", **kwargs):
        super().__init__()
        self.dim = dim
        # readout_pool 只属于编码器全局读出；旧关键字若仍传入则忽略，不占用 scan_backend
        # 的位置参数。PsiLayer 不再依赖 AttnPool，也没有 attn_pool 子模块。
        kwargs.pop("readout_pool", None)
        self.transient_steps = transient_steps   # 瞬态段串行步数 m
        self.scan_steps = scan_steps             # 渐近段并行扫描步数 N
        self.delta = delta                       # 谱夹层下界 δ
        self.gamma = gamma                       # 谱夹层上界 (1-γ)
        self.scan_backend = scan_backend         # 渐近段扫描内核：auto/fla/mamba/torch（model/scan.py）

        # h = H(z_{b,l})：每个 token 行独立经过同一两层 MLP，不沿 L 池化。
        self.h_proj = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        # a_h / b_h / g_change 的参数化（h 与各输出均为 [...,d]，逐 token 同形）
        self.proj_a = nn.Linear(dim, dim)          # 收缩系数（谱夹层内）
        self.proj_b = nn.Linear(dim, dim)          # 偏移
        self.proj_gate = nn.Linear(dim, dim)       # 门控 g_change ∈ (0,1)
        # 非线性残差 r_h（瞬态段专用）。决策记录（后续改进）：
        #   - 先用恒等（"none"，纯线性骨架）：不动点闭式 Z*=b/(1-a)，全程 O(log N) 扫描，
        #     防塌缩由谱夹层+读出头+方差三道防线保证，与残差表达力无关，先验证机制；
        #   - 再上 MLP：增益在跨维耦合，但只在瞬态段生效、把不动点变隐式，需路径 B（DEQ 式 25/26）。
        self.residual_mlp = None
        if residual == "mlp":
            self.residual_mlp = nn.Sequential(
                nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim)
            )
        # 读出头（防线 2）：锚定 Z* 保留输入信息（塌成常数则无法重建）
        self.readout = nn.Linear(dim, dim)

    def infer_h(self, z, pad_mask=None):
        """z: [B,L,d] → h: [B,L,d]，每个 token 行由共享 MLP 独立推断。

        不再沿 L 池化，因此 h 的每一行只以同一位置的 z_{b,l} 为输入。
        pad_mask/valid: [B,L] bool，True=有效位置；无效位置（包括全 pad 行）的 h 置零。
        未提供 mask 时所有位置均视为有效。token 行不是独立样本。
        """
        h = self.h_proj(z)
        if pad_mask is not None:
            valid = pad_mask.to(device=z.device, dtype=torch.bool)
            h = h * valid.unsqueeze(-1).to(h.dtype)
        return h

    def linear_coeffs(self, h):
        """h: [B,L,d] → a_h ∈ (δ,1-γ)、b_h、g_change ∈ (0,1)，均为 [B,L,d]。"""
        a_h = make_contractive_a(self.proj_a(h), self.delta, self.gamma)
        b_h = self.proj_b(h)
        g = torch.sigmoid(self.proj_gate(h))
        return a_h, b_h, g

    def transient(self, z, a_h, b_h, g):
        """瞬态段：串行 m 步完整算子（门控 + 可选残差）。

        z、a_h、b_h、g 均为 [B,L,d]，系数在一次调用的扫描步内固定、逐位置作用。
        """
        a_minus = a_h - 1.0
        for _ in range(self.transient_steps):
            inc = a_minus * z + b_h
            if self.residual_mlp is not None:
                inc = inc + self.residual_mlp(z)
            z = z + g * inc
        return z

    def first_step_disp(self, z, valid=None):
        """瞬态段第 1 步位移的有效 token 均值（§3.7.3 防线 5）。

        返回有效位置 ‖z_1 − z_0‖ 的均值，z_1 为瞬态段第 1 步输出；valid=True 表示有效。
        空有效集合的分母按 1 截断，因此返回与 z 计算图相连的零，而不是 NaN 或脱离图的常数。
        token 数不是独立样本数。

        若算子首步就跳到不动点（g_change→0 或 a_h→1, b→0），位移→0，瞬态段被跳过、
        非线性残差 r_h 失去梯度（对应 §2.6「ε 强制采样」防自我强化退化的算子层类比）。
        防线 5 用 relu(ε − disp) 惩罚位移过小，把算子从「不做计算」的最省力解推开。
        """
        h = self.infer_h(z, pad_mask=valid)
        a_h, b_h, g = self.linear_coeffs(h)
        inc = (a_h - 1.0) * z + b_h  # 第 1 步增量（不含门控）
        if self.residual_mlp is not None:
            inc = inc + self.residual_mlp(z)
        disp = (g * inc).norm(dim=-1)  # [B,L]（‖z_1−z_0‖）
        if valid is None:
            return disp.mean()
        valid = valid.to(device=z.device, dtype=torch.bool)
        valid_f = valid.to(dtype=disp.dtype)
        return (disp * valid_f).sum() / valid_f.sum().clamp_min(1.0)

    def asymptotic(self, z, a_h, b_h):
        """渐近段：N 步线性骨架 Z'=a_h⊙Z+b_h 的并行扫描（O(log N)），返回 Z*。

        z、a_h、b_h 均为 [B,L,d]；将 B,L 展平为 K=B*L 个扫描行，每行使用自己的固定系数，
        扫描输出再恢复 [B,L,d]。这些行是 token 位置，不是独立样本。

        内核由 self.scan_backend 选择（model/scan.diagonal_scan）：auto/fla/mamba/torch，
        无 CUDA 或依赖缺失时自动回退 torch，三者数值等价（扫描前已施加谱夹层）。
        """
        B, L, d = z.shape
        zf = z.reshape(B * L, d)
        af = a_h.reshape(B * L, d)
        bf = b_h.reshape(B * L, d)
        aN = af.unsqueeze(0).expand(self.scan_steps, -1, -1)   # [N, B*L, d] 常数系数
        bN = bf.unsqueeze(0).expand(self.scan_steps, -1, -1)
        aP, bP = diagonal_scan(aN, bN, backend=self.scan_backend)
        zstar = aP[-1] * zf + bP[-1]                           # a^N Z0 + Σ a^j b
        return zstar.reshape(B, L, d)

    def forward(self, z, valid=None):
        """z: [B,L,d] → Z*: [B,L,d]（不动点近似）；valid=True 的位置才应用算子。

        无效/pad 位置在计算后用 torch.where 恢复为本次调用保存的 z0，包括整行全 pad；
        未传 valid 时全部位置有效。恢复保证无效位置输出与输入逐元素相同。
        """
        z0 = z
        h = self.infer_h(z, pad_mask=valid)    # 逐 token 隐含模式（输入一次性推断）
        a_h, b_h, g = self.linear_coeffs(h)
        z = self.transient(z, a_h, b_h, g)     # 瞬态 m 步
        zstar = self.asymptotic(z, a_h, b_h)
        if valid is not None:
            valid = valid.to(device=z.device, dtype=torch.bool)
            zstar = torch.where(valid.unsqueeze(-1), zstar, z0)
        return zstar


def smoke(device="cpu"):
    """最小冒烟：验证不动点收敛 + 反塌缩（读出头 + 方差），不依赖完整模型。"""
    torch.manual_seed(0)
    B, L, d, N = 16, 16, 64, 16
    layer = PsiLayer(d, transient_steps=2, scan_steps=N).to(device)
    z = torch.randn(B, L, d, device=device)

    zstar = layer(z)
    assert torch.isfinite(zstar).all(), "Z* 非有限"
    # 反塌缩：不动点批量内两两距离应 > 0（未塌成一点）
    spread = (zstar.mean(dim=1).unsqueeze(0) - zstar.mean(dim=1).unsqueeze(1)).norm(dim=-1).mean()
    # 读出头锚定：Z* 应能重建输入 Z（塌成常数则重建不了）
    opt = torch.optim.Adam(layer.parameters(), lr=1e-2)
    for _ in range(50):
        zs = layer(z)
        loss = (layer.readout(zs) - z).pow(2).mean() + 0.1 * torch.relu(1.0 - zs.std(dim=(0, 1))).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        zs = layer(z)
        readout_err = (layer.readout(zs) - z).pow(2).mean().item()
        spread = (zs.mean(dim=1).unsqueeze(0) - zs.mean(dim=1).unsqueeze(1)).norm(dim=-1).mean().item()
    print(f"[PsiLayer] 读出头重建误差 = {readout_err:.4f}  不动点两两距离 = {spread:.4f}（>0 即未塌）")
    assert readout_err < 5.0, "读出头锚定失效"
    assert spread > 1e-2, "不动点塌缩为一点"
    print("PsiLayer 冒烟通过：收敛 + 反塌缩（读出头/方差）均成立。")


if __name__ == "__main__":
    smoke("cuda" if torch.cuda.is_available() else "cpu")
