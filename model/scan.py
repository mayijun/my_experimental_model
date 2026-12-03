"""对角线性递推的多后端扫描内核：z_t = a_t ⊙ z_{t-1} + b_t，z_{-1} = 0。

数学对象只有一个（math.md §3.7.3）：渐近段线性骨架的闭式解 = 仿射幺半群前缀扫描。
lean-math Reasoning/Affine.lean 已证明「递推 = 前缀积/前缀和」，与用哪个内核计算
该前缀扫描无关——本模块只交换内核，不改变代数、不改变 Z 的连续性、不引入量化瓶颈，
谱夹层 a ∈ (δ, 1-γ)（make_contractive_a）在扫描前已施加，所有后端共享同一契约。

后端（cfg.scan_backend，默认 "auto"）：
  - "fla"   ：fla.ops.hgrn.fused_recurrent_hgrn（Triton 融合扫描，g=log a, x=b，精确）
  - "mamba" ：mamba_ssm.selective_scan，用 A=-1 / Δ=-log a / u=b/Δ 编码精确还原
  - "torch" ：psco.associative_scan（手写 Hillis-Steele，纯 PyTorch，CPU+GPU 通用参考）

"auto" = 有 CUDA 时依次尝试 fla → mamba，首个通过自检的后端；否则回退 torch。
fla / mamba 为可选依赖（pyproject.toml 的 [project.optional-dependencies] fla / mamba），
懒加载且被 torch.cuda.is_available() 守卫，第 1 档 CPU 冒烟永远不触碰它们，默认依赖
闭包保持纯净。每个非 torch 后端在进程内首次使用时跑一次自检（与 torch 参考数值对照），
不匹配则自动禁用并回退——防止库版本漂移 / 形状传错导致静默错误。
"""

from __future__ import annotations

import logging

import torch

from .psco import associative_scan

log = logging.getLogger(__name__)

# 懒加载缓存：探测过一次后缓存可调用对象（None = 不可用）
_FLA: object | None = None
_MAMBA: object | None = None
_FLA_PROBED = False
_MAMBA_PROBED = False
# 自检通过标记（进程级缓存）
_BACKEND_OK: dict[str, bool] = {"fla": False, "mamba": False}

SELF_TEST_ATOL = 1e-4
SELF_TEST_RTOL = 1e-4


def _probe_fla():
    """返回 fla 的 fused_recurrent_hgrn，不可用则 None（结果缓存）。"""
    global _FLA, _FLA_PROBED
    if _FLA_PROBED:
        return _FLA
    _FLA_PROBED = True
    if not torch.cuda.is_available():
        return None
    try:
        from fla.ops.hgrn import fused_recurrent_hgrn  # type: ignore
    except Exception as e:  # 缺 triton / 无 CUDA 构建 / 版本不兼容
        log.info("scan backend 'fla' 不可用：%s", e)
        return None
    _FLA = fused_recurrent_hgrn
    return _FLA


def _probe_mamba():
    """返回 mamba_ssm.selective_scan，不可用则 None（结果缓存）。"""
    global _MAMBA, _MAMBA_PROBED
    if _MAMBA_PROBED:
        return _MAMBA
    _MAMBA_PROBED = True
    if not torch.cuda.is_available():
        return None
    try:
        try:
            from mamba_ssm.ops.selective_scan_interface import selective_scan  # type: ignore
        except Exception:
            from mamba_ssm import selective_scan  # type: ignore
    except Exception as e:  # 缺 selective_scan_cuda / 无 CUDA 构建
        log.info("scan backend 'mamba' 不可用：%s", e)
        return None
    _MAMBA = selective_scan
    return _MAMBA


def get_mamba_selective_scan():
    """公开入口：返回 mamba_ssm.selective_scan 可调用对象；CUDA 不可用/缺依赖则 None（进程级缓存）。

    供主干 SSMBlock 选择性扫描后端（math.md §3.7.4）复用同一懒加载 + CUDA 守卫，避免重复探测。
    """
    return _probe_mamba()


def _scan_fla_bP(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """fla HGRN：o_t = exp(g_t) ⊙ o_{t-1} + x_t；令 g=log a, x=b 即精确还原。"""
    fn = _probe_fla()
    assert fn is not None
    x = b.permute(1, 0, 2).contiguous()                       # [K, T, D]
    g = a.clamp_min(1e-30).log().permute(1, 0, 2).contiguous()
    o, _ = fn(x, g)                                            # [K, T, D]
    return o.permute(1, 0, 2)                                  # [T, K, D]


def _scan_mamba_bP(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """mamba selective_scan：x = exp(Δ·A)x + Δ·B·u；取 A=-1, Δ=-log a, u=b/Δ 精确还原。

    谱夹层上界 a ≤ 1-γ 保证 Δ = -log a ≥ -log(1-γ) > 0，u=b/Δ 除法安全。
    """
    fn = _probe_mamba()
    assert fn is not None
    D = a.shape[2]
    a_k = a.permute(1, 2, 0).contiguous()                      # [K, D, T]
    b_k = b.permute(1, 2, 0).contiguous()
    delta = -a_k.clamp_min(1e-30).log()                        # [K, D, T] > 0
    u = b_k / delta
    A = a_k.new_ones(D, 1) * -1.0                              # [D, 1]
    B = a_k.new_ones(D, 1)
    C = a_k.new_ones(D, 1)
    out = fn(u, delta, A, B, C, delta_softplus=False)          # [K, D, T]
    return out.permute(2, 0, 1)                                # [T, K, D]


def _scan_torch_bP(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    _, bP, _ = associative_scan(a, b)
    return bP


def _self_test(name: str, device: torch.device) -> bool:
    """进程内首次使用某 GPU 后端时，与 torch 参考做数值对照；不匹配则禁用。"""
    if _BACKEND_OK[name]:
        return True
    g = torch.Generator(device=device).manual_seed(20240607)
    T, K, D = 8, 4, 32
    a = (torch.rand(K, D, generator=g, device=device) * 0.8 + 0.05)
    a = a.unsqueeze(0).expand(T, -1, -1).contiguous()
    b = torch.randn(T, K, D, generator=g, device=device)
    bP_ref = _scan_torch_bP(a, b)
    try:
        bP = _scan_fla_bP(a, b) if name == "fla" else _scan_mamba_bP(a, b)
    except Exception as e:
        log.warning("scan backend '%s' 自检抛错，已禁用：%s", name, e)
        return False
    if not torch.allclose(bP, bP_ref, atol=SELF_TEST_ATOL, rtol=SELF_TEST_RTOL):
        log.warning(
            "scan backend '%s' 自检不匹配 (max|Δ|=%g)，已禁用回退 torch",
            name, (bP - bP_ref).abs().max().item(),
        )
        return False
    _BACKEND_OK[name] = True
    log.info("scan backend '%s' 自检通过", name)
    return True


def _resolve_backend(backend: str, device: torch.device) -> str:
    if backend == "torch":
        return "torch"
    if device.type != "cuda":
        return "torch"
    if backend == "auto":
        for name in ("fla", "mamba"):
            if (_probe_fla() if name == "fla" else _probe_mamba()) is not None and _self_test(name, device):
                return name
        return "torch"
    # 显式指定 fla / mamba
    fn = _probe_fla() if backend == "fla" else _probe_mamba()
    if fn is not None and _self_test(backend, device):
        return backend
    log.warning("scan backend '%s' 不可用或自检未过，回退 torch", backend)
    return "torch"


def diagonal_scan(
    a: torch.Tensor, b: torch.Tensor, backend: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """对角线性递推 z_t = a_t ⊙ z_{t-1} + b_t，z_{-1}=0 的并行前缀扫描。

    Args:
        a: [T, K, D]，每步收缩系数，须 ∈ (0, 1)（谱夹层由 make_contractive_a 保证）。
        b: [T, K, D]，每步偏移。
        backend: "auto" / "fla" / "mamba" / "torch"。

    Returns:
        (a_prefix, b_prefix)，均 [T, K, D]：
          a_prefix[i] = ∏_{j≤i} a_j ,  b_prefix[i] = Σ_{j≤i} (a_prefix[i] / a_prefix[j]) ⊙ b_j
        即零初值下应用前 i+1 步后的状态轨迹；与 psco.associative_scan 语义一致。
    """
    aP = a.cumprod(0)
    name = _resolve_backend(backend, a.device)
    if name == "fla":
        bP = _scan_fla_bP(a, b)
    elif name == "mamba":
        bP = _scan_mamba_bP(a, b)
    else:
        bP = _scan_torch_bP(a, b)
    return aP, bP


def resolved_backend(backend: str = "auto", device: torch.device | None = None) -> str:
    """返回实际会使用的后端名（不执行扫描），供诊断脚本 / 日志打印。"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _resolve_backend(backend, device)


def available_backends() -> list[str]:
    """当前环境（含 CUDA）下可用的后端列表，供诊断脚本打印。"""
    out = ["torch"]
    if _probe_fla() is not None:
        out.append("fla")
    if _probe_mamba() is not None:
        out.append("mamba")
    return out
