"""Optional initialization of the factored text embedding from LLaDA wte.

The prepared artifact contains top singular factors of the raw LLaDA embedding
matrix.  Nothing is downloaded during model construction and no LLaDA
transformer weights are loaded.  This is initialization only: shapes, forward
contracts, losses, parameter counts and checkpoint format stay unchanged.

Math boundary: ``math/active.md`` §2.2.7 and ``EmbeddingLowRankInit.lean``.
The rank-r reconstruction is lossy; taking the first H rows of R also restricts
the output coordinates.  No semantic-preservation or training-benefit claim.
"""
from pathlib import Path

import torch


def load_llada_pca(path):
    if not path:
        raise ValueError("text_embedding_init_path is required for llada_pca")
    blob = torch.load(Path(path), map_location="cpu", weights_only=False)
    required = ("left_vectors", "right_vectors", "eigenvalues")
    missing = [k for k in required if k not in blob]
    if missing:
        raise ValueError(f"LLaDA PCA artifact missing keys: {missing}")
    left = blob["left_vectors"].float()
    right = blob["right_vectors"].float()
    eig = blob["eigenvalues"].float()
    if left.ndim != 2 or right.ndim != 2 or eig.ndim != 1:
        raise ValueError("left/right vectors must be matrices and eigenvalues a vector")
    if right.size(1) > right.size(0) or eig.numel() < right.size(1):
        raise ValueError("PCA artifact has inconsistent Q/K dimensions")
    if left.size(1) > right.size(1):
        raise ValueError("left PCA rank exceeds available right directions")
    return left, right, eig


@torch.no_grad()
def initialize_text_from_llada(module, cfg, vocab_size):
    """Initialize ``embedding`` and ``embed_proj`` of a factored TextEncoder.

    With singular values ``s_k=sqrt(eigenvalue_k)``, set
    ``A_ik=U_ik*sqrt(s_k)`` and ``B_kh=sqrt(s_k)*R_hk``.  Then
    ``(A B)_ih = sum_k U_ik s_k R_hk`` for the first H original LLaDA hidden
    coordinates.  Only F<=K and H<=Q are used.
    """
    if cfg.text_embedding_init != "llada_pca":
        return {"enabled": False}
    if getattr(module, "frontend_name", "patch") == "siglip2_text":
        raise ValueError("llada_pca is incompatible with text_frontend=siglip2_text")
    if module.embed_proj is None:
        raise ValueError("llada_pca initialization currently requires embed_factor>0")
    left, right, eig = load_llada_pca(cfg.text_embedding_init_path)
    embed = module.embedding.weight
    proj = module.embed_proj.weight
    v, factor = embed.shape
    hidden = proj.size(0)
    if factor != proj.size(1):
        raise ValueError("embedding/embed_proj factor mismatch")
    if v != vocab_size:
        raise ValueError(f"embedding rows {v} != vocab_size {vocab_size}")
    if hidden > right.size(0):
        raise ValueError(f"text hidden_dim={hidden} exceeds LLaDA wte width {right.size(0)}")
    if factor > right.size(1):
        raise ValueError(f"need at least {factor} PCA directions, artifact has {right.size(1)}")

    projection_mode = str(getattr(cfg, "text_embedding_projection", "random_orthogonal"))
    q = right.size(0)
    if projection_mode == "random_orthogonal":
        # 固定 seed 的 Q×H 正交列；混合全部 Q 个原始坐标，避免任意 prefix 偏差。
        # 只用于初始化，因此不进入 checkpoint/RNG，也不要求 resume 时重建。
        gen = torch.Generator(device="cpu").manual_seed(20261206)
        matrix = torch.randn(q, hidden, generator=gen, dtype=torch.float64)
        omega = torch.linalg.qr(matrix, mode="reduced").Q.float()
        right_h = omega.t() @ right[:, :factor]
        coordinate = f"fixed_random_orthogonal:{q}->{hidden}:seed20261206"
    elif projection_mode == "prefix":
        right_h = right[:hidden, :factor]
        coordinate = f"prefix:{hidden}/{q}"
    else:
        raise ValueError(f"unknown text_embedding_projection={projection_mode!r}")

    singular = eig[:factor].clamp_min(0).sqrt()
    balanced_scale = singular.sqrt()
    # 若模型词表大于 PCA 行数，超出的特殊 token 保留原随机初始化。
    a = left[:v, :factor] * balanced_scale.unsqueeze(0)
    if v > left.size(0):
        a = torch.cat([a, embed[left.size(0):, :factor].detach().float()], dim=0)
    # nn.Linear weight is [H,F].
    b = right_h * balanced_scale.unsqueeze(0)
    embed.copy_(a.to(dtype=embed.dtype, device=embed.device))
    proj.copy_(b.to(dtype=proj.dtype, device=proj.device))
    total_energy = float(eig.sum().clamp_min(1e-30))
    info = {
        "enabled": True,
        "rank": int(factor),
        "hidden": int(hidden),
        "vocab_rows": int(v),
        "energy_fraction_top_rank": float(eig[:factor].sum() / total_energy),
        "coordinate_projection": coordinate,
        "source": str(cfg.text_embedding_init_path),
        "boundary": "lossy rank-r init plus H-dimensional coordinate projection; no LLaDA transformer",
    }
    return info


def sync_initialized_text_copies(raw_model):
    """Copy only embedding/proj after fresh-run initialization.

    Target and frozen anchor were created before the explicit fresh-run hook;
    they must start from the same pretrained-derived matrices as the online
    encoder.  Other parameters are untouched.
    """
    online = raw_model.text_online
    pairs = []
    for name in ("text_target", "anchor_text"):
        module = getattr(raw_model, name, None)
        if module is not None:
            pairs.append(module)
    with torch.no_grad():
        for module in pairs:
            module.embedding.weight.copy_(online.embedding.weight)
            if online.embed_proj is not None and module.embed_proj is not None:
                module.embed_proj.weight.copy_(online.embed_proj.weight)
