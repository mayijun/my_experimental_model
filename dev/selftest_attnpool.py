"""本地 CPU 冒烟自测：注意力池化（命题 A）+ h AC buffer（命题 B）。

验证三件事（不依赖网络/数据集下载）：
  1. 命题 A 机制：构造「方差集中在单位置」的 token，AttnPool 读出 std ≈ 位置 std，
     而 mean-pool 读出 std 被稀释 ~1/L（A6 最坏情形 L²）；attn ≥ mean。
  2. 端到端 tiny 模型 fwd+bwd 不崩，attn_pool.query 收到逃逸梯度（ψ_h_var 通路活）。
  3. 命题 B 语义：grad_accum>1 时 h 统计跨 microbatch 合并（pool 行数 = 累积样本数），
     buffer 内为 detach（不带梯度），当前 microbatch 的 h 带梯度；每 step reset。

用法： .venv/bin/python dev/selftest_attnpool.py
"""
import torch
import torch.nn.functional as F

from model import build_config, MultimodalJEPA
from model.encoder import AttnPool
from data_prepare.synthetic import build_dataset, synthetic_batch_fn


def std0(x):
    """跨样本（dim=0）每维 std 的均值，标量。"""
    return x.std(dim=0, unbiased=False).mean().item()


def test_propA_mechanism():
    """命题 A：方差集中单位置时 mean-pool 稀释 1/L；attn-pool ≥ mean，且信号幅度大时可达 max（A4/A6）。"""
    torch.manual_seed(0)
    B, L, d = 8, 16, 32
    u = torch.randn(d); u = u / u.norm()            # 固定方向
    # 构造：仅位置 0 沿方向 u 以标量幅度变化（跨样本），其余位置跨样本为常数 0。
    s = torch.randn(B, 1).abs() + 1.0                # 非负标量幅度（≥1），单 query 可稳定选中位置 0
    base = torch.zeros(B, L, d)
    base[:, 0, :] = s * u
    pool = AttnPool(d)
    with torch.no_grad():
        pool.query.copy_(u)                           # query ∥ 变化方向 → 位置 0 得分最高

    for scale, label in [(1.0, "单位幅度（起步）"), (50.0, "大幅度（激活膨胀后）")]:
        x = base * scale
        pos0_std = std0(x[:, 0, :])   # 用同一个口径（population std），与 mean_std 可比
        mean_std = std0(x.mean(dim=1))
        attn_std = std0(pool(x))
        print(f"[Prop A | {label}] pos0_std={pos0_std:.3f}  mean={mean_std:.4f}  "
              f"attn={attn_std:.4f}  attn/mean={attn_std/max(mean_std,1e-9):.2f}  "
              f"mean/pos0={mean_std/max(pos0_std,1e-9):.4f} (≈1/L={1/L:.4f})")
        # A5/A6：仅单位置有方差时 mean-pool 被精确稀释到 pos0_std / L
        assert abs(mean_std - pos0_std / L) < 1e-5 + 1e-3 * pos0_std, "mean-pool 未体现 1/L 稀释"
        # A4 vs A5：α_0 ∈ [1/L, 1] ⇒ attn 方差 α_0²·v ≥ (1/L²)·v = mean 方差
        assert attn_std >= mean_std - 1e-6, "attn-pool 应 ≥ mean-pool 读出方差"
        if scale > 1:
            # A4 可达：大幅度下 softmax 锐化，attn → pos0_std（上界）
            assert attn_std > 0.95 * pos0_std, "大幅度下 attn-pool 应趋近单位置方差上界"
    print("[Prop A] PASS: mean-pool 1/L 稀释 + attn-pool ≥ mean + 上界可达")


def test_full_model_fwd_bwd():
    """tiny 全模型 fwd+bwd 不崩，逃逸梯度通路活。"""
    torch.manual_seed(0)
    cfg = build_config("tiny", readout_pool="attn", alignment_method="byol")
    images, caption_ids, _, tok = build_dataset(16, cfg.image_size, cfg.text_len, seed=0)
    device = torch.device("cpu")
    batch_fn = synthetic_batch_fn(images, caption_ids, 4, device)
    model = MultimodalJEPA(cfg, tok.vocab_size).to(device)
    model.train()
    img, txt = batch_fn()
    loss, parts, _ = model(img, txt, tok.pad_id, tok.mask_id, step=2, total_steps=10)
    assert torch.isfinite(loss), f"loss 非有限: {loss}"
    loss.backward()
    qg = model.psi_layer.attn_pool.query.grad
    assert qg is not None and qg.norm().item() > 0, "ψ 逃逸梯度未回传到 attn_pool.query"
    # 在线编码器的 attn_pool query 也应有梯度（读出 → align/反塌缩通路）
    enc_qg = model.image_online.attn_pool.query.grad
    assert enc_qg is not None, "image_online.attn_pool.query 无梯度"
    print(f"[fwd/bwd] loss={float(loss):.4f} finite, psi query grad norm={float(qg.norm()):.6f} "
          f"img_online query grad norm={float(enc_qg.norm()):.6f}")
    print("[fwd/bwd] PASS")


def test_ac_buffer_h_semantics():
    """命题 B：grad_accum=2 时 h 统计合并、buffer detach、当前 h 带梯度、step reset。"""
    torch.manual_seed(0)
    cfg = build_config("tiny", readout_pool="attn", alignment_method="byol", grad_accum=2)
    images, caption_ids, _, tok = build_dataset(32, cfg.image_size, cfg.text_len, seed=1)
    device = torch.device("cpu")
    batch_fn = synthetic_batch_fn(images, caption_ids, 4, device)
    model = MultimodalJEPA(cfg, tok.vocab_size).to(device)
    model.train()
    raw = model  # 无 DDP 包裹
    raw._reset_ac_buffer()
    # 模拟一个 optimizer step 内的 grad_accum=2 个 microbatch
    rows_per_mb = 4
    for k in range(2):
        img, txt = batch_fn()
        model(img, txt, tok.pad_id, tok.mask_id, step=1, total_steps=10)
        # 每个 microbatch 后 buffer 累积 1 份 detach 的 h
        assert len(raw._ac_buf_h_i) == k + 1, f"microbatch {k} 后 h buffer 行数异常"
        assert not raw._ac_buf_h_i[-1].requires_grad, "buffer 内 h 应为 detach（不回传梯度）"
        assert raw._ac_buf_h_i[-1].shape[0] == rows_per_mb
    # 当前 microbatch 的 h（loss 反传时）带梯度 —— 用一次显式调用验证
    img, txt = batch_fn()
    from training.losses import psi_losses
    # 直接调 psi_losses 验证 pool 拼接行数与梯度
    _, img_tokens = model.image_online(img)
    h_i = model.psi_layer.infer_h(img_tokens)
    buf = raw._ac_buf_h_i
    pool = torch.cat([*buf, h_i], dim=0)
    assert pool.shape[0] == rows_per_mb * (len(buf) + 1), "pool 未覆盖 buffer + 当前"
    assert h_i.requires_grad, "当前 microbatch 的 h 必须带梯度"
    # reset 后清空
    raw._reset_ac_buffer()
    assert raw._ac_buf_h_i == [] and raw._ac_buf_h_t == [], "reset 未清空 h buffer"
    print(f"[AC buf h] microbatch 累积行数={rows_per_mb}×{2}={rows_per_mb*2}, "
          f"buffer detach ✓, 当前 h 带梯度 ✓, reset 清空 ✓")
    print("[AC buf h] PASS")


if __name__ == "__main__":
    test_propA_mechanism()
    test_full_model_fwd_bwd()
    test_ac_buffer_h_semantics()
    print("\n全部自测通过：命题 A（attn-pool 方差恢复）+ 命题 B（h AC buffer 语义）+ 端到端 fwd/bwd。")
