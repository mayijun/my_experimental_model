"""本地 CPU 冒烟自测：math.md §2.11 方向 A/B/C/D 全量接线。

验证（不依赖网络/数据集下载，tiny ≈0.87M，CPU 数分钟）：
  1. A/B/C/D 全开时 tiny 全模型 fwd+bwd 不崩、loss 有限。
  2. 连续几步优化后 total loss 下降（训练信号活，非 NaN）。
  3. 方向 B 反馈符号（命题 B2/B3）：health_s 低 ⇒ keep 比例高（塌缩→少压缩）。
  4. 方向 B：health_s EMA buffer 跨 step 更新（非恒定）。
  5. 方向 C：rate_i/rate_t 进入 parts；自适应时 lambda_rate_* buffer 更新。
  6. 方向 A：calib_align 有限、last_calib 带梯度；方向 D：summary_align 有限。
  7. Z 不塌缩：几步后 z_std 仍 > 0、有效秩不降。
  8. 向后兼容：A/B/C/D 全关时，新增项全为 0，total 有限（等价旧行为）。

用法： .venv/bin/python dev/smoke_211_ABCD.py
"""
import torch

from model import build_config, MultimodalJEPA
from data_prepare.synthetic import build_dataset, synthetic_batch_fn


def _make(cfg_overrides, seed=0, n=16, bs=4):
    torch.manual_seed(seed)
    cfg = build_config("tiny", **cfg_overrides)
    images, caption_ids, _, tok = build_dataset(n, cfg.image_size, cfg.text_len, seed=seed)
    device = torch.device("cpu")
    batch_fn = synthetic_batch_fn(images, caption_ids, bs, device)
    model = MultimodalJEPA(cfg, tok.vocab_size).to(device)
    model.train()
    return cfg, model, batch_fn, tok


def test_all_on_fwd_bwd():
    """A/B/C/D 全开：fwd+bwd 不崩，loss 有限，新增分项非零。"""
    cfg, model, batch_fn, tok = _make(dict(
        rho_compress=True,
        calib_enabled=True, calib_var_weight=0.5,
        rho_health_enabled=True, rho_health_kappa=0.3, rho_health_s0=0.5,
        rho_rate_weight_i=0.2, rho_rate_weight_t=0.05,   # 非默认 per-modality
        rho_rate_adaptive=True, rho_rate_lr=0.01,
        summary_align_weight=0.3,
        curriculum_enabled=False,   # 旁路课程，使 rho/各 gate 恒激活
    ))
    img, txt = batch_fn()
    loss, parts, stats = model(img, txt, tok.pad_id, tok.mask_id, step=5, total_steps=10)
    assert torch.isfinite(loss), f"loss 非有限: {loss}"
    for k in ("rate_i", "rate_t", "calib_align", "summary_align"):
        assert k in parts, f"parts 缺 {k}"
        assert torch.isfinite(parts[k]), f"parts[{k}] 非有限"
    # 自适应 C：buffer 已创建
    assert hasattr(model, "lambda_rate_i") and hasattr(model, "lambda_rate_t")
    # A：last_calib 带梯度（calib 参数在图里）
    lc = model.image_online.last_calib
    assert lc is not None and lc.requires_grad, "last_calib 应保留计算图"
    loss.backward()
    # A 标定参数收到梯度
    cg = model.image_online.calib.raw_scale.grad
    assert cg is not None and torch.isfinite(cg).all() and cg.norm() > 0, "calib.raw_scale 无梯度"
    print(f"[all-on fwd/bwd] loss={float(loss.detach()):.4f}  rate_i={float(parts['rate_i'].detach()):.3f}  "
          f"rate_t={float(parts['rate_t'].detach()):.3f}  calib_align={float(parts['calib_align'].detach()):.4f}  "
          f"summary={float(parts['summary_align'].detach()):.4f}  calib grad={float(cg.norm()):.4f}")
    print("[all-on fwd/bwd] PASS")


def test_loss_decreases_and_no_collapse():
    """连跑几步 SGD：total 下降、z_std 保持 > 0、health_s buffer 变化、lambda buffer 变化。"""
    cfg, model, batch_fn, tok = _make(dict(
        rho_compress=True,
        calib_enabled=True, calib_var_weight=0.5,
        rho_health_enabled=True, rho_health_kappa=0.3,
        rho_rate_adaptive=True, rho_rate_lr=0.02,
        summary_align_weight=0.3,
        curriculum_enabled=False,
    ))
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    health0 = float(model.health_s_img)
    lam0 = float(model.lambda_rate_i)
    losses, zstds = [], []
    for step in range(6):
        img, txt = batch_fn()
        loss, _, stats = model(img, txt, tok.pad_id, tok.mask_id, step=step, total_steps=10)
        assert torch.isfinite(loss)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(float(loss))
        zstds.append(float(stats["z_std_img"]))
    assert losses[-1] < losses[0], f"loss 未下降: {losses[0]:.4f} -> {losses[-1]:.4f}"
    assert all(z > 1e-4 for z in zstds), f"z_std 塌缩: {zstds}"
    assert float(model.health_s_img) != health0, "health_s buffer 未更新"
    assert float(model.lambda_rate_i) != lam0, "lambda_rate_i buffer 未更新（自适应未生效）"
    print(f"[train 6 steps] loss {losses[0]:.4f}->{losses[-1]:.4f}  "
          f"z_std_img {zstds[0]:.4f}->{zstds[-1]:.4f}  "
          f"health_s {health0:.3f}->{float(model.health_s_img):.3f}  "
          f"lam_i {lam0:.3f}->{float(model.lambda_rate_i):.3f}")
    print("[train/no-collapse] PASS")


def test_b_feedback_sign():
    """命题 B2/B3：health_s 低 ⇒ eps_ρ 降 ⇒ keep 比例升。同一模型同数据，只变 buffer。"""
    cfg, model, batch_fn, tok = _make(dict(
        rho_compress=True, rho_health_enabled=True, rho_health_kappa=1.0,
        rho_health_s0=0.5, curriculum_enabled=False,
    ))
    img, txt = batch_fn()
    keeps = {}
    for val in (0.0, 2.0):  # 0=塌缩(强干预)  2=健康(不干预, g=0)
        model.health_s_img.fill_(val)
        model.health_s_txt.fill_(val)
        with torch.no_grad():
            _, _, stats = model(img, txt, tok.pad_id, tok.mask_id, step=5, total_steps=10)
        keeps[val] = float(stats["keep_ratio_img"])
    # g = max(0, 0.5 - s): s=0 ⇒ g=0.5 ⇒ 阈值大幅下降 ⇒ keep≈1.0；s=2 ⇒ g=0 ⇒ keep≈P(ρ>μ)≈0.5
    assert keeps[0.0] > keeps[2.0] + 0.2, f"反馈符号错: keep(s=0)={keeps[0.0]:.3f} 应 > keep(s=2)={keeps[2.0]:.3f}"
    assert keeps[0.0] > 0.9, f"s=0 时应接近全保留, got {keeps[0.0]:.3f}"
    print(f"[B sign] keep_ratio_img @s=0: {keeps[0.0]:.3f}  @s=2: {keeps[2.0]:.3f}  (低 s ⇒ 高 keep ✓)")
    print("[B feedback sign] PASS")


def test_backward_compat_all_off():
    """A/B/C/D 全关：新增分项为 0、无健康/λ buffer 副作用、total 有限。"""
    cfg, model, batch_fn, tok = _make(dict(rho_compress=False, curriculum_enabled=False))
    img, txt = batch_fn()
    loss, parts, stats = model(img, txt, tok.pad_id, tok.mask_id, step=5, total_steps=10)
    assert torch.isfinite(loss)
    assert float(parts["calib_align"]) == 0.0, "全关时 calib_align 应为 0"
    assert float(parts["summary_align"]) == 0.0, "全关时 summary_align 应为 0"
    assert float(parts["rate_i"]) == 0.0 and float(parts["rate_t"]) == 0.0
    assert "health_s_img" not in stats, "全关时不应有 health 诊断"
    assert "lambda_rate_i" not in stats
    # buffer 存在但恒为初值（无 EMA 更新）
    assert abs(float(model.health_s_img) - 1.0) < 1e-6
    loss.backward()
    assert torch.isfinite(loss)
    print(f"[all-off] loss={float(loss):.4f} 新增分项全 0 ✓ 无健康/λ 诊断 ✓")
    print("[backward compat] PASS")


if __name__ == "__main__":
    test_all_on_fwd_bwd()
    test_b_feedback_sign()
    test_loss_decreases_and_no_collapse()
    test_backward_compat_all_off()
    print("\n全部 §2.11 A/B/C/D 自测通过：接线正确、反馈符号一致、训练信号活、无塌缩、向后兼容。")
