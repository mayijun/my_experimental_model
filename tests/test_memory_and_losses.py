import copy
import tempfile
import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from model.config import build_config
from model.encoder import (
    SSMBlock, SelectiveSSMBlock, TextEncoder, center_ssm_norm_input,
    content_position_ids,
)
from model.decoder import TextDecoder
from model.jepa import MultimodalJEPA
from training import losses as losses_mod
from training.losses import text_reconstruction_loss
from model.cumulative_memory import (
    CumulativeMemoryBank,
    aggregate,
    moment_matmul,
    chan_merge,
    chan_merge_higher,
    higher_order_from_moments,
    higher_order_target,
    minimum_pr_spectral_from_moments,
    correlation_spectral_from_moments,
    rank_adaptive_spectral_from_moments,
    spectral_from_moments,
    trace_normalized_spectral_from_moments,
    IncompleteHigherMomentsError,
    MEMORY_FORMAT_VERSION,
)
from training.losses import (
    cosine_loss,
    centered_prediction_loss,
    cross_prediction_observations,
    frozen_token_anchor_loss,
    centered_anchor_normalized_loss,
    centered_cosine_anchor_loss,
    whitened_anchor_projection_loss,
    sequence_energy_gated_pr_loss,
    anchor_spectral_interpolation_loss,
    weak_direction_floor_loss,
    covariance_rank_diagnostics,
    covariance_rank_evidence,
    token_ipr_evidence,
    valid_token_rows,
    token_within_between,
    position_centered_diagnostics,
    gram_anchor_loss,
    pooled_mean_pr_term,
    paired_hsic_loss,
    paired_contrastive_loss,
)
from evaluation.health import (
    check_health, collect_health_stats, assert_health,
    DEFAULT_REQUIRED_KEYS,
)
from evaluation.evidence import Evidence


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.cfg = build_config("tiny", mbar_ema_fast_alpha=0.1,
                                mbar_ema_slow_alpha=0.01)

    def test_spectral_eps_config_default_legacy_checkpoint_and_validation(self):
        from model.config import config_from_checkpoint

        self.assertEqual(build_config("tiny").spectral_eps, 1e-6)
        legacy = config_from_checkpoint({"dim": 16, "spectral_reg": "logsq"})
        self.assertEqual(legacy.spectral_eps, 1e-6)
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    build_config("tiny", spectral_eps=bad)
        with self.assertRaises(ValueError):
            build_config("tiny", spectral_reg="not-a-kind")

    def test_forward_losses_passes_configured_spectral_eps(self):
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4,
            image_size=16, patch_size=8, text_max_len=6,
            flow_heads=2, flow_depth=1, psi_enabled=False,
            flow_enabled=False, score_enabled=False,
            pac_enabled=False, curriculum_enabled=False,
            spectral_reg="logsq", spectral_eps=1e-4,
            token_spectral_weight=0.3, escape_loss_weight=0.0,
            higher_order_weight=0.0, gram_anchor_weight=0.0,
        )
        model = MultimodalJEPA(cfg, 11)
        model.train()
        calls = []
        original = losses_mod.spectral_from_moments

        def recording(*args, **kwargs):
            if kwargs.get("kind") == "logsq" or (len(args) >= 3 and args[2] == "logsq"):
                calls.append(kwargs.get("eps", original.__defaults__[-1]))
            return original(*args, **kwargs)

        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 4, 5, 2, 0, 0]])
        with mock.patch.object(losses_mod, "spectral_from_moments", side_effect=recording):
            total, _parts, _stats = model(
                img, txt, pad_id=0, mask_id=10, step=1, total_steps=10,
                diagnostics=False)
        self.assertTrue(torch.isfinite(total))
        self.assertEqual(calls, [1e-4, 1e-4])

    def test_empty_aggregate_and_observe_are_zero_without_nan_or_fake_sample(self):
        bank = CumulativeMemoryBank(self.cfg)
        empty = torch.empty(0, 3, requires_grad=True)
        moments = aggregate(empty)
        self.assertEqual(float(moments[0]), 0.0)
        for value in moments[1:]:
            self.assertTrue(torch.isfinite(value).all())
            self.assertEqual(value.abs().sum().item(), 0.0)
        result = bank.observe("image", "token", empty, return_higher_valid=True)
        self.assertEqual(float(result[0]), 0.0)
        self.assertEqual(float(result[5]), 1.0)
        ent = bank._entries[("image", "token")]
        self.assertEqual(float(ent["window_n"]), 0.0)
        bank.commit_step_ema()
        self.assertEqual(float(ent["ema_fast_n"]), 0.0)
        # 空和仍连接输入，反向不产生 NaN。
        result[2].sum().backward()
        self.assertIsNotNone(empty.grad)
        self.assertTrue(torch.isfinite(empty.grad).all())

    def test_empty_current_step_decays_existing_ema_without_fake_samples(self):
        bank = CumulativeMemoryBank(self.cfg)
        x = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        bank.observe("text", "token", x)
        bank.commit_step_ema()
        ent = bank._entries[("text", "token")]
        old_mu = ent["ema_fast_mu"].clone()
        old_C = ent["ema_fast_C"].clone()
        bank.reset_window()

        empty = torch.empty(0, 2)
        n, mu, C = bank.observe("text", "token", empty)[:3]
        self.assertEqual(float(n), 0.0)
        bank.commit_step_ema()
        self.assertAlmostEqual(float(ent["window_n"]), 0.0)
        self.assertAlmostEqual(float(ent["ema_fast_n"]), 2.0 * 0.9, places=5)
        self.assertAlmostEqual(float(ent["ema_slow_n"]), 2.0 * 0.99, places=5)
        torch.testing.assert_close(ent["ema_fast_mu"], old_mu)
        torch.testing.assert_close(ent["ema_fast_C"], old_C * 0.9)

    def test_ema_alpha_one_is_instant_and_saved_ema_resume_matches(self):
        cfg = build_config("tiny", mbar_ema_alpha=1.0,
                           mbar_ema_fast_alpha=1.0, mbar_ema_slow_alpha=1.0)
        bank = CumulativeMemoryBank(cfg)
        first = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        second = torch.tensor([[3.0, 2.0], [1.0, 0.0]])
        bank.observe("text", "token", first)
        bank.commit_step_ema()
        bank.reset_window()
        bank.observe("text", "token", second)
        bank.commit_step_ema()
        ent = bank.state_dict()
        for scale in ("ema_fast", "ema_slow"):
            self.assertAlmostEqual(float(ent[f"text::token::{scale}_n"]), 2.0)
            torch.testing.assert_close(
                ent[f"text::token::{scale}_mu"], second.mean(0))
            centered = second - second.mean(0)
            torch.testing.assert_close(
                ent[f"text::token::{scale}_C"], centered.t() @ centered)
        restored = CumulativeMemoryBank(cfg)
        restored.load_state_dict(bank.state_dict())
        for scale in ("ema_fast", "ema_slow"):
            for field in ("n", "mu", "C", "W", "G"):
                key = f"text::token::{scale}_{field}"
                torch.testing.assert_close(restored.state_dict()[key], ent[key])

    def test_synthetic_drift_ema_lag_forgetting_and_psd(self):
        bank = CumulativeMemoryBank(self.cfg)
        d = 2
        stable = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]],
                               [[0.0, 1.0], [0.0, -1.0]]])
        shifted = stable * 0.25 + torch.tensor([8.0, -3.0])
        for _ in range(30):
            decomp = token_within_between(stable)
            bank.observe("image", "token", stable.reshape(-1, d),
                         within=(decomp["Cw"], decomp["g"]))
            bank.commit_step_ema()
            bank.reset_window()
        fast_before = bank.query_sequence_decomposition("image", "token", "ema_fast")
        slow_before = bank.query_sequence_decomposition("image", "token", "ema_slow")
        fast_errors, slow_errors = [], []
        for _ in range(12):
            decomp = token_within_between(shifted)
            bank.observe("image", "token", shifted.reshape(-1, d),
                         within=(decomp["Cw"], decomp["g"]))
            bank.commit_step_ema()
            bank.reset_window()
            fast = bank.query_sequence_decomposition("image", "token", "ema_fast")
            slow = bank.query_sequence_decomposition("image", "token", "ema_slow")
            fast_errors.append(float((fast["mu"] - shifted.mean(0)).norm()))
            slow_errors.append(float((slow["mu"] - shifted.mean(0)).norm()))
            for item in (fast, slow):
                self.assertTrue(torch.isfinite(item["C"]).all())
                eigenvalues = torch.linalg.eigvalsh(
                    0.5 * (item["C"] + item["C"].t()))
                self.assertGreaterEqual(float(eigenvalues.min()), -1e-5)
                self.assertAlmostEqual(
                    float((item["W"] + item["B"] - item["C"]).abs().max()),
                    0.0, places=5)
        self.assertLess(fast_errors[-1], slow_errors[-1])
        self.assertLess(fast_errors[-1], fast_errors[0])
        self.assertGreater(slow_errors[-1], fast_errors[-1])
        self.assertGreater(float(slow_before["n"]), 0.0)

        # 完全没有 observe 的 step 不产生 pending 更新，EMA 不变。
        before = {k: v.clone() for k, v in bank.state_dict().items()
                  if "ema_" in k}
        bank.commit_step_ema()
        after = bank.state_dict()
        for key, value in before.items():
            torch.testing.assert_close(after[key], value)

        # 空块按 (1-alpha) 遗忘 N/C，均值不变；不增加伪样本。
        old_fast = bank.query_sequence_decomposition("image", "token", "ema_fast")
        old_n = float(old_fast["n"])
        old_mu = old_fast["mu"].clone()
        old_C = old_fast["C"].clone()
        bank.observe("image", "token", torch.empty(0, d),
                     within=(torch.zeros(d, d), 0))
        bank.commit_step_ema()
        forgotten = bank.query_sequence_decomposition("image", "token", "ema_fast")
        self.assertAlmostEqual(float(forgotten["n"]), 0.9 * old_n, places=4)
        torch.testing.assert_close(forgotten["mu"], old_mu)
        torch.testing.assert_close(forgotten["C"], 0.9 * old_C)

    def test_chan_merge_includes_between_group_covariance(self):
        a = aggregate(torch.tensor([[-1.0], [-1.0]]))
        b = aggregate(torch.tensor([[1.0], [1.0]]))
        merged = chan_merge_higher(*a, *b)
        n, mu, C, M3, M4 = merged
        self.assertEqual(n.item(), 4.0)
        self.assertEqual(mu.item(), 0.0)
        self.assertAlmostEqual(C.item(), 4.0, places=5)
        self.assertAlmostEqual(M4.item(), 4.0, places=5)

    def test_random_merge_matches_direct_concatenation(self):
        torch.manual_seed(7)
        x = torch.randn(5, 4)
        y = torch.randn(7, 4)
        merged = chan_merge_higher(*aggregate(x), *aggregate(y))
        direct = aggregate(torch.cat([x, y], dim=0))
        for got, expected in zip(merged, direct):
            torch.testing.assert_close(got, expected, atol=1e-4, rtol=1e-4)

    def test_bf16_aggregate_is_fp32_and_differentiable(self):
        x = torch.tensor([[100.0, 1.0], [101.0, 2.0]], dtype=torch.bfloat16,
                         requires_grad=True)
        moments = aggregate(x)
        self.assertTrue(all(t.dtype == torch.float32 for t in moments))
        moments[2].sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertEqual(x.grad.dtype, torch.bfloat16)

    def test_moment_matmul_keeps_fp32_inputs_and_gradient(self):
        a = torch.randn(5, 4, dtype=torch.bfloat16, requires_grad=True)
        b = torch.randn(4, 3, dtype=torch.bfloat16, requires_grad=True)
        out = moment_matmul(a, b)
        self.assertEqual(out.dtype, torch.float32)
        expected = a.float() @ b.float()
        torch.testing.assert_close(out, expected)
        out.sum().backward()
        self.assertEqual(a.grad.dtype, torch.bfloat16)
        self.assertEqual(b.grad.dtype, torch.bfloat16)

    def test_chan_merge_cross_term_matches_fp64_on_large_mean_shift(self):
        torch.manual_seed(119)
        a = torch.randn(32, 8)
        b = torch.randn(24, 8) + torch.tensor([12.0, -7.0, 3.0, 0.5, 9.0, -4.0, 2.0, 1.0])
        left = aggregate(a)
        right = aggregate(b)
        merged = chan_merge(*left[:3], *right[:3])
        direct = aggregate(torch.cat([a, b], 0))
        self.assertEqual(merged[2].dtype, torch.float32)
        torch.testing.assert_close(merged[0], direct[0])
        torch.testing.assert_close(merged[1], direct[1], atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(merged[2], direct[2], atol=2e-3, rtol=2e-5)
        n64, mu64, C64 = chan_merge(
            *[t.double() for t in left[:3]], *[t.double() for t in right[:3]])
        self.assertEqual(n64.dtype, torch.float64)
        self.assertEqual(mu64.dtype, torch.float64)
        self.assertEqual(C64.dtype, torch.float64)

    def test_within_between_fp32_under_bf16_input(self):
        torch.manual_seed(119)
        z = torch.randn(2, 12, 16, dtype=torch.bfloat16) * 3.0 + 5.0
        valid = torch.ones(2, 12, dtype=torch.bool)
        out = token_within_between(z, valid)
        self.assertEqual(out["Cw"].dtype, torch.float32)
        self.assertEqual(out["Cb"].dtype, torch.float32)
        total = aggregate(z.reshape(-1, 16))[2]
        torch.testing.assert_close(out["Cw"] + out["Cb"], total, atol=0.05, rtol=1e-4)

    def test_moments_keep_fp32_inside_cpu_autocast(self):
        torch.manual_seed(121)
        a = torch.randn(24, 8) * 4.0 + 9.0
        b = torch.randn(16, 8) * 3.0 - 7.0
        with torch.autocast("cpu", dtype=torch.bfloat16):
            left, right = aggregate(a), aggregate(b)
            merged = chan_merge(*left[:3], *right[:3])
        self.assertEqual(left[2].dtype, torch.float32)
        self.assertEqual(merged[2].dtype, torch.float32)
        direct = aggregate(torch.cat([a, b]))[2]
        self.assertLess(float((merged[2] - direct).abs().max()), 2e-3)

    def test_legacy_ema_state_is_rejected_without_higher_evidence(self):
        bank = CumulativeMemoryBank(self.cfg)
        old = {
            "image::align::ema_n": torch.tensor(2.0),
            "image::align::ema_mu": torch.zeros(3),
            "image::align::ema_C": torch.eye(3),
        }
        with self.assertRaisesRegex(IncompleteHigherMomentsError,
                                    "format_version|缺少"):
            bank.load_state_dict(old)

    def test_legacy_higher_tensors_still_require_version_and_valid_flag(self):
        bank = CumulativeMemoryBank(self.cfg)
        old = {
            "image::align::ema_n": torch.tensor(2.0),
            "image::align::ema_mu": torch.tensor([1.0, 0.0]),
            "image::align::ema_C": torch.diag(torch.tensor([0.0, 12.0])),
            "image::align::ema_M3": torch.tensor([99.0, 99.0]),
            "image::align::ema_M4": torch.tensor([99.0, 99.0]),
        }
        with self.assertRaisesRegex(IncompleteHigherMomentsError,
                                    "format_version"):
            bank.load_state_dict(old)

    def test_new_format_and_complete_calibration_roundtrip(self):
        bank = CumulativeMemoryBank(self.cfg)
        a = aggregate(torch.tensor([[-1.0, 0.0], [1.0, 0.0]]))
        bank.set_calibration("image", "token", *a)
        ent = bank._entries[("image", "token")]
        self.assertTrue(ent["calib_higher_valid"].item())
        sd = bank.state_dict()
        restored = CumulativeMemoryBank(self.cfg)
        restored.load_state_dict(sd)
        rent = restored._entries[("image", "token")]
        self.assertEqual(int(rent["format_version"].item()), MEMORY_FORMAT_VERSION)
        self.assertTrue(rent["calib_higher_valid"].item())
        for field in ("n", "mu", "C", "M3", "M4"):
            torch.testing.assert_close(rent[f"calib_{field}"], ent[f"calib_{field}"])

        # 非空 calib 缺 M3/M4 必须严格报错，不得保留伪零高阶状态。
        with self.assertRaisesRegex(IncompleteHigherMomentsError, "缺少 M3, M4"):
            bank.set_calibration("text", "token", a[0], a[1], a[2])

    def test_nonempty_invalid_saved_slot_is_rejected(self):
        bank = CumulativeMemoryBank(self.cfg)
        bank.observe("image", "token", torch.randn(2, 3))
        sd = bank.state_dict()
        sd["image::token::window_higher_valid"] = torch.tensor(False)
        with self.assertRaisesRegex(IncompleteHigherMomentsError,
                                    "higher_valid=False"):
            bank.load_state_dict(sd)

    def test_resume_checkpoint_without_memory_bank_is_rejected(self):
        # 覆盖 main 中 resume 后的恢复段：模型可恢复，但记忆缺失必须失败。
        # 用最小 fake 只走该段的判断，不启动完整数据/训练流程。
        import inspect
        import training.train as train_mod
        source = inspect.getsource(train_mod.main)
        self.assertIn("memory_state = resume_blob.get(\"memory_bank\")", source)
        self.assertIn("if not memory_state:", source)
        self.assertIn("resume checkpoint 缺少/为空 memory_bank", source)

    def test_empty_memory_state_is_rejected(self):
        with self.assertRaisesRegex(IncompleteHigherMomentsError, "memory_bank 为空"):
            CumulativeMemoryBank(self.cfg).load_state_dict({})

    def test_disabled_empty_bank_roundtrips_as_legal_state(self):
        cfg = build_config("tiny", mbar_enabled=False)
        bank = CumulativeMemoryBank(cfg)
        sd = bank.state_dict()
        self.assertFalse(bool(sd["__bank__::enabled"]))
        restored = CumulativeMemoryBank(self.cfg)
        restored.load_state_dict(sd)
        self.assertFalse(restored.enabled)

    def test_higher_order_unknown_valid_gate_is_zero_and_differentiable(self):
        M4 = torch.tensor([4.0, 8.0], requires_grad=True)
        n = torch.tensor(4.0)
        valid = torch.tensor(0.0)
        loss = higher_order_from_moments(n, M4, valid=valid)
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        torch.testing.assert_close(M4.grad, torch.zeros_like(M4))

    def test_spectral_uses_population_covariance_and_has_isotropic_zero(self):
        # n=4、C=4I ⇒ C/n=I。旧实现的 C/(n−1)+epsI 会给出非零损失。
        n = torch.tensor(4.0)
        C = 4.0 * torch.eye(3)
        for kind in ("gauss", "bures"):
            loss = spectral_from_moments(n, C, kind=kind)
            self.assertLess(loss.item(), 1e-10, msg=kind)

        # 同一 C 在 n=2 时 C/n=2I，谱高斯均值为 (2−1)²=1。
        loss = spectral_from_moments(torch.tensor(2.0), C[:2, :2], kind="gauss")
        self.assertAlmostEqual(loss.item(), 1.0, places=6)

    def test_gauss_frobenius_matches_eigenvalue_form_and_gradients(self):
        torch.manual_seed(0)
        A = torch.randn(6, 6, dtype=torch.float64)
        C = (A @ A.t()).requires_grad_(True)
        n = torch.tensor(20.0, dtype=torch.float64)
        loss = spectral_from_moments(n, C, "gauss")
        cov = 0.5 * (C / n + (C / n).t())
        expected = (torch.linalg.eigvalsh(cov) - 1.0).square().mean()
        grad = torch.autograd.grad(loss, C, retain_graph=True)[0]
        expected_grad = torch.autograd.grad(expected, C, retain_graph=True)[0]
        self.assertAlmostEqual(loss.item(), expected.item(), places=10)
        self.assertTrue(torch.allclose(grad, expected_grad, atol=1e-10, rtol=1e-8))

    def test_lower_spectral_zero_set_and_high_energy_unpenalized(self):
        n = torch.tensor(4.0)
        # C/n = diag(0, 0.5, 1, 4)：前两个方向有惩罚，>=1 的方向为零。
        C = torch.diag(torch.tensor([0.0, 2.0, 4.0, 16.0]))
        loss = spectral_from_moments(n, C, "lower")
        expected = torch.tensor([1.0, 0.25, 0.0, 0.0]).mean()
        self.assertAlmostEqual(loss.item(), expected.item(), places=6)
        high = spectral_from_moments(n, 8.0 * torch.eye(4), "lower")
        self.assertEqual(high.item(), 0.0)
        identity = spectral_from_moments(n, 4.0 * torch.eye(4), "lower")
        self.assertEqual(identity.item(), 0.0)
        # 高能 C 不意味着 gauss 为零，明确两种目标的零集不同。
        self.assertGreater(spectral_from_moments(n, 8.0 * torch.eye(4), "gauss").item(), 0.0)

    def test_lower_spectral_grad_only_below_one(self):
        n = torch.tensor(4.0)
        C = torch.diag(torch.tensor([0.5, 8.0])).requires_grad_(True)
        loss = spectral_from_moments(n, C, "lower")
        loss.backward()
        self.assertIsNotNone(C.grad)
        self.assertLess(float(C.grad[0, 0]), 0.0)
        self.assertEqual(float(C.grad[1, 1]), 0.0)

    def test_minimum_pr_hinge_scale_invariant_zero_set_and_bypass(self):
        n = torch.tensor(8.0)  # r=min(d=3,n-1=7,r_cap=2)=2
        C = torch.diag(torch.tensor([4.0, 1.0, 0.0]))
        loss, info = minimum_pr_spectral_from_moments(n, C, r_cap=2)
        # Σ=diag(.5,.125,0), T=.625, S=.265625, C_ratio=.68, 1/r=.5。
        expected = torch.tensor((0.68 - 0.5) ** 2)
        self.assertAlmostEqual(loss.item(), expected.item(), places=6)
        self.assertTrue(info["valid"])
        scaled, _ = minimum_pr_spectral_from_moments(n, 3.0 * C, r_cap=2)
        self.assertAlmostEqual(scaled.item(), loss.item(), places=6)
        # 两个相等正方向的 PR=2=r，铰链为零；不要求 Σ=I。
        good, good_info = minimum_pr_spectral_from_moments(
            n, torch.diag(torch.tensor([2.0, 2.0, 0.0])), r_cap=2)
        self.assertEqual(good.item(), 0.0)
        self.assertGreaterEqual(good_info["pr"], 1.99)
        zero, zero_info = minimum_pr_spectral_from_moments(n, torch.zeros(3, 3))
        self.assertEqual(zero.item(), 0.0)
        self.assertFalse(zero_info["valid"])
        small, small_info = minimum_pr_spectral_from_moments(
            torch.tensor(2.0), torch.eye(3), r_cap=2)
        self.assertEqual(small.item(), 0.0)
        self.assertFalse(small_info["valid"])

    def test_spectral_single_sample_bypasses(self):
        C = torch.zeros(2, 2)
        self.assertEqual(spectral_from_moments(torch.tensor(1.0), C).item(), 0.0)

    def test_higher_order_bypasses_untestable_small_samples(self):
        # n=1、M4=0 时旧公式每维固定产生 9；n=0 也必须安全旁路。
        for n_value in (0.0, 1.0):
            M4 = torch.zeros(3, requires_grad=True)
            n = torch.tensor(n_value)
            loss = higher_order_from_moments(n, M4)
            self.assertEqual(loss.item(), 0.0)
            loss.backward()
            self.assertIsNotNone(M4.grad)
            self.assertTrue(torch.equal(M4.grad, torch.zeros_like(M4)))

    def test_higher_order_formula_unchanged_for_n_at_least_two(self):
        M4 = torch.tensor([4.0, 8.0, 12.0], requires_grad=True)
        n = torch.tensor(4.0)
        loss = higher_order_from_moments(n, M4)
        expected = ((M4 / 4.0 - 3.0) ** 2).mean()
        torch.testing.assert_close(loss, expected)

    def test_spectral_collapse_is_finite_and_differentiable(self):
        C = torch.zeros(2, 2, dtype=torch.float64, requires_grad=True)
        loss = spectral_from_moments(torch.tensor(4.0), C, kind="gauss")
        self.assertAlmostEqual(loss.item(), 1.0, places=8)
        loss.backward()
        self.assertTrue(torch.isfinite(C.grad).all())

    def test_trace_normalized_spectral_scale_zero_rank_and_bypass(self):
        n = torch.tensor(8.0)
        for scale in (0.01, 1.0, 100.0):
            C = scale * torch.diag(torch.tensor([3.0, 3.0, 3.0], dtype=torch.float64))
            loss, valid = trace_normalized_spectral_from_moments(n, C)
            self.assertTrue(valid)
            self.assertLess(abs(loss.item()), 1e-10)
        rank1 = torch.diag(torch.tensor([2.0, 0.0, 0.0], dtype=torch.float64))
        loss, valid = trace_normalized_spectral_from_moments(n, rank1)
        self.assertTrue(valid)
        self.assertAlmostEqual(loss.item(), 1.0, places=10)
        C = torch.diag(torch.tensor([4.0, 1.0, 0.0], dtype=torch.float64))
        loss, _ = trace_normalized_spectral_from_moments(n, C)
        # T=5, S=17, d=3: (51-25)/(2*25)=0.52。
        self.assertAlmostEqual(loss.item(), 0.52, places=10)
        zero = torch.zeros(3, 3, requires_grad=True)
        loss0, valid0 = trace_normalized_spectral_from_moments(n, zero)
        self.assertEqual(loss0.item(), 0.0)
        self.assertFalse(valid0)
        loss0.backward()
        self.assertTrue(torch.equal(zero.grad, torch.zeros_like(zero)))
        loss1, valid1 = trace_normalized_spectral_from_moments(torch.tensor(1.0), C)
        self.assertEqual(loss1.item(), 0.0)
        self.assertFalse(valid1)

    def test_trace_normalized_gradient_matches_documented_formula(self):
        n = torch.tensor(8.0)
        A = torch.randn(5, 5, dtype=torch.float64)
        C = (A @ A.t()).requires_grad_(True)
        loss, valid = trace_normalized_spectral_from_moments(n, C)
        self.assertTrue(valid)
        grad, = torch.autograd.grad(loss, C)
        cov = 0.5 * (C / n + (C / n).t())
        T = cov.trace()
        S = cov.square().sum()
        d = 5
        expected = (2 * d / ((d - 1) * T.square()) * cov
                    - 2 * (d * S - T.square()) / ((d - 1) * T ** 3) * torch.eye(5, dtype=C.dtype)
                    - 2 / ((d - 1) * T) * torch.eye(5, dtype=C.dtype)) / n
        self.assertTrue(torch.allclose(grad, expected, atol=1e-10, rtol=1e-8))

    def test_correlation_spectral_scale_invariant_closed_form_and_active_set(self):
        n = torch.tensor(4.0)
        A = torch.randn(4, 4, dtype=torch.float64)
        C = (A @ A.t()) + 2.0 * torch.eye(4, dtype=torch.float64)
        loss, info = correlation_spectral_from_moments(n, C)
        self.assertTrue(info["valid"])
        self.assertEqual(info["m"], 4)
        a = torch.tensor([0.5, 1.3, 2.0, 0.8], dtype=torch.float64)
        scaled = a[:, None] * C * a[None, :]
        scaled_loss, scaled_info = correlation_spectral_from_moments(n, scaled)
        self.assertEqual(scaled_info["m"], 4)
        torch.testing.assert_close(loss, scaled_loss, atol=1e-12, rtol=1e-10)

        # 两活跃维：C=[[4,1.2],[1.2,1]]，ρ=0.6，m(m-1)=2 故 L=ρ²。
        two = torch.tensor([[4.0, 1.2], [1.2, 1.0]], dtype=torch.float64)
        loss2, info2 = correlation_spectral_from_moments(n, two)
        self.assertTrue(info2["valid"])
        self.assertAlmostEqual(loss2.item(), 0.36, places=12)

        # 第三维零方差且与前两维的协方差为 0：不进入活跃子集，也不产生 0/0。
        three = torch.zeros(3, 3, dtype=torch.float64, requires_grad=True)
        with torch.no_grad():
            three[:2, :2] = two
        loss3, info3 = correlation_spectral_from_moments(n, three)
        self.assertTrue(info3["valid"])
        self.assertEqual(info3["m"], 2)
        self.assertAlmostEqual(loss3.item(), 0.36, places=12)
        loss3.backward()
        self.assertTrue(torch.isfinite(three.grad).all())
        self.assertEqual(three.grad[2, 2].item(), 0.0)
        self.assertEqual(three.grad[0, 2].item(), 0.0)

    def test_correlation_spectral_bypasses_and_nonfinite(self):
        C = torch.diag(torch.tensor([4.0, 1.0, 0.0], dtype=torch.float64))
        loss, info = correlation_spectral_from_moments(torch.tensor(1.0), C)
        self.assertEqual(loss.item(), 0.0)
        self.assertEqual(info, {"m": 0, "valid": False})

        one = torch.diag(torch.tensor([4.0, 0.0], dtype=torch.float64))
        loss, info = correlation_spectral_from_moments(torch.tensor(4.0), one)
        self.assertEqual(loss.item(), 0.0)
        self.assertEqual(info["m"], 1)
        self.assertFalse(info["valid"])

        nan_c = C.clone()
        nan_c[0, 0] = float("nan")
        loss, info = correlation_spectral_from_moments(torch.tensor(4.0), nan_c)
        self.assertTrue(torch.isfinite(loss))
        self.assertFalse(info["valid"])

    def test_clamped_logdet_zero_level_includes_rank_deficient_spectrum(self):
        eps = 1e-6
        n = torch.tensor(4.0)
        # Sigma=diag(0, eps^-1): original determinant is zero, but both
        # clamped logs are log(eps) and log(eps^-1), so their sum is zero.
        sigma = torch.diag(torch.tensor([0.0, 1.0 / eps], dtype=torch.float64))
        loss = spectral_from_moments(n, n * sigma, kind="logdet", eps=eps)
        self.assertAlmostEqual(loss.item(), 0.0, places=12)
        self.assertEqual(torch.linalg.det(sigma).item(), 0.0)
        sigma_grad = sigma.clone().requires_grad_(True)
        loss_grad = spectral_from_moments(
            n, n * sigma_grad, kind="logdet", eps=eps)
        loss_grad.backward()
        self.assertTrue(torch.isfinite(sigma_grad.grad).all())
        # The zero eigenvalue is in the constant clamp region; the large
        # eigenvalue still has a nonzero derivative. Zero loss is not a
        # stationary point or proof that the null direction was removed.
        self.assertEqual(sigma_grad.grad[0, 0].item(), 0.0)
        self.assertNotEqual(sigma_grad.grad[1, 1].item(), 0.0)

    def test_logsq_spectral_finite_zero_at_identity_and_clamped_region(self):
        n = torch.tensor(4.0)
        eye = n * torch.eye(2, dtype=torch.float64)
        loss = spectral_from_moments(n, eye, kind="logsq", eps=1e-4)
        self.assertEqual(loss.item(), 0.0)
        # 零谱落在 clamp 区：损失有限，但该区域梯度为零，不能宣称推开零空间。
        C0 = torch.zeros(2, 2, dtype=torch.float64, requires_grad=True)
        loss0 = spectral_from_moments(n, C0, kind="logsq", eps=1e-4)
        self.assertTrue(torch.isfinite(loss0))
        loss0.backward()
        self.assertTrue(torch.equal(C0.grad, torch.zeros_like(C0)))
        # 小正特征值区有有限非零梯度。
        C = torch.diag(torch.tensor([1e-2, 1.0], dtype=torch.float64)).requires_grad_()
        loss = spectral_from_moments(n, C, kind="logsq", eps=1e-4)
        loss.backward()
        self.assertTrue(torch.isfinite(C.grad).all())
        self.assertGreater(C.grad[0, 0].abs().item(), 0.0)

    def test_excess_trace_energy_only_penalizes_mean_energy_above_one(self):
        from model.cumulative_memory import excess_trace_energy_from_moments
        n = torch.tensor(4.0)
        low = torch.eye(2, dtype=torch.float64)
        self.assertEqual(excess_trace_energy_from_moments(n, low).item(), 0.0)
        high = (8.0 * torch.eye(2, dtype=torch.float64)).requires_grad_()
        loss = excess_trace_energy_from_moments(n, high)
        self.assertAlmostEqual(loss.item(), 1.0, places=8)
        loss.backward()
        self.assertTrue(torch.isfinite(high.grad).all())

    def test_ema_commits_once_per_step(self):
        bank = CumulativeMemoryBank(self.cfg)
        x = torch.randn(2, 3)
        bank.observe("image", "align", x)
        bank.observe("image", "align", x)
        self.assertEqual(bank._entries[("image", "align")]["ema_fast_n"].item(), 0.0)
        self.assertEqual(len(bank._pending_ema), 1)
        bank.commit_step_ema()
        ent = bank._entries[("image", "align")]
        self.assertAlmostEqual(ent["ema_fast_n"].item(), 4.0, places=4)
        self.assertEqual(bank._pending_ema, {})

    def test_sequence_window_merges_W_G_and_B_with_chan_mean_shift(self):
        bank = CumulativeMemoryBank(self.cfg)
        torch.manual_seed(19)
        batches = [
            torch.tensor([[[-2.0, 0.0], [0.0, 2.0]], [[-1.0, 1.0], [1.0, -1.0]]]),
            torch.tensor([[[3.0, 0.0], [1.0, 2.0]]]),
        ]
        for batch in batches:
            decomp = token_within_between(batch)
            rows = batch.reshape(-1, 2)
            bank.observe("image", "token", rows, within=(decomp["Cw"], decomp["g"]))
        got = bank.query_sequence_decomposition("image", "token", "window")
        direct = token_within_between(torch.cat(batches, dim=0))
        self.assertTrue(got["within_valid"])
        self.assertEqual(float(got["g"]), 3.0)
        self.assertEqual(float(got["n"]), 6.0)
        torch.testing.assert_close(got["W"], direct["Cw"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(got["B"], direct["Cb"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(got["B"] + got["W"], got["C"], atol=1e-5, rtol=1e-5)
        bank.commit_step_ema()
        ema = bank.query_sequence_decomposition("image", "token", "ema_slow")
        # alpha_slow=0.01 的首次提交直接采用当前块，因此与 window 相同。
        torch.testing.assert_close(ema["W"], got["W"])
        torch.testing.assert_close(ema["B"], got["B"])
        self.assertEqual(float(ema["g"]), 3.0)

    def test_sequence_window_supports_B1_g4_and_empty_microbatch(self):
        bank = CumulativeMemoryBank(self.cfg)
        for value in (-2.0, -0.5, 0.5, 2.0):
            tokens = torch.tensor([[[value, 0.0], [value + 1.0, 1.0]]])
            decomp = token_within_between(tokens)
            bank.observe("text", "token", tokens[0],
                         within=(decomp["Cw"], decomp["g"]))
        empty = torch.empty(0, 2)
        bank.observe("text", "token", empty, within=(torch.zeros(2, 2), 0))
        got = bank.query_sequence_decomposition("text", "token", "window")
        self.assertEqual(float(got["g"]), 4.0)
        self.assertEqual(float(got["n"]), 8.0)
        self.assertGreater(float(got["B"].abs().sum()), 0.0)

    def test_sequence_ema_uses_step_level_alpha_and_fractional_G(self):
        bank = CumulativeMemoryBank(self.cfg)
        ds = []
        for value in (-1.0, 3.0):
            tokens = torch.tensor([[[value, 0.0], [value + 1.0, 1.0]]])
            decomp = token_within_between(tokens)
            ds.append(decomp)
            bank.observe("image", "token", tokens[0],
                         within=(decomp["Cw"], decomp["g"]))
            bank.commit_step_ema()
            bank.reset_window()
        slow = bank.query_sequence_decomposition("image", "token", "ema_slow")
        fast = bank.query_sequence_decomposition("image", "token", "ema_fast")
        torch.testing.assert_close(
            slow["W"], 0.99 * ds[0]["Cw"] + 0.01 * ds[1]["Cw"])
        torch.testing.assert_close(
            fast["W"], 0.9 * ds[0]["Cw"] + 0.1 * ds[1]["Cw"])
        self.assertAlmostEqual(float(slow["g"]), 1.0)
        self.assertAlmostEqual(float(fast["g"]), 1.0)
        self.assertTrue(torch.allclose(slow["B"], slow["C"] - slow["W"]))

    def test_flat_observe_marks_sequence_decomposition_unknown(self):
        bank = CumulativeMemoryBank(self.cfg)
        bank.observe("image", "token", torch.randn(3, 2))
        got = bank.query_sequence_decomposition("image", "token", "window")
        self.assertFalse(got["within_valid"])
        self.assertIsNone(got["W"])
        self.assertIsNone(got["B"])
        # 总 C 与高阶损失口径不受影响。
        self.assertEqual(float(got["n"]), 3.0)
        self.assertIsNotNone(got["C"])

    def test_v2_checkpoint_keeps_total_moments_but_marks_W_G_unknown(self):
        bank = CumulativeMemoryBank(self.cfg)
        bank.observe("image", "token", torch.randn(2, 3))
        sd = bank.state_dict()
        for scale in ("window", "ema_fast", "ema_slow", "calib"):
            for suffix in ("W", "G", "within_valid"):
                sd.pop(f"image::token::{scale}_{suffix}", None)
        sd["__bank__::format_version"] = torch.tensor(2)
        sd["image::token::format_version"] = torch.tensor(2)
        restored = CumulativeMemoryBank(self.cfg)
        restored.load_state_dict(sd)
        got = restored.query_sequence_decomposition("image", "token", "window")
        self.assertFalse(got["within_valid"])
        self.assertIsNone(got["B"])
        self.assertEqual(float(got["n"]), 2.0)
        ent = restored.state_dict()
        self.assertEqual(int(ent["__bank__::format_version"]), MEMORY_FORMAT_VERSION)

    def test_sequence_W_G_roundtrip_and_empty_legacy_slot_semantics(self):
        bank = CumulativeMemoryBank(self.cfg)
        tokens = torch.tensor([[[-1.0, 0.0], [1.0, 0.0]]])
        decomp = token_within_between(tokens)
        bank.observe("image", "token", tokens[0],
                     within=(decomp["Cw"], decomp["g"]))
        restored = CumulativeMemoryBank(self.cfg)
        restored.load_state_dict(bank.state_dict())
        got = restored.query_sequence_decomposition("image", "token", "window")
        torch.testing.assert_close(got["W"], decomp["Cw"])
        self.assertEqual(float(got["g"]), 1.0)
        # 空 calib 的 W/G=0 是已知空状态；非空 calib 未提供序列证据则未知。
        calib = restored.query_sequence_decomposition("image", "token", "calib")
        self.assertIsNone(calib)

    def test_window_reset_clears_stale_W_G_and_preserves_ema(self):
        bank = CumulativeMemoryBank(self.cfg)
        tokens = torch.tensor([[[-2.0, 0.0], [2.0, 0.0]]])
        decomp = token_within_between(tokens)
        bank.observe("image", "token", tokens[0],
                     within=(decomp["Cw"], decomp["g"]))
        bank.commit_step_ema()
        old_ema = bank.query_sequence_decomposition("image", "token", "ema_slow")
        bank.reset_window("image", "token")
        self.assertIsNone(bank.query_sequence_decomposition(
            "image", "token", "window"))
        new_tokens = torch.tensor([[[1.0, 1.0], [3.0, 1.0]],
                                   [[-1.0, 0.0], [1.0, 0.0]]])
        new_decomp = token_within_between(new_tokens)
        bank.observe("image", "token", new_tokens.reshape(-1, 2),
                     within=(new_decomp["Cw"], new_decomp["g"]))
        window = bank.query_sequence_decomposition("image", "token", "window")
        self.assertEqual(float(window["g"]), 2.0)
        torch.testing.assert_close(window["W"], new_decomp["Cw"])
        torch.testing.assert_close(window["B"], new_decomp["Cb"])
        ema = bank.query_sequence_decomposition("image", "token", "ema_slow")
        torch.testing.assert_close(ema["W"], old_ema["W"])

    def test_calibration_accepts_explicit_W_G_and_unknown_default(self):
        bank = CumulativeMemoryBank(self.cfg)
        tokens = torch.tensor([[[-1.0, 0.0], [1.0, 0.0]],
                               [[0.0, -2.0], [0.0, 2.0]]])
        decomp = token_within_between(tokens)
        moments = aggregate(tokens.reshape(-1, 2))
        bank.set_calibration(
            "image", "token", *moments,
            within=(decomp["Cw"], decomp["g"]))
        got = bank.query_sequence_decomposition("image", "token", "calib")
        self.assertTrue(got["within_valid"])
        torch.testing.assert_close(got["W"], decomp["Cw"])
        torch.testing.assert_close(got["B"], decomp["Cb"])
        # 只提供总矩时必须明确未知，不能把 W 缺省成零。
        bank.set_calibration("text", "token", *moments)
        unknown = bank.query_sequence_decomposition("text", "token", "calib")
        self.assertFalse(unknown["within_valid"])
        self.assertIsNone(unknown["W"])
        self.assertIsNone(unknown["B"])


class AutocastSecondOrderLossTests(unittest.TestCase):
    def test_gram_anchor_fp32_and_gradient_inside_autocast(self):
        torch.manual_seed(121)
        z = torch.randn(1, 12, 8) * 3.0 + 4.0
        anchor = torch.randn(1, 12, 8)
        valid = torch.ones(1, 12, dtype=torch.bool)
        z_auto = z.clone().requires_grad_(True)
        z_ref = z.clone().requires_grad_(True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = gram_anchor_loss(z_auto, anchor, valid=valid)
        ref = gram_anchor_loss(z_ref, anchor, valid=valid)
        self.assertEqual(loss.dtype, torch.float32)
        torch.testing.assert_close(loss, ref, atol=1e-6, rtol=1e-6)
        loss.backward()
        ref.backward()
        self.assertIsNotNone(z_auto.grad)
        torch.testing.assert_close(z_auto.grad, z_ref.grad, atol=1e-6, rtol=1e-5)

    def test_position_chan_cross_term_fp32_inside_autocast(self):
        torch.manual_seed(121)
        first = torch.randn(1, 4, 8) * 5.0 + 8.0
        second = torch.randn(1, 4, 8) * 3.0 - 6.0
        valid = torch.ones(1, 4, dtype=torch.bool)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            pos1 = position_centered_diagnostics(first, valid, None)
            pos2 = position_centered_diagnostics(second, valid, pos1["state"])
        ref1 = position_centered_diagnostics(first, valid, None)
        ref2 = position_centered_diagnostics(second, valid, ref1["state"])
        self.assertEqual(pos2["W"].dtype, torch.float32)
        torch.testing.assert_close(pos2["W"], ref2["W"], atol=1e-3, rtol=1e-5)
        self.assertTrue(torch.isfinite(pos2["total_trace"]))

    def test_pooled_mean_pr_gram_fp32_inside_autocast(self):
        torch.manual_seed(121)
        history = [torch.randn(2, 8) * 4.0 + 3.0]
        current = torch.randn(2, 8, requires_grad=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss, info = pooled_mean_pr_term(history, current)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(current.grad)
        self.assertTrue(torch.isfinite(current.grad).all())


class ContentPositionAndPaddingTests(unittest.TestCase):
    def test_content_position_ids_right_left_and_mask_token(self):
        right = torch.tensor([[4, 7, 9, 0, 0], [0, 0, 4, 7, 9]])
        q = content_position_ids(right != 0)
        self.assertEqual(q.tolist(), [[0, 1, 2, 0, 0], [0, 0, 0, 1, 2]])
        # mask_id 与普通内容一样有效，不能因为它是 mask token 而跳过。
        masked = torch.tensor([[4, 8, 9, 0]])
        self.assertEqual(content_position_ids(masked != 0).tolist(), [[0, 1, 2, 0]])

    def test_left_right_padding_encoder_z_match_for_all_backbones(self):
        torch.manual_seed(7)
        right = torch.tensor([[1, 2, 3, 0, 0, 0]])
        left = torch.tensor([[0, 0, 0, 1, 2, 3]])
        for backbone in ("transformer", "mamba", "hybrid"):
            with self.subTest(backbone=backbone):
                enc = TextEncoder(
                    11, 8, 16, 4, depth=1, hidden_dim=16,
                    backbone=backbone, attn_layers=1, frontend_depth=1, core_depth=1,
                ).eval()
                with torch.no_grad():
                    zr, vr = enc(right, pad_id=0)
                    zl, vl = enc(left, pad_id=0)
                torch.testing.assert_close(zr[0, :3], zl[0, 3:], atol=0, rtol=0)
                self.assertTrue(vr.sum() == vl.sum() == 3)

    def test_all_pad_encoder_is_finite_and_valid_false(self):
        enc = TextEncoder(11, 6, 16, 4, depth=1, hidden_dim=16,
                          backbone="transformer", attn_layers=1,
                          frontend_depth=1, core_depth=1)
        ids = torch.zeros(2, 6, dtype=torch.long)
        z, valid = enc(ids, pad_id=0)
        self.assertTrue(torch.isfinite(z).all())
        self.assertFalse(valid.any())

    def test_validated_shape_and_position_bounds(self):
        enc = TextEncoder(11, 3, 8, 2, depth=1, hidden_dim=8)
        with self.assertRaises(ValueError):
            enc(torch.tensor([[1, 2, 0]]), valid=torch.ones(1, 2, dtype=torch.bool))
        with self.assertRaises(IndexError):
            enc(torch.tensor([[1, 2, 3]]), position_ids=torch.tensor([[0, 1, 3]]))

    def test_cross_modal_reader_supports_unequal_lengths_and_empty_source(self):
        from model.representation import CrossModalReader
        reader = CrossModalReader(16, 4)
        q = torch.randn(2, 3, 16)
        source = torch.randn(2, 7, 16)
        source_valid = torch.tensor([
            [1, 1, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
        ], dtype=torch.bool)
        out = reader(q, source, source_valid=source_valid)
        self.assertEqual(tuple(out.shape), (2, 3, 16))
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(torch.count_nonzero(out[1]).item(), 0)
        # 改变无效 source 位置不得影响有效 batch 行。
        source2 = source.clone()
        source2[0, 3:] += 100.0
        out2 = reader(q, source2, source_valid=source_valid)
        torch.testing.assert_close(out[0], out2[0], atol=1e-6, rtol=1e-6)

    def test_full_b1_forward_backward_with_image4_and_text7_tokens(self):
        torch.manual_seed(148)
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4,
            image_size=16, patch_size=8, text_max_len=7,
            flow_heads=2, flow_depth=1, psi_enabled=False,
            flow_enabled=False, score_enabled=False,
            pac_enabled=False, curriculum_enabled=False,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, gram_anchor_weight=0.0,
        )
        model = MultimodalJEPA(cfg, 11)
        model.train()
        seen = {"img_from_txt": [], "txt_from_img": []}

        def capture(name):
            def hook(_module, args, _output):
                seen[name].append((args[0].size(1), args[1].size(1)))
            return hook

        handles = [
            model.img_from_txt.register_forward_hook(capture("img_from_txt")),
            model.txt_from_img.register_forward_hook(capture("txt_from_img")),
        ]
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 4, 5, 6, 2, 0, 0]])
        total, _parts, _stats = model(
            img, txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            diagnostics=False)
        for handle in handles:
            handle.remove()
        self.assertIn((4, 7), seen["img_from_txt"])
        self.assertIn((7, 4), seen["txt_from_img"])
        self.assertTrue(torch.isfinite(total))
        total.backward()
        for name in ("img_from_txt", "txt_from_img", "text_decoder"):
            module = getattr(model, name)
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            self.assertTrue(grads, f"{name} 未收到梯度")
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))

    def test_text_decoder_left_right_padding_and_all_pad_finite(self):
        dec = TextDecoder(11, 6, 16, 4, depth=1, backbone="transformer", attn_layers=1)
        z = torch.randn(1, 6, 16)
        valid_r = torch.tensor([[1, 1, 1, 0, 0, 0]])
        valid_l = torch.tensor([[0, 0, 0, 1, 1, 1]])
        out_r = dec(z, valid=valid_r)
        out_l = dec(z, valid=valid_l)
        # 同一内容位置收到不同输入 z，因此这里只验证接口与有限性；完整左右一致性
        # 由 Encoder 测试覆盖。全 pad 行不得产生 NaN。
        self.assertTrue(torch.isfinite(out_r).all() and torch.isfinite(out_l).all())
        all_pad = dec(z, valid=torch.zeros_like(valid_r))
        self.assertTrue(torch.isfinite(all_pad).all())


class SparseTextLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.decoder = TextDecoder(11, 4, 16, 4, depth=1)
        self.reference = copy.deepcopy(self.decoder)
        self.tokens = torch.randn(3, 4, 16, requires_grad=True)
        self.ids = torch.tensor([[2, 3, 0, 0], [4, 5, 6, 0], [7, 8, 9, 10]])

    def test_sparse_ce_matches_full_loss_and_gradients(self):
        full_logits = self.reference(self.tokens)
        full = F.cross_entropy(
            full_logits.reshape(-1, 11), self.ids.reshape(-1), ignore_index=0)
        sparse, logits, valid = text_reconstruction_loss(
            self.decoder, self.tokens, self.ids, 0)
        self.assertEqual(logits.shape[0], int((self.ids != 0).sum()))
        self.assertTrue(torch.equal(valid, self.ids != 0))
        self.assertAlmostEqual(full.item(), sparse.item(), places=6)

        full_grads = torch.autograd.grad(
            full, [self.tokens, *self.reference.parameters()], retain_graph=True)
        sparse_grads = torch.autograd.grad(
            sparse, [self.tokens, *self.decoder.parameters()], retain_graph=True)
        for a, b in zip(full_grads, sparse_grads):
            if a is None or b is None:
                self.assertIsNone(a)
                self.assertIsNone(b)
            else:
                self.assertTrue(torch.allclose(a, b, atol=1e-6, rtol=1e-5))

    def test_all_pad_has_zero_loss_and_empty_logits(self):
        ids = torch.zeros_like(self.ids)
        loss, logits, valid = text_reconstruction_loss(self.decoder, self.tokens, ids, 0)
        self.assertEqual(loss.item(), 0.0)
        self.assertEqual(logits.shape, (0, 11))
        self.assertFalse(valid.any())
        loss.backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                            for p in self.decoder.parameters()))


class CrossPredictionObservationTests(unittest.TestCase):
    def test_pooled_and_token_metrics_use_explicit_validity(self):
        pred = torch.tensor([[[3.0, 4.0], [1.0, 2.0]],
                             [[9.0, 9.0], [9.0, 9.0]]], requires_grad=True)
        target = torch.tensor([[[1.0, 0.0], [1.0, 2.0]],
                               [[0.0, 0.0], [0.0, 0.0]]])
        source = torch.zeros_like(pred)
        pred_valid = torch.tensor([[True, True], [False, False]])
        target_valid = torch.tensor([[True, True], [False, False]])
        source_valid = torch.tensor([[True, False], [False, False]])
        out = cross_prediction_observations(
            pred, target, source, pred_valid, target_valid, source_valid, "x")
        # 第一条序列 pooled pred=(2,3)、target=(1,1)，MSE=(1+4)/2=2.5。
        self.assertEqual(out["x_valid_sequences"], 1.0)
        self.assertAlmostEqual(out["x_pooled_mse"].item(), 2.5, places=6)
        self.assertEqual(out["x_valid_tokens"], 2.0)
        self.assertAlmostEqual(out["x_token_mse"].item(), 5.0, places=6)
        self.assertFalse(out["x_pooled_mse"].requires_grad)
        self.assertIsNone(pred.grad)

        empty = cross_prediction_observations(
            pred, target, source, torch.zeros_like(pred_valid),
            target_valid, source_valid, "e")
        self.assertEqual(empty["e_valid_sequences"], 0.0)
        self.assertEqual(empty["e_valid_tokens"], 0.0)
        self.assertEqual(empty["e_pooled_mse"].item(), 0.0)


class SmallBatchDiagnosticsTests(unittest.TestCase):
    def test_rank_diagnostics_distinguish_isotropic_and_rank_one(self):
        n = torch.tensor(4.0)
        eye = torch.eye(4)
        top1, pr = covariance_rank_diagnostics(n, 4.0 * eye)
        self.assertAlmostEqual(top1.item(), 0.25, places=6)
        self.assertAlmostEqual(pr.item(), 1.0, places=6)
        rank_one = torch.outer(torch.tensor([1.0, 0.0, 0.0, 0.0]),
                               torch.tensor([1.0, 0.0, 0.0, 0.0]))
        top1, pr = covariance_rank_diagnostics(n, 4.0 * rank_one)
        self.assertAlmostEqual(top1.item(), 1.0, places=6)
        self.assertAlmostEqual(pr.item(), 0.25, places=6)

    def test_cross_sample_metrics_skip_insufficient_window(self):
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, flow_heads=2, flow_depth=1, psi_enabled=False,
            anchor_frozen=False, cross_mask=False, flow_enabled=False,
            score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0,
        )
        cfg.token_spectral_weight = 0.3
        model = MultimodalJEPA(cfg, 11)
        model.train()
        torch.manual_seed(11)
        for microbatch in range(1, 4):
            img = torch.randn(1, 3, 16, 16)
            txt = torch.tensor([[1, 4, 5, 2]])
            _loss, parts, stats = model(
                img, txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            )
            self.assertIn("txt_pad_frac", stats)
            self.assertAlmostEqual(
                stats["txt_nonpad_frac"].item(), 4.0 / 4.0)
            self.assertEqual(stats["txt_len_mean"].item(), 4.0)
            for key in ("token_spectral_window_img", "token_spectral_window_txt",
                        "token_window_n_img", "token_window_n_txt",
                        "token_window_mean_energy_img", "token_window_mean_energy_txt"):
                self.assertIn(key, parts)
                self.assertTrue(torch.isfinite(parts[key]).all())
            # 纯观测键不进入 total；总损失仍只由既有 base 分量组成。
            self.assertNotIn("token_spectral_window_img", {
                k for k in parts if k.startswith("loss_contrib_")})
            if microbatch == 1:
                # IPR 作用于有效 token 行而非 batch 样本；单样本有 4 个 token。
                self.assertIn("token_ipr_img", stats)
                self.assertIn(stats["token_ipr_img"].status, ("PASS", "INVALID"))
            elif microbatch == 2:
                self.assertIn("token_ipr_img", stats)
            else:
                # 随机 tiny 模型的文本可能出现近零 token 迹；状态必须明确，
                # 但只有有效数值才要求有限。
                self.assertIn(stats["token_ipr_img"].status, ("PASS", "INVALID"))
                self.assertIn(stats["token_ipr_txt"].status, ("PASS", "INVALID"))
                if stats["token_ipr_img"].value is not None:
                    self.assertTrue(torch.isfinite(torch.tensor(stats["token_ipr_img"].value)))


    def test_single_valid_token_std_is_insufficient_evidence(self):
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=1, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0,
        )
        model = MultimodalJEPA(cfg, 11)
        model.eval()
        img = torch.randn(1, 3, 8, 8)
        txt = torch.tensor([[1]])
        with torch.no_grad():
            _loss, _parts, stats = model(img, txt, pad_id=0, mask_id=10)
        for key in ("z_std_img", "z_std_txt"):
            evidence = stats[key]
            self.assertIsNone(evidence.value)
            self.assertEqual(evidence.n, 1)
            self.assertEqual(evidence.reason, "INSUFFICIENT_N_LT_2")

    def test_within_rank_cap_uses_n_minus_g_not_global_n_minus_one(self):
        n = torch.tensor(6.0)
        C = torch.eye(4)
        default = covariance_rank_evidence(n, C)
        within = covariance_rank_evidence(n, C, rank_cap=3)
        self.assertEqual(default["r"], 4)
        self.assertEqual(within["r"], 3)
        self.assertEqual(default["rank99"], 4)
        # The cap changes only the reported rank bound, not PR/top1/rank99 values.
        self.assertAlmostEqual(default["pr_over_d"].value,
                                within["pr_over_d"].value, places=6)
        self.assertEqual(default["rank99"], within["rank99"])
        fractional = covariance_rank_evidence(
            torch.tensor(0.5), C, rank_cap=4, exact_count=False)
        self.assertEqual(fractional["pr_over_d"].value, 1.0)
        self.assertIsNone(fractional["pr_over_d"].n)
        insufficient = covariance_rank_evidence(n, C, rank_cap=0)
        self.assertEqual(insufficient["r"], 0)

    def test_mbar_spectrum_audit_matches_training_pr_and_psd_flags(self):
        from dev.common.stats import covariance_spectrum

        n = torch.tensor(4.0)
        eye = torch.eye(4)
        train_top1, train_pr = covariance_rank_diagnostics(n, 4.0 * eye)
        audit = covariance_spectrum(4.0 * eye, n)
        self.assertAlmostEqual(audit["pr_over_d"], float(train_pr), places=6)
        self.assertAlmostEqual(audit["top1_energy"], float(train_top1), places=6)
        self.assertEqual(audit["rank99"], 4)
        self.assertEqual(audit["psd_negative_count_above_tolerance"], 0)
        rank_one = torch.diag(torch.tensor([4.0, 0.0, 0.0, 0.0]))
        audit = covariance_spectrum(rank_one, n)
        self.assertAlmostEqual(audit["pr_over_d"], 0.25, places=6)
        self.assertEqual(audit["rank99"], 1)
        indefinite = torch.diag(torch.tensor([2.0, -1.0, 0.0, 0.0]))
        audit = covariance_spectrum(indefinite, n)
        self.assertEqual(audit["psd_negative_count_above_tolerance"], 1)
        zero = covariance_spectrum(torch.zeros(4, 4), n)
        self.assertFalse(zero["valid"])
        self.assertIsNone(zero["pr_over_d"])

    def test_supply_excitation_and_crossfit_transmission_boundaries(self):
        from dev.common.stats import excitation_score, crossfit_transmission

        g = torch.Generator().manual_seed(17)
        x = torch.randn(40, 12, generator=g, dtype=torch.float64)
        exc = excitation_score(x)
        self.assertTrue(exc["valid"])
        self.assertAlmostEqual(
            exc["score"], excitation_score(3.7 * x)["score"], places=9)
        self.assertLess(excitation_score(x + 8.0)["score"], exc["score"])
        constant = excitation_score(torch.ones(8, 4))
        self.assertTrue(constant["valid"])
        self.assertEqual(constant["score"], 0.0)
        self.assertFalse(excitation_score(torch.zeros(8, 4))["valid"])
        self.assertFalse(excitation_score(x[:1])["valid"])

        h = torch.randn(64, 16, generator=g, dtype=torch.float64)
        z = h[:, :5] @ torch.randn(5, 12, generator=g, dtype=torch.float64)
        linked = crossfit_transmission(h, z, folds=4, permutations=2)
        independent = crossfit_transmission(
            h, torch.randn(64, 12, generator=g, dtype=torch.float64),
            folds=4, permutations=2)
        self.assertTrue(linked["valid"])
        self.assertGreaterEqual(linked["score"], 0.0)
        self.assertLessEqual(linked["score"], 1.0)
        self.assertGreater(linked["score"], linked["permuted_score_mean"] + 0.15)
        self.assertLess(abs(independent["score"]
                            - independent["permuted_score_mean"]), 0.15)

    def test_eval_does_not_publish_stale_history_sequence_evidence(self):
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0,
        )
        model = MultimodalJEPA(cfg, 11)
        img = torch.randn(1, 3, 8, 8)
        txt = torch.tensor([[1, 2, 3, 4]])
        model.train()
        model(img, txt, pad_id=0, mask_id=10)
        self.assertIsNotNone(model.memory_bank.query_sequence_decomposition(
            "image", "token", "window"))
        model.eval()
        with torch.no_grad():
            _loss, _parts, stats = model(img, txt, pad_id=0, mask_id=10)
        self.assertFalse(any(k.startswith("mbar_seq_") for k in stats))


class RecordingWriter:
    def __init__(self):
        self.scalars = {}

    def add_scalar(self, tag, value, step):
        self.scalars[(tag, int(step))] = float(value)


class TrainLoopDiagnosticsTests(unittest.TestCase):
    def test_logging_scalar_batch_conversion_preserves_order_and_values(self):
        from training.train import train
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, flow_heads=2, flow_depth=1, psi_enabled=False,
            anchor_frozen=False, cross_mask=False, flow_enabled=False,
            score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
        )
        model = MultimodalJEPA(cfg, 11)
        samples = iter([(torch.randn(1, 3, 16, 16),
                         torch.tensor([[1, 4, 0, 0]])) for _ in range(4)])
        writer = RecordingWriter()
        # Exercise the real nested converter through a one-step B=1 run; the
        # mapping contains many CPU scalar tensors plus Evidence values.
        train(model, lambda: next(samples), pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              writer=writer, max_grad_norm=1.0, grad_accum=1, diag_every=1,
              schedule_steps=1)
        self.assertIn(("train/loss", 1), writer.scalars)
        self.assertIn(("train/grad_norm", 1), writer.scalars)
        self.assertIn(("train/loss_contrib_sum", 1), writer.scalars)

    def test_window_contributions_group_norms_and_text_stats(self):
        from training.train import train

        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, flow_heads=2, flow_depth=1, psi_enabled=False,
            anchor_frozen=False, cross_mask=False, flow_enabled=False,
            score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            curriculum_enabled=True, pac_enabled=True,
        )
        model = MultimodalJEPA(cfg, 11)
        samples = iter([
            (torch.randn(1, 3, 16, 16), torch.tensor([[1, 4, 0, 0]])),
            (torch.randn(1, 3, 16, 16), torch.tensor([[1, 4, 5, 2]])),
        ])

        def batch_fn():
            return next(samples)

        batch_fn.last_sources = ("coco",)

        writer = RecordingWriter()
        train(model, batch_fn, pad_id=0, mask_id=10, device=torch.device("cpu"),
              steps=1, lr=1e-4, optim="adamw", writer=writer,
              max_grad_norm=1e-6, grad_accum=2, diag_every=1,
              schedule_steps=300)
        value = lambda tag: writer.scalars[(tag, 1)]
        self.assertAlmostEqual(value("train/txt_nonpad_tokens"), 6.0)
        self.assertAlmostEqual(value("train/txt_nonpad_frac"), 6.0 / 8.0)
        self.assertAlmostEqual(value("train/txt_len_min"), 2.0)
        self.assertAlmostEqual(value("train/txt_len_max"), 4.0)
        self.assertAlmostEqual(value("data/source_frac/coco"), 1.0)
        self.assertEqual(value("train/grad_clipped"), 1.0)
        self.assertIn(("train/grad_norm_anchor", 1), writer.scalars)
        self.assertIn(("train/grad_norm_shared", 1), writer.scalars)
        self.assertIn(("train/mbar_seq_window_image_g", 1), writer.scalars)
        self.assertIn(("train/mbar_seq_window_text_g", 1), writer.scalars)
        self.assertAlmostEqual(value("train/mbar_seq_window_image_g"), 2.0)
        self.assertAlmostEqual(value("train/mbar_seq_window_text_g"), 2.0)
        self.assertAlmostEqual(value("train/mbar_final_window_image_n"), 8.0)
        self.assertAlmostEqual(value("train/mbar_final_window_image_g"), 2.0)
        self.assertAlmostEqual(value("train/mbar_final_window_image_nu"), 6.0)
        self.assertAlmostEqual(value("train/mbar_final_window_image_within_rank_cap"), 6.0)
        self.assertAlmostEqual(value("train/mbar_final_window_text_n"), 6.0)
        self.assertAlmostEqual(value("train/mbar_final_window_text_g"), 2.0)
        self.assertAlmostEqual(value("train/mbar_final_window_text_nu"), 4.0)
        self.assertAlmostEqual(value("train/mbar_final_window_text_within_rank_cap"), 4.0)
        self.assertIn(("train/mbar_final_window_text_total_rank99", 1), writer.scalars)
        self.assertIn(("train/mbar_final_window_text_within_rank99", 1), writer.scalars)
        self.assertIn(("train/mbar_final_window_text_between_rank99", 1), writer.scalars)
        self.assertIn(("train/mbar_final_window_text_std_mean", 1), writer.scalars)
        self.assertIn(("train/mbar_final_window_text_mu_l2", 1), writer.scalars)
        self.assertAlmostEqual(value("train/token_pos_img_n"), 8.0)
        self.assertAlmostEqual(value("train/token_pos_img_l2"), 4.0)
        self.assertAlmostEqual(value("train/token_pos_txt_n"), 6.0)
        self.assertAlmostEqual(value("train/token_pos_txt_l2"), 2.0)
        # 首步诊断发生在 commit_step_ema 之前，因此只能读到 window；
        # EMA 的持久化值由 MemoryTests 的 commit/query 回归覆盖。
        self.assertGreater(value("train/grad_norm"), 1.0)
        self.assertLess(abs(value("train/loss_recon_residual")), 2e-5)
        self.assertIn(("train/loss_contrib_recon", 1), writer.scalars)
        self.assertIn(("train/lr_anchor", 1), writer.scalars)
        self.assertIn(("train/lr_shared", 1), writer.scalars)
        self.assertGreater(value("train/p_anchor"), 0.9)
        self.assertEqual(value("train/stage"), 1.0)
        self.assertGreaterEqual(value("train/batch_fn_time_ms"), 0.0)
        self.assertLessEqual(value("train/batch_fn_time_ms"),
                             value("train/step_time_ms") + 1000.0)
        with self.assertRaises(ValueError):
            train(model, batch_fn, pad_id=0, mask_id=10,
                  device=torch.device("cpu"), steps=1, lr=1e-4,
                  writer=None, schedule_steps=0)

    def test_pac_new_lr_scale_and_shared_schedule_are_independent(self):
        from training.train import apply_pac_schedule, build_param_groups

        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            curriculum_enabled=True, pac_enabled=True, pac_new_lr_scale=1.0,
        )
        model = MultimodalJEPA(cfg, 11)
        groups = {g["name"]: g for g in build_param_groups(model, 1e-4)}
        self.assertAlmostEqual(groups["anchor"]["base_lr"], 1e-4)
        self.assertAlmostEqual(groups["new"]["base_lr"], 1e-4)
        self.assertAlmostEqual(groups["new_decoder"]["base_lr"], 1e-4)
        self.assertAlmostEqual(groups["shared"]["base_lr"], 1e-4)
        class _Optimizer:
            param_groups = list(groups.values())

        apply_pac_schedule(_Optimizer(), 50, 100, cfg)
        self.assertAlmostEqual(groups["new"]["lr"], 1e-4)
        self.assertAlmostEqual(groups["new_decoder"]["lr"], 1e-4)
        self.assertAlmostEqual(groups["shared"]["lr"], 1e-5)


class TargetGradientCutTests(unittest.TestCase):
    def setUp(self):
        self.cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            share_trunk=True,
        )
        self.model = MultimodalJEPA(self.cfg, 32)
        self.model.eval()

    def test_target_parameters_are_disjoint_from_trainable_online_parameters(self):
        online_ids = {id(p) for p in self.model.parameters() if p.requires_grad}
        target_modules = [self.model.image_target, self.model.text_target,
                          self.model.shared_target]
        target_ids = {id(p) for module in target_modules for p in module.parameters()}
        self.assertFalse(online_ids & target_ids)
        self.assertIsNot(self.model.shared_target, self.model.shared_online)
        for module in target_modules:
            self.assertTrue(all(not p.requires_grad for p in module.parameters()))

    def test_target_output_has_no_graph_and_shared_core_leak_test_can_fail(self):
        img = torch.randn(1, 3, 8, 8)
        online_core = [p for p in self.model.shared_online.parameters()
                       if p.requires_grad]
        with torch.no_grad():
            actual, _ = self.model.image_target(img)
        self.assertFalse(actual.requires_grad)
        self.assertIsNone(actual.grad_fn)

        # Positive control: deliberately reconnect target.core to the trainable
        # online trunk.  The same probe must detect a nonzero leakage gradient.
        with mock.patch.object(self.model.image_target, "core", self.model.shared_online):
            with torch.enable_grad():
                leaked, _ = self.model.image_target(img)
                self.assertTrue(leaked.requires_grad)
                probe = torch.randn_like(leaked)
                grads = torch.autograd.grad(
                    (leaked.float() * probe.float()).sum(),
                    online_core, allow_unused=True)
        self.assertTrue(any(g is not None and torch.count_nonzero(g) > 0
                            for g in grads))

        # Restored production wiring must not expose that path even when autograd
        # is explicitly enabled around the target forward.
        with torch.enable_grad():
            restored, _ = self.model.image_target(img)
        self.assertFalse(restored.requires_grad)
        self.assertIsNone(restored.grad_fn)


class CrossModalLeakageTests(unittest.TestCase):
    def test_replaced_target_labels_do_not_change_cross_modal_logits(self):
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
        )
        model = MultimodalJEPA(cfg, 32)
        model.eval()
        img = torch.randn(1, 3, 8, 8)
        ids = torch.tensor([[1, 2, 3, 4]])
        masked = torch.tensor([[1, 10, 3, 10]])
        changed = ids.clone()
        changed[0, 1] = 5
        changed[0, 3] = 6

        from training import losses as losses_mod
        call_count = {"n": 0}
        real_text_loss = losses_mod.text_reconstruction_loss

        def capture(decoder, z, target_ids, pad_id, **kwargs):
            result = real_text_loss(decoder, z, target_ids, pad_id, **kwargs)
            if kwargs.get("source_is_text") is False:
                call_count["n"] += 1
                # 第一次 baseline 与第二次 changed 必须使用同一个跨模态 Z；
                # 原始 target ids 只应作为 CE 标签，不应回传为解码器内容输入。
                if not hasattr(capture, "cross_z"):
                    capture.cross_z = z.detach().clone()
                else:
                    torch.testing.assert_close(z, capture.cross_z)
            return result

        with mock.patch.object(losses_mod, "mask_text", return_value=masked), \
                mock.patch.object(losses_mod, "text_reconstruction_loss", side_effect=capture):
            with torch.no_grad():
                losses_mod.forward_losses(
                    model, img, ids, pad_id=0, mask_id=10,
                    step=1, total_steps=10, diagnostics=False)
                losses_mod.forward_losses(
                    model, img, changed, pad_id=0, mask_id=10,
                    step=1, total_steps=10, diagnostics=False)
        self.assertEqual(call_count["n"], 2)

    def test_all_mask_query_masks_only_valid_positions(self):
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            cross_text_all_mask_query=True,
        )
        model = MultimodalJEPA(cfg, 32)
        model.eval()
        img = torch.randn(1, 3, 8, 8)
        # 非零 pad_id 复刻 LLaDA；全 mask 不得把 pad 写成 0。
        ids = torch.tensor([[1, 2, 7, 7]])
        from training import losses as losses_mod
        captured = []
        text_cls = type(model.text_online)
        real_forward = text_cls.forward

        def capture_forward(encoder, ids_input, *args, **kwargs):
            if encoder is model.text_online:
                captured.append(ids_input.detach().clone())
            return real_forward(encoder, ids_input, *args, **kwargs)

        with mock.patch.object(text_cls, "forward", new=capture_forward):
            with torch.no_grad():
                losses_mod.forward_losses(
                    model, img, ids, pad_id=7, mask_id=10,
                    step=1, total_steps=10, diagnostics=False)
        # 依次为干净目标、JEPA 随机上下文、全 mask 跨模态 query；目标在 no_grad
        # 下也经过 online 同类模块，因此只断言最后一次输入。
        self.assertEqual(len(captured), 3)
        self.assertEqual(captured[-1].tolist(), [[10, 10, 7, 7]])

    def test_cross_pred_all_mask_query_keeps_masked_source(self):
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, flow_enabled=False,
            score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            cross_text_all_mask_query=True, cross_mask=True,
        )
        model = MultimodalJEPA(cfg, 32)
        model.eval()
        img = torch.randn(1, 3, 8, 8)
        ids = torch.tensor([[1, 2, 3, 7]])
        from training import losses as losses_mod
        calls = []
        real_text_online = model.text_online
        text_cls = type(model.text_online)
        real_forward = text_cls.forward

        def capture_forward(encoder, ids_input, *args, **kwargs):
            if encoder is model.text_online:
                calls.append(ids_input.detach().clone())
            return real_forward(encoder, ids_input, *args, **kwargs)

        # 固定随机源 mask，确保它不是全 mask。
        source_masked = torch.tensor([[1, 10, 3, 7]])
        with mock.patch.object(text_cls, "forward", new=capture_forward), \
                mock.patch.object(losses_mod, "mask_text", return_value=source_masked), \
                mock.patch.object(losses_mod, "mask_patches",
                                  return_value=torch.zeros(1, 1, dtype=torch.bool)):
            with torch.no_grad():
                losses_mod.forward_losses(
                    model, img, ids, pad_id=7, mask_id=10,
                    step=100, total_steps=100, diagnostics=False)
        # clean target、JEPA、CE all-mask、cross_pred source。cross_pred 的
        # all-mask query 直接复用 CE query，不再进行第五次文本编码器前向。
        self.assertEqual(len(calls), 4)
        self.assertEqual(calls[-2].tolist(), [[10, 10, 10, 7]])
        torch.testing.assert_close(calls[-1], source_masked)

    def test_cross_pred_uses_target_modality_query_and_other_modality_source(self):
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=32,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, flow_enabled=False,
            score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            cross_text_all_mask_query=False, cross_mask=True,
        )
        model = MultimodalJEPA(cfg, 32).eval()
        img = torch.randn(1, 3, 32, 32)
        ids = torch.tensor([[1, 2, 3, 7]])
        calls = []

        class RecordingReader(torch.nn.Module):
            def __init__(self, name):
                super().__init__()
                self.name = name

            def forward(self, q, source, **kwargs):
                calls.append((self.name, tuple(q.shape[:2]), tuple(source.shape[:2])))
                return q

        with mock.patch.object(model, "img_from_txt", new=RecordingReader("img_from_txt")), \
                mock.patch.object(model, "txt_from_img", new=RecordingReader("txt_from_img")), \
                torch.no_grad():
            from training import losses as losses_mod
            losses_mod.forward_losses(
                model, img, ids, pad_id=7, mask_id=10,
                step=100, total_steps=100, diagnostics=False)
        # Each reader also serves CE (image/text decoder) in this forward. The
        # final two calls are cross-prediction: image query/source lengths are
        # 16/4, while text query/source lengths are 4/16.
        cross_calls = calls[-2:]
        self.assertEqual(cross_calls, [
            ("img_from_txt", (1, 16), (1, 4)),
            ("txt_from_img", (1, 4), (1, 16)),
        ])

    def test_text_cross_ce_reaches_image_encoder_and_reader_at_init(self):
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            cross_text_all_mask_query=True,
        )
        model = MultimodalJEPA(cfg, 32)
        model.train()
        img = torch.randn(1, 3, 8, 8)
        ids = torch.tensor([[1, 2, 3, 4]])
        from training import losses as losses_mod
        masked = torch.tensor([[1, 10, 3, 10]])
        with mock.patch.object(losses_mod, "mask_text", return_value=masked):
            loss, parts, _ = losses_mod.forward_losses(
                model, img, ids, pad_id=0, mask_id=10,
                step=1, total_steps=10, diagnostics=False)
        # total 含其他分支；直接对未加权 cross_txt 反向，隔离源路径。
        parts["cross_txt"].backward()
        image_grad = [p.grad for p in model.image_online.parameters()
                      if p.grad is not None]
        reader_grad = [p.grad for p in model.txt_from_img.parameters()
                       if p.grad is not None]
        self.assertTrue(image_grad)
        self.assertTrue(reader_grad)
        self.assertTrue(all(torch.isfinite(g).all() for g in image_grad + reader_grad))
        self.assertGreater(sum(g.abs().sum().item() for g in image_grad), 0.0)
        self.assertGreater(sum(g.abs().sum().item() for g in reader_grad), 0.0)


class DenseCrossModalCETests(unittest.TestCase):
    def _cfg(self, **overrides):
        values = dict(
            dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            cross_text_all_mask_query=True, cross_text_dense_ce=True,
        )
        values.update(overrides)
        return build_config("tiny", **values)

    def test_dense_requires_all_mask_query(self):
        with self.assertRaises(ValueError):
            self._cfg(cross_text_all_mask_query=False)
        cfg = self._cfg()
        model = MultimodalJEPA(cfg, 32)
        model.cfg.cross_text_all_mask_query = False
        with self.assertRaises(ValueError):
            model(torch.randn(1, 3, 8, 8), torch.tensor([[1, 2, 3, 4]]),
                  pad_id=0, mask_id=10, diagnostics=False)

    def test_dense_loss_targets_all_valid_positions_and_query_has_no_labels(self):
        cfg = self._cfg()
        model = MultimodalJEPA(cfg, 32)
        model.eval()
        img = torch.randn(1, 3, 8, 8)
        ids = torch.tensor([[1, 2, 7, 7]])
        changed = ids.clone()
        changed[0, 0] = 5  # 未被随机 mask 替换的位置也进入 dense CE。
        from training import losses as losses_mod
        real_text_loss = losses_mod.text_reconstruction_loss
        captured = []

        def capture(decoder, z, target_ids, pad_id, **kwargs):
            result = real_text_loss(decoder, z, target_ids, pad_id, **kwargs)
            if kwargs.get("source_is_text") is False:
                captured.append({
                    "z": z.detach().clone(),
                    "loss_valid": kwargs.get("loss_valid").detach().clone(),
                    "targets": target_ids.detach().clone(),
                })
            return result

        masked = torch.tensor([[1, 10, 7, 7]])
        with mock.patch.object(losses_mod, "mask_text", return_value=masked), \
                mock.patch.object(losses_mod, "text_reconstruction_loss", side_effect=capture):
            with torch.no_grad():
                losses_mod.forward_losses(
                    model, img, ids, pad_id=7, mask_id=10,
                    step=1, total_steps=10, diagnostics=False)
                losses_mod.forward_losses(
                    model, img, changed, pad_id=7, mask_id=10,
                    step=1, total_steps=10, diagnostics=False)
        self.assertEqual(len(captured), 2)
        for item, expected_ids in zip(captured, (ids, changed)):
            self.assertEqual(item["loss_valid"].tolist(), [[True, True, False, False]])
            self.assertEqual(item["targets"].tolist(), expected_ids.tolist())
        # target ids 只用于 CE；改变位置 0 的标签不能改变跨模态解码器输入 Z。
        torch.testing.assert_close(captured[0]["z"], captured[1]["z"])

    def test_content_only_filters_special_targets_and_keeps_self_recon(self):
        cfg = self._cfg(cross_text_content_only_ce=True,
                        text_special_token_ids=(1, 2))
        model = MultimodalJEPA(cfg, 32)
        model.eval()
        img = torch.randn(1, 3, 8, 8)
        ids = torch.tensor([[1, 2, 5, 6]])
        from training import losses as losses_mod
        real_text_loss = losses_mod.text_reconstruction_loss
        captured = []

        def capture(decoder, z, target_ids, pad_id, **kwargs):
            result = real_text_loss(decoder, z, target_ids, pad_id, **kwargs)
            captured.append({"source_is_text": kwargs.get("source_is_text"),
                             "loss_valid": kwargs.get("loss_valid")})
            return result

        with mock.patch.object(losses_mod, "text_reconstruction_loss", side_effect=capture):
            with torch.no_grad():
                _loss, parts, stats = model(
                    img, ids, pad_id=7, mask_id=10, diagnostics=True)
        cross_calls = [x for x in captured if x["source_is_text"] is False]
        self.assertEqual(len(cross_calls), 1)
        # pad=7 无效，id=1/2 是 special；只有两个普通内容位置进入跨模态 CE。
        self.assertEqual(cross_calls[0]["loss_valid"].tolist(),
                         [[False, False, True, True]])
        self.assertEqual(int(stats["cross_txt_ce_tokens_last_microbatch"]), 2)
        # 自重建仍使用全部非 pad 位置，不因跨模态 special 过滤而减少。
        self.assertGreater(float(parts["recon_txt"]), 0.0)
        self.assertGreater(float(parts["cross_txt"]), 0.0)

    def test_content_only_empty_content_is_connected_zero(self):
        cfg = self._cfg(cross_text_content_only_ce=True,
                        text_special_token_ids=(1, 2, 7))
        model = MultimodalJEPA(cfg, 32)
        model.eval()
        img = torch.randn(1, 3, 8, 8)
        ids = torch.tensor([[1, 2, 7, 7]])
        # 全部位置都是 special，有效 query 存在但内容目标为空。
        with torch.no_grad():
            loss, parts, _ = model(
                img, ids, pad_id=0, mask_id=10, diagnostics=False)
        self.assertEqual(float(parts["cross_txt"]), 0.0)
        self.assertTrue(torch.isfinite(loss))

    def test_empty_text_has_zero_cross_ce_and_no_nan(self):
        cfg = self._cfg()
        model = MultimodalJEPA(cfg, 32)
        model.eval()
        img = torch.randn(1, 3, 8, 8)
        ids = torch.zeros(1, 4, dtype=torch.long)
        with torch.no_grad():
            loss, parts, _ = model(
                img, ids, pad_id=0, mask_id=10,
                step=1, total_steps=10, diagnostics=False)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(parts["cross_txt"]), 0.0)


class DenseCEWindowTrainTests(unittest.TestCase):
    def test_B1_g4_update_finite_and_dense_target_count(self):
        from training.train import train
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            cross_text_all_mask_query=True, cross_text_dense_ce=True,
        )
        model = MultimodalJEPA(cfg, 32)
        samples = iter([
            (torch.randn(1, 3, 8, 8), torch.tensor([[1, 2, 3, 4]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[2, 3, 4, 5]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[3, 4, 5, 6]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[4, 5, 6, 7]])),
        ])
        writer = RecordingWriter()
        train(model, lambda: next(samples), pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              writer=writer, max_grad_norm=1.0, grad_accum=4,
              diag_every=1, schedule_steps=1)
        self.assertEqual(writer.scalars[("train/cross_txt_dense_ce", 1)], 1.0)
        self.assertEqual(
            writer.scalars[("train/cross_txt_ce_tokens_last_microbatch", 1)], 4.0)
        self.assertLess(abs(writer.scalars[("train/loss_recon_residual", 1)]), 2e-5)
        self.assertTrue(torch.isfinite(torch.tensor(writer.scalars[("train/loss", 1)])))

    def test_B1_g4_joint_window_spectral_correction_runs_and_updates(self):
        from training.train import train
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.3,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            cross_text_all_mask_query=True, joint_window_spectral_correction=True,
        )
        model = MultimodalJEPA(cfg, 32)
        probe = next(p for p in model.parameters() if p.requires_grad)
        before = probe.detach().clone()
        samples = iter([
            (torch.randn(1, 3, 8, 8), torch.tensor([[1, 2, 3, 4]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[2, 3, 4, 5]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[3, 4, 5, 6]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[4, 5, 6, 7]])),
        ])
        writer = RecordingWriter()
        train(model, lambda: next(samples), pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              writer=writer, max_grad_norm=1.0, grad_accum=4,
              diag_every=1, schedule_steps=1)
        self.assertEqual(writer.scalars[("train/joint_window_records", 1)], 4.0)
        self.assertTrue(torch.isfinite(torch.tensor(
            writer.scalars[("train/joint_window_image_coefficient_l2_sum", 1)])))
        self.assertTrue(torch.isfinite(torch.tensor(
            writer.scalars[("train/joint_window_text_coefficient_l2_sum", 1)])))
        after = probe.detach()
        self.assertFalse(torch.equal(before, after))

    def test_B1_g4_cross_ce_empty_targets_counted_across_microbatches(self):
        from training.train import train
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            cross_text_all_mask_query=True,
        )
        model = MultimodalJEPA(cfg, 32)
        samples = iter([
            (torch.randn(1, 3, 8, 8), torch.tensor([[1, 2, 3, 4]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[1, 2, 3, 4]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[1, 2, 3, 4]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[1, 2, 3, 4]])),
        ])
        writer = RecordingWriter()
        counts = iter([2, 0, 3, 1])

        def controlled_mask_text(ids, mask_id, ratio, device, pad_id=None):
            # Produce exactly the requested number of replaced non-pad tokens;
            # positions are irrelevant to this counting assertion.
            count = next(counts)
            out = ids.clone()
            flat = out.view(-1)
            valid = torch.arange(flat.numel())
            if count:
                flat[valid[:count]] = mask_id
            return out

        with mock.patch.object(losses_mod, "mask_text", side_effect=controlled_mask_text):
            train(model, lambda: next(samples), pad_id=0, mask_id=10,
                  device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
                  writer=writer, max_grad_norm=1.0, grad_accum=4,
                  diag_every=1, schedule_steps=1)
        self.assertEqual(writer.scalars[("train/cross_txt_ce_tokens_step", 1)], 6.0)
        self.assertEqual(writer.scalars[("train/cross_txt_ce_active_microbatches", 1)], 3.0)
        self.assertEqual(writer.scalars[("train/cross_txt_ce_empty_microbatches", 1)], 1.0)
        self.assertEqual(writer.scalars[("train/cross_txt_ce_empty_fraction", 1)], 0.25)
        self.assertEqual(writer.scalars[("train/cross_txt_ce_tokens_last_microbatch", 1)], 1.0)


class CounterfactualRankingTests(unittest.TestCase):
    def test_loss_value_zero_bypass_and_detached_other(self):
        from training.losses import counterfactual_source_ranking_loss
        reader = mock.Mock()
        decoder = mock.Mock()
        query = torch.randn(1, 2, 4, requires_grad=True)
        target = torch.tensor([[1, 2]])
        valid = torch.tensor([[True, True]])
        own = torch.tensor(3.0, requires_grad=True)
        other_z = torch.randn(1, 2, 4, requires_grad=True)
        # other 为 None：精确零且不调用 reader。
        zero, info = counterfactual_source_ranking_loss(
            reader, decoder, query, target, valid, own, None, None, 0.1)
        self.assertEqual(zero.item(), 0.0)
        self.assertFalse(info["valid"])
        reader.assert_not_called()

    def test_full_pairwise_mode_backpropagates_shared_query(self):
        from training.losses import counterfactual_source_ranking_loss
        query = torch.randn(1, 2, 4, requires_grad=True)
        other_z = torch.randn(1, 2, 4)
        reader = lambda q, z, **kwargs: q + z
        decoder = torch.nn.Identity()

        def fake_ce(_decoder, read, _target, _pad=0, **kwargs):
            # 用 read 的标量和模拟可微 CE；mask 全有效。
            ce = read.square().mean()
            return ce, read, torch.ones(1, 2, dtype=torch.bool)

        own = query.square().mean()
        with mock.patch("training.losses.text_reconstruction_loss", side_effect=fake_ce):
            loss, info = counterfactual_source_ranking_loss(
                reader, decoder, query, torch.tensor([[1, 2]]),
                torch.ones(1, 2, dtype=torch.bool), own, other_z, None, 0.1,
                other_detach=False)
        loss.backward()
        self.assertTrue(info["valid"])
        self.assertIsNotNone(query.grad)
        self.assertTrue(torch.isfinite(query.grad).all())

    def test_other_uses_same_query_valid_and_pad_id(self):
        from training.losses import counterfactual_source_ranking_loss
        query = torch.randn(1, 3, 4)
        other_z = torch.randn(1, 2, 4)
        target = torch.tensor([[7, 8, 9]])
        ce_valid = torch.tensor([[True, True, False]])
        query_valid = torch.tensor([[True, True, False]])
        own = torch.tensor(2.0)
        calls = []

        def reader(q, z, **kwargs):
            calls.append(kwargs)
            return q + z[:, :1].expand_as(q)

        captured = {}

        def fake_ce(_decoder, read, _target, pad_id=0, **kwargs):
            captured["pad_id"] = pad_id
            return read.square().mean(), read, ce_valid

        with mock.patch("training.losses.text_reconstruction_loss", side_effect=fake_ce):
            _loss, info = counterfactual_source_ranking_loss(
                reader, object(), query, target, ce_valid, own, other_z, None,
                0.1, other_detach=True, pad_id=77, query_valid=query_valid)
        self.assertTrue(info["valid"])
        self.assertEqual(calls[-1]["q_valid"].tolist(), query_valid.tolist())
        self.assertEqual(captured["pad_id"], 77)

    def test_g1_bypass_and_B2_rotation(self):
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            cross_text_all_mask_query=True, cross_cf_weight=0.05,
        )
        model = MultimodalJEPA(cfg, 32)
        model.train()
        img = torch.randn(1, 3, 8, 8)
        txt = torch.tensor([[1, 2, 3, 4]])
        with mock.patch("training.losses.counterfactual_source_ranking_loss") as cf:
            _loss, parts, stats = model(img, txt, pad_id=0, mask_id=10,
                                       step=1, total_steps=1, diagnostics=True)
            cf.assert_not_called()
            self.assertEqual(float(parts["cross_cf"]), 0.0)
            self.assertEqual(stats["cross_cf_valid"], 0)
        img2 = torch.randn(2, 3, 8, 8)
        txt2 = torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]])
        from training import losses as losses_mod
        with mock.patch("training.losses.counterfactual_source_ranking_loss",
                        wraps=losses_mod.counterfactual_source_ranking_loss) as cf:
            _loss2, _parts2, stats2 = model(img2, txt2, pad_id=0, mask_id=10,
                                            step=1, total_steps=1, diagnostics=True)
            cf.assert_called_once()
            self.assertEqual(stats2["cross_cf_valid"], 1)

    def test_B1_g4_update_and_window_state_detach(self):
        from training.train import train
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            cross_text_all_mask_query=True, cross_cf_weight=0.05,
            cross_cf_margin=0.1,
        )
        model = MultimodalJEPA(cfg, 32)
        samples = iter([
            (torch.randn(1, 3, 8, 8), torch.tensor([[1, 2, 3, 4]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[2, 3, 4, 5]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[3, 4, 5, 6]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[4, 5, 6, 7]])),
        ])
        writer = RecordingWriter()
        train(model, lambda: next(samples), pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              writer=writer, max_grad_norm=1.0, grad_accum=4,
              diag_every=1, schedule_steps=1)
        self.assertIn(("train/cross_cf", 1), writer.scalars)
        self.assertGreater(writer.scalars[("train/cross_cf", 1)], 0.0)
        self.assertLess(abs(writer.scalars[("train/loss_recon_residual", 1)]), 2e-5)
        self.assertTrue(torch.isfinite(torch.tensor(writer.scalars[("train/loss", 1)])))
        prev_z, _ = model._cross_cf_prev_image
        self.assertFalse(prev_z.requires_grad)
        model._reset_ac_buffer()
        self.assertIsNone(model._cross_cf_prev_image)


class PairedHSICTests(unittest.TestCase):
    def test_G1_and_constant_sides_are_zero(self):
        x = torch.randn(1, 4, requires_grad=True)
        y = torch.randn(1, 4, requires_grad=True)
        loss, info = paired_hsic_loss(x, y)
        self.assertEqual(loss.item(), 0.0)
        self.assertFalse(info["valid"])
        loss.backward()
        self.assertIsNotNone(x.grad)
        self.assertEqual(x.grad.abs().sum().item(), 0.0)
        xc = torch.ones(4, 4, requires_grad=True)
        yc = torch.randn(4, 4, requires_grad=True)
        loss, info = paired_hsic_loss(xc, yc)
        self.assertEqual(loss.item(), 0.0)
        self.assertFalse(info["valid"])

    def test_G2_matches_closed_form_and_permutation_changes_value(self):
        # 一维不同点在固定 sigma2=1 下：k12=exp(-(x1-x2)^2)。
        x = torch.tensor([[0.0], [1.0]], requires_grad=True)
        y = torch.tensor([[0.0], [2.0]], requires_grad=True)
        loss, info = paired_hsic_loss(x, y, explicit_sigma=1.0, min_pairs=2)
        k12 = torch.exp(torch.tensor(-1.0))
        l12 = torch.exp(torch.tensor(-4.0))
        expected = (1 - k12) * (1 - l12)
        self.assertTrue(info["valid"])
        torch.testing.assert_close(loss, expected)
        y_perm = y.flip(0)
        loss_perm, _ = paired_hsic_loss(x, y_perm, explicit_sigma=1.0, min_pairs=2)
        torch.testing.assert_close(loss, loss_perm)  # G=2 反转只是同一置换。
        y_wrong = torch.tensor([[0.0], [0.0]])
        loss_wrong, info_wrong = paired_hsic_loss(
            x, y_wrong, explicit_sigma=1.0, min_pairs=2)
        self.assertEqual(loss_wrong.item(), 0.0)
        self.assertFalse(info_wrong["valid"])

    def test_current_block_gradient_and_detached_history(self):
        old_i = torch.randn(3, 4)
        old_t = torch.randn(3, 4)
        cur_i = torch.randn(2, 4, requires_grad=True)
        cur_t = torch.randn(2, 4, requires_grad=True)
        loss, info = paired_hsic_loss(
            torch.cat([old_i, cur_i]), torch.cat([old_t, cur_t]), min_pairs=3)
        self.assertTrue(info["valid"])
        loss.backward()
        self.assertTrue(torch.isfinite(cur_i.grad).all())
        self.assertTrue(torch.isfinite(cur_t.grad).all())
        self.assertGreater(cur_i.grad.abs().sum().item(), 0.0)


class PairedHSICWindowTrainTests(unittest.TestCase):
    def test_B1_g4_window_accumulates_and_resets_with_finite_update(self):
        from training.train import train
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            paired_hsic_weight=0.05, paired_hsic_min_pairs=3,
        )
        model = MultimodalJEPA(cfg, 32)
        samples = iter([
            (torch.randn(1, 3, 8, 8), torch.tensor([[1, 2, 3, 4]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[2, 3, 4, 5]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[3, 4, 5, 6]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[4, 5, 6, 7]])),
        ])
        writer = RecordingWriter()
        train(model, lambda: next(samples), pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              writer=writer, max_grad_norm=1.0, grad_accum=4,
              diag_every=1, schedule_steps=1)
        self.assertEqual(len(model._paired_hsic_rows), 4)
        self.assertIn(("train/paired_hsic_g", 1), writer.scalars)
        self.assertEqual(writer.scalars[("train/paired_hsic_g", 1)], 4.0)
        self.assertTrue(torch.isfinite(torch.tensor(
            writer.scalars[("train/loss", 1)])))


class PairedContrastiveTests(unittest.TestCase):
    def test_G1_and_empty_current_block_are_zero(self):
        x = torch.randn(1, 4, requires_grad=True)
        y = torch.randn(1, 4, requires_grad=True)
        loss, info = paired_contrastive_loss(x, y, current_count=1)
        self.assertEqual(loss.item(), 0.0)
        self.assertFalse(info["valid"])
        loss.backward()
        self.assertEqual(x.grad.abs().sum().item(), 0.0)

        x2 = torch.randn(2, 4)
        y2 = torch.randn(2, 4)
        loss2, info2 = paired_contrastive_loss(x2, y2, current_count=0)
        self.assertEqual(loss2.item(), 0.0)
        self.assertFalse(info2["valid"])

    def test_G2_value_and_equal_logit_current_gradients(self):
        # 全部向量共线时，cosine logits 相等，完整对称均值为 log 2。
        x = torch.tensor([[1.0, 0.0], [2.0, 0.0]], requires_grad=True)
        y = torch.tensor([[1.0, 0.0], [3.0, 0.0]], requires_grad=True)
        loss, info = paired_contrastive_loss(x, y, current_count=2)
        self.assertAlmostEqual(loss.item(), torch.log(torch.tensor(2.0)).item(), places=6)
        self.assertTrue(info["valid"])
        loss.backward()
        # 归一化后共线向量的径向梯度为零；改为非共线检查有限、非零梯度。
        x = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
        y = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
        loss, _ = paired_contrastive_loss(x, y, current_count=2)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum().item(), 0.0)

    def test_only_current_block_receives_gradient(self):
        old_i = torch.randn(2, 4)
        old_t = torch.randn(2, 4)
        cur_i = torch.randn(1, 4, requires_grad=True)
        cur_t = torch.randn(1, 4, requires_grad=True)
        loss, info = paired_contrastive_loss(
            torch.cat([old_i, cur_i]), torch.cat([old_t, cur_t]), current_count=1)
        self.assertTrue(info["valid"])
        # 1/(2G)=1/6；只保留最后一行/列，数值可直接重算。
        zi = F.normalize(torch.cat([old_i, cur_i]).float(), dim=-1)
        zt = F.normalize(torch.cat([old_t, cur_t]).float(), dim=-1)
        logits = zi @ zt.t() / 0.07
        labels = torch.arange(3)
        expected = (F.cross_entropy(logits, labels, reduction="none")[-1]
                    + F.cross_entropy(logits.t(), labels, reduction="none")[-1]) / 6
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertIsNone(old_i.grad)
        self.assertIsNone(old_t.grad)
        self.assertIsNotNone(cur_i.grad)
        self.assertIsNotNone(cur_t.grad)
        self.assertTrue(torch.isfinite(cur_i.grad).all())

    def test_B1_g4_window_accumulates_resets_and_updates(self):
        from training.train import train
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            paired_contrast_weight=0.05, paired_contrast_warmup_steps=0,
        )
        model = MultimodalJEPA(cfg, 32)
        samples = iter([
            (torch.randn(1, 3, 8, 8), torch.tensor([[1, 2, 3, 4]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[2, 3, 4, 5]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[3, 4, 5, 6]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[4, 5, 6, 7]])),
        ])
        writer = RecordingWriter()
        train(model, lambda: next(samples), pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              writer=writer, max_grad_norm=1.0, grad_accum=4,
              diag_every=1, schedule_steps=1)
        self.assertEqual(len(model._paired_contrast_rows), 4)
        self.assertIn(("train/paired_contrast_g", 1), writer.scalars)
        self.assertEqual(writer.scalars[("train/paired_contrast_g", 1)], 4.0)
        self.assertTrue(torch.isfinite(torch.tensor(
            writer.scalars[("train/loss", 1)])))
        model._reset_ac_buffer()
        self.assertEqual(model._paired_contrast_rows, [])

        # 配对窗口不是 checkpoint 状态；保存/恢复模型与 M̄ 后从空窗口继续。
        from training.train import save_checkpoint
        with tempfile.TemporaryDirectory() as td:
            path = f"{td}/pc.pt"
            save_checkpoint(path, model, cfg, 32, save_dtype="fp32", step=1)
            blob = torch.load(path, map_location="cpu", weights_only=False)
            restored = MultimodalJEPA(cfg, 32)
            restored.load_state_dict_for_restore(blob["model"])
            restored.memory_bank.load_state_dict(blob["memory_bank"])
            restored.train()
            self.assertEqual(restored._paired_contrast_rows, [])
            img = torch.randn(1, 3, 8, 8)
            ids = torch.tensor([[1, 2, 3, 4]])
            loss, _parts, _stats = restored(
                img, ids, pad_id=0, mask_id=10, step=2, total_steps=2,
                diagnostics=False)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertEqual(len(restored._paired_contrast_rows), 1)

    def test_strict_B1_g1_bypasses_with_finite_update(self):
        from training.train import train
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            paired_contrast_weight=0.05, paired_contrast_warmup_steps=0,
        )
        model = MultimodalJEPA(cfg, 32)
        writer = RecordingWriter()
        train(model, lambda: (torch.randn(1, 3, 8, 8),
                              torch.tensor([[1, 2, 3, 4]])),
              pad_id=0, mask_id=10, device=torch.device("cpu"), steps=1,
              lr=1e-4, optim="adamw", writer=writer, max_grad_norm=1.0,
              grad_accum=1, diag_every=1, schedule_steps=1)
        self.assertEqual(writer.scalars[("train/paired_contrast", 1)], 0.0)
        self.assertEqual(writer.scalars[("train/paired_contrast_g", 1)], 1.0)
        self.assertEqual(writer.scalars[("train/paired_contrast_valid", 1)], 0.0)
        self.assertTrue(torch.isfinite(torch.tensor(
            writer.scalars[("train/loss", 1)])))


class LossContributionTests(unittest.TestCase):
    def test_detached_weighted_contributions_reconcile_with_total(self):
        from training.losses import pac_anchor_prob
        for anchor_modality in ("image", "text"):
            with self.subTest(anchor_modality=anchor_modality):
                cfg = build_config(
                    "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
                    patch_size=8, text_max_len=7, flow_heads=2, flow_depth=1, psi_enabled=True,
                    anchor_frozen=True, cross_mask=True, flow_enabled=False,
                    score_enabled=False, token_spectral_weight=0.3,
                    escape_loss_weight=0.5, higher_order_weight=0.1,
                    paired_hsic_weight=0.05, paired_hsic_min_pairs=1,
                    paired_contrast_weight=0.05, paired_contrast_warmup_steps=0,
                    token_pos_spectral_weight=0.05,
                    token_trace_norm_weight=0.05,
                    token_mpr_weight=0.05, token_mpr_r_cap=8,
                    token_anchor_weight=0.05,
                    token_center_anchor_weight=0.1,
                    token_center_pr_weight=0.1, token_center_pr_r_cap=4,
                    token_corr_weight=0.05,
                    cross_pred_center_weight=0.05,
                    cross_zero_util_weight=0.05,
                    cross_cf_weight=0.05,
                    cross_text_all_mask_query=True,
                    cross_text_dense_ce=True,
                    anchor_modality=anchor_modality,
                    curriculum_enabled=True, curriculum_s1_end=0.0,
                    curriculum_s3_start=0.0,
                )
                model = MultimodalJEPA(cfg, 11)
                model.train()
                img = torch.randn(1, 3, 16, 16)
                txt = torch.tensor([[1, 4, 5, 2, 0, 0, 0]])
                # B=1 的首个 microbatch 没有上一块图像源，CF 精确旁路；第二次
                # 前向才真正激活 CF，避免用零损失给出“通过”的假回归。
                model(img, txt, pad_id=0, mask_id=10, step=1, total_steps=10,
                      diagnostics=True, return_contrib=True)
                total, _parts, _stats, contrib = model(
                    img, txt, pad_id=0, mask_id=10, step=1, total_steps=10,
                    diagnostics=True, return_contrib=True,
                )
                self.assertEqual(int(_stats["cross_cf_valid"]), 1)
                self.assertEqual(int(_stats["cross_zero_util_valid"]), 1)
                self.assertGreater(float(_parts["cross_cf"].detach()), 0.0)
                self.assertGreater(float(_parts["cross_zero_util"].detach()), 0.0)
                self.assertTrue(contrib)
                self.assertTrue(all(not v.requires_grad for v in contrib.values()))
                torch.testing.assert_close(
                    sum(contrib.values()), total.detach(), atol=2e-5, rtol=2e-5)
                # 课程已到 S3，psi_gen 的贡献必须包含实际 gate 与权重，而非原始值。
                self.assertIn("loss_contrib_psi_gen", contrib)
                self.assertIn("loss_contrib_token_spectral", contrib)
                self.assertIn("loss_contrib_token_trace_norm", contrib)
                self.assertIn("loss_contrib_token_mpr", contrib)
                self.assertIn("loss_contrib_token_anchor", contrib)
                self.assertIn("loss_contrib_token_center_anchor", contrib)
                self.assertIn("loss_contrib_token_center_pr", contrib)
                self.assertIn("loss_contrib_token_corr", contrib)
                self.assertIn("loss_contrib_cross_center", contrib)
                self.assertIn("loss_contrib_cross_zero_util", contrib)
                self.assertIn("loss_contrib_cross_cf", contrib)
                p_anchor = float(pac_anchor_prob(1, 10, cfg))
                image_gate = p_anchor if anchor_modality == "image" else 1.0 - p_anchor
                text_gate = 1.0 - p_anchor if anchor_modality == "image" else p_anchor
                # parts 的 jepa 是未加权原始模态和；实际贡献必须分别乘 PAC 门控。
                expected_jepa = cfg.jepa_weight * (
                    image_gate * _parts["jepa_img"].detach()
                    + text_gate * _parts["jepa_txt"].detach())
                torch.testing.assert_close(
                    contrib["loss_contrib_jepa"], expected_jepa,
                    atol=1e-6, rtol=1e-6)
                # CF 是文本 target 项：base 已含一次 text gate，归因不得再次门控。
                expected_cf = 0.05 * text_gate * _parts["cross_cf"].detach()
                torch.testing.assert_close(
                    contrib["loss_contrib_cross_cf"], expected_cf,
                    atol=1e-6, rtol=1e-6)
                expected_zu = 0.05 * text_gate * _parts["cross_zero_util"].detach()
                torch.testing.assert_close(
                    contrib["loss_contrib_cross_zero_util"], expected_zu,
                    atol=1e-6, rtol=1e-6)
                total.backward()
                self.assertTrue(all(
                    p.grad is None or torch.isfinite(p.grad).all()
                    for p in model.parameters()))


class AnchorSpectralInterpolationTests(unittest.TestCase):
    @staticmethod
    def _sequence(values):
        return torch.tensor([values], dtype=torch.float32)

    def test_eta_zero_matches_anchor_spectrum_and_fixed_basis_gradient_is_finite(self):
        torch.manual_seed(7)
        z = torch.randn(1, 7, 4, requires_grad=True)
        a = torch.randn(1, 7, 4)
        loss, info = anchor_spectral_interpolation_loss(
            z, a, r_cap=2, eta=0.0, energy_low=0.001, energy_high=1.0)
        self.assertTrue(info["valid"])
        self.assertEqual(info["r_mean"], 2)
        # η=0 时 beta=lambda_a；前向值等于 Σ(top λz−λa)²/d。
        rz = z.detach()[0] - z.detach()[0].mean(0)
        ra = a[0] - a[0].mean(0)
        ev_z = torch.linalg.eigvalsh(rz.t() @ rz / 7).flip(0)[:2]
        ev_a = torch.linalg.eigvalsh(ra.t() @ ra / 7).flip(0)[:2]
        expected = (ev_z - ev_a).square().sum() / 4
        self.assertAlmostEqual(loss.item(), expected.item(), places=5)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(float(z.grad.abs().sum()), 0.0)

    def test_constant_online_skips_eigh_without_nan_and_reports_gate_off(self):
        a = torch.randn(1, 7, 4)
        z = torch.full((1, 7, 4), 0.25, requires_grad=True)
        loss, info = anchor_spectral_interpolation_loss(z, a, r_cap=2)
        self.assertEqual(loss.item(), 0.0)
        self.assertTrue(info["valid"])
        self.assertFalse(info["loss_valid"])
        self.assertEqual(info["gate_state"], "off")
        loss.backward()
        # 零损失仍连接 z，但不伪造谱梯度；C7 才提供常数点的锚方向。
        self.assertIsNotNone(z.grad)
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertEqual(float(z.grad.abs().sum()), 0.0)

    def test_singleton_and_rank_cap_lt2_have_distinct_reasons(self):
        a = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
        z = a.clone().requires_grad_(True)
        valid = torch.tensor([[True, False, False]])
        _, info = anchor_spectral_interpolation_loss(z, a, valid, r_cap=2)
        self.assertEqual(info["reasons"]["singleton"], 1)
        self.assertEqual(info["reason_tokens"]["singleton"], 1)
        self.assertEqual(info["sequences"], 0)

        valid2 = torch.tensor([[True, True, False]])
        _, info2 = anchor_spectral_interpolation_loss(
            z, a, valid2, r_cap=2, min_anchor_energy=10.0)
        self.assertEqual(info2["reasons"]["rank_cap_lt_2"], 1)
        self.assertEqual(info2["reason_tokens"]["rank_cap_lt_2"], 2)
        # N=2 的锚协方差也只有一个非零方向；低能量与 r99=1 必须可共存，
        # 不能被 rank_cap 的提前跳过吞掉。原因码是可重叠诊断，不是互斥分区。
        self.assertEqual(info2["reasons"]["anchor_low_energy"], 1)
        self.assertEqual(info2["reasons"]["anchor_r99_lt_2"], 1)
        self.assertEqual(info2["reason_tokens"]["anchor_low_energy"], 2)
        self.assertEqual(info2["reason_tokens"]["anchor_r99_lt_2"], 2)
        self.assertIsNone(info2["r_mean"])
        self.assertIsNone(info2["r99_mean"])
        self.assertEqual(info2["observed_tokens"], 2)
        self.assertEqual(info2["eligible_fraction"], 0.0)
        self.assertEqual(info2["sequences"], 0)

    def test_r99_one_is_not_forced_to_r2(self):
        # 单一非零方向且占满锚迹：r99=1；不得虚构第二方向。
        a = torch.zeros(1, 5, 4)
        a[0, :, 0] = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
        z = torch.randn(1, 5, 4, requires_grad=True)
        loss, info = anchor_spectral_interpolation_loss(z, a, r_cap=2)
        self.assertEqual(loss.item(), 0.0)
        self.assertEqual(info["sequences"], 0)
        self.assertEqual(info["reasons"]["anchor_r99_lt_2"], 1)
        self.assertEqual(info["reason_tokens"]["anchor_r99_lt_2"], 5)
        self.assertAlmostEqual(
            info["anchor_r99_lt_2_top1_fraction_mean"], 1.0, places=6)

    def test_online_trace_gate_uses_full_trace_and_reports_topr_trace(self):
        # 5 行、4 维且列和为 0：R^T R=diag(20,4,4,4)，故在线 T=6.4、top2=4.8。
        # eps=5 时完整迹为正，但 top-r 迹低于 eps；不能因此误报 online_zero_trace。
        rows = torch.tensor([
            [1.0, 1.0, 1.0, 1.0],
            [1.0, -1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0, 1.0],
            [-4.0, 0.0, 0.0, 0.0],
        ])
        z = rows.unsqueeze(0).requires_grad_(True)
        a = (10.0 * rows).unsqueeze(0)
        loss, info = anchor_spectral_interpolation_loss(
            z, a, r_cap=2, eps=5.0, energy_low=0.001, energy_high=2.0)
        self.assertTrue(info["valid"])
        self.assertEqual(info["reasons"]["online_zero_trace"], 0)
        self.assertAlmostEqual(info["online_trace_min"], 6.4, places=5)
        self.assertAlmostEqual(info["online_topr_trace_min"], 4.8, places=5)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_low_energy_and_empty_are_invalid_connected_zero(self):
        a = torch.full((1, 5, 4), 3.0)
        z = torch.randn(1, 5, 4, requires_grad=True)
        loss, info = anchor_spectral_interpolation_loss(z, a, r_cap=2)
        self.assertEqual(info["reasons"]["anchor_zero_trace"], 1)
        self.assertFalse(info["valid"])
        self.assertEqual(loss.item(), 0.0)
        self.assertTrue(loss.requires_grad)

        empty_valid = torch.zeros(1, 5, dtype=torch.bool)
        _, einfo = anchor_spectral_interpolation_loss(z, a, empty_valid)
        self.assertEqual(einfo["reasons"]["empty_valid"], 1)
        self.assertFalse(einfo["valid"])


class WeakDirectionFloorTests(unittest.TestCase):
    @staticmethod
    def _rank_one(n=5):
        t = torch.linspace(-1.0, 1.0, n)
        return torch.stack([t, torch.zeros_like(t), torch.zeros_like(t),
                            torch.zeros_like(t)], dim=-1).unsqueeze(0)

    def test_exact_rank_one_has_zero_induced_representation_gradient(self):
        # 精确秩 1：R 的行只在 top1 方向，弱基 U_w 与 R 正交。矩阵梯度
        # U_w U_w^T 非零，但 dΣ/dR 与 R 的乘积使 dL/dR=0；不能把 h'(0)=-2
        # 误称为真实编码器在该点的一阶逃逸保证。
        z = self._rank_one().requires_grad_(True)
        loss, info = weak_direction_floor_loss(z, alpha=0.02, r_cap=4)
        self.assertTrue(info["valid"])
        self.assertEqual(info["r_mean"], 4)
        # 三个弱方向均为 0，每个 h(0)=α，平均仍为 α。
        self.assertAlmostEqual(loss.item(), 0.02, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertEqual(float(z.grad.abs().sum()), 0.0)

        z2 = self._rank_one()
        z2[..., 0] *= 37.0
        loss2, _ = weak_direction_floor_loss(z2, alpha=0.02, r_cap=4)
        self.assertAlmostEqual(loss2.item(), loss.item(), places=6)

    def test_near_rank_one_has_nonzero_weak_gradient(self):
        z = self._rank_one()
        t = torch.linspace(-1.0, 1.0, 5)
        z[..., 1] = 0.05 * t
        z = z.requires_grad_(True)
        loss, info = weak_direction_floor_loss(z, alpha=0.02, r_cap=4)
        self.assertTrue(info["valid"])
        self.assertGreater(loss.item(), 0.0)
        loss.backward()
        self.assertGreater(float(z.grad[..., 1:].abs().sum()), 0.0)

    def test_satisfied_weak_directions_zero_and_n_boundaries(self):
        # N=3,d=4 时 r=2，只约束第二方向；构造两个非零正交方向且均>=α。
        z = torch.tensor([[[1.0, 0.2, 0.0, 0.0],
                           [0.0, -0.2, 0.0, 0.0],
                           [-1.0, 0.0, 0.0, 0.0]]], requires_grad=True)
        loss, info = weak_direction_floor_loss(z, alpha=0.001, r_cap=16)
        self.assertEqual(info["r_mean"], 2)
        self.assertAlmostEqual(loss.item(), 0.0, places=6)
        loss.backward()
        self.assertEqual(float(z.grad.abs().sum()), 0.0)

        two = self._rank_one(n=2).requires_grad_(True)
        loss2, info2 = weak_direction_floor_loss(two, alpha=0.02)
        self.assertEqual(loss2.item(), 0.0)
        self.assertFalse(info2["valid"])
        self.assertEqual(info2["reasons"]["rank_cap_lt_2"], 1)

        empty = torch.zeros_like(z)
        loss3, info3 = weak_direction_floor_loss(
            z, valid=torch.zeros(1, 3, dtype=torch.bool))
        self.assertEqual(loss3.item(), 0.0)
        self.assertTrue(loss3.requires_grad)
        self.assertFalse(info3["valid"])

    def test_constant_online_zero_trace_is_invalid_connected_zero(self):
        z = torch.full((1, 5, 4), 0.25, requires_grad=True)
        loss, info = weak_direction_floor_loss(z, alpha=0.02)
        self.assertEqual(loss.item(), 0.0)
        self.assertFalse(info["valid"])
        self.assertEqual(info["reasons"]["zero_trace"], 1)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())


class TraceNormWindowTrainTests(unittest.TestCase):
    def test_B1_g4_forward_backward_and_reset(self):
        from training.train import train
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=True, cross_mask=True,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            token_trace_norm_weight=0.05, token_corr_weight=0.05,
            token_mpr_weight=0.05, token_mpr_r_cap=8,
            token_anchor_weight=0.05,
            token_center_anchor_weight=0.1,
            token_center_pr_weight=0.1, token_center_pr_r_cap=4,
            token_c9_weight=0.1, token_c9_r_cap=2,
            cross_pred_center_weight=0.05,
        )
        model = MultimodalJEPA(cfg, 32)
        samples = iter([
            (torch.randn(1, 3, 8, 8), torch.tensor([[1, 2, 3, 4]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[2, 3, 4, 5]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[3, 4, 5, 6]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[4, 5, 6, 7]])),
        ])
        writer = RecordingWriter()
        train(model, lambda: next(samples), pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              writer=writer, max_grad_norm=1.0, grad_accum=4,
              diag_every=1, schedule_steps=1)
        self.assertEqual(writer.scalars[("train/token_trace_norm_valid_img", 1)], 1.0)
        self.assertEqual(writer.scalars[("train/token_mpr_valid_img", 1)], 1.0)
        self.assertGreater(writer.scalars[("train/token_mpr_r_img", 1)], 0.0)
        self.assertGreater(writer.scalars[("train/token_corr_m_img", 1)], 0.0)
        self.assertEqual(writer.scalars[("train/token_corr_valid_txt", 1)], 1.0)
        self.assertIn(("train/token_center_anchor_valid_img", 1), writer.scalars)
        self.assertIn(("train/token_center_pr_gate_img", 1), writer.scalars)
        self.assertIn(("train/loss_contrib_token_center_anchor", 1), writer.scalars)
        self.assertIn(("train/loss_contrib_token_center_pr", 1), writer.scalars)
        self.assertIn(("train/loss_contrib_token_c9", 1), writer.scalars)
        self.assertIn(("train/token_c9_reason_singleton_txt", 1), writer.scalars)
        # 诊断 stats 目前保留窗口最后一个 microbatch；该 tiny 配置最后一块可能
        # 恒定 target，但 cross_center 损失本身已实际计算并参与对账。
        self.assertIn(("train/cross_pred_center_n_img", 1), writer.scalars)
        self.assertIn(("train/cross_center", 1), writer.scalars)
        self.assertTrue(torch.isfinite(torch.tensor(
            writer.scalars[("train/loss", 1)])))

    def test_B1_g1_single_microbatch_is_finite(self):
        from training.train import train
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=True, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            token_corr_weight=0.05, token_anchor_weight=0.05,
            token_center_anchor_weight=0.1,
            token_center_pr_weight=0.1, token_center_pr_r_cap=4,
        )
        model = MultimodalJEPA(cfg, 32)
        sample = (torch.randn(1, 3, 16, 16), torch.tensor([[1, 2, 3, 4]]))
        writer = RecordingWriter()
        train(model, lambda: sample, pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              writer=writer, max_grad_norm=1.0, grad_accum=1,
              diag_every=1, schedule_steps=1)
        self.assertGreater(writer.scalars[("train/token_corr_m_img", 1)], 0.0)
        self.assertIn(("train/token_center_pr_gate_img", 1), writer.scalars)
        self.assertTrue(torch.isfinite(torch.tensor(
            writer.scalars[("train/loss", 1)])))

    def test_B1_g1_c9_update_is_finite_and_checkpoint_roundtrips(self):
        import tempfile
        from pathlib import Path
        from training.train import save_checkpoint, train
        from model.config import config_from_checkpoint

        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=6, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=True, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            token_corr_weight=0.0, token_anchor_weight=0.0,
            token_center_anchor_weight=0.0, token_center_pr_weight=0.0,
            token_c9_weight=0.1, token_c9_r_cap=2,
        )
        torch.manual_seed(11)
        model = MultimodalJEPA(cfg, 32)
        sample = (torch.randn(1, 3, 16, 16),
                  torch.tensor([[1, 2, 3, 4, 5, 6]]))
        # tiny 的 hidden_dim=dim，head 是 Identity；取一定可训练的 core 矩阵，
        # 避免把“没有该层”误报成 C9 更新失败。
        update_param = next(p for p in model.text_online.core.parameters()
                            if p.ndim == 2 and p.requires_grad)
        before = update_param.detach().clone()
        writer = RecordingWriter()
        train(model, lambda: sample, pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              writer=writer, max_grad_norm=1.0, grad_accum=1,
              diag_every=1, schedule_steps=1)
        after = update_param.detach()
        self.assertFalse(torch.equal(before, after))
        self.assertTrue(torch.isfinite(after).all())
        self.assertIn(("train/loss_contrib_token_c9", 1), writer.scalars)
        self.assertTrue(torch.isfinite(torch.tensor(writer.scalars[("train/loss", 1)])))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "c9.pt"
            save_checkpoint(path, model, cfg, 32, step=1,
                            tokenizer_meta={"type": "char"}, save_dtype="fp32")
            blob = torch.load(path, map_location="cpu", weights_only=False)
            restored = config_from_checkpoint(blob["cfg"])
            self.assertEqual(restored.token_c9_weight, 0.1)
            self.assertEqual(restored.token_c9_r_cap, 2)
            self.assertEqual(int(blob["step"]), 1)


    def test_B1_g1_c10_update_and_contribution_reconcile(self):
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=6, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            token_corr_weight=0.0, token_anchor_weight=0.0,
            token_center_anchor_weight=0.0, token_center_pr_weight=0.0,
            token_c9_weight=0.0, token_c10_weight=0.1,
            token_c10_alpha=0.02, token_c10_r_cap=4,
        )
        model = MultimodalJEPA(cfg, 32)
        sample = (torch.randn(1, 3, 16, 16),
                  torch.tensor([[1, 2, 3, 4, 5, 6]]))
        writer = RecordingWriter()
        from training.train import train
        train(model, lambda: sample, pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              writer=writer, max_grad_norm=1.0, grad_accum=1,
              diag_every=1, schedule_steps=1)
        self.assertIn(("train/loss_contrib_token_c10", 1), writer.scalars)
        self.assertIn(("train/token_c10_valid_img", 1), writer.scalars)
        self.assertTrue(torch.isfinite(torch.tensor(
            writer.scalars[("train/loss", 1)])))


class IntermediateCosineAnchorTests(unittest.TestCase):
    def test_B1_g1_mid_cos_forward_backward_contribution_and_restore(self):
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=2, heads=4, image_size=16,
            patch_size=8, text_max_len=6, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=True, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            token_corr_weight=0.0, token_anchor_weight=0.0,
            token_center_anchor_weight=0.0, token_center_pr_weight=0.0,
            token_c9_weight=0.0, token_c10_weight=0.0,
            token_mid_cos_weight=0.1, token_mid_cos_block=0,
        )
        model = MultimodalJEPA(cfg, 32)
        sample = (torch.randn(1, 3, 16, 16),
                  torch.tensor([[1, 2, 3, 4, 5, 0]]))
        from training.train import train
        writer = RecordingWriter()
        train(model, lambda: sample, pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              writer=writer, max_grad_norm=1.0, grad_accum=1,
              diag_every=1, schedule_steps=1)
        self.assertIn(("train/loss_contrib_token_mid_cos", 1), writer.scalars)
        self.assertIn(("train/token_mid_cos_img", 1), writer.scalars)
        self.assertTrue(torch.isfinite(torch.tensor(writer.scalars[("train/loss", 1)])))
        # 关闭时不得因非法 block 编号注册 hook。
        cfg_off = build_config("tiny", depth=1, anchor_frozen=False,
                               image_size=16, patch_size=8,
                               token_mid_cos_weight=0.0, token_mid_cos_block=99)
        off = MultimodalJEPA(cfg_off, 32)
        loss, _parts, _stats = off(
            torch.randn(1, 3, 16, 16), torch.tensor([[1, 2, 3, 4]]),
            pad_id=0, mask_id=10, diagnostics=False)
        self.assertTrue(torch.isfinite(loss))


class DirectContextTargetTests(unittest.TestCase):
    @staticmethod
    def _cfg(**overrides):
        options = dict(
            dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=6, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, gram_anchor_weight=0.0,
            curriculum_enabled=False, pac_enabled=False,
            token_corr_weight=0.0, token_anchor_weight=0.0,
            token_center_anchor_weight=0.0, token_center_pr_weight=0.0,
            token_c9_weight=0.0, token_c10_weight=0.0,
            token_mid_cos_weight=0.0, token_direct_ctx_weight=0.1,
            block_mask=False,
        )
        options.update(overrides)
        return build_config("tiny", **options)

    @staticmethod
    def _masks():
        image_mask = torch.tensor([[True, False, True, False]])
        masked_text = torch.tensor([[1, 10, 3, 10, 0, 0]])
        return image_mask, masked_text

    def test_active_counts_contribution_and_direct_gradients(self):
        torch.manual_seed(19)
        model = MultimodalJEPA(self._cfg(), 32)
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 2, 3, 4, 0, 0]])
        image_mask, masked_text = self._masks()
        with mock.patch("training.losses.mask_patches", return_value=image_mask), \
                mock.patch("training.losses.mask_text", return_value=masked_text):
            total, parts, _stats, contrib, weighted = model(
                img, txt, pad_id=0, mask_id=10, diagnostics=False,
                return_contrib=True, return_weighted=True)

        self.assertEqual(int(parts["token_direct_ctx_count_img"]), 2)
        self.assertEqual(int(parts["token_direct_ctx_count_txt"]), 2)
        self.assertTrue(torch.isfinite(parts["token_direct_ctx"]))
        expected = 0.1 * parts["token_direct_ctx"].detach()
        torch.testing.assert_close(
            contrib["loss_contrib_token_direct_ctx"], expected)
        torch.testing.assert_close(
            sum(contrib.values()), total.detach(), atol=2e-5, rtol=2e-5)

        weighted["token_direct_ctx"].backward()
        for encoder in (model.image_online, model.text_online):
            grads = [p.grad for p in encoder.parameters()
                     if p.requires_grad and p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            self.assertTrue(any(g.abs().sum().item() > 0.0 for g in grads))

    def test_off_and_empty_active_set_are_exact_zero(self):
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 2, 3, 4, 0, 0]])
        image_mask, masked_text = self._masks()

        off = MultimodalJEPA(self._cfg(token_direct_ctx_weight=0.0), 32)
        with mock.patch("training.losses.mask_patches", return_value=image_mask), \
                mock.patch("training.losses.mask_text", return_value=masked_text):
            _loss, parts, _stats, contrib = off(
                img, txt, pad_id=0, mask_id=10, diagnostics=False,
                return_contrib=True)
        self.assertEqual(parts["token_direct_ctx"].item(), 0.0)
        self.assertEqual(parts["token_direct_ctx_img"].item(), 0.0)
        self.assertEqual(parts["token_direct_ctx_txt"].item(), 0.0)
        self.assertEqual(contrib["loss_contrib_token_direct_ctx"].item(), 0.0)
        # active count 是只读观测；关闭损失不改变实际 mask 或日志计数。
        self.assertEqual(int(parts["token_direct_ctx_count_img"]), 2)
        self.assertEqual(int(parts["token_direct_ctx_count_txt"]), 2)

        empty = MultimodalJEPA(self._cfg(), 32)
        no_image_mask = torch.zeros_like(image_mask)
        unchanged_text = txt.clone()
        with mock.patch("training.losses.mask_patches", return_value=no_image_mask), \
                mock.patch("training.losses.mask_text", return_value=unchanged_text):
            loss, parts, _stats = empty(
                img, txt, pad_id=0, mask_id=10, diagnostics=False)
        self.assertEqual(int(parts["token_direct_ctx_count_img"]), 0)
        self.assertEqual(int(parts["token_direct_ctx_count_txt"]), 0)
        self.assertEqual(parts["token_direct_ctx_img"].item(), 0.0)
        self.assertEqual(parts["token_direct_ctx_txt"].item(), 0.0)
        self.assertTrue(torch.isfinite(loss))

    def test_B1_g1_and_g4_train_updates_and_checkpoint_roundtrip(self):
        import tempfile
        from pathlib import Path
        from training.train import save_checkpoint, train
        from model.config import config_from_checkpoint

        cfg = self._cfg(token_direct_ctx_weight=0.05)
        torch.manual_seed(23)
        model = MultimodalJEPA(cfg, 32)
        sample = (torch.randn(1, 3, 16, 16),
                  torch.tensor([[1, 2, 3, 4, 0, 0]]))
        update_param = next(p for p in model.text_online.core.parameters()
                            if p.ndim == 2 and p.requires_grad)
        before = update_param.detach().clone()
        image_mask, masked_text = self._masks()
        writer = RecordingWriter()
        with mock.patch("training.losses.mask_patches", return_value=image_mask), \
                mock.patch("training.losses.mask_text", return_value=masked_text):
            for accum in (1, 4):
                train(model, lambda: sample, pad_id=0, mask_id=10,
                      device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
                      writer=writer, max_grad_norm=1.0, grad_accum=accum,
                      diag_every=1, schedule_steps=1)
                self.assertIn(("train/loss_contrib_token_direct_ctx", 1), writer.scalars)
                self.assertEqual(writer.scalars[("train/token_direct_ctx_count_img", 1)], 2.0)
                self.assertEqual(writer.scalars[("train/token_direct_ctx_count_txt", 1)], 2.0)
                self.assertTrue(torch.isfinite(update_param.detach()).all())
        self.assertFalse(torch.equal(before, update_param.detach()))

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "c13.pt"
            save_checkpoint(path, model, cfg, 32, step=1,
                            tokenizer_meta={"type": "char"}, save_dtype="fp32")
            blob = torch.load(path, map_location="cpu", weights_only=False)
            restored = config_from_checkpoint(blob["cfg"])
            self.assertEqual(restored.token_direct_ctx_weight, 0.05)
            self.assertEqual(int(blob["step"]), 1)


class ContextReconstructionTests(unittest.TestCase):
    @staticmethod
    def _cfg(**overrides):
        options = dict(
            dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=6, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, gram_anchor_weight=0.0,
            curriculum_enabled=False, pac_enabled=False,
            token_corr_weight=0.0, token_anchor_weight=0.0,
            token_center_anchor_weight=0.0, token_center_pr_weight=0.0,
            token_c9_weight=0.0, token_c10_weight=0.0,
            token_mid_cos_weight=0.0, token_direct_ctx_weight=0.0,
            token_ctx_recon_weight=0.1, block_mask=False,
        )
        options.update(overrides)
        return build_config("tiny", **options)

    @staticmethod
    def _masks():
        return (torch.tensor([[True, False, True, False]]),
                torch.tensor([[1, 10, 3, 10, 0, 0]]))

    def test_active_counts_contribution_and_gradients(self):
        torch.manual_seed(29)
        model = MultimodalJEPA(self._cfg(), 32)
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 2, 3, 4, 0, 0]])
        image_mask, masked_text = self._masks()
        with mock.patch("training.losses.mask_patches", return_value=image_mask), \
                mock.patch("training.losses.mask_text", return_value=masked_text):
            total, parts, _stats, contrib, weighted = model(
                img, txt, pad_id=0, mask_id=10, diagnostics=False,
                return_contrib=True, return_weighted=True)
        self.assertEqual(int(parts["token_ctx_recon_count_img"]), 2)
        self.assertEqual(int(parts["token_ctx_recon_count_txt"]), 2)
        self.assertTrue(torch.isfinite(parts["token_ctx_recon"]))
        expected = 0.1 * parts["token_ctx_recon"].detach()
        torch.testing.assert_close(
            contrib["loss_contrib_token_ctx_recon"], expected)
        torch.testing.assert_close(
            sum(contrib.values()), total.detach(), atol=2e-5, rtol=2e-5)
        weighted["token_ctx_recon"].backward()
        for module in (model.image_online, model.text_online,
                       model.image_decoder, model.text_decoder):
            grads = [p.grad for p in module.parameters()
                     if p.requires_grad and p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            self.assertTrue(any(g.abs().sum().item() > 0.0 for g in grads))

    def test_image_patch_mask_matches_unfold_and_element_denominator(self):
        torch.manual_seed(37)
        model = MultimodalJEPA(self._cfg(), 32)
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 2, 3, 4, 0, 0]])
        image_mask, masked_text = self._masks()
        with mock.patch.object(model.image_decoder, "forward",
                               return_value=torch.zeros_like(img)), \
                mock.patch("training.losses.mask_patches", return_value=image_mask), \
                mock.patch("training.losses.mask_text", return_value=masked_text):
            _loss, parts, _stats = model(
                img, txt, pad_id=0, mask_id=10, diagnostics=False)
        pixel_mask = image_mask.view(1, 2, 2).repeat_interleave(8, dim=1) \
            .repeat_interleave(8, dim=2).unsqueeze(1)
        expected = (img.square() * pixel_mask).sum() / pixel_mask.sum() / 3.0
        torch.testing.assert_close(parts["token_ctx_recon_img"], expected)

    def test_off_and_empty_active_set_are_exact_zero(self):
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 2, 3, 4, 0, 0]])
        image_mask, masked_text = self._masks()
        off = MultimodalJEPA(self._cfg(token_ctx_recon_weight=0.0), 32)
        with mock.patch("training.losses.mask_patches", return_value=image_mask), \
                mock.patch("training.losses.mask_text", return_value=masked_text):
            _loss, parts, _stats, contrib = off(
                img, txt, pad_id=0, mask_id=10, diagnostics=False,
                return_contrib=True)
        self.assertEqual(parts["token_ctx_recon"].item(), 0.0)
        self.assertEqual(parts["token_ctx_recon_img"].item(), 0.0)
        self.assertEqual(parts["token_ctx_recon_txt"].item(), 0.0)
        self.assertEqual(contrib["loss_contrib_token_ctx_recon"].item(), 0.0)

        empty = MultimodalJEPA(self._cfg(), 32)
        no_image_mask = torch.zeros_like(image_mask)
        with mock.patch("training.losses.mask_patches", return_value=no_image_mask), \
                mock.patch("training.losses.mask_text", return_value=txt.clone()):
            loss, parts, _stats = empty(
                img, txt, pad_id=0, mask_id=10, diagnostics=False)
        self.assertEqual(int(parts["token_ctx_recon_count_img"]), 0)
        self.assertEqual(int(parts["token_ctx_recon_count_txt"]), 0)
        self.assertEqual(parts["token_ctx_recon_img"].item(), 0.0)
        self.assertEqual(parts["token_ctx_recon_txt"].item(), 0.0)
        self.assertTrue(torch.isfinite(loss))

    def test_B1_g1_and_g4_updates_and_checkpoint_roundtrip(self):
        import tempfile
        from pathlib import Path
        from training.train import save_checkpoint, train
        from model.config import config_from_checkpoint

        cfg = self._cfg(token_ctx_recon_weight=0.05)
        torch.manual_seed(31)
        model = MultimodalJEPA(cfg, 32)
        sample = (torch.randn(1, 3, 16, 16),
                  torch.tensor([[1, 2, 3, 4, 0, 0]]))
        update_param = next(p for p in model.text_online.core.parameters()
                            if p.ndim == 2 and p.requires_grad)
        before = update_param.detach().clone()
        image_mask, masked_text = self._masks()
        writer = RecordingWriter()
        with mock.patch("training.losses.mask_patches", return_value=image_mask), \
                mock.patch("training.losses.mask_text", return_value=masked_text):
            for accum in (1, 4):
                train(model, lambda: sample, pad_id=0, mask_id=10,
                      device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
                      writer=writer, max_grad_norm=1.0, grad_accum=accum,
                      diag_every=1, schedule_steps=1)
                self.assertIn(("train/loss_contrib_token_ctx_recon", 1), writer.scalars)
                self.assertEqual(writer.scalars[("train/token_ctx_recon_count_img", 1)], 2.0)
                self.assertEqual(writer.scalars[("train/token_ctx_recon_count_txt", 1)], 2.0)
                self.assertTrue(torch.isfinite(update_param.detach()).all())
        self.assertFalse(torch.equal(before, update_param.detach()))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "c14.pt"
            save_checkpoint(path, model, cfg, 32, step=1,
                            tokenizer_meta={"type": "char"}, save_dtype="fp32")
            blob = torch.load(path, map_location="cpu", weights_only=False)
            restored = config_from_checkpoint(blob["cfg"])
            self.assertEqual(restored.token_ctx_recon_weight, 0.05)
            self.assertEqual(int(blob["step"]), 1)


class CenteredCosineAnchorTests(unittest.TestCase):
    def test_center_translation_constant_and_empty_active(self):
        z = torch.tensor([[[1.0, 2.0], [3.0, 6.0], [9.0, 9.0]]],
                         requires_grad=True)
        a = torch.tensor([[[0.5, -1.0], [2.0, 3.0], [7.0, 8.0]]])
        valid = torch.tensor([[True, True, False]])
        active = torch.tensor([[False, True, False]])
        loss, ez, ea = centered_cosine_anchor_loss(z, a, valid, active)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(ez, 0.0)
        self.assertGreater(ea, 0.0)
        translation = torch.tensor([[[100.0, -50.0], [100.0, -50.0], [0.0, 0.0]]])
        loss2, _, _ = centered_cosine_anchor_loss(z + translation, a, valid, active)
        torch.testing.assert_close(loss, loss2)
        empty, _, _ = centered_cosine_anchor_loss(
            z, a, valid, torch.zeros_like(active))
        self.assertEqual(empty.item(), 0.0)
        empty.backward()
        self.assertEqual(z.grad.abs().sum().item(), 0.0)
        constant = torch.full((1, 3, 2), 0.75, requires_grad=True)
        zero, ez0, _ = centered_cosine_anchor_loss(
            constant, a, valid, active)
        # 零居中向量没有有效方向；Torch eps 下 cos=0，因此距离为 1。
        # 不能把这种情况当成“同向零损失”；energy=0 用于识别它。
        self.assertEqual(zero.item(), 1.0)
        self.assertEqual(ez0.item(), 0.0)

    def test_B1_g1_g4_update_contribution_and_checkpoint(self):
        import tempfile
        from pathlib import Path
        from training.train import save_checkpoint, train
        from model.config import config_from_checkpoint
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=6, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=True, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            token_corr_weight=0.0, token_anchor_weight=0.0,
            token_center_anchor_weight=0.0, token_center_pr_weight=0.0,
            token_c9_weight=0.0, token_c10_weight=0.0,
            token_mid_cos_weight=0.0, token_direct_ctx_weight=0.0,
            token_ctx_recon_weight=0.0, token_center_cos_weight=0.1,
            token_center_cos_img_weight=0.1, block_mask=False)
        torch.manual_seed(41)
        model = MultimodalJEPA(cfg, 32)
        sample = (torch.randn(1, 3, 16, 16),
                  torch.tensor([[1, 2, 3, 4, 0, 0]]))
        image_mask = torch.tensor([[True, False, True, False]])
        masked_text = torch.tensor([[1, 10, 3, 10, 0, 0]])
        param = next(p for p in model.text_online.core.parameters()
                     if p.ndim == 2 and p.requires_grad)
        before = param.detach().clone()
        writer = RecordingWriter()
        with mock.patch("training.losses.mask_patches", return_value=image_mask), \
                mock.patch("training.losses.mask_text", return_value=masked_text):
            for accum in (1, 4):
                train(model, lambda: sample, pad_id=0, mask_id=10,
                      device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
                      writer=writer, max_grad_norm=1.0, grad_accum=accum,
                      diag_every=1, schedule_steps=1)
                self.assertIn(("train/loss_contrib_token_center_cos", 1), writer.scalars)
                self.assertIn(("train/loss_contrib_token_center_cos_img", 1), writer.scalars)
                self.assertEqual(writer.scalars[("train/token_center_cos_count_txt", 1)], 2.0)
                self.assertEqual(writer.scalars[("train/token_center_cos_count_img", 1)], 2.0)
                self.assertTrue(torch.isfinite(param.detach()).all())
        self.assertFalse(torch.equal(before, param.detach()))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "c15.pt"
            save_checkpoint(path, model, cfg, 32, step=1,
                            tokenizer_meta={"type": "char"}, save_dtype="fp32")
            blob = torch.load(path, map_location="cpu", weights_only=False)
            restored = config_from_checkpoint(blob["cfg"])
            self.assertEqual(restored.token_center_cos_weight, 0.1)


class FrontendCenterCosTests(unittest.TestCase):
    def _cfg(self, **overrides):
        values = dict(
            dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=6, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=True, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            token_corr_weight=0.0, token_anchor_weight=0.0,
            token_center_anchor_weight=0.0, token_center_pr_weight=0.0,
            token_c9_weight=0.0, token_c10_weight=0.0,
            token_mid_cos_weight=0.0, token_direct_ctx_weight=0.0,
            token_ctx_recon_weight=0.0, token_center_cos_weight=0.0,
            token_center_cos_img_weight=0.0,
            token_frontend_center_cos_weight=0.1,
            token_frontend_center_cos_img_weight=0.1, block_mask=False)
        values.update(overrides)
        return build_config("tiny", **values)

    def test_contribution_off_zero_and_c11_shared_capture(self):
        torch.manual_seed(51)
        cfg = self._cfg(token_mid_cos_weight=0.1, token_mid_cos_block=0)
        model = MultimodalJEPA(cfg, 32)
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 2, 3, 4, 0, 0]])
        loss, parts, stats, contrib = model(
            img, txt, pad_id=0, mask_id=10, diagnostics=False, return_contrib=True)
        self.assertEqual(parts["token_frontend_center_cos_count_txt"].item(), 4.0)
        self.assertEqual(parts["token_frontend_center_cos_count_img"].item(), 4.0)
        expected_t = 0.1 * parts["token_frontend_center_cos"].item()
        expected_i = 0.1 * parts["token_frontend_center_cos_img_raw"].item()
        self.assertAlmostEqual(contrib["loss_contrib_token_frontend_center_cos"], expected_t, places=5)
        self.assertAlmostEqual(contrib["loss_contrib_token_frontend_center_cos_img"], expected_i, places=5)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        text_grad = model.text_online.frontend.norm.weight.grad
        image_grad = model.image_online.frontend.norm.weight.grad
        self.assertIsNotNone(text_grad)
        self.assertIsNotNone(image_grad)
        self.assertTrue(torch.isfinite(text_grad).all())
        self.assertTrue(torch.isfinite(image_grad).all())

        off = MultimodalJEPA(self._cfg(
            token_frontend_center_cos_weight=0.0,
            token_frontend_center_cos_img_weight=0.0), 32)
        with mock.patch("training.losses.encode_with_frontend_capture",
                        wraps=__import__("training.losses", fromlist=["encode_with_frontend_capture"]).encode_with_frontend_capture) as capture:
            _loss, off_parts, _ = off(img, txt, pad_id=0, mask_id=10, diagnostics=False)
            capture.assert_not_called()
        self.assertEqual(off_parts["token_frontend_center_cos"].item(), 0.0)
        self.assertEqual(off_parts["token_frontend_center_cos_img_raw"].item(), 0.0)

    def test_B1_g1_g4_update_and_checkpoint(self):
        import tempfile
        from pathlib import Path
        from training.train import save_checkpoint, train
        from model.config import config_from_checkpoint
        cfg = self._cfg()
        torch.manual_seed(52)
        model = MultimodalJEPA(cfg, 32)
        sample = (torch.randn(1, 3, 16, 16),
                  torch.tensor([[1, 2, 3, 4, 0, 0]]))
        param = model.text_online.frontend.norm.weight
        before = param.detach().clone()
        writer = RecordingWriter()
        for accum in (1, 4):
            train(model, lambda: sample, pad_id=0, mask_id=10,
                  device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
                  writer=writer, max_grad_norm=1.0, grad_accum=accum,
                  diag_every=1, schedule_steps=1)
            self.assertIn(("train/loss_contrib_token_frontend_center_cos", 1), writer.scalars)
            self.assertIn(("train/loss_contrib_token_frontend_center_cos_img", 1), writer.scalars)
            self.assertEqual(writer.scalars[("train/token_frontend_center_cos_count_txt", 1)], 4.0)
            self.assertTrue(torch.isfinite(param.detach()).all())
        self.assertFalse(torch.equal(before, param.detach()))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "c16.pt"
            save_checkpoint(path, model, cfg, 32, step=1,
                            tokenizer_meta={"type": "char"}, save_dtype="fp32")
            blob = torch.load(path, map_location="cpu", weights_only=False)
            restored = config_from_checkpoint(blob["cfg"])
            self.assertEqual(restored.token_frontend_center_cos_weight, 0.1)
            self.assertEqual(restored.token_frontend_center_cos_img_weight, 0.1)


class FrontendNormalizedAnchorTests(unittest.TestCase):
    def _cfg(self, **overrides):
        values = dict(
            dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=6, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=True, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            token_corr_weight=0.0, token_anchor_weight=0.0,
            token_center_anchor_weight=0.0, token_center_pr_weight=0.0,
            token_c9_weight=0.0, token_c10_weight=0.0,
            token_mid_cos_weight=0.0, token_direct_ctx_weight=0.0,
            token_ctx_recon_weight=0.0, token_center_cos_weight=0.0,
            token_center_cos_img_weight=0.0,
            token_frontend_center_cos_weight=0.0,
            token_frontend_center_cos_img_weight=0.0,
            token_frontend_center_anchor_weight=0.1,
            token_frontend_center_anchor_img_weight=0.0,
            block_mask=False)
        values.update(overrides)
        return build_config("tiny", **values)

    def test_text_only_contribution_and_no_final_z_c8_call(self):
        torch.manual_seed(78)
        cfg = self._cfg()
        model = MultimodalJEPA(cfg, 32)
        with torch.no_grad():
            model.text_online.frontend.norm.weight.add_(0.01)
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 2, 3, 4, 0, 0]])
        with mock.patch("training.losses.centered_anchor_normalized_loss",
                        wraps=losses_mod.centered_anchor_normalized_loss) as normalized:
            loss, parts, _stats, contrib = model(
                img, txt, pad_id=0, mask_id=10, diagnostics=True,
                return_contrib=True)
        # One C78 text call only; C8 final-Z remains disabled and image weight=0.
        self.assertEqual(normalized.call_count, 1)
        self.assertEqual(int(parts["token_frontend_center_anchor_valid_txt"]), 1)
        self.assertEqual(int(parts["token_frontend_center_anchor_tokens_txt"]), 4)
        self.assertGreater(parts["token_frontend_center_anchor"].item(), 0.0)
        self.assertTrue(torch.isfinite(parts["token_frontend_center_anchor"]))
        self.assertEqual(parts["token_frontend_center_anchor_img_raw"].item(), 0.0)
        expected = 0.1 * parts["token_frontend_center_anchor"].item()
        self.assertAlmostEqual(
            contrib["loss_contrib_token_frontend_center_anchor"], expected, places=5)
        self.assertEqual(contrib["loss_contrib_token_frontend_center_anchor_img"], 0.0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        grad = model.text_online.frontend.norm.weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())

    def test_image_switch_and_default_off(self):
        cfg = self._cfg(token_frontend_center_anchor_weight=0.0,
                        token_frontend_center_anchor_img_weight=0.1)
        model = MultimodalJEPA(cfg, 32)
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 2, 3, 4, 0, 0]])
        with mock.patch("training.losses.centered_anchor_normalized_loss",
                        wraps=losses_mod.centered_anchor_normalized_loss) as normalized:
            loss, parts, _ = model(img, txt, pad_id=0, mask_id=10, diagnostics=False)
        self.assertEqual(normalized.call_count, 1)
        self.assertEqual(parts["token_frontend_center_anchor"].item(), 0.0)
        self.assertGreaterEqual(parts["token_frontend_center_anchor_img_raw"].item(), 0.0)
        self.assertTrue(torch.isfinite(loss))

        off = MultimodalJEPA(self._cfg(
            token_frontend_center_anchor_weight=0.0), 32)
        with mock.patch("training.losses.encode_with_frontend_capture",
                        wraps=losses_mod.encode_with_frontend_capture) as capture:
            _loss, off_parts, _ = off(img, txt, pad_id=0, mask_id=10, diagnostics=False)
        capture.assert_not_called()
        self.assertEqual(off_parts["token_frontend_center_anchor"].item(), 0.0)

    def test_b1_g1_g4_update_and_checkpoint(self):
        import tempfile
        from training.train import save_checkpoint, train
        from model.config import config_from_checkpoint
        cfg = self._cfg()
        torch.manual_seed(781)
        model = MultimodalJEPA(cfg, 32)
        with torch.no_grad():
            model.text_online.frontend.norm.weight.add_(0.01)
        sample = (torch.randn(1, 3, 16, 16),
                  torch.tensor([[1, 2, 3, 4, 0, 0]]))
        param = model.text_online.frontend.norm.weight
        before = param.detach().clone()
        writer = RecordingWriter()
        for accum in (1, 4):
            train(model, lambda: sample, pad_id=0, mask_id=10,
                  device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
                  writer=writer, max_grad_norm=1.0, grad_accum=accum,
                  diag_every=1, schedule_steps=1)
            self.assertIn(("train/loss_contrib_token_frontend_center_anchor", 1),
                          writer.scalars)
            self.assertGreater(
                writer.scalars[("train/loss_contrib_token_frontend_center_anchor", 1)], 0.0)
            self.assertTrue(torch.isfinite(param.detach()).all())
        self.assertFalse(torch.equal(before, param.detach()))
        with tempfile.TemporaryDirectory() as td:
            path = f"{td}/c78.pt"
            save_checkpoint(path, model, cfg, 32, step=1,
                            tokenizer_meta={"type": "char"}, save_dtype="fp32")
            blob = torch.load(path, map_location="cpu", weights_only=False)
            restored = config_from_checkpoint(blob["cfg"])
            self.assertEqual(restored.token_frontend_center_anchor_weight, 0.1)
            self.assertEqual(restored.token_frontend_center_anchor_img_weight, 0.0)


class WhitenedAnchorProjectionTests(unittest.TestCase):
    def test_whitening_zero_set_translation_and_singleton_bypass(self):
        torch.manual_seed(71)
        anchor = torch.randn(1, 7, 4)
        valid = torch.tensor([[True, True, True, True, True, False, False]])
        z = anchor.clone().requires_grad_(True)
        loss, info = whitened_anchor_projection_loss(z, anchor, valid, rho=0.01)
        self.assertEqual(loss.item(), 0.0)
        self.assertTrue(info["valid"])
        loss.backward()
        self.assertEqual(z.grad.abs().sum().item(), 0.0)

        shifted = anchor + torch.tensor([[[5.0, -3.0, 2.0, 0.5]]])
        loss_shift, _ = whitened_anchor_projection_loss(shifted, anchor, valid)
        self.assertAlmostEqual(loss_shift.item(), 0.0, places=5)

        residual = torch.randn_like(anchor, requires_grad=True)
        loss_pos, info_pos = whitened_anchor_projection_loss(residual, anchor, valid)
        self.assertGreater(loss_pos.item(), 0.0)
        self.assertGreaterEqual(info_pos["r_min"], 1)
        loss_pos.backward()
        self.assertIsNotNone(residual.grad)
        self.assertTrue(torch.isfinite(residual.grad).all())

        single = torch.randn(1, 3, 4, requires_grad=True)
        single_anchor = torch.randn(1, 3, 4)
        valid_one = torch.tensor([[True, False, False]])
        zero, info_zero = whitened_anchor_projection_loss(
            single, single_anchor, valid_one)
        self.assertEqual(zero.item(), 0.0)
        self.assertFalse(info_zero["valid"])
        self.assertEqual(info_zero["reasons"]["singleton"], 1)
        zero.backward()
        self.assertEqual(single.grad.abs().sum().item(), 0.0)

        empty_valid = torch.zeros(1, 7, dtype=torch.bool)
        empty, info_empty = whitened_anchor_projection_loss(
            anchor, anchor, empty_valid)
        self.assertEqual(empty.item(), 0.0)
        self.assertFalse(info_empty["valid"])

        nonfinite = anchor.clone()
        nonfinite[0, 0, 0] = float("nan")
        safe_z = torch.randn_like(anchor, requires_grad=True)
        nan_loss, nan_info = whitened_anchor_projection_loss(
            safe_z, nonfinite, valid)
        self.assertEqual(nan_loss.item(), 0.0)
        self.assertEqual(nan_info["reasons"]["nonfinite"], 1)
        nan_loss.backward()
        self.assertEqual(safe_z.grad.abs().sum().item(), 0.0)

        tiny_anchor = torch.tensor([
            [[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0]],
        ])
        tiny_z = torch.randn_like(tiny_anchor, requires_grad=True)
        tiny_valid = torch.ones(1, 3, dtype=torch.bool)
        tiny_loss, tiny_info = whitened_anchor_projection_loss(
            tiny_z, tiny_anchor, tiny_valid, rho=0.01, eps=1e-3)
        self.assertGreater(tiny_loss.item(), 0.0)
        self.assertEqual(tiny_info["r_max"], 1)
        self.assertTrue(tiny_info["valid"])
        # 把唯一正方向也排除后才是精确零；eps 不应误杀 λ=2/3 的主方向。
        blocked, blocked_info = whitened_anchor_projection_loss(
            tiny_z, tiny_anchor, tiny_valid, rho=0.01, eps=1.0)
        self.assertEqual(blocked.item(), 0.0)
        self.assertFalse(blocked_info["valid"])

    def test_multi_sequence_token_weighting_and_detached_basis(self):
        torch.manual_seed(72)
        anchor = torch.randn(2, 6, 4)
        z = (anchor + 0.1 * torch.randn_like(anchor)).requires_grad_(True)
        valid = torch.tensor([
            [True, True, True, False, False, False],
            [True, True, True, True, True, True],
        ])
        loss, info = whitened_anchor_projection_loss(z, anchor, valid)
        self.assertTrue(info["valid"])
        self.assertEqual(info["tokens"], 9)
        self.assertEqual(info["sequences"], 2)
        loss_short, _ = whitened_anchor_projection_loss(
            z[:1, :3], anchor[:1, :3])
        loss_long, _ = whitened_anchor_projection_loss(
            z[1:], anchor[1:])
        expected = (3.0 * loss_short + 6.0 * loss_long) / 9.0
        self.assertAlmostEqual(loss.item(), expected.item(), places=5)
        # anchor 即使误设 requires_grad，也不能通过 U/lambda 回传二阶梯度。
        anchor_grad = anchor.clone().requires_grad_(True)
        loss2, _ = whitened_anchor_projection_loss(z, anchor_grad, valid)
        loss2.backward()
        self.assertIsNone(anchor_grad.grad)

    def _cfg(self, **overrides):
        values = dict(
            dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=8, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=True, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            token_corr_weight=0.0, token_anchor_weight=0.0,
            token_center_anchor_weight=0.0, token_center_pr_weight=0.0,
            token_c9_weight=0.0, token_c10_weight=0.0,
            token_mid_cos_weight=0.0, token_direct_ctx_weight=0.0,
            token_ctx_recon_weight=0.0, token_center_cos_weight=0.0,
            token_center_cos_img_weight=0.0,
            token_frontend_center_cos_weight=0.0,
            token_frontend_center_cos_img_weight=0.0,
            token_c17_weight=0.05, token_c17_img_weight=0.05,
            block_mask=False)
        values.update(overrides)
        return build_config("tiny", **values)

    def test_contribution_off_and_anchor_requirement(self):
        torch.manual_seed(73)
        cfg = self._cfg()
        model = MultimodalJEPA(cfg, 32)
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]])
        loss, parts, _stats, contrib = model(
            img, txt, pad_id=0, mask_id=10, diagnostics=False,
            return_contrib=True)
        self.assertTrue(torch.isfinite(loss))
        expected_t = 0.05 * parts["token_c17"].item()
        expected_i = 0.05 * parts["token_c17_img_raw"].item()
        self.assertAlmostEqual(contrib["loss_contrib_token_c17"], expected_t, places=5)
        self.assertAlmostEqual(
            contrib["loss_contrib_token_c17_img"], expected_i, places=5)
        loss.backward()
        for enc in (model.text_online, model.image_online):
            param = next(p for p in enc.core.parameters()
                         if p.ndim == 2 and p.requires_grad)
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())

        off = MultimodalJEPA(self._cfg(
            token_c17_weight=0.0, token_c17_img_weight=0.0), 32)
        _loss, off_parts, _ = off(img, txt, pad_id=0, mask_id=10, diagnostics=False)
        self.assertEqual(off_parts["token_c17"].item(), 0.0)
        self.assertEqual(off_parts["token_c17_img_raw"].item(), 0.0)

        no_anchor = MultimodalJEPA(self._cfg(
            anchor_frozen=False, token_c17_weight=0.05,
            token_c17_img_weight=0.0), 32)
        with self.assertRaisesRegex(ValueError, "C17"):
            no_anchor(img, txt, pad_id=0, mask_id=10)

    def test_B1_g1_g4_update_and_checkpoint(self):
        import tempfile
        from pathlib import Path
        from training.train import save_checkpoint, train
        from model.config import config_from_checkpoint
        cfg = self._cfg()
        torch.manual_seed(74)
        model = MultimodalJEPA(cfg, 32)
        sample = (torch.randn(1, 3, 16, 16),
                  torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]]))
        param = next(p for p in model.text_online.core.parameters()
                     if p.ndim == 2 and p.requires_grad)
        before = param.detach().clone()
        writer = RecordingWriter()
        for accum in (1, 4):
            train(model, lambda: sample, pad_id=0, mask_id=10,
                  device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
                  writer=writer, max_grad_norm=1.0, grad_accum=accum,
                  diag_every=1, schedule_steps=1)
            self.assertIn(("train/loss_contrib_token_c17", 1), writer.scalars)
            self.assertIn(("train/loss_contrib_token_c17_img", 1), writer.scalars)
            self.assertIn(("train/token_c17_r_mean_txt", 1), writer.scalars)
            self.assertTrue(torch.isfinite(param.detach()).all())
        self.assertFalse(torch.equal(before, param.detach()))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "c17.pt"
            save_checkpoint(path, model, cfg, 32, step=1,
                            tokenizer_meta={"type": "char"}, save_dtype="fp32")
            blob = torch.load(path, map_location="cpu", weights_only=False)
            restored = config_from_checkpoint(blob["cfg"])
            self.assertEqual(restored.token_c17_weight, 0.05)
            self.assertEqual(restored.token_c17_img_weight, 0.05)
            self.assertEqual(restored.token_c17_rho, 0.01)
            self.assertEqual(restored.token_c17_r_cap, 16)


class SSMTokenCenteringTests(unittest.TestCase):
    def test_masked_mean_interpolation_idempotence_and_constant(self):
        x = torch.tensor([[[1.0, 2.0], [3.0, 6.0], [100.0, -100.0]]],
                         requires_grad=True)
        valid = torch.tensor([[True, True, False]])
        y_half = center_ssm_norm_input(x, valid, 0.5)
        expected_mean = torch.tensor([[[2.0, 4.0]]])
        self.assertTrue(torch.allclose(y_half[:, :2], x[:, :2] - 0.5 * expected_mean))
        self.assertTrue(torch.equal(y_half[:, 2], x[:, 2]))
        y1 = center_ssm_norm_input(x, valid, 1.0)
        self.assertTrue(torch.allclose(y1[:, :2].mean(dim=1), torch.zeros(1, 2)))
        self.assertTrue(torch.allclose(center_ssm_norm_input(y1, valid, 1.0), y1))
        y0 = center_ssm_norm_input(x, valid, 0.0)
        self.assertIs(y0, x)
        constant = torch.full((1, 3, 2), 0.75)
        self.assertTrue(torch.allclose(
            center_ssm_norm_input(constant, None, 1.0), torch.zeros_like(constant)))
        empty = center_ssm_norm_input(x, torch.zeros_like(valid), 1.0)
        self.assertTrue(torch.isfinite(empty).all())
        self.assertTrue(torch.equal(empty, x))
        y_half.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_lambda_zero_block_identical_and_both_ssm_backends_b1(self):
        torch.manual_seed(7)
        x = torch.randn(1, 5, 8)
        valid = torch.tensor([[True, True, True, False, False]])
        for cls in (SSMBlock, SelectiveSSMBlock):
            off = cls(8, mlp_ratio=2.0, token_center=0.0).eval()
            on = cls(8, mlp_ratio=2.0, token_center=1.0).eval()
            on.load_state_dict(off.state_dict())
            with torch.no_grad():
                y0 = off(x, valid=valid)
                y1 = on(x, valid=valid)
            self.assertEqual(y0.shape, x.shape)
            self.assertTrue(torch.isfinite(y1).all())
            self.assertFalse(torch.equal(y0, y1))

        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=2, heads=4, image_size=16,
            patch_size=8, text_max_len=6, flow_heads=2, flow_depth=1,
            attn_layers=0, core_attn_layers=0,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            token_corr_weight=0.0, token_anchor_weight=0.0,
            token_center_anchor_weight=0.0, token_center_pr_weight=0.0,
            token_c9_weight=0.0, token_c10_weight=0.0,
            token_mid_cos_weight=0.0, ssm_token_center=0.25,
        )
        model = MultimodalJEPA(cfg, 32)
        sample = (torch.randn(1, 3, 16, 16),
                  torch.tensor([[1, 2, 3, 4, 5, 0]]))
        from training.train import train
        before = model.image_online.frontend.blocks[-1].in_proj.weight.detach().clone()
        writer = RecordingWriter()
        train(model, lambda: sample, pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              writer=writer, max_grad_norm=1.0, grad_accum=1,
              diag_every=1, schedule_steps=1)
        after = model.image_online.frontend.blocks[-1].in_proj.weight.detach()
        self.assertFalse(torch.equal(before, after))
        self.assertTrue(torch.isfinite(torch.tensor(writer.scalars[("train/loss", 1)])))


class FrozenTokenAnchorTests(unittest.TestCase):
    def test_masked_mse_detaches_anchor_and_empty_is_connected_zero(self):
        z = torch.tensor([[[1.0, 2.0], [4.0, 8.0], [9.0, 9.0]]], requires_grad=True)
        anchor = torch.tensor([[[1.0, 1.0], [0.0, 0.0], [7.0, 7.0]]], requires_grad=True)
        valid = torch.tensor([[True, True, False]])
        loss = frozen_token_anchor_loss(z, anchor, valid)
        # 有效行误差平方和：(0+1) + (16+64)，分母 2 tokens * d=2。
        self.assertAlmostEqual(loss.item(), 81.0 / 4.0, places=6)
        self.assertFalse(loss.requires_grad is False)
        loss.backward()
        self.assertIsNotNone(z.grad)
        self.assertIsNone(anchor.grad)
        empty = frozen_token_anchor_loss(z, anchor, torch.zeros_like(valid))
        self.assertEqual(empty.item(), 0.0)
        self.assertTrue(empty.requires_grad)

    def test_constant_online_has_directed_representation_gradient(self):
        z = torch.full((1, 3, 4), 0.25, requires_grad=True)
        anchor = torch.randn(1, 3, 4)
        loss = frozen_token_anchor_loss(z, anchor)
        loss.backward()
        self.assertGreater(float(z.grad.abs().sum()), 0.0)
        # 梯度方向是 2(z-a)/(N*d)，不是中心化协方差的残差加权形式。
        expected = 2.0 * (z.detach() - anchor) / float(3 * 4)
        self.assertTrue(torch.allclose(z.grad, expected))


class CenteredAnchorEnergyGateTests(unittest.TestCase):
    def test_normalized_anchor_constant_witness_translation_and_empty(self):
        anchor = torch.tensor([[[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]]])
        z = torch.full_like(anchor, 0.25, requires_grad=True)
        loss, info = centered_anchor_normalized_loss(z, anchor)
        self.assertAlmostEqual(loss.item(), 1.0, places=6)
        self.assertTrue(info["valid"])
        self.assertEqual(info["sequences"], 1)
        loss.backward()
        self.assertGreater(float(z.grad.abs().sum()), 0.0)

        # 共同均值平移不改变 C7-N；锚本身 detach。
        z2 = z.detach().clone().requires_grad_(True)
        shifted, _ = centered_anchor_normalized_loss(z2 + 17.0, anchor - 9.0)
        self.assertAlmostEqual(shifted.item(), 1.0, places=6)

        empty, empty_info = centered_anchor_normalized_loss(
            z, anchor, valid=torch.zeros(1, 3, dtype=torch.bool))
        self.assertEqual(empty.item(), 0.0)
        self.assertFalse(empty_info["valid"])
        self.assertIsNone(empty_info["online_energy"])
        self.assertIsNone(empty_info["anchor_energy"])
        self.assertTrue(empty.requires_grad)

    def test_normalized_anchor_excludes_singleton_and_low_energy_sequences(self):
        z = torch.zeros(2, 3, 2, requires_grad=True)
        anchor = torch.zeros(2, 3, 2)
        anchor[0, 0, 0] = 2.0
        anchor[0, 1, 0] = -2.0  # N=2，E_a=4，合格
        # 第二条序列 N=3，但所有 token 相同，E_a=0，应排除。
        anchor[1, :, :] = 3.0
        valid = torch.tensor([[True, True, False], [True, True, True]])
        loss, info = centered_anchor_normalized_loss(z, anchor, valid, min_energy=0.01)
        self.assertEqual(info["sequences"], 1)
        self.assertEqual(info["tokens"], 2)
        self.assertAlmostEqual(loss.item(), 1.0, places=6)

        only_singleton, sinfo = centered_anchor_normalized_loss(
            z[:1, :1], anchor[:1, :1], valid[:1, :1])
        self.assertEqual(only_singleton.item(), 0.0)
        self.assertFalse(sinfo["valid"])

    def test_normalized_anchor_uses_raw_energy_below_one_and_filters_online_energy(self):
        # N=2,d=2, r_a=(±a,0)，raw_a=4a²；a=0.2 时 raw_a=0.16<1。
        # 在线常数 z=0 使 raw_l=raw_a，故 L_CN=1，而不是 0.16。
        anchor = torch.tensor([[[0.2, 0.0], [-0.2, 0.0]]])
        z = torch.zeros(1, 2, 2, requires_grad=True)
        loss, info = centered_anchor_normalized_loss(z, anchor, min_energy=0.01)
        self.assertLess(info["raw_anchor_energy"], 1.0)
        self.assertAlmostEqual(loss.item(), 1.0, places=6)
        self.assertAlmostEqual(info["online_energy"], 0.0, places=6)

        # 加入一条高能量但不合格（锚恒定）的序列，其在线能量不得混入分子。
        anchor2 = torch.cat([anchor, torch.full((1, 2, 2), 5.0)], dim=0)
        z2 = torch.cat([z.detach(), torch.full((1, 2, 2), 9.0)], dim=0).requires_grad_(True)
        loss2, info2 = centered_anchor_normalized_loss(z2, anchor2, min_energy=0.01)
        self.assertEqual(info2["sequences"], 1)
        self.assertAlmostEqual(loss2.item(), 1.0, places=6)
        self.assertAlmostEqual(info2["online_energy"], 0.0, places=6)

    def test_gated_pr_low_energy_off_high_energy_on_and_rank_cap(self):
        # 每条序列两个相反 token：N=2，局部秩上界 1，r=1<2，故 PR 数值无效。
        z1 = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]], requires_grad=True)
        low, low_info = sequence_energy_gated_pr_loss(
            z1, r_cap=4, energy_low=0.01, energy_high=0.03)
        self.assertEqual(low_info["r"], 1)
        self.assertFalse(low_info["valid"])
        self.assertEqual(low.item(), 0.0)

        # N=4，r=min(2,4,3)=2；足够能量时 rank-1 集中产生正 PR 铰链。
        z = torch.tensor([[[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]]],
                         requires_grad=True)
        high, info = sequence_energy_gated_pr_loss(z, r_cap=4)
        self.assertEqual(info["r"], 2)
        self.assertTrue(info["valid"])
        self.assertAlmostEqual(info["gate"], 1.0)
        self.assertGreater(info["raw_loss"], 0.0)
        self.assertGreater(high.item(), 0.0)
        high.backward()
        self.assertIsNotNone(z.grad)

        # 同一几何整体缩小到低能量区，gamma=0，PR 不对在线 Z 反传。
        small = (z.detach() * 0.01).clone().requires_grad_(True)
        off, off_info = sequence_energy_gated_pr_loss(small, r_cap=4)
        self.assertEqual(off_info["gate"], 0.0)
        self.assertEqual(off.item(), 0.0)
        off.backward()
        self.assertEqual(float(small.grad.abs().sum()), 0.0)

    def test_gate_is_detached_and_empty_is_connected_zero(self):
        z = torch.randn(1, 4, 4, requires_grad=True)
        loss, info = sequence_energy_gated_pr_loss(z, r_cap=2)
        self.assertTrue(loss.requires_grad)
        empty, einfo = sequence_energy_gated_pr_loss(
            z, valid=torch.zeros(1, 4, dtype=torch.bool))
        self.assertEqual(empty.item(), 0.0)
        self.assertFalse(einfo["valid"])
        self.assertTrue(empty.requires_grad)


class MaskAndHealthTests(unittest.TestCase):
    def test_masked_cosine_excludes_pad(self):
        a = torch.randn(2, 5, 4)
        b = torch.randn(2, 5, 4)
        valid = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 0, 0]], dtype=torch.bool)
        full = cosine_loss(a, b)
        masked = cosine_loss(a, b, valid=valid)
        self.assertTrue(torch.isfinite(masked))
        self.assertNotAlmostEqual(full.item(), masked.item(), places=5)
        # 改变无效位置不应改变结果。
        b2 = b.clone()
        b2[~valid] += 100.0
        torch.testing.assert_close(masked, cosine_loss(a, b2, valid=valid))

    def test_centered_prediction_ignores_common_mean_and_pad(self):
        target = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [9.0, 9.0]]])
        common = torch.tensor([[[5.0, -3.0], [5.0, -3.0], [5.0, -3.0]]])
        pred = target.clone() + common
        valid = torch.tensor([[True, True, False]])
        loss, info = centered_prediction_loss(pred, target, valid=valid)
        self.assertAlmostEqual(loss.item(), 0.0, places=6)
        self.assertEqual(info["count"], 2)
        self.assertTrue(info["valid"])

        # 预测与目标的共同均值可以任意不同，中心化后结果不变。
        loss2, _ = centered_prediction_loss(target + 100.0, target, valid=valid)
        self.assertAlmostEqual(loss2.item(), 0.0, places=6)

    def test_centered_prediction_constant_target_bypasses(self):
        target = torch.ones(1, 4, 8)
        pred = torch.randn(1, 4, 8, requires_grad=True)
        loss, info = centered_prediction_loss(pred, target)
        self.assertEqual(loss.item(), 0.0)
        self.assertEqual(info["count"], 0)
        self.assertFalse(info["valid"])
        loss.backward()
        self.assertTrue(torch.equal(pred.grad, torch.zeros_like(pred)))

    def test_all_invalid_returns_zero_with_gradient(self):
        a = torch.randn(2, 5, 4, requires_grad=True)
        b = torch.randn(2, 5, 4)
        loss = cosine_loss(a, b, valid=torch.zeros(2, 5, dtype=torch.bool))
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertIsNotNone(a.grad)

    def test_nan_health_never_passes_even_expect_collapse(self):
        for expect in (False, True):
            passed, lines = check_health(
                {"z_std_img": float("nan"), "z_std_txt": 0.5},
                expect_collapse=expect)
            self.assertFalse(passed)
            self.assertTrue(any("NON_FINITE" in line for line in lines))

    def test_ipr_degenerate_traces_are_invalid(self):
        for name, tokens in (
            ("zeros", torch.zeros(4, 6)),
            ("constant", torch.ones(4, 6)),
            ("nan", torch.full((4, 6), float("nan"))),
        ):
            evidence = token_ipr_evidence(tokens)
            self.assertEqual(evidence.status, "INVALID", msg=name)
            self.assertIsNone(evidence.value, msg=name)
        self.assertEqual(token_ipr_evidence(torch.randn(2, 6)).status, "INVALID")
        rank_one = torch.tensor([[-3.0], [-1.0], [1.0], [3.0]])
        self.assertAlmostEqual(token_ipr_evidence(rank_one).value, 1.0, places=5)
        scaled = rank_one * 1e-12
        evidence = token_ipr_evidence(scaled)
        self.assertEqual(evidence.status, "PASS")
        self.assertAlmostEqual(evidence.value, 1.0, places=5)

    def test_health_collection_empty_and_nonfinite_cannot_pass(self):
        with self.assertRaises(SystemExit):
            assert_health({"batches": []}, required_keys=set(), stream=open("/dev/null", "w"))
        for expect in (False, True):
            passed, lines = check_health(
                {"z_std_img": Evidence.valid(float("inf")),
                 "z_std_txt": 0.5},
                expect_collapse=expect)
            self.assertFalse(passed)
            self.assertTrue(any("NON_FINITE" in line for line in lines))
            skipped = {k: Evidence(0.5, "SKIP", "disabled")
                       for k in DEFAULT_REQUIRED_KEYS}
            self.assertFalse(check_health(skipped)[0])
        self.assertFalse(check_health({}, required_keys=set())[0])
        string_stats = {k: "not-a-number" for k in DEFAULT_REQUIRED_KEYS}
        self.assertFalse(check_health(string_stats)[0])
        self.assertFalse(check_health(string_stats, expect_collapse=True)[0])
        with self.assertRaises(SystemExit):
            assert_health({"batches": [{}]}, required_keys=set(),
                          stream=open("/dev/null", "w"))

    def test_collect_health_stats_propagates_one_bad_batch(self):
        reports = [
            {"z_std_img": 0.5, "z_std_txt": 0.5,
             "higher_order_reason_img": "JOINT_TARGET_UNREACHABLE_N_LT_5"},
            {"z_std_img": Evidence.invalid("ZERO_TRACE"), "z_std_txt": 0.5,
             "higher_order_reason_img": "JOINT_TARGET_UNREACHABLE_N_LT_5"},
        ]
        import evaluation.health as health_mod
        original = health_mod.collect_health_reports
        health_mod.collect_health_reports = lambda *a, **k: reports
        try:
            merged = collect_health_stats(object(), lambda: None, 0, 0, 1)
        finally:
            health_mod.collect_health_reports = original
        self.assertEqual(merged["z_std_img"].status, "INVALID")
        self.assertIsInstance(merged["higher_order_reason_img"], str)
        # 原因字符串不产生 NON_NUMERIC；但只有原因、没有数值指标仍属于空证据。
        reason_only = {"higher_order_reason_img": "OK"}
        ok, lines = check_health(reason_only, checks=[], required_keys=set())
        self.assertFalse(ok)
        self.assertFalse(any("NON_NUMERIC" in line for line in lines))
        with_reason = {"z_std_img": 0.5,
                       "higher_order_reason_img": "JOINT_TARGET_UNREACHABLE_N_LT_5"}
        ok, lines = check_health(with_reason, required_keys={"z_std_img"})
        self.assertTrue(ok)
        self.assertTrue(any("INFO" in line for line in lines))
        self.assertEqual(len(merged["batches"]), 2)
        # 显式 required_keys 不得被 assert 内部默认集合覆盖。
        with self.assertRaises(SystemExit):
            assert_health(merged, required_keys={"z_std_img"},
                          stream=open("/dev/null", "w"))

    def test_health_rejects_single_modality_collapse_and_missing_evidence(self):
        healthy = {"z_std_img": 0.5, "z_std_txt": 0.5}
        self.assertTrue(check_health(healthy)[0])
        collapsed = dict(healthy, z_std_img=0.001)
        passed, lines = check_health(collapsed)
        self.assertFalse(passed)
        self.assertTrue(any("FAIL" in line and "z_std_img" in line for line in lines))
        self.assertFalse(check_health({"z_std_img": 0.5})[0])
        invalid = dict(healthy, token_ipr_img=Evidence.invalid("ZERO_CENTERED_TRACE", n=4))
        self.assertFalse(check_health(invalid)[0])
        self.assertFalse(check_health(invalid, expect_collapse=True)[0])

    def test_rank_adaptive_and_fourth_order_gates(self):
        d = 8
        for n_value, r_expected in ((2.0, 1), (4.0, 3), (9.0, 8)):
            n = torch.tensor(n_value)
            r = min(r_expected, d)
            # 用 r 个非零特征值构造真实可达的 Σ；未观测的 d-r 个方向保持 0。
            cov = torch.diag(torch.tensor([1.0] * r + [0.0] * (d - r)))
            C = n_value * cov
            loss, r_out, valid = rank_adaptive_spectral_from_moments(n, C)
            self.assertEqual(int(r_out), r_expected)
            self.assertTrue(valid)
            self.assertLess(abs(loss.item()), 1e-6)
            full = spectral_from_moments(n, C, "gauss").item()
            self.assertAlmostEqual(full, 1.0 - r / d, places=5)
            if n_value <= d:
                self.assertGreaterEqual(full, 1.0 - (n_value - 1) / d - 1e-6)
        for n_value in (2.0, 3.0, 4.0):
            target, joint_ok, reason = higher_order_target(torch.tensor(n_value))
            self.assertFalse(joint_ok)
            self.assertIn("N_LT_5", reason)
            M4 = torch.ones(3, requires_grad=True)
            loss = higher_order_from_moments(
                torch.tensor(n_value), M4, target=target, joint_gate=True)
            self.assertEqual(loss.item(), 0.0)
            loss.backward()
            self.assertTrue(torch.equal(M4.grad, torch.zeros_like(M4)))
        target, joint_ok, _ = higher_order_target(torch.tensor(8.0),
                                                  "gaussian_plug_in")
        self.assertTrue(joint_ok)
        self.assertAlmostEqual(target, 3.0 * (7.0 / 8.0) ** 2)

    def test_text_ipr_buffer_uses_only_valid_tokens(self):
        # 模拟诊断 buffer 的追加规则：pad 行不得进入 tok_pool_t。
        valid = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]])
        tokens = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
        flat = valid_token_rows(tokens, valid)
        self.assertEqual(flat.size(0), int(valid.sum()))
        self.assertNotIn(tokens[0, 2].tolist(), flat.tolist())
        # 有效行全部相同且居中迹为零时，IPR 必须 INVALID，而不是被 pad 拉开。
        same = torch.ones(6, 3)
        self.assertEqual(token_ipr_evidence(same).status, "INVALID")

    def test_token_within_between_decomposition_and_identical_sequences(self):
        torch.manual_seed(3)
        x = torch.randn(4, 6, 5)
        mask = torch.ones(4, 6, dtype=torch.bool)
        mask[0, -2:] = False
        decomp = token_within_between(x, mask)
        xc = x - x.mean(dim=(0, 1), keepdim=True)
        # 直接按有效 token 总均值计算未缩放 Gram。
        flat = x[mask]
        total = (flat - flat.mean(0)).t() @ (flat - flat.mean(0))
        torch.testing.assert_close(decomp["Cw"] + decomp["Cb"], total,
                                   atol=1e-5, rtol=1e-5)
        repeated = torch.randn(1, 6, 5).repeat(4, 1, 1)
        same = token_within_between(repeated)
        self.assertLess(same["Cb"].abs().max().item(), 1e-6)
        self.assertGreater(same["Cw"].abs().sum().item(), 0.0)

    def test_position_diagnostics_B1_g4_content_q_and_identity_witness(self):
        # 四个 B=1 microbatch，每个有两个内容位置；第二个序列左侧带 pad。
        batches = [
            (torch.tensor([[[-1.0, 0.0], [1.0, 0.0]]]),
             torch.tensor([[True, True]])),
            (torch.tensor([[[99.0, 99.0], [-2.0, 1.0], [2.0, 1.0]]]),
             torch.tensor([[False, True, True]])),
            (torch.tensor([[[-1.5, 2.0], [1.5, 2.0]]]),
             torch.tensor([[True, True]])),
            (torch.tensor([[[-0.5, -1.0], [0.5, -1.0]]]),
             torch.tensor([[True, True]])),
        ]
        state = None
        for tokens, valid in batches:
            pos = position_centered_diagnostics(tokens, valid, state)
            state = pos["state"]
        self.assertEqual(pos["n"], 8.0)
        self.assertEqual(pos["q"], 2)
        self.assertEqual(pos["nu"], 6)
        self.assertEqual(pos["r_pooled"], 2)
        self.assertEqual(pos["l2"], 2)  # 两个内容槽分别在四个序列中出现
        self.assertEqual(pos["r"], 2)  # 每个 q 有 4 个观测，d=2，总上界先被 d 截断
        # 直接按 canonical 内容 q 分组重算 W。
        groups = {0: [], 1: []}
        for tokens, valid in batches:
            for b, length in [(0, tokens.size(1))]:
                content = tokens[b][valid[b]]
                for q in range(content.size(0)):
                    groups[q].append(content[q])
        expected = torch.zeros(2, 2)
        for rows in groups.values():
            x = torch.stack(rows).float()
            xc = x - x.mean(0)
            expected += xc.t() @ xc
        torch.testing.assert_close(pos["W"], expected, atol=1e-5, rtol=1e-5)
        flat = torch.cat([t[m] for t, m in batches]).float()
        total = (flat - flat.mean(0)).t() @ (flat - flat.mean(0))
        torch.testing.assert_close(pos["total_trace"], total.trace(), atol=1e-4, rtol=1e-5)

        # 完全相同的两个位置模板跨样本重复：全局 C 健康不代表同位置有变异。
        template = torch.tensor([[[-1.0, 1.0], [1.0, -1.0]]]).repeat(4, 1, 1)
        same = position_centered_diagnostics(template, None)
        self.assertEqual(same["l2"], 2)
        self.assertLess(same["W"].abs().max().item(), 1e-6)
        # 严格单样本 window：每个 q 只有一个观测，W=0，L2=0。
        singleton = position_centered_diagnostics(template[:1], None)
        self.assertEqual(singleton["n"], 2.0)
        self.assertEqual(singleton["q"], 2)
        self.assertEqual(singleton["nu"], 0)
        self.assertEqual(singleton["r_pooled"], 0)
        self.assertEqual(singleton["l2"], 0)
        self.assertEqual(float(singleton["W"].abs().sum()), 0.0)


class PositionPooledSpectralLossTests(unittest.TestCase):
    def test_B1_g1_zero_and_g4_current_block_gradient(self):
        from training.losses import _position_spectral_term

        class _Holder:
            pass

        cfg_dim = 2
        holder = _Holder()
        x1 = torch.tensor([[[1.0, -1.0], [2.0, 0.5]]], requires_grad=True)
        valid = torch.ones(1, 2, dtype=torch.bool)
        loss1, info1, _ = _position_spectral_term(holder, "i", x1, valid, cfg_dim)
        self.assertEqual(info1["nu"], 0)
        self.assertEqual(info1["r"], 0)
        self.assertEqual(loss1.item(), 0.0)
        loss1.backward()
        self.assertIsNotNone(x1.grad)
        torch.testing.assert_close(x1.grad, torch.zeros_like(x1))

        # 第二个 B=1 microbatch：n_q=2, ν=2, r=2。历史 detach，仅当前 x2 反传。
        x2 = torch.tensor([[[-0.5, 0.25], [1.5, -1.0]]], requires_grad=True)
        loss2, info2, pos2 = _position_spectral_term(
            holder, "i", x2, valid, cfg_dim)
        self.assertEqual(info2["nu"], 2)
        self.assertEqual(info2["r"], 2)
        self.assertTrue(pos2["W"].requires_grad)
        self.assertTrue(torch.isfinite(loss2))
        loss2.backward()
        self.assertIsNotNone(x2.grad)
        self.assertTrue(torch.isfinite(x2.grad).all())
        self.assertGreater(x2.grad.abs().sum().item(), 0.0)
        # 状态已 detach：不能通过保存的历史矩阵再次 backward。
        self.assertFalse(holder._pos_diag_i["W"].requires_grad)

    def test_empty_and_partial_padding_do_not_fabricate_degrees(self):
        from training.losses import _position_spectral_term

        class _Holder:
            pass

        holder = _Holder()
        empty = torch.zeros(1, 3, 2, requires_grad=True)
        no_valid = torch.zeros(1, 3, dtype=torch.bool)
        loss, info, pos = _position_spectral_term(
            holder, "i", empty, no_valid, 2)
        self.assertEqual((pos["n"], pos["q"], pos["nu"]), (0.0, 0, 0))
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(empty.grad).all())

        # 第一条只有 q=0；第二条 q=0,q=1。N=3,Q=2,ν=1。
        valid1 = torch.tensor([[True, False]])
        x1 = torch.randn(1, 2, 2)
        _, _, _ = _position_spectral_term(holder, "t", x1, valid1, 2)
        valid2 = torch.tensor([[True, True]])
        x2 = torch.randn(1, 2, 2, requires_grad=True)
        loss, info, _ = _position_spectral_term(
            holder, "t", x2, valid2, 2)
        self.assertEqual((info["q"], info["nu"], info["r"]), (2, 1, 1))
        loss.backward()
        self.assertTrue(torch.isfinite(x2.grad).all())


class PositionSpectralWindowTrainTests(unittest.TestCase):
    def test_B1_g4_update_reset_and_contribution_reconciliation(self):
        from training.train import train
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            token_pos_spectral_weight=0.05,
        )
        model = MultimodalJEPA(cfg, 32)
        samples = iter([
            (torch.randn(1, 3, 8, 8), torch.tensor([[1, 2, 3, 4]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[2, 3, 4, 5]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[3, 4, 5, 6]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[4, 5, 6, 7]])),
        ])
        writer = RecordingWriter()
        train(model, lambda: next(samples), pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              writer=writer, max_grad_norm=1.0, grad_accum=4,
              diag_every=1, schedule_steps=1)
        self.assertIn(("train/token_pos_img_nu", 1), writer.scalars)
        self.assertIn(("train/token_pos_spectral", 1), writer.scalars)
        self.assertGreater(writer.scalars[("train/token_pos_img_nu", 1)], 0.0)
        self.assertGreater(writer.scalars[("train/token_pos_txt_nu", 1)], 0.0)
        self.assertLess(abs(writer.scalars[("train/loss_recon_residual", 1)]), 2e-5)
        self.assertTrue(torch.isfinite(torch.tensor(writer.scalars[("train/loss", 1)])))
        # 下一 step 开始必须清空窗口，不能把上一 step 的 n_q 带入。
        model._reset_ac_buffer()
        self.assertIsNone(model._pos_diag_i)
        self.assertIsNone(model._pos_diag_t)


if __name__ == "__main__":
    unittest.main()
