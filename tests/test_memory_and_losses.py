import copy
import unittest

import torch
import torch.nn.functional as F

from model.config import build_config
from model.decoder import TextDecoder
from model.jepa import MultimodalJEPA
from training.losses import text_reconstruction_loss
from model.cumulative_memory import (
    CumulativeMemoryBank,
    aggregate,
    chan_merge_higher,
    higher_order_from_moments,
    spectral_from_moments,
)
from training.losses import cosine_loss, covariance_rank_diagnostics
from evaluation.health import check_health


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.cfg = build_config("tiny", mbar_ema_fast_alpha=0.1,
                                mbar_ema_slow_alpha=0.01)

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

    def test_legacy_ema_state_is_completed_before_observe(self):
        bank = CumulativeMemoryBank(self.cfg)
        old = {
            "image::align::ema_n": torch.tensor(2.0),
            "image::align::ema_mu": torch.zeros(3),
            "image::align::ema_C": torch.eye(3),
        }
        bank.load_state_dict(old)
        ent = bank._entries[("image", "align")]
        for scale in ("window", "ema_fast", "ema_slow", "calib"):
            for suffix in ("n", "mu", "C", "M3", "M4"):
                self.assertIn(f"{scale}_{suffix}", ent)
        bank.observe("image", "align", torch.randn(2, 3))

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
            score_enabled=False, spectral_weight=0.0, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0, uniformity_weight=0.0,
            gram_anchor_weight=0.0, cls_readout_weight=0.0,
        )
        model = MultimodalJEPA(cfg, 11)
        model.train()
        torch.manual_seed(11)
        for microbatch in range(1, 4):
            img = torch.randn(1, 3, 16, 16)
            txt = torch.tensor([[1, 4, 5, 2]])
            _loss, _parts, stats = model(
                img, txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            )
            self.assertIn("txt_pad_frac", stats)
            self.assertAlmostEqual(
                stats["txt_nonpad_frac"].item(), 4.0 / 4.0)
            self.assertEqual(stats["txt_len_mean"].item(), 4.0)
            if microbatch == 1:
                self.assertNotIn("align_std", stats)
                self.assertNotIn("pooled_std_img", stats)
                self.assertNotIn("readout_cos_img", stats)
                self.assertNotIn("token_ipr_img", stats)
            elif microbatch == 2:
                self.assertIn("align_std", stats)
                self.assertIn("pooled_std_img", stats)
                self.assertIn("readout_cos_img", stats)
                self.assertNotIn("token_ipr_img", stats)
            else:
                self.assertIn("token_ipr_img", stats)
                self.assertIn("token_ipr_txt", stats)


class RecordingWriter:
    def __init__(self):
        self.scalars = {}

    def add_scalar(self, tag, value, step):
        self.scalars[(tag, int(step))] = float(value)


class TrainLoopDiagnosticsTests(unittest.TestCase):
    def test_window_contributions_group_norms_and_text_stats(self):
        from training.train import train

        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, flow_heads=2, flow_depth=1, psi_enabled=False,
            anchor_frozen=False, cross_mask=False, flow_enabled=False,
            score_enabled=False, spectral_weight=0.0, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            uniformity_weight=0.0, cls_readout_weight=0.0,
            curriculum_enabled=False, pac_enabled=False,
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
              max_grad_norm=1e-6, grad_accum=2, diag_every=1)
        value = lambda tag: writer.scalars[(tag, 1)]
        self.assertAlmostEqual(value("train/txt_nonpad_tokens"), 6.0)
        self.assertAlmostEqual(value("train/txt_nonpad_frac"), 6.0 / 8.0)
        self.assertAlmostEqual(value("train/txt_len_min"), 2.0)
        self.assertAlmostEqual(value("train/txt_len_max"), 4.0)
        self.assertAlmostEqual(value("data/source_frac/coco"), 1.0)
        self.assertEqual(value("train/grad_clipped"), 1.0)
        self.assertAlmostEqual(value("train/grad_norm_group0"),
                               value("train/grad_norm"), places=5)
        self.assertGreater(value("train/grad_norm"), 1.0)
        self.assertLess(abs(value("train/loss_recon_residual")), 2e-5)
        self.assertIn(("train/loss_contrib_recon", 1), writer.scalars)
        self.assertIn(("train/lr_group0", 1), writer.scalars)


class LossContributionTests(unittest.TestCase):
    def test_detached_weighted_contributions_reconcile_with_total(self):
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, flow_heads=2, flow_depth=1, psi_enabled=True,
            anchor_frozen=False, cross_mask=True, flow_enabled=False,
            score_enabled=False, spectral_weight=0.3, token_spectral_weight=0.3,
            escape_loss_weight=0.5, higher_order_weight=0.1,
            uniformity_weight=0.1, readout_unif_weight=0.2,
            pair_readout_align_weight=0.1, cls_readout_weight=0.3,
            curriculum_enabled=True, curriculum_s1_end=0.0,
            curriculum_s3_start=0.0,
        )
        model = MultimodalJEPA(cfg, 11)
        model.train()
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 4, 5, 2]])
        total, _parts, _stats, contrib = model(
            img, txt, pad_id=0, mask_id=10, step=10, total_steps=10,
            return_contrib=True,
        )
        self.assertTrue(contrib)
        self.assertTrue(all(not v.requires_grad for v in contrib.values()))
        torch.testing.assert_close(
            sum(contrib.values()), total.detach(), atol=2e-5, rtol=2e-5)
        # 课程已到 S3，psi_gen 的贡献必须包含实际 gate 与权重，而非原始值。
        self.assertIn("loss_contrib_psi_gen", contrib)
        self.assertIn("loss_contrib_token_spectral", contrib)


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
                {"align_std": float("nan")}, expect_collapse=expect)
            self.assertFalse(passed)
            self.assertTrue(any("非有限值" in line for line in lines))


if __name__ == "__main__":
    unittest.main()
