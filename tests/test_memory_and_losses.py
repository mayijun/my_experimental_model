import unittest

import torch

from model.config import build_config
from model.cumulative_memory import (
    CumulativeMemoryBank,
    aggregate,
    chan_merge_higher,
)
from training.losses import cosine_loss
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
