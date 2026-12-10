import unittest

import torch

from dev.probe_window_objective_gradients import (
    compare_block,
    compare_window,
    gradient_metrics,
)
from model.cumulative_memory import aggregate, spectral_from_moments


class WindowObjectiveGradientTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(173)
        self.rows = [torch.randn(n, 4, dtype=torch.float64)
                     for n in (3, 5, 2, 4)]

    def test_last_block_prefix_and_final_are_identical(self):
        for kind in ("gauss", "escape"):
            with self.subTest(kind=kind):
                out = compare_block(self.rows, 3, kind)
                metrics = gradient_metrics(out["grad_prefix"], out["grad_final"])
                self.assertTrue(torch.equal(out["grad_prefix"], out["grad_final"]))
                self.assertEqual(out["loss_prefix"], out["loss_final"])
                self.assertEqual(out["n_prefix"], out["n_final"])
                self.assertAlmostEqual(metrics["cosine"], 1.0, places=7)
                self.assertLess(metrics["relative_l2"], 1e-6)

    def test_final_gradient_matches_direct_pooled_covariance(self):
        # k=1 has both prior and later blocks, so it exercises both Chan terms.
        out = compare_block(self.rows, 1, "gauss")
        z = self.rows[1].detach().clone().requires_grad_(True)
        all_rows = [x.detach() for x in self.rows]
        all_rows[1] = z
        pooled = torch.cat(all_rows, dim=0)
        n, _mu, C, _m3, _m4 = aggregate(pooled)
        direct = spectral_from_moments(n, C, "gauss")
        expected = torch.autograd.grad(direct, z)[0]
        # aggregate deliberately accumulates moments in fp32 even for f64 rows.
        self.assertLess(
            float((out["grad_final"] - expected).abs().max()), 1e-5)
        self.assertLess(abs(out["loss_final"] - float(direct.detach())), 1e-6)

    def test_joint_final_loss_matches_pooled_and_metrics_finite(self):
        joint = compare_window(self.rows, "gauss")
        self.assertGreater(joint["prefix_grad_norm"], 0.0)
        self.assertGreater(joint["final_grad_norm"], 0.0)
        self.assertIsNotNone(joint["cosine"])
        self.assertGreaterEqual(joint["cosine"], -1.000001)
        self.assertLessEqual(joint["cosine"], 1.000001)
        self.assertGreaterEqual(joint["relative_l2"], 0.0)
        self.assertAlmostEqual(joint["n_final"], 14.0)

    def test_metrics_zero_and_nonfinite_guards(self):
        z = torch.ones(2, 3)
        same = gradient_metrics(z, z)
        self.assertAlmostEqual(same["cosine"], 1.0, places=12)
        self.assertLess(same["relative_l2"], 1e-12)
        zero = gradient_metrics(torch.zeros_like(z), z)
        self.assertIsNone(zero["cosine"])
        self.assertIsNone(zero["final_over_prefix_norm_ratio"])


if __name__ == "__main__":
    unittest.main()
