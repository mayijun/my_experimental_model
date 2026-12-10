import unittest

import torch

from dev.probe_rank_causal import (
    SpectralTransform,
    all_mask_query,
    fit_spectrum,
    moments_add,
    moments_init,
    moments_result,
    resized_quantiles,
    target_lambda,
)


class RankCausalTransformTests(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(186)
        self.rows = torch.randn(64, 8, generator=g)
        self.fit = fit_spectrum(self.rows)
        self.other = fit_spectrum(torch.randn(64, 8, generator=g) * 2)

    def test_identity_is_exact_and_trace_scaling_changes_total(self):
        tr = SpectralTransform("identity", self.fit)
        out = tr.apply_rows(torch.zeros(1), self.rows)
        torch.testing.assert_close(out, self.rows, atol=0, rtol=0)
        target = target_lambda("trace_match", self.fit, self.other)
        self.assertAlmostEqual(float(target.sum()), self.other["trace"], places=3)

    def test_shape_targets_preserve_trace_and_topflatten_reduces_top_eigs(self):
        for mode in ("topflatten", "weakboost", "target_eigenvalues"):
            with self.subTest(mode=mode):
                target = target_lambda(mode, self.fit, self.other)
                self.assertAlmostEqual(float(target.sum()), self.fit["trace"], places=3)
        flat = target_lambda("topflatten", self.fit, self.other, top_k=4)
        lam = self.fit["lam"]
        self.assertLessEqual(float(flat[-1]), float(lam[-1]) + 1e-4)

    def test_resized_quantiles_shape(self):
        x = torch.arange(4.0)
        y = resized_quantiles(x, 8)
        self.assertEqual(y.numel(), 8)
        self.assertEqual(float(y[0]), 0.0)
        self.assertEqual(float(y[-1]), 3.0)

    def test_random_direction_preserves_row_norm_and_matches_rms(self):
        tr = SpectralTransform("random_direction", self.fit, self.other)
        rms = torch.full((self.rows.size(0),), 0.1)
        tr.random_delta_rms = rms
        out = tr.apply_rows(torch.zeros(1), self.rows)
        delta = out - self.rows
        self.assertGreater(float(delta.norm()), 1e-3)
        mu = self.fit["mu"]
        torch.testing.assert_close((out - mu).norm(dim=-1),
                                   (self.rows - mu).norm(dim=-1),
                                   atol=1e-4, rtol=1e-4)
        actual = delta.square().mean(-1).sqrt()
        torch.testing.assert_close(actual, rms, atol=1e-5, rtol=1e-5)

    def test_null_noise_is_identity_without_rms(self):
        tr = SpectralTransform("null_noise", self.fit, self.other)
        out = tr.apply_rows(torch.zeros(1), self.rows)
        torch.testing.assert_close(out, self.rows, atol=0, rtol=0)

    def test_weakboost_changes_positive_eigenvalues_when_n_smaller_than_d(self):
        rows = torch.randn(12, 32, generator=torch.Generator().manual_seed(7))
        fit = fit_spectrum(rows)
        self.assertLess(fit["positive_count"], 16)
        target = target_lambda("weakboost", fit)
        self.assertGreater(float((target - fit["lam"]).abs().sum()), 0.0)
        tr = SpectralTransform("weakboost", fit)
        out = tr.apply_rows(torch.zeros(1), rows)
        self.assertGreater(float((out - rows).norm()), 1e-4)

    def test_row_energy_match_preserves_centered_row_norms(self):
        tr = SpectralTransform("topflatten_rowenergy", self.fit, self.other)
        out = tr.apply_rows(torch.zeros(1), self.rows)
        mu = self.fit["mu"]
        torch.testing.assert_close((out - mu).norm(dim=-1),
                                   (self.rows - mu).norm(dim=-1),
                                   atol=1e-4, rtol=1e-4)
        self.assertGreater(float((out - self.rows).norm()), 1e-4)

    def test_all_mask_hides_valid_but_not_padding(self):
        ids = torch.tensor([[5, 9, 10, 3, 3]])
        valid = ids != 3
        out = all_mask_query(ids, valid, 4)
        self.assertEqual(out.tolist(), [[4, 4, 4, 3, 3]])

    def test_moments_result_matches_direct_covariance(self):
        x = torch.randn(20, 6, dtype=torch.float64)
        m = moments_init(6, x.device)
        moments_add(m, x[:7])
        moments_add(m, x[7:])
        result = moments_result(m)
        direct = torch.cov(x.t(), correction=0)
        self.assertAlmostEqual(result["total_trace"], float(direct.trace()), places=4)
        self.assertAlmostEqual(result["mean_vector_sq_over_d"],
                               float(x.mean(0).square().mean()), places=5)


if __name__ == "__main__":
    unittest.main()
