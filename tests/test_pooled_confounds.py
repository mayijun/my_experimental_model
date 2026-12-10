import unittest

import torch

from dev.probe_pooled_confounds import (
    apply_length,
    fit_length_coefficients,
    remove_random_subspace,
    remove_top_principal,
    retrieval,
    spectrum,
)


class PooledConfoundTests(unittest.TestCase):
    def test_length_fit_recovers_linear_coordinates(self):
        torch.manual_seed(7)
        x = torch.randn(12, 5)
        lengths = torch.arange(8.0, 20.0)
        # Add an exact affine length component before fitting.
        beta = torch.randn(2, 5)
        z = (lengths - lengths.mean()) / lengths.std(unbiased=False)
        x = x + torch.ones_like(z)[:, None] * beta[0] + z[:, None] * beta[1]
        fit = fit_length_coefficients(x, lengths)
        residual = apply_length(x, lengths, fit)
        # OLS residual is orthogonal to [1,z], so fitted values remove the
        # length-row projection without requiring exact recovery of beta.
        self.assertLess(float(residual.mean(0).norm()), 1e-4)
        zc = z - z.mean()
        self.assertLess(float((residual * zc[:, None]).sum(0).norm()), 2e-4)

    def test_principal_and_random_removal_reduce_projected_energy(self):
        torch.manual_seed(11)
        ref = torch.randn(16, 8)
        x = torch.randn(6, 8)
        top = remove_top_principal(x, ref, k=2)
        rand = remove_random_subspace(x, 8, k=2)
        self.assertEqual(top.shape, x.shape)
        self.assertEqual(rand.shape, x.shape)
        self.assertLessEqual(float(top.square().sum()), float(x.square().sum()) + 1e-4)
        self.assertLessEqual(float(rand.square().sum()), float(x.square().sum()) + 1e-4)

    def test_retrieval_identity_and_spectrum_rank_cap(self):
        x = torch.eye(4)
        rec = retrieval(x, x)
        self.assertEqual(rec["i2t_top1"], 1.0)
        self.assertEqual(rec["t2i_top1"], 1.0)
        spec = spectrum(x)
        self.assertLessEqual(spec["rank99"], 3)


if __name__ == "__main__":
    unittest.main()
