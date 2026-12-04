import unittest

import torch

from model.flow import score_anchor_loss


class ScoreAnchorScaleTests(unittest.TestCase):
    def test_noisy_gaussian_zero_is_c_one_after_scaling(self):
        for c in (1.0, 2.0):
            z = torch.randn(16, 8, requires_grad=True)
            sigma = 0.1
            score = lambda x, s: -x / (c + s * s)
            loss = score_anchor_loss(z, score, sigma)
            if c == 1.0:
                self.assertLess(loss.item(), 1e-12)
            else:
                self.assertGreater(loss.item(), 0.0)

        z = torch.randn(16, 8)
        old_zero_c = 1.0 - 0.1 ** 2
        score = lambda x, s: -x / (old_zero_c + s * s)
        self.assertGreater(score_anchor_loss(z, score, 0.1).item(), 0.0)

    def test_vector_sigma_batch_broadcasts_like_per_sample_values(self):
        z = torch.randn(4, 3)
        sigma = torch.tensor([0.0, 0.1, 0.2, 0.3])
        score = lambda x, s: -x / (2.0 + s.view(-1, 1, 1) ** 2)
        loss_vector = score_anchor_loss(z, score, sigma)
        self.assertTrue(torch.isfinite(loss_vector))
        scalar_loss = score_anchor_loss(z, score, 0.1)
        self.assertNotEqual(loss_vector.item(), scalar_loss.item())

    def test_vector_sigma_with_real_velocity_score_head(self):
        from model.flow import VelocityField

        torch.manual_seed(0)
        velocity = VelocityField(dim=8, depth=1, heads=2, score_enabled=True)
        z = torch.randn(4, 3, 8, requires_grad=True)
        sigma = torch.tensor([0.01, 0.05, 0.1, 0.2])
        loss = score_anchor_loss(z, velocity.score, sigma)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_sigma_zero_matches_unscaled_and_detaches_score(self):
        z = torch.randn(4, 3, requires_grad=True)
        calls = []
        score_param = torch.nn.Parameter(torch.tensor(2.0))

        def score(x, sigma):
            calls.append(sigma)
            return x * score_param

        loss = score_anchor_loss(z, score, 0.0)
        expected = (z + z * score_param.detach()).pow(2).mean()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertIsNotNone(z.grad)
        self.assertIsNone(score_param.grad)
        self.assertEqual(calls, [0.0])


if __name__ == "__main__":
    unittest.main()
