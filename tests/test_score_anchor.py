import unittest

import torch

from model.flow import VelocityField, score_anchor_loss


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
        score = lambda x, s: -x / (
            2.0 + s.view(-1, *([1] * (x.ndim - 1))) ** 2
        )
        loss_vector = score_anchor_loss(z, score, sigma)
        self.assertTrue(torch.isfinite(loss_vector))
        scalar_loss = score_anchor_loss(z, score, 0.1)
        self.assertNotEqual(loss_vector.item(), scalar_loss.item())

    def test_vector_sigma_with_real_velocity_score_head(self):
        torch.manual_seed(0)
        velocity = VelocityField(dim=8, depth=1, heads=2, score_enabled=True)
        z = torch.randn(4, 3, 8, requires_grad=True)
        sigma = torch.tensor([0.01, 0.05, 0.1, 0.2])
        loss = score_anchor_loss(z, velocity.score, sigma)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_time_and_sigma_condition_encoders_are_independent(self):
        torch.manual_seed(0)
        velocity = VelocityField(dim=8, depth=1, heads=2, score_enabled=True).eval()
        z = torch.randn(2, 3, 8)
        t = torch.tensor([0.1, 0.9])
        sigma = torch.tensor([0.01, 0.4])
        with torch.no_grad():
            s1 = velocity.score(z, sigma)
            s2 = velocity.score(z, sigma + 0.05)
            v1 = velocity(z, t)
            v2 = velocity(z, t + 0.05)
        self.assertFalse(torch.allclose(s1, s2))
        self.assertFalse(torch.allclose(v1, v2))

        # 直接校验条件嵌入入口：score 不读取 time_embed，速度不读取 sigma_embed。
        captured = {}
        original_trunk = velocity._trunk

        def recording_trunk(x, condition_embedding, c=None):
            captured["cond"] = condition_embedding
            return original_trunk(x, condition_embedding, c)

        velocity._trunk = recording_trunk
        with torch.no_grad():
            velocity.score(z, sigma)
            expected_sigma = velocity.sigma_embed(sigma)
            torch.testing.assert_close(captured["cond"], expected_sigma)
            velocity(z, t)
            expected_time = velocity.time_embed(t)
            torch.testing.assert_close(captured["cond"], expected_time)

    def test_sigma_embed_gets_grad_and_shared_trunk_is_shared(self):
        torch.manual_seed(0)
        velocity = VelocityField(dim=8, depth=1, heads=2, score_enabled=True)
        z = torch.randn(1, 3, 8, requires_grad=True)
        sigma = torch.tensor([0.1])
        loss = velocity.score(z, sigma).square().mean()
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in velocity.sigma_embed.parameters()))
        self.assertTrue(all(p.grad is None for p in velocity.time_embed.parameters()))
        self.assertTrue(any(p.grad is not None for p in velocity.blocks.parameters()))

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
