import unittest

import torch

from model.config import build_config, config_from_checkpoint
from model.flow import (
    VelocityField, denoising_score_loss, score_anchor_loss,
)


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

    def test_b1_element_mean_normalizes_loss_and_gradient_by_ld(self):
        """B=1 时 mean 的 N=L*d；改成 token sum 会额外放大 L。"""
        torch.manual_seed(7)
        z = torch.randn(1, 3, 2, dtype=torch.float64, requires_grad=True)
        sigma = 0.1
        s = torch.randn_like(z)

        def fixed_score(_x, _sigma):
            return s

        loss = score_anchor_loss(z, fixed_score, sigma)
        anchor = z.detach() + (1.0 + sigma**2) * s
        expected_loss = anchor.square().sum() / z.numel()
        torch.testing.assert_close(loss, expected_loss)

        loss.backward()
        expected_grad = 2.0 * anchor / z.numel()
        torch.testing.assert_close(z.grad, expected_grad)
        self.assertEqual(z.numel(), 6)

        # 同形状显式求和/numel 与现有 mean 路径逐字同口径；这里只验证数学比例，
        # 不要求两个独立浮点归约的最后一位完全相同。
        z_sum = z.detach().clone().requires_grad_(True)
        sum_loss = (z_sum + (1.0 + sigma**2) * s).square().sum()
        sum_loss.backward()
        torch.testing.assert_close(z_sum.grad, z.grad * z.numel())

    def test_valid_mean_excludes_invalid_rows_and_empty_is_connected_zero(self):
        z = torch.randn(2, 3, 2, dtype=torch.float64, requires_grad=True)
        score = torch.randn_like(z)

        def fixed_score(x, sigma, target_valid=None):
            self.assertIsNotNone(target_valid)
            return score

        valid = torch.tensor([[True, True, False], [False, True, True]])
        loss = score_anchor_loss(z, fixed_score, 0.0, valid=valid)
        anchor = z + score
        selected = valid.unsqueeze(-1).expand_as(z)
        expected = anchor[selected].square().mean()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        expected_grad = torch.where(
            selected, 2.0 * anchor / selected.sum(), torch.zeros_like(z))
        torch.testing.assert_close(z.grad, expected_grad)

        z_empty = z.detach().clone().requires_grad_(True)
        empty_loss = score_anchor_loss(
            z_empty, fixed_score, 0.0, valid=torch.zeros_like(valid))
        self.assertEqual(empty_loss.item(), 0.0)
        empty_loss.backward()
        self.assertTrue(torch.equal(z_empty.grad, torch.zeros_like(z_empty)))

    def test_score_trunk_valid_blocks_invalid_keys(self):
        torch.manual_seed(151)
        velocity = VelocityField(
            dim=8, depth=2, heads=2, score_enabled=True).eval()
        z = torch.randn(1, 5, 8)
        valid = torch.tensor([[True, True, False, False, False]])
        z2 = z.clone()
        z2[0, 2:] += 100.0
        with torch.no_grad():
            s1 = velocity.score(z, torch.tensor([0.1]), target_valid=valid)
            s2 = velocity.score(z2, torch.tensor([0.1]), target_valid=valid)
        torch.testing.assert_close(s1[:, :2], s2[:, :2], atol=0, rtol=0)
        self.assertFalse(torch.allclose(s1[:, 2:], s2[:, 2:]))

    def test_dsm_valid_uses_only_active_rows_and_finite_empty_zero(self):
        torch.manual_seed(152)
        velocity = VelocityField(dim=4, depth=1, heads=2, score_enabled=True)
        z = torch.randn(1, 4, 4)
        valid = torch.tensor([[True, True, False, False]])
        loss = denoising_score_loss(velocity, z, 0.1, 0.2, valid=valid)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in velocity.score_head.parameters()))
        z_empty = z.detach().clone().requires_grad_(True)
        empty = denoising_score_loss(
            velocity, z_empty, 0.1, 0.2,
            valid=torch.zeros_like(valid))
        self.assertEqual(empty.item(), 0.0)
        empty.backward()
        # DSM 按定义 detach 输入 z；空有效集只要求 score 侧零梯度有限，
        # 不应把 z 的 None 误判为数值异常。
        self.assertIsNone(z_empty.grad)
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                            for p in velocity.parameters()))

    def test_config_default_and_legacy_checkpoint_disable_mask(self):
        self.assertFalse(build_config("tiny").score_valid_mask)
        legacy = config_from_checkpoint({"dim": 16, "score_enabled": True})
        self.assertFalse(legacy.score_valid_mask)
        self.assertTrue(build_config("tiny", score_valid_mask=True).score_valid_mask)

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
