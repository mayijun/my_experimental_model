"""§2.2.29 token 级教师锚定：固定投影、逐 token 余弦、掩码与 B=1 梯度。"""

import unittest

import torch

from training.losses import teacher_token_anchor_loss


def _proj(d, D, seed=7):
    gen = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(D, d, generator=gen, dtype=torch.float64))
    return (q.float().t() * (D / d) ** 0.5)


class TeacherTokenAnchorTests(unittest.TestCase):
    def test_zero_when_tokens_match_projection(self):
        torch.manual_seed(0)
        d, D, B, L = 4, 12, 1, 5
        proj = _proj(d, D)
        teacher = torch.randn(B, L, D)
        target = teacher @ proj.t()
        z = target.clone()
        valid = torch.ones(B, L, dtype=torch.bool)
        loss, info = teacher_token_anchor_loss(
            z, valid, z, valid, teacher, teacher, proj)
        self.assertAlmostEqual(float(loss.detach()), 0.0, places=6)
        self.assertTrue(info["valid"])
        self.assertAlmostEqual(info["image_cos"], 1.0, places=5)

    def test_constant_tokens_cannot_match_distinct_targets(self):
        torch.manual_seed(1)
        d, D, B, L = 4, 12, 1, 4
        proj = _proj(d, D)
        teacher = torch.randn(B, L, D)
        z = torch.randn(B, 1, d).expand(B, L, d).clone()
        valid = torch.ones(B, L, dtype=torch.bool)
        loss, info = teacher_token_anchor_loss(
            z, valid, z, valid, teacher, teacher, proj)
        self.assertGreater(float(loss.detach()), 0.1)
        self.assertLess(info["image_cos"], 1.0)

    def test_mask_and_empty_modality(self):
        torch.manual_seed(2)
        d, D, B, L = 4, 12, 1, 4
        proj = _proj(d, D)
        teacher = torch.randn(B, L, D)
        z = torch.randn(B, L, d, requires_grad=True)
        valid_i = torch.tensor([[True, False, True, False]])
        valid_t = torch.zeros(B, L, dtype=torch.bool)
        loss, info = teacher_token_anchor_loss(
            z, valid_i, z, valid_t, teacher, teacher, proj)
        self.assertTrue(torch.isfinite(loss))
        self.assertFalse(info["valid"])
        self.assertEqual(info["image_tokens"], 2)
        self.assertEqual(info["text_tokens"], 0)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        # 掩码位置不应有梯度。
        self.assertEqual(float(z.grad[0, 1].abs().sum()), 0.0)

    def test_b1_blocks_finite_gradient(self):
        torch.manual_seed(3)
        d, D, B, L = 8, 16, 1, 6
        proj = _proj(d, D)
        teacher = torch.randn(B, L, D)
        z = torch.randn(B, L, d, requires_grad=True)
        valid = torch.ones(B, L, dtype=torch.bool)
        loss, _ = teacher_token_anchor_loss(z, valid, z, valid, teacher, teacher, proj)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_shape_mismatch_fails_closed(self):
        d, D = 4, 12
        proj = _proj(d, D)
        z = torch.randn(1, 5, d)
        teacher = torch.randn(1, 4, D)
        valid = torch.ones(1, 5, dtype=torch.bool)
        with self.assertRaises(ValueError):
            teacher_token_anchor_loss(z, valid, z, valid, teacher, teacher, proj)


if __name__ == "__main__":
    unittest.main()
