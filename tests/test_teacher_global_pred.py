"""§2.2.32 跨模态全局预测：零损失、空配对旁路与 B=1 梯度。"""

import unittest

import torch

from training.losses import teacher_global_pred_loss


class TeacherGlobalPredTests(unittest.TestCase):
    def test_zero_when_identity_matches_targets(self):
        torch.manual_seed(0)
        d, B = 8, 1
        g_i = torch.randn(B, d)
        g_t = torch.randn(B, d)
        loss, info = teacher_global_pred_loss(
            torch.nn.Identity(), g_t.clone(), g_i.clone(), g_i, g_t,
            torch.ones(B, dtype=torch.bool))
        self.assertAlmostEqual(float(loss.detach()), 0.0, places=6)
        self.assertTrue(info["valid"])
        self.assertAlmostEqual(info["image_cos"], 1.0, places=5)

    def test_positive_when_mismatch(self):
        torch.manual_seed(1)
        d, B = 8, 1
        g_i = torch.randn(B, d)
        g_t = torch.randn(B, d)
        loss, info = teacher_global_pred_loss(
            torch.nn.Identity(), -g_t, -g_i, g_i, g_t,
            torch.ones(B, dtype=torch.bool))
        self.assertGreater(float(loss.detach()), 1.0)
        self.assertLess(info["image_cos"], 0.0)

    def test_empty_pair_bypass(self):
        d, B = 8, 1
        p = torch.randn(B, d, requires_grad=True)
        loss, info = teacher_global_pred_loss(
            torch.nn.Identity(), p, p, torch.randn(B, d), torch.randn(B, d),
            torch.zeros(B, dtype=torch.bool))
        self.assertEqual(float(loss), 0.0)
        self.assertFalse(info["valid"])
        loss.backward()
        self.assertEqual(float(p.grad.abs().sum()), 0.0)

    def test_b1_shared_predictor_gradient(self):
        torch.manual_seed(2)
        d, B = 8, 1
        pred = torch.nn.Sequential(
            torch.nn.Linear(d, 16), torch.nn.GELU(), torch.nn.Linear(16, d))
        p_i = torch.randn(B, d)
        p_t = torch.randn(B, d)
        loss, _ = teacher_global_pred_loss(
            pred, p_i, p_t, torch.randn(B, d), torch.randn(B, d),
            torch.ones(B, dtype=torch.bool))
        loss.backward()
        for param in pred.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())


if __name__ == "__main__":
    unittest.main()
