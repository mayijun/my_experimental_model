import unittest

import torch
import torch.nn.functional as F

from training.losses import native_pool_cosine_loss


class NativePoolDistillTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.pi = torch.nn.Linear(4, 6, bias=False)
        self.pt = torch.nn.Linear(4, 6, bias=False)

    def test_b1_same_direction_zero_and_teacher_detach(self):
        z_i = torch.randn(1, 3, 4)
        z_t = torch.randn(1, 5, 4)
        vi = torch.ones(1, 3, dtype=torch.bool)
        vt = torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.bool)
        with torch.no_grad():
            ti = self.pi(z_i.mean(1))
            tt = self.pt(z_t[:, :3].mean(1))
        ti.requires_grad_(True)
        tt.requires_grad_(True)
        loss, info = native_pool_cosine_loss(
            z_i, vi, z_t, vt, ti, tt, self.pi, self.pt)
        self.assertAlmostEqual(float(loss), 0.0, places=6)
        self.assertTrue(info["valid"])
        loss.backward()
        self.assertIsNone(ti.grad)
        self.assertIsNone(tt.grad)

    def test_b1_opposite_direction_positive_and_grad(self):
        z_i = torch.zeros(1, 2, 4)
        z_t = torch.zeros(1, 2, 4)
        z_i[0, 0, 0] = 1.0
        z_t[0, 0, 0] = 1.0
        vi = torch.ones(1, 2, dtype=torch.bool)
        vt = torch.ones(1, 2, dtype=torch.bool)
        ti = -F.normalize(self.pi(z_i.mean(1)).detach(), dim=-1)
        tt = -F.normalize(self.pt(z_t.mean(1)).detach(), dim=-1)
        loss, info = native_pool_cosine_loss(
            z_i, vi, z_t, vt, ti, tt, self.pi, self.pt)
        self.assertGreater(float(loss.detach()), 1.0)
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in self.pi.parameters()))
        self.assertTrue(torch.isfinite(next(self.pi.parameters()).grad).all())

    def test_empty_valid_bypasses_with_finite_zero_gradient(self):
        z_i = torch.randn(1, 2, 4, requires_grad=True)
        z_t = torch.randn(1, 2, 4, requires_grad=True)
        vi = torch.zeros(1, 2, dtype=torch.bool)
        vt = torch.zeros(1, 2, dtype=torch.bool)
        ti = torch.randn(1, 6)
        tt = torch.randn(1, 6)
        loss, info = native_pool_cosine_loss(
            z_i, vi, z_t, vt, ti, tt, self.pi, self.pt)
        self.assertEqual(float(loss), 0.0)
        self.assertFalse(info["valid"])
        loss.backward()
        self.assertIsNotNone(z_i.grad)
        self.assertEqual(float(z_i.grad.abs().sum()), 0.0)

    def test_g4_microbatch_accumulation(self):
        opt = torch.optim.SGD(
            list(self.pi.parameters()) + list(self.pt.parameters()), lr=0.01)
        opt.zero_grad(set_to_none=True)
        for _ in range(4):
            z_i = torch.randn(1, 3, 4)
            z_t = torch.randn(1, 3, 4)
            vi = torch.ones(1, 3, dtype=torch.bool)
            vt = torch.ones(1, 3, dtype=torch.bool)
            with torch.no_grad():
                ti = torch.randn(1, 6)
                tt = torch.randn(1, 6)
            loss, _ = native_pool_cosine_loss(
                z_i, vi, z_t, vt, ti, tt, self.pi, self.pt)
            (loss / 4).backward()
        gn = torch.nn.utils.clip_grad_norm_(
            list(self.pi.parameters()) + list(self.pt.parameters()), 1.0)
        self.assertTrue(torch.isfinite(gn))
        opt.step()
        self.assertTrue(torch.isfinite(next(self.pi.parameters())).all())


if __name__ == "__main__":
    unittest.main()
