"""§2.2.33 token 居中方差下限的数值与梯度测试。"""
import math; import unittest; import torch; from training.losses import token_variance_floor_loss
def _tokens(std=0.0, n=8, d=6, seed=0):
    g = torch.Generator().manual_seed(seed); base = torch.randn(1, n, d, generator=g); base = base - base.mean(dim=1, keepdim=True)
    if std > 0:
        base = base / base.std(dim=1, unbiased=False).clamp_min(1e-08) * std
    return base
class TokenVarianceFloorTests(unittest.TestCase):
    def test_constant_tokens_hit_floor(self):
        gamma = 0.2; z = torch.ones(1, 8, 6); loss, info = token_variance_floor_loss(z, gamma=gamma, eps=1e-06)
        self.assertAlmostEqual(float(loss), gamma - math.sqrt(1e-06), places=5); self.assertTrue(info['valid']); self.assertEqual(info['sequences'], 1)
        self.assertEqual(info['tokens'], 8); self.assertAlmostEqual(info['active_fraction'], 1.0)
    def test_variance_above_floor_is_zero(self):
        gamma = 0.2; z = _tokens(std=1.0, n=16, d=6); loss, info = token_variance_floor_loss(z, gamma=gamma); self.assertEqual(float(loss), 0.0)
        self.assertAlmostEqual(info['active_fraction'], 0.0); self.assertGreater(info['energy'], gamma ** 2)
    def test_padding_is_excluded(self):
        gamma = 0.2; z = _tokens(std=1.0, n=8, d=6); valid = torch.tensor([[True] * 4 + [False] * 4]); z = z.clone(); z[0, 4:] = 1000000.0
        loss, info = token_variance_floor_loss(z, valid, gamma=gamma); self.assertEqual(float(loss), 0.0); self.assertEqual(info['tokens'], 4)
    def test_empty_and_single_token_bypass(self):
        z = torch.randn(2, 5, 6); valid = torch.zeros(2, 5, dtype=torch.bool); loss, info = token_variance_floor_loss(z, valid, gamma=0.2)
        self.assertEqual(float(loss), 0.0); self.assertFalse(info['valid']); self.assertEqual(info['sequences'], 0)
        self.assertEqual(loss.requires_grad, z.requires_grad); single = torch.zeros(2, 5, dtype=torch.bool); single[:, 0] = True
        loss1, info1 = token_variance_floor_loss(z, single, gamma=0.2); self.assertEqual(float(loss1), 0.0); self.assertFalse(info1['valid'])
    def test_shift_invariance(self):
        z = _tokens(std=0.05, n=8, d=6); valid = torch.ones(1, 8, dtype=torch.bool); c = torch.randn(1, 1, 6) * 3.0
        l0, _ = token_variance_floor_loss(z, valid, gamma=0.2); l1, _ = token_variance_floor_loss(z + c, valid, gamma=0.2)
        self.assertAlmostEqual(float(l0), float(l1), places=6)
    def test_shrink_increases_loss(self):
        z = _tokens(std=0.05, n=8, d=6); l_full, _ = token_variance_floor_loss(z, gamma=0.2); l_half, _ = token_variance_floor_loss(0.5 * z, gamma=0.2)
        self.assertGreater(float(l_half), float(l_full))
    def test_gradient_finite_and_nonzero(self):
        z = _tokens(std=0.02, n=8, d=6).requires_grad_(True); loss, _ = token_variance_floor_loss(z, gamma=0.2); loss.backward(); self.assertIsNotNone(z.grad)
        self.assertTrue(torch.isfinite(z.grad).all()); self.assertGreater(float(z.grad.abs().sum()), 0.0)
        centered = z.detach() - z.detach().mean(dim=1, keepdim=True); inner = float((z.grad * centered).sum()); self.assertLess(inner, 0.0)
    def test_invalid_arguments(self):
        z = torch.randn(1, 4, 6)
        with self.assertRaises(ValueError):
            token_variance_floor_loss(z, gamma=0.0)
        with self.assertRaises(ValueError):
            token_variance_floor_loss(z, gamma=0.1, eps=0.0)
        with self.assertRaises(ValueError):
            token_variance_floor_loss(torch.randn(4, 6))
    def test_mixed_rows_average(self):
        a = _tokens(std=1.0, n=8, d=6); b = torch.ones(1, 8, 6); z = torch.cat([a, b], dim=0); loss, info = token_variance_floor_loss(z, gamma=0.2)
        self.assertAlmostEqual(float(loss), 0.1, places=2); self.assertEqual(info['sequences'], 2)
if __name__ == '__main__':
    unittest.main()
