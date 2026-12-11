import unittest

import torch

from training.losses import cosine_loss, jepa_target_loss


class JepaTargetTests(unittest.TestCase):
    def test_cosine_matches_legacy(self):
        x = torch.randn(1, 4, 8)
        y = torch.randn(1, 4, 8)
        valid = torch.tensor([[True, True, False, True]])
        torch.testing.assert_close(
            jepa_target_loss(x, y, valid=valid, kind="cosine"),
            cosine_loss(x, y, valid=valid))

    def test_ln_l1_l2_zero_on_equal_and_positive_otherwise(self):
        x = torch.randn(1, 4, 8)
        for kind in ("ln_l1", "ln_l2"):
            zero = jepa_target_loss(x, x.clone(), kind=kind)
            self.assertAlmostEqual(float(zero), 0.0, places=6)
            pos = jepa_target_loss(x, torch.randn_like(x), kind=kind)
            self.assertGreater(float(pos), 0.0)
            self.assertTrue(torch.isfinite(pos))

    def test_b1_valid_mask_and_bad_kind(self):
        x = torch.randn(1, 3, 8)
        y = torch.randn(1, 3, 8)
        valid = torch.tensor([[True, False, True]])
        loss = jepa_target_loss(x, y, valid=valid, kind="ln_l1")
        self.assertTrue(torch.isfinite(loss))
        with self.assertRaises(ValueError):
            jepa_target_loss(x, y, kind="nope")


if __name__ == "__main__":
    unittest.main()
