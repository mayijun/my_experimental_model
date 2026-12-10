import unittest

import torch

from dev.probe_crossmodal_candidates import reduce_source_tokens


class CrossmodalSourceReductionTests(unittest.TestCase):
    def test_none_is_identity(self):
        z = torch.randn(2, 4, 3)
        valid = torch.tensor([[True, False, True, False],
                              [False, True, True, True]])
        out_z, out_valid = reduce_source_tokens(z, valid, "none")
        self.assertIs(out_z, z)
        self.assertIs(out_valid, valid)

    def test_mean_masks_pad_and_unifies_length(self):
        z = torch.tensor([
            [[1.0, 2.0], [100.0, 100.0], [3.0, 6.0], [0.0, 0.0]],
            [[-1.0, 4.0], [2.0, 0.0], [99.0, 99.0], [88.0, 88.0]],
        ])
        valid = torch.tensor([[True, False, True, False],
                              [True, True, False, False]])
        out_z, out_valid = reduce_source_tokens(z, valid, "mean")
        self.assertEqual(tuple(out_z.shape), (2, 1, 2))
        self.assertTrue(torch.equal(out_valid, torch.ones(2, 1, dtype=torch.bool)))
        torch.testing.assert_close(out_z[0, 0], torch.tensor([2.0, 4.0]))
        torch.testing.assert_close(out_z[1, 0], torch.tensor([0.5, 2.0]))

    def test_empty_source_is_rejected_not_fabricated(self):
        z = torch.randn(2, 3, 4)
        valid = torch.tensor([[True, True, False], [False, False, False]])
        with self.assertRaisesRegex(ValueError, "nonempty"):
            reduce_source_tokens(z, valid, "mean")

    def test_shape_and_mode_guards(self):
        with self.assertRaises(ValueError):
            reduce_source_tokens(torch.randn(2, 3, 4), torch.ones(2, 2), "mean")
        with self.assertRaises(ValueError):
            reduce_source_tokens(torch.randn(2, 3, 4), torch.ones(2, 3), "bad")


if __name__ == "__main__":
    unittest.main()
