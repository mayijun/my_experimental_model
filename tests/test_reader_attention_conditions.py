import unittest

import torch

from dev.analyze_reader_attention_conditions import (
    head_map_similarity,
    own_nonown_values,
)
from dev.probe_reader_attention_conditions import (
    attention_weights,
    mean_offdiag_cosine,
    mean_tv_from_caption_mean,
    uniform_v_baseline,
    weighted_v,
)


class ReaderAttentionConditionTests(unittest.TestCase):
    def setUp(self):
        self.g = torch.Generator().manual_seed(31)
        self.h, self.q, self.s, self.d = 2, 3, 5, 4
        self.k = torch.randn(2, self.h, self.s, self.d, generator=self.g)
        self.v = torch.randn(2, self.h, self.s, self.d, generator=self.g)
        self.valid = torch.tensor([
            [True, False, True, False, True],
            [False, True, False, True, True],
        ])

    def test_noncontiguous_valid_keys_and_uniform_v_baseline(self):
        q = torch.zeros(self.h, self.q, self.d)
        w = attention_weights(q, self.k, self.valid, self.d)
        self.assertEqual(w.shape, (2, self.h, self.q, self.s))
        torch.testing.assert_close(w.sum(-1), torch.ones(2, self.h, self.q))
        invalid = ~self.valid[:, None, None, :].expand_as(w)
        self.assertEqual(float(w[invalid].max()), 0.0)
        uniform = torch.where(
            self.valid[:, None, None, :],
            torch.full_like(w, 1.0 / 3.0),
            torch.zeros_like(w),
        )
        torch.testing.assert_close(w, uniform)
        actual = weighted_v(w, self.v)
        baseline = uniform_v_baseline(self.v, self.valid)
        self.assertEqual(baseline.shape, (2, self.h, self.d))
        torch.testing.assert_close(actual, baseline[:, :, None, :].expand_as(actual))

    def test_random_q_is_finite_and_empty_source_rejected(self):
        q = torch.randn(self.h, self.q, self.d, generator=self.g)
        w = attention_weights(q, self.k, self.valid, self.d)
        self.assertTrue(torch.isfinite(w).all())
        empty = self.valid.clone()
        empty[1] = False
        with self.assertRaisesRegex(ValueError, "at least one valid"):
            attention_weights(q, self.k, empty, self.d)

    def test_position_and_cross_caption_map_statistics(self):
        identical = torch.tensor([[[0.2, 0.3, 0.5], [0.2, 0.3, 0.5]]])
        self.assertAlmostEqual(mean_offdiag_cosine(identical), 1.0, places=6)
        self.assertAlmostEqual(mean_tv_from_caption_mean(identical), 0.0, places=6)
        different = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
        self.assertAlmostEqual(mean_offdiag_cosine(different), 0.0, places=6)
        self.assertAlmostEqual(mean_tv_from_caption_mean(different), 0.5, places=6)

    def test_own_nonown_and_head_similarity(self):
        x = torch.tensor([[1.0, 3.0, 5.0], [7.0, 2.0, 9.0], [4.0, 6.0, 3.0]])
        own, nonown = own_nonown_values(x)
        torch.testing.assert_close(own, torch.tensor([1.0, 2.0, 3.0]))
        torch.testing.assert_close(nonown, torch.tensor([4.0, 8.0, 5.0]))
        wbar = torch.zeros(2, 2, 2, 4)
        # Same-source maps are identical across queries; head 1 differs by source.
        for q in range(2):
            wbar[q, 0, 0] = torch.tensor([0.25, 0.25, 0.25, 0.25])
            wbar[q, 1, 0] = torch.tensor([0.1, 0.2, 0.3, 0.4])
            wbar[q, 0, 1] = torch.tensor([1.0, 0.0, 0.0, 0.0])
            wbar[q, 1, 1] = torch.tensor([0.0, 1.0, 0.0, 0.0])
        result = head_map_similarity(wbar)
        self.assertAlmostEqual(
            result["same_source_across_caption_cos_by_head_mean"][0], 1.0)
        self.assertAlmostEqual(
            result["same_source_across_caption_cos_by_head_mean"][1], 1.0)
        self.assertLess(result["same_caption_across_source_cos_by_head_mean"][1], 0.01)


if __name__ == "__main__":
    unittest.main()
