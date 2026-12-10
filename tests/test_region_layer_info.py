import unittest

import torch

from dev.probe_region_layer_info import (
    candidate_cosine,
    per_phrase_squared_error,
    union_indices,
)


class RegionLayerInfoTests(unittest.TestCase):
    def test_union_indices_deduplicates_sorted(self):
        boxes = [{"patch_indices": [4, 2]}, {"patch_indices": [2, 9]}]
        self.assertEqual(union_indices(boxes, [0, 1]), [2, 4, 9])

    def test_candidate_cosine_is_per_box_and_ranks_own_first(self):
        pred = torch.tensor([1.0, 0.0])
        candidates = torch.tensor([[0.0, 1.0], [2.0, 0.0], [-1.0, 0.0]])
        sims = candidate_cosine(pred, candidates)
        self.assertEqual(sims.shape, (3,))
        self.assertAlmostEqual(sims[1].item(), 1.0, places=5)
        self.assertAlmostEqual(sims[0].item(), 0.0, places=5)
        self.assertAlmostEqual(sims[2].item(), -1.0, places=5)

    def test_candidate_cosine_rejects_dimension_mismatch(self):
        with self.assertRaises(ValueError):
            candidate_cosine(torch.zeros(3), torch.zeros(4, 5))

    def test_per_phrase_sse_sums_features_not_phrases(self):
        pred = torch.tensor([[1.0, 2.0], [0.0, 0.0]])
        target = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
        self.assertTrue(torch.equal(per_phrase_squared_error(pred, target),
                                    torch.tensor([5.0, 2.0], dtype=torch.float64)))


if __name__ == "__main__":
    unittest.main()
