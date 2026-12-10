import random
import unittest

import torch

from dev.probe_phrase_box_oracle import (
    bootstrap_image_ci,
    choose_random_patches,
    choose_wrong_box,
    make_query_ids,
    rank_from_other_ce,
)


class PhraseBoxOracleTests(unittest.TestCase):
    def test_rank_strict_ties_and_top1(self):
        self.assertEqual(rank_from_other_ce(2.0, [2.0, 3.0, 1.9]), 1)
        self.assertEqual(rank_from_other_ce(1.0, [1.0, 2.0]), 0)
        self.assertEqual(rank_from_other_ce(3.0, [1.0, 2.0]), 2)

    def test_random_patch_count_uniqueness_and_seed(self):
        a = choose_random_patches(256, 12, random.Random(7))
        b = choose_random_patches(256, 12, random.Random(7))
        self.assertEqual(a, b)
        self.assertEqual(len(a), len(set(a)), 12)
        self.assertTrue(all(0 <= x < 256 for x in a))
        with self.assertRaises(ValueError):
            choose_random_patches(10, 11, random.Random(7))

    def test_wrong_box_excludes_all_positive_chains_and_matches_size(self):
        boxes = [
            {"chain_id": "1", "patch_indices": [0, 1]},
            {"chain_id": "2", "patch_indices": [2, 3, 4, 5]},
            {"chain_id": "3", "patch_indices": [6, 7, 8]},
        ]
        self.assertEqual(choose_wrong_box(boxes, [0], 3), 2)
        self.assertIsNone(choose_wrong_box(boxes, [0, 1, 2], 2))

    def test_bootstrap_resamples_images_not_phrases(self):
        records = [
            {"image_id": "a", "v": 0.0}, {"image_id": "a", "v": 2.0},
            {"image_id": "b", "v": 4.0}, {"image_id": "b", "v": 6.0},
        ]
        ci = bootstrap_image_ci(records, lambda r: r["v"], samples=100)
        self.assertIsNotNone(ci)
        self.assertGreaterEqual(ci[0], 1.0 - 1e-9)
        self.assertLessEqual(ci[1], 5.0 + 1e-9)

    def test_phrase_mask_changes_only_requested_span(self):
        ids = torch.tensor([[10, 11, 12, 13, 0, 0]])
        valid = ids != 0
        out = make_query_ids(ids, valid, [2, 3], 4, "phrase_masked")
        self.assertEqual(out.tolist(), [[10, 11, 4, 4, 0, 0]])
        self.assertEqual(ids.tolist(), [[10, 11, 12, 13, 0, 0]])

    def test_allmask_and_invalid_phrase_positions(self):
        ids = torch.tensor([[10, 11, 12, 0]])
        valid = ids != 0
        out = make_query_ids(ids, valid, [], 4, "allmask")
        self.assertEqual(out.tolist(), [[4, 4, 4, 0]])
        with self.assertRaises(ValueError):
            make_query_ids(ids, valid, [3], 4, "phrase_masked")
        with self.assertRaises(ValueError):
            make_query_ids(ids, valid, [4], 4, "phrase_masked")

    def test_bootstrap_needs_two_images(self):
        records = [{"image_id": "a", "v": 1.0}, {"image_id": "a", "v": 2.0}]
        self.assertIsNone(bootstrap_image_ci(records, lambda r: r["v"]))


if __name__ == "__main__":
    unittest.main()
