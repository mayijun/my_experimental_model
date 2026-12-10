import random
import unittest

import torch

from dev.probe_query_region_g0c import (
    diagonal_accuracy,
    interaction,
    mask_span,
    shuffle_nontarget_ids,
)


class InteractionTests(unittest.TestCase):
    def test_interaction_cancels_additive_main_effects(self):
        p_query, q_query = 0.3, -0.2
        a_region, b_region = 0.1, 0.4
        values = [p_query + a_region, p_query + b_region,
                  q_query + a_region, q_query + b_region]
        self.assertAlmostEqual(interaction(values), 0.0, places=12)

    def test_diagonal_preference_positive(self):
        values = [0.9, 0.1, 0.2, 0.8]
        self.assertAlmostEqual(interaction(values), 1.4)
        self.assertEqual(diagonal_accuracy(values),
                         {"p_correct": 1.0, "q_correct": 1.0, "both": 1.0})
        self.assertEqual(diagonal_accuracy([0.1, 0.9, 0.8, 0.2])["both"], 0.0)


class QueryMaskTests(unittest.TestCase):
    def test_mask_span_only_target(self):
        ids = torch.tensor([[101, 20, 21, 22, 102, 0]])
        masked = mask_span(ids, [1, 2], 99)
        self.assertEqual(masked[0].tolist(), [101, 99, 99, 22, 102, 0])
        self.assertEqual(ids[0].tolist(), [101, 20, 21, 22, 102, 0])

    def test_shuffle_preserves_target_special_and_protected(self):
        ids = torch.tensor([[101, 10, 11, 30, 31, 40, 41, 102, 0, 0]])
        valid = ids != 0
        out, positions = shuffle_nontarget_ids(
            ids, valid, [1, 2], [0, 7, 8, 9], random.Random(1),
            protected_positions=[3, 4])
        self.assertEqual(out[0, [1, 2]].tolist(), [10, 11])  # input not masked here
        # The probe masks target before shuffle; explicitly test that path too.
        masked = mask_span(ids, [1, 2], 99)
        out, positions = shuffle_nontarget_ids(
            masked, valid, [1, 2], [0, 7, 8, 9], random.Random(1),
            protected_positions=[3, 4])
        self.assertEqual(out[0, [1, 2]].tolist(), [99, 99])
        self.assertEqual(out[0, [0, 7, 8, 9]].tolist(), [101, 102, 0, 0])
        self.assertEqual(out[0, [3, 4]].tolist(), [30, 31])
        self.assertEqual(sorted(positions), [5, 6])
        self.assertEqual(sorted(out[0, positions].tolist()), [40, 41])


if __name__ == "__main__":
    unittest.main()
