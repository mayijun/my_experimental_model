import math
import unittest

from dev.probe_query_region_g0 import (
    choose_control,
    eligible_candidates,
    exact_chance_best_rank,
    image_center_distance,
    intersection_area,
    partial_rank_spearman,
    rank_data,
    rank_summary,
    spearman,
)


def box(index, coords, chain="other", area=None):
    x0, y0, x1, y1 = coords
    return {"box": coords, "chain_id": chain,
            "area": (x1 - x0) * (y1 - y0) if area is None else area,
            "image_width": 100, "image_height": 100}


class CandidateDomainTests(unittest.TestCase):
    def test_positive_overlap_excluded_and_disjoint_negative_kept(self):
        boxes = [
            box(0, (0, 0, 10, 10), chain="phrase"),
            box(1, (5, 5, 15, 15), chain="overlap"),
            box(2, (20, 20, 30, 30), chain="disjoint"),
            box(3, (0, 0, 10, 10), chain="duplicate"),
        ]
        selected, excluded = eligible_candidates(boxes, [0])
        self.assertEqual(selected, [0, 2])
        self.assertEqual(excluded, [1, 3])

    def test_all_chain_boxes_are_positive_and_not_excluded(self):
        boxes = [box(0, (0, 0, 10, 10), chain="p"),
                 box(1, (2, 2, 8, 8), chain="p"),
                 box(2, (30, 30, 40, 40), chain="n")]
        selected, excluded = eligible_candidates(boxes, [0, 1])
        self.assertEqual(selected, [0, 1, 2])
        self.assertEqual(excluded, [])
        self.assertEqual(intersection_area(boxes[0]["box"], boxes[2]["box"]), 0.0)

    def test_image_center_distance_is_not_gt_reference_distance(self):
        # Box at the top-left corner is far from the image center even when it
        # is the GT reference; this prevents oracle leakage in controls.
        self.assertGreater(image_center_distance((0, 0, 10, 10), 100, 100), 0.4)
        centered = image_center_distance((45, 45, 55, 55), 100, 100)
        self.assertLess(centered, 0.08)

    def test_control_is_deterministic_and_match_can_be_empty(self):
        boxes = [
            box(0, (0, 0, 10, 10), chain="p"),
            box(1, (12, 0, 22, 10), chain="n"),
            box(2, (80, 80, 100, 100), chain="far", area=10000),
        ]
        chosen = choose_control([0, 1, 2], boxes, 0)
        self.assertEqual(chosen, 1)
        self.assertIsNone(choose_control([0, 2], boxes, 0, matched=True))


class RankingTests(unittest.TestCase):
    def test_ties_do_not_beat_positive_and_best_positive_used(self):
        scores = [0.5, 0.9, 0.9, 0.1]
        result = rank_summary(scores, [False, True, True, False])
        self.assertEqual(result["best_rank"], 1)
        self.assertEqual(result["top1"], 1.0)
        result = rank_summary(scores, [True, False, False, False])
        self.assertEqual(result["best_rank"], 3)

    def test_exact_chance_multi_positive_distribution_sums_and_mrr(self):
        chance = exact_chance_best_rank(5, 2)
        # P(best positive rank=r)=C(5-r,1)/C(5,2): .4/.3/.2/.1 for r=1..4.
        self.assertAlmostEqual(chance["top1"], 0.4, places=12)
        expected_mrr = 0.4 + 0.3 / 2 + 0.2 / 3 + 0.1 / 4
        self.assertAlmostEqual(chance["mrr"], expected_mrr, places=12)
        self.assertAlmostEqual(chance["mean_rank"], 2.0, places=12)
        one = exact_chance_best_rank(4, 1)
        self.assertAlmostEqual(one["top1"], 0.25)
        self.assertAlmostEqual(one["mrr"], sum(1 / (4 * r) for r in range(1, 5)))
        with self.assertRaises(ValueError):
            exact_chance_best_rank(2, 3)

    def test_rank_data_average_ties(self):
        self.assertEqual(rank_data([1, 1, 3]), [1.5, 1.5, 3.0])

    def test_spearman_direction_and_constant_guard(self):
        self.assertAlmostEqual(spearman([1, 2, 3], [3, 2, 1]), -1.0, places=10)
        self.assertAlmostEqual(spearman([1, 2, 3], [1, 2, 3]), 1.0, places=10)
        self.assertIsNone(spearman([1, 1, 1], [1, 2, 3]))

    def test_partial_rank_residualization_recovers_independent_signal(self):
        area = [float(i) for i in range(1, 13)]
        signal = [(-1) ** i * (2 + i % 4) for i in range(12)]
        scores = [a + x for a, x in zip(area, signal)]
        utility = [a - x for a, x in zip(area, signal)]
        adjusted = partial_rank_spearman(scores, utility, [[a] for a in area])
        self.assertIsNotNone(adjusted)
        self.assertLess(adjusted, -0.9)
        # Exact collinearity is rejected rather than inverted with a pseudo-F.
        self.assertIsNone(partial_rank_spearman(
            area, area, [[a, a, a] for a in area]))
        # Constant residuals have undefined correlation, not a fabricated 0.
        extra_a = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
        extra_b = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8]
        self.assertIsNone(partial_rank_spearman(
            area, area, [[area[i], extra_a[i], extra_b[i]] for i in range(12)]))


if __name__ == "__main__":
    unittest.main()
