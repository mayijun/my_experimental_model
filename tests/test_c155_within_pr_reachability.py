import unittest

from dev.probe_c155_within_pr_reachability import (
    aggregate_pr,
    calibrated_pr_weight,
    paired_ce_change,
)


class WithinPrReachabilityTests(unittest.TestCase):
    def test_calibration_uses_median_ratio_and_target(self):
        self.assertAlmostEqual(
            calibrated_pr_weight([0.01, 0.02, 0.03], 0.1), 5.0)
        self.assertAlmostEqual(
            calibrated_pr_weight([0.02, 0.02], 0.1), 5.0)

    def test_zero_nonfinite_and_empty_ratios_stop(self):
        self.assertIsNone(calibrated_pr_weight([0.0, None], 0.1))
        self.assertIsNone(calibrated_pr_weight([float("nan")], 0.1))
        self.assertIsNone(calibrated_pr_weight([], 0.1))

    def test_aggregate_preserves_missing_and_counts_goal(self):
        summary = aggregate_pr([
            {"pr": 2.0, "h": 0.3, "top1": 0.6, "rank99": 4},
            {"pr": 9.0, "h": 0.0, "top1": 0.3, "rank99": 8},
            {"pr": None, "h": None, "top1": None, "rank99": None},
        ])
        self.assertEqual(summary["n"], 3)
        self.assertEqual(summary["pr_median"], 5.5)
        self.assertEqual(summary["pr_ge_goal_count"], 1)
        self.assertEqual(summary["h_zero_count"], 1)

    def test_paired_ce_change_uses_same_indices_and_counts(self):
        def matrix(own, other, rank):
            return {"records": [
                {"index": i, "own_ce": own[i], "other_minus_own": other[i],
                 "rank_zero_best": rank[i]}
                for i in range(2)]}

        before = matrix([4.0, 4.0], [0.001, -0.001], [0, 3])
        after = matrix([4.2, 3.8], [0.002, 0.0], [1, 2])
        change = paired_ce_change(before, after)
        self.assertEqual(change["n"], 2)
        self.assertAlmostEqual(change["own_ce_delta_mean"], 0.0)
        self.assertAlmostEqual(change["margin_delta_mean"], 0.001)
        self.assertEqual(change["margin_improved_count"], 2)
        self.assertEqual(change["rank_improved_count"], 1)
        self.assertEqual(change["top1_before"], 1)
        self.assertEqual(change["top1_after"], 0)

    def test_paired_ce_rejects_changed_indices(self):
        a = {"records": [{"index": 0, "own_ce": 1.0,
                          "other_minus_own": 0.0, "rank_zero_best": 0}]}
        b = {"records": [{"index": 1, "own_ce": 1.0,
                          "other_minus_own": 0.0, "rank_zero_best": 0}]}
        with self.assertRaises(ValueError):
            paired_ce_change(a, b)


if __name__ == "__main__":
    unittest.main()
