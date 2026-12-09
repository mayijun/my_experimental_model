import unittest

from dev.probe_direction_conflict import (
    aggregate_window_routes,
    summarize_agd,
)


def sample(index, cos=-1.0, ni=1.0, nt=1.0):
    return {"sample_index": index,
            "groups": {"shared_core": {"direction_cos": cos,
                                       "i2t_norm": ni, "t2i_norm": nt}}}


def window(index, split, cos_ce=-0.2, cos_combined=-0.1):
    return {
        "window_index": index,
        "split": split,
        "skip": 0 if index % 2 == 0 else 32,
        "shared_core": {
            "ce": {"cos": cos_ce, "norm_ratio_i2t_over_t2i": 11.0},
            "combined": {"cos": cos_combined, "norm_ratio_i2t_over_t2i": 9.0},
        },
    }


class DirectionTriageTests(unittest.TestCase):
    def test_original_four_sample_threshold_is_three(self):
        result = summarize_agd([sample(i) for i in range(4)])
        self.assertEqual(result["negative_cosine_threshold"], 3)
        self.assertEqual(result["decision"], "AGD_PRIORITIZED")

    def test_three_of_sixteen_must_not_trigger_fraction_rule(self):
        rows = [sample(i, cos=1.0) for i in range(16)]
        for i in range(3):
            rows[i]["groups"]["shared_core"]["direction_cos"] = -0.1
        result = summarize_agd(rows)
        self.assertEqual(result["negative_cosine_count"], 3)
        self.assertEqual(result["negative_cosine_threshold"], 12)
        self.assertEqual(result["decision"], "AGD_NOT_PRIORITIZED")

    def test_norm_imbalance_uses_all_rows_and_fraction(self):
        rows = [sample(i, cos=1.0) for i in range(16)]
        for i in range(12):
            rows[i]["groups"]["shared_core"]["i2t_norm"] = 20.0
        result = summarize_agd(rows)
        self.assertEqual(result["norm_imbalance_count"], 12)
        self.assertEqual(result["norm_imbalance_threshold"], 12)
        self.assertEqual(result["decision"], "AGD_PRIORITIZED")

    def test_too_few_valid_cosine_is_inconclusive_even_with_imbalance(self):
        rows = [sample(0, cos=None, ni=20.0),
                sample(1, cos=None, ni=20.0),
                sample(2, cos=None, ni=20.0)]
        result = summarize_agd(rows)
        self.assertEqual(result["decision"], "AGD_INCONCLUSIVE")
        self.assertEqual(result["norm_imbalance_count"], 3)


class WindowRouteDecisionTests(unittest.TestCase):
    def test_preregistered_alternate_gate_requires_all_conditions(self):
        windows = [window(i, "train" if i < 4 else "eval") for i in range(8)]
        result = aggregate_window_routes(windows)
        self.assertEqual(result["decision"], "ALTERNATE_JUSTIFIED_FOR_MATH_GATE")
        self.assertEqual(result["ce_cos"]["negative"], 8)

        weak = [window(i, "train" if i < 4 else "eval", cos_ce=-0.05)
                for i in range(8)]
        result = aggregate_window_routes(weak)
        self.assertEqual(result["decision"], "NO_ALTERNATE_OR_PROJECT_EVIDENCE")

    def test_six_negatives_with_one_positive_split_does_not_pass(self):
        windows = [window(i, "train" if i < 4 else "eval") for i in range(8)]
        # eval has only two negatives; total remains six by making train 4/4.
        for i in (6, 7):
            windows[i]["shared_core"]["ce"]["cos"] = 0.2
        result = aggregate_window_routes(windows)
        self.assertEqual(result["ce_cos"]["negative"], 6)
        self.assertEqual(result["decision"], "NO_ALTERNATE_OR_PROJECT_EVIDENCE")

    def test_insufficient_windows_is_inconclusive(self):
        result = aggregate_window_routes([window(0, "train")])
        self.assertEqual(result["decision"], "INCONCLUSIVE_INSUFFICIENT_WINDOWS")

    def test_norm_imbalance_alone_does_not_trigger_route_intervention(self):
        windows = [window(i, "train" if i < 4 else "eval", cos_ce=0.05)
                   for i in range(8)]
        result = aggregate_window_routes(windows)
        self.assertEqual(result["decision"], "NO_ALTERNATE_OR_PROJECT_EVIDENCE")
        self.assertGreater(result["rows"][0]["ratio_ce_i2t_over_t2i"], 10.0)


if __name__ == "__main__":
    unittest.main()
