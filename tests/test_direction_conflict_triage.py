import unittest

from dev.probe_direction_conflict import summarize_agd


def sample(index, cos=-1.0, ni=1.0, nt=1.0):
    return {"sample_index": index,
            "groups": {"shared_core": {"direction_cos": cos,
                                       "i2t_norm": ni, "t2i_norm": nt}}}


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


if __name__ == "__main__":
    unittest.main()
