import random
import unittest

from dev.probe_phrase_crop_oracle import (
    index_c154_records,
    integer_box,
    paired_control,
    random_same_size_box,
    summarize,
    union_box,
)


class PhraseCropOracleTests(unittest.TestCase):
    def test_box_clamp_union_and_random_same_size(self):
        self.assertEqual(integer_box([-2, 3.2, 10.8, 9.1], 100, 80),
                         (0, 3, 11, 10))
        boxes = [{"box": [1, 2, 5, 6]}, {"box": [8, 4, 12, 10]}]
        self.assertEqual(union_box(boxes, [0, 1], 100, 80), (1, 2, 12, 10))
        target = (10, 10, 30, 40)
        a = random_same_size_box(100, 80, target, random.Random(7))
        b = random_same_size_box(100, 80, target, random.Random(7))
        self.assertEqual(a, b)
        self.assertEqual((a[2] - a[0], a[3] - a[1]), (20, 30))

    def test_index_rejects_duplicate_phrase_key(self):
        row = {"image_id": "i", "chain_id": "c", "occurrence_index": 0}
        indexed = index_c154_records([row])
        self.assertIs(indexed["i"][("c", 0)], row)
        with self.assertRaises(ValueError):
            index_c154_records([row, dict(row)])

    def test_summary_and_paired_control_use_same_records(self):
        def cond(ce, margin, rank):
            return {"own_ce": ce, "other_minus_own": margin,
                    "rank_zero_best": rank, "top1": rank == 0,
                    "top3": rank < 3, "top5": rank < 5,
                    "own_delta_vs_full": ce - 1.0,
                    "margin_delta_vs_full": margin}
        records = [
            {"image_id": "a", "conditions": {
                "gt_crop": cond(0.9, 0.1, 0), "random_crop": cond(1.1, -0.1, 2)}},
            {"image_id": "b", "conditions": {
                "gt_crop": cond(1.2, -0.2, 3), "random_crop": cond(1.0, 0.0, 1)}},
        ]
        summary = summarize(records, "gt_crop")
        self.assertEqual(summary["n"], 2)
        self.assertEqual(summary["top1"], 0.5)
        self.assertAlmostEqual(summary["own_ce_mean"], 1.05)
        paired = paired_control(records, "gt_crop", "random_crop")
        self.assertEqual(paired["n"], 2)
        self.assertAlmostEqual(
            paired["target_margin_minus_control_mean"], 0.0)
        self.assertAlmostEqual(
            paired["target_own_minus_control_mean"], 0.0)

    def test_missing_condition_is_not_imputed(self):
        records = [{"image_id": "a", "conditions": {"gt_crop": None}}]
        self.assertEqual(summarize(records, "wrong_crop"), {"n": 0})
        self.assertEqual(paired_control(records, "gt_crop", "wrong_crop"),
                         {"n": 0})


if __name__ == "__main__":
    unittest.main()
