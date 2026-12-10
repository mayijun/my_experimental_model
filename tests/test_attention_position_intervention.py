import unittest

import torch

from dev.analyze_attention_position_probe import compare
from dev.common.reader import transform_attention_target_positions


class AttentionPositionTransformTests(unittest.TestCase):
    def setUp(self):
        self.h = torch.arange(2 * 5 * 2, dtype=torch.float).reshape(2, 5, 2)
        self.valid = torch.tensor([
            [False, True, False, True, True],
            [True, False, True, False, False],
        ])

    def test_mean_only_target_positions_per_batch_row(self):
        out = transform_attention_target_positions(self.h, self.valid, "mean")
        target0 = self.h[0, [1, 3, 4]]
        expected0 = target0.mean(0)
        torch.testing.assert_close(out[0, [1, 3, 4]], expected0.expand(3, 2))
        target1 = self.h[1, [0, 2]]
        torch.testing.assert_close(out[1, [0, 2]], target1.mean(0).expand(2, 2))
        self.assertTrue(torch.equal(out[0, [0, 2]], self.h[0, [0, 2]]))
        self.assertTrue(torch.equal(out[1, [1, 3, 4]], self.h[1, [1, 3, 4]]))

    def test_shift_cycles_physical_target_order_and_is_reversible(self):
        out = transform_attention_target_positions(
            self.h, self.valid, "shift", shift=1)
        torch.testing.assert_close(out[0, 1], self.h[0, 4])
        torch.testing.assert_close(out[0, 3], self.h[0, 1])
        torch.testing.assert_close(out[0, 4], self.h[0, 3])
        restored = transform_attention_target_positions(
            out, self.valid, "shift", shift=-1)
        torch.testing.assert_close(restored, self.h)

    def test_empty_or_singleton_target_and_none_are_identity(self):
        empty = torch.zeros_like(self.valid)
        self.assertTrue(torch.equal(
            transform_attention_target_positions(self.h, empty, "mean"), self.h))
        one = torch.zeros_like(self.valid)
        one[0, 2] = True
        self.assertTrue(torch.equal(
            transform_attention_target_positions(self.h, one, "shift"), self.h))
        self.assertIs(transform_attention_target_positions(
            self.h, self.valid, "none"), self.h)


def _ce(own, other):
    ces = [own, other, other + 0.1]
    order = sorted(range(3), key=lambda j: ces[j])
    return {"ce": ces, "own": own, "other_mean": (ces[1] + ces[2]) / 2,
            "other_minus_own": (ces[1] + ces[2]) / 2 - own,
            "own_rank_zero_best": order.index(0), "top1": order[0] == 0}


class AttentionPositionAnalysisTests(unittest.TestCase):
    def test_paired_deltas_and_offdiag_change(self):
        clean = _ce(4.0, 5.0)
        treated = _ce(4.2, 5.0)
        # Change one non-own candidate without changing its mean or rank.
        treated["ce"][1] = 4.8
        data = {"attention_position_interventions": ["mean"], "records": [
            {"index": 0, "modes": {"context": clean},
             "attention_position_interventions": {"context": {"mean": treated}}}]}
        result = compare(data)
        group = result["summary"]["context/mean"]
        self.assertEqual(group["n"], 1)
        self.assertAlmostEqual(group["own_ce_clean_mean"], 4.0)
        self.assertAlmostEqual(group["paired_own_ce_delta_mean"], 0.2)
        row = result["rows"][0]
        self.assertAlmostEqual(row["offdiag_ce_l1_mean_abs_change"], 0.2 / 2)
        self.assertEqual(row["index"], 0)


if __name__ == "__main__":
    unittest.main()
