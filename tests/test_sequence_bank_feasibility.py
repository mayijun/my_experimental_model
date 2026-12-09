import unittest

import torch

from dev.probe_sequence_bank_feasibility import (
    bank_record,
    fifo_windows,
    length_extreme_subset,
)


class SequenceBankFeasibilityTests(unittest.TestCase):
    def test_fifo_windows_capacity_and_stride(self):
        rows = torch.randn(10, 4)
        lengths = torch.arange(1, 11)
        windows = list(fifo_windows(rows, lengths, 4, stride=3))
        self.assertEqual([end for end, _, _ in windows], [4, 7, 10])
        for _, x, n in windows:
            self.assertEqual(x.shape, (4, 4))
            self.assertEqual(n.shape, (4,))
        self.assertEqual(list(fifo_windows(rows, lengths, 12)), [])
        self.assertEqual(list(fifo_windows(rows, lengths, 1)), [])

    def test_rank_cap_and_singleton(self):
        rec = bank_record(torch.randn(4, 8), torch.tensor([3, 4, 5, 6]))
        self.assertEqual(rec["rank_cap"], 3)
        self.assertLessEqual(rec["rank99"], 3)
        one = bank_record(torch.zeros(1, 8), torch.tensor([3]))
        self.assertFalse(one["valid"])
        self.assertEqual(one["rank_cap"], 0)

    def test_length_extreme_control_preserves_rows(self):
        rows = torch.arange(12, dtype=torch.float32).reshape(6, 2)
        lengths = torch.tensor([6, 1, 5, 2, 4, 3])
        kept_rows, kept_lengths = length_extreme_subset(rows, lengths, 6)
        self.assertEqual(kept_rows.shape, rows.shape)
        self.assertEqual(sorted(kept_lengths.tolist()), sorted(lengths.tolist()))
        self.assertIsNone(length_extreme_subset(rows[:5], lengths[:5], 5))


if __name__ == "__main__":
    unittest.main()
