import unittest

import torch

from dev.probe_native_paired_data import audit_image_ids, summarize


class NativePairedDataAuditTests(unittest.TestCase):
    def test_image_ids_unique_duplicate_and_missing(self):
        self.assertEqual(
            audit_image_ids(["10", "20", "30"])["duplicate_ids"], [])
        duplicate = audit_image_ids(["10", "20", "10", None])
        self.assertEqual(duplicate["available"], 3)
        self.assertEqual(duplicate["unique"], 2)
        self.assertEqual(duplicate["duplicate_ids"], ["10"])
        self.assertEqual(duplicate["missing_indices"], [3])
        missing = audit_image_ids([None, None])
        self.assertEqual(missing["available"], 0)
        self.assertEqual(missing["missing_indices"], [0, 1])

    def test_retrieval_summary_identity_and_chance(self):
        sim = torch.eye(4)
        out = summarize(sim)
        self.assertEqual(out["i2t_top1"], 1.0)
        self.assertEqual(out["t2i_top1"], 1.0)
        self.assertEqual(out["own_rank_mean_zero_best"], 0.0)
        self.assertEqual(out["own_better_than_other_count"], 4)
        self.assertEqual(summarize(torch.zeros(4, 4))["n"], 4)
        self.assertEqual(summarize(torch.zeros(1, 1)), {"n": 1})


if __name__ == "__main__":
    unittest.main()
