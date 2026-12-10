import json
import tempfile
import unittest
from pathlib import Path

import torch

from dev.probe_sequence_within_spectrum import main, summarize_group


class SequenceWithinSpectrumTests(unittest.TestCase):
    def test_variable_length_v_and_w_have_distinct_exact_normalizations(self):
        torch.manual_seed(134)
        rows = [torch.randn(3, 4), torch.randn(9, 4)]
        rec = summarize_group(rows, 4)
        self.assertEqual((rec["n"], rec["g"], rec["nu"]), (12, 2, 10))

        w = torch.zeros(4, 4)
        v = torch.zeros(4, 4)
        for x in rows:
            xc = x - x.mean(0)
            c_g = xc.t() @ xc
            w += c_g
            v += c_g / x.size(0)
        self.assertAlmostEqual(
            rec["trace_w_over_n"], float(w.diagonal().sum() / 12), places=5)
        self.assertAlmostEqual(
            rec["trace_v_over_g"], float(v.diagonal().sum() / 2), places=5)
        self.assertGreater(rec["w_v_cov_max_abs_diff"], 1e-4)
        self.assertAlmostEqual(rec["max_group_token_weight"], 9 / 12, places=6)
        self.assertAlmostEqual(rec["equal_group_weight"], 1 / 2, places=6)

    def test_equal_lengths_make_sequence_equal_and_token_weighted_covariances_equal(self):
        torch.manual_seed(135)
        rows = [torch.randn(5, 3), torch.randn(5, 3), torch.randn(5, 3)]
        rec = summarize_group(rows, 3)
        self.assertLess(rec["w_v_cov_max_abs_diff"], 1e-6)
        self.assertAlmostEqual(rec["trace_w_over_n"], rec["trace_v_over_g"], places=5)
        for metric in ("pr_over_d", "rank99", "top1_energy", "total_trace"):
            w_value = rec["W"][metric]
            v_value = rec["V"][metric]
            if isinstance(w_value, int):
                self.assertEqual(w_value, v_value)
            else:
                self.assertAlmostEqual(w_value, v_value, places=5)

    def test_singletons_have_zero_within_but_nonzero_between(self):
        rows = [torch.randn(1, 3), torch.randn(1, 3)]
        rec = summarize_group(rows, 3)
        self.assertEqual(rec["W"]["rank99"], None)
        self.assertFalse(rec["W"]["valid"])
        self.assertEqual(rec["V"]["total_trace"], 0.0)
        self.assertEqual(rec["B"]["rank99"], 1)
        self.assertEqual(rec["length_cv"], 0.0)

    def test_cli_preserves_sample_index_and_writes_v_metrics(self):
        torch.manual_seed(136)
        samples = []
        for index in (7, 11):
            rows = torch.randn(4, 3)
            samples.append({"index": index, "text_rows": rows,
                            "text_mean": rows.mean(0)})
        with tempfile.TemporaryDirectory() as tmp:
            features = Path(tmp) / "features.pt"
            output = Path(tmp) / "summary.json"
            torch.save({"ckpt": "test-ckpt", "samples": samples}, features)
            main([str(features), "--modality", "text", "--chunk-sizes", "2",
                  "--output", str(output)])
            data = json.loads(output.read_text())
        rec = data["chunks"]["2"]["records"][0]
        self.assertEqual(rec["start_index"], 7)
        self.assertIn("V_pr_over_d", rec)
        self.assertEqual(data["ckpt"], "test-ckpt")
        self.assertIn("not independent", data["boundary"])
        self.assertIn("No gradient", data["boundary"])


if __name__ == "__main__":
    unittest.main()
