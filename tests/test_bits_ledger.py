import json
import math
import tempfile
import unittest
from pathlib import Path

from dev.common.bits_ledger import (
    NATS_TO_BITS,
    build_ledger,
    condition_summary,
    load_ledger_file,
    nats_to_bits,
    paired_gain,
)
from dev.probe_bits_ledger import _csv_rows


class BitsLedgerTests(unittest.TestCase):
    def test_nats_to_bits_and_non_finite(self):
        self.assertAlmostEqual(nats_to_bits(math.log(2.0)), 1.0)
        self.assertIsNone(nats_to_bits(None))
        self.assertIsNone(nats_to_bits(float("nan")))

    def test_condition_summary_distinguishes_macro_token_and_target_set(self):
        rows = [
            {"own": 1.0, "n_tokens": 2},
            {"own": 2.0, "n_tokens": 6},
        ]
        summary = condition_summary(rows, "own")
        self.assertEqual(summary["n_target_tokens"], 8)
        self.assertAlmostEqual(
            summary["bits_per_token_sequence_macro"], 1.5 * NATS_TO_BITS)
        self.assertAlmostEqual(
            summary["bits_per_token_token_weighted"], 1.75 * NATS_TO_BITS)
        self.assertAlmostEqual(
            summary["bits_per_target_set_mean"], 7.0 * NATS_TO_BITS)

    def test_paired_gain_direction_and_weighting(self):
        rows = [
            {"own": 1.0, "other": 1.5, "n_tokens": 2},
            {"own": 2.0, "other": 1.8, "n_tokens": 4},
        ]
        gain = paired_gain(rows, "own", "other", bootstrap_draws=0)
        self.assertEqual(gain["n_sequences"], 2)
        self.assertEqual(gain["worse_count"], 1)
        self.assertEqual(gain["better_count"], 1)
        self.assertAlmostEqual(
            gain["bits_per_token_sequence_macro"], 0.15 * NATS_TO_BITS)
        self.assertAlmostEqual(
            gain["bits_per_token_token_weighted"], (0.2 / 6.0) * NATS_TO_BITS)
        self.assertAlmostEqual(
            gain["bits_per_target_set_mean"], 0.1 * NATS_TO_BITS)
        self.assertIsNone(gain["ci95_bits_per_token_sequence_macro"])

    def test_missing_token_counts_do_not_invent_caption_bits(self):
        rows = [{"own": 6.0, "other": 6.1}]
        summary = condition_summary(rows, "own")
        gain = paired_gain(rows, "own", "other", bootstrap_draws=0)
        self.assertIsNone(summary["n_target_tokens"])
        self.assertIsNone(summary["bits_per_token_token_weighted"])
        self.assertIsNone(summary["bits_per_target_set_mean"])
        self.assertAlmostEqual(
            gain["bits_per_token_sequence_macro"], 0.1 * NATS_TO_BITS)
        self.assertIsNone(gain["bits_per_target_set_mean"])

    def test_source_json_parser_and_csv_target_set_bits(self):
        raw = {
            "ckpt": "generic.pt",
            "mean_own_ce": 1.0,
            "all_mask_query": True,
            "decoder_fp32_only": True,
            "records": [
                {"index": 0, "n_ce": 3, "own": 1.0, "other": 1.2,
                 "zero_attention": 1.1},
                {"index": 1, "n_ce": 5, "own": 2.0, "other": 1.9,
                 "zero_attention": 2.2},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            ledger = load_ledger_file(path, bootstrap_draws=0,
                                       include_records=True)
            self.assertEqual(ledger["format"], "crossmodal-source-v1")
            self.assertIn("no-image-source prior", ledger["zero_semantics"])
            self.assertEqual(ledger["conditions"]["own"]["n_target_tokens"], 8)
            rows = _csv_rows({"files": [ledger]})
            self.assertAlmostEqual(
                rows[0]["G_other_minus_own_bits_per_target_set"],
                0.2 * 3 * NATS_TO_BITS)
            self.assertAlmostEqual(
                rows[0]["zero_attention_bits_per_target_set"],
                1.1 * 3 * NATS_TO_BITS)

    def test_ce32_parser_uses_other_mean_without_token_counts(self):
        raw = {
            "ckpt": "generic.pt",
            "candidates": 32,
            "modes": {"allmask": {}},
            "records": [{
                "index": 0,
                "modes": {"allmask": {
                    "own": 6.0,
                    "other_mean": 6.01,
                    "ce": [6.0, 6.01] * 16,
                }},
            }, {
                "index": 1,
                "modes": {"allmask": {
                    "own": 6.01,
                    "other_mean": 6.0,
                    "ce": [6.0, 6.01] * 16,
                }},
            }],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ce32.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            ledger = load_ledger_file(path, ce_mode="allmask",
                                       bootstrap_draws=0, include_records=True)
            self.assertEqual(ledger["format"], "crossmodal-ce32-v1")
            self.assertIsNone(
                ledger["conditions"]["own"]["n_target_tokens"])
            self.assertIsNone(
                ledger["gains"]["other_minus_own"]["bits_per_target_set_mean"])
            self.assertEqual(ledger["gains"]["shuffle_minus_own"]["n_sequences"], 2)
            for record in ledger["records"] if "records" in ledger else []:
                self.assertNotEqual(record["index"],
                                    record["shuffle_candidate_index"])
            self.assertEqual(ledger["protocol"]["shuffle_invalid_own_index"], 0)
            self.assertTrue(any("没有保存每行目标 token 数" in warning
                                for warning in ledger["warnings"]))

    def test_source_token_breakdown_converted_to_bits(self):
        raw = {
            "mean_own_ce": 1.0,
            "token_breakdown": {"content": {
                "n_tokens": 4,
                "n_sequences": 2,
                "own_sum": 8.0,
                "other_sum": 8.8,
                "zero_sum": 7.6,
                "own_ce": 2.0,
                "other_ce": 2.2,
                "zero_attention_ce": 1.9,
                "other_minus_own": 0.2,
                "zeroattn_minus_own": -0.1,
            }},
            "records": [{"n_ce": 4, "own": 2.0, "other": 2.2,
                         "zero_attention": 1.9}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            ledger = load_ledger_file(path, bootstrap_draws=0)
            group = ledger["token_breakdown"]["content"]
            self.assertEqual(group["n_tokens"], 4)
            self.assertAlmostEqual(
                group["G_other_minus_own_bits_per_token"],
                0.2 * NATS_TO_BITS)
            self.assertAlmostEqual(
                group["G_other_minus_own_bits_total"],
                0.8 * NATS_TO_BITS)
            self.assertAlmostEqual(
                group["G_zero_minus_own_bits_total"],
                -0.4 * NATS_TO_BITS)

    def test_build_ledger_rejects_unknown_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps({"records": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                build_ledger([path])


if __name__ == "__main__":
    unittest.main()
