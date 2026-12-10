import unittest

from dev.analyze_token_source_records import sequence_bootstrap, summarize


class TokenSourceRecordTests(unittest.TestCase):
    def test_sequence_bootstrap_and_groups(self):
        rows = []
        for i in range(4):
            for q in range(3):
                rows.append({"index": i, "content_position": q, "is_content": q > 0,
                             "valid_length": 10 + i, "own_ce": 5.0,
                             "other_ce": 5.0 + (i - 1.5) * 0.01,
                             "zero_attention_ce": 5.2})
        result = summarize(rows)
        self.assertEqual(result["groups"]["content"]["n_tokens"], 8)
        self.assertEqual(result["groups"]["special"]["n_tokens"], 4)
        ci = result["groups"]["all"]["other_delta"]
        self.assertEqual(ci["n_sequences"], 4)
        self.assertEqual(len(ci["ci95_sequence_bootstrap"]), 2)
        self.assertIsNone(sequence_bootstrap([], lambda r: 0.0))
        self.assertEqual(summarize([])["n_records"], 0)


if __name__ == "__main__":
    unittest.main()
