import json
import tempfile
import unittest
from pathlib import Path

from dev.analyze_query_region_g0c import interaction, split_halves
from dev.prepare_opposite_region_review import opposition
from dev.probe_query_region_g0c import load_reviewed_pairs, reviewed_match


class OppositionTests(unittest.TestCase):
    def test_color_requires_disjoint_poles_and_shared_head(self):
        self.assertEqual(opposition("red coat", "blue coat"), "color")
        self.assertIsNone(opposition("red coat", "blue hat"))
        self.assertIsNone(opposition("red coat", "red hat"))

    def test_gender_rejects_compound_span(self):
        self.assertEqual(opposition("the man", "the woman"), "gender")
        self.assertIsNone(opposition("a man and woman", "a dog"))

    def test_size_and_side(self):
        self.assertEqual(opposition("small dog", "large dog"), "size")
        self.assertIsNone(opposition("small dog", "large ball"))
        self.assertEqual(opposition("left man", "right man"), "spatial")

    def test_entity_kind_is_not_color_or_size(self):
        self.assertEqual(opposition("a dog", "a cat"), "entity_kind")
        self.assertIsNone(opposition("a dog", "a bus"))


class ReviewedManifestTests(unittest.TestCase):
    def test_accepted_requires_reason_and_reviewer(self):
        candidate = {"candidate_id": "x", "image_id": "1",
                     "review": {"status": "accepted", "reason": "", "reviewed_by": None}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nominations.json"
            path.write_text(json.dumps({"candidates": [candidate]}))
            with self.assertRaises(ValueError):
                load_reviewed_pairs(path)
            candidate["review"].update(reason="distinct people", reviewed_by="visual-review")
            path.write_text(json.dumps({"candidates": [candidate]}))
            _payload, accepted = load_reviewed_pairs(path)
            self.assertEqual(len(accepted["1"]), 1)

    def test_reviewed_match_checks_identity_and_geometry(self):
        candidate = {"p": {"occurrence": 0, "chain_id": "10", "box_index": 2,
                           "phrase": "red coat"},
                     "q": {"occurrence": 1, "chain_id": "11", "box_index": 5,
                           "phrase": "blue coat"}}
        p = {"occurrence": 0, "chain_id": "10", "phrase": "red coat"}
        q = {"occurrence": 1, "chain_id": "11", "phrase": "blue coat"}
        self.assertTrue(reviewed_match(candidate, p, q, 2, 5))
        self.assertFalse(reviewed_match(candidate, p, q, 3, 5))
        self.assertFalse(reviewed_match(candidate, p, q, 2, 6))


class EndpointTests(unittest.TestCase):
    def test_correct_minus_shuffle_gain_equals_shuffle_minus_correct_ce(self):
        allmask = [8.0, 8.5, 7.5, 8.2]
        correct = [6.0, 7.0, 6.5, 7.2]
        shuffle = [6.4, 6.8, 6.1, 7.0]
        gain_c = [m - c for m, c in zip(allmask, correct)]
        gain_s = [m - s for m, s in zip(allmask, shuffle)]
        direct = [s - c for s, c in zip(shuffle, correct)]
        self.assertAlmostEqual(
            interaction(gain_c) - interaction(gain_s), interaction(direct), places=12)

    def test_global_image_order_uses_window_offset(self):
        rows = [{"window": "128", "image_order": 400},
                {"window": "564", "image_order": 0},
                {"window": "564", "image_order": 20}]
        halves = split_halves(rows, cutoff=564)
        self.assertEqual(len(halves["first"]), 1)
        self.assertEqual(len(halves["second"]), 2)


if __name__ == "__main__":
    unittest.main()
