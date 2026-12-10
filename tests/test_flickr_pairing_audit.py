import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dev.audit_flickr_parquet_pairing import (
    audit_split,
    image_id_from_path,
    normalized,
)


class _FakeDataset:
    def __init__(self, rows):
        self.rows = rows

    def cast_column(self, _name, _feature):
        return self

    def __iter__(self):
        return iter(self.rows)


class FlickrPairingAuditTests(unittest.TestCase):
    def test_normalization_ignores_entities_punctuation_whitespace(self):
        self.assertEqual(normalized("Boy 's dog ."), normalized("boy's dog."))
        self.assertEqual(normalized("cats &amp; dogs"), normalized("cats & dogs"))
        self.assertEqual(image_id_from_path("/x/12345.jpg"), "12345")
        self.assertIsNone(image_id_from_path("/x/no-id"))

    def test_audit_matches_captions_and_reports_duplicate_id(self):
        rows = [
            {"image": {"path": "/images/42.jpg"},
             "caption": ["A dog 's tail .", "Two cats."]},
            {"image": {"path": "/images/42.jpg"}, "caption": ["wrong"]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            sentences = Path(tmp)
            (sentences / "42.txt").write_text(
                "A dog 's tail .\nTwo cats .\n", encoding="utf-8")
            with patch("dev.audit_flickr_parquet_pairing.load_dataset",
                       return_value=_FakeDataset(rows)):
                result = audit_split(
                    {"data_files": ["fake.parquet"], "image_key": "image",
                     "text_key": "caption"}, sentences_dir=sentences)
        self.assertEqual(result["row_count"], 2)
        self.assertEqual(result["unique_image_id_count"], 1)
        self.assertEqual(result["duplicate_image_ids"], {"42": 2})
        self.assertEqual(result["first_caption_match_count"], 1)
        self.assertEqual(result["all_captions_matched_count"], 1)
        self.assertEqual(result["rows"][0]["matched_caption_indices"], [0, 1])
        self.assertEqual(result["rows"][1]["status"], "NO_CAPTION_MATCH")

    def test_missing_official_sentences_is_not_a_match(self):
        rows = [{"image": {"path": "/images/99.jpg"}, "caption": ["x"]}]
        with tempfile.TemporaryDirectory() as tmp:
            with patch("dev.audit_flickr_parquet_pairing.load_dataset",
                       return_value=_FakeDataset(rows)):
                result = audit_split(
                    {"data_files": ["fake.parquet"]},
                    sentences_dir=Path(tmp))
        self.assertEqual(result["status_counts"],
                         {"MISSING_OFFICIAL_SENTENCES": 1})
        self.assertFalse(result["rows"][0]["first_caption_match"])


if __name__ == "__main__":
    unittest.main()
