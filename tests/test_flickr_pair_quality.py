import unittest

from dev.audit_flickr_pair_quality import (
    caption_audit,
    donor_quality,
    image_id_from_path,
    normalize_caption,
    transformed_rgb_bytes,
)


class FlickrPairQualityTests(unittest.TestCase):
    def test_caption_audit_separates_within_image_and_cross_image_repeats(self):
        train = [
            {"image_id": "1", "captions": ["A dog runs", "a dog runs!", "Two dogs"]},
            {"image_id": "2", "captions": ["A dog runs", "A cat sits"]},
        ]
        ev = [
            {"image_id": "3", "captions": ["An unrelated caption"]},
            {"image_id": "4", "captions": ["A dog runs"]},
        ]
        out = caption_audit({"train": train, "eval": ev})
        self.assertEqual(out["train"]["parquet_rows"], 2)
        self.assertEqual(out["train"]["cross_image_shared_captions"]["groups"], 1)
        self.assertEqual(out["eval"]["cross_image_shared_captions"]["groups"], 0)
        overlap = out["train_eval_overlap"]
        self.assertEqual(overlap["shared_first_caption_count"], 1)
        self.assertEqual(overlap["eval_first_rows_with_train_match"], 1)
        self.assertEqual(overlap["shared_image_id_count"], 0)

    def test_donor_quality_marks_same_image_and_lexical_overlap(self):
        rows = [
            {"image_id": "1", "caption": "A dog runs through grass"},
            {"image_id": "1", "caption": "A dog runs through grass"},
            {"image_id": "2", "caption": "A cat sleeps indoors"},
        ]
        out = donor_quality(rows, [(0, 1), (1, 2)], random_pairs=8)
        actual = out["actual_donors"]
        self.assertEqual(actual["n"], 2)
        self.assertEqual(actual["same_image_id_count"], 1)
        self.assertEqual(actual["same_caption_count"], 1)
        self.assertGreater(actual["jaccard_mean"], 0)
        self.assertEqual(len(out["records"]), 2)

    def test_image_id_and_transformed_rgb_hash_are_stable(self):
        self.assertEqual(image_id_from_path("/x/12345.jpg"), "12345")
        self.assertIsNone(image_id_from_path("<embedded-bytes>"))
        from PIL import Image
        image = Image.new("RGB", (9, 7), color=(10, 20, 30))
        a = transformed_rgb_bytes(image, 4)
        b = transformed_rgb_bytes(image, 4)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 4 * 4 * 3)
        self.assertEqual(normalize_caption(" A  DOG’s "), normalize_caption("a dog’s"))


if __name__ == "__main__":
    unittest.main()
