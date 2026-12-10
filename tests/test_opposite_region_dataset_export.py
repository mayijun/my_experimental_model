import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from dev.build_opposite_region_dataset import (
    export_split, merge_nominations, validate_candidate,
)


def candidate(cid="img:0:1:color", p_box=0, q_box=1, p_chain="10", q_chain="11"):
    return {
        "candidate_id": cid,
        "image_id": "img",
        "image_order": 0,
        "contrast_type": "color",
        "image_width": 20,
        "image_height": 10,
        "p": {"occurrence": 0, "phrase": "red coat", "chain_id": p_chain,
              "box_index": p_box, "box": [1, 1, 8, 8]},
        "q": {"occurrence": 1, "phrase": "blue coat", "chain_id": q_chain,
              "box_index": q_box, "box": [10, 1, 18, 8]},
        "review": {"status": "accepted", "reason": "distinct garments",
                   "reviewed_by": "test-reviewer"},
    }


class DatasetExportTests(unittest.TestCase):
    def setUp(self):
        self.sentence = {"phrases": [
            {"phrase": "red coat", "phrase_id": "10", "first_word_index": 0},
            {"phrase": "blue coat", "phrase_id": "11", "first_word_index": 2},
        ]}
        self.anno = {"boxes": {"10": [[1, 1, 8, 8]], "11": [[10, 1, 18, 8]]}}
        self.boxes = [
            {"chain_id": "10", "box": [1, 1, 8, 8]},
            {"chain_id": "11", "box": [10, 1, 18, 8]},
        ]

    def test_valid_candidate_and_chain_mismatch(self):
        validate_candidate(candidate(), self.sentence, self.anno, self.boxes, (20, 10))
        bad = candidate(p_chain="99")
        with self.assertRaisesRegex(ValueError, "chain"):
            validate_candidate(bad, self.sentence, self.anno, self.boxes, (20, 10))

    def test_overlapping_negative_chain_rejected(self):
        boxes = [
            {"chain_id": "10", "box": [1, 1, 8, 8]},
            {"chain_id": "11", "box": [10, 1, 18, 8]},
            {"chain_id": "11", "box": [2, 2, 7, 7]},
        ]
        row = candidate(q_box=2, q_chain="11")
        row["q"]["box"] = [2, 2, 7, 7]
        with self.assertRaisesRegex(ValueError, "overlaps"):
            validate_candidate(row, self.sentence, self.anno, boxes, (20, 10))

    def test_merge_rejects_conflicting_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.json"
            b = Path(tmp) / "b.json"
            base = {"split": "train", "candidates": [candidate()]}
            a.write_text(json.dumps(base))
            changed = candidate()
            changed["contrast_type"] = "gender"
            b.write_text(json.dumps({"split": "train", "candidates": [changed]}))
            with self.assertRaisesRegex(ValueError, "conflicting duplicate"):
                merge_nominations([a, b], "train")

    def test_export_writes_pair_and_two_directions_without_changing_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entities = root / "entities"
            images = root / "images"
            out = root / "out"
            (entities / "Annotations").mkdir(parents=True)
            (entities / "Sentences").mkdir(parents=True)
            images.mkdir()
            Image.new("RGB", (20, 10), (120, 120, 120)).save(images / "img.jpg")
            (entities / "Sentences" / "img.txt").write_text("placeholder")
            # export_split parses official text, so write a minimal annotated sentence.
            (entities / "Sentences" / "img.txt").write_text(
                "[/EN#10/clothing red coat] and [/EN#11/clothing blue coat] .\n")
            (entities / "Annotations" / "img.xml").write_text(
                "<annotation><size><width>20</width><height>10</height></size>"
                "<object><name>10</name><bndbox><xmin>2</xmin><ymin>2</ymin>"
                "<xmax>9</xmax><ymax>9</ymax></bndbox></object>"
                "<object><name>11</name><bndbox><xmin>11</xmin><ymin>2</ymin>"
                "<xmax>19</xmax><ymax>9</ymax></bndbox></object></annotation>")
            reviewed = root / "reviewed.json"
            payload = {"split": "train", "review_freeze": {"frozen": True},
                       "candidates": [candidate()]}
            reviewed.write_text(json.dumps(payload))
            code = export_split(reviewed, entities, images, out, "train")
            self.assertEqual(code, 0)
            pairs = [json.loads(x) for x in (out / "pairs.jsonl").read_text().splitlines()]
            samples = [json.loads(x) for x in (out / "samples.jsonl").read_text().splitlines()]
            self.assertEqual(len(pairs), 1)
            self.assertEqual([x["direction"] for x in samples], ["p", "q"])
            self.assertTrue(all(Path(out / x["positive"]["crop"]).is_file() for x in samples))
            self.assertEqual(pairs[0]["review"]["reviewed_by"], "test-reviewer")
            summary = json.loads((out / "export_summary.json").read_text())
            self.assertEqual(summary["errors"], [])
            self.assertEqual(summary["images"], 1)


if __name__ == "__main__":
    unittest.main()
