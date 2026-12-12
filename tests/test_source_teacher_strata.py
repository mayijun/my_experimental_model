import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dev.analyze_source_teacher_strata import main as analyze_main


class SourceTeacherStrataTests(unittest.TestCase):
    def test_global_indices_and_nats_to_bits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = np.eye(4, dtype=np.float32)
            text = np.eye(4, dtype=np.float32)
            for i in range(1, 4):
                image[i, 0] = 1.0
                image[i] /= np.linalg.norm(image[i])
            # Row 0 has high own margin; other rows have a better wrong candidate.
            features = root / "teacher.npz"
            np.savez(features, teacher_image=image, teacher_text=text)
            probe = root / "source.json"
            records = [
                {"index": 0, "source_index": 0, "n_ce": 2,
                 "delta_other_minus_own": math.log(2.0),
                 "delta_zeroattn_minus_own": -math.log(2.0)},
                {"index": 1, "source_index": 2, "n_ce": 6,
                 "delta_other_minus_own": 0.0,
                 "delta_zeroattn_minus_own": 0.0},
            ]
            probe.write_text(json.dumps({"ckpt": "x", "records": records}))
            output = root / "summary.json"
            rc = analyze_main([
                str(probe), "--teacher-features", str(features),
                "--threshold", "0.5", "--bootstrap-draws", "0",
                "--output", str(output),
            ])
            self.assertEqual(rc, 0)
            result = json.loads(output.read_text())
            groups = result["files"][0]["groups"]
            self.assertEqual(groups["high"]["n"], 1)
            self.assertEqual(groups["low"]["n"], 1)
            self.assertAlmostEqual(
                groups["high"]["other_minus_own_bits_per_query_mean"], 1.0)
            self.assertAlmostEqual(
                groups["all"]["other_minus_own_bits_per_token_weighted"], 0.25)
            self.assertAlmostEqual(
                groups["high"]["zeroattn_minus_own_bits_per_query_mean"], -1.0)

    def test_legacy_index_base_requires_explicit_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            features = root / "teacher.npz"
            np.savez(features, teacher_image=np.eye(3, dtype=np.float32),
                     teacher_text=np.eye(3, dtype=np.float32))
            probe = root / "source.json"
            probe.write_text(json.dumps({"records": [
                {"index": 0, "n_ce": 1, "delta_other_minus_own": 0.0,
                 "delta_zeroattn_minus_own": 0.0},
            ]}))
            output = root / "out.json"
            with self.assertRaises(SystemExit):
                analyze_main([str(probe), "--teacher-features", str(features),
                              "--threshold", "0.0", "--bootstrap-draws", "0",
                              "--output", str(output)])
            rc = analyze_main([
                str(probe), "--teacher-features", str(features),
                "--threshold", "0.0", "--index-base", "2",
                "--bootstrap-draws", "0", "--output", str(output)])
            self.assertEqual(rc, 0)
            result = json.loads(output.read_text())
            self.assertEqual(result["files"][0]["first_source_row"], 2)


if __name__ == "__main__":
    unittest.main()
