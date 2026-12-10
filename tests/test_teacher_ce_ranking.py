import json
import tempfile
import unittest
from pathlib import Path

import torch

from dev.analyze_teacher_ce_ranking import (
    analyze_matrix,
    residualize_two_way,
    spearman,
    main,
)


class TeacherCERankingTests(unittest.TestCase):
    def test_spearman_with_ties_and_constant_input(self):
        self.assertAlmostEqual(spearman([1, 2, 3], [3, 2, 1]), -1.0, places=10)
        self.assertAlmostEqual(spearman([1, 2, 2, 4], [10, 20, 20, 40]), 1.0, places=10)
        self.assertIsNone(spearman([1, 1, 1], [1, 2, 3]))

    def test_two_way_residual_removes_row_and_column_main_effects(self):
        n = 4
        base = [[((i + 1) * (j + 3) % 7) - 3 for j in range(n)] for i in range(n)]
        row = [0.5 * i - 1 for i in range(n)]
        col = [-0.25 * j + 0.4 for j in range(n)]
        matrix = [[base[i][j] + row[i] + col[j] for j in range(n)] for i in range(n)]
        residual = residualize_two_way(matrix)
        expected = residualize_two_way(base)
        for i in range(n):
            for j in range(n):
                self.assertAlmostEqual(residual[i][j], expected[i][j], places=10)
        for i in range(n):
            self.assertAlmostEqual(sum(residual[i]) / n, 0.0, places=10)
        for j in range(n):
            self.assertAlmostEqual(sum(residual[i][j] for i in range(n)) / n, 0.0, places=10)

    def test_high_teacher_candidate_groups_follow_orientation(self):
        # Rows are captions i and columns are source images j.  Caption 0 finds
        # image 2 most similar among non-own candidates; its CE is set higher.
        teacher = [
            [1.0, 0.1, 0.9, 0.2],
            [0.1, 1.0, 0.3, 0.4],
            [0.2, 0.3, 1.0, 0.5],
            [0.4, 0.2, 0.1, 1.0],
        ]
        ce = [[2.0 + 0.01 * j for j in range(4)] for i in range(4)]
        ce[0][2] = 9.0
        result = analyze_matrix(ce, teacher, n_high=1)
        row = result["rows"][0]
        self.assertEqual(row["high_teacher_indices"], [2])
        self.assertEqual(row["high_teacher_ce_mean"], 9.0)
        self.assertGreater(row["high_minus_low_ce"], 0)
        self.assertEqual(result["n"], 4)

    def test_cli_uses_local_skip_indices_and_complete_ce_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe = root / "probes"
            probe.mkdir()
            records = []
            for i in range(3):
                ce = [5.0 + 0.1 * j for j in range(3)]
                records.append({
                    "index": i,
                    "modes": {
                        "context": {"ce": ce, "own": ce[i],
                                    "other_minus_own": 0.0,
                                    "own_rank_zero_best": 0, "top1": False},
                        "allmask": {"ce": ce, "own": ce[i],
                                    "other_minus_own": 0.0,
                                    "own_rank_zero_best": 0, "top1": False},
                    },
                })
            (probe / "arm_ce32_skip0_valid.json").write_text(json.dumps({
                "skip": 0, "records": records}))
            features = root / "teacher.pt"
            torch.save({"image_projected": torch.eye(3),
                        "text_projected": torch.eye(3),
                        "model": "test", "attention_mask": "valid"}, features)
            output = root / "analysis.json"
            main([str(probe), "--arm", "arm",
                  "--teacher-skip", f"0={features}", "--output", str(output)])
            data = json.loads(output.read_text())
            self.assertEqual(set(data["groups"]),
                             {"skip0/valid/context", "skip0/valid/allmask"})
            self.assertEqual(data["groups"]["skip0/valid/context"]["n"], 3)


if __name__ == "__main__":
    unittest.main()
