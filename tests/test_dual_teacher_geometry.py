import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.probe_dual_teacher_geometry import (
    _scores,
    direct_z_baseline,
    fit_maps,
)


class DualTeacherGeometryTests(unittest.TestCase):
    def test_fit_maps_predict_raw_teacher_coordinates_not_standardized(self):
        gen = torch.Generator().manual_seed(7)
        n, d, teacher_dim = 36, 5, 7
        x = torch.randn(n, d, generator=gen, dtype=torch.float64)
        y = x[:, :3] @ torch.randn(3, teacher_dim, generator=gen,
                                   dtype=torch.float64)
        # Deliberately large offset/scale so standardized predictions cannot
        # be mistaken for raw teacher coordinates.
        y = y * 8.0 + 12.0
        arrays = {"x": x, "teacher": y}
        train = torch.arange(0, 24)
        val = torch.arange(24, 30)
        test = torch.arange(30, 36)
        maps = fit_maps(arrays, train, val, test, "teacher", ["x"], [0.1, 1.0])
        result = maps["x"]
        self.assertGreater(result["r2_raw"], 0.99)
        self.assertGreater(result["self_vs_true"]["mean_top1"], 1.0 / 6.0)
        self.assertTrue(torch.allclose(result["center"], y[train].mean(0)))

    def test_direct_z_baseline_reports_same_holdout(self):
        gen = torch.Generator().manual_seed(3)
        arrays = {
            "image_source": torch.randn(20, 4, generator=gen),
            "text_source": torch.randn(20, 4, generator=gen),
            "image_prez": torch.randn(20, 4, generator=gen),
            "text_prez": torch.randn(20, 4, generator=gen),
        }
        out = direct_z_baseline(arrays, torch.arange(12), torch.arange(12, 20))
        self.assertEqual(out["image_source__VS__text_source"]
                         ["raw_cosine"]["n"], 8)

    def test_centered_scores_use_supplied_center(self):
        a = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
        b = a.clone()
        raw = _scores(a, b, torch.zeros(2), mode="centered_dot")
        shifted = _scores(a, b, torch.tensor([10.0, 0.0]),
                          mode="centered_dot")
        self.assertFalse(torch.allclose(raw, shifted))


if __name__ == "__main__":
    unittest.main()
