"""P0 最小 JEPA 阶梯的阶段门测试。"""

import unittest

from model.config import build_config
from training.losses import ladder_gates


class LadderGatesTests(unittest.TestCase):
    def test_full_is_identity(self):
        g = ladder_gates("full")
        self.assertEqual(g, {"image": 1.0, "text": 1.0, "cross": 1.0, "decoder": 1.0})

    def test_stage_progression(self):
        self.assertEqual(ladder_gates("image"),
                         {"image": 1.0, "text": 0.0, "cross": 0.0, "decoder": 0.0})
        for stage in ("text", "shared"):
            self.assertEqual(ladder_gates(stage),
                             {"image": 1.0, "text": 1.0, "cross": 0.0, "decoder": 0.0})
        self.assertEqual(ladder_gates("cross"),
                         {"image": 1.0, "text": 1.0, "cross": 1.0, "decoder": 0.0})
        self.assertEqual(ladder_gates("decoder"),
                         {"image": 1.0, "text": 1.0, "cross": 1.0, "decoder": 1.0})

    def test_invalid_stage_rejected(self):
        with self.assertRaises(ValueError):
            ladder_gates("unknown")

    def test_config_roundtrip(self):
        cfg = build_config("tiny", ladder_stage="cross")
        self.assertEqual(cfg.ladder_stage, "cross")
        cfg2 = build_config("tiny")
        self.assertEqual(cfg2.ladder_stage, "full")


if __name__ == "__main__":
    unittest.main()
