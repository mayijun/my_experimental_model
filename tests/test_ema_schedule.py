"""§2.2.31 目标 EMA 的 cosine 调度：端点、单调、截断与配置校验。"""

import unittest
from types import SimpleNamespace

from model.config import build_config
from training.train import ema_decay_at


class EmaScheduleTests(unittest.TestCase):
    def _cosine(self):
        return SimpleNamespace(
            ema_decay=0.996, ema_decay_schedule="cosine",
            ema_decay_start=0.996, ema_decay_end=1.0)

    def test_constant_is_identity(self):
        cfg = SimpleNamespace(ema_decay=0.99, ema_decay_schedule="constant")
        self.assertEqual(ema_decay_at(5, 100, cfg), 0.99)
        self.assertEqual(ema_decay_at(100, 100, cfg), 0.99)
        # 缺省字段也走 constant。
        cfg2 = SimpleNamespace(ema_decay=0.99)
        self.assertEqual(ema_decay_at(1, 10, cfg2), 0.99)

    def test_cosine_endpoints_monotone_and_midpoint(self):
        cfg = self._cosine()
        self.assertAlmostEqual(ema_decay_at(0, 100, cfg), 0.996, places=9)
        self.assertAlmostEqual(ema_decay_at(100, 100, cfg), 1.0, places=9)
        self.assertAlmostEqual(ema_decay_at(50, 100, cfg), 0.998, places=9)
        vals = [ema_decay_at(t, 100, cfg) for t in range(0, 101, 5)]
        for a, b in zip(vals, vals[1:]):
            self.assertLessEqual(a, b)

    def test_clamps_out_of_range(self):
        cfg = self._cosine()
        self.assertAlmostEqual(ema_decay_at(-5, 100, cfg), 0.996, places=9)
        self.assertAlmostEqual(ema_decay_at(500, 100, cfg), 1.0, places=9)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            build_config("tiny", ema_decay_schedule="linear")
        with self.assertRaises(ValueError):
            build_config("tiny", ema_decay_schedule="cosine",
                         ema_decay_start=1.0, ema_decay_end=0.9)
        cfg = build_config("tiny", ema_decay_schedule="cosine",
                           ema_decay_start=0.996, ema_decay_end=1.0)
        self.assertEqual(cfg.ema_decay_schedule, "cosine")
        self.assertAlmostEqual(cfg.ema_decay_start, 0.996)


if __name__ == "__main__":
    unittest.main()
