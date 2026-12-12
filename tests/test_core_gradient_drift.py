import unittest
from types import SimpleNamespace

import torch

from dev.probe_core_gradient_drift import (
    _ReadOnlyMemory,
    flatten_named,
    parameter_drift,
    summarize_vectors,
)


class CoreGradientDriftTests(unittest.TestCase):
    def test_flatten_named_groups_blocks_and_missing_gradients(self):
        rows = [
            {"name": "shared_online.blocks.0.a", "param": torch.nn.Parameter(torch.zeros(2)), "block": 0},
            {"name": "shared_online.blocks.1.b", "param": torch.nn.Parameter(torch.zeros(3)), "block": 1},
        ]
        grads = [torch.tensor([3.0, 4.0]), None]
        vectors, norms = flatten_named(rows, grads)
        self.assertEqual(vectors["all"].numel(), 5)
        self.assertEqual(vectors["0"].tolist(), [3.0, 4.0])
        self.assertEqual(vectors["1"].tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(norms[rows[1]["name"]], 0.0)

    def test_cosine_cancellation_and_energy_share(self):
        a = torch.tensor([1.0, 0.0])
        b = torch.tensor([-1.0, 0.0])
        out = summarize_vectors({"a": a, "b": b})
        self.assertAlmostEqual(out["cosine"]["a|b"], -1.0)
        self.assertEqual(out["total_norm"], 0.0)
        self.assertLess(out["cancellation_C_G"]["a"], 0.0)
        independent = summarize_vectors({"a": a, "b": torch.tensor([0.0, 1.0])})
        self.assertAlmostEqual(independent["cosine"]["a|b"], 0.0)
        # Orthogonal groups: no cross term, so C_a equals a's energy share 1/2.
        self.assertAlmostEqual(independent["cancellation_C_G"]["a"], 0.5, places=6)
        self.assertAlmostEqual(independent["group_energy_share"]["a"], 0.5, places=6)

    def test_parameter_drift_matches_names_and_blocks(self):
        rows = [
            {"name": "shared_online.blocks.0.weight", "block": 0},
            {"name": "shared_online.norm.weight", "block": "final_norm"},
            {"name": "missing.weight", "block": "other"},
        ]
        current = {
            "shared_online.blocks.0.weight": torch.tensor([3.0, 4.0]),
            "shared_online.norm.weight": torch.tensor([1.0]),
        }
        initial = {
            "shared_online.blocks.0.weight": torch.tensor([0.0, 0.0]),
            "shared_online.norm.weight": torch.tensor([1.0]),
        }
        blob = {"model": current}
        init = {"model": initial}
        out = parameter_drift(blob, init, rows)
        self.assertIsNone(out["by_block"]["0"]["relative_l2_delta"])
        self.assertFalse(out["by_block"]["0"]["relative_drift_defined"])
        self.assertEqual(out["by_block"]["final_norm"]["relative_l2_delta"], 0.0)
        self.assertIn("missing.weight", out["missing_or_shape_mismatch"])

    def test_read_only_memory_keeps_history_flags_and_suppresses_commits(self):
        class Memory:
            def __init__(self):
                self.calls = []
                self.commits = 0

            def _commit_window(self, *args, **kwargs):
                self.commits += 1

            def _accumulate_pending_ema(self, *args, **kwargs):
                self.commits += 1

            def observe(self, *args, **kwargs):
                self.calls.append(kwargs)
                self._commit_window()
                self._accumulate_pending_ema()
                return "ok"

        memory = Memory()
        wrapped = _ReadOnlyMemory(memory)
        self.assertEqual(wrapped.observe(training=True, use_history=True), "ok")
        self.assertEqual(memory.calls, [{"training": True, "use_history": True}])
        self.assertEqual(memory.commits, 0)
        # Original methods restored after each call.
        memory.observe(training=True)
        self.assertEqual(memory.commits, 2)


if __name__ == "__main__":
    unittest.main()
