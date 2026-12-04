import contextlib
import io
import unittest

import torch

from evaluation.metrics import evaluate
from model.config import build_config
from model.flow import euler_sample
from model.jepa import MultimodalJEPA


class RecordingVelocity(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.proj = torch.nn.Linear(4, 4)

    def forward(self, z, t, c=None):
        self.calls.append(c)
        return self.proj(z) * 0.01


class FlowSamplerTests(unittest.TestCase):
    def test_every_solver_stage_receives_condition(self):
        for solver, expected_calls in (("euler", 2), ("midpoint", 4), ("heun", 4)):
            velocity = RecordingVelocity()
            z0 = torch.randn(1, 3, 4)
            c = torch.randn(1, 3, 4)
            euler_sample(velocity, z0, 2, solver=solver, c=c)
            self.assertEqual(len(velocity.calls), expected_calls)
            for got in velocity.calls:
                self.assertIs(got, c)

    def test_unconditional_default_remains_none(self):
        velocity = RecordingVelocity()
        euler_sample(velocity, torch.randn(1, 3, 4), 1)
        self.assertTrue(all(c is None for c in velocity.calls))


class EvaluationTests(unittest.TestCase):
    def test_evaluate_uses_actual_sample_count_and_pad(self):
        cfg = build_config("tiny", dim=16, hidden_dim=16, depth=1, heads=4,
                           image_size=16, patch_size=8, flow_heads=2,
                           psi_enabled=False, cross_mask=False, anchor_frozen=False)
        model = MultimodalJEPA(cfg, 11)
        images = torch.rand(4, 3, 16, 16)
        ids = torch.randint(2, 11, (4, 4))
        ids[:, 2:] = 0

        class Tok:
            pad_id = 0

            @staticmethod
            def decode(row):
                return "x"

        with contextlib.redirect_stdout(io.StringIO()):
            i2t, t2i = evaluate(model, images, ids, ["a"] * 4, Tok(),
                                torch.device("cpu"), num=16, pad_id=0)
        self.assertGreaterEqual(i2t, 0.0)
        self.assertGreaterEqual(t2i, 0.0)


if __name__ == "__main__":
    unittest.main()
