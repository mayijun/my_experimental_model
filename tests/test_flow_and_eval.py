import contextlib
import io
import unittest

import torch

from evaluation.metrics import evaluate
from model.config import build_config
from model.flow import cached_projection, euler_sample
from model.jepa import MultimodalJEPA
from training.train import StationarityTracker, train_flow_stage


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


class StationarityTrackerTests(unittest.TestCase):
    def test_tensor_and_numpy_paths_agree(self):
        values = [torch.randn(8) for _ in range(6)]
        tensor_tracker = StationarityTracker(4)
        numpy_tracker = StationarityTracker(4)
        for value in values[:4]:
            tensor_tracker.update(value)
            numpy_tracker.update(value.numpy())
        self.assertAlmostEqual(tensor_tracker.drift(), numpy_tracker.drift(), places=6)


class ProjectionCacheTests(unittest.TestCase):
    def test_full_rank_identity_is_cached_as_none(self):
        cache = {}
        weight = torch.eye(4)
        self.assertIsNone(cached_projection(cache, "decoder", weight))
        self.assertIn("decoder", cache)
        # 改变权重不应触发重新 SVD；key 命中后直接复用缓存值。
        weight.zero_()
        self.assertIsNone(cached_projection(cache, "decoder", weight))

    def test_low_rank_projection_is_cached(self):
        cache = {}
        weight = torch.randn(2, 8)
        p1 = cached_projection(cache, "decoder", weight)
        p2 = cached_projection(cache, "decoder", torch.randn(2, 8))
        self.assertIsNotNone(p1)
        self.assertIs(p1, p2)

    def test_projection_matches_input_dtype(self):
        weight = torch.randn(2, 8)
        projection = cached_projection({}, "decoder", weight)
        for dtype in (torch.float32, torch.bfloat16):
            v = torch.randn(3, 4, 8, dtype=dtype)
            out = projection(v)
            self.assertEqual(out.dtype, dtype)
            self.assertEqual(out.shape, v.shape)


class FlowCheckpointScheduleTests(unittest.TestCase):
    def test_intermediate_save_uses_interval_and_skips_final(self):
        cfg = build_config(
            "tiny", dim=8, hidden_dim=8, depth=1, heads=2, image_size=8,
            patch_size=8, flow_depth=1, flow_heads=2,
            flow_cond_enabled=False, score_enabled=False, psi_enabled=False,
            cross_mask=False, anchor_frozen=False,
        )
        model = MultimodalJEPA(cfg, 11)
        images = torch.rand(1, 3, 8, 8)
        ids = torch.full((1, 1), 2, dtype=torch.long)
        saved = []
        train_flow_stage(
            model, lambda: (images, ids), torch.device("cpu"), steps=5,
            lr=1e-4, optim="adamw", save_every=2,
            save_callback=lambda step, opt: saved.append(step),
        )
        # step 5 是最终步，由调用方统一保存；中间只保存 2、4。
        self.assertEqual(saved, [2, 4])

    def test_zero_interval_disables_intermediate_saves(self):
        cfg = build_config(
            "tiny", dim=8, hidden_dim=8, depth=1, heads=2, image_size=8,
            patch_size=8, flow_depth=1, flow_heads=2,
            flow_cond_enabled=False, score_enabled=False, psi_enabled=False,
            cross_mask=False, anchor_frozen=False,
        )
        model = MultimodalJEPA(cfg, 11)
        images = torch.rand(1, 3, 8, 8)
        ids = torch.full((1, 1), 2, dtype=torch.long)
        saved = []
        train_flow_stage(
            model, lambda: (images, ids), torch.device("cpu"), steps=3,
            lr=1e-4, optim="adamw", save_every=0,
            save_callback=lambda step, opt: saved.append(step),
        )
        self.assertEqual(saved, [])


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

    def test_single_retrieval_candidate_does_not_report_fake_top1(self):
        cfg = build_config("tiny", dim=16, hidden_dim=16, depth=1, heads=4,
                           image_size=16, patch_size=8, flow_heads=2,
                           psi_enabled=False, cross_mask=False, anchor_frozen=False)
        model = MultimodalJEPA(cfg, 11)
        images = torch.rand(1, 3, 16, 16)
        ids = torch.tensor([[1, 2, 0, 0]])

        class Tok:
            pad_id = 0

        with contextlib.redirect_stdout(io.StringIO()):
            i2t, t2i = evaluate(model, images, ids, ["a"], Tok(),
                                torch.device("cpu"), num=1, pad_id=0)
        self.assertIsNone(i2t)
        self.assertIsNone(t2i)


if __name__ == "__main__":
    unittest.main()
