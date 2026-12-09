import os
import tempfile
import unittest
from dataclasses import asdict
from unittest import mock

import torch

from model.config import build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA
from model.stat_prediction import (
    StatBlockPredictor,
    masked_stat_prediction_loss,
    projected_covariance_stats,
    sample_coordinate_mask,
)
from training import losses as losses_mod


def cfg(**overrides):
    values = dict(
        dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
        patch_size=8, text_max_len=6, flow_heads=2, flow_depth=1,
        psi_enabled=False, anchor_frozen=False, flow_enabled=False,
        score_enabled=False, token_spectral_weight=0.0,
        escape_loss_weight=0.0, higher_order_weight=0.0,
        gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
        cross_mask=False, stat_pred_weight=1.0, stat_pred_img_weight=0.0,
        stat_pred_rank=4, stat_pred_hidden_dim=32,
    )
    values.update(overrides)
    return build_config("tiny", **values)


class StatPrimitiveTests(unittest.TestCase):
    def test_known_covariance_padding_and_singleton(self):
        q = torch.eye(2)
        z = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [99.0, 99.0]]])
        valid = torch.tensor([[True, True, True, False]])
        stats, mean, n = projected_covariance_stats(z, valid, q)
        torch.testing.assert_close(stats[0], torch.full((3,), 8 / 3), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(mean[0], torch.tensor([3.0, 4.0]))
        self.assertEqual(n.item(), 3)
        one, _, n1 = projected_covariance_stats(z[:, :1], valid[:, :1], q)
        self.assertEqual(n1.item(), 1)
        self.assertTrue(torch.equal(one, torch.zeros_like(one)))

    def test_projection_covariance_fp32_inside_cpu_autocast(self):
        torch.manual_seed(121)
        q = torch.randn(8, 4)
        z = torch.randn(2, 6, 8) * 3.0 + 5.0
        valid = torch.ones(2, 6, dtype=torch.bool)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            stats, mean, n = projected_covariance_stats(z, valid, q)
        expected, expected_mean, expected_n = projected_covariance_stats(z, valid, q)
        self.assertEqual(stats.dtype, torch.float32)
        self.assertEqual(mean.dtype, torch.float32)
        torch.testing.assert_close(stats, expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(mean, expected_mean)
        torch.testing.assert_close(n, expected_n)

    def test_hidden_input_erasure_does_not_depend_on_hidden_values(self):
        predictor = StatBlockPredictor(rank=2, hidden_dim=8)
        seen = []

        class Capture(torch.nn.Module):
            def forward(self, x):
                seen.append(x.detach().clone())
                return torch.zeros(x.size(0), 3)

        predictor.net = torch.nn.Sequential(Capture())
        context = torch.tensor([[1.0, 2.0, 3.0]])
        mean = torch.tensor([[0.5, -0.5]])
        count = torch.tensor([4])
        hidden = torch.tensor([[True, False, True]])
        masked_stat_prediction_loss(
            predictor, context, mean, count, torch.zeros_like(context),
            torch.ones(1, dtype=torch.bool), hidden)
        context2 = torch.tensor([[-100.0, 2.0, 300.0]])
        masked_stat_prediction_loss(
            predictor, context2, mean, count, torch.zeros_like(context2),
            torch.ones(1, dtype=torch.bool), hidden)
        self.assertEqual(len(seen), 2)
        torch.testing.assert_close(seen[0], seen[1])
        # Erased y coordinates are zero; visible coordinate, mask and mean remain.
        expected = torch.tensor([0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 0.5, -0.5,
                                 torch.log1p(torch.tensor(4.0))])
        torch.testing.assert_close(seen[0][0], expected)

    def test_loss_zero_empty_and_target_detach(self):
        predictor = StatBlockPredictor(rank=2, hidden_dim=8)
        context = torch.randn(2, 3)
        mean = torch.randn(2, 2)
        target = torch.randn(2, 3, requires_grad=True)
        count = torch.tensor([4, 3])
        hidden = torch.tensor([[True, False, False], [False, True, False]])
        valid = torch.tensor([True, False])
        loss, info = masked_stat_prediction_loss(
            predictor, context, mean, count, target, valid, hidden)
        self.assertTrue(info["valid"])
        loss.backward()
        self.assertIsNone(target.grad)  # detached before MSE
        empty, empty_info = masked_stat_prediction_loss(
            predictor, context, mean, count, target.detach(),
            torch.zeros(2, dtype=torch.bool), hidden)
        self.assertEqual(float(empty), 0.0)
        self.assertFalse(empty_info["valid"])
        empty.backward()  # connected zero does not produce NaN

    def test_coordinate_mask_zero_ratio_has_empty_targets(self):
        hidden = sample_coordinate_mask(8, 6, 0.0, torch.device("cpu"))
        self.assertFalse(hidden.any())
        hidden2 = sample_coordinate_mask(8, 6, 0.5, torch.device("cpu"))
        self.assertEqual(hidden2.shape, (8, 6))


class StatForwardTrainingTests(unittest.TestCase):
    def test_forward_only_enabled_text_and_contribution(self):
        torch.manual_seed(79)
        model = MultimodalJEPA(cfg(), 32)
        self.assertIn("text", model.stat_predictors)
        self.assertNotIn("image", model.stat_predictors)
        self.assertFalse(model.stat_q_text.requires_grad)
        img = torch.randn(1, 3, 16, 16)
        ids = torch.tensor([[1, 2, 3, 4, 0, 0]])
        with mock.patch.object(losses_mod, "sample_coordinate_mask",
                               return_value=torch.tensor([[True] + [False] * 9])):
            loss, parts, _stats, contrib = model(
                img, ids, pad_id=0, mask_id=10, diagnostics=True,
                return_contrib=True)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(parts["stat_pred_txt"].item(), 0.0)
        self.assertEqual(parts["stat_pred_img"].item(), 0.0)
        self.assertIn("loss_contrib_stat_pred_txt", contrib)
        loss.backward()
        grad = model.stat_predictors["text"].net[0].weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())

    def test_default_off_creates_no_module_and_legacy_cfg(self):
        model = MultimodalJEPA(cfg(stat_pred_weight=0.0), 32)
        self.assertIsNone(model.stat_predictors)
        raw = asdict(cfg())
        raw.pop("stat_pred_weight")
        self.assertEqual(config_from_checkpoint(raw).stat_pred_weight, 0.0)
        # Disabled legacy configs must not reject a default rank larger than dim.
        small_off = build_config("tiny", dim=4, hidden_dim=4, heads=2,
                                 stat_pred_weight=0.0)
        self.assertEqual(small_off.stat_pred_rank, 8)
        with self.assertRaises(ValueError):
            cfg(stat_pred_rank=0)
        with self.assertRaises(ValueError):
            cfg(stat_pred_hidden_ratio=1.0)

    def test_b1_g1_g4_update_and_restore(self):
        from training.train import save_checkpoint, train
        for accum in (1, 4):
            with self.subTest(accum=accum):
                torch.manual_seed(790 + accum)
                c = cfg()
                model = MultimodalJEPA(c, 32)
                predictor = model.stat_predictors["text"]
                before = predictor.net[0].weight.detach().clone()
                sample = (torch.randn(1, 3, 16, 16),
                          torch.tensor([[1, 2, 3, 4, 0, 0]]))
                train(model, lambda: sample, pad_id=0, mask_id=10,
                      device=torch.device("cpu"), steps=1, lr=1e-4,
                      optim="adamw", max_grad_norm=1.0, grad_accum=accum,
                      diag_every=1, schedule_steps=1)
                self.assertFalse(torch.equal(before, predictor.net[0].weight.detach()))
                with tempfile.TemporaryDirectory() as td:
                    path = os.path.join(td, "c80.pt")
                    save_checkpoint(path, model, c, 32, step=1)
                    blob = torch.load(path, map_location="cpu", weights_only=False)
                    restored = MultimodalJEPA(c, 32)
                    result = restored.load_state_dict_for_restore(blob["model"])
                    self.assertEqual(result.unexpected_keys, [])
                    torch.testing.assert_close(
                        restored.stat_predictors["text"].net[0].weight,
                        predictor.net[0].weight)
                    torch.testing.assert_close(restored.stat_q_text, model.stat_q_text)


if __name__ == "__main__":
    unittest.main()
