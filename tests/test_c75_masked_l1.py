import os
import tempfile
import unittest
from dataclasses import asdict
from unittest import mock

import torch

from model.config import build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA
from training import losses as losses_mod
from training.train import save_checkpoint, train


def _cfg(**overrides):
    values = dict(
        dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
        patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
        psi_enabled=False, anchor_frozen=False, flow_enabled=False,
        score_enabled=False, token_spectral_weight=0.0,
        escape_loss_weight=0.0, higher_order_weight=0.0,
        gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
        cross_text_all_mask_query=False, cross_mask=True,
        cross_pred_loss="l1",
    )
    values.update(overrides)
    return build_config("tiny", **values)


class MaskedL1Tests(unittest.TestCase):
    def test_token_equal_coordinate_mean_and_active_set(self):
        pred = torch.tensor([
            [[1.0, -3.0], [100.0, 100.0]],
            [[0.0, 2.0], [-100.0, 100.0]],
        ])
        target = torch.zeros_like(pred)
        valid = torch.tensor([[True, False], [True, False]])
        # active token L1 values are 2 and 1; invalid huge rows are excluded.
        self.assertEqual(float(losses_mod.masked_l1_loss(pred, target, valid)), 1.5)
        changed = pred.clone()
        changed[~valid] = 12345.0
        torch.testing.assert_close(
            losses_mod.masked_l1_loss(changed, target, valid),
            losses_mod.masked_l1_loss(pred, target, valid))

    def test_empty_target_is_connected_zero(self):
        pred = torch.randn(1, 2, 3, requires_grad=True)
        valid = torch.zeros(1, 2, dtype=torch.bool)
        loss = losses_mod.masked_l1_loss(pred, torch.zeros_like(pred), valid)
        self.assertEqual(float(loss.detach()), 0.0)
        self.assertIsNotNone(loss.grad_fn)
        loss.backward()
        self.assertIsNotNone(pred.grad)
        torch.testing.assert_close(pred.grad, torch.zeros_like(pred))

    def test_nonzero_gradient_is_sign_over_n_times_d(self):
        pred = torch.tensor([[[2.0, -4.0]]], requires_grad=True)
        target = torch.zeros_like(pred)
        loss = losses_mod.masked_l1_loss(
            pred, target, torch.ones(1, 1, dtype=torch.bool))
        self.assertEqual(float(loss), 3.0)
        loss.backward()
        torch.testing.assert_close(pred.grad, torch.tensor([[[0.5, -0.5]]]))

    def test_exact_zero_uses_pytorch_zero_subgradient_on_supported_runtime(self):
        # This records actual PyTorch behavior; it is not a Lean derivative claim
        # at r=0 and must not be generalized to every implementation.
        pred = torch.zeros(1, 1, 2, requires_grad=True)
        loss = losses_mod.masked_l1_loss(
            pred, torch.zeros_like(pred), torch.ones(1, 1, dtype=torch.bool))
        loss.backward()
        torch.testing.assert_close(pred.grad, torch.zeros_like(pred))

    def test_shape_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            losses_mod.masked_l1_loss(torch.zeros(1, 2, 3), torch.zeros(1, 2, 4))
        with self.assertRaises(ValueError):
            losses_mod.masked_l1_loss(
                torch.zeros(1, 2, 3), torch.zeros(1, 2, 3),
                torch.ones(1, 3, dtype=torch.bool))


class C75ConfigTests(unittest.TestCase):
    def test_legacy_checkpoint_defaults_to_cosine_and_roundtrips_l1(self):
        cfg = _cfg()
        raw = asdict(cfg)
        raw.pop("cross_pred_loss")
        self.assertEqual(config_from_checkpoint(raw).cross_pred_loss, "cosine")
        restored = config_from_checkpoint(asdict(cfg))
        self.assertEqual(restored.cross_pred_loss, "l1")
        with self.assertRaises(ValueError):
            _cfg(cross_pred_loss="mse")

    def test_forward_selects_l1_only_for_cross_prediction(self):
        cfg = _cfg()
        model = MultimodalJEPA(cfg, 32).eval()
        img = torch.randn(1, 3, 8, 8)
        ids = torch.tensor([[1, 2, 3, 7]])
        first_masked = torch.tensor([[1, 10, 3, 7]])
        second_masked = torch.tensor([[1, 2, 10, 7]])
        image_mask = torch.zeros(1, 1, dtype=torch.bool)
        l1_targets = []
        real_l1 = losses_mod.masked_l1_loss

        def capture_l1(pred, target, valid=None):
            l1_targets.append(valid.detach().clone())
            self.assertFalse(target.requires_grad)
            return real_l1(pred, target, valid=valid)

        with mock.patch.object(losses_mod, "mask_text",
                               side_effect=[first_masked, second_masked]), \
                mock.patch.object(losses_mod, "mask_patches", return_value=image_mask), \
                mock.patch.object(losses_mod, "masked_l1_loss", side_effect=capture_l1) as l1, \
                mock.patch.object(losses_mod, "cosine_loss", wraps=losses_mod.cosine_loss) as cos:
            with torch.no_grad():
                loss, parts, _ = losses_mod.forward_losses(
                    model, img, ids, pad_id=7, mask_id=10, step=1,
                    total_steps=10, diagnostics=False)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(l1.call_count, 2)
        # Two same-modality JEPA terms remain cosine; C75 does not select J2.
        self.assertEqual(cos.call_count, 2)
        self.assertEqual(len(l1_targets), 2)
        self.assertTrue(l1_targets[0].tolist() == [[True]])
        self.assertTrue(l1_targets[1].tolist() == [[True, True, True, False]])
        self.assertEqual(parts["cross_pred_target_tokens_txt"].item(), 3)

    def test_cosine_mode_does_not_call_l1(self):
        cfg = _cfg(cross_pred_loss="cosine")
        model = MultimodalJEPA(cfg, 32).eval()
        with mock.patch.object(losses_mod, "masked_l1_loss") as l1:
            with torch.no_grad():
                loss, _parts, _ = losses_mod.forward_losses(
                    model, torch.randn(1, 3, 8, 8),
                    torch.tensor([[1, 2, 3, 7]]), pad_id=7, mask_id=10,
                    step=1, total_steps=10, diagnostics=False)
        self.assertTrue(torch.isfinite(loss))
        l1.assert_not_called()


class C75TrainingTests(unittest.TestCase):
    def test_b1_g1_and_g4_update_and_checkpoint_config(self):
        for accum in (1, 4):
            with self.subTest(accum=accum):
                cfg = _cfg(anchor_frozen=True)
                torch.manual_seed(175 + accum)
                model = MultimodalJEPA(cfg, 32)
                param = next(p for p in model.text_online.core.parameters()
                             if p.ndim == 2 and p.requires_grad)
                before = param.detach().clone()
                sample = (torch.randn(1, 3, 8, 8),
                          torch.tensor([[1, 2, 3, 7]]))
                train(model, lambda: sample, pad_id=7, mask_id=10,
                      device=torch.device("cpu"), steps=1, lr=1e-4,
                      optim="adamw", max_grad_norm=1.0, grad_accum=accum,
                      diag_every=1, schedule_steps=1)
                self.assertFalse(torch.equal(before, param.detach()))
                self.assertTrue(torch.isfinite(param.detach()).all())
                with tempfile.TemporaryDirectory() as d:
                    path = os.path.join(d, "c75_l1.pt")
                    save_checkpoint(path, model, cfg, 32, step=1)
                    blob = torch.load(path, map_location="cpu", weights_only=False)
                    self.assertEqual(blob["cfg"]["cross_pred_loss"], "l1")
                    restored = MultimodalJEPA(cfg, 32)
                    result = restored.load_state_dict_for_restore(blob["model"])
                    self.assertEqual(result.unexpected_keys, [])
                    self.assertTrue(torch.equal(
                        restored.text_online.core.parameters().__next__().detach(),
                        next(model.text_online.core.parameters()).detach()))


if __name__ == "__main__":
    unittest.main()
