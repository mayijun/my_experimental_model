import os
import tempfile
import unittest
from unittest import mock

import torch

from model.config import build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA
from training.losses import (
    forward_losses,
    target_logit_source_margin_loss,
)


def tiny_cfg(**overrides):
    values = dict(
        dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
        patch_size=8, text_max_len=8, flow_heads=2, flow_depth=1,
        psi_enabled=False, anchor_frozen=False, flow_enabled=False,
        score_enabled=False, token_spectral_weight=0.0,
        escape_loss_weight=0.0, higher_order_weight=0.0,
        gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
        cross_mask=False, native_pool_distill_weight=0.0,
        native_pool_residual_weight=0.0,
    )
    values.update(overrides)
    return build_config("tiny", **values)


class TargetLogitMarginTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(100)
        self.cfg = tiny_cfg(cross_target_logit_weight=0.1)
        self.model = MultimodalJEPA(self.cfg, 32)
        self.model.train()
        self.img = torch.randn(1, 3, 16, 16)
        # Nonzero pad catches accidental hard-coded pad_id=0 in other scoring.
        self.txt = torch.tensor([[1, 2, 3, 4, 3, 3, 3, 3]])

    def _run(self, model=None):
        model = model or self.model
        torch.manual_seed(1001)
        return forward_losses(
            model, self.img, self.txt, pad_id=3, mask_id=10,
            step=100, total_steps=100, diagnostics=True,
            return_contrib=True, return_weighted=True)

    def test_default_zero_and_old_cfg_restore(self):
        cfg = tiny_cfg()
        self.assertEqual(cfg.cross_target_logit_weight, 0.0)
        raw = {k: v for k, v in vars(cfg).items()
               if k != "cross_target_logit_weight"}
        self.assertEqual(config_from_checkpoint(raw).cross_target_logit_weight, 0.0)
        raw["cross_target_logit_weight"] = 0.2
        self.assertEqual(
            config_from_checkpoint(raw).cross_target_logit_weight, 0.2)

    def test_first_microbatch_bypass_second_active_and_single_gate(self):
        total, parts, stats, contrib, weighted = self._run()
        self.assertEqual(float(parts["target_logit"]), 0.0)
        self.assertEqual(stats["target_logit_valid"], 0)
        self.assertEqual(float(contrib["loss_contrib_target_logit"]), 0.0)
        self.assertEqual(float(weighted["target_logit"]), 0.0)

        total, parts, stats, contrib, weighted = self._run()
        self.assertEqual(stats["target_logit_valid"], 1)
        self.assertGreater(float(parts["target_logit"].detach()), 0.0)
        self.assertAlmostEqual(
            float(parts["target_logit"]),
            float(torch.nn.functional.softplus(
                torch.tensor(stats["target_logit_violation"]))), places=5)
        # pac_enabled=False => text gate 1; base already includes it.
        expected = 0.1 * parts["target_logit"]
        torch.testing.assert_close(weighted["target_logit"], expected)
        torch.testing.assert_close(contrib["loss_contrib_target_logit"], expected)
        self.assertTrue(torch.isfinite(total))

    def test_pac_text_gate_applied_once(self):
        cfg = tiny_cfg(cross_target_logit_weight=0.2, pac_enabled=True,
                       curriculum_enabled=True, pac_anchor_p0=1.0)
        model = MultimodalJEPA(cfg, 32)
        model.train()
        model._cross_cf_prev_image = (
            torch.randn(1, 256, 16), torch.ones(1, 256, dtype=torch.bool))
        def run_step_one(model):
            torch.manual_seed(1001)
            return forward_losses(
                model, self.img, self.txt, pad_id=3, mask_id=10,
                step=1, total_steps=100, diagnostics=True,
                return_contrib=True, return_weighted=True)

        _total, parts, stats, contrib, weighted = run_step_one(model)
        self.assertEqual(stats["target_logit_valid"], 1)
        # parts is the raw ungated kernel; base/weighted include the text gate.
        self.assertGreater(float(parts["target_logit"].detach()), 0.0)
        p_text = 0.5 * (1.0 - float(torch.sigmoid(torch.tensor(-(0.01 - 0.2) / 0.1))))
        expected = 0.2 * p_text * float(parts["target_logit"].detach())
        self.assertAlmostEqual(float(weighted["target_logit"]), expected, places=5)
        self.assertAlmostEqual(
            float(contrib["loss_contrib_target_logit"]), expected, places=5)

    def test_other_detach_and_nonzero_pad_forward(self):
        decoder = mock.Mock()
        query = torch.randn(1, 4, 8, requires_grad=True)

        def reader(q, _source, q_valid=None, source_valid=None):
            return q
        ids = torch.tensor([[1, 2, 3, 4]])
        valid = torch.tensor([[True, True, True, True]])
        ce_valid = torch.tensor([[False, True, True, False]])
        logits = torch.randn(1, 4, 32, requires_grad=True)

        # Use the real text reconstruction path with a tiny decoder instead of
        # mocks for tensor shapes; directly check no-grad other graph via hook.
        from model.decoder import TextDecoder
        from model.encoder import build_backbone
        dec = TextDecoder(vocab_size=32, max_len=8, dim=8, heads=2,
                          depth=1, backbone="transformer", attn_layers=1)
        read = torch.randn(1, 4, 8, requires_grad=True)
        own_logits = dec(read)[0, 1:3, :]
        captured = {}

        def fake_text_loss(_decoder, other_read, *_args, **kwargs):
            captured["requires_grad"] = other_read.requires_grad
            logits = dec(other_read)
            mask = kwargs["loss_valid"]
            active = logits[mask]
            return active.sum() * 0.0, active, mask

        with mock.patch("training.losses.text_reconstruction_loss",
                         side_effect=fake_text_loss):
            loss, info = target_logit_source_margin_loss(
                reader, dec, query, ids, ce_valid, own_logits,
                torch.randn(1, 4, 8), valid, 0.1,
                other_detach=True, pad_id=3, query_valid=valid)
        self.assertTrue(info["valid"])
        self.assertFalse(captured["requires_grad"])
        self.assertTrue(torch.isfinite(loss))

    def test_b1_g4_update_save_restore_and_g1_step_bypass(self):
        from training.train import save_checkpoint, train

        cfg = tiny_cfg(cross_target_logit_weight=0.05)
        model = MultimodalJEPA(cfg, 32)
        before = model.txt_from_img.out.weight.detach().clone()
        samples = iter([(self.img, self.txt) for _ in range(4)])
        train(model, lambda: next(samples), pad_id=3, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              max_grad_norm=1.0, grad_accum=4, diag_every=1,
              schedule_steps=1)
        self.assertFalse(torch.equal(before, model.txt_from_img.out.weight.detach()))
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "c100.pt")
            save_checkpoint(path, model, cfg, 32, step=1)
            blob = torch.load(path, map_location="cpu", weights_only=False)
            restored_cfg = config_from_checkpoint(blob["cfg"])
            self.assertEqual(restored_cfg.cross_target_logit_weight, 0.05)
            restored = MultimodalJEPA(restored_cfg, 32)
            result = restored.load_state_dict_for_restore(blob["model"])
            self.assertEqual(result.unexpected_keys, [])

        # g=1 resets the previous-source buffer at every optimizer step.  The
        # current implementation therefore has no other source in actual g=1
        # training; this test locks that limitation rather than claiming support.
        cfg1 = tiny_cfg(cross_target_logit_weight=1.0)
        model1 = MultimodalJEPA(cfg1, 32)
        samples1 = iter([(self.img, self.txt) for _ in range(2)])
        from tests.test_memory_and_losses import RecordingWriter
        writer = RecordingWriter()
        train(model1, lambda: next(samples1), pad_id=3, mask_id=10,
              device=torch.device("cpu"), steps=2, lr=1e-4, optim="adamw",
              max_grad_norm=1.0, grad_accum=1, diag_every=1,
              schedule_steps=2, writer=writer)
        self.assertEqual(writer.scalars[("train/target_logit", 1)], 0.0)
        self.assertEqual(writer.scalars[("train/target_logit", 2)], 0.0)


if __name__ == "__main__":
    unittest.main()
