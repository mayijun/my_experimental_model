import os
import tempfile
import unittest
from types import SimpleNamespace

import torch

from model.config import build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA
from training.losses import (
    forward_losses,
    text_reconstruction_loss,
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


class DecoderProjectionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(117)
        cfg = tiny_cfg()
        self.model = MultimodalJEPA(cfg, 32)
        self.decoder = self.model.text_decoder
        self.ids = torch.tensor([[1, 2, 3, 4, 3, 3, 3, 3]])
        self.valid = torch.ones_like(self.ids, dtype=torch.bool)
        self.loss_valid = torch.zeros_like(self.valid)
        self.loss_valid[0, 1:4] = True
        self.z = torch.randn(1, 8, 16, requires_grad=True)

    def _ce(self, z, block):
        return text_reconstruction_loss(
            self.decoder, z, self.ids, pad_id=0, source_is_text=False,
            valid=self.valid, loss_valid=self.loss_valid,
            decoder_grad_block=block)

    def test_zero_is_numerically_and_gradient_identical_to_old_path(self):
        old_z = self.z.detach().clone().requires_grad_(True)
        new_z = self.z.detach().clone().requires_grad_(True)
        old, old_logits, mask = self._ce(old_z, 0.0)
        new, new_logits, _ = self._ce(new_z, 0.0)
        torch.testing.assert_close(old, new)
        torch.testing.assert_close(old_logits, new_logits)
        old_grads = torch.autograd.grad(
            old, [old_z, *self.decoder.parameters()], allow_unused=True)
        new_grads = torch.autograd.grad(
            new, [new_z, *self.decoder.parameters()], allow_unused=True)
        for a, b in zip(old_grads, new_grads):
            if a is None:
                self.assertIsNone(b)
            else:
                self.assertIsNotNone(b)
                torch.testing.assert_close(a, b)

    def test_full_block_zeroes_all_decoder_parameter_grads_but_not_input(self):
        loss, _, _ = self._ce(self.z, 1.0)
        names = [name for name, _ in self.decoder.named_parameters()]
        grads = torch.autograd.grad(
            loss, [self.z, *self.decoder.parameters()], allow_unused=True)
        self.assertIsNotNone(grads[0])
        self.assertTrue(torch.isfinite(grads[0]).all())
        for name, grad in zip(names, grads[1:]):
            # Detached functional parameters leave the originals unused in
            # this graph; autograd represents that as None, otherwise exact 0.
            if grad is not None:
                torch.testing.assert_close(grad, torch.zeros_like(grad), msg=name)

        # A separate reconstruction call on the same decoder keeps its own
        # parameter gradient; the projection is local to the cross-CE call.
        recon_z = torch.randn(1, 8, 16, requires_grad=True)
        recon, _, _ = text_reconstruction_loss(
            self.decoder, recon_z, self.ids, pad_id=0, source_is_text=True,
            valid=self.valid)
        head_grad = torch.autograd.grad(recon, self.decoder.head.weight)[0]
        self.assertGreater(float(head_grad.norm()), 0.0)

    def test_empty_target_is_connected_zero_and_invalid_fraction_rejected(self):
        empty = torch.zeros_like(self.loss_valid)
        loss, logits, mask = text_reconstruction_loss(
            self.decoder, self.z, self.ids, pad_id=0, valid=self.valid,
            loss_valid=empty, decoder_grad_block=1.0)
        self.assertEqual(float(loss.detach()), 0.0)
        self.assertFalse(bool(mask.any()))
        loss.backward()
        self.assertIsNotNone(self.z.grad)
        with self.assertRaises(ValueError):
            tiny_cfg(cross_text_decoder_grad_block=0.5)
        with self.assertRaises(ValueError):
            tiny_cfg(cross_text_decoder_grad_block=1.5)
        self.assertEqual(tiny_cfg().cross_text_decoder_grad_block, 0.0)
        with self.assertRaises(ValueError):
            tiny_cfg(cross_text_decoder_grad_block=1.0, cross_ms_weight=0.05)


class ForwardAndTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(117)
        self.cfg = tiny_cfg(cross_text_decoder_grad_block=1.0)
        self.model = MultimodalJEPA(self.cfg, 32)
        self.model.train()
        self.img = torch.randn(1, 3, 16, 16)
        self.txt = torch.tensor([[1, 2, 3, 4, 3, 3, 3, 3]])

    def _run(self):
        torch.manual_seed(1101)
        return forward_losses(
            self.model, self.img, self.txt, pad_id=0, mask_id=10,
            step=100, total_steps=100, diagnostics=True,
            return_contrib=True, return_weighted=True)

    def test_forward_and_b1_g4_update_save_restore(self):
        total, parts, stats, contrib, weighted = self._run()
        self.assertTrue(torch.isfinite(total))
        self.assertGreater(float(parts["cross_txt"].detach()), 0.0)
        reader_before = self.model.txt_from_img.out.weight.detach().clone()
        head_before = self.model.text_decoder.head.weight.detach().clone()
        from training.train import save_checkpoint, train
        samples = iter([(self.img, self.txt) for _ in range(4)])
        train(self.model, lambda: next(samples), pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              max_grad_norm=1.0, grad_accum=4, diag_every=1,
              schedule_steps=1)
        self.assertFalse(torch.equal(reader_before,
                                     self.model.txt_from_img.out.weight.detach()))
        # Self-reconstruction still trains the decoder even though cross-CE
        # alone cannot update it.
        self.assertFalse(torch.equal(head_before,
                                     self.model.text_decoder.head.weight.detach()))
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "c117.pt")
            save_checkpoint(path, self.model, self.cfg, 32, step=1)
            blob = torch.load(path, map_location="cpu", weights_only=False)
            restored_cfg = config_from_checkpoint(blob["cfg"])
            self.assertEqual(restored_cfg.cross_text_decoder_grad_block, 1.0)
            restored = MultimodalJEPA(restored_cfg, 32)
            result = restored.load_state_dict_for_restore(blob["model"])
            self.assertEqual(result.unexpected_keys, [])

    def test_old_cfg_default_and_resume_override(self):
        cfg = tiny_cfg()
        self.assertEqual(cfg.cross_text_decoder_grad_block, 0.0)
        raw = {k: v for k, v in vars(cfg).items()
               if k != "cross_text_decoder_grad_block"}
        self.assertEqual(config_from_checkpoint(raw).cross_text_decoder_grad_block, 0.0)
        from training.train import apply_c111_resume_overrides
        args = SimpleNamespace(
            cross_ms_weight=None, cross_ms_max_sources=None,
            cross_ms_other_detach=None, grad_checkpoint=None,
            cross_text_decoder_grad_block=1.0,
            token_frontend_center_anchor_weight=None,
            token_frontend_center_anchor_img_weight=None)
        apply_c111_resume_overrides(cfg, args)
        self.assertEqual(cfg.cross_text_decoder_grad_block, 1.0)
        args.cross_text_decoder_grad_block = None
        apply_c111_resume_overrides(cfg, args)
        self.assertEqual(cfg.cross_text_decoder_grad_block, 1.0)


if __name__ == "__main__":
    unittest.main()
