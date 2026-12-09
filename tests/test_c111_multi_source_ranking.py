import os
import tempfile
import unittest

import torch

from model.config import build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA
from training.losses import forward_losses, multi_source_ranking_loss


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


class MultiSourceScalarTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(111)
        self.query = torch.randn(1, 4, 8, requires_grad=True)
        self.ids = torch.tensor([[1, 2, 3, 4]])
        self.valid = torch.ones(1, 4, dtype=torch.bool)
        self.ce_valid = torch.tensor([[False, True, True, False]])
        self.sources = [(torch.randn(1, 4, 8), self.valid) for _ in range(3)]

    def _loss(self, own, others, other_detach=False):
        # The function receives own_ce directly; the first mocked call is other #1.
        calls = {"i": 1}

        def fake_text_loss(_decoder, _read, _ids, **kwargs):
            idx = calls["i"]
            calls["i"] += 1
            value = own if idx == 0 else others[idx - 1]
            mask = kwargs["loss_valid"]
            logits = torch.zeros(1, dtype=torch.float32, requires_grad=True)
            return value, logits, mask

        from unittest import mock
        with mock.patch("training.losses.text_reconstruction_loss",
                         side_effect=fake_text_loss):
            return multi_source_ranking_loss(
                lambda q, z, **kw: q + z, object(), self.query, self.ids,
                self.ce_valid, own, self.sources[:len(others)], pad_id=3,
                query_valid=self.valid, other_detach=other_detach)

    def test_equal_ce_value_weights_and_gradients(self):
        own = torch.tensor(2.0, requires_grad=True)
        others = [torch.tensor(2.0, requires_grad=True) for _ in range(3)]
        loss, info = self._loss(own, others)
        self.assertAlmostEqual(float(loss), float(torch.log(torch.tensor(4.0))), places=5)
        self.assertAlmostEqual(info["own_weight"], 0.75, places=5)
        for w in info["other_weights"]:
            self.assertAlmostEqual(w, 0.25, places=5)
        loss.backward()
        self.assertAlmostEqual(float(own.grad), 0.75, places=5)
        for other in others:
            self.assertAlmostEqual(float(other.grad), -0.25, places=5)

    def test_empty_history_and_empty_target_zero(self):
        own = self.query.square().mean()
        loss, info = multi_source_ranking_loss(
            lambda q, z, **kw: q, object(), self.query, self.ids,
            self.ce_valid, own, [], pad_id=3)
        self.assertEqual(float(loss), 0.0)
        self.assertFalse(info["valid"])
        loss.backward()
        self.assertIsNotNone(self.query.grad)

        empty_valid = torch.zeros_like(self.ce_valid)
        loss2, info2 = multi_source_ranking_loss(
            lambda q, z, **kw: q, object(), self.query, self.ids,
            empty_valid, own, self.sources[:1], pad_id=3)
        self.assertEqual(float(loss2), 0.0)
        self.assertFalse(info2["valid"])

    def test_detach_mode_has_no_other_graph(self):
        own = torch.tensor(2.0, requires_grad=True)
        others = [torch.tensor(2.0, requires_grad=True)]
        loss, info = self._loss(own, others, other_detach=True)
        self.assertTrue(info["valid"])
        loss.backward()
        self.assertIsNotNone(own.grad)
        # The fake other tensors are not connected to the no-grad call; the
        # important contract is that the loss is finite and own-only in graph.
        self.assertAlmostEqual(float(loss), float(torch.log(torch.tensor(2.0))), places=5)


class MultiSourceForwardTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(111)
        self.cfg = tiny_cfg(cross_ms_weight=0.1)
        self.model = MultimodalJEPA(self.cfg, 32)
        self.model.train()
        self.img = torch.randn(1, 3, 16, 16)
        self.txt = torch.tensor([[1, 2, 3, 4, 3, 3, 3, 3]])

    def _run(self, model=None):
        model = model or self.model
        torch.manual_seed(1101)
        return forward_losses(
            model, self.img, self.txt, pad_id=3, mask_id=10,
            step=100, total_steps=100, diagnostics=True,
            return_contrib=True, return_weighted=True)

    def test_defaults_old_cfg_and_validation(self):
        cfg = tiny_cfg()
        self.assertEqual(cfg.cross_ms_weight, 0.0)
        self.assertEqual(cfg.cross_ms_max_sources, 3)
        self.assertFalse(cfg.cross_ms_other_detach)
        raw = {k: v for k, v in vars(cfg).items() if not k.startswith("cross_ms_")}
        restored = config_from_checkpoint(raw)
        self.assertEqual(restored.cross_ms_weight, 0.0)
        with self.assertRaises(ValueError):
            tiny_cfg(cross_ms_weight=-1.0)
        with self.assertRaises(ValueError):
            tiny_cfg(cross_ms_max_sources=0)

    def test_first_bypass_second_active_and_single_gate(self):
        total, parts, stats, contrib, weighted = self._run()
        self.assertEqual(float(parts["cross_ms"].detach()), 0.0)
        self.assertEqual(stats["cross_ms_sources"], 0)
        total, parts, stats, contrib, weighted = self._run()
        self.assertEqual(stats["cross_ms_sources"], 1)
        self.assertGreater(float(parts["cross_ms"]), 0.0)
        expected = 0.1 * float(parts["cross_ms"].detach())
        torch.testing.assert_close(weighted["cross_ms"], torch.tensor(expected))
        torch.testing.assert_close(contrib["loss_contrib_cross_ms"], torch.tensor(expected))

    def test_resume_cli_overrides_are_not_dropped(self):
        from types import SimpleNamespace
        from training.train import apply_c111_resume_overrides
        cfg = tiny_cfg()
        args = SimpleNamespace(cross_ms_weight=0.05, cross_ms_max_sources=2,
                               cross_ms_other_detach=True)
        apply_c111_resume_overrides(cfg, args)
        self.assertEqual(cfg.cross_ms_weight, 0.05)
        self.assertEqual(cfg.cross_ms_max_sources, 2)
        self.assertTrue(cfg.cross_ms_other_detach)
        # None means preserve checkpoint values, as for other loss overrides.
        apply_c111_resume_overrides(cfg, SimpleNamespace(
            cross_ms_weight=None, cross_ms_max_sources=None,
            cross_ms_other_detach=None))
        self.assertEqual(cfg.cross_ms_weight, 0.05)

    def test_resume_performance_and_frontend_overrides_preserve_none(self):
        from types import SimpleNamespace
        from training.train import apply_c111_resume_overrides
        cfg = tiny_cfg(grad_checkpoint=True,
                       token_frontend_center_anchor_weight=0.0,
                       token_frontend_center_anchor_img_weight=0.1)
        args = SimpleNamespace(
            cross_ms_weight=None, cross_ms_max_sources=None,
            cross_ms_other_detach=None, grad_checkpoint=False,
            token_frontend_center_anchor_weight=0.1,
            token_frontend_center_anchor_img_weight=0.0)
        apply_c111_resume_overrides(cfg, args)
        self.assertFalse(cfg.grad_checkpoint)
        self.assertEqual(cfg.token_frontend_center_anchor_weight, 0.1)
        self.assertEqual(cfg.token_frontend_center_anchor_img_weight, 0.0)

        apply_c111_resume_overrides(cfg, SimpleNamespace(
            cross_ms_weight=None, cross_ms_max_sources=None,
            cross_ms_other_detach=None, grad_checkpoint=None,
            token_frontend_center_anchor_weight=None,
            token_frontend_center_anchor_img_weight=None))
        self.assertFalse(cfg.grad_checkpoint)
        self.assertEqual(cfg.token_frontend_center_anchor_weight, 0.1)
        self.assertEqual(cfg.token_frontend_center_anchor_img_weight, 0.0)

    def test_b1_g4_update_save_restore_and_g1_bypass(self):
        from training.train import save_checkpoint, train
        cfg = tiny_cfg(cross_ms_weight=0.05)
        model = MultimodalJEPA(cfg, 32)
        before = model.txt_from_img.out.weight.detach().clone()
        samples = iter([(self.img, self.txt) for _ in range(4)])
        train(model, lambda: next(samples), pad_id=3, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              max_grad_norm=1.0, grad_accum=4, diag_every=1,
              schedule_steps=1)
        self.assertFalse(torch.equal(before, model.txt_from_img.out.weight.detach()))
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "c111.pt")
            save_checkpoint(path, model, cfg, 32, step=1)
            blob = torch.load(path, map_location="cpu", weights_only=False)
            restored_cfg = config_from_checkpoint(blob["cfg"])
            self.assertEqual(restored_cfg.cross_ms_weight, 0.05)
            restored = MultimodalJEPA(restored_cfg, 32)
            result = restored.load_state_dict_for_restore(blob["model"])
            self.assertEqual(result.unexpected_keys, [])

        cfg1 = tiny_cfg(cross_ms_weight=1.0)
        model1 = MultimodalJEPA(cfg1, 32)
        samples1 = iter([(self.img, self.txt) for _ in range(2)])
        from tests.test_memory_and_losses import RecordingWriter
        writer = RecordingWriter()
        train(model1, lambda: next(samples1), pad_id=3, mask_id=10,
              device=torch.device("cpu"), steps=2, lr=1e-4, optim="adamw",
              max_grad_norm=1.0, grad_accum=1, diag_every=1,
              schedule_steps=2, writer=writer)
        self.assertEqual(writer.scalars[("train/cross_ms", 1)], 0.0)
        self.assertEqual(writer.scalars[("train/cross_ms", 2)], 0.0)


if __name__ == "__main__":
    unittest.main()
