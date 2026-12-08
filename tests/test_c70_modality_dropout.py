import os
import tempfile
import unittest
from unittest import mock

import torch

from model.config import build_config
from model.jepa import MultimodalJEPA
from training import losses as losses_mod
from training.train import (
    apply_c70_resume_query_mode, resolve_resume_micro_step, save_checkpoint, train)


def _cfg(**overrides):
    values = dict(
        dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
        patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
        psi_enabled=False, anchor_frozen=False, flow_enabled=False,
        score_enabled=False, token_spectral_weight=0.0,
        escape_loss_weight=0.0, higher_order_weight=0.0,
        gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
        cross_text_all_mask_query=False, cross_mask=True,
    )
    values.update(overrides)
    return build_config("tiny", **values)


class C70ScheduleTests(unittest.TestCase):
    def test_legacy_and_ctx_never_drop(self):
        for mode in ("legacy", "ctx"):
            for r in range(6):
                self.assertEqual(
                    losses_mod.cross_pred_query_drop(mode, r), (False, False))

    def test_alternate_complement_and_four_step_balance(self):
        for r in range(8):
            image_drop, text_drop = losses_mod.cross_pred_query_drop("alternate", r)
            self.assertNotEqual(image_drop, text_drop)
        for start in (0, 4, 8):
            flags = [losses_mod.cross_pred_query_drop("alternate", r)
                     for r in range(start, start + 4)]
            self.assertEqual(sum(x[0] for x in flags), 2)
            self.assertEqual(sum(x[1] for x in flags), 2)
        with self.assertRaises(ValueError):
            losses_mod.cross_pred_query_drop("alternate")
        with self.assertRaises(ValueError):
            losses_mod.cross_pred_query_drop("alternate", -1)

    def test_resume_requires_explicit_c70_counter(self):
        legacy = _cfg(cross_pred_query_mode="legacy")
        ctx = _cfg(cross_pred_query_mode="ctx")
        self.assertIsNone(resolve_resume_micro_step({}, legacy))
        with self.assertRaises(ValueError):
            resolve_resume_micro_step({}, ctx)
        self.assertEqual(resolve_resume_micro_step({"global_micro_step": 6}, ctx), 6)
        with self.assertRaises(ValueError):
            resolve_resume_micro_step({"global_micro_step": -1}, ctx)

        resumed = _cfg(cross_pred_query_mode="legacy")
        apply_c70_resume_query_mode(resumed, "alternate")
        self.assertEqual(resumed.cross_pred_query_mode, "alternate")
        apply_c70_resume_query_mode(resumed, None)
        self.assertEqual(resumed.cross_pred_query_mode, "alternate")


class C70ForwardTests(unittest.TestCase):
    def _run(self, mode, micro_step, txt_masked):
        cfg = _cfg(cross_pred_query_mode=mode)
        model = MultimodalJEPA(cfg, 32).eval()
        img = torch.randn(1, 3, 8, 8)
        ids = torch.tensor([[1, 2, 3, 7]])
        calls = []
        real_text_forward = type(model.text_online).forward

        def capture_text(encoder, *args, **kwargs):
            if encoder is model.text_online:
                calls.append(args[0].detach().clone())
            return real_text_forward(encoder, *args, **kwargs)

        # 第一次 mask 与第二次不同，防止误用 CE 的 replaced_txt。
        first_masked = torch.tensor([[1, 10, 3, 7]])
        image_mask = torch.zeros(1, 1, dtype=torch.bool)
        image_targets = []
        text_targets = []
        real_cosine = losses_mod.cosine_loss

        def capture_cosine(a, b, valid=None):
            if a.shape == b.shape and a.size(1) == 1 and valid is not None:
                image_targets.append(valid.detach().clone())
            elif valid is not None:
                text_targets.append(valid.detach().clone())
            return real_cosine(a, b, valid=valid)

        with mock.patch.object(losses_mod, "mask_text",
                               side_effect=[first_masked, txt_masked]), \
                mock.patch.object(losses_mod, "mask_patches", return_value=image_mask), \
                mock.patch.object(type(model.text_online), "forward", new=capture_text), \
                mock.patch.object(losses_mod, "cosine_loss", side_effect=capture_cosine):
            with torch.no_grad():
                loss, parts, _ = losses_mod.forward_losses(
                    model, img, ids, pad_id=7, mask_id=10, step=1,
                    total_steps=10, diagnostics=False,
                    global_micro_step=micro_step)
        return loss, parts, calls, image_targets, text_targets

    def test_ctx_uses_second_mask_and_actual_replaced_targets(self):
        second = torch.tensor([[1, 2, 10, 7]])
        loss, parts, calls, image_targets, text_targets = self._run("ctx", 0, second)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(parts["cross_pred_query_img_drop"], 0.0)
        self.assertEqual(parts["cross_pred_query_txt_drop"], 0.0)
        self.assertEqual(parts["cross_pred_target_tokens_txt"].item(), 1)
        self.assertEqual(parts["cross_pred_target_tokens_img"].item(), 0)
        self.assertEqual(parts["cross_pred_target_valid_img"].item(), 0.0)
        self.assertEqual(parts["cross_pred_target_valid_txt"].item(), 1.0)
        # 最后一次文本编码是 cross-pred source（第二次掩码），ctx 不另编码 drop query。
        torch.testing.assert_close(calls[-1], second)
        self.assertTrue(text_targets[-1].tolist() == [[False, False, True, False]])

    def test_alternate_even_and_odd_drop_flags(self):
        second = torch.tensor([[1, 10, 10, 7]])
        _, even, *_ = self._run("alternate", 0, second)
        self.assertEqual(even["cross_pred_query_img_drop"], 0.0)
        self.assertEqual(even["cross_pred_query_txt_drop"], 1.0)
        _, odd, *_ = self._run("alternate", 1, second)
        self.assertEqual(odd["cross_pred_query_img_drop"], 1.0)
        self.assertEqual(odd["cross_pred_query_txt_drop"], 0.0)

    def test_alternate_requires_counter(self):
        cfg = _cfg(cross_pred_query_mode="alternate")
        model = MultimodalJEPA(cfg, 32).eval()
        with self.assertRaises(ValueError):
            losses_mod.forward_losses(
                model, torch.randn(1, 3, 8, 8),
                torch.tensor([[1, 2, 3, 7]]), pad_id=7, mask_id=10,
                step=1, total_steps=10, diagnostics=False)


class C70TrainingLoopTests(unittest.TestCase):
    def test_b1_g1_and_g4_updates_advance_and_restore_counter(self):
        for accum, expected in ((1, 1), (4, 4)):
            with self.subTest(accum=accum):
                cfg = _cfg(cross_pred_query_mode="alternate", anchor_frozen=True)
                torch.manual_seed(81)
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
                self.assertEqual(model.global_micro_step, expected)
                with tempfile.TemporaryDirectory() as d:
                    path = os.path.join(d, "c70_train.pt")
                    save_checkpoint(path, model, cfg, 32, step=1,
                                    global_micro_step=model.global_micro_step)
                    blob = torch.load(path, map_location="cpu", weights_only=False)
                    self.assertEqual(resolve_resume_micro_step(blob, cfg), expected)


class C70CheckpointTests(unittest.TestCase):
    def test_checkpoint_roundtrip_preserves_micro_step(self):
        cfg = _cfg(cross_pred_query_mode="alternate")
        model = MultimodalJEPA(cfg, 32)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "c70.pt")
            save_checkpoint(path, model, cfg, 32, step=2,
                            global_micro_step=8)
            blob = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(blob["global_micro_step"], 8)
            self.assertEqual(resolve_resume_micro_step(blob, cfg), 8)


if __name__ == "__main__":
    unittest.main()
