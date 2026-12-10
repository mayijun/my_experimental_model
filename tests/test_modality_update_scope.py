import copy
import types
import unittest

import torch
from torch import nn

from model.representation import update_target
from training.train import apply_modality_update_resume_guard
from training.update_scope import (
    activate_update_scope,
    modality_param_ids,
    resolve_update_scope,
    validate_distributed_scope,
    validate_param_partition,
)


def cfg(mode="all", pattern="text,image,joint,joint",
        schedule="text:100,image:100,joint:300"):
    return types.SimpleNamespace(
        modality_update_mode=mode,
        modality_update_pattern=pattern,
        modality_update_schedule=schedule,
    )


class ScheduleTests(unittest.TestCase):
    def test_phase_boundaries_and_final_hold(self):
        c = cfg("phases", schedule="text:2,image:3,joint:4")
        expected = {
            1: "text", 2: "text",
            3: "image", 4: "image", 5: "image",
            6: "joint", 9: "joint", 10: "joint", 99: "joint",
        }
        for step, scope in expected.items():
            self.assertEqual(resolve_update_scope(c, step), scope, step)

    def test_cycle_and_fixed_modes(self):
        c = cfg("cycle", pattern="text,image,joint,joint")
        self.assertEqual([resolve_update_scope(c, s) for s in range(1, 6)],
                         ["text", "image", "joint", "joint", "text"])
        self.assertEqual(resolve_update_scope(cfg("text"), 50), "text")
        self.assertEqual(resolve_update_scope(cfg("image"), 50), "image")
        self.assertEqual(resolve_update_scope(cfg("all"), 50), "joint")

    def test_ddp_rejects_unverified_selective_scope(self):
        validate_distributed_scope(cfg("all"), 2)
        with self.assertRaises(ValueError):
            validate_distributed_scope(cfg("phases"), 2)
        validate_distributed_scope(cfg("phases"), 1)

    def test_resume_guard_rejects_schedule_change(self):
        c = cfg("phases")
        args = types.SimpleNamespace(
            modality_update_mode="phases",
            modality_update_pattern="text,image,joint,joint",
            modality_update_schedule="text:100,image:100,joint:100",
        )
        with self.assertRaises(ValueError):
            apply_modality_update_resume_guard(c, args)
        args.modality_update_schedule = c.modality_update_schedule
        self.assertIs(apply_modality_update_resume_guard(c, args), c)


class _Core(nn.Module):
    def __init__(self, value=1.0):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(value))


class _Encoder(nn.Module):
    def __init__(self, value, core):
        super().__init__()
        self.proj = nn.Parameter(torch.tensor(value))
        self.core = core


class _Raw:
    def __init__(self):
        self.shared_online = _Core(1.0)
        self.shared_target = _Core(10.0)
        self.text_online = _Encoder(2.0, self.shared_online)
        self.image_online = _Encoder(3.0, self.shared_online)
        self.text_target = _Encoder(20.0, self.shared_target)
        self.image_target = _Encoder(30.0, self.shared_target)
        self.text_decoder = _Core(4.0)
        self.image_decoder = _Core(5.0)
        self.txt_from_img = _Core(6.0)
        self.img_from_txt = _Core(7.0)
        self.native_pool_text = _Core(8.0)
        self.native_pool_image = _Core(9.0)
        self.image_flow = None
        self.stat_predictors = None
        self.predictor = _Core(10.0)
        self.psi_layer = None
        self.velocity = None


class ParameterMaskTests(unittest.TestCase):
    def setUp(self):
        self.raw = _Raw()
        self.params = [p for p in self.raw.text_online.parameters()]
        self.params += [p for p in self.raw.image_online.parameters()]
        self.params += [p for p in self.raw.text_decoder.parameters()]
        self.params += [p for p in self.raw.image_decoder.parameters()]
        self.params += [p for p in self.raw.txt_from_img.parameters()]
        self.params += [p for p in self.raw.img_from_txt.parameters()]
        self.params += [p for p in self.raw.native_pool_text.parameters()]
        self.params += [p for p in self.raw.native_pool_image.parameters()]
        self.params += [p for p in self.raw.predictor.parameters()]
        self.params = list({id(p): p for p in self.params}.values())

    def test_shared_core_excluded_from_each_modality(self):
        text = modality_param_ids(self.raw, "text")
        image = modality_param_ids(self.raw, "image")
        shared = id(self.raw.shared_online.p)
        self.assertNotIn(shared, text)
        self.assertNotIn(shared, image)
        self.assertIn(id(self.raw.text_online.proj), text)
        self.assertIn(id(self.raw.image_online.proj), image)
        self.assertIn(id(self.raw.text_decoder.p), text)
        self.assertIn(id(self.raw.txt_from_img.p), text)
        self.assertIn(id(self.raw.native_pool_text.p), text)
        self.assertIn(id(self.raw.image_decoder.p), image)
        self.assertIn(id(self.raw.img_from_txt.p), image)
        self.assertIn(id(self.raw.native_pool_image.p), image)
        self.assertNotIn(id(self.raw.predictor.p), text)
        self.assertNotIn(id(self.raw.predictor.p), image)
        self.assertFalse(text & image)
        validate_param_partition(self.raw, self.params)

    def test_unclassified_trainable_module_fails_closed(self):
        self.raw.new_aux = _Core(11.0)
        self.params += list(self.raw.new_aux.parameters())
        with self.assertRaisesRegex(ValueError, "未分配"):
            validate_param_partition(self.raw, self.params)

    def test_moduledict_stat_predictors_follow_modality(self):
        from torch import nn as torch_nn
        self.raw.stat_predictors = torch_nn.ModuleDict({
            "text": _Core(12.0), "image": _Core(13.0)})
        self.params += list(self.raw.stat_predictors.parameters())
        text = modality_param_ids(self.raw, "text")
        image = modality_param_ids(self.raw, "image")
        self.assertIn(id(self.raw.stat_predictors["text"].p), text)
        self.assertNotIn(id(self.raw.stat_predictors["text"].p), image)
        self.assertIn(id(self.raw.stat_predictors["image"].p), image)
        self.assertNotIn(id(self.raw.stat_predictors["image"].p), text)
        validate_param_partition(self.raw, self.params)

    def test_activate_clears_inactive_gradients_without_changing_active(self):
        for p in self.params:
            p.grad = torch.ones_like(p)
        before = self.raw.text_online.proj.grad.clone()
        active = activate_update_scope(self.raw, "text", self.params)
        self.assertIn(self.raw.text_online.proj, active)
        self.assertTrue(torch.equal(self.raw.text_online.proj.grad, before))
        self.assertIsNone(self.raw.image_online.proj.grad)
        self.assertIsNone(self.raw.shared_online.p.grad)
        self.assertIsNone(self.raw.img_from_txt.p.grad)
        self.assertIsNotNone(self.raw.txt_from_img.p.grad)
        self.assertIsNone(self.raw.native_pool_image.p.grad)
        self.assertIsNotNone(self.raw.native_pool_text.p.grad)
        self.assertIsNone(self.raw.predictor.p.grad)

    def test_adamw_none_gradient_skips_weight_decay(self):
        text = self.raw.text_online.proj
        image = self.raw.image_online.proj
        opt = torch.optim.AdamW([text, image], lr=0.1, weight_decay=0.01)
        text.grad = torch.tensor(1.0)
        image.grad = torch.tensor(1.0)
        activate_update_scope(self.raw, "text", [text, image])
        image_before = image.detach().clone()
        text_before = text.detach().clone()
        opt.step()
        self.assertTrue(torch.equal(image.detach(), image_before))
        self.assertFalse(torch.equal(text.detach(), text_before))


class EMAScopeTests(unittest.TestCase):
    def test_text_image_joint_and_shared_ema(self):
        for scope in ("text", "image", "joint"):
            raw = _Raw()
            before = {
                "shared": raw.shared_target.p.detach().clone(),
                "text": raw.text_target.proj.detach().clone(),
                "image": raw.image_target.proj.detach().clone(),
            }
            update_target(raw, decay=0.9, scope=scope)
            shared_changed = not torch.equal(raw.shared_target.p, before["shared"])
            text_changed = not torch.equal(raw.text_target.proj, before["text"])
            image_changed = not torch.equal(raw.image_target.proj, before["image"])
            self.assertEqual(shared_changed, scope == "joint")
            self.assertEqual(text_changed, scope in ("text", "joint"))
            self.assertEqual(image_changed, scope in ("image", "joint"))
            if scope == "text":
                expected = 0.9 * before["text"] + 0.1 * raw.text_online.proj
                self.assertTrue(torch.allclose(raw.text_target.proj, expected))


class TrainLoopScopeIntegrationTests(unittest.TestCase):
    def test_B1_g4_text_then_image_updates_only_active_side_and_ema(self):
        from model import MultimodalJEPA, build_config
        from training.train import make_optimizer, train

        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            share_trunk=True, modality_update_mode="phases",
            modality_update_schedule="text:1,image:1,joint:1",
        )
        model = MultimodalJEPA(cfg, 32)
        optimizer = make_optimizer(model, 1e-4, "adamw")
        batches = [
            (torch.randn(1, 3, 8, 8), torch.tensor([[1, 2, 3, 4]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[2, 3, 4, 5]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[3, 4, 5, 6]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[4, 5, 6, 7]])),
        ]
        cursor = 0

        def batch_fn():
            nonlocal cursor
            item = batches[cursor % len(batches)]
            cursor += 1
            return item

        def first_param(module):
            return next(module.parameters()).detach().clone()

        def text_side_param(encoder):
            if getattr(encoder, "embed_proj", None) is not None:
                return first_param(encoder.embed_proj)
            if getattr(encoder, "embedding", None) is not None:
                return encoder.embedding.weight.detach().clone()
            return first_param(encoder.patch_embed.proj)

        def snapshot():
            raw = model
            return {
                "text_proj": text_side_param(raw.text_online),
                "image_proj": first_param(raw.image_online.patch_embed),
                "shared": first_param(raw.shared_online),
                "text_decoder": first_param(raw.text_decoder),
                "text_target": text_side_param(raw.text_target),
                "image_target": first_param(raw.image_target.patch_embed),
            }

        before = snapshot()
        train(model, batch_fn, pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              optimizer=optimizer, max_grad_norm=1.0, grad_accum=4,
              diag_every=1, schedule_steps=2)
        after_text = snapshot()
        self.assertFalse(torch.equal(after_text["text_decoder"], before["text_decoder"]))
        self.assertFalse(torch.equal(after_text["text_target"], before["text_target"]))
        self.assertTrue(torch.equal(after_text["image_proj"], before["image_proj"]))
        self.assertTrue(torch.equal(after_text["shared"], before["shared"]))
        self.assertTrue(torch.equal(after_text["image_target"], before["image_target"]))

        train(model, batch_fn, pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=2, start_step=1, lr=1e-4,
              optim="adamw", optimizer=optimizer, max_grad_norm=1.0,
              grad_accum=4, diag_every=1, schedule_steps=2)
        after_image = snapshot()
        self.assertTrue(torch.equal(after_image["text_proj"], after_text["text_proj"]))
        self.assertTrue(torch.equal(after_image["text_target"], after_text["text_target"]))
        self.assertTrue(torch.equal(after_image["shared"], after_text["shared"]))
        self.assertFalse(torch.equal(after_image["image_proj"], after_text["image_proj"]))
        self.assertFalse(torch.equal(after_image["image_target"], after_text["image_target"]))

    def test_B1_g1_text_update_is_finite(self):
        from model import MultimodalJEPA, build_config
        from training.train import train

        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            modality_update_mode="text",
        )
        model = MultimodalJEPA(cfg, 32)
        batch = (torch.randn(1, 3, 8, 8), torch.tensor([[1, 2, 3, 4]]))
        train(model, lambda: batch, pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              max_grad_norm=1.0, grad_accum=1, diag_every=1, schedule_steps=1)
        for p in model.text_decoder.parameters():
            self.assertTrue(torch.isfinite(p).all())

    def test_checkpoint_config_roundtrip_preserves_schedule(self):
        from dataclasses import asdict
        from model.config import build_config, config_from_checkpoint
        c = build_config("tiny", modality_update_mode="phases",
                         modality_update_schedule="text:100,image:100,joint:300")
        restored = config_from_checkpoint(asdict(c))
        self.assertEqual(restored.modality_update_mode, "phases")
        self.assertEqual(restored.modality_update_schedule,
                         "text:100,image:100,joint:300")


if __name__ == "__main__":
    unittest.main()
