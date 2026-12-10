import dataclasses
import unittest

import torch

from model.config import build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA, normalize_state_dict_keys
from model.representation import update_target
from training.train import compile_for_training


def tiny_cfg(**overrides):
    return build_config(
        "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
        patch_size=8, flow_heads=2, flow_depth=1, psi_enabled=False,
        anchor_frozen=False, cross_mask=False, **overrides,
    )


class CheckpointTests(unittest.TestCase):
    def test_compiled_state_dict_roundtrip_shared_and_separate(self):
        for share in (False, True):
            with self.subTest(share=share):
                cfg = tiny_cfg(share_trunk=share)
                model = MultimodalJEPA(cfg, 11)
                compile_for_training(model, True, torch.device("cpu"))
                saved = model.state_dict_for_save()
                self.assertFalse(any("_orig_mod" in k or k.startswith("module.") for k in saved))
                restored = MultimodalJEPA(cfg, 11)
                result = restored.load_state_dict_for_restore(saved)
                self.assertEqual(result.unexpected_keys, [])
                self.assertTrue(torch.equal(
                    model.image_online._orig_mod.patch_embed.weight,
                    restored.image_online.patch_embed.weight,
                ))

    def test_legacy_velocity_without_sigma_embed_copies_time_condition(self):
        cfg = tiny_cfg(score_enabled=True)
        model = MultimodalJEPA(cfg, 11)
        saved = model.state_dict_for_save()
        for key in list(saved):
            if key.startswith("velocity.sigma_embed."):
                del saved[key]
        restored = MultimodalJEPA(cfg, 11)
        result = restored.load_state_dict_for_restore(saved)
        self.assertEqual(result.missing_keys, [])
        self.assertEqual(result.unexpected_keys, [])
        self.assertTrue(restored._sigma_embed_migrated_from_time)
        time_params = dict(model.velocity.time_embed.named_parameters())
        for name, param in restored.velocity.sigma_embed.named_parameters():
            self.assertTrue(torch.equal(param, time_params[name]))

    def test_new_sigma_embed_checkpoint_restores_independently(self):
        cfg = tiny_cfg(score_enabled=True)
        model = MultimodalJEPA(cfg, 11)
        with torch.no_grad():
            for p in model.velocity.sigma_embed.parameters():
                p.add_(0.125)
        saved = model.state_dict_for_save()
        restored = MultimodalJEPA(cfg, 11)
        result = restored.load_state_dict_for_restore(saved)
        self.assertFalse(restored._sigma_embed_migrated_from_time)
        self.assertEqual(result.unexpected_keys, [])
        for (n, p), (n2, p2) in zip(
                model.velocity.sigma_embed.named_parameters(),
                restored.velocity.sigma_embed.named_parameters()):
            self.assertEqual(n, n2)
            self.assertTrue(torch.equal(p, p2))

    def test_unexpected_key_is_not_silently_ignored(self):
        cfg = tiny_cfg()
        model = MultimodalJEPA(cfg, 11)
        saved = model.state_dict_for_save()
        saved["not_a_real_parameter"] = torch.zeros(1)
        with self.assertRaisesRegex(RuntimeError, "unexpected"):
            model.load_state_dict_for_restore(saved)

    def test_old_compiled_duplicate_aliases_normalize(self):
        cfg = tiny_cfg(share_trunk=True)
        model = MultimodalJEPA(cfg, 11)
        saved = model.state_dict_for_save()
        # 模拟 compiled 产物中 image_online.core 与 shared_online 的重复别名。
        for key, value in model.state_dict().items():
            if key.startswith("image_online.core."):
                alias = key.replace("image_online.", "image_online._orig_mod.", 1)
                saved[alias] = value
        normalized = normalize_state_dict_keys(saved)
        self.assertIn("image_online.core.blocks.0.norm1.weight", normalized)
        restored = MultimodalJEPA(cfg, 11)
        restored.load_state_dict_for_restore(saved)

    def test_shared_trunk_ema_updates_once_after_compile(self):
        cfg = tiny_cfg(share_trunk=True)
        model = MultimodalJEPA(cfg, 11)
        compile_for_training(model, True, torch.device("cpu"))
        with torch.no_grad():
            for p in model.shared_online.parameters():
                p.fill_(1.0)
            for p in model.shared_target.parameters():
                p.fill_(0.0)
        update_target(model, 0.9)
        values = {round(p.flatten()[0].item(), 6) for p in model.shared_target.parameters()}
        self.assertEqual(values, {0.1})

    def test_target_and_anchor_are_restored_not_reinitialized(self):
        cfg = tiny_cfg(share_trunk=True)
        cfg.anchor_frozen = True
        model = MultimodalJEPA(cfg, 11)
        # 将 target/anchor 设为与 online 明显不同的固定值。
        with torch.no_grad():
            for p in model.image_target.parameters():
                p.fill_(0.25)
            for p in model.shared_target.parameters():
                p.fill_(0.25)
            for p in model.anchor_image.parameters():
                p.fill_(0.75)
        saved = model.state_dict_for_save()
        self.assertTrue(any(k.startswith("image_target.") for k in saved))
        self.assertTrue(any(k.startswith("anchor_image.") for k in saved))
        restored = MultimodalJEPA(cfg, 11)
        restored.load_state_dict_for_restore(saved)
        restored.restore_missing_targets_from_online(saved)
        target_value = next(p for n, p in restored.image_target.named_parameters()
                            if n == "patch_embed.weight")
        anchor_value = next(p for n, p in restored.anchor_image.named_parameters()
                            if n == "patch_embed.weight")
        self.assertTrue(torch.allclose(target_value, torch.full_like(target_value, 0.25)))
        self.assertTrue(torch.allclose(anchor_value, torch.full_like(anchor_value, 0.75)))

    def test_old_config_fields_migrated_everywhere(self):
        raw = dataclasses.asdict(build_config("tiny"))
        raw.update(align_var_weight=0.5, rho_removed=123)
        cfg = config_from_checkpoint(raw)
        self.assertEqual(cfg.escape_loss_weight, 0.5)
        self.assertFalse(hasattr(cfg, "rho_removed"))

    def test_c52_content_only_config_roundtrip_and_old_defaults_off(self):
        raw = dataclasses.asdict(build_config(
            "tiny", cross_text_all_mask_query=True, cross_text_dense_ce=True,
            cross_text_content_only_ce=True, text_special_token_ids=(1, 2, 3)))
        cfg = config_from_checkpoint(raw)
        self.assertTrue(cfg.cross_text_content_only_ce)
        self.assertEqual(cfg.text_special_token_ids, (1, 2, 3))

        old = dataclasses.asdict(build_config("tiny"))
        old.pop("cross_text_content_only_ce", None)
        old.pop("text_special_token_ids", None)
        restored = config_from_checkpoint(old)
        self.assertFalse(restored.cross_text_content_only_ce)
        self.assertEqual(restored.text_special_token_ids, ())

        invalid = dict(raw, text_special_token_ids=())
        with self.assertRaises(ValueError):
            config_from_checkpoint(invalid)

    def test_c53_connector_config_roundtrip_and_old_defaults_off(self):
        raw = dataclasses.asdict(build_config(
            "tiny", freeze_frontend_txt=True, train_native_connector_txt=True))
        cfg = config_from_checkpoint(raw)
        self.assertTrue(cfg.train_native_connector_txt)
        old = dataclasses.asdict(build_config("tiny"))
        old.pop("train_native_connector_txt", None)
        old.pop("train_native_connector_img", None)
        restored = config_from_checkpoint(old)
        self.assertFalse(restored.train_native_connector_txt)
        self.assertFalse(restored.train_native_connector_img)

    def test_c56_teacher_protocol_config_roundtrip_and_old_default(self):
        raw = dataclasses.asdict(build_config(
            "tiny", native_pool_distill_weight=0.05,
            native_pool_text_last_nomask=True))
        cfg = config_from_checkpoint(raw)
        self.assertTrue(cfg.native_pool_text_last_nomask)
        old = dataclasses.asdict(build_config(
            "tiny", native_pool_distill_weight=0.05))
        old.pop("native_pool_text_last_nomask", None)
        restored = config_from_checkpoint(old)
        self.assertFalse(restored.native_pool_text_last_nomask)

    def test_c57_text_mask_config_roundtrip_and_old_default(self):
        raw = dataclasses.asdict(build_config("tiny", native_text_no_mask=True))
        self.assertTrue(config_from_checkpoint(raw).native_text_no_mask)
        old = dataclasses.asdict(build_config("tiny"))
        old.pop("native_text_no_mask", None)
        self.assertFalse(config_from_checkpoint(old).native_text_no_mask)

    def test_c8_config_roundtrip_and_old_defaults_off(self):
        raw = dataclasses.asdict(build_config(
            "tiny", token_center_anchor_weight=0.1,
            token_center_anchor_min_energy=0.02,
            token_center_pr_weight=0.2, token_center_pr_r_cap=8,
            token_center_pr_energy_low=0.015, token_center_pr_energy_high=0.04))
        cfg = config_from_checkpoint(raw)
        self.assertEqual(cfg.token_center_anchor_weight, 0.1)
        self.assertEqual(cfg.token_center_anchor_min_energy, 0.02)
        self.assertEqual(cfg.token_center_pr_weight, 0.2)
        self.assertEqual(cfg.token_center_pr_r_cap, 8)
        self.assertEqual(cfg.token_center_pr_energy_low, 0.015)
        self.assertEqual(cfg.token_center_pr_energy_high, 0.04)

        old = dataclasses.asdict(build_config("tiny"))
        for key in list(old):
            if key.startswith("token_center_"):
                del old[key]
        restored = config_from_checkpoint(old)
        self.assertEqual(restored.token_center_anchor_weight, 0.0)
        self.assertEqual(restored.token_center_pr_weight, 0.0)
        self.assertEqual(restored.token_center_pr_r_cap, 4)

    def test_c9_config_roundtrip_and_old_checkpoint_defaults_off(self):
        raw = dataclasses.asdict(build_config(
            "tiny", token_c9_weight=0.05, token_c9_r_cap=8,
            token_c9_eta=0.2, token_c9_r99_fraction=0.98,
            token_c9_min_anchor_energy=0.02,
            token_c9_energy_low=0.015, token_c9_energy_high=0.04))
        cfg = config_from_checkpoint(raw)
        self.assertEqual(cfg.token_c9_weight, 0.05)
        self.assertEqual(cfg.token_c9_r_cap, 8)
        self.assertEqual(cfg.token_c9_eta, 0.2)
        self.assertEqual(cfg.token_c9_r99_fraction, 0.98)
        self.assertEqual(cfg.token_c9_min_anchor_energy, 0.02)
        self.assertEqual(cfg.token_c9_energy_low, 0.015)
        self.assertEqual(cfg.token_c9_energy_high, 0.04)

        old = dataclasses.asdict(build_config("tiny"))
        for key in list(old):
            if key.startswith("token_c9_"):
                del old[key]
        restored = config_from_checkpoint(old)
        self.assertEqual(restored.token_c9_weight, 0.0)
        self.assertEqual(restored.token_c9_r_cap, 16)
        self.assertEqual(restored.token_c9_eta, 0.125)


    def test_c10_config_roundtrip_and_old_defaults_off(self):
        raw = dataclasses.asdict(build_config(
            "tiny", token_c10_weight=0.1, token_c10_alpha=0.03,
            token_c10_r_cap=8))
        cfg = config_from_checkpoint(raw)
        self.assertEqual(cfg.token_c10_weight, 0.1)
        self.assertEqual(cfg.token_c10_alpha, 0.03)
        self.assertEqual(cfg.token_c10_r_cap, 8)
        old = dataclasses.asdict(build_config("tiny"))
        for key in list(old):
            if key.startswith("token_c10_"):
                del old[key]
        restored = config_from_checkpoint(old)
        self.assertEqual(restored.token_c10_weight, 0.0)
        self.assertEqual(restored.token_c10_alpha, 0.02)
        self.assertEqual(restored.token_c10_r_cap, 16)


    def test_c11_config_roundtrip_and_old_defaults_off(self):
        raw = dataclasses.asdict(build_config(
            "tiny", token_mid_cos_weight=0.1, token_mid_cos_block=3))
        cfg = config_from_checkpoint(raw)
        self.assertEqual(cfg.token_mid_cos_weight, 0.1)
        self.assertEqual(cfg.token_mid_cos_block, 3)
        old = dataclasses.asdict(build_config("tiny"))
        for key in list(old):
            if key.startswith("token_mid_cos_"):
                del old[key]
        restored = config_from_checkpoint(old)
        self.assertEqual(restored.token_mid_cos_weight, 0.0)
        self.assertEqual(restored.token_mid_cos_block, 5)


    def test_c12_config_roundtrip_and_old_defaults_off(self):
        raw = dataclasses.asdict(build_config("tiny", ssm_token_center=0.25))
        cfg = config_from_checkpoint(raw)
        self.assertEqual(cfg.ssm_token_center, 0.25)
        old = dataclasses.asdict(build_config("tiny"))
        del old["ssm_token_center"]
        restored = config_from_checkpoint(old)
        self.assertEqual(restored.ssm_token_center, 0.0)
        with self.assertRaises(ValueError):
            build_config("tiny", ssm_token_center=1.5)


    def test_c13_config_roundtrip_and_old_defaults_off(self):
        raw = dataclasses.asdict(build_config(
            "tiny", token_direct_ctx_weight=0.1))
        cfg = config_from_checkpoint(raw)
        self.assertEqual(cfg.token_direct_ctx_weight, 0.1)
        old = dataclasses.asdict(build_config("tiny"))
        del old["token_direct_ctx_weight"]
        restored = config_from_checkpoint(old)
        self.assertEqual(restored.token_direct_ctx_weight, 0.0)


    def test_c14_config_roundtrip_and_old_defaults_off(self):
        raw = dataclasses.asdict(build_config(
            "tiny", token_ctx_recon_weight=0.1))
        cfg = config_from_checkpoint(raw)
        self.assertEqual(cfg.token_ctx_recon_weight, 0.1)
        old = dataclasses.asdict(build_config("tiny"))
        del old["token_ctx_recon_weight"]
        restored = config_from_checkpoint(old)
        self.assertEqual(restored.token_ctx_recon_weight, 0.0)


    def test_c15_config_roundtrip_and_old_defaults_off(self):
        raw = dataclasses.asdict(build_config(
            "tiny", token_center_cos_weight=0.1,
            token_center_cos_img_weight=0.2))
        cfg = config_from_checkpoint(raw)
        self.assertEqual(cfg.token_center_cos_weight, 0.1)
        self.assertEqual(cfg.token_center_cos_img_weight, 0.2)
        old = dataclasses.asdict(build_config("tiny"))
        del old["token_center_cos_weight"]
        del old["token_center_cos_img_weight"]
        restored = config_from_checkpoint(old)
        self.assertEqual(restored.token_center_cos_weight, 0.0)
        self.assertEqual(restored.token_center_cos_img_weight, 0.0)

    def test_c16_config_roundtrip_and_old_defaults_off(self):
        raw = dataclasses.asdict(build_config(
            "tiny", token_frontend_center_cos_weight=0.1,
            token_frontend_center_cos_img_weight=0.2))
        cfg = config_from_checkpoint(raw)
        self.assertEqual(cfg.token_frontend_center_cos_weight, 0.1)
        self.assertEqual(cfg.token_frontend_center_cos_img_weight, 0.2)
        old = dataclasses.asdict(build_config("tiny"))
        del old["token_frontend_center_cos_weight"]
        del old["token_frontend_center_cos_img_weight"]
        restored = config_from_checkpoint(old)
        self.assertEqual(restored.token_frontend_center_cos_weight, 0.0)
        self.assertEqual(restored.token_frontend_center_cos_img_weight, 0.0)

    def test_c17_config_roundtrip_and_old_defaults_off(self):
        raw = dataclasses.asdict(build_config(
            "tiny", token_c17_weight=0.05, token_c17_img_weight=0.02,
            token_c17_rho=0.03, token_c17_r_cap=8, token_c17_eps=1e-10))
        cfg = config_from_checkpoint(raw)
        self.assertEqual(cfg.token_c17_weight, 0.05)
        self.assertEqual(cfg.token_c17_img_weight, 0.02)
        self.assertEqual(cfg.token_c17_rho, 0.03)
        self.assertEqual(cfg.token_c17_r_cap, 8)
        self.assertEqual(cfg.token_c17_eps, 1e-10)
        old = dataclasses.asdict(build_config("tiny"))
        for key in ("token_c17_weight", "token_c17_img_weight",
                    "token_c17_rho", "token_c17_r_cap", "token_c17_eps"):
            del old[key]
        restored = config_from_checkpoint(old)
        self.assertEqual(restored.token_c17_weight, 0.0)
        self.assertEqual(restored.token_c17_img_weight, 0.0)
        self.assertEqual(restored.token_c17_rho, 0.01)
        self.assertEqual(restored.token_c17_r_cap, 16)


    def test_c18_freeze_frontend_config_roundtrip_and_old_defaults_off(self):
        raw = dataclasses.asdict(build_config(
            "tiny", freeze_frontend_txt=True, freeze_frontend_img=False))
        cfg = config_from_checkpoint(raw)
        self.assertTrue(cfg.freeze_frontend_txt)
        self.assertFalse(cfg.freeze_frontend_img)
        old = dataclasses.asdict(build_config("tiny"))
        del old["freeze_frontend_txt"]
        del old["freeze_frontend_img"]
        restored = config_from_checkpoint(old)
        self.assertFalse(restored.freeze_frontend_txt)
        self.assertFalse(restored.freeze_frontend_img)


class VisualGridTests(unittest.TestCase):
    def test_siglip_config_uses_16px_decoder_grid(self):
        # 构造时拦截 from_pretrained，避免任何公网请求；只验证网格契约。
        from types import SimpleNamespace
        from unittest.mock import patch

        class DummyVision(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=16)

            def forward(self, pixel_values, interpolate_pos_encoding=False):
                return SimpleNamespace(
                    last_hidden_state=pixel_values.new_zeros(pixel_values.size(0), 4, 16))

        cfg = build_config("tiny", image_frontend="siglip2", dim=16, hidden_dim=16,
                           depth=1, heads=4, flow_heads=2, psi_enabled=False,
                           cross_mask=False, anchor_frozen=False)
        self.assertEqual(cfg.n_patches, 4)
        with patch("transformers.AutoConfig.from_pretrained",
                   return_value=SimpleNamespace(model_type="siglip")), \
             patch("transformers.SiglipVisionModel.from_pretrained",
                   return_value=DummyVision()):
            model = MultimodalJEPA(cfg, 11)
        self.assertEqual(model.image_decoder.n_patches, 4)
        image = model.image_decoder(torch.randn(2, 4, 16))
        self.assertEqual(tuple(image.shape), (2, 3, 32, 32))

    def test_siglip2_patch_inputs_and_mask_before_attention(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        class PatchVision(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=16, patch_size=16)
                self.embeddings = SimpleNamespace(
                    patch_embedding=torch.nn.Linear(3 * 16 * 16, 16)
                )
                self.dummy = torch.nn.Parameter(torch.zeros(1))
                self.last_inputs = None

            def forward(self, **kwargs):
                self.last_inputs = kwargs
                patches = kwargs["pixel_values"]
                return SimpleNamespace(
                    last_hidden_state=patches.new_zeros(patches.size(0), patches.size(1), 16)
                )

        cfg = build_config("tiny", image_size=32, image_frontend="siglip2", dim=16,
                           hidden_dim=16, depth=1, heads=4, flow_heads=2,
                           psi_enabled=False, cross_mask=False, anchor_frozen=True)
        with patch("transformers.AutoConfig.from_pretrained",
                   return_value=SimpleNamespace(model_type="siglip2")), \
             patch("transformers.Siglip2VisionModel.from_pretrained",
                   return_value=PatchVision()):
            model = MultimodalJEPA(cfg, 11)
        mask = torch.tensor([[True, False, False, False],
                             [False, True, False, False]])
        model.image_online(torch.randn(2, 3, 32, 32), mask=mask)
        inputs = model.image_online.patch_embed.vision.last_inputs
        self.assertEqual(tuple(inputs["pixel_values"].shape), (2, 4, 3 * 16 * 16))
        self.assertEqual(tuple(inputs["spatial_shapes"].shape), (2, 2))
        self.assertTrue(torch.all(inputs["pixel_attention_mask"] == 1))
        self.assertTrue(torch.count_nonzero(inputs["pixel_values"][0, 0]) == 0)
        self.assertTrue(torch.count_nonzero(inputs["pixel_values"][1, 1]) == 0)
        self.assertTrue(torch.count_nonzero(inputs["pixel_values"][0, 1]) > 0)
        self.assertIs(model.image_target.patch_embed.vision,
                      model.image_online.patch_embed.vision)
        self.assertIs(model.anchor_image.patch_embed.vision,
                      model.image_online.patch_embed.vision)
        vision_param = next(model.image_online.patch_embed.vision.parameters())
        before = vision_param.detach().clone()
        update_target(model, decay=0.99)
        self.assertTrue(torch.equal(vision_param, before))
        model.train()
        self.assertFalse(model.image_online.patch_embed.vision.training)
        saved = model.state_dict_for_save()
        self.assertFalse(any(".patch_embed.vision." in k for k in saved))
        self.assertTrue(any(k.startswith("image_online.patch_embed.proj.") for k in saved))
        with patch("transformers.AutoConfig.from_pretrained",
                   return_value=SimpleNamespace(model_type="siglip2")), \
             patch("transformers.Siglip2VisionModel.from_pretrained",
                   return_value=PatchVision()):
            restored = MultimodalJEPA(cfg, 11)
        restored.load_state_dict_for_restore(saved)
        self.assertIs(restored.image_target.patch_embed.vision,
                      restored.image_online.patch_embed.vision)

    def test_frozen_siglip_position_interpolation_cache_equivalence_and_version(self):
        from model.encoder import cache_frozen_siglip_pos_embeddings

        class PosEmbeddings(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.position_embedding = torch.nn.Embedding(4, 8)
                self.position_ids = torch.arange(4).unsqueeze(0)
                self.calls = 0

            def interpolate_pos_encoding(self, embeddings, height, width):
                self.calls += 1
                grid = int((embeddings.shape[1]) ** 0.5)
                table = self.position_embedding.weight.view(1, 2, 2, 8).permute(0, 3, 1, 2)
                out = torch.nn.functional.interpolate(
                    table, size=(grid, grid), mode="bicubic", align_corners=False)
                return out.permute(0, 2, 3, 1).view(1, -1, 8)

        vision = torch.nn.Module()
        emb = PosEmbeddings()
        vision.embeddings = emb
        before = emb.position_embedding.weight.detach().clone()
        x = torch.randn(1, 16, 8)
        expected = emb.interpolate_pos_encoding(x, 64, 64)
        self.assertEqual(emb.calls, 1)

        cache_frozen_siglip_pos_embeddings(vision)
        # The test embedding is trainable by default: caching must be bypassed.
        torch.testing.assert_close(emb.interpolate_pos_encoding(x, 64, 64), expected)
        self.assertEqual(emb.calls, 2)
        emb.position_embedding.weight.requires_grad_(False)
        cached_first = emb.interpolate_pos_encoding(x, 64, 64)
        cached_second = emb.interpolate_pos_encoding(x, 64, 64)
        torch.testing.assert_close(cached_first, expected)
        self.assertIs(cached_first, cached_second)
        self.assertEqual(emb.calls, 3)

        # In-place weight/version changes must invalidate the cached table.
        with torch.no_grad():
            emb.position_embedding.weight.add_(0.25)
        changed = emb.interpolate_pos_encoding(x, 64, 64)
        self.assertFalse(torch.allclose(changed, cached_first))
        self.assertEqual(emb.calls, 4)
        with torch.no_grad():
            emb.position_embedding.weight.copy_(before)
        restored = emb.interpolate_pos_encoding(x, 64, 64)
        torch.testing.assert_close(restored, expected)
        self.assertEqual(emb.calls, 5)

        # Native grid lookup remains outside the cache wrapper's interpolation path.
        native = torch.randn(1, 4, 8)
        native_first = emb.interpolate_pos_encoding(native, 32, 32)
        native_second = emb.interpolate_pos_encoding(native, 32, 32)
        torch.testing.assert_close(native_first, native_second)
        self.assertEqual(emb.calls, 7)

    def test_fixed_resolution_siglip2_uses_siglip_class(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from model.encoder import SigLIP2Frontend

        class FixedVision(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=16, patch_size=16)
                self.last_interpolate = None

            def forward(self, pixel_values, interpolate_pos_encoding=False):
                self.last_interpolate = interpolate_pos_encoding
                return SimpleNamespace(
                    last_hidden_state=pixel_values.new_zeros(pixel_values.size(0), 4, 16))

        vision = FixedVision()
        with patch("transformers.AutoConfig.from_pretrained",
                   return_value=SimpleNamespace(model_type="siglip")), \
             patch("transformers.SiglipVisionModel.from_pretrained",
                   return_value=vision) as load:
            front = SigLIP2Frontend("fixed-siglip2", hidden_dim=32, image_size=32)
            front(torch.zeros(1, 3, 32, 32))
        load.assert_called_once_with("fixed-siglip2")
        self.assertIs(front.vision, vision)
        self.assertTrue(vision.last_interpolate)


if __name__ == "__main__":
    unittest.main()
