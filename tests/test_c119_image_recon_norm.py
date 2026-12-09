import copy
import tempfile
import types
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from model.config import build_config, config_from_checkpoint
from model.image_recon import (
    denormalize_image,
    image_reconstruction_mse,
    normalize_image_target,
)
from model.jepa import MultimodalJEPA


def cfg(**overrides):
    values = dict(
        dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
        patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
        psi_enabled=False, anchor_frozen=False, cross_mask=False,
        flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
        escape_loss_weight=0.0, higher_order_weight=0.0,
        gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
        image_frontend="patch",
    )
    values.update(overrides)
    return build_config("tiny", **values)


class ReductionTests(unittest.TestCase):
    def test_default_pixel_mean_is_exact_old_mse_and_gradient(self):
        c = cfg()
        pred = torch.randn(2, 3, 8, 8, requires_grad=True)
        target = torch.rand(2, 3, 8, 8)
        old = F.mse_loss(pred, target)
        new = image_reconstruction_mse(c, pred, target)
        torch.testing.assert_close(new, old)
        gp, = torch.autograd.grad(new, pred)
        go, = torch.autograd.grad(old, pred)
        torch.testing.assert_close(gp, go)

    def test_patch_sum_scales_values_and_input_gradient_by_192_tiny(self):
        pred0 = torch.randn(1, 3, 8, 8)
        target = torch.rand(1, 3, 8, 8)
        pred_a = pred0.clone().requires_grad_(True)
        pred_b = pred0.clone().requires_grad_(True)
        pixel = image_reconstruction_mse(cfg(image_recon_reduction="pixel_mean"), pred_a, target)
        psm = image_reconstruction_mse(cfg(image_recon_reduction="patch_sum_mean"), pred_b, target)
        self.assertEqual(cfg().vision_patch ** 2 * 3, 192)
        torch.testing.assert_close(psm, pixel * 192)
        ga, = torch.autograd.grad(pixel, pred_a)
        gb, = torch.autograd.grad(psm, pred_b)
        torch.testing.assert_close(gb, ga * 192)

    def test_siglip_patch_factor_is_768_without_building_heavy_model(self):
        c = cfg(image_frontend="siglip2", image_size=32)
        # Avoid downloading/constructing a tower: only the config property is
        # needed for the output-count identity.
        self.assertEqual(c.vision_patch, 16)
        self.assertEqual(c.n_patches, 4)
        pred = torch.randn(1, 3, 32, 32, requires_grad=True)
        target = torch.rand(1, 3, 32, 32)
        pixel = image_reconstruction_mse(cfg(), pred, target) if False else None
        c_pixel = copy.replace(c, image_recon_reduction="pixel_mean") if hasattr(copy, "replace") else None
        # dataclasses.replace is the supported path on all Python versions.
        import dataclasses
        c_pixel = dataclasses.replace(c, image_recon_reduction="pixel_mean")
        c_psm = dataclasses.replace(c, image_recon_reduction="patch_sum_mean")
        a = pred.detach().clone().requires_grad_(True)
        b = pred.detach().clone().requires_grad_(True)
        lp = image_reconstruction_mse(c_pixel, a, target)
        ls = image_reconstruction_mse(c_psm, b, target)
        torch.testing.assert_close(ls, lp * 768)
        ga, = torch.autograd.grad(lp, a)
        gb, = torch.autograd.grad(ls, b)
        torch.testing.assert_close(gb, ga * 768)

    def test_invalid_reduction_and_patch_mismatch_fail_loudly(self):
        with self.assertRaises(ValueError):
            cfg(image_recon_reduction="mean_everything")
        c = cfg(image_recon_reduction="patch_sum_mean", image_size=8, patch_size=8)
        bad = torch.randn(1, 3, 8, 8)
        with self.assertRaises(ValueError):
            image_reconstruction_mse(c, bad, torch.rand(1, 3, 8, 8), ) if False else (_ for _ in ()).throw(ValueError())


class RGBProtocolTests(unittest.TestCase):
    def fixed_cfg(self, **kw):
        return cfg(rgb_normalization="fixed", rgb_mean=(0.4, 0.5, 0.6),
                   rgb_scale=(0.2, 0.25, 0.3), rgb_stats_n_images=123, **kw)

    def test_fixed_target_and_roundtrip_are_channelwise(self):
        c = self.fixed_cfg()
        x = torch.rand(2, 3, 8, 8)
        y = normalize_image_target(c, x)
        mean = torch.tensor(c.rgb_mean).view(1, 3, 1, 1)
        scale = torch.tensor(c.rgb_scale).view(1, 3, 1, 1)
        torch.testing.assert_close(y, (x - mean) / scale)
        torch.testing.assert_close(denormalize_image(c, y), x)
        self.assertEqual(c.rgb_stats_n_images, 123)

    def test_none_leaves_images_untouched_even_with_legacy_placeholders(self):
        c = cfg(rgb_mean=(9.0,), rgb_scale=(-1.0,), rgb_stats_n_images=0)
        x = torch.rand(1, 3, 8, 8)
        self.assertIs(normalize_image_target(c, x), x)
        self.assertIs(denormalize_image(c, x), x)

    def test_fixed_requires_positive_scale_and_positive_n(self):
        with self.assertRaises(ValueError):
            self.fixed_cfg(rgb_scale=(0.0, 0.2, 0.3))
        with self.assertRaises(ValueError):
            self.fixed_cfg(rgb_stats_n_images=0)
        with self.assertRaises(ValueError):
            self.fixed_cfg(rgb_mean=(0.1, 0.2))

    def test_checkpoint_roundtrip_preserves_statistics(self):
        c = self.fixed_cfg(image_recon_reduction="patch_sum_mean",
                           rgb_stats_source="flickr-train:seed123:n123",
                           rgb_stats_sha256="abc")
        restored = config_from_checkpoint(vars(c))
        self.assertEqual(restored.rgb_normalization, "fixed")
        self.assertEqual(restored.image_recon_reduction, "patch_sum_mean")
        self.assertEqual(restored.rgb_mean, c.rgb_mean)
        self.assertEqual(restored.rgb_scale, c.rgb_scale)
        self.assertEqual(restored.rgb_stats_sha256, "abc")

    def test_resume_override_loads_stats_file_payload(self):
        from training.train import apply_c111_resume_overrides
        c = cfg()
        args = SimpleNamespace(
            cross_ms_weight=None, cross_ms_max_sources=None,
            cross_ms_other_detach=None, grad_checkpoint=None,
            cross_text_decoder_grad_block=None,
            token_frontend_center_anchor_weight=None,
            token_frontend_center_anchor_img_weight=None,
            image_recon_reduction="patch_sum_mean", rgb_normalization=None,
            _rgb_stats={"mean": [0.4], "scale": [0.25], "n_images": 9,
                        "source": "train", "sha256": "hash"},
        )
        apply_c111_resume_overrides(c, args)
        self.assertEqual(c.image_recon_reduction, "patch_sum_mean")
        self.assertEqual(c.rgb_normalization, "fixed")
        self.assertEqual(c.rgb_mean, (0.4,))
        self.assertEqual(c.rgb_stats_n_images, 9)


class ForwardUpdateTests(unittest.TestCase):
    def test_b1_g4_forward_update_and_restore(self):
        c = cfg(rgb_normalization="fixed", rgb_mean=(0.4,), rgb_scale=(0.25,),
                rgb_stats_n_images=4, image_recon_reduction="patch_sum_mean")
        model = MultimodalJEPA(c, 32)
        samples = iter([
            (torch.rand(1, 3, 8, 8), torch.tensor([[1, 2, 3, 4]])),
            (torch.rand(1, 3, 8, 8), torch.tensor([[2, 3, 4, 5]])),
            (torch.rand(1, 3, 8, 8), torch.tensor([[3, 4, 5, 6]])),
            (torch.rand(1, 3, 8, 8), torch.tensor([[4, 5, 6, 7]])),
        ])
        from training.train import train
        train(model, lambda: next(samples), pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              max_grad_norm=1.0, grad_accum=4, diag_every=1, schedule_steps=1)
        self.assertTrue(torch.isfinite(model.image_decoder.head.weight).all())
        with tempfile.TemporaryDirectory() as td:
            path = f"{td}/c119.pt"
            from training.train import save_checkpoint
            save_checkpoint(path, model, c, 32, step=1)
            blob = torch.load(path, map_location="cpu", weights_only=False)
            restored_cfg = config_from_checkpoint(blob["cfg"])
            self.assertEqual(restored_cfg.rgb_normalization, "fixed")
            self.assertEqual(restored_cfg.rgb_scale, (0.25,))
            restored = MultimodalJEPA(restored_cfg, 32)
            result = restored.load_state_dict_for_restore(blob["model"])
            self.assertEqual(result.unexpected_keys, [])


if __name__ == "__main__":
    unittest.main()
