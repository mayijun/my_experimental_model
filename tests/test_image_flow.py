import copy
import unittest

import torch

from model.config import build_config
from model.image_flow import (
    ImageFlowDecoder,
    image_flow_loss,
    image_to_patches,
    patches_to_image,
    sample_image_flow,
)
from model.decoder import ImageDecoder
from model.jepa import MultimodalJEPA


class _Cfg:
    vision_patch = 2
    image_channels = 3
    image_size = 4
    dim = 8
    rgb_normalization = "none"


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = _Cfg()
        self.image_decoder = ImageDecoder(4, 2, 3, 8, 2, depth=1,
                                          backbone="transformer", attn_layers=1)
        self.image_flow = ImageFlowDecoder(self.image_decoder, 8, 12)


class ImageFlowTests(unittest.TestCase):
    def test_patch_roundtrip(self):
        image = torch.randn(2, 3, 4, 4)
        patches = image_to_patches(image, 2)
        self.assertEqual(patches.shape, (2, 4, 12))
        restored = patches_to_image(patches, 3, 2, 2)
        torch.testing.assert_close(restored, image)

    def test_loss_matches_valid_element_mean_and_endpoints(self):
        model = _Model()
        image = torch.rand(1, 3, 4, 4)
        z = torch.randn(1, 4, 8, requires_grad=True)
        valid = torch.tensor([[True, False, True, False]])
        noise = torch.zeros(1, 4, 12)
        t = torch.zeros(1)
        # At t=0, y_t=noise and target velocity=y-noise.  With a zero output
        # head the prediction is zero and the loss is the valid-y mean square.
        loss = image_flow_loss(model, image, z, valid, noise=noise, t=t)
        y = image_to_patches(image, 2)
        expected = y[0][valid[0]].square().mean()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertIsNotNone(z.grad)
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertIsNotNone(model.image_flow.velocity_head.weight.grad)

    def test_loss_passes_only_y_t_as_image_state(self):
        from unittest import mock
        model = _Model()
        z = torch.randn(1, 4, 8)
        valid = torch.ones(1, 4, dtype=torch.bool)
        image = torch.rand(1, 3, 4, 4)
        noise = torch.randn(1, 4, 12)
        t = torch.tensor([0.25])
        with mock.patch.object(model.image_flow, "velocity",
                               wraps=model.image_flow.velocity) as velocity:
            image_flow_loss(model, image, z, valid, noise=noise, t=t)
            args, kwargs = velocity.call_args
            # velocity(z, noisy_patches, t, valid=...)
            self.assertEqual(len(args), 3)
            y = image_to_patches(image, 2)
            expected_y_t = 0.75 * noise + 0.25 * y
            torch.testing.assert_close(args[1], expected_y_t)
            self.assertNotIn("target", kwargs)
            self.assertNotIn("clean", kwargs)

    def test_clean_target_only_enters_noisy_state_not_condition(self):
        model = _Model()
        with torch.no_grad():
            model.image_flow.velocity_head.weight.normal_(0.0, 0.02)
            model.image_flow.velocity_head.bias.normal_(0.0, 0.02)
        z = torch.randn(1, 4, 8)
        valid = torch.ones(1, 4, dtype=torch.bool)
        noise = torch.randn(1, 4, 12)
        t = torch.tensor([0.4])
        image_a = torch.rand(1, 3, 4, 4)
        image_b = torch.rand(1, 3, 4, 4)
        self.assertFalse(torch.equal(image_a, image_b))
        y_a = image_to_patches(image_a, 2)
        y_b = image_to_patches(image_b, 2)
        # The conditional velocity receives only the supplied noisy state.
        # Calling it with the same y must be identical; clean images are not
        # hidden in a side channel.  Different y is a different noisy state.
        pred_a = model.image_flow.velocity(z, y_a, t, valid)
        pred_b = model.image_flow.velocity(z, y_a, t, valid)
        torch.testing.assert_close(pred_a, pred_b)
        pred_y_b = model.image_flow.velocity(z, y_b, t, valid)
        self.assertGreater(float((pred_a - pred_y_b).abs().max()), 0.0)
        z2 = z + 0.1
        pred_z2 = model.image_flow.velocity(z2, y_a, t, valid)
        self.assertGreater(float((pred_a - pred_z2).abs().max()), 0.0)

    def test_empty_valid_is_connected_zero(self):
        model = _Model()
        z = torch.randn(1, 4, 8, requires_grad=True)
        valid = torch.zeros(1, 4, dtype=torch.bool)
        loss = image_flow_loss(model, torch.rand(1, 3, 4, 4), z, valid)
        self.assertEqual(float(loss.detach()), 0.0)
        loss.backward()
        self.assertIsNotNone(z.grad)
        self.assertEqual(float(z.grad.abs().sum()), 0.0)

    def test_sampling_shape_noise_and_steps_validation(self):
        model = _Model()
        z = torch.randn(1, 4, 8)
        valid = torch.ones(1, 4, dtype=torch.bool)
        g = torch.Generator().manual_seed(7)
        a = sample_image_flow(model, z, valid, steps=2, generator=g)
        self.assertEqual(a.shape, (1, 3, 4, 4))
        noise = torch.randn(1, 4, 12)
        b = sample_image_flow(model, z, valid, steps=2, noise=noise)
        c = sample_image_flow(model, z, valid, steps=2, noise=noise)
        torch.testing.assert_close(b, c)
        # Zero velocity head is still a deterministic map from the initial
        # noise, so different noise must produce different outputs.
        other = torch.zeros_like(noise)
        d = sample_image_flow(model, z, valid, steps=2, noise=other)
        self.assertGreater(float((b - d).abs().mean()), 0.0)
        with self.assertRaises(ValueError):
            sample_image_flow(model, z, valid, steps=0)

    def test_default_config_disables_branch(self):
        cfg = build_config("tiny")
        self.assertEqual(cfg.image_flow_weight, 0.0)
        self.assertGreater(cfg.image_flow_sample_steps, 0)

    def test_deterministic_decoder_forward_unchanged_by_flow_container(self):
        decoder = ImageDecoder(4, 2, 3, 8, 2, depth=1,
                               backbone="transformer", attn_layers=1)
        before = copy.deepcopy(decoder.state_dict())
        flow = ImageFlowDecoder(decoder, 8, 12)
        after = decoder.state_dict()
        self.assertEqual(set(before), set(after))
        for key in before:
            torch.testing.assert_close(before[key], after[key])
        z = torch.randn(1, 4, 8)
        valid = torch.ones(1, 4, dtype=torch.bool)
        out = decoder(z, valid=valid)
        self.assertEqual(out.shape, (1, 3, 4, 4))
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(any(k.startswith("patch_in.") for k in flow.state_dict()))
        self.assertFalse(any(k.startswith("decoder.") for k in flow.state_dict()))


    def test_optin_branch_does_not_reinitialize_deterministic_parameters(self):
        kwargs = dict(dim=16, hidden_dim=16, depth=1, heads=4,
                      image_size=16, patch_size=8, text_max_len=6,
                      flow_heads=2, flow_depth=1, psi_enabled=False,
                      flow_enabled=False, score_enabled=False)
        torch.manual_seed(123)
        off = MultimodalJEPA(build_config("tiny", **kwargs, image_flow_weight=0.0), 11)
        torch.manual_seed(123)
        on = MultimodalJEPA(build_config("tiny", **kwargs, image_flow_weight=0.1), 11)
        off_sd = off.state_dict_for_save()
        on_sd = on.state_dict_for_save()
        for key, value in off_sd.items():
            self.assertIn(key, on_sd, key)
            torch.testing.assert_close(on_sd[key], value, msg=key)
        img = torch.rand(1, 3, 16, 16)
        with torch.no_grad():
            z, valid = off.image_online(img)
            a = off.image_decoder(z, valid=valid)
            b = on.image_decoder(z, valid=valid)
        torch.testing.assert_close(a, b)

    def test_full_forward_backward_accum_and_restore(self):
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4,
            image_size=16, patch_size=8, text_max_len=6,
            flow_heads=2, flow_depth=1, psi_enabled=False,
            flow_enabled=False, score_enabled=False,
            pac_enabled=False, curriculum_enabled=False,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, gram_anchor_weight=0.0,
            image_flow_weight=0.1,
        )
        torch.manual_seed(19)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=1e-4)
        before = model.image_flow.patch_in.weight.detach().clone()
        for accum in (1, 4):
            opt.zero_grad(set_to_none=True)
            last = None
            for micro in range(accum):
                img = torch.rand(1, 3, 16, 16)
                txt = torch.tensor([[1, 4, 5, 2, 0, 0]])
                total, parts, _ = model(
                    img, txt, pad_id=0, mask_id=10, step=1, total_steps=10,
                    diagnostics=False)
                self.assertTrue(torch.isfinite(total))
                self.assertTrue(torch.isfinite(parts["image_flow"]))
                (total / accum).backward()
                last = parts["image_flow"].detach()
            head_grad = model.image_flow.velocity_head.weight.grad
            self.assertIsNotNone(head_grad)
            self.assertTrue(torch.isfinite(head_grad).all())
            if accum == 1:
                # Zero velocity head => no first-step gradient to patch_in.
                self.assertEqual(
                    float(model.image_flow.patch_in.weight.grad.abs().sum()), 0.0)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            self.assertTrue(torch.isfinite(last))
        self.assertFalse(torch.equal(before, model.image_flow.patch_in.weight))
        state = model.state_dict_for_save()
        self.assertTrue(any(k.startswith("image_flow.") for k in state))
        restored = MultimodalJEPA(cfg, 11)
        result = restored.load_state_dict_for_restore(state, strict=True)
        self.assertEqual(result.unexpected_keys, [])
        for key, value in model.image_flow.state_dict().items():
            if key == "time_embed.freqs":
                continue
            torch.testing.assert_close(
                restored.image_flow.state_dict()[key], value)


if __name__ == "__main__":
    unittest.main()
