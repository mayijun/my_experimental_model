import copy
import unittest

import torch

from model.config import build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA
from training.losses import forward_losses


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


class CrossTextWeightTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(96)
        self.cfg = tiny_cfg()
        self.model = MultimodalJEPA(self.cfg, 32).eval()
        self.img = torch.randn(1, 3, 16, 16)
        self.txt = torch.tensor([[1, 2, 3, 4, 0, 0, 0, 0]])

    def _run(self, model):
        torch.manual_seed(9601)
        return forward_losses(
            model, self.img, self.txt, pad_id=0, mask_id=10,
            step=100, total_steps=100, diagnostics=False,
            return_contrib=True, return_weighted=True)

    def test_none_matches_legacy_pair_sum_exactly(self):
        total, parts, _, contrib, weighted = self._run(self.model)
        wc = self.cfg.cross_weight
        expected = wc * (parts["cross_img"] + parts["cross_txt"])
        torch.testing.assert_close(weighted["cross"], expected, rtol=0, atol=0)
        torch.testing.assert_close(contrib["loss_contrib_cross"], expected, rtol=0, atol=0)
        self.assertEqual(self.cfg.cross_txt_weight, None)
        self.assertTrue(torch.isfinite(total))

    def test_text_scale_changes_only_text_contribution(self):
        base_total, base_parts, _, _, base_weighted = self._run(self.model)
        scaled_cfg = tiny_cfg(cross_txt_weight=0.05)
        scaled_model = MultimodalJEPA(scaled_cfg, 32)
        scaled_model.load_state_dict(self.model.state_dict())
        scaled_model.eval()
        total, parts, _, contrib, weighted = self._run(scaled_model)
        # Same RNG resets produce the same masks and raw losses in eval mode.
        torch.testing.assert_close(parts["cross_img"], base_parts["cross_img"], rtol=0, atol=0)
        torch.testing.assert_close(parts["cross_txt"], base_parts["cross_txt"], rtol=0, atol=0)
        expected = 0.5 * parts["cross_img"] + 0.05 * parts["cross_txt"]
        torch.testing.assert_close(weighted["cross"], expected, rtol=0, atol=0)
        self.assertLess(float(weighted["cross"]), float(base_weighted["cross"]))
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.isfinite(contrib["loss_contrib_cross"]))

    def test_old_cfg_defaults_to_none_and_new_value_roundtrips(self):
        raw = {k: v for k, v in vars(self.cfg).items() if k != "cross_txt_weight"}
        self.assertIsNone(config_from_checkpoint(raw).cross_txt_weight)
        raw["cross_txt_weight"] = 0.05
        restored = config_from_checkpoint(raw)
        self.assertEqual(restored.cross_txt_weight, 0.05)

    def test_b1_g4_update_and_save_restore_with_split_weight(self):
        import os
        import tempfile
        from training.train import save_checkpoint, train

        cfg = tiny_cfg(cross_txt_weight=0.05, pac_enabled=False)
        model = MultimodalJEPA(cfg, 32)
        before = model.txt_from_img.out.weight.detach().clone()

        def batch():
            return self.img, self.txt

        train(model, batch, pad_id=0, mask_id=10, device=torch.device("cpu"),
              steps=1, lr=1e-4, optim="adamw", max_grad_norm=1.0,
              grad_accum=4, diag_every=1, schedule_steps=1)
        self.assertFalse(torch.equal(before, model.txt_from_img.out.weight.detach()))
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "c96.pt")
            save_checkpoint(path, model, cfg, 32, step=1)
            blob = torch.load(path, map_location="cpu", weights_only=False)
            restored_cfg = config_from_checkpoint(blob["cfg"])
            self.assertEqual(restored_cfg.cross_txt_weight, 0.05)
            restored = MultimodalJEPA(restored_cfg, 32)
            result = restored.load_state_dict_for_restore(blob["model"])
            self.assertEqual(result.unexpected_keys, [])


if __name__ == "__main__":
    unittest.main()
