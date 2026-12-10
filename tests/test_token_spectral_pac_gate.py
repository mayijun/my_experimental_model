import unittest

import torch

from model.config import build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA
from training.losses import pac_anchor_prob


class TokenSpectralPacGateTests(unittest.TestCase):
    def _cfg(self, **overrides):
        return build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, flow_heads=2, flow_depth=1, psi_enabled=False,
            anchor_frozen=False, cross_mask=False, flow_enabled=False,
            score_enabled=False, memory_enabled=False,
            token_spectral_weight=0.3, escape_loss_weight=0.0,
            higher_order_weight=0.0, gram_anchor_weight=0.0,
            recon_weight=0.0, jepa_weight=0.0, cross_weight=0.0,
            pac_enabled=True, **overrides)

    def _model(self, cfg):
        torch.manual_seed(139)
        model = MultimodalJEPA(cfg, 100)
        model.train()
        return model

    def _forward(self, model, step):
        torch.manual_seed(1390)
        image = torch.randn(1, 3, 16, 16)
        text = torch.randint(1, 100, (1, 7))
        return model(image, text, pad_id=0, mask_id=99, step=step,
                     total_steps=100, diagnostics=True,
                     return_contrib=True, return_weighted=True)

    def test_default_false_and_checkpoint_roundtrip(self):
        self.assertFalse(self._cfg().token_spectral_pac_ungated)
        cfg = self._cfg(token_spectral_pac_ungated=True)
        restored = config_from_checkpoint(cfg.__dict__)
        self.assertTrue(restored.token_spectral_pac_ungated)

    def test_half_pac_is_exact_equivalent(self):
        cfg_a = self._cfg(pac_anchor_p0=0.5, pac_anchor_pinf=0.5)
        cfg_b = self._cfg(pac_anchor_p0=0.5, pac_anchor_pinf=0.5,
                          token_spectral_pac_ungated=True)
        a = self._forward(self._model(cfg_a), 1)
        b = self._forward(self._model(cfg_b), 1)
        torch.testing.assert_close(a[1]["token_spectral"], b[1]["token_spectral"],
                                   rtol=0, atol=0)
        self.assertEqual(a[2]["token_spectral_pac_ungated"], 0)
        self.assertEqual(b[2]["token_spectral_pac_ungated"], 1)

    def test_only_token_spectral_changes_at_early_pac_step(self):
        cfg_a = self._cfg()
        cfg_b = self._cfg(token_spectral_pac_ungated=True)
        self.assertGreater(float(pac_anchor_prob(1, 100, cfg_a)), 0.9)
        a = self._forward(self._model(cfg_a), 1)
        b = self._forward(self._model(cfg_b), 1)
        # Other loss kernels and total assembly remain the same in structure;
        # only this one weighted base term differs.
        for key in ("recon_txt", "cross_txt", "jepa", "escape_loss",
                    "align_higher", "cross_pred"):
            if key in a[1] and key in b[1]:
                torch.testing.assert_close(a[1][key], b[1][key], rtol=1e-5, atol=1e-6)
        self.assertFalse(torch.allclose(a[4]["token_spectral"], b[4]["token_spectral"]))
        self.assertEqual(float(a[2]["token_spectral_gate_txt"]),
                         1.0 - float(a[2]["token_spectral_gate_img"]))
        self.assertEqual(b[2]["token_spectral_gate_img"], 0.5)
        self.assertEqual(b[2]["token_spectral_gate_txt"], 0.5)

    def test_text_head_gradient_follows_scalar_gate_ratio(self):
        # With every other loss zero, text-head parameters receive only the
        # text spectral path (shared alias excluded by choosing text head).
        cfg_a = self._cfg()
        cfg_b = self._cfg(token_spectral_pac_ungated=True)
        ma = self._model(cfg_a)
        mb = self._model(cfg_b)
        mb.load_state_dict(ma.state_dict())
        fa = self._forward(ma, 1)
        fb = self._forward(mb, 1)
        ga = torch.autograd.grad(fa[4]["token_spectral"],
                                 [ma.text_online.frontend.blocks[-1].mlp[-1].weight], retain_graph=False)[0]
        gb = torch.autograd.grad(fb[4]["token_spectral"],
                                 [mb.text_online.frontend.blocks[-1].mlp[-1].weight], retain_graph=False)[0]
        p = float(pac_anchor_prob(1, 100, cfg_a))
        ratio = 0.5 / (1.0 - p)
        self.assertTrue(torch.isfinite(ga).all() and torch.isfinite(gb).all())
        if ga.norm() > 0:
            torch.testing.assert_close(gb, ga * ratio, rtol=2e-4, atol=2e-6)

    def test_b1_g4_update_and_state_roundtrip(self):
        cfg = self._cfg(token_spectral_pac_ungated=True)
        model = self._model(cfg)
        opt = torch.optim.SGD(model.parameters(), lr=1e-4)
        image = torch.randn(1, 3, 16, 16)
        text = torch.randint(1, 100, (1, 7))
        for k in range(4):
            losses, _, _ = model(image, text, pad_id=0, mask_id=99, step=1,
                                 total_steps=100, diagnostics=False)
            (losses / 4).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
        # The flag is scalar config, not model state; save/restore cfg covers it.
        restored = config_from_checkpoint(cfg.__dict__)
        self.assertTrue(restored.token_spectral_pac_ungated)


if __name__ == "__main__":
    unittest.main()
