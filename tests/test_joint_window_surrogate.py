import tempfile
import unittest

import torch

from model.cumulative_memory import aggregate, chan_merge, spectral_from_moments
from training.joint_window import (
    correction_coefficients,
    gauss_derivative_wrt_C,
    row_direction_coefficients,
)


class JointWindowSurrogateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(192)
        self.x = torch.randn(7, 4, dtype=torch.float64)
        # aggregate intentionally returns fp32 even for fp64 rows.
        self.n, self.mu, self.C = aggregate(self.x)[:3]

    def test_dC_matches_autograd_without_extra_n_division(self):
        n = self.n.clone()
        C = self.C.clone().requires_grad_(True)
        d = C.size(0)
        loss = ((C / n - torch.eye(d, dtype=C.dtype)) ** 2).sum() / d
        expected = torch.autograd.grad(loss, C)[0]
        actual = gauss_derivative_wrt_C(n, C, d)
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-8)

    def test_row_coefficients_match_full_input_gradient(self):
        x = self.x.clone().requires_grad_(True)
        n, mu, C = aggregate(x)[:3]
        d = C.size(0)
        loss = ((C / n - torch.eye(d, dtype=C.dtype)) ** 2).sum() / d
        expected = torch.autograd.grad(loss, x)[0]
        G = row_direction_coefficients(x, mu, n, C)
        # The surrogate must be linear in x; detached G prevents the factor
        # (x-mu) from being differentiated a second time.
        surrogate = (x * G).sum()
        actual = torch.autograd.grad(surrogate, x)[0]
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-7)

    def test_correction_is_final_minus_prefix_and_scaled_once(self):
        x1 = self.x[:3]
        x2 = self.x[3:]
        p1 = aggregate(x1)[:3]
        p2 = aggregate(torch.cat([x1, x2]))[:3]
        final = aggregate(torch.cat([x1, x2]))[:3]
        scale = 0.3 * 0.5 / 4.0
        Gp = row_direction_coefficients(x1, p1[1], p1[0], p1[2])
        Gf = row_direction_coefficients(x1, final[1], final[0], final[2])
        got = correction_coefficients(x1, p1, final, scale)
        torch.testing.assert_close(got, (Gf - Gp) * scale)
        self.assertEqual(float(got.abs().sum()) >= 0.0, True)
        # Last block's prefix is already the final joint moment.
        last = correction_coefficients(x2, p2, final, scale)
        torch.testing.assert_close(last, torch.zeros_like(last), rtol=0, atol=0)

    def test_three_block_prefix_plus_correction_equals_final_joint_gradient(self):
        torch.manual_seed(193)
        leaves = [torch.randn(k, 3, dtype=torch.float64) for k in (5, 4, 6)]
        prefixes = []
        merged = None
        for x in leaves:
            current = aggregate(x)[:3]
            merged = current if merged is None else chan_merge(*merged, *current)
            prefixes.append(merged)
        final = merged
        weight = 0.3
        accum = 3

        # Direct final objective over all rows (no history detachment).
        direct_rows = torch.cat(leaves, dim=0).clone().requires_grad_(True)
        dn, dmu, dC = aggregate(direct_rows)[:3]
        direct_loss = spectral_from_moments(dn, dC, kind="gauss")  # C is centered Gram
        direct_grad = torch.autograd.grad(direct_loss * weight, direct_rows)[0] / accum

        actual = [torch.zeros_like(x) for x in leaves]
        history = None
        for i, x in enumerate(leaves):
            leaf = x.clone().requires_grad_(True)
            cn, cmu, cC = aggregate(leaf)[:3]
            if history is None:
                n, mu, C = cn, cmu, cC
            else:
                n, mu, C = chan_merge(*history, cn, cmu, cC)
            old_loss = spectral_from_moments(n, C, kind="gauss")
            old_grad = torch.autograd.grad(old_loss * weight / accum, leaf)[0]
            coeff = correction_coefficients(
                leaf, prefixes[i], final, weight / accum)
            correction_grad = torch.autograd.grad((leaf * coeff).sum(), leaf)[0]
            actual[i] = old_grad + correction_grad
            history = prefixes[i]
        offset = 0
        for got, x in zip(actual, leaves):
            expected = direct_grad[offset:offset + x.size(0)]
            offset += x.size(0)
            torch.testing.assert_close(got, expected, rtol=3e-5, atol=3e-7)

    def test_small_n_and_dim_follow_zero_bypass(self):
        x = torch.randn(1, 4, dtype=torch.float64)
        n, mu, C = aggregate(x)[:3]
        self.assertTrue(torch.equal(
            row_direction_coefficients(x, mu, n, C), torch.zeros_like(x)))
        xd = torch.randn(4, 1, dtype=torch.float64)
        n, mu, C = aggregate(xd)[:3]
        self.assertTrue(torch.equal(
            row_direction_coefficients(xd, mu, n, C), torch.zeros_like(xd)))


class JointWindowGuardTests(unittest.TestCase):
    def _raw(self, **cfg_kw):
        from model import MultimodalJEPA, build_config
        cfg = build_config("tiny", dim=16, hidden_dim=16, depth=1, heads=4,
                           image_size=8, patch_size=8, text_max_len=4,
                           flow_enabled=False, score_enabled=False, **cfg_kw)
        return MultimodalJEPA(cfg, 32)

    def test_unsupported_modes_fail_closed(self):
        from training.joint_window import JointWindowCorrection
        cases = (
            ({"spectral_reg": "bures"}, {}),
            ({"spectral_smallbatch_mode": "rank_adaptive"}, {}),
            ({}, {"world_size": 2}),
        )
        for cfg_kw, init_kw in cases:
            raw = self._raw(**cfg_kw)
            with self.assertRaises(ValueError):
                JointWindowCorrection(raw, pad_id=0, grad_accum=4, **init_kw)
        raw = self._raw()
        raw.memory_bank.enabled = False
        with self.assertRaises(ValueError):
            JointWindowCorrection(raw, pad_id=0, grad_accum=4)

    def test_resume_cannot_toggle_switch(self):
        from types import SimpleNamespace
        from training.train import apply_joint_window_resume_guard
        cfg = SimpleNamespace(joint_window_spectral_correction=True)
        requested = False
        with self.assertRaises(ValueError):
            apply_joint_window_resume_guard(cfg, requested)
        self.assertIs(apply_joint_window_resume_guard(cfg, True), cfg)
        self.assertIs(apply_joint_window_resume_guard(cfg, None), cfg)


class JointWindowScopeIntegrationTests(unittest.TestCase):
    def test_replay_cannot_repopulate_frozen_text_gradients(self):
        from model import MultimodalJEPA, build_config
        from training.train import train

        torch.manual_seed(194)
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.3,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            cross_text_all_mask_query=True, joint_window_spectral_correction=True,
            modality_update_mode="image",
        )
        model = MultimodalJEPA(cfg, 32)
        text_before = next(model.text_decoder.parameters()).detach().clone()
        image_before = next(model.image_online.patch_embed.parameters()).detach().clone()
        batches = iter([
            (torch.randn(1, 3, 8, 8), torch.tensor([[1, 2, 3, 4]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[2, 3, 4, 5]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[3, 4, 5, 6]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[4, 5, 6, 7]])),
        ])
        train(model, lambda: next(batches), pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              max_grad_norm=1.0, grad_accum=4, diag_every=1, schedule_steps=1)
        self.assertTrue(torch.equal(
            next(model.text_decoder.parameters()).detach(), text_before))
        self.assertFalse(torch.equal(
            next(model.image_online.patch_embed.parameters()).detach(), image_before))

    def test_B1_g1_has_exactly_zero_correction_replays(self):
        from model import MultimodalJEPA, build_config
        from training.train import train
        from tests.test_memory_and_losses import RecordingWriter

        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.3,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            cross_text_all_mask_query=True, joint_window_spectral_correction=True,
        )
        model = MultimodalJEPA(cfg, 32)
        writer = RecordingWriter()
        batch = (torch.randn(1, 3, 8, 8), torch.tensor([[1, 2, 3, 4]]))
        train(model, lambda: batch, pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              writer=writer, max_grad_norm=1.0, grad_accum=1,
              diag_every=1, schedule_steps=1)
        self.assertEqual(writer.scalars[("train/joint_window_records", 1)], 1.0)
        self.assertEqual(writer.scalars[("train/joint_window_image_nonzero_replays", 1)], 0.0)
        self.assertEqual(writer.scalars[("train/joint_window_text_nonzero_replays", 1)], 0.0)
        for p in model.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_B1_g4_save_restore_then_next_step_runs_correction(self):
        from model import MultimodalJEPA, build_config
        from model.config import config_from_checkpoint
        from training.train import make_optimizer, save_checkpoint, train

        def make_cfg():
            return build_config(
                "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
                patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
                psi_enabled=False, anchor_frozen=False, cross_mask=False,
                flow_enabled=False, score_enabled=False, token_spectral_weight=0.3,
                escape_loss_weight=0.0, higher_order_weight=0.0,
                gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
                cross_text_all_mask_query=True, joint_window_spectral_correction=True,
            )

        def batches():
            return iter([
                (torch.randn(1, 3, 8, 8), torch.tensor([[1, 2, 3, 4]])),
                (torch.randn(1, 3, 8, 8), torch.tensor([[2, 3, 4, 5]])),
                (torch.randn(1, 3, 8, 8), torch.tensor([[3, 4, 5, 6]])),
                (torch.randn(1, 3, 8, 8), torch.tensor([[4, 5, 6, 7]])),
            ])

        cfg = make_cfg()
        torch.manual_seed(195)
        model = MultimodalJEPA(cfg, 32)
        opt = make_optimizer(model, 1e-4, "adamw")
        train(model, lambda: next(batches()), pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              optimizer=opt, max_grad_norm=1.0, grad_accum=4,
              diag_every=1, schedule_steps=2)
        with tempfile.TemporaryDirectory() as td:
            path = f"{td}/c192.pt"
            save_checkpoint(path, model, cfg, 32, save_dtype="fp32",
                            optimizer=opt, step=1, global_micro_step=4)
            blob = torch.load(path, map_location="cpu", weights_only=False)
            restored_cfg = config_from_checkpoint(blob["cfg"])
            self.assertTrue(restored_cfg.joint_window_spectral_correction)
            restored = MultimodalJEPA(restored_cfg, 32)
            restored.load_state_dict_for_restore(blob["model"])
            restored.memory_bank.load_state_dict(blob["memory_bank"])
            restored.train()
            restored_opt = make_optimizer(restored, 1e-4, "adamw")
            restored_opt.load_state_dict(blob["optimizer"])
            train(restored, lambda: next(batches()), pad_id=0, mask_id=10,
                  device=torch.device("cpu"), steps=2, start_step=1, lr=1e-4,
                  optim="adamw", optimizer=restored_opt, max_grad_norm=1.0,
                  grad_accum=4, diag_every=1, schedule_steps=2, start_micro_step=4)
            self.assertEqual(restored.global_micro_step, 8)
            for p in restored.parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all())


if __name__ == "__main__":
    unittest.main()
