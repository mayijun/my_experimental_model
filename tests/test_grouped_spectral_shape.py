import os
import tempfile
import unittest

import torch

from model.config import MJEPAConfig, build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA
from training.losses import (
    grouped_spectral_shape_loss,
    position_centered_diagnostics,
    token_within_between,
)
from training.train import save_checkpoint


class GroupedSpectralShapeLossTests(unittest.TestCase):
    def test_pr_value_scale_invariance_and_zero_set(self):
        w = torch.diag(torch.tensor([4.0, 1.0, 0.25], dtype=torch.float64))
        loss, info = grouped_spectral_shape_loss(
            w, n=8, a=2, d=3, nu=6, r_goal=2, eps_t=1e-12)
        self.assertTrue(info["pr_active"])
        self.assertTrue(torch.isfinite(loss))
        weighted, weighted_info = grouped_spectral_shape_loss(
            w, n=8, a=2, d=3, nu=6, r_goal=2, eps_t=1e-12,
            pr_weight=0.05)
        torch.testing.assert_close(
            weighted_info["pr_term"], 0.05 * weighted_info["pr_raw"])
        torch.testing.assert_close(weighted, weighted_info["pr_term"])
        scaled, scaled_info = grouped_spectral_shape_loss(
            w * 3.7, n=8, a=2, d=3, nu=6, r_goal=2, eps_t=1e-12)
        torch.testing.assert_close(loss, scaled)
        self.assertAlmostEqual(float(info["pr"]), float(scaled_info["pr"]), places=12)

        uniform = torch.eye(3, dtype=torch.float64) * 2.0
        zero, uniform_info = grouped_spectral_shape_loss(
            uniform, n=8, a=2, d=3, nu=6, r_goal=3, eps_t=1e-12)
        self.assertEqual(float(zero), 0.0)
        self.assertAlmostEqual(uniform_info["pr"], 3.0, places=12)

    def test_fixed_target_bypass_priority_and_no_lowered_goal(self):
        w = torch.eye(2, dtype=torch.float64)
        cases = [
            dict(n=0, a=0, nu=0, reason="INSUFFICIENT_DF"),
            dict(n=3, a=2, nu=1, reason="INSUFFICIENT_DF"),
            dict(n=4, a=2, nu=2, reason="TARGET_UNREACHABLE"),
        ]
        for case in cases:
            with self.subTest(case=case):
                loss, info = grouped_spectral_shape_loss(
                    w, d=2, r_goal=4, eps_t=1e-12, **{k: v for k, v in case.items()
                                                     if k != "reason"})
                self.assertEqual(float(loss), 0.0)
                self.assertEqual(info["reason"], case["reason"])
                self.assertFalse(info["pr_active"])

        zero_w = torch.zeros(3, 3, dtype=torch.float64)
        loss, info = grouped_spectral_shape_loss(
            zero_w, n=8, a=2, d=3, nu=6, r_goal=2, eps_t=1e-12)
        self.assertEqual(float(loss), 0.0)
        self.assertEqual(info["reason"], "INVALID_ZERO_TRACE")
        zero_w.requires_grad_(True)
        energy_zero_w, energy_zero_info = grouped_spectral_shape_loss(
            zero_w, n=8, a=2, d=3, nu=6, r_goal=2, eps_t=1e-12,
            energy_weight=0.01, tau_w=1.0, std_eps=1e-6)
        self.assertEqual(energy_zero_info["reason"], "INVALID_ZERO_TRACE")
        self.assertEqual(float(energy_zero_info["pr_term"]), 0.0)
        self.assertGreater(float(energy_zero_info["energy_term"].detach()), 0.0)
        energy_zero_w.backward()
        self.assertTrue(torch.isfinite(zero_w.grad).all())
        zero_tokens = torch.zeros(2, 4, 3, dtype=torch.float64, requires_grad=True)
        zero_seq = token_within_between(zero_tokens, None)
        zero_token_loss, _ = grouped_spectral_shape_loss(
            zero_seq["Cw"], n=8, a=2, d=3, nu=6, r_goal=2, eps_t=1e-12,
            energy_weight=0.01, tau_w=1.0, std_eps=1e-6)
        zero_token_loss.backward()
        self.assertTrue(torch.equal(
            zero_tokens.grad, torch.zeros_like(zero_tokens)))

        nan_w = torch.full((3, 3), float("nan"), dtype=torch.float64)
        loss, info = grouped_spectral_shape_loss(
            nan_w, n=8, a=2, d=3, nu=6, r_goal=2, eps_t=1e-12)
        self.assertEqual(float(loss), 0.0)
        self.assertEqual(info["reason"], "NON_FINITE")
        self.assertFalse(torch.isnan(loss))

        huge_w = torch.eye(3) * 1e30
        loss, info = grouped_spectral_shape_loss(
            huge_w, n=8, a=2, d=3, nu=6, r_goal=2, eps_t=1e-12,
            energy_weight=0.01)
        self.assertEqual(float(loss), 0.0)
        self.assertEqual(info["reason"], "NON_FINITE")
        for key in ("pr_term", "energy_term", "pr_raw", "energy_raw"):
            self.assertTrue(torch.isfinite(info[key]))

    def test_rank_one_has_positive_loss_but_zero_token_gradient(self):
        u = torch.tensor([1.0, 2.0, -0.5], dtype=torch.float64)
        u = u / u.norm()
        coef = torch.tensor([-1.0, 0.3, 0.7, 1.4], dtype=torch.float64)
        x = (coef[:, None] * u[None, :]).clone().requires_grad_(True)
        decomposition = token_within_between(x[None], None)
        loss, info = grouped_spectral_shape_loss(
            decomposition["Cw"], n=4, a=1, d=3, nu=3, r_goal=2, eps_t=1e-12)
        self.assertGreater(float(loss.detach()), 0.0)
        self.assertEqual(info["reason"], "ACTIVE_CAPACITY")
        grad, = torch.autograd.grad(loss, x)
        self.assertLess(float(grad.abs().max()), 1e-11)

    def test_matrix_and_token_gradients_match_finite_difference(self):
        torch.manual_seed(7)
        x = (torch.randn(7, 3, dtype=torch.float64)
             * torch.tensor([1.0, 0.15, 0.55], dtype=torch.float64))
        x.requires_grad_(True)
        w = token_within_between(x[None], None)["Cw"]
        loss, _ = grouped_spectral_shape_loss(
            w, n=7, a=1, d=3, nu=6, r_goal=2, eps_t=1e-12)
        grad, = torch.autograd.grad(loss, x)

        def f(values):
            ww = token_within_between(values[None], None)["Cw"]
            ll, _ = grouped_spectral_shape_loss(
                ww, n=7, a=1, d=3, nu=6, r_goal=2, eps_t=1e-12)
            return ll

        eps = 1e-6
        max_error = 0.0
        for i, j in ((0, 0), (2, 1), (5, 2), (6, 0)):
            xp = x.detach().clone()
            xm = x.detach().clone()
            xp[i, j] += eps
            xm[i, j] -= eps
            numerical = float((f(xp) - f(xm)) / (2 * eps))
            max_error = max(max_error, abs(numerical - float(grad[i, j])))
        self.assertLess(max_error, 2e-7)

    def test_energy_hinge_gradient_and_gate_detached(self):
        w = torch.diag(torch.tensor([4.0, 5.0, 6.0], dtype=torch.float64))
        w.requires_grad_(True)
        loss, info = grouped_spectral_shape_loss(
            w, n=6, a=2, d=3, nu=4, r_goal=8, eps_t=1e-12,
            energy_weight=1.0, tau_w=3.0, std_eps=1e-6,
            use_energy_gate=True, q0=0.0, q1=1.0)
        self.assertEqual(info["reason"], "TARGET_UNREACHABLE")
        self.assertIsNone(info["pr"])
        self.assertGreater(float(loss.detach()), 0.0)  # PR=0, energy is active
        self.assertGreater(float(info["energy"]), 0.0)
        self.assertGreater(float(info["q_sigma"]), 0.0)
        grad, = torch.autograd.grad(loss, w)
        sigma = torch.sqrt(torch.diag(w.detach()) / 6.0 + 1e-6)
        expected = torch.diag(-1.0 / (2.0 * 3 * 6.0 * sigma))
        torch.testing.assert_close(grad, expected)

    def test_position_chan_current_gradient_matches_finite_difference(self):
        torch.manual_seed(11)
        state = {}
        old = torch.randn(4, 3, 3, dtype=torch.float64)
        valid_old = torch.ones(4, 3, dtype=torch.bool)
        position_centered_diagnostics(old, valid_old, state=state, differentiable=True)
        cur = torch.randn(2, 3, 3, dtype=torch.float64, requires_grad=True)

        def f(values):
            # Copy the historical summary so finite differences never mutate it.
            local = {k: (v.detach().clone() if torch.is_tensor(v) else v)
                     for k, v in state.items()}
            stats = position_centered_diagnostics(
                values, torch.ones(2, 3, dtype=torch.bool), state=local,
                differentiable=True)
            loss, _ = grouped_spectral_shape_loss(
                stats["W"], n=stats["n"], a=stats["q"], d=3,
                nu=stats["nu"], r_goal=2, eps_t=1e-12)
            return loss

        loss = f(cur)
        grad, = torch.autograd.grad(loss, cur)
        eps = 1e-6
        for i, j, k in ((0, 0, 1), (1, 2, 0), (1, 1, 2)):
            xp = cur.detach().clone()
            xm = cur.detach().clone()
            xp[i, j, k] += eps
            xm[i, j, k] -= eps
            numerical = float((f(xp) - f(xm)) / (2 * eps))
            self.assertAlmostEqual(numerical, float(grad[i, j, k]), delta=2e-6)


    def test_empty_pad_and_missing_q_do_not_create_observations(self):
        z = torch.randn(2, 5, 3, dtype=torch.float64, requires_grad=True)
        valid = torch.tensor([[True, True, False, False, False],
                              [False, False, False, False, False]])
        seq = token_within_between(z, valid)
        self.assertEqual(seq["n"], 2)
        self.assertEqual(seq["g"], 1)
        loss, info = grouped_spectral_shape_loss(
            seq["Cw"], n=seq["n"], a=seq["g"], d=3, nu=1,
            r_goal=2, eps_t=1e-12, energy_weight=0.01)
        self.assertEqual(info["reason"], "INSUFFICIENT_DF")
        self.assertEqual(float(loss.detach()), 0.0)

        state = {}
        zq = torch.randn(2, 5, 3, dtype=torch.float64)
        valid_q = torch.tensor([[True, True, True, False, False],
                                [True, False, False, False, False]])
        stats = position_centered_diagnostics(
            zq, valid_q, state=state, differentiable=True)
        self.assertEqual(stats["n"], 4)
        self.assertEqual(stats["q"], 3)
        self.assertEqual(stats["nu"], 1)
        self.assertEqual(stats["active_n"].tolist(), [2.0])
        self.assertEqual(stats["l2"], 1)


class GroupedSpectralModelTests(unittest.TestCase):
    def _model(self, **overrides):
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, flow_heads=2, flow_depth=1, psi_enabled=False,
            anchor_frozen=False, cross_mask=False, flow_enabled=False,
            score_enabled=False, memory_enabled=False,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, gram_anchor_weight=0.0,
            recon_weight=0.0, jepa_weight=0.0, cross_weight=0.0,
            **overrides)
        return MultimodalJEPA(cfg, 100)

    def test_b1_text_within_pr_backward_and_g1_position_bypass(self):
        model = self._model(token_within_pr_weight=0.05,
                            token_pos_pr_weight=0.05,
                            token_group_pr_r_goal=2)
        model.train()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
        image = torch.randn(1, 3, 16, 16)
        text = torch.randint(0, 100, (1, 5))
        valid_t = torch.ones(1, 5, dtype=torch.bool)
        losses, parts, stats, contrib = model(
            image, text, pad_id=0, mask_id=99, step=1, total_steps=10,
            diagnostics=True, return_contrib=True)
        self.assertTrue(torch.isfinite(losses))
        losses.backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        self.assertEqual(float(parts["token_pos_pr"].detach()), 0.0)
        self.assertEqual(stats["group_pos_reason_img"], "INSUFFICIENT_DF")
        self.assertEqual(stats["group_pos_reason_txt"], "INSUFFICIENT_DF")
        self.assertIn("group_within_reason_txt", stats)
        self.assertIn("token_within_pr", parts)
        for key in ("token_within_pr", "token_pos_pr",
                    "token_within_energy", "token_pos_energy"):
            self.assertTrue(torch.isfinite(contrib[f"loss_contrib_{key}"]))
            self.assertTrue(torch.isfinite(parts[key]))
        self.assertEqual(contrib["loss_contrib_token_within_pr"].shape, ())

        model._reset_ac_buffer()
        model.zero_grad(set_to_none=True)
        losses, _, _ = model(
            image, text, pad_id=0, mask_id=99, step=2, total_steps=10,
            diagnostics=False)
        losses.backward()
        self.assertTrue(torch.isfinite(losses))

    def test_g4_optimizer_step_reset_and_checkpoint_restore(self):
        model = self._model(token_pos_pr_weight=0.05,
                            token_within_pr_weight=0.02,
                            token_group_pr_r_goal=2)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        before = {name: p.detach().clone()
                  for name, p in model.named_parameters() if p.requires_grad}
        image = torch.randn(1, 3, 16, 16)
        text = torch.randint(0, 100, (1, 5))
        for micro in range(4):
            losses, _, stats = model(
                image, text, pad_id=0, mask_id=99, step=1, total_steps=10,
                diagnostics=True)
            self.assertTrue(torch.isfinite(losses))
            losses.backward()
            if micro == 0:
                self.assertEqual(stats["group_pos_reason_txt"], "INSUFFICIENT_DF")
            else:
                self.assertGreaterEqual(stats["token_pos_txt_n"], 2 * (micro + 1))
                self.assertGreaterEqual(stats["token_pos_txt_nu"], 2)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        self.assertTrue(torch.isfinite(grad_norm))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        changed = [name for name, p in model.named_parameters()
                   if p.requires_grad and not torch.equal(p.detach(), before[name])]
        self.assertTrue(changed, "optimizer step 应至少更新一个参数")
        self.assertIsNotNone(getattr(model, "_pos_diag_t", None))
        model._reset_ac_buffer()
        self.assertIsNone(getattr(model, "_pos_diag_t", None))

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "grouped.pt")
            save_checkpoint(path, model, model.cfg, 100, optimizer=optimizer, step=1)
            blob = torch.load(path, map_location="cpu", weights_only=False)
        restored_cfg = config_from_checkpoint(blob["cfg"])
        self.assertEqual(restored_cfg.token_pos_pr_weight, 0.05)
        self.assertEqual(restored_cfg.token_within_pr_weight, 0.02)
        restored = self._model()
        restored.load_state_dict_for_restore(blob["model"])
        restored.restore_missing_targets_from_online(blob["model"])
        restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-4)
        restored_optimizer.load_state_dict(blob["optimizer"])
        for name, param in restored.named_parameters():
            if name in before:
                torch.testing.assert_close(param, dict(model.named_parameters())[name])

    def test_legacy_and_new_position_loss_share_one_chan_merge(self):
        model = self._model(token_pos_spectral_weight=0.01,
                            token_pos_pr_weight=0.05,
                            token_group_pr_r_goal=2)
        model.train()
        image = torch.randn(1, 3, 16, 16)
        text = torch.randint(0, 100, (1, 5))
        model(image, text, pad_id=0, mask_id=99, step=1, total_steps=10)
        losses, parts, stats = model(
            image, text, pad_id=0, mask_id=99, step=1, total_steps=10,
            diagnostics=True)
        self.assertTrue(torch.isfinite(losses))
        self.assertGreater(float(parts["token_pos_spectral"].detach()), 0.0)
        self.assertEqual(stats["token_pos_txt_n"], 10)
        self.assertEqual(stats["token_pos_txt_q"], 5)
        losses.backward()

    def test_config_overrides_and_defaults_are_zero(self):
        cfg = MJEPAConfig()
        self.assertEqual(cfg.token_within_pr_weight, 0.0)
        self.assertEqual(cfg.token_pos_pr_weight, 0.0)
        self.assertEqual(cfg.token_within_energy_weight, 0.0)
        self.assertEqual(cfg.token_pos_energy_weight, 0.0)
        overridden = build_config(
            "tiny", token_within_pr_weight=0.05,
            token_group_pr_r_goal=8, token_group_energy_gate=True)
        self.assertEqual(overridden.token_within_pr_weight, 0.05)
        self.assertEqual(overridden.token_group_pr_r_goal, 8)
        self.assertTrue(overridden.token_group_energy_gate)
        restored = config_from_checkpoint({
            "token_within_pr_weight": 0.05,
            "token_pos_energy_weight": 0.02,
            "token_group_pr_r_goal": 8,
        })
        self.assertEqual(restored.token_within_pr_weight, 0.05)
        self.assertEqual(restored.token_pos_energy_weight, 0.02)
        self.assertEqual(restored.token_group_pr_r_goal, 8)
        old_ckpt = config_from_checkpoint({"dim": 16})
        self.assertEqual(old_ckpt.token_within_pr_weight, 0.0)

    def test_position_window_is_not_in_model_state_dict(self):
        model = self._model(token_pos_pr_weight=0.05)
        model._pos_diag_t = {"state": {"n": torch.ones(1)}}
        state = model.state_dict_for_save()
        self.assertFalse(any("_pos_diag" in key for key in state))


if __name__ == "__main__":
    unittest.main()
