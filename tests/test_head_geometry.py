import unittest

import torch

from model.config import build_config
from model.head_geometry import JLResidualHead, LowRankJLHead, RunningTokenStandardizer, jl_matrix
from model.jepa import MultimodalJEPA
from training.train import build_param_groups


def _cfg(**overrides):
    values = dict(dim=16, hidden_dim=32, depth=1, heads=4, image_size=16, patch_size=8,
                  text_max_len=8, flow_heads=2, flow_depth=1, psi_enabled=False,
                  anchor_frozen=True, cross_mask=False, flow_enabled=False,
                  score_enabled=False, token_spectral_weight=0.0,
                  escape_loss_weight=0.0, higher_order_weight=0.0,
                  gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
                  token_center_anchor_weight=0.0, freeze_frontend_txt=False,
                  freeze_frontend_img=False, block_mask=False)
    values.update(overrides)
    return build_config("tiny", **values)


class HeadGeometryTests(unittest.TestCase):
    def test_jl_rows_are_scaled_orthonormal_and_projection_idempotent(self):
        p = jl_matrix(8, 32, seed=123)
        eye = torch.eye(8)
        self.assertTrue(torch.allclose(p @ p.t(), (32 / 8) * eye, atol=1e-5))
        proj = p.t() @ p
        scale = 32 / 8
        self.assertTrue(torch.allclose(proj @ proj, scale * proj, atol=1e-4))
        self.assertTrue(torch.allclose(proj.t(), proj, atol=1e-6))

    def test_residual_zero_equals_linear_and_buffer_is_nonpersistent(self):
        torch.manual_seed(0)
        a = JLResidualHead(8, 32, seed=7, scale=0.0)
        b = JLResidualHead(8, 32, seed=7, scale=0.5)
        with torch.no_grad():
            b.weight.copy_(a.weight)
            b.bias.copy_(a.bias)
        h = torch.randn(3, 5, 32)
        self.assertTrue(torch.allclose(a(h), h @ a.weight.t() + a.bias))
        self.assertFalse(torch.allclose(a(h), b(h)))
        self.assertNotIn("jl_proj", a.state_dict())

    def test_running_standardizer_updates_only_in_training_and_uses_valid_rows(self):
        torch.manual_seed(0)
        s = RunningTokenStandardizer(4, momentum=0.5)
        h = torch.randn(2, 3, 4)
        valid = torch.tensor([[True, True, False], [True, False, False]])
        out = s(h, valid=valid)
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(int(s.count), 1)
        self.assertFalse(torch.allclose(s.mean, torch.zeros(4)))
        before = s.mean.clone()
        s.eval()
        s(h, valid=valid)
        self.assertTrue(torch.equal(before, s.mean))
        self.assertEqual(int(s.count), 1)

    def test_tiny_model_forward_backward_with_norm_and_freeze(self):
        torch.manual_seed(0)
        cfg = _cfg(text_head_input_norm="running_std", freeze_text_head=True)
        model = MultimodalJEPA(cfg, 32)
        head = model.text_online.head
        self.assertTrue(all(not p.requires_grad for p in head.parameters()))
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]])
        loss, _parts, _stats = model(img, txt, pad_id=0, mask_id=10, diagnostics=False)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(int(model.text_online.head_norm.count), 0)
        for p in model.text_online.head.parameters():
            self.assertIsNone(p.grad)
        groups = build_param_groups(model, 1e-4)
        grouped = {id(p) for g in groups for p in g["params"]}
        self.assertFalse({id(p) for p in head.parameters()} & grouped)
        state = model.state_dict()
        self.assertIn("text_online.head_norm.mean", state)
        self.assertIn("text_online.head_norm.var", state)
        model.load_state_dict(state, strict=True)

    def test_tiny_model_residual_forward(self):
        torch.manual_seed(0)
        cfg = _cfg(text_head_residual_scale=0.5)
        model = MultimodalJEPA(cfg, 32)
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]])
        loss, _parts, _stats = model(img, txt, pad_id=0, mask_id=10, diagnostics=False)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertNotIn("text_online.head.jl_proj", model.state_dict())

    def test_polar_retraction_sets_row_orthonormal_gram(self):
        torch.manual_seed(0)
        model = MultimodalJEPA(_cfg(text_head_polar_retract=True), 32)
        head = model.text_online.head
        with torch.no_grad():
            head.weight.copy_(torch.randn_like(head.weight) * 3.0)
        stats = model.retract_text_head_polar()
        w = head.weight.detach().float()
        err = (w @ w.t() - torch.eye(w.shape[0])).abs().max().item()
        self.assertLess(err, 1e-4)
        self.assertLess(stats["after_gram_max_err"], 1e-4)
        # Adam state is intentionally untouched by the retraction helper.
        self.assertTrue(head.weight.requires_grad)

    def test_polar_retraction_default_is_noop(self):
        torch.manual_seed(0)
        model = MultimodalJEPA(_cfg(), 32)
        before = model.text_online.head.weight.detach().clone()
        self.assertEqual(model.retract_text_head_polar(), {})
        self.assertTrue(torch.equal(before, model.text_online.head.weight))

    def test_old_checkpoint_loads_into_norm_branch(self):
        torch.manual_seed(0)
        base = MultimodalJEPA(_cfg(), 32)
        branch = MultimodalJEPA(_cfg(text_head_input_norm="running_std"), 32)
        branch.load_state_dict_for_restore(base.state_dict())
        self.assertEqual(int(branch.text_online.head_norm.count), 0)
        self.assertTrue(torch.equal(branch.text_online.head.weight, base.text_online.head.weight))

    def test_lowrank_init_exact_jl_and_v_gradient(self):
        torch.manual_seed(0)
        head = LowRankJLHead(8, 32, seed=7, rank=4)
        h = torch.randn(2, 5, 32)
        base = jl_matrix(8, 32, 7)
        self.assertTrue(torch.allclose(head(h), h @ base.t(), atol=1e-6))
        loss = head(h).square().mean()
        loss.backward()
        self.assertIsNotNone(head.v.grad)
        self.assertGreater(float(head.v.grad.abs().sum()), 0.0)
        self.assertTrue(head.u.grad is None or float(head.u.grad.abs().sum()) == 0.0)
        with torch.no_grad():
            head.v.normal_()
        residual = head.u @ head.v.t()
        self.assertLessEqual(torch.linalg.matrix_rank(residual).item(), 4)

    def test_tiny_model_lowrank_forward_and_old_ckpt_load(self):
        torch.manual_seed(0)
        base = MultimodalJEPA(_cfg(), 32)
        model = MultimodalJEPA(_cfg(text_head_lowrank_rank=4), 32)
        model.load_state_dict_for_restore(base.state_dict())
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]])
        loss, _parts, _stats = model(img, txt, pad_id=0, mask_id=10, diagnostics=False)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.text_online.head.v.grad)
        self.assertGreater(float(model.text_online.head.v.grad.abs().sum()), 0.0)
        self.assertNotIn("text_online.head.base", model.state_dict())

    def test_production_presets_use_lowrank_head(self):
        self.assertEqual(build_config("0.3b").text_head_lowrank_rank, 16)
        self.assertEqual(build_config("1b").text_head_lowrank_rank, 16)
        self.assertEqual(build_config("tiny").text_head_lowrank_rank, 0)

    def test_ssm_scan_scale_changes_forward_and_validates_range(self):
        torch.manual_seed(0)
        on = MultimodalJEPA(_cfg(core_depth=2, core_attn_layers=0, ssm_scan_residual_scale=1.0), 32)
        torch.manual_seed(0)
        off = MultimodalJEPA(_cfg(core_depth=2, core_attn_layers=0, ssm_scan_residual_scale=0.0), 32)
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]])
        with torch.no_grad():
            z_on, _ = on.text_online(txt, pad_id=0)
            z_off, _ = off.text_online(txt, pad_id=0)
        self.assertFalse(torch.allclose(z_on, z_off))
        with self.assertRaises(ValueError):
            MultimodalJEPA(_cfg(core_depth=2, core_attn_layers=0,
                                ssm_scan_residual_scale=1.5), 32)




if __name__ == "__main__":
    unittest.main()
