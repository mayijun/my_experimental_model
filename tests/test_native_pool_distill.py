import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from model.config import build_config
from model.jepa import MultimodalJEPA
from training.losses import native_pool_cosine_loss, native_pool_residual_term


class NativePoolDistillTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.pi = torch.nn.Linear(4, 6, bias=False)
        self.pt = torch.nn.Linear(4, 6, bias=False)

    def test_b1_same_direction_zero_and_teacher_detach(self):
        z_i = torch.randn(1, 3, 4)
        z_t = torch.randn(1, 5, 4)
        vi = torch.ones(1, 3, dtype=torch.bool)
        vt = torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.bool)
        with torch.no_grad():
            ti = self.pi(z_i.mean(1))
            tt = self.pt(z_t[:, :3].mean(1))
        ti.requires_grad_(True)
        tt.requires_grad_(True)
        loss, info = native_pool_cosine_loss(
            z_i, vi, z_t, vt, ti, tt, self.pi, self.pt)
        self.assertAlmostEqual(float(loss.detach()), 0.0, places=6)
        self.assertTrue(info["valid"])
        loss.backward()
        self.assertIsNone(ti.grad)
        self.assertIsNone(tt.grad)

    def test_b1_opposite_direction_positive_and_grad(self):
        z_i = torch.zeros(1, 2, 4)
        z_t = torch.zeros(1, 2, 4)
        z_i[0, 0, 0] = 1.0
        z_t[0, 0, 0] = 1.0
        vi = torch.ones(1, 2, dtype=torch.bool)
        vt = torch.ones(1, 2, dtype=torch.bool)
        ti = -F.normalize(self.pi(z_i.mean(1)).detach(), dim=-1)
        tt = -F.normalize(self.pt(z_t.mean(1)).detach(), dim=-1)
        loss, info = native_pool_cosine_loss(
            z_i, vi, z_t, vt, ti, tt, self.pi, self.pt)
        self.assertGreater(float(loss.detach()), 1.0)
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in self.pi.parameters()))
        self.assertTrue(torch.isfinite(next(self.pi.parameters()).grad).all())

    def test_empty_valid_bypasses_with_finite_zero_gradient(self):
        z_i = torch.randn(1, 2, 4, requires_grad=True)
        z_t = torch.randn(1, 2, 4, requires_grad=True)
        vi = torch.zeros(1, 2, dtype=torch.bool)
        vt = torch.zeros(1, 2, dtype=torch.bool)
        ti = torch.randn(1, 6)
        tt = torch.randn(1, 6)
        loss, info = native_pool_cosine_loss(
            z_i, vi, z_t, vt, ti, tt, self.pi, self.pt)
        self.assertEqual(float(loss), 0.0)
        self.assertFalse(info["valid"])
        loss.backward()
        self.assertIsNotNone(z_i.grad)
        self.assertEqual(float(z_i.grad.abs().sum()), 0.0)

    def test_g4_microbatch_accumulation(self):
        opt = torch.optim.SGD(
            list(self.pi.parameters()) + list(self.pt.parameters()), lr=0.01)
        opt.zero_grad(set_to_none=True)
        for _ in range(4):
            z_i = torch.randn(1, 3, 4)
            z_t = torch.randn(1, 3, 4)
            vi = torch.ones(1, 3, dtype=torch.bool)
            vt = torch.ones(1, 3, dtype=torch.bool)
            with torch.no_grad():
                ti = torch.randn(1, 6)
                tt = torch.randn(1, 6)
            loss, _ = native_pool_cosine_loss(
                z_i, vi, z_t, vt, ti, tt, self.pi, self.pt)
            (loss / 4).backward()
        gn = torch.nn.utils.clip_grad_norm_(
            list(self.pi.parameters()) + list(self.pt.parameters()), 1.0)
        self.assertTrue(torch.isfinite(gn))
        opt.step()
        self.assertTrue(torch.isfinite(next(self.pi.parameters())).all())


class NativePoolResidualTests(unittest.TestCase):
    def test_uninitialized_bypasses_with_zero_gradient(self):
        p = torch.randn(2, 6, requires_grad=True)
        t = torch.randn(2, 6)
        loss, info = native_pool_residual_term(
            p, t, torch.zeros(6), torch.zeros(6), torch.tensor(False))
        self.assertEqual(float(loss), 0.0)
        self.assertFalse(info["valid"])
        loss.backward()
        self.assertEqual(float(p.grad.abs().sum()), 0.0)

    def test_history_is_detached_and_common_offset_cancels(self):
        p = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
        t = p.detach().clone()
        pmean = torch.tensor([50.0, -20.0])
        tmean = pmean.clone()
        loss, info = native_pool_residual_term(
            p + pmean, t + tmean, pmean, tmean, torch.tensor(True))
        self.assertAlmostEqual(float(loss.detach()), 0.0, places=6)
        self.assertTrue(info["valid"])
        loss.backward()
        self.assertIsNotNone(p.grad)
        self.assertTrue(torch.isfinite(p.grad).all())

    def test_zero_residual_is_not_reported_as_perfect_alignment(self):
        p = torch.ones(1, 2)
        t = torch.ones(1, 2)
        mean = torch.ones(2)
        loss, info = native_pool_residual_term(
            p, t, mean, mean, torch.tensor(True))
        # eps 下的零向量余弦不是 1；调用方必须结合 residual norm 解释，
        # 本测试只固定其有限、非零且不冒充 cos=1 的行为。
        self.assertTrue(torch.isfinite(loss))
        self.assertNotAlmostEqual(info["cos"], 1.0, places=6)


class _DummyVision(torch.nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden, patch_size=16)
        self.embeddings = SimpleNamespace(
            patch_embedding=torch.nn.Linear(3 * 16 * 16, hidden))
        self.scale = torch.nn.Parameter(torch.tensor(0.1))

    def forward(self, pixel_values, **kwargs):
        if pixel_values.ndim == 4:
            b, c, h, w = pixel_values.shape
            x = pixel_values.reshape(b, c, h // 16, 16, w // 16, 16)
            x = x.permute(0, 2, 4, 1, 3, 5).reshape(b, -1, 3 * 16 * 16)
        else:
            x = pixel_values
        h = self.embeddings.patch_embedding(x) * self.scale
        return SimpleNamespace(last_hidden_state=h, pooler_output=h.mean(1))


class _DummyText(torch.nn.Module):
    def __init__(self, vocab=32, hidden=16):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden,
                                      max_position_embeddings=8)
        self.embed = torch.nn.Embedding(vocab, hidden)
        self.scale = torch.nn.Parameter(torch.tensor(0.1))

    def forward(self, input_ids, attention_mask=None):
        h = self.embed(input_ids) * self.scale + 0.01
        return SimpleNamespace(last_hidden_state=h,
                               pooler_output=h[:, -1])


class NativePoolMeanLifecycleTests(unittest.TestCase):
    def _model(self):
        cfg = build_config(
            "tiny", image_size=32, patch_size=16, dim=16, hidden_dim=16,
            depth=1, heads=4, flow_heads=2, flow_depth=1, text_max_len=4,
            psi_enabled=False, anchor_frozen=True, cross_mask=False,
            flow_enabled=False, score_enabled=False, gram_anchor_weight=0.0,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, curriculum_enabled=False,
            pac_enabled=False, image_frontend="siglip2", freeze_vision=True,
            freeze_frontend_img=True, text_frontend="siglip2_text",
            freeze_text_tower=True, freeze_frontend_txt=True,
            native_pool_distill_weight=0.05,
            native_pool_residual_weight=0.05)
        with patch("transformers.AutoConfig.from_pretrained",
                   return_value=SimpleNamespace(model_type="siglip")), \
             patch("transformers.SiglipVisionModel.from_pretrained",
                   return_value=_DummyVision()), \
             patch("transformers.AutoModel.from_pretrained",
                   return_value=SimpleNamespace(text_model=_DummyText())):
            return MultimodalJEPA(cfg, 32)

    def test_g4_pending_commits_once_and_second_step_uses_history(self):
        model = self._model()
        model.train()
        batch = (torch.randn(1, 3, 32, 32),
                 torch.tensor([[2, 7, 8, 3]]))
        model._reset_ac_buffer()
        for _ in range(4):
            loss, _, _, _ = model(*batch, pad_id=0, mask_id=4, step=1,
                                  return_contrib=True)
            loss.backward()
        self.assertFalse(bool(model.np_mean_initialized_image))
        self.assertEqual(float(model._native_pool_pending["image"][-1]), 4.0)
        model.commit_native_pool_means()
        self.assertTrue(bool(model.np_mean_initialized_image))
        self.assertEqual(model._native_pool_pending, {})
        old_mean = model.np_proj_mean_image.clone()
        model._reset_ac_buffer()
        _, parts, stats, contrib = model(
            *batch, pad_id=0, mask_id=4, step=2, return_contrib=True)
        self.assertEqual(stats["native_residual_valid_image"], 1)
        self.assertTrue(torch.isfinite(parts["native_pool_residual"]))
        self.assertIn("loss_contrib_native_pool_residual", contrib)
        # 两个模态的原始项分别记录；总项必须是等权平均，不是重复累加。
        raw_i = stats["native_residual_raw_image"]
        raw_t = stats["native_residual_raw_text"]
        self.assertAlmostEqual(float(parts["native_pool_residual"].detach()),
                               0.5 * (raw_i + raw_t), places=6)
        self.assertAlmostEqual(
            float(contrib["loss_contrib_native_pool_residual"].detach()),
            float(0.05 * parts["native_pool_residual"].detach()), places=6)
        self.assertTrue(torch.equal(old_mean, model.np_proj_mean_image))
        model.commit_native_pool_means()
        self.assertFalse(torch.equal(old_mean, model.np_proj_mean_image))

    def test_bf16_checkpoint_keeps_mean_fp32_and_restores(self):
        from training.train import save_checkpoint

        model = self._model()
        model.eval()
        model.np_mean_initialized_image.fill_(True)
        model.np_proj_mean_image.normal_()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c43.pt"
            save_checkpoint(path, model, model.cfg, 32,
                            save_dtype="bf16", step=1)
            blob = torch.load(path, map_location="cpu", weights_only=False)
        self.assertEqual(blob["model"]["np_proj_mean_image"].dtype,
                         torch.float32)
        self.assertEqual(blob["model"]["np_mean_initialized_image"].dtype,
                         torch.bool)
        restored = self._model()
        restored.load_state_dict_for_restore(blob["model"])
        self.assertTrue(torch.equal(restored.np_proj_mean_image,
                                    model.np_proj_mean_image.cpu()))


if __name__ == "__main__":
    unittest.main()
