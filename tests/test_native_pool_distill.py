import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

import training.losses as losses
from model.config import build_config
from model.encoder import masked_token_mean
from model.jepa import MultimodalJEPA
from training.losses import (native_pool_cosine_loss, native_pool_residual_term,
                             native_token_cosine_loss)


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


class NativeTokenDistillTests(unittest.TestCase):
    def test_valid_row_weighting_and_empty_modality(self):
        torch.manual_seed(0)
        z_i = torch.randn(2, 3, 4, requires_grad=True)
        z_t = torch.randn(2, 2, 4, requires_grad=True)
        teacher_i = torch.randn(2, 3, 6)
        teacher_t = torch.randn(2, 2, 6)
        pi = torch.nn.Linear(4, 6, bias=False)
        pt = torch.nn.Linear(4, 6, bias=False)
        valid_i = torch.tensor([[True, False, False], [True, True, False]])
        valid_t = torch.zeros(2, 2, dtype=torch.bool)
        loss, info = native_token_cosine_loss(
            z_i, valid_i, z_t, valid_t, teacher_i, teacher_t, pi, pt)
        with torch.no_grad():
            cos_i = F.cosine_similarity(pi(z_i), teacher_i, dim=-1)
            expected_i = (1.0 - cos_i[valid_i]).mean()
        self.assertAlmostEqual(float(loss.detach()), 0.5 * float(expected_i), places=6)
        self.assertEqual(info["image"]["rows"], 3)
        self.assertFalse(info["text"]["valid"])
        loss.backward()
        self.assertIsNotNone(pi.weight.grad)
        # 空文本模态仍通过 pt 产生连接零梯度，而不是跳过整个计算图。
        self.assertIsNotNone(pt.weight.grad)
        self.assertEqual(float(pt.weight.grad.abs().sum()), 0.0)

    def test_b1_all_rows_and_teacher_detach(self):
        z = torch.randn(1, 4, 3, requires_grad=True)
        teacher = torch.randn(1, 4, 5, requires_grad=True)
        proj = torch.nn.Linear(3, 5, bias=False)
        valid = torch.ones(1, 4, dtype=torch.bool)
        loss, info = native_token_cosine_loss(
            z, valid, z, valid, teacher, teacher, proj, proj)
        self.assertEqual(info["image"]["rows"], 4)
        loss.backward()
        self.assertIsNotNone(z.grad)
        self.assertIsNone(teacher.grad)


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
        self.attention_masks = []

    def forward(self, input_ids, attention_mask=None):
        self.attention_masks.append(attention_mask)
        h = self.embed(input_ids) * self.scale + 0.01
        pooled = h[:, -1]
        if attention_mask is None:
            pooled = pooled + 1.0
        return SimpleNamespace(last_hidden_state=h,
                               pooler_output=pooled)


class NativePoolMeanLifecycleTests(unittest.TestCase):
    def _model(self, **overrides):
        kwargs = dict(
            native_pool_distill_weight=0.05,
            native_pool_residual_weight=0.05,
            freeze_frontend_img=True, freeze_frontend_txt=True)
        kwargs.update(overrides)
        cfg = build_config(
            "tiny", image_size=32, patch_size=16, dim=16, hidden_dim=16,
            depth=1, heads=4, flow_heads=2, flow_depth=1, text_max_len=4,
            psi_enabled=False, anchor_frozen=True, cross_mask=False,
            flow_enabled=False, score_enabled=False, gram_anchor_weight=0.0,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, curriculum_enabled=False,
            pac_enabled=False, image_frontend="siglip2", freeze_vision=True,
            text_frontend="siglip2_text",
            freeze_text_tower=True,
            **kwargs)
        with patch("transformers.AutoConfig.from_pretrained",
                   return_value=SimpleNamespace(model_type="siglip")), \
             patch("transformers.SiglipVisionModel.from_pretrained",
                   return_value=_DummyVision()), \
             patch("transformers.AutoModel.from_pretrained",
                   return_value=SimpleNamespace(text_model=_DummyText())):
            return MultimodalJEPA(cfg, 32)

    def test_c53_only_native_connectors_unfrozen_and_receive_grad(self):
        from training.train import build_param_groups
        model = self._model(
            train_native_connector_img=True, train_native_connector_txt=True)
        connector_ids = set()
        for mod_name in ("image", "text"):
            enc = getattr(model, f"{mod_name}_online")
            connector = enc.patch_embed.proj
            for p in connector.parameters():
                self.assertTrue(p.requires_grad)
                connector_ids.add(id(p))
                self.assertNotIn(id(p), model._c18_frozen_param_ids)
            for p in enc.frontend.parameters():
                self.assertFalse(p.requires_grad)
            for name, p in enc.patch_embed.named_parameters():
                if not name.startswith("proj."):
                    self.assertFalse(p.requires_grad, name)
        groups = build_param_groups(model, 2e-4)
        grouped = {id(p) for g in groups for p in g["params"]}
        self.assertTrue(connector_ids <= grouped)
        for g in groups:
            if g["name"] in ("anchor", "new"):
                own = {id(p) for p in g["params"]}
                if g["name"] == "anchor":
                    self.assertTrue(any(id(p) in own for p in model.image_online.patch_embed.proj.parameters()))
                else:
                    self.assertTrue(any(id(p) in own for p in model.text_online.patch_embed.proj.parameters()))
        batch = (torch.randn(1, 3, 32, 32), torch.tensor([[2, 7, 8, 3]]))
        loss, _, _ = model(*batch, pad_id=0, mask_id=4, step=1)
        loss.backward()
        for mod_name in ("image", "text"):
            for p in getattr(model, f"{mod_name}_online").patch_embed.proj.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_c53_requires_frontend_freeze_and_old_defaults_off(self):
        with self.assertRaises(ValueError):
            self._model(freeze_frontend_img=False, train_native_connector_img=True)
        model = self._model()
        for mod_name in ("image", "text"):
            self.assertTrue(all(
                not p.requires_grad
                for p in getattr(model, f"{mod_name}_online").patch_embed.proj.parameters()))

    def test_attn_pool_receives_native_pool_distill_gradient(self):
        """§2.2.28 item 6：无对比时 attention query 也必须从 C42 稠密蒸馏拿到梯度。"""
        model = self._model(sample_pool_kind="attn", sample_contrast_weight=0.0)
        self.assertIsNotNone(model.sample_pool)
        model.train()
        batch = (torch.randn(1, 3, 32, 32), torch.tensor([[2, 7, 8, 3]]))
        model._reset_ac_buffer()
        loss, _, _ = model(*batch, pad_id=0, mask_id=4, step=1)
        loss.backward()
        grad = model.sample_pool.query.grad
        self.assertIsNotNone(grad)
        self.assertGreater(float(grad.abs().sum()), 0.0)
        self.assertTrue(torch.isfinite(grad).all())

    def test_teacher_token_anchor_buffer_and_forward(self):
        """§2.2.29：固定投影 buffer 行正交、不训练；前向统计有效。"""
        model = self._model(teacher_token_anchor_weight=0.1)
        proj = model.teacher_token_proj
        self.assertIsNotNone(proj)
        self.assertEqual(tuple(proj.shape), (int(model.cfg.dim), 16))
        self.assertFalse(proj.requires_grad)
        gram = proj @ proj.t()
        expected = torch.eye(int(model.cfg.dim)) * (16 / int(model.cfg.dim))
        torch.testing.assert_close(gram, expected, atol=1e-5, rtol=1e-5)
        model.train()
        batch = (torch.randn(1, 3, 32, 32), torch.tensor([[2, 7, 8, 3]]))
        model._reset_ac_buffer()
        loss, _, stats = model(*batch, pad_id=0, mask_id=4, step=1)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(int(stats["teacher_token_anchor_valid"]), 1)
        self.assertGreater(float(stats["teacher_token_anchor_cos_image"]), -1.0)
        loss.backward()
        self.assertIsNone(self._model().teacher_token_proj)

    def test_c56_last_nomask_only_changes_direct_text_teacher(self):
        model = self._model(native_pool_text_last_nomask=True)
        model.train()
        batch = (torch.randn(1, 3, 32, 32),
                 torch.tensor([[2, 7, 8, 3]]))
        model._reset_ac_buffer()
        captured = {}
        original_loss = losses.native_pool_cosine_from_pooled

        def capture_loss(pool_i, pool_t, teacher_i, teacher_t, *args, **kwargs):
            captured["pool_t"] = pool_t.detach()
            captured["teacher_t"] = teacher_t.detach()
            return original_loss(pool_i, pool_t, teacher_i, teacher_t, *args, **kwargs)

        with patch("training.losses.native_pool_cosine_from_pooled", side_effect=capture_loss):
            loss, parts, stats, contrib = model(
                *batch, pad_id=0, mask_id=4, step=1, return_contrib=True)
        tower = model.text_online.patch_embed.text
        self.assertIs(tower, model.text_target.patch_embed.text)
        self.assertIsNone(tower.attention_masks[-1])
        teachers = model._native_pool_teachers
        self.assertIn("text_last_nomask", teachers)
        self.assertTrue(torch.equal(
            teachers["text_last_nomask"], teachers["text"] + 1.0))
        self.assertTrue(torch.equal(captured["teacher_t"], teachers["text_last_nomask"]))
        expected_cos = F.cosine_similarity(
            model.native_pool_text(captured["pool_t"].float()),
            captured["teacher_t"].float(), dim=-1).mean()
        self.assertAlmostEqual(
            float(stats["native_pool_txt_cos"]), float(expected_cos.detach()), places=5)
        # C43 的 pending 均值仍使用 masked-valid 教师，而非 C56 直接项教师。
        pending_teacher_sum = model._native_pool_pending["text"][2]
        self.assertTrue(torch.allclose(
            pending_teacher_sum, teachers["text"][0].float(), atol=1e-6))
        self.assertFalse(torch.allclose(
            pending_teacher_sum, teachers["text_last_nomask"][0].float()))
        loss.backward()
        self.assertTrue(torch.isfinite(model.native_pool_text.weight.grad).all())

    def test_c56_requires_positive_direct_weight(self):
        with self.assertRaises(ValueError):
            self._model(native_pool_distill_weight=0.0,
                        native_pool_text_last_nomask=True)

    def test_c56_b1_g4_update_commit_and_restore(self):
        from training.train import save_checkpoint

        model = self._model(native_pool_text_last_nomask=True)
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=1e-4)
        before = model.native_pool_text.weight.detach().clone()
        batch = (torch.randn(1, 3, 32, 32),
                 torch.tensor([[2, 7, 8, 3]]))
        model._reset_ac_buffer()
        opt.zero_grad(set_to_none=True)
        losses = []
        for _ in range(4):
            loss, _, _ = model(*batch, pad_id=0, mask_id=4, step=1)
            (loss / 4).backward()
            losses.append(float(loss.detach()))
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        self.assertTrue(torch.isfinite(torch.tensor(losses)).all())
        self.assertTrue(torch.isfinite(grad_norm))
        opt.step()
        model.commit_native_pool_means()
        self.assertFalse(torch.equal(before, model.native_pool_text.weight))
        self.assertTrue(bool(model.np_mean_initialized_text))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c56.pt"
            save_checkpoint(path, model, model.cfg, 32,
                            save_dtype="fp32", step=1)
            blob = torch.load(path, map_location="cpu", weights_only=False)
            restored = self._model(native_pool_text_last_nomask=True)
            result = restored.load_state_dict_for_restore(blob["model"])
            self.assertIn("native_pool_text.weight", blob["model"])
            missing_trainable = [
                k for k in result.missing_keys
                if ".patch_embed.vision." not in k and ".patch_embed.text." not in k]
            self.assertEqual(missing_trainable, [])
            self.assertEqual(result.unexpected_keys, [])
        self.assertTrue(torch.equal(restored.native_pool_text.weight,
                                    model.native_pool_text.weight.cpu()))
        self.assertTrue(torch.equal(restored.np_teacher_mean_text,
                                    model.np_teacher_mean_text.cpu()))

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

    def test_token_only_forward_captures_teachers_and_reports_rows(self):
        model = self._model(native_pool_distill_weight=0.0,
                            native_pool_residual_weight=0.0,
                            native_token_distill_weight=0.05)
        model.train()
        batch = (torch.randn(1, 3, 32, 32),
                 torch.tensor([[2, 7, 8, 3]]))
        loss, parts, stats, contrib = model(
            *batch, pad_id=0, mask_id=4, step=1, return_contrib=True)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("native_token", parts)
        self.assertEqual(stats["native_token_valid_image"], 1)
        self.assertEqual(stats["native_token_rows_image"], 4)
        self.assertEqual(stats["native_token_rows_text"], 4)
        self.assertIn("native_token_cos_image", stats)
        self.assertNotIn("native_pool_valid", stats)
        self.assertAlmostEqual(
            float(contrib["loss_contrib_native_token"].detach()),
            float(0.05 * parts["native_token"].detach()), places=6)
        loss.backward()
        self.assertIsNotNone(model.native_pool_image.weight.grad)
        self.assertTrue(torch.isfinite(model.native_pool_image.weight.grad).all())

    def test_b1_g1_token_only_update_is_finite(self):
        model = self._model(native_pool_distill_weight=0.0,
                            native_pool_residual_weight=0.0,
                            native_token_distill_weight=0.05)
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=1e-4)
        batch = (torch.randn(1, 3, 32, 32),
                 torch.tensor([[2, 7, 8, 3]]))
        model._reset_ac_buffer()
        loss, _, _ = model(*batch, pad_id=0, mask_id=4, step=1)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        self.assertTrue(torch.isfinite(grad_norm))
        opt.step()
        self.assertTrue(torch.isfinite(model.native_pool_image.weight).all())
        self.assertTrue(torch.isfinite(model.native_pool_text.weight).all())

    def test_token_only_checkpoint_saves_and_restores_projections(self):
        from training.train import save_checkpoint

        model = self._model(native_pool_distill_weight=0.0,
                            native_pool_residual_weight=0.0,
                            native_token_distill_weight=0.05)
        model.eval()
        with torch.no_grad():
            model.native_pool_image.weight.normal_()
            model.native_pool_text.weight.normal_()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c46.pt"
            save_checkpoint(path, model, model.cfg, 32,
                            save_dtype="fp32", step=1)
            blob = torch.load(path, map_location="cpu", weights_only=False)
            restored = self._model(native_pool_distill_weight=0.0,
                                   native_pool_residual_weight=0.0,
                                   native_token_distill_weight=0.05)
            restored.load_state_dict_for_restore(blob["model"])
        self.assertTrue(torch.equal(restored.native_pool_image.weight,
                                    model.native_pool_image.weight.cpu()))
        self.assertTrue(torch.equal(restored.native_pool_text.weight,
                                    model.native_pool_text.weight.cpu()))
        self.assertAlmostEqual(restored.cfg.native_token_distill_weight, 0.05)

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
