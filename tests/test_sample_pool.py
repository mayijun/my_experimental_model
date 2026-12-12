"""§2.2.28/§2.2.40 样本级 attention/cross-attention 读出与恢复回归。"""
import unittest; import torch
from model.config import build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA
from model.sample_pool import SampleAttentionPool, SampleCrossAttentionPool
class SampleAttentionPoolTests(unittest.TestCase):
    def test_b1_masked_permutation_empty_and_norm(self):
        torch.manual_seed(41); pool = SampleAttentionPool(8).eval(); tokens = torch.randn(1, 7, 8)
        valid = torch.tensor([[1, 1, 0, 1, 0, 0, 1]], dtype=torch.bool); out = pool(tokens, valid); self.assertEqual(tuple(out.shape), (1, 8))
        perm = torch.tensor([3, 0, 6, 1, 4, 2, 5]); out_perm = pool(tokens[:, perm], valid[:, perm])
        torch.testing.assert_close(out, out_perm, atol=1e-05, rtol=1e-05); max_norm = tokens[0, valid[0]].norm(dim=-1).max()
        self.assertLessEqual(out[0].norm().item(), max_norm.item() + 1e-05); empty = torch.zeros_like(valid)
        self.assertEqual(float(pool(tokens, empty).detach().abs().sum()), 0.0)
    def test_uniform_limit_matches_masked_mean(self):
        pool = SampleAttentionPool(4)
        with torch.no_grad():
            pool.query.zero_()
        tokens = torch.randn(2, 5, 4); valid = torch.tensor([[1, 1, 0, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.bool); out = pool(tokens, valid)
        weights = valid.unsqueeze(-1).to(tokens.dtype); mean = (tokens * weights).sum(1) / weights.sum(1).clamp_min(1)
        torch.testing.assert_close(out, mean, atol=1e-06, rtol=1e-06)
    def test_backward_and_query_gradient(self):
        torch.manual_seed(42); pool = SampleAttentionPool(8); tokens = torch.randn(1, 5, 8, requires_grad=True); valid = torch.ones(1, 5, dtype=torch.bool)
        pool(tokens, valid).sum().backward(); self.assertTrue(torch.isfinite(tokens.grad).all()); self.assertIsNotNone(pool.query.grad)
        self.assertGreater(float(pool.query.grad.abs().sum()), 0.0)
    def test_return_weights_matches_forward(self):
        torch.manual_seed(44); pool = SampleAttentionPool(8).eval(); tokens = torch.randn(2, 5, 8)
        valid = torch.tensor([[1, 1, 0, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.bool); pooled, attn = pool(tokens, valid, return_weights=True)
        torch.testing.assert_close(pooled, pool(tokens, valid)); self.assertEqual(tuple(attn.shape), (2, 5))
        torch.testing.assert_close(attn.sum(dim=1), torch.ones(2)); self.assertEqual(float(attn[~valid].detach().abs().sum()), 0.0)


class SampleCrossAttentionPoolTests(unittest.TestCase):
    def test_b1_mask_permutation_empty_and_backward(self):
        torch.manual_seed(51)
        pool = SampleCrossAttentionPool(8, num_queries=2, heads=2, cond_rank=4)
        tokens = torch.randn(1, 7, 8, requires_grad=True)
        valid = torch.tensor([[1, 1, 0, 1, 0, 0, 1]], dtype=torch.bool)
        out, weights = pool(tokens, valid, return_weights=True)
        self.assertEqual(tuple(out.shape), (1, 8))
        self.assertEqual(tuple(weights.shape), (1, 7))
        torch.testing.assert_close(weights.sum(1), torch.ones(1))
        self.assertEqual(float(weights[~valid].abs().sum()), 0.0)
        perm = torch.tensor([3, 0, 6, 1, 4, 2, 5])
        out_perm = pool(tokens[:, perm], valid[:, perm])
        torch.testing.assert_close(out, out_perm, atol=1e-5, rtol=1e-5)
        empty = torch.zeros_like(valid)
        empty_out = pool(tokens, empty)
        self.assertEqual(float(empty_out.detach().abs().sum()), 0.0)
        out.sum().backward()
        self.assertTrue(torch.isfinite(tokens.grad).all())
        self.assertIsNotNone(pool.query.grad)
        self.assertIsNotNone(pool.q_down.weight.grad)
        # q_up 零初始化时，q_down 在第一步的梯度也为零；q_up 自身必须有梯度。
        self.assertIsNotNone(pool.q_up.weight.grad)
        self.assertGreater(float(pool.q_up.weight.grad.abs().sum()), 0.0)

    def test_zero_conditioning_init_matches_frozen_bias_zero(self):
        torch.manual_seed(52)
        pool = SampleCrossAttentionPool(8, num_queries=2, heads=2, cond_rank=4).eval()
        tokens = torch.randn(2, 5, 8)
        valid = torch.ones(2, 5, dtype=torch.bool)
        with torch.no_grad():
            expected_q = pool.query.clone()
            # 仅验证零初始化分支不改变 q0：把 q_up 保持为零，比较显式零偏置。
            q0 = pool.query.unsqueeze(0).expand(2, -1, -1)
            bias = pool.q_up(torch.nn.functional.gelu(pool.q_down(torch.randn(2, 8))))
            self.assertEqual(float(bias.abs().sum()), 0.0)
            self.assertTrue(torch.equal(q0, expected_q.unsqueeze(0).expand_as(q0)))
        self.assertEqual(tuple(pool(tokens, valid).shape), (2, 8))


def _cfg(**overrides):
    base = dict(dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8, text_max_len=6, flow_enabled=False, score_enabled=False, psi_enabled=False, pac_enabled=False, curriculum_enabled=False, token_spectral_weight=0.0, escape_loss_weight=0.0, higher_order_weight=0.0, gram_anchor_weight=0.0, sample_contrast_weight=0.1, sample_contrast_key_source='target', sample_contrast_shared=True, sample_contrast_head_kind='linear', sample_contrast_center=True, sample_contrast_anti_weight=0.1, sample_contrast_anti_min_count=2, sample_contrast_queue_size=8, sample_contrast_min_queue=2)
    base.update(overrides); return build_config('tiny', **base)
class SamplePoolModelTests(unittest.TestCase):
    def test_new_config_defaults_to_crossattn_and_old_ckpt_to_mean(self):
        cfg = _cfg()
        self.assertEqual(cfg.sample_pool_kind, "crossattn")
        model = MultimodalJEPA(cfg, 32)
        self.assertIsInstance(model.sample_pool, SampleCrossAttentionPool)
        raw = dict(cfg.__dict__) if hasattr(cfg, "__dict__") else dict(cfg)
        raw.pop("sample_pool_kind")
        old = config_from_checkpoint(raw)
        self.assertEqual(old.sample_pool_kind, "mean")
        old_model = MultimodalJEPA(old, 32)
        self.assertIsNone(old_model.sample_pool)

    def test_attn_to_crossattn_shape_mismatch_rebuilds_without_warnings(self):
        torch.manual_seed(53)
        attn = MultimodalJEPA(_cfg(sample_pool_kind="attn"), 32)
        cross = MultimodalJEPA(_cfg(sample_pool_kind="crossattn"), 32)
        before = {k: v.detach().clone() for k, v in cross.sample_pool.state_dict().items()}
        pool_state = {
            f"sample_pool.{k}": v for k, v in attn.sample_pool.state_dict().items()}
        # 只提供池化键；其他 encoder 键的 missing 与本测试无关。
        result = cross.load_state_dict_for_restore(pool_state, strict=False)
        self.assertFalse([k for k in result.unexpected_keys if k.startswith("sample_pool.")])
        self.assertEqual(cross.sample_pool.query.shape, (4, 16))
        # 旧 attn.query [d] 不得装入 crossattn.query [K,d]；整块保持当前初始化。
        for key, value in cross.sample_pool.state_dict().items():
            torch.testing.assert_close(value, before[key])
        # 同类型完整保存/恢复必须逐位保留 query。
        cross2 = MultimodalJEPA(_cfg(sample_pool_kind="crossattn"), 32)
        full = cross.state_dict_for_save()
        cross2.load_state_dict_for_restore(full)
        torch.testing.assert_close(cross2.sample_pool.query, cross.sample_pool.query)

    def test_crossattn_b1_model_forward_backward(self):
        torch.manual_seed(54)
        model = MultimodalJEPA(_cfg(sample_pool_kind="crossattn"), 32)
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 2, 3, 4, 0, 0]])
        loss, _parts, _stats = model(img, txt, pad_id=0, mask_id=10)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(model.sample_pool.query.grad)
        self.assertTrue(torch.isfinite(model.sample_pool.query.grad).all())

    def test_crossattn_b1_g4_update_save_restore_and_continue(self):
        import tempfile
        from training.train import make_optimizer, save_checkpoint, train
        from model.config import config_from_checkpoint
        torch.manual_seed(55)
        cfg = _cfg(sample_pool_kind="crossattn")
        model = MultimodalJEPA(cfg, 32)
        opt = make_optimizer(model, 1e-4, "adamw")
        batches = iter([
            (torch.randn(1, 3, 16, 16), torch.tensor([[1, 2, 3, 4, 0, 0]])),
            (torch.randn(1, 3, 16, 16), torch.tensor([[2, 3, 4, 5, 0, 0]])),
            (torch.randn(1, 3, 16, 16), torch.tensor([[3, 4, 5, 6, 0, 0]])),
            (torch.randn(1, 3, 16, 16), torch.tensor([[4, 5, 6, 7, 0, 0]])),
        ])
        before = model.sample_pool.query.detach().clone()
        train(model, lambda: next(batches), pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              optimizer=opt, max_grad_norm=1.0, grad_accum=4,
              diag_every=1, schedule_steps=2)
        self.assertFalse(torch.equal(before, model.sample_pool.query.detach()))
        with tempfile.TemporaryDirectory() as td:
            path = f"{td}/pool.pt"
            save_checkpoint(path, model, cfg, 32, save_dtype="fp32",
                            optimizer=opt, step=1, global_micro_step=4)
            blob = torch.load(path, map_location="cpu", weights_only=False)
            restored_cfg = config_from_checkpoint(blob["cfg"])
            self.assertEqual(restored_cfg.sample_pool_kind, "crossattn")
            restored = MultimodalJEPA(restored_cfg, 32)
            restored.load_state_dict_for_restore(blob["model"])
            restored.train()
            restored_opt = make_optimizer(restored, 1e-4, "adamw")
            restored_opt.load_state_dict(blob["optimizer"])
            torch.testing.assert_close(
                restored.sample_pool.query, model.sample_pool.query)
            more = iter([
                (torch.randn(1, 3, 16, 16), torch.tensor([[5, 6, 7, 8, 0, 0]])),
                (torch.randn(1, 3, 16, 16), torch.tensor([[6, 7, 8, 9, 0, 0]])),
                (torch.randn(1, 3, 16, 16), torch.tensor([[7, 8, 9, 10, 0, 0]])),
                (torch.randn(1, 3, 16, 16), torch.tensor([[8, 9, 10, 11, 0, 0]])),
            ])
            train(restored, lambda: next(more), pad_id=0, mask_id=10,
                  device=torch.device("cpu"), steps=2, start_step=1, lr=1e-4,
                  optim="adamw", optimizer=restored_opt, max_grad_norm=1.0,
                  grad_accum=4, diag_every=1, schedule_steps=2,
                  start_micro_step=4)
            for p in restored.sample_pool.parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all())

    def test_attn_pool_b1_forward_backward_and_migration(self):
        torch.manual_seed(43); model = MultimodalJEPA(_cfg(sample_pool_kind='attn'), 32); self.assertIsNotNone(model.sample_pool)
        img = torch.randn(1, 3, 16, 16); txt = torch.tensor([[1, 2, 3, 4, 0, 0]]); loss, parts, stats = model(img, txt, pad_id=0, mask_id=10)
        self.assertTrue(torch.isfinite(loss)); loss.backward(); self.assertIsNotNone(model.sample_pool.query.grad)
        self.assertTrue(torch.isfinite(model.sample_pool.query.grad).all()); mean_model = MultimodalJEPA(_cfg(sample_pool_kind='mean'), 32)
        mean_model.load_state_dict_for_restore(model.state_dict_for_save()); model.load_state_dict_for_restore(mean_model.state_dict_for_save())
    def test_pool_lr_group_only_for_attn(self):
        from training.train import build_param_groups; attn = MultimodalJEPA(_cfg(sample_pool_kind='attn'), 32)
        names = [g['name'] for g in build_param_groups(attn, 0.0001)]; self.assertIn('sample_pool', names)
        mean = MultimodalJEPA(_cfg(sample_pool_kind='mean'), 32); names = [g['name'] for g in build_param_groups(mean, 0.0001)]
        self.assertNotIn('sample_pool', names)
class SampleContrastDefaultMigrationTests(unittest.TestCase):
    def test_new_config_uses_student_infonce_fifo(self):
        cfg = build_config('tiny')
        self.assertEqual(cfg.sample_contrast_weight, 1.0)
        self.assertEqual(cfg.sample_contrast_loss, 'infonce')
        self.assertFalse(cfg.sample_contrast_use_teacher_global)
        self.assertEqual(cfg.sample_contrast_queue_size, 1024)
        self.assertEqual(cfg.sample_contrast_min_queue, 32)
        self.assertFalse(cfg.conditional_memory_enable)

    def test_legacy_cfg_without_fields_keeps_historical_disabled_route(self):
        cfg = config_from_checkpoint({'dim': 16})
        self.assertEqual(cfg.sample_contrast_weight, 0.0)
        self.assertTrue(cfg.sample_contrast_use_teacher_global)
        explicit = config_from_checkpoint({
            'dim': 16, 'sample_contrast_weight': 1.0,
            'sample_contrast_use_teacher_global': False})
        self.assertEqual(explicit.sample_contrast_weight, 1.0)
        self.assertFalse(explicit.sample_contrast_use_teacher_global)


if __name__ == '__main__':
    unittest.main()
