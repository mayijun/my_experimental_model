"""§2.2.28 样本级 attention pooling 的掩码、置换、凸组合与 B=1 回归。"""

import unittest

import torch

from model.config import build_config
from model.jepa import MultimodalJEPA
from model.sample_pool import SampleAttentionPool


class SampleAttentionPoolTests(unittest.TestCase):
    def test_b1_masked_permutation_empty_and_norm(self):
        torch.manual_seed(41)
        pool = SampleAttentionPool(8).eval()
        tokens = torch.randn(1, 7, 8)
        valid = torch.tensor([[1, 1, 0, 1, 0, 0, 1]], dtype=torch.bool)
        out = pool(tokens, valid)
        self.assertEqual(tuple(out.shape), (1, 8))
        perm = torch.tensor([3, 0, 6, 1, 4, 2, 5])
        out_perm = pool(tokens[:, perm], valid[:, perm])
        torch.testing.assert_close(out, out_perm, atol=1e-5, rtol=1e-5)
        max_norm = tokens[0, valid[0]].norm(dim=-1).max()
        self.assertLessEqual(out[0].norm().item(), max_norm.item() + 1e-5)
        empty = torch.zeros_like(valid)
        self.assertEqual(float(pool(tokens, empty).detach().abs().sum()), 0.0)

    def test_uniform_limit_matches_masked_mean(self):
        pool = SampleAttentionPool(4)
        with torch.no_grad():
            pool.query.zero_()
        tokens = torch.randn(2, 5, 4)
        valid = torch.tensor([[1, 1, 0, 1, 0], [1, 1, 1, 1, 1]],
                             dtype=torch.bool)
        out = pool(tokens, valid)
        weights = valid.unsqueeze(-1).to(tokens.dtype)
        mean = (tokens * weights).sum(1) / weights.sum(1).clamp_min(1)
        torch.testing.assert_close(out, mean, atol=1e-6, rtol=1e-6)

    def test_backward_and_query_gradient(self):
        torch.manual_seed(42)
        pool = SampleAttentionPool(8)
        tokens = torch.randn(1, 5, 8, requires_grad=True)
        valid = torch.ones(1, 5, dtype=torch.bool)
        pool(tokens, valid).sum().backward()
        self.assertTrue(torch.isfinite(tokens.grad).all())
        self.assertIsNotNone(pool.query.grad)
        self.assertGreater(float(pool.query.grad.abs().sum()), 0.0)

    def test_return_weights_matches_forward(self):
        torch.manual_seed(44)
        pool = SampleAttentionPool(8).eval()
        tokens = torch.randn(2, 5, 8)
        valid = torch.tensor([[1, 1, 0, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
        pooled, attn = pool(tokens, valid, return_weights=True)
        torch.testing.assert_close(pooled, pool(tokens, valid))
        self.assertEqual(tuple(attn.shape), (2, 5))
        torch.testing.assert_close(attn.sum(dim=1), torch.ones(2))
        # 掩码位权重必须为零。
        self.assertEqual(float(attn[~valid].detach().abs().sum()), 0.0)


def _cfg(**overrides):
    base = dict(
        dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8,
        text_max_len=6, flow_enabled=False, score_enabled=False,
        psi_enabled=False, pac_enabled=False, curriculum_enabled=False,
        token_spectral_weight=0.0, escape_loss_weight=0.0,
        higher_order_weight=0.0, gram_anchor_weight=0.0,
        sample_contrast_weight=0.1, sample_contrast_key_source="target",
        sample_contrast_shared=True, sample_contrast_head_kind="linear",
        sample_contrast_center=True, sample_contrast_anti_weight=0.1,
        sample_contrast_anti_min_count=2, sample_contrast_queue_size=8,
        sample_contrast_min_queue=2)
    base.update(overrides)
    return build_config("tiny", **base)


class SamplePoolModelTests(unittest.TestCase):
    def test_attn_pool_b1_forward_backward_and_migration(self):
        torch.manual_seed(43)
        model = MultimodalJEPA(_cfg(sample_pool_kind="attn"), 32)
        self.assertIsNotNone(model.sample_pool)
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 2, 3, 4, 0, 0]])
        loss, parts, stats = model(img, txt, pad_id=0, mask_id=10)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(model.sample_pool.query.grad)
        self.assertTrue(torch.isfinite(model.sample_pool.query.grad).all())
        # mean ↔ attn 迁移：旧 ckpt 缺 sample_pool 时允许缺失；反向丢弃。
        mean_model = MultimodalJEPA(_cfg(sample_pool_kind="mean"), 32)
        mean_model.load_state_dict_for_restore(model.state_dict_for_save())
        model.load_state_dict_for_restore(mean_model.state_dict_for_save())

    def test_pool_lr_group_only_for_attn(self):
        from training.train import build_param_groups
        attn = MultimodalJEPA(_cfg(sample_pool_kind="attn"), 32)
        names = [g["name"] for g in build_param_groups(attn, 1e-4)]
        self.assertIn("sample_pool", names)
        mean = MultimodalJEPA(_cfg(sample_pool_kind="mean"), 32)
        names = [g["name"] for g in build_param_groups(mean, 1e-4)]
        self.assertNotIn("sample_pool", names)


if __name__ == "__main__":
    unittest.main()
