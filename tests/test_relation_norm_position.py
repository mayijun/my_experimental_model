import unittest

import torch

from model.config import build_config
from model.encoder import TransformerBlock, build_backbone
from model.representation import CrossModalReader


class RelationNormPositionTests(unittest.TestCase):
    def test_pre_is_exact_legacy_formula_and_post_uses_post_residual_norms(self):
        torch.manual_seed(169)
        pre = TransformerBlock(16, 4, mlp_ratio=2, norm_position="pre").eval()
        post = TransformerBlock(16, 4, mlp_ratio=2, norm_position="post").eval()
        post.load_state_dict(pre.state_dict())
        x = torch.randn(2, 5, 16)
        valid = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
        with torch.no_grad():
            expected = x + pre.attn(pre.norm1(x), valid=valid)
            expected = expected + pre.mlp(pre.norm2(expected))
            actual_pre = pre(x, valid=valid)
            expected_post = post.norm1(x + post.attn(x, valid=valid))
            expected_post = post.norm2(expected_post + post.mlp(expected_post))
            actual_post = post(x, valid=valid)
        torch.testing.assert_close(actual_pre, expected, atol=0.0, rtol=0.0)
        torch.testing.assert_close(actual_post, expected_post, atol=0.0, rtol=0.0)
        self.assertEqual(set(pre.state_dict()), set(post.state_dict()))

    def test_backbone_only_changes_attention_blocks_not_ssm_or_frontend(self):
        pre = build_backbone("hybrid", 16, 4, 3, mlp_ratio=2, attn_layers=1,
                             attn_norm_position="pre")
        post = build_backbone("hybrid", 16, 4, 3, mlp_ratio=2, attn_layers=1,
                              attn_norm_position="post")
        self.assertEqual(pre.blocks[0].norm_position, "pre")
        self.assertEqual(post.blocks[0].norm_position, "post")
        self.assertFalse(hasattr(pre.blocks[1], "norm_position"))
        self.assertFalse(hasattr(post.blocks[1], "norm_position"))

    def test_reader_pre_post_formula_and_empty_source_zero(self):
        torch.manual_seed(170)
        pre = CrossModalReader(16, 4, mlp_ratio=2).eval()
        post = CrossModalReader(16, 4, mlp_ratio=2, norm_position="post").eval()
        post.load_state_dict(pre.state_dict())
        q = torch.randn(2, 4, 16)
        source = torch.randn(2, 6, 16)
        valid = torch.tensor([[1, 1, 0, 1, 0, 1], [0, 0, 0, 0, 0, 0]])
        with torch.no_grad():
            h = pre._attend(q, source, valid)
            expected_pre = q + pre.norm1(h)
            expected_pre = expected_pre + pre.mlp(pre.norm2(expected_pre))
            expected_post = post.norm1(q + h)
            expected_post = post.norm2(expected_post + post.mlp(expected_post))
            # The public path applies the all-invalid source zero branch.
            expected_pre = expected_pre * valid.any(1).view(-1, 1, 1)
            expected_post = expected_post * valid.any(1).view(-1, 1, 1)
            actual_pre = pre(q, source, source_valid=valid)
            actual_post = post(q, source, source_valid=valid)
        torch.testing.assert_close(actual_pre, expected_pre, atol=0.0, rtol=0.0)
        torch.testing.assert_close(actual_post, expected_post, atol=0.0, rtol=0.0)
        self.assertEqual(float(actual_pre[1].abs().sum()), 0.0)
        self.assertEqual(float(actual_post[1].abs().sum()), 0.0)

    def test_full_model_same_initial_state_and_b1_g4_update_restore(self):
        import tempfile
        from model.jepa import MultimodalJEPA

        def cfg(position):
            return build_config(
                "tiny", dim=16, hidden_dim=16, depth=1, heads=4,
                image_size=8, patch_size=8, text_max_len=4,
                flow_heads=2, flow_depth=1, psi_enabled=False,
                anchor_frozen=False, cross_mask=False, flow_enabled=False,
                score_enabled=False, token_spectral_weight=0.0,
                escape_loss_weight=0.0, higher_order_weight=0.0,
                gram_anchor_weight=0.0, curriculum_enabled=False,
                pac_enabled=False, relation_norm_position=position,
                share_trunk=True, core_depth=1, core_attn_layers=1,
            )

        torch.manual_seed(1691)
        pre = MultimodalJEPA(cfg("pre"), 11)
        torch.manual_seed(1691)
        post = MultimodalJEPA(cfg("post"), 11)
        pre_sd, post_sd = pre.state_dict_for_save(), post.state_dict_for_save()
        self.assertEqual(set(pre_sd), set(post_sd))
        for key in pre_sd:
            torch.testing.assert_close(post_sd[key], pre_sd[key], atol=0.0, rtol=0.0)
        self.assertEqual(pre.shared_online.blocks[0].norm_position, "pre")
        self.assertEqual(post.shared_online.blocks[0].norm_position, "post")
        self.assertEqual(post.txt_from_img.norm_position, "post")
        self.assertEqual(post.image_online.frontend.blocks[0].norm_position, "pre")
        self.assertEqual(post.image_decoder.decoder.blocks[0].norm_position, "pre")

        post.train()
        opt = torch.optim.AdamW(
            [p for p in post.parameters() if p.requires_grad], lr=1e-4)
        for micro in range(4):
            img = torch.rand(1, 3, 8, 8)
            ids = torch.tensor([[1, 4, 5, 2]])
            total, parts, _ = post(
                img, ids, pad_id=0, mask_id=10, step=1, total_steps=1,
                diagnostics=False)
            self.assertTrue(torch.isfinite(total))
            (total / 4).backward()
        torch.nn.utils.clip_grad_norm_(post.parameters(), 1.0)
        opt.step()
        state = post.state_dict_for_save()
        with tempfile.NamedTemporaryFile(suffix=".pt") as f:
            torch.save({"model": state, "cfg": cfg("post").__dict__,
                        "vocab_size": 11}, f.name)
            blob = torch.load(f.name, map_location="cpu", weights_only=False)
        restored = MultimodalJEPA(cfg("post"), 11)
        result = restored.load_state_dict_for_restore(blob["model"], strict=True)
        self.assertEqual(result.unexpected_keys, [])

    def test_config_and_resume_guard(self):
        from training.train import apply_relation_norm_resume_guard
        cfg = build_config("tiny", relation_norm_position="post")
        self.assertEqual(cfg.relation_norm_position, "post")
        self.assertEqual(apply_relation_norm_resume_guard(cfg, None), "post")
        self.assertEqual(apply_relation_norm_resume_guard(cfg, "post"), "post")
        with self.assertRaises(ValueError):
            apply_relation_norm_resume_guard(cfg, "pre")
        with self.assertRaises(ValueError):
            build_config("tiny", relation_norm_position="unknown")
        with self.assertRaises(ValueError):
            build_config("tiny", relation_norm_position="post",
                         cross_txt_reader="relation_field")


if __name__ == "__main__":
    unittest.main()
