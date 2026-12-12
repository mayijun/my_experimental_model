import unittest
from types import SimpleNamespace

import torch

from evaluation.sample_interface import (
    build_hybrid_bank,
    build_teacher_bank,
    cat_sample_features,
    SampleFeatures,
    collect_sample_features,
    encode_content_readouts,
    evaluate_sample_features,
    masked_pool,
    retrieval_metrics,
)
from model.config import build_config
from model.sample_contrast import SampleContrastiveHead, SampleQueue


def _tiny_cfg(**overrides):
    values = dict(
        dim=16, hidden_dim=32, depth=1, heads=4, image_size=16, patch_size=8,
        text_max_len=8, flow_heads=2, flow_depth=1, psi_enabled=False,
        anchor_frozen=True, cross_mask=False, flow_enabled=False,
        score_enabled=False, token_spectral_weight=0.0, escape_loss_weight=0.0,
        higher_order_weight=0.0, gram_anchor_weight=0.0,
        curriculum_enabled=False, pac_enabled=False,
        token_center_anchor_weight=0.0, freeze_frontend_txt=False,
        freeze_frontend_img=False, block_mask=False)
    values.update(overrides)
    return build_config("tiny", **values)


class PoolAndRetrievalTests(unittest.TestCase):
    def test_masked_pool_b1_and_empty_row(self):
        x = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [9.0, 9.0]]])
        valid = torch.tensor([[True, True, False]])
        pooled = masked_pool(x, valid)
        self.assertTrue(torch.allclose(pooled, torch.tensor([[2.0, 3.0]])))
        empty = masked_pool(x, torch.zeros(1, 3, dtype=torch.bool))
        self.assertTrue(torch.equal(empty, torch.zeros(1, 2)))

    def test_retrieval_directions_and_errors(self):
        q = torch.eye(5)
        metrics = retrieval_metrics(q, q)
        self.assertEqual(metrics["i2t_correct"], 5)
        self.assertEqual(metrics["t2i_correct"], 5)
        self.assertEqual(metrics["chance_top1"], 0.2)
        with self.assertRaises(ValueError):
            retrieval_metrics(q, torch.eye(4))
        with self.assertRaises(ValueError):
            retrieval_metrics(q, torch.randn(5, 4))

    def test_hybrid_weight_zero_preserves_bank_ranking(self):
        bank_i = torch.randn(6, 4)
        bank_t = torch.randn(6, 4)
        content_i = torch.randn(6, 8)
        content_t = torch.randn(6, 8)
        hi0, ht0 = build_hybrid_bank(bank_i, bank_t, content_i, content_t, content_weight=0.0)
        hi1, ht1 = build_hybrid_bank(bank_i, bank_t, content_i, content_t, content_weight=0.5)
        self.assertEqual(tuple(hi0.shape), (6, 12))
        self.assertEqual(tuple(hi1.shape), (6, 12))
        m0 = retrieval_metrics(hi0, ht0)
        mb = retrieval_metrics(
            torch.nn.functional.normalize(bank_i, dim=-1),
            torch.nn.functional.normalize(bank_t, dim=-1))
        self.assertEqual(m0["i2t_correct"], mb["i2t_correct"])
        self.assertEqual(m0["t2i_correct"], mb["t2i_correct"])


class TeacherBankTests(unittest.TestCase):
    def test_linear_head_uses_queue_center(self):
        torch.manual_seed(3)
        head = SampleContrastiveHead(8, 6, shared=True, kind="linear")
        q_i, q_t = SampleQueue(8, 8), SampleQueue(8, 8)
        rows_i, rows_t = torch.randn(5, 8), torch.randn(4, 8)
        q_i.enqueue(rows_i)
        q_t.enqueue(rows_t)
        model = SimpleNamespace(
            frozen_bank_head=head,
            frozen_bank_queue_image=q_i,
            frozen_bank_queue_text=q_t)
        ti, tt = torch.randn(3, 8), torch.randn(3, 8)
        bi, bt = build_teacher_bank(model, ti, tt)
        w = head.shared_proj.net.weight.detach()
        mu_i = rows_i @ w.t()
        expected_i = torch.nn.functional.normalize(ti @ w.t() - mu_i.mean(0, keepdim=True), dim=-1)
        self.assertTrue(torch.allclose(bi, expected_i, atol=1e-5))
        self.assertEqual(tuple(bi.shape), (3, 6))
        self.assertIsNone(build_teacher_bank(SimpleNamespace(frozen_bank_head=None), ti, tt))

        mlp = SampleContrastiveHead(8, 6, shared=True, kind="mlp")
        with torch.no_grad():
            mlp.shared_proj.net[0].bias.fill_(0.25)
            mlp.shared_proj.net[2].bias.fill_(-0.5)
        model_mlp = SimpleNamespace(
            frozen_bank_head=mlp,
            frozen_bank_queue_image=q_i,
            frozen_bank_queue_text=q_t)
        bm_i, bm_t = build_teacher_bank(model_mlp, ti, tt)
        expected = mlp.project(ti, "image") - mlp.project(rows_i, "image").mean(0, keepdim=True)
        self.assertTrue(torch.allclose(
            bm_i, torch.nn.functional.normalize(expected, dim=-1), atol=1e-5))
        self.assertTrue(torch.isfinite(bm_t).all())


class TinyEncoderReadoutTests(unittest.TestCase):
    def test_content_readouts_and_unavailable_teacher(self):
        from model.jepa import MultimodalJEPA

        torch.manual_seed(5)
        cfg = _tiny_cfg()
        model = MultimodalJEPA(cfg, 32).eval()
        image = torch.randn(2, 3, 16, 16)
        ids = torch.tensor([[1, 2, 3, 4, 0, 0, 0, 0], [5, 6, 0, 0, 0, 0, 0, 0]])
        before = model.image_online.head.weight.detach().clone()
        features = encode_content_readouts(model, image, ids, pad_id=0)
        self.assertTrue(torch.equal(before, model.image_online.head.weight))
        for split in (features.image, features.text):
            self.assertIn("content_final", split)
            self.assertIn("content_head", split)
            self.assertIn("content_frontend", split)
            self.assertEqual(tuple(split["content_final"].shape), (2, 16))
            self.assertTrue(torch.isfinite(split["content_final"]).all())

        one = collect_sample_features(model, image[:1], ids[:1], pad_id=0)
        self.assertEqual(tuple(one.image["content_final"].shape), (1, 16))
        self.assertEqual(tuple(one.text["content_head"].shape), (1, 16))

        collected = collect_sample_features(model, image, ids, pad_id=0)
        self.assertNotIn("teacher_jl", collected.image)
        self.assertNotIn("teacher_bank", collected.image)
        report = evaluate_sample_features(collected)
        self.assertFalse(report["readouts"]["teacher_jl"]["available"])
        self.assertFalse(report["readouts"]["teacher_bank"]["available"])
        self.assertTrue(report["readouts"]["content_final"]["available"])

    def test_cat_intersection_and_meta(self):
        fa = SampleFeatures(image={"x": torch.zeros(1, 2)}, text={"x": torch.zeros(1, 2)}, meta={"k": 1})
        fb = SampleFeatures(
            image={"x": torch.ones(1, 2), "y": torch.ones(1, 2)},
            text={"x": torch.ones(1, 2), "y": torch.ones(1, 2)}, meta={"k": 2})
        out = cat_sample_features([fa, fb])
        self.assertEqual(set(out.image), {"x"})
        self.assertEqual(tuple(out.image["x"].shape), (2, 2))
        self.assertEqual(out.meta["k"], 1)


if __name__ == "__main__":
    unittest.main()
