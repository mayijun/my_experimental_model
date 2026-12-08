import tempfile
import unittest
from unittest import mock
from pathlib import Path

import torch

from model.config import build_config
from model.jepa import MultimodalJEPA
from training.losses import text_reconstruction_loss, zero_attention_source_utility_loss


class ZeroAttentionUtilityTests(unittest.TestCase):
    def test_zero_attention_keeps_query_residual_and_detaches_baseline(self):
        torch.manual_seed(7)
        cfg = build_config("tiny", dim=16, hidden_dim=16, heads=4,
                            text_max_len=8, image_size=16, patch_size=8)
        model = MultimodalJEPA(cfg, 32)
        reader, decoder = model.txt_from_img, model.text_decoder
        query = torch.randn(2, 5, 16, requires_grad=True)
        source = torch.randn(2, 7, 16, requires_grad=True)
        ids = torch.tensor([[4, 5, 6, 0, 0], [4, 7, 8, 9, 0]])
        valid = ids != 0
        own_read = reader(query, source, q_valid=valid)
        own_ce = torch.nn.functional.cross_entropy(
            decoder.head(decoder(own_read, return_logits=False, valid=valid))[valid],
            ids[valid])
        # Exact baseline semantics: q + norm1(0), then the same MLP and q mask.
        expected = query.detach() + reader.norm1(torch.zeros_like(query))
        expected = expected + reader.mlp(reader.norm2(expected))
        expected = expected * valid.unsqueeze(-1)
        loss, info = zero_attention_source_utility_loss(
            reader, decoder, query, ids, valid, own_ce, source,
            torch.ones(2, 7, dtype=torch.bool), margin=0.1, pad_id=0,
            query_valid=valid)
        # Recompute the baseline CE directly and compare its scalar via info.
        with torch.no_grad():
            expected_ce, _, _ = text_reconstruction_loss(
                decoder, expected, ids, pad_id=0, source_is_text=False,
                loss_valid=valid)
        self.assertAlmostEqual(info["zero_ce"], float(expected_ce), places=5)
        self.assertTrue(info["valid"])
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(query.grad)
        self.assertIsNotNone(source.grad)
        # The helper returns a positive scalar connected to the own CE graph;
        # backward must populate reader/decoder parameters. The no_grad zero
        # baseline itself cannot contribute a second graph.
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in reader.parameters()))

    def test_decoder_valid_flag_is_shared_with_zero_baseline(self):
        cfg = build_config("tiny", dim=16, hidden_dim=16, heads=4,
                            text_max_len=8, image_size=16, patch_size=8)
        model = MultimodalJEPA(cfg, 32)
        query = torch.randn(2, 5, 16, requires_grad=True)
        source = torch.randn(2, 7, 16)
        ids = torch.tensor([[4, 5, 6, 0, 0], [4, 7, 8, 9, 0]])
        valid = ids != 0
        own = query.sum() * 0.0 + 2.0
        calls = []
        import training.losses as losses
        original = losses.text_reconstruction_loss

        def recording(*args, **kwargs):
            calls.append(kwargs.get("valid"))
            return original(*args, **kwargs)

        with mock.patch.object(losses, "text_reconstruction_loss", side_effect=recording):
            loss, info = zero_attention_source_utility_loss(
                model.txt_from_img, model.text_decoder, query, ids, valid, own,
                source, torch.ones(2, 7, dtype=torch.bool), margin=0.1, pad_id=0,
                query_valid=valid, decoder_valid=True)
        self.assertTrue(info["valid"])
        self.assertEqual(len(calls), 1)
        self.assertTrue(torch.equal(calls[0], valid))
        self.assertTrue(torch.isfinite(loss))

    def test_forward_own_cross_uses_configured_decoder_valid(self):
        import training.losses as losses
        calls = []
        original = losses.text_reconstruction_loss

        def recording(*args, **kwargs):
            if kwargs.get("source_is_text") is False:
                calls.append(kwargs.get("valid"))
            return original(*args, **kwargs)

        for enabled in (False, True):
            cfg = build_config(
                "tiny", dim=16, hidden_dim=16, depth=1, heads=4,
                image_size=16, patch_size=8, text_max_len=8,
                flow_enabled=False, score_enabled=False, psi_enabled=False,
                anchor_frozen=True, cross_mask=False, pac_enabled=False,
                token_spectral_weight=0.0, escape_loss_weight=0.0,
                higher_order_weight=0.0, gram_anchor_weight=0.0,
                token_center_anchor_weight=0.0, curriculum_enabled=False,
                cross_text_decoder_valid=enabled)
            model = MultimodalJEPA(cfg, 32)
            batch = (torch.randn(1, 3, 16, 16),
                     torch.tensor([[4, 5, 6, 7, 0, 0, 0, 0]]))
            calls.clear()
            with mock.patch.object(losses, "text_reconstruction_loss", side_effect=recording):
                loss, _, _ = model(*batch, pad_id=0, mask_id=10, step=1)
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(calls)
            expected = batch[1] != 0
            for valid in calls:
                if enabled:
                    self.assertIsNotNone(valid)
                    self.assertTrue(torch.equal(valid, expected))
                else:
                    self.assertIsNone(valid)

    def test_empty_source_and_empty_target_bypass(self):
        cfg = build_config("tiny", dim=16, hidden_dim=16, heads=4,
                            text_max_len=8, image_size=16, patch_size=8)
        model = MultimodalJEPA(cfg, 32)
        query = torch.randn(1, 4, 16, requires_grad=True)
        source = torch.randn(1, 6, 16)
        ids = torch.tensor([[4, 5, 6, 7]])
        valid = torch.ones_like(ids, dtype=torch.bool)
        empty_source = torch.zeros_like(valid)
        own = query.sum() * 0.0 + 2.0
        loss, info = zero_attention_source_utility_loss(
            model.txt_from_img, model.text_decoder, query, ids, valid, own,
            source, empty_source, margin=0.1, pad_id=99)
        self.assertEqual(loss.item(), 0.0)
        self.assertFalse(info["valid"])
        empty_target = torch.zeros_like(valid)
        loss2, info2 = zero_attention_source_utility_loss(
            model.txt_from_img, model.text_decoder, query, ids, empty_target, own,
            source, torch.ones_like(empty_source), margin=0.1, pad_id=99)
        self.assertEqual(loss2.item(), 0.0)
        self.assertFalse(info2["valid"])

    def test_B1_g1_g4_forward_update_and_restore(self):
        from training.train import save_checkpoint, train
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=8, flow_enabled=False, score_enabled=False,
            psi_enabled=False, anchor_frozen=True, cross_mask=False,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, gram_anchor_weight=0.0,
            token_center_anchor_weight=0.0, pac_enabled=False,
            cross_zero_util_weight=0.05, cross_zero_util_margin=0.1,
            curriculum_enabled=False)
        model = MultimodalJEPA(cfg, 32)
        sample = (torch.randn(1, 3, 16, 16),
                  torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]]))
        decoder_param = next(model.text_decoder.parameters())
        before = decoder_param.detach().clone()
        for accum in (1, 4):
            train(model, lambda: sample, pad_id=0, mask_id=10,
                  device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
                  writer=None, max_grad_norm=1.0, grad_accum=accum,
                  diag_every=10**9, schedule_steps=1)
            self.assertTrue(torch.isfinite(decoder_param).all())
        self.assertFalse(torch.equal(before, decoder_param.detach()))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "c25.pt"
            save_checkpoint(path, model, cfg, 32, step=1,
                            tokenizer_meta={"type": "char"}, save_dtype="fp32")
            blob = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(blob["cfg"]["cross_zero_util_weight"], 0.05)
            self.assertEqual(blob["cfg"]["cross_zero_util_margin"], 0.1)
            restored = MultimodalJEPA(cfg, 32)
            restored.load_state_dict_for_restore(blob["model"])


if __name__ == "__main__":
    unittest.main()
