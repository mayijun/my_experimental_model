import tempfile
import unittest
from pathlib import Path

import torch

from model.config import build_config
from model.jepa import MultimodalJEPA
from model.representation import RelationFieldReader


class RelationFieldReaderTests(unittest.TestCase):
    def test_mask_permutation_and_empty_source_contract(self):
        torch.manual_seed(11)
        reader = RelationFieldReader(16, 4, mlp_ratio=2, relation_k=2,
                                     relation_rank=4, relation_lambda=1.0).eval()
        q = torch.randn(2, 5, 16)
        source = torch.randn(2, 7, 16)
        valid = torch.tensor([[1, 1, 0, 1, 0, 0, 1],
                              [0, 1, 1, 1, 0, 1, 0]], dtype=torch.bool)
        q_valid = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)
        out = reader(q, source, q_valid=q_valid, source_valid=valid)
        perm = torch.tensor([3, 0, 6, 1, 4, 2, 5])
        out_perm = reader(q, source[:, perm], q_valid=q_valid,
                          source_valid=valid[:, perm])
        torch.testing.assert_close(out, out_perm, atol=1e-5, rtol=1e-5)
        empty = torch.zeros_like(valid)
        empty_out = reader(q, source, q_valid=q_valid, source_valid=empty)
        expected = q + reader.mlp(reader.norm2(q))
        expected = expected * q_valid.unsqueeze(-1)
        torch.testing.assert_close(empty_out, expected, atol=1e-5, rtol=1e-5)
        self.assertEqual(float(empty_out[~q_valid].abs().sum()), 0.0)

    def test_source_change_and_zero_query_value_path(self):
        torch.manual_seed(12)
        reader = RelationFieldReader(16, 4, mlp_ratio=2, relation_k=2,
                                     relation_rank=4, relation_lambda=1.0)
        q = torch.zeros(1, 3, 16, requires_grad=True)
        source = torch.randn(1, 4, 16, requires_grad=True)
        other = torch.randn_like(source)
        valid = torch.ones(1, 4, dtype=torch.bool)
        own = reader(q, source, source_valid=valid)
        changed = reader(q, other, source_valid=valid)
        self.assertGreater(float((own - changed).abs().mean()), 0.0)
        own.sum().backward()
        self.assertIsNotNone(source.grad)
        self.assertTrue(torch.isfinite(source.grad).all())
        self.assertTrue(any(p.grad is not None for p in reader.v.parameters()))

    def test_lambda_zero_removes_query_product(self):
        torch.manual_seed(13)
        reader = RelationFieldReader(16, 4, mlp_ratio=2, relation_k=2,
                                     relation_rank=4, relation_lambda=0.0).eval()
        q = torch.randn(1, 2, 16)
        q2 = q + torch.randn_like(q)
        source = torch.randn(1, 3, 16)
        valid = torch.ones(1, 3, dtype=torch.bool)
        # q still affects gates, so only inspect the multiplicative value term:
        # with lambda=0, changing c(q) cannot change the message through w.
        for c in reader.c.parameters():
            c.requires_grad_(False)
        m1 = reader._attend(q, source, valid)
        m2 = reader._attend(q2, source, valid)
        self.assertGreater(float((m1 - m2).detach().abs().mean()), 0.0)
        m1.sum().backward()
        self.assertTrue(all(p.grad is None for p in reader.c.parameters()))
        self.assertTrue(all(p.grad is not None for p in reader.v.parameters()))

    def test_synthetic_query_selects_source_and_multi_source_average(self):
        torch.manual_seed(14)
        reader = RelationFieldReader(1, 1, mlp_ratio=1, relation_k=1,
                                     relation_rank=1, relation_lambda=0.0).eval()
        with torch.no_grad():
            for name in ("a", "b", "v", "o"):
                getattr(reader, name)[0].weight.fill_(1.0)
            reader.beta.zero_()
            reader.b[0].weight.zero_()  # equal gates for the aggregation check
            q = torch.ones(1, 1, 1)
            source = torch.tensor([[[2.0], [4.0]]])
            valid = torch.ones(1, 2, dtype=torch.bool)
            # sigmoid(0)=1/2; mean(value)=3, so message=1.5.
            msg = reader._attend(q, source, valid)
            torch.testing.assert_close(msg, torch.tensor([[[1.5]]]))
            # Restore content-dependent gate: q=+1 favors +10, q=-1 favors -10.
            reader.b[0].weight.fill_(1.0)
            source = torch.tensor([[[10.0], [-10.0]]])
            pos = reader._attend(torch.ones(1, 1, 1), source, valid)
            neg = reader._attend(-torch.ones(1, 1, 1), source, valid)
            self.assertGreater(float(pos.sum()), 0.0)
            self.assertLess(float(neg.sum()), 0.0)

    def test_b1_g1_g4_update_save_restore(self):
        from training.train import save_checkpoint, train
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=8, flow_enabled=False, score_enabled=False,
            psi_enabled=False, anchor_frozen=True, cross_mask=False,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, gram_anchor_weight=0.0,
            token_center_anchor_weight=0.0, pac_enabled=False,
            cross_txt_reader="relation_field", relation_field_k=2,
            relation_field_rank=4, relation_field_lambda=1.0,
            curriculum_enabled=False)
        model = MultimodalJEPA(cfg, 32)
        self.assertIsInstance(model.txt_from_img, RelationFieldReader)
        sample = (torch.randn(1, 3, 16, 16),
                  torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]]))
        param = next(model.txt_from_img.parameters())
        before = param.detach().clone()
        for accum in (1, 4):
            train(model, lambda: sample, pad_id=0, mask_id=10,
                  device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
                  writer=None, max_grad_norm=1.0, grad_accum=accum,
                  diag_every=10**9, schedule_steps=1)
            self.assertTrue(torch.isfinite(param).all())
        self.assertFalse(torch.equal(before, param.detach()))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "rf.pt"
            save_checkpoint(path, model, cfg, 32, step=1,
                            tokenizer_meta={"type": "char"}, save_dtype="fp32")
            blob = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(blob["cfg"]["cross_txt_reader"], "relation_field")
            restored = MultimodalJEPA(cfg, 32)
            restored.load_state_dict_for_restore(blob["model"])


if __name__ == "__main__":
    unittest.main()
