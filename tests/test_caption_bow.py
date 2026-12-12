import tempfile
import unittest

import torch

from model.caption_bow import caption_bag_targets, caption_bow_loss
from model.config import build_config, config_from_checkpoint, validate_cross_modal_config
from model.jepa import MultimodalJEPA


class CaptionBagTargetTests(unittest.TestCase):
    def test_clean_target_excludes_pad_mask_special_and_deduplicates(self):
        txt = torch.tensor([[4, 7, 7, 0, 9], [4, 8, 0, 0, 0]])
        valid = txt != 0
        y, rows = caption_bag_targets(
            txt, valid, vocab_size=12, pad_id=0, mask_id=4, special_ids=[9])
        self.assertTrue(rows.tolist() == [True, True])
        self.assertEqual(y[0, 7].item(), 1.0)
        self.assertEqual(y[0].sum().item(), 1.0)
        self.assertEqual(y[1, 8].item(), 1.0)
        self.assertEqual(y[1].sum().item(), 1.0)

    def test_empty_content_row_is_marked_not_valid(self):
        txt = torch.tensor([[0, 4, 9], [5, 0, 0]])
        y, rows = caption_bag_targets(
            txt, txt != 0, vocab_size=12, pad_id=0, mask_id=4, special_ids=[9])
        self.assertFalse(bool(rows[0]))
        self.assertTrue(bool(rows[1]))
        self.assertEqual(y[0].sum().item(), 0.0)

    def test_out_of_vocab_id_fails_loudly(self):
        with self.assertRaises(ValueError):
            caption_bag_targets(
                torch.tensor([[13]]), torch.ones(1, 1, dtype=torch.bool),
                vocab_size=12, pad_id=0, mask_id=4)


class CaptionBowLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.head = torch.nn.Linear(6, 10)
        self.pi = torch.randn(3, 6, requires_grad=True)
        self.pt = torch.randn(3, 6, requires_grad=True)
        self.target = (torch.rand(3, 10) > 0.8).float()

    def test_bce_finite_backward_and_shared_head(self):
        total, li, lt, info = caption_bow_loss(
            self.head, self.pi, self.pt, self.target,
            torch.tensor([True, True, False]), torch.tensor([True, False, True]))
        self.assertTrue(torch.isfinite(total))
        total.backward()
        self.assertIsNotNone(self.pi.grad)
        self.assertIsNotNone(self.pt.grad)
        self.assertIsNotNone(self.head.weight.grad)
        self.assertEqual(int(info["image_rows"]), 1)
        self.assertEqual(int(info["text_rows"]), 1)
        self.assertEqual(int(info["image_skipped"]), 2)
        self.assertEqual(int(info["text_skipped"]), 2)

    def test_empty_caption_target_skips_image_side_too(self):
        total, li, lt, info = caption_bow_loss(
            self.head, self.pi, self.pt, self.target,
            torch.tensor([True, True, True]),
            torch.tensor([True, False, False]))
        self.assertEqual(int(info["image_rows"]), 1)
        self.assertEqual(int(info["text_rows"]), 1)
        self.assertGreater(float(li.detach()), 0.0)
        self.assertGreater(float(lt.detach()), 0.0)

    def test_empty_rows_return_connected_zero_not_fabricated_target(self):
        total, li, lt, info = caption_bow_loss(
            self.head, self.pi, self.pt, self.target,
            torch.zeros(3, dtype=torch.bool), torch.zeros(3, dtype=torch.bool))
        self.assertEqual(total.item(), 0.0)
        total.backward()
        self.assertIsNotNone(self.pi.grad)
        self.assertTrue(torch.equal(self.pi.grad, torch.zeros_like(self.pi)))

    def test_single_sample_g1_has_nonzero_vocabulary_loss(self):
        total, _, _, _ = caption_bow_loss(
            self.head, self.pi[:1], self.pt[:1], self.target[:1],
            torch.tensor([True]), torch.tensor([True]))
        self.assertGreater(float(total), 0.0)
        self.assertTrue(total.requires_grad)


class CaptionBowModelRestoreTests(unittest.TestCase):
    def _cfg(self, **kw):
        values = dict(
            dim=16, hidden_dim=32, depth=1, heads=4, image_size=16, patch_size=8,
            text_max_len=8, flow_heads=2, flow_depth=1, psi_enabled=False,
            anchor_frozen=True, cross_mask=False, flow_enabled=False,
            score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            token_center_anchor_weight=0.0, freeze_frontend_txt=False,
            freeze_frontend_img=False, block_mask=False)
        values.update(kw)
        return build_config("tiny", **values)

    def test_default_off_and_config_validation(self):
        cfg = self._cfg()
        self.assertEqual(cfg.caption_bow_weight, 0.0)
        self.assertIsNone(MultimodalJEPA(cfg, 32).caption_bow_head)
        restored = config_from_checkpoint(dict(cfg.__dict__))
        self.assertEqual(restored.caption_bow_weight, 0.0)
        with self.assertRaises(ValueError):
            validate_cross_modal_config(
                self._cfg(caption_bow_weight=1.0, caption_bow_vocab_size=0),
                require_content_ids=True)

    def test_head_save_restore_and_old_checkpoint_missing_allowed(self):
        cfg = self._cfg(caption_bow_weight=1.0, caption_bow_vocab_size=32)
        model = MultimodalJEPA(cfg, 32)
        with torch.no_grad():
            model.caption_bow_head.weight.fill_(0.125)
        with tempfile.TemporaryDirectory() as td:
            path = f"{td}/bow.pt"
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__,
                        "step": 1, "vocab_size": 32}, path)
            blob = torch.load(path, map_location="cpu", weights_only=False)
            other = MultimodalJEPA(cfg, 32)
            other.load_state_dict_for_restore(blob["model"])
            self.assertTrue(torch.allclose(
                other.caption_bow_head.weight, model.caption_bow_head.weight))
            old = {k: v for k, v in blob["model"].items()
                   if not k.startswith("caption_bow_head.")}
            fresh = MultimodalJEPA(cfg, 32)
            fresh.load_state_dict_for_restore(old)
    def test_b1_g4_train_step_finite_and_head_updates(self):
        from training.train import train

        cfg = self._cfg(caption_bow_weight=0.05, caption_bow_vocab_size=32)
        model = MultimodalJEPA(cfg, 32)
        before = model.caption_bow_head.weight.detach().clone()
        samples = iter([
            (torch.randn(1, 3, 16, 16), torch.tensor([[4, 5, 6, 7, 0, 0, 0, 0]])),
            (torch.randn(1, 3, 16, 16), torch.tensor([[4, 8, 9, 10, 0, 0, 0, 0]])),
            (torch.randn(1, 3, 16, 16), torch.tensor([[4, 5, 11, 12, 0, 0, 0, 0]])),
            (torch.randn(1, 3, 16, 16), torch.tensor([[4, 6, 13, 14, 0, 0, 0, 0]])),
        ])

        class Writer:
            def __init__(self):
                self.scalars = {}

            def add_scalar(self, key, value, step):
                self.scalars[key, step] = value

            def flush(self):
                pass

        writer = Writer()
        train(model, lambda: next(samples), pad_id=0, mask_id=31,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              writer=writer, max_grad_norm=1.0, grad_accum=4,
              diag_every=1, schedule_steps=1)
        self.assertTrue(torch.isfinite(torch.tensor(writer.scalars["train/loss", 1])))
        self.assertGreater(writer.scalars["train/caption_bow", 1], 0.0)
        self.assertFalse(torch.equal(before, model.caption_bow_head.weight))


if __name__ == "__main__":
    unittest.main()
