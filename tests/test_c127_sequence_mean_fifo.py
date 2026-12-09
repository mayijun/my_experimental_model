import os
import tempfile
import unittest

import torch

from model.config import build_config, config_from_checkpoint, validate_sequence_mean_memory_config
from model.jepa import MultimodalJEPA
from model.sequence_mean_bank import SequenceMeanFIFO


class SequenceMeanFIFOTests(unittest.TestCase):
    def test_capacity_steps_and_age_eviction(self):
        bank = SequenceMeanFIFO(capacity=3, max_age_steps=2)
        for step in (1, 2, 3, 4):
            bank.commit({"image": [torch.full((1, 4), float(step))], "text": []}, step)
        self.assertEqual(bank.steps["image"], [2, 3, 4])
        self.assertEqual([float(x[0, 0]) for x in bank.rows["image"]], [2.0, 3.0, 4.0])
        fresh = bank.fresh_rows("image", 6)
        self.assertEqual(bank.steps["image"], [4])
        self.assertEqual(len(fresh), 1)
        self.assertEqual(bank.fresh_rows("image", 7), [])

    def test_trailing_history_bounds_total_window(self):
        from model.sequence_mean_bank import trailing_history
        blocks = [torch.full((2, 4), 1.0), torch.full((3, 4), 2.0)]
        kept = trailing_history(blocks, 4)
        self.assertEqual(sum(x.size(0) for x in kept), 4)
        self.assertEqual(kept[0].size(0), 4)
        self.assertEqual(float(kept[0][-1, 0]), 2.0)
        self.assertEqual(float(kept[0][0, 0]), 1.0)  # 4-row tail starts in block 1.
        self.assertEqual(trailing_history(blocks, 0), [])
        self.assertEqual(sum(x.size(0) for x in trailing_history(blocks, 9)), 5)
        cpu_blocks = [torch.full((2, 4), 1.0), torch.full((3, 4), 2.0)]
        self.assertEqual(trailing_history(cpu_blocks, 4, device=torch.device("cpu"))[0].device,
                         torch.device("cpu"))

    def test_b_block_commits_each_row_and_enforces_row_capacity(self):
        bank = SequenceMeanFIFO(capacity=5, max_age_steps=0, row_dim=4)
        bank.commit({"image": [torch.arange(12, dtype=torch.float32).reshape(3, 4)],
                     "text": []}, 7)
        self.assertEqual(len(bank.rows["image"]), 3)
        self.assertEqual(bank.steps["image"], [7, 7, 7])
        bank.commit({"image": [torch.full((4, 4), 9.0)], "text": []}, 8)
        self.assertEqual(len(bank.rows["image"]), 5)
        self.assertEqual(bank.steps["image"], [7, 8, 8, 8, 8])
        self.assertEqual(bank.last_capacity_evicted["image"], 2)
        self.assertEqual(float(bank.rows["image"][0][0, 0]), 8.0)

    def test_nonfinite_rows_are_not_persisted(self):
        bank = SequenceMeanFIFO(capacity=4, row_dim=2)
        values = torch.tensor([[1.0, 2.0], [float("nan"), 0.0], [3.0, 4.0]])
        bank.commit({"image": [values], "text": []}, 5)
        self.assertEqual(len(bank.rows["image"]), 2)
        self.assertEqual(bank.steps["image"], [5, 5])
        self.assertEqual(bank.last_invalid_rows["image"], 1)
        self.assertTrue(all(bool(torch.isfinite(x).all()) for x in bank.rows["image"]))

    def test_eval_fresh_rows_do_not_evict_or_mutate_age(self):
        bank = SequenceMeanFIFO(capacity=4, max_age_steps=2)
        bank.commit({"image": [torch.ones(1, 4)], "text": []}, 1)
        self.assertEqual(len(bank.fresh_rows("image", 9, mutate=False)), 0)
        self.assertEqual(bank.steps["image"], [1])
        self.assertIsNone(bank.last_oldest_age["image"])
        self.assertEqual(len(bank.fresh_rows("image", 9, mutate=True)), 0)
        self.assertEqual(bank.steps["image"], [])
        self.assertEqual(bank.last_oldest_age["image"], None)

    def test_state_roundtrip_and_config_mismatch(self):
        bank = SequenceMeanFIFO(4, 7)
        bank.commit({"image": [torch.arange(8).reshape(2, 4)], "text": []}, 3)
        state = bank.state_dict()
        restored = SequenceMeanFIFO(4, 7)
        restored.load_state_dict(state)
        self.assertEqual(restored.steps, bank.steps)
        torch.testing.assert_close(restored.rows["image"][0], bank.rows["image"][0])
        with self.assertRaises(ValueError):
            SequenceMeanFIFO(5, 7).load_state_dict(state)

    def test_resume_cli_overrides_are_not_dropped(self):
        from types import SimpleNamespace
        from training.train import apply_c111_resume_overrides
        cfg = build_config("tiny")
        args = SimpleNamespace(
            cross_ms_weight=None, cross_ms_max_sources=None,
            cross_ms_other_detach=None, grad_checkpoint=None,
            cross_text_decoder_grad_block=None,
            token_frontend_center_anchor_weight=None,
            token_frontend_center_anchor_img_weight=None,
            image_recon_reduction=None, rgb_normalization=None,
            pooled_mean_pr_weight=0.1,
            pooled_mean_pr_eps=1e-10,
            pooled_mean_pr_memory_capacity=16,
            pooled_mean_pr_memory_max_age=10)
        updated = apply_c111_resume_overrides(cfg, args)
        self.assertEqual(updated.pooled_mean_pr_weight, 0.1)
        self.assertEqual(updated.pooled_mean_pr_eps, 1e-10)
        self.assertEqual(updated.pooled_mean_pr_memory_capacity, 16)
        self.assertEqual(updated.pooled_mean_pr_memory_max_age, 10)

    def test_restore_requires_state_only_if_checkpoint_used_fifo(self):
        from training.train import restore_sequence_mean_memory_from_blob
        bank = SequenceMeanFIFO(4, 0)
        restore_sequence_mean_memory_from_blob(
            bank, {"cfg": {"pooled_mean_pr_memory_capacity": 0}})
        self.assertEqual(bank.rows["image"], [])
        with self.assertRaises(RuntimeError):
            restore_sequence_mean_memory_from_blob(
                bank, {"cfg": {"pooled_mean_pr_memory_capacity": 4}})

    def test_restore_empty_enable_and_capacity_shrink_keep_newest_rows(self):
        from training.train import restore_sequence_mean_memory_from_blob
        disabled = SequenceMeanFIFO(0, 0)
        empty_state = disabled.state_dict()
        enabled = SequenceMeanFIFO(8, 3, row_dim=4)
        restore_sequence_mean_memory_from_blob(
            enabled, {"cfg": {"pooled_mean_pr_memory_capacity": 0},
                      "sequence_mean_memory": empty_state})
        self.assertEqual(enabled.capacity, 8)
        self.assertEqual(enabled.max_age_steps, 3)

        full = SequenceMeanFIFO(6, 2, row_dim=4)
        full.commit({"image": [torch.arange(6, dtype=torch.float32).reshape(6, 1).repeat(1, 4)],
                     "text": []}, 10)
        state = full.state_dict()
        shrunk = SequenceMeanFIFO(3, 2, row_dim=4)
        restore_sequence_mean_memory_from_blob(
            shrunk, {"cfg": {"pooled_mean_pr_memory_capacity": 6},
                     "sequence_mean_memory": state})
        self.assertEqual(shrunk.steps["image"], [10, 10, 10])
        self.assertEqual([float(x[0, 0]) for x in shrunk.rows["image"]], [3.0, 4.0, 5.0])
        with self.assertRaises(ValueError):
            SequenceMeanFIFO(3, 2).load_state_dict(state)
        with self.assertRaises(ValueError):
            SequenceMeanFIFO(6, 9).load_state_dict(state)
        with self.assertRaises(RuntimeError):
            restore_sequence_mean_memory_from_blob(
                SequenceMeanFIFO(6, 2, row_dim=4),
                {"cfg": {"pooled_mean_pr_memory_capacity": 6},
                 "sequence_mean_memory": state}, current_step=9)

    def test_opt_in_validation(self):
        validate_sequence_mean_memory_config(build_config("tiny"))
        cfg = build_config("tiny", pooled_mean_pr_weight=0.1,
                           pooled_mean_pr_memory_capacity=4)
        validate_sequence_mean_memory_config(cfg)
        with self.assertRaises(ValueError):
            validate_sequence_mean_memory_config(cfg, distributed=True)
        with self.assertRaises(ValueError):
            validate_sequence_mean_memory_config(
                build_config("tiny", pooled_mean_pr_memory_capacity=4))
        with self.assertRaises(ValueError):
            validate_sequence_mean_memory_config(
                build_config("tiny", pooled_mean_pr_weight=0.1,
                             pooled_mean_pr_memory_capacity=2))


class SequenceMeanFIFOForwardTests(unittest.TestCase):
    def _model(self, **overrides):
        cfg = build_config(
            "tiny", image_size=16, patch_size=8, text_max_len=8,
            heads=2, dim=8, hidden_dim=8, depth=1, core_depth=1,
            core_attn_layers=1, share_trunk=True, anchor_frozen=False,
            flow_enabled=False, score_enabled=False, psi_enabled=False,
            curriculum_enabled=False, pooled_mean_pr_weight=0.2, **overrides)
        model = MultimodalJEPA(cfg, 32)
        model.train()
        return cfg, model

    def _batch(self):
        return (torch.randn(1, 3, 16, 16),
                torch.tensor([[2, 5, 6, 7, 3, 0, 0, 0]]))

    def test_cross_step_history_only_current_rows_are_connected(self):
        _, model = self._model(pooled_mean_pr_memory_capacity=8)
        img, ids = self._batch()
        _, _, stats = model(img, ids, pad_id=0, mask_id=4, step=1,
                             total_steps=10, diagnostics=True)
        self.assertEqual(stats["pooled_mean_pr_memory_g_image"], 0)
        model.commit_sequence_mean_memory(1)
        model._reset_ac_buffer()
        img, ids = self._batch()
        total, parts, stats = model(img, ids, pad_id=0, mask_id=4, step=2,
                                    total_steps=10, diagnostics=True)
        self.assertEqual(stats["pooled_mean_pr_memory_g_image"], 1)
        self.assertEqual(stats["pooled_mean_pr_step_prefix_g_image"], 0)
        self.assertEqual(stats["pooled_mean_pr_g_image"], 2)
        self.assertEqual(len(model.sequence_mean_memory.rows["image"]), 1)
        # Pending is not committed until after the optimizer update.
        self.assertEqual(len(model._sequence_mean_pending["image"]), 1)
        total.backward()
        model.commit_sequence_mean_memory(2)
        self.assertEqual(len(model.sequence_mean_memory.rows["image"]), 2)
        self.assertEqual(len(model._sequence_mean_pending["image"]), 0)

    def test_capacity_trim_keeps_history_on_current_device_and_eval_is_read_only(self):
        _, model = self._model(pooled_mean_pr_memory_capacity=4)
        img, ids = self._batch()
        # Seed four committed rows, then the next forward has K=1, H=4 and
        # C-K=3: trailing_history must concatenate/truncate to three old rows.
        for step in (1, 2, 3, 4):
            model(img, ids, pad_id=0, mask_id=4, step=step, total_steps=10)
            model.commit_sequence_mean_memory(step)
            model._reset_ac_buffer()
        total, _, stats = model(img, ids, pad_id=0, mask_id=4, step=5,
                                total_steps=10, diagnostics=True)
        self.assertEqual(stats["pooled_mean_pr_g_image"], 4)
        self.assertEqual(stats["pooled_mean_pr_memory_g_image"], 3)
        self.assertEqual(stats["pooled_mean_pr_capacity_overflow_image"], 0)
        total.backward()
        model.commit_sequence_mean_memory(5)
        self.assertEqual(len(model.sequence_mean_memory.rows["image"]), 4)
        self.assertEqual(model.sequence_mean_memory.steps["image"], [2, 3, 4, 5])

        before = model.sequence_mean_memory.state_dict()
        model.eval()
        with torch.no_grad():
            _, _, eval_stats = model(img, ids, pad_id=0, mask_id=4, step=20,
                                     total_steps=10, diagnostics=True)
        self.assertEqual(eval_stats["pooled_mean_pr_memory_g_available_image"], 4)
        self.assertEqual(eval_stats["pooled_mean_pr_memory_g_image"], 3)
        self.assertEqual(model.sequence_mean_memory.steps, before["steps"])
        self.assertEqual(model._sequence_mean_pending["image"], [])
        with torch.no_grad():
            _, _, no_step_stats = model(img, ids, pad_id=0, mask_id=4, step=None,
                                        total_steps=10, diagnostics=True)
        self.assertEqual(no_step_stats["pooled_mean_pr_memory_g_image"], 3)
        self.assertNotIn("pooled_mean_pr_oldest_age_image", no_step_stats)

    def test_b2_current_block_over_capacity_is_kept_and_flagged(self):
        _, model = self._model(pooled_mean_pr_memory_capacity=3)
        img = torch.randn(2, 3, 16, 16)
        ids = torch.tensor([[2, 5, 6, 7, 3, 0, 0, 0],
                            [2, 8, 9, 7, 3, 5, 0, 0]])
        total, _, stats = model(img, ids, pad_id=0, mask_id=4, step=1,
                                total_steps=10, diagnostics=True)
        self.assertEqual(stats["pooled_mean_pr_g_image"], 2)
        self.assertEqual(stats["pooled_mean_pr_capacity_overflow_image"], 0)
        total.backward()
        model.commit_sequence_mean_memory(1)
        self.assertEqual(len(model.sequence_mean_memory.rows["image"]), 2)

        img3 = torch.randn(4, 3, 16, 16)
        ids3 = ids.repeat(2, 1)
        model._reset_ac_buffer()
        total3, _, stats3 = model(img3, ids3, pad_id=0, mask_id=4, step=2,
                                  total_steps=10, diagnostics=True)
        self.assertEqual(stats3["pooled_mean_pr_g_image"], 4)
        self.assertEqual(stats3["pooled_mean_pr_memory_g_image"], 0)
        self.assertEqual(stats3["pooled_mean_pr_capacity_overflow_image"], 1)
        total3.backward()
        model.commit_sequence_mean_memory(2)
        # Commit trims to the newest C rows even though the connected current
        # block could not be split inside the loss.
        self.assertEqual(len(model.sequence_mean_memory.rows["image"]), 3)
        self.assertEqual(model.sequence_mean_memory.steps["image"], [2, 2, 2])

    def test_b1_g1_uses_committed_history_after_warmup(self):
        from training.train import train
        _, model = self._model(pooled_mean_pr_memory_capacity=6)
        samples = iter([(self._batch()[0], self._batch()[1]) for _ in range(3)])
        from tests.test_memory_and_losses import RecordingWriter
        writer = RecordingWriter()
        train(model, lambda: next(samples), pad_id=0, mask_id=4,
              device=torch.device("cpu"), steps=3, lr=1e-4, optim="adamw",
              max_grad_norm=1.0, grad_accum=1, diag_every=1,
              schedule_steps=3, writer=writer)
        self.assertEqual(writer.scalars[("train/pooled_mean_pr_g_image", 1)], 1.0)
        self.assertEqual(writer.scalars[("train/pooled_mean_pr_g_image", 2)], 2.0)
        self.assertEqual(writer.scalars[("train/pooled_mean_pr_g_image", 3)], 3.0)
        self.assertEqual(writer.scalars[("train/pooled_mean_pr_memory_g_image", 3)], 2.0)
        self.assertEqual(len(model.sequence_mean_memory.rows["image"]), 3)

    def test_save_restore_committed_fifo_not_uncommitted_prefix(self):
        from training.train import save_checkpoint
        _, model = self._model(pooled_mean_pr_memory_capacity=6)
        img, ids = self._batch()
        model(img, ids, pad_id=0, mask_id=4, step=1, total_steps=10)
        model.commit_sequence_mean_memory(1)
        model._reset_ac_buffer()
        img, ids = self._batch()
        model(img, ids, pad_id=0, mask_id=4, step=2, total_steps=10)
        self.assertEqual(len(model._sequence_mean_pending["image"]), 1)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "c127.pt")
            save_checkpoint(path, model, model.cfg, 32, step=2)
            blob = torch.load(path, map_location="cpu", weights_only=False)
            restored_cfg = config_from_checkpoint(blob["cfg"])
            self.assertEqual(restored_cfg.pooled_mean_pr_memory_capacity, 6)
            restored = MultimodalJEPA(restored_cfg, 32)
            restored.load_state_dict_for_restore(blob["model"])
            restored.sequence_mean_memory.load_state_dict(blob["sequence_mean_memory"])
            self.assertEqual(restored.sequence_mean_memory.steps["image"], [1])
            self.assertEqual(restored._sequence_mean_pending["image"], [])


if __name__ == "__main__":
    unittest.main()
