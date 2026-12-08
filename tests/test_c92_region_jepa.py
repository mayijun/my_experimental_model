import tempfile
import unittest
from pathlib import Path

import torch

from data_prepare.flickr_entities import (
    bind_region_train_spec, box_patches, build_sample_metadata,
    flip_patch_indices, read_sentences, without_region_metadata,
)
from model.config import build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA
from training.losses import region_target_jepa_loss


def cfg(**overrides):
    values = dict(
        dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
        patch_size=8, text_max_len=8, flow_heads=2, flow_depth=1,
        psi_enabled=False, anchor_frozen=False, flow_enabled=False,
        score_enabled=False, token_spectral_weight=0.0,
        escape_loss_weight=0.0, higher_order_weight=0.0,
        gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
        cross_mask=False, region_jepa_weight=0.1,
    )
    values.update(overrides)
    return build_config("tiny", **values)


class RegionMetadataTests(unittest.TestCase):
    def test_repeated_chain_occurrences_and_phrase_parse(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "x.txt"
            path.write_text("[/EN#7/people A man] and [/EN#8/people a girl] near "
                            "[/EN#7/vehicles their cart] .\n")
            rows = read_sentences(path)
        self.assertEqual([p["first_word_index"] for p in rows[0]["phrases"]], [0, 3, 6])
        self.assertEqual([p["phrase"] for p in rows[0]["phrases"]],
                         ["A man", "a girl", "their cart"])
        self.assertEqual([p["phrase_type"][0] for p in rows[0]["phrases"]],
                         ["people", "people", "vehicles"])

    def test_train_spec_binds_model_grid_and_cli_group_cap(self):
        spec = {"type": "flickr_entities", "patch_grid": 16, "max_groups": 8}
        bound = bind_region_train_spec(spec, vision_patch=16, max_groups=3)
        self.assertEqual(bound["patch_grid"], 16)
        self.assertEqual(bound["max_groups"], 3)
        self.assertEqual(spec["max_groups"], 8)
        with self.assertRaises(ValueError):
            bind_region_train_spec(spec, vision_patch=8, max_groups=8)
        other = {"type": "flickr30k", "patch_grid": 99}
        self.assertIs(bind_region_train_spec(
            other, vision_patch=16, max_groups=3), other)
        eval_specs = without_region_metadata([
            {"type": "flickr_entities", "include_region": True}, other])
        self.assertFalse(eval_specs[0]["include_region"])
        self.assertNotIn("include_region", other)
        self.assertIs(eval_specs[1], other)

    def test_flip_maps_gx_and_box_patch_is_nonempty(self):
        indices = box_patches((0, 0, 8, 8), 16, 16, 16, 8)
        self.assertTrue(indices)
        flipped = flip_patch_indices(indices, 2)
        for index in indices:
            gy, gx = divmod(index, 2)
            self.assertIn(gy * 2 + 1 - gx, flipped)

    def test_metadata_skips_incomplete_span_and_caps_groups(self):
        sentence = "A man in a blue shirt ."
        phrases = [
            {"phrase_id": "1", "phrase": "A man", "first_word_index": 0},
            {"phrase_id": "2", "phrase": "blue shirt", "first_word_index": 3},
            {"phrase_id": "3", "phrase": "missing", "first_word_index": 99},
        ]
        boxes = {"1": [[0, 0, 4, 4]], "2": [[1, 1, 5, 5]],
                 "3": [[2, 2, 6, 6]]}
        offsets = [(0, 1), (2, 3), (4, 6), (7, 11), (12, 17), (0, 0)]
        meta = build_sample_metadata(
            "x", sentence, phrases, boxes, 16, 16, offsets, 8,
            16, 8, False, max_groups=8)
        self.assertEqual(len(meta["groups"]), 2)
        self.assertEqual([g["occurrence_index"] for g in meta["groups"]], [0, 1])
        self.assertEqual(meta["skipped"].get("token_span", 0), 0)
        self.assertEqual(meta["skipped"]["invalid_span"], 1)
        capped = build_sample_metadata(
            "x", sentence, phrases[:2], boxes, 16, 16, offsets, 8,
            16, 8, False, max_groups=1)
        self.assertEqual(len(capped["groups"]), 1)
        self.assertEqual(capped["skipped"]["max_groups"], 1)


class RegionLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(92)
        self.model = MultimodalJEPA(cfg(), 32)
        self.img = torch.randn(1, 3, 16, 16)
        self.txt = torch.tensor([[1, 2, 3, 4, 0, 0, 0, 0]])
        with torch.no_grad():
            self.target, _ = self.model.image_target(self.img)

    def test_group_loss_backward_and_empty_connected_zero(self):
        meta = ({"groups": [{"token_positions": [1, 2],
                             "patch_indices": [0, 1]}]},)
        loss, info = region_target_jepa_loss(
            self.model, self.img, self.txt, self.target, meta, 0, torch.device("cpu"))
        self.assertTrue(info["valid"])
        self.assertEqual(info["groups"], 1)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        reader_grad = self.model.img_from_txt.out.weight.grad
        predictor_grad = self.model.predictor.net[0].weight.grad
        self.assertIsNotNone(reader_grad)
        self.assertIsNotNone(predictor_grad)
        self.assertTrue(torch.isfinite(reader_grad).all())
        self.assertTrue(torch.isfinite(predictor_grad).all())

        self.model.zero_grad(set_to_none=True)
        empty, empty_info = region_target_jepa_loss(
            self.model, self.img, self.txt, self.target,
            ({"groups": []},), 0, torch.device("cpu"))
        self.assertEqual(float(empty), 0.0)
        self.assertFalse(empty_info["valid"])
        empty.backward()

    def test_real_batch_fn_metadata_reaches_train_loop(self):
        from data_prepare.hf_datasets import real_batch_fn
        from training.train import train

        sample = (torch.randn(3, 16, 16), [1, 2, 3, 4, 0, 0, 0, 0],
                  {"image_id": "x", "groups": [{"token_positions": [1, 2],
                                                "patch_indices": [0, 1]}]})
        gen = iter([sample])
        # real_batch_fn loops until StopIteration after consuming the one sample.
        def one_shot():
            yield sample
        fn = real_batch_fn(one_shot(), 1, torch.device("cpu"))
        img, txt = fn()
        self.assertEqual(len(fn.last_regions), 1)
        self.assertEqual(fn.last_regions[0]["image_id"], "x")
        model = self.model

        def batch():
            # Reuse tensors while preserving the side-channel metadata on the
            # same callable passed to train(), not on the inner fn.
            batch.last_regions = (sample[2],)
            return img, txt

        train(model, batch, pad_id=0, mask_id=10, device=torch.device("cpu"),
              steps=1, lr=1e-4, optim="adamw", max_grad_norm=1.0,
              grad_accum=1, diag_every=1, schedule_steps=1)
        self.assertGreater(float(model._last_z_tgt_centroid.abs().sum()), 0.0)

    def test_b1_g4_region_update_and_checkpoint_restore(self):
        import os
        from training.train import save_checkpoint, train

        torch.manual_seed(924)
        c = cfg()
        model = MultimodalJEPA(c, 32)
        before = model.img_from_txt.out.weight.detach().clone()
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 2, 3, 4, 0, 0, 0, 0]])
        meta = ({"groups": [{"token_positions": [1, 2], "patch_indices": [0, 1]}]},)

        def batch():
            batch.last_regions = meta
            return img, txt

        train(model, batch, pad_id=0, mask_id=10, device=torch.device("cpu"),
              steps=1, lr=1e-4, optim="adamw", max_grad_norm=1.0,
              grad_accum=4, diag_every=1, schedule_steps=1)
        self.assertFalse(torch.equal(before, model.img_from_txt.out.weight.detach()))
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "c92.pt")
            save_checkpoint(path, model, c, 32, step=1)
            restored = MultimodalJEPA(c, 32)
            result = restored.load_state_dict_for_restore(
                torch.load(path, map_location="cpu", weights_only=False)["model"])
            self.assertEqual(result.unexpected_keys, [])
            torch.testing.assert_close(restored.img_from_txt.out.weight,
                                       model.img_from_txt.out.weight)

    def test_disabled_returns_zero_and_old_cfg_default(self):
        c = cfg(region_jepa_weight=0.0)
        self.assertEqual(c.region_jepa_weight, 0.0)
        restored = config_from_checkpoint({k: v for k, v in vars(c).items()
                                           if k != "region_jepa_weight"})
        self.assertEqual(restored.region_jepa_weight, 0.0)
        model = MultimodalJEPA(c, 32)
        with torch.no_grad():
            target, _ = model.image_target(self.img)
        loss, info = region_target_jepa_loss(
            model, self.img, self.txt, target,
            ({"groups": [{"token_positions": [1], "patch_indices": [0]}]},),
            0, torch.device("cpu"))
        self.assertEqual(float(loss), 0.0)
        self.assertEqual(info["groups"], 0)


if __name__ == "__main__":
    unittest.main()
