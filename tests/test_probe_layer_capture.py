import math
import tempfile
import unittest
from pathlib import Path

import torch

from model.config import build_config
from model.jepa import MultimodalJEPA
from dev.probe_retrieval_target import append_layer_pools, capture_encoder_layers
from dev.probe_crossmodal_ridge import fit_ridge, retrieval_metrics
from dev.probe_crossmodal_candidates import permute_image_patches, select_source_bank
from dev.probe_fixed_pair_fit import summarize_ce_matrix, training_source_index
from dev.common.reader import scale_reader_query_residual
from model.representation import CrossModalReader
from dev.probe_region_phrase import (
    box_patch_indices, phrase_token_indices, rank_phrase,
    read_sentences_official,
)
from dev.probe_region_cross_intervention import choose_box_groups, mask_ids
from dev.analyze_region_matched_pairs import (
    cem_design, nearest_neighbor_design, phrase_covariates,
    same_image_design, weighted_mean,
)


class ProbeLayerCaptureTests(unittest.TestCase):
    def test_fixed_pair_ce_summary_uses_lower_is_better_and_tie_contract(self):
        ce = torch.tensor([
            [1.0, 2.0, 3.0],
            [0.5, 2.0, 1.0],
            [4.0, 0.0, 3.0],
        ])
        out = summarize_ce_matrix(ce)
        self.assertEqual(out["n"], 3)
        self.assertAlmostEqual(out["own_ce"], 2.0)
        self.assertAlmostEqual(out["other_ce"], (2.5 + 0.75 + 2.0) / 3.0)
        # row0 rank0; row1 both other sources lower (rank2); row2 one lower.
        self.assertEqual(out["top1"], 1)
        self.assertEqual(out["mean_rank_zero_best"], 1.0)
        self.assertEqual([r["rank_zero_best"] for r in out["records"]], [0, 2, 1])
        self.assertTrue(all(len(r["ces"]) == 3 for r in out["records"]))
        with self.assertRaises(ValueError):
            summarize_ce_matrix(torch.zeros(1, 1))

    def test_fixed_pair_training_source_rotation_is_explicit_and_not_query_swap(self):
        self.assertEqual([training_source_index(i, 4) for i in range(4)], [0, 1, 2, 3])
        self.assertEqual(
            [training_source_index(i, 4, "rotated_other", 1) for i in range(4)],
            [1, 2, 3, 0])
        self.assertEqual(
            [training_source_index(i, 4, "rotated_other", 3) for i in range(4)],
            [3, 0, 1, 2])
        with self.assertRaises(ValueError):
            training_source_index(0, 1, "rotated_other")
        with self.assertRaises(ValueError):
            training_source_index(0, 4, "rotated_other", 0)
        with self.assertRaises(ValueError):
            training_source_index(0, 4, "rotated_other", 4)

    def test_shared_trunk_captures_each_modality_separately_and_removes_hooks(self):
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, image_size=16, patch_size=8,
            text_max_len=8, heads=4, depth=1, core_depth=1, core_attn_layers=1,
            share_trunk=True, anchor_frozen=False, flow_enabled=False,
            score_enabled=False, psi_enabled=False,
        )
        model = MultimodalJEPA(cfg, 32).eval()
        img = torch.randn(1, 3, 16, 16)
        ids = torch.tensor([[1, 2, 3, 4, 0, 0, 0, 0]])
        pools = {}
        with torch.no_grad():
            with capture_encoder_layers(model.image_online) as image_store:
                zi, vi = model.image_online(img)
            append_layer_pools(pools, "image", image_store, vi)
            with capture_encoder_layers(model.text_online) as text_store:
                zt, vt = model.text_online(ids, pad_id=0)
            append_layer_pools(pools, "text", text_store, vt)
            # Final shared-core output must equal the separately captured z
            # for each modality, proving hooks were not cross-filed.
            image_z = image_store["z"]
            text_z = text_store["z"]
            torch.testing.assert_close(image_z, zi)
            torch.testing.assert_close(text_z, zt)
            self.assertFalse(torch.equal(image_z, text_z))
        self.assertIn("image:z", pools)
        self.assertIn("text:z", pools)
        self.assertEqual(pools["image:z"][0].shape, (16,))
        self.assertEqual(pools["text:z"][0].shape, (16,))
        # All temporary hooks are removed; no stale closures remain on blocks.
        for enc in (model.image_online, model.text_online):
            self.assertEqual(len(enc.core._forward_hooks), 0)
            self.assertEqual(len(enc.core.norm._forward_hooks), 0)


    def test_spatial_patch_permutation_preserves_patch_bag_and_is_seeded(self):
        # 4x4 image, grid=2 -> four 2x2 RGB patches with distinct constant values.
        image = torch.zeros(3, 4, 4)
        for gy in range(2):
            for gx in range(2):
                image[:, gy * 2:(gy + 1) * 2, gx * 2:(gx + 1) * 2] = (
                    gy * 2 + gx + 1)
        a = permute_image_patches(image, 9100, grid=2)
        b = permute_image_patches(image, 9100, grid=2)
        c = permute_image_patches(image, 9101, grid=2)
        torch.testing.assert_close(a, b)
        self.assertEqual(set(a.unique().tolist()), {1.0, 2.0, 3.0, 4.0})
        # Each output 2x2 patch remains one original constant patch; no pixels
        # are mixed inside a patch, and the multiset of patches is unchanged.
        patches = []
        for gy in range(2):
            for gx in range(2):
                patch = a[:, gy * 2:(gy + 1) * 2, gx * 2:(gx + 1) * 2]
                self.assertEqual(patch.unique().numel(), 1)
                patches.append(float(patch[0, 0, 0]))
        self.assertEqual(sorted(patches), [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(c.shape, image.shape)
        with self.assertRaises(ValueError):
            permute_image_patches(torch.zeros(3, 6, 6), 1, grid=4)

    def test_source_batch_slicing_and_own_replacement(self):
        # Exercise the actual helper used by the probe, not a test-side copy.
        source = [(f"clean-{j}", True) for j in range(32)]
        permuted = [(f"perm-{j}", True) for j in range(32)]
        for condition in ("none", "all", "own"):
            for i in ((0, 3, 8, 15, 31) if condition == "own" else (0,)):
                for start in range(0, 32, 8):
                    stop = start + 8
                    bank = select_source_bank(i, start, stop, source, permuted, condition)
                    self.assertEqual(len(bank), stop - start)
                    expected = []
                    for j in range(start, stop):
                        if condition == "all" or (condition == "own" and j == i):
                            expected.append(f"perm-{j}")
                        else:
                            expected.append(f"clean-{j}")
                    self.assertEqual([item[0] for item in bank], expected)

    def test_query_residual_scale_preserves_attention_and_scales_only_q_skip(self):
        torch.manual_seed(71)
        reader = CrossModalReader(16, 4, mlp_ratio=2).eval()
        q = torch.randn(2, 5, 16)
        source = torch.randn(2, 7, 16)
        q_valid = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]])
        source_valid = torch.tensor([[1, 1, 1, 0, 1, 0, 1],
                                     [0, 1, 1, 1, 0, 1, 0]])
        captured = []
        original_attend = reader._attend

        def recording_attend(*args, **kwargs):
            h = original_attend(*args, **kwargs)
            captured.append(h.detach().clone())
            return h

        reader._attend = recording_attend
        with torch.no_grad():
            expected = reader(q, source, q_valid=q_valid, source_valid=source_valid)
            with scale_reader_query_residual(reader, 1.0):
                actual_one = reader(q, source, q_valid=q_valid, source_valid=source_valid)
            torch.testing.assert_close(actual_one, expected, atol=0.0, rtol=0.0)
            self.assertEqual(len(captured), 2)

            # Directly evaluate the post-attention formula at g=0.  The MLP,
            # attention output and masks remain the same; only the q skip is 0.
            h = original_attend(q, source, source_valid)
            x0 = reader.norm1(h)
            expected_zero = x0 + reader.mlp(reader.norm2(x0))
            has_source = source_valid.any(dim=1).view(-1, 1, 1)
            expected_zero = expected_zero * has_source.to(expected_zero.dtype)
            expected_zero = expected_zero * q_valid.unsqueeze(-1)
            with scale_reader_query_residual(reader, 0.0):
                actual_zero = reader(q, source, q_valid=q_valid, source_valid=source_valid)
            torch.testing.assert_close(actual_zero, expected_zero, atol=1e-5, rtol=1e-5)
            # Two reader calls with identical q/source produce the same h;
            # compare the final recorded attention from baseline and g=0.
            torch.testing.assert_close(captured[-1], captured[0], atol=0.0, rtol=0.0)
            self.assertGreater(float((expected_zero - expected).abs().mean()), 1e-5)
            self.assertEqual(len(reader.norm1._forward_hooks), 0)

    def test_query_residual_scale_supports_q_adapter_and_rejects_nonfinite(self):
        torch.manual_seed(72)
        reader = CrossModalReader(16, 4, mlp_ratio=2, q_adapter="gelu").eval()
        q = torch.randn(1, 4, 16)
        source = torch.randn(1, 5, 16)
        with torch.no_grad():
            with scale_reader_query_residual(reader, 0.0):
                actual = reader(q, source)
            self.assertTrue(torch.isfinite(actual).all())
            self.assertEqual(len(reader.norm1._forward_hooks), 0)
            self.assertEqual(len(reader.q_adapter._forward_hooks), 0)
        with self.assertRaises(ValueError):
            with scale_reader_query_residual(reader, float("nan")):
                pass

    def test_crossmodal_kernel_ridge_matches_primal_and_retrieval_rank(self):
        g = torch.Generator().manual_seed(0)
        x = torch.randn(8, 5, generator=g)
        y = torch.randn(8, 7, generator=g)
        lam = 0.7
        model = fit_ridge(x, y, lam)
        xc = (x.double() - x.double().mean(0))
        yc = (y.double() - y.double().mean(0))
        w = torch.linalg.solve(
            xc.t() @ xc + lam * torch.eye(5, dtype=torch.float64), xc.t() @ yc)
        expected = (xc @ w + y.double().mean(0)).float()
        torch.testing.assert_close(model.predict(x), expected, atol=1e-5, rtol=1e-5)
        metrics = retrieval_metrics(torch.eye(4), torch.eye(4))
        self.assertEqual(metrics["i2t_top1"], 1.0)
        self.assertEqual(metrics["mean_rank"], 1.0)
        perm = torch.tensor([1, 0, 3, 2])
        swapped = torch.eye(4)[perm]
        metrics = retrieval_metrics(torch.eye(4), swapped)
        self.assertEqual(metrics["i2t_top1"], 0.0)
        self.assertEqual(metrics["mean_rank"], 2.0)


    def test_region_phrase_annotation_span_box_and_multipositive_rank(self):
        text = (
            "[/EN#12/people A man] in a [/EN#13/clothing blue hat] .\n".replace("/people ", "/people ").replace("/clothing ", "/clothing ")
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "1.txt"
            path.write_text(text)
            sent = read_sentences_official(path)[0]
        self.assertEqual(sent["sentence"], "A man in a blue hat .")
        self.assertEqual(sent["phrases"][0]["first_word_index"], 0)
        self.assertEqual(sent["phrases"][1]["first_word_index"], 4)
        self.assertEqual(sent["phrases"][1]["phrase_id"], "13")

        sentence = "A man in a blue hat ."
        offsets = [(0, 1), (1, 4), (4, 7), (7, 8), (8, 12), (12, 15), (0, 0)]
        positions = phrase_token_indices(sentence, 3, "blue hat", offsets, 7)
        self.assertEqual(positions, [4, 5])
        self.assertIsNone(phrase_token_indices(sentence, 5, "hat .", offsets, 5))

        # 64x32 original -> 256x256: the box maps to [0,128]x[0,128],
        # whose patch centers cover the upper-left 8x8 grid.
        indices = box_patch_indices((0, 0, 32, 16), 64, 32, 256, 16)
        self.assertEqual(indices, [gy * 16 + gx for gy in range(8) for gx in range(8)])
        self.assertEqual(box_patch_indices((0, 0, 1, 1), 64, 32, 256, 16), [0])
        self.assertEqual(box_patch_indices((5, 5, 1, 1), 64, 32, 256, 16), [])

        candidates = [torch.tensor(v, dtype=torch.float) for v in
                      ([1.0, 0.0], [0.0, 1.0], [-1.0, 0.0])]
        # Best positive is rank 2 (the other positive), even if the first
        # annotated positive is ranked last.
        rank = rank_phrase(torch.tensor([0.0, 1.0]), candidates, [0, 1])
        self.assertEqual(rank["best_rank"], 1)
        self.assertEqual(rank["top1_any"], 1.0)
        rank = rank_phrase(torch.tensor([-1.0, 0.0]), candidates, [0, 1])
        self.assertEqual(rank["best_rank"], 2)
        self.assertEqual(rank["top5_any"], 1.0)


    def test_repeated_chain_occurrences_keep_their_own_first_word_and_type(self):
        text = ("[/EN#597/people A man] and [/EN#596/people a little girl] "
                "near [/EN#597/vehicles their cart] .\n")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "597.txt"
            path.write_text(text)
            phrases = read_sentences_official(path)[0]["phrases"]
        self.assertEqual([p["first_word_index"] for p in phrases], [0, 3, 7])
        self.assertEqual([p["phrase_type"][0] for p in phrases],
                         ["people", "people", "vehicles"])
        self.assertEqual([p["phrase_id"] for p in phrases], ["597", "596", "597"])
        # A chain-keyed dict would retain only the final first/type for 597.
        by_chain = {p["phrase_id"]: p for p in phrases}
        self.assertEqual(by_chain["597"]["first_word_index"], 7)

    def test_c61_disjoint_cross_pair_and_text_mask(self):
        boxes = [
            {"chain_id": "A", "indices": [0, 1]},
            {"chain_id": "A", "indices": [2]},
            {"chain_id": "B", "indices": [10, 11]},
            {"chain_id": "C", "indices": [0, 5]},
        ]
        phrases = [
            {"chain_id": "A", "phrase_id": "A", "positions": [2, 3]},
            {"chain_id": "B", "phrase_id": "B", "positions": [7, 8]},
            {"chain_id": "C", "phrase_id": "C", "positions": [12]},
        ]
        a, b = choose_box_groups(boxes, phrases)
        self.assertEqual((a["phrase"]["phrase_id"], b["phrase"]["phrase_id"]), ("A", "B"))
        self.assertEqual(a["box_indices"], [0, 1])
        # C overlaps A at patch 0, so A/C must not form a cross pair.
        self.assertIsNone(choose_box_groups(boxes, phrases[:1] + phrases[2:]))
        ids = torch.tensor([[2, 9, 10, 1, 0]])
        masked = mask_ids(ids, [1, 2], 4, "cpu")
        self.assertEqual(masked.tolist(), [[2, 4, 4, 1, 0]])
        self.assertEqual(ids.tolist(), [[2, 9, 10, 1, 0]])

    @staticmethod
    def _cov_row(image_id, role, **overrides):
        row = {
            "image_id": image_id, "role": role, "type": "people",
            "type_broad": "people", "words": 2, "first": 0,
            "area": 12000.0, "log_area": math.log1p(12000.0),
            "words_bin": 1, "first_bin": 0, "area_bin": 1,
            "initial": 1.0,
            "other_type": "other", "other_type_broad": "nonpeople",
            "other_words": 2, "other_first": 8,
            "other_log_area": math.log1p(8000.0), "other_area": 8000.0,
            "other_words_bin": 1, "other_first_bin": 2,
            "other_area_bin": 0, "other_initial": 0.0,
            "text_cos": 0.01 if role == "A" else 0.02,
        }
        row.update(overrides)
        return row

    def test_c63_covariates_use_selected_box_mean_and_bins(self):
        record = {
            "phrase_type": "people", "phrase_words": 1,
            "first_word_index": 4, "box_areas": [9000, 41000],
        }
        cov = phrase_covariates(record)
        self.assertEqual(cov["area"], 25000.0)
        self.assertEqual(cov["words_bin"], 0)
        self.assertEqual(cov["first_bin"], 2)
        self.assertEqual(cov["area_bin"], 1)
        self.assertEqual(cov["initial"], 0.0)
        with self.assertRaises(ValueError):
            phrase_covariates({**record, "box_areas": []})

    def test_c63_same_image_and_cem_do_not_cross_match_incompatible_strata(self):
        a = self._cov_row("i1", "A")
        b = self._cov_row("i1", "B", first=6, first_bin=2, initial=0.0)
        a2 = self._cov_row("i2", "A")
        b2 = self._cov_row("i2", "B")  # same initial stratum as A2
        rows = [a, b, a2, b2]
        same = same_image_design(rows, "bins")
        self.assertEqual(same["image_ids"], ["i2"])
        self.assertEqual(len(same["rows"]), 2)
        cem = cem_design(rows, "exact")
        # A and A2 share a stratum, while only B2 matches them; min(2 A, 1 B)
        # gives each A weight 1/2, preserving their equal mean.
        self.assertEqual(
            cem["strata"]["('people', 1, 0, 1)"]["weight_per_role"], 1)
        self.assertEqual(weighted_mean(cem["rows"], "text_cos", "A"), 0.01)
        self.assertEqual(weighted_mean(cem["rows"], "text_cos", "B"), 0.02)

    def test_c63_nn_disjoint_cross_image_and_caliper(self):
        a1 = self._cov_row("i1", "A", words=2, words_bin=1)
        b1 = self._cov_row("i1", "B", words=2, words_bin=1)
        a2 = self._cov_row("i2", "A", words=2, words_bin=1)
        b2 = self._cov_row("i3", "B", words=2, words_bin=1)
        far_b = self._cov_row(
            "i4", "B", words=6, words_bin=2, first=20, first_bin=2,
            area=200000.0, log_area=math.log1p(200000.0), area_bin=2)
        design = nearest_neighbor_design(
            [a1, b1, a2, b2, far_b], type_mode="exact", caliper=0.001,
            scales={"words": 1.0, "first": 1.0, "log_area": 1.0})
        # Same-image a1/b1 is excluded, but both A rows can match the two
        # distinct B rows b1 (cross-image with a2) and b2, without reuse.
        self.assertEqual(len(design["matched_pairs"]), 2)
        for link in design["matched_pairs"]:
            self.assertNotEqual(link["image_id_A"], link["image_id_B"])
        self.assertEqual(len(design["rows"]), 4)


if __name__ == "__main__":
    unittest.main()
