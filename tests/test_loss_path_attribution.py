import math
import unittest

import torch

from dev.probe_loss_path_attribution import (
    coarse_parameter_path,
    component_path_vector,
    cosine,
    path_slices,
    summarize_component,
)


class LossPathAttributionTests(unittest.TestCase):
    def test_qkv_weight_and_bias_offsets(self):
        weight = path_slices("txt_from_img.qkv.weight", (6, 2), 2, False)
        self.assertEqual([(p, s, e) for p, s, e in weight], [
            ("txt_from_img_reader.qkv_q", 0, 4),
            ("txt_from_img_reader.qkv_k", 4, 8),
            ("txt_from_img_reader.qkv_v", 8, 12),
        ])
        bias = path_slices("txt_from_img.qkv.bias", (6,), 2, False)
        self.assertEqual([(p, s, e) for p, s, e in bias], [
            ("txt_from_img_reader.qkv_q", 0, 2),
            ("txt_from_img_reader.qkv_k", 2, 4),
            ("txt_from_img_reader.qkv_v", 4, 6),
        ])

    def test_reader_leaf_paths_and_shared(self):
        self.assertEqual(path_slices("txt_from_img.q_adapter.inp.weight", (4, 2), 2, False),
                         [("txt_from_img_reader.q_adapter", 0, 8)])
        self.assertEqual(path_slices("img_from_txt.out.weight", (2, 2), 2, False),
                         [("img_from_txt_reader.attention_out", 0, 4)])
        self.assertEqual(path_slices("txt_from_img.mlp.0.weight", (4, 2), 2, False),
                         [("txt_from_img_reader.mlp", 0, 8)])
        self.assertEqual(path_slices("image_online.core.blocks.0.weight", (2, 2), 2, True),
                         [("shared_core", 0, 4)])

    def test_component_rest_and_m_cosine_match_explicit_vectors(self):
        torch.manual_seed(109)
        total = torch.randn(7)
        g = torch.randn(7)
        m = torch.randn(7)
        clip = 0.37
        got = summarize_component(g, total, m, clip)
        rest = total - g
        self.assertAlmostEqual(got["grad_norm_raw"], float(g.norm()), places=6)
        self.assertAlmostEqual(got["grad_norm_clipped"], float(g.norm()) * clip, places=6)
        self.assertAlmostEqual(got["cos_to_total_preclip"], cosine(g, total), places=6)
        self.assertAlmostEqual(got["cos_m_to_component"], cosine(m, g), places=6)
        self.assertAlmostEqual(got["rest_norm_raw"], float(rest.norm()), places=5)
        self.assertAlmostEqual(got["cos_component_to_rest"], cosine(g, rest), places=5)
        self.assertAlmostEqual(got["cos_m_to_total_minus_component"],
                               cosine(m, rest), places=5)

    def test_coarse_decoder_head_and_frontend_paths(self):
        self.assertEqual(
            coarse_parameter_path("text_decoder.head.weight", "text_decoder"),
            "text_decoder.output_head")
        self.assertEqual(
            coarse_parameter_path("text_decoder.decoder.blocks.0.weight", "text_decoder"),
            "text_decoder.backbone")
        self.assertEqual(
            coarse_parameter_path("text_decoder.pos_embed", "text_decoder"),
            "text_decoder.position_and_other")
        self.assertEqual(
            coarse_parameter_path("image_decoder.head.weight", "image_decoder"),
            "image_decoder.output_head")
        self.assertEqual(
            coarse_parameter_path("text_online.head.0.weight", "text_head"),
            "text_head")
        self.assertEqual(coarse_parameter_path("predictor.blocks.0.weight",
                                                "other_trainable"), "predictor")
        self.assertEqual(coarse_parameter_path("velocity.head.weight",
                                                "other_trainable"), "flow_velocity")
        self.assertIsNone(coarse_parameter_path("txt_from_img.out.weight",
                                                "txt_from_img_reader"))

    def test_component_concat_keeps_weight_and_bias_separate(self):
        occurrences = [(0, torch.zeros(4)), (1, torch.zeros(2))]
        accum = {
            ("cross", 0, "reader.q"): torch.tensor([1.0, 2.0, 3.0, 4.0]),
            # Parameter 1 (bias) intentionally absent: must become two zeros.
        }
        got = component_path_vector("cross", "reader.q", occurrences, accum)
        torch.testing.assert_close(got, torch.tensor([1.0, 2.0, 3.0, 4.0, 0.0, 0.0]))
        accum[("cross", 1, "reader.q")] = torch.tensor([5.0, 6.0])
        got = component_path_vector("cross", "reader.q", occurrences, accum)
        torch.testing.assert_close(got, torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))

    def test_component_without_m_state_has_no_m_cosine(self):
        g = torch.tensor([3.0, 4.0])
        total = torch.tensor([1.0, 2.0])
        got = summarize_component(g, total, torch.empty(0), 1.0)
        self.assertIsNone(got["cos_m_to_component"])
        self.assertIsNone(got["cos_m_to_total_minus_component"])
        self.assertEqual(got["dot_m_to_component_raw"], 0.0)
        self.assertAlmostEqual(got["cos_to_total_preclip"], cosine(g, total), places=6)

    def test_equal_total_component_has_zero_rest(self):
        g = torch.tensor([3.0, 4.0])
        got = summarize_component(g, g, torch.ones(2), 1.0)
        self.assertEqual(got["rest_norm_raw"], 0.0)
        self.assertIsNone(got["cos_component_to_rest"])
        self.assertIsNone(got["cos_m_to_total_minus_component"])
        self.assertTrue(math.isfinite(got["cos_to_total_preclip"]))


if __name__ == "__main__":
    unittest.main()
