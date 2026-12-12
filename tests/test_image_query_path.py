import unittest
from contextlib import nullcontext
from types import SimpleNamespace

import torch

from dev.probe_image_query_path import (
    all_mask_query_invariance,
    parameter_group,
    select_main_reader_call,
    shared_branch_summary,
)
from dev.probe_core_gradient_drift import flatten_named


class _MaskImageEncoder(torch.nn.Module):
    def forward(self, image, mask=None):
        if mask is not None and bool(mask.all()):
            z = torch.zeros(1, 2, 3, dtype=image.dtype, device=image.device)
        else:
            z = image.reshape(1, 2, 3)
        return z, torch.ones(1, 2, dtype=torch.bool)


class _MaskModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = SimpleNamespace(n_patches=2)
        self.image_online = _MaskImageEncoder()


class ImageQueryPathTests(unittest.TestCase):
    def test_parameter_groups_cover_actual_stages(self):
        cases = {
            "shared_online.blocks.0.norm.weight": "shared_core",
            "image_online.frontend.blocks.0.x": "image_frontend",
            "image_online.head.weight": "image_head",
            "image_online.mask_token": "image_input",
            "text_online.embedding.weight": "text_frontend",
            "img_from_txt.qkv.weight": "image_reader",
            "txt_from_img.qkv.weight": "text_reader",
            "image_decoder.head.weight": "image_decoder",
            "text_decoder.head.weight": "text_decoder",
            "native_pool_image.weight": "other",
        }
        for name, expected in cases.items():
            self.assertEqual(parameter_group(name), expected, name)

    def test_shared_branch_vjp_sum_matches_total_gradient(self):
        lin = torch.nn.Linear(3, 2, bias=False)
        core_rows = [{"name": "shared_online.weight", "param": lin.weight,
                      "block": "0", "modality": "shared"}]
        params = [lin.weight]
        x = torch.tensor([[1.0, 2.0, 3.0]])
        y = torch.tensor([[-2.0, 0.5, 1.5]])
        q = lin(x)
        source = lin(y)
        loss = (q * torch.tensor([[2.0, -1.0]])).sum()
        loss = loss + (source * torch.tensor([[0.5, 3.0]])).sum()

        total = torch.autograd.grad(loss, params, retain_graph=True)
        gq, gs = torch.autograd.grad(loss, [q, source], retain_graph=True)
        q_grads = torch.autograd.grad(q, params, grad_outputs=gq,
                                      retain_graph=True, allow_unused=True)
        s_grads = torch.autograd.grad(source, params, grad_outputs=gs,
                                      retain_graph=True, allow_unused=True)
        q_vec, _ = flatten_named(core_rows, q_grads)
        s_vec, _ = flatten_named(core_rows, s_grads)
        summary = shared_branch_summary(
            core_rows, params, total, q_vec, s_vec)
        self.assertTrue(summary["vjp_identity_ok"])
        self.assertLess(summary["q_plus_s_vs_total_relative_l2_error"], 1e-6)
        self.assertGreater(summary["query_branch_norm"], 0)
        self.assertGreater(summary["source_branch_norm"], 0)

    def test_main_reader_selected_by_clean_source_not_call_index(self):
        clean_text = torch.tensor([1.0])
        masked_text = torch.tensor([2.0])
        calls = {"img_from_txt": [
            {"q": "q0", "source": masked_text},
            {"q": "q1", "source": clean_text},
        ]}
        selected, info = select_main_reader_call(
            calls, {"text": clean_text}, "image_cross")
        self.assertEqual(selected["index"], 1)
        self.assertEqual(selected["q"], "q1")
        self.assertEqual(info["status"], "ok")
        ambiguous_calls = {"img_from_txt": [
            {"q": "q0", "source": clean_text},
            {"q": "q1", "source": clean_text},
        ]}
        ambiguous, info = select_main_reader_call(
            ambiguous_calls, {"text": clean_text}, "image_cross")
        self.assertIsNone(ambiguous)
        self.assertEqual(info["status"], "main_reader_not_unique_by_clean_source")

    def test_all_mask_invariance_detects_identical_query_and_clean_difference(self):
        model = _MaskModel()
        images = [torch.arange(6, dtype=torch.float32),
                  torch.arange(6, dtype=torch.float32) + 10]
        out = all_mask_query_invariance(
            model, images, autocast_context=lambda: nullcontext())
        self.assertTrue(out["all_mask_queries_identical_within_1e-5"])
        self.assertEqual(len(out["pairwise_all_mask_query"]), 1)
        self.assertGreater(out["samples"][0]["clean_minus_allmask_relative_l2"], 0)


if __name__ == "__main__":
    unittest.main()
