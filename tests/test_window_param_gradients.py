import types
import unittest

import torch

from dev.probe_window_param_gradients import (
    gradient_list_metrics,
    parameter_groups,
)


class _Raw(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.image_online = torch.nn.Module()
        self.image_online.head = torch.nn.Linear(2, 2, bias=False)
        self.image_online.patch_embed = torch.nn.Linear(2, 2, bias=False)
        self.text_online = torch.nn.Module()
        self.text_online.head = torch.nn.Linear(2, 2, bias=False)
        self.text_decoder = torch.nn.Linear(2, 2, bias=False)
        self.shared_online = torch.nn.Linear(2, 2, bias=False)


class WindowParamGradientTests(unittest.TestCase):
    def test_metrics_match_flattened_vectors_and_skip_none(self):
        a = [torch.tensor([3.0, 4.0]), None]
        b = [torch.tensor([0.0, 5.0]), None]
        m = gradient_list_metrics(a, b)
        self.assertEqual(m["tensors_with_grad"], 1)
        self.assertAlmostEqual(m["prefix_grad_norm"], 5.0)
        self.assertAlmostEqual(m["final_grad_norm"], 5.0)
        self.assertAlmostEqual(m["cosine"], 0.8)
        self.assertAlmostEqual(m["relative_l2"], math_sqrt(10.0) / 5.0)
        zero = gradient_list_metrics([None], [None])
        self.assertIsNone(zero["cosine"])
        self.assertEqual(zero["prefix_grad_norm"], 0.0)

    def test_shared_and_modality_groups_exclude_decoder(self):
        raw = _Raw()
        groups = parameter_groups(raw, "image")
        names = {g: [n for n, _p in items] for g, items in groups.items()}
        self.assertIn("shared_online.weight", names["shared_core"])
        self.assertIn("image_online.head.weight", names["modality_head"])
        self.assertIn("image_online.patch_embed.weight", names["modality_frontend"])
        self.assertNotIn("text_online.head.weight", names["all_encoder"])
        self.assertFalse(any("text_decoder" in n for n in names["all_encoder"]))


def math_sqrt(x):
    return x ** 0.5


if __name__ == "__main__":
    unittest.main()
