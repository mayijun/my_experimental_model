import unittest

import torch

from dev.probe_reader_scale_counterfactual import (
    masked_rms,
    scale_to_reference,
    set_core_attention_position,
)


class ReaderScaleTests(unittest.TestCase):
    def test_global_and_target_rms_match_and_preserve_direction(self):
        g = torch.Generator().manual_seed(171)
        y = torch.randn(2, 5, 8, generator=g)
        ref = torch.randn(2, 5, 8, generator=g) * 3.0
        valid = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
        target = torch.tensor([[0, 1, 0, 0, 0], [0, 0, 1, 0, 0]], dtype=torch.bool)
        for mode, mask in (("global_rms", valid), ("target_rms", valid & target)):
            out, factor = scale_to_reference(y, ref, valid, mode, target)
            actual = masked_rms(out, valid, target if mode == "target_rms" else None).sqrt()
            expected = masked_rms(ref, valid, target if mode == "target_rms" else None).sqrt()
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
            # Positive scalar does not change normalized direction per row.
            yn = torch.nn.functional.normalize(y[mask].flatten(1), dim=1)
            on = torch.nn.functional.normalize(out[mask].flatten(1), dim=1)
            torch.testing.assert_close(yn, on, rtol=1e-5, atol=1e-5)

    def test_unit_reference_factor_is_identity(self):
        y = torch.randn(2, 4, 8)
        valid = torch.ones(2, 4, dtype=torch.bool)
        out, factor = scale_to_reference(y, y, valid, "global_rms")
        torch.testing.assert_close(out, y, atol=0, rtol=0)
        torch.testing.assert_close(factor, torch.ones(2), atol=0, rtol=0)

    def test_position_rms_leaves_invalid_slots_unchanged(self):
        y = torch.randn(1, 4, 8)
        ref = y * 4
        valid = torch.tensor([[1, 1, 0, 0]])
        out, factor = scale_to_reference(y, ref, valid, "position_rms")
        torch.testing.assert_close(out[0, :2], y[0, :2] * 4, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(out[0, 2:], y[0, 2:], atol=0, rtol=0)

    def test_set_core_attention_position_only_toggles_attention_blocks(self):
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.norm_position = "pre"

        class Core(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList([Block(), torch.nn.Identity()])

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.shared_online = Core()

        model = Model()
        set_core_attention_position(model, "post")
        self.assertEqual(model.shared_online.blocks[0].norm_position, "post")
        set_core_attention_position(model, "pre")
        self.assertEqual(model.shared_online.blocks[0].norm_position, "pre")


if __name__ == "__main__":
    unittest.main()
