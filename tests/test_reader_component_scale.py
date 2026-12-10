import unittest

import torch

from dev.probe_reader_component_scale import ComponentScale, rms
from model.representation import CrossModalReader


class ComponentScaleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(179)
        self.reader = CrossModalReader(16, 4, mlp_ratio=2).eval()
        self.q = torch.randn(2, 4, 16)
        self.source = torch.randn(2, 6, 16)
        self.qv = torch.ones(2, 4, dtype=torch.bool)
        self.sv = torch.ones(2, 6, dtype=torch.bool)

    def test_unit_factors_exactly_reproduce_native_forward(self):
        for pos in ("pre", "post"):
            self.reader.norm_position = pos
            with torch.no_grad():
                expected = self.reader(self.q, self.source, q_valid=self.qv,
                                       source_valid=self.sv)
                with ComponentScale(self.reader):
                    actual = self.reader(self.q, self.source, q_valid=self.qv,
                                         source_valid=self.sv)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_q_scale_does_not_change_attention_qkv_input(self):
        captured = {}
        original = self.reader._attend

        def attend(q, source, source_valid):
            captured["q"] = q.detach().clone()
            return original(q, source, source_valid)

        self.reader._attend = attend
        alpha = torch.zeros(2)
        with torch.no_grad(), ComponentScale(self.reader, alpha=alpha):
            self.reader(self.q, self.source, q_valid=self.qv, source_valid=self.sv)
        torch.testing.assert_close(captured["q"], self.q, atol=0, rtol=0)

    def test_zero_source_and_zero_q_are_distinct(self):
        self.reader.norm_position = "pre"
        zero = torch.zeros(2)
        with torch.no_grad():
            with ComponentScale(self.reader, alpha=zero):
                q0 = self.reader(self.q, self.source, q_valid=self.qv,
                                 source_valid=self.sv)
            with ComponentScale(self.reader, beta=zero):
                h0 = self.reader(self.q, self.source, q_valid=self.qv,
                                 source_valid=self.sv)
        self.assertGreater(float(q0.abs().sum()), 0)
        self.assertGreater(float(h0.abs().sum()), 0)
        # q=0 still has source+MLP; h=0 still has q+MLP. They must not be
        # silently converted into the same all-zero output.
        self.assertGreater(float((q0 - h0).abs().sum()), 0)

    def test_rms_mask_excludes_pad(self):
        x = torch.ones(2, 3, 4)
        valid = torch.tensor([[1, 0, 0], [1, 1, 0]])
        value = rms(x, valid)
        torch.testing.assert_close(value, torch.ones(2))


if __name__ == "__main__":
    unittest.main()
