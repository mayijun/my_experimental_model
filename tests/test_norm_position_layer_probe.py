import unittest

import torch

from dev.probe_norm_position_layers import set_position, within_sequence_spectrum
from model.representation import CrossModalReader


class NormPositionLayerProbeTests(unittest.TestCase):
    def test_set_position_updates_reader_blocks(self):
        first = CrossModalReader(8, 2)
        second = CrossModalReader(8, 2)
        model = torch.nn.Module()
        model.img_from_txt = first
        model.txt_from_img = second
        model.shared_online = None
        set_position(model, "post")
        self.assertEqual(first.norm_position, "post")
        self.assertEqual(second.norm_position, "post")
        set_position(model, "pre")
        self.assertEqual(first.norm_position, "pre")

    def test_within_sequence_center_removes_sequence_means(self):
        # Two internally constant sequences have different global means.  Their
        # pooled global covariance is nonzero, but within-sequence W is exactly 0.
        chunks = [
            torch.full((3, 4), 1.0),
            torch.full((2, 4), -1.0),
        ]
        within = within_sequence_spectrum(chunks)
        self.assertFalse(within["valid"])
        self.assertLess(within["total_trace"], 1e-12)
        self.assertEqual(within["rows"], 5)
        self.assertEqual(within["sequences"], 2)


if __name__ == "__main__":
    unittest.main()
