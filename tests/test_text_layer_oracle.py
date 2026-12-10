import unittest

import torch

from dev.probe_text_layer_oracle import (
    make_control_positions,
    mask_phrase_ids,
    restore_at_positions,
)


class TextLayerOracleProtocolTests(unittest.TestCase):
    def test_mask_only_requested_positions_and_reject_pad(self):
        ids = torch.tensor([[10, 11, 12, 0, 0]])
        masked = mask_phrase_ids(ids, [1, 2], 99, pad_id=0)
        self.assertEqual(masked[0].tolist(), [10, 99, 99, 0, 0])
        self.assertEqual(ids[0].tolist(), [10, 11, 12, 0, 0])
        with self.assertRaises(ValueError):
            mask_phrase_ids(ids, [2, 3], 99, pad_id=0)
        with self.assertRaises(ValueError):
            mask_phrase_ids(ids, [1, 1], 99)

    def test_restore_is_out_of_place_and_only_selected_rows(self):
        hidden = torch.zeros(1, 4, 3)
        clean = torch.arange(12, dtype=torch.float32).reshape(1, 4, 3)
        out = restore_at_positions(hidden, clean, [1, 3])
        self.assertTrue(torch.equal(out[:, 1], clean[:, 1]))
        self.assertTrue(torch.equal(out[:, 3], clean[:, 3]))
        self.assertEqual(float(out[:, 0].abs().sum()), 0.0)
        self.assertEqual(float(out[:, 2].abs().sum()), 0.0)
        self.assertEqual(float(hidden.abs().sum()), 0.0)

    def test_control_excludes_targets_and_has_same_count(self):
        gen = torch.Generator().manual_seed(7)
        positions = [1, 3]
        control = make_control_positions(positions, 6, gen)
        self.assertEqual(len(control), 2)
        self.assertFalse(set(control) & set(positions))
        self.assertTrue(all(0 <= x < 6 for x in control))
        self.assertIsNone(make_control_positions([0, 1, 2], 5, gen))


if __name__ == "__main__":
    unittest.main()
