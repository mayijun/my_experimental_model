import unittest

import torch
from torch import nn

from training.losses import text_reconstruction_loss


class RecordingDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(4, 4))
        self.seen_dtype = None

    def forward(self, z, return_logits=True, valid=None):
        self.seen_dtype = z.dtype
        return z @ self.weight

    def head(self, h):
        return h @ self.weight.t()


class DecoderInputFloatTests(unittest.TestCase):
    def test_default_preserves_dtype_and_opt_in_casts(self):
        ids = torch.tensor([[1, 2, 0, 0]])
        z = torch.randn(1, 4, 4, dtype=torch.bfloat16)
        decoder = RecordingDecoder().bfloat16()
        text_reconstruction_loss(decoder, z, ids, pad_id=0,
                                 loss_valid=torch.tensor([[False, True, False, False]]))
        self.assertEqual(decoder.seen_dtype, torch.bfloat16)

        decoder.float()
        text_reconstruction_loss(decoder, z, ids, pad_id=0,
                                 loss_valid=torch.tensor([[False, True, False, False]]),
                                 decoder_input_float=True)
        self.assertEqual(decoder.seen_dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
