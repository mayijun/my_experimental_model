import unittest

import torch

from dev.probe_fixed_pair_fit import reader_component_mask


class ReaderComponentMaskTests(unittest.TestCase):
    def test_fused_qkv_rows_are_disjoint_and_cover_qk_or_v(self):
        qk_w = reader_component_mask("qkv.weight", (768, 256), 256, "reader_qk")
        vo_w = reader_component_mask("qkv.weight", (768, 256), 256, "reader_vout")
        self.assertEqual(qk_w.sum(), 512 * 256)
        self.assertEqual(vo_w.sum(), 256 * 256)
        self.assertFalse((qk_w & vo_w).any())
        self.assertTrue(qk_w[:512].all() and not qk_w[512:].any())
        self.assertTrue(vo_w[512:].all() and not vo_w[:512].any())
        qk_b = reader_component_mask("qkv.bias", (768,), 256, "reader_qk")
        self.assertEqual(qk_b.sum(), 512)

    def test_out_and_adapter_belong_to_different_groups(self):
        for name in ("out.weight", "out.bias"):
            self.assertTrue(reader_component_mask(
                name, (256, 256) if name.endswith("weight") else (256,),
                256, "reader_vout").all())
            self.assertFalse(reader_component_mask(
                name, (256, 256) if name.endswith("weight") else (256,),
                256, "reader_qk").any())
        self.assertTrue(reader_component_mask(
            "q_adapter.down.weight", (64, 256), 256, "reader_qk").all())
        for name in ("norm1.weight", "mlp.0.weight"):
            self.assertFalse(reader_component_mask(
                name, (256,), 256, "reader_qk").any())
            self.assertFalse(reader_component_mask(
                name, (256,), 256, "reader_vout").any())

    def test_adamw_decay_does_not_change_fused_frozen_rows(self):
        torch.manual_seed(7)
        # Three QKV row blocks of width two: Q/K rows 0..3, V rows 4..5.
        p = torch.nn.Parameter(torch.ones(6, 2))
        mask = reader_component_mask("qkv.weight", (6, 2), 2, "reader_qk")
        initial = p.detach().clone()
        opt = torch.optim.AdamW([p], lr=0.1, weight_decay=0.5)
        p.grad = torch.full_like(p, 0.01) * mask
        opt.step()
        with torch.no_grad():
            p.copy_(torch.where(mask, p, initial))
        torch.testing.assert_close(p.detach()[4:], initial[4:])
        self.assertFalse(torch.equal(p.detach()[:4], initial[:4]))


if __name__ == "__main__":
    unittest.main()
