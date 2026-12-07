import unittest

import torch

from model.config import build_config
from model.jepa import MultimodalJEPA
from dev.probe_retrieval_target import append_layer_pools, capture_encoder_layers


class ProbeLayerCaptureTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
