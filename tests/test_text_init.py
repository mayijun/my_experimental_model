import tempfile
import unittest
from pathlib import Path

import torch

from model.config import build_config
from model.encoder import TextEncoder
from model.text_init import initialize_text_from_llada, sync_initialized_text_copies


class TextEmbeddingInitTests(unittest.TestCase):
    def _artifact(self, path, v=7, q=8, f=2):
        torch.manual_seed(0)
        base = torch.randn(v, q, dtype=torch.float64)
        u, s, r = torch.linalg.svd(base, full_matrices=False)
        rank = min(f, q)
        # eigenvalues are squared singular values; initialization takes sqrt then sqrt.
        torch.save({
            "left_vectors": u[:, :rank].float(),
            "right_vectors": r[:rank].t().float(),
            "eigenvalues": (s[:rank] ** 2).float(),
        }, path)
        return base, u[:, :rank], s[:rank], r[:rank]

    def test_factored_product_matches_projected_svd(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "pca.pt"
            base, u, s, r = self._artifact(path)
            cfg = build_config("tiny", hidden_dim=8, embed_factor=2,
                               text_embedding_init="llada_pca",
                               text_embedding_init_path=str(path),
                               text_embedding_projection="prefix")
            enc = TextEncoder(11, 5, 8, heads=2, depth=1, hidden_dim=8,
                              embed_factor=2, frontend_depth=1, core_depth=0)
            info = initialize_text_from_llada(enc, cfg, 11)
            self.assertTrue(info["enabled"])
            a = enc.embedding.weight.detach().float()
            b = enc.embed_proj.weight.detach().float()
            product = a @ b.t()
            expected = ((u * s.unsqueeze(0)) @ r).float()
            torch.testing.assert_close(product[:7], expected, atol=2e-5, rtol=2e-4)
            self.assertEqual(tuple(a.shape), (11, 2))
            self.assertEqual(tuple(b.shape), (8, 2))

    def test_random_is_noop_and_copies_sync(self):
        cfg = build_config("tiny", hidden_dim=8, embed_factor=2)
        enc = TextEncoder(11, 5, 8, heads=2, depth=1, hidden_dim=8,
                          embed_factor=2, frontend_depth=1, core_depth=0)
        before = enc.embedding.weight.detach().clone()
        self.assertFalse(initialize_text_from_llada(enc, cfg, 11)["enabled"])
        self.assertTrue(torch.equal(before, enc.embedding.weight))

        class Raw:
            pass

        raw = Raw()
        raw.text_online = enc
        raw.text_target = TextEncoder(11, 5, 8, heads=2, depth=1, hidden_dim=8,
                                      embed_factor=2, frontend_depth=1, core_depth=0)
        raw.anchor_text = None
        with torch.no_grad():
            enc.embedding.weight.add_(1.0)
            enc.embed_proj.weight.add_(0.5)
        sync_initialized_text_copies(raw)
        self.assertTrue(torch.equal(enc.embedding.weight, raw.text_target.embedding.weight))
        self.assertTrue(torch.equal(enc.embed_proj.weight, raw.text_target.embed_proj.weight))


if __name__ == "__main__":
    unittest.main()
