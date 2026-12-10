import unittest

import torch

from dev.probe_rank_qpath import QPathIntervention, intervention_for
from dev.probe_rank_causal import SpectralTransform, fit_spectrum
from model.representation import CrossModalReader


class QPathTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(191)
        self.reader = CrossModalReader(16, 4, mlp_ratio=2).eval()
        self.q = torch.randn(2, 4, 16)
        self.source = torch.randn(2, 6, 16)
        self.qv = torch.ones(2, 4, dtype=torch.bool)
        self.sv = torch.ones(2, 6, dtype=torch.bool)
        self.target = torch.tensor([False, True, True, False])
        rows = torch.randn(20, 16, generator=torch.Generator().manual_seed(2))
        self.fit = fit_spectrum(rows)
        self.transform = SpectralTransform("topflatten_rowenergy", self.fit, top_k=4)

    def _run(self, **kwargs):
        captured = {}
        original_attend = self.reader._attend

        def attend(q, source, source_valid):
            captured["q"] = q.detach().clone()
            return original_attend(q, source, source_valid)

        self.reader._attend = attend
        try:
            with torch.no_grad(), QPathIntervention(self.reader, **kwargs) as intervention:
                out = self.reader(self.q, self.source, q_valid=self.qv,
                                  source_valid=self.sv)
            return out, captured["q"], intervention.captured["q_residual"]
        finally:
            self.reader._attend = original_attend

    def test_identity_exact(self):
        for pos in ("pre", "post"):
            self.reader.norm_position = pos
            with torch.no_grad():
                expected = self.reader(self.q, self.source, q_valid=self.qv,
                                       source_valid=self.sv)
                actual, _, _ = self._run()
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_qproj_only_leaves_residual_unchanged(self):
        self.reader.norm_position = "pre"
        _, q_attn, q_res = self._run(q_mode="transformed",
                                     q_transform=self.transform,
                                     target=self.target)
        torch.testing.assert_close(q_res, self.q, atol=0, rtol=0)
        self.assertGreater(float((q_attn - self.q).abs().sum()), 0)

    def test_residual_only_leaves_attention_q_unchanged(self):
        self.reader.norm_position = "pre"
        _, q_attn, q_res = self._run(residual_mode="transformed",
                                     residual_transform=self.transform,
                                     target=self.target)
        torch.testing.assert_close(q_attn, self.q, atol=0, rtol=0)
        self.assertGreater(float((q_res - self.q).abs().sum()), 0)

    def test_precomputed_batch_matches_expanded_single_query(self):
        self.reader.norm_position = "post"
        q1 = self.q[:1]
        _, attn1, res1 = self._run(q_mode="transformed",
                                   q_transform=self.transform,
                                   residual_mode="transformed",
                                   residual_transform=self.transform,
                                   target=self.target)
        q_attn = attn1[:1]
        q_res = res1[:1]
        qb = q1.expand(3, -1, -1)
        sb = self.source[:1].expand(3, -1, -1)
        svb = self.sv[:1].expand(3, -1)
        vb = self.qv[:1].expand(3, -1)
        with torch.no_grad(), QPathIntervention(
                self.reader, "precomputed", "precomputed",
                q_attn=q_attn.expand(3, -1, -1),
                q_res=q_res.expand(3, -1, -1)):
            out = self.reader(qb, sb, q_valid=vb, source_valid=svb)
        self.assertEqual(tuple(out.shape), (3, 4, 16))
        torch.testing.assert_close(out[0], out[1], atol=0, rtol=0)
        torch.testing.assert_close(out[0], out[2], atol=0, rtol=0)

    def test_precomputed_identity_does_not_run_adapter_twice(self):
        reader = CrossModalReader(16, 4, mlp_ratio=2, q_adapter="gelu").eval()
        with torch.no_grad():
            expected = reader(self.q, self.source, q_valid=self.qv, source_valid=self.sv)
            adapted = reader.q_adapter(self.q)
            with QPathIntervention(reader, "precomputed", "precomputed",
                                   q_attn=adapted, q_res=adapted):
                actual = reader(self.q, self.source, q_valid=self.qv,
                                source_valid=self.sv)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_variant_routing(self):
        qm, rm, qt, rt = intervention_for("topflatten_qproj", {"topflatten": "T"})
        self.assertEqual((qm, rm, qt, rt), ("transformed", "identity", "T", None))
        qm, rm, qt, rt = intervention_for("random_residual", {"random": "R"})
        self.assertEqual((qm, rm, qt, rt), ("identity", "transformed", None, "R"))


if __name__ == "__main__":
    unittest.main()
