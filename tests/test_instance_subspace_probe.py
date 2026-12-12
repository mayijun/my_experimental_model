import unittest

import torch

from dev.common.retrieval_geometry import retrieval_metrics
from dev.probe_instance_subspace import (
    boot_delta,
    evaluate_scores,
    fit_cross_modal_ridge,
    fit_subspaces,
    project_only,
    project_out,
    query_margins,
    score_pair,
    transform_pair,
)


class InstanceSubspaceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.n_fit = 20
        self.d = 8
        self.image = torch.randn(40, self.d)
        self.text = torch.randn(40, self.d)
        # Add a shared paired signal and a dominant common PC.
        paired = torch.randn(40, 2)
        self.image[:, :2] += 2.0 * paired
        self.text[:, :2] += 2.0 * paired
        self.image[:, 2] += 8.0
        self.text[:, 2] += 7.0
        self.fit = torch.arange(self.n_fit)

    def test_projection_identities_and_fit_determinism(self):
        p = fit_subspaces(self.image, self.text, self.fit, k=3, r=2)
        qi = p["pc_i"]
        self.assertTrue(torch.allclose(qi.t() @ qi, torch.eye(3, dtype=qi.dtype), atol=1e-6))
        x = self.image[:4].double() - p["mean_i"]
        removed = project_out(x, qi)
        only = project_only(x, qi)
        self.assertTrue(torch.allclose(removed + only, x, atol=1e-6))
        self.assertTrue(torch.allclose(removed @ qi, torch.zeros(4, 3, dtype=torch.float64), atol=1e-6))
        # Test rows cannot affect fitted means/components.
        image2 = self.image.clone()
        image2[20:] += 1000.0
        p2 = fit_subspaces(image2, self.text, self.fit, k=3, r=2)
        self.assertTrue(torch.equal(p["mean_i"], p2["mean_i"]))
        self.assertTrue(torch.equal(p["pc_i"], p2["pc_i"]))

    def test_all_transforms_run_and_preserve_row_count(self):
        p = fit_subspaces(self.image, self.text, self.fit, k=3, r=2)
        idx = torch.arange(20, 28)
        for kind in ("raw", "center", "common_remove", "paired_only", "paired_remove"):
            zi, zt = transform_pair(self.image[idx], self.text[idx], p, kind, 3, 2)
            self.assertEqual(zi.shape, (8, self.d))
            self.assertTrue(torch.isfinite(zi).all())
            m = evaluate_scores(score_pair(zi, zt), records=True)
            self.assertEqual(m["n"], 8)
            self.assertEqual(len(m["records"]["i2t_margin"]), 8)

    def test_constant_scores_do_not_count_as_perfect_top1(self):
        s = torch.zeros(5, 5)
        m = retrieval_metrics(s)
        self.assertEqual(m["i2t"]["top1_count"], 0)
        self.assertEqual(m["t2i"]["top1_count"], 0)
        self.assertEqual(m["i2t"]["mean_rank"], 5.0)

    def test_paired_bootstrap_delta(self):
        s0 = score_pair(self.image[20:28], self.text[20:28])
        s1 = s0 + torch.eye(8) * 0.1
        m0 = evaluate_scores(s0)
        m1 = evaluate_scores(s1)
        mi0, mt0 = query_margins(s0)
        mi1, mt1 = query_margins(s1)
        idx = torch.randint(0, 8, (30, 8), generator=torch.Generator().manual_seed(2))
        d = boot_delta({"i2t": mi0, "t2i": mt0}, {"i2t": mi1, "t2i": mt1}, idx)
        expected = 0.5 * (
            float((mi1 - mi0).mean()) + float((mt1 - mt0).mean()))
        self.assertAlmostEqual(d["combined"]["mean_delta"], expected, places=6)
        self.assertGreater(d["combined"]["mean_delta"], 0)
        self.assertEqual(len(d["combined"]["ci95"]), 2)

    def test_ridge_selects_on_val_and_tests_disjoint_rows(self):
        tr = torch.arange(0, 12)
        va = torch.arange(12, 16)
        fit = torch.arange(0, 16)
        test = torch.arange(20, 28)
        out = fit_cross_modal_ridge(
            self.image, self.text, tr, va, fit, test, [1.0, 10.0])
        self.assertIn(out["lambda"], (1.0, 10.0))
        self.assertEqual(out["test"]["n"], 8)
        self.assertIn("i2t", out["test"])


if __name__ == "__main__":
    unittest.main()
