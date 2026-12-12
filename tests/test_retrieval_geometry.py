import json
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.common.retrieval_geometry import (
    apply_transform,
    csls_scores,
    deterministic_split,
    fit_transform,
    pairing_permutation_null,
    retrieval_metrics,
)
from dev.probe_pooled_geometry import evaluate_pair


class RetrievalGeometryTests(unittest.TestCase):
    def test_perfect_and_constant_scores_use_conservative_ties(self):
        n = 8
        metrics = retrieval_metrics(torch.eye(n))
        self.assertEqual(metrics["i2t"]["top1"], 1.0)
        self.assertEqual(metrics["t2i"]["top1"], 1.0)
        self.assertEqual(metrics["mean_mrr"], 1.0)

        constant = torch.full((n, n), 0.25)
        metrics = retrieval_metrics(constant)
        self.assertEqual(metrics["i2t"]["top1"], 0.0)
        self.assertEqual(metrics["t2i"]["top1"], 0.0)
        self.assertEqual(metrics["i2t"]["mean_rank"], float(n))

    def test_rank_direction_is_consistent_for_columns(self):
        scores = torch.zeros(3, 3)
        scores[0, 0] = 0.5
        scores[0, 1] = 0.9
        scores[1, 0] = 0.8
        scores[2, 0] = 0.7
        scores[1, 1] = 1.0
        scores[2, 2] = 1.0
        metrics = retrieval_metrics(scores, include_ranks=True)
        self.assertEqual(metrics["i2t"]["ranks"][0], 2)
        self.assertEqual(metrics["t2i"]["ranks"][0], 3)

    def test_split_is_deterministic_disjoint_and_covers_all_rows(self):
        a = deterministic_split(256, seed=123)
        b = deterministic_split(256, seed=123)
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)))
        joined = torch.cat(a)
        self.assertEqual(len(joined), 256)
        self.assertEqual(len(torch.unique(joined)), 256)
        self.assertTrue(all(len(x) > 0 for x in a))

    def test_center_and_pc_fit_only_train_statistics(self):
        gen = torch.Generator().manual_seed(7)
        train = torch.randn(40, 6, generator=gen) + torch.tensor(
            [5.0, -3.0, 1.0, 0.0, 0.0, 0.0])
        test = torch.randn(10, 6, generator=gen) + torch.tensor(
            [100.0, 100.0, 0.0, 0.0, 0.0, 0.0])

        center = fit_transform(train, {"kind": "center", "scope": "modality"})
        transformed_train = apply_transform(train, center)
        self.assertLess(float(transformed_train.mean(dim=0).abs().max()), 1e-6)
        transformed_test = apply_transform(test, center)
        expected = test[:, 0].mean() - center["mean"][0].float()
        self.assertTrue(torch.allclose(
            transformed_test[:, 0].mean(), expected.float(), atol=1e-6))
        self.assertGreater(abs(float(transformed_test[:, 0].mean())), 50.0)

        pc = fit_transform(train, {"kind": "pc", "scope": "modality", "k": 1})
        residual = apply_transform(train, pc)
        u = pc["components"]
        projected_back = (residual.double() @ u) @ u.t()
        self.assertLess(float(projected_back.abs().max()), 1e-6)

    def test_shared_transform_uses_both_modalities(self):
        gen = torch.Generator().manual_seed(11)
        x = torch.randn(20, 4, generator=gen)
        t = torch.randn(20, 4, generator=gen) + 3.0
        spec = {"kind": "center", "scope": "shared"}
        shared = fit_transform(torch.cat([x, t]), spec)
        xc = apply_transform(x, shared)
        tc = apply_transform(t, shared)
        expected_mean = torch.cat([x, t]).mean(dim=0)
        self.assertTrue(torch.allclose(shared["mean"], expected_mean.double()))
        self.assertTrue(torch.allclose(xc, (x - expected_mean).float(), atol=1e-6))
        self.assertTrue(torch.allclose(tc, (t - expected_mean).float(), atol=1e-6))

    def test_csls_formula_and_transductive_metadata(self):
        scores = torch.tensor([[1.0, 0.2], [0.3, 0.8]])
        corrected, info = csls_scores(scores, k=2)
        rq = scores.mean(dim=1)
        rg = scores.mean(dim=0)
        expected = 2 * scores - rq[:, None] - rg[None, :]
        self.assertTrue(torch.allclose(corrected, expected))
        self.assertTrue(info["transductive"])

    def test_permutation_null_is_defined_and_bounded(self):
        gen = torch.Generator().manual_seed(3)
        x = torch.randn(20, 8, generator=gen)
        t = torch.randn(20, 8, generator=gen)
        null = pairing_permutation_null(x @ t.t(), permutations=5, seed=9)
        self.assertEqual(len(null["top1_values"]), 5)
        self.assertGreaterEqual(null["top1_mean"], 0.0)
        self.assertLessEqual(null["top1_mean"], 1.0)

    def test_evaluate_pair_reports_all_candidates_and_selected_holdout(self):
        gen = torch.Generator().manual_seed(19)
        image = torch.randn(80, 16, generator=gen)
        text = torch.randn(80, 16, generator=gen)
        args = type("Args", (), {
            "seed": 123, "permutations": 5, "permutation_seed": 5,
            "csls_k": 10, "ridge": 1e-2,
        })()
        result = evaluate_pair("core", image, text, args)
        self.assertGreaterEqual(len(result["candidates"]), 10)
        self.assertEqual(result["selected_holdout"]["n"], 16)
        self.assertIn("selected_spec", result["selection"])
        self.assertTrue(
            result["csls_transductive"]["raw"]["splits"]["holdout"]["csls"]["transductive"])
        for row in result["candidates"]:
            self.assertEqual(set(row["splits"]), {"train", "val", "holdout"})
        json.dumps(result)


if __name__ == "__main__":
    unittest.main()
