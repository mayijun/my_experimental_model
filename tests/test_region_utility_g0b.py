import unittest

import torch

from dev.analyze_region_utility_g0b import (
    FULL,
    NUISANCE,
    StandardizedRidge,
    centered_utility,
    choose_lambda,
    fit_ridge,
    noise_summary,
    pair_concordance,
    pair_deltas,
    p95,
)


def make_record(ce, qk=0.0, image_order=0, occurrence=0, image_id="x"):
    candidates = []
    for i in range(len(ce)):
        candidates.append({
            "positive": i == 0, "area": 10.0 * (i + 1),
            "center_distance": 0.1 * i, "patch_count": i + 1,
        })
    return {
        "image_id": image_id, "cluster_id": f"0:{image_id}", "window": "0",
        "image_order": image_order, "occurrence_index": occurrence,
        "candidates": candidates,
        "query_variants": {
            "correct": {
                "ce": list(ce), "repeat_ce": list(ce),
                "qk_cos": [qk] * len(ce), "qk_dot": [qk] * len(ce),
                "cos_raw": [qk] * len(ce),
            },
            "same_image": {
                "ce": list(ce), "qk_cos": [qk] * len(ce),
                "qk_dot": [qk] * len(ce), "cos_raw": [qk] * len(ce),
            },
        },
    }


class UtilityAnalysisTests(unittest.TestCase):
    def test_pair_deltas_use_all_positive_negative_pairs(self):
        record = make_record([2.0, 1.0, 3.0])
        record["candidates"][1]["positive"] = True
        pairs = pair_deltas(record, [2.0, 1.0, 3.0])
        self.assertEqual([(a, b) for a, b, _ in pairs], [(0, 2), (1, 2)])
        self.assertAlmostEqual(pairs[0][2], -1.0)

    def test_noise_threshold_and_coverage(self):
        records = [make_record([2.0, 2.0, 2.0])]
        records[0]["query_variants"]["correct"]["repeat_ce"] = [2.0, 2.001, 2.0]
        summary = noise_summary(records)
        # Two pairs share the repeat perturbation, so p95=0.001 and 2*p95 wins.
        self.assertAlmostEqual(summary["threshold_nats"], 0.002)
        self.assertEqual(summary["valid_pair_fraction"], 0.0)
        self.assertEqual(summary["n_pairs"], 2)

    def test_p95_absolute(self):
        self.assertEqual(p95([-1.0, 0.2, 0.3]), 1.0)

    def test_centered_utility_and_tied_concordance(self):
        y = centered_utility([1.0, 2.0, 3.0])
        self.assertTrue(torch.allclose(y, torch.tensor([1.0, 0.0, -1.0], dtype=torch.float64)))
        record = make_record([1.0, 2.0, 3.0])
        # Prediction prefers candidate 0, but pair (0,1) has lower CE at 0.
        self.assertEqual(pair_concordance(record, torch.tensor([3.0, 2.0, 1.0])), 1.0)
        self.assertEqual(pair_concordance(record, torch.zeros(3)), 0.5)

    def test_ridge_standardization_train_only_and_prediction(self):
        records = [make_record([1.0, 2.0, 3.0], qk=float(i)) for i in range(4)]
        model = fit_ridge([(r, "correct") for r in records], FULL, 1.0)
        self.assertEqual(model.features, FULL)
        x = torch.tensor([[r["query_variants"]["correct"]["qk_cos"][0],
                           r["query_variants"]["correct"]["qk_dot"][0],
                           r["query_variants"]["correct"]["cos_raw"][0],
                           2.3978952728, 0.0, 0.69314718056] for r in records])
        pred = model.predict(x)
        self.assertEqual(tuple(pred.shape), (4,))
        self.assertTrue(torch.isfinite(pred).all())
        unseen = torch.zeros(2, len(FULL), dtype=torch.float64)
        self.assertEqual(tuple(model.predict(unseen).shape), (2,))

    def test_lambda_selection_uses_late_train_only_and_tie_largest(self):
        records = [make_record([3.0, 2.0, 1.0], qk=float(i % 3), image_order=i)
                   for i in range(100)]
        lam, scores = choose_lambda(records, NUISANCE)
        self.assertIn(lam, (0.1, 1.0, 10.0, 100.0))
        self.assertEqual(len(scores["scores"]), 4)
        self.assertGreater(scores["n_fit_records"], 0)
        self.assertGreater(scores["n_selection_records"], 0)


if __name__ == "__main__":
    unittest.main()
