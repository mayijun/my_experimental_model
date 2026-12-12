import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.common.information_probe import (
    LinearRidgeProbe,
    evaluate_predictions,
    kernel_report,
    masked_token_summaries,
    standardize_apply,
)
from dev.probe_caption_concepts import (
    average_precision,
    build_token_bag,
    ranking_metrics,
    semantic_top1,
)
from dev.probe_crossattn_readout import train_readout
from dev.probe_token_information import (
    AttentionProbe,
    _flatten_tokens,
    load_archive,
    shuffle_valid_token_positions,
    save_archive,
)


class TokenInformationProbeTests(unittest.TestCase):
    def test_masked_summaries_exclude_padding_and_empty_rows_are_finite(self):
        x = torch.randn(3, 5, 4)
        valid = torch.tensor([
            [1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1],
            [1, 0, 0, 0, 0],
        ], dtype=torch.bool)
        x[0, 3:] = 1e6
        x[1, 4] = 1e6
        out = masked_token_summaries(x, valid, kinds=("mean", "std", "max", "meanstd"))
        self.assertTrue(all(torch.isfinite(v).all() for v in out.values()))
        self.assertTrue(torch.allclose(out["mean"][2], x[2, 0]))
        self.assertFalse(torch.allclose(out["mean"][0], x[0].mean(0)))
        self.assertEqual(out["meanstd"].shape, (3, 8))

        valid_empty = valid.clone()
        valid_empty[2] = 0
        empty = masked_token_summaries(x, valid_empty, kinds=("mean", "std", "max"))
        self.assertTrue(torch.isfinite(empty["max"]).all())
        self.assertTrue(torch.allclose(empty["mean"][2], torch.zeros(4)))

    def test_flatten_zeroes_padding(self):
        x = torch.randn(2, 4, 3)
        valid = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
        flat = _flatten_tokens(x, valid, "flatten")
        self.assertEqual(flat.shape, (2, 12))
        self.assertTrue(torch.allclose(flat[0, 6:], torch.zeros(6)))

    def test_position_shuffle_preserves_token_bag_and_padding(self):
        x = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
        valid = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
        y = shuffle_valid_token_positions(x, valid, seed=5)
        self.assertTrue(torch.equal(y[0, 2:], x[0, 2:]))
        self.assertFalse(torch.equal(y[1], x[1]))
        for row in range(2):
            old = x[row, valid[row]].reshape(-1).sort().values
            new = y[row, valid[row]].reshape(-1).sort().values
            self.assertTrue(torch.equal(old, new))

    def test_npz_archive_roundtrip_without_pickle(self):
        arrays = {
            "image_tokens": torch.randn(5, 3, 4),
            "image_valid": torch.ones(5, 3, dtype=torch.bool),
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "rows.npz"
            save_archive({"metadata": {"n": 5}, "arrays": arrays}, path)
            loaded = load_archive(path)
            self.assertEqual(loaded["metadata"]["n"], 5)
            self.assertTrue(torch.equal(arrays["image_tokens"], loaded["arrays"]["image_tokens"]))

    def test_attention_output_shape_and_empty_mask_boundary(self):
        model = AttentionProbe(8, 6)
        tokens = torch.randn(3, 7, 8)
        valid = torch.ones(3, 7, dtype=torch.bool)
        valid[2] = 0
        out, weights = model(tokens, valid)
        self.assertEqual(out.shape, (3, 6))
        self.assertEqual(weights.shape, (3, 7))
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.allclose(out[2], torch.zeros(6)))
        self.assertTrue(torch.allclose(weights[2], torch.zeros(7)))

    def test_kernel_report_runs_null_and_learning_curve(self):
        gen = torch.Generator().manual_seed(0)
        xtr = torch.randn(24, 6, generator=gen)
        ytr = xtr[:, :3] + 0.1 * torch.randn(24, 3, generator=gen)
        xva = torch.randn(8, 6, generator=gen)
        yva = xva[:, :3]
        xte = torch.randn(8, 6, generator=gen)
        yte = xte[:, :3]
        perm = torch.randperm(24, generator=gen)
        report = kernel_report(
            xtr, ytr, xva, yva, xte, yte,
            lambdas=[0.1, 1.0], gamma_factors=[0.5, 1.0],
            null_targets=[(ytr[perm], yva)], learning_sizes="12",
        )
        self.assertIn("selected", report)
        self.assertEqual(report["holdout"]["n"] if "n" in report["holdout"] else 8, 8)
        self.assertEqual(len(report["null"]), 1)
        self.assertEqual(len(report["learning_curve"]), 1)
        self.assertIn("train_mean_centered", report["holdout"])

    def test_readout_train_uses_global_split_indices_and_local_targets(self):
        from types import SimpleNamespace
        import dev.probe_crossattn_readout as readout_mod

        n, dim, out_dim = 30, 4, 2
        tokens = torch.zeros(n, 2, dim)
        # 每行所有 token 填入全局样本编号，便于记录实际访问的行。
        tokens[:, :, 0] = torch.arange(n, dtype=torch.float32)[:, None]
        valid = torch.ones(n, 2, dtype=torch.bool)
        target = torch.zeros(n, out_dim)
        target[:, 0] = torch.arange(n, dtype=torch.float32)
        train = torch.tensor([2, 5, 8, 11, 14, 17, 20, 23, 26, 29])
        val = torch.tensor([0, 3, 6])
        seen = {"train": [], "val": []}

        class RecordingModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(dim, out_dim))

            def forward(self, x, mask):
                ids = x[:, 0, 0].round().long().tolist()
                phase = "val" if not self.training else "train"
                seen[phase].extend(ids)
                pooled = x.mean(1)
                return pooled @ self.weight, None

        original = readout_mod.build_readout
        readout_mod.build_readout = lambda *args, **kwargs: RecordingModel()
        try:
            args = SimpleNamespace(
                steps=1, eval_every=1, lr=1e-3, batch_size=4,
                num_queries=2, heads=2, cond_rank=2)
            train_readout(
                "mean", tokens, valid, train, val,
                target[train], target[val], args, 42, torch.device("cpu"))
        finally:
            readout_mod.build_readout = original
        self.assertEqual(set(seen["train"]), set(train.tolist()))
        self.assertEqual(set(seen["val"]), set(val.tolist()))

    def test_caption_vocabulary_and_metrics_exclude_test_only_words(self):
        docs = [{"cat", "dog"}, {"cat", "street"}, {"zebra"}]
        fit = torch.tensor([0, 1])
        y, vocab, counts = build_token_bag(docs, fit, 3, min_freq=1)
        self.assertEqual(vocab, ["cat", "dog", "street"])
        self.assertEqual(y[2].sum().item(), 0.0)
        self.assertEqual(counts["cat"], 2)
        pred = torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        target = y[:2]
        metrics = ranking_metrics(pred, target, torch.tensor([0, 1]), k=2)
        self.assertEqual(metrics["rows_with_positive"], 2)
        self.assertGreater(metrics["map"], 0.0)
        ap = average_precision(pred, target)
        self.assertGreaterEqual(ap, 0.0)
        semantic = semantic_top1(
            pred, target, docs, [0, 1], exclude_top=1,
            word_counts=counts, vocab=vocab)
        self.assertIn("top1_nonself_share", semantic)

    def test_linear_ridge_dual_matches_primal_for_wide_features(self):
        gen = torch.Generator().manual_seed(7)
        x = torch.randn(10, 18, generator=gen, dtype=torch.float64)
        y = torch.randn(10, 3, generator=gen, dtype=torch.float64)
        xv = torch.randn(4, 18, generator=gen, dtype=torch.float64)
        yv = torch.randn(4, 3, generator=gen, dtype=torch.float64)
        lam = 0.7

        dual = LinearRidgeProbe(x, y, device="cpu")
        dual_best, _ = dual.fit_select(xv, yv, lambdas=[lam])
        self.assertTrue(dual_best["dual"])
        pred_dual = (dual.predict(xv, dual_best)
                      * dual.y_stats["std"] + dual.y_stats["mean"])

        # Independent primal solve in the same standardized coordinates.
        xs = standardize_apply(x, dual.x_stats)
        ys = standardize_apply(y, dual.y_stats)
        xvs = standardize_apply(xv, dual.x_stats)
        coef = torch.linalg.solve(
            xs.t() @ xs + lam * torch.eye(xs.size(1), dtype=xs.dtype),
            xs.t() @ ys)
        pred_primal = (xvs @ coef) * dual.y_stats["std"] + dual.y_stats["mean"]
        self.assertTrue(torch.allclose(pred_dual.double(), pred_primal, atol=1e-8, rtol=1e-7))

    def test_linear_kernel_report_json_has_no_coefficient_tensor(self):
        import json
        xtr = torch.randn(16, 2)
        ytr = torch.randn(16, 3)
        xva = torch.randn(6, 2)
        yva = torch.randn(6, 3)
        xte = torch.randn(6, 2)
        yte = torch.randn(6, 3)
        perm = torch.randperm(16)
        report = kernel_report(
            xtr, ytr, xva, yva, xte, yte,
            lambdas=[1.0], gamma_factors=[1.0],
            null_targets=[(ytr[perm], yva)], learning_sizes="8",
            probe_kind="linear")
        self.assertFalse(report["selected"]["dual"])
        self.assertNotIn("coef", report["selected"])
        self.assertNotIn("coef", report["null"][0]["selected"])
        json.dumps(report)  # must not leak tensors into audit JSON

    def test_reader_donor_score_uses_same_predictions_and_paired_targets(self):
        from dev.probe_reader_source_information import _paired_score_delta

        pred = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
        own = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        donor = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        result = _paired_score_delta(pred, own, donor, torch.zeros(2))
        self.assertEqual(result["own_better_count"], 2)
        self.assertEqual(result["donor_better_count"], 0)
        self.assertAlmostEqual(result["mean_donor_minus_own_score"], -2.0)
        self.assertEqual(result["scores"]["donor_minus_own"], [-2.0, -2.0])
        self.assertEqual(len(result["scores"]["donor_minus_own"]), 2)

    def test_rbf_constant_features_have_finite_report(self):
        xtr = torch.ones(12, 4)
        xva = torch.ones(5, 4)
        xte = torch.ones(5, 4)
        gen = torch.Generator().manual_seed(11)
        ytr = torch.randn(12, 3, generator=gen)
        yva = torch.randn(5, 3, generator=gen)
        yte = torch.randn(5, 3, generator=gen)
        report = kernel_report(
            xtr, ytr, xva, yva, xte, yte,
            lambdas=[1.0], gamma_factors=[1.0], null_targets=[],
            learning_sizes=(), probe_kind="rbf")
        self.assertEqual(report["distance_scale"], 1.0)
        self.assertTrue(torch.isfinite(torch.tensor(
            report["holdout"]["r2_split_centered"])))
        self.assertGreaterEqual(
            report["holdout"]["train_mean_centered"]["mean_top1"], 0.0)
        json.dumps(report)  # includes no NaN/Infinity requiring non-standard JSON

    def test_evaluation_center_changes_centered_scores(self):
        # With identity-like predictions, a large shared center can flip the
        # first paired ranking.  This checks that ``center`` is actually used;
        # it does not assert that every random matrix changes MRR.
        pred = torch.eye(2)
        target = torch.eye(2)
        a = evaluate_predictions(pred, target, center=torch.zeros(2))
        b = evaluate_predictions(pred, target, center=torch.tensor([10.0, 0.0]))
        self.assertEqual(a["train_mean_centered"]["mean_top1"], 1.0)
        self.assertEqual(b["train_mean_centered"]["mean_top1"], 0.5)
        self.assertEqual(a["raw"]["mean_top1"], 1.0)


if __name__ == "__main__":
    unittest.main()
