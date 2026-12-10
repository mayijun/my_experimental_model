import unittest

import torch

from dev.analyze_reader_source_identity import (
    analyze_blob,
    center_queries,
    geometry,
    loo_cell_scores,
    loo_scores,
    summarize_cell_scores,
    summarize_scores,
)


class ReaderSourceIdentityTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(17)
        self.source = torch.randn(4, 3, generator=generator)
        self.query = torch.randn(4, 3, generator=generator)
        self.messages = (
            0.2 * self.source.unsqueeze(0)
            + 4.0 * self.query.unsqueeze(1)
        )

    def test_geometry_is_balanced_two_way_decomposition(self):
        result = geometry(self.messages)
        self.assertEqual((result["q"], result["c"], result["d"]), (4, 4, 3))
        self.assertGreater(result["query_over_total"], result["source_over_total"])
        self.assertAlmostEqual(
            result["source_over_total"]
            + result["query_over_total"]
            + result["residual_over_total"],
            1.0,
            places=5,
        )
        self.assertLess(result["additive_residual_energy"], 1e-12)

        interaction = 0.13 * torch.randn(
            4, 4, 3, generator=torch.Generator().manual_seed(23))
        mixed = self.messages + interaction
        geometry_mixed = geometry(mixed)
        self.assertGreater(geometry_mixed["additive_residual_energy"], 0.0)
        self.assertAlmostEqual(
            geometry_mixed["source_main_energy"]
            + geometry_mixed["query_main_energy"]
            + geometry_mixed["additive_residual_energy"],
            geometry_mixed["total_energy_per_cell"],
            places=4,
        )
        self.assertAlmostEqual(
            geometry_mixed["source_over_total"]
            + geometry_mixed["query_over_total"]
            + geometry_mixed["residual_over_total"],
            1.0,
            places=5,
        )

    def test_query_centering_recovers_source_with_leave_one_out(self):
        centered = center_queries(self.messages)
        for metric in ("cosine", "l2"):
            with self.subTest(metric=metric):
                result = summarize_scores(loo_scores(centered, metric))
                self.assertEqual(result["top1"], 4)
                self.assertEqual(result["top5"], 4)
                self.assertEqual(result["mean_rank_zero_best"], 0.0)

    def test_prototypes_exclude_the_evaluated_query(self):
        m = torch.arange(3 * 3 * 2, dtype=torch.float).reshape(3, 3, 2) / 7.0
        i = 1
        prototype = m[torch.tensor([0, 2])].mean(dim=0)
        x = m[i, i]
        expected_l2 = -(x.unsqueeze(0) - prototype).square().sum(dim=-1)
        actual_l2 = loo_scores(m, "l2")[i]
        torch.testing.assert_close(actual_l2, expected_l2)

        xn = torch.nn.functional.normalize(x, dim=-1)
        pn = torch.nn.functional.normalize(prototype, dim=-1)
        expected_cosine = (xn * pn).sum(dim=-1)
        actual_cosine = loo_scores(m, "cosine")[i]
        torch.testing.assert_close(actual_cosine, expected_cosine)

    def test_nonpaired_cells_reveal_source_not_pair_selection(self):
        centered = center_queries(self.messages)
        scores = loo_cell_scores(centered, "l2")
        cells = summarize_cell_scores(scores)
        self.assertEqual(scores.shape, (4, 4, 4))
        self.assertEqual(cells["all_cells"]["top1"], 16)
        self.assertEqual(cells["paired_cells"]["top1"], 4)
        self.assertEqual(cells["nonpaired_cells"]["top1"], 12)
        self.assertEqual(cells["nonpaired_cells"]["n_cells"], 12)
        self.assertEqual(cells["nonpaired_cells"]["n_queries"], 4)

    def test_analysis_and_rectangular_own_diagonal_boundary(self):
        blob = {"ckpt": "test", "skip": 0, "modes": {
            "context": {"messages": self.messages,
                        "query_mean": self.query}}}
        result = analyze_blob(blob)
        readout = result["modes"]["context"]["readouts"]
        self.assertEqual(readout["query_centered"]["l2"]["top1"], 4)
        self.assertEqual(readout["raw"]["l2"]["chance_top1"], 0.25)

        with self.assertRaisesRegex(ValueError, "own_indices"):
            summarize_scores(torch.zeros(5, 4))
        own = [0, 1, 2, 3, 0]
        rectangular = summarize_scores(torch.zeros(5, 4), own_indices=own)
        self.assertEqual(rectangular["top1"], 5)
        rectangular_messages = torch.randn(5, 4, 3)
        cell_scores = loo_cell_scores(
            rectangular_messages, "l2", own_indices=own)
        cells = summarize_cell_scores(cell_scores, own_indices=own)
        self.assertEqual(cell_scores.shape, (5, 4, 4))
        self.assertEqual(cells["paired_cells"]["n_cells"], 5)
        self.assertEqual(cells["nonpaired_cells"]["n_cells"], 15)
        with self.assertRaisesRegex(ValueError, "at least two"):
            summarize_scores(torch.zeros(1, 1))


if __name__ == "__main__":
    unittest.main()
