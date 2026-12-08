import unittest

import torch

from dev.probe_source_gradient_identity import (
    accumulate_vectors,
    averaged_vectors,
    difference_retention,
    direction_metrics,
    flatten_group_gradients,
    pair_metrics,
    parameter_groups,
)


class SourceGradientVectorTests(unittest.TestCase):
    def test_none_gradients_become_aligned_zero_coordinates(self):
        first = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        second = torch.nn.Parameter(torch.tensor([3.0]))
        rows = [("first", first), ("second", second)]
        pindex = {id(first): 0, id(second): 1}
        grads = {
            "own": (torch.tensor([4.0, 5.0]), None),
            "other": (None, torch.tensor([6.0])),
            "zero": (None, None),
        }

        own = flatten_group_gradients(rows, grads, pindex, "own")
        other = flatten_group_gradients(rows, grads, pindex, "other")
        zero = flatten_group_gradients(rows, grads, pindex, "zero")

        self.assertEqual(own.tolist(), [4.0, 5.0, 0.0])
        self.assertEqual(other.tolist(), [0.0, 0.0, 6.0])
        self.assertEqual(zero.tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(own.shape, other.shape)
        self.assertEqual(own.shape, zero.shape)

    def test_empty_group_has_no_vector(self):
        self.assertIsNone(flatten_group_gradients([], {}, {}, "own"))

    def test_pair_metrics_identical_opposite_and_zero(self):
        own = torch.tensor([1.0, 0.0])
        other = own.clone()
        zero = torch.zeros(2)

        same = pair_metrics(own, other, zero)
        self.assertAlmostEqual(same["swap_relative_to_mean_norm"], 0.0)
        self.assertAlmostEqual(same["own_other_cos"], 1.0)
        self.assertAlmostEqual(same["swap_over_general_source"], 0.0)

        opposite = pair_metrics(own, -own, zero)
        self.assertAlmostEqual(opposite["swap_relative_to_mean_norm"], 2.0)
        self.assertAlmostEqual(opposite["own_other_cos"], -1.0)
        self.assertAlmostEqual(opposite["swap_over_general_source"], 2.0)
        self.assertAlmostEqual(opposite["swap_energy_fraction_of_two"], 2.0)
        self.assertIsNone(opposite["swap_common_cos"])

        orthogonal = pair_metrics(torch.tensor([1.0, 0.0]),
                                  torch.tensor([0.0, 1.0]), None)
        self.assertAlmostEqual(orthogonal["swap_common_cos"], 0.0, places=6)

        unavailable = pair_metrics(None, own, zero)
        self.assertFalse(unavailable["available"])

    def test_target_score_direction_signs(self):
        ce_own = torch.tensor([1.0, 0.0])
        ce_other = torch.tensor([0.0, 1.0])
        # d_CE=(1,-1); -d_CE=(-1,1).  Choose d_S=(-1,1), so the synthetic
        # CE-difference descent direction raises M_S to first order.
        result = direction_metrics(ce_own, ce_other,
                                    -ce_own, -ce_other)
        self.assertTrue(result["available"])
        self.assertAlmostEqual(
            result["minus_ce_diff_direction_score_change"], 2.0)
        self.assertAlmostEqual(result["minus_ce_diff_score_cos"], 1.0, places=6)
        self.assertAlmostEqual(
            result["minus_own_ce_update_score_change"], 1.0)
        self.assertAlmostEqual(
            result["minus_other_ce_update_score_change"], -1.0)
        self.assertAlmostEqual(result["identity_minus_dce_dot_ds"],
                               result["identity_normalizer_plus_score"], places=6)
        self.assertAlmostEqual(result["score_diff_squared_norm"], 2.0)
        self.assertFalse(direction_metrics(None, ce_other, -ce_own,
                                            -ce_other)["available"])

    def test_residual_group_excludes_only_specific_groups_not_all(self):
        model = torch.nn.Module()
        model.txt_from_img = torch.nn.Linear(2, 2, bias=False)
        model.text_decoder = torch.nn.Linear(2, 2, bias=False)
        model.unlisted = torch.nn.Linear(2, 2, bias=False)
        for p in model.parameters():
            p.requires_grad_(True)

        groups = parameter_groups(model)

        self.assertEqual(len(groups["all_trainable"]), 3)
        self.assertEqual([n for n, _ in groups["txt_from_img_reader"]],
                         ["txt_from_img.weight"])
        self.assertEqual([n for n, _ in groups["other_trainable"]],
                         ["unlisted.weight"])

    def test_window_average_matches_micro_loss_over_g(self):
        accum = {}
        accumulate_vectors(accum, {"own": torch.tensor([2.0, 0.0]),
                                   "other": torch.tensor([0.0, 2.0]),
                                   "zero": None})
        accumulate_vectors(accum, {"own": torch.tensor([4.0, 2.0]),
                                   "other": torch.tensor([2.0, 0.0]),
                                   "zero": torch.tensor([1.0, 1.0])})
        averaged = averaged_vectors(accum, 2)
        self.assertEqual(averaged["own"].tolist(), [3.0, 1.0])
        self.assertEqual(averaged["other"].tolist(), [1.0, 1.0])
        self.assertEqual(averaged["zero"].tolist(), [0.5, 0.5])
        empty = averaged_vectors({}, 4)
        self.assertEqual(set(empty), {"own", "other", "zero"})
        self.assertTrue(all(v is None for v in empty.values()))
        with self.assertRaises(ValueError):
            averaged_vectors(accum, 0)

    def test_separate_autograd_average_equals_average_loss_gradient(self):
        x = torch.nn.Parameter(torch.tensor(0.3))
        loss1 = (x - 1.0) ** 2
        loss2 = (x - 3.0) ** 2
        g1 = torch.autograd.grad(loss1, x, retain_graph=True)[0]
        g2 = torch.autograd.grad(loss2, x, retain_graph=True)[0]
        accum = {}
        accumulate_vectors(accum, {"own": g1})
        accumulate_vectors(accum, {"own": g2})
        separate = averaged_vectors(accum, 2)["own"]
        combined = torch.autograd.grad((loss1 + loss2) / 2.0, x)[0]
        torch.testing.assert_close(separate, combined)

    def test_difference_retention_cancellation_and_alignment(self):
        own = torch.stack([torch.tensor([2.0, 0.0]),
                           torch.tensor([1.0, 1.0])])
        other = torch.stack([torch.tensor([0.0, 0.0]),
                             torch.tensor([0.0, 0.0])])
        diffs = [2.0, 2.0 ** 0.5]
        aligned = difference_retention(own.sum(0), other.sum(0), diffs)
        expected = float(own.sum(0).norm()) / sum(diffs)
        self.assertAlmostEqual(aligned, expected, places=6)

        # d1=(1,0), d2=(-1,0): aggregate own and other are equal, so the
        # accumulated difference is zero while the per-sample norm sum is 2.
        cancelled = difference_retention(torch.zeros(2), torch.zeros(2), [1.0, 1.0])
        self.assertEqual(cancelled, 0.0)
        orthogonal = [torch.eye(4)[i] for i in range(4)]
        self.assertAlmostEqual(
            difference_retention(torch.stack(orthogonal).sum(0),
                                 torch.zeros(4), [1.0] * 4), 0.5, places=6)
        self.assertIsNone(difference_retention(None, own.sum(0), [1.0]))


if __name__ == "__main__":
    unittest.main()
