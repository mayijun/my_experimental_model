import unittest

import torch

from dev.probe_spectral_gradient_reachability import (
    project_gradient_on_row_space,
)


class RowSpaceProjectionTests(unittest.TestCase):
    def test_in_span_and_orthogonal_components(self):
        residual = torch.tensor([[1.0, 0.0, 0.0],
                                 [0.0, 2.0, 0.0],
                                 [1.0, 2.0, 0.0]])
        grad = torch.tensor([[2.0, 0.0, 0.0],
                             [0.0, 3.0, 0.0],
                             [1.0, 1.0, 0.0]])
        result = project_gradient_on_row_space(grad, residual)
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["rank"], 2)
        self.assertAlmostEqual(result["off_space_fraction"], 0.0, places=6)

        grad_with_out = grad.clone()
        grad_with_out[:, 2] = torch.tensor([3.0, 4.0, 0.0])
        result = project_gradient_on_row_space(grad_with_out, residual)
        expected = 25.0 / float(grad_with_out.square().sum())
        self.assertAlmostEqual(result["off_space_fraction"], expected, places=6)
        self.assertAlmostEqual(
            result["projected_sq_norm"] + result["off_space_sq_norm"],
            result["grad_sq_norm"], places=4)

    def test_rank_one_residual_does_not_use_gradient_matrix_rank(self):
        residual = torch.tensor([[1.0, 0.0], [2.0, 0.0], [-1.0, 0.0]])
        grad = torch.tensor([[0.0, 1.0], [0.0, 2.0], [0.0, 3.0]])
        result = project_gradient_on_row_space(grad, residual)
        self.assertEqual(result["rank"], 1)
        self.assertAlmostEqual(result["off_space_fraction"], 1.0, places=6)

    def test_zero_residual_and_zero_gradient_are_distinct(self):
        residual = torch.zeros(3, 2)
        grad = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        result = project_gradient_on_row_space(grad, residual)
        self.assertEqual(result["status"], "ZERO_RESIDUAL")
        self.assertEqual(result["off_space_fraction"], 1.0)

        zero = project_gradient_on_row_space(torch.zeros_like(grad), residual)
        self.assertEqual(zero["status"], "ZERO_GRAD")
        self.assertIsNone(zero["off_space_fraction"])

    def test_shape_and_nonfinite_guards(self):
        with self.assertRaises(ValueError):
            project_gradient_on_row_space(torch.zeros(2, 3), torch.zeros(2, 4))
        bad = project_gradient_on_row_space(
            torch.tensor([[float("nan"), 0.0]]), torch.zeros(1, 2))
        self.assertEqual(bad["status"], "NONFINITE")

    def test_d9_history_witness_has_half_gradient_energy_off_space(self):
        # Lean D9: history (-1/2,-1),(1/2,1), current (3/2,0); merged
        # mean=(1/2,0), C=[[2,1],[1,2]], A=C/3-I, r=(1,0).  Ar=(-1/3,1/3).
        residual = torch.tensor([[1.0, 0.0]])
        grad = torch.tensor([[-1.0 / 3.0, 1.0 / 3.0]])
        result = project_gradient_on_row_space(grad, residual)
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["rank"], 1)
        self.assertAlmostEqual(result["off_space_fraction"], 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
