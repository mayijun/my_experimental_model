import math
import unittest

import torch

from dev.probe_spectral_task_gradient_conflict import cosine, projection


class GradientConflictTests(unittest.TestCase):
    def test_cosine_sign_and_zero_guard(self):
        a = torch.tensor([1.0, 0.0])
        self.assertAlmostEqual(cosine(a, a), 1.0)
        self.assertAlmostEqual(cosine(a, -a), -1.0)
        self.assertAlmostEqual(cosine(a, torch.tensor([0.0, 2.0])), 0.0)
        self.assertIsNone(cosine(a, torch.zeros(2)))

    def test_projection_orthogonal_and_parallel_energy(self):
        a = torch.tensor([1.0, 1.0])
        b = torch.tensor([1.0, 0.0])
        p = projection(a, b)
        self.assertAlmostEqual(p["coefficient"], 1.0)
        self.assertAlmostEqual(p["projection_sq_over_a_sq"], 0.5)
        self.assertAlmostEqual(p["residual_sq_over_a_sq"], 0.5)
        parallel = projection(b, b)
        self.assertAlmostEqual(parallel["projection_sq_over_a_sq"], 1.0)

    def test_zero_reference_is_not_fabricated(self):
        p = projection(torch.ones(2), torch.zeros(2))
        self.assertEqual(p["status"], "ZERO_REFERENCE")
        self.assertNotIn("coefficient", p)


if __name__ == "__main__":
    unittest.main()
