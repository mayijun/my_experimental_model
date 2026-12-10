import unittest

import torch

from dev.probe_optimizer_dose_control import parameter_drift, set_zero_gradients


class OptimizerDoseControlTests(unittest.TestCase):
    def test_materialized_zero_grad_allows_weight_decay(self):
        p = torch.nn.Parameter(torch.tensor([2.0, -4.0]))
        opt = torch.optim.AdamW([p], lr=0.1, weight_decay=0.01)
        opt.zero_grad(set_to_none=True)
        self.assertIsNone(p.grad)
        # Simulate one explicit zero-gradient arm update.
        count = set_zero_gradients([p])
        self.assertEqual(count, 2)
        self.assertIsNotNone(p.grad)
        self.assertTrue(torch.equal(p.grad, torch.zeros_like(p)))
        opt.step()
        torch.testing.assert_close(p.detach(), torch.tensor([1.998, -3.996]))

    def test_none_gradient_would_skip_parameter(self):
        p = torch.nn.Parameter(torch.tensor([2.0]))
        opt = torch.optim.AdamW([p], lr=0.1, weight_decay=0.01)
        opt.zero_grad(set_to_none=True)
        opt.step()
        torch.testing.assert_close(p.detach(), torch.tensor([2.0]))

    def test_parameter_drift_uses_keys_and_relative_norm(self):
        initial = {"g:0": torch.tensor([3.0, 4.0])}
        current = {"g:0": torch.tensor([0.0, 0.0])}
        out = parameter_drift(initial, current)["g:0"]
        self.assertAlmostEqual(out["initial_l2"], 5.0)
        self.assertAlmostEqual(out["delta_l2"], 5.0)
        self.assertAlmostEqual(out["relative_l2"], 1.0)


if __name__ == "__main__":
    unittest.main()
