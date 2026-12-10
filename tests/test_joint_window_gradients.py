import unittest

import torch

from dev.probe_joint_window_gradients import build_joint_objectives
from model.cumulative_memory import aggregate, spectral_from_moments


class JointWindowObjectiveTests(unittest.TestCase):
    def test_g1_prefix_and_final_are_same_objective(self):
        z = torch.randn(5, 4)
        prefix, final = build_joint_objectives([z], "gauss")
        self.assertTrue(torch.equal(prefix, final))
        p = torch.nn.Parameter(z)
        prefix, final = build_joint_objectives([p], "gauss")
        gp, gf = torch.autograd.grad(prefix, p, retain_graph=True)[0], torch.autograd.grad(final, p)[0]
        self.assertTrue(torch.equal(gp, gf))

    def test_final_objective_matches_direct_pooled_for_multiple_blocks(self):
        rows = [torch.randn(3, 4), torch.randn(5, 4)]
        leaves = [torch.nn.Parameter(x) for x in rows]
        _prefix, final = build_joint_objectives(leaves, "gauss")
        n, _mu, C, _m3, _m4 = aggregate(torch.cat(leaves))
        direct = spectral_from_moments(n, C, "gauss")
        self.assertLess(abs(float(final.detach()) - float(direct.detach())), 1e-6)
        grads = torch.autograd.grad(final, leaves)
        expected = torch.autograd.grad(direct, leaves)
        for got, want in zip(grads, expected):
            self.assertLess(float((got - want).abs().max()), 1e-5)


if __name__ == "__main__":
    unittest.main()
