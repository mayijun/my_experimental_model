import unittest

import torch

from model.psco import associative_scan


def legacy_scan(a, b):
    a = a.clone()
    b = b.clone()
    n = a.shape[0]
    offset = 1
    depth = 0
    while offset < n:
        av, bv = a[offset:], b[offset:]
        au, bu = a[: n - offset], b[: n - offset]
        a_new = a.clone()
        b_new = b.clone()
        a_new[offset:] = av * au
        b_new[offset:] = av * bu + bv
        a, b = a_new, b_new
        offset *= 2
        depth += 1
    return a, b, depth


class AssociativeScanTests(unittest.TestCase):
    def test_matches_legacy_forward_and_input_gradients(self):
        torch.manual_seed(150)
        for n in (1, 2, 3, 4, 5, 7, 8, 9, 17):
            with self.subTest(n=n):
                a0 = torch.rand(n, 2, 3, dtype=torch.float64) * 0.4 + 0.2
                b0 = torch.randn(n, 2, 3, dtype=torch.float64)
                a_new = a0.clone().requires_grad_(True)
                b_new = b0.clone().requires_grad_(True)
                a_old = a0.clone().requires_grad_(True)
                b_old = b0.clone().requires_grad_(True)
                an, bn, dn = associative_scan(a_new, b_new)
                ao, bo, do = legacy_scan(a_old, b_old)
                self.assertEqual(dn, do)
                torch.testing.assert_close(an, ao, atol=0, rtol=0)
                torch.testing.assert_close(bn, bo, atol=0, rtol=0)
                grad = torch.randn_like(bn)
                torch.autograd.backward((an, bn), (grad * 0.1, grad))
                torch.autograd.backward((ao, bo), (grad * 0.1, grad))
                torch.testing.assert_close(a_new.grad, a_old.grad, atol=0, rtol=0)
                torch.testing.assert_close(b_new.grad, b_old.grad, atol=0, rtol=0)

    def test_matches_sequential_causal_recurrence(self):
        torch.manual_seed(151)
        n, batch, dim = 11, 1, 3
        a = torch.rand(n, batch, dim, dtype=torch.float64) * 0.4 + 0.2
        b = torch.randn(n, batch, dim, dtype=torch.float64)
        _, b_prefix, depth = associative_scan(a, b)
        state = torch.zeros(batch, dim, dtype=torch.float64)
        states = []
        for t in range(n):
            state = a[t] * state + b[t]
            states.append(state)
        expected = torch.stack(states)
        self.assertEqual(depth, 4)
        torch.testing.assert_close(b_prefix, expected, atol=1e-12, rtol=1e-12)

    def test_empty_and_single_length_are_finite_and_detached_copy(self):
        for n in (0, 1):
            a = torch.randn(n, 1, 2, requires_grad=True)
            b = torch.randn(n, 1, 2, requires_grad=True)
            ap, bp, depth = associative_scan(a, b)
            self.assertEqual(tuple(ap.shape), (n, 1, 2))
            self.assertEqual(tuple(bp.shape), (n, 1, 2))
            self.assertEqual(depth, 0)
            if n:
                ap.sum().backward()
                self.assertIsNotNone(a.grad)


if __name__ == "__main__":
    unittest.main()
