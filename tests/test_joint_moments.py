import unittest

import torch

from model.joint_moments import (
    JointCrossMoments,
    aggregate_joint,
    ema_merge_joint,
    merge_joint,
)


class JointMomentTests(unittest.TestCase):
    def assertMomentsClose(self, got, expected, tol=1e-5):
        for key in ("n", "mu_i", "mu_t", "c_ii", "c_it", "c_tt"):
            torch.testing.assert_close(getattr(got, key), getattr(expected, key),
                                       rtol=tol, atol=tol)

    def test_known_asymmetric_cross_moment_and_covariance(self):
        # Three deliberately paired rows; dI=2, dT=3 (not a square Gram).
        image = torch.tensor([[1.0, 0.0], [2.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
        text = torch.tensor([[0.0, 1.0, 2.0], [2.0, 1.0, 0.0], [4.0, 3.0, 2.0]],
                            dtype=torch.float64)
        m = aggregate_joint(image, text)
        self.assertEqual(m.c_it.shape, (2, 3))
        self.assertEqual(float(m.n), 3.0)
        torch.testing.assert_close(m.mu_i, torch.tensor([2.0, 2.0]))
        torch.testing.assert_close(m.mu_t, torch.tensor([2.0, 5 / 3, 4 / 3]))
        # Centered I rows [-1,-2],[0,0],[1,2]; T rows [-2,-2/3,2/3], ...
        expected_it = torch.tensor([[4.0, 2.0, 0.0],
                                    [8.0, 4.0, 0.0]])
        torch.testing.assert_close(m.c_it, expected_it)
        raw_it = image.float().t() @ text.float() - 3.0 * m.mu_i[:, None] * m.mu_t[None, :]
        torch.testing.assert_close(m.c_it, raw_it)
        self.assertAlmostEqual(float((m.c_it / m.n)[0, 0]), 4.0 / 3.0, places=6)
        # The accumulator intentionally stores fp32 even for fp64 inputs; check
        # PSD on the direct fp64 centered Gram so eigvalsh roundoff is not mistaken
        # for a wrong cross moment (stored-moment equality is checked above).
        ci64 = image - image.mean(dim=0)
        ct64 = text - text.mean(dim=0)
        joint64 = torch.cat([
            torch.cat([ci64.t() @ ci64, ci64.t() @ ct64], dim=1),
            torch.cat([ct64.t() @ ci64, ct64.t() @ ct64], dim=1),
        ], dim=0)
        self.assertGreaterEqual(float(torch.linalg.eigvalsh(joint64).min()), -1e-10)

    def test_empty_and_singleton_do_not_invent_covariance(self):
        empty = aggregate_joint(torch.empty(0, 2), torch.empty(0, 3))
        self.assertEqual(float(empty.n), 0.0)
        self.assertEqual(empty.c_it.shape, (2, 3))
        self.assertEqual(float(empty.c_it.abs().sum()), 0.0)
        self.assertEqual(empty.mu_i.shape, (2,))
        self.assertEqual(empty.mu_t.shape, (3,))
        nonempty = aggregate_joint(torch.randn(3, 2), torch.randn(3, 3))
        self.assertMomentsClose(merge_joint(empty, nonempty), nonempty)
        self.assertMomentsClose(merge_joint(nonempty, empty), nonempty)
        singleton = aggregate_joint(torch.tensor([[3.0, 4.0]]),
                                   torch.tensor([[1.0, 2.0, 5.0]]))
        self.assertEqual(float(singleton.n), 1.0)
        self.assertEqual(float(singleton.c_ii.abs().sum()), 0.0)
        self.assertEqual(float(singleton.c_it.abs().sum()), 0.0)
        self.assertEqual(float(singleton.c_tt.abs().sum()), 0.0)

    def test_reject_unpaired_cartesian_product_and_bad_shapes(self):
        with self.assertRaises(ValueError):
            aggregate_joint(torch.randn(4, 16, 2), torch.randn(4, 7, 3))
        with self.assertRaises(ValueError):
            aggregate_joint(torch.randn(4, 2), torch.randn(5, 3))
        with self.assertRaises(ValueError):
            aggregate_joint(torch.randn(4), torch.randn(4, 3))

    def test_exact_chan_merge_equals_direct_and_is_order_independent(self):
        torch.manual_seed(9301)
        image = torch.randn(11, 2)
        text = torch.randn(11, 3)
        whole = aggregate_joint(image, text)
        for split in (1, 4, 10):
            a = aggregate_joint(image[:split], text[:split])
            b = aggregate_joint(image[split:], text[split:])
            merged = merge_joint(a, b)
            self.assertMomentsClose(merged, whole)
            reverse = merge_joint(b, a)
            self.assertMomentsClose(reverse, whole)

    def test_b1_g4_four_microbatch_accumulation(self):
        torch.manual_seed(9302)
        image = torch.randn(4, 1, 2)
        text = torch.randn(4, 1, 3)
        blocks = [aggregate_joint(image[k], text[k]) for k in range(4)]
        self.assertTrue(all(float(b.n) == 1.0 and float(b.c_it.abs().sum()) == 0.0
                            for b in blocks))
        window = JointCrossMoments.empty(2, 3)
        for block in blocks:
            window = merge_joint(window, block)
        direct = aggregate_joint(image.reshape(4, 2), text.reshape(4, 3))
        self.assertMomentsClose(window, direct)
        self.assertEqual(float(window.n), 4.0)
        self.assertGreater(float(window.c_it.abs().sum()), 0.0)

    def test_ema_matches_weighted_chan_formula_and_alpha_one(self):
        torch.manual_seed(9303)
        old = aggregate_joint(torch.randn(6, 2), torch.randn(6, 3))
        new = aggregate_joint(torch.randn(3, 2), torch.randn(3, 3))
        alpha = 0.25
        got = ema_merge_joint(old, new, alpha)
        wa, wb = 1.0 - alpha, alpha
        n = wa * old.n + wb * new.n
        di = old.mu_i - new.mu_i
        dt = old.mu_t - new.mu_t
        between = wa * wb * old.n * new.n / n
        expected = JointCrossMoments(
            n=n,
            mu_i=(wa * old.n * old.mu_i + wb * new.n * new.mu_i) / n,
            mu_t=(wa * old.n * old.mu_t + wb * new.n * new.mu_t) / n,
            c_ii=wa * old.c_ii + wb * new.c_ii
            + between * di[:, None] * di[None, :],
            c_it=wa * old.c_it + wb * new.c_it
            + between * di[:, None] * dt[None, :],
            c_tt=wa * old.c_tt + wb * new.c_tt
            + between * dt[:, None] * dt[None, :],
        )
        self.assertMomentsClose(got, expected)
        self.assertMomentsClose(ema_merge_joint(old, new, 1.0), new)
        empty = JointCrossMoments.empty(2, 3)
        self.assertMomentsClose(ema_merge_joint(empty, new, 0.1), new)
        with self.assertRaises(ValueError):
            ema_merge_joint(old, new, 0.0)

    def test_history_detach_only_blocks_old_gradient(self):
        old_i = torch.randn(5, 2, requires_grad=True)
        old_t = torch.randn(5, 3, requires_grad=True)
        new_i = torch.randn(4, 2, requires_grad=True)
        new_t = torch.randn(4, 3, requires_grad=True)
        old = aggregate_joint(old_i, old_t)
        new = aggregate_joint(new_i, new_t)
        out = ema_merge_joint(old, new, 0.4, detach_old=True)
        out.c_it.sum().backward()
        self.assertIsNone(old_i.grad)
        self.assertIsNone(old_t.grad)
        self.assertIsNotNone(new_i.grad)
        self.assertIsNotNone(new_t.grad)
        self.assertTrue(torch.isfinite(new_i.grad).all())
        self.assertTrue(torch.isfinite(new_t.grad).all())

    def test_exact_merge_current_gradient_is_finite(self):
        a = aggregate_joint(torch.randn(3, 2), torch.randn(3, 3)).detach()
        xi = torch.randn(4, 2, requires_grad=True)
        xt = torch.randn(4, 3, requires_grad=True)
        b = aggregate_joint(xi, xt)
        merged = merge_joint(a, b)
        loss = (merged.c_it ** 2).sum() + merged.c_ii.trace() + merged.c_tt.trace()
        loss.backward()
        self.assertTrue(torch.isfinite(xi.grad).all())
        self.assertTrue(torch.isfinite(xt.grad).all())

    def test_ema_empty_new_block_preserves_old_mean_for_small_weighted_n(self):
        old = aggregate_joint(torch.tensor([[2.0, 0.0], [4.0, 2.0]]),
                              torch.tensor([[1.0, 0.0, 2.0], [3.0, 2.0, 4.0]]))
        empty = JointCrossMoments.empty(2, 3)
        # alpha=0.9 -> n=0.2 (<1); clamping denominator to 1 would halve mu.
        out = ema_merge_joint(old, empty, 0.9)
        self.assertAlmostEqual(float(out.n), 0.2, places=6)
        torch.testing.assert_close(out.mu_i, old.mu_i)
        torch.testing.assert_close(out.mu_t, old.mu_t)
        self.assertAlmostEqual(float(out.c_it.sum()), 0.1 * float(old.c_it.sum()), places=5)

    def test_pooled_b1_ema_multiple_steps_uses_mean_shift(self):
        torch.manual_seed(9304)
        memory = JointCrossMoments.empty(2, 3)
        rows_i = torch.randn(6, 2)
        rows_t = torch.randn(6, 3)
        for k in range(6):
            block = aggregate_joint(rows_i[k:k + 1], rows_t[k:k + 1])
            self.assertEqual(float(block.c_it.abs().sum()), 0.0)
            memory = ema_merge_joint(memory, block, 0.5)
        self.assertGreater(float(memory.n), 0.0)
        self.assertGreater(float(memory.c_it.abs().sum()), 0.0)
        self.assertTrue(torch.isfinite(memory.c_it).all())

    def test_state_dict_roundtrip_and_device_move(self):
        m = aggregate_joint(torch.randn(5, 2), torch.randn(5, 3))
        state = m.state_dict()
        restored = JointCrossMoments.load_state_dict(state)
        self.assertMomentsClose(restored, m, tol=0)
        self.assertEqual(set(state), {"n", "mu_i", "mu_t", "c_ii", "c_it", "c_tt"})
        with self.assertRaises(ValueError):
            JointCrossMoments.load_state_dict({"n": state["n"]})


if __name__ == "__main__":
    unittest.main()
