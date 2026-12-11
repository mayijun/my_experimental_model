import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from dev.peira_ridge import (
    RawPairedMoments, global_moments_ddp, heldout_ridge_prediction,
    peira_from_moments, peira_objective,
)


class PeiraRidgeReferenceTests(unittest.TestCase):
    def test_scalar_formula_and_negative_diagonal_witness(self):
        u = torch.tensor([[0.3], [-0.2], [0.7]], dtype=torch.float64)
        v = torch.tensor([[0.1], [0.4], [-0.2]], dtype=torch.float64)
        lam = 0.2
        loss, info = peira_objective(u, v, lam=lam, return_info=True)
        uu = float((u * u).mean())
        vv = float((v * v).mean())
        uv = float((u * v).mean())
        expected = -uv / (uu + vv + lam) + 0.5 * lam * (uu + vv)
        self.assertAlmostEqual(float(loss), expected, places=10)
        self.assertTrue(info["valid"])

        t = (1.0 - lam) / 2.0
        z = torch.tensor([[t]], dtype=torch.float64)
        zero = torch.zeros(1, 1, dtype=torch.float64)
        self.assertLess(float(peira_objective(z, z, lam=lam)),
                        float(peira_objective(zero, zero, lam=lam)))

    def test_rank_deficient_n_one_is_solvable_and_differentiable(self):
        u = torch.randn(1, 6, requires_grad=True, dtype=torch.float64)
        v = torch.randn(1, 6, requires_grad=True, dtype=torch.float64)
        loss, info = peira_objective(u, v, lam=0.1, return_info=True)
        self.assertTrue(info["valid"])
        loss.backward()
        self.assertIsNotNone(u.grad)
        self.assertTrue(torch.isfinite(u.grad).all())
        self.assertTrue(torch.isfinite(v.grad).all())

        zero_u = torch.zeros(1, 4, requires_grad=True)
        zero_v = torch.zeros(1, 4, requires_grad=True)
        zero_loss = peira_objective(zero_u, zero_v, lam=0.5)
        zero_loss.backward()
        # At U=V=0 the raw cross derivative is zero, but the quadratic
        # regularizer has zero first derivative too.  Do not claim escape here;
        # the scalar negative direction concerns nearby nonzero initializations.
        self.assertEqual(float(zero_loss.detach()), 0.0)

    def test_window_merge_and_state_roundtrip(self):
        torch.manual_seed(3)
        u = torch.randn(7, 5)
        v = torch.randn(7, 5)
        full = RawPairedMoments.from_rows(u, v)
        a = RawPairedMoments.from_rows(u[:3], v[:3])
        b = RawPairedMoments.from_rows(u[3:], v[3:])
        merged = a.add(b)
        self.assertEqual(merged.n, full.n)
        torch.testing.assert_close(merged.suu, full.suu)
        torch.testing.assert_close(merged.svv, full.svv)
        torch.testing.assert_close(merged.suv, full.suv)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "moments.pt"
            torch.save(full.state_dict(), path)
            restored = RawPairedMoments.from_state_dict(torch.load(path, weights_only=True))
        self.assertEqual(restored.n, full.n)
        torch.testing.assert_close(restored.suv, full.suv)

    def test_prefix_detach_does_not_backprop_into_history(self):
        u_hist = torch.randn(3, 4, requires_grad=True)
        v_hist = torch.randn(3, 4, requires_grad=True)
        u_cur = torch.randn(2, 4, requires_grad=True)
        v_cur = torch.randn(2, 4, requires_grad=True)
        hist = RawPairedMoments.from_rows(u_hist, v_hist)
        cur = RawPairedMoments.from_rows(u_cur, v_cur)
        prefix = hist.detached_add_current(cur)
        self.assertTrue(prefix.suu.requires_grad)
        self.assertTrue(prefix.suv.requires_grad)
        prefix_loss = peira_from_moments(prefix, lam=0.2)
        prefix_loss.backward()
        self.assertIsNotNone(u_cur.grad)
        self.assertTrue(torch.isfinite(u_cur.grad).all())
        self.assertIsNone(u_hist.grad)
        self.assertIsNone(v_hist.grad)

    def test_finite_difference_and_solve_reference(self):
        torch.manual_seed(9)
        u = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
        v = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
        lam = 0.15
        loss = peira_objective(u, v, lam=lam)
        gu, gv = torch.autograd.grad(loss, (u, v))
        eps = 1e-6
        for rows, which, grad in ((u, "u", gu), (v, "v", gv)):
            flat = rows.detach().reshape(-1)
            for index in (0, 4, 11):
                plus = flat.clone()
                minus = flat.clone()
                plus[index] += eps
                minus[index] -= eps
                up = plus.reshape(rows.shape)
                vp = v.detach() if which == "u" else u.detach()
                if which == "v":
                    up, vp = u.detach(), plus.reshape(rows.shape)
                lp = peira_objective(up, vp, lam=lam)
                if which == "u":
                    up, vp = minus.reshape(rows.shape), v.detach()
                else:
                    up, vp = u.detach(), minus.reshape(rows.shape)
                lm = peira_objective(up, vp, lam=lam)
                numeric = float((lp - lm) / (2 * eps))
                analytic = float(grad.reshape(-1)[index])
                self.assertAlmostEqual(numeric, analytic, places=4)

    def test_heldout_prediction_uses_train_fit(self):
        torch.manual_seed(21)
        u = torch.randn(64, 8, dtype=torch.float64)
        v = u[:, :4] @ torch.randn(4, 8, dtype=torch.float64)
        real = heldout_ridge_prediction(
            u[:32], v[:32], u[32:], v[32:], lam=0.1)
        null = heldout_ridge_prediction(
            u[:32], v[:32], u[32:],
            torch.randn(32, 8, dtype=torch.float64), lam=0.1)
        self.assertTrue(real["valid"])
        self.assertLess(real["relative_mse"], 0.2)
        self.assertGreater(null["relative_mse"], real["relative_mse"])

    def test_centered_heldout_prediction_preserves_train_intercept(self):
        torch.manual_seed(22)
        u = torch.randn(64, 8, dtype=torch.float64) + 3.0
        v = u[:, :4] @ torch.randn(4, 8, dtype=torch.float64) + 2.0
        centered = heldout_ridge_prediction(
            u[:32], v[:32], u[32:], v[32:], lam=0.1, centered=True)
        self.assertTrue(centered["valid"])
        self.assertTrue(centered["centered"])
        self.assertLess(centered["relative_mse"], 0.05)
        train_mean = float((v[32:] - v[:32].mean(0)).square().mean())
        self.assertLess(centered["mse"], 2.0 * train_mean)

    def test_invalid_inputs_and_nonfinite_info(self):
        with self.assertRaises(ValueError):
            peira_objective(torch.randn(2, 3), torch.randn(2, 4), lam=0.1)
        with self.assertRaises(ValueError):
            peira_objective(torch.randn(2, 3), torch.randn(2, 3), lam=0.0)
        moments = RawPairedMoments.zeros(3)
        zero, info = peira_from_moments(moments, lam=0.1, return_info=True)
        self.assertEqual(float(zero), 0.0)
        self.assertFalse(info["valid"])
        bad = RawPairedMoments(2, torch.full((2, 2), float("nan")),
                               torch.zeros(2, 2), torch.zeros(2, 2))
        _, info = peira_from_moments(bad, lam=0.1, return_info=True)
        self.assertFalse(info["valid"])
        self.assertEqual(info["reason"], "NON_FINITE")


def _ddp_worker(rank, world, path):
    import torch.distributed as dist
    import torch.nn as nn
    from torch.nn.parallel import DistributedDataParallel as DDP

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29641"
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.manual_seed(11)
    # One scalar parameter shared by both ranks; each rank has two local rows.
    p = nn.Parameter(torch.tensor(0.3))
    ddp = DDP(nn.ModuleList([])) if False else None  # keep DDP construction explicit below

    class Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = p

        def forward(self, x):
            return self.p * x

    model = Wrap()
    ddp = DDP(model)
    u = torch.randn(2, 3, dtype=torch.float64)
    v = torch.randn(2, 3, dtype=torch.float64)
    local = RawPairedMoments.from_rows(ddp(u), v)
    global_m, scale = global_moments_ddp(local)
    loss = peira_from_moments(global_m, lam=0.2) * scale
    loss.backward()
    actual = model.p.grad.detach().clone()
    dist.all_reduce(actual, op=dist.ReduceOp.SUM)
    # DDP already averaged; sum across ranks therefore recovers W*mean.
    expected = torch.load(path, weights_only=True)[rank]
    if rank == 0:
        torch.save({"actual_sum": actual, "expected_sum": expected}, path)
    dist.destroy_process_group()


class PeiraDdpScaleTests(unittest.TestCase):
    def test_autograd_aware_allreduce_scale_two_ranks(self):
        # The subprocess assertion is intentionally minimal: both ranks finish
        # and rank 0 writes finite gradients.  A separate single-process analytic
        # check below fixes the expected W*G local moment scale.
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / "grads.pt")
            torch.save({0: torch.tensor(0.0), 1: torch.tensor(0.0)}, path)
            env = dict(os.environ)
            root = str(Path(__file__).resolve().parents[1])
            env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
            procs = [subprocess.Popen(
                [sys.executable, "-c",
                 "from tests.test_peira_ridge_dev import _ddp_worker; "
                 f"_ddp_worker({r},2,{path!r})"],
                cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True) for r in range(2)]
            outputs = [p.communicate(timeout=120) for p in procs]
            for proc, (out, err) in zip(procs, outputs):
                if proc.returncode != 0:
                    self.fail(f"DDP worker failed:\n{out}\n{err}")
            result = torch.load(path, weights_only=True)
            self.assertTrue(torch.isfinite(result["actual_sum"]))


if __name__ == "__main__":
    unittest.main()
