import os
import tempfile
import unittest

import torch
import torch.multiprocessing as mp

from model.config import build_config
from model.cumulative_memory import CumulativeMemoryBank, aggregate


def _ddp_worker(rank, init_file, return_path):
    torch.distributed.init_process_group(
        backend="gloo", init_method=f"file://{init_file}",
        world_size=2, rank=rank,
    )
    cfg = build_config("tiny")
    bank = CumulativeMemoryBank(cfg)
    x = torch.tensor([[-1.0], [-1.0]] if rank == 0 else [[1.0], [1.0]])
    x.requires_grad_(True)
    local = aggregate(x)
    global_moments = bank.merge_current_for_ddp(*local)
    n, mu, C, M3, M4 = global_moments
    C.sum().backward()
    result = {
        "n": n.detach(), "mu": mu.detach(), "C": C.detach(),
        "M3": M3.detach(), "M4": M4.detach(), "grad": x.grad,
    }
    torch.save(result, f"{return_path}.rank{rank}")
    torch.distributed.destroy_process_group()


class DDPMemoryTests(unittest.TestCase):
    def test_two_rank_global_moments_and_local_gradient(self):
        with tempfile.TemporaryDirectory(prefix="jepa-ddp-") as d:
            init_file = os.path.join(d, "init")
            return_path = os.path.join(d, "result.pt")
            mp.start_processes(
                _ddp_worker, args=(init_file, return_path), nprocs=2,
                start_method="fork", join=True,
            )
            for rank, expected_grad in ((0, -4.0), (1, 4.0)):
                result = torch.load(f"{return_path}.rank{rank}", weights_only=False)
                self.assertEqual(result["n"].item(), 4.0)
                self.assertAlmostEqual(result["mu"].item(), 0.0, places=5)
                self.assertAlmostEqual(result["C"].item(), 4.0, places=4)
                self.assertAlmostEqual(result["M4"].item(), 4.0, places=4)
                # C 对本 rank 两个样本的梯度非零；其他 rank 不回传到本进程。
                self.assertTrue(torch.isfinite(result["grad"]).all())
                self.assertGreater(result["grad"].abs().sum().item(), 0.0)


def _ddp_empty_rank_worker(rank, init_file, return_path):
    torch.distributed.init_process_group(
        backend="gloo", init_method=f"file://{init_file}", world_size=2, rank=rank)
    cfg = build_config("tiny")
    bank = CumulativeMemoryBank(cfg)
    if rank == 0:
        x = torch.empty(0, 2)
    else:
        x = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    x.requires_grad_(True)
    n, mu, C, M3, M4 = bank.observe("text", "token", x)
    C.sum().backward()
    torch.save({"n": n.detach(), "mu": mu.detach(), "C": C.detach(),
                "grad": x.grad}, f"{return_path}.rank{rank}")
    torch.distributed.destroy_process_group()


class DDPEmptyRankTests(unittest.TestCase):
    def test_empty_rank_does_not_deadlock_and_uses_other_rank_moments(self):
        with tempfile.TemporaryDirectory(prefix="jepa-ddp-empty-") as d:
            init_file = os.path.join(d, "init")
            return_path = os.path.join(d, "result.pt")
            mp.start_processes(
                _ddp_empty_rank_worker, args=(init_file, return_path), nprocs=2,
                start_method="fork", join=True)
            for rank in (0, 1):
                result = torch.load(f"{return_path}.rank{rank}", weights_only=False)
                self.assertEqual(result["n"].item(), 2.0)
                torch.testing.assert_close(result["mu"], torch.zeros(2))
                self.assertAlmostEqual(result["C"][0, 0].item(), 2.0, places=5)
                self.assertIsNotNone(result["grad"])
                self.assertTrue(torch.isfinite(result["grad"]).all())
                if rank == 0:
                    self.assertEqual(result["grad"].abs().sum().item(), 0.0)
                else:
                    self.assertGreater(result["grad"].abs().sum().item(), 0.0)


def _ddp_sequence_worker(rank, init_file, return_path):
    torch.distributed.init_process_group(
        backend="gloo", init_method=f"file://{init_file}", world_size=2, rank=rank)
    from training.losses import token_within_between
    cfg = build_config("tiny", mbar_ema_fast_alpha=0.1, mbar_ema_slow_alpha=0.01)
    bank = CumulativeMemoryBank(cfg)
    value = -2.0 if rank == 0 else 2.0
    tokens = torch.tensor([[[value, 0.0], [value + 1.0, 1.0]]])
    decomp = token_within_between(tokens)
    bank.observe("image", "token", tokens[0],
                 within=(decomp["Cw"], decomp["g"]))
    got = bank.query_sequence_decomposition("image", "token", "window")
    torch.save({k: (v.detach() if torch.is_tensor(v) else v)
                for k, v in got.items()}, f"{return_path}.rank{rank}")
    torch.distributed.destroy_process_group()


class DDPSequenceTests(unittest.TestCase):
    def test_W_G_sum_across_ranks_and_B_contains_between_rank_shift(self):
        with tempfile.TemporaryDirectory(prefix="jepa-ddp-seq-") as d:
            init_file = os.path.join(d, "init")
            return_path = os.path.join(d, "result.pt")
            mp.start_processes(
                _ddp_sequence_worker, args=(init_file, return_path), nprocs=2,
                start_method="fork", join=True)
            for rank in (0, 1):
                result = torch.load(f"{return_path}.rank{rank}", weights_only=False)
                self.assertTrue(result["within_valid"])
                self.assertEqual(result["n"].item(), 4.0)
                self.assertEqual(result["g"].item(), 2.0)
                # 两条序列内部平移不改变 W；组间均值差使 B 非零。
                self.assertAlmostEqual(result["W"][0, 0].item(), 1.0, places=5)
                self.assertGreater(result["B"][0, 0].item(), 1.0)
                torch.testing.assert_close(result["W"] + result["B"], result["C"])


def _ddp_sequence_empty_middle_worker(rank, init_file, return_path):
    torch.distributed.init_process_group(
        backend="gloo", init_method=f"file://{init_file}", world_size=3, rank=rank)
    from training.losses import token_within_between
    bank = CumulativeMemoryBank(build_config("tiny"))
    if rank == 1:
        tokens = torch.empty(0, 2, 2)
    else:
        value = -2.0 if rank == 0 else 2.0
        tokens = torch.tensor([[[value, 0.0], [value + 1.0, 1.0]]])
    decomp = token_within_between(tokens)
    rows = tokens.reshape(-1, 2)
    bank.observe("image", "token", rows,
                 within=(decomp["Cw"], decomp["g"]))
    got = bank.query_sequence_decomposition("image", "token", "window")
    torch.save({"n": got["n"], "g": got["g"], "W": got["W"], "B": got["B"]},
               f"{return_path}.rank{rank}")
    torch.distributed.destroy_process_group()


class DDPSequenceEmptyMiddleTests(unittest.TestCase):
    def test_empty_middle_rank_does_not_erase_accumulated_W_G(self):
        with tempfile.TemporaryDirectory(prefix="jepa-ddp-seq-empty-") as d:
            init_file = os.path.join(d, "init")
            return_path = os.path.join(d, "result.pt")
            mp.start_processes(
                _ddp_sequence_empty_middle_worker, args=(init_file, return_path),
                nprocs=3, start_method="fork", join=True)
            for rank in range(3):
                result = torch.load(f"{return_path}.rank{rank}", weights_only=False)
                self.assertEqual(result["n"].item(), 4.0)
                self.assertEqual(result["g"].item(), 2.0)
                self.assertAlmostEqual(result["W"][0, 0].item(), 1.0, places=5)
                self.assertGreater(result["B"][0, 0].item(), 1.0)


if __name__ == "__main__":
    unittest.main()
