import unittest
from types import SimpleNamespace

import torch

from dev.profile_train_step import restore_memory, snapshot_memory


class TrainStepProfileTests(unittest.TestCase):
    def test_memory_snapshot_round_trip_and_restore_mutates_bank(self):
        bank = SimpleNamespace(_device=torch.device("cpu"), _entries={
            "image/window": {"n": torch.tensor(4.0), "mu": torch.tensor([1.0, 2.0]),
                             "within_valid": True},
        })
        raw = SimpleNamespace(memory_bank=bank)
        snapshot = snapshot_memory(raw)
        bank._entries["image/window"]["n"] = torch.tensor(99.0)
        bank._entries["image/window"]["mu"][0] = 77.0
        bank._entries["image/window"]["within_valid"] = False
        restore_memory(raw, snapshot)
        self.assertTrue(torch.equal(bank._entries["image/window"]["n"],
                                     torch.tensor(4.0)))
        torch.testing.assert_close(bank._entries["image/window"]["mu"],
                                   torch.tensor([1.0, 2.0]))
        self.assertTrue(bank._entries["image/window"]["within_valid"])


if __name__ == "__main__":
    unittest.main()
