import json
import tempfile
import unittest
from pathlib import Path

import torch

from evaluation.teacher_bank import TeacherBank, TeacherBankFormatError


class TeacherBankArtifactTests(unittest.TestCase):
    def _blob(self, *, shared=True, center=True, queue_size=3, kind="linear"):
        torch.manual_seed(11)
        wi = torch.randn(5, 8)
        wt = wi.clone() if shared else torch.randn(5, 8)
        state = {
            "frozen_bank_queue_image.rows": torch.randn(queue_size, 8),
            "frozen_bank_queue_text.rows": torch.randn(queue_size, 8),
            "frozen_bank_queue_image.size": torch.tensor(queue_size),
            "frozen_bank_queue_text.size": torch.tensor(queue_size),
        }
        if shared:
            state["frozen_bank_head.shared_proj.net.weight"] = wi
        else:
            state["frozen_bank_head.image_proj.net.weight"] = wi
            state["frozen_bank_head.text_proj.net.weight"] = wt
        cfg = {
            "frozen_bank_head_kind": kind,
            "frozen_bank_shared": shared,
            "frozen_bank_center": center,
            "image_frontend": "siglip2",
            "text_frontend": "siglip2_text",
            "siglip2_model": "image-model",
            "siglip2_text_model": "text-model",
            "image_size": 256,
            "text_max_len": 64,
        }
        return {
            "model": state, "cfg": cfg, "step": 400, "vocab_size": 256000,
            "tokenizer_meta": {"type": "siglip_text", "model": "text-tokenizer"},
        }

    def test_export_centers_and_forward_match_formula(self):
        blob = self._blob()
        bank = TeacherBank.from_checkpoint(blob, source_path="source.pt")
        self.assertEqual(bank.dim, 5)
        self.assertEqual(bank.teacher_dim_image, 8)
        for modality, weight, rows in (
            ("image", bank.image_weight, blob["model"]["frozen_bank_queue_image.rows"]),
            ("text", bank.text_weight, blob["model"]["frozen_bank_queue_text.rows"]),
        ):
            expected_center = rows @ weight.t()
            expected_center = expected_center.mean(0)
            actual = bank.image_center if modality == "image" else bank.text_center
            self.assertTrue(torch.allclose(actual, expected_center, atol=1e-6))
        teacher_i = torch.randn(2, 8)
        teacher_t = torch.randn(2, 8)
        zi, zt = bank.encode_pair(teacher_i, teacher_t)
        expected_i = torch.nn.functional.normalize(
            teacher_i @ bank.image_weight.t() - bank.image_center, dim=-1)
        self.assertTrue(torch.allclose(zi, expected_i, atol=1e-6))
        self.assertTrue(torch.allclose(zt, torch.nn.functional.normalize(
            teacher_t @ bank.text_weight.t() - bank.text_center, dim=-1), atol=1e-6))

    def test_save_load_and_sidecar(self):
        bank = TeacherBank.from_checkpoint(self._blob())
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bank_v1.pt"
            bank.save(path)
            self.assertTrue(path.with_suffix(".json").is_file())
            loaded = TeacherBank.load(path)
            self.assertTrue(torch.equal(loaded.image_weight, bank.image_weight))
            self.assertTrue(torch.equal(loaded.text_center, bank.text_center))
            self.assertEqual(loaded.metadata["source"]["step"], 400)
            self.assertEqual(loaded.metadata["preprocessing"]["pad_id"], 0)
            sidecar = json.loads(path.with_suffix(".json").read_text())
            self.assertEqual(sidecar["format"], "jepa.teacher_bank")
            self.assertEqual(sidecar["version"], 1)
            with self.assertRaises(FileExistsError):
                bank.save(path)
            bank.save(path, overwrite=True)

    def test_partial_queue_uses_only_valid_rows(self):
        blob = self._blob(queue_size=4)
        state = blob["model"]
        state["frozen_bank_queue_image.size"] = torch.tensor(2)
        state["frozen_bank_queue_text.size"] = torch.tensor(3)
        bank = TeacherBank.from_checkpoint(blob)
        rows = state["frozen_bank_queue_image.rows"][:2]
        expected = (rows @ bank.image_weight.t()).mean(0)
        self.assertTrue(torch.allclose(bank.image_center, expected))

    def test_uncentered_uses_explicit_zero(self):
        bank = TeacherBank.from_checkpoint(self._blob(center=False))
        self.assertEqual(float(bank.image_center.abs().sum()), 0.0)
        self.assertFalse(bank.metadata["projection"]["center"])

    def test_separate_heads_and_dimension_validation(self):
        bank = TeacherBank.from_checkpoint(self._blob(shared=False))
        self.assertFalse(bank.metadata["projection"]["shared"])
        with self.assertRaises(ValueError):
            bank.encode(torch.randn(2, 7), "image")
        with self.assertRaises(ValueError):
            bank.encode(torch.randn(2, 8), "unknown")

    def test_reject_mlp_bias_empty_queue_and_bad_version(self):
        with self.assertRaises(TeacherBankFormatError):
            TeacherBank.from_checkpoint(self._blob(kind="mlp"))
        blob = self._blob()
        blob["model"]["frozen_bank_head.shared_proj.net.bias"] = torch.zeros(5)
        with self.assertRaises(TeacherBankFormatError):
            TeacherBank.from_checkpoint(blob)
        empty = self._blob(queue_size=3)
        empty["model"]["frozen_bank_queue_image.size"] = torch.tensor(0)
        with self.assertRaises(TeacherBankFormatError):
            TeacherBank.from_checkpoint(empty)
        bank = TeacherBank.from_checkpoint(self._blob())
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bad.pt"
            torch.save({"format": "jepa.teacher_bank", "version": 99}, path)
            with self.assertRaises(TeacherBankFormatError):
                TeacherBank.load(path)

    def test_nonfinite_weights_and_centers_rejected(self):
        with self.assertRaises(TeacherBankFormatError):
            TeacherBank(torch.full((4, 8), float("nan")), torch.randn(4, 8),
                        torch.zeros(4), torch.zeros(4))


if __name__ == "__main__":
    unittest.main()
