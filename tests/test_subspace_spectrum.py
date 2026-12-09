import unittest

import torch

from dev.probe_subspace_spectrum import (
    centered_rows,
    orthogonal_projections,
    spectrum_record,
)


class SubspaceGeometryTests(unittest.TestCase):
    def test_projection_qr_is_deterministic_and_orthonormal(self):
        p = orthogonal_projections(16, [4], [11801])[(4, 11801)]
        p2 = orthogonal_projections(16, [4], [11801])[(4, 11801)]
        self.assertEqual(p.dtype, torch.float64)
        torch.testing.assert_close(p, p2)
        torch.testing.assert_close(p.t() @ p, torch.eye(4, dtype=torch.float64))
        other = orthogonal_projections(16, [4], [11802])[(4, 11802)]
        self.assertFalse(torch.allclose(p, other))
        with self.assertRaises(ValueError):
            orthogonal_projections(4, [5], [1])

    def test_centering_units_and_rank_caps(self):
        seq = [torch.arange(12, dtype=torch.float32).reshape(3, 4),
               torch.arange(16, dtype=torch.float32).reshape(4, 4) + 7]
        rows, n, cap = centered_rows(seq, "token_global")
        self.assertEqual((n, cap), (7, 6))
        self.assertEqual(rows.shape, (7, 4))
        torch.testing.assert_close(rows.mean(0), torch.zeros(4), atol=1e-5, rtol=0)

        rows, n, cap = centered_rows(seq, "token_within")
        self.assertEqual((n, cap), (7, 5))
        for part in (rows[:3], rows[3:]):
            torch.testing.assert_close(part.mean(0), torch.zeros(4), atol=1e-5, rtol=0)

        rows, n, cap = centered_rows(seq, "sequence_mean")
        self.assertEqual((n, cap), (2, 1))
        self.assertEqual(rows.shape, (2, 4))
        torch.testing.assert_close(rows.mean(0), torch.zeros(4), atol=1e-5, rtol=0)

    def test_zero_trace_and_singleton_are_invalid_not_healthy(self):
        rows = torch.zeros(1, 4)
        record = spectrum_record(rows, n=1, rank_cap=0)
        self.assertFalse(record["valid"])
        self.assertIsNone(record["pr"])
        self.assertIsNone(record["rank99"])
        self.assertEqual(record["rank_cap"], 0)

    def test_projected_rank_and_pr_use_projected_dimension(self):
        gen = torch.Generator().manual_seed(7)
        rows = torch.randn(8, 16, generator=gen, dtype=torch.float64)
        rows = rows - rows.mean(0, keepdim=True)
        p = orthogonal_projections(16, [4], [11801])[(4, 11801)]
        # Projection is applied inside spectrum_record; fp32 rows must not
        # require callers to manually cast the float64 QR matrix.
        record = spectrum_record(rows.float(), n=8, rank_cap=7, projection=p)
        self.assertTrue(record["valid"])
        self.assertEqual(record["dim"], 4)
        self.assertLessEqual(record["rank99"], 4)
        self.assertGreater(record["pr"], 0)
        self.assertLessEqual(record["pr"], 4)


if __name__ == "__main__":
    unittest.main()
