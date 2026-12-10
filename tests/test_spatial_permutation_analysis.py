import unittest

from dev.analyze_spatial_permutation import compare


def _record(index, ce, rank):
    own = ce[index]
    other = sum(ce[j] for j in range(len(ce)) if j != index) / (len(ce) - 1)
    return {"index": index, "modes": {"context": {
        "ce": ce, "own": own, "other_mean": other,
        "other_minus_own": other - own,
        "own_rank_zero_best": rank, "top1": rank == 0}}}


def _data(permuted=False):
    records = []
    for i in range(3):
        ce = [5.0 + 0.1 * j for j in range(3)]
        rank = sorted(range(3), key=lambda j: ce[j]).index(i)
        if permuted and i == 1:
            ce[1] -= 0.2
            rank = 0
        records.append(_record(i, ce, rank))
    return {"skip": 0, "candidates": 3, "records": records,
            "decoder_valid": True, "decoder_fp32_only": False,
            "patch_grid": 16, "spatial_seed_rule": "test",
            "image_spatial_permute": "own" if permuted else "none"}


class SpatialPermutationAnalysisTests(unittest.TestCase):
    def test_paired_own_diagonal_and_rank_change(self):
        result = compare(_data(), _data(permuted=True))
        group = result["groups"]["context"]
        self.assertEqual(group["n"], 3)
        self.assertEqual(group["own_cell_changed_count"], 1)
        self.assertEqual(group["own_cell_unchanged_count"], 2)
        self.assertAlmostEqual(group["delta_own_ce_mean"], -0.2 / 3)
        self.assertEqual(group["rank_better_count"], 1)
        self.assertEqual(group["rows"][1]["changed_candidate_columns"], [1])
        self.assertEqual(group["rows"][0]["changed_candidate_columns"], [])

    def test_rejects_index_mismatch(self):
        a = _data()
        b = _data(permuted=True)
        b["records"][0]["index"] = 99
        with self.assertRaises(AssertionError):
            compare(a, b)


if __name__ == "__main__":
    unittest.main()
