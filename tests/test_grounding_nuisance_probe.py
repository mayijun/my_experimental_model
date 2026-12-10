import unittest

import torch

from dev.probe_image_attribute_readout import auroc
from dev.probe_grounding_nuisance import (
    applicability,
    derangement,
    flip_patch_indices,
    make_query_ids,
    rank_from_other,
    representation_metrics,
    transform_image,
)


class GroundingNuisanceTests(unittest.TestCase):
    def test_photometric_and_jpeg_transforms_keep_shape_range(self):
        image = torch.rand(3, 32, 32)
        for name in ("identity_repeat", "brightness", "contrast",
                     "saturation", "jpeg75", "flip", "patch_shuffle"):
            out = transform_image(image, name, grid=2)
            self.assertEqual(out.shape, image.shape, name)
            self.assertTrue(torch.isfinite(out).all(), name)
            self.assertGreaterEqual(float(out.min()), 0.0, name)
            self.assertLessEqual(float(out.max()), 1.0, name)

    def test_flip_patch_mapping_is_an_involution(self):
        for grid in (2, 4, 16):
            idx = flip_patch_indices(grid)
            self.assertEqual(idx.numel(), grid * grid)
            self.assertTrue(torch.equal(idx[idx], torch.arange(grid * grid)))
        # Patch-constant input isolates position permutation; a real flip also
        # mirrors pixels inside each patch, so arbitrary pixels are not equal
        # after only patch reordering.
        values = torch.arange(4, dtype=torch.float32).reshape(1, 1, 2, 2)
        image = torch.zeros(3, 4, 4)
        for gy in range(2):
            for gx in range(2):
                image[:, gy * 2:(gy + 1) * 2, gx * 2:(gx + 1) * 2] = values[0, 0, gy, gx]
        flipped = transform_image(image, "flip")
        idx = flip_patch_indices(2)
        patches = image.reshape(3, 2, 2, 2, 2).permute(1, 3, 0, 2, 4).reshape(4, 3, 2, 2)
        got = flipped.reshape(3, 2, 2, 2, 2).permute(1, 3, 0, 2, 4).reshape(4, 3, 2, 2)
        torch.testing.assert_close(got, patches[idx])

    def test_applicability_excludes_explicit_dependencies(self):
        self.assertEqual(applicability("saturation", "a red car")[0], "excluded")
        self.assertEqual(applicability("brightness", "a dark street")[0], "excluded")
        self.assertEqual(applicability("flip", "the man on the left")[0], "excluded")
        self.assertEqual(applicability("jpeg75", "a sign with letters")[0], "uncertain")
        self.assertEqual(applicability("saturation", "a dog runs")[0], "applicable")
        self.assertEqual(applicability("patch_shuffle", "a dog runs")[0], "control")

    def test_representation_alignment_and_shape_guard(self):
        base = torch.randn(1, 4, 3)
        idx = torch.tensor([1, 0, 3, 2])
        variant = base[:, idx].clone()
        aligned = representation_metrics(base, variant, align_indices=idx)
        self.assertEqual(aligned["status"], "OK")
        self.assertLess(aligned["relative_rms"], 1e-6)
        with self.assertRaises(ValueError):
            representation_metrics(base, torch.randn(1, 5, 3))

    def test_rank_ties_and_derangement(self):
        # Strictly lower CE ranks ahead; ties do not beat own.
        self.assertEqual(rank_from_other(2.0, [1.0, 2.0, 3.0]), 1)
        p = derangement(8)
        self.assertEqual(sorted(p), list(range(8)))
        self.assertTrue(all(p[i] != i for i in range(8)))

    def test_query_masks_do_not_mutate_labels(self):
        ids = torch.tensor([[10, 11, 12, 0]])
        valid = ids != 0
        target = torch.tensor([[False, True, False, False]])
        context = make_query_ids(ids, valid, target, "context", 99)
        self.assertEqual(context[0, 1].item(), 99)
        self.assertEqual(context[0, 0].item(), 10)
        self.assertEqual(ids[0, 1].item(), 11)
        allmask = make_query_ids(ids, valid, target, "allmask", 99)
        self.assertTrue(torch.all(allmask[0, :3] == 99))
        self.assertEqual(allmask[0, 3].item(), 0)

    def test_auroc_rank_ties_and_single_class(self):
        self.assertEqual(auroc([0.9, 0.8, 0.2], [1, 1, 0]), 1.0)
        self.assertEqual(auroc([0.5, 0.5], [0, 1]), 0.5)
        self.assertIsNone(auroc([0.1, 0.2], [1, 1]))


if __name__ == "__main__":
    unittest.main()
