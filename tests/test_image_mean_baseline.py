import unittest

import torch

from dev.estimate_image_mean_baseline import evaluate_fixed_mean_baseline


class ImageMeanBaselineTests(unittest.TestCase):
    def test_fixed_mean_scores_every_eval_image(self):
        mean = torch.zeros(1, 1, 2, 2)
        eval_images = torch.ones(3, 1, 2, 2)
        result = evaluate_fixed_mean_baseline(mean, eval_images)
        self.assertAlmostEqual(result["train_pixelwise_mean_mse_on_eval"], 1.0)
        self.assertAlmostEqual(result["zero_prediction_mse_on_eval"], 1.0)
        self.assertAlmostEqual(result["relative_mse_vs_zero"], 1.0)

    def test_constant_nonzero_mean_and_shape_validation(self):
        mean = torch.full((1, 3, 2, 2), 0.5)
        eval_images = torch.full((2, 3, 2, 2), 0.25)
        result = evaluate_fixed_mean_baseline(mean, eval_images)
        self.assertAlmostEqual(result["train_global_scalar_mean"], 0.5)
        self.assertAlmostEqual(result["train_pixelwise_mean_mse_on_eval"], 0.0625)
        with self.assertRaises(ValueError):
            evaluate_fixed_mean_baseline(torch.zeros(2, 3, 2, 2), eval_images)


if __name__ == "__main__":
    unittest.main()
