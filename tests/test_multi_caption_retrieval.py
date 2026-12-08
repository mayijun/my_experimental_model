import unittest

import torch

from dev.probe_multi_caption_retrieval import multi_positive_scores


class MultiCaptionRetrievalTests(unittest.TestCase):
    def test_all_caption_positives_and_explicit_first_indices(self):
        # Two images, three captions each.  Image0 prefers caption2 (same image),
        # image1 prefers caption4 (same image), so any-caption top1=2/2 while
        # first-caption diagonal top1=0/2.
        sim = torch.tensor([
            [0.7, 0.8, 1.0, 0.9, 0.2, 0.3],
            [0.9, 0.2, 0.0, 0.6, 1.0, 0.7],
        ])
        out = multi_positive_scores(
            sim, ["a", "b"], ["a"] * 3 + ["b"] * 3, [0, 3])
        i2t = out["i2t_any_caption"]
        self.assertEqual(i2t["top1_any_argmax"], 1.0)
        self.assertEqual(i2t["top1_first_caption"], 0.0)
        self.assertEqual(i2t["records"][0]["positive_captions"], 3)
        self.assertEqual(out["first_caption_indices"], [0, 3])
        t2i = out["t2i_all_captions"]
        self.assertEqual(t2i["top1_first_caption"], 0.0)
        # Caption2 -> image0 is top1; caption4 -> image1 is top1.
        self.assertGreater(t2i["top1_all_captions_argmax"], 0.0)

    def test_ties_are_not_strict_better_but_not_argmax_hits(self):
        sim = torch.ones(1, 2)
        out = multi_positive_scores(sim, ["a"], ["a", "a"], [0])
        i2t = out["i2t_any_caption"]
        self.assertEqual(i2t["top1_any_argmax"], 1.0)  # stable argmax picks caption0
        self.assertEqual(i2t["top1_any_no_strictly_better"], 1.0)
        # With two images, a tied argmax can select another image even though
        # no caption is strictly better than the best positive.
        sim2 = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
        out2 = multi_positive_scores(sim2, ["a", "b"], ["a", "b"], [0, 1])
        self.assertEqual(out2["i2t_any_caption"]["records"][0]["top1_any"], 1.0)
        self.assertEqual(out2["i2t_any_caption"]["records"][1]["top1_any"], 0.0)
        self.assertEqual(out2["i2t_any_caption"]["top1_any_no_strictly_better"], 0.5)

    def test_rejects_missing_positive_and_bad_first_indices(self):
        sim = torch.zeros(2, 2)
        with self.assertRaises(ValueError):
            multi_positive_scores(sim, ["a", "b"], ["a", "a"], [0, 1])
        with self.assertRaises(ValueError):
            multi_positive_scores(sim, ["a", "b"], ["a", "b"], [0])


if __name__ == "__main__":
    unittest.main()
