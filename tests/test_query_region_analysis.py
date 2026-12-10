import unittest

from dev.analyze_query_region_g0c import source_image_order, summarize


def clean_record(cluster="128:img", window="128", image_order=10):
    scores = [0.9, 0.1]
    return {
        "cluster_id": cluster,
        "image_id": cluster.split(":", 1)[1],
        "window": window,
        "image_order": image_order,
        "clean": {
            role: {
                "qk_cos": scores,
                "qk_dot": scores,
                "raw_z_cos": scores,
            }
            for role in ("p", "q")
        },
    }


class QueryRegionAnalysisTests(unittest.TestCase):
    def test_source_order_restores_global_official_index(self):
        record = clean_record(window="564", image_order=15)
        self.assertEqual(source_image_order(record), 579)
        record["source_image_order"] = 701
        self.assertEqual(source_image_order(record), 701)

    def test_clean_only_record_has_no_masked_ce_statistics(self):
        result = summarize([clean_record()], bootstrap_seed=19001)
        self.assertEqual(result["n_pairs"], 1)
        self.assertEqual(result["masked"]["n_complete"], 0)
        self.assertIsNone(result["masked"]["correct_minus_shuffle"]["mean"])
        self.assertIsNone(result["masked"]["correct_gain"]["ci95"])
        self.assertIsNotNone(result["clean"]["qk_cos"]["mean"])


if __name__ == "__main__":
    unittest.main()
