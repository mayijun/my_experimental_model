import unittest

import torch

from dev.probe_optimizer_update import (
    MomentAccumulator,
    cast_floating_tree,
    classify_parameter,
    make_fp32_adamw_from_bnb,
    reader_parameter_names,
    subtract_reader_components,
)


class OptimizerUpdateProbeTests(unittest.TestCase):
    def test_identity_update_statistics_and_weight_decay_decomposition(self):
        grad = torch.tensor([3.0, 4.0])
        adaptive = -0.1 * grad
        decay = torch.tensor([0.01, 0.0])
        delta = adaptive + decay
        acc = MomentAccumulator()
        acc.add(grad, delta, delta, decay)
        result = acc.result()
        self.assertTrue(result["finite"])
        self.assertAlmostEqual(result["grad_norm"], 5.0, places=6)
        self.assertAlmostEqual(result["update_cos_8bit_vs_fp32"], 1.0, places=6)
        self.assertAlmostEqual(result["relative_l2_update_difference"], 0.0, places=6)
        self.assertGreater(result["cos_8bit_update_to_negative_grad"], 0.999)
        self.assertAlmostEqual(result["decoupled_weight_decay_norm"], 0.01, places=6)
        self.assertAlmostEqual(
            result["cos_adaptive_update_to_negative_grad"], 1.0, places=6)

    def test_cosine_is_undefined_for_zero_update(self):
        acc = MomentAccumulator()
        acc.add(torch.ones(2), torch.zeros(2), torch.zeros(2))
        result = acc.result()
        self.assertIsNone(result["update_cos_8bit_vs_fp32"])
        self.assertIsNone(result["cos_8bit_update_to_negative_grad"])

    def test_cast_floating_tree_only_converts_floating_tensors(self):
        step = torch.tensor(100, dtype=torch.int64)
        value = torch.tensor([1.0], dtype=torch.bfloat16)
        out = cast_floating_tree({"step": step, "value": value, "lr": 2e-4})
        self.assertEqual(out["step"].dtype, torch.int64)
        self.assertEqual(out["value"].dtype, torch.float32)
        self.assertEqual(out["lr"], 2e-4)

    def test_shared_alias_and_reader_categories(self):
        shared = {123}
        self.assertEqual(classify_parameter("image_online.core.weight", shared, 123),
                         "shared_core")
        self.assertEqual(classify_parameter("txt_from_img.qkv.weight", set(), 1),
                         "txt_from_img_reader")
        self.assertEqual(classify_parameter("img_from_txt.qkv.weight", set(), 2),
                         "img_from_txt_reader")
        self.assertEqual(classify_parameter("text_decoder.head.weight", set(), 3),
                         "text_decoder")

    def test_reader_name_mapping_and_component_subtraction_offsets(self):
        first = torch.nn.Parameter(torch.ones(2, 2), requires_grad=True)
        second = torch.nn.Parameter(torch.ones(3), requires_grad=True)
        named = [
            ("txt_from_img.qkv.weight", first),
            ("txt_from_img.out.bias", second),
            ("text_decoder.weight", torch.nn.Parameter(torch.ones(1))),
        ]
        readers = reader_parameter_names(iter(named))
        self.assertEqual(readers["txt_from_img_reader"], [first, second])
        first.grad = torch.full((2, 2), 5.0)
        second.grad = torch.full((3,), 7.0)
        # Two microbatches, each already scaled by 1/g=1/2; summed subtraction
        # is [0.5,0.5,0.5,0.5,1,1,1].
        vectors = [
            torch.tensor([0.25, 0.25, 0.25, 0.25, 0.5, 0.5, 0.5]),
            torch.tensor([0.25, 0.25, 0.25, 0.25, 0.5, 0.5, 0.5]),
        ]
        components = {("txt_from_img_reader", "cross_pred"): vectors}
        subtract_reader_components(
            readers, components, ("cross_pred",), torch.device("cpu"))
        torch.testing.assert_close(first.grad, torch.full((2, 2), 4.5))
        torch.testing.assert_close(second.grad, torch.full((3,), 6.0))

    def test_fp32_state_copy_happens_before_gradient_exists(self):
        p = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
        # Deliberately no p.grad: state is copied before backward in the probe.
        step = torch.tensor(100.0)
        m = torch.tensor([0.25, -0.5])
        v = torch.tensor([1.0, 4.0])
        optimizer8 = type("FakeBnbOptimizer", (), {})()
        optimizer8.param_groups = [{
            "params": [p], "lr": 0.001, "betas": (0.9, 0.999),
            "eps": 1e-8, "weight_decay": 0.01,
        }]
        optimizer8.state = {p: {"step": step, "state1": m, "state2": v}}

        optimizer32, loaded = make_fp32_adamw_from_bnb(None, optimizer8)
        self.assertEqual(loaded, 1)
        state = optimizer32.state[p]
        self.assertIn("exp_avg", state)
        self.assertIn("exp_avg_sq", state)
        self.assertEqual(state["step"].shape, (1,))
        self.assertEqual(float(state["step"].item()), 100.0)
        torch.testing.assert_close(state["exp_avg"], m)
        torch.testing.assert_close(state["exp_avg_sq"], v)

        # One actual torch AdamW step verifies the restored step/moments are usable.
        p.grad = torch.tensor([0.3, -0.4])
        before = p.detach().clone()
        optimizer32.step()
        self.assertTrue(torch.isfinite(p).all())
        self.assertFalse(torch.equal(before, p.detach()))


if __name__ == "__main__":
    unittest.main()
