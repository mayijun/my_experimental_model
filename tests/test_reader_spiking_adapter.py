import tempfile
import unittest
from pathlib import Path

import torch

from model.config import build_config
from model.jepa import MultimodalJEPA
from model.representation import (
    CrossModalReader,
    ReaderSpikingAdapter,
    _SurrogateSpike,
)


def _tiny_config(**overrides):
    kwargs = dict(
        dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
        patch_size=8, text_max_len=8, flow_enabled=False, score_enabled=False,
        psi_enabled=False, anchor_frozen=True, cross_mask=False,
        token_spectral_weight=0.0, escape_loss_weight=0.0,
        higher_order_weight=0.0, gram_anchor_weight=0.0,
        token_center_anchor_weight=0.0, pac_enabled=False,
        curriculum_enabled=False,
    )
    kwargs.update(overrides)
    return build_config("tiny", **kwargs)


class ReaderSpikingAdapterTests(unittest.TestCase):
    def test_default_none_creates_no_adapter_and_restores_old_state(self):
        cfg = _tiny_config()
        self.assertEqual(cfg.cross_txt_q_adapter, "none")
        model = MultimodalJEPA(cfg, 32)
        self.assertIsNone(model.txt_from_img.q_adapter)
        self.assertIsNone(model.img_from_txt.q_adapter)
        old_state = model.state_dict()
        self.assertFalse(any("q_adapter" in key for key in old_state))
        restored = MultimodalJEPA(cfg, 32)
        restored.load_state_dict_for_restore(old_state)

    def test_adapter_init_does_not_change_other_parameters(self):
        torch.manual_seed(31)
        baseline = MultimodalJEPA(_tiny_config(), 32)
        torch.manual_seed(31)
        adapted = MultimodalJEPA(_tiny_config(cross_txt_q_adapter="lif"), 32)
        base_state = baseline.state_dict()
        adapted_state = adapted.state_dict()
        for key, value in base_state.items():
            self.assertIn(key, adapted_state)
            torch.testing.assert_close(adapted_state[key], value, atol=0.0, rtol=0.0)

    def test_invalid_adapter_config_is_rejected(self):
        with self.assertRaises(ValueError):
            _tiny_config(cross_txt_q_adapter="unknown")
        with self.assertRaises(ValueError):
            _tiny_config(cross_txt_q_adapter="lif", cross_txt_reader="relation_field")
        with self.assertRaises(ValueError):
            _tiny_config(cross_txt_q_adapter="lif", cross_txt_q_adapter_steps=0)
        with self.assertRaises(ValueError):
            _tiny_config(cross_txt_q_adapter="lif", cross_txt_q_adapter_beta=1.5)

    def test_zero_output_projection_initial_equivalence_lif_and_gelu(self):
        torch.manual_seed(21)
        q = torch.randn(2, 5, 16)
        source = torch.randn(2, 7, 16)
        source_valid = torch.tensor([
            [1, 1, 0, 1, 0, 0, 1],
            [0, 1, 1, 1, 0, 1, 0],
        ], dtype=torch.bool)
        q_valid = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)
        baseline = CrossModalReader(16, 4, mlp_ratio=2).eval()
        expected = baseline(q, source, q_valid=q_valid, source_valid=source_valid)
        common = baseline.state_dict()
        for mode in ("lif", "gelu"):
            with self.subTest(mode=mode):
                reader = CrossModalReader(
                    16, 4, mlp_ratio=2, q_adapter=mode,
                    q_adapter_steps=3).eval()
                reader.load_state_dict(common, strict=False)
                self.assertTrue(torch.equal(reader.q_adapter.out.weight,
                                            torch.zeros_like(reader.q_adapter.out.weight)))
                self.assertTrue(torch.equal(reader.q_adapter.out.bias,
                                            torch.zeros_like(reader.q_adapter.out.bias)))
                actual = reader(q, source, q_valid=q_valid, source_valid=source_valid)
                torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)

    def test_repeated_forward_and_query_positions_are_independent(self):
        torch.manual_seed(22)
        reader = CrossModalReader(
            16, 4, mlp_ratio=2, q_adapter="lif", q_adapter_steps=4).eval()
        q = torch.randn(2, 5, 16)
        source = torch.randn(2, 6, 16)
        q_valid = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)
        first = reader(q, source, q_valid=q_valid)
        second = reader(q, source, q_valid=q_valid)
        torch.testing.assert_close(first, second, atol=0.0, rtol=0.0)
        changed = q.clone()
        changed[0, 1] += 1.7
        perturbed = reader(changed, source, q_valid=q_valid)
        torch.testing.assert_close(perturbed[:, 0], first[:, 0], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(perturbed[1, :2], first[1, :2], atol=1e-6, rtol=1e-6)
        self.assertEqual(float(first[~q_valid].detach().abs().sum()), 0.0)

    def test_empty_source_row_is_zero_with_or_without_adapter(self):
        torch.manual_seed(23)
        q = torch.randn(2, 4, 16)
        source = torch.randn(2, 5, 16)
        source_valid = torch.tensor([[1, 1, 0, 1, 0], [0, 0, 0, 0, 0]])
        q_valid = torch.ones(2, 4, dtype=torch.bool)
        for mode in ("none", "lif", "gelu"):
            with self.subTest(mode=mode):
                reader = CrossModalReader(
                    16, 4, mlp_ratio=2, q_adapter=mode).eval()
                out = reader(q, source, q_valid=q_valid, source_valid=source_valid)
                self.assertTrue(torch.isfinite(out).all())
                self.assertEqual(float(out[1].detach().abs().sum()), 0.0)
                self.assertGreater(float(out[0].detach().abs().sum()), 0.0)

    def test_surrogate_box_boundaries_and_adapter_parameter_grads(self):
        theta = 0.5
        v = torch.tensor([theta - 0.6, theta - 0.5, theta,
                          theta + 0.5, theta + 0.6], requires_grad=True)
        spikes = _SurrogateSpike.apply(v, theta)
        torch.testing.assert_close(spikes, torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0]))
        spikes.sum().backward()
        torch.testing.assert_close(v.grad, torch.tensor([0.0, 1.0, 1.0, 1.0, 0.0]))

        adapter = ReaderSpikingAdapter(
            16, mode="lif", ratio=0.5, beta=0.0, threshold=0.5, steps=2)
        with torch.no_grad():
            adapter.inp.weight.zero_()
            adapter.inp.bias.fill_(2.0)
        q = torch.randn(1, 3, 16)
        adapter(q).sum().backward()
        self.assertIsNotNone(adapter.out.weight.grad)
        self.assertGreater(float(adapter.out.weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(adapter.inp.weight.grad)
        self.assertTrue(torch.isfinite(adapter.inp.weight.grad).all())

        # 非零 out 权重把 surrogate 梯度送回 inp；零初始化只让初始 q 残差为零。
        adapter.zero_grad(set_to_none=True)
        with torch.no_grad():
            adapter.out.weight.fill_(0.1)
            adapter.inp.bias.copy_(torch.linspace(0.0, 1.0, 8))
        adapter(q).sum().backward()
        self.assertIsNotNone(adapter.inp.bias.grad)
        self.assertGreater(float(adapter.inp.bias.grad.abs().sum()), 0.0)
        self.assertTrue(torch.isfinite(adapter.inp.weight.grad).all())

    def test_lif_and_gelu_have_equal_parameter_counts(self):
        lif = ReaderSpikingAdapter(256, mode="lif", ratio=0.25)
        gelu = ReaderSpikingAdapter(256, mode="gelu", ratio=0.25)
        self.assertEqual(sum(p.numel() for p in lif.parameters()),
                         sum(p.numel() for p in gelu.parameters()))
        self.assertEqual(sum(p.numel() for p in lif.parameters()), 33600)

    def test_b1_g1_g4_update_save_restore(self):
        from training.train import save_checkpoint, train
        cfg = _tiny_config(cross_txt_q_adapter="lif",
                           cross_txt_q_adapter_steps=2,
                           cross_txt_q_adapter_beta=0.0)
        model = MultimodalJEPA(cfg, 32)
        self.assertIsInstance(model.txt_from_img.q_adapter, ReaderSpikingAdapter)
        self.assertIsNone(model.img_from_txt.q_adapter)
        # 随机小权重在 θ=0.5 下可能完全不发放；把 x 移入阈值附近以覆盖
        # out.weight 与经时间步回传的 inp 梯度，而不是把零发放误判为断链。
        with torch.no_grad():
            adapter = model.txt_from_img.q_adapter
            adapter.inp.bias.fill_(1.0)
        sample = (torch.randn(1, 3, 16, 16),
                  torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]]))
        param = model.txt_from_img.q_adapter.out.weight
        before = param.detach().clone()
        for accum in (1, 4):
            train(model, lambda: sample, pad_id=0, mask_id=10,
                  device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
                  writer=None, max_grad_norm=1.0, grad_accum=accum,
                  diag_every=10**9, schedule_steps=1)
            self.assertTrue(torch.isfinite(param).all())
        self.assertFalse(torch.equal(before, param.detach()))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "q_adapter.pt"
            save_checkpoint(path, model, cfg, 32, step=2,
                            tokenizer_meta={"type": "char"}, save_dtype="fp32")
            blob = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(blob["cfg"]["cross_txt_q_adapter"], "lif")
            restored = MultimodalJEPA(cfg, 32)
            restored.load_state_dict_for_restore(blob["model"])
            for key, value in model.txt_from_img.q_adapter.state_dict().items():
                torch.testing.assert_close(
                    restored.txt_from_img.q_adapter.state_dict()[key], value)


if __name__ == "__main__":
    unittest.main()
