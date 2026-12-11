"""§2.2.25 线性源 reader 的接口、掩码与 B=1 训练/恢复回归（CPU）。"""

import tempfile
import unittest
from pathlib import Path

import torch

from model.config import build_config
from model.jepa import MultimodalJEPA
from model.representation import LinearSourceReader


class LinearSourceReaderTests(unittest.TestCase):
    def test_masked_mean_permutation_and_empty_source(self):
        torch.manual_seed(21)
        reader = LinearSourceReader(16, 1).eval()
        with torch.no_grad():
            # 恒等映射 + 无仿射 LN 的等价形式：直接检查 masked 均值路径。
            reader.source_proj.weight.copy_(torch.eye(16))
            reader.source_proj.bias.zero_()
            reader.norm.weight.fill_(1.0)
            reader.norm.bias.zero_()
        q = torch.randn(2, 5, 16)
        source = torch.randn(2, 7, 16)
        valid = torch.tensor([[1, 1, 0, 1, 0, 0, 1],
                              [0, 1, 1, 1, 0, 1, 0]], dtype=torch.bool)
        q_valid = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)
        out = reader(q, source, q_valid=q_valid, source_valid=valid)
        perm = torch.tensor([3, 0, 6, 1, 4, 2, 5])
        out_perm = reader(q, source[:, perm], q_valid=q_valid,
                          source_valid=valid[:, perm])
        torch.testing.assert_close(out, out_perm, atol=1e-5, rtol=1e-5)
        # 恒等 reader 的消息必须等于逐行 masked 均值（逐层无仿射 LN 归一化前的值）。
        mean = (source * valid.unsqueeze(-1).to(source.dtype)).sum(1) / valid.sum(
            1, keepdim=True).clamp_min(1)
        expected = q + reader.norm(mean).unsqueeze(1)
        expected = expected * q_valid.unsqueeze(-1).to(expected.dtype)
        torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)
        # 整行无有效 source 时输出整行零，而不是退化为 q 残差。
        empty = torch.zeros_like(valid)
        empty_out = reader(q, source, q_valid=q_valid, source_valid=empty)
        self.assertEqual(float(empty_out.detach().abs().sum()), 0.0)
        self.assertEqual(float(out[~q_valid].detach().abs().sum()), 0.0)

    def test_source_linear_path_and_backward(self):
        torch.manual_seed(22)
        reader = LinearSourceReader(8, 1)
        q = torch.zeros(1, 3, 8)
        source = torch.randn(1, 4, 8, requires_grad=True)
        valid = torch.ones(1, 4, dtype=torch.bool)
        own = reader(q, source, source_valid=valid)
        other = reader(q, torch.randn_like(source.detach()), source_valid=valid)
        self.assertGreater(float((own - other).abs().mean()), 0.0)
        own.sum().backward()
        self.assertIsNotNone(source.grad)
        self.assertTrue(torch.isfinite(source.grad).all())
        self.assertIsNotNone(reader.source_proj.weight.grad)
        self.assertTrue(torch.isfinite(reader.source_proj.weight.grad).all())

    def test_config_rejects_q_adapter_with_linear_reader(self):
        with self.assertRaises(ValueError):
            build_config("tiny", dim=16, hidden_dim=16, depth=1, heads=4,
                         image_size=16, patch_size=8, text_max_len=8,
                         cross_txt_reader="linear", cross_txt_q_adapter="lif")

    def test_b1_g1_g4_update_save_restore_and_reader_migration(self):
        from training.train import save_checkpoint, train
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=8, flow_enabled=False, score_enabled=False,
            psi_enabled=False, anchor_frozen=True, cross_mask=False,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, gram_anchor_weight=0.0,
            token_center_anchor_weight=0.0, pac_enabled=False,
            cross_txt_reader="linear", curriculum_enabled=False)
        model = MultimodalJEPA(cfg, 32)
        self.assertIsInstance(model.txt_from_img, LinearSourceReader)
        sample = (torch.randn(1, 3, 16, 16),
                  torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]]))
        param = model.txt_from_img.source_proj.weight
        before = param.detach().clone()
        for accum in (1, 4):
            train(model, lambda: sample, pad_id=0, mask_id=10,
                  device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
                  writer=None, max_grad_norm=1.0, grad_accum=accum,
                  diag_every=10**9, schedule_steps=1)
            self.assertTrue(torch.isfinite(param).all())
        self.assertFalse(torch.equal(before, param.detach()))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "linear.pt"
            save_checkpoint(path, model, cfg, 32, step=1,
                            tokenizer_meta={"type": "char"}, save_dtype="fp32")
            blob = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(blob["cfg"]["cross_txt_reader"], "linear")
            restored = MultimodalJEPA(cfg, 32)
            restored.load_state_dict_for_restore(blob["model"])
            torch.testing.assert_close(
                restored.txt_from_img.source_proj.weight,
                model.txt_from_img.source_proj.weight)
            # 反向迁移：attention ckpt → linear 模型丢弃 reader 键并重建；
            # linear ckpt → attention 模型同理，不得把 source_proj 当 unexpected。
            attn_cfg = build_config(
                "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
                patch_size=8, text_max_len=8, flow_enabled=False, score_enabled=False,
                psi_enabled=False, anchor_frozen=True, cross_mask=False,
                token_spectral_weight=0.0, escape_loss_weight=0.0,
                higher_order_weight=0.0, gram_anchor_weight=0.0,
                token_center_anchor_weight=0.0, pac_enabled=False,
                cross_txt_reader="attention", curriculum_enabled=False)
            attn = MultimodalJEPA(attn_cfg, 32)
            attn.load_state_dict_for_restore(attn.state_dict_for_save())
            linear_into_attn = MultimodalJEPA(attn_cfg, 32)
            linear_into_attn.load_state_dict_for_restore(
                model.state_dict_for_save())
            attn_into_linear = MultimodalJEPA(cfg, 32)
            attn_into_linear.load_state_dict_for_restore(
                attn.state_dict_for_save())


if __name__ == "__main__":
    unittest.main()
