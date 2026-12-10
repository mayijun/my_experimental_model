import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from data_prepare.hf_datasets import SigLIPTokenizer
from model.config import build_config, validate_tokenizer_frontend
from model.encoder import TextEncoder
from model.jepa import MultimodalJEPA
from model.representation import update_target


class DummyTextTower(torch.nn.Module):
    """小型确定性 id 查表塔，仅用于 CPU 结构/梯度测试，不代表 SigLIP 语义。"""

    def __init__(self, vocab=32, hidden=16, max_length=8):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden,
                                      max_position_embeddings=max_length)
        self.embed = torch.nn.Embedding(vocab, hidden)
        self.scale = torch.nn.Parameter(torch.tensor(0.25))
        self.calls = 0
        self.attention_masks = []
        self.position_ids = []

    def forward(self, input_ids, attention_mask=None, position_ids=None):
        self.calls += 1
        self.attention_masks.append(attention_mask)
        self.position_ids.append(position_ids)
        h = self.embed(input_ids) * self.scale
        # 故意让 pad 行也非零，验证下游 valid 屏蔽不是可有可无的。
        h = h + 0.01
        if attention_mask is not None:
            h = h * attention_mask.unsqueeze(-1).to(h.dtype) + 0.01
        return SimpleNamespace(last_hidden_state=h)


def _load_tower():
    return DummyTextTower()


def _cfg(**overrides):
    return build_config(
        "tiny", image_size=8, patch_size=8, dim=16, hidden_dim=16,
        depth=1, heads=4, flow_heads=2, flow_depth=1, text_max_len=4,
        psi_enabled=False, anchor_frozen=True, cross_mask=False,
        flow_enabled=False, score_enabled=False, gram_anchor_weight=0.0,
        token_spectral_weight=0.0, escape_loss_weight=0.0,
        higher_order_weight=0.0, curriculum_enabled=False, pac_enabled=False,
        text_frontend="siglip2_text", **overrides,
    )


class SigLIPTokenizerTests(unittest.TestCase):
    def test_adapter_ids_and_roundtrip(self):
        class FakeHF:
            pad_token_id = 0
            mask_token = None

            def __len__(self):
                return 256000

            def encode(self, text, add_special_tokens=True):
                self.add_special_tokens = add_special_tokens
                return [2, 7, 8, 3]

            def decode(self, ids, skip_special_tokens=True):
                return "|".join(str(i) for i in ids)

        fake = FakeHF()
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=fake):
            tok = SigLIPTokenizer("fake-siglip", mask_id=4)
        self.assertEqual(tok.tokenizer_type, "siglip_text")
        self.assertEqual(tok.pad_id, 0)
        self.assertEqual(tok.mask_id, 4)
        self.assertEqual(tok.vocab_size, len(fake))
        ids = tok.encode("a caption", 6)
        self.assertEqual(ids, [2, 7, 8, 3, 0, 0])
        self.assertEqual(tok.decode([2, 4, 7, 0]), "2|7")

    def test_content_mask_excludes_special_ids(self):
        from dev.common.ckpt import text_content_mask

        class Tok:
            mask_id = 4

            class HF:
                all_special_ids = [1, 2, 3]

            tok = HF()

        ids = torch.tensor([[2, 10, 11, 1, 0, 0], [3, 12, 4, 13, 1, 0]])
        keep = text_content_mask(ids, Tok(), pad_id=0)
        self.assertEqual(keep.tolist(), [[False, True, True, False, False, False],
                                        [False, True, False, True, False, False]])

    def test_frontend_tokenizer_compatibility(self):
        class Tok:
            tokenizer_type = "llada"

        cfg = _cfg()
        with self.assertRaises(ValueError):
            validate_tokenizer_frontend(cfg, Tok())
        Tok.tokenizer_type = "siglip_text"
        self.assertIs(validate_tokenizer_frontend(cfg, Tok()), cfg)
        # 同词表 + 随机 patch embedding 是独立的词表/decoder 消融。
        random_cfg = build_config("tiny", text_frontend="patch")
        self.assertIs(validate_tokenizer_frontend(random_cfg, Tok()), random_cfg)


class SigLIPTextEncoderTests(unittest.TestCase):
    def test_forward_frozen_projection_and_length_guard(self):
        tower = _load_tower()
        with patch("transformers.AutoModel.from_pretrained", return_value=SimpleNamespace(text_model=tower)):
            enc = TextEncoder(
                32, 4, 16, heads=4, depth=1, hidden_dim=16,
                frontend_depth=1, core_depth=0, text_frontend="siglip2_text")
        self.assertIsNone(enc.pos_embed)
        self.assertFalse(enc.embedding is not None)
        self.assertTrue(all(not p.requires_grad for p in enc.patch_embed.text.parameters()))
        self.assertTrue(any(p.requires_grad for p in enc.patch_embed.proj.parameters()))
        enc.train()
        self.assertFalse(enc.patch_embed.text.training)
        ids = torch.tensor([[2, 7, 8, 0]])
        valid = ids != 0
        z, returned_valid = enc(ids, valid=valid)
        self.assertEqual(tuple(z.shape), (1, 4, 16))
        self.assertTrue(torch.equal(returned_valid, valid))
        self.assertIsNone(tower.position_ids[-1])
        with self.assertRaises(ValueError):
            enc(torch.zeros(1, 9, dtype=torch.long), valid=torch.ones(1, 9, dtype=torch.bool))

    def test_explicit_position_ids_are_forwarded_not_silently_ignored(self):
        tower = _load_tower()
        with patch("transformers.AutoModel.from_pretrained",
                   return_value=SimpleNamespace(text_model=tower)):
            enc = TextEncoder(
                32, 8, 16, heads=4, depth=1, hidden_dim=16,
                frontend_depth=1, core_depth=0, text_frontend="siglip2_text")
        ids = torch.tensor([[0, 0, 2, 7, 8, 0, 0, 0]])
        valid = ids != 0
        positions = torch.tensor([[0, 0, 0, 1, 2, 0, 0, 0]])
        enc(ids, valid=valid, position_ids=positions)
        self.assertTrue(torch.equal(tower.position_ids[-1], positions))
        with self.assertRaises(ValueError):
            enc(ids, valid=valid, position_ids=torch.zeros(1, 7, dtype=torch.long))

    def test_c57_native_only_mask_switch_and_valid_contract(self):
        tower = _load_tower()
        with patch("transformers.AutoModel.from_pretrained",
                   return_value=SimpleNamespace(text_model=tower)):
            enc = TextEncoder(
                32, 4, 16, heads=4, depth=1, hidden_dim=16,
                frontend_depth=1, core_depth=0, text_frontend="siglip2_text",
                native_text_no_mask=True)
        ids = torch.tensor([[2, 7, 8, 0]])
        valid = ids != 0
        z, returned_valid = enc(ids, valid=valid)
        self.assertIsNone(tower.attention_masks[-1])
        self.assertTrue(torch.equal(returned_valid, valid))
        self.assertEqual(tuple(z.shape), (1, 4, 16))
        self.assertTrue(enc.patch_embed.native_no_mask)

        default_tower = _load_tower()
        with patch("transformers.AutoModel.from_pretrained",
                   return_value=SimpleNamespace(text_model=default_tower)):
            default_enc = TextEncoder(
                32, 4, 16, heads=4, depth=1, hidden_dim=16,
                frontend_depth=1, core_depth=0, text_frontend="siglip2_text")
        default_enc(ids, valid=valid)
        self.assertTrue(torch.equal(default_tower.attention_masks[-1], valid.long()))
        with self.assertRaises(ValueError):
            TextEncoder(32, 4, 16, heads=4, depth=1,
                        text_frontend="patch", native_text_no_mask=True)

    def test_shared_tower_ema_checkpoint_and_restore(self):
        tower = _load_tower()
        with patch("transformers.AutoModel.from_pretrained", return_value=SimpleNamespace(text_model=tower)) as load:
            model = MultimodalJEPA(_cfg(), 32)
        self.assertIs(model.text_online.patch_embed.text, tower)
        self.assertIs(model.text_target.patch_embed.text, tower)
        self.assertIs(model.anchor_text.patch_embed.text, tower)
        self.assertEqual(load.call_count, 1)
        online_proj = model.text_online.patch_embed.proj[0].weight
        target_proj = model.text_target.patch_embed.proj[0].weight
        before_tower = tower.embed.weight.detach().clone()
        before_target = target_proj.detach().clone()
        with torch.no_grad():
            online_proj.add_(0.5)
        update_target(model, decay=0.9)
        self.assertTrue(torch.equal(tower.embed.weight, before_tower))
        self.assertFalse(torch.equal(target_proj, before_target))

        saved = model.state_dict_for_save()
        self.assertFalse(any(".patch_embed.text." in k for k in saved))
        self.assertTrue(any(k.startswith("text_online.patch_embed.proj.") for k in saved))
        with patch("transformers.AutoModel.from_pretrained",
                   return_value=SimpleNamespace(text_model=_load_tower())):
            restored = MultimodalJEPA(_cfg(), 32)
        result = restored.load_state_dict_for_restore(saved)
        self.assertEqual(result.unexpected_keys, [])
        self.assertIs(restored.text_online.patch_embed.text,
                      restored.text_target.patch_embed.text)
        self.assertIs(restored.anchor_text.patch_embed.text,
                      restored.text_online.patch_embed.text)

    def test_c57_online_only_switch_keeps_target_and_anchor_masked(self):
        tower = _load_tower()
        with patch("transformers.AutoModel.from_pretrained",
                   return_value=SimpleNamespace(text_model=tower)):
            model = MultimodalJEPA(_cfg(native_text_no_mask=True), 32)
        self.assertTrue(model.text_online.patch_embed.native_no_mask)
        self.assertFalse(model.text_target.patch_embed.native_no_mask)
        self.assertFalse(model.anchor_text.patch_embed.native_no_mask)
        self.assertIs(model.text_online.patch_embed.text,
                      model.text_target.patch_embed.text)
        ids = torch.tensor([[2, 7, 8, 0]])
        valid = ids != 0
        model.text_online(ids, valid=valid)
        self.assertIsNone(tower.attention_masks[-1])
        model.text_target(ids, valid=valid)
        self.assertTrue(torch.equal(tower.attention_masks[-1], valid.long()))
        model.anchor_text(ids, valid=valid)
        self.assertTrue(torch.equal(tower.attention_masks[-1], valid.long()))

    def test_c57_b1_g4_update_and_checkpoint_roundtrip_finite(self):
        from training.train import save_checkpoint, train

        tower = _load_tower()
        with patch("transformers.AutoModel.from_pretrained",
                   return_value=SimpleNamespace(text_model=tower)):
            model = MultimodalJEPA(_cfg(native_text_no_mask=True), 32)
        before = model.text_online.patch_embed.proj[0].weight.detach().clone()
        samples = iter([
            (torch.randn(1, 3, 8, 8), torch.tensor([[2, 7, 8, 3]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[3, 8, 7, 2]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[4, 5, 6, 7]])),
            (torch.randn(1, 3, 8, 8), torch.tensor([[7, 6, 5, 4]])),
        ])
        train(model, lambda: next(samples), pad_id=0, mask_id=4,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              max_grad_norm=1.0, grad_accum=4, diag_every=1, schedule_steps=1)
        after = model.text_online.patch_embed.proj[0].weight
        self.assertTrue(torch.isfinite(after).all())
        self.assertFalse(torch.equal(before, after))
        self.assertIsNone(tower.embed.weight.grad)

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ckpt.pt"
            save_checkpoint(path, model, model.cfg, 32,
                            tokenizer_meta={"type": "siglip_text",
                                            "model": "fake-siglip", "mask_id": 4},
                            save_dtype="fp32", step=1)
            blob = torch.load(path, map_location="cpu", weights_only=False)
        self.assertTrue(blob["cfg"]["native_text_no_mask"])
        with patch("transformers.AutoModel.from_pretrained",
                   return_value=SimpleNamespace(text_model=_load_tower())):
            restored = MultimodalJEPA(_cfg(native_text_no_mask=True), 32)
        restored.load_state_dict_for_restore(blob["model"])
        self.assertTrue(restored.cfg.native_text_no_mask)
        self.assertTrue(restored.text_online.patch_embed.native_no_mask)
        self.assertTrue(torch.equal(
            after, restored.text_online.patch_embed.proj[0].weight))


if __name__ == "__main__":
    unittest.main()
