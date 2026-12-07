import unittest

import torch

from model.config import build_config
from model.jepa import MultimodalJEPA
from training.train import build_param_groups


class FrozenFrontendAblationTests(unittest.TestCase):
    def _cfg(self, **overrides):
        values = dict(
            dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=8, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=True, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            token_corr_weight=0.0, token_anchor_weight=0.0,
            token_center_anchor_weight=0.0, token_center_pr_weight=0.0,
            token_c9_weight=0.0, token_c10_weight=0.0,
            token_mid_cos_weight=0.0, token_direct_ctx_weight=0.0,
            token_ctx_recon_weight=0.0, token_center_cos_weight=0.0,
            token_center_cos_img_weight=0.0,
            token_frontend_center_cos_weight=0.0,
            token_frontend_center_cos_img_weight=0.0,
            token_c17_weight=0.0, token_c17_img_weight=0.0,
            freeze_frontend_txt=True, freeze_frontend_img=False,
            block_mask=False)
        values.update(overrides)
        return build_config("tiny", **values)

    def test_text_frontend_frozen_but_head_core_and_image_train(self):
        torch.manual_seed(81)
        cfg = self._cfg()
        model = MultimodalJEPA(cfg, 32)
        enc = model.text_online
        for module in (enc.embedding, enc.frontend):
            self.assertTrue(all(not p.requires_grad for p in module.parameters()))
        self.assertFalse(enc.pos_embed.requires_grad)
        self.assertTrue(all(p.requires_grad for p in enc.head.parameters()))
        core_param = next(p for p in enc.core.parameters() if p.ndim == 2)
        self.assertTrue(core_param.requires_grad)
        self.assertTrue(all(p.requires_grad for p in model.image_online.frontend.parameters()))

        before = {n: p.detach().clone() for n, p in enc.frontend.named_parameters()}
        head_before = core_param.detach().clone()
        img_before = model.image_online.frontend.blocks[0].mlp[-1].weight.detach().clone()
        img, txt = torch.randn(1, 3, 16, 16), torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]])
        loss, parts, _ = model(img, txt, pad_id=0, mask_id=10, diagnostics=False)
        loss.backward()
        for p in enc.frontend.parameters():
            self.assertIsNone(p.grad)
        self.assertIsNotNone(core_param.grad)
        self.assertTrue(torch.isfinite(core_param.grad).all())

        opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
        opt.step()
        for n, p in enc.frontend.named_parameters():
            self.assertTrue(torch.equal(before[n], p.detach()))
        self.assertFalse(torch.equal(head_before, core_param.detach()))
        self.assertFalse(torch.equal(
            img_before, model.image_online.frontend.blocks[0].mlp[-1].weight.detach()))
        # anchor remains the same frozen initial copy and is independently frozen.
        self.assertTrue(all(not p.requires_grad for p in model.anchor_text.parameters()))

    def test_alternating_head_core_scope_includes_shared_trunk(self):
        from dev.probe_alternating_stages import select_parameters
        for share_trunk in (True, False):
            cfg = self._cfg(share_trunk=share_trunk, core_depth=2,
                            core_attn_layers=1)
            model = MultimodalJEPA(cfg, 32)
            params, names = select_parameters(model, "head_core")
            selected = {id(p) for p in params}
            self.assertEqual(
                selected, {id(p) for p in model.parameters() if p.requires_grad})
            if share_trunk:
                self.assertIs(model.text_online.core, model.image_online.core)
                self.assertIs(model.text_online.core, model.shared_online)
                self.assertIn("shared_online", names)
                self.assertTrue({id(p) for p in model.shared_online.parameters()} <= selected)
            else:
                self.assertNotIn("shared_online", names)
                self.assertTrue({id(p) for p in model.text_online.core.parameters()} <= selected)
                self.assertTrue({id(p) for p in model.image_online.core.parameters()} <= selected)
            reader_ids = {id(p) for p in model.txt_from_img.parameters()}
            self.assertFalse(reader_ids & selected)

    def test_pac_groups_exclude_frozen_frontend_and_B1_g1_g4_update(self):
        import tempfile
        from pathlib import Path
        from training.train import save_checkpoint, train
        cfg = self._cfg(pac_enabled=True)
        model = MultimodalJEPA(cfg, 32)
        groups = build_param_groups(model, 2e-4)
        frozen_ids = {id(p) for p in model.text_online.frontend.parameters()}
        frozen_ids |= {id(p) for p in model.text_online.embedding.parameters()}
        frozen_ids.add(id(model.text_online.pos_embed))
        for group in groups:
            self.assertFalse(frozen_ids & {id(p) for p in group["params"]})
        # 默认关闭时，PAC 分组不得遗漏或新增任何参数；顺序属于既有分组行为。
        from training.train import build_param_groups as bpg
        off = MultimodalJEPA(self._cfg(pac_enabled=True, freeze_frontend_txt=False), 32)
        grouped = [p for g in bpg(off, 2e-4) for p in g["params"]]
        self.assertCountEqual([id(p) for p in grouped],
                              [id(p) for p in off.parameters()])
        self.assertEqual(len(grouped), len(list(off.parameters())))

        sample = (torch.randn(1, 3, 16, 16),
                  torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]]))
        head = next(p for p in model.text_online.core.parameters() if p.ndim == 2)
        before = head.detach().clone()
        for accum in (1, 4):
            train(model, lambda: sample, pad_id=0, mask_id=10,
                  device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
                  writer=None, max_grad_norm=1.0, grad_accum=accum,
                  diag_every=10**9, schedule_steps=1)
            self.assertTrue(torch.isfinite(head.detach()).all())
        self.assertFalse(torch.equal(before, head.detach()))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "c18.pt"
            save_checkpoint(path, model, cfg, 32, step=1,
                            tokenizer_meta={"type": "char"}, save_dtype="fp32")
            blob = torch.load(path, map_location="cpu", weights_only=False)
            self.assertTrue(blob["cfg"]["freeze_frontend_txt"])
            restored = MultimodalJEPA(cfg, 32)
            self.assertTrue(all(not p.requires_grad
                                for p in restored.text_online.frontend.parameters()))


if __name__ == "__main__":
    unittest.main()
