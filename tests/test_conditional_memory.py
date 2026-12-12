import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from model.conditional_memory import ConditionalSampleMemory, HardPairTokenBank
from model.sample_contrast import (
    SampleContrastiveHead,
    sample_level_losses,
    source_margin_loss,
)
from tests.test_native_pool_distill import _DummyText, _DummyVision


def _unit_memory(**overrides):
    kwargs = dict(
        dim=4, fresh_size=8, hard_size=8, stats_size=8,
        hard_tau=0.9, hard_max_age=100, hard_max_per_cluster=4,
        min_count=2)
    kwargs.update(overrides)
    return ConditionalSampleMemory(**kwargs)


class ConditionalMemoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_fresh_hard_and_stats_are_separate(self):
        mem = _unit_memory()
        img = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        txt = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        mem.update(img, txt)
        self.assertEqual(mem.fresh_image.count, 1)
        self.assertEqual(mem.stats_image.count, 1)
        self.assertEqual(mem.hard_image.count, 0)
        self.assertEqual(mem.hard_text.count, 0)

        mem.update(img, txt)
        self.assertEqual(mem.hard_image.count, 1)
        self.assertEqual(mem.hard_text.count, 1)
        self.assertEqual(mem.contrast_queue("image").size.item(), 3)
        self.assertEqual(mem.contrast_queue("text").size.item(), 3)
        self.assertEqual(mem.stats_queue("image").size.item(), 2)

    def test_orthogonal_rows_do_not_enter_hard(self):
        mem = _unit_memory()
        mem.update(torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
                   torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
        mem.update(torch.tensor([[0.0, 1.0, 0.0, 0.0]]),
                   torch.tensor([[0.0, 1.0, 0.0, 0.0]]))
        self.assertEqual(mem.hard_image.count, 0)
        self.assertEqual(mem.hard_text.count, 0)

    def test_hard_rows_expire_by_age(self):
        mem = _unit_memory(hard_max_age=1)
        img = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        txt = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        mem.update(img, txt)
        mem.update(img, txt)
        self.assertEqual(mem.hard_image.count, 1)
        ortho_i = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
        ortho_t = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
        mem.update(ortho_i, ortho_t)
        self.assertEqual(mem.hard_image.count, 1)
        ortho2_i = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
        ortho2_t = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
        mem.update(ortho2_i, ortho2_t)
        self.assertEqual(mem.hard_image.count, 0)

    def test_cluster_quota_limits_hard_rows(self):
        mem = _unit_memory(hard_max_per_cluster=1, hard_max_age=100)
        img = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        txt = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        mem.update(img, txt, cluster_ids=torch.tensor([0]))
        mem.update(img, txt, cluster_ids=torch.tensor([0]))
        mem.update(img, txt, cluster_ids=torch.tensor([0]))
        self.assertEqual(mem.hard_image.count, 1)
        self.assertEqual(mem.hard_text.count, 1)

    def test_state_dict_roundtrip(self):
        mem = _unit_memory()
        img = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        txt = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        mem.update(img, txt)
        mem.update(img, txt)
        state = {k: v.clone() for k, v in mem.state_dict().items()}
        restored = _unit_memory()
        missing = restored.load_state_dict(state, strict=False)
        self.assertFalse(missing.missing_keys)
        self.assertFalse(missing.unexpected_keys)
        torch.testing.assert_close(mem.fresh_image.snapshot(),
                                   restored.fresh_image.snapshot())
        torch.testing.assert_close(mem.hard_image.snapshot(),
                                   restored.hard_image.snapshot())
        self.assertEqual(int(mem.step), int(restored.step))
        self.assertEqual(int(mem.next_sample_id), int(restored.next_sample_id))

    def test_b1_g4_loss_uses_fresh_and_hard_but_stats_for_anti(self):
        mem = _unit_memory()
        for _ in range(4):
            mem.update(torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
                       torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
        head = SampleContrastiveHead(4, 4, shared=True, kind="linear")
        with torch.no_grad():
            head.shared_proj.net.weight.copy_(torch.eye(4))
        pool_i = torch.tensor([[1.0, 0.0, 0.0, 0.0]], requires_grad=True)
        pool_t = torch.tensor([[1.0, 0.0, 0.0, 0.0]], requires_grad=True)
        paired = torch.tensor([True])
        loss, anti, info, pending_i, pending_t = sample_level_losses(
            head, pool_i, pool_t, paired,
            mem.contrast_queue("image"), mem.contrast_queue("text"),
            contrast_weight=1.0, anti_weight=1.0, temperature=0.07, bias=-10.0,
            min_queue=2, var_gamma=1.0, cov_weight=1.0, min_count=2, eps=1e-6,
            loss_mode="infonce",
            anti_queue_i=mem.stats_queue("image"),
            anti_queue_t=mem.stats_queue("text"))
        self.assertTrue(info["contrast_valid"])
        expected_keys = 1 + int(mem.contrast_queue("image").size)
        self.assertEqual(int(info["contrast_n_key"]), expected_keys)
        self.assertEqual(int(info["anti_image"]["n"]),
                         1 + int(mem.stats_queue("image").size))
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(anti))
        (loss + anti).backward()
        self.assertIsNotNone(pool_i.grad)
        self.assertTrue(torch.isfinite(pool_i.grad).all())
        self.assertIsNotNone(pool_t.grad)
        self.assertTrue(torch.isfinite(pool_t.grad).all())


    def test_source_margin_prefers_correct_source(self):
        head = SampleContrastiveHead(4, 4, shared=True, kind="linear")
        with torch.no_grad():
            head.shared_proj.net.weight.copy_(torch.eye(4))
        paired = torch.tensor([True])
        neg = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
        correct_i = torch.tensor([[1.0, 0.0, 0.0, 0.0]], requires_grad=True)
        correct_t = torch.tensor([[1.0, 0.0, 0.0, 0.0]], requires_grad=True)
        loss_ok, info_ok = source_margin_loss(
            head, correct_i, correct_t, paired, neg, neg,
            margin=0.1, mode="both")
        self.assertTrue(info_ok["valid"])
        wrong_i = torch.tensor([[0.0, 1.0, 0.0, 0.0]], requires_grad=True)
        wrong_t = torch.tensor([[0.0, 1.0, 0.0, 0.0]], requires_grad=True)
        loss_bad, info_bad = source_margin_loss(
            head, wrong_i, wrong_t, paired, neg, neg,
            margin=0.1, mode="both")
        self.assertTrue(info_bad["valid"])
        self.assertLess(float(loss_ok), float(loss_bad))
        loss_ok.backward()
        self.assertIsNotNone(correct_i.grad)
        self.assertIsNotNone(correct_t.grad)
        self.assertTrue(torch.isfinite(correct_i.grad).all())
        self.assertTrue(torch.isfinite(correct_t.grad).all())

    def test_source_margin_bypasses_without_negatives(self):
        head = SampleContrastiveHead(4, 4, shared=True, kind="linear")
        pool = torch.zeros(1, 4)
        loss, info = source_margin_loss(
            head, pool, pool, torch.tensor([True]),
            torch.zeros(0, 4), torch.zeros(0, 4), mode="both")
        self.assertEqual(float(loss), 0.0)
        self.assertFalse(info["valid"])

    def test_source_margin_teacher_gate_blocks_same_semantics(self):
        head = SampleContrastiveHead(4, 4, shared=True, kind="linear")
        with torch.no_grad():
            head.shared_proj.net.weight.copy_(torch.eye(4))
        e0 = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        e1 = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
        paired = torch.tensor([True])
        neg_rows = torch.cat([e0, e1], dim=0)
        teacher_neg = torch.cat([e0, e1], dim=0)
        ungated, _ = source_margin_loss(
            head, e0, e0, paired, neg_rows, neg_rows,
            margin=0.1, mode="txt_from_img", teacher_gate=False)
        gated, info = source_margin_loss(
            head, e0, e0, paired, neg_rows, neg_rows,
            margin=0.1, mode="txt_from_img",
            query_teacher_t=e0, neg_i_teacher=teacher_neg,
            teacher_fn_tau=0.9, teacher_gate=True)
        self.assertTrue(info["valid"])
        self.assertEqual(int(info["teacher_blocked_t2i"]), 1)
        self.assertLess(float(gated), float(ungated))

    def test_source_margin_gate_all_blocked_bypasses(self):
        head = SampleContrastiveHead(4, 4, shared=True, kind="linear")
        e0 = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        paired = torch.tensor([True])
        loss, info = source_margin_loss(
            head, e0, e0, paired, e0, e0,
            margin=0.1, mode="txt_from_img",
            query_teacher_t=e0, neg_i_teacher=e0,
            teacher_fn_tau=0.9, teacher_gate=True)
        self.assertEqual(float(loss), 0.0)
        self.assertFalse(info["valid"])
        self.assertEqual(int(info["teacher_blocked_t2i"]), 1)

    def test_cf_bank_stores_teacher_aux_for_gate(self):
        mem = _unit_memory(
            cf_tau=0.5, cf_min_count=1, teacher_audit_enable=True,
            teacher_anchor_size=8, teacher_audit_size=8,
            teacher_tau_agree=0.9, teacher_tau_disagree=0.5,
            teacher_fn_tau=0.99)
        img = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        txt = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        mem.update(
            img, txt, teacher_image=img, teacher_text=txt,
            student_image=img, student_text=txt)
        mem.update(
            img, txt, teacher_image=img, teacher_text=txt,
            student_image=img, student_text=txt)
        rows, teacher_rows = mem.cf_negatives_with_teacher("image")
        self.assertGreater(int(rows.size(0)), 0)
        self.assertIsNotNone(teacher_rows)
        self.assertEqual(int(teacher_rows.size(0)), int(rows.size(0)))
        torch.testing.assert_close(teacher_rows, img.repeat(rows.size(0), 1))

    def test_cf_bank_uses_confusable_cross_modal_rows(self):
        mem = _unit_memory(cf_tau=0.5)
        img = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        txt = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        mem.update(img, txt)
        self.assertEqual(mem.cf_image.count, 0)
        mem.update(img, txt)
        self.assertEqual(mem.cf_image.count, 1)
        self.assertEqual(mem.cf_text.count, 1)

    def test_hard_pair_token_bank_fifo_and_state(self):
        bank = HardPairTokenBank(capacity=2, dim=4, max_len=3)
        tokens = torch.randn(2, 3, 4)
        valid = torch.ones(2, 3, dtype=torch.bool)
        keys = torch.randn(2, 4)
        teacher = torch.randn(2, 4)
        bank.update(tokens, valid, keys, teacher)
        self.assertEqual(bank.count, 2)
        snap = bank.snapshot()
        self.assertEqual(tuple(snap[0].shape), (2, 3, 4))
        self.assertEqual(tuple(snap[1].shape), (2, 3))
        self.assertTrue(bool(snap[4].all()))
        bank.update(torch.randn(1, 3, 4), torch.ones(1, 3, dtype=torch.bool),
                   torch.randn(1, 4))
        self.assertEqual(bank.count, 2)
        self.assertFalse(bool(bank.snapshot()[4].all()))
        state = {k: v.clone() for k, v in bank.state_dict().items()}
        restored = HardPairTokenBank(capacity=2, dim=4, max_len=3)
        restored.load_state_dict(state, strict=False)
        self.assertEqual(restored.count, 2)
        torch.testing.assert_close(restored.tokens, bank.tokens)

    def test_hard_pair_route_respects_min_count_before_decoder(self):
        from training.losses import hard_pair_token_routing_loss

        bank = HardPairTokenBank(capacity=2, dim=4, max_len=3)
        bank.update(torch.randn(1, 3, 4), torch.ones(1, 3, dtype=torch.bool),
                    torch.randn(1, 4))
        query_z = torch.randn(1, 3, 4, requires_grad=True)

        def _forbidden(*args, **kwargs):
            raise AssertionError("decoder path must be bypassed below min_count")

        loss, info = hard_pair_token_routing_loss(
            _forbidden, _forbidden, query_z, torch.zeros(1, 3, dtype=torch.long),
            torch.ones(1, 3, dtype=torch.bool), torch.zeros(()),
            torch.ones(1, 3, dtype=torch.bool), torch.randn(1, 4), bank,
            min_count=2)
        self.assertEqual(float(loss.detach()), 0.0)
        self.assertFalse(info["valid"])
        self.assertEqual(info["n_sources"], 0)

    def test_hard_pair_text_token_routing_selects_bank_source(self):
        from training.losses import hard_pair_text_token_routing_loss

        cfg = SimpleNamespace(rgb_normalization="none",
                              image_recon_reduction="pixel_mean")
        bank = HardPairTokenBank(capacity=2, dim=4, max_len=3)
        tokens = torch.stack([torch.zeros(3, 4), torch.ones(3, 4)])
        bank.update(tokens, torch.ones(2, 3, dtype=torch.bool),
                    torch.tensor([[1.0, 0.0, 0.0, 0.0],
                                  [0.0, 1.0, 0.0, 0.0]]))

        def reader(query, source, q_valid=None, source_valid=None):
            return source

        def decoder(z, valid=None):
            v = z.mean(dim=(1, 2)).reshape(1, 1, 1, 1)
            return v.expand(1, 3, 4, 4)

        query = torch.full((1, 3, 4), 0.75, requires_grad=True)
        own = (query.mean() - 0.5) ** 2
        loss, info = hard_pair_text_token_routing_loss(
            reader, decoder, query, torch.zeros(1, 3, 4, 4),
            torch.ones(1, 3, dtype=torch.bool), own,
            torch.ones(1, 3, dtype=torch.bool),
            torch.tensor([0.0, 1.0, 0.0, 0.0]), bank, cfg)
        self.assertTrue(info["valid"])
        self.assertEqual(info["hard_index"], 1)
        self.assertAlmostEqual(info["own_mse"], 0.0625, places=5)
        self.assertAlmostEqual(info["other_mse"], 1.0, places=5)
        expected = torch.nn.functional.softplus(torch.tensor(-0.9375))
        self.assertAlmostEqual(float(loss.detach()), float(expected), places=5)
        loss.backward()
        self.assertIsNotNone(query.grad)
        self.assertGreater(float(query.grad.abs().sum()), 0.0)

    def test_hard_pair_text_token_teacher_gate_falls_back(self):
        from training.losses import hard_pair_text_token_routing_loss

        cfg = SimpleNamespace(rgb_normalization="none",
                              image_recon_reduction="pixel_mean")
        bank = HardPairTokenBank(capacity=2, dim=4, max_len=3)
        tokens = torch.stack([torch.zeros(3, 4), torch.ones(3, 4)])
        bank.update(tokens, torch.ones(2, 3, dtype=torch.bool),
                    torch.tensor([[1.0, 0.0, 0.0, 0.0],
                                  [0.0, 1.0, 0.0, 0.0]]),
                    teacher_keys=torch.tensor([[0.0, 1.0, 0.0, 0.0],
                                               [1.0, 0.0, 0.0, 0.0]]))

        def reader(query, source, q_valid=None, source_valid=None):
            return source

        def decoder(z, valid=None):
            v = z.mean(dim=(1, 2)).reshape(1, 1, 1, 1)
            return v.expand(1, 3, 4, 4)

        query = torch.randn(1, 3, 4)
        loss, info = hard_pair_text_token_routing_loss(
            reader, decoder, query, torch.zeros(1, 3, 4, 4),
            torch.ones(1, 3, dtype=torch.bool), torch.tensor(0.5),
            torch.ones(1, 3, dtype=torch.bool),
            torch.tensor([0.0, 1.0, 0.0, 0.0]), bank, cfg,
            teacher_query=torch.tensor([1.0, 0.0, 0.0, 0.0]),
            teacher_gate=True, teacher_fn_tau=0.9)
        self.assertTrue(info["valid"])
        self.assertEqual(info["teacher_blocked"], 1)
        self.assertEqual(info["hard_index"], 0)
        self.assertTrue(torch.isfinite(loss))

    def test_hard_pair_text_token_routing_bypass(self):
        from training.losses import hard_pair_text_token_routing_loss

        cfg = SimpleNamespace(rgb_normalization="none",
                              image_recon_reduction="pixel_mean")
        bank = HardPairTokenBank(capacity=2, dim=4, max_len=3)
        bank.update(torch.zeros(1, 3, 4), torch.ones(1, 3, dtype=torch.bool),
                    torch.tensor([[1.0, 0.0, 0.0, 0.0]]))

        def forbidden(*args, **kwargs):
            raise AssertionError("decoder path must be bypassed")

        query = torch.randn(1, 3, 4, requires_grad=True)
        loss, info = hard_pair_text_token_routing_loss(
            forbidden, forbidden, query, torch.zeros(1, 3, 4, 4),
            torch.ones(1, 3, dtype=torch.bool), torch.zeros(()),
            torch.ones(1, 3, dtype=torch.bool),
            torch.tensor([1.0, 0.0, 0.0, 0.0]), bank, cfg, min_count=2)
        self.assertEqual(float(loss.detach()), 0.0)
        self.assertFalse(info["valid"])
        loss2, info2 = hard_pair_text_token_routing_loss(
            forbidden, forbidden, torch.randn(2, 3, 4),
            torch.zeros(2, 3, 4, 4), torch.ones(2, 3, dtype=torch.bool),
            torch.zeros(()), torch.ones(2, 3, dtype=torch.bool),
            torch.randn(2, 4), bank, cfg, min_count=1)
        self.assertEqual(float(loss2.detach()), 0.0)
        self.assertFalse(info2["valid"])

    def test_hard_pair_text_token_config_validation(self):
        from model.config import build_config

        cfg = build_config(
            "tiny", sample_contrast_weight=0.05,
            conditional_memory_enable=True,
            hard_pair_text_token_enable=True,
            hard_pair_text_token_weight=0.05,
            hard_pair_text_token_capacity=4,
            hard_pair_text_token_min_count=1)
        self.assertEqual(cfg.hard_pair_text_token_margin, 0.0)
        with self.assertRaises(ValueError):
            build_config("tiny", hard_pair_text_token_weight=0.1)
        with self.assertRaises(ValueError):
            build_config(
                "tiny", sample_contrast_weight=0.05,
                conditional_memory_enable=True,
                hard_pair_text_token_enable=True,
                hard_pair_text_token_capacity=2,
                hard_pair_text_token_min_count=3)

    def test_teacher_audit_anchor_and_disagreement(self):
        mem = _unit_memory(
            teacher_audit_enable=True, teacher_anchor_size=8,
            teacher_audit_size=8, teacher_tau_agree=0.9,
            teacher_tau_disagree=0.5, teacher_fn_tau=0.99)
        img = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        txt = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        mem.update(
            img, txt,
            teacher_image=img, teacher_text=txt,
            student_image=img, student_text=txt)
        self.assertEqual(mem.teacher_anchor.count, 1)
        self.assertEqual(mem.teacher_audit.count, 0)
        neg = -img
        mem.update(
            img, txt,
            teacher_image=neg, teacher_text=neg,
            student_image=img, student_text=txt)
        self.assertEqual(mem.teacher_audit.count, 1)
        diag = mem.diagnostics()
        self.assertEqual(diag["teacher_audit_enable"], 1)
        self.assertEqual(diag["teacher_anchor_count"], 1)
        self.assertEqual(diag["teacher_audit_count"], 1)

    def test_teacher_audit_flags_cross_sample_false_negatives(self):
        mem = _unit_memory(
            teacher_audit_enable=True, teacher_anchor_size=8,
            teacher_audit_size=8, teacher_tau_agree=0.9,
            teacher_tau_disagree=0.5, teacher_fn_tau=0.9)
        img = torch.tensor([[1.0, 0.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0, 0.0]])
        txt = torch.tensor([[0.0, 1.0, 0.0, 0.0],
                            [1.0, 0.0, 0.0, 0.0]])
        mem.update(
            img, txt,
            teacher_image=img, teacher_text=txt,
            student_image=img, student_text=txt)
        self.assertGreaterEqual(int(mem.diagnostics()["teacher_fn_candidates"]), 2)
        self.assertGreater(int(mem.teacher_audit.count), 0)

    def test_teacher_audit_state_roundtrip(self):
        mem = _unit_memory(
            teacher_audit_enable=True, teacher_anchor_size=8,
            teacher_audit_size=8, teacher_tau_agree=0.9,
            teacher_tau_disagree=0.5, teacher_fn_tau=0.99)
        img = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        txt = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        mem.update(
            img, txt, teacher_image=img, teacher_text=txt,
            student_image=img, student_text=txt)
        state = {k: v.clone() for k, v in mem.state_dict().items()}
        restored = _unit_memory(
            teacher_audit_enable=True, teacher_anchor_size=8,
            teacher_audit_size=8, teacher_tau_agree=0.9,
            teacher_tau_disagree=0.5, teacher_fn_tau=0.99)
        restored.load_state_dict(state, strict=False)
        self.assertEqual(restored.teacher_anchor.count, 1)
        torch.testing.assert_close(
            restored.teacher_anchor.teacher_image,
            mem.teacher_anchor.teacher_image)


class ConditionalMemoryModelTests(unittest.TestCase):
    def setUp(self):
        # tiny CPU 协方差的多线程 eigvalsh 可能因病态重复特征值不收敛；
        # 单线程同时使这些前反向测试更快、更确定。不影响 GPU 生产路径。
        self._old_torch_threads = torch.get_num_threads()
        self._old_rng_state = torch.get_rng_state()
        torch.set_num_threads(1)
        torch.manual_seed(20261211)

    def tearDown(self):
        torch.set_rng_state(self._old_rng_state)
        torch.set_num_threads(self._old_torch_threads)

    def test_cf_min_count_one_is_valid_for_single_source_margin(self):
        from model.config import build_config

        cfg = build_config(
            "tiny", conditional_memory_enable=True,
            sample_contrast_weight=0.1, source_margin_weight=0.1,
            conditional_memory_cf_size=1, conditional_memory_cf_min_count=1)
        self.assertEqual(cfg.conditional_memory_cf_min_count, 1)

    def test_tiny_b1_g4_forward_backward_and_commit(self):
        torch.manual_seed(20261211)
        from model.config import build_config
        from model.jepa import MultimodalJEPA

        cfg = build_config(
            "tiny", image_size=32, patch_size=16, dim=16, hidden_dim=16,
            depth=1, heads=4, flow_heads=2, flow_depth=1, text_max_len=4,
            psi_enabled=False, anchor_frozen=True, cross_mask=False,
            flow_enabled=False, score_enabled=False, gram_anchor_weight=0.0,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            sample_contrast_weight=0.05, sample_contrast_min_queue=2,
            sample_contrast_queue_size=8, sample_anticollapse_weight=0.05,
            sample_anticollapse_min_count=2,
            conditional_memory_enable=True, conditional_memory_fresh_size=4,
            conditional_memory_hard_size=4, conditional_memory_stats_size=4,
            conditional_memory_hard_tau=0.9, conditional_memory_hard_max_age=8,
            conditional_memory_hard_max_per_cluster=2,
            conditional_memory_min_count=2)
        model = MultimodalJEPA(cfg, 32)
        model.train()
        optimizer = torch.optim.SGD(
            [p for p in model.parameters() if p.requires_grad], lr=1e-3)
        for step in (1, 2):
            model._reset_ac_buffer()
            for _ in range(4):
                batch = (torch.randn(1, 3, 32, 32),
                         torch.tensor([[2, 7, 8, 3]]))
                loss, _, _ = model(*batch, pad_id=0, mask_id=4, step=step)
                self.assertTrue(torch.isfinite(loss))
                (loss / 4.0).backward()
            optimizer.step()
            optimizer.zero_grad()
            model.commit_sample_queue()
            diag = model.conditional_memory.diagnostics()
            self.assertEqual(diag["conditional_fresh_image"], 4)
            self.assertEqual(diag["conditional_fresh_text"], 4)
            self.assertEqual(diag["conditional_stats_image"], 4)
            self.assertEqual(diag["conditional_stats_text"], 4)
        self.assertGreaterEqual(
            int(model.conditional_memory.contrast_queue("image").size), 4)

    def test_tiny_source_margin_becomes_valid_after_cf_rows_exist(self):
        from model.config import build_config
        from model.jepa import MultimodalJEPA

        cfg = build_config(
            "tiny", image_size=32, patch_size=16, dim=16, hidden_dim=16,
            depth=1, heads=4, flow_heads=2, flow_depth=1, text_max_len=4,
            psi_enabled=False, anchor_frozen=True, cross_mask=False,
            flow_enabled=False, score_enabled=False, gram_anchor_weight=0.0,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            sample_contrast_weight=0.05, sample_contrast_min_queue=2,
            sample_contrast_queue_size=8, sample_anticollapse_weight=0.0,
            conditional_memory_enable=True, conditional_memory_fresh_size=4,
            conditional_memory_hard_size=4, conditional_memory_stats_size=4,
            conditional_memory_hard_tau=0.9, conditional_memory_hard_max_age=8,
            conditional_memory_hard_max_per_cluster=2,
            conditional_memory_min_count=2,
            conditional_memory_cf_size=4, conditional_memory_cf_tau=-1.0,
            conditional_memory_cf_max_age=8,
            conditional_memory_cf_max_per_cluster=2,
            conditional_memory_cf_min_count=2,
            source_margin_weight=0.05, source_margin_margin=0.5,
            source_margin_mode="both")
        model = MultimodalJEPA(cfg, 32)
        model.train()
        optimizer = torch.optim.SGD(
            [p for p in model.parameters() if p.requires_grad], lr=1e-3)
        for step in (1, 2):
            model._reset_ac_buffer()
            for _ in range(4):
                batch = (torch.randn(1, 3, 32, 32),
                         torch.tensor([[2, 7, 8, 3]]))
                loss, _, _ = model(*batch, pad_id=0, mask_id=4, step=step)
                (loss / 4.0).backward()
            optimizer.step()
            optimizer.zero_grad()
            model.commit_sample_queue()
        self.assertGreater(int(model.conditional_memory.cf_image.count), 0)
        self.assertGreater(int(model.conditional_memory.cf_text.count), 0)
        model._reset_ac_buffer()
        batch = (torch.randn(1, 3, 32, 32), torch.tensor([[2, 7, 8, 3]]))
        loss, parts, _ = model(*batch, pad_id=0, mask_id=4, step=3)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("source_margin", parts)
        self.assertGreater(float(parts["source_margin"].detach()), 0.0)
        loss.backward()
        grad = model.sample_contrast.image_proj.net[0].weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())

    def test_tiny_teacher_audit_records_after_commit(self):
        from model.config import build_config
        from model.jepa import MultimodalJEPA

        cfg = build_config(
            "tiny", image_size=32, patch_size=16, dim=16, hidden_dim=16,
            depth=1, heads=4, flow_heads=2, flow_depth=1, text_max_len=4,
            psi_enabled=False, anchor_frozen=True, cross_mask=False,
            flow_enabled=False, score_enabled=False, gram_anchor_weight=0.0,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            image_frontend="siglip2", freeze_vision=True,
            freeze_frontend_img=True, text_frontend="siglip2_text",
            freeze_text_tower=True, freeze_frontend_txt=True,
            teacher_global_token=True, teacher_audit_enable=True,
            teacher_audit_anchor_size=4, teacher_audit_audit_size=4,
            teacher_audit_tau_agree=1.0, teacher_audit_tau_disagree=0.99,
            teacher_audit_fn_tau=1.0,
            sample_contrast_weight=0.05, sample_contrast_min_queue=2,
            sample_contrast_queue_size=8, sample_anticollapse_weight=0.0,
            conditional_memory_enable=True, conditional_memory_fresh_size=4,
            conditional_memory_hard_size=4, conditional_memory_stats_size=4,
            conditional_memory_hard_tau=0.9, conditional_memory_hard_max_age=8,
            conditional_memory_hard_max_per_cluster=2,
            conditional_memory_min_count=2)
        with patch(
                "transformers.AutoConfig.from_pretrained",
                return_value=SimpleNamespace(model_type="siglip")), patch(
                "transformers.SiglipVisionModel.from_pretrained",
                return_value=_DummyVision(hidden=16)), patch(
                "transformers.AutoModel.from_pretrained",
                return_value=SimpleNamespace(
                    text_model=_DummyText(vocab=32, hidden=16))):
            model = MultimodalJEPA(cfg, 32)
        model.train()
        model._reset_ac_buffer()
        batch = (torch.randn(1, 3, 32, 32), torch.tensor([[2, 7, 8, 3]]))
        loss, _, _ = model(*batch, pad_id=0, mask_id=4, step=1)
        loss.backward()
        model.commit_sample_queue()
        diag = model.conditional_memory.diagnostics()
        self.assertEqual(diag["teacher_audit_enable"], 1)
        self.assertGreater(
            diag["teacher_anchor_count"] + diag["teacher_audit_count"], 0)

    def test_tiny_hard_pair_token_routing_after_commit(self):
        torch.manual_seed(1234)
        from model.config import build_config
        from model.jepa import MultimodalJEPA

        cfg = build_config(
            "tiny", image_size=32, patch_size=16, dim=16, hidden_dim=16,
            depth=1, heads=4, flow_heads=2, flow_depth=1, text_max_len=4,
            psi_enabled=False, anchor_frozen=True, cross_mask=False,
            flow_enabled=False, score_enabled=False, gram_anchor_weight=0.0,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            sample_contrast_weight=0.05, sample_contrast_min_queue=2,
            sample_contrast_queue_size=8, sample_anticollapse_weight=0.0,
            conditional_memory_enable=True, conditional_memory_fresh_size=4,
            conditional_memory_hard_size=4, conditional_memory_stats_size=4,
            conditional_memory_hard_tau=0.9, conditional_memory_hard_max_age=8,
            conditional_memory_hard_max_per_cluster=2,
            conditional_memory_min_count=2,
            hard_pair_token_enable=True, hard_pair_token_weight=0.05,
            hard_pair_token_margin=0.1, hard_pair_token_capacity=4,
            hard_pair_token_min_count=1, hard_pair_token_teacher_gate=True)
        model = MultimodalJEPA(cfg, 32)
        model.train()
        optimizer = torch.optim.SGD(
            [p for p in model.parameters() if p.requires_grad], lr=1e-3)
        model._reset_ac_buffer()
        for _ in range(4):
            batch = (torch.randn(1, 3, 32, 32),
                     torch.tensor([[2, 7, 8, 3]]))
            loss, _, _ = model(*batch, pad_id=0, mask_id=4, step=1)
            (loss / 4.0).backward()
        optimizer.step()
        optimizer.zero_grad()
        model.commit_sample_queue()
        self.assertGreater(int(model.hard_pair_token_bank.count), 0)
        model._reset_ac_buffer()
        batch = (torch.randn(1, 3, 32, 32), torch.tensor([[2, 7, 8, 3]]))
        loss, parts, _ = model(*batch, pad_id=0, mask_id=4, step=2)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("hard_pair_token", parts)
        self.assertGreater(float(parts["hard_pair_token"].detach()), 0.0)

    def test_tiny_symmetric_hard_pair_token_routing_after_commit(self):
        torch.manual_seed(4321)
        from model.config import build_config
        from model.jepa import MultimodalJEPA

        cfg = build_config(
            "tiny", image_size=32, patch_size=16, dim=16, hidden_dim=16,
            depth=1, heads=4, flow_heads=2, flow_depth=1, text_max_len=4,
            psi_enabled=False, anchor_frozen=True, cross_mask=False,
            flow_enabled=False, score_enabled=False, gram_anchor_weight=0.0,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            sample_contrast_weight=0.05, sample_contrast_min_queue=2,
            sample_contrast_queue_size=8, sample_anticollapse_weight=0.0,
            conditional_memory_enable=True, conditional_memory_fresh_size=4,
            conditional_memory_hard_size=4, conditional_memory_stats_size=4,
            conditional_memory_hard_tau=0.9, conditional_memory_hard_max_age=8,
            conditional_memory_hard_max_per_cluster=2,
            conditional_memory_min_count=2,
            hard_pair_text_token_enable=True,
            hard_pair_text_token_weight=0.05,
            hard_pair_text_token_margin=0.0,
            hard_pair_text_token_capacity=4,
            hard_pair_text_token_min_count=1,
            hard_pair_text_token_teacher_gate=False)
        model = MultimodalJEPA(cfg, 32)
        model.train()
        optimizer = torch.optim.SGD(
            [p for p in model.parameters() if p.requires_grad], lr=1e-3)
        model._reset_ac_buffer()
        for _ in range(4):
            batch = (torch.randn(1, 3, 32, 32),
                     torch.tensor([[2, 7, 8, 3]]))
            loss, _, _ = model(*batch, pad_id=0, mask_id=4, step=1)
            (loss / 4.0).backward()
        optimizer.step()
        optimizer.zero_grad()
        model.commit_sample_queue()
        self.assertGreater(int(model.hard_pair_text_token_bank.count), 0)
        state = {k: v.clone() for k, v in model.state_dict().items()}
        restored = MultimodalJEPA(cfg, 32)
        restored.load_state_dict_for_restore(state, strict=False)
        self.assertEqual(int(restored.hard_pair_text_token_bank.count),
                         int(model.hard_pair_text_token_bank.count))
        model._reset_ac_buffer()
        batch = (torch.randn(1, 3, 32, 32), torch.tensor([[2, 7, 8, 3]]))
        loss, parts, _ = model(*batch, pad_id=0, mask_id=4, step=2)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("hard_pair_text_token", parts)
        self.assertGreater(
            float(parts["hard_pair_text_token"].detach()), 0.0)

    def test_tiny_audit_gated_cf_source_margin_wiring(self):
        from model.config import build_config
        from model.jepa import MultimodalJEPA

        cfg = build_config(
            "tiny", image_size=32, patch_size=16, dim=16, hidden_dim=16,
            depth=1, heads=4, flow_heads=2, flow_depth=1, text_max_len=4,
            psi_enabled=False, anchor_frozen=True, cross_mask=False,
            flow_enabled=False, score_enabled=False, gram_anchor_weight=0.0,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            image_frontend="siglip2", freeze_vision=True,
            freeze_frontend_img=True, text_frontend="siglip2_text",
            freeze_text_tower=True, freeze_frontend_txt=True,
            teacher_global_token=True, teacher_audit_enable=True,
            teacher_audit_anchor_size=4, teacher_audit_audit_size=4,
            teacher_audit_tau_agree=1.0, teacher_audit_tau_disagree=0.99,
            teacher_audit_fn_tau=1.0,
            sample_contrast_weight=0.05, sample_contrast_min_queue=2,
            sample_contrast_queue_size=8, sample_anticollapse_weight=0.0,
            conditional_memory_enable=True, conditional_memory_fresh_size=4,
            conditional_memory_hard_size=4, conditional_memory_stats_size=4,
            conditional_memory_hard_tau=0.9, conditional_memory_hard_max_age=8,
            conditional_memory_hard_max_per_cluster=2,
            conditional_memory_min_count=2,
            conditional_memory_cf_size=4, conditional_memory_cf_tau=-1.0,
            conditional_memory_cf_max_age=8,
            conditional_memory_cf_max_per_cluster=2,
            conditional_memory_cf_min_count=2,
            source_margin_weight=0.05, source_margin_margin=0.5,
            source_margin_mode="both", source_margin_teacher_gate=True)
        with patch(
                "transformers.AutoConfig.from_pretrained",
                return_value=SimpleNamespace(model_type="siglip")), patch(
                "transformers.SiglipVisionModel.from_pretrained",
                return_value=_DummyVision(hidden=16)), patch(
                "transformers.AutoModel.from_pretrained",
                return_value=SimpleNamespace(
                    text_model=_DummyText(vocab=32, hidden=16))):
            model = MultimodalJEPA(cfg, 32)
        model.train()
        optimizer = torch.optim.SGD(
            [p for p in model.parameters() if p.requires_grad], lr=1e-3)
        model._reset_ac_buffer()
        for _ in range(4):
            batch = (torch.randn(1, 3, 32, 32),
                     torch.tensor([[2, 7, 8, 3]]))
            loss, _, _ = model(*batch, pad_id=0, mask_id=4, step=1)
            (loss / 4.0).backward()
        optimizer.step()
        optimizer.zero_grad()
        model.commit_sample_queue()
        rows, teacher_rows = model.conditional_memory.cf_negatives_with_teacher(
            "image")
        self.assertGreater(int(rows.size(0)), 0)
        self.assertIsNotNone(teacher_rows)
        model._reset_ac_buffer()
        batch = (torch.randn(1, 3, 32, 32), torch.tensor([[2, 7, 8, 3]]))
        loss, parts, _ = model(*batch, pad_id=0, mask_id=4, step=2)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(parts["source_margin"].detach()), 0.0)


if __name__ == "__main__":
    unittest.main()
