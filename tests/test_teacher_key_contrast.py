import unittest

import torch

from model.jepa import prefixed_module_keys
from model.representation import hybrid_sample_z, teacher_bank_key
from model.sample_contrast import (
    SampleContrastiveHead,
    SampleQueue,
    TokenIdentityReadout,
    extract_linear_proj_weight,
    frozen_bank_contrast_loss,
    siglip_pairwise_loss,
    teacher_key_contrast_loss,
)


def _identity_head(dim):
    head = SampleContrastiveHead(dim, dim, shared=True, kind="linear")
    with torch.no_grad():
        head.shared_proj.net.weight.copy_(torch.eye(dim))
    return head


def _queue(rows, capacity=None):
    q = SampleQueue(capacity or max(4, rows.size(0)), rows.size(1))
    q.enqueue(rows)
    return q


class TeacherKeyContrastTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.d = 8
        self.n = 6
        self.g_i = torch.randn(self.n, self.d)
        self.g_t = torch.randn(self.n, self.d)
        self.head = _identity_head(self.d)

    def _run(self, qi, qt, ki, kt, ki_q, kt_q, qq_i, qq_t, paired, **kw):
        return teacher_key_contrast_loss(
            self.head, qi, qt, ki, kt, paired, ki_q, kt_q, qq_i, qq_t,
            temperature=0.07, bias=-10.0, min_queue=2, loss_mode="siglip",
            center=kw.get("center", False), energy_weight=kw.get("energy_weight", 0.0),
            energy_gamma=kw.get("energy_gamma", 0.2))

    def test_aligned_queries_beat_constant_queries(self):
        paired = torch.ones(self.n, dtype=torch.bool)
        ki_q, kt_q = _queue(self.g_i), _queue(self.g_t)
        qq_i, qq_t = _queue(self.g_t), _queue(self.g_i)
        aligned, _, info, *_ = self._run(
            self.g_t, self.g_i, self.g_i, self.g_t, ki_q, kt_q, qq_i, qq_t, paired)
        constant = torch.ones(1, self.d)
        const, _, cinfo, *_ = self._run(
            constant, constant, self.g_i[:1], self.g_t[:1],
            _queue(self.g_i), _queue(self.g_t),
            _queue(self.g_t[:1]), _queue(self.g_i[:1]),
            torch.ones(1, dtype=torch.bool))
        self.assertTrue(info["valid"])
        self.assertTrue(cinfo["valid"])
        self.assertLess(float(aligned), float(const))

    def test_min_queue_bypasses_but_returns_pending(self):
        paired = torch.ones(1, dtype=torch.bool)
        empty_i, empty_t = SampleQueue(8, self.d), SampleQueue(8, self.d)
        zq_i, zq_t = SampleQueue(8, self.d), SampleQueue(8, self.d)
        loss, energy, info, pg_i, pg_t, q_i, q_t = self._run(
            self.g_t[:1], self.g_i[:1], self.g_i[:1], self.g_t[:1],
            empty_i, empty_t, zq_i, zq_t, paired)
        self.assertEqual(float(loss), 0.0)
        self.assertEqual(float(energy), 0.0)
        self.assertFalse(info["valid"])
        self.assertEqual(tuple(pg_i.shape), (1, self.d))
        self.assertEqual(tuple(pg_t.shape), (1, self.d))
        self.assertEqual(tuple(q_i.shape), (1, self.d))

    def test_centering_is_shift_invariant(self):
        paired = torch.ones(self.n, dtype=torch.bool)
        shift = 3.0
        base, *_ = self._run(
            self.g_t, self.g_i, self.g_i, self.g_t,
            _queue(self.g_i), _queue(self.g_t),
            _queue(self.g_t), _queue(self.g_i), paired, center=True)
        shifted, *_ = self._run(
            self.g_t + shift, self.g_i + shift,
            self.g_i + shift, self.g_t + shift,
            _queue(self.g_i + shift), _queue(self.g_t + shift),
            _queue(self.g_t + shift), _queue(self.g_i + shift),
            paired, center=True)
        self.assertTrue(torch.allclose(base, shifted, atol=1e-6))

    def test_b1_shape_and_gradients(self):
        paired = torch.ones(1, dtype=torch.bool)
        qi = self.g_t[:1].clone().requires_grad_(True)
        qt = self.g_i[:1].clone().requires_grad_(True)
        loss, energy, info, *_ = self._run(
            qi, qt, self.g_i[:1], self.g_t[:1],
            _queue(self.g_i[1:]), _queue(self.g_t[1:]),
            _queue(self.g_t[1:]), _queue(self.g_i[1:]), paired,
            energy_weight=0.1)
        self.assertTrue(info["valid"])
        self.assertTrue(torch.isfinite(loss))
        (loss + energy).backward()
        self.assertIsNotNone(qi.grad)
        self.assertTrue(torch.isfinite(qi.grad).all())
        self.assertIsNotNone(self.head.shared_proj.net.weight.grad)
        self.assertTrue(torch.isfinite(self.head.shared_proj.net.weight.grad).all())


class TeacherBankKeyTests(unittest.TestCase):
    def test_shape_center_and_unit_norm(self):
        torch.manual_seed(21)
        t, weight, queue = torch.randn(4, 8), torch.randn(3, 8), torch.randn(5, 8)
        key = teacher_bank_key(t, weight, queue)
        self.assertEqual(tuple(key.shape), (4, 3))
        self.assertTrue(torch.allclose(
            key.norm(dim=-1), torch.ones(4), atol=1e-5))
        mu = (queue @ weight.t()).mean(dim=0, keepdim=True)
        expected = torch.nn.functional.normalize(t @ weight.t() - mu, dim=-1)
        self.assertTrue(torch.allclose(key, expected, atol=1e-6))

    def test_empty_queue_and_dimension_errors(self):
        torch.manual_seed(22)
        t, weight = torch.randn(2, 8), torch.randn(3, 8)
        a = teacher_bank_key(t, weight, None)
        b = teacher_bank_key(t, weight, torch.zeros(0, 8))
        self.assertTrue(torch.allclose(a, b))
        with self.assertRaises(ValueError):
            teacher_bank_key(torch.randn(2, 7), weight)
        with self.assertRaises(ValueError):
            teacher_bank_key(t, weight, torch.randn(3, 7))


class HeadRestoreTests(unittest.TestCase):
    def test_sample_contrast_head_survives_restore(self):
        from model.config import build_config
        from model.jepa import MultimodalJEPA
        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
            patch_size=8, text_max_len=8, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, flow_enabled=False,
            score_enabled=False, token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, gram_anchor_weight=0.0,
            curriculum_enabled=False, pac_enabled=False, cross_mask=False,
            native_pool_distill_weight=0.0, native_pool_residual_weight=0.0,
            sample_contrast_weight=0.1, sample_contrast_proj_dim=8,
            sample_contrast_shared=True, sample_contrast_head_kind="linear")
        model = MultimodalJEPA(cfg, 32)
        with torch.no_grad():
            model.sample_contrast.shared_proj.net.weight.fill_(0.123)
        saved = model.state_dict()
        restored = MultimodalJEPA(cfg, 32)
        restored.load_state_dict_for_restore(saved)
        self.assertTrue(torch.equal(
            restored.sample_contrast.shared_proj.net.weight,
            model.sample_contrast.shared_proj.net.weight))


class HeadKeyPrefixTests(unittest.TestCase):
    def test_head_keys_are_prefixed_like_checkpoint(self):
        head = SampleContrastiveHead(8, 4, shared=True, kind="linear")
        keys = prefixed_module_keys(head, "sample_contrast.")
        self.assertEqual(keys, {"sample_contrast." + k for k in head.state_dict()})
        self.assertIn("sample_contrast.shared_proj.net.weight", keys)


class TokenReadoutTests(unittest.TestCase):
    def test_weights_sum_one_and_empty_mask(self):
        torch.manual_seed(3)
        readout = TokenIdentityReadout(8, 4)
        tokens = torch.randn(2, 5, 8)
        valid = torch.tensor([[1, 1, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
        out, w, pooled = readout(tokens, valid, return_weights=True)
        self.assertEqual(tuple(out.shape), (2, 4))
        self.assertTrue(torch.allclose(w[0].sum(), torch.tensor(1.0), atol=1e-6))
        self.assertEqual(float(w[1].sum()), 0.0)
        self.assertTrue(torch.equal(out[1], torch.zeros(4)))
        self.assertTrue(torch.equal(pooled[1], torch.zeros(8)))

    def test_b1_grad_and_nonuniform_weights(self):
        torch.manual_seed(4)
        readout = TokenIdentityReadout(8, 4)
        tokens = torch.randn(1, 3, 8)
        valid = torch.ones(1, 3, dtype=torch.bool)
        out = readout(tokens, valid)
        out.sum().backward()
        self.assertIsNotNone(readout.query.grad)
        self.assertTrue(torch.isfinite(readout.query.grad).all())
        self.assertIsNotNone(readout.proj.weight.grad)
        self.assertTrue(torch.isfinite(readout.proj.weight.grad).all())

    def test_head_none_matches_identity_head(self):
        torch.manual_seed(9)
        d = 8
        qi, qt = torch.randn(2, d), torch.randn(2, d)
        ki, kt = torch.randn(2, d), torch.randn(2, d)
        paired = torch.ones(2, dtype=torch.bool)
        kw = dict(temperature=0.07, bias=0.0, min_queue=2, loss_mode="infonce",
                  center=False)
        head = _identity_head(d)
        a = teacher_key_contrast_loss(
            head, qi, qt, ki, kt, paired, _queue(ki), _queue(kt),
            _queue(qi), _queue(qt), **kw)[0]
        b = teacher_key_contrast_loss(
            None, qi, qt, ki, kt, paired, _queue(ki), _queue(kt),
            _queue(qi), _queue(qt), **kw)[0]
        self.assertTrue(torch.allclose(a, b, atol=1e-6))


class FrozenBankTests(unittest.TestCase):
    def test_extract_shared_linear_weight(self):
        w = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        sd = {"frozen_bank_head.shared_proj.net.weight": w.to(torch.bfloat16)}
        out = extract_linear_proj_weight(sd, shared=True)
        self.assertEqual(tuple(out.shape), (3, 4))
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.allclose(out, w))

    def test_extract_rejects_missing_or_mismatched(self):
        with self.assertRaises(KeyError):
            extract_linear_proj_weight({}, shared=True)
        with self.assertRaises(ValueError):
            extract_linear_proj_weight(
                {"frozen_bank_head.shared_proj.net.weight": torch.zeros(4)}, shared=True)
        wi = torch.eye(3)
        wt = torch.eye(3) * 2
        with self.assertRaises(ValueError):
            extract_linear_proj_weight({
                "frozen_bank_head.image_proj.net.weight": wi,
                "frozen_bank_head.text_proj.net.weight": wt,
            }, shared=False)
        out = extract_linear_proj_weight({
            "frozen_bank_head.image_proj.net.weight": wi,
            "frozen_bank_head.text_proj.net.weight": wi.clone(),
        }, shared=False)
        self.assertTrue(torch.equal(out, wi))

    def test_b1_warmup_and_grad(self):
        torch.manual_seed(5)
        head = SampleContrastiveHead(16, 8, shared=True, kind="linear")
        fi, ft = torch.randn(1, 16), torch.randn(1, 16)
        qi, qt = SampleQueue(8, 16), SampleQueue(8, 16)
        loss, info, pi, pt = frozen_bank_contrast_loss(
            head, fi, ft, torch.ones(1, dtype=torch.bool), qi, qt,
            temperature=0.07, bias=0.0, min_queue=2, loss_mode="siglip", center=True)
        self.assertEqual(float(loss), 0.0)
        self.assertFalse(info["valid"])
        self.assertEqual(tuple(pi.shape), (1, 16))
        qi.enqueue(torch.randn(2, 16))
        qt.enqueue(torch.randn(2, 16))
        loss, info, pi, pt = frozen_bank_contrast_loss(
            head, fi, ft, torch.ones(1, dtype=torch.bool), qi, qt,
            temperature=0.07, bias=0.0, min_queue=2, loss_mode="siglip", center=True)
        self.assertTrue(info["valid"])
        loss.backward()
        grad = next(head.parameters()).grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())


class SiglipBalancedTests(unittest.TestCase):
    def test_balanced_siglip_prefers_aligned_query(self):
        torch.manual_seed(11)
        d = 256
        keys = torch.nn.functional.normalize(torch.randn(128, d), dim=-1)
        pos = torch.zeros(1, dtype=torch.long)
        aligned, _ = siglip_pairwise_loss(keys[0:1].clone(), keys, pos, 1 / 0.07, 0.0)
        const, _ = siglip_pairwise_loss(torch.zeros(1, d), keys, pos, 1 / 0.07, 0.0)
        self.assertLess(float(aligned), float(const))
        self.assertLess(float(aligned), 0.5)


class HybridSampleZTests(unittest.TestCase):
    def test_hybrid_algebra(self):
        torch.manual_seed(3)
        g_i, g_t = torch.randn(3, 8), torch.randn(3, 8)
        c_i, c_t = torch.randn(3, 8), torch.randn(3, 8)
        hi, ht = hybrid_sample_z(g_i, g_t, c_i, c_t, content_weight=0.0)
        self.assertEqual(tuple(hi.shape), (3, 16))
        self.assertEqual(tuple(ht.shape), (3, 16))
        self.assertTrue(torch.allclose(hi[:, :8], torch.nn.functional.normalize(g_i, dim=-1), atol=1e-6))
        self.assertTrue(torch.allclose(hi[:, 8:], torch.zeros(3, 8), atol=1e-6))
        hi2, ht2 = hybrid_sample_z(g_i, g_t, c_i, c_t, content_weight=0.5)
        self.assertTrue(torch.allclose(hi2[:, :8], torch.nn.functional.normalize(g_i, dim=-1), atol=1e-6))
        self.assertTrue(torch.allclose(hi2[:, 8:], 0.5 * torch.nn.functional.normalize(c_i, dim=-1), atol=1e-6))
        self.assertTrue(torch.allclose(ht2[:, 8:], 0.5 * torch.nn.functional.normalize(c_t, dim=-1), atol=1e-6))


if __name__ == "__main__":
    unittest.main()
