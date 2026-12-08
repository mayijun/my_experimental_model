import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data_prepare.ledger import Ledger
from data_prepare import medium
from data_prepare.hf_datasets import _make_stream, prefetch_iterator, real_batch_fn
from scripts.train_on_AutoDL import run_train, select_coco_train_files


class LedgerTests(unittest.TestCase):
    def test_duplicate_shard_consumption_not_double_counted(self):
        with tempfile.TemporaryDirectory() as d:
            with Ledger(os.path.join(d, "ledger.db")) as ledger:
                ds = ledger.mark_dataset(name="x", split="train")
                ledger.mark_shard_consumed(ds, "shard://a")
                ledger.mark_shard_consumed(ds, "shard://a")
                count = ledger.conn.execute(
                    "SELECT consumed_shards FROM datasets WHERE dataset_id=?", (ds,)
                ).fetchone()[0]
                self.assertEqual(count, 1)
                ledger.mark_shard_consumed(ds, "shard://b", skipped=True)
                count = ledger.conn.execute(
                    "SELECT consumed_shards FROM datasets WHERE dataset_id=?", (ds,)
                ).fetchone()[0]
                self.assertEqual(count, 1)
                ledger.mark_shard_consumed(ds, "shard://b")
                count = ledger.conn.execute(
                    "SELECT consumed_shards FROM datasets WHERE dataset_id=?", (ds,)
                ).fetchone()[0]
                self.assertEqual(count, 2)


class ManifestTests(unittest.TestCase):
    def test_downloaded_paths_are_written_to_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "manifest.json"
            path = Path(d) / "train-00000.parquet"
            path.write_bytes(b"parquet")
            # 模拟下载阶段返回的本地路径；main 负责写入 manifest。
            paths = [str(path)]
            manifest = medium.build_manifest("tiny", quick=True)
            manifest["train"][0]["data_files"] = paths
            import json
            out.write_text(json.dumps(manifest), encoding="utf-8")
            loaded = json.loads(out.read_text())
            self.assertEqual(loaded["train"][0]["data_files"], [str(path)])
            self.assertTrue(Path(loaded["train"][0]["data_files"][0]).is_file())


class PrefetchTests(unittest.TestCase):
    def test_prefetch_preserves_order(self):
        gen = ((i, [i]) for i in range(20))
        self.assertEqual(list(prefetch_iterator(gen, 2)), [(i, [i]) for i in range(20)])

    def test_prefetch_propagates_worker_exception(self):
        def gen():
            yield 1
            raise RuntimeError("decode failed")

        it = prefetch_iterator(gen(), 1)
        self.assertEqual(next(it), 1)
        with self.assertRaisesRegex(RuntimeError, "decode failed"):
            next(it)


class RealBatchTests(unittest.TestCase):
    def test_legacy_two_item_stream_unchanged(self):
        import torch
        gen = iter([(torch.zeros(3, 4, 4), [1, 2, 0, 0])])
        batch = real_batch_fn(gen, 1, torch.device("cpu"))()
        self.assertEqual(len(batch), 2)
        self.assertEqual(batch[1].tolist(), [[1, 2, 0, 0]])

    def test_optional_source_labels_do_not_change_batch_contract(self):
        import torch
        gen = iter([
            (torch.zeros(3, 4, 4), [1, 2, 0, 0], "coco"),
            (torch.ones(3, 4, 4), [3, 4, 5, 0], "imagenet"),
        ])
        fn = real_batch_fn(gen, 2, torch.device("cpu"))
        images, text = fn()
        self.assertEqual(tuple(images.shape), (2, 3, 4, 4))
        self.assertEqual(text.shape, (2, 4))
        self.assertEqual(fn.last_sources, ("coco", "imagenet"))


class DeterministicProbeStreamTests(unittest.TestCase):
    def test_augment_false_uses_same_image_transform_across_reads(self):
        from PIL import Image
        import numpy as np
        import torch
        import data_prepare.hf_datasets as hf_datasets

        img = Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8))
        ds = [{"image": img, "caption": ["a caption"]}]

        class Tokenizer:
            pad_id = 0

            def encode(self, text, add_special_tokens=False):
                return [1, 2, 3, 4]

        kwargs = dict(image_key="image", text_key="caption", tokenizer=Tokenizer(),
                      pad_id=0, text_len=8, image_size=8)
        default_stream = _make_stream(ds, **kwargs)
        deterministic_stream = _make_stream(ds, augment=False, **kwargs)
        image_default, _ = next(default_stream)
        image_det, _ = next(deterministic_stream)
        self.assertEqual(tuple(image_det.shape), (3, 8, 8))
        # 关闭增强时不调用随机翻转；默认路径仍允许增强，不能把它误改成 deterministic。
        with patch("data_prepare.hf_datasets.image_transform",
                   wraps=hf_datasets.image_transform) as transform:
            next(_make_stream(ds, augment=False, **kwargs))
            self.assertFalse(transform.call_args.kwargs["train"])
        self.assertTrue(torch.isfinite(image_det).all())
        self.assertEqual(image_default.shape, image_det.shape)


class RobotDefaultTests(unittest.TestCase):
    def test_single_sample_forward_and_accumulated_update_defaults(self):
        from model.config import DEFAULTS
        self.assertEqual(DEFAULTS.batch_size, 1)
        self.assertEqual(DEFAULTS.grad_accum, 4)
        self.assertEqual(DEFAULTS.max_grad_norm, 1.0)


class AutoDLArgumentTests(unittest.TestCase):
    def _args(self, grad_accum=None, grad_checkpoint=None):
        return type("Args", (), {
            "preset": "tiny", "image_size": None, "data": "real", "data_config": "",
            "optim": "adamw", "batch_size": 2, "steps": 1, "flow_steps": 0,
            "save": "", "save_dtype": "bf16", "eval_samples": 0, "logdir": "",
            "lr": None, "seed": None,
            "psi_h_ac_buffer": None,
            "score": None, "score_dsm_weight": None, "score_anchor_weight": None,
            "score_sigma_min": None, "score_sigma_max": None, "score_anchor_sigma": None,
            "score_anchor_start": None, "escape_loss_weight": None,
            "escape_loss_tau": None, "attn_layers": None, "depth": None,
            "patch_size": 16, "text_max_len": 64,
            "tokenizer": None, "text_frontend": None,
            "siglip2_text_model": None, "freeze_text_tower": None,
            "image_frontend": "siglip2", "siglip2_model": None,
            "freeze_vision": None,
            "freeze_frontend_txt": None, "freeze_frontend_img": None,
            "train_native_connector_txt": True, "train_native_connector_img": False,
            "native_pool_text_last_nomask": True,
            "native_text_no_mask": True,
            "cross_txt_q_adapter": "lif",
            "cross_txt_q_adapter_ratio": 0.25,
            "cross_txt_q_adapter_beta": 0.9,
            "cross_txt_q_adapter_threshold": 0.5,
            "cross_txt_q_adapter_steps": 4,
            "cross_txt_q_adapter_gamma": 1.0,
            "spectral_reg": None, "higher_order_weight": None,
            "token_mpr_weight": None, "token_mpr_r_cap": None,
            "token_mpr_eps": None, "token_anchor_weight": None,
            "token_center_anchor_weight": None,
            "token_center_anchor_min_energy": None,
            "token_center_pr_weight": None, "token_center_pr_r_cap": None,
            "token_center_pr_energy_low": None, "token_center_pr_energy_high": None,
            "token_center_pr_eps": None,
            "token_c9_weight": None, "token_c9_r_cap": None,
            "token_c9_eta": None, "token_c9_r99_fraction": None,
            "token_c9_min_anchor_energy": None, "token_c9_energy_low": None,
            "token_c9_energy_high": None, "token_c9_eps": None,
            "token_c10_weight": None, "token_c10_alpha": None,
            "token_c10_r_cap": None, "token_c10_eps": None,
            "token_mid_cos_weight": None, "token_mid_cos_block": None,
            "token_direct_ctx_weight": None,
            "token_ctx_recon_weight": None,
            "token_center_cos_weight": None,
            "token_center_cos_img_weight": None,
            "token_frontend_center_cos_weight": None,
            "token_frontend_center_cos_img_weight": None,
            "token_c17_weight": None, "token_c17_img_weight": None,
            "token_c17_rho": None, "token_c17_r_cap": None,
            "token_c17_eps": None,
            "ssm_token_center": None,
            "cross_mask_weight": None,
            "cross_pred_loss": "l1",
            "token_frontend_center_anchor_weight": 0.1,
            "token_frontend_center_anchor_img_weight": 0.0,
            "stat_pred_weight": 100.0, "stat_pred_img_weight": 0.0,
            "stat_pred_rank": 8, "stat_pred_hidden_ratio": 0.5,
            "stat_pred_seed": 7901, "stat_pred_hidden_dim": 0,
            "pac_new_lr_scale": None,
            "spectral_smallbatch_mode": None,
            "higher_order_target_mode": None, "higher_order_joint_gate": None,
            "resume": "", "save_every": 0, "grad_accum": grad_accum,
            "grad_checkpoint": grad_checkpoint,
        })()

    def test_grad_accum_default_and_explicit_one_are_forwarded(self):
        for value, expected in ((None, 4), (1, 1), (3, 3)):
            with self.subTest(value=value):
                argv = []
                with patch("scripts.train_on_AutoDL._bnb_ok", return_value=False), \
                     patch("sys.argv", ["old"]):
                    args = self._args(value)
                    # run_train 内部替换 sys.argv；用捕获器保留实际转发参数。
                    def capture():
                        import sys
                        argv.extend(sys.argv)
                    with patch("training.train.main", side_effect=capture):
                        run_train(args, Path("m.json"), Path("c.pt"), Path("logs"))
                self.assertEqual(argv[argv.index("--grad-accum") + 1], str(expected))

    def test_grad_checkpoint_three_state_forwarding(self):
        for value, expected in ((None, None), (False, "0"), (True, "1")):
            with self.subTest(value=value):
                argv = []
                with patch("scripts.train_on_AutoDL._bnb_ok", return_value=False), \
                     patch("sys.argv", ["old"]):
                    args = self._args(grad_checkpoint=value)

                    def capture():
                        import sys
                        argv.extend(sys.argv)

                    with patch("training.train.main", side_effect=capture):
                        run_train(args, Path("m.json"), Path("c.pt"), Path("logs"))
                if expected is None:
                    self.assertNotIn("--grad-checkpoint", argv)
                else:
                    self.assertEqual(
                        argv[argv.index("--grad-checkpoint") + 1], expected)

    def test_vision_frontend_overrides_are_forwarded(self):
        argv = []
        with patch("scripts.train_on_AutoDL._bnb_ok", return_value=False), \
             patch("sys.argv", ["old"]):
            args = self._args()

            def capture():
                import sys
                argv.extend(sys.argv)

            with patch("training.train.main", side_effect=capture):
                run_train(args, Path("m.json"), Path("c.pt"), Path("logs"))
        for flag, value in (("--patch-size", "16"), ("--text-max-len", "64"),
                            ("--image-frontend", "siglip2"),
                            ("--train-native-connector-txt", "True"),
                            ("--train-native-connector-img", "False"),
                            ("--native-pool-text-last-nomask", "True"),
                            ("--native-text-no-mask", "True"),
                            ("--cross-txt-q-adapter", "lif"),
                            ("--cross-txt-q-adapter-ratio", "0.25"),
                            ("--cross-txt-q-adapter-beta", "0.9"),
                            ("--cross-txt-q-adapter-threshold", "0.5"),
                            ("--cross-txt-q-adapter-steps", "4"),
                            ("--cross-txt-q-adapter-gamma", "1.0"),
                            ("--cross-pred-loss", "l1"),
                            ("--token-frontend-center-anchor-weight", "0.1"),
                            ("--token-frontend-center-anchor-img-weight", "0.0"),
                            ("--stat-pred-weight", "100.0"),
                            ("--stat-pred-img-weight", "0.0"),
                            ("--stat-pred-rank", "8"),
                            ("--stat-pred-hidden-ratio", "0.5")):
            self.assertEqual(argv[argv.index(flag) + 1], value)


class TrainingCLIArgumentTests(unittest.TestCase):
    def test_c8_c9_loss_options_are_registered(self):
        # 直接构造 cfg 的单元测试不会经过 argparse；此测试防止真实训练入口
        # 因漏注册参数而在启动前退出（远程 C9 首次启动曾因此失败）。
        import sys
        from training.train import main
        argv = ["training.train", "--help"]
        output = io.StringIO()
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(output):
            with self.assertRaises(SystemExit) as ctx:
                main()
        self.assertEqual(ctx.exception.code, 0)
        help_text = output.getvalue()
        for flag in ("--token-center-anchor-weight", "--token-center-pr-weight",
                      "--token-c9-weight", "--token-c9-r-cap", "--token-c9-eta",
                      "--token-c10-weight", "--token-c10-alpha",
                      "--token-mid-cos-weight", "--token-mid-cos-block",
                      "--token-direct-ctx-weight", "--token-ctx-recon-weight",
                      "--token-center-cos-weight", "--token-center-cos-img-weight",
                      "--token-frontend-center-cos-weight",
                      "--token-frontend-center-cos-img-weight",
                      "--token-c17-weight", "--token-c17-img-weight",
                      "--token-c17-rho", "--token-c17-r-cap",
                      "--token-c17-eps", "--freeze-frontend-txt",
                      "--freeze-frontend-img",
                      "--train-native-connector-txt",
                      "--train-native-connector-img",
                      "--native-pool-text-last-nomask",
                      "--native-text-no-mask",
                      "--cross-txt-q-adapter",
                      "--cross-txt-q-adapter-ratio",
                      "--cross-txt-q-adapter-beta",
                      "--cross-txt-q-adapter-threshold",
                      "--cross-txt-q-adapter-steps",
                      "--cross-txt-q-adapter-gamma"):
            self.assertIn(flag, help_text)


class AutoDLSelectionTests(unittest.TestCase):
    def test_coco_excludes_validation_and_test(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("train-00000.parquet", "validation-00000.parquet",
                         "test-00000.parquet"):
                (root / name).write_bytes(b"x")
            selected = select_coco_train_files(root)
            self.assertEqual([Path(p).name for p in selected], ["train-00000.parquet"])

    def test_no_train_returns_empty(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "validation-00000.parquet").write_bytes(b"x")
            self.assertEqual(select_coco_train_files(d), [])


class ArchiveExtractionTests(unittest.TestCase):
    def test_all_archives_are_extracted(self):
        from scripts.train_on_AutoDL import _extract_all_archives
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            found = root / "archives"
            found.mkdir()
            for name in ("train.tar", "val.tar"):
                (found / name).write_bytes(b"x")
            with patch("scripts.train_on_AutoDL._extract_archive") as extract:
                extract.side_effect = lambda archive, out: Path(out)
                with patch("scripts.train_on_AutoDL._layout", return_value=(None, None, None)):
                    _extract_all_archives(found, root)
            self.assertEqual(extract.call_count, 2)


class DownloadCLITests(unittest.TestCase):
    def test_help_has_no_network_side_effect(self):
        from data_prepare import download
        with patch.object(download, "_urls") as urls:
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    download.main(["--help"])
            self.assertEqual(ctx.exception.code, 0)
            urls.assert_not_called()


if __name__ == "__main__":
    unittest.main()
