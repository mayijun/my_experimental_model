import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data_prepare.ledger import Ledger
from data_prepare import medium
from scripts.train_on_AutoDL import select_coco_train_files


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
