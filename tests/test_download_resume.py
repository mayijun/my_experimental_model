import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from data_prepare import download


class _RangeHandler(BaseHTTPRequestHandler):
    payload = b"0123456789abcdef" * 64

    def log_message(self, *args):
        pass

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.payload)))
        self.end_headers()

    def do_GET(self):
        value = self.headers.get("Range", "")
        if not value.startswith("bytes="):
            self.send_response(200)
            self.send_header("Content-Length", str(len(self.payload)))
            self.end_headers()
            self.wfile.write(self.payload)
            return
        start_s, end_s = value[6:].split("-", 1)
        start = int(start_s)
        end = int(end_s) if end_s else len(self.payload) - 1
        end = min(end, len(self.payload) - 1)
        body = self.payload[start:end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(self.payload)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class DownloadResumeTests(unittest.TestCase):
    def test_existing_part_is_appended_and_file_published(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/dataset/parquet/train/0.parquet"
            with tempfile.TemporaryDirectory() as d:
                with patch.object(download, "CACHE", d), patch.object(download, "CHUNKS", 2):
                    key = download._key(url)
                    dest = Path(d) / key
                    part0 = Path(str(dest) + ".part0")
                    # 第一段范围 [0,511]，预先写前 16 字节，应请求 bytes=16-511。
                    part0.write_bytes(_RangeHandler.payload[:16])
                    k, size, status = download._fetch(url)
                    self.assertEqual(k, key)
                    self.assertEqual(size, len(_RangeHandler.payload))
                    self.assertEqual(dest.read_bytes(), _RangeHandler.payload)
                    self.assertFalse(part0.exists())
                    self.assertFalse(Path(str(dest) + ".tmp").exists())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
