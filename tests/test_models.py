"""Model installation: pinned files, resume, verification. No public network.

Small temporary files stand in for the weights. The real downloader is tested
against a throw-away HTTP server bound to 127.0.0.1.
"""
import hashlib
import http.server
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dictee_locale import models  # noqa: E402


def small(model):
    """Same model, with tiny contents whose hash and size are real."""
    files = []
    bodies = {}
    for f in model.files:
        body = (model.folder + f.name).encode()
        bodies[f.name] = body
        files.append(replace(f, sha256=hashlib.sha256(body).hexdigest(), size=len(body)))
    return replace(model, files=tuple(files)), bodies


class Install(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="dictee-locale-models-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "models"
        self.bodies = {}
        fakes = []
        for m in models.MODELS:
            s, b = small(m)
            fakes.append(s)
            for name, body in b.items():
                self.bodies[s.url(next(f for f in s.files if f.name == name))] = body
        p = patch.object(models, "MODELS", tuple(fakes))
        p.start()
        self.addCleanup(p.stop)
        self.dl = patch.object(models, "download", side_effect=self.fake_download)
        self.dl_mock = self.dl.start()
        self.addCleanup(self.dl.stop)

    def fake_download(self, url, dest, sha256, size, report=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.bodies[url])

    def first(self):
        m = models.MODELS[0]
        return self.root / m.folder / m.files[0].name

    def install(self):
        return models.install(self.root, out=lambda s: None)

    def test_revision_sha_size_and_license_pinned(self):
        for m in (models.PARAKEET, models.SILERO):
            self.assertRegex(m.revision, r"^[a-f0-9]{40}$")
            self.assertIn(m.revision, m.folder)
            self.assertTrue(m.license)
            for f in m.files:
                self.assertIn("/resolve/" + m.revision + "/", m.url(f))
                self.assertRegex(f.sha256, r"^[a-f0-9]{64}$")
                self.assertGreater(f.size, 0)
        total = sum(f.size for m in (models.PARAKEET, models.SILERO) for f in m.files)
        self.assertEqual(round(total / 1e9, 2), 2.51)

    def test_default_root_outside_hf_cache(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertNotIn(".cache", str(models.default_root()))
        with patch.dict("os.environ", {"DICTEE_LOCALE_MODELS": "/tmp/x"}):
            self.assertEqual(models.default_root(), Path("/tmp/x"))

    def test_missing_is_not_ready(self):
        self.assertEqual(models.status(self.root), {"parakeet": False, "silero": False})

    def test_install_then_ready(self):
        self.install()
        self.assertEqual(self.dl_mock.call_count, 7)
        self.assertEqual(models.status(self.root, deep=True), {"parakeet": True, "silero": True})

    def test_deleted_file_invalidates(self):
        self.install()
        self.first().unlink()
        self.assertFalse(models.status(self.root)["parakeet"])

    def test_same_size_tampering_detected_and_repaired(self):
        self.install()
        p = self.first()
        p.write_bytes(b"x" * p.stat().st_size)
        self.assertTrue(models.status(self.root)["parakeet"])
        self.assertFalse(models.status(self.root, deep=True)["parakeet"])
        self.dl_mock.reset_mock()
        self.install()
        self.assertEqual(self.dl_mock.call_count, 1)
        self.assertTrue(models.status(self.root, deep=True)["parakeet"])

    def test_valid_files_reused(self):
        self.install()
        self.dl_mock.reset_mock()
        self.install()
        self.assertEqual(self.dl_mock.call_count, 0)

    def test_network_failure_not_ready(self):
        self.dl_mock.side_effect = models.ModelError("cut")
        with self.assertRaises(models.ModelError):
            self.install()
        self.assertFalse(any(models.status(self.root).values()))

    def test_symlink_refused(self):
        p = self.first()
        p.parent.mkdir(parents=True)
        elsewhere = Path(self.tmp.name) / "elsewhere"
        elsewhere.write_bytes(b"keep")
        p.symlink_to(elsewhere)
        with self.assertRaises(models.ModelError):
            self.install()
        self.assertEqual(elsewhere.read_bytes(), b"keep")

    def test_escaping_folder_refused(self):
        m = models.MODELS[0]
        with patch.object(type(m), "folder", property(lambda self: "../outside")):
            with self.assertRaises(models.ModelError):
                self.install()

    def test_disk_space_checked_before_download(self):
        with patch.object(models.shutil, "disk_usage", return_value=type("U", (), {"free": 1})()):
            with self.assertRaises(models.ModelError):
                self.install()
        self.assertEqual(self.dl_mock.call_count, 0)


class Handler(http.server.BaseHTTPRequestHandler):
    body = b""
    seen_ranges: list = []

    def do_GET(self):  # noqa: N802
        rng = self.headers.get("Range")
        Handler.seen_ranges.append(rng)
        data, code = Handler.body, 200
        if rng:
            start = int(rng.split("=")[1].rstrip("-"))
            data, code = Handler.body[start:], 206
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


class Downloader(unittest.TestCase):
    def setUp(self):
        self.srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.url = f"http://127.0.0.1:{self.srv.server_port}/f"
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        Handler.body = bytes(range(256)) * 40
        Handler.seen_ranges = []
        self.sha = hashlib.sha256(Handler.body).hexdigest()

    def test_resume_from_partial_file(self):
        dest = Path(self.tmp.name) / "w.bin"
        dest.with_name("w.bin.part").write_bytes(Handler.body[:1000])
        models.download(self.url, dest, self.sha, len(Handler.body))
        self.assertEqual(dest.read_bytes(), Handler.body)
        self.assertEqual(Handler.seen_ranges, ["bytes=1000-"])
        self.assertFalse(dest.with_name("w.bin.part").exists())

    def test_checksum_mismatch_never_renamed(self):
        dest = Path(self.tmp.name) / "w.bin"
        with self.assertRaises(models.ModelError):
            models.download(self.url, dest, "0" * 64, len(Handler.body))
        self.assertFalse(dest.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
