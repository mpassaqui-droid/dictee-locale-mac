"""CLI and audio conversion. afconvert is the real macOS tool, models are fakes."""
import io
import json
import shutil
import struct
import sys
import tempfile
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dictee_locale import audio, cli, engine  # noqa: E402


def make_wav(path, samples, channels=1, rate=16000):
    with wave.open(str(path), "wb") as w:
        w.setparams((channels, 2, rate, 0, "NONE", ""))
        w.writeframes(struct.pack("<" + "h" * len(samples), *samples))
    return path


class Cli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_status_reports_missing_models(self):
        code, out, _ = self.run_cli("--models", str(self.d), "status")
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out)["parakeet"], False)

    def test_transcribe_json_and_script_warning(self):
        wav = make_wav(self.d / "a.wav", [0] * 1600)
        t = engine.Transcript("Хелло", "CYRILLIC", False, {"total": 1.0})
        with patch.object(engine.Engine, "transcribe", return_value=t):
            code, out, err = self.run_cli("--models", str(self.d), "transcribe", str(wav), "--languages", "en")
            self.assertEqual((code, out), (0, "Хелло\n"))
            self.assertIn("CYRILLIC", err)
            code, out, _ = self.run_cli("--models", str(self.d), "transcribe", str(wav), "--json")
            self.assertEqual(json.loads(out)["text"], "Хелло")

    def test_missing_models_is_a_clean_error(self):
        wav = make_wav(self.d / "a.wav", [100, -100] * 800)
        code, _, err = self.run_cli("--models", str(self.d), "transcribe", str(wav))
        self.assertEqual(code, 2)
        self.assertIn("setup", err)
        self.assertNotIn("Traceback", err)

    def test_missing_file(self):
        code, _, err = self.run_cli("--models", str(self.d), "transcribe", str(self.d / "none.m4a"))
        self.assertEqual(code, 2)

    def test_engine_wav_passed_through(self):
        wav = make_wav(self.d / "a.wav", [0] * 160)
        self.assertEqual(audio.to_engine_wav(wav, self.d), wav)

    @unittest.skipUnless(shutil.which("afconvert") or Path(audio.AFCONVERT).exists(), "macOS only")
    def test_afconvert_resamples_stereo_44k(self):
        src = make_wav(self.d / "stereo.wav", [1000, -1000] * 44100, channels=2, rate=44100)
        out = audio.to_engine_wav(src, self.d)
        self.assertNotEqual(out, src)
        with wave.open(str(out)) as w:
            self.assertEqual((w.getnchannels(), w.getsampwidth(), w.getframerate()), (1, 2, 16000))
            self.assertAlmostEqual(w.getnframes() / 16000, 1.0, places=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
