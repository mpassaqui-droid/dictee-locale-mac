"""Optional Andean engine. The recogniser and the VAD are fakes: sherpa-onnx is not needed."""
import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from dictee_locale import audio, cli, models  # noqa: E402
from dictee_locale import engine as e  # noqa: E402
from dictee_locale import omnilingual as o  # noqa: E402

RATE = 16000


class FakeVad:
    def __init__(self, segments):
        self.segments = segments

    def get_speech_timestamps(self, audio, **kw):
        return [dict(s) for s in self.segments if s["end"] <= len(audio)]


class FakeRecognizer:
    def __init__(self):
        self.calls = []

    def create_stream(self):
        rec = self

        class Stream:
            result = SimpleNamespace(text="")

            def accept_waveform(self, rate, samples):
                rec.calls.append((rate, len(samples)))
                self.result = SimpleNamespace(text=f" allillanchu {len(rec.calls)} ")
        return Stream()

    def decode_stream(self, stream):
        pass


def write_wav(path, n, value=200):
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, RATE, 0, "NONE", ""))
        w.writeframes(struct.pack("<" + "h" * n, *([value, -value] * (n // 2))))
    return path


class Codes(unittest.TestCase):
    def test_quechua_and_aymara_codes(self):
        for code in ("quz", "quy", "qxp", "qug", "ayr", "quz_Latn", "QUZ"):
            self.assertTrue(o.is_andean(code), code)
        # quc, qum and quv are Mayan, not Quechua. aym is not in Meta's list.
        for code in ("quc", "qum", "quv", "aym", "es", "fr", "", None):
            self.assertFalse(o.is_andean(code), code)
        self.assertEqual(len(o.QUECHUA), 38)


class Chunks(unittest.TestCase):
    def test_short_segments_share_one_chunk_covering_the_audio(self):
        segs = [{"start": 1000, "end": 5000}, {"start": 8000, "end": 20000}]
        self.assertEqual(o.plan_chunks(segs, 32000), [(0, 32000)])

    def test_cut_falls_in_the_middle_of_the_pause(self):
        s = RATE
        segs = [{"start": 0, "end": 20 * s}, {"start": 22 * s, "end": 40 * s}]
        chunks = o.plan_chunks(segs, 41 * s, max_s=30)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0][1], 21 * s)
        self.assertEqual(chunks[1][0], 21 * s)
        for a, b in chunks:
            self.assertLessEqual(b - a, 30 * s)

    def test_long_segment_is_split_and_nothing_is_lost(self):
        s = RATE
        chunks = o.plan_chunks([{"start": 0, "end": 75 * s}], 75 * s, max_s=30)
        self.assertEqual(chunks, [(0, 30 * s), (30 * s, 60 * s), (60 * s, 75 * s)])

    def test_every_speech_sample_is_in_a_chunk(self):
        s = RATE
        segs = [{"start": i * 7 * s, "end": i * 7 * s + 5 * s} for i in range(20)]
        chunks = o.plan_chunks(segs, 140 * s, max_s=30)
        for seg in segs:
            self.assertTrue(any(a <= seg["start"] and seg["end"] <= b for a, b in chunks), seg)
        for a, b in chunks:
            self.assertLessEqual(b - a, 30 * s)


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="dictee-locale-test-")
        self.addCleanup(self.tmp.cleanup)
        self.r = Path(self.tmp.name)
        self.root = self.r / "models"
        vad = self.root / models.SILERO.folder
        vad.mkdir(parents=True)
        (vad / "config.json").write_text("{}")
        (vad / "model.safetensors").write_bytes(b"stand-in")
        self.asr_dir = self.root / models.OMNILINGUAL.folder
        self.asr_dir.mkdir(parents=True)
        (self.asr_dir / "model.onnx").write_bytes(b"stand-in")
        (self.asr_dir / "tokens.txt").write_text("a 0\n")
        self.vad = FakeVad([{"start": 0, "end": 40 * RATE}])
        self.rec = FakeRecognizer()
        for p in (patch.object(e, "load_vad", Mock(return_value=self.vad)),
                  patch.object(o, "load_recognizer", Mock(return_value=self.rec))):
            p.start()
            self.addCleanup(p.stop)

    def test_transcribes_in_chunks_of_at_most_30_s(self):
        eng = o.OmnilingualEngine(self.root, language="quz")
        t = eng.transcribe(write_wav(self.r / "a.wav", 40 * RATE))
        self.assertEqual(t.text, "allillanchu 1 allillanchu 2")
        self.assertEqual(sum(n for _, n in self.rec.calls), 40 * RATE)
        self.assertTrue(all(rate == RATE and n <= 30 * RATE for rate, n in self.rec.calls))
        e.load_vad.assert_called_once()

    def test_silence_does_not_run_the_recogniser(self):
        self.vad.segments = []
        eng = o.OmnilingualEngine(self.root, language="ayr")
        self.assertEqual(eng.transcribe(write_wav(self.r / "s.wav", RATE, 0)).text, "")
        o.load_recognizer.assert_not_called()

    def test_rejects_a_code_outside_the_andean_list(self):
        with self.assertRaises(e.DictationError):
            o.OmnilingualEngine(self.root, language="es")

    def test_missing_model_names_the_andean_setup(self):
        (self.asr_dir / "model.onnx").unlink()
        eng = o.OmnilingualEngine(self.root, language="quz")
        with self.assertRaisesRegex(e.DictationError, "setup --andean"):
            eng.transcribe(write_wav(self.r / "a.wav", 40 * RATE))

    def test_missing_sherpa_onnx_is_a_clean_error(self):
        o.load_recognizer.side_effect = ImportError("no sherpa_onnx")
        eng = o.OmnilingualEngine(self.root, language="quz")
        with self.assertRaisesRegex(e.DictationError, r"\[andean\]"):
            eng.transcribe(write_wav(self.r / "a.wav", 40 * RATE))


class CliAndModels(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_language_selects_the_andean_engine(self):
        wav = write_wav(self.d / "a.wav", 1600)
        t = e.Transcript("allillanchu", "LATIN", True, {})
        with patch.object(o.OmnilingualEngine, "transcribe", return_value=t) as tr:
            code, out, _ = self.run_cli("--models", str(self.d), "transcribe", str(wav), "--language", "quz")
        self.assertEqual((code, out), (0, "allillanchu\n"))
        tr.assert_called_once()

    def test_language_outside_the_list_is_a_clean_error(self):
        wav = write_wav(self.d / "a.wav", 1600)
        code, _, err = self.run_cli("--models", str(self.d), "transcribe", str(wav), "--language", "es")
        self.assertEqual(code, 2)
        self.assertIn("--languages", err)
        self.assertNotIn("Traceback", err)

    def test_status_lists_the_andean_model_only_when_asked(self):
        _, out, _ = self.run_cli("--models", str(self.d), "status")
        self.assertNotIn("omnilingual", json.loads(out))
        _, out, _ = self.run_cli("--models", str(self.d), "status", "--andean")
        self.assertIs(json.loads(out)["omnilingual"], False)

    def test_pinned_files(self):
        self.assertEqual({f.name for f in models.OMNILINGUAL.files}, {"LICENSE", "model.onnx", "tokens.txt"})
        self.assertEqual(models.OMNILINGUAL.license, "Apache-2.0")
        self.assertEqual(len(models.OMNILINGUAL.revision), 40)

    def test_default_path_does_not_import_the_andean_engine(self):
        code = ("import sys; import dictee_locale.cli; "
                "assert 'dictee_locale.omnilingual' not in sys.modules and 'sherpa_onnx' not in sys.modules")
        subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": str(SRC)})


class ExtensibleWav(unittest.TestCase):
    def test_extensible_pcm_header_becomes_classic(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.wav"
            pcm = struct.pack("<4h", 1, -1, 2, -2)
            fmt = (struct.pack("<HHIIHH", 0xFFFE, 1, RATE, RATE * 2, 2, 16)
                   + struct.pack("<HHI", 22, 16, 4) + b"\x01\x00" + audio.PCM_GUID_TAIL)
            body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", 8) + pcm
            path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
            audio.plain_pcm_header(path)
            with wave.open(str(path)) as w:
                self.assertEqual((w.getnchannels(), w.getsampwidth(), w.getframerate()), (1, 2, RATE))
                self.assertEqual(w.readframes(4), pcm)


if __name__ == "__main__":
    unittest.main()
