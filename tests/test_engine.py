"""Engine contract without microphone, network, real models or MLX.

Only NumPy is required. Fake VAD and ASR objects stand in for the models.
"""
import io
import struct
import sys
import tempfile
import threading
import time
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dictee_locale import engine as e  # noqa: E402
from dictee_locale import models  # noqa: E402

LOAD_ASR = e.load_parakeet
LOAD_VAD = e.load_vad


class FakeVad:
    def __init__(self):
        self.speech = True
        self.calls = []

    def get_speech_timestamps(self, audio, **kw):
        self.calls.append((audio.copy(), kw))
        return [{"start": 0, "end": len(audio)}] if self.speech else []


class FakeAsr:
    def __init__(self):
        self.text = "Bonjour le monde."
        self.calls = []
        self.entered = None
        self.release = None

    def generate(self, audio, **kw):
        self.calls.append((audio.copy(), kw))
        if self.entered:
            self.entered.set()
            if not self.release.wait(3):
                raise AssertionError("the test never released the fake engine")
        if isinstance(self.text, Exception):
            raise self.text
        return SimpleNamespace(text=self.text)


class EngineContract(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="dictee-locale-test-")
        self.addCleanup(self.tmp.cleanup)
        self.r = Path(self.tmp.name)
        self.root = self.r / "models"
        for m in models.MODELS:
            p = self.root / m.folder
            p.mkdir(parents=True)
            (p / "config.json").write_text("{}")
            (p / "model.safetensors").write_bytes(b"stand-in weights")
        self.asr_dir = self.root / models.PARAKEET.folder
        self.vad_dir = self.root / models.SILERO.folder
        self.vad = FakeVad()
        self.asr = FakeAsr()
        patches = [
            patch.object(e, "load_vad", Mock(return_value=self.vad)),
            patch.object(e, "load_parakeet", Mock(return_value=self.asr)),
            patch.object(e, "to_mlx", side_effect=lambda audio: audio),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.eng = self.new_engine()
        self.wav = self.make_wav("speech.wav", [200, -200] * 8000)

    def new_engine(self, **kw):
        kw.setdefault("wired_memory_mb", 0)
        return e.Engine(self.root, **kw)

    def make_wav(self, name, samples, channels=1, rate=16000, width=2):
        path = self.r / name
        with wave.open(str(path), "wb") as w:
            w.setparams((channels, width, rate, 0, "NONE", ""))
            w.writeframes(struct.pack("<" + "h" * len(samples), *samples))
        return path

    def text(self, path=None):
        return self.eng.transcribe(path or self.wav).text

    def test_pcm_transcription_and_resident_model(self):
        self.assertEqual(self.text(), "Bonjour le monde.")
        self.assertEqual(self.text(), "Bonjour le monde.")
        self.assertEqual(e.load_parakeet.call_count, 1)
        self.assertEqual(e.load_vad.call_count, 1)
        audio, kw = self.asr.calls[0]
        self.assertAlmostEqual(float(audio[0]), 200 / 32768)
        self.assertEqual(len(audio), 16000)
        self.assertFalse(kw["stream"])
        self.assertEqual(self.vad.calls[0][1]["sample_rate"], 16000)

    def test_silence_does_not_run_asr(self):
        self.vad.speech = False
        self.assertEqual(self.text(self.make_wav("silence.wav", [0] * 16000)), "")
        e.load_parakeet.assert_not_called()

    def test_noise_rejected_by_vad(self):
        self.vad.speech = False
        self.assertEqual(self.text(), "")
        self.assertEqual(len(self.vad.calls), 1)
        e.load_parakeet.assert_not_called()

    def test_quiet_speech_not_rejected_by_rms(self):
        self.assertEqual(self.text(self.make_wav("quiet.wav", [1, -1] * 8000)), "Bonjour le monde.")

    def test_asr_receives_mlx_array_not_numpy(self):
        marker = object()
        with patch.object(e, "to_mlx", return_value=marker) as conv, \
                patch.object(self.asr, "generate", return_value=SimpleNamespace(text="Bonjour.")) as gen:
            self.assertEqual(self.text(), "Bonjour.")
            conv.assert_called_once()
            self.assertIs(gen.call_args.args[0], marker)

    def test_attention_bounded_on_long_takes(self):
        long = self.make_wav("long.wav", [200, -200] * (16000 * 31 // 2))
        self.assertEqual(self.text(long), "Bonjour le monde.")
        audio, kw = self.asr.calls[-1]
        self.assertEqual(len(audio), 16000 * 31)
        self.assertEqual(kw.get("chunk_duration"), 30.0)
        self.assertEqual(kw.get("overlap_duration"), 2.0)

    def test_speech_without_text_is_a_failure(self):
        for text in ["", "  \n", None, 42]:
            with self.subTest(text=text):
                self.asr.text = text
                with self.assertRaises(e.DictationError):
                    self.text()

    def test_engine_failure_message_has_no_private_detail(self):
        self.asr.text = ValueError("SECRET /private/path")
        with self.assertRaises(e.DictationError) as ctx:
            self.text()
        self.assertNotIn("SECRET", str(ctx.exception))
        self.assertNotIn("private", str(ctx.exception))
        self.asr.text = "Second try."
        self.assertEqual(self.text(), "Second try.")

    def test_vad_failure_is_not_silence(self):
        with patch.object(self.vad, "get_speech_timestamps", side_effect=ValueError("down")):
            with self.assertRaises(e.DictationError):
                self.text()
        e.load_parakeet.assert_not_called()

    def test_invalid_vad_output_is_not_silence(self):
        for bad in [None, "", [{"start": 0, "end": 0}], [{"start": -1, "end": 999999}]]:
            with self.subTest(bad=bad), patch.object(self.vad, "get_speech_timestamps", return_value=bad):
                with self.assertRaises(e.DictationError):
                    self.text()

    def test_missing_models(self):
        for p in [self.vad_dir, self.asr_dir]:
            weights = p / "model.safetensors"
            old = weights.read_bytes()
            weights.unlink()
            with self.subTest(p=p.parent.name), self.assertRaises(e.DictationError) as ctx:
                self.new_engine().transcribe(self.wav)
            self.assertIn("setup", str(ctx.exception))
            weights.write_bytes(old)

    def test_missing_dependency(self):
        with patch.object(e, "load_vad", side_effect=ImportError("private module")):
            with self.assertRaises(e.DictationError) as ctx:
                self.text()
        self.assertNotIn("private", str(ctx.exception))

    def test_invalid_audio_refused_before_model(self):
        bad = self.r / "bad.wav"
        bad.write_bytes(b"this is not a WAV")
        for p in [bad, self.r / "absent.wav",
                  self.make_wav("stereo.wav", [1] * 1000, channels=2),
                  self.make_wav("48k.wav", [1] * 1000, rate=48000),
                  self.make_wav("8bit.wav", [1] * 1000, width=1)]:
            with self.subTest(p=p.name), self.assertRaises(e.DictationError):
                self.text(p)
        e.load_vad.assert_not_called()

    def test_truncated_wav(self):
        self.wav.write_bytes(self.wav.read_bytes()[:-10])
        with self.assertRaises(e.DictationError):
            self.text()

    def test_duration_bounded(self):
        with patch.object(e, "MAX_DURATION_S", 0.5), self.assertRaises(e.DictationError):
            self.text()

    def test_bytes_bounded_before_reading(self):
        with patch.object(e, "MAX_BYTES", 50), patch.object(e.wave, "open") as opened:
            with self.assertRaises(e.DictationError):
                self.text()
            opened.assert_not_called()

    def test_local_paths_without_hub_or_token(self):
        order = []
        load = Mock(side_effect=lambda *a, **kw: order.append("load") or self.asr)
        mx = SimpleNamespace(disable_compile=Mock(side_effect=lambda: order.append("no compile")))
        # A Path, not a str, skips the model resolver of the mlx-audio 0.5.0 loader.
        hub = SimpleNamespace(snapshot_download=Mock(side_effect=AssertionError("network")),
                              get_token=Mock(side_effect=AssertionError("token")))
        mods = {"mlx": SimpleNamespace(core=mx), "mlx.core": mx,
                "mlx_audio.stt": SimpleNamespace(load=load),
                "mlx_audio.vad": SimpleNamespace(load=load),
                "huggingface_hub": hub}
        with patch.dict(sys.modules, mods):
            self.assertIs(LOAD_ASR(self.asr_dir.resolve()), self.asr)
            self.assertIs(LOAD_VAD(self.vad_dir.resolve()), self.asr)
        self.assertEqual(order, ["no compile", "load", "no compile", "load"])
        for call in load.call_args_list:
            self.assertIsInstance(call.args[0], Path)
            self.assertTrue(call.args[0].is_absolute())
            self.assertEqual(call.kwargs["lazy"], False)
            self.assertEqual(call.kwargs["strict"], True)
        self.assertEqual(load.call_args_list[0].kwargs["model_type"], "parakeet")
        self.assertEqual(load.call_args_list[1].kwargs["model_type"], "silero_vad")
        hub.snapshot_download.assert_not_called()
        hub.get_token.assert_not_called()

    def test_failed_warmup_allows_recovery(self):
        with patch.object(e, "load_vad", side_effect=ImportError("unavailable")):
            self.assertTrue(self.eng.preload())
            self.eng.wait_ready(2)
            self.assertFalse(self.eng._preload.is_alive())
        self.assertEqual(self.text(), "Bonjour le monde.")

    def test_bounded_queue_and_serialised_models(self):
        self.asr.entered, self.asr.release = threading.Event(), threading.Event()
        answers, errors = [], []

        def call():
            try:
                answers.append(self.text())
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
        first, second = threading.Thread(target=call), threading.Thread(target=call)
        first.start()
        self.assertTrue(self.asr.entered.wait(2))
        second.start()
        deadline = time.monotonic() + 1
        while self.eng._admission._value and time.monotonic() < deadline:
            time.sleep(0.005)
        try:
            with self.assertRaises(e.DictationError):
                self.text()
            self.assertEqual(len(self.asr.calls), 1)
        finally:
            self.asr.release.set()
            first.join(3)
            second.join(3)
        self.assertEqual(errors, [])
        self.assertEqual(len(answers), 2)
        self.assertEqual(e.load_parakeet.call_count, 1)

    def test_bounded_wait_then_slot_released(self):
        with patch.object(e, "MAX_WAIT_S", 0.01):
            self.eng._lock.acquire()
            try:
                with self.assertRaises(e.DictationError):
                    self.text()
            finally:
                self.eng._lock.release()
        self.assertEqual(self.text(), "Bonjour le monde.")

    def test_single_async_warmup(self):
        entered, release = threading.Event(), threading.Event()

        def slow(p):
            entered.set()
            self.assertTrue(release.wait(2))
            return self.asr
        with patch.object(e, "load_parakeet", side_effect=slow):
            self.assertTrue(self.eng.preload())
            self.assertTrue(entered.wait(2))
            try:
                self.assertFalse(self.eng.preload())
            finally:
                release.set()
                self.eng.wait_ready(3)
        self.assertFalse(self.eng.preload())
        self.assertEqual(self.text(), "Bonjour le monde.")

    def test_warmup_runs_vad_and_asr_on_synthetic_silence(self):
        self.assertTrue(self.eng.preload())
        self.eng.wait_ready(3)
        self.assertEqual(len(self.vad.calls), 1)
        self.assertEqual(len(self.asr.calls), 1)
        self.assertFalse(self.asr.calls[0][0].any())
        self.assertGreater(self.eng._last_use, 0)

    def test_memory_wired_before_loading(self):
        order = []
        fake_mx = SimpleNamespace(set_wired_limit=lambda n: order.append(("wire", n)))
        e.load_parakeet.side_effect = lambda p: (order.append(("load", p)), self.asr)[1]
        with patch.dict(sys.modules, {"mlx.core": fake_mx, "mlx": SimpleNamespace(core=fake_mx)}):
            self.assertEqual(self.new_engine(wired_memory_mb=3072).transcribe(self.wav).text, "Bonjour le monde.")
        self.assertEqual(order[0], ("wire", 3072 * 1024 * 1024))
        self.assertEqual(order[1][0], "load")

    def test_wired_memory_optional_and_never_blocking(self):
        calls = []
        fake_mx = SimpleNamespace(set_wired_limit=lambda n: calls.append(n))
        with patch.dict(sys.modules, {"mlx.core": fake_mx, "mlx": SimpleNamespace(core=fake_mx)}):
            self.assertEqual(self.new_engine(wired_memory_mb=0).transcribe(self.wav).text, "Bonjour le monde.")
        self.assertEqual(calls, [])

        def refuse(n):
            raise ValueError("over the limit")
        fake_mx = SimpleNamespace(set_wired_limit=refuse)
        with patch.dict(sys.modules, {"mlx.core": fake_mx, "mlx": SimpleNamespace(core=fake_mx)}):
            self.assertEqual(self.new_engine(wired_memory_mb=3072).transcribe(self.wav).text, "Bonjour le monde.")

    def test_wired_memory_env_override(self):
        with patch.dict("os.environ", {"DICTEE_LOCALE_WIRED_MB": "0"}):
            self.assertEqual(e.Engine(self.root).wired_memory_mb, 0)
        with patch.dict("os.environ", {"DICTEE_LOCALE_WIRED_MB": "nope"}):
            self.assertEqual(e.Engine(self.root).wired_memory_mb, e.WIRED_MEMORY_MB)

    def test_rewarm_waits_for_real_idle(self):
        self.assertTrue(self.eng.preload())
        self.eng.wait_ready(3)
        self.eng._last_preload_try = 0.0
        self.eng._last_use = time.monotonic() - 300
        self.assertFalse(self.eng.preload(refresh=True, idle_s=900))
        self.eng._last_use = time.monotonic() - 1000
        self.assertTrue(self.eng.preload(refresh=True, idle_s=900))
        self.eng.wait_ready(3)

    def test_rewarm_only_after_idle(self):
        self.eng.preload()
        self.eng.wait_ready(3)
        self.assertFalse(self.eng.preload(refresh=True))
        self.eng._last_use = time.monotonic() - 1000
        self.eng._last_preload_try = 0
        self.assertTrue(self.eng.preload(refresh=True))
        self.eng.wait_ready(3)
        self.assertEqual(len(self.asr.calls), 2)

    def test_rewarm_never_queues_behind_a_dictation(self):
        self.eng._lock.acquire()
        try:
            self.assertTrue(self.eng.preload(refresh=True))
            self.eng.wait_ready(1)
            self.assertFalse(self.eng._preload.is_alive())
            e.load_parakeet.assert_not_called()
        finally:
            self.eng._lock.release()
        self.assertEqual(len(self.asr.calls), 0)

    def test_timings_name_phases_without_text(self):
        out = io.StringIO()
        with redirect_stdout(out):
            t = self.new_engine(verbose=True).transcribe(self.wav)
        log = out.getvalue()
        for phase in ("wait=", "read=", "load=", "vad=", "asr="):
            self.assertIn(phase, log)
        self.assertNotIn("Bonjour le monde", log)
        self.assertEqual(set(t.timings_ms), {"wait", "read", "load", "vad", "asr", "total"})

    def test_silent_by_default(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.text()
        self.assertEqual(out.getvalue(), "")


class ScriptGuard(unittest.TestCase):
    def test_script_of(self):
        self.assertEqual(e.script_of("Bonjour, ça va ?"), "LATIN")
        self.assertEqual(e.script_of("Хелло, вот тайм изит"), "CYRILLIC")
        self.assertEqual(e.script_of("こんにちは"), "CJK")
        self.assertIsNone(e.script_of("123 !"))

    def test_flag_only_when_languages_declared(self):
        eng = e.Engine(Path("/nonexistent"), wired_memory_mb=0)
        self.assertTrue(eng._with_script("Хелло").script_expected)
        eng = e.Engine(Path("/nonexistent"), languages=["en", "fr-FR"], wired_memory_mb=0)
        t = eng._with_script("Хелло, вот тайм изит")
        self.assertFalse(t.script_expected)
        self.assertEqual(t.text, "Хелло, вот тайм изит")
        self.assertTrue(eng._with_script("Hello, what time is it").script_expected)
        eng = e.Engine(Path("/nonexistent"), languages=["ru"], wired_memory_mb=0)
        self.assertTrue(eng._with_script("Привет").script_expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
