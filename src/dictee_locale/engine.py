"""Parakeet TDT v3 speech recognition gated by Silero VAD, from local files only.

This module never downloads anything and never falls back to a hosted service.
An empty result means the voice activity detector found no speech. Any failure
to load, read or recognise is raised as `DictationError`, with a message that
contains no dependency detail, no path and no audio content.
"""
from __future__ import annotations

import os
import threading
import time
import unicodedata
import wave
from dataclasses import dataclass, field
from pathlib import Path

from . import models

SAMPLE_RATE = 16000
MAX_DURATION_S = 300
MAX_BYTES = SAMPLE_RATE * 2 * MAX_DURATION_S + 65536
MAX_WAIT_S = 30.0
CHUNK_S = 30.0
OVERLAP_S = 2.0
WIRED_MEMORY_MB = 3072
REWARM_AFTER_S = 120.0
PRELOAD_RETRY_S = 5.0

# Parakeet v3 detects the language on its own and cannot be forced. An English
# sentence can come out in Cyrillic letters. When the caller declares languages,
# a transcript written in a script none of them uses is flagged.
SCRIPTS = {"ru": "CYRILLIC", "uk": "CYRILLIC", "bg": "CYRILLIC", "be": "CYRILLIC",
           "sr": "CYRILLIC", "mk": "CYRILLIC", "kk": "CYRILLIC", "el": "GREEK",
           "ar": "ARABIC", "fa": "ARABIC", "ur": "ARABIC", "he": "HEBREW", "hi": "DEVANAGARI",
           "ja": "CJK", "zh": "CJK", "ko": "HANGUL", "th": "THAI", "ka": "GEORGIAN",
           "hy": "ARMENIAN"}


class DictationError(RuntimeError):
    """User-facing message, without dependency, path or audio detail."""


@dataclass
class Transcript:
    text: str
    script: str | None = None
    script_expected: bool = True
    timings_ms: dict[str, float] = field(default_factory=dict)


def script_of(text: str) -> str | None:
    """Unicode script of most letters, None when there is no letter."""
    count: dict[str, int] = {}
    for c in text:
        if c.isalpha():
            name = unicodedata.name(c, "")
            s = "CJK" if name.startswith(("CJK", "HIRAGANA", "KATAKANA")) else name.split(" ")[0]
            count[s] = count.get(s, 0) + 1
    return max(count, key=count.get) if count else None


def disable_mlx_compile():
    """Avoids a native crash of MLX 0.32.1 when a dictation thread exits.

    MLX's compiled-function cache can destroy Python objects without the GIL
    during pthread cleanup, after `generate` has already returned. A Python lock
    does not protect that. Disabling compilation before the mlx-audio imports
    also covers their decorated functions and the warm-up, and works even if
    another module imported MLX first. Regression test: tests/test_native.py.
    """
    import mlx.core as mx
    mx.disable_compile()
    return mx


def load_parakeet(path: Path):
    disable_mlx_compile()
    from mlx_audio.stt import load
    # A Path (not a str) bypasses get_model_path/snapshot_download in mlx-audio
    # 0.5.0. The explicit type stops another architecture from picking a loader.
    return load(path, lazy=False, strict=True, model_type="parakeet")


def load_vad(path: Path):
    disable_mlx_compile()
    from mlx_audio.vad import load
    return load(path, lazy=False, strict=True, model_type="silero_vad")


def to_mlx(audio):
    mx = disable_mlx_compile()
    # Parakeet.generate needs an mx.array, not a NumPy array (its astype gets an
    # MLX dtype). The VAD accepts both, which hides the trap without this bridge.
    return mx.array(audio, dtype=mx.float32)


def read_wav(path) -> "np.ndarray":
    """PCM16 mono 16 kHz WAV to float32 in [-1, 1]. Bounded in bytes and duration."""
    import numpy as np
    try:
        path = Path(path)
        if not path.is_file():
            raise ValueError("missing file")
        if path.stat().st_size > MAX_BYTES:
            raise DictationError("The audio file is too large. Record a shorter take.")
        with wave.open(str(path), "rb") as w:
            if (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getcomptype()) != (1, 2, SAMPLE_RATE, "NONE"):
                raise ValueError("format")
            n = w.getnframes()
            if n > SAMPLE_RATE * MAX_DURATION_S:
                raise DictationError("The take is too long. Dictate in takes of five minutes at most.")
            raw = w.readframes(n)
            if len(raw) != n * 2:
                raise ValueError("truncated audio")
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    except DictationError:
        raise
    except (OSError, wave.Error, EOFError, ValueError, TypeError):
        raise DictationError("The audio is unreadable. Expected PCM16 mono 16 kHz WAV.") from None


class Engine:
    """One resident Parakeet + Silero pair. Thread safe, bounded queue of two."""

    def __init__(self, models_root: Path | str | None = None, languages: list[str] | None = None,
                 wired_memory_mb: int | None = None, verbose: bool = False):
        root = Path(models_root) if models_root else models.default_root()
        self.asr_path = models.model_dir(models.PARAKEET, root).resolve()
        self.vad_path = models.model_dir(models.SILERO, root).resolve()
        self.languages = [x.strip() for x in (languages or []) if x.strip()]
        if wired_memory_mb is None:
            try:
                wired_memory_mb = int(os.environ.get("DICTEE_LOCALE_WIRED_MB", WIRED_MEMORY_MB))
            except ValueError:
                wired_memory_mb = WIRED_MEMORY_MB
        self.wired_memory_mb = wired_memory_mb
        self.verbose = verbose
        # Two requests admitted in total, only one inside MLX. Audio stays in each
        # caller's WAV until it is taken, with no queue of PCM arrays.
        self._admission = threading.BoundedSemaphore(2)
        self._lock = threading.Lock()
        self._preload_lock = threading.Lock()
        self._asr = None
        self._vad = None
        self._wired = False
        self._preload: threading.Thread | None = None
        self._last_use = 0.0
        self._last_preload_try = 0.0

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[dictee-locale] {msg}", flush=True)

    @staticmethod
    def _check_model(path: Path) -> None:
        if not path.is_dir() or any(not (path / n).is_file() or (path / n).stat().st_size == 0
                                    for n in ("config.json", "model.safetensors")):
            raise DictationError("Model files are missing. Run `dictee-locale setup` first.")

    def _wire_memory(self) -> None:
        """Keeps the model in RAM, out of swap, before it is loaded.

        Measured on a Mac under memory pressure: with 17.6 GB of swap, the model
        was paged out within minutes and each dictation waited 13 to 16 s for it
        (ASR itself took 0.4 s). Buffers MLX allocates under this limit stay
        resident (macOS 15+). 0 disables. A refusal never prevents dictation.
        """
        if self._wired:
            return
        self._wired = True
        if self.wired_memory_mb <= 0:
            return
        try:
            import mlx.core as mx
            mx.set_wired_limit(self.wired_memory_mb * 1024 * 1024)
        except Exception as e:  # noqa: BLE001
            self._log(f"wired memory refused ({type(e).__name__})")

    def _prepare(self, vad_only: bool = False) -> None:
        """Only called while holding self._lock, warm-up included."""
        self._check_model(self.vad_path)
        if self._vad is None:
            self._vad = load_vad(self.vad_path)
        if not vad_only:
            self._check_model(self.asr_path)
            if self._asr is None:
                self._wire_memory()
                self._asr = self._load_asr()

    def _load_asr(self):
        return load_parakeet(self.asr_path)

    def _recognise(self, audio, segments) -> str:  # noqa: ARG002
        # Attention spans 30 s at most, even for a 5 min take. MLX Audio
        # stitches words back together in the overlap.
        out = self._asr.generate(to_mlx(audio), stream=False, verbose=False,
                                 chunk_duration=CHUNK_S, overlap_duration=OVERLAP_S)
        return getattr(out, "text", None)

    def _has_speech(self, audio) -> bool:
        return bool(self._speech_segments(audio))

    def _speech_segments(self, audio) -> list:
        # For Parakeet the VAD is a gate. It does not cut the audio: word edges
        # and pauses stay exactly as in the file given to the recogniser.
        segments = self._vad.get_speech_timestamps(
            audio, sample_rate=SAMPLE_RATE, threshold=0.5,
            min_speech_duration_ms=100, min_silence_duration_ms=100,
            speech_pad_ms=30, return_seconds=False,
        )
        if not isinstance(segments, list):
            raise ValueError("invalid VAD result")
        for s in segments:
            if (not isinstance(s, dict)
                    or not isinstance(s.get("start"), (int, float))
                    or not isinstance(s.get("end"), (int, float))
                    or not 0 <= s["start"] < s["end"] <= len(audio)):
                raise ValueError("invalid VAD segment")
        return segments

    def transcribe(self, wav_path) -> Transcript:
        """PCM16 mono 16 kHz WAV to text. Empty text only when no speech was found.

        The queue and its wait are bounded. A native inference already started
        keeps the lock until it returns, even if the caller gives up.
        """
        start = time.perf_counter()
        t = dict(wait=0.0, read=0.0, load=0.0, vad=0.0, asr=0.0)

        def timed(name, fn, *a, **kw):
            t0 = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                t[name] += time.perf_counter() - t0

        if not self._admission.acquire(blocking=False):
            raise DictationError("Two dictations are already running. Wait for them to finish.")
        locked = False
        result = Transcript("")
        try:
            locked = timed("wait", self._lock.acquire, timeout=MAX_WAIT_S)
            if not locked:
                raise DictationError("The local engine is still busy. Try again in a moment.")
            audio = timed("read", read_wav, wav_path)
            if not len(audio):
                return result
            timed("load", self._prepare, vad_only=True)
            segments = timed("vad", self._speech_segments, audio)
            if not segments:
                return result
            timed("load", self._prepare)
            text = timed("asr", self._recognise, audio, segments)
            if not isinstance(text, str) or not text.strip():
                raise DictationError("Speech was detected but no text was recognised. Try again.")
            self._last_use = time.monotonic()
            result = self._with_script(text.strip())
            return result
        except DictationError:
            raise
        except ImportError:
            raise DictationError("The speech engine is not installed. Run `pip install dictee-locale-mac`.") from None
        except Exception:
            raise DictationError("The local engine failed. Try again.") from None
        finally:
            if locked:
                self._lock.release()
            self._admission.release()
            result.timings_ms = {k: round(v * 1000, 1) for k, v in t.items()}
            result.timings_ms["total"] = round((time.perf_counter() - start) * 1000, 1)
            self._log("total={total:.0f} ms ".format(**result.timings_ms)
                      + " ".join(f"{k}={v:.0f}" for k, v in result.timings_ms.items() if k != "total"))

    def _with_script(self, text: str) -> Transcript:
        script = script_of(text)
        if not self.languages or script is None:
            return Transcript(text, script)
        allowed = {SCRIPTS.get(lang.split("-")[0].lower(), "LATIN") for lang in self.languages}
        return Transcript(text, script, script in allowed)

    def _warm_inference(self) -> None:
        """Runs the real native paths on synthetic silence, never on a microphone.

        Loading weights neither warms the GPU kernels nor the first inference.
        The text of this run is discarded.
        """
        import numpy as np
        silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
        self._has_speech(silence)
        self._asr.generate(to_mlx(silence), stream=False, verbose=False,
                           chunk_duration=CHUNK_S, overlap_duration=OVERLAP_S)

    def preload(self, refresh: bool = False, idle_s: float | None = None) -> bool:
        """Starts one background warm-up. With `refresh`, only after `idle_s` of rest.

        No periodic work. A dictation holding the engine wins: the warm-up gives
        up instead of queueing behind it. Returns True if a warm-up was started.
        """
        with self._preload_lock:
            now = time.monotonic()
            if self._preload is not None and (self._preload.is_alive() or not refresh):
                return False
            threshold = REWARM_AFTER_S if idle_s is None else idle_s
            if refresh and self._last_use and now - self._last_use < threshold:
                return False
            if now - self._last_preload_try < PRELOAD_RETRY_S:
                return False
            self._last_preload_try = now

            def warm():
                if not self._lock.acquire(blocking=False):
                    return
                t0 = time.perf_counter()
                try:
                    self._prepare()
                    t1 = time.perf_counter()
                    self._warm_inference()
                    self._last_use = time.monotonic()
                    self._log(f"ready: load={(t1 - t0) * 1000:.0f} ms warm-up={(time.perf_counter() - t1) * 1000:.0f} ms")
                except Exception as e:  # noqa: BLE001
                    # The next call reports its own error; the log never mistakes
                    # a failed warm-up for a ready engine.
                    self._log(f"warm-up incomplete ({type(e).__name__})")
                finally:
                    self._lock.release()

            self._preload = threading.Thread(target=warm, name="dictee-locale-warmup", daemon=True)
            self._preload.start()
            return True

    def wait_ready(self, timeout: float | None = None) -> None:
        if self._preload is not None:
            self._preload.join(timeout)
