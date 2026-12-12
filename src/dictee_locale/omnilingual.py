"""Optional engine for Andean languages: Meta Omnilingual ASR CTC 300M v2 (ONNX).

Parakeet v3 does not cover Quechua or Aymara. This engine runs Meta's
Omnilingual ASR CTC 300M v2 (Apache-2.0), exported to ONNX by the sherpa-onnx
project, on the CPU through the `sherpa-onnx` wheel. It is optional:
`pip install 'dictee-locale-mac[andean]'` then `dictee-locale setup --andean`.

The CTC model does not take a language code: the code given on the command
line selects this engine and is checked against Meta's list, nothing more.
The model accepts at most 40 s per call, so speech found by the Silero VAD is
grouped into chunks of at most 30 s, cut in the middle of pauses.
"""
from __future__ import annotations

from pathlib import Path

from . import models
from .engine import SAMPLE_RATE, DictationError, Engine

CHUNK_MAX_S = 30.0
NUM_THREADS = 4

# Quechua and Aymara codes in Meta's supported_langs list (all `_Latn`),
# omnilingual-asr src/omnilingual_asr/models/wav2vec2_llama/lang_ids.py.
QUECHUA = frozenset(
    "qub quf qug quh qul qup qur qus quw qux quy quz qva qvc qve qvh qvi qvj qvl qvm "
    "qvn qvo qvs qvw qvz qwa qwh qws qxa qxh qxl qxn qxo qxp qxr qxt qxu qxw".split())
AYMARA = frozenset({"ayr"})
ANDEAN = QUECHUA | AYMARA


def is_andean(code: str | None) -> bool:
    return bool(code) and code.split("_")[0].lower() in ANDEAN


def plan_chunks(segments: list[dict], n_samples: int, max_s: float = CHUNK_MAX_S,
                rate: int = SAMPLE_RATE) -> list[tuple[int, int]]:
    """Groups VAD speech segments into (start, end) sample ranges of at most `max_s`.

    Consecutive segments share a chunk while the chunk stays within `max_s`.
    Cuts fall in the middle of the pause between two segments, so no word
    edge is lost. A single segment longer than `max_s` is split hard.
    """
    limit = int(max_s * rate)
    spans = sorted((int(s["start"]), int(s["end"])) for s in segments)
    groups: list[list[int]] = []
    for start, end in spans:
        if groups and end - groups[-1][0] <= limit:
            groups[-1][1] = max(groups[-1][1], end)
        else:
            groups.append([start, end])
    # Widen each group into the surrounding pauses, up to the limit.
    out: list[tuple[int, int]] = []
    for i, (start, end) in enumerate(groups):
        left = 0 if i == 0 else (groups[i - 1][1] + start) // 2
        right = n_samples if i == len(groups) - 1 else (end + groups[i + 1][0]) // 2
        spare = max(0, limit - (end - start))
        s, e = max(left, start - spare // 2), min(right, end + spare // 2)
        while e - s > limit:
            out.append((s, s + limit))
            s += limit
        out.append((s, e))
    return out


def load_recognizer(path: Path, threads: int = NUM_THREADS):
    import sherpa_onnx
    return sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
        model=str(path / "model.onnx"), tokens=str(path / "tokens.txt"), num_threads=threads)


def recognise(recognizer, audio, chunks: list[tuple[int, int]]) -> str:
    texts = []
    for s, e in chunks:
        stream = recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, audio[s:e])
        recognizer.decode_stream(stream)
        text = stream.result.text.strip()
        if text:
            texts.append(text)
    return " ".join(texts)


class OmnilingualEngine(Engine):
    """Same gate, queue, bounds and errors as `Engine`, Omnilingual CTC instead of Parakeet."""

    def __init__(self, models_root: Path | str | None = None, language: str = "quz", **kw):
        if not is_andean(language):
            raise DictationError("This language code is not a Quechua or Aymara variety known to Omnilingual ASR.")
        super().__init__(models_root, languages=[], **kw)
        root = Path(models_root) if models_root else models.default_root()
        self.asr_path = models.model_dir(models.OMNILINGUAL, root).resolve()
        self.language = language.split("_")[0].lower()
        self.wired_memory_mb = 0  # MLX only holds the small VAD here

    @staticmethod
    def _check_model(path: Path) -> None:
        names = ("model.onnx", "tokens.txt") if (path / "model.onnx").exists() else ("config.json", "model.safetensors")
        if not path.is_dir() or any(not (path / n).is_file() or (path / n).stat().st_size == 0 for n in names):
            raise DictationError("Model files are missing. Run `dictee-locale setup --andean` first.")

    def _load_asr(self):
        try:
            return load_recognizer(self.asr_path)
        except ImportError:
            raise DictationError("The Andean engine needs: pip install 'dictee-locale-mac[andean]'") from None

    def _recognise(self, audio, segments) -> str:
        return recognise(self._asr, audio, plan_chunks(segments, len(audio)))

    def _warm_inference(self) -> None:
        import numpy as np
        silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
        self._speech_segments(silence)
        recognise(self._asr, silence, [(0, len(silence))])
