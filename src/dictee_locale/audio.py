"""Audio helpers: format conversion with macOS afconvert, microphone capture."""
from __future__ import annotations

import shutil
import struct
import subprocess
import tempfile
import threading
import wave
from pathlib import Path

from .engine import SAMPLE_RATE, DictationError

AFCONVERT = "/usr/bin/afconvert"


def is_engine_wav(path: Path) -> bool:
    try:
        with wave.open(str(path), "rb") as w:
            return (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getcomptype()) == (1, 2, SAMPLE_RATE, "NONE")
    except (OSError, wave.Error, EOFError):
        return False


def to_engine_wav(src: Path, workdir: Path) -> Path:
    """Returns `src` if already PCM16 mono 16 kHz, else a converted copy in `workdir`.

    Uses afconvert, shipped with macOS, so any format Core Audio reads (wav,
    m4a, mp3, aiff, caf...) works without ffmpeg.
    """
    src = Path(src)
    if not src.is_file():
        raise DictationError(f"No such file: {src.name}")
    if is_engine_wav(src):
        return src
    tool = AFCONVERT if Path(AFCONVERT).exists() else shutil.which("afconvert")
    if not tool:
        raise DictationError("This file needs conversion and afconvert (macOS) was not found.")
    out = Path(workdir) / "input-16k.wav"
    r = subprocess.run([tool, "-f", "WAVE", "-d", f"LEI16@{SAMPLE_RATE}", "-c", "1", str(src), str(out)],
                       capture_output=True, timeout=120)
    if r.returncode == 0:
        plain_pcm_header(out)
    if r.returncode != 0 or not is_engine_wav(out):
        raise DictationError("Could not convert this audio file to 16 kHz mono WAV.")
    return out


PCM_GUID_TAIL = bytes.fromhex("000000001000800000aa00389b71")


def plain_pcm_header(path: Path) -> None:
    """Rewrites a WAVE_FORMAT_EXTENSIBLE header holding plain PCM as a classic one.

    afconvert on macOS 26 writes the extensible form when the source declares a
    channel layout (FLAC, AAC). Python's `wave` before 3.12 rejects it. Only the
    fmt chunk changes; the samples are left as they are.
    """
    data = Path(path).read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return
    pos, chunks = 12, []
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        chunks.append((cid, data[pos + 8:pos + 8 + size]))
        pos += 8 + size + (size & 1)
    fmt = next((body for cid, body in chunks if cid == b"fmt "), None)
    if (fmt is None or len(fmt) < 40 or struct.unpack("<H", fmt[:2])[0] != 0xFFFE
            or fmt[24:26] != b"\x01\x00" or fmt[26:40] != PCM_GUID_TAIL):
        return
    body = b"WAVE"
    for cid, chunk in chunks:
        if cid == b"fmt ":
            chunk = struct.pack("<H", 1) + fmt[2:16]
        body += cid + struct.pack("<I", len(chunk)) + chunk + (b"\x00" if len(chunk) & 1 else b"")
    Path(path).write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


def write_wav(path: Path, pcm16: bytes) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, SAMPLE_RATE, 0, "NONE", ""))
        w.writeframes(pcm16)
    return Path(path)


def record_until(stop: threading.Event, path: Path, max_s: float = 300.0) -> Path:
    """Records the default microphone into a PCM16 mono 16 kHz WAV until `stop` is set.

    Needs the optional `sounddevice` package (`pip install 'dictee-locale-mac[mic]'`)
    and microphone permission for the terminal app in System Settings.
    """
    try:
        import sounddevice as sd
    except ImportError:
        raise DictationError("Microphone capture needs: pip install 'dictee-locale-mac[mic]'") from None
    chunks: list[bytes] = []
    limit = int(max_s * SAMPLE_RATE) * 2

    def callback(indata, frames, time_info, status):  # noqa: ARG001
        if sum(len(c) for c in chunks) < limit:
            chunks.append(bytes(indata))

    with sd.RawInputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", callback=callback):
        stop.wait(max_s)
    return write_wav(path, b"".join(chunks)[:limit])


def temp_dir() -> tempfile.TemporaryDirectory:
    return tempfile.TemporaryDirectory(prefix="dictee-locale-")
