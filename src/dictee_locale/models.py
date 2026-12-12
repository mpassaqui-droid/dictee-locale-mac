"""Pinned model files: download once, verify size and SHA-256, then stay offline.

Every file is fetched from an immutable Hugging Face revision URL. Nothing is
read from or written to the Hugging Face cache, and no token is ever used.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

BLOCK = 1 << 20
NETWORK_TIMEOUT_S = 30
ATTEMPTS = 3
MIN_THROUGHPUT = 200_000  # bytes/s used to compute a total deadline per file
MIN_DEADLINE_S = 120
DISK_MARGIN = 1.1


class ModelError(RuntimeError):
    """Model files are missing, corrupt or could not be downloaded."""


@dataclass(frozen=True)
class ModelFile:
    name: str
    sha256: str
    size: int


@dataclass(frozen=True)
class Model:
    id: str
    repo: str
    revision: str
    license: str
    files: tuple[ModelFile, ...]

    @property
    def folder(self) -> str:
        return f"{self.repo.split('/')[-1]}/{self.revision}"

    def url(self, f: ModelFile) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{f.name}"


PARAKEET = Model(
    id="parakeet",
    repo="mlx-community/parakeet-tdt-0.6b-v3",
    revision="ed2b7e8c15f9aaa0b5772e2efb986255eaef7e15",
    license="CC-BY-4.0",
    files=(
        ModelFile("config.json", "f320f1292511f34ec47f513755fe20fd01dbfc09a925d42730e66059a6e1ef4c", 244093),
        ModelFile("model.safetensors", "05e01c7f396c298cf7d23f61da7b504adeab698f0aaeafd9c82d198625464592", 2508288736),
        ModelFile("tokenizer.model", "eacec2b0a77f336d4a2ca4a25a7047575d3c2b74de47e997f4c205126ed3135e", 360916),
        ModelFile("tokenizer.vocab", "41130ff456706304a1adec782ccc9e003c4d417e8e324353d281be958cac4e17", 101024),
        ModelFile("vocab.txt", "3cde1409fd78783a79b29ed4d32da57c746993856f7c8263bcb905d2e5839db7", 46772),
    ),
)

SILERO = Model(
    id="silero",
    repo="mlx-community/silero-vad",
    revision="7bc17f22d3c0451bd3a6cd71e759b009271ff49a",
    license="MIT",
    files=(
        ModelFile("config.json", "f411ebae77d635372a636645fca4a4bb574b2da73e49b21bfef9685ae90e31bc", 549),
        ModelFile("model.safetensors", "185e0bc3ee2c48ce425a37209fe917a1aca22ab6b85799430dd1b4894087a8b8", 2179454),
    ),
)

# Optional, for Quechua and Aymara: Meta Omnilingual ASR CTC 300M v2 (Apache-2.0),
# exported to ONNX by the sherpa-onnx project. Only installed with `setup --andean`.
OMNILINGUAL = Model(
    id="omnilingual",
    repo="csukuangfj2/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-v2-2026-02-05",
    revision="18ae67358a39b25a7305322332750650b6407d3f",
    license="Apache-2.0",
    files=(
        ModelFile("LICENSE", "a70a523bafbb595c2844104feb313d204904dac91c3d186c05f22a10a71c7a94", 581),
        ModelFile("model.onnx", "32432a0afa53180d08553de33baec1a36a43141bded193a26bcf2bed0bcd9c13", 1304579963),
        ModelFile("tokens.txt", "7d99997ef207ff14c2cfe825f2aa037528ea250113cc3c6392bfe49326884ba6", 90630),
    ),
)

MODELS = (PARAKEET, SILERO)
OPTIONAL = {"andean": (OMNILINGUAL,)}


def default_root() -> Path:
    env = os.environ.get("DICTEE_LOCALE_MODELS")
    if env:
        return Path(env).expanduser()
    return Path.home() / "Library" / "Application Support" / "dictee-locale" / "models"


def model_dir(model: Model, root: Path | None = None) -> Path:
    return (Path(root) if root else default_root()) / model.folder


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(BLOCK), b""):
            h.update(block)
    return h.hexdigest()


def _safe_target(root: Path, model: Model, f: ModelFile) -> Path:
    base = root.resolve()
    target = root / model.folder / f.name
    if target.is_symlink():
        raise ModelError(f"Refusing to write through a symbolic link: {target}")
    if not target.resolve().is_relative_to(base):
        raise ModelError(f"Model path escapes the model directory: {target}")
    return target


def file_ok(path: Path, f: ModelFile, deep: bool = True) -> bool:
    if path.is_symlink() or not path.is_file() or path.stat().st_size != f.size:
        return False
    return not deep or sha256_file(path) == f.sha256


def status(root: Path | None = None, deep: bool = False, extras: tuple[str, ...] = ()) -> dict[str, bool]:
    """Whether every pinned file is present. `deep=True` also re-hashes."""
    root = Path(root) if root else default_root()
    wanted = MODELS + tuple(m for e in extras for m in OPTIONAL[e])
    return {m.id: all(file_ok(root / m.folder / f.name, f, deep) for f in m.files) for m in wanted}


def download(url: str, dest: Path, sha256: str, size: int,
             report: Callable[[int], None] | None = None) -> None:
    """Writes `dest.part`, resumes with Range, checks size and hash before rename."""
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max(MIN_DEADLINE_S, size / MIN_THROUGHPUT)
    last_error: Exception | None = None
    for _ in range(ATTEMPTS):
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        if have < size:
            req = urllib.request.Request(url, headers={"User-Agent": "dictee-locale-mac"})
            if have:
                req.add_header("Range", f"bytes={have}-")
            try:
                with urllib.request.urlopen(req, timeout=NETWORK_TIMEOUT_S) as r:
                    if have and getattr(r, "status", 200) != 206:
                        have = 0
                    with open(part, "ab" if have else "wb") as out:
                        done = have
                        while True:
                            block = r.read(BLOCK)
                            if not block:
                                break
                            out.write(block)
                            done += len(block)
                            if done > size:
                                break
                            if time.monotonic() > deadline:
                                raise TimeoutError("download deadline exceeded")
                            if report:
                                report(done)
            except (urllib.error.URLError, OSError, ValueError) as e:
                last_error = e
                continue
        if part.stat().st_size == size and sha256_file(part) == sha256:
            os.replace(part, dest)
            return
        part.unlink(missing_ok=True)
        last_error = ModelError("checksum mismatch")
    raise ModelError(f"Could not download {dest.name}: {type(last_error).__name__}")


def install(root: Path | None = None, out: Callable[[str], None] = print,
            extras: tuple[str, ...] = ()) -> Path:
    """Downloads missing or corrupt files. Valid files are kept as they are."""
    root = Path(root) if root else default_root()
    root.mkdir(parents=True, exist_ok=True)
    todo = []
    for m in MODELS + tuple(m for e in extras for m in OPTIONAL[e]):
        for f in m.files:
            target = _safe_target(root, m, f)
            if not file_ok(target, f):
                todo.append((m, f, target))
    need = sum(f.size for _, f, _ in todo)
    free = shutil.disk_usage(root).free
    if need and free < need * DISK_MARGIN:
        raise ModelError(f"Not enough disk space: {need / 1e9:.2f} GB needed, {free / 1e9:.2f} GB free.")
    for m, f, target in todo:
        out(f"downloading {m.repo}@{m.revision[:7]} {f.name} ({f.size / 1e6:.1f} MB)")
        download(m.url(f), target, f.sha256, f.size)
    out(f"models ready in {root}")
    return root
