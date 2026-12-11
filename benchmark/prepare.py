#!/usr/bin/env python3
"""Rebuilds the 36 benchmark inputs from public Google FLEURS data (CC BY 4.0).

    python benchmark/prepare.py CACHE_DIR

Streams the pinned test archives, keeps the first 10 WAV members per language
(fixed before any inference), checks `audioSHA256`, converts to PCM16 mono
16 kHz, then builds the 3 language concatenations, 2 silences and 1 noise clip.
Each output is compared with the SHA-256 recorded on 2026-09-24 in
evidence/fixtures.json. A mismatch is reported, never hidden.
"""
import hashlib
import io
import json
import sys
import tarfile
import urllib.request
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RATE = 16000


def float_wav(data: bytes) -> np.ndarray:
    """Minimal RIFF reader for the 32-bit float mono WAV files of FLEURS."""
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    pos, fmt, samples = 12, None, None
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], int.from_bytes(data[pos + 4:pos + 8], "little")
        body = data[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = (int.from_bytes(body[0:2], "little"), int.from_bytes(body[2:4], "little"),
                   int.from_bytes(body[4:8], "little"), int.from_bytes(body[14:16], "little"))
        elif cid == b"data":
            samples = body
        pos += 8 + size + (size & 1)
    assert fmt == (3, 1, RATE, 32), f"unexpected format {fmt}"
    return np.frombuffer(samples, dtype="<f4")


def write_pcm16(path: Path, audio: np.ndarray) -> str:
    # floor(x * 32768) clipped to int16: the conversion that reproduces the
    # 2026-09-24 files byte for byte (checked against evidence/fixtures.json).
    pcm = np.clip(np.floor(audio * 32768.0), -32768, 32767).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, RATE, 0, "NONE", ""))
        w.writeframes(pcm)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    cache = Path(sys.argv[1]).resolve()
    (cache / "pcm").mkdir(parents=True, exist_ok=True)
    manifest = json.loads((HERE / "evidence/fleurs-manifest.json").read_text())
    fixtures = json.loads((HERE / "evidence/fixtures.json").read_text())
    wanted = {}
    for s in manifest["samples"]:
        wanted.setdefault(s["source"], {})[s["archive_member"]] = s
    clips = {}
    for url, members in wanted.items():
        print(f"streaming {url.split('/data/')[1]}", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "dictee-locale-mac-benchmark"})
        with urllib.request.urlopen(req, timeout=60) as r, tarfile.open(fileobj=r, mode="r|gz") as tar:
            for m in tar:
                if m.name not in members:
                    continue
                raw = tar.extractfile(m).read()
                s = members[m.name]
                assert hashlib.sha256(raw).hexdigest() == s["audioSHA256"], f"source changed: {s['id']}"
                clips[s["id"]] = float_wav(raw)
                if all(x["id"] in clips for x in members.values()):
                    break
    assert len(clips) == len(manifest["samples"]), "missing FLEURS members"

    first = {lang: next(s["id"] for s in manifest["samples"] if s["lang"] == lang)
             for lang in ("fr_fr", "en_us", "es_419")}
    pause = np.zeros(RATE // 2, dtype=np.float32)
    built = dict(clips)
    for a, b in (("fr_fr", "en_us"), ("es_419", "fr_fr"), ("en_us", "es_419")):
        built[f"mix/{a}_{b}"] = np.concatenate([clips[first[a]], pause, clips[first[b]]])
    built["silence1"] = np.zeros(RATE, dtype=np.float32)
    built["silence5"] = np.zeros(5 * RATE, dtype=np.float32)
    built["noise5"] = np.random.default_rng(20260924).normal(0, 0.003, 5 * RATE).astype(np.float32)

    same = 0
    for f in fixtures:
        digest = write_pcm16(cache / f["path"], built[f["id"]])
        if digest == f["sha256"]:
            same += 1
        else:
            print(f"warning: {f['id']} differs from the 2026-09-24 file", flush=True)
    (cache / "fixtures.json").write_text(json.dumps(fixtures, ensure_ascii=False, indent=2) + "\n")
    print(f"{len(fixtures)} inputs written to {cache}, {same}/{len(fixtures)} byte-identical to 2026-09-24")


if __name__ == "__main__":
    main()
