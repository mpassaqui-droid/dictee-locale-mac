#!/usr/bin/env python3
"""Runs one engine's production path over the Andean benchmark inputs.

    python benchmark/andean/run.py CACHE_DIR omnilingual [--models DIR]
    python benchmark/andean/run.py CACHE_DIR parakeet [--models DIR]
    python benchmark/andean/score.py CACHE_DIR

One engine per process, so the peak RSS of each is its own. Python sockets to
anything other than localhost raise. Audio is never played.
"""
import argparse
import json
import os
import resource
import socket
import sys
import time
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from dictee_locale import Engine  # noqa: E402
from dictee_locale.omnilingual import OmnilingualEngine  # noqa: E402


def rss() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("engine", choices=["omnilingual", "parakeet"])
    p.add_argument("--models", type=Path)
    a = p.parse_args()
    root = a.cache.resolve()
    fixtures = json.loads((root / "fixtures.json").read_text())
    out = root / f"results-{a.engine}.jsonl"
    assert not out.exists(), f"results already exist: {out}"

    original = socket.socket.connect

    def local_only(sock, address):
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
            raise RuntimeError(f"external connection refused: {address[0]}")
        return original(sock, address)
    socket.socket.connect = local_only

    with out.open("x") as log:
        def emit(**data):
            log.write(json.dumps(data, ensure_ascii=False) + "\n")
            log.flush()
            print(json.dumps({k: v for k, v in data.items() if k != "text"}), flush=True)

        rss0 = rss()
        eng = OmnilingualEngine(a.models, language="quz") if a.engine == "omnilingual" else Engine(a.models)
        t0 = time.perf_counter()
        eng.preload()
        eng.wait_ready()
        emit(event="loaded", engine=a.engine, seconds=time.perf_counter() - t0,
             rss_before_bytes=rss0, rss_after_load_bytes=rss())
        # One identical warm-up on the first clip, excluded from the statistics.
        for i, f in enumerate([fixtures[0], *fixtures]):
            path = root / f["path"]
            assert path.is_file(), path
            t = time.perf_counter()
            try:
                text, error = eng.transcribe(path).text, None
            except Exception as e:  # noqa: BLE001
                text, error = "", f"{type(e).__name__}: {e}"
            emit(event="warmup" if i == 0 else "result", id=f["id"], lang=f["lang"],
                 seconds=time.perf_counter() - t, text=text, error=error, process_peak_rss_bytes=rss())


if __name__ == "__main__":
    main()
