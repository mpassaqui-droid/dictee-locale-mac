#!/usr/bin/env python3
"""Runs the production path (Silero VAD gate + Parakeet) over the benchmark inputs.

    python benchmark/benchmark.py CACHE_DIR [--models DIR]
    python benchmark/score.py CACHE_DIR

No remote service and no personal audio. Python sockets to anything other than
localhost raise, which does not cover native code or subprocesses.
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
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dictee_locale import Engine  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--models", type=Path)
    a = p.parse_args()
    root = a.cache.resolve()
    fixtures = json.loads((root / "fixtures.json").read_text())
    out = root / "results-parakeet.jsonl"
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

        import mlx.core as mx
        eng = Engine(a.models)
        t0 = time.perf_counter()
        eng.preload()
        eng.wait_ready()
        emit(event="loaded", seconds=time.perf_counter() - t0, engine="parakeet")
        # One identical warm-up on the first clip, excluded from the statistics.
        for i, f in enumerate([fixtures[0], *fixtures]):
            path = root / f["path"]
            assert path.is_file(), path
            mx.reset_peak_memory()
            t = time.perf_counter()
            text = eng.transcribe(path).text
            emit(event="warmup" if i == 0 else "result", id=f["id"], lang=f["lang"],
                 seconds=time.perf_counter() - t, text=text, mlx_peak_bytes=mx.get_peak_memory(),
                 process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    main()
