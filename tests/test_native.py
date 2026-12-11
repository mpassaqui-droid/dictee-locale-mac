"""Native regression with the real MLX models. Skipped unless the models are installed.

Synthetic speech from macOS `say` goes through the real Silero and Parakeet,
with Python sockets disabled. Each scenario runs in its own subprocess: text
printed before a native crash (SIGTRAP at thread exit) is not a success.

    DICTEE_LOCALE_MODELS=/path/to/models python -m unittest tests.test_native -v
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from dictee_locale import models  # noqa: E402


def child(scenario: str, wav: str) -> None:
    def no_network(*a, **kw):
        raise AssertionError("this test must open no network connection")
    socket.socket.connect = no_network
    socket.create_connection = no_network
    from dictee_locale import Engine
    eng = Engine()
    if scenario == "mlx_already_imported":
        import mlx.core as mx
        mx.enable_compile()
    if scenario == "warm":
        assert eng.preload(), "warm-up must start"
        eng.wait_ready(90)
        assert eng._vad is not None and eng._asr is not None
    times, errors = [], []

    def run():
        try:
            t0 = time.monotonic()
            text = eng.transcribe(wav).text
            assert "stabilité" in text.lower(), repr(text)
            times.append(round(time.monotonic() - t0, 3))
        except BaseException as e:  # noqa: BLE001
            errors.append(repr(e))
    for _ in range(5):
        th = threading.Thread(target=run)
        th.start()
        th.join(90)
        assert not th.is_alive(), "the engine must not hold its caller"
        # join sometimes returns BEFORE the native pthread cache is destroyed.
        time.sleep(0.2)
        assert not errors, errors
    print(json.dumps({"scenario": scenario, "dictations": len(times), "seconds": times}), flush=True)


@unittest.skipUnless(sys.platform == "darwin" and all(models.status().values()),
                     "needs macOS and installed models (dictee-locale setup)")
class Native(unittest.TestCase):
    def test_thread_exit_does_not_crash(self):
        with tempfile.TemporaryDirectory(prefix="dictee-locale-native-") as d:
            wav = str(Path(d) / "stability.wav")
            subprocess.run(["/usr/bin/say", "-v", "Thomas", "--data-format=LEI16@16000", "-o", wav,
                            "Bonjour. Ceci est un essai de stabilité du moteur local."],
                           check=True, timeout=30, capture_output=True)
            env = dict(os.environ, PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       PYTHONPATH=str(SRC))
            env.pop("MLX_DISABLE_COMPILE", None)  # the fix must hold without this workaround
            for scenario in ("cold", "warm", "mlx_already_imported"):
                with self.subTest(scenario=scenario):
                    p = subprocess.run([sys.executable, "-B", __file__, "--child", scenario, wav],
                                       env=env, capture_output=True, text=True, timeout=180)
                    self.assertEqual(p.returncode, 0, f"{p.stdout}\n{p.stderr}")
                    self.assertEqual(json.loads(p.stdout.strip().splitlines()[-1])["dictations"], 5)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(*sys.argv[2:])
    else:
        unittest.main(verbosity=2)
