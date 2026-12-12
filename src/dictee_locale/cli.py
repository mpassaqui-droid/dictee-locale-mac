"""Command line: `dictee-locale setup | status | transcribe FILE | listen`."""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from pathlib import Path

# Belt and braces: the engine loads local paths only, these make sure no
# library falls back to the Hugging Face hub at run time.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from . import audio, models  # noqa: E402
from .engine import DictationError, Engine, Transcript  # noqa: E402


def _print(t: Transcript, as_json: bool) -> None:
    if as_json:
        print(json.dumps({"text": t.text, "script": t.script, "script_expected": t.script_expected,
                          "timings_ms": t.timings_ms}, ensure_ascii=False))
        return
    print(t.text)
    if not t.script_expected:
        print(f"warning: transcript is in {t.script} script, outside the declared languages", file=sys.stderr)


def _extras(a) -> tuple[str, ...]:
    return ("andean",) if getattr(a, "andean", False) else ()


def cmd_setup(a) -> int:
    models.install(a.models, extras=_extras(a))
    return 0


def cmd_status(a) -> int:
    st = models.status(a.models, deep=a.verify, extras=_extras(a))
    root = Path(a.models) if a.models else models.default_root()
    print(json.dumps({"models_root": str(root), **st}))
    return 0 if all(st.values()) else 1


def _engine(a) -> Engine:
    if a.language:
        # Imported here so the default path never loads the optional engine.
        from .omnilingual import OmnilingualEngine, is_andean
        if not is_andean(a.language):
            raise DictationError("--language selects the optional Andean engine and takes a Quechua or "
                                 "Aymara code (quz, quy, qxp, ayr...). For fr, en or es use --languages.")
        return OmnilingualEngine(a.models, language=a.language, verbose=a.verbose)
    langs = [x for x in (a.languages or "").split(",") if x]
    return Engine(a.models, languages=langs, verbose=a.verbose)


def cmd_transcribe(a) -> int:
    eng = _engine(a)
    with audio.temp_dir() as tmp:
        wav = audio.to_engine_wav(Path(a.file), Path(tmp))
        _print(eng.transcribe(wav), a.json)
    return 0


def cmd_listen(a) -> int:
    eng = _engine(a)
    eng.preload()
    print("Loading the model... (Ctrl-C to quit)", file=sys.stderr)
    eng.wait_ready()
    while True:
        try:
            input("Press Enter to start dictating. ")
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            return 0
        stop = threading.Event()
        with audio.temp_dir() as tmp:
            wav = Path(tmp) / "take.wav"
            errors: list[BaseException] = []

            def run():
                try:
                    audio.record_until(stop, wav)
                except BaseException as e:  # noqa: BLE001
                    errors.append(e)
            rec = threading.Thread(target=run, daemon=True)
            rec.start()
            try:
                input("Recording... press Enter to stop. ")
            except (EOFError, KeyboardInterrupt):
                pass
            stop.set()
            rec.join(10)
            if errors:
                raise errors[0]
            _print(eng.transcribe(wav), a.json)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dictee-locale", description="Offline dictation for macOS on Apple Silicon.")
    p.add_argument("--models", help="model directory (default: $DICTEE_LOCALE_MODELS or "
                                    "~/Library/Application Support/dictee-locale/models)")
    p.add_argument("-v", "--verbose", action="store_true", help="print timings to stdout")
    sub = p.add_subparsers(dest="cmd", required=True)
    andean = "also the optional Quechua and Aymara model (Omnilingual ASR CTC 300M v2, 1.30 GB)"
    s = sub.add_parser("setup", help="download and verify the pinned models (about 2.51 GB)")
    s.add_argument("--andean", action="store_true", help=andean)
    s.set_defaults(fn=cmd_setup)
    s = sub.add_parser("status", help="check that the models are installed")
    s.add_argument("--verify", action="store_true", help="re-hash every file (slow)")
    s.add_argument("--andean", action="store_true", help=andean)
    s.set_defaults(fn=cmd_status)
    for name, fn, hlp in [("transcribe", cmd_transcribe, "transcribe an audio file"),
                          ("listen", cmd_listen, "dictate from the microphone, Enter to start and stop")]:
        c = sub.add_parser(name, help=hlp)
        if name == "transcribe":
            c.add_argument("file")
        c.add_argument("--languages", help="comma separated codes, e.g. fr,en,es: flags output in another script")
        c.add_argument("--language", help="Quechua or Aymara code (quz, quy, qxp, ayr...): uses the optional "
                                          "Andean engine, see `setup --andean`")
        c.add_argument("--json", action="store_true", help="JSON output with timings")
        c.set_defaults(fn=fn)
    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except (DictationError, models.ModelError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
